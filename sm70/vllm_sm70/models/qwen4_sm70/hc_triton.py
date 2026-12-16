# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hyper-connection (HC) projections of at most ``MAX_M`` tokens as
Triton GEMVs for sm_70 (no tl.dot: fp32 broadcast-multiply-sum).

``hc_down_silu`` is the down (and injection) projection with hc_silu after
it; ``hc_up_gate_mix`` is the up projection with hc_gate_mix after it. Both
match the unfused ops of UP models/qwen4_exp/nvidia/hyperconnection.py
(``GatedResidual._down_and_inject``, ``_up_gate_mix``) and nvidia/ops/hc.py:
each GEMM output is rounded to fp16 before the activation, and the streams
are summed in order in fp32. Each program streams a slice of the weight
once. The down projection may split K over ``SPLIT_K`` programs; a second
launch then sums the fp32 parts in split order. Launches depend on shapes
alone and read nothing back, so they can be captured in a CUDA graph.
"""

from __future__ import annotations

from typing import Final

import torch

from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = [
    "DOWN_CONFIGS",
    "MAX_M",
    "UP_CONFIGS",
    "block_m",
    "hc_down_silu",
    "hc_up_gate_mix",
]

# Most tokens the fused path takes (hc_layer.py).
MAX_M: Final = 16
# BLOCK_M -> (BLOCK_N weight rows, BLOCK_K, SPLIT_K, num_warps); the fp32
# partials of a program are BLOCK_M * BLOCK_N * BLOCK_K values.
DOWN_CONFIGS: Final = {
    1: (2, 1024, 1, 4),
    2: (2, 1024, 1, 4),
    4: (4, 512, 1, 4),
    8: (8, 128, 4, 4),
    16: (16, 64, 8, 8),
}
# Weight rows per program of the split-K sum.
REDUCE_BLOCK_N: Final = 64
# BLOCK_M -> (BLOCK_H hidden features, BLOCK_K, num_warps); a program reads
# BLOCK_H weight rows of each stream.
UP_CONFIGS: Final = {
    1: (8, 256, 4),
    2: (8, 256, 4),
    4: (8, 128, 4),
    8: (8, 64, 4),
    16: (16, 32, 4),
}


@triton.jit
def _down_store(
    y,
    m,
    n,
    m_mask,
    n_mask,
    low_ptr,
    inj_ptr,
    stride_low,
    stride_inj,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJ: tl.constexpr,
):
    """Store GEMM output `y` [BLOCK_M, BLOCK_N] (fp32) of weight rows `n`:
    rows below RANK through hc_silu, the next HC rows as injection."""
    g = y.to(low_ptr.dtype.element_ty).to(tl.float32)
    s = g / HC
    act = s * tl.sigmoid(s)
    low = n < RANK
    rows = m[:, None].to(tl.int64)
    tl.store(
        low_ptr + rows * stride_low + tl.where(low, n, 0)[None, :],
        act.to(low_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (n_mask & low)[None, :],
    )
    if HAS_INJ:
        inj = (n >= RANK) & (n < RANK + HC)
        tl.store(
            inj_ptr + rows * stride_inj + tl.where(inj, n - RANK, 0)[None, :],
            g.to(inj_ptr.dtype.element_ty),
            mask=m_mask[:, None] & (n_mask & inj)[None, :],
        )


@triton.jit
def _hc_down_kernel(
    x_ptr,
    w_ptr,
    low_ptr,
    inj_ptr,
    part_ptr,
    stride_x,
    stride_w,
    stride_low,
    stride_inj,
    rows,
    k_in,
    k_split,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJ: tl.constexpr,
    N_OUT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Program (i, j): weight rows [i * BLOCK_N, ...) over K slice j of
    k_split values. One slice: store through _down_store; else fp32 parts
    [SPLIT_K, rows, N_OUT] for _hc_down_reduce_kernel."""
    pid_k = tl.program_id(1)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N_OUT
    m = tl.arange(0, BLOCK_M)
    m_mask = m < rows
    w_rows = w_ptr + n[:, None].to(tl.int64) * stride_w
    x_rows = x_ptr + m[:, None].to(tl.int64) * stride_x
    acc = tl.zeros([BLOCK_M, BLOCK_N, BLOCK_K], dtype=tl.float32)
    k_lo = pid_k * k_split
    for k0 in range(k_lo, k_lo + k_split, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < k_in
        w = tl.load(
            w_rows + k[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0
        ).to(tl.float32)
        x = tl.load(
            x_rows + k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0
        ).to(tl.float32)
        acc += x[:, None, :] * w[None, :, :]
    y = tl.sum(acc, axis=2)
    if SPLIT_K == 1:
        _down_store(
            y, m, n, m_mask, n_mask, low_ptr, inj_ptr, stride_low, stride_inj,
            RANK, HC, HAS_INJ,
        )  # fmt: skip
    else:
        part = part_ptr + (pid_k * rows + m[:, None]).to(tl.int64) * N_OUT
        tl.store(part + n[None, :], y, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _hc_down_reduce_kernel(
    part_ptr,
    low_ptr,
    inj_ptr,
    stride_low,
    stride_inj,
    rows,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HAS_INJ: tl.constexpr,
    N_OUT: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sum the SPLIT_K parts of BLOCK_N weight rows in split order, then
    store through _down_store."""
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N_OUT
    m = tl.arange(0, BLOCK_M)
    m_mask = m < rows
    mask = m_mask[:, None] & n_mask[None, :]
    y = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        part = part_ptr + (s * rows + m[:, None]).to(tl.int64) * N_OUT
        y += tl.load(part + n[None, :], mask=mask, other=0.0)
    _down_store(
        y, m, n, m_mask, n_mask, low_ptr, inj_ptr, stride_low, stride_inj,
        RANK, HC, HAS_INJ,
    )  # fmt: skip


@triton.jit
def _hc_up_gate_mix_kernel(
    lr_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    stride_lr,
    stride_x,
    stride_w,
    stride_out,
    rows,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Program i: features h of [i * BLOCK_H, ...). Per stream s in order:
    gate = fp16(lowrank @ w[s * HIDDEN + h]), then sigmoid(gate) * x added
    to the fp32 mix; the mix over HC streams is stored."""
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < HIDDEN
    m = tl.arange(0, BLOCK_M)
    m_mask = m < rows
    rows64 = m[:, None].to(tl.int64)
    mask = m_mask[:, None] & h_mask[None, :]
    mix = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(HC):
        w_rows = w_ptr + (s * HIDDEN + h)[:, None].to(tl.int64) * stride_w
        acc = tl.zeros([BLOCK_M, BLOCK_H, BLOCK_K], dtype=tl.float32)
        for k0 in range(0, RANK, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            k_mask = k < RANK
            w = tl.load(
                w_rows + k[None, :], mask=h_mask[:, None] & k_mask[None, :], other=0.0
            ).to(tl.float32)
            a = tl.load(
                lr_ptr + rows64 * stride_lr + k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += a[:, None, :] * w[None, :, :]
        gate = tl.sum(acc, axis=2).to(out_ptr.dtype.element_ty).to(tl.float32)
        x = tl.load(
            x_ptr + rows64 * stride_x + (s * HIDDEN + h)[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        mix += tl.sigmoid(gate) * x
    mix = mix / HC
    tl.store(
        out_ptr + rows64 * stride_out + h[None, :],
        mix.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def block_m(rows: int) -> int:
    """The BLOCK_M (power of two) that covers `rows` tokens."""
    return 1 << (rows - 1).bit_length()


def hc_down_silu(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    rank: int,
    hc_count: int,
    with_injection: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """hc_silu(xn @ w_down[:rank].T) as fp16 [M, rank], and with
    `with_injection` the injection xn @ w_down[rank:rank + hc_count].T as
    fp16 [M, hc_count] (else None). Rows of `w_down` past those are unread."""
    rows, k_in = xn.shape
    n_out = rank + hc_count if with_injection else rank
    assert 1 <= rows <= max(DOWN_CONFIGS), rows
    assert xn.stride(1) == 1 and w_down.stride(1) == 1
    assert w_down.shape[0] >= n_out and w_down.shape[1] == k_in, w_down.shape
    lowrank = xn.new_empty(rows, rank)
    injection = xn.new_empty(rows, hc_count) if with_injection else None
    bm = block_m(rows)
    bn, bk, split, warps = DOWN_CONFIGS[bm]
    k_split = triton.cdiv(triton.cdiv(k_in, split), bk) * bk
    split = triton.cdiv(k_in, k_split)
    part = (
        xn.new_empty(split, rows, n_out, dtype=torch.float32) if split > 1 else lowrank
    )
    inj = lowrank if injection is None else injection
    _hc_down_kernel[(triton.cdiv(n_out, bn), split)](
        xn, w_down, lowrank, inj, part,
        xn.stride(0), w_down.stride(0), lowrank.stride(0), inj.stride(0),
        rows, k_in, k_split,
        RANK=rank, HC=hc_count, HAS_INJ=with_injection, N_OUT=n_out,
        SPLIT_K=split, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps,
    )  # fmt: skip
    if split > 1:
        _hc_down_reduce_kernel[(triton.cdiv(n_out, REDUCE_BLOCK_N),)](
            part, lowrank, inj, lowrank.stride(0), inj.stride(0), rows,
            RANK=rank, HC=hc_count, HAS_INJ=with_injection, N_OUT=n_out,
            SPLIT_K=split, BLOCK_M=bm, BLOCK_N=REDUCE_BLOCK_N,
            num_warps=4,
        )  # fmt: skip
    return lowrank, injection


def hc_up_gate_mix(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    """hc_gate_mix(xn, lowrank @ w_up.T, hc_count): fp16 [M, H] for `xn`
    [M, hc_count * H] and `w_up` [hc_count * H, rank]."""
    rows, rank = lowrank.shape
    assert 1 <= rows <= max(UP_CONFIGS), rows
    assert xn.shape[0] == rows and xn.shape[1] % hc_count == 0, xn.shape
    assert w_up.shape == (xn.shape[1], rank), w_up.shape
    assert lowrank.stride(1) == 1 and xn.stride(1) == 1 and w_up.stride(1) == 1
    hidden = xn.shape[1] // hc_count
    out = xn.new_empty(rows, hidden)
    bm = block_m(rows)
    bh, bk, warps = UP_CONFIGS[bm]
    _hc_up_gate_mix_kernel[(triton.cdiv(hidden, bh),)](
        lowrank, xn, w_up, out,
        lowrank.stride(0), xn.stride(0), w_up.stride(0), out.stride(0), rows,
        HIDDEN=hidden, RANK=rank, HC=hc_count,
        BLOCK_M=bm, BLOCK_H=bh, BLOCK_K=bk,
        num_warps=warps,
    )  # fmt: skip
    return out
