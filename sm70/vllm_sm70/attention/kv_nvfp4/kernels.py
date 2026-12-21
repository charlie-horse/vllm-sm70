# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for the paged NVFP4 KV cache on sm_70 (references:
reference.py):

  reshape_and_cache_nvfp4   quantize new keys and values into their slots
  paged_attention_nvfp4     attention of the last M tokens of each request,
                            reading NVFP4 pages; split-KV when splits > 1

Every load of the cache is a (block, slot, head) byte address from the
cache's strides, so any layout of upstream's logical [B, H, N, C] view
works. Nothing reads the device back to the host: the grids depend on
shapes alone and the calls can be captured in a CUDA graph.
"""

from __future__ import annotations

import torch

from vllm_sm70.models.inkling2_sm70.ops._compat import exp, tl, triton

from .format import KVHeads
from .triton_ops import load_fp4, quant_store

__all__ = ["paged_attention_nvfp4", "reshape_and_cache_nvfp4", "split_count"]

# Keys per step; fewest keys per split-KV chunk; most chunks.
BLOCK_N = 16
MIN_SPLIT_KEYS = 128
MAX_SPLITS = 32
# Query rows (tokens x heads of one KV head) per prefill program.
PREFILL_ROWS = 64
# Split-KV grids aim at about this many programs per multiprocessor.
_PROGRAMS_PER_SM = 4


@triton.jit
def _write_kernel(
    k_ptr,
    v_ptr,
    slot_ptr,
    cache_ptr,
    stride_k0,
    stride_k1,
    stride_v0,
    stride_v1,
    stride_cb,
    stride_ch,
    stride_cn,
    block_size,
    k_scale,
    k_inv6,
    v_scale,
    v_inv6,
    D: tl.constexpr,
    SIDE: tl.constexpr,
):
    """One token, one KV head: K then V into the token's slot."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    slot = tl.load(slot_ptr + t).to(tl.int64)
    if slot >= 0:
        dst = cache_ptr + (slot // block_size) * stride_cb + h * stride_ch
        dst += (slot % block_size) * stride_cn
        quant_store(k_ptr + t * stride_k0 + h * stride_k1, dst, k_scale, k_inv6, D)
        quant_store(v_ptr + t * stride_v0 + h * stride_v1, dst + SIDE, v_scale, v_inv6, D)


def reshape_and_cache_nvfp4(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    heads: KVHeads,
) -> None:
    """Triton form of reference.reshape_and_cache_ref."""
    n = min(key.shape[0], slot_mapping.shape[0])
    if n == 0:
        return
    assert cache.dtype == torch.uint8 and cache.stride(-1) == 1
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    _write_kernel[(n, heads.hkv)](
        key, value, slot_mapping, cache,
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2],
        heads.k_scale, 1.0 / (6.0 * heads.k_scale),
        heads.v_scale, 1.0 / (6.0 * heads.v_scale),
        D=heads.d, SIDE=heads.side_bytes, num_warps=1,
    )  # fmt: skip


@triton.jit
def _attn_kernel(
    q_ptr,
    cache_ptr,
    table_ptr,
    seq_ptr,
    out_ptr,
    part_ptr,
    stat_ptr,
    stride_qg,
    stride_qm,
    stride_qh,
    stride_og,
    stride_om,
    stride_oh,
    stride_cb,
    stride_ch,
    stride_cn,
    stride_bt,
    M,
    block_size,
    scale,
    k_scale,
    v_scale,
    left,
    right,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    D: tl.constexpr,
    SIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """Request g, query tokens [qb * BLOCK_Q, +BLOCK_Q), one KV head and its
    GROUP query heads, split `split` of the tile's key range. With SPLITS 1
    it writes the output; otherwise fp32 partials (acc, max, sum)."""
    g = tl.program_id(0).to(tl.int64)
    qb = tl.program_id(1)
    kvh = tl.program_id(2) // SPLITS
    split = tl.program_id(2) % SPLITS
    r = tl.arange(0, BLOCK_Q * GROUP_PAD)
    qi = qb * BLOCK_Q + r // GROUP_PAD
    gh = r % GROUP_PAD
    live = (qi < M) & (gh < GROUP)
    head = kvh * GROUP + gh
    d = tl.arange(0, D)
    n = tl.arange(0, BLOCK_N)
    q = tl.load(
        q_ptr + g * stride_qg + qi[:, None] * stride_qm + head[:, None] * stride_qh + d[None, :],
        mask=live[:, None], other=0.0,
    ).to(tl.float32)  # fmt: skip
    seq = tl.load(seq_ptr + g)
    pos = seq - M + qi
    first = seq - M + qb * BLOCK_Q
    last = tl.minimum(first + BLOCK_Q - 1, seq - 1)
    hi = seq
    if CAUSAL:
        hi = tl.minimum(hi, last + 1)
    elif right >= 0:
        hi = tl.minimum(hi, last + right + 1)
    lo = 0
    if left >= 0:
        lo = tl.maximum(first - left, 0)
    span = tl.maximum(hi - lo, 0)
    chunk = tl.cdiv(tl.cdiv(span, SPLITS), BLOCK_N) * BLOCK_N
    s_lo = lo + split * chunk
    s_hi = tl.minimum(s_lo + chunk, hi)
    peak = tl.full([BLOCK_Q * GROUP_PAD], float("-inf"), dtype=tl.float32)
    total = tl.zeros([BLOCK_Q * GROUP_PAD], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q * GROUP_PAD, D], dtype=tl.float32)
    for start in range(s_lo, s_hi, BLOCK_N):
        j = start + n
        valid = j < s_hi
        blk = tl.load(table_ptr + g * stride_bt + j // block_size, mask=valid, other=0)
        rows = cache_ptr + blk.to(tl.int64) * stride_cb + kvh * stride_ch
        rows += (j % block_size).to(tl.int64) * stride_cn
        k = load_fp4(rows, valid, k_scale, D)
        v = load_fp4(rows + SIDE, valid, v_scale, D)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        dist = pos[:, None] - j[None, :]
        ok = valid[None, :] & live[:, None]
        if CAUSAL:
            ok = ok & (dist >= 0)
        elif right >= 0:
            ok = ok & (-dist <= right)
        if left >= 0:
            ok = ok & (dist <= left)
        s = tl.where(ok, s, float("-inf"))
        top = tl.maximum(peak, tl.max(s, axis=1))
        safe = tl.where(top == float("-inf"), 0.0, top)
        p = exp(s - safe[:, None])
        carry = exp(peak - safe)
        total = total * carry + tl.sum(p, axis=1)
        acc = acc * carry[:, None] + tl.dot(p, v, input_precision="ieee")
        peak = top
    if SPLITS == 1:
        a = acc / tl.where(total > 0.0, total, 1.0)[:, None]
        tl.store(
            out_ptr + g * stride_og + qi[:, None] * stride_om + head[:, None] * stride_oh + d[None, :],
            a.to(out_ptr.dtype.element_ty), mask=live[:, None],
        )  # fmt: skip
    else:
        # Decode only (M == 1): part [G, Hq, SPLITS, D], stat [G, Hq, SPLITS, 2].
        hq = (tl.num_programs(2) // SPLITS) * GROUP
        at = (g * hq + head) * SPLITS + split
        tl.store(part_ptr + at[:, None] * D + d[None, :], acc, mask=live[:, None])
        tl.store(stat_ptr + at * 2, peak, mask=live)
        tl.store(stat_ptr + at * 2 + 1, total, mask=live)


@triton.jit
def _merge_kernel(
    part_ptr,
    stat_ptr,
    out_ptr,
    stride_og,
    stride_oh,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Folds one (request, head)'s split partials into the output."""
    g = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    hq = tl.num_programs(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    base = (g * hq + head) * SPLITS
    peak = tl.load(stat_ptr + (base + sp) * 2)
    total = tl.load(stat_ptr + (base + sp) * 2 + 1)
    top = tl.max(peak, axis=0)
    safe = tl.where(top == float("-inf"), 0.0, top)
    w = tl.where(peak == float("-inf"), 0.0, exp(peak - safe))
    part = tl.load(part_ptr + (base + sp)[:, None] * D + d[None, :])
    acc = tl.sum(w[:, None] * part, axis=0)
    norm = tl.sum(w * total, axis=0)
    a = acc / tl.where(norm > 0.0, norm, 1.0)
    tl.store(out_ptr + g * stride_og + head * stride_oh + d, a.to(out_ptr.dtype.element_ty))


def split_count(rows: int, kv_heads: int, keys: int, sm_count: int) -> int:
    """Split-KV chunks per (request, KV head): the largest power of two that
    fills at most about _PROGRAMS_PER_SM programs per SM and leaves each
    chunk MIN_SPLIT_KEYS keys or more."""
    want = triton.cdiv(sm_count * _PROGRAMS_PER_SM, max(rows * kv_heads, 1))
    cap = min(want, max(keys // MIN_SPLIT_KEYS, 1), MAX_SPLITS)
    splits = 1
    while splits * 2 <= cap:
        splits *= 2
    return splits


def paged_attention_nvfp4(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    heads: KVHeads,
    *,
    scale: float,
    causal: bool = True,
    window: tuple[int, int] = (-1, -1),
    splits: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Triton form of reference.paged_attention_ref; q [G, M, Hq, d]. Splits
    above 1 need M == 1 (decode)."""
    G, M, Hq, D = q.shape
    if out is None:
        out = torch.empty_like(q)
    if G == 0 or M == 0:
        return out
    assert q.stride(-1) == 1 and out.stride(-1) == 1 and cache.stride(-1) == 1
    assert splits == 1 or M == 1
    group = Hq // heads.hkv
    group_pad = max(triton.next_power_of_2(group), 1)
    block_q = max(1, min(PREFILL_ROWS // group_pad, triton.next_power_of_2(M)))
    if group_pad * block_q < 16:  # tl.dot needs 16 rows
        block_q = 16 // group_pad
    if splits > 1:
        part = torch.empty((G, Hq, splits, D), dtype=torch.float32, device=q.device)
        stat = torch.empty((G, Hq, splits, 2), dtype=torch.float32, device=q.device)
    else:
        part = stat = out
    grid = (G, triton.cdiv(M, block_q), heads.hkv * splits)
    _attn_kernel[grid](
        q, cache, block_table, seq_lens, out, part, stat,
        q.stride(0), q.stride(1), q.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        cache.stride(0), cache.stride(1), cache.stride(2), block_table.stride(0),
        M, cache.shape[2], float(scale), heads.k_scale, heads.v_scale,
        int(window[0]), int(window[1]),
        GROUP=group, GROUP_PAD=group_pad, BLOCK_Q=block_q, D=D,
        SIDE=heads.side_bytes, BLOCK_N=BLOCK_N, SPLITS=splits, CAUSAL=bool(causal),
        num_warps=8 if group_pad * block_q >= 64 else 4,
    )  # fmt: skip
    if splits > 1:
        _merge_kernel[(G, Hq)](
            part, stat, out, out.stride(0), out.stride(2),
            D=D, SPLITS=splits, num_warps=4,
        )  # fmt: skip
    return out
