# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA step preparation for sm_70: ``qsa_prepare`` in two launches.

The first kernel writes each token's K, V and raw indexer key into the
cache and returns its indexer queries, RMS-normed and rotated (RoPE). The
second pools the raw keys of each block a token completes. Padding rows
(slot -1) and tokens that complete no block write nothing. Nothing reads
the device back to the host, so the calls can be captured in a CUDA graph.
Reference: reference.py ``qsa_prepare_ref``. Kill switch:
VLLM_SM70_QWEN4_QSA_PREPARE=0 leaves the op on its reference.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = ["SWITCH", "qsa_prepare", "register"]

SWITCH = "VLLM_SM70_QWEN4_QSA_PREPARE"


@triton.jit
def _gemma_rope_store(
    src_ptr,
    w_ptr,
    cs_ptr,
    out_ptr,
    scale,
    DI: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
):
    """out = RoPE(fp16(src * scale * (1 + w))) over DI values; ``src_ptr`` is
    a pointer block over the DI columns, read in fp32; cs_ptr points at the
    position's cos (HALF values), then sin."""
    d = tl.arange(0, DI)
    x = tl.load(src_ptr + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    y = (x * scale * (1.0 + w)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + d, y, mask=d >= 2 * HALF)
    j = tl.arange(0, DI // 2)
    jm = j < HALF
    if NEOX:
        ia = j
        ib = j + HALF
    else:
        ia = 2 * j
        ib = 2 * j + 1
    wa = tl.load(w_ptr + ia, mask=jm, other=0.0).to(tl.float32)
    wb = tl.load(w_ptr + ib, mask=jm, other=0.0).to(tl.float32)
    xa = tl.load(src_ptr + ia, mask=jm, other=0.0).to(tl.float32)
    xb = tl.load(src_ptr + ib, mask=jm, other=0.0).to(tl.float32)
    ya = (xa * scale * (1.0 + wa)).to(out_ptr.dtype.element_ty).to(tl.float32)
    yb = (xb * scale * (1.0 + wb)).to(out_ptr.dtype.element_ty).to(tl.float32)
    cos = tl.load(cs_ptr + j, mask=jm, other=0.0).to(tl.float32)
    sin = tl.load(cs_ptr + HALF + j, mask=jm, other=0.0).to(tl.float32)
    tl.store(out_ptr + ia, (ya * cos - yb * sin).to(out_ptr.dtype.element_ty), mask=jm)
    tl.store(out_ptr + ib, (yb * cos + ya * sin).to(out_ptr.dtype.element_ty), mask=jm)


@triton.jit
def _write_kernel(
    pqk_ptr,
    k_ptr,
    v_ptr,
    slot_ptr,
    pos_ptr,
    kc_ptr,
    vc_ptr,
    qw_ptr,
    cs_ptr,
    q_out_ptr,
    stride_pq,
    stride_k0,
    stride_k1,
    stride_v0,
    stride_v1,
    stride_c0,
    stride_c1,
    stride_c2,
    stride_cs,
    page_size,
    eps,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HI: tl.constexpr,
    DI: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    slot = tl.load(slot_ptr + t).to(tl.int64)
    di = tl.arange(0, DI)
    for h in tl.static_range(HI):
        src = pqk_ptr + t * stride_pq + h * DI
        x = tl.load(src + di).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / DI + eps)
        _gemma_rope_store(
            src, qw_ptr, cs_ptr + pos * stride_cs, q_out_ptr + (t * HI + h) * DI,
            scale, DI, HALF, NEOX,
        )  # fmt: skip
    if slot >= 0:
        dst = (slot // page_size) * stride_c0 + (slot % page_size) * stride_c1
        dd = tl.arange(0, D)
        for h in tl.static_range(HKV):
            kv = tl.load(k_ptr + t * stride_k0 + h * stride_k1 + dd)
            tl.store(kc_ptr + dst + h * stride_c2 + dd, kv.to(kc_ptr.dtype.element_ty))
            vv = tl.load(v_ptr + t * stride_v0 + h * stride_v1 + dd)
            tl.store(vc_ptr + dst + h * stride_c2 + dd, vv.to(vc_ptr.dtype.element_ty))
        raw = tl.load(pqk_ptr + t * stride_pq + HI * DI + di)
        tl.store(kc_ptr + dst + HKV * stride_c2 + di, raw.to(kc_ptr.dtype.element_ty))


@triton.jit
def _pool_kernel(
    slot_ptr,
    pos_ptr,
    req_ptr,
    table_ptr,
    kc_ptr,
    vc_ptr,
    kw_ptr,
    cs_ptr,
    stride_bt,
    stride_c0,
    stride_c1,
    stride_c2,
    stride_cs,
    page_size,
    eps,
    mean_ptr,
    HKV: tl.constexpr,
    DI: tl.constexpr,
    R: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    slot = tl.load(slot_ptr + t)
    if (slot >= 0) & ((pos + 1) % R == 0):
        first = pos - (R - 1)
        req = tl.load(req_ptr + t).to(tl.int64)
        di = tl.arange(0, DI)
        acc = tl.zeros([DI], dtype=tl.float32)
        for r in tl.static_range(R):
            m = first + r
            pg = tl.load(table_ptr + req * stride_bt + m // page_size).to(tl.int64)
            src = (
                kc_ptr + pg * stride_c0 + (m % page_size) * stride_c1 + HKV * stride_c2
            )
            acc += tl.load(src + di).to(tl.float32)
        mean = acc / R
        scale = 1.0 / tl.sqrt(tl.sum(mean * mean, axis=0) / DI + eps)
        # The rotation reads the mean at other columns: stage it in fp32.
        pg0 = tl.load(table_ptr + req * stride_bt + first // page_size).to(tl.int64)
        dst = (
            vc_ptr + pg0 * stride_c0 + (first % page_size) * stride_c1 + HKV * stride_c2
        )
        tl.store(mean_ptr + t * DI + di, mean)
        tl.debug_barrier()
        _gemma_rope_store(
            mean_ptr + t * DI, kw_ptr, cs_ptr + first * stride_cs, dst,
            scale, DI, HALF, NEOX,
        )  # fmt: skip


def qsa_prepare(
    projected_qk, k, v, slots, positions, token_to_req, block_table,
    key_cache, value_cache, q_norm_w, k_norm_w, cos_sin_cache, eps, rot, neox, ratio,
):  # fmt: skip
    """Triton form of reference.qsa_prepare_ref."""
    n = projected_qk.shape[0]
    di = k_norm_w.numel()
    hi = projected_qk.shape[1] // di - 1
    hkv, d = k.shape[1], k.shape[2]
    q_out = torch.empty((n, hi, di), dtype=k.dtype, device=k.device)
    if n == 0:
        return q_out
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(-1) == 1
    assert projected_qk.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert rot % 2 == 0 and rot <= di and cos_sin_cache.stride(-1) == 1
    pos = positions.contiguous()
    slots = slots.contiguous()
    s0, s1, s2 = key_cache.stride(0), key_cache.stride(1), key_cache.stride(2)
    page = key_cache.shape[1]
    _write_kernel[(n,)](
        projected_qk, k, v, slots, pos, key_cache, value_cache, q_norm_w,
        cos_sin_cache, q_out, projected_qk.stride(0), k.stride(0), k.stride(1),
        v.stride(0), v.stride(1), s0, s1, s2, cos_sin_cache.stride(0), page, eps,
        HKV=hkv, D=d, HI=hi, DI=di, HALF=rot // 2, NEOX=bool(neox),
    )  # fmt: skip
    scratch = torch.empty((n, di), dtype=torch.float32, device=k.device)
    _pool_kernel[(n,)](
        slots, pos, token_to_req.contiguous(), block_table, key_cache, value_cache,
        k_norm_w, cos_sin_cache, block_table.stride(0), s0, s1, s2,
        cos_sin_cache.stride(0), page, eps, scratch,
        HKV=hkv, DI=di, R=ratio, HALF=rot // 2, NEOX=bool(neox),
    )  # fmt: skip
    return q_out


def register(register_kernel: Callable[[str, Callable], None]) -> list[str]:
    """Registers qsa_prepare unless its kill switch is 0; returns the names."""
    if not envs.environment_variables()[SWITCH]():
        return []
    register_kernel("qsa_prepare", qsa_prepare)
    return ["qsa_prepare"]
