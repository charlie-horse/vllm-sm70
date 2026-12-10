# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA step preparation for sm_70: ``qsa_prepare`` in two launches.

The first kernel writes each token's K, V and raw indexer key into the
cache and returns its indexer queries, RMS-normed and rotated (RoPE). The
second pools the raw keys of each block a token completes. Padding rows
(slot -1) and tokens that complete no block write nothing. Nothing reads
the device back to the host, so the calls can be captured in a CUDA graph.
Reference: reference.py ``qsa_prepare_ref``; ``qsa_prepare_nvfp4`` does the
same on the packed NVFP4 cache (``qsa_prepare_nvfp4_ref``). Kill switch:
VLLM_SM70_QWEN4_QSA_PREPARE=0 leaves the op on its reference.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

from .kv_nvfp4_triton import load_fp4, quant_store

__all__ = ["SWITCH", "qsa_prepare", "qsa_prepare_nvfp4", "register"]

SWITCH = "VLLM_SM70_QWEN4_QSA_PREPARE"


@triton.jit
def _out_offsets(i, row_stride, DQ: tl.constexpr):
    """Element offsets of output values i: i, or with DQ > 0, value i at
    (i // DQ) * row_stride + i % DQ."""
    if DQ > 0:
        return (i // DQ) * row_stride + i % DQ
    return i


@triton.jit
def _gemma_rope_store(
    src_ptr,
    w_ptr,
    cs_ptr,
    out_ptr,
    scale,
    row_stride,
    DI: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
    DQ: tl.constexpr,
):
    """out = RoPE(fp16(src * scale * (1 + w))) over DI values; ``src_ptr`` is
    a pointer block over the DI columns, read in fp32; cs_ptr points at the
    position's cos (HALF values), then sin. Value i goes to out_ptr +
    _out_offsets(i, row_stride, DQ)."""
    d = tl.arange(0, DI)
    x = tl.load(src_ptr + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    y = (x * scale * (1.0 + w)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + _out_offsets(d, row_stride, DQ), y, mask=d >= 2 * HALF)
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
    oa = out_ptr + _out_offsets(ia, row_stride, DQ)
    ob = out_ptr + _out_offsets(ib, row_stride, DQ)
    tl.store(oa, (ya * cos - yb * sin).to(out_ptr.dtype.element_ty), mask=jm)
    tl.store(ob, (yb * cos + ya * sin).to(out_ptr.dtype.element_ty), mask=jm)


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
            scale, 0, DI, HALF, NEOX, 0,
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
            scale, 0, DI, HALF, NEOX, 0,
        )  # fmt: skip


@triton.jit
def _write_fp4_kernel(
    pqk_ptr,
    k_ptr,
    v_ptr,
    slot_ptr,
    pos_ptr,
    c8_ptr,
    c16_ptr,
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
    stride_cs,
    page_size,
    eps,
    k_scale,
    k_inv6,
    v_scale,
    v_inv6,
    i_scale,
    i_inv6,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HI: tl.constexpr,
    DI: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    SIDE: tl.constexpr,
    RAW_OFF: tl.constexpr,
    INDEX_FP4: tl.constexpr,
):
    """_write_kernel on packed rows; c8 and c16 are the cache as bytes and as
    fp16, strides in bytes."""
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
            scale, 0, DI, HALF, NEOX, 0,
        )  # fmt: skip
    if slot >= 0:
        dst = (slot // page_size) * stride_c0 + (slot % page_size) * stride_c1
        for h in tl.static_range(HKV):
            row = c8_ptr + dst + h * HEAD_BYTES
            quant_store(k_ptr + t * stride_k0 + h * stride_k1, row, k_scale, k_inv6, D)
            quant_store(v_ptr + t * stride_v0 + h * stride_v1, row + SIDE, v_scale, v_inv6, D)
        raw = pqk_ptr + t * stride_pq + HI * DI
        if INDEX_FP4:
            quant_store(raw, c8_ptr + dst + RAW_OFF, i_scale, i_inv6, DI)
        else:
            out = c16_ptr + (dst + RAW_OFF) // 2 + di
            tl.store(out, tl.load(raw + di).to(c16_ptr.dtype.element_ty))


@triton.jit
def _pool_fp4_kernel(
    slot_ptr,
    pos_ptr,
    req_ptr,
    table_ptr,
    c8_ptr,
    c16_ptr,
    kw_ptr,
    cs_ptr,
    stride_bt,
    stride_c0,
    stride_c1,
    stride_cs,
    page_size,
    eps,
    i_scale,
    mean_ptr,
    DI: tl.constexpr,
    R: tl.constexpr,
    HALF: tl.constexpr,
    NEOX: tl.constexpr,
    RAW_OFF: tl.constexpr,
    POOL_OFF: tl.constexpr,
    INDEX_FP4: tl.constexpr,
):
    """_pool_kernel on packed rows: the pooled key goes to the block's R rows,
    DI / R values each."""
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    slot = tl.load(slot_ptr + t)
    if (slot >= 0) & ((pos + 1) % R == 0):
        first = pos - (R - 1)
        req = tl.load(req_ptr + t).to(tl.int64)
        di = tl.arange(0, DI)
        one = tl.full([1], 0, dtype=tl.int64)
        acc = tl.zeros([DI], dtype=tl.float32)
        for r in tl.static_range(R):
            m = first + r
            pg = tl.load(table_ptr + req * stride_bt + m // page_size).to(tl.int64)
            at = pg * stride_c0 + (m % page_size) * stride_c1 + RAW_OFF
            if INDEX_FP4:
                rows = c8_ptr + at + one
                x = load_fp4(rows, one == 0, i_scale, DI)
                x = tl.reshape(x, [DI]).to(c16_ptr.dtype.element_ty)
            else:
                x = tl.load(c16_ptr + at // 2 + di)
            acc += x.to(tl.float32)
        mean = acc / R
        scale = 1.0 / tl.sqrt(tl.sum(mean * mean, axis=0) / DI + eps)
        pg0 = tl.load(table_ptr + req * stride_bt + first // page_size).to(tl.int64)
        dst = c16_ptr + (pg0 * stride_c0 + (first % page_size) * stride_c1 + POOL_OFF) // 2
        tl.store(mean_ptr + t * DI + di, mean)
        tl.debug_barrier()
        _gemma_rope_store(
            mean_ptr + t * DI, kw_ptr, cs_ptr + first * stride_cs, dst,
            scale, stride_c1 // 2, DI, HALF, NEOX, DI // R,
        )  # fmt: skip


def qsa_prepare_nvfp4(
    projected_qk, k, v, slots, positions, token_to_req, block_table, cache,
    q_norm_w, k_norm_w, cos_sin_cache, eps, rot, neox, ratio, layout,
):  # fmt: skip
    """Triton form of reference.qsa_prepare_nvfp4_ref."""
    n = projected_qk.shape[0]
    di = k_norm_w.numel()
    hi = projected_qk.shape[1] // di - 1
    hkv, d = k.shape[1], k.shape[2]
    q_out = torch.empty((n, hi, di), dtype=k.dtype, device=k.device)
    if n == 0:
        return q_out
    assert cache.dtype == torch.uint8 and cache.stride(-1) == 1
    assert cache.stride(0) % 2 == 0 and cache.stride(1) % 2 == 0
    assert projected_qk.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert rot % 2 == 0 and rot <= di and cos_sin_cache.stride(-1) == 1
    c16 = cache.view(torch.float16)
    pos = positions.contiguous()
    slots = slots.contiguous()
    s0, s1 = cache.stride(0), cache.stride(1)
    page = cache.shape[1]
    L = layout
    _write_fp4_kernel[(n,)](
        projected_qk, k, v, slots, pos, cache, c16, q_norm_w, cos_sin_cache, q_out,
        projected_qk.stride(0), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        s0, s1, cos_sin_cache.stride(0), page, eps,
        L.k_scale, 1.0 / (6.0 * L.k_scale), L.v_scale, 1.0 / (6.0 * L.v_scale),
        L.index_scale, 1.0 / (6.0 * L.index_scale),
        HKV=hkv, D=d, HI=hi, DI=di, HALF=rot // 2, NEOX=bool(neox),
        HEAD_BYTES=L.head_bytes, SIDE=L.side_bytes, RAW_OFF=L.raw_off,
        INDEX_FP4=L.index_fp4,
    )  # fmt: skip
    scratch = torch.empty((n, di), dtype=torch.float32, device=k.device)
    _pool_fp4_kernel[(n,)](
        slots, pos, token_to_req.contiguous(), block_table, cache, c16, k_norm_w,
        cos_sin_cache, block_table.stride(0), s0, s1, cos_sin_cache.stride(0), page,
        eps, L.index_scale, scratch,
        DI=di, R=ratio, HALF=rot // 2, NEOX=bool(neox), RAW_OFF=L.raw_off,
        POOL_OFF=L.pool_off, INDEX_FP4=L.index_fp4,
    )  # fmt: skip
    return q_out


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
    """Registers qsa_prepare and qsa_prepare_nvfp4 unless the kill switch is
    0; returns the names."""
    if not envs.environment_variables()[SWITCH]():
        return []
    register_kernel("qsa_prepare", qsa_prepare)
    register_kernel("qsa_prepare_nvfp4", qsa_prepare_nvfp4)
    return ["qsa_prepare", "qsa_prepare_nvfp4"]
