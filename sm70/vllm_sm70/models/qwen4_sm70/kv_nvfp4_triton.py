# SPDX-License-Identifier: Apache-2.0
"""Triton forms of the NVFP4 format of kv_nvfp4.py (encode, decode, one
vector's quantize-and-store) and ``qsa_kv_gather_nvfp4``, which dequantizes
pages of the packed cache to fp16 for the SDPA prefill. sm_70 has no FP8 or
FP4 instructions: every step is fp32 and integer maths, with the same
rounding as the torch references.
"""

from __future__ import annotations

import torch

from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = ["qsa_kv_gather_nvfp4"]


@triton.jit
def e4m3_encode(x):
    """E4M3 codes (int32) of fp32 values >= 0; nearest even, clamped to 448."""
    x = tl.minimum(tl.maximum(x, 0.0), 448.0)
    sub = ((x * 512.0 + 8388608.0) - 8388608.0).to(tl.int32)
    bits = x.to(tl.int32, bitcast=True)
    mant = bits & 0x7FFFFF
    q = (mant + 0x7FFFF + ((mant >> 20) & 1)) >> 20
    normal = (((bits >> 23) - 120) << 3) + q
    return tl.minimum(tl.where(x < 0.015625, sub, normal), 126)


@triton.jit
def e4m3_decode(c):
    exp = (c >> 3) & 15
    mant = c & 7
    normal = (((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
    return tl.where(exp == 0, mant.to(tl.float32) * 0.001953125, normal)


@triton.jit
def e2m1_encode(v):
    a = tl.abs(v)
    mag = (
        (a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32)
    )  # fmt: skip
    return mag + 8 * ((v < 0.0) & (mag > 0)).to(tl.int32)


@triton.jit
def e2m1_decode(c):
    exp = (c >> 1) & 3
    mant = c & 1
    big = (((exp + 126) << 23) | (mant << 22)).to(tl.float32, bitcast=True)
    mag = tl.where(exp == 0, mant.to(tl.float32) * 0.5, big)
    return tl.where((c & 8) != 0, -mag, mag)


@triton.jit
def quant_store(src_ptr, dst_ptr, scale, inv6, N: tl.constexpr):
    """NVFP4 of the N values at src_ptr: N/2 data bytes at dst_ptr, then
    N/16 scale bytes. inv6 = 1 / (6 * scale)."""
    pair = tl.arange(0, N // 16)[:, None] * 8 + tl.arange(0, 8)[None, :]
    ev = tl.load(src_ptr + 2 * pair).to(tl.float32)
    od = tl.load(src_ptr + 2 * pair + 1).to(tl.float32)
    amax = tl.max(tl.maximum(tl.abs(ev), tl.abs(od)), axis=1)
    sc = e4m3_encode(amax * inv6)
    s = (e4m3_decode(sc) * scale)[:, None]
    live = s > 0.0
    safe = tl.where(live, s, 1.0)
    ce = tl.where(live, e2m1_encode(tl.math.div_rn(ev, safe)), 0)
    co = tl.where(live, e2m1_encode(tl.math.div_rn(od, safe)), 0)
    tl.store(dst_ptr + pair, (ce | (co << 4)).to(tl.uint8))
    tl.store(dst_ptr + N // 2 + tl.arange(0, N // 16), sc.to(tl.uint8))


@triton.jit
def load_fp4(rows, mask, scale, N: tl.constexpr):
    """fp32 [len(rows), N]: the NVFP4 vectors whose data starts at each of the
    byte pointers ``rows`` (scales follow the N/2 data bytes)."""
    d = tl.arange(0, N)
    b = tl.load(rows[:, None] + (d // 2)[None, :], mask=mask[:, None], other=0)
    c = (b.to(tl.int32) >> ((d % 2) * 4)[None, :]) & 15
    sc = tl.load(rows[:, None] + N // 2 + (d // 16)[None, :], mask=mask[:, None], other=0)
    return e2m1_decode(c) * (e4m3_decode(sc.to(tl.int32)) * scale)


@triton.jit
def _gather_kernel(
    cache_ptr,
    pages_ptr,
    k_ptr,
    v_ptr,
    stride_cp,
    stride_cs,
    page_size,
    k_scale,
    v_scale,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    SIDE: tl.constexpr,
):
    """Row r of the output: token r % page_size of page pages[r // page_size]."""
    r = tl.program_id(0).to(tl.int64)
    page = tl.load(pages_ptr + r // page_size).to(tl.int64)
    base = cache_ptr + page * stride_cp + (r % page_size) * stride_cs
    one = tl.full([1], 0, dtype=tl.int64)
    live = one == 0
    d = tl.arange(0, D)
    for h in tl.static_range(HKV):
        rows = base + h * HEAD_BYTES + one
        k = load_fp4(rows, live, k_scale, D)
        v = load_fp4(rows + SIDE, live, v_scale, D)
        out = (r * HKV + h) * D + d[None, :]
        tl.store(k_ptr + out, k.to(k_ptr.dtype.element_ty))
        tl.store(v_ptr + out, v.to(v_ptr.dtype.element_ty))


def qsa_kv_gather_nvfp4(cache, pages, layout):
    """Triton form of reference.qsa_kv_gather_nvfp4_ref."""
    page = cache.shape[1]
    n = pages.numel() * page
    k = torch.empty((n, layout.hkv, layout.d), dtype=torch.float16, device=cache.device)
    v = torch.empty_like(k)
    if n == 0:
        return k, v
    assert cache.stride(-1) == 1
    _gather_kernel[(n,)](
        cache, pages.contiguous(), k, v, cache.stride(0), cache.stride(1), page,
        layout.k_scale, layout.v_scale,
        HKV=layout.hkv, D=layout.d, HEAD_BYTES=layout.head_bytes, SIDE=layout.side_bytes,
    )  # fmt: skip
    return k, v
