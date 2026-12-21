# SPDX-License-Identifier: Apache-2.0
"""Triton forms of the NVFP4 format of format.py: encode, decode, one
vector's quantize-and-store (``quant_store``) and a tile's load
(``load_fp4``). sm_70 has no FP8 or FP4 instructions: every step is fp32
and integer maths, with the same rounding as the torch references.
"""

from __future__ import annotations

from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = [
    "e2m1_decode",
    "e2m1_encode",
    "e4m3_decode",
    "e4m3_encode",
    "load_fp4",
    "quant_store",
]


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
