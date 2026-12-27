# SPDX-License-Identifier: Apache-2.0
"""fp16 weights straight from GGUF Q4_K / Q6_K planes (quant/gguf_planes.py).

``dequantize(planes, gtype, n, k)`` gives the same fp16 values as
vllm-gguf-plugin's ``ggml_dequantize`` CUDA kernel on the raw rows, with no
raw copy in between. That kernel works in fp16: Q4_K is
``fp16(fp16(d * sc) * q) - fp16(dmin * m)``, Q6_K is
``d * fp16(sc * (q - 32))``, each step rounded to fp16. Here each step runs
in fp32 and is rounded to fp16 right after, which gives the same bits; the
launch turns off fused multiply-add so no two steps merge.
``dequantize_ref`` is the torch form on raw rows. One Triton program writes
one 32-row tile of one 256-weight block.
"""

from __future__ import annotations

import torch

from vllm_sm70.models.inkling2_sm70.ops._compat import AVAILABLE, tl, triton
from vllm_sm70.quant.gguf_planes import BLOCK_BYTES, PLANE_TYPES, plane_bytes

__all__ = ["can_run", "dequantize", "dequantize_ref"]


@triton.jit
def _f16_at(ptr):
    """fp32 value of the little-endian fp16 at byte pointers ptr, ptr + 1."""
    lo = tl.load(ptr).to(tl.int32)
    hi = tl.load(ptr + 1).to(tl.int32)
    return (lo | (hi << 8)).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _r16(v):
    return v.to(tl.float16).to(tl.float32)


@triton.jit
def _dequant_kernel(
    planes_ptr,
    out_ptr,
    plane_stride,
    n,
    K,
    NB,
    Q6: tl.constexpr,
):
    """Expert e, tile t (32 rows), block b (256 columns) as [row, step, l]:
    column 32 * step + l. Layout of the planes: quant/gguf_planes.py."""
    e = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 32)[:, None, None]
    s = tl.arange(0, 8)[None, :, None]
    lc = tl.arange(0, 32)[None, None, :]
    lane = 16 * ((r // 4) % 2) + 4 * (r // 8) + r % 4
    base = planes_ptr + e * plane_stride
    chunk = t * NB + b
    nk = n.to(tl.int64) * K
    # Code nibble: step s, lane, word l // 8, byte 2 * (l % 2) + (l // 4) % 2.
    byte = 4 * (lc // 8) + 2 * (lc % 2) + (lc // 4) % 2
    code = tl.load(base + chunk * 4096 + s * 512 + lane * 16 + byte).to(tl.int32)
    q = (code >> (4 * ((lc // 2) % 2))) & 15
    if Q6:
        u = s % 4
        hi_off = (s // 4) * 1024 + (u // 2) * 512 + lane * 16 + (u % 2) * 8
        hi_off += 4 * (lc // 16) + 2 * (lc % 2) + (lc // 8) % 2
        high = tl.load(base + nk // 2 + chunk * 2048 + hi_off).to(tl.int32)
        q = q | (((high >> (2 * ((lc // 2) % 4))) & 3) << 4)
        lanes = (chunk * 32 + lane) * 16
        sc_idx = 8 * (s // 4) + 2 * u + lc // 16
        sc = tl.load(base + nk // 2 + nk // 4 + lanes + sc_idx).to(tl.int32)
        sc = sc - ((sc >> 7) << 8)
        dp = base + nk // 2 + nk // 4 + 16 * n * NB + (chunk * 32 + lane) * 2
        d = _f16_at(dp)
        w = _r16(d * _r16((sc * (q - 32)).to(tl.float32)))
    else:
        sp = base + nk // 2 + (chunk * 32 + lane) * 16
        d = _f16_at(sp)
        dmin = _f16_at(sp + 2)
        j = s
        lo4 = tl.load(sp + 4 + j % 4).to(tl.int32)
        mid = tl.load(sp + 8 + j % 4).to(tl.int32)
        top = tl.load(sp + 12 + j % 4).to(tl.int32)
        sc = tl.where(j < 4, lo4 & 63, (top & 15) | ((lo4 >> 6) << 4))
        mn = tl.where(j < 4, mid & 63, (top >> 4) | ((mid >> 6) << 4))
        d1 = _r16(d * sc.to(tl.float32))
        m1 = _r16(dmin * mn.to(tl.float32))
        w = _r16(_r16(d1 * q.to(tl.float32)) - m1)
    rows = t * 32 + r
    cols = b * 256 + s * 32 + lc
    tl.store(out_ptr + e * nk + rows * K + cols, w.to(tl.float16))


def can_run(x: torch.Tensor) -> bool:
    """True if ``dequantize`` can run next to activations x."""
    return AVAILABLE and x.is_cuda


def dequantize(planes: torch.Tensor, gtype: int, n: int, k: int) -> torch.Tensor:
    """Planes uint8 [E, P] -> fp16 [E, n, k], as ggml_dequantize rounds."""
    p = plane_bytes(gtype, n, k)
    if planes.dtype != torch.uint8 or planes.dim() != 2 or planes.shape[1] != p:
        raise ValueError(f"planes must be uint8 [E, {p}]")
    if planes.stride(1) != 1:
        raise ValueError("planes rows must be contiguous")
    e = planes.shape[0]
    out = torch.empty(e, n, k, dtype=torch.float16, device=planes.device)
    if e:
        _dequant_kernel[(e, n // 32, k // 256)](
            planes, out, planes.stride(0), n, k, k // 256, Q6=gtype == 14,
            num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return out


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def _r(v: torch.Tensor) -> torch.Tensor:
    return v.half().float()


def dequantize_ref(raw: torch.Tensor, gtype: int) -> torch.Tensor:
    """Raw GGUF rows uint8 [E, n, bytes] -> fp16 [E, n, k], torch form."""
    if gtype not in PLANE_TYPES:
        raise ValueError(f"GGUF type {gtype} has no plane layout")
    e, n, row = raw.shape
    b = raw.reshape(e, n, row // BLOCK_BYTES[gtype], BLOCK_BYTES[gtype])
    if gtype == 12:
        d, dmin = _f16(b[..., 0:2]), _f16(b[..., 2:4])
        s12 = b[..., 4:16].int()
        lo, mid, top = s12[..., 0:4], s12[..., 4:8], s12[..., 8:12]
        sc = torch.cat([lo & 63, (top & 15) | ((lo >> 6) << 4)], -1)
        mn = torch.cat([mid & 63, (top >> 4) | ((mid >> 6) << 4)], -1)
        d1 = _r(d[..., None] * sc.float())
        m1 = _r(dmin[..., None] * mn.float())
        qs = b[..., 16:144].unflatten(-1, (4, 32))
        q = torch.stack([qs & 15, qs >> 4], -2).reshape(e, n, -1, 8, 32)
        w = _r(_r(d1[..., None] * q.float()) - m1[..., None])
    else:
        d = _f16(b[..., 208:210])
        sc = b[..., 192:208].view(torch.int8).int()
        ql = b[..., 0:128].unflatten(-1, (2, 1, 2, 32))
        low = torch.cat([ql & 15, ql >> 4], -3).flatten(-3, -2)
        qh = b[..., 128:192].unflatten(-1, (2, 1, 32))
        high = torch.cat([(qh >> (2 * u)) & 3 for u in range(4)], -2)
        q = (low | (high << 4)).int().reshape(e, n, -1, 16, 16)
        w = _r(d[..., None, None] * _r((sc[..., None] * (q - 32)).float()))
    return w.reshape(e, n, -1).half()
