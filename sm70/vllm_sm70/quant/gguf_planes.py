# SPDX-License-Identifier: Apache-2.0
"""Lossless repack ("planes") of GGUF Q4_K / Q6_K expert weights.

A GGUF row is a run of 256-weight blocks (144 bytes for Q4_K, 210 for
Q6_K). The planes hold the same bytes, regrouped for the tensor-core MoE
kernels: 32-row tiles with rows in lane order, 4-bit codes packed per
32-weight step, then the per-block scale bytes. `pack_planes` and
`unpack_planes` are exact inverses. `dequantize_planes` builds the fp16
weights the kernels compute. All functions are pure torch, work on CPU or
CUDA tensors and only use views, copies and bit operations.
"""

import torch

PLANE_TYPES = frozenset({12, 14})
BLOCK_BYTES = {12: 144, 14: 210}


def _check(gtype: int, n: int, k: int) -> None:
    if gtype not in PLANE_TYPES:
        raise ValueError(f"GGUF type {gtype} has no plane layout")
    if n % 32 or k % 256 or n <= 0 or k <= 0:
        raise ValueError(f"planes need n % 32 == 0 and k % 256 == 0, got {n}, {k}")


def plane_bytes(gtype: int, n: int, k: int) -> int:
    _check(gtype, n, k)
    return BLOCK_BYTES[gtype] * n * (k // 256)


def _blocks(raw: torch.Tensor, n: int, nb: int, bb: int) -> torch.Tensor:
    # [E, n, nb*bb] -> view [E, T, NB, a, b, c, bb]; lane 16a+4b+c is row 8b+4a+c.
    e = raw.shape[0]
    return raw.view(e, n // 32, 4, 2, 4, nb, bb).permute(0, 1, 5, 3, 2, 4, 6)


def _lanes(flat: torch.Tensor, n: int, nb: int, width: int) -> torch.Tensor:
    # plane bytes [E, T*NB*32*width] -> view [E, T, NB, a, b, c, width]
    return flat.view(flat.shape[0], n // 32, nb, 2, 4, 4, width)


def _code_pairs(src: torch.Tensor):
    # Byte s of a code word pairs nibbles (A[s], B[s]); src [..., 32] -> A, B.
    # View the 32 bytes as (w4, jh2, jl2, p2); s = 2p + jh, jl picks A or B.
    v = src.unflatten(-1, (4, 2, 2, 2))
    return v[..., 0, :].transpose(-1, -2), v[..., 1, :].transpose(-1, -2)


def _move_chunks(x: torch.Tensor, nchunk: int) -> torch.Tensor:
    # [E, T, NB, a, b, c, *chunk(nchunk dims), w, p, jh] -> chunks before a, b, c
    d = list(range(x.dim()))
    return x.permute(*d[:3], *d[6 : 6 + nchunk], *d[3:6], *d[6 + nchunk :])


def _codes_view(flat: torch.Tensor, n: int, nb: int, steps: tuple) -> torch.Tensor:
    # codes [E, T, Sp, 32, 4 words] -> [E, T, NB, *steps, a, b, c, w4, p2, jh2]
    return flat.view(flat.shape[0], n // 32, nb, *steps, 2, 4, 4, 4, 2, 2)


def _pack_codes(qbytes: torch.Tensor, out: torch.Tensor, hdim: int) -> None:
    # qbytes [E,T,NB,a,b,c,chunks...,32]; out has a nibble dim h at hdim.
    nchunk = out.dim() - 10
    a, b = (_move_chunks(x, nchunk) for x in _code_pairs(qbytes))
    for h in range(2):
        lo = (a >> (4 * h)) & 15
        hi = (b >> (4 * h)) & 15
        out.select(hdim, h).copy_(lo | (hi << 4))


def _unpack_codes(qbytes: torch.Tensor, codes: torch.Tensor, hdim: int) -> None:
    nchunk = codes.dim() - 10
    a, b = (_move_chunks(x, nchunk) for x in _code_pairs(qbytes))
    y0, y1 = codes.select(hdim, 0), codes.select(hdim, 1)
    a.copy_((y0 & 15) | ((y1 & 15) << 4))
    b.copy_((y0 >> 4) | (y1 & 0xF0))


def _high_views(qh: torch.Tensor, flat: torch.Tensor, n: int, nb: int):
    # qh [E,T,NB,a,b,c,64] -> [E,T,NB,a,b,c,half2,w2,s0 2,j4,s1 2]
    # high [E,T,G,2,32,4 words] -> [E,T,NB,half2,hf2,a,b,c,st2,w2,s1 2,s0 2]
    src = qh.unflatten(-1, (2, 2, 2, 4, 2))
    dst = flat.view(flat.shape[0], n // 32, nb, 2, 2, 2, 4, 4, 2, 2, 2, 2)
    return src, dst


def _pack_high(qh: torch.Tensor, flat: torch.Tensor, n: int, nb: int) -> None:
    src, dst = _high_views(qh, flat, n, nb)
    for u in range(4):
        t = (src >> (2 * u)) & 3
        byte = t.select(-2, 0) | (t.select(-2, 1) << 2)
        byte |= t.select(-2, 2) << 4
        byte |= t.select(-2, 3) << 6
        # [E,T,NB,a,b,c,half,w,s0,s1] -> [E,T,NB,half,a,b,c,w,s1,s0]
        byte = byte.permute(0, 1, 2, 6, 3, 4, 5, 7, 9, 8)
        dst[:, :, :, :, u >> 1, :, :, :, u & 1].copy_(byte)


def _unpack_high(qh: torch.Tensor, flat: torch.Tensor, n: int, nb: int) -> None:
    src, dst = _high_views(qh, flat, n, nb)
    for j in range(4):
        acc = None
        for u in range(4):
            y = dst[:, :, :, :, u >> 1, :, :, :, u & 1]
            v = ((y >> (2 * j)) & 3) << (2 * u)
            acc = v if acc is None else acc | v
        # [E,T,NB,half,a,b,c,w,s1,s0] -> [E,T,NB,a,b,c,half,w,s0,s1]
        src.select(-2, j).copy_(acc.permute(0, 1, 2, 4, 5, 6, 3, 7, 9, 8))


def _sections(gtype: int, n: int, k: int):
    nb = k // 256
    sizes = [n * k // 2]
    if gtype == 14:
        sizes += [n * k // 4, 16 * n * nb, 2 * n * nb]
    else:
        sizes += [16 * n * nb]
    return sizes


def _walk(
    raw: torch.Tensor, planes: torch.Tensor, gtype: int, n: int, k: int, pack: bool
):
    nb = k // 256
    blk = _blocks(raw, n, nb, BLOCK_BYTES[gtype])
    parts = planes.split(_sections(gtype, n, k), dim=1)
    if gtype == 12:
        # step 2i+h of a block holds nibble h of code bytes 32i..32i+31
        qs = blk[..., 16:144].unflatten(-1, (4, 32))
        codes = _codes_view(parts[0], n, nb, (4, 2))
        (_pack_codes if pack else _unpack_codes)(qs, codes, 4)
        pairs = [(blk[..., 0:16], _lanes(parts[1], n, nb, 16))]
    else:
        # step 4m+2h+u0 holds nibble h of low bytes 64m+32u0..+31
        ql = blk[..., 0:128].unflatten(-1, (2, 2, 32))
        codes = _codes_view(parts[0], n, nb, (2, 2, 2))
        (_pack_codes if pack else _unpack_codes)(ql, codes, 4)
        (_pack_high if pack else _unpack_high)(blk[..., 128:192], parts[1], n, nb)
        pairs = [
            (blk[..., 192:208], _lanes(parts[2], n, nb, 16)),
            (blk[..., 208:210], _lanes(parts[3], n, nb, 2)),
        ]
    for src, dst in pairs:
        (dst.copy_(src) if pack else src.copy_(dst))


def pack_planes(raw: torch.Tensor, gtype: int) -> torch.Tensor:
    """Raw GGUF rows uint8 [E, n, k//256*B] -> planes uint8 [E, P]."""
    e, n, row = raw.shape
    k = row // BLOCK_BYTES.get(gtype, 1) * 256
    if raw.dtype != torch.uint8 or row % BLOCK_BYTES.get(gtype, 1):
        raise ValueError("raw GGUF rows must be uint8 whole blocks")
    planes = torch.empty(
        e, plane_bytes(gtype, n, k), dtype=torch.uint8, device=raw.device
    )
    _walk(raw.contiguous(), planes, gtype, n, k, pack=True)
    return planes


def unpack_planes(planes: torch.Tensor, gtype: int, n: int, k: int) -> torch.Tensor:
    """Planes uint8 [E, P] -> raw GGUF rows uint8 [E, n, k//256*B]."""
    p = plane_bytes(gtype, n, k)
    if planes.dtype != torch.uint8 or planes.shape[1] != p:
        raise ValueError(f"planes must be uint8 [E, {p}]")
    e = planes.shape[0]
    raw = torch.empty(
        e, n, k // 256 * BLOCK_BYTES[gtype], dtype=torch.uint8, device=planes.device
    )
    _walk(raw, planes.contiguous(), gtype, n, k, pack=False)
    return raw


def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def dequantize_planes(
    planes: torch.Tensor, gtype: int, n: int, k: int, dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """Planes -> weights [E, n, k], rounded to fp16 as the kernels do."""
    e = planes.shape[0]
    b = unpack_planes(planes, gtype, n, k).view(e, n, k // 256, BLOCK_BYTES[gtype])
    if gtype == 12:
        d, dmin = _f16(b[..., 0:2]), _f16(b[..., 2:4])
        s12 = b[..., 4:16]
        lo, hi = s12[..., 0:4], s12[..., 8:12]
        sc = torch.cat([lo & 63, (hi & 15) | ((lo >> 6) << 4)], -1)
        mn = torch.cat(
            [s12[..., 4:8] & 63, (hi >> 4) | ((s12[..., 4:8] >> 6) << 4)], -1
        )
        s = (d[..., None] * sc.float()).half().float()
        m = (-dmin[..., None] * mn.float()).half().float()
        qs = b[..., 16:144].unflatten(-1, (4, 32))
        q = torch.stack([qs & 15, qs >> 4], -2).reshape(e, n, -1, 8, 32)
        w = (q.float() * s[..., None] + m[..., None]).half()
    else:
        d = _f16(b[..., 208:210])
        sc = b[..., 192:208].view(torch.int8).float()
        s = (d[..., None] * sc).half().float()
        ql = b[..., 0:128].unflatten(-1, (2, 1, 2, 32))
        low = torch.cat([ql & 15, ql >> 4], -3).flatten(-3, -2)
        qh = b[..., 128:192].unflatten(-1, (2, 1, 32))
        high = torch.cat([(qh >> (2 * u)) & 3 for u in range(4)], -2)
        q = (low | (high << 4)).reshape(e, n, -1, 16, 16)
        w = ((q.float() - 32) * s[..., None]).half()
    return w.reshape(e, n, k).to(dtype)
