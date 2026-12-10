# SPDX-License-Identifier: Apache-2.0
"""NVFP4 KV cache for the Qwen4 QSA layer: the format, the row layout and
torch references for writing and reading it.

NVFP4 stores each group of 16 values as 4-bit floats (E2M1: 0, 0.5, 1, 1.5,
2, 3, 4, 6 and their negatives) times one 8-bit float scale per group
(E4M3), times a fixed per-tensor scale. Rounding is to nearest, ties to
even; a value past the group's range is clamped.

One cache row holds one token of one layer (``PackedKV``): for each KV head
its K and V (data, then scales), then the raw indexer key (fp16, or NVFP4),
then a 1/R share of the pooled indexer key of the token's block (fp16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = [
    "E2M1_VALUES",
    "GROUP",
    "PackedKV",
    "e2m1_decode",
    "e2m1_encode",
    "e4m3_decode",
    "e4m3_encode",
    "nvfp4_dequantize",
    "nvfp4_quantize",
]

GROUP = 16
E4M3_MAX_CODE = 0x7E  # 448
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Per-tensor scales of K, V and the raw indexer key.
K_SCALE = 1.0
V_SCALE = 1.0
INDEX_SCALE = 1.0
# Pooled keys start on a 16-byte boundary and rows are a multiple of 32 bytes,
# so the fp16 row stride is a multiple of 16 and Triton uses vector loads.
_POOL_ALIGN = 16
_ROW_ALIGN = 32


def _rne(y: torch.Tensor) -> torch.Tensor:
    """Round fp32 values in [0, 2**22) to the nearest integer, ties to even."""
    magic = torch.tensor(2.0**23, dtype=torch.float32, device=y.device)
    return (y.float() + magic) - magic


def e4m3_encode(x: torch.Tensor) -> torch.Tensor:
    """E4M3 codes (uint8) of fp32 values >= 0, rounded to nearest even and
    clamped to 448."""
    x = x.float().clamp(0.0, 448.0)
    sub = _rne(x * 512.0).to(torch.int32)  # below 2**-6: steps of 2**-9
    bits = x.view(torch.int32)
    exp = (bits >> 23) - 127
    mant = bits & 0x7FFFFF
    q = (mant + 0x7FFFF + ((mant >> 20) & 1)) >> 20
    normal = ((exp + 7) << 3) + q
    code = torch.where(x < 2.0**-6, sub, normal)
    return code.clamp(0, E4M3_MAX_CODE).to(torch.uint8)


def e4m3_decode(code: torch.Tensor) -> torch.Tensor:
    """fp32 values of E4M3 codes (sign ignored: scales are >= 0)."""
    c = code.to(torch.int32)
    exp = (c >> 3) & 15
    mant = c & 7
    normal = (((exp + 120) << 23) | (mant << 20)).view(torch.float32)
    return torch.where(exp == 0, mant.float() * 2.0**-9, normal)


def e2m1_encode(v: torch.Tensor) -> torch.Tensor:
    """E2M1 codes (int32, 0-15) of fp32 values, clamped to +-6."""
    a = v.abs()
    mag = (
        (a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int()
        + (a >= 1.75).int() + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int()
    )  # fmt: skip
    return mag + 8 * ((v < 0) & (mag > 0)).int()


def e2m1_decode(code: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=code.device)
    c = code.long()
    mag = lut[c & 7]
    return torch.where((c & 8) != 0, -mag, mag)


def nvfp4_quantize(
    x: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., n] (n a multiple of 16) -> (data uint8 [..., n/2], scales
    uint8 [..., n/16]). Byte j of data holds element 2j in its low 4 bits and
    element 2j+1 in its high 4 bits. ``scale`` is the per-tensor scale."""
    n = x.shape[-1]
    groups = x.float().unflatten(-1, (n // GROUP, GROUP))
    amax = groups.abs().amax(-1)
    sc = e4m3_encode(amax * (1.0 / (6.0 * scale)))
    s = e4m3_decode(sc) * scale
    v = torch.where(s[..., None] > 0, groups / s[..., None], 0.0)
    code = e2m1_encode(v).flatten(-2)
    data = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return data, sc


def nvfp4_dequantize(
    data: torch.Tensor, scales: torch.Tensor, scale: float
) -> torch.Tensor:
    """fp32 [..., n] from nvfp4_quantize's (data, scales)."""
    d = data.to(torch.int32)
    vals = torch.stack((e2m1_decode(d & 15), e2m1_decode(d >> 4)), -1).flatten(-2)
    s = e4m3_decode(scales) * scale
    return (vals.unflatten(-1, (-1, GROUP)) * s[..., None]).flatten(-2)


@dataclass(frozen=True)
class PackedKV:
    """Byte layout of one packed cache row, and its references.

    The cache is uint8 [pages, page_size, row_bytes]. Per KV head h, at
    ``h * head_bytes``: K data, K scales, V data, V scales. Then the raw
    indexer key at ``raw_off`` and, at ``pool_off``, dims
    [i * di / R, (i + 1) * di / R) of the pooled key of the token's block,
    where i is the token's index in its block of R.
    """

    hkv: int
    d: int
    di: int
    ratio: int
    index_fp4: bool = False
    k_scale: float = K_SCALE
    v_scale: float = V_SCALE
    index_scale: float = INDEX_SCALE

    def __post_init__(self):
        if self.d % GROUP or self.di % GROUP or (2 * self.di) % (2 * self.ratio):
            raise ValueError("NVFP4 KV needs head sizes divisible by 16 and by R")
        for s in (self.k_scale, self.v_scale, self.index_scale):
            # A power of two keeps every dequantized value exact in fp16.
            if s <= 0 or math.frexp(s)[0] != 0.5:
                raise ValueError(f"NVFP4 per-tensor scale {s} is not a power of 2")

    @property
    def side_bytes(self) -> int:
        return self.d // 2 + self.d // GROUP

    @property
    def head_bytes(self) -> int:
        return 2 * self.side_bytes

    @property
    def raw_off(self) -> int:
        return self.hkv * self.head_bytes

    @property
    def raw_bytes(self) -> int:
        if self.index_fp4:
            return self.di // 2 + self.di // GROUP
        return 2 * self.di

    @property
    def pool_off(self) -> int:
        end = self.raw_off + self.raw_bytes
        return -(-end // _POOL_ALIGN) * _POOL_ALIGN

    @property
    def pool_dims(self) -> int:
        return self.di // self.ratio

    @property
    def row_bytes(self) -> int:
        end = self.pool_off + 2 * self.pool_dims
        return -(-end // _ROW_ALIGN) * _ROW_ALIGN

    # --- references ------------------------------------------------------

    def write_kv(self, cache, pg, row, k, v) -> None:
        """Quantize k, v [T, hkv, d] into rows (pg, row) [T]."""
        sb, half = self.side_bytes, self.d // 2
        for h in range(self.hkv):
            base = h * self.head_bytes
            for side, x, s in ((0, k, self.k_scale), (1, v, self.v_scale)):
                data, sc = nvfp4_quantize(x[:, h], s)
                o = base + side * sb
                cache[pg, row, o : o + half] = data
                cache[pg, row, o + half : o + sb] = sc

    def write_raw(self, cache, pg, row, raw) -> None:
        """Store raw indexer keys [T, di]."""
        o = self.raw_off
        if self.index_fp4:
            data, sc = nvfp4_quantize(raw, self.index_scale)
            cache[pg, row, o : o + self.di // 2] = data
            cache[pg, row, o + self.di // 2 : o + self.raw_bytes] = sc
        else:
            c16 = cache.view(torch.float16)
            c16[pg, row, o // 2 : o // 2 + self.di] = raw.to(torch.float16)

    def read_raw(self, cache, pg, row) -> torch.Tensor:
        """Raw indexer keys at rows (pg, row) as fp32 [..., di]."""
        o = self.raw_off
        if self.index_fp4:
            data = cache[pg, row, o : o + self.di // 2]
            sc = cache[pg, row, o + self.di // 2 : o + self.raw_bytes]
            return nvfp4_dequantize(data, sc, self.index_scale)
        return cache.view(torch.float16)[pg, row, o // 2 : o // 2 + self.di].float()

    def write_pooled(self, cache, pg, first_row, pooled) -> None:
        """Spread pooled keys [T, di] over rows first_row .. first_row + R - 1."""
        c16 = cache.view(torch.float16)
        o, q = self.pool_off // 2, self.pool_dims
        parts = pooled.to(torch.float16).unflatten(-1, (self.ratio, q))
        for i in range(self.ratio):
            c16[pg, first_row + i, o : o + q] = parts[:, i]

    def pooled_view(self, cache: torch.Tensor) -> torch.Tensor:
        """fp16 view [pages, page_size / R, R, di / R] of the pooled keys:
        block b of a page is [b] flattened over its last two dims."""
        c16 = cache.view(torch.float16)
        pages, page, _ = c16.shape
        o, q = self.pool_off // 2, self.pool_dims
        s0, s1, s2 = c16.stride()
        return c16.as_strided(
            (pages, page // self.ratio, self.ratio, q),
            (s0, s1 * self.ratio, s1, s2),
            c16.storage_offset() + o,
        )

    def read_kv(
        self, cache: torch.Tensor, dtype: torch.dtype = torch.float16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized K, V [..., hkv, d] in ``dtype`` of rows cache [..., C]."""
        sb, half = self.side_bytes, self.d // 2
        ks, vs = [], []
        for h in range(self.hkv):
            base = h * self.head_bytes
            for side, out, s in ((0, ks, self.k_scale), (1, vs, self.v_scale)):
                o = base + side * sb
                x = nvfp4_dequantize(
                    cache[..., o : o + half], cache[..., o + half : o + sb], s
                )
                out.append(x.to(dtype))
        return torch.stack(ks, -2), torch.stack(vs, -2)
