# SPDX-License-Identifier: Apache-2.0
"""The NVFP4 KV format and the per-head byte layout, with torch references.

NVFP4 stores each group of 16 values as 4-bit floats (E2M1: 0, 0.5, 1, 1.5,
2, 3, 4, 6 and their negatives) times one 8-bit float scale per group
(E4M3), times a fixed per-tensor scale. Rounding is to nearest, ties to
even; a value past the group's range is clamped.

One token of one KV head takes ``KVHeads.head_bytes`` bytes: K data, K
scales, V data, V scales (``d/2 + d/16`` bytes per side).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = [
    "E2M1_VALUES",
    "GROUP",
    "K_SCALE",
    "V_SCALE",
    "KVHeads",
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
# Per-tensor scales of K and V.
K_SCALE = 1.0
V_SCALE = 1.0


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


def check_scale(s: float) -> None:
    # A power of two keeps every dequantized value exact in fp16.
    if s <= 0 or math.frexp(s)[0] != 0.5:
        raise ValueError(f"NVFP4 per-tensor scale {s} is not a power of 2")


@dataclass(frozen=True)
class KVHeads:
    """Byte layout of the K and V of ``hkv`` heads of size ``d`` for one
    token: head h at ``h * head_bytes`` holds K data, K scales, V data, V
    scales. ``pack`` and ``unpack`` are its references."""

    hkv: int
    d: int
    k_scale: float = K_SCALE
    v_scale: float = V_SCALE

    def __post_init__(self):
        if self.d % GROUP:
            raise ValueError("NVFP4 KV needs head sizes divisible by 16")
        check_scale(self.k_scale)
        check_scale(self.v_scale)

    @property
    def side_bytes(self) -> int:
        return self.d // 2 + self.d // GROUP

    @property
    def head_bytes(self) -> int:
        return 2 * self.side_bytes

    def pack(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """uint8 [..., hkv, head_bytes] of k, v [..., hkv, d]."""
        parts = []
        for x, s in ((k, self.k_scale), (v, self.v_scale)):
            parts += nvfp4_quantize(x, s)
        return torch.cat(parts, -1)

    def unpack(
        self, rows: torch.Tensor, dtype: torch.dtype = torch.float16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """K, V [..., hkv, d] in ``dtype`` of rows [..., hkv, head_bytes]."""
        sb, half = self.side_bytes, self.d // 2
        out = []
        for side, s in ((0, self.k_scale), (1, self.v_scale)):
            o = side * sb
            x = nvfp4_dequantize(rows[..., o : o + half], rows[..., o + half : o + sb], s)
            out.append(x.to(dtype))
        return out[0], out[1]
