# SPDX-License-Identifier: Apache-2.0
"""NVFP4 KV cache for the Qwen4 QSA layer: the row layout and torch
references for writing and reading it. The format itself is
vllm_sm70/attention/kv_nvfp4/format.py.

One cache row holds one token of one layer (``PackedKV``): for each KV head
its K and V (data, then scales), then the raw indexer key (fp16, or NVFP4),
then a 1/R share of the pooled indexer key of the token's block (fp16).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_sm70.attention.kv_nvfp4.format import (
    E2M1_VALUES,
    GROUP,
    K_SCALE,
    V_SCALE,
    KVHeads,
    check_scale,
    e2m1_decode,
    e2m1_encode,
    e4m3_decode,
    e4m3_encode,
    nvfp4_dequantize,
    nvfp4_quantize,
)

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

# Per-tensor scale of the raw indexer key.
INDEX_SCALE = 1.0
# Pooled keys start on a 16-byte boundary and rows are a multiple of 32 bytes,
# so the fp16 row stride is a multiple of 16 and Triton uses vector loads.
_POOL_ALIGN = 16
_ROW_ALIGN = 32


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
            check_scale(s)

    @property
    def heads(self) -> KVHeads:
        return KVHeads(self.hkv, self.d, self.k_scale, self.v_scale)

    @property
    def side_bytes(self) -> int:
        return self.heads.side_bytes

    @property
    def head_bytes(self) -> int:
        return self.heads.head_bytes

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
        cache[pg, row, : self.raw_off] = self.heads.pack(k, v).flatten(-2)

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
        rows = cache[..., : self.raw_off].unflatten(-1, (self.hkv, self.head_bytes))
        return self.heads.unpack(rows, dtype)
