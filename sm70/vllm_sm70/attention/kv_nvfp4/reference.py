# SPDX-License-Identifier: Apache-2.0
"""Torch references of the paged NVFP4 KV ops in kernels.py.

The cache is upstream's logical [blocks, hkv, block_size, head_bytes] uint8
view (format.KVHeads). Token t of a request sits in block
``block_table[t // block_size]`` at slot ``t % block_size``.
A **window** (left, right) is vLLM's: a query at position p sees key j when
p - j <= left and j - p <= right; -1 means no bound on that side.
"""

from __future__ import annotations

import torch

from .format import KVHeads

__all__ = ["paged_attention_ref", "reshape_and_cache_ref", "visible"]


def reshape_and_cache_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    heads: KVHeads,
) -> None:
    """Quantize key, value [T, hkv, d] into the cache at slot_mapping [T]
    (block * block_size + slot); negative slots are skipped."""
    n = key.shape[0]
    slots = slot_mapping[:n].long()
    live = slots >= 0
    slots = slots[live]
    bs = cache.shape[2]
    rows = heads.pack(key[:n][live], value[:n][live])  # [t, hkv, head_bytes]
    cache[slots // bs, :, slots % bs] = rows


def visible(
    pos: torch.Tensor, keys: torch.Tensor, causal: bool, window: tuple[int, int]
) -> torch.Tensor:
    """bool [len(pos), len(keys)]: which keys each query position sees."""
    left, right = window
    dist = pos[:, None] - keys[None, :]
    ok = torch.ones_like(dist, dtype=torch.bool)
    if causal:
        ok &= dist >= 0
    elif right >= 0:
        ok &= -dist <= right
    if left >= 0:
        ok &= dist <= left
    return ok


def paged_attention_ref(
    q: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    heads: KVHeads,
    *,
    scale: float,
    causal: bool = True,
    window: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    """Attention of q [G, M, Hq, d] (the last M tokens of each of G requests)
    over the request's first seq_lens[g] cached tokens, in q's dtype.
    Rows that see no key are 0."""
    G, M, Hq, d = q.shape
    group = Hq // heads.hkv
    bs = cache.shape[2]
    out = torch.zeros_like(q)
    for g in range(G):
        n = int(seq_lens[g])
        if n == 0:
            continue
        keys = torch.arange(n, device=q.device)
        blocks = block_table[g, keys // bs].long()
        k, v = heads.unpack(cache[blocks, :, keys % bs], torch.float32)
        pos = n - M + torch.arange(M, device=q.device)
        mask = visible(pos, keys, causal, window)  # [M, n]
        qg = q[g].float()  # [M, Hq, d]
        kh = k.repeat_interleave(group, dim=1)  # [n, Hq, d]
        vh = v.repeat_interleave(group, dim=1)
        s = torch.einsum("mhd,nhd->hmn", qg, kh) * scale
        s = s.masked_fill(~mask[None], float("-inf"))
        p = torch.softmax(s, -1).nan_to_num(0.0)
        out[g] = torch.einsum("hmn,nhd->mhd", p, vh).to(q.dtype)
    return out
