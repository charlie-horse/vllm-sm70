# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention for long batches (prefill) on torch SDPA.

The Triton sparse-attention kernel runs on CUDA cores: sm_70 Triton has no
tensor-core path. For a long batch it is faster to attend densely with a
mask that keeps only each row's selected tokens: torch's memory-efficient
SDPA uses the tensor cores. Same arguments and result as
reference.qsa_sparse_attention_ref; it reads the request layout and context
lengths on the host, so it must not run under CUDA-graph capture. Each
query head attends to its KV head's keys through a broadcast view, never a
copy. Kill switch: VLLM_SM70_QWEN4_QSA_PREFILL_SDPA=0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "MIN_ROWS",
    "SWITCH",
    "qsa_sparse_attention_sdpa",
    "row_chunk",
    "use_sdpa",
]

SWITCH = "VLLM_SM70_QWEN4_QSA_PREFILL_SDPA"
# Batches of at least this many rows take this path.
MIN_ROWS = 256
# Query rows per SDPA call, at most.
ROW_CHUNK = 1024
# Mask elements (rows x keys) per SDPA call: fewer rows for long contexts.
# SDPA turns the bool mask into a padded fp16 bias, 2 bytes per element.
MASK_ELEMENTS = 1 << 26


def row_chunk(length: int) -> int:
    """Query rows per SDPA call for a request with ``length`` keys."""
    return max(1, min(ROW_CHUNK, MASK_ELEMENTS // max(length, 1)))


def use_sdpa(num_rows: int, q: torch.Tensor) -> bool:
    """True when a batch of ``num_rows`` rows should take this path."""
    from vllm_sm70 import envs

    if num_rows < MIN_ROWS or not envs.environment_variables()[SWITCH]():
        return False
    return not (q.is_cuda and torch.cuda.is_current_stream_capturing())


def qsa_sparse_attention_sdpa(
    q, k_cache, v_cache, packed, block_table, token_to_req, gate, scale, layout=None
):
    """q, gate [T, Hq, D]; k_cache, v_cache [pages, page_size, Hkv, D];
    packed from qsa_select; rows of one request are contiguous. With a
    kv_nvfp4.PackedKV ``layout``, k_cache is the packed cache and v_cache
    is unused: each request's pages are dequantized to fp16 first."""
    from . import reference as ops

    T, num_heads, _ = q.shape
    hkv = k_cache.shape[2] if layout is None else layout.hkv
    group = num_heads // hkv
    page = k_cache.shape[1]
    out = torch.zeros_like(q)
    if T == 0:
        return out
    sel = packed[:, :-1].long()
    reqs, counts = torch.unique_consecutive(token_to_req, return_counts=True)
    lengths = (
        torch.stack([sel[token_to_req == r].max() for r in reqs]).clamp(min=-1) + 1
    )
    start = 0
    for req, count, length in zip(reqs.tolist(), counts.tolist(), lengths.tolist()):
        rows = slice(start, start + count)
        start += count
        if length == 0:
            continue
        pages = block_table[req, : (length + page - 1) // page].long()
        if layout is None:
            keys = k_cache[pages].flatten(0, 1)[:length]
            values = v_cache[pages].flatten(0, 1)[:length]
        else:
            keys, values = ops.qsa_kv_gather_nvfp4(k_cache, pages, layout)
            keys, values = keys[:length].to(q.dtype), values[:length].to(q.dtype)
        step = row_chunk(length)
        for c0 in range(rows.start, rows.stop, step):
            c1 = min(rows.stop, c0 + step)
            idx = sel[c0:c1]
            valid = (idx >= 0) & (idx < length)
            keep = torch.zeros((c1 - c0, length + 1), dtype=torch.bool, device=q.device)
            keep.scatter_(1, torch.where(valid, idx, length), True)
            keep = keep[:, :length]
            for h in range(keys.shape[1]):
                heads = slice(h * group, (h + 1) * group)
                shape = (1, group, length, keys.shape[-1])
                attn = F.scaled_dot_product_attention(
                    q[c0:c1, heads].transpose(0, 1)[None],
                    keys[None, None, :, h].expand(shape),
                    values[None, None, :, h].expand(shape),
                    attn_mask=keep[None, None],
                    scale=scale,
                )[0].transpose(0, 1)
                attn = torch.where(keep.any(-1)[:, None, None], attn, 0.0)
                gated = attn.float() * torch.sigmoid(gate[c0:c1, heads].float())
                out[c0:c1, heads] = gated.to(q.dtype)
    return out
