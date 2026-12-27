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

``route`` splits a batch by request: a request with at least MIN_ROWS rows
(a prompt chunk) takes SDPA, the rest take the sparse-attention op. Kill
switch: VLLM_SM70_QWEN4_QSA_ROUTE_ROWS=0 picks one path for the whole batch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "MIN_ROWS",
    "ROUTE_SWITCH",
    "SWITCH",
    "qsa_sparse_attention_sdpa",
    "route",
    "route_enabled",
    "row_chunk",
    "use_sdpa",
]

SWITCH = "VLLM_SM70_QWEN4_QSA_PREFILL_SDPA"
ROUTE_SWITCH = "VLLM_SM70_QWEN4_QSA_ROUTE_ROWS"
# Batches of at least this many rows take this path; with routing, requests
# of at least this many rows.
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


def route_enabled() -> bool:
    """False when VLLM_SM70_QWEN4_QSA_ROUTE_ROWS=0. Read per call."""
    from vllm_sm70 import envs

    return envs.environment_variables()[ROUTE_SWITCH]()


def route(spans, num_rows: int, q: torch.Tensor):
    """Runs (start, stop, sdpa_spans) covering rows [0, num_rows) in order.
    ``spans`` are the batch's qsa_backend.Span; sdpa_spans holds the spans
    of a run for SDPA, None for a run for the sparse-attention op (short
    requests and padding rows). None when SDPA is off or the spans do not
    tile the rows in order."""
    if not use_sdpa(MIN_ROWS, q):
        return None
    runs: list[list] = []
    at = 0
    for s in spans:
        if s.start < at or s.start + s.rows > num_rows:
            return None
        long = s.rows >= MIN_ROWS
        if s.start > at:
            _extend(runs, at, s.start, False, None)
        _extend(runs, s.start, s.start + s.rows, long, s)
        at = s.start + s.rows
    if at < num_rows:
        _extend(runs, at, num_rows, False, None)
    return [(a, b, tuple(sp) if long else None) for a, b, long, sp in runs]


def _extend(runs: list, start: int, stop: int, long: bool, span) -> None:
    if runs and runs[-1][2] == long:
        runs[-1][1] = stop
    else:
        runs.append([start, stop, long, []])
    if long:
        runs[-1][3].append(span)


def _lengths(sel, token_to_req) -> list[tuple[int, int, int]]:
    """(req, rows, keys) per request, keys from the selections (host sync)."""
    reqs, counts = torch.unique_consecutive(token_to_req, return_counts=True)
    lengths = (
        torch.stack([sel[token_to_req == r].max() for r in reqs]).clamp(min=-1) + 1
    )
    return list(zip(reqs.tolist(), counts.tolist(), lengths.tolist()))


def qsa_sparse_attention_sdpa(
    q, k_cache, v_cache, packed, block_table, token_to_req, gate, scale,
    layout=None, spans=None,
):  # fmt: skip
    """q, gate [T, Hq, D]; k_cache, v_cache [pages, page_size, Hkv, D];
    packed from qsa_select; rows of one request are contiguous. With a
    kv_nvfp4.PackedKV ``layout``, k_cache is the packed cache and v_cache
    is unused: each request's pages are dequantized to fp16 first.
    ``spans`` (qsa_backend.Span, row 0 = row 0 of q) give each request's
    rows and keys on the host; a span with keys -1, or no spans, reads the
    keys from the selections instead."""
    from . import reference as ops

    T, num_heads, _ = q.shape
    hkv = k_cache.shape[2] if layout is None else layout.hkv
    group = num_heads // hkv
    page = k_cache.shape[1]
    out = torch.zeros_like(q)
    if T == 0:
        return out
    sel = packed[:, :-1].long()
    if spans is None:
        plan = _lengths(sel, token_to_req)
    else:
        plan = []
        for s in spans:
            keys = s.keys
            if keys < 0:
                keys = int(sel[s.start : s.start + s.rows].max().clamp(min=-1)) + 1
            plan.append((s.req, s.rows, min(keys, block_table.shape[1] * page)))
    start = 0
    for req, count, length in plan:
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
