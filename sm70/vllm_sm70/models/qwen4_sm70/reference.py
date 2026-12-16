# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA, indexer and PLE ops for SM70: one entry point per op.

QSA is Qwen4's sparse attention: an indexer scores blocks of
``compress_ratio`` past tokens, and each query attends only to the best
blocks plus the newest, incomplete block (the "tail"). Each op has a torch
reference here (``*_ref``). A GPU kernel (qsa_triton.py, loaded on the
first CUDA call, or ``register_kernel(name, fn)``) has the same arguments
and result; the entry point calls it when every tensor argument is on CUDA
and VLLM_SM70_QWEN4_KERNELS is not 0. Shapes and semantics of each op are in
the docstring of its reference. The ``*_nvfp4`` ops take the packed NVFP4
cache of kv_nvfp4.py instead of fp16 key and value caches.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch

logger = logging.getLogger("vllm.sm70")

__all__ = [
    "OP_NAMES",
    "ngram_q51_gather",
    "ple_gate",
    "ple_gate_ref",
    "ple_short_conv",
    "ple_short_conv_ref",
    "pool_block_keys",
    "qsa_index_scores",
    "qsa_index_scores_ref",
    "qsa_index_select",
    "qsa_kv_gather_nvfp4",
    "qsa_kv_gather_nvfp4_ref",
    "qsa_prepare",
    "qsa_prepare_nvfp4",
    "qsa_prepare_nvfp4_ref",
    "qsa_prepare_ref",
    "qsa_select",
    "qsa_select_ref",
    "qsa_sparse_attention",
    "qsa_sparse_attention_nvfp4",
    "qsa_sparse_attention_nvfp4_ref",
    "qsa_sparse_attention_ref",
    "register_kernel",
    "rope_1d",
]

OP_NAMES = (
    "qsa_prepare",
    "qsa_index_scores",
    "qsa_select",
    "qsa_sparse_attention",
    "ple_gate",
    "ple_short_conv",
    "ngram_q51_gather",
    "qsa_prepare_nvfp4",
    "qsa_sparse_attention_nvfp4",
    "qsa_kv_gather_nvfp4",
)
_KERNELS: dict[str, Callable[..., Any]] = {}
_kernels_loaded = False
# Query rows per step of the dense references (bounds their fp32 scratch).
_ROW_CHUNK = 256
# Query rows per qsa_index_select step: bounds its fp32 scores, rows x width.
SELECT_ROW_CHUNK = 2048


def register_kernel(name: str, fn: Callable[..., Any] | None) -> None:
    """Use ``fn`` for op ``name``; None removes it (back to the reference)."""
    if name not in OP_NAMES:
        raise ValueError(f"unknown Qwen4 op {name!r}; expected one of {OP_NAMES}")
    if fn is None:
        _KERNELS.pop(name, None)
    else:
        _KERNELS[name] = fn


def _pick(name: str, ref: Callable[..., Any], args: tuple) -> Callable[..., Any]:
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_KERNELS:
        return ref
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    if not tensors or not all(_on_cuda(t) for t in tensors):
        return ref
    _load_kernels()
    return _KERNELS.get(name, ref)


def _load_kernels() -> None:
    """Once, on the first CUDA call: add the kernels of qsa_select_triton,
    qsa_triton, ple_triton and qsa_prepare_triton.

    A name that already has a kernel keeps it. Without Triton the ops stay
    on their references.
    """
    global _kernels_loaded
    if _kernels_loaded:
        return
    _kernels_loaded = True
    try:
        from . import ple_triton, qsa_prepare_triton, qsa_select_triton, qsa_triton
    except ImportError:
        logger.warning(
            "vllm_sm70: Qwen4 QSA kernels unavailable; torch references run."
        )
        return

    def add(name: str, fn: Callable[..., Any]) -> None:
        _KERNELS.setdefault(name, fn)

    names = qsa_select_triton.register(add) + qsa_triton.register(add)
    names += ple_triton.register(add)
    names += qsa_prepare_triton.register(add)
    logger.info("vllm_sm70: Qwen4 kernels registered: %s", ", ".join(names) or "none")


def _on_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda


def _rms_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` over the last dim."""
    x = x.float()
    return (
        x
        * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        * (1.0 + weight.float())
    )


def _dense_pages(cache: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """Cache rows of one request in token order: [pages*page_size, ...]."""
    return cache[pages.long()].flatten(0, 1)


def pool_block_keys(
    raw_keys: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    rope: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    first_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pooled indexer key of each complete block.

    raw_keys [n, R, Di]: the R raw indexer keys of each block (no norm, no
    RoPE). Returns [n, Di] in raw_keys' dtype: the mean, RMS-normed with
    ``norm_weight`` (Gemma style, 1 + w), then ``rope(keys, first_positions)``
    when given, where first_positions is the position of each block's first
    token.
    """
    pooled = _rms_gemma(raw_keys.float().mean(1), norm_weight, eps)
    pooled = pooled.to(raw_keys.dtype)
    if rope is not None:
        pooled = rope(pooled, first_positions)
    return pooled


def rope_1d(
    cos_sin_cache: torch.Tensor,
    rot: int,
    neox: bool,
    positions: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """RoPE on the first ``rot`` dims of x [T, H, D] at 1D positions, in fp32,
    returned in x's dtype. cos_sin_cache [max_pos, rot]: cos, then sin."""
    cos, sin = cos_sin_cache[positions.long()].float().chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    xr = x[..., :rot].float()
    if neox:
        x1, x2 = xr.chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    else:
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        out = out.flatten(-2)
    return torch.cat((out.to(x.dtype), x[..., rot:]), dim=-1)


def qsa_prepare_ref(
    projected_qk: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    rot: int,
    neox: bool,
    ratio: int,
) -> torch.Tensor:
    """Write a step's keys into the QSA cache; return its indexer queries.

    projected_qk [T, (Hi + 1) * Di]: Hi indexer query heads, then the raw
    indexer key. k, v [T, Hkv, D]; slots [T] (-1: padding row); key_cache,
    value_cache [pages, page_size, Hkv + 1, D]. Writes k, v to heads < Hkv
    and the raw key to head Hkv of key_cache. A token that completes a block
    of ``ratio`` tokens writes the block's pooled key (pool_block_keys, RoPE
    at the block's first position) to head Hkv of value_cache at the block's
    first token. Padding rows, and tokens that complete no block, write into
    page 0, vLLM's null block, which no request owns. Returns the queries
    [T, Hi, Di]: Gemma RMS-normed, then RoPE. No host sync: graph-safe.
    """
    n = projected_qk.shape[0]
    di = k_norm_w.numel()
    hkv = k.shape[1]
    page = key_cache.shape[1]
    pos = positions.long()
    q_idx, raw_k = projected_qk.split([projected_qk.shape[1] - di, di], dim=-1)
    q_idx = _rms_gemma(q_idx.reshape(n, -1, di), q_norm_w, eps).to(k.dtype)
    q_idx = rope_1d(cos_sin_cache, rot, neox, pos, q_idx)

    live = slots >= 0
    slot = torch.where(live, slots.long(), 0)
    pg, row = slot // page, slot % page
    key_cache[pg, row, :hkv] = k.to(key_cache.dtype)
    value_cache[pg, row, :hkv] = v.to(value_cache.dtype)
    key_cache[pg, row, hkv, :di] = raw_k.to(key_cache.dtype)

    done = live & ((pos + 1) % ratio == 0)
    first = (pos - (ratio - 1)).clamp(min=0)
    members = first[:, None] + torch.arange(ratio, device=pos.device)
    req = token_to_req.long()
    m_pg = block_table[req[:, None], members // page].long()
    pooled = pool_block_keys(
        key_cache[m_pg, members % page, hkv, :di],
        k_norm_w,
        eps,
        lambda x, p: rope_1d(cos_sin_cache, rot, neox, p, x[:, None])[:, 0],
        first,
    )
    dst_pg = torch.where(done, m_pg[:, 0], 0)
    dst_row = torch.where(done, first % page, 0)
    value_cache[dst_pg, dst_row, hkv, :di] = pooled.to(value_cache.dtype)
    return q_idx


def qsa_prepare_nvfp4_ref(
    projected_qk, k, v, slots, positions, token_to_req, block_table, cache,
    q_norm_w, k_norm_w, cos_sin_cache, eps, rot, neox, ratio, layout,
) -> torch.Tensor:  # fmt: skip
    """qsa_prepare_ref on the packed cache [pages, page_size, row_bytes] of
    ``layout`` (kv_nvfp4.PackedKV): k, v and the raw key go to the token's
    row, a completed block's pooled key to the R rows of that block.
    Padding rows and tokens that complete no block write into page 0."""
    n = projected_qk.shape[0]
    di = k_norm_w.numel()
    page = cache.shape[1]
    pos = positions.long()
    q_idx, raw_k = projected_qk.split([projected_qk.shape[1] - di, di], dim=-1)
    q_idx = _rms_gemma(q_idx.reshape(n, -1, di), q_norm_w, eps).to(k.dtype)
    q_idx = rope_1d(cos_sin_cache, rot, neox, pos, q_idx)

    live = slots >= 0
    slot = torch.where(live, slots.long(), 0)
    pg, row = slot // page, slot % page
    layout.write_kv(cache, pg, row, k, v)
    layout.write_raw(cache, pg, row, raw_k)

    done = live & ((pos + 1) % ratio == 0)
    first = (pos - (ratio - 1)).clamp(min=0)
    members = first[:, None] + torch.arange(ratio, device=pos.device)
    req = token_to_req.long()
    m_pg = block_table[req[:, None], members // page].long()
    raw = layout.read_raw(cache, m_pg, members % page).to(k.dtype)
    pooled = pool_block_keys(
        raw,
        k_norm_w,
        eps,
        lambda x, p: rope_1d(cos_sin_cache, rot, neox, p, x[:, None])[:, 0],
        first,
    )
    dst_pg = torch.where(done, m_pg[:, 0], 0)
    dst_row = torch.where(done, first % page, 0)
    layout.write_pooled(cache, dst_pg, dst_row, pooled)
    return q_idx


def qsa_sparse_attention_nvfp4_ref(
    q, cache, packed, block_table, token_to_req, gate, scale, layout
) -> torch.Tensor:
    """qsa_sparse_attention_ref over the K and V of the packed cache."""
    k_cache, v_cache = layout.read_kv(cache, q.dtype)
    return qsa_sparse_attention_ref(
        q, k_cache, v_cache, packed, block_table, token_to_req, gate, scale
    )


def qsa_kv_gather_nvfp4_ref(
    cache: torch.Tensor, pages: torch.Tensor, layout
) -> tuple[torch.Tensor, torch.Tensor]:
    """K, V fp16 [len(pages) * page_size, hkv, d] of the given pages, in
    order."""
    rows = cache[pages.long()].flatten(0, 1)
    return layout.read_kv(rows, torch.float16)


def qsa_index_scores_ref(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Score every complete block for every query row.

    q [T, Hi, Di] (normed, RoPE'd indexer queries); pooled_k_cache
    [pages, page_size, Di] or [pages, page_size, P, Di / P], block j of request r at page block_table[r, j //
    page_size]; visible_blocks [T]. Returns fp32 [T, width]:
    sum over heads of relu(q . k_block) for block < visible_blocks[t], -inf
    elsewhere.
    """
    num_rows = q.shape[0]
    scores = torch.full(
        (num_rows, width), float("-inf"), dtype=torch.float32, device=q.device
    )
    if num_rows == 0 or width == 0:
        return scores
    cols = torch.arange(width, device=q.device)
    for req in torch.unique(token_to_req).tolist():
        rows = (token_to_req == req).nonzero().flatten()
        keys = _dense_pages(pooled_k_cache, block_table[req]).float()
        keys = keys.reshape(keys.shape[0], -1)
        n = min(width, keys.shape[0])
        dots = torch.einsum("thd,bd->thb", q[rows].float(), keys[:n])
        part = dots.clamp_min(0.0).sum(1)
        live = cols[:n][None, :] < visible_blocks[rows].long()[:, None]
        scores[rows, :n] = torch.where(live, part, float("-inf"))
    return scores


def qsa_select_ref(
    scores: torch.Tensor,
    visible_blocks: torch.Tensor,
    positions: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Top blocks plus the tail, as request-relative token positions.

    Returns int32 [T, token_topk + R - 1 + 1]. Per row: the tokens of the
    min(visible, token_topk // R) best-scoring visible blocks, then the tail
    tokens ((pos + 1) // R * R .. pos), then -1. The last column is the
    count of valid entries. This is vLLM's packed selection layout.
    """
    ratio = compress_ratio
    block_topk = token_topk // ratio
    width = token_topk + ratio - 1
    num_rows = scores.shape[0]
    device = scores.device
    k = min(block_topk, scores.shape[1])
    if k > 0:
        top = torch.topk(scores, k, dim=1).indices
    else:
        top = torch.zeros((num_rows, 1), dtype=torch.long, device=device)
    n_blocks = torch.clamp(visible_blocks.long(), max=k)
    expanded = n_blocks * ratio
    pos = positions.long()
    tail_start = (pos + 1) // ratio * ratio
    tail_count = pos + 1 - tail_start

    cols = torch.arange(width, device=device)[None, :]
    is_block = cols < expanded[:, None]
    rank = torch.clamp(cols // ratio, max=top.shape[1] - 1).expand(num_rows, -1)
    block_tok = torch.gather(top, 1, rank) * ratio + cols % ratio
    tail_off = cols - expanded[:, None]
    is_tail = ~is_block & (tail_off < tail_count[:, None])
    token = torch.where(is_block, block_tok, tail_start[:, None] + tail_off)
    out = torch.where(is_block | is_tail, token, -1).to(torch.int32)
    count = (expanded + tail_count).to(torch.int32)
    return torch.cat([out, count[:, None]], dim=1)


def qsa_sparse_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    packed: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Gated GQA over the selected tokens only, computed densely with a mask.

    q, gate [T, Hq, D]; k_cache, v_cache [pages, page_size, Hkv, D]; packed
    from qsa_select. Per row and head: softmax(scale * q.K) @ V over the
    valid entries of packed[t, :-1], rounded to q's dtype, times
    sigmoid(gate) in fp32, rounded again. A row with no entries gives zeros.
    """
    num_heads = q.shape[1]
    group = num_heads // k_cache.shape[2]
    out = torch.zeros_like(q)
    sel = packed[:, :-1].long()
    for req in torch.unique(token_to_req).tolist():
        req_rows = (token_to_req == req).nonzero().flatten()
        keys = _dense_pages(k_cache, block_table[req]).float()
        values = _dense_pages(v_cache, block_table[req]).float()
        keys = keys.repeat_interleave(group, dim=1)  # [L, Hq, D]
        values = values.repeat_interleave(group, dim=1)
        length = keys.shape[0]
        for start in range(0, req_rows.numel(), _ROW_CHUNK):
            rows = req_rows[start : start + _ROW_CHUNK]
            idx = sel[rows]
            valid = (idx >= 0) & (idx < length)
            keep = torch.zeros(
                (rows.numel(), length + 1), dtype=torch.bool, device=q.device
            )
            keep.scatter_(1, torch.where(valid, idx, length), True)
            keep = keep[:, :length]
            logits = torch.einsum("thd,lhd->thl", q[rows].float(), keys) * scale
            logits = logits.masked_fill(~keep[:, None, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1).nan_to_num(0.0)
            attn = torch.einsum("thl,lhd->thd", probs, values).to(q.dtype)
            gated = attn.float() * torch.sigmoid(gate[rows].float())
            out[rows] = gated.to(q.dtype)
    return out


def ple_gate_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PLE gate of each of the HC streams; returns (gated, normed).

    key, hidden [T, HC*H]; value [T, H]. Per stream: g = sigmoid(signed
    sqrt(rms(key) . rms(hidden) / sqrt(H))), gated = g * value,
    normed = rms(gated). Rounds to the input dtype at the same steps as
    vLLM's Triton kernel (UP models/qwen4_exp/common/ops/ple.py:185-240).
    """
    dtype = key.dtype
    num_rows, h = value.shape
    hc = hidden.shape[-1] // h

    def streams(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(num_rows, hc, h)

    def weights(w: torch.Tensor) -> torch.Tensor:
        return w.reshape(hc, h)

    k_n = _rms_gemma(streams(key), weights(norm_key_w), eps).to(dtype)
    q_n = _rms_gemma(streams(hidden), weights(norm_query_w), eps).to(dtype)
    products = (k_n.float() * q_n.float()).to(dtype)
    dot = products.float().sum(-1).to(dtype).float()
    d = (dot / h**0.5).to(dtype).float()
    magnitude = torch.sqrt(d.abs().clamp_min(1e-6)).to(dtype).float()
    g = torch.sigmoid(torch.sign(d) * magnitude).to(dtype).float()
    gated = (g[..., None] * value.float()[:, None, :]).to(dtype)
    normed = _rms_gemma(gated, weights(norm_conv_w), eps).to(dtype)
    return gated.reshape(num_rows, -1), normed.reshape(num_rows, -1)


def ple_short_conv_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    query_start_loc: torch.Tensor,
    conv_state: torch.Tensor,
) -> torch.Tensor:
    """Causal depthwise dilated conv plus SiLU, per request.

    x [T, C]; weight [C, K]; conv_state [R, C, (K-1)*dilation] holds each
    request's inputs before this chunk (zeros for a new one) and is updated
    in place. Returns silu(conv) [T, C]; conv is rounded to x's dtype first.
    """
    kernel = weight.shape[1]
    span = (kernel - 1) * dilation
    out = torch.empty_like(x)
    starts = query_start_loc.tolist()
    w = weight.float()
    for req in range(len(starts) - 1):
        s, e = starts[req], starts[req + 1]
        if e == s:
            continue
        ext = torch.cat([conv_state[req].transpose(0, 1), x[s:e]]).float()
        acc = torch.zeros((e - s, x.shape[1]), dtype=torch.float32, device=x.device)
        for k in range(kernel):
            off = span - (kernel - 1 - k) * dilation
            acc += w[:, k] * ext[off : off + e - s]
        conv = acc.to(x.dtype).float()
        out[s:e] = (conv * torch.sigmoid(conv)).to(x.dtype)
        if span:
            conv_state[req].copy_(ext[-span:].transpose(0, 1).to(conv_state.dtype))
    return out


def qsa_prepare(*args: Any) -> torch.Tensor:
    return _pick("qsa_prepare", qsa_prepare_ref, args)(*args)


def qsa_index_scores(*args: Any) -> torch.Tensor:
    return _pick("qsa_index_scores", qsa_index_scores_ref, args)(*args)


def qsa_select(*args: Any) -> torch.Tensor:
    return _pick("qsa_select", qsa_select_ref, args)(*args)


def qsa_index_select(
    q, pooled_k_cache, block_table, token_to_req, visible_blocks, positions,
    width: int, token_topk: int, compress_ratio: int,
) -> torch.Tensor:  # fmt: skip
    """qsa_index_scores then qsa_select, SELECT_ROW_CHUNK rows at a time.

    Same result as the two ops on the whole batch; the scores of only one
    chunk exist at once. The chunks follow the row count alone, so the call
    can be captured in a CUDA graph. When the select reads only visible
    blocks (``reads_visible_only``) and the scores kernel can skip the rest
    (``skips_empty``), the scores past every row's visible blocks are not
    written.
    """
    args = (q, pooled_k_cache, block_table, token_to_req, visible_blocks, width)
    score = _pick("qsa_index_scores", qsa_index_scores_ref, args)
    select = _pick("qsa_select", qsa_select_ref, (visible_blocks, positions))
    skip = getattr(select, "reads_visible_only", False)
    kw = {"fill_empty": False} if skip and getattr(score, "skips_empty", False) else {}
    packed = []
    for s in range(0, max(q.shape[0], 1), SELECT_ROW_CHUNK):
        rows = slice(s, s + SELECT_ROW_CHUNK)
        scores = score(
            q[rows], pooled_k_cache, block_table, token_to_req[rows],
            visible_blocks[rows], width, **kw,
        )  # fmt: skip
        packed.append(
            select(
                scores, visible_blocks[rows], positions[rows], token_topk,
                compress_ratio,
            )  # fmt: skip
        )
        del scores
    return packed[0] if len(packed) == 1 else torch.cat(packed)


def qsa_sparse_attention(*args: Any) -> torch.Tensor:
    return _pick("qsa_sparse_attention", qsa_sparse_attention_ref, args)(*args)


def qsa_prepare_nvfp4(*args: Any) -> torch.Tensor:
    return _pick("qsa_prepare_nvfp4", qsa_prepare_nvfp4_ref, args)(*args)


def qsa_sparse_attention_nvfp4(*args: Any) -> torch.Tensor:
    return _pick("qsa_sparse_attention_nvfp4", qsa_sparse_attention_nvfp4_ref, args)(
        *args
    )


def qsa_kv_gather_nvfp4(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return _pick("qsa_kv_gather_nvfp4", qsa_kv_gather_nvfp4_ref, args)(*args)


def ple_gate(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return _pick("ple_gate", ple_gate_ref, args)(*args)


def ple_short_conv(*args: Any) -> torch.Tensor:
    return _pick("ple_short_conv", ple_short_conv_ref, args)(*args)


def ngram_q51_gather(*args: Any) -> torch.Tensor:
    """(table, row_ids): n-gram table rows as fp16 (qwen4_gguf/ngram_q51.py)."""
    from vllm_sm70.models.qwen4_gguf.ngram_q51 import ngram_q51_gather_ref

    return _pick("ngram_q51_gather", ngram_q51_gather_ref, args)(*args)
