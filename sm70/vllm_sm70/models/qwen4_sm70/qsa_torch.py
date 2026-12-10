# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch references for the Qwen4 QSA ops: ``qsa_index_scores``,
``qsa_select`` and ``qsa_sparse_attention``. Arguments, shapes and rounding
follow the op boundary of the Qwen4 model ops. Rows are walked one at a time
in plain torch, so these run on any device and are the ground truth for the
Triton kernels in qsa_triton.py.

A paged cache holds element ``j`` of request ``r`` at
``cache[block_table[r, j // page_size], j % page_size]``.
"""

from __future__ import annotations

import torch

__all__ = [
    "qsa_index_scores_ref",
    "qsa_select_ref",
    "qsa_sparse_attention_ref",
]


def _gather(cache: torch.Tensor, table_row: torch.Tensor, idx: torch.Tensor):
    """Elements ``idx`` of one request's paged ``cache``."""
    page_size = cache.shape[1]
    pages = table_row[idx // page_size].long()
    return cache[pages, idx % page_size]


def qsa_index_scores_ref(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """scores[t, b] = sum_h relu(q[t, h] . k_b) in fp32 for b < visible_blocks[t],
    -inf from there to ``width``."""
    T = q.shape[0]
    scores = torch.full((T, width), float("-inf"), dtype=torch.float32, device=q.device)
    for t in range(T):
        vis = int(visible_blocks[t])
        if vis == 0:
            continue
        idx = torch.arange(vis, device=q.device)
        k = _gather(pooled_k_cache, block_table[int(token_to_req[t])], idx).float()
        dots = q[t].float() @ k.T  # [Hi, vis]
        scores[t, :vis] = dots.clamp_min(0).sum(0)
    return scores


def qsa_select_ref(
    scores: torch.Tensor,
    visible_blocks: torch.Tensor,
    positions: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Packed token list per row: the tokens of the top blocks, then the
    tail of the row's incomplete block, then -1; last column = count."""
    R = compress_ratio
    T = scores.shape[0]
    block_topk = token_topk // R
    packed = torch.full((T, token_topk + R), -1, dtype=torch.int32, device=scores.device)
    for t in range(T):
        vis = int(visible_blocks[t])
        pos = int(positions[t])
        n = min(vis, block_topk)
        if n == vis:
            blocks = torch.arange(vis, device=scores.device)
        else:
            blocks = scores[t, :vis].topk(n).indices
        tokens = (blocks[:, None] * R + torch.arange(R, device=scores.device)).flatten()
        tail_start = ((pos + 1) // R) * R
        tail = torch.arange(tail_start, pos + 1, device=scores.device)
        row = torch.cat([tokens, tail])
        packed[t, : row.numel()] = row.to(torch.int32)
        packed[t, -1] = row.numel()
    return packed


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
    """Per row: fp32 GQA softmax attention over the valid entries of
    ``packed[t, :-1]``, rounded to q's dtype, times sigmoid(gate)."""
    T, Hq, D = q.shape
    group = Hq // k_cache.shape[2]
    out = torch.zeros_like(q)
    for t in range(T):
        idx = packed[t, :-1]
        idx = idx[idx >= 0].long()
        if idx.numel() == 0:
            continue
        table_row = block_table[int(token_to_req[t])]
        k = _gather(k_cache, table_row, idx).float().repeat_interleave(group, dim=1)
        v = _gather(v_cache, table_row, idx).float().repeat_interleave(group, dim=1)
        logits = torch.einsum("hd,shd->hs", q[t].float(), k) * scale
        a = torch.einsum("hs,shd->hd", logits.softmax(-1), v).to(q.dtype)
        out[t] = (a.float() * torch.sigmoid(gate[t].float())).to(q.dtype)
    return out
