# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA block select for sm_70, for score rows of any width.

Blocks are ranked by score, then by lower block index; a row keeps its top
min(visible, budget) blocks. A row of at most ROW_BLOCKS blocks takes one
program. A wider row is cut into CHUNK-block pieces; each piece keeps its
own top budget blocks (a superset of the row's top blocks there), and the
pieces' picks are selected again, until one program holds them. A piece
past the row's visible blocks is skipped, and so are its picks later on;
the select reads only the scores of visible blocks. A program
over budget finds its budget-th key by a 31-step bisection over the bits of
the fp32 scores (all >= 0). Kept blocks are written in block order, then the
tail tokens, then -1, then the count: the layout of qsa_torch.qsa_select_ref.
The launches depend on tensor shapes alone, so they can be captured in a
CUDA graph. Kill switch: VLLM_SM70_QWEN4_QSA_SELECT=0 keeps
qsa_triton.qsa_select; VLLM_SM70_QWEN4_QSA_INDEXER=0 also turns this off.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

from . import qsa_triton

__all__ = ["CHUNK", "ROW_BLOCKS", "SWITCH", "qsa_select", "register"]

SWITCH = "VLLM_SM70_QWEN4_QSA_SELECT"
# Most candidates the final program holds; candidates per piece of a wider row.
ROW_BLOCKS = 8192
CHUNK = 4096


@triton.jit
def _load_keys(
    scores_ptr,
    key_ptr,
    idx_ptr,
    row,
    stride,
    lo,
    vis,
    n,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Keys (fp32 score bits, -1 for none) and block indices of candidates
    [lo, lo + BLOCK) of a row: scores of visible blocks, or earlier picks.
    vis bounds the live candidates; nothing at or past it is read."""
    c = lo + tl.arange(0, BLOCK)
    if FIRST:
        live = c < vis
        s = tl.load(scores_ptr + row * stride + c, mask=live, other=0.0)
        key = tl.where(live, tl.maximum(s.to(tl.int32, bitcast=True), 0), -1)
        idx = c
    else:
        inside = c < tl.minimum(n, vis)
        key = tl.load(key_ptr + row * stride + c, mask=inside, other=-1)
        idx = tl.load(idx_ptr + row * stride + c, mask=inside, other=0)
    return key, idx


@triton.jit
def _top(key, K):
    """Mask of the top K valid keys (key >= 0), ties to the earliest ones;
    every valid key while there are at most K."""
    live = key >= 0
    count = tl.sum(live.to(tl.int32), axis=0)
    sel = live
    if count > K:
        thr = count * 0
        for i in tl.static_range(31):
            cand = thr | (1 << (30 - i))
            above = tl.sum((key >= cand).to(tl.int32), axis=0)
            thr = tl.where(above >= K, cand, thr)
        ties = (key == thr).to(tl.int32)
        need = K - tl.sum((key > thr).to(tl.int32), axis=0)
        tie_rank = tl.cumsum(ties, axis=0) - ties
        sel = (key > thr) | ((ties > 0) & (tie_rank < need))
    return sel


@triton.jit
def _live(vis, chunk, K, LEVEL: tl.constexpr):
    """Live candidates of a row at selection level LEVEL: a piece past the
    row's live candidates keeps none, so each level holds at most
    cdiv(live, chunk) * K."""
    for _ in tl.static_range(LEVEL):
        vis = tl.cdiv(vis, chunk) * K
    return vis


@triton.jit
def _piece_kernel(
    scores_ptr,
    key_ptr,
    idx_ptr,
    vis_ptr,
    key_out,
    idx_out,
    stride_in,
    stride_out,
    width,
    n_in,
    K,
    chunk,
    LEVEL: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Row program_id(0), piece program_id(1): writes the piece's top K
    candidates in order, then key -1, to K slots of the output. A piece with
    no live candidates writes nothing: the next level does not read it."""
    FIRST: tl.constexpr = LEVEL == 0
    row = tl.program_id(0).to(tl.int64)
    piece = tl.program_id(1)
    vis = tl.minimum(tl.load(vis_ptr + row).to(tl.int32), width)
    vis = _live(vis, chunk, K, LEVEL)
    if piece * BLOCK >= vis:
        return
    key, idx = _load_keys(
        scores_ptr,
        key_ptr,
        idx_ptr,
        row,
        stride_in,
        piece * BLOCK,
        vis,
        n_in,
        FIRST,
        BLOCK,
    )
    sel = _top(key, K)
    keep = sel.to(tl.int32)
    rank = tl.cumsum(keep, axis=0) - keep
    base = row * stride_out + piece * K
    tl.store(key_out + base + rank, key, mask=sel)
    tl.store(idx_out + base + rank, idx, mask=sel)
    slot = tl.arange(0, BLOCK_K)
    kept = tl.sum(keep, axis=0)
    tl.store(
        key_out + base + slot,
        tl.full([BLOCK_K], -1, tl.int32),
        mask=(slot >= kept) & (slot < K),
    )


@triton.jit
def _select_kernel(
    scores_ptr,
    key_ptr,
    idx_ptr,
    vis_ptr,
    pos_ptr,
    out_ptr,
    stride_in,
    stride_o,
    width,
    n_in,
    K,
    S,
    chunk,
    R: tl.constexpr,
    LEVEL: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Row program_id(0): keeps the top K candidates, writes S + 1 entries."""
    FIRST: tl.constexpr = LEVEL == 0
    row = tl.program_id(0).to(tl.int64)
    vis = tl.minimum(tl.load(vis_ptr + row).to(tl.int32), width)
    vis = _live(vis, chunk, K, LEVEL)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    key, idx = _load_keys(
        scores_ptr, key_ptr, idx_ptr, row, stride_in, 0, vis, n_in, FIRST, BLOCK
    )
    sel = _top(key, K)
    keep = sel.to(tl.int32)
    rank = tl.cumsum(keep, axis=0) - keep
    out = out_ptr + row * stride_o
    for r in tl.static_range(R):
        tl.store(out + rank * R + r, idx * R + r, mask=sel)
    start = tl.sum(keep, axis=0) * R
    tail_count = (pos + 1) % R
    e = tl.arange(0, BLOCK_S)
    j = e - start
    tail = tl.where(j < tail_count, pos + 1 - tail_count + j, -1)
    tl.store(out + e, tail, mask=(e >= start) & (e < S))
    tl.store(out + S, start + tail_count)


def qsa_select(scores, visible_blocks, positions, token_topk, compress_ratio):
    """Triton form of qsa_torch.qsa_select_ref; same signature."""
    T, width = scores.shape
    R = compress_ratio
    K = token_topk // R
    dev = scores.device
    packed = torch.empty((T, token_topk + R), dtype=torch.int32, device=dev)
    if T == 0:
        return packed
    assert scores.dtype == torch.float32 and scores.stride(-1) == 1
    chunk = max(CHUNK, triton.next_power_of_2(4 * K))
    src = (scores, scores, scores)
    n, level, stride = width, 0, scores.stride(0)
    while n > max(ROW_BLOCKS, chunk):
        pieces = triton.cdiv(n, chunk)
        keys = torch.empty((T, pieces * K), dtype=torch.int32, device=dev)
        idx = torch.empty_like(keys)
        _piece_kernel[(T, pieces)](
            *src, visible_blocks, keys, idx, stride, keys.stride(0), width, n, K,
            chunk, LEVEL=level, BLOCK=chunk, BLOCK_K=triton.next_power_of_2(K),
            num_warps=8,
        )  # fmt: skip
        src, n, stride = (scores, keys, idx), pieces * K, keys.stride(0)
        level += 1
    S = token_topk + R - 1
    block = triton.next_power_of_2(max(n, 16))
    _select_kernel[(T,)](
        *src, visible_blocks, positions, packed, stride, packed.stride(0), width, n, K, S,
        chunk, R=R, LEVEL=level, BLOCK=block, BLOCK_S=triton.next_power_of_2(S),
        num_warps=8 if block >= 4096 else 4,
    )  # fmt: skip
    return packed


# Reads only the scores of visible blocks (reference.qsa_index_select).
qsa_select.reads_visible_only = True


def register(register_kernel: Callable[[str, Callable], None]) -> list[str]:
    """Registers ``qsa_select`` unless its kill switch or the indexer's
    (qsa_triton.INDEXER_SWITCH) is off."""
    on = envs.environment_variables()
    if not (on[SWITCH]() and on[qsa_triton.INDEXER_SWITCH]()):
        return []
    register_kernel("qsa_select", qsa_select)
    return ["qsa_select"]
