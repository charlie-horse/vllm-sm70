# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA block select for sm_70 in one launch per step.

One program per row. While a row sees at most the budget of blocks, it keeps
them all. Otherwise a 31-step bisection over the bits of the fp32 scores
(all >= 0) finds the budget-th largest score; ties at it go to the lowest
blocks. Kept blocks are written in block order, then the tail tokens, then
-1, then the count: the layout of qsa_torch.qsa_select_ref. Rows wider than
MAX_WIDTH blocks fall back to qsa_triton.qsa_select. Nothing reads the device
back to the host, so the call can be captured in a CUDA graph. Kill switch:
VLLM_SM70_QWEN4_QSA_SELECT=0 keeps qsa_triton.qsa_select;
VLLM_SM70_QWEN4_QSA_INDEXER=0 also turns this kernel off.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

from . import qsa_triton

__all__ = ["MAX_WIDTH", "SWITCH", "qsa_select", "register"]

SWITCH = "VLLM_SM70_QWEN4_QSA_SELECT"
# Widest score row one program holds in registers.
MAX_WIDTH = 16384


@triton.jit
def _select_kernel(
    scores_ptr,
    vis_ptr,
    pos_ptr,
    out_ptr,
    stride_s,
    stride_o,
    width,
    K,
    S,
    R: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Row ``program_id``: keeps min(visible, K) blocks, writes S + 1 entries."""
    row = tl.program_id(0).to(tl.int64)
    vis = tl.minimum(tl.load(vis_ptr + row).to(tl.int32), width)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    b = tl.arange(0, BLOCK_W)
    live = b < vis
    sel = live
    n = vis
    if vis > K:
        s = tl.load(scores_ptr + row * stride_s + b, mask=live, other=0.0)
        bits = tl.maximum(s.to(tl.int32, bitcast=True), 0)
        key = tl.where(live, bits, -1)
        thr = vis * 0
        for i in tl.static_range(31):
            cand = thr | (1 << (30 - i))
            count = tl.sum((key >= cand).to(tl.int32), axis=0)
            thr = tl.where(count >= K, cand, thr)
        above = key > thr
        ties = (key == thr).to(tl.int32)
        need = K - tl.sum(above.to(tl.int32), axis=0)
        tie_rank = tl.cumsum(ties, axis=0) - ties
        sel = above | ((ties > 0) & (tie_rank < need))
        n = vis * 0 + K
    keep = sel.to(tl.int32)
    rank = tl.cumsum(keep, axis=0) - keep
    out = out_ptr + row * stride_o
    for r in tl.static_range(R):
        tl.store(out + rank * R + r, b * R + r, mask=sel)
    start = n * R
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
    if width > MAX_WIDTH:
        return qsa_triton.qsa_select(
            scores, visible_blocks, positions, token_topk, compress_ratio
        )
    packed = torch.empty((T, token_topk + R), dtype=torch.int32, device=scores.device)
    if T == 0:
        return packed
    assert scores.dtype == torch.float32 and scores.stride(-1) == 1
    S = token_topk + R - 1
    block_w = triton.next_power_of_2(max(width, 16))
    _select_kernel[(T,)](
        scores, visible_blocks, positions, packed,
        scores.stride(0), packed.stride(0), width, token_topk // R, S,
        R=R, BLOCK_W=block_w, BLOCK_S=triton.next_power_of_2(S),
        num_warps=8 if block_w >= 4096 else 4,
    )  # fmt: skip
    return packed


def register(register_kernel: Callable[[str, Callable], None]) -> list[str]:
    """Registers ``qsa_select`` unless its kill switch or the indexer's
    (qsa_triton.INDEXER_SWITCH) is off."""
    on = envs.environment_variables()
    if not (on[SWITCH]() and on[qsa_triton.INDEXER_SWITCH]()):
        return []
    register_kernel("qsa_select", qsa_select)
    return ["qsa_select"]
