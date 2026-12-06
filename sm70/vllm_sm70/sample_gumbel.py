# SPDX-License-Identifier: Apache-2.0
"""Top-k / top-p Gumbel-max sampling over gathered vocab-parallel candidates.

One Triton program per request row reads the row's candidates from every TP
rank (rank-major wire rows: 32 FP32 logits, then 32 token ids), divides by
the temperature, keeps the k best (lowest id first on ties), applies top-p
when p < 1, and picks the token with upstream's ``gumbel_noised_argmax``
keyed by token id. The V2 Sampler draws the same noise for the same
(seed, position, token id), so the token equals the full-vocabulary one
whenever every kept token is among the candidates. A rank whose 32
candidates all reach the k-th value may hold more tied tokens; such rows
are counted in ``overflow``. The caller is vllm_sm70/sample.py.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax


@triton.jit
def _candidate_sample_kernel(
    wire_ptr,
    out_ptr,
    overflow_ptr,
    idx_mapping_ptr,
    pos_ptr,
    temperature_ptr,
    top_k_ptr,
    top_p_ptr,
    seeds_ptr,
    rows,
    tp_size,
    vocab_size,
    LOCAL_K: tl.constexpr,
    TP_PAD: tl.constexpr,
    HAS_OVERFLOW: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, TP_PAD * LOCAL_K)
    rank = offs // LOCAL_K
    col = offs % LOCAL_K
    base = (rank * rows + row).to(tl.int64) * (2 * LOCAL_K) + col
    in_rank = rank < tp_size
    vals = tl.load(wire_ptr + base, mask=in_rank, other=float("-inf"))
    ids = tl.load(wire_ptr + base + LOCAL_K, mask=in_rank, other=0.0).to(tl.int32)
    valid = in_rank & (ids < vocab_size)

    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temperature_ptr + req).to(tl.float32)
    k = tl.load(top_k_ptr + req)
    p = tl.load(top_p_ptr + req).to(tl.float32)
    x = tl.where(valid, vals / temp, float("-inf"))

    # Exact top-k: a candidate is kept if fewer than k beat it.
    x_i = x[:, None]
    x_j = x[None, :]
    beats = (x_j > x_i) | ((x_j == x_i) & (ids[None, :] < ids[:, None]))
    beats = beats & valid[None, :]
    place = tl.sum(beats.to(tl.int32), axis=1)
    keep = valid & (place < k)

    if HAS_OVERFLOW:
        kth = tl.min(tl.where(keep, x, float("inf")), axis=0)
        reach = tl.reshape((valid & (x >= kth)).to(tl.int32), (TP_PAD, LOCAL_K))
        full = tl.sum((tl.sum(reach, axis=1) == LOCAL_K).to(tl.int32), axis=0)
        tl.atomic_add(overflow_ptr, (full > 0).to(tl.int32))

    if p < 1.0:
        # Top-p as upstream's sort + cumsum: drop a token when the mass of
        # the tokens sorted below it, itself included, is <= 1 - p.
        top = tl.max(tl.where(keep, x, float("-inf")), axis=0)
        e = tl.where(keep, tl.exp(x - top), 0.0)
        prob = e / tl.sum(e, axis=0)
        below = (x_j < x_i) | ((x_j == x_i) & (ids[None, :] > ids[:, None]))
        below = below & keep[None, :]
        mass = tl.sum(tl.where(below, prob[None, :], 0.0), axis=1) + prob
        keep = keep & ((mass > 1.0 - p) | (place == 0))

    seed = tl.load(seeds_ptr + req)
    pos = tl.load(pos_ptr + row)
    x = tl.where(keep, x, float("-inf"))
    _, winner = gumbel_noised_argmax(
        x,
        ids,
        keep,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    token = tl.sum(tl.where(offs == winner, ids, 0), axis=0)
    tl.store(out_ptr + row, token.to(tl.int64))


def sample(
    wire: torch.Tensor,
    *,
    tp_size: int,
    local_k: int,
    vocab_size: int,
    idx_mapping: torch.Tensor,
    pos: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    overflow: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> torch.Tensor:
    """int64 [rows] tokens from rank-major wire rows [tp_size * rows, 2 * local_k].

    temperature, top_k, top_p and seeds are the Sampler's per-slot tensors;
    idx_mapping and pos give each row's slot and position.
    """
    rows = wire.shape[0] // tp_size
    out = torch.empty(rows, dtype=torch.int64, device=wire.device)
    _candidate_sample_kernel[(rows,)](
        wire,
        out,
        overflow,
        idx_mapping,
        pos,
        temperature,
        top_k,
        top_p,
        seeds,
        rows,
        tp_size,
        vocab_size,
        LOCAL_K=local_k,
        TP_PAD=triton.next_power_of_2(tp_size),
        HAS_OVERFLOW=overflow is not None,
        USE_FP64=use_fp64,
    )
    return out
