# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA kernels for sm_70: the indexer score kernel, the batched top-k
select and split-KV sparse attention, on the fp16 or the packed NVFP4 cache
(kv_nvfp4.py), with the signatures of the op boundary (references:
qsa_torch.py, reference.py). Triton runs fp16 loads with fp32 maths; on sm_70
its tl.dot is fp32 FMA, never mma. Nothing reads the device back to the host,
so the grids depend on tensor shapes alone and the calls can be captured in
a CUDA graph.

``register(register_kernel)`` hands the kernels to the op dispatcher, minus
those a kill switch in the envs "qwen4" section turns off.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops._compat import exp, tl, triton

from .kv_nvfp4_triton import load_fp4, qsa_kv_gather_nvfp4

__all__ = [
    "ATTN_SWITCH",
    "INDEXER_SWITCH",
    "SCORE_TILE_SWITCH",
    "qsa_index_scores",
    "qsa_kv_gather_nvfp4",
    "qsa_select",
    "qsa_sparse_attention",
    "qsa_sparse_attention_nvfp4",
    "register",
    "score_tile",
    "split_count",
]

INDEXER_SWITCH = "VLLM_SM70_QWEN4_QSA_INDEXER"
ATTN_SWITCH = "VLLM_SM70_QWEN4_QSA_ATTN"

SCORE_TILE_SWITCH = "VLLM_SM70_QWEN4_QSA_SCORE_TILE"

# Score kernel tile: rows per program, pooled blocks per program.
SCORE_ROWS = 16
SCORE_BLOCKS = 32
# (most rows, (rows, blocks, warps)): the first entry whose bound T meets.
SCORE_TILES = ((2, (1, 128, 8)), (16, (4, 64, 8)))
# Attention: keys per step; fewest keys per split-KV chunk; most chunks.
ATTN_KEYS = 16
MIN_SPLIT_KEYS = 128
MAX_SPLITS = 32
# Split-KV grids aim at about this many programs per multiprocessor.
_PROGRAMS_PER_SM = 4


# --- qsa_index_scores -----------------------------------------------------------


@triton.jit
def _block_keys(cache_ptr, table_ptr, req, b, live, dk, stride_cp, stride_cs, stride_bt, page_size):
    """fp16 keys [BLOCK_B, DI] of blocks b of request req; 0 where not live."""
    page = tl.load(table_ptr + req.to(tl.int64) * stride_bt + b // page_size, mask=live, other=0)
    keys = cache_ptr + page.to(tl.int64) * stride_cp + (b % page_size) * stride_cs
    return tl.load(keys[:, None] + dk[None, :], mask=live[:, None], other=0.0)


@triton.jit
def _block_scores(k, q_ptr, row, stride_q0, stride_q1, d, HI: tl.constexpr):
    """Sum over heads of relu(q_h . k) for every key row of k, in fp32."""
    kf = k.to(tl.float32)
    acc = tl.zeros([k.shape[0]], dtype=tl.float32)
    for h in tl.static_range(HI):
        qh = tl.load(q_ptr + row.to(tl.int64) * stride_q0 + h * stride_q1 + d)
        acc += tl.maximum(tl.sum(kf * qh.to(tl.float32)[None, :], axis=1), 0.0)
    return acc


@triton.jit
def _index_scores_kernel(
    q_ptr,
    cache_ptr,
    table_ptr,
    req_ptr,
    vis_ptr,
    out_ptr,
    stride_q0,
    stride_q1,
    stride_cp,
    stride_cs,
    stride_cr,
    stride_bt,
    stride_o0,
    T,
    width,
    page_size,
    HI: tl.constexpr,
    DI: tl.constexpr,
    DQ: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
    FILL_EMPTY: tl.constexpr,
):
    """Rows [row0, row0 + BLOCK_T) x blocks [b0, b0 + BLOCK_B). The keys of the
    first row's request load once; a row of another request loads its own.
    A key's value d is at (d // DQ) * stride_cr + d % DQ. A tile past every
    row's visible blocks only writes -inf (nothing without FILL_EMPTY), so a
    launch as wide as the block table costs little beyond the live blocks."""
    row0 = tl.program_id(0) * BLOCK_T
    b = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
    rows = row0 + tl.arange(0, BLOCK_T)
    viss = tl.load(vis_ptr + rows, mask=rows < T, other=0)
    if tl.program_id(1) * BLOCK_B >= tl.max(viss, axis=0):
        if not FILL_EMPTY:
            return
        empty = tl.full([BLOCK_B], float("-inf"), tl.float32)
        for i in range(BLOCK_T):
            row = row0 + i
            if row < T:
                tl.store(out_ptr + row.to(tl.int64) * stride_o0 + b, empty, mask=b < width)
        return
    d = tl.arange(0, DI)
    dk = (d // DQ) * stride_cr + d % DQ
    reqs = tl.load(req_ptr + rows, mask=rows < T, other=-1)
    req0 = tl.load(req_ptr + row0)
    vis0 = tl.max(tl.where(reqs == req0, viss, 0), axis=0)
    k0 = _block_keys(
        cache_ptr, table_ptr, req0, b, b < vis0, dk, stride_cp, stride_cs, stride_bt, page_size
    )
    for i in range(BLOCK_T):
        row = row0 + i
        if row < T:
            req = tl.load(req_ptr + row)
            vis = tl.load(vis_ptr + row)
            if req == req0:
                acc = _block_scores(k0, q_ptr, row, stride_q0, stride_q1, d, HI)
            else:
                k = _block_keys(
                    cache_ptr, table_ptr, req, b, b < vis, dk, stride_cp, stride_cs,
                    stride_bt, page_size,
                )  # fmt: skip
                acc = _block_scores(k, q_ptr, row, stride_q0, stride_q1, d, HI)
            acc = tl.where(b < vis, acc, float("-inf"))
            tl.store(out_ptr + row.to(tl.int64) * stride_o0 + b, acc, mask=b < width)


def score_tile(T: int) -> tuple[int, int, int]:
    """(rows, blocks, warps) of a score program for T query rows. Kill
    switch VLLM_SM70_QWEN4_QSA_SCORE_TILE=0 keeps (SCORE_ROWS, SCORE_BLOCKS,
    4) for every T."""
    if not envs.environment_variables()[SCORE_TILE_SWITCH]():
        return SCORE_ROWS, SCORE_BLOCKS, 4
    for most, tile in SCORE_TILES:
        if T <= most:
            return tile
    return SCORE_ROWS, SCORE_BLOCKS, 4


def qsa_index_scores(
    q, pooled_k_cache, block_table, token_to_req, visible_blocks, width, fill_empty=True,
    tile=None,
):  # fmt: skip
    """Triton form of qsa_torch.qsa_index_scores_ref. pooled_k_cache is
    [pages, blocks, DI] or [pages, blocks, P, DI / P]. With fill_empty
    False, tiles past every row's visible blocks stay unwritten: only for a
    select that reads visible blocks alone. tile (rows, blocks, warps)
    overrides score_tile(T)."""
    T, HI, DI = q.shape
    scores = torch.empty((T, width), dtype=torch.float32, device=q.device)
    if T == 0 or width == 0:
        return scores
    q = q.contiguous()
    cache = pooled_k_cache
    assert cache.stride(-1) == 1 and DI == triton.next_power_of_2(DI)
    split = cache.dim() == 4
    rows, blocks, warps = tile or score_tile(T)
    grid = (triton.cdiv(T, rows), triton.cdiv(width, blocks))
    _index_scores_kernel[grid](
        q, cache, block_table, token_to_req, visible_blocks, scores,
        q.stride(0), q.stride(1), cache.stride(0), cache.stride(1),
        cache.stride(2) if split else 0, block_table.stride(0), scores.stride(0),
        T, width, cache.shape[1],
        HI=HI, DI=DI, DQ=cache.shape[-1] if split else DI,
        BLOCK_T=rows, BLOCK_B=blocks, FILL_EMPTY=fill_empty, num_warps=warps,
    )  # fmt: skip
    return scores


# Takes fill_empty (reference.qsa_index_select).
qsa_index_scores.skips_empty = True


# --- qsa_select -----------------------------------------------------------------


def qsa_select(scores, visible_blocks, positions, token_topk, compress_ratio):
    """Batched torch form of qsa_torch.qsa_select_ref: one top-k over all
    rows (sorted, so a row's visible blocks come first: they score >= 0 and
    the others -inf), then the tail tokens scattered after them."""
    R = compress_ratio
    T, width = scores.shape
    dev = scores.device
    block_topk = token_topk // R
    k = min(width, block_topk)
    n = visible_blocks.to(torch.int64).clamp(max=block_topk)
    packed = torch.full((T, token_topk + R), -1, dtype=torch.int32, device=dev)
    if k > 0:
        blocks = scores.topk(k, dim=1, sorted=True).indices
        keep = torch.arange(k, device=dev)[None, :] < n[:, None]
        tokens = blocks[:, :, None] * R + torch.arange(R, device=dev)
        tokens = torch.where(keep[:, :, None], tokens, -1)
        packed[:, : k * R] = tokens.reshape(T, k * R).to(torch.int32)
    pos = positions.to(torch.int64)
    tail_count = (pos + 1) % R
    j = torch.arange(max(R - 1, 1), device=dev)[None, :]
    tail = torch.where(j < tail_count[:, None], (pos + 1 - tail_count)[:, None] + j, -1)
    packed.scatter_(1, n[:, None] * R + j, tail.to(torch.int32))
    packed[:, -1] = (n * R + tail_count).to(torch.int32)
    return packed


# --- qsa_sparse_attention -------------------------------------------------------


@triton.jit
def _sparse_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    packed_ptr,
    table_ptr,
    req_ptr,
    gate_ptr,
    out_ptr,
    part_ptr,
    stat_ptr,
    stride_q0,
    stride_q1,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_p0,
    stride_bt,
    stride_g0,
    stride_g1,
    stride_o0,
    stride_o1,
    page_size,
    scale,
    S,
    chunk,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    k_scale=1.0,
    v_scale=1.0,
    FP4: tl.constexpr = False,
):
    """One row, one KV head and its GROUP query heads, packed entries
    [split * chunk, (split + 1) * chunk) of the row's count. With SPLITS 1 it
    writes the gated output; otherwise fp32 partials (acc, max, sum). With
    FP4, k_ptr and v_ptr point at the NVFP4 data of each head's K and V in
    the packed cache (strides in bytes)."""
    row = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    g = tl.arange(0, GROUP_PAD)
    g_mask = g < GROUP
    heads = kvh * GROUP + g
    d = tl.arange(0, D)
    n = tl.arange(0, BLOCK_N)
    q = tl.load(
        q_ptr + row * stride_q0 + heads[:, None] * stride_q1 + d[None, :],
        mask=g_mask[:, None], other=0.0,
    ).to(tl.float32)  # fmt: skip
    req = tl.load(req_ptr + row).to(tl.int64)
    count = tl.load(packed_ptr + row * stride_p0 + S)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, count)
    peak = tl.full([GROUP_PAD], float("-inf"), dtype=tl.float32)
    total = tl.zeros([GROUP_PAD], dtype=tl.float32)
    acc = tl.zeros([GROUP_PAD, D], dtype=tl.float32)
    for start in range(lo, hi, BLOCK_N):
        e = start + n
        idx = tl.load(packed_ptr + row * stride_p0 + e, mask=e < hi, other=-1)
        valid = idx >= 0
        page = tl.load(table_ptr + req * stride_bt + idx // page_size, mask=valid, other=0)
        page = page.to(tl.int64)
        slot = idx % page_size
        k_rows = k_ptr + page * stride_kp + slot * stride_ks + kvh * stride_kh
        v_rows = v_ptr + page * stride_vp + slot * stride_vs + kvh * stride_vh
        if FP4:
            k = load_fp4(k_rows, valid, k_scale, D)
            v = load_fp4(v_rows, valid, v_scale, D)
        else:
            k = tl.load(k_rows[:, None] + d[None, :], mask=valid[:, None], other=0.0)
            v = tl.load(v_rows[:, None] + d[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee") * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        top = tl.maximum(peak, tl.max(s, axis=1))
        safe = tl.where(top == float("-inf"), 0.0, top)
        p = exp(s - safe[:, None])
        carry = exp(peak - safe)
        total = total * carry + tl.sum(p, axis=1)
        acc = acc * carry[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee")
        peak = top
    if SPLITS == 1:
        a = acc / tl.where(total > 0.0, total, 1.0)[:, None]
        a = a.to(q_ptr.dtype.element_ty).to(tl.float32)
        gate = tl.load(
            gate_ptr + row * stride_g0 + heads[:, None] * stride_g1 + d[None, :],
            mask=g_mask[:, None], other=0.0,
        ).to(tl.float32)  # fmt: skip
        out = a * tl.sigmoid(gate)
        tl.store(
            out_ptr + row * stride_o0 + heads[:, None] * stride_o1 + d[None, :],
            out.to(out_ptr.dtype.element_ty), mask=g_mask[:, None],
        )  # fmt: skip
    else:
        # part [T, Hq, SPLITS, D], stat [T, Hq, SPLITS, 2], both contiguous.
        hq = tl.num_programs(1) * GROUP
        at = (row * hq + heads) * SPLITS + split
        tl.store(part_ptr + at[:, None] * D + d[None, :], acc, mask=g_mask[:, None])
        tl.store(stat_ptr + at * 2, peak, mask=g_mask)
        tl.store(stat_ptr + at * 2 + 1, total, mask=g_mask)


@triton.jit
def _merge_kernel(
    part_ptr,
    stat_ptr,
    gate_ptr,
    out_ptr,
    stride_g0,
    stride_g1,
    stride_o0,
    stride_o1,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Folds a (row, head)'s split partials, rounds, applies the gate."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    hq = tl.num_programs(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    base = (row * hq + head) * SPLITS
    peak = tl.load(stat_ptr + (base + sp) * 2)
    total = tl.load(stat_ptr + (base + sp) * 2 + 1)
    top = tl.max(peak, axis=0)
    safe = tl.where(top == float("-inf"), 0.0, top)
    w = exp(peak - safe)
    part = tl.load(part_ptr + (base + sp)[:, None] * D + d[None, :])
    acc = tl.sum(w[:, None] * part, axis=0)
    norm = tl.sum(w * total, axis=0)
    a = acc / tl.where(norm > 0.0, norm, 1.0)
    a = a.to(out_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.load(gate_ptr + row * stride_g0 + head * stride_g1 + d).to(tl.float32)
    out = a * tl.sigmoid(gate)
    tl.store(out_ptr + row * stride_o0 + head * stride_o1 + d, out.to(out_ptr.dtype.element_ty))


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def split_count(rows: int, kv_heads: int, entries: int, sm_count: int) -> int:
    """Split-KV chunks per (row, KV head): the largest power of two that fills
    at most about _PROGRAMS_PER_SM programs per SM and leaves each chunk
    MIN_SPLIT_KEYS entries or more."""
    want = triton.cdiv(sm_count * _PROGRAMS_PER_SM, max(rows * kv_heads, 1))
    most = max(entries // MIN_SPLIT_KEYS, 1)
    cap = min(want, most, MAX_SPLITS)
    splits = 1
    while splits * 2 <= cap:
        splits *= 2
    return splits


def qsa_sparse_attention(q, k_cache, v_cache, packed, block_table, token_to_req, gate, scale):
    """Triton form of qsa_torch.qsa_sparse_attention_ref."""
    assert k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    strides = (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2))
    strides += (v_cache.stride(0), v_cache.stride(1), v_cache.stride(2))
    return _attend(
        q, k_cache, v_cache, strides, k_cache.shape[1], k_cache.shape[2],
        packed, block_table, token_to_req, gate, scale, {},
    )  # fmt: skip


def qsa_sparse_attention_nvfp4(q, cache, packed, block_table, token_to_req, gate, scale, layout):
    """Triton form of reference.qsa_sparse_attention_nvfp4_ref."""
    assert cache.dtype == torch.uint8 and cache.stride(-1) == 1
    s = (cache.stride(0), cache.stride(1), layout.head_bytes)
    fp4 = {"k_scale": layout.k_scale, "v_scale": layout.v_scale, "FP4": True}
    return _attend(
        q, cache, cache[..., layout.side_bytes :], s + s, cache.shape[1], layout.hkv,
        packed, block_table, token_to_req, gate, scale, fp4,
    )  # fmt: skip


def _attend(q, k_cache, v_cache, strides, page_size, Hkv, packed, block_table, token_to_req, gate, scale, fp4):
    T, Hq, D = q.shape
    group = Hq // Hkv
    out = torch.empty_like(q)
    if T == 0:
        return out
    assert q.stride(-1) == 1
    assert gate.stride(-1) == 1 and D == triton.next_power_of_2(D)
    S = packed.shape[1] - 1
    sms = _sm_count(q.device.index or 0) if q.is_cuda else 80
    splits = split_count(T, Hkv, S, sms)
    chunk = triton.cdiv(triton.cdiv(S, splits), ATTN_KEYS) * ATTN_KEYS
    if splits > 1:
        part = torch.empty((T, Hq, splits, D), dtype=torch.float32, device=q.device)
        stat = torch.empty((T, Hq, splits, 2), dtype=torch.float32, device=q.device)
    else:
        part = stat = out
    _sparse_attention_kernel[(T, Hkv, splits)](
        q, k_cache, v_cache, packed, block_table, token_to_req, gate, out, part, stat,
        q.stride(0), q.stride(1), *strides,
        packed.stride(0), block_table.stride(0),
        gate.stride(0), gate.stride(1), out.stride(0), out.stride(1),
        page_size, float(scale), S, chunk,
        GROUP=group, GROUP_PAD=max(16, triton.next_power_of_2(group)), D=D,
        BLOCK_N=ATTN_KEYS, SPLITS=splits, num_warps=8, **fp4,
    )  # fmt: skip
    if splits > 1:
        _merge_kernel[(T, Hq)](
            part, stat, gate, out,
            gate.stride(0), gate.stride(1), out.stride(0), out.stride(1),
            D=D, SPLITS=splits, num_warps=4,
        )  # fmt: skip
    return out


# --- registration ---------------------------------------------------------------


def register(register_kernel: Callable[[str, Callable], None]) -> list[str]:
    """Registers each kernel its kill switch leaves on; returns their names."""
    on = envs.environment_variables()
    kernels = []
    if on[INDEXER_SWITCH]():
        kernels += [("qsa_index_scores", qsa_index_scores), ("qsa_select", qsa_select)]
    if on[ATTN_SWITCH]():
        kernels.append(("qsa_sparse_attention", qsa_sparse_attention))
        kernels.append(("qsa_sparse_attention_nvfp4", qsa_sparse_attention_nvfp4))
        kernels.append(("qsa_kv_gather_nvfp4", qsa_kv_gather_nvfp4))
    for name, fn in kernels:
        register_kernel(name, fn)
    return [name for name, _ in kernels]
