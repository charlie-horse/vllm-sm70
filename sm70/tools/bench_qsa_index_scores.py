#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tile sweep of the Qwen4 QSA index-score kernel on one V100.

Builds a Qwen4-shaped NVFP4 cache (2112-token pages, pooled keys spread over
4 rows), one request per user at the given context, 2 query rows per user
(an MTP decode step), and a score width of the whole 1M block table (as in a
captured decode graph). Times each (rows, blocks, warps) tile of
models/qwen4_sm70/qsa_triton.py under CUDA-graph replay, counts visible-block
scores that differ from the first tile's (bad), and prints µs per call, effective
GB/s of key traffic and the best tile per row count (the entries for
qsa_triton.SCORE_TILES). --baseline times another qsa_triton.py file's
qsa_index_scores (default tile) as one more row. Needs an SM70 GPU.

  python sm70/tools/bench_qsa_index_scores.py [--contexts 2048,131072,912384]
      [--users 1,2,4,8] [--iters 20] [--baseline path/to/qsa_triton.py]
"""

# ruff: noqa: B023 (each closure is timed before its loop variables move on)
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json

import torch

PAGE = 2112
RATIO = 4
HI, DI = 4, 128
MAX_MODEL_LEN = 1 << 20
ROWS_PER_USER = 2
# Bytes DRAM moves per pooled key: 4 pieces of 64 bytes, each over 3 sectors.
KEY_BYTES = 4 * 96
TILES = [
    (r, b, w)
    for r, b, w in itertools.product((1, 2, 4, 16), (16, 32, 64, 128), (2, 4, 8))
    if b * DI // (32 * w) <= 64
]


def timed(fn, iters):
    """µs per call of `fn()` replayed in one CUDA graph of `iters` calls."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(iters):
                fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def make_batch(users: int, context: int, seed: int = 0):
    """(q, pooled view, block table, token_to_req, visible, width) for
    `users` requests of `context` tokens on shuffled pages."""
    from vllm_sm70.models.qwen4_sm70.kv_nvfp4 import PackedKV

    gen = torch.Generator(device="cuda").manual_seed(seed)
    layout = PackedKV(hkv=1, d=256, di=DI, ratio=RATIO, index_fp4=True)
    cols = -(-MAX_MODEL_LEN // PAGE)
    per_user = -(-context // PAGE)
    pages = users * per_user + 1
    cache = torch.zeros((pages, PAGE, layout.row_bytes), dtype=torch.uint8, device="cuda")
    pooled = layout.pooled_view(cache)
    pooled.normal_(generator=gen).mul_(DI**-0.25)
    order = torch.randperm(pages, generator=gen, device="cuda").to(torch.int32)
    table = torch.zeros((users, cols), dtype=torch.int32, device="cuda")
    table[:, :per_user] = order[: users * per_user].view(users, per_user)
    T = users * ROWS_PER_USER
    t2r = torch.arange(users, device="cuda").repeat_interleave(ROWS_PER_USER).to(torch.int32)
    pos = torch.tensor([context - ROWS_PER_USER + i for i in range(ROWS_PER_USER)] * users, device="cuda")
    visible = ((pos + 1) // RATIO).to(torch.int32)
    q = (torch.randn((T, HI, DI), generator=gen, device="cuda") * DI**-0.25).half()
    width = cols * PAGE // RATIO
    return q, pooled, table, t2r, visible, width


def _load(path):
    """Another qsa_triton.py, imported inside the plugin's package."""
    name = "vllm_sm70.models.qwen4_sm70.qsa_triton_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(contexts, users_list, iters=20, tiles=TILES, baseline=None):
    """One dict per (context, users, tile): us, GB/s, scores that differ."""
    from vllm_sm70.models.qwen4_sm70 import qsa_triton as tri

    base = _load(baseline) if baseline else None
    out = []
    for context, users in itertools.product(contexts, users_list):
        q, pooled, table, t2r, visible, width = make_batch(users, context)
        args = (q, pooled, table, t2r, visible, width)
        vis = int(visible.max())
        ref = tri.qsa_index_scores(*args, tile=tiles[0])[:, :vis]
        key_bytes = users * vis * KEY_BYTES
        candidates = [(f"{r}x{b}x{w}", lambda t=(r, b, w): tri.qsa_index_scores(*args, fill_empty=False, tile=t)) for r, b, w in tiles]
        if base is not None:
            candidates.append(("baseline", lambda: base.qsa_index_scores(*args)))
        for name, fn in candidates:
            got = fn()[:, :vis]
            same = (got == ref) | (got - ref).abs().le(1e-3 * ref.abs().clamp(min=1))
            diff = float((~same).sum().item())
            us = timed(fn, iters)
            out.append(dict(context=context, users=users, tile=name, us=us,
                            gbps=key_bytes / us / 1e3, bad=diff))  # fmt: skip
        del q, pooled, table
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default="2048,131072,912384")
    ap.add_argument("--users", default="1,2,4,8")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--baseline")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = run(
        [int(x) for x in a.contexts.split(",")],
        [int(x) for x in a.users.split(",")],
        a.iters,
        baseline=a.baseline,
    )
    for r in rows:
        print(f"ctx {r['context']:>7} users {r['users']} {r['tile']:>10}: "
              f"{r['us']:9.1f} us {r['gbps']:7.1f} GB/s bad {r['bad']:.0f}")  # fmt: skip
    print("best per (context, users):")
    for key, group in itertools.groupby(rows, key=lambda r: (r["context"], r["users"])):
        best = min(group, key=lambda r: r["us"])
        print(f"  ctx {key[0]} users {key[1]}: {best['tile']} {best['us']:.1f} us")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
