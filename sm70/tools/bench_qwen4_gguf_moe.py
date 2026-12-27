#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-layer timing of the Qwen4-35B-A3B GGUF MoE paths over 32 rows on one V100.

One routed-expert layer at the TP2 shard shapes (256 experts, 256
intermediate rows, hidden 2048, top 8; w13 Q4_K, w2 Q6_K unless --w2-type
12), random routes. Per row count it times, in ms per layer call:
  unpack  gguf_planes.unpack_planes of w13 and w2 (what models/qwen4_gguf/
          moe_tmq.py's _RawLayer does every call)
  raw     unpack + the plugin's MoE: its MMQ kernels under 1024 rows,
          plugin_compat.moe_dequant_gemm from 1024 (the kill-switch path)
  tmq     moe_tmq.tmq_moe, MAX_TOKENS rows per kernel call
  plane   moe_tmq.plane_dequant_moe (dequantize from the planes, GEMMs)
It also prints the weight bytes tmq reads: the distinct experts of each
8-row slice times the bytes of one expert. Needs an SM70 GPU and _sm70_C.

  python sm70/tools/bench_qwen4_gguf_moe.py [--rows 33,64,...] [--iters 10]
"""

# ruff: noqa: B023 (each closure is timed before its loop variables move on)
from __future__ import annotations

import argparse
import statistics
import types

import torch

EXPERTS, N, HIDDEN, TOP_K = 256, 256, 2048, 8
Q4_K, Q6_K = 12, 14
ROWS = (33, 64, 128, 256, 512, 1024, 2048, 8192)


def timed(fn, iters):
    """Median ms of `fn()` over `iters` eager calls, after two warm-ups."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def raw_rows(gen, experts, rows, k, gtype):
    from vllm_sm70.quant.gguf_planes import BLOCK_BYTES

    nb, size = k // 256, BLOCK_BYTES[gtype]
    raw = torch.randint(
        0, 256, (experts, rows, nb, size), generator=gen, device="cuda",
        dtype=torch.uint8,
    )  # fmt: skip
    d = torch.rand(experts, rows, nb, 2, generator=gen, device="cuda") * 2e-3 + 1e-4
    d = d.half().view(torch.uint8).view(experts, rows, nb, 4)
    if gtype == Q4_K:
        raw[..., 0:4] = d
    else:
        raw[..., 208:210] = d[..., 0:2]
    return raw.view(experts, rows, nb * size)


def build_layer(t2):
    from vllm_sm70.models.qwen4_gguf.moe_tmq import TmqLayer
    from vllm_sm70.quant import gguf_planes as gp

    gen = torch.Generator(device="cuda").manual_seed(0)
    p1, p2 = gp.plane_bytes(Q4_K, N, HIDDEN), gp.plane_bytes(t2, HIDDEN, N)
    w13 = torch.empty(EXPERTS, 2 * p1, dtype=torch.uint8, device="cuda")
    w2 = torch.empty(EXPERTS, p2, dtype=torch.uint8, device="cuda")
    for e0 in range(0, EXPERTS, 32):
        raw = raw_rows(gen, 32, 2 * N, HIDDEN, Q4_K).view(64, N, -1)
        w13[e0 : e0 + 32] = gp.pack_planes(raw, Q4_K).view(32, -1)
        w2[e0 : e0 + 32] = gp.pack_planes(raw_rows(gen, 32, HIDDEN, N, t2), t2)
    layer = types.SimpleNamespace(w13_qweight=w13, w2_qweight=w2)
    return TmqLayer(Q4_K, t2, N, HIDDEN, HIDDEN, p1, p2), layer


def routes(m, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, HIDDEN, generator=gen, device="cuda") * 0.1).half()
    logits = torch.randn(m, EXPERTS, generator=gen, device="cuda")
    weights, ids = logits.softmax(-1).topk(TOP_K, dim=1)
    return x, weights.contiguous(), ids.to(torch.int32).contiguous()


def raw_path(meta, layer, x, weights, ids):
    from vllm_gguf_plugin.quantization.fused_moe import _fused_moe_gguf

    from vllm_sm70.models.qwen4_gguf import plugin_compat
    from vllm_sm70.quant import gguf_planes as gp

    e = layer.w13_qweight.shape[0]
    halves = layer.w13_qweight.view(2 * e, meta.p1)
    w13 = gp.unpack_planes(halves, meta.type13, meta.n, meta.k).view(e, 2 * meta.n, -1)
    w2 = gp.unpack_planes(layer.w2_qweight, meta.type2, meta.h, meta.n)
    if x.shape[0] >= plugin_compat.MOE_DEQUANT_ROWS:
        return plugin_compat.moe_dequant_gemm(
            x, w13, w2, weights, ids, meta.type13, meta.type2
        )
    return _fused_moe_gguf(x, w13, w2, weights, ids, meta.type13, meta.type2, "silu")


def unpack_only(meta, layer):
    from vllm_sm70.quant import gguf_planes as gp

    e = layer.w13_qweight.shape[0]
    gp.unpack_planes(layer.w13_qweight.view(2 * e, meta.p1), meta.type13, N, HIDDEN)
    gp.unpack_planes(layer.w2_qweight, meta.type2, HIDDEN, N)


def tmq_bytes(meta, ids, step):
    per_expert = 2 * meta.p1 + meta.p2
    slices = ids.split(step)
    return sum(int(s.unique().numel()) for s in slices) * per_expert


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default=",".join(map(str, ROWS)))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--w2-type", type=int, default=Q6_K, choices=(Q4_K, Q6_K))
    ap.add_argument("--tmq-max", type=int, default=2048, help="largest tmq row count")
    args = ap.parse_args()
    from vllm_sm70.models.qwen4_gguf import moe_tmq
    from vllm_sm70.ops import gguf_tmq

    if not gguf_tmq.has_ops():
        raise SystemExit("_sm70_C has no gguf_tmq ops")
    meta, layer = build_layer(args.w2_type)
    print(f"layer: {EXPERTS} experts, n={N}, hidden={HIDDEN}, w2 type {args.w2_type}")
    print(f"{'rows':>6} {'unpack':>8} {'raw':>8} {'tmq':>8} {'plane':>8}  tmq MB")
    t_unpack = timed(lambda: unpack_only(meta, layer), args.iters)
    for m in (int(r) for r in args.rows.split(",")):
        x, weights, ids = routes(m, seed=m)
        t_raw = timed(lambda: raw_path(meta, layer, x, weights, ids), args.iters)
        t_plane = timed(
            lambda: moe_tmq.plane_dequant_moe(meta, layer, x, weights, ids),
            args.iters,
        )
        t_tmq, mb = float("nan"), float("nan")
        if m <= args.tmq_max:
            t_tmq = timed(
                lambda: moe_tmq.tmq_moe(meta, layer, x, weights, ids), args.iters
            )
            mb = tmq_bytes(meta, ids, gguf_tmq.MAX_TOKENS) / 1e6
        print(
            f"{m:6d} {t_unpack:8.3f} {t_raw:8.3f} {t_tmq:8.3f} {t_plane:8.3f}"
            f"  {mb:8.1f}"
        )


if __name__ == "__main__":
    main()
