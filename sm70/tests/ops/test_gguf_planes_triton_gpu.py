# SPDX-License-Identifier: Apache-2.0
"""GPU: the Qwen4 GGUF MoE paths over 32 rows (models/qwen4_gguf/moe_tmq.py).

- quant/gguf_planes_triton.py ``dequantize`` of the planes equals the
  plugin's ``ggml_dequantize`` of the raw rows and the torch form, bit for
  bit;
- ``plane_dequant_moe`` equals ``plugin_compat.moe_dequant_gemm`` on the raw
  rows, bit for bit;
- ``tmq_moe`` on 64 and 256 rows equals its 8-row slices run one by one,
  and its CUDA-graph replay equals eager calls.
"""

from __future__ import annotations

import types

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")

K, H, N, TOP_K = 2048, 2048, 256, 8
Q4_K, Q6_K = 12, 14


@pytest.fixture
def tmq(tm_gpu):
    from vllm_sm70.ops import gguf_tmq

    if not gguf_tmq.has_ops():
        pytest.fail("_sm70_C is loaded but has no gguf_tmq ops")
    return gguf_tmq


def _raw(gen, experts, rows, k, gtype):
    """Random valid GGUF rows [E, rows, k / 256 * block bytes] on CUDA."""
    from vllm_sm70.quant.gguf_planes import BLOCK_BYTES

    nb, size = k // 256, BLOCK_BYTES[gtype]
    raw = torch.randint(
        0, 256, (experts, rows, nb, size), generator=gen, device="cuda",
        dtype=torch.uint8,
    )  # fmt: skip

    def f16(lo, hi):
        v = torch.rand(experts, rows, nb, generator=gen, device="cuda")
        return (lo + (hi - lo) * v).half().view(torch.uint8).view(experts, rows, nb, 2)

    if gtype == Q4_K:
        raw[..., 0:2] = f16(1e-3, 4e-3)
        raw[..., 2:4] = f16(1e-4, 1e-3)
    else:
        raw[..., 208:210] = f16(2e-4, 1e-3)
    return raw.view(experts, rows, nb * size)


def _layer(experts, t1, t2, seed):
    """(meta, layer with planes, raw w13, raw w2)."""
    from vllm_sm70.models.qwen4_gguf.moe_tmq import TmqLayer
    from vllm_sm70.quant import gguf_planes as gp

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w13 = _raw(gen, experts, 2 * N, K, t1)
    w2 = _raw(gen, experts, H, N, t2)
    p1, p2 = gp.plane_bytes(t1, N, K), gp.plane_bytes(t2, H, N)
    halves = gp.pack_planes(w13.view(2 * experts, N, -1), t1)
    layer = types.SimpleNamespace(
        w13_qweight=halves.view(experts, 2 * p1).contiguous(),
        w2_qweight=gp.pack_planes(w2, t2).contiguous(),
    )
    return TmqLayer(t1, t2, N, K, H, p1, p2), layer, w13, w2


def _route(gen, experts, m):
    x = (torch.randn(m, K, generator=gen, device="cuda") * 0.1).half()
    logits = torch.rand(m, experts, generator=gen, device="cuda")
    weights, ids = logits.topk(TOP_K, dim=1)
    ids = ids.to(torch.int32)
    ids[0] = -1  # one padding row
    return x, (weights / weights.sum(1, keepdim=True)).contiguous(), ids


@pytest.mark.parametrize("gtype,rows,k", [(Q4_K, 2 * N, K), (Q6_K, H, N), (Q4_K, H, N)])
def test_dequantize_matches_plugin(tm_gpu, gtype, rows, k):
    from vllm_gguf_plugin import ops

    from vllm_sm70.quant import gguf_planes as gp
    from vllm_sm70.quant import gguf_planes_triton as gpt

    gen = torch.Generator(device="cuda").manual_seed(gtype + rows)
    raw = _raw(gen, 5, rows, k, gtype)
    got = gpt.dequantize(gp.pack_planes(raw, gtype)[1:4], gtype, rows, k)
    flat = raw[1:4].reshape(3 * rows, -1)
    want = ops.ggml_dequantize(flat, gtype, 3 * rows, k, torch.float16)
    assert torch.equal(got, want.view(3, rows, k))
    assert torch.equal(got, gpt.dequantize_ref(raw[1:4], gtype))


@pytest.mark.parametrize("t2", [Q4_K, Q6_K])
@pytest.mark.parametrize("m", [257, 1100])
def test_plane_dequant_matches_raw_dequant_gemm(tm_gpu, t2, m):
    from vllm_sm70.models.qwen4_gguf import moe_tmq, plugin_compat

    meta, layer, w13, w2 = _layer(64, Q4_K, t2, seed=m + t2)
    gen = torch.Generator(device="cuda").manual_seed(m)
    x, weights, ids = _route(gen, 64, m)
    got = moe_tmq.plane_dequant_moe(meta, layer, x, weights, ids)
    pad = ids < 0
    want = plugin_compat.moe_dequant_gemm(
        x, w13, w2, weights.masked_fill(pad, 0), ids.masked_fill(pad, 0), Q4_K, t2
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize("m", [64, 256])
def test_mid_rows_equal_their_slices(tmq, m):
    from vllm_sm70.models.qwen4_gguf import moe_tmq

    meta, layer, _, _ = _layer(256, Q4_K, Q6_K, seed=m)
    gen = torch.Generator(device="cuda").manual_seed(m + 1)
    x, weights, ids = _route(gen, 256, m)
    got = moe_tmq.tmq_moe(meta, layer, x, weights, ids)
    step = tmq.MAX_TOKENS
    parts = [
        moe_tmq.tmq_moe(meta, layer, x[r : r + step], weights[r : r + step],
                        ids[r : r + step])
        for r in range(0, m, step)
    ]  # fmt: skip
    assert torch.equal(got, torch.cat(parts))


def test_mid_rows_cuda_graph_replay_matches_eager(tmq):
    from vllm_sm70.models.qwen4_gguf import moe_tmq

    m = 128
    meta, layer, _, _ = _layer(256, Q4_K, Q6_K, seed=3)
    gen = torch.Generator(device="cuda").manual_seed(4)
    s_x, s_w, s_ids = _route(gen, 256, m)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe_tmq.tmq_moe(meta, layer, s_x, s_w, s_ids)  # warm up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s_out = moe_tmq.tmq_moe(meta, layer, s_x, s_w, s_ids)
    for _ in range(3):
        x, weights, ids = _route(gen, 256, m)
        s_x.copy_(x)
        s_w.copy_(weights)
        s_ids.copy_(ids)
        graph.replay()
        want = moe_tmq.tmq_moe(meta, layer, x, weights, ids)
        torch.cuda.synchronize()
        assert torch.equal(s_out, want)
