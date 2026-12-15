# SPDX-License-Identifier: Apache-2.0
"""GPU: the GGUF Q4_K / Q6_K MoE decode ops (vllm_sm70/ops/gguf_tmq.py).

Random valid GGUF expert rows are packed with gguf_planes.pack_planes. The
reference dequantizes the planes (gguf_planes.dequantize_planes, the kernel's
weight numerics), multiplies in FP32 and rounds at the same FP16 points as
the ops: gate and up, silu(gate), the product, each expert's down output and
the final sum. Expert ids repeat across tokens. A CUDA-graph test replays
both ops with new inputs and must match eager calls exactly.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")

K, H, TOP_K = 2048, 2048, 8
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
        0,
        256,
        (experts, rows, nb, size),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )

    def f16(lo, hi):
        v = torch.rand(experts, rows, nb, generator=gen, device="cuda")
        return (lo + (hi - lo) * v).half().view(torch.uint8).view(experts, rows, nb, 2)

    if gtype == Q4_K:
        raw[..., 0:2] = f16(1e-3, 4e-3)  # d
        raw[..., 2:4] = f16(1e-4, 1e-3)  # dmin
    else:
        raw[..., 208:210] = f16(2e-4, 1e-3)  # d
    return raw.view(experts, rows, nb * size)


class Experts:
    """w13 planes [E, 2 * P1] (gate then up) and w2 planes [E, P2]."""

    def __init__(self, experts, n, gtype13, gtype2, seed):
        from vllm_sm70.quant.gguf_planes import pack_planes

        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.n, self.gtype13, self.gtype2 = n, gtype13, gtype2
        gate = pack_planes(_raw(gen, experts, n, K, gtype13), gtype13)
        up = pack_planes(_raw(gen, experts, n, K, gtype13), gtype13)
        self.p1 = gate.shape[1]
        self.w13 = torch.cat([gate, up], dim=1).contiguous()
        self.w2 = pack_planes(_raw(gen, experts, H, n, gtype2), gtype2).contiguous()

    def dense(self, e):
        """FP32 (gate [n, K], up [n, K], down [H, n]) of expert e."""
        from vllm_sm70.quant.gguf_planes import dequantize_planes

        g = self.w13[e : e + 1, : self.p1].contiguous()
        u = self.w13[e : e + 1, self.p1 :].contiguous()
        d = self.w2[e : e + 1]
        return (
            dequantize_planes(g, self.gtype13, self.n, K)[0].float(),
            dequantize_planes(u, self.gtype13, self.n, K)[0].float(),
            dequantize_planes(d, self.gtype2, H, self.n)[0].float(),
        )


def _ids(gen, experts, m, pool):
    """[m, TOP_K] int32: distinct per token, drawn from a small shared pool."""
    pool = torch.randperm(experts, generator=gen, device="cuda")[:pool]
    rows = [
        pool[torch.randperm(len(pool), generator=gen, device="cuda")[:TOP_K]]
        for _ in range(m)
    ]
    return torch.stack(rows).to(torch.int32).contiguous()


def _reference(w, x, ids, weights):
    """(hidden [M, TOP_K, n] fp16, out [M, H] fp16) with the ops' fp16 points."""
    m = x.shape[0]
    hidden = torch.empty(m, TOP_K, w.n, dtype=torch.float16, device="cuda")
    cache = {}
    for e in ids.unique().tolist():
        cache[e] = w.dense(e)
    for i in range(m):
        for j in range(TOP_K):
            g, u, _ = cache[int(ids[i, j])]
            gv = (g @ x[i].float()).half().float()
            uv = (u @ x[i].float()).half().float()
            silu = (gv * torch.sigmoid(gv)).half().float()
            hidden[i, j] = (silu * uv).half()
    out = torch.zeros(m, H, dtype=torch.float32, device="cuda")
    for i in range(m):
        for j in range(TOP_K):
            _, _, d = cache[int(ids[i, j])]
            y = (d @ hidden[i, j].float()).half().float()
            out[i] += y * weights[i, j]
    return hidden, out.half()


def _close(got, want):
    atol = 2e-3 * float(want.float().abs().amax()) + 1e-3
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=atol)


_EXPERTS: dict = {}


def _experts(experts, n, gtype13, gtype2):
    key = (experts, n, gtype13, gtype2)
    if key not in _EXPERTS:
        _EXPERTS.clear()
        _EXPERTS[key] = Experts(experts, n, gtype13, gtype2, seed=hash(key) % 1000)
    return _EXPERTS[key]


@pytest.mark.parametrize(
    "experts,n,gtype13,gtype2",
    [
        (16, 256, Q4_K, Q4_K),
        (16, 256, Q4_K, Q6_K),
        (256, 256, Q4_K, Q6_K),
        (256, 256, Q4_K, Q4_K),
        (64, 512, Q4_K, Q6_K),
        (64, 256, Q6_K, Q4_K),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 5, 8])
def test_moe_matches_dequantized_reference(tmq, experts, n, gtype13, gtype2, m):
    w = _experts(experts, n, gtype13, gtype2)
    gen = torch.Generator(device="cuda").manual_seed(1000 * m + experts)
    ids = _ids(gen, experts, m, pool=min(experts, TOP_K + 4))
    x = (torch.randn(m, K, generator=gen, device="cuda") * 0.1).half()
    weights = torch.rand(m, TOP_K, generator=gen, device="cuda") / TOP_K
    want_hidden, want_out = _reference(w, x, ids, weights)

    hidden = torch.full((m, TOP_K, n), float("nan"), dtype=torch.float16, device="cuda")
    tmq.moe_gate_up_out(hidden, x, ids, w.w13, gtype13, n)
    _close(hidden, want_hidden)

    # Down on the reference hidden, so its check does not include gate/up error.
    out = torch.full((m, H), float("nan"), dtype=torch.float16, device="cuda")
    tmq.moe_down_out(out, want_hidden, ids, weights, w.w2, gtype2)
    _close(out, want_out)


def test_moe_cuda_graph_replay_matches_eager(tmq):
    m, n, experts = 4, 256, 64
    w = _experts(experts, n, Q4_K, Q6_K)
    gen = torch.Generator(device="cuda").manual_seed(7)

    def inputs():
        ids = _ids(gen, experts, m, pool=TOP_K + 2)
        x = (torch.randn(m, K, generator=gen, device="cuda") * 0.1).half()
        weights = torch.rand(m, TOP_K, generator=gen, device="cuda") / TOP_K
        return ids, x, weights

    def run(ids, x, weights, hidden, out):
        tmq.moe_gate_up_out(hidden, x, ids, w.w13, Q4_K, n)
        tmq.moe_down_out(out, hidden, ids, weights, w.w2, Q6_K)

    s_ids, s_x, s_w = inputs()
    s_hidden = torch.empty(m, TOP_K, n, dtype=torch.float16, device="cuda")
    s_out = torch.empty(m, H, dtype=torch.float16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(s_ids, s_x, s_w, s_hidden, s_out)  # warm up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(s_ids, s_x, s_w, s_hidden, s_out)

    for _ in range(3):
        ids, x, weights = inputs()
        s_ids.copy_(ids)
        s_x.copy_(x)
        s_w.copy_(weights)
        graph.replay()
        hidden = torch.empty_like(s_hidden)
        out = torch.empty_like(s_out)
        run(ids, x, weights, hidden, out)
        torch.cuda.synchronize()
        assert torch.equal(s_hidden, hidden)
        assert torch.equal(s_out, out)
