# SPDX-License-Identifier: Apache-2.0
"""GPU: the GGUF Q4_K / Q6_K dense decode op (gguf_tmq.dense_out).

Random valid GGUF rows are packed with gguf_planes.pack_planes. The
reference dequantizes the planes (gguf_planes.dequantize_planes, the op's
weight numerics), multiplies in FP32 and rounds once to FP16, like the op.
Every K split gives the same result, bit for bit, on repeated calls. A
column slice of a wider output is written and nothing else. A CUDA-graph
replay with new inputs matches eager calls exactly.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")

Q4_K, Q6_K = 12, 14


@pytest.fixture
def tmq(tm_gpu):
    from vllm_sm70.ops import gguf_tmq

    if not gguf_tmq.has_dense_op():
        pytest.fail("_sm70_C is loaded but has no gguf_tmq dense op")
    return gguf_tmq


def _raw(gen, rows, k, gtype):
    """Random valid GGUF rows [rows, k / 256 * block bytes] on CUDA."""
    from vllm_sm70.quant.gguf_planes import BLOCK_BYTES

    nb, size = k // 256, BLOCK_BYTES[gtype]
    raw = torch.randint(
        0, 256, (rows, nb, size), generator=gen, device="cuda", dtype=torch.uint8
    )

    def f16(lo, hi):
        v = torch.rand(rows, nb, generator=gen, device="cuda")
        return (lo + (hi - lo) * v).half().view(torch.uint8).view(rows, nb, 2)

    if gtype == Q4_K:
        raw[..., 0:2] = f16(1e-3, 4e-3)  # d
        raw[..., 2:4] = f16(1e-4, 1e-3)  # dmin
    else:
        raw[..., 208:210] = f16(2e-4, 1e-3)  # d
    return raw.view(rows, nb * size)


_W: dict = {}


def _weight(n, k, gtype):
    """(planes [P], fp32 W [n, k]) for a cached random weight."""
    from vllm_sm70.quant.gguf_planes import dequantize_planes, pack_planes

    key = (n, k, gtype)
    if key not in _W:
        _W.clear()
        gen = torch.Generator(device="cuda").manual_seed(hash(key) % 1000)
        planes = pack_planes(_raw(gen, n, k, gtype)[None], gtype)
        w = dequantize_planes(planes, gtype, n, k)[0].float()
        _W[key] = (planes.view(-1).contiguous(), w)
    return _W[key]


def _x(m, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(m, k, generator=gen, device="cuda") * 0.1).half()


def _close(got, want):
    atol = 2e-3 * float(want.float().abs().amax()) + 1e-3
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=atol)


@pytest.mark.parametrize(
    "n,k,gtype",
    [
        (2048, 2048, Q4_K),
        (2048, 2048, Q6_K),
        (512, 4096, Q4_K),
        (96, 2048, Q6_K),  # n % 64 != 0: one tile per CTA
        (4096, 512, Q4_K),
        (256, 8192, Q6_K),
    ],
)
@pytest.mark.parametrize("m", [1, 3, 8])
def test_dense_matches_dequantized_reference(tmq, n, k, gtype, m):
    planes, w = _weight(n, k, gtype)
    x = _x(m, k, seed=m)
    out = torch.full((m, n), float("nan"), dtype=torch.float16, device="cuda")
    tmq.dense_out(out, x, planes, gtype)
    _close(out, (x.float() @ w.T).half())


@pytest.mark.parametrize("gtype", [Q4_K, Q6_K])
def test_every_split_agrees_and_repeats(tmq, gtype):
    n, k, m = 512, 4096, 8
    planes, w = _weight(n, k, gtype)
    x = _x(m, k, seed=3)
    want = (x.float() @ w.T).half()
    for split in range(1, tmq.DENSE_MAX_SPLIT + 1):
        outs = []
        for _ in range(2):
            out = torch.empty(m, n, dtype=torch.float16, device="cuda")
            tmq.dense_out(out, x, planes, gtype, split=split)
            outs.append(out)
        assert torch.equal(outs[0], outs[1]), f"split {split} not deterministic"
        _close(outs[0], want)


def test_column_slice_of_a_wider_output(tmq):
    n, k, m = 256, 2048, 5
    planes, w = _weight(n, k, Q4_K)
    x = _x(m, k, seed=4)
    wide = torch.full((m, 3 * n), 7.0, dtype=torch.float16, device="cuda")
    tmq.dense_out(wide[:, n : 2 * n], x, planes, Q4_K)
    _close(wide[:, n : 2 * n], (x.float() @ w.T).half())
    assert wide[:, :n].eq(7).all() and wide[:, 2 * n :].eq(7).all()


def test_dense_cuda_graph_replay_matches_eager(tmq):
    n, k, m = 2048, 2048, 4
    planes, _ = _weight(n, k, Q6_K)
    s_x = _x(m, k, seed=5)
    s_out = torch.empty(m, n, dtype=torch.float16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tmq.dense_out(s_out, s_x, planes, Q6_K)  # warm up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tmq.dense_out(s_out, s_x, planes, Q6_K)
    for seed in range(6, 9):
        x = _x(m, k, seed=seed)
        s_x.copy_(x)
        graph.replay()
        out = torch.empty_like(s_out)
        tmq.dense_out(out, x, planes, Q6_K)
        torch.cuda.synchronize()
        assert torch.equal(s_out, out)
