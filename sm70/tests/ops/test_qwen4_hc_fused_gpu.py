# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 hyper-connection kernels (qwen4_sm70/hc_triton.py) on an SM70
GPU, at Qwen4-35B-A3B shapes (H 2048, 4 streams, rank 256, the merged down
weight padded to 272 rows), 1 to MAX_M tokens:

- against upstream's unfused ops: F.linear then hc_silu (with and without
  injection), and F.linear then hc_gate_mix (UP models/qwen4_exp/nvidia/
  ops/hc.py);
- bitwise equal under CUDA-graph replay;
- a benchmark (marked slow) that times fused against unfused, both
  captured in CUDA graphs, per token count, and prints a table.

    pytest -m gpu sm70/tests/ops/test_qwen4_hc_fused_gpu.py
    pytest -m "gpu and slow" -s sm70/tests/ops/test_qwen4_hc_fused_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

H, HC, R = 2048, 4, 256
PAD = (-(R + HC)) % 16
TOL = 1e-3
ROWS = range(1, 17)


def max_abs_rel(got, want):
    return float((got.float() - want.float()).abs().max() / want.float().abs().max())


@pytest.fixture
def mods(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )
    k = importlib.import_module("vllm_sm70.models.qwen4_sm70.hc_triton")
    up = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.hc")
    return k, up


def _rand(*shape, scale=1.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, generator=g, device="cuda") * scale).half()


def _weights(seed=1):
    w_down = _rand(R + HC + PAD, HC * H, scale=0.01, seed=seed)
    w_final = _rand(R, HC * H, scale=0.01, seed=seed + 1)
    w_up = _rand(HC * H, R, scale=0.05, seed=seed + 2)
    return w_down, w_final, w_up


def unfused_down(up, xn, w, injection):
    """Upstream GatedResidual._down_and_inject on sm_70."""
    y = torch.nn.functional.linear(xn, w)
    if not injection:
        return up.hc_silu(y, HC), None
    lowrank, inj, _ = y.split([R, HC, PAD], dim=-1)
    return up.hc_silu(lowrank, HC), inj


def unfused_up(up, lowrank, xn, w_up):
    """Upstream GatedResidual._up_gate_mix on sm_70."""
    return up.hc_gate_mix(xn, torch.nn.functional.linear(lowrank, w_up), HC)


@torch.inference_mode()
@pytest.mark.parametrize("injection", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_down_matches_upstream(mods, rows, injection):
    k, up = mods
    w_down, w_final, _ = _weights()
    w = w_down if injection else w_final
    xn = _rand(rows, HC * H, seed=rows)
    low, inj = k.hc_down_silu(xn, w, R, HC, injection)
    want_low, want_inj = unfused_down(up, xn, w, injection)
    assert max_abs_rel(low, want_low) <= TOL
    if injection:
        assert max_abs_rel(inj, want_inj) <= TOL
    else:
        assert inj is None


@torch.inference_mode()
@pytest.mark.parametrize("rows", ROWS)
def test_up_gate_mix_matches_upstream(mods, rows):
    k, up = mods
    _, _, w_up = _weights()
    xn = _rand(rows, HC * H, seed=rows)
    lowrank = _rand(rows, R, scale=0.3, seed=100 + rows)
    got = k.hc_up_gate_mix(lowrank, xn, w_up, HC)
    assert max_abs_rel(got, unfused_up(up, lowrank, xn, w_up)) <= TOL


def _capture(step):
    """`step` captured in a CUDA graph after one eager warm-up run."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out


@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_graph_replay_is_bitwise(mods, rows):
    k, _ = mods
    w_down, _, w_up = _weights()
    xn = _rand(rows, HC * H, seed=3)

    def step():
        low, inj = k.hc_down_silu(xn, w_down, R, HC, True)
        return low, inj, k.hc_up_gate_mix(low, xn, w_up, HC)

    eager = step()
    graph, out = _capture(step)
    for t in out:
        t.zero_()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(out, eager):
        assert torch.equal(got, want)


def _time_us(graph, iters=200):
    for _ in range(10):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters


@pytest.mark.slow
@torch.inference_mode()
def test_benchmark_fused_against_unfused(mods):
    """One HC mix (down with injection, then up) per graph replay, repeated
    `reps` times inside the graph so launch gaps count as in a decode step."""
    k, up = mods
    w_down, w_final, w_up = _weights()
    reps = 8
    print(f"\nHC mix x{reps} per graph (us per mix); final: down without injection")
    print(" M | unfused | fused | speedup | final unfused | final fused")
    for rows in ROWS:
        xn = _rand(rows, HC * H, seed=rows)

        def make(fused, injection, xn=xn):
            w = w_down if injection else w_final

            def step():
                for _ in range(reps):
                    if fused:
                        low, _ = k.hc_down_silu(xn, w, R, HC, injection)
                        out = k.hc_up_gate_mix(low, xn, w_up, HC)
                    else:
                        low, _ = unfused_down(up, xn, w, injection)
                        out = unfused_up(up, low, xn, w_up)
                return out

            return _capture(step)[0]

        t = [
            _time_us(make(fused, inj)) / reps
            for inj in (True, False)
            for fused in (False, True)
        ]
        assert min(t) > 0
        print(
            f"{rows:2d} | {t[0]:7.1f} | {t[1]:5.1f} | {t[0] / t[1]:6.2f}x"
            f" | {t[2]:13.1f} | {t[3]:11.1f}"
        )
