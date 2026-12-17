# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 MoE glue kernels (qwen4_sm70/moe_glue.py) on an SM70 GPU:

- shared_gate_mul against upstream's torch form (cuBLAS GEMV, sigmoid,
  multiply) at Qwen4-35B-A3B sizes (hidden 2048), fp16 and fp32 gate
  weights, and captured in a CUDA graph;
- tmq_routes against the torch form, int32 and int64 ids, with padding
  rows, and captured in a CUDA graph;
- both read inputs with row strides wider than their rows.

    pytest -m gpu sm70/tests/ops/test_qwen4_moe_glue_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

HIDDEN = 2048


@pytest.fixture
def glue(monkeypatch):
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
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.moe_glue")


def _gate_case(m, w_dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, HIDDEN, generator=g, device="cuda") * 0.5).half()
    w = (torch.randn(1, HIDDEN, generator=g, device="cuda") * 0.05).to(w_dtype)
    out = torch.randn(m, HIDDEN, generator=g, device="cuda").half()
    return x, w, out


def _upstream(x, w, out):
    return torch.sigmoid(torch.nn.functional.linear(x, w.to(x.dtype))) * out


@pytest.mark.parametrize("m", [1, 2, 8, 33, 512])
@pytest.mark.parametrize("w_dtype", [torch.float16, torch.float32])
def test_gate_matches_upstream(glue, m, w_dtype):
    x, w, out = _gate_case(m, w_dtype)
    got = glue.shared_gate_mul(x, w, out)
    want = _upstream(x, w, out)
    scale = out.abs().max().item()
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3 * scale)


def test_gate_in_a_cuda_graph(glue):
    x, w, out = _gate_case(2, torch.float16)
    glue.shared_gate_mul(x, w, out)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = glue.shared_gate_mul(x, w, out)
    x2, _, out2 = _gate_case(2, torch.float16, seed=1)
    x.copy_(x2)
    out.copy_(out2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, glue.shared_gate_mul(x2, w, out2))


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_routes_match_reference(glue, ids_dtype):
    ids = torch.randint(0, 256, (16, 8), device="cuda").to(ids_dtype)
    ids[3] = -1
    ids[5, 1] = -1
    weights = torch.rand(16, 8, device="cuda")
    w, i = glue.tmq_routes(weights, ids)
    w_ref, i_ref = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(i, i_ref) and torch.equal(w, w_ref)


def test_routes_in_a_cuda_graph(glue):
    ids = torch.randint(0, 256, (2, 8), device="cuda", dtype=torch.int32)
    weights = torch.rand(2, 8, device="cuda")
    glue.tmq_routes(weights, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w, i = glue.tmq_routes(weights, ids)
    ids[1] = -1
    weights.copy_(torch.rand(2, 8, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    w_ref, i_ref = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(i, i_ref) and torch.equal(w, w_ref)


def test_routes_read_row_strides(glue):
    ids = torch.randint(0, 256, (4, 8), device="cuda", dtype=torch.int32)
    ids[2, 3] = -1
    weights = torch.rand(4, 8, device="cuda")
    wide_w = torch.zeros(4, 12, device="cuda")
    wide_i = torch.zeros(4, 12, device="cuda", dtype=torch.int32)
    wide_w[:, :8], wide_i[:, :8] = weights, ids
    w, i = glue.tmq_routes(wide_w[:, :8], wide_i[:, :8])
    w_ref, i_ref = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(i, i_ref) and torch.equal(w, w_ref)


def test_gate_reads_row_strides(glue):
    x, w, out = _gate_case(3, torch.float16)
    wide_x = torch.zeros(3, HIDDEN + 64, device="cuda").half()
    wide_o = torch.zeros(3, HIDDEN + 32, device="cuda").half()
    wide_x[:, :HIDDEN], wide_o[:, :HIDDEN] = x, out
    got = glue.shared_gate_mul(wide_x[:, :HIDDEN], w, wide_o[:, :HIDDEN])
    assert torch.equal(got, glue.shared_gate_mul(x, w, out))
