# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 MoE glue kernels (qwen4_sm70/moe_glue.py) on CPU:

- the torch forms: tmq_routes_ref sends padding to expert 0 with weight 0,
  shared_gate_mul_ref is upstream's sigmoid(gate(x)) * out;
- Qwen4Sm70SharedMLP takes shared_gate_mul for gated fp16 CUDA rows and
  upstream's forward otherwise; the model build swaps it in unless
  VLLM_SM70_QWEN4_SHARED_GATE=0;
- the TMQ MoE path picks tmq_routes on CUDA unless
  VLLM_SM70_QWEN4_GGUF_ROUTES=0;
- the Triton kernels through Triton's interpreter against the torch forms,
  in a child pytest with TRITON_INTERPRET=1 (test_interpreted_suite), and
  compiled for sm_70.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _sm70_compile as aot


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(not INTERPRETED, reason="interpreted child run only")


@pytest.fixture(autouse=True)
def _stub_stable_libtorch(monkeypatch):
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )


def _glue():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.moe_glue")


def _routes_case(ids_dtype=torch.int32, w_dtype=torch.float32, m=5, top_k=8):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 256, (m, top_k), generator=g).to(ids_dtype)
    ids[1] = -1
    ids[3, 2] = -1
    weights = torch.rand(m, top_k, generator=g).to(w_dtype)
    return weights, ids


def _gate_case(m, k=2048, h=2048, w_dtype=torch.float16, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, k, generator=g) * 0.5).half()
    w = (torch.randn(1, k, generator=g) * 0.05).to(w_dtype)
    out = torch.randn(m, h, generator=g).half()
    return x, w, out


def _gate_exact(x, w, out):
    """fp64 dot, then the fp16 rounding points of the torch form."""
    gate = (x.double() @ w.double().reshape(-1, 1)).half()
    s = torch.sigmoid(gate.float()).half()
    return (s.float() * out.float()).half()


# --- torch forms ---------------------------------------------------------------


def test_routes_ref_sends_padding_to_expert_zero():
    weights, ids = _routes_case(torch.int64, torch.float16)
    w, i = _glue().tmq_routes_ref(weights, ids)
    assert i.dtype == torch.int32 and w.dtype == torch.float32
    assert i.is_contiguous() and w.is_contiguous()
    pad = ids < 0
    assert i[pad].eq(0).all() and w[pad].eq(0).all()
    assert torch.equal(i[~pad], ids[~pad].int())
    assert torch.equal(w[~pad], weights[~pad].float())


def test_gate_ref_is_upstream_form():
    x, w, out = _gate_case(3, k=64, h=32)
    want = torch.sigmoid(torch.nn.functional.linear(x.float(), w.float()).half()) * out
    got = _glue().shared_gate_mul_ref(x.float(), w, out.float()).half()
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


# --- dispatch ----------------------------------------------------------------------


def _shared_mlp(monkeypatch, gate_bias=None):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models import qwen3_moe

    glue = _glue()
    monkeypatch.setattr(qwen3_moe, "maybe_fused_act_quant", lambda act, x, lin: act(x))
    mlp = glue.Qwen4Sm70SharedMLP.__new__(glue.Qwen4Sm70SharedMLP)
    torch.nn.Module.__init__(mlp)
    gate = torch.nn.Module()
    gate.weight = torch.nn.Parameter(torch.randn(1, 16).half(), requires_grad=False)
    gate.bias = gate_bias
    gate.quant_method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
    gate.forward = lambda x: (
        torch.nn.functional.linear(x, gate.weight.to(x.dtype)),
        None,
    )
    mlp.expert_gate = gate
    mlp.gate_up_proj = lambda x: (torch.cat([x, x], -1), None)
    mlp.act_fn = lambda gu: gu[..., :16] * 2
    mlp.down_proj = lambda x: (x + 1, None)
    calls = []

    def fused(x, w, out):
        calls.append((x, w, out))
        return out * 0

    monkeypatch.setattr(glue, "shared_gate_mul", fused)
    return mlp, calls


def test_shared_mlp_takes_the_kernel_on_cuda_rows(monkeypatch):
    mlp, calls = _shared_mlp(monkeypatch)
    x = torch.randn(3, 16).half()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    y = mlp(x)
    assert len(calls) == 1 and y.eq(0).all()
    cx, cw, cout = calls[0]
    assert cx is x and torch.equal(cw, mlp.expert_gate.weight)
    assert torch.equal(cout, x * 2 + 1)


@pytest.mark.parametrize("case", ["cpu", "fp32", "bias", "no_gate"])
def test_shared_mlp_keeps_upstream_forward(monkeypatch, case):
    mlp, calls = _shared_mlp(
        monkeypatch, gate_bias=torch.zeros(1) if case == "bias" else None
    )
    x = torch.randn(3, 16)
    if case != "fp32":
        x = x.half()
    if case == "no_gate":
        mlp.expert_gate = None
    if case != "cpu":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    y = mlp(x.float() if case == "fp32" else x)
    assert not calls
    out = x * 2 + 1
    if case == "no_gate":
        assert torch.equal(y, out)
    else:
        gate = torch.nn.functional.linear(x, mlp.expert_gate.weight.to(x.dtype))
        assert torch.equal(y, torch.sigmoid(gate) * out)


@pytest.mark.parametrize("switch", [None, "0"])
def test_model_build_swaps_the_shared_mlp(monkeypatch, switch):
    from vllm.model_executor.models import qwen3_next

    from vllm_sm70.models.qwen4_sm70 import model

    if switch is None:
        monkeypatch.delenv("VLLM_SM70_QWEN4_SHARED_GATE", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_QWEN4_SHARED_GATE", switch)
    plain = qwen3_next.Qwen3NextMLP
    with model._sm70_build(torch.float16, False):
        inside = qwen3_next.Qwen3NextMLP
    assert qwen3_next.Qwen3NextMLP is plain
    if switch is None:
        assert inside is _glue().Qwen4Sm70SharedMLP and issubclass(inside, plain)
    else:
        assert inside is plain


@pytest.mark.parametrize("switch", [None, "0"])
def test_tmq_moe_routes(monkeypatch, switch):
    """On CUDA ids tmq_moe takes tmq_routes; with the switch at 0, the torch
    form. The ops are fakes that record what they get."""
    import vllm_sm70.ops
    from vllm_sm70.models.qwen4_gguf import moe_tmq

    glue = _glue()
    seen = []
    ops = types.SimpleNamespace(
        MAX_TOKENS=8,
        moe_gate_up_out=lambda h, x, ids, w, t, n: seen.append(("gu", ids)),
        moe_down_out=lambda o, h, ids, w, w2, t: seen.append(("down", ids, w)),
    )
    monkeypatch.setitem(sys.modules, "vllm_sm70.ops.gguf_tmq", ops)
    monkeypatch.setattr(vllm_sm70.ops, "gguf_tmq", ops, raising=False)
    if switch is None:
        monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_ROUTES", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_ROUTES", switch)
    used = []
    monkeypatch.setattr(
        glue, "tmq_routes", lambda w, i: used.append("tri") or glue.tmq_routes_ref(w, i)
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    meta = moe_tmq.TmqLayer(12, 14, 256, 256, 256, 1, 1)
    layer = types.SimpleNamespace(w13_qweight=None, w2_qweight=None)
    weights, ids = _routes_case()
    x = torch.zeros(ids.shape[0], 256).half()
    moe_tmq.tmq_moe(meta, layer, x, weights, ids)
    assert used == ([] if switch else ["tri"])
    _, want_ids = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(seen[0][1], want_ids) and torch.equal(seen[1][1], want_ids)


# --- Triton kernels, interpreted -------------------------------------------------


def test_interpreted_suite():
    """Run this module again with TRITON_INTERPRET=1 and require the
    interpreted cases to pass, none skipped."""
    if INTERPRETED:
        pytest.skip("this is the interpreted child run")
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider",
         "-m", "not gpu", "-k", "interp_"],
        env=env, capture_output=True, text=True, timeout=1800, check=False,
    )  # fmt: skip
    tail = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, tail
    summary = proc.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed.group(1)) >= 9, summary
    assert "skipped" not in summary, summary


@interpreted
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.float16])
def test_interp_routes_match_reference(ids_dtype, w_dtype):
    glue = _glue()
    weights, ids = _routes_case(ids_dtype, w_dtype, m=7, top_k=6)
    w, i = glue.tmq_routes(weights, ids)
    w_ref, i_ref = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(i, i_ref) and torch.equal(w, w_ref)


@interpreted
def test_interp_routes_read_row_strides():
    glue = _glue()
    weights, ids = _routes_case(m=4, top_k=8)
    wide_w, wide_i = torch.zeros(4, 12), torch.zeros(4, 12, dtype=torch.int32)
    wide_w[:, :8], wide_i[:, :8] = weights, ids
    w, i = glue.tmq_routes(wide_w[:, :8], wide_i[:, :8])
    w_ref, i_ref = glue.tmq_routes_ref(weights, ids)
    assert torch.equal(i, i_ref) and torch.equal(w, w_ref)


@interpreted
@pytest.mark.parametrize(
    "m, k, h, w_dtype",
    [(1, 2048, 2048, torch.float16), (2, 2048, 2048, torch.float32),
     (5, 2048, 2048, torch.float16), (3, 600, 300, torch.float16)],
)  # fmt: skip
def test_interp_gate_matches_reference(m, k, h, w_dtype):
    x, w, out = _gate_case(m, k, h, w_dtype)
    got = _glue().shared_gate_mul(x, w, out)
    want = _gate_exact(x, w, out)
    assert got.dtype == torch.float16 and got.shape == (m, h)
    scale = out.abs().max().item()
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3 * scale)
    assert (got == want).float().mean() > 0.99


@interpreted
def test_interp_gate_reads_row_strides():
    x, w, out = _gate_case(3, 256, 128)
    wide_x, wide_o = torch.zeros(3, 300).half(), torch.zeros(3, 160).half()
    wide_x[:, :256], wide_o[:, :128] = x, out
    got = _glue().shared_gate_mul(wide_x[:, :256], w, wide_o[:, :128])
    assert torch.equal(got, _glue().shared_gate_mul(x, w, out))


# --- compiled for sm_70 ----------------------------------------------------------


def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    glue = _glue()
    gate = {
        "x_ptr": "*fp16", "w_ptr": "*fp16", "out_ptr": "*fp16", "y_ptr": "*fp16",
        "K": "i32", "H": "i32", "stride_x": "i32", "stride_o": "i32", "stride_y": "i32",
        "BLOCK_K": glue.GATE_BLOCK_K, "BLOCK_H": glue.GATE_BLOCK_H,
    }  # fmt: skip
    routes = {
        "w_ptr": "*fp32", "id_ptr": "*i32", "w_out_ptr": "*fp32", "id_out_ptr": "*i32",
        "stride_w": "i32", "stride_id": "i32", "TOP_K": 8, "BLOCK": 8,
    }  # fmt: skip
    for kernel, args in (
        (glue._shared_gate_kernel, gate),
        (glue._routes_kernel, routes),
    ):
        ptx = aot.compile_ptx(kernel, args, num_warps=4)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
