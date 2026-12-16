# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 hyper-connection kernels (qwen4_sm70/hc_triton.py) and the
mixer that calls them (qwen4_sm70/hc_layer.py), on CPU:

- the kill switch VLLM_SM70_QWEN4_HC_FUSED and the route choice: 1 to MAX_M
  fp16 tokens on the GPU through a plain linear module with a contiguous
  fp16 weight and no bias take the kernels; anything else takes upstream's
  path;
- the kernels through Triton's interpreter against torch forms of the
  unfused upstream ops (fp16 GEMM output, then hc_silu or hc_gate_mix), in a
  child pytest with TRITON_INTERPRET=1 (test_interpreted_suite);
- the kernels compiled for sm_70 at every tile config.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import pathlib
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

SRC = (
    pathlib.Path(__file__).resolve().parents[2]
    / "vllm_sm70"
    / "models"
    / "qwen4_sm70"
    / "hc_triton.py"
)
SWITCH = "VLLM_SM70_QWEN4_HC_FUSED"
INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(not INTERPRETED, reason="interpreted child run only")
# Small shapes for the interpreter; REAL is Qwen4-35B-A3B (H, HC, R).
H, HC, R = 128, 4, 64
REAL = (2048, 4, 256)
ROWS = (1, 2, 3, 8, 16)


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


def _kernels():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.hc_triton")


def _layer():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.hc_layer")


def _rand(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).half()


def _pad(rank, hc):
    return (-(rank + hc)) % 16


# --- torch forms of the unfused upstream ops --------------------------------------


def down_ref(xn, w, rank, hc, injection):
    """F.linear in fp16 (fp32 sums), split, then hc_silu."""
    g = (xn.float() @ w.float().T).half()
    s = g[:, :rank].float() / hc
    low = (s * torch.sigmoid(s)).half()
    return low, (g[:, rank : rank + hc] if injection else None)


def up_ref(lowrank, xn, w, hc):
    """F.linear in fp16 (fp32 sums), then hc_gate_mix: streams 0..hc-1 summed
    in fp32, divided by hc."""
    gate = (lowrank.float() @ w.float().T).half().float()
    hidden = xn.shape[1] // hc
    acc = torch.zeros(xn.shape[0], hidden)
    for s in range(hc):
        cols = slice(s * hidden, (s + 1) * hidden)
        acc += torch.sigmoid(gate[:, cols]) * xn[:, cols].float()
    return (acc / hc).half()


def _close(got, want):
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3)


# --- source, switch, configs -------------------------------------------------------


def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", SRC.read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


def test_switch_is_registered():
    from vllm_sm70 import envs

    assert _layer().SWITCH == SWITCH
    assert SWITCH in envs.environment_variables()


def test_configs_cover_every_row_count():
    k = _kernels()
    for rows in range(1, k.MAX_M + 1):
        bm = k.block_m(rows)
        assert bm >= rows and bm & (bm - 1) == 0
        assert bm in k.DOWN_CONFIGS and bm in k.UP_CONFIGS


# --- route choice ------------------------------------------------------------------


def _linear(kind, weight, bias=None):
    """A `kind` module holding `weight`, built without vLLM's parallel state."""
    lin = kind.__new__(kind)
    torch.nn.Module.__init__(lin)
    lin.weight = torch.nn.Parameter(weight, requires_grad=False)
    lin.bias = bias
    return lin


def _mixer(use_combine, hidden=H, hc=HC, rank=R, seed=0, dtype=torch.float16):
    """A Qwen4Sm70GatedResidual with the projections of upstream's
    __init__ (merged padded down+inject, or down only; up)."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
    )

    cls = _layer().Qwen4Sm70GatedResidual
    m = cls.__new__(cls)
    torch.nn.Module.__init__(m)
    m.hc_lowrank, m.hc_count, m.hidden_size = rank, hc, hidden
    m.use_combine = use_combine
    m.pad_size = _pad(rank, hc) if use_combine else 0
    k = hc * hidden
    if use_combine:
        w = _rand(rank + hc + m.pad_size, k, seed=seed, scale=0.03).to(dtype)
        m.input_mix_weight_down_block_inject = _linear(MergedColumnParallelLinear, w)
    else:
        w = _rand(rank, k, seed=seed, scale=0.03).to(dtype)
        m.input_mix_weight_down = _linear(ReplicatedLinear, w)
    w_up = _rand(k, rank, seed=seed + 1, scale=0.1).to(dtype)
    m.input_mix_weight_up = _linear(ReplicatedLinear, w_up)
    return m


def _down_linear(m):
    if m.use_combine:
        return m.input_mix_weight_down_block_inject
    return m.input_mix_weight_down


@pytest.fixture
def route(monkeypatch):
    """hc_layer on a pretend GPU, with the kernels and upstream's methods
    replaced by recorders; returns the list of calls."""
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    layer, calls = _layer(), []
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(layer, "_on_gpu", lambda t: True)
    monkeypatch.setattr(layer._compat, "AVAILABLE", True)

    def record(name):
        return lambda *args: calls.append(name) or (None, None)

    monkeypatch.setattr(layer.hc_triton, "hc_down_silu", record("fused_down"))
    monkeypatch.setattr(layer.hc_triton, "hc_up_gate_mix", record("fused_up"))
    monkeypatch.setattr(GatedResidual, "_down_and_inject", record("down"))
    monkeypatch.setattr(GatedResidual, "_up_gate_mix", record("up"))
    return calls


def _run(m, rows, dtype=torch.float16):
    xn = _rand(rows, m.hc_count * m.hidden_size, seed=9).to(dtype)
    m._down_and_inject(xn)
    m._up_gate_mix(_rand(rows, m.hc_lowrank, seed=10).to(dtype), xn)


@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("rows", [1, 2, 16])
def test_route_takes_the_kernels(route, use_combine, rows):
    _run(_mixer(use_combine), rows)
    assert route == ["fused_down", "fused_up"]


@pytest.mark.parametrize("use_combine", [True, False])
def test_route_falls_back_past_max_m(route, use_combine):
    _run(_mixer(use_combine), _kernels().MAX_M + 1)
    assert route == ["down", "up"]


@pytest.mark.parametrize(
    "value, fused", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_kernels_off(route, monkeypatch, value, fused):
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    _run(_mixer(True), 4)
    assert route == (["fused_down", "fused_up"] if fused else ["down", "up"])


def test_route_falls_back_for_fp32(route):
    _run(_mixer(True, dtype=torch.float32), 4, dtype=torch.float32)
    assert route == ["down", "up"]


def test_route_falls_back_for_cpu_tensors(route, monkeypatch):
    monkeypatch.setattr(_layer(), "_on_gpu", lambda t: t.is_cuda)
    _run(_mixer(True), 4)
    assert route == ["down", "up"]


def test_route_falls_back_without_triton(route, monkeypatch):
    monkeypatch.setattr(_layer()._compat, "AVAILABLE", False)
    _run(_mixer(True), 4)
    assert route == ["down", "up"]


def test_route_falls_back_for_a_wrapped_module(route):
    """A LoRA wrapper (or any other class) replaces the plain module."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class Wrapped(ReplicatedLinear):
        pass

    m = _mixer(True)
    m.input_mix_weight_up = _linear(Wrapped, m.input_mix_weight_up.weight.data)
    m.input_mix_weight_down_block_inject = _linear(
        Wrapped, m.input_mix_weight_down_block_inject.weight.data
    )
    _run(m, 4)
    assert route == ["down", "up"]


@pytest.mark.parametrize("change", ["bias", "strided"])
def test_route_falls_back_for_a_bias_or_strided_weight(route, change):
    m = _mixer(True)
    for lin in (_down_linear(m), m.input_mix_weight_up):
        w = lin.weight.data
        if change == "bias":
            lin.bias = torch.nn.Parameter(torch.zeros(w.shape[0], dtype=w.dtype))
        else:
            lin.weight = torch.nn.Parameter(
                torch.empty(w.shape[1], w.shape[0], dtype=w.dtype).T,
                requires_grad=False,
            )
    _run(m, 4)
    assert route == ["down", "up"]


# --- Triton kernels, interpreted -------------------------------------------------


@pytest.mark.integration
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
    assert passed and int(passed.group(1)) >= 25, summary
    assert "skipped" not in summary, summary


@interpreted
@pytest.mark.parametrize("injection", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_interp_down_matches_unfused(rows, injection):
    k = _kernels()
    xn = _rand(rows, HC * H, seed=rows)
    n = R + HC + _pad(R, HC) if injection else R
    w = _rand(n, HC * H, seed=100 + rows, scale=0.03)
    low, inj = k.hc_down_silu(xn, w, R, HC, injection)
    want_low, want_inj = down_ref(xn, w, R, HC, injection)
    assert low.dtype == torch.float16 and low.shape == (rows, R)
    _close(low, want_low)
    if injection:
        assert inj.dtype == torch.float16 and inj.shape == (rows, HC)
        _close(inj, want_inj)
    else:
        assert inj is None


@interpreted
@pytest.mark.parametrize("rows", ROWS)
def test_interp_up_gate_mix_matches_unfused(rows):
    k = _kernels()
    lowrank = _rand(rows, R, seed=rows)
    xn = _rand(rows, HC * H, seed=50 + rows)
    w = _rand(HC * H, R, seed=200 + rows, scale=0.1)
    out = k.hc_up_gate_mix(lowrank, xn, w, HC)
    assert out.dtype == torch.float16 and out.shape == (rows, H)
    _close(out, up_ref(lowrank, xn, w, HC))


@interpreted
@pytest.mark.parametrize("split", [1, 3, 8])
def test_interp_down_any_split(monkeypatch, split):
    """K slices that do not divide K evenly, summed in a second launch."""
    k = _kernels()
    monkeypatch.setitem(k.DOWN_CONFIGS, 4, (8, 32, split, 4))
    xn = _rand(3, 4 * 100, seed=1)
    w = _rand(R + 4 + _pad(R, 4), 4 * 100, seed=2, scale=0.03)
    low, inj = k.hc_down_silu(xn, w, R, 4, True)
    want_low, want_inj = down_ref(xn, w, R, 4, True)
    _close(low, want_low)
    _close(inj, want_inj)


@interpreted
def test_interp_strided_inputs():
    k = _kernels()
    xn = _rand(5, HC * H + 8, seed=3)[:, : HC * H]
    lowrank = _rand(5, R + 8, seed=4)[:, :R]
    w_down = _rand(R + HC + _pad(R, HC), HC * H, seed=5, scale=0.03)
    w_up = _rand(HC * H, R, seed=6, scale=0.1)
    low, inj = k.hc_down_silu(xn, w_down, R, HC, True)
    want_low, want_inj = down_ref(xn, w_down, R, HC, True)
    _close(low, want_low)
    _close(inj, want_inj)
    _close(k.hc_up_gate_mix(lowrank, xn, w_up, HC), up_ref(lowrank, xn, w_up, HC))


@interpreted
@pytest.mark.parametrize("rows", [1, 16])
def test_interp_real_shapes(rows):
    k = _kernels()
    hidden, hc, rank = REAL
    xn = _rand(rows, hc * hidden, seed=7)
    w_down = _rand(rank + hc + _pad(rank, hc), hc * hidden, seed=8, scale=0.01)
    w_up = _rand(hc * hidden, rank, seed=9, scale=0.05)
    low, inj = k.hc_down_silu(xn, w_down, rank, hc, True)
    want_low, want_inj = down_ref(xn, w_down, rank, hc, True)
    _close(low, want_low)
    _close(inj, want_inj)
    _close(k.hc_up_gate_mix(low, xn, w_up, hc), up_ref(low, xn, w_up, hc))


@interpreted
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("rows", [2, 16])
def test_interp_mixer_matches_unfused(monkeypatch, use_combine, rows):
    """The mixer's two steps on the kernels, from its own weights."""
    layer = _layer()
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(layer, "_on_gpu", lambda t: True)
    m = _mixer(use_combine, seed=rows)
    xn = _rand(rows, HC * H, seed=11)
    low, inj = m._down_and_inject(xn)
    want_low, want_inj = down_ref(xn, _down_linear(m).weight, R, HC, use_combine)
    _close(low, want_low)
    if use_combine:
        _close(inj, want_inj)
    else:
        assert inj is None
    out = m._up_gate_mix(low, xn)
    _close(out, up_ref(low, xn, m.input_mix_weight_up.weight, HC))


# --- compiled for sm_70 ----------------------------------------------------------


@pytest.mark.integration
def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    k = _kernels()
    hidden, hc, rank = REAL
    i32 = "i32"
    for bm, (bn, bk, split, warps) in k.DOWN_CONFIGS.items():
        for injection in (True, False):
            n_out = rank + hc if injection else rank
            shared = {"RANK": rank, "HC": hc, "HAS_INJ": injection, "N_OUT": n_out,
                      "SPLIT_K": split, "BLOCK_M": bm}  # fmt: skip
            down = {
                "x_ptr": "*fp16", "w_ptr": "*fp16", "low_ptr": "*fp16",
                "inj_ptr": "*fp16", "part_ptr": "*fp32" if split > 1 else "*fp16",
                **dict.fromkeys(("stride_x", "stride_w", "stride_low", "stride_inj",
                                 "rows", "k_in", "k_split"), i32),
                **shared, "BLOCK_N": bn, "BLOCK_K": bk,
            }  # fmt: skip
            kernels = [(k._hc_down_kernel, down, warps)]
            if split > 1:
                reduce = {
                    "part_ptr": "*fp32", "low_ptr": "*fp16", "inj_ptr": "*fp16",
                    **dict.fromkeys(("stride_low", "stride_inj", "rows"), i32),
                    **shared, "BLOCK_N": k.REDUCE_BLOCK_N,
                }  # fmt: skip
                kernels.append((k._hc_down_reduce_kernel, reduce, 4))
            for kernel, args, nw in kernels:
                ptx = aot.compile_ptx(kernel, args, num_warps=nw)
                assert ".target sm_70" in ptx
                assert aot.banned_in(ptx) == []
    for bm, (bh, bk, warps) in k.UP_CONFIGS.items():
        up = {
            "lr_ptr": "*fp16", "x_ptr": "*fp16", "w_ptr": "*fp16", "out_ptr": "*fp16",
            **dict.fromkeys(("stride_lr", "stride_x", "stride_w", "stride_out",
                             "rows"), i32),
            "HIDDEN": hidden, "RANK": rank, "HC": hc,
            "BLOCK_M": bm, "BLOCK_H": bh, "BLOCK_K": bk,
        }  # fmt: skip
        ptx = aot.compile_ptx(k._hc_up_gate_mix_kernel, up, num_warps=warps)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
