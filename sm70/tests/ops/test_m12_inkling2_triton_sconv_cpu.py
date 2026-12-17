# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 paged short-conv kernels (inkling2_sm70/ops/paged_conv.py) and
their route (sconv.py ``short_conv``, prologue.py ``attention_prologue``),
on the CPU.

- the kill switch VLLM_SM70_INKLING_TRITON_SCONV and the route choice;
- the kernel source holds nothing sm_70 rejects;
- on CPU tensors the route runs the torch ops and launches no kernel;
- the decode-only taps of the torch route match its eager taps.

The kernels themselves: test_m12_inkling2_triton_sconv_gpu.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import re
import sys
import types

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OPS = HERE.parents[1] / "vllm_sm70" / "models" / "inkling2_sm70" / "ops"
SWITCH = "VLLM_SM70_INKLING_TRITON_SCONV"
DTYPES = [
    pytest.param(torch.float32, 1e-5, id="fp32"),
    pytest.param(torch.float16, 2e-3, id="fp16"),
]
CONVS = pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])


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


# --- source, switch and route ---------------------------------------------------


def _code(path: pathlib.Path) -> str:
    text = re.sub(r'"""(?:.|\n)*?"""', "", path.read_text(encoding="utf-8"))
    return "\n".join(line.split("#")[0].rstrip() for line in text.splitlines())


def test_kernel_source_holds_nothing_sm70_rejects():
    code = _code(OPS / "paged_conv.py")
    for banned in (
        "tanh",
        "tl.dot",
        "bfloat16",
        "launch_pdl",
        "gdc_",
        "inline_asm",
        "tldevice",
        "vllm.triton_utils",
    ):
        assert banned not in code, banned
    assert not re.search(r"sm100|sm120|sm90|vllm\.models\b", code, re.IGNORECASE)
    # Nothing on the host reads device data: no .item(), .tolist(), nonzero.
    for banned in (".item(", ".tolist(", "nonzero", ".cpu(", "int(metadata"):
        assert banned not in code, banned


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("1", True), ("", True), ("0", False), ("off", True)],
)
def test_kill_switch_only_zero_turns_the_kernels_off(monkeypatch, value, enabled):
    from vllm_sm70 import envs
    from vllm_sm70.models.inkling2_sm70 import sconv
    from vllm_sm70.models.inkling2_sm70.ops import _compat

    assert sconv.SWITCH == SWITCH and SWITCH in envs._SECTIONS["models"]
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert getattr(envs, SWITCH) is enabled
    assert sconv.on_triton(torch.zeros(2, 8)) is False
    gpu = type("Gpu", (), {"is_cuda": True})()
    monkeypatch.setattr(_compat, "AVAILABLE", True)
    assert sconv.on_triton(gpu) is enabled
    monkeypatch.setattr(_compat, "AVAILABLE", False)
    assert sconv.on_triton(gpu) is False


def test_torch_route_off_the_gpu_launches_no_kernel(monkeypatch):
    """The route on CPU tensors: the torch ops, with their host syncs."""
    import _inkling2_sconv as cases
    import _inkling2_sconv_checks as checks

    launches = checks.counted_kernels(monkeypatch, stub=True)
    calls = checks.one_step(cases, "cpu", True, [(0, 3), (1, 2)])
    assert launches == {}
    for ops in calls:
        assert "nonzero" in ops


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@CONVS
@pytest.mark.parametrize("pad", [0, 8], ids=["unpadded", "padded"])
def test_decode_only_torch_verify_matches_the_eager_torch_route(
    monkeypatch, dtype, tol, dynamic, pad
):
    """Verify steps (8 tokens per request) marked decode-only on the torch
    route: the decode-only taps (selected, no host sync) against the eager
    ones."""
    import _inkling2_sconv as cases
    import _inkling2_sconv_checks as checks

    steps = cases.SCENARIOS["verify"]
    monkeypatch.setenv(SWITCH, "0")
    weights = cases.Weights("cpu", dtype, dynamic)
    got = cases.run(weights, steps, pad=pad, decode_only=True)
    want = cases.run(cases.Weights("cpu", dtype, dynamic), steps, pad=pad)
    checks.check(cases, got, want, tol)
