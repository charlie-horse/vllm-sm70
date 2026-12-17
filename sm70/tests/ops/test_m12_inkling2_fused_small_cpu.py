# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 small decode kernels (inkling2_sm70/ops/small_ops.py) and the
route of fused_small.py, on CPU: the kernel source, the kill switches
VLLM_SM70_INKLING_FUSED_SMALL_OPS and VLLM_SM70_INKLING_MIXED_SMALL_OPS and
the route choice (decode-only batches, other batches for query_rel and the
gate, tensors off the GPU, only "0" turns a switch off).

The kernels against the torch ops: test_m12_inkling2_fused_small_gpu.py.
The AOT compile check: test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

HERE = pathlib.Path(__file__).resolve().parent
OPS = HERE.parents[1] / "vllm_sm70" / "models" / "inkling2_sm70" / "ops"
SWITCH = "VLLM_SM70_INKLING_FUSED_SMALL_OPS"
MIXED_SWITCH = "VLLM_SM70_INKLING_MIXED_SMALL_OPS"


def _route():
    from vllm_sm70.models.inkling2_sm70 import fused_small

    return fused_small


# --- source, switch and route choice --------------------------------------------------


def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", (OPS / "small_ops.py").read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


def test_switch_is_registered_in_models():
    from vllm_sm70 import envs

    assert SWITCH in envs._SECTIONS["models"]
    assert _route().SWITCH == SWITCH


@pytest.mark.parametrize(
    "value, enabled", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_route_off(monkeypatch, value, enabled):
    route = _route()
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    gpu = SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(route._compat, "AVAILABLE", True)
    assert route.on_fused(gpu, True) is enabled
    assert route.on_fused(gpu, False) is False


def test_tensors_off_the_gpu_take_torch(monkeypatch):
    route = _route()
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(MIXED_SWITCH, raising=False)
    assert route.on_fused(torch.zeros(1), True) is False
    assert route.on_mixed(torch.zeros(1)) is False


@pytest.mark.parametrize("fused", [None, "0"])
@pytest.mark.parametrize("mixed", [None, "1", "0", "off"])
def test_mixed_switch_needs_the_fused_switch(monkeypatch, fused, mixed):
    from vllm_sm70 import envs

    route = _route()
    assert MIXED_SWITCH in envs._SECTIONS["models"]
    assert route.MIXED_SWITCH == MIXED_SWITCH
    for name, value in ((SWITCH, fused), (MIXED_SWITCH, mixed)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    gpu = SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(route._compat, "AVAILABLE", True)
    on = fused is None and mixed != "0"
    assert route.on_mixed(gpu) is on
    assert route.on_small(gpu, False) is on
    assert route.on_small(gpu, True) is (fused is None)
    assert route.on_fused(gpu, False) is False
