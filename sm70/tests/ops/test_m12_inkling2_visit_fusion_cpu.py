# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 merged visit kernels (inkling2_sm70/ops/visit.py, the
RouterInput route of ops/routing.py) and the route of visit_fusion.py, on
CPU: the kernel source, the kill switch VLLM_SM70_INKLING_VISIT_FUSION and
the route choice.

The kernels against the launches each one merges:
test_m12_inkling2_visit_fusion_gpu.py. AOT compile check:
test_m12_inkling2_triton_sm70_compile_cpu.py; model-level check:
tests/models/test_m12_inkling2_visit_fusion_model_gpu.py.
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
SWITCH = "VLLM_SM70_INKLING_VISIT_FUSION"


def _fusion():
    from vllm_sm70.models.inkling2_sm70 import visit_fusion

    return visit_fusion


# --- source, switch and route choice --------------------------------------------------


def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", (OPS / "visit.py").read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


@pytest.mark.parametrize(
    "value, enabled", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_route_off(monkeypatch, value, enabled):
    fusion = _fusion()
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert fusion.SWITCH == SWITCH
    from vllm_sm70 import envs

    assert SWITCH in envs._SECTIONS["models"]
    gpu = SimpleNamespace(is_cuda=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fusion._compat, "AVAILABLE", True)
        patch.setattr(fusion.sconv, "on_triton", lambda x: True)
        patch.setattr(fusion, "on_fused", lambda x, decode_only: decode_only)
        assert fusion.on_decode(gpu, True) is enabled
        assert fusion.on_visit(gpu, True, True) is enabled
        assert fusion.on_decode(gpu, False) is False
        assert fusion.on_visit(gpu, False, True) is False
        # The convs fuse only where norms.py runs its kernels.
        assert fusion.on_visit(gpu, True, False) is False
        patch.setattr(fusion.sconv, "on_triton", lambda x: False)
        assert fusion.on_visit(gpu, True, True) is False
    assert fusion.on_decode(torch.zeros(1, 4), True) is False
