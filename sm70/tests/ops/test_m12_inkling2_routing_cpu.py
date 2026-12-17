# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 routing kernels (inkling2_sm70/ops/routing.py) and the fused
routing of moe.py, on the CPU.

- the kernel source holds nothing sm_70 rejects;
- the kill switch VLLM_SM70_INKLING_FUSED_ROUTING and the route choice;
- the slot bound, and a layer on the torch expert sum keeps the torch
  router.

The kernels themselves: test_m12_inkling2_routing_gpu.py. The AOT compile
check is test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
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
sys.path.insert(0, str(HERE))
import _inkling2_routing as cases

OPS = HERE.parents[1] / "vllm_sm70" / "models" / "inkling2_sm70" / "ops"
SWITCH = "VLLM_SM70_INKLING_FUSED_ROUTING"
# Inkling 2 Mini: hidden 2304, 128 experts, top-8, route scale 8.
MINI = (2304, 128, 8, 8.0)


def _moe():
    from vllm_sm70.models.inkling2_sm70 import moe

    return moe


def _routing():
    from vllm_sm70.models.inkling2_sm70.ops import routing

    return routing


# --- source, switch and route choice --------------------------------------------------


def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", (OPS / "routing.py").read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


@pytest.mark.parametrize(
    "value, enabled", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_route_off(monkeypatch, value, enabled):
    moe = _moe()
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert moe.FUSED_SWITCH == SWITCH
    from vllm_sm70 import envs

    assert SWITCH in envs._SECTIONS["models"]
    gpu = SimpleNamespace(is_cuda=True, shape=(8, 2304))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(moe._compat, "AVAILABLE", True)
        assert moe.on_fused_routing(gpu, 8) is enabled
        # Above the slot bound, and an empty batch: the torch router.
        assert not moe.on_fused_routing(SimpleNamespace(is_cuda=True, shape=(9, 1)), 8)
        assert not moe.on_fused_routing(SimpleNamespace(is_cuda=True, shape=(0, 1)), 8)
    assert moe.on_fused_routing(torch.zeros(1, 4), 8) is False


def test_slot_bound_is_the_grouped_slot_way_and_the_decode_graph_cap():
    from vllm_sm70.models.inkling2_sm70 import config
    from vllm_sm70.models.inkling2_sm70.ops import grouped_gemm

    routing = _routing()
    assert routing.MAX_SLOTS == grouped_gemm.SLOT_MAX
    assert routing.MAX_SLOTS == config.DECODE_GRAPH_MAX_BATCH * MINI[2]


def test_a_layer_on_the_torch_expert_sum_keeps_the_torch_router(monkeypatch):
    moe = _moe()
    module = cases.small_module(torch.float16, "cpu")
    monkeypatch.setattr(moe, "on_fused_routing", lambda x, k: True)
    monkeypatch.setattr(moe, "on_grouped", lambda x: False)
    assert module.tm_route is None and not module._fused_routing(torch.zeros(1, 64))
    monkeypatch.setattr(moe, "on_grouped", lambda x: True)
    assert module._fused_routing(torch.zeros(1, 64))
