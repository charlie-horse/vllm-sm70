# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 NVFP4 expert GEMV (inkling2_sm70/ops/nvfp4_gemv.py) and its
route in moe_tm.py, on CPU.

``vllm_sm70.ops.tm`` is replaced by the pure-torch stand-in of
_inkling2_nvfp4_tm_fake.py. Covered: the kernel source, the TurboMind code
layout, the kill switch VLLM_SM70_INKLING_NVFP4_GEMV and the route choice.
The kernel and the GEMV route run in test_m12_inkling2_nvfp4_gemv_gpu.py.
AOT compile check: tests/ops/test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import pathlib
import re
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from _inkling2_nvfp4_tm_fake import experts, make_tm, tm_pack, tm_unpack

from vllm_sm70.models.inkling2_sm70 import gemv, moe_tm
from vllm_sm70.models.inkling2_sm70.ops import nvfp4_gemv

OPS = pathlib.Path(nvfp4_gemv.__file__).resolve().parent
SWITCH = "VLLM_SM70_INKLING_NVFP4_GEMV"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    moe_tm.Workspace.clear()
    yield
    moe_tm.Workspace.clear()


# --------------------------------------------------------------------------
# Source, layout, switch and route choice
# --------------------------------------------------------------------------
def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", (OPS / "nvfp4_gemv.py").read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


def test_switch_is_registered_in_models():
    from vllm_sm70 import envs

    assert SWITCH in envs._SECTIONS["models"]
    assert gemv.NVFP4_SWITCH == SWITCH


def test_layout_round_trips():
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (48, 64), generator=g, dtype=torch.uint8)
    words = tm_pack(codes)
    assert words.shape == (48, 8)
    assert torch.equal(tm_unpack(words, 48, 64), codes.long())
    # Word (tile 1, K row block 2, column 5) holds K row 16 + 0 in its low
    # nibble and K row 16 + 1 in nibble 4.
    word = int(words.reshape(2, 6, 32)[1, 2, 5])
    assert word & 15 == codes[16, 37] and (word >> 16) & 15 == codes[17, 37]


@pytest.mark.parametrize(
    "value, enabled", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_route_off(monkeypatch, value, enabled):
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    monkeypatch.setattr(gemv._compat, "AVAILABLE", True)
    assert gemv.on_nvfp4(types.SimpleNamespace(is_cuda=True)) is enabled
    assert gemv.on_nvfp4(types.SimpleNamespace(is_cuda=False)) is False


def test_only_real_banks_in_the_gemv_layout_take_the_route(monkeypatch):
    tm = make_tm()
    assert experts(tm, real=True, monkeypatch=monkeypatch).slot_gemv is True
    assert experts(tm, real=False, monkeypatch=monkeypatch).slot_gemv is False
    prepare = tm.nvfp4_sm70_prepare
    tm.nvfp4_sm70_prepare = lambda w, s, *a: [*prepare(w, s)[:2], torch.tensor([1, 2])]
    assert experts(tm, real=True, monkeypatch=monkeypatch).slot_gemv is False


def test_tensors_off_the_gpu_take_the_stages(monkeypatch):
    tm = make_tm()
    route = experts(tm, monkeypatch=monkeypatch)
    x = torch.randn(2, 64).half()
    route.expert_sum(x, torch.tensor([[1, 5], [0, 7]]), torch.rand(2, 2), x.clone())
    assert len(tm.stages) == 2
