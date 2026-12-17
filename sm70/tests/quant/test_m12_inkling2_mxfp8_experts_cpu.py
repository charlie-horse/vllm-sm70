# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 MXFP8 experts held 8-bit (inkling2_sm70/moe.py,
expert_weights.py, ops/grouped_gemm.py), on CPU.

- the kill switch VLLM_SM70_INKLING_MXFP8_EXPERTS: an fp16 layer is held as
  codes and scales; "0", an fp32 model, a value not exact in fp16 or a
  scale byte above 246 dequantize it;
- the codes decode exactly, also for a TP2 rank's column slice that starts
  inside a block and for the tiny checkpoint's MXFP8 layer;
- the held layer equals the dequantized one bit for bit on the torch forms.
The Triton kernels run in test_m12_inkling2_mxfp8_experts_gpu.py. AOT
compile check: tests/ops/test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from _inkling2_mxfp8_layer import (
    EXPERTS,
    SWITCH,
    TOP_K,
    batch,
    grouped,
    layer,
    module,
    pair,
)
from _inkling2_mxfp8_layer import config as _config
from _inkling2_mxfp8_layer import ew as _ew
from _inkling2_mxfp8_layer import gg as _gg
from _inkling2_mxfp8_layer import moe as _moe
from inkling2_sync_guard import no_host_sync

TINY = HERE.parent / "models" / "fixtures" / "inkling2_tiny"


# --- switch and load -------------------------------------------------------------


@pytest.mark.parametrize("value, held", [(None, True), ("1", True), ("0", False)])
def test_kill_switch_only_zero_dequantizes(monkeypatch, value, held):
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    moe = _moe()
    assert moe.MXFP8_SWITCH == SWITCH and moe.mxfp8_enabled() is held
    monkeypatch.setenv("VLLM_SM70_INKLING_NVFP4_TM", "0")
    m = moe.Inkling2Sm70Experts(_config(), dtype=torch.float16)
    m.load_expert_layer(layer())
    assert (m.mx13 is not None) is held


def test_held_layer_has_half_the_bytes_and_no_fp16_weights():
    held, plain = pair()
    w13, w2 = held.expert_weights()
    assert held.w13.numel() == held.w2.numel() == 0
    assert w13.codes.dtype == w2.codes.dtype == torch.uint8
    assert w13.shape == plain.w13.shape and w2.shape == plain.w2.shape
    held_bytes = sum(t.numel() for w in (w13, w2) for t in (w.codes, w.scale))
    plain_bytes = 2 * (plain.w13.numel() + plain.w2.numel())
    assert held_bytes == plain_bytes // 2 + plain_bytes // 2 // 32
    for got, want in zip(held.expert_weights(), plain.expert_weights()):
        assert torch.equal(_gg().dequantize(got, kernels=False), want)


def test_fp32_model_dequantizes():
    lay = layer()
    m = module(lay, dtype=torch.float32, held=False)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_SM70_INKLING_NVFP4_TM", "0")
        patch.setenv(SWITCH, "1")
        m = _moe().Inkling2Sm70Experts(_config(), dtype=torch.float32)
        m.load_expert_layer(lay)
    assert m.mx13 is None and m.w13.dtype == torch.float32


@pytest.mark.parametrize("scales", [(90, 100), (247, 248)], ids=["inexact", "huge"])
def test_values_off_fp16_or_huge_scales_dequantize(scales):
    lay = layer(scales=scales)
    assert lay.w13.mxfp8_codes(torch.float16, range_check=None) is None
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_SM70_INKLING_NVFP4_TM", "0")
        patch.setenv(SWITCH, "1")
        m = _moe().Inkling2Sm70Experts(_config(), dtype=torch.float16)
        if scales[0] > 200:  # the values overflow fp16: refused as before
            with pytest.raises(ValueError, match="does not fit"):
                m.load_expert_layer(lay)
            return
        m.load_expert_layer(lay, range_check=None)
    assert m.mx13 is None and m.w13.shape[0] == EXPERTS


def test_range_check_sees_every_chunk_once():
    seen = []
    m = _moe().Inkling2Sm70Experts(_config(), dtype=torch.float16)
    m.load_expert_layer(layer(), range_check=lambda name, v, c: seen.append(name))
    assert m.mx13 is not None
    assert seen == ["w13 (experts 0-7)", "w2 (experts 0-7)"]


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_codes_decode_to_the_dequantized_values(tp_rank):
    """At TP2 rank 1's w2 columns start at 16, inside the first block."""
    lay = layer(3, tp_size=2, tp_rank=tp_rank)
    for packed in (lay.w13, lay.w2):
        codes = packed.mxfp8_codes(torch.float16)
        assert codes.offset == (16 * tp_rank if packed is lay.w2 else 0)
        weight = _gg().Mxfp8Weight(codes.codes, codes.scale, codes.offset)
        got = _gg().dequantize(weight, kernels=False)
        assert torch.equal(got, packed.dequantize(torch.float16))


def test_tiny_checkpoint_layer_is_held_and_exact():
    from safetensors.torch import load_file

    from vllm_sm70.models.inkling2_sm70 import quant_config, sm70_configs

    native = load_file(TINY / "model.safetensors")
    config = sm70_configs.Inkling2LoopSm70MMConfig(
        **json.loads((TINY / "config.json").read_text())
    )
    formats = quant_config.expert_formats(
        json.loads((TINY / "hf_quant_config.json").read_text())
    )
    for tp_rank in (0, 1):
        layers = _ew().load_expert_layers(
            native, config, tp_size=2, tp_rank=tp_rank, formats=formats
        )
        for index in (20, 23):
            lay = layers[index]
            m = _moe().Inkling2Sm70Experts(config, tp_size=2, dtype=torch.float16)
            m.load_expert_layer(lay)
            assert m.mx13 is not None
            want = lay.dequantize(torch.float16)
            for got, w in zip(m.expert_weights(), want):
                assert torch.equal(_gg().dequantize(got, kernels=False), w)


# --- held == dequantized, torch forms ----------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("m", [1, 8, 40, 512, 600])
def test_torch_form_route_is_bit_equal(tp_size, m):
    held, plain = pair(m, tp_size=tp_size)
    args = batch(plain, m, seed=m, pad=[m // 2] if m > 1 else ())
    assert torch.equal(grouped(held, *args, False), grouped(plain, *args, False))


def test_chunks_and_capacity_way_are_bit_equal(monkeypatch):
    held, plain = pair(5)
    args = batch(plain, 100, seed=4)
    monkeypatch.setattr(_gg(), "CHUNK_TOKENS", 48)
    monkeypatch.setattr(_gg(), "DEQUANT_EXPERTS", 3)
    assert _gg().capacity(48 * TOP_K, EXPERTS) > 0
    assert torch.equal(grouped(held, *args, False), grouped(plain, *args, False))


@pytest.mark.parametrize("rowwise, m", [(True, 1), (True, 5), (False, 40)])
def test_torch_expert_sum_is_bit_equal(rowwise, m):
    held, plain = pair(7)
    x, indices, weights = batch(plain, m, seed=1)
    outs = []
    for mod in (held, plain):
        out = torch.full_like(x, float("nan"))
        mod.torch_expert_sum(x, indices, weights, out, rowwise)
        outs.append(out)
    assert torch.equal(*outs)


def test_no_host_sync_on_the_held_route():
    held, _ = pair()
    trace: list = []
    with no_host_sync(trace):
        grouped(held, *batch(held, 40, seed=2), False)
    assert trace
