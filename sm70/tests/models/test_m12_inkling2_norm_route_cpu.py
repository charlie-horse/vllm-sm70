# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 model body on the Triton norm route (inkling2_sm70/norms.py),
on CPU: the model of test_m12_inkling2_model_cpu.py runs a prefill and two
decode steps on the tiny checkpoint on the CPU and makes no kernel call.

The model on the kernels against the torch ops:
test_m12_inkling2_norm_route_gpu.py.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inkling2_harness as hx
import test_m12_inkling2_model_cpu as body

pytestmark = pytest.mark.skipif(not body._have_vllm(), reason="vLLM not importable")

LENGTH, PROMPT = 7, 5


def _kernel_calls(monkeypatch) -> dict[str, int]:
    from vllm_sm70.models.inkling2_sm70 import norms

    calls: dict[str, int] = {}

    def counted(name, real):
        def wrapper(*args, **kwargs):
            calls[name] = calls.get(name, 0) + 1
            return real(*args, **kwargs)

        return wrapper

    for module, name in (
        (norms.norm_ops, "rms_norm"),
        (norms.attn_res_ops, "attn_res"),
        (norms.loop_ops, "pair_rms_norm"),
        (norms.loop_ops, "blend_rms_norm"),
        (norms.fused_ops, "gate_down"),
        (norms.fused_ops, "gate_up"),
        (norms.fused_ops, "residual_add"),
    ):
        monkeypatch.setattr(module, name, counted(name, getattr(module, name)))
    return calls


def _run(engine) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    vocab = body._raw_config()["text_config"]["unpadded_vocab_size"]
    ids = torch.randint(0, vocab, (LENGTH,), generator=generator)
    return engine.run(hx.decode_plan("a", LENGTH, PROMPT), {"a": ids})["a"]


def test_cpu_model_stays_on_torch(monkeypatch):
    calls = _kernel_calls(monkeypatch)
    rows = _run(body.Engine())
    assert rows.shape[0] == LENGTH and torch.isfinite(rows).all()
    assert calls == {}
