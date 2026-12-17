# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 model body on the merged visit kernels (visit_fusion.py) on an
SM70 GPU.

The model of test_m12_inkling2_model_cpu.py (fp32, FULL_DECODE_ONLY) runs a
prefill and decode steps of two requests on the GPU, with the merged kernels
and with VLLM_SM70_INKLING_VISIT_FUSION=0:
- with the visit hook (each layer output runs its own conv and add,
  ``conv_residual``) every visit's state, the final state and the logits agree;
- without it a layer output stays pending into the next attention input mix
  or the final norm, and the final state and the logits agree;
- the Triton launches of a decode step drop by the count the merges remove
  per visit; the prefill step launches the same kernels on both routes.

    pytest -m gpu sm70/tests/models/test_m12_inkling2_visit_fusion_model_gpu.py
"""

from __future__ import annotations

import collections
import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inkling2_harness as hx

pytestmark = pytest.mark.gpu

SWITCH = "VLLM_SM70_INKLING_VISIT_FUSION"
LENGTH, PROMPT = 6, 4
TOL = 1e-4


@pytest.fixture
def engine(monkeypatch):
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
    for name in (
        SWITCH,
        "VLLM_SM70_INKLING_TRITON_NORMS",
        "VLLM_SM70_INKLING_TRITON_SCONV",
        "VLLM_SM70_INKLING_FUSED_SMALL_OPS",
        "VLLM_SM70_INKLING_FUSED_ROUTING",
    ):
        monkeypatch.delenv(name, raising=False)
    from test_m12_inkling2_model_cpu import Engine

    from vllm_sm70.models.inkling2_sm70 import visit_fusion

    assert visit_fusion.on_decode(torch.zeros(1, device="cuda"), True)
    return Engine(device="cuda", cudagraph_mode="FULL_DECODE_ONLY")


class _Launches:
    """Triton launches by kernel name, per forward."""

    def __init__(self, monkeypatch) -> None:
        from triton.runtime.jit import JITFunction

        self.steps: list[collections.Counter] = []
        real = JITFunction.run

        def run(fn, *args, **kwargs):
            if self.steps and not kwargs.get("warmup"):
                self.steps[-1][fn.fn.__name__] += 1
            return real(fn, *args, **kwargs)

        monkeypatch.setattr(JITFunction, "run", run)


def _run(engine, launches: _Launches, hook: bool) -> torch.Tensor:
    """[tokens, ...] rows of both requests: every visit's state (with the
    hook), the final state and the logits."""
    from test_m12_inkling2_model_cpu import _raw_config

    model = engine.model
    forward = engine.forward

    def counted(rank, batch):
        launches.steps.append(collections.Counter())
        if hook:
            return forward(rank, batch)
        input_ids = batch.take(engine.sequences)
        with torch.no_grad():
            final = model(input_ids, batch.positions.cuda())
            logits = model.compute_logits(final)
        return torch.cat([final.float(), logits], dim=1)

    generator = torch.Generator().manual_seed(5)
    vocab = _raw_config()["text_config"]["unpadded_vocab_size"]
    sequences = {
        name: torch.randint(0, vocab, (LENGTH,), generator=generator).cuda()
        for name in ("a", "b")
    }
    plan = (
        hx.add("a") + hx.add("b") + hx.step({"a": PROMPT, "b": PROMPT})
        + hx.step({"a": 1, "b": 1}) * (LENGTH - PROMPT)
    )  # fmt: skip
    engine.reset()
    engine.sequences = sequences
    rows = engine.harness.run(plan, counted)
    return torch.cat([rows["a"], rows["b"]])


def _removed_per_decode_step(engine, hook: bool) -> int:
    """Launches the merges remove from a decode step of the tiny model."""
    model = engine.model.model
    visits = model.visits
    loop_visits = sum(1 for _, pass_idx in visits if pass_idx)
    # Per visit: the router GEMV, query_rel (prologue), the attention conv
    # (into the MLP mix) and residual_add (conv and add in one launch); per
    # loop visit two gate launches for each of its two gated mixes.
    removed = 4 * len(visits) + 4 * loop_visits
    if not hook:
        # A pending output's conv and add run inside the next attention
        # input mix (or the final norm), except where the loop reads it: at
        # the loop entry and at each pass restart.
        core = model.config.loop_core_layers
        reads = sum(1 for layer, _ in visits[1:] if layer == core.start)
        removed += len(visits) - reads
    return removed


@pytest.mark.parametrize("hook", [True, False], ids=["visit_hook", "pending"])
def test_merged_visits_match_the_unmerged_kernels(monkeypatch, engine, hook):
    launches = _Launches(monkeypatch)
    got = _run(engine, launches, hook)
    merged = launches.steps
    launches.steps = []
    monkeypatch.setenv(SWITCH, "0")
    want = _run(engine, launches, hook)
    unmerged = launches.steps

    assert got.shape == want.shape
    assert float((got - want).abs().max()) <= TOL
    # The prefill step is not decode-only: same launches on both routes.
    assert merged[0] == unmerged[0]
    removed = _removed_per_decode_step(engine, hook)
    for fused, plain in zip(merged[1:], unmerged[1:]):
        assert sum(plain.values()) - sum(fused.values()) == removed, (fused, plain)
        assert fused["_conv_mix_kernel"] and fused["_prologue_kernel"]
        assert fused["_router_route_kernel"] and fused["_gate_blend_kernel"]
        for name in ("_conv_mix_kernel", "_prologue_kernel", "_gate_blend_kernel"):
            assert plain[name] == 0
