# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 model body on the Triton norm route (inkling2_sm70/norms.py) on
an SM70 GPU.

The model of test_m12_inkling2_model_cpu.py (fp32) runs a prefill and two
decode steps on the tiny checkpoint twice on the GPU: on the kernels
(ops/norm.py, attn_res.py, loop.py, fused.py), and on the torch ops with
VLLM_SM70_INKLING_TRITON_NORMS=0. Every visit's state, the final state and
the logits agree, and the torch route makes no kernel call. With the switch
at 1 every step takes the kernels; unset, under FULL_DECODE_ONLY, only the
decode-only steps do. The merged visit kernels are off
(VLLM_SM70_INKLING_VISIT_FUSION=0): each norm kernel is one launch.

    pytest -m gpu sm70/tests/models/test_m12_inkling2_norm_route_gpu.py
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

pytestmark = pytest.mark.gpu

SWITCH = "VLLM_SM70_INKLING_TRITON_NORMS"
TOL = 1e-4


@pytest.fixture
def route(monkeypatch):
    """The CPU test module, with its helpers."""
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
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv("VLLM_SM70_INKLING_VISIT_FUSION", "0")
    import test_m12_inkling2_norm_route_cpu as route

    from vllm_sm70.models.inkling2_sm70 import norms

    assert norms.on_triton(torch.zeros(1, device="cuda"), True)
    return route


def _compare(got: torch.Tensor, want: torch.Tensor, engine) -> None:
    assert got.shape == want.shape
    split = engine.num_visits * engine.hidden
    diff = (got - want).abs()
    per_visit = diff[:, :split].unflatten(1, (engine.num_visits, -1)).amax((0, 2))
    assert per_visit.max() <= TOL, (int(per_visit.argmax()), float(per_visit.max()))
    assert diff[:, split:].max() <= TOL


def _per_forward(engine) -> dict[str, int]:
    """The kernel calls of one forward on the kernel route."""
    visits = engine.model.model.visits
    loop_visits = sum(1 for _, pass_idx in visits if pass_idx)
    starts = sum(
        1 for layer, _ in visits if engine.model.model.layers[layer].starts_block
    )
    return {
        # The first layer's attention input and one bank entry per block
        # start (the embedding norm is counted apart).
        "rms_norm": starts + 1,
        # Per visit the attention mix and the MLP mix, a message mix per
        # loop visit, and the final mix; the first layer has no attention
        # mix.
        "attn_res": 2 * len(visits) - 1 + loop_visits + 1,
        # The attention and the MLP gates of a loop visit, on the gate
        # kernels: every batch here has at most fused.MAX_TOKENS tokens.
        "gate_down": 2 * loop_visits,
        "gate_up": 2 * loop_visits,
        "blend_rms_norm": 2 * loop_visits,
        "residual_add": len(visits),
    }


def test_model_on_the_kernels_matches_the_torch_route(monkeypatch, route):
    engine = route.body.Engine(device="cuda")
    calls = route._kernel_calls(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    got = route._run(engine)
    steps = 1 + route.LENGTH - route.PROMPT
    want_calls = {k: steps * v for k, v in _per_forward(engine).items()}
    # The embedding norm of every step.
    want_calls["rms_norm"] += steps
    assert calls == want_calls
    used = dict(calls)
    monkeypatch.setenv(SWITCH, "0")
    want = route._run(engine)
    assert calls == used
    _compare(got, want, engine)


def test_default_route_takes_the_kernels_on_decode_steps_only(monkeypatch, route):
    """Switch unset, FULL_DECODE_ONLY: the prefill step takes the torch ops,
    each decode step (decode-only metadata) the kernels; the embedding norm
    stays on torch."""
    engine = route.body.Engine(device="cuda", cudagraph_mode="FULL_DECODE_ONLY")
    calls = route._kernel_calls(monkeypatch)
    got = route._run(engine)
    decode_steps = route.LENGTH - route.PROMPT
    assert calls == {k: decode_steps * v for k, v in _per_forward(engine).items()}
    used = dict(calls)
    monkeypatch.setenv(SWITCH, "0")
    want = route._run(engine)
    assert calls == used
    _compare(got, want, engine)
