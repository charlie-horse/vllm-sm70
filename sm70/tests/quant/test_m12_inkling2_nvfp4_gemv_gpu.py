# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the Inkling 2 NVFP4 expert GEMV (ops/nvfp4_gemv.py) and its
route in moe_tm.py, on one SM70 GPU.

``vllm_sm70.ops.tm`` is replaced by the pure-torch stand-in of
_inkling2_nvfp4_tm_fake.py. Covered: ``nvfp4_slot_gemv`` (W2, and W13 with
the soft-capped SwiGLU) against an fp32 dequant, max-abs-rel under 2e-3;
``expert_sum`` / ``routed_expert_sum`` on the GEMV route against the
TurboMind stage route; the cases that keep the stages.

    python -m pytest -q -p no:cacheprovider \
        sm70/tests/quant/test_m12_inkling2_nvfp4_gemv_gpu.py -m gpu
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from _inkling2_nvfp4_tm_fake import (
    GATE_CAP,
    TOL,
    UP_CAP,
    bank,
    experts,
    gemv_reference,
    make_tm,
    max_abs_rel,
)

from vllm_sm70.models.inkling2_sm70 import moe_tm
from vllm_sm70.models.inkling2_sm70.ops import nvfp4_gemv

SWITCH = "VLLM_SM70_INKLING_NVFP4_GEMV"


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    torch.cuda.set_device(0)
    monkeypatch.delenv(SWITCH, raising=False)
    moe_tm.Workspace.clear()
    yield
    moe_tm.Workspace.clear()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# The kernel
# --------------------------------------------------------------------------
@pytest.mark.parametrize("swiglu", [False, True], ids=["w2", "w13_swiglu"])
@pytest.mark.parametrize("k,n", [(48, 64), (160, 128)])
def test_slot_gemv_matches_dequant(swiglu, k, n):
    words, scales = (t.cuda() for t in bank(4, k, n, seed=k))
    ids = torch.tensor([3, 0, 0, 2, 9, -1], dtype=torch.int32).cuda()
    wide = (torch.randn(len(ids), k + 8) * 0.5).half().cuda()
    rows = wide[:, 4 : 4 + k]
    width = n // 2 if swiglu else n
    out = torch.full((len(ids), width + 32), float("nan")).half().cuda()
    caps = (GATE_CAP, UP_CAP) if swiglu else None
    nvfp4_gemv.nvfp4_slot_gemv(rows, words, scales, ids, out[:, :width], caps)
    want = gemv_reference(rows, words, scales, ids, swiglu)
    assert max_abs_rel(out[:, :width], want) <= TOL
    assert bool(out[:, width:].isnan().all())


@pytest.mark.parametrize(
    "k,n,swiglu", [(2304, 1152, True), (576, 2304, False)], ids=["w13", "w2"]
)
def test_mini_tp2_banks(k, n, swiglu):
    words, scales = (t.cuda() for t in bank(3, k, n, seed=1))
    ids = torch.tensor([2, 0, 1], dtype=torch.int32).cuda()
    rows = (torch.randn(3, k) * 0.5).half().cuda()
    out = torch.empty(3, n // 2 if swiglu else n, dtype=torch.half, device="cuda")
    caps = (GATE_CAP, UP_CAP) if swiglu else None
    nvfp4_gemv.nvfp4_slot_gemv(rows, words, scales, ids, out, caps)
    want = gemv_reference(rows, words, scales, ids, swiglu)
    assert max_abs_rel(out, want) <= TOL


# --------------------------------------------------------------------------
# moe_tm.py on the GEMV route
# --------------------------------------------------------------------------
def _experts(tm, **kwargs):
    return experts(tm, device="cuda", **kwargs)


def _batch(m, seed=3, e=8, top_k=2):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, 64, generator=g) * 0.5).half()
    indices = torch.stack([torch.randperm(e, generator=g)[:top_k] for _ in range(m)])
    weights = torch.rand(m, top_k, generator=g)
    return x.cuda(), indices.cuda(), weights.cuda()


def _both(monkeypatch, run):
    """(GEMV route output, stage route output, stage calls on the GEMV route)."""
    outs, calls = [], []
    for real in (True, False):
        moe_tm.Workspace.clear()
        tm = make_tm()
        route = _experts(tm, real=real, monkeypatch=monkeypatch)
        assert route.slot_gemv is real
        outs.append(run(route))
        calls.append(len(tm.stages))
    return outs[0], outs[1], calls[0]


@pytest.mark.parametrize("m", [1, 2, 8, 40, 41])
def test_expert_sum_matches_the_stages(monkeypatch, m):
    x, indices, weights = _batch(m)
    indices[0, 0] = -1  # a padding slot

    def run(route):
        out = torch.full_like(x, float("nan"))
        route.expert_sum(x, indices, weights, out)
        return out

    got, want, calls = _both(monkeypatch, run)
    # Up to 640 slots run as compact chunks of at most 80 one-row slots.
    assert calls == 0 and max_abs_rel(got, want) <= TOL


def test_per_expert_groups_take_the_stages(monkeypatch):
    tm = make_tm()
    route = _experts(tm, monkeypatch=monkeypatch, compact=False)
    x, indices, weights = _batch(3)
    route.expert_sum(x, indices, weights, torch.empty_like(x))
    assert [(rows, groups) for rows, groups, *_ in tm.stages] == [(6, 8), (6, 8)]


def test_activation_hook_runs_between_the_projections(monkeypatch):
    x, indices, weights = _batch(4)
    seen = []

    def hook(act):
        seen.append(act.shape)
        return act * 0.5

    def run(route):
        out = torch.empty_like(x)
        route.expert_sum(x, indices, weights, out, act_quant=hook)
        return out

    got, want, calls = _both(monkeypatch, run)
    assert calls == 0 and seen == [(8, 32), (8, 32)]
    assert max_abs_rel(got, want) <= TOL


@pytest.mark.parametrize("m", [1, 3])
def test_routed_expert_sum_matches_the_stages(monkeypatch, m):
    g = torch.Generator().manual_seed(m)
    x = (torch.randn(m, 64, generator=g) * 0.5).half().cuda()
    logits = torch.randn(m, 8, generator=g).cuda()
    bias = (torch.randn(8, generator=g) * 0.1).cuda()
    padding = torch.zeros(m, dtype=torch.bool, device="cuda")
    padding[-1] = m > 1

    def run(route):
        out = torch.full_like(x, float("nan"))
        route.routed_expert_sum(x, logits, bias, 2, 2.5, padding, out)
        return out

    got, want, calls = _both(monkeypatch, run)
    assert calls == 0 and max_abs_rel(got, want) <= TOL
    if m > 1:
        assert bool((got[-1] == 0).all())


def test_switch_off_takes_the_stages(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    tm = make_tm()
    route = _experts(tm, monkeypatch=monkeypatch)
    x, indices, weights = _batch(2)
    route.expert_sum(x, indices, weights, torch.empty_like(x))
    assert len(tm.stages) == 2
