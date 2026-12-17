# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 greedy top-1 (inkling2_sm70/greedy.py, ops/top1.py), on CPU.

- the kill switch VLLM_SM70_INKLING_GREEDY_TOP1 and the model's opt-in to
  the V1 sampler hook; the top-k candidate route refuses the soft cap;
- tensors off the GPU take upstream's ``get_top_tokens``.

The kernels run in test_m12_inkling2_greedy_top1_gpu.py. The AOT compile
check is tests/ops/test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

from _inkling2_greedy_top1 import (
    CAP,
    HIDDEN,
    SWITCH,
    VOCAB_OF,
    heads,
    hidden,
    install_env,
    model,
    processor,
    reference,
    tokens,
)


@pytest.fixture
def env(monkeypatch):
    return install_env(monkeypatch)


# --- switch, opt-in and route -------------------------------------------------------


def test_switch_and_opt_in(env, monkeypatch):
    from vllm_sm70.models.inkling2_sm70 import greedy
    from vllm_sm70.sample_hook import MODEL_OPT_IN

    cls = model().Inkling2LoopSm70ForConditionalGeneration
    instance = object.__new__(cls)
    assert greedy.SWITCH == SWITCH
    assert greedy.enabled() and getattr(instance, MODEL_OPT_IN) is True
    for value in ("1", "", "off"):
        monkeypatch.setenv(SWITCH, value)
        assert getattr(instance, MODEL_OPT_IN) is True
    monkeypatch.setenv(SWITCH, "0")
    assert getattr(instance, MODEL_OPT_IN) is False


def test_topk_route_refuses_the_soft_cap(env):
    from vllm_sm70 import sample, sample_greedy

    VOCAB_OF[CAP] = 64
    lp = processor()
    (head,) = heads(torch.zeros(HIDDEN, 64), 1)
    assert sample.lm_head_reject_reason(lp, head, 2) == "logits_processor_transform"
    assert sample_greedy.lm_head_reject_reason(lp, head) is None


@pytest.mark.parametrize("tp", [1, 2])
def test_cpu_tensors_take_upstream(env, tp):
    from vllm_sm70.models.inkling2_sm70 import greedy

    torch.manual_seed(0)
    values = (torch.randn(3, 512) * 8).half()
    VOCAB_OF[CAP] = 512
    (head, *_) = heads(values, tp)
    assert not greedy.on_kernels(processor(), head, hidden(3))
    for got in tokens(env, values, tp):
        assert torch.equal(got, reference(values, CAP))
    # Upstream gathers one pair per row and rank.
    if tp > 1:
        assert [p.shape for p in env.pairs] == [(3, 2)] * 2
