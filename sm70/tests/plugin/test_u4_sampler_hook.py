# SPDX-License-Identifier: Apache-2.0
"""patches/0005: V2 hidden-state sampler hook before compute_logits."""

import inspect

import pytest
from conftest import requires_vllm

pytestmark = requires_vllm


@pytest.fixture
def interface():
    from vllm.platforms import interface

    if not hasattr(interface.Platform, "get_hidden_state_sampler"):
        pytest.skip("vLLM without patches/0005 (U4)")
    return interface


@pytest.fixture
def runner_cls(interface):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    return GPUModelRunner


def test_default_is_none(interface):
    assert interface.Platform.get_hidden_state_sampler() is None


def test_init_asks_platform_once(runner_cls):
    src = inspect.getsource(runner_cls.__init__)
    assert src.count("current_platform.get_hidden_state_sampler()") == 1
    assert "self.hidden_state_sampler = " in src


def test_try_sample_runs_before_compute_logits(runner_cls):
    src = inspect.getsource(runner_cls.sample)
    try_sample = src.index("self.hidden_state_sampler.try_sample(")
    early = src.index("return (", try_sample)
    logits = src.index("logits = self.model_state.compute_sample_logits(")
    sampler = src.index("self.sampler(logits, input_batch)")
    assert try_sample < early < logits < sampler
    # Only the plain path is hooked; the batch-sharded path is not.
    assert src.count("try_sample(") == 1
    assert src.index("compute_logits_local(") < try_sample


def test_passes_model_hidden_states_batch_and_sampler(runner_cls):
    src = inspect.getsource(runner_cls.sample)
    call = src[src.index("try_sample(") :]
    call = call[: call.index(")")]
    assert "self.model, sample_hidden_states, input_batch, self.sampler" in call


def test_refuses_spec_decode_grammar_and_masked_tokens(runner_cls):
    src = inspect.getsource(runner_cls.sample)
    try_sample = src.index("self.hidden_state_sampler.try_sample(")
    guard = src[src.rindex("if (", 0, try_sample) : try_sample]
    assert "self.hidden_state_sampler is not None" in guard
    assert "grammar_output is None" in guard
    assert "self.masked_token_ids is None" in guard
    assert "input_batch.num_draft_tokens == 0" in guard


def test_returns_counts_from_the_output(runner_cls):
    src = inspect.getsource(runner_cls.sample)
    early = src[src.index("if platform_output is not None:") :]
    early = early[: early.index("logits = ")]
    assert "platform_output.num_sampled" in early
    assert "platform_output.num_rejected" in early
