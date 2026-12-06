# SPDX-License-Identifier: Apache-2.0
"""V2 runner hook for the top-k candidate sampler and the greedy top-1 path.

patches/0005 adds ``Platform.get_hidden_state_sampler()``. The V2
``GPUModelRunner`` reads it once in ``__init__`` and, before computing the
logits in ``sample()``, calls ``try_sample(model, sample_hidden_states,
input_batch, sampler)``. A returned ``SamplerOutput`` replaces the logits
and the Sampler; None keeps both. Per step: an all-greedy batch takes
vocab-parallel top-1 (sample_greedy.py) when the greedy fast path is on;
otherwise the top-k candidate sampler (sample.py) when
VLLM_SM70_FLINT_SAMPLER is on.

``prepare()`` runs from ``Sm70CudaPlatform.kernel_warmup``, before CUDA
graph capture; until then ``try_sample`` returns None. Models opt in with a
true ``supports_sm70_topk_sampler`` attribute. ``reject_reason`` lists the
cases that take the upstream path."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from vllm_sm70 import sample, sample_greedy

logger = logging.getLogger("vllm.sm70")

# The attribute a model sets to opt in (the Flint model sets it).
MODEL_OPT_IN = "supports_sm70_topk_sampler"

TOPK = "top-k candidate sampler"
GREEDY = "greedy top-1 fast path"


def sampler_reject_reason(sampler: Any, idx_mapping_np: np.ndarray) -> str | None:
    """Sampler features that need the full logits: another sampler class
    (watermark, model-specific), NaN counts, sampling masks, trace replay
    and logprobs."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    if type(sampler) is not Sampler:
        return "sampler"
    if sampler.compute_nans:
        return "nans"
    if sampler.return_sampling_mask:
        return "sampling_mask"
    if sampler.trace_replay_state is not None:
        return "trace_replay"
    if sampler.get_logprobs_dims(idx_mapping_np) is not None:
        return "logprobs"
    return None


def processors_reject_reason(sampler: Any, idx_mapping_np: np.ndarray) -> str | None:
    """Only the built-in logit-bias, penalty and bad-words stages may be
    present, idle for every row, and no row may have a thinking budget."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    for processor in sampler.logits_processors:
        if isinstance(processor, PenaltiesState):
            active = processor.use_penalty[idx_mapping_np]
        elif isinstance(processor, LogitBiasState):
            active = processor.use_logit_bias[idx_mapping_np]
        elif isinstance(processor, BadWordsState):
            active = processor.num_bad_words.np[idx_mapping_np] != 0
        else:
            return "logits_processor"
        if np.any(active):
            return "logits_processor"
    budget = sampler.thinking_budget_state
    if budget.enabled and np.any(budget.use_thinking_budget[idx_mapping_np]):
        return "thinking_budget"
    return None


class Sm70HiddenStateSampler:
    """Hidden-state sampler: TP-local exact top-k (k <= 20) sampling, and
    vocab-parallel top-1 for all-greedy batches."""

    def __init__(self, *, topk: bool = True, greedy: bool = True) -> None:
        self._device: torch.device | None = None
        self._topk = topk
        # Refined from Sm70Config.greedy_token_fastpath in prepare().
        self._greedy = greedy
        self._rejected: set[tuple[str, str]] = set()
        self._greedy_logged = False

    @property
    def prepared(self) -> bool:
        return self._device is not None

    def prepare(self, runner: Any, vllm_config: Any) -> None:
        """Create device state for the runner's device, before capture."""
        from vllm_sm70.config import sm70_config

        self._greedy = (
            self._greedy and sm70_config(vllm_config).greedy_token_fastpath
        )
        device = torch.device(runner.device)
        if (
            self._topk
            and device.type == "cuda"
            and sample._is_sm70(device.index)
            and sample.ops_available()
        ):
            sample.prepare(device)
        self._device = device

    @property
    def greedy_enabled(self) -> bool:
        return self._greedy

    def route(self, sampler: Any, idx_mapping_np: np.ndarray) -> str | None:
        """GREEDY for an all-greedy batch with the fast path on, else TOPK
        with the top-k sampler on, else None (nothing to do: upstream)."""
        if self._greedy and np.all(
            sampler.sampling_states.temperature.np[idx_mapping_np] == 0.0
        ):
            return GREEDY
        return TOPK if self._topk else None

    def _reject(self, route: str, reason: str) -> None:
        if (route, reason) not in self._rejected:
            self._rejected.add((route, reason))
            logger.info("SM70 %s rejected: %s", route, reason)

    def reject_reason(
        self,
        model: Any,
        sample_hidden_states: torch.Tensor,
        input_batch: Any,
        sampler: Any,
    ) -> str | None:
        """Why this step must take the upstream path, or None to sample here
        (on the route ``route()`` picks)."""
        if sampler is None:
            return "sampler"
        idx = input_batch.idx_mapping_np
        route = self.route(sampler, idx)
        if route is None:
            return "disabled"
        if not self.prepared:
            return "not_prepared"
        if not getattr(model, MODEL_OPT_IN, False):
            return "model"
        if getattr(model, "lm_head", None) is None or not hasattr(
            model, "logits_processor"
        ):
            return "model"
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return "capturing"
        if sample_hidden_states.shape[0] != input_batch.num_reqs:
            return "batch_size"
        reason = sampler_reject_reason(sampler, idx)
        if reason is not None:
            return reason
        if route == GREEDY:
            if np.any(sampler.needs_logits_processing[idx]):
                return "logits_processor"
            return sample_greedy.device_reject_reason(
                self._device
            ) or sample_greedy.lm_head_reject_reason(
                model.logits_processor, model.lm_head
            )
        return processors_reject_reason(
            sampler, idx
        ) or sample.admission_reject_reason(sampler, idx, self._device)

    def try_sample(
        self,
        model: Any,
        sample_hidden_states: torch.Tensor,
        input_batch: Any,
        sampler: Any,
    ) -> Any:
        reason = self.reject_reason(model, sample_hidden_states, input_batch, sampler)
        if reason is not None:
            route = None if sampler is None else self.route(
                sampler, input_batch.idx_mapping_np
            )
            if route is not None:
                self._reject(route, reason)
            return None
        route = self.route(sampler, input_batch.idx_mapping_np)
        logits_processor = model.logits_processor
        if route == GREEDY:
            tokens = sample_greedy.greedy_tokens(
                logits_processor, model.lm_head, sample_hidden_states
            )
            if not self._greedy_logged:
                self._greedy_logged = True
                logger.info("SM70 greedy top-1 fast path enabled.")
            return sampler_output(tokens, input_batch, sampler)
        tokens = sample.sample_lm_head_candidates(
            logits_processor,
            model.lm_head,
            sample_hidden_states,
            sampler,
            input_batch,
            vocab_size=logits_processor.org_vocab_size,
        )
        if tokens is None:
            self._reject(TOPK, "shape")
            return None
        return sampler_output(tokens, input_batch, sampler)


def sampler_output(tokens: torch.Tensor, input_batch: Any, sampler: Any) -> Any:
    """The V2 SamplerOutput for one int64 token per request, with the
    sampled / rejected counts upstream's Sampler computes."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    num_sampled, num_rejected = get_num_sampled_and_rejected(
        input_batch.seq_lens.new_ones(input_batch.num_reqs),
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sampler.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=tokens.view(-1, 1),
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )


def prepare_worker(worker: Any) -> None:
    """Called from Sm70CudaPlatform.kernel_warmup: prepare the runner's
    hidden-state sampler, if it is ours, before CUDA graph capture."""
    runner = getattr(worker, "model_runner", None)
    hook = getattr(runner, "hidden_state_sampler", None)
    if isinstance(hook, Sm70HiddenStateSampler):
        hook.prepare(runner, getattr(worker, "vllm_config", None))
