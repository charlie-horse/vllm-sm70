# SPDX-License-Identifier: Apache-2.0
"""Stand-ins for the V2 runner's Sampler, InputBatch and model, as
vllm_sm70/sample_hook.py reads them (CPU, no GPU kernels).

The Sampler and its built-in logits processors are real upstream classes
built without __init__, so the hook's class checks see what they see in a
runner; only the fields the hook reads are set.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

SLOTS = 8
VOCAB = 150144  # Flint
# Batch position -> request slot: not the identity, so slot indexing shows.
ROW_SLOTS = (3, 1, 6)


def _per_slot(value, dtype, torch_dtype):
    values = np.full(SLOTS, value, dtype=dtype)
    return SimpleNamespace(np=values, gpu=torch.tensor(values, dtype=torch_dtype))


def processors(*, penalties=False, logit_bias=False, bad_words=False):
    """The Sampler's three built-in stages, active for every slot or none."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    pen = object.__new__(PenaltiesState)
    pen.use_penalty = np.full(SLOTS, penalties)
    bias = object.__new__(LogitBiasState)
    bias.use_logit_bias = np.full(SLOTS, logit_bias)
    words = object.__new__(BadWordsState)
    words.num_bad_words = SimpleNamespace(np=np.full(SLOTS, 2 if bad_words else 0))
    return [bias, pen, words]


def sampler(
    *,
    temperature=1.0,
    top_k=20,
    top_p=0.95,
    min_p=0.0,
    cls=None,
    logprobs=False,
    procs=None,
    thinking=False,
    needs_processing=None,
    **flags,
):
    """A V2 Sampler whose every slot holds the given sampling params."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s = object.__new__(cls or Sampler)
    s.sampling_states = SimpleNamespace(
        temperature=_per_slot(temperature, np.float32, torch.float32),
        top_k=_per_slot(top_k, np.int32, torch.int32),
        top_p=_per_slot(top_p, np.float32, torch.float32),
        min_p=_per_slot(min_p, np.float32, torch.float32),
        seeds=_per_slot(1234, np.int64, torch.int64),
    )
    s.get_logprobs_dims = lambda idx: (5, 0) if logprobs else None
    s.logits_processors = processors() if procs is None else procs
    s.thinking_budget_state = SimpleNamespace(
        enabled=True, use_thinking_budget=np.full(SLOTS, thinking)
    )
    if needs_processing is None:
        needs_processing = temperature != 0.0
    s.needs_logits_processing = np.full(SLOTS, needs_processing)
    s.compute_nans = False
    s.return_sampling_mask = False
    s.trace_replay_state = None
    s.use_flashinfer = False
    s.use_xpu_sampler = False
    s.use_fp64_gumbel = False
    s.req_states = SimpleNamespace(
        prefill_len=SimpleNamespace(gpu=torch.zeros(SLOTS, dtype=torch.int32))
    )
    for name, value in flags.items():
        setattr(s, name, value)
    return s


def input_batch(rows=1):
    slots = np.array(ROW_SLOTS[:rows], dtype=np.int32)
    idx = torch.tensor(slots, dtype=torch.int32)
    return SimpleNamespace(
        num_reqs=rows,
        idx_mapping_np=slots,
        idx_mapping=idx,
        expanded_idx_mapping=idx,
        positions=torch.arange(rows, dtype=torch.int64) + 100,
        logits_indices=torch.arange(rows, dtype=torch.int64),
        seq_lens=torch.full((rows,), 101, dtype=torch.int32),
        cu_num_logits=torch.arange(rows + 1, dtype=torch.int32),
    )


def model(opt_in=True, **lp):
    m = SimpleNamespace(
        lm_head=SimpleNamespace(weight=torch.empty(0, dtype=torch.float16)),
        logits_processor=SimpleNamespace(org_vocab_size=VOCAB, **lp),
    )
    if opt_in:
        m.supports_sm70_topk_sampler = True
    return m


def stub_counts(monkeypatch):
    """Replace upstream's sampled/rejected counter (a Triton kernel) with
    its value for one sampled token per request; returns the call log."""
    from vllm.v1.worker.gpu import input_batch as ib

    calls = []

    def counts(num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        calls.append(idx_mapping)
        return num_sampled, torch.zeros_like(num_sampled)

    monkeypatch.setattr(ib, "get_num_sampled_and_rejected", counts)
    return calls
