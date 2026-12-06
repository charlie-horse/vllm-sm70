# SPDX-License-Identifier: Apache-2.0
"""DSpark speculator for the Inkling 2 draft on SM70 (dspark.py).

Upstream's ``Inkling2DSparkSpeculator`` with fp32 draft logits for greedy
and probabilistic drafts alike: every Markov step goes through
``markov_logits`` and the inherited ``_sample_logits``. The draft model
names this class through its speculator config (speculator_config.py). A
step that verifies no drafts runs the inherited propose with
num_speculative_tokens 0, which stores the context K/V only; f_rnn is
recomputed at the next drafting step.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

__all__ = ["Inkling2DSparkSm70Speculator"]


class Inkling2DSparkSm70Speculator(Inkling2DSparkSpeculator):
    _speculator_name = "Inkling2 DSpark SM70"

    def draft_logits_spec(self, vllm_config: Any) -> tuple[torch.dtype, float]:
        return torch.float32, 0.0

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self.sample_indices[:num_sample]]
        base = self.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        head = self.model.model.markov_head
        context = head.context(hidden, self.f_rnn[:num_reqs])
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        state = hidden.new_zeros(num_reqs, self.model.config.markov_rank)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            logits = self.model.markov_logits(base[:, i], bias)
            prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev
