# SPDX-License-Identifier: Apache-2.0
"""Helpers for the Inkling 2 greedy top-1 tests
(test_m12_inkling2_greedy_top1_cpu.py and its _gpu.py sibling).

``install_env`` sets what the logits processor reads without an engine and
a stand-in pair all-gather that records each rank's pairs, then exchanges
them. ``tokens`` runs the model's ``get_top_tokens`` on one or two LM-head
shards placed on ``device``; ``reference`` is upstream's greedy token.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

SWITCH = "VLLM_SM70_INKLING_GREEDY_TOP1"
CAP = 30.0
HIDDEN = 8
VOCAB_OF: dict = {}


def install_env(monkeypatch):
    import vllm.config.vllm as vc
    import vllm.distributed as dist
    import vllm.model_executor.layers.logits_processor as lp_mod

    monkeypatch.setattr(
        vc,
        "_current_vllm_config",
        SimpleNamespace(model_config=SimpleNamespace(head_dtype=None)),
    )
    state = SimpleNamespace(pairs=[], exchange=False, calls=0)

    def all_gather(t, dim=-1):
        state.calls += 1
        if state.exchange:
            return torch.cat(state.pairs, dim=dim)
        state.pairs.append(t.clone())
        return torch.cat([t] * 2, dim=dim)

    for module in (dist, lp_mod):
        monkeypatch.setattr(module, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.delenv(SWITCH, raising=False)
    return state


def model():
    from vllm_sm70.models.inkling2_sm70 import model

    return model


def processor(soft_cap=CAP):
    return model().Inkling2Sm70LogitsProcessor(
        VOCAB_OF[soft_cap], org_vocab_size=VOCAB_OF[soft_cap], soft_cap=soft_cap
    )


def heads(values: torch.Tensor, tp: int, device="cpu"):
    """LM-head shards: column r of the weight holds row r's logits, so the
    fp16 GEMM with hidden ``eye(rows)`` returns them exactly."""
    rows, vocab = values.shape
    out = []
    for rank in range(tp):
        head = (
            model()
            .Inkling2Sm70LMHead(vocab, rows, torch.float16, tp_size=tp, tp_rank=rank)
            .to(device)
        )
        share = vocab // tp
        head.weight.data.copy_(values[:, rank * share : (rank + 1) * share].t())
        out.append(head)
    return out


def hidden(rows: int, device="cpu") -> torch.Tensor:
    return torch.eye(rows, dtype=torch.float16, device=device)


def reference(values: torch.Tensor, soft_cap) -> torch.Tensor:
    """Upstream's greedy token: argmax over the soft-capped fp32 logits."""
    logits = values.float()
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    return logits.argmax(dim=-1)


def tokens(
    env, values: torch.Tensor, tp: int, soft_cap=CAP, device="cpu"
) -> list[torch.Tensor]:
    VOCAB_OF[soft_cap] = values.shape[1]
    lp = processor(soft_cap)
    shards = heads(values, tp, device)
    x = hidden(values.shape[0], device)
    env.pairs.clear()
    env.exchange = False
    if tp > 1:
        for head in shards:
            lp.get_top_tokens(head, x)
        env.exchange = True
    return [lp.get_top_tokens(head, x) for head in shards]
