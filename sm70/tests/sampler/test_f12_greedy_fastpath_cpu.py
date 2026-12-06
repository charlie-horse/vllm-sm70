# SPDX-License-Identifier: Apache-2.0
"""CPU checks: the greedy vocab-parallel top-1 fast path on the sampler hook.

* Identity: on a fake 2-rank vocab split (real ParallelLMHead shards, the
  real LogitsProcessor, a stand-in all-gather), every rank's token equals
  ``argmax`` over the gathered, trimmed logits, as the V2 Sampler returns
  at temperature 0 (first index on ties): random logits, exact ties
  across and inside ranks, a padded last shard whose padding would
  otherwise win, and the Flint TP2 vocabulary.
* The hook: all-greedy batches take the greedy route; every case the V2
  Sampler would do more than argmax for returns None; switch=0 (env or
  Sm70Config) restores the upstream path, and with VLLM_SM70_FLINT_SAMPLER=0
  too there is no hook at all.
No GPU and no built _sm70_C: a fake "cuda:0" that reports sm_70 (the
capability query is patched) drives the admission branches.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import _v2_sampler as v2
from vllm_sm70 import sample, sample_greedy, sample_hook
from vllm_sm70.sample_hook import TOPK, Sm70HiddenStateSampler

GREEDY_SWITCH = "VLLM_SM70_GREEDY_TOKEN_FASTPATH"
SAMPLER_SWITCH = "VLLM_SM70_FLINT_SAMPLER"
FLINT_VOCAB = 150144


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


requires_vllm = pytest.mark.skipif(
    not _have("vllm.v1.worker.gpu.sample.sampler"),
    reason="vLLM Python source not importable",
)


# ------------------------------------------------- real LM head, fake 2-rank TP


@pytest.fixture
def vllm_env(monkeypatch):
    """What LogitsProcessor and ParallelLMHead read, without an engine: a
    current config with only head_dtype, and a stand-in TP group."""
    if not _have("vllm.model_executor.layers.logits_processor"):
        pytest.skip("vLLM Python source not importable")
    import vllm.config.vllm as vc
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(
        vc,
        "_current_vllm_config",
        SimpleNamespace(model_config=SimpleNamespace(head_dtype=None)),
    )

    def set_tp(world_size, rank):
        monkeypatch.setattr(
            ps, "_TP", SimpleNamespace(world_size=world_size, rank_in_group=rank)
        )

    set_tp(1, 0)
    return set_tp


def _shards(vllm_env, weight, tp_size, *, poison_padding=False):
    """One ParallelLMHead per rank, loaded from the full [vocab, hidden]
    weight as the model loader does (padding rows zero-filled)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    vocab, hidden = weight.shape
    heads = []
    for rank in range(tp_size):
        vllm_env(tp_size, rank)
        head = ParallelLMHead(vocab, hidden, params_dtype=weight.dtype)
        head.weight_loader(head.weight, weight)
        pad = head.shard_indices.num_org_vocab_padding
        if poison_padding and pad:
            # Padding rows that would win the argmax if they were not masked.
            head.weight.data[-pad:] = 64.0
        heads.append(head)
    return heads


def _logits_processor(vocab):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    return LogitsProcessor(vocab)


def _reference(lp, heads, hidden):
    """Upstream's full path: per-rank GEMM, all-gather along vocab, trim to
    org_vocab_size, FP32, argmax (the V2 Sampler at temperature 0)."""
    parts = [lp._apply_head(h, hidden, None) for h in heads]
    logits = torch.cat(parts, dim=-1)[..., : lp.org_vocab_size]
    return logits.to(torch.float32).argmax(dim=-1)


def _fast_path(monkeypatch, vllm_env, lp, heads, hidden):
    """Every rank's fast-path token, with a stand-in for the pair all-gather."""
    import vllm.model_executor.layers.logits_processor as lp_mod

    tp_size = len(heads)
    pairs: list[torch.Tensor] = []

    def record(t, dim=-1):
        pairs.append(t.clone())
        return torch.cat([t] * tp_size, dim=dim)

    monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", record)
    for rank, head in enumerate(heads):
        vllm_env(tp_size, rank)
        sample_greedy.greedy_tokens(lp, head, hidden)
    assert len(pairs) == (tp_size if tp_size > 1 else 0)
    assert all(p.dtype == torch.float32 and p.shape[-1] == 2 for p in pairs)

    def exchange(t, dim=-1):
        return torch.cat(pairs, dim=dim)

    monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", exchange)
    out = []
    for rank, head in enumerate(heads):
        vllm_env(tp_size, rank)
        tokens = sample_greedy.greedy_tokens(lp, head, hidden)
        assert tokens.dtype == torch.int64
        out.append(tokens)
    return out


def _check(monkeypatch, vllm_env, weight, hidden, tp_size=2, **kw):
    heads = _shards(vllm_env, weight, tp_size, **kw)
    lp = _logits_processor(weight.shape[0])
    for head in heads:
        assert sample_greedy.lm_head_reject_reason(lp, head) is None
    want = _reference(lp, heads, hidden)
    for got in _fast_path(monkeypatch, vllm_env, lp, heads, hidden):
        assert torch.equal(got, want), (got, want)
    return want


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("vocab", [512, 509, 1000])
@pytest.mark.parametrize("rows", [1, 2, 5])
def test_two_rank_split_equals_gathered_argmax(
    monkeypatch, vllm_env, dtype, vocab, rows
):
    g = torch.Generator().manual_seed(vocab * 10 + rows)
    weight = torch.randn(vocab, 32, generator=g).to(dtype)
    hidden = torch.randn(rows, 32, generator=g).to(dtype)
    _check(monkeypatch, vllm_env, weight, hidden)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_tp_sizes(monkeypatch, vllm_env, tp_size):
    g = torch.Generator().manual_seed(tp_size)
    weight = torch.randn(777, 16, generator=g)
    hidden = torch.randn(3, 16, generator=g)
    _check(monkeypatch, vllm_env, weight, hidden, tp_size=tp_size)


def test_masked_padding_never_wins(monkeypatch, vllm_env):
    # 509 pads to 512 (64-aligned): rank 1 holds 253 tokens and 3 padding
    # rows, poisoned to dominate. Upstream trims them; the fast path masks them.
    g = torch.Generator().manual_seed(0)
    weight = torch.randn(509, 16, generator=g)
    hidden = torch.rand(4, 16, generator=g) + 0.5  # positive: poison wins unmasked
    want = _check(
        monkeypatch, vllm_env, weight, hidden, poison_padding=True
    )
    assert int(want.max()) < 509


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_ties_take_the_first_index(monkeypatch, vllm_env, dtype):
    """Exact ties at the maximum: across ranks (rank 0 wins) and inside a
    rank (the lower id wins), as argmax over the gathered row."""
    g = torch.Generator().manual_seed(1)
    vocab, hidden_size = 512, 16
    weight = torch.randn(vocab, hidden_size, generator=g) * 0.1
    hidden = torch.ones(3, hidden_size)
    top = torch.full((hidden_size,), 2.0)
    # row 0: tie across ranks 300 (rank 1) and 100 (rank 0)
    # rows 1-2: also a tie inside rank 1 (400 and 260), below the first pair
    for t in (100, 300):
        weight[t] = top
    hidden[1:, 0] = -50.0  # makes rows 1-2 prefer the next pair
    for t in (260, 400):
        weight[t] = top
        weight[t, 0] = -3.0
    weight = weight.to(dtype)
    hidden = hidden.to(dtype)
    want = _check(monkeypatch, vllm_env, weight, hidden)
    assert want.tolist() == [100, 260, 260]


def test_flint_tp2_vocabulary(monkeypatch, vllm_env):
    """Flint's vocabulary splits evenly at TP2 (75072 per rank, no padding)."""
    g = torch.Generator().manual_seed(2)
    weight = torch.randn(FLINT_VOCAB, 8, generator=g).to(torch.float16)
    hidden = torch.randn(2, 8, generator=g).to(torch.float16)
    weight[FLINT_VOCAB - 1] = 40.0  # last token of the last rank
    hidden[1] = 1.0
    want = _check(monkeypatch, vllm_env, weight, hidden)
    assert int(want[1]) == FLINT_VOCAB - 1


# ----------------------------------------------------------- LM-head admission


def _lp(**kw):
    fields = dict(
        logits_as_input=False,
        soft_cap=None,
        scale=1.0,
        org_vocab_size=512,
        get_top_tokens=lambda *a, **k: None,
    )
    fields.update(kw)
    return SimpleNamespace(**fields)


def _head(**kw):
    fields = dict(
        num_added_embeddings=0,
        org_vocab_size=512,
        org_vocab_size_padded=512,
        shard_indices=object(),
    )
    fields.update(kw)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "want,lp,head",
    [
        (None, _lp(), _head()),
        (None, _lp(soft_cap=30.0, scale=0.5), _head()),  # same per-element ops
        ("logits_as_input", _lp(logits_as_input=True), _head()),
        ("logits_processor", _lp(get_top_tokens=None), _head()),
        ("scale", _lp(scale=0.0), _head()),
        ("scale", _lp(scale=-1.0), _head()),
        ("added_vocab", _lp(), _head(num_added_embeddings=16)),
        ("vocab_size", _lp(org_vocab_size=500), _head()),
        (
            "vocab_size",
            _lp(org_vocab_size=1 << 25),
            _head(org_vocab_size=1 << 25, org_vocab_size_padded=1 << 25),
        ),
        ("lm_head", _lp(), _head(shard_indices=None)),
    ],
)
def test_lm_head_reject_reason(want, lp, head):
    assert sample_greedy.lm_head_reject_reason(lp, head) == want


def test_device_reject_reason(monkeypatch):
    assert sample_greedy.device_reject_reason(None) == "non_cuda"
    assert sample_greedy.device_reject_reason(torch.device("cpu")) == "non_cuda"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    assert sample_greedy.device_reject_reason(torch.device("cuda", 0)) == "non_sm70"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    assert sample_greedy.device_reject_reason(torch.device("cuda", 0)) is None


# ---------------------------------------------------------- the sampler hook


class _Runner:
    def __init__(self):
        self.device = torch.device("cuda", 0)


def _model(opt_in=True):
    m = SimpleNamespace(lm_head=_head(), logits_processor=_lp())
    if opt_in:
        m.supports_sm70_topk_sampler = True
    return m


def _greedy(**kw):
    """A V2 Sampler whose every slot is greedy (temperature 0)."""
    return v2.sampler(temperature=0.0, **kw)


@pytest.fixture
def fake_sm70(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(sample, "ops_available", lambda: True)
    monkeypatch.setattr(sample, "prepare", lambda device: None)
    monkeypatch.delenv(GREEDY_SWITCH, raising=False)
    monkeypatch.delenv(SAMPLER_SWITCH, raising=False)
    if _have("vllm.v1.worker.gpu.input_batch"):
        v2.stub_counts(monkeypatch)
    sample._is_sm70.cache_clear()
    yield
    sample._is_sm70.cache_clear()


@pytest.fixture
def hook(fake_sm70):
    def make(vllm_config=None, **kw):
        h = Sm70HiddenStateSampler(**kw)
        h.prepare(_Runner(), vllm_config)
        return h

    return make


@pytest.fixture
def greedy_calls(monkeypatch):
    """Replace the vocab-parallel top-1 with a recorder."""
    calls = []

    def fake(logits_processor, lm_head, hidden):
        calls.append(hidden.shape[0])
        return torch.arange(hidden.shape[0], dtype=torch.int64) + 7

    monkeypatch.setattr(sample_greedy, "greedy_tokens", fake)
    return calls


@pytest.fixture
def topk_calls(monkeypatch):
    calls = []

    def fake(logits_processor, lm_head, hidden, sampler, input_batch, *, vocab_size):
        calls.append(hidden.shape[0])
        return torch.zeros(hidden.shape[0], dtype=torch.int64)

    monkeypatch.setattr(sample, "sample_lm_head_candidates", fake)
    return calls


def _try(h, rows=1, model=None, sampler=None, hidden_rows=None):
    return h.try_sample(
        model or _model(),
        torch.empty(hidden_rows or rows, 8, dtype=torch.float16),
        v2.input_batch(rows),
        sampler if sampler is not None else _greedy(),
    )


@requires_vllm
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_all_greedy_batch_takes_the_fast_path(hook, greedy_calls, topk_calls, rows):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    out = _try(hook(), rows=rows)
    assert isinstance(out, SamplerOutput)
    assert out.logprobs_tensors is None and out.num_nans is None
    assert out.sampled_token_ids.dtype == torch.int64
    assert out.sampled_token_ids.shape == (rows, 1)
    assert out.sampled_token_ids[:, 0].tolist() == [7 + i for i in range(rows)]
    assert out.num_sampled.tolist() == [1] * rows
    assert greedy_calls == [rows] and topk_calls == []


@requires_vllm
def test_argmax_invariant_params_are_admitted(hook, greedy_calls):
    # min-p / top-k / top-p cannot change a greedy token; idle built-in
    # stages do nothing.
    s = _greedy(top_k=5, top_p=0.5, min_p=0.3)
    assert _try(hook(), sampler=s) is not None
    assert greedy_calls == [1]


@requires_vllm
def test_random_batches_still_go_to_k16(hook, greedy_calls, topk_calls):
    h = hook()
    s = v2.sampler()
    assert h.route(s, v2.input_batch(1).idx_mapping_np) == TOPK
    assert _try(h, sampler=s) is not None
    assert greedy_calls == [] and topk_calls == [1]


@requires_vllm
def test_one_random_row_sends_the_batch_to_k16(hook, greedy_calls):
    s = _greedy()
    s.sampling_states.temperature.np[v2.ROW_SLOTS[1]] = 1.0
    assert hook().route(s, v2.input_batch(2).idx_mapping_np) == TOPK


def _custom_processor():
    return _greedy(procs=[*v2.processors(), object()], needs_processing=True)


NONE_CASES = {
    "model_not_opted_in": lambda: dict(model=_model(opt_in=False)),
    # Any logits processing (bias, penalties, bad words, min-tokens, custom
    # processors, thinking budget) marks the slot in needs_logits_processing.
    "logits_processing": lambda: dict(sampler=_greedy(needs_processing=True)),
    "custom_logits_processor": lambda: dict(sampler=_custom_processor()),
    "logprobs": lambda: dict(sampler=_greedy(logprobs=True)),
    "nans": lambda: dict(sampler=_greedy(compute_nans=True)),
    "sampling_mask": lambda: dict(sampler=_greedy(return_sampling_mask=True)),
    "trace_replay": lambda: dict(sampler=_greedy(trace_replay_state=object())),
    "lm_head_added_vocab": lambda: dict(
        model=SimpleNamespace(
            supports_sm70_topk_sampler=True,
            lm_head=_head(num_added_embeddings=8),
            logits_processor=_lp(),
        )
    ),
    "hidden_rows_differ": lambda: dict(rows=1, hidden_rows=2),
}


@requires_vllm
@pytest.mark.parametrize("case", sorted(NONE_CASES))
def test_upstream_path_cases(hook, greedy_calls, topk_calls, case):
    assert _try(hook(), **NONE_CASES[case]()) is None
    assert greedy_calls == [] and topk_calls == []


@requires_vllm
def test_capture_returns_none(hook, greedy_calls, monkeypatch):
    h = hook()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert _try(h) is None
    assert greedy_calls == []


@requires_vllm
def test_non_sm70_returns_none(hook, greedy_calls, monkeypatch):
    h = hook()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    assert _try(h) is None
    assert greedy_calls == []


@requires_vllm
def test_fused_sampler_does_not_matter_for_greedy(hook, greedy_calls):
    assert _try(hook(), sampler=_greedy(use_flashinfer=True)) is not None
    assert greedy_calls == [1]


@requires_vllm
def test_missing_k16_ops_do_not_matter_for_greedy(hook, greedy_calls, monkeypatch):
    h = hook()
    monkeypatch.setattr(sample, "ops_available", lambda: False)
    assert _try(h) is not None


@requires_vllm
def test_rejections_are_logged_once_per_route(hook, monkeypatch):
    lines = []
    monkeypatch.setattr(
        sample_hook.logger, "info", lambda msg, *args: lines.append(msg % args)
    )
    h = hook()
    for _ in range(3):
        _try(h, sampler=_greedy(logprobs=True))
    assert lines == ["SM70 greedy top-1 fast path rejected: logprobs"]


@requires_vllm
@pytest.mark.parametrize(
    "want,kw",
    [
        ("logprobs", lambda: dict(sampler=_greedy(logprobs=True))),
        ("logits_processor", lambda: dict(sampler=_greedy(needs_processing=True))),
        ("model", lambda: dict(model=_model(opt_in=False))),
        (None, lambda: {}),
    ],
)
def test_reject_reasons_name_each_case(hook, want, kw):
    args = dict(
        model=_model(),
        sample_hidden_states=torch.empty(1, 8, dtype=torch.float16),
        input_batch=v2.input_batch(1),
        sampler=_greedy(),
    )
    args.update(kw())
    assert hook().reject_reason(**args) == want


@requires_vllm
def test_hook_end_to_end_equals_compute_logits_argmax(fake_sm70, vllm_env):
    """Real LogitsProcessor and ParallelLMHead (TP1) behind the hook: the
    token equals argmax(compute_logits) for each row."""
    g = torch.Generator().manual_seed(3)
    weight = torch.randn(509, 16, generator=g)
    (head,) = _shards(vllm_env, weight, 1)
    lp = _logits_processor(509)
    model = SimpleNamespace(
        supports_sm70_topk_sampler=True, lm_head=head, logits_processor=lp
    )
    hidden = torch.randn(3, 16, generator=g)
    h = Sm70HiddenStateSampler()
    h.prepare(_Runner(), None)
    out = h.try_sample(model, hidden, v2.input_batch(3), _greedy())
    want = lp(head, hidden).argmax(dim=-1)
    assert torch.equal(out.sampled_token_ids[:, 0], want)


# --------------------------------------------------- switch = 0 / Sm70Config


@requires_vllm
def test_switch_zero_restores_the_upstream_path(hook, greedy_calls, monkeypatch):
    monkeypatch.setenv(GREEDY_SWITCH, "0")
    h = hook()
    assert not h.greedy_enabled
    # The all-greedy batch now goes to the top-k sampler route, which rejects
    # it (temperature 0) -> None: compute_logits + the upstream Sampler.
    batch = v2.input_batch(1)
    assert h.route(_greedy(), batch.idx_mapping_np) == TOPK
    assert h.reject_reason(_model(), torch.empty(1, 8), batch, _greedy())
    assert _try(h) is None
    assert greedy_calls == []


def test_non_zero_values_keep_it_on(hook, monkeypatch):
    for value in ("", "1", "false", "00"):
        monkeypatch.setenv(GREEDY_SWITCH, value)
        assert hook().greedy_enabled


@requires_vllm
def test_sm70_config_can_turn_it_off(hook, greedy_calls):
    from vllm_sm70.config import clear_cache

    clear_cache()
    vc = SimpleNamespace(
        additional_config={"sm70": {"greedy_token_fastpath": False}},
        kernel_config=None,
        model_config=None,
    )
    h = hook(vllm_config=vc)
    assert not h.greedy_enabled
    assert h.route(_greedy(), v2.input_batch(1).idx_mapping_np) == TOPK
    assert _try(h) is None and greedy_calls == []
    clear_cache()


@requires_vllm
def test_constructor_flag_off_stays_off(hook, greedy_calls):
    h = hook(greedy=False)
    assert not h.greedy_enabled
    assert _try(h) is None and greedy_calls == []


@requires_vllm
def test_k16_off_greedy_on_has_no_topk_route(hook, greedy_calls, topk_calls):
    h = hook(topk=False)
    random = v2.sampler()
    batch = v2.input_batch(1)
    assert h.route(random, batch.idx_mapping_np) is None
    assert h.reject_reason(_model(), torch.empty(1, 8), batch, random) == "disabled"
    assert _try(h, sampler=random) is None and topk_calls == []


def test_registered_in_sampler_section_and_sm70_config():
    from vllm_sm70 import envs
    from vllm_sm70.config import GRAPH_FIELDS, KILL_SWITCHES, Sm70Config

    assert GREEDY_SWITCH in envs._SECTIONS["sampler"]
    assert KILL_SWITCHES[GREEDY_SWITCH] == ("greedy_token_fastpath", False)
    assert Sm70Config().greedy_token_fastpath is True
    assert "greedy_token_fastpath" not in GRAPH_FIELDS


@pytest.fixture
def platform_cls(monkeypatch):
    if not _have("vllm.platforms.cuda"):
        pytest.skip("vLLM Python source not importable")
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )
    from vllm_sm70 import platform

    return platform.Sm70CudaPlatform


@pytest.mark.parametrize(
    "k16,greedy,hook_exists",
    [(None, None, True), ("0", None, True), (None, "0", True), ("0", "0", False)],
)
def test_platform_getter(platform_cls, monkeypatch, k16, greedy, hook_exists):
    for name, value in ((SAMPLER_SWITCH, k16), (GREEDY_SWITCH, greedy)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    h = platform_cls.get_hidden_state_sampler()
    assert (h is not None) is hook_exists
    if h is not None:
        assert h._topk is (k16 is None)
        assert h.greedy_enabled is (greedy is None)


@pytest.mark.parametrize(
    "k16,greedy,prepared",
    [(None, None, True), ("0", None, True), (None, "0", True), ("0", "0", False)],
)
def test_kernel_warmup_prepares_when_either_is_on(
    platform_cls, monkeypatch, k16, greedy, prepared
):
    from vllm_sm70 import warmup

    for name, value in ((SAMPLER_SWITCH, k16), (GREEDY_SWITCH, greedy)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    seen = []
    monkeypatch.setattr(warmup, "run", lambda worker: None)
    monkeypatch.setattr(sample_hook, "prepare_worker", seen.append)
    worker = SimpleNamespace()
    assert platform_cls.kernel_warmup(worker) is None
    assert seen == ([worker] if prepared else [])


def test_greedy_only_hook_does_not_create_the_k16_counter(fake_sm70, monkeypatch):
    created = []
    monkeypatch.setattr(sample, "prepare", lambda device: created.append(device))
    h = Sm70HiddenStateSampler(topk=False)
    runner = _Runner()
    h.prepare(runner, None)
    assert h.prepared and created == []
    Sm70HiddenStateSampler().prepare(runner, None)
    assert created == [torch.device("cuda", 0)]
