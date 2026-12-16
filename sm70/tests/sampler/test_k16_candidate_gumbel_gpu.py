# SPDX-License-Identifier: Apache-2.0
"""The top-k candidate sampler draws the V2 Sampler's token, on an SM70 GPU.

vllm_sm70/sample_gumbel.py samples from the gathered per-rank top-32
candidates, here built in torch from the full logits. The reference is the
V2 Sampler's own path for an admitted batch, on the full vocabulary:
upstream's temperature kernel, top-k/top-p masking, then upstream's
gumbel_sample (vllm/v1/worker/gpu/sample/), so the Gumbel noise is
upstream's bit for bit. Pure Triton: _sm70_C is not needed.

    python -m pytest -q -p no:cacheprovider \
        sm70/tests/sampler/test_k16_candidate_gumbel_gpu.py -m gpu
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

LOCAL_K = 32


@pytest.fixture
def mods():
    """Upstream's gumbel.py and sample_gumbel.py, on an SM70 GPU."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    torch.cuda.set_device(0)
    from vllm.v1.worker.gpu.sample import gumbel

    from vllm_sm70 import sample_gumbel

    return SimpleNamespace(gumbel=gumbel, ours=sample_gumbel)


def _wire(logits: torch.Tensor, tp: int) -> torch.Tensor:
    """What sm70_local_top32_half + the all-gather give: rank-major rows of
    32 descending FP32 values, then their global ids."""
    _, vocab = logits.shape
    shard = vocab // tp
    parts = []
    for rank in range(tp):
        local = logits[:, rank * shard : (rank + 1) * shard].float()
        values, idx = local.topk(LOCAL_K, dim=-1)
        parts.append(torch.cat([values, (idx + rank * shard).float()], dim=-1))
    return torch.cat(parts, dim=0).contiguous()


def _states(slots, temperature, top_k, top_p, seeds):
    """Per-slot tensors as the Sampler's SamplingStates holds them; the
    request rows use slots `slots`."""
    n = max(slots) + 2
    t = torch.ones(n)
    k = torch.full((n,), 1 << 20, dtype=torch.int32)
    p = torch.ones(n)
    s = torch.zeros(n, dtype=torch.int64)
    for i, slot in enumerate(slots):
        t[slot], k[slot], p[slot], s[slot] = (
            temperature[i],
            top_k[i],
            top_p[i],
            seeds[i],
        )
    return t.cuda(), k.cuda(), p.cuda(), s.cuda()


def _reference(mods, logits, idx, pos, t, k, p, s, use_fp64=False):
    """The V2 Sampler for an admitted batch (Sampler.sample, no fused
    sampler): fp32 copy, temperature, top-k/top-p, Gumbel-max."""
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    x = logits.float().clone()
    mods.gumbel.apply_temperature(x, idx, t)
    top_p = p[idx]
    x = apply_top_k_top_p_pytorch(
        x, k[idx], top_p if bool((top_p < 1.0).any()) else None
    )
    return mods.gumbel.gumbel_sample(
        x, idx, t, s, pos, apply_temperature=False, is_drafting=False,
        use_fp64=use_fp64,
    )  # fmt: skip


def _ours(mods, wire, tp, vocab, idx, pos, t, k, p, s, overflow=None, use_fp64=False):
    return mods.ours.sample(
        wire, tp_size=tp, local_k=LOCAL_K, vocab_size=vocab, idx_mapping=idx,
        pos=pos, temperature=t, top_k=k, top_p=p, seeds=s, overflow=overflow,
        use_fp64=use_fp64,
    )  # fmt: skip


def _distinct_logits(gen, rows, vocab, scale):
    """FP16 logits with no ties (a random permutation of distinct values)."""
    pool = torch.linspace(-scale, scale, 16 * vocab).half().unique()
    assert pool.numel() >= vocab
    return torch.stack(
        [pool[torch.randperm(pool.numel(), generator=gen)[:vocab]] for _ in range(rows)]
    )


def _cuda(*tensors):
    return tuple(t.cuda() for t in tensors)


CASES = [
    # (tp, rows, temperature, top_k, top_p)
    (1, 1, [1.0], [20], [1.0]),
    (2, 1, [0.7], [20], [1.0]),
    (2, 2, [0.6, 1.3], [20, 5], [0.95, 1.0]),
    (4, 2, [1.0, 0.8], [1, 20], [0.8, 0.5]),
    (2, 1, [1.0], [8], [0.9]),
]


@pytest.mark.parametrize(("tp", "rows", "temps", "ks", "ps"), CASES)
def test_matches_v2_sampler(mods, tp, rows, temps, ks, ps):
    vocab = 1024 * tp
    gen = torch.Generator().manual_seed(1000 * tp + rows)
    slots = [3, 1][:rows]
    idx = torch.tensor(slots, dtype=torch.int64).cuda()
    for trial in range(24):
        logits = _distinct_logits(gen, rows, vocab, 6.0)
        seeds = torch.randint(-(1 << 62), 1 << 62, (rows,), generator=gen)
        pos = torch.randint(0, 1 << 20, (rows,), generator=gen).cuda()
        t, k, p, s = _states(slots, temps, ks, ps, seeds.tolist())
        wire = _wire(logits, tp).cuda()
        logits = logits.cuda()
        want = _reference(mods, logits, idx, pos, t, k, p, s)
        got = _ours(mods, wire, tp, vocab, idx, pos, t, k, p, s)
        assert got.tolist() == want.tolist(), (trial, got, want)


def test_fp64_noise_matches(mods):
    tp, vocab = 2, 2048
    gen = torch.Generator().manual_seed(7)
    idx = torch.tensor([0]).cuda()
    for trial in range(16):
        logits = _distinct_logits(gen, 1, vocab, 5.0)
        pos = torch.tensor([trial * 13 + 5]).cuda()
        t, k, p, s = _states([0], [0.9], [20], [0.95], [trial * 7919 + 1])
        wire, logits = _cuda(_wire(logits, tp), logits)
        want = _reference(mods, logits, idx, pos, t, k, p, s, use_fp64=True)
        got = _ours(mods, wire, tp, vocab, idx, pos, t, k, p, s, use_fp64=True)
        assert got.tolist() == want.tolist(), trial


def test_draws_follow_seed_and_position(mods):
    """Different seeds or positions draw different tokens: the noise is
    keyed by (seed, position, token id), not shared across rows."""
    tp, vocab = 2, 2048
    logits = torch.zeros(1, vocab).half()  # flat: the noise alone decides
    wire = _wire(logits, tp).cuda()
    idx, pos = _cuda(torch.tensor([0]), torch.tensor([3]))
    seen = set()
    for seed in range(8):
        t, k, p, s = _states([0], [1.0], [20], [1.0], [seed])
        seen.add(_ours(mods, wire, tp, vocab, idx, pos, t, k, p, s).item())
    assert len(seen) > 1


def test_top_k_keeps_lowest_ids_on_ties(mods):
    """Exactly k tokens are kept; among values tied with the k-th, the
    lowest token ids (the V2 Triton top-k's order)."""
    tp, vocab = 2, 2048
    logits = torch.full((1, vocab), -10.0).half()
    tied = [5, 9, 1100, 1500]
    logits[0, tied] = 3.0
    wire = _wire(logits, tp).cuda()
    idx, pos = _cuda(torch.tensor([0]), torch.tensor([0]))
    seen = set()
    for seed in range(64):
        t, k, p, s = _states([0], [1.0], [2], [1.0], [seed])
        seen.add(_ours(mods, wire, tp, vocab, idx, pos, t, k, p, s).item())
    assert seen == {5, 9}


def test_overflow_counts_rows_with_full_ties(mods):
    tp, vocab = 2, 2048
    gen = torch.Generator().manual_seed(3)
    logits = _distinct_logits(gen, 2, vocab, 5.0)  # row 1: no ties
    logits[0, :40] = 8.0  # row 0: rank 0 holds 40 tokens tied at the top
    wire = _wire(logits, tp).cuda()
    idx, pos = _cuda(torch.tensor([0, 1]), torch.tensor([0, 0]))
    t, k, p, s = _states([0, 1], [1.0, 1.0], [20, 20], [1.0, 1.0], [1, 2])
    overflow = torch.zeros(1, dtype=torch.int32, device="cuda")
    _ours(mods, wire, tp, vocab, idx, pos, t, k, p, s, overflow)
    assert overflow.item() == 1


def test_ids_past_vocab_are_never_drawn(mods):
    tp, vocab = 1, 1024
    logits = torch.full((1, vocab), -5.0).half()
    wire = _wire(logits, tp)
    wire[0, :4] = 9.0  # the four best claim ids past the vocabulary
    wire[0, LOCAL_K : LOCAL_K + 4] = torch.tensor([1030.0, 1031.0, 1032.0, 1033.0])
    wire = wire.cuda()
    idx, pos = _cuda(torch.tensor([0]), torch.tensor([1]))
    for seed in range(16):
        t, k, p, s = _states([0], [1.0], [20], [1.0], [seed])
        got = _ours(mods, wire, tp, vocab, idx, pos, t, k, p, s)
        assert got.item() < vocab
