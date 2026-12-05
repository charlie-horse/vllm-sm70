# SPDX-License-Identifier: Apache-2.0
"""The top-k candidate sampler draws the V2 Sampler's token (CPU).

vllm_sm70/sample_gumbel.py samples from the gathered per-rank top-32
candidates. The reference is the V2 Sampler's own path for an admitted
batch, on the full vocabulary: upstream's temperature kernel, top-k/top-p
masking, then upstream's gumbel_sample (vllm/v1/worker/gpu/sample/). Both
run in Triton's CPU interpreter, so the Gumbel noise is upstream's bit for
bit. The kernels need TRITON_INTERPRET=1 when Triton is first imported, so
the interpreted cases run in a child pytest (test_interpreted_suite).
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(
    not INTERPRETED, reason="runs in the TRITON_INTERPRET=1 child"
)

LOCAL_K = 32


def _load_copy(module_name: str, alias: str) -> ModuleType:
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, module_name
    copy_spec = importlib.util.spec_from_file_location(alias, spec.origin)
    module = importlib.util.module_from_spec(copy_spec)
    sys.modules[alias] = module
    copy_spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mods():
    """Interpreted copies of upstream's gumbel.py and of sample_gumbel.py,
    the latter calling the former's gumbel_noised_argmax."""
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")
    import vllm.triton_utils as vt

    saved = (vt.triton, vt.tl)
    vt.triton, vt.tl = triton, tl
    try:
        gumbel = _load_copy("vllm.v1.worker.gpu.sample.gumbel", "_k16_gumbel")
        ours = _load_copy("vllm_sm70.sample_gumbel", "_k16_sample_gumbel")
    finally:
        vt.triton, vt.tl = saved
    ours.gumbel_noised_argmax = gumbel.gumbel_noised_argmax
    yield SimpleNamespace(gumbel=gumbel, ours=ours)
    sys.modules.pop("_k16_gumbel", None)
    sys.modules.pop("_k16_sample_gumbel", None)


def _wire(logits: torch.Tensor, tp: int) -> torch.Tensor:
    """What sm70_local_top32_half + the all-gather give: rank-major rows of
    32 descending FP32 values, then their global ids."""
    rows, vocab = logits.shape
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
    return t, k, p, s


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


CASES = [
    # (tp, rows, temperature, top_k, top_p)
    (1, 1, [1.0], [20], [1.0]),
    (2, 1, [0.7], [20], [1.0]),
    (2, 2, [0.6, 1.3], [20, 5], [0.95, 1.0]),
    (4, 2, [1.0, 0.8], [1, 20], [0.8, 0.5]),
    (2, 1, [1.0], [8], [0.9]),
]


@interpreted
@pytest.mark.parametrize(("tp", "rows", "temps", "ks", "ps"), CASES)
def test_interpreted_matches_v2_sampler(mods, tp, rows, temps, ks, ps):
    vocab = 1024 * tp
    gen = torch.Generator().manual_seed(1000 * tp + rows)
    slots = [3, 1][:rows]
    idx = torch.tensor(slots, dtype=torch.int64)
    for trial in range(24):
        logits = _distinct_logits(gen, rows, vocab, 6.0)
        seeds = torch.randint(-(1 << 62), 1 << 62, (rows,), generator=gen)
        pos = torch.randint(0, 1 << 20, (rows,), generator=gen)
        t, k, p, s = _states(slots, temps, ks, ps, seeds.tolist())
        want = _reference(mods, logits, idx, pos, t, k, p, s)
        got = _ours(mods, _wire(logits, tp), tp, vocab, idx, pos, t, k, p, s)
        assert got.tolist() == want.tolist(), (trial, got, want)


@interpreted
def test_interpreted_fp64_noise_matches(mods):
    tp, vocab = 2, 2048
    gen = torch.Generator().manual_seed(7)
    idx = torch.tensor([0])
    for trial in range(16):
        logits = _distinct_logits(gen, 1, vocab, 5.0)
        pos = torch.tensor([trial * 13 + 5])
        t, k, p, s = _states([0], [0.9], [20], [0.95], [trial * 7919 + 1])
        want = _reference(mods, logits, idx, pos, t, k, p, s, use_fp64=True)
        got = _ours(
            mods, _wire(logits, tp), tp, vocab, idx, pos, t, k, p, s, use_fp64=True
        )
        assert got.tolist() == want.tolist(), trial


@interpreted
def test_interpreted_draws_follow_seed_and_position(mods):
    """Different seeds or positions draw different tokens: the noise is
    keyed by (seed, position, token id), not shared across rows."""
    tp, vocab = 2, 2048
    logits = torch.zeros(1, vocab).half()  # flat: the noise alone decides
    wire = _wire(logits, tp)
    idx = torch.tensor([0])
    seen = set()
    for seed in range(8):
        t, k, p, s = _states([0], [1.0], [20], [1.0], [seed])
        seen.add(_ours(mods, wire, tp, vocab, idx, torch.tensor([3]), t, k, p, s).item())
    assert len(seen) > 1


@interpreted
def test_interpreted_top_k_keeps_lowest_ids_on_ties(mods):
    """Exactly k tokens are kept; among values tied with the k-th, the
    lowest token ids (the V2 Triton top-k's order)."""
    tp, vocab = 2, 2048
    logits = torch.full((1, vocab), -10.0).half()
    tied = [5, 9, 1100, 1500]
    logits[0, tied] = 3.0
    wire = _wire(logits, tp)
    idx = torch.tensor([0])
    seen = set()
    for seed in range(64):
        t, k, p, s = _states([0], [1.0], [2], [1.0], [seed])
        seen.add(_ours(mods, wire, tp, vocab, idx, torch.tensor([0]), t, k, p, s).item())
    assert seen == {5, 9}


@interpreted
def test_interpreted_overflow_counts_rows_with_full_ties(mods):
    tp, vocab = 2, 2048
    gen = torch.Generator().manual_seed(3)
    logits = _distinct_logits(gen, 2, vocab, 5.0)  # row 1: no ties
    logits[0, :40] = 8.0  # row 0: rank 0 holds 40 tokens tied at the top
    wire = _wire(logits, tp)
    idx = torch.tensor([0, 1])
    t, k, p, s = _states([0, 1], [1.0, 1.0], [20, 20], [1.0, 1.0], [1, 2])
    overflow = torch.zeros(1, dtype=torch.int32)
    _ours(mods, wire, tp, vocab, idx, torch.tensor([0, 0]), t, k, p, s, overflow)
    assert overflow.item() == 1


@interpreted
def test_interpreted_ids_past_vocab_are_never_drawn(mods):
    tp, vocab = 1, 1024
    logits = torch.full((1, vocab), -5.0).half()
    wire = _wire(logits, tp)
    wire[0, :4] = 9.0  # the four best claim ids past the vocabulary
    wire[0, LOCAL_K : LOCAL_K + 4] = torch.tensor([1030.0, 1031.0, 1032.0, 1033.0])
    idx = torch.tensor([0])
    for seed in range(16):
        t, k, p, s = _states([0], [1.0], [20], [1.0], [seed])
        got = _ours(mods, wire, tp, vocab, idx, torch.tensor([1]), t, k, p, s)
        assert got.item() < vocab


# --- interpreted child run ------------------------------------------------------


@pytest.mark.integration
def test_interpreted_suite():
    """Run this module again with TRITON_INTERPRET=1 and require the
    interpreted cases to pass, none skipped."""
    if INTERPRETED:
        pytest.skip("this is the interpreted child run")
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton not installed")
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest", __file__, "-q", "-p",
            "no:cacheprovider", "-m", "not gpu", "-k",
            "interpreted and not test_interpreted_suite",
        ],
        env=env, capture_output=True, text=True, timeout=3600, check=False,
    )  # fmt: skip
    tail = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, tail
    summary = proc.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed.group(1)) >= 10, summary
    assert "skipped" not in summary, summary
