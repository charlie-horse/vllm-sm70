# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 vocab-parallel top-k candidate sampler against the V2 Sampler.

The reference is the V2 Sampler's path for an admitted batch on the full
vocabulary: FP32 logits, upstream's temperature kernel, upstream's
top-k/top-p masking, and upstream's Gumbel-max ``gumbel_sample`` (noise
keyed by seed, position and token id). TP ranks are simulated by splitting
the vocabulary into shards. Also the Flint TP2 shape set (k=20,
75072-logit shards, a padded last shard) and the descending-capture case
(graphs captured largest batch first on a poisoned pool, smallest replayed
first).
"""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
topk_topp = pytest.importorskip("vllm.v1.sample.ops.topk_topp_sampler")
gumbel = pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")

pytestmark = pytest.mark.gpu

VOCAB = 150144  # Flint vocabulary; TP2 shards are 75072 logits


def _states(rows, temperature, top_k, top_p, seed=0):
    """SamplingStates-like per-slot tensors; row r uses slot r."""

    def full(value, dtype):
        return SimpleNamespace(gpu=torch.full((rows,), value, dtype=dtype, device="cuda"))

    seeds = torch.arange(rows, dtype=torch.int64, device="cuda") * 7919 + seed
    return SimpleNamespace(
        temperature=full(temperature, torch.float32),
        top_k=full(top_k, torch.int32),
        top_p=full(1.0 if top_p is None else top_p, torch.float32),
        seeds=SimpleNamespace(gpu=seeds),
    )


def _rows(rows, step=0):
    idx = torch.arange(rows, dtype=torch.int32, device="cuda")
    pos = torch.arange(rows, dtype=torch.int64, device="cuda") * 31 + step
    return idx, pos


def _gathered_wire(candidates, logits, tp_size):
    shard = logits.shape[1] // tp_size
    wires = [
        candidates.local_topk_candidates(
            logits[:, rank * shard : (rank + 1) * shard],
            vocab_start=rank * shard,
            num_valid=shard,
        )
        for rank in range(tp_size)
    ]
    assert all(wire is not None for wire in wires)
    return torch.cat(wires, dim=0)


def _reference(logits, states, idx, pos):
    """The V2 Sampler for an admitted batch (no fused sampler)."""
    x = logits.float().clone()
    gumbel.apply_temperature(x, idx, states.temperature.gpu)
    top_p = states.top_p.gpu[idx]
    masked = topk_topp.apply_top_k_top_p(
        x,
        states.top_k.gpu[idx],
        top_p if bool((top_p < 1.0).any()) else None,
    )
    sampled = gumbel.gumbel_sample(
        masked,
        idx,
        states.temperature.gpu,
        states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
    )
    return sampled, masked


def _sample(candidates, wire, states, idx, pos, tp_size, vocab=VOCAB):
    return candidates.sample_topk_candidates(
        wire, states, idx, pos, tp_size=tp_size, vocab_size=vocab
    )


def _logits(rows, kind, seed, vocab=VOCAB):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, vocab, device="cuda", generator=gen) * 2.5
    if kind == "peaked":
        hot = torch.randint(0, vocab, (rows, 4), device="cuda", generator=gen)
        x.scatter_add_(1, hot, torch.full((rows, 4), 6.0, device="cuda"))
    elif kind == "ties":
        x = (x * 16).round() / 16
    return x.half()


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("cols", [75072, 37536, 1000, 131072, 150144])
@pytest.mark.parametrize("vocab_start", [0, 75072])
@torch.inference_mode()
def test_local_top32_matches_topk(sampler_gpu, rows, cols, vocab_start):
    _, candidates = sampler_gpu
    torch.manual_seed(cols + rows)
    full = (torch.randn(rows, cols + 3, device="cuda") * 3).half()
    # An odd row stride with two rows exercises the unaligned scalar loads.
    logits = full[:, :cols]
    num_valid = cols - 5
    wire = candidates.local_topk_candidates(
        logits, vocab_start=vocab_start, num_valid=num_valid
    )
    assert wire is not None and wire.shape == (rows, 64)
    expected = torch.topk(logits[:, :num_valid].float(), 32, dim=-1).values
    values = wire[:, :32]
    ids = wire[:, 32:].long() - vocab_start
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    assert bool(((ids >= 0) & (ids < num_valid)).all())
    torch.testing.assert_close(logits.float().gather(1, ids), values, rtol=0, atol=0)
    for row in range(rows):
        assert ids[row].unique().numel() == 32


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize(
    "temperature,top_k,top_p,kind",
    [
        (1.0, 20, 0.95, "flat"),
        (1.0, 20, 0.95, "peaked"),
        (0.6, 20, 0.8, "peaked"),
        (1.3, 5, None, "flat"),
        (1.0, 1, 0.95, "flat"),
        (1.0, 20, 0.95, "ties"),
    ],
)
@torch.inference_mode()
def test_same_token_as_v2_sampler(
    sampler_gpu, tp_size, rows, temperature, top_k, top_p, kind
):
    """Same seed and position -> same token as the V2 Sampler."""
    _, candidates = sampler_gpu
    trials = 64
    matches = 0
    for trial in range(trials):
        logits = _logits(rows, kind, seed=1000 * trial + rows)
        states = _states(rows, temperature, top_k, top_p, seed=trial)
        idx, pos = _rows(rows, step=trial)
        wire = _gathered_wire(candidates, logits, tp_size)
        sampled = _sample(candidates, wire, states, idx, pos, tp_size)
        expected, masked = _reference(logits, states, idx, pos)
        assert sampled is not None and sampled.dtype == torch.int64
        kept = masked.gather(1, sampled.unsqueeze(1))
        assert bool(torch.isfinite(kept).all()), "sampled a masked token"
        matches += int(torch.equal(sampled, expected))
    # Mismatches need an FP32 rounding tie in a cumulative probability (top-p
    # boundary); ties beyond the 12 spare candidates of a rank are rarer.
    assert matches >= trials - (2 if kind == "ties" else 1)


@torch.inference_mode()
def test_distribution_chi_square(sampler_gpu):
    """Draw frequencies over positions follow the masked softmax."""
    _, candidates = sampler_gpu
    gen = torch.Generator(device="cuda").manual_seed(7)
    logits = (torch.randn(1, VOCAB, device="cuda", generator=gen) * 1.2).half()
    states = _states(1, 1.0, 20, 0.95, seed=123)
    wire = _gathered_wire(candidates, logits, 2)
    idx, pos = _rows(1)
    _, masked = _reference(logits, states, idx, pos)
    keep = torch.isfinite(masked[0]).nonzero().flatten()
    probs = torch.softmax(masked[0, keep].double(), dim=0)
    draws = 6000
    counts = torch.zeros(VOCAB, dtype=torch.float64, device="cuda")
    for step in range(draws):
        _, pos = _rows(1, step=step)
        token = _sample(candidates, wire, states, idx, pos, 2)
        counts[token] += 1
    assert counts.sum().item() == draws
    assert counts[keep].sum().item() == draws, "sampled outside the kept set"
    expected = probs * draws
    big = expected >= 5
    observed = counts[keep][big]
    chi2 = (((observed - expected[big]) ** 2) / expected[big]).sum().item()
    dof = int(big.sum().item()) - 1
    assert dof >= 5
    assert chi2 < dof + 6 * math.sqrt(2 * dof) + 10, (chi2, dof)


@pytest.mark.parametrize("ties_on_rank", [0, 40])
@torch.inference_mode()
def test_tie_overflow_is_counted(sampler_gpu, ties_on_rank):
    """Rows whose k-th value ties past a rank's 32 candidates are counted."""
    device, candidates = sampler_gpu
    logits = _logits(1, "flat", seed=5).float()
    if ties_on_rank:
        logits[0, 100 : 100 + ties_on_rank] = 20.0
    logits = logits.half()
    states = _states(1, 1.0, 20, 0.95)
    idx, pos = _rows(1)
    before = candidates.overflow_count(device)
    sampled = _sample(
        candidates, _gathered_wire(candidates, logits, 2), states, idx, pos, 2
    )
    assert sampled is not None
    after = candidates.overflow_count(device)
    assert after - before == (1 if ties_on_rank else 0)
    if ties_on_rank:
        assert 100 <= int(sampled.item()) < 100 + ties_on_rank


# ----------------------------------------------------------- Flint TP2 shapes


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("org_vocab", [VOCAB, 150000])
@torch.inference_mode()
def test_flint_tp2_k20_shards(sampler_gpu, rows, org_vocab):
    """TP2 as ParallelLMHead shards it: padded vocab split in two equal
    shards, the last one holding fewer valid logits when the vocabulary is
    not a multiple of 64 (columns past num_valid are padding)."""
    _, candidates = sampler_gpu
    padded = -(-org_vocab // 64) * 64
    per_rank = padded // 2
    full = _logits(rows, "peaked", seed=rows + org_vocab, vocab=padded)
    full[:, org_vocab:] = 60000.0  # padding must never be selected
    wires = []
    for rank in range(2):
        start = rank * per_rank
        num_valid = min(org_vocab - start, per_rank)
        wire = candidates.local_topk_candidates(
            full[:, start : start + per_rank], vocab_start=start, num_valid=num_valid
        )
        assert wire is not None
        wires.append(wire)
    wire = torch.cat(wires, dim=0)
    logits = full[:, :org_vocab]
    matches = 0
    for trial in range(16):
        states = _states(rows, 1.0, 20, 0.95, seed=trial)
        idx, pos = _rows(rows, step=trial)
        sampled = _sample(candidates, wire, states, idx, pos, 2, vocab=org_vocab)
        expected, _ = _reference(logits, states, idx, pos)
        assert bool((sampled < org_vocab).all())
        matches += int(torch.equal(sampled, expected))
    assert matches >= 15  # as above: an FP32 rounding tie may flip one draw


# ------------------------------------------------ descending-capture pattern


def _dirty_graph_pool(device, pool, stream):
    """Fill a graph pool with garbage before the real captures: tensors
    allocated in a throwaway capture on the pool are filled by one replay and
    freed, so later captures on the pool reuse poisoned memory."""
    poison = torch.cuda.CUDAGraph()
    with torch.cuda.graph(poison, pool=pool, stream=stream):
        blocks = [torch.empty(16 << 20, dtype=torch.int32, device=device)]
        blocks += [
            torch.empty(1 << 17, dtype=torch.int32, device=device) for _ in range(64)
        ]
        for block in blocks:
            block.fill_(0x7FFFFFFF)
    poison.replay()
    torch.cuda.synchronize(device)
    del blocks, block
    return poison


@torch.inference_mode()
def test_descending_capture_regression(sampler_gpu):
    """Black box: TP2 candidate sampling captured at batches 8, 4, 2, 1 on a
    fresh stream and a shared, poisoned graph pool, with no eager sampler
    call first; then batch 1 replays before any larger graph. Each replay
    must equal an eager call on the same inputs, and capture must not create
    the overflow counter (or any other per-device state) lazily: it exists
    from prepare() and keeps its storage.
    """
    device, candidates = sampler_gpu
    monitor = candidates._overflow_monitor(device)
    assert monitor is not None, "prepare() must create the counter"
    counter_ptr = monitor.counter.data_ptr()
    monitors_before = dict(candidates._OVERFLOW_MONITORS)

    rows = 8
    shard = VOCAB // 2
    logits = torch.empty(rows, VOCAB, dtype=torch.float16, device=device)
    states = _states(rows, 1.0, 20, 0.95)
    idx, pos = _rows(rows)
    outputs = {}

    def run(batch):
        wire = torch.cat(
            [
                candidates.local_topk_candidates(
                    logits[:batch, r * shard : (r + 1) * shard],
                    vocab_start=r * shard,
                    num_valid=shard,
                )
                for r in range(2)
            ],
            dim=0,
        )
        return _sample(candidates, wire, states, idx[:batch], pos[:batch], 2)

    logits.copy_(_logits(rows, "peaked", seed=11))
    run(1)  # compile the Triton kernel before capture
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    with torch.cuda.stream(stream):
        poison = _dirty_graph_pool(device, pool, stream)
        for batch in (8, 4, 2, 1):
            graphs[batch] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[batch], pool=pool, stream=stream):
                outputs[batch] = run(batch)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    del poison

    assert candidates._OVERFLOW_MONITORS == monitors_before
    assert candidates._overflow_monitor(device).counter.data_ptr() == counter_ptr

    for step, batch in enumerate((1, 1, 2, 4, 8)):
        logits.copy_(_logits(rows, "peaked" if step % 2 else "flat", seed=20 + step))
        pos.add_(1)
        graphs[batch].replay()
        torch.cuda.synchronize(device)
        replayed = outputs[batch].clone()
        eager = run(batch)
        assert torch.equal(replayed, eager), (batch, replayed, eager)
        assert bool(((replayed >= 0) & (replayed < VOCAB)).all())
