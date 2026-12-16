# SPDX-License-Identifier: Apache-2.0
"""Cases for the Qwen4 QSA op tests (CPU, interpreted and GPU).

``make_case`` builds a batch of requests, each with a context length and a
number of query rows (its last positions), and fills paged caches whose
pages are shuffled across requests. Pages no request owns hold NaN, so a
kernel that reads outside a row's keys fails the comparison.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

QWEN4 = dict(Hq=16, Hkv=2, D=256, Hi=4, Di=128, R=4, token_topk=2048)
SMALL = dict(Hq=4, Hkv=2, D=64, Hi=4, Di=32, R=4, token_topk=32)


def _paged(lengths, page_size, row_shape, dtype, device, gen):
    """Paged cache holding lengths[r] random elements per request."""
    pages = [(n + page_size - 1) // page_size for n in lengths]
    total = sum(pages) + 2
    order = torch.randperm(total, generator=gen)
    cache = torch.full((total, page_size, *row_shape), float("nan"), dtype=torch.float32)
    table = torch.zeros((len(lengths), max(max(pages), 1)), dtype=torch.int32)
    used = 0
    for r, (n, p) in enumerate(zip(lengths, pages)):
        ids = order[used : used + p]
        used += p
        table[r, :p] = ids.to(torch.int32)
        for j in range(n):
            cache[ids[j // page_size], j % page_size] = torch.randn(row_shape, generator=gen)
    return cache.to(dtype).to(device), table.to(device)


def make_case(requests, *, dims=SMALL, page_size=16, dtype=torch.float16, device="cpu", seed=0):
    """requests: list of (context_len, query_rows)."""
    gen = torch.Generator().manual_seed(seed)
    d = SimpleNamespace(**dims)
    lengths = [ctx for ctx, _ in requests]
    blocks = [ctx // d.R for ctx in lengths]
    reqs, positions = [], []
    for r, (ctx, rows) in enumerate(requests):
        reqs += [r] * rows
        positions += list(range(ctx - rows, ctx))
    T = len(positions)
    # K and V share pages: views of one [pages, page_size, 2, Hkv, D] cache.
    kv, table = _paged(lengths, page_size, (2, d.Hkv, d.D), dtype, device, gen)
    k_cache, v_cache = kv[:, :, 0], kv[:, :, 1]
    # The pooled cache shares the table layout: block j of request r lives at
    # element j of the request's pooled pages.
    pooled = torch.full((k_cache.shape[0], page_size, d.Di), float("nan"))
    for r in range(len(requests)):
        for j in range(blocks[r]):
            pooled[int(table[r, j // page_size]), j % page_size] = torch.randn(d.Di, generator=gen)
    pos = torch.tensor(positions, dtype=torch.int64)
    visible = ((pos + 1) // d.R).to(torch.int32)
    to = dict(device=device)
    return SimpleNamespace(
        dims=d,
        T=T,
        q=torch.randn(T, d.Hq, d.D, generator=gen).to(dtype).to(**to),
        gate=(2 * torch.randn(T, d.Hq, d.D, generator=gen)).to(dtype).to(**to),
        iq=(torch.randn(T, d.Hi, d.Di, generator=gen) / d.Di**0.25).to(dtype).to(**to),
        k_cache=k_cache,
        v_cache=v_cache,
        pooled=(pooled / d.Di**0.25).to(dtype).to(**to),
        table=table,
        token_to_req=torch.tensor(reqs, dtype=torch.int32, **to),
        positions=pos.to(**to),
        visible=visible.to(**to),
        width=max(int(visible.max()) if T else 0, 1),
        scale=d.D**-0.5,
    )


def entry_sets(packed):
    """Per row, the sorted valid entries of packed[t, :-1]."""
    out = []
    for row in packed.cpu():
        idx = row[:-1]
        out.append(sorted(idx[idx >= 0].tolist()))
    return out


# Batches: prefill chunks (several rows of one request, rows of two
# requests in one 16-row score tile), decode (one or two rows per request), contexts
# below and above the block budget, and rows with no complete block.
SMALL_BATCHES = {
    "prefill-short": [(23, 23)],
    "prefill-over-budget": [(150, 40)],
    "mixed": [(70, 9), (3, 3), (200, 1), (41, 20)],
    "decode": [(5, 1), (33, 1), (130, 1), (257, 1), (64, 1)],
    "mtp-decode": [(130, 2), (9, 2), (257, 2)],
}


def assert_same_selection(got, want, scores, positions, R):
    """Same count, same tail, and picked blocks with the same scores: blocks
    of equal score (often 0, when every head's dot is negative) are
    interchangeable."""
    assert got.shape == want.shape and torch.equal(got[:, -1], want[:, -1])
    scores, positions = scores.cpu(), positions.cpu()
    for t, (g, w) in enumerate(zip(entry_sets(got), entry_sets(want))):
        tail_start = (int(positions[t]) + 1) // R * R
        assert [i for i in g if i >= tail_start] == [i for i in w if i >= tail_start]
        picked = [sorted(scores[t, [i // R for i in s if i < tail_start and i % R == 0]].tolist()) for s in (g, w)]
        assert picked[0] == picked[1]
        assert all(i // R * R in g for i in g) and len(set(g)) == len(g)
