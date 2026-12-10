# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen4 QSA, indexer and PLE reference ops
(vllm_sm70/models/qwen4_sm70/reference.py) on tiny shapes, CPU only.

Each reference is checked against a plain per-row loop, and QSA with a
budget that covers every token against ordinary causal attention.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from vllm_sm70.models.qwen4_sm70 import reference as ops

R = 4  # compress ratio


def _paged(dense_per_req, page_size, gen):
    """Paged cache with shuffled pages: (cache, block_table)."""
    num_reqs = len(dense_per_req)
    max_len = max(x.shape[0] for x in dense_per_req)
    pages_per_req = -(-max_len // page_size)
    total = num_reqs * pages_per_req
    perm = torch.randperm(total, generator=gen)
    tail = dense_per_req[0].shape[1:]
    cache = torch.zeros((total, page_size, *tail), dtype=dense_per_req[0].dtype)
    table = perm.view(num_reqs, pages_per_req).to(torch.int32)
    for r, x in enumerate(dense_per_req):
        for j in range(x.shape[0]):
            cache[table[r, j // page_size], j % page_size] = x[j]
    return cache, table


def _expected_tokens(scores_row, visible, pos, token_topk):
    n = min(visible, token_topk // R)
    order = sorted(range(visible), key=lambda b: -float(scores_row[b]))[:n]
    blocks = {b * R + o for b in order for o in range(R)}
    tail = set(range((pos + 1) // R * R, pos + 1))
    return blocks | tail


def test_select_matches_loop():
    gen = torch.Generator().manual_seed(0)
    positions = torch.tensor([0, 2, 3, 7, 13, 30, 31, 45])
    visible = ((positions + 1) // R).to(torch.int32)
    width = int(visible.max())
    scores = torch.randn(positions.numel(), width, generator=gen)
    cols = torch.arange(width)[None, :]
    scores = scores.masked_fill(cols >= visible[:, None], float("-inf"))
    token_topk = 16  # 4 blocks
    packed = ops.qsa_select_ref(scores, visible, positions, token_topk, R)
    assert packed.dtype == torch.int32
    assert packed.shape == (positions.numel(), token_topk + R - 1 + 1)
    for t in range(positions.numel()):
        want = _expected_tokens(
            scores[t], int(visible[t]), int(positions[t]), token_topk
        )
        row = packed[t, :-1].tolist()
        got = [x for x in row if x >= 0]
        assert len(got) == len(set(got))
        assert set(got) == want
        assert int(packed[t, -1]) == len(want)
        assert all(x == -1 for x in row[len(got) :])


def test_select_no_visible_blocks():
    positions = torch.tensor([0, 1, 2])
    visible = torch.zeros(3, dtype=torch.int32)
    scores = torch.empty(3, 0)
    packed = ops.qsa_select_ref(scores, visible, positions, 8, R)
    for t, p in enumerate(positions.tolist()):
        assert [x for x in packed[t, :-1].tolist() if x >= 0] == list(range(p + 1))
        assert int(packed[t, -1]) == p + 1


def test_index_scores_match_loop():
    gen = torch.Generator().manual_seed(1)
    hi, di, page = 4, 8, 2
    blocks = [torch.randn(5, di, generator=gen), torch.randn(3, di, generator=gen)]
    cache, table = _paged(blocks, page, gen)
    token_to_req = torch.tensor([0, 0, 1, 0, 1], dtype=torch.int32)
    visible = torch.tensor([5, 2, 3, 0, 1], dtype=torch.int32)
    q = torch.randn(5, hi, di, generator=gen)
    width = 6
    scores = ops.qsa_index_scores_ref(q, cache, table, token_to_req, visible, width)
    assert scores.shape == (5, width) and scores.dtype == torch.float32
    for t in range(5):
        keys = blocks[int(token_to_req[t])]
        for b in range(width):
            if b < int(visible[t]):
                want = sum(max(0.0, float(q[t, h] @ keys[b])) for h in range(hi))
                assert math.isclose(
                    float(scores[t, b]), want, rel_tol=1e-5, abs_tol=1e-5
                )
            else:
                assert scores[t, b] == float("-inf")


def _naive_attention(q, keys, values, tokens, gate, scale):
    """One row: q [Hq, D]; keys/values [L, Hkv, D]; tokens list."""
    hq = q.shape[0]
    group = hq // keys.shape[1]
    out = torch.zeros_like(q)
    if not tokens:
        return out
    idx = torch.tensor(sorted(tokens))
    for h in range(hq):
        k = keys[idx, h // group].double()
        v = values[idx, h // group].double()
        p = torch.softmax(scale * (k @ q[h].double()), 0)
        a = (p @ v).to(q.dtype)
        out[h] = (a.float() * torch.sigmoid(gate[h].float())).to(q.dtype)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_attention_matches_loop(dtype):
    gen = torch.Generator().manual_seed(2)
    hq, hkv, d, page = 4, 2, 16, 4
    lengths = [23, 9]
    keys = [torch.randn(n, hkv, d, generator=gen).to(dtype) for n in lengths]
    values = [torch.randn(n, hkv, d, generator=gen).to(dtype) for n in lengths]
    k_cache, table = _paged(keys, page, gen)
    v_cache = torch.zeros_like(k_cache)
    for r, v in enumerate(values):
        for j in range(v.shape[0]):
            v_cache[table[r, j // page], j % page] = v[j]
    token_to_req = torch.tensor([0, 0, 1, 0, 1], dtype=torch.int32)
    positions = torch.tensor([22, 5, 8, 0, 3])
    visible = ((positions + 1) // R).to(torch.int32)
    scores = torch.randn(5, int(visible.max()), generator=gen)
    scores = scores.masked_fill(
        torch.arange(scores.shape[1])[None, :] >= visible[:, None], float("-inf")
    )
    packed = ops.qsa_select_ref(scores, visible, positions, 8, R)
    q = torch.randn(5, hq, d, generator=gen).to(dtype)
    gate = torch.randn(5, hq, d, generator=gen).to(dtype)
    scale = d**-0.5
    out = ops.qsa_sparse_attention_ref(
        q, k_cache, v_cache, packed, table, token_to_req, gate, scale
    )
    assert out.dtype == dtype and out.shape == q.shape
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    for t in range(5):
        r = int(token_to_req[t])
        tokens = [x for x in packed[t, :-1].tolist() if x >= 0]
        want = _naive_attention(q[t], keys[r], values[r], tokens, gate[t], scale)
        torch.testing.assert_close(out[t].float(), want.float(), atol=tol, rtol=tol)


def test_full_budget_equals_causal_attention():
    """With a budget above the context, QSA is plain causal attention."""
    gen = torch.Generator().manual_seed(3)
    n, hq, hkv, d, page, di = 14, 4, 1, 8, 4, 8
    k = torch.randn(n, hkv, d, generator=gen)
    v = torch.randn(n, hkv, d, generator=gen)
    k_cache, table = _paged([k], page, gen)
    v_cache = torch.zeros_like(k_cache)
    for j in range(n):
        v_cache[table[0, j // page], j % page] = v[j]
    positions = torch.arange(n)
    token_to_req = torch.zeros(n, dtype=torch.int32)
    raw = torch.randn(n // R, R, di, generator=gen)
    pooled = ops.pool_block_keys(raw, torch.zeros(di), 1e-6)
    pooled_cache, pooled_table = _paged([pooled], 2, gen)
    visible = ((positions + 1) // R).to(torch.int32)
    q_idx = torch.randn(n, 2, di, generator=gen)
    scores = ops.qsa_index_scores_ref(
        q_idx, pooled_cache, pooled_table, token_to_req, visible, int(visible.max())
    )
    packed = ops.qsa_select_ref(scores, visible, positions, 64, R)
    q = torch.randn(n, hq, d, generator=gen)
    gate = torch.full((n, hq, d), 30.0)  # sigmoid ~ 1
    out = ops.qsa_sparse_attention_ref(
        q, k_cache, v_cache, packed, table, token_to_req, gate, d**-0.5
    )
    kk = k.repeat_interleave(hq // hkv, 1).transpose(0, 1)  # [Hq, n, d]
    vv = v.repeat_interleave(hq // hkv, 1).transpose(0, 1)
    logits = (q.transpose(0, 1) @ kk.transpose(1, 2)) * d**-0.5
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    want = torch.softmax(logits.masked_fill(~causal, float("-inf")), -1) @ vv
    torch.testing.assert_close(out, want.transpose(0, 1), atol=1e-5, rtol=1e-5)


def test_indexer_picks_the_matching_block():
    gen = torch.Generator().manual_seed(4)
    di, blocks = 8, 6
    raw = torch.randn(blocks, R, di, generator=gen) * 0.1
    target = torch.zeros(di)
    target[0] = 1.0
    raw[3] += target * 5  # block 3 points along the query
    pooled = ops.pool_block_keys(raw, torch.zeros(di), 1e-6)
    cache, table = _paged([pooled], 4, gen)
    q = target.view(1, 1, di).repeat(1, 2, 1)
    pos = torch.tensor([blocks * R + 1])
    visible = torch.tensor([blocks], dtype=torch.int32)
    scores = ops.qsa_index_scores_ref(
        q, cache, table, torch.zeros(1, dtype=torch.int32), visible, blocks
    )
    packed = ops.qsa_select_ref(scores, visible, pos, R, R)  # budget: one block
    got = [x for x in packed[0, :-1].tolist() if x >= 0]
    assert got == [12, 13, 14, 15, 24, 25]


def test_pool_block_keys_is_mean_then_gemma_rms():
    raw = torch.arange(2 * R * 3, dtype=torch.float32).view(2, R, 3)
    w = torch.tensor([0.0, 1.0, -0.5])
    mean = raw.mean(1)
    want = mean / torch.sqrt(mean.square().mean(-1, keepdim=True) + 1e-6) * (1 + w)
    torch.testing.assert_close(ops.pool_block_keys(raw, w, 1e-6), want)
    rope = lambda x, p: x + p[:, None]
    got = ops.pool_block_keys(raw, w, 1e-6, rope, torch.tensor([0.0, 4.0]))
    torch.testing.assert_close(got, want + torch.tensor([[0.0], [4.0]]))


def test_ple_gate_matches_formula():
    gen = torch.Generator().manual_seed(5)
    t, hc, h, eps = 3, 4, 16, 1e-6
    key = torch.randn(t, hc * h, generator=gen)
    hidden = torch.randn(t, hc * h, generator=gen)
    value = torch.randn(t, h, generator=gen)
    nk, nq, nc = (torch.randn(hc * h, generator=gen) * 0.1 for _ in range(3))
    gated, normed = ops.ple_gate_ref(key, value, hidden, nk, nq, nc, eps)

    def rms(x, w):
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + w)

    for s in range(hc):
        sl = slice(s * h, (s + 1) * h)
        d = (rms(key[:, sl], nk[sl]) * rms(hidden[:, sl], nq[sl])).sum(-1) / math.sqrt(
            h
        )
        g = torch.sigmoid(torch.sign(d) * torch.sqrt(d.abs().clamp_min(1e-6)))
        want_g = g[:, None] * value
        torch.testing.assert_close(gated[:, sl], want_g, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            normed[:, sl], rms(want_g, nc[sl]), atol=1e-4, rtol=1e-4
        )
    g16, n16 = ops.ple_gate_ref(
        key.half(), value.half(), hidden.half(), nk, nq, nc, eps
    )
    assert g16.dtype == n16.dtype == torch.float16
    torch.testing.assert_close(g16.float(), gated, atol=2e-2, rtol=2e-2)


def test_ple_short_conv_matches_conv1d_and_chunks():
    gen = torch.Generator().manual_seed(6)
    c, k, dil = 6, 4, 3
    span = (k - 1) * dil
    lengths = [11, 5]
    xs = [torch.randn(n, c, generator=gen) for n in lengths]
    w = torch.randn(c, k, generator=gen)

    def want(x):
        y = torch.nn.functional.conv1d(
            x.t()[None], w[:, None, :], padding=span, dilation=dil, groups=c
        )[0, :, : x.shape[0]].t()
        return torch.nn.functional.silu(y)

    x = torch.cat(xs)
    qsl = torch.tensor([0, 11, 16], dtype=torch.int32)
    state = torch.zeros(2, c, span)
    out = ops.ple_short_conv_ref(x, w, dil, qsl, state)
    torch.testing.assert_close(
        out, torch.cat([want(a) for a in xs]), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(state[0], xs[0][-span:].t())

    # The same request in two chunks, carrying the state, gives the same output.
    state = torch.zeros(1, c, span)
    first = ops.ple_short_conv_ref(xs[0][:7], w, dil, torch.tensor([0, 7]), state)
    second = ops.ple_short_conv_ref(xs[0][7:], w, dil, torch.tensor([0, 4]), state)
    torch.testing.assert_close(
        torch.cat([first, second]), want(xs[0]), atol=1e-5, rtol=1e-5
    )


def test_dispatch_uses_kernel_only_on_cuda_and_switch(monkeypatch):
    calls = []

    def kernel(*args):
        calls.append(args)
        return "kernel"

    with pytest.raises(ValueError):
        ops.register_kernel("nope", kernel)
    monkeypatch.setattr(ops, "_kernels_loaded", True)  # no qsa_triton here
    ops.register_kernel("qsa_select", kernel)
    try:
        args = (
            torch.zeros(1, 1),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.long),
            4,
            R,
        )
        assert ops.qsa_select(*args) != "kernel"  # CPU tensors: reference
        monkeypatch.setattr(ops, "_on_cuda", lambda t: True)
        assert ops.qsa_select(*args) == "kernel"
        monkeypatch.setenv("VLLM_SM70_QWEN4_KERNELS", "0")
        assert ops.qsa_select(*args) != "kernel"
    finally:
        ops.register_kernel("qsa_select", None)
    assert len(calls) == 1


def test_first_cuda_call_loads_qsa_triton_without_overriding(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("vllm_sm70.models.qwen4_sm70.qsa_triton")

    def register(add):
        add("qsa_select", lambda *a: "triton")
        add("qsa_index_scores", lambda *a: "triton")
        return ["qsa_select", "qsa_index_scores"]

    fake.register = register
    fake.INDEXER_SWITCH = "VLLM_SM70_QWEN4_QSA_INDEXER"
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    import vllm_sm70.models.qwen4_sm70 as pkg

    monkeypatch.setattr(pkg, "qsa_triton", fake, raising=False)
    monkeypatch.setattr(ops, "_kernels_loaded", False)
    monkeypatch.setattr(ops, "_KERNELS", {"qsa_select": lambda *a: "mine"})
    monkeypatch.setattr(ops, "_on_cuda", lambda t: True)
    x = torch.zeros(1)
    assert ops.qsa_select(x) == "mine"
    assert ops.qsa_index_scores(x) == "triton"
