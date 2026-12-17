# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA kernels (qwen4_sm70/qsa_triton.py) on an SM70 GPU, against the
torch references (qsa_torch.py) on the same GPU.

- the small cases of _qwen4_qsa.py: scores within 1e-5, also with a
  width far past every visible block; attention with 1, 2 and 4 KV splits;
- 16 query heads on 2 KV heads of dim 256 with one empty row;
- Qwen4 sizes: 16 query and 2 KV heads of dim 256, 4 indexer heads of dim
  128, budget 2048 tokens in blocks of 4; a prefill chunk past the budget
  and decode batches (1 or 2 rows per request) with contexts up to 24K tokens;
- scores within 1e-4 relative, selections that differ only among blocks
  of equal score, attention within 2e-3 of the reference;
- select and attention captured in a CUDA graph and replayed on new inputs.

    pytest -m gpu sm70/tests/ops/test_qwen4_qsa_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases

pytestmark = pytest.mark.gpu

QWEN4_BATCHES = {
    "prefill-chunk": [(6000, 256)],
    "decode": [(24000, 1), (9000, 1), (2100, 1), (300, 1), (16384, 1), (5, 1)],
    "mtp-decode": [(24000, 2), (9000, 2), (300, 2), (16384, 2)],
    "mixed": [(4100, 64), (12000, 1), (40, 40)],
}


@pytest.fixture
def mods(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )
    ref = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_torch")
    tri = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_triton")
    return ref, tri


def _check(ref, tri, c):
    d = c.dims
    want_s = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    got_s = tri.qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    torch.testing.assert_close(got_s, want_s, rtol=1e-4, atol=1e-4)
    want_p = ref.qsa_select_ref(want_s, c.visible, c.positions, d.token_topk, d.R)
    got_p = tri.qsa_select(want_s, c.visible, c.positions, d.token_topk, d.R)
    cases.assert_same_selection(got_p, want_p, want_s, c.positions, d.R)
    args = (c.q, c.k_cache, c.v_cache, got_p, c.table, c.token_to_req, c.gate, c.scale)
    want = ref.qsa_sparse_attention_ref(*args)
    got = tri.qsa_sparse_attention(*args)
    assert not got.isnan().any()
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_small_cases(mods, batch):
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    _check(*mods, c)


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_small_index_scores(mods, batch):
    ref, tri = mods
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    want = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    got = tri.qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_small_index_scores_wide_table(mods, batch):
    """A width far past every visible block (the whole block table, as in a
    CUDA graph): the extra columns are -inf, the rest unchanged."""
    ref, tri = mods
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    width = c.width + 200
    want = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    got = tri.qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
@pytest.mark.parametrize("tile", [(1, 16, 4), (1, 128, 8), (4, 64, 8), (4, 32, 8), (16, 32, 4)])
def test_small_index_scores_tiles(mods, batch, tile):
    """Every tile gives the reference scores, with rows of several requests
    in one program and tiles that end past the last row."""
    ref, tri = mods
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    width = c.width + 70
    args = (c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    want = ref.qsa_index_scores_ref(*args)
    got = tri.qsa_index_scores(*args, tile=tile)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_small_index_scores_skip_empty_keeps_visible(mods, batch):
    """With fill_empty False each row's visible blocks get the same scores;
    the select that asks for it reads nothing else."""
    _, tri = mods
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    width = c.width + 3 * tri.SCORE_BLOCKS
    args = (c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    want = tri.qsa_index_scores(*args)
    got = tri.qsa_index_scores(*args, fill_empty=False)
    for t, vis in enumerate(c.visible.tolist()):
        assert torch.equal(got[t, :vis], want[t, :vis])


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
@pytest.mark.parametrize("splits", [1, 2, 4])
def test_small_sparse_attention_splits(mods, monkeypatch, batch, splits):
    ref, tri = mods
    c = cases.make_case(cases.SMALL_BATCHES[batch], device="cuda")
    d = c.dims
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, d.token_topk, d.R)
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = ref.qsa_sparse_attention_ref(*args)
    monkeypatch.setattr(tri, "split_count", lambda *a: splits)
    got = tri.qsa_sparse_attention(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


def test_sparse_attention_qwen4_heads_empty_row(mods):
    """16 query heads on 2 KV heads, head dim 256, one empty row."""
    ref, tri = mods
    c = cases.make_case([(40, 2), (9, 1)], dims={**cases.QWEN4, "token_topk": 16}, device="cuda")
    d = c.dims
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, d.token_topk, d.R)
    packed[-1, :] = -1
    packed[-1, -1] = 0
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = ref.qsa_sparse_attention_ref(*args)
    got = tri.qsa_sparse_attention(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)
    assert (got[-1] == 0).all()


@pytest.mark.parametrize("batch", sorted(QWEN4_BATCHES))
def test_qwen4_sizes(mods, batch):
    c = cases.make_case(QWEN4_BATCHES[batch], dims=cases.QWEN4, page_size=64, device="cuda")
    _check(*mods, c)


def test_split_kv_matches_unsplit(mods, monkeypatch):
    ref, tri = mods
    c = cases.make_case(QWEN4_BATCHES["decode"], dims=cases.QWEN4, page_size=64, device="cuda")
    s = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    p = tri.qsa_select(s, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    args = (c.q, c.k_cache, c.v_cache, p, c.table, c.token_to_req, c.gate, c.scale)
    split = tri.qsa_sparse_attention(*args)
    assert tri.split_count(c.T, c.dims.Hkv, p.shape[1] - 1, 80) > 1
    monkeypatch.setattr(tri, "split_count", lambda *a: 1)
    torch.testing.assert_close(tri.qsa_sparse_attention(*args).float(), split.float(), rtol=0, atol=2e-3)


def test_cuda_graph_replay(mods):
    """Scores, select and attention captured once, replayed on new inputs."""
    ref, tri = mods
    d = cases.QWEN4
    a = cases.make_case(QWEN4_BATCHES["decode"], dims=d, page_size=64, device="cuda", seed=3)
    b = cases.make_case(QWEN4_BATCHES["decode"], dims=d, page_size=64, device="cuda", seed=4)
    width = max(a.width, b.width)
    static = {k: getattr(a, k).clone() for k in ("iq", "pooled", "q", "k_cache", "v_cache", "gate", "visible", "positions", "table")}

    def step():
        s = tri.qsa_index_scores(static["iq"], static["pooled"], static["table"], a.token_to_req, static["visible"], width)
        p = tri.qsa_select(s, static["visible"], static["positions"], d["token_topk"], d["R"])
        return tri.qsa_sparse_attention(
            static["q"], static["k_cache"], static["v_cache"], p, static["table"], a.token_to_req, static["gate"], a.scale
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    for k in static:
        static[k].copy_(getattr(b, k))
    graph.replay()
    torch.cuda.synchronize()
    s = ref.qsa_index_scores_ref(b.iq, b.pooled, b.table, b.token_to_req, b.visible, width)
    p = ref.qsa_select_ref(s, b.visible, b.positions, d["token_topk"], d["R"])
    want = ref.qsa_sparse_attention_ref(b.q, b.k_cache, b.v_cache, p, b.table, b.token_to_req, b.gate, b.scale)
    torch.testing.assert_close(out.float(), want.float(), rtol=0, atol=2e-3)
