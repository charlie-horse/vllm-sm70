# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 Triton QSA select (qwen4_sm70/qsa_select_triton.py) on an
SM70 GPU, at Qwen4 sizes (budget 2048 tokens in blocks of 4):

- decode rows and a prefill chunk below and above the budget, against
  ``qsa_torch.qsa_select_ref``: rows within the budget match exactly, the
  others differ only among blocks of equal score;
- rows of 128K and 1M-token contexts, exactly as a (score desc, block asc)
  oracle;
- captured in a CUDA graph and replayed on new inputs;
- small rows (budget 32 or 16 tokens): below and above the budget, ties
  and padding rows against the reference; a _qwen4_qsa.py case; rows of
  several piece passes (ROW_BLOCKS cut to 16 or 32) and one-program rows
  exactly as the oracle;
- timed against the batched torch select; the time is printed.

    pytest -m gpu -s sm70/tests/ops/test_qwen4_qsa_select_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases

pytestmark = [pytest.mark.gpu, pytest.mark.exclusive]

TOPK, R = 2048, 4
# 16384-token rows over 1088-token pages: 16 pages of 272 blocks.
WIDTH = 16 * 1088 // R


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
    sel = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_select_triton")
    return ref, tri, sel


def _rows(positions, seed, levels=None, width=WIDTH):
    g = torch.Generator().manual_seed(seed)
    pos = torch.tensor(positions, dtype=torch.int64)
    vis = ((pos + 1) // R).to(torch.int32)
    s = torch.rand(len(positions), width, generator=g) * 4
    if levels:
        s = (s * levels / 4).floor()
    s = torch.where(
        torch.arange(width)[None, :] < vis[:, None].long(), s, float("-inf")
    )
    return s.cuda(), vis.cuda(), pos.cuda()


DECODE = [16383, 8191, 2047, 2048, 2051, 300, 0]


@pytest.mark.parametrize("levels", [None, 5])
@pytest.mark.parametrize(
    "positions", [DECODE, list(range(7900, 8192))], ids=["decode", "prefill"]
)
def test_matches_reference(mods, positions, levels):
    ref, _, sel = mods
    scores, vis, pos = _rows(positions, 0, levels)
    got = sel.qsa_select(scores, vis, pos, TOPK, R)
    want = ref.qsa_select_ref(scores, vis, pos, TOPK, R)
    cases.assert_same_selection(got, want, scores, pos, R)
    for t in range(len(positions)):
        if int(vis[t]) <= TOPK // R:
            assert torch.equal(got[t], want[t])


def _oracle(scores, vis, pos):
    """Top blocks by (score desc, block asc), in block order, then the tail."""
    K = TOPK // R
    order = torch.sort(-scores, dim=1, stable=True).indices
    out = torch.full((len(pos), TOPK + R), -1, dtype=torch.int32)
    for t in range(len(pos)):
        n = min(int(vis[t]), K)
        blocks = order[t, :n].sort().values.cpu()
        p = int(pos[t])
        row = (blocks[:, None] * R + torch.arange(R)).flatten().tolist()
        row += list(range((p + 1) // R * R, p + 1))
        out[t, : len(row)] = torch.tensor(row, dtype=torch.int32)
        out[t, -1] = len(row)
    return out


# 128K and 1M-token rows over 1088-token pages.
@pytest.mark.parametrize("pages", [121, 964])
@pytest.mark.parametrize("levels", [None, 5])
def test_wide_rows_match_oracle(mods, pages, levels):
    _, _, sel = mods
    width = pages * 1088 // R
    top = width * R - 1
    positions = [top, top - 5000, 131071, 40000, 2047, 3]
    scores, vis, pos = _rows(positions, 4, levels, width)
    got = sel.qsa_select(scores, vis, pos, TOPK, R)
    assert torch.equal(got.cpu(), _oracle(scores, vis, pos))


def test_cuda_graph_replay(mods):
    ref, _, sel = mods
    a = _rows(DECODE, 1)
    b = _rows(DECODE[::-1], 2)
    static = [x.clone() for x in a]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        sel.qsa_select(*static, TOPK, R)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sel.qsa_select(*static, TOPK, R)
    for x, y in zip(static, b):
        x.copy_(y)
    graph.replay()
    torch.cuda.synchronize()
    want = ref.qsa_select_ref(*b, TOPK, R)
    cases.assert_same_selection(out, want, b[0], b[2], R)


def _time_us(fn, reps=200):
    for _ in range(10):
        fn()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / reps


@pytest.mark.parametrize("pages", [16, 121, 964])
@pytest.mark.parametrize("rows", [1, 4])
def test_time_against_torch_select(mods, rows, pages):
    _, tri, sel = mods
    width = pages * 1088 // R
    scores, vis, pos = _rows([width * R - 1] * rows, 3, width=width)
    fused = _time_us(lambda: sel.qsa_select(scores, vis, pos, TOPK, R))
    torch_us = _time_us(lambda: tri.qsa_select(scores, vis, pos, TOPK, R))
    print(
        f"\nqsa_select rows={rows} width={width}: triton {fused:.1f} us, "
        f"torch {torch_us:.1f} us"
    )
    assert fused < torch_us


# --- small rows ----------------------------------------------------------------


def _small_scores(T, width, visible, seed, levels=None):
    """Scores >= 0 up to each row's visible blocks, -inf after; ``levels``
    rounds them to that many values, so many blocks tie."""
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(T, width, generator=g) * 4
    if levels:
        s = (s * levels / 4).floor()
    cols = torch.arange(width)[None, :]
    return torch.where(cols < visible.cpu()[:, None].long(), s, float("-inf")).cuda()


def _small_rows(positions, R=4):
    pos = torch.tensor(positions, dtype=torch.int64)
    return pos.cuda(), ((pos + 1) // R).to(torch.int32).cuda()


def _small_oracle(scores, vis, pos, token_topk, R):
    """Packed rows with the top blocks by (score desc, block asc), in block
    order, then the tail, then -1, then the count."""
    K = token_topk // R
    scores, vis, pos = scores.cpu(), vis.cpu(), pos.cpu()
    out = torch.full((len(pos), token_topk + R), -1, dtype=torch.int32)
    for t in range(len(pos)):
        v, p = int(vis[t]), int(pos[t])
        order = sorted(range(v), key=lambda b: (-float(scores[t, b]), b))
        row = [b * R + r for b in sorted(order[:K]) for r in range(R)]
        row += list(range((p + 1) // R * R, p + 1))
        out[t, : len(row)] = torch.tensor(row, dtype=torch.int32)
        out[t, -1] = len(row)
    return out


@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize("seed", [0, 1])
def test_small_select_matches_reference(mods, levels, seed):
    ref, _, sel = mods
    # Budget 32 tokens = 8 blocks; rows below, at and above it, a padding row.
    pos, vis = _small_rows([0, 5, 31, 32, 34, 63, 130, 257, 258, 0])
    width = int(vis.max()) + 3
    scores = _small_scores(len(pos), width, vis, seed, levels)
    want = ref.qsa_select_ref(scores, vis, pos, 32, 4)
    got = sel.qsa_select(scores, vis, pos, 32, 4)
    assert got.dtype == torch.int32
    cases.assert_same_selection(got, want, scores, pos, 4)
    for t in range(len(pos)):
        n = int(got[t, -1])
        assert (got[t, :n] >= 0).all() and (got[t, n:-1] == -1).all()
        if int(vis[t]) <= 8:
            assert torch.equal(got[t], want[t])


def test_small_ties_take_lowest_blocks(mods):
    _, _, sel = mods
    pos, vis = _small_rows([63])
    scores = torch.zeros(1, 16, device="cuda")
    scores[0, 9] = 1.0
    got = sel.qsa_select(scores, vis, pos, 16, 4)
    assert cases.entry_sets(got)[0] == [*range(12), 36, 37, 38, 39]


def test_small_qsa_case_pipeline(mods):
    ref, _, sel = mods
    c = cases.make_case(cases.SMALL_BATCHES["mixed"], device="cuda")
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    want = ref.qsa_select_ref(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    got = sel.qsa_select(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    cases.assert_same_selection(got, want, scores, c.positions, c.dims.R)


@pytest.mark.parametrize("levels", [None, 2])
@pytest.mark.parametrize("pieces", [16, 32])
def test_small_wide_rows_match_oracle(mods, monkeypatch, levels, pieces):
    """Rows wider than ROW_BLOCKS go through several piece passes (16 blocks
    a piece, budget 4 blocks); the result is exactly the oracle's."""
    _, _, sel = mods
    monkeypatch.setattr(sel, "ROW_BLOCKS", pieces)
    monkeypatch.setattr(sel, "CHUNK", 16)
    pos, vis = _small_rows([1199, 1203, 70, 9, 0, 640])
    scores = _small_scores(len(pos), 301, vis, pieces, levels)
    got = sel.qsa_select(scores, vis, pos, 16, 4)
    assert torch.equal(got.cpu(), _small_oracle(scores, vis, pos, 16, 4))


def test_small_wide_rows_ignore_past_visible(mods, monkeypatch):
    """Scores past a row's visible blocks may be unwritten (qsa_index_scores
    with fill_empty False): large values there change nothing, through
    three piece levels with skipped pieces."""
    _, _, sel = mods
    monkeypatch.setattr(sel, "ROW_BLOCKS", 16)
    monkeypatch.setattr(sel, "CHUNK", 16)
    pos, vis = _small_rows([1199, 70, 9, 0, 130, 67])
    scores = _small_scores(len(pos), 301, vis, 3, levels=3)
    junk = torch.where(torch.isinf(scores), 1e30, scores)
    got = sel.qsa_select(junk, vis, pos, 16, 4)
    assert torch.equal(got.cpu(), _small_oracle(scores, vis, pos, 16, 4))


@pytest.mark.parametrize("seed", [0, 1])
def test_small_one_program_rows_match_oracle(mods, seed):
    _, _, sel = mods
    pos, vis = _small_rows([0, 5, 31, 34, 130, 258])
    scores = _small_scores(len(pos), 70, vis, seed, levels=3)
    got = sel.qsa_select(scores, vis, pos, 32, 4)
    assert torch.equal(got.cpu(), _small_oracle(scores, vis, pos, 32, 4))
