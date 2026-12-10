# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 Triton QSA select (qwen4_sm70/qsa_select_triton.py) on an
SM70 GPU, at Qwen4 sizes (budget 2048 tokens in blocks of 4):

- decode rows and a prefill chunk below and above the budget, against
  ``qsa_torch.qsa_select_ref``: rows within the budget match exactly, the
  others differ only among blocks of equal score;
- rows of 128K and 1M-token contexts, exactly as a (score desc, block asc)
  oracle;
- captured in a CUDA graph and replayed on new inputs;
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

pytestmark = pytest.mark.gpu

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
