# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 one-launch QSA select (qwen4_sm70/qsa_select_triton.py) on an
SM70 GPU, at Qwen4 sizes (budget 2048 tokens in blocks of 4):

- decode rows and a prefill chunk below and above the budget, against
  ``qsa_torch.qsa_select_ref``: rows within the budget match exactly, the
  others differ only among blocks of equal score;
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


def _rows(positions, seed, levels=None):
    g = torch.Generator().manual_seed(seed)
    pos = torch.tensor(positions, dtype=torch.int64)
    vis = ((pos + 1) // R).to(torch.int32)
    s = torch.rand(len(positions), WIDTH, generator=g) * 4
    if levels:
        s = (s * levels / 4).floor()
    s = torch.where(
        torch.arange(WIDTH)[None, :] < vis[:, None].long(), s, float("-inf")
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


@pytest.mark.parametrize("rows", [1, 4])
def test_time_against_torch_select(mods, rows):
    _, tri, sel = mods
    scores, vis, pos = _rows([8191] * rows, 3)
    fused = _time_us(lambda: sel.qsa_select(scores, vis, pos, TOPK, R))
    torch_us = _time_us(lambda: tri.qsa_select(scores, vis, pos, TOPK, R))
    print(f"\nqsa_select rows={rows}: triton {fused:.1f} us, torch {torch_us:.1f} us")
    assert fused < torch_us
