# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 Triton QSA select (qwen4_sm70/qsa_select_triton.py) on CPU:

- through Triton's interpreter against ``qsa_torch.qsa_select_ref``, in a
  child pytest with TRITON_INTERPRET=1 (test_interpreted_suite): rows below
  and above the budget, ties, padding rows; while a row fits the budget the
  output equals the reference exactly;
- rows wider than ROW_BLOCKS go through piece passes and match a
  (score desc, block asc) oracle exactly, as one-program rows do;
- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher unless VLLM_SM70_QWEN4_QSA_SELECT=0 or
  VLLM_SM70_QWEN4_QSA_INDEXER=0.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases
import _sm70_compile as aot


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

SWITCH = "VLLM_SM70_QWEN4_QSA_SELECT"
INDEXER_SWITCH = "VLLM_SM70_QWEN4_QSA_INDEXER"
INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(not INTERPRETED, reason="interpreted child run only")


@pytest.fixture(autouse=True)
def _stub_stable_libtorch(monkeypatch):
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )


def _sel():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_select_triton")


def _ref():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_torch")


def _scores(T, width, visible, seed, levels=None):
    """Scores >= 0 up to each row's visible blocks, -inf after; ``levels``
    rounds them to that many values, so many blocks tie."""
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(T, width, generator=g) * 4
    if levels:
        s = (s * levels / 4).floor()
    cols = torch.arange(width)[None, :]
    return torch.where(cols < visible[:, None].long(), s, float("-inf"))


def _rows(positions, R=4):
    pos = torch.tensor(positions, dtype=torch.int64)
    return pos, ((pos + 1) // R).to(torch.int32)


def test_interpreted_suite():
    """Run this module again with TRITON_INTERPRET=1 and require the
    interpreted cases to pass, none skipped."""
    if INTERPRETED:
        pytest.skip("this is the interpreted child run")
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider",
         "-m", "not gpu", "-k", "interp_"],
        env=env, capture_output=True, text=True, timeout=1800, check=False,
    )  # fmt: skip
    tail = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, tail
    summary = proc.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed.group(1)) >= 12, summary
    assert "skipped" not in summary, summary


@interpreted
@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize("seed", [0, 1])
def test_interp_select_matches_reference(levels, seed):
    # Budget 32 tokens = 8 blocks; rows below, at and above it, a padding row.
    pos, vis = _rows([0, 5, 31, 32, 34, 63, 130, 257, 258, 0])
    width = int(vis.max()) + 3
    scores = _scores(len(pos), width, vis, seed, levels)
    want = _ref().qsa_select_ref(scores, vis, pos, 32, 4)
    got = _sel().qsa_select(scores, vis, pos, 32, 4)
    assert got.dtype == torch.int32
    cases.assert_same_selection(got, want, scores, pos, 4)
    for t in range(len(pos)):
        n = int(got[t, -1])
        assert (got[t, :n] >= 0).all() and (got[t, n:-1] == -1).all()
        if int(vis[t]) <= 8:
            assert torch.equal(got[t], want[t])


@interpreted
def test_interp_ties_take_lowest_blocks():
    pos, vis = _rows([63])
    scores = torch.zeros(1, 16)
    scores[0, 9] = 1.0
    got = _sel().qsa_select(scores, vis, pos, 16, 4)
    assert cases.entry_sets(got)[0] == [*range(12), 36, 37, 38, 39]


@interpreted
def test_interp_qsa_case_pipeline():
    c = cases.make_case(cases.SMALL_BATCHES["mixed"])
    ref = _ref()
    scores = ref.qsa_index_scores_ref(
        c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width
    )
    want = ref.qsa_select_ref(
        scores, c.visible, c.positions, c.dims.token_topk, c.dims.R
    )
    got = _sel().qsa_select(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    cases.assert_same_selection(got, want, scores, c.positions, c.dims.R)


def _oracle(scores, vis, pos, token_topk, R):
    """Packed rows with the top blocks by (score desc, block asc), in block
    order, then the tail, then -1, then the count."""
    K = token_topk // R
    out = torch.full((len(pos), token_topk + R), -1, dtype=torch.int32)
    for t in range(len(pos)):
        v, p = int(vis[t]), int(pos[t])
        order = sorted(range(v), key=lambda b: (-float(scores[t, b]), b))
        row = [b * R + r for b in sorted(order[:K]) for r in range(R)]
        row += list(range((p + 1) // R * R, p + 1))
        out[t, : len(row)] = torch.tensor(row, dtype=torch.int32)
        out[t, -1] = len(row)
    return out


@interpreted
@pytest.mark.parametrize("levels", [None, 2])
@pytest.mark.parametrize("pieces", [16, 32])
def test_interp_wide_rows_match_oracle(monkeypatch, levels, pieces):
    """Rows wider than ROW_BLOCKS go through several piece passes (16 blocks
    a piece, budget 4 blocks); the result is exactly the oracle's."""
    sel = _sel()
    monkeypatch.setattr(sel, "ROW_BLOCKS", pieces)
    monkeypatch.setattr(sel, "CHUNK", 16)
    pos, vis = _rows([1199, 1203, 70, 9, 0, 640])
    scores = _scores(len(pos), 301, vis, pieces, levels)
    got = sel.qsa_select(scores, vis, pos, 16, 4)
    assert torch.equal(got, _oracle(scores, vis, pos, 16, 4))


@interpreted
def test_interp_wide_rows_ignore_past_visible(monkeypatch):
    """Scores past a row's visible blocks may be unwritten (qsa_index_scores
    with fill_empty False): large values there change nothing, through
    three piece levels with skipped pieces."""
    sel = _sel()
    monkeypatch.setattr(sel, "ROW_BLOCKS", 16)
    monkeypatch.setattr(sel, "CHUNK", 16)
    pos, vis = _rows([1199, 70, 9, 0, 130, 67])
    scores = _scores(len(pos), 301, vis, 3, levels=3)
    junk = torch.where(torch.isinf(scores), 1e30, scores)
    got = sel.qsa_select(junk, vis, pos, 16, 4)
    assert torch.equal(got, _oracle(scores, vis, pos, 16, 4))


@interpreted
@pytest.mark.parametrize("seed", [0, 1])
def test_interp_one_program_rows_match_oracle(seed):
    pos, vis = _rows([0, 5, 31, 34, 130, 258])
    scores = _scores(len(pos), 70, vis, seed, levels=3)
    got = _sel().qsa_select(scores, vis, pos, 32, 4)
    assert torch.equal(got, _oracle(scores, vis, pos, 32, 4))


def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    sel = _sel()
    common = {
        "scores_ptr": "*fp32", "key_ptr": "*i32", "idx_ptr": "*i32", "vis_ptr": "*i32",
        **dict.fromkeys(("stride_in", "width", "n_in", "K", "chunk"), "i32"),
    }  # fmt: skip
    piece = {
        **common, "key_out": "*i32", "idx_out": "*i32", "stride_out": "i32",
        "BLOCK": 4096, "BLOCK_K": 512,
    }  # fmt: skip
    final = {
        **common, "pos_ptr": "*i64", "out_ptr": "*i32", "stride_o": "i32", "S": "i32",
        "R": 4, "BLOCK": 8192, "BLOCK_S": 4096,
    }  # fmt: skip
    for kernel, args in ((sel._piece_kernel, piece), (sel._select_kernel, final)):
        for level in (0, 2):
            ptx = aot.compile_ptx(kernel, {**args, "LEVEL": level}, num_warps=8)
            assert ".target sm_70" in ptx
            assert aot.banned_in(ptx) == []


@pytest.mark.parametrize(
    "env, want",
    [({}, ["qsa_select"]), ({SWITCH: "0"}, []), ({INDEXER_SWITCH: "0"}, [])],
)
def test_register_honours_switches(monkeypatch, env, want):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(INDEXER_SWITCH, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = {}
    assert _sel().register(seen.__setitem__) == want
    if want:
        assert seen["qsa_select"] is _sel().qsa_select


def test_dispatcher_prefers_this_select(monkeypatch):
    ops = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(INDEXER_SWITCH, raising=False)
    monkeypatch.setattr(ops, "_kernels_loaded", False)
    monkeypatch.setattr(ops, "_KERNELS", {})
    ops._load_kernels()
    assert ops._KERNELS["qsa_select"] is _sel().qsa_select
