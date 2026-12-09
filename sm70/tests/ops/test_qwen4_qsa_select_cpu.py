# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 one-launch QSA select (qwen4_sm70/qsa_select_triton.py) on CPU:

- through Triton's interpreter against ``qsa_torch.qsa_select_ref``, in a
  child pytest with TRITON_INTERPRET=1 (test_interpreted_suite): rows below
  and above the budget, ties, padding rows; while a row fits the budget the
  output equals the reference exactly;
- rows wider than MAX_WIDTH take the batched torch select;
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
    assert passed and int(passed.group(1)) >= 6, summary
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


def test_wide_rows_take_torch_select(monkeypatch):
    sel = _sel()
    monkeypatch.setattr(sel, "MAX_WIDTH", 8)
    pos, vis = _rows([40, 3])
    scores = _scores(2, 10, vis, 0)
    got = sel.qsa_select(scores, vis, pos, 16, 4)
    want = _ref().qsa_select_ref(scores, vis, pos, 16, 4)
    cases.assert_same_selection(got, want, scores, pos, 4)


def test_kernel_compiles_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    args = {
        "scores_ptr": "*fp32", "vis_ptr": "*i32", "pos_ptr": "*i64", "out_ptr": "*i32",
        **dict.fromkeys(("stride_s", "stride_o", "width", "K", "S"), "i32"),
        "R": 4, "BLOCK_W": 8192, "BLOCK_S": 4096,
    }  # fmt: skip
    ptx = aot.compile_ptx(_sel()._select_kernel, args, num_warps=8)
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
