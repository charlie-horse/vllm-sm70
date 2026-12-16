# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA ops on CPU: the torch references (qwen4_sm70/qsa_torch.py) and
the kernels of qwen4_sm70/qsa_triton.py.

- references: scores masked past a row's complete blocks; select keeps every
  causal token while the context fits the budget, else the top blocks plus
  the tail; attention over all causal tokens equals dense causal attention;
- the batched torch ``qsa_select`` against the reference (same sets up to
  blocks of equal score);
- ``reference.qsa_index_select`` in row chunks equals one scores + select;
- ``register`` and the kill switches VLLM_SM70_QWEN4_QSA_INDEXER and
  VLLM_SM70_QWEN4_QSA_ATTN;
- the Triton kernels through Triton's interpreter against the references,
  in a child pytest with TRITON_INTERPRET=1 (test_interpreted_suite);
- the Triton kernels compiled for sm_70 at Qwen4 sizes (no mma, no bf16).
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

INDEXER_SWITCH = "VLLM_SM70_QWEN4_QSA_INDEXER"
ATTN_SWITCH = "VLLM_SM70_QWEN4_QSA_ATTN"
INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(not INTERPRETED, reason="interpreted child run only")
BATCHES = pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))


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


def _ref():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_torch")


def _tri():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_triton")


def _case(batch, **kw):
    return cases.make_case(cases.SMALL_BATCHES[batch], **kw)


def _pipeline(c):
    ref = _ref()
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    return scores, packed


def _dense_keys(c, cache, t, n):
    """Elements 0..n-1 of row t's request, read page by page."""
    ps = cache.shape[1]
    req = int(c.token_to_req[t])
    return torch.stack([cache[int(c.table[req, j // ps]), j % ps] for j in range(n)])


# --- references -----------------------------------------------------------------


@BATCHES
@pytest.mark.parametrize("chunk", [1, 3, 1 << 20])
def test_index_select_in_row_chunks(batch, chunk, monkeypatch):
    ops = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    monkeypatch.setattr(ops, "SELECT_ROW_CHUNK", chunk)
    c = _case(batch)
    scores = ops.qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    want = ops.qsa_select(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    got = ops.qsa_index_select(
        c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.positions,
        c.width, c.dims.token_topk, c.dims.R,
    )  # fmt: skip
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "reads, skips, want", [(True, True, False), (False, True, None), (True, False, None)]
)
def test_index_select_skips_empty_only_for_a_visible_only_select(
    monkeypatch, reads, skips, want
):
    """fill_empty=False goes to the scores kernel only when the select reads
    visible blocks alone and the scores kernel takes the flag."""
    ops = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    seen = []

    def score(*args, **kw):
        seen.append(kw.get("fill_empty"))
        return torch.zeros(args[0].shape[0], args[-1])

    def select(scores, *rest):
        return torch.zeros(scores.shape[0], 2, dtype=torch.int32)

    if skips:
        score.skips_empty = True
    if reads:
        select.reads_visible_only = True
    kernels = {"qsa_index_scores": score, "qsa_select": select}
    monkeypatch.setattr(ops, "_pick", lambda name, ref, args: kernels[name])
    one = torch.zeros(3, dtype=torch.int32)
    ops.qsa_index_select(torch.zeros(3, 1, 1), None, None, one, one, one, 8, 4, 4)
    assert seen == [want]


@BATCHES
def test_scores_ref_masks_incomplete_blocks(batch):
    c = _case(batch)
    scores, _ = _pipeline(c)
    for t in range(c.T):
        vis = int(c.visible[t])
        assert torch.isinf(scores[t, vis:]).all() and (scores[t, vis:] < 0).all()
        if vis:
            k = _dense_keys(c, c.pooled, t, vis).float()
            want = (c.iq[t].float() @ k.T).relu().sum(0)
            torch.testing.assert_close(scores[t, :vis], want)


@BATCHES
def test_select_ref_layout(batch):
    c = _case(batch)
    scores, packed = _pipeline(c)
    d = c.dims
    budget = d.token_topk // d.R
    assert packed.shape == (c.T, d.token_topk + d.R)
    for t, got in enumerate(cases.entry_sets(packed)):
        pos, vis = int(c.positions[t]), int(c.visible[t])
        assert int(packed[t, -1]) == len(got)
        assert (packed[t, len(got) : -1] == -1).all()
        tail = list(range(vis * d.R, pos + 1))
        if vis <= budget:
            assert got == list(range(pos + 1))
        else:
            top = scores[t, :vis].topk(budget).indices.tolist()
            want = sorted(b * d.R + o for b in top for o in range(d.R)) + tail
            assert got == sorted(want)
            assert len(got) == d.token_topk + len(tail)


def test_select_ref_no_complete_block():
    ref = _ref()
    scores = torch.full((3, 1), float("-inf"))
    vis = torch.zeros(3, dtype=torch.int32)
    packed = ref.qsa_select_ref(scores, vis, torch.tensor([0, 1, 2]), 8, 4)
    assert packed[:, -1].tolist() == [1, 2, 3]
    assert cases.entry_sets(packed) == [[0], [0, 1], [0, 1, 2]]


@pytest.mark.parametrize("batch", ["prefill-short", "decode"])
def test_attention_ref_is_dense_causal(batch):
    c = _case(batch, dtype=torch.float32, dims={**cases.SMALL, "token_topk": 4096})
    _, packed = _pipeline(c)
    out = _ref().qsa_sparse_attention_ref(
        c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale
    )
    group = c.dims.Hq // c.dims.Hkv
    for t in range(c.T):
        n = int(c.positions[t]) + 1
        k = _dense_keys(c, c.k_cache, t, n).repeat_interleave(group, 1).transpose(0, 1)
        v = _dense_keys(c, c.v_cache, t, n).repeat_interleave(group, 1).transpose(0, 1)
        a = torch.nn.functional.scaled_dot_product_attention(
            c.q[t][:, None], k, v, scale=c.scale
        )[:, 0]
        torch.testing.assert_close(out[t], a * torch.sigmoid(c.gate[t]))


def test_attention_ref_empty_row_is_zero():
    c = _case("decode")
    packed = torch.full((c.T, 9), -1, dtype=torch.int32)
    packed[:, -1] = 0
    out = _ref().qsa_sparse_attention_ref(
        c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale
    )
    assert (out == 0).all()


# --- batched torch select -------------------------------------------------------


@BATCHES
@pytest.mark.parametrize("seed", [0, 1])
def test_batched_select_matches_ref(batch, seed):
    c = _case(batch, seed=seed)
    scores, want = _pipeline(c)
    got = _tri().qsa_select(scores, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    assert got.dtype == torch.int32
    cases.assert_same_selection(got, want, scores, c.positions, c.dims.R)
    for t in range(c.T):
        n = int(got[t, -1])
        assert (got[t, :n] >= 0).all() and (got[t, n:-1] == -1).all()


def test_batched_select_width_below_budget():
    """width < block budget: every visible block, whatever the scores."""
    scores = torch.tensor([[0.0, 5.0, float("-inf")], [1.0, 2.0, 3.0]])
    vis = torch.tensor([2, 3], dtype=torch.int32)
    pos = torch.tensor([9, 13])
    got = _tri().qsa_select(scores, vis, pos, 32, 4)
    assert cases.entry_sets(got) == [list(range(10)), list(range(14))]


# --- registration and kill switches ---------------------------------------------


@pytest.mark.parametrize(
    "env, want",
    [
        ({}, ["qsa_index_scores", "qsa_select", "qsa_sparse_attention", "qsa_sparse_attention_nvfp4", "qsa_kv_gather_nvfp4"]),
        ({INDEXER_SWITCH: "0"}, ["qsa_sparse_attention", "qsa_sparse_attention_nvfp4", "qsa_kv_gather_nvfp4"]),
        ({ATTN_SWITCH: "0"}, ["qsa_index_scores", "qsa_select"]),
        ({INDEXER_SWITCH: "0", ATTN_SWITCH: "0"}, []),
        ({INDEXER_SWITCH: "1", ATTN_SWITCH: "off"}, ["qsa_index_scores", "qsa_select", "qsa_sparse_attention", "qsa_sparse_attention_nvfp4", "qsa_kv_gather_nvfp4"]),
    ],
)
def test_register_honours_switches(monkeypatch, env, want):
    monkeypatch.delenv(INDEXER_SWITCH, raising=False)
    monkeypatch.delenv(ATTN_SWITCH, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    tri = _tri()
    seen = {}
    assert tri.register(lambda name, fn: seen.setdefault(name, fn)) == want
    assert list(seen) == want
    for name in want:
        assert seen[name] is getattr(tri, name)


def test_split_count_bounds():
    tri = _tri()
    assert tri.split_count(8192, 2, 2051, 80) == 1
    assert tri.split_count(1, 2, 2051, 80) == 16
    assert tri.split_count(1, 2, 100, 80) == 1
    for rows in range(1, 300, 7):
        s = tri.split_count(rows, 2, 2051, 80)
        assert s & (s - 1) == 0 and 1 <= s <= tri.MAX_SPLITS


@pytest.mark.parametrize(("env", "tiled"), [(None, True), ("1", True), ("0", False)])
def test_score_tile_honours_switch(monkeypatch, env, tiled):
    tri = _tri()
    if env is None:
        monkeypatch.delenv(tri.SCORE_TILE_SWITCH, raising=False)
    else:
        monkeypatch.setenv(tri.SCORE_TILE_SWITCH, env)
    legacy = (tri.SCORE_ROWS, tri.SCORE_BLOCKS, 4)
    most, tile = tri.SCORE_TILES[0]
    assert tri.score_tile(most) == (tile if tiled else legacy)
    assert tri.score_tile(tri.SCORE_TILES[-1][0] + 1) == legacy


# --- Triton kernels, interpreted ------------------------------------------------


def test_interpreted_suite():
    """Run this module again with TRITON_INTERPRET=1 (Triton reads it at
    import) and require the interpreted cases to pass, none skipped."""
    if INTERPRETED:
        pytest.skip("this is the interpreted child run")
    env = dict(os.environ, TRITON_INTERPRET="1")
    env.pop(INDEXER_SWITCH, None)
    env.pop(ATTN_SWITCH, None)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider",
         "-m", "not gpu", "-k", "interp_"],
        env=env, capture_output=True, text=True, timeout=3600, check=False,
    )  # fmt: skip
    tail = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, tail
    summary = proc.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed.group(1)) >= 10, summary
    assert "skipped" not in summary, summary


@interpreted
@BATCHES
def test_interp_index_scores(batch):
    c = _case(batch)
    want, _ = _pipeline(c)
    got = _tri().qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@interpreted
@BATCHES
def test_interp_index_scores_wide_table(batch):
    """A width far past every visible block (the whole block table, as in a
    CUDA graph): the extra columns are -inf, the rest unchanged."""
    c = _case(batch)
    width = c.width + 200
    ref = _ref().qsa_index_scores_ref
    want = ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    got = _tri().qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@interpreted
@BATCHES
@pytest.mark.parametrize("tile", [(1, 16, 4), (1, 128, 8), (4, 64, 8), (4, 32, 8), (16, 32, 4)])
def test_interp_index_scores_tiles(batch, tile):
    """Every tile gives the reference scores, with rows of several requests
    in one program and tiles that end past the last row."""
    c = _case(batch)
    width = c.width + 70
    want = _ref().qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    args = (c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    got = _tri().qsa_index_scores(*args, tile=tile)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@interpreted
@BATCHES
def test_interp_index_scores_skip_empty_keeps_visible(batch):
    """With fill_empty False each row's visible blocks get the same scores;
    the select that asks for it reads nothing else."""
    c = _case(batch)
    tri = _tri()
    width = c.width + 3 * tri.SCORE_BLOCKS
    args = (c.iq, c.pooled, c.table, c.token_to_req, c.visible, width)
    want = tri.qsa_index_scores(*args)
    got = tri.qsa_index_scores(*args, fill_empty=False)
    for t, vis in enumerate(c.visible.tolist()):
        assert torch.equal(got[t, :vis], want[t, :vis])


@interpreted
@BATCHES
@pytest.mark.parametrize("splits", [1, 2, 4])
def test_interp_sparse_attention(monkeypatch, batch, splits):
    c = _case(batch)
    _, packed = _pipeline(c)
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = _ref().qsa_sparse_attention_ref(*args)
    tri = _tri()
    monkeypatch.setattr(tri, "split_count", lambda *a: splits)
    got = tri.qsa_sparse_attention(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


@interpreted
def test_interp_sparse_attention_qwen4_heads():
    """16 query heads on 2 KV heads, head dim 256, one empty row."""
    c = cases.make_case([(40, 2), (9, 1)], dims={**cases.QWEN4, "token_topk": 16})
    _, packed = _pipeline(c)
    packed[-1, :] = -1
    packed[-1, -1] = 0
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = _ref().qsa_sparse_attention_ref(*args)
    got = _tri().qsa_sparse_attention(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)
    assert (got[-1] == 0).all()


# --- Triton kernels, compiled for sm_70 -----------------------------------------


@pytest.mark.skipif(aot.skip_reason() is not None, reason=str(aot.skip_reason()))
@pytest.mark.parametrize("splits", [1, 8])
def test_kernels_compile_for_sm70(splits):
    tri = _tri()
    i32 = dict.fromkeys(
        ("stride_q0", "stride_q1", "stride_cp", "stride_cs", "stride_cr", "stride_bt",
         "stride_o0", "T", "width", "page_size"), "i32",
    )  # fmt: skip
    scores = {
        "q_ptr": "*fp16", "cache_ptr": "*fp16", "table_ptr": "*i32", "req_ptr": "*i32",
        "vis_ptr": "*i32", "out_ptr": "*fp32", **i32,
        "HI": 4, "DI": 128, "DQ": 32, "BLOCK_T": tri.SCORE_ROWS,
        "BLOCK_B": tri.SCORE_BLOCKS, "FILL_EMPTY": splits == 1,
    }  # fmt: skip
    attn_i32 = (
        "stride_q0 stride_q1 stride_kp stride_ks stride_kh stride_vp stride_vs "
        "stride_vh stride_p0 stride_bt stride_g0 stride_g1 stride_o0 stride_o1 "
        "page_size S chunk"
    ).split()
    attn = {
        "q_ptr": "*fp16", "k_ptr": "*fp16", "v_ptr": "*fp16", "packed_ptr": "*i32",
        "table_ptr": "*i32", "req_ptr": "*i32", "gate_ptr": "*fp16", "out_ptr": "*fp16",
        "part_ptr": "*fp32", "stat_ptr": "*fp32",
        **dict.fromkeys(attn_i32[:14], "i32"), "page_size": "i32", "scale": "fp32",
        "S": "i32", "chunk": "i32",
        "GROUP": 8, "GROUP_PAD": 16, "D": 256, "BLOCK_N": tri.ATTN_KEYS, "SPLITS": splits,
        "k_scale": "fp32", "v_scale": "fp32", "FP4": False,
    }  # fmt: skip
    merge = {
        "part_ptr": "*fp32", "stat_ptr": "*fp32", "gate_ptr": "*fp16", "out_ptr": "*fp16",
        **dict.fromkeys(("stride_g0", "stride_g1", "stride_o0", "stride_o1"), "i32"),
        "D": 256, "SPLITS": 8,
    }  # fmt: skip
    tiles = {(tri.SCORE_ROWS, tri.SCORE_BLOCKS, 4)} | {t for _, t in tri.SCORE_TILES}
    for rows, blocks, warps in sorted(tiles):
        tile = {"BLOCK_T": rows, "BLOCK_B": blocks}
        ptx = aot.compile_ptx(tri._index_scores_kernel, {**scores, **tile}, num_warps=warps)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
    for kernel, args, warps in (
        (tri._sparse_attention_kernel, attn, 8),
        (tri._merge_kernel, merge, 4),
    ):
        ptx = aot.compile_ptx(kernel, args, num_warps=warps)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
