# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention on torch SDPA (qwen4_sm70/qsa_sdpa.py) on CPU,
against qsa_torch.qsa_sparse_attention_ref: the small batches of
_qwen4_qsa.py (caches hold NaN outside each request's tokens), a row with
no selected token, when the path is taken (row count, kill switch), rows
per call shrinking with the context, and no per-head copy of the keys.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")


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


def _mods():
    ref = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    sdpa = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_sdpa")
    return ref, sdpa


def _packed(ref, c):
    scores = ref.qsa_index_scores_ref(
        c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width
    )
    return ref.qsa_select_ref(
        scores, c.visible, c.positions, c.dims.token_topk, c.dims.R
    )


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_sdpa_matches_reference(batch, monkeypatch):
    ref, sdpa = _mods()
    monkeypatch.setattr(sdpa, "ROW_CHUNK", 16)
    c = cases.make_case(cases.SMALL_BATCHES[batch], dtype=torch.float32)
    packed = _packed(ref, c)
    packed[-1, :] = -1  # the last row selects nothing
    packed[-1, -1] = 0
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = importlib.import_module(
        "vllm_sm70.models.qwen4_sm70.qsa_torch"
    ).qsa_sparse_attention_ref(*args)
    got = sdpa.qsa_sparse_attention_sdpa(*args)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    assert (got[-1] == 0).all()


def test_sdpa_only_for_long_batches(monkeypatch):
    _, sdpa = _mods()
    q = torch.zeros(1)
    monkeypatch.delenv(sdpa.SWITCH, raising=False)
    assert sdpa.use_sdpa(sdpa.MIN_ROWS, q)
    assert not sdpa.use_sdpa(sdpa.MIN_ROWS - 1, q)
    monkeypatch.setenv(sdpa.SWITCH, "0")
    assert not sdpa.use_sdpa(sdpa.MIN_ROWS, q)


def test_row_chunk_bounds_mask_elements(monkeypatch):
    _, sdpa = _mods()
    assert sdpa.row_chunk(1) == sdpa.ROW_CHUNK
    long = 4 * sdpa.MASK_ELEMENTS // sdpa.ROW_CHUNK
    assert sdpa.row_chunk(long) * long <= sdpa.MASK_ELEMENTS
    assert sdpa.row_chunk(long) == sdpa.ROW_CHUNK // 4
    assert sdpa.row_chunk(10 * sdpa.MASK_ELEMENTS) == 1


@pytest.mark.parametrize("batch", ["prefill-over-budget", "mixed"])
def test_sdpa_small_mask_budget_and_no_key_copies(batch, monkeypatch):
    ref, sdpa = _mods()
    monkeypatch.setattr(sdpa, "MASK_ELEMENTS", 7 * 64)
    c = cases.make_case(cases.SMALL_BATCHES[batch], dtype=torch.float32)
    packed = _packed(ref, c)
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = importlib.import_module(
        "vllm_sm70.models.qwen4_sm70.qsa_torch"
    ).qsa_sparse_attention_ref(*args)

    def no_copy(*a, **k):
        raise AssertionError("keys are repeated per query head")

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", no_copy)
    got = sdpa.qsa_sparse_attention_sdpa(*args)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
