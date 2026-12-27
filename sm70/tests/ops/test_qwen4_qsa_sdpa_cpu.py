# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention on torch SDPA (qwen4_sm70/qsa_sdpa.py) on CPU,
against qsa_torch.qsa_sparse_attention_ref: the small batches of
_qwen4_qsa.py (caches hold NaN outside each request's tokens), a row with
no selected token, when the path is taken (row count, kill switch), rows
per call shrinking with the context, and no per-head copy of the keys.
Per-request routing: host spans give the same result with no host read,
which rows take SDPA (qsa_sdpa.route), its kill switch, and the spans
qsa_backend.py builds from vLLM's common attention metadata.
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


def _spans(c, keys=True):
    span = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_backend").Span
    out, start = [], 0
    for r, (ctx, rows) in enumerate(c.requests):
        out.append(span(r, start, rows, ctx if keys else -1))
        start += rows
    return out


@pytest.mark.parametrize("batch", ["prefill-over-budget", "mixed"])
def test_sdpa_with_host_spans_matches_reference_without_host_reads(batch, monkeypatch):
    ref, sdpa = _mods()
    c = cases.make_case(cases.SMALL_BATCHES[batch], dtype=torch.float32)
    c.requests = cases.SMALL_BATCHES[batch]
    packed = _packed(ref, c)
    args = (c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale)
    want = importlib.import_module(
        "vllm_sm70.models.qwen4_sm70.qsa_torch"
    ).qsa_sparse_attention_ref(*args)
    spans = _spans(c)

    def no_host(*a, **k):
        raise AssertionError("read the device on the host")

    for m in ("tolist", "item", "__int__"):
        monkeypatch.setattr(torch.Tensor, m, no_host)
    got = sdpa.qsa_sparse_attention_sdpa(*args, spans=spans)
    monkeypatch.undo()
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    unknown = sdpa.qsa_sparse_attention_sdpa(*args, spans=_spans(c, keys=False))
    torch.testing.assert_close(unknown, want, rtol=1e-4, atol=1e-4)


def test_route_sends_long_requests_to_sdpa(monkeypatch):
    _, sdpa = _mods()
    span = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_backend").Span
    monkeypatch.delenv(sdpa.SWITCH, raising=False)
    q = torch.zeros(1)
    m = sdpa.MIN_ROWS
    spans = [span(0, 0, 2, 9), span(1, 2, m, 99), span(2, 2 + m, m + 1, 99)]
    spans += [span(3, 2 + 2 * m + 1, 1, 5), span(4, 2 + 2 * m + 2, 3, 5)]
    n = 2 + 2 * m + 5 + 4  # four padding rows
    runs = sdpa.route(spans, n, q)
    assert runs == [
        (0, 2, None),
        (2, 2 + 2 * m + 1, (spans[1], spans[2])),
        (2 + 2 * m + 1, n, None),
    ]
    assert sdpa.route(spans[:1] + spans[3:], n, q) == [(0, n, None)]
    assert sdpa.route(spans[1:2], 2 + m, q) == [(0, 2, None), (2, 2 + m, (spans[1],))]
    assert sdpa.route([span(0, 0, m, 9), span(1, 1, 2, 9)], n, q) is None  # overlap
    assert sdpa.route(spans, n - 5, q) is None  # past the rows
    monkeypatch.setenv(sdpa.SWITCH, "0")
    assert sdpa.route(spans, n, q) is None


def test_route_switch(monkeypatch):
    _, sdpa = _mods()
    monkeypatch.delenv(sdpa.ROUTE_SWITCH, raising=False)
    assert sdpa.route_enabled()
    monkeypatch.setenv(sdpa.ROUTE_SWITCH, "0")
    assert not sdpa.route_enabled()


@pytest.mark.parametrize("upper", [True, False])
def test_request_spans_from_common_metadata(upper):
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    be = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_backend")
    # Requests of 3, 0 and 300 rows, then a padded request of 5 rows.
    qsl = torch.tensor([0, 3, 3, 303, 308], dtype=torch.int32)
    seq = torch.tensor([50, 7, 1300, 0], dtype=torch.int32)
    table = torch.zeros((4, 2), dtype=torch.int32)
    cm = CommonAttentionMetadata(
        query_start_loc=qsl, query_start_loc_cpu=qsl, seq_lens=seq, num_reqs=4,
        num_actual_tokens=308, max_query_len=300, max_seq_len=1300,
        block_table_tensor=table, slot_mapping=torch.zeros(308, dtype=torch.long),
        seq_lens_cpu_upper_bound=seq if upper else None,
    )  # fmt: skip
    keys = [50, 1300, 0] if upper else [-1, -1, -1]
    assert be.request_spans(cm) == (
        be.Span(0, 0, 3, keys[0]),
        be.Span(2, 3, 300, keys[1]),
        be.Span(3, 303, 5, keys[2]),
    )
    base = TritonAttentionMetadata(
        num_actual_tokens=308, max_query_len=300, query_start_loc=qsl,
        max_seq_len=1300, seq_lens=seq, block_table=table,
        slot_mapping=cm.slot_mapping, seq_threshold_3D=0,
        num_par_softmax_segments=0, softmax_segm_output=None,
        softmax_segm_max=None, softmax_segm_expsum=None, causal=True,
    )  # fmt: skip
    md = be.with_spans(base, cm)
    assert isinstance(md, TritonAttentionMetadata)
    assert md.spans == be.request_spans(cm) and md.block_table is table
    assert be.Qwen4QSABackend.get_builder_cls() is be.Qwen4QSAMetadataBuilder
