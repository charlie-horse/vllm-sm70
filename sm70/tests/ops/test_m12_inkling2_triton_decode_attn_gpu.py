# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 paged decode-attention kernel
(inkling2_sm70/ops/paged_attention.py) on an SM70 GPU.

The cases of _inkling2_decode_attn.py, compiled for sm_70, against the
torch route (attention_torch.py ``gather_attention``) on the same GPU: fp16
within 2e-3 and fp32 within 1e-5 of the largest reference value.
Decode-only, eager and verify batches, global and sliding layers, long
contexts, GQA, a non-power-of-2 head dim; every slot a row may not read
holds NaN. hf_rounding stays on torch. Plus Inkling 2 Mini shapes per TP2
rank: 12 heads, 4 KV heads, head dim 128, 32-token blocks, contexts up to
33K tokens. Split-KV (the default) against the torch route and the unsplit
kernel (VLLM_SM70_INKLING_SPLIT_KV_ATTN=0), and inside a captured CUDA
graph replayed at other positions. Short-query rows on the kernel against
the torch route.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_triton_decode_attn_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

SPLIT_SWITCH = "VLLM_SM70_INKLING_SPLIT_KV_ATTN"
SHORT_SWITCH = "VLLM_SM70_INKLING_SHORT_QUERY_ATTN"
BLOCK = 32  # _inkling2_decode_attn.BLOCK
DTYPES = [
    pytest.param(torch.float32, 1e-5, id="fp32"),
    pytest.param(torch.float16, 2e-3, id="fp16"),
]
LAYERS = pytest.mark.parametrize(
    "window, extent",
    [(None, 8), (None, 48), (40, 8), (64, 48)],
    ids=["global", "global-long-bias", "sliding", "sliding-long-bias"],
)


@pytest.fixture
def cases(monkeypatch):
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
    import _inkling2_decode_attn

    attention = _inkling2_decode_attn.attention_module()
    monkeypatch.delenv(_inkling2_decode_attn.SWITCH, raising=False)
    assert attention.on_triton(torch.zeros(1, device="cuda"))
    return _inkling2_decode_attn


def _cuda(case):
    for name in ("cache", "query", "rel", "sinks"):
        setattr(case, name, getattr(case, name).cuda())
    md = case.md
    for name in (
        "positions",
        "seq_idx",
        "slot_mapping",
        "block_table",
        "query_start_loc",
    ):
        setattr(md, name, getattr(md, name).cuda())
    return case


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@LAYERS
@pytest.mark.parametrize(
    "seq_lens, pad",
    [([1], 0), ([33], 3), ([7, 70, 32, 160], 0), ([300, 2, 64], 5)],
    ids=["first-token", "one-padded", "four", "long-padded"],
)
def test_decode_only_batch_matches_the_torch_route(
    cases, monkeypatch, dtype, tol, window, extent, seq_lens, pad
):
    case = _cuda(cases.Case(dtype, window, extent, seq_lens, pad=pad))
    got, want = cases.both_routes(case, monkeypatch)
    assert cases.rel_err(got, want) <= tol
    assert bool((got[len(seq_lens) :] == 0).all())


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@LAYERS
@pytest.mark.parametrize(
    "seq_lens, query_lens",
    [([90, 40, 50], [1, 1, 20]), ([90, 50, 40], [1, 20, 1]), ([129, 5], [1, 1])],
    ids=["decode-first", "decode-after-prefill", "all-decode"],
)
def test_eager_one_query_rows_match_the_torch_route(
    cases, monkeypatch, dtype, tol, window, extent, seq_lens, query_lens
):
    case = _cuda(
        cases.Case(
            dtype, window, extent, seq_lens, pad=2, decode_only=False,
            query_lens=query_lens, seed=1,
        )
    )  # fmt: skip
    got, want = cases.both_routes(case, monkeypatch)
    assert cases.rel_err(got, want) <= tol
    assert bool((got[sum(query_lens) :] == 0).all())


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@LAYERS
@pytest.mark.parametrize(
    "seq_lens, pad",
    [([8], 0), ([40, 70, 8], 16), ([300, 2 * BLOCK + 8], 8)],
    ids=["first-block", "three-padded", "long-padded"],
)
def test_verify_rows_match_the_eager_route(
    cases, monkeypatch, dtype, tol, window, extent, seq_lens, pad
):
    """A decode-only verify batch (8 queries per request, each row at its
    own position) on the kernel against the eager route's shared key
    ranges."""
    attention = cases.attention_module()
    query_lens = [8] * len(seq_lens)
    args = (dtype, window, extent, seq_lens)
    decode = _cuda(cases.Case(*args, pad=pad, query_lens=query_lens, seed=2))
    eager = _cuda(
        cases.Case(*args, pad=pad, decode_only=False, query_lens=query_lens, seed=2)
    )
    got, want = decode.run(attention), eager.run(attention)
    rows = sum(query_lens)
    assert cases.rel_err(got[:rows], want[:rows]) <= tol
    assert bool((got[rows:] == 0).all()) and bool((want[rows:] == 0).all())


def test_hf_rounding_stays_on_torch(cases, monkeypatch):
    attention = cases.attention_module()

    def launched(*args, **kwargs):
        raise AssertionError("kernel launched with hf_rounding")

    monkeypatch.setattr(attention, "decode_attention", launched)
    case = _cuda(cases.Case(torch.float32, None, 8, [40, 9]))
    case.run(attention, hf_rounding=True)


@pytest.mark.parametrize(
    "window, extent, seq_lens",
    [
        (None, 1024, [4000]),
        (1024, 1024, [4000]),
        (None, 1024, [33000]),
        (1024, 1024, [3000, 17, 1500, 900]),
    ],
    ids=["mini-global-4k", "mini-window-4k", "mini-global-33k", "mini-window-4req"],
)
def test_mini_shapes_match_the_torch_route(
    cases, monkeypatch, window, extent, seq_lens
):
    monkeypatch.setattr(cases, "HEADS", 12)
    monkeypatch.setattr(cases, "KV_HEADS", 4)
    monkeypatch.setattr(cases, "HEAD_DIM", 128)
    blocks = sum(-(-n // cases.BLOCK) for n in seq_lens) + 8
    monkeypatch.setattr(cases, "NUM_BLOCKS", blocks)
    case = _cuda(cases.Case(torch.float16, window, extent, seq_lens))
    got, want = cases.both_routes(case, monkeypatch)
    assert cases.rel_err(got, want) <= 2e-3


def _mini(cases, monkeypatch, seq_lens):
    monkeypatch.setattr(cases, "HEADS", 12)
    monkeypatch.setattr(cases, "KV_HEADS", 4)
    monkeypatch.setattr(cases, "HEAD_DIM", 128)
    blocks = sum(-(-n // cases.BLOCK) for n in seq_lens) + 8
    monkeypatch.setattr(cases, "NUM_BLOCKS", blocks)


@pytest.mark.parametrize(
    "window, seq_lens",
    [(None, [60]), (None, [4000]), (None, [33000]), (1024, [4000]),
     (1024, [3000, 17, 1500, 900]), (None, [33000, 5, 900, 4000])],
    ids=["short", "global-4k", "global-33k", "window-4k", "window-4req",
         "global-4req"],
)  # fmt: skip
def test_split_matches_the_unsplit_kernel(cases, monkeypatch, window, seq_lens):
    _mini(cases, monkeypatch, seq_lens)
    attention = cases.attention_module()
    case = _cuda(cases.Case(torch.float16, window, 1024, seq_lens, pad=3))
    monkeypatch.delenv(SPLIT_SWITCH, raising=False)
    got = case.run(attention)
    monkeypatch.setenv(SPLIT_SWITCH, "0")
    want = case.run(attention)
    assert cases.rel_err(got, want) <= 2e-3
    assert bool((got[len(seq_lens) :] == 0).all())


@pytest.mark.parametrize("window", [None, 1024], ids=["global", "sliding"])
def test_split_replays_in_a_cuda_graph(cases, monkeypatch, window):
    """Captured once at the longest context, replayed at shorter positions:
    each replay matches the eager torch route at those positions."""
    _mini(cases, monkeypatch, [33000])
    attention = cases.attention_module()
    monkeypatch.delenv(SPLIT_SWITCH, raising=False)
    case = _cuda(cases.Case(torch.float16, window, 1024, [33000]))
    # The case writes only the last window of keys; earlier replays read more.
    case.cache = torch.where(
        case.cache.isnan(), torch.randn_like(case.cache), case.cache
    )
    out = torch.zeros_like(case.query)

    def run():
        attention.gather_attention(
            case.query, case.rel, case.sinks, case.cache, case.md, out
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for position in (0, 31, 100, 1500, 4000, 32999):
        case.md.positions.fill_(position)
        graph.replay()
        torch.cuda.synchronize()
        got = out.clone()
        monkeypatch.setenv(cases.SWITCH, "0")
        want = case.run(attention)
        monkeypatch.delenv(cases.SWITCH)
        assert cases.rel_err(got, want) <= 2e-3, position


def _paged():
    from vllm_sm70.models.inkling2_sm70.ops import paged_attention

    return paged_attention


def _spy_splits(monkeypatch):
    """The chunk count of every launch of decode_attention."""
    pa = _paged()
    counts = []
    count = pa.split_count

    def spied(*args, **kwargs):
        counts.append(count(*args, **kwargs))
        return counts[-1]

    monkeypatch.setattr(pa, "split_count", spied)
    return counts


def _unsplit(cases, case, monkeypatch):
    attention = cases.attention_module()
    monkeypatch.setenv(SPLIT_SWITCH, "0")
    got = case.run(attention)
    monkeypatch.delenv(SPLIT_SWITCH)
    return got


SPLIT_LAYERS = pytest.mark.parametrize(
    "window, extent",
    [(None, 48), (64, 48), (200, 8)],
    ids=["global", "sliding", "sliding-wide"],
)


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@SPLIT_LAYERS
@pytest.mark.parametrize("min_keys", [32, 128])
@pytest.mark.parametrize(
    "seq_lens, pad",
    [([1], 0), ([33], 2), ([300, 2, 64], 3), ([1000, 129, 31], 1)],
    ids=["first-token", "two-blocks", "mixed", "past-window"],
)
def test_split_decode_only_matches_torch_and_unsplit(
    cases, monkeypatch, dtype, tol, window, extent, min_keys, seq_lens, pad
):
    monkeypatch.setattr(cases, "NUM_BLOCKS", 80)
    monkeypatch.setattr(_paged(), "MIN_SPLIT_KEYS", min_keys)
    monkeypatch.delenv(SPLIT_SWITCH, raising=False)
    counts = _spy_splits(monkeypatch)
    case = _cuda(cases.Case(dtype, window, extent, seq_lens, pad=pad, seed=3))
    got, want = cases.both_routes(case, monkeypatch)
    # A decode-only batch bounds its keys by the table width and the window.
    bound = case.md.block_table.shape[1] * cases.BLOCK
    if window:
        bound = min(bound, window + cases.BLOCK - 1)
    assert (counts[-1] > 1) == (bound > min_keys)
    assert cases.rel_err(got, want) <= tol
    assert cases.rel_err(got, _unsplit(cases, case, monkeypatch)) <= tol
    assert bool((got[len(seq_lens) :] == 0).all())


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@SPLIT_LAYERS
@pytest.mark.parametrize(
    "seq_lens, query_lens",
    [([700, 40, 50], [1, 1, 20]), ([90, 50, 400], [1, 20, 1])],
    ids=["decode-first", "decode-after-prefill"],
)
def test_split_eager_rows_match_the_torch_route(
    cases, monkeypatch, dtype, tol, window, extent, seq_lens, query_lens
):
    monkeypatch.setattr(cases, "NUM_BLOCKS", 80)
    monkeypatch.setattr(_paged(), "MIN_SPLIT_KEYS", 32)
    monkeypatch.delenv(SPLIT_SWITCH, raising=False)
    counts = _spy_splits(monkeypatch)
    case = _cuda(
        cases.Case(
            dtype, window, extent, seq_lens, pad=2, decode_only=False,
            query_lens=query_lens, seed=4,
        )
    )  # fmt: skip
    got, want = cases.both_routes(case, monkeypatch)
    # The eager bound is the longest context, cut to the window.
    assert counts and counts[-1] > 1
    assert cases.rel_err(got, want) <= tol
    assert bool((got[sum(query_lens) :] == 0).all())


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@SPLIT_LAYERS
def test_split_verify_rows_match_the_eager_route(
    cases, monkeypatch, dtype, tol, window, extent
):
    """Verify rows (8 queries per request, each at its own position) on the
    split launches against the eager route's shared key ranges."""
    attention = cases.attention_module()
    monkeypatch.setattr(cases, "NUM_BLOCKS", 80)
    monkeypatch.setattr(_paged(), "MIN_SPLIT_KEYS", 32)
    monkeypatch.delenv(SPLIT_SWITCH, raising=False)
    counts = _spy_splits(monkeypatch)
    seq_lens, query_lens = [700, 70, 8], [8, 8, 8]
    args = (dtype, window, extent, seq_lens)
    decode = _cuda(cases.Case(*args, pad=4, query_lens=query_lens, seed=5))
    eager = _cuda(
        cases.Case(*args, pad=4, decode_only=False, query_lens=query_lens, seed=5)
    )
    got = decode.run(attention)
    assert counts and counts[-1] > 1
    want = eager.run(attention)
    rows = sum(query_lens)
    assert cases.rel_err(got[:rows], want[:rows]) <= tol
    assert bool((got[rows:] == 0).all())


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@LAYERS
@pytest.mark.parametrize(
    "seq_lens, query_lens",
    [
        ([90, 300, 50], [1, 19, 1]),
        ([300, 2 * BLOCK + 3, 70], [33, 8, 2]),
        ([200, 129], [65, 1]),
    ],
    ids=["prefill-tail", "three-short", "long-and-one"],
)
def test_short_query_rows_match_the_torch_route(
    cases, monkeypatch, dtype, tol, window, extent, seq_lens, query_lens
):
    """Eager batches whose multi-query requests run on the kernel (no
    SHORT_QUERY_LEN: the 65-token request too) against the torch route."""
    monkeypatch.setattr(cases, "NUM_BLOCKS", 40)
    monkeypatch.delenv(SHORT_SWITCH, raising=False)
    case = _cuda(
        cases.Case(
            dtype, window, extent, seq_lens, pad=3, decode_only=False,
            query_lens=query_lens, seed=6,
        )
    )  # fmt: skip
    got, want = cases.both_routes(case, monkeypatch)
    assert cases.rel_err(got, want) <= tol
    assert bool((got[sum(query_lens) :] == 0).all())
