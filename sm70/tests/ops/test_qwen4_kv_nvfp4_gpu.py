# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 NVFP4 KV cache kernels on an SM70 GPU, against the torch
references of reference.py and kv_nvfp4.py:

- qsa_prepare_nvfp4 at Qwen4 sizes per rank at TP2 (1 KV head of 256,
  indexer keys of 128, blocks of 4, pages of 16), fp16 and NVFP4 raw keys:
  same queries, same K/V codes (but for rare division ties), same pooled
  keys; and captured in a CUDA graph;
- sparse attention and the SDPA page gather on the packed cache;
- small cases (2 KV heads of 32, indexer keys of 16, pages of 8):
  qsa_prepare_nvfp4 with fp16 and NVFP4 raw keys gives the same K/V bytes,
  and leaves page 0 alone; sparse attention, the page gather, and scores
  on a pooled cache split in 4 equal the flat one.

    pytest -m gpu sm70/tests/ops/test_qwen4_kv_nvfp4_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases

pytestmark = pytest.mark.gpu

PAGE, RATIO, HKV, D, HI, DI = 16, 4, 1, 256, 4, 128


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

    def mod(name):
        return importlib.import_module(f"vllm_sm70.models.qwen4_sm70.{name}")

    return mod


def _prepare_case(seed=0):
    """Request 0: prefill of positions 0-299; requests 1-2: decode at
    positions 63 and 4095; then a padding row."""
    g = torch.Generator().manual_seed(seed)
    pages = 3 * 256 + 1
    table = (torch.randperm(pages - 1, generator=g)[: 3 * 256].reshape(3, -1) + 1).int()
    dec = [(1, 63), (2, 4095)]
    pos = torch.tensor(list(range(300)) + [p for _, p in dec] + [0])
    req = torch.tensor([0] * 300 + [r for r, _ in dec] + [2])

    def slot(r, p):
        return int(table[r, p // PAGE]) * PAGE + p % PAGE

    slots = torch.tensor([slot(0, p) for p in range(300)] + [slot(r, p) for r, p in dec] + [-1])
    n = len(pos)
    c = {
        "projected_qk": torch.randn(n, (HI + 1) * DI, generator=g),
        "k": torch.randn(n, HKV, D, generator=g) * 3,
        "v": torch.randn(n, HKV, D, generator=g) * 0.5,
        "slots": slots, "positions": pos, "token_to_req": req, "block_table": table,
        "q_norm_w": torch.randn(DI, generator=g) * 0.1,
        "k_norm_w": torch.randn(DI, generator=g) * 0.1,
        "cos_sin_cache": torch.randn(8192, 64, generator=g),
    }  # fmt: skip
    c = {k: (v.half() if v.is_floating_point() else v).cuda() for k, v in c.items()}
    return c, pages


def _run(fn, c, pages, layout, cache=None):
    if cache is None:
        cache = _run_init(layout, pages)
    q = fn(
        c["projected_qk"], c["k"], c["v"], c["slots"], c["positions"], c["token_to_req"],
        c["block_table"], cache, c["q_norm_w"], c["k_norm_w"], c["cos_sin_cache"],
        1e-6, 64, True, RATIO, layout,
    )  # fmt: skip
    return q, cache


@pytest.mark.parametrize("index_fp4", [False, True])
def test_prepare_matches_reference(mods, index_fp4):
    ref, tri, fp4 = mods("reference"), mods("qsa_prepare_triton"), mods("kv_nvfp4")
    L = fp4.PackedKV(HKV, D, DI, RATIO, index_fp4=index_fp4)
    c, pages = _prepare_case()
    q_r, cache_r = _run(ref.qsa_prepare_nvfp4_ref, c, pages, L)
    q_t, cache_t = _run(tri.qsa_prepare_nvfp4, c, pages, L)
    torch.testing.assert_close(q_t.float(), q_r.float(), rtol=0, atol=2e-3)
    body = slice(0, L.pool_off)
    same = (cache_t[1:, :, body] == cache_r[1:, :, body]).float().mean().item()
    assert same > 0.9999, same
    k_t, v_t = L.read_kv(cache_t[1:])
    k_r, v_r = L.read_kv(cache_r[1:])
    torch.testing.assert_close(k_t.float(), k_r.float(), rtol=0.34, atol=1e-2)
    torch.testing.assert_close(v_t.float(), v_r.float(), rtol=0.34, atol=1e-2)
    p_t = L.pooled_view(cache_t)[1:].float()
    p_r = L.pooled_view(cache_r)[1:].float()
    torch.testing.assert_close(p_t, p_r, rtol=0, atol=4e-3, equal_nan=True)


def _run_init(L, pages):
    """Random bytes, with finite old raw indexer keys in every row."""
    g = torch.Generator().manual_seed(9)
    cache = torch.randint(0, 255, (pages, PAGE, L.row_bytes), generator=g)
    cache = cache.to(torch.uint8).cuda()
    pg, row = torch.meshgrid(torch.arange(pages), torch.arange(PAGE), indexing="ij")
    raw = torch.randn(pages * PAGE, DI, generator=g).half().cuda()
    L.write_raw(cache, pg.flatten().cuda(), row.flatten().cuda(), raw)
    return cache


def test_prepare_in_a_cuda_graph(mods):
    tri, fp4 = mods("qsa_prepare_triton"), mods("kv_nvfp4")
    L = fp4.PackedKV(HKV, D, DI, RATIO, index_fp4=True)
    c, pages = _prepare_case(seed=1)
    want_q, want_cache = _run(tri.qsa_prepare_nvfp4, c, pages, L)
    cache = _run_init(L, pages)
    _run(tri.qsa_prepare_nvfp4, c, pages, L, cache.clone())  # warm-up (compile)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, _ = _run(tri.qsa_prepare_nvfp4, c, pages, L, cache)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(q, want_q) and torch.equal(cache, want_cache)


def _packed_case(mods, batch):
    ref, fp4 = mods("reference"), mods("kv_nvfp4")
    c = cases.make_case(batch, dims=cases.QWEN4, page_size=PAGE, device="cuda")
    d = c.dims
    L = fp4.PackedKV(d.Hkv, d.D, d.Di, d.R)
    pages = c.k_cache.shape[0]
    cache = torch.full((pages, PAGE, L.row_bytes), 0xFF, dtype=torch.uint8, device="cuda")
    owned = ~c.k_cache.isnan().flatten(2).any(-1)
    pg, row = owned.nonzero(as_tuple=True)
    L.write_kv(cache, pg, row, c.k_cache[pg, row], c.v_cache[pg, row])
    scores = ref.qsa_index_scores(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, d.token_topk, d.R)
    return c, L, cache, packed


@pytest.mark.parametrize(
    "batch", [[(3000, 1), (40, 1), (5000, 1)], [(2600, 64)]], ids=["decode", "prefill"]
)
def test_attention_matches_reference(mods, batch):
    ref, tri = mods("reference"), mods("qsa_triton")
    c, L, cache, packed = _packed_case(mods, batch)
    args = (c.q, cache, packed, c.table, c.token_to_req, c.gate, c.scale, L)
    want = ref.qsa_sparse_attention_nvfp4_ref(*args)
    got = tri.qsa_sparse_attention_nvfp4(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


def test_gather_matches_reference(mods):
    ref, kvt = mods("reference"), mods("kv_nvfp4_triton")
    c, L, cache, _ = _packed_case(mods, [(2600, 4)])
    pages = c.table[0, :100]
    k_r, v_r = ref.qsa_kv_gather_nvfp4_ref(cache, pages, L)
    k_t, v_t = kvt.qsa_kv_gather_nvfp4(cache, pages, L)
    assert torch.equal(k_t, k_r) and torch.equal(v_t, v_r)


# --- small cases ---------------------------------------------------------------

S_PAGE, S_RATIO, S_HKV, S_D, S_HI, S_DI = 8, 4, 2, 32, 2, 16


def _small_prepare_case(seed):
    """Request 0: prefill of positions 0-9; request 1: decode at position 7
    (completes its second block); then one padding row."""
    g = torch.Generator().manual_seed(seed)
    table = torch.tensor([[3, 5, 0, 0], [6, 2, 0, 0]], dtype=torch.int32)
    pos = torch.tensor(list(range(10)) + [7, 0])
    req = torch.tensor([0] * 10 + [1, 1])

    def slot(r, p):
        return int(table[r, p // S_PAGE]) * S_PAGE + p % S_PAGE

    slots = torch.tensor([slot(0, p) for p in range(10)] + [slot(1, 7), -1])
    n = len(pos)
    c = {
        "projected_qk": torch.randn(n, (S_HI + 1) * S_DI, generator=g).half(),
        "k": torch.randn(n, S_HKV, S_D, generator=g).half(),
        "v": torch.randn(n, S_HKV, S_D, generator=g).half(),
        "slots": slots, "positions": pos, "token_to_req": req, "block_table": table,
        "q_norm_w": torch.randn(S_DI, generator=g) * 0.1,
        "k_norm_w": torch.randn(S_DI, generator=g) * 0.1,
        "cos_sin_cache": torch.randn(64, S_DI, generator=g),
        # Raw indexer keys of earlier steps, in every row.
        "old_raw": torch.randn(10, S_PAGE, S_DI, generator=g).half(),
    }  # fmt: skip
    return {k: v.cuda() for k, v in c.items()}


def _small_initial_cache(c, layout):
    cache = torch.full((10, S_PAGE, layout.row_bytes), 0xFF, dtype=torch.uint8, device="cuda")
    pg, row = torch.meshgrid(
        torch.arange(10, device="cuda"), torch.arange(S_PAGE, device="cuda"), indexing="ij"
    )
    layout.write_raw(cache, pg.flatten(), row.flatten(), c["old_raw"].flatten(0, 1))
    return cache


def _small_run(fn, c, layout):
    cache = _small_initial_cache(c, layout)
    q = fn(
        c["projected_qk"], c["k"], c["v"], c["slots"], c["positions"], c["token_to_req"],
        c["block_table"], cache, c["q_norm_w"], c["k_norm_w"], c["cos_sin_cache"],
        1e-6, S_DI, True, S_RATIO, layout,
    )  # fmt: skip
    return q, cache


def _small_packed_case(mods, batch):
    """A _qwen4_qsa case plus its packed cache (pages no request owns stay
    0xFF bytes) and a selection."""
    ref, fp4 = mods("reference"), mods("kv_nvfp4")
    c = cases.make_case(cases.SMALL_BATCHES[batch], dtype=torch.float16, device="cuda")
    d = c.dims
    L = fp4.PackedKV(d.Hkv, d.D, d.Di, d.R)
    pages, page = c.k_cache.shape[:2]
    cache = torch.full((pages, page, L.row_bytes), 0xFF, dtype=torch.uint8, device="cuda")
    owned = ~c.k_cache.isnan().flatten(2).any(-1)
    pg, row = owned.nonzero(as_tuple=True)
    L.write_kv(cache, pg, row, c.k_cache[pg, row], c.v_cache[pg, row])
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, d.token_topk, d.R)
    return c, L, cache, packed


@pytest.mark.parametrize("index_fp4", [False, True])
def test_small_prepare_matches_reference(mods, index_fp4):
    ref, tri, fp4 = mods("reference"), mods("qsa_prepare_triton"), mods("kv_nvfp4")
    c = _small_prepare_case(seed=3)
    L = fp4.PackedKV(S_HKV, S_D, S_DI, S_RATIO, index_fp4=index_fp4)
    q_ref, cache_ref = _small_run(ref.qsa_prepare_nvfp4_ref, c, L)
    q_tri, cache_tri = _small_run(tri.qsa_prepare_nvfp4, c, L)
    torch.testing.assert_close(q_tri.float(), q_ref.float(), rtol=0, atol=2e-3)
    # The reference parks padding and non-completing writes in page 0.
    assert torch.equal(cache_tri[0], _small_initial_cache(c, L)[0])
    k_t, v_t = L.read_kv(cache_tri[1:])
    k_r, v_r = L.read_kv(cache_ref[1:])
    assert torch.equal(k_t, k_r) and torch.equal(v_t, v_r)
    assert torch.equal(cache_tri[1:, :, : L.pool_off], cache_ref[1:, :, : L.pool_off])
    p_t, p_r = L.pooled_view(cache_tri)[1:].float(), L.pooled_view(cache_ref)[1:].float()
    torch.testing.assert_close(p_t, p_r, rtol=0, atol=2e-3, equal_nan=True)


@pytest.mark.parametrize("batch", ["prefill-over-budget", "mixed", "decode"])
def test_small_attention_matches_reference(mods, batch):
    ref, tri = mods("reference"), mods("qsa_triton")
    c, L, cache, packed = _small_packed_case(mods, batch)
    args = (c.q, cache, packed, c.table, c.token_to_req, c.gate, c.scale, L)
    want = ref.qsa_sparse_attention_nvfp4_ref(*args)
    got = tri.qsa_sparse_attention_nvfp4(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


def test_small_gather_matches_reference(mods):
    ref, kvt = mods("reference"), mods("kv_nvfp4_triton")
    c, L, cache, _ = _small_packed_case(mods, "mixed")
    pages = c.table[0, :3]
    k_r, v_r = ref.qsa_kv_gather_nvfp4_ref(cache, pages, L)
    k_t, v_t = kvt.qsa_kv_gather_nvfp4(cache, pages, L)
    assert torch.equal(k_t, k_r) and torch.equal(v_t, v_r)


def test_scores_on_split_pooled_cache(mods):
    tri = mods("qsa_triton")
    c = cases.make_case(cases.SMALL_BATCHES["mixed"], dtype=torch.float16, device="cuda")
    args = (c.table, c.token_to_req, c.visible, c.width)
    flat = tri.qsa_index_scores(c.iq, c.pooled, *args)
    split = tri.qsa_index_scores(c.iq, c.pooled.unflatten(-1, (4, -1)), *args)
    torch.testing.assert_close(split, flat, rtol=0, atol=1e-5)
