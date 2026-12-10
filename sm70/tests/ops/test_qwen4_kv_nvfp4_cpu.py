# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 NVFP4 KV cache (qwen4_sm70/kv_nvfp4.py) on CPU:

- the format: E4M3 codes equal torch's float8_e4m3fn cast, E2M1 rounds to
  nearest (ties to even), quantize-dequantize error bounds, zeros, nibble
  order, per-tensor scales;
- the row layout: sizes for Qwen4-35B-A3B at TP 2, disjoint sections,
  K/V, raw key and pooled key round trips through rows;
- the packed reference ops against the fp16 ones (qsa_prepare, sparse
  attention, the SDPA prefill);
- the Triton kernels through Triton's interpreter against those references,
  in a child pytest with TRITON_INTERPRET=1 (test_interpreted_suite), and
  compiled for sm_70.
"""

from __future__ import annotations

import importlib
import importlib.util
import itertools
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


def _mod(name):
    return importlib.import_module(f"vllm_sm70.models.qwen4_sm70.{name}")


# --- format ------------------------------------------------------------------


def test_e4m3_matches_torch_float8():
    fp4 = _mod("kv_nvfp4")
    g = torch.Generator().manual_seed(0)
    x = torch.cat(
        [
            torch.rand(20000, generator=g) * 448,
            torch.rand(20000, generator=g) * 2.0**-5,  # subnormal range
            torch.tensor([0.0, 2.0**-9, 2.0**-10, 2.0**-6, 448.0]),
        ]
    )
    want = x.to(torch.float8_e4m3fn)
    code = fp4.e4m3_encode(x)
    assert torch.equal(code, want.view(torch.uint8))
    assert torch.equal(fp4.e4m3_decode(code), want.float())
    assert int(fp4.e4m3_encode(torch.tensor([1e6]))) == 0x7E  # clamped to 448


def test_e2m1_rounds_to_nearest_ties_to_even():
    fp4 = _mod("kv_nvfp4")
    grid = torch.tensor(fp4.E2M1_VALUES)
    assert torch.equal(fp4.e2m1_decode(fp4.e2m1_encode(grid)), grid)
    assert torch.equal(fp4.e2m1_decode(fp4.e2m1_encode(-grid[1:])), -grid[1:])
    mids = (grid[1:] + grid[:-1]) / 2  # ties go to the even code
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert torch.equal(fp4.e2m1_decode(fp4.e2m1_encode(mids)), want)
    assert float(fp4.e2m1_decode(fp4.e2m1_encode(torch.tensor([9.0])))) == 6.0
    x = torch.linspace(-7, 7, 2001)
    got = fp4.e2m1_decode(fp4.e2m1_encode(x))
    full = torch.cat([-grid.flip(0), grid])
    best = (x[:, None] - full[None, :]).abs().min(1).values
    inside = x.abs() <= 6
    assert torch.equal((got - x).abs()[inside], best[inside])


@pytest.mark.parametrize("scale", [1.0, 2.0**-4, 8.0])
def test_quantize_error_bounds(scale):
    """Per value: at most half a step of the 4-bit grid times the group's
    scale (one step: 4 to 6), or the clamp past a scale rounded down."""
    fp4 = _mod("kv_nvfp4")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 256, generator=g) * torch.logspace(-2, 2, 512)[:, None]
    data, sc = fp4.nvfp4_quantize(x, scale)
    assert data.shape == (512, 128) and sc.shape == (512, 16)
    assert data.dtype == sc.dtype == torch.uint8
    y = fp4.nvfp4_dequantize(data, sc, scale)
    s = (fp4.e4m3_decode(sc) * scale).repeat_interleave(16, -1)
    amax = x.abs().unflatten(-1, (16, 16)).amax(-1).repeat_interleave(16, -1)
    bound = torch.maximum(s, amax - 6 * s) + 1e-6 * amax
    assert ((y - x).abs() <= bound).all()
    # Rows whose group scales are all E4M3 normals, none clamped.
    rel = (y - x).norm(dim=-1) / x.norm(dim=-1)
    normal = (amax.min(-1).values >= 6 * 2.0**-6 * scale) & (
        amax.max(-1).values <= 6 * 448 * scale
    )
    assert normal.sum() > 100 and rel[normal].max() < 0.12, rel[normal].max()


def test_zero_groups_nibble_order_and_scale():
    fp4 = _mod("kv_nvfp4")
    x = torch.zeros(32)
    x[16], x[17] = 6.0, -1.0  # group 1: amax 6, scale 1
    data, sc = fp4.nvfp4_quantize(x, 1.0)
    assert sc.tolist() == [0, 0x38]  # 0, then E4M3 of 1.0
    assert data[:8].tolist() == [0] * 8
    assert data[8] == 0x7 | (0xA << 4)  # low nibble: +6, high: -1
    assert torch.equal(fp4.nvfp4_dequantize(data, sc, 1.0), x)
    with pytest.raises(ValueError):
        fp4.PackedKV(1, 256, 128, 4, k_scale=3.0)


# --- layout ------------------------------------------------------------------


@pytest.mark.parametrize("index_fp4, row", [(False, 608), (True, 448)])
def test_qwen4_row_bytes(index_fp4, row):
    """Qwen4-35B-A3B at TP 2: 1 KV head of 256, indexer key 128, R 4. The
    fp16 cache takes 2 * 2 * 256 * 2 = 2048 bytes per token."""
    L = _mod("kv_nvfp4").PackedKV(1, 256, 128, 4, index_fp4=index_fp4)
    assert L.row_bytes == row and L.row_bytes % 32 == 0 and L.pool_off % 16 == 0
    spans = [(h * L.head_bytes, (h + 1) * L.head_bytes) for h in range(L.hkv)]
    spans += [(L.raw_off, L.raw_off + L.raw_bytes), (L.pool_off, L.pool_off + 2 * L.pool_dims)]
    for (_, a1), (b0, _) in itertools.pairwise(spans):
        assert a1 <= b0
    assert spans[-1][1] <= L.row_bytes and L.raw_off % 2 == 0 and L.pool_off % 2 == 0


@pytest.mark.parametrize("index_fp4", [False, True])
def test_rows_round_trip(index_fp4):
    fp4 = _mod("kv_nvfp4")
    L = fp4.PackedKV(2, 64, 32, 4, index_fp4=index_fp4)
    g = torch.Generator().manual_seed(2)
    cache = torch.zeros(3, 8, L.row_bytes, dtype=torch.uint8)
    pg, row = torch.tensor([1, 1, 2, 2]), torch.tensor([0, 5, 3, 7])
    k, v = torch.randn(2, 4, 2, 64, generator=g).half()
    raw = torch.randn(4, 32, generator=g).half()
    L.write_kv(cache, pg, row, k, v)
    L.write_raw(cache, pg, row, raw)
    kk, vv = L.read_kv(cache[pg, row])

    def trip(x, s):
        return fp4.nvfp4_dequantize(*fp4.nvfp4_quantize(x, s), s)

    assert torch.equal(kk.float(), trip(k, 1.0)) and torch.equal(vv.float(), trip(v, 1.0))
    want_raw = trip(raw, 1.0) if index_fp4 else raw.float()
    assert torch.equal(L.read_raw(cache, pg, row), want_raw)
    # A pooled key spread over a block's 4 rows reads back through the view.
    pooled = torch.randn(2, 32, generator=g).half()
    L.write_pooled(cache, torch.tensor([1, 2]), torch.tensor([4, 0]), pooled)
    view = L.pooled_view(cache)
    assert view.shape == (3, 2, 4, 8)
    assert torch.equal(view[1, 1].flatten(), pooled[0])
    assert torch.equal(view[2, 0].flatten(), pooled[1])
    # The pooled shares did not touch K, V or the raw keys.
    assert torch.equal(L.read_kv(cache[pg, row])[0], kk)
    assert torch.equal(L.read_raw(cache, pg, row), want_raw)


# --- packed reference ops vs fp16 ones ----------------------------------------

PAGE, RATIO, HKV, D, HI, DI = 8, 4, 2, 32, 2, 16


def _prepare_case(seed=0):
    """Request 0: prefill of positions 0-9; request 1: decode at position 7
    (completes its second block); then one padding row."""
    g = torch.Generator().manual_seed(seed)
    table = torch.tensor([[3, 5, 0, 0], [6, 2, 0, 0]], dtype=torch.int32)
    pos = torch.tensor(list(range(10)) + [7, 0])
    req = torch.tensor([0] * 10 + [1, 1])

    def slot(r, p):
        return int(table[r, p // PAGE]) * PAGE + p % PAGE

    slots = torch.tensor([slot(0, p) for p in range(10)] + [slot(1, 7), -1])
    n = len(pos)
    return {
        "projected_qk": torch.randn(n, (HI + 1) * DI, generator=g).half(),
        "k": torch.randn(n, HKV, D, generator=g).half(),
        "v": torch.randn(n, HKV, D, generator=g).half(),
        "slots": slots, "positions": pos, "token_to_req": req, "block_table": table,
        "q_norm_w": torch.randn(DI, generator=g) * 0.1,
        "k_norm_w": torch.randn(DI, generator=g) * 0.1,
        "cos_sin_cache": torch.randn(64, DI, generator=g),
        "eps": 1e-6, "rot": DI, "neox": True, "ratio": RATIO,
        # Raw indexer keys of earlier steps, in every row.
        "old_raw": torch.randn(10, PAGE, DI, generator=g).half(),
    }  # fmt: skip


def _prepare_args(c):
    head = [c[k] for k in ("projected_qk", "k", "v", "slots", "positions", "token_to_req", "block_table")]
    tail = [c[k] for k in ("q_norm_w", "k_norm_w", "cos_sin_cache", "eps", "rot", "neox", "ratio")]
    return head, tail


def _initial_cache(c, layout):
    cache = torch.full((10, PAGE, layout.row_bytes), 0xFF, dtype=torch.uint8)
    pg, row = torch.meshgrid(torch.arange(10), torch.arange(PAGE), indexing="ij")
    layout.write_raw(cache, pg.flatten(), row.flatten(), c["old_raw"].flatten(0, 1))
    return cache


def _run_packed(fn, c, layout):
    cache = _initial_cache(c, layout)
    head, tail = _prepare_args(c)
    q = fn(*head, cache, *tail, layout)
    return q, cache


def test_packed_prepare_matches_fp16_prepare():
    """Same queries; rows hold NVFP4 of k and v, the fp16 raw key, and the
    pooled key the fp16 cache holds."""
    ref, fp4 = _mod("reference"), _mod("kv_nvfp4")
    c = _prepare_case()
    L = fp4.PackedKV(HKV, D, DI, RATIO)
    q_pk, cache = _run_packed(ref.qsa_prepare_nvfp4_ref, c, L)
    kv = torch.zeros(10, PAGE, HKV + 1, 2 * D).half()
    key_cache, value_cache = kv.split(D, dim=-1)
    key_cache[:, :, HKV, :DI] = c["old_raw"]
    head, tail = _prepare_args(c)
    q16 = ref.qsa_prepare_ref(*head, key_cache, value_cache, *tail)
    assert torch.equal(q_pk, q16)
    live = c["slots"] >= 0
    pg, row = c["slots"][live] // PAGE, c["slots"][live] % PAGE
    k, v = L.read_kv(cache[pg, row])
    assert torch.equal(k.float(), fp4.nvfp4_dequantize(*fp4.nvfp4_quantize(c["k"][live], 1.0), 1.0))
    assert torch.equal(v.float(), fp4.nvfp4_dequantize(*fp4.nvfp4_quantize(c["v"][live], 1.0), 1.0))
    assert torch.equal(L.read_raw(cache, pg, row).half(), key_cache[pg, row, HKV, :DI])
    view = L.pooled_view(cache)
    for p, r in ((3, 0), (3, 4), (6, 4)):  # the three completed blocks
        assert torch.equal(view[p, r // RATIO].flatten(), value_cache[p, r, HKV, :DI])


def _packed_kv_case(batch, dtype=torch.float16, index_fp4=False):
    """A _qwen4_qsa case plus its packed cache (pages no request owns stay
    0xFF bytes) and a selection."""
    ref, fp4 = _mod("reference"), _mod("kv_nvfp4")
    c = cases.make_case(cases.SMALL_BATCHES[batch], dtype=dtype)
    d = c.dims
    L = fp4.PackedKV(d.Hkv, d.D, d.Di, d.R, index_fp4=index_fp4)
    pages, page = c.k_cache.shape[:2]
    cache = torch.full((pages, page, L.row_bytes), 0xFF, dtype=torch.uint8)
    owned = ~c.k_cache.isnan().flatten(2).any(-1)
    pg, row = owned.nonzero(as_tuple=True)
    L.write_kv(cache, pg, row, c.k_cache[pg, row], c.v_cache[pg, row])
    scores = ref.qsa_index_scores_ref(c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width)
    packed = ref.qsa_select_ref(scores, c.visible, c.positions, d.token_topk, d.R)
    return c, L, cache, packed


@pytest.mark.parametrize("batch", sorted(cases.SMALL_BATCHES))
def test_packed_attention_is_fp16_attention_on_rounded_kv(batch):
    ref = _mod("reference")
    c, L, cache, packed = _packed_kv_case(batch)
    got = ref.qsa_sparse_attention_nvfp4_ref(
        c.q, cache, packed, c.table, c.token_to_req, c.gate, c.scale, L
    )
    k, v = L.read_kv(cache)
    want = ref.qsa_sparse_attention_ref(c.q, k, v, packed, c.table, c.token_to_req, c.gate, c.scale)
    assert torch.equal(got, want)
    exact = _mod("qsa_torch").qsa_sparse_attention_ref(
        c.q, c.k_cache, c.v_cache, packed, c.table, c.token_to_req, c.gate, c.scale
    )
    err = (got.float() - exact.float()).norm() / exact.float().norm()
    assert err < 0.15, err


@pytest.mark.parametrize("batch", ["prefill-over-budget", "mixed"])
def test_sdpa_reads_the_packed_cache(batch, monkeypatch):
    ref, sdpa = _mod("reference"), _mod("qsa_sdpa")
    monkeypatch.setattr(sdpa, "ROW_CHUNK", 16)
    c, L, cache, packed = _packed_kv_case(batch, dtype=torch.float32)
    args = (packed, c.table, c.token_to_req, c.gate, c.scale)
    got = sdpa.qsa_sparse_attention_sdpa(c.q, cache, None, *args, layout=L)
    want = ref.qsa_sparse_attention_nvfp4_ref(c.q, cache, *args, L)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_split_pooled_cache_scores_like_the_flat_one():
    ref = _mod("reference")
    c = cases.make_case(cases.SMALL_BATCHES["mixed"], dtype=torch.float32)
    args = (c.table, c.token_to_req, c.visible, c.width)
    flat = ref.qsa_index_scores_ref(c.iq, c.pooled, *args)
    split = ref.qsa_index_scores_ref(c.iq, c.pooled.unflatten(-1, (4, -1)), *args)
    assert torch.equal(flat, split)


# --- Triton kernels, interpreted -------------------------------------------------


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
    assert passed and int(passed.group(1)) >= 7, summary
    assert "skipped" not in summary, summary


@interpreted
@pytest.mark.parametrize("index_fp4", [False, True])
def test_interp_prepare_matches_reference(index_fp4):
    ref, tri, fp4 = _mod("reference"), _mod("qsa_prepare_triton"), _mod("kv_nvfp4")
    c = _prepare_case(seed=3)
    L = fp4.PackedKV(HKV, D, DI, RATIO, index_fp4=index_fp4)
    q_ref, cache_ref = _run_packed(ref.qsa_prepare_nvfp4_ref, c, L)
    q_tri, cache_tri = _run_packed(tri.qsa_prepare_nvfp4, c, L)
    torch.testing.assert_close(q_tri.float(), q_ref.float(), rtol=0, atol=2e-3)
    # The reference parks padding and non-completing writes in page 0.
    assert torch.equal(cache_tri[0], _initial_cache(c, L)[0])
    k_t, v_t = L.read_kv(cache_tri[1:])
    k_r, v_r = L.read_kv(cache_ref[1:])
    assert torch.equal(k_t, k_r) and torch.equal(v_t, v_r)
    assert torch.equal(cache_tri[1:, :, : L.pool_off], cache_ref[1:, :, : L.pool_off])
    p_t, p_r = L.pooled_view(cache_tri)[1:].float(), L.pooled_view(cache_ref)[1:].float()
    torch.testing.assert_close(p_t, p_r, rtol=0, atol=2e-3, equal_nan=True)


@interpreted
@pytest.mark.parametrize("batch", ["prefill-over-budget", "mixed", "decode"])
def test_interp_attention_matches_reference(batch):
    ref, tri = _mod("reference"), _mod("qsa_triton")
    c, L, cache, packed = _packed_kv_case(batch)
    args = (c.q, cache, packed, c.table, c.token_to_req, c.gate, c.scale, L)
    want = ref.qsa_sparse_attention_nvfp4_ref(*args)
    got = tri.qsa_sparse_attention_nvfp4(*args)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)


@interpreted
def test_interp_gather_matches_reference():
    ref, tri = _mod("reference"), _mod("kv_nvfp4_triton")
    c, L, cache, _ = _packed_kv_case("mixed")
    pages = c.table[0, :3]
    k_r, v_r = ref.qsa_kv_gather_nvfp4_ref(cache, pages, L)
    k_t, v_t = tri.qsa_kv_gather_nvfp4(cache, pages, L)
    assert torch.equal(k_t, k_r) and torch.equal(v_t, v_r)


@interpreted
def test_interp_scores_on_split_pooled_cache():
    tri = _mod("qsa_triton")
    c = cases.make_case(cases.SMALL_BATCHES["mixed"], dtype=torch.float16)
    args = (c.table, c.token_to_req, c.visible, c.width)
    flat = tri.qsa_index_scores(c.iq, c.pooled, *args)
    split = tri.qsa_index_scores(c.iq, c.pooled.unflatten(-1, (4, -1)), *args)
    torch.testing.assert_close(split, flat, rtol=0, atol=1e-5)


# --- compiled for sm_70 ----------------------------------------------------------


def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    prep, qsa, kvt = _mod("qsa_prepare_triton"), _mod("qsa_triton"), _mod("kv_nvfp4_triton")
    i32 = "i32"
    write = {
        "pqk_ptr": "*fp16", "k_ptr": "*fp16", "v_ptr": "*fp16", "slot_ptr": "*i64",
        "pos_ptr": "*i64", "c8_ptr": "*u8", "c16_ptr": "*fp16", "qw_ptr": "*fp16",
        "cs_ptr": "*fp16", "q_out_ptr": "*fp16",
        **dict.fromkeys(("stride_pq", "stride_k0", "stride_k1", "stride_v0", "stride_v1",
                         "stride_c0", "stride_c1", "stride_cs", "page_size"), i32),
        **dict.fromkeys(("eps", "k_scale", "k_inv6", "v_scale", "v_inv6", "i_scale",
                         "i_inv6"), "fp32"),
        "HKV": 1, "D": 256, "HI": 4, "DI": 128, "HALF": 32, "NEOX": True,
        "HEAD_BYTES": 288, "SIDE": 144, "RAW_OFF": 288, "INDEX_FP4": True,
    }  # fmt: skip
    pool = {
        "slot_ptr": "*i64", "pos_ptr": "*i64", "req_ptr": "*i64", "table_ptr": "*i32",
        "c8_ptr": "*u8", "c16_ptr": "*fp16", "kw_ptr": "*fp16", "cs_ptr": "*fp16",
        **dict.fromkeys(("stride_bt", "stride_c0", "stride_c1", "stride_cs", "page_size"), i32),
        "eps": "fp32", "i_scale": "fp32", "mean_ptr": "*fp32",
        "DI": 128, "R": 4, "HALF": 32, "NEOX": True, "RAW_OFF": 288, "POOL_OFF": 360,
        "INDEX_FP4": True,
    }  # fmt: skip
    attn = {
        "q_ptr": "*fp16", "k_ptr": "*u8", "v_ptr": "*u8", "packed_ptr": "*i32",
        "table_ptr": "*i32", "req_ptr": "*i32", "gate_ptr": "*fp16", "out_ptr": "*fp16",
        "part_ptr": "*fp32", "stat_ptr": "*fp32",
        **dict.fromkeys(("stride_q0", "stride_q1", "stride_kp", "stride_ks", "stride_kh",
                         "stride_vp", "stride_vs", "stride_vh", "stride_p0", "stride_bt",
                         "stride_g0", "stride_g1", "stride_o0", "stride_o1", "page_size"), i32),
        "scale": "fp32", "S": i32, "chunk": i32, "GROUP": 8, "GROUP_PAD": 16, "D": 256,
        "BLOCK_N": 16, "SPLITS": 4, "k_scale": "fp32", "v_scale": "fp32", "FP4": True,
    }  # fmt: skip
    gather = {
        "cache_ptr": "*u8", "pages_ptr": "*i64", "k_ptr": "*fp16", "v_ptr": "*fp16",
        "stride_cp": i32, "stride_cs": i32, "page_size": i32, "k_scale": "fp32",
        "v_scale": "fp32", "HKV": 1, "D": 256, "HEAD_BYTES": 288, "SIDE": 144,
    }  # fmt: skip
    for kernel, args, warps in (
        (prep._write_fp4_kernel, write, 4),
        (prep._pool_fp4_kernel, pool, 4),
        (qsa._sparse_attention_kernel, attn, 8),
        (kvt._gather_kernel, gather, 4),
    ):
        ptx = aot.compile_ptx(kernel, args, num_warps=warps)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
