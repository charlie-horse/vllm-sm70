# SPDX-License-Identifier: Apache-2.0
"""The shared NVFP4 KV cache (vllm_sm70/attention/kv_nvfp4) on CPU:

- the per-head layout: sizes, pack/unpack round trip, the Qwen4 rows
  built on it;
- the torch references: the cache write into upstream's LBNHC view, paged
  attention against SDPA on the dequantized and on the fp16 keys, sliding
  windows over paged blocks whose out-of-window blocks are the null block;
- the Flash-V100 spec for nvfp4 and upstream's hybrid KV plan for Muse
  Glimmer 1.5 at TP 2 (39 sliding-window and 13 global layers);
- the Triton kernels compiled for sm_70.

The kernels' numbers are checked on a GPU in test_kv_nvfp4_gpu.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vllm_sm70.attention.kv_nvfp4 import format as fmt  # noqa: E402
from vllm_sm70.attention.kv_nvfp4 import reference as ref  # noqa: E402

D = 128


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


requires_vllm = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")


@pytest.fixture(autouse=True)
def _stub_stable_libtorch(monkeypatch):
    if not _have_vllm():
        return
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )


def lbnhc_cache(blocks: int, block_size: int, hkv: int, heads, seed=0):
    """Random uint8 cache as upstream's logical [B, H, N, C] view of an
    LBNHC ([B, N, H, C]) allocation."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (blocks, block_size, hkv, heads.head_bytes), generator=g)
    return raw.to(torch.uint8).transpose(1, 2)


# --- layout -----------------------------------------------------------------


def test_head_bytes_for_d128():
    h = fmt.KVHeads(1, D)
    assert (h.side_bytes, h.head_bytes) == (72, 144)
    assert fmt.KVHeads(2, 256).head_bytes == 288
    with pytest.raises(ValueError):
        fmt.KVHeads(1, 120)
    with pytest.raises(ValueError):
        fmt.KVHeads(1, D, k_scale=3.0)


def test_pack_unpack_round_trip():
    h = fmt.KVHeads(2, D)
    g = torch.Generator().manual_seed(1)
    k = torch.randn(5, 2, D, generator=g) * 3
    v = torch.randn(5, 2, D, generator=g)
    rows = h.pack(k, v)
    assert rows.shape == (5, 2, 144) and rows.dtype == torch.uint8
    kd, kc = fmt.nvfp4_quantize(k, h.k_scale)
    assert torch.equal(rows[..., :64], kd) and torch.equal(rows[..., 64:72], kc)
    k2, v2 = h.unpack(rows, torch.float32)
    assert torch.equal(k2, fmt.nvfp4_dequantize(kd, kc, 1.0))
    # Every group's error is at most half its largest E2M1 step (2 * scale)
    # plus the scale's E4M3 rounding.
    for x, y in ((k, k2), (v, v2)):
        amax = x.unflatten(-1, (-1, 16)).abs().amax(-1, keepdim=True)
        err = (x - y).unflatten(-1, (-1, 16)).abs()
        assert bool((err <= amax / 6 * 1.07 + 1e-6).all())


def test_qwen4_rows_use_the_shared_heads():
    from vllm_sm70.models.qwen4_sm70.kv_nvfp4 import PackedKV

    layout = PackedKV(2, 256, 128, 4)
    assert layout.heads == fmt.KVHeads(2, 256)
    assert layout.head_bytes == 288 and layout.raw_off == 576


# --- cache write ------------------------------------------------------------


def test_reshape_and_cache_writes_lbnhc_slots():
    h = fmt.KVHeads(2, D)
    cache = lbnhc_cache(6, 16, 2, h)
    before = cache.clone()
    g = torch.Generator().manual_seed(2)
    k = torch.randn(4, 2, D, generator=g).half()
    v = torch.randn(4, 2, D, generator=g).half()
    slots = torch.tensor([3 * 16 + 5, 0, -1, 5 * 16 + 15])
    ref.reshape_and_cache_ref(k, v, cache, slots, h)
    want = h.pack(k, v)
    for t, s in enumerate(slots.tolist()):
        if s < 0:
            continue
        assert torch.equal(cache[s // 16, :, s % 16], want[t])
    # The row of a token is contiguous in the LBNHC allocation.
    flat = cache.transpose(1, 2).reshape(6, 16, -1)
    assert torch.equal(flat[3, 5], want[0].flatten())
    touched = torch.zeros(6, 16, dtype=torch.bool)
    touched[3, 5] = touched[0, 0] = touched[5, 15] = True
    assert torch.equal(cache.transpose(1, 2)[~touched], before.transpose(1, 2)[~touched])


# --- attention ----------------------------------------------------------------


def _paged_case(seq_lens, query_lens, hkv=2, group=8, block_size=16, seed=0):
    """A shuffled paged cache holding fp16 keys; returns the case's tensors."""
    h = fmt.KVHeads(hkv, D)
    g = torch.Generator().manual_seed(seed)
    width = max(-(-n // block_size) for n in seq_lens)
    blocks = len(seq_lens) * width + 1
    cache = lbnhc_cache(blocks, block_size, hkv, h, seed)
    perm = (torch.randperm(blocks - 1, generator=g) + 1).view(len(seq_lens), width)
    table = perm.to(torch.int32)
    ks, vs = [], []
    for r, n in enumerate(seq_lens):
        k = (torch.randn(n, hkv, D, generator=g) * 2).half()
        v = torch.randn(n, hkv, D, generator=g).half()
        t = torch.arange(n)
        slots = table[r, t // block_size].long() * block_size + t % block_size
        ref.reshape_and_cache_ref(k, v, cache, slots, h)
        ks.append(k)
        vs.append(v)
    M = max(query_lens)
    assert len(set(query_lens)) == 1
    q = torch.randn(len(seq_lens), M, hkv * group, D, generator=g).half()
    return h, cache, table, torch.tensor(seq_lens, dtype=torch.int32), q, ks, vs


def _sdpa(q, k, v, scale, causal, window):
    """fp32 attention of q [M, Hq, D] over the n keys k, v [n, hkv, D]; the
    queries are the last M positions."""
    M, Hq, _ = q.shape
    n = k.shape[0]
    group = Hq // k.shape[1]
    mask = ref.visible(torch.arange(n - M, n), torch.arange(n), causal, window)
    kh = k.float().repeat_interleave(group, 1).transpose(0, 1)
    vh = v.float().repeat_interleave(group, 1).transpose(0, 1)
    out = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(0, 1), kh, vh, attn_mask=mask, scale=scale
    )
    return out.transpose(0, 1)


CASES = [
    # (seq_lens, query_lens, causal, window)
    ([37, 100, 16], [1, 1, 1], True, (-1, -1)),  # decode, full
    ([37, 100, 16], [1, 1, 1], True, (23, 0)),  # decode, window 24
    ([40, 70], [9, 9], True, (-1, -1)),  # prefill on a prefix
    ([40, 70], [9, 9], True, (23, 0)),
    ([40, 70], [40, 70][:1] * 2, True, (23, 0)),  # whole prompt
    ([40, 70], [9, 9], False, (23, 23)),  # non-causal (draft)
]


@pytest.mark.parametrize("seq_lens, query_lens, causal, window", CASES)
def test_paged_attention_is_sdpa_on_the_dequantized_keys(seq_lens, query_lens, causal, window):
    h, cache, table, lens, q, ks, vs = _paged_case(seq_lens, query_lens)
    scale = D**-0.5
    out = ref.paged_attention_ref(
        q, cache, table, lens, h, scale=scale, causal=causal, window=window
    )
    assert out.dtype == torch.float16
    for r in range(len(seq_lens)):
        k, v = h.unpack(h.pack(ks[r], vs[r]), torch.float32)
        want = _sdpa(q[r], k, v, scale, causal, window)
        torch.testing.assert_close(out[r].float(), want, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("seq_lens, query_lens, causal, window", CASES[:4])
def test_paged_attention_is_close_to_fp16_attention(seq_lens, query_lens, causal, window):
    """The 4-bit error bound on unit-variance values: RMS error below 0.1 of
    fp16 attention and cosine similarity above 0.9 per row."""
    h, cache, table, lens, q, ks, vs = _paged_case(seq_lens, query_lens, seed=3)
    scale = D**-0.5
    out = ref.paged_attention_ref(
        q, cache, table, lens, h, scale=scale, causal=causal, window=window
    )
    for r in range(len(seq_lens)):
        want = _sdpa(q[r], ks[r], vs[r], scale, causal, window)
        got = out[r].float()
        assert float((got - want).pow(2).mean().sqrt()) < 0.1
        cos = torch.nn.functional.cosine_similarity(got, want, dim=-1)
        assert float(cos.min()) > 0.9


def test_sliding_window_ignores_freed_blocks():
    """vLLM's sliding-window manager frees blocks behind the window and
    points the table at the null block 0: the output must not change."""
    window = (23, 0)
    h, cache, table, lens, q, _, _ = _paged_case([100, 70], [1, 1], seed=5)
    scale = D**-0.5
    full = ref.paged_attention_ref(q, cache, table, lens, h, scale=scale, window=window)
    freed = table.clone()
    for r, n in enumerate(lens.tolist()):
        first_needed = (n - 1 - window[0]) // 16
        freed[r, :first_needed] = 0
    cache[0] = 255  # garbage in the null block
    out = ref.paged_attention_ref(q, cache, freed, lens, h, scale=scale, window=window)
    assert torch.equal(out, full)


# --- Flash-V100 spec and the hybrid plan ---------------------------------------


GLIMMER = SimpleNamespace(layers=52, window=2048, q_heads=32, kv_heads=2, tp=2)


def _spec(kv_dtype: str, block_size: int = 16):
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    from vllm_sm70.attention.flash_v100.backend import FlashAttnV100Backend

    dtype = torch.uint8 if kv_dtype == "nvfp4" else torch.float16
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=GLIMMER.kv_heads // GLIMMER.tp,
        head_size=D,
        dtype=dtype,
        kv_quant_mode=get_kv_quant_mode(kv_dtype),
    )
    return FlashAttnV100Backend.customize_spec(spec)


@requires_vllm
def test_spec_bytes_per_token():
    nv, fp16 = _spec("nvfp4", 1), _spec("auto", 1)
    assert nv.page_size_bytes == 144 and fp16.page_size_bytes == 512
    # Idempotent: the layer and the worker both customize the spec.
    from vllm_sm70.attention.flash_v100.backend import FlashAttnV100Backend

    assert FlashAttnV100Backend.customize_spec(nv) == nv
    assert _spec("nvfp4", 16).page_size_bytes == 16 * 144


def _glimmer_layer_configs(kv_dtype: str, block_size: int):
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )

    configs = {}
    for i in range(GLIMMER.layers):
        spec = _spec(kv_dtype, block_size)
        if i % 4 == 3:
            configs[f"layers.{i}.attn"] = FullAttentionManager.layer_config(spec)
        else:
            configs[f"layers.{i}.attn"] = SlidingWindowManager.layer_config(
                spec, sliding_window=GLIMMER.window
            )
    return configs


def _plan_config(block_size: int, batched_tokens: int = 8192):
    from vllm.config import CacheConfig

    cache_config = CacheConfig(block_size=block_size, enable_prefix_caching=True)
    cache_config.kv_cache_layout = "LBNHC"
    return SimpleNamespace(
        cache_config=cache_config,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            max_num_batched_tokens=batched_tokens,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, tensor_parallel_size=GLIMMER.tp
        ),
        model_config=SimpleNamespace(max_model_len=1_048_576),
        kv_transfer_config=None,
        speculative_config=None,
        max_in_flight_tokens=batched_tokens,
    )


@requires_vllm
@pytest.mark.parametrize("kv_dtype, per_token", [("nvfp4", 144), ("auto", 512)])
def test_hybrid_plan_four_groups_of_13_with_equal_pages(kv_dtype, per_token):
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    block = 16
    vllm_config = _plan_config(block)
    configs = _glimmer_layer_configs(kv_dtype, block)
    groups = get_kv_cache_groups(vllm_config, configs)
    assert len(groups) == 4
    assert all(len(g.layer_names) == 13 for g in groups)
    kinds = sorted(g.manager_cls.__name__ for g in groups)
    assert kinds == ["FullAttentionManager"] + ["SlidingWindowManager"] * 3
    pages = {s.page_size_bytes for g in groups for s in g.kv_cache_specs.values()}
    assert pages == {block * per_token}
    assert {s.page_size_padded for g in groups for s in g.kv_cache_specs.values()} == {None}
    windows = {getattr(g.manager_config.params, "sliding_window", None) for g in groups}
    assert windows == {None, GLIMMER.window}


@requires_vllm
@pytest.mark.parametrize("batched_tokens", [2048, 8192])
def test_sliding_layers_hold_only_the_window(batched_tokens):
    """A sliding group's blocks per request stay window-sized at any context:
    cdiv(window - 1 + B, block) + 1, while the global group grows with it."""
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    block = 16
    vllm_config = _plan_config(block, batched_tokens)
    groups = get_kv_cache_groups(vllm_config, _glimmer_layer_configs("nvfp4", block))
    for g in groups:
        blocks = g.manager_cls.max_allocated_blocks_per_request(
            g.manager_config, g.block_size, False, vllm_config
        )
        if g.manager_cls.__name__ == "SlidingWindowManager":
            want = math.ceil((GLIMMER.window - 1 + batched_tokens) / block) + 1
            assert blocks == want
        else:
            assert blocks == 1_048_576 // block


# --- compiled for sm_70 ---------------------------------------------------------


def test_kernels_compile_for_sm70():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ops"))
    import _sm70_compile as aot

    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    from vllm_sm70.attention.kv_nvfp4 import kernels

    i32 = "i32"
    write = {
        "k_ptr": "*fp16", "v_ptr": "*fp16", "slot_ptr": "*i64", "cache_ptr": "*u8",
        **dict.fromkeys(("stride_k0", "stride_k1", "stride_v0", "stride_v1", "stride_cb",
                         "stride_ch", "stride_cn", "block_size"), i32),
        **dict.fromkeys(("k_scale", "k_inv6", "v_scale", "v_inv6"), "fp32"),
        "D": 128, "SIDE": 72,
    }  # fmt: skip
    attn = {
        "q_ptr": "*fp16", "cache_ptr": "*u8", "table_ptr": "*i32", "seq_ptr": "*i32",
        "out_ptr": "*fp16", "part_ptr": "*fp32", "stat_ptr": "*fp32",
        **dict.fromkeys(("stride_qg", "stride_qm", "stride_qh", "stride_og", "stride_om",
                         "stride_oh", "stride_cb", "stride_ch", "stride_cn", "stride_bt",
                         "M", "block_size", "left", "right"), i32),
        **dict.fromkeys(("scale", "k_scale", "v_scale"), "fp32"),
        "GROUP": 16, "GROUP_PAD": 16, "D": 128, "SIDE": 72, "BLOCK_N": 16,
    }  # fmt: skip
    merge = {
        "part_ptr": "*fp32", "stat_ptr": "*fp32", "out_ptr": "*fp16",
        "stride_og": i32, "stride_oh": i32, "D": 128, "SPLITS": 8,
    }  # fmt: skip
    for kernel, args, warps in (
        (kernels._write_kernel, write, 1),
        (kernels._attn_kernel, {**attn, "BLOCK_Q": 1, "SPLITS": 8, "CAUSAL": True}, 4),
        (kernels._attn_kernel, {**attn, "BLOCK_Q": 4, "SPLITS": 1, "CAUSAL": True}, 8),
        (kernels._attn_kernel, {**attn, "BLOCK_Q": 4, "SPLITS": 1, "CAUSAL": False}, 8),
        (kernels._merge_kernel, merge, 4),
    ):
        ptx = aot.compile_ptx(kernel, args, num_warps=warps)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
