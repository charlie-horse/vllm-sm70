# SPDX-License-Identifier: Apache-2.0
"""The shared NVFP4 KV kernels (vllm_sm70/attention/kv_nvfp4/kernels.py) on
an SM70 GPU, against the torch references of reference.py, at Muse Glimmer
1.5 sizes per rank at TP 2 (16 query heads, 1 KV head of 128) and at
2 KV heads:

- the cache write: the same bytes as the reference (but for rare division
  ties), padding slots skipped;
- decode with and without split-KV, full and sliding window (2048), long
  contexts over shuffled blocks, also captured in a CUDA graph;
- prefill: causal, sliding window, non-causal with a two-sided window;
- the sliding window ignores freed blocks (the null block 0).

    pytest -m gpu sm70/tests/attention/test_kv_nvfp4_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

D, BS = 128, 16


@pytest.fixture
def kv(monkeypatch):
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
    from vllm_sm70.attention.kv_nvfp4 import format, kernels, reference

    return types.SimpleNamespace(fmt=format, k=kernels, ref=reference)


def _case(kv, seq_lens, hkv, seed=0):
    """A shuffled paged cache (LBNHC) holding each request's keys, written by
    the kernel; block 0 is the null block."""
    heads = kv.fmt.KVHeads(hkv, D)
    g = torch.Generator().manual_seed(seed)
    width = max(-(-n // BS) for n in seq_lens)
    blocks = len(seq_lens) * width + 1
    raw = torch.zeros(blocks, BS, hkv, heads.head_bytes, dtype=torch.uint8)
    cache = raw.cuda().transpose(1, 2)
    table = (torch.randperm(blocks - 1, generator=g) + 1).view(len(seq_lens), width)
    table = table.int().cuda()
    for r, n in enumerate(seq_lens):
        k = (torch.randn(n, hkv, D, generator=g) * 2).half().cuda()
        v = torch.randn(n, hkv, D, generator=g).half().cuda()
        t = torch.arange(n, device="cuda")
        slots = table[r, t // BS].long() * BS + t % BS
        kv.k.reshape_and_cache_nvfp4(k, v, cache, slots, heads)
    return heads, cache, table, torch.tensor(seq_lens, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("hkv", [1, 2])
def test_write_matches_reference(kv, hkv):
    heads = kv.fmt.KVHeads(hkv, D)
    g = torch.Generator().manual_seed(1)
    k = (torch.randn(300, hkv, D, generator=g) * 4).half().cuda()
    v = torch.randn(300, hkv, D, generator=g).half().cuda()
    slots = torch.randperm(40 * BS, generator=g)[:300].cuda()
    slots[7] = -1
    a = torch.zeros(40, BS, hkv, heads.head_bytes, dtype=torch.uint8, device="cuda")
    b = a.clone()
    kv.k.reshape_and_cache_nvfp4(k, v, a.transpose(1, 2), slots, heads)
    kv.ref.reshape_and_cache_ref(k, v, b.transpose(1, 2), slots, heads)
    differ = (a != b).float().mean().item()
    assert differ < 1e-3  # rare division ties
    assert int(a.view(-1, heads.hkv * heads.head_bytes).any(-1).sum()) == 299


def _check(kv, q, heads, cache, table, lens, *, causal=True, window=(-1, -1), splits=1):
    scale = D**-0.5
    out = kv.k.paged_attention_nvfp4(
        q, cache, table, lens, heads, scale=scale, causal=causal, window=window,
        splits=splits,
    )  # fmt: skip
    want = kv.ref.paged_attention_ref(
        q, cache, table, lens, heads, scale=scale, causal=causal, window=window
    )
    torch.testing.assert_close(out, want, atol=3e-3, rtol=3e-3)
    return out


@pytest.mark.parametrize("hkv", [1, 2])
@pytest.mark.parametrize("window", [(-1, -1), (2047, 0)])
@pytest.mark.parametrize("splits", [1, 8])
def test_decode(kv, hkv, window, splits):
    heads, cache, table, lens = _case(kv, [5000, 37, 2048, 2049, 1], hkv)
    q = torch.randn(5, 1, 16 * hkv, D, device="cuda").half()
    _check(kv, q, heads, cache, table, lens, window=window, splits=splits)


@pytest.mark.parametrize("window", [(-1, -1), (2047, 0)])
def test_decode_in_a_cuda_graph(kv, window):
    heads, cache, table, lens = _case(kv, [3000, 700], 1)
    q = torch.randn(2, 1, 16, D, device="cuda").half()
    out = torch.empty_like(q)
    args = dict(scale=D**-0.5, window=window, splits=8, out=out)
    kv.k.paged_attention_nvfp4(q, cache, table, lens, heads, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kv.k.paged_attention_nvfp4(q, cache, table, lens, heads, **args)
    lens.copy_(torch.tensor([2999, 900], device="cuda"))
    graph.replay()
    want = kv.ref.paged_attention_ref(
        q, cache, table, lens, heads, scale=D**-0.5, window=window
    )
    torch.testing.assert_close(out, want, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("hkv", [1, 2])
@pytest.mark.parametrize(
    "causal, window", [(True, (-1, -1)), (True, (2047, 0)), (True, (100, 0)), (False, (63, 63))]
)
@pytest.mark.parametrize("M", [7, 64, 333])
def test_prefill(kv, hkv, causal, window, M):
    heads, cache, table, lens = _case(kv, [3000, 400], hkv, seed=2)
    q = torch.randn(2, M, 16 * hkv, D, device="cuda").half()
    _check(kv, q, heads, cache, table, lens, causal=causal, window=window)


def test_sliding_window_ignores_freed_blocks(kv):
    window = (2047, 0)
    heads, cache, table, lens = _case(kv, [6000, 3000], 1, seed=3)
    q = torch.randn(2, 1, 16, D, device="cuda").half()
    full = _check(kv, q, heads, cache, table, lens, window=window, splits=4)
    freed = table.clone()
    for r, n in enumerate(lens.tolist()):
        freed[r, : (n - 1 - window[0]) // BS] = 0
    cache[0].fill_(0x77)
    out = kv.k.paged_attention_nvfp4(
        q, cache, freed, lens, heads, scale=D**-0.5, window=window, splits=4
    )
    assert torch.equal(out, full)
