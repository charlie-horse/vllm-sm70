# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 QSA step preparation (qwen4_sm70/qsa_prepare_triton.py) on an
SM70 GPU, against ``reference.qsa_prepare_ref`` on the same GPU:

- Qwen4 sizes per rank at TP2: 1 KV head of dim 256, 4 indexer heads of dim
  128, blocks of 4 tokens, pages of 16; a 300-token prefill chunk, decode
  rows and a padding row; queries and every cache page but page 0 match;
- the call captured in a CUDA graph and replayed on new inputs;
- a small case (2 KV heads of 32, 2 indexer heads of 16, pages of 8): a
  prefill chunk, a decode row that completes a block and a padding row,
  NeoX and interleaved RoPE, partial and full rotation.

    pytest -m gpu sm70/tests/ops/test_qwen4_qsa_prepare_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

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
    ref = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    tri = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_prepare_triton")
    return ref, tri


def _case(rot: int, seed: int = 0):
    """Request 0: prefill of positions 0-299; requests 1-3: decode at
    positions 63, 100, 4095; then a padding row."""
    g = torch.Generator().manual_seed(seed)
    pages = 4 * 256 + 1
    table = torch.randperm(pages - 1, generator=g)[: 4 * 256].reshape(4, -1) + 1
    table = table.int()
    dec = [(1, 63), (2, 100), (3, 4095)]
    pos = torch.tensor(list(range(300)) + [p for _, p in dec] + [0])
    req = torch.tensor([0] * 300 + [r for r, _ in dec] + [3])

    def slot(r, p):
        return int(table[r, p // PAGE]) * PAGE + p % PAGE

    slots = [slot(0, p) for p in range(300)] + [slot(r, p) for r, p in dec] + [-1]
    n = len(pos)
    c = {
        "projected_qk": torch.randn(n, (HI + 1) * DI, generator=g).half(),
        "k": torch.randn(n, HKV, D, generator=g).half(),
        "v": torch.randn(n, HKV, D, generator=g).half(),
        "slots": torch.tensor(slots),
        "positions": pos,
        "token_to_req": req,
        "block_table": table,
        "kv": torch.randn(pages, PAGE, HKV + 1, 2 * D, generator=g).half(),
        "q_norm_w": (torch.randn(DI, generator=g) * 0.1).half(),
        "k_norm_w": (torch.randn(DI, generator=g) * 0.1).half(),
        "cos_sin_cache": torch.randn(8192, rot, generator=g),
    }
    c = {k: v.cuda() for k, v in c.items()}
    return c | {"eps": 1e-6, "rot": rot, "neox": True, "ratio": RATIO}


def _run(fn, c, kv=None):
    kv = c["kv"].clone() if kv is None else kv
    key_cache, value_cache = kv.split(D, dim=-1)
    q = fn(
        c["projected_qk"], c["k"], c["v"], c["slots"], c["positions"],
        c["token_to_req"], c["block_table"], key_cache, value_cache,
        c["q_norm_w"], c["k_norm_w"], c["cos_sin_cache"], c["eps"], c["rot"],
        c["neox"], c["ratio"],
    )  # fmt: skip
    return q, kv


@pytest.mark.parametrize("rot", [64, 128])
def test_prepare_matches_reference(mods, rot):
    ref, tri = mods
    c = _case(rot)
    q_ref, kv_ref = _run(ref.qsa_prepare_ref, c)
    q_tri, kv_tri = _run(tri.qsa_prepare, c)
    torch.testing.assert_close(q_tri.float(), q_ref.float(), rtol=0, atol=4e-3)
    torch.testing.assert_close(
        kv_tri[1:].float(), kv_ref[1:].float(), rtol=0, atol=4e-3
    )
    assert torch.equal(kv_tri[0], c["kv"][0])


def test_cuda_graph_replay(mods):
    ref, tri = mods
    c = _case(64)
    dec = {k: (v[300:] if torch.is_tensor(v) and v.shape[:1] == (304,) else v)
           for k, v in c.items()}  # fmt: skip
    kv = c["kv"].clone()
    _run(tri.qsa_prepare, dec, kv)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_out, _ = _run(tri.qsa_prepare, dec, kv)
    new = _case(64, seed=1)
    for name in ("projected_qk", "k", "v"):
        dec[name].copy_(new[name][300:])
    kv.copy_(c["kv"])
    graph.replay()
    torch.cuda.synchronize()
    q_ref, kv_ref = _run(ref.qsa_prepare_ref, dec)
    torch.testing.assert_close(q_out.float(), q_ref.float(), rtol=0, atol=4e-3)
    torch.testing.assert_close(kv[1:].float(), kv_ref[1:].float(), rtol=0, atol=4e-3)


# --- small case ----------------------------------------------------------------

S_PAGE, S_RATIO, S_HKV, S_D, S_HI, S_DI = 8, 4, 2, 32, 2, 16


def _small_case(rot: int, neox: bool):
    """Request 0: prefill of positions 0-9; request 1: decode at position 7
    (completes its second block); then one padding row."""
    g = torch.Generator().manual_seed(rot + neox)
    table = torch.tensor([[3, 5, 0, 0], [6, 2, 0, 0]], dtype=torch.int32)
    pos = torch.tensor(list(range(10)) + [7, 0])
    req = torch.tensor([0] * 10 + [1, 1])

    def slot(r, p):
        return int(table[r, p // S_PAGE]) * S_PAGE + p % S_PAGE

    slots = torch.tensor([slot(0, p) for p in range(10)] + [slot(1, 7), -1])
    n = len(pos)
    kv = torch.randn(10, S_PAGE, S_HKV + 1, 2 * S_D, generator=g).half()
    c = {
        "projected_qk": torch.randn(n, (S_HI + 1) * S_DI, generator=g).half(),
        "k": torch.randn(n, S_HKV, S_D, generator=g).half(),
        "v": torch.randn(n, S_HKV, S_D, generator=g).half(),
        "slots": slots,
        "positions": pos,
        "token_to_req": req,
        "block_table": table,
        "kv": kv,
        "q_norm_w": torch.randn(S_DI, generator=g) * 0.1,
        "k_norm_w": torch.randn(S_DI, generator=g) * 0.1,
        "cos_sin_cache": torch.randn(64, rot, generator=g),
    }
    c = {k: v.cuda() for k, v in c.items()}
    return c | {"eps": 1e-6, "rot": rot, "neox": neox, "ratio": S_RATIO}


def _small_run(fn, c):
    kv = c["kv"].clone()
    key_cache, value_cache = kv.split(S_D, dim=-1)
    q = fn(
        c["projected_qk"], c["k"], c["v"], c["slots"], c["positions"],
        c["token_to_req"], c["block_table"], key_cache, value_cache,
        c["q_norm_w"], c["k_norm_w"], c["cos_sin_cache"], c["eps"], c["rot"],
        c["neox"], c["ratio"],
    )  # fmt: skip
    return q, kv


@pytest.mark.parametrize("rot", [8, S_DI])
@pytest.mark.parametrize("neox", [True, False])
def test_small_prepare_matches_reference(mods, rot, neox):
    ref, tri = mods
    c = _small_case(rot, neox)
    q_ref, kv_ref = _small_run(ref.qsa_prepare_ref, c)
    q_tri, kv_tri = _small_run(tri.qsa_prepare, c)
    torch.testing.assert_close(q_tri.float(), q_ref.float(), rtol=0, atol=2e-3)
    # The reference parks padding and non-completing writes in page 0.
    torch.testing.assert_close(kv_tri[1:].float(), kv_ref[1:].float(), rtol=0, atol=2e-3)
    assert torch.equal(kv_tri[0], c["kv"][0])
    # Request 1's block at positions 4-7 starts on page 6, row 4.
    assert not torch.equal(kv_tri[6, 4, S_HKV, S_D:], c["kv"][6, 4, S_HKV, S_D:])
