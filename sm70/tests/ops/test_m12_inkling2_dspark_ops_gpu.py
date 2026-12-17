# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 DSpark draft ops (inkling2_sm70/ops/dspark.py) on an SM70 GPU.

The Triton kernels against the torch forms of the same ops on the same GPU,
in fp32 within 1e-5 and in fp16 within 2e-3 of the largest reference value:
ragged widths, GQA, a window that starts inside a page, a key range that
crosses pages, an empty request. The torch form of block_attention is
checked in test_m12_inkling2_dspark_ops_cpu.py.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_dspark_ops_gpu.py
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

DTYPES = [
    pytest.param(torch.float32, 1e-5, id="fp32"),
    pytest.param(torch.float16, 2e-3, id="fp16"),
]


@pytest.fixture
def ops(monkeypatch):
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
    monkeypatch.delenv("VLLM_SM70_INKLING_DSPARK_KERNELS", raising=False)
    from vllm_sm70.models.inkling2_sm70 import dspark
    from vllm_sm70.models.inkling2_sm70.ops import dspark as dspark_ops

    assert dspark.kernels_on(torch.zeros(1, device="cuda"))
    return dspark_ops


def _err(got: torch.Tensor, want: torch.Tensor) -> float:
    assert torch.isfinite(got).all()
    scale = max(1.0, want.float().abs().max().item())
    return (got.float() - want.float()).abs().max().item() / scale


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape, dtype, seed=0, scale=1.0):
    """Drawn on the CPU, then moved to the GPU."""
    return (torch.randn(*shape, generator=_gen(seed)) * scale).to(dtype).cuda()


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize(("rows", "taps", "hidden"), [(1, 3, 64), (5, 3, 200)])
def test_mix_rmsnorm(ops, dtype, tol, rows, taps, hidden):
    x = _randn(rows, taps, hidden, dtype=dtype, scale=3.0)
    alpha = torch.softmax(torch.randn(taps, generator=_gen(1)), -1).cuda()
    weight = _randn(hidden, dtype=dtype, seed=2)
    got = ops.mix_rmsnorm(x, alpha, weight, 1e-6, kernel=True)
    want = ops.mix_rmsnorm(x, alpha, weight, 1e-6, kernel=False)
    assert _err(got, want) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize(("nq", "nk"), [(4, 2), (0, 2)], ids=["qk", "k_only"])
def test_qk_norm_rope(ops, dtype, tol, nq, nk):
    d, tokens = 16, 6
    cos_sin = ops.rope_cache(d, 64, 10000.0).cuda()
    positions = torch.tensor([0, 1, 7, 30, 31, 63], device="cuda")
    # A strided view, like the K half of the packed context K/V.
    packed = _randn(tokens, 2 * (nq + 2 * nk) * d, dtype=dtype, scale=2.0)
    q_w = _randn(d, dtype=dtype, seed=3)
    k_w = _randn(d, dtype=dtype, seed=4)
    got, want = packed.clone(), packed.clone()
    view = slice(0, (nq + 2 * nk) * d)
    ops.qk_norm_rope_(got[:, view], positions, q_w, k_w, cos_sin, nq, nk, 1e-6)
    ops.qk_norm_rope_(
        want[:, view], positions, q_w, k_w, cos_sin, nq, nk, 1e-6, kernel=False
    )
    assert _err(got, want) <= tol
    rest = slice((nq + nk) * d, None)
    assert torch.equal(got[:, rest], packed[:, rest])


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
def test_rope(ops, dtype, tol):
    d = 32
    cos_sin = ops.rope_cache(d, 128, 10000.0).cuda()
    positions = torch.tensor([3, 0, 127], device="cuda")
    x = _randn(3, 5, d, dtype=dtype)
    got, want = x.clone(), x.clone()
    ops.rope_(got, positions, cos_sin)
    ops.rope_(want, positions, cos_sin, kernel=False)
    assert _err(got, want) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize("n", [64, 1100])
def test_silu_and_mul(ops, dtype, tol, n):
    x = _randn(3, 2 * n, dtype=dtype, scale=4.0)
    assert _err(ops.silu_and_mul(x), ops.silu_and_mul(x, kernel=False)) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
def test_add_softcap(ops, dtype, tol):
    a = _randn(3, 1500, dtype=dtype, scale=20.0)
    b = _randn(3, 1500, dtype=dtype, seed=1, scale=5.0)
    got = ops.add_softcap(a, b, 30.0)
    assert got.dtype == torch.float32
    assert _err(got, ops.add_softcap(a, b, 30.0, kernel=False)) <= tol
    assert got.abs().max() < 30.0


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
def test_markov_gate(ops, dtype, tol):
    raw = (torch.randn(4, 3 * 16, generator=_gen(0)) * 3).cuda()
    state = _randn(4, 16, dtype=dtype, seed=1)
    got = ops.markov_gate(raw, state)
    want = ops.markov_gate(raw, state, kernel=False)
    for g, w in zip(got, want, strict=True):
        assert g.dtype == dtype and _err(g, w) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize("window", [0, 13])
def test_block_attention(ops, dtype, tol, window):
    from test_m12_inkling2_dspark_ops_cpu import _paged

    block, heads, kv_heads, d, page = 4, 4, 2, 16, 8
    seq_lens = [21, 0, 4, 40]
    keys, values, table, lens = (
        t.cuda()
        for t in _paged(dtype, seq_lens=seq_lens, page=page, kv_heads=kv_heads, d=d)
    )
    q = _randn(len(seq_lens) * block, heads, d, dtype=dtype, seed=5)
    got = torch.full(
        (q.shape[0], heads * d), float("nan"), dtype=dtype, device="cuda"
    )
    want = got.clone()
    kw = {"block_table": table, "seq_lens": lens, "block": block, "window": window}
    ops.block_attention(q, keys, values, got, **kw)
    ops.block_attention(q, keys, values, want, **kw, kernel=False)
    assert _err(got, want) <= tol
    assert torch.equal(got[block : 2 * block], torch.zeros_like(got[:block]))
