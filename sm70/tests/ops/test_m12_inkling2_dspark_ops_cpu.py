# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 DSpark draft ops (inkling2_sm70/ops/dspark.py), on CPU: the
torch form of block_attention against dense attention over the unpaged
keys.

The Triton kernels against the torch forms:
test_m12_inkling2_dspark_ops_gpu.py. The sm_70 compile check is in
test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")


def _ops():
    from vllm_sm70.models.inkling2_sm70.ops import dspark

    return dspark


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape, dtype, seed=0, scale=1.0):
    return (torch.randn(*shape, generator=_gen(seed)) * scale).to(dtype)


def _paged(dtype, *, seq_lens, page, kv_heads, d, seed=0):
    """Paged key/value caches with shuffled pages, and their block table."""
    blocks_per = [max(1, -(-s // page)) for s in seq_lens]
    total = sum(blocks_per) + 2
    order = torch.randperm(total, generator=_gen(seed))
    table = torch.zeros(len(seq_lens), max(blocks_per), dtype=torch.int32)
    used = 0
    for r, n in enumerate(blocks_per):
        table[r, :n] = order[used : used + n].int()
        used += n
    keys = _randn(total, page, kv_heads, d, dtype=dtype, seed=seed + 1)
    values = _randn(total, page, kv_heads, d, dtype=dtype, seed=seed + 2)
    return keys, values, table, torch.tensor(seq_lens, dtype=torch.int32)


# --- the torch forms ----------------------------------------------------------------


@pytest.mark.parametrize("window", [0, 13])
def test_block_attention_torch_form_is_dense_attention(window):
    ops = _ops()
    block, heads, kv_heads, d, page = 4, 4, 2, 16, 8
    seq_lens = [21, 4, 40]
    keys, values, table, lens = _paged(
        torch.float32, seq_lens=seq_lens, page=page, kv_heads=kv_heads, d=d, seed=7
    )
    q = _randn(len(seq_lens) * block, heads, d, dtype=torch.float32, seed=9)
    out = torch.empty(q.shape[0], heads * d)
    ops.block_attention(
        q,
        keys,
        values,
        out,
        block_table=table,
        seq_lens=lens,
        block=block,
        window=window,
        kernel=False,
    )
    for r, s in enumerate(seq_lens):
        pos = torch.arange(max(0, s - window) if window else 0, s)
        rows = table[r, pos // page].long()
        k = keys[rows, pos % page].repeat_interleave(heads // kv_heads, 1)
        v = values[rows, pos % page].repeat_interleave(heads // kv_heads, 1)
        qr = q[r * block : (r + 1) * block]
        want = torch.nn.functional.scaled_dot_product_attention(
            qr.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        ).transpose(0, 1)
        got = out[r * block : (r + 1) * block].view(block, heads, d)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
