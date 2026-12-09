# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention on torch SDPA (qwen4_sm70/qsa_sdpa.py) on an SM70
GPU, against the Triton sparse-attention kernel (qsa_triton.py) at Qwen4
sizes: a prefill chunk past the 2048-token budget and a mixed batch.

    pytest -m gpu sm70/tests/ops/test_qwen4_qsa_sdpa_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _qwen4_qsa as cases

pytestmark = pytest.mark.gpu

BATCHES = {
    "prefill-chunk": [(6000, 2048)],
    "mixed": [(4100, 300), (12000, 1), (40, 40)],
}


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
    ref = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_torch")
    tri = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_triton")
    sdpa = importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_sdpa")
    return ref, tri, sdpa


@pytest.mark.parametrize("batch", sorted(BATCHES))
def test_sdpa_matches_triton(mods, batch):
    ref, tri, sdpa = mods
    c = cases.make_case(BATCHES[batch], dims=cases.QWEN4, page_size=64, device="cuda")
    s = ref.qsa_index_scores_ref(
        c.iq, c.pooled, c.table, c.token_to_req, c.visible, c.width
    )
    p = tri.qsa_select(s, c.visible, c.positions, c.dims.token_topk, c.dims.R)
    args = (c.q, c.k_cache, c.v_cache, p, c.table, c.token_to_req, c.gate, c.scale)
    want = tri.qsa_sparse_attention(*args)
    got = sdpa.qsa_sparse_attention_sdpa(*args)
    assert not got.isnan().any()
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-3)
