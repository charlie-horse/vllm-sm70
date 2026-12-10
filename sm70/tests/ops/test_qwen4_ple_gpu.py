# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram gather kernel (qwen4_sm70/ple_triton.py) on an SM70
GPU, against ``ngram_q51_gather_ref``:

- the table in GPU memory and as a CUDA view of pinned host memory, the
  way ngram_table.py places it; Qwen4 row size (2048 values);
- the gather captured in a CUDA graph and replayed on new ids.

    pytest -m gpu sm70/tests/ops/test_qwen4_ple_gpu.py
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

ROWS, BLOCKS = 5000, 64  # 64 Q5_1 blocks = 2048 values a row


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
    tri = importlib.import_module("vllm_sm70.models.qwen4_sm70.ple_triton")
    ref = importlib.import_module("vllm_sm70.models.qwen4_gguf.ngram_q51")
    return tri, ref


def _table() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (ROWS, BLOCKS, 24), generator=g, dtype=torch.uint8)
    dm = (torch.rand(ROWS, BLOCKS, 2, generator=g) - 0.5).half()
    raw[..., 0:4] = dm.view(torch.uint8).reshape(ROWS, BLOCKS, 4)
    return raw.reshape(ROWS, BLOCKS * 24)


def _pinned_view(host: torch.Tensor) -> torch.Tensor:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    return get_accelerator_view_from_cpu_tensor(host.pin_memory())


@pytest.mark.parametrize("where", ["device", "pinned-host"])
@pytest.mark.parametrize("n", [1, 16, 4096])
def test_gather_matches_reference(mods, where, n):
    tri, ref = mods
    host = _table()
    table = host.cuda() if where == "device" else _pinned_view(host)
    ids = torch.randint(0, ROWS, (n, 16), device="cuda")
    got = tri.ngram_q51_gather(table, ids)
    want = ref.ngram_q51_gather_ref(host.cuda(), ids)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_cuda_graph_replay(mods):
    tri, ref = mods
    host = _table()
    table = _pinned_view(host)
    ids = torch.randint(0, ROWS, (4, 16), device="cuda")
    tri.ngram_q51_gather(table, ids)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tri.ngram_q51_gather(table, ids)
    ids.copy_(torch.randint(0, ROWS, (4, 16), device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        out, ref.ngram_q51_gather_ref(host.cuda(), ids), rtol=0, atol=0
    )
