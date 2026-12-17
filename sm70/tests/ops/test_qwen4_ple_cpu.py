# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram gather kernel (qwen4_sm70/ple_triton.py) on CPU:

- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher of reference.py.

Its numbers are checked on a GPU in test_qwen4_ple_gpu.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _sm70_compile as aot


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")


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


def _tri():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.ple_triton")


def test_kernel_compiles_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    tri = _tri()
    args = {"table_ptr": "*u8", "ids_ptr": "*i64", "out_ptr": "*fp16",
            "row_bytes": "i32", "n_blocks": "i32", "BB": tri.BLOCKS_PER_PROGRAM}  # fmt: skip
    ptx = aot.compile_ptx(tri._gather_q51_kernel, args, num_warps=4)
    assert ".target sm_70" in ptx
    assert aot.banned_in(ptx) == []


def test_registers_the_gather_op():
    names = {}
    assert _tri().register(names.__setitem__) == ["ngram_q51_gather"]
    assert names["ngram_q51_gather"] is _tri().ngram_q51_gather
