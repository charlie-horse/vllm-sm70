# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 Triton QSA select (qwen4_sm70/qsa_select_triton.py) on CPU:

- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher unless VLLM_SM70_QWEN4_QSA_SELECT=0 or
  VLLM_SM70_QWEN4_QSA_INDEXER=0.

The kernels' numbers are checked on a GPU in test_qwen4_qsa_select_gpu.py.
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

SWITCH = "VLLM_SM70_QWEN4_QSA_SELECT"
INDEXER_SWITCH = "VLLM_SM70_QWEN4_QSA_INDEXER"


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


def _sel():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_select_triton")


def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    sel = _sel()
    common = {
        "scores_ptr": "*fp32", "key_ptr": "*i32", "idx_ptr": "*i32", "vis_ptr": "*i32",
        **dict.fromkeys(("stride_in", "width", "n_in", "K", "chunk"), "i32"),
    }  # fmt: skip
    piece = {
        **common, "key_out": "*i32", "idx_out": "*i32", "stride_out": "i32",
        "BLOCK": 4096, "BLOCK_K": 512,
    }  # fmt: skip
    final = {
        **common, "pos_ptr": "*i64", "out_ptr": "*i32", "stride_o": "i32", "S": "i32",
        "R": 4, "BLOCK": 8192, "BLOCK_S": 4096,
    }  # fmt: skip
    for kernel, args in ((sel._piece_kernel, piece), (sel._select_kernel, final)):
        for level in (0, 2):
            ptx = aot.compile_ptx(kernel, {**args, "LEVEL": level}, num_warps=8)
            assert ".target sm_70" in ptx
            assert aot.banned_in(ptx) == []


@pytest.mark.parametrize(
    "env, want",
    [({}, ["qsa_select"]), ({SWITCH: "0"}, []), ({INDEXER_SWITCH: "0"}, [])],
)
def test_register_honours_switches(monkeypatch, env, want):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(INDEXER_SWITCH, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = {}
    assert _sel().register(seen.__setitem__) == want
    if want:
        assert seen["qsa_select"] is _sel().qsa_select


def test_dispatcher_prefers_this_select(monkeypatch):
    ops = importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(INDEXER_SWITCH, raising=False)
    monkeypatch.setattr(ops, "_kernels_loaded", False)
    monkeypatch.setattr(ops, "_KERNELS", {})
    ops._load_kernels()
    assert ops._KERNELS["qsa_select"] is _sel().qsa_select
