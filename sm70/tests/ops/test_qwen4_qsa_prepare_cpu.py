# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 QSA step preparation (qwen4_sm70/qsa_prepare_triton.py) on CPU:

- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher of reference.py, unless
  VLLM_SM70_QWEN4_QSA_PREPARE=0.

The kernels' numbers are checked on a GPU in test_qwen4_qsa_prepare_gpu.py.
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
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.qsa_prepare_triton")


def test_kernels_compile_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    tri = _tri()
    consts = {"HALF": 32, "NEOX": True}
    write = {
        "pqk_ptr": "*fp16", "k_ptr": "*fp16", "v_ptr": "*fp16", "slot_ptr": "*i64",
        "pos_ptr": "*i64", "kc_ptr": "*fp16", "vc_ptr": "*fp16", "qw_ptr": "*fp16",
        "cs_ptr": "*fp16", "q_out_ptr": "*fp16",
        **dict.fromkeys(("stride_pq", "stride_k0", "stride_k1", "stride_v0", "stride_v1",
                         "stride_c0", "stride_c1", "stride_c2", "stride_cs", "page_size"), "i32"),
        "eps": "fp32", "HKV": 1, "D": 256, "HI": 4, "DI": 128, **consts,
    }  # fmt: skip
    pool = {
        "slot_ptr": "*i64", "pos_ptr": "*i64", "req_ptr": "*i64", "table_ptr": "*i32",
        "kc_ptr": "*fp16", "vc_ptr": "*fp16", "kw_ptr": "*fp16", "cs_ptr": "*fp16",
        **dict.fromkeys(("stride_bt", "stride_c0", "stride_c1", "stride_c2", "stride_cs",
                         "page_size"), "i32"),
        "eps": "fp32", "mean_ptr": "*fp32", "HKV": 1, "DI": 128, "R": 4, **consts,
    }  # fmt: skip
    for kernel, args in ((tri._write_kernel, write), (tri._pool_kernel, pool)):
        ptx = aot.compile_ptx(kernel, args, num_warps=4)
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []


def test_registers_qsa_prepare_unless_switched_off(monkeypatch):
    names = {}
    monkeypatch.delenv("VLLM_SM70_QWEN4_QSA_PREPARE", raising=False)
    assert _tri().register(names.__setitem__) == ["qsa_prepare", "qsa_prepare_nvfp4"]
    assert names["qsa_prepare"] is _tri().qsa_prepare
    assert names["qsa_prepare_nvfp4"] is _tri().qsa_prepare_nvfp4
    monkeypatch.setenv("VLLM_SM70_QWEN4_QSA_PREPARE", "0")
    assert _tri().register({}.__setitem__) == []
