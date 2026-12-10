# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 QSA step preparation (qwen4_sm70/qsa_prepare_triton.py) on CPU:

- through Triton's interpreter against ``reference.qsa_prepare_ref``, in a
  child pytest with TRITON_INTERPRET=1 (test_interpreted_suite): a prefill
  chunk and a decode row that completes a block, a padding row, NeoX and
  interleaved RoPE, partial and full rotation; queries and every cache page
  but page 0 (the null block) must match;
- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher of reference.py, unless
  VLLM_SM70_QWEN4_QSA_PREPARE=0.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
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

INTERPRETED = os.environ.get("TRITON_INTERPRET") == "1"
interpreted = pytest.mark.skipif(not INTERPRETED, reason="interpreted child run only")
PAGE, RATIO, HKV, D, HI, DI = 8, 4, 2, 32, 2, 16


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


def _ref():
    return importlib.import_module("vllm_sm70.models.qwen4_sm70.reference")


def _case(rot: int, neox: bool):
    """Request 0: prefill of positions 0-9; request 1: decode at position 7
    (completes its second block); then one padding row."""
    g = torch.Generator().manual_seed(rot + neox)
    table = torch.tensor([[3, 5, 0, 0], [6, 2, 0, 0]], dtype=torch.int32)
    pos = torch.tensor(list(range(10)) + [7, 0])
    req = torch.tensor([0] * 10 + [1, 1])

    def slot(r, p):
        return int(table[r, p // PAGE]) * PAGE + p % PAGE

    slots = torch.tensor([slot(0, p) for p in range(10)] + [slot(1, 7), -1])
    n = len(pos)
    kv = torch.randn(10, PAGE, HKV + 1, 2 * D, generator=g).half()
    return {
        "projected_qk": torch.randn(n, (HI + 1) * DI, generator=g).half(),
        "k": torch.randn(n, HKV, D, generator=g).half(),
        "v": torch.randn(n, HKV, D, generator=g).half(),
        "slots": slots,
        "positions": pos,
        "token_to_req": req,
        "block_table": table,
        "kv": kv,
        "q_norm_w": torch.randn(DI, generator=g) * 0.1,
        "k_norm_w": torch.randn(DI, generator=g) * 0.1,
        "cos_sin_cache": torch.randn(64, rot, generator=g),
        "eps": 1e-6,
        "rot": rot,
        "neox": neox,
        "ratio": RATIO,
    }


def _run(fn, c):
    kv = c["kv"].clone()
    key_cache, value_cache = kv.split(D, dim=-1)
    q = fn(
        c["projected_qk"], c["k"], c["v"], c["slots"], c["positions"],
        c["token_to_req"], c["block_table"], key_cache, value_cache,
        c["q_norm_w"], c["k_norm_w"], c["cos_sin_cache"], c["eps"], c["rot"],
        c["neox"], c["ratio"],
    )  # fmt: skip
    return q, kv


def test_interpreted_suite():
    """Run this module again with TRITON_INTERPRET=1 and require the
    interpreted cases to pass, none skipped."""
    if INTERPRETED:
        pytest.skip("this is the interpreted child run")
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider",
         "-m", "not gpu", "-k", "interp_"],
        env=env, capture_output=True, text=True, timeout=1800, check=False,
    )  # fmt: skip
    tail = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, tail
    summary = proc.stdout.strip().splitlines()[-1]
    passed = re.search(r"(\d+) passed", summary)
    assert passed and int(passed.group(1)) >= 4, summary
    assert "skipped" not in summary, summary


@interpreted
@pytest.mark.parametrize("rot", [8, DI])
@pytest.mark.parametrize("neox", [True, False])
def test_interp_prepare_matches_reference(rot, neox):
    c = _case(rot, neox)
    q_ref, kv_ref = _run(_ref().qsa_prepare_ref, c)
    q_tri, kv_tri = _run(_tri().qsa_prepare, c)
    torch.testing.assert_close(q_tri.float(), q_ref.float(), rtol=0, atol=2e-3)
    # The reference parks padding and non-completing writes in page 0.
    torch.testing.assert_close(
        kv_tri[1:].float(), kv_ref[1:].float(), rtol=0, atol=2e-3
    )
    assert torch.equal(kv_tri[0], c["kv"][0])
    # Request 1's block at positions 4-7 starts on page 6, row 4.
    assert not torch.equal(kv_tri[6, 4, HKV, D:], c["kv"][6, 4, HKV, D:])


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
