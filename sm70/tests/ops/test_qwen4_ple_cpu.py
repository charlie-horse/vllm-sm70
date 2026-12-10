# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram gather kernel (qwen4_sm70/ple_triton.py) on CPU:

- through Triton's interpreter against ``ngram_q51_gather_ref``, in a child
  pytest with TRITON_INTERPRET=1 (test_interpreted_suite): random Q5_1
  bytes, rows of one and of many kernel programs, id shapes and dtypes, no
  ids;
- compiled for sm_70 (no mma, no bf16);
- registered for the op dispatcher of reference.py.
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


def _ref():
    return importlib.import_module("vllm_sm70.models.qwen4_gguf.ngram_q51")


def _table(rows: int, blocks: int, seed: int = 0) -> torch.Tensor:
    """Random Q5_1 rows whose scales and mins are finite fp16."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (rows, blocks, 24), generator=g, dtype=torch.uint8)
    dm = (torch.rand(rows, blocks, 2, generator=g) - 0.5).half()
    raw[..., 0:4] = dm.view(torch.uint8).reshape(rows, blocks, 4)
    return raw.reshape(rows, blocks * 24)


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
@pytest.mark.parametrize("blocks", [1, 3, 40])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_interp_gather_matches_reference(blocks, id_dtype):
    table = _table(50, blocks)
    ids = torch.tensor([[0, 49, 7], [7, 3, 12]], dtype=id_dtype)
    got = _tri().ngram_q51_gather(table, ids)
    want = _ref().ngram_q51_gather_ref(table, ids)
    assert got.dtype == torch.float16 and got.shape == (2, 3, blocks * 32)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@interpreted
def test_interp_gather_no_ids():
    got = _tri().ngram_q51_gather(_table(4, 2), torch.zeros(0, 5, dtype=torch.long))
    assert got.shape == (0, 5, 64)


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
