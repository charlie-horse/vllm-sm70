# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 small-batch dense GEMV (inkling2_sm70/ops/small_m_gemv.py)
and its route (inkling2_sm70/gemv.py), on the CPU.

- the kill switch VLLM_SM70_INKLING_SMALL_M_GEMV and the route choice: 1 to
  8 fp16 rows with unit K stride, 1 to 4 rows for the LM head, tensors off
  the GPU on cuBLAS's torch ops, only "0" turns it off;
- the kernel source holds nothing sm_70 rejects, and the block configs
  cover every row count.

The kernel itself: test_m12_inkling2_small_m_gemv_gpu.py. The AOT compile
check is test_m12_inkling2_triton_sm70_compile_cpu.py.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

OPS = (
    pathlib.Path(__file__).resolve().parents[2]
    / "vllm_sm70"
    / "models"
    / "inkling2_sm70"
    / "ops"
)
SWITCH = "VLLM_SM70_INKLING_SMALL_M_GEMV"


def _route():
    from vllm_sm70.models.inkling2_sm70 import gemv

    return gemv


def _kernels():
    from vllm_sm70.models.inkling2_sm70.ops import small_m_gemv

    return small_m_gemv


def _rand(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).half()


# --- source, switch and route choice --------------------------------------------------


def test_kernel_source_holds_nothing_sm70_rejects():
    text = re.sub(r'"""(?:.|\n)*?"""', "", (OPS / "small_m_gemv.py").read_text())
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    for banned in ("tl.dot", "tanh.approx", "inline_asm", "gdc_", "bfloat16"):
        assert banned not in code, banned


def test_switch_is_registered_in_models():
    from vllm_sm70 import envs

    assert SWITCH in envs._SECTIONS["models"]
    assert _route().SMALL_M_SWITCH == SWITCH


def _gpu_like(rows, k=64, dtype=torch.float16, stride=1):
    return SimpleNamespace(
        ndim=2,
        shape=(rows, k),
        dtype=dtype,
        is_cuda=True,
        stride=lambda dim: stride if dim == 1 else k,
    )


@pytest.mark.parametrize(
    "value, enabled", [(None, True), ("1", True), ("0", False), ("off", True)]
)
def test_kill_switch_only_zero_turns_the_route_off(monkeypatch, value, enabled):
    route = _route()
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    monkeypatch.setattr(route._compat, "AVAILABLE", True)
    assert route.on_small_m(_gpu_like(4), _gpu_like(32)) is enabled


def test_route_takes_one_to_eight_fp16_rows(monkeypatch):
    route = _route()
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(route._compat, "AVAILABLE", True)
    weight = _gpu_like(32)
    assert [route.on_small_m(_gpu_like(m), weight) for m in range(10)] == [
        False, *[True] * 8, False,
    ]  # fmt: skip
    head = (route.HEAD_MIN_ROWS, route.HEAD_MAX_ROWS)
    assert [route.on_small_m(_gpu_like(m), weight, *head) for m in range(10)] == [
        False, *[True] * 4, *[False] * 5,
    ]  # fmt: skip
    assert not route.on_small_m(_gpu_like(4, dtype=torch.float32), weight)
    assert not route.on_small_m(_gpu_like(4, stride=2), weight)
    assert not route.on_small_m(_gpu_like(4, k=48), weight)


def test_tensors_off_the_gpu_take_cublas(monkeypatch):
    route = _route()
    monkeypatch.delenv(SWITCH, raising=False)
    x, w = _rand(3, 64, seed=1), _rand(40, 64, seed=2)
    assert route.on_small_m(x, w) is False
    assert route.segments((x, x, x), w, (10, 20)) is None
    assert torch.equal(route.linear(x, w), torch.nn.functional.linear(x, w))
    out = torch.empty(3, 40).half()
    route.linear(x, w, out=out)
    assert torch.equal(out, torch.nn.functional.linear(x, w))


def test_configs_cover_every_row_count():
    kernels = _kernels()
    for rows in range(1, kernels.MAX_ROWS + 1):
        block_m, block_n, block_k, warps = kernels.config(rows)
        assert block_m >= rows and block_n * block_k * block_m <= 8192
        assert warps in (1, 2, 4, 8)
