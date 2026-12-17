# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 DSpark draft (inkling2_sm70/dspark.py, speculator.py) on an SM70
GPU: the draft rounds of test_m12_inkling2_dspark_cpu.py in fp16 at TP1, with
every draft op through its Triton kernel (ops/dspark.py). The logits match
the dense fp32 reference within 1e-2 of the largest logit, no inf/NaN.

    pytest -m gpu sm70/tests/models/test_m12_inkling2_dspark_gpu.py
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

pytestmark = pytest.mark.gpu

SWITCH = "VLLM_SM70_INKLING_DSPARK_KERNELS"


@pytest.fixture
def draft(monkeypatch):
    """The CPU test module, with the draft's helpers."""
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
    monkeypatch.delenv(SWITCH, raising=False)
    import test_m12_inkling2_dspark_cpu as draft

    return draft


def test_kernels_are_on_for_cuda_tensors(draft):
    from vllm_sm70.models.inkling2_sm70 import dspark

    assert dspark.kernels_on(torch.zeros(1, device="cuda")) is True


def test_fp16_draft_logits_match_the_dense_reference(draft):
    run = draft.run_rounds(1, torch.float16, device="cuda")
    draft.check_against_the_reference(run, torch.float16)
