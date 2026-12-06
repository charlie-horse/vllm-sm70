# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only admission of the SM70 vocab-parallel top-k candidate sampler.

The admission reads the V2 Sampler's host copies of the per-slot sampling
params (SamplingStates ``.np``) for the batch's request slots, so it never
syncs the device.
"""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import _v2_sampler as v2
from vllm_sm70.sample import MAX_TOP_K, admission_reject_reason, metadata_reject_reason

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="vLLM not importable"
)


def _idx(rows):
    return np.array(v2.ROW_SLOTS[:rows], dtype=np.int32)


@pytest.mark.parametrize("rows", [1, 2])
def test_served_defaults_are_admitted(rows):
    assert metadata_reject_reason(v2.sampler(), _idx(rows)) is None


def test_other_temperatures_top_p_and_small_k_are_admitted():
    s = v2.sampler(temperature=0.3, top_p=1.0, top_k=1)
    s.sampling_states.top_k.np[v2.ROW_SLOTS[1]] = MAX_TOP_K
    assert metadata_reject_reason(s, _idx(2)) is None


def test_other_slots_do_not_matter():
    s = v2.sampler()
    s.sampling_states.temperature.np[0] = 0.0
    s.sampling_states.top_k.np[0] = 1000
    s.sampling_states.min_p.np[0] = 0.2
    assert metadata_reject_reason(s, _idx(2)) is None


@pytest.mark.parametrize(
    "rows,kw,reason",
    [
        (3, {}, "batch_size"),
        (0, {}, "batch_size"),
        (1, {"temperature": 0.0}, "sampling_mode"),
        (1, {"top_k": MAX_TOP_K + 1}, "top_k"),
        (1, {"top_k": 150144}, "top_k"),
        (1, {"top_k": 0}, "top_k"),
        (1, {"min_p": 0.05}, "min_p"),
        (1, {"use_flashinfer": True}, "fused_sampler"),
        (1, {"use_xpu_sampler": True}, "fused_sampler"),
    ],
)
def test_rejections(rows, kw, reason):
    assert metadata_reject_reason(v2.sampler(**kw), _idx(rows)) == reason


@pytest.mark.parametrize("field,value,reason", [
    ("temperature", 0.0, "sampling_mode"),
    ("top_k", 150144, "top_k"),
    ("min_p", 0.1, "min_p"),
])  # fmt: skip
def test_one_row_out_of_two_rejects(field, value, reason):
    s = v2.sampler()
    getattr(s.sampling_states, field).np[v2.ROW_SLOTS[1]] = value
    assert metadata_reject_reason(s, _idx(2)) == reason


def test_non_cuda_device_is_rejected_first():
    s = v2.sampler(temperature=0.0)
    assert admission_reject_reason(s, _idx(3), torch.device("cpu")) == "non_cuda"
    assert admission_reject_reason(s, _idx(1), None) == "non_cuda"
