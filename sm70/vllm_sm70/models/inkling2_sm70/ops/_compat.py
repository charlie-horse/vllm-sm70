# SPDX-License-Identifier: Apache-2.0
"""What the vendored Triton kernels (norm.py, attn_res.py, loop.py) take from
their surroundings, as SM70 needs it.

    triton, tl    vllm.triton_utils' modules (placeholders without a GPU
                  driver)
    AVAILABLE     the kernels can run
    MODEL_DTYPE   storage dtype of the kernel outputs (bfloat16 upstream)
    use_gdc()     the kernels' USE_GDC constexpr and their launch_pdl: the
                  gdc_wait / gdc_launch_dependents calls (PDL) assemble only
                  for compute capability 9.0 and up
    exp, tanh     libdevice
"""

from __future__ import annotations

import functools

import torch
from vllm.triton_utils import HAS_TRITON as AVAILABLE
from vllm.triton_utils import tl, tldevice, triton

MODEL_DTYPE = torch.float16

__all__ = [
    "AVAILABLE",
    "MODEL_DTYPE",
    "exp",
    "tanh",
    "tl",
    "triton",
    "use_gdc",
]


@functools.cache
def use_gdc() -> bool:
    try:
        major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    except (AssertionError, RuntimeError):
        return False
    return major >= 9


@triton.jit
def exp(x):
    return tldevice.exp(x)


@triton.jit
def tanh(x):
    return tldevice.tanh(x)
