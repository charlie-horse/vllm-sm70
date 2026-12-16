# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hyper-connection mixer for SM70: upstream's ``GatedResidual`` (UP
models/qwen4_exp/nvidia/hyperconnection.py) whose down and up projections
run as the Triton kernels of hc_triton.py for 1 to ``MAX_M`` fp16 tokens
on the GPU, when the projection is a plain vLLM linear module (no LoRA)
with a contiguous 2-D fp16 weight and no bias. Anything else, or
VLLM_SM70_QWEN4_HC_FUSED=0, takes upstream's path. model.py builds every
``GatedResidual`` of the model and its MTP draft as this class.
"""

from __future__ import annotations

import torch
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

from vllm_sm70 import envs
from vllm_sm70.models.inkling2_sm70.ops import _compat

from . import hc_triton

__all__ = ["SWITCH", "Qwen4Sm70GatedResidual", "fused_weight"]

SWITCH = "VLLM_SM70_QWEN4_HC_FUSED"


def _on_gpu(t: torch.Tensor) -> bool:
    return t.is_cuda


def fused_weight(x: torch.Tensor, linear, kind: type) -> torch.Tensor | None:
    """The weight of `linear` when the fused kernels take input `x` through
    it (module doc), else None."""
    if not (
        _compat.AVAILABLE
        and type(linear) is kind
        and getattr(linear, "bias", None) is None
        and _on_gpu(x)
        and x.dtype == torch.float16
        and x.ndim == 2
        and 1 <= x.shape[0] <= hc_triton.MAX_M
        and x.stride(1) == 1
    ):
        return None
    w = getattr(linear, "weight", None)
    if not (
        isinstance(w, torch.Tensor)
        and _on_gpu(w)
        and w.dtype == torch.float16
        and w.ndim == 2
        and w.is_contiguous()
        and w.shape[1] == x.shape[1]
    ):
        return None
    return w if envs.VLLM_SM70_QWEN4_HC_FUSED else None


class Qwen4Sm70GatedResidual(GatedResidual):
    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_combine:
            linear, kind = (
                self.input_mix_weight_down_block_inject,
                MergedColumnParallelLinear,
            )
        else:
            linear, kind = self.input_mix_weight_down, ReplicatedLinear
        w = fused_weight(xn, linear, kind)
        if w is None:
            return super()._down_and_inject(xn)
        return hc_triton.hc_down_silu(
            xn, w, self.hc_lowrank, self.hc_count, self.use_combine
        )

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        w = fused_weight(lowrank, self.input_mix_weight_up, ReplicatedLinear)
        if (
            w is None
            or not _on_gpu(xn)
            or xn.dtype != torch.float16
            or xn.stride(1) != 1
            or tuple(xn.shape) != (lowrank.shape[0], w.shape[0])
        ):
            return super()._up_gate_mix(lowrank, xn)
        return hc_triton.hc_up_gate_mix(lowrank, xn, w, self.hc_count)
