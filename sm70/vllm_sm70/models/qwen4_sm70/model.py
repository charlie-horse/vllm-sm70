# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (qwen4_moe / Qwen4Exp) text model for SM70.

Upstream's ``Qwen4ExpForConditionalGeneration`` (UP models/qwen4_exp/nvidia/
model.py:937) built with two swaps: QSA layers are ``Qwen4Sm70QSAAttention``
(qsa_layer.py) and hyper-connection weights take the model dtype instead of
bf16 (UP model.py:267, 457). Each swap replaces a name in upstream's model
module only while this class is built. MTP (speculative decoding) is
refused.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator

import torch

from vllm.config import VllmConfig
from vllm.models.qwen4_exp.nvidia import model as up_model

from .qsa_layer import Qwen4Sm70QSAAttention

__all__ = ["Qwen4Sm70ForConditionalGeneration"]


@contextlib.contextmanager
def _sm70_build(dtype: torch.dtype) -> Iterator[None]:
    """Swap upstream's QSA class and HC config dtype while a model is built."""
    hc_config = up_model.HyperConnectionConfig

    def hc_config_in_model_dtype(**kwargs):
        return dataclasses.replace(hc_config(**kwargs), params_dtype=dtype)

    saved = (up_model.Qwen4ExpQSAAttention, up_model.HyperConnectionConfig)
    up_model.Qwen4ExpQSAAttention = Qwen4Sm70QSAAttention
    up_model.HyperConnectionConfig = hc_config_in_model_dtype
    try:
        yield
    finally:
        up_model.Qwen4ExpQSAAttention, up_model.HyperConnectionConfig = saved


class Qwen4Sm70ForConditionalGeneration(up_model.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("Qwen4 on SM70 does not support MTP")
        dtype = vllm_config.model_config.dtype
        if dtype == torch.bfloat16:
            raise ValueError("Qwen4 on SM70 runs in float16 (--dtype half)")
        with _sm70_build(dtype):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
