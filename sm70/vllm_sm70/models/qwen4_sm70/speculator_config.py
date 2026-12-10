# SPDX-License-Identifier: Apache-2.0
"""Speculator config of the Qwen4 MTP draft on SM70.

mtp_config.register() makes it vLLM's "mtp" config for a ``qwen4_moe``
target. It differs from upstream's in one point: with a GGUF target, vLLM's
target config names the HF config folder as ``model`` and the GGUF file as
``model_weights``. The draft gets the same pair, so its config and
quantization are read from the folder and its weights from the GGUF file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

__all__ = ["Qwen4Sm70MTPSpeculatorConfig"]


class Qwen4Sm70MTPSpeculatorConfig(MTPSpeculatorConfig):
    @classmethod
    def default_model(cls, spec: SpeculativeConfig) -> str | None:
        model = super().default_model(spec)
        target = spec.target_model_config
        if target.model_weights and model == target.model_weights:
            return target.model
        return model

    @classmethod
    def configure(cls, spec: SpeculativeConfig) -> None:
        super().configure(spec)
        target, draft = spec.target_model_config, spec.draft_model_config
        if (
            draft is not None
            and target.model_weights
            and not draft.model_weights
            and draft.model == target.model
        ):
            draft.model_weights = target.model_weights
