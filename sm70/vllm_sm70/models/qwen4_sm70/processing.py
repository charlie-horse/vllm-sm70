# SPDX-License-Identifier: Apache-2.0
"""Qwen4 processor registration with transformers.

vLLM's Qwen4Exp model loads ``Qwen3VLProcessor`` from the model folder.
transformers before 5.26 has no ``qwen4_moe`` model type, so it finds the
video processor only through ``video_preprocessor_config.json``.
register_processors() adds ``qwen4_moe`` to AutoConfig and maps it to
Qwen3-VL's video processor, so a folder without that file also loads.
"""

from __future__ import annotations

__all__ = ["register_processors"]


def register_processors() -> bool:
    """Register ``qwen4_moe`` with AutoConfig and AutoVideoProcessor.

    Returns False, changing nothing, when transformers already maps
    ``qwen4_moe`` to another config class. Idempotent.
    """
    from transformers import AutoConfig, AutoVideoProcessor
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        Qwen3VLVideoProcessor,
    )

    from .configs import Qwen4MoeSm70Config

    model_type = Qwen4MoeSm70Config.model_type
    if model_type in CONFIG_MAPPING:
        if CONFIG_MAPPING[model_type] is not Qwen4MoeSm70Config:
            return False
    else:
        AutoConfig.register(model_type, Qwen4MoeSm70Config)
    AutoVideoProcessor.register(
        Qwen4MoeSm70Config, Qwen3VLVideoProcessor, exist_ok=True
    )
    return True
