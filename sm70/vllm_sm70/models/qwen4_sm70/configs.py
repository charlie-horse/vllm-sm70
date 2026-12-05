# SPDX-License-Identifier: Apache-2.0
"""Config classes for HF ``model_type`` ``qwen4_moe`` (Qwen4-35B-A3B).

Each class is the matching transformers ``Qwen4Exp*Config`` under the
``qwen4_moe*`` model type, so vLLM's Qwen4Exp model code, which checks for
``Qwen4ExpConfig`` (UP models/qwen4_exp/nvidia/model.py:928-929), takes it.
"""

from __future__ import annotations

from typing import Any

from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpVisionConfig,
)

__all__ = [
    "CONFIG_CLASSES",
    "Qwen4MoeSm70Config",
    "Qwen4MoeSm70TextConfig",
    "Qwen4MoeSm70VisionConfig",
]


class Qwen4MoeSm70TextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"


class Qwen4MoeSm70VisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"


class Qwen4MoeSm70Config(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    def __init__(self, **kwargs: Any) -> None:
        # Parse the sub-configs as the Qwen4Exp classes they are.
        for key, cls in (
            ("text_config", Qwen4MoeSm70TextConfig),
            ("vision_config", Qwen4MoeSm70VisionConfig),
        ):
            value = kwargs.get(key)
            if isinstance(value, dict):
                kwargs[key] = cls(**value)
        super().__init__(**kwargs)


# model_type -> config class, for vLLM's _CONFIG_REGISTRY.
CONFIG_CLASSES: dict[str, type] = {
    "qwen4_moe": Qwen4MoeSm70Config,
    "qwen4_moe_text": Qwen4MoeSm70TextConfig,
    "qwen4_moe_vision": Qwen4MoeSm70VisionConfig,
}
