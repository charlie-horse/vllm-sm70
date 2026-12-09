# SPDX-License-Identifier: Apache-2.0
"""Config side of the Qwen4 MTP draft (mtp.py), light to import.

``hf_config_override`` replaces vLLM's SpeculativeConfig.hf_config_override:
a ``qwen4_moe`` config becomes the draft's ``qwen4_exp_mtp`` config with
architecture ``MTP_ARCH``; any other config goes to vLLM's function.
"""

from __future__ import annotations

__all__ = ["LAZY_TARGET", "MTP_ARCH", "QWEN4_TYPES", "hf_config_override", "register"]

MTP_ARCH = "Qwen4Sm70MTP"
LAZY_TARGET = "vllm_sm70.models.qwen4_sm70.mtp:Qwen4Sm70MTP"
QWEN4_TYPES = ("qwen4_moe", "qwen4_moe_text")

_upstream_override = None


def hf_config_override(hf_config, transformers_mtp_overrides=None):
    """SpeculativeConfig.hf_config_override that also maps a ``qwen4_moe``
    config to the Qwen4Exp MTP draft, as ``MTP_ARCH``."""
    from vllm.config.speculative import SpeculativeConfig

    upstream = _upstream_override or SpeculativeConfig.hf_config_override
    if (
        transformers_mtp_overrides is None
        and getattr(hf_config, "model_type", None) in QWEN4_TYPES
    ):
        hf_config.model_type = "qwen4_exp_mtp"
        hf_config = upstream(hf_config)
        hf_config.update({"architectures": [MTP_ARCH]})
        return hf_config
    return upstream(hf_config, transformers_mtp_overrides)


def register() -> None:
    """Register ``MTP_ARCH`` and install ``hf_config_override``. Idempotent."""
    global _upstream_override
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    ModelRegistry.register_model(MTP_ARCH, LAZY_TARGET)
    if MTP_ARCH not in MODELS_CONFIG_MAP and "Qwen4ExpMTP" in MODELS_CONFIG_MAP:
        MODELS_CONFIG_MAP[MTP_ARCH] = MODELS_CONFIG_MAP["Qwen4ExpMTP"]
    if _upstream_override is None:
        _upstream_override = SpeculativeConfig.hf_config_override
        SpeculativeConfig.hf_config_override = staticmethod(hf_config_override)
