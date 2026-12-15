# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (HF ``qwen4_moe``, e.g. Qwen4-35B-A3B) on SM70.

Registers the ``qwen4_moe*`` config classes (configs.py) and the architecture
``Qwen4MoeForConditionalGeneration`` as the SM70 model (model.py), on any
device, and the ``qwen4_moe`` processor with transformers (processing.py).
It also registers the MTP draft (mtp.py, mtp_config.py) and the CUDA
graph defaults (graphs.py). reference.py holds the fp16 op boundary for
QSA, its indexer and PLE.
Kill switches: VLLM_SM70_QWEN4_ALIAS=0 registers nothing;
VLLM_SM70_QWEN4_PROCESSOR=0 skips the processor registration;
VLLM_SM70_QWEN4_MTP=0 skips the MTP draft;
VLLM_SM70_QWEN4_MIXED_GRAPH=0 skips the graph defaults.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("vllm.sm70")

ARCH = "Qwen4MoeForConditionalGeneration"
TARGET_ARCH = "Qwen4ExpForConditionalGeneration"
LAZY_TARGET = "vllm_sm70.models.qwen4_sm70.model:Qwen4Sm70ForConditionalGeneration"
ALIAS_SWITCH = "VLLM_SM70_QWEN4_ALIAS"

__all__ = ["ARCH", "LAZY_TARGET", "TARGET_ARCH", "register", "register_configs"]

_registered = False


def register_configs() -> None:
    """Add the ``qwen4_moe*`` config classes to vLLM's ``_CONFIG_REGISTRY``.

    Idempotent. A model type that already has another class keeps it, and
    that is logged.
    """
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from .configs import CONFIG_CLASSES

    for model_type, config_class in CONFIG_CLASSES.items():
        # dict.get, not []: LazyConfigDict.__getitem__ imports string entries.
        current = dict.get(_CONFIG_REGISTRY, model_type)
        if current is None:
            _CONFIG_REGISTRY[model_type] = config_class
        elif current is not config_class:
            logger.warning(
                "vllm_sm70: config type %r is already registered as %r; "
                "keeping it, %s is not used.",
                model_type,
                current,
                config_class.__name__,
            )


def config_hook(upstream: type) -> type:
    """`upstream` (the Qwen4Exp config hook) plus the mixed-step graph
    sizes of graphs.py."""
    from . import graphs

    class Qwen4Sm70Config(upstream):
        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            upstream.verify_and_update_config(vllm_config)
            graphs.set_mixed_sizes(vllm_config)

    return Qwen4Sm70Config


def _register_arch() -> None:
    """Point ``ARCH`` at ``LAZY_TARGET``, replacing an entry vLLM has, and
    give it the Qwen4Exp config hook (``config_hook``)."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    ModelRegistry.register_model(ARCH, LAZY_TARGET)
    if ARCH not in MODELS_CONFIG_MAP and TARGET_ARCH in MODELS_CONFIG_MAP:
        MODELS_CONFIG_MAP[ARCH] = config_hook(MODELS_CONFIG_MAP[TARGET_ARCH])


def register() -> bool:
    """Register the configs and ``ARCH``. Idempotent.

    Returns False when the kill switch is set (nothing registered). Marks
    itself done only after every step succeeded, so a retry runs it again.
    """
    global _registered
    if _registered:
        return True
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_ALIAS:
        logger.info("vllm_sm70: %s=0, %s not registered.", ALIAS_SWITCH, ARCH)
        return False
    register_configs()
    _register_arch()
    if envs.VLLM_SM70_QWEN4_MTP:
        from . import mtp_config

        mtp_config.register()
    if envs.VLLM_SM70_QWEN4_MIXED_GRAPH:
        from . import graphs, mtp_config

        graphs.register((ARCH, mtp_config.MTP_ARCH))
    if envs.VLLM_SM70_QWEN4_PROCESSOR:
        from .processing import register_processors

        register_processors()
    _registered = True
    return True
