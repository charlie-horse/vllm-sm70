# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer 1.5 (HF ``muse_glimmer``) on SM70.

``MuseGlimmerSm70ForConditionalGeneration`` (model.py) is upstream's
``MuseGlimmerForCausalLM`` built for FP16 (fp16.py). Its linears take the
SM70 NVFP4 route of vllm_sm70/quant/nvfp4_linear.py when the checkpoint is
ModelOpt ``W4A16_NVFP4``. A separate architecture name keeps upstream's
class untouched; serve args select ours with
``--hf-overrides '{"architectures": ["MuseGlimmerSm70ForConditionalGeneration"]}'``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import MuseGlimmerSm70ForConditionalGeneration

logger = logging.getLogger("vllm.sm70")

ARCH = "MuseGlimmerSm70ForConditionalGeneration"
LAZY_TARGET = (
    "vllm_sm70.models.muse_glimmer_sm70.model:MuseGlimmerSm70ForConditionalGeneration"
)
__all__ = ["ARCH", "LAZY_TARGET", "MuseGlimmerSm70ForConditionalGeneration", "register"]

_registered = False


def register() -> bool:
    """Register ``ARCH``. Idempotent.

    Skips (returns False) when the visible GPUs aren't all cc 7.0. Raises
    when they are but ``_sm70_C`` is missing, and when the registry didn't
    take the entry. Marks itself done only after every step succeeded.
    """
    global _registered
    if _registered:
        return True
    from vllm_sm70 import _ext
    from vllm_sm70 import platform as sm70_platform

    if not sm70_platform.is_sm70_ready():
        if sm70_platform.all_visible_gpus_are_sm70() and not _ext.is_loaded():
            raise RuntimeError(
                f"vllm_sm70: every visible GPU is cc 7.0 but _sm70_C is not "
                f"loaded; {ARCH} can't run. Fix the extension build."
            )
        logger.debug("No cc 7.0 GPUs visible: %s not registered.", ARCH)
        return False
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(ARCH, LAZY_TARGET)
    entry = ModelRegistry.models.get(ARCH)
    module_name, _, class_name = LAZY_TARGET.partition(":")
    if (getattr(entry, "module_name", None), getattr(entry, "class_name", None)) != (
        module_name,
        class_name,
    ):
        raise RuntimeError(
            f"vllm_sm70: {ARCH!r} resolves to {entry!r}, not {LAZY_TARGET}; "
            "upstream registry semantics changed."
        )
    _registered = True
    return True


def __getattr__(name: str):
    # Lazy, so plugin load doesn't import the model's layers.
    if name == "MuseGlimmerSm70ForConditionalGeneration":
        from .model import MuseGlimmerSm70ForConditionalGeneration

        return MuseGlimmerSm70ForConditionalGeneration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
