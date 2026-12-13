# SPDX-License-Identifier: Apache-2.0
"""Qwen4 chat template: map vLLM's ``reasoning_effort`` values to its own.

vLLM's API takes none, minimal, low, medium, high, xhigh and max. The Qwen4
chat template takes xhigh, high, low and off. For a ``qwen4_moe`` model,
patch() wraps vLLM's ``safe_apply_chat_template`` (vllm/renderers/hf.py) so
the template's ``reasoning_effort`` goes through EFFORT_MAP first. An effort
that ends up ``off`` also sets ``enable_thinking`` to false. Other models
render as before. Kill switch: VLLM_SM70_QWEN4_REASONING_EFFORT=0.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

logger = logging.getLogger("vllm.sm70")

SWITCH = "VLLM_SM70_QWEN4_REASONING_EFFORT"
MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
# vLLM API effort -> Qwen4 template effort. Other values pass unchanged.
EFFORT_MAP = {"none": "off", "minimal": "off", "medium": "high", "max": "xhigh"}

__all__ = ["EFFORT_MAP", "MODEL_TYPES", "is_qwen4", "map_kwargs", "patch"]


def is_qwen4(model_config: Any) -> bool:
    hf_config = getattr(model_config, "hf_config", None)
    return getattr(hf_config, "model_type", None) in MODEL_TYPES


def map_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return chat-template kwargs with the effort mapped; ``kwargs`` is not
    changed."""
    effort = kwargs.get("reasoning_effort")
    if not isinstance(effort, str):
        return dict(kwargs)
    effort = EFFORT_MAP.get(effort, effort)
    out = dict(kwargs, reasoning_effort=effort)
    if effort == "off":
        out["enable_thinking"] = False
    return out


def patch() -> bool:
    """Install the wrapper. Idempotent.

    Returns False when the kill switch is set (nothing installed).
    """
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_REASONING_EFFORT:
        logger.info("vllm_sm70: %s=0, Qwen4 reasoning efforts not mapped.", SWITCH)
        return False
    from vllm.renderers import hf

    apply = hf.safe_apply_chat_template
    if getattr(apply, "_sm70_qwen4_effort", False):
        return True

    @functools.wraps(apply)
    def safe_apply_chat_template(model_config, tokenizer, conversation, **kwargs):
        if is_qwen4(model_config):
            kwargs = map_kwargs(kwargs)
        return apply(model_config, tokenizer, conversation, **kwargs)

    safe_apply_chat_template._sm70_qwen4_effort = True
    hf.safe_apply_chat_template = safe_apply_chat_template
    return True
