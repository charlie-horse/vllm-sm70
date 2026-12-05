# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF loading through vllm-gguf-plugin: adapter.py, mapping.py, ngram_q51.py."""

from __future__ import annotations

import importlib.util


def register() -> bool:
    """Put Qwen4GGUFAdapter first in the plugin's adapter registry.

    Returns False, changing nothing, when VLLM_SM70_QWEN4_GGUF=0 or the
    plugin is not installed. Idempotent.
    """
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_GGUF:
        return False
    if importlib.util.find_spec("vllm_gguf_plugin") is None:
        return False
    from vllm_gguf_plugin import weights_adapter

    from vllm_sm70.models.qwen4_gguf.adapter import Qwen4GGUFAdapter

    registry = weights_adapter._ADAPTER_REGISTRY
    if Qwen4GGUFAdapter not in registry:
        registry.insert(0, Qwen4GGUFAdapter)
    return True
