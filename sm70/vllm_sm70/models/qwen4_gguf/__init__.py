# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF loading through vllm-gguf-plugin: adapter.py, dense_tmq.py,
mapping.py, moe_tmq.py, ngram_q51.py, plugin_compat.py."""

from __future__ import annotations

import importlib.util


def register() -> bool:
    """Put Qwen4GGUFAdapter first in the plugin's adapter registry, make
    Qwen4GGUFConfigParser the "gguf" config parser and apply plugin_compat.

    Returns False, changing nothing, when VLLM_SM70_QWEN4_GGUF=0 or the
    plugin is not installed. Idempotent.
    """
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_GGUF:
        return False
    if importlib.util.find_spec("vllm_gguf_plugin") is None:
        return False
    from vllm.transformers_utils.config import (
        get_config_parser,
        register_config_parser,
    )
    from vllm_gguf_plugin import weights_adapter

    from vllm_sm70.models.qwen4_gguf import plugin_compat
    from vllm_sm70.models.qwen4_gguf.adapter import (
        Qwen4GGUFAdapter,
        Qwen4GGUFConfigParser,
    )

    plugin_compat.patch()
    registry = weights_adapter._ADAPTER_REGISTRY
    if Qwen4GGUFAdapter not in registry:
        registry.insert(0, Qwen4GGUFAdapter)
    try:
        current = get_config_parser("gguf")
    except ValueError:
        current = None
    if not isinstance(current, Qwen4GGUFConfigParser):
        register_config_parser("gguf")(Qwen4GGUFConfigParser)
    return True
