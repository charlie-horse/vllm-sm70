# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs for Qwen4 steps that read a prompt ("mixed" steps).

Upstream captures its Qwen4Exp model with breakable CUDA graphs: one graph
recording of the forward pass, cut around attention and other ops that
must run eagerly. ``register`` gives the SM70 architectures the same
default. ``MIXED_GRAPH_MAX_TOKENS`` is the widest mixed-step graph that the
config hook adds when the user set no prefill capture sizes; wider steps
run eagerly. The QSA attention (qsa_layer.py) and the GGUF MoE dequant path
(qwen4_gguf/plugin_compat.py) are the eager parts.
Kill switch: VLLM_SM70_QWEN4_MIXED_GRAPH=0 registers nothing, so mixed
steps run eagerly and decode steps keep their full graphs.
"""

from __future__ import annotations

import os
from typing import Any

__all__ = [
    "MIXED_GRAPH_MAX_TOKENS",
    "breakable_graphs_on",
    "register",
    "set_mixed_sizes",
]

MIXED_GRAPH_MAX_TOKENS = 512
_ENV = "VLLM_USE_BREAKABLE_CUDAGRAPH"


def register(archs: tuple[str, ...]) -> None:
    """Add `archs` to vLLM's default breakable-graph architectures.
    Idempotent."""
    from vllm.config import vllm as vllm_config_module

    current = vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    if set(archs) <= current:
        return
    vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = current | set(archs)
    vllm_config_module.default_breakable_cudagraph_architectures.cache_clear()


def breakable_graphs_on() -> bool:
    """Whether the kill switch is on and vLLM will capture the SM70 Qwen4
    model with breakable graphs (VLLM_USE_BREAKABLE_CUDAGRAPH, when set,
    decides the latter)."""
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_MIXED_GRAPH:
        return False
    if _ENV in os.environ:
        import vllm.envs

        return bool(vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH)
    return True


def set_mixed_sizes(vllm_config: Any) -> bool:
    """Set ``max_prefill_cudagraph_capture_tokens`` to
    MIXED_GRAPH_MAX_TOKENS when breakable graphs are on and no capture size
    or limit is set. Returns whether it changed the config."""
    comp = vllm_config.compilation_config
    model_config = vllm_config.model_config
    if getattr(model_config, "enforce_eager", False) or not breakable_graphs_on():
        return False
    mode = comp.cudagraph_mode
    if mode is not None and not mode.has_piecewise_cudagraphs():
        return False
    for name in (
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        "prefill_cudagraph_capture_token_sizes",
        "max_prefill_cudagraph_capture_tokens",
    ):
        if getattr(comp, name, None) is not None:
            return False
    comp.max_prefill_cudagraph_capture_tokens = MIXED_GRAPH_MAX_TOKENS
    return True
