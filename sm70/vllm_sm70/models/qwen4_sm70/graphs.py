# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs for Qwen4 steps that read a prompt ("mixed" steps).

Upstream captures its Qwen4Exp model with breakable CUDA graphs: one graph
recording of the forward pass, cut around attention and other ops that
must run eagerly. ``register`` gives the SM70 architectures the same
default. Mixed steps then replay graphs up to the largest capture size of
graph_policy.py; wider steps run eagerly. The QSA attention (qsa_layer.py)
and the GGUF MoE dequant path (qwen4_gguf/plugin_compat.py) are the eager
parts. Kill switch: VLLM_SM70_QWEN4_MIXED_GRAPH=0 registers nothing, so
mixed steps run eagerly and decode steps keep their full graphs.
"""

from __future__ import annotations

__all__ = ["register"]


def register(archs: tuple[str, ...]) -> None:
    """Add `archs` to vLLM's default breakable-graph architectures.
    Idempotent."""
    from vllm.config import vllm as vllm_config_module

    current = vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    if set(archs) <= current:
        return
    vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = current | set(archs)
    vllm_config_module.default_breakable_cudagraph_architectures.cache_clear()
