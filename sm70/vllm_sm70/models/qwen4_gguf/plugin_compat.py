# SPDX-License-Identifier: Apache-2.0
"""vllm-gguf-plugin fixes for vLLM v0.35.

Tuple shard ids: vLLM loads one checkpoint tensor into several shards of a
stacked linear layer with a tuple shard id (Qwen4's in_proj_qkv fills shards
0, 1 and 2 of in_proj_qkvz). The plugin's qweight_type loader takes only one
shard id; patch() makes it store the type once per shard of a tuple.

Padding rows: vLLM routes CUDA graph and dummy padding rows to expert -1.
The plugin's small-batch MoE kernel reads expert -1 out of bounds. patch()
sends those rows to expert 0 with weight 0 before the plugin's MoE runs.
"""

from __future__ import annotations

import functools

__all__ = ["patch"]


def _with_tuple_shards(resolve):
    @functools.wraps(resolve)
    def resolve_with_tuples(layer, fallback_weight_loader=None):
        loader = resolve(layer, fallback_weight_loader)
        if loader is None or getattr(loader, "_sm70_tuple_shards", False):
            return loader

        def load(param, loaded_weight, loaded_shard_id=None):
            if not isinstance(loaded_shard_id, tuple) or not hasattr(param, "_store"):
                return loader(param, loaded_weight, loaded_shard_id)
            layer.validate_shard_id(loaded_shard_id, param)
            for shard in loaded_shard_id:
                param._store(loaded_weight, shard_id=shard)

        load._sm70_tuple_shards = True
        return load

    resolve_with_tuples._sm70_tuple_shards = True
    return resolve_with_tuples


def _skip_padding_experts(apply):
    @functools.wraps(apply)
    def apply_without_padding(self, layer, x, topk_weights, topk_ids, *args, **kw):
        pad = topk_ids < 0
        topk_ids = topk_ids.masked_fill(pad, 0)
        topk_weights = topk_weights.masked_fill(pad, 0)
        return apply(self, layer, x, topk_weights, topk_ids, *args, **kw)

    apply_without_padding._sm70_skip_padding = True
    return apply_without_padding


def patch() -> None:
    """Wrap the plugin's weight-type loader factory and MoE apply. Idempotent."""
    from vllm_gguf_plugin.quantization import fused_moe, linear, params

    for module in (params, linear):
        resolve = module._resolve_gguf_weight_type_loader
        if not getattr(resolve, "_sm70_tuple_shards", False):
            module._resolve_gguf_weight_type_loader = _with_tuple_shards(resolve)
    method = fused_moe.GGUFMoEMethod
    if not getattr(method.apply, "_sm70_skip_padding", False):
        method.apply = _skip_padding_experts(method.apply)
