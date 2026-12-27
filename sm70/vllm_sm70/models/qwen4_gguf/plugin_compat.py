# SPDX-License-Identifier: Apache-2.0
"""vllm-gguf-plugin fixes for vLLM v0.35.

Tuple shard ids: vLLM loads one checkpoint tensor into several shards of a
stacked linear layer with a tuple shard id (Qwen4's in_proj_qkv fills shards
0, 1 and 2 of in_proj_qkvz). The plugin's qweight_type loader takes only one
shard id; patch() makes it store the type once per shard of a tuple.

Padding rows: vLLM routes CUDA graph and dummy padding rows to expert -1.
The plugin's small-batch MoE kernel reads expert -1 out of bounds. patch()
sends those rows to expert 0 with weight 0 before the plugin's MoE runs.

Long batches (prefill): the plugin's integer GGUF matmul kernels use no
tensor cores. From DEQUANT_ROWS rows a linear layer dequantizes its weight
to fp16 and runs one cuBLAS GEMM; from MOE_DEQUANT_ROWS rows the routed
experts do the same in groups (``moe_dequant_gemm``), which reads expert
counts on the host, so a breakable CUDA graph capture runs it eagerly.
Kill switch VLLM_SM70_QWEN4_GGUF_DEQUANT=0.

Draft models: the plugin's load_model puts the loaded model's config on
the vLLM config's model config. For a draft (speculative decoding) that is
the target's, so patch() puts the target's config back after the load.
Kill switch VLLM_SM70_QWEN4_MTP=0.
"""

from __future__ import annotations

import functools

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture

__all__ = [
    "DEQUANT_ROWS",
    "MOE_DEQUANT_ROWS",
    "expert_groups",
    "grouped_moe",
    "moe_dequant_gemm",
    "patch",
]

DEQUANT_ROWS = 128
MOE_DEQUANT_ROWS = 1024
# Experts dequantized at once by moe_dequant_gemm (bounds the fp16 copy).
MOE_EXPERT_GROUP = 32
# Padded token rows per expert group of moe_dequant_gemm (bounds activations).
MOE_GROUP_ROWS = 16384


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


def _dequantize(qweight: torch.Tensor, qweight_type: int, dtype) -> torch.Tensor:
    """fp16 [..., rows, cols] of a GGUF weight [..., rows, bytes]."""
    import gguf
    from vllm_gguf_plugin import ops

    block, size = gguf.GGML_QUANT_SIZES[qweight_type]
    rows = qweight.shape[:-1]
    cols = qweight.shape[-1] // size * block
    flat = qweight.reshape(-1, qweight.shape[-1])
    w = ops.ggml_dequantize(flat, qweight_type, flat.shape[0], cols, dtype)
    return w.reshape(*rows, cols)


def expert_groups(counts: list[int]) -> list[tuple[int, int, int]]:
    """Runs (first, end, rows) of consecutive experts: at most
    MOE_EXPERT_GROUP experts, and (experts x busiest count) <= MOE_GROUP_ROWS
    unless the run is one expert. Runs with no tokens are left out."""
    groups, g0, E = [], 0, len(counts)
    while g0 < E:
        g1, m = g0 + 1, counts[g0]
        while g1 < E and g1 - g0 < MOE_EXPERT_GROUP:
            m2 = max(m, counts[g1])
            if (g1 + 1 - g0) * m2 > MOE_GROUP_ROWS:
                break
            g1, m = g1 + 1, m2
        if m:
            groups.append((g0, g1, m))
        g0 = g1
    return groups


def moe_dequant_gemm(x, w1, w2, topk_weights, topk_ids, type1, type2):
    """SiLU-gated MoE: sum over k of topk_weights * w2[e] @ act(w1[e] @ x).

    x [T, K]; w1 [E, 2I, bytes] (gate rows, then up rows), w2 [E, H, bytes];
    topk_ids, topk_weights [T, top_k]. Runs ``grouped_moe`` with the
    plugin's dequantize of the raw GGUF bytes.
    """
    return grouped_moe(
        x,
        lambda g0, g1: _dequantize(w1[g0:g1], type1, x.dtype),
        lambda g0, g1: _dequantize(w2[g0:g1], type2, x.dtype),
        w1.shape[0],
        w2.shape[1],
        topk_weights,
        topk_ids,
    )


def grouped_moe(x, dequant1, dequant2, experts, hidden, topk_weights, topk_ids):
    """SiLU-gated MoE of x [T, K] over `experts` experts with output width
    `hidden`. dequant1(g0, g1) and dequant2(g0, g1) give the fp16 weights
    [g1 - g0, 2I, K] (gate rows, then up rows) and [g1 - g0, hidden, I] of
    experts g0..g1-1. Each run of ``expert_groups`` is dequantized once; its
    tokens, padded to the run's busiest expert, run as two batched GEMMs, in
    slices of at most MOE_GROUP_ROWS padded rows (one expert can get more).
    Reads the per-expert counts on the host.
    """
    T, top_k = topk_ids.shape
    E = experts
    flat = topk_ids.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(flat.numel(), device=x.device) - starts[flat[order]]
    host_counts = counts.tolist()
    weights = topk_weights.reshape(-1)
    out = torch.zeros(T, hidden, dtype=torch.float32, device=x.device)
    sorted_ids = flat[order]
    for g0, g1, m in expert_groups(host_counts):
        d1 = dequant1(g0, g1).transpose(1, 2)
        d2 = dequant2(g0, g1).transpose(1, 2)
        step = max(1, MOE_GROUP_ROWS // (g1 - g0))
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            sel = (sorted_ids >= g0) & (sorted_ids < g1) & (rank >= r0) & (rank < r1)
            entries = torch.full(
                (g1 - g0, r1 - r0), -1, dtype=torch.long, device=x.device
            )
            entries[sorted_ids[sel] - g0, rank[sel] - r0] = order[sel]
            live = entries >= 0
            tok = entries.clamp(min=0) // top_k
            xin = x[tok] * live[..., None].to(x.dtype)
            gate, up = torch.bmm(xin, d1).chunk(2, dim=-1)
            o = torch.bmm(torch.nn.functional.silu(gate) * up, d2)
            o = o.float() * weights[entries.clamp(min=0)][..., None].float()
            out.index_add_(0, tok[live], o[live])
    return out.to(x.dtype)


@eager_break_during_capture
def _moe_dequant_into(out, x, w1, w2, topk_weights, topk_ids, type1, type2) -> None:
    """``moe_dequant_gemm`` written into `out`."""
    out.copy_(moe_dequant_gemm(x, w1, w2, topk_weights, topk_ids, type1, type2))


def _dequant_long_linear(op):
    @functools.wraps(op)
    def fused_mul_mat(x, qweight, qweight_type):
        from vllm_gguf_plugin.quantization import DEQUANT_TYPES

        if x.shape[0] >= DEQUANT_ROWS and qweight_type in DEQUANT_TYPES:
            return x @ _dequantize(qweight, qweight_type, x.dtype).T
        return op(x, qweight, qweight_type)

    fused_mul_mat._sm70_dequant = True
    return fused_mul_mat


def _dequant_long_moe(apply):
    @functools.wraps(apply)
    def apply_dequant(self, layer, x, topk_weights, topk_ids, *args, **kw):
        from vllm_gguf_plugin.quantization import DEQUANT_TYPES

        if x.shape[0] < MOE_DEQUANT_ROWS:
            return apply(self, layer, x, topk_weights, topk_ids, *args, **kw)
        t1 = layer.w13_qweight_type.weight_type
        t2 = layer.w2_qweight_type.weight_type
        if (
            t1 in DEQUANT_TYPES
            and t2 in DEQUANT_TYPES
            and layer.activation.value == "silu"
            and not layer.apply_router_weight_on_input
        ):
            out = torch.empty_like(x)
            _moe_dequant_into(
                out, x, layer.w13_qweight, layer.w2_qweight, topk_weights, topk_ids,
                t1, t2,
            )  # fmt: skip
            return out
        return apply(self, layer, x, topk_weights, topk_ids, *args, **kw)

    apply_dequant._sm70_dequant = True
    return apply_dequant


def _keep_target_hf_config(load_model):
    @functools.wraps(load_model)
    def load_model_keeping_target(self, vllm_config, model_config, prefix=""):
        target = vllm_config.model_config
        if target is None or target is model_config:
            return load_model(self, vllm_config, model_config, prefix)
        hf_config = target.hf_config
        try:
            return load_model(self, vllm_config, model_config, prefix)
        finally:
            target.hf_config = hf_config

    load_model_keeping_target._sm70_keep_target = True
    return load_model_keeping_target


def patch() -> None:
    """Wrap the plugin's weight-type loader factory, MoE apply and weight
    processing (moe_tmq.py), linear apply and weight processing
    (dense_tmq.py), linear matmul and model loader. Idempotent."""
    from vllm_gguf_plugin import quantization
    from vllm_gguf_plugin.loader import GGUFModelLoader
    from vllm_gguf_plugin.quantization import fused_moe, linear, params

    from vllm_sm70 import envs

    for module in (params, linear):
        resolve = module._resolve_gguf_weight_type_loader
        if not getattr(resolve, "_sm70_tuple_shards", False):
            module._resolve_gguf_weight_type_loader = _with_tuple_shards(resolve)
    method = fused_moe.GGUFMoEMethod
    if envs.VLLM_SM70_QWEN4_GGUF_DEQUANT:
        if not getattr(method.apply, "_sm70_dequant", False):
            method.apply = _dequant_long_moe(method.apply)
        op = quantization.fused_mul_mat_gguf
        if not getattr(op, "_sm70_dequant", False):
            quantization.fused_mul_mat_gguf = _dequant_long_linear(op)
    if not getattr(method.apply, "_sm70_skip_padding", False):
        method.apply = _skip_padding_experts(method.apply)
    if envs.VLLM_SM70_QWEN4_GGUF_TMQ:
        from vllm_sm70.models.qwen4_gguf import moe_tmq

        moe_tmq.patch(method)
    if envs.VLLM_SM70_QWEN4_GGUF_TMQ_DENSE:
        from vllm_sm70.models.qwen4_gguf import dense_tmq

        dense_tmq.patch(linear.GGUFLinearMethod)
    load = GGUFModelLoader.load_model
    if envs.VLLM_SM70_QWEN4_MTP and not getattr(load, "_sm70_keep_target", False):
        GGUFModelLoader.load_model = _keep_target_hf_config(load)
