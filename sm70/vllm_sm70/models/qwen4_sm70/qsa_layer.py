# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention layer for SM70, in the model dtype (fp16).

Same weights and names as upstream's ``Qwen4ExpQSAAttention``
(UP models/qwen4_exp/nvidia/qsa.py:338-560), but one paged cache and the ops
of reference.py instead of upstream's bf16/fp8 kernels and side caches.
The cache has one extra KV head per layer: its K half holds each token's
raw indexer key, its V half holds at the first token of each complete block
of ``compress_ratio`` tokens that block's pooled key. Metadata comes from
vLLM's Triton attention backend.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.models.qwen4_exp.nvidia import model as up_model
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
from vllm.v1.attention.backend import AttentionBackend, AttentionType
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from . import reference as ops

__all__ = ["Qwen4Sm70QSAAttention", "apply_rope_1d"]


def apply_rope_1d(
    rotary_emb: nn.Module, positions: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """RoPE on the first ``rotary_dim`` dims of x [T, H, Di] at 1D positions.

    For text tokens the three MRoPE position rows are equal, so this equals
    upstream's MRoPE composition (UP indexer_qsa.py:30-61) on text.
    """
    rot = int(rotary_emb.rotary_dim)
    cos, sin = rotary_emb.cos_sin_cache[positions.long()].float().chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    xr = x[..., :rot].float()
    if getattr(rotary_emb, "is_neox_style", True):
        x1, x2 = xr.chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    else:
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        out = out.flatten(-2)
    return torch.cat((out.to(x.dtype), x[..., rot:]), dim=-1)


class _IndexerParams(nn.Module):
    """Checkpoint names of upstream's QSAIndexer: index_qk_proj, q_layernorm,
    k_layernorm."""

    def __init__(self, config, quant_config, prefix: str) -> None:
        super().__init__()
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.skip_topk = False


class Qwen4Sm70QSAAttention(Qwen4ExpQSAAttention):
    """Upstream's QSA owner rebuilt for SM70 (see the module docstring)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config,
        layer_id: int,
        topk_indices_buffer: torch.Tensor | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        # topk_indices_buffer: upstream's shared top-k buffer, unused here.
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        if vllm_config.cache_config is None:
            raise ValueError("Qwen4 QSA requires a paged KV cache")
        if vllm_config.cache_config.cache_dtype not in ("auto", "float16", "half"):
            raise NotImplementedError(
                "Qwen4 QSA on SM70 needs a cache in the model dtype"
            )
        if vllm_config.lora_config is not None:
            raise NotImplementedError("Qwen4 QSA on SM70 does not support LoRA")
        self.config = config
        self.dtype = model_config.dtype
        self.hidden_size = int(config.hidden_size)
        tp = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_heads % tp or self.total_num_kv_heads % tp:
            raise ValueError("QSA attention and KV heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp
        self.num_kv_heads = self.total_num_kv_heads // tp
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.attn_output_gate = True
        self.use_fused_qk_norm_rope_gate = False
        self.use_fused_qsa_prepare = False
        self.dual_chunk_attention_config = None

        self.indexer = _IndexerParams(config, quant_config, f"{prefix}.indexer")
        if (
            self.indexer.index_head_dim > self.head_dim
            or self.indexer.index_kv_heads != 1
        ):
            raise ValueError("Qwen4 QSA on SM70 needs one indexer key head <= head_dim")
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * 2,
            self.total_num_kv_heads,
            bias=False,
            quant_config=up_model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        # The indexer projection stays its own layer: a GGUF checkpoint holds
        # it in another format than qkv_proj.
        self.fuse_indexer_projection = False
        self.index_qk_size = self.indexer.index_qk_proj.output_size
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = "auto"
        self.kv_cache_torch_dtype = self.dtype
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return TritonAttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # One extra KV head carries the indexer keys (module docstring).
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads + 1,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
        )
        return FullAttentionManager.layer_config(spec)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        out = self._attend(
            positions[0] if positions.ndim == 2 else positions,
            projected_qk,
            q.view(num_tokens, self.num_heads, self.head_dim),
            k.view(num_tokens, self.num_kv_heads, self.head_dim),
            v.view(num_tokens, self.num_kv_heads, self.head_dim),
            gate.view(num_tokens, self.num_heads, self.head_dim),
        )
        output, _ = self.o_proj(out.view(num_tokens, -1))
        return output

    def _attend(self, pos, projected_qk, q, k, v, gate) -> torch.Tensor:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict) or self.layer_name not in metadata:
            return torch.zeros_like(q)  # profile run
        md = metadata[self.layer_name]
        n = md.num_actual_tokens
        ix = self.indexer
        di, hkv, ratio = ix.index_head_dim, self.num_kv_heads, ix.compress_ratio
        pos = pos[:n].long()

        key_cache, value_cache = self.kv_cache.transpose(1, 2).split(
            self.head_dim, dim=-1
        )
        page = key_cache.shape[1]
        if page % ratio:
            raise ValueError("Qwen4 QSA needs a block size divisible by compress_ratio")
        q_idx, raw_k = projected_qk[:n].split(
            [ix.index_n_heads * di, ix.index_kv_heads * di], dim=-1
        )
        q_idx = ops._rms_gemma(
            q_idx.reshape(n, ix.index_n_heads, di),
            ix.q_layernorm.weight,
            ix.q_layernorm.variance_epsilon,
        ).to(q.dtype)
        q_idx = apply_rope_1d(self.rotary_emb, pos, q_idx)

        # Write K/V and the raw indexer keys at slot_mapping. A padding row
        # (slot -1) writes into page 0, vLLM's null block, which no request
        # owns: no mask or host sync, so a CUDA graph can capture this.
        slots = md.slot_mapping[:n].long()
        live = slots >= 0
        slots = torch.where(live, slots, 0)
        pg, row = slots // page, slots % page
        key_cache[pg, row, :hkv] = k[:n].to(key_cache.dtype)
        value_cache[pg, row, :hkv] = v[:n].to(value_cache.dtype)
        key_cache[pg, row, hkv, :di] = raw_k.to(key_cache.dtype)

        # Pool the block each token completes; tokens that complete none
        # write their result into the null block too.
        block_table = md.block_table
        token_to_req = torch.searchsorted(
            md.query_start_loc[1:].long(),
            torch.arange(n, device=pos.device),
            right=True,
        ).clamp_(max=block_table.shape[0] - 1)
        done = live & ((pos + 1) % ratio == 0)
        first = (pos - (ratio - 1)).clamp(min=0)
        members = first[:, None] + torch.arange(ratio, device=pos.device)
        m_pg = block_table[token_to_req[:, None], members // page].long()
        raw = key_cache[m_pg, members % page, hkv, :di]
        pooled = ops.pool_block_keys(
            raw,
            ix.k_layernorm.weight,
            ix.k_layernorm.variance_epsilon,
            lambda x, p: apply_rope_1d(self.rotary_emb, p, x[:, None])[:, 0],
            first,
        )
        dst_pg = torch.where(done, m_pg[:, 0], 0)
        dst_row = torch.where(done, first % page, 0)
        value_cache[dst_pg, dst_row, hkv, :di] = pooled.to(value_cache.dtype)

        visible = ((pos + 1) // ratio).to(torch.int32)
        width = block_table.shape[1] * page // ratio
        pooled_cache = value_cache[:, ::ratio, hkv, :di]
        t2r = token_to_req.to(torch.int32)
        scores = ops.qsa_index_scores(
            q_idx, pooled_cache, block_table, t2r, visible, width
        )
        packed = ops.qsa_select(scores, visible, pos, ix.token_topk, ratio)
        out = torch.zeros_like(q)
        out[:n] = ops.qsa_sparse_attention(
            q[:n].contiguous(),
            key_cache[:, :, :hkv],
            value_cache[:, :, :hkv],
            packed,
            block_table,
            t2r,
            gate[:n].contiguous(),
            self.scaling,
        )
        return out
