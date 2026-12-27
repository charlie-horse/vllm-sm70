# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA attention layer for SM70, in the model dtype (fp16).

Same weights and names as upstream's ``Qwen4ExpQSAAttention``
(UP models/qwen4_exp/nvidia/qsa.py:338-560), but one paged cache and the ops
of reference.py instead of upstream's bf16/fp8 kernels and side caches.
The fp16 cache has one extra KV head per layer: its K half holds each
token's raw indexer key, its V half holds at the first token of each
complete block of ``compress_ratio`` tokens that block's pooled key. With
``--kv-cache-dtype nvfp4`` the cache is packed rows instead (kv_nvfp4.py);
``indexer_kv_dtype`` "nvfp4" also packs the raw indexer key. Metadata comes
from vLLM's Triton attention backend.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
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

from . import qsa_sdpa
from . import reference as ops
from .kv_nvfp4 import PackedKV

__all__ = [
    "Qwen4Sm70QSAAttention",
    "apply_rope_1d",
    "packed_kv_layout",
    "sequence_positions",
]

_FP16_CACHE = ("auto", "float16", "half")


def packed_kv_layout(vllm_config: VllmConfig, hkv: int, d: int, di: int, ratio: int):
    """The PackedKV of the QSA cache, or None for the fp16 cache.

    ``--kv-cache-dtype nvfp4`` packs K and V; VLLM_SM70_QWEN4_KV_NVFP4=0
    keeps the fp16 cache instead. The attention config's indexer_kv_dtype
    "nvfp4" also packs the raw indexer key; "auto" and "bf16" keep it fp16.
    """
    from vllm_sm70 import envs

    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype in _FP16_CACHE:
        return None
    if cache_dtype != "nvfp4":
        raise NotImplementedError(
            f"Qwen4 QSA on SM70 takes kv_cache_dtype auto or nvfp4, not {cache_dtype!r}"
        )
    if not envs.environment_variables()["VLLM_SM70_QWEN4_KV_NVFP4"]():
        return None
    index = vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
    if index not in ("bf16", "nvfp4"):
        raise NotImplementedError(
            f"Qwen4 QSA on SM70 takes indexer_kv_dtype bf16 or nvfp4, not {index!r}"
        )
    return PackedKV(hkv, d, di, ratio, index_fp4=index == "nvfp4")


def apply_rope_1d(
    rotary_emb: nn.Module, positions: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """RoPE on the first ``rotary_dim`` dims of x [T, H, Di] at 1D positions.

    For text tokens the three MRoPE position rows are equal, so this equals
    upstream's MRoPE composition (UP indexer_qsa.py:30-61) on text.
    """
    return ops.rope_1d(
        rotary_emb.cos_sin_cache,
        int(rotary_emb.rotary_dim),
        getattr(rotary_emb, "is_neox_style", True),
        positions,
        x,
    )


def index_width(table_cols: int, page: int, ratio: int, max_seq_len: int, q) -> int:
    """Pooled blocks the indexer scores per row. Outside CUDA-graph capture
    this covers only the pages of the batch's longest request, so a short
    prompt does not pay for every slot up to max-model-len. A captured graph
    is replayed for any length, so it keeps the whole block table. Kill
    switch: VLLM_SM70_QWEN4_QSA_LIVE_WIDTH=0."""
    from vllm_sm70 import envs

    full = table_cols * page // ratio
    if not envs.environment_variables()["VLLM_SM70_QWEN4_QSA_LIVE_WIDTH"]():
        return full
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        return full
    pages = -(-int(max_seq_len) // page)
    return min(full, max(pages, 1) * page // ratio)


def sequence_positions(
    query_start_loc: torch.Tensor, seq_lens: torch.Tensor, token_to_req: torch.Tensor
) -> torch.Tensor:
    """Each row's index in its request's sequence (its KV cache position).

    The model's positions are RoPE positions; with images (MRoPE) they are
    not the sequence index. Rows past the batch's last request (CUDA graph
    padding) get 0. No host sync: graph-safe.
    """
    qsl = query_start_loc.long()
    req = token_to_req.long()
    rows = torch.arange(req.shape[0], device=req.device)
    start = qsl.index_select(0, req)
    end = qsl.index_select(0, req + 1)
    pos = seq_lens.long().index_select(0, req) - (end - start) + (rows - start)
    return torch.where(rows < qsl[-1], pos, 0)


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
        self.kv_layout = packed_kv_layout(
            vllm_config,
            self.num_kv_heads,
            self.head_dim,
            self.indexer.index_head_dim,
            self.indexer.compress_ratio,
        )
        self.kv_cache_dtype = "auto" if self.kv_layout is None else "nvfp4"
        self.kv_cache_torch_dtype = self.dtype if self.kv_layout is None else torch.uint8
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        """Triton attention whose metadata adds each request's rows and
        context length (qsa_backend.py), or the plain Triton backend when
        VLLM_SM70_QWEN4_QSA_ROUTE_ROWS=0."""
        if not qsa_sdpa.route_enabled():
            return TritonAttentionBackend
        from .qsa_backend import Qwen4QSABackend

        return Qwen4QSABackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        if self.kv_layout is not None:
            # One packed row per token (kv_nvfp4.PackedKV).
            spec = AttentionSpec(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.uint8,
                num_head_slots=1,
                state_content_bytes=self.kv_layout.row_bytes,
            )
            return FullAttentionManager.layer_config(spec)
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
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        out = torch.empty_like(q)
        self._attend(
            projected_qk,
            q,
            k.view(num_tokens, self.num_kv_heads, self.head_dim),
            v.view(num_tokens, self.num_kv_heads, self.head_dim),
            gate.view(num_tokens, self.num_heads, self.head_dim),
            out,
        )
        output, _ = self.o_proj(out.view(num_tokens, -1))
        return output

    @eager_break_during_capture
    def _attend(self, projected_qk, q, k, v, gate, out) -> None:
        """Write the attention of the scheduled tokens into `out` (zeros in
        padding rows). A breakable CUDA graph capture runs this eagerly
        between graph segments, so it reads the batch's metadata each step."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict) or self.layer_name not in metadata:
            out.zero_()  # profile run
            return
        md = metadata[self.layer_name]
        n = md.num_actual_tokens
        ix = self.indexer
        di, hkv, ratio = ix.index_head_dim, self.num_kv_heads, ix.compress_ratio
        layout = self.kv_layout
        if layout is None:
            key_cache, value_cache = self.kv_cache.transpose(1, 2).split(
                self.head_dim, dim=-1
            )
            page = key_cache.shape[1]
        else:
            cache = self.kv_cache[:, 0]
            page = cache.shape[1]
        if page % ratio:
            raise ValueError("Qwen4 QSA needs a block size divisible by compress_ratio")
        block_table = md.block_table
        rows = torch.arange(n, device=block_table.device)
        token_to_req = torch.searchsorted(
            md.query_start_loc[1:].long(), rows, right=True
        ).clamp_(max=block_table.shape[0] - 1)
        pos = sequence_positions(md.query_start_loc, md.seq_lens, token_to_req)
        rope = self.rotary_emb
        step = (projected_qk[:n], k[:n], v[:n], md.slot_mapping[:n], pos)
        step += (token_to_req, block_table)
        norms = (ix.q_layernorm.weight, ix.k_layernorm.weight, rope.cos_sin_cache)
        norms += (ix.q_layernorm.variance_epsilon, int(rope.rotary_dim))
        norms += (getattr(rope, "is_neox_style", True), ratio)
        if layout is None:
            q_idx = ops.qsa_prepare(*step, key_cache, value_cache, *norms)
            pooled_cache = value_cache[:, ::ratio, hkv, :di]
        else:
            q_idx = ops.qsa_prepare_nvfp4(*step, cache, *norms, layout)
            pooled_cache = layout.pooled_view(cache)

        visible = ((pos + 1) // ratio).to(torch.int32)
        width = index_width(block_table.shape[1], page, ratio, md.max_seq_len, q)
        t2r = token_to_req.to(torch.int32)
        packed = ops.qsa_index_select(
            q_idx, pooled_cache, block_table, t2r, visible, pos, width,
            ix.token_topk, ratio,
        )  # fmt: skip
        out[n:].zero_()
        if layout is None:
            kv = (key_cache[:, :, :hkv], value_cache[:, :, :hkv])
        else:
            kv = (cache, None)
        q, gate = q[:n].contiguous(), gate[:n].contiguous()
        # Runs of rows (qsa_sdpa.route): spans for SDPA, or None for the
        # sparse-attention op. Without spans the whole batch is one run, and
        # () sends it to SDPA, which then reads the keys from the selections.
        spans = getattr(md, "spans", None)
        runs = None
        if spans is not None and qsa_sdpa.route_enabled():
            runs = qsa_sdpa.route(spans, n, q)
        if runs is None:
            runs = [(0, n, () if qsa_sdpa.use_sdpa(n, q) else None)]
        for a, b, sdpa_spans in runs:
            rows = (packed[a:b], block_table, t2r[a:b], gate[a:b], self.scaling)
            if sdpa_spans is not None:
                local = [s._replace(start=s.start - a) for s in sdpa_spans] or None
                out[a:b] = qsa_sdpa.qsa_sparse_attention_sdpa(
                    q[a:b], *kv, *rows, layout=layout, spans=local
                )
            elif layout is None:
                out[a:b] = ops.qsa_sparse_attention(q[a:b], *kv, *rows)
            else:
                out[a:b] = ops.qsa_sparse_attention_nvfp4(
                    q[a:b], cache, *rows, layout
                )
