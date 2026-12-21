# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashAttnV100Impl: the Flash-V100 attention forward.

Subclasses TritonAttentionImpl:

* __init__ is upstream's (sinks, sliding window, the fp8/bf16 KV refusals
  below SM89/SM80); the constructor arguments the kernels cannot serve
  (ALiBi, soft cap, chunk lookback, non-decoder layers, quantized KV) mark
  the layer for upstream's Triton forward instead.
* do_kv_cache_update is upstream's (triton_reshape_and_cache_flash into the
  LBNHC cache), so forward_includes_kv_cache_update stays False.
* forward splits upstream's logical (blocks, H_kv, block_size, 2*D) cache
  into strided K/V views (no copy), checks them once, runs decode rows then
  prefill groups (dispatch.py), and falls back to the Triton forward for
  per-step features the kernels lack (tensor `causal`, R-SWA, multimodal
  prefix ranges, fused output quantization).
* With --kv-cache-dtype nvfp4, do_kv_cache_update and forward use the
  Triton kernels of attention/kv_nvfp4 instead; upstream's Triton forward
  cannot read that cache, so what they lack raises instead of falling
  back."""

from __future__ import annotations

import logging

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

from vllm_sm70.attention.flash_v100 import dispatch
from vllm_sm70.attention.flash_v100.backend import SUPPORTED_HEAD_SIZES
from vllm_sm70.attention.flash_v100.metadata import FlashAttnV100Metadata
from vllm_sm70.ops import fv100

logger = logging.getLogger("vllm.sm70")

_logged_fallbacks: set[str] = set()


def _log_fallback_once(reason: str) -> None:
    if reason not in _logged_fallbacks:
        _logged_fallbacks.add(reason)
        logger.info("vllm_sm70 Flash-V100: using the Triton forward (%s)", reason)


def symmetric_window(window: tuple[int, int], causal: bool) -> tuple[int, int]:
    """A left-only window is two-sided for non-causal attention.

    vLLM stores sliding windows as (w - 1, 0). Non-causal rows (the DFlash
    draft) must see w - 1 keys on both sides, as Triton unified attention
    (|dist| < w) and FlashAttention (_maybe_symmetrize_window) do; (w - 1, 0)
    would silently drop the draft's future keys.
    """
    left, right = window
    if not causal and left >= 0 and right == 0:
        return (left, left)
    return window


class FlashAttnV100Impl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._nvfp4 = None
        if self.kv_cache_dtype == "nvfp4":
            from vllm_sm70.attention.kv_nvfp4.format import KVHeads

            self._nvfp4 = KVHeads(self.num_kv_heads, self.head_size)
            # The query stays fp16 (no FP8 query quantization on SM70).
            self.supports_quant_query_input = False
        self._fv100_reason = self._unsupported_reason()
        if self._nvfp4 is not None and self._fv100_reason is not None:
            raise NotImplementedError(
                f"NVFP4 KV on Flash-V100 does not support {self._fv100_reason}"
            )
        if self._fv100_reason is not None:
            _log_fallback_once(self._fv100_reason)
        self._kv_views_checked = False
        dispatch.init_fused_decode(self)  # counters before any capture

    def _unsupported_reason(self) -> str | None:
        if self.attn_type != AttentionType.DECODER:
            return f"attention type {self.attn_type}"
        if self.head_size not in SUPPORTED_HEAD_SIZES:
            return f"head size {self.head_size}"
        if self.kv_cache_dtype not in ("auto", "float16", "nvfp4"):
            return f"kv_cache_dtype {self.kv_cache_dtype}"
        if self.kv_cache_dtype == "nvfp4" and self.sinks is not None:
            return "attention sinks"
        if self.alibi_slopes is not None or self.use_alibi_sqrt:
            return "ALiBi"
        if self.logits_soft_cap:
            return "logits soft cap"
        if self.chunk_lookback != -1:
            return "chunk lookback"
        if self.sinks is not None and self.sinks.dtype != torch.float32:
            return f"sinks dtype {self.sinks.dtype}"
        return None

    def _step_fallback_reason(
        self,
        metadata: FlashAttnV100Metadata,
        query: torch.Tensor,
        output_scale: torch.Tensor | None,
        output_block_scale: torch.Tensor | None,
    ) -> str | None:
        if self._fv100_reason is not None:
            return self._fv100_reason
        if not isinstance(metadata, FlashAttnV100Metadata):
            return "non-Flash-V100 metadata"
        if isinstance(metadata.causal, torch.Tensor):
            return "per-row causal tensor"
        if metadata.rswa_prefix_lens is not None:
            return "R-SWA"
        if metadata.mm_prefix_range_tensor is not None:
            return "multimodal prefix ranges"
        if output_scale is not None or output_block_scale is not None:
            return "fused output quantization"
        if query.dtype != torch.float16:
            return f"query dtype {query.dtype}"
        return None

    def _sinks(self) -> torch.Tensor | None:
        sinks = self.sinks
        if sinks is not None and not sinks.is_contiguous():
            sinks = sinks.contiguous()
        return sinks

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self._nvfp4 is None:
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        from vllm_sm70.attention.kv_nvfp4.kernels import reshape_and_cache_nvfp4

        reshape_and_cache_nvfp4(key, value, kv_cache, slot_mapping, self._nvfp4)

    def _forward_nvfp4(self, query, kv_cache, attn_metadata, output) -> torch.Tensor:
        num_tokens = attn_metadata.num_actual_tokens
        query = query[:num_tokens]
        out = output[:num_tokens]
        window = tuple(self.sliding_window)
        dispatch.run_decode_nvfp4(
            query, kv_cache, out, attn_metadata, self._nvfp4,
            scale=self.scale, window=window,
        )  # fmt: skip
        if attn_metadata.prefill_groups:
            causal = bool(attn_metadata.causal)
            dispatch.run_prefill_nvfp4(
                query, kv_cache, out, attn_metadata, self._nvfp4,
                scale=self.scale, causal=causal, window=symmetric_window(window, causal),
            )  # fmt: skip
        return output

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttnV100Metadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)
        reason = self._step_fallback_reason(
            attn_metadata, query, output_scale, output_block_scale
        )
        if reason is not None and self._nvfp4 is not None:
            raise NotImplementedError(f"NVFP4 KV on Flash-V100 does not support {reason}")
        if self._nvfp4 is not None:
            return self._forward_nvfp4(query, kv_cache, attn_metadata, output)
        if reason is not None:
            _log_fallback_once(reason)
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        key_cache, value_cache = dispatch.split_kv_cache(kv_cache, self.head_size)
        if not self._kv_views_checked:
            # Once per layer: strides, alignment, dtype of the LBNHC views.
            fv100.check_kv_cache_views(
                key_cache,
                value_cache,
                head_size=self.head_size,
                num_kv_heads=self.num_kv_heads,
            )
            self._kv_views_checked = True

        dispatch.fused_decode_hook(self, attn_metadata)
        num_tokens = attn_metadata.num_actual_tokens
        query = query[:num_tokens]
        out = output[:num_tokens]
        sinks = self._sinks()
        window = tuple(self.sliding_window)
        dispatch.run_decode(
            query,
            key_cache,
            value_cache,
            out,
            attn_metadata,
            scale=self.scale,
            window=window,
            sinks=sinks,
        )
        if attn_metadata.prefill_groups:
            causal = bool(attn_metadata.causal)
            dispatch.run_prefill(
                query,
                key_cache,
                value_cache,
                out,
                attn_metadata,
                scale=self.scale,
                causal=causal,
                window=symmetric_window(window, causal),
                sinks=sinks,
            )
        return output
