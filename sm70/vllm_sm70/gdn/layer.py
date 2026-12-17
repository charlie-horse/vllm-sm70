# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen GDN layer subclass: FlashQLA decode and the SM70 GDN backend.

`PluggableLayer.register_oot` makes every upstream `QwenGatedDeltaNetAttention`
an instance of this subclass. Overrides:
- `get_attn_backend`: upstream's GDN backend becomes the SM70 one
  (vllm_sm70/gdn/backend.py); any other backend is kept.
- `_forward_core_decode_non_spec`: conv1d update, then `flashqla_decode`, or
  the packed Triton decode when FlashQLA refuses the tensors.
- `_forward_core`: a batch of only spec (MTP) decodes runs the conv1d update,
  then `gdn_decode_spec`; other batches run upstream's method.
- `_warmup_prefill_kernels`: upstream's warmup, then FlashQLA decodes at 1 and
  2 tokens and one spec decode of 2 tokens.
VLLM_SM70_GDN_DECODE_FLASHQLA=0 or VLLM_SM70_GDN_SPEC_DECODE_FLASHQLA=0 turns
its route off; --use-replayssm turns both off. VLLM_SM70_GDN_FLASHQLA_PREFILL=0
is read by the prefill op."""

from __future__ import annotations

import logging

import torch

from vllm_sm70.gdn import kernels

logger = logging.getLogger("vllm.sm70")

_layer_class = None


def _decode_on() -> bool:
    return kernels.decode_enabled() and kernels.has_op(
        "gdn_decode_mixed_qkv_global_state"
    )


def _spec_on() -> bool:
    return kernels.spec_decode_enabled() and kernels.has_op("gdn_decode_spec")


def register_qwen_gdn_layer():
    """Install the SM70 Qwen GDN layer with vLLM's OOT registry. Idempotent.

    Returns the class, or None when another plugin already replaced it.
    Imports vLLM, so call it from register() only.
    """
    global _layer_class
    if _layer_class is not None:
        return _layer_class

    from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as up

    class Sm70QwenGatedDeltaNetAttention(up.QwenGatedDeltaNetAttention):
        def get_attn_backend(self):
            from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

            from vllm_sm70.gdn.backend import Sm70GDNAttentionBackend

            backend = super().get_attn_backend()
            if backend is GDNAttentionBackend:
                return Sm70GDNAttentionBackend
            return backend

        def _forward_core_decode_non_spec(
            self, mixed_qkv, b, a, core_attn_out, attn_metadata
        ):
            # --use-replayssm: upstream's decode keeps the ReplaySSM ring
            # caches, which FlashQLA does not write.
            if not _decode_on() or self.use_replayssm:
                return super()._forward_core_decode_non_spec(
                    mixed_qkv, b, a, core_attn_out, attn_metadata
                )
            n = attn_metadata.num_actual_tokens
            idx = attn_metadata.non_spec_state_indices_tensor[:n]
            conv_state, ssm_state = self.kv_cache[0], self.kv_cache[1]
            if not up.is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            w = self.conv1d.weight
            x = up.causal_conv1d_update(
                mixed_qkv[:n],
                conv_state,
                w.view(w.size(0), w.size(2)),
                self.conv1d.bias,
                self.activation,
                conv_state_indices=idx,
                validate_data=False,
            )
            # split_ba() returns column views; FlashQLA needs dense [T, Hv].
            a, b = a[:n].contiguous(), b[:n].contiguous()
            out = core_attn_out[:n]
            scale = self.head_k_dim**-0.5
            if kernels.flashqla_decode(
                x, a, b, self.A_log, self.dt_bias, ssm_state, idx, out, scale=scale
            ):
                return
            up.fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=x,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                scale=scale,
                initial_state=ssm_state,
                out=out.unsqueeze(1),
                ssm_state_indices=idx,
                use_qk_l2norm_in_kernel=True,
            )

        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            md = self._sm70_spec_only_metadata()
            if md is None or not self._sm70_spec_decode(
                mixed_qkv, b, a, core_attn_out, md
            ):
                return super()._forward_core(mixed_qkv, b, a, core_attn_out)

        def _sm70_spec_only_metadata(self):
            # The GDN metadata of a batch holding only spec decodes, else None.
            if not _spec_on() or self.use_replayssm:
                return None
            raw = up.get_forward_context().attn_metadata
            md = raw.get(self.prefix) if isinstance(raw, dict) else None
            if (
                md is None
                or md.spec_sequence_masks is None
                or md.num_prefills > 0
                or md.num_decodes > 0
            ):
                return None
            return md

        def _sm70_spec_decode(self, mixed_qkv, b, a, core_attn_out, md) -> bool:
            # Upstream's spec branch of _forward_core with one FlashQLA launch
            # in place of its q/k/v split copies, Triton kernel and output copy.
            n = md.num_actual_tokens
            seqs = md.num_spec_decodes
            idx = md.spec_state_indices_tensor
            cu = md.spec_query_start_loc[: seqs + 1]
            mixed, a, b, out = mixed_qkv[:n], a[:n], b[:n], core_attn_out[:n]
            conv_state, ssm_state = self.kv_cache[0], self.kv_cache[1]
            accepted = md.num_accepted_tokens
            reason = kernels.spec_decode_rejection(
                mixed, a, b, self.A_log, self.dt_bias, ssm_state, idx, accepted, cu, out
            )
            if reason is not None:
                logger.debug(
                    "vllm_sm70: FlashQLA GDN spec decode rejected (%s)", reason
                )
                return False
            if not up.is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            w = self.conv1d.weight
            x = up.causal_conv1d_update(
                mixed,
                conv_state,
                w.view(w.size(0), w.size(2)),
                self.conv1d.bias,
                self.activation,
                conv_state_indices=idx[:, 0][:seqs],
                num_accepted_tokens=accepted,
                query_start_loc=md.spec_query_start_loc,
                max_query_len=idx.size(-1),
                validate_data=False,
            )
            kernels.gdn_decode_spec(
                x,
                a,
                b,
                self.A_log,
                self.dt_bias,
                ssm_state,
                idx,
                accepted,
                cu,
                out,
                self.head_k_dim**-0.5,
                self.beta_scale,
                True,
            )
            return True

        def _warmup_prefill_kernels(self, qkv_or_qkvz, v_dim):
            # The decode warmups run whenever their route is on: a few tiny
            # launches per layer, which load the module before graph capture
            # and surface a broken kernel at startup. Each kill switch
            # ("0" only) skips its own warmup.
            first = not self._prefill_kernels_warmed_up
            super()._warmup_prefill_kernels(qkv_or_qkvz, v_dim)
            if not first or self.use_replayssm:
                return
            if _decode_on():
                self._sm70_warmup_flashqla_decode(qkv_or_qkvz, v_dim)
            if _spec_on():
                self._sm70_warmup_spec_decode(qkv_or_qkvz, v_dim)

        def _sm70_warmup_spec_decode(self, qkv_or_qkvz, v_dim):
            # One sequence of 2 tokens from page 1, writing pages 1 and 2.
            qkv = qkv_or_qkvz.shape[-1] - v_dim
            hv = self.num_v_heads // self.tp_size
            dev, dt = qkv_or_qkvz.device, qkv_or_qkvz.dtype
            _, state_dtype = self.get_state_dtype()
            state = torch.zeros(
                3, hv, self.head_v_dim, self.head_k_dim, device=dev, dtype=state_dtype
            )
            i32 = dict(device=dev, dtype=torch.int32)
            args = (
                torch.zeros(2, qkv, device=dev, dtype=dt),
                torch.zeros(2, hv, device=dev, dtype=dt),
                torch.zeros(2, hv, device=dev, dtype=dt),
                self.A_log,
                self.dt_bias,
                state,
                torch.tensor([[1, 2]], **i32),
                torch.tensor([1], **i32),
                torch.tensor([0, 2], **i32),
                torch.empty(2, hv, self.head_v_dim, device=dev, dtype=dt),
            )
            try:
                reason = kernels.spec_decode_rejection(*args)
                if reason is None:
                    kernels.gdn_decode_spec(
                        *args, self.head_k_dim**-0.5, self.beta_scale, True
                    )
                else:
                    logger.warning(
                        "vllm_sm70: FlashQLA GDN spec decode warmup refused (%s) "
                        "for layer %s; spec decode stays on upstream Triton",
                        reason,
                        self.prefix,
                    )
            except Exception:
                logger.warning(
                    "vllm_sm70: FlashQLA GDN spec decode warmup failed for layer %s",
                    self.prefix,
                    exc_info=True,
                )

        def _sm70_warmup_flashqla_decode(self, qkv_or_qkvz, v_dim):
            qkv = qkv_or_qkvz.shape[-1] - v_dim
            stride = qkv_or_qkvz.stride(0) if qkv_or_qkvz.dim() >= 2 else qkv
            hv = self.num_v_heads // self.tp_size
            dev, dt = qkv_or_qkvz.device, qkv_or_qkvz.dtype
            _, state_dtype = self.get_state_dtype()
            # Slot 0 is NULL_BLOCK_ID (the kernel skips it); tokens use slots 1..t.
            state = torch.zeros(
                3, hv, self.head_v_dim, self.head_k_dim, device=dev, dtype=state_dtype
            )
            try:
                for t in (1, 2):
                    for width in sorted({qkv, max(qkv, stride)}):
                        ran = kernels.flashqla_decode(
                            torch.zeros(t, width, device=dev, dtype=dt)[:, :qkv],
                            torch.zeros(t, hv, device=dev, dtype=dt),
                            torch.zeros(t, hv, device=dev, dtype=dt),
                            self.A_log,
                            self.dt_bias,
                            state,
                            torch.arange(1, t + 1, device=dev, dtype=torch.int32),
                            torch.empty(t, hv, self.head_v_dim, device=dev, dtype=dt),
                            scale=self.head_k_dim**-0.5,
                        )
                        if not ran:
                            logger.warning(
                                "vllm_sm70: FlashQLA GDN decode warmup refused "
                                "(tokens=%d, row stride=%d) for layer %s; decode "
                                "falls back to upstream Triton for this shape",
                                t,
                                width,
                                self.prefix,
                            )
            except Exception:
                logger.warning(
                    "vllm_sm70: FlashQLA GDN decode warmup failed for layer %s",
                    self.prefix,
                    exc_info=True,
                )

    name = up.QwenGatedDeltaNetAttention.__name__
    if name in op_registry_oot:
        logger.warning(
            "vllm_sm70: %s already has an out-of-tree class (%s); "
            "FlashQLA GDN decode not installed",
            name,
            op_registry_oot[name],
        )
        return None
    PluggableLayer.register_oot(name=name)(Sm70QwenGatedDeltaNetAttention)
    _layer_class = Sm70QwenGatedDeltaNetAttention
    return _layer_class
