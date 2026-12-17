# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN attention backend whose metadata builder has a lean update_block_table.

vLLM builds GDN metadata once per step for the first KV-cache group and calls
`update_block_table` for each later group of the same spec. The SM70 builder
makes the same metadata as upstream, writes the same persistent buffers, and
returns views of the same addresses, with less host work: a shallow copy
instead of `dataclasses.replace`, and no padding `fill_` when the padding
rows are known to hold NULL_BLOCK_ID already.
Batches with prefills or prefill checkpoints, and any metadata of another
class, take upstream's method.
VLLM_SM70_GDN_LEAN_BLOCK_TABLE=0 (read on each call) makes every call take
upstream's method."""

from __future__ import annotations

import os

import torch
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

KILL_SWITCH = "VLLM_SM70_GDN_LEAN_BLOCK_TABLE"
_NONE = (0, 0)


def _lean_enabled() -> bool:
    return os.environ.get(KILL_SWITCH) != "0"


def _pad_null(view: torch.Tensor, n: int, known: tuple[int, int]):
    """Make rows n.. of `view` NULL_BLOCK_ID, skipping the fill when the
    rows [lo, hi) in `known` already are. Rows 0..n were just written.
    Returns the rows known to be NULL afterwards."""
    lo, hi = known
    size = view.shape[0]
    if size > n and not (lo <= n and size <= hi):
        view[n:].fill_(NULL_BLOCK_ID)
        return (n, size)
    lo = max(lo, n)
    return (lo, hi) if lo < hi else _NONE


class Sm70GDNAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Turns group reuse back on: upstream allows it only for its own
        # exact class.
        self.supports_update_block_table = device.type in ("cuda", "xpu")
        if self.supports_update_block_table:
            self.mamba_aligned_state_indices: torch.Tensor | None = None
        # Rows [lo, hi) of each persistent index buffer known to hold NULL.
        self._spec_null = _NONE
        self._non_spec_null = _NONE

    def build(self, *args, **kwargs) -> GDNAttentionMetadata:
        self._spec_null = self._non_spec_null = _NONE
        return super().build(*args, **kwargs)

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> GDNAttentionMetadata:
        m = metadata
        if (
            m.num_prefills
            or m.checkpoint is not None
            or type(m) is not GDNAttentionMetadata
            or not _lean_enabled()
        ):
            self._spec_null = self._non_spec_null = _NONE
            return super().update_block_table(m, blk_table, slot_mapping)
        if self.vllm_config.cache_config.enable_prefix_caching:
            assert self.mamba_aligned_state_indices is not None
            blk_table = self.mamba_aligned_state_indices

        out = object.__new__(GDNAttentionMetadata)
        out.__dict__.update(m.__dict__)
        out.prefill_state_indices = None
        if m.spec_sequence_masks_cpu is None:
            out.spec_state_indices_tensor = None
            indices = blk_table[:, 0]
            n = m.num_decodes
            if self._stage_decode(0, n, m.num_spec_decodes):
                assert m.non_spec_state_indices_tensor is not None
                buf = self.non_spec_state_indices_tensor
                buf[:n].copy_(indices, non_blocking=True)
                indices = buf[: m.non_spec_state_indices_tensor.shape[0]]
                self._non_spec_null = _pad_null(indices, n, self._non_spec_null)
            out.non_spec_state_indices_tensor = indices
        else:
            out.non_spec_state_indices_tensor = None
            n = m.num_spec_decodes
            indices = blk_table[:n, : self.num_spec + 1]
            if self._stage_spec_decode(0, m.num_decodes, n, m.num_spec_decode_tokens):
                assert m.spec_state_indices_tensor is not None
                buf = self.spec_state_indices_tensor
                buf[:n].copy_(indices, non_blocking=True)
                indices = buf[: m.spec_state_indices_tensor.shape[0]]
                self._spec_null = _pad_null(indices, n, self._spec_null)
            out.spec_state_indices_tensor = indices
        return out


class Sm70GDNAttentionBackend(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[Sm70GDNAttentionMetadataBuilder]:
        return Sm70GDNAttentionMetadataBuilder
