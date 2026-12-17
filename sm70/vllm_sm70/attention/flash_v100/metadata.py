# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-V100 attention metadata and its builder.

The builder extends TritonAttentionMetadataBuilder, so the metadata is a
TritonAttentionMetadata (the impl can always fall back to upstream's
kernel) plus the decode/prefill split:

* Decode rows (query length 1) come first: [0, num_decode_tokens).
* Prefill rows are grouped by query length (the prefill op takes one query
  length M per launch); each group carries device row and token indices
  built once per step and shared by every layer.
* CUDA graphs: UNIFORM_BATCH. Everything the captured forward reads is a
  persistent buffer refreshed in build(). Seq-length and arange buffers
  are shared by all builders of one shape (spec/verify.py shared_buffer).
* A step builds once per (builder class, spec, query heads, causal): later
  cache groups copy that metadata and swap in their own block table, slot
  mapping and expanded block table. VLLM_SM70_FLASH_V100_GROUP_REUSE=0
  makes every group build its own.
* With a speculative config, causal verify rows are expanded token-wise
  into decode rows (spec/verify.py); non-causal draft batches (DFlash) take
  the paged prefill. VLLM_SM70_FLASH_V100_SPEC=0 turns the expansion off."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from vllm.logger import init_logger
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from vllm_sm70 import envs
from vllm_sm70.attention.flash_v100.spec import spec_verify_enabled
from vllm_sm70.attention.flash_v100.spec.verify import VerifyExpansion, shared_buffer

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger("vllm.sm70.attention")
_TRITON_FIELDS = tuple(f.name for f in fields(TritonAttentionMetadata))
_group_reuse = envs.environment_variables()["VLLM_SM70_FLASH_V100_GROUP_REUSE"]


@dataclass(frozen=True)
class PrefillGroup:
    """Prefill rows that share one query length."""

    query_len: int
    rows: torch.Tensor  # int64 [G], device: row indices into the batch
    token_index: torch.Tensor  # int64 [G * query_len], device: query tokens
    num_rows: int


@dataclass
class FlashAttnV100Metadata(TritonAttentionMetadata):
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    prefill_groups: tuple[PrefillGroup, ...] = ()
    # Launch envelope for captured decode (graphs replay any seq_len).
    max_model_len: int = 0
    cudagraph_capture: bool = False
    # Decode route inputs: `decode_rows` rows, one query token each.
    decode_rows: int = 0
    decode_seq_lens: torch.Tensor | None = None
    decode_block_table: torch.Tensor | None = None
    # Builder-owned (persistent) copy of seq_lens for the prefill route.
    fv_seq_lens: torch.Tensor | None = None
    # Decode rows are the token-wise expansion of verify rows.
    spec_verify: bool = False
    # Verify kernel: every decode request has exactly verify_query_len tokens, or is
    # zero-token padding at the tail (so decode row = request *
    # verify_query_len + token); 0 when not uniform.
    verify_query_len: int = 0


def group_prefill_rows(
    query_start_loc_cpu: torch.Tensor,
    first_row: int,
    num_reqs: int,
    device: torch.device,
    persistent_arange: torch.Tensor | None = None,
) -> tuple[PrefillGroup, ...]:
    """Group rows [first_row, num_reqs) by query length (CPU planning).

    When every row has the same length (a uniform batch, e.g. a DFlash draft
    or a capturable verify batch), the indices are slices of
    `persistent_arange`, so a captured forward keeps valid addresses.
    """
    starts = query_start_loc_cpu[first_row : num_reqs + 1].tolist()
    by_len: dict[int, list[int]] = {}
    for offset, (a, b) in enumerate(itertools.pairwise(starts)):
        if b > a:  # padding rows have no query tokens
            by_len.setdefault(b - a, []).append(first_row + offset)
    if (
        persistent_arange is not None
        and len(by_len) == 1
        and len(next(iter(by_len.values()))) == num_reqs - first_row
        and starts[-1] <= persistent_arange.numel()
        and num_reqs <= persistent_arange.numel()
    ):
        ((query_len, rows),) = by_len.items()
        return (
            PrefillGroup(
                query_len=query_len,
                rows=persistent_arange[first_row:num_reqs],
                token_index=persistent_arange[starts[0] : starts[-1]],
                num_rows=len(rows),
            ),
        )
    groups = []
    all_starts = query_start_loc_cpu.tolist()
    for query_len in sorted(by_len):
        rows = by_len[query_len]
        token_index = torch.cat(
            [
                torch.arange(
                    all_starts[r], all_starts[r] + query_len, dtype=torch.int64
                )
                for r in rows
            ]
        )
        groups.append(
            PrefillGroup(
                query_len=query_len,
                rows=torch.tensor(rows, dtype=torch.int64).to(
                    device, non_blocking=True
                ),
                token_index=token_index.to(device, non_blocking=True),
                num_rows=len(rows),
            )
        )
    return tuple(groups)


class _StepBuilds:
    """Metadata built in the current step, by reuse key. A step is one
    build_attn_metadata call: its groups share the query_start_loc_cpu,
    seq_lens and positions objects, which each call makes anew."""

    def __init__(self) -> None:
        self._step: tuple[Any, ...] = ()
        self._built: list[tuple[Any, int, Any]] = []

    def _select(self, cm: CommonAttentionMetadata) -> None:
        step = (
            cm.query_start_loc_cpu,
            cm.seq_lens,
            cm.positions,
            cm.num_reqs,
            cm.num_actual_tokens,
            cm.max_query_len,
        )
        old = self._step
        if not (
            old
            and old[0] is step[0]
            and old[1] is step[1]
            and old[2] is step[2]
            and old[3:] == step[3:]
        ):
            self._step, self._built = step, []

    def get(self, cm: CommonAttentionMetadata, key: tuple) -> Any:
        self._select(cm)
        rows = cm.slot_mapping.shape[0]
        for k, r, value in self._built:
            if r == rows and k == key:
                return value
        return None

    def put(self, cm: CommonAttentionMetadata, key: tuple, value: Any) -> None:
        self._select(cm)
        self._built.append((key, cm.slot_mapping.shape[0], value))


_step_builds = _StepBuilds()


class FlashAttnV100MetadataBuilder(TritonAttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Off: a drafter recording update_draft_decode_metadata
    # inside its graph would need the seq_lens copy and the verify expansion
    # to run in the captured region against the drafter's buffers; build()
    # does them eagerly instead (see the module docstring).
    supports_draft_decode_metadata_update = False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Triton's __init__ sets an instance value; keep ours.
        self.supports_draft_decode_metadata_update = False
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.spec_query_len = max_decode_query_len(vllm_config)
        self.spec_verify = self.spec_query_len > 1 and spec_verify_enabled()
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=self.spec_verify)
        sched = vllm_config.scheduler_config
        max_num_seqs = max(int(getattr(sched, "max_num_seqs", 1) or 1), 1)
        max_tokens = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
        self._seq_lens_buf = shared_buffer(
            "seq_lens", max_num_seqs, torch.int32, device
        )
        self._arange = shared_buffer(
            "arange",
            max(max_tokens, max_num_seqs * self.spec_query_len, max_num_seqs),
            torch.int64,
            device,
            arange=True,
        )
        self.verify = (
            VerifyExpansion(
                max_num_seqs * self.spec_query_len,
                device,
                max_reqs=max_num_seqs,
                shared=True,
            )
            if self.spec_verify
            else None
        )
        if self.verify is not None and self.verify.uses_kernel:
            logger.info_once(
                "vllm_sm70: Flash-V100 verify metadata expands in one launch "
                "per cache group (VLLM_SM70_FLASH_V100_SMALLQ_METADATA=0 "
                "restores the torch expansion)."
            )

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        # Verify batches are capture-safe through the verify expansion; with the
        # route off they run host-planned prefill groups, so graphs then
        # cover single-token decode only.
        if max_decode_query_len(vllm_config) > 1 and not spec_verify_enabled():
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashAttnV100Metadata:
        cm = common_attn_metadata
        key = None
        if isinstance(cm.causal, bool) and self.rswa_window is None and _group_reuse():
            key = (
                type(self),
                self.kv_cache_spec,
                self.num_heads_q,
                self.spec_verify,
                cm.causal,
            )
            hit = _step_builds.get(cm, key)
            if hit is not None:
                return self._reuse(cm, *hit)
        metadata, num_mapped = self._build(common_prefix_len, cm, fast_build)
        if key is not None:
            _step_builds.put(cm, key, (metadata, num_mapped))
        return metadata

    def _reuse(
        self, cm: CommonAttentionMetadata, hit: FlashAttnV100Metadata, num_mapped: int
    ) -> FlashAttnV100Metadata:
        """`hit` with this group's block table, slot mapping and expanded
        block table (in this builder's own buffer)."""
        metadata = copy.copy(hit)
        metadata.block_table = cm.block_table_tensor
        metadata.slot_mapping = cm.slot_mapping
        if metadata.spec_verify:
            _, metadata.decode_block_table = self.verify.expand(
                cm.query_start_loc,
                metadata.fv_seq_lens,
                cm.block_table_tensor,
                num_rows=metadata.num_decodes,
                num_mapped_tokens=num_mapped,
                num_tokens=metadata.num_decode_tokens,
            )
        else:
            metadata.decode_block_table = cm.block_table_tensor[: metadata.decode_rows]
        return metadata

    def _build(
        self,
        common_prefix_len: int,
        cm: CommonAttentionMetadata,
        fast_build: bool,
    ) -> tuple[FlashAttnV100Metadata, int]:
        """The metadata of `cm` and its verify token count (0 without)."""
        base = super().build(common_prefix_len, cm, fast_build)
        causal = cm.causal
        # Token-wise expansion is exact for causal rows only; a non-causal
        # draft (DFlash) keeps multi-token rows on the paged prefill.
        expand = self.verify is not None and causal is True
        threshold = (self.reorder_batch_threshold or 1) if expand else 1
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cm, decode_threshold=threshold
        )
        num_reqs = cm.num_reqs
        if num_reqs > self._seq_lens_buf.numel():
            self._seq_lens_buf = shared_buffer(
                "seq_lens", num_reqs, torch.int32, self.device
            )
        fv_seq_lens = self._seq_lens_buf[:num_reqs]
        fv_seq_lens.copy_(cm.seq_lens[:num_reqs], non_blocking=True)
        verify_query_len = 0
        num_mapped = 0
        if expand:
            decode_rows = num_decode_tokens
            qsl = cm.query_start_loc_cpu[: num_decodes + 1].tolist()
            num_mapped = qsl[-1]
            q = self.spec_query_len
            if num_decodes and num_decode_tokens == num_decodes * q:
                # Real requests with q tokens each, then only zero-token
                # CUDA-graph padding requests (the V2 runner pads at the
                # tail; their rows have seq_len 0).
                qlens = [b - a for a, b in itertools.pairwise(qsl)]
                real = qlens.count(q)
                if real and all(n == q for n in qlens[:real]) and not any(qlens[real:]):
                    verify_query_len = q
            decode_seq_lens, decode_block_table = self.verify.expand(
                cm.query_start_loc,
                fv_seq_lens,
                cm.block_table_tensor,
                num_rows=num_decodes,
                num_mapped_tokens=num_mapped,
                num_tokens=num_decode_tokens,
            )
        else:
            decode_rows = min(num_decodes, num_decode_tokens)
            decode_seq_lens = fv_seq_lens[:decode_rows]
            decode_block_table = cm.block_table_tensor[:decode_rows]
        groups: tuple[PrefillGroup, ...] = ()
        if num_prefills:
            groups = group_prefill_rows(
                cm.query_start_loc_cpu,
                num_decodes,
                num_reqs,
                self.device,
                persistent_arange=self._arange,
            )
        metadata = FlashAttnV100Metadata(
            **{name: getattr(base, name) for name in _TRITON_FIELDS},
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            prefill_groups=groups,
            max_model_len=self.max_model_len,
            decode_rows=decode_rows,
            decode_seq_lens=decode_seq_lens,
            decode_block_table=decode_block_table,
            fv_seq_lens=fv_seq_lens,
            spec_verify=expand,
            verify_query_len=verify_query_len,
        )
        return metadata, num_mapped

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> FlashAttnV100Metadata:
        # Marks a copy: later groups of the step copy build()'s own object.
        metadata = copy.copy(super().build_for_cudagraph_capture(common_attn_metadata))
        metadata.cudagraph_capture = True
        return metadata
