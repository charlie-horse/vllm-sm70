# FlashQLA SM70 GDN kernels: provenance

Source: 1CatAI/1Cat-vLLM at commit `4d57473db67e`,
`flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu` (FlashQLA by
the Qwen team, Alibaba Group). License: MIT, `LICENSE`; origin and notice in
`NOTICE`. Line counts are `wc -l`.

## Files

| file | lines | status | sha256 | source path |
|---|---:|---|---|---|
| `gdn_forward.cu` | 1320 | rewritten | `a78f1c8249307b97f279e5e608d19130f1087f2a28a358063cba117fd45957a0` | `flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu` |
| `LICENSE` | 21 | verbatim | `d0b7a111f48dc0207c7e057c810ae0e2fdbc807ba654eb669ade998b2cdc3438` | `flash_qla/LICENSE` |
| `NOTICE` | 21 | new | `04f5b1f479a774ce43b5e71e2982cc92d978d449019f89bfccddc0093b7b5722` | – |
| `sources.cmake` | 14 | new (replaces `setup.py:253-291` `bundle_flash_qla_sm70`) | `0df254c465d25341321734167b9ad6d5325f9dc5710102d01af239ef07b33533` | – |

## Changes in `gdn_forward.cu`

- Deleted (source lines): `gdn_forward_kernel` (76-233),
  `gdn_decode_mixed_qkv_ddtree_state_kernel` (582-806),
  `launch_gdn_forward_typed`/`_kv` (807-892), the DDTree launchers
  (1059-1161), `get_ddtree_column_groups_per_block` (1252-1265), host
  `gdn_forward` (1272-1412), host `gdn_decode_mixed_qkv_ddtree_state`
  (1734-1909), `GdnPolicy`, `GdnPolicyScope`, `configured_gdn` and
  `PYBIND11_MODULE` (1910-1959).
- Includes: `<torch/all.h>` + `<torch/library.h>` instead of
  `<torch/extension.h>`; SPDX/MIT header added.
- `get_column_groups_per_block`: the thread-local policy and the
  `FLASH_QLA_SM70_COLUMN_GROUPS_PER_BLOCK` override removed; the shape
  heuristic is unchanged.
- `resolve_column_groups_per_block` -> `gdn_resolve_column_groups_per_block`
  (`int64_t` in and out).
- `gdn_forward_vlk_varlen` -> `gdn_forward_vlk_varlen_out`: caller-allocated
  `output` and `final_state` (`Tensor(a!)`, `Tensor(b!)`, fp32
  `[N, Hv, V, K]` checked); `output_final_state`, `validate_cu_seqlens` and
  `output_arg` dropped; `std::optional`.
- `gdn_decode_mixed_qkv_global_state_kernel`: invalid slot is `slot <= 0`
  (was `< 0`), as upstream's packed decode skips `state_idx <= 0`
  (`NULL_BLOCK_ID` is 0). Its per-token math, state load/store and zero
  output moved into device helpers (`gdn_decode_step`, `load_state_shard`,
  `store_state_shard`, `zero_output`) with the same arithmetic; the step
  takes a `beta_scale` factor (1 here).
- New (original, not in the source): `gdn_decode_spec_kernel`, its launcher
  and host `gdn_decode_spec`, the multi-token spec (MTP) decode built on
  the same helpers.
- Registration: `TORCH_LIBRARY_FRAGMENT(_sm70_C)` with four defs; CUDA impls
  for the tensor ops, `CompositeExplicitAutograd` for
  `gdn_resolve_column_groups_per_block`.
- Comments edited.

## Python counterpart

| port | source |
|---|---|
| `vllm_sm70/gdn/kernels.py` `gdn_forward_vlk_varlen_out`, `gdn_decode_mixed_qkv_global_state`, `gdn_resolve_column_groups_per_block` (wrappers + fakes) | `flash_qla/ops/gated_delta_rule/chunk/sm70/fused_fwd.py` `_load_ext` (:29-91) plus the pybind calls in `chunk_gated_delta_rule_fwd_sm70_vlk_varlen` (:269-322) and `gdn_decode_mixed_qkv_global_state_sm70` (:325-417) |
| `kernels.py` `flashqla_chunk_gated_delta_rule`, `prefill_rejection` | `vllm/model_executor/layers/fla/ops/sm70/gdn_prefill.py` `flashqla_sm70_chunk_gated_delta_rule`, non-TileLang branch (:69-247). Admission comes from `fla/ops/gdn_selector.py:123-180` (sm70, fp16, head_k_dim 128) |
| `kernels.py` `gdn_decode_spec`, `spec_decode_rejection` | original (no source) |
| `kernels.py` `flashqla_decode`, `decode_rejection` | `vllm/model_executor/layers/fla/ops/sm70/gdn_decode.py` `flashqla_decode_rejection`, `flashqla_decode` (:60-145), plus the checks in `fused_fwd.py:338-399` |
| `kernels.py` `register_chunk_gated_delta_rule` (OOT `ChunkGatedDeltaRule`) | `qwen_gdn_linear_attn.py:1170-1201` (`ChunkGatedDeltaRule` with the `flashqla_sm70` backend) |

Dropped on the Python side: the pybind loader and JIT fallback,
`bind_flashqla_native_policy` and `GdnPolicy`, the TileLang branch,
`GdnPrefillProfiler`, the DDTree decode.
