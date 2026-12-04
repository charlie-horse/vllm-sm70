# Flint fused SM70 decode router: provenance

`flint_router.cuh`, `flint_router_ops.cu`, `sources.cmake` and
`vllm_sm70/router.py` are original to vllm-sm70. License: Apache-2.0,
copyright contributors to the vLLM project (SPDX headers in the files).

The one exception is `check_sm70` in `flint_router_ops.cu`. It comes from
1CatAI/1Cat-vLLM at commit `4d57473db67e`,
`csrc/sm70_turbomind/ops/sm70_router.cu` (lines 26-30), unchanged.
