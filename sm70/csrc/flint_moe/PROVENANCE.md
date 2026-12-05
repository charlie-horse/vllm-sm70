# Flint NVFP4 MoE M<=2 QPN decode: provenance

`nvfp4_moe_decode_qpn_sm70.cu`, `sources.cmake` and the Python side
(`sm70/vllm_sm70/ops/flint_moe.py`) are original to vllm-sm70. License:
Apache-2.0, copyright contributors to the vLLM project (SPDX header kept).
The quadpair-N layout is derived from dnv2003/v100-skinny (MIT,
`LICENSE.v100-skinny`).

`LICENSE.v100-skinny` is from 1CatAI/1Cat-vLLM at commit `4d57473db67e`,
`csrc/sm70_turbomind/ops/LICENSE.v100-skinny`, unchanged.

Line counts are `wc -l`. Check with
`sm70/tools/check_flint_moe_provenance.py`. Status values as in
`../flash_v100/PROVENANCE.md`.

## Files

| new path | source path | status | lines | sha256 |
|---|---|---|---:|---|
| `sm70/csrc/flint_moe/nvfp4_moe_decode_qpn_sm70.cu` | - | new | 627 | `45878b699462550b83951b513778d35ffe2a9a0d4d7a8e597745e6485d441e67` |
| `sm70/csrc/flint_moe/LICENSE.v100-skinny` | `csrc/sm70_turbomind/ops/LICENSE.v100-skinny` | verbatim | 21 | `d83507dc68f1bfa4b0ce4df4f0a82dca45e3e7df884b022519fb9d74cc769bf2` |
| `sm70/csrc/flint_moe/sources.cmake` | - | new | 27 | `9cfa73b4482464bf339192bfb376d1ba1cacaf6c894235b4d6cdec38efb587c5` |
