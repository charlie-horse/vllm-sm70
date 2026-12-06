# Provenance: inkling2_sm70

`processing.py` is an adapted port of `vllm/models/inkling2/processing.py` at
upstream commit `c32251b5d192f0f72f9ca8c5595d1d43f1dd37b8`; its module
docstring lists the differences.

Tests ported from the same upstream commit:

| File | Upstream path | Ported |
|---|---|---|
| `sm70/tests/models/test_m12_inkling2_renderer_cpu.py` | `tests/renderers/test_inkling.py` | The Inkling 2 vocabulary and tool fixtures (lines 599-646) and `TestInkling2Rendering` (lines 666-1004). |
| `sm70/tests/models/test_m12_inkling2_parsers_cpu.py` | `tests/parser/engine/test_inkling.py` | The tokenize and streaming helpers (lines 86-101, 165-173, 191-222) and `TestInkling2` (lines 1044-1209); the mock tokenizer follows `tests/parser/engine/conftest.py`. |

`ops/norm.py`, `ops/attn_res.py` and `ops/loop.py` are vendored Triton kernel
files of the same upstream commit. Each is its upstream file plus the patch
`ops/patches/<file>.patch`; the patch header holds the upstream path, the
commit and the hash of the unpatched file. Change a vendored file only
together with its patch.

`dspark.py` and `ops/dspark.py` are ported from the same upstream commit;
they are not byte-identical copies. Each module docstring
lists the differences.

| File | Upstream path | Ported |
|---|---|---|
| `dspark.py` | `vllm/models/inkling2/nvidia/dspark.py` | The whole file, in fp16 on SM70 caches (`cache.py`) and without flashinfer, FlashAttention or the MNNVL all-reduce. |
| `ops/dspark.py` | `vllm/models/inkling2/nvidia/ops/dspark.py`, `vllm/models/inkling2/nvidia/ops/attention.py` | The mix-norm, RoPE, SwiGLU, soft-cap and Markov-gate ops of `ops/dspark.py`, rounding to fp16 for bfloat16; `block_attention` in place of `block_decode_attention` (FlashAttention), without `tl.dot` or splits. Each op has a torch form. |

| File | Upstream path | Ported |
|---|---|---|
| `ops/norm.py` | `vllm/models/inkling2/nvidia/ops/norm.py` | `rsqrt`, `_rms_norm_kernel` and `rms_norm` (lines 1-71), with a `tl.rsqrt` form of `rsqrt` for Triton's interpreter. `_l2_clip` and `qr_clip_rel_tokens` (lines 74-185, a `tl.dot` kernel and its helper) are left out. |
| `ops/attn_res.py` | `vllm/models/inkling2/nvidia/ops/attn_res.py` | The whole file. Changed: `gdc_wait` behind the `USE_GDC` constexpr and `launch_pdl` from `_compat.use_gdc()`; the `stride_t` argument (stored blocks with any token stride); the `STACK_NORMED` constexpr (stored blocks already RMS-normalized); the `q_scale` argument (queries not pre-scaled); `out_dtype`; `exp` from `_compat`; no JIT specialization on `T`. |
| `ops/loop.py` | `vllm/models/inkling2/nvidia/ops/loop.py` | The whole file. Changed: `out_dtype` in place of the bfloat16 outputs, `eps` of `pair_rms_norm` as an argument, `tanh` from `_compat`, no JIT specialization on `T`. |

`sm70/tests/models/data/inkling2_mini/` holds `config.json`,
`hf_quant_config.json` and `model.safetensors.index.json` of
`thinkingmachines/Inkling-2-Mini` at revision
`ed40e7da625f594fc9c4990f5f66be24873c22d7` (Apache-2.0 per the model card),
unchanged.
