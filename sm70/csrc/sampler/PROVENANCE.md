# Top-k candidate sampler and greedy top-1: provenance

License: Apache-2.0, copyright contributors to the vLLM project.

The top-k candidate sampler is original to vllm-sm70:
`topk_candidates_sampler.cu`, `sampler_ops.cpp`, `vllm_sm70/sample.py`,
`vllm_sm70/ops/sampler.py`, and the top-k branch of `vllm_sm70/sample_v1.py`
(`Sm70HiddenStateSampler.reject_reason`, `prepare`, `prepare_worker` and the
top-k part of `try_sample`).

The greedy top-1 route comes from 1CatAI/1Cat-vLLM at commit
`4d57473db67e`: `vllm/v1/worker/gpu_model_runner.py` (runner),
`vllm/model_executor/layers/logits_processor.py` and the switches
`VLLM_SM70_GREEDY_TOKEN_FASTPATH`, `VLLM_SM70_TOP1_CUSTOM_AR` in
`vllm/envs.py` (here in `vllm_sm70/envs.py`, "sampler" section).

## Greedy route (`sample_v1.py`, `sample_greedy.py`)

| source code | here | change |
|---|---|---|
| `_non_argmax_logits_processors_inactive` (runner :7778-7793) | `sample_v1.py` | verbatim logic |
| greedy call in the sampling step (runner :7118-7124) | `Sm70HiddenStateSampler.try_sample` | returns the `SamplerOutput` itself |
| `_can_use_greedy_token_fastpath` (runner :7635-7685) | `reject_reason` + `sample_greedy.*_reject_reason` | same rejections, plus thinking budget, capture, row count and rank-uniform LM-head checks |
| `_sample_greedy_token_fastpath` (runner :7795-7812) | `try_sample` greedy branch | returns int32 `[rows, 1]` |
| `get_top_tokens` pair build (logits_processor :300-345) | `sample_greedy.local_pair` | upstream v0.33 `get_top_tokens` first half |
| `_maybe_custom_top1_argmax` (logits_processor :810-840), `CustomAllreduce.top1_argmax` | `sample_greedy.custom_ar_reject_reason`, `greedy_tokens`, `exchange_custom_ar` | on upstream's `ca_comm`; no capture branch; staged exchange (`../custom_ar/PROVENANCE.md`) |

## Not taken

- `sm70_top20_philox_sampler.cu`, the compact/chunked top-k20 routes and
  their runner branches.
- `sm70_sampler_graph_branch.cu`.
- DDTree greedy sampling (spec decode).
