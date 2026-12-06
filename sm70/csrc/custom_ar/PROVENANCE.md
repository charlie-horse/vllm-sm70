# csrc/custom_ar: provenance

License: Apache-2.0, copyright contributors to the vLLM project. The kernels
build against upstream's own (`patches/BASE`) `custom_all_reduce.cuh`,
`custom_collective_common.cuh` and `type_convert.cuh` (pinned in
`UPSTREAM_HEADERS.sha256`); no upstream file is patched.

## TP2 all-reduce + add + RMSNorm (`tp2_ar_fused_add_rms_norm.cu`)

`tp2_ar_fused_add_rms_norm.cu` and `vllm_sm70/ar_rms_fusion.py` are original
to vllm-sm70. They use `staged_barrier_at_start` (see *Shared* below).

## Greedy top-1 exchange (`top1_custom_ar.cu`)

Source: 1CatAI/1Cat-vLLM at commit `4d57473db67e`.

| here | source | status |
|---|---|---|
| `top1_custom_ar.cu: staged_cross_device_top1_argmax<ngpus>` | `csrc/custom_all_reduce.cuh:1720-1750` `cross_device_top1_argmax<ngpus>` | adapted: staged (below); tie rule (`top1_better`: NaN first, larger value, lowest id) and `llrintf` id decode verbatim |
| `custom_ar_top1_argmax` (host) | `csrc/custom_all_reduce.cu:1203-1229` `top1_argmax` + `custom_all_reduce.cuh:3072-3106` `CustomAllreduce::top1_argmax` | adapted: one function on upstream's handle; same checks (FP32 pair, 2-256 values, int64 output of numel/2), same 1x128 launch and 2/4/6/8 rank cases; `int64_t` handle |
| `TORCH_LIBRARY_FRAGMENT(_sm70_C)` def `custom_ar_top1_argmax` | `csrc/torch_bindings.cpp:1718-1721` (`_C_custom_ar` `top1_argmax`) | renamed in `_sm70_C`; `Tensor!` -> `Tensor(a!)` |
| `vllm_sm70/sample_greedy.py: exchange_custom_ar` | `vllm/_custom_ops.py:3239-3246`, `CustomAllreduce.top1_argmax`/`custom_top1_argmax` (custom_all_reduce.py:723-742, :929-950) | adapted: called with `ca._ptr`, `ca.buffer_ptrs[ca.rank]`, `ca.max_size` of upstream's `get_tp_group().device_communicator.ca_comm`, as `ar_rms_fusion` reaches it |

Changed: each rank stores its pair into its own registered staging buffer
inside the kernel (the source copies it with `cudaMemcpyAsync` and pushes it
onto `graph_unreg_buffers_` under capture). No capture branch. Default off
(`VLLM_SM70_TOP1_CUSTOM_AR=1` opts in; the source defaults on).

## Shared (`custom_ar_common.cuh`)

The ABI `static_assert`s on upstream's `Signal`, `RankData`, `RankSignals`
and `CustomAllreduce` are original. `staged_barrier_at_start` is from
1CatAI/1Cat-vLLM at commit `4d57473db67e`, `csrc/custom_all_reduce.cuh:617-631`
(`barrier_at_start` with its system fences: `st_flag_sys_visible` :560,
`membar_sys` :575); upstream's `barrier_at_start` has no system fence.
`sources.cmake` (new) refuses headers other than the pinned ones.
