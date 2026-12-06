// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Top-32 candidate op registration in `_sm70_C`. Source: PROVENANCE.md.
//
// The kernels allocate only their output and one per-call scratch tensor
// (through the caching allocator, so graph capture takes them from the graph
// pool).

#include <torch/all.h>
#include <torch/library.h>

torch::Tensor sm70_local_top32_half(torch::Tensor logits, int64_t vocab_start,
                                    int64_t num_valid);

TORCH_LIBRARY_FRAGMENT(_sm70_C, m) {
  m.def(
      "sm70_local_top32_half(Tensor logits, int vocab_start, int num_valid) "
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(_sm70_C, CUDA, m) {
  m.impl("sm70_local_top32_half", &sm70_local_top32_half);
}
