// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Vocab-parallel top-32 candidate selection (SM70).
//
// sm70_local_top32_half: each TP rank selects the 32 largest of its FP16
// logits shard (2048-logit tile sorts, then one merge per row) and returns
// them as one FP32 row [32 values (descending), 32 global token ids as exact
// floats]. The caller all-gathers these rows across TP ranks (rank-major,
// dim 0) and samples them (vllm_sm70/sample_gumbel.py).

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kLocalK = 32;
constexpr int kWireWidth = 2 * kLocalK;
constexpr int kSelectThreads = 256;
constexpr int kTileItems = 8;
constexpr int kTile = kSelectThreads * kTileItems;  // 2048 logits per block
constexpr int kMaxTiles = 128;                      // shard <= 262144 logits
constexpr int kMaxRows = 8;

static_assert(16 * kSelectThreads >= kMaxTiles * kLocalK);

// Order-preserving 16-bit key of an FP16 value; 0 is reserved for "empty".
// -0 sorts as +0 and NaN sorts below -inf.
__device__ __forceinline__ uint32_t half_order(uint32_t bits) {
  if ((bits & 0x7fffu) == 0u) {
    bits = 0u;
  }
  if ((bits & 0x7fffu) > 0x7c00u) {
    return 1u;
  }
  return (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

// Stage 1: per 2048-logit tile, the 32 largest as (order << 16 | ~local).
__global__ void __launch_bounds__(kSelectThreads)
    local_top32_tile_kernel(const uint16_t* __restrict__ logits,
                            int64_t row_stride, int num_cols, int num_valid,
                            int tiles, bool vector_loads,
                            uint32_t* __restrict__ partial) {
  using Sort = cub::BlockRadixSort<uint32_t, kSelectThreads, kTileItems>;
  __shared__ typename Sort::TempStorage storage;

  const int row = blockIdx.y;
  const int tile = blockIdx.x;
  const uint16_t* src = logits + row * row_stride;
  const int local_base = threadIdx.x * kTileItems;
  const int base = tile * kTile + local_base;

  uint16_t bits[kTileItems];
  if (vector_loads && base + kTileItems <= num_cols) {
    const uint4 packed = *reinterpret_cast<const uint4*>(src + base);
    const uint16_t* lanes = reinterpret_cast<const uint16_t*>(&packed);
#pragma unroll
    for (int i = 0; i < kTileItems; ++i) {
      bits[i] = lanes[i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < kTileItems; ++i) {
      bits[i] = base + i < num_cols ? src[base + i] : uint16_t(0);
    }
  }

  uint32_t keys[kTileItems];
#pragma unroll
  for (int i = 0; i < kTileItems; ++i) {
    keys[i] = base + i < num_valid
                  ? (half_order(bits[i]) << 16) |
                        (0xffffu - static_cast<uint32_t>(local_base + i))
                  : 0u;
  }
  // Only the value half needs ordering; the tile offset rides along.
  Sort(storage).SortDescending(keys, 16, 32);

  uint32_t* out =
      partial + (static_cast<int64_t>(row) * tiles + tile) * kLocalK;
#pragma unroll
  for (int i = 0; i < kTileItems; ++i) {
    const int rank = local_base + i;
    if (rank < kLocalK) {
      out[rank] = keys[i];
    }
  }
}

// Stage 2: per row, the 32 largest of the tiles' candidates -> wire row.
template <int Items>
__global__ void __launch_bounds__(kSelectThreads)
    local_top32_merge_kernel(const uint16_t* __restrict__ logits,
                             int64_t row_stride, int tiles,
                             int64_t vocab_start,
                             const uint32_t* __restrict__ partial,
                             float* __restrict__ wire) {
  using Sort = cub::BlockRadixSort<uint32_t, kSelectThreads, Items>;
  __shared__ typename Sort::TempStorage storage;

  const int row = blockIdx.x;
  const int count = tiles * kLocalK;
  const uint32_t* row_partial = partial + static_cast<int64_t>(row) * count;

  uint32_t keys[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int position = threadIdx.x * Items + i;
    const uint32_t key = position < count ? row_partial[position] : 0u;
    keys[i] = key == 0u ? 0u
                        : (key & 0xffff0000u) |
                              (0xffffu - static_cast<uint32_t>(position));
  }
  Sort(storage).SortDescending(keys, 16, 32);

  float* out = wire + static_cast<int64_t>(row) * kWireWidth;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int rank = threadIdx.x * Items + i;
    if (rank < kLocalK) {
      float value = -INFINITY;
      float token = -1.f;
      if (keys[i] != 0u) {
        const int position = static_cast<int>(0xffffu - (keys[i] & 0xffffu));
        const int local = static_cast<int>(
            0xffffu - (row_partial[position] & 0xffffu));
        const int index = (position / kLocalK) * kTile + local;
        value = __half2float(
            __ushort_as_half(logits[row * row_stride + index]));
        token = static_cast<float>(vocab_start + index);
      }
      out[rank] = value;
      out[kLocalK + rank] = token;
    }
  }
}


}  // namespace

torch::Tensor sm70_local_top32_half(torch::Tensor logits, int64_t vocab_start,
                                    int64_t num_valid) {
  TORCH_CHECK(logits.is_cuda(), "sm70_local_top32_half: logits must be CUDA");
  TORCH_CHECK(logits.scalar_type() == torch::kHalf,
              "sm70_local_top32_half: logits must be float16");
  TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1,
              "sm70_local_top32_half: logits must be row-major 2D");
  const int64_t rows = logits.size(0);
  const int64_t cols = logits.size(1);
  const int64_t tiles = (cols + kTile - 1) / kTile;
  TORCH_CHECK(rows >= 1 && rows <= kMaxRows,
              "sm70_local_top32_half: unsupported row count");
  TORCH_CHECK(tiles <= kMaxTiles && num_valid >= kLocalK && num_valid <= cols,
              "sm70_local_top32_half: unsupported shard width");
  TORCH_CHECK(vocab_start >= 0 && vocab_start + cols <= (int64_t(1) << 24),
              "sm70_local_top32_half: token ids must fit FP32 exactly");
  TORCH_CHECK(rows == 1 || (logits.stride(0) >= cols &&
                            logits.stride(0) <= (int64_t(1) << 31) / rows),
              "sm70_local_top32_half: unsupported row stride");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  auto partial = torch::empty({rows, tiles * kLocalK},
                              logits.options().dtype(torch::kInt32));
  auto wire =
      torch::empty({rows, kWireWidth}, logits.options().dtype(torch::kFloat32));
  const auto* data = reinterpret_cast<const uint16_t*>(logits.data_ptr());
  const int64_t row_stride = rows == 1 ? cols : logits.stride(0);
  const bool vector_loads =
      reinterpret_cast<uintptr_t>(data) % 16 == 0 && row_stride % 8 == 0;
  auto* partial_keys = reinterpret_cast<uint32_t*>(partial.data_ptr<int32_t>());
  auto stream = at::cuda::getCurrentCUDAStream();
  local_top32_tile_kernel<<<dim3(tiles, rows), kSelectThreads, 0, stream>>>(
      data, row_stride, static_cast<int>(cols), static_cast<int>(num_valid),
      static_cast<int>(tiles), vector_loads, partial_keys);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (tiles * kLocalK <= 8 * kSelectThreads) {
    local_top32_merge_kernel<8><<<rows, kSelectThreads, 0, stream>>>(
        data, row_stride, static_cast<int>(tiles), vocab_start, partial_keys,
        wire.data_ptr<float>());
  } else {
    local_top32_merge_kernel<16><<<rows, kSelectThreads, 0, stream>>>(
        data, row_stride, static_cast<int>(tiles), vocab_start, partial_keys,
        wire.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return wire;
}
