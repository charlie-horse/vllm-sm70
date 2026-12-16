// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Dense GGUF Q4_K / Q6_K projection for small batches (M <= 8 rows) on SM70
// tensor cores: out[m, :n] = fp16(x[m] @ W.T), the sum in FP32. W is the
// lossless planes layout of vllm_sm70/quant/gguf_planes.py. A CTA owns TN
// 32-row tiles and one of `split` slices of K; with split > 1 the last CTA
// of a tile adds the slice partials in slice order, so the result is
// deterministic. The launch grid depends only on (n, split), so the op can
// be captured in a CUDA graph.
#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "gguf_dmv13_core.cuh"

namespace gguf_tmq {
constexpr int kDenseMaxRows = 8, kDenseMaxSplit = 8;

// Grid (n / (32 * TN), split). Warp (kslot, tin) runs tile
// blockIdx.x * TN + tin over every KW-th group of the CTA's K slice.
template <int FMT, int KW, int TN>
__global__ void __launch_bounds__(32 * KW * TN)
    dense_mv(const uint8_t* w, PlaneOff off, const half* x, int ldx, int M,
             int K, int n, half* out, int ldo, float* ws, int* cnt) {
  constexpr int W = KW * TN;
  extern __shared__ uint4 smem[];
  __shared__ int s_rows[kDenseMaxRows];
  __shared__ bool s_last;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int tin = warp % TN, kslot = warp / TN;
  const int split = gridDim.y, sp = blockIdx.y;
  if (t < kDenseMaxRows) s_rows[t] = t;
  __syncthreads();
  const int G = K / 128, gps = (G + split - 1) / split;
  const int g0 = min(G, sp * gps), g1 = min(G, g0 + gps);
  const Seg sg = make_seg(w, off, n);
  float acc[8] = {};
  body6<FMT, KW, TN>(sg, blockIdx.x * TN + tin, kslot, tin, g0, g1, G, x, ldx,
                     M, smem, acc, s_rows);
  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int i = 0; i < 8; ++i) red[warp * 256 + lane * 8 + i] = acc[i];
  __syncthreads();
  auto write = [&](int v, float s) {
    int token, row;
    acc_slot(v % 256, token, row);
    row += (blockIdx.x * TN + v / 256) * 32;
    if (token < M)
      out[static_cast<int64_t>(token) * ldo + row] = __float2half_rn(s);
  };
  float* part = ws + static_cast<size_t>(blockIdx.x) * split * TN * 256;
  for (int v = t; v < TN * 256; v += 32 * W) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KW; ++k) s += red[(k * TN + v / 256) * 256 + v % 256];
    if (split == 1)
      write(v, s);
    else
      __stcg(part + sp * TN * 256 + v, s);
  }
  if (split == 1) return;
  __threadfence();
  __syncthreads();
  if (t == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == split - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  for (int v = t; v < TN * 256; v += 32 * W) {
    float s = 0.f;
    for (int p = 0; p < split; ++p) s += __ldcg(part + p * TN * 256 + v);
    write(v, s);
  }
  if (t == 0) cnt[blockIdx.x] = 0;
}

template <int FMT, int KW, int TN>
void launch_dense(const uint8_t* w, const PlaneOff& off, const half* x,
                  int ldx, int M, int K, int n, half* out, int ldo, int split,
                  float* ws, int* cnt, cudaStream_t st) {
  // Activation double buffer (KW * 256 uint4) or the warp sums (W * 256
  // floats), whichever is larger.
  constexpr size_t xs = static_cast<size_t>(KW) * 256 * 16;
  constexpr size_t red = static_cast<size_t>(KW) * TN * 256 * 4;
  constexpr size_t smem = xs > red ? xs : red;
  const dim3 grid(n / (32 * TN), split);
  dense_mv<FMT, KW, TN><<<grid, 32 * KW * TN, smem, st>>>(
      w, off, x, ldx, M, K, n, out, ldo, ws, cnt);
}

}  // namespace gguf_tmq

void gguf_tmq_dense_sm70_out(torch::Tensor out, torch::Tensor x,
                             torch::Tensor w, int64_t gtype, int64_t split,
                             torch::Tensor ws, torch::Tensor cnt) {
  using namespace gguf_tmq;
  const int fmt = fmt_of(gtype);
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && w.is_cuda(),
              "gguf_tmq: tensors must be on CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.dim() == 2 &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "gguf_tmq: x must be fp16 [M, K] with unit, 16-byte aligned "
              "rows");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= kDenseMaxRows, "gguf_tmq: 1 <= M <= 8");
  TORCH_CHECK(K > 0 && K % 256 == 0, "gguf_tmq: K must be a multiple of 256");
  TORCH_CHECK(out.scalar_type() == torch::kHalf && out.dim() == 2 &&
                  out.size(0) == M && out.stride(1) == 1,
              "gguf_tmq: out must be fp16 [M, n] with unit column stride");
  const int64_t n = out.size(1);
  TORCH_CHECK(n > 0 && n % 32 == 0, "gguf_tmq: n must be a multiple of 32");
  const PlaneOff off = plane_offsets(fmt, n, K);
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
                  w.numel() == off.bytes,
              "gguf_tmq: w must be contiguous uint8 plane_bytes(gtype, n, K)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "gguf_tmq: planes must be 16-byte aligned");
  TORCH_CHECK(split >= 1 && split <= kDenseMaxSplit && split <= K / 128,
              "gguf_tmq: split must be 1..8 and at most K / 128");
  const int tn = n % 64 == 0 ? 2 : 1;
  const int ctas = static_cast<int>(n / (32 * tn));
  float* wsp = nullptr;
  int* cp = nullptr;
  if (split > 1) {
    TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == torch::kFloat &&
                    ws.numel() >= static_cast<int64_t>(n) * split * 8,
                "gguf_tmq: ws must hold n * split * 8 fp32");
    TORCH_CHECK(cnt.is_cuda() && cnt.scalar_type() == torch::kInt32 &&
                    cnt.numel() >= ctas,
                "gguf_tmq: cnt must hold n / 64 (n / 32 if n % 64) zeroed "
                "int32");
    wsp = ws.data_ptr<float>();
    cp = cnt.data_ptr<int>();
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* wp = w.data_ptr<uint8_t>();
  const auto* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  auto* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int ldx = static_cast<int>(x.stride(0));
  const int ldo = static_cast<int>(out.stride(0));
  const int s = static_cast<int>(split), m = static_cast<int>(M),
            k = static_cast<int>(K), nn = static_cast<int>(n);
  if (fmt == Q4K && tn == 2)
    launch_dense<Q4K, 4, 2>(wp, off, xp, ldx, m, k, nn, op, ldo, s, wsp, cp,
                            st);
  else if (fmt == Q4K)
    launch_dense<Q4K, 8, 1>(wp, off, xp, ldx, m, k, nn, op, ldo, s, wsp, cp,
                            st);
  else if (tn == 2)
    launch_dense<Q6K, 4, 2>(wp, off, xp, ldx, m, k, nn, op, ldo, s, wsp, cp,
                            st);
  else
    launch_dense<Q6K, 8, 1>(wp, off, xp, ldx, m, k, nn, op, ldo, s, wsp, cp,
                            st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_sm70_C, m) {
  m.def(
      "gguf_tmq_dense_sm70_out(Tensor(a!) out, Tensor x, Tensor w, "
      "int gtype, int split, Tensor(b!) ws, Tensor(c!) cnt) -> ()");
}

TORCH_LIBRARY_IMPL(_sm70_C, CUDA, m) {
  m.impl("gguf_tmq_dense_sm70_out", &gguf_tmq_dense_sm70_out);
}
