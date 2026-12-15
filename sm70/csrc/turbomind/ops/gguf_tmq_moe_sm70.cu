// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Routed-expert MoE decode (M <= 8 tokens) for GGUF Q4_K / Q6_K experts on
// SM70, grouped by expert: every expert tile is read and decoded once per
// call however many tokens picked it. The tokens routed to an expert form the
// mma M dimension. Weights are the lossless planes of
// vllm_sm70/quant/gguf_planes.py, one uint8 run per expert.
//   gate/up: hidden[route] = fp16(silu(fp16(gate))) * fp16(up).
//   down:    out[token] = fp16(sum over routes of fp16(down) * weight), the
//            sum in FP32.
// The launch grids depend only on (M, top_k, n, H), so both ops can be
// captured in a CUDA graph.
#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "gguf_dmv13_core.cuh"

namespace gguf_tmq {
constexpr int TN = 2, MAXT = 8, MAXR = 256, MAXC = 32;
// Gate/up: k-slots per CTA (CTA = 2 * kGateUpSlots warps).
constexpr int kGateUpSlots = 4;
// Down: distinct experts per CTA, one per warp. vllm_sm70/ops/gguf_tmq.py
// sizes the workspace with the same value (DOWN_WARPS).
constexpr int kDownWarps = 4;

// Byte offsets of the planes inside one projection's run.
struct PlaneOff {
  int64_t high, scale, d, bytes;
};

inline PlaneOff plane_offsets(int fmt, int64_t n, int64_t k) {
  const int64_t codes = n * k / 2, nb = k / 256;
  if (fmt == Q4K) return {0, codes, 0, codes + 16 * n * nb};
  const int64_t scale = codes + n * k / 4, d = scale + 16 * n * nb;
  return {codes, scale, d, d + 2 * n * nb};
}

__device__ __forceinline__ Seg make_seg(const uint8_t* base,
                                        const PlaneOff& off, int n) {
  Seg s{};
  s.codes = reinterpret_cast<const uint4*>(base);
  s.high = reinterpret_cast<const uint4*>(base + off.high);
  s.scale = reinterpret_cast<const uint4*>(base + off.scale);
  s.d = reinterpret_cast<const unsigned short*>(base + off.d);
  s.n = n;
  return s;
}

struct EArgs {
  const uint8_t* w;   // [E, estride] bytes
  long long estride;  // bytes per expert (gate + up)
  long long up_off;   // byte offset of the up projection
  PlaneOff off;       // within one projection
  const half* x;
  int ldx;
  const int* ids;
  int routes, top_k, n, K;
  half* hout;  // [routes, n]
};

// blockIdx.y = distinct-expert slot (ascending expert id), blockIdx.x =
// 32-row tile of n. Warp (kslot, tin): tin 0 = gate, 1 = up.
template <int FMT, int KW>
__global__ void __launch_bounds__(32 * KW * TN) moe_gu(EArgs a) {
  extern __shared__ uint4 smem[];
  __shared__ int sid[MAXR], s_expert, s_cnt, s_route[MAXC], s_tok[MAXC];
  const int t = threadIdx.x, warp = t / 32;
  // Distinct experts in ascending id order: slot u = u-th set bit of a
  // 512-bit presence mask.
  __shared__ unsigned s_mask[16];
  if (t < 16) s_mask[t] = 0u;
  if (t == 0) s_expert = -1;
  __syncthreads();
  for (int r = t; r < a.routes; r += blockDim.x) {
    const int e = a.ids[r];
    sid[r] = e;
    atomicOr(&s_mask[e >> 5], 1u << (e & 31));
  }
  __syncthreads();
  if (t < 32) {
    const unsigned w = t < 16 ? s_mask[t] : 0u;
    int c = __popc(w), pre = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pre, o);
      if (t >= o) pre += v;
    }
    const int before = pre - c, slot = blockIdx.y;
    if (t < 16 && slot >= before && slot < pre) {
      unsigned m = w;
      for (int q = 0; q < slot - before; ++q) m &= m - 1u;
      s_expert = t * 32 + (__ffs(m) - 1);
    }
  }
  __syncthreads();
  const int e = s_expert;
  if (e < 0) return;
  if (t < 32) {
    int cnt = 0;
    for (int base = 0; base < a.routes; base += 32) {
      const int r = base + t;
      const bool hit = r < a.routes && sid[r] == e;
      const unsigned bal = __ballot_sync(0xffffffffu, hit);
      if (hit) {
        const int j = cnt + __popc(bal & ((1u << t) - 1u));
        if (j < MAXC) {
          s_route[j] = r;
          s_tok[j] = r / a.top_k;
        }
      }
      cnt += __popc(bal);
    }
    if (t == 0) s_cnt = cnt < MAXC ? cnt : MAXC;
  }
  __syncthreads();
  const int cnt = s_cnt;
  const int tin = warp % TN, kslot = warp / TN;
  const Seg sg = make_seg(
      a.w + static_cast<int64_t>(e) * a.estride + (tin ? a.up_off : 0), a.off,
      a.n);
  const int G = a.K / 128;
  uint4* xs = smem;
  // Tokens that picked this expert are the mma M dimension, eight at a time.
  for (int c0 = 0; c0 < cnt; c0 += MAXT) {
    const int cc = cnt - c0 < MAXT ? cnt - c0 : MAXT;
    float acc[8] = {};
    body6<FMT, KW, TN>(sg, blockIdx.x, kslot, tin, G, a.x, a.ldx, cc, xs, acc,
                       s_tok + c0);
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp * 256 + (t % 32) * 8 + i] = acc[i];
    __syncthreads();
    // 256 outputs (8 tokens x 32 rows) per tile.
    for (int v = t; v < 256; v += blockDim.x) {
      float g = 0.f, u = 0.f;
#pragma unroll
      for (int k = 0; k < KW; ++k) {
        g += red[(k * TN + 0) * 256 + v];
        u += red[(k * TN + 1) * 256 + v];
      }
      const int lv = v >> 3, i = v & 7;
      const int token = (i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
      const int col = (i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2);
      const int row = blockIdx.x * 32 + ((lv >> 2) & 3) * 8 + col;
      if (token < cc && row < a.n) {
        const float g16 = __half2float(__float2half_rn(g));
        const float u16 = __half2float(__float2half_rn(u));
        const half silu = __float2half_rn(g16 / (1.f + expf(-g16)));
        a.hout[static_cast<int64_t>(s_route[c0 + token]) * a.n + row] =
            __hmul(silu, __float2half_rn(u16));
      }
    }
    __syncthreads();
  }
}

// Down + weighted unroute. Grid (column tile of H, expert chunk). Warp w of
// chunk sp owns distinct expert sp * W + w (ascending id) for the tile; its
// mma rows are tokens (zero rows for tokens that did not pick it). The CTA
// sums its warps; with several chunks the last CTA of a tile adds the chunk
// partials in chunk order, so the result is deterministic. ws: [tiles, S,
// 256] floats; cnt: [tiles] ints, zero before the call and reset to zero.
template <int FMT, int W>
__global__ void __launch_bounds__(32 * W)
    moe_down2(const uint8_t* w2, long long estride, PlaneOff off,
              const half* h, const float* rw, const int* ids, int routes,
              int top_k, int M, int kin, half* out, int n, float* ws,
              int* cnt) {
  __shared__ int unique_experts[W], rm[W][MAXT], s_nu;
  __shared__ unsigned s_mask[16], s_pre[16];
  __shared__ float red[W][256];
  __shared__ bool s_last;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32, S = gridDim.y,
            sp = blockIdx.y;
  if (t < 16) s_mask[t] = 0u;
  for (int i = t; i < W * MAXT; i += blockDim.x) (&rm[0][0])[i] = -1;
  __syncthreads();
  for (int r = t; r < routes; r += blockDim.x) {
    const int e = ids[r];
    atomicOr(&s_mask[e >> 5], 1u << (e & 31));
  }
  __syncthreads();
  if (t < 32) {
    const unsigned w = t < 16 ? s_mask[t] : 0u;
    int pre = __popc(w);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pre, o);
      if (t >= o) pre += v;
    }
    if (t < 16) s_pre[t] = pre - __popc(w);
    if (t == 31) s_nu = pre;
  }
  __syncthreads();
  for (int r = t; r < routes; r += blockDim.x) {
    const int e = ids[r];
    const unsigned w = s_mask[e >> 5];
    const int u = s_pre[e >> 5] + __popc(w & ((1u << (e & 31)) - 1u)) - sp * W;
    if (u >= 0 && u < W) {
      unique_experts[u] = e;
      rm[u][r / top_k] = r;
    }
  }
  __syncthreads();
  const int nu = s_nu, G = kin / 128;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  float tot[8] = {};
  const int u = sp * W + warp;
  if (u < nu) {
    const int e = unique_experts[warp];
    const Seg sg = make_seg(w2 + static_cast<int64_t>(e) * estride, off, n);
    const int myroute = r8 < M ? rm[warp][r8] : -1;
    const half* hr = h + static_cast<int64_t>(myroute < 0 ? 0 : myroute) * kin;
    float acc[8] = {};
    Ld<FMT> A;
    load<FMT>(A, sg, blockIdx.x, 0, G, lane);
    for (int g = 0; g < G; ++g) {
      Ld<FMT> B;
      if (g + 1 < G) load<FMT>(B, sg, blockIdx.x, g + 1, G, lane);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint4 xa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          xa[j] = myroute >= 0 ? __ldg(reinterpret_cast<const uint4*>(
                                     hr + g * 128 + (st * 4 + j) * 8))
                               : make_uint4(0, 0, 0, 0);
        uint32_t hw[16];
        decode<FMT>(A, st, g & 1, hw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mma(acc, xa[j].x, xa[j].y, hw[4 * j], hw[4 * j + 1]);
          mma(acc, xa[j].z, xa[j].w, hw[4 * j + 2], hw[4 * j + 3]);
        }
      }
      if (g + 1 < G) A = B;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int r = token < M ? rm[warp][token] : -1;
      if (r >= 0) tot[i] = __half2float(__float2half_rn(acc[i])) * rw[r];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) red[warp][lane * 8 + i] = tot[i];
  __syncthreads();
  for (int v = t; v < 256; v += blockDim.x) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sum += red[w][v];
    if (S > 1)
      __stcg(ws + (static_cast<size_t>(blockIdx.x) * S + sp) * 256 + v, sum);
    else {
      const int lv = v >> 3, i = v & 7;
      const int token = (i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
      const int col = blockIdx.x * 32 + ((lv >> 2) & 3) * 8 +
                      ((i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (token < M && col < n)
        out[static_cast<int64_t>(token) * n + col] = __float2half_rn(sum);
    }
  }
  if (S == 1) return;
  __threadfence();
  __syncthreads();
  if (t == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == S - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  for (int v = t; v < 256; v += blockDim.x) {
    float sum = 0.f;
    for (int p = 0; p < S; ++p)
      sum += __ldcg(ws + (static_cast<size_t>(blockIdx.x) * S + p) * 256 + v);
    const int lv = v >> 3, i = v & 7;
    const int token = (i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
    const int col = blockIdx.x * 32 + ((lv >> 2) & 3) * 8 +
                    ((i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2));
    if (token < M && col < n)
      out[static_cast<int64_t>(token) * n + col] = __float2half_rn(sum);
  }
  if (t == 0) cnt[blockIdx.x] = 0;
}

int fmt_of(int64_t gtype) {
  TORCH_CHECK(gtype == 12 || gtype == 14,
              "gguf_tmq: GGUF type must be 12 (Q4_K) or 14 (Q6_K), got ",
              gtype);
  return gtype == 12 ? Q4K : Q6K;
}

void check_common(const torch::Tensor& ids, const torch::Tensor& w,
                  const torch::Tensor& act, int64_t m) {
  TORCH_CHECK(ids.is_cuda() && w.is_cuda() && act.is_cuda(),
              "gguf_tmq: tensors must be on CUDA");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.dim() == 2 &&
                  ids.is_contiguous(),
              "gguf_tmq: ids must be contiguous int32 [M, top_k]");
  TORCH_CHECK(m >= 1 && m <= MAXT && ids.size(0) == m,
              "gguf_tmq: 1 <= M <= 8 and ids.size(0) == M");
  TORCH_CHECK(ids.numel() <= MAXR, "gguf_tmq: M * top_k must be <= 256");
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.dim() == 2 &&
                  w.is_contiguous() && w.size(0) <= 512,
              "gguf_tmq: planes must be contiguous uint8 [E <= 512, P]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "gguf_tmq: planes must be 16-byte aligned");
  TORCH_CHECK(act.scalar_type() == torch::kHalf,
              "gguf_tmq: activations must be fp16");
}

}  // namespace gguf_tmq

void gguf_tmq_moe_gate_up_sm70_out(torch::Tensor hidden, torch::Tensor x,
                                   torch::Tensor ids, torch::Tensor w13,
                                   int64_t gtype, int64_t n) {
  using namespace gguf_tmq;
  const int fmt = fmt_of(gtype);
  const int64_t m = x.size(0), K = x.size(1);
  check_common(ids, w13, x, m);
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "gguf_tmq: x must be [M, K] with unit, 16-byte aligned rows");
  TORCH_CHECK(K % 256 == 0 && K > 0, "gguf_tmq: K must be a multiple of 256");
  TORCH_CHECK(n > 0 && n % 32 == 0 && n <= 512,
              "gguf_tmq: n must be a multiple of 32 and <= 512");
  TORCH_CHECK(hidden.is_cuda() && hidden.scalar_type() == torch::kHalf &&
                  hidden.is_contiguous() && hidden.dim() == 3 &&
                  hidden.size(0) == m && hidden.size(1) == ids.size(1) &&
                  hidden.size(2) == n,
              "gguf_tmq: hidden must be contiguous fp16 [M, top_k, n]");
  const PlaneOff off = plane_offsets(fmt, n, K);
  TORCH_CHECK(w13.size(1) == 2 * off.bytes,
              "gguf_tmq: w13 must be [E, 2 * plane_bytes(gtype, n, K)]");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  EArgs a{};
  a.w = w13.data_ptr<uint8_t>();
  a.estride = w13.size(1);
  a.up_off = off.bytes;
  a.off = off;
  a.x = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  a.ldx = static_cast<int>(x.stride(0));
  a.ids = ids.data_ptr<int>();
  a.routes = static_cast<int>(ids.numel());
  a.top_k = static_cast<int>(ids.size(1));
  a.n = static_cast<int>(n);
  a.K = static_cast<int>(K);
  a.hout = reinterpret_cast<half*>(hidden.data_ptr<at::Half>());
  const dim3 grid(a.n / 32, a.routes);
  constexpr int threads = 32 * TN * kGateUpSlots;
  const size_t smem = static_cast<size_t>(kGateUpSlots) * 256 * 16;
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (fmt == Q4K)
    moe_gu<Q4K, kGateUpSlots><<<grid, threads, smem, st>>>(a);
  else
    moe_gu<Q6K, kGateUpSlots><<<grid, threads, smem, st>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gguf_tmq_moe_down_sm70_out(torch::Tensor out, torch::Tensor hidden,
                                torch::Tensor ids, torch::Tensor weights,
                                torch::Tensor w2, int64_t gtype,
                                torch::Tensor ws, torch::Tensor cnt) {
  using namespace gguf_tmq;
  const int fmt = fmt_of(gtype);
  const int64_t m = out.size(0), H = out.size(1);
  check_common(ids, w2, hidden, m);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kHalf &&
                  out.dim() == 2 && out.is_contiguous(),
              "gguf_tmq: out must be contiguous fp16 [M, H]");
  TORCH_CHECK(H > 0 && H % 32 == 0, "gguf_tmq: H must be a multiple of 32");
  TORCH_CHECK(hidden.dim() == 3 && hidden.is_contiguous() &&
                  hidden.size(0) == m && hidden.size(1) == ids.size(1) &&
                  reinterpret_cast<uintptr_t>(hidden.data_ptr()) % 16 == 0,
              "gguf_tmq: hidden must be contiguous 16-byte aligned fp16 "
              "[M, top_k, n]");
  const int64_t kin = hidden.size(2);
  TORCH_CHECK(kin > 0 && kin % 256 == 0 && kin <= 512,
              "gguf_tmq: n must be 256 or 512");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kFloat &&
                  weights.is_contiguous() && weights.sizes() == ids.sizes(),
              "gguf_tmq: weights must be contiguous fp32 [M, top_k]");
  const PlaneOff off = plane_offsets(fmt, H, kin);
  TORCH_CHECK(w2.size(1) == off.bytes,
              "gguf_tmq: w2 must be [E, plane_bytes(gtype, H, n)]");
  const int routes = static_cast<int>(ids.numel());
  const int tiles = static_cast<int>(H / 32);
  const int S = (routes + kDownWarps - 1) / kDownWarps;
  float* wsp = nullptr;
  int* cp = nullptr;
  if (S > 1) {
    TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == torch::kFloat &&
                    ws.numel() >= static_cast<int64_t>(tiles) * S * 256,
                "gguf_tmq: ws must hold H / 32 * S * 256 fp32");
    TORCH_CHECK(cnt.is_cuda() && cnt.scalar_type() == torch::kInt32 &&
                    cnt.numel() >= tiles,
                "gguf_tmq: cnt must hold H / 32 zeroed int32");
    wsp = ws.data_ptr<float>();
    cp = cnt.data_ptr<int>();
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(out));
  const dim3 grid(tiles, S);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* hp = reinterpret_cast<const half*>(hidden.data_ptr<at::Half>());
  auto* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int top_k = static_cast<int>(ids.size(1));
  if (fmt == Q4K)
    moe_down2<Q4K, kDownWarps><<<grid, 32 * kDownWarps, 0, st>>>(
        w2.data_ptr<uint8_t>(), w2.size(1), off, hp,
        weights.data_ptr<float>(), ids.data_ptr<int>(), routes, top_k,
        static_cast<int>(m), static_cast<int>(kin), op, static_cast<int>(H),
        wsp, cp);
  else
    moe_down2<Q6K, kDownWarps><<<grid, 32 * kDownWarps, 0, st>>>(
        w2.data_ptr<uint8_t>(), w2.size(1), off, hp,
        weights.data_ptr<float>(), ids.data_ptr<int>(), routes, top_k,
        static_cast<int>(m), static_cast<int>(kin), op, static_cast<int>(H),
        wsp, cp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_sm70_C, m) {
  m.def(
      "gguf_tmq_moe_gate_up_sm70_out(Tensor(a!) hidden, Tensor x, "
      "Tensor ids, Tensor w13, int gtype, int n) -> ()");
  m.def(
      "gguf_tmq_moe_down_sm70_out(Tensor(a!) out, Tensor hidden, "
      "Tensor ids, Tensor weights, Tensor w2, int gtype, Tensor(b!) ws, "
      "Tensor(c!) cnt) -> ()");
}

TORCH_LIBRARY_IMPL(_sm70_C, CUDA, m) {
  m.impl("gguf_tmq_moe_gate_up_sm70_out", &gguf_tmq_moe_gate_up_sm70_out);
  m.impl("gguf_tmq_moe_down_sm70_out", &gguf_tmq_moe_down_sm70_out);
}
