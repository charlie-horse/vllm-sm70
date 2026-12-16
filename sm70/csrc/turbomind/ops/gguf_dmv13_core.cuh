// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
// Small-M (M <= 8) GGUF Q4_K / Q6_K weight decode for mma.m8n8k4 on SM70.
// Weights are read from the lossless "planes" layout
// (vllm_sm70/quant/gguf_planes.py): a warp owns a 32-row tile and each lane
// one weight row. Per 32-weight step the integer codes become FP16 weights
// (Q4_K: one fp16 fma q * s + m; Q6_K: one fp16 multiply (q - 32) * s) and
// feed mma with FP32 accumulation. The per-step coefficients s and m are
// built from the raw GGUF block scale bytes.
#include <c10/util/Exception.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace gguf_tmq {

enum Fmt { Q4K = 0, Q6K = 2 };

// One projection (of one expert, or a dense weight). G = K / 128 groups of 4
// steps; a 256-weight GGUF block is 2 groups.
struct Seg {
  const uint4* codes;       // [T, 4G, 32 lanes] uint4: 4-bit codes
  const uint4* high;        // Q6_K: [T, G, 2, 32] uint4: high 2 bits
  const uint4* scale;       // [T, G/2, 32] uint4: 16 raw scale bytes
  const unsigned short* d;  // Q6_K: [T, G/2, 32] fp16 super-scale
  int n;
};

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

// Where accumulator value v (lane * 8 + i, of one warp's 8 x 32 tile) lands:
// activation row `token` and weight row `row` (0..31) of the tile.
__device__ __forceinline__ void acc_slot(int v, int& token, int& row) {
  const int lv = v >> 3, i = v & 7;
  token = (i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
  row = ((lv >> 2) & 3) * 8 +
        ((i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2));
}

inline int fmt_of(int64_t gtype) {
  TORCH_CHECK(gtype == 12 || gtype == 14,
              "gguf_tmq: GGUF type must be 12 (Q4_K) or 14 (Q6_K), got ",
              gtype);
  return gtype == 12 ? Q4K : Q6K;
}

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t lop_or(uint32_t a, uint32_t mask,
                                           uint32_t c) {
  uint32_t r;  // (a & mask) | c
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(mask), "r"(c));
  return r;
}

__device__ __forceinline__ half2 h2(uint32_t v) {
  return *reinterpret_cast<half2*>(&v);
}
__device__ __forceinline__ uint32_t u32(half2 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int FMT>
struct Ld {
  uint4 c[4];
  uint4 sc;
  uint4 hi[FMT == Q6K ? 2 : 1];
  unsigned short d;
};

// Load group g (4 steps of 32 weights) of tile t.
template <int FMT>
__device__ __forceinline__ void load(Ld<FMT>& L, const Seg& s, int t, int g,
                                     int G, int lane) {
  const size_t tg = static_cast<size_t>(t) * G + g;
  const size_t tb = static_cast<size_t>(t) * (G / 2) + (g >> 1);
  L.sc = __ldcs(s.scale + tb * 32 + lane);
  if constexpr (FMT == Q6K) {
    L.hi[0] = __ldcs(s.high + (tg * 2) * 32 + lane);
    L.hi[1] = __ldcs(s.high + (tg * 2 + 1) * 32 + lane);
    L.d = __ldcs(s.d + tb * 32 + lane);
  }
  const size_t Sp = static_cast<size_t>(G) * 4;
#pragma unroll
  for (int st = 0; st < 4; ++st)
    L.c[st] = __ldcs(s.codes + (static_cast<size_t>(t) * Sp + g * 4 + st) * 32 +
                     lane);
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ float f16_bits(uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// Q4_K 6-bit scale and min of sub-block j (0..7) from the 12 scale bytes
// (block bytes 4..15 = ks.y, ks.z, ks.w), as llama.cpp get_scale_min_k4.
__device__ __forceinline__ void q4k_scale_min(const uint4& ks, int j,
                                              uint32_t& sc, uint32_t& mn) {
  if (j < 4) {
    sc = (ks.y >> (8 * j)) & 63u;
    mn = (ks.z >> (8 * j)) & 63u;
  } else {
    const int sh = 8 * (j - 4);
    const uint32_t q = ks.w >> sh;
    sc = (q & 15u) | (((ks.y >> sh) >> 6 & 3u) << 4);
    mn = ((q >> 4) & 15u) | (((ks.z >> sh) >> 6 & 3u) << 4);
  }
}

// Decode step st of a group into 16 half2 in k order. hb = group & 1 (which
// half of the 256-weight block); the step is sub-block 4 * hb + st.
template <int FMT>
__device__ __forceinline__ void decode(const Ld<FMT>& L, int st, int hb,
                                       uint32_t (&hw)[16]) {
  const uint32_t MAGIC = 0x64006400u;
  const int j = 4 * hb + st;
  const uint32_t cr[4] = {L.c[st].x, L.c[st].y, L.c[st].z, L.c[st].w};
  if constexpr (FMT == Q4K) {
    // s = fp16(d * sc_j), m = fp16(-dmin * mn_j); weight = fp16(q * s + m).
    uint32_t scq, mnq;
    q4k_scale_min(L.sc, j, scq, mnq);
    const float d = f16_bits(L.sc.x & 0xffffu);
    const float dmin = f16_bits(L.sc.x >> 16);
    const half2 s2 = __float2half2_rn(d * static_cast<float>(scq));
    const half2 m2 = __float2half2_rn(-dmin * static_cast<float>(mnq));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t h = lop_or(cr[c] >> (4 * k), 0x000f000fu, MAGIC);
        hw[4 * c + k] = u32(__hfma2(__hsub2(h2(h), h2(MAGIC)), s2, m2));
      }
    }
  } else {
    // 16-weight sub-blocks 2j and 2j+1: s = fp16(d * sc_i) (int8 sc_i);
    // weight = fp16((q - 32) * s).
    const uint32_t w = word(L.sc, j >> 1) >> (16 * (j & 1));
    const float d = f16_bits(L.d);
    const half2 s0 = __float2half2_rn(
        d * static_cast<float>(static_cast<int8_t>(w & 0xffu)));
    const half2 s1 = __float2half2_rn(
        d * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)));
    const uint4& hv = L.hi[st >> 1];
    const uint32_t hx = (st & 1) ? hv.z : hv.x;
    const uint32_t hy = (st & 1) ? hv.w : hv.y;
    const half2 bias = h2(0x64206420u);  // 1056 = 1024 + 32
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t hbits = c < 2 ? hx : hy;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int s = 2 * (4 * (c & 1) + k) - 4;
        const uint32_t sh = s >= 0 ? (hbits >> (s >= 0 ? s : 0))
                                   : (hbits << (s < 0 ? -s : 0));
        const uint32_t extra = lop_or(sh, 0x00300030u, MAGIC);
        const uint32_t h = lop_or(cr[c] >> (4 * k), 0x000f000fu, extra);
        hw[4 * c + k] = u32(__hmul2(__hsub2(h2(h), bias), c < 2 ? s0 : s1));
      }
    }
  }
}

// One 32-row tile over groups [g0, g1) of K (G groups in all) for up to 8
// activation rows: warp (kslot, pid) takes groups g0 + kslot, g0 + kslot +
// KW, ...; the TN warps of a kslot share the activations, double buffered in
// shared memory (xs: KW * 256 uint4). Row i of the mma is activation row
// rmap[i] (i < M), zero otherwise.
template <int FMT, int KW, int TN>
__device__ __forceinline__ void body6(const Seg& sg, int t, int kslot, int pid,
                                      int g0, int g1, int G,
                                      const half* __restrict__ x, int ldx,
                                      int M, uint4* xs, float (&acc)[8],
                                      const int* rmap) {
  constexpr int PARTS = 4 / TN;
  const int lane = threadIdx.x % 32;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  Ld<FMT> A;
  int g = g0 + kslot;
  uint4* slot = xs + kslot * 256;
  uint4 X[PARTS];
  auto xload = [&](int gg) {
#pragma unroll
    for (int jj = 0; jj < PARTS; ++jj) {
      const int idx = lane + 32 * (pid + TN * jj), c = idx >> 3, row = idx & 7;
      X[jj] = make_uint4(0, 0, 0, 0);
      if (row < M)
        X[jj] = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(rmap[row]) * ldx + gg * 128 + c * 8));
    }
  };
  auto xstore = [&](int b) {
#pragma unroll
    for (int jj = 0; jj < PARTS; ++jj)
      slot[b * 128 + lane + 32 * (pid + TN * jj)] = X[jj];
  };
  auto xsync = [&]() {
    if constexpr (TN > 1)
      asm volatile("bar.sync %0, %1;" ::"r"(kslot + 1), "r"(TN * 32)
                   : "memory");
    else
      __syncwarp();
  };
  if (g < g1) {
    load<FMT>(A, sg, t, g, G, lane);
    xload(g);
  }
  __syncthreads();
  if (g >= g1) return;
  xstore(0);
  xsync();
  int cur = 0;
  while (true) {
    Ld<FMT> B;
    const int gn = g + KW;
    const bool more = gn < g1;
    if (more) {
      load<FMT>(B, sg, t, gn, G, lane);
      xload(gn);
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint4* xp = slot + cur * 128 + (st * 4) * 8 + r;
      uint4 xa[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) xa[j] = xp[j * 8];
      uint32_t hw[16];
      decode<FMT>(A, st, g & 1, hw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma(acc, xa[j].x, xa[j].y, hw[4 * j], hw[4 * j + 1]);
        mma(acc, xa[j].z, xa[j].w, hw[4 * j + 2], hw[4 * j + 3]);
      }
    }
    if (!more) break;
    cur ^= 1;
    xstore(cur);
    xsync();
    A = B;
    g = gn;
  }
}

}  // namespace gguf_tmq
