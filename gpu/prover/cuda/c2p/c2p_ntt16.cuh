// C2' commit encode v0: batched radix-16 DIF NTT over Goldilocks.
// Standalone (not wired into the prover). Canonical values in and out.
//
// Math. A row of N = 2^logn coefficients c, expansion E = 2^loge (rate 1/E).
// Block b of the output (N values) is the size-N NTT of c[i] s_b^i, in
// bit-reversed order: out[b N + r] = sum_i c[i] (s_b w^bitrev(r))^i, w = w_N.
// Roots follow the port rule w_n = 7^((p-1)/n), so w_16 = 2^156.
// A radix-16 DIF step on the digit at bits [bt-3, bt] of the block index:
//   x_j = x[base + j 2^(bt-3)], i = index mod 2^(bt-3);
//   Y = DFT16(x) (shift twiddles only, outputs in 4-bit reversed slots);
//   slot s gets Y_q w_(2^(bt+1))^(i q), q = bitrev4(s); stored in place.
// Radix-16 steps run from the top digit down; a radix-2^r tail (r = logn
// mod 4) covers bits [0, r) and needs no general twiddle.
#ifndef C2P_NTT16_CUH
#define C2P_NTT16_CUH

#include <cstdint>
#include <cstddef>
#include <vector>
#include "../fasr/gl64.cuh"

namespace c2p {

using fasr::gl_add;
using fasr::gl_sub;
using fasr::GL_P;

#if defined(__CUDACC__)
#define C2P_HD __host__ __device__ __forceinline__
#else
#define C2P_HD inline
#endif

// Exact canonical Goldilocks reduction of (hi * 2^64 + lo) mod GL_P.
// Uses np = P - hi0 * (2^32 - 1) = (~hi0) * 2^32 + (hi0 + 1) (zero ISETP/SEL).
C2P_HD uint64_t gl_reduce(uint64_t hi, uint64_t lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t lo0 = (uint32_t)lo, lo1 = (uint32_t)(lo >> 32);
  const uint32_t hi0 = (uint32_t)hi, hi1 = (uint32_t)(hi >> 32);
  uint32_t r0, r1;
  asm(
    "{\n\t"
    ".reg .u32 brw, np0, np1;\n\t"
    "sub.cc.u32   %0, %2, %5;\n\t"
    "subc.cc.u32  %1, %3, 0;\n\t"
    "subc.u32     brw, 0, 0;\n\t"
    "sub.cc.u32   %0, %0, brw;\n\t"
    "subc.u32     %1, %1, 0;\n\t"
    "add.cc.u32   np0, %4, 1;\n\t"
    "madc.lo.u32  np1, %4, 0xffffffff, 0xffffffff;\n\t"
    "sub.cc.u32   %0, %0, np0;\n\t"
    "subc.cc.u32  %1, %1, np1;\n\t"
    "subc.u32     brw, 0, 0;\n\t"
    "sub.cc.u32   %0, %0, brw;\n\t"
    "subc.u32     %1, %1, 0;\n\t"
    "}\n\t"
    : "=&r"(r0), "=&r"(r1)
    : "r"(lo0), "r"(lo1), "r"(hi0), "r"(hi1)
  );
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_reduce(hi, lo);
#endif
}

// Fast exact canonical reduction when lo0 == 0 (kk in [32, 63] shifts).
C2P_HD uint64_t gl_reduce_lo0(uint32_t hi1, uint32_t hi0, uint32_t lo1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t r0, r1;
  asm(
    "{\n\t"
    ".reg .u32 brw, np0, np1;\n\t"
    "sub.cc.u32   %0, 0, %4;\n\t"
    "subc.cc.u32  %1, %2, 0;\n\t"
    "subc.u32     brw, 0, 0;\n\t"
    "sub.cc.u32   %0, %0, brw;\n\t"
    "subc.u32     %1, %1, 0;\n\t"
    "add.cc.u32   np0, %3, 1;\n\t"
    "madc.lo.u32  np1, %3, 0xffffffff, 0xffffffff;\n\t"
    "sub.cc.u32   %0, %0, np0;\n\t"
    "subc.cc.u32  %1, %1, np1;\n\t"
    "subc.u32     brw, 0, 0;\n\t"
    "sub.cc.u32   %0, %0, brw;\n\t"
    "subc.u32     %1, %1, 0;\n\t"
    "}\n\t"
    : "=&r"(r0), "=&r"(r1)
    : "r"(lo1), "r"(hi0), "r"(hi1)
  );
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_reduce(((uint64_t)hi1 << 32) | hi0, (uint64_t)lo1 << 32);
#endif
}

// Fast exact canonical reduction when hi < 2^32 (hi1 == 0).
C2P_HD uint64_t gl_reduce_hi0(uint32_t hi0, uint64_t lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t lo0 = (uint32_t)lo, lo1 = (uint32_t)(lo >> 32);
  uint32_t r0, r1;
  asm(
    "{\n\t"
    ".reg .u32 brw, np0, np1;\n\t"
    "add.cc.u32   np0, %2, 1;\n\t"
    "madc.lo.u32  np1, %2, 0xffffffff, 0xffffffff;\n\t"
    "sub.cc.u32   %0, %3, np0;\n\t"
    "subc.cc.u32  %1, %4, np1;\n\t"
    "subc.u32     brw, 0, 0;\n\t"
    "sub.cc.u32   %0, %0, brw;\n\t"
    "subc.u32     %1, %1, 0;\n\t"
    "}\n\t"
    : "=&r"(r0), "=&r"(r1)
    : "r"(hi0), "r"(lo0), "r"(lo1)
  );
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_reduce((uint64_t)hi0, lo);
#endif
}

// Exact canonical Goldilocks multiply on FMA carry chain + PTX reduce.
C2P_HD uint64_t gl_mul(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t lo0, lo1, hi0, hi1;
  asm(
    "mul.lo.u32     %0, %4, %6;\n\t"
    "mul.hi.u32     %1, %4, %6;\n\t"
    "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
    "madc.hi.u32    %2, %4, %7, 0;\n\t"
    "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
    "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
    "addc.u32       %3, 0, 0;\n\t"
    "mad.lo.cc.u32  %2, %5, %7, %2;\n\t"
    "madc.hi.u32    %3, %5, %7, %3;\n\t"
    : "=&r"(lo0), "=&r"(lo1), "=&r"(hi0), "=&r"(hi1)
    : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
  );
  return gl_reduce(((uint64_t)hi1 << 32) | hi0, ((uint64_t)lo1 << 32) | lo0);
#else
  return fasr::gl_mul(a, b);
#endif
}

C2P_HD int bitrev4(int s) {
  return ((s & 1) << 3) | ((s & 2) << 1) | ((s & 4) >> 1) | ((s & 8) >> 3);
}

// Canonical add via hardware borrow chain (6 IADD3 + 1 IMAD.X, zero ISETP/SEL).
C2P_HD uint64_t add_c(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t r0, r1;
  asm(
    "{\n\t"
    ".reg .u32 nb0, nb1, brw;\n\t"
    "sub.cc.u32  nb0, 1, %4;\n\t"
    "subc.u32    nb1, 0xffffffff, %5;\n\t"
    "sub.cc.u32  %0, %2, nb0;\n\t"
    "subc.cc.u32 %1, %3, nb1;\n\t"
    "subc.u32    brw, 0, 0;\n\t"
    "sub.cc.u32  %0, %0, brw;\n\t"
    "subc.u32    %1, %1, 0;\n\t"
    "}\n\t"
    : "=&r"(r0), "=&r"(r1)
    : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
  );
  return ((uint64_t)r1 << 32) | r0;
#else
  const uint64_t nb = GL_P - b;
  return a >= nb ? a - nb : a + b;  // PIN_ADDC
#endif
}

// Canonical a - b via hardware borrow chain (4 IADD3 + 1 IMAD.X on sm_90).
C2P_HD uint64_t sub_m(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  return fasr::gl_sub(a, b);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t r0, r1;
  asm(
    "{\n\t"
    ".reg .u32 brw;\n\t"
    "sub.cc.u32  %0, %2, %4;\n\t"
    "subc.cc.u32 %1, %3, %5;\n\t"
    "subc.u32    brw, 0, 0;\n\t"
    "sub.cc.u32  %0, %0, brw;\n\t"
    "subc.u32    %1, %1, 0;\n\t"
    "}\n\t"
    : "=&r"(r0), "=&r"(r1)
    : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
  );
  return ((uint64_t)r1 << 32) | r0;
#else
  return (a - b) - (0xFFFFFFFFull & (uint64_t)(-(int64_t)(a < b)));  // PIN_SUBM
#endif
}

// Compile-time shift butterfly: 1-step exact shift for all kk in [0, 95].
template <int K>
C2P_HD void bfly_pow2_k(uint64_t& u, uint64_t& w) {
#ifdef C2P_ADD_V1
  const uint64_t s = gl_add(u, w);
#else
  const uint64_t s = add_c(u, w);
#endif
  uint64_t d = (K >= 96) ? sub_m(w, u) : sub_m(u, w);
  constexpr int kk = (K >= 96) ? (K - 96) : K;
  if constexpr (kk >= 64) {
    constexpr int sh = kk - 64;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t d0 = (uint32_t)d, d1 = (uint32_t)(d >> 32);
    const uint32_t t0 = d0 << sh;
    const uint32_t t1 = __funnelshift_r(d0, d1, 32 - sh);
    const uint32_t t2 = d1 >> (32 - sh);
#else
    const uint32_t t0 = (uint32_t)(d << sh);
    const uint32_t t1 = (uint32_t)(d >> (32 - sh));
    const uint32_t t2 = (uint32_t)(d >> (64 - sh));
#endif
    d = sub_m((uint64_t)t0 * 0xFFFFFFFFull, ((uint64_t)t2 << 32) | t1);
  } else if constexpr (kk > 0 && kk < 32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t d0 = (uint32_t)d, d1 = (uint32_t)(d >> 32);
    const uint32_t lo0 = d0 << kk;
    const uint32_t lo1 = __funnelshift_r(d0, d1, 32 - kk);
    const uint32_t hi0 = d1 >> (32 - kk);
    d = gl_reduce_hi0(hi0, ((uint64_t)lo1 << 32) | lo0);
#else
    d = gl_reduce_hi0((uint32_t)(d >> (64 - kk)), d << kk);
#endif
  } else if constexpr (kk >= 32) {
    constexpr int sh = kk - 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t d0 = (uint32_t)d, d1 = (uint32_t)(d >> 32);
    const uint32_t lo1 = d0 << sh;
    const uint32_t hi0 = (sh == 0) ? d1 : __funnelshift_r(d0, d1, 32 - sh);
    const uint32_t hi1 = (sh == 0) ? 0u : (d1 >> (32 - sh));
    d = gl_reduce_lo0(hi1, hi0, lo1);
#else
    d = gl_reduce(d >> (64 - kk), d << kk);
#endif
  }
  u = s;
  w = d;
}

// DIF butterfly with twiddle 2^k, k public < 192 (2^96 = -1):
// (u, w) <- (u + w, (u - w) 2^k). For k >= 96 the sign goes into the sub.
C2P_HD void bfly_pow2(uint64_t& u, uint64_t& w, int k) {
#ifdef C2P_ADD_V1
  uint64_t s = gl_add(u, w);  // v1 form, A/B builds only
#else
  uint64_t s = add_c(u, w);
#endif
  uint64_t d = k >= 96 ? sub_m(w, u) : sub_m(u, w);
  int kk = k >= 96 ? k - 96 : k;
  if (kk >= 64) { d = gl_reduce(d >> 32, d << 32); kk -= 32; }  // PIN_SHIFT2
  if (kk) d = gl_reduce(d >> (64 - kk), d << kk);
  u = s;
  w = d;
}

// In-register R-point DFT (R = 2, 4, 8, 16) with root w_R; radix-2 DIF, so
// slot s ends with output bitrev(s). w_(2h)^p = w_16^(8p/h) = 2^(156 8p/h).
// Stages by template recursion: every index is a constant, so v stays in
// registers (a runtime h loop put v in local memory on sm_90).
template <int R, int H, int BS, int P>
struct DftLoopP {
  static C2P_HD void run(uint64_t* v) {
    bfly_pow2_k<(156 * (8 / H) * P) % 192>(v[BS + P], v[BS + P + H]);  // PIN_W16
    DftLoopP<R, H, BS, P + 1>::run(v);
  }
};
template <int R, int H, int BS>
struct DftLoopP<R, H, BS, H> {
  static C2P_HD void run(uint64_t*) {}
};
template <int R, int H, int BS>
struct DftLoopBS {
  static C2P_HD void run(uint64_t* v) {
    DftLoopP<R, H, BS, 0>::run(v);
    DftLoopBS<R, H, BS + 2 * H>::run(v);
  }
};
template <int R, int H>
struct DftLoopBS<R, H, R> {
  static C2P_HD void run(uint64_t*) {}
};
template <int R, int H>
struct DftStage {
  static C2P_HD void run(uint64_t* v) {
    DftLoopBS<R, H, 0>::run(v);
    DftStage<R, H / 2>::run(v);
  }
};
template <int R>
struct DftStage<R, 0> {
  static C2P_HD void run(uint64_t*) {}
};
template <int R>
C2P_HD void dft_bitrev(uint64_t* v) {
  DftStage<R, R / 2>::run(v);
}

// One pass: bits [lo, lo + lp) of the block index, nsteps radix-16 steps,
// then a radix-2^tailr step at bits [0, tailr) (only when lo = 0).
// A CTA tile holds C = 2^logc columns x 2^lp digits: T = 2^(lp + logc).
struct Pass {
  int lo, lp, logc, nsteps, tailr;
};

struct NttArgs {
  const uint64_t* in;   // first pass: [rows][N] coefficients
  uint64_t* io;         // [rows][rstride]: blocks b0 .. b0 + nb - 1, N each
  int logn, loge;
  const uint64_t* twa;  // w_N^k = twa[k & 4095] twb[k >> 12], k < N / 16
  const uint64_t* twb;
  const uint64_t* sha;  // s_b^e = sha[b 4096 + (e & 4095)] shb[b shbs + (e >> 12)]
  const uint64_t* shb;  // sha == nullptr: no scaling (plain NTT)
  int shbs;
  int b0, nb;           // coset blocks held in io (all: 0, E)
  size_t rstride;       // io words per row (all blocks: E N)
  const uint64_t* twp;  // fused last pass: w_P^j, j < P = 2^lp (else null)
  const uint32_t* tlist;  // grid x indexes this list of tile ids (null: all)
  const uint64_t* sht;    // top first pass: s_b^(t 2^lo), [E][2^lp] (null: no fold)
};

// Tile slot of row t, column g. PAD adds 1 word per 2^max(logc, 4) words, so
// 16 rows of 1 column (a half-warp of a lo = 0 copy) hit 16 bank pairs.
template <bool PAD>
C2P_HD int tslot(int t, int g, int logc) {
  const int i = (t << logc) + g;
  return PAD ? i + (i >> (logc > 4 ? logc : 4)) : i;  // PIN_PAD
}
C2P_HD int tile_words(const Pass& ps, bool pad) {
  const int T = 1 << (ps.lp + ps.logc);
  return pad ? T + (T >> (ps.logc > 4 ? ps.logc : 4)) : T;
}

#if defined(__CUDACC__)

__device__ __forceinline__ uint64_t tw_at(const NttArgs& a, size_t k) {
  return gl_mul(__ldg(a.twa + (k & 4095)), __ldg(a.twb + (k >> 12)));
}
// DIRECT: twa is a full table w_N^k, k < N / 2 (the port's twiddles).
template <bool DIRECT>
__device__ __forceinline__ uint64_t tw_get(const NttArgs& a, size_t k) {
  return DIRECT ? __ldg(a.twa + k) : tw_at(a, k);
}

// Element (t, g) of the tile -> index e in the N-block.
__device__ __forceinline__ size_t elem_index(const Pass& ps, size_t G0, int l, int& t, int& g) {
  const int C = 1 << ps.logc;
  if (ps.logc <= ps.lo) {  // C-runs at stride 2^lo (coalesced in g)
    t = l >> ps.logc;
    g = l & (C - 1);
    size_t G = G0 + g;
    return ((G >> ps.lo) << (ps.lo + ps.lp)) | ((size_t)t << ps.lo) | (G & ((1ull << ps.lo) - 1));
  }
  // logc > lo: the CTA covers 1 contiguous range of T elements
  int c = l & ((1 << ps.lo) - 1);
  t = (l >> ps.lo) & ((1 << ps.lp) - 1);
  int hl = l >> (ps.lo + ps.lp);
  g = (hl << ps.lo) | c;
  return (G0 << ps.lp) + (size_t)l;
}

template <int R, bool PAD>
__device__ __forceinline__ void tail_step(uint64_t* sm, int T, int logc) {
  // tb = 0: group (th, g) holds t = th R + j, j < R. No general twiddle.
  constexpr int K = R == 2 ? 3 : R == 4 ? 2 : 1;
  for (int grp = threadIdx.x; grp < T / R; grp += blockDim.x) {
    int g = grp & ((1 << logc) - 1);
    int th = grp >> logc;
    if (PAD && logc == 3)  // swap th bits 0, K: a half-warp's rows sit 16 apart
      th ^= ((th ^ (th >> K)) & 1) * (1 | (1 << K));  // PIN_TSWAP
    uint64_t v[R];
#pragma unroll
    for (int j = 0; j < R; j++) v[j] = sm[tslot<PAD>(th * R + j, g, logc)];
    dft_bitrev<R>(v);
#pragma unroll
    for (int j = 0; j < R; j++) sm[tslot<PAD>(th * R + j, g, logc)] = v[j];
  }
}

// The radix-16 steps and the tail of 1 pass on a tile already in SMEM
// (slot tslot<PAD>(t, g)). Ends after a barrier.
// FOLD (top first pass of block fb): s^e = s^(t 2^lo) s^G; the load applied
// the t part, step 0 applies s^G with its twiddles (DFT16 is linear).
template <bool PAD, bool FOLD = false, bool DIRECT = false>
__device__ __forceinline__ void run_steps(uint64_t* sm, const NttArgs& a, const Pass& ps, size_t G0, int fb = 0,
                                          const uint64_t* c0_sm = nullptr) {
  const int T = 1 << (ps.lp + ps.logc);
  const int C = 1 << ps.logc;
  uint64_t* tsm = sm + tile_words(ps, PAD);  // PIN_TSM step k >= 1: powers w^q per (tl, g)
  for (int k = 0; k < ps.nsteps; k++) {
    const int tb = ps.lp - 4 * (k + 1);
    const int bt = ps.lo + tb + 3;          // top bit of the digit
    const int twsh = a.logn - bt - 1;       // w_(2^(bt+1)) = w_N^(2^twsh)
    const int stride = (1 << tb) << ps.logc;  // distinct (tl, g); 16^k groups share each
    if (k > 0 && bt > 3) {
      if ((blockDim.x & 31) == 0 && (stride * 8) <= (int)blockDim.x) {
        // 8 warp lanes per e: depth 5 instead of 14, full CTA utilization.
        const int e = (int)threadIdx.x >> 3;
        const int lane = (int)threadIdx.x & 7;
        uint64_t w = 0;
        if (e < stride && lane == 0) {
          size_t G = G0 + (e & (C - 1));
          size_t i = ((size_t)(e >> ps.logc) << ps.lo) | (G & ((1ull << ps.lo) - 1));
          w = tw_get<DIRECT>(a, i << twsh);
        }
        const int src = (int)(threadIdx.x & ~7u);
        uint32_t wlo = __shfl_sync(0xffffffffu, (uint32_t)w, src);
        uint32_t whi = __shfl_sync(0xffffffffu, (uint32_t)(w >> 32), src);
        if (e < stride) {
          w = ((uint64_t)whi << 32) | wlo;
          const uint64_t w2 = gl_mul(w, w);
          const uint64_t w4 = gl_mul(w2, w2);
          const uint64_t w8 = gl_mul(w4, w4);
          uint64_t p = w;
          if (lane == 1) p = w2;
          else if (lane == 2) p = gl_mul(w2, w);
          else if (lane == 3) p = w4;
          else if (lane == 4) p = gl_mul(w4, w);
          else if (lane == 5) p = gl_mul(w4, w2);
          else if (lane == 6) p = gl_mul(w4, gl_mul(w2, w));
          else if (lane == 7) p = w8;
          tsm[lane * stride + e] = p;
          if (lane < 7) tsm[(lane + 8) * stride + e] = gl_mul(w8, p);
        }
      } else {
        for (int e = threadIdx.x; e < stride; e += blockDim.x) {
          size_t G = G0 + (e & (C - 1));
          size_t i = ((size_t)(e >> ps.logc) << ps.lo) | (G & ((1ull << ps.lo) - 1));
          const uint64_t w = tw_get<DIRECT>(a, i << twsh);
          const uint64_t w2 = gl_mul(w, w);
          uint64_t p1 = w, p2 = w2;
          tsm[e] = p1;
          tsm[stride + e] = p2;
#pragma unroll
          for (int q = 3; q < 16; q += 2) {
            p1 = gl_mul(p1, w2);
            tsm[(q - 1) * stride + e] = p1;
            if (q + 1 < 16) {
              p2 = gl_mul(p2, w2);
              tsm[q * stride + e] = p2;
            }
          }
        }
      }
      __syncthreads();
    }
    for (int grp = threadIdx.x; grp < T / 16; grp += blockDim.x) {
      int g = grp & (C - 1);
      int rest = grp >> ps.logc;
      int tl = rest & ((1 << tb) - 1);
      int th = rest >> tb;
      int tbase = (th << (tb + 4)) | tl;
      uint64_t v[16];
#pragma unroll
      for (int j = 0; j < 16; j++) v[j] = sm[tslot<PAD>(tbase + (j << tb), g, ps.logc)];
      dft_bitrev<16>(v);
      if (bt > 3 && k == 0) {  // i = 0 at the lowest digit: no twiddle
        size_t G = G0 + g;
        size_t i = ((size_t)tl << ps.lo) | (G & ((1ull << ps.lo) - 1));
        const uint64_t w = tw_get<DIRECT>(a, i << twsh);
        const uint64_t w2 = gl_mul(w, w);
        uint64_t p0, p1;
        if (FOLD) {  // G < 2^lo in the top pass
          const uint64_t c0 = c0_sm
              ? c0_sm[g]
              : gl_mul(__ldg(a.sha + (size_t)fb * 4096 + (G & 4095)),
                       __ldg(a.shb + (size_t)fb * a.shbs + (G >> 12)));
          v[0] = gl_mul(v[0], c0);  // PIN_FOLD0
          p1 = gl_mul(w, c0);
          p0 = gl_mul(w2, c0);
        } else {
          p1 = w;
          p0 = w2;
        }
        v[8] = gl_mul(v[8], p1);  // PIN_TW1 slot bitrev4(1) = 8
        v[4] = gl_mul(v[4], p0);  // slot bitrev4(2) = 4
#pragma unroll
        for (int q = 3; q < 16; q += 2) {
          p1 = gl_mul(p1, w2);
          v[bitrev4(q)] = gl_mul(v[bitrev4(q)], p1);
          if (q + 1 < 16) {
            p0 = gl_mul(p0, w2);
            v[bitrev4(q + 1)] = gl_mul(v[bitrev4(q + 1)], p0);
          }
        }
      } else if (bt > 3) {
        const int e = (tl << ps.logc) + g;
        v[8] = gl_mul(v[8], tsm[e]);  // PIN_TWS1
#pragma unroll
        for (int q = 2; q < 16; q++) v[bitrev4(q)] = gl_mul(v[bitrev4(q)], tsm[(q - 1) * stride + e]);  // PIN_TWS
      }
#pragma unroll
      for (int j = 0; j < 16; j++) sm[tslot<PAD>(tbase + (j << tb), g, ps.logc)] = v[j];
    }
    __syncthreads();
  }
  if (ps.tailr == 1) tail_step<2, PAD>(sm, T, ps.logc);
  if (ps.tailr == 2) tail_step<4, PAD>(sm, T, ps.logc);
  if (ps.tailr == 3) tail_step<8, PAD>(sm, T, ps.logc);
  if (ps.tailr) __syncthreads();
}

// First-pass input element e of row (coefficients), times s_b^e if a coset.
__device__ __forceinline__ uint64_t first_in(const NttArgs& a, size_t row, int b, size_t e) {
  uint64_t x = __ldg(a.in + (row << a.logn) + e);
  if (a.sha) {  // coset shift s_b^e
    uint64_t s = gl_mul(__ldg(a.sha + (size_t)b * 4096 + (e & 4095)),
                        __ldg(a.shb + (size_t)b * a.shbs + (e >> 12)));
    x = gl_mul(x, s);  // PIN_COSET
  }
  return x;
}

// PAD: padded tile (the lo < logc copy has 16 rows per half-warp).
// Grid x: tiles (first pass, loops over the nb blocks) or tiles x nb.
// Min 1 block per SM: without it sm_90 ptxas picks 64 registers and spills.
// LIST: grid x indexes a.tlist (own instance: the list costs registers).
// FOLD: top first pass with a coset; see run_steps.
template <bool PAD, bool LIST = false, bool FOLD = false>
__global__ void __launch_bounds__(512, 1) k_ntt16_pass(NttArgs a, Pass ps, int first) {
  extern __shared__ uint64_t sm[];
  __shared__ uint64_t c0_sm[64];
  const int T = 1 << (ps.lp + ps.logc);
  const int C = 1 << ps.logc;
  const size_t N = (size_t)1 << a.logn;
  const int lt = a.logn - ps.lp - ps.logc;  // log2 tiles per N-block (no 64-bit divide)
  const size_t row = blockIdx.y;
  uint64_t* rowp = a.io + row * a.rstride;  // block b at rowp + (b - b0) N
  const uint32_t bx = LIST ? a.tlist[blockIdx.x] : blockIdx.x;  // PIN_TLIST
  size_t tib = first ? bx : bx & ((1u << lt) - 1);
  int b0 = first ? a.b0 : a.b0 + (int)(bx >> lt);
  int b1 = first ? a.b0 + a.nb : b0 + 1;
  const size_t G0 = tib << ps.logc;
  const bool vec2 = (!PAD) && (ps.logc <= ps.lo) && (ps.logc >= 1) && ((a.rstride & 1) == 0) &&
                    (FOLD || !first || a.sha == nullptr);
  const uint64_t* c0_ptr = (FOLD && C <= 64) ? c0_sm : nullptr;
  for (int b = b0; b < b1; b++) {
    if (c0_ptr && (int)threadIdx.x < C) {
      const size_t G = G0 + threadIdx.x;
      c0_sm[threadIdx.x] = gl_mul(__ldg(a.sha + (size_t)b * 4096 + (G & 4095)),
                                  __ldg(a.shb + (size_t)b * a.shbs + (G >> 12)));
    }
    if (vec2) {
      const size_t g_hi = (G0 >> ps.lo) << (ps.lo + ps.lp);
      const size_t g_lo0 = G0 & ((1ull << ps.lo) - 1);
      const int T2 = T >> 1;
      const int cmask = C - 1;
      const uint64_t* in_row = a.in + row * N;
      const uint64_t* sht_b = a.sht + ((size_t)b << ps.lp);
      uint64_t* io_b = rowp + (size_t)(b - a.b0) * N;
      for (int l2 = threadIdx.x; l2 < T2; l2 += blockDim.x) {
        const int l = l2 << 1;
        const int t = l >> ps.logc;
        const int g = l & cmask;
        const size_t e = g_hi | ((size_t)t << ps.lo) | (g_lo0 + g);
        ulonglong2 v2;
        if (FOLD) {
          v2 = __ldg(reinterpret_cast<const ulonglong2*>(in_row + e));
          const uint64_t st = __ldg(sht_b + t);  // PIN_FOLDT
          v2.x = gl_mul((uint64_t)v2.x, st);
          v2.y = gl_mul((uint64_t)v2.y, st);
        } else if (first) {
          v2 = __ldg(reinterpret_cast<const ulonglong2*>(in_row + e));
        } else {
          v2 = *reinterpret_cast<const ulonglong2*>(io_b + e);
        }
        *reinterpret_cast<ulonglong2*>(sm + l) = v2;
      }
    } else {
      for (int l = threadIdx.x; l < T; l += blockDim.x) {
        int t, g;
        size_t e = elem_index(ps, G0, l, t, g);
        uint64_t x;
        if (FOLD) {
          x = gl_mul(__ldg(a.in + row * N + e), __ldg(a.sht + ((size_t)b << ps.lp) + t));  // PIN_FOLDT
        } else if (first) {
          x = __ldg(a.in + row * N + e);
          if (a.sha) {  // coset shift s_b^e
            uint64_t s = gl_mul(__ldg(a.sha + (size_t)b * 4096 + (e & 4095)),
                                __ldg(a.shb + (size_t)b * a.shbs + (e >> 12)));
            x = gl_mul(x, s);  // PIN_COSET
          }
        } else {
          x = rowp[(size_t)(b - a.b0) * N + e];
        }
        sm[tslot<PAD>(t, g, ps.logc)] = x;
      }
    }
    __syncthreads();
    run_steps<PAD, FOLD>(sm, a, ps, G0, b, c0_ptr);
    if (vec2) {
      const size_t g_hi = (G0 >> ps.lo) << (ps.lo + ps.lp);
      const size_t g_lo0 = G0 & ((1ull << ps.lo) - 1);
      const int T2 = T >> 1;
      const int cmask = C - 1;
      uint64_t* io_b = rowp + (size_t)(b - a.b0) * N;
      for (int l2 = threadIdx.x; l2 < T2; l2 += blockDim.x) {
        const int l = l2 << 1;
        const int t = l >> ps.logc;
        const int g = l & cmask;
        const size_t e = g_hi | ((size_t)t << ps.lo) | (g_lo0 + g);
        *reinterpret_cast<ulonglong2*>(io_b + e) = *reinterpret_cast<const ulonglong2*>(sm + l);
      }
    } else {
      for (int l = threadIdx.x; l < T; l += blockDim.x) {
        int t, g;
        size_t e = elem_index(ps, G0, l, t, g);
        rowp[(size_t)(b - a.b0) * N + e] = sm[tslot<PAD>(t, g, ps.logc)];
      }
    }
    __syncthreads();
  }
}

#endif  // __CUDACC__

// ---------------------------------------------------------------- host side

inline uint64_t h_pow(uint64_t a, uint64_t e) { return fasr::gl_pow(a, e); }
inline uint64_t root_of(int logn) { return h_pow(7, (GL_P - 1) >> logn); }      // w_(2^logn)
inline uint64_t sigma_of(int d) { return h_pow(7, 1ull << (32 - d)); }          // sigma_d
inline size_t bitrev(size_t q, int bits) {
  size_t r = 0;
  for (int i = 0; i < bits; i++) r |= ((q >> i) & 1) << (bits - 1 - i);
  return r;
}

// Passes, top digit first. maxlogt: log2 tile size; minlogc: log2 of the
// shortest contiguous run (3 = 64 B).
// maxlast caps the last pass width (the fused kernel needs <= 9 bits).
inline std::vector<Pass> plan_passes(int logn, int maxlogt, int minlogc, int maxlast = 64) {
  const int r = logn % 4, S = logn / 4;
  int maxlp = maxlogt - minlogc;
  if (maxlp < 4) maxlp = 4;
  std::vector<Pass> rev;
  int k16 = S;
  while (k16 > 0 && (r + 4 * k16 > maxlp || r + 4 * k16 > maxlast)) k16--;
  int lo = 0, lp = r + 4 * k16;
  rev.push_back({0, lp, 0, k16, r});
  lo = lp;
  int left = S - k16, per = maxlp / 4;
  while (left > 0) {
    int s = left < per ? left : per;
    rev.push_back({lo, 4 * s, 0, s, 0});
    lo += 4 * s;
    left -= s;
  }
  std::vector<Pass> out(rev.rbegin(), rev.rend());
  for (auto& p : out) {
    int logc = maxlogt - p.lp;
    if (logc > logn - p.lp) logc = logn - p.lp;
    if (logc < 0) logc = 0;
    p.logc = logc;
  }
  return out;
}

// The pass pads its tile when its copy runs along t (lo < logc).
inline bool pass_pad(const Pass& ps) { return ps.logc > ps.lo; }

// Dynamic SMEM bytes of 1 pass: the tile plus the step-1 power table.
inline size_t pass_smem(const Pass& ps, bool pad) {
  const size_t T = (size_t)1 << (ps.lp + ps.logc);
  return (size_t)tile_words(ps, pad) * 8 + (ps.nsteps >= 2 ? 15 * (T >> 8) * 8 : 0);
}

// Twiddle and shift tables for 1 shape (host values; caller uploads).
struct NttTables {
  std::vector<uint64_t> twa, twb, sha, shb;
  int shbs = 0;
};

inline NttTables make_tables(int logn, const std::vector<uint64_t>& shifts) {
  NttTables t;
  const size_t N = (size_t)1 << logn;
  const uint64_t w = root_of(logn);
  t.twa.resize(4096);
  uint64_t x = 1;
  for (int k = 0; k < 4096; k++) { t.twa[k] = x; x = gl_mul(x, w); }
  size_t nb = N / 16 / 4096;
  if (nb < 1) nb = 1;
  t.twb.resize(nb);
  const uint64_t w4096 = h_pow(w, 4096);
  x = 1;
  for (size_t k = 0; k < nb; k++) { t.twb[k] = x; x = gl_mul(x, w4096); }
  if (!shifts.empty()) {
    size_t sb = (N + 4095) / 4096;
    t.shbs = (int)sb;
    t.sha.resize(shifts.size() * 4096);
    t.shb.resize(shifts.size() * sb);
    for (size_t b = 0; b < shifts.size(); b++) {
      uint64_t s = shifts[b], y = 1;
      for (int k = 0; k < 4096; k++) { t.sha[b * 4096 + k] = y; y = gl_mul(y, s); }
      const uint64_t s4096 = h_pow(s, 4096);
      y = 1;
      for (size_t k = 0; k < sb; k++) { t.shb[b * sb + k] = y; y = gl_mul(y, s4096); }
    }
  }
  return t;
}

// Fold table of a top first pass (lo, lp): s_b^(t 2^lo) for t < 2^lp, per block.
inline std::vector<uint64_t> fold_table(const std::vector<uint64_t>& shifts, int lo, int lp) {
  std::vector<uint64_t> t(shifts.size() << lp);
  for (size_t b = 0; b < shifts.size(); b++) {
    const uint64_t u = h_pow(shifts[b], 1ull << lo);  // PIN_FOLDTAB
    uint64_t x = 1;
    for (size_t k = 0; k < ((size_t)1 << lp); k++) { t[(b << lp) + k] = x; x = gl_mul(x, u); }
  }
  return t;
}

// Twiddles of a last pass of lp bits: w_P^j for j < P = 2^lp.
inline std::vector<uint64_t> last_table(int lp) {
  std::vector<uint64_t> t((size_t)1 << lp);
  const uint64_t w = root_of(lp);  // PIN_TWPROOT
  uint64_t x = 1;
  for (auto& y : t) { y = x; x = gl_mul(x, w); }
  return t;
}

// Shifts of the E blocks of a rate-1/E codeword: s_b = sigma_d w_d^bitrev(b).
inline std::vector<uint64_t> coset_shifts(int logn, int loge) {
  const int d = logn + loge;
  std::vector<uint64_t> s(1u << loge);
  for (size_t b = 0; b < s.size(); b++)
    s[b] = gl_mul(sigma_of(d), h_pow(root_of(d), bitrev(b, loge)));
  return s;
}

}  // namespace c2p
#endif
