// GF(p^3) engine for the new arguments; E = 3 canonical u64, coordinate 0 first.
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <vector>

// u192 helpers as PTX carry chains: the header form KAT3 gates on both arches.
#define FASR_E3_PTX 1
#include "fasr_gen/ext3.cuh"

namespace ak3 {

using fasr::ext3;
using fasr::u192;

constexpr uint32_t THREADS = 256;
constexpr uint32_t MAX_BLOCKS = 1024;
constexpr uint32_t PT_MAX = 48;
constexpr uint32_t LC_MAX = 32;
constexpr uint32_t DEG_MAX = 4;
constexpr uint32_t MONO_WORDS = 5;
constexpr uint32_t PLAN_MAX_GRP = 12;
constexpr uint32_t PLAN_MAX_BASES = 32;
constexpr uint32_t PLAN_MAX_LEAVES = 32;

constexpr uint32_t E_NONCANON = 1u;  // a base input >= p
constexpr uint32_t E_INDEX = 2u;     // a pushed index outside its table

struct Pt {
  uint64_t c[3 * PT_MAX];
};

struct Lc {
  const uint64_t* t[LC_MAX];
  uint64_t c[3 * LC_MAX];
};

struct PlanGrp {
  uint8_t base_off;
  uint8_t base_deg;
  uint8_t leaf_off;
  uint8_t n_leaves;
  uint8_t has_const;
  uint8_t const_m;
  uint8_t eff_deg;
  uint8_t pad;
};

struct ScPlan {
  uint32_t ngrp;
  uint32_t ntab;
  uint32_t fold_leaf_mask;
  uint32_t fold_base_mask;
  uint64_t unused_tab_mask;
  uint32_t unit_leaf_mask;
  uint32_t pad;
  PlanGrp grp[PLAN_MAX_GRP];
  uint16_t base_tab[PLAN_MAX_BASES];
  uint16_t leaf_tab[PLAN_MAX_LEAVES];
  uint8_t leaf_m[PLAN_MAX_LEAVES];
};

static_assert(sizeof(ScPlan) == 288 && alignof(ScPlan) == 8, "ScPlan layout");

// Constant-flow PTX Goldilocks and GF(p^3) ops (0 ISETP, 0 SEL, 0 branches).
__device__ __forceinline__ uint64_t gl_add_fast(uint64_t a, uint64_t b) {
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
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_add(a, b);
#endif
}

__device__ __forceinline__ uint64_t gl_sub_fast(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_sub(a, b);
#endif
}

// Canonical reduction of u192 x with x.w2 <= 2^32 - 2 (0 ISETP, 0 SEL).
__device__ __forceinline__ uint64_t u192_reduce_lt32_fast(u192 x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t lo0 = (uint32_t)x.w0, lo1 = (uint32_t)(x.w0 >> 32);
  const uint32_t hi0 = (uint32_t)x.w1, hi1 = (uint32_t)(x.w1 >> 32);
  const uint32_t w2 = (uint32_t)x.w2;
  uint32_t r0, r1;
  asm(
      "{\n\t"
      ".reg .u32 brw, np0, np1;\n\t"
      "sub.cc.u32   %0, %2, %5;\n\t"
      "subc.cc.u32  %1, %3, %6;\n\t"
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
      : "r"(lo0), "r"(lo1), "r"(hi0), "r"(hi1), "r"(w2));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::u192_reduce_lt32(x);
#endif
}

// 7 * x on the IMAD pipe; caller keeps x.w2 < 2^28.
__device__ __forceinline__ u192 u192_mul7_fast(u192 x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t x0 = (uint32_t)x.w0, x1 = (uint32_t)(x.w0 >> 32);
  const uint32_t x2 = (uint32_t)x.w1, x3 = (uint32_t)(x.w1 >> 32);
  const uint32_t x4 = (uint32_t)x.w2;
  uint32_t r0, r1, r2, r3, r4;
  asm(
      "{\n\t"
      ".reg .u32 c0, c1, c2, c3;\n\t"
      "mul.lo.u32     %0, %5, 7;\n\t"
      "mul.hi.u32     c0, %5, 7;\n\t"
      "mad.lo.cc.u32  %1, %6, 7, c0;\n\t"
      "madc.hi.u32    c1, %6, 7, 0;\n\t"
      "mad.lo.cc.u32  %2, %7, 7, c1;\n\t"
      "madc.hi.u32    c2, %7, 7, 0;\n\t"
      "mad.lo.cc.u32  %3, %8, 7, c2;\n\t"
      "madc.hi.u32    c3, %8, 7, 0;\n\t"
      "mad.lo.u32     %4, %9, 7, c3;\n\t"
      "}\n\t"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4)
      : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x4));
  return u192{((uint64_t)r1 << 32) | r0, ((uint64_t)r3 << 32) | r2, (uint64_t)r4};
#else
  return fasr::u192_mul7(x);
#endif
}

__device__ __forceinline__ uint64_t gl_reduce_fast(uint64_t hi, uint64_t lo) {
  return u192_reduce_lt32_fast(u192{lo, hi, 0});
}

__device__ __forceinline__ uint64_t gl_canon_fast(uint64_t v) {
  return u192_reduce_lt32_fast(u192{v, 0, 0});
}

__device__ __forceinline__ ext3 e3_add_fast(ext3 a, ext3 b) {
  return ext3{gl_add_fast(a.c0, b.c0), gl_add_fast(a.c1, b.c1), gl_add_fast(a.c2, b.c2)};
}

__device__ __forceinline__ ext3 e3_sub_fast(ext3 a, ext3 b) {
  return ext3{gl_sub_fast(a.c0, b.c0), gl_sub_fast(a.c1, b.c1), gl_sub_fast(a.c2, b.c2)};
}

__device__ __forceinline__ ext3 e3_scale_fast(ext3 a, uint64_t s) {
  return ext3{
      u192_reduce_lt32_fast(fasr::u192_prod(a.c0, s)),
      u192_reduce_lt32_fast(fasr::u192_prod(a.c1, s)),
      u192_reduce_lt32_fast(fasr::u192_prod(a.c2, s)),
  };
}

__device__ __forceinline__ ext3 e3_mul_fast(ext3 a, ext3 b) {
  u192 b0 = fasr::u192_prod(a.c1, b.c2);
  fasr::u192_add_prod(b0, a.c2, b.c1);
  u192 c0 = u192_mul7_fast(b0);
  fasr::u192_add_prod(c0, a.c0, b.c0);
  u192 c1 = u192_mul7_fast(fasr::u192_prod(a.c2, b.c2));
  fasr::u192_add_prod(c1, a.c0, b.c1);
  fasr::u192_add_prod(c1, a.c1, b.c0);
  u192 c2 = fasr::u192_prod(a.c0, b.c2);
  fasr::u192_add_prod(c2, a.c1, b.c1);
  fasr::u192_add_prod(c2, a.c2, b.c0);
  return ext3{u192_reduce_lt32_fast(c0), u192_reduce_lt32_fast(c1), u192_reduce_lt32_fast(c2)};
}

__device__ __forceinline__ ext3 ld3(const uint64_t* p, uint64_t i) {
  return ext3{p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

__device__ __forceinline__ void st3(uint64_t* p, uint64_t i, ext3 v) {
  p[3 * i] = v.c0;
  p[3 * i + 1] = v.c1;
  p[3 * i + 2] = v.c2;
}

// 48-byte coalesced load of (T[2y], T[2y+1]) as 3x LDG.128; T must be 16B aligned.
__device__ __forceinline__ void ld3_pair(const uint64_t* T, uint64_t y, ext3& lo, ext3& hi) {
  const uint64_t* p = T + 6 * y;
  const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(p);
  const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(p + 2);
  const ulonglong2 c = *reinterpret_cast<const ulonglong2*>(p + 4);
  lo = ext3{a.x, a.y, b.x};
  hi = ext3{b.y, c.x, c.y};
}

// 48-byte coalesced store of (T[2y], T[2y+1]) as 3x STG.128; T must be 16B aligned.
__device__ __forceinline__ void st3_pair(uint64_t* T, uint64_t y, ext3 lo, ext3 hi) {
  uint64_t* p = T + 6 * y;
  *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(lo.c0, lo.c1);
  *reinterpret_cast<ulonglong2*>(p + 2) = make_ulonglong2(lo.c2, hi.c0);
  *reinterpret_cast<ulonglong2*>(p + 4) = make_ulonglong2(hi.c1, hi.c2);
}

__device__ __forceinline__ ext3 fold_one_pair(const uint64_t* in_T, uint64_t pair_idx, ext3 r) {
  ext3 a0, a1;
  ld3_pair(in_T, pair_idx, a0, a1);
  return e3_add_fast(a0, e3_mul_fast(r, e3_sub_fast(a1, a0)));
}

__device__ __forceinline__ void fold_store_pair(const uint64_t* in_T, uint64_t* out_T, uint64_t y, ext3 r, ext3& lo,
                                                ext3& hi) {
  lo = fold_one_pair(in_T, 2 * y, r);
  hi = fold_one_pair(in_T, 2 * y + 1, r);
  st3_pair(out_T, y, lo, hi);
}

__host__ __device__ __forceinline__ ext3 e3_of(const uint64_t* w) { return ext3{w[0], w[1], w[2]}; }

static bool canon3(const uint64_t* w) { return w[0] < fasr::GL_P && w[1] < fasr::GL_P && w[2] < fasr::GL_P; }

static uint32_t grid_for(uint64_t n) {
  uint64_t b = (n + THREADS - 1) / THREADS;
  if (b < 1) b = 1;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

static uint32_t grid_for_blk(uint64_t n, uint32_t blk) {
  uint64_t b = (n + blk - 1) / blk;
  if (b < 1) b = 1;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

// Warp-shuffle + warp-slot SMEM reduction for D + 1 ext3 values (1 barrier).
template <uint32_t D>
__device__ __forceinline__ void reduce_block_e3(ext3 acc[D + 1], uint64_t* wsh, uint64_t* partials) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t nwarps = blockDim.x >> 5;
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) {
    ext3 v = acc[t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, off);
      v = e3_add_fast(v, o);
    }
    if (lane == 0u) st3(wsh, t * 8u + wid, v);
  }
  __syncthreads();
  for (uint32_t t = wid; t <= D; t += nwarps) {
    ext3 v = (lane < nwarps) ? ld3(wsh, t * 8u + lane) : fasr::e3_zero();
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, off);
      v = e3_add_fast(v, o);
    }
    if (lane == 0u) st3(partials, (uint64_t)blockIdx.x * (D + 1u) + t, v);
  }
}

// eq(z, x >> skip) over 2^(n + skip) entries; bit skip + i is variable i.
// Bit b of x has factor 1 (b < skip), z_i or 1 - z_i (i = b - skip).
__device__ __forceinline__ ext3 eq_bits(const Pt& z, uint32_t skip, uint32_t b0, uint32_t nbits, uint64_t v) {
  ext3 acc = fasr::e3_one();
  for (uint32_t k = 0; k < nbits; k++) {
    const uint32_t b = b0 + k;
    if (b < skip) continue;
    ext3 zi = e3_of(&z.c[3 * (b - skip)]);
    acc = fasr::e3_mul(acc, ((v >> k) & 1) ? zi : fasr::e3_sub(fasr::e3_one(), zi));
  }
  return acc;
}

constexpr uint32_t EQ_LO = 8;
constexpr uint32_t EQ_MID = 6;

// Adaptive split: target kh >= 8 (g >= 256 blocks) for nb >= 16 while keeping km <= EQ_MID.
__host__ __device__ __forceinline__ uint32_t eq_split(uint32_t nb, uint32_t* kl, uint32_t* km) {
  const uint32_t l = nb < EQ_LO ? nb : EQ_LO;
  uint32_t m = nb > 16u ? nb - 16u : 0u;
  if (m > EQ_MID) m = EQ_MID;
  if (m > nb - l) m = nb - l;
  *kl = l;
  *km = m;
  return nb - l - m;
}

// x = (hi, mid, lo): eq = (A(lo) H(hi)) M(mid); A in registers, M in shared memory.
__global__ void k_eq(Pt z, uint32_t n, uint32_t skip, uint64_t* out) {
  __shared__ uint64_t sm[3 << EQ_MID];
  const uint32_t nb = n + skip;
  uint32_t kl, km;
  const uint32_t kh = eq_split(nb, &kl, &km);
  if (nb <= EQ_LO) {
    if (threadIdx.x < (1u << kl)) st3(out, threadIdx.x, eq_bits(z, skip, 0, kl, threadIdx.x));
    return;
  }
  const ext3 a_val = eq_bits(z, skip, 0, EQ_LO, threadIdx.x);
  const uint64_t nc = 1ull << kh;
  if (km == 0u) {
    for (uint64_t c = blockIdx.x; c < nc; c += gridDim.x) {
      const ext3 hc = eq_bits(z, skip, EQ_LO, kh, c);
      st3(out, (c << EQ_LO) + threadIdx.x, fasr::e3_mul(hc, a_val));
    }
    return;
  }
  const uint32_t nm = 1u << km;
  if (threadIdx.x < nm) st3(sm, threadIdx.x, eq_bits(z, skip, EQ_LO, km, threadIdx.x));
  __syncthreads();
  for (uint64_t c = blockIdx.x; c < nc; c += gridDim.x) {
    const ext3 ahc = fasr::e3_mul(a_val, eq_bits(z, skip, EQ_LO + km, kh, c));
    const uint64_t base = c << (km + EQ_LO);
    for (uint32_t m = 0; m < nm; m++)
      st3(out, base + ((uint64_t)m << EQ_LO) + threadIdx.x, fasr::e3_mul(ahc, ld3(sm, m)));
  }
}

__global__ void k_lift(const uint64_t* b, uint64_t n, uint64_t* out, uint32_t* err) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t v = b[x];
    bool bad = v >= fasr::GL_P;
    if (bad) atomicOr(err, E_NONCANON);
    st3(out, x, ext3{bad ? 0 : v, 0, 0});
  }
}

// out[x] = a + s1 v1[x] + s2 v2[x]; v1 null means v1[x] = x; v2 null: no term.
__global__ void k_affine(ext3 a, ext3 s1, const uint64_t* v1, ext3 s2, const uint64_t* v2, uint64_t n,
                         uint64_t* out, uint32_t* err) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t u = v1 ? v1[x] : x;
    uint64_t w = v2 ? v2[x] : 0;
    if (u >= fasr::GL_P || w >= fasr::GL_P) {
      atomicOr(err, E_NONCANON);
      u = 0;
      w = 0;
    }
    ext3 r = e3_add_fast(a, e3_scale_fast(s1, u));
    if (v2) r = e3_add_fast(r, e3_scale_fast(s2, w));
    st3(out, x, r);
  }
}

__global__ void k_lincomb2(Lc lc, uint32_t k, uint64_t n, int accumulate, uint64_t* out) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    ext3 r = accumulate ? ld3(out, x) : fasr::e3_zero();
    for (uint32_t j = 0; j < k; j++) r = e3_add_fast(r, e3_mul_fast(e3_of(&lc.c[3 * j]), ld3(lc.t[j], x)));
    st3(out, x, r);
  }
}

// k > 2: lazy sum of k products (Karatsuba, coefficients pre-added in shared
// memory): w2 of each u192 stays below k <= LC_MAX, 1 reduce per output.
__global__ void k_lincomb(Lc lc, uint32_t k, uint64_t n, int accumulate, uint64_t* out) {
  __shared__ fasr::e3pre pc[LC_MAX];
  for (uint32_t j = threadIdx.x; j < k; j += blockDim.x) pc[j] = fasr::e3_pre(e3_of(&lc.c[3 * j]));
  __syncthreads();
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    fasr::e3acc s = fasr::e3acc_zero();
    for (uint32_t j = 0; j < k; j++) fasr::e3acc_add_pre(s, pc[j], fasr::e3_pre(ld3(lc.t[j], x)));
    ext3 r = fasr::e3acc_reduce_lt32(s);
    if (accumulate) r = e3_add_fast(ld3(out, x), r);
    st3(out, x, r);
  }
}

// out[x] = t[x] (+ out[x]): a lincomb whose 1 coefficient is 1.
__global__ void k_copy(const uint64_t* t, uint64_t n, int accumulate, uint64_t* out) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    ext3 r = ld3(t, x);
    if (accumulate) r = e3_add_fast(ld3(out, x), r);
    st3(out, x, r);
  }
}

// s(t) = sum_y f(T(2y) + t (T(2y+1) - T(2y))); monomials: c, degree, 4 u16.
// Fallback path (nmono > 32 or ntab > 64); launch_bounds(THREADS, 1) eliminates
// all local-memory spills (0 B stack / 0 LDL / 0 STL) with 960 B SMEM.
template <uint32_t D>
__global__ void __launch_bounds__(THREADS, 1) k_sc_round(const uint64_t* tabs, uint64_t L, const uint64_t* prog,
                                                          uint32_t nmono, uint32_t lty, uint64_t* partials) {
  __shared__ uint64_t wsh[3 * (DEG_MAX + 1) * 8];
  const uint64_t h = L / 2;
  const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const uint64_t ny = 1ull << lty, ty = tid & (ny - 1);
  const uint64_t nrow = ((uint64_t)gridDim.x * blockDim.x) >> lty;
  ext3 acc[D + 1];
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_zero();

  for (uint64_t m = tid >> lty; m < nmono; m += nrow) {
    const uint64_t* mo = prog + MONO_WORDS * m;
    const uint32_t deg = (uint32_t)(mo[3] & 0xFF);
    const uint64_t ids = mo[4];
    ext3 sub[D + 1];
#pragma unroll
    for (uint32_t t = 0; t <= D; t++) sub[t] = fasr::e3_zero();
    for (uint64_t y = ty; y < h; y += ny) {
      ext3 pr[D + 1];
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) pr[t] = fasr::e3_one();
      for (uint32_t j = 0; j < deg; j++) {
        const uint64_t* T = tabs + 3 * L * ((ids >> (16 * j)) & 0xFFFF);
        const ext3 lo = ld3(T, 2 * y), hi = ld3(T, 2 * y + 1);
        const ext3 df = e3_sub_fast(hi, lo);
        if (j == 0) {
          pr[0] = lo;
          if (D >= 1) pr[1] = hi;
          ext3 v = hi;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = e3_add_fast(v, df);
            pr[t] = v;
          }
        } else {
          pr[0] = e3_mul_fast(pr[0], lo);
          if (D >= 1) pr[1] = e3_mul_fast(pr[1], hi);
          ext3 v = hi;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = e3_add_fast(v, df);
            pr[t] = e3_mul_fast(pr[t], v);
          }
        }
      }
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) sub[t] = e3_add_fast(sub[t], pr[t]);
    }
    const ext3 c = e3_of(mo);
#pragma unroll
    for (uint32_t t = 0; t <= D; t++) acc[t] = e3_add_fast(acc[t], e3_mul_fast(c, sub[t]));
  }
  reduce_block_e3<D>(acc, wsh, partials);
}

// Grouped round for few monomials (nmono <= GRP_MAX), same sums as k_sc_round.
// Per-thread accumulator in shared memory for D >= 3 + leaves-first evaluation
// keeps register pressure well below 128 (0 spills for all D <= 4).
constexpr uint32_t GRP_MAX = 32;

struct Mono {
  uint32_t deg;
  uint64_t ids;
};

__device__ __forceinline__ Mono mono_at(const uint64_t* prog, uint32_t m) {
  const uint64_t* mo = prog + MONO_WORDS * m;
  return Mono{(uint32_t)(mo[3] & 0xFF), mo[4]};
}

__device__ __forceinline__ uint32_t grp_scan(const uint64_t* prog, uint32_t nmono, uint32_t target, uint32_t* s,
                                             uint32_t* e) {
  uint32_t g = 0;
  Mono b = mono_at(prog, 0);
  if (target == 0) *s = 0;
  for (uint32_t m = 1; m < nmono; m++) {
    const Mono c = mono_at(prog, m);
    const uint64_t mask = b.deg >= 4 ? ~0ull : ((1ull << (16 * b.deg)) - 1);
    const bool leaf = b.deg >= 1 && c.deg == b.deg + 1 && ((c.ids ^ b.ids) & mask) == 0;
    if (!leaf) {
      if (g == target) *e = m;
      g++;
      if (g == target) *s = m;
      b = c;
    }
  }
  if (g == target) *e = nmono;
  return g + 1;
}

template <uint32_t D>
__global__ void __launch_bounds__(THREADS, 1) k_sc_round_g(const uint64_t* tabs, uint64_t L, const uint64_t* prog,
                                                            uint32_t nmono, uint64_t* partials) {
  __shared__ uint64_t wsh[3 * (DEG_MAX + 1) * 8];
  uint32_t dummy_s = 0, dummy_e = 0;
  const uint32_t ngrp = grp_scan(prog, nmono, ~0u, &dummy_s, &dummy_e);
  const uint64_t h = L / 2;
  const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const uint64_t ncols = ((uint64_t)gridDim.x * blockDim.x) / ngrp;
  const uint64_t gi = tid / ncols, col = tid % ncols;
  ext3 acc[D + 1];
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_zero();
  if (gi < ngrp) {
    uint32_t s = 0, e = nmono;
    grp_scan(prog, nmono, (uint32_t)gi, &s, &e);
    const Mono base = mono_at(prog, s);
    const uint32_t deg = base.deg;
    const uint64_t ids = base.ids;
    const ext3 c0 = e3_of(prog + MONO_WORDS * s);
    if (e - s == 1) {
      for (uint64_t y = col; y < h; y += ncols) {
        ext3 pr[D + 1];
#pragma unroll
        for (uint32_t t = 0; t <= D; t++) pr[t] = fasr::e3_one();
        for (uint32_t j = 0; j < deg; j++) {
          const uint64_t* T = tabs + 3 * L * ((ids >> (16 * j)) & 0xFFFF);
          const ext3 lo = ld3(T, 2 * y), hi = ld3(T, 2 * y + 1);
          const ext3 df = e3_sub_fast(hi, lo);
          if (j == 0) {
            pr[0] = lo;
            if (D >= 1) pr[1] = hi;
            ext3 v = hi;
#pragma unroll
            for (uint32_t t = 2; t <= D; t++) {
              v = e3_add_fast(v, df);
              pr[t] = v;
            }
          } else {
            pr[0] = e3_mul_fast(pr[0], lo);
            if (D >= 1) pr[1] = e3_mul_fast(pr[1], hi);
            ext3 v = hi;
#pragma unroll
            for (uint32_t t = 2; t <= D; t++) {
              v = e3_add_fast(v, df);
              pr[t] = e3_mul_fast(pr[t], v);
            }
          }
        }
#pragma unroll
        for (uint32_t t = 0; t <= D; t++) acc[t] = e3_add_fast(acc[t], pr[t]);
      }
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) acc[t] = e3_mul_fast(c0, acc[t]);
    } else {
      for (uint64_t y = col; y < h; y += ncols) {
        ext3 z0 = c0, z1 = c0;
        for (uint32_t m = s + 1; m < e; m++) {
          const uint64_t* T = tabs + 3 * L * ((mono_at(prog, m).ids >> (16 * deg)) & 0xFFFF);
          const ext3 cm = e3_of(prog + MONO_WORDS * m);
          z0 = e3_add_fast(z0, e3_mul_fast(cm, ld3(T, 2 * y)));
          z1 = e3_add_fast(z1, e3_mul_fast(cm, ld3(T, 2 * y + 1)));
        }
        ext3 pr[D + 1];
        pr[0] = z0;
        if (D >= 1) pr[1] = z1;
        if (D >= 2) {
          const ext3 dz = e3_sub_fast(z1, z0);
          ext3 zv = z1;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            zv = e3_add_fast(zv, dz);
            pr[t] = zv;
          }
        }
        for (uint32_t j = 0; j < deg; j++) {
          const uint64_t* T = tabs + 3 * L * ((ids >> (16 * j)) & 0xFFFF);
          const ext3 lo = ld3(T, 2 * y), hi = ld3(T, 2 * y + 1);
          const ext3 df = e3_sub_fast(hi, lo);
          pr[0] = e3_mul_fast(pr[0], lo);
          if (D >= 1) pr[1] = e3_mul_fast(pr[1], hi);
          ext3 v = hi;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = e3_add_fast(v, df);
            pr[t] = e3_mul_fast(pr[t], v);
          }
        }
#pragma unroll
        for (uint32_t t = 0; t <= D; t++) acc[t] = e3_add_fast(acc[t], pr[t]);
      }
    }
  }
  reduce_block_e3<D>(acc, wsh, partials);
}

// Factored sum-check evaluator (FUSED=false) and fused fold + next-round evaluator
// (FUSED=true, C-2026-1698-1). Plan lives in constant memory (public); 0 spills.
template <uint32_t D, bool FUSED>
__global__ void __launch_bounds__(THREADS, 2) k_sc_plan(
    const uint64_t* __restrict__ in_tabs,
    uint64_t* __restrict__ out_tabs,
    uint64_t L_in,
    ext3 r,
    const uint64_t* __restrict__ prog,
    ScPlan plan,
    uint64_t* __restrict__ partials) {
  __shared__ uint64_t wsh[3 * (DEG_MAX + 1) * 8];
  const uint64_t L_eval = FUSED ? (L_in >> 1) : L_in;
  const uint64_t h = L_eval >> 1;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t step = gridDim.x * blockDim.x;
  const uint64_t* eval_tabs = FUSED ? out_tabs : in_tabs;

  // Fold unused tables before declaring acc[] so they never raise live register
  // pressure in the hot sum-check loop (and stream sequentially per table).
  if (FUSED && plan.unused_tab_mask) {
    uint64_t um = plan.unused_tab_mask;
    while (um) {
      const uint32_t tk = __ffsll((long long)um) - 1;
      um &= um - 1;
      const uint64_t* src = in_tabs + 3 * L_in * tk;
      uint64_t* dst = out_tabs + 3 * L_eval * tk;
      for (uint64_t y = tid; y < h; y += step) {
        ext3 lo, hi;
        fold_store_pair(src, dst, y, r, lo, hi);
      }
    }
  }

  ext3 acc[D + 1];
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_zero();

  for (uint64_t y = tid; y < h; y += step) {
    for (uint32_t gi = 0; gi < plan.ngrp; gi++) {
      const PlanGrp& g = plan.grp[gi];
      const uint32_t eff = g.eff_deg;

      ext3 z0 = fasr::e3_zero(), z1 = fasr::e3_zero();
      if (g.has_const) {
        const uint64_t* mo = prog + MONO_WORDS * (uint32_t)g.const_m;
        z0 = ext3{mo[0], mo[1], mo[2]};
        z1 = z0;
      }
      for (uint32_t li = 0; li < g.n_leaves; li++) {
        const uint32_t idx = (uint32_t)g.leaf_off + li;
        const uint32_t tk = plan.leaf_tab[idx];
        ext3 lo, hi;
        if (FUSED && ((plan.fold_leaf_mask >> idx) & 1u)) {
          fold_store_pair(in_tabs + 3 * L_in * tk, out_tabs + 3 * L_eval * tk, y, r, lo, hi);
        } else {
          ld3_pair(eval_tabs + 3 * L_eval * tk, y, lo, hi);
        }
        if ((plan.unit_leaf_mask >> idx) & 1u) {
          z0 = e3_add_fast(z0, lo);
          z1 = e3_add_fast(z1, hi);
        } else {
          const uint64_t* mo = prog + MONO_WORDS * (uint32_t)plan.leaf_m[idx];
          const ext3 cm{mo[0], mo[1], mo[2]};
          z0 = e3_add_fast(z0, e3_mul_fast(cm, lo));
          z1 = e3_add_fast(z1, e3_mul_fast(cm, hi));
        }
      }

      ext3 pr[D + 1];
      pr[0] = z0;
      if (D >= 1 && eff >= 1) pr[1] = z1;
      if (D >= 2 && eff >= 2) {
        const ext3 dz = e3_sub_fast(z1, z0);
        ext3 v = e3_add_fast(z1, dz);
        pr[2] = v;
        if (D >= 3 && eff >= 3) {
          v = e3_add_fast(v, dz);
          pr[3] = v;
        }
        if (D >= 4 && eff >= 4) {
          v = e3_add_fast(v, dz);
          pr[4] = v;
        }
      }

      for (uint32_t j = 0; j < g.base_deg; j++) {
        const uint32_t bidx = (uint32_t)g.base_off + j;
        const uint32_t tk = plan.base_tab[bidx];
        ext3 lo, hi;
        if (FUSED && ((plan.fold_base_mask >> bidx) & 1u)) {
          fold_store_pair(in_tabs + 3 * L_in * tk, out_tabs + 3 * L_eval * tk, y, r, lo, hi);
        } else {
          ld3_pair(eval_tabs + 3 * L_eval * tk, y, lo, hi);
        }
        const ext3 df = e3_sub_fast(hi, lo);
        pr[0] = e3_mul_fast(pr[0], lo);
        if (D >= 1 && eff >= 1) pr[1] = e3_mul_fast(pr[1], hi);
        if (D >= 2 && eff >= 2) {
          ext3 v = e3_add_fast(hi, df);
          pr[2] = e3_mul_fast(pr[2], v);
          if (D >= 3 && eff >= 3) {
            v = e3_add_fast(v, df);
            pr[3] = e3_mul_fast(pr[3], v);
          }
          if (D >= 4 && eff >= 4) {
            v = e3_add_fast(v, df);
            pr[4] = e3_mul_fast(pr[4], v);
          }
        }
      }

      // Exact finite-difference extrapolation when eff < D (0 e3_mul).
      if (eff == 0) {
        if (D >= 1) pr[1] = pr[0];
        if (D >= 2) pr[2] = pr[0];
        if (D >= 3) pr[3] = pr[0];
        if (D >= 4) pr[4] = pr[0];
      } else if (eff == 1) {
        const ext3 d1 = e3_sub_fast(pr[1], pr[0]);
        if (D >= 2) pr[2] = e3_add_fast(pr[1], d1);
        if (D >= 3) pr[3] = e3_add_fast(pr[2], d1);
        if (D >= 4) pr[4] = e3_add_fast(pr[3], d1);
      } else if (eff == 2) {
        if (D >= 3) {
          const ext3 d10 = e3_sub_fast(pr[1], pr[0]);
          ext3 d1 = e3_sub_fast(pr[2], pr[1]);
          const ext3 d2 = e3_sub_fast(d1, d10);
          d1 = e3_add_fast(d1, d2);
          pr[3] = e3_add_fast(pr[2], d1);
          if (D >= 4) {
            d1 = e3_add_fast(d1, d2);
            pr[4] = e3_add_fast(pr[3], d1);
          }
        }
      } else if (eff == 3) {
        if (D >= 4) {
          const ext3 t1 = e3_add_fast(pr[3], pr[1]);
          ext3 t2 = e3_sub_fast(t1, pr[2]);
          t2 = e3_add_fast(t2, t2);
          ext3 t3 = e3_sub_fast(t2, pr[2]);
          t3 = e3_add_fast(t3, t3);
          pr[4] = e3_sub_fast(t3, pr[0]);
        }
      }

#pragma unroll
      for (uint32_t t = 0; t <= D; t++) acc[t] = e3_add_fast(acc[t], pr[t]);
    }
  }

  reduce_block_e3<D>(acc, wsh, partials);
}

// Host greedy common-factor plan builder from encoded prog_host (5 words/mono).
static bool build_plan_from_host(const uint64_t* prog_host, uint32_t nmono, uint32_t ntab, uint32_t d, ScPlan& plan) {
  memset(&plan, 0, sizeof(plan));
  if (ntab == 0 || ntab > 64 || nmono > PLAN_MAX_LEAVES || d > DEG_MAX) return false;
  if (nmono && !prog_host) return false;
  plan.ntab = ntab;
  struct M {
    uint32_t idx;
    uint32_t deg;
    uint16_t ids[4];
    bool is_one;
  };
  M rem[PLAN_MAX_LEAVES];
  bool used[PLAN_MAX_LEAVES] = {};
  for (uint32_t i = 0; i < nmono; i++) {
    const uint64_t* mo = prog_host + MONO_WORDS * i;
    const uint32_t deg = (uint32_t)(mo[3] & 0xFF);
    if (deg > d || deg > DEG_MAX) return false;
    M m{i, deg, {0, 0, 0, 0}, (mo[0] == 1 && mo[1] == 0 && mo[2] == 0)};
    const uint64_t pack = mo[4];
    for (uint32_t j = 0; j < deg; j++) {
      const uint16_t tk = (uint16_t)((pack >> (16 * j)) & 0xFFFF);
      if (tk >= ntab) return false;
      m.ids[j] = tk;
    }
    for (uint32_t j = 1; j < deg; j++) {
      const uint16_t key = m.ids[j];
      uint32_t k = j;
      while (k > 0 && m.ids[k - 1] > key) {
        m.ids[k] = m.ids[k - 1];
        k--;
      }
      m.ids[k] = key;
    }
    rem[i] = m;
  }

  auto contains_base = [](const M& m, const uint16_t* b, uint32_t bd, uint16_t& extra) -> bool {
    if (m.deg != bd + 1) return false;
    uint32_t bi = 0;
    int ex = -1;
    for (uint32_t i = 0; i < m.deg; i++) {
      if (bi < bd && m.ids[i] == b[bi]) {
        bi++;
      } else if (ex < 0) {
        ex = m.ids[i];
      } else {
        return false;
      }
    }
    if (bi != bd || ex < 0) return false;
    extra = (uint16_t)ex;
    return true;
  };
  auto eq_base = [](const M& m, const uint16_t* b, uint32_t bd) -> bool {
    if (m.deg != bd) return false;
    for (uint32_t i = 0; i < bd; i++)
      if (m.ids[i] != b[i]) return false;
    return true;
  };

  uint32_t lcur = 0, bcur = 0;
  for (int bd = 3; bd >= 1; bd--) {
    while (true) {
      int best_cnt = 1;
      uint16_t best_b[4] = {};
      for (uint32_t i = 0; i < nmono; i++) {
        if (used[i] || (int)rem[i].deg != bd + 1) continue;
        for (int p = 0; p < bd + 1; p++) {
          uint16_t cand[4] = {};
          int ci = 0;
          for (int q = 0; q < bd + 1; q++)
            if (q != p) cand[ci++] = rem[i].ids[q];
          int cnt = 0;
          for (uint32_t j = 0; j < nmono; j++) {
            if (used[j]) continue;
            uint16_t ex = 0;
            if (contains_base(rem[j], cand, (uint32_t)bd, ex) || eq_base(rem[j], cand, (uint32_t)bd)) cnt++;
          }
          if (cnt > best_cnt) {
            best_cnt = cnt;
            memcpy(best_b, cand, sizeof(cand));
          }
        }
      }
      if (best_cnt < 2) break;
      if (plan.ngrp >= PLAN_MAX_GRP || bcur + (uint32_t)bd > PLAN_MAX_BASES) return false;
      PlanGrp& g = plan.grp[plan.ngrp++];
      g.base_off = (uint8_t)bcur;
      g.base_deg = (uint8_t)bd;
      g.leaf_off = (uint8_t)lcur;
      g.eff_deg = (uint8_t)(bd + 1);
      for (int k = 0; k < bd; k++) plan.base_tab[bcur++] = best_b[k];
      for (uint32_t j = 0; j < nmono; j++) {
        if (used[j]) continue;
        uint16_t ex = 0;
        if (!g.has_const && eq_base(rem[j], best_b, (uint32_t)bd)) {
          g.has_const = 1;
          g.const_m = (uint8_t)rem[j].idx;
          used[j] = true;
        } else if (contains_base(rem[j], best_b, (uint32_t)bd, ex)) {
          if (lcur >= PLAN_MAX_LEAVES) return false;
          plan.leaf_tab[lcur] = ex;
          plan.leaf_m[lcur] = (uint8_t)rem[j].idx;
          if (rem[j].is_one) plan.unit_leaf_mask |= (1u << lcur);
          lcur++;
          g.n_leaves++;
          used[j] = true;
        }
      }
    }
  }
  for (uint32_t j = 0; j < nmono; j++) {
    if (used[j]) continue;
    if (plan.ngrp >= PLAN_MAX_GRP) return false;
    PlanGrp& g = plan.grp[plan.ngrp++];
    g.eff_deg = (uint8_t)rem[j].deg;
    g.leaf_off = (uint8_t)lcur;
    if (rem[j].deg == 0) {
      g.base_deg = 0;
      g.has_const = 1;
      g.const_m = (uint8_t)rem[j].idx;
    } else {
      g.base_deg = (uint8_t)(rem[j].deg - 1);
      if (bcur + g.base_deg > PLAN_MAX_BASES || lcur >= PLAN_MAX_LEAVES) return false;
      g.base_off = (uint8_t)bcur;
      for (uint32_t k = 0; k < g.base_deg; k++) plan.base_tab[bcur++] = rem[j].ids[k];
      plan.leaf_tab[lcur] = rem[j].ids[rem[j].deg - 1];
      plan.leaf_m[lcur] = (uint8_t)rem[j].idx;
      if (rem[j].is_one) plan.unit_leaf_mask |= (1u << lcur);
      lcur++;
      g.n_leaves = 1;
    }
    used[j] = true;
  }

  uint64_t seen = 0;
  for (uint32_t gi = 0; gi < plan.ngrp; gi++) {
    const PlanGrp& g = plan.grp[gi];
    for (uint32_t li = 0; li < g.n_leaves; li++) {
      const uint32_t idx = g.leaf_off + li;
      const uint32_t tk = plan.leaf_tab[idx];
      if (!((seen >> tk) & 1ull)) {
        seen |= (1ull << tk);
        plan.fold_leaf_mask |= (1u << idx);
      }
    }
    for (uint32_t k = 0; k < g.base_deg; k++) {
      const uint32_t bidx = g.base_off + k;
      const uint32_t tk = plan.base_tab[bidx];
      if (!((seen >> tk) & 1ull)) {
        seen |= (1ull << tk);
        plan.fold_base_mask |= (1u << bidx);
      }
    }
  }
  const uint64_t all = (ntab == 64) ? ~0ull : ((1ull << ntab) - 1ull);
  plan.unused_tab_mask = all & ~seen;
  return true;
}

constexpr uint64_t GRP_MIN_H = 32768;
// Test hook for the old body (A/B in the harness): env KOPTR_NO_GROUP=1.
static bool grp_off() {
  static const bool off = getenv("KOPTR_NO_GROUP") != nullptr;
  return off;
}

static uint32_t lg2(uint64_t v) {
  uint32_t r = 0;
  while ((1ull << r) < v) r++;
  return r;
}

// Grid and y columns of a round from the public shape (h, nmono) only: the
// fewest items per thread, with ties going to fewer columns (fewer c x sub).
static void sc_shape(uint64_t h, uint32_t nmono, uint32_t* grid, uint32_t* lty) {
  const uint64_t work = (uint64_t)(nmono ? nmono : 1) * h;
  uint64_t g = 1;
  while (g < MAX_BLOCKS && g * THREADS < work) g <<= 1;
  const uint32_t lt = lg2(g * THREADS), lh = lg2(h);
  const uint32_t hi = lh < lt ? lh : lt, lo = hi < 5 ? hi : 5;
  uint32_t best = hi;
  uint64_t bcost = ~0ull;
  for (uint32_t c = lo; c <= hi; c++) {
    const uint64_t rows = (g * THREADS) >> c;
    const uint64_t per_row = (nmono + rows - 1) / rows;
    const uint64_t ys = h >> c;
    const uint64_t cost = per_row * (2 * ys + 1);
    if (cost < bcost) {
      bcost = cost;
      best = c;
    }
  }
  *grid = (uint32_t)g;
  *lty = best;
}

// Sum of e[x] * b[stride x] over x (an MLE of a base column at the point of e).
__global__ void k_dot(const uint64_t* e, const uint64_t* b, uint32_t stride, uint64_t n, uint64_t* partials) {
  __shared__ uint64_t wsh[3 * 8];
  ext3 acc = fasr::e3_zero();
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x)
    acc = e3_add_fast(acc, e3_scale_fast(ld3(e, x), gl_canon_fast(b[stride * x])));
  ext3 a1[1] = {acc};
  reduce_block_e3<0>(a1, wsh, partials);
}

// One block: out[t] = sum over blocks of partials[b (d + 1) + t].
// Warp-shuffle + 8-warp shared-memory reduction (1 barrier, exact GF(p^3) add).
__global__ void k_final(const uint64_t* partials, uint32_t nblocks, uint32_t d, uint64_t* out) {
  __shared__ uint64_t wsh[3 * (DEG_MAX + 1) * 8];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  for (uint32_t t = 0; t <= d; t++) {
    ext3 acc = fasr::e3_zero();
    for (uint32_t b = tid; b < nblocks; b += THREADS)
      acc = e3_add_fast(acc, ld3(partials, (uint64_t)b * (d + 1u) + t));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, acc.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, acc.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, acc.c2, off);
      acc = e3_add_fast(acc, o);
    }
    if (lane == 0u) st3(wsh, t * 8u + wid, acc);
  }
  __syncthreads();
  if (wid <= d) {
    ext3 v = (lane < 8u) ? ld3(wsh, wid * 8u + lane) : fasr::e3_zero();
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, off);
      v = e3_add_fast(v, o);
    }
    if (lane == 0u) st3(out, wid, v);
  }
}

// Bind variable 0 of every table: out_k[y] = T_k[2y] + r (T_k[2y+1] - T_k[2y]).
__global__ void k_fold(const uint64_t* in, uint64_t L, uint32_t ntab, ext3 r, uint64_t* out) {
  const uint64_t h = L / 2, n = h * ntab;
  const uint32_t lh = __ffsll((long long)h) - 1;
  const bool al = (((uintptr_t)in) & 15u) == 0u;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t k = i >> lh, y = i & (h - 1);
    ext3 lo, hi;
    if (al) {
      ld3_pair(in + 3 * L * k, y, lo, hi);
    } else {
      lo = ld3(in, k * L + 2 * y);
      hi = ld3(in, k * L + 2 * y + 1);
    }
    st3(out, k * h + y, e3_add_fast(lo, e3_mul_fast(r, e3_sub_fast(hi, lo))));
  }
}

// Fraction-tree level up. Level buffers are [tree][p | q][2^j] E values.
__global__ void k_ft_up(const uint64_t* lv, uint32_t nt, uint64_t hj, uint64_t* out) {
  const bool p2 = (hj & (hj - 1)) == 0;
  const uint32_t lh = __ffsll((long long)hj) - 1;
  const uint64_t n = hj * nt;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t t = p2 ? i >> lh : i / hj, y = p2 ? i & (hj - 1) : i % hj;
    const uint64_t* p = lv + 3 * (t * 4 * hj);
    const uint64_t* q = p + 3 * 2 * hj;
    ext3 p0 = ld3(p, 2 * y), p1 = ld3(p, 2 * y + 1), q0 = ld3(q, 2 * y), q1 = ld3(q, 2 * y + 1);
    uint64_t* np = out + 3 * (t * 2 * hj);
    st3(np, y, e3_add_fast(e3_mul_fast(p0, q1), e3_mul_fast(p1, q0)));
    st3(np + 3 * hj, y, e3_mul_fast(q0, q1));
  }
}

// Slots 1 + 4 t + (0..3) = p(0, y), q(0, y), p(1, y), q(1, y); slot 0 kept.
__global__ void k_ft_split(const uint64_t* lv, uint32_t nt, uint64_t hj, uint64_t* tabs) {
  const bool p2 = (hj & (hj - 1)) == 0;
  const uint32_t lh = __ffsll((long long)hj) - 1;
  const uint64_t n = hj * nt;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t t = p2 ? i >> lh : i / hj, y = p2 ? i & (hj - 1) : i % hj;
    const uint64_t* p = lv + 3 * (t * 4 * hj);
    const uint64_t* q = p + 3 * 2 * hj;
    uint64_t* s = tabs + 3 * hj * (1 + 4 * t);
    st3(s, y, ld3(p, 2 * y));
    st3(s + 3 * hj, y, ld3(q, 2 * y));
    st3(s + 6 * hj, y, ld3(p, 2 * y + 1));
    st3(s + 9 * hj, y, ld3(q, 2 * y + 1));
  }
}

// 128-bit integer sums per (entry, coordinate): exact in any order. Lanes of
// a warp with equal indices add their values first; their lowest lane adds.
__global__ void k_push(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m, unsigned long long* acc,
                       uint32_t* err) {
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t x0 = blockIdx.x * (uint64_t)blockDim.x + (threadIdx.x & ~31u); x0 < n; x0 += step) {
    const uint64_t x = x0 + lane;
    const uint64_t c = x < n ? idx[x] : 0;
    const bool ok = x < n && c < m;
    if (x < n && !ok) atomicOr(err, E_INDEX);
    const unsigned peers = __match_any_sync(0xFFFFFFFFu, ok ? c : ~0ull);
    const bool lead = ok && (uint32_t)(__ffs(peers) - 1) == lane;
    for (uint32_t k = 0; k < 3; k++) {
      const unsigned long long v = ok ? e[3 * x + k] : 0ull;
      unsigned long long lo = 0, hi = 0;
      for (uint32_t j = 0; j < 32; j++) {
        const unsigned long long w = __shfl_sync(0xFFFFFFFFu, v, j);
        if ((peers >> j) & 1) {
          lo += w;
          hi += lo < w;
        }
      }
      if (lead) {
        unsigned long long* a = acc + 2 * (3 * c + k);
        unsigned long long old = atomicAdd(a, lo);
        hi += old + lo < old;
        if (hi) atomicAdd(a + 1, hi);
      }
    }
  }
}

// k_push with the weight scaled in: acc += beta * e[x] at idx[x]. Each addend
// is canonical (< p), so the 128-bit sums hold up to 2^64 addends exactly;
// Y = reduce(acc) is the beta-combined pushforward of every call that shared acc.
__global__ void k_push_b(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m, ext3 beta,
                         unsigned long long* acc, uint32_t* err) {
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t x0 = blockIdx.x * (uint64_t)blockDim.x + (threadIdx.x & ~31u); x0 < n; x0 += step) {
    const uint64_t x = x0 + lane;
    const uint64_t c = x < n ? idx[x] : 0;
    const bool ok = x < n && c < m;
    if (x < n && !ok) atomicOr(err, E_INDEX);
    const unsigned peers = __match_any_sync(0xFFFFFFFFu, ok ? c : ~0ull);
    const bool lead = ok && (uint32_t)(__ffs(peers) - 1) == lane;
    const ext3 pv = ok ? e3_mul_fast(beta, ld3(e, x)) : ext3{0, 0, 0};
    for (uint32_t k = 0; k < 3; k++) {
      const unsigned long long v = k == 0 ? pv.c0 : (k == 1 ? pv.c1 : pv.c2);
      unsigned long long lo = 0, hi = 0;
      for (uint32_t j = 0; j < 32; j++) {
        const unsigned long long w = __shfl_sync(0xFFFFFFFFu, v, j);
        if ((peers >> j) & 1) {
          lo += w;
          hi += lo < w;
        }
      }
      if (lead) {
        unsigned long long* a = acc + 2 * (3 * c + k);
        unsigned long long old = atomicAdd(a, lo);
        hi += old + lo < old;
        if (hi) atomicAdd(a + 1, hi);
      }
    }
  }
}

// k_push with 1 block-private copy of acc in shared memory (m <= PUSH_SM_MAX):
// the global adds are 2 per (entry, coordinate) per block, from the shape only.
constexpr uint64_t PUSH_SM_MAX = 512;

__global__ void k_push_sm(const uint64_t* e, const uint64_t* idx, uint64_t n, uint32_t m, unsigned long long* acc,
                          uint32_t* err) {
  extern __shared__ unsigned long long sa[];
  for (uint32_t i = threadIdx.x; i < 6 * m; i += blockDim.x) sa[i] = 0;
  __syncthreads();
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t c = idx[x];
    if (c >= m) {
      atomicOr(err, E_INDEX);
      continue;
    }
    for (uint32_t k = 0; k < 3; k++) {
      unsigned long long v = e[3 * x + k];
      unsigned long long* a = sa + 2 * (3 * c + k);
      unsigned long long old = atomicAdd(a, v);
      if (old + v < old) atomicAdd(a + 1, 1ull);
    }
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 3 * m; i += blockDim.x) {
    const unsigned long long lo = sa[2 * i];
    const unsigned long long old = atomicAdd(acc + 2 * i, lo);
    atomicAdd(acc + 2 * i + 1, sa[2 * i + 1] + (old + lo < old ? 1ull : 0ull));
  }
}

__global__ void k_push_fin(const unsigned long long* acc, uint64_t m, uint64_t* out) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < 3 * m; i += (uint64_t)gridDim.x * blockDim.x)
    out[i] = gl_reduce_fast(acc[2 * i + 1], acc[2 * i]);
}

// out[x] += beta * (reduced acc[x]): Y_k folded into the running Y in 1 pass.
__global__ void k_push_fold(const unsigned long long* acc, uint64_t m, ext3 beta, uint64_t* out) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < m; x += (uint64_t)gridDim.x * blockDim.x) {
    const ext3 t{gl_reduce_fast(acc[6 * x + 1], acc[6 * x]), gl_reduce_fast(acc[6 * x + 3], acc[6 * x + 2]),
                 gl_reduce_fast(acc[6 * x + 5], acc[6 * x + 4])};
    st3(out, x, e3_add_fast(ld3(out, x), e3_mul_fast(beta, t)));
  }
}

static int launch_rc() { return (int)cudaGetLastError(); }

// Launch log for T-SC1: 4 words per launch (id, grid, block, dynamic smem);
// a memset logs (id, bytes low, bytes high, 0). Host side, off by default.
enum : uint32_t {
  K_EQ = 1, K_LIFT, K_AFFINE, K_LINCOMB, K_SC_ROUND, K_FINAL, K_DOT, K_FOLD, K_FT_UP, K_FT_SPLIT, K_PUSH,
  K_PUSH_FIN, K_PUSH_FOLD, K_PUSH_B, K_FOLD_SC_ROUND = 17, M_PUSH_ACC = 100, M_SCRUB = 101, S_SCRUB_SYNC = 102
};
static std::atomic<bool> g_log_on{false};
static std::mutex g_log_mu;
static std::vector<uint32_t> g_log;

static void log4(uint32_t id, uint64_t a, uint32_t b, uint32_t c) {
  if (!g_log_on.load(std::memory_order_relaxed)) return;
  std::lock_guard<std::mutex> l(g_log_mu);
  if (id >= M_PUSH_ACC) b = (uint32_t)(a >> 32);  // a memset: a = bytes
  g_log.insert(g_log.end(), {id, (uint32_t)a, b, c});
}

template <bool FUSED>
static void dispatch_sc_plan(uint32_t d, uint32_t g, uint32_t blk, const uint64_t* in_tabs, uint64_t* out_tabs,
                             uint64_t L_in, ext3 r, const uint64_t* prog, const ScPlan& plan, uint64_t* dst,
                             cudaStream_t s) {
  switch (d) {
    case 0: k_sc_plan<0, FUSED><<<g, blk, 0, s>>>(in_tabs, out_tabs, L_in, r, prog, plan, dst); break;
    case 1: k_sc_plan<1, FUSED><<<g, blk, 0, s>>>(in_tabs, out_tabs, L_in, r, prog, plan, dst); break;
    case 2: k_sc_plan<2, FUSED><<<g, blk, 0, s>>>(in_tabs, out_tabs, L_in, r, prog, plan, dst); break;
    case 3: k_sc_plan<3, FUSED><<<g, blk, 0, s>>>(in_tabs, out_tabs, L_in, r, prog, plan, dst); break;
    default: k_sc_plan<4, FUSED><<<g, blk, 0, s>>>(in_tabs, out_tabs, L_in, r, prog, plan, dst); break;
  }
}

}  // namespace ak3

using namespace ak3;

extern "C" int zkml_1to1_ak3_clear_error(void) {
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_ak3_eq(const uint64_t* z, uint32_t n, uint32_t skip, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n > PT_MAX || n + skip > 40) return -11;
  if (!out || (n && !z)) return -12;
  Pt p{};
  for (uint32_t i = 0; i < n; i++) {
    if (!canon3(z + 3 * i)) return -11;
    p.c[3 * i] = z[3 * i];
    p.c[3 * i + 1] = z[3 * i + 1];
    p.c[3 * i + 2] = z[3 * i + 2];
  }
  uint32_t kl, km;
  const uint32_t kh = eq_split(n + skip, &kl, &km);
  const uint32_t g = kh >= 10 ? MAX_BLOCKS : 1u << kh;
  log4(K_EQ, g, THREADS, 0);
  k_eq<<<g, THREADS, 0, (cudaStream_t)st>>>(p, n, skip, out);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_lift(const uint64_t* b, uint64_t n, uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!b || !out || !err) return -12;
  if (n == 0) return 0;
  log4(K_LIFT, grid_for(n), THREADS, 0);
  k_lift<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(b, n, out, err);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_affine(const uint64_t* a, const uint64_t* s1, const uint64_t* v1, const uint64_t* s2,
                                    const uint64_t* v2, uint64_t n, uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!a || !s1 || !s2 || !out || !err) return -12;
  if (!canon3(a) || !canon3(s1) || !canon3(s2)) return -11;
  if (n == 0) return 0;
  log4(K_AFFINE, grid_for(n), THREADS, 0);
  k_affine<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(e3_of(a), e3_of(s1), v1, e3_of(s2), v2, n, out, err);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_lincomb(const uint64_t* const* tabs, const uint64_t* coefs, uint32_t k, uint64_t n,
                                     int accumulate, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (k > LC_MAX) return -11;
  if (!out || (k && (!tabs || !coefs))) return -12;
  Lc lc{};
  for (uint32_t j = 0; j < k; j++) {
    if (!tabs[j]) return -12;
    if (!canon3(coefs + 3 * j)) return -11;
    lc.t[j] = tabs[j];
    lc.c[3 * j] = coefs[3 * j];
    lc.c[3 * j + 1] = coefs[3 * j + 1];
    lc.c[3 * j + 2] = coefs[3 * j + 2];
  }
  if (n == 0) return 0;
  log4(K_LINCOMB, grid_for(n), THREADS, 0);
  const bool one = k == 1 && coefs[0] == 1 && coefs[1] == 0 && coefs[2] == 0;
  if (one)
    k_copy<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(lc.t[0], n, accumulate, out);
  else if (k <= 2)
    k_lincomb2<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(lc, k, n, accumulate, out);
  else
    k_lincomb<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(lc, k, n, accumulate, out);
  return launch_rc();
}

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c) {
  log4(id, a, b, c);
}

// First stage of sc_round only: computes block partials and returns block count in *out_grid.
extern "C" int zkml_1to1_ak3_sc_round_partials(const uint64_t* tabs, uint64_t L, uint32_t ntab, const uint64_t* prog,
                                               uint32_t nmono, uint32_t d, uint64_t* partials, uint32_t* out_grid,
                                               void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (d > DEG_MAX || L < 2 || (L & (L - 1)) || ntab == 0 || ntab > 0xFFFF) return -11;
  if (!tabs || !partials || !out_grid || (nmono && !prog)) return -12;
  uint32_t g, lty;
  sc_shape(L / 2, nmono, &g, &lty);
  log4(K_SC_ROUND, g, THREADS, 0);
  cudaStream_t s = (cudaStream_t)st;
  const bool grp = d == 4 && nmono >= 3 && nmono <= GRP_MAX && (L / 2) >= GRP_MIN_H && !grp_off();
  if (grp) {
    switch (d) {
      case 0: k_sc_round_g<0><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, partials); break;
      case 1: k_sc_round_g<1><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, partials); break;
      case 2: k_sc_round_g<2><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, partials); break;
      case 3: k_sc_round_g<3><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, partials); break;
      default: k_sc_round_g<4><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, partials); break;
    }
  } else {
    switch (d) {
      case 0: k_sc_round<0><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, lty, partials); break;
      case 1: k_sc_round<1><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, lty, partials); break;
      case 2: k_sc_round<2><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, lty, partials); break;
      case 3: k_sc_round<3><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, lty, partials); break;
      default: k_sc_round<4><<<g, THREADS, 0, s>>>(tabs, L, prog, nmono, lty, partials); break;
    }
  }
  *out_grid = g;
  return launch_rc();
}

// partials: MAX_BLOCKS (DEG_MAX + 1) E values; out: d + 1 E values.
extern "C" int zkml_1to1_ak3_sc_round(const uint64_t* tabs, uint64_t L, uint32_t ntab, const uint64_t* prog,
                                      uint32_t nmono, uint32_t d, uint64_t* partials, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (d > DEG_MAX || L < 2 || (L & (L - 1)) || ntab == 0 || ntab > 0xFFFF) return -11;
  if (!tabs || !partials || !out || (nmono && !prog)) return -12;
  uint32_t g, lty;
  sc_shape(L / 2, nmono, &g, &lty);
  uint64_t* dst = (g == 1) ? out : partials;
  uint32_t og = 0;
  int rc = zkml_1to1_ak3_sc_round_partials(tabs, L, ntab, prog, nmono, d, dst, &og, st);
  if (rc != 0) return rc;
  if (og > 1) {
    log4(K_FINAL, 1, THREADS, 0);
    k_final<<<1, THREADS, 0, (cudaStream_t)st>>>(partials, og, d, out);
  }
  return launch_rc();
}

// Factored sc_round using host-encoded prog_host; falls back to zkml_1to1_ak3_sc_round.
extern "C" int zkml_1to1_ak3_sc_round_plan(const uint64_t* tabs, uint64_t L, uint32_t ntab, const uint64_t* prog_dev,
                                           const uint64_t* prog_host, uint32_t nmono, uint32_t d, uint64_t* partials,
                                           uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (d > DEG_MAX || L < 2 || (L & (L - 1)) || ntab == 0 || ntab > 0xFFFF) return -11;
  if (!tabs || !partials || !out || (nmono && (!prog_dev || !prog_host))) return -12;
  ScPlan plan;
  const bool aligned = (((uintptr_t)tabs) & 15u) == 0u;
  if (aligned && !grp_off() && build_plan_from_host(prog_host, nmono, ntab, d, plan)) {
    const uint64_t h = L >> 1;
    const uint32_t blk = (h < 32768u) ? 128u : THREADS;
    const uint32_t g = grid_for_blk(h, blk);
    cudaStream_t s = (cudaStream_t)st;
    uint64_t* dst = (g == 1) ? out : partials;
    log4(K_SC_ROUND, g, blk, 0);
    dispatch_sc_plan<false>(d, g, blk, tabs, nullptr, L, fasr::e3_zero(), prog_dev, plan, dst, s);
    if (g > 1) {
      log4(K_FINAL, 1, THREADS, 0);
      k_final<<<1, THREADS, 0, s>>>(partials, g, d, out);
    }
    return launch_rc();
  }
  return zkml_1to1_ak3_sc_round(tabs, L, ntab, prog_dev, nmono, d, partials, out, st);
}

// Fused fold(in_tabs[L] -> out_tabs[L/2], r) + next-round sc_round(out_tabs[L/2]).
// in_tabs and out_tabs must be disjoint; L must be power of 2 >= 4.
extern "C" int zkml_1to1_ak3_fold_sc_round_plan(const uint64_t* in_tabs, uint64_t* out_tabs, uint64_t L, uint32_t ntab,
                                                const uint64_t* r, const uint64_t* prog_dev, const uint64_t* prog_host,
                                                uint32_t nmono, uint32_t d, uint64_t* partials, uint64_t* out,
                                                void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (d > DEG_MAX || L < 4 || (L & (L - 1)) || ntab == 0 || ntab > 0xFFFF) return -11;
  if (!in_tabs || !out_tabs || !r || !partials || !out || (nmono && (!prog_dev || !prog_host))) return -12;
  if (in_tabs == out_tabs || !canon3(r)) return -11;
  ScPlan plan;
  const bool aligned = ((((uintptr_t)in_tabs) | ((uintptr_t)out_tabs)) & 15u) == 0u;
  if (aligned && !grp_off() && build_plan_from_host(prog_host, nmono, ntab, d, plan)) {
    const uint64_t h_next = L >> 2;
    const uint32_t blk = (h_next < 32768u) ? 128u : THREADS;
    const uint32_t g = grid_for_blk(h_next, blk);
    cudaStream_t s = (cudaStream_t)st;
    uint64_t* dst = (g == 1) ? out : partials;
    log4(K_FOLD_SC_ROUND, g, blk, 0);
    dispatch_sc_plan<true>(d, g, blk, in_tabs, out_tabs, L, e3_of(r), prog_dev, plan, dst, s);
    if (g > 1) {
      log4(K_FINAL, 1, THREADS, 0);
      k_final<<<1, THREADS, 0, s>>>(partials, g, d, out);
    }
    return launch_rc();
  }
  const uint32_t gf = grid_for((L / 2) * ntab);
  log4(K_FOLD, gf, THREADS, 0);
  k_fold<<<gf, THREADS, 0, (cudaStream_t)st>>>(in_tabs, L, ntab, e3_of(r), out_tabs);
  int rc = launch_rc();
  if (rc != 0) return rc;
  return zkml_1to1_ak3_sc_round(out_tabs, L / 2, ntab, prog_dev, nmono, d, partials, out, st);
}

extern "C" int zkml_1to1_ak3_dot(const uint64_t* e, const uint64_t* b, uint32_t stride, uint64_t n,
                                 uint64_t* partials, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (stride == 0 || n == 0) return -11;
  if (!e || !b || !partials || !out) return -12;
  const uint32_t g = grid_for(n);
  uint64_t* dst = (g == 1) ? out : partials;
  log4(K_DOT, g, THREADS, 0);
  k_dot<<<g, THREADS, 0, (cudaStream_t)st>>>(e, b, stride, n, dst);
  if (g > 1) {
    log4(K_FINAL, 1, THREADS, 0);
    k_final<<<1, THREADS, 0, (cudaStream_t)st>>>(partials, g, 0, out);
  }
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_fold(const uint64_t* in, uint64_t L, uint32_t ntab, const uint64_t* r, uint64_t* out,
                                  void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (L < 2 || (L & (L - 1)) || ntab == 0) return -11;
  if (!in || !r || !out) return -12;
  if (!canon3(r)) return -11;
  log4(K_FOLD, grid_for((L / 2) * ntab), THREADS, 0);
  k_fold<<<grid_for((L / 2) * ntab), THREADS, 0, (cudaStream_t)st>>>(in, L, ntab, e3_of(r), out);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_ft_up(const uint64_t* lv, uint32_t nt, uint64_t hj, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (nt == 0 || hj == 0) return -11;
  if (!lv || !out) return -12;
  log4(K_FT_UP, grid_for(hj * nt), THREADS, 0);
  k_ft_up<<<grid_for(hj * nt), THREADS, 0, (cudaStream_t)st>>>(lv, nt, hj, out);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_ft_split(const uint64_t* lv, uint32_t nt, uint64_t hj, uint64_t* tabs, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (nt == 0 || hj == 0) return -11;
  if (!lv || !tabs) return -12;
  log4(K_FT_SPLIT, grid_for(hj * nt), THREADS, 0);
  k_ft_split<<<grid_for(hj * nt), THREADS, 0, (cudaStream_t)st>>>(lv, nt, hj, tabs);
  return launch_rc();
}

// acc: 6 m words of scratch; out: 3 m words.
// beta == nullptr: out = Y (k_push_fin); else out += beta * Y (k_push_fold).
static int push_launch(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m, const uint64_t* beta,
                       uint64_t* acc, uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (m == 0) return -11;
  if (!acc || !out || !err || (n && (!e || !idx))) return -12;
  if (beta && !canon3(beta)) return -11;
  cudaStream_t s = (cudaStream_t)st;
  log4(M_PUSH_ACC, 6 * m * sizeof(uint64_t), 0, 0);
  cudaError_t rc = cudaMemsetAsync(acc, 0, 6 * m * sizeof(uint64_t), s);
  if (rc != cudaSuccess) return (int)rc;
  if (n && m <= PUSH_SM_MAX) {
    const uint32_t sm = (uint32_t)(48 * m);
    log4(K_PUSH, grid_for(n), THREADS, sm);
    k_push_sm<<<grid_for(n), THREADS, sm, s>>>(e, idx, n, (uint32_t)m, (unsigned long long*)acc, err);
  } else if (n) {
    log4(K_PUSH, grid_for(n), THREADS, 0);
    k_push<<<grid_for(n), THREADS, 0, s>>>(e, idx, n, m, (unsigned long long*)acc, err);
  }
  if (beta) {
    log4(K_PUSH_FOLD, grid_for(m), THREADS, 0);
    k_push_fold<<<grid_for(m), THREADS, 0, s>>>((const unsigned long long*)acc, m, e3_of(beta), out);
  } else {
    log4(K_PUSH_FIN, grid_for(3 * m), THREADS, 0);
    k_push_fin<<<grid_for(3 * m), THREADS, 0, s>>>((const unsigned long long*)acc, m, out);
  }
  return launch_rc();
}

extern "C" int zkml_1to1_ak3_push(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m, uint64_t* acc,
                                  uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  return push_launch(e, idx, n, m, nullptr, acc, out, err, st);
}

// out[j] += beta Y[j] over j < m, where Y is the pushforward of e through idx.
extern "C" int zkml_1to1_ak3_push_fold(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m,
                                       const uint64_t* beta, uint64_t* acc, uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!beta) return -12;
  return push_launch(e, idx, n, m, beta, acc, out, err, st);
}

// acc += beta * (pushforward of e through idx): no memset, no fold. acc is 6 m
// words that the caller zeroed once; zkml_1to1_ak3_push_fin reduces it.
extern "C" int zkml_1to1_ak3_push_acc(const uint64_t* e, const uint64_t* idx, uint64_t n, uint64_t m,
                                      const uint64_t* beta, uint64_t* acc, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (m == 0) return -11;
  if (!beta || !acc || !err || (n && (!e || !idx))) return -12;
  if (!canon3(beta)) return -11;
  if (!n) return 0;
  log4(K_PUSH_B, grid_for(n), THREADS, 0);
  k_push_b<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(e, idx, n, m, e3_of(beta), (unsigned long long*)acc, err);
  return launch_rc();
}

// out[j] = reduce(acc[j]) over j < m (3 m words).
extern "C" int zkml_1to1_ak3_push_fin(const uint64_t* acc, uint64_t m, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (m == 0) return -11;
  if (!acc || !out) return -12;
  log4(K_PUSH_FIN, grid_for(3 * m), THREADS, 0);
  k_push_fin<<<grid_for(3 * m), THREADS, 0, (cudaStream_t)st>>>((const unsigned long long*)acc, m, out);
  return launch_rc();
}

// R-SC3: zero `bytes` at p on st and wait for it, so the block holds no
// secret-derived word when it is freed or pooled (any stream may reuse it).
extern "C" int zkml_1to1_ak3_scrub(void* p, uint64_t bytes, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (bytes == 0) return 0;
  if (!p) return -12;
  log4(M_SCRUB, bytes, 0, 0);
  cudaError_t e = cudaMemsetAsync(p, 0, bytes, (cudaStream_t)st);
  if (e == cudaSuccess) e = cudaStreamSynchronize((cudaStream_t)st);
  return (int)e;
}

// R-SC3 batched: queue the zeroing of `bytes` at p on st, no wait. The caller
// keeps the block allocated until zkml_1to1_ak3_scrub_sync returns 0.
extern "C" int zkml_1to1_ak3_scrub_async(void* p, uint64_t bytes, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (bytes == 0) return 0;
  if (!p) return -12;
  log4(M_SCRUB, bytes, 0, 0);
  return (int)cudaMemsetAsync(p, 0, bytes, (cudaStream_t)st);
}

// Waits for st, so every scrub queued on it before is done; logs the batch
// (bytes, blocks), which come from public sizes only.
extern "C" int zkml_1to1_ak3_scrub_sync(void* st, uint64_t bytes, uint32_t blocks) {
  (void)cudaGetLastError();
  if (!st) return -10;
  log4(S_SCRUB_SYNC, bytes, 0, blocks);
  return (int)cudaStreamSynchronize((cudaStream_t)st);
}

// Starts (clears) or stops the launch log.
extern "C" int zkml_1to1_ak3_log(int on) {
  (void)cudaGetLastError();
  std::lock_guard<std::mutex> l(g_log_mu);
  if (on) g_log.clear();
  g_log_on.store(on != 0);
  return 0;
}

// Copies up to `cap` words of the log to `out`; *held = the word count held.
extern "C" int zkml_1to1_ak3_log_read(uint32_t* out, uint64_t cap, uint64_t* held) {
  (void)cudaGetLastError();
  if (!held) return -12;
  std::lock_guard<std::mutex> l(g_log_mu);
  const uint64_t n = g_log.size();
  for (uint64_t i = 0; out && i < n && i < cap; i++) out[i] = g_log[i];
  *held = n;
  return 0;
}
