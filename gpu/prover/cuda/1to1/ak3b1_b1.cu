// Version-4 mlp.h form B1 on the device (spec 11.3 (e), 1.6.2): the witness
// columns, the non-saturable cast legs and the POW column. Lane AK3B1.
// No branch on a value, no address from a value (R-SC1, R-SC5): every select
// is a compare-select and every grid comes from the public shape (R-SC2).
#include <cuda_runtime.h>
#include <stdint.h>

#include <string.h>

#include <atomic>
#include <mutex>
#include <vector>

#define FASR_E3_PTX 1
#include "fasr_gen/ext3.cuh"

namespace ak3b1 {

constexpr uint32_t THREADS = 256;
constexpr uint32_t MAX_BLOCKS = 1024;
constexpr uint32_t WPB = THREADS / 32;
constexpr uint32_t RED_THREADS = 1024;
constexpr uint32_t CELL_LOG_MAX = 12;
constexpr uint32_t BIGU = 0xFFFFFFFFu;
constexpr uint64_t LIM62 = 1ull << 62;
constexpr uint64_t MAX_A = 14ull << 15;  // 448 x 2^10: the largest value, base frac 10

constexpr uint32_t E_RANGE = 1u;  // abs(W) >= 2^62 or a word >= p
constexpr uint32_t E_LEG = 2u;    // a leg outside its width
constexpr uint32_t E_FRAC = 4u;   // a block frac outside [F_lo, F]

// All-ones when c, else 0: selects without a branch (R-SC1).
__device__ __forceinline__ uint64_t msk(bool c) { return (uint64_t)0 - (uint64_t)c; }

// Leading zeros by 6 mask steps: no FLO (variable latency) on a secret.
__device__ __forceinline__ uint32_t clz64(uint64_t x) {
  uint32_t n = 0;
#pragma unroll
  for (uint32_t s = 32; s >= 1; s >>= 1) {
    const uint32_t z = (uint32_t)msk((x >> (64 - s)) == 0);
    n += z & s;
    x <<= (s & z);
  }
  return n + (x == 0 ? 1u : 0u);
}

// Least f with m <= 448 2^f (0 for m <= 448): ceil(log2(ceil(m / 448))).
__device__ __forceinline__ uint32_t frac_of(uint64_t m) {
  const uint64_t q = (m + 447) / 448;
  const uint64_t qm = q - (uint64_t)(q > 0);
  return 64u - clz64(qm);
}

__device__ __forceinline__ uint64_t shfl64(uint64_t v, uint32_t src_or_mask, bool xr) {
  const uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
  const uint32_t a = xr ? __shfl_xor_sync(0xFFFFFFFFu, lo, src_or_mask) : __shfl_sync(0xFFFFFFFFu, lo, src_or_mask);
  const uint32_t b = xr ? __shfl_xor_sync(0xFFFFFFFFu, hi, src_or_mask) : __shfl_sync(0xFFFFFFFFu, hi, src_or_mask);
  return ((uint64_t)b << 32) | a;
}

static uint32_t grid_for(uint64_t n) {
  uint64_t b = (n + THREADS - 1) / THREADS;
  if (b < 1) b = 1;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

// Signed word -> canonical field element.
__device__ __forceinline__ uint64_t abs_of(int64_t x) {
  const uint64_t s = (uint64_t)(x >> 63);
  return ((uint64_t)x ^ s) - s;
}

__device__ __forceinline__ uint64_t fe_of(int64_t v) {
  const uint64_t m = abs_of(v);
  const uint64_t ng = msk(v < 0);
  return (ng & (fasr::GL_P - m)) | (~ng & m);
}

// Per B1 block (one warp): max abs(W), the FIRST cell holding it, W there, f_b.
// Cell i of block b is word b 2^n_c + i. The winner is found by 2 reductions
// (max, then min index) and W(x*) by a select-sum: no gather at x*.
__global__ void k_scan(const uint64_t* w, uint32_t ncl, uint64_t nb, uint32_t* fb, uint32_t* xs, uint64_t* wv,
                       uint32_t* err) {
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t wid = (uint64_t)blockIdx.x * WPB + (threadIdx.x >> 5);
  const uint64_t nw = (uint64_t)gridDim.x * WPB;
  const uint32_t cells = 1u << ncl;
  for (uint64_t b = wid; b < nb; b += nw) {
    uint64_t mloc = 0;
    uint32_t iloc = lane;
    int64_t xloc = 0;
    for (uint32_t i = lane; i < cells; i += 32) {
      const int64_t x = (int64_t)w[b * cells + i];
      const uint64_t m = abs_of(x);
      const bool better = m > mloc;
      mloc = better ? m : mloc;
      iloc = better ? i : iloc;
      xloc = better ? x : xloc;
    }
    uint64_t mmax = mloc;
    for (uint32_t d = 16; d >= 1; d >>= 1) {
      const uint64_t o = shfl64(mmax, d, true);
      mmax = o > mmax ? o : mmax;
    }
    uint32_t cand = (mloc == mmax) ? iloc : BIGU;
    for (uint32_t d = 16; d >= 1; d >>= 1) {
      const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, cand, d);
      cand = o < cand ? o : cand;
    }
    uint64_t pick = (mloc == mmax && iloc == cand) ? (uint64_t)xloc : 0;
    for (uint32_t d = 16; d >= 1; d >>= 1) pick += shfl64(pick, d, true);
    const uint32_t f = frac_of(mmax);
    if (lane == 0) {
      fb[b] = f;
      xs[b] = cand;
      wv[b] = pick;
      atomicOr(err, mmax >= LIM62 ? E_RANGE : 0u);
    }
  }
}

// One CUDA block. out: max f, min f, first block at the max, first block at
// the min, refusal bits (bit 0: some f_b < 10; bit 1: some f_b > 53).
__global__ void k_red(const uint32_t* fb, uint64_t nb, uint64_t* out) {
  __shared__ uint32_t s0[RED_THREADS], s1[RED_THREADS];
  const uint32_t t = threadIdx.x;
  uint32_t mx = 0, mn = BIGU, lowf = 0, highf = 0;
  for (uint64_t b = t; b < nb; b += RED_THREADS) {
    const uint32_t f = fb[b];
    mx = f > mx ? f : mx;
    mn = f < mn ? f : mn;
    lowf |= f < 10 ? 1u : 0u;
    highf |= f > 53 ? 2u : 0u;
  }
  s0[t] = mx;
  s1[t] = mn;
  __syncthreads();
  for (uint32_t s = RED_THREADS / 2; s >= 1; s >>= 1) {
    if (t < s) {
      const uint32_t a0 = s0[t], a1 = s1[t], b0 = s0[t + s], b1 = s1[t + s];
      s0[t] = max(a0, b0);
      s1[t] = min(a1, b1);
    }
    __syncthreads();
  }
  const uint32_t fmax = s0[0], fmin = s1[0];
  __syncthreads();
  uint32_t ah = BIGU, al = BIGU;
  for (uint64_t b = t; b < nb; b += RED_THREADS) {
    const uint32_t f = fb[b];
    const uint32_t bb = (uint32_t)b;
    ah = f == fmax ? (bb < ah ? bb : ah) : ah;
    al = f == fmin ? (bb < al ? bb : al) : al;
  }
  s0[t] = ah;
  s1[t] = al;
  __shared__ uint32_t sf[RED_THREADS];
  sf[t] = lowf | highf;
  __syncthreads();
  for (uint32_t s = RED_THREADS / 2; s >= 1; s >>= 1) {
    if (t < s) {
      const uint32_t a0 = s0[t], a1 = s1[t], b0 = s0[t + s], b1 = s1[t + s];
      s0[t] = min(a0, b0);
      s1[t] = min(a1, b1);
      sf[t] |= sf[t + s];
    }
    __syncthreads();
  }
  if (t == 0) {
    out[0] = fmax;
    out[1] = fmin;
    out[2] = s0[0];
    out[3] = s1[0];
    out[4] = sf[0];
  }
}

// OH[x] = [x mod 2^n_c == x*_b]: every cell is written, from a compare.
__global__ void k_oh(const uint32_t* xs, uint32_t ncl, uint64_t n, uint64_t* oh) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t b = x >> ncl;
    const uint32_t i = (uint32_t)(x & ((1ull << ncl) - 1));
    oh[x] = (i == xs[b]) ? 1ull : 0ull;
  }
}

// Per-block columns. summary: the k_red output (blocks of P_hi and P_lo).
__global__ void k_blk(const uint32_t* fb, const uint64_t* wv, const uint64_t* summary, uint64_t nb, uint64_t* sig,
                      uint64_t* v, uint64_t* t, uint64_t* l0, uint64_t* l1, uint64_t* l2, uint64_t* phi,
                      uint64_t* plo, uint32_t* err) {
  for (uint64_t b = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; b < nb; b += (uint64_t)gridDim.x * blockDim.x) {
    const int64_t x = (int64_t)wv[b];
    const uint64_t m = abs_of(x);
    const uint32_t f = fb[b];
    const uint32_t fs = f < 63 ? f : 63;
    const uint64_t tb = 1ull << fs;
    const uint64_t leg = m - 224ull * tb - 1ull;
    sig[b] = x < 0 ? 1ull : 0ull;
    v[b] = fe_of(x);
    t[b] = tb;
    l0[b] = leg & 0xFFFFFFull;
    l1[b] = (leg >> 24) & 0xFFFFFFull;
    l2[b] = leg >> 48;
    phi[b] = (b == summary[2]) ? 1ull : 0ull;
    plo[b] = (b == summary[3]) ? 1ull : 0ull;
    atomicOr(err, (leg >> 62) != 0 ? E_LEG : 0u);
  }
}

__global__ void k_pow(uint32_t f_lo, uint64_t* out) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < 65536u; i += gridDim.x * blockDim.x)
    out[i] = fasr::gl_pow(2, (uint64_t)f_lo + (i >> 8));
}

// Value of magnitude code mg (0 .. 126) at base frac 10 (value x 2^10).
__device__ __forceinline__ uint64_t a_of(uint32_t mg) {
  const uint64_t sm = msk(mg < 8);
  return (sm & (uint64_t)(2 * mg)) | (~sm & ((uint64_t)(8 + (mg & 7)) << (mg >> 3)));
}

// Magnitude code of a grid value a (a multiple of its spacing).
__device__ __forceinline__ uint32_t mag_of(uint64_t a) {
  const uint32_t hb = 63u - clz64(a | 1);
  const uint32_t e = max(hb, 3u) - 3u;
  const uint32_t big = 8u * e + (uint32_t)(a >> e) - 8u;
  const uint32_t sm = (uint32_t)msk(a < 16);
  return (sm & (uint32_t)(a >> 1)) | (~sm & big);
}

// Cast of one cell at frac f (OCP E4M3, ties to even, zero rule Z1, 1.6.2):
// code, and the fiber [LO, HI] of the non-saturable table (T-5). No table read.
struct Cast {
  uint32_t code;
  int64_t lo, hi;
};

__device__ __forceinline__ Cast cast_cell(int64_t x, uint32_t f) {
  const uint32_t s10 = f >= 10 ? f - 10 : 0;
  const uint64_t m = abs_of(x);
  const uint64_t q = m >> s10;
  const uint64_t rem = m & ((1ull << s10) - 1);
  const uint32_t hb = 63u - clz64(q | 1);
  const uint32_t s = max(hb, 4u) - 3u;
  const uint64_t sp = 1ull << s;
  const uint64_t h = sp >> 1;
  const uint64_t low = q & (sp - 1);
  const uint64_t k = q >> s;
  const bool tie = (low == h) & (rem == 0);
  const uint32_t mag_lo = mag_of(k << s);
  const bool up = (low > h) | ((low == h) & (rem != 0)) | (tie & ((mag_lo & 1u) != 0));
  uint32_t mg = mag_of((k + (uint64_t)up) << s);
  mg = min(mg, 126u);
  // fiber of the positive code mg
  const uint64_t nz = msk(mg != 0);
  const uint64_t lo_a = nz & ((a_of(mg - (uint32_t)(mg != 0)) + a_of(mg)) >> 1);
  const uint64_t hi_a = (a_of(mg) + a_of(mg + 1)) >> 1;
  const uint64_t odd = mg & 1u;
  const uint64_t lo_p = (lo_a << s10) + (nz & odd);
  const uint64_t hi_top = MAX_A << s10;
  const uint64_t top = msk(mg == 126);
  const uint64_t hi_p = (top & hi_top) | (~top & ((hi_a << s10) - odd));
  const uint64_t ng = msk(x < 0);
  Cast c;
  c.code = ((uint32_t)ng & 0x80u) | mg;
  c.lo = (int64_t)((ng & (0 - hi_p)) | (~ng & lo_p));
  c.hi = (int64_t)((ng & (0 - lo_p - (uint64_t)(mg == 0))) | (~ng & hi_p));
  return c;
}

// Per cell: field images of W, L, H; code; index 256 (f_b - F_lo) + code; the
// 2k limb columns ell_t (committed limb value, or the integer top limb).
template <bool WELL>
__global__ void k_cast(const uint64_t* w, const uint32_t* fb, uint32_t ncl, uint64_t n, uint32_t f_lo, uint32_t kk,
                       uint64_t* wf, uint64_t* lf, uint64_t* hf, uint32_t* idx, uint32_t* code, uint64_t* ell,
                       uint32_t* err) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t f = fb[x >> ncl];
    const int64_t wx = (int64_t)w[x];
    const Cast c = cast_cell(wx, f);
    wf[x] = fe_of(wx);
    lf[x] = fe_of(c.lo);
    hf[x] = fe_of(c.hi);
    code[x] = c.code;
    idx[x] = 256u * (f - f_lo) + c.code;
    const uint64_t g1 = (uint64_t)(wx - c.lo);
    const uint64_t g2 = (uint64_t)(c.hi - wx);
    const uint32_t r = f + 6;
    const uint64_t big = msk(r >= 64);
    const uint64_t lim = big | (~big & (1ull << (r & 63)));
    const uint32_t bad = (((wx < c.lo) | (c.hi < wx) | (g1 >= lim) | (g2 >= lim)) ? E_LEG : 0u) |
                         (f < f_lo ? E_FRAC : 0u);
    if (WELL) {
      for (uint32_t leg = 0; leg < 2; leg++) {
        const uint64_t g = leg == 0 ? g1 : g2;
        for (uint32_t i = 0; i < kk; i++) {
          const uint64_t part = i + 1 == kk ? (g >> (24 * i)) : ((g >> (24 * i)) & 0xFFFFFFull);
          ell[((uint64_t)(leg * kk + i)) * n + x] = part;
        }
      }
    }
    atomicOr(err, bad);
  }
}

// out[x] = (col[x >> n_c], 0, 0): a per-block column as a cell table in E.
__global__ void k_expand(const uint64_t* col, uint32_t ncl, uint64_t n, uint64_t* out, uint32_t* err) {
  for (uint64_t x = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; x < n; x += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t v = col[x >> ncl];
    const bool bad = v >= fasr::GL_P;
    out[3 * x] = bad ? 0 : v;
    out[3 * x + 1] = 0;
    out[3 * x + 2] = 0;
    atomicOr(err, bad ? E_RANGE : 0u);
  }
}

// ---- DS rounds with the block columns kept at their own size ----
// Table kinds in a low round (j < n_c, rl = n_c - j in-block bits left):
// 0 full (Sc layout, E values, slot at 3 L slot), 1 block (2^n_b E values,
// constant over the pair), 2 lo (the folded eq of the low zeta, 2^rl values),
// 3 a base-field column of 2^n_h words (round 0: no E copy of it exists).
using fasr::ext3;
constexpr uint32_t TD_MAX = 24;
constexpr uint32_t DEG_MAX = 3;
constexpr uint32_t MONO_WORDS = 5;

struct Td {
  const uint64_t* p;
  uint32_t kind;
  uint32_t slot;
};
struct TdArr {
  Td t[TD_MAX];
};

__device__ __forceinline__ ext3 ld3(const uint64_t* p, uint64_t i) { return ext3{p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
__device__ __forceinline__ void st3(uint64_t* p, uint64_t i, ext3 v) {
  p[3 * i] = v.c0;
  p[3 * i + 1] = v.c1;
  p[3 * i + 2] = v.c2;
}
__host__ __device__ __forceinline__ ext3 e3_of(const uint64_t* w) { return ext3{w[0], w[1], w[2]}; }

__device__ __forceinline__ void ld_pair(const TdArr& td, uint32_t id, const uint64_t* tabs, uint64_t L, uint32_t rl,
                                        uint64_t y, ext3& lo, ext3& hi) {
  const Td d = td.t[id];
  if (d.kind == 0) {
    const uint64_t* T = tabs + 3 * L * d.slot;
    lo = ld3(T, 2 * y);
    hi = ld3(T, 2 * y + 1);
  } else if (d.kind == 3) {
    lo = ext3{d.p[2 * y], 0, 0};
    hi = ext3{d.p[2 * y + 1], 0, 0};
  } else if (d.kind == 1) {
    lo = hi = ld3(d.p, y >> (rl - 1));
  } else {
    const uint64_t i = (2 * y) & ((1ull << rl) - 1);
    lo = ld3(d.p, i);
    hi = ld3(d.p, i + 1);
  }
}

// s(t), t = 0 .. 3, of 1 low round: sum_y f(T(2y) + t (T(2y+1) - T(2y))).
// Per monomial: kind-1 factors (constant over a block) go into the
// coefficient, E factors run first, base factors multiply in Fp, then 1 scale.
// Monomials with only kind-1 factors are summed once per block (x 2^(rl-1)).
__global__ void __launch_bounds__(THREADS, 2)
    k_round(TdArr td, const uint64_t* tabs, uint64_t L, uint32_t rl, const uint64_t* prog, uint32_t nmono,
            uint64_t* partials) {
  constexpr uint32_t D = DEG_MAX;
  __shared__ uint64_t sh[3 * THREADS];
  const uint64_t h = L / 2, nb = h >> (rl - 1);
  const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const uint64_t nthr = (uint64_t)gridDim.x * blockDim.x;
  ext3 acc[D + 1];
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_zero();
  for (uint64_t y = tid; y < h; y += nthr) {
    const uint64_t b = y >> (rl - 1);
    for (uint32_t m = 0; m < nmono; m++) {
      const uint64_t* mo = prog + MONO_WORDS * m;
      const uint32_t deg = (uint32_t)(mo[3] & 0xFF);
      const uint64_t ids = mo[4];
      bool cell = false;
      for (uint32_t j = 0; j < deg; j++) cell |= td.t[(ids >> (16 * j)) & 0xFFFF].kind != 1;
      if (!cell) continue;
      ext3 c = e3_of(mo);
      for (uint32_t j = 0; j < deg; j++) {
        const Td d = td.t[(ids >> (16 * j)) & 0xFFFF];
        if (d.kind == 1) c = fasr::e3_mul(c, ld3(d.p, b));
      }
      ext3 pr[D + 1];
      bool has_e = false;
      for (uint32_t j = 0; j < deg; j++) {
        const uint32_t id = (uint32_t)((ids >> (16 * j)) & 0xFFFF);
        const uint32_t kd = td.t[id].kind;
        if (kd != 0 && kd != 2) continue;
        ext3 lo, hi;
        ld_pair(td, id, tabs, L, rl, y, lo, hi);
        if (!has_e) {
          lo = fasr::e3_mul(c, lo);
          hi = fasr::e3_mul(c, hi);
          const ext3 df = fasr::e3_sub(hi, lo);
          pr[0] = lo;
          pr[1] = hi;
          ext3 v = hi;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = fasr::e3_add(v, df);
            pr[t] = v;
          }
          has_e = true;
        } else {
          const ext3 df = fasr::e3_sub(hi, lo);
          ext3 v = hi;
          pr[0] = fasr::e3_mul(pr[0], lo);
          pr[1] = fasr::e3_mul(pr[1], hi);
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = fasr::e3_add(v, df);
            pr[t] = fasr::e3_mul(pr[t], v);
          }
        }
      }
      uint64_t bp[D + 1];
      bool has_b = false;
      for (uint32_t j = 0; j < deg; j++) {
        const Td d = td.t[(ids >> (16 * j)) & 0xFFFF];
        if (d.kind != 3) continue;
        const uint64_t lo = d.p[2 * y], hi = d.p[2 * y + 1];
        const uint64_t df = fasr::gl_sub(hi, lo);
        uint64_t v = hi;
        if (!has_b) {
          bp[0] = lo;
          bp[1] = hi;
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = fasr::gl_add(v, df);
            bp[t] = v;
          }
          has_b = true;
        } else {
          bp[0] = fasr::gl_mul(bp[0], lo);
          bp[1] = fasr::gl_mul(bp[1], hi);
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = fasr::gl_add(v, df);
            bp[t] = fasr::gl_mul(bp[t], v);
          }
        }
      }
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) {
        const ext3 e = has_e ? pr[t] : c;
        acc[t] = fasr::e3_add(acc[t], has_b ? fasr::e3_scale(e, bp[t]) : e);
      }
    }
  }
  // Monomials of kind-1 factors only: constant over the 2^(rl-1) pairs of a block.
  ext3 cb = fasr::e3_zero();
  for (uint64_t b = tid; b < nb; b += nthr) {
    for (uint32_t m = 0; m < nmono; m++) {
      const uint64_t* mo = prog + MONO_WORDS * m;
      const uint32_t deg = (uint32_t)(mo[3] & 0xFF);
      const uint64_t ids = mo[4];
      bool cell = false;
      for (uint32_t j = 0; j < deg; j++) cell |= td.t[(ids >> (16 * j)) & 0xFFFF].kind != 1;
      if (cell) continue;
      ext3 v = e3_of(mo);
      for (uint32_t j = 0; j < deg; j++) v = fasr::e3_mul(v, ld3(td.t[(ids >> (16 * j)) & 0xFFFF].p, b));
      cb = fasr::e3_add(cb, v);
    }
  }
  cb = fasr::e3_scale(cb, 1ull << (rl - 1));
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_add(acc[t], cb);
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) {
    st3(sh, threadIdx.x, acc[t]);
    __syncthreads();
    for (uint32_t s = THREADS / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s) st3(sh, threadIdx.x, fasr::e3_add(ld3(sh, threadIdx.x), ld3(sh, threadIdx.x + s)));
      __syncthreads();
    }
    if (threadIdx.x == 0) st3(partials, (uint64_t)blockIdx.x * (D + 1) + t, ld3(sh, 0));
    __syncthreads();
  }
}

__global__ void k_rfin(const uint64_t* partials, uint32_t nblocks, uint64_t* out) {
  __shared__ uint64_t sh[3 * THREADS];
  constexpr uint32_t D = DEG_MAX;
  for (uint32_t t = 0; t <= D; t++) {
    ext3 acc = fasr::e3_zero();
    for (uint32_t b = threadIdx.x; b < nblocks; b += blockDim.x) acc = fasr::e3_add(acc, ld3(partials, (uint64_t)b * (D + 1) + t));
    st3(sh, threadIdx.x, acc);
    __syncthreads();
    for (uint32_t s = THREADS / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s) st3(sh, threadIdx.x, fasr::e3_add(ld3(sh, threadIdx.x), ld3(sh, threadIdx.x + s)));
      __syncthreads();
    }
    if (threadIdx.x == 0) st3(out, t, ld3(sh, 0));
    __syncthreads();
  }
}

// h is a power of two.
__device__ __forceinline__ uint32_t lg2d(uint64_t h) { return 63u - clz64(h | 1); }

// Round-0 fold of the base columns: out_k[y] = c[2y] + r (c[2y+1] - c[2y]).
__global__ void k_fold0(TdArr td, uint32_t ncol, uint64_t L, ext3 r, uint64_t* out, uint32_t* err) {
  const uint64_t h = L / 2, n = h * ncol;
  const uint32_t lh = lg2d(h);
  uint32_t bad = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t k = i >> lh, y = i & (h - 1);
    const uint64_t* c = td.t[k].p;
    const uint64_t lo = c[2 * y], hi = c[2 * y + 1];
    bad |= (lo >= fasr::GL_P) | (hi >= fasr::GL_P);
    const uint64_t d = fasr::gl_sub(hi >= fasr::GL_P ? 0 : hi, lo >= fasr::GL_P ? 0 : lo);
    st3(out, i, fasr::e3_add(ext3{lo >= fasr::GL_P ? 0 : lo, 0, 0}, fasr::e3_scale(r, d)));
  }
  if (bad) atomicOr(err, E_RANGE);
}

static int launch_rc() { return (int)cudaGetLastError(); }

// Launch log for T-SC1: 4 words per launch (id, grid, block, dynamic smem).
enum : uint32_t { K_SCAN = 1, K_RED, K_OH, K_BLK, K_POW, K_CAST, K_EXPAND, K_ROUND, K_RFIN, K_FOLD0 };
static std::atomic<bool> g_log_on{false};
static std::mutex g_log_mu;
static std::vector<uint32_t> g_log;

static void log4(uint32_t id, uint64_t a, uint32_t b, uint32_t c) {
  if (!g_log_on.load(std::memory_order_relaxed)) return;
  std::lock_guard<std::mutex> l(g_log_mu);
  g_log.insert(g_log.end(), {id, (uint32_t)a, b, c});
}

}  // namespace ak3b1

using namespace ak3b1;

extern "C" int zkml_1to1_ak3b1_clear_error(void) {
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_ak3b1_log(int on) {
  (void)cudaGetLastError();
  std::lock_guard<std::mutex> l(g_log_mu);
  g_log_on.store(on != 0);
  if (on) g_log.clear();
  return 0;
}

extern "C" int zkml_1to1_ak3b1_log_read(uint32_t* out, uint64_t cap, uint64_t* n) {
  (void)cudaGetLastError();
  std::lock_guard<std::mutex> l(g_log_mu);
  if (!n) return -12;
  *n = g_log.size();
  if (!out) return 0;
  if (cap < g_log.size()) return -11;
  for (size_t i = 0; i < g_log.size(); i++) out[i] = g_log[i];
  return 0;
}

extern "C" int zkml_1to1_ak3b1_scan(const uint64_t* w, uint32_t ncl, uint64_t nb, uint32_t* fb, uint32_t* xs,
                                    uint64_t* wv, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (ncl > CELL_LOG_MAX || nb == 0) return -11;
  if (!w || !fb || !xs || !wv || !err) return -12;
  uint64_t g = (nb + WPB - 1) / WPB;
  g = g < 1 ? 1 : (g > MAX_BLOCKS ? MAX_BLOCKS : g);
  log4(K_SCAN, g, THREADS, 0);
  k_scan<<<(uint32_t)g, THREADS, 0, (cudaStream_t)st>>>(w, ncl, nb, fb, xs, wv, err);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_red(const uint32_t* fb, uint64_t nb, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (nb == 0 || nb > 0xFFFFFFFFull) return -11;
  if (!fb || !out) return -12;
  log4(K_RED, 1, RED_THREADS, 0);
  k_red<<<1, RED_THREADS, 0, (cudaStream_t)st>>>(fb, nb, out);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_oh(const uint32_t* xs, uint32_t ncl, uint64_t n, uint64_t* oh, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (ncl > CELL_LOG_MAX || n == 0) return -11;
  if (!xs || !oh) return -12;
  log4(K_OH, grid_for(n), THREADS, 0);
  k_oh<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(xs, ncl, n, oh);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_blk(const uint32_t* fb, const uint64_t* wv, const uint64_t* summary, uint64_t nb,
                                   uint64_t* const* cols, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (nb == 0) return -11;
  if (!fb || !wv || !summary || !cols || !err) return -12;
  for (int j = 0; j < 8; j++)
    if (!cols[j]) return -12;
  log4(K_BLK, grid_for(nb), THREADS, 0);
  k_blk<<<grid_for(nb), THREADS, 0, (cudaStream_t)st>>>(fb, wv, summary, nb, cols[0], cols[1], cols[2], cols[3],
                                                        cols[4], cols[5], cols[6], cols[7], err);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_pow(uint32_t f_lo, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (f_lo > 53) return -11;
  if (!out) return -12;
  log4(K_POW, grid_for(65536), THREADS, 0);
  k_pow<<<grid_for(65536), THREADS, 0, (cudaStream_t)st>>>(f_lo, out);
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_cast(const uint64_t* w, const uint32_t* fb, uint32_t ncl, uint64_t n, uint32_t f_lo,
                                    uint32_t kk, uint64_t* wf, uint64_t* lf, uint64_t* hf, uint32_t* idx,
                                    uint32_t* code, uint64_t* ell, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (ncl > CELL_LOG_MAX || n == 0 || kk == 0 || kk > 3 || f_lo > 53) return -11;
  if (!w || !fb || !wf || !lf || !hf || !idx || !code || !err) return -12;
  log4(K_CAST, grid_for(n), THREADS, 0);
  // `ell` null: the caller holds the limb columns already (host-chosen, public).
  if (ell) {
    k_cast<true><<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(w, fb, ncl, n, f_lo, kk, wf, lf, hf, idx, code, ell, err);
  } else {
    k_cast<false><<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(w, fb, ncl, n, f_lo, kk, wf, lf, hf, idx, code, ell, err);
  }
  return launch_rc();
}

extern "C" int zkml_1to1_ak3b1_expand(const uint64_t* col, uint32_t ncl, uint64_t n, uint64_t* out, uint32_t* err,
                                      void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (ncl > CELL_LOG_MAX || n == 0) return -11;
  if (!col || !out || !err) return -12;
  log4(K_EXPAND, grid_for(n), THREADS, 0);
  k_expand<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(col, ncl, n, out, err);
  return launch_rc();
}

// td: TD_MAX entries {ptr, kind, slot}. partials: MAX_BLOCKS 4 E values; out: 4 E values.
extern "C" int zkml_1to1_ak3b1_round(const void* td, const uint64_t* tabs, uint64_t L, uint32_t rl,
                                     const uint64_t* prog, uint32_t nmono, uint64_t* partials, uint64_t* out,
                                     void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (L < 2 || (L & (L - 1)) || rl == 0 || rl > CELL_LOG_MAX) return -11;
  if (!td || !tabs || !partials || !out || (nmono && !prog)) return -12;
  TdArr ta;
  memcpy(&ta, td, sizeof(TdArr));
  const uint32_t g = grid_for(L / 2);
  log4(K_ROUND, g, THREADS, 0);
  k_round<<<g, THREADS, 0, (cudaStream_t)st>>>(ta, tabs, L, rl, prog, nmono, partials);
  log4(K_RFIN, 1, THREADS, 0);
  k_rfin<<<1, THREADS, 0, (cudaStream_t)st>>>(partials, g, out);
  return launch_rc();
}

// td: ncol entries {column ptr, 3, 0}; out: ncol tables of L/2 E values.
extern "C" int zkml_1to1_ak3b1_fold0(const void* td, uint32_t ncol, uint64_t L, const uint64_t* r, uint64_t* out,
                                     uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (L < 2 || (L & (L - 1)) || ncol == 0 || ncol > TD_MAX) return -11;
  if (!td || !r || !out || !err) return -12;
  if (r[0] >= fasr::GL_P || r[1] >= fasr::GL_P || r[2] >= fasr::GL_P) return -11;
  TdArr ta;
  memcpy(&ta, td, sizeof(TdArr));
  for (uint32_t i = 0; i < ncol; i++)
    if (!ta.t[i].p) return -12;
  const uint64_t n = (L / 2) * ncol;
  log4(K_FOLD0, grid_for(n), THREADS, 0);
  k_fold0<<<grid_for(n), THREADS, 0, (cudaStream_t)st>>>(ta, ncol, L, e3_of(r), out, err);
  return launch_rc();
}
