// Constant-flow GPU kernels for form B1 mlp.h staging (ZKML_B1_DEV) and P2C
// device Y commit + Montgomery-to-canonical conversion (ZKML_P2C_DEV).
// Strict DEC-62 constant flow: branch 0, index 0, guard 0, varlat 0 on every
// secret-touching kernel. Grids and loop bounds depend on public shapes only.
#include <cuda_runtime.h>
#include <stdint.h>

#include "fasr/gl64.cuh"

namespace p2cb1 {

constexpr uint32_t THREADS = 256;
constexpr uint32_t BLK_THREADS = 128;
constexpr uint32_t MAX_BLOCKS = 4096;
constexpr uint32_t MAX_B1_BLOCKS = 65535;
constexpr uint64_t LIM62 = 1ull << 62;
constexpr uint64_t MAX_A = 14ull << 15;  // 448 x 2^10
// R^-1 mod p for Arkworks Montgomery Goldilocks (R = 2^64 mod p = 2^32 - 1).
constexpr uint64_t GL_R_INV = 0xFFFFFFFE00000001ULL;

constexpr uint32_t E_NONCANON = 1u;  // an input word >= p
constexpr uint32_t E_RANGE = 2u;     // |w| >= 2^62

__device__ __forceinline__ uint64_t msk(bool c) { return (uint64_t)0 - (uint64_t)c; }

__device__ __forceinline__ uint64_t abs_u64(int64_t x) {
  const uint64_t ng = msk(x < 0);
  return ((uint64_t)x ^ ng) - ng;
}

// Constant-flow 64-bit leading zeros (6 mask steps; no FLO on a secret).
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

// Value of magnitude code mg (0..126) at base frac 10 (value x 2^10).
__device__ __forceinline__ uint64_t a_of(uint32_t mg) {
  const uint64_t sm = msk(mg < 8);
  return (sm & (uint64_t)(2 * mg)) | (~sm & ((uint64_t)(8 + (mg & 7)) << (mg >> 3)));
}

// Magnitude code of a grid value a (a multiple of its spacing).
__device__ __forceinline__ uint32_t mag_of(uint64_t a) {
  const uint32_t hb = 63u - clz64(a | 1ull);
  const uint32_t e = max(hb, 3u) - 3u;
  const uint32_t big = 8u * e + (uint32_t)(a >> e) - 8u;
  const uint32_t sm = (uint32_t)msk(a < 16);
  return (sm & (uint32_t)(a >> 1)) | (~sm & big);
}

// OCP E4M3 code of signed integer x (|x| < 2^62) at frac f in [10, 53],
// and whether x lies in the non-saturable fiber of that code. No table read.
__device__ __forceinline__ uint32_t fp8_cell(int64_t x, uint32_t f, bool* in_fiber) {
  const uint32_t s10 = f - 10u;
  const uint64_t ng = msk(x < 0);
  const uint64_t m = ((uint64_t)x ^ ng) - ng;
  const uint64_t q = m >> s10;
  const uint64_t rem = m & ((1ull << s10) - 1ull);
  const uint32_t hb = 63u - clz64(q | 1ull);
  const uint32_t s = max(hb, 4u) - 3u;
  const uint64_t sp = 1ull << s;
  const uint64_t h = sp >> 1;
  const uint64_t low = q & (sp - 1ull);
  const uint64_t k = q >> s;
  const bool tie = (low == h) & (rem == 0);
  const uint32_t mag_lo = mag_of(k << s);
  const bool up = (low > h) | ((low == h) & (rem != 0)) | (tie & ((mag_lo & 1u) != 0));
  uint32_t mg = mag_of((k + (uint64_t)up) << s);
  mg = min(mg, 126u);
  const uint64_t nz = msk(mg != 0);
  const uint64_t lo_a = nz & ((a_of(mg - (uint32_t)(mg != 0)) + a_of(mg)) >> 1);
  const uint64_t hi_a = (a_of(mg) + a_of(mg + 1u)) >> 1;
  const uint64_t odd = mg & 1u;
  const uint64_t lo_p = (lo_a << s10) + (nz & odd);
  const uint64_t hi_top = MAX_A << s10;
  const uint64_t top = msk(mg == 126u);
  const uint64_t hi_p = (top & hi_top) | (~top & ((hi_a << s10) - odd));
  const int64_t lo = (int64_t)((ng & (0ull - hi_p)) | (~ng & lo_p));
  const int64_t hi = (int64_t)((ng & (0ull - lo_p - (uint64_t)(mg == 0u))) | (~ng & hi_p));
  *in_fiber = (lo <= x) & (x <= hi);
  return ((uint32_t)ng & 0x80u) | mg;
}

// Least f >= 0 with (448 << f) >= m for any m < 2^62 (exact OCP E4M3 operand_frac).
// No division, no FLO, no branch on secret m.
__device__ __forceinline__ uint32_t opf_cf(uint64_t m) {
  const uint32_t hb = 63u - clz64(m | 1ull);
  const uint32_t gt = (uint32_t)(m > 448ull);
  const uint32_t f0 = gt ? (hb - 8u) : 0u;
  const uint32_t bump = (uint32_t)((448ull << f0) < m);
  return gt ? (f0 + bump) : 0u;
}

// Constant-flow 64-bit unsigned max.
__device__ __forceinline__ uint64_t max_u64(uint64_t a, uint64_t b) {
  const uint64_t g = msk(a > b);
  return (g & a) | (~g & b);
}

// Kernel 1: signed centered cells of w = x * 2^wide_frac (|w| < 2^62).
// Sets E_NONCANON on x[i] >= p and E_RANGE on |w| >= 2^62.
__global__ void k_p2cb1_cells_from_h(const uint64_t* x, uint64_t n, uint64_t scale, uint64_t* out,
                                     uint32_t* err) {
  uint32_t bits = 0u;
  const uint64_t half_p = (fasr::GL_P - 1ull) / 2ull;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t xv = x[i];
    const bool nc = xv >= fasr::GL_P;
    xv = nc ? 0ull : xv;
    const uint64_t wv = fasr::gl_mul(xv, scale);
    const bool neg = wv > half_p;
    uint64_t a = neg ? (fasr::GL_P - wv) : wv;
    const bool rng = a >= LIM62;
    a = rng ? 0ull : a;
    out[i] = neg ? (0ull - a) : a;
    bits |= (nc ? E_NONCANON : 0u) | (rng ? E_RANGE : 0u);
  }
  atomicOr(err, bits);
}

// Kernel 2: fused B1 operand + block-frac consistency check.
// Verifies every cell's cast value VAL(code, f_b) * inv_f == hop[i], checks
// hop[i] < p, |cells[i]| < 2^62, f_lo <= fb[b] <= f_hi in [10, 53], and
// independently recomputes opf(max_j |cells[b,j]|) == fb[b] for every block b.
// res[0] = mismatch count (must be 0); res[1] = 1 iff some block has fb == f_hi;
// res[2] = 1 iff some block has fb == f_lo.
__global__ void k_p2cb1_op_fracs_chk(const uint64_t* cells, const uint32_t* fb, uint32_t n_c,
                                     uint64_t nb, uint32_t f_lo, uint32_t f_hi,
                                     const uint64_t* hop, uint64_t inv_f, uint32_t* res) {
  __shared__ uint64_t smax[4];
  const uint64_t blk_len = 1ull << n_c;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  uint32_t bad = 0u;
  uint32_t saw_hi = 0u;
  uint32_t saw_lo = 0u;

  for (uint64_t b = blockIdx.x; b < nb; b += gridDim.x) {
    const uint32_t f = fb[b];
    const bool f_ok = (f >= f_lo) & (f <= f_hi) & (f >= 10u) & (f <= 53u);
    const uint32_t fc = f_ok ? f : 10u;
    uint64_t th_max = 0ull;

    for (uint64_t j = tid; j < blk_len; j += BLK_THREADS) {
      const uint64_t idx = (b << n_c) + j;
      const int64_t w = (int64_t)cells[idx];
      const uint64_t mw = abs_u64(w);
      const bool rng_bad = mw >= LIM62;
      const uint64_t mwc = rng_bad ? 0ull : mw;
      th_max = max_u64(th_max, mwc);
      const int64_t wc = rng_bad ? 0ll : w;
      bool fib = false;
      const uint32_t code = fp8_cell(wc, fc, &fib);
      const uint32_t mg = code & 127u;
      const uint64_t mag_v = a_of(mg) << (fc - 10u);
      const uint64_t nz = msk(mag_v != 0ull);
      const bool neg = (code & 128u) != 0u;
      const uint64_t vf = nz & (neg ? (fasr::GL_P - mag_v) : mag_v);
      const uint64_t got = fasr::gl_mul(vf, inv_f);
      const uint64_t hv = hop[idx];
      const bool ok = f_ok & (!rng_bad) & fib & (hv < fasr::GL_P) & (got == hv);
      bad += ok ? 0u : 1u;
    }

    // Constant-flow warp max reduction across all 32 lanes.
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, (unsigned long long)th_max, off);
      th_max = max_u64(th_max, other);
    }
    if (lane == 0u) {
      smax[warp] = th_max;
    }
    __syncthreads();
    if (tid == 0u) {
      const uint64_t m01 = max_u64(smax[0], smax[1]);
      const uint64_t m23 = max_u64(smax[2], smax[3]);
      const uint64_t mb = max_u64(m01, m23);
      const uint32_t want_f = opf_cf(mb);
      const bool blk_ok = f_ok & (want_f == f);
      bad += blk_ok ? 0u : 1u;
      saw_hi |= (uint32_t)(f == f_hi);
      saw_lo |= (uint32_t)(f == f_lo);
    }
    __syncthreads();
  }

  atomicAdd(&res[0], bad);
  if (tid == 0u) {
    atomicOr(&res[1], saw_hi);
    atomicOr(&res[2], saw_lo);
  }
}

// Kernel 3: deinterleave E3 table (AoS [c0, c1, c2]) into 3 C2' subcube slots.
// Sets E_NONCANON on any coordinate >= p and clamps it to 0.
__global__ void k_p2cb1_e3_deinterleave(const uint64_t* src, uint64_t n, uint64_t* dst,
                                        uint64_t off0, uint64_t off1, uint64_t off2,
                                        uint32_t* err) {
  uint32_t bits = 0u;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t v0 = src[3ull * i + 0ull];
    const uint64_t v1 = src[3ull * i + 1ull];
    const uint64_t v2 = src[3ull * i + 2ull];
    const bool b0 = v0 >= fasr::GL_P;
    const bool b1 = v1 >= fasr::GL_P;
    const bool b2 = v2 >= fasr::GL_P;
    bits |= (b0 | b1 | b2) ? E_NONCANON : 0u;
    dst[off0 + i] = b0 ? 0ull : v0;
    dst[off1 + i] = b1 ? 0ull : v1;
    dst[off2 + i] = b2 ? 0ull : v2;
  }
  atomicOr(err, bits);
}

// Kernel 4: in-place Arkworks Montgomery Goldilocks -> canonical Goldilocks.
// Sets E_NONCANON on any input word >= p and clamps it to 0.
__global__ void k_p2cb1_mont_to_canon(uint64_t* buf, uint64_t off, uint64_t n, uint32_t* err) {
  uint32_t bits = 0u;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t x = buf[off + i];
    const bool nc = x >= fasr::GL_P;
    bits |= nc ? E_NONCANON : 0u;
    x = nc ? 0ull : x;
    buf[off + i] = fasr::gl_mul(x, GL_R_INV);
  }
  atomicOr(err, bits);
}

static uint32_t grid_for(uint64_t n) {
  uint64_t b = (n + THREADS - 1ull) / THREADS;
  if (b < 1ull) b = 1ull;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

}  // namespace p2cb1

// rc: -10 stream, -11 params, -12 null.
extern "C" int zkml_1to1_p2cb1_cells_from_h(const uint64_t* x, uint64_t n, uint64_t scale,
                                            uint64_t* out, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n == 0 || scale == 0 || scale >= fasr::GL_P) return -11;
  if (!x || !out || !err) return -12;
  p2cb1::k_p2cb1_cells_from_h<<<p2cb1::grid_for(n), p2cb1::THREADS, 0, (cudaStream_t)st>>>(
      x, n, scale, out, err);
  return (int)cudaGetLastError();
}

// res: 3 u32 the caller zeroes (mismatch_cnt, saw_hi, saw_lo).
extern "C" int zkml_1to1_p2cb1_op_fracs_chk(const uint64_t* cells, const uint32_t* fb, uint32_t n_c,
                                            uint64_t nb, uint32_t f_lo, uint32_t f_hi,
                                            const uint64_t* hop, uint64_t inv_f, uint32_t* res,
                                            void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (nb == 0 || n_c > 20u || f_lo < 10u || f_hi > 53u || f_lo > f_hi || inv_f == 0 ||
      inv_f >= fasr::GL_P)
    return -11;
  if (!cells || !fb || !hop || !res) return -12;
  const uint32_t grid = (uint32_t)(nb > p2cb1::MAX_B1_BLOCKS ? p2cb1::MAX_B1_BLOCKS : nb);
  p2cb1::k_p2cb1_op_fracs_chk<<<grid, p2cb1::BLK_THREADS, 0, (cudaStream_t)st>>>(
      cells, fb, n_c, nb, f_lo, f_hi, hop, inv_f, res);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_p2cb1_e3_deinterleave(const uint64_t* src, uint64_t n, uint64_t* dst,
                                               uint64_t off0, uint64_t off1, uint64_t off2,
                                               uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n == 0) return -11;
  if (!src || !dst || !err) return -12;
  p2cb1::k_p2cb1_e3_deinterleave<<<p2cb1::grid_for(n), p2cb1::THREADS, 0, (cudaStream_t)st>>>(
      src, n, dst, off0, off1, off2, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_p2cb1_mont_to_canon(uint64_t* buf, uint64_t off, uint64_t n, uint32_t* err,
                                             void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n == 0) return -11;
  if (!buf || !err) return -12;
  p2cb1::k_p2cb1_mont_to_canon<<<p2cb1::grid_for(n), p2cb1::THREADS, 0, (cudaStream_t)st>>>(
      buf, off, n, err);
  return (int)cudaGetLastError();
}
