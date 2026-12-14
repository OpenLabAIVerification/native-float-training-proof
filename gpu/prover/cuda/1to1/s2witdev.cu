// Cast witness {w, code} of a site on the device (lane WITDEV). The host
// reference is v4sites::site_witness and skel::site_codes (oracle only).
// w = x 2^wide_frac, code = the exact cast code at frac f: OCP E4M3 (ties to
// even, zero rule Z1) or PIERRE bf16 (flush below 2^-14, ties away).
// No table read, no branch on a value, no address from a value (R-SC1, R-SC5):
// every select is a compare-select; grids come from the public shape (R-SC2).
#include <cuda_runtime.h>
#include <stdint.h>

#include "fasr/gl64.cuh"

namespace s2wd {

constexpr uint32_t THREADS = 256;
constexpr uint32_t MAX_BLOCKS = 4096;
constexpr uint64_t LIM62 = 1ull << 62;
constexpr uint64_t MAX_A = 14ull << 15;  // 448 x 2^10

constexpr uint32_t E_NONCANON = 1u;  // an input word >= p
constexpr uint32_t E_RANGE = 2u;     // |w| >= 2^62: in no fiber
constexpr uint32_t E_NONSAT = 4u;    // |w| > 448 2^f at a non-saturable kind
constexpr uint32_t E_FIBER = 8u;     // fp8: w outside the fiber of its code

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

// OCP E4M3 code of the signed integer image x (|x| < 2^62) at frac f in
// [10, 53], and whether x lies in the non-saturable fiber of that code.
__device__ __forceinline__ uint32_t fp8_cell(int64_t x, uint32_t f, bool* in_fiber) {
  const uint32_t s10 = f - 10;
  const uint64_t ng = msk(x < 0);
  const uint64_t m = ((uint64_t)x ^ ng) - ng;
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
  const uint64_t nz = msk(mg != 0);
  const uint64_t lo_a = nz & ((a_of(mg - (uint32_t)(mg != 0)) + a_of(mg)) >> 1);
  const uint64_t hi_a = (a_of(mg) + a_of(mg + 1)) >> 1;
  const uint64_t odd = mg & 1u;
  const uint64_t lo_p = (lo_a << s10) + (nz & odd);
  const uint64_t hi_top = MAX_A << s10;
  const uint64_t top = msk(mg == 126);
  const uint64_t hi_p = (top & hi_top) | (~top & ((hi_a << s10) - odd));
  const int64_t lo = (int64_t)((ng & (0 - hi_p)) | (~ng & lo_p));
  const int64_t hi = (int64_t)((ng & (0 - lo_p - (uint64_t)(mg == 0))) | (~ng & hi_p));
  *in_fiber = (lo <= x) & (x <= hi);
  return ((uint32_t)ng & 0x80u) | mg;
}

// PIERRE bf16 code of the signed integer image of magnitude a < 2^62 and sign
// neg at frac f in [10, 53]: flush to +0 below 2^-14, else nearest, ties away.
__device__ __forceinline__ uint32_t bf16_cell(uint64_t a, bool neg, uint32_t f) {
  const uint64_t big = msk(f >= 14);
  const uint64_t mf = big & ((1ull << (f - 14 + (f < 14 ? 14 : 0))) - 1);
  const bool flush = a <= mf;
  const uint32_t hb = 63u - clz64(a | 1);
  const uint32_t rsh = hb >= 7 ? hb - 7 : 0;
  const uint32_t lsh = hb < 7 ? 7 - hb : 0;
  uint64_t sig = (a >> rsh) << lsh;
  const uint64_t rem = a & ((1ull << rsh) - 1);
  const uint64_t half = (1ull << rsh) >> 1;
  sig += (uint64_t)((rsh > 0) & (rem >= half));
  const bool carry = sig == 256;
  sig = carry ? 128 : sig;
  const uint32_t e = (uint32_t)((int32_t)hb - (int32_t)f + 127) + (uint32_t)carry;
  const uint32_t code = (e << 7) | (uint32_t)(sig - 128) | (neg ? 0x8000u : 0u);
  return flush ? 0u : code;
}

constexpr int TY_FP8 = 1, TY_BF16 = 2;

__global__ void k_site(int ty, const uint64_t* x, uint64_t n, uint64_t scale, uint32_t f, int nonsat,
                       uint64_t tmax, const uint16_t* port, uint64_t* w, uint32_t* code, uint32_t* err) {
  uint32_t bits = 0, bad = 0;
  const uint64_t half_p = (fasr::GL_P - 1) / 2;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t xv = x[i];
    const bool nc = xv >= fasr::GL_P;
    xv = nc ? 0 : xv;
    const uint64_t wv = fasr::gl_mul(xv, scale);
    const bool neg = wv > half_p;
    uint64_t a = neg ? fasr::GL_P - wv : wv;
    const bool rng = a >= LIM62;
    a = rng ? 0 : a;
    bool fib = true;
    uint32_t c;
    if (ty == TY_FP8) {
      const int64_t v = neg ? -(int64_t)a : (int64_t)a;
      c = fp8_cell(v, f, &fib);
    } else {
      c = bf16_cell(a, neg, f);
    }
    bits |= (nc ? E_NONCANON : 0u) | (rng ? E_RANGE : 0u) | ((nonsat && a > tmax) ? E_NONSAT : 0u) |
            (fib ? 0u : E_FIBER);
    w[i] = wv;
    code[i] = c;
    if (port) {
      const uint32_t p = port[i];
      const uint32_t zm = ty == TY_FP8 ? 0x7Fu : 0x7FFFu;
      const bool same = (p == c) | (((p & zm) == 0) & ((c & zm) == 0));
      bad += same ? 0u : 1u;
    }
  }
  atomicOr(&err[0], bits);
  atomicAdd(&err[1], bad);
}

// Signed cells of w = x 2^wide_frac (two's complement words, |w| < 2^62): the
// B1 input. A value outside the range sets E_RANGE and writes 0.
__global__ void k_cells(const uint64_t* x, uint64_t n, uint64_t scale, uint64_t* out, uint32_t* err) {
  uint32_t bits = 0;
  const uint64_t half_p = (fasr::GL_P - 1) / 2;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t xv = x[i];
    const bool nc = xv >= fasr::GL_P;
    xv = nc ? 0 : xv;
    const uint64_t wv = fasr::gl_mul(xv, scale);
    const bool neg = wv > half_p;
    uint64_t a = neg ? fasr::GL_P - wv : wv;
    const bool rng = a >= LIM62;
    a = rng ? 0 : a;
    out[i] = neg ? (uint64_t)0 - a : a;
    bits |= (nc ? E_NONCANON : 0u) | (rng ? E_RANGE : 0u);
  }
  atomicOr(&err[0], bits);
}


// B1 operand check (a named check): the code of every cell at its block frac,
// its table value VAL = +-a(mag) 2^(f_b - 10), VAL 2^-F against the port's h_op
// word. No table read at a secret index: the value is arithmetic in the code.
__global__ void k_b1_operand(const uint64_t* cells, const uint32_t* fb, uint32_t ncl, uint64_t n, uint32_t f_lo,
                             const uint64_t* hop, uint64_t inv_f, uint32_t* count) {
  uint32_t bad = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t f = fb[i >> ncl];
    bool fib;
    const uint32_t code = fp8_cell((int64_t)cells[i], f, &fib);
    const uint32_t mg = code & 127u;
    const uint64_t mag = a_of(mg) << (f - 10);
    const uint64_t nz = msk(mag != 0);
    const bool neg = (code & 128u) != 0;
    const uint64_t vf = nz & (neg ? fasr::GL_P - mag : mag);
    const uint64_t got = fasr::gl_mul(vf, inv_f);
    bad += (got == hop[i]) ? 0u : 1u;
    bad += (f < f_lo) ? 1u : 0u;
  }
  atomicAdd(count, bad);
}

static uint32_t grid_for(uint64_t n) {
  uint64_t b = (n + THREADS - 1) / THREADS;
  if (b < 1) b = 1;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

}  // namespace s2wd

// err[0] error bits (ORed), err[1] port mismatches (added); the caller zeroes
// both. tmax: the non-saturable bound T on |w| (448 << f, or T_cap for a capped
// V table). port: null, or n u16 codes of the port's output (fp8 in the low byte).
// rc: -10 stream, -11 params, -12 null.
extern "C" int zkml_1to1_s2witdev_site(int ty, const uint64_t* x, uint64_t n, uint64_t scale, uint32_t f,
                                       int nonsat, uint64_t tmax, const uint16_t* port, uint64_t* w,
                                       uint32_t* code, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if ((ty != s2wd::TY_FP8 && ty != s2wd::TY_BF16) || n == 0 || f < 10 || f > 53 || scale == 0 ||
      scale >= fasr::GL_P)
    return -11;
  if (!x || !w || !code || !err) return -12;
  s2wd::k_site<<<s2wd::grid_for(n), s2wd::THREADS, 0, (cudaStream_t)st>>>(ty, x, n, scale, f, nonsat, tmax,
                                                                          port, w, code, err);
  return (int)cudaGetLastError();
}

// out: n signed words; err[0] ORed bits (the caller zeroes it).
extern "C" int zkml_1to1_s2witdev_cells(const uint64_t* x, uint64_t n, uint64_t scale, uint64_t* out,
                                        uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n == 0 || scale == 0 || scale >= fasr::GL_P) return -11;
  if (!x || !out || !err) return -12;
  s2wd::k_cells<<<s2wd::grid_for(n), s2wd::THREADS, 0, (cudaStream_t)st>>>(x, n, scale, out, err);
  return (int)cudaGetLastError();
}

// count: 1 u32 the caller zeroes. fb: one block frac per 2^ncl cells.
extern "C" int zkml_1to1_s2witdev_b1_operand(const uint64_t* cells, const uint32_t* fb, uint32_t ncl, uint64_t n,
                                             uint32_t f_lo, const uint64_t* hop, uint64_t inv_f, uint32_t* count,
                                             void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (n == 0 || ncl > 40 || f_lo < 10 || f_lo > 53 || inv_f == 0 || inv_f >= fasr::GL_P) return -11;
  if (!cells || !fb || !hop || !count) return -12;
  s2wd::k_b1_operand<<<s2wd::grid_for(n), s2wd::THREADS, 0, (cudaStream_t)st>>>(cells, fb, ncl, n, f_lo, hop, inv_f,
                                                                                count);
  return (int)cudaGetLastError();
}
