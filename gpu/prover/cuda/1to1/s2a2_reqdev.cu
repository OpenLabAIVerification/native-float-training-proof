// Production requant witness (form H, spec 1.7.1) from the i128 numerators,
// on the engine stream: the 8 columns, and the row-D columns (the M_R counts use s2p2_mr_hist).
// The element kernel is the s2a2 twin's arithmetic with the 6th column z.
#include <cuda_runtime.h>
#include <stdint.h>

namespace s2rd {

constexpr uint64_t P = 0xFFFFFFFF00000001ull;
constexpr uint64_t HALF = (P - 1) / 2;
constexpr uint64_t EPS = 0xFFFFFFFFull;

// Columns: sigma, m_lo, m_hi, A'_lo, B'_lo, z, A'_hi, B'_hi.
constexpr int N_COLS = 8;
constexpr uint32_t E_ZWIDE = 1u;   // |z| > (p-1)/2 or a shift of 128 or more
constexpr uint32_t E_DENOM = 2u;   // a row with D outside [1, 2^dmb]
constexpr uint32_t E_QWIDE = 4u;   // m >= 2^qb

constexpr int TPB = 256;
constexpr int MAX_BLOCKS = 4096;

// T-SC1 launch-log ids (< M_PUSH_ACC = 100 in s2ak3_e3.cu).
constexpr uint32_t K_ROWS = 40;
constexpr uint32_t K_WITNESS = 41;
constexpr uint32_t K_DCOLS = 42;
constexpr uint32_t K_WITNESS_AV = 43;

struct Cols {
  uint64_t* c[N_COLS];
};

__device__ __forceinline__ uint64_t sel(uint64_t c, uint64_t a, uint64_t b) {
  uint64_t m = 0ull - c;
  return (a & m) | (b & ~m);
}

// Constant-flow Goldilocks product (selects only, 0 branches, canonical inputs < P).
__device__ __forceinline__ uint64_t gl_mul_cf(uint64_t a, uint64_t b) {
  uint64_t lo = a * b;
  uint64_t hi = __umul64hi(a, b);
  uint64_t hi_hi = hi >> 32;
  uint64_t hi_lo = hi & EPS;
  uint64_t t0 = lo - hi_hi;
  t0 = sel(uint64_t(lo < hi_hi), t0 - EPS, t0);
  uint64_t t1 = hi_lo * EPS;
  uint64_t r = t0 + t1;
  r = sel(uint64_t(r < t0), r + EPS, r);
  return sel(uint64_t(r >= P), r - P, r);
}

// Exact floor((2^64 - 1) / ds) for ds >= 1 using selects and fixed shifts only (0 varlat).
__device__ __forceinline__ uint64_t rcp64_cf(uint64_t ds) {
  uint64_t rem = 0, q = 0;
#pragma unroll 1
  for (int bit = 0; bit < 64; ++bit) {
    uint64_t carry = rem >> 63;
    uint64_t r2 = (rem << 1) | 1ull;
    uint64_t ge = carry | uint64_t(r2 >= ds);
    rem = sel(ge, r2 - ds, r2);
    q = (q << 1) | ge;
  }
  return q;
}

__device__ __forceinline__ uint32_t warp_or(uint32_t v) {
  for (int k = 16; k > 0; k >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, k);
  return v;
}

inline int blocks_for(uint64_t n) {
  uint64_t b = (n + TPB - 1) / TPB;
  if (b < 1) b = 1;
  if (b > MAX_BLOCKS) b = MAX_BLOCKS;
  return int(b);
}

inline bool stream_ok(cudaStream_t st) {
  return st != NULL && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

// Public row constants (D, (D-1)/2, D/2, floor((2^64-1)/D)) and the D screen.
__global__ void k_rows(const uint64_t* __restrict__ d, uint64_t rows, uint32_t dmb,
                       uint64_t* __restrict__ rw, uint32_t* __restrict__ err) {
  uint32_t bad = 0;
  const uint64_t max_d = uint64_t(1) << dmb;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride) {
    uint64_t dv = d[r];
    uint64_t ok = (dv >= 1 && dv <= max_d) ? 1ull : 0ull;
    bad |= uint32_t(ok ^ 1ull) * E_DENOM;
    uint64_t ds = sel(ok, dv, 1ull);
    uint64_t* o = rw + r * 4;
    o[0] = ds;
    o[1] = (ds - 1) >> 1;
    o[2] = ds >> 1;
    o[3] = rcp64_cf(ds);
  }
  uint32_t w = warp_or(bad);
  if ((threadIdx.x & 31) == 0) atomicOr(err, w);
}

// z (secret) goes through selects and fixed arithmetic only; the public row
// index picks the row words.
__global__ void k_witness(const uint64_t* __restrict__ num, uint64_t n, uint32_t col_vars,
                          uint32_t up, uint32_t split, uint32_t qb,
                          const uint64_t* __restrict__ rw, Cols out, uint32_t* __restrict__ err) {
  uint32_t bad = 0;
  const uint64_t lo_mask = (uint64_t(1) << split) - 1;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const uint64_t* row = rw + (i >> col_vars) * 4;
    const uint64_t dv = row[0], h1 = row[1], h2 = row[2], rcp = row[3];
    // z = num << up in 128 bits, wrapping as the host's i128 shift.
    uint64_t l = num[2 * i], h = num[2 * i + 1];
    uint64_t zl, zh;
    if (up == 0) {
      zl = l;
      zh = h;
    } else if (up < 64) {
      zl = l << up;
      zh = (h << up) | (l >> (64 - up));
    } else {
      zl = 0;
      zh = l << (up - 64);
    }
    uint64_t neg = zh >> 63;
    // |z| as 128 bits.
    uint64_t al = zl ^ (0ull - neg), ah = zh ^ (0ull - neg);
    uint64_t cl = al + neg;
    ah += (cl < al) ? neg : 0ull;
    al = cl;
    uint64_t wide = (ah != 0 || al > HALF) ? 1ull : 0ull;
    bad |= uint32_t(wide) * E_ZWIDE;
    uint64_t a = sel(wide, 0ull, al);
    uint64_t sigma = neg & (wide ^ 1ull);
    // Ties toward zero: m = floor((a + h1) / D); the estimate is low by <= 1.
    uint64_t num2 = a + h1;
    uint64_t m = __umul64hi(num2, rcp);
    uint64_t rem = num2 - m * dv;
    uint64_t f = rem >= dv ? 1ull : 0ull;
    m += f;
    rem -= f * dv;
    f = rem >= dv ? 1ull : 0ull;
    m += f;
    bad |= uint32_t((m >> qb) != 0 ? 1u : 0u) * E_QWIDE;
    uint64_t ap = num2 - m * dv;
    uint64_t bp = h2 + m * dv - a;
    uint64_t z = sel(sigma, P - a, a);
    out.c[0][i] = sigma;
    out.c[1][i] = m & lo_mask;
    out.c[2][i] = m >> split;
    out.c[3][i] = ap & lo_mask;
    out.c[4][i] = bp & lo_mask;
    out.c[5][i] = z;
    out.c[6][i] = ap >> split;
    out.c[7][i] = bp >> split;
  }
  // Every lane-0 issues the OR (0 is a no-op): no branch on the secret flags.
  uint32_t w = warp_or(bad);
  if ((threadIdx.x & 31) == 0) atomicOr(err, w);
}

// Constant-flow requant witness directly from resident Goldilocks `av` (num * 2^-vf mod P).
// Matches a8_decode_kernel (|num| < 2^62) + k_witness bit-for-bit; zero branches on secret av.
__global__ void k_witness_av(const uint64_t* __restrict__ av, uint64_t n, uint64_t scale,
                             uint32_t col_vars, uint32_t up, uint32_t split, uint32_t qb,
                             const uint64_t* __restrict__ rw, Cols out, uint32_t* __restrict__ err) {
  uint32_t bad = 0;
  const uint64_t lo_mask = (uint64_t(1) << split) - 1;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const uint64_t* row = rw + (i >> col_vars) * 4;
    const uint64_t dv = row[0], h1 = row[1], h2 = row[2], rcp = row[3];
    uint64_t xv = av[i];
    uint64_t noncanon = uint64_t(xv >= P);
    xv = sel(noncanon, 0ull, xv);
    uint64_t t = gl_mul_cf(xv, scale);
    uint64_t neg0 = uint64_t(t > HALF);
    uint64_t mag0 = sel(neg0, P - t, t);
    uint64_t out62 = uint64_t(mag0 >= (1ull << 62));
    // Two's complement 128-bit of (neg0 ? -mag0 : +mag0); neg0=1 implies mag0 >= 1.
    uint64_t l = sel(neg0, 0ull - mag0, mag0);
    uint64_t h = sel(neg0, ~0ull, 0ull);
    uint64_t zl, zh;
    if (up == 0) {
      zl = l;
      zh = h;
    } else if (up < 64) {
      zl = l << up;
      zh = (h << up) | (l >> (64 - up));
    } else {
      zl = 0;
      zh = l << (up - 64);
    }
    uint64_t neg = zh >> 63;
    uint64_t al = zl ^ (0ull - neg), ah = zh ^ (0ull - neg);
    uint64_t cl = al + neg;
    ah += (cl < al) ? neg : 0ull;
    al = cl;
    uint64_t wide = uint64_t(ah != 0 || al > HALF || noncanon != 0 || out62 != 0);
    bad |= uint32_t(wide) * E_ZWIDE;
    uint64_t a = sel(wide, 0ull, al);
    uint64_t sigma = neg & (wide ^ 1ull);
    uint64_t num2 = a + h1;
    uint64_t m = __umul64hi(num2, rcp);
    uint64_t rem = num2 - m * dv;
    uint64_t f = rem >= dv ? 1ull : 0ull;
    m += f;
    rem -= f * dv;
    f = rem >= dv ? 1ull : 0ull;
    m += f;
    bad |= uint32_t((m >> qb) != 0 ? 1u : 0u) * E_QWIDE;
    uint64_t ap = num2 - m * dv;
    uint64_t bp = h2 + m * dv - a;
    uint64_t z = sel(sigma, P - a, a);
    out.c[0][i] = sigma;
    out.c[1][i] = m & lo_mask;
    out.c[2][i] = m >> split;
    out.c[3][i] = ap & lo_mask;
    out.c[4][i] = bp & lo_mask;
    out.c[5][i] = z;
    out.c[6][i] = ap >> split;
    out.c[7][i] = bp >> split;
  }
  uint32_t w = warp_or(bad);
  if ((threadIdx.x & 31) == 0) atomicOr(err, w);
}

// D and floor(D/2) per element from the public row words.
__global__ void k_dcols(const uint64_t* __restrict__ d, uint64_t n, uint32_t col_vars,
                        uint64_t* __restrict__ od, uint64_t* __restrict__ odh) {
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    uint64_t dv = d[i >> col_vars];
    od[i] = dv;
    odh[i] = dv >> 1;
  }
}

}  // namespace s2rd

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c);

// Returns 0, a cudaError_t, -10 bad stream, -11 parameters, -12 null.
// Zeroes err, then the row and element passes on st; no sync, no alloc.
extern "C" int zkml_1to1_s2rd_witness(uint32_t dmb, uint32_t qb, uint32_t split, uint32_t n_vars,
                                 uint32_t row_vars, uint32_t up, const uint64_t* d_rows,
                                 const uint64_t* num, uint64_t* rw, uint64_t* const* cols,
                                 uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2rd::stream_ok(st)) return -10;
  if (!(split >= 1 && split < qb && split < dmb && dmb <= 32 && qb <= 62) || up >= 128 ||
      n_vars > 32 || row_vars > n_vars)
    return -11;
  if (!d_rows || !num || !rw || !cols || !err) return -12;
  s2rd::Cols out;
  for (int k = 0; k < s2rd::N_COLS; k++) {
    if (!cols[k]) return -12;
    out.c[k] = cols[k];
  }
  const uint64_t n = uint64_t(1) << n_vars, rows = uint64_t(1) << row_vars;
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return (int)e;
  const int gr = s2rd::blocks_for(rows);
  zkml_1to1_ak3_log_ext(s2rd::K_ROWS, uint64_t(gr), uint32_t(s2rd::TPB), 0);
  s2rd::k_rows<<<gr, s2rd::TPB, 0, st>>>(d_rows, rows, dmb, rw, err);
  e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  const int gn = s2rd::blocks_for(n);
  zkml_1to1_ak3_log_ext(s2rd::K_WITNESS, uint64_t(gn), uint32_t(s2rd::TPB), 0);
  s2rd::k_witness<<<gn, s2rd::TPB, 0, st>>>(num, n, n_vars - row_vars, up, split, qb, rw, out, err);
  return (int)cudaGetLastError();
}

// Direct resident-av witness: caller zeroes `err` (supports batched per-layer err array).
extern "C" int zkml_1to1_s2rd_witness_av(uint32_t dmb, uint32_t qb, uint32_t split, uint32_t n_vars,
                                         uint32_t row_vars, uint64_t scale, uint32_t up,
                                         const uint64_t* d_rows, const uint64_t* av, uint64_t* rw,
                                         uint64_t* const* cols, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2rd::stream_ok(st)) return -10;
  if (!(split >= 1 && split < qb && split < dmb && dmb <= 32 && qb <= 62) || up >= 128 ||
      n_vars > 32 || row_vars > n_vars || scale == 0 || scale >= s2rd::P)
    return -11;
  if (!d_rows || !av || !rw || !cols || !err) return -12;
  s2rd::Cols out;
  for (int k = 0; k < s2rd::N_COLS; k++) {
    if (!cols[k]) return -12;
    out.c[k] = cols[k];
  }
  const uint64_t n = uint64_t(1) << n_vars, rows = uint64_t(1) << row_vars;
  const int gr = s2rd::blocks_for(rows);
  zkml_1to1_ak3_log_ext(s2rd::K_ROWS, uint64_t(gr), uint32_t(s2rd::TPB), 0);
  s2rd::k_rows<<<gr, s2rd::TPB, 0, st>>>(d_rows, rows, dmb, rw, err);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  const int gn = s2rd::blocks_for(n);
  zkml_1to1_ak3_log_ext(s2rd::K_WITNESS_AV, uint64_t(gn), uint32_t(s2rd::TPB), 0);
  s2rd::k_witness_av<<<gn, s2rd::TPB, 0, st>>>(av, n, scale, n_vars - row_vars, up, split, qb, rw, out, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_s2rd_dcols(const uint64_t* d_rows, uint32_t n_vars, uint32_t row_vars,
                               uint64_t* od, uint64_t* odh, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2rd::stream_ok(st)) return -10;
  if (n_vars > 32 || row_vars > n_vars) return -11;
  if (!d_rows || !od || !odh) return -12;
  const uint64_t n = uint64_t(1) << n_vars;
  const int gn = s2rd::blocks_for(n);
  zkml_1to1_ak3_log_ext(s2rd::K_DCOLS, uint64_t(gn), uint32_t(s2rd::TPB), 0);
  s2rd::k_dcols<<<gn, s2rd::TPB, 0, st>>>(d_rows, n, n_vars - row_vars, od, odh);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_s2rd_copy(const uint64_t* s, uint64_t n, uint64_t* d, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2rd::stream_ok(st)) return -10;
  if (!s || !d) return -12;
  return (int)cudaMemcpyAsync(d, s, n * sizeof(uint64_t), cudaMemcpyDeviceToDevice, st);
}
