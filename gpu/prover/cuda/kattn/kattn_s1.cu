// K-ATTN s1: exact E4M3 scores by INT8 mma.sync, row max, exp witness.
#include <cuda_runtime.h>
#include <stdint.h>

namespace kattn {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ull;
constexpr int TM = 64;        // query rows per CTA
constexpr int TN = 64;        // key columns per step
constexpr int KD = 64;        // head dim
constexpr int NPL = 3;        // balanced base-256 digit planes
constexpr int THREADS = 128;  // 4 warps x 16 rows
constexpr int RSB = 96;       // SMEM row stride in bytes (LDS.64 without conflicts)
constexpr int NFH = 4;        // n-fragments (8 columns each) per half step
constexpr uint32_t MAXB = 8;
constexpr uint32_t TJ_MAX = 8 * 256;

constexpr uint32_t E_NAN = 1u;    // code 0x7F or 0xFF
constexpr uint32_t E_RANGE = 2u;  // |score| >= 2^(span-1)
constexpr uint32_t E_SPAN = 4u;   // u outside [0, 2^(lb+hb))
constexpr uint32_t E_NOATT = 8u;  // no first attained position, or pass 2 disagrees
constexpr uint32_t E_DENOM = 16u; // D_b >= p

struct Cover {
  uint32_t ns, nb;
  uint32_t nr[MAXB], nc[MAXB], row_lo[MAXB];
  uint64_t soff[MAXB];  // stack offset, 4 * 2^n_b words per block
  uint64_t eoff[MAXB];  // element offset, 2^n_b per block
  uint64_t n_stack, n_elems;
};

struct Cfg {
  uint32_t lb, hb, span, db, steps, out;
};

struct alignas(16) Smem {
  int8_t k[NPL][TN][RSB];
  int8_t q[NPL][TM][RSB];
  uint32_t tj[TJ_MAX];
  int64_t smax[TM];
  uint32_t argf[TM];
};

__host__ __device__ inline uint64_t to_field(int64_t v) {
  return v >= 0 ? uint64_t(v) : GL_P - (uint64_t(0) - uint64_t(v));
}

__device__ __forceinline__ int64_t centred(uint64_t v) {
  return v <= (GL_P - 1) / 2 ? int64_t(v) : -int64_t(GL_P - v);
}

__device__ __forceinline__ uint32_t block_of_row(const Cover& cv, uint32_t i) {
  uint32_t b = 0;
  for (uint32_t k = 0; k < cv.nb; k++) {
    bool in = cv.row_lo[k] <= i && i - cv.row_lo[k] < (1u << cv.nr[k]);
    b = in ? k : b;
  }
  return b;
}

// v = code value x 2^9, an integer in [-229376, 229376]; NaN codes give 0.
__device__ __forceinline__ int32_t e4m3_x512(uint32_t c, uint32_t& nan) {
  uint32_t e = (c >> 3) & 15u, m = c & 7u;
  uint32_t sh = e - (e != 0u);
  int32_t mag = e ? int32_t((8u | m) << sh) : int32_t(m);
  bool isnan = (c & 0x7Fu) == 0x7Fu;
  nan |= isnan ? 1u : 0u;
  int32_t v = (c & 0x80u) ? -mag : mag;
  return isnan ? 0 : v;
}

// codes [mat][row][KD] -> planes [mat][NPL][rows_pad][KD]; pad rows are 0.
__global__ void k_decode(const uint8_t* codes, uint32_t mats, uint32_t rows, uint32_t rows_pad,
                         int8_t* planes, uint32_t* err) {
  const uint64_t per = uint64_t(rows_pad) * KD;
  const uint64_t n = uint64_t(mats) * per;
  uint32_t nan = 0;
  for (uint64_t x = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t mt = x / per, rem = x % per, row = rem / KD;
    int32_t v = 0;
    if (row < rows) v = e4m3_x512(codes[mt * uint64_t(rows) * KD + rem], nan);
    int32_t d0 = ((v + 128) & 255) - 128;
    int32_t v1 = (v - d0) >> 8;
    int32_t d1 = ((v1 + 128) & 255) - 128;
    int32_t d2 = (v1 - d1) >> 8;
    int8_t* base = planes + mt * NPL * per + rem;
    base[0] = int8_t(d0);
    base[per] = int8_t(d1);
    base[2 * per] = int8_t(d2);
  }
  if (nan) atomicOr(err, E_NAN);
}

__device__ __forceinline__ void mma_s8(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                       uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  __trap();  // m16n8k32 needs sm_80 or later
#endif
}

// 64 rows x KD of 3 planes, global row stride KD, SMEM row stride RSB.
__device__ __forceinline__ void load_tile(int8_t (*dst)[TN][RSB], const int8_t* src, uint64_t per) {
  for (int ch = threadIdx.x; ch < NPL * TN * (KD / 16); ch += THREADS) {
    int p = ch / (TN * (KD / 16)), rem = ch % (TN * (KD / 16));
    int row = rem / (KD / 16), c16 = rem % (KD / 16);
    uint4 v = *reinterpret_cast<const uint4*>(src + p * per + uint64_t(row) * KD + c16 * 16);
    *reinterpret_cast<uint4*>(&dst[p][row][c16 * 16]) = v;
  }
}

// MMA k 4t+j -> d 32ks+8t+j, 16+4t+j -> d 32ks+8t+4+j, same map for A and B.
__device__ __forceinline__ void load_a(const Smem& sm, uint32_t (&a)[NPL][2][4]) {
  const int w = threadIdx.x >> 5, gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
#pragma unroll
  for (int p = 0; p < NPL; p++) {
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int8_t* r0 = &sm.q[p][16 * w + gid][32 * ks + 8 * tig];
      const int8_t* r1 = &sm.q[p][16 * w + gid + 8][32 * ks + 8 * tig];
      uint2 x0 = *reinterpret_cast<const uint2*>(r0);
      uint2 x1 = *reinterpret_cast<const uint2*>(r1);
      a[p][ks][0] = x0.x;
      a[p][ks][1] = x1.x;
      a[p][ks][2] = x0.y;
      a[p][ks][3] = x1.y;
    }
  }
}

// Group g sums digit pairs (i, g-i): |G| <= 3 x 64 x 2^14 < 2^22 in int32.
__device__ __forceinline__ void tile_scores(const Smem& sm, const uint32_t (&a)[NPL][2][4], int nf0,
                                            int64_t (&sc)[NFH][4]) {
  const int gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
#pragma unroll
  for (int nf = 0; nf < NFH; nf++)
#pragma unroll
    for (int r = 0; r < 4; r++) sc[nf][r] = 0;
#pragma unroll
  for (int g = 0; g < 2 * NPL - 1; g++) {
    int32_t acc[NFH][4];
#pragma unroll
    for (int nf = 0; nf < NFH; nf++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc[nf][r] = 0;
#pragma unroll
    for (int i = 0; i < NPL; i++) {
      const int j = g - i;
      if (j < 0 || j >= NPL) continue;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
#pragma unroll
        for (int nf = 0; nf < NFH; nf++) {
          uint2 b = *reinterpret_cast<const uint2*>(&sm.k[j][(nf0 + nf) * 8 + gid][32 * ks + 8 * tig]);
          mma_s8(acc[nf], a[i][ks], b.x, b.y);
        }
      }
    }
#pragma unroll
    for (int nf = 0; nf < NFH; nf++)
#pragma unroll
      for (int r = 0; r < 4; r++) sc[nf][r] += int64_t(acc[nf][r]) << (8 * g);
  }
}

__device__ __forceinline__ bool out_of_range(int64_t s, uint32_t span) {
  const int64_t lim = int64_t(1) << (span - 1);
  return s <= -lim || s >= lim;
}

// TabExp[lo] by the R-h chain from the SMEM digit tables (steps x 2^db words).
__device__ __forceinline__ uint64_t tabexp(const uint32_t* tj, const Cfg& cf, uint64_t lo) {
  const uint32_t dm = (1u << cf.db) - 1u;
  uint64_t acc = tj[uint32_t(lo) & dm];
  for (uint32_t j = 1; j < cf.steps; j++) {
    uint32_t d = uint32_t(lo >> (cf.db * j)) & dm;
    acc = (acc * uint64_t(tj[(j << cf.db) + d])) >> cf.out;
  }
  return acc;
}

// TabExp[lo] by the R-h chain in u32; acc <= 2^out < 2^32 at every step.
__device__ __forceinline__ uint32_t tabexp_u32(const uint32_t* tj, const Cfg& cf, uint32_t lo) {
  const uint32_t dm = (1u << cf.db) - 1u;
  uint32_t acc = tj[lo & dm];
  for (uint32_t j = 1; j < cf.steps; j++) {
    const uint32_t d = (lo >> (cf.db * j)) & dm;
    acc = uint32_t((uint64_t(acc) * tj[(j << cf.db) + d]) >> cf.out);
  }
  return acc;
}

// Production config as constants; digit 3 of lo < 2^25 is 0 or 1: a select.
__device__ __forceinline__ uint32_t tabexp_prod(const uint32_t* tj, uint32_t lo, uint32_t t30, uint32_t t31) {
  uint32_t acc = tj[lo & 255u];
  acc = uint32_t((uint64_t(acc) * tj[256u + ((lo >> 8) & 255u)]) >> 20);
  acc = uint32_t((uint64_t(acc) * tj[512u + ((lo >> 16) & 255u)]) >> 20);
  return uint32_t((uint64_t(acc) * ((lo >> 24) ? t31 : t30)) >> 20);
}

struct CellOut {
  uint64_t lo, hi, a, e;
  uint32_t att, flags, found;
};

template <bool PROD = false>
__device__ __forceinline__ CellOut cell(int64_t s, int64_t sm, uint32_t af, uint32_t i, uint32_t c,
                                        const Cfg& cf, const uint32_t* tj, uint32_t t30 = 0, uint32_t t31 = 0) {
  CellOut o;
  const bool mm = c > i;
  const int64_t u = sm - s + (mm ? (int64_t(1) << cf.span) : 0);
  o.flags = out_of_range(s, cf.span) ? E_RANGE : 0u;
  o.flags |= (u < 0 || (uint64_t(u) >> (cf.lb + cf.hb)) != 0) ? E_SPAN : 0u;
  const uint64_t uu = uint64_t(u);
  o.lo = uu & ((uint64_t(1) << cf.lb) - 1);
  o.hi = uu >> cf.lb;
  o.a = PROD ? tabexp_prod(tj, uint32_t(o.lo), t30, t31) : tabexp(tj, cf, o.lo);
  o.e = (!mm && o.hi == 0) ? o.a : 0;
  const bool hit = !mm && u == 0;
  o.att = c == af ? 1u : 0u;
  o.found = (c == af && hit) ? 1u : 0u;
  // The first attained position must be pass 1's argfirst.
  o.flags |= ((c == af && !hit) || (c < af && hit)) ? E_NOATT : 0u;
  return o;
}

// Pass 1: smax = max over j <= i, argf = the first such j.
__global__ void __launch_bounds__(THREADS) k_pass1(Cover cv, Cfg cf, uint32_t H, uint32_t KV,
                                                   const int8_t* qpl, const int8_t* kpl,
                                                   uint32_t rows_pad, uint64_t* smax_col,
                                                   uint32_t* argf, uint32_t* err) {
  __shared__ Smem sm;
  const uint32_t S = 1u << cv.ns, T = rows_pad / TM;
  const uint32_t tt = T - 1 - blockIdx.x, h = blockIdx.y, g = h / (H / KV);
  const uint64_t per = uint64_t(rows_pad) * KD;
  const int8_t* qh = qpl + uint64_t(h) * NPL * per + uint64_t(tt) * TM * KD;
  const int8_t* kg = kpl + uint64_t(g) * NPL * per;
  const int w = threadIdx.x >> 5, gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
  load_tile(sm.q, qh, per);
  __syncthreads();
  uint32_t a[NPL][2][4];
  load_a(sm, a);
  const uint32_t i0 = tt * TM + 16 * w + gid, rows[2] = {i0, i0 + 8};
  int64_t best[2] = {INT64_MIN, INT64_MIN};
  uint32_t bidx[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
  uint32_t flags = 0;
  for (uint32_t ct = 0; ct <= tt; ct++) {
    __syncthreads();
    load_tile(sm.k, kg + uint64_t(ct) * TN * KD, per);
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; half++) {
      int64_t sc[NFH][4];
      tile_scores(sm, a, half * NFH, sc);
#pragma unroll
      for (int nf = 0; nf < NFH; nf++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const uint32_t i = rows[r >> 1];
          const uint32_t c = ct * TN + (half * NFH + nf) * 8 + 2 * tig + (r & 1);
          const int64_t s = sc[nf][r];
          const bool live = i < S && c < S;
          flags |= (live && out_of_range(s, cf.span)) ? E_RANGE : 0u;
          const bool take = live && c <= i && s > best[r >> 1];
          best[r >> 1] = take ? s : best[r >> 1];
          bidx[r >> 1] = take ? c : bidx[r >> 1];
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
      int64_t ob = __shfl_xor_sync(0xFFFFFFFFu, best[k], x);
      uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bidx[k], x);
      bool take = ob > best[k] || (ob == best[k] && oi < bidx[k]);
      best[k] = take ? ob : best[k];
      bidx[k] = take ? oi : bidx[k];
    }
    const uint32_t i = rows[k];
    if (tig == 0 && i < S) {
      smax_col[uint64_t(i) + (uint64_t(h) << cv.ns)] = to_field(best[k]);
      argf[(uint64_t(h) << cv.ns) + i] = bidx[k];
    }
  }
  if (flags) atomicOr(err, flags);
}

// Pass 2: recompute block cells; write lo, hi, att, A (optional) and D_b.
// PROD: the production chain; PK: the packed word (stacks then optional).
template <bool PROD, bool PK>
__global__ void __launch_bounds__(THREADS) k_pass2(Cover cv, Cfg cf, uint32_t H, uint32_t KV,
                                                   const int8_t* qpl, const int8_t* kpl,
                                                   uint32_t rows_pad, const uint32_t* tj,
                                                   const uint64_t* smax_col, const uint32_t* argf,
                                                   uint64_t* stacks, uint64_t* acol,
                                                   uint64_t* packed, uint64_t* denoms, uint32_t* err) {
  __shared__ Smem sm;
  const uint32_t S = 1u << cv.ns, T = rows_pad / TM;
  const uint32_t tt = T - 1 - blockIdx.x, h = blockIdx.y, g = h / (H / KV);
  const uint64_t per = uint64_t(rows_pad) * KD;
  const int8_t* qh = qpl + uint64_t(h) * NPL * per + uint64_t(tt) * TM * KD;
  const int8_t* kg = kpl + uint64_t(g) * NPL * per;
  const int w = threadIdx.x >> 5, gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
  for (uint32_t x = threadIdx.x; x < (cf.steps << cf.db); x += THREADS) sm.tj[x] = tj[x];
  for (uint32_t r = threadIdx.x; r < TM; r += THREADS) {
    uint32_t i = tt * TM + r;
    sm.smax[r] = i < S ? centred(smax_col[uint64_t(i) + (uint64_t(h) << cv.ns)]) : 0;
    sm.argf[r] = i < S ? argf[(uint64_t(h) << cv.ns) + i] : 0xFFFFFFFFu;
  }
  load_tile(sm.q, qh, per);
  __syncthreads();
  uint32_t a[NPL][2][4];
  load_a(sm, a);
  const uint32_t t30 = sm.tj[768], t31 = sm.tj[769];
  uint64_t* hst = stacks ? stacks + uint64_t(h) * cv.n_stack : nullptr;
  uint64_t* hac = acol ? acol + uint64_t(h) * cv.n_elems : nullptr;
  uint64_t* hpk = PK ? packed + uint64_t(h) * cv.n_elems : nullptr;
  uint32_t rows[2], ext[2], af[2];
  uint64_t xb[2], nb[2], so[2], eo[2], dsum[2] = {0, 0};
  int64_t smv[2];
  uint32_t fnd[2] = {0, 0}, flags = 0;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const uint32_t lr = 16 * w + gid + 8 * k, i = tt * TM + lr;
    rows[k] = i;
    const uint32_t b = block_of_row(cv, i < S ? i : S - 1);
    ext[k] = i < S ? (1u << cv.nc[b]) : 0u;
    xb[k] = uint64_t(i - cv.row_lo[b]) << cv.nc[b];
    nb[k] = uint64_t(1) << (cv.nr[b] + cv.nc[b]);
    so[k] = cv.soff[b];
    eo[k] = cv.eoff[b];
    smv[k] = sm.smax[lr];
    af[k] = sm.argf[lr];
  }
  // Columns of the widest row of this tile (the last live row).
  const uint32_t last = (tt * TM + TM - 1) < S ? tt * TM + TM - 1 : S - 1;
  const uint32_t ncols = 1u << cv.nc[block_of_row(cv, last)];
  const uint32_t nct = (ncols + TN - 1) / TN;
  for (uint32_t ct = 0; ct < nct; ct++) {
    __syncthreads();
    load_tile(sm.k, kg + uint64_t(ct) * TN * KD, per);
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; half++) {
      int64_t sc[NFH][4];
      tile_scores(sm, a, half * NFH, sc);
#pragma unroll
      for (int nf = 0; nf < NFH; nf++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint32_t c = ct * TN + (half * NFH + nf) * 8 + 2 * tig;
          if (c >= ext[k]) continue;
          const uint32_t i = rows[k];
          CellOut o0 = cell<PROD>(sc[nf][2 * k], smv[k], af[k], i, c, cf, sm.tj, t30, t31);
          CellOut o1 = cell<PROD>(sc[nf][2 * k + 1], smv[k], af[k], i, c + 1, cf, sm.tj, t30, t31);
          flags |= o0.flags | o1.flags;
          fnd[k] |= o0.found | o1.found;
          dsum[k] += o0.e + o1.e;
          const uint64_t x = xb[k] + c;
          if (!PK || hst) {
            uint64_t* base = hst + so[k] + x;
            *reinterpret_cast<ulonglong2*>(base) = make_ulonglong2(o0.lo, o1.lo);
            *reinterpret_cast<ulonglong2*>(base + nb[k]) = make_ulonglong2(o0.hi, o1.hi);
            *reinterpret_cast<ulonglong2*>(base + 2 * nb[k]) = make_ulonglong2(o0.att, o1.att);
          }
          if (hac) *reinterpret_cast<ulonglong2*>(hac + eo[k] + x) = make_ulonglong2(o0.a, o1.a);
          if (PK)
            *reinterpret_cast<ulonglong2*>(hpk + eo[k] + x) =
                make_ulonglong2(o0.lo | (o0.hi << cf.lb) | (uint64_t(o0.att) << 63),
                                o1.lo | (o1.hi << cf.lb) | (uint64_t(o1.att) << 63));
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
      dsum[k] += __shfl_xor_sync(0xFFFFFFFFu, dsum[k], x);
      fnd[k] |= __shfl_xor_sync(0xFFFFFFFFu, fnd[k], x);
    }
    const uint32_t i = rows[k];
    if (tig == 0 && i < S) {
      flags |= fnd[k] ? 0u : E_NOATT;
      flags |= dsum[k] >= GL_P ? E_DENOM : 0u;
      if (denoms) denoms[(uint64_t(h) << cv.ns) + i] = dsum[k] < GL_P ? dsum[k] : 0;
    }
  }
  if (flags) atomicOr(err, flags);
}

// KAT path: S x S integer scores of 1 head in, 1 CTA per row.
__global__ void __launch_bounds__(THREADS) k_kat(Cover cv, Cfg cf, uint32_t h, const int64_t* score,
                                                 const uint32_t* tj, uint64_t* stacks, uint64_t* acol,
                                                 uint64_t* smax_col, uint64_t* denoms, uint32_t* err) {
  __shared__ uint32_t s_tj[TJ_MAX];
  __shared__ int64_t s_best[THREADS];
  __shared__ uint32_t s_idx[THREADS];
  __shared__ uint64_t s_sum[THREADS];
  __shared__ uint32_t s_fnd[THREADS];
  const uint32_t S = 1u << cv.ns, i = blockIdx.x, t = threadIdx.x;
  for (uint32_t x = t; x < (cf.steps << cf.db); x += THREADS) s_tj[x] = tj[x];
  const int64_t* row = score + uint64_t(i) * S;
  uint32_t flags = 0;
  int64_t best = INT64_MIN;
  uint32_t idx = 0xFFFFFFFFu;
  for (uint32_t j = t; j < S; j += THREADS) {
    int64_t s = row[j];
    flags |= out_of_range(s, cf.span) ? E_RANGE : 0u;
    bool take = j <= i && s > best;
    best = take ? s : best;
    idx = take ? j : idx;
  }
  s_best[t] = best;
  s_idx[t] = idx;
  __syncthreads();
  for (uint32_t d = THREADS / 2; d > 0; d >>= 1) {
    if (t < d) {
      bool take = s_best[t + d] > s_best[t] || (s_best[t + d] == s_best[t] && s_idx[t + d] < s_idx[t]);
      s_best[t] = take ? s_best[t + d] : s_best[t];
      s_idx[t] = take ? s_idx[t + d] : s_idx[t];
    }
    __syncthreads();
  }
  const int64_t sm = s_best[0];
  const uint32_t af = s_idx[0];
  const uint32_t b = block_of_row(cv, i), cols = 1u << cv.nc[b];
  const uint64_t n = uint64_t(1) << (cv.nr[b] + cv.nc[b]);
  const uint64_t xb = uint64_t(i - cv.row_lo[b]) << cv.nc[b];
  uint64_t dsum = 0;
  uint32_t fnd = 0;
  for (uint32_t c = t; c < cols; c += THREADS) {
    CellOut o = cell(row[c], sm, af, i, c, cf, s_tj);
    flags |= o.flags;
    fnd |= o.found;
    dsum += o.e;
    uint64_t* base = stacks + cv.soff[b] + xb + c;
    base[0] = o.lo;
    base[n] = o.hi;
    base[2 * n] = o.att;
    if (acol) acol[cv.eoff[b] + xb + c] = o.a;
  }
  s_sum[t] = dsum;
  s_fnd[t] = fnd;
  __syncthreads();
  for (uint32_t d = THREADS / 2; d > 0; d >>= 1) {
    if (t < d) {
      s_sum[t] += s_sum[t + d];
      s_fnd[t] |= s_fnd[t + d];
    }
    __syncthreads();
  }
  if (t == 0) {
    flags |= s_fnd[0] ? 0u : E_NOATT;
    flags |= s_sum[0] >= GL_P ? E_DENOM : 0u;
    smax_col[uint64_t(i) + (uint64_t(h) << cv.ns)] = to_field(sm);
    denoms[(uint64_t(h) << cv.ns) + i] = s_sum[0] < GL_P ? s_sum[0] : 0;
  }
  if (flags) atomicOr(err, flags);
}

// The cover from (nr, nc, row_lo) triples with the 9.7 R-a asserts.
inline bool make_cover(uint32_t ns, const uint32_t* desc, uint32_t nb, Cover* cv) {
  if (ns < 1 || ns > 16 || desc == nullptr || nb < 1 || nb > MAXB) return false;
  cv->ns = ns;
  cv->nb = nb;
  uint64_t next = 0, so = 0, eo = 0;
  for (uint32_t k = 0; k < MAXB; k++) {
    cv->nr[k] = cv->nc[k] = cv->row_lo[k] = 0;
    cv->soff[k] = cv->eoff[k] = 0;
  }
  for (uint32_t k = 0; k < nb; k++) {
    uint32_t nr = desc[3 * k], nc = desc[3 * k + 1], rl = desc[3 * k + 2];
    if (nr > ns || nc > ns || nc < 1 || rl != next || rl % (1u << nr) != 0) return false;
    if (uint64_t(rl) + (uint64_t(1) << nr) > (uint64_t(1) << nc)) return false;
    cv->nr[k] = nr;
    cv->nc[k] = nc;
    cv->row_lo[k] = rl;
    cv->soff[k] = so;
    cv->eoff[k] = eo;
    uint64_t n = uint64_t(1) << (nr + nc);
    so += 4 * n;
    eo += n;
    next += uint64_t(1) << nr;
  }
  if (next != (uint64_t(1) << ns)) return false;
  cv->n_stack = so;
  cv->n_elems = eo;
  return true;
}

inline bool make_cfg(uint32_t lb, uint32_t hb, uint32_t span, uint32_t db, uint32_t out, Cfg* cf) {
  if (lb < 1 || lb > 25 || hb < 1 || lb + hb > 62 || span < 2 || span >= lb + hb) return false;
  if (db < 1 || db > 8 || out < 1 || out > 31) return false;
  cf->lb = lb;
  cf->hb = hb;
  cf->span = span;
  cf->db = db;
  cf->steps = (lb + db - 1) / db;
  cf->out = out;
  return (cf->steps << db) <= TJ_MAX;
}

inline bool stream_ok(cudaStream_t st) {
  return st != 0 && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

}  // namespace kattn

// FFI: caller's non-blocking stream; no sync, no alloc.

extern "C" int kattn_s1_smem_bytes(void) { return int(sizeof(kattn::Smem)); }

// codes [mats][rows][64] u8 -> digit planes [mats][3][rows_pad][64] s8.
extern "C" int kattn_s1_decode(const uint8_t* codes, uint32_t mats, uint32_t rows, uint32_t rows_pad,
                               int8_t* planes, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!kattn::stream_ok(st)) return -10;
  if (!codes || !planes || !err) return -12;
  if (mats < 1 || rows < 1 || rows_pad < rows || rows_pad % kattn::TM != 0) return -11;
  kattn::k_decode<<<2048, 256, 0, st>>>(codes, mats, rows, rows_pad, planes, err);
  return (int)cudaGetLastError();
}

extern "C" int kattn_s1_pass1(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb, uint32_t hb,
                              uint32_t span, uint32_t db, uint32_t out, uint32_t heads, uint32_t kv,
                              const int8_t* qpl, const int8_t* kpl, uint32_t rows_pad,
                              uint64_t* smax_col, uint32_t* argf, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!kattn::stream_ok(st)) return -10;
  kattn::Cover cv;
  kattn::Cfg cf;
  if (!kattn::make_cover(ns, desc, nb, &cv) || !kattn::make_cfg(lb, hb, span, db, out, &cf)) return -11;
  if (heads < 1 || kv < 1 || heads % kv != 0 || rows_pad < (1u << ns) || rows_pad % kattn::TM != 0)
    return -11;
  if (!qpl || !kpl || !smax_col || !argf || !err) return -12;
  dim3 grid(rows_pad / kattn::TM, heads);
  kattn::k_pass1<<<grid, kattn::THREADS, 0, st>>>(cv, cf, heads, kv, qpl, kpl, rows_pad, smax_col, argf,
                                                   err);
  return (int)cudaGetLastError();
}

// Slot 3 of each stack is never written: pass a zeroed buffer.
extern "C" int kattn_s1_pass2(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb, uint32_t hb,
                              uint32_t span, uint32_t db, uint32_t out, uint32_t heads, uint32_t kv,
                              const int8_t* qpl, const int8_t* kpl, uint32_t rows_pad,
                              const uint32_t* tj, const uint64_t* smax_col, const uint32_t* argf,
                              uint64_t* stacks, uint64_t* acol, uint64_t* denoms, uint32_t* err,
                              cudaStream_t st) {
  (void)cudaGetLastError();
  if (!kattn::stream_ok(st)) return -10;
  kattn::Cover cv;
  kattn::Cfg cf;
  if (!kattn::make_cover(ns, desc, nb, &cv) || !kattn::make_cfg(lb, hb, span, db, out, &cf)) return -11;
  if (heads < 1 || kv < 1 || heads % kv != 0 || rows_pad < (1u << ns) || rows_pad % kattn::TM != 0)
    return -11;
  if (!qpl || !kpl || !tj || !smax_col || !argf || !stacks || !denoms || !err) return -12;
  dim3 grid(rows_pad / kattn::TM, heads);
  kattn::k_pass2<false, false><<<grid, kattn::THREADS, 0, st>>>(cv, cf, heads, kv, qpl, kpl, rows_pad, tj,
                                                                 smax_col, argf, stacks, acol, nullptr, denoms, err);
  return (int)cudaGetLastError();
}

// KAT path for head h: score [S][S] int64 in, pass 2 outputs.
extern "C" int kattn_s1_kat_head(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb,
                                 uint32_t hb, uint32_t span, uint32_t db, uint32_t out, uint32_t h,
                                 const int64_t* score, const uint32_t* tj, uint64_t* stacks,
                                 uint64_t* acol, uint64_t* smax_col, uint64_t* denoms, uint32_t* err,
                                 cudaStream_t st) {
  (void)cudaGetLastError();
  if (!kattn::stream_ok(st)) return -10;
  kattn::Cover cv;
  kattn::Cfg cf;
  if (!kattn::make_cover(ns, desc, nb, &cv) || !kattn::make_cfg(lb, hb, span, db, out, &cf)) return -11;
  if (!score || !tj || !stacks || !smax_col || !denoms || !err) return -12;
  kattn::k_kat<<<1u << ns, kattn::THREADS, 0, st>>>(cv, cf, h, score, tj, stacks, acol, smax_col, denoms,
                                                     err);
  return (int)cudaGetLastError();
}
