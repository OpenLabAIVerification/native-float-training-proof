// C2' opening kernels (spec v1.3.2 10.7): GF(p^3) sum-check rounds and folds,
// claim weight tables, the powers combination h, the tail-oracle input rows,
// opened-leaf records from a stored codeword, H1 pad cells and the cell
// transpose. Every value is canonical. Field sums are exact, so any order of
// a reduction gives the reference bytes. The Fiat-Shamir chain is host only.
#ifndef C2P_OPEN_CUH
#define C2P_OPEN_CUH

#include <cstdint>
#include <cstddef>
#include "c2p_leaf.cuh"
#include "../fasr_gen/ext3.cuh"

namespace c2p {

using fasr::ext3;
using fasr::e3_add;
using fasr::e3_sub;
using fasr::e3_mul;
using fasr::e3_scale;
using fasr::e3_zero;
using fasr::e3_one;

// "fasr.c2p.pad.v1\0" as LE u32 words (kind tag of a random cell, H1).
constexpr uint32_t PAD_TAG0 = 0x72736166u, PAD_TAG1 = 0x7032632eu,
                   PAD_TAG2 = 0x6461702eu, PAD_TAG3 = 0x0031762eu;

#if defined(__CUDACC__)

constexpr int RED_THREADS = 256;

// Block sum of 3 ext3 values; thread 0 writes them to out[0..2].
__device__ __forceinline__ void block_sum3(ext3 v0, ext3 v1, ext3 v2, ext3* out) {
  __shared__ ext3 sh[3][RED_THREADS];
  const int t = threadIdx.x;
  sh[0][t] = v0; sh[1][t] = v1; sh[2][t] = v2;
  __syncthreads();
  for (int w = RED_THREADS / 2; w > 0; w >>= 1) {
    if (t < w)
      for (int k = 0; k < 3; k++) sh[k][t] = e3_add(sh[k][t], sh[k][t + w]);
    __syncthreads();
  }
  if (t == 0) { out[0] = sh[0][0]; out[1] = sh[1][0]; out[2] = sh[2][0]; }
}

// Round polynomial of sum_k a[k] b[k] over pairs (2k, 2k + 1): s(0), s(1),
// s(2) with the value at 2 = 2 x1 - x0. Writes 3 values per block.
__global__ void __launch_bounds__(RED_THREADS) k_round(const ext3* a, const ext3* b, size_t npairs, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < npairs; k += (size_t)gridDim.x * blockDim.x) {
    const ext3 a0 = a[2 * k], a1 = a[2 * k + 1], b0 = b[2 * k], b1 = b[2 * k + 1];
    s0 = e3_add(s0, e3_mul(a0, b0));
    s1 = e3_add(s1, e3_mul(a1, b1));
    const ext3 a2 = e3_sub(e3_add(a1, a1), a0), b2 = e3_sub(e3_add(b1, b1), b0);  // PIN_R2
    s2 = e3_add(s2, e3_mul(a2, b2));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// sum_k a[k] b[k] (slot 0 of the 3 per block; the others are 0).
__global__ void __launch_bounds__(RED_THREADS) k_dot(const ext3* a, const ext3* b, size_t n, ext3* part) {
  ext3 s = e3_zero();
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x)
    s = e3_add(s, e3_mul(a[k], b[k]));
  block_sum3(s, e3_zero(), e3_zero(), part + 3 * (size_t)blockIdx.x);
}

// out[k] = a[2k] + r (a[2k + 1] - a[2k]) (fold of the lowest variable).
__global__ void k_fold(const ext3* a, size_t nhalf, ext3 r, ext3* out) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= nhalf) return;
  const ext3 a0 = a[2 * k], a1 = a[2 * k + 1];
  out[k] = e3_add(a0, e3_mul(r, e3_sub(a1, a0)));  // PIN_FOLD
}

__global__ void k_lift(const uint64_t* in, size_t n, ext3* out) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k < n) out[k] = ext3{in[k], 0, 0};
}

// Claim weight into a row-major table (row j = cells j, j + m, ...):
// W[j len + i] += g eq(z, x), cell = off + x = j + m i, x < 2^ls.
__global__ void k_weight_claim(ext3* W, int log_m, size_t len, uint64_t off, int ls, const ext3* z, ext3 g) {
  const size_t x = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (x >> ls) return;
  ext3 acc = g;
  for (int b = 0; b < ls; b++) {
    const ext3 zb = z[b];
    acc = e3_mul(acc, ((x >> b) & 1) ? zb : e3_sub(e3_one(), zb));  // PIN_EQBIT
  }
  const uint64_t cell = off + x;
  const size_t j = cell & ((1ull << log_m) - 1), i = cell >> log_m;
  W[j * len + i] = e3_add(W[j * len + i], acc);
}

// As k_weight_claim, from the eq tables of the low A and the high ls - A
// coordinates (hi carries g): 1 product per cell, same field value.
__global__ void k_weight_claim_t(ext3* W, int log_m, size_t len, uint64_t off, int ls, int A, const ext3* lo,
                                 const ext3* hi) {
  const size_t x = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (x >> ls) return;
  const ext3 acc = e3_mul(lo[x & ((1ull << A) - 1)], hi[x >> A]);  // PIN_WTENS
  const uint64_t cell = off + x;
  const size_t j = cell & ((1ull << log_m) - 1), i = cell >> log_m;
  W[j * len + i] = e3_add(W[j * len + i], acc);
}

// ---- linear-claim term scatter: all terms of 1 opening in 1 launch.
// Terms are aligned sub-cubes, so 2 are nested or disjoint. The host cuts the
// covered cells into segments of constant cover; 1 thread owns 1 cell, sums
// its chain of terms and writes once: no atomics, no race, same field value
// as 1 k_weight_claim launch per term (exact sums).
struct LinWd {  // 1 weight table W[j len + i], cell = j + 2^log_m i
  ext3* W;
  uint64_t len;
  uint32_t log_m, pad;
};
struct LinTermD {  // coef includes the gamma power; z = zpool[zoff .. zoff + ls)
  uint64_t off;
  uint32_t ls, zoff;
  ext3 coef;
};
struct LinSeg {  // cells [cell0, cell0 + ncell) of table widx; chain outer to inner
  uint64_t cell0, ncell;
  uint32_t chain0, nchain, widx, pad;
};
__global__ void __launch_bounds__(256) k_lin_scatter(const LinSeg* segs, const uint64_t* cum, uint32_t nseg,
                                                     const LinTermD* terms, const uint32_t* chain, const LinWd* ws,
                                                     const ext3* zpool, uint64_t total) {
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t g = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; g < total; g += stride) {
    uint32_t lo = 0, hi = nseg;  // last s with cum[s] <= g
    while (hi - lo > 1) {
      const uint32_t mid = (lo + hi) >> 1;
      if (cum[mid] <= g) lo = mid; else hi = mid;
    }
    const LinSeg sg = segs[lo];
    const uint64_t cell = sg.cell0 + (g - cum[lo]);
    ext3 acc = e3_zero();
    for (uint32_t k = 0; k < sg.nchain; k++) {
      const LinTermD t = terms[chain[sg.chain0 + k]];
      const uint64_t x = cell - t.off;
      ext3 e = t.coef;
      for (uint32_t b = 0; b < t.ls; b++) {
        const ext3 zb = zpool[t.zoff + b];
        e = e3_mul(e, ((x >> b) & 1) ? zb : e3_sub(e3_one(), zb));  // PIN_LINEQ
      }
      acc = e3_add(acc, e);  // PIN_LINACC
    }
    const LinWd w = ws[sg.widx];
    const size_t j = cell & ((1ull << w.log_m) - 1), i = cell >> w.log_m;
    w.W[j * w.len + i] = e3_add(w.W[j * w.len + i], acc);  // PIN_LINW
  }
}

// eq table: out[x] = scale prod_b (x_b ? r_b : 1 - r_b), bit 0 first.
__global__ void k_eq(const ext3* r, int nv, ext3 scale, ext3* out) {
  const size_t x = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (x >> nv) return;
  ext3 acc = scale;
  for (int b = 0; b < nv; b++) acc = e3_mul(acc, ((x >> b) & 1) ? r[b] : e3_sub(e3_one(), r[b]));
  out[x] = acc;
}

// h[i << s] += sum_j ap[j] rows[j len + i] (powers row combination).
__global__ void k_hbuild(const uint64_t* rows, int m, size_t len, const ext3* ap, int s, ext3* h) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= len) return;
  ext3 acc = e3_zero();
  for (int j = 0; j < m; j++) acc = e3_add(acc, e3_scale(ap[j], rows[(size_t)j * len + i]));  // PIN_HROW
  h[i << s] = e3_add(h[i << s], acc);
}

// w[i] += sum_k c_k y_k^i over n entries, y_k in GF(p): 1 thread per CH
// consecutive i; y_k^i0 by square and multiply, then 1 product per step.
constexpr int POW_CH = 16;
__global__ void k_addpow_base(ext3* w, size_t n, const uint64_t* y, const ext3* c, int nq) {
  const size_t i0 = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * POW_CH;
  if (i0 >= n) return;
  ext3 acc[POW_CH];
#pragma unroll
  for (int t = 0; t < POW_CH; t++) acc[t] = e3_zero();
  for (int k = 0; k < nq; k++) {
    const uint64_t yk = y[k];
    uint64_t p = fasr::gl_pow(yk, i0);  // PIN_POW0
    const ext3 ck = c[k];
#pragma unroll
    for (int t = 0; t < POW_CH; t++) {
      acc[t] = e3_add(acc[t], e3_scale(ck, p));
      p = fasr::gl_mul(p, yk);
    }
  }
#pragma unroll
  for (int t = 0; t < POW_CH; t++)
    if (i0 + t < n) w[i0 + t] = e3_add(w[i0 + t], acc[t]);
}

// ---- virtual first rounds (large commitments): no GF(p^3) table at 2^31.
// 1 claim at fold level b: u enumerates its free cell bits fb[0 .. nf), the
// other coordinate bits are fixed; its weight is thi[u >> L] tlo[u mod 2^L]
// (the gamma power and the folded factors are in thi).
struct VClaim {
  int nf, L;
  uint8_t fb[64];
  uint64_t fixed, nu;
};
__device__ __forceinline__ uint64_t vcoord(const VClaim& v, uint64_t u) {
  uint64_t c = v.fixed;
  for (int k = 0; k < v.nf; k++) c |= ((u >> k) & 1ull) << v.fb[k];  // PIN_VCOORD
  return c;
}

// 2^b cells folded by r0 (bit 0) and r1 (bit 1) on read, b in {1, 2}.
__device__ __forceinline__ ext3 vfold(const uint64_t* a, int b, ext3 r0, ext3 r1) {
  const ext3 f0 = e3_add(ext3{a[0], 0, 0}, e3_scale(r0, fasr::gl_sub(a[1], a[0])));
  if (b == 1) return f0;
  const ext3 f1 = e3_add(ext3{a[2], 0, 0}, e3_scale(r0, fasr::gl_sub(a[3], a[2])));
  return e3_add(f0, e3_mul(r1, e3_sub(f1, f0)));
}

// Round polynomial of 1 claim on the rows at fold level b (0, 1 or 2; level b
// folds the b lowest message bits by r0, r1 on read). vb: the round bit; e0,
// e1: its weight factor at 0 and 1.
__global__ void __launch_bounds__(RED_THREADS) k_vround(const uint64_t* rows, size_t N, int log_m, int b, ext3 r0,
                                                        ext3 r1, VClaim vc, int vb, ext3 e0, ext3 e1,
                                                        const ext3* thi, const ext3* tlo, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  const uint64_t lm = (1ull << vc.L) - 1, mm = (1ull << log_m) - 1;
  for (uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; u < vc.nu; u += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t c = vcoord(vc, u);
    const uint64_t* row = rows + (c & mm) * N;
    const uint64_t y = c >> (vb + 1);
    const ext3 w = e3_mul(thi[u >> vc.L], tlo[u & lm]);
    const ext3 W0 = e3_mul(w, e0), W1 = e3_mul(w, e1), W2 = e3_sub(e3_add(W1, W1), W0);
    ext3 F0, F1;
    if (b == 0) {
      F0 = ext3{row[2 * y], 0, 0};
      F1 = ext3{row[2 * y + 1], 0, 0};
    } else if (b == 1) {
      const uint64_t a0 = row[4 * y], a1 = row[4 * y + 1], a2 = row[4 * y + 2], a3 = row[4 * y + 3];
      F0 = e3_add(ext3{a0, 0, 0}, e3_scale(r0, fasr::gl_sub(a1, a0)));  // PIN_VF1
      F1 = e3_add(ext3{a2, 0, 0}, e3_scale(r0, fasr::gl_sub(a3, a2)));
    } else {
      F0 = vfold(row + 8 * y, 2, r0, r1);  // PIN_VF2
      F1 = vfold(row + 8 * y + 4, 2, r0, r1);
    }
    const ext3 F2 = e3_sub(e3_add(F1, F1), F0);
    s0 = e3_add(s0, e3_mul(F0, W0));
    s1 = e3_add(s1, e3_mul(F1, W1));
    s2 = e3_add(s2, e3_mul(F2, W2));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// Claim weight at fold level R into W [m][N >> R]: y = coordinate >> (log_m + R).
__global__ void k_vscatter(ext3* W, size_t lenR, int log_m, int R, VClaim vc, const ext3* thi, const ext3* tlo) {
  const uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (u >= vc.nu) return;
  const uint64_t c = vcoord(vc, u);
  const size_t at = (c & ((1ull << log_m) - 1)) * lenR + (c >> (log_m + R));
  W[at] = e3_add(W[at], e3_mul(thi[u >> vc.L], tlo[u & ((1ull << vc.L) - 1)]));  // PIN_VSCAT
}

// ---- batched virtual round: every claim of 1 round in 1 launch.
// u bits [us, us + len) of run r land at coordinate bits cs.. (the free bits
// fb of a claim form at most 4 ascending runs); no per-thread array.
struct VDesc {
  uint64_t fixed, nu;
  int L, vb, nrun, pad;
  uint8_t us[4], len[4], cs[4];
  ext3 e0, e1;
  uint32_t tlo, thi;   // offsets of the 2 weight tables in the table pool
  uint32_t blk0, nb;   // first block and block count of this claim
};
__device__ __forceinline__ uint64_t vcoord_r(const VDesc& v, uint64_t u) {
  uint64_t c = v.fixed;
#pragma unroll
  for (int r = 0; r < 4; r++)
    if (r < v.nrun) c |= ((u >> v.us[r]) & ((1ull << v.len[r]) - 1)) << v.cs[r];  // PIN_VCOORDR
  return c;
}

// Table job: out[x] = scale prod_b (x_b ? z_b : 1 - z_b), x < 2^nv, at pool + out.
struct TJob {
  uint32_t zoff, nv, out, blk0;
  ext3 scale;
};
__global__ void __launch_bounds__(256) k_eq_multi(const TJob* jobs, const uint32_t* bjob, const ext3* zpool, ext3* pool) {
  const TJob j = jobs[bjob[blockIdx.x]];
  const size_t x = (size_t)(blockIdx.x - j.blk0) * 256 + threadIdx.x;
  if (x >> j.nv) return;
  ext3 acc = j.scale;
  for (uint32_t b = 0; b < j.nv; b++) {
    const ext3 zb = zpool[j.zoff + b];
    acc = e3_mul(acc, ((x >> b) & 1) ? zb : e3_sub(e3_one(), zb));  // PIN_EQBITM
  }
  pool[j.out + x] = acc;
}

// W[at] += w with no race between claims of 1 batch: per-limb compare-and-swap
// add mod p. Field sums are exact and commute, so the bytes equal the
// per-claim path (k_vscatter), whatever the order of the adds.
__device__ __forceinline__ void gl_atomic_add(uint64_t* a, uint64_t v) {
  if (v == 0) return;
  unsigned long long* p = reinterpret_cast<unsigned long long*>(a);
  unsigned long long old = *p;
  for (;;) {
    const unsigned long long nw = fasr::gl_add(old, v);
    const unsigned long long prev = atomicCAS(p, old, nw);
    if (prev == old) return;
    old = prev;
  }
}
// Every claim of 1 opening in 1 launch: claim weight at fold level R into
// W [m][N >> R] (as k_vscatter). All indices come from public claims.
__global__ void __launch_bounds__(256) k_vscatter_b(ext3* W, size_t lenR, int log_m, int R, const VDesc* descs,
                                                    const uint32_t* bclaim, const ext3* pool) {
  const VDesc d = descs[bclaim[blockIdx.x]];
  const uint64_t lm = (1ull << d.L) - 1, mm = (1ull << log_m) - 1;
  const uint64_t stride = (uint64_t)d.nb * blockDim.x;
  for (uint64_t u = (uint64_t)(blockIdx.x - d.blk0) * blockDim.x + threadIdx.x; u < d.nu; u += stride) {
    const uint64_t c = vcoord_r(d, u);
    const size_t at = (c & mm) * lenR + (c >> (log_m + R));
    const ext3 w = e3_mul(pool[d.thi + (u >> d.L)], pool[d.tlo + (u & lm)]);  // PIN_VSCATB
    gl_atomic_add(&W[at].c0, w.c0);
    gl_atomic_add(&W[at].c1, w.c1);
    gl_atomic_add(&W[at].c2, w.c2);
  }
}

// A0 = sum F0 w, A1 = sum F1 w per block (w = thi tlo); the round polynomial of
// the claim is e0 A0, e1 A1, (2 e1 - e0)(2 A1 - A0) (k_vround_fin).
__global__ void __launch_bounds__(RED_THREADS) k_vround_b(const uint64_t* rows, size_t N, int log_m, int b, ext3 r0,
                                                          ext3 r1, const VDesc* descs, const uint32_t* bclaim,
                                                          const ext3* pool, ext3* part) {
  const VDesc d = descs[bclaim[blockIdx.x]];
  ext3 a0 = e3_zero(), a1 = e3_zero();
  const uint64_t lm = (1ull << d.L) - 1, mm = (1ull << log_m) - 1;
  const uint64_t stride = (uint64_t)d.nb * blockDim.x;
  for (uint64_t u = (uint64_t)(blockIdx.x - d.blk0) * blockDim.x + threadIdx.x; u < d.nu; u += stride) {
    const uint64_t c = vcoord_r(d, u);
    const uint64_t* row = rows + (c & mm) * N;
    const uint64_t y = c >> (d.vb + 1);
    const ext3 w = e3_mul(pool[d.thi + (u >> d.L)], pool[d.tlo + (u & lm)]);
    if (b == 0) {
      a0 = e3_add(a0, e3_scale(w, row[2 * y]));
      a1 = e3_add(a1, e3_scale(w, row[2 * y + 1]));
    } else {
      ext3 F0, F1;
      if (b == 1) {
        const uint64_t q0 = row[4 * y], q1 = row[4 * y + 1], q2 = row[4 * y + 2], q3 = row[4 * y + 3];
        F0 = e3_add(ext3{q0, 0, 0}, e3_scale(r0, fasr::gl_sub(q1, q0)));  // PIN_VBF1
        F1 = e3_add(ext3{q2, 0, 0}, e3_scale(r0, fasr::gl_sub(q3, q2)));
      } else {
        F0 = vfold(row + 8 * y, 2, r0, r1);  // PIN_VBF2
        F1 = vfold(row + 8 * y + 4, 2, r0, r1);
      }
      a0 = e3_add(a0, e3_mul(F0, w));
      a1 = e3_add(a1, e3_mul(F1, w));
    }
  }
  block_sum3(a0, a1, e3_zero(), part + 3 * (size_t)blockIdx.x);
}

// 1 block per claim: sum its block partials, apply e0 and e1; out[3 i ..].
__global__ void __launch_bounds__(RED_THREADS) k_vround_fin(const VDesc* descs, const ext3* part, ext3* out) {
  const VDesc d = descs[blockIdx.x];
  ext3 a0 = e3_zero(), a1 = e3_zero();
  for (uint32_t k = threadIdx.x; k < d.nb; k += blockDim.x) {
    a0 = e3_add(a0, part[3 * (size_t)(d.blk0 + k)]);
    a1 = e3_add(a1, part[3 * (size_t)(d.blk0 + k) + 1]);
  }
  block_sum3(a0, a1, e3_zero(), out + 3 * (size_t)blockIdx.x);
  __syncthreads();
  if (threadIdx.x == 0) {
    const ext3 A0 = out[3 * (size_t)blockIdx.x], A1 = out[3 * (size_t)blockIdx.x + 1];
    const ext3 k2 = e3_sub(e3_add(d.e1, d.e1), d.e0);
    out[3 * (size_t)blockIdx.x] = e3_mul(A0, d.e0);
    out[3 * (size_t)blockIdx.x + 1] = e3_mul(A1, d.e1);
    out[3 * (size_t)blockIdx.x + 2] = e3_mul(e3_sub(e3_add(A1, A1), A0), k2);  // PIN_VFIN2
  }
}

// Sum of n triples into fin[0 .. 2].
__global__ void __launch_bounds__(RED_THREADS) k_vround_sum(const ext3* out, size_t n, ext3* fin) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
    s0 = e3_add(s0, out[3 * i]);
    s1 = e3_add(s1, out[3 * i + 1]);
    s2 = e3_add(s2, out[3 * i + 2]);
  }
  block_sum3(s0, s1, s2, fin);
}

// Rows folded twice: out[j (N / 4) + y] = sum_t eq((r0, r1), t) rows[j N + 4 y + t].
__global__ void k_f2(const uint64_t* rows, size_t N, int m, ext3 r0, ext3 r1, ext3* out) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t q = N >> 2;
  if (k >= (size_t)m * q) return;
  const size_t j = k / q, y = k % q;
  const uint64_t* a = rows + j * N + 4 * y;
  const ext3 f0 = e3_add(ext3{a[0], 0, 0}, e3_scale(r0, fasr::gl_sub(a[1], a[0])));
  const ext3 f1 = e3_add(ext3{a[2], 0, 0}, e3_scale(r0, fasr::gl_sub(a[3], a[2])));
  out[k] = e3_add(f0, e3_mul(r1, e3_sub(f1, f0)));  // PIN_F2
}

// Tail-oracle input: base row 3 t + c holds coordinate c of h[t + W i],
// W = 2^fold, i < nh / W (rows [3 W][nh / W]).
__global__ void k_tail_rows(const ext3* h, size_t nh, int fold, uint64_t* rows) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= nh) return;
  const size_t W = (size_t)1 << fold, len = nh >> fold;
  const size_t t = k & (W - 1), i = k >> fold;
  const ext3 v = h[k];
  rows[(3 * t + 0) * len + i] = v.c0;  // PIN_TROW
  rows[(3 * t + 1) * len + i] = v.c1;
  rows[(3 * t + 2) * len + i] = v.c2;
}

// Records of leaves U from a stored codeword cw[M][Q] and all tree levels
// (lev[l]: level l, lev[0] = leaf digests): [salt 32] || M x u64 || dep x
// 32 B siblings, bottom-up. 1 thread per record.
struct RecArgs {
  const uint64_t* cw;
  size_t Q;
  int M, dep, salted;
  uint32_t layer, oracle;
  const uint32_t* seed;
  const uint32_t* const* lev;
  const uint64_t* U;
  size_t nU;
  uint8_t* rec;
  size_t rec_bytes;
};
__global__ void k_rec_gather(RecArgs a) {
  const size_t r = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (r >= a.nU) return;
  const uint64_t q = a.U[r];
  uint8_t* o = a.rec + r * a.rec_bytes;
  size_t off = 0;
  if (a.salted) {
    uint32_t seed[8], salt[8];
    for (int i = 0; i < 8; i++) seed[i] = a.seed[i];
    leaf_salt(seed, a.layer, a.oracle, q, salt);
    for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(o)[i] = salt[i];
    off = 32;
  }
  uint64_t* body = reinterpret_cast<uint64_t*>(o + off);
  for (int k = 0; k < a.M; k++) body[k] = a.cw[(size_t)k * a.Q + q];  // PIN_GATHER
  uint32_t* path = reinterpret_cast<uint32_t*>(o + off + 8 * (size_t)a.M);
  for (int l = 0; l < a.dep; l++) {
    const uint32_t* s = a.lev[l] + (((q >> l) ^ 1) * 8);
    for (int i = 0; i < 8; i++) path[8 * l + i] = s[i];
  }
}

// 1 random base cell (H1): keyed_hash(seed, PAD_TAG || layer || oracle ||
// u64 cell) read as a LE u256, mod p.
__device__ __forceinline__ uint64_t pad_value(const uint32_t seed[8], uint32_t layer, uint32_t oracle,
                                              uint64_t cell) {
  uint32_t m[16] = {PAD_TAG0, PAD_TAG1, PAD_TAG2, PAD_TAG3, layer, oracle,  // PIN_PADLABEL
                    (uint32_t)cell, (uint32_t)(cell >> 32), 0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t h[8];
  cmp8(seed, m, 32, fasr::B3_KEYED_HASH | fasr::B3_CHUNK_START | fasr::B3_CHUNK_END | fasr::B3_ROOT, h);
  uint64_t r = fasr::gl_canon(((uint64_t)h[7] << 32) | h[6]);
  for (int k = 2; k >= 0; k--) r = fasr::gl_reduce(r, ((uint64_t)h[2 * k + 1] << 32) | h[2 * k]);  // PIN_PADMOD
  return r;
}

// Pad cells [start, start + n) of a commitment into its rows layout.
__global__ void k_pad_cells(uint64_t* rows, int log_m, size_t len, const uint32_t* seedp, uint32_t layer,
                            uint32_t oracle, uint64_t start, uint64_t n) {
  const uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  uint32_t seed[8];
  for (int i = 0; i < 8; i++) seed[i] = seedp[i];
  const uint64_t cell = start + k;
  rows[(cell & ((1ull << log_m) - 1)) * len + (cell >> log_m)] = pad_value(seed, layer, oracle, cell);
}

// H1-K3E mask (E cells): base row 3 j + t, coefficient i = coordinate t of
// E cell c = j + 2 i = pad label 3 c + t (rows [6][N]).
__global__ void k_pad_mask_e(uint64_t* rows, size_t N, const uint32_t* seedp, uint32_t layer, uint32_t oracle) {
  const uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (u >= 6 * (uint64_t)N) return;
  uint32_t seed[8];
  for (int i = 0; i < 8; i++) seed[i] = seedp[i];
  const uint64_t jt = u / N, i = u % N, j = jt / 3, t = jt % 3;
  rows[u] = pad_value(seed, layer, oracle, 3 * (j + 2 * i) + t);  // PIN_MASKE
}

// E rows of the H1-K3E mask as a GF(p^3) table f[j N + i], j < 2.
__global__ void k_rows_to_e(const uint64_t* rows, size_t N, ext3* f) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= 2 * N) return;
  const size_t j = k / N, i = k % N;
  f[k] = ext3{rows[(3 * j) * N + i], rows[(3 * j + 1) * N + i], rows[(3 * j + 2) * N + i]};  // PIN_ROWE
}

// h[i << s] += ap[0] mu_0[i] + ap[1] mu_1[i] (the 2 E rows of the mask).
__global__ void k_hbuild_e(const uint64_t* rows, size_t N, const ext3* ap, int s, ext3* h) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= N) return;
  ext3 acc = e3_zero();
  for (int j = 0; j < 2; j++) {
    const ext3 mu{rows[(3 * j) * N + i], rows[(3 * j + 1) * N + i], rows[(3 * j + 2) * N + i]};
    acc = e3_add(acc, e3_mul(ap[j], mu));  // PIN_HE
  }
  h[i << s] = e3_add(h[i << s], acc);
}

// Count of a[k] >= p (nz = 0) or a[k] != 0 (nz = 1), k < n.
__global__ void k_count_bad(const uint64_t* a, uint64_t n, int nz, unsigned long long* cnt) {
  unsigned long long c = 0;
  for (uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; k < n; k += (uint64_t)gridDim.x * blockDim.x)
    c += nz ? (a[k] != 0) : (a[k] >= GL_P);  // PIN_CANON
  if (c) atomicAdd(cnt, c);
}

// Cells in cell order (a chunk of whole row groups: m cells per message
// index) to rows [m][len]: rows[j len + i0 + i] = in[i m + j].
__global__ void k_cells_to_rows(const uint64_t* in, int log_m, size_t ni, size_t len, size_t i0, uint64_t* rows) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t m = (size_t)1 << log_m;
  if (k >= ni * m) return;
  const size_t i = k >> log_m, j = k & (m - 1);
  rows[j * len + i0 + i] = in[k];
}

// As k_cells_to_rows, and counts cells >= p (cnt[0]) and non-zero cells at
// cell index >= pad (cnt[1]); c0 = the cell index of in[0].
__global__ void k_cells_to_rows_chk(const uint64_t* in, int log_m, size_t ni, size_t len, size_t i0, uint64_t c0,
                                    uint64_t pad, uint64_t* rows, unsigned long long* cnt) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t m = (size_t)1 << log_m;
  const bool in_range = k < ni * m;
  const uint64_t v = in_range ? in[k] : 0;
  if (log_m >= 3 && log_m <= 8 && blockDim.x == 256) {
    // Transpose through SMEM: a warp writes 256 / m consecutive cells of a row (>= 32 B per row).
    __shared__ uint64_t tile[256 + 32];
    const int IB = 256 >> log_m;  // message indices per block
    tile[(threadIdx.x >> log_m) * (m + 1) + (threadIdx.x & (m - 1))] = v;
    __syncthreads();
    const int j = threadIdx.x / IB, ii = threadIdx.x % IB;
    const size_t kk = (size_t)blockIdx.x * 256 + (size_t)ii * m + j;
    if (kk < ni * m) rows[(size_t)j * len + i0 + (kk >> log_m)] = tile[ii * (m + 1) + j];  // PIN_C2RT
  } else if (in_range) {
    rows[(k & (m - 1)) * len + i0 + (k >> log_m)] = v;
  }
  const unsigned bad = __ballot_sync(0xffffffffu, in_range && v >= GL_P);  // PIN_CHK
  const unsigned nz = __ballot_sync(0xffffffffu, in_range && c0 + k >= pad && v != 0);
  if ((threadIdx.x & 31) == 0) {
    if (bad) atomicAdd(&cnt[0], (unsigned long long)__popc(bad));
    if (nz) atomicAdd(&cnt[1], (unsigned long long)__popc(nz));
  }
}

// Order-free digest of n row words (splitmix finalizer of word and index, summed).
__global__ void k_rows_digest(const uint64_t* a, uint64_t n, unsigned long long* acc) {
  unsigned long long h = 0;
  for (uint64_t k = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; k < n; k += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t z = a[k] ^ (k * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    h += z ^ (z >> 31);
  }
  if (h) atomicAdd(acc, h);
}

// In place: arkworks Montgomery words (x = a * 2^64 mod p) to canonical a =
// x * 2^-64 mod p. A word >= p becomes p, which the cell check refuses.
__global__ void k_mont_to_canon(uint64_t* v, size_t n) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  const uint64_t x = v[k];
  v[k] = x >= GL_P ? GL_P : gl_mul(x, 0xfffffffe00000001ull);  // 2^-64 mod p
}

// ---- lazy u192 sums (each term < p^2; < 2^64 terms per sum) ----------------

__device__ __forceinline__ void mac192(fasr::u192& x, uint64_t a, uint64_t b) {
  asm("mad.lo.cc.u64 %0, %3, %4, %0;\n\tmadc.hi.cc.u64 %1, %3, %4, %1;\n\taddc.u64 %2, %2, 0;"  // PIN_MAC
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(a), "l"(b));
}

// eq table from 2 halves: out[x] = lo[x mod 2^A] hi[x >> A].
__global__ void k_eq_tensor(const ext3* lo, const ext3* hi, int A, size_t n, ext3* out) {
  const size_t x = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (x >= n) return;
  out[x] = e3_mul(lo[x & ((1ull << A) - 1)], hi[x >> A]);  // PIN_EQT
}

// h[i << s] += sum_j ap[j] rows[j len + i], 1 reduce per coordinate.
__global__ void k_hbuild_lazy(const uint64_t* rows, int m, size_t len, const ext3* ap, int s, ext3* h) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= len) return;
  fasr::u192 a0 = fasr::u192_zero(), a1 = fasr::u192_zero(), a2 = fasr::u192_zero();
  for (int j = 0; j < m; j++) {
    const uint64_t v = rows[(size_t)j * len + i];
    const ext3 c = ap[j];  // PIN_HROWL
    mac192(a0, c.c0, v);
    mac192(a1, c.c1, v);
    mac192(a2, c.c2, v);
  }
  // m <= 2^31 - 1 (int loop) => w2 <= 2^31 - 2 <= 2^32 - 2.
  const ext3 acc{fasr::u192_reduce_lt32(a0), fasr::u192_reduce_lt32(a1), fasr::u192_reduce_lt32(a2)};
  h[i << s] = e3_add(h[i << s], acc);
}

// Power tables of w[i] += sum_k c_k y_k^i, i = i_lo + 2^A i_hi:
// Lt[k 2^A + j] = c_k y_k^j (j < 2^A), Ht[k 2^B + j] = yA_k^j (j < 2^B),
// yA_k = y_k^(2^A).
__global__ void k_pow_tabs(const uint64_t* y, const uint64_t* yA, const ext3* c, int nq, int A, int B, ext3* Lt,
                           uint64_t* Ht) {
  const size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nl = (size_t)nq << A, nh = (size_t)nq << B;
  if (t < nl) {
    const size_t k = t >> A, j = t & ((1ull << A) - 1);
    Lt[t] = e3_scale(c[k], fasr::gl_pow(y[k], j));  // PIN_POWL
  } else if (t < nl + nh) {
    const size_t u = t - nl, k = u >> B, j = u & ((1ull << B) - 1);
    Ht[u] = fasr::gl_pow(yA[k], j);  // PIN_POWH
  }
}

// w[i] += sum_k Lt[k][i_lo] Ht[k][i_hi]: 1 thread per i_lo and PM_RH
// consecutive i_hi; 3 lazy sums per output.
constexpr int PM_T = 128, PM_RH = 4;
__global__ void __launch_bounds__(PM_T) k_addpow_mm(ext3* w, const ext3* Lt, const uint64_t* Ht, int nq, int A,
                                                    int B) {
  const size_t jl = blockIdx.x * (size_t)PM_T + threadIdx.x;
  const size_t jh0 = (size_t)blockIdx.y * PM_RH;
  if (jl >> A) return;
  fasr::u192 acc[PM_RH][3];
#pragma unroll
  for (int r = 0; r < PM_RH; r++)
    for (int c = 0; c < 3; c++) acc[r][c] = fasr::u192_zero();
  for (int k = 0; k < nq; k++) {
    const ext3 L = Lt[((size_t)k << A) + jl];
    const uint64_t* hp = Ht + ((size_t)k << B) + jh0;
#pragma unroll
    for (int r = 0; r < PM_RH; r++) {
      const uint64_t hv = hp[r];
      mac192(acc[r][0], L.c0, hv);
      mac192(acc[r][1], L.c1, hv);
      mac192(acc[r][2], L.c2, hv);
    }
  }
#pragma unroll
  for (int r = 0; r < PM_RH; r++) {
    const size_t i = jl + ((jh0 + r) << A);  // PIN_PMIDX
    // nq <= 2^31 - 1 (int loop) => w2 <= 2^31 - 2 <= 2^32 - 2.
    const ext3 a{fasr::u192_reduce_lt32(acc[r][0]), fasr::u192_reduce_lt32(acc[r][1]),
                 fasr::u192_reduce_lt32(acc[r][2])};
    w[i] = e3_add(w[i], a);
  }
}

// ---- fused sum-check steps: f is GF(p^3) or base rows (level 0), w GF(p^3).
template <bool BASE>
__device__ __forceinline__ ext3 ld_f(const void* f, size_t i) {
  if (BASE) return ext3{static_cast<const uint64_t*>(f)[i], 0, 0};
  return static_cast<const ext3*>(f)[i];
}
// a0 + r (a1 - a0); for a base pair a scaled difference (same value).
template <bool BASE>
__device__ __forceinline__ ext3 fold2(const void* f, size_t i, ext3 r) {
  if (BASE) {
    const uint64_t* b = static_cast<const uint64_t*>(f);
    return e3_add(ext3{b[i], 0, 0}, e3_scale(r, fasr::gl_sub(b[i + 1], b[i])));
  }
  const ext3* a = static_cast<const ext3*>(f);
  return e3_add(a[i], e3_mul(r, e3_sub(a[i + 1], a[i])));  // PIN_FOLDR
}

// Plain fold of f and w (nh outputs), 1 thread per output.
template <bool BASE>
__global__ void k_fold_t(const void* f, const ext3* w, size_t nh, ext3 r, ext3* fo, ext3* wo) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= nh) return;
  fo[k] = fold2<BASE>(f, 2 * k, r);
  wo[k] = fold2<false>(w, 2 * k, r);
}

// Round polynomial of sum_k f[k] w[k] over pairs: s(0), s(1), s(2).
template <bool BASE>
__global__ void __launch_bounds__(RED_THREADS) k_round_t(const void* f, const ext3* w, size_t npairs, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < npairs; k += (size_t)gridDim.x * blockDim.x) {
    const ext3 a0 = ld_f<BASE>(f, 2 * k), a1 = ld_f<BASE>(f, 2 * k + 1), b0 = w[2 * k], b1 = w[2 * k + 1];
    s0 = e3_add(s0, e3_mul(a0, b0));
    s1 = e3_add(s1, e3_mul(a1, b1));
    const ext3 a2 = e3_sub(e3_add(a1, a1), a0), b2 = e3_sub(e3_add(b1, b1), b0);  // PIN_RT2
    s2 = e3_add(s2, e3_mul(a2, b2));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// sum_k f[k] w[k] (slot 0 of 3 per block).
template <bool BASE>
__global__ void __launch_bounds__(RED_THREADS) k_dot_t(const void* f, const ext3* w, size_t n, ext3* part) {
  ext3 s = e3_zero();
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x)
    s = e3_add(s, e3_mul(ld_f<BASE>(f, k), w[k]));
  block_sum3(s, e3_zero(), e3_zero(), part + 3 * (size_t)blockIdx.x);
}

// Fold f and w (n inputs, n / 2 outputs, n / 2 even) by r; with poly, also
// the round polynomial of the folded pair (fo[2k], fo[2k + 1]).
template <bool BASE>
__global__ void __launch_bounds__(RED_THREADS) k_fold_round(const void* f, const ext3* w, size_t nq, ext3 r, int poly,
                                                            ext3* fo, ext3* wo, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < nq; k += (size_t)gridDim.x * blockDim.x) {
    const ext3 F0 = fold2<BASE>(f, 4 * k, r), F1 = fold2<BASE>(f, 4 * k + 2, r);
    const ext3 W0 = fold2<false>(w, 4 * k, r), W1 = fold2<false>(w, 4 * k + 2, r);
    fo[2 * k] = F0; fo[2 * k + 1] = F1;
    wo[2 * k] = W0; wo[2 * k + 1] = W1;
    if (poly) {
      s0 = e3_add(s0, e3_mul(F0, W0));
      s1 = e3_add(s1, e3_mul(F1, W1));
      const ext3 F2 = e3_sub(e3_add(F1, F1), F0), W2 = e3_sub(e3_add(W1, W1), W0);  // PIN_FR2
      s2 = e3_add(s2, e3_mul(F2, W2));
    }
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// out[j N/8 + y] = sum_t eq((r0, r1, r2), t) rows[j N + 8 y + t]
__global__ void k_f3(const uint64_t* rows, size_t N, int m, ext3 r0, ext3 r1, ext3 r2, ext3* out) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t q = N >> 3;
  if (k >= (size_t)m * q) return;
  const size_t j = k / q, y = k % q;
  const uint64_t* a = rows + j * N + 8 * y;
  const ext3 g0 = vfold(a, 2, r0, r1), g1 = vfold(a + 4, 2, r0, r1);
  out[k] = e3_add(g0, e3_mul(r2, e3_sub(g1, g0)));  // PIN_F3
}

// Rows folded 3 times (as k_f3) into f3, with the round polynomial of f3 w3
// over the pairs (2k, 2k + 1); N / 8 >= 2.
__global__ void __launch_bounds__(RED_THREADS) k_f3_round(const uint64_t* rows, size_t N, int m, ext3 r0, ext3 r1,
                                                          ext3 r2, const ext3* w3, ext3* out, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  const size_t q = N >> 3, np = (size_t)m * (q >> 1);
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < np; k += (size_t)gridDim.x * blockDim.x) {
    const size_t o = 2 * k, j = o / q, y = o % q;
    const uint64_t* a = rows + j * N + 8 * y;
    ext3 F[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const ext3 g0 = vfold(a + 8 * t, 2, r0, r1), g1 = vfold(a + 8 * t + 4, 2, r0, r1);
      F[t] = e3_add(g0, e3_mul(r2, e3_sub(g1, g0)));  // PIN_F3R
    }
    out[o] = F[0]; out[o + 1] = F[1];
    const ext3 W0 = w3[o], W1 = w3[o + 1];
    s0 = e3_add(s0, e3_mul(F[0], W0));
    s1 = e3_add(s1, e3_mul(F[1], W1));
    s2 = e3_add(s2, e3_mul(e3_sub(e3_add(F[1], F[1]), F[0]), e3_sub(e3_add(W1, W1), W0)));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// Rows folded twice (as k_f2) into f2, with the round polynomial of f2 w2
// over the pairs (2k, 2k + 1); N / 4 >= 2.
__global__ void __launch_bounds__(RED_THREADS) k_f2_round(const uint64_t* rows, size_t N, int m, ext3 r0, ext3 r1,
                                                          const ext3* w2, ext3* out, ext3* part) {
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  const size_t q = N >> 2, np = (size_t)m * (q >> 1);
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < np; k += (size_t)gridDim.x * blockDim.x) {
    const size_t o = 2 * k, j = o / q, y = o % q;
    const uint64_t* a = rows + j * N + 4 * y;
    ext3 F[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const uint64_t* b = a + 4 * t;
      const ext3 f0 = e3_add(ext3{b[0], 0, 0}, e3_scale(r0, fasr::gl_sub(b[1], b[0])));
      const ext3 f1 = e3_add(ext3{b[2], 0, 0}, e3_scale(r0, fasr::gl_sub(b[3], b[2])));
      F[t] = e3_add(f0, e3_mul(r1, e3_sub(f1, f0)));  // PIN_F2R
    }
    out[o] = F[0]; out[o + 1] = F[1];
    const ext3 W0 = w2[o], W1 = w2[o + 1];
    s0 = e3_add(s0, e3_mul(F[0], W0));
    s1 = e3_add(s1, e3_mul(F[1], W1));
    s2 = e3_add(s2, e3_mul(e3_sub(e3_add(F[1], F[1]), F[0]), e3_sub(e3_add(W1, W1), W0)));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

// ---- weight and fold out of the cell loop (same field values as above) ----

// eq(r, t) for t < 2^B, bit k of t with r_k: c[t] = prod_k (t_k ? r_k : 1 - r_k).
template <int B>
__device__ __forceinline__ void eq_bits(const ext3* r, ext3* c) {
  c[0] = e3_one();
#pragma unroll
  for (int k = 0; k < B; k++) {
    const ext3 a = r[k], na = e3_sub(e3_one(), a);
#pragma unroll
    for (int t = (1 << k) - 1; t >= 0; t--) {
      c[t + (1 << k)] = e3_mul(c[t], a);
      c[t] = e3_mul(c[t], na);
    }
  }
}

__device__ __forceinline__ ext3 red3(const fasr::u192* a) {
  return ext3{fasr::u192_reduce(a[0]), fasr::u192_reduce(a[1]), fasr::u192_reduce(a[2])};
}

// A lazy sum of 128-bit products with a 32-bit carry word (< 2^32 terms).
struct u160 {
  uint64_t w0, w1;
  uint32_t w2;
};
__device__ __forceinline__ void mac160(u160& x, uint64_t a, uint64_t b) {
  asm("mad.lo.cc.u64 %0, %3, %4, %0;\n\tmadc.hi.cc.u64 %1, %3, %4, %1;\n\taddc.u32 %2, %2, 0;"
      : "+l"(x.w0), "+l"(x.w1), "+r"(x.w2)
      : "l"(a), "l"(b));
}
// Caller enforces <= 2^32 - 1 accumulated products so each w2 <= 2^32 - 2.
__device__ __forceinline__ ext3 red3(const u160* a) {
  return ext3{fasr::u192_reduce_lt32(fasr::u192{a[0].w0, a[0].w1, a[0].w2}),
              fasr::u192_reduce_lt32(fasr::u192{a[1].w0, a[1].w1, a[1].w2}),
              fasr::u192_reduce_lt32(fasr::u192{a[2].w0, a[2].w1, a[2].w2})};
}

// vcoord_r with no branch: the unused runs of a descriptor have len 0 (mask 0).
__device__ __forceinline__ uint64_t vcoord_nb(const VDesc& v, uint64_t u) {
  uint64_t c = v.fixed;
#pragma unroll
  for (int r = 0; r < 4; r++) c |= ((u >> v.us[r]) & ((1ull << v.len[r]) - 1)) << v.cs[r];
  return c;
}

// Lazy sums of the factored form over the u of this thread, cells [t0, t0 + CP)
// of the 2^(B+1) cells of each u.
template <int B, int CP>
__device__ __forceinline__ void vbf_sums(const uint64_t* rows, size_t N, uint64_t mm, const VDesc& d, uint64_t u0,
                                         uint64_t stride, const ext3* pool, int t0, u160 (*acc)[3]) {
  constexpr int C = 2 << B;
#pragma unroll
  for (int t = 0; t < CP; t++)
#pragma unroll
    for (int k = 0; k < 3; k++) acc[t][k] = u160{0, 0, 0};
  for (uint64_t u = u0; u < d.nu; u += stride) {
    const uint64_t c = vcoord_nb(d, u);
    const uint64_t* cell = rows + (c & mm) * N + C * (c >> (d.vb + 1)) + t0;
    const ext3 th = pool[d.thi + (u >> d.L)];
#pragma unroll
    for (int t = 0; t < CP; t++) {
      const uint64_t v = cell[t];
      mac160(acc[t][0], th.c0, v);
      mac160(acc[t][1], th.c1, v);
      mac160(acc[t][2], th.c2, v);
    }
  }
}

// k_vround_b at fold level B with the weight factored out: the stride nb x
// 256 is a multiple of 2^L (host check), so every u of a thread has 1 lo and
// sum_u thi tlo F(u) = tlo[lo] sum_t eq(r, t) sum_u thi[u >> L] cell_t(u).
// Lazy sums: < 2^13 terms of < 2^128 per thread (nb <= 1024, nu <= 2^31).
// A claim with under VBF_MIN_IT u per thread takes the per-u weight (as
// k_vround_b): the factored tail costs more than it saves there. B = 1 runs 2
// passes and B = 2 runs 4 passes (2 cells, 16 B per u) to stay in registers.
constexpr uint64_t VBF_MIN_IT = 4;
template <int B>
__global__ void __launch_bounds__(RED_THREADS) k_vround_bf(const uint64_t* rows, size_t N, int log_m, ext3 r0,
                                                           ext3 r1, const VDesc* descs, const uint32_t* bclaim,
                                                           const ext3* pool, ext3* part, unsigned long long* nfact) {
  constexpr int C = 2 << B, P = 1 << B, CP = 2;
  const VDesc d = descs[bclaim[blockIdx.x]];
  const uint64_t mm = (1ull << log_m) - 1;
  const uint64_t stride = (uint64_t)d.nb * blockDim.x;
  const uint64_t u0 = (uint64_t)(blockIdx.x - d.blk0) * blockDim.x + threadIdx.x;
  ext3 a0 = e3_zero(), a1 = e3_zero();
  if (d.nu < VBF_MIN_IT * stride) {  // public shape: the whole block takes 1 branch
    const uint64_t lm = (1ull << d.L) - 1;
    for (uint64_t u = u0; u < d.nu; u += stride) {
      const uint64_t c = vcoord_nb(d, u);
      const uint64_t* cell = rows + (c & mm) * N + C * (c >> (d.vb + 1));
      const ext3 w = e3_mul(pool[d.thi + (u >> d.L)], pool[d.tlo + (u & lm)]);
      if (B == 0) {
        a0 = e3_add(a0, e3_scale(w, cell[0]));
        a1 = e3_add(a1, e3_scale(w, cell[1]));
      } else if (B == 1) {
        const ext3 F0 = e3_add(ext3{cell[0], 0, 0}, e3_scale(r0, fasr::gl_sub(cell[1], cell[0])));
        const ext3 F1 = e3_add(ext3{cell[2], 0, 0}, e3_scale(r0, fasr::gl_sub(cell[3], cell[2])));
        a0 = e3_add(a0, e3_mul(F0, w));
        a1 = e3_add(a1, e3_mul(F1, w));
      } else {
#pragma unroll 1
        for (int h = 0; h < 2; h++) {
          const ext3 prod = e3_mul(vfold(cell + 4 * h, 2, r0, r1), w);
          if (h == 0) a0 = e3_add(a0, prod);
          else a1 = e3_add(a1, prod);
        }
      }
    }
  } else {
    __shared__ ext3 esh[4];
    if (B > 0) {
      if (threadIdx.x == 0) {
        const ext3 r[2] = {r0, r1};
        ext3 e[C / 2];
        eq_bits<B>(r, e);
#pragma unroll
        for (int s = 0; s < C / 2; s++) esh[s] = e[s];
      }
      __syncthreads();
    }
    if (u0 < d.nu) {
      if (nfact && threadIdx.x == 0) atomicAdd(nfact, 1ull);  // test counter: blocks on the factored branch
      ext3 f0 = e3_zero(), f1 = e3_zero();
      u160 acc[CP][3];
      if (B == 0) {
        vbf_sums<B, CP>(rows, N, mm, d, u0, stride, pool, 0, acc);
        f0 = red3(acc[0]);
        f1 = red3(acc[1]);
      } else {
#pragma unroll 1
        for (int p = 0; p < P; p++) {
          vbf_sums<B, CP>(rows, N, mm, d, u0, stride, pool, p * CP, acc);
          const ext3 rv0 = red3(acc[0]);
          const ext3 rv1 = red3(acc[1]);
#pragma unroll 1
          for (int t = 0; t < CP; t++) {
            const ext3 rv = (t == 0) ? rv0 : rv1;
            const int g = p * CP + t, h = g / (C / 2), j = g % (C / 2);
            const ext3 term = e3_mul(esh[j], rv);
            if (h == 0) f0 = e3_add(f0, term);
            else f1 = e3_add(f1, term);
          }
        }
      }
      const ext3 tl = pool[d.tlo + (u0 & ((1ull << d.L) - 1))];
      a0 = e3_mul(tl, f0);
      a1 = e3_mul(tl, f1);
    }
  }
  block_sum3(a0, a1, e3_zero(), part + 3 * (size_t)blockIdx.x);
}

// k_f3_round with the 3-bit fold as sum_s eq((r0, r1, r2), s) cell_s: the 8
// coefficients are the same for every output (lazy sums of 8 terms).
__global__ void __launch_bounds__(RED_THREADS) k_f3_round_l(const uint64_t* rows, size_t N, int m, ext3 r0, ext3 r1,
                                                            ext3 r2, const ext3* w3, ext3* out, ext3* part) {
  __shared__ ext3 e8[8];
  if (threadIdx.x == 0) {
    const ext3 r[3] = {r0, r1, r2};
    ext3 e[8];
    eq_bits<3>(r, e);
#pragma unroll
    for (int s = 0; s < 8; s++) e8[s] = e[s];
  }
  __syncthreads();
  ext3 s0 = e3_zero(), s1 = e3_zero(), s2 = e3_zero();
  const size_t q = N >> 3, np = (size_t)m * (q >> 1);
  const int lq = __ffsll((long long)q) - 1;  // q = N / 8 is a power of 2: shift, no u64 division
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < np; k += (size_t)gridDim.x * blockDim.x) {
    const size_t o = 2 * k, j = o >> lq, y = o & (q - 1);
    const uint64_t* a = rows + j * N + 8 * y;
    auto fold8 = [&](const uint64_t* src) {
      u160 acc[3] = {u160{0, 0, 0}, u160{0, 0, 0}, u160{0, 0, 0}};
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const uint64_t v = src[s];
        const ext3 e = e8[s];
        mac160(acc[0], e.c0, v);
        mac160(acc[1], e.c1, v);
        mac160(acc[2], e.c2, v);
      }
      return red3(acc);  // PIN_F3L
    };
    const ext3 F[2] = {fold8(a), fold8(a + 8)};
    out[o] = F[0]; out[o + 1] = F[1];
    const ext3 W0 = w3[o], W1 = w3[o + 1];
    s0 = e3_add(s0, e3_mul(F[0], W0));
    s1 = e3_add(s1, e3_mul(F[1], W1));
    s2 = e3_add(s2, e3_mul(e3_sub(e3_add(F[1], F[1]), F[0]), e3_sub(e3_add(W1, W1), W0)));
  }
  block_sum3(s0, s1, s2, part + 3 * (size_t)blockIdx.x);
}

#endif  // __CUDACC__

}  // namespace c2p
#endif
