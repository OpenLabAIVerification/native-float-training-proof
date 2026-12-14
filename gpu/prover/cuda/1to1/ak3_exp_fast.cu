// Specialized constant-flow GF(p^3) exp sumcheck & factored MLE kernels (sm_90).
// Eliminates 5 public slots (analytic eq/causal mask), fuses fold+round, uses
// row-factored degree-2 accumulation + public causal split + packed held inputs,
// with zero local-memory spills and pinned host D2H staging.
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#define FASR_E3_PTX 1
#include "fasr_gen/ext3.cuh"

namespace ak3expf {

using fasr::ext3;

constexpr uint32_t THREADS = 256;
constexpr uint32_t THREADS_EVAL = 128;
constexpr uint32_t MAX_BLOCKS = 1024;
constexpr uint32_t MAX_BITS = 14;

struct ExpPt {
  uint64_t c[3 * MAX_BITS];
};

struct ExpBt {
  ext3 v[6];
};

struct ExpLin5 {
  ext3 v[5];
};

__device__ __forceinline__ ext3 ld3(const uint64_t* p, uint64_t i) {
  return ext3{p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

__device__ __forceinline__ void st3(uint64_t* p, uint64_t i, ext3 v) {
  p[3 * i] = v.c0;
  p[3 * i + 1] = v.c1;
  p[3 * i + 2] = v.c2;
}

__host__ __device__ __forceinline__ ext3 e3_of(const uint64_t* w) {
  return ext3{w[0], w[1], w[2]};
}

static bool canon3(const uint64_t* w) {
  return w[0] < fasr::GL_P && w[1] < fasr::GL_P && w[2] < fasr::GL_P;
}

static bool valid_stream(void* st) {
  cudaStream_t s = (cudaStream_t)st;
  return s != 0 && s != cudaStreamLegacy && s != cudaStreamPerThread;
}

__device__ __forceinline__ ext3 eq_bits(const ExpPt& z, uint32_t nbits, uint64_t idx) {
  ext3 acc = fasr::e3_one();
  for (uint32_t k = 0; k < nbits; k++) {
    const ext3 zk = e3_of(&z.c[3 * k]);
    const ext3 fac = ((idx >> k) & 1ull) ? zk : fasr::e3_sub(fasr::e3_one(), zk);
    acc = fasr::e3_mul(acc, fac);
  }
  return acc;
}

__device__ __forceinline__ ext3 fold_base(uint64_t v0, uint64_t v1, ext3 r) {
  const uint64_t d = fasr::gl_sub(v1, v0);
  ext3 p = fasr::e3_scale(r, d);
  p.c0 = fasr::gl_add(p.c0, v0);
  return p;
}

__device__ __forceinline__ ext3 fold_e3(ext3 v0, ext3 v1, ext3 r) {
  return fasr::e3_add(v0, fasr::e3_mul(r, fasr::e3_sub(v1, v0)));
}

__device__ __forceinline__ ext3 warp_sum(ext3 acc) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ext3 o;
    o.c0 = __shfl_down_sync(0xFFFFFFFFu, acc.c0, off);
    o.c1 = __shfl_down_sync(0xFFFFFFFFu, acc.c1, off);
    o.c2 = __shfl_down_sync(0xFFFFFFFFu, acc.c2, off);
    acc = fasr::e3_add(acc, o);
  }
  return acc;
}

__device__ __forceinline__ void cta_reduce_1(ext3 v, uint64_t* dst, uint64_t dst_idx) {
  __shared__ uint64_t wsh[3 * 8];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  v = warp_sum(v);
  if (lane == 0u) st3(wsh, wid, v);
  __syncthreads();
  if (wid == 0u) {
    ext3 s = (lane < 8u) ? ld3(wsh, lane) : fasr::e3_zero();
    s = warp_sum(s);
    if (lane == 0u) st3(dst, dst_idx, s);
  }
}

__device__ __forceinline__ void cta_reduce_3(ext3 v0, ext3 v1, ext3 v2, uint64_t* dst, uint64_t base_idx) {
  __shared__ uint64_t wsh[3 * 3 * 8];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  v2 = warp_sum(v2);
  if (lane == 0u) {
    st3(wsh, 0u * 8u + wid, v0);
    st3(wsh, 1u * 8u + wid, v1);
    st3(wsh, 2u * 8u + wid, v2);
  }
  __syncthreads();
  if (tid < 3u) {
    ext3 s = fasr::e3_zero();
#pragma unroll
    for (uint32_t w = 0; w < 8u; w++) s = fasr::e3_add(s, ld3(wsh, tid * 8u + w));
    st3(dst, base_idx + tid, s);
  }
}

template <uint32_t NW = 4u>
__device__ __forceinline__ void cta_reduce_sh5(const uint64_t* sh_tot, uint64_t* dst, uint64_t base_idx) {
  __shared__ uint64_t wsh[3 * 5 * NW];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  const uint32_t tbase = 5u * tid;
#pragma unroll 1
  for (uint32_t k = 0; k < 5u; k++) {
    const ext3 v = warp_sum(ld3(sh_tot, tbase + k));
    if (lane == 0u) st3(wsh, k * NW + wid, v);
  }
  __syncthreads();
  if (tid < 5u) {
    ext3 s = fasr::e3_zero();
#pragma unroll
    for (uint32_t w = 0; w < NW; w++) s = fasr::e3_add(s, ld3(wsh, tid * NW + w));
    st3(dst, base_idx + tid, s);
  }
}

// 1. Build small factored eq tables: e_r[r] = w * eq(z_r, r), e_c[c] = eq(z_c, c).
__global__ void k_exp_split_init(ExpPt z_r, uint32_t nr, ExpPt z_c, uint32_t nc,
                                 ext3 w, uint64_t* e_r, uint64_t* e_c) {
  const uint32_t R = 1u << nr;
  const uint32_t C = 1u << nc;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t r = tid; r < R; r += stride) {
    st3(e_r, r, fasr::e3_mul(w, eq_bits(z_r, nr, r)));
  }
  for (uint32_t c = tid; c < C; c += stride) {
    st3(e_c, c, eq_bits(z_c, nc, c));
  }
}

// 2. Factored MLE of base column e[(r << nc) | c] against e_r[r] * e_c[c].
__global__ void __launch_bounds__(THREADS, 2)
k_exp_split_dot(const uint64_t* e, const uint64_t* e_r, const uint64_t* e_c,
                uint32_t nr, uint32_t nc, uint64_t* partials) {
  const uint32_t R = 1u << nr;
  const uint32_t C = 1u << nc;
  ext3 total = fasr::e3_zero();
  for (uint32_t r = blockIdx.x; r < R; r += gridDim.x) {
    const ext3 er = ld3(e_r, r);
    const uint64_t base = (uint64_t)r << nc;
    ext3 row_acc = fasr::e3_zero();
    for (uint32_t c = threadIdx.x; c < C; c += THREADS) {
      const uint64_t v = fasr::gl_canon(e[base | c]);
      row_acc = fasr::e3_add(row_acc, fasr::e3_scale(ld3(e_c, c), v));
    }
    total = fasr::e3_add(total, fasr::e3_mul(er, row_acc));
  }
  cta_reduce_1(total, partials, blockIdx.x);
}

// 3. Factored 3-column MLE (lo, hi, att) against e_r[r] * e_c[c] in 1 pass.
__global__ void __launch_bounds__(THREADS, 2)
k_exp_mle3_dot(const uint64_t* b0, const uint64_t* b1, const uint64_t* b2,
               const uint64_t* e_r, const uint64_t* e_c,
               uint32_t nr, uint32_t nc, uint64_t* partials) {
  const uint32_t R = 1u << nr;
  const uint32_t C = 1u << nc;
  ext3 t0 = fasr::e3_zero();
  ext3 t1 = fasr::e3_zero();
  ext3 t2 = fasr::e3_zero();
  for (uint32_t r = blockIdx.x; r < R; r += gridDim.x) {
    const ext3 er = ld3(e_r, r);
    const uint64_t base = (uint64_t)r << nc;
    ext3 r0 = fasr::e3_zero();
    ext3 r1 = fasr::e3_zero();
    ext3 r2 = fasr::e3_zero();
    for (uint32_t c = threadIdx.x; c < C; c += THREADS) {
      const ext3 ec = ld3(e_c, c);
      const uint64_t idx = base | c;
      r0 = fasr::e3_add(r0, fasr::e3_scale(ec, fasr::gl_canon(b0[idx])));
      r1 = fasr::e3_add(r1, fasr::e3_scale(ec, fasr::gl_canon(b1[idx])));
      r2 = fasr::e3_add(r2, fasr::e3_scale(ec, fasr::gl_canon(b2[idx])));
    }
    t0 = fasr::e3_add(t0, fasr::e3_mul(er, r0));
    t1 = fasr::e3_add(t1, fasr::e3_mul(er, r1));
    t2 = fasr::e3_add(t2, fasr::e3_mul(er, r2));
  }
  cta_reduce_3(t0, t1, t2, partials, (uint64_t)blockIdx.x * 3u);
}

// 4. Single-CTA reduction of nblocks partial tuples of width stride (1..5).
__global__ void k_exp_reduce_out(const uint64_t* partials, uint32_t nblocks,
                                 uint32_t stride, uint64_t* out) {
  __shared__ uint64_t wsh[3 * 5 * 8];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  for (uint32_t k = 0; k < stride; k++) {
    ext3 acc = fasr::e3_zero();
    for (uint32_t b = tid; b < nblocks; b += THREADS) {
      acc = fasr::e3_add(acc, ld3(partials, (uint64_t)b * stride + k));
    }
    acc = warp_sum(acc);
    if (lane == 0u) st3(wsh, k * 8u + wid, acc);
  }
  __syncthreads();
  if (tid < stride) {
    ext3 s = fasr::e3_zero();
#pragma unroll
    for (uint32_t w = 0; w < 8u; w++) s = fasr::e3_add(s, ld3(wsh, tid * 8u + w));
    st3(out, tid, s);
  }
}

// 5. Initialize public row and column eq tables + mm_bnd[0] = 0 for a block.
__global__ void k_exp_init_pub(ExpPt sub_r, ExpPt sub_c1, ExpPt theta,
                               ExpPt tau_r, ExpPt tau_c1, ext3 w,
                               uint32_t nr, uint32_t nc,
                               uint64_t* e_sub_r, uint64_t* e_theta_r, uint64_t* e_tau_r,
                               uint64_t* e_sub_c, uint64_t* e_tau_c, uint64_t* mm_bnd) {
  const uint32_t R = 1u << nr;
  const uint32_t Ch = 1u << (nc - 1u);
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t r = tid; r < R; r += stride) {
    st3(e_sub_r, r, fasr::e3_mul(w, eq_bits(sub_r, nr, r)));
    st3(e_theta_r, r, eq_bits(theta, nr, r));
    st3(e_tau_r, r, eq_bits(tau_r, nr, r));
  }
  for (uint32_t q = tid; q < Ch; q += stride) {
    st3(e_sub_c, q, eq_bits(sub_c1, nc - 1u, q));
    st3(e_tau_c, q, eq_bits(tau_c1, nc - 1u, q));
  }
  if (tid == 0u) st3(mm_bnd, 0, fasr::e3_zero());
}

template <bool PACKED_LHA>
__device__ __forceinline__ uint64_t ld_bz_base(const uint64_t* pBz, const uint64_t* pHi, uint64_t x) {
  if (PACKED_LHA) {
    const uint64_t hv = fasr::gl_canon(pHi[x]);
    return (hv == 0ull) ? 1ull : 0ull;
  }
  return fasr::gl_canon(pBz[3 * x]);
}

template <bool PACKED_LHA>
__device__ __forceinline__ uint64_t ld_lha_base(const uint64_t* p, uint64_t x) {
  return PACKED_LHA ? fasr::gl_canon(p[x]) : fasr::gl_canon(p[3 * x]);
}

// 6. Round 0 (j = 0): base-field secret ops, row-factored degree-2 + public causal split.
template <bool PACKED_LHA>
__global__ void __launch_bounds__(THREADS_EVAL, 3)
k_exp_r0(const uint64_t* buf_a, const uint64_t* d_lo, const uint64_t* d_hi, const uint64_t* d_att,
         uint64_t L, uint32_t nr, uint32_t nc,
         uint64_t row_lo, uint64_t two_lb, ExpBt bt, ExpLin5 lsub, ExpLin5 ltau,
         const uint64_t* e_sub_r, const uint64_t* e_theta_r, const uint64_t* e_tau_r,
         const uint64_t* e_sub_c, const uint64_t* e_tau_c, uint64_t* partials) {
  const uint32_t R = 1u << nr;
  const uint32_t Ch = 1u << (nc - 1u);
  const uint64_t* pA = buf_a;
  const uint64_t* pBz = buf_a + 3 * L;
  const uint64_t* pAtt = PACKED_LHA ? d_att : (buf_a + 6 * L);
  const uint64_t* pLo = PACKED_LHA ? d_lo : (buf_a + 9 * L);
  const uint64_t* pHi = PACKED_LHA ? d_hi : (buf_a + 12 * L);
  const ext3 zero = fasr::e3_zero();
  const ext3 dlsub = fasr::e3_sub(lsub.v[1], lsub.v[0]);
  const ext3 dltau = fasr::e3_sub(ltau.v[1], ltau.v[0]);

  __shared__ uint64_t sh_tot[5 * 3 * THREADS_EVAL];
  const uint32_t tbase = 5u * threadIdx.x;
#pragma unroll 1
  for (uint32_t k = 0; k < 5u; k++) st3(sh_tot, tbase + k, zero);

  for (uint32_t r = blockIdx.x; r < R; r += gridDim.x) {
    const uint64_t R_full = row_lo + r;
    const uint64_t bnd = R_full >> 1;
    const bool r_even = ((R_full & 1ull) == 0ull);
    const uint64_t row_base = (uint64_t)r << nc;

    // Half 1: (1 - mm) * A * Bz against bt0*s0 + bt1*s1.
    // Public causal split: q > bnd is identically 0; q < bnd (and q==bnd if !r_even) is degree-2.
    {
      ext3 s0 = zero, s1 = zero, s2 = zero;
      uint64_t u0 = 0, u1 = 0, u2 = 0;
      const uint32_t q_lim_d2 = (uint32_t)((bnd + (r_even ? 0ull : 1ull)) < (uint64_t)Ch
                                               ? (bnd + (r_even ? 0ull : 1ull))
                                               : (uint64_t)Ch);

      for (uint32_t q = threadIdx.x; q < q_lim_d2; q += THREADS_EVAL) {
        const uint64_t x0 = row_base | ((uint64_t)q << 1);
        const uint64_t a0 = fasr::gl_canon(pA[3 * x0]);
        const uint64_t a1 = fasr::gl_canon(pA[3 * (x0 + 1)]);
        const uint64_t b0 = ld_bz_base<PACKED_LHA>(pBz, pHi, x0);
        const uint64_t b1 = ld_bz_base<PACKED_LHA>(pBz, pHi, x0 + 1);
        const uint64_t v0 = fasr::gl_mul(a0, b0);
        const uint64_t v1 = fasr::gl_mul(a1, b1);
        const uint64_t v2 = fasr::gl_mul(fasr::gl_sub(a1, a0), fasr::gl_sub(b1, b0));
        const ext3 esc = ld3(e_sub_c, q);
        u0 = fasr::gl_add(u0, v0);
        u1 = fasr::gl_add(u1, v1);
        u2 = fasr::gl_add(u2, v2);
        s0 = fasr::e3_add(s0, fasr::e3_scale(esc, v0));
        s1 = fasr::e3_add(s1, fasr::e3_scale(esc, v1));
        s2 = fasr::e3_add(s2, fasr::e3_scale(esc, v2));
      }
      ext3 csub = zero, cth1 = zero, cl = zero, dcl = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 4u; m++) {
        const ext3 lhs = (m == 0u) ? bt.v[0] : ((m == 1u) ? bt.v[1] : csub);
        const ext3 rhs = (m == 0u) ? ld3(e_sub_r, r)
                                   : ((m == 1u) ? ld3(e_theta_r, r)
                                                : ((m == 2u) ? lsub.v[0] : dlsub));
        const ext3 v = fasr::e3_mul(lhs, rhs);
        if (m == 0u) csub = v;
        else if (m == 1u) cth1 = v;
        else if (m == 2u) cl = v;
        else dcl = v;
      }
      const bool do_bnd = r_even && bnd < (uint64_t)Ch && threadIdx.x == (uint32_t)(bnd & (THREADS_EVAL - 1u));
      uint64_t ba = 0, bda = 0, bb = 0, bdb = 0, bom = 1ull;
      ext3 bsc = zero;
      if (do_bnd) {
        const uint64_t x0 = row_base | (bnd << 1);
        const uint64_t a0 = fasr::gl_canon(pA[3 * x0]);
        const uint64_t a1 = fasr::gl_canon(pA[3 * (x0 + 1)]);
        const uint64_t b0 = ld_bz_base<PACKED_LHA>(pBz, pHi, x0);
        const uint64_t b1 = ld_bz_base<PACKED_LHA>(pBz, pHi, x0 + 1);
        ba = a0;
        bda = fasr::gl_sub(a1, a0);
        bb = b0;
        bdb = fasr::gl_sub(b1, b0);
        bsc = ld3(e_sub_c, (uint32_t)bnd);
      }
      ext3 sv = s0, dsv = fasr::e3_sub(s1, s0);
      const ext3 ddsv = fasr::e3_add(s2, s2);
      uint64_t uv = u0, duv = fasr::gl_sub(u1, u0);
      const uint64_t dduv = fasr::gl_add(u2, u2);
#pragma unroll 1
      for (uint32_t k = 0; k < 5u; k++) {
        ext3 svk = sv;
        uint64_t uvk = uv;
        if (do_bnd) {
          const uint64_t v = fasr::gl_mul(bom, fasr::gl_mul(ba, bb));
          uvk = fasr::gl_add(uvk, v);
          svk = fasr::e3_add(svk, fasr::e3_scale(bsc, v));
          ba = fasr::gl_add(ba, bda);
          bb = fasr::gl_add(bb, bdb);
          bom = fasr::gl_add(bom, fasr::GL_P - 1ull);
        }
        const ext3 term = fasr::e3_add(fasr::e3_mul(cl, svk), fasr::e3_scale(cth1, uvk));
        st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
        sv = fasr::e3_add(sv, dsv);
        dsv = fasr::e3_add(dsv, ddsv);
        uv = fasr::gl_add(uv, duv);
        duv = fasr::gl_add(duv, dduv);
        cl = fasr::e3_add(cl, dcl);
      }
    }

    // Half 2: bt2*s1*att + s6*att*(bt3*(lo + 2^lb*hi) + bt4*mm + bt5*(att - 1)).
    // att(t) is linear and inner(t) is linear for ALL q -> att*inner is degree-2.
    {
      ext3 t0 = zero, t1 = zero, t2 = zero;
      uint64_t u0 = 0, u1 = 0;

      for (uint32_t q = threadIdx.x; q < Ch; q += THREADS_EVAL) {
        const uint64_t x0 = row_base | ((uint64_t)q << 1);
        const ext3 etc = ld3(e_tau_c, q);
        uint64_t at0 = 0, at1 = 0;
        ext3 ein0 = zero, ein1 = zero;
#pragma unroll 1
        for (uint32_t p = 0; p < 2u; p++) {
          const uint64_t x = x0 + p;
          const uint64_t atp = ld_lha_base<PACKED_LHA>(pAtt, x);
          const uint64_t lhp = fasr::gl_add(ld_lha_base<PACKED_LHA>(pLo, x),
                                            fasr::gl_mul(two_lb, ld_lha_base<PACKED_LHA>(pHi, x)));
          ext3 inp = fasr::e3_add(fasr::e3_scale(bt.v[3], lhp),
                                  fasr::e3_scale(bt.v[5], fasr::gl_sub(atp, 1ull)));
          if ((uint64_t)q > bnd || ((uint64_t)q == bnd && r_even && p == 1u)) {
            inp = fasr::e3_add(inp, bt.v[4]);
          }
          const ext3 einp = fasr::e3_mul(etc, inp);
          if (p == 0u) {
            at0 = atp;
            ein0 = einp;
          } else {
            at1 = atp;
            ein1 = einp;
          }
        }
        const ext3 dein = fasr::e3_sub(ein1, ein0);
        const uint64_t dat = fasr::gl_sub(at1, at0);
        u0 = fasr::gl_add(u0, at0);
        u1 = fasr::gl_add(u1, at1);
        t0 = fasr::e3_add(t0, fasr::e3_scale(ein0, at0));
        t1 = fasr::e3_add(t1, fasr::e3_scale(ein1, at1));
        t2 = fasr::e3_add(t2, fasr::e3_scale(dein, dat));
      }
      const ext3 ert = ld3(e_tau_r, r);
      ext3 cth2 = zero, tl = zero, dtl = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 3u; m++) {
        const ext3 lhs = (m == 0u) ? bt.v[2] : ert;
        const ext3 rhs = (m == 0u) ? ld3(e_theta_r, r) : ((m == 1u) ? ltau.v[0] : dltau);
        const ext3 v = fasr::e3_mul(lhs, rhs);
        if (m == 0u) cth2 = v;
        else if (m == 1u) tl = v;
        else dtl = v;
      }
      ext3 tv = t0, dtv = fasr::e3_sub(t1, t0);
      const ext3 ddtv = fasr::e3_add(t2, t2);
      ext3 cu = fasr::e3_scale(cth2, u0);
      const ext3 dcu = fasr::e3_sub(fasr::e3_scale(cth2, u1), cu);
#pragma unroll 1
      for (uint32_t k = 0; k < 5u; k++) {
        const ext3 term = fasr::e3_add(cu, fasr::e3_mul(tl, tv));
        st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
        tv = fasr::e3_add(tv, dtv);
        dtv = fasr::e3_add(dtv, ddtv);
        cu = fasr::e3_add(cu, dcu);
        tl = fasr::e3_add(tl, dtl);
      }
    }
  }
  cta_reduce_sh5<4u>(sh_tot, partials, (uint64_t)blockIdx.x * 5u);
}

// Helpers to load and fold one slot value at round j (j=1 base-field, j>=2 ext3).
template <bool BASE_IN>
__device__ __forceinline__ ext3 ld_fold_a(const uint64_t* s, uint64_t y, ext3 r_prev) {
  if (BASE_IN) {
    return fold_base(fasr::gl_canon(s[3 * (2 * y)]), fasr::gl_canon(s[3 * (2 * y + 1)]), r_prev);
  }
  return fold_e3(ld3(s, 2 * y), ld3(s, 2 * y + 1), r_prev);
}

template <bool BASE_IN, bool PACKED_LHA>
__device__ __forceinline__ ext3 ld_fold_bz(const uint64_t* sBz, const uint64_t* d_hi, uint64_t y, ext3 r_prev) {
  if (BASE_IN) {
    const uint64_t v0 = ld_bz_base<PACKED_LHA>(sBz, d_hi, 2 * y);
    const uint64_t v1 = ld_bz_base<PACKED_LHA>(sBz, d_hi, 2 * y + 1);
    return fold_base(v0, v1, r_prev);
  }
  return fold_e3(ld3(sBz, 2 * y), ld3(sBz, 2 * y + 1), r_prev);
}

template <bool BASE_IN, bool PACKED_LHA>
__device__ __forceinline__ ext3 ld_fold_lha(const uint64_t* sSlot, const uint64_t* d_packed, uint64_t y, ext3 r_prev) {
  if (BASE_IN) {
    const uint64_t* p = PACKED_LHA ? d_packed : sSlot;
    return fold_base(ld_lha_base<PACKED_LHA>(p, 2 * y), ld_lha_base<PACKED_LHA>(p, 2 * y + 1), r_prev);
  }
  return fold_e3(ld3(sSlot, 2 * y), ld3(sSlot, 2 * y + 1), r_prev);
}

// 7. Column rounds j = 1..nc-1 (row-per-CTA path, Ch >= THREADS_EVAL):
// Separate Half-1 and Half-2 loops, degree-2 basis, public causal skip for q > bnd.
template <bool BASE_IN, bool PACKED_LHA>
__global__ void __launch_bounds__(THREADS_EVAL, 2)
k_exp_col_row_fold_eval(const uint64_t* src, uint64_t* dst,
                        const uint64_t* d_lo, const uint64_t* d_hi, const uint64_t* d_att,
                        uint64_t L_cur, uint32_t nr, uint32_t nc, uint32_t j, uint64_t row_lo,
                        uint64_t two_lb, ext3 r_prev, ext3 sub_scale, ext3 tau_scale,
                        ExpBt bt, ExpLin5 lsub, ExpLin5 ltau,
                        const uint64_t* e_sub_r, const uint64_t* e_theta_r, const uint64_t* e_tau_r,
                        const uint64_t* e_sub_c, const uint64_t* e_tau_c, const uint64_t* mm_bnd,
                        uint64_t* partials) {
  const uint64_t L_prev = L_cur << 1;
  const uint32_t R = 1u << nr;
  const uint32_t nc_j = nc - j;
  const uint32_t Ch = 1u << (nc_j - 1u);
  const uint64_t mask_lo = (1ull << j) - 1ull;
  const ext3 one = fasr::e3_one();
  const ext3 zero = fasr::e3_zero();
  const ext3 dlsub = fasr::e3_sub(lsub.v[1], lsub.v[0]);
  const ext3 dltau = fasr::e3_sub(ltau.v[1], ltau.v[0]);

  __shared__ uint64_t sh_tot[5 * 3 * THREADS_EVAL];
  const uint32_t tbase = 5u * threadIdx.x;
#pragma unroll 1
  for (uint32_t k = 0; k < 5u; k++) st3(sh_tot, tbase + k, zero);

  for (uint32_t r = blockIdx.x; r < R; r += gridDim.x) {
    const uint64_t R_full = row_lo + r;
    const uint64_t bnd = R_full >> (j + 1u);
    const uint32_t bit_j = (uint32_t)((R_full >> j) & 1ull);
    const uint64_t row_base = (uint64_t)r << nc_j;

    // Half 1: fold & store A, Bz; degree-2 accumulation for q < bnd, skip eval for q > bnd.
    {
      const uint64_t* sA = src;
      const uint64_t* sBz = src + 3 * L_prev;
      uint64_t* dA = dst;
      uint64_t* dBz = dst + 3 * L_cur;
      ext3 S0 = zero, S1 = zero, S2 = zero;
      ext3 U0 = zero, U1 = zero, U2 = zero;

      for (uint32_t q = threadIdx.x; q < Ch; q += THREADS_EVAL) {
        const uint64_t y0 = row_base | ((uint64_t)q << 1);
        ext3 a0 = zero, a1 = zero, b0 = zero, b1 = zero;
#pragma unroll 1
        for (uint32_t m = 0; m < 4u; m++) {
          const uint64_t y = y0 + (m & 1u);
          ext3 v;
          if (BASE_IN) {
            v = (m < 2u) ? ld_fold_a<true>(sA, y, r_prev)
                         : ld_fold_bz<true, PACKED_LHA>(sBz, d_hi, y, r_prev);
          } else {
            const uint64_t* sp = (m < 2u) ? sA : sBz;
            v = fold_e3(ld3(sp, 2 * y), ld3(sp, 2 * y + 1), r_prev);
          }
          uint64_t* dp = (m < 2u) ? dA : dBz;
          st3(dp, y, v);
          if (m == 0u) a0 = v;
          else if (m == 1u) a1 = v;
          else if (m == 2u) b0 = v;
          else b1 = v;
        }

        if ((uint64_t)q < bnd) {
          const ext3 esc = ld3(e_sub_c, q);
          const ext3 da = fasr::e3_sub(a1, a0);
          const ext3 db = fasr::e3_sub(b1, b0);
#pragma unroll 1
          for (uint32_t m = 0; m < 3u; m++) {
            const ext3 am = (m == 0u) ? a0 : ((m == 1u) ? a1 : da);
            const ext3 bm = (m == 0u) ? b0 : ((m == 1u) ? b1 : db);
            ext3 pm = zero, spm = zero;
#pragma unroll 1
            for (uint32_t u = 0; u < 2u; u++) {
              const ext3 v = fasr::e3_mul((u == 0u) ? am : esc, (u == 0u) ? bm : pm);
              if (u == 0u) pm = v;
              else spm = v;
            }
            if (m == 0u) {
              U0 = fasr::e3_add(U0, pm);
              S0 = fasr::e3_add(S0, spm);
            } else if (m == 1u) {
              U1 = fasr::e3_add(U1, pm);
              S1 = fasr::e3_add(S1, spm);
            } else {
              U2 = fasr::e3_add(U2, pm);
              S2 = fasr::e3_add(S2, spm);
            }
          }
        }
      }
      const bool do_bnd = bnd < (uint64_t)Ch && threadIdx.x == (uint32_t)(bnd & (THREADS_EVAL - 1u));
      const ext3 esc_bnd = do_bnd ? ld3(e_sub_c, (uint32_t)bnd) : zero;
      const uint32_t nsetup = do_bnd ? 7u : 5u;
      ext3 bt0_sc = zero, csub = zero, cth1 = zero, cl0 = zero, dcl = zero, cf = zero, dcf = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < nsetup; m++) {
        ext3 lhs, rhs;
        if (m == 0u) { lhs = bt.v[0]; rhs = sub_scale; }
        else if (m == 1u) { lhs = bt0_sc; rhs = ld3(e_sub_r, r); }
        else if (m == 2u) { lhs = bt.v[1]; rhs = ld3(e_theta_r, r); }
        else if (m == 3u) { lhs = csub; rhs = lsub.v[0]; }
        else if (m == 4u) { lhs = csub; rhs = dlsub; }
        else if (m == 5u) { lhs = cl0; rhs = esc_bnd; }
        else { lhs = dcl; rhs = esc_bnd; }
        const ext3 v = fasr::e3_mul(lhs, rhs);
        if (m == 0u) bt0_sc = v;
        else if (m == 1u) csub = v;
        else if (m == 2u) cth1 = v;
        else if (m == 3u) cl0 = v;
        else if (m == 4u) dcl = v;
        else if (m == 5u) cf = fasr::e3_add(v, cth1);
        else dcf = v;
      }
      {
        ext3 cl = cl0;
        ext3 sv = S0, dsv = fasr::e3_sub(S1, S0);
        const ext3 ddsv = fasr::e3_add(S2, S2);
        ext3 uv = U0, duv = fasr::e3_sub(U1, U0);
        const ext3 dduv = fasr::e3_add(U2, U2);
#pragma unroll 1
        for (uint32_t k = 0; k < 5u; k++) {
          ext3 term = zero;
#pragma unroll 1
          for (uint32_t m = 0; m < 2u; m++) {
            const ext3 fac = (m == 0u) ? cl : cth1;
            const ext3 val = (m == 0u) ? sv : uv;
            term = fasr::e3_add(term, fasr::e3_mul(fac, val));
          }
          st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
          sv = fasr::e3_add(sv, dsv);
          dsv = fasr::e3_add(dsv, ddsv);
          uv = fasr::e3_add(uv, duv);
          duv = fasr::e3_add(duv, dduv);
          cl = fasr::e3_add(cl, dcl);
        }
      }
      if (do_bnd) {
        const uint64_t y0 = row_base | (bnd << 1);
        const uint64_t y1 = y0 + 1;
        const ext3 a0 = ld3(dA, y0), a1 = ld3(dA, y1);
        const ext3 b0 = ld3(dBz, y0), b1 = ld3(dBz, y1);
        const ext3 mv = ld3(mm_bnd, R_full & mask_lo);
        const ext3 mm0 = bit_j ? zero : mv;
        const ext3 mm1 = bit_j ? mv : one;
        const ext3 om0 = fasr::e3_sub(one, mm0);
        const ext3 om1 = fasr::e3_sub(one, mm1);
        const ext3 dom = fasr::e3_sub(om1, om0);
        const ext3 da = fasr::e3_sub(a1, a0);
        const ext3 db = fasr::e3_sub(b1, b0);
        ext3 a = a0, b = b0, om = om0;
#pragma unroll 1
        for (uint32_t k = 0; k < 5u; k++) {
          ext3 prod = a;
#pragma unroll 1
          for (uint32_t m = 0; m < 3u; m++) {
            const ext3 rhs = (m == 0u) ? b : ((m == 1u) ? om : cf);
            prod = fasr::e3_mul(prod, rhs);
          }
          st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), prod));
          a = fasr::e3_add(a, da);
          b = fasr::e3_add(b, db);
          om = fasr::e3_add(om, dom);
          cf = fasr::e3_add(cf, dcf);
        }
      }
    }

    // Half 2: fold & store att, lo, hi; degree-2 accumulation for ALL q.
    {
      const uint64_t* sAtt = src + 6 * L_prev;
      const uint64_t* sLo = src + 9 * L_prev;
      const uint64_t* sHi = src + 12 * L_prev;
      uint64_t* dAtt = dst + 6 * L_cur;
      uint64_t* dLo = dst + 9 * L_cur;
      uint64_t* dHi = dst + 12 * L_cur;
      ext3 T0 = zero, T1 = zero, T2 = zero;
      ext3 At0 = zero, At1 = zero;

      for (uint32_t q = threadIdx.x; q < Ch; q += THREADS_EVAL) {
        const uint64_t y0 = row_base | ((uint64_t)q << 1);
        const ext3 etc = ld3(e_tau_c, q);
        const ext3 mv = ((uint64_t)q == bnd) ? ld3(mm_bnd, R_full & mask_lo) : zero;
        ext3 at0 = zero, at1 = zero, in0 = zero, in1 = zero, ea0 = zero, ea1 = zero;
#pragma unroll 1
        for (uint32_t p = 0; p < 2u; p++) {
          const uint64_t y = y0 + p;
          ext3 lo_p = zero, hi_p = zero, at_p = zero;
#pragma unroll 1
          for (uint32_t s = 0; s < 3u; s++) {
            const uint64_t* sp = (s == 0u) ? sLo : ((s == 1u) ? sHi : sAtt);
            ext3 v;
            if (BASE_IN) {
              const uint64_t* dp_pk = (s == 0u) ? d_lo : ((s == 1u) ? d_hi : d_att);
              v = ld_fold_lha<true, PACKED_LHA>(sp, dp_pk, y, r_prev);
            } else {
              v = fold_e3(ld3(sp, 2 * y), ld3(sp, 2 * y + 1), r_prev);
            }
            uint64_t* dp = (s == 0u) ? dLo : ((s == 1u) ? dHi : dAtt);
            st3(dp, y, v);
            if (s == 0u) lo_p = v;
            else if (s == 1u) hi_p = v;
            else at_p = v;
          }
          const ext3 lh_p = fasr::e3_add(lo_p, fasr::e3_scale(hi_p, two_lb));
          const ext3 at_m1 = fasr::e3_sub(at_p, one);
          const bool need_mv = ((uint64_t)q == bnd) && (p == bit_j);
          const uint32_t nm = need_mv ? 3u : 2u;
          ext3 in_p = ((uint64_t)q > bnd || ((uint64_t)q == bnd && bit_j == 0u && p == 1u)) ? bt.v[4] : zero;
          ext3 ea_p = zero;
#pragma unroll 1
          for (uint32_t m = 0; m <= nm; m++) {
            const ext3 fac = (m == nm) ? etc : ((m == 0u) ? bt.v[3] : ((m == 1u) ? bt.v[5] : bt.v[4]));
            const ext3 val = (m == nm) ? at_p : ((m == 0u) ? lh_p : ((m == 1u) ? at_m1 : mv));
            const ext3 prod = fasr::e3_mul(fac, val);
            if (m == nm) ea_p = prod;
            else in_p = fasr::e3_add(in_p, prod);
          }
          if (p == 0u) {
            at0 = at_p;
            in0 = in_p;
            ea0 = ea_p;
          } else {
            at1 = at_p;
            in1 = in_p;
            ea1 = ea_p;
          }
        }
        At0 = fasr::e3_add(At0, at0);
        At1 = fasr::e3_add(At1, at1);
        const ext3 dea = fasr::e3_sub(ea1, ea0);
        const ext3 din = fasr::e3_sub(in1, in0);
#pragma unroll 1
        for (uint32_t m = 0; m < 3u; m++) {
          const ext3 eam = (m == 0u) ? ea0 : ((m == 1u) ? ea1 : dea);
          const ext3 inm = (m == 0u) ? in0 : ((m == 1u) ? in1 : din);
          const ext3 prod = fasr::e3_mul(eam, inm);
          if (m == 0u) T0 = fasr::e3_add(T0, prod);
          else if (m == 1u) T1 = fasr::e3_add(T1, prod);
          else T2 = fasr::e3_add(T2, prod);
        }
      }
      ext3 ctau = zero, cth2 = zero, tl = zero, dtl = zero, cu = zero, cu1 = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 6u; m++) {
        ext3 lhs, rhs;
        if (m == 0u) { lhs = tau_scale; rhs = ld3(e_tau_r, r); }
        else if (m == 1u) { lhs = bt.v[2]; rhs = ld3(e_theta_r, r); }
        else if (m == 2u) { lhs = ctau; rhs = ltau.v[0]; }
        else if (m == 3u) { lhs = ctau; rhs = dltau; }
        else if (m == 4u) { lhs = cth2; rhs = At0; }
        else { lhs = cth2; rhs = At1; }
        const ext3 v = fasr::e3_mul(lhs, rhs);
        if (m == 0u) ctau = v;
        else if (m == 1u) cth2 = v;
        else if (m == 2u) tl = v;
        else if (m == 3u) dtl = v;
        else if (m == 4u) cu = v;
        else cu1 = v;
      }
      const ext3 dcu = fasr::e3_sub(cu1, cu);
      ext3 tv = T0, dtv = fasr::e3_sub(T1, T0);
      const ext3 ddtv = fasr::e3_add(T2, T2);
#pragma unroll 1
      for (uint32_t k = 0; k < 5u; k++) {
        const ext3 term = fasr::e3_add(cu, fasr::e3_mul(tl, tv));
        st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
        tv = fasr::e3_add(tv, dtv);
        dtv = fasr::e3_add(dtv, ddtv);
        cu = fasr::e3_add(cu, dcu);
        tl = fasr::e3_add(tl, dtl);
      }
    }
  }
  cta_reduce_sh5<4u>(sh_tot, partials, (uint64_t)blockIdx.x * 5u);
}

// 8. Column rounds when Ch < THREADS_EVAL (small tail column rounds, Ch = 1..64):
// Flat pair loop with degree-2 + causal skip + single-CTA direct output when grid == 1.
template <bool BASE_IN, bool PACKED_LHA>
__global__ void __launch_bounds__(THREADS_EVAL, 2)
k_exp_col_small_fold_eval(const uint64_t* src, uint64_t* dst,
                          const uint64_t* d_lo, const uint64_t* d_hi, const uint64_t* d_att,
                          uint64_t L_cur, uint32_t nr, uint32_t nc, uint32_t j, uint64_t row_lo,
                          uint64_t two_lb, ext3 r_prev, ext3 sub_scale, ext3 tau_scale,
                          ExpBt bt, ext3 lsub0, ext3 dlsub, ext3 ltau0, ext3 dltau,
                          const uint64_t* e_sub_r, const uint64_t* e_theta_r, const uint64_t* e_tau_r,
                          const uint64_t* e_sub_c, const uint64_t* e_tau_c, const uint64_t* mm_bnd,
                          uint64_t* partials) {
  const uint64_t L_prev = L_cur << 1;
  const uint32_t nc_j = nc - j;
  const uint32_t lch = nc_j - 1u;
  const uint64_t total_pairs = L_cur >> 1;
  const uint64_t mask_lo = (1ull << j) - 1ull;
  const uint64_t mask_q = (1ull << lch) - 1ull;
  const ext3 one = fasr::e3_one();
  const ext3 zero = fasr::e3_zero();
  const ext3 bt0_sc = fasr::e3_mul(bt.v[0], sub_scale);

  const uint64_t* sA = src;
  const uint64_t* sBz = src + 3 * L_prev;
  const uint64_t* sAtt = src + 6 * L_prev;
  const uint64_t* sLo = src + 9 * L_prev;
  const uint64_t* sHi = src + 12 * L_prev;

  uint64_t* dA = dst;
  uint64_t* dBz = dst + 3 * L_cur;
  uint64_t* dAtt = dst + 6 * L_cur;
  uint64_t* dLo = dst + 9 * L_cur;
  uint64_t* dHi = dst + 12 * L_cur;

  __shared__ uint64_t sh_tot[5 * 3 * THREADS_EVAL];
  const uint32_t tbase = 5u * threadIdx.x;
#pragma unroll 1
  for (uint32_t k = 0; k < 5u; k++) st3(sh_tot, tbase + k, zero);

  const uint64_t tid = (uint64_t)blockIdx.x * THREADS_EVAL + threadIdx.x;
  const uint64_t gstride = (uint64_t)gridDim.x * THREADS_EVAL;

  // Pass 1: Half 1 (A, Bz).
  for (uint64_t pid = tid; pid < total_pairs; pid += gstride) {
    const uint64_t r = pid >> lch;
    const uint64_t q = pid & mask_q;
    const uint64_t y0 = (r << nc_j) | (q << 1);

    ext3 a0 = zero, a1 = zero, b0 = zero, b1 = zero;
#pragma unroll 1
    for (uint32_t m = 0; m < 4u; m++) {
      const uint64_t y = y0 + (m & 1u);
      ext3 v;
      if (BASE_IN) {
        v = (m < 2u) ? ld_fold_a<true>(sA, y, r_prev)
                     : ld_fold_bz<true, PACKED_LHA>(sBz, d_hi, y, r_prev);
      } else {
        const uint64_t* sp = (m < 2u) ? sA : sBz;
        v = fold_e3(ld3(sp, 2 * y), ld3(sp, 2 * y + 1), r_prev);
      }
      uint64_t* dp = (m < 2u) ? dA : dBz;
      st3(dp, y, v);
      if (m == 0u) a0 = v;
      else if (m == 1u) a1 = v;
      else if (m == 2u) b0 = v;
      else b1 = v;
    }

    const uint64_t R_full = row_lo + r;
    const uint64_t bnd = R_full >> (j + 1u);
    if (q <= bnd) {
      ext3 wsub = bt0_sc, cth1 = zero, cf = zero, dcf = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 5u; m++) {
        ext3 lhs, rhs;
        if (m == 0u) { lhs = wsub; rhs = ld3(e_sub_r, r); }
        else if (m == 1u) { lhs = wsub; rhs = ld3(e_sub_c, q); }
        else if (m == 2u) { lhs = bt.v[1]; rhs = ld3(e_theta_r, r); }
        else if (m == 3u) { lhs = wsub; rhs = lsub0; }
        else { lhs = wsub; rhs = dlsub; }
        const ext3 v = fasr::e3_mul(lhs, rhs);
        if (m < 2u) wsub = v;
        else if (m == 2u) cth1 = v;
        else if (m == 3u) cf = fasr::e3_add(v, cth1);
        else dcf = v;
      }
      const ext3 da = fasr::e3_sub(a1, a0);
      const ext3 db = fasr::e3_sub(b1, b0);
      if (q < bnd) {
        ext3 p0 = zero, p1 = zero, p2 = zero;
#pragma unroll 1
        for (uint32_t m = 0; m < 3u; m++) {
          const ext3 am = (m == 0u) ? a0 : ((m == 1u) ? a1 : da);
          const ext3 bm = (m == 0u) ? b0 : ((m == 1u) ? b1 : db);
          const ext3 pm = fasr::e3_mul(am, bm);
          if (m == 0u) p0 = pm;
          else if (m == 1u) p1 = pm;
          else p2 = pm;
        }
        ext3 pv = p0, dpv = fasr::e3_sub(p1, p0);
        const ext3 ddpv = fasr::e3_add(p2, p2);
#pragma unroll 1
        for (uint32_t k = 0; k < 5u; k++) {
          st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), fasr::e3_mul(cf, pv)));
          pv = fasr::e3_add(pv, dpv);
          dpv = fasr::e3_add(dpv, ddpv);
          cf = fasr::e3_add(cf, dcf);
        }
      } else {
        const uint32_t bit_j = (uint32_t)((R_full >> j) & 1ull);
        const ext3 mv = ld3(mm_bnd, R_full & mask_lo);
        const ext3 mm0 = bit_j ? zero : mv;
        const ext3 mm1 = bit_j ? mv : one;
        const ext3 om0 = fasr::e3_sub(one, mm0);
        const ext3 om1 = fasr::e3_sub(one, mm1);
        const ext3 dom = fasr::e3_sub(om1, om0);
        ext3 a = a0, b = b0, om = om0;
#pragma unroll 1
        for (uint32_t k = 0; k < 5u; k++) {
          ext3 prod = a;
#pragma unroll 1
          for (uint32_t m = 0; m < 3u; m++) {
            const ext3 rhs = (m == 0u) ? b : ((m == 1u) ? om : cf);
            prod = fasr::e3_mul(prod, rhs);
          }
          st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), prod));
          a = fasr::e3_add(a, da);
          b = fasr::e3_add(b, db);
          om = fasr::e3_add(om, dom);
          cf = fasr::e3_add(cf, dcf);
        }
      }
    }
  }

  // Pass 2: Half 2 (att, lo, hi).
  for (uint64_t pid = tid; pid < total_pairs; pid += gstride) {
    const uint64_t r = pid >> lch;
    const uint64_t q = pid & mask_q;
    const uint64_t y0 = (r << nc_j) | (q << 1);
    const uint64_t R_full = row_lo + r;
    const uint64_t bnd = R_full >> (j + 1u);
    const uint32_t bit_j = (uint32_t)((R_full >> j) & 1ull);
    const ext3 mv = (q == bnd) ? ld3(mm_bnd, R_full & mask_lo) : zero;

    ext3 at0 = zero, at1 = zero, in0 = zero, in1 = zero;
#pragma unroll 1
    for (uint32_t p = 0; p < 2u; p++) {
      const uint64_t y = y0 + p;
      ext3 lo_p = zero, hi_p = zero, at_p = zero;
#pragma unroll 1
      for (uint32_t s = 0; s < 3u; s++) {
        const uint64_t* sp = (s == 0u) ? sLo : ((s == 1u) ? sHi : sAtt);
        ext3 v;
        if (BASE_IN) {
          const uint64_t* dp_pk = (s == 0u) ? d_lo : ((s == 1u) ? d_hi : d_att);
          v = ld_fold_lha<true, PACKED_LHA>(sp, dp_pk, y, r_prev);
        } else {
          v = fold_e3(ld3(sp, 2 * y), ld3(sp, 2 * y + 1), r_prev);
        }
        uint64_t* dp = (s == 0u) ? dLo : ((s == 1u) ? dHi : dAtt);
        st3(dp, y, v);
        if (s == 0u) lo_p = v;
        else if (s == 1u) hi_p = v;
        else at_p = v;
      }
      const ext3 lh_p = fasr::e3_add(lo_p, fasr::e3_scale(hi_p, two_lb));
      const ext3 at_m1 = fasr::e3_sub(at_p, one);
      const bool need_mv = (q == bnd) && (p == bit_j);
      const uint32_t nm = need_mv ? 3u : 2u;
      ext3 in_p = (q > bnd || (q == bnd && bit_j == 0u && p == 1u)) ? bt.v[4] : zero;
#pragma unroll 1
      for (uint32_t m = 0; m < nm; m++) {
        const ext3 fac = (m == 0u) ? bt.v[3] : ((m == 1u) ? bt.v[5] : bt.v[4]);
        const ext3 val = (m == 0u) ? lh_p : ((m == 1u) ? at_m1 : mv);
        in_p = fasr::e3_add(in_p, fasr::e3_mul(fac, val));
      }
      if (p == 0u) {
        at0 = at_p;
        in0 = in_p;
      } else {
        at1 = at_p;
        in1 = in_p;
      }
    }

    const ext3 dat = fasr::e3_sub(at1, at0);
    const ext3 din = fasr::e3_sub(in1, in0);
    ext3 wtau = tau_scale, tf = zero, dtf = zero, cth2 = zero, lin2 = zero, dlin2 = zero;
    ext3 q0 = zero, q1 = zero, q2 = zero;
#pragma unroll 1
    for (uint32_t m = 0; m < 10u; m++) {
      ext3 lhs, rhs;
      if (m == 0u) { lhs = wtau; rhs = ld3(e_tau_r, r); }
      else if (m == 1u) { lhs = wtau; rhs = ld3(e_tau_c, q); }
      else if (m == 2u) { lhs = wtau; rhs = ltau0; }
      else if (m == 3u) { lhs = wtau; rhs = dltau; }
      else if (m == 4u) { lhs = bt.v[2]; rhs = ld3(e_theta_r, r); }
      else if (m == 5u) { lhs = cth2; rhs = at0; }
      else if (m == 6u) { lhs = cth2; rhs = dat; }
      else if (m == 7u) { lhs = at0; rhs = in0; }
      else if (m == 8u) { lhs = at1; rhs = in1; }
      else { lhs = dat; rhs = din; }
      const ext3 v = fasr::e3_mul(lhs, rhs);
      if (m < 2u) wtau = v;
      else if (m == 2u) tf = v;
      else if (m == 3u) dtf = v;
      else if (m == 4u) cth2 = v;
      else if (m == 5u) lin2 = v;
      else if (m == 6u) dlin2 = v;
      else if (m == 7u) q0 = v;
      else if (m == 8u) q1 = v;
      else q2 = v;
    }
    ext3 qv = q0, dqv = fasr::e3_sub(q1, q0);
    const ext3 ddqv = fasr::e3_add(q2, q2);
#pragma unroll 1
    for (uint32_t k = 0; k < 5u; k++) {
      const ext3 term = fasr::e3_add(lin2, fasr::e3_mul(tf, qv));
      st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
      qv = fasr::e3_add(qv, dqv);
      dqv = fasr::e3_add(dqv, ddqv);
      tf = fasr::e3_add(tf, dtf);
      lin2 = fasr::e3_add(lin2, dlin2);
    }
  }
  cta_reduce_sh5<4u>(sh_tot, partials, (uint64_t)blockIdx.x * 5u);
}

// 9. Single-CTA public state step after column round j (0..nc-1).
__global__ void k_exp_col_pub_step(uint32_t j, uint32_t nr, uint32_t nc, uint64_t row_lo,
                                   ext3 rho, ext3 sub_scale_new, ext3 tau_scale_new,
                                   const uint64_t* mm_src, uint64_t* mm_dst,
                                   const uint64_t* sub_c_src, uint64_t* sub_c_dst,
                                   const uint64_t* tau_c_src, uint64_t* tau_c_dst,
                                   const uint64_t* e_sub_r, const uint64_t* e_theta_r,
                                   const uint64_t* e_tau_r,
                                   uint64_t* s0_row, uint64_t* s1_row,
                                   uint64_t* s6_row, uint64_t* s9_row) {
  const uint32_t mlen = 1u << j;
  const ext3 one = fasr::e3_one();
  for (uint32_t lo = threadIdx.x; lo < mlen; lo += THREADS) {
    const ext3 mv = ld3(mm_src, lo);
    const ext3 v0 = fasr::e3_add(mv, fasr::e3_mul(rho, fasr::e3_sub(one, mv)));
    const ext3 v1 = fasr::e3_mul(rho, mv);
    st3(mm_dst, lo, v0);
    st3(mm_dst, lo | mlen, v1);
  }
  if (j + 1u < nc) {
    const uint32_t clen = 1u << (nc - 2u - j);
    for (uint32_t q = threadIdx.x; q < clen; q += THREADS) {
      st3(sub_c_dst, q, fasr::e3_add(ld3(sub_c_src, 2u * q), ld3(sub_c_src, 2u * q + 1u)));
      st3(tau_c_dst, q, fasr::e3_add(ld3(tau_c_src, 2u * q), ld3(tau_c_src, 2u * q + 1u)));
    }
  } else {
    __syncthreads();
    const uint32_t R = 1u << nr;
    for (uint32_t r = threadIdx.x; r < R; r += THREADS) {
      st3(s0_row, r, fasr::e3_mul(sub_scale_new, ld3(e_sub_r, r)));
      st3(s1_row, r, ld3(e_theta_r, r));
      st3(s6_row, r, fasr::e3_mul(tau_scale_new, ld3(e_tau_r, r)));
      st3(s9_row, r, ld3(mm_dst, row_lo + r));
    }
  }
}

// 10. Single-CTA row round (j = nc..n-1): 256 threads, split Half-1/Half-2, degree-2 eval.
__global__ void __launch_bounds__(THREADS, 1)
k_exp_row_fold_eval(const uint64_t* src, uint64_t* dst,
                    const uint64_t* pub_src, uint64_t* pub_dst,
                    uint32_t len_j, uint32_t pub_stride, uint32_t fold_pub,
                    uint64_t two_lb, ext3 r_prev, ExpBt bt, uint64_t* d_out) {
  const uint64_t L_cur = len_j;
  const uint64_t L_prev = L_cur << 1;
  const ext3 one = fasr::e3_one();
  const ext3 zero = fasr::e3_zero();

#pragma unroll 1
  for (uint32_t s = 0; s < 5u; s++) {
    const uint64_t* sp = src + s * 3 * L_prev;
    uint64_t* dp = dst + s * 3 * L_cur;
    for (uint32_t i = threadIdx.x; i < len_j; i += THREADS) {
      st3(dp, i, fold_e3(ld3(sp, 2u * i), ld3(sp, 2u * i + 1u), r_prev));
    }
  }
  const uint64_t* ps = pub_src;
  if (fold_pub) {
#pragma unroll 1
    for (uint32_t s = 0; s < 4u; s++) {
      const uint64_t* sp = pub_src + s * 3 * (uint64_t)pub_stride;
      uint64_t* dp = pub_dst + s * 3 * (uint64_t)pub_stride;
      for (uint32_t i = threadIdx.x; i < len_j; i += THREADS) {
        st3(dp, i, fold_e3(ld3(sp, 2u * i), ld3(sp, 2u * i + 1u), r_prev));
      }
    }
    ps = pub_dst;
  }
  __syncthreads();

  const uint64_t* pS0 = ps;
  const uint64_t* pS1 = ps + 3 * (uint64_t)pub_stride;
  const uint64_t* pS6 = ps + 6 * (uint64_t)pub_stride;
  const uint64_t* pS9 = ps + 9 * (uint64_t)pub_stride;

  const uint64_t* dA = dst;
  const uint64_t* dBz = dst + 3 * L_cur;
  const uint64_t* dAtt = dst + 6 * L_cur;
  const uint64_t* dLo = dst + 9 * L_cur;
  const uint64_t* dHi = dst + 12 * L_cur;

  const uint32_t half = len_j >> 1;
  __shared__ uint64_t sh_tot[5 * 3 * THREADS];
  const uint32_t tbase = 5u * threadIdx.x;
#pragma unroll 1
  for (uint32_t k = 0; k < 5u; k++) st3(sh_tot, tbase + k, zero);

  // Half 1: (bt0*s0 + bt1*s1) * (1 - mm) * A * Bz via two degree-2 factors.
  for (uint32_t q = threadIdx.x; q < half; q += THREADS) {
    const uint32_t y0 = 2u * q, y1 = y0 + 1u;
    ext3 cf0 = zero, cf1 = zero;
#pragma unroll 1
    for (uint32_t p = 0; p < 2u; p++) {
      const uint32_t y = y0 + p;
      ext3 cf = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 2u; m++) {
        const ext3 sv = (m == 0u) ? ld3(pS0, y) : ld3(pS1, y);
        cf = fasr::e3_add(cf, fasr::e3_mul((m == 0u) ? bt.v[0] : bt.v[1], sv));
      }
      if (p == 0u) cf0 = cf;
      else cf1 = cf;
    }
    const ext3 om0 = fasr::e3_sub(one, ld3(pS9, y0));
    const ext3 om1 = fasr::e3_sub(one, ld3(pS9, y1));
    const ext3 a0 = ld3(dA, y0), a1 = ld3(dA, y1);
    const ext3 b0 = ld3(dBz, y0), b1 = ld3(dBz, y1);
    const ext3 da = fasr::e3_sub(a1, a0), db = fasr::e3_sub(b1, b0);
    const ext3 dcf = fasr::e3_sub(cf1, cf0), dom = fasr::e3_sub(om1, om0);
    ext3 ab0 = zero, ab1 = zero, ab2 = zero;
    ext3 co0 = zero, co1 = zero, co2 = zero;
#pragma unroll 1
    for (uint32_t m = 0; m < 6u; m++) {
      ext3 lhs, rhs;
      if (m == 0u) { lhs = a0; rhs = b0; }
      else if (m == 1u) { lhs = a1; rhs = b1; }
      else if (m == 2u) { lhs = da; rhs = db; }
      else if (m == 3u) { lhs = cf0; rhs = om0; }
      else if (m == 4u) { lhs = cf1; rhs = om1; }
      else { lhs = dcf; rhs = dom; }
      const ext3 pm = fasr::e3_mul(lhs, rhs);
      if (m == 0u) ab0 = pm;
      else if (m == 1u) ab1 = pm;
      else if (m == 2u) ab2 = pm;
      else if (m == 3u) co0 = pm;
      else if (m == 4u) co1 = pm;
      else co2 = pm;
    }
    ext3 abv = ab0, dabv = fasr::e3_sub(ab1, ab0);
    const ext3 ddabv = fasr::e3_add(ab2, ab2);
    ext3 cov = co0, dcov = fasr::e3_sub(co1, co0);
    const ext3 ddcov = fasr::e3_add(co2, co2);
#pragma unroll 1
    for (uint32_t k = 0; k < 5u; k++) {
      st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), fasr::e3_mul(cov, abv)));
      abv = fasr::e3_add(abv, dabv);
      dabv = fasr::e3_add(dabv, ddabv);
      cov = fasr::e3_add(cov, dcov);
      dcov = fasr::e3_add(dcov, ddcov);
    }
  }

  // Half 2: bt2*s1*att + s6*att*inner via degree-2 factors.
  for (uint32_t q = threadIdx.x; q < half; q += THREADS) {
    const uint32_t y0 = 2u * q, y1 = y0 + 1u;
    const ext3 s6_0 = ld3(pS6, y0), s6_1 = ld3(pS6, y1);
    ext3 at0 = zero, at1 = zero, in0 = zero, in1 = zero, c1_0 = zero, c1_1 = zero;
#pragma unroll 1
    for (uint32_t p = 0; p < 2u; p++) {
      const uint32_t y = y0 + p;
      const ext3 at_p = ld3(dAtt, y);
      const ext3 lh_p = fasr::e3_add(ld3(dLo, y), fasr::e3_scale(ld3(dHi, y), two_lb));
      const ext3 mm_p = ld3(pS9, y);
      const ext3 s1_p = ld3(pS1, y);
      const ext3 at_m1 = fasr::e3_sub(at_p, one);
      ext3 in_p = zero, c1_p = zero;
#pragma unroll 1
      for (uint32_t m = 0; m < 4u; m++) {
        const ext3 fac = (m == 0u) ? bt.v[3]
                                   : ((m == 1u) ? bt.v[4]
                                                : ((m == 2u) ? bt.v[5] : bt.v[2]));
        const ext3 val = (m == 0u) ? lh_p
                                   : ((m == 1u) ? mm_p
                                                : ((m == 2u) ? at_m1 : s1_p));
        const ext3 prod = fasr::e3_mul(fac, val);
        if (m < 3u) in_p = fasr::e3_add(in_p, prod);
        else c1_p = prod;
      }
      if (p == 0u) {
        at0 = at_p;
        in0 = in_p;
        c1_0 = c1_p;
      } else {
        at1 = at_p;
        in1 = in_p;
        c1_1 = c1_p;
      }
    }
    const ext3 dat = fasr::e3_sub(at1, at0);
    const ext3 dc1 = fasr::e3_sub(c1_1, c1_0);
    const ext3 din = fasr::e3_sub(in1, in0);
    ext3 ac0 = zero, ac1 = zero, ac2 = zero;
    ext3 q0 = zero, q1 = zero, q2 = zero;
#pragma unroll 1
    for (uint32_t m = 0; m < 6u; m++) {
      const uint32_t idx = (m < 3u) ? m : (m - 3u);
      const ext3 am = (idx == 0u) ? at0 : ((idx == 1u) ? at1 : dat);
      const ext3 bm = (m == 0u) ? c1_0
                                : ((m == 1u) ? c1_1
                                             : ((m == 2u) ? dc1
                                                          : ((m == 3u) ? in0
                                                                       : ((m == 4u) ? in1 : din))));
      const ext3 pm = fasr::e3_mul(am, bm);
      if (m == 0u) ac0 = pm;
      else if (m == 1u) ac1 = pm;
      else if (m == 2u) ac2 = pm;
      else if (m == 3u) q0 = pm;
      else if (m == 4u) q1 = pm;
      else q2 = pm;
    }
    ext3 acv = ac0, dacv = fasr::e3_sub(ac1, ac0);
    const ext3 ddacv = fasr::e3_add(ac2, ac2);
    ext3 qv = q0, dqv = fasr::e3_sub(q1, q0);
    const ext3 ddqv = fasr::e3_add(q2, q2);
    const ext3 ds6 = fasr::e3_sub(s6_1, s6_0);
    ext3 s6 = s6_0;
#pragma unroll 1
    for (uint32_t k = 0; k < 5u; k++) {
      const ext3 term = fasr::e3_add(acv, fasr::e3_mul(s6, qv));
      st3(sh_tot, tbase + k, fasr::e3_add(ld3(sh_tot, tbase + k), term));
      acv = fasr::e3_add(acv, dacv);
      dacv = fasr::e3_add(dacv, ddacv);
      qv = fasr::e3_add(qv, dqv);
      dqv = fasr::e3_add(dqv, ddqv);
      s6 = fasr::e3_add(s6, ds6);
    }
  }
  cta_reduce_sh5<8u>(sh_tot, d_out, 0);
}

// 11. Single-CTA final fold of T0..T4 (len=2) + optional smax MLE into d_out[0..5].
__global__ void k_exp_finals_smax(const uint64_t* src, ext3 r_last,
                                  const uint64_t* smax, ExpPt rho_r, uint32_t nr,
                                  uint64_t* d_out) {
  if (threadIdx.x < 5u) {
    const uint64_t* sp = src + (uint64_t)threadIdx.x * 6u;
    st3(d_out, threadIdx.x, fold_e3(ld3(sp, 0), ld3(sp, 1), r_last));
  }
  if (smax) {
    const uint32_t R = 1u << nr;
    ext3 acc = fasr::e3_zero();
    for (uint32_t r = threadIdx.x; r < R; r += THREADS) {
      acc = fasr::e3_add(acc, fasr::e3_scale(eq_bits(rho_r, nr, r), fasr::gl_canon(smax[r])));
    }
    cta_reduce_1(acc, d_out, 5);
  }
}

static int load_pt(const uint64_t* w, uint32_t n, ExpPt* out) {
  if (n > MAX_BITS) return -11;
  for (uint32_t i = 0; i < n; i++) {
    if (!canon3(w + 3 * i)) return -11;
    out->c[3 * i] = w[3 * i];
    out->c[3 * i + 1] = w[3 * i + 1];
    out->c[3 * i + 2] = w[3 * i + 2];
  }
  return 0;
}

static int load_bt(const uint64_t* w, ExpBt* out) {
  for (uint32_t i = 0; i < 6; i++) {
    if (!canon3(w + 3 * i)) return -11;
    out->v[i] = e3_of(w + 3 * i);
  }
  return 0;
}

static void build_lin5(ext3 z, ExpLin5* out) {
  const ext3 v0 = fasr::e3_sub(fasr::e3_one(), z);
  const ext3 v1 = z;
  const ext3 d = fasr::e3_sub(v1, v0);
  out->v[0] = v0;
  out->v[1] = v1;
  out->v[2] = fasr::e3_add(v1, d);
  out->v[3] = fasr::e3_add(out->v[2], d);
  out->v[4] = fasr::e3_add(out->v[3], d);
}

static uint32_t blocks_for(uint64_t items) {
  uint64_t b = (items + THREADS - 1u) / THREADS;
  if (b < 1u) b = 1u;
  return (uint32_t)(b > MAX_BLOCKS ? MAX_BLOCKS : b);
}

// T-SC1 launch-log ids (< M_PUSH_ACC = 100 in s2ak3_e3.cu; 0 collisions with 1..44).
constexpr uint32_t K_EXPF_SPLIT_INIT = 50;
constexpr uint32_t K_EXPF_SPLIT_DOT = 51;
constexpr uint32_t K_EXPF_MLE3_DOT = 52;
constexpr uint32_t K_EXPF_REDUCE_OUT = 53;
constexpr uint32_t K_EXPF_INIT_PUB = 54;
constexpr uint32_t K_EXPF_R0_UNPACKED = 55;
constexpr uint32_t K_EXPF_R0_PACKED = 56;
constexpr uint32_t K_EXPF_COL_ROW = 57;
constexpr uint32_t K_EXPF_COL_ROW_J1 = 58;
constexpr uint32_t K_EXPF_COL_ROW_J1_PACKED = 59;
constexpr uint32_t K_EXPF_COL_SMALL = 60;
constexpr uint32_t K_EXPF_COL_SMALL_J1 = 61;
constexpr uint32_t K_EXPF_COL_SMALL_J1_PACKED = 62;
constexpr uint32_t K_EXPF_COL_PUB_STEP = 63;
constexpr uint32_t K_EXPF_ROW_FOLD_EVAL = 64;
constexpr uint32_t K_EXPF_FINALS_SMAX = 65;

}  // namespace ak3expf

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c);

using namespace ak3expf;

extern "C" int zkml_1to1_expf_pin_alloc(uint32_t nwords, uint64_t** out) {
  (void)cudaGetLastError();
  if (!out || nwords == 0u) return -12;
  void* p = nullptr;
  cudaError_t e = cudaHostAlloc(&p, (size_t)nwords * sizeof(uint64_t), cudaHostAllocDefault);
  if (e != cudaSuccess) return (int)e;
  memset(p, 0, (size_t)nwords * sizeof(uint64_t));
  *out = (uint64_t*)p;
  return 0;
}

extern "C" int zkml_1to1_expf_pin_free(uint64_t* p, uint32_t nwords) {
  (void)cudaGetLastError();
  if (!p) return 0;
  volatile uint64_t* vp = (volatile uint64_t*)p;
  for (uint32_t i = 0; i < nwords; i++) vp[i] = 0;
  return (int)cudaFreeHost(p);
}

extern "C" int zkml_1to1_expf_d2h_sync(const uint64_t* d_src, uint64_t* h_dst,
                                       uint64_t* h_pin, uint32_t nwords, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!d_src || !h_dst || nwords == 0u) return -12;
  cudaStream_t s = (cudaStream_t)st;
  const size_t bytes = (size_t)nwords * sizeof(uint64_t);
  uint64_t* stage = h_pin ? h_pin : h_dst;
  cudaError_t e = cudaMemcpyAsync(stage, d_src, bytes, cudaMemcpyDeviceToHost, s);
  if (e == cudaSuccess) e = cudaStreamSynchronize(s);
  if (e != cudaSuccess) {
    if (h_pin) {
      volatile uint64_t* vp = (volatile uint64_t*)h_pin;
      for (uint32_t i = 0; i < nwords; i++) vp[i] = 0;
    }
    return (int)e;
  }
  if (h_pin) {
    memcpy(h_dst, h_pin, bytes);
    volatile uint64_t* vp = (volatile uint64_t*)h_pin;
    for (uint32_t i = 0; i < nwords; i++) vp[i] = 0;
  }
  return 0;
}

extern "C" int zkml_1to1_expf_split_dot(const uint64_t* sub, uint32_t nr, uint32_t nc,
                                        const uint64_t* w, const uint64_t* e,
                                        uint64_t* e_r, uint64_t* e_c,
                                        uint64_t* partials, uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!sub || !w || !e || !e_r || !e_c || !partials || !out) return -12;
  if (nr > MAX_BITS || nc > MAX_BITS || !canon3(w)) return -11;
  ExpPt z_c{}, z_r{};
  int rc = load_pt(sub, nc, &z_c);
  if (rc) return rc;
  rc = load_pt(sub + 3 * nc, nr, &z_r);
  if (rc) return rc;
  const uint32_t R = 1u << nr;
  const uint32_t C = 1u << nc;
  const uint32_t gi = blocks_for(R > C ? R : C);
  cudaStream_t s = (cudaStream_t)st;
  zkml_1to1_ak3_log_ext(K_EXPF_SPLIT_INIT, gi, THREADS, 0);
  k_exp_split_init<<<gi, THREADS, 0, s>>>(z_r, nr, z_c, nc, e3_of(w), e_r, e_c);
  const uint32_t gd = R > MAX_BLOCKS ? MAX_BLOCKS : R;
  zkml_1to1_ak3_log_ext(K_EXPF_SPLIT_DOT, gd, THREADS, 0);
  k_exp_split_dot<<<gd, THREADS, 0, s>>>(e, e_r, e_c, nr, nc, partials);
  zkml_1to1_ak3_log_ext(K_EXPF_REDUCE_OUT, 1, THREADS, 0);
  k_exp_reduce_out<<<1, THREADS, 0, s>>>(partials, gd, 1u, out);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_mle3_dot(const uint64_t* pt, uint32_t nr, uint32_t nc,
                                       const uint64_t* b0, const uint64_t* b1, const uint64_t* b2,
                                       uint64_t* e_r, uint64_t* e_c,
                                       uint64_t* partials, uint64_t* out3, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!pt || !b0 || !b1 || !b2 || !e_r || !e_c || !partials || !out3) return -12;
  if (nr > MAX_BITS || nc > MAX_BITS) return -11;
  ExpPt z_c{}, z_r{};
  int rc = load_pt(pt, nc, &z_c);
  if (rc) return rc;
  rc = load_pt(pt + 3 * nc, nr, &z_r);
  if (rc) return rc;
  const uint32_t R = 1u << nr;
  const uint32_t C = 1u << nc;
  const uint32_t gi = blocks_for(R > C ? R : C);
  cudaStream_t s = (cudaStream_t)st;
  zkml_1to1_ak3_log_ext(K_EXPF_SPLIT_INIT, gi, THREADS, 0);
  k_exp_split_init<<<gi, THREADS, 0, s>>>(z_r, nr, z_c, nc, fasr::e3_one(), e_r, e_c);
  const uint32_t gd = R > MAX_BLOCKS ? MAX_BLOCKS : R;
  zkml_1to1_ak3_log_ext(K_EXPF_MLE3_DOT, gd, THREADS, 0);
  k_exp_mle3_dot<<<gd, THREADS, 0, s>>>(b0, b1, b2, e_r, e_c, nr, nc, partials);
  zkml_1to1_ak3_log_ext(K_EXPF_REDUCE_OUT, 1, THREADS, 0);
  k_exp_reduce_out<<<1, THREADS, 0, s>>>(partials, gd, 3u, out3);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_init_pub(const uint64_t* sub, const uint64_t* theta,
                                       const uint64_t* tau, const uint64_t* w,
                                       uint32_t nr, uint32_t nc,
                                       uint64_t* e_sub_r, uint64_t* e_theta_r, uint64_t* e_tau_r,
                                       uint64_t* e_sub_c, uint64_t* e_tau_c, uint64_t* mm_bnd,
                                       void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!sub || !theta || !tau || !w || !e_sub_r || !e_theta_r || !e_tau_r ||
      !e_sub_c || !e_tau_c || !mm_bnd) return -12;
  if (nr < 1u || nc < 2u || nr > MAX_BITS || nc > MAX_BITS || !canon3(w)) return -11;
  ExpPt sub_r{}, sub_c1{}, th{}, tau_r{}, tau_c1{};
  int rc = load_pt(sub + 3 * nc, nr, &sub_r);
  if (rc) return rc;
  rc = load_pt(sub + 3, nc - 1u, &sub_c1);
  if (rc) return rc;
  rc = load_pt(theta, nr, &th);
  if (rc) return rc;
  rc = load_pt(tau + 3 * nc, nr, &tau_r);
  if (rc) return rc;
  rc = load_pt(tau + 3, nc - 1u, &tau_c1);
  if (rc) return rc;
  const uint32_t R = 1u << nr;
  const uint32_t Ch = 1u << (nc - 1u);
  const uint32_t gi = blocks_for(R > Ch ? R : Ch);
  zkml_1to1_ak3_log_ext(K_EXPF_INIT_PUB, gi, THREADS, 0);
  k_exp_init_pub<<<gi, THREADS, 0, (cudaStream_t)st>>>(
      sub_r, sub_c1, th, tau_r, tau_c1, e3_of(w), nr, nc,
      e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_r0(const uint64_t* buf_a,
                                 const uint64_t* d_lo, const uint64_t* d_hi, const uint64_t* d_att,
                                 uint32_t nr, uint32_t nc,
                                 uint64_t row_lo, uint64_t two_lb,
                                 const uint64_t* bt_w, const uint64_t* sub0, const uint64_t* tau0,
                                 const uint64_t* e_sub_r, const uint64_t* e_theta_r,
                                 const uint64_t* e_tau_r, const uint64_t* e_sub_c,
                                 const uint64_t* e_tau_c, uint64_t* partials,
                                 uint64_t* d_out, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!buf_a || !bt_w || !sub0 || !tau0 || !e_sub_r || !e_theta_r || !e_tau_r ||
      !e_sub_c || !e_tau_c || !partials || !d_out) return -12;
  if ((d_lo || d_hi || d_att) && (!d_lo || !d_hi || !d_att)) return -12;
  if (nr < 1u || nc < 2u || nr > MAX_BITS || nc > MAX_BITS ||
      two_lb >= fasr::GL_P || !canon3(sub0) || !canon3(tau0)) return -11;
  ExpBt bt{};
  int rc = load_bt(bt_w, &bt);
  if (rc) return rc;
  ExpLin5 lsub{}, ltau{};
  build_lin5(e3_of(sub0), &lsub);
  build_lin5(e3_of(tau0), &ltau);
  const uint64_t L = 1ull << (nr + nc);
  const uint32_t R = 1u << nr;
  const uint32_t g = R > MAX_BLOCKS ? MAX_BLOCKS : R;
  cudaStream_t s = (cudaStream_t)st;
  uint64_t* out_dst = (g == 1u) ? d_out : partials;
  if (d_lo) {
    zkml_1to1_ak3_log_ext(K_EXPF_R0_PACKED, g, THREADS_EVAL, 0);
    k_exp_r0<true><<<g, THREADS_EVAL, 0, s>>>(buf_a, d_lo, d_hi, d_att, L, nr, nc, row_lo, two_lb, bt, lsub, ltau,
                                              e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, out_dst);
  } else {
    zkml_1to1_ak3_log_ext(K_EXPF_R0_UNPACKED, g, THREADS_EVAL, 0);
    k_exp_r0<false><<<g, THREADS_EVAL, 0, s>>>(buf_a, nullptr, nullptr, nullptr, L, nr, nc, row_lo, two_lb, bt, lsub, ltau,
                                               e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, out_dst);
  }
  if (g > 1u) {
    zkml_1to1_ak3_log_ext(K_EXPF_REDUCE_OUT, 1, THREADS, 0);
    k_exp_reduce_out<<<1, THREADS, 0, s>>>(partials, g, 5u, d_out);
  }
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_col_round(const uint64_t* src, uint64_t* dst,
                                        const uint64_t* d_lo, const uint64_t* d_hi, const uint64_t* d_att,
                                        uint32_t nr, uint32_t nc, uint32_t j,
                                        uint64_t row_lo, uint64_t two_lb,
                                        const uint64_t* r_prev, const uint64_t* sub_scale,
                                        const uint64_t* tau_scale, const uint64_t* bt_w,
                                        const uint64_t* sub_j, const uint64_t* tau_j,
                                        const uint64_t* e_sub_r, const uint64_t* e_theta_r,
                                        const uint64_t* e_tau_r, const uint64_t* e_sub_c,
                                        const uint64_t* e_tau_c, const uint64_t* mm_bnd,
                                        uint64_t* partials, uint64_t* d_out, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!src || !dst || !r_prev || !sub_scale || !tau_scale || !bt_w || !sub_j || !tau_j ||
      !e_sub_r || !e_theta_r || !e_tau_r || !e_sub_c || !e_tau_c || !mm_bnd ||
      !partials || !d_out) return -12;
  if ((d_lo || d_hi || d_att) && (!d_lo || !d_hi || !d_att)) return -12;
  if (nr < 1u || nc < 2u || j < 1u || j >= nc || nr > MAX_BITS || nc > MAX_BITS ||
      two_lb >= fasr::GL_P || !canon3(r_prev) || !canon3(sub_scale) ||
      !canon3(tau_scale) || !canon3(sub_j) || !canon3(tau_j)) return -11;
  ExpBt bt{};
  int rc = load_bt(bt_w, &bt);
  if (rc) return rc;
  const uint64_t L_cur = 1ull << (nr + nc - j);
  const uint32_t R = 1u << nr;
  const uint32_t Ch = 1u << (nc - j - 1u);
  const bool packed = (j == 1u && d_lo != nullptr);
  cudaStream_t s = (cudaStream_t)st;

  if (Ch >= THREADS_EVAL) {
    ExpLin5 lsub{}, ltau{};
    build_lin5(e3_of(sub_j), &lsub);
    build_lin5(e3_of(tau_j), &ltau);
    const uint32_t g = R > MAX_BLOCKS ? MAX_BLOCKS : R;
    uint64_t* out_dst = (g == 1u) ? d_out : partials;
    if (j == 1u) {
      if (packed) {
        zkml_1to1_ak3_log_ext(K_EXPF_COL_ROW_J1_PACKED, g, THREADS_EVAL, 0);
        k_exp_col_row_fold_eval<true, true><<<g, THREADS_EVAL, 0, s>>>(
            src, dst, d_lo, d_hi, d_att, L_cur, nr, nc, j, row_lo, two_lb,
            e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt, lsub, ltau,
            e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
      } else {
        zkml_1to1_ak3_log_ext(K_EXPF_COL_ROW_J1, g, THREADS_EVAL, 0);
        k_exp_col_row_fold_eval<true, false><<<g, THREADS_EVAL, 0, s>>>(
            src, dst, nullptr, nullptr, nullptr, L_cur, nr, nc, j, row_lo, two_lb,
            e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt, lsub, ltau,
            e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
      }
    } else {
      zkml_1to1_ak3_log_ext(K_EXPF_COL_ROW, g, THREADS_EVAL, 0);
      k_exp_col_row_fold_eval<false, false><<<g, THREADS_EVAL, 0, s>>>(
          src, dst, nullptr, nullptr, nullptr, L_cur, nr, nc, j, row_lo, two_lb,
          e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt, lsub, ltau,
          e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
    }
    if (g > 1u) {
      zkml_1to1_ak3_log_ext(K_EXPF_REDUCE_OUT, 1, THREADS, 0);
      k_exp_reduce_out<<<1, THREADS, 0, s>>>(partials, g, 5u, d_out);
    }
  } else {
    const ext3 zs = e3_of(sub_j);
    const ext3 lsub0 = fasr::e3_sub(fasr::e3_one(), zs);
    const ext3 dlsub = fasr::e3_sub(zs, lsub0);
    const ext3 zt = e3_of(tau_j);
    const ext3 ltau0 = fasr::e3_sub(fasr::e3_one(), zt);
    const ext3 dltau = fasr::e3_sub(zt, ltau0);
    const uint64_t half_c = L_cur >> 1;
    uint32_t g;
    if (half_c <= 1024ull) {
      g = 1u;
    } else {
      uint64_t gb = (half_c + THREADS_EVAL - 1u) / THREADS_EVAL;
      g = (uint32_t)(gb > MAX_BLOCKS ? MAX_BLOCKS : gb);
    }
    uint64_t* out_dst = (g == 1u) ? d_out : partials;
    if (j == 1u) {
      if (packed) {
        zkml_1to1_ak3_log_ext(K_EXPF_COL_SMALL_J1_PACKED, g, THREADS_EVAL, 0);
        k_exp_col_small_fold_eval<true, true><<<g, THREADS_EVAL, 0, s>>>(
            src, dst, d_lo, d_hi, d_att, L_cur, nr, nc, j, row_lo, two_lb,
            e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt,
            lsub0, dlsub, ltau0, dltau,
            e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
      } else {
        zkml_1to1_ak3_log_ext(K_EXPF_COL_SMALL_J1, g, THREADS_EVAL, 0);
        k_exp_col_small_fold_eval<true, false><<<g, THREADS_EVAL, 0, s>>>(
            src, dst, nullptr, nullptr, nullptr, L_cur, nr, nc, j, row_lo, two_lb,
            e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt,
            lsub0, dlsub, ltau0, dltau,
            e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
      }
    } else {
      zkml_1to1_ak3_log_ext(K_EXPF_COL_SMALL, g, THREADS_EVAL, 0);
      k_exp_col_small_fold_eval<false, false><<<g, THREADS_EVAL, 0, s>>>(
          src, dst, nullptr, nullptr, nullptr, L_cur, nr, nc, j, row_lo, two_lb,
          e3_of(r_prev), e3_of(sub_scale), e3_of(tau_scale), bt,
          lsub0, dlsub, ltau0, dltau,
          e_sub_r, e_theta_r, e_tau_r, e_sub_c, e_tau_c, mm_bnd, out_dst);
    }
    if (g > 1u) {
      zkml_1to1_ak3_log_ext(K_EXPF_REDUCE_OUT, 1, THREADS, 0);
      k_exp_reduce_out<<<1, THREADS, 0, s>>>(partials, g, 5u, d_out);
    }
  }
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_col_pub_step(uint32_t j, uint32_t nr, uint32_t nc, uint64_t row_lo,
                                           const uint64_t* rho, const uint64_t* sub_scale_new,
                                           const uint64_t* tau_scale_new,
                                           const uint64_t* mm_src, uint64_t* mm_dst,
                                           const uint64_t* sub_c_src, uint64_t* sub_c_dst,
                                           const uint64_t* tau_c_src, uint64_t* tau_c_dst,
                                           const uint64_t* e_sub_r, const uint64_t* e_theta_r,
                                           const uint64_t* e_tau_r,
                                           uint64_t* s0_row, uint64_t* s1_row,
                                           uint64_t* s6_row, uint64_t* s9_row, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!rho || !sub_scale_new || !tau_scale_new || !mm_src || !mm_dst) return -12;
  if (j >= nc || nr < 1u || nc < 2u || nr > MAX_BITS || nc > MAX_BITS ||
      !canon3(rho) || !canon3(sub_scale_new) || !canon3(tau_scale_new)) return -11;
  if (j + 1u < nc) {
    if (!sub_c_src || !sub_c_dst || !tau_c_src || !tau_c_dst) return -12;
  } else {
    if (!e_sub_r || !e_theta_r || !e_tau_r || !s0_row || !s1_row || !s6_row || !s9_row) return -12;
  }
  zkml_1to1_ak3_log_ext(K_EXPF_COL_PUB_STEP, 1, THREADS, 0);
  k_exp_col_pub_step<<<1, THREADS, 0, (cudaStream_t)st>>>(
      j, nr, nc, row_lo, e3_of(rho), e3_of(sub_scale_new), e3_of(tau_scale_new),
      mm_src, mm_dst, sub_c_src, sub_c_dst, tau_c_src, tau_c_dst,
      e_sub_r, e_theta_r, e_tau_r, s0_row, s1_row, s6_row, s9_row);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_row_round(const uint64_t* src, uint64_t* dst,
                                        const uint64_t* pub_src, uint64_t* pub_dst,
                                        uint32_t len_j, uint32_t pub_stride, uint32_t fold_pub,
                                        uint64_t two_lb, const uint64_t* r_prev,
                                        const uint64_t* bt_w, uint64_t* d_out, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!src || !dst || !pub_src || (fold_pub && !pub_dst) || !r_prev || !bt_w || !d_out) return -12;
  if (len_j < 2u || (len_j & (len_j - 1u)) != 0u || len_j > pub_stride ||
      two_lb >= fasr::GL_P || !canon3(r_prev)) return -11;
  ExpBt bt{};
  int rc = load_bt(bt_w, &bt);
  if (rc) return rc;
  zkml_1to1_ak3_log_ext(K_EXPF_ROW_FOLD_EVAL, 1, THREADS, 0);
  k_exp_row_fold_eval<<<1, THREADS, 0, (cudaStream_t)st>>>(
      src, dst, pub_src, pub_dst, len_j, pub_stride, fold_pub,
      two_lb, e3_of(r_prev), bt, d_out);
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_expf_finals_smax(const uint64_t* src, const uint64_t* r_last,
                                          const uint64_t* smax, const uint64_t* rho_r,
                                          uint32_t nr, uint64_t* d_out, void* st) {
  (void)cudaGetLastError();
  if (!valid_stream(st)) return -10;
  if (!src || !r_last || !d_out || (smax && !rho_r)) return -12;
  if (!canon3(r_last) || nr > MAX_BITS) return -11;
  ExpPt pr{};
  if (smax) {
    int rc = load_pt(rho_r, nr, &pr);
    if (rc) return rc;
  }
  zkml_1to1_ak3_log_ext(K_EXPF_FINALS_SMAX, 1, THREADS, 0);
  k_exp_finals_smax<<<1, THREADS, 0, (cudaStream_t)st>>>(
      src, e3_of(r_last), smax, pr, nr, d_out);
  return (int)cudaGetLastError();
}
