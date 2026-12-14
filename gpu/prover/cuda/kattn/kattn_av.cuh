// K-ATTN s2: exact av = e V from E4M3 codes after k_pass1; needs kattn_s1.cu.
#pragma once

namespace kattn {

constexpr uint32_t E_AVFRAC = 32u;  // av not an integer at frac vf
constexpr int VRS = 64;             // V tile row: 64 keys in MMA k order

struct alignas(16) SmemAv {
  int8_t k[NPL][TN][RSB];
  union {
    int8_t q[NPL][TM][RSB];  // read once into registers
    int8_t v[NPL][KD][VRS];  // per key tile, [plane][d][permuted key]
  } u;
  uint32_t tj[TJ_MAX];
  int64_t smax[TM];
};

// Byte of key jl in a V tile row: the MMA k slot of its score (design_s2).
__host__ __device__ inline uint32_t vperm_off(uint32_t jl) {
  const uint32_t h2 = jl >> 5, c = jl & 31u, nf = c >> 3, t = (c & 7u) >> 1;
  return 16u * t + 8u * h2 + 4u * (nf >> 1) + 2u * (nf & 1u) + (c & 1u);
}

// v codes [mat][row][KD] -> planes [mat][NPL][tile][KD][VRS]; pad keys 0.
__global__ void k_decode_v(const uint8_t* codes, uint32_t mats, uint32_t rows, uint32_t rows_pad,
                           int8_t* planes, uint32_t* err) {
  const uint64_t per = uint64_t(rows_pad) * KD;
  const uint64_t n = uint64_t(mats) * per;
  uint32_t nan = 0;
  for (uint64_t x = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t mt = x / per, rem = x % per, j = rem / KD, d = rem % KD;
    int32_t v = 0;
    if (j < rows) v = e4m3_x512(codes[mt * uint64_t(rows) * KD + rem], nan);
    const int32_t d0 = ((v + 128) & 255) - 128;
    const int32_t v1 = (v - d0) >> 8;
    const int32_t d1 = ((v1 + 128) & 255) - 128;
    const int32_t d2 = (v1 - d1) >> 8;
    const uint64_t off = (j / TN) * (uint64_t(KD) * VRS) + d * VRS + vperm_off(uint32_t(j % TN));
    int8_t* base = planes + mt * NPL * per + off;
    base[0] = int8_t(d0);
    base[per] = int8_t(d1);
    base[2 * per] = int8_t(d2);
  }
  if (nan) atomicOr(err, E_NAN);
}

__device__ __forceinline__ void mma_u8s8(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ void load_a_q(const int8_t (*q)[TM][RSB], uint32_t (&a)[NPL][2][4]) {
  const int w = threadIdx.x >> 5, gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
#pragma unroll
  for (int p = 0; p < NPL; p++)
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      uint2 x0 = *reinterpret_cast<const uint2*>(&q[p][16 * w + gid][32 * ks + 8 * tig]);
      uint2 x1 = *reinterpret_cast<const uint2*>(&q[p][16 * w + gid + 8][32 * ks + 8 * tig]);
      a[p][ks][0] = x0.x;
      a[p][ks][1] = x1.x;
      a[p][ks][2] = x0.y;
      a[p][ks][3] = x1.y;
    }
}

// 16 x 8 scores as L + 2^16 H by Horner digit groups (int32 bounds: design_s2).
__device__ __forceinline__ void frag_scores(const int8_t (*k)[TN][RSB], const uint32_t (&a)[NPL][2][4],
                                            int f8, int64_t (&sc)[4]) {
  const int gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
  {
    uint2 b[NPL][2];
#pragma unroll
    for (int j = 0; j < NPL; j++)
#pragma unroll
      for (int ks = 0; ks < 2; ks++)
        b[j][ks] = *reinterpret_cast<const uint2*>(&k[j][f8 * 8 + gid][32 * ks + 8 * tig]);
    int32_t hh[4] = {0, 0, 0, 0}, ll[4] = {0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ks++) mma_s8(hh, a[2][ks], b[2][ks].x, b[2][ks].y);
#pragma unroll
    for (int r = 0; r < 4; r++) hh[r] *= 256;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      mma_s8(hh, a[1][ks], b[2][ks].x, b[2][ks].y);
      mma_s8(hh, a[2][ks], b[1][ks].x, b[1][ks].y);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) hh[r] *= 256;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      mma_s8(hh, a[0][ks], b[2][ks].x, b[2][ks].y);
      mma_s8(hh, a[1][ks], b[1][ks].x, b[1][ks].y);
      mma_s8(hh, a[2][ks], b[0][ks].x, b[0][ks].y);
      mma_s8(ll, a[0][ks], b[1][ks].x, b[1][ks].y);
      mma_s8(ll, a[1][ks], b[0][ks].x, b[0][ks].y);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) ll[r] *= 256;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) mma_s8(ll, a[0][ks], b[0][ks].x, b[0][ks].y);
#pragma unroll
    for (int r = 0; r < 4; r++) sc[r] = int64_t(ll[r]) + int64_t(hh[r]) * 65536;
  }
}

template <bool PROD>
__device__ __forceinline__ uint32_t tabexp_t(const uint32_t* tj, const Cfg& cf, uint32_t lo, uint32_t t30,
                                             uint32_t t31) {
  return PROD ? tabexp_prod(tj, lo, t30, t31) : tabexp_u32(tj, cf, lo);
}

// Bytes 0, 1, 2 of 4 words a, b, c, d as 3 words [a_k, b_k, c_k, d_k].
__device__ __forceinline__ void pack3(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t& p0,
                                      uint32_t& p1, uint32_t& p2) {
  const uint32_t t0 = __byte_perm(a, b, 0x5140), t1 = __byte_perm(c, d, 0x5140);
  p0 = __byte_perm(t0, t1, 0x5410);
  p1 = __byte_perm(t0, t1, 0x7632);
  p2 = __byte_perm(__byte_perm(a, b, 0x0062), __byte_perm(c, d, 0x0062), 0x5410);
}

// x 2^-9 mod p of a canonical x: (x + m p) / 2^9 with m = -x mod 2^9.
__device__ __forceinline__ uint64_t gl_div512(uint64_t x) {
  const uint64_t m = (512u - (x & 511u)) & 511u;
  const uint64_t t = x + m, s = m << 32;
  const uint64_t lo = t - s, hi = m - (t < s ? 1u : 0u);
  return (lo >> 9) | (hi << 55);
}

// av9(i, d) = sum_{j <= i} e(i, j) v(j, d); 1 CTA = 64 rows of 1 head.
template <bool PROD>
__global__ void __launch_bounds__(THREADS) k_av(uint32_t ns, Cfg cf, uint32_t H, uint32_t KV, uint32_t vf,
                                                const int8_t* qpl, const int8_t* kpl, const int8_t* vpl,
                                                uint32_t rows_pad, const uint32_t* tj,
                                                const uint64_t* smax_col, int64_t* av_int,
                                                uint64_t* av_field, uint64_t* denoms, uint32_t* err) {
  __shared__ SmemAv sm;
  const uint32_t S = 1u << ns, T = rows_pad / TM;
  const uint32_t tt = T - 1 - blockIdx.x, h = blockIdx.y, g = h / (H / KV);
  const uint64_t per = uint64_t(rows_pad) * KD;
  const int8_t* qh = qpl + uint64_t(h) * NPL * per + uint64_t(tt) * TM * KD;
  const int8_t* kg = kpl + uint64_t(g) * NPL * per;
  const int8_t* vg = vpl + uint64_t(g) * NPL * per;
  const int w = threadIdx.x >> 5, gid = (threadIdx.x & 31) >> 2, tig = threadIdx.x & 3;
  for (uint32_t x = threadIdx.x; x < (cf.steps << cf.db); x += THREADS) sm.tj[x] = tj[x];
  for (uint32_t r = threadIdx.x; r < TM; r += THREADS) {
    const uint32_t i = tt * TM + r;
    sm.smax[r] = i < S ? centred(smax_col[uint64_t(i) + (uint64_t(h) << ns)]) : 0;
  }
  load_tile(sm.u.q, qh, per);
  __syncthreads();
  uint32_t a[NPL][2][4];
  load_a_q(sm.u.q, a);
  const uint32_t lr0 = 16 * w + gid, rows[2] = {tt * TM + lr0, tt * TM + lr0 + 8};
  const int64_t smv[2] = {sm.smax[lr0], sm.smax[lr0 + 8]};
  const uint32_t lb = PROD ? 25u : cf.lb, lomask = (1u << lb) - 1u;
  const uint32_t t30 = sm.tj[768], t31 = sm.tj[769];
  int64_t acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++)
#pragma unroll
    for (int r = 0; r < 4; r++) acc[n][r] = 0;
  uint64_t dsum[2] = {0, 0};
  uint32_t flags = 0;
  for (uint32_t ct = 0; ct <= tt; ct++) {
    __syncthreads();
    load_tile(sm.k, kg + uint64_t(ct) * TN * KD, per);
    for (int ch = threadIdx.x; ch < NPL * KD * VRS / 16; ch += THREADS) {
      const int p = ch / (KD * VRS / 16), rem = ch % (KD * VRS / 16);
      const uint4 v = *reinterpret_cast<const uint4*>(vg + p * per + uint64_t(ct) * KD * VRS + rem * 16);
      *reinterpret_cast<uint4*>(&sm.u.v[p][0][0] + rem * 16) = v;
    }
    __syncthreads();
    uint32_t ae[NPL][2][4];
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) {
      uint32_t ev[NFH][4];
#pragma unroll
      for (int nf = 0; nf < NFH; nf++) {
        int64_t sc[4];
        frag_scores(sm.k, a, h2 * NFH + nf, sc);
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const uint32_t i = rows[r >> 1];
          const uint32_t c = ct * TN + h2 * 32 + nf * 8 + 2 * tig + (r & 1);
          const bool live = i < S && c <= i;
          const int64_t u = smv[r >> 1] - sc[r];
          flags |= (live && u < 0) ? E_SPAN : 0u;
          const bool hz = live && (uint64_t(u) >> lb) == 0;
          const uint32_t ta = tabexp_t<PROD>(sm.tj, cf, uint32_t(u) & lomask, t30, t31);
          ev[nf][r] = hz ? ta : 0u;
          dsum[r >> 1] += ev[nf][r];
        }
      }
      pack3(ev[0][0], ev[0][1], ev[1][0], ev[1][1], ae[0][h2][0], ae[1][h2][0], ae[2][h2][0]);
      pack3(ev[0][2], ev[0][3], ev[1][2], ev[1][3], ae[0][h2][1], ae[1][h2][1], ae[2][h2][1]);
      pack3(ev[2][0], ev[2][1], ev[3][0], ev[3][1], ae[0][h2][2], ae[1][h2][2], ae[2][h2][2]);
      pack3(ev[2][2], ev[2][3], ev[3][2], ev[3][3], ae[0][h2][3], ae[1][h2][3], ae[2][h2][3]);
    }
    // av: H = (G4 256 + G3) 256 + G2, L = G1 256 + G0 over 64 keys.
#pragma unroll
    for (int nd = 0; nd < 8; nd++) {
      uint4 bv[NPL];
#pragma unroll
      for (int p = 0; p < NPL; p++) bv[p] = *reinterpret_cast<const uint4*>(&sm.u.v[p][nd * 8 + gid][16 * tig]);
      int32_t hh[4] = {0, 0, 0, 0}, ll[4] = {0, 0, 0, 0};
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++)
        mma_u8s8(hh, ae[2][h2], h2 ? bv[2].z : bv[2].x, h2 ? bv[2].w : bv[2].y);
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] *= 256;
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++) {
        mma_u8s8(hh, ae[1][h2], h2 ? bv[2].z : bv[2].x, h2 ? bv[2].w : bv[2].y);
        mma_u8s8(hh, ae[2][h2], h2 ? bv[1].z : bv[1].x, h2 ? bv[1].w : bv[1].y);
      }
#pragma unroll
      for (int r = 0; r < 4; r++) hh[r] *= 256;
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++) {
        mma_u8s8(hh, ae[0][h2], h2 ? bv[2].z : bv[2].x, h2 ? bv[2].w : bv[2].y);
        mma_u8s8(hh, ae[1][h2], h2 ? bv[1].z : bv[1].x, h2 ? bv[1].w : bv[1].y);
        mma_u8s8(hh, ae[2][h2], h2 ? bv[0].z : bv[0].x, h2 ? bv[0].w : bv[0].y);
        mma_u8s8(ll, ae[0][h2], h2 ? bv[1].z : bv[1].x, h2 ? bv[1].w : bv[1].y);
        mma_u8s8(ll, ae[1][h2], h2 ? bv[0].z : bv[0].x, h2 ? bv[0].w : bv[0].y);
      }
#pragma unroll
      for (int r = 0; r < 4; r++) ll[r] *= 256;
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++)
        mma_u8s8(ll, ae[0][h2], h2 ? bv[0].z : bv[0].x, h2 ? bv[0].w : bv[0].y);
#pragma unroll
      for (int r = 0; r < 4; r++) acc[nd][r] += int64_t(ll[r]) + int64_t(hh[r]) * 65536;
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) dsum[k] += __shfl_xor_sync(0xFFFFFFFFu, dsum[k], x);
    if (tig == 0 && rows[k] < S) {
      flags |= dsum[k] >= GL_P ? E_DENOM : 0u;
      if (denoms) denoms[(uint64_t(h) << ns) + rows[k]] = dsum[k] < GL_P ? dsum[k] : 0;
    }
  }
  const int sh = 9 - int(vf);
  const int64_t low = (int64_t(1) << sh) - 1;
#pragma unroll
  for (int nd = 0; nd < 8; nd++)
#pragma unroll
    for (int k = 0; k < 2; k++) {
      if (rows[k] >= S) continue;
      const int64_t x0 = acc[nd][2 * k], x1 = acc[nd][2 * k + 1];
      const uint64_t o = ((uint64_t(h) << ns) + rows[k]) * KD + nd * 8 + 2 * tig;
      if (av_int) flags |= ((x0 & low) | (x1 & low)) ? E_AVFRAC : 0u;
      if (av_int) *reinterpret_cast<longlong2*>(av_int + o) = make_longlong2(x0 >> sh, x1 >> sh);
      if (av_field)
        *reinterpret_cast<ulonglong2*>(av_field + o) =
            make_ulonglong2(gl_div512(to_field(x0)), gl_div512(to_field(x1)));
    }
  if (flags) atomicOr(err, flags);
}

}  // namespace kattn
