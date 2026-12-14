// MSC mask values of 1 masked instance (spec 11.6 (d)): keyed_hash(seed,
// "fasr.sc.mask.v1\0" || u32 space || u32 instance || u64 c) as a LE u256 mod p,
// c = 3 (D_j + e) + t (d0 D7). Same primitive as pad_value, other kind tag.
#ifndef C2P_MSC_CUH
#define C2P_MSC_CUH
#include "c2p_open.cuh"

namespace c2p {

// "fasr.sc.mask.v1\0" as LE u32 words.
constexpr uint32_t MSC_TAG0 = 0x72736166u, MSC_TAG1 = 0x2e63732eu, MSC_TAG2 = 0x6b73616du, MSC_TAG3 = 0x0031762eu;

// Value of the label kind `tag` (16 B as 4 LE words) || u32 a || u32 b || u64 c.
__device__ __forceinline__ uint64_t kind_value(const uint32_t seed[8], const uint32_t tag[4], uint32_t a, uint32_t b,
                                               uint64_t c) {
  uint32_t m[16] = {tag[0], tag[1], tag[2], tag[3], a, b, (uint32_t)c, (uint32_t)(c >> 32),
                    0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t h[8];
  cmp8(seed, m, 32, fasr::B3_KEYED_HASH | fasr::B3_CHUNK_START | fasr::B3_CHUNK_END | fasr::B3_ROOT, h);
  uint64_t r = fasr::gl_canon(((uint64_t)h[7] << 32) | h[6]);
  for (int k = 2; k >= 0; k--) r = fasr::gl_reduce(r, ((uint64_t)h[2 * k + 1] << 32) | h[2 * k]);
  return r;
}

__device__ __forceinline__ uint64_t msc_mask_value_in(const uint32_t seed[8], uint32_t space, uint32_t inst,
                                                      uint64_t c) {
  const uint32_t tag[4] = {MSC_TAG0, MSC_TAG1, MSC_TAG2, MSC_TAG3};
  return kind_value(seed, tag, space, inst, c);
}

__device__ __forceinline__ uint64_t msc_mask_value(const uint32_t seed[8], uint32_t inst, uint64_t c) {
  return msc_mask_value_in(seed, 0u, inst, c);
}

// out[u] = value(space, inst, c0 + u) for u < n: the flat counter of d0 D7.
__global__ void k_msc_masks_c(uint64_t* out, const uint32_t* seedp, uint32_t space, uint32_t inst, uint64_t c0,
                              uint64_t n) {
  const uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (u >= n) return;
  uint32_t seed[8];
  for (int i = 0; i < 8; i++) seed[i] = seedp[i];
  out[u] = msc_mask_value_in(seed, space, inst, c0 + u);
}

// out[9 j + 3 e + t] for rounds j < k of instance `inst`.
__global__ void k_msc_masks(uint64_t* out, const uint32_t* seedp, uint32_t inst, uint32_t k) {
  const uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (u >= 9 * (uint64_t)k) return;
  uint32_t seed[8];
  for (int i = 0; i < 8; i++) seed[i] = seedp[i];
  const uint64_t j = u / 9, e = (u % 9) / 3, t = u % 3;
  out[u] = msc_mask_value(seed, inst, 3 * (j * 3 + e) + t);
}

// Scatter of 1 unit's round-mask blocks into a device slot (d0 D13, D17 R-B): the word of counter
// c = 3 (D_j + e) + t goes to slot[base_j + cell_in_block(d_j, e, t)]. tab = [deg | base | cstart]
// (3 x n_rounds u32, shape only, no secret); the mask words never leave the device.
__global__ void k_msc_scatter(uint64_t* slot, const uint32_t* seedp, uint32_t space, uint32_t inst,
                              const uint32_t* tab, uint32_t n_rounds, uint64_t n) {
  const uint64_t c = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (c >= n) return;
  const uint32_t *deg = tab, *base = tab + n_rounds, *cs = tab + 2 * n_rounds;
  uint32_t lo = 0, hi = n_rounds;  // last j with cs[j] <= c
  while (hi - lo > 1) {
    uint32_t mid = (lo + hi) / 2;
    if (cs[mid] <= c) lo = mid; else hi = mid;
  }
  const uint32_t rel = (uint32_t)(c - cs[lo]), e = rel / 3, t = rel % 3, d = deg[lo];
  uint32_t pos = (d == 2) ? (e == 2 ? 3u : e) + 4 * t : (d == 3 ? e + 4 * t : e + 8 * t);
  uint32_t seed[8];
  for (int i = 0; i < 8; i++) seed[i] = seedp[i];
  slot[base[lo] + pos] = msc_mask_value_in(seed, space, inst, c);
}

// FT blinding cells of 1 stack (d0 D6 fasr.zf.ftbl.v1, D17 R-C): c_u (w = 0) and d_u (w = 1), 3
// coordinates, label (space, f, 3 (2 u + w) + t), cell frame + u + 2^k (w + 2 t). Written from
// the seed on the device; never read back. `tag` = "fasr.zf.ftbl.v1\0" as 4 LE words.
__global__ void k_ftbl_scatter(uint64_t* slot, const uint32_t* seedp, uint32_t t0, uint32_t t1, uint32_t t2,
                               uint32_t t3, uint32_t space, uint32_t f, uint32_t k, uint32_t frame) {
  const uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i >= 6ull << k) return;
  const uint64_t u = i / 6, w = (i / 3) % 2, t = i % 3;
  const uint32_t tag[4] = {t0, t1, t2, t3};
  uint32_t seed[8];
  for (int q = 0; q < 8; q++) seed[q] = seedp[q];
  slot[frame + u + (1ull << k) * (w + 2 * t)] = kind_value(seed, tag, space, f, 3 * (2 * u + w) + t);
}

// Scalar group cells (d0 v7 D6 fasr.zf.scal.v1, D8, D14, D17 R-S): scalar q of the opening O is the
// 4-cell group at base + 4 q; cells 0..2 = value(label (space, q, t)), cell 3 = 0. thread i writes
// group q0 + i / 4, cell i % 4; the branch is on the thread index (public), never on a value. The
// words are written from the seed on the device and never read back. `tag` = "fasr.zf.scal.v1\0".
__global__ void k_scal_scatter(uint64_t* slot, const uint32_t* seedp, uint32_t t0, uint32_t t1, uint32_t t2,
                               uint32_t t3, uint32_t space, uint32_t q0, uint32_t nq, uint32_t base) {
  const uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i >= 4ull * nq) return;
  const uint64_t q = (uint64_t)q0 + (i >> 2);
  const uint32_t t = (uint32_t)(i & 3);
  uint64_t v = 0;
  if (t < 3) {
    const uint32_t tag[4] = {t0, t1, t2, t3};
    uint32_t seed[8];
    for (int k = 0; k < 8; k++) seed[k] = seedp[k];
    v = kind_value(seed, tag, space, (uint32_t)q, t);
  }
  slot[base + 4ull * q + t] = v;
}

// Masked rowscale final (d0 D3, D8, D14): A = V + m kappa(r_t), kappa(Y) = Y (1 - Y), element i of
// v / r_t / a (3 words, coordinate 0 first) for scalar group q0 + i. m = cells 4 q + t, t = 0..2 of
// the slot at `base` (the secret never leaves the device); r_t is public. a == v is allowed (each
// thread reads its own element before it writes it). No branch or index depends on a value.
__global__ void k_scal_masked_final(const uint64_t* slot, uint32_t base, uint32_t q0, uint32_t nq, const uint64_t* v,
                                    const uint64_t* r_t, uint64_t* a) {
  const uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i >= nq) return;
  const uint64_t* mc = slot + base + 4ull * (q0 + i);
  const ext3 m = {mc[0], mc[1], mc[2]};
  const ext3 r = {r_t[3 * i], r_t[3 * i + 1], r_t[3 * i + 2]};
  const ext3 x = {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
  const ext3 o = fasr::e3_add(x, e3_mul(m, e3_mul(r, e3_sub(fasr::e3_one(), r))));
  a[3 * i] = o.c0;
  a[3 * i + 1] = o.c1;
  a[3 * i + 2] = o.c2;
}

}  // namespace c2p
#endif
