// AK3 device transcript (GPU-TX2): launch wrappers of fasr/tx.cuh. Skeleton
// step A0: no Rust caller yet; the kernels and their KATs are in fasr/tx.cuh
// and fasr/tx_check.cu. rc -10 stream, -11 params, -12 null.
#include <cuda_runtime.h>
#include <stdint.h>

// Same PTX carry chains as s2ak3_e3.cu (the header form KAT3 gates).
#define FASR_E3_PTX 1
#include "fasr_gen/ext3.cuh"
#include "fasr/tx.cuh"

namespace aktx {
using fasr::ext3;
constexpr uint32_t THREADS = 256;
constexpr uint32_t MAX_BLOCKS = 1024;
constexpr uint32_t DEG_MAX = 4;
constexpr uint32_t MONO_WORDS = 5;
constexpr uint32_t K_FINAL_TX = 15;
constexpr uint32_t K_TAIL_LOOP = 16;

__device__ __forceinline__ ext3 ld3(const uint64_t* p, uint64_t i) { return ext3{p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
__device__ __forceinline__ void st3(uint64_t* p, uint64_t i, ext3 v) {
  p[3 * i] = v.c0;
  p[3 * i + 1] = v.c1;
  p[3 * i + 2] = v.c2;
}

// Warp-shuffle + 8-warp block reduction of acc[0..D] into poly_sh and poly_out.
template <uint32_t D>
__device__ __forceinline__ void reduce_to_poly(const ext3 acc[D + 1], uint64_t* wsh,
                                               uint64_t* poly_sh, uint64_t* poly_out) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
#pragma unroll
  for (uint32_t t = 0; t <= D; t++) {
    ext3 v = acc[t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, off);
      v = fasr::e3_add(v, o);
    }
    if (lane == 0u) st3(wsh, t * 8u + wid, v);
  }
  __syncthreads();
  if (wid <= D) {
    ext3 v = (lane < 8u) ? ld3(wsh, wid * 8u + lane) : fasr::e3_zero();
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, off);
      v = fasr::e3_add(v, o);
    }
    if (lane == 0u) {
      st3(poly_sh, wid, v);
      st3(poly_out, wid, v);
    }
  }
  __syncthreads();
}

// Fused k_final + k_tx_round: reduces partials[0..nblocks*(d+1)) into out[0..d]
// and immediately absorbs/squeezes the round polynomial from shared memory.
__global__ void k_final_tx_round(const uint64_t* partials, uint32_t nblocks, uint32_t d,
                                 fasr::TxKeys k, fasr::TxState* st, fasr::TxTag tr, fasr::TxTag tc,
                                 uint64_t* out, uint64_t* chal, uint32_t* err) {
  const uint32_t nw = 3u * (d + 1u);
  if (d > DEG_MAX || tr.n > fasr::TX_TAG_MAX || tc.n > fasr::TX_TAG_MAX ||
      42u + tr.n + 8u * nw > fasr::TX_MAX_IN) {
    if (threadIdx.x == 0u) *err |= 1u;
    return;
  }
  __shared__ uint64_t wsh[3 * (DEG_MAX + 1) * 8];
  __shared__ uint64_t poly_sh[3 * (DEG_MAX + 1)];
  __shared__ uint32_t sbuf[256], s_cur[8], s_mid[8], s_tr[16], s_tc[16];
  __shared__ uint64_t s_idx;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wid = tid >> 5;
  if (tid < 8u) s_cur[tid] = ((const uint32_t*)st->s)[tid];
  if (tid == 0u) {
    s_idx = st->idx;
    fasr::tx_stage_tag(tr, s_tr);
    fasr::tx_stage_tag(tc, s_tc);
  }
  for (uint32_t t = 0; t <= d; t++) {
    ext3 acc = fasr::e3_zero();
    for (uint32_t b = tid; b < nblocks; b += THREADS)
      acc = fasr::e3_add(acc, ld3(partials, (uint64_t)b * (d + 1u) + t));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ext3 o;
      o.c0 = __shfl_down_sync(0xFFFFFFFFu, acc.c0, off);
      o.c1 = __shfl_down_sync(0xFFFFFFFFu, acc.c1, off);
      o.c2 = __shfl_down_sync(0xFFFFFFFFu, acc.c2, off);
      acc = fasr::e3_add(acc, o);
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
      v = fasr::e3_add(v, o);
    }
    if (lane == 0u) {
      st3(poly_sh, wid, v);
      st3(out, wid, v);
    }
  }
  __syncthreads();
  const uint64_t idx = s_idx;
  fasr::tx_round_smem_state(k, s_cur, idx, s_tr, tr.n, s_tc, tc.n, poly_sh, nw, sbuf, s_mid, chal);
  if (tid < 8u) ((uint32_t*)st->s)[tid] = s_cur[tid];
  if (tid == 0u) st->idx = idx + 1ull;
}

// 1-block fused tail loop for small L: runs sc_round + tx_round + fold_dev for
// all remaining rounds down to L == 1 and copies finals in one launch.
template <uint32_t D>
__global__ void __launch_bounds__(THREADS, 1) k_ak3_tail_loop(
    uint64_t* buf0, uint64_t* buf1, uint64_t L0, uint32_t ntab,
    const uint64_t* prog, uint32_t nmono,
    fasr::TxKeys k, fasr::TxState* st, fasr::TxTag tr, fasr::TxTag tc,
    uint64_t* rlog, uint64_t* chals, uint64_t* finals, uint32_t* err) {
  const uint32_t nw = 3u * (D + 1u);
  if (tr.n > fasr::TX_TAG_MAX || tc.n > fasr::TX_TAG_MAX ||
      42u + tr.n + 8u * nw > fasr::TX_MAX_IN) {
    if (threadIdx.x == 0u) *err |= 1u;
    return;
  }
  __shared__ uint64_t wsh[3 * (D + 1) * 8];
  __shared__ uint64_t poly_sh[3 * (D + 1)];
  __shared__ uint64_t chal_sh[3];
  __shared__ uint32_t sbuf[256], s_cur[8], s_mid[8], s_tr[16], s_tc[16];
  __shared__ uint64_t s_idx;
  const uint32_t tid = threadIdx.x;
  if (tid < 8u) s_cur[tid] = ((const uint32_t*)st->s)[tid];
  if (tid == 0u) {
    s_idx = st->idx;
    fasr::tx_stage_tag(tr, s_tr);
    fasr::tx_stage_tag(tc, s_tc);
  }
  __syncthreads();
  uint64_t idx = s_idx;
  uint64_t* cur = buf0;
  uint64_t* nxt = buf1;
  uint64_t L = L0;
  uint32_t round = 0u;
  while (L > 1ull) {
    const uint64_t h = L >> 1;
    const uint32_t lh = (uint32_t)(__ffsll((long long)h) - 1);
    const uint32_t lty = lh < 8u ? lh : 8u;
    const uint64_t ny = 1ull << lty;
    const uint64_t ty = tid & (ny - 1ull);
    const uint64_t nrow = (uint64_t)THREADS >> lty;
    ext3 acc[D + 1];
#pragma unroll
    for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_zero();
    for (uint64_t m = tid >> lty; m < nmono; m += nrow) {
      const uint64_t* mo = prog + MONO_WORDS * m;
      const uint32_t deg = (uint32_t)(mo[3] & 0xFFu);
      const uint64_t ids = mo[4];
      ext3 sub[D + 1];
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) sub[t] = fasr::e3_zero();
      for (uint64_t y = ty; y < h; y += ny) {
        ext3 pr[D + 1];
#pragma unroll
        for (uint32_t t = 0; t <= D; t++) pr[t] = fasr::e3_one();
        for (uint32_t j = 0; j < deg; j++) {
          const uint64_t* T = cur + 3ull * L * ((ids >> (16u * j)) & 0xFFFFu);
          const ext3 lo = ld3(T, 2ull * y), hi = ld3(T, 2ull * y + 1ull);
          const ext3 df = fasr::e3_sub(hi, lo);
          ext3 v = hi;
          pr[0] = (j == 0u) ? lo : fasr::e3_mul(pr[0], lo);
          if (D >= 1u) pr[1] = (j == 0u) ? hi : fasr::e3_mul(pr[1], hi);
#pragma unroll
          for (uint32_t t = 2; t <= D; t++) {
            v = fasr::e3_add(v, df);
            pr[t] = (j == 0u) ? v : fasr::e3_mul(pr[t], v);
          }
        }
#pragma unroll
        for (uint32_t t = 0; t <= D; t++) sub[t] = fasr::e3_add(sub[t], pr[t]);
      }
      const ext3 c = ext3{mo[0], mo[1], mo[2]};
#pragma unroll
      for (uint32_t t = 0; t <= D; t++) acc[t] = fasr::e3_add(acc[t], fasr::e3_mul(c, sub[t]));
    }
    reduce_to_poly<D>(acc, wsh, poly_sh, rlog + (uint64_t)round * nw);
    fasr::tx_round_smem_state(k, s_cur, idx, s_tr, tr.n, s_tc, tc.n, poly_sh, nw, sbuf, s_mid, chal_sh);
    if (tid < 3u) chals[3ull * round + tid] = chal_sh[tid];
    const ext3 r_ch = ld3(chal_sh, 0);
    const uint64_t nf = h * ntab;
    for (uint64_t i = tid; i < nf; i += THREADS) {
      const uint64_t tk = i >> lh, y = i & (h - 1ull);
      const ext3 lo = ld3(cur, tk * L + 2ull * y);
      const ext3 hi = ld3(cur, tk * L + 2ull * y + 1ull);
      st3(nxt, tk * h + y, fasr::e3_add(lo, fasr::e3_mul(r_ch, fasr::e3_sub(hi, lo))));
    }
    uint64_t* tmp = cur;
    cur = nxt;
    nxt = tmp;
    L = h;
    idx += 1ull;
    round += 1u;
    __syncthreads();
  }
  for (uint32_t t = tid; t < ntab; t += THREADS) st3(finals, t, ld3(cur, t));
  if (tid < 8u) ((uint32_t*)st->s)[tid] = s_cur[tid];
  if (tid == 0u) st->idx = idx;
}

// k_fold of s2ak3_e3.cu with r read from device memory (3 canonical words).
__global__ void k_fold_dev(const uint64_t* in, uint64_t L, uint32_t ntab, const uint64_t* rd, uint64_t* out) {
  const ext3 r = ld3(rd, 0);
  const uint64_t h = L / 2, n = h * ntab;
  const uint32_t lh = __ffsll((long long)h) - 1;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    const uint64_t k = i >> lh, y = i & (h - 1);
    ext3 lo = ld3(in, k * L + 2 * y), hi = ld3(in, k * L + 2 * y + 1);
    st3(out, k * h + y, fasr::e3_add(lo, fasr::e3_mul(r, fasr::e3_sub(hi, lo))));
  }
}
}  // namespace aktx

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c);

// 96 bytes: the 3 context keys (absorb, challenge, ratchet), host only.
extern "C" int zkml_1to1_ak3_tx_keys(uint8_t* out96) {
  (void)cudaGetLastError();
  if (!out96) return -12;
  fasr::TxKeys k;
  fasr::tx_keys_init(k);
  for (int i = 0; i < 24; i++) {
    const uint32_t w = i < 8 ? k.absorb[i] : i < 16 ? k.challenge[i - 8] : k.ratchet[i - 16];
    for (int j = 0; j < 4; j++) out96[4 * i + j] = (uint8_t)(w >> (8 * j));
  }
  return 0;
}

static bool tx_tag(const uint8_t* b, uint32_t n, fasr::TxTag* t) {
  if (n > fasr::TX_TAG_MAX || (n && !b)) return false;
  for (uint32_t i = 0; i < fasr::TX_TAG_MAX; i++) t->b[i] = i < n ? b[i] : 0;
  t->n = n;
  return true;
}

static fasr::TxKeys tx_keys_from_bytes(const uint8_t* keys96) {
  fasr::TxKeys k;
  for (int i = 0; i < 24; i++) {
    uint32_t w = 0;
    for (int j = 0; j < 4; j++) w |= (uint32_t)keys96[4 * i + j] << (8 * j);
    (i < 8 ? k.absorb[i] : i < 16 ? k.challenge[i - 8] : k.ratchet[i - 16]) = w;
  }
  return k;
}

// One round: absorb poly (nw canonical words) under `tr`, 3 coordinates under
// `tc` into chal; state (40 B) in device memory; err one u32 in device memory.
extern "C" int zkml_1to1_ak3_tx_round(const uint8_t* keys96, void* state, const uint8_t* tr, uint32_t trn,
                                      const uint8_t* tc, uint32_t tcn, const uint64_t* poly, uint32_t nw,
                                      uint64_t* chal, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!keys96 || !state || !poly || !chal || !err) return -12;
  fasr::TxTag a, b;
  if (!tx_tag(tr, trn, &a) || !tx_tag(tc, tcn, &b) || nw == 0 || nw > 60) return -11;
  fasr::TxKeys k = tx_keys_from_bytes(keys96);
  fasr::k_tx_round<<<1, 4, 0, (cudaStream_t)st>>>(k, (fasr::TxState*)state, a, b, poly, nw, chal, err);
  return (int)cudaGetLastError();
}

// Fused final reduction + transcript round: reduces `nblocks` partials into `out`
// and runs the BLAKE3 absorb + squeeze + ratchet in one launch.
extern "C" int zkml_1to1_ak3_final_tx_round(const uint64_t* partials, uint32_t nblocks, uint32_t d,
                                            const uint8_t* keys96, void* state, const uint8_t* tr, uint32_t trn,
                                            const uint8_t* tc, uint32_t tcn, uint64_t* out, uint64_t* chal,
                                            uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (!partials || !keys96 || !state || !out || !chal || !err) return -12;
  fasr::TxTag a, b;
  if (d > aktx::DEG_MAX || nblocks == 0 || !tx_tag(tr, trn, &a) || !tx_tag(tc, tcn, &b)) return -11;
  fasr::TxKeys k = tx_keys_from_bytes(keys96);
  zkml_1to1_ak3_log_ext(aktx::K_FINAL_TX, 1, aktx::THREADS, 0);
  aktx::k_final_tx_round<<<1, aktx::THREADS, 0, (cudaStream_t)st>>>(
      partials, nblocks, d, k, (fasr::TxState*)state, a, b, out, chal, err);
  return (int)cudaGetLastError();
}

// 1-block fused tail loop for all remaining rounds from L0 down to 1.
extern "C" int zkml_1to1_ak3_tail_loop(uint64_t* buf0, uint64_t* buf1, uint64_t L0, uint32_t ntab,
                                       const uint64_t* prog, uint32_t nmono, uint32_t d,
                                       const uint8_t* keys96, void* state, const uint8_t* tr, uint32_t trn,
                                       const uint8_t* tc, uint32_t tcn, uint64_t* rlog, uint64_t* chals,
                                       uint64_t* finals, uint32_t* err, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (d > aktx::DEG_MAX || L0 < 2 || (L0 & (L0 - 1)) || ntab == 0 || ntab > 0xFFFF) return -11;
  if (!buf0 || !buf1 || !keys96 || !state || !rlog || !chals || !finals || !err || (nmono && !prog)) return -12;
  fasr::TxTag a, b;
  if (!tx_tag(tr, trn, &a) || !tx_tag(tc, tcn, &b)) return -11;
  fasr::TxKeys k = tx_keys_from_bytes(keys96);
  cudaStream_t s = (cudaStream_t)st;
  zkml_1to1_ak3_log_ext(aktx::K_TAIL_LOOP, 1, aktx::THREADS, 0);
  switch (d) {
    case 0: aktx::k_ak3_tail_loop<0><<<1, aktx::THREADS, 0, s>>>(buf0, buf1, L0, ntab, prog, nmono, k, (fasr::TxState*)state, a, b, rlog, chals, finals, err); break;
    case 1: aktx::k_ak3_tail_loop<1><<<1, aktx::THREADS, 0, s>>>(buf0, buf1, L0, ntab, prog, nmono, k, (fasr::TxState*)state, a, b, rlog, chals, finals, err); break;
    case 2: aktx::k_ak3_tail_loop<2><<<1, aktx::THREADS, 0, s>>>(buf0, buf1, L0, ntab, prog, nmono, k, (fasr::TxState*)state, a, b, rlog, chals, finals, err); break;
    case 3: aktx::k_ak3_tail_loop<3><<<1, aktx::THREADS, 0, s>>>(buf0, buf1, L0, ntab, prog, nmono, k, (fasr::TxState*)state, a, b, rlog, chals, finals, err); break;
    default: aktx::k_ak3_tail_loop<4><<<1, aktx::THREADS, 0, s>>>(buf0, buf1, L0, ntab, prog, nmono, k, (fasr::TxState*)state, a, b, rlog, chals, finals, err); break;
  }
  return (int)cudaGetLastError();
}

// Bind variable 0 of every table with r from device memory `rd` (3 words).
extern "C" int zkml_1to1_ak3_fold_dev(const uint64_t* in, uint64_t L, uint32_t ntab, const uint64_t* rd,
                                      uint64_t* out, void* st) {
  (void)cudaGetLastError();
  if (!st) return -10;
  if (L < 2 || (L & (L - 1)) || ntab == 0) return -11;
  if (!in || !rd || !out) return -12;
  const uint64_t n = (L / 2) * ntab;
  uint64_t g = (n + aktx::THREADS - 1) / aktx::THREADS;
  if (g > aktx::MAX_BLOCKS) g = aktx::MAX_BLOCKS;
  aktx::k_fold_dev<<<(unsigned)g, aktx::THREADS, 0, (cudaStream_t)st>>>(in, L, ntab, rd, out);
  return (int)cudaGetLastError();
}
