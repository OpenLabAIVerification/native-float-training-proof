// fasr-cuda tx.cuh: the typed BLAKE3 Fiat-Shamir chain of spec v1.2 section 2
// on the device (and host, the same code, for the KAT harness). Prover-side
// twin only: the verifier recomputes every challenge from the proof bytes.
//   absorb:  s' = derive_key(CTX_ABSORB,    s || 0xA5 || u8 len(tag) || tag || u64 len(payload) || payload)
//   squeeze: d_i = derive_key(CTX_CHALLENGE, s || 0x5A || u8 len(tag) || tag || u64 0 || u64 idx || u32 i)
//            coordinate i = LE256(d_i) mod p; then
//            s' = derive_key(CTX_RATCHET,    s || 0x5A || u8 len(tag) || tag || u64 0 || u64 idx); idx += 1
// Every input is one BLAKE3 chunk (at most 1024 B), so one chunk walk and one
// root compression per call (fasr/blake3.cuh blocks, unchanged).
#ifndef FASR_TX_CUH
#define FASR_TX_CUH

#include "blake3.cuh"
#include "gl64.cuh"

namespace fasr {

constexpr uint8_t TX_KIND_ABSORB = 0xA5, TX_KIND_SQUEEZE = 0x5A;
constexpr size_t TX_MAX_IN = 1024;  // one chunk
constexpr uint32_t TX_TAG_MAX = 64;

// Context strings of zkml-reduction/src/fasr_next/fs.rs (CTX_*).
constexpr char TX_CTX_ABSORB[] = "fasr-zkml 2026-11-06 spec-v1 transcript absorb";
constexpr char TX_CTX_CHALLENGE[] = "fasr-zkml 2026-11-06 spec-v1 transcript challenge";
constexpr char TX_CTX_RATCHET[] = "fasr-zkml 2026-11-06 spec-v1 transcript ratchet";

struct TxKeys {  // derive_key context keys, hashed once on the host
  uint32_t absorb[8], challenge[8], ratchet[8];
};

struct TxTag {  // a domain-separation tag (tags.rs), passed by value
  uint8_t b[TX_TAG_MAX];
  uint32_t n;
};

struct TxState {  // the chain: state s and the squeeze index
  uint8_t s[32];
  uint64_t idx;
};

FASR_HD void tx_ctx_key(const char* ctx, size_t n, uint32_t key[8]) {
  uint32_t iv[8], k[16];
  uint8_t ck[32];
  b3_iv(iv);
  b3_hash_raw((const uint8_t*)ctx, n, iv, B3_DERIVE_KEY_CONTEXT, ck, 32);
  b3_key_words(ck, k);
  for (int i = 0; i < 8; i++) key[i] = k[i];
}

// Host only: the context strings are host constants.
inline void tx_keys_init(TxKeys& k) {
  tx_ctx_key(TX_CTX_ABSORB, sizeof(TX_CTX_ABSORB) - 1, k.absorb);
  tx_ctx_key(TX_CTX_CHALLENGE, sizeof(TX_CTX_CHALLENGE) - 1, k.challenge);
  tx_ctx_key(TX_CTX_RATCHET, sizeof(TX_CTX_RATCHET) - 1, k.ratchet);
}

// derive_key material hash of n <= 1024 bytes under the context key words.
FASR_HD void tx_hash(const uint32_t key[8], const uint8_t* in, size_t n, uint8_t out[32]) {
  b3_out o = b3_chunk(in, n, key, 0, B3_DERIVE_KEY_MATERIAL);
  uint32_t t[16];
  b3_compress(o.cv, o.blk, 0, o.blen, o.flags | B3_ROOT, t);
  for (int j = 0; j < 32; j++) out[j] = (uint8_t)(t[j >> 2] >> (8 * (j & 3)));
}

FASR_HD size_t tx_put_hdr(uint8_t* p, uint8_t kind, const uint8_t* tag, uint32_t tl, uint64_t plen) {
  p[0] = kind;
  p[1] = (uint8_t)tl;
  for (uint32_t i = 0; i < tl; i++) p[2 + i] = tag[i];
  for (int j = 0; j < 8; j++) p[2 + tl + j] = (uint8_t)(plen >> (8 * j));
  return 10 + tl;
}

FASR_HD void tx_put64(uint8_t* p, uint64_t v) {
  for (int j = 0; j < 8; j++) p[j] = (uint8_t)(v >> (8 * j));
}

// s <- absorb(tag, payload). False (state untouched) if the frame is over a chunk.
FASR_HD bool tx_absorb(const TxKeys& k, uint8_t s[32], const uint8_t* tag, uint32_t tl,
                       const uint8_t* pay, uint32_t pl) {
  if (tl > TX_TAG_MAX || 32 + 10 + (size_t)tl + pl > TX_MAX_IN) return false;
  uint8_t buf[TX_MAX_IN];
  for (int i = 0; i < 32; i++) buf[i] = s[i];
  size_t o = 32 + tx_put_hdr(buf + 32, TX_KIND_ABSORB, tag, tl, pl);
  for (uint32_t i = 0; i < pl; i++) buf[o + i] = pay[i];
  tx_hash(k.absorb, buf, o + pl, s);
  return true;
}

FASR_HD uint64_t tx_le64(const uint8_t* p) {
  uint64_t v = 0;
  for (int j = 7; j >= 0; j--) v = (v << 8) | p[j];
  return v;
}

// LE256(d) mod p with 2^64 = 2^32 - 1, 2^128 = -2^32, 2^192 = 1 (mod p).
FASR_HD uint64_t tx_le256_mod_p(const uint8_t d[32]) {
  const uint64_t a0 = gl_reduce(0, tx_le64(d)), a1 = gl_reduce(0, tx_le64(d + 8)),
                 a2 = gl_reduce(0, tx_le64(d + 16)), a3 = gl_reduce(0, tx_le64(d + 24));
  uint64_t r = gl_add(a0, gl_mul(a1, GL_EPS));
  r = gl_sub(r, gl_mul(a2, 1ULL << 32));
  return gl_add(r, a3);
}

FASR_HD size_t tx_sq_in(uint8_t* buf, const uint8_t s[32], const uint8_t* tag, uint32_t tl, uint64_t idx) {
  for (int i = 0; i < 32; i++) buf[i] = s[i];
  size_t o = 32 + tx_put_hdr(buf + 32, TX_KIND_SQUEEZE, tag, tl, 0);
  tx_put64(buf + o, idx);
  return o + 8;
}

// Coordinate i of the squeeze at (s, idx).
FASR_HD uint64_t tx_coord(const TxKeys& k, const uint8_t s[32], const uint8_t* tag, uint32_t tl,
                          uint64_t idx, uint32_t i) {
  uint8_t buf[32 + 10 + TX_TAG_MAX + 8 + 4], d[32];
  size_t o = tx_sq_in(buf, s, tag, tl, idx);
  for (int j = 0; j < 4; j++) buf[o + j] = (uint8_t)(i >> (8 * j));
  tx_hash(k.challenge, buf, o + 4, d);
  return tx_le256_mod_p(d);
}

// s <- ratchet(s) at idx (the caller increments idx).
FASR_HD void tx_ratchet(const TxKeys& k, uint8_t s[32], const uint8_t* tag, uint32_t tl, uint64_t idx) {
  uint8_t buf[32 + 10 + TX_TAG_MAX + 8];
  size_t o = tx_sq_in(buf, s, tag, tl, idx);
  tx_hash(k.ratchet, buf, o, s);
}

// One squeeze of n coordinates (any n): out[0..n), then one ratchet.
FASR_HD void tx_squeeze(const TxKeys& k, TxState& st, const uint8_t* tag, uint32_t tl, uint32_t n,
                        uint64_t* out) {
  for (uint32_t i = 0; i < n; i++) out[i] = tx_coord(k, st.s, tag, tl, st.idx, i);
  tx_ratchet(k, st.s, tag, tl, st.idx);
  st.idx++;
}

#if defined(__CUDACC__)

// Single-block BLAKE3 compression updating cv[0..7] in place (counter = 0 for <= 1024 B chunks).
__device__ __forceinline__ void tx_b3_compress_cv(uint32_t cv[8], const uint32_t m_in[16],
                                                  uint32_t blen, uint32_t flags) {
  uint32_t v[16], m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  v[8] = 0x6A09E667u; v[9] = 0xBB67AE85u; v[10] = 0x3C6EF372u; v[11] = 0xA54FF53Au;
  v[12] = 0u; v[13] = 0u;
  v[14] = blen; v[15] = flags;
#pragma unroll
  for (int i = 0; i < 16; i++) m[i] = m_in[i];
#pragma unroll
  for (int r = 0; r < 7; r++) {
    b3_round(v, m);
    if (r < 6) b3_permute(m);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = v[i] ^ v[i + 8];
}

// Hash nbytes (<= 1024) from zero-padded LE uint32 words in shared memory.
__device__ __forceinline__ void tx_hash_words(const uint32_t key[8], const uint32_t* wbuf,
                                              uint32_t nbytes, uint32_t out_cv[8]) {
#pragma unroll
  for (int i = 0; i < 8; i++) out_cv[i] = key[i];
  const uint32_t nb = nbytes == 0u ? 1u : (nbytes + 63u) >> 6;
  uint32_t flags = B3_DERIVE_KEY_MATERIAL | B3_CHUNK_START;
#pragma unroll 1
  for (uint32_t b = 0; b < nb; b++) {
    const bool last = (b + 1u == nb);
    const uint32_t blen = last ? (nbytes - (b << 6)) : 64u;
    const uint32_t f = flags | (last ? (B3_CHUNK_END | B3_ROOT) : 0u);
    uint32_t m[16];
    const uint32_t* wp = wbuf + (b << 4);
#pragma unroll
    for (int i = 0; i < 16; i++) m[i] = wp[i];
    tx_b3_compress_cv(out_cv, m, blen, f);
    flags = B3_DERIVE_KEY_MATERIAL;
  }
}

// LE256(d) mod p directly from 8 LE uint32 words (zero byte-buffer spill).
__device__ __forceinline__ uint64_t tx_le256_mod_p_words(const uint32_t d[8]) {
  const uint64_t w0 = (uint64_t)d[0] | ((uint64_t)d[1] << 32);
  const uint64_t w1 = (uint64_t)d[2] | ((uint64_t)d[3] << 32);
  const uint64_t w2 = (uint64_t)d[4] | ((uint64_t)d[5] << 32);
  const uint64_t w3 = (uint64_t)d[6] | ((uint64_t)d[7] << 32);
  const uint64_t a0 = gl_reduce(0, w0), a1 = gl_reduce(0, w1),
                 a2 = gl_reduce(0, w2), a3 = gl_reduce(0, w3);
  uint64_t r = gl_add(a0, gl_mul(a1, GL_EPS));
  r = gl_sub(r, gl_mul(a2, 1ULL << 32));
  return gl_add(r, a3);
}

// Stage a by-value TxTag into 16 words of shared memory with compile-time
// constant byte offsets so nvcc reads directly from c[0x0] (0 stack, 0 LDL/STL).
__device__ __forceinline__ void tx_stage_tag(const TxTag& t, uint32_t stag[16]) {
#pragma unroll
  for (int w = 0; w < 16; w++) {
    const int o = 4 * w;
    stag[w] = (uint32_t)t.b[o] | ((uint32_t)t.b[o + 1] << 8) | ((uint32_t)t.b[o + 2] << 16) |
              ((uint32_t)t.b[o + 3] << 24);
  }
}

// Shared-memory round step: absorb poly[0..nw) under staged tr (s_tr, tr_n),
// squeeze 3 coords under staged tc (s_tc, tc_n) into chal[0..3), and update
// s_cur[0..8) via ratchet. Works for blockDim.x >= 4. Uses 1 tx_hash_words call
// site (2-phase loop) to keep SASS < 26 KB with 0 LDL/STL.
__device__ __forceinline__ void tx_round_smem_state(
    const TxKeys& k, uint32_t* s_cur, uint64_t idx, const uint32_t* s_tr, uint32_t tr_n,
    const uint32_t* s_tc, uint32_t tc_n, const uint64_t* poly, uint32_t nw,
    uint32_t* sbuf, uint32_t* s_mid, uint64_t* chal) {
  const uint32_t tid = threadIdx.x;
  const uint32_t bdim = blockDim.x;
  const uint32_t abs_len = 42u + tr_n + 8u * nw;
  const uint32_t abs_words = ((abs_len + 63u) & ~63u) >> 2;
  for (uint32_t i = tid; i < abs_words; i += bdim) sbuf[i] = 0u;
  __syncthreads();
  for (uint32_t i = tid; i < 8u; i += bdim) sbuf[i] = s_cur[i];
  if (tid == 0u) {
    uint8_t* sb = (uint8_t*)sbuf;
    const uint8_t* tb = (const uint8_t*)s_tr;
    sb[32] = TX_KIND_ABSORB;
    sb[33] = (uint8_t)tr_n;
    for (uint32_t i = 0; i < tr_n; i++) sb[34u + i] = tb[i];
    const uint64_t pl = 8ull * nw;
#pragma unroll
    for (int j = 0; j < 8; j++) sb[34u + tr_n + j] = (uint8_t)(pl >> (8 * j));
    const uint32_t pay_off = 42u + tr_n;
    for (uint32_t w = 0; w < nw; w++) {
      const uint64_t v = poly[w];
#pragma unroll
      for (int j = 0; j < 8; j++) sb[pay_off + 8u * w + j] = (uint8_t)(v >> (8 * j));
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int phase = 0; phase < 2; phase++) {
    uint32_t my_key[8];
    const uint32_t* my_wbuf = nullptr;
    uint32_t my_len = 0u;
    if (phase == 0) {
      if (tid == 0u) {
#pragma unroll
        for (int i = 0; i < 8; i++) my_key[i] = k.absorb[i];
        my_wbuf = sbuf;
        my_len = abs_len;
      }
    } else {
      for (uint32_t i = tid; i < 128u; i += bdim) sbuf[i] = 0u;
      __syncthreads();
      if (tid < 4u) {
        uint32_t* wb = sbuf + (tid << 5);
#pragma unroll
        for (int i = 0; i < 8; i++) wb[i] = s_mid[i];
        uint8_t* sb = (uint8_t*)wb;
        const uint8_t* tb = (const uint8_t*)s_tc;
        sb[32] = TX_KIND_SQUEEZE;
        sb[33] = (uint8_t)tc_n;
        for (uint32_t i = 0; i < tc_n; i++) sb[34u + i] = tb[i];
        const uint32_t ioff = 42u + tc_n;
#pragma unroll
        for (int j = 0; j < 8; j++) sb[ioff + j] = (uint8_t)(idx >> (8 * j));
        if (tid < 3u) {
          sb[ioff + 8u] = (uint8_t)tid;
#pragma unroll
          for (int i = 0; i < 8; i++) my_key[i] = k.challenge[i];
          my_len = ioff + 12u;
        } else {
#pragma unroll
          for (int i = 0; i < 8; i++) my_key[i] = k.ratchet[i];
          my_len = ioff + 8u;
        }
        my_wbuf = wb;
      }
    }
    if (tid < (phase == 0 ? 1u : 4u)) {
      uint32_t out_cv[8];
      tx_hash_words(my_key, my_wbuf, my_len, out_cv);
      if (phase == 0) {
#pragma unroll
        for (int i = 0; i < 8; i++) s_mid[i] = out_cv[i];
      } else if (tid < 3u) {
        chal[tid] = tx_le256_mod_p_words(out_cv);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) s_cur[i] = out_cv[i];
      }
    }
    __syncthreads();
  }
}

// Block of 4 threads, n <= 3 coordinates: threads 0..n-1 one coordinate each,
// thread 3 the ratchet, all from the same (s, idx). Kept for compatibility.
__device__ __forceinline__ void tx_blk_squeeze(const TxKeys& k, uint8_t* s, uint8_t* s2, uint64_t idx,
                                               const TxTag& tag, uint32_t n, uint64_t* out) {
  const uint32_t t = threadIdx.x;
  if (t < n) out[t] = tx_coord(k, s, tag.b, tag.n, idx, t);
  if (t == 3) {
    for (int i = 0; i < 32; i++) s2[i] = s[i];
    tx_ratchet(k, s2, tag.b, tag.n, idx);
  }
  __syncthreads();
}

// Absorb a device payload into the state in global memory (shared-memory buffer).
static __global__ void k_tx_absorb(TxKeys k, TxState* st, TxTag tag, const uint8_t* pay, uint32_t pl,
                                   uint32_t* ok) {
  if (tag.n > TX_TAG_MAX || (uint64_t)42u + tag.n + pl > TX_MAX_IN) {
    if (threadIdx.x == 0u) *ok = 1u;
    return;
  }
  __shared__ uint32_t sbuf[256], stag[16];
  const uint32_t tid = threadIdx.x;
  const uint32_t bdim = blockDim.x;
  const uint32_t abs_len = 42u + tag.n + pl;
  const uint32_t abs_words = ((abs_len + 63u) & ~63u) >> 2;
  for (uint32_t i = tid; i < abs_words; i += bdim) sbuf[i] = 0u;
  if (tid == 0u) tx_stage_tag(tag, stag);
  __syncthreads();
  for (uint32_t i = tid; i < 8u; i += bdim) sbuf[i] = ((const uint32_t*)st->s)[i];
  if (tid == 0u) {
    uint8_t* sb = (uint8_t*)sbuf;
    const uint8_t* tb = (const uint8_t*)stag;
    sb[32] = TX_KIND_ABSORB;
    sb[33] = (uint8_t)tag.n;
    for (uint32_t i = 0; i < tag.n; i++) sb[34u + i] = tb[i];
    const uint64_t plen = pl;
#pragma unroll
    for (int j = 0; j < 8; j++) sb[34u + tag.n + j] = (uint8_t)(plen >> (8 * j));
    const uint32_t pay_off = 42u + tag.n;
    for (uint32_t i = 0; i < pl; i++) sb[pay_off + i] = pay[i];
  }
  __syncthreads();
  if (tid == 0u) {
    uint32_t out_cv[8];
    tx_hash_words(k.absorb, sbuf, abs_len, out_cv);
#pragma unroll
    for (int i = 0; i < 8; i++) ((uint32_t*)st->s)[i] = out_cv[i];
    *ok = 0u;
  }
}

// One squeeze of n <= 3 coordinates, blockDim.x >= 4 (shared-memory buffer).
static __global__ void k_tx_squeeze(TxKeys k, TxState* st, TxTag tag, uint32_t n, uint64_t* out) {
  __shared__ uint32_t sbuf[128], s_in[8], stag[16];
  __shared__ uint64_t s_idx;
  const uint32_t tid = threadIdx.x;
  const uint32_t bdim = blockDim.x;
  for (uint32_t i = tid; i < 128u; i += bdim) sbuf[i] = 0u;
  for (uint32_t i = tid; i < 8u; i += bdim) s_in[i] = ((const uint32_t*)st->s)[i];
  if (tid == 0u) {
    s_idx = st->idx;
    tx_stage_tag(tag, stag);
  }
  __syncthreads();
  if (tid < 4u) {
    const uint64_t idx = s_idx;
    uint32_t* wb = sbuf + (tid << 5);
#pragma unroll
    for (int i = 0; i < 8; i++) wb[i] = s_in[i];
    uint8_t* sb = (uint8_t*)wb;
    const uint8_t* tb = (const uint8_t*)stag;
    sb[32] = TX_KIND_SQUEEZE;
    sb[33] = (uint8_t)tag.n;
    for (uint32_t i = 0; i < tag.n; i++) sb[34u + i] = tb[i];
    const uint32_t ioff = 42u + tag.n;
#pragma unroll
    for (int j = 0; j < 8; j++) sb[ioff + j] = (uint8_t)(idx >> (8 * j));
    uint32_t my_key[8];
    uint32_t my_len;
    if (tid < 3u) {
      sb[ioff + 8u] = (uint8_t)tid;
#pragma unroll
      for (int i = 0; i < 8; i++) my_key[i] = k.challenge[i];
      my_len = ioff + 12u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) my_key[i] = k.ratchet[i];
      my_len = ioff + 8u;
    }
    uint32_t out_cv[8];
    tx_hash_words(my_key, wb, my_len, out_cv);
    if (tid < n) {
      out[tid] = tx_le256_mod_p_words(out_cv);
    } else if (tid == 3u) {
#pragma unroll
      for (int i = 0; i < 8; i++) ((uint32_t*)st->s)[i] = out_cv[i];
      st->idx = idx + 1ull;
    }
  }
}

// One sum-check round: absorb the round polynomial `poly` (nw words, canonical
// LE u64, the byte image of ext_bytes) under `tr`, then squeeze 3 coordinates
// under `tc` into chal[0..3). blockDim.x >= 4. err bit 0: frame over a chunk.
static __global__ void k_tx_round(TxKeys k, TxState* st, TxTag tr, TxTag tc, const uint64_t* poly,
                                  uint32_t nw, uint64_t* chal, uint32_t* err) {
  if (tr.n > TX_TAG_MAX || tc.n > TX_TAG_MAX || nw > 128u || 42u + tr.n + 8u * nw > TX_MAX_IN) {
    if (threadIdx.x == 0u) *err |= 1u;
    return;
  }
  __shared__ uint32_t sbuf[256], s_cur[8], s_mid[8], s_tr[16], s_tc[16];
  __shared__ uint64_t s_idx;
  for (uint32_t i = threadIdx.x; i < 8u; i += blockDim.x) s_cur[i] = ((const uint32_t*)st->s)[i];
  if (threadIdx.x == 0u) {
    s_idx = st->idx;
    tx_stage_tag(tr, s_tr);
    tx_stage_tag(tc, s_tc);
  }
  __syncthreads();
  const uint64_t idx = s_idx;
  tx_round_smem_state(k, s_cur, idx, s_tr, tr.n, s_tc, tc.n, poly, nw, sbuf, s_mid, chal);
  for (uint32_t i = threadIdx.x; i < 8u; i += blockDim.x) ((uint32_t*)st->s)[i] = s_cur[i];
  if (threadIdx.x == 0u) st->idx = idx + 1ull;
}

// out[i] = LE256(d[i]) mod p, for the mod-p KAT.
static __global__ void k_tx_le256(const uint8_t* d, uint32_t n, uint64_t* out) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = tx_le256_mod_p(d + 32 * (size_t)i);
}

#endif  // __CUDACC__

}  // namespace fasr
#endif
