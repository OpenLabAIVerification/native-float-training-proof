// fasr-cuda txs.cuh: the port transcript t on the device (GPURES GR-2, design
// 1.4.2 and 6.2). t is a SHA-256 stream over unframed legacy byte images plus
// TView frames (zkml-reduction transcript.rs and fasr_next/tview.rs). Prover
// side only: the verifier recomputes every challenge from the proof bytes.
//   init:    SHA-256 stream of the label, then (field_k3) "zkml.field-id" 07 03 4c 47
//   absorb:  the bytes of the legacy method, appended to the stream
//   TView:   absorb = hdr(0xA5, tag, len) ++ payload; squeeze = hdr(0x5A, tag, 0) then squeeze
//   squeeze: s = SHA-256(stream) of a copy; c_i = LE256(SHA-256("zkml.squeeze-coords.v1" ++ s ++
//            u32 i)) mod p for i = 0, 1, 2; then the stream absorbs s
//   index:   TView hdr(0x5A, tag, 0), s = digest, absorb s, LE256(s) mod n
// TxsState is the 112 B hand-off image of fasr_next/sha_state.rs (ShaState).
// Constant flow: every branch depends on public lengths only.
#ifndef FASR_TXS_CUH
#define FASR_TXS_CUH

#include <cstddef>

#include "tx.cuh"

namespace fasr {

struct TxsState {  // = ShaState (sha_state.rs): h LE u32 x 8, buf, buf_len, 7 zero bytes, total_len
  uint32_t h[8];
  uint8_t buf[64];
  uint8_t buf_len;
  uint8_t pad[7];
  uint64_t total;
};
static_assert(sizeof(TxsState) == 112, "TxsState is 112 B");
static_assert(offsetof(TxsState, h) == 0 && offsetof(TxsState, buf) == 32 && offsetof(TxsState, buf_len) == 96 &&
                  offsetof(TxsState, pad) == 97 && offsetof(TxsState, total) == 104,
              "TxsState offsets of design 6.2.6");

// Refusal bits a device op may set in its word (the host reads the word, never a secret).
constexpr uint32_t TXS_R_NONCANON = 1;  // a Base or Ext word >= p (the host image is always canonical)
constexpr uint32_t TXS_R_PACKED = 2;    // a packed index past its width (host asserts, never truncates)
constexpr uint32_t TXS_R_FRAME = 4;     // a TView tag over 64 B

#define TXS_K_LIST                                                                                             \
  0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,       \
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,   \
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,   \
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,   \
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,   \
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,   \
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,   \
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u

static const uint32_t TXS_KH[64] = {TXS_K_LIST};
#if defined(__CUDACC__)
static __device__ __constant__ const uint32_t TXS_KD[64] = {TXS_K_LIST};
#endif

FASR_HD uint32_t txs_k(int i) {
#if defined(__CUDA_ARCH__)
  return TXS_KD[i];
#else
  return TXS_KH[i];
#endif
}

FASR_HD uint32_t txs_bswap(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(x, 0, 0x0123);
#else
  return __builtin_bswap32(x);
#endif
}

FASR_HD void txs_iv(uint32_t h[8]) {
  h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
  h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
}

// One compression of the 16 big-endian message words `w0` into h.
FASR_HD void txs_compress(uint32_t h[8], const uint32_t w0[16]) {
  uint32_t w[16];
#pragma unroll
  for (int i = 0; i < 16; i++) w[i] = w0[i];
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
  for (int i = 0; i < 64; i++) {
    uint32_t wi;
    if (i < 16) {
      wi = w[i];
    } else {
      const uint32_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
      const uint32_t s0 = b3_rotr(w15, 7) ^ b3_rotr(w15, 18) ^ (w15 >> 3);
      const uint32_t s1 = b3_rotr(w2, 17) ^ b3_rotr(w2, 19) ^ (w2 >> 10);
      wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
      w[i & 15] = wi;
    }
    const uint32_t S1 = b3_rotr(e, 6) ^ b3_rotr(e, 11) ^ b3_rotr(e, 25);
    const uint32_t ch = (e & f) ^ (~e & g);
    const uint32_t t1 = hh + S1 + ch + txs_k(i) + wi;
    const uint32_t S0 = b3_rotr(a, 2) ^ b3_rotr(a, 13) ^ b3_rotr(a, 22);
    const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + mj;
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

// 16 big-endian words from 64 bytes (any alignment).
FASR_HD void txs_words_bytes(const uint8_t* p, uint32_t w[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) |
           (uint32_t)p[4 * i + 3];
}

// The same from a 4-byte aligned pointer (one 32-bit load per word).
FASR_HD void txs_words_aligned(const uint8_t* p, uint32_t w[16]) {
  const uint32_t* q = (const uint32_t*)p;
#pragma unroll
  for (int i = 0; i < 16; i++) w[i] = txs_bswap(q[i]);
}

FASR_HD void txs_init_empty(TxsState& s) {
  txs_iv(s.h);
  for (int i = 0; i < 64; i++) s.buf[i] = 0;
  s.buf_len = 0;
  for (int i = 0; i < 7; i++) s.pad[i] = 0;
  s.total = 0;
}

// Append n bytes (the host ShaState::absorb loop: fill, whole blocks, remainder).
FASR_HD void txs_absorb(TxsState& s, const uint8_t* p, size_t n) {
  s.total += n;
  uint32_t w[16];
  if (s.buf_len > 0) {
    const size_t have = s.buf_len;
    size_t take = 64 - have;
    if (take > n) take = n;
    for (size_t i = 0; i < take; i++) s.buf[have + i] = p[i];
    s.buf_len = (uint8_t)(have + take);
    p += take;
    n -= take;
    if (s.buf_len < 64) return;
    txs_words_bytes(s.buf, w);
    txs_compress(s.h, w);
    s.buf_len = 0;
  }
  if ((((size_t)p) & 3) == 0) {
    for (; n >= 64; p += 64, n -= 64) {
      txs_words_aligned(p, w);
      txs_compress(s.h, w);
    }
  } else {
    for (; n >= 64; p += 64, n -= 64) {
      txs_words_bytes(p, w);
      txs_compress(s.h, w);
    }
  }
  for (int i = 0; i < 64; i++) s.buf[i] = (size_t)i < n ? p[i] : (uint8_t)0;
  s.buf_len = (uint8_t)n;
}

// SHA-256 of a copy: the state does not change.
FASR_HD void txs_digest(const TxsState& s, uint8_t out[32]) {
  uint32_t h[8];
  for (int i = 0; i < 8; i++) h[i] = s.h[i];
  uint8_t tail[128];
  const int n = s.buf_len;
  for (int i = 0; i < 128; i++) tail[i] = i < n ? s.buf[i] : (uint8_t)0;
  tail[n] = 0x80;
  const int blocks = n < 56 ? 1 : 2;
  const uint64_t bits = s.total * 8;
  for (int j = 0; j < 8; j++) tail[blocks * 64 - 1 - j] = (uint8_t)(bits >> (8 * j));
  uint32_t w[16];
  txs_words_bytes(tail, w);
  txs_compress(h, w);
  if (blocks == 2) {
    txs_words_bytes(tail + 64, w);
    txs_compress(h, w);
  }
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(h[i] >> (24 - 8 * j));
}

// Init: SHA-256 stream of the label, then the field frame of field_k3 builds.
FASR_HD void txs_init(TxsState& s, const uint8_t* label, size_t n, bool k3_frame) {
  txs_init_empty(s);
  txs_absorb(s, label, n);
  if (k3_frame) {
    const uint8_t fr[17] = {'z', 'k', 'm', 'l', '.', 'f', 'i', 'e', 'l', 'd', '-', 'i', 'd', 0x07, 0x03, 0x4c, 0x47};
    txs_absorb(s, fr, 17);
  }
}

// SHA-256("zkml.squeeze-coords.v1" ++ s ++ u32 i LE), then LE256 mod p. 58 B = 2 blocks.
FASR_HD uint64_t txs_coord(const uint8_t s[32], uint32_t i) {
  uint8_t m[128];
  const char tag[] = "zkml.squeeze-coords.v1";
  for (int j = 0; j < 22; j++) m[j] = (uint8_t)tag[j];
  for (int j = 0; j < 32; j++) m[22 + j] = s[j];
  for (int j = 0; j < 4; j++) m[54 + j] = (uint8_t)(i >> (8 * j));
  for (int j = 58; j < 128; j++) m[j] = 0;
  m[58] = 0x80;
  const uint64_t bits = 58 * 8;
  for (int j = 0; j < 8; j++) m[127 - j] = (uint8_t)(bits >> (8 * j));
  uint32_t h[8], w[16];
  txs_iv(h);
  txs_words_bytes(m, w);
  txs_compress(h, w);
  txs_words_bytes(m + 64, w);
  txs_compress(h, w);
  uint8_t d[32];
  for (int a = 0; a < 8; a++)
    for (int j = 0; j < 4; j++) d[4 * a + j] = (uint8_t)(h[a] >> (24 - 8 * j));
  return tx_le256_mod_p(d);
}

// squeeze_coords(3), serial form: out[0..3), then the stream absorbs s.
FASR_HD void txs_squeeze3(TxsState& st, uint64_t out[3]) {
  uint8_t s[32];
  txs_digest(st, s);
  for (uint32_t i = 0; i < 3; i++) out[i] = txs_coord(s, i);
  txs_absorb(st, s, 32);
}

// LE256(d) mod n for a public n > 0 (shift and subtract, constant flow).
FASR_HD uint64_t txs_mod256(const uint8_t d[32], uint64_t n) {
  uint64_t r = 0;
  for (int byte = 31; byte >= 0; byte--)
    for (int bit = 7; bit >= 0; bit--) {
      const uint64_t carry = r >> 63;
      uint64_t r2 = (r << 1) | (uint64_t)((d[byte] >> bit) & 1);
      if (carry || r2 >= n) r2 -= n;
      r = r2;
    }
  return r;
}

// TView absorb: hdr(0xA5, tag, len) is written to hdr (10 + tl bytes), the payload follows separately.
FASR_HD size_t txs_tview_hdr(uint8_t* hdr, uint8_t kind, const uint8_t* tag, uint32_t tl, uint64_t plen) {
  return tx_put_hdr(hdr, kind, tag, tl, plen);
}

// The byte image of absorb_bulk_digest: tag ++ blob_len ++ chunk ++ root (root from the keccak tree).
FASR_HD void txs_bulk_digest_image(TxsState& s, uint64_t blob_len, uint64_t chunk, const uint8_t root[32]) {
  const char tag[] = "zkml.bulk-keccak-tree.v1";
  uint8_t b[24 + 8 + 8 + 32];
  for (int j = 0; j < 24; j++) b[j] = (uint8_t)tag[j];
  for (int j = 0; j < 8; j++) b[24 + j] = (uint8_t)(blob_len >> (8 * j));
  for (int j = 0; j < 8; j++) b[32 + j] = (uint8_t)(chunk >> (8 * j));
  for (int j = 0; j < 32; j++) b[40 + j] = root[j];
  txs_absorb(s, b, 72);
}

// Absorb `count` u64 words as their LE bytes. Base, Ext3, indices (8 B), u64s and i64s share this image.
// With `canon`, a word >= p sets TXS_R_NONCANON (the host elements are canonical by construction).
FASR_HD void txs_absorb_words(TxsState& s, const uint64_t* w, size_t count, bool canon, uint32_t* refusal) {
  uint8_t b[64];
  size_t i = 0;
  uint32_t bad = 0;
  while (i < count) {
    size_t k = count - i < 8 ? count - i : 8;
    for (size_t j = 0; j < k; j++) {
      const uint64_t v = w[i + j];
      bad |= (canon && v >= GL_P) ? 1u : 0u;
      for (int t = 0; t < 8; t++) b[8 * j + t] = (uint8_t)(v >> (8 * t));
    }
    txs_absorb(s, b, 8 * k);
    i += k;
  }
  if (bad && refusal) *refusal |= TXS_R_NONCANON;
}

// absorb_indices_packed: the low `width` bytes (1..8) of each u64. A word past the width sets TXS_R_PACKED
// (the host asserts and never truncates); the bytes still follow the host image of the low width bytes.
FASR_HD void txs_absorb_packed(TxsState& s, const uint64_t* w, size_t count, uint32_t width, uint32_t* refusal) {
  uint8_t b[64];
  size_t i = 0;
  uint32_t bad = 0;
  const size_t per = 64 / width;
  while (i < count) {
    size_t k = count - i < per ? count - i : per;
    for (size_t j = 0; j < k; j++) {
      const uint64_t v = w[i + j];
      bad |= (width < 8 && (v >> (8 * width)) != 0) ? 1u : 0u;
      for (uint32_t t = 0; t < width; t++) b[width * j + t] = (uint8_t)(v >> (8 * t));
    }
    txs_absorb(s, b, width * k);
    i += k;
  }
  if (bad && refusal) *refusal |= TXS_R_PACKED;
}

#if defined(__CUDACC__)

// ---- kernels (1 thread unless noted; blockDim.x >= 4 for the squeezes) ----

static __global__ void k_txs_init(TxsState* st, const uint8_t* label, uint32_t n, uint32_t k3) {
  if (threadIdx.x == 0) txs_init(*st, label, n, k3 != 0);
}

static __global__ void k_txs_absorb_bytes(TxsState* st, const uint8_t* p, uint64_t n) {
  if (threadIdx.x == 0) txs_absorb(*st, p, (size_t)n);
}

static __global__ void k_txs_absorb_words(TxsState* st, const uint64_t* w, uint64_t count, uint32_t canon,
                                          uint32_t* refusal) {
  if (threadIdx.x == 0) txs_absorb_words(*st, w, (size_t)count, canon != 0, refusal);
}

static __global__ void k_txs_absorb_packed(TxsState* st, const uint64_t* w, uint64_t count, uint32_t width,
                                           uint32_t* refusal) {
  if (threadIdx.x == 0) txs_absorb_packed(*st, w, (size_t)count, width, refusal);
}

// TView absorb frame: hdr(kind, tag, len) then the payload (len bytes at p; 0 allowed).
static __global__ void k_txs_tview_absorb(TxsState* st, TxTag tag, uint8_t kind, const uint8_t* p, uint64_t n,
                                          uint32_t* refusal) {
  if (threadIdx.x != 0) return;
  if (tag.n > TX_TAG_MAX) {
    if (refusal) *refusal |= TXS_R_FRAME;
    return;
  }
  uint8_t hdr[10 + TX_TAG_MAX];
  const size_t hl = txs_tview_hdr(hdr, kind, tag.b, tag.n, n);
  txs_absorb(*st, hdr, hl);
  if (n) txs_absorb(*st, p, (size_t)n);
}

static __global__ void k_txs_bulk_image(TxsState* st, uint64_t blob_len, uint64_t chunk, const uint8_t* root) {
  if (threadIdx.x == 0) {
    uint8_t r[32];
    for (int i = 0; i < 32; i++) r[i] = root[i];
    txs_bulk_digest_image(*st, blob_len, chunk, r);
  }
}

static __global__ void k_txs_digest(const TxsState* st, uint8_t* out) {
  if (threadIdx.x == 0) {
    uint8_t d[32];
    txs_digest(*st, d);
    for (int i = 0; i < 32; i++) out[i] = d[i];
  }
}

// Block-level squeeze_coords(3) (blockDim.x >= 3): thread 0 takes the digest, threads 0..2 one coordinate
// each, thread 0 absorbs s. `s` is block-shared (32 B).
__device__ __forceinline__ void txs_squeeze3_blk(TxsState* st, uint8_t* s, uint64_t* out) {
  if (threadIdx.x == 0) txs_digest(*st, s);
  __syncthreads();
  if (threadIdx.x < 3) out[threadIdx.x] = txs_coord(s, threadIdx.x);
  __syncthreads();
  if (threadIdx.x == 0) txs_absorb(*st, s, 32);
  __syncthreads();
}

static __global__ void k_txs_squeeze3(TxsState* st, uint64_t* out) {
  __shared__ uint8_t s[32];
  txs_squeeze3_blk(st, s, out);
}

// TView squeeze: absorb hdr(0x5A, tag, 0), then squeeze_coords(3).
static __global__ void k_txs_tview_squeeze3(TxsState* st, TxTag tag, uint64_t* out) {
  __shared__ uint8_t s[32];
  if (threadIdx.x == 0) {
    uint8_t hdr[10 + TX_TAG_MAX];
    const size_t hl = txs_tview_hdr(hdr, TX_KIND_SQUEEZE, tag.b, tag.n, 0);
    txs_absorb(*st, hdr, hl);
  }
  __syncthreads();
  txs_squeeze3_blk(st, s, out);
}

// TView index(n): hdr(0x5A, tag, 0), s = digest, absorb s, LE256(s) mod n.
static __global__ void k_txs_tview_index(TxsState* st, TxTag tag, uint64_t n, uint64_t* out) {
  if (threadIdx.x != 0) return;
  uint8_t hdr[10 + TX_TAG_MAX];
  const size_t hl = txs_tview_hdr(hdr, TX_KIND_SQUEEZE, tag.b, tag.n, 0);
  txs_absorb(*st, hdr, hl);
  uint8_t s[32];
  txs_digest(*st, s);
  txs_absorb(*st, s, 32);
  out[0] = txs_mod256(s, n);
}

// One port sum-check round on t (design 1.4.4): absorb the picked elements of the round polynomial `poly`
// (`nelem` elements of `deg` words, little-endian canonical words; bit i of `pick` selects element i: all for
// absorb_ext_slice(rp), 0b0101 for the form (b) frame rp[0], rp[2], 0b1101 for rp[0], rp[2], rp[3]), then
// squeeze_coords(3) into `chal` (3 words). The absorbed words also go to `log` (the ProofLog slot of the round)
// when it is not null. Block of 4 threads; `s` is block-shared (32 B). A word >= p sets TXS_R_NONCANON.
// A later round kernel fuses this after its final reduce: same function, same bytes.
__device__ __forceinline__ void txs_round_blk(TxsState* st, uint8_t* s, const uint64_t* poly, uint32_t nelem,
                                              uint32_t deg, uint32_t pick, uint64_t* chal, uint64_t* log,
                                              uint32_t* refusal) {
  if (threadIdx.x == 0) {
    uint64_t w[16];
    uint32_t k = 0, bad = 0;
    for (uint32_t e = 0; e < nelem && e < 5; e++) {
      if (((pick >> e) & 1u) == 0) continue;
      for (uint32_t j = 0; j < deg && k < 16; j++) {
        const uint64_t v = poly[(size_t)e * deg + j];
        w[k++] = v;
        bad |= v >= GL_P ? 1u : 0u;
      }
    }
    if (log)
      for (uint32_t i = 0; i < k; i++) log[i] = w[i];
    if (bad && refusal) *refusal |= TXS_R_NONCANON;
    txs_absorb_words(*st, w, k, false, nullptr);
  }
  __syncthreads();
  txs_squeeze3_blk(st, s, chal);
}

static __global__ void k_txs_round(TxsState* st, const uint64_t* poly, uint32_t nelem, uint32_t deg, uint32_t pick,
                                   uint64_t* chal, uint64_t* log, uint32_t* refusal) {
  __shared__ uint8_t s[32];
  txs_round_blk(st, s, poly, nelem, deg, pick, chal, log, refusal);
}

#endif  // __CUDACC__

}  // namespace fasr
#endif
