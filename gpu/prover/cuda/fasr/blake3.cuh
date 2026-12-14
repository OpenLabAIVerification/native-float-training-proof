// fasr-cuda blake3.cuh: BLAKE3 hash, keyed_hash and derive_key (any input
// length, XOF output of any length). Host and device (FASR_HD). Header only.
// Written from the public BLAKE3 specification (the paper, section 2), not
// from any repo code. Checked against the official public test vectors by
// tests/b3_check.cu (host and device).
// One call hashes one message on one thread (a chunk-level loop). Cost: the
// CV stack is 54 x 8 words of local memory; fine for a leaf-hash kernel, not
// a tuned Merkle kernel (that is a later step, with the same KAT as gate).
#ifndef FASR_BLAKE3_CUH
#define FASR_BLAKE3_CUH

#include <cstddef>
#include <cstdint>

#ifndef FASR_HD
#if defined(__CUDACC__)
#define FASR_HD __host__ __device__ __forceinline__
#else
#define FASR_HD inline
#endif
#endif

namespace fasr {

constexpr uint32_t B3_CHUNK_START = 1, B3_CHUNK_END = 2, B3_PARENT = 4, B3_ROOT = 8,
                   B3_KEYED_HASH = 16, B3_DERIVE_KEY_CONTEXT = 32,
                   B3_DERIVE_KEY_MATERIAL = 64;
constexpr size_t B3_CHUNK_LEN = 1024;

FASR_HD void b3_iv(uint32_t w[8]) {  // SHA-256 IV
  w[0] = 0x6A09E667u; w[1] = 0xBB67AE85u; w[2] = 0x3C6EF372u; w[3] = 0xA54FF53Au;
  w[4] = 0x510E527Fu; w[5] = 0x9B05688Cu; w[6] = 0x1F83D9ABu; w[7] = 0x5BE0CD19u;
}

FASR_HD uint32_t b3_rotr(uint32_t x, int n) {
#if defined(__CUDA_ARCH__)
  return __funnelshift_r(x, x, n);
#else
  return (x >> n) | (x << (32 - n));
#endif
}

#define FASR_B3_G(a, b, c, d, mx, my)         \
  v[a] = v[a] + v[b] + (mx);                  \
  v[d] = b3_rotr(v[d] ^ v[a], 16);            \
  v[c] = v[c] + v[d];                         \
  v[b] = b3_rotr(v[b] ^ v[c], 12);            \
  v[a] = v[a] + v[b] + (my);                  \
  v[d] = b3_rotr(v[d] ^ v[a], 8);             \
  v[c] = v[c] + v[d];                         \
  v[b] = b3_rotr(v[b] ^ v[c], 7);

FASR_HD void b3_round(uint32_t v[16], const uint32_t m[16]) {
  FASR_B3_G(0, 4, 8, 12, m[0], m[1])
  FASR_B3_G(1, 5, 9, 13, m[2], m[3])
  FASR_B3_G(2, 6, 10, 14, m[4], m[5])
  FASR_B3_G(3, 7, 11, 15, m[6], m[7])
  FASR_B3_G(0, 5, 10, 15, m[8], m[9])
  FASR_B3_G(1, 6, 11, 12, m[10], m[11])
  FASR_B3_G(2, 7, 8, 13, m[12], m[13])
  FASR_B3_G(3, 4, 9, 14, m[14], m[15])
}

FASR_HD void b3_permute(uint32_t m[16]) {  // message word permutation
  uint32_t t[16] = {m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
                    m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]};
  for (int i = 0; i < 16; i++) m[i] = t[i];
}

// Compression: 16-word output (first 8 words = next chaining value).
FASR_HD void b3_compress(const uint32_t cv[8], const uint32_t blk[16], uint64_t counter,
                         uint32_t blen, uint32_t flags, uint32_t out[16]) {
  uint32_t v[16], m[16];
  uint32_t iv[8];
  b3_iv(iv);
  for (int i = 0; i < 8; i++) v[i] = cv[i];
  for (int i = 0; i < 4; i++) v[8 + i] = iv[i];
  v[12] = (uint32_t)counter; v[13] = (uint32_t)(counter >> 32);
  v[14] = blen; v[15] = flags;
  for (int i = 0; i < 16; i++) m[i] = blk[i];
  for (int r = 0; r < 7; r++) {
    b3_round(v, m);
    if (r < 6) b3_permute(m);
  }
  for (int i = 0; i < 8; i++) { out[i] = v[i] ^ v[i + 8]; out[i + 8] = v[i + 8] ^ cv[i]; }
}

struct b3_out {  // the inputs of the last compression of a node
  uint32_t cv[8], blk[16], blen, flags;
  uint64_t counter;
};

FASR_HD void b3_chaining(const b3_out& o, uint32_t cv[8]) {
  uint32_t t[16];
  b3_compress(o.cv, o.blk, o.counter, o.blen, o.flags, t);
  for (int i = 0; i < 8; i++) cv[i] = t[i];
}

FASR_HD void b3_load(const uint8_t* p, size_t n, uint32_t w[16]) {  // LE, zero pad
  for (int i = 0; i < 16; i++) w[i] = 0;
  for (size_t i = 0; i < n; i++) w[i >> 2] |= (uint32_t)p[i] << (8 * (i & 3));
}

// Output of a chunk of n bytes (0 <= n <= 1024): all blocks but the last are
// compressed here; the last is returned unreduced (the root needs ROOT on it).
FASR_HD b3_out b3_chunk(const uint8_t* in, size_t n, const uint32_t key[8],
                        uint64_t counter, uint32_t base) {
  b3_out o;
  for (int i = 0; i < 8; i++) o.cv[i] = key[i];
  size_t nb = n == 0 ? 1 : (n + 63) / 64;
  uint32_t flags = base | B3_CHUNK_START;
  for (size_t b = 0; b + 1 < nb; b++) {
    uint32_t w[16], t[16];
    b3_load(in + 64 * b, 64, w);
    b3_compress(o.cv, w, counter, 64, flags, t);
    for (int i = 0; i < 8; i++) o.cv[i] = t[i];
    flags = base;
  }
  size_t off = 64 * (nb - 1);
  size_t last = n - off;  // 0..64
  b3_load(in + off, last, o.blk);
  o.blen = (uint32_t)last;
  o.counter = counter;
  o.flags = flags | B3_CHUNK_END;
  return o;
}

FASR_HD b3_out b3_parent(const uint32_t l[8], const uint32_t r[8], const uint32_t key[8],
                         uint32_t base) {
  b3_out o;
  for (int i = 0; i < 8; i++) { o.cv[i] = key[i]; o.blk[i] = l[i]; o.blk[8 + i] = r[i]; }
  o.blen = 64; o.counter = 0; o.flags = base | B3_PARENT;
  return o;
}

// Core: hash `len` bytes under key words and base flags; write `outlen`
// bytes (XOF). base = 0 (hash), KEYED_HASH, or DERIVE_KEY_CONTEXT/MATERIAL.
FASR_HD void b3_hash_raw(const uint8_t* in, size_t len, const uint32_t key[8], uint32_t base,
                         uint8_t* out, size_t outlen) {
  uint32_t stack[54][8];
  int sp = 0;
  uint64_t nlast = len == 0 ? 0 : (uint64_t)((len - 1) / B3_CHUNK_LEN);  // last chunk index
  for (uint64_t c = 0; c < nlast; c++) {  // full chunks, merged as in the spec
    b3_out co = b3_chunk(in + c * B3_CHUNK_LEN, B3_CHUNK_LEN, key, c, base);
    uint32_t cv[8];
    b3_chaining(co, cv);
    uint64_t total = c + 1;
    while ((total & 1) == 0) {
      sp--;
      b3_out po = b3_parent(stack[sp], cv, key, base);
      b3_chaining(po, cv);
      total >>= 1;
    }
    for (int i = 0; i < 8; i++) stack[sp][i] = cv[i];
    sp++;
  }
  size_t loff = (size_t)(nlast * B3_CHUNK_LEN);
  b3_out o = b3_chunk(in + loff, len - loff, key, nlast, base);
  while (sp > 0) {
    uint32_t cv[8];
    b3_chaining(o, cv);
    sp--;
    o = b3_parent(stack[sp], cv, key, base);
  }
  for (size_t pos = 0, blkno = 0; pos < outlen; pos += 64, blkno++) {
    uint32_t t[16];
    b3_compress(o.cv, o.blk, blkno, o.blen, o.flags | B3_ROOT, t);
    for (size_t j = 0; j < 64 && pos + j < outlen; j++)
      out[pos + j] = (uint8_t)(t[j >> 2] >> (8 * (j & 3)));
  }
}

FASR_HD void b3_key_words(const uint8_t k[32], uint32_t w[8]) {
  b3_load(k, 32, w);  // w[8..15] zeroed, ignored
}

FASR_HD void b3_hash(const uint8_t* in, size_t len, uint8_t* out, size_t outlen) {
  uint32_t iv[8];
  b3_iv(iv);
  b3_hash_raw(in, len, iv, 0, out, outlen);
}

FASR_HD void b3_keyed_hash(const uint8_t key[32], const uint8_t* in, size_t len, uint8_t* out,
                           size_t outlen) {
  uint32_t k[16];
  b3_key_words(key, k);
  b3_hash_raw(in, len, k, B3_KEYED_HASH, out, outlen);
}

FASR_HD void b3_derive_key(const uint8_t* ctx, size_t ctxlen, const uint8_t* in, size_t len,
                           uint8_t* out, size_t outlen) {
  uint32_t iv[8], k[16];
  uint8_t ck[32];
  b3_iv(iv);
  b3_hash_raw(ctx, ctxlen, iv, B3_DERIVE_KEY_CONTEXT, ck, 32);
  b3_key_words(ck, k);
  b3_hash_raw(in, len, k, B3_DERIVE_KEY_MATERIAL, out, outlen);
}

}  // namespace fasr
#endif
