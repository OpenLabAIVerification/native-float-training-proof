// fasr-cuda b3par.cuh: the chunk-parallel absorb of the typed BLAKE3 chain C (GPURES GR-2, design 1.4.3 (a)).
//   s' = derive_key(CTX_ABSORB, s || hdr(0xA5, tag, len) || payload)      (tx.cuh, fasr_next/fs.rs)
// The input is one BLAKE3 message of 42 + len(tag) + len(payload) bytes. Past 1 KiB it is a chunk tree: every
// 1,024-byte chunk of the whole message (the s and header prefix included, so chunk edges do not follow the
// payload) is hashed by its own thread, then the chaining values are merged level by level, an odd node carried
// up (that pairing is the BLAKE3 tree shape: left subtrees full), the last parent with ROOT. Byte-equal to the
// blake3 crate. Up to B3P_MAX_CHUNKS chunks (4 MiB) per absorb; D_b is 1 MiB per layer.
#ifndef FASR_B3PAR_CUH
#define FASR_B3PAR_CUH

#include "tx.cuh"

namespace fasr {

constexpr uint32_t B3P_MAX_CHUNKS = 4096;

#if defined(__CUDACC__)

// One thread per chunk: the chaining value of chunk c of the virtual message pre ++ payload.
static __global__ void k_b3p_chunks(TxKeys keys, const TxState* st, TxTag tag, const uint8_t* pay, uint64_t plen,
                                    uint32_t nchunks, uint32_t* cvs) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nchunks) return;
  uint8_t pre[32 + 10 + TX_TAG_MAX];
  for (int i = 0; i < 32; i++) pre[i] = st->s[i];
  const uint32_t npre = 32 + (uint32_t)tx_put_hdr(pre + 32, TX_KIND_ABSORB, tag.b, tag.n, plen);
  const uint64_t total = (uint64_t)npre + plen;
  const uint64_t pos0 = (uint64_t)c * B3_CHUNK_LEN;
  const uint32_t n = (uint32_t)(total - pos0 < B3_CHUNK_LEN ? total - pos0 : B3_CHUNK_LEN);
  uint8_t buf[B3_CHUNK_LEN];
  for (uint32_t i = 0; i < n; i++) {
    const uint64_t pos = pos0 + i;
    buf[i] = pos < npre ? pre[pos] : pay[pos - npre];
  }
  b3_out o = b3_chunk(buf, n, keys.absorb, c, B3_DERIVE_KEY_MATERIAL);
  uint32_t cv[8];
  b3_chaining(o, cv);
  for (int i = 0; i < 8; i++) cvs[8 * (size_t)c + i] = cv[i];
}

// One block: merge the chaining values pairwise, level by level (an odd node is carried up), the last parent
// with ROOT; the 32 output bytes become the new s. `cvs` holds 2 x nchunks x 8 words (ping-pong).
static __global__ void k_b3p_merge(TxKeys keys, TxState* st, uint32_t* cvs, uint32_t nchunks) {
  uint32_t* cur = cvs;
  uint32_t* nxt = cvs + 8 * (size_t)nchunks;
  uint32_t n = nchunks;
  while (n > 1) {
    const uint32_t pairs = n / 2;
    const bool last = (n == 2);
    for (uint32_t i = threadIdx.x; i < pairs; i += blockDim.x) {
      b3_out po = b3_parent(cur + 8 * (size_t)(2 * i), cur + 8 * (size_t)(2 * i + 1), keys.absorb,
                            B3_DERIVE_KEY_MATERIAL);
      if (last) {
        uint32_t t[16];
        b3_compress(po.cv, po.blk, 0, po.blen, po.flags | B3_ROOT, t);
        for (int j = 0; j < 32; j++) st->s[j] = (uint8_t)(t[j >> 2] >> (8 * (j & 3)));
      } else {
        uint32_t cv[8];
        b3_chaining(po, cv);
        for (int j = 0; j < 8; j++) nxt[8 * (size_t)i + j] = cv[j];
      }
    }
    if ((n & 1) && threadIdx.x == 0)
      for (int j = 0; j < 8; j++) nxt[8 * (size_t)pairs + j] = cur[8 * (size_t)(n - 1) + j];
    __syncthreads();
    uint32_t* t = cur;
    cur = nxt;
    nxt = t;
    n = pairs + (n & 1);
  }
}

#endif  // __CUDACC__

}  // namespace fasr
#endif
