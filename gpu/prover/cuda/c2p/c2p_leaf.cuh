// C2' commit v0: salted column leaves and the partial Merkle tree (BLAKE3).
// Standalone (not wired into the prover).
//
// Leaf q of a codeword cw[M][Q] (row-major, leaf order):
//   bytes = u32 tree_domain || u64 len || [salt 32] || M x u64 (row 0 first),
//   len = 8 M; digest = derive_key(LEAF_CTX, bytes) (1 chunk: 8 M + 44 <= 1024).
// As LE u32 words: [0] domain, [1..2] len, [3..10] salt, [HW + 2k] lo(v_k),
// [HW + 1 + 2k] hi(v_k); header words HW = 11 salted, 3 unsalted (open
// profile, spec 10.6). Block b holds words 16 b .. 16 b + 15.
// salt(q) = keyed_hash(seed, "fasr.c2p.salt.v1" || u32 layer || u32 oracle ||
//   u64 q): 1 compression from the secret seed; never stored or absorbed.
// node = derive_key(NODE_CTX, left || right): 1 compression.
#ifndef C2P_LEAF_CUH
#define C2P_LEAF_CUH

#include <cstdint>
#include <cstddef>
#include "../fasr/blake3.cuh"

namespace c2p {

constexpr const char* LEAF_CTX = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
constexpr const char* NODE_CTX = "fasr-zkml 2026-11-06 spec-v1 merkle node";
// "fasr.c2p.salt.v1" as LE u32 words
constexpr uint32_t SALT_TAG0 = 0x72736166u, SALT_TAG1 = 0x7032632eu,
                   SALT_TAG2 = 0x6c61732eu, SALT_TAG3 = 0x31762e74u;

struct LeafArgs {
  const uint64_t* cw;      // [M][Q]
  size_t Q;                // leaves (row length)
  uint32_t tree_domain, layer, oracle;
  const uint32_t* seed;    // 8 words, device memory (secret)
  const uint32_t* keys;    // [0..7] leaf context key, [8..15] node context key
  uint32_t* subroots;      // [Q / P][8]
  uint32_t* dbg_digest;    // optional [Q][8] leaf digests (public, no salt)
};

#if defined(__CUDACC__)

// Runtime uniform 1u in a Hopper UR register (zero vector reg cost): forces
// ptxas to emit IMAD on the 32-wide FMA pipe instead of IADD3 on the ALU pipe.
__device__ __forceinline__ uint32_t b3_uone() {
  return (uint32_t)(gridDim.x != 0u);
}

// Offload BLAKE3 additions to FMA pipe (IMAD) while ALU runs XOR + ROTR.
__device__ __forceinline__ uint32_t b3_add_fma(uint32_t a, uint32_t b, uint32_t one) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t r;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b));
  return r;
#else
  return a + b;
#endif
}

template <uint32_t ZERO_MASK = 0u>
__device__ __forceinline__ void b3_g_fma(uint32_t v[16], int a, int b, int c, int d,
                                         const uint32_t m[16], int ix, int iy, uint32_t one) {
  if ((ZERO_MASK >> ix) & 1u) v[a] = b3_add_fma(v[a], v[b], one);
  else v[a] = v[a] + v[b] + m[ix];
  v[d] = fasr::b3_rotr(v[d] ^ v[a], 16);
  v[c] = b3_add_fma(v[c], v[d], one);
  v[b] = fasr::b3_rotr(v[b] ^ v[c], 12);
  if ((ZERO_MASK >> iy) & 1u) v[a] = b3_add_fma(v[a], v[b], one);
  else v[a] = v[a] + v[b] + m[iy];
  v[d] = fasr::b3_rotr(v[d] ^ v[a], 8);
  v[c] = b3_add_fma(v[c], v[d], one);
  v[b] = fasr::b3_rotr(v[b] ^ v[c], 7);
}

// 1 compression, first 8 output words (chaining value / digest), counter = 0.
template <uint32_t ZERO_MASK = 0u>
__device__ __forceinline__ void cmp8_z(const uint32_t cv[8], const uint32_t m[16], uint32_t blen,
                                       uint32_t flags, uint32_t out[8]) {
  static constexpr uint8_t P[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
  };
  const uint32_t one = b3_uone();
  uint32_t v[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                    0u, 0u, blen, flags};
#pragma unroll
  for (int r = 0; r < 7; r++) {
    b3_g_fma<ZERO_MASK>(v, 0, 4, 8, 12, m, P[r][0], P[r][1], one);
    b3_g_fma<ZERO_MASK>(v, 1, 5, 9, 13, m, P[r][2], P[r][3], one);
    b3_g_fma<ZERO_MASK>(v, 2, 6, 10, 14, m, P[r][4], P[r][5], one);
    b3_g_fma<ZERO_MASK>(v, 3, 7, 11, 15, m, P[r][6], P[r][7], one);
    b3_g_fma<ZERO_MASK>(v, 0, 5, 10, 15, m, P[r][8], P[r][9], one);
    b3_g_fma<ZERO_MASK>(v, 1, 6, 11, 12, m, P[r][10], P[r][11], one);
    b3_g_fma<ZERO_MASK>(v, 2, 7, 8, 13, m, P[r][12], P[r][13], one);
    b3_g_fma<ZERO_MASK>(v, 3, 4, 9, 14, m, P[r][14], P[r][15], one);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) out[i] = v[i] ^ v[i + 8];
}

// 1 compression, first 8 output words (chaining value / digest).
__device__ __forceinline__ void cmp8(const uint32_t cv[8], const uint32_t m[16], uint32_t blen,
                                     uint32_t flags, uint32_t out[8]) {
  cmp8_z<0u>(cv, m, blen, flags, out);
}

__device__ __forceinline__ void leaf_salt(const uint32_t seed[8], uint32_t layer, uint32_t oracle,
                                          uint64_t q, uint32_t salt[8]) {
  uint32_t m[16] = {SALT_TAG0, SALT_TAG1, SALT_TAG2, SALT_TAG3, layer, oracle,  // PIN_LABEL
                    (uint32_t)q, (uint32_t)(q >> 32), 0, 0, 0, 0, 0, 0, 0, 0};
  cmp8_z<0xFF00u>(seed, m, 32, fasr::B3_KEYED_HASH | fasr::B3_CHUNK_START | fasr::B3_CHUNK_END | fasr::B3_ROOT,
                  salt);
}

// Word idx of leaf q; v is the cached value whose halves straddle blocks.
template <int M, bool SALT = true>
__device__ __forceinline__ uint32_t leaf_word(const LeafArgs& a, size_t q, const uint32_t salt[8],
                                              int idx, uint64_t& v) {
  constexpr int HW = SALT ? 11 : 3;
  if (idx == 0) return a.tree_domain;
  if (idx == 1) return 8u * M;  // PIN_LEN
  if (idx == 2) return 0u;
  if (SALT && idx < 11) return salt[idx - 3];
  if (idx >= HW + 2 * M) return 0u;
  const int k = (idx - HW) >> 1;
  if (((idx - HW) & 1) == 0) {
    v = __ldg(a.cw + (size_t)k * a.Q + q);
    return (uint32_t)v;
  }
  return (uint32_t)(v >> 32);
}

template <int M, bool SALT = true>
__device__ __forceinline__ void leaf_digest(const LeafArgs& a, size_t q, uint32_t d[8],
                                            uint32_t salt[8]) {
  constexpr int NW = (SALT ? 11 : 3) + 2 * M;
  constexpr int NB = (NW + 15) / 16;
  static_assert(4 * NW <= 1024, "leaf must fit 1 chunk");
  if (SALT) {
    uint32_t seed[8];
#pragma unroll
    for (int i = 0; i < 8; i++) seed[i] = __ldg(a.seed + i);
    leaf_salt(seed, a.layer, a.oracle, q, salt);
  }
  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = __ldg(a.keys + i);
  uint64_t v = 0;
#pragma unroll
  for (int b = 0; b < NB; b++) {
    uint32_t m[16];
#pragma unroll
    for (int w = 0; w < 16; w++) m[w] = leaf_word<M, SALT>(a, q, salt, 16 * b + w, v);
    const uint32_t blen = (b == NB - 1) ? (uint32_t)(4 * NW - 64 * b) : 64u;
    uint32_t fl = fasr::B3_DERIVE_KEY_MATERIAL;
    if (b == 0) fl |= fasr::B3_CHUNK_START;
    if (b == NB - 1) fl |= fasr::B3_CHUNK_END | fasr::B3_ROOT;  // PIN_END
    cmp8(cv, m, blen, fl, cv);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) d[i] = cv[i];
}

__device__ __forceinline__ void node_hash(const uint32_t* nkey, const uint32_t l[8],
                                          const uint32_t r[8], uint32_t o[8]) {
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; }
  cmp8(nkey, m, 64,
       fasr::B3_DERIVE_KEY_MATERIAL | fasr::B3_CHUNK_START | fasr::B3_CHUNK_END | fasr::B3_ROOT, o);
}

// Shared-memory reduction of P = blockDim.x digests (power of 2) to 1. A
// thread with path (path2) != nullptr stores its sibling at each level.
__device__ __forceinline__ void subtree_reduce(uint32_t (*sd)[9], const uint32_t* nkey,
                                               uint32_t* out, uint32_t* path = nullptr,
                                               uint32_t* path2 = nullptr) {
  const int tid = threadIdx.x;
  for (int w = blockDim.x / 2, l = 0; w >= 1; w >>= 1, l++) {
    if (path || path2)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint32_t s = sd[(tid >> l) ^ 1][i];  // PIN_PATH
        if (path) path[8 * l + i] = s;
        if (path2) path2[8 * l + i] = s;
      }
    uint32_t o[8];
    if (tid < w) node_hash(nkey, sd[2 * tid], sd[2 * tid + 1], o);
    __syncthreads();
    if (tid < w)
#pragma unroll
      for (int i = 0; i < 8; i++) sd[tid][i] = o[i];
    __syncthreads();
  }
  if (tid == 0)
#pragma unroll
    for (int i = 0; i < 8; i++) out[i] = sd[0][i];
}

// 1 thread per leaf; 1 CTA = 1 subtree of P = blockDim.x leaves.
template <int M, bool SALT = true>
__global__ void __launch_bounds__(512) k_leaf_subtree(LeafArgs a) {
  __shared__ uint32_t sd[512][9];
  __shared__ uint32_t nkey[8];
  const size_t q = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (int i = threadIdx.x; i < 8; i += blockDim.x) nkey[i] = a.keys[8 + i];
  uint32_t d[8], salt[8];
  leaf_digest<M, SALT>(a, q, d, salt);
#pragma unroll
  for (int i = 0; i < 8; i++) sd[threadIdx.x][i] = d[i];
  if (a.dbg_digest)
    for (int i = 0; i < 8; i++) a.dbg_digest[q * 8 + i] = d[i];
  __syncthreads();
  subtree_reduce(sd, nkey, a.subroots + blockIdx.x * 8);
}

// Upper tree: CTA hashes 2 P input digests into 1 (P = blockDim.x).
__global__ void __launch_bounds__(512) k_tree_up(const uint32_t* in, const uint32_t* keys,
                                                 uint32_t* out) {
  __shared__ uint32_t sd[512][9];
  const size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  uint32_t l[8], r[8], o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { l[i] = in[(2 * j) * 8 + i]; r[i] = in[(2 * j + 1) * 8 + i]; }
  uint32_t nk[8];
#pragma unroll
  for (int i = 0; i < 8; i++) nk[i] = __ldg(keys + 8 + i);
  node_hash(nk, l, r, o);
#pragma unroll
  for (int i = 0; i < 8; i++) sd[threadIdx.x][i] = o[i];
  __syncthreads();
  subtree_reduce(sd, nk, out + blockIdx.x * 8);
}

#endif  // __CUDACC__

// Host: derive_key context key words.
inline void context_key(const char* ctx, uint32_t k[8]) {
  uint32_t iv[8];
  uint8_t ck[32];
  fasr::b3_iv(iv);
  size_t n = 0;
  while (ctx[n]) n++;
  fasr::b3_hash_raw((const uint8_t*)ctx, n, iv, fasr::B3_DERIVE_KEY_CONTEXT, ck, 32);
  for (int i = 0; i < 8; i++)
    k[i] = (uint32_t)ck[4 * i] | ((uint32_t)ck[4 * i + 1] << 8) | ((uint32_t)ck[4 * i + 2] << 16) |
           ((uint32_t)ck[4 * i + 3] << 24);
}

}  // namespace c2p
#endif
