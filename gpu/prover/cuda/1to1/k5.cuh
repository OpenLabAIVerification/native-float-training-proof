// K5: device side of the Ligero commit. Bodies are naive (one thread per leaf
// or node): correct, not fast.
//
// A hash H has static __device__ leaf_col(const uint64_t* col, size_t stride,
// size_t m_rows, uint8_t out[32]), leaf_ext(extf, uint8_t out[32]) and
// node(l[32], r[32], out[32]). KeccakH: the preimages of hash_col, hash_pair and
// hash_mask_leaf (zkml-reduction/src/hash_pcs.rs); keccakf as
// cuda/keccak_merkle.cu.
#ifndef ZKML_1TO1_K5_CUH
#define ZKML_1TO1_K5_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

namespace k5 {

namespace detail {
__device__ __forceinline__ uint64_t rotl64(uint64_t x, int y) { return (x << y) | (x >> (64 - y)); }

__device__ __forceinline__ void keccakf(uint64_t st[25]) {
    const uint64_t rc[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
        0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
        0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
        0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
        0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
        0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
        0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    const int rotc[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                          27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
    const int piln[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                          15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};
    uint64_t bc[5], t;
    for (int round = 0; round < 24; ++round) {
        for (int i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        for (int i = 0; i < 5; ++i) {
            t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = piln[i];
            bc[0] = st[j];
            st[j] = rotl64(t, rotc[i]);
            t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= rc[round];
    }
}

// Keccak-256 of n little-endian u64 words read at `stride` (rate 136 B = 17 words).
__device__ __forceinline__ void keccak_words(const uint64_t* base, size_t stride, size_t n, uint8_t* out) {
    uint64_t st[25];
    for (int i = 0; i < 25; ++i) st[i] = 0;
    int blk = 0;
    for (size_t i = 0; i < n; ++i) {
        st[blk] ^= base[i * stride];
        if (++blk == 17) { keccakf(st); blk = 0; }
    }
    uint8_t* sb = (uint8_t*)st;
    sb[blk * 8] ^= 0x01;
    sb[135] ^= 0x80;
    keccakf(st);
    for (int i = 0; i < 32; ++i) out[i] = sb[i];
}

__device__ __forceinline__ uint64_t le_word(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
}  // namespace detail

struct KeccakH {
    // hash_col over a strided column of canonical u64.
    static __device__ void leaf_col(const uint64_t* col, size_t stride, size_t m_rows, uint8_t out[32]) {
        detail::keccak_words(col, stride, m_rows, out);
    }
    // hash_mask_leaf: the EXT_D-element base column of the coordinates.
    static __device__ void leaf_ext(extf e, uint8_t out[32]) {
        uint64_t v[EXT_D];
        ext_to_ptr(e, v);
        detail::keccak_words(v, 1, EXT_D, out);
    }
    // hash_pair: Keccak-256(l || r).
    static __device__ void node(const uint8_t l[32], const uint8_t r[32], uint8_t out[32]) {
        uint64_t v[8];
        for (int i = 0; i < 4; ++i) { v[i] = detail::le_word(l + 8 * i); v[4 + i] = detail::le_word(r + 8 * i); }
        detail::keccak_words(v, 1, 8, out);
    }
};

namespace detail {
template <class H>
static __global__ void leaves_cols_k(const uint64_t* enc, size_t m_rows, size_t n_enc, size_t b, size_t poly_stride,
                                     size_t out_stride, uint8_t* out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= b * n_enc) return;
    size_t p = t / n_enc, j = t % n_enc;
    H::leaf_col(enc + p * poly_stride + j, n_enc, m_rows, out + (p * out_stride + j) * 32);
}
template <class H>
static __global__ void leaves_ext_k(const extf* enc, size_t n, uint8_t* out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) H::leaf_ext(enc[i], out + i * 32);
}
template <class H>
static __global__ void level_k(const uint8_t* in, uint8_t* out, size_t n_out, size_t b, size_t tree_bytes) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= b * n_out) return;
    size_t p = t / n_out, i = t % n_out;
    H::node(in + p * tree_bytes + 64 * i, in + p * tree_bytes + 64 * i + 32, out + p * tree_bytes + 32 * i);
}
static inline unsigned grid(size_t n) { return (unsigned)((n + 255) / 256); }
}  // namespace detail

// Batched: b trees with a poly stride (in u64); leaf j of poly p goes to digest
// p * out_stride + j (out_stride = 2 n_enc - 1 writes into levels_b trees).
template <class H>
int leaves_cols_b(cudaStream_t s, const uint64_t* enc, size_t m_rows, size_t n_enc, size_t b, size_t poly_stride,
                  size_t out_stride, uint8_t* out) {
    if (b * n_enc == 0) return 0;
    detail::leaves_cols_k<H>
        <<<detail::grid(b * n_enc), 256, 0, s>>>(enc, m_rows, n_enc, b, poly_stride, out_stride, out);
    return (int)cudaGetLastError();
}
template <class H>
int leaves_cols(cudaStream_t s, const uint64_t* enc, size_t m_rows, size_t n_enc, uint8_t* out) {
    return leaves_cols_b<H>(s, enc, m_rows, n_enc, 1, m_rows * n_enc, n_enc, out);
}
template <class H>
int leaves_ext(cudaStream_t s, const extf* enc, size_t n, uint8_t* out) {
    if (n == 0) return 0;
    detail::leaves_ext_k<H><<<detail::grid(n), 256, 0, s>>>(enc, n, out);
    return (int)cudaGetLastError();
}
// Batched: b trees, each 2 n_leaves - 1 digests (levels[0] = leaves, last =
// root), tree p at flat + p * (2 n_leaves - 1) * 32. n_leaves is a power of
// two.
template <class H>
int levels_b(cudaStream_t s, uint8_t* flat, size_t n_leaves, size_t b) {
    size_t tree_bytes = (2 * n_leaves - 1) * 32;
    size_t off = 0, len = n_leaves;
    while (len > 1) {
        size_t n_out = len / 2;
        detail::level_k<H><<<detail::grid(b * n_out), 256, 0, s>>>(flat + off * 32, flat + (off + len) * 32, n_out, b,
                                                                     tree_bytes);
        int rc = (int)cudaGetLastError();
        if (rc) return rc;
        off += len;
        len = n_out;
    }
    return 0;
}
// All levels kept, one tree.
template <class H>
int levels(cudaStream_t s, uint8_t* flat, size_t n_leaves) {
    return levels_b<H>(s, flat, n_leaves, 1);
}

namespace detail {
// One thread per (query, level): out[q * depth + k] = level_k[(idx_q >> k) ^ 1].
static __global__ void paths_k(const uint8_t* flat, size_t n_leaves, int depth, const uint64_t* idx, size_t n_idx,
                               uint8_t* out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_idx * (size_t)depth) return;
    size_t q = t / depth;
    int k = (int)(t % depth);
    size_t off = 0;
    for (int u = 0; u < k; ++u) off += n_leaves >> u;
    size_t node = (size_t)((idx[q] >> k) ^ 1ULL);
    const uint8_t* src = flat + (off + node) * 32;
    for (int i = 0; i < 32; ++i) out[t * 32 + i] = src[i];
}
}  // namespace detail

// Merkle paths of one tree for n_idx query indices (each < n_leaves).
inline int paths(cudaStream_t s, const uint8_t* flat, size_t n_leaves, const uint64_t* idx, size_t n_idx,
                 uint8_t* out) {
    int depth = 0;
    while (((size_t)1 << depth) < n_leaves) ++depth;
    if (depth == 0 || n_idx == 0) return 0;
    detail::paths_k<<<detail::grid(n_idx * (size_t)depth), 256, 0, s>>>(flat, n_leaves, depth, idx, n_idx, out);
    return (int)cudaGetLastError();
}

}  // namespace k5

#endif  // ZKML_1TO1_K5_CUH
