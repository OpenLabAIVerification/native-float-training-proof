// Device-side Keccak-256 Merkle-tree build -- the hash-PCS commit primitive.
//
// ICICLE's CUDA hash backend is the closed, license-gated download and is not
// in the gnark artifact we run (device/field/curve only), so its GPU Keccak is
// unavailable ("keccak_256_factory operation not supported on device CUDA").
// This is a self-contained, honest GPU Keccak-256 Merkle builder compiled
// through the same nvcc/cc-rs path as expand.cu, so the STARK-bet bench can
// measure GPU-hash-vs-GPU-MSM directly instead of extrapolating from a
// published throughput number.
//
// Model of a Ligero/Brakedown commit: N field elements -> RS rate-2 -> 2N
// codeword leaves (32 bytes each) -> binary Keccak-256 Merkle tree. We hash the
// 2N leaves at the base (32B -> 32B) then reduce log2(2N) internal levels
// (64B -> 32B). This counts the dominant hashing work; the RS/NTT encode is a
// separate field-op cost measured elsewhere. Throughput is reported per INPUT
// element N (not 2N) to line up with the MSM ns/elt convention.
//
// Keccak-256: rate = 136 bytes, capacity 512 bits, Keccak (not SHA3) padding
// (0x01 .. 0x80). Every input here is one absorb block (<= 64 bytes), so a
// single permutation per hash. This is a straightforward one-hash-per-thread
// implementation (no shared-memory batching tricks); a tuned kernel would be
// faster, so the resulting ns/elt is a conservative-to-fair GPU-hash figure.

#include <cuda_runtime.h>
#include <stdint.h>

#define ROTL64(x, y) (((x) << (y)) | ((x) >> (64 - (y))))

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
        // Theta
        for (int i = 0; i < 5; ++i)
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        for (int i = 0; i < 5; ++i) {
            t = bc[(i + 4) % 5] ^ ROTL64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        // Rho + Pi
        t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = piln[i];
            bc[0] = st[j];
            st[j] = ROTL64(t, rotc[i]);
            t = bc[0];
        }
        // Chi
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i)
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        // Iota
        st[0] ^= rc[round];
    }
}

// Keccak-256 of a single sub-rate block (inlen <= 135). Absorbs `in`, applies
// Keccak padding, permutes once, writes 32 output bytes.
__device__ __forceinline__ void keccak256(const uint8_t* in, int inlen, uint8_t* out) {
    uint64_t st[25];
    for (int i = 0; i < 25; ++i) st[i] = 0;
    uint8_t* sb = (uint8_t*)st;
    for (int i = 0; i < inlen; ++i) sb[i] ^= in[i];
    sb[inlen] ^= 0x01;   // Keccak padding start
    sb[135] ^= 0x80;     // rate-1 (136-byte rate) padding end
    keccakf(st);
    for (int i = 0; i < 32; ++i) out[i] = sb[i];
}

// Base layer: one thread hashes one 32-byte leaf -> 32-byte node.
static __global__ void leaf_hash_kernel(const uint8_t* __restrict__ leaves,
                                        uint8_t* __restrict__ nodes,
                                        size_t n_leaves) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_leaves) keccak256(leaves + i * 32, 32, nodes + i * 32);
}

// Internal layer: one thread hashes a 64-byte pair (two children) -> 32 bytes.
static __global__ void merge_kernel(const uint8_t* __restrict__ in,
                                    uint8_t* __restrict__ out,
                                    size_t n_out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_out) keccak256(in + i * 64, 64, out + i * 32);
}

// --- WS5: real Ligero column hashing (leaf = Keccak-256 of a whole column) ---
//
// A Ligero leaf is the hash of one codeword COLUMN: m_rows field elements =
// m_rows*8 bytes (Goldilocks, little-endian) -- far past one 136-byte rate
// block, so this streams the sponge. The column is strided in the row-major
// encoded matrix (element i of column j is data[i*n_enc + j]); absorbing the
// u64 directly matches `x.into_bigint().to_bytes_le()` on little-endian.

// Streaming Keccak-256 of a strided column of `m_rows` u64 -> 32-byte leaf.
__device__ __forceinline__ void keccak256_col(const uint64_t* __restrict__ base, size_t stride,
                                              size_t m_rows, uint8_t* __restrict__ out) {
    uint64_t st[25];
    for (int i = 0; i < 25; ++i) st[i] = 0;
    int blk = 0;                       // absorbed u64 in the current rate block (0..16)
    for (size_t i = 0; i < m_rows; ++i) {
        st[blk] ^= base[i * stride];
        if (++blk == 17) { keccakf(st); blk = 0; }   // rate = 136 B = 17 u64
    }
    uint8_t* sb = (uint8_t*)st;
    sb[blk * 8] ^= 0x01;               // pad start (message len is a multiple of 8)
    sb[135] ^= 0x80;                   // pad end at rate-1
    keccakf(st);
    for (int i = 0; i < 32; ++i) out[i] = sb[i];
}

// One thread per column j: hash column j of the encoded matrix -> leaf j.
static __global__ void column_hash_kernel(const uint64_t* __restrict__ data, uint8_t* __restrict__ leaves,
                                          size_t m_rows, size_t n_enc) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_enc) keccak256_col(data + j, n_enc, m_rows, leaves + j * 32);
}

// The Goldilocks NTT (cuda/goldilocks_ntt.cu, same lib) -- launch-only.
extern "C" int zkml_goldilocks_ntt_batch(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n);

// Full all-GPU Ligero/Goldilocks commit COST: RS encode (batched NTT of the
// zero-padded rows) + column-hash + Merkle tree, device-timed end to end.
// h_data: m_rows x n_enc row-major, rows already zero-padded to n_enc. h_tw:
// n_enc/2 twiddles. Writes the 32-byte root and ns PER INPUT element (input =
// m_rows * m_cols, m_cols = n_enc/2). Returns cudaError_t (0 = success).
extern "C" int zkml_ligero_commit_ns(const uint64_t* h_data, const uint64_t* h_tw, size_t m_rows, size_t n_enc,
                                     double* out_ns_per_in, uint8_t* out_root) {
    size_t n_leaves = n_enc;                 // one leaf per codeword column
    size_t dbytes = m_rows * n_enc * sizeof(uint64_t);
    uint64_t *d_data, *d_tw;
    uint8_t *d_a, *d_b;
    cudaError_t e;
    if ((e = cudaMalloc(&d_data, dbytes))) return e;
    if ((e = cudaMalloc(&d_tw, (n_enc / 2) * sizeof(uint64_t)))) return e;
    if ((e = cudaMalloc(&d_a, n_leaves * 32))) return e;
    if ((e = cudaMalloc(&d_b, n_leaves * 32))) return e;
    cudaMemcpy(d_tw, h_tw, (n_enc / 2) * sizeof(uint64_t), cudaMemcpyHostToDevice);

    const int threads = 256;
    auto build = [&]() {
        cudaMemcpy(d_data, h_data, dbytes, cudaMemcpyHostToDevice);  // fresh input each build
        zkml_goldilocks_ntt_batch(d_data, d_tw, m_rows, n_enc);      // RS encode, in place
        unsigned int cb = (unsigned int)((n_enc + threads - 1) / threads);
        column_hash_kernel<<<cb, threads>>>(d_data, d_a, m_rows, n_enc);
        size_t cur = n_leaves;
        uint8_t *src = d_a, *dst = d_b;
        while (cur > 1) {
            size_t n_out = cur / 2;
            unsigned int b = (unsigned int)((n_out + threads - 1) / threads);
            merge_kernel<<<b, threads>>>(src, dst, n_out);
            uint8_t* tmp = src; src = dst; dst = tmp;
            cur = n_out;
        }
        return src;  // root buffer
    };

    build();                       // warm
    if ((e = cudaDeviceSynchronize())) return e;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    uint8_t* root = build();
    cudaEventRecord(t1);
    if ((e = cudaEventSynchronize(t1))) return e;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    cudaMemcpy(out_root, root, 32, cudaMemcpyDeviceToHost);
    size_t n_input = m_rows * (n_enc / 2);
    *out_ns_per_in = (double)ms * 1e6 / (double)n_input;
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_data);
    cudaFree(d_tw);
    cudaFree(d_a);
    cudaFree(d_b);
    return cudaGetLastError();
}

// Real GPU commit producing OPEN-READY state: RS encode (in-place NTT) + column
// hash, returning the encoded codeword matrix and the n_enc leaf digests to the
// host (the Merkle tree upper levels are cheaply rebuilt CPU-side). h_data is
// m_rows x n_enc row-major with rows zero-padded to n_enc. Not timed. Returns
// cudaError_t (0 = success).
extern "C" int zkml_ligero_commit(const uint64_t* h_data, const uint64_t* h_tw, size_t m_rows, size_t n_enc,
                                  uint64_t* out_encoded, uint8_t* out_leaves) {
    size_t dbytes = m_rows * n_enc * sizeof(uint64_t);
    uint64_t *d_data, *d_tw;
    uint8_t* d_leaves;
    cudaError_t e;
    if ((e = cudaMalloc(&d_data, dbytes))) return e;
    if ((e = cudaMalloc(&d_tw, (n_enc / 2) * sizeof(uint64_t)))) return e;
    if ((e = cudaMalloc(&d_leaves, n_enc * 32))) return e;
    cudaMemcpy(d_data, h_data, dbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tw, h_tw, (n_enc / 2) * sizeof(uint64_t), cudaMemcpyHostToDevice);
    zkml_goldilocks_ntt_batch(d_data, d_tw, m_rows, n_enc);        // RS encode, in place
    const int threads = 256;
    unsigned int cb = (unsigned int)((n_enc + threads - 1) / threads);
    column_hash_kernel<<<cb, threads>>>(d_data, d_leaves, m_rows, n_enc);
    if ((e = cudaDeviceSynchronize())) return e;
    cudaMemcpy(out_encoded, d_data, dbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_leaves, d_leaves, n_enc * 32, cudaMemcpyDeviceToHost);
    cudaFree(d_data);
    cudaFree(d_tw);
    cudaFree(d_leaves);
    return cudaGetLastError();
}

// Builds a full binary Keccak-256 Merkle tree over 2*n_input leaves and returns
// the wall-clock ns PER INPUT ELEMENT of the build (device-timed, excludes
// allocation, warmed once). Leaf contents are zero-filled -- a throughput
// microbench, not a real commitment. Returns a cudaError_t (0 = success).
extern "C" int zkml_keccak_merkle_ns(size_t n_input, double* out_ns_per_elt) {
    if (n_input == 0) { *out_ns_per_elt = 0.0; return cudaSuccess; }
    size_t n_leaves = 2 * n_input;

    uint8_t *d_leaves, *d_a, *d_b;
    cudaError_t e;
    if ((e = cudaMalloc(&d_leaves, n_leaves * 32))) return e;
    if ((e = cudaMalloc(&d_a, n_leaves * 32))) return e;   // ping
    if ((e = cudaMalloc(&d_b, n_leaves * 32))) return e;   // pong
    cudaMemset(d_leaves, 0, n_leaves * 32);

    const int threads = 256;
    auto build = [&]() {
        unsigned int blocks = (unsigned int)((n_leaves + threads - 1) / threads);
        leaf_hash_kernel<<<blocks, threads>>>(d_leaves, d_a, n_leaves);
        // Reduce up the tree: cur nodes in d_a -> cur/2 in d_b, then swap.
        size_t cur = n_leaves;
        uint8_t *src = d_a, *dst = d_b;
        while (cur > 1) {
            size_t n_out = cur / 2;
            unsigned int b = (unsigned int)((n_out + threads - 1) / threads);
            merge_kernel<<<b, threads>>>(src, dst, n_out);
            uint8_t* tmp = src; src = dst; dst = tmp;
            cur = n_out;
        }
    };

    build();                       // warm
    if ((e = cudaDeviceSynchronize())) return e;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    build();
    cudaEventRecord(t1);
    if ((e = cudaEventSynchronize(t1))) return e;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    *out_ns_per_elt = (double)ms * 1e6 / (double)n_input;
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_leaves);
    cudaFree(d_a);
    cudaFree(d_b);
    return cudaGetLastError();
}

// ===========================================================================
// Track A: device SHA-256 chunk hash for the cast REVEAL absorb.
//
// The Fiat-Shamir transcript (src/transcript.rs) and the cast reveal chunk tree
// (src/cast.rs `absorb_revealed_cpu`) are SHA-256 — NOT Keccak. So keeping the
// reveal device-resident and hashing it on-device (only the small chunk digests
// cross back to the host) requires an on-device SHA-256 whose per-chunk digests
// are BIT-IDENTICAL to the CPU chunk tree. Using the Keccak Merkle kernel above
// would change every digest and diverge the transcript; the Rust gate test
// (cast::tests::gpu_reveal_absorb_matches_cpu_bit_exact) enforces this.
//
// One thread hashes one chunk (= `chunk_records` reveal records = `chunk_bytes`
// bytes of the flat 18-byte-record buffer), mirroring the CPU `par_chunks`
// granularity exactly, so the CPU reference (src/cast.rs `chunk_sha256_cpu`) is
// a faithful mirror. Standard SHA-256 (FIPS 180-4): big-endian words, 0x80 pad,
// 64-bit big-endian bit-length trailer.
// ===========================================================================

__device__ __constant__ uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

__device__ __forceinline__ uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

// Compress one 64-byte block into the eight-word state.
__device__ __forceinline__ void sha256_block(uint32_t st[8], const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | ((uint32_t)p[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// SHA-256 of `len` bytes at `data` -> 32-byte big-endian digest, streaming.
__device__ void sha256_bytes(const uint8_t* data, size_t len, uint8_t* out) {
    uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= len; i += 64) sha256_block(st, data + i);
    // Final padded block(s): copy remaining <64 bytes, append 0x80, pad with
    // zeros, then the 64-bit big-endian bit length; spills to a second block
    // when the remainder leaves no room for the 8-byte length (rem >= 56).
    uint8_t buf[128];
    size_t rem = len - i;
    for (size_t j = 0; j < rem; ++j) buf[j] = data[i + j];
    buf[rem] = 0x80;
    size_t padlen = (rem < 56) ? 64 : 128;
    for (size_t j = rem + 1; j < padlen - 8; ++j) buf[j] = 0;
    uint64_t bitlen = (uint64_t)len * 8;
    for (int j = 0; j < 8; ++j) buf[padlen - 1 - j] = (uint8_t)(bitlen >> (8 * j));
    sha256_block(st, buf);
    if (padlen == 128) sha256_block(st, buf + 64);
    for (int j = 0; j < 8; ++j) {
        out[j * 4 + 0] = (uint8_t)(st[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(st[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(st[j] >> 8);
        out[j * 4 + 3] = (uint8_t)(st[j]);
    }
}

// One thread per chunk: SHA-256 of chunk c's byte range -> digest c. The last
// chunk is short when n_records is not a multiple of chunk_records, matching the
// CPU `par_chunks` boundary exactly.
static __global__ void sha256_chunk_kernel(const uint8_t* __restrict__ data, size_t total_bytes,
                                           size_t chunk_bytes, size_t n_chunks,
                                           uint8_t* __restrict__ out) {
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    size_t start = c * chunk_bytes;
    size_t len = chunk_bytes;
    if (start + len > total_bytes) len = total_bytes - start;
    sha256_bytes(data + start, len, out + c * 32);
}

// Host-buffer entry: upload the flat reveal record buffer, hash per chunk on the
// device, return only the n_chunks*32 digests. Returns cudaError_t (0 = ok).
extern "C" int zkml_sha256_chunks(const uint8_t* h_bytes, size_t n_records, size_t record_len,
                                  size_t chunk_records, uint8_t* out_digests) {
    if (n_records == 0) return cudaSuccess;
    size_t total = n_records * record_len;
    size_t chunk_bytes = chunk_records * record_len;
    size_t n_chunks = (n_records + chunk_records - 1) / chunk_records;
    uint8_t *d_in, *d_out;
    cudaError_t e;
    if ((e = cudaMalloc(&d_in, total))) return e;
    if ((e = cudaMalloc(&d_out, n_chunks * 32))) { cudaFree(d_in); return e; }
    if ((e = cudaMemcpy(d_in, h_bytes, total, cudaMemcpyHostToDevice))) {
        cudaFree(d_in); cudaFree(d_out); return e;
    }
    const int threads = 128;
    unsigned int blocks = (unsigned int)((n_chunks + threads - 1) / threads);
    sha256_chunk_kernel<<<blocks, threads>>>(d_in, total, chunk_bytes, n_chunks, d_out);
    if ((e = cudaDeviceSynchronize())) { cudaFree(d_in); cudaFree(d_out); return e; }
    e = cudaMemcpy(out_digests, d_out, n_chunks * 32, cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_out);
    if (e) return e;
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Redesign A: POOLED single-launch chunk hash (kills the per-cast alloc churn).
//
// The cast reveal absorb (src/cast.rs) issues ONE device call PER CAST
// (~1409/step). zkml_sha256_chunks above cudaMalloc's + cudaFree's BOTH the
// input and output buffers on EVERY call — for 1409 tiny calls (and the multi-GB
// master-cast buffers) that alloc/free churn is the orchestration wall that made
// the GPU reveal-absorb LOSE on the box (cast.absorb 0.9s CPU -> 46s). This entry
// keeps GROW-ONLY persistent device scratch, reused across ALL calls and never
// freed, so each call is just H2D + one kernel launch (all chunks at once) + D2H
// with ZERO per-call allocation. The kernel, chunk boundaries and byte layout are
// identical to zkml_sha256_chunks, so the per-chunk digests — hence the
// Fiat-Shamir transcript — are BIT-IDENTICAL. NOT thread-safe by itself: the Rust
// wrapper (gpu_ntt::sha256_chunk_digests_pooled) serializes with a Mutex (the
// reveal absorb is already serialized by the &mut Transcript borrow, so there is
// no real contention).
static uint8_t* g_sha_pool_in = nullptr;
static size_t   g_sha_pool_in_cap = 0;
static uint8_t* g_sha_pool_out = nullptr;
static size_t   g_sha_pool_out_cap = 0;

// Grow a persistent device buffer to at least `need` bytes (grow-only, with 50%
// slack so a slowly rising size does not realloc every call). Returns 0 on ok.
static cudaError_t sha_ensure_pool(uint8_t** buf, size_t* cap, size_t need) {
    if (*cap >= need) return cudaSuccess;
    if (*buf) { cudaFree(*buf); *buf = nullptr; *cap = 0; }
    size_t newcap = need + (need >> 1);
    cudaError_t e = cudaMalloc(buf, newcap);
    if (e) { *buf = nullptr; *cap = 0; return e; }
    *cap = newcap;
    return cudaSuccess;
}

extern "C" int zkml_sha256_chunks_pooled(const uint8_t* h_bytes, size_t n_records, size_t record_len,
                                         size_t chunk_records, uint8_t* out_digests) {
    if (n_records == 0) return cudaSuccess;
    size_t total = n_records * record_len;
    size_t chunk_bytes = chunk_records * record_len;
    size_t n_chunks = (n_records + chunk_records - 1) / chunk_records;
    cudaError_t e;
    if ((e = sha_ensure_pool(&g_sha_pool_in, &g_sha_pool_in_cap, total))) return e;
    if ((e = sha_ensure_pool(&g_sha_pool_out, &g_sha_pool_out_cap, n_chunks * 32))) return e;
    if ((e = cudaMemcpy(g_sha_pool_in, h_bytes, total, cudaMemcpyHostToDevice))) return e;
    const int threads = 128;
    unsigned int blocks = (unsigned int)((n_chunks + threads - 1) / threads);
    sha256_chunk_kernel<<<blocks, threads>>>(g_sha_pool_in, total, chunk_bytes, n_chunks, g_sha_pool_out);
    if ((e = cudaDeviceSynchronize())) return e;
    e = cudaMemcpy(out_digests, g_sha_pool_out, n_chunks * 32, cudaMemcpyDeviceToHost);
    if (e) return e;
    return cudaGetLastError();
}

// Residency entry (GPU_PIPELINE Scope C): the flat reveal buffer is ALREADY on
// the device (produced by a GPU reveal-build); hash it in place and bring back
// only the digests — no O(weight) host<->device copy of the reveal. Identical
// digests to zkml_sha256_chunks. Returns cudaError_t (0 = ok).
extern "C" int zkml_sha256_chunks_dev(const uint8_t* d_bytes, size_t n_records, size_t record_len,
                                      size_t chunk_records, uint8_t* out_digests) {
    if (n_records == 0) return cudaSuccess;
    size_t total = n_records * record_len;
    size_t chunk_bytes = chunk_records * record_len;
    size_t n_chunks = (n_records + chunk_records - 1) / chunk_records;
    uint8_t* d_out;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n_chunks * 32))) return e;
    const int threads = 128;
    unsigned int blocks = (unsigned int)((n_chunks + threads - 1) / threads);
    sha256_chunk_kernel<<<blocks, threads>>>(d_bytes, total, chunk_bytes, n_chunks, d_out);
    if ((e = cudaDeviceSynchronize())) { cudaFree(d_out); return e; }
    e = cudaMemcpy(out_digests, d_out, n_chunks * 32, cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    if (e) return e;
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Lane D (device-resident reveal buffer): make a reveal buffer resident so the
// per-step absorb re-hashes it in place (zkml_sha256_chunks_dev) with NO
// re-upload. The pooled entry above re-copies the whole reveal H->D every step;
// for STABLE master weights the reveal is byte-identical every step, so upload
// ONCE here (device-resident until freed) and re-hash resident. Distinct from
// gl2's zkml_gl2_register (that one is uint64 elements; this is raw bytes and
// lives in this file so the reveal absorb owns its own residency lifetime).
// Returns the device pointer (nullptr on failure); free with
// zkml_sha256_free_bytes.
extern "C" const uint8_t* zkml_sha256_register_bytes(const uint8_t* h_bytes, size_t n) {
    if (n == 0) return nullptr;
    uint8_t* d = nullptr;
    if (cudaMalloc(&d, n)) return nullptr;
    if (cudaMemcpy(d, h_bytes, n, cudaMemcpyHostToDevice)) { cudaFree(d); return nullptr; }
    return d;
}

extern "C" void zkml_sha256_free_bytes(const uint8_t* d) {
    if (d) cudaFree((void*)d);
}

// Native private Ligero keeps the coefficients, evaluated columns and every
// Merkle level on device. Only roots and the proof's queried data cross back.
#include "goldilocks.cuh"
#include <new>

namespace {
template <typename T>
struct NativeDeviceBuffer {
    T* ptr = nullptr;
    NativeDeviceBuffer() = default;
    NativeDeviceBuffer(const NativeDeviceBuffer&) = delete;
    NativeDeviceBuffer& operator=(const NativeDeviceBuffer&) = delete;

    ~NativeDeviceBuffer() {
        if (ptr != nullptr) cudaFree(ptr);
    }

    int allocate(size_t count) {
        if (count == 0 || count > SIZE_MAX / sizeof(T)) return cudaErrorInvalidValue;
        return cudaMalloc(&ptr, count * sizeof(T));
    }

    int upload(const T* host, size_t count) {
        int status = allocate(count);
        if (status != cudaSuccess) return status;
        return cudaMemcpy(ptr, host, count * sizeof(T), cudaMemcpyHostToDevice);
    }
};

struct NativeLigeroRows {
    size_t rows;
    size_t message_width;
    size_t encoded_width;
    NativeDeviceBuffer<uint64_t> coefficients;
    NativeDeviceBuffer<uint64_t> encoded;
    NativeDeviceBuffer<uint8_t> tree;

    NativeLigeroRows(size_t r, size_t m, size_t e) :
        rows(r), message_width(m), encoded_width(e) {}
};

constexpr unsigned native_threads = 128;

static unsigned native_blocks(size_t count) {
    return static_cast<unsigned>((count + native_threads - 1) / native_threads);
}

__global__ void native_ligero_pad_rows(const uint64_t* coefficients,
                                     uint64_t* encoded,
                                     size_t rows, size_t width, size_t n_enc) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_enc) return;
    size_t col = i % n_enc;
    encoded[i] = col < width ? coefficients[(i / n_enc) * width + col] : 0;
}

// Match zkml_reduction::adamw_native_private_pcs::hash_private_mask_leaf:
// domain (with the trailing NUL), then c0/c1 in canonical little-endian,
// then the 16-byte nonce. The two NTT rows are real and imaginary coefficients.
__device__ __forceinline__ void native_ligero_mask_hash(
    uint64_t c0, uint64_t c1, const uint8_t* nonce, uint8_t* result) {
    const char domain[] = "OP3-NATIVE-JOINT-MASK-LEAF-v3\0";
    constexpr int domain_bytes = sizeof(domain) - 1;
    uint8_t preimage[domain_bytes + 32];
    for (int i = 0; i < domain_bytes; ++i) preimage[i] = domain[i];
    for (int i = 0; i < 8; ++i) {
        preimage[domain_bytes + i] = static_cast<uint8_t>(c0 >> (8 * i));
        preimage[domain_bytes + 8 + i] = static_cast<uint8_t>(c1 >> (8 * i));
    }
    for (int i = 0; i < 16; ++i) preimage[domain_bytes + 16 + i] = nonce[i];
    keccak256(preimage, sizeof(preimage), result);
}

__global__ void native_ligero_mask_leaves(const uint64_t* encoded,
                                          const uint8_t* nonces,
                                          uint8_t* leaves, size_t n_enc) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_enc) {
        native_ligero_mask_hash(encoded[j], encoded[n_enc + j],
                                nonces + j * 16, leaves + j * 32);
    }
}

__global__ void native_ligero_combine(const uint64_t* coefficients,
                                     const gl2* row_weights, gl2* result,
                                     size_t rows, size_t width) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    gl2 sum = gl2_zero();
    for (size_t r = 0; r < rows; ++r) {
        sum = gl2_add(sum, gl2_scale_base(row_weights[r], coefficients[r * width + j]));
    }
    result[j] = sum;
}

__global__ void native_ligero_columns(const uint64_t* encoded, const uint32_t* indices,
                                     uint64_t* output, size_t count,
                                     size_t rows, size_t width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * count) output[i] = encoded[(i % rows) * width + indices[i / rows]];
}

__global__ void native_ligero_nodes(const uint8_t* tree, const uint32_t* offsets,
                                   uint8_t* output, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * 32) output[i] = tree[static_cast<size_t>(offsets[i / 32]) * 32 + (i % 32)];
}

static int commit_native_rows(NativeLigeroRows& state, const uint64_t* coefficients,
                              const uint64_t* twiddles, const uint8_t* salts,
                              uint8_t* root) {
    const size_t rows = state.rows;
    const size_t width = state.message_width;
    const size_t n_enc = state.encoded_width;
    const size_t nodes = 2 * n_enc - 1;
    const size_t encoded_elements = rows * n_enc;

    int rc = state.coefficients.upload(coefficients, rows * width);
    if (rc != cudaSuccess) return rc;
    if ((rc = state.encoded.allocate(encoded_elements)) != cudaSuccess) return rc;
    if ((rc = state.tree.allocate(nodes * 32)) != cudaSuccess) return rc;
    NativeDeviceBuffer<uint64_t> device_twiddles;
    if ((rc = device_twiddles.upload(twiddles, n_enc / 2)) != cudaSuccess) return rc;

    native_ligero_pad_rows<<<native_blocks(encoded_elements), native_threads>>>(
        state.coefficients.ptr, state.encoded.ptr, rows, width, n_enc);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    rc = zkml_goldilocks_ntt_batch(state.encoded.ptr, device_twiddles.ptr, rows, n_enc);
    if (rc != cudaSuccess) return rc;

    NativeDeviceBuffer<uint8_t> device_salts;
    if (salts != nullptr) {
        if ((rc = device_salts.upload(salts, n_enc * 16)) != cudaSuccess) return rc;
        native_ligero_mask_leaves<<<native_blocks(n_enc), native_threads>>>(
            state.encoded.ptr, device_salts.ptr, state.tree.ptr, n_enc);
    } else {
        column_hash_kernel<<<native_blocks(n_enc), native_threads>>>(
            state.encoded.ptr, state.tree.ptr, rows, n_enc);
    }
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;

    size_t offset = 0;
    for (size_t count = n_enc; count > 1; count /= 2) {
        const size_t next = offset + count;
        merge_kernel<<<native_blocks(count / 2), native_threads>>>(
            state.tree.ptr + offset * 32, state.tree.ptr + next * 32, count / 2);
        if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        offset = next;
    }
    return cudaMemcpy(root, state.tree.ptr + offset * 32, 32, cudaMemcpyDeviceToHost);
}
}  // namespace

extern "C" void* zkml_ligero_native_resident_commit(
    const uint64_t* coefficients, const uint64_t* twiddles, size_t rows, size_t width,
    size_t n_enc, const uint8_t* salts, uint8_t* root, int* status) {
    // Goldilocks NTT sizes use uint32_t. Native profile is far below this bound.
    if (coefficients == nullptr || twiddles == nullptr || root == nullptr ||
        rows == 0 || rows > UINT32_MAX || n_enc < 2 || n_enc > (1u << 30) ||
        (n_enc & (n_enc - 1)) != 0 || width == 0 || width > n_enc ||
        (salts != nullptr && rows != 2) || rows > (SIZE_MAX / sizeof(uint64_t)) / n_enc) {
        *status = cudaErrorInvalidValue;
        return nullptr;
    }
    NativeLigeroRows* state = new (std::nothrow) NativeLigeroRows(rows, width, n_enc);
    if (state == nullptr) {
        *status = cudaErrorMemoryAllocation;
        return nullptr;
    }
    *status = commit_native_rows(*state, coefficients, twiddles, salts, root);
    if (*status != cudaSuccess) {
        delete state;
        return nullptr;
    }
    return state;
}

extern "C" void zkml_ligero_native_resident_free(void* ptr) {
    delete static_cast<NativeLigeroRows*>(ptr);
}

extern "C" int zkml_ligero_native_resident_combine(
    const void* ptr, const uint64_t* row_weights, uint64_t* output) {
    const auto& state = *static_cast<const NativeLigeroRows*>(ptr);
    NativeDeviceBuffer<gl2> device_weights, result;
    int rc = device_weights.allocate(state.rows);
    if (rc != cudaSuccess) return rc;
    rc = cudaMemcpy(device_weights.ptr, row_weights, state.rows * sizeof(gl2),
                    cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) return rc;
    if ((rc = result.allocate(state.message_width)) != cudaSuccess) return rc;
    native_ligero_combine<<<native_blocks(state.message_width), native_threads>>>(
        state.coefficients.ptr, device_weights.ptr, result.ptr, state.rows, state.message_width);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    return cudaMemcpy(output, result.ptr, state.message_width * sizeof(gl2), cudaMemcpyDeviceToHost);
}

extern "C" int zkml_ligero_native_resident_columns(
    const void* ptr, const uint32_t* indices, size_t count, uint64_t* output) {
    const auto& state = *static_cast<const NativeLigeroRows*>(ptr);
    if (count == 0) return cudaSuccess;
    if (count > (SIZE_MAX / sizeof(uint64_t)) / state.rows) return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (indices[i] >= state.encoded_width) return cudaErrorInvalidValue;
    }
    NativeDeviceBuffer<uint32_t> device_indices;
    NativeDeviceBuffer<uint64_t> result;
    int rc = device_indices.upload(indices, count);
    if (rc != cudaSuccess) return rc;
    const size_t length = count * state.rows;
    if ((rc = result.allocate(length)) != cudaSuccess) return rc;
    native_ligero_columns<<<native_blocks(length), native_threads>>>(
        state.encoded.ptr, device_indices.ptr, result.ptr, count, state.rows, state.encoded_width);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    return cudaMemcpy(output, result.ptr, length * sizeof(uint64_t), cudaMemcpyDeviceToHost);
}

extern "C" int zkml_ligero_native_resident_nodes(
    const void* ptr, const uint32_t* offsets, size_t count, uint8_t* output) {
    const auto& state = *static_cast<const NativeLigeroRows*>(ptr);
    if (count == 0) return cudaSuccess;
    if (count > SIZE_MAX / 32) return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (offsets[i] >= 2 * state.encoded_width - 1) return cudaErrorInvalidValue;
    }
    NativeDeviceBuffer<uint32_t> device_offsets;
    NativeDeviceBuffer<uint8_t> result;
    int rc = device_offsets.upload(offsets, count);
    if (rc != cudaSuccess) return rc;
    const size_t bytes = count * 32;
    if ((rc = result.allocate(bytes)) != cudaSuccess) return rc;
    native_ligero_nodes<<<native_blocks(bytes), native_threads>>>(
        state.tree.ptr, device_offsets.ptr, result.ptr, count);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    return cudaMemcpy(output, result.ptr, bytes, cudaMemcpyDeviceToHost);
}

// Verifier upload buffers represent only public openings and transcript
// challenges. The sparse Merkle topology is derived by the Rust verifier
// from the challenge indices, never supplied by a proof.
struct NativeLigeroVerifyInput {
    const uint64_t* originals;
    const uint64_t* masks;
    const uint8_t* nonces;
    const uint32_t* indices;
    const uint64_t* coefficients;
    const uint64_t* weights;
    const uint32_t* leaves;
    const uint8_t* frontier;
    const uint32_t* children;
    const uint32_t* level_counts;
    size_t rows;
    size_t width;
    size_t encoded;
    size_t queries;
    size_t leaf_count;
    size_t frontier_count;
    size_t parent_count;
    size_t level_count;
};

namespace {
static_assert(sizeof(gl2) == 2 * sizeof(uint64_t), "native verifier expects two field words");

__global__ void native_ligero_verify_leaves(
    const uint64_t* originals, const gl2* masks, const uint8_t* nonces,
    const uint32_t* leaf_queries, uint8_t* tree, size_t leaves, size_t rows) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= leaves) return;
    const size_t query = leaf_queries[index];
    uint8_t* out = tree + index * 96;
    keccak256_col(originals + query * rows, 1, rows, out);
    auto mask = masks[2 * query];
    auto blinder = masks[2 * query + 1];
    native_ligero_mask_hash(mask.c0, mask.c1, nonces + query * 32, out + 32);
    native_ligero_mask_hash(blinder.c0, blinder.c1, nonces + query * 32 + 16, out + 64);
}

__global__ void native_ligero_verify_parents(
    const uint32_t* children, uint8_t* tree, size_t parent_start, size_t count) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count * 3) return;
    size_t parent = j / 3;
    size_t digest = j % 3;
    const uint8_t* left = tree + static_cast<size_t>(children[parent * 2]) * 96 + digest * 32;
    const uint8_t* right = tree + static_cast<size_t>(children[parent * 2 + 1]) * 96 + digest * 32;
    uint8_t pair[64];
    for (size_t i = 0; i < 32; ++i) {
        pair[i] = left[i];
        pair[i + 32] = right[i];
    }
    keccak256(pair, 64, tree + (parent_start + parent) * 96 + digest * 32);
}

__global__ void native_ligero_verify_claim(
    const uint64_t* coefficients, const gl2* column_weights, gl2* result, size_t width) {
    __shared__ gl2 values[native_threads];
    gl2 sum = gl2_zero();
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) {
        gl2 coeff = {coefficients[i], coefficients[width + i]};
        sum = gl2_add(sum, gl2_mul(column_weights[i], coeff));
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = native_threads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) values[threadIdx.x] =
            gl2_add(values[threadIdx.x], values[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = values[0];
}

__global__ void native_ligero_verify_words(
    const uint64_t* originals, const gl2* masks, const uint32_t* indices,
    const uint64_t* codewords, const gl2* weights, uint32_t* failed,
    size_t rows, size_t encoded, size_t queries) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= queries) return;
    const gl2* alpha = weights + rows;
    gl2 form_row = gl2_zero();
    gl2 alpha_row = gl2_zero();
    for (size_t r = 0; r < rows; ++r) {
        uint64_t word = originals[j * rows + r];
        form_row = gl2_add(form_row, gl2_scale_base(weights[r], word));
        alpha_row = gl2_add(alpha_row, gl2_scale_base(alpha[r], word));
    }
    const gl2 rho = weights[2 * rows + 1];
    const gl2 mask = masks[2 * j];
    const gl2 blind = masks[2 * j + 1];
    const gl2 lhs = gl2_add(gl2_mul(rho, form_row), mask);
    const gl2 rhs = gl2_add(gl2_add(alpha_row, gl2_mul(alpha[rows], mask)), blind);
    size_t index = indices[j];
    if (lhs.c0 != codewords[index] || lhs.c1 != codewords[encoded + index] ||
        rhs.c0 != codewords[2 * encoded + index] || rhs.c1 != codewords[3 * encoded + index]) {
        atomicOr(failed, 1u);
    }
}
}  // namespace

extern "C" int zkml_ligero_native_verify_opening(
    const NativeLigeroVerifyInput* input, const uint64_t* twiddles,
    uint8_t* roots, uint64_t* claim, uint32_t* failed) {
    const auto& in = *input;
    // Rust derives these from the validated native wire and bounds packet
    // sizes. Retain guards at the CUDA boundary for dimensions used in kernels.
    if (in.rows == 0 || in.width == 0 || in.width > in.encoded ||
        in.queries == 0 || in.leaf_count == 0 || in.leaf_count > in.queries ||
        in.parent_count == 0 || in.level_count == 0 ||
        in.encoded < 2 || in.encoded > (1u << 30) ||
        (in.encoded & (in.encoded - 1)) != 0) return cudaErrorInvalidValue;

    const size_t tree_slots = in.leaf_count + in.frontier_count + in.parent_count;
    NativeDeviceBuffer<uint64_t> original, masks, coeff, enc, weights, tw;
    NativeDeviceBuffer<uint8_t> nonces, tree;
    NativeDeviceBuffer<uint32_t> indices, leaves, children, error;
    NativeDeviceBuffer<gl2> column_result;
    int rc;
    if ((rc = original.upload(in.originals, in.rows * in.queries)) != cudaSuccess) return rc;
    if ((rc = masks.upload(in.masks, in.queries * 4)) != cudaSuccess) return rc;
    if ((rc = nonces.upload(in.nonces, in.queries * 32)) != cudaSuccess) return rc;
    if ((rc = indices.upload(in.indices, in.queries)) != cudaSuccess) return rc;
    if ((rc = coeff.upload(in.coefficients, 4 * in.width)) != cudaSuccess) return rc;
    if ((rc = enc.allocate(4 * in.encoded)) != cudaSuccess) return rc;
    if ((rc = weights.upload(in.weights, 2 * (2 * in.rows + 2 + in.width))) != cudaSuccess) return rc;
    if ((rc = tw.upload(twiddles, in.encoded / 2)) != cudaSuccess) return rc;
    if ((rc = leaves.upload(in.leaves, in.leaf_count)) != cudaSuccess) return rc;
    if ((rc = children.upload(in.children, 2 * in.parent_count)) != cudaSuccess) return rc;
    if ((rc = tree.allocate(tree_slots * 96)) != cudaSuccess) return rc;
    if (in.frontier_count != 0) {
        rc = cudaMemcpy(tree.ptr + in.leaf_count * 96, in.frontier, in.frontier_count * 96,
                        cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) return rc;
    }
    if ((rc = column_result.allocate(1)) != cudaSuccess) return rc;
    if ((rc = error.allocate(1)) != cudaSuccess) return rc;
    if ((rc = cudaMemset(error.ptr, 0, sizeof(uint32_t))) != cudaSuccess) return rc;

    const gl2* weight_elements = reinterpret_cast<const gl2*>(weights.ptr);
    native_ligero_verify_claim<<<1, native_threads>>>(
        coeff.ptr, weight_elements + 2 * in.rows + 2, column_result.ptr, in.width);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    native_ligero_pad_rows<<<native_blocks(4 * in.encoded), native_threads>>>(
        coeff.ptr, enc.ptr, 4, in.width, in.encoded);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    if ((rc = zkml_goldilocks_ntt_batch(enc.ptr, tw.ptr, 4, in.encoded)) != cudaSuccess) return rc;
    native_ligero_verify_words<<<native_blocks(in.queries), native_threads>>>(
        original.ptr, reinterpret_cast<const gl2*>(masks.ptr), indices.ptr, enc.ptr,
        weight_elements, error.ptr, in.rows, in.encoded, in.queries);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    native_ligero_verify_leaves<<<native_blocks(in.leaf_count), native_threads>>>(
        original.ptr, reinterpret_cast<const gl2*>(masks.ptr), nonces.ptr, leaves.ptr,
        tree.ptr, in.leaf_count, in.rows);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    size_t merged = 0;
    for (size_t level = 0; level < in.level_count; ++level) {
        size_t n = in.level_counts[level];
        if (n == 0 || n > in.parent_count - merged) return cudaErrorInvalidValue;
        native_ligero_verify_parents<<<native_blocks(n * 3), native_threads>>>(
            children.ptr + 2 * merged, tree.ptr, in.leaf_count + in.frontier_count + merged, n);
        if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        merged += n;
    }
    if (merged != in.parent_count) return cudaErrorInvalidValue;

    rc = cudaMemcpy(roots, tree.ptr + (tree_slots - 1) * 96, 96, cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) return rc;
    rc = cudaMemcpy(claim, column_result.ptr, sizeof(gl2), cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) return rc;
    return cudaMemcpy(failed, error.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost);
}
