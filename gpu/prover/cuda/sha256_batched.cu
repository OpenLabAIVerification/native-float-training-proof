// Stage 4: single-launch MULTI-MESSAGE SHA-256 for the batched cast-reveal
// absorb (src/resident/spine/reveal.rs, src/gpu_ntt.rs).
//
// The cast reveal absorb was launch-bound: ~6617 tiny per-cast hashes, each a
// separate device call (one launch + H2D + D2H per cast). This kernel hashes N
// variable-length messages in ONE launch: given a concatenated byte buffer and
// per-message (offset, len) descriptors, one thread computes one message's
// SHA-256, writing N 32-byte digests. The batched caller lays out EVERY chunk of
// EVERY cast as one message (cast order, then chunk order), so all their digests
// are produced in a handful of launches instead of thousands.
//
// The per-message digest is standard SHA-256 (FIPS 180-4) over the exact bytes
// of that message's [offset, offset+len) range — byte-for-byte identical to the
// existing single-cast chunk kernel (cuda/keccak_merkle.cu sha256_chunk_kernel)
// and to the CPU reference (resident::spine::reveal::batched_digests_cpu /
// cast::chunk_sha256_cpu). A SHA of one independent byte range does not depend on
// what is concatenated around it, so the Fiat-Shamir transcript is UNCHANGED.
//
// The SHA-256 primitives here are file-local (static) duplicates of the ones in
// keccak_merkle.cu, so this stays a self-contained translation unit (no
// relocatable-device-code cross-TU linking required through cc-rs).
//
// UNVERIFIED: no nvcc on the dev laptop; this compiles/runs on the GPU box only.
// The bit-exactness gate is gpu_ntt::sha256_batched_matches_cpu_bit_exact
// (#[cfg(feature="cuda_kernels")]).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

__device__ __constant__ static uint32_t SHA256B_K[64] = {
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

__device__ __forceinline__ static uint32_t shab_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

// Compress one 64-byte block into the eight-word state.
__device__ __forceinline__ static void sha256b_block(uint32_t st[8], const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | ((uint32_t)p[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = shab_rotr(w[i - 15], 7) ^ shab_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = shab_rotr(w[i - 2], 17) ^ shab_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = shab_rotr(e, 6) ^ shab_rotr(e, 11) ^ shab_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256B_K[i] + w[i];
        uint32_t S0 = shab_rotr(a, 2) ^ shab_rotr(a, 13) ^ shab_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// SHA-256 of `len` bytes at `data` -> 32-byte big-endian digest, streaming.
// Identical logic to keccak_merkle.cu's sha256_bytes (same padding + trailer),
// so per-message digests match the single-cast chunk kernel bit-for-bit.
__device__ static void sha256b_bytes(const uint8_t* data, size_t len, uint8_t* out) {
    uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= len; i += 64) sha256b_block(st, data + i);
    uint8_t buf[128];
    size_t rem = len - i;
    for (size_t j = 0; j < rem; ++j) buf[j] = data[i + j];
    buf[rem] = 0x80;
    size_t padlen = (rem < 56) ? 64 : 128;
    for (size_t j = rem + 1; j < padlen - 8; ++j) buf[j] = 0;
    uint64_t bitlen = (uint64_t)len * 8;
    for (int j = 0; j < 8; ++j) buf[padlen - 1 - j] = (uint8_t)(bitlen >> (8 * j));
    sha256b_block(st, buf);
    if (padlen == 128) sha256b_block(st, buf + 64);
    for (int j = 0; j < 8; ++j) {
        out[j * 4 + 0] = (uint8_t)(st[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(st[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(st[j] >> 8);
        out[j * 4 + 3] = (uint8_t)(st[j]);
    }
}

// One thread per message: SHA-256 of concat[offset .. offset+len) -> digest m.
static __global__ void sha256_multi_kernel(const uint8_t* __restrict__ data,
                                           const size_t* __restrict__ offsets,
                                           const size_t* __restrict__ lens,
                                           size_t n_msgs,
                                           uint8_t* __restrict__ out) {
    size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_msgs) return;
    sha256b_bytes(data + offsets[m], lens[m], out + m * 32);
}

// Host entry: upload the concatenated byte buffer + per-message (offset, len)
// descriptors, hash all N messages in ONE launch, return N*32 digest bytes.
// `total_bytes` = length of `h_bytes`. Returns cudaError_t (0 = success).
extern "C" int zkml_sha256_batched(const uint8_t* h_bytes, size_t total_bytes,
                                   const size_t* h_offsets, const size_t* h_lens,
                                   size_t n_msgs, uint8_t* out_digests) {
    if (n_msgs == 0) return cudaSuccess;
    uint8_t *d_in = nullptr, *d_out = nullptr;
    size_t *d_off = nullptr, *d_len = nullptr;
    cudaError_t e;
    auto cleanup = [&]() {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        if (d_off) cudaFree(d_off);
        if (d_len) cudaFree(d_len);
    };
    if ((e = cudaMalloc(&d_in, total_bytes))) { cleanup(); return e; }
    if ((e = cudaMalloc(&d_out, n_msgs * 32))) { cleanup(); return e; }
    if ((e = cudaMalloc(&d_off, n_msgs * sizeof(size_t)))) { cleanup(); return e; }
    if ((e = cudaMalloc(&d_len, n_msgs * sizeof(size_t)))) { cleanup(); return e; }
    if ((e = cudaMemcpy(d_in, h_bytes, total_bytes, cudaMemcpyHostToDevice))) { cleanup(); return e; }
    if ((e = cudaMemcpy(d_off, h_offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice))) { cleanup(); return e; }
    if ((e = cudaMemcpy(d_len, h_lens, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice))) { cleanup(); return e; }

    const int threads = 128;
    unsigned int blocks = (unsigned int)((n_msgs + threads - 1) / threads);
    sha256_multi_kernel<<<blocks, threads>>>(d_in, d_off, d_len, n_msgs, d_out);
    if ((e = cudaDeviceSynchronize())) { cleanup(); return e; }
    e = cudaMemcpy(out_digests, d_out, n_msgs * 32, cudaMemcpyDeviceToHost);
    cleanup();
    if (e) return e;
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Pooled variant: same one-launch multi-message hash, but reuses GROW-ONLY
// persistent device scratch across calls (no per-call cudaMalloc/cudaFree), for
// the steady-state prover loop where the batched absorb is called every step.
// Digests are identical to zkml_sha256_batched (same kernel, same messages).
// NOT thread-safe by itself: the Rust wrapper serializes with the shared reveal
// pool mutex (the absorb is already serialized by the &mut Transcript borrow).
// ---------------------------------------------------------------------------
static uint8_t* g_msha_in = nullptr;   static size_t g_msha_in_cap = 0;
static uint8_t* g_msha_out = nullptr;  static size_t g_msha_out_cap = 0;
static size_t*  g_msha_off = nullptr;  static size_t g_msha_off_cap = 0;  // bytes
static size_t*  g_msha_len = nullptr;  static size_t g_msha_len_cap = 0;  // bytes

template <typename T>
static cudaError_t msha_ensure(T** buf, size_t* cap, size_t need_bytes) {
    if (*cap >= need_bytes) return cudaSuccess;
    if (*buf) { cudaFree(*buf); *buf = nullptr; *cap = 0; }
    size_t newcap = need_bytes + (need_bytes >> 1);
    cudaError_t e = cudaMalloc(buf, newcap);
    if (e) { *buf = nullptr; *cap = 0; return e; }
    *cap = newcap;
    return cudaSuccess;
}

extern "C" int zkml_sha256_batched_pooled(const uint8_t* h_bytes, size_t total_bytes,
                                          const size_t* h_offsets, const size_t* h_lens,
                                          size_t n_msgs, uint8_t* out_digests) {
    if (n_msgs == 0) return cudaSuccess;
    cudaError_t e;
    if ((e = msha_ensure(&g_msha_in, &g_msha_in_cap, total_bytes))) return e;
    if ((e = msha_ensure(&g_msha_out, &g_msha_out_cap, n_msgs * 32))) return e;
    if ((e = msha_ensure(&g_msha_off, &g_msha_off_cap, n_msgs * sizeof(size_t)))) return e;
    if ((e = msha_ensure(&g_msha_len, &g_msha_len_cap, n_msgs * sizeof(size_t)))) return e;
    if ((e = cudaMemcpy(g_msha_in, h_bytes, total_bytes, cudaMemcpyHostToDevice))) return e;
    if ((e = cudaMemcpy(g_msha_off, h_offsets, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice))) return e;
    if ((e = cudaMemcpy(g_msha_len, h_lens, n_msgs * sizeof(size_t), cudaMemcpyHostToDevice))) return e;
    const int threads = 128;
    unsigned int blocks = (unsigned int)((n_msgs + threads - 1) / threads);
    sha256_multi_kernel<<<blocks, threads>>>(g_msha_in, g_msha_off, g_msha_len, n_msgs, g_msha_out);
    if ((e = cudaDeviceSynchronize())) return e;
    e = cudaMemcpy(out_digests, g_msha_out, n_msgs * 32, cudaMemcpyDeviceToHost);
    if (e) return e;
    return cudaGetLastError();
}
