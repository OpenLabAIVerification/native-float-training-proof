// STARK bet, WS5: forward NTT over Goldilocks (p = 2^64 - 2^32 + 1) -- the RS
// encode behind the hash-PCS commit. The ICICLE fork is bn254-only, so this is
// our own kernel; it MUST match arkworks `Radix2EvaluationDomain::fft`
// bit-for-bit (open/verify recompute encode(v)), which the twiddle table (built
// host-side from arkworks' group_gen) and the standard radix-2 DIT structure
// guarantee. Correctness first: one thread per row, in-place iterative NTT;
// a cooperative block-per-row version is the perf follow-up.
//
// Field arithmetic is the plonky2-faithful Goldilocks reduction.

#include <cstdint>
#include <cuda_runtime.h>

#define GL_P    0xFFFFFFFF00000001ULL   // 2^64 - 2^32 + 1
#define GL_EPS  0xFFFFFFFFULL           // 2^32 - 1  (2^64 ≡ EPS mod p)

// Reduce a 128-bit product to canonical [0, p). plonky2's reduce128, then one
// conditional subtract (t2 < 2^64 < 2p, so a single subtract canonicalizes).
__device__ __forceinline__ uint64_t gl_reduce128(unsigned __int128 x) {
    uint64_t lo = (uint64_t)x;
    uint64_t hi = (uint64_t)(x >> 64);
    uint64_t hi_hi = hi >> 32;
    uint64_t hi_lo = hi & 0xFFFFFFFFULL;
    uint64_t t0 = lo - hi_hi;
    if (lo < hi_hi) t0 -= GL_EPS;          // borrow fold
    uint64_t t1 = hi_lo * GL_EPS;          // < 2^64
    uint64_t res = t0 + t1;
    if (res < t0) res += GL_EPS;           // carry fold
    if (res >= GL_P) res -= GL_P;
    return res;
}
__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) {
    return gl_reduce128((unsigned __int128)a * (unsigned __int128)b);
}
__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s < a) s += GL_EPS;                // 2^64 wrap fold
    if (s >= GL_P) s -= GL_P;
    return s;
}
__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    if (a < b) r += GL_P;                  // (a-b+p) mod 2^64
    return r;
}

__device__ __forceinline__ uint32_t bitrev(uint32_t i, int logn) {
    uint32_t r = 0;
    for (int b = 0; b < logn; b++) { r = (r << 1) | (i & 1u); i >>= 1; }
    return r;
}

// One thread per row: in-place radix-2 DIT NTT of length n on this thread's row.
// tw[j] = omega^j, j in [0, n/2); omega = arkworks group_gen(n). Bit-reversed
// input permutation -> natural-order output X[k] = sum_j a[j] * omega^{jk}.
static __global__ void ntt_row_kernel(uint64_t* __restrict__ data, const uint64_t* __restrict__ tw,
                                      uint32_t m_rows, uint32_t n, int logn) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m_rows) return;
    uint64_t* a = data + (size_t)row * n;

    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = bitrev(i, logn);
        if (i < j) { uint64_t t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (int s = 1; s <= logn; s++) {
        uint32_t m = 1u << s;
        uint32_t half = m >> 1;
        uint32_t step = n / m;             // twiddle stride: tw[j*step] = (omega^{n/m})^j
        for (uint32_t k = 0; k < n; k += m) {
            for (uint32_t j = 0; j < half; j++) {
                uint64_t w = tw[j * step];
                uint64_t u = a[k + j];
                uint64_t v = gl_mul(a[k + j + half], w);
                a[k + j]        = gl_add(u, v);
                a[k + j + half] = gl_sub(u, v);
            }
        }
    }
}

// Device-pointer entry (launch-only; caller syncs). data: m_rows x n row-major,
// rows already zero-padded to n. Returns cudaError_t (0 = ok).
extern "C" int zkml_goldilocks_ntt_batch(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n) {
    int logn = 0;
    while ((1u << logn) < n) logn++;
    int threads = 128;
    int blocks = (int)((m_rows + threads - 1) / threads);
    ntt_row_kernel<<<blocks, threads>>>(d_data, d_tw, (uint32_t)m_rows, (uint32_t)n, logn);
    return (int)cudaGetLastError();
}

// Host-buffer convenience for validation/bench: manages device memory itself so
// the Rust side passes plain host slices. Returns 0 on success, else an error
// code (1/2 alloc, 100+rc launch, else cudaGetLastError).
extern "C" int zkml_goldilocks_ntt_host(uint64_t* h_data, const uint64_t* h_tw, size_t m_rows, size_t n) {
    uint64_t *d_data = nullptr, *d_tw = nullptr;
    size_t nbytes = m_rows * n * sizeof(uint64_t);
    size_t twbytes = (n / 2) * sizeof(uint64_t);
    if (cudaMalloc(&d_data, nbytes) != cudaSuccess) return 1;
    if (cudaMalloc(&d_tw, twbytes) != cudaSuccess) { cudaFree(d_data); return 2; }
    cudaMemcpy(d_data, h_data, nbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tw, h_tw, twbytes, cudaMemcpyHostToDevice);
    int rc = zkml_goldilocks_ntt_batch(d_data, d_tw, m_rows, n);
    if (rc != 0) { cudaFree(d_data); cudaFree(d_tw); return 100 + rc; }
    cudaDeviceSynchronize();
    cudaMemcpy(h_data, d_data, nbytes, cudaMemcpyDeviceToHost);
    cudaFree(d_data);
    cudaFree(d_tw);
    return (int)cudaGetLastError();
}
