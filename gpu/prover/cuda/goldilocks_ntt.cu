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
#include <cstdlib>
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

// Unset, empty or 0 is off. Read per call so one process can A/B.
static bool kernel_geom_on() {
    const char* e = getenv("ZKML_KERNEL_GEOM");
    return e && e[0] && !(e[0] == '0' && e[1] == 0);
}

// Same swaps and butterflies as ntt_row_kernel, so the same output bits.
#define NTT_BF(x, y, w) { uint64_t v_ = gl_mul(y, w); uint64_t u_ = x; x = gl_add(u_, v_); y = gl_sub(u_, v_); }

static __global__ void ntt_bitrev_kernel(uint64_t* __restrict__ data, uint32_t m_rows, uint32_t n, int logn) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = e >> logn;
    if (row >= m_rows) return;
    uint32_t i = (uint32_t)e & (n - 1);
    uint32_t j = __brev(i) >> (32 - logn);
    if (i < j) {
        uint64_t* a = data + row * n;
        uint64_t t = a[i]; a[i] = a[j]; a[j] = t;
    }
}

// Stages s and s+1 in one walk over memory. Tuple spacing h = 2^(s-1).
static __global__ void ntt_pass2_kernel(uint64_t* __restrict__ data, const uint64_t* __restrict__ tw,
                                        uint32_t m_rows, uint32_t n, int logn, int s) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = b >> (logn - 2);
    if (row >= m_rows) return;
    uint32_t q = (uint32_t)b & ((n >> 2) - 1);
    uint32_t h = 1u << (s - 1);
    uint32_t j = q & (h - 1);
    uint64_t* a = data + row * n + ((q >> (s - 1)) << (s + 1)) + j;
    int sh1 = logn - s, sh2 = sh1 - 1;
    uint64_t w1 = tw[j << sh1];
    uint64_t w20 = tw[j << sh2], w21 = tw[(j + h) << sh2];
    uint64_t x0 = a[0], x1 = a[h], x2 = a[2 * h], x3 = a[3 * h];
    NTT_BF(x0, x1, w1) NTT_BF(x2, x3, w1)
    NTT_BF(x0, x2, w20) NTT_BF(x1, x3, w21)
    a[0] = x0; a[h] = x1; a[2 * h] = x2; a[3 * h] = x3;
}

// Stages s to s+2 in one walk over memory.
static __global__ void ntt_pass3_kernel(uint64_t* __restrict__ data, const uint64_t* __restrict__ tw,
                                        uint32_t m_rows, uint32_t n, int logn, int s) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = b >> (logn - 3);
    if (row >= m_rows) return;
    uint32_t q = (uint32_t)b & ((n >> 3) - 1);
    uint32_t h = 1u << (s - 1);
    uint32_t j = q & (h - 1);
    uint64_t* a = data + row * n + ((q >> (s - 1)) << (s + 2)) + j;
    int sh1 = logn - s, sh2 = sh1 - 1, sh3 = sh1 - 2;
    uint64_t w1 = tw[j << sh1];
    uint64_t w20 = tw[j << sh2], w21 = tw[(j + h) << sh2];
    uint64_t w30 = tw[j << sh3], w31 = tw[(j + h) << sh3];
    uint64_t w32 = tw[(j + 2 * h) << sh3], w33 = tw[(j + 3 * h) << sh3];
    uint64_t x0 = a[0], x1 = a[h], x2 = a[2 * h], x3 = a[3 * h];
    uint64_t x4 = a[4 * h], x5 = a[5 * h], x6 = a[6 * h], x7 = a[7 * h];
    NTT_BF(x0, x1, w1) NTT_BF(x2, x3, w1) NTT_BF(x4, x5, w1) NTT_BF(x6, x7, w1)
    NTT_BF(x0, x2, w20) NTT_BF(x1, x3, w21) NTT_BF(x4, x6, w20) NTT_BF(x5, x7, w21)
    NTT_BF(x0, x4, w30) NTT_BF(x1, x5, w31) NTT_BF(x2, x6, w32) NTT_BF(x3, x7, w33)
    a[0] = x0; a[h] = x1; a[2 * h] = x2; a[3 * h] = x3;
    a[4 * h] = x4; a[5 * h] = x5; a[6 * h] = x6; a[7 * h] = x7;
}

#define NTT_STAGE_MIN_ELEMS 1024
#define NTT_STAGE_THREADS 256

// Lead with 2-stage passes so a multiple of 3 stages is left. logn >= 2.
static int ntt_stage_parallel(uint64_t* d, const uint64_t* tw, size_t m_rows, size_t n, int logn,
                              cudaStream_t st) {
    const int T = NTT_STAGE_THREADS;
    uint32_t r = (uint32_t)m_rows, l = (uint32_t)n;
    size_t total = m_rows * n;
    ntt_bitrev_kernel<<<(unsigned)((total + T - 1) / T), T, 0, st>>>(d, r, l, logn);
    int s = 1;
    for (int k = (3 - logn % 3) % 3; k > 0; --k, s += 2)
        ntt_pass2_kernel<<<(unsigned)((total / 4 + T - 1) / T), T, 0, st>>>(d, tw, r, l, logn, s);
    for (; s < logn; s += 3)
        ntt_pass3_kernel<<<(unsigned)((total / 8 + T - 1) / T), T, 0, st>>>(d, tw, r, l, logn, s);
    return (int)cudaGetLastError();
}

// The radix-16 path (cuda/port_ntt16.cu): same words, natural order.
extern "C" int zkml_port_ntt16_supported(size_t n);
extern "C" int zkml_port_ntt16_on(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n,
                                  cudaStream_t st);

// ZKML_NTT16: on unless set to 0. Read per call so one process can A/B.
static bool ntt16_on() {
    const char* e = getenv("ZKML_NTT16");
    return !(e && e[0] == '0' && e[1] == 0);
}

// Device-pointer entry (launch-only; caller syncs). data: m_rows x n row-major,
// rows already zero-padded to n. Returns cudaError_t (0 = ok).
// As zkml_goldilocks_ntt_batch, with every launch on stream `st`.
extern "C" int zkml_goldilocks_ntt_batch_on(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n,
                                            cudaStream_t st) {
    if (ntt16_on() && zkml_port_ntt16_supported(n))
        return zkml_port_ntt16_on(d_data, d_tw, m_rows, n, st);
    int logn = 0;
    while ((1u << logn) < n) logn++;
    if (logn >= 2 && m_rows * n >= NTT_STAGE_MIN_ELEMS && kernel_geom_on())
        return ntt_stage_parallel(d_data, d_tw, m_rows, n, logn, st);
    int threads = 128;
    int blocks = (int)((m_rows + threads - 1) / threads);
    ntt_row_kernel<<<blocks, threads, 0, st>>>(d_data, d_tw, (uint32_t)m_rows, (uint32_t)n, logn);
    return (int)cudaGetLastError();
}

extern "C" int zkml_goldilocks_ntt_batch(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n) {
    return zkml_goldilocks_ntt_batch_on(d_data, d_tw, m_rows, n, 0);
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
    cudaError_t se = cudaDeviceSynchronize();
    bool geom = kernel_geom_on();
    if (geom && se != cudaSuccess) { cudaFree(d_data); cudaFree(d_tw); return 100 + (int)se; }
    cudaMemcpy(h_data, d_data, nbytes, cudaMemcpyDeviceToHost);
    cudaFree(d_data);
    cudaFree(d_tw);
    int last = (int)cudaGetLastError();
    // Negative under the flag: h_data may be part written, so no host re-run.
    return geom ? -last : last;
}
