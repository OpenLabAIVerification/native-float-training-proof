// A8 twins: operand row L1 norm, embedding gather operand,
// residual add and the exact-integer decode of `dyadic_ints`.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

typedef unsigned __int128 u128;

#define A8R4_THREADS 256

// One block per row chunk: wrapping u128 sum and max of |m| << (e & 127).
static __global__ void a8_opedge_kernel(const uint8_t* __restrict__ q, long long n,
                                        const uint32_t* __restrict__ fracs, long long block, long long tf,
                                        long long of, long long chunk, unsigned long long* __restrict__ sums,
                                        unsigned long long* __restrict__ maxs) {
    __shared__ u128 ss[A8R4_THREADS];
    __shared__ u128 sm[A8R4_THREADS];
    long long r = blockIdx.x;
    long long lo = r * chunk;
    long long hi = lo + chunk < n ? lo + chunk : n;
    u128 s = 0, mx = 0;
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        unsigned b = q[i];
        unsigned ex = (b >> 3) & 15u, man = b & 7u;
        unsigned m = ex == 0 ? man : 8u + man;
        if (m != 0) {
            long long k = ex == 0 ? -9 : (long long)ex - 10;
            long long d = tf - (long long)fracs[i / block];
            long long e = of + k - d;
            unsigned sh = e > 0 ? (unsigned)(e & 127) : 0u;
            u128 mag = (u128)m << sh;
            s += mag;
            if (mag > mx) mx = mag;
        }
    }
    ss[threadIdx.x] = s;
    sm[threadIdx.x] = mx;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            ss[threadIdx.x] += ss[threadIdx.x + w];
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums[2 * r] = (unsigned long long)ss[0];
        sums[2 * r + 1] = (unsigned long long)(ss[0] >> 64);
        maxs[2 * r] = (unsigned long long)sm[0];
        maxs[2 * r + 1] = (unsigned long long)(sm[0] >> 64);
    }
}

// sums, maxs: 2 * rows u64 each (lo, hi). chunk = contract, or n when 0.
extern "C" int zkml_1to1_a8_opedge(const uint8_t* q, long long n, const uint32_t* fracs, long long block,
                                   long long tf, long long of, long long chunk, long long rows,
                                   unsigned long long* sums, unsigned long long* maxs, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0 || chunk <= 0 || rows <= 0 || rows > 2147483647LL) return -20;
    if ((rows - 1) * chunk >= n || rows * chunk < n) return -21;
    a8_opedge_kernel<<<(unsigned)rows, A8R4_THREADS, 0, st>>>(q, n, fracs, block, tf, of, chunk, sums, maxs);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    return (int)e;
}

// One thread, in id order: f[ids[i]] += eq[i] (exact, so order is free).
static __global__ void a8_gather_kernel(const unsigned long long* __restrict__ ids, long long s,
                                        const uint64_t* __restrict__ eq, uint64_t* __restrict__ f) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (long long i = 0; i < s; i++) {
        unsigned long long t = ids[i];
        for (int c = 0; c < EXT_D; ++c) f[EXT_D * t + c] = gl_add(f[EXT_D * t + c], eq[EXT_D * i + c]);
    }
}

// *out: a new cudaMalloc of EXT_D * v u64 (interleaved E); ids < v checked by the host.
extern "C" int zkml_1to1_a8_gather(const unsigned long long* ids, long long s, const uint64_t* eq, long long v,
                                   uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (s <= 0 || v <= 0) return -20;
    uint64_t* f = nullptr;
    cudaError_t e = cudaMalloc(&f, (size_t)v * EXT_D * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    e = cudaMemsetAsync(f, 0, (size_t)v * EXT_D * sizeof(uint64_t), st);
    if (e == cudaSuccess) {
        a8_gather_kernel<<<1, 1, 0, st>>>(ids, s, eq, f);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(f);
        return (int)e;
    }
    *out = f;
    return 0;
}

static __global__ void a8_add_kernel(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, long long n,
                                     uint64_t* __restrict__ y) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = gl_add(a[i], b[i]);
}

// *out: a new cudaMalloc of n u64 (freed by zkml_gl2_free); null on error.
extern "C" int zkml_1to1_a8_add(const uint64_t* a, const uint64_t* b, long long n, uint64_t** out,
                                cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)n * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    a8_add_kernel<<<(unsigned)grid, 256, 0, st>>>(a, b, n, y);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        (void)cudaMemset(y, 0, (size_t)n * sizeof(uint64_t));
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}

// decompose_exact_dyadic_at(v, p2, 62): centred magnitude and sign; *bad = lowest
// refused index (stays u64::MAX when none).
static __global__ void a8_decode_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2,
                                        unsigned long long* __restrict__ mag, uint8_t* __restrict__ sgn,
                                        unsigned long long* bad) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t t = gl_mul(v[i], p2);
    bool sign = t > (GL_P - 1) / 2;
    uint64_t m = sign ? GL_P - t : t;
    if (m >= (1ULL << 62)) atomicMin(bad, (unsigned long long)i);
    mag[i] = m;
    sgn[i] = sign ? 1 : 0;
}

extern "C" int zkml_1to1_a8_decode(const uint64_t* v, long long n, uint64_t p2, unsigned long long* mag,
                                   uint8_t* sgn, unsigned long long* bad, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    a8_decode_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, mag, sgn, bad);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    return (int)e;
}
