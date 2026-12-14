// WF hedge scan: per-block max and the global max and OR of the centred
// magnitudes of x * 2^frac. Fixed grid from n and block; no secret sets a size.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

#define WFH_THREADS 128

// glob[0] = max over all magnitudes, glob[1] = OR over all magnitudes.
static __global__ void wf_hedge_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                       unsigned long long* __restrict__ bmax,
                                       unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[WFH_THREADS];
    __shared__ unsigned long long so[WFH_THREADS];
    long long b = blockIdx.x;
    long long lo = b * block;
    long long hi = lo + block < n ? lo + block : n;
    unsigned long long mx = 0, orv = 0;
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        uint64_t t = gl_mul(v[i], p2);
        uint64_t mag = t > (GL_P - 1) / 2 ? GL_P - t : t;
        mx = mag > mx ? mag : mx;
        orv |= mag;
    }
    sm[threadIdx.x] = mx;
    so[threadIdx.x] = orv;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
            so[threadIdx.x] |= so[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        bmax[b] = sm[0];
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

// bmax: ceil(n / block) u64; glob: 2 u64, zeroed by the caller.
extern "C" int zkml_1to1_wf_hedge(const uint64_t* v, long long n, uint64_t p2, long long block,
                                  unsigned long long* bmax, unsigned long long* glob, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0) return -20;
    long long nb = (n + block - 1) / block;
    if (nb > 2147483647LL) return -21;
    wf_hedge_kernel<<<(unsigned)nb, WFH_THREADS, 0, st>>>(v, n, p2, block, bmax, glob);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    return (int)e;
}

extern "C" int zkml_1to1_wf_clear_error(void) {
    return (int)cudaGetLastError();
}
