// fwdm: one pass over n field words: max and OR of the centred magnitudes of
// x * 2^frac. Fixed grid from n; no secret sets a size. No stream sync.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

#define FWDM_THREADS 256

// glob[0] = max over all magnitudes, glob[1] = OR over all magnitudes (zeroed by the caller).
static __global__ void fwdm_red_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2,
                                       unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[FWDM_THREADS];
    __shared__ unsigned long long so[FWDM_THREADS];
    unsigned long long mx = 0, orv = 0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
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
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

extern "C" int zkml_1to1_fwdm_red(const uint64_t* v, long long n, uint64_t p2, unsigned long long* glob,
                                  cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    long long want = (n + FWDM_THREADS * 8 - 1) / (FWDM_THREADS * 8);
    unsigned grid = (unsigned)(want < 1 ? 1 : (want > 4096 ? 4096 : want));
    fwdm_red_kernel<<<grid, FWDM_THREADS, 0, st>>>(v, n, p2, glob);
    return (int)cudaGetLastError();
}
