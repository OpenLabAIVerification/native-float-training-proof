// A8 RoPE twin: y[k] = c[k] x[k] + s[k] x[k ^ 1], as
// `rope_apply_tables` and `cuda/rope_apply.cu`.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

static __global__ void a8_rope_kernel(const uint64_t* __restrict__ x, const uint64_t* __restrict__ c,
                                      const uint64_t* __restrict__ s, long long n, uint64_t* __restrict__ y) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    y[k] = gl_add(gl_mul(c[k], x[k]), gl_mul(s[k], x[k ^ 1]));
}

// *out: a new cudaMalloc of n u64 (freed by zkml_gl2_free); null on error.
extern "C" int zkml_1to1_a8_rope(const uint64_t* x, const uint64_t* c, const uint64_t* s, long long n,
                                 uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (n <= 0 || (n & 1)) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)n * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    a8_rope_kernel<<<(unsigned)grid, 256, 0, st>>>(x, c, s, n, y);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}
