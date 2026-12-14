// A7 H14: the EXT_D base codeword rows of a mask (coordinate j at row j)
// interleaved into extension elements.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

#ifdef ZKML_1TO1_TEST
extern "C" void zkml_1to1_a7_force_fail(int step);
extern "C" int zkml_1to1_a7_forced(int step);
#define A7_FORCED(step) zkml_1to1_a7_forced(step)
#else
#define A7_FORCED(step) 0
#endif

static __global__ void a7_interleave_k(const uint64_t* rows, size_t n, uint64_t* out) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        for (int c = 0; c < EXT_D; ++c) out[EXT_D * j + c] = rows[c * n + j];
    }
}

extern "C" int zkml_1to1_a7_interleave(const uint64_t* rows, size_t n, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    if (rows == NULL || out == NULL) return -1;
    if (A7_FORCED(2)) return -2;
    const unsigned t = 256;
    a7_interleave_k<<<(unsigned)((n + t - 1) / t), t, 0, s>>>(rows, n, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}
