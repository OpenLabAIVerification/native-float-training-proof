// A2b column download: canonical limbs to the Montgomery limb
// x * 2^64 mod p = x * (2^32 - 1) mod p, so the host builds B with no multiply.
#include <cuda_runtime.h>
#include "../ext_field.cuh"

static __global__ void a2b_mont_k(const uint64_t* __restrict__ in, uint64_t* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gl_mul(in[i], GL_EPS);
}

extern "C" int zkml_1to1_a2b_mont(const uint64_t* in, uint64_t* out, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    if (in == nullptr || out == nullptr) return -1;
    const unsigned threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 0x7FFFFFFFu) return -2;
    a2b_mont_k<<<(unsigned)blocks, threads, 0, s>>>(in, out, n);
    return (int)cudaGetLastError();
}
