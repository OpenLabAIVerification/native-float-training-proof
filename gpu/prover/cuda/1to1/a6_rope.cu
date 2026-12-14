// A6 RoPE operands (H32): the public weights w[i] = eq[i] c[i] + eq[i^1] s[i^1]
// and the lift of x. Canonical Goldilocks; extf = EXT_D limbs.
#include <cuda_runtime.h>
#include <stdint.h>
#include "../ext_field.cuh"

static __global__ void a6_rope_w_k(const extf* eq, const uint64_t* c, const uint64_t* s, uint64_t n, extf* w) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t j = i ^ 1ULL;
        w[i] = ext_add(ext_scale_base(eq[i], c[i]), ext_scale_base(eq[j], s[j]));
    }
}

static __global__ void a6_lift_k(const uint64_t* x, uint64_t n, extf* out) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (uint64_t)gridDim.x * blockDim.x) out[i] = ext_from_base(x[i]);
}

static unsigned a6_grid(uint64_t n) {
    uint64_t b = (n + 255) / 256;
    return (unsigned)(b > 65535ULL * 64ULL ? 65535ULL * 64ULL : b);
}

// n even (i^1 stays in range).
extern "C" int zkml_1to1_a6_rope_w(const uint64_t* eq, const uint64_t* c, const uint64_t* s, uint64_t n,
                                   uint64_t* w, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    if (n & 1ULL) return -11;
    a6_rope_w_k<<<a6_grid(n), 256, 0, st>>>((const extf*)eq, c, s, n, (extf*)w);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(st);
}

extern "C" int zkml_1to1_a6_lift(const uint64_t* x, uint64_t n, uint64_t* out, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    a6_lift_k<<<a6_grid(n), 256, 0, st>>>(x, n, (extf*)out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(st);
}
