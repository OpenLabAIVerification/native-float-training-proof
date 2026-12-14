// A5 weight kernels: the slot axpy and the boolean add of the
// claim batches. Extension elements are EXT_D canonical u64 limbs.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

static __global__ void a5_axpy_k(extf* w, const extf* x, size_t n, extf c) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += step) w[i] = ext_add(w[i], ext_mul(c, x[i]));
}

static __global__ void a5_add_at_k(extf* w, const uint64_t* idx, const extf* v, size_t m) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < m) w[idx[k]] = ext_add(w[idx[k]], v[k]);
}

static unsigned a5_grid(size_t n) {
    size_t g = (n + 255) / 256;
    if (g > 65535) g = 65535;
    return (unsigned)(g == 0 ? 1 : g);
}

// w[off + i] += c * x[i] for i < n.
extern "C" int zkml_1to1_a5_axpy(uint64_t* w, const uint64_t* x, size_t off, size_t n,
                                 const uint64_t* cp, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    extf c = ext_from_ptr(cp);
    a5_axpy_k<<<a5_grid(n), 256, 0, s>>>((extf*)w + off, (const extf*)x, n, c);
    return (int)cudaGetLastError();
}

// w[idx[k]] += v[k]; the host sums duplicates first, so idx is unique.
extern "C" int zkml_1to1_a5_add_at(uint64_t* w, const uint64_t* idx, const uint64_t* v, size_t m,
                                   cudaStream_t s) {
    (void)cudaGetLastError();
    if (m == 0) return 0;
    a5_add_at_k<<<(unsigned)((m + 255) / 256), 256, 0, s>>>((extf*)w, idx, (const extf*)v, m);
    return (int)cudaGetLastError();
}
