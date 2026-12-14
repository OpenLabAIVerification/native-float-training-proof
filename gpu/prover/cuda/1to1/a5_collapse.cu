// A5 collapsed-batch kernels: the slot collapse g and the hole dots.
// Column pointers come as a device array of n canonical base columns.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

#define A5_DOT_BLOCKS 64

static __global__ void a5_collapse_k(extf* g, const uint64_t* const* cols, size_t n_cols,
                                     const extf* er, size_t len) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < len; i += step) {
        extf acc = ext_zero();
        for (size_t s = 0; s < n_cols; ++s) acc = ext_add(acc, ext_scale_base(er[s], cols[s][i]));
        g[i] = acc;
    }
}

// part[p * A5_DOT_BLOCKS + b]: block b's share of sum_i eqs[p][i]*cols[p][i].
static __global__ void a5_dot_k(const uint64_t* const* eqs, const uint64_t* const* cols, size_t len,
                                extf* part) {
    __shared__ extf sh[256];
    size_t p = blockIdx.y;
    const extf* e = (const extf*)eqs[p];
    const uint64_t* c = cols[p];
    extf acc = ext_zero();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < len; i += (size_t)gridDim.x * blockDim.x)
        acc = ext_add(acc, ext_scale_base(e[i], c[i]));
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) sh[threadIdx.x] = ext_add(sh[threadIdx.x], sh[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[p * A5_DOT_BLOCKS + blockIdx.x] = sh[0];
}

static __global__ void a5_dot_sum_k(const extf* part, size_t n_pairs, extf* out) {
    size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    extf acc = ext_zero();
    for (int b = 0; b < A5_DOT_BLOCKS; ++b) acc = ext_add(acc, part[p * A5_DOT_BLOCKS + b]);
    out[p] = acc;
}

// g[i] = sum_s er[s] * cols[s][i], cols: device array of n_cols pointers.
extern "C" int zkml_1to1_a5_collapse_g(uint64_t* g, const uint64_t* const* cols, size_t n_cols,
                                       const uint64_t* er, size_t len, cudaStream_t s) {
    (void)cudaGetLastError();
    if (len == 0) return 0;
    size_t gr = (len + 255) / 256;
    if (gr > 65535) gr = 65535;
    a5_collapse_k<<<(unsigned)gr, 256, 0, s>>>((extf*)g, cols, n_cols, (const extf*)er, len);
    return (int)cudaGetLastError();
}

// Words of scratch that zkml_1to1_a5_dots needs.
extern "C" size_t zkml_1to1_a5_dots_scratch(size_t n_pairs) {
    return n_pairs * A5_DOT_BLOCKS * EXT_D;
}

// out[p] = sum_i eqs[p][i] * cols[p][i] for p < n_pairs (eqs ext, cols base).
extern "C" int zkml_1to1_a5_dots(uint64_t* out, const uint64_t* const* eqs, const uint64_t* const* cols,
                                 size_t n_pairs, size_t len, uint64_t* scratch, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n_pairs == 0) return 0;
    if (n_pairs > 65535) return -1;
    dim3 grid(A5_DOT_BLOCKS, (unsigned)n_pairs);
    a5_dot_k<<<grid, 256, 0, s>>>(eqs, cols, len, (extf*)scratch);
    int e = (int)cudaGetLastError();
    if (e != 0) return e;
    a5_dot_sum_k<<<(unsigned)((n_pairs + 255) / 256), 256, 0, s>>>((const extf*)scratch, n_pairs, (extf*)out);
    return (int)cudaGetLastError();
}
