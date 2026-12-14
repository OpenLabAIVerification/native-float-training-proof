// A1B claim fold: k MLE values of one base column, split as
// eval_base_at_ext_points (lo = min(n, 10)). One block per chunk h of 2^lo
// writes eq_hi[j][h] * sum_l eq_lo[j][l] f[h 2^lo + l]; k1::seg_reduce sums the
// chunks per point.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "k1.cuh"

#define A1B_KB 4
#define A1B_TPB 256

struct A1bAdd {
    __device__ extf operator()(extf a, extf b) const { return ext_add(a, b); }
};

static __global__ void a1b_fold_k(const uint64_t* f, unsigned lo, size_t n_chunks, const extf* eqlo,
                                  const extf* eqhi, unsigned k, extf* partial) {
    __shared__ extf sh[A1B_KB][A1B_TPB];
    size_t h = blockIdx.x;
    unsigned j0 = blockIdx.y * A1B_KB;
    size_t w = (size_t)1 << lo;
    const uint64_t* fc = f + (h << lo);
    extf acc[A1B_KB];
    for (int q = 0; q < A1B_KB; ++q) acc[q] = ext_zero();
    for (size_t l = threadIdx.x; l < w; l += A1B_TPB) {
        uint64_t x = fc[l];
        for (int q = 0; q < A1B_KB; ++q) {
            unsigned j = j0 + q;
            if (j < k) acc[q] = ext_add(acc[q], ext_scale_base(eqlo[(size_t)j * w + l], x));
        }
    }
    for (int q = 0; q < A1B_KB; ++q) sh[q][threadIdx.x] = acc[q];
    __syncthreads();
    for (unsigned st = A1B_TPB / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st)
            for (int q = 0; q < A1B_KB; ++q) sh[q][threadIdx.x] = ext_add(sh[q][threadIdx.x], sh[q][threadIdx.x + st]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int q = 0; q < A1B_KB; ++q) {
            unsigned j = j0 + q;
            if (j < k) partial[(size_t)j * n_chunks + h] = ext_mul(eqhi[(size_t)j * n_chunks + h], sh[q][0]);
        }
}

// out[j] = sum_h partial[off[j] .. off[j+1]), off[j] = j * n_chunks.
extern "C" int zkml_1to1_a1b_fold(const uint64_t* f, unsigned lo, size_t n_chunks, const uint64_t* eqlo,
                                  const uint64_t* eqhi, unsigned k, uint64_t* partial, const uint64_t* off,
                                  uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (k == 0 || n_chunks == 0) return 0;
    dim3 grid((unsigned)n_chunks, (k + A1B_KB - 1) / A1B_KB);
    a1b_fold_k<<<grid, A1B_TPB, 0, s>>>(f, lo, n_chunks, (const extf*)eqlo, (const extf*)eqhi, k, (extf*)partial);
    int rc = (int)cudaGetLastError();
    if (rc != 0) return rc;
    return k1::seg_reduce(s, (const extf*)partial, off, (size_t)k, (extf*)out, ext_zero(), A1bAdd());
}
