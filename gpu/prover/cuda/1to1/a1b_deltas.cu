// A1b deltas leaf device entry points: the twin of
// block_witness. One block per row: pass 1 the centred row max, pass 2 rho
// and the pin checks. A failed check sets a bit of *err (1 digit, 2 budget).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

extern "C" int zkml_1to1_a1b_deltas_clear_error(void) {
    return (int)cudaGetLastError();
}

__device__ __forceinline__ int64_t dl_centred(uint64_t s, uint64_t p2) {
    uint64_t y = gl_mul(s, p2);
    const uint64_t half = (GL_P - 1) / 2;
    return y <= half ? (int64_t)y : -(int64_t)(GL_P - y);
}

static __global__ void dl_rows_k(const uint64_t* scaled, size_t cols, uint64_t p2, int has_mask,
                                 uint64_t row_lo, int64_t mask_term, uint32_t dig_w, int64_t cap,
                                 int64_t* rho, int64_t* rowmax, unsigned long long* err) {
    __shared__ int64_t sh[256];
    size_t r = blockIdx.x;
    const uint64_t* row = scaled + r * cols;
    int64_t m = INT64_MIN;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        int64_t v = dl_centred(row[c], p2);
        m = v > m ? v : m;
    }
    sh[threadIdx.x] = m;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h && sh[threadIdx.x + h] > sh[threadIdx.x]) sh[threadIdx.x] = sh[threadIdx.x + h];
        __syncthreads();
    }
    m = sh[0];
    if (threadIdx.x == 0) rowmax[r] = m;
    unsigned long long bad = 0;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        int64_t v = dl_centred(row[c], p2);
        uint64_t delta = (uint64_t)m - (uint64_t)v;
        if (dig_w < 64 && delta >= (1ULL << dig_w)) bad |= 1ULL;
        int masked = has_mask && c > row_lo + r;
        int64_t x = (int64_t)(delta - (masked ? (uint64_t)mask_term : 0ULL));
        int ok = masked ? (x > -cap && x < cap) : (x >= 0 && x < cap);
        if (!ok) bad |= 2ULL;
        rho[r * cols + c] = x;
    }
    if (bad) atomicOr(err, bad);
}

// rho[rows * cols], rowmax[rows], *err: see the file comment. cols >= 1.
extern "C" int zkml_1to1_a1b_deltas_rows(const uint64_t* scaled, size_t rows, size_t cols, uint64_t p2,
                                         int has_mask, uint64_t row_lo, int64_t mask_term, uint32_t dig_w,
                                         int64_t cap, int64_t* rho, int64_t* rowmax, uint64_t* err,
                                         cudaStream_t s) {
    (void)cudaGetLastError();
    if (rows == 0 || cols == 0) return -1;
    if (rows > 0x7FFFFFFFULL) return -2;
    dl_rows_k<<<(unsigned)rows, 256, 0, s>>>(scaled, cols, p2, has_mask, row_lo, mask_term, dig_w, cap, rho,
                                              rowmax, (unsigned long long*)err);
    return (int)cudaGetLastError();
}
