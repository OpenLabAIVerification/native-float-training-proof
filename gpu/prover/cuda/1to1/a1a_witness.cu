// A1A row kernel: the loop of build_witness
// (zkml-reduction/src/committed_wide_exp.rs:2648-2682), one CUDA block per row.
// Pass 1 writes the values and finds the first causal zero (block min); pass 2
// writes att. The row sum is k1::seg_sum_u64_wide on e_raw.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "k1.cuh"

#define A1A_ERR_SPAN 1u
#define A1A_ERR_NO_ZERO 2u
#define A1A_NONE 0xFFFFFFFFFFFFFFFFULL

namespace {

__device__ __forceinline__ uint64_t canon(uint64_t v) { return v >= GL_P ? v - GL_P : v; }

struct Outs {
    uint64_t* c[7];  // C_LO, C_HI, C_T0, C_ZM, C_HINV, C_E, C_ATT
    uint64_t* mm;
    uint64_t* e_raw;
};

static __global__ void a1a_row_k(const int64_t* rho, const uint64_t* t, const uint64_t* inv,
                                 uint64_t rows, uint64_t cols, uint64_t row_lo, int has_mask,
                                 uint64_t off, uint32_t live_bits, uint32_t hib, Outs o,
                                 uint32_t* d_err) {
    __shared__ unsigned long long first;
    const __int128 lim = (__int128)1 << (live_bits + hib);
    const uint64_t live_mask = (1ULL << live_bits) - 1;
    for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        if (threadIdx.x == 0) first = A1A_NONE;
        __syncthreads();
        unsigned long long mine = A1A_NONE;
        for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            uint64_t i = r * cols + c;
            bool m = has_mask && c > row_lo + r;
            int64_t rv = rho[i];
            __int128 u = (__int128)rv + (m ? (__int128)off : (__int128)0);
            if (u < 0 || u >= lim) {
                atomicOr(d_err, A1A_ERR_SPAN);
                u = 0;
            }
            uint64_t uu = (uint64_t)u;
            uint64_t lo = uu & live_mask, hi = uu >> live_bits;
            uint64_t t0 = t[lo];
            bool zm = hi == 0 && !m;
            uint64_t e = zm ? t0 : 0;
            uint64_t hm = hi + (m ? 1 : 0);
            o.c[0][i] = lo;
            o.c[1][i] = hi;
            o.c[2][i] = canon(t0);
            o.c[3][i] = zm ? 1 : 0;
            o.c[4][i] = inv[hm];
            o.c[5][i] = canon(e);
            o.mm[i] = m ? 1 : 0;
            o.e_raw[i] = e;
            if (!m && rv == 0 && mine == A1A_NONE) mine = c;
        }
        if (mine != A1A_NONE) atomicMin(&first, mine);
        __syncthreads();
        unsigned long long f = first;
        if (threadIdx.x == 0 && f == A1A_NONE) atomicOr(d_err, A1A_ERR_NO_ZERO);
        for (uint64_t c = threadIdx.x; c < cols; c += blockDim.x) o.c[6][r * cols + c] = c == f ? 1 : 0;
        __syncthreads();
    }
}

struct U128Add {
    __device__ unsigned __int128 operator()(unsigned __int128 a, unsigned __int128 b) const { return a + b; }
};

}  // namespace

// outs: 9 device pointers (7 columns, mm, e_raw), each of rows * cols u64.
extern "C" int zkml_1to1_a1a_witness(const int64_t* rho, const uint64_t* t, const uint64_t* inv,
                                     uint64_t rows, uint64_t cols, uint64_t row_lo, int has_mask,
                                     uint64_t off, uint32_t live_bits, uint32_t hib,
                                     uint64_t* const* outs, uint32_t* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (rho == NULL || t == NULL || inv == NULL || outs == NULL || d_err == NULL) return -1;
    if (live_bits + hib > 60 || live_bits == 0) return -2;
    if (rows == 0 || cols == 0) return 0;
    Outs o;
    for (int k = 0; k < 7; ++k) {
        if (outs[k] == NULL) return -1;
        o.c[k] = outs[k];
    }
    o.mm = outs[7];
    o.e_raw = outs[8];
    if (o.mm == NULL || o.e_raw == NULL) return -1;
    unsigned grid = rows < (1u << 20) ? (unsigned)rows : (1u << 20);
    a1a_row_k<<<grid, 256, 0, s>>>(rho, t, inv, rows, cols, row_lo, has_mask, off, live_bits, hib, o, d_err);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

// Stand-in for k1::seg_sum_u64_wide: the K1 device
// template on e_raw. d_err = 1 when a row sum passes u64::MAX.
extern "C" int zkml_1to1_a1a_row_sum(const uint64_t* e_raw, const uint64_t* off, uint64_t rows,
                                     uint64_t* out, int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (e_raw == NULL || off == NULL || out == NULL || d_err == NULL) return -1;
    int rc = k1::seg_reduce_wide<uint64_t, unsigned __int128>(s, e_raw, off, rows, out, d_err, U128Add{});
    if (rc != 0) return rc;
    return (int)cudaStreamSynchronize(s);
}
