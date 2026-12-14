// A2a witness kernel: the per-element body of build_witness
// (src/committed_cast_lean.rs:114-184), fp8 arm, scaled regime, one thread
// per element. Kernels are static (the build does not use -rdc).
#include <cuda_runtime.h>
#include <stdint.h>
#include "k6.cuh"

#define A2A_MAX_LIMBS 8

// One limb group: base column, count, widths. count = 0: no group.
struct A2aGroup {
    int32_t base;
    int32_t count;
    uint8_t widths[A2A_MAX_LIMBS];
};

// Mirrors `a2a::WitDesc` (#[repr(C)]).
struct A2aWitDesc {
    uint64_t pow2f;
    int64_t woff;
    int64_t t;
    int64_t hb;
    int32_t w_bits;
    int32_t n_cols;
    int32_t u_col;  // -1: none
    int32_t v_col;  // -1: none
    A2aGroup u_limb, v_limb, w_limb;
};

// d_err bits: 1 decode, 2 pair, 4 saturation, 8 u or v < 0, 16 w + woff < 0.
static __device__ __forceinline__ void put_limbs(const A2aGroup& g, unsigned __int128 v, uint64_t* const* cols,
                                                 size_t i) {
    for (int j = 0; j < g.count; ++j) {
        unsigned w = g.widths[j];
        cols[g.base + j][i] = (uint64_t)(v & ((((unsigned __int128)1) << w) - 1));
        v >>= w;
    }
}

static __global__ void a2a_witness_kernel(const uint64_t* __restrict__ wide, const uint8_t* __restrict__ codes,
                                          const int64_t* __restrict__ pairs, A2aWitDesc d,
                                          uint64_t* const* __restrict__ cols, uint8_t* __restrict__ sat_out,
                                          uint32_t* __restrict__ d_err, size_t n) {
    __shared__ int64_t tab[512];
    for (int k = threadIdx.x; k < 512; k += blockDim.x) tab[k] = pairs[k];
    __syncthreads();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint64_t sc = gl_mul(wide[i], d.pow2f);
    bool sgn = sc > (GL_P - 1) / 2;
    uint64_t mag = sgn ? GL_P - sc : sc;
    if (mag >= (1ULL << (d.w_bits - 1))) {
        atomicOr(d_err, 1u);
        return;
    }
    __int128 w = sgn ? -(__int128)mag : (__int128)mag;
    unsigned c = codes[i];
    __int128 a = (__int128)tab[2 * c];
    __int128 q = (__int128)tab[2 * c + 1];
    if (q == 0) {
        atomicOr(d_err, 2u);
        return;
    }
    __int128 t = (__int128)d.t, hb = (__int128)d.hb;
    bool sat = (__int128)mag >= t;
    if (sat && (a != (sgn ? -t : t) || q != 1)) {
        atomicOr(d_err, 4u);
        return;
    }
    __int128 u = sat ? hb : hb - q * (w - a);
    __int128 v = 2 * hb - u;
    if (u < 0 || v < 0) {
        atomicOr(d_err, 8u);
        return;
    }
    cols[0][i] = k6::embed_i128(w);
    cols[1][i] = k6::embed_i128(a);
    cols[2][i] = k6::embed_i128(q);
    if (d.u_col >= 0) cols[d.u_col][i] = k6::embed_i128(u);
    if (d.v_col >= 0) cols[d.v_col][i] = k6::embed_i128(v);
    if (d.u_limb.count) put_limbs(d.u_limb, (unsigned __int128)u, cols, i);
    if (d.v_limb.count) put_limbs(d.v_limb, (unsigned __int128)v, cols, i);
    if (d.w_limb.count) {
        __int128 s = w + (__int128)d.woff;
        if (s < 0) {
            atomicOr(d_err, 16u);
            return;
        }
        put_limbs(d.w_limb, (unsigned __int128)s, cols, i);
    }
    sat_out[i] = sat ? 1 : 0;
}

// cols: a device array of n_cols column pointers. pairs: 256 x (a, q), q = 0
// where pair_of refuses. d_err: one u32, zeroed here.
extern "C" int zkml_1to1_a2a_witness(const uint64_t* wide, const uint8_t* codes, const int64_t* pairs,
                                     const A2aWitDesc* desc, uint64_t* const* cols, uint8_t* sat,
                                     uint32_t* d_err, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (desc == nullptr || desc->w_bits < 1 || desc->w_bits > 63) return -1;
    if (desc->u_limb.count > A2A_MAX_LIMBS || desc->v_limb.count > A2A_MAX_LIMBS ||
        desc->w_limb.count > A2A_MAX_LIMBS)
        return -2;
    cudaError_t rc = cudaMemsetAsync(d_err, 0, sizeof(uint32_t), s);
    if (rc != cudaSuccess) return (int)rc;
    if (n == 0) return 0;
    const unsigned threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 0x7FFFFFFFULL) return -3;
    a2a_witness_kernel<<<(unsigned)blocks, threads, 0, s>>>(wide, codes, pairs, *desc, cols, sat, d_err, n);
    rc = cudaGetLastError();
    return (int)rc;
}
