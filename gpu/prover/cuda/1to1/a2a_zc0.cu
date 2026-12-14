// A2a zero-check round 0: the zc_rows row functor of
// src/committed_cast_lean.rs:627-642 (scaled regime) over the resident
// columns, for k3::stacked_round0_msg / _fold with 2 slots.
#include <cuda_runtime.h>
#include <stdint.h>
#include "k3.cuh"

#define A2A_ZC_MAX_LIMBS 8

// Mirrors `a2a::ZcCtx` (#[repr(C)]). The Round0 ctx is a host pointer to it.
struct A2aZcCtx {
    const uint64_t* eq;    // extf [n]
    const uint64_t* keep;  // [n], 1 or 0 (an exception)
    const uint64_t* w;
    const uint64_t* a;
    const uint64_t* q;
    const uint64_t* u;  // the direct U column, or null (limbed)
    const uint64_t* limb[A2A_ZC_MAX_LIMBS];
    uint64_t pw[A2A_ZC_MAX_LIMBS];  // 2^shift of each U limb, as field elements
    int32_t n_limbs;
    int32_t pad_;
    uint64_t hb;  // embed(HB)
};

namespace {
struct CastAt {
    A2aZcCtx c;
    __device__ k3::Row<2> operator()(size_t i) const {
        k3::Row<2> r;
        r.w = ext_scale_base(((const extf*)c.eq)[i], c.keep[i]);
        uint64_t u;
        if (c.u != nullptr) {
            u = c.u[i];
        } else {
            u = 0;
            for (int j = 0; j < c.n_limbs; ++j) u = gl_add(u, gl_mul(c.pw[j], c.limb[j][i]));
        }
        r.fg[0][0] = ext_from_base(c.q[i]);
        r.fg[0][1] = ext_from_base(gl_sub(c.w[i], c.a[i]));
        r.fg[1][0] = ext_from_base(gl_sub(u, c.hb));
        r.fg[1][1] = ext_one();
        return r;
    }
};

int ctx_ok(const A2aZcCtx* c) {
    if (c == nullptr || c->eq == nullptr || c->keep == nullptr || c->w == nullptr || c->a == nullptr ||
        c->q == nullptr)
        return 0;
    if (c->u == nullptr && (c->n_limbs < 1 || c->n_limbs > A2A_ZC_MAX_LIMBS)) return 0;
    return 1;
}
}  // namespace

extern "C" int zkml_1to1_a2a_zc0_msg(const void* ctx, size_t n, uint32_t live_mask, uint64_t* d_scratch,
                                     uint64_t* d_msg8, void* s) {
    (void)cudaGetLastError();
    const A2aZcCtx* c = (const A2aZcCtx*)ctx;
    if (!ctx_ok(c)) return -1;
    CastAt at{*c};
    return k3::stacked_round0_msg<2>((cudaStream_t)s, at, n, live_mask, d_scratch, d_msg8);
}

// r: EXT_D limbs of the round-0 challenge (a host pointer).
extern "C" int zkml_1to1_a2a_zc0_fold(const void* ctx, size_t n, uint32_t live_mask, const uint64_t* r,
                                      uint64_t* d_out, void* s) {
    (void)cudaGetLastError();
    const A2aZcCtx* c = (const A2aZcCtx*)ctx;
    if (!ctx_ok(c) || r == nullptr) return -1;
    CastAt at{*c};
    return k3::stacked_round0_fold<2>((cudaStream_t)s, at, n, live_mask, ext_from_ptr(r), (extf*)d_out);
}

// keep[i] = 1, then keep[idx[j]] = 0 for each exception (positional, no order).
static __global__ void a2a_keep_ones_k(uint64_t* keep, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keep[i] = 1ULL;
}
static __global__ void a2a_keep_zero_k(uint64_t* keep, const uint32_t* idx, size_t m, size_t n,
                                       uint32_t* d_err) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    if ((size_t)idx[j] >= n) {
        atomicOr(d_err, 1u);
        return;
    }
    keep[idx[j]] = 0ULL;
}

extern "C" int zkml_1to1_a2a_keep(uint64_t* keep, size_t n, const uint32_t* idx, size_t m, uint32_t* d_err,
                                  void* sv) {
    (void)cudaGetLastError();
    cudaStream_t s = (cudaStream_t)sv;
    cudaError_t rc = cudaMemsetAsync(d_err, 0, sizeof(uint32_t), s);
    if (rc != cudaSuccess) return (int)rc;
    if (n == 0) return 0;
    a2a_keep_ones_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(keep, n);
    rc = cudaGetLastError();
    if (rc != cudaSuccess) return (int)rc;
    if (m == 0) return 0;
    a2a_keep_zero_k<<<(unsigned)((m + 255) / 256), 256, 0, s>>>(keep, idx, m, n, d_err);
    return (int)cudaGetLastError();
}
