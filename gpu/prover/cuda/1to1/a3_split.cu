// A3 layer operands: == split_lsb_spec + c0_fold of prove_side_spec
// (src/logup_ftree.rs). b0, b1 = q even/odd; a1 = p odd; c0 = p even + lam*q.
// Buffers: interleaved EXT_D-limb elements; size_t indices, grid-stride.
#include <cuda_runtime.h>
#include "k4_leaf.cuh"

using k4::Leaf;

static __global__ void a3_split(const uint64_t* __restrict__ cp, const uint64_t* __restrict__ cq, extf lam,
                                uint64_t* __restrict__ c0, uint64_t* __restrict__ b0, uint64_t* __restrict__ a1,
                                uint64_t* __restrict__ b1, size_t half) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < half; x += stride) {
        extf p0 = ext_ld(cp, 2 * x), p1 = ext_ld(cp, 2 * x + 1);
        extf q0 = ext_ld(cq, 2 * x), q1 = ext_ld(cq, 2 * x + 1);
        ext_st(b0, x, q0);
        ext_st(b1, x, q1);
        ext_st(a1, x, p1);
        ext_st(c0, x, ext_add(p0, ext_mul(lam, q0)));
    }
}

static __global__ void a3_split_leaf(Leaf L, int ones, extf lam, uint64_t* __restrict__ c0,
                                     uint64_t* __restrict__ b0, uint64_t* __restrict__ a1,
                                     uint64_t* __restrict__ b1, size_t half) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < half; x += stride) {
        extf q0 = k4::leaf_q(L, 2 * x), q1 = k4::leaf_q(L, 2 * x + 1);
        ext_st(b0, x, q0);
        ext_st(b1, x, q1);
        if (!ones) {
            ext_st(a1, x, k4::leaf_p(L, 2 * x + 1));
            ext_st(c0, x, ext_add(k4::leaf_p(L, 2 * x), ext_mul(lam, q0)));
        }
    }
}

// From layer k+1 (2*half elements) into 4 buffers of half elements.
// lam: EXT_D limbs (a host pointer).
extern "C" int zkml_1to1_a3_split(const uint64_t* cp, const uint64_t* cq, const uint64_t* lam, uint64_t* c0,
                                  uint64_t* b0, uint64_t* a1, uint64_t* b1, size_t half, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cp == nullptr || cq == nullptr || lam == nullptr || c0 == nullptr || b0 == nullptr || a1 == nullptr ||
        b1 == nullptr || half == 0)
        return -10;
    a3_split<<<k4::grid_for(half), 256, 0, s>>>(cp, cq, ext_from_ptr(lam), c0, b0, a1, b1, half);
    return (int)cudaGetLastError();
}

// From the leaf (layer n). num == nullptr is the ones path: c0, a1 unused.
// lambda, mu, alpha, lam: EXT_D limbs each (host pointers).
extern "C" int zkml_1to1_a3_split_leaf(uint32_t kind, const uint64_t* a, const uint64_t* b, const uint64_t* c,
                                       size_t n_lo, const uint64_t* lambda, const uint64_t* mu, const uint64_t* num,
                                       const uint64_t* alpha, const uint64_t* lam, uint64_t* c0, uint64_t* b0,
                                       uint64_t* a1, uint64_t* b1, size_t half, cudaStream_t s) {
    (void)cudaGetLastError();
    int ones = num == nullptr ? 1 : 0;
    if (a == nullptr || b0 == nullptr || b1 == nullptr || half == 0 || kind > 2) return -10;
    if (lambda == nullptr || mu == nullptr || alpha == nullptr || lam == nullptr) return -10;
    if (!ones && (c0 == nullptr || a1 == nullptr)) return -10;
    if (kind == k4::LEAF_FOLDED && (b == nullptr || c == nullptr)) return -10;
    Leaf L;
    L.kind = kind;
    L.a = a;
    L.b = b;
    L.c = c;
    L.n_lo = n_lo;
    k4::set_ext(L.lambda, lambda);
    k4::set_ext(L.mu, mu);
    L.num = num;
    k4::set_ext(L.alpha, alpha);
    a3_split_leaf<<<k4::grid_for(half), 256, 0, s>>>(L, ones, ext_from_ptr(lam), c0, b0, a1, b1, half);
    return (int)cudaGetLastError();
}
