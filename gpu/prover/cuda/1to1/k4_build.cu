// K4 tree build: == build_tree_spec (src/logup_ftree.rs).
// Layer n-1 from the leaf (strided read), then each parent from layer k+1.
// Layers hold EXT_D-limb elements. size_t indices, grid-stride loops.
#include <cuda_runtime.h>
#include "k4_leaf.cuh"

using k4::Leaf;

static __global__ void k4_leaf_layer(Leaf L, int ones, uint64_t* __restrict__ p, uint64_t* __restrict__ q,
                                     size_t half) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < half; x += stride) {
        extf q0 = k4::leaf_q(L, 2 * x), q1 = k4::leaf_q(L, 2 * x + 1);
        extf pp, qq;
        if (ones) {
            pp = ext_add(q1, q0);
            qq = ext_mul(q0, q1);
        } else {
            k4::node(k4::leaf_p(L, 2 * x), q0, k4::leaf_p(L, 2 * x + 1), q1, &pp, &qq);
        }
        ext_st(p, x, pp);
        ext_st(q, x, qq);
    }
}

static __global__ void k4_parent(const uint64_t* __restrict__ cp, const uint64_t* __restrict__ cq,
                                 uint64_t* __restrict__ p, uint64_t* __restrict__ q, size_t half) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x; x < half; x += stride) {
        extf p0 = ext_ld(cp, 2 * x), p1 = ext_ld(cp, 2 * x + 1);
        extf q0 = ext_ld(cq, 2 * x), q1 = ext_ld(cq, 2 * x + 1);
        extf pp, qq;
        k4::node(p0, q0, p1, q1, &pp, &qq);
        ext_st(p, x, pp);
        ext_st(q, x, qq);
    }
}

// pl[k], ql[k] (k < n): device layers of 2^k elements each. lam, mu, al:
// EXT_D host limbs. Returns 0, a cudaError_t, or -10 (bad arguments).
// Synchronises once at the end.
extern "C" int zkml_1to1_k4_build(uint32_t kind, const uint64_t* a, const uint64_t* b, const uint64_t* c,
                                  size_t n_lo, const uint64_t* lam, const uint64_t* mu,
                                  const uint64_t* num, const uint64_t* al, uint32_t n,
                                  uint64_t* const* pl, uint64_t* const* ql, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0 || n > 40 || a == nullptr || pl == nullptr || ql == nullptr || kind > 2) return -10;
    if (lam == nullptr || mu == nullptr || al == nullptr) return -10;
    if (kind == k4::LEAF_FOLDED && (b == nullptr || c == nullptr)) return -10;
    Leaf L;
    L.kind = kind;
    L.a = a;
    L.b = b;
    L.c = c;
    L.n_lo = n_lo;
    k4::set_ext(L.lambda, lam);
    k4::set_ext(L.mu, mu);
    L.num = num;
    k4::set_ext(L.alpha, al);
    size_t half = (size_t)1 << (n - 1);
    k4_leaf_layer<<<k4::grid_for(half), 256, 0, s>>>(L, num == nullptr ? 1 : 0, pl[n - 1], ql[n - 1], half);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    for (int k = (int)n - 2; k >= 0; --k) {
        size_t h = (size_t)1 << k;
        k4_parent<<<k4::grid_for(h), 256, 0, s>>>(pl[k + 1], ql[k + 1], pl[k], ql[k], h);
        e = cudaGetLastError();
        if (e != cudaSuccess) return (int)e;
    }
    e = cudaStreamSynchronize(s);
    return (int)e;
}
