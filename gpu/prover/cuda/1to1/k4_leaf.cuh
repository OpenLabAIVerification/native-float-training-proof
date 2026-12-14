// K4 device leaf: == LeafBase::val, Leaf::q, Leaf::p
// (src/logup_ftree.rs). Header only; include from each .cu that needs it.
#ifndef ZKML_1TO1_K4_LEAF_CUH
#define ZKML_1TO1_K4_LEAF_CUH

#include "../ext_field.cuh"
#include <cstddef>
#include <cstdint>

namespace k4 {

enum LeafKind : uint32_t { LEAF_BASE = 0, LEAF_EXT = 1, LEAF_FOLDED = 2 };

// Base: a = column. Ext: a = EXT_D-limb elements. Folded: a = lo, b = t0,
// c = hi, each of n_lo entries. num: nullptr means all ones (witness side).
// lambda, mu, alpha are EXT_D canonical limbs (set them with set_ext).
struct Leaf {
    uint32_t kind;
    const uint64_t* a;
    const uint64_t* b;
    const uint64_t* c;
    size_t n_lo;
    uint64_t lambda[EXT_D];
    uint64_t mu[EXT_D];
    const uint64_t* num;
    uint64_t alpha[EXT_D];
};

__host__ __forceinline__ void set_ext(uint64_t (&dst)[EXT_D], const uint64_t* src) {
    for (int j = 0; j < EXT_D; ++j) dst[j] = src[j];
}

__device__ __forceinline__ extf leaf_val(const Leaf& L, size_t i) {
    if (L.kind == LEAF_BASE) return ext_from_base(L.a[i]);
    if (L.kind == LEAF_EXT) return ext_ld(L.a, i);
    if (i < L.n_lo) {
        extf v = ext_scale_base(ext_from_ptr(L.lambda), L.b[i]);
        uint64_t w[EXT_D];
        ext_to_ptr(v, w);
        w[0] = gl_add(L.a[i], w[0]);
        return ext_from_ptr(w);
    }
    uint64_t w[EXT_D];
    for (int j = 0; j < EXT_D; ++j) w[j] = L.mu[j];
    w[0] = gl_add(L.c[i - L.n_lo], w[0]);
    return ext_from_ptr(w);
}

__device__ __forceinline__ extf leaf_q(const Leaf& L, size_t i) { return ext_sub(ext_from_ptr(L.alpha), leaf_val(L, i)); }

__device__ __forceinline__ extf leaf_p(const Leaf& L, size_t i) {
    if (L.num == nullptr) return ext_one();
    return ext_from_base(L.num[i]);
}

// p0*q1 + p1*q0 and q0*q1, the node of build_tree_spec.
__device__ __forceinline__ void node(extf p0, extf q0, extf p1, extf q1, extf* p, extf* q) {
    *p = ext_add(ext_mul(p0, q1), ext_mul(p1, q0));
    *q = ext_mul(q0, q1);
}

// Grid of a grid-stride loop over n items, 256 threads, at most 2^16 blocks.
__host__ __forceinline__ unsigned grid_for(size_t n) {
    size_t b = (n + 255) / 256;
    if (b == 0) b = 1;
    if (b > 65536) b = 65536;
    return (unsigned)b;
}

}  // namespace k4

#endif
