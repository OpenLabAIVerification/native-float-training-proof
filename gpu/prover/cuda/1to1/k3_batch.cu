// K3 batched degree-2 engine: m instances of one
// length, instance h at h * len, weight w[h] = powers[h]. Twin of the round
// loop of src/sumcheck_ext.rs prove_batch_instances_ext. One launch per round
// on stream s; the round message goes to the mailbox as in k3_sc2.cu.
#include <cuda_runtime.h>
#include "k3.cuh"

using namespace k3::eng;

namespace {

__device__ __forceinline__ extf fold1(extf a, extf b, extf r) { return ext_add(a, ext_mul(r, ext_sub(b, a))); }

// a += w * round_poly_ext terms of one pair.
__device__ __forceinline__ void wterms2(extf w, extf f0, extf f1, extf g0, extf g1, extf (&a)[3]) {
    a[0] = ext_add(a[0], ext_mul(w, ext_mul(f0, g0)));
    a[1] = ext_add(a[1], ext_mul(w, ext_mul(f1, g1)));
    a[2] = ext_add(a[2], ext_mul(w, ext_mul(ext_sub(ext_add(f1, f1), f0), ext_sub(ext_add(g1, g1), g0))));
}

// Round 0: pair k of the m * half pairs belongs to instance k / half.
static __global__ void b2_round_k(const uint64_t* f, const uint64_t* g, const uint64_t* w, size_t half, size_t total,
                                  uint64_t* scratch, uint64_t* mb, uint64_t seq) {
    extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < total; k += stride)
        wterms2(ld2(w, k / half), ld2(f, 2 * k), ld2(f, 2 * k + 1), ld2(g, 2 * k), ld2(g, 2 * k + 1), a);
    finish<3>(a, scratch, mb, seq);
}

// dst[2k], dst[2k+1] = fold of src[4k..4k+3] by r (instance k / q, q = src
// length / 4 per instance); adds their weighted round terms.
static __global__ void b2_fold_round_k(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg,
                                       const uint64_t* w, size_t q, size_t total, extf r, uint64_t* scratch,
                                       uint64_t* mb, uint64_t seq) {
    extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < total; k += stride) {
        extf f0 = fold1(ld2(sf, 4 * k), ld2(sf, 4 * k + 1), r);
        extf f1 = fold1(ld2(sf, 4 * k + 2), ld2(sf, 4 * k + 3), r);
        extf g0 = fold1(ld2(sg, 4 * k), ld2(sg, 4 * k + 1), r);
        extf g1 = fold1(ld2(sg, 4 * k + 2), ld2(sg, 4 * k + 3), r);
        st2(df, 2 * k, f0);
        st2(df, 2 * k + 1, f1);
        st2(dg, 2 * k, g0);
        st2(dg, 2 * k + 1, g1);
        wterms2(ld2(w, k / q), f0, f1, g0, g1, a);
    }
    finish<3>(a, scratch, mb, seq);
}

// Last fold: dst[h] = fold(src[2h], src[2h+1]).
static __global__ void b2_last_k(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg, size_t m, extf r) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t h = (size_t)blockIdx.x * blockDim.x + threadIdx.x; h < m; h += stride) {
        st2(df, h, fold1(ld2(sf, 2 * h), ld2(sf, 2 * h + 1), r));
        st2(dg, h, fold1(ld2(sg, 2 * h), ld2(sg, 2 * h + 1), r));
    }
}

}  // namespace

// f, g: m * len ext elements; w: m ext weights. Posts 3 EXT_D words.
extern "C" int zkml_1to1_k3_b2_round(const uint64_t* f, const uint64_t* g, const uint64_t* w, size_t m, size_t len,
                                     uint64_t* scratch, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (f == nullptr || g == nullptr || w == nullptr || scratch == nullptr || mb == nullptr) return -1;
    if (m == 0 || len < 2 || (len & (len - 1)) != 0) return -1;
    size_t half = len / 2, total = m * half;
    b2_round_k<<<grid_for(total), T, 0, s>>>(f, g, w, half, total, scratch, mb, seq);
    return (int)cudaGetLastError();
}

// src: m * src_len, dst: m * src_len / 2 ext elements (src_len >= 4).
extern "C" int zkml_1to1_k3_b2_fold_round(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg,
                                          const uint64_t* w, size_t m, size_t src_len, const uint64_t* rp,
                                          uint64_t* scratch, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || df == nullptr || dg == nullptr || w == nullptr || rp == nullptr) return -1;
    if (scratch == nullptr || mb == nullptr || m == 0 || src_len < 4 || (src_len & (src_len - 1)) != 0) return -1;
    size_t q = src_len / 4, total = m * q;
    extf r = ext_from_ptr(rp);
    b2_fold_round_k<<<grid_for(total), T, 0, s>>>(sf, sg, df, dg, w, q, total, r, scratch, mb, seq);
    return (int)cudaGetLastError();
}

// src: m * 2 ext elements; dst: m.
extern "C" int zkml_1to1_k3_b2_last(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg, size_t m,
                                    const uint64_t* rp, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || df == nullptr || dg == nullptr || m == 0 || rp == nullptr) return -1;
    extf r = ext_from_ptr(rp);
    b2_last_k<<<grid_for(m), T, 0, s>>>(sf, sg, df, dg, m, r);
    return (int)cudaGetLastError();
}
