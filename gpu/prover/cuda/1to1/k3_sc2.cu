// K3 degree-2 engine kernels. One launch per round on
// stream s: the round kernel (round 0), the fused fold+round kernel (rounds
// 1..n-1), and the last fold that posts the finals. Twin of
// src/sumcheck_ext.rs round_poly_ext / round_poly_base and the folds.
#include <cuda_runtime.h>
#include "k3.cuh"

using namespace k3::eng;

namespace {

__device__ __forceinline__ void terms2(extf f0, extf f1, extf g0, extf g1, extf (&a)[3]) {
    a[0] = ext_add(a[0], ext_mul(f0, g0));
    a[1] = ext_add(a[1], ext_mul(f1, g1));
    a[2] = ext_add(a[2], ext_mul(ext_sub(ext_add(f1, f1), f0), ext_sub(ext_add(g1, g1), g0)));
}

__device__ __forceinline__ extf fold1(extf a, extf b, extf r) { return ext_add(a, ext_mul(r, ext_sub(b, a))); }

template <bool BASE>
static __global__ void sc2_round_k(const uint64_t* f, const uint64_t* g, size_t half, uint64_t* scratch, uint64_t* mb,
                            uint64_t seq) {
    extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride) {
        if (BASE) {
            uint64_t f0 = f[2 * k], f1 = f[2 * k + 1], g0 = g[2 * k], g1 = g[2 * k + 1];
            a[0].c0 = gl_add(a[0].c0, gl_mul(f0, g0));
            a[1].c0 = gl_add(a[1].c0, gl_mul(f1, g1));
            a[2].c0 = gl_add(a[2].c0, gl_mul(gl_sub(gl_add(f1, f1), f0), gl_sub(gl_add(g1, g1), g0)));
        } else {
            terms2(ld2(f, 2 * k), ld2(f, 2 * k + 1), ld2(g, 2 * k), ld2(g, 2 * k + 1), a);
        }
    }
    finish<3>(a, scratch, mb, seq);
}

// dst[2k], dst[2k+1] = fold of src[4k..4k+3] by r; adds their round terms.
template <bool BASE_SRC>
static __global__ void sc2_fold_round_k(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg, size_t q,
                                 extf r, uint64_t* scratch, uint64_t* mb, uint64_t seq) {
    extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < q; k += stride) {
        extf f0 = fold1(ld<BASE_SRC>(sf, 4 * k), ld<BASE_SRC>(sf, 4 * k + 1), r);
        extf f1 = fold1(ld<BASE_SRC>(sf, 4 * k + 2), ld<BASE_SRC>(sf, 4 * k + 3), r);
        extf g0 = fold1(ld<BASE_SRC>(sg, 4 * k), ld<BASE_SRC>(sg, 4 * k + 1), r);
        extf g1 = fold1(ld<BASE_SRC>(sg, 4 * k + 2), ld<BASE_SRC>(sg, 4 * k + 3), r);
        st2(df, 2 * k, f0);
        st2(df, 2 * k + 1, f1);
        st2(dg, 2 * k, g0);
        st2(dg, 2 * k + 1, g1);
        terms2(f0, f1, g0, g1, a);
    }
    finish<3>(a, scratch, mb, seq);
}

template <bool BASE_SRC>
static __global__ void sc2_last_k(const uint64_t* sf, const uint64_t* sg, extf r, uint64_t* mb, uint64_t seq) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    extf f = fold1(ld<BASE_SRC>(sf, 0), ld<BASE_SRC>(sf, 1), r);
    extf g = fold1(ld<BASE_SRC>(sg, 0), ld<BASE_SRC>(sg, 1), r);
    uint64_t w[2 * EXT_D];
    ext_to_ptr(f, w);
    ext_to_ptr(g, w + EXT_D);
    k3::mailbox_post(mb, seq, w, 2 * EXT_D);
}

struct Lv2 { const uint64_t* f[3]; const uint64_t* g[3]; };

__device__ __forceinline__ extf ldb(const uint64_t* p, size_t i, bool base) { return base ? ext_from_base(p[i]) : ld2(p, i); }

// Steps i0..n in one block: wait for the challenge of step i, fold level i-1
// into level i and post its message; step n posts the finals.
static __global__ void __launch_bounds__(TT) sc2_tail_k(Lv2 lv, size_t len, unsigned i0, unsigned n, int base0, uint64_t* scratch,
                                  uint64_t* mb, const uint64_t* cmd, uint64_t cseq0) {
    for (unsigned i = i0; i <= n; ++i) {
        extf r;
        uint64_t post = 0;
        if (!wait_cmd(cmd, cseq0 + (i - i0), r, post)) return;
        unsigned s = i - 1, d = i;
        int si = s == 0 ? 0 : (s % 2 == 1 ? 1 : 2), di = d % 2 == 1 ? 1 : 2;
        const uint64_t *sf = lv.f[si], *sg = lv.g[si];
        bool b = base0 && s == 0;
        if (i == n) {
            if (threadIdx.x == 0) {
                extf f = fold1(ldb(sf, 0, b), ldb(sf, 1, b), r), g = fold1(ldb(sg, 0, b), ldb(sg, 1, b), r);
                uint64_t w[2 * EXT_D];
                ext_to_ptr(f, w);
                ext_to_ptr(g, w + EXT_D);
                k3::mailbox_post(mb, post, w, 2 * EXT_D);
            }
            return;
        }
        uint64_t *df = (uint64_t*)lv.f[di], *dg = (uint64_t*)lv.g[di];
        size_t q = (len >> s) / 4;
        extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
        // Lane j of a quad folds element j of (f0, f1, g0, g1); lanes 0-2 take point j.
        unsigned j = threadIdx.x & 3, g4 = threadIdx.x & 28;
        const uint64_t* src = j < 2 ? sf : sg;
        uint64_t* dst = j < 2 ? df : dg;
        for (size_t k0 = 0; k0 < q; k0 += blockDim.x / 4) {
            size_t k = k0 + (threadIdx.x >> 2), e = 4 * k + 2 * (j & 1);
            bool on = k < q;
            extf v = on ? fold1(ldb(src, e, b), ldb(src, e + 1, b), r) : ext_zero();
            if (on) st2(dst, 2 * k + (j & 1), v);
            extf f0 = shfl2(v, g4), f1 = shfl2(v, g4 + 1), g0 = shfl2(v, g4 + 2), g1 = shfl2(v, g4 + 3);
            if (on && j < 3) {
                extf x = j == 0 ? f0 : (j == 1 ? f1 : ext_sub(ext_add(f1, f1), f0));
                extf y = j == 0 ? g0 : (j == 1 ? g1 : ext_sub(ext_add(g1, g1), g0));
                extf m = ext_mul(x, y);
                if (j == 0) a[0] = ext_add(a[0], m);
                else if (j == 1) a[1] = ext_add(a[1], m);
                else a[2] = ext_add(a[2], m);
            }
        }
        finish<3>(a, scratch, mb, post);
        __syncthreads();
    }
}

}  // namespace

// Resident tail: steps i0..n (1 <= i0 <= n) of a 2^n run in one block. lv:
// level 0, 1, 2 pointers (f then g). cmd: device alias of the command block.
extern "C" int zkml_1to1_k3_sc2_tail(const uint64_t* const* lvp, size_t len, unsigned i0, unsigned n, int base0,
                                     uint64_t* scratch, uint64_t* mb, const uint64_t* cmd, uint64_t cseq0,
                                     cudaStream_t s) {
    (void)cudaGetLastError();
    if (lvp == nullptr || scratch == nullptr || mb == nullptr || cmd == nullptr || i0 < 1 || i0 > n ||
        len != ((size_t)1 << n))
        return -1;
    Lv2 lv;
    for (int x = 0; x < 3; ++x) { lv.f[x] = lvp[2 * x]; lv.g[x] = lvp[2 * x + 1]; }
    sc2_tail_k<<<1, TT, 0, s>>>(lv, len, i0, n, base0, scratch, mb, cmd, cseq0);
    return (int)cudaGetLastError();
}

// Round 0 over len elements (len >= 2, even). base: the level is u64 B values.
extern "C" int zkml_1to1_k3_sc2_round(const uint64_t* f, const uint64_t* g, size_t len, int base, uint64_t* scratch,
                                      uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (f == nullptr || g == nullptr || scratch == nullptr || mb == nullptr || len < 2) return -1;
    size_t half = len / 2;
    unsigned grid = grid_for(half);
    if (base) sc2_round_k<true><<<grid, T, 0, s>>>(f, g, half, scratch, mb, seq);
    else sc2_round_k<false><<<grid, T, 0, s>>>(f, g, half, scratch, mb, seq);
    return (int)cudaGetLastError();
}

// One later round: fold src (src_len >= 4) by r into dst (src_len / 2), post
// the round message of dst.
extern "C" int zkml_1to1_k3_sc2_fold_round(const uint64_t* sf, const uint64_t* sg, uint64_t* df, uint64_t* dg,
                                           size_t src_len, int base_src, const uint64_t* rp,
                                           uint64_t* scratch, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || df == nullptr || dg == nullptr || scratch == nullptr || mb == nullptr ||
        rp == nullptr || src_len < 4)
        return -1;
    size_t q = src_len / 4;
    extf r = ext_from_ptr(rp);
    unsigned grid = grid_for(q);
    if (base_src) sc2_fold_round_k<true><<<grid, T, 0, s>>>(sf, sg, df, dg, q, r, scratch, mb, seq);
    else sc2_fold_round_k<false><<<grid, T, 0, s>>>(sf, sg, df, dg, q, r, scratch, mb, seq);
    return (int)cudaGetLastError();
}

// The last fold (src_len == 2): posts f(pt), g(pt) as 2 EXT_D words.
extern "C" int zkml_1to1_k3_sc2_last(const uint64_t* sf, const uint64_t* sg, int base_src, const uint64_t* rp,
                                     uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || mb == nullptr || rp == nullptr) return -1;
    extf r = ext_from_ptr(rp);
    if (base_src) sc2_last_k<true><<<1, 1, 0, s>>>(sf, sg, r, mb, seq);
    else sc2_last_k<false><<<1, 1, 0, s>>>(sf, sg, r, mb, seq);
    return (int)cudaGetLastError();
}
