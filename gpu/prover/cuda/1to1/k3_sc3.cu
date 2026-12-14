// K3 degree-3 engine kernels. Same shape as k3_sc2.cu
// with three operands and 4 E message words. Twin of src/sumcheck_ext.rs
// round_poly3_ext and fold_ext.
#include <cuda_runtime.h>
#include "k3.cuh"

using namespace k3::eng;

namespace {

__device__ __forceinline__ extf fold1(extf a, extf b, extf r) { return ext_add(a, ext_mul(r, ext_sub(b, a))); }

// round_poly3_ext body: d = x1 - x0, x2 = x1 + d, x3 = x2 + d.
__device__ __forceinline__ void terms3(extf f0, extf f1, extf g0, extf g1, extf h0, extf h1, extf (&a)[4]) {
    extf fd = ext_sub(f1, f0), gd = ext_sub(g1, g0), hd = ext_sub(h1, h0);
    extf f2 = ext_add(f1, fd), g2 = ext_add(g1, gd), h2 = ext_add(h1, hd);
    extf f3 = ext_add(f2, fd), g3 = ext_add(g2, gd), h3 = ext_add(h2, hd);
    a[0] = ext_add(a[0], ext_mul(ext_mul(f0, g0), h0));
    a[1] = ext_add(a[1], ext_mul(ext_mul(f1, g1), h1));
    a[2] = ext_add(a[2], ext_mul(ext_mul(f2, g2), h2));
    a[3] = ext_add(a[3], ext_mul(ext_mul(f3, g3), h3));
}

static __global__ void sc3_round_k(const uint64_t* f, const uint64_t* g, const uint64_t* h, size_t half,
                                   uint64_t* scratch, uint64_t* mb, uint64_t seq) {
    extf a[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride)
        terms3(ld2(f, 2 * k), ld2(f, 2 * k + 1), ld2(g, 2 * k), ld2(g, 2 * k + 1), ld2(h, 2 * k), ld2(h, 2 * k + 1), a);
    finish<4>(a, scratch, mb, seq);
}

static __global__ void sc3_fold_round_k(const uint64_t* sf, const uint64_t* sg, const uint64_t* sh, uint64_t* df,
                                        uint64_t* dg, uint64_t* dh, size_t q, extf r, uint64_t* scratch, uint64_t* mb,
                                        uint64_t seq) {
    extf a[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < q; k += stride) {
        extf f0 = fold1(ld2(sf, 4 * k), ld2(sf, 4 * k + 1), r), f1 = fold1(ld2(sf, 4 * k + 2), ld2(sf, 4 * k + 3), r);
        extf g0 = fold1(ld2(sg, 4 * k), ld2(sg, 4 * k + 1), r), g1 = fold1(ld2(sg, 4 * k + 2), ld2(sg, 4 * k + 3), r);
        extf h0 = fold1(ld2(sh, 4 * k), ld2(sh, 4 * k + 1), r), h1 = fold1(ld2(sh, 4 * k + 2), ld2(sh, 4 * k + 3), r);
        st2(df, 2 * k, f0); st2(df, 2 * k + 1, f1);
        st2(dg, 2 * k, g0); st2(dg, 2 * k + 1, g1);
        st2(dh, 2 * k, h0); st2(dh, 2 * k + 1, h1);
        terms3(f0, f1, g0, g1, h0, h1, a);
    }
    finish<4>(a, scratch, mb, seq);
}

static __global__ void sc3_last_k(const uint64_t* sf, const uint64_t* sg, const uint64_t* sh, extf r, uint64_t* mb,
                                  uint64_t seq) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    extf f = fold1(ld2(sf, 0), ld2(sf, 1), r);
    extf g = fold1(ld2(sg, 0), ld2(sg, 1), r);
    extf h = fold1(ld2(sh, 0), ld2(sh, 1), r);
    uint64_t w[3 * EXT_D];
    ext_to_ptr(f, w);
    ext_to_ptr(g, w + EXT_D);
    ext_to_ptr(h, w + 2 * EXT_D);
    k3::mailbox_post(mb, seq, w, 3 * EXT_D);
}

struct Lv3 { const uint64_t* p[3][3]; };

// As sc2_tail_k (k3_sc2.cu) with three operands, 4 E words and 3 E finals.
static __global__ void __launch_bounds__(TT) sc3_tail_k(Lv3 lv, size_t len, unsigned i0, unsigned n, uint64_t* scratch, uint64_t* mb,
                                  const uint64_t* cmd, uint64_t cseq0) {
    for (unsigned i = i0; i <= n; ++i) {
        extf r;
        uint64_t post = 0;
        if (!wait_cmd(cmd, cseq0 + (i - i0), r, post)) return;
        unsigned s = i - 1;
        int si = s == 0 ? 0 : (s % 2 == 1 ? 1 : 2), di = i % 2 == 1 ? 1 : 2;
        const uint64_t *sf = lv.p[si][0], *sg = lv.p[si][1], *sh = lv.p[si][2];
        if (i == n) {
            if (threadIdx.x == 0) {
                extf f = fold1(ld2(sf, 0), ld2(sf, 1), r), g = fold1(ld2(sg, 0), ld2(sg, 1), r);
                extf h = fold1(ld2(sh, 0), ld2(sh, 1), r);
                uint64_t w[3 * EXT_D];
                ext_to_ptr(f, w);
                ext_to_ptr(g, w + EXT_D);
                ext_to_ptr(h, w + 2 * EXT_D);
                k3::mailbox_post(mb, post, w, 3 * EXT_D);
            }
            return;
        }
        uint64_t *df = (uint64_t*)lv.p[di][0], *dg = (uint64_t*)lv.p[di][1], *dh = (uint64_t*)lv.p[di][2];
        size_t q = (len >> s) / 4;
        extf a[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
        // Lanes 0-2 of a quad fold operand j (f, g, h); lane j takes point j.
        unsigned j = threadIdx.x & 3, g4 = threadIdx.x & 28;
        const uint64_t* src = j == 0 ? sf : (j == 1 ? sg : sh);
        uint64_t* dst = j == 0 ? df : (j == 1 ? dg : dh);
        for (size_t k0 = 0; k0 < q; k0 += blockDim.x / 4) {
            size_t k = k0 + (threadIdx.x >> 2);
            bool on = k < q;
            extf v0 = ext_zero(), v1 = ext_zero();
            if (on && j < 3) {
                v0 = fold1(ld2(src, 4 * k), ld2(src, 4 * k + 1), r);
                v1 = fold1(ld2(src, 4 * k + 2), ld2(src, 4 * k + 3), r);
                st2(dst, 2 * k, v0);
                st2(dst, 2 * k + 1, v1);
            }
            extf f0 = shfl2(v0, g4), f1 = shfl2(v1, g4), g0 = shfl2(v0, g4 + 1), g1 = shfl2(v1, g4 + 1);
            extf h0 = shfl2(v0, g4 + 2), h1 = shfl2(v1, g4 + 2);
            if (on) {
                extf fd = ext_sub(f1, f0), gd = ext_sub(g1, g0), hd = ext_sub(h1, h0);
                extf fx = j == 0 ? f0 : f1, gx = j == 0 ? g0 : g1, hx = j == 0 ? h0 : h1;
                if (j >= 2) { fx = ext_add(fx, fd); gx = ext_add(gx, gd); hx = ext_add(hx, hd); }
                if (j == 3) { fx = ext_add(fx, fd); gx = ext_add(gx, gd); hx = ext_add(hx, hd); }
                extf m = ext_mul(ext_mul(fx, gx), hx);
                if (j == 0) a[0] = ext_add(a[0], m);
                else if (j == 1) a[1] = ext_add(a[1], m);
                else if (j == 2) a[2] = ext_add(a[2], m);
                else a[3] = ext_add(a[3], m);
            }
        }
        finish<4>(a, scratch, mb, post);
        __syncthreads();
    }
}

}  // namespace

// Resident tail of a degree-3 run; lvp: level 0, 1, 2 x (f, g, h) pointers.
extern "C" int zkml_1to1_k3_sc3_tail(const uint64_t* const* lvp, size_t len, unsigned i0, unsigned n,
                                     uint64_t* scratch, uint64_t* mb, const uint64_t* cmd, uint64_t cseq0,
                                     cudaStream_t s) {
    (void)cudaGetLastError();
    if (lvp == nullptr || scratch == nullptr || mb == nullptr || cmd == nullptr || i0 < 1 || i0 > n ||
        len != ((size_t)1 << n))
        return -1;
    Lv3 lv;
    for (int l = 0; l < 3; ++l)
        for (int x = 0; x < 3; ++x) lv.p[l][x] = lvp[3 * l + x];
    sc3_tail_k<<<1, TT, 0, s>>>(lv, len, i0, n, scratch, mb, cmd, cseq0);
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k3_sc3_round(const uint64_t* f, const uint64_t* g, const uint64_t* h, size_t len,
                                      uint64_t* scratch, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (f == nullptr || g == nullptr || h == nullptr || scratch == nullptr || mb == nullptr || len < 2) return -1;
    size_t half = len / 2;
    sc3_round_k<<<grid_for(half), T, 0, s>>>(f, g, h, half, scratch, mb, seq);
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k3_sc3_fold_round(const uint64_t* sf, const uint64_t* sg, const uint64_t* sh, uint64_t* df,
                                           uint64_t* dg, uint64_t* dh, size_t src_len, const uint64_t* rp,
                                           uint64_t* scratch, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || sh == nullptr || df == nullptr || dg == nullptr || dh == nullptr ||
        scratch == nullptr || mb == nullptr || rp == nullptr || src_len < 4)
        return -1;
    size_t q = src_len / 4;
    extf r = ext_from_ptr(rp);
    sc3_fold_round_k<<<grid_for(q), T, 0, s>>>(sf, sg, sh, df, dg, dh, q, r, scratch, mb, seq);
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k3_sc3_last(const uint64_t* sf, const uint64_t* sg, const uint64_t* sh, const uint64_t* rp,
                                     uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (sf == nullptr || sg == nullptr || sh == nullptr || mb == nullptr || rp == nullptr) return -1;
    extf r = ext_from_ptr(rp);
    sc3_last_k<<<1, 1, 0, s>>>(sf, sg, sh, r, mb, seq);
    return (int)cudaGetLastError();
}
