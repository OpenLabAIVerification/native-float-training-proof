// A1C zero-check round-0 row source: the slot_fg
// formulas of the wide-exp zero-check, read element by element for k3's
// stacked_round0_msg / stacked_round0_fold.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "k3.cuh"

// Mirrors a1c_ffi::ZcCtx field for field (checked by zkml_1to1_a1c_zc_ctx_layout).
struct A1cZcCtx {
    const uint64_t* col[7];  // lo, hi, t0, zm, hinv, e (not read), att
    const uint64_t* mm;
    const uint64_t* eq;      // n extf, EXT_D limbs each
    uint64_t nu1[EXT_D], nu2[EXT_D], nu3[EXT_D], nu4[EXT_D];
    uint64_t ls;             // 2^live_bits, canonical
};

namespace {
struct WexpAt {
    const uint64_t *lo, *hi, *t0, *zm, *hinv, *att, *mm;
    const extf* eq;
    extf nu1, nu2, nu3, nu4;
    uint64_t ls;

    __device__ k3::Row<4> operator()(size_t i) const {
        uint64_t h = hi[i], z = zm[i], a = att[i], m = mm[i];
        uint64_t u = gl_add(lo[i], gl_mul(ls, h));
        k3::Row<4> r;
        r.w = eq[i];
        r.fg[0][0] = ext_add(ext_from_base(z), ext_scale_base(nu1, hinv[i]));
        r.fg[0][1] = ext_from_base(gl_add(h, m));
        r.fg[1][0] = ext_from_base(a);
        r.fg[1][1] = ext_add(ext_from_base(gl_sub(a, 1)), ext_add(ext_scale_base(nu2, m), ext_scale_base(nu3, u)));
        r.fg[2][0] = ext_sub(ext_zero(), ext_scale_base(nu4, z));
        r.fg[2][1] = ext_from_base(t0[i]);
        r.fg[3][0] = ext_zero();
        r.fg[3][1] = ext_zero();
        return r;
    }
};

__host__ WexpAt make_at(const A1cZcCtx& c) {
    WexpAt at;
    at.lo = c.col[0]; at.hi = c.col[1]; at.t0 = c.col[2]; at.zm = c.col[3]; at.hinv = c.col[4];
    at.att = c.col[6]; at.mm = c.mm; at.eq = (const extf*)c.eq;
    at.nu1 = ext_from_ptr(c.nu1); at.nu2 = ext_from_ptr(c.nu2);
    at.nu3 = ext_from_ptr(c.nu3); at.nu4 = ext_from_ptr(c.nu4);
    at.ls = c.ls;
    return at;
}

bool ctx_ok(const A1cZcCtx* c) {
    if (c == nullptr || c->mm == nullptr || c->eq == nullptr) return false;
    for (int k = 0; k < 7; ++k)
        if (k != 5 && c->col[k] == nullptr) return false;
    return true;
}
}  // namespace

extern "C" int zkml_1to1_a1c_zc0_msg(const void* ctx, size_t n, uint32_t live_mask, uint64_t* d_scratch,
                                     uint64_t* d_msg8, cudaStream_t s) {
    (void)cudaGetLastError();
    const A1cZcCtx* c = (const A1cZcCtx*)ctx;
    if (!ctx_ok(c) || d_msg8 == nullptr || n < 2) return -1;
    return k3::stacked_round0_msg<4, WexpAt>(s, make_at(*c), n, live_mask, d_scratch, d_msg8);
}

// r: EXT_D limbs of the round-0 challenge (a host pointer).
extern "C" int zkml_1to1_a1c_zc0_fold(const void* ctx, size_t n, uint32_t live_mask, const uint64_t* r,
                                      uint64_t* d_out, cudaStream_t s) {
    (void)cudaGetLastError();
    const A1cZcCtx* c = (const A1cZcCtx*)ctx;
    if (!ctx_ok(c) || d_out == nullptr || n < 2 || r == nullptr) return -1;
    return k3::stacked_round0_fold<4, WexpAt>(s, make_at(*c), n, live_mask, ext_from_ptr(r), (extf*)d_out);
}

// k3 scratch for the message entry.
extern "C" size_t zkml_1to1_a1c_zc0_scratch_bytes(size_t n) { return k3::scratch_bytes(n); }

// sizeof(A1cZcCtx); off[0..8] = offsets of col, mm, eq, nu1, nu2, nu3, nu4, ls.
extern "C" size_t zkml_1to1_a1c_zc_ctx_layout(size_t* off) {
    if (off != nullptr) {
        off[0] = offsetof(A1cZcCtx, col); off[1] = offsetof(A1cZcCtx, mm); off[2] = offsetof(A1cZcCtx, eq);
        off[3] = offsetof(A1cZcCtx, nu1); off[4] = offsetof(A1cZcCtx, nu2); off[5] = offsetof(A1cZcCtx, nu3);
        off[6] = offsetof(A1cZcCtx, nu4); off[7] = offsetof(A1cZcCtx, ls);
    }
    return sizeof(A1cZcCtx);
}
