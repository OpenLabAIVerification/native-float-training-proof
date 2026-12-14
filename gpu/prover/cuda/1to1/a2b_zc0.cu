// A2b zero-check round 0: the row source of `zc_rows`
// (`src/committed_cast_lean.rs`) for the K3 stacked engine, S = 2.
#include <cuda_runtime.h>
#include <cstddef>
#include "k3.cuh"

// Same layout as `CastAtC` in `src/gpu1to1/a2b/zc.rs`.
struct CastAt {
    const uint64_t* lw;
    const uint64_t* la;
    const uint64_t* lq;
    const uint64_t* ul[4];
    uint32_t ush[4];
    int32_t nu;
    int32_t pad0;
    const extf* eq;
    const uint8_t* mask;  // null: all ones
    int32_t scaled;
    int32_t pad1;
    uint64_t hbc[EXT_D];

    __device__ k3::Row<2> operator()(size_t i) const {
        k3::Row<2> r;
        r.w = (mask != nullptr && mask[i] == 0) ? ext_zero() : eq[i];
        extf q = ext_from_base(lq[i]);
        extf one = ext_one();
        extf f0 = scaled ? q : one;
        extf hb = scaled ? ext_from_ptr(hbc) : q;
        uint64_t u = 0;
        for (int j = 0; j < nu; ++j) u = gl_add(u, gl_mul(1ULL << ush[j], ul[j][i]));
        r.fg[0][0] = f0;
        r.fg[0][1] = ext_from_base(gl_sub(lw[i], la[i]));
        r.fg[1][0] = ext_sub(ext_from_base(u), hb);
        r.fg[1][1] = one;
        return r;
    }
};

static_assert(sizeof(CastAt) == 104 + 8 * EXT_D, "CastAt size");
static_assert(offsetof(CastAt, ush) == 56 && offsetof(CastAt, nu) == 72, "CastAt ush, nu");
static_assert(offsetof(CastAt, eq) == 80 && offsetof(CastAt, scaled) == 96, "CastAt eq, scaled");
static_assert(offsetof(CastAt, hbc) == 104, "CastAt hbc");

static int a2b_ctx_ok(const CastAt* at) {
    return at != nullptr && at->nu >= 1 && at->nu <= 4 && at->eq != nullptr;
}

// `ctx` is a host pointer to a CastAt with device pointers (Round0.msg).
extern "C" int zkml_1to1_a2b_zc0_msg(const void* ctx, size_t n, uint32_t live_mask, uint64_t* d_scratch,
                                     uint64_t* d_msg8, void* s) {
    (void)cudaGetLastError();
    const CastAt* at = (const CastAt*)ctx;
    if (!a2b_ctx_ok(at)) return -1;
    return k3::stacked_round0_msg<2, CastAt>((cudaStream_t)s, *at, n, live_mask, d_scratch, d_msg8);
}

// Round0.fold: out[x][j][k], x in {w, f_j, g_j}, each slot n/2 long.
// r: EXT_D limbs of the round-0 challenge (a host pointer).
extern "C" int zkml_1to1_a2b_zc0_fold(const void* ctx, size_t n, uint32_t live_mask, const uint64_t* r,
                                      uint64_t* d_out, void* s) {
    (void)cudaGetLastError();
    const CastAt* at = (const CastAt*)ctx;
    if (!a2b_ctx_ok(at) || r == nullptr) return -1;
    return k3::stacked_round0_fold<2, CastAt>((cudaStream_t)s, *at, n, live_mask, ext_from_ptr(r), (extf*)d_out);
}

extern "C" int zkml_1to1_a2b_zc0_ctx_bytes(void) { return (int)sizeof(CastAt); }
