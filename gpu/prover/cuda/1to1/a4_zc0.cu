// A4 zero-check round 0: the requant row source `ReqAt` for the K3
// stacked round-0 templates. == committed_requant::zc_rows + slot_fg (H27).
#include <cuda_runtime.h>
#include <cstdint>
#include "k3.cuh"

// Must match `ZcCtxC` in src/gpu1to1/a4_ffi.rs (repr(C)).
struct A4ZcCtx {
    const uint64_t* const* cols;  // device table of n_cols column pointers
    const extf* eq;               // eq(tau, i), n
    const uint64_t* d;            // d_int[row] as u64, rows
    uint64_t ncv;
    uint64_t nu[10][EXT_D];
    int32_t sgn_q_col, sgn_r_col, tie_col, q_col, pt_col, wt_col;
    uint32_t g_base[3];           // q, m, t
    uint32_t g_n[3];
    uint32_t g_w[3][8];
};

struct ReqAt {
    A4ZcCtx c;
    __device__ uint64_t rec(int g, size_t i) const {
        uint64_t acc = 0;
        uint32_t sh = 0;
        for (uint32_t j = 0; j < c.g_n[g]; ++j) {
            acc = gl_add(acc, gl_mul(1ULL << sh, c.cols[c.g_base[g] + j][i]));
            sh += c.g_w[g][j];
        }
        return acc;
    }
    __device__ extf nu(int k) const { return ext_from_ptr(c.nu[k]); }
    __device__ k3::Row<8> operator()(size_t i) const {
        k3::Row<8> r;
        uint64_t m = rec(1, i), mq = rec(0, i), t = rec(2, i);
        uint64_t sq = c.cols[c.sgn_q_col][i], sr = c.cols[c.sgn_r_col][i];
        uint64_t ti = c.cols[c.tie_col][i];
        uint64_t iz = gl_sub(1, c.cols[c.pt_col][i]);
        uint64_t dr = c.d[i >> c.ncv];
        uint64_t d_at = dr >= GL_P ? dr - GL_P : dr;
        r.w = c.eq[i];
        r.fg[0][0] = ext_from_base(c.cols[c.q_col][i]);
        r.fg[0][1] = ext_neg(ext_scale_base(nu(1), d_at));
        r.fg[1][0] = ext_from_base(sr);
        r.fg[1][1] = ext_add(ext_scale_base(nu(1), gl_add(m, m)), ext_scale_base(nu(4), gl_sub(sr, 1)));
        r.fg[2][0] = ext_from_base(sq);
        r.fg[2][1] = ext_add(ext_scale_base(nu(2), gl_add(mq, mq)), ext_scale_base(nu(3), gl_sub(sq, 1)));
        r.fg[3][0] = ext_from_base(t);
        r.fg[3][1] = ext_neg(ext_scale_base(nu(6), ti));
        r.fg[4][0] = ext_from_base(iz);
        r.fg[4][1] = ext_sub(ext_scale_base(nu(7), t), ext_scale_base(nu(8), mq));
        r.fg[5][0] = ext_from_base(c.cols[c.wt_col][i]);
        r.fg[5][1] = ext_scale_base(nu(9), gl_sub(sq, sr));
        for (int j = 6; j < 8; ++j) { r.fg[j][0] = ext_zero(); r.fg[j][1] = ext_zero(); }
        return r;
    }
};

extern "C" int zkml_1to1_a4_zc0_msg(const void* ctx, size_t n, uint32_t live_mask, uint64_t* d_scratch,
                                    uint64_t* d_msg8, cudaStream_t s) {
    (void)cudaGetLastError();
    ReqAt at{*(const A4ZcCtx*)ctx};
    return k3::stacked_round0_msg<8, ReqAt>(s, at, n, live_mask, d_scratch, d_msg8);
}

// r: EXT_D limbs of the round-0 challenge (a host pointer).
extern "C" int zkml_1to1_a4_zc0_fold(const void* ctx, size_t n, uint32_t live_mask, const uint64_t* r,
                                     uint64_t* d_out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (r == nullptr) return -1;
    ReqAt at{*(const A4ZcCtx*)ctx};
    return k3::stacked_round0_fold<8, ReqAt>(s, at, n, live_mask, ext_from_ptr(r), (extf*)d_out);
}
