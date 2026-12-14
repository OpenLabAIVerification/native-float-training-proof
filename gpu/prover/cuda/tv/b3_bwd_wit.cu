// Training verification, Stage B.3 (spec TV_STAGE_B3_E4M3_BWD_SPEC.md v2.6
// and v2.7): device-resident integer witness kernels of the E4M3 backward.
// Author: Deepak Buddha
//
// GPU twin of the integer parts of zkml-reduction/src/tv/bwd_e4m3_ref.rs
// (gemm_i32 + bound, the N1b leg and the SwiGLU VJP, drms_op Step A and
// Step B, rope_vjp, the head CE division and dlogits, the H6 token scatter,
// and NormGroup::sum_q). The casts and the block normalizers stay in
// bwd_cast_b3.cu and bwd_norm_b3.cu.
//
// 1. zkml_tv_b3_int_gemm_dev: C[z][i, j] = sum_k A[z](i, k) B[z / b_div](k, j)
//    on the int32 operands m0(code) tile_mul of the casts (|x| < 2^24), with
//    exact 128-bit accumulation; |C| >= 2^62 writes 0 and refuses the unit.
//    trans_a = 0: A stored m x k, 1: k x m; trans_b = 0: B stored n x k (the
//    scaled_t form), 1: k x n. k < 2^17 (split-K above).
// 2. zkml_tv_b3_swiglu_vjp_dev: mode 0, the N1b leg n = gh up with UpRange
//    -2^39 <= up < 2^39 and u_lo = (up + 2^39) mod 2^24; mode 1, ga = gs
//    silu' and gb = gh silu.
// 3. zkml_tv_b3_rmsnorm_vjp_dev: per row dot = sum g x_op, Step A d1 =
//    RNE(dot / 2^(log2 d + op_frac)) with |d1| <= 2^24 - 2, Step B coef2 =
//    RNE(u d1 / 2^op_frac) with |coef2| <= 2^(48 - op_frac), then n = u g -
//    coef2 x_op. zkml_tv_b3_leg_sum_dev: the group sum of up to 3 legs (the
//    residual add of N4+N5 and N15+N16).
// 4. zkml_tv_b3_rope_vjp_dev: out = g[j] cos[t, j] + g[p] sin[t, p], p the
//    pair of j (adjacent j ^ 1 or half (j + dh/2) mod dh).
// 5. zkml_tv_b3_ce_head_dev: per row D = sum e (optional TabExp e = Tab[idx]
//    by a full scan of the public table), p = floor((2^24 e + floor(D/2)) /
//    D) by constant-flow long division, dl = mant (p - [c = t] 2^24) on a
//    kept row and 0 else (row S-1 is never kept), the H1 trace columns.
//    zkml_tv_b3_scatter_tok_dev: out[t, c] = sum over p with tokens[p] = t of
//    sc[c, p] (public token ids, ruling 2(a)).
// 6. zkml_tv_b3_wit_scrub_dev, zkml_tv_b3_wit_scrub_check_dev: R-SC3.
// 7. zkml_tv_b3_i64_to_gl_dev: a signed word |v| < 2^62 to its canonical
//    Goldilocks word (v < 0 ? v + p : v); zkml_tv_b3_gl_to_i64_dev: the
//    centered lift back (w > (p - 1) / 2 ? w - p : w) with |v| <= lim.
//    zkml_tv_b3_i64_to_gl_order_dev: the same word of row-major [m, n] cell
//    (i, j) to a public order: 0 (i << log_n) | j, 1 (j << log_m) | i, 2
//    ((i >> dh) << (log_n + dh)) | (j << dh) | (i mod 2^dh), the BR14 wgrad
//    orders RowMajor, Transposed and HeadGrouped { dh_bits }.
//
// Entry points are enqueue-only on 1 stream (no host sync, no allocation).
// Each returns a pending CUDA error first, then -1 (null), -2 (shape), else 0
// or the launch error. *d_n_bad gains 1 per refused unit and *d_or_bad the
// reason bits; a witness is usable only at 0. Counters are never zeroed in a
// launch (zkml_tv_b3_wit_reset_dev).
//
// Constant flow: secret words never reach a branch, a guard predicate, an
// address, MUFU or local memory, and no FP instruction runs.
//
// Library: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -cubin b3_bwd_wit.cu
// Harness: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -DTV_B3_BWD_WIT_MAIN
//          b3_bwd_wit.cu -o b3_bwd_wit (1 command)
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin b3_bwd_wit.cubin
//   --sig 'tv_b3w_gemm_k:ptr=0x210,0x218,0x220'
//   --sig 'tv_b3w_swiglu_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240,0x248,0x250'
//   --sig 'tv_b3w_vjp_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240'
//   --sig 'tv_b3w_legsum_k:ptr=0x210,0x218,0x220,0x228'
//   --sig 'tv_b3w_rope_k:ptr=0x210,0x218'
//   --sig 'tv_b3w_ce_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240'
//   --sig 'tv_b3w_scatter_k:ptr=0x210,0x218'
//   --sig 'tv_b3w_scrub:ptr=0x210'
//   --sig 'tv_b3w_i64gl_k:ptr=0x210,0x218'
//   --sig 'tv_b3w_i64gl_order_k:ptr=0x210,0x218'
//   --sig 'tv_b3w_gli64_k:ptr=0x210,0x218'

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef TV_B3_BWD_WIT_MUTANT
#define TV_B3_BWD_WIT_MUTANT 0
#endif
#if TV_B3_BWD_WIT_MUTANT != 0 && !defined(TV_B3_BWD_WIT_MAIN)
#error "TV_B3_BWD_WIT_MUTANT is harness-only"
#endif

extern "C" {
// One batched exact GEMM; strides in elements.
typedef struct TvB3IntGemm {
    long long m;
    long long n;
    long long k;
    long long batch;
    long long lda;
    long long ldb;
    long long ldc;
    long long sa;
    long long sb;
    long long sc;
    int32_t trans_a;
    int32_t trans_b;
    int32_t b_div;
    int32_t pad;
} TvB3IntGemm;
}

namespace tv_b3w {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

constexpr int TPB = 256, WPB = TPB / 32;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr long long MAX_EL = 1ll << 31;
constexpr long long K_LIM = 1ll << 17;
constexpr u64 OP_LIM = 1ull << 24;          // |A|, |B| < 2^24
constexpr u64 N_LIM = 1ull << 62;           // |C| < 2^62
constexpr u64 Q_LIM = 1ull << 24;           // |q| of a normalizer output
constexpr u64 E4M3_TOP = 229376;            // 448 on the 2^-9 grid
constexpr u64 SILU_P_LIM = 1ull << 10;
constexpr u64 QCAP_A = (1ull << 24) - 2;
constexpr i64 UP_HALF = 1ll << 39;
constexpr u64 ROPE_LIM = 1ull << 16;
constexpr u64 E_MAX = 1ull << 16;
constexpr u64 P_ONE = 1ull << 24;
constexpr u64 GL_P = 0xFFFFFFFF00000001ull;  // Goldilocks 2^64 - 2^32 + 1
constexpr u64 GL_HALF = GL_P >> 1;            // (p - 1) / 2
constexpr int GEMM_BM = 64, GEMM_BN = 64, GEMM_BK = 16, FOLD_TILES = 256;

// Reason bits (*d_or_bad).
constexpr u32 RB_OVF = 1u;     // |C| or |n| out of its window [Width]
constexpr u32 RB_DOM = 2u;     // an input word out of its domain
constexpr u32 RB_UPR = 4u;     // up outside [-2^39, 2^39) [UpRange]
constexpr u32 RB_QCAP = 8u;    // |d1| > 2^24 - 2 [NormQcapRange]
constexpr u32 RB_COEF = 16u;   // |coef2| > 2^(48 - op_frac) [CoefQcapRange]
constexpr u32 RB_DEN = 32u;    // D = 0 or D > V 2^16 [ce denominator]
constexpr u32 RB_EXP = 64u;    // e > 2^16 or a table index >= T
constexpr u32 RB_QUOT = 128u;  // p > 2^24 [quotient above 2^24]
constexpr u32 RB_TOK = 256u;   // a token id >= V
constexpr u32 RB_SCRUB = 512u; // a scrubbed word reads nonzero

#define DV __device__ __forceinline__

// ---- Constant-flow integer primitives

// Opaque to the optimizer, so 0/1 flags stay integer math (no ISETP or @P).
DV u64 opq(u64 x) {
    asm volatile("" : "+l"(x));
    return x;
}
DV u64 msk(u64 c) { return opq(0ull - (c & 1ull)); }
DV u64 sel(u64 c, u64 a, u64 b) {
    const u64 m = msk(c);
    return (a & m) | (b & ~m);
}
DV u64 lt(u64 a, u64 b) { return opq(((~a & b) | (~(a ^ b) & (a - b))) >> 63); }
DV u64 nz(u64 x) { return opq((x | (0ull - x)) >> 63); }
DV u64 eqz(u64 x) { return 1ull ^ nz(x); }
DV u64 eq(u64 a, u64 b) { return eqz(a ^ b); }
// |x| <= cap (cap < 2^62).
DV u64 abs_le(i64 x, u64 cap) { return lt((u64)x + cap, cap + cap + 1ull); }
// Signed RNE(n / 2^sh), ties to even; sh in [1, 62] is public.
DV i64 rne_shr(i64 n, int sh) {
    const i64 fl = n >> sh;
    const u64 rem = (u64)n & ((1ull << sh) - 1ull);
    const u64 half = 1ull << (sh - 1);
    const u64 up = lt(half, rem) | (eq(rem, half) & ((u64)fl & 1ull));
    return fl + (i64)up;
}
// floor(n / d) for d >= 1, n < 2^26 d and d < 2^37: 26 fixed steps.
DV u64 cdiv26(u64 n, u64 d) {
    u64 q = 0;
#pragma unroll
    for (int i = 25; i >= 0; --i) {
        const u64 t = d << i;
        const u64 ok = 1ull ^ lt(n, t);
        n -= t & msk(ok);
        q |= ok << i;
    }
    return q;
}

DV u64 shx(u64 v, int m) {
    const u32 lo = __shfl_xor_sync(FULL, (u32)v, m), hi = __shfl_xor_sync(FULL, (u32)(v >> 32), m);
    return ((u64)hi << 32) | lo;
}
DV u64 wadd(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += shx(v, m);
    return v;
}
// s_red: WPB words of kernel-scope shared memory. A function-scope __shared__
// joins a pool common to every --device-c unit and overflows at device link.

// Block sum of 1 word per thread, returned to every thread (wraps mod 2^64).
DV u64 block_sum(u64 v, u64* s_red) {
    v = wadd(v);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (lane == 0) s_red[wp] = v;
    __syncthreads();
    u64 t = 0;
#pragma unroll
    for (int k = 0; k < WPB; ++k) t += s_red[k];
    __syncthreads();
    return t;
}

// 1 atomic pair per block: the refused-unit count and the reason bits.
DV void block_flush(u32 cnt, u32 why, unsigned long long* n_bad, u32* or_bad, u64* s_red) {
    cnt = __reduce_add_sync(FULL, cnt);
    why = __reduce_or_sync(FULL, why);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (lane == 0) s_red[wp] = ((u64)why << 32) | cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 c = 0, y = 0;
#pragma unroll
        for (int k = 0; k < WPB; ++k) {
            c += (u32)s_red[k];
            y |= (u32)(s_red[k] >> 32);
        }
        atomicAdd(n_bad, (unsigned long long)c);
        atomicOr(or_bad, y);
    }
}
DV u32 why_of(u64 bad, u32 bit) { return (u32)msk(bad) & bit; }

// ---- 1. Exact integer GEMM

struct GArgs {
    const int32_t* a;  // 0x210
    const int32_t* b;  // 0x218
    int64_t* c;        // 0x220
    unsigned long long* n_bad;
    u32* or_bad;
    TvB3IntGemm g;
    int32_t b_shift;  // log2 b_div: no runtime integer division on device
};

// An operand word clamped to 0 outside |x| < 2^24; *bad gains the miss.
DV int32_t op_in(int32_t x, u64& bad) {
    const u64 b = 1ull ^ lt((u64)(i64)x + (OP_LIM - 1ull), OP_LIM + OP_LIM - 1ull);
    bad |= b;
    return (int32_t)(u32)sel(b, 0ull, (u64)(u32)x);
}

__global__ void __launch_bounds__(TPB) tv_b3w_gemm_k(const __grid_constant__ GArgs a) {
    __shared__ u64 s_red[WPB];
    __shared__ int32_t As[GEMM_BK][GEMM_BM];
    __shared__ int32_t Bs[GEMM_BK][GEMM_BN];
    const TvB3IntGemm& g = a.g;
    const long long z = blockIdx.z;
    const long long i0 = (long long)blockIdx.y * GEMM_BM, j0 = (long long)blockIdx.x * GEMM_BN;
    const int32_t* A = a.a + z * g.sa;
    const int32_t* B = a.b + (z >> a.b_shift) * g.sb;
    int64_t* C = a.c + z * g.sc;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    i64 acc[4][4];
    u64 lo[4][4], hi[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc[r][q] = 0;
            lo[r][q] = 0;
            hi[r][q] = 0;
        }
    u64 bad_in = 0;
    const long long n_tiles = (g.k + GEMM_BK - 1) / GEMM_BK;
    for (long long kt = 0; kt < n_tiles; ++kt) {
        const long long k0 = kt * GEMM_BK;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = tid + TPB * q;
            int ii, kk;
            if (g.trans_a) {
                ii = idx & (GEMM_BM - 1);
                kk = idx >> 6;
            } else {
                ii = idx >> 4;
                kk = idx & (GEMM_BK - 1);
            }
            const long long gi = i0 + ii, gk = k0 + kk;
            int32_t v = 0;
            if (gi < g.m && gk < g.k) v = g.trans_a ? A[gk * g.lda + gi] : A[gi * g.lda + gk];
            As[kk][ii] = op_in(v, bad_in);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = tid + TPB * q;
            int jj, kk;
            if (g.trans_b) {
                jj = idx & (GEMM_BN - 1);
                kk = idx >> 6;
            } else {
                jj = idx >> 4;
                kk = idx & (GEMM_BK - 1);
            }
            const long long gj = j0 + jj, gk = k0 + kk;
            int32_t v = 0;
            if (gj < g.n && gk < g.k) v = g.trans_b ? B[gk * g.ldb + gj] : B[gj * g.ldb + gk];
            Bs[kk][jj] = op_in(v, bad_in);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GEMM_BK; ++kk) {
            i64 av[4], bv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) av[r] = As[kk][ty + 16 * r];
#pragma unroll
            for (int q = 0; q < 4; ++q) bv[q] = Bs[kk][tx + 16 * q];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[r][q] += av[r] * bv[q];
        }
        __syncthreads();
        if ((kt + 1) % FOLD_TILES == 0 || kt + 1 == n_tiles) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const u64 x = (u64)acc[r][q];
                    const u64 l2 = lo[r][q] + x;
                    hi[r][q] += (u64)(acc[r][q] >> 63) + lt(l2, x);
                    lo[r][q] = l2;
                    acc[r][q] = 0;
                }
        }
    }
    u32 cnt = (u32)bad_in, why = why_of(bad_in, RB_DOM);
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const long long gi = i0 + ty + 16 * r, gj = j0 + tx + 16 * q;
            if (gi < g.m && gj < g.n) {
                const u64 l = lo[r][q];
                const u64 fits = eq(hi[r][q], (u64)((i64)l >> 63));
                const u64 ok = fits & lt(l + (N_LIM - 1ull), N_LIM + N_LIM - 1ull);
                C[gi * g.ldc + gj] = (int64_t)sel(ok, l, 0ull);
                cnt += (u32)(1ull ^ ok);
                why |= why_of(1ull ^ ok, RB_OVF);
            }
        }
    block_flush(cnt, why, a.n_bad, a.or_bad, s_red);
}

// ---- 2. SwiGLU VJP

struct SArgs {
    const int64_t* gh;      // 0x210
    const int64_t* up;      // 0x218
    const int64_t* gs;      // 0x220
    const int64_t* silu;    // 0x228
    const int64_t* silu_p;  // 0x230
    int64_t* n1b;           // 0x238
    uint64_t* up_lo;        // 0x240
    int64_t* ga;            // 0x248
    int64_t* gb;            // 0x250
    unsigned long long* n_bad;
    u32* or_bad;
    long long n;
    int32_t mode;
};

__global__ void __launch_bounds__(TPB) tv_b3w_swiglu_k(const __grid_constant__ SArgs a) {
    __shared__ u64 s_red[WPB];
    u32 cnt = 0, why = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        const i64 gh = a.gh[i];
        const u64 bgh = 1ull ^ abs_le(gh, Q_LIM);
        const i64 ghc = (i64)sel(bgh, 0ull, (u64)gh);
        if (a.mode == 0) {
            const i64 up = a.up[i];
            const u64 sh = (u64)up + (u64)UP_HALF;
            const u64 bup = 1ull ^ lt(sh, 1ull << 40);
            const i64 upc = (i64)sel(bup, 0ull, (u64)up);
            const i64 lo = ghc * upc;
            const i64 hi = __mul64hi((long long)ghc, (long long)upc);
            const u64 bov = 1ull ^ eq((u64)hi, (u64)(lo >> 63));
            a.n1b[i] = lo;
            a.up_lo[i] = sh & (P_ONE - 1ull);
            const u64 b = bgh | bup | bov;
            cnt += (u32)b;
            why |= why_of(bgh, RB_DOM) | why_of(bup, RB_UPR) | why_of(bov, RB_OVF);
        } else {
            const i64 gs = a.gs[i], sl = a.silu[i], sp = a.silu_p[i];
            const u64 bgs = 1ull ^ abs_le(gs, Q_LIM);
            const u64 bsl = 1ull ^ abs_le(sl, E4M3_TOP);
            const u64 bsp = 1ull ^ abs_le(sp, SILU_P_LIM);
            const i64 gsc = (i64)sel(bgs, 0ull, (u64)gs);
            const i64 slc = (i64)sel(bsl, 0ull, (u64)sl);
            const i64 spc = (i64)sel(bsp, 0ull, (u64)sp);
            a.ga[i] = gsc * spc;
            a.gb[i] = ghc * slc;
            const u64 b = bgh | bgs | bsl | bsp;
            cnt += (u32)b;
            why |= why_of(b, RB_DOM);
        }
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, s_red);
}

// ---- 3. RMSNorm VJP (Step A, Step B) and the group sum of legs

struct VArgs {
    const int64_t* g;  // 0x210
    const int64_t* x;  // 0x218
    const int64_t* u;  // 0x220
    int64_t* n;        // 0x228
    int64_t* dot;      // 0x230
    int64_t* d1;       // 0x238
    int64_t* coef2;    // 0x240
    unsigned long long* n_bad;
    u32* or_bad;
    long long rows;
    int32_t cols;
    int32_t op_frac;
    int32_t sh_d;
};

// 1 block per row.
__global__ void __launch_bounds__(TPB) tv_b3w_vjp_k(const __grid_constant__ VArgs a) {
    __shared__ u64 s_red[WPB];
    const long long r = blockIdx.x;
    const int64_t* gr = a.g + r * a.cols;
    const int64_t* xr = a.x + r * a.cols;
    u64 bdom = 0;
    i64 part = 0;
    for (int c = threadIdx.x; c < a.cols; c += TPB) {
        const i64 gv = gr[c], xv = xr[c];
        const u64 bg = 1ull ^ abs_le(gv, Q_LIM), bx = 1ull ^ abs_le(xv, E4M3_TOP);
        bdom |= bg | bx;
        part += (i64)sel(bg, 0ull, (u64)gv) * (i64)sel(bx, 0ull, (u64)xv);
    }
    const i64 dot = (i64)block_sum((u64)part, s_red);
    const i64 uv = a.u[r];
    const u64 bu = 1ull ^ lt((u64)uv - 1ull, OP_LIM - 1ull);
    const i64 uc = (i64)sel(bu, 1ull, (u64)uv);
    const i64 d1 = rne_shr(dot, a.sh_d);
    const u64 bq = 1ull ^ abs_le(d1, QCAP_A);
    const i64 d1c = (i64)sel(bq, 0ull, (u64)d1);
    const i64 c2 = rne_shr(uc * d1c, a.op_frac);
    const u64 bc = 1ull ^ abs_le(c2, 1ull << (48 - a.op_frac));
    const i64 c2c = (i64)sel(bc, 0ull, (u64)c2);
    for (int c = threadIdx.x; c < a.cols; c += TPB) {
        const i64 gv = gr[c], xv = xr[c];
        const i64 gc = (i64)sel(1ull ^ abs_le(gv, Q_LIM), 0ull, (u64)gv);
        const i64 xc = (i64)sel(1ull ^ abs_le(xv, E4M3_TOP), 0ull, (u64)xv);
        a.n[r * a.cols + c] = uc * gc - c2c * xc;
    }
    if (threadIdx.x == 0) {
        a.dot[r] = dot;
        a.d1[r] = d1;
        a.coef2[r] = c2;
    }
    const u64 brow = bu | bq | bc;
    u32 cnt = (u32)bdom;
    u32 why = why_of(bdom, RB_DOM);
    if (threadIdx.x == 0) {
        cnt += (u32)brow;
        why |= why_of(bu, RB_DOM) | why_of(bq, RB_QCAP) | why_of(bc, RB_COEF);
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, s_red);
}

struct LArgs {
    const int64_t* qa;  // 0x210
    const int64_t* qb;  // 0x218
    const int64_t* qc;  // 0x220
    int64_t* out;       // 0x228
    unsigned long long* n_bad;
    u32* or_bad;
    long long n;
    int32_t legs;
};

__global__ void __launch_bounds__(TPB) tv_b3w_legsum_k(const __grid_constant__ LArgs a) {
    __shared__ u64 s_red[WPB];
    u32 cnt = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        const i64 x = a.qa[i];
        const i64 y = a.legs >= 2 ? a.qb[i] : 0;
        const i64 w = a.legs >= 3 ? a.qc[i] : 0;
        const u64 b = (1ull ^ abs_le(x, Q_LIM)) | (1ull ^ abs_le(y, Q_LIM)) | (1ull ^ abs_le(w, Q_LIM));
#if TV_B3_BWD_WIT_MUTANT == 1
        a.out[i - (long long)((u64)i & (u64)x & 1ull)] = x + y + w;  // planted leak
#else
        a.out[i] = x + y + w;
#endif
        cnt += (u32)b;
    }
    block_flush(cnt, (u32)msk(nz(cnt)) & RB_DOM, a.n_bad, a.or_bad, s_red);
}

// ---- 4. RoPE VJP

struct RArgs {
    const int64_t* g;  // 0x210
    int64_t* out;      // 0x218
    const int64_t* cos_t;
    const int64_t* sin_t;
    unsigned long long* n_bad;
    u32* or_bad;
    long long rows;
    long long in_head, in_row, out_head, out_row;
    int32_t dh;
    int32_t pairing;
    int32_t dh_log;
};

__global__ void __launch_bounds__(TPB) tv_b3w_rope_k(const __grid_constant__ RArgs a) {
    __shared__ u64 s_red[WPB];
    const long long z = blockIdx.y;
    const long long n = a.rows * a.dh;
    u32 cnt = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < n; i += (long long)gridDim.x * TPB) {
        const long long t = i >> a.dh_log;
        const int j = (int)(i & (a.dh - 1));
        const int p = a.pairing ? ((j + (a.dh >> 1)) & (a.dh - 1)) : (j ^ 1);
        const int64_t* gz = a.g + z * a.in_head + t * a.in_row;
        const i64 gj = gz[j], gp = gz[p];
        const i64 cj = a.cos_t[t * a.dh + j], sp = a.sin_t[t * a.dh + p];
        const u64 bg = (1ull ^ abs_le(gj, Q_LIM)) | (1ull ^ abs_le(gp, Q_LIM));
        const u64 bt = (1ull ^ abs_le(cj, ROPE_LIM)) | (1ull ^ abs_le(sp, ROPE_LIM));
        const u64 b = bg | bt;
        const i64 gjc = (i64)sel(b, 0ull, (u64)gj), gpc = (i64)sel(b, 0ull, (u64)gp);
        const i64 cjc = (i64)sel(b, 0ull, (u64)cj), spc = (i64)sel(b, 0ull, (u64)sp);
        a.out[z * a.out_head + t * a.out_row + j] = gjc * cjc + gpc * spc;
        cnt += (u32)b;
    }
    block_flush(cnt, (u32)msk(nz(cnt)) & RB_DOM, a.n_bad, a.or_bad, s_red);
}

// ---- 5. Head CE: row sums, the 2^-24 division, dlogits; the token scatter

struct CArgs {
    const uint64_t* e_in;  // 0x210
    const uint32_t* idx;   // 0x218
    uint64_t* e_out;       // 0x220
    uint64_t* p_out;       // 0x228
    int64_t* dl;           // 0x230
    uint64_t* div_e;       // 0x238
    uint64_t* div_d;       // 0x240
    const uint64_t* tab;
    const uint8_t* loss_mask;
    const uint32_t* tokens;
    unsigned long long* n_bad;
    u32* or_bad;
    long long s;
    long long v;
    long long tab_n;
    u64 mant;
};

// 1 block per row; the public table sits in dynamic shared memory.
__global__ void __launch_bounds__(TPB) tv_b3w_ce_k(const __grid_constant__ CArgs a) {
    __shared__ u64 s_red[WPB];
    extern __shared__ u64 s_tab[];
    const long long r = blockIdx.x;
    const int use_tab = a.tab != nullptr;
    // 32-bit counter: the taint model reads a 64-bit CS2R zero as 1 register
    const int tn = (int)a.tab_n;
    if (use_tab) {
        for (int k = threadIdx.x; k < tn; k += TPB) s_tab[k] = a.tab[k];
        __syncthreads();
    }
    u64 bexp = 0, part = 0;
    for (long long c = threadIdx.x; c < a.v; c += TPB) {
        const long long at = r * a.v + c;
        u64 e;
        if (use_tab) {
            const u64 ix = a.idx[at];
            e = 0;
            for (int k = 0; k < tn; ++k) e |= s_tab[k] & msk(eq(ix, (u64)k));
            bexp |= 1ull ^ lt(ix, (u64)tn);
        } else {
            e = a.e_in[at];
        }
        const u64 be = 1ull ^ lt(e, E_MAX + 1ull);
        bexp |= be;
        e = sel(be, 0ull, e);
        if (a.e_out) a.e_out[at] = e;
        part += e;
    }
    const u64 den = block_sum(part, s_red);
    const u64 bden = eqz(den) | lt((u64)a.v * E_MAX, den);
    const u64 dd = sel(bden, 1ull, den);
    const long long rn = r + 1;
    const int kept = rn < a.s && a.loss_mask[rn] == 1;
    const u64 btok = kept ? (1ull ^ lt((u64)a.tokens[rn], (u64)a.v)) : 0ull;
    const long long tgt = (kept && !btok) ? (long long)a.tokens[rn] : -1;
    u64 bquo = 0;
    for (long long c = threadIdx.x; c < a.v; c += TPB) {
        const long long at = r * a.v + c;
        u64 e;
        if (use_tab) {
            const u64 ix = a.idx[at];
            e = 0;
            for (int k = 0; k < tn; ++k) e |= s_tab[k] & msk(eq(ix, (u64)k));
        } else {
            e = a.e_in[at];
        }
        e = sel(1ull ^ lt(e, E_MAX + 1ull), 0ull, e);
        const u64 p = cdiv26((e << 24) + (dd >> 1), dd);
        bquo |= lt(P_ONE, p);
        if (a.p_out) a.p_out[at] = p;
        const i64 one = c == tgt ? (i64)P_ONE : 0;
        a.dl[at] = kept ? (i64)a.mant * ((i64)p - one) : 0;
        if (a.div_e) a.div_e[at] = kept ? e : (u64)(c == 0);
    }
    if (threadIdx.x == 0 && a.div_d) a.div_d[r] = kept ? den : 1ull;
    u32 cnt = (u32)(bexp | bquo);
    u32 why = why_of(bexp, RB_EXP) | why_of(bquo, RB_QUOT);
    if (threadIdx.x == 0) {
        cnt += (u32)(bden | btok);
        why |= why_of(bden, RB_DEN) | why_of(btok, RB_TOK);
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, s_red);
}

struct TArgs {
    const int32_t* sc;  // 0x210
    int64_t* out;       // 0x218
    const uint32_t* tokens;
    unsigned long long* n_bad;
    u32* or_bad;
    long long s;
    long long d;
    long long v;
};

// Thread per token id t of column c = blockIdx.y; the reads of sc are uniform.
__global__ void __launch_bounds__(TPB) tv_b3w_scatter_k(const __grid_constant__ TArgs a) {
    __shared__ u64 s_red[WPB];
    const long long c = blockIdx.y;
    const long long t = (long long)blockIdx.x * TPB + threadIdx.x;
    const int32_t* row = a.sc + c * a.s;
    i64 acc = 0;
    u64 btok = 0;
    for (long long p = 0; p < a.s; ++p) {
        const u64 tk = a.tokens[p];
        btok |= 1ull ^ lt(tk, (u64)a.v);
        acc += (i64)sel(eq(tk, (u64)t), (u64)(i64)row[p], 0ull);
    }
    u64 bov = 0;
    if (t < a.v) {
        bov = 1ull ^ abs_le(acc, N_LIM - 1ull);
        a.out[t * a.d + c] = (i64)sel(bov, 0ull, (u64)acc);
    }
    const u64 bt = btok & (u64)(threadIdx.x == 0 && blockIdx.x == 0);
    block_flush((u32)(bov | bt), why_of(bov, RB_OVF) | why_of(bt, RB_TOK), a.n_bad, a.or_bad, s_red);
}

// ---- 6. Scrub (R-SC3)

__global__ void __launch_bounds__(TPB) tv_b3w_scrub_k(void* buf, size_t bytes) {
    volatile u64* w = (volatile u64*)buf;
    const size_t nw = bytes >> 3;
    const size_t step = (size_t)gridDim.x * TPB;
    for (size_t i = (size_t)blockIdx.x * TPB + threadIdx.x; i < nw; i += step) w[i] = 0ull;
    volatile uint8_t* b = (volatile uint8_t*)buf;
    const size_t tail = (size_t)blockIdx.x * TPB + threadIdx.x;
    if (tail < (bytes & 7)) b[(nw << 3) + tail] = 0;
}

__global__ void __launch_bounds__(TPB) tv_b3w_scrub_chk_k(const void* buf, size_t bytes, unsigned long long* n_bad,
                                                           u32* or_bad) {
    __shared__ u64 s_red[WPB];
    const volatile u64* w = (const volatile u64*)buf;
    const size_t nw = bytes >> 3;
    const size_t step = (size_t)gridDim.x * TPB;
    u32 cnt = 0;
    for (size_t i = (size_t)blockIdx.x * TPB + threadIdx.x; i < nw; i += step) cnt += (u32)nz(w[i]);
    const volatile uint8_t* b = (const volatile uint8_t*)buf;
    const size_t tail = (size_t)blockIdx.x * TPB + threadIdx.x;
    if (tail < (bytes & 7)) cnt += (u32)nz((u64)b[(nw << 3) + tail]);
    block_flush(cnt, (u32)msk(nz(cnt)) & RB_SCRUB, n_bad, or_bad, s_red);
}

// ---- 7. Signed words to and from canonical Goldilocks

struct IArgs {
    const int64_t* in;  // 0x210
    uint64_t* out;      // 0x218
    unsigned long long* n_bad;
    u32* or_bad;
    long long n;
};

// out = v + (p & sign mask): v < 0 wraps to v + p; |v| >= 2^62 writes 0.
__global__ void __launch_bounds__(TPB) tv_b3w_i64gl_k(const __grid_constant__ IArgs a) {
    __shared__ u64 s_red[WPB];
    u32 cnt = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        const i64 v = a.in[i];
        const u64 b = 1ull ^ abs_le(v, N_LIM - 1ull);
#if TV_B3_BWD_WIT_MUTANT == 2
        a.out[i - (long long)((u64)i & ((u64)v >> 63))] = (u64)v + (GL_P & msk((u64)v >> 63));  // planted leak
#else
        a.out[i] = sel(b, 0ull, (u64)v + (GL_P & msk((u64)v >> 63)));
#endif
        cnt += (u32)b;
    }
    block_flush(cnt, (u32)msk(nz(cnt)) & RB_OVF, a.n_bad, a.or_bad, s_red);
}

struct OArgs {
    const int64_t* in;  // 0x210
    uint64_t* out;      // 0x218
    unsigned long long* n_bad;
    u32* or_bad;
    long long n;
    int32_t log_m;
    int32_t log_n;
    int32_t lo_bits;  // 0 RowMajor, log_m Transposed, dh HeadGrouped
};

// As tv_b3w_i64gl_k, cell (i, j) of [m, n] to out[(i_hi << (log_n + lo)) |
// (j << lo) | i_lo] with i_lo the low lo bits of i; the address is public.
__global__ void __launch_bounds__(TPB) tv_b3w_i64gl_order_k(const __grid_constant__ OArgs a) {
    __shared__ u64 s_red[WPB];
    const u64 j_mask = (1ull << a.log_n) - 1ull, lo_mask = (1ull << a.lo_bits) - 1ull;
    u32 cnt = 0;
    for (long long t = (long long)blockIdx.x * TPB + threadIdx.x; t < a.n; t += (long long)gridDim.x * TPB) {
        const u64 i = (u64)t >> a.log_n, j = (u64)t & j_mask;
        const u64 d = ((i >> a.lo_bits) << (a.log_n + a.lo_bits)) | (j << a.lo_bits) | (i & lo_mask);
        const i64 v = a.in[t];
        const u64 b = 1ull ^ abs_le(v, N_LIM - 1ull);
#if TV_B3_BWD_WIT_MUTANT == 3
        a.out[d ^ ((u64)v >> 63)] = sel(b, 0ull, (u64)v + (GL_P & msk((u64)v >> 63)));  // planted leak
#else
        a.out[d] = sel(b, 0ull, (u64)v + (GL_P & msk((u64)v >> 63)));
#endif
        cnt += (u32)b;
    }
    block_flush(cnt, (u32)msk(nz(cnt)) & RB_OVF, a.n_bad, a.or_bad, s_red);
}

struct JArgs {
    const uint64_t* in;  // 0x210
    int64_t* out;        // 0x218
    unsigned long long* n_bad;
    u32* or_bad;
    long long n;
    u64 lim;
};

// out = w - (p & [w > (p - 1) / 2]); a word >= p or |out| > lim writes 0.
__global__ void __launch_bounds__(TPB) tv_b3w_gli64_k(const __grid_constant__ JArgs a) {
    __shared__ u64 s_red[WPB];
    u32 cnt = 0, why = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        const u64 w = a.in[i];
        const u64 bd = 1ull ^ lt(w, GL_P);
        const i64 v = (i64)(w - (GL_P & msk(lt(GL_HALF, w))));
        const u64 bo = 1ull ^ abs_le(v, a.lim);
        const u64 b = bd | bo;
        a.out[i] = (i64)sel(b, 0ull, (u64)v);
        cnt += (u32)b;
        why |= why_of(bd, RB_DOM) | why_of(bo, RB_OVF);
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, s_red);
}

// ---- Host side

inline int blocks_for(long long n) {
    long long b = (n + TPB - 1) / TPB;
    if (b < 1) b = 1;
    if (b > 4096) b = 4096;
    return (int)b;
}
inline int pending() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
}
inline int launched() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : (int)e;
}
inline bool pos_le(long long x, long long lim) { return x >= 1 && x <= lim; }

}  // namespace tv_b3w

extern "C" {

int zkml_tv_b3_wit_reset_dev(unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_n_bad || !d_or_bad) return -1;
    if (cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), stream) != cudaSuccess) return launched();
    if (cudaMemsetAsync(d_or_bad, 0, sizeof(uint32_t), stream) != cudaSuccess) return launched();
    return 0;
}

int zkml_tv_b3_int_gemm_dev(const int32_t* d_a, const int32_t* d_b, int64_t* d_c, const TvB3IntGemm* shape,
                            unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_a || !d_b || !d_c || !shape || !d_n_bad || !d_or_bad) return -1;
    const TvB3IntGemm g = *shape;
    if (!pos_le(g.m, MAX_EL) || !pos_le(g.n, MAX_EL) || !pos_le(g.k, K_LIM - 1) || !pos_le(g.batch, 65535)) return -2;
    if ((g.trans_a | g.trans_b) & ~1 || g.b_div < 1 || (g.b_div & (g.b_div - 1)) || g.batch % g.b_div != 0) return -2;
    if (g.m > 65535ll * GEMM_BM || g.n > 2147483647ll) return -2;
    const long long a_rows = g.trans_a ? g.k : g.m, a_cols = g.trans_a ? g.m : g.k;
    const long long b_rows = g.trans_b ? g.k : g.n, b_cols = g.trans_b ? g.n : g.k;
    if (g.lda < a_cols || g.ldb < b_cols || g.ldc < g.n) return -2;
    if (g.batch > 1 && (g.sa < a_rows * g.lda || g.sc < g.m * g.ldc)) return -2;
    if (g.batch / g.b_div > 1 && g.sb < b_rows * g.ldb) return -2;
    if (g.sa < 0 || g.sb < 0 || g.sc < 0) return -2;
    GArgs a{d_a, d_b, d_c, d_n_bad, d_or_bad, g, __builtin_ctz((unsigned)g.b_div)};
    const dim3 grid((unsigned)((g.n + GEMM_BN - 1) / GEMM_BN), (unsigned)((g.m + GEMM_BM - 1) / GEMM_BM),
                    (unsigned)g.batch);
    tv_b3w_gemm_k<<<grid, TPB, 0, stream>>>(a);
    return launched();
}

int zkml_tv_b3_swiglu_vjp_dev(int mode, const int64_t* d_gh, const int64_t* d_up, const int64_t* d_gs,
                              const int64_t* d_silu, const int64_t* d_silu_p, int64_t* d_n1b, uint64_t* d_up_lo,
                              int64_t* d_ga, int64_t* d_gb, long long n, unsigned long long* d_n_bad,
                              uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_gh || !d_n_bad || !d_or_bad) return -1;
    if (mode == 0 && (!d_up || !d_n1b || !d_up_lo)) return -1;
    if (mode == 1 && (!d_gs || !d_silu || !d_silu_p || !d_ga || !d_gb)) return -1;
    if ((mode & ~1) || !pos_le(n, MAX_EL)) return -2;
    SArgs a{d_gh, d_up, d_gs, d_silu, d_silu_p, d_n1b, d_up_lo, d_ga, d_gb, d_n_bad, d_or_bad, n, mode};
    tv_b3w_swiglu_k<<<blocks_for(n), TPB, 0, stream>>>(a);
    return launched();
}

int zkml_tv_b3_rmsnorm_vjp_dev(const int64_t* d_g, const int64_t* d_x, const int64_t* d_u, long long rows, int cols,
                               int op_frac, int64_t* d_n, int64_t* d_dot, int64_t* d_d1, int64_t* d_coef2,
                               unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_g || !d_x || !d_u || !d_n || !d_dot || !d_d1 || !d_coef2 || !d_n_bad || !d_or_bad) return -1;
    if (!pos_le(rows, 1ll << 24) || cols < 1 || cols > 4096 || (cols & (cols - 1))) return -2;
    if (op_frac < 5 || op_frac > 16) return -2;
    const int sh_d = __builtin_ctz((unsigned)cols) + op_frac;
    if (sh_d < 1 || sh_d > 24) return -2;
    VArgs a{d_g, d_x, d_u, d_n, d_dot, d_d1, d_coef2, d_n_bad, d_or_bad, rows, cols, op_frac, sh_d};
    tv_b3w_vjp_k<<<(unsigned)rows, TPB, 0, stream>>>(a);
    return launched();
}

int zkml_tv_b3_leg_sum_dev(int legs, const int64_t* d_qa, const int64_t* d_qb, const int64_t* d_qc, int64_t* d_out,
                           long long n, unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_qa || !d_out || !d_n_bad || !d_or_bad || (legs >= 2 && !d_qb) || (legs >= 3 && !d_qc)) return -1;
    if (legs < 1 || legs > 3 || !pos_le(n, MAX_EL)) return -2;
    LArgs a{d_qa, d_qb, d_qc, d_out, d_n_bad, d_or_bad, n, legs};
    tv_b3w_legsum_k<<<blocks_for(n), TPB, 0, stream>>>(a);
    return launched();
}

int zkml_tv_b3_rope_vjp_dev(const int64_t* d_g, const int64_t* d_cos, const int64_t* d_sin, long long rows, int dh,
                            int heads, int pairing, long long in_head, long long in_row, long long out_head,
                            long long out_row, int64_t* d_out, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                            cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_g || !d_cos || !d_sin || !d_out || !d_n_bad || !d_or_bad) return -1;
    if (!pos_le(rows, 1ll << 24) || dh < 2 || dh > 1024 || (dh & (dh - 1)) || heads < 1 || heads > 65535) return -2;
    if (pairing & ~1 || in_row < dh || out_row < dh || in_head < 0 || out_head < 0) return -2;
    if (heads > 1 && (in_head < 1 || out_head < 1)) return -2;
    RArgs a{d_g,     d_out,  d_cos,    d_sin,   d_n_bad, d_or_bad, rows, in_head, in_row, out_head,
            out_row, dh,     pairing,  __builtin_ctz((unsigned)dh)};
    const dim3 grid((unsigned)blocks_for(rows * dh), (unsigned)heads);
    tv_b3w_rope_k<<<grid, TPB, 0, stream>>>(a);
    return launched();
}

// TabExp mode: d_tab (public, tab_n <= 4096 words) and d_idx set, d_e_in null,
// d_e_out required. Direct mode: d_e_in set, d_tab and d_idx null.
int zkml_tv_b3_ce_head_dev(const uint64_t* d_e_in, const uint64_t* d_tab, long long tab_n, const uint32_t* d_idx,
                           const uint8_t* d_loss_mask, const uint32_t* d_tokens, long long s, long long v,
                           uint64_t mant, int64_t* d_dl, uint64_t* d_p, uint64_t* d_e_out, uint64_t* d_div_e,
                           uint64_t* d_div_d, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                           cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_loss_mask || !d_tokens || !d_dl || !d_n_bad || !d_or_bad) return -1;
    const int use_tab = d_tab != nullptr;
    if (use_tab ? (!d_idx || !d_e_out || d_e_in) : (!d_e_in || d_idx)) return -1;
    if (!pos_le(s, 1ll << 24) || !pos_le(v, 1ll << 16) || mant >= (1ull << 24)) return -2;
    if (use_tab && !pos_le(tab_n, 4096)) return -2;
    CArgs a{d_e_in, d_idx, d_e_out, d_p, d_dl, d_div_e, d_div_d, d_tab, d_loss_mask, d_tokens,
            d_n_bad, d_or_bad, s, v, use_tab ? tab_n : 0, mant};
    const size_t smem = use_tab ? (size_t)tab_n * sizeof(uint64_t) : 0;
    tv_b3w_ce_k<<<(unsigned)s, TPB, smem, stream>>>(a);
    return launched();
}

int zkml_tv_b3_scatter_tok_dev(const int32_t* d_sc, const uint32_t* d_tokens, long long s, long long d, long long v,
                               int64_t* d_out, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                               cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_sc || !d_tokens || !d_out || !d_n_bad || !d_or_bad) return -1;
    if (!pos_le(s, 1ll << 17) || !pos_le(d, 65535) || !pos_le(v, 1ll << 24)) return -2;
    TArgs a{d_sc, d_out, d_tokens, d_n_bad, d_or_bad, s, d, v};
    const dim3 grid((unsigned)((v + TPB - 1) / TPB), (unsigned)d);
    tv_b3w_scatter_k<<<grid, TPB, 0, stream>>>(a);
    return launched();
}

int zkml_tv_b3_wit_scrub_dev(void* d_buf, size_t bytes, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_buf) return -1;
    if (bytes == 0) return 0;
    if (((uintptr_t)d_buf & 7u) != 0) return -2;
    tv_b3w_scrub_k<<<blocks_for((long long)(bytes >> 3) + 1), TPB, 0, stream>>>(d_buf, bytes);
    return launched();
}

int zkml_tv_b3_wit_scrub_check_dev(const void* d_buf, size_t bytes, unsigned long long* d_n_bad,
                                   uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_buf || !d_n_bad || !d_or_bad) return -1;
    if (bytes == 0) return 0;
    if (((uintptr_t)d_buf & 7u) != 0) return -2;
    tv_b3w_scrub_chk_k<<<blocks_for((long long)(bytes >> 3) + 1), TPB, 0, stream>>>(d_buf, bytes, d_n_bad, d_or_bad);
    return launched();
}

// d_out may equal d_in; no other overlap.
int zkml_tv_b3_i64_to_gl_dev(const int64_t* d_in, uint64_t* d_out, long long n, unsigned long long* d_n_bad,
                             uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_in || !d_out || !d_n_bad || !d_or_bad) return -1;
    if (!pos_le(n, MAX_EL)) return -2;
    IArgs a{d_in, d_out, d_n_bad, d_or_bad, n};
    tv_b3w_i64gl_k<<<blocks_for(n), TPB, 0, stream>>>(a);
    return launched();
}

// d_in is row-major [2^log_m, 2^log_n]; order_kind 0, 1 or 2 (header item
// 7); dh_bits in [1, log_m - 1] on kind 2, else 0. No overlap of d_out, d_in.
int zkml_tv_b3_i64_to_gl_order_dev(const int64_t* d_in, uint64_t* d_out, int log_m, int log_n, int order_kind,
                                   int dh_bits, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                                   cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_in || !d_out || !d_n_bad || !d_or_bad) return -1;
    if (log_m < 0 || log_n < 0 || log_m + log_n > 31) return -2;
    int lo = 0;
    if (order_kind == 0 || order_kind == 1) {
        if (dh_bits != 0) return -2;
        lo = order_kind == 1 ? log_m : 0;
    } else if (order_kind == 2) {
        if (dh_bits < 1 || dh_bits >= log_m) return -2;
        lo = dh_bits;
    } else {
        return -2;
    }
    const long long n = 1ll << (log_m + log_n);
    const uintptr_t pi = (uintptr_t)d_in, po = (uintptr_t)d_out, nb = (uintptr_t)n * sizeof(uint64_t);
    if (pi < po + nb && po < pi + nb) return -2;
    OArgs a{d_in, d_out, d_n_bad, d_or_bad, n, log_m, log_n, lo};
    tv_b3w_i64gl_order_k<<<blocks_for(n), TPB, 0, stream>>>(a);
    return launched();
}

// lim in [1, 2^62 - 1]; d_out may equal d_in; no other overlap.
int zkml_tv_b3_gl_to_i64_dev(const uint64_t* d_in, int64_t* d_out, long long n, uint64_t lim,
                             unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    using namespace tv_b3w;
    if (int e = pending()) return e;
    if (!d_in || !d_out || !d_n_bad || !d_or_bad) return -1;
    if (!pos_le(n, MAX_EL) || lim < 1 || lim >= N_LIM) return -2;
    JArgs a{d_in, d_out, d_n_bad, d_or_bad, n, lim};
    tv_b3w_gli64_k<<<blocks_for(n), TPB, 0, stream>>>(a);
    return launched();
}

}  // extern "C"

// ============================================================================
#ifdef TV_B3_BWD_WIT_MAIN
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

namespace kat {

typedef __int128 i128;
typedef int64_t i64;
typedef uint64_t u64;

static long long g_checks = 0, g_refusals = 0, g_fail = 0;
constexpr u64 POISON = 0xEFEFEFEFEFEFEFEFull;  // the byte fill of Dev::poison

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(2);                                                                  \
        }                                                                             \
    } while (0)

struct Rng {
    u64 s;
    u64 next() {
        s += 0x9E3779B97F4A7C15ull;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    i64 sym(u64 lim) { return (i64)(next() % (2 * lim + 1)) - (i64)lim; }
    u64 below(u64 n) { return next() % n; }
};

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) {
        CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T)));
        poison();
    }
    ~Dev() { cudaFree(p); }
    void poison() { CK(cudaMemset(p, 0xEF, (n ? n : 1) * sizeof(T))); }
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct Ctr {
    Dev<unsigned long long> n{1};
    Dev<uint32_t> w{1};
    void reset() {
        if (zkml_tv_b3_wit_reset_dev(n.p, w.p, 0) != 0) {
            fprintf(stderr, "reset failed\n");
            exit(2);
        }
    }
    unsigned long long bad() const { return n.down()[0]; }
    uint32_t why() const { return w.down()[0]; }
};

template <class T>
static long long diffs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return (long long)(a.size() + b.size());
    long long d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += !(a[i] == b[i]);
    return d;
}

static void expect(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "KAT FAIL: %s\n", what);
        ++g_fail;
    }
}
template <class T>
static void same(const std::vector<T>& got, const std::vector<T>& want, const char* what) {
    const long long d = diffs(got, want);
    g_checks += (long long)want.size();
    if (d) fprintf(stderr, "KAT FAIL: %s: %lld of %zu words differ\n", what, d, want.size());
    g_fail += d != 0;
}
static void refused(Ctr& c, uint32_t bit, const char* what) {
    const unsigned long long b = c.bad();
    const uint32_t w = c.why();
    const bool ok = b > 0 && (w & bit);
    if (!ok) fprintf(stderr, "KAT FAIL: %s not refused (n_bad %llu, why 0x%x)\n", what, b, w);
    g_fail += !ok;
    g_refusals += ok;
}
static void clean(Ctr& c, const char* what) {
    const unsigned long long b = c.bad();
    if (b) fprintf(stderr, "KAT FAIL: %s refused an honest input (n_bad %llu, why 0x%x)\n", what, b, c.why());
    g_fail += b != 0;
}

// ---- Host references (written from the spec text, not from the kernels)

static i64 ref_rne(i128 n, int sh) {
    if (sh == 0) return (i64)n;
    const i128 fl = n >> sh;
    const i128 rem = n - (fl << sh);
    const i128 half = (i128)1 << (sh - 1);
    return (i64)((rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl);
}

struct GemmCase {
    TvB3IntGemm g;
    std::vector<int32_t> a, b;
};

static std::vector<i64> ref_gemm(const GemmCase& c, std::vector<int>& bad) {
    const TvB3IntGemm& g = c.g;
    std::vector<i64> out((size_t)((g.batch - 1) * g.sc + g.m * g.ldc), (i64)POISON);
    bad.assign(out.size(), 0);
    for (long long z = 0; z < g.batch; ++z)
        for (long long i = 0; i < g.m; ++i)
            for (long long j = 0; j < g.n; ++j) {
                i128 s = 0;
                for (long long k = 0; k < g.k; ++k) {
                    const long long ia = z * g.sa + (g.trans_a ? k * g.lda + i : i * g.lda + k);
                    const long long ib = (z / g.b_div) * g.sb + (g.trans_b ? k * g.ldb + j : j * g.ldb + k);
                    s += (i128)c.a[ia] * c.b[ib];
                }
                const size_t at = (size_t)(z * g.sc + i * g.ldc + j);
                const bool ok = s > -((i128)1 << 62) && s < ((i128)1 << 62);
                out[at] = ok ? (i64)s : 0;
                bad[at] = !ok;
            }
    return out;
}

static GemmCase gemm_case(Rng& r, long long m, long long n, long long k, long long batch, int ta, int tb, int bdiv,
                          u64 lim) {
    GemmCase c;
    TvB3IntGemm& g = c.g;
    memset(&g, 0, sizeof g);
    g.m = m;
    g.n = n;
    g.k = k;
    g.batch = batch;
    g.trans_a = ta;
    g.trans_b = tb;
    g.b_div = bdiv;
    g.lda = (ta ? m : k) + 3;
    g.ldb = (tb ? n : k) + 1;
    g.ldc = n + 2;
    g.sa = (ta ? k : m) * g.lda + 5;
    g.sb = (tb ? k : n) * g.ldb + 7;
    g.sc = m * g.ldc + 1;
    c.a.resize((size_t)(batch * g.sa));
    c.b.resize((size_t)((batch / bdiv) * g.sb));
    for (auto& x : c.a) x = (int32_t)r.sym(lim);
    for (auto& x : c.b) x = (int32_t)r.sym(lim);
    return c;
}

static void run_gemm(const GemmCase& c, Ctr& ctr, std::vector<i64>& got) {
    Dev<int32_t> da(c.a.size()), db(c.b.size());
    da.up(c.a);
    db.up(c.b);
    const size_t nc = (size_t)((c.g.batch - 1) * c.g.sc + c.g.m * c.g.ldc);
    Dev<int64_t> dc(nc);
    ctr.reset();
    const int rc = zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &c.g, ctr.n.p, ctr.w.p, 0);
    CK(cudaDeviceSynchronize());
    expect(rc == 0, "gemm launch");
    got = dc.down();
}

static void kat_gemm(Rng& r) {
    const long long before = g_checks;
    struct S {
        long long m, n, k, b;
        int ta, tb, bd;
    } shapes[] = {
        {37, 53, 80, 4, 0, 0, 2}, {37, 53, 80, 3, 1, 0, 1}, {64, 64, 16, 1, 0, 1, 1}, {65, 63, 17, 4, 1, 1, 4},
        {256, 1024, 256, 1, 0, 0, 1}, {1024, 256, 256, 1, 1, 1, 1}, {256, 256, 64, 4, 0, 1, 4}, {1, 1, 4097, 1, 0, 0, 1},
    };
    for (const S& s : shapes) {
        GemmCase c = gemm_case(r, s.m, s.n, s.k, s.b, s.ta, s.tb, s.bd, (1u << 24) - 1);
        Ctr ctr;
        std::vector<i64> got;
        run_gemm(c, ctr, got);
        std::vector<int> bad;
        const std::vector<i64> want = ref_gemm(c, bad);
        // Cells off C keep the poison: the kernel writes C only.
        same(got, want, "gemm C and the poison off C");
        clean(ctr, "gemm");
    }
    // Boundary: 2^16 products of 2^23 2^23 sum to 2^62 exactly (refused).
    for (int sign = 0; sign < 2; ++sign)
        for (int under = 0; under < 2; ++under) {
            GemmCase c;
            memset(&c.g, 0, sizeof c.g);
            c.g.m = c.g.n = 1;
            c.g.k = 1 << 16;
            c.g.batch = 1;
            c.g.b_div = 1;
            c.g.lda = c.g.ldb = c.g.k;
            c.g.ldc = 1;
            c.a.assign((size_t)c.g.k, sign ? -(1 << 23) : (1 << 23));
            c.b.assign((size_t)c.g.k, 1 << 23);
            if (under) c.b[7] = (1 << 23) - 1;
            Ctr ctr;
            std::vector<i64> got;
            run_gemm(c, ctr, got);
            const i64 want = under ? (sign ? -((1ll << 62) - (1ll << 23)) : (1ll << 62) - (1ll << 23)) : 0;
            same(got, std::vector<i64>{want}, "gemm at the 2^62 edge");
            if (under)
                clean(ctr, "gemm 2^62 - 2^23");
            else
                refused(ctr, tv_b3w::RB_OVF, "gemm |C| = 2^62");
        }
    {
        // Past 2^64: the 128-bit fold must keep the refusal.
        GemmCase c;
        memset(&c.g, 0, sizeof c.g);
        c.g.m = c.g.n = 1;
        c.g.k = (1 << 17) - 16;
        c.g.batch = 1;
        c.g.b_div = 1;
        c.g.lda = c.g.ldb = c.g.k;
        c.g.ldc = 1;
        c.a.assign((size_t)c.g.k, (1 << 24) - 1);
        c.b.assign((size_t)c.g.k, (1 << 24) - 1);
        Ctr ctr;
        std::vector<i64> got;
        run_gemm(c, ctr, got);
        same(got, std::vector<i64>{0}, "gemm wrap past 2^64");
        refused(ctr, tv_b3w::RB_OVF, "gemm sum past 2^64");
        c.a[3] = 1 << 24;
        c.g.k = 64;
        c.g.lda = c.g.ldb = 64;
        run_gemm(c, ctr, got);
        refused(ctr, tv_b3w::RB_DOM, "gemm operand 2^24");
    }
    {
        Ctr ctr;
        Dev<int32_t> da(64), db(64);
        Dev<int64_t> dc(64);
        TvB3IntGemm g;
        memset(&g, 0, sizeof g);
        g.m = g.n = 4;
        g.k = 16;
        g.batch = 1;
        g.b_div = 1;
        g.lda = g.ldb = 16;
        g.ldc = 4;
        expect(zkml_tv_b3_int_gemm_dev(nullptr, db.p, dc.p, &g, ctr.n.p, ctr.w.p, 0) == -1, "gemm null a");
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, nullptr, ctr.n.p, ctr.w.p, 0) == -1, "gemm null shape");
        TvB3IntGemm h = g;
        h.k = 1 << 17;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm k = 2^17");
        h = g;
        h.m = 0;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm m = 0");
        h = g;
        h.trans_a = 2;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm trans 2");
        h = g;
        h.b_div = 0;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm b_div 0");
        h = g;
        h.lda = 15;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm lda < k");
        h = g;
        h.batch = 3;
        h.b_div = 3;
        h.sa = h.sb = 64;
        h.sc = 16;
        expect(zkml_tv_b3_int_gemm_dev(da.p, db.p, dc.p, &h, ctr.n.p, ctr.w.p, 0) == -2, "gemm b_div 3");
        g_refusals += 8;
    }
    printf("KAT int_gemm checks=%lld\n", g_checks - before);
}

static void kat_swiglu(Rng& r) {
    const long long before = g_checks;
    const long long n = 256 * 1024 + 13;
    std::vector<i64> gh(n), up(n), gs(n), sl(n), sp(n);
    for (long long i = 0; i < n; ++i) {
        gh[i] = r.sym(1ll << 24);
        up[i] = r.sym((1ll << 39) - 1);
        gs[i] = r.sym(1ll << 24);
        sl[i] = r.sym(229376);
        sp[i] = r.sym(1024);
    }
    up[0] = -(1ll << 39);
    up[1] = (1ll << 39) - 1;
    gh[0] = 1ll << 24;
    gh[1] = -(1ll << 24);
    Dev<int64_t> dgh(n), dup(n), dgs(n), dsl(n), dsp(n), dn1b(n), dga(n), dgb(n);
    Dev<uint64_t> dlo(n);
    dgh.up(gh);
    dup.up(up);
    dgs.up(gs);
    dsl.up(sl);
    dsp.up(sp);
    Ctr ctr;
    ctr.reset();
    expect(zkml_tv_b3_swiglu_vjp_dev(0, dgh.p, dup.p, nullptr, nullptr, nullptr, dn1b.p, dlo.p, nullptr, nullptr, n,
                                     ctr.n.p, ctr.w.p, 0) == 0,
           "swiglu mode 0");
    expect(zkml_tv_b3_swiglu_vjp_dev(1, dgh.p, nullptr, dgs.p, dsl.p, dsp.p, nullptr, nullptr, dga.p, dgb.p, n, ctr.n.p,
                                     ctr.w.p, 0) == 0,
           "swiglu mode 1");
    CK(cudaDeviceSynchronize());
    clean(ctr, "swiglu");
    std::vector<i64> w1(n), wa(n), wb(n);
    std::vector<u64> wl(n);
    for (long long i = 0; i < n; ++i) {
        w1[i] = (i64)((i128)gh[i] * up[i]);
        wl[i] = (u64)((((i128)up[i] + ((i128)1 << 39)) % ((i128)1 << 24) + ((i128)1 << 24)) % ((i128)1 << 24));
        wa[i] = gs[i] * sp[i];
        wb[i] = gh[i] * sl[i];
    }
    same(dn1b.down(), w1, "N1b gh up");
    same(dlo.down(), wl, "N1b u_lo");
    same(dga.down(), wa, "ga = gs silu'");
    same(dgb.down(), wb, "gb = gh silu");
    for (int k = 0; k < 3; ++k) {
        std::vector<i64> u2 = up, g2 = gh;
        if (k == 0) u2[5] = 1ll << 39;
        if (k == 1) u2[5] = -(1ll << 39) - 1;
        if (k == 2) g2[5] = (1ll << 24) + 1;
        dup.up(u2);
        dgh.up(g2);
        ctr.reset();
        zkml_tv_b3_swiglu_vjp_dev(0, dgh.p, dup.p, nullptr, nullptr, nullptr, dn1b.p, dlo.p, nullptr, nullptr, n, ctr.n.p,
                                  ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, k == 2 ? tv_b3w::RB_DOM : tv_b3w::RB_UPR, "swiglu UpRange or gh window");
    }
    dgh.up(gh);
    std::vector<i64> s2 = sp;
    s2[9] = 1025;
    dsp.up(s2);
    ctr.reset();
    zkml_tv_b3_swiglu_vjp_dev(1, dgh.p, nullptr, dgs.p, dsl.p, dsp.p, nullptr, nullptr, dga.p, dgb.p, n, ctr.n.p, ctr.w.p,
                              0);
    CK(cudaDeviceSynchronize());
    refused(ctr, tv_b3w::RB_DOM, "swiglu silu' 2^10 + 1");
    expect(zkml_tv_b3_swiglu_vjp_dev(2, dgh.p, dup.p, dgs.p, dsl.p, dsp.p, dn1b.p, dlo.p, dga.p, dgb.p, n, ctr.n.p,
                                     ctr.w.p, 0) == -2,
           "swiglu mode 2");
    expect(zkml_tv_b3_swiglu_vjp_dev(0, dgh.p, nullptr, nullptr, nullptr, nullptr, dn1b.p, dlo.p, nullptr, nullptr, n,
                                     ctr.n.p, ctr.w.p, 0) == -1,
           "swiglu null up");
    g_refusals += 2;
    printf("KAT swiglu_vjp checks=%lld\n", g_checks - before);
}

static void kat_vjp(Rng& r) {
    const long long before = g_checks;
    const int fracs[] = {5, 9, 15};
    for (int op : fracs)
        for (int cols : {256, 128}) {
            const long long rows = 300;
            std::vector<i64> g(rows * cols), x(rows * cols), u(rows);
            const u64 glim = op + 12 < 22 ? 1ull << (op + 12) : 1ull << 22;
            for (auto& v : g) v = r.sym(glim);
            for (auto& v : x) v = r.sym(229376 >> (op > 9 ? 0 : 6));
            for (auto& v : u) v = 1 + (i64)r.below((1u << 24) - 1);
            for (int c = 0; c < cols; ++c) g[c] = 0;
            Dev<int64_t> dg(g.size()), dx(x.size()), du(rows), dn(g.size()), ddot(rows), dd1(rows), dc2(rows);
            dg.up(g);
            dx.up(x);
            du.up(u);
            std::vector<i64> wn(g.size()), wdot(rows), wd1(rows), wc2(rows);
            const int sh_d = __builtin_ctz(cols) + op;
            bool any_bad = false;
            for (long long i = 0; i < rows; ++i) {
                i128 dot = 0;
                for (int c = 0; c < cols; ++c) dot += (i128)g[i * cols + c] * x[i * cols + c];
                const i64 d1 = ref_rne(dot, sh_d);
                const i64 c2 = ref_rne((i128)u[i] * d1, op);
                any_bad |= d1 > (1 << 24) - 2 || d1 < -((1 << 24) - 2) || c2 > (1ll << (48 - op)) || c2 < -(1ll << (48 - op));
                wdot[i] = (i64)dot;
                wd1[i] = d1;
                wc2[i] = c2;
                for (int c = 0; c < cols; ++c)
                    wn[i * cols + c] = (i64)((i128)u[i] * g[i * cols + c] - (i128)c2 * x[i * cols + c]);
            }
            Ctr ctr;
            ctr.reset();
            expect(zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, cols, op, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p,
                                              ctr.w.p, 0) == 0,
                   "vjp launch");
            CK(cudaDeviceSynchronize());
            expect(!any_bad, "vjp case stays inside the caps");
            same(dn.down(), wn, "vjp n = u g - coef2 x");
            same(ddot.down(), wdot, "vjp dot");
            same(dd1.down(), wd1, "vjp Step A d1");
            same(dc2.down(), wc2, "vjp Step B coef2");
            clean(ctr, "vjp");
            if (op == 5 && cols == 256) {
                std::vector<i64> g2 = g, x2 = x;
                for (int c = 0; c < cols; ++c) {
                    g2[cols + c] = 1 << 24;
                    x2[cols + c] = 229376;
                }
                dg.up(g2);
                dx.up(x2);
                ctr.reset();
                zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, cols, op, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p, ctr.w.p,
                                           0);
                CK(cudaDeviceSynchronize());
                refused(ctr, tv_b3w::RB_QCAP, "vjp |d1| > Qcap_A");
                std::vector<i64> u2 = u;
                u2[4] = 0;
                dg.up(g);
                dx.up(x);
                du.up(u2);
                ctr.reset();
                zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, cols, op, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p, ctr.w.p,
                                           0);
                CK(cudaDeviceSynchronize());
                refused(ctr, tv_b3w::RB_DOM, "vjp u = 0");
                expect(zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, cols, 4, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p,
                                                  ctr.w.p, 0) == -2,
                       "vjp op_frac 4");
                expect(zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, cols, 17, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p,
                                                  ctr.w.p, 0) == -2,
                       "vjp op_frac 17");
                expect(zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, rows, 4096, 15, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p,
                                                  ctr.w.p, 0) == -2,
                       "vjp sh_d > 24");
                expect(zkml_tv_b3_rmsnorm_vjp_dev(dg.p, nullptr, du.p, rows, cols, 9, dn.p, ddot.p, dd1.p, dc2.p,
                                                  ctr.n.p, ctr.w.p, 0) == -1,
                       "vjp null x");
                g_refusals += 4;
            }
        }
    {
        // Near the caps: d1 = 2^23.8 and u = 2^24 - 1 stay inside both.
        const int cols = 256, op = 15;
        std::vector<i64> g(cols, 1 << 21), x(cols, 229376), u(1, (1 << 24) - 1);
        Dev<int64_t> dg(cols), dx(cols), du(1), dn(cols), ddot(1), dd1(1), dc2(1);
        dg.up(g);
        dx.up(x);
        du.up(u);
        Ctr ctr;
        ctr.reset();
        zkml_tv_b3_rmsnorm_vjp_dev(dg.p, dx.p, du.p, 1, cols, op, dn.p, ddot.p, dd1.p, dc2.p, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        const i128 dot = (i128)cols * (1 << 21) * 229376;
        const i64 d1 = ref_rne(dot, 8 + op);
        const i64 c2 = ref_rne((i128)u[0] * d1, op);
        expect(d1 <= (1 << 24) - 2 && d1 > (1 << 23) && c2 <= (1ll << (48 - op)), "vjp edge case inside the caps");
        same(dd1.down(), std::vector<i64>{d1}, "vjp d1 at 2^23.8");
        same(dc2.down(), std::vector<i64>{c2}, "vjp coef2 at u = 2^24 - 1");
        clean(ctr, "vjp near the caps");
    }
    {
        const long long n = 70001;
        std::vector<i64> a(n), b(n), c(n), w(n);
        for (long long i = 0; i < n; ++i) {
            a[i] = r.sym(1 << 24);
            b[i] = r.sym(1 << 24);
            c[i] = r.sym(1 << 24);
            w[i] = a[i] + b[i] + c[i];
        }
        Dev<int64_t> da(n), db(n), dc(n), dout(n);
        da.up(a);
        db.up(b);
        dc.up(c);
        Ctr ctr;
        ctr.reset();
        expect(zkml_tv_b3_leg_sum_dev(3, da.p, db.p, dc.p, dout.p, n, ctr.n.p, ctr.w.p, 0) == 0, "leg sum 3");
        CK(cudaDeviceSynchronize());
        same(dout.down(), w, "leg sum of 3");
        for (long long i = 0; i < n; ++i) w[i] = a[i] + b[i];
        expect(zkml_tv_b3_leg_sum_dev(2, da.p, db.p, nullptr, dout.p, n, ctr.n.p, ctr.w.p, 0) == 0, "leg sum 2");
        CK(cudaDeviceSynchronize());
        same(dout.down(), w, "leg sum of 2 (residual add)");
        clean(ctr, "leg sum");
        a[11] = (1 << 24) + 1;
        da.up(a);
        zkml_tv_b3_leg_sum_dev(2, da.p, db.p, nullptr, dout.p, n, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, tv_b3w::RB_DOM, "leg sum q 2^24 + 1");
        expect(zkml_tv_b3_leg_sum_dev(4, da.p, db.p, dc.p, dout.p, n, ctr.n.p, ctr.w.p, 0) == -2, "leg sum 4 legs");
        ++g_refusals;
    }
    printf("KAT rmsnorm_vjp checks=%lld\n", g_checks - before);
}

static void kat_rope(Rng& r) {
    const long long before = g_checks;
    const long long rows = 256;
    const int dh = 64, heads = 4;
    std::vector<i64> cs(rows * dh), sn(rows * dh), g(heads * rows * dh);
    for (auto& v : cs) v = r.sym(1 << 16);
    for (auto& v : sn) v = r.sym(1 << 16);
    for (auto& v : g) v = r.sym(1 << 24);
    Dev<int64_t> dcs(cs.size()), dsn(sn.size()), dg(g.size()), dout(rows * heads * dh);
    dcs.up(cs);
    dsn.up(sn);
    dg.up(g);
    for (int pairing = 0; pairing < 2; ++pairing) {
        dout.poison();
        Ctr ctr;
        ctr.reset();
        expect(zkml_tv_b3_rope_vjp_dev(dg.p, dcs.p, dsn.p, rows, dh, heads, pairing, rows * dh, dh, dh, heads * dh,
                                       dout.p, ctr.n.p, ctr.w.p, 0) == 0,
               "rope launch");
        CK(cudaDeviceSynchronize());
        std::vector<i64> w(rows * heads * dh);
        for (int z = 0; z < heads; ++z)
            for (long long t = 0; t < rows; ++t)
                for (int j = 0; j < dh; ++j) {
                    const int p = pairing ? (j + dh / 2) % dh : (j ^ 1);
                    const i64* gz = &g[(z * rows + t) * dh];
                    w[t * heads * dh + z * dh + j] = gz[j] * cs[t * dh + j] + gz[p] * sn[t * dh + p];
                }
        same(dout.down(), w, pairing ? "rope VJP half" : "rope VJP adjacent");
        clean(ctr, "rope");
    }
    std::vector<i64> c2 = cs;
    c2[17] = (1 << 16) + 1;
    dcs.up(c2);
    Ctr ctr;
    ctr.reset();
    zkml_tv_b3_rope_vjp_dev(dg.p, dcs.p, dsn.p, rows, dh, heads, 1, rows * dh, dh, dh, heads * dh, dout.p, ctr.n.p, ctr.w.p,
                            0);
    CK(cudaDeviceSynchronize());
    refused(ctr, tv_b3w::RB_DOM, "rope cos 2^16 + 1");
    expect(zkml_tv_b3_rope_vjp_dev(dg.p, dcs.p, dsn.p, rows, 63, heads, 1, rows * dh, dh, dh, heads * dh, dout.p, ctr.n.p,
                                   ctr.w.p, 0) == -2,
           "rope odd dh");
    expect(zkml_tv_b3_rope_vjp_dev(dg.p, dcs.p, dsn.p, rows, dh, heads, 2, rows * dh, dh, dh, heads * dh, dout.p, ctr.n.p,
                                   ctr.w.p, 0) == -2,
           "rope pairing 2");
    g_refusals += 2;
    printf("KAT rope_vjp checks=%lld\n", g_checks - before);
}

struct CeRef {
    std::vector<i64> dl;
    std::vector<u64> p, de, dd;
};

static CeRef ref_ce(const std::vector<u64>& e, const std::vector<uint8_t>& mask, const std::vector<uint32_t>& tok,
                    long long s, long long v, u64 mant) {
    CeRef o;
    o.dl.assign(s * v, 0);
    o.p.assign(s * v, 0);
    o.de.assign(s * v, 0);
    o.dd.assign(s, 0);
    for (long long r = 0; r < s; ++r) {
        u64 den = 0;
        for (long long c = 0; c < v; ++c) den += e[r * v + c];
        const bool kept = r + 1 < s && mask[r + 1] == 1;
        for (long long c = 0; c < v; ++c) {
            const unsigned __int128 num = ((unsigned __int128)e[r * v + c] << 24) + den / 2;
            const u64 p = (u64)(num / den);
            o.p[r * v + c] = p;
            o.dl[r * v + c] = kept ? (i64)mant * ((i64)p - (c == (long long)tok[r + 1] ? (1ll << 24) : 0)) : 0;
            o.de[r * v + c] = kept ? e[r * v + c] : (u64)(c == 0);
        }
        o.dd[r] = kept ? den : 1;
    }
    return o;
}

static void kat_ce(Rng& r) {
    const long long before = g_checks;
    const long long s = 256, v = 4096;
    std::vector<u64> e(s * v);
    std::vector<uint8_t> mask(s);
    std::vector<uint32_t> tok(s);
    for (long long i = 0; i < s * v; ++i) e[i] = r.below((1u << 16) + 1);
    for (long long c = 0; c < v; ++c) e[2 * v + c] = c == 77 ? 1 : 0;
    for (long long c = 0; c < v; ++c) e[3 * v + c] = 1u << 16;
    for (long long i = 0; i < s; ++i) {
        mask[i] = (uint8_t)(r.below(8) != 0);
        tok[i] = (uint32_t)r.below(v);
    }
    mask[s - 1] = 1;
    const u64 mant = 0xA3D70Bull;
    const CeRef w = ref_ce(e, mask, tok, s, v, mant);
    Dev<uint64_t> de(s * v), dp(s * v), dde(s * v), ddd(s), deo(s * v);
    Dev<uint8_t> dm(s);
    Dev<uint32_t> dt(s);
    Dev<int64_t> ddl(s * v);
    de.up(e);
    dm.up(mask);
    dt.up(tok);
    Ctr ctr;
    ctr.reset();
    expect(zkml_tv_b3_ce_head_dev(de.p, nullptr, 0, nullptr, dm.p, dt.p, s, v, mant, ddl.p, dp.p, nullptr, dde.p, ddd.p,
                                  ctr.n.p, ctr.w.p, 0) == 0,
           "ce launch");
    CK(cudaDeviceSynchronize());
    same(ddl.down(), w.dl, "ce dlogits (row S-1 masked)");
    same(dp.down(), w.p, "ce p = 2^-24 division");
    same(dde.down(), w.de, "H1 trace e");
    same(ddd.down(), w.dd, "H1 trace D");
    clean(ctr, "ce");
    {
        std::vector<i64> dl = ddl.down();
        bool last_zero = true;
        for (long long c = 0; c < v; ++c) last_zero &= dl[(s - 1) * v + c] == 0;
        expect(last_zero, "row S-1 dlogits are 0");
        ++g_checks;
    }
    {
        const long long tn = 512, s2 = 64, v2 = 256;
        std::vector<u64> tab(tn), e2(s2 * v2);
        std::vector<uint32_t> idx(s2 * v2);
        for (auto& x : tab) x = r.below((1u << 16) + 1);
        for (long long i = 0; i < s2 * v2; ++i) {
            idx[i] = (uint32_t)r.below(tn);
            e2[i] = tab[idx[i]];
        }
        std::vector<uint8_t> m2(mask.begin(), mask.begin() + s2);
        std::vector<uint32_t> t2(s2);
        for (auto& t : t2) t = (uint32_t)r.below(v2);
        const CeRef w2 = ref_ce(e2, m2, t2, s2, v2, mant);
        Dev<uint64_t> dtab(tn), deo2(s2 * v2), dp2(s2 * v2), dde2(s2 * v2), ddd2(s2);
        Dev<uint32_t> didx(s2 * v2), dt2(s2);
        Dev<uint8_t> dm2(s2);
        Dev<int64_t> ddl2(s2 * v2);
        dtab.up(tab);
        didx.up(idx);
        dt2.up(t2);
        dm2.up(m2);
        ctr.reset();
        expect(zkml_tv_b3_ce_head_dev(nullptr, dtab.p, tn, didx.p, dm2.p, dt2.p, s2, v2, mant, ddl2.p, dp2.p, deo2.p,
                                      dde2.p, ddd2.p, ctr.n.p, ctr.w.p, 0) == 0,
               "ce TabExp launch");
        CK(cudaDeviceSynchronize());
        same(deo2.down(), e2, "TabExp e = Tab[idx] by scan");
        same(ddl2.down(), w2.dl, "TabExp dlogits");
        same(dp2.down(), w2.p, "TabExp p");
        clean(ctr, "ce TabExp");
        idx[5] = (uint32_t)tn;
        didx.up(idx);
        ctr.reset();
        zkml_tv_b3_ce_head_dev(nullptr, dtab.p, tn, didx.p, dm2.p, dt2.p, s2, v2, mant, ddl2.p, dp2.p, deo2.p, dde2.p,
                               ddd2.p, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, tv_b3w::RB_EXP, "TabExp index = T");
    }
    std::vector<u64> e3 = e;
    for (long long c = 0; c < v; ++c) e3[9 * v + c] = 0;
    de.up(e3);
    ctr.reset();
    zkml_tv_b3_ce_head_dev(de.p, nullptr, 0, nullptr, dm.p, dt.p, s, v, mant, ddl.p, dp.p, nullptr, dde.p, ddd.p, ctr.n.p,
                           ctr.w.p, 0);
    CK(cudaDeviceSynchronize());
    refused(ctr, tv_b3w::RB_DEN, "ce D = 0");
    e3 = e;
    e3[10 * v + 3] = (1u << 16) + 1;
    de.up(e3);
    ctr.reset();
    zkml_tv_b3_ce_head_dev(de.p, nullptr, 0, nullptr, dm.p, dt.p, s, v, mant, ddl.p, dp.p, nullptr, dde.p, ddd.p, ctr.n.p,
                           ctr.w.p, 0);
    CK(cudaDeviceSynchronize());
    refused(ctr, tv_b3w::RB_EXP, "ce e = 2^16 + 1");
    expect(zkml_tv_b3_ce_head_dev(de.p, nullptr, 0, nullptr, dm.p, dt.p, s, v, 1u << 24, ddl.p, dp.p, nullptr, dde.p,
                                  ddd.p, ctr.n.p, ctr.w.p, 0) == -2,
           "ce mant 2^24");
    expect(zkml_tv_b3_ce_head_dev(de.p, nullptr, 0, dt.p, dm.p, dt.p, s, v, mant, ddl.p, dp.p, nullptr, dde.p, ddd.p,
                                  ctr.n.p, ctr.w.p, 0) == -1,
           "ce idx without a table");
    g_refusals += 2;
    {
        const long long sd = 256, d = 256, vv = 4096;
        std::vector<int32_t> sc(d * sd);
        std::vector<uint32_t> tk(sd);
        for (auto& x : sc) x = (int32_t)r.sym((1 << 24) - 1);
        for (auto& t : tk) t = (uint32_t)r.below(64);
        std::vector<i64> want(vv * d, 0);
        for (long long p = 0; p < sd; ++p)
            for (long long c = 0; c < d; ++c) want[tk[p] * d + c] += sc[c * sd + p];
        Dev<int32_t> dsc(sc.size());
        Dev<uint32_t> dtk(sd);
        Dev<int64_t> dout(vv * d);
        dsc.up(sc);
        dtk.up(tk);
        ctr.reset();
        expect(zkml_tv_b3_scatter_tok_dev(dsc.p, dtk.p, sd, d, vv, dout.p, ctr.n.p, ctr.w.p, 0) == 0, "scatter launch");
        CK(cudaDeviceSynchronize());
        same(dout.down(), want, "H6 token scatter");
        clean(ctr, "scatter");
        tk[100] = (uint32_t)vv;
        dtk.up(tk);
        ctr.reset();
        zkml_tv_b3_scatter_tok_dev(dsc.p, dtk.p, sd, d, vv, dout.p, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, tv_b3w::RB_TOK, "scatter token id = V");
    }
    printf("KAT ce_head checks=%lld\n", g_checks - before);
}

static void kat_scrub() {
    const long long before = g_checks;
    const size_t bytes = 1000003;
    Dev<uint8_t> buf(bytes);
    CK(cudaMemset(buf.p, 0xA5, bytes));
    Ctr ctr;
    ctr.reset();
    expect(zkml_tv_b3_wit_scrub_check_dev(buf.p, bytes, ctr.n.p, ctr.w.p, 0) == 0, "scrub check launch");
    CK(cudaDeviceSynchronize());
    refused(ctr, tv_b3w::RB_SCRUB, "scrub canary: an unscrubbed buffer");
    ctr.reset();
    expect(zkml_tv_b3_wit_scrub_dev(buf.p, bytes, 0) == 0, "scrub launch");
    expect(zkml_tv_b3_wit_scrub_check_dev(buf.p, bytes, ctr.n.p, ctr.w.p, 0) == 0, "scrub check");
    CK(cudaDeviceSynchronize());
    clean(ctr, "scrub");
    same(buf.down(), std::vector<uint8_t>(bytes, 0), "scrubbed bytes");
    expect(zkml_tv_b3_wit_scrub_dev(nullptr, 8, 0) == -1, "scrub null");
    ++g_refusals;
    printf("KAT wit_scrub checks=%lld\n", g_checks - before);
}

static void kat_gl(Rng& r) {
    const long long before = g_checks;
    const u64 P = 0xFFFFFFFF00000001ull;
    const i64 L = (1ll << 62) - 1;
    const long long n = (1 << 20) + 37, tail = 5;
    std::vector<i64> v(n);
    for (auto& x : v) x = r.sym((u64)L);
    const i64 edge[] = {0, 1, -1, L, -L, 1ll << 61, -(1ll << 61), (1ll << 32) - 1, -(1ll << 32), 1ll << 32};
    for (size_t k = 0; k < sizeof edge / sizeof edge[0]; ++k) v[k] = edge[k];
    std::vector<u64> want(n + tail, POISON);
    for (long long i = 0; i < n; ++i) want[i] = (u64)(((i128)v[i] % (i128)P + (i128)P) % (i128)P);
    Dev<int64_t> dv(n), dback(n + tail);
    Dev<uint64_t> dw(n + tail);
    dv.up(v);
    Ctr ctr;
    ctr.reset();
    expect(zkml_tv_b3_i64_to_gl_dev(dv.p, dw.p, n, ctr.n.p, ctr.w.p, 0) == 0, "i64_to_gl launch");
    CK(cudaDeviceSynchronize());
    same(dw.down(), want, "i64_to_gl canonical words and the poison past n");
    clean(ctr, "i64_to_gl");
    expect(zkml_tv_b3_gl_to_i64_dev(dw.p, dback.p, n, (u64)L, ctr.n.p, ctr.w.p, 0) == 0, "gl_to_i64 launch");
    CK(cudaDeviceSynchronize());
    std::vector<i64> vb(v);
    vb.resize(n + tail, (i64)POISON);
    same(dback.down(), vb, "gl_to_i64 round trip and the poison past n");
    clean(ctr, "gl_to_i64");
    {
        // In place: the canonical word overwrites its own signed word.
        Dev<int64_t> dio(n);
        dio.up(v);
        ctr.reset();
        expect(zkml_tv_b3_i64_to_gl_dev(dio.p, (uint64_t*)dio.p, n, ctr.n.p, ctr.w.p, 0) == 0, "i64_to_gl in place");
        CK(cudaDeviceSynchronize());
        std::vector<i64> wi(n);
        for (long long i = 0; i < n; ++i) wi[i] = (i64)want[i];
        same(dio.down(), wi, "i64_to_gl in place");
        clean(ctr, "i64_to_gl in place");
    }
    const i64 out_win[] = {1ll << 62, -(1ll << 62), INT64_MIN, INT64_MAX};
    for (i64 x : out_win) {
        std::vector<i64> v2 = v;
        v2[1234] = x;
        dv.up(v2);
        ctr.reset();
        zkml_tv_b3_i64_to_gl_dev(dv.p, dw.p, n, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, tv_b3w::RB_OVF, "i64_to_gl |v| >= 2^62");
        expect(ctr.bad() == 1, "i64_to_gl refuses exactly the 1 word");
        same(std::vector<u64>{dw.down()[1234]}, std::vector<u64>{0}, "i64_to_gl writes 0 on a refusal");
    }
    {
        std::vector<u64> w2(want.begin(), want.begin() + n);
        const u64 bad_w[] = {P, P + 1, ~0ull};
        for (u64 x : bad_w) {
            std::vector<u64> w3 = w2;
            w3[77] = x;
            dw.up(w3);
            ctr.reset();
            zkml_tv_b3_gl_to_i64_dev(dw.p, dback.p, n, (u64)L, ctr.n.p, ctr.w.p, 0);
            CK(cudaDeviceSynchronize());
            refused(ctr, tv_b3w::RB_DOM, "gl_to_i64 word >= p");
            same(std::vector<i64>{dback.down()[77]}, std::vector<i64>{0}, "gl_to_i64 writes 0 on a word >= p");
        }
        // lim 2^24: words of v = +-2^24 pass, +-(2^24 + 1) are refused.
        const u64 lim = 1ull << 24;
        std::vector<u64> w4 = {lim, P - lim, lim + 1, P - lim - 1, 0, P - 1};
        std::vector<i64> want4 = {(i64)lim, -(i64)lim, 0, 0, 0, -1};
        Dev<uint64_t> d4(w4.size());
        Dev<int64_t> o4(w4.size());
        d4.up(w4);
        ctr.reset();
        zkml_tv_b3_gl_to_i64_dev(d4.p, o4.p, (long long)w4.size(), lim, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        same(o4.down(), want4, "gl_to_i64 at the lim edge");
        refused(ctr, tv_b3w::RB_OVF, "gl_to_i64 |v| = lim + 1");
        expect(ctr.bad() == 2, "gl_to_i64 refuses exactly the 2 words past lim");
    }
    expect(zkml_tv_b3_i64_to_gl_dev(nullptr, dw.p, n, ctr.n.p, ctr.w.p, 0) == -1, "i64_to_gl null in");
    expect(zkml_tv_b3_i64_to_gl_dev(dv.p, dw.p, 0, ctr.n.p, ctr.w.p, 0) == -2, "i64_to_gl n = 0");
    expect(zkml_tv_b3_gl_to_i64_dev(dw.p, dback.p, n, 0, ctr.n.p, ctr.w.p, 0) == -2, "gl_to_i64 lim 0");
    expect(zkml_tv_b3_gl_to_i64_dev(dw.p, dback.p, n, 1ull << 62, ctr.n.p, ctr.w.p, 0) == -2, "gl_to_i64 lim 2^62");
    expect(zkml_tv_b3_gl_to_i64_dev(dw.p, dback.p, n, (u64)L, nullptr, ctr.w.p, 0) == -1, "gl_to_i64 null counter");
    g_refusals += 5;
    printf("KAT i64_gl checks=%lld\n", g_checks - before);
}

// Destination of row-major cell (i, j) of [m, n] (spec text, by division).
static long long ref_order_dst(long long i, long long j, long long m, long long n, int kind, int dh) {
    if (kind == 0) return i * n + j;
    if (kind == 1) return j * m + i;
    const long long g = 1ll << dh;
    return ((i / g) * n + j) * g + i % g;
}

static void kat_gl_order(Rng& r) {
    const long long before = g_checks;
    const u64 P = 0xFFFFFFFF00000001ull;
    const i64 L = (1ll << 62) - 1;
    const long long tail = 3;
    struct S {
        int lm, ln, kind, dh;
    } shapes[] = {
        {8, 10, 1, 0}, {10, 8, 1, 0}, {8, 8, 2, 6}, {12, 8, 1, 0}, {6, 8, 1, 0}, {8, 10, 0, 0},
        {7, 3, 2, 6},  {3, 5, 2, 1},  {0, 4, 1, 0}, {4, 0, 1, 0},  {1, 1, 1, 0}, {0, 0, 0, 0},
    };
    for (const S& s : shapes) {
        const long long m = 1ll << s.lm, n = 1ll << s.ln, cells = m * n;
        std::vector<i64> v(cells);
        for (auto& x : v) x = r.sym((u64)L);
        const i64 edge[] = {0, -1, L, -L, 1ll << 61, -(1ll << 61)};
        for (size_t k = 0; k < sizeof edge / sizeof edge[0] && (long long)k < cells; ++k) v[k] = edge[k];
        std::vector<u64> want(cells + tail, POISON);
        for (long long i = 0; i < m; ++i)
            for (long long j = 0; j < n; ++j)
                want[ref_order_dst(i, j, m, n, s.kind, s.dh)] =
                    (u64)(((i128)v[i * n + j] % (i128)P + (i128)P) % (i128)P);
        Dev<int64_t> dv(cells);
        Dev<uint64_t> dw(cells + tail);
        dv.up(v);
        Ctr ctr;
        ctr.reset();
        expect(zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, s.lm, s.ln, s.kind, s.dh, ctr.n.p, ctr.w.p, 0) == 0,
               "i64_to_gl_order launch");
        CK(cudaDeviceSynchronize());
        same(dw.down(), want, "i64_to_gl_order words in the order and the poison past n");
        clean(ctr, "i64_to_gl_order");
        if (cells < 4) continue;
        // 1 word at 2^62 is refused and its ordered cell reads 0.
        const long long ib = m - 1, jb = n > 1 ? 1 : 0;
        std::vector<i64> v2 = v;
        v2[ib * n + jb] = 1ll << 62;
        dv.up(v2);
        dw.poison();
        ctr.reset();
        zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, s.lm, s.ln, s.kind, s.dh, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        refused(ctr, tv_b3w::RB_OVF, "i64_to_gl_order |v| >= 2^62");
        expect(ctr.bad() == 1, "i64_to_gl_order refuses exactly the 1 word");
        std::vector<u64> want2 = want;
        want2[ref_order_dst(ib, jb, m, n, s.kind, s.dh)] = 0;
        same(dw.down(), want2, "i64_to_gl_order writes 0 at the ordered cell of a refusal");
    }
    {
        // Kind 0 equals the unordered kernel; kind 1 of a square differs.
        const int lm = 8, ln = 8;
        const long long cells = 1ll << (lm + ln);
        std::vector<i64> v(cells);
        for (auto& x : v) x = r.sym((u64)L);
        Dev<int64_t> dv(cells);
        Dev<uint64_t> d0(cells), d1(cells), du(cells);
        dv.up(v);
        Ctr ctr;
        ctr.reset();
        zkml_tv_b3_i64_to_gl_order_dev(dv.p, d0.p, lm, ln, 0, 0, ctr.n.p, ctr.w.p, 0);
        zkml_tv_b3_i64_to_gl_order_dev(dv.p, d1.p, lm, ln, 1, 0, ctr.n.p, ctr.w.p, 0);
        zkml_tv_b3_i64_to_gl_dev(dv.p, du.p, cells, ctr.n.p, ctr.w.p, 0);
        CK(cudaDeviceSynchronize());
        clean(ctr, "i64_to_gl_order kinds 0 and 1");
        same(d0.down(), du.down(), "i64_to_gl_order kind 0 equals i64_to_gl");
        const bool differ = diffs(d1.down(), du.down()) > 0;
        expect(differ, "i64_to_gl_order kind 1 differs from row-major (control)");
        g_refusals += differ;
    }
    {
        Dev<int64_t> dv(1 << 16);
        Dev<uint64_t> dw(1 << 16);
        Ctr ctr;
        int ok = 0;
        ok += zkml_tv_b3_i64_to_gl_order_dev(nullptr, dw.p, 8, 8, 0, 0, ctr.n.p, ctr.w.p, 0) == -1;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, 1, 0, nullptr, ctr.w.p, 0) == -1;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, 3, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, -1, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, 2, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, 2, 8, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 8, 8, 0, 6, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, 16, 16, 1, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, dw.p, -1, 8, 1, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p, (uint64_t*)dv.p, 8, 8, 1, 0, ctr.n.p, ctr.w.p, 0) == -2;
        ok += zkml_tv_b3_i64_to_gl_order_dev(dv.p + 1, (uint64_t*)dv.p, 7, 8, 0, 0, ctr.n.p, ctr.w.p, 0) == -2;
        expect(ok == 11, "i64_to_gl_order shape refusals 11/11");
        g_refusals += ok;
    }
    printf("KAT i64_gl_order checks=%lld\n", g_checks - before);
}

static void kat_comparer() {
    std::vector<i64> a(100, 7), b = a;
    b[42] ^= 1;
    const bool ok = diffs(a, b) == 1 && diffs(a, a) == 0;
    expect(ok, "comparer self-test (a planted diff is seen)");
    g_refusals += ok;
}

}  // namespace kat

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    kat::Rng r{0xB3B0D17Eull};
    kat::kat_comparer();
    kat::kat_gemm(r);
    kat::kat_swiglu(r);
    kat::kat_vjp(r);
    kat::kat_rope(r);
    kat::kat_ce(r);
    kat::kat_scrub();
    kat::kat_gl(r);
    kat::kat_gl_order(r);
    CK(cudaDeviceSynchronize());
    if (kat::g_fail || kat::g_checks == 0) {
        printf("B3_BWD_WIT_KAT FAIL failures=%lld checks=%lld refusals=%lld\n", kat::g_fail, kat::g_checks,
               kat::g_refusals);
        return 1;
    }
    printf("B3_BWD_WIT_KAT PASS checks=%lld refusals=%lld\n", kat::g_checks, kat::g_refusals);
    return 0;
}
#endif
