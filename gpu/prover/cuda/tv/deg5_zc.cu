// Training verification (Stage C.2, Lane C2-2b): sm_90 GPU twin of the form (b)
// masked zero-check of zkml-reduction/src/tv/deg5_zc.rs (its CPU prover is the
// reference; every wire value, the chain state and the closings are byte-equal).
// Author: Deepak Buddha
//
// Relation: sum_{x in {0,1}^k} eq(tau, x) P(F_0(x), .., F_{nf-1}(x)) = 0, with
// P = sum_g alpha^g P_g (public gates of total degree <= 4). Atom a is masked
// as F_a + m_a kappa(x_t) on its mask round t (kappa(y) = y (1 - y), m_a in E
// from a 4-cell home group); the round blocks add S(x) = sum_j s_j(x_j).
// Plans: Last (every atom on round k - 1) and Staggered (atom a on k - 1 - a);
// round degrees in 2..=7. Wire: mu_t, k form (b) rounds h(0), h(2), .., h(d_j),
// the masked finals A_a = F_a(r) + kappa(r_t) m_a. E = GF(p^3) = GF(p)[X]/(X^3 - 7).
// Transcript: the typed BLAKE3 chain of fasr_next/fs.rs, run on the device.
//
// Device pipeline of 1 proof (1 stream, no host sync, graph capturable):
//   zc_k_setup   absorb tv/zc_stmt, k squeezes tv/zc_tau, tv/zc_alpha, coefs
//   zc_k_eq      eq(tau, x) for every row (8 rows per thread, 3 doubling levels)
//   zc_k_masks   home values m_a, block sums, mu_t (msc/mu_t), eps (msc/eps)
//   round j      zc_k_round<gate, d_j, phase>: the fold of round j - 1 by r_{j-1}
//                fused with the round-j sums at x = 0..d_j (warp shuffle, then
//                shared memory, per-block partials); zc_k_finish: partial sum,
//                h(x) = eps g(x) + 2^(k-1-j) (fixed + s_j(x)) + later, sc/round,
//                sc/ch, fixed, kappa and the next round's mask offsets
//   zc_k_final   last fold, masked finals, sc/finals
//   then 1 memset zeroes the work buffer (R-SC3), also on any launch error
// Streaming T6 form (zkml_tv_kc2_zc_*, the deg5_zc.rs kc2 binding: up to
// 1,000 atoms on several oracles, columns, top slices of 2^m cells (row x
// reads cell x >> (k - m)) and scalars, 1,024 CSR gates, interval and table
// selectors with W_s = eq(tau, .) sel_s as 1 multilinear table, the 88-byte
// TVK2CZv1 frame, multi-chunk sc/finals): kc2_k_setup, zc_k_eq, kc2_k_wsel,
// kc2_k_masks, then per round kc2_k_fold (j >= 1), kc2_k_eval<d_j, phase>,
// kc2_k_finish; kc2_k_final; the scrub.
// Gates: s (1 - s) (bit), a b c d - e (abcde), the batched RNE gate
// s (1 - s) + alpha (a b + c - d) + alpha^2 h (1 - h) e (rne), each specialized,
// and a generic monomial evaluator (any statement the Rust form accepts).
//
// Constant flow (strict sass_taint): every field op is a PTX carry chain with
// borrow masks (no data compare, no data predicate); loops and branches read
// launch shapes only; no secret-indexed address; no local memory; no float or
// MUFU op. Shapes, degrees, plans and gate structure are public.
//
// Build (tv-build1, CUDA 12.9):
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -cubin -Xptxas -v -o deg5_zc.cubin deg5_zc.cu
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -DTV_DEG5_ZC_MAIN -o deg5_zc_kat deg5_zc.cu
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin deg5_zc.cubin
//   --sig 'zc_k_setup:ptr=0x210,0x218' --sig 'zc_k_eq:ptr=0x210,0x218'
//   --sig 'zc_k_masks:ptr=0x210,0x218,0x220,0x228'
//   --sig 'zc_k_round:ptr=0x210,0x218,0x220,0x228,0x230,0x238'
//   --sig 'zc_k_finish:ptr=0x210,0x218,0x220,0x228,0x230'
//   --sig 'zc_k_final:ptr=0x210,0x218,0x220,0x228' --sig 'zc_k_fold:ptr=0x210,0x218,0x220'
//   --sig 'kc2_k_setup:ptr=0x210,0x218' --sig 'kc2_k_masks:ptr=0x210,0x218,0x220,0x228'
//   --sig 'kc2_k_wsel:ptr=0x210'
//   --sig 'kc2_k_eval:ptr=0x210,0x218,0x220,0x228,0x230'
//   --sig 'kc2_k_fold:ptr=0x210,0x218,0x220,0x228,0x230'
//   --sig 'kc2_k_finish:ptr=0x210,0x218,0x220,0x228,0x230'
//   --sig 'kc2_k_final:ptr=0x210,0x218,0x220,0x228'
//   (kc2 table, gate, monomial, factor and coefficient pointers are public;
//   harness build adds --sig 'zc_t_field:ptr=0x210,0x218,0x220' --sig 'zc_t_b3:ptr=0x210,0x220'
//   --sig 'kc2_t_absorb:ptr=0x210,0x218'; the test lengths are public shapes)
// Harness: ./deg5_zc_kat kat | san | bench [reps] | all [reps] [c16 statement, default c16_stmt.bin]

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#define ZC_HD __host__ __device__ __forceinline__

extern "C" {
// 1 statement: gates as monomials grouped by gate (gate ids 0..ngates-1 in
// order), coefficients canonical in E, layout cells on 1 oracle.
typedef struct ZkmlTvZcStatement {
    uint32_t k, nf, plan, ngates, nmono, oracle;
    uint32_t mono_gate[16];
    uint32_t mono_npow[16];
    uint32_t mono_atom[16][4];
    uint32_t mono_exp[16][4];
    uint64_t mono_coef[16][3];
    uint64_t cols[8];
    uint64_t blocks[26];
    uint64_t homes[8];
} ZkmlTvZcStatement;

// The chain state (s, idx) of fs.rs Blake3Chain; updated in place.
typedef struct ZkmlTvZcTx {
    uint32_t s[8];
    uint64_t idx;
} ZkmlTvZcTx;

// Device buffers: the opened oracle cells (canonical), the chain state, the
// proof (3 (1 + sum d_j + nf) words), and work (zkml_tv_deg5_zc_work_bytes).
typedef struct ZkmlTvZcDevIO {
    const uint64_t* cells;
    uint64_t ncells;
    ZkmlTvZcTx* tx;
    uint64_t* proof;
    void* work;
    size_t work_bytes;
} ZkmlTvZcDevIO;
}

namespace tv_zc {

constexpr uint64_t P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t EPS = 0xFFFFFFFFULL;
constexpr uint64_t R_INV = 0xFFFFFFFE00000001ULL;  // 2^-64 mod p
constexpr uint32_t FIELD_ID = 0x474C0307u;

constexpr int KMAX = 26, NFMAX = 8, GMAX = 16, MMAX = 16, FMAX = 4;
constexpr int DMAX = 7, RDMIN = 3, GATE_DEG_MAX = 4;
constexpr int TPB = 256, MAXB = 1024, FRAME_MAX = 1024;
constexpr int STMT_MAX = FRAME_MAX - 42 - 10;  // 1 chunk with the tv/zc_stmt header

enum { ZC_ERR_NULL = -1, ZC_ERR_FORM = -2, ZC_ERR_PLAN = -3, ZC_ERR_LAYOUT = -4,
       ZC_ERR_IO = -5, ZC_ERR_LONG = -6, ZC_ERR_LAUNCH = -7, ZC_ERR_ROUND = -8 };
enum { KIND_GEN = 0, KIND_BIT = 1, KIND_ABCDE = 2, KIND_RNE = 3 };

// ---------------------------------------------------------------------------
// Goldilocks, constant flow (device: PTX carry chains; host: plain C)
// ---------------------------------------------------------------------------

#ifndef __CUDA_ARCH__
static inline uint64_t h_red128(unsigned __int128 x) {
    const uint64_t lo = (uint64_t)x, hi = (uint64_t)(x >> 64);
    const uint64_t hh = hi >> 32, hl = hi & EPS;
    uint64_t t0 = lo - hh;
    if (lo < hh) t0 -= EPS;
    const uint64_t t1 = hl * EPS;
    uint64_t t2 = t0 + t1;
    if (t2 < t0) t2 += EPS;
    return t2 >= P ? t2 - P : t2;
}
#endif

ZC_HD uint64_t gl_add(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("{\n\t.reg .u64 np, t, m;\n\t"
        "sub.u64 np, %3, %2;\n\t"
        "sub.cc.u64 t, %1, np;\n\t"
        "subc.u64 m, 0, 0;\n\t"
        "and.b64 m, m, %3;\n\t"
        "add.u64 %0, t, m;\n\t}"
        : "=l"(r) : "l"(a), "l"(b), "l"(P));
    return r;
#else
    const uint64_t s = a + b;
    return (s < a || s >= P) ? s - P : s;
#endif
}

ZC_HD uint64_t gl_sub(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("{\n\t.reg .u64 t, m;\n\t"
        "sub.cc.u64 t, %1, %2;\n\t"
        "subc.u64 m, 0, 0;\n\t"
        "and.b64 m, m, %3;\n\t"
        "add.u64 %0, t, m;\n\t}"
        : "=l"(r) : "l"(a), "l"(b), "l"(P));
    return r;
#else
    return a >= b ? a - b : a - b + P;
#endif
}

// Any u64 to its canonical residue.
ZC_HD uint64_t gl_canon(uint64_t x) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("{\n\t.reg .u64 t, m;\n\t"
        "sub.cc.u64 t, %1, %2;\n\t"
        "subc.u64 m, 0, 0;\n\t"
        "and.b64 m, m, %2;\n\t"
        "add.u64 %0, t, m;\n\t}"
        : "=l"(r) : "l"(x), "l"(P));
    return r;
#else
    return x >= P ? x - P : x;
#endif
}

ZC_HD uint64_t gl_mul(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("{\n\t.reg .u64 lo, hi, hh, hl, t1, y, z, bm, cm, t, m;\n\t"
        "mul.lo.u64 lo, %1, %2;\n\t"
        "mul.hi.u64 hi, %1, %2;\n\t"
        "shr.u64 hh, hi, 32;\n\t"
        "and.b64 hl, hi, 4294967295;\n\t"
        "shl.b64 t1, hl, 32;\n\t"
        "sub.u64 t1, t1, hl;\n\t"
        "sub.cc.u64 y, lo, hh;\n\t"
        "subc.u64 bm, 0, 0;\n\t"
        "and.b64 bm, bm, 4294967295;\n\t"
        "sub.u64 y, y, bm;\n\t"
        "add.cc.u64 z, y, t1;\n\t"
        "addc.u64 cm, 0, 0;\n\t"
        "neg.s64 cm, cm;\n\t"
        "and.b64 cm, cm, 4294967295;\n\t"
        "add.u64 z, z, cm;\n\t"
        "sub.cc.u64 t, z, %3;\n\t"
        "subc.u64 m, 0, 0;\n\t"
        "and.b64 m, m, %3;\n\t"
        "add.u64 %0, t, m;\n\t}"
        : "=l"(r) : "l"(a), "l"(b), "l"(P));
    return r;
#else
    return h_red128((unsigned __int128)a * b);
#endif
}

// a0 b0 + a1 b1 + a2 b2 with 1 reduction (192-bit accumulator, top word <= 2).
ZC_HD uint64_t gl_sum3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("{\n\t.reg .u64 w0, w1, w2, hh, hl, n, t1, y, z, bm, cm, t, m;\n\t"
        "mul.lo.u64 w0, %1, %2;\n\t"
        "mul.hi.u64 w1, %1, %2;\n\t"
        "mad.lo.cc.u64 w0, %3, %4, w0;\n\t"
        "madc.hi.cc.u64 w1, %3, %4, w1;\n\t"
        "addc.u64 w2, 0, 0;\n\t"
        "mad.lo.cc.u64 w0, %5, %6, w0;\n\t"
        "madc.hi.cc.u64 w1, %5, %6, w1;\n\t"
        "addc.u64 w2, w2, 0;\n\t"
        "shr.u64 hh, w1, 32;\n\t"
        "and.b64 hl, w1, 4294967295;\n\t"
        "shl.b64 n, w2, 32;\n\t"
        "add.u64 n, n, hh;\n\t"
        "shl.b64 t1, hl, 32;\n\t"
        "sub.u64 t1, t1, hl;\n\t"
        "sub.cc.u64 y, w0, n;\n\t"
        "subc.u64 bm, 0, 0;\n\t"
        "and.b64 bm, bm, 4294967295;\n\t"
        "sub.u64 y, y, bm;\n\t"
        "add.cc.u64 z, y, t1;\n\t"
        "addc.u64 cm, 0, 0;\n\t"
        "neg.s64 cm, cm;\n\t"
        "and.b64 cm, cm, 4294967295;\n\t"
        "add.u64 z, z, cm;\n\t"
        "sub.cc.u64 t, z, %7;\n\t"
        "subc.u64 m, 0, 0;\n\t"
        "and.b64 m, m, %7;\n\t"
        "add.u64 %0, t, m;\n\t}"
        : "=l"(r) : "l"(a0), "l"(b0), "l"(a1), "l"(b1), "l"(a2), "l"(b2), "l"(P));
    return r;
#else
    return gl_add(gl_add(gl_mul(a0, b0), gl_mul(a1, b1)), gl_mul(a2, b2));
#endif
}

// kappa at an integer node x <= 7: x - x^2.
ZC_HD uint64_t kappa_int(uint64_t x) { return gl_sub(x, x * x); }

// ---------------------------------------------------------------------------
// E = GF(p^3), X^3 = 7
// ---------------------------------------------------------------------------

struct E3 {
    uint64_t c0, c1, c2;
};

ZC_HD E3 e3(uint64_t a, uint64_t b, uint64_t c) {
    E3 r;
    r.c0 = a;
    r.c1 = b;
    r.c2 = c;
    return r;
}
ZC_HD E3 e_zero() { return e3(0, 0, 0); }
ZC_HD E3 e_one() { return e3(1, 0, 0); }
ZC_HD E3 e_base(uint64_t a) { return e3(a, 0, 0); }
ZC_HD E3 e_add(E3 a, E3 b) { return e3(gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)); }
ZC_HD E3 e_sub(E3 a, E3 b) { return e3(gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)); }
ZC_HD E3 e_mulb(E3 a, uint64_t s) { return e3(gl_mul(a.c0, s), gl_mul(a.c1, s), gl_mul(a.c2, s)); }
ZC_HD E3 e_mulx(E3 a) { return e3(gl_mul(a.c2, 7), a.c0, a.c1); }
ZC_HD E3 e_mul(E3 a, E3 b) {
    const uint64_t a1w = gl_mul(a.c1, 7), a2w = gl_mul(a.c2, 7);
    return e3(gl_sum3(a.c0, b.c0, a1w, b.c2, a2w, b.c1), gl_sum3(a.c0, b.c1, a.c1, b.c0, a2w, b.c2),
              gl_sum3(a.c0, b.c2, a.c1, b.c1, a.c2, b.c0));
}
ZC_HD E3 ld3(const uint64_t* q) { return e3(q[0], q[1], q[2]); }
ZC_HD void st3(uint64_t* q, E3 v) {
    q[0] = v.c0;
    q[1] = v.c1;
    q[2] = v.c2;
}
// 1 writer of q (c, public) and no branch region: the others store to trash.
ZC_HD void st3_one(bool c, uint64_t* q, uint64_t* trash, E3 v) { st3(c ? q : trash, v); }

// Block coefficient C_e = c_{e,0} + c_{e,1} X + c_{e,2} X^2 + c_{e,3} X^3 of
// cells e + 2^ne t: s_j(y) = sum_e C_e y^e (block.rs cell_weight).
ZC_HD E3 zc_block_coef(const uint64_t* c, uint32_t ne, uint32_t e) {
    const uint32_t w = 1u << ne;
    return e3(gl_add(c[e], gl_mul(c[e + 3u * w], 7)), c[e + w], c[e + 2u * w]);
}
// c ? a : b by a word mask (no branch).
ZC_HD uint64_t w_sel(bool c, uint64_t a, uint64_t b) {
    const uint64_t m = 0ULL - (uint64_t)c;
    return (a & m) | (b & ~m);
}
ZC_HD E3 e_sel(bool c, E3 a, E3 b) { return e3(w_sel(c, a.c0, b.c0), w_sel(c, a.c1, b.c1), w_sel(c, a.c2, b.c2)); }

// s_j(x) at an integer node (exponents past 2^ne - 1 read cell 0 and are dropped).
ZC_HD E3 zc_block_at(const uint64_t* c, uint32_t ne, uint64_t x) {
    const uint32_t w = 1u << ne;
    E3 acc = e_zero();
#pragma unroll
    for (int e = 7; e >= 0; e--) {
        const bool in = (uint32_t)e < w;
        const E3 t = e_add(e_mulb(acc, x), zc_block_coef(c, ne, in ? (uint32_t)e : 0u));
        acc = e_sel(in, t, acc);
    }
    return acc;
}
// s_j(y) at y in E.
ZC_HD E3 zc_block_eval(const uint64_t* c, uint32_t ne, E3 y) {
    const uint32_t w = 1u << ne;
    E3 acc = e_zero();
#pragma unroll
    for (int e = 7; e >= 0; e--) {
        const bool in = (uint32_t)e < w;
        const E3 t = e_add(e_mul(acc, y), zc_block_coef(c, ne, in ? (uint32_t)e : 0u));
        acc = e_sel(in, t, acc);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// BLAKE3 (compress on both sides; device hashes 1 chunk, host any length)
// ---------------------------------------------------------------------------

constexpr uint32_t B3_CHUNK_START = 1u, B3_CHUNK_END = 2u, B3_PARENT = 4u, B3_ROOT = 8u;
constexpr uint32_t B3_DKC = 32u, B3_DKM = 64u;

ZC_HD uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

#define ZC_G(a, b, c, d, x, y)      \
    do {                            \
        a = a + b + (x);            \
        d = rotr32(d ^ a, 16);      \
        c = c + d;                  \
        b = rotr32(b ^ c, 12);      \
        a = a + b + (y);            \
        d = rotr32(d ^ a, 8);       \
        c = c + d;                  \
        b = rotr32(b ^ c, 7);       \
    } while (0)

ZC_HD void b3_iv(uint32_t o[8]) {
    o[0] = 0x6A09E667u; o[1] = 0xBB67AE85u; o[2] = 0x3C6EF372u; o[3] = 0xA54FF53Au;
    o[4] = 0x510E527Fu; o[5] = 0x9B05688Cu; o[6] = 0x1F83D9ABu; o[7] = 0x5BE0CD19u;
}

ZC_HD void b3_compress(const uint32_t cv[8], const uint32_t mi[16], uint64_t ctr, uint32_t blen, uint32_t flags,
                       uint32_t out[16]) {
    uint32_t m0 = mi[0], m1 = mi[1], m2 = mi[2], m3 = mi[3], m4 = mi[4], m5 = mi[5], m6 = mi[6], m7 = mi[7];
    uint32_t m8 = mi[8], m9 = mi[9], m10 = mi[10], m11 = mi[11], m12 = mi[12], m13 = mi[13], m14 = mi[14], m15 = mi[15];
    uint32_t v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
    uint32_t v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
    uint32_t v12 = (uint32_t)ctr, v13 = (uint32_t)(ctr >> 32), v14 = blen, v15 = flags;
#pragma unroll
    for (int r = 0; r < 7; r++) {
        ZC_G(v0, v4, v8, v12, m0, m1);
        ZC_G(v1, v5, v9, v13, m2, m3);
        ZC_G(v2, v6, v10, v14, m4, m5);
        ZC_G(v3, v7, v11, v15, m6, m7);
        ZC_G(v0, v5, v10, v15, m8, m9);
        ZC_G(v1, v6, v11, v12, m10, m11);
        ZC_G(v2, v7, v8, v13, m12, m13);
        ZC_G(v3, v4, v9, v14, m14, m15);
        // message permutation 2 6 3 10 7 0 4 13 1 11 12 5 9 14 15 8
        const uint32_t t0 = m2, t1 = m6, t2 = m3, t3 = m10, t4 = m7, t5 = m0, t6 = m4, t7 = m13;
        const uint32_t t8 = m1, t9 = m11, t10 = m12, t11 = m5, t12 = m9, t13 = m14, t14 = m15, t15 = m8;
        m0 = t0; m1 = t1; m2 = t2; m3 = t3; m4 = t4; m5 = t5; m6 = t6; m7 = t7;
        m8 = t8; m9 = t9; m10 = t10; m11 = t11; m12 = t12; m13 = t13; m14 = t14; m15 = t15;
    }
    out[0] = v0 ^ v8; out[1] = v1 ^ v9; out[2] = v2 ^ v10; out[3] = v3 ^ v11;
    out[4] = v4 ^ v12; out[5] = v5 ^ v13; out[6] = v6 ^ v14; out[7] = v7 ^ v15;
    out[8] = v8 ^ cv[0]; out[9] = v9 ^ cv[1]; out[10] = v10 ^ cv[2]; out[11] = v11 ^ cv[3];
    out[12] = v12 ^ cv[4]; out[13] = v13 ^ cv[5]; out[14] = v14 ^ cv[6]; out[15] = v15 ^ cv[7];
}

// LE256(d) mod p (fs.rs b_from_digest): w0 + w1 (2^32 - 1) - w2 2^32 + w3.
ZC_HD uint64_t zc_le256(const uint32_t d[8]) {
    const uint64_t w0 = d[0] | ((uint64_t)d[1] << 32), w1 = d[2] | ((uint64_t)d[3] << 32);
    const uint64_t w2 = d[4] | ((uint64_t)d[5] << 32), w3 = d[6] | ((uint64_t)d[7] << 32);
    return gl_add(gl_sub(gl_add(gl_canon(w0), gl_mul(gl_canon(w1), EPS)), gl_mul(gl_canon(w2), 1ULL << 32)),
                  gl_canon(w3));
}

// Host BLAKE3 (reference hasher: chunk state, chaining-value stack, root).
struct HB3 {
    uint32_t key[8], flags;
    uint32_t stack[54][8];
    int nst;
    uint32_t cv[8];
    uint64_t ctr;
    uint8_t blk[64];
    uint32_t blen, nblk;
};
struct HB3Out {
    uint32_t cv[8], w[16];
    uint64_t ctr;
    uint32_t blen, flags;
};
static inline void hb3_words(const uint8_t* b, uint32_t* w, int n) {
    for (int i = 0; i < n; i++)
        w[i] = (uint32_t)b[4 * i] | ((uint32_t)b[4 * i + 1] << 8) | ((uint32_t)b[4 * i + 2] << 16) |
               ((uint32_t)b[4 * i + 3] << 24);
}
static inline void hb3_reset(HB3& h, uint64_t c) {
    memcpy(h.cv, h.key, 32);
    h.ctr = c;
    memset(h.blk, 0, 64);
    h.blen = 0;
    h.nblk = 0;
}
static inline void hb3_init(HB3& h, const uint32_t key[8], uint32_t flags) {
    memcpy(h.key, key, 32);
    h.flags = flags;
    h.nst = 0;
    hb3_reset(h, 0);
}
static inline HB3Out hb3_chunk_out(const HB3& h) {
    HB3Out o;
    memcpy(o.cv, h.cv, 32);
    hb3_words(h.blk, o.w, 16);
    o.ctr = h.ctr;
    o.blen = h.blen;
    o.flags = h.flags | (h.nblk == 0 ? B3_CHUNK_START : 0u) | B3_CHUNK_END;
    return o;
}
static inline HB3Out hb3_parent(const HB3& h, const uint32_t* l, const uint32_t* r) {
    HB3Out o;
    memcpy(o.cv, h.key, 32);
    memcpy(o.w, l, 32);
    memcpy(o.w + 8, r, 32);
    o.ctr = 0;
    o.blen = 64;
    o.flags = h.flags | B3_PARENT;
    return o;
}
static inline void hb3_out_cv(const HB3Out& o, uint32_t cv[8]) {
    uint32_t t[16];
    b3_compress(o.cv, o.w, o.ctr, o.blen, o.flags, t);
    memcpy(cv, t, 32);
}
static inline void hb3_update(HB3& h, const uint8_t* in, size_t n) {
    while (n) {
        if (64u * h.nblk + h.blen == 1024u) {
            uint32_t cv[8];
            hb3_out_cv(hb3_chunk_out(h), cv);
            uint64_t total = h.ctr + 1;
            while ((total & 1) == 0) {
                uint32_t pcv[8];
                h.nst--;
                hb3_out_cv(hb3_parent(h, h.stack[h.nst], cv), pcv);
                memcpy(cv, pcv, 32);
                total >>= 1;
            }
            memcpy(h.stack[h.nst++], cv, 32);
            hb3_reset(h, h.ctr + 1);
        }
        if (h.blen == 64u) {
            uint32_t w[16], o[16];
            hb3_words(h.blk, w, 16);
            b3_compress(h.cv, w, h.ctr, 64, h.flags | (h.nblk == 0 ? B3_CHUNK_START : 0u), o);
            memcpy(h.cv, o, 32);
            h.nblk++;
            memset(h.blk, 0, 64);
            h.blen = 0;
        }
        size_t take = 64u - h.blen;
        if (take > n) take = n;
        memcpy(h.blk + h.blen, in, take);
        h.blen += (uint32_t)take;
        in += take;
        n -= take;
    }
}
static inline void hb3_final(const HB3& h, uint8_t out[32]) {
    HB3Out o = hb3_chunk_out(h);
    for (int i = h.nst - 1; i >= 0; i--) {
        uint32_t cv[8];
        hb3_out_cv(o, cv);
        o = hb3_parent(h, h.stack[i], cv);
    }
    uint32_t t[16];
    b3_compress(o.cv, o.w, 0, o.blen, o.flags | B3_ROOT, t);
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(t[i >> 2] >> (8 * (i & 3)));
}
static inline void hb3_hash(const uint8_t* m, size_t n, uint8_t out[32]) {
    uint32_t iv[8];
    b3_iv(iv);
    HB3 h;
    hb3_init(h, iv, 0);
    hb3_update(h, m, n);
    hb3_final(h, out);
}
static inline void hb3_ctx_key(const char* ctx, uint32_t key[8]) {
    uint32_t iv[8];
    b3_iv(iv);
    HB3 h;
    hb3_init(h, iv, B3_DKC);
    hb3_update(h, (const uint8_t*)ctx, strlen(ctx));
    uint8_t o[32];
    hb3_final(h, o);
    hb3_words(o, key, 8);
}
static inline void hb3_derive(const uint32_t ckey[8], const uint8_t* m, size_t n, uint8_t out[32]) {
    HB3 h;
    hb3_init(h, ckey, B3_DKM);
    hb3_update(h, m, n);
    hb3_final(h, out);
}

#define ZC_CTX "fasr-zkml 2026-11-06 spec-v1 transcript "

struct ZcTag {
    uint32_t n;
    uint8_t b[16];
};
struct ZcKeys {
    uint32_t ab[8], ch[8], ra[8];
};

static inline ZcTag zc_tag(const char* s) {
    ZcTag t;
    memset(&t, 0, sizeof t);
    t.n = (uint32_t)strlen(s);
    memcpy(t.b, s, t.n);
    return t;
}
static inline void zc_keys(ZcKeys* k) {
    hb3_ctx_key(ZC_CTX "absorb", k->ab);
    hb3_ctx_key(ZC_CTX "challenge", k->ch);
    hb3_ctx_key(ZC_CTX "ratchet", k->ra);
}

// ---------------------------------------------------------------------------
// Device transcript: 1 chunk per frame, s and idx in shared memory
// ---------------------------------------------------------------------------

// Frame byte `pos` >= 32: kind || tl || tag || u64 lenf || tail, 0 past len.
// Every source is read at a clamped index and picked by selects, so the flow
// is the same for every position (tail gets an index below len - hdr).
template <class F>
__device__ __forceinline__ uint32_t zc_fbyte(uint32_t pos, uint32_t kind, const ZcTag& tag, uint64_t lenf,
                                             uint32_t len, F tail) {
    const uint32_t tl = tag.n, hdr = 42u + tl;
    const uint32_t bt = tag.b[(pos - 34u) & 15u];
    const uint32_t bl = (uint32_t)(lenf >> (8u * ((pos - 34u - tl) & 7u))) & 0xFFu;
    const uint32_t bp = tail((pos >= hdr && pos < len) ? pos - hdr : 0u);
    uint32_t b = pos < len ? bp : 0u;
    b = pos < hdr ? bl : b;
    b = pos < 34u + tl ? bt : b;
    b = pos == 33u ? tl : b;
    b = pos == 32u ? kind : b;
    return b;
}

__device__ __forceinline__ uint32_t zc_pick8(const uint32_t s[8], uint32_t i) {
    uint32_t v = s[0];
#pragma unroll
    for (uint32_t q = 1; q < 8u; q++) v = i == q ? s[q] : v;
    return v;
}

// Frame word w: s (words 0..7), then the bytes above.
template <class F>
__device__ __forceinline__ uint32_t zc_fword(uint32_t w, const uint32_t s[8], uint32_t kind, const ZcTag& tag,
                                             uint64_t lenf, uint32_t len, F tail) {
    uint32_t v = 0;
#pragma unroll
    for (uint32_t q = 0; q < 4u; q++) v |= zc_fbyte(4u * w + q, kind, tag, lenf, len, tail) << (8u * q);
    return w < 8u ? zc_pick8(s, w & 7u) : v;
}

// derive_key material hash of 1 chunk (len <= 1024), words from word(w). nbu
// is a uniform block count >= this frame's; the blocks past its last are
// compressed and dropped.
template <class W>
__device__ __forceinline__ void zc_hash_frame(const uint32_t key[8], uint32_t len, uint32_t nbu, W word,
                                              uint32_t out[8]) {
    uint32_t cv[8];
#pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = key[i];
    const uint32_t nb = len == 0u ? 1u : (len + 63u) >> 6;
#pragma unroll 1
    for (uint32_t b = 0; b < nbu; b++) {
        uint32_t m[16], o[16];
#pragma unroll
        for (int i = 0; i < 16; i++) m[i] = word(16u * b + (uint32_t)i);
        const bool last = b + 1u == nb, live = b < nb;
        const uint32_t fl = B3_DKM | (b == 0u ? B3_CHUNK_START : 0u) | (last ? (B3_CHUNK_END | B3_ROOT) : 0u);
        b3_compress(cv, m, 0, last ? len - 64u * b : 64u, fl, o);
#pragma unroll
        for (int i = 0; i < 8; i++) cv[i] = live ? o[i] : cv[i];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

// The chain state (s, idx), held in registers and equal on every thread.
struct ZcCh {
    uint32_t s[8];
    uint64_t idx;
};
__device__ __forceinline__ ZcCh zc_ch_load(const ZkmlTvZcTx* tx) {
    ZcCh c;
#pragma unroll
    for (int i = 0; i < 8; i++) c.s[i] = tx->s[i];
    c.idx = tx->idx;
    return c;
}
// Every thread stores the same words.
__device__ __forceinline__ void zc_ch_store(ZkmlTvZcTx* tx, const ZcCh& c) {
#pragma unroll
    for (int i = 0; i < 8; i++) tx->s[i] = c.s[i];
    tx->idx = c.idx;
}

// s = derive_key(absorb, s || 0xA5 || tl || tag || u64 plen || payload). Every
// thread builds words into s_buf (its frame's words rounded up to blockDim)
// and every thread hashes them.
template <class F>
__device__ __forceinline__ void zc_absorb(ZcCh& ch, const uint32_t* key, uint32_t* s_buf, const ZcTag& tag,
                                          uint32_t plen, F pay) {
    const uint32_t len = 42u + tag.n + plen;
    const uint32_t nb = (len + 63u) >> 6, nw = nb << 4;
#pragma unroll 1
    for (uint32_t w0 = 0; w0 < nw; w0 += blockDim.x) {
        const uint32_t w = w0 + threadIdx.x;
        s_buf[w] = zc_fword(w, ch.s, 0xA5u, tag, plen, len, pay);
    }
    __syncthreads();
    uint32_t kk[8];
#pragma unroll
    for (int i = 0; i < 8; i++) kk[i] = key[i];
    zc_hash_frame(kk, len, nb, [&](uint32_t w) -> uint32_t { return s_buf[w]; }, ch.s);
    __syncthreads();
}

// 1 challenge in E, equal on every thread (blockDim a multiple of 32). In each
// warp lanes 0..2 hash the coordinate frames (u32 i) and the other lanes the
// ratchet frame; shuffles hand the coordinates and lane 3's ratchet to all.
__device__ __forceinline__ E3 zc_squeeze3(ZcCh& ch, const ZcKeys& K, const ZcTag& tag) {
    const uint32_t lane = threadIdx.x & 31u;
    const bool coord = lane < 3u;
    const uint32_t ci = coord ? lane : 0u;
    const uint32_t len = 50u + tag.n + (coord ? 4u : 0u);
    const uint32_t nbu = (54u + tag.n + 63u) >> 6;
    const uint64_t idx = ch.idx;
    uint32_t kk[8], o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) kk[i] = coord ? K.ch[i] : K.ra[i];
    auto tail = [&](uint32_t i) -> uint32_t {
        const uint32_t bi = (uint32_t)(idx >> (8u * (i & 7u))) & 0xFFu;
        const uint32_t bc = (ci >> (8u * ((i - 8u) & 3u))) & 0xFFu;
        return i < 8u ? bi : bc;
    };
    zc_hash_frame(kk, len, nbu, [&](uint32_t w) -> uint32_t { return zc_fword(w, ch.s, 0x5Au, tag, 0, len, tail); },
                  o);
    const uint64_t c = zc_le256(o);
    E3 r;
    r.c0 = __shfl_sync(0xFFFFFFFFu, c, 0);
    r.c1 = __shfl_sync(0xFFFFFFFFu, c, 1);
    r.c2 = __shfl_sync(0xFFFFFFFFu, c, 2);
#pragma unroll
    for (int i = 0; i < 8; i++) ch.s[i] = __shfl_sync(0xFFFFFFFFu, o[i], 3);
    ch.idx = idx + 1u;
    return r;
}

// Warp sum, equal on every lane.
__device__ __forceinline__ E3 zc_warp_all(E3 v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        E3 w;
        w.c0 = __shfl_xor_sync(0xFFFFFFFFu, v.c0, o);
        w.c1 = __shfl_xor_sync(0xFFFFFFFFu, v.c1, o);
        w.c2 = __shfl_xor_sync(0xFFFFFFFFu, v.c2, o);
        v = e_add(v, w);
    }
    return v;
}

__device__ __forceinline__ E3 zc_warp_sum(E3 v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        E3 w;
        w.c0 = __shfl_down_sync(0xFFFFFFFFu, v.c0, o);
        w.c1 = __shfl_down_sync(0xFFFFFFFFu, v.c1, o);
        w.c2 = __shfl_down_sync(0xFFFFFFFFu, v.c2, o);
        v = e_add(v, w);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Prover state and launch parameters
// ---------------------------------------------------------------------------

struct ZcState {
    uint64_t tau[KMAX][3], apow[GMAX][3], coef[MMAX][3], eps[3], r[KMAX][3];
    uint64_t m[NFMAX][3], kap[NFMAX][3], fixed[3], suffix[KMAX + 1][3];
    uint64_t offs[NFMAX][DMAX + 1][3];
};
static_assert(offsetof(ZcState, tau) == 0, "zc_k_eq reads tau at the state base");

struct ZcSetupP {
    ZcKeys keys;
    ZcTag t_stmt, t_tau, t_alpha;
    uint32_t k, ngates, nmono, stmt_len;
    uint32_t mgate[MMAX];
    uint64_t mcoef[MMAX][3];
    uint32_t stmt[STMT_MAX / 4 + 1];
};
struct ZcEqP {
    uint32_t k, pad;
    uint64_t n;
};
struct ZcMaskP {
    ZcKeys keys;
    ZcTag t_mu, t_eps;
    uint32_t k, nf, d0, pad;
    uint64_t boff[KMAX];
    uint32_t ne[KMAX];
    uint64_t hoff[NFMAX];
    uint32_t t_of[NFMAX];
};
struct ZcRoundP {
    uint64_t n_pairs;
    uint64_t in_off[NFMAX], out_off[NFMAX];
    uint32_t j, nf, offmask, nmono;
    uint32_t npow[MMAX];
    uint32_t atom[MMAX][FMAX];
    uint32_t ex[MMAX][FMAX];
};
struct ZcFinishP {
    ZcKeys keys;
    ZcTag t_round, t_ch;
    uint32_t k, j, d, ne, dn, nf, nb, pad;
    uint64_t boff, poff;
    uint32_t t_of[NFMAX];
};
struct ZcFinalP {
    ZcKeys keys;
    ZcTag t_fin;
    uint32_t k, nf;
    uint64_t stride, poff;
};
struct ZcFoldP {
    uint64_t n_out, in_stride, out_stride;
    uint32_t base_in, pad;
};

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

struct GBit {
    static constexpr int NF = 1;
    static constexpr bool LAZY = false;
    struct Ctx {
        uint32_t z;
    };
    static __device__ __forceinline__ Ctx ctx(const ZcState*, const E3*) { return Ctx{0}; }
    static __device__ __forceinline__ E3 eval(const Ctx&, const E3* v, const E3*, const ZcRoundP&) {
        return e_mul(v[0], e_sub(e_one(), v[0]));
    }
    static __device__ __forceinline__ E3 eval_b(const Ctx&, const uint64_t* b, const E3*, const ZcRoundP&) {
        return e_base(gl_mul(b[0], gl_sub(1, b[0])));
    }
};

struct GAbcde {
    static constexpr int NF = 5;
    static constexpr bool LAZY = false;
    struct Ctx {
        uint32_t z;
    };
    static __device__ __forceinline__ Ctx ctx(const ZcState*, const E3*) { return Ctx{0}; }
    static __device__ __forceinline__ E3 eval(const Ctx&, const E3* v, const E3*, const ZcRoundP&) {
        return e_sub(e_mul(e_mul(e_mul(v[0], v[1]), v[2]), v[3]), v[4]);
    }
    static __device__ __forceinline__ E3 eval_b(const Ctx&, const uint64_t* b, const E3*, const ZcRoundP&) {
        return e_base(gl_sub(gl_mul(gl_mul(gl_mul(b[0], b[1]), b[2]), b[3]), b[4]));
    }
};

struct GRne {
    static constexpr int NF = 7;
    static constexpr bool LAZY = true;
    struct Ctx {
        const E3* ap;
    };
    static __device__ __forceinline__ Ctx ctx(const ZcState*, const E3* ap) { return Ctx{ap}; }
    static __device__ __forceinline__ E3 eval_lazy(const Ctx& c, const E3* cur, const E3* off, uint32_t ostride,
                                                   uint32_t x, const E3*, const ZcRoundP& p) {
        auto va = [&](uint32_t a) -> E3 {
            return ((p.offmask >> a) & 1u) ? e_add(cur[a], off[a * ostride + x]) : cur[a];
        };
        const E3 v0 = va(0);
        E3 acc = e_mul(v0, e_sub(e_one(), v0));
        const E3 t1 = e_sub(e_add(e_mul(va(1), va(2)), va(3)), va(4));
        acc = e_add(acc, e_mul(c.ap[0], t1));
        const E3 v5 = va(5);
        const E3 t2 = e_mul(e_mul(v5, e_sub(e_one(), v5)), va(6));
        return e_add(acc, e_mul(c.ap[1], t2));
    }
    static __device__ __forceinline__ E3 eval_b(const Ctx& c, const uint64_t* b, const E3*, const ZcRoundP&) {
        const uint64_t t0 = gl_mul(b[0], gl_sub(1, b[0]));
        const uint64_t t1 = gl_sub(gl_add(gl_mul(b[1], b[2]), b[3]), b[4]);
        const uint64_t t2 = gl_mul(gl_mul(b[5], gl_sub(1, b[5])), b[6]);
        return e_add(e_add(e_base(t0), e_mulb(c.ap[0], t1)), e_mulb(c.ap[1], t2));
    }
};

// Any statement: sum_m (coef_m alpha^g_m) prod atom^exp (coef products in s_coef).
// The E path adds the picked atom's offset at the pick (no v array); an atom
// with no mask term yet has offset 0 in S->offs.
struct GGen {
    static constexpr int NF = NFMAX;
    static constexpr bool LAZY = true;
    struct Ctx {
        uint32_t z;
    };
    static __device__ __forceinline__ Ctx ctx(const ZcState*, const E3*) { return Ctx{0}; }
    static __device__ __forceinline__ E3 eval_lazy(const Ctx&, const E3* cur, const E3* off, uint32_t ostride,
                                                   uint32_t x, const E3* coef, const ZcRoundP& p) {
        E3 acc = e_zero();
#pragma unroll 1
        for (uint32_t m = 0; m < p.nmono; m++) {
            E3 t = coef[m];
#pragma unroll
            for (int f = 0; f < FMAX; f++) {
                const uint32_t a = p.atom[m][f], e = p.ex[m][f];
                E3 v = cur[0];
#pragma unroll
                for (int b = 1; b < NF; b++) v = e_sel(a == (uint32_t)b, cur[b], v);
                v = e_add(v, off[(a & (NF - 1u)) * ostride + x]);
                E3 w = v;
#pragma unroll
                for (uint32_t q = 1; q < 4u; q++) w = e_sel(q < e, e_mul(w, v), w);
                t = e_sel((uint32_t)f < p.npow[m], e_mul(t, w), t);
            }
            acc = e_add(acc, t);
        }
        return acc;
    }
    static __device__ __forceinline__ E3 eval(const Ctx&, const E3* v, const E3* coef, const ZcRoundP& p) {
        E3 acc = e_zero();
#pragma unroll 1
        for (uint32_t m = 0; m < p.nmono; m++) {
            E3 t = coef[m];
#pragma unroll
            for (int f = 0; f < FMAX; f++) {
                if ((uint32_t)f < p.npow[m]) {
                    const uint32_t a = p.atom[m][f], e = p.ex[m][f];
                    E3 x = v[0];
#pragma unroll
                    for (int b = 1; b < NF; b++)
                        if (a == (uint32_t)b) x = v[b];
                    E3 w = x;
#pragma unroll
                    for (uint32_t q = 1; q < 4u; q++)
                        if (q < e) w = e_mul(w, x);
                    t = e_mul(t, w);
                }
            }
            acc = e_add(acc, t);
        }
        return acc;
    }
    static __device__ __forceinline__ E3 eval_b(const Ctx&, const uint64_t* v, const E3* coef, const ZcRoundP& p) {
        E3 acc = e_zero();
#pragma unroll 1
        for (uint32_t m = 0; m < p.nmono; m++) {
            uint64_t t = 1;
#pragma unroll
            for (int f = 0; f < FMAX; f++) {
                if ((uint32_t)f < p.npow[m]) {
                    const uint32_t a = p.atom[m][f], e = p.ex[m][f];
                    uint64_t x = v[0];
#pragma unroll
                    for (int b = 1; b < NF; b++)
                        if (a == (uint32_t)b) x = v[b];
                    uint64_t w = x;
#pragma unroll
                    for (uint32_t q = 1; q < 4u; q++)
                        if (q < e) w = gl_mul(w, x);
                    t = gl_mul(t, w);
                }
            }
            acc = e_add(acc, e_mulb(coef[m], t));
        }
        return acc;
    }
};

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// The 1-block kernels below run the same flow on every thread (per-thread
// work goes to its own shared slot); thread 0 alone writes each global word
// (a guard on the public thread id), and a barrier precedes every read of a
// word written by another thread.
__global__ void __launch_bounds__(32) zc_k_setup(ZkmlTvZcTx* tx, ZcState* S, const __grid_constant__ ZcSetupP p) {
    __shared__ uint32_t s_buf[FRAME_MAX / 4];
    __shared__ E3 s_apow[32], s_cf[32];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    zc_absorb(ch, p.keys.ab, s_buf, p.t_stmt, p.stmt_len,
              [&](uint32_t i) -> uint32_t { return (p.stmt[i >> 2] >> (8u * (i & 3u))) & 0xFFu; });
#pragma unroll 1
    for (uint32_t i = 0; i < p.k; i++) {
        const E3 t = zc_squeeze3(ch, p.keys, p.t_tau);
        if (tid == 0u) st3(S->tau[i], t);
    }
    const E3 al = zc_squeeze3(ch, p.keys, p.t_alpha);
    E3 pw = e_one(), b = al;
#pragma unroll
    for (int q = 0; q < 5; q++) {
        pw = e_sel((tid >> q) & 1u, e_mul(pw, b), pw);
        b = e_mul(b, b);
    }
    s_apow[tid] = pw;
    __syncthreads();
    const uint32_t mi = tid < p.nmono ? tid : 0u;
    s_cf[tid] = e_mul(ld3(p.mcoef[mi]), s_apow[p.mgate[mi]]);
    __syncthreads();
    const uint32_t ng = p.ngates > 3u ? p.ngates : 3u;
    if (tid == 0u) {
#pragma unroll 1
        for (uint32_t g = 0; g < ng; g++) st3(S->apow[g], s_apow[g]);
#pragma unroll 1
        for (uint32_t m = 0; m < p.nmono; m++) st3(S->coef[m], s_cf[m]);
        zc_ch_store(tx, ch);
    }
}

// tau: k challenges in E (3 words each), the first member of either prover state.
__global__ void __launch_bounds__(TPB) zc_k_eq(const uint64_t* tau, uint64_t* eq, const __grid_constant__ ZcEqP p) {
    __shared__ E3 s_t[KMAX], s_u[KMAX];
    const uint32_t tid = threadIdx.x;
    if (tid < p.k) {
        const E3 t = ld3(tau + 3u * tid);
        s_t[tid] = t;
        s_u[tid] = e_sub(e_one(), t);
    }
    __syncthreads();
    if (p.k < 3u) {
        if (blockIdx.x == 0u && tid < p.n) {
            E3 e = e_one();
#pragma unroll 1
            for (uint32_t i = 0; i < p.k; i++) e = e_mul(e, ((tid >> i) & 1u) ? s_t[i] : s_u[i]);
            st3(eq + 3u * tid, e);
        }
        return;
    }
    const uint64_t ngrp = p.n >> 3;
    for (uint64_t g = (uint64_t)blockIdx.x * TPB + tid; g < ngrp; g += (uint64_t)gridDim.x * TPB) {
        E3 hi = e_one();
#pragma unroll 1
        for (uint32_t i = 3; i < p.k; i++) hi = e_mul(hi, ((g >> (i - 3u)) & 1u) ? s_t[i] : s_u[i]);
        E3 v[8];
        v[0] = hi;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            const E3 t = s_t[i];
#pragma unroll
            for (int b = 0; b < (1 << i); b++) {
                const E3 h = e_mul(v[b], t);
                v[b + (1 << i)] = h;
                v[b] = e_sub(v[b], h);
            }
        }
        uint64_t* o = eq + 24u * g;
#pragma unroll
        for (int b = 0; b < 8; b++) st3(o + 3 * b, v[b]);
    }
}

__global__ void __launch_bounds__(32) zc_k_masks(ZkmlTvZcTx* tx, ZcState* S, const uint64_t* cells, uint64_t* proof,
                                                 const __grid_constant__ ZcMaskP p) {
    __shared__ uint32_t s_buf[64];
    __shared__ E3 s_m[32], s_01[32];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    {
        const uint32_t a = tid < p.nf ? tid : 0u;
        const uint64_t* h = cells + p.hoff[a];
        s_m[tid] = e3(gl_add(h[0], gl_mul(h[3], 7)), h[1], h[2]);
        const uint32_t j = tid < p.k ? tid : 0u;
        const uint64_t* c = cells + p.boff[j];
        s_01[tid] = e_add(zc_block_at(c, p.ne[j], 0), zc_block_at(c, p.ne[j], 1));
    }
    __syncthreads();
    if (tid == 0u) {
#pragma unroll 1
        for (uint32_t a = 0; a < p.nf; a++) {
            st3(S->m[a], s_m[a]);
            st3(S->kap[a], e_zero());
        }
        E3 suf = e_zero();
        st3(S->suffix[p.k], suf);
#pragma unroll 1
        for (uint32_t q = 0; q < p.k; q++) {
            const uint32_t j = p.k - 1u - q;
            suf = e_add(suf, s_01[j]);
            st3(S->suffix[j], suf);
        }
        st3(proof, e_mulb(suf, 1ULL << (p.k - 1u)));
        st3(S->fixed, e_zero());
    }
    __syncthreads();
    zc_absorb(ch, p.keys.ab, s_buf, p.t_mu, 24u,
              [&](uint32_t i) -> uint32_t { return (uint32_t)(proof[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 eps = zc_squeeze3(ch, p.keys, p.t_eps);
    if (tid == 0u) {
        st3(S->eps, eps);
#pragma unroll 1
        for (uint32_t a = 0; a < p.nf; a++) {
            const E3 m = s_m[a];
            const bool now = p.t_of[a] == 0u;
#pragma unroll 1
            for (uint32_t x = 0; x <= p.d0; x++) st3(S->offs[a][x], e_sel(now, e_mulb(m, kappa_int(x)), e_zero()));
        }
        zc_ch_store(tx, ch);
    }
}

// Round j. PH 0: round 0 on the base columns, no mask offset (base arithmetic
// for the gate); PH 3: round 0 with offsets; PH 1: round 1, folds the base
// columns by r_0; PH 2: round >= 2, folds the E tables by r_{j-1}. PH 1 and 2
// write the folded tables T_{j-1} for round j + 1.
template <class G, int D, int PH>
__global__ void __launch_bounds__(TPB, 1) zc_k_round(const uint64_t* __restrict__ in_at,
                                                     const uint64_t* __restrict__ in_eq,
                                                     uint64_t* __restrict__ out_at, uint64_t* __restrict__ out_eq,
                                                     const ZcState* __restrict__ S, uint64_t* __restrict__ part,
                                                     const __grid_constant__ ZcRoundP p) {
    constexpr int NF = G::NF;
    __shared__ E3 s_off[NF][D + 1];
    __shared__ E3 s_coef[MMAX];
    __shared__ E3 s_apow[2];
    __shared__ E3 s_r;
    __shared__ E3 s_red[TPB / 32][D + 1];
    const uint32_t tid = threadIdx.x;
    if (tid < (uint32_t)(NF * (D + 1))) {
        const uint32_t a = tid / (D + 1), x = tid % (D + 1);
        s_off[a][x] = ld3(S->offs[a][x]);
    }
    if (tid < (uint32_t)MMAX) s_coef[tid] = ld3(S->coef[tid]);
    if (tid < 2u) s_apow[tid] = ld3(S->apow[tid + 1u]);
    if ((PH == 1 || PH == 2) && tid == 0u) s_r = ld3(S->r[p.j - 1u]);
    __syncthreads();
    const typename G::Ctx cx = G::ctx(S, s_apow);

    E3 acc[D + 1];
#pragma unroll
    for (int x = 0; x <= D; x++) acc[x] = e_zero();

    const uint64_t step = (uint64_t)gridDim.x * TPB;
    for (uint64_t i = (uint64_t)blockIdx.x * TPB + tid; i < p.n_pairs; i += step) {
        if (PH == 0) {
            uint64_t cur[NF], df[NF];
#pragma unroll
            for (int a = 0; a < NF; a++) {
                cur[a] = 0;
                df[a] = 0;
                if ((uint32_t)a < p.nf) {
                    const uint64_t* c = in_at + p.in_off[a] + 2u * i;
                    cur[a] = c[0];
                    df[a] = gl_sub(c[1], c[0]);
                }
            }
            E3 ecur = ld3(in_eq + 6u * i);
            const E3 edf = e_sub(ld3(in_eq + 6u * i + 3u), ecur);
#pragma unroll 1
            for (int x = 0; x <= D; x++) {
                if (x > 0) {
                    ecur = e_add(ecur, edf);
#pragma unroll
                    for (int a = 0; a < NF; a++) cur[a] = gl_add(cur[a], df[a]);
                }
                const E3 t = e_mul(ecur, G::eval_b(cx, cur, s_coef, p));
#pragma unroll
                for (int xx = 0; xx <= D; xx++)
                    if (xx == x) acc[xx] = e_add(acc[xx], t);
            }
        } else {
            E3 cur[NF], df[NF];
            E3 ecur, edf;
#pragma unroll
            for (int a = 0; a < NF; a++) {
                cur[a] = e_zero();
                df[a] = e_zero();
            }
            if (PH == 3) {
#pragma unroll
                for (int a = 0; a < NF; a++) {
                    if ((uint32_t)a < p.nf) {
                        const uint64_t* c = in_at + p.in_off[a] + 2u * i;
                        cur[a] = e_base(c[0]);
                        df[a] = e_base(gl_sub(c[1], c[0]));
                    }
                }
                ecur = ld3(in_eq + 6u * i);
                edf = e_sub(ld3(in_eq + 6u * i + 3u), ecur);
            } else {
                const E3 r = s_r;
#pragma unroll
                for (int a = 0; a < NF; a++) {
                    if ((uint32_t)a < p.nf) {
                        E3 f0, f1;
                        if (PH == 1) {
                            const uint64_t* c = in_at + p.in_off[a] + 4u * i;
                            f0 = e_add(e_base(c[0]), e_mulb(r, gl_sub(c[1], c[0])));
                            f1 = e_add(e_base(c[2]), e_mulb(r, gl_sub(c[3], c[2])));
                        } else {
                            const uint64_t* c = in_at + p.in_off[a] + 12u * i;
                            const E3 x0 = ld3(c), x1 = ld3(c + 3), x2 = ld3(c + 6), x3 = ld3(c + 9);
                            f0 = e_add(x0, e_mul(r, e_sub(x1, x0)));
                            f1 = e_add(x2, e_mul(r, e_sub(x3, x2)));
                        }
                        uint64_t* o = out_at + p.out_off[a] + 6u * i;
                        st3(o, f0);
                        st3(o + 3, f1);
                        cur[a] = f0;
                        df[a] = e_sub(f1, f0);
                    }
                }
                const uint64_t* q = in_eq + 12u * i;
                const E3 e0 = ld3(q), e1 = ld3(q + 3), e2 = ld3(q + 6), e3v = ld3(q + 9);
                const E3 g0 = e_add(e0, e_mul(r, e_sub(e1, e0)));
                const E3 g1 = e_add(e2, e_mul(r, e_sub(e3v, e2)));
                st3(out_eq + 6u * i, g0);
                st3(out_eq + 6u * i + 3u, g1);
                ecur = g0;
                edf = e_sub(g1, g0);
            }
#pragma unroll 1
            for (int x = 0; x <= D; x++) {
                if (x > 0) {
                    ecur = e_add(ecur, edf);
#pragma unroll
                    for (int a = 0; a < NF; a++) cur[a] = e_add(cur[a], df[a]);
                }
                E3 t;
                if constexpr (G::LAZY) {
                    t = e_mul(ecur, G::eval_lazy(cx, cur, &s_off[0][0], (uint32_t)(D + 1), (uint32_t)x, s_coef, p));
                } else {
                    E3 v[NF];
#pragma unroll
                    for (int a = 0; a < NF; a++) {
                        v[a] = cur[a];
                        if ((p.offmask >> a) & 1u) v[a] = e_add(cur[a], s_off[a][x]);
                    }
                    t = e_mul(ecur, G::eval(cx, v, s_coef, p));
                }
#pragma unroll
                for (int xx = 0; xx <= D; xx++)
                    if (xx == x) acc[xx] = e_add(acc[xx], t);
            }
        }
    }

#pragma unroll
    for (int x = 0; x <= D; x++) {
        const E3 v = zc_warp_sum(acc[x]);
        if ((tid & 31u) == 0u) s_red[tid >> 5][x] = v;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int x = 0; x <= D; x++) {
            E3 v = e_zero();
            if (tid < (uint32_t)(TPB / 32)) v = s_red[tid][x];
            v = zc_warp_sum(v);
            if (tid == 0u) st3(part + 3u * ((uint64_t)blockIdx.x * (D + 1) + x), v);
        }
    }
}

__global__ void __launch_bounds__(TPB) zc_k_finish(ZkmlTvZcTx* tx, ZcState* S, const uint64_t* part,
                                                   const uint64_t* cells, uint64_t* proof,
                                                   const __grid_constant__ ZcFinishP p) {
    __shared__ uint32_t s_buf[TPB];
    __shared__ E3 s_red[TPB];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    const uint64_t* cb = cells + p.boff;
    uint64_t* msg = proof + p.poff;
    const E3 eps = ld3(S->eps), fixed = ld3(S->fixed);
    const uint32_t sh = p.j + 1u < p.k ? p.k - 2u - p.j : 0u;
    const E3 later = e_mulb(ld3(S->suffix[p.j + 1u]), 1ULL << sh);
    const uint64_t pw = 1ULL << (p.k - 1u - p.j);
#pragma unroll 1
    for (uint32_t x = 0; x <= p.d; x++) {
        E3 v = e_zero();
#pragma unroll
        for (uint32_t q = 0; q < (uint32_t)(MAXB / TPB); q++) {
            const uint32_t b = q * TPB + tid;
            const bool in = b < p.nb;
            const E3 t = ld3(part + 3u * ((uint64_t)(in ? b : 0u) * (p.d + 1u) + x));
            v = e_add(v, e_sel(in, t, e_zero()));
        }
        s_red[tid] = zc_warp_all(v);
        __syncthreads();
        E3 g = e_zero();
#pragma unroll
        for (int w = 0; w < TPB / 32; w++) g = e_add(g, s_red[32 * w]);
        __syncthreads();
        const E3 h = e_add(e_add(e_mul(eps, g), e_mulb(e_add(fixed, zc_block_at(cb, p.ne, x)), pw)), later);
        if (tid == 0u && x != 1u) st3(msg + 3u * (x == 0u ? 0u : x - 1u), h);
    }
    __syncthreads();
    zc_absorb(ch, p.keys.ab, s_buf, p.t_round, 24u * p.d,
              [&](uint32_t i) -> uint32_t { return (uint32_t)(msg[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 r = zc_squeeze3(ch, p.keys, p.t_ch);
    const E3 kr = e_mul(r, e_sub(e_one(), r));
    const E3 fx = e_add(fixed, zc_block_eval(cb, p.ne, r));
    if (tid == 0u) {
        st3(S->r[p.j], r);
        st3(S->fixed, fx);
        const bool more = p.j + 1u < p.k;
#pragma unroll 1
        for (uint32_t a = 0; a < p.nf; a++) {
            const E3 kv = e_sel(p.t_of[a] == p.j, kr, ld3(S->kap[a]));
            st3(S->kap[a], kv);
            const E3 m = ld3(S->m[a]);
            const bool next = p.t_of[a] == p.j + 1u;
            const E3 mk = e_mul(m, kv);
#pragma unroll 1
            for (uint32_t x = 0; more && x <= p.dn; x++)
                st3(S->offs[a][x], e_sel(next, e_mulb(m, kappa_int(x)), mk));
        }
        zc_ch_store(tx, ch);
    }
}

__global__ void __launch_bounds__(32) zc_k_final(ZkmlTvZcTx* tx, ZcState* S, const uint64_t* tab, uint64_t* proof,
                                                 const __grid_constant__ ZcFinalP p) {
    __shared__ uint32_t s_buf[128];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    const E3 r = ld3(S->r[p.k - 1u]);
    uint64_t* fin = proof + p.poff;
    if (tid == 0u) {
#pragma unroll 1
        for (uint32_t a = 0; a < p.nf; a++) {
            const uint64_t* t = tab + (uint64_t)a * p.stride;
            const E3 x0 = ld3(t), x1 = ld3(t + 3);
            st3(fin + 3u * a, e_add(e_add(x0, e_mul(r, e_sub(x1, x0))), e_mul(ld3(S->m[a]), ld3(S->kap[a]))));
        }
    }
    __syncthreads();
    zc_absorb(ch, p.keys.ab, s_buf, p.t_fin, 24u * p.nf,
              [&](uint32_t i) -> uint32_t { return (uint32_t)(fin[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    if (tid == 0u) zc_ch_store(tx, ch);
}

// out_t[i] = in_t[2i] + r (in_t[2i+1] - in_t[2i]) for table t = blockIdx.y.
__global__ void __launch_bounds__(TPB) zc_k_fold(const uint64_t* in, uint64_t* out, const uint64_t* r3,
                                                 const __grid_constant__ ZcFoldP p) {
    const E3 r = ld3(r3);
    const uint64_t* src = in + (uint64_t)blockIdx.y * p.in_stride;
    uint64_t* dst = out + (uint64_t)blockIdx.y * p.out_stride;
    for (uint64_t i = (uint64_t)blockIdx.x * TPB + threadIdx.x; i < p.n_out; i += (uint64_t)gridDim.x * TPB) {
        E3 f;
        if (p.base_in) {
            f = e_add(e_base(src[2u * i]), e_mulb(r, gl_sub(src[2u * i + 1u], src[2u * i])));
        } else {
            const E3 a = ld3(src + 6u * i), b = ld3(src + 6u * i + 3u);
            f = e_add(a, e_mul(r, e_sub(b, a)));
        }
        st3(dst + 3u * i, f);
    }
}

// ---------------------------------------------------------------------------
// Host: statement checks (ports of deg5_zc.rs), plan, layout, encode, launch
// ---------------------------------------------------------------------------

struct ZcRun {
    uint32_t k, nf, ngates, nmono, kind;
    uint32_t degs[KMAX], ne[KMAX], poff[KMAX];
    uint32_t ngroups, ts[NFMAX], group_of[NFMAX], t_of[NFMAX];
    uint32_t proof_words, stmt_len;
    uint64_t sB, sA, cells_end;  // words per table: B holds round 1's output, A (half) round 2's
    size_t o_eq, o_a, o_b, o_part, bytes;
    uint8_t stmt[STMT_MAX];
};

static inline uint32_t zc_block_cells(uint32_t d) { return d <= 3u ? 16u : 32u; }

static uint32_t zc_round_deg(const ZkmlTvZcStatement& s, uint32_t inside) {
    uint32_t top = 0;
    for (uint32_t m = 0; m < s.nmono; m++) {
        uint32_t d = 0;
        for (uint32_t f = 0; f < s.mono_npow[m]; f++) {
            d += s.mono_exp[m][f];
            if ((inside >> s.mono_atom[m][f]) & 1u) d += s.mono_exp[m][f];
        }
        if (d > top) top = d;
    }
    return 1u + top > (uint32_t)RDMIN ? 1u + top : (uint32_t)RDMIN;
}

static int zc_gates_ok(const ZkmlTvZcStatement& s) {
    if (s.k < 2u || s.k > (uint32_t)KMAX) return ZC_ERR_FORM;
    if (s.nf < 1u || s.nf > (uint32_t)NFMAX || s.ngates < 1u || s.ngates > (uint32_t)GMAX) return ZC_ERR_FORM;
    if (s.nmono < s.ngates || s.nmono > (uint32_t)MMAX || s.plan > 2u) return ZC_ERR_FORM;
    if (s.mono_gate[0] != 0u || s.mono_gate[s.nmono - 1] != s.ngates - 1u) return ZC_ERR_FORM;
    for (uint32_t m = 0; m < s.nmono; m++) {
        if (m > 0 && s.mono_gate[m] != s.mono_gate[m - 1] && s.mono_gate[m] != s.mono_gate[m - 1] + 1u)
            return ZC_ERR_FORM;
        if (s.mono_npow[m] > (uint32_t)FMAX) return ZC_ERR_FORM;
        for (int c = 0; c < 3; c++)
            if (s.mono_coef[m][c] >= P) return ZC_ERR_FORM;
        uint32_t deg = 0, seen = 0;
        for (uint32_t f = 0; f < s.mono_npow[m]; f++) {
            const uint32_t a = s.mono_atom[m][f], e = s.mono_exp[m][f];
            if (a >= s.nf || e == 0u || e > (uint32_t)GATE_DEG_MAX || ((seen >> a) & 1u)) return ZC_ERR_FORM;
            seen |= 1u << a;
            deg += e;
        }
        if (deg > (uint32_t)GATE_DEG_MAX) return ZC_ERR_FORM;
    }
    return 0;
}

static int zc_plan_groups(const ZkmlTvZcStatement& s, uint32_t ngroups, const uint32_t* gof, ZcRun& R) {
    if (ngroups > s.k) return ZC_ERR_PLAN;
    const uint32_t base = zc_round_deg(s, 0);
    uint32_t degs[KMAX], ts[NFMAX];
    for (uint32_t j = 0; j < s.k; j++) degs[j] = base;
    for (uint32_t g = 0; g < ngroups; g++) {
        ts[g] = s.k - 1u - g;
        uint32_t mask = 0;
        for (uint32_t a = 0; a < s.nf; a++)
            if (gof[a] == g) mask |= 1u << a;
        degs[ts[g]] = zc_round_deg(s, mask);
    }
    for (uint32_t j = 0; j < s.k; j++)
        if (degs[j] < 2u || degs[j] > (uint32_t)DMAX) return ZC_ERR_PLAN;
    R.ngroups = ngroups;
    for (uint32_t j = 0; j < s.k; j++) R.degs[j] = degs[j];
    for (uint32_t g = 0; g < ngroups; g++) R.ts[g] = ts[g];
    for (uint32_t a = 0; a < s.nf; a++) {
        R.group_of[a] = gof[a];
        R.t_of[a] = ts[gof[a]];
    }
    return 0;
}

// mask_plan: Last, Staggered, or Auto (Last when every round fits).
static int zc_plan(const ZkmlTvZcStatement& s, ZcRun& R) {
    uint32_t last[NFMAX], stag[NFMAX];
    for (uint32_t a = 0; a < NFMAX; a++) {
        last[a] = 0;
        stag[a] = a;
    }
    if (s.plan == 1u) return zc_plan_groups(s, 1, last, R);
    if (s.plan == 2u) return zc_plan_groups(s, s.nf, stag, R);
    if (zc_plan_groups(s, 1, last, R) == 0) return 0;
    return zc_plan_groups(s, s.nf, stag, R);
}

static int zc_layout_ok(const ZkmlTvZcStatement& s, ZcRun& R) {
    uint64_t at[2 * NFMAX + KMAX], en[2 * NFMAX + KMAX];
    int n = 0;
    auto put = [&](uint64_t a, uint64_t w) -> bool {
        if (a % w != 0 || a > ~0ULL - w) return false;
        at[n] = a;
        en[n] = a + w;
        n++;
        return true;
    };
    for (uint32_t a = 0; a < s.nf; a++)
        if (!put(s.cols[a], 1ULL << s.k)) return ZC_ERR_LAYOUT;
    for (uint32_t j = 0; j < s.k; j++)
        if (!put(s.blocks[j], zc_block_cells(R.degs[j]))) return ZC_ERR_LAYOUT;
    for (uint32_t a = 0; a < s.nf; a++)
        if (!put(s.homes[a], 4)) return ZC_ERR_LAYOUT;
    uint64_t end = 0;
    for (int i = 0; i < n; i++) {
        if (en[i] > end) end = en[i];
        for (int q = 0; q < n; q++)
            if (q != i && at[q] < en[i] && at[i] < en[q]) return ZC_ERR_LAYOUT;
    }
    R.cells_end = end;
    return 0;
}

static int zc_encode(const ZkmlTvZcStatement& s, ZcRun& R) {
    uint32_t len = 0;
    bool over = false;
    auto put = [&](uint64_t x) {
        if (len + 8u > (uint32_t)STMT_MAX) {
            over = true;
            return;
        }
        for (int i = 0; i < 8; i++) R.stmt[len++] = (uint8_t)(x >> (8 * i));
    };
    put(s.k);
    put(s.nf);
    put(s.plan);
    put(s.ngates);
    for (uint32_t g = 0; g < s.ngates; g++) {
        uint32_t cnt = 0;
        for (uint32_t m = 0; m < s.nmono; m++) cnt += s.mono_gate[m] == g;
        put(cnt);
        for (uint32_t m = 0; m < s.nmono; m++) {
            if (s.mono_gate[m] != g) continue;
            for (int c = 0; c < 3; c++) put(s.mono_coef[m][c]);
            put(s.mono_npow[m]);
            for (uint32_t f = 0; f < s.mono_npow[m]; f++) {
                put(s.mono_atom[m][f]);
                put(s.mono_exp[m][f]);
            }
        }
    }
    put(s.oracle);
    put(s.nf);
    for (uint32_t a = 0; a < s.nf; a++) put(s.cols[a]);
    put(s.k);
    for (uint32_t j = 0; j < s.k; j++) put(s.blocks[j]);
    put(s.nf);
    for (uint32_t a = 0; a < s.nf; a++) put(s.homes[a]);
    if (over) return ZC_ERR_LONG;
    R.stmt_len = len;
    return 0;
}

// Canonical gate forms by exact structure (else the generic evaluator).
static bool zc_mono_is(const ZkmlTvZcStatement& s, uint32_t m, uint32_t g, bool neg, uint32_t np, const uint32_t* aa,
                       const uint32_t* ee) {
    const uint64_t c0 = neg ? P - 1u : 1u;
    if (s.mono_gate[m] != g || s.mono_coef[m][0] != c0 || s.mono_coef[m][1] != 0u || s.mono_coef[m][2] != 0u ||
        s.mono_npow[m] != np)
        return false;
    for (uint32_t f = 0; f < np; f++)
        if (s.mono_atom[m][f] != aa[f] || s.mono_exp[m][f] != ee[f]) return false;
    return true;
}
static uint32_t zc_classify(const ZkmlTvZcStatement& s) {
    static const uint32_t A0[1] = {0}, E1[1] = {1}, E2[1] = {2}, ABCD[4] = {0, 1, 2, 3}, E1111[4] = {1, 1, 1, 1};
    static const uint32_t A4[1] = {4}, A12[2] = {1, 2}, E11[2] = {1, 1}, A3[1] = {3}, A56[2] = {5, 6}, E21[2] = {2, 1};
    if (s.nf == 1u && s.ngates == 1u && s.nmono == 2u && zc_mono_is(s, 0, 0, false, 1, A0, E1) &&
        zc_mono_is(s, 1, 0, true, 1, A0, E2))
        return KIND_BIT;
    if (s.nf == 5u && s.ngates == 1u && s.nmono == 2u && zc_mono_is(s, 0, 0, false, 4, ABCD, E1111) &&
        zc_mono_is(s, 1, 0, true, 1, A4, E1))
        return KIND_ABCDE;
    if (s.nf == 7u && s.ngates == 3u && s.nmono == 7u && zc_mono_is(s, 0, 0, false, 1, A0, E1) &&
        zc_mono_is(s, 1, 0, true, 1, A0, E2) && zc_mono_is(s, 2, 1, false, 2, A12, E11) &&
        zc_mono_is(s, 3, 1, false, 1, A3, E1) && zc_mono_is(s, 4, 1, true, 1, A4, E1) &&
        zc_mono_is(s, 5, 2, false, 2, A56, E11) && zc_mono_is(s, 6, 2, true, 2, A56, E21))
        return KIND_RNE;
    return KIND_GEN;
}

static int zc_resolve(const ZkmlTvZcStatement* st, ZcRun& R) {
    if (!st) return ZC_ERR_NULL;
    memset(&R, 0, sizeof R);
    const ZkmlTvZcStatement& s = *st;
    int rc = zc_gates_ok(s);
    if (rc) return rc;
    if ((rc = zc_plan(s, R))) return rc;
    if ((rc = zc_layout_ok(s, R))) return rc;
    if ((rc = zc_encode(s, R))) return rc;
    R.k = s.k;
    R.nf = s.nf;
    R.ngates = s.ngates;
    R.nmono = s.nmono;
    R.kind = zc_classify(s);
    uint32_t w = 3;
    for (uint32_t j = 0; j < s.k; j++) {
        R.ne[j] = R.degs[j] <= 3u ? 2u : 3u;
        R.poff[j] = w;
        w += 3u * R.degs[j];
    }
    R.proof_words = w + 3u * s.nf;
    R.sB = 3ULL << (s.k - 1u);
    R.sA = 3ULL << (s.k - 2u);
    const size_t st_b = (sizeof(ZcState) + 255u) & ~(size_t)255u;
    R.o_eq = st_b;
    R.o_a = R.o_eq + 8ULL * (3ULL << s.k);
    R.o_b = R.o_a + 8ULL * (s.nf + 1u) * R.sA;
    R.o_part = R.o_b + 8ULL * (s.nf + 1u) * R.sB;
    R.bytes = R.o_part + 8ULL * MAXB * (DMAX + 1) * 3;
    return 0;
}

struct ZcPtrs {
    ZcState* S;
    uint64_t *eq0, *A, *B, *part;
};

// Device byte spans [a, b), in 128 bits so no end wraps.
typedef unsigned __int128 u128;
struct ZcSpan {
    u128 a, b;
};
static inline ZcSpan zc_span(const void* p, u128 bytes) {
    const u128 a = (uintptr_t)p;
    return ZcSpan{a, a + bytes};
}
static inline bool zc_meet(const ZcSpan& x, const ZcSpan& y) { return x.a < y.b && y.a < x.b; }

static int zc_prepare(const ZkmlTvZcStatement* st, const ZkmlTvZcDevIO* io, int eval_kind, ZcRun& R, ZcPtrs& q) {
    int rc = zc_resolve(st, R);
    if (rc) return rc;
    if (!io || !io->cells || !io->tx || !io->proof || !io->work) return ZC_ERR_NULL;
    if (eval_kind < 0 || eval_kind > 1 || io->work_bytes < R.bytes || io->ncells < R.cells_end ||
        ((uintptr_t)io->work & 255u))
        return ZC_ERR_IO;
    // the cells read, the work, the proof and the chain state never share bytes
    const ZcSpan sc = zc_span(io->cells, 8 * (u128)io->ncells), sw = zc_span(io->work, R.bytes);
    const ZcSpan sp = zc_span(io->proof, 8 * (u128)R.proof_words), st_ = zc_span(io->tx, sizeof(ZkmlTvZcTx));
    if (zc_meet(sc, sw) || zc_meet(sc, sp) || zc_meet(sc, st_) || zc_meet(sw, sp) || zc_meet(sw, st_) ||
        zc_meet(sp, st_))
        return ZC_ERR_IO;
    if (eval_kind == 1) R.kind = KIND_GEN;
    char* base = (char*)io->work;
    q.S = (ZcState*)base;
    q.eq0 = (uint64_t*)(base + R.o_eq);
    q.A = (uint64_t*)(base + R.o_a);
    q.B = (uint64_t*)(base + R.o_b);
    q.part = (uint64_t*)(base + R.o_part);
    return 0;
}

static inline int zc_launched() { return cudaGetLastError() == cudaSuccess ? 0 : ZC_ERR_LAUNCH; }

// R-SC3: zero the secret scratch on the stream (graph capturable). A pending
// or sticky CUDA error is reported, not cleared.
static int zc_scrub(void* work, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (!work) return ZC_ERR_NULL;
    if (cudaMemsetAsync(work, 0, bytes, stream) != cudaSuccess) return ZC_ERR_LAUNCH;
    return cudaPeekAtLastError() == cudaSuccess ? 0 : ZC_ERR_LAUNCH;
}
#ifdef TV_DEG5_ZC_MAIN
static bool g_plant_skip_scrub = false;      // harness only: the R-SC3 canary must catch the skip
static uint32_t g_plant_kc2_fail = 0xFFFFFFFFu;  // harness only: kc2 round j fails past the checks
#define ZC_SCRUB_ON (!tv_zc::g_plant_skip_scrub)
#else
#define ZC_SCRUB_ON true
#endif

static int zc_enqueue_begin(const ZkmlTvZcStatement& s, const ZcRun& R, const ZkmlTvZcDevIO* io, const ZcPtrs& q,
                            const ZcKeys& keys, cudaStream_t stream) {
    if (cudaMemsetAsync(q.S, 0, sizeof(ZcState), stream) != cudaSuccess) return ZC_ERR_LAUNCH;
    ZcSetupP sp;
    memset(&sp, 0, sizeof sp);
    sp.keys = keys;
    sp.t_stmt = zc_tag("tv/zc_stmt");
    sp.t_tau = zc_tag("tv/zc_tau");
    sp.t_alpha = zc_tag("tv/zc_alpha");
    sp.k = R.k;
    sp.ngates = R.ngates;
    sp.nmono = R.nmono;
    sp.stmt_len = R.stmt_len;
    for (uint32_t m = 0; m < R.nmono; m++) {
        sp.mgate[m] = s.mono_gate[m];
        for (int c = 0; c < 3; c++) sp.mcoef[m][c] = s.mono_coef[m][c];
    }
    memcpy(sp.stmt, R.stmt, R.stmt_len);
    zc_k_setup<<<1, 32, 0, stream>>>(io->tx, q.S, sp);
    ZcEqP ep;
    ep.k = R.k;
    ep.pad = 0;
    ep.n = 1ULL << R.k;
    uint64_t nbe = ((ep.n >> 3) + TPB - 1) / TPB;
    if (nbe < 1) nbe = 1;
    if (nbe > 4096) nbe = 4096;
    zc_k_eq<<<(unsigned)nbe, TPB, 0, stream>>>(reinterpret_cast<const uint64_t*>(q.S), q.eq0, ep);
    ZcMaskP mp;
    memset(&mp, 0, sizeof mp);
    mp.keys = keys;
    mp.t_mu = zc_tag("msc/mu_t");
    mp.t_eps = zc_tag("msc/eps");
    mp.k = R.k;
    mp.nf = R.nf;
    mp.d0 = R.degs[0];
    for (uint32_t j = 0; j < R.k; j++) {
        mp.boff[j] = s.blocks[j];
        mp.ne[j] = R.ne[j];
    }
    for (uint32_t a = 0; a < R.nf; a++) {
        mp.hoff[a] = s.homes[a];
        mp.t_of[a] = R.t_of[a];
    }
    zc_k_masks<<<1, 32, 0, stream>>>(io->tx, q.S, io->cells, io->proof, mp);
    return zc_launched();
}

template <class G, int D>
static void zc_go(int ph, unsigned nb, cudaStream_t s, const uint64_t* ia, const uint64_t* ie, uint64_t* oa,
                  uint64_t* oe, const ZcState* S, uint64_t* part, const ZcRoundP& p) {
    if (ph == 0)
        zc_k_round<G, D, 0><<<nb, TPB, 0, s>>>(ia, ie, oa, oe, S, part, p);
    else if (ph == 1)
        zc_k_round<G, D, 1><<<nb, TPB, 0, s>>>(ia, ie, oa, oe, S, part, p);
    else
        zc_k_round<G, D, 2><<<nb, TPB, 0, s>>>(ia, ie, oa, oe, S, part, p);
}
template <int D>
static void zc_go3(unsigned nb, cudaStream_t s, const uint64_t* ia, const uint64_t* ie, uint64_t* oa, uint64_t* oe,
                   const ZcState* S, uint64_t* part, const ZcRoundP& p) {
    zc_k_round<GGen, D, 3><<<nb, TPB, 0, s>>>(ia, ie, oa, oe, S, part, p);
}

// The kernel of 1 round: the canonical gate where its degree set has it, else generic.
static uint32_t zc_round_kind(uint32_t kind, uint32_t d, int ph) {
    if (ph == 3) return KIND_GEN;
    if (kind == KIND_BIT && (d == 3u || d == 5u)) return KIND_BIT;
    if (kind == KIND_ABCDE && (d == 5u || d == 6u)) return KIND_ABCDE;
    if (kind == KIND_RNE && d >= 4u && d <= 7u) return KIND_RNE;
    return KIND_GEN;
}

static int zc_enqueue_round(const ZcRun& R, const ZkmlTvZcDevIO* io, const ZkmlTvZcStatement& s, const ZcPtrs& q,
                            const ZcKeys& keys, uint32_t j, cudaStream_t stream) {
    if (j >= R.k) return ZC_ERR_ROUND;
    const uint32_t d = R.degs[j];
    ZcRoundP rp;
    memset(&rp, 0, sizeof rp);
    rp.n_pairs = 1ULL << (R.k - 1u - j);
    rp.j = j;
    rp.nf = R.nf;
    rp.nmono = R.nmono;
    for (uint32_t a = 0; a < R.nf; a++)
        if (R.t_of[a] <= j) rp.offmask |= 1u << a;
    for (uint32_t m = 0; m < R.nmono; m++) {
        rp.npow[m] = s.mono_npow[m];
        for (uint32_t f = 0; f < s.mono_npow[m]; f++) {
            rp.atom[m][f] = s.mono_atom[m][f];
            rp.ex[m][f] = s.mono_exp[m][f];
        }
    }
    const int ph = j == 0u ? (rp.offmask ? 3 : 0) : (j == 1u ? 1 : 2);
    // round j >= 1 writes T_{j-1} to buf(j - 1): B (full) for j = 1, then A and B in turn
    auto buf = [&](uint32_t m) { return (m & 1u) ? q.A : q.B; };
    auto bst = [&](uint32_t m) { return (m & 1u) ? R.sA : R.sB; };
    const uint64_t* ia;
    const uint64_t* ie;
    uint64_t* oa = q.A;
    uint64_t* oe = q.A;
    if (ph == 2) {
        ia = buf(j - 2u);
        ie = ia + (uint64_t)R.nf * bst(j - 2u);
        for (uint32_t a = 0; a < R.nf; a++) rp.in_off[a] = (uint64_t)a * bst(j - 2u);
    } else {
        ia = io->cells;
        ie = q.eq0;
        for (uint32_t a = 0; a < R.nf; a++) rp.in_off[a] = s.cols[a];
    }
    if (ph == 1 || ph == 2) {
        oa = buf(j - 1u);
        oe = oa + (uint64_t)R.nf * bst(j - 1u);
        for (uint32_t a = 0; a < R.nf; a++) rp.out_off[a] = (uint64_t)a * bst(j - 1u);
    }
    uint64_t nb = (rp.n_pairs + TPB - 1) / TPB;
    if (nb < 1) nb = 1;
    if (nb > (uint64_t)MAXB) nb = MAXB;
    const unsigned nbu = (unsigned)nb;
    const uint32_t rk = zc_round_kind(R.kind, d, ph);
    if (ph == 3) {
        switch (d) {
            case 3: zc_go3<3>(nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 4: zc_go3<4>(nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 5: zc_go3<5>(nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 6: zc_go3<6>(nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            default: zc_go3<7>(nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
        }
    } else if (rk == KIND_BIT) {
        if (d == 3u) zc_go<GBit, 3>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp);
        else zc_go<GBit, 5>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp);
    } else if (rk == KIND_ABCDE) {
        if (d == 5u) zc_go<GAbcde, 5>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp);
        else zc_go<GAbcde, 6>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp);
    } else if (rk == KIND_RNE) {
        switch (d) {
            case 4: zc_go<GRne, 4>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 5: zc_go<GRne, 5>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 6: zc_go<GRne, 6>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            default: zc_go<GRne, 7>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
        }
    } else {
        switch (d) {
            case 3: zc_go<GGen, 3>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 4: zc_go<GGen, 4>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 5: zc_go<GGen, 5>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            case 6: zc_go<GGen, 6>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
            default: zc_go<GGen, 7>(ph, nbu, stream, ia, ie, oa, oe, q.S, q.part, rp); break;
        }
    }
    ZcFinishP fp;
    memset(&fp, 0, sizeof fp);
    fp.keys = keys;
    fp.t_round = zc_tag("sc/round");
    fp.t_ch = zc_tag("sc/ch");
    fp.k = R.k;
    fp.j = j;
    fp.d = d;
    fp.ne = R.ne[j];
    fp.dn = j + 1u < R.k ? R.degs[j + 1u] : 0u;
    fp.nf = R.nf;
    fp.nb = nbu;
    fp.boff = s.blocks[j];
    fp.poff = R.poff[j];
    for (uint32_t a = 0; a < R.nf; a++) fp.t_of[a] = R.t_of[a];
    zc_k_finish<<<1, TPB, 0, stream>>>(io->tx, q.S, q.part, io->cells, io->proof, fp);
    return zc_launched();
}

static int zc_enqueue_end(const ZcRun& R, const ZkmlTvZcDevIO* io, const ZcPtrs& q, const ZcKeys& keys,
                          cudaStream_t stream) {
    ZcFinalP p;
    memset(&p, 0, sizeof p);
    p.keys = keys;
    p.t_fin = zc_tag("sc/finals");
    p.k = R.k;
    p.nf = R.nf;
    p.stride = ((R.k - 2u) & 1u) ? R.sA : R.sB;
    p.poff = R.proof_words - 3u * R.nf;
    const uint64_t* tab = ((R.k - 2u) & 1u) ? q.A : q.B;
    zc_k_final<<<1, 32, 0, stream>>>(io->tx, q.S, tab, io->proof, p);
    const int rc = zc_launched();
    const int sc = (rc || ZC_SCRUB_ON) ? zc_scrub(io->work, R.bytes, stream) : 0;
    return rc ? rc : sc;
}

}  // namespace tv_zc

// ---------------------------------------------------------------------------
// C ABI (return 0, or a negative code: -1 null, -2 gate form, -3 no mask plan,
// -4 layout, -5 io or work size, -6 statement past 1 frame, -7 launch, -8 round)
// ---------------------------------------------------------------------------

extern "C" size_t zkml_tv_deg5_zc_work_bytes(const ZkmlTvZcStatement* st) {
    tv_zc::ZcRun R;
    return tv_zc::zc_resolve(st, R) ? 0 : R.bytes;
}

extern "C" int zkml_tv_deg5_zc_proof_words(const ZkmlTvZcStatement* st) {
    tv_zc::ZcRun R;
    const int rc = tv_zc::zc_resolve(st, R);
    return rc ? rc : (int)R.proof_words;
}

// Split API: begin, rounds 0..k-1 and end on 1 stream with 1 io. A call that
// fails past its checks enqueues the scrub of io->work before it returns; end
// scrubs after the finals. A caller that stops between calls (no end) must
// call zkml_tv_deg5_zc_scrub_dev on io->work. Graph reuse: a captured
// prove_dev (or the pieces) may be relaunched; each launch reads io->cells and
// io->tx as they are then (refresh them in place between launches) and leaves
// io->work zero.
// Setup, eq table, masks and mu_t; eval_kind 0 = canonical gate when it fits, 1 = generic.
extern "C" int zkml_tv_deg5_zc_begin_dev(const ZkmlTvZcStatement* st, const ZkmlTvZcDevIO* io, int eval_kind,
                                         cudaStream_t stream) {
    tv_zc::ZcRun R;
    tv_zc::ZcPtrs q;
    int rc = tv_zc::zc_prepare(st, io, eval_kind, R, q);
    if (rc) return rc;
    tv_zc::ZcKeys keys;
    tv_zc::zc_keys(&keys);
    if ((rc = tv_zc::zc_enqueue_begin(*st, R, io, q, keys, stream))) tv_zc::zc_scrub(io->work, R.bytes, stream);
    return rc;
}

// Round j (after begin and rounds 0..j-1 on the same stream): the fused fold
// and round evaluation kernel, then the round finisher (message, challenge).
extern "C" int zkml_tv_deg5_zc_round_dev(const ZkmlTvZcStatement* st, const ZkmlTvZcDevIO* io, uint32_t j,
                                         int eval_kind, cudaStream_t stream) {
    tv_zc::ZcRun R;
    tv_zc::ZcPtrs q;
    int rc = tv_zc::zc_prepare(st, io, eval_kind, R, q);
    if (rc) return rc;
    tv_zc::ZcKeys keys;
    tv_zc::zc_keys(&keys);
    if ((rc = tv_zc::zc_enqueue_round(R, io, *st, q, keys, j, stream))) tv_zc::zc_scrub(io->work, R.bytes, stream);
    return rc;
}

// Masked finals and their absorb (after round k - 1), then the scrub of work.
extern "C" int zkml_tv_deg5_zc_end_dev(const ZkmlTvZcStatement* st, const ZkmlTvZcDevIO* io, cudaStream_t stream) {
    tv_zc::ZcRun R;
    tv_zc::ZcPtrs q;
    int rc = tv_zc::zc_prepare(st, io, 0, R, q);
    if (rc) return rc;
    tv_zc::ZcKeys keys;
    tv_zc::zc_keys(&keys);
    return tv_zc::zc_enqueue_end(R, io, q, keys, stream);
}

// 1 proof on `stream`: io->tx moves from the caller's chain state to the state
// after sc/finals; io->proof gets mu_t, the rounds and the finals; io->work
// is zero again after the proof and after any error past the checks (R-SC3).
extern "C" int zkml_tv_deg5_zc_prove_dev(const ZkmlTvZcStatement* st, const ZkmlTvZcDevIO* io, int eval_kind,
                                         cudaStream_t stream) {
    tv_zc::ZcRun R;
    tv_zc::ZcPtrs q;
    int rc = tv_zc::zc_prepare(st, io, eval_kind, R, q);
    if (rc) return rc;
    tv_zc::ZcKeys keys;
    tv_zc::zc_keys(&keys);
    rc = tv_zc::zc_enqueue_begin(*st, R, io, q, keys, stream);
    for (uint32_t j = 0; rc == 0 && j < R.k; j++) rc = tv_zc::zc_enqueue_round(R, io, *st, q, keys, j, stream);
    if (rc == 0) return tv_zc::zc_enqueue_end(R, io, q, keys, stream);
    tv_zc::zc_scrub(io->work, R.bytes, stream);
    return rc;
}

// R-SC3: zero `bytes` of work on `stream` (graph capturable). 0; -1 null work
// with bytes > 0; -7 when the memset is refused or a CUDA error is pending
// (reported, not cleared).
extern "C" int zkml_tv_deg5_zc_scrub_dev(void* work, size_t bytes, cudaStream_t stream) {
    return tv_zc::zc_scrub(work, bytes, stream);
}

// out_t[i] = in_t[2i] + r (in_t[2i+1] - in_t[2i]), i < n_out, t < ntab; in is
// base (1 word per entry) when base_in, else E (3 words); out is E; r in E.
extern "C" int zkml_tv_deg5_zc_fold_dev(const uint64_t* in, uint64_t* out, const uint64_t* r, uint64_t n_out,
                                        uint32_t ntab, uint64_t in_stride, uint64_t out_stride, int base_in,
                                        cudaStream_t stream) {
    if (!in || !out || !r) return tv_zc::ZC_ERR_NULL;
    if (n_out == 0 || n_out > (1ULL << 58) || ntab == 0 || ntab > 65535u) return tv_zc::ZC_ERR_IO;
    // in, out and r must not alias: the spans of the ntab tables are disjoint
    typedef unsigned __int128 u128;
    const u128 i0 = (uintptr_t)in, o0 = (uintptr_t)out, r0 = (uintptr_t)r;
    const u128 i1 = i0 + 8 * ((u128)(ntab - 1u) * in_stride + (u128)(base_in ? 2u : 6u) * n_out);
    const u128 o1 = o0 + 8 * ((u128)(ntab - 1u) * out_stride + (u128)3u * n_out);
    if (i1 > ((u128)1 << 64) || o1 > ((u128)1 << 64)) return tv_zc::ZC_ERR_IO;
    if ((i0 < o1 && o0 < i1) || (r0 < o1 && o0 < r0 + 24)) return tv_zc::ZC_ERR_IO;
    if (ntab > 1u && (u128)out_stride < (u128)3u * n_out) return tv_zc::ZC_ERR_IO;
    tv_zc::ZcFoldP p;
    p.n_out = n_out;
    p.in_stride = in_stride;
    p.out_stride = out_stride;
    p.base_in = base_in ? 1u : 0u;
    p.pad = 0;
    uint64_t nb = (n_out + tv_zc::TPB - 1) / tv_zc::TPB;
    if (nb > 1024) nb = 1024;
    tv_zc::zc_k_fold<<<dim3((unsigned)nb, ntab), tv_zc::TPB, 0, stream>>>(in, out, r, p);
    return tv_zc::zc_launched();
}

// ===========================================================================
// Streaming masked zero-check for the T6 gate (kc2): the per-atom form of
// deg5_zc.rs. Up to 1,000 atoms on several oracles, atom a 2^m cells
// (m <= k) read by the top row bits (a column m = k, a scalar m = 0, else a
// top slice), CSR gates of degree <= 4, public selectors: an interval
// [lo, hi) or its complement, or a table of 2^k values in E. Relation:
// sum_x sum_g alpha^g W_g(x) P_g(F(x)) = 0 with W_g = eq(tau, .), or for a
// selected gate the 1 multilinear table W_s = eq(tau, .) sel_s, so a
// selector adds no round degree. Masks, rounds and transcript as above; the
// statement is bound by the 88-byte kc2 frame under tv/kc2_stmt (7 LE words
// "TVK2CZv1", k, nf, ngates, nmono, nsel, plan, then BLAKE3 of the kc2
// encoding; a selector id is BLAKE3 of its "TVK2SLv1" descriptor, equal ids
// share 1 weight table), so a proof verifies in verify_deg5_zc byte for byte
// (a deg5 statement given the deg5 frame gives the deg5 proof word for word).
//
// Per round j: kc2_k_fold writes T_j = T_{j-1}(r_{j-1}, .) for every table
// (atoms, weights, eq; an atom constant in x_{j-1} keeps its 2^m entries),
// adding m_a kappa(r_{j-1}) to the atoms masked on round j - 1; kc2_k_eval
// streams, per row pair, only the factors of each monomial (no per-atom
// register array) and sums at x = 0, 2, .., d_j; kc2_k_finish is zc_k_finish
// without the per-atom offsets. Atom addresses are public byte offsets from
// 1 secret anchor parameter, so every witness load is a load through a
// secret pointer for sass_taint.
// ===========================================================================
extern "C" {
// Atom a: 2^log_size canonical cells (log_size <= k) from cell offset of its
// oracle; base[offset] is cell 0 and base holds ncells cells. Row x reads
// cell x >> (k - log_size); offset is a multiple of 2^log_size.
typedef struct ZkmlTvKc2Atom {
    const uint64_t* base;
    uint64_t offset, ncells;
    uint32_t oracle;
    uint8_t log_size, pad[3];
} ZkmlTvKc2Atom;
// Selector: kind 3 an interval, the rows lo <= x < hi (lo < hi <= 2^k), or
// the other rows when complement is 1 (some row kept); kind 2 a table of 2^k
// row values, 3 canonical E coordinates each, at vals (device memory, not all
// 0, complement 0; plan_create copies it).
typedef struct ZkmlTvKc2Sel {
    uint32_t kind, complement;
    uint64_t lo, hi;
    const uint64_t* vals;
} ZkmlTvKc2Sel;
// P = sum_g alpha^g W_{sel g}(x) sum_{m in g} coef_m prod_{f in m} atom_f^exp_f
// (host arrays in CSR form; gate_sel indexes sels or is KC2_NONE, and may be
// null when nsel is 0; every selector is used). plan: 0 Auto (Last when every
// round fits, else Staggered), 1 Last (every atom on round k - 1), 2
// Staggered (atom a on round k - 1 - a, nf <= k), 3 mask_round[a] (a GPU
// extension, plan word 3; deg5_zc.rs states 1 and 2). Mask cells on
// mask_oracle (cell c at mask_cells[c], nmask cells): k round blocks (16
// cells when the round degree is <= 3, else 32, aligned) and nf homes (4,
// aligned).
typedef struct ZkmlTvKc2Statement {
    uint32_t k, nf, ngates, nmono, nfac, nsel, plan, pad;
    const uint32_t *gate_mono, *gate_sel, *mono_fac;
    const uint64_t* mono_coef;
    const uint32_t *fac_atom, *fac_exp;
    const ZkmlTvKc2Atom* atoms;
    const ZkmlTvKc2Sel* sels;
    const uint32_t* mask_round;
    const uint64_t* mask_cells;
    uint64_t nmask, mask_oracle;
    const uint64_t *blocks, *homes;
} ZkmlTvKc2Statement;
typedef struct ZkmlTvKc2Plan ZkmlTvKc2Plan;
typedef struct ZkmlTvKc2DevIO {
    ZkmlTvZcTx* tx;
    uint64_t* proof;
    void* work;
    size_t work_bytes;
} ZkmlTvKc2DevIO;
}

namespace tv_zc {

constexpr int KC2_NF = 1000, KC2_NFA = 1024, KC2_G = 1024, KC2_M = 8192, KC2_F = 32768, KC2_S = 64;
constexpr int KC2_T1 = 64, KC2_FRAME = 24576;  // finals kernel threads; frame bytes (24 chunks)
constexpr int KC2_FRAME_BYTES = 88;            // the kc2 statement frame
constexpr uint64_t KC2_ITEMS = 1ULL << 16;     // target pairs x gate chunks per round (eval)
constexpr uint32_t KC2_NONE = 0xFFFFFFFFu;
constexpr uint64_t KC2_MAGIC = 0x31765A43324B5654ULL;      // "TVK2CZv1"
constexpr uint64_t KC2_SEL_MAGIC = 0x31764C53324B5654ULL;  // "TVK2SLv1"
// absorb frames are 42 header bytes, the tag and the payload: tv/kc2_stmt and
// sc/round in 1 chunk, sc/finals in at most KC2_T1 chunks
static_assert(42 + 11 + KC2_FRAME_BYTES <= FRAME_MAX && KC2_FRAME_BYTES <= STMT_MAX, "tv/kc2_stmt in 1 chunk");
static_assert(42 + 8 + 24 * DMAX <= FRAME_MAX, "sc/round in 1 chunk");
static_assert(42 + 9 + 24 * KC2_NF <= KC2_FRAME && KC2_FRAME / 1024 <= KC2_T1, "sc/finals frame");
static_assert(KC2_G <= 1024 && KC2_G % TPB == 0 && KC2_NF <= KC2_NFA, "alpha powers on 10 bits; home slots");

struct Kc2State {
    uint64_t tau[KMAX][3], r[KMAX][3], eps[3], fixed[3], suffix[KMAX + 1][3];
    uint64_t apow[KC2_G][3], m[KC2_NFA][3];
    uint64_t trash[TPB][3];  // per-thread sink of st3_one
};
static_assert(offsetof(Kc2State, tau) == 0, "zc_k_eq reads tau at the state base");

// Public tables. Table t: atoms 0..nf-1, weights nf..nf+ns-1 (1 per distinct
// selector), eq nf+ns. Round-0 weights W_s = eq sel_s sit offW words past
// eq_0 (eq: offW 0).
struct Kc2Tab {
    uint64_t delta, offB, offA, home;  // anchor byte offset of cell 0 (atoms); T_j words in B, A; home cell
    uint64_t offW, lo, hi;             // weights and eq: round-0 words from eq_0; interval rows [lo, hi)
    const uint64_t* vals;              // table weights: 3 canonical words per row (plan memory)
    uint32_t kind, m, t, sk;           // kind 0 atom, 1 weight, 2 eq; m: log size; t: mask round;
                                       // sk: 0 interval, 1 its complement, 2 table
};
struct Kc2Gate {
    uint32_t m0, m1, sel, base0;  // monomials [m0, m1); selector table or KC2_NONE; base field on round 0
};
struct Kc2Mono {
    uint32_t f0, f1, cls, pad;  // factors [f0, f1); coef 0: in E, 1: +1, 2: -1, 3: in the base field
};
struct Kc2Fac {
    uint32_t atom, exp;
};

struct Kc2SetupP {
    ZcKeys keys;
    ZcTag t_stmt, t_tau, t_alpha;
    uint32_t k, stmt_len;
    uint32_t stmt[STMT_MAX / 4 + 1];
};
struct Kc2MaskP {
    ZcKeys keys;
    ZcTag t_mu, t_eps;
    uint32_t k, nf;
    uint64_t boff[KMAX];
    uint32_t ne[KMAX];
};
struct Kc2EvalP {
    uint64_t n_pairs;
    uint32_t j, ng, eq_t, inB;  // inB: T_j in B (j odd), else A
    uint32_t gsz, k;            // gridDim.y chunks of gsz gates (the last one shorter)
};
struct Kc2FoldP {
    uint64_t n_out;
    uint32_t j, srcB, dstB, k;
};
struct Kc2WselP {
    uint64_t n;
    uint32_t t0, pad;
};
struct Kc2FinishP {
    ZcKeys keys;
    ZcTag t_round, t_ch;
    uint32_t k, j, d, ne, nb, pad;
    uint64_t boff, poff;
};
struct Kc2FinalP {
    ZcKeys keys;
    ZcTag t_fin;
    uint32_t k, nf, inB, pad;
    uint64_t poff;
};

// Multi-chunk absorb (frame <= KC2_FRAME bytes, at most blockDim chunks):
// thread c hashes chunk c (counter c; clamped past the last), then a
// level-by-level parent pass (nodes 2t and 2t + 1, an odd last node carried
// up) to the root, which is BLAKE3's left-balanced tree. 1 chunk is the
// zc_absorb hash. s_cv: 2 blockDim rows of 8 words.
template <class F>
__device__ __forceinline__ void kc2_absorb(ZcCh& ch, const uint32_t* key, uint32_t* s_buf, uint32_t (*s_cv)[8],
                                           const ZcTag& tag, uint32_t plen, F pay) {
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t len = 42u + tag.n + plen;
    const uint32_t nch = (len + 1023u) >> 10, nw = nch << 8;
#pragma unroll 1
    for (uint32_t w0 = 0; w0 < nw; w0 += nt) s_buf[w0 + tid] = zc_fword(w0 + tid, ch.s, 0xA5u, tag, plen, len, pay);
    __syncthreads();
    uint32_t kk[8];
#pragma unroll
    for (int i = 0; i < 8; i++) kk[i] = key[i];
    {
        const uint32_t c = tid < nch ? tid : nch - 1u;
        const uint32_t cl = c + 1u == nch ? len - (c << 10) : 1024u;
        const uint32_t nb = (cl + 63u) >> 6;
        const uint32_t root = nch == 1u ? B3_ROOT : 0u;
        uint32_t cv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) cv[i] = kk[i];
#pragma unroll 1
        for (uint32_t b = 0; b < 16u; b++) {
            uint32_t m[16], o[16];
#pragma unroll
            for (int i = 0; i < 16; i++) m[i] = s_buf[(c << 8) + 16u * b + (uint32_t)i];
            const bool last = b + 1u == nb, live = b < nb;
            const uint32_t fl = B3_DKM | (b == 0u ? B3_CHUNK_START : 0u) | (last ? (B3_CHUNK_END | root) : 0u);
            b3_compress(cv, m, c, last ? cl - 64u * b : 64u, fl, o);
#pragma unroll
            for (int i = 0; i < 8; i++) cv[i] = live ? o[i] : cv[i];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) s_cv[tid][i] = cv[i];
    }
    __syncthreads();
    uint32_t n = nch, src = 0;
#pragma unroll 1
    while (n > 1u) {
        const uint32_t l = 2u * tid < n ? 2u * tid : n - 1u, r = 2u * tid + 1u < n ? 2u * tid + 1u : n - 1u;
        uint32_t m[16], o[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            m[i] = s_cv[src * nt + l][i];
            m[8 + i] = s_cv[src * nt + r][i];
        }
        b3_compress(kk, m, 0, 64u, B3_DKM | B3_PARENT | (n == 2u ? B3_ROOT : 0u), o);
        const bool pair = 2u * tid + 1u < n;
#pragma unroll
        for (int i = 0; i < 8; i++) s_cv[(src ^ 1u) * nt + tid][i] = pair ? o[i] : m[i];
        __syncthreads();
        n = (n + 1u) >> 1;
        src ^= 1u;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) ch.s[i] = s_cv[src * nt][i];
    __syncthreads();
}

__global__ void __launch_bounds__(TPB, 1) kc2_k_setup(ZkmlTvZcTx* tx, Kc2State* S, const __grid_constant__ Kc2SetupP p) {
    __shared__ uint32_t s_buf[FRAME_MAX / 4];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    zc_absorb(ch, p.keys.ab, s_buf, p.t_stmt, p.stmt_len,
              [&](uint32_t i) -> uint32_t { return (p.stmt[i >> 2] >> (8u * (i & 3u))) & 0xFFu; });
#pragma unroll 1
    for (uint32_t i = 0; i < p.k; i++) {
        const E3 t = zc_squeeze3(ch, p.keys, p.t_tau);
        if (tid == 0u) st3(S->tau[i], t);
    }
    const E3 al = zc_squeeze3(ch, p.keys, p.t_alpha);
    // alpha^g, g = tid + TPB u: square and multiply on the 10 bits of g (own slots)
#pragma unroll
    for (int u = 0; u < KC2_G / TPB; u++) {
        const uint32_t g = tid + (uint32_t)(TPB * u);
        E3 pw = e_one(), b = al;
#pragma unroll
        for (int q = 0; q < 10; q++) {
            pw = e_sel((g >> q) & 1u, e_mul(pw, b), pw);
            b = e_mul(b, b);
        }
        st3(S->apow[g], pw);
    }
    if (tid == 0u) zc_ch_store(tx, ch);
}

__global__ void __launch_bounds__(KC2_T1) kc2_k_masks(ZkmlTvZcTx* tx, Kc2State* S, const uint64_t* mcells,
                                                      uint64_t* proof, const Kc2Tab* __restrict__ tt,
                                                      const __grid_constant__ Kc2MaskP p) {
    __shared__ uint32_t s_buf[KC2_T1];
    __shared__ E3 s_01[KC2_T1];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    // home values m_a (own slots; a past nf reads atom 0's home and is never used)
#pragma unroll 1
    for (uint32_t a0 = 0; a0 < p.nf; a0 += KC2_T1) {
        const uint32_t a = a0 + tid;
        const uint64_t* h = mcells + tt[a < p.nf ? a : 0u].home;
        st3(S->m[a], e3(gl_add(h[0], gl_mul(h[3], 7)), h[1], h[2]));
    }
    {
        const uint32_t j = tid < p.k ? tid : 0u;
        const uint64_t* c = mcells + p.boff[j];
        s_01[tid] = e_add(zc_block_at(c, p.ne[j], 0), zc_block_at(c, p.ne[j], 1));
    }
    __syncthreads();
    if (tid == 0u) {
        E3 suf = e_zero();
        st3(S->suffix[p.k], suf);
#pragma unroll 1
        for (uint32_t q = 0; q < p.k; q++) {
            const uint32_t j = p.k - 1u - q;
            suf = e_add(suf, s_01[j]);
            st3(S->suffix[j], suf);
        }
        st3(proof, e_mulb(suf, 1ULL << (p.k - 1u)));
        st3(S->fixed, e_zero());
    }
    __syncthreads();
    zc_absorb(ch, p.keys.ab, s_buf, p.t_mu, 24u,
              [&](uint32_t i) -> uint32_t { return (uint32_t)(proof[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 eps = zc_squeeze3(ch, p.keys, p.t_eps);
    if (tid == 0u) {
        st3(S->eps, eps);
        zc_ch_store(tx, ch);
    }
}

// W_s(x) = eq(tau, x) sel_s(x) for weight table t0 + blockIdx.y, written
// offW words past eq_0 (the row test reads public row numbers and bounds).
__global__ void __launch_bounds__(TPB) kc2_k_wsel(uint64_t* eq0, const Kc2Tab* __restrict__ tt,
                                                  const __grid_constant__ Kc2WselP p) {
    const Kc2Tab T = tt[p.t0 + blockIdx.y];
    uint64_t* w = eq0 + T.offW;
    for (uint64_t x = (uint64_t)blockIdx.x * TPB + threadIdx.x; x < p.n; x += (uint64_t)gridDim.x * TPB) {
        const E3 e = ld3(eq0 + 3u * x);
        E3 v;
        if (T.sk == 2u) {
            const uint64_t* c = T.vals + 3u * x;
            v = e_mul(e, e3(c[0], c[1], c[2]));
        } else {
            const bool in = (x >= T.lo) & (x < T.hi);
            v = e_sel(in != (T.sk == 1u), e, e_zero());
        }
        st3(w + 3u * x, v);
    }
}

// The points x_q = 0, 2, 3, .., D of a round (q < D).
__device__ __forceinline__ constexpr uint64_t kc2_x(int q) { return q == 0 ? 0u : (uint64_t)q + 1u; }

// Entries (i0, i1) of the pair i of an atom of log size m on round j: an atom
// constant in x_j (j + m < k) reads entry i >> (k - j - m - 1) twice.
__device__ __forceinline__ void kc2_idx(uint32_t m, uint32_t j, uint32_t k, uint64_t i, uint64_t& i0, uint64_t& i1) {
    const bool cst = j + m < k;
    const uint32_t sh = cst ? k - j - m - 1u : 0u;
    i0 = cst ? i >> sh : 2u * i;
    i1 = cst ? i0 : i0 + 1u;
}
__device__ __forceinline__ const uint64_t* kc2_at(const uint8_t* anchor, uint64_t delta) {
    return reinterpret_cast<const uint64_t*>(reinterpret_cast<uintptr_t>(anchor) + delta);
}
// ~0 if b + tid < n, else 0. Opaque and redone per use, so no predicate lives
// across a pair body (ptxas would park carry predicates in a GPR under guards).
__device__ __forceinline__ uint64_t kc2_live(uint64_t b, uint32_t tid, uint64_t n) {
    uint64_t m;
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u64 x;\n\tcvt.u64.u32 x, %2;\n\tadd.u64 x, x, %1;\n\t"
        "setp.lt.u64 p, x, %3;\n\tselp.b64 %0, -1, 0, p;\n\t}"
        : "=l"(m)
        : "l"(b), "r"(tid), "l"(n));
    return m;
}
__device__ __forceinline__ E3 e_and(E3 v, uint64_t m) { return e3(v.c0 & m, v.c1 & m, v.c2 & m); }
// st3(q, v) only if b + tid < n: predicated stores, no branch region.
__device__ __forceinline__ void st3_if_lt(uint64_t b, uint32_t tid, uint64_t n, uint64_t* q, E3 v) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u64 x, a;\n\tcvt.u64.u32 x, %1;\n\tadd.u64 x, x, %0;\n\t"
        "setp.lt.u64 p, x, %2;\n\tcvta.to.global.u64 a, %3;\n\t@p st.global.u64 [a], %4;\n\t"
        "@p st.global.u64 [a+8], %5;\n\t@p st.global.u64 [a+16], %6;\n\t}"
        :
        : "l"(b), "r"(tid), "l"(n), "l"(q), "l"(v.c0), "l"(v.c1), "l"(v.c2)
        : "memory");
}

// tv[q] = (or *=) (v0 + x_q dv + now m kappa(x_q))^e, base field.
template <int D, bool FIRST>
__device__ __forceinline__ void kc2_fac_b(uint64_t* tv, uint64_t v0, uint64_t dv, uint32_t e) {
    uint64_t cur = v0;
#pragma unroll
    for (int q = 0; q < D; q++) {
        if (q == 1) cur = gl_add(gl_add(cur, dv), dv);
        if (q > 1) cur = gl_add(cur, dv);
        uint64_t w = cur;
#pragma unroll 1
        for (uint32_t u = 1; u < e; u++) w = gl_mul(w, cur);
        tv[q] = FIRST ? w : gl_mul(tv[q], w);
    }
}
template <int D, bool FIRST, bool NOW>
__device__ __forceinline__ void kc2_fac_e(E3* tv, E3 v0, E3 dv, E3 ma, uint32_t e) {
    E3 cur = v0;
#pragma unroll
    for (int q = 0; q < D; q++) {
        if (q == 1) cur = e_add(e_add(cur, dv), dv);
        if (q > 1) cur = e_add(cur, dv);
        E3 v = cur;
        if (NOW) v = e_add(v, e_mulb(ma, kappa_int(kc2_x(q))));
        E3 w = v;
#pragma unroll 1
        for (uint32_t u = 1; u < e; u++) w = e_mul(w, v);
        tv[q] = FIRST ? w : e_mul(tv[q], w);
    }
}

// The pair i of atom table T on round j: base cells (PH 0) or the folded
// table (PH 1).
template <int PH>
__device__ __forceinline__ void kc2_pair(const uint8_t* anchor, const uint64_t* tb, const Kc2Tab& T, uint32_t j,
                                         uint32_t k, uint32_t inB, uint64_t i, E3& v0, E3& v1) {
    uint64_t i0, i1;
    kc2_idx(T.m, j, k, i, i0, i1);
    if (PH == 0) {
        const uint64_t* c = kc2_at(anchor, T.delta);
        v0 = e_base(c[i0]);
        v1 = e_base(c[i1]);
    } else {
        const uint64_t* c = tb + (inB ? T.offB : T.offA);
        v0 = ld3(c + 3u * i0);
        v1 = ld3(c + 3u * i1);
    }
}

template <int D, int PH>
__device__ __forceinline__ void kc2_factor(E3* tv, bool first, const uint8_t* anchor, const uint64_t* tb,
                                           const Kc2State* S, const Kc2Tab* tt, const Kc2Fac& F, uint32_t j,
                                           uint32_t k, uint32_t inB, uint64_t i) {
    const Kc2Tab T = tt[F.atom];
    E3 v0, v1;
    kc2_pair<PH>(anchor, tb, T, j, k, inB, i, v0, v1);
    const E3 dv = e_sub(v1, v0);
    if (T.t == j) {
        const E3 ma = ld3(S->m[F.atom]);
        if (first) kc2_fac_e<D, true, true>(tv, v0, dv, ma, F.exp);
        else kc2_fac_e<D, false, true>(tv, v0, dv, ma, F.exp);
    } else {
        if (first) kc2_fac_e<D, true, false>(tv, v0, dv, e_zero(), F.exp);
        else kc2_fac_e<D, false, false>(tv, v0, dv, e_zero(), F.exp);
    }
}

// alpha^g W_s(x_q) on the pair i (round 0: W_s offW words past eq_0; else T_j).
template <int D, int PH>
__device__ __forceinline__ void kc2_wt(E3* wv, const uint64_t* eq0, const uint64_t* tb, const Kc2State* S,
                                       const Kc2Tab& W, uint32_t g, uint32_t inB, uint64_t i) {
    const uint64_t* c = PH == 0 ? eq0 + W.offW + 6u * i : tb + (inB ? W.offB : W.offA) + 6u * i;
    E3 w0 = ld3(c), w1 = ld3(c + 3u);
    if (g != 0u) {
        const E3 ag = ld3(S->apow[g]);
        w0 = e_mul(w0, ag);
        w1 = e_mul(w1, ag);
    }
    kc2_fac_e<D, true, false>(wv, w0, e_sub(w1, w0), e_zero(), 1u);
}

// Round j at x_q: per pair i, sum_g alpha^g W_g(x_q) G_g(x_q) into per-block
// partials (W_g = eq for an unselected gate, summed first and weighed once;
// a selected gate weighs by its own W_s table, alpha^g folded into the pair).
// blockIdx.y picks a chunk of gates, so the late rounds with few pairs still
// fill the GPU. A round-0 gate with no atom masked on round 0 and base-field
// coefficients runs in the base field (base0). D = 7 keeps the per-thread
// sums in shared memory (registers stay <= 255).
template <int D>
struct Kc2Acc {
    E3 r[D];
    __device__ __forceinline__ void init(uint32_t) {
#pragma unroll
        for (int q = 0; q < D; q++) r[q] = e_zero();
    }
    __device__ __forceinline__ void add(uint32_t, int q, E3 v) { r[q] = e_add(r[q], v); }
    __device__ __forceinline__ E3 get(uint32_t, int q) const { return r[q]; }
};
template <>
struct Kc2Acc<7> {
    E3* s;
    __device__ __forceinline__ void init(uint32_t tid) {
        __shared__ E3 s_acc[7][TPB];
        s = &s_acc[0][0];
#pragma unroll
        for (int q = 0; q < 7; q++) s[q * TPB + tid] = e_zero();
    }
    __device__ __forceinline__ void add(uint32_t tid, int q, E3 v) { s[q * TPB + tid] = e_add(s[q * TPB + tid], v); }
    __device__ __forceinline__ E3 get(uint32_t tid, int q) const { return s[q * TPB + tid]; }
};

template <int D, int PH>
__global__ void __launch_bounds__(TPB, 1) kc2_k_eval(const uint8_t* __restrict__ anchor, const uint64_t* __restrict__ tb,
                                                     const uint64_t* __restrict__ eq0, const Kc2State* __restrict__ S,
                                                     uint64_t* __restrict__ part, const Kc2Gate* __restrict__ gt,
                                                     const Kc2Mono* __restrict__ mt, const Kc2Fac* __restrict__ ft,
                                                     const Kc2Tab* __restrict__ tt, const uint64_t* __restrict__ ct,
                                                     const __grid_constant__ Kc2EvalP p) {
    __shared__ E3 s_red[TPB / 32][D];
    const uint32_t tid = threadIdx.x;
    Kc2Acc<D> acc;
    acc.init(tid);
    const uint64_t step = (uint64_t)gridDim.x * TPB;
    // no min(): ptxas fuses it to VIADDMNMX, which sass_taint cannot decode
    const uint32_t g0 = blockIdx.y * p.gsz;
    const uint32_t g1 = blockIdx.y + 1u == gridDim.y ? p.ng : g0 + p.gsz;
    // block-uniform trips (no divergent region); a lane past n_pairs adds 0
    for (uint64_t b = (uint64_t)blockIdx.x * TPB; b < p.n_pairs; b += step) {
        const uint64_t i = b + tid < p.n_pairs ? b + tid : b;
        E3 inner[D];
#pragma unroll
        for (int q = 0; q < D; q++) inner[q] = e_zero();
#pragma unroll 1
        for (uint32_t g = g0; g < g1; g++) {
            const Kc2Gate G = gt[g];
            if (PH == 0 && G.base0) {
                uint64_t gb[D];
#pragma unroll
                for (int q = 0; q < D; q++) gb[q] = 0;
#pragma unroll 1
                for (uint32_t m = G.m0; m < G.m1; m++) {
                    const Kc2Mono M = mt[m];
                    uint64_t tv[D];
#pragma unroll
                    for (int q = 0; q < D; q++) tv[q] = 1;
#pragma unroll 1
                    for (uint32_t f = M.f0; f < M.f1; f++) {
                        const Kc2Fac F = ft[f];
                        const Kc2Tab T = tt[F.atom];
                        const uint64_t* c = kc2_at(anchor, T.delta);
                        uint64_t i0, i1;
                        kc2_idx(T.m, 0u, p.k, i, i0, i1);
                        const uint64_t v0 = c[i0], v1 = c[i1];
                        kc2_fac_b<D, false>(tv, v0, gl_sub(v1, v0), F.exp);
                    }
                    if (M.cls == 1u) {
#pragma unroll
                        for (int q = 0; q < D; q++) gb[q] = gl_add(gb[q], tv[q]);
                    } else if (M.cls == 2u) {
#pragma unroll
                        for (int q = 0; q < D; q++) gb[q] = gl_sub(gb[q], tv[q]);
                    } else {
                        const uint64_t c0 = ct[3u * m];
#pragma unroll
                        for (int q = 0; q < D; q++) gb[q] = gl_add(gb[q], gl_mul(c0, tv[q]));
                    }
                }
                if (G.sel != KC2_NONE) {
                    E3 wv[D];
                    kc2_wt<D, PH>(wv, eq0, tb, S, tt[G.sel], g, p.inB, i);
                    const uint64_t lm = kc2_live(b, tid, p.n_pairs);
#pragma unroll
                    for (int q = 0; q < D; q++) acc.add(tid, q, e_and(e_mulb(wv[q], gb[q]), lm));
                } else if (g == 0u) {
#pragma unroll
                    for (int q = 0; q < D; q++) inner[q].c0 = gl_add(inner[q].c0, gb[q]);
                } else {
                    const E3 ag = ld3(S->apow[g]);
#pragma unroll
                    for (int q = 0; q < D; q++) inner[q] = e_add(inner[q], e_mulb(ag, gb[q]));
                }
            } else {
                E3 ga[D];
#pragma unroll
                for (int q = 0; q < D; q++) ga[q] = e_zero();
#pragma unroll 1
                for (uint32_t m = G.m0; m < G.m1; m++) {
                    const Kc2Mono M = mt[m];
                    E3 tv[D];
#pragma unroll
                    for (int q = 0; q < D; q++) tv[q] = e_one();
                    if (M.f1 > M.f0) kc2_factor<D, PH>(tv, true, anchor, tb, S, tt, ft[M.f0], p.j, p.k, p.inB, i);
#pragma unroll 1
                    for (uint32_t f = M.f0 + 1u; f < M.f1; f++)
                        kc2_factor<D, PH>(tv, false, anchor, tb, S, tt, ft[f], p.j, p.k, p.inB, i);
                    if (M.cls == 1u) {
#pragma unroll
                        for (int q = 0; q < D; q++) ga[q] = e_add(ga[q], tv[q]);
                    } else if (M.cls == 2u) {
#pragma unroll
                        for (int q = 0; q < D; q++) ga[q] = e_sub(ga[q], tv[q]);
                    } else if (M.cls == 3u) {
                        const uint64_t c0 = ct[3u * m];
#pragma unroll
                        for (int q = 0; q < D; q++) ga[q] = e_add(ga[q], e_mulb(tv[q], c0));
                    } else {
                        const E3 cm = ld3(ct + 3u * m);
#pragma unroll
                        for (int q = 0; q < D; q++) ga[q] = e_add(ga[q], e_mul(tv[q], cm));
                    }
                }
                if (G.sel != KC2_NONE) {
                    E3 wv[D];
                    kc2_wt<D, PH>(wv, eq0, tb, S, tt[G.sel], g, p.inB, i);
                    const uint64_t lm = kc2_live(b, tid, p.n_pairs);
#pragma unroll
                    for (int q = 0; q < D; q++) acc.add(tid, q, e_and(e_mul(wv[q], ga[q]), lm));
                } else if (g == 0u) {
#pragma unroll
                    for (int q = 0; q < D; q++) inner[q] = e_add(inner[q], ga[q]);
                } else {
                    const E3 ag = ld3(S->apow[g]);
#pragma unroll
                    for (int q = 0; q < D; q++) inner[q] = e_add(inner[q], e_mul(ag, ga[q]));
                }
            }
        }
        E3 e0, e1, ev[D];
        if (PH == 0) {
            e0 = ld3(eq0 + 6u * i);
            e1 = ld3(eq0 + 6u * i + 3u);
        } else {
            const Kc2Tab T = tt[p.eq_t];
            const uint64_t* c = tb + (p.inB ? T.offB : T.offA) + 6u * i;
            e0 = ld3(c);
            e1 = ld3(c + 3);
        }
        kc2_fac_e<D, true, false>(ev, e0, e_sub(e1, e0), e_zero(), 1u);
        const uint64_t lm = kc2_live(b, tid, p.n_pairs);
#pragma unroll
        for (int q = 0; q < D; q++) acc.add(tid, q, e_and(e_mul(ev[q], inner[q]), lm));
    }

#pragma unroll
    for (int q = 0; q < D; q++) {
        const E3 v = zc_warp_sum(acc.get(tid, q));
        if ((tid & 31u) == 0u) s_red[tid >> 5][q] = v;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int q = 0; q < D; q++) {
            E3 v = e_zero();
            if (tid < (uint32_t)(TPB / 32)) v = s_red[tid][q];
            v = zc_warp_sum(v);
            if (tid == 0u) st3(part + 3u * (((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * D + q), v);
        }
    }
}

// T_j = T_{j-1}(r_{j-1}, .) for table blockIdx.y, plus m_a kappa(r_{j-1}) on
// an atom masked on round j - 1. j = 1 reads the base cells, the round-0
// weights and eq_0; an atom constant in x_{j-1} (j - 1 + m < k) keeps its 2^m
// entries.
__global__ void __launch_bounds__(TPB) kc2_k_fold(const uint8_t* __restrict__ anchor, const uint64_t* __restrict__ src,
                                                  uint64_t* __restrict__ dst, const uint64_t* __restrict__ eq0,
                                                  const Kc2State* __restrict__ S, const Kc2Tab* __restrict__ tt,
                                                  const __grid_constant__ Kc2FoldP p) {
    const uint32_t t = blockIdx.y;
    const Kc2Tab T = tt[t];
    const E3 r = ld3(S->r[p.j - 1u]);
    E3 add = e_zero();
    if (T.kind == 0u && T.t == p.j - 1u) add = e_mul(ld3(S->m[t]), e_mul(r, e_sub(e_one(), r)));
    const bool cst = T.kind == 0u && p.j - 1u + T.m < p.k;
    const uint64_t n = cst ? (1ULL << T.m) : p.n_out;
    uint64_t* o = dst + (p.dstB ? T.offB : T.offA);
    // block-uniform trips; a lane past n reads entry b and stores nothing
    for (uint64_t b = (uint64_t)blockIdx.x * TPB; b < n; b += (uint64_t)gridDim.x * TPB) {
        const uint64_t i = b + threadIdx.x < n ? b + threadIdx.x : b;
        E3 f;
        if (p.j == 1u && T.kind == 0u) {
            const uint64_t* c = kc2_at(anchor, T.delta);
            if (cst) f = e_base(c[i]);
            else f = e_add(e_base(c[2u * i]), e_mulb(r, gl_sub(c[2u * i + 1u], c[2u * i])));
        } else {
            const uint64_t* c = p.j == 1u ? eq0 + T.offW : src + (p.srcB ? T.offB : T.offA);
            if (cst) {
                f = ld3(c + 3u * i);
            } else {
                const E3 v0 = ld3(c + 6u * i), v1 = ld3(c + 6u * i + 3u);
                f = e_add(v0, e_mul(r, e_sub(v1, v0)));
            }
        }
        st3_if_lt(b, threadIdx.x, n, o + 3u * i, e_add(f, add));
    }
}

__global__ void __launch_bounds__(TPB) kc2_k_finish(ZkmlTvZcTx* tx, Kc2State* S, const uint64_t* part,
                                                    const uint64_t* mcells, uint64_t* proof,
                                                    const __grid_constant__ Kc2FinishP p) {
    __shared__ uint32_t s_buf[TPB];
    __shared__ E3 s_red[TPB];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    const uint64_t* cb = mcells + p.boff;
    uint64_t* msg = proof + p.poff;
    const E3 eps = ld3(S->eps), fixed = ld3(S->fixed);
    const uint32_t sh = p.j + 1u < p.k ? p.k - 2u - p.j : 0u;
    const E3 later = e_mulb(ld3(S->suffix[p.j + 1u]), 1ULL << sh);
    const uint64_t pw = 1ULL << (p.k - 1u - p.j);
#pragma unroll 1
    for (uint32_t q = 0; q < p.d; q++) {
        E3 v = e_zero();
#pragma unroll
        for (uint32_t u = 0; u < (uint32_t)(MAXB / TPB); u++) {
            const uint32_t b = u * TPB + tid;
            const bool in = b < p.nb;
            const E3 t = ld3(part + 3u * ((uint64_t)(in ? b : 0u) * p.d + q));
            v = e_add(v, e_sel(in, t, e_zero()));
        }
        s_red[tid] = zc_warp_all(v);
        __syncthreads();
        E3 g = e_zero();
#pragma unroll
        for (int w = 0; w < TPB / 32; w++) g = e_add(g, s_red[32 * w]);
        __syncthreads();
        const uint64_t x = q == 0u ? 0u : q + 1u;
        const E3 h = e_add(e_add(e_mul(eps, g), e_mulb(e_add(fixed, zc_block_at(cb, p.ne, x)), pw)), later);
        st3_one(tid == 0u, msg + 3u * q, S->trash[tid], h);
    }
    __syncthreads();
    zc_absorb(ch, p.keys.ab, s_buf, p.t_round, 24u * p.d,
              [&](uint32_t i) -> uint32_t { return (uint32_t)(msg[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 r = zc_squeeze3(ch, p.keys, p.t_ch);
    const E3 fx = e_add(fixed, zc_block_eval(cb, p.ne, r));
    if (tid == 0u) {
        st3(S->r[p.j], r);
        st3(S->fixed, fx);
        zc_ch_store(tx, ch);
    }
}

// Masked finals A_a = T_{k-1}[a](r_{k-1}) (+ m_a kappa(r_{k-1}) on round k - 1
// atoms; earlier mask terms are in the tables), then sc/finals.
__global__ void __launch_bounds__(KC2_T1) kc2_k_final(ZkmlTvZcTx* tx, Kc2State* S, const uint64_t* tab,
                                                      uint64_t* proof, const Kc2Tab* __restrict__ tt,
                                                      const __grid_constant__ Kc2FinalP p) {
    __shared__ uint32_t s_buf[KC2_FRAME / 4];
    __shared__ uint32_t s_cv[2 * KC2_T1][8];
    const uint32_t tid = threadIdx.x;
    ZcCh ch = zc_ch_load(tx);
    const E3 r = ld3(S->r[p.k - 1u]);
    const E3 kr = e_mul(r, e_sub(e_one(), r));
    uint64_t* fin = proof + p.poff;
#pragma unroll 1
    for (uint32_t a0 = 0; a0 < p.nf; a0 += KC2_T1) {
        const uint32_t a = a0 + tid, ac = a < p.nf ? a : p.nf - 1u;
        const Kc2Tab T = tt[ac];
        const uint64_t* c = tab + (p.inB ? T.offB : T.offA);
        const E3 x0 = ld3(c), x1 = ld3(c + (T.m == 0u ? 0u : 3u));
        const E3 mk = e_sel(T.t == p.k - 1u, e_mul(ld3(S->m[ac]), kr), e_zero());
        const E3 v = e_add(e_add(x0, e_mul(r, e_sub(x1, x0))), mk);
        st3_one(a < p.nf, fin + 3u * a, S->trash[tid], v);
    }
    __syncthreads();
    kc2_absorb(ch, p.keys.ab, s_buf, s_cv, p.t_fin, 24u * p.nf,
               [&](uint32_t i) -> uint32_t { return (uint32_t)(fin[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    if (tid == 0u) zc_ch_store(tx, ch);
}

}  // namespace tv_zc

struct ZkmlTvKc2Plan {
    uint32_t k, nf, ng, nm, nfac, ns, ntab, plan;  // ns: distinct selectors (weight tables)
    uint32_t degs[tv_zc::KMAX], ne[tv_zc::KMAX], poff[tv_zc::KMAX], proof_words, stmt_len;
    tv_zc::ZcTag t_stmt;
    tv_zc::ZcKeys keys;
    uint8_t stmt[tv_zc::STMT_MAX], digest[32];
    const uint8_t* anchor;
    const uint64_t* mcells;
    uint64_t boff[tv_zc::KMAX];
    size_t o_eq, o_a, o_b, o_part, bytes;
    void* dmem;
    size_t dmem_bytes;
    tv_zc::Kc2Gate* d_gate;
    tv_zc::Kc2Mono* d_mono;
    tv_zc::Kc2Fac* d_fac;
    tv_zc::Kc2Tab* d_tab;
    uint64_t *d_coef, *d_vals;
    std::vector<tv_zc::Kc2Tab> tab;
    std::vector<tv_zc::Kc2Gate> gate;
    std::vector<tv_zc::Kc2Mono> mono;
    std::vector<tv_zc::Kc2Fac> fac;
    std::vector<uint64_t> coef, vals, vals_off;  // table weights: copies of the hashed values
    std::vector<uint32_t> t_of;
    std::vector<tv_zc::ZcSpan> spans;  // device bytes the prover reads (atoms, mask cells, plan memory)
};

namespace tv_zc {

// Round degrees under mask rounds t_of (deg5_zc.rs round_degree): per round,
// 1 + the largest sum e (1 + [t_a = j]) over the monomials, at least RDMIN;
// ZC_ERR_PLAN past DMAX. A selector adds nothing (W_s is multilinear).
static int kc2_degs(const ZkmlTvKc2Statement& s, const uint32_t* t_of, uint32_t* degs) {
    for (uint32_t j = 0; j < s.k; j++) degs[j] = RDMIN;
    for (uint32_t g = 0; g < s.ngates; g++) {
        for (uint32_t m = s.gate_mono[g]; m < s.gate_mono[g + 1]; m++) {
            uint32_t base = 1u;
            for (uint32_t f = s.mono_fac[m]; f < s.mono_fac[m + 1]; f++) base += s.fac_exp[f];
            for (uint32_t j = 0; j < s.k; j++)
                if (degs[j] < base) degs[j] = base;
            for (uint32_t f = s.mono_fac[m]; f < s.mono_fac[m + 1]; f++) {
                const uint32_t t = t_of[s.fac_atom[f]];
                uint32_t d = base;
                for (uint32_t h = s.mono_fac[m]; h < s.mono_fac[m + 1]; h++)
                    if (t_of[s.fac_atom[h]] == t) d += s.fac_exp[h];
                if (degs[t] < d) degs[t] = d;
            }
        }
    }
    for (uint32_t j = 0; j < s.k; j++)
        if (degs[j] > (uint32_t)DMAX) return ZC_ERR_PLAN;
    return 0;
}

// The kc2 id of selector L (deg5_zc.rs Selector::kc2_id: BLAKE3 of the LE
// words "TVK2SLv1", 3, lo, hi, complement, or "TVK2SLv1", 2, 2^k and the 3
// canonical coordinates of every row); a table's values go to vals.
static int kc2_sel_id(const ZkmlTvKc2Sel& L, uint32_t k, uint8_t id[32], std::vector<uint64_t>& vals) {
    const uint64_t rows = 1ULL << k;
    std::vector<uint8_t> d;
    auto put = [&](uint64_t x) {
        for (int i = 0; i < 8; i++) d.push_back((uint8_t)(x >> (8 * i)));
    };
    put(KC2_SEL_MAGIC);
    if (L.kind == 3u) {
        if (L.complement > 1u || L.lo >= L.hi || L.hi > rows || (L.complement && L.lo == 0u && L.hi == rows))
            return ZC_ERR_FORM;
        put(3);
        put(L.lo);
        put(L.hi);
        put(L.complement);
    } else if (L.kind == 2u) {
        if (L.complement != 0u) return ZC_ERR_FORM;
        if (!L.vals) return ZC_ERR_NULL;
        vals.assign(3 * rows, 0);
        if (cudaMemcpy(vals.data(), L.vals, 8 * vals.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return ZC_ERR_IO;
        bool any = false;
        for (uint64_t c : vals) {
            if (c >= P) return ZC_ERR_FORM;
            any = any || c != 0u;
        }
        if (!any) return ZC_ERR_FORM;
        put(2);
        put(rows);
        for (uint64_t c : vals) put(c);
    } else {
        return ZC_ERR_FORM;
    }
    hb3_hash(d.data(), d.size(), id);
    return 0;
}

static int kc2_resolve(const ZkmlTvKc2Statement& s, ZkmlTvKc2Plan& P) {
    if (s.k < 2u || s.k > (uint32_t)KMAX || s.nf < 1u || s.nf > (uint32_t)KC2_NF || s.ngates < 1u ||
        s.ngates > (uint32_t)KC2_G || s.nmono < s.ngates || s.nmono > (uint32_t)KC2_M || s.nfac > (uint32_t)KC2_F ||
        s.nsel > (uint32_t)KC2_S || s.plan > 3u)
        return ZC_ERR_FORM;
    if (!s.gate_mono || !s.mono_fac || !s.mono_coef || (s.nfac && (!s.fac_atom || !s.fac_exp)) || !s.atoms ||
        (s.nsel && (!s.sels || !s.gate_sel)) || !s.mask_cells || !s.blocks || !s.homes ||
        (s.plan == 3u && !s.mask_round))
        return ZC_ERR_NULL;
    if (s.gate_mono[0] != 0u || s.gate_mono[s.ngates] != s.nmono || s.mono_fac[0] != 0u ||
        s.mono_fac[s.nmono] != s.nfac)
        return ZC_ERR_FORM;
    for (uint32_t g = 0; g < s.ngates; g++) {
        if (s.gate_mono[g + 1] <= s.gate_mono[g]) return ZC_ERR_FORM;
        if (s.gate_sel && s.gate_sel[g] != KC2_NONE && s.gate_sel[g] >= s.nsel) return ZC_ERR_FORM;
    }
    for (uint32_t m = 0; m < s.nmono; m++) {
        const uint32_t f0 = s.mono_fac[m], f1 = s.mono_fac[m + 1];
        if (f1 < f0 || f1 - f0 > (uint32_t)FMAX) return ZC_ERR_FORM;
        for (int c = 0; c < 3; c++)
            if (s.mono_coef[3 * m + c] >= tv_zc::P) return ZC_ERR_FORM;
        uint32_t deg = 0;
        for (uint32_t f = f0; f < f1; f++) {
            const uint32_t a = s.fac_atom[f], e = s.fac_exp[f];
            if (a >= s.nf || e == 0u || e > (uint32_t)GATE_DEG_MAX) return ZC_ERR_FORM;
            for (uint32_t h = f0; h < f; h++)
                if (s.fac_atom[h] == a) return ZC_ERR_FORM;
            deg += e;
        }
        if (deg > (uint32_t)GATE_DEG_MAX) return ZC_ERR_FORM;
    }
    // selector ids, then the distinct ids in first-use gate order (equal ids
    // share 1 weight table); every selector is used (deg5_zc.rs kc2_selectors)
    std::vector<std::array<uint8_t, 32>> qid(s.nsel);
    std::vector<std::vector<uint64_t>> qv(s.nsel);
    for (uint32_t q = 0; q < s.nsel; q++) {
        const int rc = kc2_sel_id(s.sels[q], s.k, qid[q].data(), qv[q]);
        if (rc) return rc;
    }
    std::vector<uint32_t> wof(s.ngates, KC2_NONE), wsrc;
    std::vector<uint8_t> used(s.nsel, 0);
    for (uint32_t g = 0; g < s.ngates; g++) {
        const uint32_t q = s.gate_sel ? s.gate_sel[g] : KC2_NONE;
        if (q == KC2_NONE) continue;
        used[q] = 1;
        uint32_t w = 0;
        while (w < wsrc.size() && qid[wsrc[w]] != qid[q]) w++;
        if (w == wsrc.size()) wsrc.push_back(q);
        wof[g] = w;
    }
    for (uint32_t q = 0; q < s.nsel; q++)
        if (!used[q]) return ZC_ERR_FORM;
    P.ns = (uint32_t)wsrc.size();
    // mask rounds and round degrees (deg5_zc.rs mask_plan; plan 3 explicit)
    const uint64_t n = 1ULL << s.k;
    P.t_of.assign(s.nf, 0);
    auto try_plan = [&](uint32_t pl) -> int {
        if (pl == 2u && s.nf > s.k) return ZC_ERR_PLAN;
        for (uint32_t a = 0; a < s.nf; a++) {
            const uint32_t t = pl == 1u ? s.k - 1u : (pl == 2u ? s.k - 1u - a : s.mask_round[a]);
            if (t >= s.k) return ZC_ERR_PLAN;
            P.t_of[a] = t;
        }
        P.plan = pl;
        return kc2_degs(s, P.t_of.data(), P.degs);
    };
    int rc = s.plan == 0u ? try_plan(1u) : try_plan(s.plan);
    if (rc && s.plan == 0u) rc = try_plan(2u);
    if (rc) return rc;
    // layout (deg5_zc.rs ZcLayout::check): every region aligned to its size,
    // its end below 2^64, no 2 regions of 1 oracle overlapping; on the device
    // each region inside its buffer and no 2 regions sharing bytes
    if (s.mask_oracle > 0xFFFFFFFFull) return ZC_ERR_LAYOUT;
    struct LSpan {
        uint64_t o, a, b;
    };
    std::vector<LSpan> ls;
    std::vector<ZcSpan> ps;
    auto region = [&](uint64_t o, uint64_t at, uint64_t len, const uint64_t* base, uint64_t ncells) -> int {
        if (at % len != 0u || at > ~0ULL - len) return ZC_ERR_LAYOUT;
        ls.push_back({o, at, at + len});
        if ((u128)at + len > (u128)ncells) return ZC_ERR_LAYOUT;
        const ZcSpan d = zc_span(base, 8 * ((u128)at + len));
        if (d.b > ((u128)1 << 64)) return ZC_ERR_LAYOUT;
        ps.push_back({d.a + 8 * (u128)at, d.b});
        return 0;
    };
    for (uint32_t a = 0; a < s.nf; a++) {
        const ZkmlTvKc2Atom& A = s.atoms[a];
        if (!A.base) return ZC_ERR_NULL;
        if (A.log_size > s.k) return ZC_ERR_LAYOUT;
        if ((rc = region(A.oracle, A.offset, 1ULL << A.log_size, A.base, A.ncells))) return rc;
    }
    for (uint32_t j = 0; j < s.k; j++) {
        if ((rc = region(s.mask_oracle, s.blocks[j], zc_block_cells(P.degs[j]), s.mask_cells, s.nmask))) return rc;
        P.boff[j] = s.blocks[j];
        P.ne[j] = P.degs[j] <= 3u ? 2u : 3u;
    }
    for (uint32_t a = 0; a < s.nf; a++)
        if ((rc = region(s.mask_oracle, s.homes[a], 4u, s.mask_cells, s.nmask))) return rc;
    std::sort(ls.begin(), ls.end(), [](const LSpan& x, const LSpan& y) {
        return x.o != y.o ? x.o < y.o : (x.a != y.a ? x.a < y.a : x.b < y.b);
    });
    for (size_t i = 1; i < ls.size(); i++)
        if (ls[i].o == ls[i - 1].o && ls[i].a < ls[i - 1].b) return ZC_ERR_LAYOUT;
    std::sort(ps.begin(), ps.end(), [](const ZcSpan& x, const ZcSpan& y) { return x.a < y.a; });
    for (size_t i = 1; i < ps.size(); i++)
        if (ps[i].a < ps[i - 1].b) return ZC_ERR_LAYOUT;
    P.spans = ps;
    // the kc2 encoding (deg5_zc.rs kc2_encode), its digest and the 88-byte frame
    std::vector<uint8_t> enc;
    auto put = [&](std::vector<uint8_t>& v, uint64_t x) {
        for (int i = 0; i < 8; i++) v.push_back((uint8_t)(x >> (8 * i)));
    };
    for (uint64_t x : {KC2_MAGIC, (uint64_t)s.k, (uint64_t)s.nf, (uint64_t)P.plan, (uint64_t)s.ngates,
                       (uint64_t)s.nmono, (uint64_t)s.nfac, (uint64_t)P.ns})
        put(enc, x);
    for (uint32_t g = 0; g < s.ngates; g++) {
        put(enc, wof[g] == KC2_NONE ? 0xFFFFFFFFull : (uint64_t)wof[g]);
        put(enc, s.gate_mono[g + 1] - s.gate_mono[g]);
        for (uint32_t m = s.gate_mono[g]; m < s.gate_mono[g + 1]; m++) {
            for (int c = 0; c < 3; c++) put(enc, s.mono_coef[3 * m + c]);
            put(enc, s.mono_fac[m + 1] - s.mono_fac[m]);
            for (uint32_t f = s.mono_fac[m]; f < s.mono_fac[m + 1]; f++) {
                put(enc, s.fac_atom[f]);
                put(enc, s.fac_exp[f]);
            }
        }
    }
    for (uint32_t a = 0; a < s.nf; a++) {
        put(enc, s.atoms[a].oracle);
        put(enc, s.atoms[a].offset);
        put(enc, s.atoms[a].log_size);
        put(enc, P.t_of[a]);
    }
    for (uint32_t w = 0; w < P.ns; w++) enc.insert(enc.end(), qid[wsrc[w]].begin(), qid[wsrc[w]].end());
    put(enc, s.mask_oracle);
    for (uint32_t j = 0; j < s.k; j++) put(enc, s.blocks[j]);
    for (uint32_t a = 0; a < s.nf; a++) put(enc, s.homes[a]);
    hb3_hash(enc.data(), enc.size(), P.digest);
    std::vector<uint8_t> fr;
    for (uint64_t x : {KC2_MAGIC, (uint64_t)s.k, (uint64_t)s.nf, (uint64_t)s.ngates, (uint64_t)s.nmono,
                       (uint64_t)P.ns, (uint64_t)P.plan})
        put(fr, x);
    fr.insert(fr.end(), P.digest, P.digest + 32);
    P.t_stmt = zc_tag("tv/kc2_stmt");
    // the setup and final kernels absorb their frames in 1 chunk
    if (fr.size() != (size_t)KC2_FRAME_BYTES || fr.size() > (size_t)STMT_MAX ||
        42u + P.t_stmt.n + fr.size() > (size_t)FRAME_MAX || 42u + zc_tag("sc/finals").n + 24ull * s.nf > (uint64_t)KC2_FRAME)
        return ZC_ERR_LONG;
    memcpy(P.stmt, fr.data(), fr.size());
    P.stmt_len = (uint32_t)fr.size();
    zc_keys(&P.keys);
    // proof layout, tables, work layout
    P.k = s.k;
    P.nf = s.nf;
    P.ng = s.ngates;
    P.nm = s.nmono;
    P.nfac = s.nfac;
    P.ntab = s.nf + P.ns + 1u;
    uint32_t w = 3;
    for (uint32_t j = 0; j < s.k; j++) {
        P.poff[j] = w;
        w += 3u * P.degs[j];
    }
    P.proof_words = w + 3u * s.nf;
    P.anchor = reinterpret_cast<const uint8_t*>(s.atoms[0].base);
    P.mcells = s.mask_cells;
    // T_j of an atom of log size m holds min(2^m, 2^(k-j)) entries: B (odd j)
    // at most n/2, A (even j >= 2) at most n/4. Weight w sits at offW past eq_0.
    P.tab.assign(P.ntab, Kc2Tab{});
    P.vals.clear();
    P.vals_off.assign(P.ns, 0);
    uint64_t wB = 0, wA = 0;
    for (uint32_t t = 0; t < P.ntab; t++) {
        Kc2Tab& T = P.tab[t];
        memset(&T, 0, sizeof T);
        T.t = KC2_NONE;
        T.m = s.k;
        uint64_t len = n;
        if (t < s.nf) {
            const ZkmlTvKc2Atom& A = s.atoms[t];
            T.kind = 0;
            T.m = A.log_size;
            T.t = P.t_of[t];
            T.delta = (uint64_t)((uintptr_t)A.base + 8u * (uintptr_t)A.offset - (uintptr_t)P.anchor);
            T.home = s.homes[t];
            len = 1ULL << A.log_size;
        } else if (t < s.nf + P.ns) {
            const uint32_t w = t - s.nf;
            const ZkmlTvKc2Sel& L = s.sels[wsrc[w]];
            T.kind = 1;
            T.offW = 3u * n * (1u + w);
            T.lo = L.lo;
            T.hi = L.hi;
            T.sk = L.kind == 2u ? 2u : L.complement;
            if (L.kind == 2u) {
                P.vals_off[w] = P.vals.size();
                P.vals.insert(P.vals.end(), qv[wsrc[w]].begin(), qv[wsrc[w]].end());
            }
        } else {
            T.kind = 2;
        }
        T.offB = wB;
        T.offA = wA;
        wB += 3u * std::min(len, n >> 1);
        wA += 3u * std::min(len, n >> 2);
    }
    P.mono.assign(s.nmono, Kc2Mono{});
    for (uint32_t m = 0; m < s.nmono; m++) {
        const uint64_t* c = s.mono_coef + 3 * m;
        Kc2Mono& M = P.mono[m];
        M.f0 = s.mono_fac[m];
        M.f1 = s.mono_fac[m + 1];
        M.pad = 0;
        M.cls = (c[1] | c[2]) ? 0u : (c[0] == 1u ? 1u : (c[0] == tv_zc::P - 1u ? 2u : 3u));
    }
    P.gate.assign(s.ngates, Kc2Gate{});
    for (uint32_t g = 0; g < s.ngates; g++) {
        Kc2Gate& G = P.gate[g];
        G.m0 = s.gate_mono[g];
        G.m1 = s.gate_mono[g + 1];
        G.sel = wof[g] == KC2_NONE ? KC2_NONE : s.nf + wof[g];
        G.base0 = 1;
        for (uint32_t m = G.m0; m < G.m1; m++) {
            if (P.mono[m].cls == 0u) G.base0 = 0;
            for (uint32_t f = s.mono_fac[m]; f < s.mono_fac[m + 1]; f++)
                if (P.t_of[s.fac_atom[f]] == 0u) G.base0 = 0;
        }
    }
    P.fac.assign(s.nfac, Kc2Fac{});
    for (uint32_t f = 0; f < s.nfac; f++) P.fac[f] = Kc2Fac{s.fac_atom[f], s.fac_exp[f]};
    P.coef.assign(s.mono_coef, s.mono_coef + 3 * (size_t)s.nmono);
    P.o_eq = (sizeof(Kc2State) + 255u) & ~(size_t)255u;
    P.o_a = P.o_eq + 8ULL * 3ULL * n * (1ULL + P.ns);
    P.o_b = P.o_a + 8ULL * wA;
    P.o_part = P.o_b + 8ULL * wB;
    P.bytes = P.o_part + 8ULL * MAXB * DMAX * 3;
    return 0;
}

// Plan memory: gates, monomials, factors, tables, coefficients and the copies
// of the table weights hashed at resolve (the caller's buffers are not read
// again). Synchronous: plan_create returns with the uploads done.
static int kc2_upload(ZkmlTvKc2Plan& P) {
    const size_t bg = sizeof(Kc2Gate) * P.gate.size(), bm = sizeof(Kc2Mono) * P.mono.size();
    const size_t bf = sizeof(Kc2Fac) * (P.fac.size() + 1), bt = sizeof(Kc2Tab) * P.tab.size();
    const size_t bc = 8 * P.coef.size(), bv = 8 * (P.vals.size() + 1);
    auto up = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
    const size_t total = up(bg) + up(bm) + up(bf) + up(bt) + up(bc) + up(bv);
    if (cudaMalloc(&P.dmem, total) != cudaSuccess) {
        P.dmem = nullptr;
        return ZC_ERR_IO;
    }
    P.dmem_bytes = total;
    char* b = (char*)P.dmem;
    P.d_gate = (Kc2Gate*)b;
    P.d_mono = (Kc2Mono*)(b += up(bg));
    P.d_fac = (Kc2Fac*)(b += up(bm));
    P.d_tab = (Kc2Tab*)(b += up(bf));
    P.d_coef = (uint64_t*)(b += up(bt));
    P.d_vals = (uint64_t*)(b += up(bc));
    for (uint32_t w = 0; w < P.ns; w++) {
        Kc2Tab& T = P.tab[P.nf + w];
        T.vals = T.sk == 2u ? P.d_vals + P.vals_off[w] : nullptr;
    }
    bool ok = cudaMemcpy(P.d_gate, P.gate.data(), bg, cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMemcpy(P.d_mono, P.mono.data(), bm, cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && (P.fac.empty() || cudaMemcpy(P.d_fac, P.fac.data(), bf - sizeof(Kc2Fac), cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && cudaMemcpy(P.d_tab, P.tab.data(), bt, cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMemcpy(P.d_coef, P.coef.data(), bc, cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && (P.vals.empty() || cudaMemcpy(P.d_vals, P.vals.data(), bv - 8u, cudaMemcpyHostToDevice) == cudaSuccess);
    ok = ok && cudaStreamSynchronize(0) == cudaSuccess;
    P.spans.push_back(zc_span(P.dmem, (u128)total));
    std::vector<uint64_t>().swap(P.vals);
    return ok ? 0 : ZC_ERR_IO;
}

struct Kc2Ptrs {
    Kc2State* S;
    uint64_t *eq0, *A, *B, *part;
    uint64_t* T(uint32_t j) const { return (j & 1u) ? B : A; }  // T_j, j >= 1
};
static Kc2Ptrs kc2_ptrs(const ZkmlTvKc2Plan& P, void* work) {
    char* base = (char*)work;
    Kc2Ptrs q;
    q.S = (Kc2State*)base;
    q.eq0 = (uint64_t*)(base + P.o_eq);
    q.A = (uint64_t*)(base + P.o_a);
    q.B = (uint64_t*)(base + P.o_b);
    q.part = (uint64_t*)(base + P.o_part);
    return q;
}

static int kc2_begin(const ZkmlTvKc2Plan& P, const ZkmlTvKc2DevIO* io, cudaStream_t st) {
    const Kc2Ptrs q = kc2_ptrs(P, io->work);
    if (cudaMemsetAsync(q.S, 0, sizeof(Kc2State), st) != cudaSuccess) return ZC_ERR_LAUNCH;
    Kc2SetupP sp;
    memset(&sp, 0, sizeof sp);
    sp.keys = P.keys;
    sp.t_stmt = P.t_stmt;
    sp.t_tau = zc_tag("tv/zc_tau");
    sp.t_alpha = zc_tag("tv/zc_alpha");
    sp.k = P.k;
    sp.stmt_len = P.stmt_len;
    memcpy(sp.stmt, P.stmt, P.stmt_len);
    kc2_k_setup<<<1, TPB, 0, st>>>(io->tx, q.S, sp);
    ZcEqP ep;
    ep.k = P.k;
    ep.pad = 0;
    ep.n = 1ULL << P.k;
    uint64_t nbe = ((ep.n >> 3) + TPB - 1) / TPB;
    if (nbe < 1) nbe = 1;
    if (nbe > 4096) nbe = 4096;
    zc_k_eq<<<(unsigned)nbe, TPB, 0, st>>>(reinterpret_cast<const uint64_t*>(q.S), q.eq0, ep);
    if (P.ns) {
        Kc2WselP wp;
        wp.n = ep.n;
        wp.t0 = P.nf;
        wp.pad = 0;
        uint64_t nbw = (ep.n + TPB - 1) / TPB;
        if (nbw > 1024) nbw = 1024;
        kc2_k_wsel<<<dim3((unsigned)nbw, P.ns), TPB, 0, st>>>(q.eq0, P.d_tab, wp);
    }
    Kc2MaskP mp;
    memset(&mp, 0, sizeof mp);
    mp.keys = P.keys;
    mp.t_mu = zc_tag("msc/mu_t");
    mp.t_eps = zc_tag("msc/eps");
    mp.k = P.k;
    mp.nf = P.nf;
    for (uint32_t j = 0; j < P.k; j++) {
        mp.boff[j] = P.boff[j];
        mp.ne[j] = P.ne[j];
    }
    kc2_k_masks<<<1, KC2_T1, 0, st>>>(io->tx, q.S, P.mcells, io->proof, P.d_tab, mp);
    return zc_launched();
}

template <int D>
static void kc2_go(int ph, dim3 nb, cudaStream_t st, const ZkmlTvKc2Plan& P, const uint64_t* tb, const Kc2Ptrs& q,
                   const Kc2EvalP& ep) {
    if (ph == 0)
        kc2_k_eval<D, 0><<<nb, TPB, 0, st>>>(P.anchor, tb, q.eq0, q.S, q.part, P.d_gate, P.d_mono, P.d_fac, P.d_tab,
                                             P.d_coef, ep);
    else
        kc2_k_eval<D, 1><<<nb, TPB, 0, st>>>(P.anchor, tb, q.eq0, q.S, q.part, P.d_gate, P.d_mono, P.d_fac, P.d_tab,
                                             P.d_coef, ep);
}

static int kc2_round(const ZkmlTvKc2Plan& P, const ZkmlTvKc2DevIO* io, uint32_t j, cudaStream_t st) {
    if (j >= P.k) return ZC_ERR_ROUND;
#ifdef TV_DEG5_ZC_MAIN
    if (j == g_plant_kc2_fail) return ZC_ERR_ROUND;
#endif
    const Kc2Ptrs q = kc2_ptrs(P, io->work);
    const uint64_t n = 1ULL << P.k;
    if (j >= 1u) {
        Kc2FoldP fp;
        fp.n_out = n >> j;
        fp.j = j;
        fp.srcB = (j - 1u) & 1u;
        fp.dstB = j & 1u;
        fp.k = P.k;
        uint64_t nbx = (fp.n_out + TPB - 1) / TPB;
        if (nbx > 1024) nbx = 1024;
        kc2_k_fold<<<dim3((unsigned)nbx, P.ntab), TPB, 0, st>>>(P.anchor, j >= 2u ? q.T(j - 1u) : nullptr, q.T(j),
                                                               q.eq0, q.S, P.d_tab, fp);
    }
    Kc2EvalP ep;
    ep.n_pairs = n >> (j + 1u);
    ep.j = j;
    ep.ng = P.ng;
    ep.eq_t = P.nf + P.ns;
    ep.inB = j & 1u;
    uint64_t nb = (ep.n_pairs + TPB - 1) / TPB;
    if (nb < 1) nb = 1;
    if (nb > (uint64_t)MAXB) nb = MAXB;
    uint64_t gc = KC2_ITEMS >> (P.k - 1u - j);
    if (gc > MAXB / nb) gc = MAXB / nb;
    if (gc > P.ng) gc = P.ng;
    if (gc < 1) gc = 1;
    ep.gsz = (uint32_t)((P.ng + gc - 1) / gc);
    ep.k = P.k;
    const unsigned gs = (P.ng + ep.gsz - 1) / ep.gsz;
    const dim3 nbu((unsigned)nb, gs);
    const int ph = j == 0u ? 0 : 1;
    const uint64_t* tb = j >= 1u ? q.T(j) : nullptr;
    switch (P.degs[j]) {
        case 3: kc2_go<3>(ph, nbu, st, P, tb, q, ep); break;
        case 4: kc2_go<4>(ph, nbu, st, P, tb, q, ep); break;
        case 5: kc2_go<5>(ph, nbu, st, P, tb, q, ep); break;
        case 6: kc2_go<6>(ph, nbu, st, P, tb, q, ep); break;
        default: kc2_go<7>(ph, nbu, st, P, tb, q, ep); break;
    }
    Kc2FinishP fp;
    memset(&fp, 0, sizeof fp);
    fp.keys = P.keys;
    fp.t_round = zc_tag("sc/round");
    fp.t_ch = zc_tag("sc/ch");
    fp.k = P.k;
    fp.j = j;
    fp.d = P.degs[j];
    fp.ne = P.ne[j];
    fp.nb = (unsigned)nb * gs;
    fp.boff = P.boff[j];
    fp.poff = P.poff[j];
    kc2_k_finish<<<1, TPB, 0, st>>>(io->tx, q.S, q.part, P.mcells, io->proof, fp);
    return zc_launched();
}

static int kc2_end(const ZkmlTvKc2Plan& P, const ZkmlTvKc2DevIO* io, cudaStream_t st) {
    const Kc2Ptrs q = kc2_ptrs(P, io->work);
    Kc2FinalP fp;
    memset(&fp, 0, sizeof fp);
    fp.keys = P.keys;
    fp.t_fin = zc_tag("sc/finals");
    fp.k = P.k;
    fp.nf = P.nf;
    fp.inB = (P.k - 1u) & 1u;
    fp.poff = P.proof_words - 3u * P.nf;
    kc2_k_final<<<1, KC2_T1, 0, st>>>(io->tx, q.S, q.T(P.k - 1u), io->proof, P.d_tab, fp);
    return zc_launched();
}

// The work, the proof and the chain state share no bytes with each other or
// with what the prover reads (atoms, mask cells, plan memory).
static int kc2_io_ok(const ZkmlTvKc2Plan* P, const ZkmlTvKc2DevIO* io) {
    if (!P || !io || !io->tx || !io->proof || !io->work) return ZC_ERR_NULL;
    if (io->work_bytes < P->bytes || ((uintptr_t)io->work & 255u)) return ZC_ERR_IO;
    const ZcSpan sw = zc_span(io->work, (u128)P->bytes), sp = zc_span(io->proof, 8 * (u128)P->proof_words);
    const ZcSpan st = zc_span(io->tx, sizeof(ZkmlTvZcTx));
    if (zc_meet(sw, sp) || zc_meet(sw, st) || zc_meet(sp, st)) return ZC_ERR_IO;
    for (const ZcSpan& r : P->spans)
        if (zc_meet(r, sw) || zc_meet(r, sp) || zc_meet(r, st)) return ZC_ERR_IO;
    return 0;
}

}  // namespace tv_zc

// kc2 C ABI (codes as above). plan_create checks the statement, plans the
// masks, binds the statement digest and copies the selector tables into plan
// memory (host setup, synchronous, not graph capturable). prove_dev is graph
// capturable; a relaunch reads the atom cells, mask cells and io->tx as they
// are then, so refresh them in place between launches.
extern "C" void zkml_tv_kc2_zc_plan_destroy(ZkmlTvKc2Plan* P) {
    if (!P) return;
    if (P->dmem) cudaFree(P->dmem);
    delete P;
}

extern "C" int zkml_tv_kc2_zc_plan_create(const ZkmlTvKc2Statement* st, ZkmlTvKc2Plan** out) {
    if (!st || !out) return tv_zc::ZC_ERR_NULL;
    *out = nullptr;
    ZkmlTvKc2Plan* P = new ZkmlTvKc2Plan();
    P->dmem = nullptr;
    int rc = tv_zc::kc2_resolve(*st, *P);
    if (rc == 0) rc = tv_zc::kc2_upload(*P);
    if (rc) {
        zkml_tv_kc2_zc_plan_destroy(P);
        return rc;
    }
    *out = P;
    return 0;
}

extern "C" size_t zkml_tv_kc2_zc_work_bytes(const ZkmlTvKc2Plan* P) { return P ? P->bytes : 0; }
extern "C" int zkml_tv_kc2_zc_proof_words(const ZkmlTvKc2Plan* P) { return P ? (int)P->proof_words : tv_zc::ZC_ERR_NULL; }
extern "C" int zkml_tv_kc2_zc_round_degree(const ZkmlTvKc2Plan* P, uint32_t j) {
    return !P ? tv_zc::ZC_ERR_NULL : (j < P->k ? (int)P->degs[j] : tv_zc::ZC_ERR_ROUND);
}

// 1 proof on `stream` (io->tx moves to the state after sc/finals; io->work is
// zero again after the proof and after any error past the checks, R-SC3).
extern "C" int zkml_tv_kc2_zc_prove_dev(const ZkmlTvKc2Plan* P, const ZkmlTvKc2DevIO* io, cudaStream_t stream) {
    int rc = tv_zc::kc2_io_ok(P, io);
    if (rc) return rc;
    rc = tv_zc::kc2_begin(*P, io, stream);
    for (uint32_t j = 0; rc == 0 && j < P->k; j++) rc = tv_zc::kc2_round(*P, io, j, stream);
    if (rc == 0) rc = tv_zc::kc2_end(*P, io, stream);
    const int sc = (rc || ZC_SCRUB_ON) ? tv_zc::zc_scrub(io->work, P->bytes, stream) : 0;
    return rc ? rc : sc;
}

// ===========================================================================
// Harness: parity with deg5_zc.rs, negative controls, timing (TV_DEG5_ZC_MAIN)
// ===========================================================================
#ifdef TV_DEG5_ZC_MAIN
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace tv_zc_h {
using namespace tv_zc;

static long g_ok = 0, g_bad = 0;
#define CHECK(c, ...)                   \
    do {                                \
        if (c) {                        \
            g_ok++;                     \
        } else {                        \
            g_bad++;                    \
            printf("CHECK FAIL ");      \
            printf(__VA_ARGS__);        \
            printf("\n");               \
        }                               \
    } while (0)
#define CU(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            printf("CUDA FAIL %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                                           \
        }                                                                                      \
    } while (0)

// Rust reference rows (tv_deg5_zc_ref over deg5_zc.rs: the test forms,
// witnesses, seeds, breaks and chain). nclose: N closings held, -1 refused
// at sigma, -2 statement refused.
struct Ref {
    int fi, k, plan;
    uint64_t seed;
    long brk;
    int nclose, wire;
    const char *root, *proof, *chain, *sigma, *resid, *mu;
};
static const Ref REF[] = {
    {0, 6, 0, 0x2c3cULL, -1, 2, 22, "ccc6fcb51b332a32420075412a37c96bcb2dbb35d482d796082bfb1fd185bcff", "570ef933aced7167603f3b42f069e4cfa9291a960bb949238c65f176970008f5", "c98010daf484e4a29d9f93250160ee9963e6d19398412e4f1bdaaafa75f83d93", "fb975ad45ce51d4eaa1c970e31a8cb509285eaec4de1bc80", "000000000000000000000000000000000000000000000000", "f3e033cf72fd23e876c26559a221b166361b354ef375179d"},
    {0, 6, 1, 0x2c3dULL, -1, 2, 22, "cac234a39286d8cca0e14340a5463d818e0d634acc4dd566c512bed7a434cb44", "096a0069e085b7952856babd2437a5ba56f57b90e8b64ed3e8c69f5360b104ad", "eadf51afe485469e9af0b9df09c49aed9de4d6f07f4b4377c6258208f1b8cfce", "bcdd063bcc79d5616e7f0c53f91b342f0d3e5aaf27d7eb93", "000000000000000000000000000000000000000000000000", "235100ffe29c475629fc517b187449fce047912c550c4bdf"},
    {0, 6, 2, 0x2c3eULL, -1, 2, 22, "93c5f234dc7b9f457717c5173fbe5fe676a8099b04c3df6614ed1327bd097e50", "443c8a782541f84a14392f08676ab0b004857ffbc18ac1365e8ec4977c6a2aca", "a0fa7e674c15017c1635c93d88abafb25005ab7d01a3bfb307da72af164fb296", "b9e8b2366dbd16830610f382071c7ff76b6ef25dc75082b8", "000000000000000000000000000000000000000000000000", "079b22a56c933465dd7ba9260886104e142c45dc635b716b"},
    {0, 8, 0, 0x2c50ULL, -1, 2, 28, "730c13a5f76b4f7676744e499e8b6feea50843d5f53df6d8d81533a460089d85", "c1f3f03c9786e8610ccaa58fcdb73797f227f41bab1b162ba3752696d6d3ef0b", "72eace3c0daccb01bc2278e36c48e6b4b3776387e1ea60ba8d1f90114a3d70b8", "ef9ca7d75050ea4ba6423e945d9b3616496125667b8c62c9", "000000000000000000000000000000000000000000000000", "eb0fb7ff55d28a2552a69933e903ab65d91d988e3ffb9d05"},
    {0, 8, 1, 0x2c51ULL, -1, 2, 28, "78909d905640c487c6b4032c7e8bab2e4f8b9223c28dd797f1cd8af9f696f31d", "f3a475540fc4dcbb649bcfdc8dc6e62232241301609b2c38e2d2bf696f2bebd4", "3ba6691280d6f2ced2088c96798fad04ab67ddc8e47a14bec4a25821c4773c32", "b554977715d4ed501cd49b41257821bb2f79e35ef30cd109", "000000000000000000000000000000000000000000000000", "7b64e8dae9f8138985bf573b76c15457a5a8aa943aeb32e4"},
    {0, 8, 2, 0x2c52ULL, -1, 2, 28, "a1e7fda0be8b3420f012ef8d16afd9c1a6010bb0d22e81b5e47209ed67d6c34b", "e25efce883c78850c0a2ae1a07ee27734603fb017fb6a265be318a6cb1340950", "c927fb8c7243bc3dcfa80bccbb1c9fa60359886c0fb986152f8712323ceab846", "a7a95ae54c7e03ba46a1d25cebf5c697be95c317e0e68c46", "000000000000000000000000000000000000000000000000", "b52e82c59e297eff1e18c3b94604c9b103e8d9b946403c1b"},
    {0, 10, 0, 0x2c64ULL, -1, 2, 34, "94f82d4d1263a661a3ff68043894125d3719fc74c6b38da74e8243a963dcf8b2", "6efcecf4bc4cf7011e196f6580e1db94e2cd73dda111305158217c15b51563f9", "7c0007952fc4b2cd91e9ba7120cfa28ab31d88a092c1c61dcf856b5bafb218a8", "33dc15adcd0edf648b06d3564a7c7f5a11857f34f644c69b", "000000000000000000000000000000000000000000000000", "66ec0f074c063cbfe4f4508cd2cb5221f6498a8ab1c39112"},
    {0, 10, 1, 0x2c65ULL, -1, 2, 34, "46f49a31845587372b20de64786049710aac68661a77dd6eb7a41982f7eb6dc4", "e5784bff77de45a892cfc4d950b5ac14a6f59869f45dc3a39766b860349e4625", "1241bb642b116d0989324264d35eebe18a397b9fb2f402c0ab348ff465b7cd7d", "71e2655cd7d4a93eb21958616685fc03c8c9f91c815dfbe2", "000000000000000000000000000000000000000000000000", "aa91dbfd9c7d793b9bf3fdb20fa3ebd8b5fa22d73c6a5c76"},
    {0, 10, 2, 0x2c66ULL, -1, 2, 34, "97c86a76d439ac0aae22cdf6448ed6ec87c093b0c79326b60aa76b5dcba4479f", "29cbff967d9818ca295d3e0890d5dd595fec5c4169f26fb78305162097be0b88", "f681605fb181ba37e9a3d70af21589176fb26b1d780c1b3997ff613e9bad5b9e", "2f462f555e81c91ee411cc134df0886b7fde2683b7d5a54b", "000000000000000000000000000000000000000000000000", "81674add3a39530b8e1430c27407a033ffbffc999651a866"},
    {1, 6, 0, 0x2ca0ULL, -1, 6, 40, "6a1c411666fdb98ed99d33065d4264421e67e079f43ece839214245dffceb068", "e83c8b99aa9395c82cd803a2a7120c398df973fe25dcdd3f43e45e29188be83e", "a3e325dcb2a823bc58a54832e88aab509e185fd68d92d7ac78439c584881624e", "8c938958bcb124b5668fa227eb1b9a622a7d9545dd081f9b", "000000000000000000000000000000000000000000000000", "d1d511a378de50876681c7382c652ac9b1ab0eab6add314f"},
    {1, 6, 1, 0x2ca1ULL, -1, -2, 0, "", "", "", "", "", ""},
    {1, 6, 2, 0x2ca2ULL, -1, 6, 40, "782349fe52427ac7dc6a562c50d94b54e17a01a28ce005e905f4f5f7973abf48", "a00e6ba055cd1311c4547cde3c1d0acf1dfd4e7573551b54c6bd230855051cdf", "09e83359232835c272d33e33a8aeaaec6e644b9a51e29d75adc9f756f885715c", "cf04cc19ae4cbd5feb58e550cfb658d29fa471fd4f02633e", "000000000000000000000000000000000000000000000000", "a89b8e197aa0c8f5af25c14f9de31befa16869053838dcbc"},
    {1, 8, 0, 0x2cb4ULL, -1, 6, 50, "4ad1c6fc9a9bab1704b4724d14255445fb24204f2a3c9c8602b6187e375b323d", "655597018eaecc6f459777171d85aa9daabcdf09faa6bd7d69e7e7b3346e1d8a", "8b5e1beef5d04816387cd13c1f09cb054da0719d5ba246fcf94fba059e7c2840", "94705a28b653a340f8858e97b268b7db9da34069104f7519", "000000000000000000000000000000000000000000000000", "54045089a2c7d2dc2a3632c198e61af9408177ac68b87b7f"},
    {1, 8, 1, 0x2cb5ULL, -1, -2, 0, "", "", "", "", "", ""},
    {1, 8, 2, 0x2cb6ULL, -1, 6, 50, "9dab67d6c33c33df664b0146009543922a239bcb6805feebff43bb906fb95787", "88f46e9ab869c9f7ec5f8501f9d9bace2d9e766734cad3bf5e36467a8350d5b7", "0f820201765659ee333952cfdabf051b575b3f3f7a4b77cab68d64870b1549f2", "a93b26a4150cf7e8a7004e842699e809a66f2c5f0797cf8f", "000000000000000000000000000000000000000000000000", "bfafedf5eae5e71e53d4bdd30b005c9019755f91203ec613"},
    {1, 10, 0, 0x2cc8ULL, -1, 6, 60, "30cfc084a6275d18b83b915c9007579325adcb354577b0b8258636e62f805c0d", "5e5e952cc25ca2bebca0e1a16343e220f3ebf43c588bf2078650eab343172cb8", "acfd99e96e442e283962fff64d588677a75bf7bcf53f961f64d927aa8f459a7e", "43ecd4cef3b31924c39168a3c7fdaf6165ae45b35c43fbb1", "000000000000000000000000000000000000000000000000", "548cb9345e37d5ca2e64014ed576024ac344e13f962133ef"},
    {1, 10, 1, 0x2cc9ULL, -1, -2, 0, "", "", "", "", "", ""},
    {1, 10, 2, 0x2ccaULL, -1, 6, 60, "687a0666c09d0fafe10427627061c22ce2758bf2fc138149135f8484229de22b", "1a52a198a8692664d6bca7048418830bb68d381a8212069217c14f2d3787777c", "9381987456cc7d2e9299ef0ad405602155af5a3b45830eb48a263af333c7d875", "649b5acb52b7ad7e69deba8c31f1ebcc5346230b68652729", "000000000000000000000000000000000000000000000000", "aaaa2c51c5bfe1783a2784e963760e72b2ff332faabe2520"},
    {2, 6, 0, 0x2d04ULL, -1, 8, 35, "0d1dd9cb3b2f7954237d4718c8711ecb14343af7fc36f3e6df3d882be2b5db14", "3f549aa4d95195731ceeae58e98b8bb1dadbc2f9a922ae3c35355157238bacd0", "1770e6efb02043ef80696569b3f287c4eded5ea5322a6aa182e54eef3a83b3b2", "e43e35093ea84509a0e8024bbc2181e2ba96b0df11fb203d", "000000000000000000000000000000000000000000000000", "6d5c19cadec461f70069c8ef4d3c7d9ad8655046d8f31f1e"},
    {2, 6, 1, 0x2d05ULL, -1, 8, 35, "d71e6de2e3c19a230998f04b1053d5b257206245ae97b90fb980de86f128ccd0", "d2e2b3989dd2c314d0e4a3bf5a50ea9ac18e20131d9abb11abec401a01c8eead", "fdca7d11f58efe8be2b284a583538fbdd24a302f21dd0f14835b9a41f6cb71c9", "1bf265fca2961fd43b341247702b8182b02ecc86517bf7b6", "000000000000000000000000000000000000000000000000", "8a79d4c85a3a7704fece1ac43e94b02a0e106ae2a9f33e41"},
    {2, 6, 2, 0x2d06ULL, -1, -2, 0, "", "", "", "", "", ""},
    {2, 8, 0, 0x2d18ULL, -1, 8, 43, "d65d0e919cc58ec7c4d6fa0815992ba32f8738f4057e48993e2b059069bdb13a", "e1a79d05258b43b8378a262eaec6ac35baca4c0d497485aa5dd05f74622b8e37", "08653f054f035c3f696f5601f486d9ab7a835fbe0bb87163061d32534408e12d", "8726a7d921cecb5ea85abeb4b2206bcb5f183b489d618dbf", "000000000000000000000000000000000000000000000000", "8644a84e8ec515fe9fb62eda4ef6bf0cb5725340a6cac7e4"},
    {2, 8, 1, 0x2d19ULL, -1, 8, 43, "4bebcf3f029b156431af0a84bb7a72eaaeb0d0a71071d95525442776698d104f", "aaf5f89d2cab81e631cbfaade9d3f5815d9b9428bce818f529ae132610c1623c", "a19f0ba42a6ccf09ed3d06237ed53fa4b1856cf84ecda888a78de8dc36a961e9", "811f78f4ae0603614e0f8260cd92f2cdb6c892ecbb8b4db0", "000000000000000000000000000000000000000000000000", "35389d136537d027b602f2595d451fdc1925237f36c8398e"},
    {2, 8, 2, 0x2d1aULL, -1, 8, 44, "55e6846c62b0634f3c72a341ca7af69ed5c66eaa502b958c246346d355790d89", "9c9b4b6249fecc8eee8270727f8294644d9165ab9a90a93aa3ea3e1d41e3c685", "a868c7e8404ab1d6314ccec7a16748a0d5765b6215e3e360d423205aca75693c", "8b5a7000fc1ed6bbaa379ca3210622efc4c763c20e8c7d3a", "000000000000000000000000000000000000000000000000", "bb647719bcda114e61978e05357318fbb52fc02e7da3cd27"},
    {2, 10, 0, 0x2d2cULL, -1, 8, 51, "54642f7cb128962639e5da5b7ef561b18aa22386fa812d526ea5e919f6743b4b", "d0b7ea281e0e51ab79dd37a0307bdfaab51a005a3dbf57d8947988f9557e4d53", "4bb24c97d07d4d3432a04d9b4256333448186049b95955f30a743392db6ae446", "5c77d445debedf7019615449741547ee2b4da8862ab03fae", "000000000000000000000000000000000000000000000000", "00e4aefc7915b1d3a53741d452c42540e677f969692b28b0"},
    {2, 10, 1, 0x2d2dULL, -1, 8, 51, "ee6608217a75009191c3517e0c2b270ab61c367463c5534db45268b56341a935", "d5bdd19732714d873474c3bf598361a7e93a92a61ac31831741119a5f0afef45", "bccaddff0b383aca112e964fcdbda939058257d14fdf7a02869ca1d2326dd1a0", "310a32eb7d07ecbe71beab2299105d2e8ea5804fa97a5c57", "000000000000000000000000000000000000000000000000", "62f2f666120ca16c5c60c8ec3ac817b73c89ec7552dd8d9a"},
    {2, 10, 2, 0x2d2eULL, -1, 8, 52, "09e63182fb1c2216a7a2a4f651a9bf22f3a796083769a98f752a42d305a0f9ef", "9450934ed160bc0622f68ace06b2055f4fd8712f5085fdb06c5146756ca69e89", "fa249b30c3e080b61325e5e58c791bb97a343398175566310345cfce1f7130d0", "ef9740500f6229b7cf3f58267256e0f3e9c9ac9aee38fafb", "000000000000000000000000000000000000000000000000", "83c3542276df07161cd2297919e105ca867cff6ab4e8725c"},
    {0, 2, 0, 0x2c14ULL, -1, 2, 10, "fd778cd3ec3e5d8cbba52302c9e8efd3cd9ad56ea110a6512392866f5f360aee", "ae0e6e27867a4c0350944046f5258c27d0df8f0f493582c414783e675a37e3c0", "c8319a741bfe44446da693e4b02e494bfe1a198f97752a58fb607e1c3c5d30db", "8f74d2cac3444cf3e37e3db6edac32bade8893b20cbddee6", "000000000000000000000000000000000000000000000000", "624332fd6bfd1b0caaf2c994e8c3193529eae9c33d00151a"},
    {1, 5, 2, 0x2c98ULL, -1, 6, 35, "3879334c33549989d78453a22a548fccbfa2b18a34d0684bf0e14b6824adb00c", "1a3c6a3f83a012ca2a66c851077e90fe3b964da5479691fad3fa669a4562e5da", "1eae486b7accf776b9d8864edde7fd535ada09fead9e12ea3caa0f979cf7807f", "2e9a76147af6dc448d5f011d3a6e16d18a29825695f8a993", "000000000000000000000000000000000000000000000000", "6f6fca7576764f1b61103d05ad518500ace99cee18884eb9"},
    {2, 7, 2, 0x2d10ULL, -1, 8, 40, "8cbd89eefb53499f0291898b65452193971b7bc7b0857269674c1808c02adfc6", "fb2a8c43c009ac663d1d176f1669d7f13468b85cb380b5a86f913f4e18f27e24", "c6f48509c94b622dde823449b9eadfb96bf481d47ff712b73049ddff35e2490c", "dcfdf0ae0291274fd1d7c204e5edb1f59218dedfc8981cff", "000000000000000000000000000000000000000000000000", "7db517ba0e71b09011664a2b1c57d1c91d1595fd0f9afd3c"},
    {2, 20, 0, 0x2d90ULL, -1, 8, 91, "7891b62c621b034f4c4e3b749b5cfcb7ee22ddf53735fcffb58c3ae519c6c5ab", "4a3d42acda86c4b913bd358819e306d491185955eea943e836dbf1dc5cc97b18", "2276eb56e73011697a17df8c41fa0405802e7968acfcbb3fa43dd601840a0b59", "094cc9650cef87bdac4eecdefabd2a69ea66f626df06736c", "000000000000000000000000000000000000000000000000", "d1820684134f89b9ecf10cdf60c0a3b52de32bc39d1deeba"},
    {0, 10, 0, 0x2c64ULL, 93, -1, 34, "b60017b952be0440a15e5fdc15ef43e9110ab0ec39654e06031211df6fcda744", "8ba59bfc4f8780433b905864597dc1876a8b248449fd73f2f4ff88b654a0e43b", "402681851270c83632296126dba6075c4cdb0954700d9f617e3f3da8c934469f", "07ba4990ed6c0aed92f01339af4d695a15bc46010ad0b4a6", "869e35226639b6daa9442b519f5ddcaddde9e6b4b754d2c9", "66ec0f074c063cbfe4f4508cd2cb5221f6498a8ab1c39112"},
    {1, 10, 0, 0x2cc8ULL, 660, -1, 60, "d276fc66dc39e9c5e46142582df7d1263a66237a2e9dd4bf349129ed96b7f308", "b01832e210fc3da7aa864f6c06d2712c5ee5c41912c7b60f8b188f51850f4fac", "8f4da90681f5d0b8eaa2bf961e13202247be3351591ac3085eb0d30e0eaa373d", "dfb731179033a2b18221c9b93f688e32cb9a32944a262297", "0e215c946a5f77077577c617b64ad7dc7ab6fe50a94b9fba", "548cb9345e37d5ca2e64014ed576024ac344e13f962133ef"},
    {2, 10, 0, 0x2d2cULL, 203, -1, 51, "1093651aad941d9a9ce28e00848e079a1b35f6bad2c1510d6ec2c910fa931f51", "2f9123e5c20448675c76236ca5417e56401b795826b5d512f1821dea05cce03b", "a8e369ea13b63f999f360d33e27d3b50d86524b5770f72f326687e9688a5ffe9", "95d56c4ffee294ea1ba070697854d1c55ad2171ca1fee96e", "179deb8efa51fd23c16fb3b42bd1756b84be3b78869af22a", "00e4aefc7915b1d3a53741d452c42540e677f969692b28b0"},
    {0, 19, 0, 0x2cbeULL, -1, 2, 61, "ee225dd6961370e36667e8267ccc64b6a85417c31d1e12096b8a450870034bf6", "bc98718f6010b019d5da9c5b8d1cce724aa057e4bb5ebea38387091eebdb1cc8", "2ce3cb75aec66bb9ab51136334428f0289744f42fbc9a4fbd28e8cad83babd0c", "e95bd293c55eeac646dbe7b336d7ca9ddd944901b6dee6b6", "000000000000000000000000000000000000000000000000", "2e9c6c5d7d58ce24da3051042dd2c4ab46e84e51963fbc40"},
    {0, 19, 0, 0x2cbeULL, 285772, -1, 61, "dd0abd639efa2018652f877ff75b1d06fe9e3e6d142361a199510c047668da23", "843ce48a0068875d15f193403662338de3004de56344d4e9f324c3bf84fba116", "a99061c8913dc595572d8b48c0b5ebab0620cf3bbe091a7ae6a49444d71d73c8", "71d8dc4781fadc9dfcf1cd5879ab06c5bade4d8bd6af8382", "a80d7263951c16efac9822a6f6cd30bb0efadbab75982352", "2e9c6c5d7d58ce24da3051042dd2c4ab46e84e51963fbc40"},
    {1, 19, 0, 0x2d22ULL, -1, 6, 105, "8e8babae057a05caa801fb86b6ca91fcf8232aff1906938447ac6480aab6834b", "08bf5d9d5d90eadb56471bce3e5c5d9d8ad74ac64bbada0fd4cbf640ce20d4d9", "469f54c98f11377727dd56f806f3a481489e237131670d814c3834780ce594f5", "b14501ba34738b88b020fc57a1ae9f461bce3cc6632026f8", "000000000000000000000000000000000000000000000000", "6a35589b85e3212dc48cf34b276aa53dea20d435d200bea4"},
    {1, 19, 0, 0x2d22ULL, 326275, -1, 105, "c3a1e7071177e91f6b2672c095e1e5d673309f9d501c7280a4c2896ce4c7e26f", "92c896a80af9f2f3101d139aacb0c67c6a598c40802bd466981bf5d8f1c83822", "b9d794200e202fe4d7badb082b1d416b0efc69fbae825009be463757b955fabc", "ca29a64743399d479ebedbf27301c09c0274e15a5c9059c3", "a379230fa18cd9c579911888f0d93596272162e9e194a1f2", "6a35589b85e3212dc48cf34b276aa53dea20d435d200bea4"},
    {2, 19, 0, 0x2d86ULL, -1, 8, 87, "a7aa5ce9828edec76b7d9cbf3ca85fbad520a0fe1d225e141a225bc4bfd27cbe", "f84e43c88e1bc4e2f24a77694c0e45d756fe3450feddcad31c4236aee14474b7", "6be05ef288cf90c5ad963054cb4efbf996b51e5d2b3a5c513a9299e54cf1a3d6", "e138f1fc073e5ad8c57692deaede3ab6c6a7c92b73f2b5f9", "000000000000000000000000000000000000000000000000", "48ecb0cdca96be0ecd9c80886741a9d1cc3447b9757946f3"},
    {2, 19, 0, 0x2d86ULL, 366778, -1, 87, "a42270ed6a3d65208084804d65d163e074114dcc9b65f52e02331d0bf58664ad", "aaaa785f21fdbd7cd1a89728dac52a044d755e1a2713f6eadc81b3be849c3d88", "16ed7a83b60f3d48243091332a98c651b905ca6142854ffb8220d95a48ff3a7a", "03c8346c045148ae509d384fddc85ffde2e9a3a693042c14", "e382926b47af3937ac2beac51ada3c415d851cb8138a572c", "48ecb0cdca96be0ecd9c80886741a9d1cc3447b9757946f3"},
};
static const int NREF = (int)(sizeof(REF) / sizeof(REF[0]));

// st.encode() of the k = 10 Auto statements (ZCREF_STMT rows).
static const char* STMT10[3] = {
    "0a00000000000000010000000000000000000000000000000100000000000000020000000000000001000000000000000000000000000000000000000000000001000000000000000000000000000000010000000000000000000000ffffffff000000000000000000000000000000000100000000000000000000000000000002000000000000000100000000000000010000000000000000000000000000000a00000000000000000400000000000010040000000000002004000000000000300400000000000040040000000000005004000000000000600400000000000070040000000000008004000000000000a0040000000000000100000000000000c004000000000000",
    "0a00000000000000050000000000000000000000000000000100000000000000020000000000000001000000000000000000000000000000000000000000000004000000000000000000000000000000010000000000000001000000000000000100000000000000020000000000000001000000000000000300000000000000010000000000000000000000ffffffff0000000000000000000000000000000001000000000000000400000000000000010000000000000001000000000000000500000000000000000000000000000000040000000000000008000000000000000c00000000000000100000000000000a0000000000000000140000000000002014000000000000401400000000000060140000000000008014000000000000a014000000000000c014000000000000e0140000000000000015000000000000201500000000000005000000000000004015000000000000441500000000000048150000000000004c150000000000005015000000000000",
    "0a00000000000000070000000000000000000000000000000300000000000000020000000000000001000000000000000000000000000000000000000000000001000000000000000000000000000000010000000000000000000000ffffffff0000000000000000000000000000000001000000000000000000000000000000020000000000000003000000000000000100000000000000000000000000000000000000000000000200000000000000010000000000000001000000000000000200000000000000010000000000000001000000000000000000000000000000000000000000000001000000000000000300000000000000010000000000000000000000ffffffff0000000000000000000000000000000001000000000000000400000000000000010000000000000002000000000000000100000000000000000000000000000000000000000000000200000000000000050000000000000001000000000000000600000000000000010000000000000000000000ffffffff000000000000000000000000000000000200000000000000050000000000000002000000000000000600000000000000010000000000000001000000000000000700000000000000000000000000000000040000000000000008000000000000000c0000000000000010000000000000001400000000000000180000000000000a00000000000000001c000000000000201c000000000000401c000000000000601c000000000000801c000000000000a01c000000000000c01c000000000000e01c000000000000001d000000000000201d0000000000000700000000000000401d000000000000441d000000000000481d0000000000004c1d000000000000501d000000000000541d000000000000581d000000000000",
};

static const char* FORM[3] = {"bit", "abcde", "rne"};

static std::string hx(const uint8_t* b, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; i++) {
        s += d[b[i] >> 4];
        s += d[b[i] & 15];
    }
    return s;
}
static std::string ehx(E3 v) {
    uint8_t b[24];
    const uint64_t w[3] = {v.c0, v.c1, v.c2};
    for (int i = 0; i < 24; i++) b[i] = (uint8_t)(w[i >> 3] >> (8 * (i & 7)));
    return hx(b, 24);
}
static std::string words_digest(const uint64_t* w, size_t n) {
    std::vector<uint8_t> b(8 * n);
    for (size_t i = 0; i < 8 * n; i++) b[i] = (uint8_t)(w[i >> 3] >> (8 * (i & 7)));
    uint8_t o[32];
    hb3_hash(b.data(), b.size(), o);
    return hx(o, 32);
}
static bool e_eq(E3 a, E3 b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2; }
static bool e_is0(E3 a) { return a.c0 == 0 && a.c1 == 0 && a.c2 == 0; }
static uint64_t h_pow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = gl_mul(r, a);
        a = gl_mul(a, a);
        e >>= 1;
    }
    return r;
}
static uint64_t h_inv(uint64_t a) { return h_pow(a, P - 2); }
static uint64_t h_int(long v) { return v >= 0 ? (uint64_t)v : P - (uint64_t)(-v); }

// ---- rand 0.8 StdRng (ChaCha12, rand_core 0.6.4 BlockRng, PCG32 seeding) ----
struct HRng {
    uint32_t key[8];
    uint64_t ctr;
    uint32_t buf[64];
    uint32_t idx;
};
static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
#define ZC_QR(a, b, c, d)            \
    x[a] += x[b];                    \
    x[d] = rotl32(x[d] ^ x[a], 16);  \
    x[c] += x[d];                    \
    x[b] = rotl32(x[b] ^ x[c], 12);  \
    x[a] += x[b];                    \
    x[d] = rotl32(x[d] ^ x[a], 8);   \
    x[c] += x[d];                    \
    x[b] = rotl32(x[b] ^ x[c], 7);
static void chacha12_block(const uint32_t key[8], uint64_t c, uint32_t* out) {
    uint32_t x[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u, key[0], key[1], key[2], key[3],
                      key[4], key[5], key[6], key[7], (uint32_t)c, (uint32_t)(c >> 32), 0u, 0u};
    uint32_t in[16];
    memcpy(in, x, 64);
    for (int r = 0; r < 6; r++) {
        ZC_QR(0, 4, 8, 12) ZC_QR(1, 5, 9, 13) ZC_QR(2, 6, 10, 14) ZC_QR(3, 7, 11, 15)
        ZC_QR(0, 5, 10, 15) ZC_QR(1, 6, 11, 12) ZC_QR(2, 7, 8, 13) ZC_QR(3, 4, 9, 14)
    }
    for (int i = 0; i < 16; i++) out[i] = x[i] + in[i];
}
static HRng rng_seed(uint64_t state) {
    HRng g;
    for (int i = 0; i < 8; i++) {
        state = state * 6364136223846793005ULL + 11634580027462260723ULL;
        const uint32_t xs = (uint32_t)(((state >> 18) ^ state) >> 27), rot = (uint32_t)(state >> 59);
        g.key[i] = (xs >> rot) | (xs << ((32 - rot) & 31));
    }
    g.ctr = 0;
    g.idx = 64;
    return g;
}
static void rng_refill(HRng& g) {
    for (int b = 0; b < 4; b++) chacha12_block(g.key, g.ctr + b, g.buf + 16 * b);
    g.ctr += 4;
}
static uint64_t rng_u64(HRng& g) {
    if (g.idx < 63) {
        const uint64_t v = g.buf[g.idx] | ((uint64_t)g.buf[g.idx + 1] << 32);
        g.idx += 2;
        return v;
    }
    if (g.idx >= 64) {
        rng_refill(g);
        g.idx = 2;
        return g.buf[0] | ((uint64_t)g.buf[1] << 32);
    }
    const uint64_t x = g.buf[63];
    rng_refill(g);
    g.idx = 1;
    return ((uint64_t)g.buf[0] << 32) | x;
}
// ark-ff B::rand: a Montgomery limb below p, canonical value u 2^-64.
static uint64_t rng_b(HRng& g) {
    for (;;) {
        const uint64_t u = rng_u64(g);
        if (u < P) return gl_mul(u, R_INV);
    }
}

// ---- host transcript (fs.rs Blake3Chain) ----
struct HKeys {
    uint32_t init[8];
    ZcKeys k;
};
static HKeys g_hk;
static void hk_init() {
    hb3_ctx_key(ZC_CTX "init", g_hk.init);
    zc_keys(&g_hk.k);
}
struct HTx {
    uint8_t s[32];
    uint64_t idx;
};
static void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; i++) v.push_back((uint8_t)(x >> (8 * i)));
}
static void put_u64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; i++) v.push_back((uint8_t)(x >> (8 * i)));
}
static HTx htx_new(const char* label, uint8_t hiding, uint32_t fid) {
    std::vector<uint8_t> m;
    const char* magic = "FASRZKML";
    m.insert(m.end(), magic, magic + 8);
    put_u32(m, 1);
    put_u32(m, 2);
    put_u64(m, strlen(label));
    m.insert(m.end(), label, label + strlen(label));
    m.push_back(hiding);
    put_u32(m, fid);
    for (int i = 0; i < 32; i++) m.push_back(0);
    HTx t;
    hb3_derive(g_hk.init, m.data(), m.size(), t.s);
    t.idx = 0;
    return t;
}
static void htx_hdr(std::vector<uint8_t>& m, const HTx& t, uint8_t kind, const char* tag, uint64_t lenf) {
    m.insert(m.end(), t.s, t.s + 32);
    m.push_back(kind);
    m.push_back((uint8_t)strlen(tag));
    m.insert(m.end(), tag, tag + strlen(tag));
    put_u64(m, lenf);
}
static void htx_absorb(HTx& t, const char* tag, const uint8_t* pay, size_t n) {
    std::vector<uint8_t> m;
    htx_hdr(m, t, 0xA5, tag, n);
    m.insert(m.end(), pay, pay + n);
    hb3_derive(g_hk.k.ab, m.data(), m.size(), t.s);
}
static void htx_absorb_e(HTx& t, const char* tag, const E3* v, size_t n) {
    std::vector<uint8_t> b;
    for (size_t i = 0; i < n; i++) {
        put_u64(b, v[i].c0);
        put_u64(b, v[i].c1);
        put_u64(b, v[i].c2);
    }
    htx_absorb(t, tag, b.data(), b.size());
}
static E3 htx_ch(HTx& t, const char* tag) {
    uint64_t c[3];
    for (uint32_t i = 0; i < 3; i++) {
        std::vector<uint8_t> m;
        htx_hdr(m, t, 0x5A, tag, 0);
        put_u64(m, t.idx);
        put_u32(m, i);
        uint8_t o[32];
        hb3_derive(g_hk.k.ch, m.data(), m.size(), o);
        uint32_t w[8];
        hb3_words(o, w, 8);
        c[i] = zc_le256(w);
    }
    std::vector<uint8_t> m;
    htx_hdr(m, t, 0x5A, tag, 0);
    put_u64(m, t.idx);
    hb3_derive(g_hk.k.ra, m.data(), m.size(), t.s);
    t.idx++;
    return e3(c[0], c[1], c[2]);
}

// ---- forms of the Rust test module ----
static void put_mono(ZkmlTvZcStatement& s, uint32_t g, bool neg, std::initializer_list<std::pair<uint32_t, uint32_t>> pw) {
    const uint32_t m = s.nmono++;
    s.mono_gate[m] = g;
    s.mono_coef[m][0] = neg ? P - 1 : 1;
    uint32_t f = 0;
    for (auto& q : pw) {
        s.mono_atom[m][f] = q.first;
        s.mono_exp[m][f] = q.second;
        f++;
    }
    s.mono_npow[m] = f;
}
static int form_stmt(int fi, int k, int plan, ZkmlTvZcStatement& s, ZcRun& R) {
    memset(&s, 0, sizeof s);
    s.k = (uint32_t)k;
    s.plan = (uint32_t)plan;
    s.oracle = 1;
    if (fi == 0) {
        s.nf = 1;
        s.ngates = 1;
        put_mono(s, 0, false, {{0, 1}});
        put_mono(s, 0, true, {{0, 2}});
    } else if (fi == 1) {
        s.nf = 5;
        s.ngates = 1;
        put_mono(s, 0, false, {{0, 1}, {1, 1}, {2, 1}, {3, 1}});
        put_mono(s, 0, true, {{4, 1}});
    } else {
        s.nf = 7;
        s.ngates = 3;
        put_mono(s, 0, false, {{0, 1}});
        put_mono(s, 0, true, {{0, 2}});
        put_mono(s, 1, false, {{1, 1}, {2, 1}});
        put_mono(s, 1, false, {{3, 1}});
        put_mono(s, 1, true, {{4, 1}});
        put_mono(s, 2, false, {{5, 1}, {6, 1}});
        put_mono(s, 2, true, {{5, 2}, {6, 1}});
    }
    // ZcLayout::packed: columns, then blocks aligned to their size, then homes
    ZcRun T;
    memset(&T, 0, sizeof T);
    int rc = zc_gates_ok(s);
    if (rc || (rc = zc_plan(s, T))) return rc;
    const uint64_t col = 1ULL << k;
    for (uint32_t a = 0; a < s.nf; a++) s.cols[a] = a * col;
    uint64_t cur = s.nf * col;
    for (int j = 0; j < k; j++) {
        const uint64_t n = zc_block_cells(T.degs[j]);
        const uint64_t at = (cur + n - 1) / n * n;
        s.blocks[j] = at;
        cur = at + n;
    }
    const uint64_t h0 = (cur + 3) / 4 * 4;
    for (uint32_t a = 0; a < s.nf; a++) s.homes[a] = h0 + 4 * a;
    return zc_resolve(&s, R);
}
typedef std::vector<std::vector<uint64_t>> Cols;
static Cols form_wit(int fi, int k, uint64_t seed) {
    HRng g = rng_seed(seed);
    const size_t n = 1ULL << k;
    auto rnd = [&]() {
        std::vector<uint64_t> c(n);
        for (auto& v : c) v = rng_b(g);
        return c;
    };
    auto bit = [&]() {
        std::vector<uint64_t> c(n);
        for (auto& v : c) v = rng_u64(g) & 1;
        return c;
    };
    Cols c;
    if (fi == 0) {
        c.push_back(bit());
    } else if (fi == 1) {
        for (int i = 0; i < 4; i++) c.push_back(rnd());
        std::vector<uint64_t> e(n);
        for (size_t x = 0; x < n; x++) e[x] = gl_mul(gl_mul(gl_mul(c[0][x], c[1][x]), c[2][x]), c[3][x]);
        c.push_back(e);
    } else {
        c.push_back(bit());
        c.push_back(rnd());
        c.push_back(rnd());
        c.push_back(rnd());
        std::vector<uint64_t> d(n);
        for (size_t x = 0; x < n; x++) d[x] = gl_add(gl_mul(c[1][x], c[2][x]), c[3][x]);
        c.push_back(d);
        c.push_back(bit());
        c.push_back(rnd());
    }
    return c;
}
static void form_break(int fi, Cols& c, size_t x) {
    if (fi == 0) c[0][x] = 2;
    else c[4][x] = gl_add(c[4][x], 1);
}
// ZcMasks::from_fn and oracle_cells.
static std::vector<uint64_t> form_cells(const ZkmlTvZcStatement& s, const ZcRun& R, const Cols& c, uint64_t mseed) {
    HRng g = rng_seed(mseed);
    std::vector<uint64_t> cells(R.cells_end, 0);
    for (uint32_t a = 0; a < s.nf; a++)
        for (size_t x = 0; x < c[a].size(); x++) cells[s.cols[a] + x] = c[a][x];
    for (uint32_t j = 0; j < s.k; j++) {
        const uint32_t n = zc_block_cells(R.degs[j]), w = 1u << R.ne[j];
        for (uint32_t i = 0; i < n; i++) cells[s.blocks[j] + i] = (i % w) <= R.degs[j] ? rng_b(g) : 0;
    }
    for (uint32_t a = 0; a < s.nf; a++)
        for (int q = 0; q < 4; q++) cells[s.homes[a] + q] = rng_b(g);
    return cells;
}
static std::string cells_root(const std::vector<uint64_t>& cells) { return words_digest(cells.data(), cells.size()); }
static HTx test_chain(const std::string& root_hex) {
    HTx t = htx_new("tv-deg5-zc-test", 7, FIELD_ID);
    uint8_t r[32];
    for (int i = 0; i < 32; i++) r[i] = (uint8_t)strtoul(root_hex.substr(2 * i, 2).c_str(), nullptr, 16);
    htx_absorb(t, "tv/zc_test_root", r, 32);
    return t;
}

// ---- host verifier (verify_deg5_zc + verify_masked_unit) and closings ----
static E3 h_batch_ap(const ZkmlTvZcStatement& s, const E3* ap, const E3* at) {
    E3 acc = e_zero();
    for (uint32_t m = 0; m < s.nmono; m++) {
        E3 t = e_mul(ld3(s.mono_coef[m]), ap[s.mono_gate[m]]);
        for (uint32_t f = 0; f < s.mono_npow[m]; f++)
            for (uint32_t q = 0; q < s.mono_exp[m][f]; q++) t = e_mul(t, at[s.mono_atom[m][f]]);
        acc = e_add(acc, t);
    }
    return acc;
}
static void h_apow(E3 alpha, E3* ap) {
    ap[0] = e_one();
    for (int g = 1; g < GMAX; g++) ap[g] = e_mul(ap[g - 1], alpha);
}
static E3 h_batch(const ZkmlTvZcStatement& s, E3 alpha, const E3* at) {
    E3 ap[GMAX];
    h_apow(alpha, ap);
    return h_batch_ap(s, ap, at);
}
static E3 h_interp(const E3* v, int n, E3 r) {
    E3 acc = e_zero();
    for (int i = 0; i < n; i++) {
        E3 num = e_one();
        uint64_t den = 1;
        for (int j = 0; j < n; j++)
            if (j != i) {
                num = e_mul(num, e_sub(r, e_base((uint64_t)j)));
                den = gl_mul(den, h_int(i - j));
            }
        acc = e_add(acc, e_mulb(e_mul(v[i], num), h_inv(den)));
    }
    return acc;
}
static E3 h_l1(uint32_t d, E3 r) {
    E3 num = e_one();
    uint64_t den = 1;
    for (uint32_t i = 0; i <= d; i++)
        if (i != 1) {
            num = e_mul(num, e_sub(r, e_base(i)));
            den = gl_mul(den, h_int(1 - (long)i));
        }
    return e_mulb(num, h_inv(den));
}
struct HOut {
    E3 tau[KMAX], alpha, eps, r[KMAX], sigma, kap[NFMAX];
    HTx tx;
    bool ok;
};
static HOut h_verify(const ZkmlTvZcStatement& s, const ZcRun& R, HTx t, const std::vector<uint64_t>& pf) {
    HOut o;
    o.ok = true;
    htx_absorb(t, "tv/zc_stmt", R.stmt, R.stmt_len);
    for (uint32_t i = 0; i < R.k; i++) o.tau[i] = htx_ch(t, "tv/zc_tau");
    o.alpha = htx_ch(t, "tv/zc_alpha");
    const E3 mu = ld3(&pf[0]);
    htx_absorb_e(t, "msc/mu_t", &mu, 1);
    o.eps = htx_ch(t, "msc/eps");
    E3 expected = mu;
    for (uint32_t j = 0; j < R.k; j++) {
        const uint32_t d = R.degs[j];
        std::vector<E3> msg(d), ev(d + 1);
        for (uint32_t q = 0; q < d; q++) msg[q] = ld3(&pf[R.poff[j] + 3 * q]);
        ev[0] = msg[0];
        ev[1] = e_sub(expected, msg[0]);
        for (uint32_t q = 1; q < d; q++) ev[q + 1] = msg[q];
        htx_absorb_e(t, "sc/round", msg.data(), d);
        o.r[j] = htx_ch(t, "sc/ch");
        expected = h_interp(ev.data(), (int)d + 1, o.r[j]);
    }
    for (uint32_t g = 0; g < R.ngroups; g++) {
        const E3 rt = o.r[R.ts[g]];
        const E3 kg = e_mul(rt, e_sub(e_one(), rt));
        if (e_is0(kg)) o.ok = false;
        for (uint32_t a = 0; a < R.nf; a++)
            if (R.group_of[a] == g) o.kap[a] = kg;
    }
    std::vector<E3> fin(R.nf);
    const uint32_t fo = R.proof_words - 3 * R.nf;
    for (uint32_t a = 0; a < R.nf; a++) fin[a] = ld3(&pf[fo + 3 * a]);
    E3 eqv = e_one();
    for (uint32_t i = 0; i < R.k; i++)
        eqv = e_mul(eqv, e_add(e_mul(o.tau[i], o.r[i]), e_mul(e_sub(e_one(), o.tau[i]), e_sub(e_one(), o.r[i]))));
    o.sigma = e_sub(expected, e_mul(o.eps, e_mul(eqv, h_batch(s, o.alpha, fin.data()))));
    htx_absorb_e(t, "sc/finals", fin.data(), R.nf);
    o.tx = t;
    return o;
}
static E3 h_mle(const uint64_t* col, uint32_t k, const E3* r) {
    std::vector<E3> t(1ULL << (k - 1));
    for (size_t i = 0; i < t.size(); i++) t[i] = e_add(e_base(col[2 * i]), e_mulb(r[0], gl_sub(col[2 * i + 1], col[2 * i])));
    for (uint32_t j = 1; j < k; j++) {
        const size_t h = t.size() / 2;
        for (size_t i = 0; i < h; i++) t[i] = e_add(t[2 * i], e_mul(r[j], e_sub(t[2 * i + 1], t[2 * i])));
        t.resize(h);
    }
    return t[0];
}
struct HClose {
    E3 opened, resid;
    int held;
    bool sigma_ok, atoms_ok;
};
static HClose h_closings(const ZkmlTvZcStatement& s, const ZcRun& R, const std::vector<uint64_t>& cells,
                         const HOut& o, const std::vector<uint64_t>& pf) {
    HClose c;
    c.opened = e_zero();
    for (uint32_t j = 0; j < R.k; j++) c.opened = e_add(c.opened, zc_block_eval(&cells[s.blocks[j]], R.ne[j], o.r[j]));
    c.resid = e_sub(c.opened, o.sigma);
    c.sigma_ok = e_is0(c.resid);
    c.atoms_ok = true;
    const uint32_t fo = R.proof_words - 3 * R.nf;
    int held = c.sigma_ok ? 1 : 0;
    for (uint32_t a = 0; a < R.nf; a++) {
        const uint64_t* h = &cells[s.homes[a]];
        const E3 m = e3(gl_add(h[0], gl_mul(h[3], 7)), h[1], h[2]);
        const E3 lhs = e_add(h_mle(&cells[s.cols[a]], R.k, o.r), e_mul(o.kap[a], m));
        if (e_eq(lhs, ld3(&pf[fo + 3 * a]))) held++;
        else c.atoms_ok = false;
    }
    c.held = held;
    return c;
}
// C = sum_x eq(tau, x) P(F(x)) on the witness (0 for an honest one).
static E3 h_gate_sum(const ZkmlTvZcStatement& s, const ZcRun& R, const std::vector<uint64_t>& cells, const HOut& o) {
    std::vector<E3> eq(1, e_one());
    for (uint32_t i = 0; i < R.k; i++) {
        const size_t n = eq.size();
        eq.resize(2 * n);
        for (size_t x = 0; x < n; x++) {
            const E3 h = e_mul(eq[x], o.tau[i]);
            eq[x + n] = h;
            eq[x] = e_sub(eq[x], h);
        }
    }
    E3 acc = e_zero(), at[NFMAX], ap[GMAX];
    h_apow(o.alpha, ap);
    for (size_t x = 0; x < eq.size(); x++) {
        for (uint32_t a = 0; a < R.nf; a++) at[a] = e_base(cells[s.cols[a] + x]);
        acc = e_add(acc, e_mul(eq[x], h_batch_ap(s, ap, at)));
    }
    return acc;
}

// ---- device run of 1 proof ----
struct DevCase {
    uint64_t* cells;
    ZkmlTvZcTx* tx;
    uint64_t* proof;
    void* work;
    size_t wb, ncells;
    ZkmlTvZcDevIO io;
};
static DevCase dev_alloc(const ZcRun& R, const std::vector<uint64_t>& cells) {
    DevCase d;
    d.ncells = cells.size();
    d.wb = R.bytes;
    CU(cudaMalloc(&d.cells, 8 * cells.size()));
    CU(cudaMalloc(&d.tx, sizeof(ZkmlTvZcTx)));
    CU(cudaMalloc(&d.proof, 8 * R.proof_words));
    CU(cudaMalloc(&d.work, d.wb));
    CU(cudaMemcpy(d.cells, cells.data(), 8 * cells.size(), cudaMemcpyHostToDevice));
    d.io.cells = d.cells;
    d.io.ncells = d.ncells;
    d.io.tx = d.tx;
    d.io.proof = d.proof;
    d.io.work = d.work;
    d.io.work_bytes = d.wb;
    return d;
}
static void dev_free(DevCase& d) {
    cudaFree(d.cells);
    cudaFree(d.tx);
    cudaFree(d.proof);
    cudaFree(d.work);
}
static ZkmlTvZcTx to_dtx(const HTx& t) {
    ZkmlTvZcTx d;
    hb3_words(t.s, d.s, 8);
    d.idx = t.idx;
    return d;
}
// R-SC3 canary: the work buffer reads all zero after a proof.
static long g_canary_ok = 0, g_canary_bad = 0;
static uint64_t work_dirty(const void* work, size_t bytes) {
    std::vector<uint64_t> h(bytes / 8);
    CU(cudaMemcpy(h.data(), work, 8 * h.size(), cudaMemcpyDeviceToHost));
    uint64_t nz = 0;
    for (uint64_t w : h) nz += w != 0;
    return nz;
}
static void canary(const void* work, size_t bytes, const char* what) {
    const uint64_t nz = work_dirty(work, bytes);
    if (nz == 0) g_canary_ok++;
    else g_canary_bad++;
    CHECK(nz == 0, "R-SC3 canary %s: %" PRIu64 " of %zu work words nonzero", what, nz, bytes / 8);
}
static int dev_prove(DevCase& d, const ZkmlTvZcStatement& s, const HTx& t0, int kind, uint32_t words,
                     std::vector<uint64_t>& pf, ZkmlTvZcTx& tx_out) {
    const ZkmlTvZcTx dt = to_dtx(t0);
    CU(cudaMemcpy(d.tx, &dt, sizeof dt, cudaMemcpyHostToDevice));
    CU(cudaMemset(d.proof, 0xA5, 8 * words));
    CU(cudaMemset(d.work, 0xA5, d.wb));
    const int rc = zkml_tv_deg5_zc_prove_dev(&s, &d.io, kind, 0);
    CU(cudaDeviceSynchronize());
    pf.assign(words, 0);
    CU(cudaMemcpy(pf.data(), d.proof, 8 * words, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(&tx_out, d.tx, sizeof tx_out, cudaMemcpyDeviceToHost));
    canary(d.work, d.wb, "deg5");
    return rc;
}

// ---- kc2: statements, device runs, host verifier and closings ----
static inline uint64_t sm64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t sm_f(uint64_t& s) {
    const uint64_t x = sm64(s);
    return x >= P ? x - P : x;
}
template <class F>
static void par_for(uint32_t n, F f) {
    unsigned nt = std::thread::hardware_concurrency();
    nt = nt < 1u ? 1u : (nt > 32u ? 32u : nt);
    std::atomic<uint32_t> next(0);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; t++)
        th.emplace_back([&]() {
            for (uint32_t i; (i = next++) < n;) f(i);
        });
    for (auto& x : th) x.join();
}

struct Kc2St {
    std::vector<uint32_t> gate_mono, gate_sel, mono_fac, fac_atom, fac_exp;
    std::vector<uint64_t> mono_coef, blocks, homes;
    std::vector<ZkmlTvKc2Atom> atoms;
    std::vector<ZkmlTvKc2Sel> sels;
    ZkmlTvKc2Statement st;
    void gate(uint32_t sl) {
        gate_mono.push_back((uint32_t)mono_fac.size());
        gate_sel.push_back(sl);
    }
    void mono3(const uint64_t* c, const std::vector<std::pair<uint32_t, uint32_t>>& fs) {
        mono_fac.push_back((uint32_t)fac_atom.size());
        for (auto& f : fs) {
            fac_atom.push_back(f.first);
            fac_exp.push_back(f.second);
        }
        for (int i = 0; i < 3; i++) mono_coef.push_back(c[i]);
    }
    void mono(uint64_t c0, std::initializer_list<std::pair<uint32_t, uint32_t>> fs) {
        const uint64_t c[3] = {c0, 0, 0};
        mono3(c, std::vector<std::pair<uint32_t, uint32_t>>(fs));
    }
    void done() {
        gate_mono.push_back((uint32_t)mono_fac.size());
        mono_fac.push_back((uint32_t)fac_atom.size());
    }
    void bind(uint32_t k, uint32_t plan, const uint64_t* mcells, uint64_t nmask, uint64_t moracle) {
        memset(&st, 0, sizeof st);
        st.k = k;
        st.nf = (uint32_t)atoms.size();
        st.ngates = (uint32_t)gate_mono.size() - 1u;
        st.nmono = (uint32_t)mono_fac.size() - 1u;
        st.nfac = (uint32_t)fac_atom.size();
        st.nsel = (uint32_t)sels.size();
        st.plan = plan;
        st.gate_mono = gate_mono.data();
        st.gate_sel = gate_sel.empty() ? nullptr : gate_sel.data();
        st.mono_fac = mono_fac.data();
        st.mono_coef = mono_coef.data();
        st.fac_atom = fac_atom.data();
        st.fac_exp = fac_exp.data();
        st.atoms = atoms.data();
        st.sels = sels.empty() ? nullptr : sels.data();
        st.mask_cells = mcells;
        st.nmask = nmask;
        st.mask_oracle = moracle;
        st.blocks = blocks.data();
        st.homes = homes.data();
    }
};
// The deg5 statement s as a kc2 statement on its device cells.
static void kc2_from_deg5(const ZkmlTvZcStatement& s, const uint64_t* dcells, uint64_t ncells, Kc2St& K) {
    K = Kc2St();
    for (uint32_t m = 0; m < s.nmono; m++) {
        if (m == 0 || s.mono_gate[m] != s.mono_gate[m - 1]) K.gate_mono.push_back(m);
        K.mono_fac.push_back((uint32_t)K.fac_atom.size());
        for (uint32_t f = 0; f < s.mono_npow[m]; f++) {
            K.fac_atom.push_back(s.mono_atom[m][f]);
            K.fac_exp.push_back(s.mono_exp[m][f]);
        }
        for (int c = 0; c < 3; c++) K.mono_coef.push_back(s.mono_coef[m][c]);
    }
    K.gate_mono.push_back(s.nmono);
    K.mono_fac.push_back((uint32_t)K.fac_atom.size());
    for (uint32_t a = 0; a < s.nf; a++) {
        ZkmlTvKc2Atom A;
        memset(&A, 0, sizeof A);
        A.base = dcells;
        A.offset = s.cols[a];
        A.ncells = ncells;
        A.oracle = s.oracle;
        A.log_size = (uint8_t)s.k;
        K.atoms.push_back(A);
        K.homes.push_back(s.homes[a]);
    }
    for (uint32_t j = 0; j < s.k; j++) K.blocks.push_back(s.blocks[j]);
    K.bind(s.k, s.plan, dcells, ncells, s.oracle);
}
// Compat (harness only): the deg5 statement frame tv/zc_stmt in place of
// tv/kc2_stmt, so the kc2 prover must give the Rust proof word for word.
static void kc2_compat(ZkmlTvKc2Plan* P, const ZcRun& R) {
    P->t_stmt = zc_tag("tv/zc_stmt");
    memcpy(P->stmt, R.stmt, R.stmt_len);
    P->stmt_len = R.stmt_len;
}

struct Kc2Dev {
    ZkmlTvZcTx* tx = nullptr;
    uint64_t* proof = nullptr;
    void* work = nullptr;
    size_t wb = 0;
    uint32_t words = 0;
    ZkmlTvKc2DevIO io;
};
static Kc2Dev kc2_dev_alloc(const ZkmlTvKc2Plan* P) {
    Kc2Dev d;
    d.wb = zkml_tv_kc2_zc_work_bytes(P);
    d.words = (uint32_t)zkml_tv_kc2_zc_proof_words(P);
    CU(cudaMalloc(&d.tx, sizeof(ZkmlTvZcTx)));
    CU(cudaMalloc(&d.proof, 8 * d.words));
    CU(cudaMalloc(&d.work, d.wb));
    d.io.tx = d.tx;
    d.io.proof = d.proof;
    d.io.work = d.work;
    d.io.work_bytes = d.wb;
    return d;
}
static void kc2_dev_free(Kc2Dev& d) {
    cudaFree(d.tx);
    cudaFree(d.proof);
    cudaFree(d.work);
}
static int kc2_dev_prove(const ZkmlTvKc2Plan* P, Kc2Dev& d, const HTx& t0, std::vector<uint64_t>& pf,
                         ZkmlTvZcTx& tx_out) {
    const ZkmlTvZcTx dt = to_dtx(t0);
    CU(cudaMemcpy(d.tx, &dt, sizeof dt, cudaMemcpyHostToDevice));
    CU(cudaMemset(d.proof, 0xA5, 8 * d.words));
    CU(cudaMemset(d.work, 0xA5, d.wb));
    const int rc = zkml_tv_kc2_zc_prove_dev(P, &d.io, 0);
    CU(cudaDeviceSynchronize());
    pf.assign(d.words, 0);
    CU(cudaMemcpy(pf.data(), d.proof, 8 * d.words, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(&tx_out, d.tx, sizeof tx_out, cudaMemcpyDeviceToHost));
    canary(d.work, d.wb, "kc2");
    return rc;
}
static std::string tx_hex(const ZkmlTvZcTx& tx) {
    uint8_t b[32];
    for (int i = 0; i < 32; i++) b[i] = (uint8_t)(tx.s[i >> 2] >> (8 * (i & 3)));
    return hx(b, 32);
}

static std::string g_all;  // proof digests of every case, in order (cross-box digest)

// 1 Rust row, both evaluators. Returns the kernel kind used (for the log).
static void run_ref(const Ref& c, bool san) {
    const char* fn = FORM[c.fi];
    ZkmlTvZcStatement s;
    ZcRun R;
    const int rc = form_stmt(c.fi, c.k, c.plan, s, R);
    if (c.nclose == -2) {
        CHECK(rc == ZC_ERR_PLAN, "refusal parity form=%s k=%d plan=%d rc=%d", fn, c.k, c.plan, rc);
        printf("CASE form=%s k=%d plan=%d REFUSED rc=%d (Rust refused)\n", fn, c.k, c.plan, rc);
        return;
    }
    CHECK(rc == 0, "statement form=%s k=%d plan=%d rc=%d", fn, c.k, c.plan, rc);
    if (rc) return;
    if (c.k == 10 && c.plan == 0 && c.brk < 0) {
        CHECK(hx(R.stmt, R.stmt_len) == STMT10[c.fi], "statement encode form=%s k=10", fn);
    }
    Cols cols = form_wit(c.fi, c.k, c.seed);
    if (c.brk >= 0) form_break(c.fi, cols, (size_t)c.brk);
    const std::vector<uint64_t> cells = form_cells(s, R, cols, c.seed ^ 0x6D61736BULL);
    const std::string root = cells_root(cells);
    CHECK(root == c.root, "oracle root form=%s k=%d plan=%d brk=%ld", fn, c.k, c.plan, c.brk);
    const HTx t0 = test_chain(c.root);
    DevCase d = dev_alloc(R, cells);
    std::vector<uint64_t> pf0;
    for (int kind = 0; kind < 2; kind++) {
        std::vector<uint64_t> pf;
        ZkmlTvZcTx tx;
        const int prc = dev_prove(d, s, t0, kind, R.proof_words, pf, tx);
        CHECK(prc == 0, "prove rc=%d", prc);
        const uint32_t used = kind == 1 ? (uint32_t)KIND_GEN : R.kind;
        const std::string pd = words_digest(pf.data(), pf.size());
        uint8_t txb[32];
        for (int i = 0; i < 32; i++) txb[i] = (uint8_t)(tx.s[i >> 2] >> (8 * (i & 3)));
        const std::string chain = hx(txb, 32);
        CHECK(pd == c.proof, "proof digest form=%s k=%d plan=%d brk=%ld kind=%d got %s", fn, c.k, c.plan, c.brk, kind,
              pd.c_str());
        CHECK(chain == c.chain, "chain digest form=%s k=%d plan=%d kind=%d", fn, c.k, c.plan, kind);
        CHECK((int)(pf.size() / 3) == c.wire, "wire count %zu vs %d", pf.size() / 3, c.wire);
        CHECK(ehx(ld3(&pf[0])) == c.mu, "mu_t form=%s k=%d", fn, c.k);
        if (kind == 0) pf0 = pf;
        else CHECK(pf == pf0, "canonical and generic proofs equal word for word form=%s k=%d", fn, c.k);
        const HOut o = h_verify(s, R, t0, pf);
        CHECK(o.ok, "kappa nonzero");
        CHECK(ehx(o.sigma) == c.sigma, "sigma form=%s k=%d plan=%d brk=%ld", fn, c.k, c.plan, c.brk);
        CHECK(memcmp(o.tx.s, txb, 32) == 0 && o.tx.idx == tx.idx, "device chain equals host verifier chain");
        const HClose cl = h_closings(s, R, cells, o, pf);
        CHECK(ehx(cl.resid) == c.resid, "residual form=%s k=%d brk=%ld", fn, c.k, c.brk);
        CHECK(cl.atoms_ok, "atom claims hold form=%s k=%d", fn, c.k);
        if (c.brk < 0) {
            CHECK(cl.sigma_ok && cl.held == c.nclose, "honest closings %d of %d form=%s k=%d", cl.held, c.nclose, fn,
                  c.k);
        } else {
            CHECK(!cl.sigma_ok && !e_is0(cl.resid), "broken witness refused at sigma form=%s k=%d", fn, c.k);
        }
        // eps C prod_j L1(r_j): the residual an honest prover leaves on a broken witness
        if (kind == 0 && (c.brk >= 0 || c.k <= 10)) {
            const E3 C = h_gate_sum(s, R, cells, o);
            E3 pred = e_mul(o.eps, C);
            for (uint32_t j = 0; j < R.k; j++) pred = e_mul(pred, h_l1(R.degs[j], o.r[j]));
            CHECK(e_eq(pred, cl.resid), "residual = eps C prod L1(r_j) form=%s k=%d brk=%ld", fn, c.k, c.brk);
            CHECK((c.brk >= 0) == !e_is0(C), "gate sum C %s form=%s k=%d", c.brk >= 0 ? "nonzero" : "zero", fn, c.k);
        }
        // host checker controls: a changed round value, mu_t or final is caught
        if (kind == 0 && c.brk < 0 && c.k == 10 && !san) {
            for (int w = 0; w < 3; w++) {
                std::vector<uint64_t> bad = pf;
                const uint32_t at = w == 0 ? R.poff[3] : (w == 1 ? 0u : R.proof_words - 3u);
                bad[at] = gl_add(bad[at], 1);
                const HOut ob = h_verify(s, R, t0, bad);
                const HClose cb = h_closings(s, R, cells, ob, bad);
                CHECK(!(cb.sigma_ok && cb.atoms_ok), "tampered %s caught form=%s",
                      w == 0 ? "round value" : (w == 1 ? "mu_t" : "final"), fn);
            }
        }
        printf("CASE form=%s k=%d plan=%d degs=%u..%u brk=%ld kind=%s proof=%s resid=%s closings=%d %s\n", fn, c.k,
               c.plan, R.degs[0], R.degs[R.k - 1], c.brk, used == KIND_GEN ? "gen" : FORM[used - 1], pd.c_str(),
               e_is0(cl.resid) ? "0" : "nonzero", cl.held, pd == c.proof ? "MATCH" : "DIFF");
        if (kind == 0) g_all += pd;
    }
    // kc2 on the same statement and cells under the deg5 frame: the Rust proof
    {
        Kc2St K;
        kc2_from_deg5(s, d.cells, d.ncells, K);
        ZkmlTvKc2Plan* P = nullptr;
        const int krc = zkml_tv_kc2_zc_plan_create(&K.st, &P);
        CHECK(krc == 0, "kc2 compat plan form=%s k=%d plan=%d rc=%d", fn, c.k, c.plan, krc);
        if (krc == 0) {
            bool degs_eq = P->proof_words == R.proof_words;
            for (uint32_t j = 0; j < R.k; j++) degs_eq = degs_eq && P->degs[j] == R.degs[j];
            CHECK(degs_eq, "kc2 compat round degrees equal deg5 form=%s k=%d plan=%d", fn, c.k, c.plan);
            kc2_compat(P, R);
            Kc2Dev kd = kc2_dev_alloc(P);
            std::vector<uint64_t> pf;
            ZkmlTvZcTx tx;
            CHECK(kc2_dev_prove(P, kd, t0, pf, tx) == 0, "kc2 compat prove");
            const std::string pd = words_digest(pf.data(), pf.size());
            CHECK(pd == c.proof, "kc2 compat proof digest form=%s k=%d plan=%d brk=%ld got %s", fn, c.k, c.plan,
                  c.brk, pd.c_str());
            CHECK(tx_hex(tx) == c.chain, "kc2 compat chain digest form=%s k=%d plan=%d", fn, c.k, c.plan);
            printf("KC2COMPAT form=%s k=%d plan=%d brk=%ld proof=%s %s\n", fn, c.k, c.plan, c.brk, pd.c_str(),
                   pd == c.proof && tx_hex(tx) == c.chain ? "MATCH" : "DIFF");
            kc2_dev_free(kd);
            zkml_tv_kc2_zc_plan_destroy(P);
        }
    }
    dev_free(d);
}

// +1 on atom 0 (abcde, rne): no Rust row; the closing identity must refuse.
static void run_plus1(int fi, int k) {
    ZkmlTvZcStatement s;
    ZcRun R;
    CHECK(form_stmt(fi, k, 0, s, R) == 0, "plus1 statement");
    const uint64_t seed = 0x2C00 + (uint64_t)(fi * 100 + k * 10);
    Cols cols = form_wit(fi, k, seed);
    // +1 on an atom where it always breaks the gate: s at a row with s = 1
    // (bit), e (abcde: a b c d - e), d (rne: the linear term a b + c - d).
    const uint32_t atom = fi == 0 ? 0u : 4u;
    size_t row = (size_t)((0x9E37ULL * (uint64_t)(k + fi + 7)) % (1ULL << k));
    if (fi == 0)
        while (cols[0][row] != 1) row = (row + 1) & ((1ULL << k) - 1);
    cols[atom][row] = gl_add(cols[atom][row], 1);
    const std::vector<uint64_t> cells = form_cells(s, R, cols, seed ^ 0x6D61736BULL);
    const HTx t0 = test_chain(cells_root(cells));
    DevCase d = dev_alloc(R, cells);
    std::vector<uint64_t> pf;
    ZkmlTvZcTx tx;
    CHECK(dev_prove(d, s, t0, 0, R.proof_words, pf, tx) == 0, "plus1 prove");
    const HOut o = h_verify(s, R, t0, pf);
    const HClose cl = h_closings(s, R, cells, o, pf);
    const E3 C = h_gate_sum(s, R, cells, o);
    E3 pred = e_mul(o.eps, C);
    for (uint32_t j = 0; j < R.k; j++) pred = e_mul(pred, h_l1(R.degs[j], o.r[j]));
    CHECK(!cl.sigma_ok && !e_is0(C) && e_eq(pred, cl.resid) && cl.atoms_ok, "plus1 refused form=%s k=%d", FORM[fi], k);
    printf("NEG form=%s k=%d row=%zu atom%u+1 resid=%s pred_match=%d refused=%d\n", FORM[fi], k, row, atom,
           ehx(cl.resid).c_str(), (int)e_eq(pred, cl.resid), (int)!cl.sigma_ok);
    dev_free(d);
}

// ---- kc2 cases: atoms on several oracles (columns, top slices, scalars),
// interval and table selectors; masks packed from mbase on moracle as
// deg5_zc.rs pack_masks and drawn in ZcMasks::from_fn order ----
struct HSel {
    uint32_t kind = 3, comp = 0;
    uint64_t lo = 0, hi = 0;
    std::vector<uint64_t> vals;  // table: 3 canonical words per row
};
struct Kc2Case {
    uint32_t k = 0, nf = 0, plan = 0;
    std::vector<std::vector<uint64_t>> col;  // atom a: its 2^m cells
    std::vector<uint32_t> orc, lg, mround;
    std::vector<uint64_t> off;
    std::vector<HSel> sel;
    uint32_t moracle = 14;
    uint64_t mbase = 0;
    std::vector<uint32_t> oid;               // oracles in first-use order
    std::vector<std::vector<uint64_t>> hor;  // host image of each oracle
    std::vector<uint64_t*> dor, dval;
    size_t mi = 0;  // the mask oracle in oid
    Kc2St K;
    ZkmlTvKc2Plan* P = nullptr;
    uint32_t dep0 = 0;
};
static uint32_t kc2_atom(Kc2Case& C, uint32_t o, uint64_t off, uint32_t m, std::vector<uint64_t> cells) {
    C.orc.push_back(o);
    C.off.push_back(off);
    C.lg.push_back(m);
    C.col.push_back(std::move(cells));
    return C.nf++;
}
static uint32_t kc2_iv(Kc2Case& C, uint64_t lo, uint64_t hi, bool comp) {
    HSel L;
    L.lo = lo;
    L.hi = hi;
    L.comp = comp ? 1u : 0u;
    C.sel.push_back(L);
    return (uint32_t)C.sel.size() - 1u;
}
static uint32_t kc2_tab(Kc2Case& C, const std::vector<uint64_t>& v) {
    HSel L;
    L.kind = 2;
    L.vals.assign(3 * v.size(), 0);
    for (size_t x = 0; x < v.size(); x++) L.vals[3 * x] = v[x];
    C.sel.push_back(L);
    return (uint32_t)C.sel.size() - 1u;
}
static size_t kc2_oix(Kc2Case& C, uint32_t o) {
    for (size_t i = 0; i < C.oid.size(); i++)
        if (C.oid[i] == o) return i;
    C.oid.push_back(o);
    C.hor.emplace_back();
    return C.oid.size() - 1;
}
// Round degrees and plan word as plan_create picks them (Auto: Last, else Staggered).
static int h_kc2_degs(const Kc2Case& C, uint32_t* degs, uint32_t& pl) {
    std::vector<uint32_t> t(C.nf);
    auto tryp = [&](uint32_t p) -> int {
        if (p == 2u && C.nf > C.k) return ZC_ERR_PLAN;
        for (uint32_t a = 0; a < C.nf; a++) t[a] = p == 1u ? C.k - 1u : (p == 2u ? C.k - 1u - a : C.mround[a]);
        pl = p;
        return kc2_degs(C.K.st, t.data(), degs);
    };
    int rc = C.plan == 0u ? tryp(1u) : tryp(C.plan);
    if (rc && C.plan == 0u) rc = tryp(2u);
    return rc;
}
static void kc2_masks(Kc2Case& C, const std::function<uint64_t()>& draw) {
    std::vector<uint64_t>& m = C.hor[C.mi];
    for (uint32_t j = 0; j < C.k; j++) {
        const uint32_t d = C.P->degs[j], nc = zc_block_cells(d), w = 1u << C.P->ne[j];
        for (uint32_t i = 0; i < nc; i++) m[C.K.blocks[j] + i] = (i % w) <= d ? draw() : 0;
    }
    for (uint32_t a = 0; a < C.nf; a++)
        for (int i = 0; i < 4; i++) m[C.K.homes[a] + i] = draw();
    CU(cudaMemcpy(C.dor[C.mi], m.data(), 8 * m.size(), cudaMemcpyHostToDevice));
}
// Layout, device copies, the plan, then the mask cells by its round degrees.
static int kc2_case_up(Kc2Case& C, const std::function<uint64_t()>& draw) {
    Kc2St& K = C.K;
    K.atoms.clear();
    K.sels.clear();
    K.blocks.clear();
    K.homes.clear();
    K.bind(C.k, C.plan, nullptr, 0, C.moracle);
    uint32_t degs[KMAX], pl = 0;
    const int drc = h_kc2_degs(C, degs, pl);
    if (drc) return drc;
    uint64_t cur = C.mbase;
    for (uint32_t j = 0; j < C.k; j++) {
        const uint64_t nb = zc_block_cells(degs[j]), at = (cur + nb - 1) / nb * nb;
        K.blocks.push_back(at);
        cur = at + nb;
    }
    const uint64_t h0 = (cur + 3) / 4 * 4;
    for (uint32_t a = 0; a < C.nf; a++) K.homes.push_back(h0 + 4ULL * a);
    C.oid.clear();
    C.hor.clear();
    std::vector<size_t> ai(C.nf);
    for (uint32_t a = 0; a < C.nf; a++) ai[a] = kc2_oix(C, C.orc[a]);
    C.mi = kc2_oix(C, C.moracle);
    std::vector<uint64_t> sz(C.oid.size(), 0);
    for (uint32_t a = 0; a < C.nf; a++) sz[ai[a]] = std::max<uint64_t>(sz[ai[a]], C.off[a] + (1ULL << C.lg[a]));
    sz[C.mi] = std::max<uint64_t>(sz[C.mi], h0 + 4ULL * C.nf);
    for (size_t i = 0; i < sz.size(); i++) C.hor[i].assign(sz[i], 0);
    for (uint32_t a = 0; a < C.nf; a++) std::copy(C.col[a].begin(), C.col[a].end(), C.hor[ai[a]].begin() + C.off[a]);
    C.dor.assign(sz.size(), nullptr);
    for (size_t i = 0; i < sz.size(); i++) {
        CU(cudaMalloc(&C.dor[i], 8 * sz[i]));
        CU(cudaMemcpy(C.dor[i], C.hor[i].data(), 8 * sz[i], cudaMemcpyHostToDevice));
    }
    for (uint32_t a = 0; a < C.nf; a++) {
        ZkmlTvKc2Atom A;
        memset(&A, 0, sizeof A);
        A.base = C.dor[ai[a]];
        A.offset = C.off[a];
        A.ncells = sz[ai[a]];
        A.oracle = C.orc[a];
        A.log_size = (uint8_t)C.lg[a];
        K.atoms.push_back(A);
    }
    C.dval.assign(C.sel.size(), nullptr);
    for (size_t q = 0; q < C.sel.size(); q++) {
        const HSel& L = C.sel[q];
        ZkmlTvKc2Sel S;
        memset(&S, 0, sizeof S);
        S.kind = L.kind;
        S.complement = L.comp;
        S.lo = L.lo;
        S.hi = L.hi;
        if (!L.vals.empty()) {
            CU(cudaMalloc(&C.dval[q], 8 * L.vals.size()));
            CU(cudaMemcpy(C.dval[q], L.vals.data(), 8 * L.vals.size(), cudaMemcpyHostToDevice));
            S.vals = C.dval[q];
        }
        K.sels.push_back(S);
    }
    K.bind(C.k, C.plan, C.dor[C.mi], sz[C.mi], C.moracle);
    K.st.mask_round = C.mround.empty() ? nullptr : C.mround.data();
    const int rc = zkml_tv_kc2_zc_plan_create(&K.st, &C.P);
    if (rc) return rc;
    bool same = C.P->plan == pl;
    for (uint32_t j = 0; j < C.k; j++) same = same && C.P->degs[j] == degs[j];
    CHECK(same, "kc2 host round degrees equal plan_create k=%u", C.k);
    kc2_masks(C, draw);
    return 0;
}
static void kc2_case_free(Kc2Case& C) {
    zkml_tv_kc2_zc_plan_destroy(C.P);
    C.P = nullptr;
    for (uint64_t* p : C.dor) cudaFree(p);
    for (uint64_t* p : C.dval) cudaFree(p);
    C.dor.clear();
    C.dval.clear();
}
static void kc2_cell(Kc2Case& C, uint32_t a, uint64_t x, uint64_t v) {
    const size_t i = kc2_oix(C, C.orc[a]);
    C.col[a][x] = v;
    C.hor[i][C.off[a] + x] = v;
    CU(cudaMemcpy(C.dor[i] + C.off[a] + x, &v, 8, cudaMemcpyHostToDevice));
}

// ---- kc2 native shapes: ng batched RNE-shaped groups over many atoms ----
// Group i: s (1 - s); pi_1 [i % 7 = 0] (a b + c - d) or (a b + K c - d) for
// i % 5 = 0; pi_0 [i % 3 = 0] (h e - h^2 e). Atoms: nfree free columns
// (oracle 11), nbit bits and ng deps (oracle 12), 4 scalars (oracle 13);
// masks on oracle 14; pi_0 the interval [0, n - n/64), pi_1 the table
// (x mod 4 != 3) (x mod 7 + 1), on whose zeros d is random. Plan 3: atom a
// masked on round k - 1 - (a mod k).
static uint64_t kc2_pi(int s, uint64_t x, uint64_t n) {
    return s == 0 ? (x < n - n / 64 ? 1u : 0u) : ((x & 3u) != 3u ? x % 7u + 1u : 0u);
}
static void kc2_gen(Kc2Case& C, uint32_t k, uint32_t ng, uint32_t nfree, uint32_t nbit, uint64_t seed) {
    const uint64_t n = 1ULL << k;
    const uint32_t ncon = 4, nf = nfree + nbit + ng + ncon;
    C.k = k;
    C.plan = 3;
    auto Fa = [&](uint32_t i) { return i % nfree; };
    auto Ba = [&](uint32_t i) { return nfree + i % nbit; };
    auto Da = [&](uint32_t i) { return nfree + nbit + i; };
    auto Ka = [&](uint32_t i) { return nfree + nbit + ng + i % ncon; };
    C.dep0 = Da(0);
    const uint32_t s0 = kc2_iv(C, 0, n - n / 64, false);
    std::vector<uint64_t> p1(n);
    for (uint64_t x = 0; x < n; x++) p1[x] = kc2_pi(1, x, n);
    const uint32_t s1 = kc2_tab(C, p1);
    Kc2St& K = C.K;
    for (uint32_t i = 0; i < ng; i++) {
        const uint32_t s = Ba(i), h = Ba(i + nbit / 2), a = Fa(i), b = Fa(i + 1), c = Fa(i + 2), d = Da(i);
        uint32_t u = 3, e = Fa(i + u);
        while (i % 3 == 0 && e % k == h % k) e = Fa(i + ++u);  // h, e masked on different rounds
        K.gate(KC2_NONE);
        K.mono(1, {{s, 1}});
        K.mono(P - 1, {{s, 2}});
        K.gate(i % 7 == 0 ? s1 : KC2_NONE);
        K.mono(1, {{a, 1}, {b, 1}});
        if (i % 5 == 0) K.mono(1, {{Ka(i), 1}, {c, 1}});
        else K.mono(1, {{c, 1}});
        K.mono(P - 1, {{d, 1}});
        K.gate(i % 3 == 0 ? s0 : KC2_NONE);
        K.mono(1, {{h, 1}, {e, 1}});
        K.mono(P - 1, {{h, 2}, {e, 1}});
    }
    K.done();
    C.nf = nf;
    C.col.assign(nf, {});
    C.orc.assign(nf, 0);
    C.off.assign(nf, 0);
    C.lg.assign(nf, k);
    C.mround.assign(nf, 0);
    for (uint32_t a = 0; a < nf; a++) C.mround[a] = k - 1u - a % k;
    uint64_t st = seed;
    for (uint32_t a = 0; a < nfree; a++) {
        C.col[a].resize(n);
        for (auto& v : C.col[a]) v = sm_f(st);
        C.orc[a] = 11;
        C.off[a] = (uint64_t)a * n;
    }
    for (uint32_t q = 0; q < nbit; q++) {
        const uint32_t a = nfree + q;
        C.col[a].resize(n);
        for (auto& v : C.col[a]) v = sm64(st) & 1u;
        C.orc[a] = 12;
        C.off[a] = (uint64_t)q * n;
    }
    for (uint32_t q = 0; q < ncon; q++) {
        const uint32_t a = nfree + nbit + ng + q;
        C.col[a].assign(1, sm_f(st));
        C.orc[a] = 13;
        C.off[a] = q;
        C.lg[a] = 0;
    }
    for (uint32_t i = 0; i < ng; i++) {
        const uint32_t d = Da(i);
        C.col[d].resize(n);
        C.orc[d] = 12;
        C.off[d] = (uint64_t)(nbit + i) * n;
        const auto &A = C.col[Fa(i)], &B = C.col[Fa(i + 1)], &Cc = C.col[Fa(i + 2)];
        const uint64_t kc = C.col[Ka(i)][0];
        for (uint64_t x = 0; x < n; x++) {
            const uint64_t lin = i % 5 == 0 ? gl_mul(kc, Cc[x]) : Cc[x];
            C.col[d][x] = (i % 7 == 0 && p1[x] == 0) ? sm_f(st) : gl_add(gl_mul(A[x], B[x]), lin);
        }
    }
    C.moracle = 14;
    C.mbase = 0;
}
// Host kc2 verifier (deg5_zc.rs verify_deg5_zc under the kc2 binding):
// transcript, rounds, kappa, sigma = expected - eps sum_g alpha^g W_g(r) G_g(A)
// with W_g(r) = eq(tau, r) or the selector weight.
struct HKOut {
    std::vector<E3> tau, r, kap, fin;
    E3 alpha, eps, sigma;
    HTx tx;
    bool ok;
};
// sum over rows x < n of prod_i (x_i ? tau_i r_i : (1 - tau_i)(1 - r_i)), row
// bit i read on round i (deg5_zc.rs prefix_weight)
static E3 h_prefix(const std::vector<E3>& tau, const std::vector<E3>& r, uint64_t n) {
    const uint32_t k = (uint32_t)tau.size();
    std::vector<E3> e0(k), e1(k), low(k + 1);
    low[0] = e_one();
    for (uint32_t i = 0; i < k; i++) {
        e0[i] = e_mul(e_sub(e_one(), tau[i]), e_sub(e_one(), r[i]));
        e1[i] = e_mul(tau[i], r[i]);
        low[i + 1] = e_mul(low[i], e_add(e0[i], e1[i]));
    }
    if (n >> k) return low[k];
    E3 acc = e_zero(), hi = e_one();
    for (uint32_t q = 0; q < k; q++) {
        const uint32_t j = k - 1u - q;
        if ((n >> j) & 1u) {
            acc = e_add(acc, e_mul(hi, e_mul(e0[j], low[j])));
            hi = e_mul(hi, e1[j]);
        } else {
            hi = e_mul(hi, e0[j]);
        }
    }
    return acc;
}
// W_s(r): prefix(hi) - prefix(lo), eq(tau, r) minus that for a complement;
// a table: sum_x sel(x) eq(tau, x) eq(x, r)
static E3 h_wsel(const HSel& L, const std::vector<E3>& tau, const std::vector<E3>& r, E3 eqv) {
    if (L.kind == 3u) {
        const E3 w = e_sub(h_prefix(tau, r, L.hi), h_prefix(tau, r, L.lo));
        return L.comp ? e_sub(eqv, w) : w;
    }
    std::vector<E3> t(1, e_one());
    for (size_t i = 0; i < tau.size(); i++) {
        const E3 e0 = e_mul(e_sub(e_one(), tau[i]), e_sub(e_one(), r[i])), e1 = e_mul(tau[i], r[i]);
        const size_t h = t.size();
        t.resize(2 * h);
        for (size_t x = 0; x < h; x++) {
            t[x + h] = e_mul(t[x], e1);
            t[x] = e_mul(t[x], e0);
        }
    }
    E3 acc = e_zero();
    for (size_t x = 0; x < t.size(); x++)
        acc = e_add(acc, e_mul(t[x], e3(L.vals[3 * x], L.vals[3 * x + 1], L.vals[3 * x + 2])));
    return acc;
}
static HKOut h_kc2_verify(const Kc2Case& C, HTx t, const std::vector<uint64_t>& pf) {
    const ZkmlTvKc2Plan& Pl = *C.P;
    const Kc2St& K = C.K;
    HKOut o;
    o.ok = true;
    const uint32_t k = Pl.k, nf = Pl.nf;
    const std::string tag((const char*)Pl.t_stmt.b, Pl.t_stmt.n);
    htx_absorb(t, tag.c_str(), Pl.stmt, Pl.stmt_len);
    o.tau.resize(k);
    o.r.resize(k);
    for (uint32_t i = 0; i < k; i++) o.tau[i] = htx_ch(t, "tv/zc_tau");
    o.alpha = htx_ch(t, "tv/zc_alpha");
    const E3 mu = ld3(&pf[0]);
    htx_absorb_e(t, "msc/mu_t", &mu, 1);
    o.eps = htx_ch(t, "msc/eps");
    E3 expected = mu;
    for (uint32_t j = 0; j < k; j++) {
        const uint32_t d = Pl.degs[j];
        std::vector<E3> msg(d), ev(d + 1);
        for (uint32_t q = 0; q < d; q++) msg[q] = ld3(&pf[Pl.poff[j] + 3 * q]);
        ev[0] = msg[0];
        ev[1] = e_sub(expected, msg[0]);
        for (uint32_t q = 1; q < d; q++) ev[q + 1] = msg[q];
        htx_absorb_e(t, "sc/round", msg.data(), d);
        o.r[j] = htx_ch(t, "sc/ch");
        expected = h_interp(ev.data(), (int)d + 1, o.r[j]);
    }
    o.kap.resize(nf);
    o.fin.resize(nf);
    const uint32_t fo = Pl.proof_words - 3 * nf;
    for (uint32_t a = 0; a < nf; a++) {
        const E3 rt = o.r[Pl.t_of[a]];
        o.kap[a] = e_mul(rt, e_sub(e_one(), rt));
        if (e_is0(o.kap[a])) o.ok = false;
        o.fin[a] = ld3(&pf[fo + 3 * a]);
    }
    E3 eqv = e_one();
    for (uint32_t i = 0; i < k; i++)
        eqv = e_mul(eqv, e_add(e_mul(o.tau[i], o.r[i]), e_mul(e_sub(e_one(), o.tau[i]), e_sub(e_one(), o.r[i]))));
    std::vector<E3> wq(C.sel.size());
    par_for((uint32_t)C.sel.size(), [&](uint32_t q) { wq[q] = h_wsel(C.sel[q], o.tau, o.r, eqv); });
    E3 pv = e_zero(), ag = e_one();
    for (uint32_t g = 0; g < Pl.ng; g++) {
        E3 gv = e_zero();
        for (uint32_t m = K.gate_mono[g]; m < K.gate_mono[g + 1]; m++) {
            E3 t = ld3(&K.mono_coef[3 * m]);
            for (uint32_t f = K.mono_fac[m]; f < K.mono_fac[m + 1]; f++)
                for (uint32_t u = 0; u < K.fac_exp[f]; u++) t = e_mul(t, o.fin[K.fac_atom[f]]);
            gv = e_add(gv, t);
        }
        const uint32_t q = K.gate_sel.empty() ? KC2_NONE : K.gate_sel[g];
        pv = e_add(pv, e_mul(ag, e_mul(q == KC2_NONE ? eqv : wq[q], gv)));
        ag = e_mul(ag, o.alpha);
    }
    o.sigma = e_sub(expected, e_mul(o.eps, pv));
    htx_absorb_e(t, "sc/finals", o.fin.data(), nf);
    o.tx = t;
    return o;
}
static HTx kc2_chain(const Kc2Case& C, uint64_t seed) {
    std::vector<uint8_t> b;
    put_u64(b, C.k);
    put_u64(b, C.nf);
    put_u64(b, seed);
    uint8_t o[32];
    hb3_hash(b.data(), b.size(), o);
    return test_chain(hx(o, 32));
}

struct HKClose {
    E3 opened, resid;
    bool sigma_ok, atoms_ok;
    uint32_t held;
};
// Closings on the opened cells: sigma against the round blocks, atom a (2^m
// cells) at the top m coordinates of r.
static HKClose h_kc2_closings(const Kc2Case& C, const HKOut& o) {
    HKClose c;
    const std::vector<uint64_t>& mc = C.hor[C.mi];
    c.opened = e_zero();
    for (uint32_t j = 0; j < C.k; j++) c.opened = e_add(c.opened, zc_block_eval(&mc[C.K.blocks[j]], C.P->ne[j], o.r[j]));
    c.resid = e_sub(c.opened, o.sigma);
    c.sigma_ok = e_is0(c.resid);
    std::vector<uint8_t> ok(C.nf, 0);
    par_for(C.nf, [&](uint32_t a) {
        const uint64_t* h = &mc[C.K.homes[a]];
        const E3 m = e3(gl_add(h[0], gl_mul(h[3], 7)), h[1], h[2]);
        const uint32_t lg = C.lg[a];
        const E3 f = lg == 0u ? e_base(C.col[a][0]) : h_mle(C.col[a].data(), lg, o.r.data() + (C.k - lg));
        ok[a] = e_eq(e_add(f, e_mul(o.kap[a], m)), o.fin[a]);
    });
    c.held = c.sigma_ok ? 1u : 0u;
    c.atoms_ok = true;
    for (uint32_t a = 0; a < C.nf; a++) {
        c.held += ok[a];
        c.atoms_ok = c.atoms_ok && ok[a];
    }
    return c;
}
// C = sum_x eq(tau, x) sum_g alpha^g sel_g(x) G_g(F(x)) on the host witness,
// atom a reading cell x >> (k - m_a).
static E3 h_kc2_gate_sum(const Kc2Case& C, const HKOut& o) {
    const uint64_t n = 1ULL << C.k;
    std::vector<E3> eq(1, e_one());
    for (uint32_t i = 0; i < C.k; i++) {
        const size_t h = eq.size();
        eq.resize(2 * h);
        for (size_t x = 0; x < h; x++) {
            const E3 v = e_mul(eq[x], o.tau[i]);
            eq[x + h] = v;
            eq[x] = e_sub(eq[x], v);
        }
    }
    std::vector<E3> ap(C.P->ng);
    ap[0] = e_one();
    for (uint32_t g = 1; g < C.P->ng; g++) ap[g] = e_mul(ap[g - 1], o.alpha);
    const uint32_t nch = n < 256u ? (uint32_t)n : 256u;
    std::vector<E3> part(nch, e_zero());
    const Kc2St& K = C.K;
    par_for(nch, [&](uint32_t t) {
        E3 acc = e_zero();
        for (uint64_t x = t * (n / nch); x < (t + 1) * (n / nch); x++) {
            E3 in = e_zero();
            for (uint32_t g = 0; g < C.P->ng; g++) {
                E3 gv = e_zero();
                for (uint32_t m = K.gate_mono[g]; m < K.gate_mono[g + 1]; m++) {
                    uint64_t pr = 1;
                    for (uint32_t f = K.mono_fac[m]; f < K.mono_fac[m + 1]; f++) {
                        const uint32_t a = K.fac_atom[f];
                        const uint64_t v = C.col[a][x >> (C.k - C.lg[a])];
                        for (uint32_t u = 0; u < K.fac_exp[f]; u++) pr = gl_mul(pr, v);
                    }
                    gv = e_add(gv, e_mulb(ld3(&K.mono_coef[3 * m]), pr));
                }
                const uint32_t q = K.gate_sel.empty() ? KC2_NONE : K.gate_sel[g];
                if (q != KC2_NONE) {
                    const HSel& L = C.sel[q];
                    if (L.kind == 3u) gv = ((x >= L.lo && x < L.hi) != (L.comp != 0u)) ? gv : e_zero();
                    else gv = e_mul(gv, e3(L.vals[3 * x], L.vals[3 * x + 1], L.vals[3 * x + 2]));
                }
                in = e_add(in, e_mul(ap[g], gv));
            }
            acc = e_add(acc, e_mul(eq[x], in));
        }
        part[t] = acc;
    });
    E3 s = e_zero();
    for (const E3& v : part) s = e_add(s, v);
    return s;
}

// 1 native case: device proof, host verifier, closings, gate sum (gsum),
// determinism; neg: +1 on d of group 0 where pi_1 != 0 (refused) and where
// pi_1 = 0 (the selector holds it).
// +1 on cell x of atom a, proved and checked on the host: refused (sigma
// open, resid = eps C prod L1(r_j), C != 0) or, with held, kept by a row no
// selected gate reads (C = 0, sigma closes).
static bool kc2_tamper(Kc2Case& C, Kc2Dev& d, const HTx& t0, uint32_t a, uint64_t x, bool held, const char* what) {
    const uint64_t v0 = C.col[a][x];
    kc2_cell(C, a, x, gl_add(v0, 1));
    std::vector<uint64_t> pb;
    ZkmlTvZcTx tb;
    CHECK(kc2_dev_prove(C.P, d, t0, pb, tb) == 0, "kc2 tamper prove %s", what);
    const HKOut ob = h_kc2_verify(C, t0, pb);
    const HKClose cb = h_kc2_closings(C, ob);
    const E3 gb = h_kc2_gate_sum(C, ob);
    E3 pred = e_mul(ob.eps, gb);
    for (uint32_t j = 0; j < C.k; j++) pred = e_mul(pred, h_l1(C.P->degs[j], ob.r[j]));
    const bool ok = held ? (cb.sigma_ok && e_is0(gb) && cb.atoms_ok)
                         : (!cb.sigma_ok && !e_is0(gb) && e_eq(pred, cb.resid) && cb.atoms_ok);
    CHECK(ok, "kc2 %s k=%u atom=%u cell=%llu %s", what, C.k, a, (unsigned long long)x, held ? "held" : "refused");
    printf("KC2NEG %s k=%u atom%u[%llu]+1 resid=%s pred_match=%d %s\n", what, C.k, a, (unsigned long long)x,
           ehx(cb.resid).c_str(), (int)e_eq(pred, cb.resid),
           held ? (cb.sigma_ok ? "held(no selected gate)" : "REFUSED") : (cb.sigma_ok ? "ACCEPTED" : "refused"));
    kc2_cell(C, a, x, v0);
    return ok;
}

static void run_kc2(uint32_t k, uint32_t ng, uint32_t nfree, uint32_t nbit, uint64_t seed, bool gsum, bool neg) {
    Kc2Case C;
    kc2_gen(C, k, ng, nfree, nbit, seed);
    uint64_t ms = seed ^ 0x6D61736BULL;
    const int urc = kc2_case_up(C, [&]() { return sm_f(ms); });
    CHECK(urc == 0, "kc2 plan k=%u nf=%u rc=%d", k, C.nf, urc);
    if (urc) {
        kc2_case_free(C);
        return;
    }
    const HTx t0 = kc2_chain(C, seed);
    Kc2Dev d = kc2_dev_alloc(C.P);
    std::vector<uint64_t> pf, pf2;
    ZkmlTvZcTx tx, tx2;
    CHECK(kc2_dev_prove(C.P, d, t0, pf, tx) == 0, "kc2 prove k=%u", k);
    const HKOut o = h_kc2_verify(C, t0, pf);
    const HKClose cl = h_kc2_closings(C, o);
    CHECK(o.ok, "kc2 kappa nonzero k=%u", k);
    CHECK(tx_hex(tx) == hx(o.tx.s, 32) && o.tx.idx == tx.idx, "kc2 device chain equals host verifier chain k=%u", k);
    CHECK(cl.sigma_ok && cl.atoms_ok && cl.held == C.nf + 1u, "kc2 honest closings %u of %u k=%u", cl.held,
          C.nf + 1u, k);
    E3 gs = e_zero();
    if (gsum) {
        gs = h_kc2_gate_sum(C, o);
        CHECK(e_is0(gs), "kc2 gate sum C = 0 k=%u", k);
    }
    CHECK(kc2_dev_prove(C.P, d, t0, pf2, tx2) == 0 && pf2 == pf && tx_hex(tx2) == tx_hex(tx),
          "kc2 proof deterministic k=%u", k);
    const std::string pd = words_digest(pf.data(), pf.size());
    uint32_t dmin = 99, dmax = 0;
    for (uint32_t j = 0; j < k; j++) {
        dmin = std::min(dmin, C.P->degs[j]);
        dmax = std::max(dmax, C.P->degs[j]);
    }
    printf("KC2 k=%u rows=%llu nf=%u ngates=%u nmono=%u nfac=%u nsel=%u oracles=%zu plan=%u degs=%u..%u words=%u "
           "work_MiB_M=%.2f proof=%s chain=%s closings=%u/%u gsum=%s\n",
           k, (unsigned long long)(1ULL << k), C.nf, C.P->ng, C.P->nm, C.P->nfac, C.P->ns, C.oid.size(), C.P->plan,
           dmin, dmax, C.P->proof_words, d.wb / 1048576.0, pd.c_str(), tx_hex(tx).c_str(), cl.held, C.nf + 1u,
           gsum ? (e_is0(gs) ? "0" : "nonzero") : "skipped");
    g_all += pd;
    if (neg) {
        const uint64_t n = 1ULL << k;
        uint64_t x0 = (0x9E37ULL * (k + 3)) % n, x1 = x0;
        while (kc2_pi(1, x0, n) == 0) x0 = (x0 + 1) % n;
        while (kc2_pi(1, x1, n) != 0) x1 = (x1 + 1) % n;
        kc2_tamper(C, d, t0, C.dep0, x0, false, "d0 on a table row");
        kc2_tamper(C, d, t0, C.dep0, x1, true, "d0 on a table zero");
    }
    kc2_dev_free(d);
    kc2_case_free(C);
}

// ---- Rust parity: the kc2_x rows of the tv_deg5_zc_ref crate (deg5_zc.rs
// under the kc2 binding): frame, proof digest, chain, wire count and the
// closings. kind 0: the pinned kc2_statement; 1: tile_run (column x, top
// slice s of m bits, y = s x); 2: x, s, y = s x, bits b, scalar c on oracles
// 2, 3, 5 with y - s x on [lo, hi), b bit off [lo, hi) and on a table,
// c b (1 - b), y - s x on [0, hi2), with deg4 also c x b (1 - b). ----
static const char* KC2_FRAME_PIN =
    "54564b32435a7631060000000000000004000000000000000400000000000000"
    "0800000000000000030000000000000001000000000000003f3c4c65b792c429"
    "52a8a1ea59964cf31ffbd4bf2bd887f51b8f80ddb8d87428";
struct KxRef {
    const char* name;
    uint32_t kind, k, m, deg4, moracle;
    uint64_t mbase, seed;
    const char *dig, *proof, *chain;  // dig: the frame's statement digest
    uint32_t hdr[5], wire, close;     // hdr: nf, ngates, nmono, nsel, plan
};
static const KxRef KX[] = {
    {"kat", 0, 6, 2, 0, 1, 0, 0x4B433253, "3f3c4c65b792c42952a8a1ea59964cf31ffbd4bf2bd887f51b8f80ddb8d87428",
     "389348174db41ad0aa97f22cdd84cb3bbc9dff88569576d601dd967626ab6070",
     "4075b29b1fc52d653dd853f12bc90c1b5c267864b85774ef9094db3566c96e48", {4, 4, 8, 3, 1}, 25, 5},
    {"tile_m0", 1, 6, 0, 0, 1, 0, 0, "e1a32ead50f1bffc29d4d37cee056d23c9b5d6d7b382ceff01db26d5f1e4124e",
     "0cd828bdd892d89e6ba9c2b151c63f80da78d7c72c806ca44d6a73909ecbed57",
     "fa97abceec55c233a2b4402af2000e6f4e6aa928571a364b16377605d1415110", {3, 1, 2, 0, 1}, 24, 4},
    {"tile_m1", 1, 6, 1, 0, 1, 0, 0, "0f5321e08d6bb52ebfc3631c5f1805bf62b035d344c3cd472111025c71b429ba",
     "bd590a75f7af53b9ee38d793f7875ff5b7bd9a8a9c415119151d79f7e2bf077a",
     "1fce155390645fb3920211059a4718b650c4463590440b745b831ced03dba1eb", {3, 1, 2, 0, 1}, 24, 4},
    {"tile_m3", 1, 6, 3, 0, 1, 0, 0, "f5b93e3b277d2ea21931e15b3a29c728e1e61397f66e953c4bcd322ddef04cb5",
     "4037e47d5ea959d6c69145db68492f3b1395a027cf7a4743dbf8e199fc5621e8",
     "f2bf16b1327f71b2a474e310a5c981108c1418886b84d7da5981e400bafcc80f", {3, 1, 2, 0, 1}, 24, 4},
    {"tile_m5", 1, 6, 5, 0, 1, 0, 0, "4475f7a341fb29bb2726b1504d1f95f09560854bfae2c75fffce54a0483e7f88",
     "9994c4683b8a9a9bf66b72e58d7857a3078cc5e8708e6e0bdc3ef48cc0ae64a1",
     "0a28e59f7729538da7e0ce35f2a89bbf458a4400834ea21318433f1268ebebfb", {3, 1, 2, 0, 1}, 24, 4},
    {"tile_m6", 1, 6, 6, 0, 1, 0, 0, "de80f5aa17ca3dae852f0da222df0f5ef3b867c89d13fc63aa98c0c3a9b851bd",
     "e83915b36cb1643aa1a7b9f3447c5cec993cc408eee90ababcbb9fab602626f0",
     "814b4b3b422cc6ab19d97ac4decf23b07a6ad62a573e4fe1a57cdf442eda487f", {3, 1, 2, 0, 1}, 24, 4},
    {"tile_m0", 1, 8, 0, 0, 1, 0, 0, "e0956e6f1e2807adce4fc5336c7fc2cb7d4884dec7347b4ec7bf9a22df917432",
     "3ef4eafd4f24b50682a965b15aea8f6397f2401a1c70c8877912824194bf8b37",
     "696b5861182b2d8649358fcad307f6451ca8cacfb3e3fc43a600b8ba9be09aea", {3, 1, 2, 0, 1}, 30, 4},
    {"tile_m1", 1, 8, 1, 0, 1, 0, 0, "e6418214980969a8d2d965b8b690bc3c8d66381e23f263e88799ebd01c2e6f68",
     "0a72690af9e7043f1e95dd3860e90d3dae83254408b5b2038dd89ce5075b9a64",
     "479d943c2800308274c92cf89aa3b3d2c7e8afd1ffd7b7386c72c4f9735dc66f", {3, 1, 2, 0, 1}, 30, 4},
    {"tile_m3", 1, 8, 3, 0, 1, 0, 0, "99f54ded139495561b6c6feeccd5ac594db93d226666f7475a6f2110b74808ba",
     "6ae2cac86ed1b026b316b5fb6472b99a7e20d27e4c2fa7606f14949aab9870db",
     "be2da04fe88787daf1191afef5fdd46114c6c1cda4974d237a72e97c1a5b5dca", {3, 1, 2, 0, 1}, 30, 4},
    {"tile_m7", 1, 8, 7, 0, 1, 0, 0, "b7d8936f7137394ad26ca299a12235670b9333ad599bbc2f1bffb6b243d67e77",
     "7ba8a6bc21b9b9ecb7ffc78d15229100b0e518ba4cea70c2232476df447b24f4",
     "b74f26719947efe53774b7313b1f6b8800a8c00248bb3c357bcb6ee400885925", {3, 1, 2, 0, 1}, 30, 4},
    {"tile_m8", 1, 8, 8, 0, 1, 0, 0, "18865a21d53a78050c3018b39d41b611800f7798e212ae14e8af6bbd69d11e49",
     "d5d87ddb882fbc6dfb223fe8ec034256e2a40573b42a4276a666366314b4e780",
     "f58f57ab4a4425af955e08d38448f3d81c9155c70499e355f1927fd1f9acbaef", {3, 1, 2, 0, 1}, 30, 4},
    {"mixA6", 2, 6, 2, 1, 1, 0, 0x6D06, "ed5e8424fd93ce968860f881d50946d31ea53bc745b842424ce300e0b4dfbd1a",
     "83667adab0afcd132224b880756055a68f4e3b113432210ef393a9501ab82814",
     "c50c908a84eb10db2339a68082149ed8d8246b8d250fb365f95c4a1f4e7d97d4", {5, 6, 12, 4, 2}, 40, 6},
    {"mixL8", 2, 8, 3, 0, 2, 512, 0x6D08, "e5b401c19d4083c1d3eee2632da3ef9b31a6f4d7a86d7f0a56844e79efbf5f4d",
     "b14651c5e9860cf52b122178cd6700b3b42a695ded014fac1433615591610549",
     "70621e1af562eb086cec27b5c7ede8f0593daef8071017f3717c28d986d2f69b", {5, 5, 10, 4, 1}, 41, 6},
    {"mixA10", 2, 10, 5, 1, 1, 0, 0x6D0A, "5695ef3b2981d076c7993636eed3330b32cbfde818ea326d37a583642a32d3bd",
     "fa3f0afa92af1fec07e3724523c5fe6e77faf6ea603ae5c625dd540e0f851bf7",
     "ce53d47f831c4980b73c084b3af5a68f2f32ba5026ad0b3ae500ec837f0c1a26", {5, 6, 12, 4, 2}, 60, 6},
    {"mixL10", 2, 10, 0, 0, 3, 1024, 0x6D1A, "115d707eaeb204dc4f5e1a5b1154b0815eee77bc2f12ed1554aea356af50f7b4",
     "4340ac9ad8e36fdd3335cbe3aae55a98e7286591fe8030d90171057673177ae7",
     "5ad0fce76d928213c3dd2d14f39ca750499e9a0414abffe0db019e76725a718f", {5, 5, 10, 4, 1}, 49, 6},
};
static const int NKX = (int)(sizeof(KX) / sizeof(KX[0]));
static std::string kx_frame(const KxRef& R) {
    std::vector<uint8_t> f;
    for (uint64_t x : {KC2_MAGIC, (uint64_t)R.k, (uint64_t)R.hdr[0], (uint64_t)R.hdr[1], (uint64_t)R.hdr[2],
                       (uint64_t)R.hdr[3], (uint64_t)R.hdr[4]})
        put_u64(f, x);
    return hx(f.data(), f.size()) + R.dig;
}
// The kc2_x test root: blake3("tv-kc2-xcheck" || LE seed).
static HTx kx_chain(uint64_t seed) {
    const char* lab = "tv-kc2-xcheck";
    std::vector<uint8_t> b(lab, lab + strlen(lab));
    put_u64(b, seed);
    uint8_t o[32];
    hb3_hash(b.data(), b.size(), o);
    return test_chain(hx(o, 32));
}
static std::vector<uint64_t> h_rand(HRng& r, uint64_t n) {
    std::vector<uint64_t> v(n);
    for (auto& x : v) x = rng_b(r);
    return v;
}
static std::vector<uint64_t> h_bits(HRng& r, uint64_t n) {
    std::vector<uint64_t> v(n);
    for (auto& x : v) x = rng_u64(r) & 1u;
    return v;
}
static void kx_ys(Kc2St& K, uint32_t sl) {  // y - s x on atoms 2, 1, 0
    K.gate(sl);
    K.mono(1, {{2, 1}});
    K.mono(P - 1, {{1, 1}, {0, 1}});
}
static void kx_bit(Kc2St& K, uint32_t sl, uint32_t b) {
    K.gate(sl);
    K.mono(1, {{b, 1}});
    K.mono(P - 1, {{b, 2}});
}
// The statement and witness of row R; returns the chain seed, mseed the masks'.
static uint64_t kx_build(Kc2Case& C, const KxRef& R, uint64_t& mseed) {
    const uint32_t k = R.k, m = R.m;
    const uint64_t n = 1ULL << k;
    Kc2St& K = C.K;
    C.k = k;
    C.plan = 0;
    C.moracle = R.moracle;
    C.mbase = R.mbase;
    auto ys_col = [&](const std::vector<uint64_t>& s, const std::vector<uint64_t>& x) {
        std::vector<uint64_t> y(n);
        for (uint64_t i = 0; i < n; i++) y[i] = gl_mul(s[i >> (k - m)], x[i]);
        return y;
    };
    uint64_t seed;
    if (R.kind == 0u) {
        seed = R.seed;
        HRng r = rng_seed(seed);
        const std::vector<uint64_t> tb = h_bits(r, n), x = h_rand(r, n), s = h_rand(r, 4);
        const std::vector<uint64_t> b = h_bits(r, n);
        kc2_atom(C, 2, 0, k, x);
        kc2_atom(C, 5, 0, 2, s);
        kc2_atom(C, 3, 0, k, ys_col(s, x));
        kc2_atom(C, 2, n, k, b);
        kx_ys(K, kc2_iv(C, 8, 40, false));
        kx_bit(K, kc2_iv(C, 8, 40, true), 3);
        kx_bit(K, kc2_iv(C, 8, 40, false), 3);
        kx_ys(K, kc2_tab(C, tb));
        mseed = 0x6D61736BULL;
    } else if (R.kind == 1u) {
        seed = 0x711EULL + 16ULL * k + m;
        HRng r = rng_seed(seed);
        const std::vector<uint64_t> x = h_rand(r, n), s = h_rand(r, 1ULL << m);
        kc2_atom(C, 2, 0, k, x);
        kc2_atom(C, 5, 0, m, s);
        kc2_atom(C, 3, 0, k, ys_col(s, x));
        kx_ys(K, KC2_NONE);
        mseed = seed ^ 0x6D61736BULL;
    } else {
        seed = R.seed;
        const uint64_t lo = n / 8 + 3, hi = 5 * n / 8 + 1, hi2 = n - 5;
        HRng r = rng_seed(seed);
        std::vector<uint64_t> tb = h_bits(r, n);
        tb[1] = 1;
        const std::vector<uint64_t> x = h_rand(r, n), s = h_rand(r, 1ULL << m), b = h_bits(r, n), c = h_rand(r, 1);
        kc2_atom(C, 2, 0, k, x);
        kc2_atom(C, 5, 0, m, s);
        kc2_atom(C, 3, 0, k, ys_col(s, x));
        kc2_atom(C, 2, n, k, b);
        kc2_atom(C, 5, 1ULL << m, 0, c);
        kx_ys(K, kc2_iv(C, lo, hi, false));
        kx_bit(K, kc2_iv(C, lo, hi, true), 3);
        kx_bit(K, kc2_tab(C, tb), 3);
        K.gate(KC2_NONE);
        K.mono(1, {{4, 1}, {3, 1}});
        K.mono(P - 1, {{4, 1}, {3, 2}});
        kx_ys(K, kc2_iv(C, 0, hi2, false));
        if (R.deg4) {
            K.gate(KC2_NONE);
            K.mono(1, {{4, 1}, {0, 1}, {3, 1}});
            K.mono(P - 1, {{4, 1}, {0, 1}, {3, 2}});
        }
        mseed = seed ^ 0x6D61736BULL;
    }
    K.done();
    return seed;
}
// 1 Rust row: GPU frame, proof and chain against the Rust bytes, the host
// verifier and closings; kat and mix rows add a 1-tile tamper (refused) and,
// on mix rows, y + 1 at row hi2 - 1 (refused) and at row hi2 (held: no
// selected gate reads it).
static void run_kx(const KxRef& R) {
    Kc2Case C;
    uint64_t mseed = 0;
    const uint64_t seed = kx_build(C, R, mseed);
    HRng mr = rng_seed(mseed);
    const int urc = kc2_case_up(C, [&]() { return rng_b(mr); });
    CHECK(urc == 0, "kx plan row=%s k=%u rc=%d", R.name, R.k, urc);
    if (urc) {
        kc2_case_free(C);
        return;
    }
    const std::string fr = hx(C.P->stmt, C.P->stmt_len);
    CHECK(fr == kx_frame(R), "kc2 frame equals Rust row=%s k=%u", R.name, R.k);
    if (R.kind == 0u) CHECK(fr == KC2_FRAME_PIN, "kc2 frame equals the pinned 88-byte TVK2CZv1 KAT");
    const HTx t0 = kx_chain(seed);
    Kc2Dev d = kc2_dev_alloc(C.P);
    std::vector<uint64_t> pf;
    ZkmlTvZcTx tx;
    CHECK(kc2_dev_prove(C.P, d, t0, pf, tx) == 0, "kx prove row=%s", R.name);
    const std::string pd = words_digest(pf.data(), pf.size());
    const HKOut o = h_kc2_verify(C, t0, pf);
    const HKClose cl = h_kc2_closings(C, o);
    const E3 gs = h_kc2_gate_sum(C, o);
    const bool match = pd == R.proof && tx_hex(tx) == R.chain && pf.size() / 3 == R.wire;
    CHECK(pd == R.proof, "kc2 proof equals Rust row=%s k=%u got %s", R.name, R.k, pd.c_str());
    CHECK(tx_hex(tx) == R.chain, "kc2 chain equals Rust row=%s k=%u", R.name, R.k);
    CHECK(pf.size() / 3 == R.wire, "kc2 wire count row=%s k=%u", R.name, R.k);
    CHECK(o.ok && tx_hex(tx) == hx(o.tx.s, 32) && o.tx.idx == tx.idx, "kc2 host verifier chain row=%s", R.name);
    CHECK(cl.sigma_ok && cl.atoms_ok && cl.held == R.close && e_is0(gs), "kc2 closings %u of %u row=%s k=%u",
          cl.held, R.close, R.name, R.k);
    std::string dg;
    for (uint32_t j = 0; j < R.k; j++) dg += (j ? "," : "") + std::to_string(C.P->degs[j]);
    printf("KC2X row=%s k=%u nf=%u ngates=%u nsel=%u plan=%u degs=[%s] frame_digest=%s proof=%s chain=%s wire=%zu "
           "closings=%u/%u gsum=%s %s\n",
           R.name, R.k, C.nf, C.P->ng, C.P->ns, C.P->plan, dg.c_str(), fr.substr(112).c_str(), pd.c_str(),
           tx_hex(tx).c_str(), pf.size() / 3, cl.held, R.close, e_is0(gs) ? "0" : "nonzero",
           match && fr == kx_frame(R) ? "MATCH" : "DIFF");
    g_all += pd;
    if (R.kind != 1u) {
        const uint64_t n = 1ULL << R.k, row = R.kind == 0u ? 8u : n / 8 + 3;
        kc2_tamper(C, d, t0, 1, row >> (R.k - R.m), false, "top-slice tile");
        if (R.kind == 2u) {
            kc2_tamper(C, d, t0, 2, n - 6, false, "y on the last interval row");
            kc2_tamper(C, d, t0, 2, n - 5, true, "y past the interval");
        }
    }
    kc2_dev_free(d);
    kc2_case_free(C);
}

// ---- chunk 16: the MixedDecay statement of opt_lean_gates.rs at k = 19
// (kc2_x c16 export, TVKXST01 words), a random witness as kc2_x c16proof ----
static const char* KC2_C16_FRAME =
    "54564b32435a76311300000000000000a2010000000000008c010000000000008c060000000000000400000000000000"
    "010000000000000046ef1d9d799aa093ee50ba0a91026d11fc5dc64820c9147d0e878f4e8d6706d8";
static const char* KC2_C16_PROOF = "1ee9c080bc620b2ecec9c30f22b3352f29c001b1772c67aada3b406183dacc94";
static const char* KC2_C16_CHAIN = "62a717c0e5d7c885970fc88ec151beae25ac9406cea628ed8aae80fa2f0299fd";
static const size_t KC2_C16_WIRE = 478;
struct C16File {
    std::vector<uint64_t> t, blocks, homes;
    std::string frame;
};
static bool kc2_c16_load(Kc2Case& C, C16File& F, const char* path) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    for (size_t nr; (nr = fread(buf, 1, sizeof buf, fp)) > 0;) b.insert(b.end(), buf, buf + nr);
    fclose(fp);
    size_t at = 0;
    bool ok = true;
    auto w = [&]() -> uint64_t {
        if (at + 8 > b.size()) {
            ok = false;
            return 0;
        }
        uint64_t x = 0;
        for (int i = 0; i < 8; i++) x |= (uint64_t)b[at + i] << (8 * i);
        at += 8;
        return x;
    };
    if (w() != 0x31305453584B5654ULL) return false;  // "TVKXST01"
    const uint32_t k = (uint32_t)w(), nf = (uint32_t)w(), pw = (uint32_t)w(), ng = (uint32_t)w();
    w();  // nmono
    w();  // nfac
    const uint32_t ns = (uint32_t)w();
    C.k = k;
    C.plan = pw;
    C.moracle = (uint32_t)w();
    for (uint32_t a = 0; a < nf && ok; a++) {
        const uint32_t o = (uint32_t)w();
        const uint64_t off = w();
        const uint32_t m = (uint32_t)w();
        F.t.push_back(w());
        kc2_atom(C, o, off, m, {});
    }
    std::vector<uint32_t> gq(ng);
    Kc2St& K = C.K;
    for (uint32_t g = 0; g < ng && ok; g++) {
        const uint64_t q = w();
        K.gate(q < ns ? (uint32_t)q : KC2_NONE);
        const uint64_t nt = w();
        for (uint64_t t = 0; t < nt && ok; t++) {
            uint64_t c[3] = {w(), w(), w()};
            const uint64_t np = w();
            std::vector<std::pair<uint32_t, uint32_t>> fs;
            for (uint64_t u = 0; u < np && ok; u++) {
                const uint32_t a = (uint32_t)w();
                fs.push_back({a, (uint32_t)w()});
            }
            K.mono3(c, fs);
        }
    }
    K.done();
    for (uint32_t q = 0; q < ns && ok; q++) {
        const uint64_t kind = w();
        if (kind == 3u) {
            const uint64_t lo = w(), hi = w(), comp = w();
            kc2_iv(C, lo, hi, comp != 0u);
        } else {
            const uint64_t len = w();
            HSel L;
            L.kind = 2;
            L.vals.resize(3 * len);
            for (auto& v : L.vals) v = w();
            C.sel.push_back(L);
        }
    }
    for (uint32_t j = 0; j < k; j++) F.blocks.push_back(w());
    for (uint32_t a = 0; a < nf; a++) F.homes.push_back(w());
    if (!ok || at + 88 != b.size()) return false;
    F.frame = hx(&b[at], 88);
    C.mbase = F.blocks.empty() ? 0 : F.blocks[0];
    HRng r = rng_seed(0xC16);
    for (uint32_t a = 0; a < nf; a++) C.col[a] = h_rand(r, 1ULL << C.lg[a]);
    return true;
}
// The chunk-16 row: GPU frame equals the Rust export and the pin, the layout
// repacks to the exported one, and on the random witness the host verifier
// opens every atom while resid = eps C prod L1(r_j) (the whole masked
// polynomial on the GPU, selectors and top slices included).
static void run_c16(const char* path) {
    Kc2Case C;
    C16File F;
    const bool ld = kc2_c16_load(C, F, path);
    CHECK(ld, "c16 statement %s read", path);
    if (!ld) return;
    HRng mr = rng_seed(0xC16 ^ 0x6D61736BULL);
    const int urc = kc2_case_up(C, [&]() { return rng_b(mr); });
    CHECK(urc == 0, "c16 plan rc=%d", urc);
    if (urc) {
        kc2_case_free(C);
        return;
    }
    bool lay = C.K.blocks == F.blocks && C.K.homes == F.homes;
    for (uint32_t a = 0; a < C.nf; a++) lay = lay && C.P->t_of[a] == F.t[a];
    const std::string fr = hx(C.P->stmt, C.P->stmt_len);
    CHECK(lay, "c16 layout and mask rounds equal the Rust export");
    CHECK(fr == F.frame && fr == KC2_C16_FRAME, "c16 frame equals the Rust export and the pin");
    uint32_t tops = 0, scal = 0;
    for (uint32_t a = 0; a < C.nf; a++) {
        tops += C.lg[a] != 0u && C.lg[a] != C.k;
        scal += C.lg[a] == 0u;
    }
    uint32_t niv = 0;
    for (const HSel& L : C.sel) niv += L.kind == 3u;
    const HTx t0 = kx_chain(0xC16);
    Kc2Dev d = kc2_dev_alloc(C.P);
    std::vector<uint64_t> pf;
    ZkmlTvZcTx tx;
    CHECK(kc2_dev_prove(C.P, d, t0, pf, tx) == 0, "c16 prove");
    const std::string pd = words_digest(pf.data(), pf.size());
    const HKOut o = h_kc2_verify(C, t0, pf);
    const HKClose cl = h_kc2_closings(C, o);
    const E3 gs = h_kc2_gate_sum(C, o);
    E3 pred = e_mul(o.eps, gs);
    for (uint32_t j = 0; j < C.k; j++) pred = e_mul(pred, h_l1(C.P->degs[j], o.r[j]));
    CHECK(o.ok && tx_hex(tx) == hx(o.tx.s, 32), "c16 host verifier chain");
    CHECK(cl.atoms_ok && e_eq(pred, cl.resid) && !e_is0(gs), "c16 atoms open and resid = eps C prod L1");
    const bool rust = pd == KC2_C16_PROOF && tx_hex(tx) == KC2_C16_CHAIN && pf.size() / 3 == KC2_C16_WIRE;
    CHECK(pd == KC2_C16_PROOF, "c16 proof equals Rust kc2_x c16proof got %s", pd.c_str());
    CHECK(tx_hex(tx) == KC2_C16_CHAIN, "c16 chain equals Rust kc2_x c16proof");
    CHECK(pf.size() / 3 == KC2_C16_WIRE, "c16 wire count %zu equals Rust", pf.size() / 3);
    std::vector<uint64_t> pf2;
    ZkmlTvZcTx tx2;
    CHECK(kc2_dev_prove(C.P, d, t0, pf2, tx2) == 0 && pf2 == pf, "c16 proof deterministic");
    printf("KC2C16 k=%u nf=%u top_slices=%u scalars=%u ngates=%u nmono=%u nfac=%u nsel=%u intervals=%u plan=%u "
           "degs=%u..%u words=%u wire=%zu work_MiB_M=%.2f frame=%s proof=%s chain=%s atoms_open=%u/%u "
           "resid_identity=%d rust_proof_chain_wire=%s\n",
           C.k, C.nf, tops, scal, C.P->ng, C.P->nm, C.P->nfac, C.P->ns, niv, C.P->plan, C.P->degs[0],
           C.P->degs[C.k - 1], C.P->proof_words, pf.size() / 3, d.wb / 1048576.0, fr == KC2_C16_FRAME ? "MATCH" : "DIFF",
           pd.c_str(), tx_hex(tx).c_str(), cl.held - (cl.sigma_ok ? 1u : 0u), C.nf, (int)e_eq(pred, cl.resid),
           rust ? "MATCH" : "DIFF");
    g_all += pd;
    kc2_dev_free(d);
    kc2_case_free(C);
}

// ---- device self-tests: field ops and BLAKE3 against the host ----
__global__ void zc_t_field(const uint64_t* a, const uint64_t* b, uint64_t* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t x = a[i], y = b[i];
    uint64_t* o = out + 12u * i;
    o[0] = gl_add(x, y);
    o[1] = gl_sub(x, y);
    o[2] = gl_mul(x, y);
    o[3] = gl_canon(x ^ y);
    const E3 u = e3(x, y, gl_add(x, 7)), v = e3(y, gl_sub(x, 1), x);
    const E3 w = e_mul(u, v);
    o[4] = w.c0;
    o[5] = w.c1;
    o[6] = w.c2;
    o[7] = gl_sum3(x, y, y, x, gl_add(x, y), gl_sub(x, y));
    uint32_t d[8] = {(uint32_t)x, (uint32_t)(x >> 32), (uint32_t)y, (uint32_t)(y >> 32),
                     (uint32_t)~x, (uint32_t)(~x >> 32), (uint32_t)(x ^ y), (uint32_t)((x + y) >> 32)};
    o[8] = zc_le256(d);
    o[9] = kappa_int(x & 7u);
    o[10] = zc_block_at(a + (i & ~31u), 3, x & 7u).c0;
    o[11] = e_mulx(u).c0;
}
__global__ void zc_t_b3(const uint32_t* msg, const uint32_t* lens, uint32_t* out, const __grid_constant__ ZcKeys keys) {
    const uint32_t i = threadIdx.x;
    uint32_t kk[8], o[8];
    for (int q = 0; q < 8; q++) kk[q] = keys.ab[q];
    const uint32_t* m = msg + 256u * i;
    zc_hash_frame(kk, lens[i], 16u, [&](uint32_t w) -> uint32_t { return m[w]; }, o);
    for (int q = 0; q < 8; q++) out[8u * i + q] = o[q];
}
struct Kc2AbsT {
    ZcKeys keys;
    ZcTag tag;
    uint32_t plen, pad;
};
// 1 multi-chunk absorb of plen payload bytes (the kc2_k_final code path).
__global__ void __launch_bounds__(KC2_T1) kc2_t_absorb(ZkmlTvZcTx* tx, const uint64_t* pay,
                                                       const __grid_constant__ Kc2AbsT p) {
    __shared__ uint32_t s_buf[KC2_FRAME / 4];
    __shared__ uint32_t s_cv[2 * KC2_T1][8];
    ZcCh ch = zc_ch_load(tx);
    kc2_absorb(ch, p.keys.ab, s_buf, s_cv, p.tag, p.plen,
               [&](uint32_t i) -> uint32_t { return (uint32_t)(pay[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    if (threadIdx.x == 0u) zc_ch_store(tx, ch);
}

// sc/finals over n payload bytes (i 131 + 7) from the probe chain: the Rust
// fs.rs Blake3Chain state (tv_deg5_zc_ref bin kc2_b3), frames 52..24,051 B.
struct Kc2B3Ref {
    uint32_t n;
    const char* s;
};
static const Kc2B3Ref KC2B3[] = {
    {1, "bd930664b88c6ee43dd57837093f4d6d131899cf392e43d2c386142a795dac68"},
    {24, "9aed83e6a61206b680160f4b964d3d8994f1a816260d7266644e7be756ebdd7c"},
    {973, "661ed8d5223fa6fea486a98021408d47db4d3246a077fb57e2e055ab8af3e6e9"},
    {974, "b90925687d0f186251f266c5152fe3c196cbeb2eba35a29cf5e914a64090361a"},
    {1997, "c0947eb63f57f34d1d6c2dd88261c9bd1f5385a2afd561acd91edb2271549760"},
    {1998, "7335a7b4733e98a26f1c254cab58598b75be31bc8a1bf8ac7b971da830231896"},
    {3021, "924db714b620ee24c5e2edc99d1f081776f23184d7d0037a6fdbd22de8167e96"},
    {4045, "a51a23094d134614cac5820b4fac2895c336722a98cc454990a8b371fcff0d56"},
    {4046, "badbfccbffc34b93ed1b2c9ebb8c96fed5a8c4ef6b054ce96ee7b066876f62fd"},
    {12288, "8f0c33d06e44905bdf5e6e18b3e2578e7178a9f91e316a89c82ab3a1c49cf909"},
    {16800, "a739d7be8405cf7bdf589d282f07547a560abbbb23469a7ec47884a18365bac9"},
    {24000, "a1f420abddd360a0e4d7321e2c38b1a3bf124513126ea9285cda2c2461e89052"},
};
static void kc2_b3_tests() {
    const int nr = (int)(sizeof(KC2B3) / sizeof(KC2B3[0]));
    std::vector<uint8_t> pay(24000);
    for (size_t i = 0; i < pay.size(); i++) pay[i] = (uint8_t)((i * 131 + 7) & 0xFF);
    std::vector<uint64_t> pw((pay.size() + 7) / 8, 0);
    memcpy(pw.data(), pay.data(), pay.size());
    uint64_t* dp;
    ZkmlTvZcTx* dtx;
    CU(cudaMalloc(&dp, 8 * pw.size()));
    CU(cudaMalloc(&dtx, sizeof(ZkmlTvZcTx)));
    CU(cudaMemcpy(dp, pw.data(), 8 * pw.size(), cudaMemcpyHostToDevice));
    int hbad = 0, dbad = 0;
    for (int i = 0; i < nr; i++) {
        const uint32_t n = KC2B3[i].n;
        HTx t = htx_new("tv-deg5-zc-test", 7, FIELD_ID);
        const ZkmlTvZcTx d0 = to_dtx(t);
        htx_absorb(t, "sc/finals", pay.data(), n);
        hbad += hx(t.s, 32) != KC2B3[i].s;
        CU(cudaMemcpy(dtx, &d0, sizeof d0, cudaMemcpyHostToDevice));
        Kc2AbsT p;
        memset(&p, 0, sizeof p);
        p.keys = g_hk.k;
        p.tag = zc_tag("sc/finals");
        p.plen = n;
        kc2_t_absorb<<<1, KC2_T1>>>(dtx, dp, p);
        CU(cudaDeviceSynchronize());
        ZkmlTvZcTx got;
        CU(cudaMemcpy(&got, dtx, sizeof got, cudaMemcpyDeviceToHost));
        const bool ok = tx_hex(got) == KC2B3[i].s && got.idx == d0.idx;
        dbad += !ok;
        if (!ok) printf("KC2B3 n=%u device=%s rust=%s\n", n, tx_hex(got).c_str(), KC2B3[i].s);
    }
    CHECK(hbad == 0, "host multi-chunk absorb vs Rust (%d lengths), %d differ", nr, hbad);
    CHECK(dbad == 0, "device multi-chunk absorb vs Rust (%d lengths, 1..24 chunks), %d differ", nr, dbad);
    printf("SELF kc2_absorb lengths=%d frames=52..24051 host_vs_rust_bad=%d device_vs_rust_bad=%d\n", nr, hbad, dbad);
    cudaFree(dp);
    cudaFree(dtx);
}

// R-SC3: honest proofs leave work zero, a planted skip is caught, an error
// past the checks scrubs, and the scrub ABI works alone and in a graph.
static void rsc3_tests() {
    ZkmlTvZcStatement s;
    ZcRun R;
    CHECK(form_stmt(2, 8, 0, s, R) == 0, "rsc3 statement");
    const Cols cols = form_wit(2, 8, 0x5C3);
    const std::vector<uint64_t> cells = form_cells(s, R, cols, 0x5C3 ^ 0x6D61736BULL);
    const HTx t0 = test_chain(cells_root(cells));
    DevCase d = dev_alloc(R, cells);
    std::vector<uint64_t> pf;
    ZkmlTvZcTx tx;
    const long bad0 = g_canary_bad;
    CHECK(dev_prove(d, s, t0, 0, R.proof_words, pf, tx) == 0 && g_canary_bad == bad0, "rsc3 honest deg5 proof");
    // planted skip: the success-path scrub is not enqueued
    const ZkmlTvZcTx dt = to_dtx(t0);
    CU(cudaMemcpy(d.tx, &dt, sizeof dt, cudaMemcpyHostToDevice));
    CU(cudaMemset(d.work, 0xA5, d.wb));
    g_plant_skip_scrub = true;
    CHECK(zkml_tv_deg5_zc_prove_dev(&s, &d.io, 0, 0) == 0, "rsc3 planted prove");
    g_plant_skip_scrub = false;
    CU(cudaDeviceSynchronize());
    const uint64_t nz_deg5 = work_dirty(d.work, d.wb);
    CHECK(nz_deg5 > 0, "rsc3 planted skip caught by the canary (deg5)");
    // error past the checks: round j = k is refused and the work is scrubbed
    CU(cudaMemset(d.work, 0xA5, d.wb));
    const int erc = zkml_tv_deg5_zc_round_dev(&s, &d.io, R.k, 0, 0);
    CU(cudaDeviceSynchronize());
    const uint64_t nz_err = work_dirty(d.work, d.wb);
    CHECK(erc == ZC_ERR_ROUND && nz_err == 0, "rsc3 error path scrubs (rc=%d, %" PRIu64 " nonzero)", erc, nz_err);
    // the ABI alone, its refusals, and inside a captured graph
    CU(cudaMemset(d.work, 0xA5, d.wb));
    CHECK(zkml_tv_deg5_zc_scrub_dev(d.work, d.wb, 0) == 0, "scrub_dev rc");
    CU(cudaDeviceSynchronize());
    CHECK(work_dirty(d.work, d.wb) == 0, "scrub_dev zeroes work");
    CHECK(zkml_tv_deg5_zc_scrub_dev(nullptr, 8, 0) == ZC_ERR_NULL, "scrub_dev null refused");
    CHECK(zkml_tv_deg5_zc_scrub_dev(nullptr, 0, 0) == 0, "scrub_dev 0 bytes");
    cudaStream_t st;
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t gx;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int grc = zkml_tv_deg5_zc_scrub_dev(d.work, d.wb, st);
    CU(cudaStreamEndCapture(st, &gr));
    CU(cudaGraphInstantiate(&gx, gr, 0));
    CU(cudaMemsetAsync(d.work, 0xA5, d.wb, st));
    CU(cudaGraphLaunch(gx, st));
    CU(cudaStreamSynchronize(st));
    CHECK(grc == 0 && work_dirty(d.work, d.wb) == 0, "scrub_dev in a graph zeroes work");
    cudaGraphExecDestroy(gx);
    cudaGraphDestroy(gr);
    cudaStreamDestroy(st);
    dev_free(d);
    // kc2: honest canary and planted skip
    Kc2Case C;
    kc2_gen(C, 8, 12, 8, 6, 0x5C4);
    uint64_t ms = 0x5C5;
    CHECK(kc2_case_up(C, [&]() { return sm_f(ms); }) == 0, "rsc3 kc2 plan");
    Kc2Dev kd = kc2_dev_alloc(C.P);
    const HTx k0 = kc2_chain(C, 0x5C4);
    const long bad1 = g_canary_bad;
    CHECK(kc2_dev_prove(C.P, kd, k0, pf, tx) == 0 && g_canary_bad == bad1, "rsc3 honest kc2 proof");
    const ZkmlTvZcTx kt = to_dtx(k0);
    CU(cudaMemcpy(kd.tx, &kt, sizeof kt, cudaMemcpyHostToDevice));
    CU(cudaMemset(kd.work, 0xA5, kd.wb));
    g_plant_skip_scrub = true;
    CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &kd.io, 0) == 0, "rsc3 kc2 planted prove");
    g_plant_skip_scrub = false;
    CU(cudaDeviceSynchronize());
    const uint64_t nz_kc2 = work_dirty(kd.work, kd.wb);
    CHECK(nz_kc2 > 0, "rsc3 planted skip caught by the canary (kc2)");
    // kc2 error past the checks (planted on round 3, with the success-path
    // scrub also skipped): the work is scrubbed
    CU(cudaMemcpy(kd.tx, &kt, sizeof kt, cudaMemcpyHostToDevice));
    CU(cudaMemset(kd.work, 0xA5, kd.wb));
    g_plant_skip_scrub = true;
    g_plant_kc2_fail = 3;
    const int kerc = zkml_tv_kc2_zc_prove_dev(C.P, &kd.io, 0);
    g_plant_kc2_fail = KC2_NONE;
    g_plant_skip_scrub = false;
    CU(cudaDeviceSynchronize());
    const uint64_t nz_kerr = work_dirty(kd.work, kd.wb);
    CHECK(kerc == ZC_ERR_ROUND && nz_kerr == 0, "rsc3 kc2 error path scrubs (rc=%d, %" PRIu64 " nonzero)", kerc,
          nz_kerr);
    ZkmlTvKc2DevIO bad = kd.io;
    bad.work_bytes = kd.wb - 8;
    CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &bad, 0) == ZC_ERR_IO, "kc2 short work refused");
    // a captured kc2 graph relaunched on refreshed mask cells and chain state:
    // 2 distinct proofs, each verified on the host, the work zero after each
    cudaStream_t ks;
    CU(cudaStreamCreateWithFlags(&ks, cudaStreamNonBlocking));
    cudaGraph_t kg;
    cudaGraphExec_t kx;
    CU(cudaStreamBeginCapture(ks, cudaStreamCaptureModeThreadLocal));
    const int kcap = zkml_tv_kc2_zc_prove_dev(C.P, &kd.io, ks);
    CU(cudaStreamEndCapture(ks, &kg));
    CU(cudaGraphInstantiate(&kx, kg, 0));
    std::vector<uint64_t> gp[2];
    int gver = 0;
    for (int L = 0; L < 2; L++) {
        if (L == 1) {
            uint64_t m2 = 0x5C6;
            kc2_masks(C, [&]() { return sm_f(m2); });
            CU(cudaDeviceSynchronize());
        }
        const HTx tl = kc2_chain(C, 0x5C4 + (uint64_t)L);
        const ZkmlTvZcTx dl = to_dtx(tl);
        CU(cudaMemcpyAsync(kd.tx, &dl, sizeof dl, cudaMemcpyHostToDevice, ks));
        CU(cudaMemsetAsync(kd.proof, 0xA5, 8 * kd.words, ks));
        CU(cudaMemsetAsync(kd.work, 0xA5, kd.wb, ks));
        CU(cudaGraphLaunch(kx, ks));
        CU(cudaStreamSynchronize(ks));
        gp[L].assign(kd.words, 0);
        CU(cudaMemcpy(gp[L].data(), kd.proof, 8 * kd.words, cudaMemcpyDeviceToHost));
        ZkmlTvZcTx tg;
        CU(cudaMemcpy(&tg, kd.tx, sizeof tg, cudaMemcpyDeviceToHost));
        const HKOut og = h_kc2_verify(C, tl, gp[L]);
        const HKClose cg = h_kc2_closings(C, og);
        const bool v = og.ok && cg.sigma_ok && cg.atoms_ok && tx_hex(tg) == hx(og.tx.s, 32);
        CHECK(v, "rsc3 kc2 graph launch %d verifies on the host", L);
        gver += v;
        canary(kd.work, kd.wb, "kc2 graph reuse");
    }
    CHECK(kcap == 0 && gp[0] != gp[1], "rsc3 kc2 graph relaunch gives a distinct proof");
    cudaGraphExecDestroy(kx);
    cudaGraphDestroy(kg);
    cudaStreamDestroy(ks);
    kc2_dev_free(kd);
    kc2_case_free(C);
    printf("RSC3 honest_canaries=%ld dirty=%ld planted_skip_nonzero_words deg5=%" PRIu64 " kc2=%" PRIu64
           " error_path_nonzero deg5=%" PRIu64 " kc2=%" PRIu64 " graph_scrub=%d kc2_graph_reuse=%d/2 distinct=%d\n",
           g_canary_ok, g_canary_bad, nz_deg5, nz_kc2, nz_err, nz_kerr, grc == 0, gver, (int)(gp[0] != gp[1]));
}

static void self_tests() {
    // host BLAKE3 against the reference vector and the Rust probes
    uint8_t o[32];
    hb3_hash((const uint8_t*)"abc", 3, o);
    CHECK(hx(o, 32) == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85", "blake3(abc)");
    const HTx c0 = htx_new("tv-deg5-zc-test", 7, FIELD_ID);
    CHECK(hx(c0.s, 32) == "e27de27b97c78b200ac698c83ef4c1cf7cb61f6a5de412bd03e4b80d92259c83", "chain init probe");
    HRng g = rng_seed(0x2C00);
    const uint64_t w0 = rng_u64(g), w1 = rng_u64(g), w2 = rng_u64(g), b = rng_b(g);
    CHECK(w0 == 0xfbff2b9323390828ULL && w1 == 0xe93072c2083078d5ULL && w2 == 0x1a0c742fde8b965aULL,
          "StdRng probe");
    CHECK(b == 0xb23bd6657fdd6433ULL, "B::rand probe");

    // device field ops on edge values and random words
    const uint64_t edge[] = {0, 1, 2, 7, EPS, 1ULL << 32, (1ULL << 32) + 1, 1ULL << 63, P - 1, P - 2, P - EPS,
                             0xFFFFFFFEULL, 0x8000000080000000ULL, P - (1ULL << 32)};
    const int ne = (int)(sizeof(edge) / sizeof(edge[0]));
    std::vector<uint64_t> A, B;
    for (int i = 0; i < ne; i++)
        for (int j = 0; j < ne; j++) {
            A.push_back(edge[i]);
            B.push_back(edge[j]);
        }
    HRng r = rng_seed(0x5E1F);
    while (A.size() < 8192) {
        A.push_back(rng_b(r));
        B.push_back(rng_b(r));
    }
    const uint32_t n = (uint32_t)A.size();
    uint64_t *da, *db, *dout;
    CU(cudaMalloc(&da, 8 * n));
    CU(cudaMalloc(&db, 8 * n));
    CU(cudaMalloc(&dout, 8 * 12 * n));
    CU(cudaMemcpy(da, A.data(), 8 * n, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(db, B.data(), 8 * n, cudaMemcpyHostToDevice));
    zc_t_field<<<(n + 255) / 256, 256>>>(da, db, dout, n);
    CU(cudaDeviceSynchronize());
    std::vector<uint64_t> out(12 * n);
    CU(cudaMemcpy(out.data(), dout, 8 * 12 * n, cudaMemcpyDeviceToHost));
    long bad = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t x = A[i], y = B[i];
        const unsigned __int128 pp = (unsigned __int128)P;
        const uint64_t add = (uint64_t)(((unsigned __int128)x + y) % pp);
        const uint64_t sub = (uint64_t)(((unsigned __int128)x + P - y) % pp);
        const uint64_t mul = (uint64_t)(((unsigned __int128)x * y) % pp);
        const E3 u = e3(x, y, gl_add(x, 7)), v = e3(y, gl_sub(x, 1), x);
        const E3 w = e_mul(u, v);
        uint32_t d[8] = {(uint32_t)x, (uint32_t)(x >> 32), (uint32_t)y, (uint32_t)(y >> 32),
                         (uint32_t)~x, (uint32_t)(~x >> 32), (uint32_t)(x ^ y), (uint32_t)((x + y) >> 32)};
        const uint64_t* o2 = &out[12 * i];
        const uint64_t ref[12] = {add, sub, mul, (x ^ y) % P, w.c0, w.c1, w.c2,
                                  gl_add(gl_add(gl_mul(x, y), gl_mul(y, x)), gl_mul(gl_add(x, y), gl_sub(x, y))),
                                  zc_le256(d), kappa_int(x & 7u), zc_block_at(&A[i & ~31u], 3, x & 7u).c0,
                                  e_mulx(u).c0};
        for (int q = 0; q < 12; q++) bad += o2[q] != ref[q];
    }
    CHECK(bad == 0, "device field ops vs host (%u inputs x 12 ops), %ld differ", n, bad);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);

    // device chunk hash vs host derive_key material hash
    const uint32_t lens[8] = {1, 54, 63, 64, 65, 200, 1000, 1024};
    std::vector<uint32_t> msg(8 * 256, 0);
    std::vector<uint8_t> raw(8 * 1024);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = (uint8_t)(i * 131u + 7u);
    for (int t = 0; t < 8; t++) {
        std::vector<uint8_t> pad(1024, 0);
        memcpy(pad.data(), &raw[1024 * t], lens[t]);
        hb3_words(pad.data(), &msg[256 * t], 256);
    }
    uint32_t *dm, *dl, *dout2;
    CU(cudaMalloc(&dm, 4 * msg.size()));
    CU(cudaMalloc(&dl, 32));
    CU(cudaMalloc(&dout2, 4 * 64));
    CU(cudaMemcpy(dm, msg.data(), 4 * msg.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dl, lens, 32, cudaMemcpyHostToDevice));
    zc_t_b3<<<1, 8>>>(dm, dl, dout2, g_hk.k);
    CU(cudaDeviceSynchronize());
    uint32_t got[64];
    CU(cudaMemcpy(got, dout2, 256, cudaMemcpyDeviceToHost));
    int hb = 0;
    for (int t = 0; t < 8; t++) {
        uint8_t h[32];
        hb3_derive(g_hk.k.ab, &raw[1024 * t], lens[t], h);
        uint32_t hw[8];
        hb3_words(h, hw, 8);
        hb += memcmp(hw, got + 8 * t, 32) != 0;
    }
    CHECK(hb == 0, "device BLAKE3 chunk hash vs host (8 lengths), %d differ", hb);
    cudaFree(dm);
    cudaFree(dl);
    cudaFree(dout2);

    // fold ABI vs host fold (base and E inputs, 3 tables)
    const uint64_t nfold = 1000;
    std::vector<uint64_t> fin(3 * 3 * 2 * nfold), fr = {rng_b(r), rng_b(r), rng_b(r)};
    for (auto& v : fin) v = rng_b(r);
    uint64_t *dfi, *dfo, *dfr;
    CU(cudaMalloc(&dfi, 8 * fin.size()));
    CU(cudaMalloc(&dfo, 8 * 3 * 3 * nfold));
    CU(cudaMalloc(&dfr, 24));
    CU(cudaMemcpy(dfi, fin.data(), 8 * fin.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dfr, fr.data(), 24, cudaMemcpyHostToDevice));
    int fb = 0;
    for (int base = 0; base < 2; base++) {
        const uint64_t ins = base ? 2 * nfold : 6 * nfold;
        CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfo, dfr, nfold, 3, ins, 3 * nfold, base, 0) == 0, "fold_dev rc");
        CU(cudaDeviceSynchronize());
        std::vector<uint64_t> fo(3 * 3 * nfold);
        CU(cudaMemcpy(fo.data(), dfo, 8 * fo.size(), cudaMemcpyDeviceToHost));
        const E3 rr = e3(fr[0], fr[1], fr[2]);
        for (uint64_t t = 0; t < 3; t++)
            for (uint64_t i = 0; i < nfold; i++) {
                E3 f;
                const uint64_t* src = &fin[t * ins];
                if (base) f = e_add(e_base(src[2 * i]), e_mulb(rr, gl_sub(src[2 * i + 1], src[2 * i])));
                else f = e_add(ld3(src + 6 * i), e_mul(rr, e_sub(ld3(src + 6 * i + 3), ld3(src + 6 * i))));
                fb += !e_eq(f, ld3(&fo[t * 3 * nfold + 3 * i]));
            }
    }
    CHECK(fb == 0, "fold_dev vs host fold, %d differ", fb);
    // P2-5: in, out and r may not alias
    CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfi, dfr, nfold, 3, 6 * nfold, 3 * nfold, 0, 0) == ZC_ERR_IO,
          "fold_dev in == out refused");
    CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfi + 9 * nfold, dfr, nfold, 3, 6 * nfold, 3 * nfold, 0, 0) == ZC_ERR_IO,
          "fold_dev overlapping out refused");
    CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfo, dfo + 3, nfold, 3, 6 * nfold, 3 * nfold, 0, 0) == ZC_ERR_IO,
          "fold_dev r inside out refused");
    CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfo, dfr, nfold, 3, 6 * nfold, nfold, 0, 0) == ZC_ERR_IO,
          "fold_dev overlapping out tables refused");
    CHECK(zkml_tv_deg5_zc_fold_dev(dfi, dfo, dfr, (1ULL << 58) + 1, 1, 6, 3, 0, 0) == ZC_ERR_IO,
          "fold_dev n_out past 2^58 refused");
    {
        // spans past 2^64 that every alias test passes (host refusal, no launch)
        uint64_t* const top = reinterpret_cast<uint64_t*>(~(uintptr_t)0 - 4095u);
        uint64_t* const low = reinterpret_cast<uint64_t*>((uintptr_t)0x1000);
        const uint64_t* const rr = reinterpret_cast<const uint64_t*>((uintptr_t)0x100000);
        CHECK(zkml_tv_deg5_zc_fold_dev(top, low, rr, nfold, 1, 6 * nfold, 3 * nfold, 0, 0) == ZC_ERR_IO,
              "fold_dev in span past 2^64 refused");
        CHECK(zkml_tv_deg5_zc_fold_dev(low, top, rr, nfold, 1, 6 * nfold, 3 * nfold, 0, 0) == ZC_ERR_IO,
              "fold_dev out span past 2^64 refused");
    }
    cudaFree(dfi);
    cudaFree(dfo);
    cudaFree(dfr);

    // ABI refusals by name
    ZkmlTvZcStatement s;
    ZcRun R;
    CHECK(form_stmt(1, 6, 1, s, R) == ZC_ERR_PLAN, "abcde Last refused (degree 9)");
    CHECK(form_stmt(2, 6, 2, s, R) == ZC_ERR_PLAN, "rne Staggered at k=6 refused (7 groups)");
    form_stmt(0, 6, 0, s, R);
    ZkmlTvZcStatement s2 = s;
    s2.mono_exp[1][0] = 5;
    CHECK(zkml_tv_deg5_zc_proof_words(&s2) == ZC_ERR_FORM, "gate degree 5 refused");
    s2 = s;
    s2.blocks[1] = s2.blocks[0];
    CHECK(zkml_tv_deg5_zc_proof_words(&s2) == ZC_ERR_LAYOUT, "overlapping blocks refused");
    s2 = s;
    s2.k = 1;
    CHECK(zkml_tv_deg5_zc_proof_words(&s2) == ZC_ERR_FORM, "k = 1 refused");
    CHECK(zkml_tv_deg5_zc_prove_dev(&s, nullptr, 0, 0) == ZC_ERR_NULL, "null io refused");
    // P2-1: exponents 0xFFFFFFFE and 3 wrap a u32 degree sum to 3; refused
    CHECK(form_stmt(1, 6, 0, s, R) == 0, "abcde statement");
    s2 = s;
    s2.mono_exp[0][0] = 0xFFFFFFFEu;
    s2.mono_exp[0][1] = 3;
    CHECK(zkml_tv_deg5_zc_proof_words(&s2) == ZC_ERR_FORM, "wrapping exponent refused (deg5)");
    {
        static uint64_t dummy[8];
        Kc2St K;
        kc2_from_deg5(s2, dummy, 1ULL << 20, K);
        ZkmlTvKc2Plan* Pw = nullptr;
        CHECK(zkml_tv_kc2_zc_plan_create(&K.st, &Pw) == ZC_ERR_FORM && Pw == nullptr,
              "wrapping exponent refused (kc2)");
        kc2_from_deg5(s, dummy, 1ULL << 20, K);
        K.fac_atom[1] = K.fac_atom[0];
        CHECK(zkml_tv_kc2_zc_plan_create(&K.st, &Pw) == ZC_ERR_FORM, "kc2 repeated atom in a monomial refused");
        kc2_from_deg5(s, dummy, 1ULL << 20, K);
        K.gate_mono[1] = 0;
        CHECK(zkml_tv_kc2_zc_plan_create(&K.st, &Pw) == ZC_ERR_FORM, "kc2 empty gate refused");
        kc2_from_deg5(s, dummy, 1ULL << 20, K);
        K.atoms[1].offset = K.atoms[0].offset + 1;
        CHECK(zkml_tv_kc2_zc_plan_create(&K.st, &Pw) == ZC_ERR_LAYOUT, "kc2 overlapping atoms refused");
    }
    // deg5 IO: the cells, work, proof and chain state may not share bytes
    {
        ZkmlTvZcStatement s5;
        ZcRun R5;
        CHECK(form_stmt(0, 6, 0, s5, R5) == 0, "deg5 io statement");
        const std::vector<uint64_t> cells5 = form_cells(s5, R5, form_wit(0, 6, 0x10), 0x11);
        DevCase d5 = dev_alloc(R5, cells5);
        ZkmlTvZcDevIO io = d5.io;
        io.proof = d5.cells;
        CHECK(zkml_tv_deg5_zc_prove_dev(&s5, &io, 0, 0) == ZC_ERR_IO, "deg5 proof over the cells refused");
        io = d5.io;
        io.tx = (ZkmlTvZcTx*)((char*)d5.work + 512);
        CHECK(zkml_tv_deg5_zc_prove_dev(&s5, &io, 0, 0) == ZC_ERR_IO, "deg5 chain state inside the work refused");
        io = d5.io;
        io.proof = (uint64_t*)d5.work + 16;
        CHECK(zkml_tv_deg5_zc_prove_dev(&s5, &io, 0, 0) == ZC_ERR_IO, "deg5 proof inside the work refused");
        io = d5.io;
        io.cells = (const uint64_t*)d5.work;
        CHECK(zkml_tv_deg5_zc_prove_dev(&s5, &io, 0, 0) == ZC_ERR_IO, "deg5 cells over the work refused");
        dev_free(d5);
    }
    // kc2 statement refusals by name on the mixA6 row, controls first
    int nref = 0;
    {
        Kc2Case C;
        uint64_t mseed = 0;
        kx_build(C, KX[11], mseed);
        HRng mr = rng_seed(mseed);
        CHECK(kc2_case_up(C, [&]() { return rng_b(mr); }) == 0, "kc2 refusal row plan");
        const uint64_t rows = 1ULL << C.k;
        std::vector<uint64_t> zv(3 * rows, 0), nv(3 * rows, 0);
        nv[3 * 5 + 1] = P;
        uint64_t *dz, *dn, *dt;
        CU(cudaMalloc(&dz, 8 * zv.size()));
        CU(cudaMalloc(&dn, 8 * nv.size()));
        CU(cudaMalloc(&dt, 8 * 64));
        CU(cudaMemcpy(dz, zv.data(), 8 * zv.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dn, nv.data(), 8 * nv.size(), cudaMemcpyHostToDevice));
        std::vector<uint32_t> mrd(C.nf, C.k - 1u);
        mrd[2] = C.k;
        typedef std::function<void(Kc2St&)> MV;
        typedef std::function<void(ZkmlTvKc2Statement&)> MS;
        struct Rf {
            const char* what;
            int want;
            MV mv;
            MS ms;
        };
        const std::vector<Rf> rf = {
            {"unchanged statement (control)", 0, nullptr, nullptr},
            {"top slice on its own buffer at aligned offset 8 (control)", 0,
             [&](Kc2St& K) { K.atoms[1].base = dt, K.atoms[1].oracle = 7, K.atoms[1].offset = 8, K.atoms[1].ncells = 64; },
             nullptr},
            {"top slice at misaligned offset 6", ZC_ERR_LAYOUT,
             [&](Kc2St& K) { K.atoms[1].base = dt, K.atoms[1].oracle = 7, K.atoms[1].offset = 6, K.atoms[1].ncells = 64; },
             nullptr},
            {"log_size k + 1", ZC_ERR_LAYOUT, [](Kc2St& K) { K.atoms[0].log_size = 7; }, nullptr},
            {"atom past its buffer", ZC_ERR_LAYOUT, [](Kc2St& K) { K.atoms[0].ncells = 63; }, nullptr},
            {"null atom base", ZC_ERR_NULL, [](Kc2St& K) { K.atoms[4].base = nullptr; }, nullptr},
            {"interval lo = hi", ZC_ERR_FORM, [](Kc2St& K) { K.sels[0].hi = K.sels[0].lo; }, nullptr},
            {"interval hi past the rows", ZC_ERR_FORM, [](Kc2St& K) { K.sels[0].hi = 65; }, nullptr},
            {"complement of every row", ZC_ERR_FORM, [](Kc2St& K) { K.sels[1].lo = 0, K.sels[1].hi = 64; }, nullptr},
            {"complement word 2", ZC_ERR_FORM, [](Kc2St& K) { K.sels[1].complement = 2; }, nullptr},
            {"table with complement", ZC_ERR_FORM, [](Kc2St& K) { K.sels[2].complement = 1; }, nullptr},
            {"table all zero", ZC_ERR_FORM, [&](Kc2St& K) { K.sels[2].vals = dz; }, nullptr},
            {"table coordinate p (not canonical)", ZC_ERR_FORM, [&](Kc2St& K) { K.sels[2].vals = dn; }, nullptr},
            {"table values null", ZC_ERR_NULL, [](Kc2St& K) { K.sels[2].vals = nullptr; }, nullptr},
            {"selector kind 1", ZC_ERR_FORM, [](Kc2St& K) { K.sels[0].kind = 1; }, nullptr},
            {"unused selector", ZC_ERR_FORM, [](Kc2St& K) { K.sels.push_back(K.sels[0]); }, nullptr},
            {"gate selector out of range", ZC_ERR_FORM, [](Kc2St& K) { K.gate_sel[0] = 9; }, nullptr},
            {"gate_sel null with selectors", ZC_ERR_NULL, nullptr, [](ZkmlTvKc2Statement& s) { s.gate_sel = nullptr; }},
            {"coefficient p (not canonical)", ZC_ERR_FORM, [](Kc2St& K) { K.mono_coef[0] = P; }, nullptr},
            {"mask oracle 2^32", ZC_ERR_LAYOUT, nullptr, [](ZkmlTvKc2Statement& s) { s.mask_oracle = 1ULL << 32; }},
            {"blocks 0 and 1 overlap", ZC_ERR_LAYOUT, [](Kc2St& K) { K.blocks[1] = K.blocks[0]; }, nullptr},
            {"block misaligned", ZC_ERR_LAYOUT, [](Kc2St& K) { K.blocks[0] += 4; }, nullptr},
            {"home on a block", ZC_ERR_LAYOUT, [](Kc2St& K) { K.homes[0] = K.blocks[0]; }, nullptr},
            {"atom on the mask oracle over a block", ZC_ERR_LAYOUT, [](Kc2St& K) { K.atoms[0].oracle = 1; }, nullptr},
            {"2 oracles on the same device bytes", ZC_ERR_LAYOUT,
             [](Kc2St& K) { K.atoms[2].oracle = 9, K.atoms[2].base = K.atoms[0].base, K.atoms[2].ncells = 128; },
             nullptr},
            {"device span past 2^64", ZC_ERR_LAYOUT,
             [](Kc2St& K) { K.atoms[0].base = (const uint64_t*)(uintptr_t)0xFFFFFFFFFFFFFF00ULL; }, nullptr},
            {"offset + size past 2^64", ZC_ERR_LAYOUT,
             [](Kc2St& K) { K.atoms[0].offset = 0ULL - 64, K.atoms[0].ncells = ~0ULL; }, nullptr},
            {"plan word 4", ZC_ERR_FORM, nullptr, [](ZkmlTvKc2Statement& s) { s.plan = 4; }},
            {"plan 3 without mask rounds", ZC_ERR_NULL, nullptr, [](ZkmlTvKc2Statement& s) { s.plan = 3; }},
            {"plan 3 with a round past k", ZC_ERR_PLAN, nullptr,
             [&](ZkmlTvKc2Statement& s) { s.plan = 3, s.mask_round = mrd.data(); }},
            {"k = 1", ZC_ERR_FORM, nullptr, [](ZkmlTvKc2Statement& s) { s.k = 1; }},
        };
        for (const Rf& f : rf) {
            Kc2St K2 = C.K;
            if (f.mv) f.mv(K2);
            K2.bind(C.k, C.plan, C.dor[C.mi], C.hor[C.mi].size(), C.moracle);
            if (f.ms) f.ms(K2.st);
            ZkmlTvKc2Plan* Pq = nullptr;
            const int rc = zkml_tv_kc2_zc_plan_create(&K2.st, &Pq);
            zkml_tv_kc2_zc_plan_destroy(Pq);
            CHECK(rc == f.want, "kc2 %s: rc %d, want %d", f.what, rc, f.want);
            nref += f.want != 0;
        }
        // Staggered needs nf <= k (deg5_zc.rs mask_plan)
        {
            Kc2Case Cn;
            kc2_gen(Cn, 6, 8, 6, 4, 0x6C06);
            uint64_t s2 = 1;
            CHECK(kc2_case_up(Cn, [&]() { return sm_f(s2); }) == 0, "kc2 plan 3 control nf=%u k=6", Cn.nf);
            Kc2St K2 = Cn.K;
            K2.bind(Cn.k, 2, Cn.dor[Cn.mi], Cn.hor[Cn.mi].size(), Cn.moracle);
            ZkmlTvKc2Plan* Pq = nullptr;
            const int rc = zkml_tv_kc2_zc_plan_create(&K2.st, &Pq);
            zkml_tv_kc2_zc_plan_destroy(Pq);
            CHECK(rc == ZC_ERR_PLAN, "kc2 Staggered with nf %u > k 6 refused (rc %d)", Cn.nf, rc);
            nref++;
            kc2_case_free(Cn);
        }
        // prove_dev: the work, proof and chain state off each other and off
        // what the prover reads
        Kc2Dev kd = kc2_dev_alloc(C.P);
        ZkmlTvKc2DevIO io = kd.io;
        io.proof = (uint64_t*)kd.work + 8;
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &io, 0) == ZC_ERR_IO, "kc2 proof inside the work refused");
        io = kd.io;
        io.tx = (ZkmlTvZcTx*)((char*)kd.work + 256);
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &io, 0) == ZC_ERR_IO, "kc2 chain state inside the work refused");
        io = kd.io;
        io.proof = C.dor[0];
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &io, 0) == ZC_ERR_IO, "kc2 proof over atom cells refused");
        io = kd.io;
        io.tx = (ZkmlTvZcTx*)(C.dor[C.mi] + C.K.homes[0]);
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &io, 0) == ZC_ERR_IO, "kc2 chain state over mask cells refused");
        io = kd.io;
        io.proof = (uint64_t*)C.P->dmem;
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &io, 0) == ZC_ERR_IO, "kc2 proof over plan memory refused");
        nref += 5;
        std::vector<uint64_t> pfc;
        ZkmlTvZcTx txc;
        CHECK(kc2_dev_prove(C.P, kd, kx_chain(KX[11].seed), pfc, txc) == 0, "kc2 io control proves");
        kc2_dev_free(kd);
        cudaFree(dz);
        cudaFree(dn);
        cudaFree(dt);
        kc2_case_free(C);
    }
    printf("SELF field_inputs=%u b3_lengths=8 fold=2x3x%" PRIu64 " kc2_refusals=%d ok=%ld bad=%ld\n", n, nfold, nref,
           g_ok, g_bad);
}

// ---- timing at k = 19 (524,288 rows) ----
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}
static void bench_form(int fi, int reps) {
    const int k = 19;
    ZkmlTvZcStatement s;
    ZcRun R;
    CHECK(form_stmt(fi, k, 0, s, R) == 0, "bench statement");
    const uint64_t seed = 0x2C00 + (uint64_t)(fi * 100 + k * 10);
    const Cols cols = form_wit(fi, k, seed);
    const std::vector<uint64_t> cells = form_cells(s, R, cols, seed ^ 0x6D61736BULL);
    const std::string root = cells_root(cells);
    const Ref* ref = nullptr;
    for (int i = 0; i < NREF; i++)
        if (REF[i].fi == fi && REF[i].k == k && REF[i].brk < 0) ref = &REF[i];
    const HTx t0 = test_chain(root);
    const ZkmlTvZcTx dt0 = to_dtx(t0);
    size_t free0, free1, total, free_min;
    CU(cudaDeviceSynchronize());
    CU(cudaMemGetInfo(&free0, &total));
    DevCase d = dev_alloc(R, cells);
    ZkmlTvZcTx* dtx0;
    CU(cudaMalloc(&dtx0, sizeof dt0));
    CU(cudaMemcpy(dtx0, &dt0, sizeof dt0, cudaMemcpyHostToDevice));
    CU(cudaMemGetInfo(&free1, &total));
    free_min = free1;
    cudaStream_t st;
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    std::vector<uint64_t> pf_ref(R.proof_words), pf(R.proof_words);
    for (int kind = 0; kind < 2; kind++) {
        for (int w = 0; w < 3; w++) {
            CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
            CHECK(zkml_tv_deg5_zc_prove_dev(&s, &d.io, kind, st) == 0, "bench warmup");
        }
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(pf_ref.data(), d.proof, 8 * R.proof_words, cudaMemcpyDeviceToHost));
        const std::string pd = words_digest(pf_ref.data(), pf_ref.size());
        CHECK(ref && pd == ref->proof, "bench proof equals Rust form=%s kind=%d", FORM[fi], kind);
        std::vector<double> ts, tg, th;
        int same = 0;
        for (int i = 0; i < reps; i++) {
            CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
            CU(cudaEventRecord(e0, st));
            const auto h0 = std::chrono::steady_clock::now();
            zkml_tv_deg5_zc_prove_dev(&s, &d.io, kind, st);
            CU(cudaEventRecord(e1, st));
            CU(cudaStreamSynchronize(st));
            const auto h1 = std::chrono::steady_clock::now();
            float ms;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            ts.push_back(ms);
            th.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count());
            CU(cudaMemcpy(pf.data(), d.proof, 8 * R.proof_words, cudaMemcpyDeviceToHost));
            same += pf == pf_ref;
        }
        cudaGraph_t graph;
        cudaGraphExec_t gx;
        CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        zkml_tv_deg5_zc_prove_dev(&s, &d.io, kind, st);
        CU(cudaStreamEndCapture(st, &graph));
        CU(cudaGraphInstantiate(&gx, graph, 0));
        size_t nn = 0;
        CU(cudaGraphGetNodes(graph, nullptr, &nn));
        for (int i = 0; i < reps + 2; i++) {
            CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
            CU(cudaEventRecord(e0, st));
            CU(cudaGraphLaunch(gx, st));
            CU(cudaEventRecord(e1, st));
            CU(cudaStreamSynchronize(st));
            float ms;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= 2) tg.push_back(ms);
            CU(cudaMemcpy(pf.data(), d.proof, 8 * R.proof_words, cudaMemcpyDeviceToHost));
            same += pf == pf_ref;
        }
        size_t fnow;
        CU(cudaMemGetInfo(&fnow, &total));
        if (fnow < free_min) free_min = fnow;
        CHECK(same == 2 * reps + 2, "bench proofs identical %d of %d", same, 2 * reps + 2);
        const uint32_t used = kind == 1 ? (uint32_t)KIND_GEN : R.kind;
        const double ms_s = median(ts), ms_g = median(tg);
        printf("BENCH form=%s k=%d rows=%llu plan=%s degs_first=%u degs_last=%u kind=%s reps=%d "
               "prove_ms_stream_med=%.4f min=%.4f prove_ms_graph_med=%.4f min=%.4f host_wall_ms_med=%.4f "
               "graph_nodes=%zu identical=%d/%d x17_graph_ms_D=%.3f x17_stream_ms_D=%.3f\n",
               FORM[fi], k, (unsigned long long)(1ULL << k), R.ngroups == 1 ? "Last" : "Staggered", R.degs[0],
               R.degs[k - 1], used == KIND_GEN ? "gen" : FORM[used - 1], reps, ms_s,
               *std::min_element(ts.begin(), ts.end()), ms_g, *std::min_element(tg.begin(), tg.end()), median(th), nn,
               same, 2 * reps + 2, 17.0 * ms_g, 17.0 * ms_s);
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(graph);
    }
    // phase split of 1 canonical proof (events between the ABI pieces)
    {
        cudaEvent_t ev[KMAX + 3];
        for (int i = 0; i < k + 3; i++) CU(cudaEventCreate(&ev[i]));
        CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
        CU(cudaEventRecord(ev[0], st));
        CHECK(zkml_tv_deg5_zc_begin_dev(&s, &d.io, 0, st) == 0, "begin_dev");
        CU(cudaEventRecord(ev[1], st));
        for (int j = 0; j < k; j++) {
            CHECK(zkml_tv_deg5_zc_round_dev(&s, &d.io, (uint32_t)j, 0, st) == 0, "round_dev");
            CU(cudaEventRecord(ev[2 + j], st));
        }
        CHECK(zkml_tv_deg5_zc_end_dev(&s, &d.io, st) == 0, "end_dev");
        CU(cudaEventRecord(ev[k + 2], st));
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(pf.data(), d.proof, 8 * R.proof_words, cudaMemcpyDeviceToHost));
        CHECK(pf == pf_ref || words_digest(pf.data(), pf.size()) == (ref ? ref->proof : ""),
              "begin + rounds + end equals prove_dev");
        float b, e, r0, r1, rest = 0;
        CU(cudaEventElapsedTime(&b, ev[0], ev[1]));
        CU(cudaEventElapsedTime(&r0, ev[1], ev[2]));
        CU(cudaEventElapsedTime(&r1, ev[2], ev[3]));
        for (int j = 2; j < k; j++) {
            float t;
            CU(cudaEventElapsedTime(&t, ev[1 + j], ev[2 + j]));
            rest += t;
        }
        CU(cudaEventElapsedTime(&e, ev[k + 1], ev[k + 2]));
        printf("SPLIT form=%s k=%d begin_ms=%.4f round0_ms=%.4f round1_ms=%.4f rounds2_%d_ms=%.4f end_ms=%.4f "
               "(stream, ABI pieces)\n",
               FORM[fi], k, b, r0, r1, k - 1, rest, e);
        for (int i = 0; i < k + 3; i++) cudaEventDestroy(ev[i]);
    }
    const double alloc_mib = (double)(R.bytes + 8 * cells.size() + 8 * R.proof_words + 2 * sizeof(ZkmlTvZcTx)) /
                             (1024.0 * 1024.0);
    printf("VRAM form=%s k=%d alloc_MiB_D=%.2f (work %.2f, cells %.2f) used_MiB_M=%.2f device_total_MiB=%.0f "
           "work_saved_by_half_A_MiB_D=%.2f\n",
           FORM[fi], k, alloc_mib, R.bytes / 1048576.0, 8.0 * cells.size() / 1048576.0,
           (double)(free0 - free_min) / 1048576.0, total / 1048576.0,
           8.0 * (R.nf + 1) * (R.sB - R.sA) / 1048576.0);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    cudaFree(dtx0);
    dev_free(d);
}

// kc2 timing on a planned case (C.P set; free0 read before its uploads):
// stream and graph medians, host verification of the timed proof (honest:
// sigma closes; else every atom opens and resid = eps C prod L1), phase
// split, the R-SC3 canary after the graph runs, and device memory.
static const uint64_t KC2_SEED19 = 0x6C19;
static void bench_kc2_case(Kc2Case& C, const HTx& t0, const char* name, bool honest, size_t free0, int reps) {
    const uint32_t k = C.k;
    size_t fnow, total, free_min;
    const ZkmlTvZcTx dt0 = to_dtx(t0);
    Kc2Dev d = kc2_dev_alloc(C.P);
    ZkmlTvZcTx* dtx0;
    CU(cudaMalloc(&dtx0, sizeof dt0));
    CU(cudaMemcpy(dtx0, &dt0, sizeof dt0, cudaMemcpyHostToDevice));
    CU(cudaMemGetInfo(&fnow, &total));
    free_min = fnow;
    cudaStream_t st;
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    std::vector<uint64_t> pf_ref(d.words), pf(d.words);
    for (int w = 0; w < 3; w++) {
        CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
        CHECK(zkml_tv_kc2_zc_prove_dev(C.P, &d.io, st) == 0, "bench kc2 warmup");
    }
    CU(cudaStreamSynchronize(st));
    CU(cudaMemcpy(pf_ref.data(), d.proof, 8 * d.words, cudaMemcpyDeviceToHost));
    ZkmlTvZcTx txr;
    CU(cudaMemcpy(&txr, d.tx, sizeof txr, cudaMemcpyDeviceToHost));
    const HKOut o = h_kc2_verify(C, t0, pf_ref);
    const HKClose cl = h_kc2_closings(C, o);
    bool hv = o.ok && cl.atoms_ok && tx_hex(txr) == hx(o.tx.s, 32);
    if (honest) {
        hv = hv && cl.sigma_ok;
    } else {
        E3 pred = e_mul(o.eps, h_kc2_gate_sum(C, o));
        for (uint32_t j = 0; j < k; j++) pred = e_mul(pred, h_l1(C.P->degs[j], o.r[j]));
        hv = hv && e_eq(pred, cl.resid);
    }
    CHECK(hv, "bench %s proof verifies on the host", name);
    std::vector<double> ts, tg, th;
    int same = 0;
    for (int i = 0; i < reps; i++) {
        CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
        CU(cudaEventRecord(e0, st));
        const auto h0 = std::chrono::steady_clock::now();
        zkml_tv_kc2_zc_prove_dev(C.P, &d.io, st);
        CU(cudaEventRecord(e1, st));
        CU(cudaStreamSynchronize(st));
        const auto h1 = std::chrono::steady_clock::now();
        float ms;
        CU(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms);
        th.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count());
        CU(cudaMemcpy(pf.data(), d.proof, 8 * d.words, cudaMemcpyDeviceToHost));
        same += pf == pf_ref;
    }
    cudaGraph_t graph;
    cudaGraphExec_t gx;
    CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int crc = zkml_tv_kc2_zc_prove_dev(C.P, &d.io, st);
    CU(cudaStreamEndCapture(st, &graph));
    CHECK(crc == 0, "kc2 graph capture rc=%d", crc);
    CU(cudaGraphInstantiate(&gx, graph, 0));
    size_t nn = 0;
    CU(cudaGraphGetNodes(graph, nullptr, &nn));
    for (int i = 0; i < reps + 2; i++) {
        CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
        CU(cudaEventRecord(e0, st));
        CU(cudaGraphLaunch(gx, st));
        CU(cudaEventRecord(e1, st));
        CU(cudaStreamSynchronize(st));
        float ms;
        CU(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 2) tg.push_back(ms);
        CU(cudaMemcpy(pf.data(), d.proof, 8 * d.words, cudaMemcpyDeviceToHost));
        same += pf == pf_ref;
    }
    CU(cudaMemGetInfo(&fnow, &total));
    if (fnow < free_min) free_min = fnow;
    canary(d.work, d.wb, "kc2 graph");
    CHECK(same == 2 * reps + 2, "bench %s proofs identical %d of %d", name, same, 2 * reps + 2);
    uint32_t dmin = 99, dmax = 0, dsum = 0;
    for (uint32_t j = 0; j < k; j++) {
        dmin = std::min(dmin, C.P->degs[j]);
        dmax = std::max(dmax, C.P->degs[j]);
        dsum += C.P->degs[j];
    }
    printf("BENCH_KC2 case=%s k=%u rows=%llu nf=%u ngates=%u nmono=%u nfac=%u nsel=%u plan=%u degs=%u..%u sum=%u "
           "reps=%d prove_ms_stream_med=%.4f min=%.4f prove_ms_graph_med=%.4f min=%.4f host_wall_ms_med=%.4f "
           "graph_nodes=%zu identical=%d/%d proof=%s host_verified=%d\n",
           name, k, (unsigned long long)(1ULL << k), C.nf, C.P->ng, C.P->nm, C.P->nfac, C.P->ns, C.P->plan, dmin,
           dmax, dsum, reps, median(ts), *std::min_element(ts.begin(), ts.end()), median(tg),
           *std::min_element(tg.begin(), tg.end()), median(th), nn, same, 2 * reps + 2,
           words_digest(pf_ref.data(), pf_ref.size()).c_str(), (int)hv);
    cudaGraphExecDestroy(gx);
    cudaGraphDestroy(graph);
    // phase split of 1 proof (events between the internal pieces)
    {
        cudaEvent_t ev[KMAX + 4];
        for (uint32_t i = 0; i < k + 4; i++) CU(cudaEventCreate(&ev[i]));
        CU(cudaMemcpyAsync(d.tx, dtx0, sizeof dt0, cudaMemcpyDeviceToDevice, st));
        CU(cudaEventRecord(ev[0], st));
        CHECK(kc2_begin(*C.P, &d.io, st) == 0, "kc2 begin");
        CU(cudaEventRecord(ev[1], st));
        for (uint32_t j = 0; j < k; j++) {
            CHECK(kc2_round(*C.P, &d.io, j, st) == 0, "kc2 round");
            CU(cudaEventRecord(ev[2 + j], st));
        }
        CHECK(kc2_end(*C.P, &d.io, st) == 0, "kc2 end");
        CU(cudaEventRecord(ev[k + 2], st));
        CHECK(zc_scrub(d.work, d.wb, st) == 0, "kc2 scrub");
        CU(cudaEventRecord(ev[k + 3], st));
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(pf.data(), d.proof, 8 * d.words, cudaMemcpyDeviceToHost));
        CHECK(pf == pf_ref, "kc2 pieces equal prove_dev");
        float b, r0, r1, e, sc, rest = 0;
        CU(cudaEventElapsedTime(&b, ev[0], ev[1]));
        CU(cudaEventElapsedTime(&r0, ev[1], ev[2]));
        CU(cudaEventElapsedTime(&r1, ev[2], ev[3]));
        for (uint32_t j = 2; j < k; j++) {
            float t;
            CU(cudaEventElapsedTime(&t, ev[1 + j], ev[2 + j]));
            rest += t;
        }
        CU(cudaEventElapsedTime(&e, ev[k + 1], ev[k + 2]));
        CU(cudaEventElapsedTime(&sc, ev[k + 2], ev[k + 3]));
        printf("SPLIT_KC2 case=%s k=%u begin_ms=%.4f round0_ms=%.4f round1_ms=%.4f rounds2_%u_ms=%.4f final_ms=%.4f "
               "scrub_ms=%.4f (stream, internal pieces)\n",
               name, k, b, r0, r1, k - 1, rest, e, sc);
        for (uint32_t i = 0; i < k + 4; i++) cudaEventDestroy(ev[i]);
    }
    double wit = 0;
    for (size_t i = 0; i < C.hor.size(); i++)
        if (i != C.mi) wit += 8.0 * C.hor[i].size();
    printf("VRAM_KC2 case=%s k=%u oracles_MiB_D=%.2f mask_oracle_MiB_D=%.4f plan_MiB_D=%.2f work_MiB_D=%.2f "
           "used_MiB_M=%.2f device_total_MiB=%.0f\n",
           name, k, wit / 1048576.0, 8.0 * C.hor[C.mi].size() / 1048576.0, C.P->dmem_bytes / 1048576.0,
           d.wb / 1048576.0, (double)(free0 - free_min) / 1048576.0, total / 1048576.0);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    cudaFree(dtx0);
    kc2_dev_free(d);
}
// k = 19, NF = 512 atoms, G = 750 gates (the run_kc2 shape and seed).
static void bench_kc2(int reps) {
    size_t free0, total;
    CU(cudaDeviceSynchronize());
    CU(cudaMemGetInfo(&free0, &total));
    Kc2Case C;
    kc2_gen(C, 19, 250, 194, 64, KC2_SEED19);
    uint64_t ms = KC2_SEED19 ^ 0x6D61736BULL;
    CHECK(kc2_case_up(C, [&]() { return sm_f(ms); }) == 0, "bench kc2 plan");
    bench_kc2_case(C, kc2_chain(C, KC2_SEED19), "nf512_g750", true, free0, reps);
    kc2_case_free(C);
}
// The chunk-16 MixedDecay statement (top slices, interval selectors) at k = 19.
static void bench_c16(const char* path, int reps) {
    size_t free0, total;
    CU(cudaDeviceSynchronize());
    CU(cudaMemGetInfo(&free0, &total));
    Kc2Case C;
    C16File F;
    const bool ld = kc2_c16_load(C, F, path);
    CHECK(ld, "bench c16 statement %s read", path);
    if (!ld) return;
    HRng mr = rng_seed(0xC16 ^ 0x6D61736BULL);
    CHECK(kc2_case_up(C, [&]() { return rng_b(mr); }) == 0, "bench c16 plan");
    bench_kc2_case(C, kx_chain(0xC16), "chunk16", false, free0, reps);
    kc2_case_free(C);
}

}  // namespace tv_zc_h

int main(int argc, char** argv) {
    using namespace tv_zc_h;
    const std::string mode = argc > 1 ? argv[1] : "kat";
    const int reps = argc > 2 ? atoi(argv[2]) : 30;
    const std::string c16_path = argc > 3 ? argv[3] : "c16_stmt.bin";
    cudaDeviceProp pr;
    CU(cudaGetDeviceProperties(&pr, 0));
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    printf("DEVICE name=\"%s\" cc=%d.%d sms=%d mem_MiB=%.0f driver=%d runtime=%d mode=%s\n", pr.name, pr.major,
           pr.minor, pr.multiProcessorCount, pr.totalGlobalMem / 1048576.0, drv, rt, mode.c_str());
    CHECK(pr.major == 9 && pr.minor == 0, "device is sm_90");
    hk_init();
    self_tests();
    kc2_b3_tests();
    rsc3_tests();
    const bool san = mode == "san";
    if (mode == "kat" || mode == "all" || san) {
        int rows = 0;
        for (int i = 0; i < NREF; i++) {
            if (san && REF[i].k > 10) continue;
            run_ref(REF[i], san);
            rows++;
        }
        for (int fi = 0; fi < 3; fi++) {
            run_plus1(fi, 10);
            if (!san) run_plus1(fi, 19);
        }
        // kc2 against the Rust kc2_x rows (pinned frame, top slices, intervals, tables)
        int kx_clean = 0;
        for (int i = 0; i < NKX; i++) {
            const long b0 = g_bad;
            run_kx(KX[i]);
            kx_clean += g_bad == b0;
        }
        printf("KC2X_PARITY rows=%d clean=%d\n", NKX, kx_clean);
        if (!san) run_c16(c16_path.c_str());
        // kc2 native: (k, groups, free atoms, bits): nf = free + bits + groups + 4
        run_kc2(6, 8, 6, 4, 0x6C06, true, false);
        run_kc2(8, 24, 12, 8, 0x6C08, true, false);
        run_kc2(10, 40, 24, 12, 0x6C0A, true, true);
        if (san) {
            run_kc2(8, 250, 194, 64, 0x6C18, true, false);
        } else {
            run_kc2(12, 250, 194, 64, 0x6C0C, true, false);
            run_kc2(19, 250, 194, 64, KC2_SEED19, true, true);
        }
        uint8_t o[32];
        hb3_hash((const uint8_t*)g_all.data(), g_all.size(), o);
        printf("TV_DEG5_ZC_DIGEST rows=%d all=%s\n", rows, hx(o, 32).c_str());
    }
    if (mode == "bench" || mode == "all") {
        for (int fi = 0; fi < 3; fi++) bench_form(fi, reps);
        bench_kc2(reps);
        bench_c16(c16_path.c_str(), reps);
    }
    printf("%s canaries=%ld dirty=%ld\n", g_canary_bad ? "TV_RSC3_CANARY FAIL" : "TV_RSC3_CANARY PASS", g_canary_ok,
           g_canary_bad);
    printf("%s checks_ok=%ld checks_bad=%ld\n", g_bad ? "TV_DEG5_ZC_KAT FAIL" : "TV_DEG5_ZC_KAT PASS", g_ok, g_bad);
    return g_bad ? 1 : 0;
}
#endif  // TV_DEG5_ZC_MAIN
