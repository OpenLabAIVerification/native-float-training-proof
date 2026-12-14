// Stage B.3 device-first prover pieces for O_head_bwd and Layer B3-L: the b3
// block zero-check (bzc) of zkml-reduction/src/fasr_next/b1_k17.rs on sm_90,
// and the O_head_bwd column, multiplicity and LogUp leaf packers.
// Author: Deepak Buddha
//
// 1. bzc prover (zkml_tv_b3_bzc_*). Relation: sum_x sum_g alpha^g W_g(x)
// P_g(F(x)) = 0 over 2^k rows, W_g = eq(tau, x) (Weight::Eq) or eq(tau[m..],
// x[m..]) (Weight::Low(m), a top slice of k - m bits). Atom a is a top slice
// of 2^m cells (row x reads cell x >> (k - m)) or, through an AtomRead, the
// column cell (x >> rot) | ((x & (2^rot - 1)) << (k - rot)) plus a public
// sparse addend. Masks as deg5_zc.rs form (b): atom a is F_a + m_a kappa(x_t)
// on its mask round t, the round blocks add S(x) = sum_j s_j(x_j). Wire: mu_t,
// the k rounds h(0), h(2), .., h(d_j), the finals A_a = F_a(r) - add_a(r) +
// m_a kappa(r_t). Every wire word, the chain state and the closings equal
// prove_bzc (and prove_deg5_zc for a deg5 statement) byte for byte.
// Transcript: the typed BLAKE3 chain of fasr_next/fs.rs on the device. The
// statement frames (b3/cast_stmt, b3/bzc_stmt, tv/zc_stmt, ...) are public
// bytes absorbed on the device first, so the arms of 1 oracle chain on 1
// stream with no host sync.
//
// Device pipeline of 1 proof (1 stream, graph capturable):
//   bz_k_setup  absorb the statement frames, k squeezes of tau, alpha, alpha^g
//   bz_k_eq     round-0 weight tables eq(tau[k - L..], .) of log L
//   bz_k_read   rotated reads into the work, bz_k_radd adds the addends
//   bz_k_masks  m_a, block sums, mu_t (msc/mu_t), eps (msc/eps)
//   round j     bz_k_fold (j >= 1), bz_k_eval<d_j, phase> (1 point at a time,
//               per-block partials), bz_k_finish (h, sc/round, sc/ch, fixed)
//   bz_k_amle   addend MLEs at the point, bz_k_final (finals, sc/finals)
//   then 1 memset zeroes the work (R-SC3), also on any launch error.
//
// 2. O_head_bwd packers (section 2 below): dlogits, the cast column expand
// (Lo, Hi, M0 and the copies into their oracle slots), the table
// multiplicities (index pass, then a warp bin-scan with no atomics), the HN0
// fixed-shift RNE pack, the Qle and TOh adapter of the norm witness, the
// LogUp challenges and the generic LogUp leaf evaluator.
//
// Constant flow (strict sass_taint): every field op is a PTX carry chain with
// borrow masks; secret compares are integer bit math behind an opaque
// barrier; loops, branches and addresses read public shapes, public
// descriptors and thread indices only; no local memory, float or MUFU op.
//
// CUDA errors: every launching entry refuses (BZ_ERR_LAUNCH) with an error
// pending on entry, and reports, never clears, an error of its own launches.
//
// Build (tv-build1, CUDA 12.9):
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -cubin -Xptxas -v -o b3_bzc_gpu.cubin b3_bzc_gpu.cu
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -DTV_B3_BZC_MAIN -o b3_bzc_kat b3_bzc_gpu.cu
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin b3_bzc_gpu.cubin
//   --sig 'bz_k_setup:ptr=0x210,0x218' --sig 'bz_k_eq:ptr=0x210,0x218'
//   --sig 'bz_k_read:ptr=0x210,0x218' --sig 'bz_k_radd:ptr=0x210'
//   --sig 'bz_k_masks:ptr=0x210,0x218,0x220,0x228'
//   --sig 'bz_k_eval:ptr=0x210,0x218,0x220,0x228,0x230,0x238'
//   --sig 'bz_k_fold:ptr=0x210,0x218,0x220,0x228,0x230,0x238'
//   --sig 'bz_k_finish:ptr=0x210,0x218,0x220,0x228,0x230'
//   --sig 'bz_k_amle:ptr=0x210' --sig 'bz_k_final:ptr=0x210,0x218,0x220,0x228'
//   --sig 'hp_k_dl:ptr=0x210,0x218' --sig 'hp_k_cast:ptr=0x210,0x218,0x220,0x228'
//   --sig 'hp_k_lu_idx:ptr=0x210,0x218' --sig 'hp_k_lu_bin:ptr=0x210,0x218'
//   --sig 'hp_k_lu_sum:ptr=0x210,0x218'
//   --sig 'hp_k_hn0:ptr=0x210,0x218,0x220,0x228'
//   --sig 'hp_k_qle:ptr=0x210,0x218,0x220,0x228,0x230,0x238'
//   --sig 'hp_k_lu_chal:ptr=0x210,0x218'
//   --sig 'hp_k_leaf:ptr=0x210,0x218,0x220,0x228'
//   --sig 'hp_k_tleaf:ptr=0x210,0x218,0x220,0x228'
// Harness: ./b3_bzc_kat [kat|bench|all] [reps]

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#define BZ_HD __host__ __device__ __forceinline__
#define BZ_DV __device__ __forceinline__
// Unroll hints in host-device code; the host compiler takes none.
#ifdef __CUDA_ARCH__
#define BZ_HD_UNROLL _Pragma("unroll")
#define BZ_HD_UNROLL1 _Pragma("unroll 1")
#else
#define BZ_HD_UNROLL
#define BZ_HD_UNROLL1
#endif
#define BZ_MAXREG 96

extern "C" {
// The chain state (s, idx) of fs.rs Blake3Chain; s[i] holds bytes 4i..4i+3.
typedef struct ZkmlTvBzcTx {
    uint32_t s[8];
    uint64_t idx;
} ZkmlTvBzcTx;
// Atom a: 2^log_size canonical cells from cell `offset` of `base` (ncells
// cells); offset is a multiple of 2^log_size.
typedef struct ZkmlTvBzcAtom {
    const uint64_t* base;
    uint64_t offset, ncells;
    uint32_t oracle;
    uint8_t log_size, pad[3];
} ZkmlTvBzcAtom;
// AtomRead of a column atom: row x reads scale * cell(x) + add(x); rot < k,
// scale canonical and nonzero, nadd addends (rows strictly rising below 2^k,
// canonical values); host arrays.
typedef struct ZkmlTvBzcRead {
    uint32_t atom, rot;
    uint64_t nadd, scale;
    const uint64_t* rows;
    const uint64_t* vals;
} ZkmlTvBzcRead;
// 1 absorb frame: tag (tag_len bytes, <= 64) and payload (host arrays).
typedef struct ZkmlTvBzcFrame {
    const uint8_t* tag;
    uint64_t tag_len;
    const uint8_t* payload;
    uint64_t len;
} ZkmlTvBzcFrame;
// The statement (host arrays). Gates in CSR form; gate_weight[g] indexes
// weights (0: Eq, 1 + m: Low(m)); mask_round[a] is atom a's mask round and
// degs the round degrees of the Rust plan (plan_create recomputes and
// compares them). bind 0 squeezes b3/bzc_tau, b3/bzc_alpha; 1 tv/zc_tau,
// tv/zc_alpha. Frames are absorbed in order before the first squeeze.
typedef struct ZkmlTvBzcStatement {
    uint32_t k, nf, ngates, nmono, nfac, nweight, nread, nframe, bind, pad;
    const uint32_t *gate_mono, *gate_weight, *mono_fac;
    const uint64_t* mono_coef;
    const uint32_t *fac_atom, *fac_exp;
    const uint64_t* weights;
    const ZkmlTvBzcAtom* atoms;
    const ZkmlTvBzcRead* reads;
    const uint32_t* mask_round;
    const uint32_t* degs;
    const uint64_t* mask_cells;
    uint64_t nmask, mask_oracle;
    const uint64_t *blocks, *homes;
    const ZkmlTvBzcFrame* frames;
} ZkmlTvBzcStatement;
typedef struct ZkmlTvBzcPlan ZkmlTvBzcPlan;
typedef struct ZkmlTvBzcDevIO {
    ZkmlTvBzcTx* tx;
    uint64_t* proof;
    void* work;
    size_t work_bytes;
} ZkmlTvBzcDevIO;
}

namespace tv_bzc {

constexpr uint64_t P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t EPS = 0xFFFFFFFFULL;
constexpr uint64_t HALFP = P >> 1;

constexpr int KMAX = 26, NF_MAX = 128, G_MAX = 1024, M_MAX = 8192, F_MAX = 32768, W_MAX = 16, R_MAX = 16;
constexpr int FR_MAX = 8, FMAX = 4, DMAX = 7, RDMIN = 3, GATE_DEG_MAX = 4;
constexpr int TPB = 256, MAXB = 1024;
constexpr uint32_t FRAME_BIG = 256u * 1024u;  // statement frames: 256 chunks
constexpr uint64_t ITEMS = 1ULL << 16;        // pairs x gate chunks per round (eval)
constexpr uint32_t NONE = 0xFFFFFFFFu;

enum { BZ_ERR_NULL = -1, BZ_ERR_FORM = -2, BZ_ERR_PLAN = -3, BZ_ERR_LAYOUT = -4,
       BZ_ERR_IO = -5, BZ_ERR_LONG = -6, BZ_ERR_LAUNCH = -7, BZ_ERR_ROUND = -8 };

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

BZ_HD uint64_t gl_add(uint64_t a, uint64_t b) {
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

BZ_HD uint64_t gl_sub(uint64_t a, uint64_t b) {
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
BZ_HD uint64_t gl_canon(uint64_t x) {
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

BZ_HD uint64_t gl_mul(uint64_t a, uint64_t b) {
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
BZ_HD uint64_t gl_sum3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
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
BZ_HD uint64_t kappa_int(uint64_t x) { return gl_sub(x, x * x); }

// ---------------------------------------------------------------------------
// E = GF(p^3), X^3 = 7
// ---------------------------------------------------------------------------

struct E3 {
    uint64_t c0, c1, c2;
};

BZ_HD E3 e3(uint64_t a, uint64_t b, uint64_t c) {
    E3 r;
    r.c0 = a;
    r.c1 = b;
    r.c2 = c;
    return r;
}
BZ_HD E3 e_zero() { return e3(0, 0, 0); }
BZ_HD E3 e_one() { return e3(1, 0, 0); }
BZ_HD E3 e_base(uint64_t a) { return e3(a, 0, 0); }
BZ_HD E3 e_add(E3 a, E3 b) { return e3(gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)); }
BZ_HD E3 e_sub(E3 a, E3 b) { return e3(gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)); }
BZ_HD E3 e_mulb(E3 a, uint64_t s) { return e3(gl_mul(a.c0, s), gl_mul(a.c1, s), gl_mul(a.c2, s)); }
BZ_HD E3 e_mul(E3 a, E3 b) {
    const uint64_t a1w = gl_mul(a.c1, 7), a2w = gl_mul(a.c2, 7);
    return e3(gl_sum3(a.c0, b.c0, a1w, b.c2, a2w, b.c1), gl_sum3(a.c0, b.c1, a.c1, b.c0, a2w, b.c2),
              gl_sum3(a.c0, b.c2, a.c1, b.c1, a.c2, b.c0));
}
BZ_HD E3 ld3(const uint64_t* q) { return e3(q[0], q[1], q[2]); }
BZ_HD void st3(uint64_t* q, E3 v) {
    q[0] = v.c0;
    q[1] = v.c1;
    q[2] = v.c2;
}
// 1 writer of q (c public) and no branch region: the others store to trash.
BZ_HD void st3_one(bool c, uint64_t* q, uint64_t* trash, E3 v) { st3(c ? q : trash, v); }
// c ? a : b by a word mask (no branch).
BZ_HD uint64_t w_sel(bool c, uint64_t a, uint64_t b) {
    const uint64_t m = 0ULL - (uint64_t)c;
    return (a & m) | (b & ~m);
}
BZ_HD E3 e_sel(bool c, E3 a, E3 b) { return e3(w_sel(c, a.c0, b.c0), w_sel(c, a.c1, b.c1), w_sel(c, a.c2, b.c2)); }
BZ_HD E3 e_and(E3 v, uint64_t m) { return e3(v.c0 & m, v.c1 & m, v.c2 & m); }

// Block coefficient C_e = c_{e,0} + c_{e,1} X + c_{e,2} X^2 + c_{e,3} X^3 of
// cells e + 2^ne t: s_j(y) = sum_e C_e y^e (block.rs cell_weight).
BZ_HD E3 blk_coef(const uint64_t* c, uint32_t ne, uint32_t e) {
    const uint32_t w = 1u << ne;
    return e3(gl_add(c[e], gl_mul(c[e + 3u * w], 7)), c[e + w], c[e + 2u * w]);
}
// s_j(x) at an integer node; exponents past 2^ne - 1 read cell 0 (dropped).
BZ_HD E3 blk_at(const uint64_t* c, uint32_t ne, uint64_t x) {
    const uint32_t w = 1u << ne;
    E3 acc = e_zero();
    BZ_HD_UNROLL1
    for (int e = 7; e >= 0; e--) {
        const bool in = (uint32_t)e < w;
        const E3 t = e_add(e_mulb(acc, x), blk_coef(c, ne, in ? (uint32_t)e : 0u));
        acc = e_sel(in, t, acc);
    }
    return acc;
}
// s_j(y) at y in E.
BZ_HD E3 blk_eval(const uint64_t* c, uint32_t ne, E3 y) {
    const uint32_t w = 1u << ne;
    E3 acc = e_zero();
    BZ_HD_UNROLL1
    for (int e = 7; e >= 0; e--) {
        const bool in = (uint32_t)e < w;
        const E3 t = e_add(e_mul(acc, y), blk_coef(c, ne, in ? (uint32_t)e : 0u));
        acc = e_sel(in, t, acc);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// BLAKE3 (compress on both sides; host reference hasher for KATs and keys)
// ---------------------------------------------------------------------------

constexpr uint32_t B3_CHUNK_START = 1u, B3_CHUNK_END = 2u, B3_PARENT = 4u, B3_ROOT = 8u;
constexpr uint32_t B3_DKC = 32u, B3_DKM = 64u;

BZ_HD uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

#define BZ_G(a, b, c, d, x, y)      \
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

BZ_HD void b3_iv(uint32_t o[8]) {
    o[0] = 0x6A09E667u; o[1] = 0xBB67AE85u; o[2] = 0x3C6EF372u; o[3] = 0xA54FF53Au;
    o[4] = 0x510E527Fu; o[5] = 0x9B05688Cu; o[6] = 0x1F83D9ABu; o[7] = 0x5BE0CD19u;
}

BZ_HD void b3_compress(const uint32_t cv[8], const uint32_t mi[16], uint64_t ctr, uint32_t blen, uint32_t flags,
                       uint32_t out[16]) {
    uint32_t m0 = mi[0], m1 = mi[1], m2 = mi[2], m3 = mi[3], m4 = mi[4], m5 = mi[5], m6 = mi[6], m7 = mi[7];
    uint32_t m8 = mi[8], m9 = mi[9], m10 = mi[10], m11 = mi[11], m12 = mi[12], m13 = mi[13], m14 = mi[14], m15 = mi[15];
    uint32_t v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
    uint32_t v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
    uint32_t v12 = (uint32_t)ctr, v13 = (uint32_t)(ctr >> 32), v14 = blen, v15 = flags;
    BZ_HD_UNROLL
    for (int r = 0; r < 7; r++) {
        BZ_G(v0, v4, v8, v12, m0, m1);
        BZ_G(v1, v5, v9, v13, m2, m3);
        BZ_G(v2, v6, v10, v14, m4, m5);
        BZ_G(v3, v7, v11, v15, m6, m7);
        BZ_G(v0, v5, v10, v15, m8, m9);
        BZ_G(v1, v6, v11, v12, m10, m11);
        BZ_G(v2, v7, v8, v13, m12, m13);
        BZ_G(v3, v4, v9, v14, m14, m15);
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
BZ_HD uint64_t le256(const uint32_t d[8]) {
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
#define BZ_CTX "fasr-zkml 2026-11-06 spec-v1 transcript "

struct Tag {
    uint32_t n;
    uint8_t b[64];
};
struct Keys {
    uint32_t ab[8], ch[8], ra[8];
};

static inline Tag mk_tag(const char* s) {
    Tag t;
    memset(&t, 0, sizeof t);
    t.n = (uint32_t)strlen(s);
    memcpy(t.b, s, t.n);
    return t;
}
static inline void mk_keys(Keys* k) {
    hb3_ctx_key(BZ_CTX "absorb", k->ab);
    hb3_ctx_key(BZ_CTX "challenge", k->ch);
    hb3_ctx_key(BZ_CTX "ratchet", k->ra);
}

// ---------------------------------------------------------------------------
// Device transcript
// ---------------------------------------------------------------------------

// Frame byte `pos` >= 32: kind || tl || tag || u64 lenf || tail, 0 past len.
// Every source is read at a clamped index and picked by selects.
template <class F>
BZ_DV uint32_t fbyte(uint32_t pos, uint32_t kind, const Tag& tag, uint64_t lenf, uint32_t len, F tail) {
    const uint32_t tl = tag.n, hdr = 42u + tl;
    const uint32_t bt = tag.b[(pos - 34u) & 63u];
    const uint32_t bl = (uint32_t)(lenf >> (8u * ((pos - 34u - tl) & 7u))) & 0xFFu;
    const uint32_t bp = tail((pos >= hdr && pos < len) ? pos - hdr : 0u);
    uint32_t b = pos < len ? bp : 0u;
    b = pos < hdr ? bl : b;
    b = pos < 34u + tl ? bt : b;
    b = pos == 33u ? tl : b;
    b = pos == 32u ? kind : b;
    return b;
}

BZ_DV uint32_t pick8(const uint32_t s[8], uint32_t i) {
    uint32_t v = s[0];
#pragma unroll
    for (uint32_t q = 1; q < 8u; q++) v = i == q ? s[q] : v;
    return v;
}

// Frame word w: s (words 0..7), then the bytes above.
template <class F>
BZ_DV uint32_t fword(uint32_t w, const uint32_t s[8], uint32_t kind, const Tag& tag, uint64_t lenf, uint32_t len,
                     F tail) {
    uint32_t v = 0;
#pragma unroll
    for (uint32_t q = 0; q < 4u; q++) v |= fbyte(4u * w + q, kind, tag, lenf, len, tail) << (8u * q);
    return w < 8u ? pick8(s, w & 7u) : v;
}

// derive_key material hash of 1 chunk (len <= 1024), words from word(w). nbu
// is a uniform block count >= this frame's; later blocks are dropped.
template <class W>
BZ_DV void hash_frame(const uint32_t key[8], uint32_t len, uint32_t nbu, W word, uint32_t out[8]) {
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

// The chain state, held in registers and equal on every thread.
struct Ch {
    uint32_t s[8];
    uint64_t idx;
};
BZ_DV Ch ch_load(const ZkmlTvBzcTx* tx) {
    Ch c;
#pragma unroll
    for (int i = 0; i < 8; i++) c.s[i] = tx->s[i];
    c.idx = tx->idx;
    return c;
}
// Every thread stores the same words.
BZ_DV void ch_store(ZkmlTvBzcTx* tx, const Ch& c) {
#pragma unroll
    for (int i = 0; i < 8; i++) tx->s[i] = c.s[i];
    tx->idx = c.idx;
}

// s = derive_key(absorb, s || 0xA5 || tl || tag || u64 plen || payload) for a
// frame of 1 chunk: words built into s_buf, then hashed by every thread.
template <class F>
BZ_DV void absorb1(Ch& ch, const uint32_t* key, uint32_t* s_buf, const Tag& tag, uint32_t plen, F pay) {
    const uint32_t len = 42u + tag.n + plen;
    const uint32_t nb = (len + 63u) >> 6, nw = nb << 4;
#pragma unroll 1
    for (uint32_t w0 = 0; w0 < nw; w0 += blockDim.x) {
        const uint32_t w = w0 + threadIdx.x;
        s_buf[w] = fword(w, ch.s, 0xA5u, tag, plen, len, pay);
    }
    __syncthreads();
    uint32_t kk[8];
#pragma unroll
    for (int i = 0; i < 8; i++) kk[i] = key[i];
    hash_frame(kk, len, nb, [&](uint32_t w) -> uint32_t { return s_buf[w]; }, ch.s);
    __syncthreads();
}

// Multi-chunk absorb of a frame of len bytes (<= blockDim KiB), words from
// word(w) (words past len are 0; s comes from ch): thread c hashes chunk c
// (clamped past the last), then a level-by-level parent pass (an odd last node
// carried up), BLAKE3's left-balanced tree. s_cv: 2 blockDim rows of 8 words.
template <class W>
BZ_DV void absorb_tree(Ch& ch, const uint32_t* key, uint32_t (*s_cv)[8], uint32_t len, W word) {
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const uint32_t nch = (len + 1023u) >> 10;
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
            for (int i = 0; i < 16; i++) m[i] = word((c << 8) + 16u * b + (uint32_t)i);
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

// 1 challenge in E, equal on every thread (blockDim a multiple of 32). The 4
// frames (coordinates u32 i = 0, 1, 2 under the challenge key, the ratchet)
// are built into s_sq (128 words) first; in each warp lanes 0..2 hash the
// coordinate frames and the other lanes the ratchet frame, then shuffles hand
// the coordinates and lane 3's ratchet to all.
BZ_DV E3 squeeze3(Ch& ch, const Keys& K, const Tag& tag, uint32_t* s_sq) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t idx = ch.idx;
#pragma unroll 1
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) {
        const uint32_t f = i >> 5, ci = f < 3u ? f : 0u;
        const uint32_t len = 50u + tag.n + (f < 3u ? 4u : 0u);
        auto tail = [&](uint32_t t) -> uint32_t {
            const uint32_t bi = (uint32_t)(idx >> (8u * (t & 7u))) & 0xFFu;
            const uint32_t bc = (ci >> (8u * ((t - 8u) & 3u))) & 0xFFu;
            return t < 8u ? bi : bc;
        };
        s_sq[i] = fword(i & 31u, ch.s, 0x5Au, tag, 0, len, tail);
    }
    __syncthreads();
    const bool coord = lane < 3u;
    const uint32_t f = coord ? lane : 3u;
    const uint32_t len = 50u + tag.n + (coord ? 4u : 0u);
    const uint32_t nbu = (54u + tag.n + 63u) >> 6;
    uint32_t kk[8], o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) kk[i] = coord ? K.ch[i] : K.ra[i];
    hash_frame(kk, len, nbu, [&](uint32_t w) -> uint32_t { return s_sq[(f << 5) + (w & 31u)]; }, o);
    __syncthreads();
    const uint64_t c = le256(o);
    E3 r;
    r.c0 = __shfl_sync(0xFFFFFFFFu, c, 0);
    r.c1 = __shfl_sync(0xFFFFFFFFu, c, 1);
    r.c2 = __shfl_sync(0xFFFFFFFFu, c, 2);
#pragma unroll
    for (int i = 0; i < 8; i++) ch.s[i] = __shfl_sync(0xFFFFFFFFu, o[i], 3);
    ch.idx = idx + 1u;
    return r;
}

// Warp sums: equal on every lane (all), lane 0 (sum).
BZ_DV E3 warp_all(E3 v) {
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
BZ_DV E3 warp_sum(E3 v) {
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

// ~0 if b + tid < n, else 0. Opaque and redone per use, so no predicate lives
// across a pair body.
BZ_DV uint64_t live_mask(uint64_t b, uint32_t tid, uint64_t n) {
    uint64_t m;
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u64 x;\n\tcvt.u64.u32 x, %2;\n\tadd.u64 x, x, %1;\n\t"
        "setp.lt.u64 p, x, %3;\n\tselp.b64 %0, -1, 0, p;\n\t}"
        : "=l"(m)
        : "l"(b), "r"(tid), "l"(n));
    return m;
}
// st3(q, v) only if b + tid < n: predicated stores, no branch region.
BZ_DV void st3_if_lt(uint64_t b, uint32_t tid, uint64_t n, uint64_t* q, E3 v) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u64 x, a;\n\tcvt.u64.u32 x, %1;\n\tadd.u64 x, x, %0;\n\t"
        "setp.lt.u64 p, x, %2;\n\tcvta.to.global.u64 a, %3;\n\t@p st.global.u64 [a], %4;\n\t"
        "@p st.global.u64 [a+8], %5;\n\t@p st.global.u64 [a+16], %6;\n\t}"
        :
        : "l"(b), "r"(tid), "l"(n), "l"(q), "l"(v.c0), "l"(v.c1), "l"(v.c2)
        : "memory");
}
// 1 word store only if b + tid < n.
BZ_DV void st1_if_lt(uint64_t b, uint32_t tid, uint64_t n, uint64_t* q, uint64_t v) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .u64 x, a;\n\tcvt.u64.u32 x, %1;\n\tadd.u64 x, x, %0;\n\t"
        "setp.lt.u64 p, x, %2;\n\tcvta.to.global.u64 a, %3;\n\t@p st.global.u64 [a], %4;\n\t}"
        :
        : "l"(b), "r"(tid), "l"(n), "l"(q), "l"(v)
        : "memory");
}

// ===========================================================================
// 1. bzc prover
// ===========================================================================

struct BzState {
    uint64_t tau[KMAX][3], r[KMAX][3], eps[3], fixed[3], suffix[KMAX + 1][3];
    uint64_t apow[G_MAX][3], m[NF_MAX][3], amle[R_MAX][3];
    uint64_t trash[TPB][3];  // per-thread sink of st3_one
};

// Table t: atoms 0..nf-1, then 1 weight table per distinct weight. An atom
// reads base cells at delta bytes from its base (the anchor, or the read
// buffers when rd); a weight's round-0 table sits offW words past w0. T_j
// lives in B (odd j) or A (even j >= 2) at offB / offA words.
struct BzTab {
    uint64_t delta, offB, offA, home, offW;
    uint32_t kind, m, t, rd;  // kind 0 atom, 1 weight; m: log size; t: mask round or NONE
    uint32_t rix, pad;        // read index of an atom with a read, else NONE
};
struct BzGate {
    uint32_t m0, m1, w, ag;  // monomials [m0, m1); weight table; alpha power (original gate index)
    uint32_t base0, pad;     // round 0 in the base field
};
struct BzMono {
    uint32_t f0, f1, cls, pad;  // factors [f0, f1); coef 0: in E, 1: +1, 2: -1, 3: in the base field
};
struct BzFac {
    uint32_t atom, exp;
};
struct BzRd {
    uint64_t delta, off;  // source column bytes from the anchor; buffer words from rdb
    uint64_t a0, a1;      // addends [a0, a1) in the plan arrays
    uint64_t scale;       // public, canonical
    uint32_t rot, pad;
};

struct SetupP {
    Keys keys;
    Tag t_tau, t_alpha;
    uint32_t k, nframe;
    uint32_t flen[FR_MAX];
    uint64_t foff[FR_MAX];  // body words from the frame array
};
struct EqP {
    uint32_t k, t0;
};
struct ReadP {
    uint32_t k, pad;
};
struct MaskP {
    Keys keys;
    Tag t_mu, t_eps;
    uint32_t k, nf;
    uint64_t boff[KMAX];
    uint32_t ne[KMAX];
};
struct EvalP {
    uint64_t n_pairs;
    uint32_t j, ng, inB, gsz, k, pad;
};
struct FoldP {
    uint64_t n_out;
    uint32_t j, srcB, dstB, k;
};
struct FinishP {
    Keys keys;
    Tag t_round, t_ch;
    uint32_t k, j, d, ne, nb, pad;
    uint64_t boff, poff;
};
struct AmleP {
    uint32_t k, pad;
};
struct FinalP {
    Keys keys;
    Tag t_fin;
    uint32_t k, nf, inB, pad;
    uint64_t poff;
};

BZ_DV const uint64_t* at_bytes(const uint8_t* base, uint64_t delta) {
    return reinterpret_cast<const uint64_t*>(reinterpret_cast<uintptr_t>(base) + delta);
}

// Statement frames, the tau and alpha squeezes, alpha^g (10-bit square and
// multiply, own slots). Frame f is s || body; its words sit at fr + foff[f]
// (words 0..7 a zero slot for s, zero padded to the frame's last chunk), so
// every load address is public and only the value is picked.
__global__ void __maxnreg__(BZ_MAXREG) bz_k_setup(ZkmlTvBzcTx* tx, BzState* S, const uint32_t* __restrict__ fr,
                                                     const __grid_constant__ SetupP p) {
    __shared__ uint32_t s_cv[2 * TPB][8];
    __shared__ uint32_t s_sq[128];
    const uint32_t tid = threadIdx.x;
    Ch ch = ch_load(tx);
#pragma unroll 1
    for (uint32_t f = 0; f < p.nframe; f++) {
        const uint32_t* fw = fr + p.foff[f];
        absorb_tree(ch, p.keys.ab, s_cv, 32u + p.flen[f], [&](uint32_t w) -> uint32_t {
            const uint32_t m = fw[w];
            return w < 8u ? pick8(ch.s, w) : m;
        });
    }
#pragma unroll 1
    for (uint32_t i = 0; i < p.k; i++) {
        const E3 t = squeeze3(ch, p.keys, p.t_tau, s_sq);
        if (tid == 0u) st3(S->tau[i], t);
    }
    const E3 al = squeeze3(ch, p.keys, p.t_alpha, s_sq);
#pragma unroll 1
    for (int u = 0; u < G_MAX / TPB; u++) {
        const uint32_t g = tid + (uint32_t)(TPB * u);
        E3 pw = e_one(), b = al;
#pragma unroll 1
        for (int q = 0; q < 10; q++) {
            pw = e_sel((g >> q) & 1u, e_mul(pw, b), pw);
            b = e_mul(b, b);
        }
        st3(S->apow[g], pw);
    }
    if (tid == 0u) ch_store(tx, ch);
}

// Round-0 weight table blockIdx.y: eq(tau[k - L ..], y) for every y < 2^L,
// bit i of y against tau[k - L + i] (8 rows per thread, 3 doubling levels).
__global__ void __launch_bounds__(TPB) bz_k_eq(const BzState* S, uint64_t* w0, const BzTab* __restrict__ tt,
                                               const __grid_constant__ EqP p) {
    __shared__ E3 s_t[KMAX], s_u[KMAX];
    const uint32_t tid = threadIdx.x;
    const BzTab T = tt[p.t0 + blockIdx.y];
    const uint32_t L = T.m, s0 = p.k - T.m;
    if (tid < L) {
        const E3 t = ld3(S->tau[s0 + tid]);
        s_t[tid] = t;
        s_u[tid] = e_sub(e_one(), t);
    }
    __syncthreads();
    uint64_t* o = w0 + T.offW;
    const uint64_t n = 1ULL << L;
    if (L < 3u) {
        if (blockIdx.x == 0u && tid < n) {
            E3 e = e_one();
#pragma unroll 1
            for (uint32_t i = 0; i < L; i++) e = e_mul(e, ((tid >> i) & 1u) ? s_t[i] : s_u[i]);
            st3(o + 3u * tid, e);
        }
        return;
    }
    const uint64_t ngrp = n >> 3;
    for (uint64_t g = (uint64_t)blockIdx.x * TPB + tid; g < ngrp; g += (uint64_t)gridDim.x * TPB) {
        E3 hi = e_one();
#pragma unroll 1
        for (uint32_t i = 3; i < L; i++) hi = e_mul(hi, ((g >> (i - 3u)) & 1u) ? s_t[i] : s_u[i]);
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
        uint64_t* q = o + 24u * g;
#pragma unroll
        for (int b = 0; b < 8; b++) st3(q + 3 * b, v[b]);
    }
}

// Read blockIdx.y: row x takes scale * cell (x>>r) | ((x & (2^r-1)) << (k-r)).
__global__ void __launch_bounds__(TPB) bz_k_read(const uint8_t* __restrict__ anchor, uint64_t* rdb,
                                                 const BzRd* __restrict__ rt, const __grid_constant__ ReadP p) {
    const BzRd R = rt[blockIdx.y];
    const uint64_t* src = at_bytes(anchor, R.delta);
    uint64_t* dst = rdb + R.off;
    const uint64_t n = 1ULL << p.k, lo = (1ULL << R.rot) - 1u;
    const uint32_t up = p.k - R.rot;
    for (uint64_t x = (uint64_t)blockIdx.x * TPB + threadIdx.x; x < n; x += (uint64_t)gridDim.x * TPB)
        dst[x] = gl_mul(R.scale, src[(x >> R.rot) | ((x & lo) << up)]);
}

// The public addends of read blockIdx.y onto its buffer (rows distinct).
__global__ void __launch_bounds__(TPB) bz_k_radd(uint64_t* rdb, const BzRd* __restrict__ rt,
                                                 const uint64_t* __restrict__ arow, const uint64_t* __restrict__ aval) {
    const BzRd R = rt[blockIdx.y];
    uint64_t* dst = rdb + R.off;
    for (uint64_t i = R.a0 + (uint64_t)blockIdx.x * TPB + threadIdx.x; i < R.a1; i += (uint64_t)gridDim.x * TPB)
        dst[arow[i]] = gl_add(dst[arow[i]], aval[i]);
}

__global__ void __launch_bounds__(64) bz_k_masks(ZkmlTvBzcTx* tx, BzState* S, const uint64_t* mcells, uint64_t* proof,
                                                 const BzTab* __restrict__ tt, const __grid_constant__ MaskP p) {
    __shared__ uint32_t s_buf[64];
    __shared__ uint32_t s_sq[128];
    __shared__ E3 s_01[64];
    const uint32_t tid = threadIdx.x;
    Ch ch = ch_load(tx);
    // home values m_a (own slots; a past nf reads atom 0's home and is never used)
#pragma unroll 1
    for (uint32_t a0 = 0; a0 < p.nf; a0 += 64u) {
        const uint32_t a = a0 + tid;
        const uint64_t* h = mcells + tt[a < p.nf ? a : 0u].home;
        if (a < (uint32_t)NF_MAX) st3(S->m[a], e3(gl_add(h[0], gl_mul(h[3], 7)), h[1], h[2]));
    }
    {
        const uint32_t j = tid < p.k ? tid : 0u;
        const uint64_t* c = mcells + p.boff[j];
        s_01[tid] = e_add(blk_at(c, p.ne[j], 0), blk_at(c, p.ne[j], 1));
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
    absorb1(ch, p.keys.ab, s_buf, p.t_mu, 24u,
            [&](uint32_t i) -> uint32_t { return (uint32_t)(proof[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 eps = squeeze3(ch, p.keys, p.t_eps, s_sq);
    if (tid == 0u) {
        st3(S->eps, eps);
        ch_store(tx, ch);
    }
}

// The points x_q = 0, 2, 3, .., D of a round (q < D).
BZ_HD constexpr uint64_t pt_x(int q) { return q == 0 ? 0u : (uint64_t)q + 1u; }

// Entries (i0, i1) of pair i of a table of log size m on round j: a table
// constant in x_j (j + m < k) reads entry i >> (k - j - m - 1) twice.
BZ_DV void pair_idx(uint32_t m, uint32_t j, uint32_t k, uint64_t i, uint64_t& i0, uint64_t& i1) {
    const bool cst = j + m < k;
    const uint32_t sh = cst ? k - j - m - 1u : 0u;
    i0 = cst ? i >> sh : 2u * i;
    i1 = cst ? i0 : i0 + 1u;
}

// Pair i of table T on round j: base cells or the round-0 weights (PH 0), or
// T_j (PH 1).
template <int PH>
BZ_DV void tab_pair(const uint8_t* anchor, const uint8_t* rdb, const uint64_t* tb, const uint64_t* w0, const BzTab& T,
                    uint32_t j, uint32_t k, uint32_t inB, uint64_t i, E3& v0, E3& v1) {
    uint64_t i0, i1;
    pair_idx(T.m, j, k, i, i0, i1);
    if (PH == 0) {
        if (T.kind == 0u) {
            const uint64_t* c = at_bytes(T.rd ? rdb : anchor, T.delta);
            v0 = e_base(c[i0]);
            v1 = e_base(c[i1]);
        } else {
            const uint64_t* c = w0 + T.offW;
            v0 = ld3(c + 3u * i0);
            v1 = ld3(c + 3u * i1);
        }
    } else {
        const uint64_t* c = tb + (inB ? T.offB : T.offA);
        v0 = ld3(c + 3u * i0);
        v1 = ld3(c + 3u * i1);
    }
}

BZ_DV E3 at_x(E3 v0, E3 v1, uint64_t x) { return e_add(v0, e_mulb(e_sub(v1, v0), x)); }
BZ_DV E3 e_pow(E3 v, uint32_t e) {
    E3 w = v;
#pragma unroll 1
    for (uint32_t u = 1; u < e; u++) w = e_mul(w, v);
    return w;
}
BZ_DV uint64_t b_pow(uint64_t v, uint32_t e) {
    uint64_t w = v;
#pragma unroll 1
    for (uint32_t u = 1; u < e; u++) w = gl_mul(w, v);
    return w;
}

// Gate G at x on pair i of round j (E path): sum_m coef_m prod_f (atom at x
// + [t_a = j] m_a kappa(x))^e.
template <int PH>
BZ_DV E3 gate_e(const uint8_t* anchor, const uint8_t* rdb, const uint64_t* tb, const uint64_t* w0, const BzState* S,
                const BzMono* mt, const BzFac* ft, const BzTab* tt, const uint64_t* ct, const BzGate& G, uint32_t j,
                uint32_t k, uint32_t inB, uint64_t i, uint64_t x, uint64_t kx) {
    E3 ga = e_zero();
#pragma unroll 1
    for (uint32_t m = G.m0; m < G.m1; m++) {
        const BzMono M = mt[m];
        E3 tv = e_one();
#pragma unroll 1
        for (uint32_t f = M.f0; f < M.f1; f++) {
            const BzFac F = ft[f];
            const BzTab T = tt[F.atom];
            E3 v0, v1;
            tab_pair<PH>(anchor, rdb, tb, w0, T, j, k, inB, i, v0, v1);
            E3 v = at_x(v0, v1, x);
            if (T.t == j) v = e_add(v, e_mulb(ld3(S->m[F.atom]), kx));
            tv = e_mul(tv, e_pow(v, F.exp));
        }
        if (M.cls == 1u) ga = e_add(ga, tv);
        else if (M.cls == 2u) ga = e_sub(ga, tv);
        else if (M.cls == 3u) ga = e_add(ga, e_mulb(tv, ct[3u * m]));
        else ga = e_add(ga, e_mul(tv, ld3(ct + 3u * m)));
    }
    return ga;
}

// Gate G at x on pair i of round 0 in the base field (no atom masked on round
// 0, base coefficients).
BZ_DV uint64_t gate_b(const uint8_t* anchor, const uint8_t* rdb, const BzMono* mt, const BzFac* ft, const BzTab* tt,
                      const uint64_t* ct, const BzGate& G, uint32_t k, uint64_t i, uint64_t x) {
    uint64_t gb = 0;
#pragma unroll 1
    for (uint32_t m = G.m0; m < G.m1; m++) {
        const BzMono M = mt[m];
        uint64_t tv = 1;
#pragma unroll 1
        for (uint32_t f = M.f0; f < M.f1; f++) {
            const BzFac F = ft[f];
            const BzTab T = tt[F.atom];
            const uint64_t* c = at_bytes(T.rd ? rdb : anchor, T.delta);
            uint64_t i0, i1;
            pair_idx(T.m, 0u, k, i, i0, i1);
            const uint64_t v0 = c[i0], v1 = c[i1];
            const uint64_t v = gl_add(v0, gl_mul(gl_sub(v1, v0), x));
            tv = gl_mul(tv, b_pow(v, F.exp));
        }
        if (M.cls == 1u) gb = gl_add(gb, tv);
        else if (M.cls == 2u) gb = gl_sub(gb, tv);
        else gb = gl_add(gb, gl_mul(ct[3u * m], tv));
    }
    return gb;
}

// Round j: per pair i and point x_q, sum_g alpha^g W_g(x_q) G_g(x_q) into
// per-block partials. Gates come sorted by weight table: the gates of 1
// weight sum into `inner`, weighed once per run. blockIdx.y picks a chunk of
// gates, so the late rounds with few pairs still fill the GPU. 1 point at a
// time keeps the registers low; the per-thread sums sit in shared memory.
template <int D, int PH>
__global__ void __maxnreg__(BZ_MAXREG) bz_k_eval(const uint8_t* __restrict__ anchor, const uint8_t* __restrict__ rdb,
                                                 const uint64_t* __restrict__ tb, const uint64_t* __restrict__ w0,
                                                 const BzState* __restrict__ S, uint64_t* __restrict__ part,
                                                 const BzGate* __restrict__ gt, const BzMono* __restrict__ mt,
                                                 const BzFac* __restrict__ ft, const BzTab* __restrict__ tt,
                                                 const uint64_t* __restrict__ ct, const __grid_constant__ EvalP p) {
    __shared__ E3 s_acc[D][TPB];
    __shared__ E3 s_red[TPB / 32];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (int q = 0; q < D; q++) s_acc[q][tid] = e_zero();
    const uint64_t step = (uint64_t)gridDim.x * TPB;
    // no min(): ptxas fuses it to VIADDMNMX
    const uint32_t g0 = blockIdx.y * p.gsz;
    const uint32_t g1 = blockIdx.y + 1u == gridDim.y ? p.ng : g0 + p.gsz;
    // block-uniform trips; a lane past n_pairs adds 0
    for (uint64_t b = (uint64_t)blockIdx.x * TPB; b < p.n_pairs; b += step) {
        const uint64_t i = b + tid < p.n_pairs ? b + tid : b;
#pragma unroll 1
        for (int q = 0; q < D; q++) {
            const uint64_t x = pt_x(q), kx = kappa_int(x);
            E3 tot = e_zero(), inner = e_zero();
            uint32_t cw = gt[g0].w;
#pragma unroll 1
            for (uint32_t g = g0; g < g1; g++) {
                const BzGate G = gt[g];
                if (G.w != cw) {
                    E3 a0, a1;
                    tab_pair<PH>(anchor, rdb, tb, w0, tt[cw], p.j, p.k, p.inB, i, a0, a1);
                    tot = e_add(tot, e_mul(at_x(a0, a1, x), inner));
                    inner = e_zero();
                    cw = G.w;
                }
                if (PH == 0 && G.base0) {
                    const uint64_t gb = gate_b(anchor, rdb, mt, ft, tt, ct, G, p.k, i, x);
                    if (G.ag == 0u) inner.c0 = gl_add(inner.c0, gb);
                    else inner = e_add(inner, e_mulb(ld3(S->apow[G.ag]), gb));
                } else {
                    const E3 gv = gate_e<PH>(anchor, rdb, tb, w0, S, mt, ft, tt, ct, G, p.j, p.k, p.inB, i, x, kx);
                    inner = G.ag == 0u ? e_add(inner, gv) : e_add(inner, e_mul(ld3(S->apow[G.ag]), gv));
                }
            }
            E3 a0, a1;
            tab_pair<PH>(anchor, rdb, tb, w0, tt[cw], p.j, p.k, p.inB, i, a0, a1);
            tot = e_add(tot, e_mul(at_x(a0, a1, x), inner));
            const uint64_t lm = live_mask(b, tid, p.n_pairs);
            s_acc[q][tid] = e_add(s_acc[q][tid], e_and(tot, lm));
        }
    }
    // per-warp sums, then thread 0 adds the 8 (no shuffle under a lane branch)
#pragma unroll 1
    for (int q = 0; q < D; q++) {
        const E3 v = warp_sum(s_acc[q][tid]);
        if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
        __syncthreads();
        if (tid == 0u) {
            E3 u = s_red[0];
#pragma unroll
            for (int w = 1; w < TPB / 32; w++) u = e_add(u, s_red[w]);
            st3(part + 3u * (((uint64_t)blockIdx.y * gridDim.x + blockIdx.x) * D + q), u);
        }
        __syncthreads();
    }
}

// T_j = T_{j-1}(r_{j-1}, .) for table blockIdx.y, plus m_a kappa(r_{j-1}) on
// an atom masked on round j - 1. j = 1 reads the base cells and the round-0
// weights; a table constant in x_{j-1} (j - 1 + m < k) keeps its 2^m entries.
__global__ void __launch_bounds__(TPB) bz_k_fold(const uint8_t* __restrict__ anchor, const uint8_t* __restrict__ rdb,
                                                 const uint64_t* __restrict__ src, uint64_t* __restrict__ dst,
                                                 const uint64_t* __restrict__ w0, const BzState* __restrict__ S,
                                                 const BzTab* __restrict__ tt, const __grid_constant__ FoldP p) {
    const uint32_t t = blockIdx.y;
    const BzTab T = tt[t];
    const E3 r = ld3(S->r[p.j - 1u]);
    E3 add = e_zero();
    if (T.kind == 0u && T.t == p.j - 1u) add = e_mul(ld3(S->m[t]), e_mul(r, e_sub(e_one(), r)));
    const bool cst = p.j - 1u + T.m < p.k;
    const uint64_t n = cst ? (1ULL << T.m) : p.n_out;
    uint64_t* o = dst + (p.dstB ? T.offB : T.offA);
    // block-uniform trips; a lane past n reads entry b and stores nothing
    for (uint64_t b = (uint64_t)blockIdx.x * TPB; b < n; b += (uint64_t)gridDim.x * TPB) {
        const uint64_t i = b + threadIdx.x < n ? b + threadIdx.x : b;
        E3 f;
        if (p.j == 1u && T.kind == 0u) {
            const uint64_t* c = at_bytes(T.rd ? rdb : anchor, T.delta);
            if (cst) f = e_base(c[i]);
            else f = e_add(e_base(c[2u * i]), e_mulb(r, gl_sub(c[2u * i + 1u], c[2u * i])));
        } else {
            const uint64_t* c = p.j == 1u ? w0 + T.offW : src + (p.srcB ? T.offB : T.offA);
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

__global__ void __maxnreg__(BZ_MAXREG) bz_k_finish(ZkmlTvBzcTx* tx, BzState* S, const uint64_t* part,
                                                   const uint64_t* mcells, uint64_t* proof,
                                                   const __grid_constant__ FinishP p) {
    __shared__ uint32_t s_buf[TPB];
    __shared__ uint32_t s_sq[128];
    __shared__ E3 s_red[TPB];
    const uint32_t tid = threadIdx.x;
    Ch ch = ch_load(tx);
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
        s_red[tid] = warp_all(v);
        __syncthreads();
        E3 g = e_zero();
#pragma unroll
        for (int w = 0; w < TPB / 32; w++) g = e_add(g, s_red[32 * w]);
        __syncthreads();
        const uint64_t x = q == 0u ? 0u : q + 1u;
        const E3 h = e_add(e_add(e_mul(eps, g), e_mulb(e_add(fixed, blk_at(cb, p.ne, x)), pw)), later);
        st3_one(tid == 0u, msg + 3u * q, S->trash[tid], h);
    }
    __syncthreads();
    absorb1(ch, p.keys.ab, s_buf, p.t_round, 24u * p.d,
            [&](uint32_t i) -> uint32_t { return (uint32_t)(msg[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    const E3 r = squeeze3(ch, p.keys, p.t_ch, s_sq);
    const E3 fx = e_add(fixed, blk_eval(cb, p.ne, r));
    if (tid == 0u) {
        st3(S->r[p.j], r);
        st3(S->fixed, fx);
        ch_store(tx, ch);
    }
}

// Addend MLE of read blockIdx.x at the point r: sum fe(v) eq(r, row).
__global__ void __launch_bounds__(TPB) bz_k_amle(BzState* S, const BzRd* __restrict__ rt,
                                                 const uint64_t* __restrict__ arow, const uint64_t* __restrict__ aval,
                                                 const __grid_constant__ AmleP p) {
    __shared__ E3 s_red[TPB / 32];
    const uint32_t tid = threadIdx.x;
    const BzRd R = rt[blockIdx.x];
    E3 acc = e_zero();
#pragma unroll 1
    for (uint64_t i = R.a0 + tid; i < R.a1; i += TPB) {
        const uint64_t row = arow[i];
        E3 e = e_one();
#pragma unroll 1
        for (uint32_t q = 0; q < p.k; q++) {
            const E3 rq = ld3(S->r[q]);
            e = e_mul(e, ((row >> q) & 1u) ? rq : e_sub(e_one(), rq));
        }
        acc = e_add(acc, e_mulb(e, aval[i]));
    }
    acc = warp_sum(acc);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        E3 u = s_red[0];
#pragma unroll
        for (int w = 1; w < TPB / 32; w++) u = e_add(u, s_red[w]);
        st3(S->amle[blockIdx.x], u);
    }
}

// Masked finals A_a = T_{k-1}[a](r_{k-1}) - add_a(r) (+ m_a kappa(r_{k-1}) on
// round k - 1 atoms; earlier mask terms are in the tables), then sc/finals.
__global__ void __maxnreg__(BZ_MAXREG) bz_k_final(ZkmlTvBzcTx* tx, BzState* S, const uint64_t* tab, uint64_t* proof,
                                                 const BzTab* __restrict__ tt, const __grid_constant__ FinalP p) {
    __shared__ uint32_t s_cv[2 * 64][8];
    const uint32_t tid = threadIdx.x;
    Ch ch = ch_load(tx);
    const E3 r = ld3(S->r[p.k - 1u]);
    const E3 kr = e_mul(r, e_sub(e_one(), r));
    uint64_t* fin = proof + p.poff;
#pragma unroll 1
    for (uint32_t a0 = 0; a0 < p.nf; a0 += 64u) {
        const uint32_t a = a0 + tid, ac = a < p.nf ? a : p.nf - 1u;
        const BzTab T = tt[ac];
        const uint64_t* c = tab + (p.inB ? T.offB : T.offA);
        const E3 x0 = ld3(c), x1 = ld3(c + (T.m == 0u ? 0u : 3u));
        const E3 mk = e_sel(T.t == p.k - 1u, e_mul(ld3(S->m[ac]), kr), e_zero());
        const E3 am = e_sel(T.rix != NONE, ld3(S->amle[T.rix != NONE ? T.rix : 0u]), e_zero());
        const E3 v = e_sub(e_add(e_add(x0, e_mul(r, e_sub(x1, x0))), mk), am);
        st3_one(a < p.nf, fin + 3u * a, S->trash[tid], v);
    }
    __syncthreads();
    const Tag tg = p.t_fin;
    const uint32_t plen = 24u * p.nf, len = 42u + tg.n + plen;
    absorb_tree(ch, p.keys.ab, s_cv, len, [&](uint32_t w) -> uint32_t {
        return fword(w, ch.s, 0xA5u, tg, plen, len,
                     [&](uint32_t i) -> uint32_t { return (uint32_t)(fin[i >> 3] >> (8u * (i & 7u))) & 0xFFu; });
    });
    if (tid == 0u) ch_store(tx, ch);
}

}  // namespace tv_bzc

struct ZkmlTvBzcPlan {
    uint32_t k, nf, ng, nm, nfac, nw, nr, ntab, bind;
    uint32_t degs[tv_bzc::KMAX], ne[tv_bzc::KMAX], poff[tv_bzc::KMAX], proof_words;
    tv_bzc::Keys keys;
    const uint8_t* anchor;
    const uint64_t* mcells;
    uint64_t boff[tv_bzc::KMAX];
    uint32_t nframe;
    uint32_t flen[tv_bzc::FR_MAX];
    uint64_t foff[tv_bzc::FR_MAX];
    size_t o_w0, o_rd, o_a, o_b, o_part, bytes;
    void* dmem;
    size_t dmem_bytes;
    tv_bzc::BzGate* d_gate;
    tv_bzc::BzMono* d_mono;
    tv_bzc::BzFac* d_fac;
    tv_bzc::BzTab* d_tab;
    tv_bzc::BzRd* d_rd;
    uint64_t *d_coef, *d_arow, *d_aval;
    uint32_t* d_frame;
    std::vector<tv_bzc::BzTab> tab;
    std::vector<tv_bzc::BzGate> gate;
    std::vector<tv_bzc::BzMono> mono;
    std::vector<tv_bzc::BzFac> fac;
    std::vector<tv_bzc::BzRd> rd;
    std::vector<uint64_t> coef, arow, aval;
    std::vector<uint32_t> frame, t_of;
    const void* abase[tv_bzc::NF_MAX];
    uint64_t acells[tv_bzc::NF_MAX], nmask;
};

namespace tv_bzc {

typedef unsigned __int128 u128;
struct Span {
    u128 a, b;
};
static inline Span span_of(const void* p, u128 bytes) {
    const u128 a = (uintptr_t)p;
    return Span{a, a + bytes};
}
static inline bool meet(const Span& x, const Span& y) { return x.a < y.b && y.a < x.b; }
static inline uint32_t block_cells(uint32_t d) { return d <= 3u ? 16u : 32u; }

// Round degrees under mask rounds t_of (deg5_zc.rs round_degree): per round,
// 1 + the largest sum e (1 + [t_a = j]) over the monomials, at least RDMIN;
// a weight adds nothing (W_g is multilinear).
static int round_degs(const ZkmlTvBzcStatement& s, const uint32_t* t_of, uint32_t* degs) {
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
        if (degs[j] > (uint32_t)DMAX) return BZ_ERR_PLAN;
    return 0;
}

static int resolve(const ZkmlTvBzcStatement& s, ZkmlTvBzcPlan& P) {
    if (s.k < 2u || s.k > (uint32_t)KMAX || s.nf < 1u || s.nf > (uint32_t)NF_MAX || s.ngates < 1u ||
        s.ngates > (uint32_t)G_MAX || s.nmono < s.ngates || s.nmono > (uint32_t)M_MAX || s.nfac > (uint32_t)F_MAX ||
        s.nweight < 1u || s.nweight > (uint32_t)W_MAX || s.nread > (uint32_t)R_MAX || s.nframe > (uint32_t)FR_MAX ||
        s.bind > 1u)
        return BZ_ERR_FORM;
    if (!s.gate_mono || !s.gate_weight || !s.mono_fac || !s.mono_coef || (s.nfac && (!s.fac_atom || !s.fac_exp)) ||
        !s.weights || !s.atoms || (s.nread && !s.reads) || !s.mask_round || !s.degs || !s.mask_cells || !s.blocks ||
        !s.homes || (s.nframe && !s.frames))
        return BZ_ERR_NULL;
    if (s.gate_mono[0] != 0u || s.gate_mono[s.ngates] != s.nmono || s.mono_fac[0] != 0u ||
        s.mono_fac[s.nmono] != s.nfac)
        return BZ_ERR_FORM;
    for (uint32_t g = 0; g < s.ngates; g++)
        if (s.gate_mono[g + 1] <= s.gate_mono[g] || s.gate_weight[g] >= s.nweight) return BZ_ERR_FORM;
    for (uint32_t m = 0; m < s.nmono; m++) {
        const uint32_t f0 = s.mono_fac[m], f1 = s.mono_fac[m + 1];
        if (f1 < f0 || f1 - f0 > (uint32_t)FMAX) return BZ_ERR_FORM;
        for (int c = 0; c < 3; c++)
            if (s.mono_coef[3 * m + c] >= tv_bzc::P) return BZ_ERR_FORM;
        uint32_t deg = 0;
        for (uint32_t f = f0; f < f1; f++) {
            const uint32_t a = s.fac_atom[f], e = s.fac_exp[f];
            if (a >= s.nf || e == 0u || e > (uint32_t)GATE_DEG_MAX) return BZ_ERR_FORM;
            for (uint32_t h = f0; h < f; h++)
                if (s.fac_atom[h] == a) return BZ_ERR_FORM;
            deg += e;
        }
        if (deg > (uint32_t)GATE_DEG_MAX) return BZ_ERR_FORM;
    }
    // weights: Eq (0) or Low(m) (1 + m, 1 <= m <= k); every weight used, no 2 equal
    std::vector<uint8_t> used(s.nweight, 0);
    for (uint32_t g = 0; g < s.ngates; g++) used[s.gate_weight[g]] = 1;
    for (uint32_t w = 0; w < s.nweight; w++) {
        const uint64_t v = s.weights[w];
        if (!used[w] || (v != 0u && (v < 2u || v > 1u + (uint64_t)s.k))) return BZ_ERR_FORM;
        for (uint32_t u = 0; u < w; u++)
            if (s.weights[u] == v) return BZ_ERR_FORM;
    }
    // mask rounds and round degrees: equal to the Rust plan
    P.t_of.assign(s.nf, 0);
    for (uint32_t a = 0; a < s.nf; a++) {
        if (s.mask_round[a] >= s.k) return BZ_ERR_PLAN;
        P.t_of[a] = s.mask_round[a];
    }
    int rc = round_degs(s, P.t_of.data(), P.degs);
    if (rc) return rc;
    for (uint32_t j = 0; j < s.k; j++)
        if (P.degs[j] != s.degs[j]) return BZ_ERR_PLAN;
    // layout (deg5_zc.rs ZcLayout::check): every region aligned to its size,
    // no 2 regions of 1 oracle overlapping, each inside its buffer
    if (s.mask_oracle > 0xFFFFFFFFull) return BZ_ERR_LAYOUT;
    struct LSpan {
        uint64_t o, a, b;
    };
    std::vector<LSpan> ls;
    auto region = [&](uint64_t o, uint64_t at, uint64_t len, uint64_t ncells) -> int {
        if (at % len != 0u || at > ~0ULL - len) return BZ_ERR_LAYOUT;
        if ((u128)at + len > (u128)ncells) return BZ_ERR_LAYOUT;
        ls.push_back({o, at, at + len});
        return 0;
    };
    for (uint32_t a = 0; a < s.nf; a++) {
        const ZkmlTvBzcAtom& A = s.atoms[a];
        if (!A.base) return BZ_ERR_NULL;
        if (A.log_size > s.k) return BZ_ERR_LAYOUT;
        if ((rc = region(A.oracle, A.offset, 1ULL << A.log_size, A.ncells))) return rc;
    }
    for (uint32_t j = 0; j < s.k; j++) {
        if ((rc = region(s.mask_oracle, s.blocks[j], block_cells(P.degs[j]), s.nmask))) return rc;
        P.boff[j] = s.blocks[j];
        P.ne[j] = P.degs[j] <= 3u ? 2u : 3u;
    }
    for (uint32_t a = 0; a < s.nf; a++)
        if ((rc = region(s.mask_oracle, s.homes[a], 4u, s.nmask))) return rc;
    std::sort(ls.begin(), ls.end(), [](const LSpan& x, const LSpan& y) {
        return x.o != y.o ? x.o < y.o : (x.a != y.a ? x.a < y.a : x.b < y.b);
    });
    for (size_t i = 1; i < ls.size(); i++)
        if (ls[i].o == ls[i - 1].o && ls[i].a < ls[i - 1].b) return BZ_ERR_LAYOUT;
    // reads: column atoms, strictly rising, rot < k, rows rising below 2^k
    const uint64_t n = 1ULL << s.k;
    P.rd.clear();
    P.arow.clear();
    P.aval.clear();
    std::vector<uint32_t> rix(s.nf, NONE);
    for (uint32_t q = 0; q < s.nread; q++) {
        const ZkmlTvBzcRead& R = s.reads[q];
        if (R.atom >= s.nf || s.atoms[R.atom].log_size != s.k || R.rot >= s.k || (q && R.atom <= s.reads[q - 1].atom))
            return BZ_ERR_FORM;
        if (R.nadd && (!R.rows || !R.vals)) return BZ_ERR_NULL;
        if (R.scale == 0u || R.scale >= tv_bzc::P || (R.rot == 0u && R.nadd == 0u && R.scale == 1u)) return BZ_ERR_FORM;
        BzRd d;
        memset(&d, 0, sizeof d);
        d.rot = R.rot;
        d.scale = R.scale;
        d.a0 = P.arow.size();
        for (uint64_t i = 0; i < R.nadd; i++) {
            if (R.rows[i] >= n || (i && R.rows[i] <= R.rows[i - 1]) || R.vals[i] >= tv_bzc::P) return BZ_ERR_FORM;
            P.arow.push_back(R.rows[i]);
            P.aval.push_back(R.vals[i]);
        }
        d.a1 = P.arow.size();
        d.off = (uint64_t)q * n;
        P.rd.push_back(d);
        rix[R.atom] = q;
    }
    // frames: a 32-byte zero slot for s, then body = 0xA5 || tl || tag || u64
    // len || payload, zero padded to the frame's last chunk
    P.frame.clear();
    P.nframe = s.nframe;
    for (uint32_t f = 0; f < s.nframe; f++) {
        const ZkmlTvBzcFrame& F = s.frames[f];
        if (!F.tag || F.tag_len == 0u || F.tag_len > 64u || (F.len && !F.payload)) return BZ_ERR_NULL;
        if (F.len > (uint64_t)FRAME_BIG) return BZ_ERR_LONG;
        const uint64_t blen = 10u + F.tag_len + F.len;
        if (32u + blen > (uint64_t)FRAME_BIG) return BZ_ERR_LONG;
        std::vector<uint8_t> body(32, 0);
        body.push_back(0xA5u);
        body.push_back((uint8_t)F.tag_len);
        body.insert(body.end(), F.tag, F.tag + F.tag_len);
        for (int i = 0; i < 8; i++) body.push_back((uint8_t)(F.len >> (8 * i)));
        if (F.len) body.insert(body.end(), F.payload, F.payload + F.len);
        const uint64_t nch = (32u + blen + 1023u) / 1024u;
        body.resize(nch * 1024u, 0);
        P.foff[f] = P.frame.size();
        P.flen[f] = (uint32_t)blen;
        for (size_t i = 0; i < body.size(); i += 4)
            P.frame.push_back((uint32_t)body[i] | ((uint32_t)body[i + 1] << 8) | ((uint32_t)body[i + 2] << 16) |
                              ((uint32_t)body[i + 3] << 24));
    }
    mk_keys(&P.keys);
    P.bind = s.bind;
    // proof layout, tables, work layout
    P.k = s.k;
    P.nf = s.nf;
    P.ng = s.ngates;
    P.nm = s.nmono;
    P.nfac = s.nfac;
    P.nw = s.nweight;
    P.nr = s.nread;
    P.ntab = s.nf + s.nweight;
    uint32_t w = 3;
    for (uint32_t j = 0; j < s.k; j++) {
        P.poff[j] = w;
        w += 3u * P.degs[j];
    }
    P.proof_words = w + 3u * s.nf;
    P.anchor = reinterpret_cast<const uint8_t*>(s.atoms[0].base);
    P.mcells = s.mask_cells;
    P.nmask = s.nmask;
    for (uint32_t a = 0; a < s.nf; a++) {
        P.abase[a] = s.atoms[a].base;
        P.acells[a] = s.atoms[a].ncells;
    }
    // T_j of a table of log size m holds min(2^m, 2^(k-j)) entries: B (odd j)
    // at most n/2, A (even j >= 2) at most n/4. Weight w at offW past w0.
    P.tab.assign(P.ntab, BzTab{});
    uint64_t wB = 0, wA = 0, wW = 0;
    for (uint32_t t = 0; t < P.ntab; t++) {
        BzTab& T = P.tab[t];
        memset(&T, 0, sizeof T);
        T.t = NONE;
        T.rix = NONE;
        if (t < s.nf) {
            const ZkmlTvBzcAtom& A = s.atoms[t];
            T.kind = 0;
            T.m = A.log_size;
            T.t = P.t_of[t];
            T.home = s.homes[t];
            if (rix[t] != NONE) {
                T.rd = 1;
                T.rix = rix[t];
                T.delta = 8u * P.rd[rix[t]].off;
                P.rd[rix[t]].delta = (uint64_t)((uintptr_t)A.base + 8u * (uintptr_t)A.offset - (uintptr_t)P.anchor);
            } else {
                T.delta = (uint64_t)((uintptr_t)A.base + 8u * (uintptr_t)A.offset - (uintptr_t)P.anchor);
            }
        } else {
            const uint64_t v = s.weights[t - s.nf];
            T.kind = 1;
            T.m = v == 0u ? s.k : s.k - (uint32_t)(v - 1u);
            T.offW = wW;
            wW += 3ULL << T.m;
        }
        const uint64_t len = 1ULL << T.m;
        T.offB = wB;
        T.offA = wA;
        wB += 3u * std::min(len, n >> 1);
        wA += 3u * std::min(len, n >> 2);
    }
    P.mono.assign(s.nmono, BzMono{});
    for (uint32_t m = 0; m < s.nmono; m++) {
        const uint64_t* c = s.mono_coef + 3 * m;
        BzMono& M = P.mono[m];
        M.f0 = s.mono_fac[m];
        M.f1 = s.mono_fac[m + 1];
        M.pad = 0;
        M.cls = (c[1] | c[2]) ? 0u : (c[0] == 1u ? 1u : (c[0] == tv_bzc::P - 1u ? 2u : 3u));
    }
    // gates sorted by weight table (stable): alpha^g keeps the original g
    std::vector<uint32_t> ord(s.ngates);
    for (uint32_t g = 0; g < s.ngates; g++) ord[g] = g;
    std::stable_sort(ord.begin(), ord.end(),
                     [&](uint32_t a, uint32_t b) { return s.gate_weight[a] < s.gate_weight[b]; });
    P.gate.assign(s.ngates, BzGate{});
    for (uint32_t q = 0; q < s.ngates; q++) {
        const uint32_t g = ord[q];
        BzGate& G = P.gate[q];
        G.m0 = s.gate_mono[g];
        G.m1 = s.gate_mono[g + 1];
        G.w = s.nf + s.gate_weight[g];
        G.ag = g;
        G.pad = 0;
        G.base0 = 1;
        for (uint32_t m = G.m0; m < G.m1; m++) {
            if (P.mono[m].cls == 0u) G.base0 = 0;
            for (uint32_t f = s.mono_fac[m]; f < s.mono_fac[m + 1]; f++)
                if (P.t_of[s.fac_atom[f]] == 0u) G.base0 = 0;
        }
    }
    P.fac.assign(s.nfac, BzFac{});
    for (uint32_t f = 0; f < s.nfac; f++) P.fac[f] = BzFac{s.fac_atom[f], s.fac_exp[f]};
    P.coef.assign(s.mono_coef, s.mono_coef + 3 * (size_t)s.nmono);
    auto up = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
    P.o_w0 = up(sizeof(BzState));
    P.o_rd = P.o_w0 + up(8ULL * wW);
    P.o_a = P.o_rd + up(8ULL * n * s.nread);
    P.o_b = P.o_a + up(8ULL * wA);
    P.o_part = P.o_b + up(8ULL * wB);
    P.bytes = P.o_part + 8ULL * MAXB * DMAX * 3;
    return 0;
}

// Plan memory: gates, monomials, factors, tables, coefficients, reads, addends
// and frame bodies. Synchronous: plan_create returns with the uploads done.
static int upload(ZkmlTvBzcPlan& P) {
    auto up = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
    const size_t bg = sizeof(BzGate) * P.gate.size(), bm = sizeof(BzMono) * P.mono.size();
    const size_t bf = sizeof(BzFac) * (P.fac.size() + 1), bt = sizeof(BzTab) * P.tab.size();
    const size_t bc = 8 * P.coef.size(), br = sizeof(BzRd) * (P.rd.size() + 1);
    const size_t ba = 8 * (P.arow.size() + 1), bv = 8 * (P.aval.size() + 1), bfr = 4 * (P.frame.size() + 1);
    const size_t total = up(bg) + up(bm) + up(bf) + up(bt) + up(bc) + up(br) + up(ba) + up(bv) + up(bfr);
    if (cudaMalloc(&P.dmem, total) != cudaSuccess) {
        P.dmem = nullptr;
        return BZ_ERR_IO;
    }
    P.dmem_bytes = total;
    char* b = (char*)P.dmem;
    P.d_gate = (BzGate*)b;
    P.d_mono = (BzMono*)(b += up(bg));
    P.d_fac = (BzFac*)(b += up(bm));
    P.d_tab = (BzTab*)(b += up(bf));
    P.d_coef = (uint64_t*)(b += up(bt));
    P.d_rd = (BzRd*)(b += up(bc));
    P.d_arow = (uint64_t*)(b += up(br));
    P.d_aval = (uint64_t*)(b += up(ba));
    P.d_frame = (uint32_t*)(b += up(bv));
    auto put = [](void* d, const void* h, size_t n) { return n == 0 || cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) == cudaSuccess; };
    bool ok = cudaMemset(P.dmem, 0, total) == cudaSuccess;
    ok = ok && put(P.d_gate, P.gate.data(), bg) && put(P.d_mono, P.mono.data(), bm);
    ok = ok && put(P.d_fac, P.fac.data(), bf - sizeof(BzFac)) && put(P.d_tab, P.tab.data(), bt);
    ok = ok && put(P.d_coef, P.coef.data(), bc) && put(P.d_rd, P.rd.data(), br - sizeof(BzRd));
    ok = ok && put(P.d_arow, P.arow.data(), ba - 8) && put(P.d_aval, P.aval.data(), bv - 8);
    ok = ok && put(P.d_frame, P.frame.data(), bfr - 4);
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    std::vector<uint32_t>().swap(P.frame);
    return ok ? 0 : BZ_ERR_IO;
}

struct Ptrs {
    BzState* S;
    uint64_t *w0, *rd, *A, *B, *part;
    uint64_t* T(uint32_t j) const { return (j & 1u) ? B : A; }  // T_j, j >= 1
};
static Ptrs ptrs_of(const ZkmlTvBzcPlan& P, void* work) {
    char* base = (char*)work;
    Ptrs q;
    q.S = (BzState*)base;
    q.w0 = (uint64_t*)(base + P.o_w0);
    q.rd = (uint64_t*)(base + P.o_rd);
    q.A = (uint64_t*)(base + P.o_a);
    q.B = (uint64_t*)(base + P.o_b);
    q.part = (uint64_t*)(base + P.o_part);
    return q;
}

// A pending or sticky CUDA error is reported, not cleared.
static inline int launched() { return cudaPeekAtLastError() == cudaSuccess ? 0 : BZ_ERR_LAUNCH; }
static inline int pending() { return launched(); }
static inline unsigned grid_of(uint64_t n, uint64_t cap) {
    uint64_t g = (n + TPB - 1) / TPB;
    if (g < 1) g = 1;
    if (g > cap) g = cap;
    return (unsigned)g;
}

// R-SC3: zero the secret scratch on the stream (graph capturable). A pending
// or sticky CUDA error is reported, not cleared.
static int scrub(void* work, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return pending();
    if (!work) return BZ_ERR_NULL;
    if (cudaMemsetAsync(work, 0, bytes, stream) != cudaSuccess) return BZ_ERR_LAUNCH;
    return cudaPeekAtLastError() == cudaSuccess ? 0 : BZ_ERR_LAUNCH;
}
#ifdef TV_B3_BZC_MAIN
static bool g_plant_skip_scrub = false;     // harness only: the R-SC3 canary must catch the skip
static uint32_t g_plant_fail = 0xFFFFFFFFu;  // harness only: round j fails past the checks
#define BZ_SCRUB_ON (!tv_bzc::g_plant_skip_scrub)
#else
#define BZ_SCRUB_ON true
#endif

static int begin(const ZkmlTvBzcPlan& P, const ZkmlTvBzcDevIO* io, cudaStream_t st) {
    const Ptrs q = ptrs_of(P, io->work);
    if (cudaMemsetAsync(q.S, 0, sizeof(BzState), st) != cudaSuccess) return BZ_ERR_LAUNCH;
    SetupP sp;
    memset(&sp, 0, sizeof sp);
    sp.keys = P.keys;
    sp.t_tau = mk_tag(P.bind ? "tv/zc_tau" : "b3/bzc_tau");
    sp.t_alpha = mk_tag(P.bind ? "tv/zc_alpha" : "b3/bzc_alpha");
    sp.k = P.k;
    sp.nframe = P.nframe;
    for (uint32_t f = 0; f < P.nframe; f++) {
        sp.flen[f] = P.flen[f];
        sp.foff[f] = P.foff[f];
    }
    bz_k_setup<<<1, TPB, 0, st>>>(io->tx, q.S, P.d_frame, sp);
    EqP ep;
    ep.k = P.k;
    ep.t0 = P.nf;
    bz_k_eq<<<dim3(grid_of((1ULL << P.k) >> 3, 4096), P.nw), TPB, 0, st>>>(q.S, q.w0, P.d_tab, ep);
    if (P.nr) {
        ReadP rp;
        rp.k = P.k;
        rp.pad = 0;
        bz_k_read<<<dim3(grid_of(1ULL << P.k, 4096), P.nr), TPB, 0, st>>>(P.anchor, q.rd, P.d_rd, rp);
        bz_k_radd<<<dim3(64, P.nr), TPB, 0, st>>>(q.rd, P.d_rd, P.d_arow, P.d_aval);
    }
    MaskP mp;
    memset(&mp, 0, sizeof mp);
    mp.keys = P.keys;
    mp.t_mu = mk_tag("msc/mu_t");
    mp.t_eps = mk_tag("msc/eps");
    mp.k = P.k;
    mp.nf = P.nf;
    for (uint32_t j = 0; j < P.k; j++) {
        mp.boff[j] = P.boff[j];
        mp.ne[j] = P.ne[j];
    }
    bz_k_masks<<<1, 64, 0, st>>>(io->tx, q.S, P.mcells, io->proof, P.d_tab, mp);
    return launched();
}

template <int D>
static void go_eval(int ph, dim3 nb, cudaStream_t st, const ZkmlTvBzcPlan& P, const uint64_t* tb, const Ptrs& q,
                    const EvalP& ep) {
    const uint8_t* rdb = reinterpret_cast<const uint8_t*>(q.rd);
    if (ph == 0)
        bz_k_eval<D, 0><<<nb, TPB, 0, st>>>(P.anchor, rdb, tb, q.w0, q.S, q.part, P.d_gate, P.d_mono, P.d_fac, P.d_tab,
                                            P.d_coef, ep);
    else
        bz_k_eval<D, 1><<<nb, TPB, 0, st>>>(P.anchor, rdb, tb, q.w0, q.S, q.part, P.d_gate, P.d_mono, P.d_fac, P.d_tab,
                                            P.d_coef, ep);
}

static int round(const ZkmlTvBzcPlan& P, const ZkmlTvBzcDevIO* io, uint32_t j, cudaStream_t st) {
    if (j >= P.k) return BZ_ERR_ROUND;
#ifdef TV_B3_BZC_MAIN
    if (j == g_plant_fail) return BZ_ERR_ROUND;
#endif
    const Ptrs q = ptrs_of(P, io->work);
    const uint64_t n = 1ULL << P.k;
    if (j >= 1u) {
        FoldP fp;
        fp.n_out = n >> j;
        fp.j = j;
        fp.srcB = (j - 1u) & 1u;
        fp.dstB = j & 1u;
        fp.k = P.k;
        bz_k_fold<<<dim3(grid_of(fp.n_out, 1024), P.ntab), TPB, 0, st>>>(
            P.anchor, reinterpret_cast<const uint8_t*>(q.rd), j >= 2u ? q.T(j - 1u) : nullptr, q.T(j), q.w0, q.S,
            P.d_tab, fp);
    }
    EvalP ep;
    ep.n_pairs = n >> (j + 1u);
    ep.j = j;
    ep.ng = P.ng;
    ep.inB = j & 1u;
    ep.pad = 0;
    const uint64_t nb = grid_of(ep.n_pairs, MAXB);
    uint64_t gc = ITEMS >> (P.k - 1u - j);
    if (gc > MAXB / nb) gc = MAXB / nb;
    if (gc > P.ng) gc = P.ng;
    if (gc < 1) gc = 1;
    ep.gsz = (uint32_t)((P.ng + gc - 1) / gc);
    ep.k = P.k;
    const unsigned gs = (P.ng + ep.gsz - 1) / ep.gsz;
    const dim3 grid((unsigned)nb, gs);
    const int ph = j == 0u ? 0 : 1;
    const uint64_t* tb = j >= 1u ? q.T(j) : nullptr;
    switch (P.degs[j]) {
        case 2: go_eval<2>(ph, grid, st, P, tb, q, ep); break;
        case 3: go_eval<3>(ph, grid, st, P, tb, q, ep); break;
        case 4: go_eval<4>(ph, grid, st, P, tb, q, ep); break;
        case 5: go_eval<5>(ph, grid, st, P, tb, q, ep); break;
        case 6: go_eval<6>(ph, grid, st, P, tb, q, ep); break;
        default: go_eval<7>(ph, grid, st, P, tb, q, ep); break;
    }
    FinishP fp;
    memset(&fp, 0, sizeof fp);
    fp.keys = P.keys;
    fp.t_round = mk_tag("sc/round");
    fp.t_ch = mk_tag("sc/ch");
    fp.k = P.k;
    fp.j = j;
    fp.d = P.degs[j];
    fp.ne = P.ne[j];
    fp.nb = (unsigned)nb * gs;
    fp.boff = P.boff[j];
    fp.poff = P.poff[j];
    bz_k_finish<<<1, TPB, 0, st>>>(io->tx, q.S, q.part, P.mcells, io->proof, fp);
    return launched();
}

static int end(const ZkmlTvBzcPlan& P, const ZkmlTvBzcDevIO* io, cudaStream_t st) {
    const Ptrs q = ptrs_of(P, io->work);
    if (P.nr) {
        AmleP ap;
        ap.k = P.k;
        ap.pad = 0;
        bz_k_amle<<<P.nr, TPB, 0, st>>>(q.S, P.d_rd, P.d_arow, P.d_aval, ap);
    }
    FinalP fp;
    memset(&fp, 0, sizeof fp);
    fp.keys = P.keys;
    fp.t_fin = mk_tag("sc/finals");
    fp.k = P.k;
    fp.nf = P.nf;
    fp.inB = (P.k - 1u) & 1u;
    fp.poff = P.proof_words - 3u * P.nf;
    bz_k_final<<<1, 64, 0, st>>>(io->tx, q.S, q.T(P.k - 1u), io->proof, P.d_tab, fp);
    return launched();
}

// The work, the proof and the chain state share no bytes with each other or
// with what the prover reads (atom regions, mask cells, plan memory).
static int io_ok(const ZkmlTvBzcPlan* P, const ZkmlTvBzcDevIO* io) {
    if (!P || !io || !io->tx || !io->proof || !io->work) return BZ_ERR_NULL;
    if (io->work_bytes < P->bytes || ((uintptr_t)io->work & 255u)) return BZ_ERR_IO;
    const Span sw = span_of(io->work, (u128)P->bytes), sp = span_of(io->proof, 8 * (u128)P->proof_words);
    const Span stx = span_of(io->tx, sizeof(ZkmlTvBzcTx)), sm = span_of(P->dmem, (u128)P->dmem_bytes);
    if (meet(sw, sp) || meet(sw, stx) || meet(sp, stx) || meet(sm, sw) || meet(sm, sp) || meet(sm, stx))
        return BZ_ERR_IO;
    const Span smc = span_of(P->mcells, 8 * (u128)P->nmask);
    if (meet(smc, sw) || meet(smc, sp) || meet(smc, stx)) return BZ_ERR_IO;
    for (uint32_t a = 0; a < P->nf; a++) {
        const Span sa = span_of(P->abase[a], 8 * (u128)P->acells[a]);
        if (meet(sa, sw) || meet(sa, sp) || meet(sa, stx)) return BZ_ERR_IO;
    }
    return 0;
}

}  // namespace tv_bzc

// bzc C ABI. plan_create checks the statement against its own recomputed
// plan, builds the frames and copies every descriptor into plan memory (host
// setup, synchronous). prove_dev is graph capturable; a relaunch reads the
// atom cells, mask cells and io->tx as they are then.
extern "C" void zkml_tv_b3_bzc_plan_destroy(ZkmlTvBzcPlan* P) {
    if (!P) return;
    if (P->dmem) cudaFree(P->dmem);
    delete P;
}

extern "C" int zkml_tv_b3_bzc_plan_create(const ZkmlTvBzcStatement* st, ZkmlTvBzcPlan** out) {
    if (!st || !out) return tv_bzc::BZ_ERR_NULL;
    *out = nullptr;
    ZkmlTvBzcPlan* P = new ZkmlTvBzcPlan();
    P->dmem = nullptr;
    int rc = tv_bzc::resolve(*st, *P);
    if (rc == 0) rc = tv_bzc::upload(*P);
    if (rc) {
        zkml_tv_b3_bzc_plan_destroy(P);
        return rc;
    }
    *out = P;
    return 0;
}

extern "C" size_t zkml_tv_b3_bzc_work_bytes(const ZkmlTvBzcPlan* P) { return P ? P->bytes : 0; }
extern "C" int zkml_tv_b3_bzc_proof_words(const ZkmlTvBzcPlan* P) {
    return P ? (int)P->proof_words : tv_bzc::BZ_ERR_NULL;
}
extern "C" int zkml_tv_b3_bzc_round_degree(const ZkmlTvBzcPlan* P, uint32_t j) {
    return !P ? tv_bzc::BZ_ERR_NULL : (j < P->k ? (int)P->degs[j] : tv_bzc::BZ_ERR_ROUND);
}

// 1 proof on `stream` (io->tx moves to the state after sc/finals; io->work is
// zero again after the proof and after any error past the checks, R-SC3).
extern "C" int zkml_tv_b3_bzc_prove_dev(const ZkmlTvBzcPlan* P, const ZkmlTvBzcDevIO* io, cudaStream_t stream) {
    int rc = tv_bzc::io_ok(P, io);
    if (rc || (rc = tv_bzc::pending())) return rc;
    rc = tv_bzc::begin(*P, io, stream);
    for (uint32_t j = 0; rc == 0 && j < P->k; j++) rc = tv_bzc::round(*P, io, j, stream);
    if (rc == 0) rc = tv_bzc::end(*P, io, stream);
    const int sc = (rc || BZ_SCRUB_ON) ? tv_bzc::scrub(io->work, P->bytes, stream) : 0;
    return rc ? rc : sc;
}

// R-SC3 zeroing of any secret buffer of this file (work, pack scratch).
extern "C" int zkml_tv_b3_bzc_scrub_dev(void* work, size_t bytes, cudaStream_t stream) {
    return tv_bzc::scrub(work, bytes, stream);
}

// ===========================================================================
// 2. O_head_bwd packers
// ===========================================================================

extern "C" {
// dlogits[s, v] = em[s] mant (ce_p[s, v] - [v = target[s]] 2^24) as field
// words, s < rows, v < 2^vbits; ce_p canonical in [0, 2^24] (else n_bad).
// mant = 1 and em = all ones give the oracle's read form ce_p - 2^24 onehot.
typedef struct ZkmlTvB3DlArgs {
    const uint64_t* ce_p;
    uint64_t* out;
    const int32_t* target;
    const uint8_t* em;
    unsigned long long* n_bad;
    uint64_t mant;
    uint32_t rows, vbits;
} ZkmlTvB3DlArgs;
// bwd_cast_b3 SoA output of 1 cast site (canonical, not Montgomery): element
// columns (code, oh, ltop, htop) or (code, oh, llo, ltop, hlo, htop) at
// estride, the 16 or 18 tile columns in b1_k17 TILE order at tstride, the 2
// row columns at gstride. Element x lies in tile x >> tsh.
typedef struct ZkmlTvB3CastSrc {
    const uint64_t *ecols, *tcols, *gcols;
    uint64_t estride, tstride, gstride;
    uint64_t n_e, n_t, n_g;
    uint32_t tsh, limbs;
} ZkmlTvB3CastSrc;
// Oracle cell offset of each CastCol (enum order of b1_k17.rs; ~0 if absent).
typedef struct ZkmlTvB3CastDst {
    uint64_t* cells;
    uint64_t off[29];
} ZkmlTvB3CastDst;
// 1 lookup into a cast or norm table: kind 0 bracket (code, tb, lo, hi or
// lo + ltop + htop at limbs 1), 1 TYPE_FP8 (code, m0), 2 ShiftPair (de, nz,
// s_w, t_b[, ineg]), 3 pow (fs, nz, tile_mul), 4 NormShift (sh_cap, S,
// S_half, Qcap, is_sh0, izr). Part j reads cell col[j] + (x >> (k - lg[j])).
typedef struct ZkmlTvB3LuSrc {
    uint32_t kind, k, limbs, res1;
    uint32_t sh_max, w_q, pad[2];
    uint32_t lg[6];
    uint64_t col[6];
} ZkmlTvB3LuSrc;
// 1 table: 2^log_rows rows, its multiplicity cells at mult_cell, nsrc lookups.
typedef struct ZkmlTvB3LuTab {
    uint32_t log_rows, nsrc;
    uint64_t mult_cell;
    const ZkmlTvB3LuSrc* src;
} ZkmlTvB3LuTab;
// HN0 fixed-shift RNE: q = rne(n, sh), |q| <= qcap, q_lsb = q mod 2,
// r_lo = n - q 2^sh + 2^(sh - 1) - q_lsb (sh >= 1; 0 at sh = 0). 2^rbits x
// 2^cbits elements; x = r 2^cbits + c reads n[x], or n[c 2^rbits + r] when
// transpose. n holds canonical words, or int64 when in_i64.
typedef struct ZkmlTvB3Hn0Args {
    const uint64_t* n;
    uint64_t *q, *q_lsb, *r_lo;
    unsigned long long* n_bad;
    uint64_t qcap;
    uint32_t rbits, cbits, sh, in_i64, transpose, pad;
} ZkmlTvB3Hn0Args;
// Norm adapter: qle[x] = q_lsb[x] (1 - is_sh0[s]), toh[x] = row_oh[s]
// col_oh[(s >> bbits) 2^wbits + j] at x = s 2^wbits + j.
typedef struct ZkmlTvB3QleArgs {
    const uint64_t *q_lsb, *is_sh0, *row_oh, *col_oh;
    uint64_t *qle, *toh;
    uint64_t rows;
    uint32_t wbits, bbits;
} ZkmlTvB3QleArgs;
// LogUp leaves. Term kind 0: coef cell(slot, cell + (x >> (k - log_size)));
// 1: vals[x >> (k - top)]; 2: vals[x >> (k - top)] cell(slot, cell + x).
// vals: 3 words per entry (host). A part is c + its terms; a lookup's leaf at
// row x is p = 1, q = gamma - mu tag - sum_i beta^i part_i(x); a table's leaf
// at row t is p = -mult[t], q = gamma - mu tag - sum_i beta^i row_t[i]
// (range: row_t = t mod 2^24). Leaf i sits at words 6 i .. 6 i + 5 (p, q).
typedef struct ZkmlTvB3LeafTerm {
    uint32_t kind, slot, log_size, top;
    uint64_t cell;
    uint64_t coef[3];
    const uint64_t* vals;
} ZkmlTvB3LeafTerm;
typedef struct ZkmlTvB3LeafPart {
    uint64_t c[3];
    uint32_t t0, t1;
} ZkmlTvB3LeafPart;
typedef struct ZkmlTvB3LeafLookup {
    uint32_t k, p0, p1, pad;
    uint64_t tag, out;
} ZkmlTvB3LeafLookup;
typedef struct ZkmlTvB3LeafTable {
    uint32_t log_rows, width, range, slot;
    uint64_t tag;
    const uint64_t* rows;
    uint64_t mult_cell, out;
} ZkmlTvB3LeafTable;
typedef struct ZkmlTvB3LeafSpec {
    uint32_t nlookup, npart, nterm, ntable;
    const ZkmlTvB3LeafLookup* lookups;
    const ZkmlTvB3LeafPart* parts;
    const ZkmlTvB3LeafTerm* terms;
    const ZkmlTvB3LeafTable* tables;
    uint64_t nleaf;
} ZkmlTvB3LeafSpec;
typedef struct ZkmlTvB3LeafPlan ZkmlTvB3LeafPlan;
}

namespace tv_hp {

using namespace tv_bzc;
constexpr int HTPB = 256;
constexpr uint64_t TWO24 = 1ULL << 24;
constexpr uint32_t SENT = 0x40000000u;  // bin-scan pad: never a bin
constexpr uint32_t CHUNK = 16384u;
constexpr int DELTA_MIN = -8;

// Opaque to the optimizer, so 0/1 flags stay integer math (no ISETP or @P).
BZ_DV uint64_t opq(uint64_t x) {
    asm volatile("" : "+l"(x));
    return x;
}
BZ_DV uint64_t msk(uint64_t c) { return opq(0ull - (c & 1ull)); }
BZ_DV uint64_t sel(uint64_t c, uint64_t a, uint64_t b) {
    const uint64_t m = msk(c);
    return (a & m) | (b & ~m);
}
BZ_DV uint64_t lt(uint64_t a, uint64_t b) { return opq(((~a & b) | (~(a ^ b) & (a - b))) >> 63); }
BZ_DV uint64_t nz(uint64_t x) { return opq((x | (0ull - x)) >> 63); }
BZ_DV uint64_t eqz(uint64_t x) { return 1ull ^ nz(x); }
BZ_DV uint64_t eq(uint64_t a, uint64_t b) { return eqz(a ^ b); }
BZ_DV uint64_t ge(uint64_t a, uint64_t b) { return 1ull ^ lt(a, b); }
BZ_DV uint64_t slt(int64_t a, int64_t b) { return opq((uint64_t)(a - b) >> 63); }  // |a - b| < 2^63
BZ_DV int64_t smax(int64_t a, int64_t b) { return (int64_t)sel(slt(a, b), (uint64_t)b, (uint64_t)a); }
BZ_DV int64_t smin(int64_t a, int64_t b) { return (int64_t)sel(slt(a, b), (uint64_t)a, (uint64_t)b); }
BZ_DV uint64_t clz64(uint64_t x) {
    const uint32_t hi = (uint32_t)(x >> 32), lo = (uint32_t)x;
    const uint32_t m = (uint32_t)opq(0ull - (uint64_t)((hi | (0u - hi)) >> 31));
    return (uint64_t)((uint32_t)__clz((int)((hi & m) | (lo & ~m))) + (32u & ~m));
}
BZ_DV uint64_t bitlen(uint64_t x) { return 64ull - clz64(x); }
BZ_DV uint64_t p2(uint64_t k) { return 1ull << (k & 63ull); }
// Signed integer (|v| < 2^63) to its canonical word, and back (|v| < p/2).
BZ_DV uint64_t fe(int64_t v) {
    const uint64_t ng = (uint64_t)v >> 63;
    const uint64_t m = sel(ng, 0ull - (uint64_t)v, (uint64_t)v);
    return sel(ng, P - m, m);
}
BZ_DV int64_t dec(uint64_t x) { return (int64_t)(x - (P & msk(lt(HALFP, x)))); }

// Magnitude of the code u in [0, 0x7F] on the 2^-9 grid.
BZ_DV uint64_t e4m3_val(uint64_t u) {
    const uint64_t e = (u >> 3) & 15ull, m = u & 7ull, h = nz(e);
    return (m | (h << 3)) << ((e - h) & 63ull);
}
// RNE fiber of a code on the 2^-10 grid at t_b = 1 (b1_k17.rs fiber10).
BZ_DV void e4m3_fiber(uint64_t c, int64_t& lo, int64_t& hi, int64_t& la, int64_t& ha) {
    const uint64_t u = c & 0x7Full;
    const uint64_t g = e4m3_val(u), gm = e4m3_val((u - 1ull) & 0x7Full), gp = e4m3_val((u + 1ull) & 0x7Full);
    const uint64_t z = eqz(u), top = eq(u, 0x7Eull);
    const uint64_t plo = sel(z, ~0ull, g + gm);
    const uint64_t phi = sel(z, 1ull, sel(top, g + g, g + gp));
    const uint64_t s = (c >> 7) & 1ull;
    lo = (int64_t)sel(s, 0ull - phi, plo);
    hi = (int64_t)sel(s, 0ull - plo, phi);
    la = (int64_t)(u & 1ull);  // 0x00 and 0x7E are even
    ha = la;
}
// 1 for the 253 codes with a value (all but 0x7F, 0x80, 0xFF).
BZ_DV uint64_t code_ok(uint64_t c) { return lt(c, 256ull) & (1ull ^ eq(c & 0x7Full, 0x7Full)) & (1ull ^ eq(c, 0x80ull)); }

// 1 refusal count per block, 1 atomic per block on a public address.
BZ_DV void flush_bad(uint32_t cnt, unsigned long long* n_bad) {
    __shared__ uint32_t s_cnt[HTPB / 32];
    cnt = __reduce_add_sync(0xFFFFFFFFu, cnt);
    if ((threadIdx.x & 31u) == 0u) s_cnt[threadIdx.x >> 5] = cnt;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t c = 0;
#pragma unroll
        for (int w = 0; w < HTPB / 32; w++) c += s_cnt[w];
        atomicAdd(n_bad, (unsigned long long)c);
    }
}

// ---- dlogits

struct DlP {
    uint64_t mant;
    uint32_t rows, vbits;
};
__global__ void __launch_bounds__(HTPB) hp_k_dl(const uint64_t* cep, uint64_t* out, const int32_t* __restrict__ tgt,
                                                const uint8_t* __restrict__ em, unsigned long long* n_bad,
                                                const __grid_constant__ DlP p) {
    const uint64_t n = (uint64_t)p.rows << p.vbits, vm = (1ull << p.vbits) - 1u;
    uint32_t bad = 0;
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t x = b + threadIdx.x < n ? b + threadIdx.x : b;
        const uint64_t s = x >> p.vbits, v = x & vm;
        const uint64_t pv = cep[x];
        const uint64_t oh = (uint64_t)(tgt[s] >= 0 && (uint64_t)tgt[s] == v) << 24;
        const uint64_t w = gl_mul(gl_sub(pv, oh), p.mant) & (0ull - (uint64_t)(em[s] != 0));
        bad += (uint32_t)(lt(TWO24, pv) & (live_mask(b, threadIdx.x, n) & 1ull));
        st1_if_lt(b, threadIdx.x, n, out + x, w);
    }
    flush_bad(bad, n_bad);
}

// ---- cast column expand

struct CastP {
    uint64_t es, ts, gs, n_e, n_t, n_g;
    uint64_t off[29];
    uint32_t tsh, limbs;
};
// CastCol of tile column i (b1_k17 TILE order, then L1, Ineg).
__constant__ uint8_t c_tile_col[18] = {8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 22, 23, 24, 14, 28, 20, 21};
constexpr uint32_t CC_CODE = 0, CC_OH = 1, CC_LO = 2, CC_HI = 3, CC_LLO = 4, CC_LTOP = 5, CC_HLO = 6, CC_HTOP = 7,
                   CC_TB_SRC = 2, CC_EFLOOR = 25, CC_ROWNZ = 26, CC_M0 = 27;

// blockIdx.y 0: elements (copies, Lo, Hi, M0); 1: tile columns; 2: row columns.
__global__ void __launch_bounds__(HTPB) hp_k_cast(const uint64_t* ec, const uint64_t* tc, const uint64_t* gc,
                                                  uint64_t* cells, const __grid_constant__ CastP p) {
    const uint64_t step = (uint64_t)gridDim.x * HTPB;
    if (blockIdx.y == 0u) {
        for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < p.n_e; b += step) {
            const uint64_t x = b + threadIdx.x < p.n_e ? b + threadIdx.x : b;
            const uint64_t code = ec[x], tb = tc[CC_TB_SRC * p.ts + (x >> p.tsh)];
            int64_t flo, fhi, fla, fha;
            e4m3_fiber(code, flo, fhi, fla, fha);
            const uint64_t live = code_ok(code) & (1ull ^ (eqz(code) & eqz(tb)));
            const uint64_t lo = sel(live, fe(flo * (int64_t)tb + fla), 0ull);
            const uint64_t hi = sel(live, fe(fhi * (int64_t)tb - fha), 0ull);
            const uint64_t m0v = e4m3_val(code & 0x7Full);
            const uint64_t m0 = sel(code_ok(code), sel((code >> 7) & 1ull, P - m0v, m0v), 0ull) ;
            const uint64_t m0c = gl_canon(m0);
            const uint32_t nel = p.limbs == 1u ? 4u : 6u;
            const uint32_t dst1[6] = {CC_CODE, CC_OH, CC_LTOP, CC_HTOP, 0, 0};
            const uint32_t dst2[6] = {CC_CODE, CC_OH, CC_LLO, CC_LTOP, CC_HLO, CC_HTOP};
#pragma unroll
            for (uint32_t c = 0; c < 6u; c++) {
                const uint32_t d = p.limbs == 1u ? dst1[c] : dst2[c];
                if (c < nel && p.off[d] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_e, cells + p.off[d] + x, ec[c * p.es + x]);
            }
            if (p.off[CC_LO] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_e, cells + p.off[CC_LO] + x, lo);
            if (p.off[CC_HI] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_e, cells + p.off[CC_HI] + x, hi);
            if (p.off[CC_M0] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_e, cells + p.off[CC_M0] + x, m0c);
        }
    } else if (blockIdx.y == 1u) {
        const uint32_t ntc = p.limbs == 1u ? 16u : 18u;
        for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < p.n_t; b += step) {
            const uint64_t x = b + threadIdx.x < p.n_t ? b + threadIdx.x : b;
#pragma unroll 1
            for (uint32_t c = 0; c < ntc; c++) {
                const uint64_t o = p.off[c_tile_col[c]];
                if (o != ~0ull) st1_if_lt(b, threadIdx.x, p.n_t, cells + o + x, tc[c * p.ts + x]);
            }
        }
    } else {
        for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < p.n_g; b += step) {
            const uint64_t x = b + threadIdx.x < p.n_g ? b + threadIdx.x : b;
            if (p.off[CC_EFLOOR] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_g, cells + p.off[CC_EFLOOR] + x, gc[x]);
            if (p.off[CC_ROWNZ] != ~0ull) st1_if_lt(b, threadIdx.x, p.n_g, cells + p.off[CC_ROWNZ] + x, gc[p.gs + x]);
        }
    }
}

// ---- table multiplicities

struct IdxP {
    ZkmlTvB3LuSrc s;
    uint64_t out;
};
// Row x of 1 lookup: its table row index (the lowest row with its tuple) and
// a refusal when no row holds the tuple. The expected row is closed form, so
// no load depends on a secret.
__global__ void __launch_bounds__(HTPB) hp_k_lu_idx(const uint64_t* cells, uint32_t* idx, unsigned long long* n_bad,
                                                    const __grid_constant__ IdxP p) {
    const ZkmlTvB3LuSrc& s = p.s;
    const uint64_t n = 1ull << s.k;
    const uint32_t width = s.kind == 0u ? (s.limbs == 1u ? 5u : 4u)
                         : s.kind == 1u ? 2u
                         : s.kind == 2u ? (s.limbs == 1u ? 4u : 5u)
                         : s.kind == 3u ? 3u : 6u;
    uint32_t bad = 0;
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t x = b + threadIdx.x < n ? b + threadIdx.x : b;
        uint64_t v[6];
#pragma unroll
        for (uint32_t j = 0; j < 6u; j++) v[j] = j < width ? cells[s.col[j] + (x >> (s.k - s.lg[j]))] : 0ull;
        uint64_t id = 0, ok = 0;
        if (s.kind == 0u) {
            const uint64_t c = v[0], tb = v[1], lo = v[2];
            const uint64_t hi = s.limbs == 1u ? gl_add(gl_add(v[2], v[3]), v[4]) : v[3];
            const uint64_t inact = eqz(c) & eqz(tb);
            const uint64_t e = bitlen(tb) - 1ull;
            const uint64_t dmax = s.limbs == 1u ? 6ull : 30ull;
            const uint64_t tb_ok = nz(tb) & eq(tb, p2(e)) & (1ull ^ lt(dmax, e));
            int64_t flo, fhi, fla, fha;
            e4m3_fiber(c, flo, fhi, fla, fha);
            const uint64_t xlo = fe(flo * (int64_t)(tb & 0x7FFFFFFFull) + fla);
            const uint64_t xhi = fe(fhi * (int64_t)(tb & 0x7FFFFFFFull) - fha);
            const uint64_t rank = sel(lt(c, 0x7Full), c, c - 2ull);
            id = sel(inact, 0ull, 1ull + 253ull * (e & 63ull) + (rank & 0xFFull));
            ok = sel(inact, eqz(lo) & eqz(hi), code_ok(c) & tb_ok & eq(lo, xlo) & eq(hi, xhi));
        } else if (s.kind == 1u) {
            const uint64_t c = v[0], m = v[1], cv = code_ok(c);
            const uint64_t m0v = e4m3_val(c & 0x7Full);
            const uint64_t m0 = sel((c >> 7) & 1ull, gl_canon(P - m0v), m0v);
            id = sel(cv, c & 0xFFull, 0ull);
            ok = cv & eq(m, m0);
        } else if (s.kind == 2u) {
            const uint64_t de = v[0], nzv = v[1], sw = v[2], tb = v[3], ng = v[4];
            const uint64_t km = s.limbs == 1u ? 24ull : 48ull;
            const int64_t d = (int64_t)(de & 63ull) + DELTA_MIN;
            const uint64_t xsw = p2((uint64_t)smax(10 - d, 0)), xtb = p2((uint64_t)smax(d - 10, 0));
            const uint64_t xng = slt(d, 0);
            const uint64_t ng_ok = s.limbs == 1u ? 1ull : eq(ng, xng);
            const uint64_t ng_z = s.limbs == 1u ? 1ull : eqz(ng);
            const uint64_t on = eq(nzv, 1ull), off = eqz(nzv);
            id = sel(on, de & 63ull, km + 1ull);
            ok = (on & (1ull ^ lt(km, de)) & eq(sw, xsw) & eq(tb, xtb) & ng_ok) |
                 (off & eq(de, 63ull) & eqz(sw) & eqz(tb) & ng_z);
        } else if (s.kind == 3u) {
            const uint64_t fsv = v[0], nzv = v[1], tm = v[2];
            const uint64_t on = eq(nzv, 1ull), off = eqz(nzv);
            id = sel(on, fsv & 7ull, 7ull);
            ok = (on & (1ull ^ lt(6ull, fsv)) & eq(tm, p2(fsv))) | (off & eqz(fsv) & eqz(tm));
        } else {
            const uint64_t sh = v[0];
            const uint64_t in = lt(sh, 64ull), sh6 = sh & 63ull;
            const uint64_t act = 1ull ^ lt((uint64_t)s.sh_max, sh6);
            const uint64_t qe = (uint64_t)smin((int64_t)s.w_q, smax(62 - (int64_t)sh6, 0));
            const uint64_t r1 = sel(act, p2(sh6), 0ull), r2 = sel(act, p2(sh6) >> 1, 0ull);
            const uint64_t r3 = sel(act, p2(qe), 0ull), r4 = act & eqz(sh6), r5 = 1ull ^ act;
            const uint64_t res = (uint64_t)(s.res1 & 1u);
            id = sel(res & eq(sh6, 63ull), 0ull, sh6);
            ok = in & (1ull ^ (res & eqz(sh6))) & eq(v[1], r1) & eq(v[2], r2) & eq(v[3], r3) & eq(v[4], r4) &
                 eq(v[5], r5);
        }
        bad += (uint32_t)((1ull ^ ok) & live_mask(b, threadIdx.x, n) & 1ull);
        if (b + threadIdx.x < n) idx[p.out + x] = (uint32_t)id;
    }
    flush_bad(bad, n_bad);
}

struct BinP {
    uint64_t i0, n;
    uint32_t nbin, chunk;
};
// Thread t owns bin blockIdx.x 256 + t and counts the entries of split
// blockIdx.y equal to it: every entry is read by every bin (broadcast from
// shared memory), so no address and no atomic depends on an entry.
__global__ void __launch_bounds__(HTPB) hp_k_lu_bin(const uint32_t* idx, uint32_t* part, const __grid_constant__ BinP p) {
    __shared__ uint4 s_t[512];
    uint32_t* s32 = reinterpret_cast<uint32_t*>(s_t);
    const uint32_t tid = threadIdx.x, bin = blockIdx.x * HTPB + tid;
    const uint64_t e0 = (uint64_t)blockIdx.y * p.chunk;
    const uint64_t e1 = e0 + p.chunk < p.n ? e0 + p.chunk : p.n;
    uint32_t cnt = 0;
    for (uint64_t t0 = e0; t0 < e1; t0 += 2048u) {
#pragma unroll
        for (uint32_t u = 0; u < 8u; u++) {
            const uint64_t e = t0 + u * HTPB + tid;
            s32[u * HTPB + tid] = e < e1 ? idx[p.i0 + e] : SENT;
        }
        __syncthreads();
#pragma unroll 8
        for (uint32_t i = 0; i < 512u; i++) {
            const uint4 v = s_t[i];
            cnt += (((v.x ^ bin) - 1u) >> 31) + (((v.y ^ bin) - 1u) >> 31) + (((v.z ^ bin) - 1u) >> 31) +
                   (((v.w ^ bin) - 1u) >> 31);
        }
        __syncthreads();
    }
    if (bin < p.nbin) part[(uint64_t)blockIdx.y * p.nbin + bin] = cnt;
}

struct SumP {
    uint64_t mult_cell;
    uint32_t nbin, nsplit;
};
__global__ void __launch_bounds__(HTPB) hp_k_lu_sum(const uint32_t* part, uint64_t* cells, const __grid_constant__ SumP p) {
    for (uint32_t b = blockIdx.x * HTPB + threadIdx.x; b < p.nbin; b += gridDim.x * HTPB) {
        uint64_t s = 0;
#pragma unroll 1
        for (uint32_t q = 0; q < p.nsplit; q++) s += part[(uint64_t)q * p.nbin + b];
        cells[p.mult_cell + b] = s;
    }
}

// ---- HN0 fixed-shift RNE pack

struct Hn0P {
    uint64_t qcap;
    uint32_t rbits, cbits, sh, in_i64, transpose, pad;
};
__global__ void __launch_bounds__(HTPB) hp_k_hn0(const uint64_t* nin, uint64_t* oq, uint64_t* olsb, uint64_t* orlo,
                                                 unsigned long long* n_bad, const __grid_constant__ Hn0P p) {
    const uint64_t n = 1ull << (p.rbits + p.cbits), cm = (1ull << p.cbits) - 1u;
    const uint64_t S = 1ull << p.sh, half = S >> 1, is0 = p.sh == 0u ? 1ull : 0ull;
    uint32_t bad = 0;
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t x = b + threadIdx.x < n ? b + threadIdx.x : b;
        const uint64_t r = x >> p.cbits, c = x & cm;
        const uint64_t src = p.transpose ? (c << p.rbits) | r : x;
        const uint64_t raw = nin[src];
        const int64_t v = p.in_i64 ? (int64_t)raw : dec(raw);
        // |v| <= 2^61 in unsigned math; out of it the words are refused
        const uint64_t dom = lt(1ull << 62, (uint64_t)v + (1ull << 61)) | (p.in_i64 ? 0ull : ge(raw, P));
        const int64_t fl = v >> p.sh;
        const uint64_t rem = (uint64_t)v & (S - 1u);
        const uint64_t up = lt(S, 2u * rem) | (eq(2u * rem, S) & ((uint64_t)fl & 1ull));
        const int64_t q = fl + (int64_t)up;
        const uint64_t lsb = (uint64_t)q & 1ull;
        const uint64_t qle = lsb & (1ull ^ is0);
        const int64_t rv = (int64_t)((uint64_t)v - (uint64_t)q * S + half - qle);
        const uint64_t aq = sel((uint64_t)q >> 63, 0ull - (uint64_t)q, (uint64_t)q);
        bad += (uint32_t)((dom | lt(p.qcap, aq)) & live_mask(b, threadIdx.x, n) & 1ull);
        st1_if_lt(b, threadIdx.x, n, oq + x, fe(q));
        st1_if_lt(b, threadIdx.x, n, olsb + x, lsb);
        st1_if_lt(b, threadIdx.x, n, orlo + x, fe(rv));
    }
    flush_bad(bad, n_bad);
}

// ---- Qle and TOh adapter of the norm witness

struct QleP {
    uint64_t rows;
    uint32_t wbits, bbits;
};
__global__ void __launch_bounds__(HTPB) hp_k_qle(const uint64_t* qlsb, const uint64_t* is0, const uint64_t* roh,
                                                 const uint64_t* coh, uint64_t* qle, uint64_t* toh,
                                                 const __grid_constant__ QleP p) {
    const uint64_t n = p.rows << p.wbits, jm = (1ull << p.wbits) - 1u;
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t x = b + threadIdx.x < n ? b + threadIdx.x : b;
        const uint64_t s = x >> p.wbits, j = x & jm;
        const uint64_t a = gl_mul(qlsb[x], gl_sub(1ull, is0[s]));
        const uint64_t t = gl_mul(roh[s], coh[((s >> p.bbits) << p.wbits) + j]);
        st1_if_lt(b, threadIdx.x, n, qle + x, a);
        st1_if_lt(b, threadIdx.x, n, toh + x, t);
    }
}

// ---- LogUp challenges and leaves

struct ChalP {
    Keys keys;
    Tag tg, tm, tb;
};
__global__ void __maxnreg__(BZ_MAXREG) hp_k_lu_chal(ZkmlTvBzcTx* tx, uint64_t* chal, const __grid_constant__ ChalP p) {
    __shared__ uint32_t s_sq[128];
    Ch ch = ch_load(tx);
    const E3 g = squeeze3(ch, p.keys, p.tg, s_sq);
    const E3 m = squeeze3(ch, p.keys, p.tm, s_sq);
    const E3 b = squeeze3(ch, p.keys, p.tb, s_sq);
    if (threadIdx.x == 0u) {
        st3(chal, g);
        st3(chal + 3, m);
        st3(chal + 6, b);
        ch_store(tx, ch);
    }
}

struct LfTerm {
    uint32_t kind, slot, log_size, top;
    uint64_t cell, vals;  // vals: word offset in the plan's value array
    uint64_t coef[3];
};
struct LfPart {
    uint64_t c[3];
    uint32_t t0, t1;
};
struct LfLookup {
    uint32_t k, p0, p1, pad;
    uint64_t tag, out;
};
struct LfTable {
    uint32_t log_rows, width, range, slot;
    uint64_t tag, rows, mult_cell, out;  // rows: word offset in the plan's row array
};
struct LeafP {
    const LfLookup* lk;
    const LfPart* pt;
    const LfTerm* tm;
    const LfTable* tb;
    const uint64_t* vals;
    const uint64_t* rows;
};

BZ_DV const uint64_t* slot_of(const uint64_t* o0, const uint64_t* o1, uint32_t s) { return s ? o1 : o0; }

// Lookup blockIdx.y: leaf x = (1, gamma - mu tag - sum_i beta^i part_i(x)).
__global__ void __launch_bounds__(HTPB) hp_k_leaf(const uint64_t* o0, const uint64_t* o1, const uint64_t* chal,
                                                  uint64_t* leaves, const __grid_constant__ LeafP p) {
    const LfLookup L = p.lk[blockIdx.y];
    const uint64_t n = 1ull << L.k;
    const E3 gm = ld3(chal), mu = ld3(chal + 3), be = ld3(chal + 6);
    const E3 base = e_sub(gm, e_mulb(mu, L.tag));
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t x = b + threadIdx.x < n ? b + threadIdx.x : b;
        E3 q = base, bp = e_one();
#pragma unroll 1
        for (uint32_t i = L.p0; i < L.p1; i++) {
            const LfPart Pt = p.pt[i];
            E3 v = ld3(Pt.c);
#pragma unroll 1
            for (uint32_t t = Pt.t0; t < Pt.t1; t++) {
                const LfTerm T = p.tm[t];
                const uint64_t* o = slot_of(o0, o1, T.slot);
                if (T.kind == 0u) {
                    v = e_add(v, e_mulb(ld3(T.coef), o[T.cell + (x >> (L.k - T.log_size))]));
                } else if (T.kind == 1u) {
                    v = e_add(v, ld3(p.vals + T.vals + 3u * (x >> (L.k - T.top))));
                } else {
                    v = e_add(v, e_mulb(ld3(p.vals + T.vals + 3u * (x >> (L.k - T.top))), o[T.cell + x]));
                }
            }
            q = e_sub(q, e_mul(bp, v));
            bp = e_mul(bp, be);
        }
        if (b + threadIdx.x < n) {
            uint64_t* d = leaves + 6u * (L.out + x);
            st3(d, e_one());
            st3(d + 3, q);
        }
    }
}

// Table blockIdx.y: leaf t = (-mult[t], gamma - mu tag - sum beta^i row_t[i]).
__global__ void __launch_bounds__(HTPB) hp_k_tleaf(const uint64_t* o0, const uint64_t* o1, const uint64_t* chal,
                                                   uint64_t* leaves, const __grid_constant__ LeafP p) {
    const LfTable T = p.tb[blockIdx.y];
    const uint64_t n = 1ull << T.log_rows;
    const uint64_t* o = slot_of(o0, o1, T.slot);
    const E3 gm = ld3(chal), mu = ld3(chal + 3), be = ld3(chal + 6);
    const E3 base = e_sub(gm, e_mulb(mu, T.tag));
    for (uint64_t b = (uint64_t)blockIdx.x * HTPB; b < n; b += (uint64_t)gridDim.x * HTPB) {
        const uint64_t t = b + threadIdx.x < n ? b + threadIdx.x : b;
        E3 q = base, bp = e_one();
        if (T.range) {
            q = e_sub(q, e_base(t & (TWO24 - 1u)));
        } else {
#pragma unroll 1
            for (uint32_t i = 0; i < T.width; i++) {
                q = e_sub(q, e_mulb(bp, p.rows[T.rows + t * T.width + i]));
                bp = e_mul(bp, be);
            }
        }
        const uint64_t m = o[T.mult_cell + t];
        if (b + threadIdx.x < n) {
            uint64_t* d = leaves + 6u * (T.out + t);
            st3(d, e_base(gl_sub(0ull, m)));
            st3(d + 3, q);
        }
    }
}

static inline unsigned hgrid(uint64_t n, uint64_t cap) {
    uint64_t g = (n + HTPB - 1) / HTPB;
    if (g < 1) g = 1;
    if (g > cap) g = cap;
    return (unsigned)g;
}
static inline int src_width(const ZkmlTvB3LuSrc& s) {
    switch (s.kind) {
        case 0: return s.limbs == 1u ? 5 : 4;
        case 1: return 2;
        case 2: return s.limbs == 1u ? 4 : 5;
        case 3: return 3;
        case 4: return 6;
        default: return -1;
    }
}

}  // namespace tv_hp

struct ZkmlTvB3LeafPlan {
    uint32_t nlookup, ntable, kmax, rmax, uses_slot1;
    uint64_t nleaf;
    void* dmem;
    size_t dmem_bytes;
    tv_hp::LeafP lp;
};

// sizeof and offsetof of the C ABI structs (host only, for the Rust layout
// test); returns the count and writes min(n, count) words.
extern "C" int zkml_tv_b3_abi_layout(uint64_t* out, uint32_t n) {
    const uint64_t v[] = {
        sizeof(ZkmlTvBzcTx), sizeof(ZkmlTvBzcAtom), offsetof(ZkmlTvBzcAtom, oracle), sizeof(ZkmlTvBzcRead),
        offsetof(ZkmlTvBzcRead, scale), offsetof(ZkmlTvBzcRead, rows), sizeof(ZkmlTvBzcFrame),
        sizeof(ZkmlTvBzcStatement), offsetof(ZkmlTvBzcStatement, gate_mono), offsetof(ZkmlTvBzcStatement, mask_cells),
        offsetof(ZkmlTvBzcStatement, nmask), offsetof(ZkmlTvBzcStatement, frames), sizeof(ZkmlTvBzcDevIO),
        sizeof(ZkmlTvB3DlArgs), offsetof(ZkmlTvB3DlArgs, mant), sizeof(ZkmlTvB3CastSrc), offsetof(ZkmlTvB3CastSrc, tsh),
        sizeof(ZkmlTvB3CastDst), sizeof(ZkmlTvB3LuSrc), offsetof(ZkmlTvB3LuSrc, lg), offsetof(ZkmlTvB3LuSrc, col),
        sizeof(ZkmlTvB3LuTab), sizeof(ZkmlTvB3Hn0Args), offsetof(ZkmlTvB3Hn0Args, rbits), sizeof(ZkmlTvB3QleArgs),
        sizeof(ZkmlTvB3LeafTerm), offsetof(ZkmlTvB3LeafTerm, vals), sizeof(ZkmlTvB3LeafPart),
        sizeof(ZkmlTvB3LeafLookup), sizeof(ZkmlTvB3LeafTable), offsetof(ZkmlTvB3LeafTable, rows),
        sizeof(ZkmlTvB3LeafSpec), offsetof(ZkmlTvB3LeafSpec, nleaf)};
    const uint32_t cnt = (uint32_t)(sizeof(v) / sizeof(v[0]));
    for (uint32_t i = 0; out && i < cnt && i < n; i++) out[i] = v[i];
    return (int)cnt;
}

extern "C" int zkml_tv_b3_dlogits_dev(const ZkmlTvB3DlArgs* a, cudaStream_t st) {
    using namespace tv_hp;
    if (!a || !a->ce_p || !a->out || !a->target || !a->em || !a->n_bad) return BZ_ERR_NULL;
    if (a->vbits > 24u || a->rows == 0u || a->mant >= P) return BZ_ERR_FORM;
    if (pending()) return BZ_ERR_LAUNCH;
    DlP p;
    p.mant = a->mant;
    p.rows = a->rows;
    p.vbits = a->vbits;
    hp_k_dl<<<hgrid((uint64_t)a->rows << a->vbits, 2048), HTPB, 0, st>>>(a->ce_p, a->out, a->target, a->em, a->n_bad, p);
    return launched();
}

extern "C" int zkml_tv_b3_cast_expand_dev(const ZkmlTvB3CastSrc* s, const ZkmlTvB3CastDst* d, cudaStream_t st) {
    using namespace tv_hp;
    if (!s || !d || !s->ecols || !s->tcols || !s->gcols || !d->cells) return BZ_ERR_NULL;
    if ((s->limbs != 1u && s->limbs != 2u) || s->tsh > 20u || (s->n_e > 0u && ((s->n_e - 1u) >> s->tsh) >= s->n_t) ||
        s->estride < s->n_e || s->tstride < s->n_t || s->gstride < s->n_g)
        return BZ_ERR_FORM;
    if (pending()) return BZ_ERR_LAUNCH;
    CastP p;
    memset(&p, 0, sizeof p);
    p.es = s->estride;
    p.ts = s->tstride;
    p.gs = s->gstride;
    p.n_e = s->n_e;
    p.n_t = s->n_t;
    p.n_g = s->n_g;
    p.tsh = s->tsh;
    p.limbs = s->limbs;
    for (int i = 0; i < 29; i++) p.off[i] = d->off[i];
    hp_k_cast<<<dim3(hgrid(s->n_e, 2048), 3), HTPB, 0, st>>>(s->ecols, s->tcols, s->gcols, d->cells, p);
    return launched();
}

namespace tv_hp {
// Scratch bytes of a table list (idx words of every lookup row, then the
// largest split table) and the lookup row count; 0 on a malformed list. A
// table takes at most 65535 splits (the bin-scan grid's y extent).
static size_t lu_need(const ZkmlTvB3LuTab* t, uint32_t ntab, uint64_t* total) {
    if (!t) return 0;
    const u128 cap = (u128)65535u * CHUNK;
    u128 idx = 0, part = 0;
    for (uint32_t i = 0; i < ntab; i++) {
        if (!t[i].src || t[i].log_rows > 16u) return 0;
        u128 n = 0;
        for (uint32_t j = 0; j < t[i].nsrc; j++) {
            if (t[i].src[j].k > 26u) return 0;
            n += (u128)1 << t[i].src[j].k;
            if (n > cap) return 0;
        }
        idx += n;
        const u128 ns = (n + CHUNK - 1) / CHUNK;
        const u128 pi = (ns ? ns : 1) << t[i].log_rows;
        part = pi > part ? pi : part;
    }
    const u128 bytes = 4 * (idx + part) + 256;
    if (bytes > ((u128)1 << 48)) return 0;
    if (total) *total = (uint64_t)idx;
    return (size_t)bytes;
}
}  // namespace tv_hp

// Scratch of zkml_tv_b3_lu_mults_dev in bytes (0 on a malformed table list).
extern "C" size_t zkml_tv_b3_lu_mults_scratch(const ZkmlTvB3LuTab* t, uint32_t ntab) {
    return tv_hp::lu_need(t, ntab, nullptr);
}

// Multiplicities of every table into its cells (canonical counts): index
// pass per lookup, bin-scan per table, then the split sums. *n_bad gains 1
// per lookup row whose tuple no table row holds. The scratch is zero after.
extern "C" int zkml_tv_b3_lu_mults_dev(uint64_t* cells, const ZkmlTvB3LuTab* t, uint32_t ntab, void* scratch,
                                       size_t scratch_bytes, unsigned long long* n_bad, cudaStream_t st) {
    using namespace tv_hp;
    if (!cells || !t || !scratch || !n_bad) return BZ_ERR_NULL;
    if ((uintptr_t)scratch & 3u) return BZ_ERR_IO;
    uint64_t total = 0;
    const size_t need = lu_need(t, ntab, &total);
    if (need == 0 || scratch_bytes < need) return BZ_ERR_IO;
    for (uint32_t i = 0; i < ntab; i++) {
        if (t[i].log_rows > 16u || t[i].nsrc == 0u || !t[i].src) return BZ_ERR_FORM;
        for (uint32_t j = 0; j < t[i].nsrc; j++) {
            const ZkmlTvB3LuSrc& s = t[i].src[j];
            const int w = src_width(s);
            if (w < 0 || s.k > 26u || ((s.kind == 0u || s.kind == 2u) && s.limbs != 1u && s.limbs != 2u)) return BZ_ERR_FORM;
            for (int q = 0; q < w; q++)
                if (s.lg[q] > s.k) return BZ_ERR_FORM;
        }
    }
    if (pending()) return BZ_ERR_LAUNCH;
    uint32_t* idx = (uint32_t*)scratch;
    uint32_t* part = idx + total;
    uint64_t at = 0;
    int rc = 0;
    for (uint32_t i = 0; i < ntab && rc == 0; i++) {
        const uint64_t i0 = at;
        for (uint32_t j = 0; j < t[i].nsrc; j++) {
            IdxP p;
            p.s = t[i].src[j];
            p.out = at;
            hp_k_lu_idx<<<hgrid(1ull << p.s.k, 2048), HTPB, 0, st>>>(cells, idx, n_bad, p);
            at += 1ull << p.s.k;
        }
        BinP bp;
        bp.i0 = i0;
        bp.n = at - i0;
        bp.nbin = 1u << t[i].log_rows;
        bp.chunk = CHUNK;
        const uint32_t ns = (uint32_t)((bp.n + CHUNK - 1) / CHUNK);
        hp_k_lu_bin<<<dim3((bp.nbin + HTPB - 1) / HTPB, ns), HTPB, 0, st>>>(idx, part, bp);
        SumP sp;
        sp.mult_cell = t[i].mult_cell;
        sp.nbin = bp.nbin;
        sp.nsplit = ns;
        hp_k_lu_sum<<<hgrid(bp.nbin, 256), HTPB, 0, st>>>(part, cells, sp);
        rc = launched();
    }
    const int sc = scrub(scratch, need, st);
    return rc ? rc : sc;
}

extern "C" int zkml_tv_b3_hn0_pack_dev(const ZkmlTvB3Hn0Args* a, cudaStream_t st) {
    using namespace tv_hp;
    if (!a || !a->n || !a->q || !a->q_lsb || !a->r_lo || !a->n_bad) return BZ_ERR_NULL;
    if (a->sh > 40u || a->rbits > 26u || a->cbits > 26u || a->rbits + a->cbits > 26u || a->qcap >= (1ull << 62))
        return BZ_ERR_FORM;
    if (pending()) return BZ_ERR_LAUNCH;
    Hn0P p;
    p.rbits = a->rbits;
    p.cbits = a->cbits;
    p.qcap = a->qcap;
    p.sh = a->sh;
    p.in_i64 = a->in_i64 ? 1u : 0u;
    p.transpose = a->transpose ? 1u : 0u;
    p.pad = 0;
    hp_k_hn0<<<hgrid(1ull << (a->rbits + a->cbits), 2048), HTPB, 0, st>>>(a->n, a->q, a->q_lsb, a->r_lo, a->n_bad, p);
    return launched();
}

extern "C" int zkml_tv_b3_norm_qle_toh_dev(const ZkmlTvB3QleArgs* a, cudaStream_t st) {
    using namespace tv_hp;
    if (!a || !a->q_lsb || !a->is_sh0 || !a->row_oh || !a->col_oh || !a->qle || !a->toh) return BZ_ERR_NULL;
    if (a->wbits > 16u || a->bbits > 16u || a->rows == 0u || a->rows > (1ull << 26)) return BZ_ERR_FORM;
    if (pending()) return BZ_ERR_LAUNCH;
    QleP p;
    p.rows = a->rows;
    p.wbits = a->wbits;
    p.bbits = a->bbits;
    hp_k_qle<<<hgrid(a->rows << a->wbits, 2048), HTPB, 0, st>>>(a->q_lsb, a->is_sh0, a->row_oh, a->col_oh, a->qle,
                                                                 a->toh, p);
    return launched();
}

// gamma, mu, beta (b3/lu_gamma, b3/lu_mu, b3/lu_beta) into chal[0..9).
extern "C" int zkml_tv_b3_lu_chal_dev(ZkmlTvBzcTx* tx, uint64_t* chal, cudaStream_t st) {
    using namespace tv_hp;
    if (!tx || !chal) return BZ_ERR_NULL;
    if (pending()) return BZ_ERR_LAUNCH;
    ChalP p;
    memset(&p, 0, sizeof p);
    mk_keys(&p.keys);
    p.tg = mk_tag("b3/lu_gamma");
    p.tm = mk_tag("b3/lu_mu");
    p.tb = mk_tag("b3/lu_beta");
    hp_k_lu_chal<<<1, 32, 0, st>>>(tx, chal, p);
    return launched();
}

extern "C" void zkml_tv_b3_leaf_plan_destroy(ZkmlTvB3LeafPlan* P) {
    if (!P) return;
    if (P->dmem) cudaFree(P->dmem);
    delete P;
}

extern "C" int zkml_tv_b3_leaf_plan_create(const ZkmlTvB3LeafSpec* s, ZkmlTvB3LeafPlan** out) {
    using namespace tv_hp;
    if (!s || !out) return BZ_ERR_NULL;
    *out = nullptr;
    if ((s->nlookup && (!s->lookups || !s->parts)) || (s->npart && !s->parts) || (s->nterm && !s->terms) ||
        (s->ntable && !s->tables))
        return BZ_ERR_NULL;
    if (s->nlookup + s->ntable == 0u || s->nlookup > 65535u || s->ntable > 65535u || s->nleaf > UINT64_MAX / 6u)
        return BZ_ERR_FORM;
    uint32_t uses1 = 0;
    std::vector<LfLookup> lk(s->nlookup);
    std::vector<LfPart> pt(s->npart);
    std::vector<LfTerm> tm(s->nterm);
    std::vector<LfTable> tb(s->ntable);
    std::vector<uint64_t> vals, rows;
    uint32_t kmax = 0, rmax = 0;
    auto in_leaves = [&](uint64_t o, uint64_t n) { return o <= s->nleaf && n <= s->nleaf - o; };
    for (uint32_t t = 0; t < s->nterm; t++) {
        const ZkmlTvB3LeafTerm& T = s->terms[t];
        LfTerm& d = tm[t];
        memset(&d, 0, sizeof d);
        if (T.kind > 2u || T.slot > 1u || T.log_size > 26u || T.top > 26u) return BZ_ERR_FORM;
        d.kind = T.kind;
        d.slot = T.slot;
        uses1 |= (T.kind != 1u && T.slot == 1u) ? 1u : 0u;
        d.log_size = T.log_size;
        d.top = T.top;
        d.cell = T.cell;
        for (int c = 0; c < 3; c++) {
            if (T.coef[c] >= P) return BZ_ERR_FORM;
            d.coef[c] = T.coef[c];
        }
        if (T.kind != 0u) {
            if (!T.vals) return BZ_ERR_NULL;
            d.vals = vals.size();
            for (uint64_t i = 0; i < (3ull << T.top); i++) {
                if (T.vals[i] >= P) return BZ_ERR_FORM;
                vals.push_back(T.vals[i]);
            }
        }
    }
    for (uint32_t i = 0; i < s->npart; i++) {
        const ZkmlTvB3LeafPart& Q = s->parts[i];
        if (Q.t0 > Q.t1 || Q.t1 > s->nterm) return BZ_ERR_FORM;
        for (int c = 0; c < 3; c++)
            if (Q.c[c] >= P) return BZ_ERR_FORM;
        memcpy(pt[i].c, Q.c, 24);
        pt[i].t0 = Q.t0;
        pt[i].t1 = Q.t1;
    }
    for (uint32_t l = 0; l < s->nlookup; l++) {
        const ZkmlTvB3LeafLookup& L = s->lookups[l];
        if (L.k > 26u || L.p0 > L.p1 || L.p1 > s->npart || !in_leaves(L.out, 1ull << L.k)) return BZ_ERR_FORM;
        for (uint32_t i = L.p0; i < L.p1; i++)
            for (uint32_t t = pt[i].t0; t < pt[i].t1; t++)
                if ((tm[t].kind == 0u && tm[t].log_size > L.k) || (tm[t].kind != 0u && tm[t].top > L.k))
                    return BZ_ERR_FORM;
        lk[l].k = L.k;
        lk[l].p0 = L.p0;
        lk[l].p1 = L.p1;
        lk[l].pad = 0;
        lk[l].tag = L.tag;
        lk[l].out = L.out;
        kmax = L.k > kmax ? L.k : kmax;
    }
    for (uint32_t i = 0; i < s->ntable; i++) {
        const ZkmlTvB3LeafTable& T = s->tables[i];
        if (T.log_rows > 26u || T.slot > 1u || !in_leaves(T.out, 1ull << T.log_rows)) return BZ_ERR_FORM;
        if (!T.range && (T.width == 0u || T.width > 8u || !T.rows)) return BZ_ERR_FORM;
        LfTable& d = tb[i];
        memset(&d, 0, sizeof d);
        d.log_rows = T.log_rows;
        d.width = T.range ? 1u : T.width;
        d.range = T.range ? 1u : 0u;
        d.slot = T.slot;
        uses1 |= T.slot;
        d.tag = T.tag;
        d.mult_cell = T.mult_cell;
        d.out = T.out;
        if (!T.range) {
            d.rows = rows.size();
            for (uint64_t r = 0; r < ((uint64_t)T.width << T.log_rows); r++) {
                if (T.rows[r] >= P) return BZ_ERR_FORM;
                rows.push_back(T.rows[r]);
            }
        }
        rmax = T.log_rows > rmax ? T.log_rows : rmax;
    }
    auto up = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
    const size_t b1 = up(sizeof(LfLookup) * (lk.size() + 1)), b2 = up(sizeof(LfPart) * (pt.size() + 1));
    const size_t b3 = up(sizeof(LfTerm) * (tm.size() + 1)), b4 = up(sizeof(LfTable) * (tb.size() + 1));
    const size_t b5 = up(8 * (vals.size() + 1)), b6 = up(8 * (rows.size() + 1));
    ZkmlTvB3LeafPlan* P = new ZkmlTvB3LeafPlan();
    P->dmem = nullptr;
    if (cudaMalloc(&P->dmem, b1 + b2 + b3 + b4 + b5 + b6) != cudaSuccess) {
        P->dmem = nullptr;
        zkml_tv_b3_leaf_plan_destroy(P);
        return BZ_ERR_IO;
    }
    P->dmem_bytes = b1 + b2 + b3 + b4 + b5 + b6;
    char* b = (char*)P->dmem;
    P->lp.lk = (const LfLookup*)b;
    P->lp.pt = (const LfPart*)(b + b1);
    P->lp.tm = (const LfTerm*)(b + b1 + b2);
    P->lp.tb = (const LfTable*)(b + b1 + b2 + b3);
    P->lp.vals = (const uint64_t*)(b + b1 + b2 + b3 + b4);
    P->lp.rows = (const uint64_t*)(b + b1 + b2 + b3 + b4 + b5);
    auto put = [](const void* d, const void* h, size_t n) {
        return n == 0 || cudaMemcpy(const_cast<void*>(d), h, n, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    bool ok = put(P->lp.lk, lk.data(), sizeof(LfLookup) * lk.size()) && put(P->lp.pt, pt.data(), sizeof(LfPart) * pt.size());
    ok = ok && put(P->lp.tm, tm.data(), sizeof(LfTerm) * tm.size()) && put(P->lp.tb, tb.data(), sizeof(LfTable) * tb.size());
    ok = ok && put(P->lp.vals, vals.data(), 8 * vals.size()) && put(P->lp.rows, rows.data(), 8 * rows.size());
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) {
        zkml_tv_b3_leaf_plan_destroy(P);
        return BZ_ERR_IO;
    }
    P->nlookup = s->nlookup;
    P->ntable = s->ntable;
    P->kmax = kmax;
    P->rmax = rmax;
    P->uses_slot1 = uses1;
    P->nleaf = s->nleaf;
    *out = P;
    return 0;
}

// Every leaf of the plan into `leaves` (6 words per leaf): o0, o1 the oracle
// cells of slots 0 and 1, chal the 9 words of zkml_tv_b3_lu_chal_dev.
extern "C" int zkml_tv_b3_logup_leaves_dev(const ZkmlTvB3LeafPlan* P, const uint64_t* o0, const uint64_t* o1,
                                           const uint64_t* chal, uint64_t* leaves, uint64_t leaf_words,
                                           cudaStream_t st) {
    using namespace tv_hp;
    if (!P || !o0 || !chal || !leaves || (P->uses_slot1 && !o1)) return BZ_ERR_NULL;
    if (P->nleaf > UINT64_MAX / 6u || leaf_words < 6u * P->nleaf) return BZ_ERR_IO;
    if (pending()) return BZ_ERR_LAUNCH;
    const uint64_t* s1 = o1 ? o1 : o0;
    if (P->nlookup)
        hp_k_leaf<<<dim3(hgrid(1ull << P->kmax, 1024), P->nlookup), HTPB, 0, st>>>(o0, s1, chal, leaves, P->lp);
    if (P->ntable)
        hp_k_tleaf<<<dim3(hgrid(1ull << P->rmax, 1024), P->ntable), HTPB, 0, st>>>(o0, s1, chal, leaves, P->lp);
    return launched();
}

#ifdef TV_B3_BZC_MAIN
// Standalone harness: transcript KATs of the device chain against the host
// BLAKE3 chain, bzc determinism and R-SC3, packer parity against independent
// host references (table rows built from their b1_k17 definitions), paired
// negative controls, median timings. The proof parity against prove_bzc runs
// in the Rust tests of src/tv/b3_bzc_gpu.rs.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

namespace tv_kat {
using namespace tv_bzc;

static int g_fail = 0, g_pass = 0;
static bool g_no_plant = false;
#define KCHECK(c, ...)              \
    do {                            \
        if (c) {                    \
            g_pass++;               \
        } else {                    \
            g_fail++;               \
            printf("FAIL ");        \
            printf(__VA_ARGS__);    \
            printf("\n");           \
        }                           \
    } while (0)
#define CU(x)                                                                          \
    do {                                                                               \
        cudaError_t e_ = (x);                                                          \
        if (e_ != cudaSuccess) {                                                       \
            printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__);         \
            exit(2);                                                                   \
        }                                                                              \
    } while (0)

struct Rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return next() % n; }
    uint64_t fe() { return next() % P; }
};
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}
template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, sizeof(T) * (n ? n : 1)));
    CU(cudaMemset(p, 0, sizeof(T) * (n ? n : 1)));
    return p;
}
template <class T>
static void h2d(T* d, const std::vector<T>& h) {
    CU(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
}
template <class T>
static std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    CU(cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost));
    return h;
}

// ---- host chain (fs.rs Blake3Chain)
static void hb3_derive(const uint32_t ckey[8], const uint8_t* m, size_t n, uint8_t out[32]) {
    HB3 h;
    hb3_init(h, ckey, B3_DKM);
    hb3_update(h, m, n);
    hb3_final(h, out);
}
struct HCh {
    uint8_t s[32];
    uint64_t idx;
};
static void h_hdr(std::vector<uint8_t>& f, uint8_t kind, const char* tag, uint64_t len) {
    const size_t tl = strlen(tag);
    f.push_back(kind);
    f.push_back((uint8_t)tl);
    f.insert(f.end(), tag, tag + tl);
    for (int i = 0; i < 8; i++) f.push_back((uint8_t)(len >> (8 * i)));
}
static void h_absorb(HCh& c, const Keys& K, const char* tag, const uint8_t* pay, size_t n) {
    std::vector<uint8_t> f(c.s, c.s + 32);
    h_hdr(f, 0xA5, tag, n);
    f.insert(f.end(), pay, pay + n);
    hb3_derive(K.ab, f.data(), f.size(), c.s);
}
static E3 h_squeeze(HCh& c, const Keys& K, const char* tag) {
    uint64_t co[3];
    for (uint32_t i = 0; i < 3; i++) {
        std::vector<uint8_t> f(c.s, c.s + 32);
        h_hdr(f, 0x5A, tag, 0);
        for (int b = 0; b < 8; b++) f.push_back((uint8_t)(c.idx >> (8 * b)));
        for (int b = 0; b < 4; b++) f.push_back((uint8_t)(i >> (8 * b)));
        uint8_t d[32];
        hb3_derive(K.ch, f.data(), f.size(), d);
        uint32_t w[8];
        hb3_words(d, w, 8);
        co[i] = le256(w);
    }
    std::vector<uint8_t> f(c.s, c.s + 32);
    h_hdr(f, 0x5A, tag, 0);
    for (int b = 0; b < 8; b++) f.push_back((uint8_t)(c.idx >> (8 * b)));
    hb3_derive(K.ra, f.data(), f.size(), c.s);
    c.idx++;
    return e3(co[0], co[1], co[2]);
}
static bool e_eq(E3 a, E3 b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2; }
static uint64_t h_pow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = gl_mul(r, a);
        a = gl_mul(a, a);
        e >>= 1;
    }
    return r;
}
static E3 h_inv(E3 a) {
    const uint64_t b0 = gl_sub(gl_mul(a.c0, a.c0), gl_mul(7, gl_mul(a.c1, a.c2)));
    const uint64_t b1 = gl_sub(gl_mul(7, gl_mul(a.c2, a.c2)), gl_mul(a.c0, a.c1));
    const uint64_t b2 = gl_sub(gl_mul(a.c1, a.c1), gl_mul(a.c0, a.c2));
    const uint64_t n = gl_add(gl_mul(a.c0, b0), gl_mul(7, gl_add(gl_mul(a.c1, b2), gl_mul(a.c2, b1))));
    const uint64_t ni = h_pow(n, P - 2);
    return e3(gl_mul(b0, ni), gl_mul(b1, ni), gl_mul(b2, ni));
}

// ---- KAT 1: statement frames, tau and alpha squeezes on the device chain
static void kat_transcript() {
    Keys K;
    mk_keys(&K);
    const size_t plens[] = {0, 1, 100, 970, 971, 972, 1995, 1996, 3019, 70000, 200000};
    Rng rng{0x5452414E};
    ZkmlTvBzcTx* dtx = dalloc<ZkmlTvBzcTx>(1);
    BzState* dS = dalloc<BzState>(1);
    int n_ok = 0;
    for (size_t pl : plens) {
        for (int nfr = 1; nfr <= 2; nfr++) {
            HCh hc;
            for (int i = 0; i < 32; i++) hc.s[i] = (uint8_t)rng.next();
            hc.idx = rng.below(1000);
            ZkmlTvBzcTx tx;
            memcpy(tx.s, hc.s, 32);
            tx.idx = hc.idx;
            CU(cudaMemcpy(dtx, &tx, sizeof tx, cudaMemcpyHostToDevice));
            std::vector<std::vector<uint8_t>> pays(nfr);
            const char* tags[2] = {"b3/cast_stmt", "b3/bzc_stmt"};
            std::vector<uint32_t> words;
            SetupP sp;
            memset(&sp, 0, sizeof sp);
            sp.keys = K;
            sp.t_tau = mk_tag("b3/bzc_tau");
            sp.t_alpha = mk_tag("b3/bzc_alpha");
            sp.k = 3;
            sp.nframe = (uint32_t)nfr;
            for (int f = 0; f < nfr; f++) {
                const size_t n = f == 0 ? pl : 37;
                pays[f].resize(n);
                for (auto& b : pays[f]) b = (uint8_t)rng.next();
                std::vector<uint8_t> body(32, 0);
                h_hdr(body, 0xA5, tags[f], n);
                body.insert(body.end(), pays[f].begin(), pays[f].end());
                sp.flen[f] = (uint32_t)(body.size() - 32);
                const size_t nch = (body.size() + 1023) / 1024;
                body.resize(nch * 1024, 0);
                sp.foff[f] = words.size();
                for (size_t i = 0; i < body.size(); i += 4)
                    words.push_back(body[i] | (body[i + 1] << 8) | (body[i + 2] << 16) | ((uint32_t)body[i + 3] << 24));
                h_absorb(hc, K, tags[f], pays[f].data(), n);
            }
            uint32_t* dw = dalloc<uint32_t>(words.size());
            h2d(dw, words);
            bz_k_setup<<<1, TPB>>>(dtx, dS, dw, sp);
            CU(cudaDeviceSynchronize());
            E3 ht[3];
            for (int i = 0; i < 3; i++) ht[i] = h_squeeze(hc, K, "b3/bzc_tau");
            const E3 ha = h_squeeze(hc, K, "b3/bzc_alpha");
            BzState S;
            CU(cudaMemcpy(&S, dS, sizeof S, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(&tx, dtx, sizeof tx, cudaMemcpyDeviceToHost));
            bool ok = memcmp(tx.s, hc.s, 32) == 0 && tx.idx == hc.idx && e_eq(ld3(S.apow[1]), ha);
            for (int i = 0; i < 3; i++) ok = ok && e_eq(ld3(S.tau[i]), ht[i]);
            E3 a2 = e_mul(ha, ha);
            ok = ok && e_eq(ld3(S.apow[2]), a2) && e_eq(ld3(S.apow[1023]), [&] {
                     E3 r = e_one();
                     for (int i = 0; i < 1023; i++) r = e_mul(r, ha);
                     return r;
                 }());
            KCHECK(ok, "transcript KAT plen %zu frames %d", pl, nfr);
            n_ok += ok;
            CU(cudaFree(dw));
        }
    }
    printf("KAT transcript: %d/%zu frame sets equal to the host chain (tau, alpha, alpha^g, state)\n", n_ok,
           2 * (sizeof plens / sizeof plens[0]));
    CU(cudaFree(dtx));
    CU(cudaFree(dS));
}

// ---- synthetic bzc statement (cast-like: ~40 gates of degree <= 3, Eq and
// Low(m) weights, 1 rotated read with 256 addends)
struct Synth {
    uint32_t k, nf, ng;
    std::vector<uint32_t> gm, gw, mf, fa, fx, mr, degs;
    std::vector<uint64_t> mc, wts, blocks, homes;
    std::vector<ZkmlTvBzcAtom> atoms;
    std::vector<uint64_t> rows, vals;
    ZkmlTvBzcRead rd;
    uint64_t *cells, *mcells, ncells, nmask;
    std::vector<uint8_t> stmt_pay;
    ZkmlTvBzcFrame fr;
    ZkmlTvBzcStatement st;
};
static void synth_build(Synth& y, uint32_t k, uint64_t seed) {
    Rng rng{seed};
    y.k = k;
    const uint32_t ncol = 8, ntile = 4, tl = k - 7;
    y.nf = ncol + ntile;
    y.ncells = (uint64_t)ncol << k;
    y.ncells += (uint64_t)ntile << tl;
    std::vector<uint64_t> h(y.ncells);
    for (auto& v : h) v = rng.below(1u << 24);
    y.cells = dalloc<uint64_t>(y.ncells);
    h2d(y.cells, h);
    for (uint32_t a = 0; a < y.nf; a++) {
        ZkmlTvBzcAtom A;
        memset(&A, 0, sizeof A);
        A.base = y.cells;
        A.ncells = y.ncells;
        A.oracle = 11;
        A.log_size = (uint8_t)(a < ncol ? k : tl);
        A.offset = a < ncol ? ((uint64_t)a << k) : (((uint64_t)ncol << k) + ((uint64_t)(a - ncol) << tl));
        y.atoms.push_back(A);
    }
    y.gm.push_back(0);
    y.mf.push_back(0);
    y.ng = 40;
    for (uint32_t g = 0; g < y.ng; g++) {
        const uint32_t nm = 1 + (uint32_t)rng.below(3);
        for (uint32_t m = 0; m < nm; m++) {
            const uint32_t deg = 1 + (uint32_t)rng.below(3);
            std::vector<uint32_t> used;
            uint32_t left = deg;
            while (left) {
                uint32_t a = (uint32_t)rng.below(y.nf);
                if (std::find(used.begin(), used.end(), a) != used.end()) continue;
                const uint32_t e = 1 + (uint32_t)rng.below(left);
                used.push_back(a);
                y.fa.push_back(a);
                y.fx.push_back(e);
                left -= e;
            }
            y.mf.push_back((uint32_t)y.fa.size());
            const int cls = (int)rng.below(4);
            if (cls == 0) y.mc.insert(y.mc.end(), {1, 0, 0});
            else if (cls == 1) y.mc.insert(y.mc.end(), {P - 1, 0, 0});
            else if (cls == 2) y.mc.insert(y.mc.end(), {rng.fe(), 0, 0});
            else y.mc.insert(y.mc.end(), {rng.fe(), rng.fe(), rng.fe()});
        }
        y.gm.push_back((uint32_t)(y.mf.size() - 1));
        y.gw.push_back(g % 3 == 2 ? 1u : 0u);
    }
    y.wts = {0, 1 + 7};  // Eq, Low(7)
    y.mr.assign(y.nf, k - 1);
    y.degs.assign(k, RDMIN);
    // mask cells: blocks then homes
    y.st = ZkmlTvBzcStatement{};
    uint64_t at = 0;
    y.blocks.resize(k);
    y.homes.resize(y.nf);
    {
        ZkmlTvBzcStatement t{};
        t.k = k;
        t.nf = y.nf;
        t.ngates = y.ng;
        t.gate_mono = y.gm.data();
        t.mono_fac = y.mf.data();
        t.fac_atom = y.fa.data();
        t.fac_exp = y.fx.data();
        round_degs(t, y.mr.data(), y.degs.data());
    }
    for (uint32_t j = 0; j < k; j++) {
        y.blocks[j] = at;
        at += 32;
    }
    for (uint32_t a = 0; a < y.nf; a++) {
        y.homes[a] = at;
        at += 4;
    }
    y.nmask = at;
    std::vector<uint64_t> mh(at);
    for (auto& v : mh) v = rng.fe();
    y.mcells = dalloc<uint64_t>(at);
    h2d(y.mcells, mh);
    for (uint32_t i = 0; i < 256; i++) {
        y.rows.push_back(((uint64_t)i << (k - 8)) | rng.below(1u << (k - 8)));
        y.vals.push_back(P - (1ull << 24));
    }
    std::sort(y.rows.begin(), y.rows.end());
    y.rows.erase(std::unique(y.rows.begin(), y.rows.end()), y.rows.end());
    y.vals.resize(y.rows.size());
    y.rd = ZkmlTvBzcRead{0, 8, (uint64_t)y.rows.size(), 8421505u, y.rows.data(), y.vals.data()};
    y.stmt_pay.resize(4000);
    for (auto& b : y.stmt_pay) b = (uint8_t)rng.next();
    y.fr = ZkmlTvBzcFrame{(const uint8_t*)"b3/bzc_stmt", 11, y.stmt_pay.data(), y.stmt_pay.size()};
    ZkmlTvBzcStatement& s = y.st;
    s.k = k;
    s.nf = y.nf;
    s.ngates = y.ng;
    s.nmono = (uint32_t)(y.mf.size() - 1);
    s.nfac = (uint32_t)y.fa.size();
    s.nweight = 2;
    s.nread = 1;
    s.nframe = 1;
    s.bind = 0;
    s.gate_mono = y.gm.data();
    s.gate_weight = y.gw.data();
    s.mono_fac = y.mf.data();
    s.mono_coef = y.mc.data();
    s.fac_atom = y.fa.data();
    s.fac_exp = y.fx.data();
    s.weights = y.wts.data();
    s.atoms = y.atoms.data();
    s.reads = &y.rd;
    s.mask_round = y.mr.data();
    s.degs = y.degs.data();
    s.mask_cells = y.mcells;
    s.nmask = y.nmask;
    s.mask_oracle = 12;
    s.blocks = y.blocks.data();
    s.homes = y.homes.data();
    s.frames = &y.fr;
}

static void kat_bzc(uint32_t k, int reps, bool bench) {
    Synth y;
    synth_build(y, k, 0xB2C0 + k);
    ZkmlTvBzcPlan* pl = nullptr;
    int rc = zkml_tv_b3_bzc_plan_create(&y.st, &pl);
    KCHECK(rc == 0, "bzc plan k=%u rc=%d", k, rc);
    if (rc) return;
    const size_t wb = zkml_tv_b3_bzc_work_bytes(pl);
    const int pw = zkml_tv_b3_bzc_proof_words(pl);
    void* work = nullptr;
    CU(cudaMalloc(&work, wb));
    CU(cudaMemset(work, 0, wb));
    uint64_t* proof = dalloc<uint64_t>(pw);
    ZkmlTvBzcTx* tx = dalloc<ZkmlTvBzcTx>(1);
    ZkmlTvBzcTx tx0;
    for (int i = 0; i < 8; i++) tx0.s[i] = 0x01020304u * (i + 1);
    tx0.idx = 9;
    ZkmlTvBzcDevIO io{tx, proof, work, wb};
    auto run = [&](std::vector<uint64_t>& pf, ZkmlTvBzcTx& t1) {
        CU(cudaMemcpy(tx, &tx0, sizeof tx0, cudaMemcpyHostToDevice));
        CU(cudaMemset(proof, 0xFF, 8 * pw));
        const int r = zkml_tv_b3_bzc_prove_dev(pl, &io, 0);
        CU(cudaDeviceSynchronize());
        pf = d2h(proof, pw);
        CU(cudaMemcpy(&t1, tx, sizeof t1, cudaMemcpyDeviceToHost));
        return r;
    };
    std::vector<uint64_t> p1, p2;
    ZkmlTvBzcTx t1, t2;
    rc = run(p1, t1);
    KCHECK(rc == 0, "bzc prove k=%u rc=%d", k, rc);
    run(p2, t2);
    bool canon = true;
    for (uint64_t w : p1) canon = canon && w < P;
    KCHECK(p1 == p2 && memcmp(&t1, &t2, sizeof t1) == 0, "bzc relaunch determinism k=%u", k);
    KCHECK(canon, "bzc proof words canonical k=%u", k);
    KCHECK(t1.idx == tx0.idx + 2 * k + 2, "bzc squeeze count k=%u idx %llu", k, (unsigned long long)t1.idx);
    // R-SC3: work zero after the proof (a 4 MiB prefix and the state)
    const size_t chk = wb < (4u << 20) ? wb : (4u << 20);
    std::vector<uint8_t> wz = d2h((const uint8_t*)work, chk);
    KCHECK(std::all_of(wz.begin(), wz.end(), [](uint8_t b) { return b == 0; }), "bzc work zero after proof k=%u", k);
    // sensitivity: 1 atom cell changed changes the proof
    {
        uint64_t one = 12345;
        uint64_t old;
        CU(cudaMemcpy(&old, y.cells + 3, 8, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(y.cells + 3, &one, 8, cudaMemcpyHostToDevice));
        std::vector<uint64_t> p3;
        ZkmlTvBzcTx t3;
        run(p3, t3);
        KCHECK(p3 != p1, "bzc proof depends on the cells k=%u", k);
        CU(cudaMemcpy(y.cells + 3, &old, 8, cudaMemcpyHostToDevice));
    }
    // planted error past the checks: the work is zero again (R-SC3 on error)
    {
        g_plant_fail = k / 2;
        CU(cudaMemset(work, 0x5A, chk));
        std::vector<uint64_t> p3;
        ZkmlTvBzcTx t3;
        const int r = run(p3, t3);
        g_plant_fail = 0xFFFFFFFFu;
        wz = d2h((const uint8_t*)work, chk);
        KCHECK(r == BZ_ERR_ROUND && std::all_of(wz.begin(), wz.end(), [](uint8_t b) { return b == 0; }),
               "bzc R-SC3 on error k=%u rc=%d", k, r);
    }
    // canary: a skipped scrub leaves secret words (the zero check above is live)
    {
        g_plant_skip_scrub = true;
        std::vector<uint64_t> p3;
        ZkmlTvBzcTx t3;
        run(p3, t3);
        g_plant_skip_scrub = false;
        wz = d2h((const uint8_t*)work, chk);
        KCHECK(!std::all_of(wz.begin(), wz.end(), [](uint8_t b) { return b == 0; }), "bzc R-SC3 canary k=%u", k);
        CU(cudaMemset(work, 0, wb));
    }
    if (bench) {
        std::vector<double> t;
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        for (int r = 0; r < reps; r++) {
            CU(cudaMemcpy(tx, &tx0, sizeof tx0, cudaMemcpyHostToDevice));
            CU(cudaEventRecord(e0));
            zkml_tv_b3_bzc_prove_dev(pl, &io, 0);
            CU(cudaEventRecord(e1));
            CU(cudaEventSynchronize(e1));
            float ms;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(ms);
        }
        printf("BENCH bzc k=%u nf=%u gates=%u weights=Eq,Low(7) read rot=8 nadd=%zu degs[k-1]=%u: median %.3f ms "
               "(%d reps, work %.1f MiB, proof %d words)\n",
               k, y.nf, y.ng, y.rows.size(), y.degs[k - 1], median(t), reps, wb / 1048576.0, pw);
    }
    zkml_tv_b3_bzc_plan_destroy(pl);
    CU(cudaFree(work));
    CU(cudaFree(proof));
    CU(cudaFree(tx));
    CU(cudaFree(y.cells));
    CU(cudaFree(y.mcells));
}

// ---- host references for the packers (from the b1_k17 definitions)
static int64_t v10(int c) {
    if ((c & 0x7F) == 0x7F || c == 0x80) return INT64_MIN;
    const int64_t e = (c >> 3) & 15, m = c & 7;
    const int64_t mag = e == 0 ? 2 * m : (8 + m) << e;
    return (c & 0x80) ? -mag : mag;
}
static bool fiber10(int c, int64_t& lo, int64_t& hi, int64_t& la, int64_t& ha) {
    const int64_t v = v10(c);
    if (v == INT64_MIN) return false;
    const int mag = c & 0x7F;
    if (mag == 0) {
        lo = -1, hi = 1, la = 0, ha = 0;
    } else {
        const int64_t g = v < 0 ? -v : v, odd = mag & 1;
        lo = (g + v10(mag - 1)) / 2;
        if (mag == 0x7E) hi = g, ha = 0;
        else hi = (g + v10(mag + 1)) / 2, ha = odd;
        la = odd;
    }
    if (c & 0x80) {
        const int64_t a = lo, b = la;
        lo = -hi, hi = -a, la = ha, ha = b;
    }
    return true;
}
static uint64_t hfe(int64_t v) { return v >= 0 ? (uint64_t)v : P - (uint64_t)(-v); }
static uint64_t m0h(int c) {
    const int64_t v = v10(c);
    return v == INT64_MIN ? 0 : hfe(v / 2);
}

// 2-limb synthetic cast site: 2^ke elements in tiles of 2^ts, consistent
// bracket, shift, pow and TYPE_FP8 tuples (inactive tiles in zero state).
struct CastSyn {
    uint32_t ke, ts, kt;
    std::vector<uint64_t> code, tb, de, nzv, sw, ineg, fs, tm, lo, hi, m0;
};
static void cast_syn(CastSyn& c, uint32_t ke, uint32_t ts, uint64_t seed) {
    Rng rng{seed};
    c.ke = ke;
    c.ts = ts;
    c.kt = ke - ts;
    const uint64_t ne = 1ull << ke, nt = 1ull << c.kt;
    c.tb.resize(nt), c.de.resize(nt), c.nzv.resize(nt), c.sw.resize(nt), c.ineg.resize(nt), c.fs.resize(nt), c.tm.resize(nt);
    for (uint64_t t = 0; t < nt; t++) {
        const bool on = rng.below(8) != 0;
        if (on) {
            const int64_t de = (int64_t)rng.below(49), d = de - 8;
            c.de[t] = de, c.nzv[t] = 1;
            c.sw[t] = 1ull << std::max<int64_t>(10 - d, 0);
            c.tb[t] = 1ull << std::max<int64_t>(d - 10, 0);
            c.ineg[t] = d < 0;
            c.fs[t] = rng.below(7);
            c.tm[t] = 1ull << c.fs[t];
        } else {
            c.de[t] = 63, c.nzv[t] = 0, c.sw[t] = 0, c.tb[t] = 0, c.ineg[t] = 0, c.fs[t] = 0, c.tm[t] = 0;
        }
    }
    c.code.resize(ne), c.lo.resize(ne), c.hi.resize(ne), c.m0.resize(ne);
    for (uint64_t x = 0; x < ne; x++) {
        const uint64_t t = x >> ts;
        int cd = 0;
        if (c.nzv[t]) {
            do cd = (int)rng.below(256);
            while (v10(cd) == INT64_MIN);
        }
        c.code[x] = (uint64_t)cd;
        int64_t lo = 0, hi = 0, la, ha;
        if (!(c.tb[t] == 0 && cd == 0) && fiber10(cd, lo, hi, la, ha)) {
            lo = lo * (int64_t)c.tb[t] + la;
            hi = hi * (int64_t)c.tb[t] - ha;
        } else {
            lo = hi = 0;
        }
        c.lo[x] = hfe(lo), c.hi[x] = hfe(hi), c.m0[x] = m0h(cd);
    }
}

static void kat_packers(int reps, bool bench) {
    Rng rng{0x7061636B};
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    auto timed = [&](auto&& f) {
        std::vector<double> t;
        for (int r = 0; r < reps; r++) {
            CU(cudaEventRecord(e0));
            f();
            CU(cudaEventRecord(e1));
            CU(cudaEventSynchronize(e1));
            float ms;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(ms);
        }
        return median(t);
    };
    unsigned long long* nbad = dalloc<unsigned long long>(1);
    auto bad = [&]() {
        unsigned long long v;
        CU(cudaMemcpy(&v, nbad, 8, cudaMemcpyDeviceToHost));
        CU(cudaMemset(nbad, 0, 8));
        return v;
    };
    // dlogits, Nano head shape 256 x 4096, mant = ce_scale(255), em[255] = 0
    {
        const uint32_t rows = 256, vb = 12;
        const uint64_t n = (uint64_t)rows << vb, mant = 8421505;
        std::vector<uint64_t> cep(n);
        std::vector<int32_t> tg(rows);
        std::vector<uint8_t> em(rows, 1);
        em[255] = 0;
        for (auto& v : cep) v = rng.below((1u << 24) + 1);
        for (auto& t : tg) t = (int32_t)rng.below(4096);
        uint64_t* dcep = dalloc<uint64_t>(n);
        uint64_t* dout = dalloc<uint64_t>(n);
        int32_t* dtg = dalloc<int32_t>(rows);
        uint8_t* dem = dalloc<uint8_t>(rows);
        h2d(dcep, cep), h2d(dtg, tg), h2d(dem, em);
        ZkmlTvB3DlArgs a{dcep, dout, dtg, dem, nbad, mant, rows, vb};
        KCHECK(zkml_tv_b3_dlogits_dev(&a, 0) == 0, "dlogits launch");
        CU(cudaDeviceSynchronize());
        std::vector<uint64_t> out = d2h(dout, n);
        uint64_t mism = 0;
        auto ref = [&](uint64_t x) {
            const uint64_t s = x >> vb, v = x & 4095;
            if (!em[s]) return (uint64_t)0;
            const int64_t w = (int64_t)mant * ((int64_t)cep[x] - (v == (uint64_t)tg[s] ? (1ll << 24) : 0));
            return hfe(w);
        };
        for (uint64_t x = 0; x < n; x++) mism += out[x] != ref(x);
        KCHECK(mism == 0 && bad() == 0, "dlogits parity (%llu mismatches)", (unsigned long long)mism);
        printf("PARITY dlogits 256 x 4096 mant 8421505 em[255]=0: %llu/%llu words equal\n",
               (unsigned long long)(n - mism), (unsigned long long)n);
        // negative control: a tampered word of row 255 is refused by the parity gate
        uint64_t tw = 7;
        CU(cudaMemcpy(dout + (255ull << vb) + 9, &tw, 8, cudaMemcpyHostToDevice));
        out = d2h(dout, n);
        mism = 0;
        for (uint64_t x = 0; x < n; x++) mism += out[x] != ref(x);
        KCHECK(mism == 1, "dlogits row 255 tamper refused (%llu)", (unsigned long long)mism);
        printf("NEG dlogits row 255 tampered: refused (%llu mismatch)\n", (unsigned long long)mism);
        // out-of-range ce_p counted
        uint64_t big = (1ull << 24) + 1;
        CU(cudaMemcpy(dcep + 5, &big, 8, cudaMemcpyHostToDevice));
        zkml_tv_b3_dlogits_dev(&a, 0);
        CU(cudaDeviceSynchronize());
        KCHECK(bad() == 1, "dlogits ce_p domain refusal");
        CU(cudaMemcpy(dcep + 5, &cep[5], 8, cudaMemcpyHostToDevice));
        if (bench) printf("BENCH dlogits 256 x 4096: median %.3f ms\n", timed([&] { zkml_tv_b3_dlogits_dev(&a, 0); }));
        bad();
        cudaFree(dcep), cudaFree(dout), cudaFree(dtg), cudaFree(dem);
    }
    // cast expand + multiplicities: H2-like 2-limb site 2^20 elements, tiles of 2^7
    {
        CastSyn c;
        cast_syn(c, 20, 7, 0xCA57);
        const uint64_t ne = 1ull << c.ke, nt = 1ull << c.kt, ng = nt >> 5;
        std::vector<uint64_t> ec(6 * ne), tc(18 * nt), gc(2 * ng);
        for (uint64_t x = 0; x < ne; x++) {
            ec[x] = c.code[x];
            ec[ne + x] = rng.below(2);
            for (int q = 2; q < 6; q++) ec[q * ne + x] = rng.below(1u << 24);
        }
        for (uint64_t t = 0; t < nt; t++) {
            for (int q = 0; q < 18; q++) tc[q * nt + t] = rng.below(1u << 20);
            tc[2 * nt + t] = c.tb[t];    // TC_TB
            tc[3 * nt + t] = c.sw[t];    // TC_SW
            tc[5 * nt + t] = c.nzv[t];   // TC_NZ
            tc[6 * nt + t] = c.tm[t];    // TC_TMUL
            tc[11 * nt + t] = c.de[t];   // TC_DEFF
            tc[14 * nt + t] = c.fs[t];   // TC_FS
            tc[17 * nt + t] = c.ineg[t]; // TC_INEG
        }
        for (auto& v : gc) v = rng.below(64);
        uint64_t *dec_ = dalloc<uint64_t>(ec.size()), *dtc = dalloc<uint64_t>(tc.size()), *dgc = dalloc<uint64_t>(gc.size());
        h2d(dec_, ec), h2d(dtc, tc), h2d(dgc, gc);
        // oracle: 9 element columns, 18 tile columns, 2 row columns, then 3 mult slots
        ZkmlTvB3CastDst dst;
        for (auto& o : dst.off) o = ~0ull;
        uint64_t at = 0;
        const int el[9] = {0, 1, 2, 3, 4, 5, 6, 7, 27};
        for (int i : el) dst.off[i] = at, at += ne;
        const int tl[18] = {8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 22, 23, 24, 14, 28, 20, 21};
        for (int i : tl) dst.off[i] = at, at += nt;
        dst.off[25] = at, at += ng;
        dst.off[26] = at, at += ng;
        const uint64_t mB = at;
        at += 1u << 13;
        const uint64_t mS = at;
        at += 64;
        const uint64_t mT = at;
        at += 256;
        const uint64_t mP = at;
        at += 8;
        uint64_t* cells = dalloc<uint64_t>(at);
        dst.cells = cells;
        ZkmlTvB3CastSrc src{dec_, dtc, dgc, ne, nt, ng, ne, nt, ng, c.ts, 2};
        KCHECK(zkml_tv_b3_cast_expand_dev(&src, &dst, 0) == 0, "cast expand launch");
        CU(cudaDeviceSynchronize());
        std::vector<uint64_t> hc = d2h(cells, at);
        uint64_t mism = 0, tot = 0;
        auto cmp = [&](uint64_t off, uint64_t n, auto ref) {
            for (uint64_t x = 0; x < n; x++) mism += hc[off + x] != ref(x), tot++;
        };
        cmp(dst.off[0], ne, [&](uint64_t x) { return ec[x]; });
        cmp(dst.off[1], ne, [&](uint64_t x) { return ec[ne + x]; });
        cmp(dst.off[2], ne, [&](uint64_t x) { return c.lo[x]; });
        cmp(dst.off[3], ne, [&](uint64_t x) { return c.hi[x]; });
        cmp(dst.off[4], ne, [&](uint64_t x) { return ec[2 * ne + x]; });
        cmp(dst.off[5], ne, [&](uint64_t x) { return ec[3 * ne + x]; });
        cmp(dst.off[6], ne, [&](uint64_t x) { return ec[4 * ne + x]; });
        cmp(dst.off[7], ne, [&](uint64_t x) { return ec[5 * ne + x]; });
        cmp(dst.off[27], ne, [&](uint64_t x) { return c.m0[x]; });
        for (int q = 0; q < 18; q++) cmp(dst.off[tl[q]], nt, [&](uint64_t t) { return tc[q * nt + t]; });
        cmp(dst.off[25], ng, [&](uint64_t g) { return gc[g]; });
        cmp(dst.off[26], ng, [&](uint64_t g) { return gc[ng + g]; });
        KCHECK(mism == 0, "cast expand parity (%llu of %llu)", (unsigned long long)mism, (unsigned long long)tot);
        printf("PARITY cast expand 2-limb 2^20 elements: %llu/%llu cells equal (Lo, Hi, M0 against fiber10)\n",
               (unsigned long long)(tot - mism), (unsigned long long)tot);
        if (bench)
            printf("BENCH cast expand 2-limb 2^20 elements: median %.3f ms\n",
                   timed([&] { zkml_tv_b3_cast_expand_dev(&src, &dst, 0); }));
        // multiplicities: bracket(2L), shift(2L), TYPE_FP8, pow; 2 bracket sources
        ZkmlTvB3LuSrc sb{}, st_{}, sf{}, sp{};
        sb.kind = 0, sb.k = c.ke, sb.limbs = 2;
        const uint64_t bc[4] = {dst.off[0], dst.off[10], dst.off[2], dst.off[3]};
        const uint32_t bl[4] = {c.ke, c.kt, c.ke, c.ke};
        for (int q = 0; q < 4; q++) sb.col[q] = bc[q], sb.lg[q] = bl[q];
        st_.kind = 2, st_.k = c.kt, st_.limbs = 2;
        const uint64_t scol[5] = {dst.off[22], dst.off[13], dst.off[11], dst.off[10], dst.off[21]};
        for (int q = 0; q < 5; q++) st_.col[q] = scol[q], st_.lg[q] = c.kt;
        sf.kind = 1, sf.k = c.ke;
        sf.col[0] = dst.off[0], sf.col[1] = dst.off[27], sf.lg[0] = sf.lg[1] = c.ke;
        sp.kind = 3, sp.k = c.kt;
        const uint64_t pcol[3] = {dst.off[14], dst.off[13], dst.off[15]};
        for (int q = 0; q < 3; q++) sp.col[q] = pcol[q], sp.lg[q] = c.kt;
        ZkmlTvB3LuSrc s2[2] = {sb, sb};
        ZkmlTvB3LuTab tabs[4] = {{13, 2, mB, s2}, {6, 1, mS, &st_}, {8, 1, mT, &sf}, {3, 1, mP, &sp}};
        const size_t sbytes = zkml_tv_b3_lu_mults_scratch(tabs, 4);
        void* scr = nullptr;
        CU(cudaMalloc(&scr, sbytes));
        KCHECK(zkml_tv_b3_lu_mults_dev(cells, tabs, 4, scr, sbytes, nbad, 0) == 0, "lu mults launch");
        CU(cudaDeviceSynchronize());
        const unsigned long long b0 = bad();
        hc = d2h(cells, at);
        // host: the table rows from their definitions, lowest row per tuple
        std::map<std::vector<uint64_t>, uint64_t> rb, rs, rt, rp;
        {
            std::vector<std::vector<uint64_t>> rows = {{0, 0, 0, 0}};
            for (int e = 0; e <= 30; e++)
                for (int cd = 0; cd < 256; cd++) {
                    int64_t lo, hi, la, ha;
                    if (!fiber10(cd, lo, hi, la, ha)) continue;
                    rows.push_back({(uint64_t)cd, 1ull << e, hfe(lo * (1ll << e) + la), hfe(hi * (1ll << e) - ha)});
                }
            rows.resize(8192, {0, 0, 0, 0});
            for (size_t i = rows.size(); i-- > 0;) rb[rows[i]] = i;
            std::vector<std::vector<uint64_t>> sr;
            for (int de = 0; de <= 48; de++) {
                const int d = de - 8;
                sr.push_back({(uint64_t)de, 1, 1ull << std::max(10 - d, 0), 1ull << std::max(d - 10, 0), (uint64_t)(d < 0)});
            }
            sr.resize(64, {63, 0, 0, 0, 0});
            for (size_t i = sr.size(); i-- > 0;) rs[sr[i]] = i;
            for (int cd = 255; cd >= 0; cd--)
                rt[v10(cd) == INT64_MIN ? std::vector<uint64_t>{0, 0} : std::vector<uint64_t>{(uint64_t)cd, m0h(cd)}] = cd;
            std::vector<std::vector<uint64_t>> pr;
            for (int f = 0; f <= 6; f++) pr.push_back({(uint64_t)f, 1, 1ull << f});
            pr.push_back({0, 0, 0});
            for (size_t i = pr.size(); i-- > 0;) rp[pr[i]] = i;
        }
        std::vector<uint64_t> cb(8192), cs(64), ct(256), cp(8);
        uint64_t miss = 0;
        for (uint64_t x = 0; x < ne; x++) {
            const uint64_t t = x >> c.ts;
            auto f1 = rb.find({hc[dst.off[0] + x], hc[dst.off[10] + t], hc[dst.off[2] + x], hc[dst.off[3] + x]});
            if (f1 == rb.end()) miss++;
            else cb[f1->second] += 2;
            auto f2 = rt.find({hc[dst.off[0] + x], hc[dst.off[27] + x]});
            if (f2 == rt.end()) miss++;
            else ct[f2->second]++;
        }
        for (uint64_t t = 0; t < nt; t++) {
            auto f1 = rs.find({hc[dst.off[22] + t], hc[dst.off[13] + t], hc[dst.off[11] + t], hc[dst.off[10] + t],
                               hc[dst.off[21] + t]});
            if (f1 == rs.end()) miss++;
            else cs[f1->second]++;
            auto f2 = rp.find({hc[dst.off[14] + t], hc[dst.off[13] + t], hc[dst.off[15] + t]});
            if (f2 == rp.end()) miss++;
            else cp[f2->second]++;
        }
        uint64_t mm = 0;
        for (int i = 0; i < 8192; i++) mm += hc[mB + i] != cb[i];
        for (int i = 0; i < 64; i++) mm += hc[mS + i] != cs[i];
        for (int i = 0; i < 256; i++) mm += hc[mT + i] != ct[i];
        for (int i = 0; i < 8; i++) mm += hc[mP + i] != cp[i];
        KCHECK(miss == 0 && b0 == 0 && mm == 0, "lu mults parity (host miss %llu, n_bad %llu, %llu mismatches)",
               (unsigned long long)miss, b0, (unsigned long long)mm);
        printf("PARITY lu mults (bracket 2L x2 sources of 2^20, shift 2L, TYPE_FP8, pow): %llu/8520 counts equal, "
               "n_bad %llu\n",
               (unsigned long long)(8520 - mm), b0);
        std::vector<uint8_t> sz = d2h((const uint8_t*)scr, sbytes);
        KCHECK(std::all_of(sz.begin(), sz.end(), [](uint8_t b) { return b == 0; }), "lu mults scratch zero after");
        if (bench)
            printf("BENCH lu mults (4 tables, 2^21 + 2^20 + 2 x 2^13 lookup rows): median %.3f ms\n",
                   timed([&] { zkml_tv_b3_lu_mults_dev(cells, tabs, 4, scr, sbytes, nbad, 0); }));
        bad();
        // negative control: a tampered M0 cell is refused (no TYPE_FP8 row holds it)
        const uint64_t xm = 1000;
        uint64_t m0t = gl_add(hc[dst.off[27] + xm], 1);
        CU(cudaMemcpy(cells + dst.off[27] + xm, &m0t, 8, cudaMemcpyHostToDevice));
        zkml_tv_b3_lu_mults_dev(cells, tabs, 4, scr, sbytes, nbad, 0);
        CU(cudaDeviceSynchronize());
        const unsigned long long b1 = bad();
        KCHECK(b1 == 1, "M0 tamper refused (n_bad %llu)", b1);
        printf("NEG M0 cell tampered: refused (n_bad %llu)\n", b1);
        CU(cudaMemcpy(cells + dst.off[27] + xm, &hc[dst.off[27] + xm], 8, cudaMemcpyHostToDevice));
        zkml_tv_b3_lu_mults_dev(cells, tabs, 4, scr, sbytes, nbad, 0);
        CU(cudaDeviceSynchronize());
        bad();
        // LogUp leaves of the TYPE_FP8 and pow lookups and tables; balance sum p/q
        {
            ZkmlTvBzcTx* dtx = dalloc<ZkmlTvBzcTx>(1);
            uint64_t* chal = dalloc<uint64_t>(9);
            KCHECK(zkml_tv_b3_lu_chal_dev(dtx, chal, 0) == 0, "lu chal launch");
            std::vector<ZkmlTvB3LeafTerm> terms(5);
            for (auto& t : terms) memset(&t, 0, sizeof t);
            const uint64_t tc5[5] = {dst.off[0], dst.off[27], dst.off[14], dst.off[13], dst.off[15]};
            const uint32_t tg5[5] = {c.ke, c.ke, c.kt, c.kt, c.kt};
            for (int i = 0; i < 5; i++) terms[i].cell = tc5[i], terms[i].log_size = tg5[i], terms[i].coef[0] = 1;
            std::vector<ZkmlTvB3LeafPart> parts(5);
            for (int i = 0; i < 5; i++) {
                memset(&parts[i], 0, sizeof parts[i]);
                parts[i].t0 = i, parts[i].t1 = i + 1;
            }
            const uint64_t nl = ne + nt + 256 + 8;
            ZkmlTvB3LeafLookup lks[2] = {{c.ke, 0, 2, 0, 0x5306, 0}, {c.kt, 2, 5, 0, 0x5305, ne}};
            std::vector<uint64_t> trow, prow;
            for (int cd = 0; cd < 256; cd++) {
                const bool ok = v10(cd) != INT64_MIN;
                trow.push_back(ok ? (uint64_t)cd : 0), trow.push_back(ok ? m0h(cd) : 0);
            }
            for (int f = 0; f <= 6; f++) prow.insert(prow.end(), {(uint64_t)f, 1, 1ull << f});
            prow.insert(prow.end(), {0, 0, 0});
            ZkmlTvB3LeafTable tbs[2] = {{8, 2, 0, 0, 0x5306, trow.data(), mT, ne + nt},
                                        {3, 3, 0, 0, 0x5305, prow.data(), mP, ne + nt + 256}};
            ZkmlTvB3LeafSpec spec{2, 5, 5, 2, lks, parts.data(), terms.data(), tbs, nl};
            ZkmlTvB3LeafPlan* LP = nullptr;
            KCHECK(zkml_tv_b3_leaf_plan_create(&spec, &LP) == 0, "leaf plan");
            uint64_t* lv = dalloc<uint64_t>(6 * nl);
            KCHECK(zkml_tv_b3_logup_leaves_dev(LP, cells, nullptr, chal, lv, 6 * nl, 0) == 0, "leaves launch");
            CU(cudaDeviceSynchronize());
            std::vector<uint64_t> h = d2h(lv, 6 * nl), ch = d2h(chal, 9);
            hc = d2h(cells, at);
            const E3 gm = ld3(ch.data()), mu = ld3(ch.data() + 3), be = ld3(ch.data() + 6);
            auto den = [&](uint64_t tag, std::initializer_list<uint64_t> v) {
                E3 q = e_sub(gm, e_mulb(mu, tag)), bp = e_one();
                for (uint64_t w : v) q = e_sub(q, e_mulb(bp, w)), bp = e_mul(bp, be);
                return q;
            };
            uint64_t lm = 0;
            E3 bal = e_zero();
            for (uint64_t x = 0; x < ne; x++) {
                const E3 q = den(0x5306, {hc[dst.off[0] + x], hc[dst.off[27] + x]});
                lm += !e_eq(ld3(&h[6 * x]), e_one()) || !e_eq(ld3(&h[6 * x + 3]), q);
                bal = e_add(bal, h_inv(q));
            }
            for (uint64_t t = 0; t < nt; t++) {
                const E3 q = den(0x5305, {hc[dst.off[14] + t], hc[dst.off[13] + t], hc[dst.off[15] + t]});
                lm += !e_eq(ld3(&h[6 * (ne + t)]), e_one()) || !e_eq(ld3(&h[6 * (ne + t) + 3]), q);
                bal = e_add(bal, h_inv(q));
            }
            auto tsum = [&](uint64_t mcell, uint64_t base, uint64_t nr, uint64_t tag, const std::vector<uint64_t>& rows, int w,
                            const std::vector<uint64_t>& cells_h) {
                E3 s = e_zero();
                for (uint64_t r = 0; r < nr; r++) {
                    E3 q = e_sub(gm, e_mulb(mu, tag)), bp = e_one();
                    for (int i = 0; i < w; i++) q = e_sub(q, e_mulb(bp, rows[r * w + i])), bp = e_mul(bp, be);
                    const E3 p = e_base(gl_sub(0, cells_h[mcell + r]));
                    lm += !e_eq(ld3(&h[6 * (base + r)]), p) || !e_eq(ld3(&h[6 * (base + r) + 3]), q);
                    s = e_add(s, e_mul(p, h_inv(q)));
                }
                return s;
            };
            E3 b2 = e_add(bal, tsum(mT, ne + nt, 256, 0x5306, trow, 2, hc));
            b2 = e_add(b2, tsum(mP, ne + nt + 256, 8, 0x5305, prow, 3, hc));
            KCHECK(lm == 0, "leaf parity (%llu mismatches)", (unsigned long long)lm);
            KCHECK(e_eq(b2, e_zero()), "LogUp balance of the honest leaves");
            printf("PARITY LogUp leaves (TYPE_FP8 2^20 + pow 2^13 lookups, 2 tables): %llu/%llu leaves equal, balance %s\n",
                   (unsigned long long)(nl - lm), (unsigned long long)nl, e_eq(b2, e_zero()) ? "0" : "NONZERO");
            // negative control: a tampered LuMults cell breaks the balance
            uint64_t mt = hc[mT + 3] + 1;
            CU(cudaMemcpy(cells + mT + 3, &mt, 8, cudaMemcpyHostToDevice));
            zkml_tv_b3_logup_leaves_dev(LP, cells, nullptr, chal, lv, 6 * nl, 0);
            CU(cudaDeviceSynchronize());
            h = d2h(lv, 6 * nl);
            std::vector<uint64_t> hc2 = hc;
            hc2[mT + 3] = mt;
            lm = 0;
            E3 b3 = e_add(bal, tsum(mT, ne + nt, 256, 0x5306, trow, 2, hc2));
            b3 = e_add(b3, tsum(mP, ne + nt + 256, 8, 0x5305, prow, 3, hc2));
            KCHECK(!e_eq(b3, e_zero()) && lm == 0, "LuMults tamper refused by the balance");
            printf("NEG LuMults cell tampered: refused (LogUp balance nonzero)\n");
            CU(cudaMemcpy(cells + mT + 3, &hc[mT + 3], 8, cudaMemcpyHostToDevice));
            if (bench)
                printf("BENCH LogUp leaves (2^20 + 2^13 + 264 leaves): median %.3f ms\n",
                       timed([&] { zkml_tv_b3_logup_leaves_dev(LP, cells, nullptr, chal, lv, 6 * nl, 0); }));
            zkml_tv_b3_leaf_plan_destroy(LP);
            cudaFree(lv), cudaFree(chal), cudaFree(dtx);
        }
        cudaFree(scr), cudaFree(cells), cudaFree(dec_), cudaFree(dtc), cudaFree(dgc);
    }
    // HN0 fixed shift at F = 20 (sh0 8, Qcap 2^17), Nano 256 x 256 elements
    {
        const uint64_t R = 256, C = 256, n = R * C, qcap = 1ull << 17;
        const uint32_t sh = 8;
        std::vector<uint64_t> nin(n);
        for (auto& v : nin) {
            const int64_t s = (int64_t)rng.below(1ull << 26) - (1ll << 25);
            v = hfe(rng.below(16) == 0 ? (s & ~0xFFll) + 128 : s);
        }
        uint64_t *dn = dalloc<uint64_t>(n), *dq = dalloc<uint64_t>(n), *dl = dalloc<uint64_t>(n), *dr = dalloc<uint64_t>(n);
        h2d(dn, nin);
        for (int tr = 0; tr < 2; tr++) {
            ZkmlTvB3Hn0Args a{dn, dq, dl, dr, nbad, qcap, 8, 8, sh, 0, (uint32_t)tr, 0};
            KCHECK(zkml_tv_b3_hn0_pack_dev(&a, 0) == 0, "hn0 launch");
            CU(cudaDeviceSynchronize());
            const unsigned long long b = bad();
            std::vector<uint64_t> q = d2h(dq, n), l = d2h(dl, n), r = d2h(dr, n);
            uint64_t mm = 0, over = 0;
            for (uint64_t x = 0; x < n; x++) {
                const uint64_t src = tr ? (x % C) * R + x / C : x;
                const int64_t v = nin[src] > (P >> 1) ? -(int64_t)(P - nin[src]) : (int64_t)nin[src];
                const int64_t S = 1ll << sh;
                int64_t qd = v >= 0 ? v / S : -((-v + S - 1) / S);
                int64_t rr = v - qd * S;
                if (2 * rr > S || (2 * rr == S && (qd & 1))) qd++;
                const int64_t lsb = qd & 1, rv = v - qd * S + S / 2 - lsb;
                over += (uint64_t)std::llabs(qd) > qcap;
                mm += q[x] != hfe(qd) || l[x] != (uint64_t)lsb || r[x] != hfe(rv);
            }
            KCHECK(mm == 0 && b == over, "hn0 parity transpose=%d (%llu mismatches)", tr, (unsigned long long)mm);
            printf("PARITY HN0 sh 8 Qcap 2^17 256 x 256 transpose=%d: %llu/%llu elements equal (n_bad %llu = host %llu)\n", tr,
                   (unsigned long long)(n - mm), (unsigned long long)n, b, (unsigned long long)over);
        }
        ZkmlTvB3Hn0Args a{dn, dq, dl, dr, nbad, qcap, 8, 8, sh, 0, 0, 0};
        if (bench) printf("BENCH HN0 pack 2^16: median %.3f ms\n", timed([&] { zkml_tv_b3_hn0_pack_dev(&a, 0); }));
        bad();
        cudaFree(dn), cudaFree(dq), cudaFree(dl), cudaFree(dr);
    }
    // Qle and TOh adapter: 2^9 rows of 2^7 columns, blocks of 2^7 rows
    {
        const uint64_t rows = 512;
        const uint32_t wb = 7, bb = 7;
        const uint64_t n = rows << wb, nbk = rows >> bb;
        std::vector<uint64_t> ql(n), i0(rows), ro(rows), co(nbk << wb);
        for (auto& v : ql) v = rng.below(2);
        for (auto& v : i0) v = rng.below(2);
        for (auto& v : ro) v = rng.below(2);
        for (auto& v : co) v = rng.below(2);
        uint64_t *a1 = dalloc<uint64_t>(n), *a2 = dalloc<uint64_t>(rows), *a3 = dalloc<uint64_t>(rows),
                 *a4 = dalloc<uint64_t>(co.size()), *o1 = dalloc<uint64_t>(n), *o2 = dalloc<uint64_t>(n);
        h2d(a1, ql), h2d(a2, i0), h2d(a3, ro), h2d(a4, co);
        ZkmlTvB3QleArgs a{a1, a2, a3, a4, o1, o2, rows, wb, bb};
        KCHECK(zkml_tv_b3_norm_qle_toh_dev(&a, 0) == 0, "qle launch");
        CU(cudaDeviceSynchronize());
        std::vector<uint64_t> q = d2h(o1, n), t = d2h(o2, n);
        uint64_t mm = 0;
        for (uint64_t x = 0; x < n; x++) {
            const uint64_t s = x >> wb, j = x & ((1u << wb) - 1);
            mm += q[x] != ql[x] * (1 - i0[s]) || t[x] != ro[s] * co[((s >> bb) << wb) + j];
        }
        KCHECK(mm == 0, "qle/toh parity (%llu)", (unsigned long long)mm);
        printf("PARITY Qle/TOh 2^16: %llu/%llu elements equal\n", (unsigned long long)(n - mm), (unsigned long long)n);
        if (bench) printf("BENCH Qle/TOh 2^16: median %.3f ms\n", timed([&] { zkml_tv_b3_norm_qle_toh_dev(&a, 0); }));
        cudaFree(a1), cudaFree(a2), cudaFree(a3), cudaFree(a4), cudaFree(o1), cudaFree(o2);
    }
    cudaFree(nbad);
}

// ---- API guards: pending CUDA errors, k = 2, io overlap, slot 1, wrapped
// shapes, HN0 out of its domain. Each refusal has its accepted twin.
__global__ void kat_bad_cfg() {}

struct Tiny {
    std::vector<uint32_t> gm{0, 2}, gw{0}, mf{0, 2, 3}, fa{0, 1, 2}, fx{1, 1, 1}, mr, degs{0, 0};
    std::vector<uint64_t> mc{1, 0, 0, P - 1, 0, 0}, wts{0}, blocks{0, 32}, homes;
    std::vector<ZkmlTvBzcAtom> atoms;
    std::vector<uint8_t> pay = std::vector<uint8_t>(40, 0x3C);
    uint64_t *cells = nullptr, *mcells = nullptr;
    ZkmlTvBzcFrame fr;
    ZkmlTvBzcStatement st;
};
// k = 2: atoms a, b, c = a b, then nf - 3 free atoms, 4 cells each; gate
// a b - c under Eq, masks on round 1 (blocks at 0 and 32, homes from 64).
static void tiny_build(Tiny& y, uint32_t nf = 3) {
    Rng rng{0x711E};
    const uint32_t nc = std::max(64u, 4u * nf), nm = std::max(128u, 64u + 4u * nf);
    std::vector<uint64_t> h(nc, 0), m(nm);
    for (int x = 0; x < 4; x++) h[x] = rng.fe(), h[4 + x] = rng.fe(), h[8 + x] = gl_mul(h[x], h[4 + x]);
    for (auto& v : m) v = rng.fe();
    for (uint32_t x = 12; x < 4u * nf; x++) h[x] = rng.fe();
    y.cells = dalloc<uint64_t>(nc);
    y.mcells = dalloc<uint64_t>(nm);
    h2d(y.cells, h), h2d(y.mcells, m);
    y.mr.assign(nf, 1u);
    y.homes.clear();
    for (uint32_t a = 0; a < nf; a++) {
        ZkmlTvBzcAtom A;
        memset(&A, 0, sizeof A);
        A.base = y.cells, A.ncells = nc, A.oracle = 11, A.log_size = 2, A.offset = 4ull * a;
        y.atoms.push_back(A);
        y.homes.push_back(64u + 4ull * a);
    }
    y.fr = ZkmlTvBzcFrame{(const uint8_t*)"b3/bzc_stmt", 11, y.pay.data(), y.pay.size()};
    ZkmlTvBzcStatement& s = y.st;
    s = ZkmlTvBzcStatement{};
    s.k = 2, s.nf = nf, s.ngates = 1, s.nmono = 2, s.nfac = 3, s.nweight = 1, s.nread = 0, s.nframe = 1, s.bind = 0;
    s.gate_mono = y.gm.data(), s.gate_weight = y.gw.data(), s.mono_fac = y.mf.data(), s.mono_coef = y.mc.data();
    s.fac_atom = y.fa.data(), s.fac_exp = y.fx.data(), s.weights = y.wts.data(), s.atoms = y.atoms.data();
    s.mask_round = y.mr.data();
    round_degs(s, y.mr.data(), y.degs.data());
    s.degs = y.degs.data(), s.mask_cells = y.mcells, s.nmask = nm, s.mask_oracle = 12;
    s.blocks = y.blocks.data(), s.homes = y.homes.data(), s.frames = &y.fr;
}

// HN0 host reference in 128-bit math (in-domain elements only).
static void hn0_ref(int64_t v, uint32_t sh, int64_t& q, uint64_t& lsb, int64_t& rv) {
    const __int128 S = (__int128)1 << sh;
    __int128 fl = v >= 0 ? (__int128)v / S : -((-(__int128)v + S - 1) / S);
    const __int128 rem = (__int128)v - fl * S;
    if (2 * rem > S || (2 * rem == S && (fl & 1))) fl++;
    q = (int64_t)fl;
    lsb = (uint64_t)q & 1u;
    rv = (int64_t)((__int128)v - fl * S + S / 2 - (__int128)(sh ? lsb : 0u));
}

static void kat_p1() {
    int n_ok = 0, n_all = 0;
    auto check = [&](bool ok, const char* what) {
        KCHECK(ok, "P1 %s", what);
        n_ok += ok, n_all++;
    };
    // k = 2 bzc: plan, prove, determinism, squeeze count, work zero after
    Tiny y;
    tiny_build(y);
    ZkmlTvBzcPlan* pl = nullptr;
    check(zkml_tv_b3_bzc_plan_create(&y.st, &pl) == 0 && y.degs[0] == 3 && y.degs[1] == 5, "k=2 plan");
    if (!pl) return;
    const size_t wb = zkml_tv_b3_bzc_work_bytes(pl);
    const int pw = zkml_tv_b3_bzc_proof_words(pl);
    void* work = nullptr;
    CU(cudaMalloc(&work, wb));
    CU(cudaMemset(work, 0, wb));
    uint64_t* proof = dalloc<uint64_t>(pw);
    ZkmlTvBzcTx* tx = dalloc<ZkmlTvBzcTx>(1);
    ZkmlTvBzcTx tx0;
    for (int i = 0; i < 8; i++) tx0.s[i] = 0x0A0B0C0Du * (i + 3);
    tx0.idx = 4;
    ZkmlTvBzcDevIO io{tx, proof, work, wb};
    auto prove = [&](const ZkmlTvBzcDevIO& o, std::vector<uint64_t>& pf, ZkmlTvBzcTx& t1) {
        CU(cudaMemcpy(tx, &tx0, sizeof tx0, cudaMemcpyHostToDevice));
        CU(cudaMemset(proof, 0xFF, 8 * pw));
        const int r = zkml_tv_b3_bzc_prove_dev(pl, &o, 0);
        CU(cudaDeviceSynchronize());
        pf = d2h(proof, pw);
        CU(cudaMemcpy(&t1, tx, sizeof t1, cudaMemcpyDeviceToHost));
        return r;
    };
    std::vector<uint64_t> p1, p2;
    ZkmlTvBzcTx t1, t2;
    const int r1 = prove(io, p1, t1), r2 = prove(io, p2, t2);
    bool canon = true;
    for (uint64_t w : p1) canon = canon && w < P;
    std::vector<uint8_t> wz = d2h((const uint8_t*)work, wb);
    check(r1 == 0 && r2 == 0 && p1 == p2 && canon && t1.idx == tx0.idx + 2 * 2 + 2 &&
              std::all_of(wz.begin(), wz.end(), [](uint8_t b) { return b == 0; }),
          "k=2 prove (rc 0, deterministic, canonical, 6 squeezes, work zero)");
    // io overlap: work, proof or tx inside an atom buffer or the mask cells
    {
        ZkmlTvBzcDevIO o = io;
        o.work = y.cells;
        check(zkml_tv_b3_bzc_prove_dev(pl, &o, 0) == BZ_ERR_IO, "work inside the atom buffer refused");
        o = io;
        o.proof = y.mcells;
        check(zkml_tv_b3_bzc_prove_dev(pl, &o, 0) == BZ_ERR_IO, "proof inside the mask cells refused");
        o = io;
        o.tx = reinterpret_cast<ZkmlTvBzcTx*>(y.cells + 16);
        check(zkml_tv_b3_bzc_prove_dev(pl, &o, 0) == BZ_ERR_IO, "tx inside the atom buffer refused");
        std::vector<uint64_t> p3;
        ZkmlTvBzcTx t3;
        check(prove(io, p3, t3) == 0 && p3 == p1, "disjoint io accepted");
    }
    // a frame length past 2^64 - 10 refused before its sum wraps
    {
        Tiny z;
        tiny_build(z);
        z.fr.len = ~0ull - 4u;
        ZkmlTvBzcPlan* q = nullptr;
        check(zkml_tv_b3_bzc_plan_create(&z.st, &q) == BZ_ERR_LONG && !q, "frame len 2^64 - 5 refused");
        CU(cudaFree(z.cells));
        CU(cudaFree(z.mcells));
    }
    // nf 77 (N12N14) and 128 (2 passes of 64 atoms) prove; 129 is refused
    for (uint32_t nfw : {77u, 128u}) {
        Tiny z;
        tiny_build(z, nfw);
        ZkmlTvBzcPlan* q = nullptr;
        bool ok = zkml_tv_b3_bzc_plan_create(&z.st, &q) == 0 && q;
        if (ok) {
            const size_t zb = zkml_tv_b3_bzc_work_bytes(q);
            const int zw = zkml_tv_b3_bzc_proof_words(q);
            void* zwk = nullptr;
            CU(cudaMalloc(&zwk, zb));
            CU(cudaMemset(zwk, 0, zb));
            uint64_t* zp = dalloc<uint64_t>(zw);
            ZkmlTvBzcTx* zt = dalloc<ZkmlTvBzcTx>(1);
            const ZkmlTvBzcDevIO zio{zt, zp, zwk, zb};
            std::vector<uint64_t> f[2];
            ZkmlTvBzcTx t[2];
            int r[2];
            for (int i = 0; i < 2; i++) {
                CU(cudaMemcpy(zt, &tx0, sizeof tx0, cudaMemcpyHostToDevice));
                CU(cudaMemset(zp, 0xFF, 8 * zw));
                r[i] = zkml_tv_b3_bzc_prove_dev(q, &zio, 0);
                CU(cudaDeviceSynchronize());
                f[i] = d2h(zp, zw);
                CU(cudaMemcpy(&t[i], zt, sizeof t[i], cudaMemcpyDeviceToHost));
            }
            bool cn = true;
            for (uint64_t w : f[0]) cn = cn && w < P;
            std::vector<uint8_t> zz = d2h((const uint8_t*)zwk, zb);
            ok = r[0] == 0 && r[1] == 0 && f[0] == f[1] && cn && zw > 3 * (int)nfw && t[0].idx == tx0.idx + 2 * 2 + 2 &&
                 std::all_of(zz.begin(), zz.end(), [](uint8_t b) { return b == 0; });
            cudaFree(zwk), cudaFree(zp), cudaFree(zt);
            zkml_tv_b3_bzc_plan_destroy(q);
        }
        char what[96];
        snprintf(what, sizeof what, "nf = %u prove (rc 0, deterministic, canonical, work zero)", nfw);
        check(ok, what);
        if (nfw == 128u) {
            z.st.nf = 129u;
            q = nullptr;
            check(zkml_tv_b3_bzc_plan_create(&z.st, &q) == BZ_ERR_FORM && !q, "nf = 129 refused");
        }
        CU(cudaFree(z.cells));
        CU(cudaFree(z.mcells));
    }
    // small packer, leaf and table arguments for every launching entry
    unsigned long long* nbad = dalloc<unsigned long long>(1);
    uint64_t *cep = dalloc<uint64_t>(2), *dl = dalloc<uint64_t>(2);
    int32_t* tg = dalloc<int32_t>(1);
    uint8_t* em = dalloc<uint8_t>(1);
    ZkmlTvB3DlArgs da{cep, dl, tg, em, nbad, 1, 1, 1};
    uint64_t *ec = dalloc<uint64_t>(16), *tcol = dalloc<uint64_t>(18), *gcol = dalloc<uint64_t>(2);
    uint64_t* c3 = dalloc<uint64_t>(512);
    ZkmlTvB3CastSrc cs{ec, tcol, gcol, 2, 1, 1, 2, 1, 1, 1, 1};
    ZkmlTvB3CastDst cd;
    cd.cells = c3;
    for (auto& o : cd.off) o = ~0ull;
    ZkmlTvB3LuSrc sf{};
    sf.kind = 1, sf.k = 1, sf.col[0] = 300, sf.col[1] = 302, sf.lg[0] = sf.lg[1] = 1;
    ZkmlTvB3LuTab tb{8, 1, 0, &sf};
    const size_t sb = zkml_tv_b3_lu_mults_scratch(&tb, 1);
    char* scr = nullptr;
    CU(cudaMalloc(&scr, sb + 8));
    CU(cudaMemset(scr, 0, sb + 8));
    uint64_t *hn = dalloc<uint64_t>(16), *hq = dalloc<uint64_t>(16), *hl = dalloc<uint64_t>(16), *hr = dalloc<uint64_t>(16);
    ZkmlTvB3Hn0Args ha{hn, hq, hl, hr, nbad, 100, 1, 1, 1, 1, 0, 0};
    uint64_t* q1 = dalloc<uint64_t>(6);
    ZkmlTvB3QleArgs qa{q1, q1 + 1, q1 + 2, q1 + 3, q1 + 4, q1 + 5, 1, 0, 0};
    ZkmlTvBzcTx* ctx = dalloc<ZkmlTvBzcTx>(1);
    uint64_t* chal = dalloc<uint64_t>(9);
    ZkmlTvB3LeafTable rt0{1, 1, 1, 0, 0x52, nullptr, 0, 0}, rt1{1, 1, 1, 1, 0x52, nullptr, 0, 0};
    ZkmlTvB3LeafSpec ls0{0, 0, 0, 1, nullptr, nullptr, nullptr, &rt0, 2}, ls1{0, 0, 0, 1, nullptr, nullptr, nullptr, &rt1, 2};
    ZkmlTvB3LeafPlan *L0 = nullptr, *L1 = nullptr;
    check(zkml_tv_b3_leaf_plan_create(&ls0, &L0) == 0 && zkml_tv_b3_leaf_plan_create(&ls1, &L1) == 0, "leaf plans");
    uint64_t* lv = dalloc<uint64_t>(12);
    uint64_t* c4 = dalloc<uint64_t>(8);
    auto all8 = [&](int* rc) {
        rc[0] = zkml_tv_b3_bzc_prove_dev(pl, &io, 0);
        rc[1] = zkml_tv_b3_dlogits_dev(&da, 0);
        rc[2] = zkml_tv_b3_cast_expand_dev(&cs, &cd, 0);
        rc[3] = zkml_tv_b3_lu_mults_dev(c3, &tb, 1, scr, sb, nbad, 0);
        rc[4] = zkml_tv_b3_hn0_pack_dev(&ha, 0);
        rc[5] = zkml_tv_b3_norm_qle_toh_dev(&qa, 0);
        rc[6] = zkml_tv_b3_lu_chal_dev(ctx, chal, 0);
        rc[7] = zkml_tv_b3_logup_leaves_dev(L0, c4, nullptr, chal, lv, 12, 0);
        rc[8] = zkml_tv_b3_bzc_scrub_dev(nullptr, 0, 0);
    };
    // a pending error: every entry refuses, launches nothing, keeps it
    if (!g_no_plant) {
        CU(cudaMemcpy(tx, &tx0, sizeof tx0, cudaMemcpyHostToDevice));
        CU(cudaDeviceSynchronize());
        kat_bad_cfg<<<1, 2048>>>();
        const cudaError_t e0 = cudaPeekAtLastError();
        int rc[9];
        all8(rc);
        const cudaError_t e1 = cudaPeekAtLastError();
        bool ok = e0 == cudaErrorInvalidConfiguration && e1 == e0;
        for (int i = 0; i < 9; i++) ok = ok && rc[i] == BZ_ERR_LAUNCH;
        check(ok, "pending CUDA error: 8 entries and the 0-byte scrub refuse, the error is kept");
        const cudaError_t e2 = cudaGetLastError();
        all8(rc);
        const cudaError_t e3 = cudaDeviceSynchronize();
        ok = e2 == cudaErrorInvalidConfiguration && e3 == cudaSuccess && cudaPeekAtLastError() == cudaSuccess;
        for (int i = 0; i < 9; i++) ok = ok && rc[i] == 0;
        check(ok, "cleared error: the same 9 calls accepted");
        CU(cudaMemset(nbad, 0, 8));
    }
    // wrapped or off-by-one shapes
    {
        ZkmlTvB3Hn0Args a = ha;
        a.rbits = 0xFFFFFFFFu, a.cbits = 1;
        check(zkml_tv_b3_hn0_pack_dev(&a, 0) == BZ_ERR_FORM, "hn0 rbits + cbits wrapping to 0 refused");
        a.rbits = 27, a.cbits = 0;
        check(zkml_tv_b3_hn0_pack_dev(&a, 0) == BZ_ERR_FORM, "hn0 rbits 27 refused");
        ZkmlTvB3QleArgs b = qa;
        b.rows = 1ull << 48, b.wbits = 16;
        check(zkml_tv_b3_norm_qle_toh_dev(&b, 0) == BZ_ERR_FORM, "qle rows << wbits wrapping refused");
        ZkmlTvB3CastSrc c = cs;
        c.n_e = 3, c.estride = 3;
        check(zkml_tv_b3_cast_expand_dev(&c, &cd, 0) == BZ_ERR_FORM, "cast n_e one past the tiles refused");
        c = cs;
        c.n_t = 0, c.n_e = 1;
        check(zkml_tv_b3_cast_expand_dev(&c, &cd, 0) == BZ_ERR_FORM, "cast n_t 0 with elements refused");
        ZkmlTvB3LeafSpec s = ls0;
        s.nleaf = UINT64_MAX / 6u + 1u;
        ZkmlTvB3LeafPlan* L = nullptr;
        check(zkml_tv_b3_leaf_plan_create(&s, &L) == BZ_ERR_FORM && !L, "nleaf past 2^64 / 6 refused");
        s = ls0;
        s.npart = 1;
        check(zkml_tv_b3_leaf_plan_create(&s, &L) == BZ_ERR_NULL && !L, "npart without parts refused");
        check(zkml_tv_b3_lu_mults_dev(c3, &tb, 1, scr + 1, sb, nbad, 0) == BZ_ERR_IO, "misaligned lu scratch refused");
        std::vector<ZkmlTvB3LuSrc> big(17, sf);
        for (auto& v : big) v.k = 26, v.lg[0] = v.lg[1] = 26;
        ZkmlTvB3LuTab tbig{8, 17, 0, big.data()};
        check(zkml_tv_b3_lu_mults_scratch(&tbig, 1) == 0 && zkml_tv_b3_lu_mults_dev(c3, &tbig, 1, scr, sb, nbad, 0) == BZ_ERR_IO,
              "a table of 17 x 2^26 rows (past 65535 splits) refused");
        check(zkml_tv_b3_lu_mults_dev(c3, &tb, 1, scr, sb, nbad, 0) == 0, "aligned lu scratch accepted");
        CU(cudaDeviceSynchronize());
    }
    // slot 1: a plan that reads slot 1 refuses o1 = null, takes o1 given
    {
        check(zkml_tv_b3_logup_leaves_dev(L1, c4, nullptr, chal, lv, 12, 0) == BZ_ERR_NULL, "slot-1 plan with o1 null refused");
        check(zkml_tv_b3_logup_leaves_dev(L1, c4, c4, chal, lv, 12, 0) == 0, "slot-1 plan with o1 accepted");
        check(zkml_tv_b3_logup_leaves_dev(L0, c4, nullptr, chal, lv, 12, 0) == 0, "slot-0 plan with o1 null accepted");
        CU(cudaDeviceSynchronize());
    }
    // HN0 out of |v| <= 2^61: counted in n_bad, no overflow; in-domain equal
    {
        const int64_t T61 = 1ll << 61;
        const int64_t vi[16] = {INT64_MAX, INT64_MIN, 3 * T61, -3 * T61, 3 * T61 + 7, T61 + 1, -T61 - 1, T61,
                                -T61, 0, 1, -1, 12345, -987654321, (1ll << 60) + 3, -(1ll << 60) - 5};
        std::vector<uint64_t> wi(16), wc(16);
        for (int i = 0; i < 16; i++) wi[i] = (uint64_t)vi[i];
        const uint64_t cw[16] = {HALFP, HALFP + 1, P, ~0ull, hfe(T61 + 1), hfe(-T61 - 1), hfe(T61), hfe(-T61),
                                 0, 1, P - 1, 77, hfe(-4096), 1ull << 40, hfe(-(1ll << 50)), 3};
        for (int i = 0; i < 16; i++) wc[i] = cw[i];
        const uint32_t shs[3] = {0, 1, 40};
        for (int mode = 0; mode < 2; mode++) {
            h2d(hn, mode ? wc : wi);
            for (uint32_t sh : shs) {
                ZkmlTvB3Hn0Args a{hn, hq, hl, hr, nbad, (1ull << 62) - 1, 2, 2, sh, mode ? 0u : 1u, 0, 0};
                const int rc = zkml_tv_b3_hn0_pack_dev(&a, 0);
                CU(cudaDeviceSynchronize());
                unsigned long long b;
                CU(cudaMemcpy(&b, nbad, 8, cudaMemcpyDeviceToHost));
                CU(cudaMemset(nbad, 0, 8));
                std::vector<uint64_t> q = d2h(hq, 16), l = d2h(hl, 16), r = d2h(hr, 16);
                uint64_t want = 0, mm = 0;
                for (int i = 0; i < 16; i++) {
                    const uint64_t raw = mode ? wc[i] : wi[i];
                    if (mode && raw >= P) {
                        want++;
                        continue;
                    }
                    const int64_t v = mode ? (raw > HALFP ? -(int64_t)(P - raw) : (int64_t)raw) : (int64_t)raw;
                    if ((uint64_t)v + (uint64_t)T61 > (1ull << 62)) {
                        want++;
                        continue;
                    }
                    int64_t qd, rv;
                    uint64_t lsb;
                    hn0_ref(v, sh, qd, lsb, rv);
                    mm += q[i] != hfe(qd) || l[i] != lsb || r[i] != hfe(rv);
                }
                char what[96];
                snprintf(what, sizeof what, "hn0 %s sh %u: n_bad %llu = host %llu, in-domain mismatches %llu",
                         mode ? "canonical" : "int64", sh, b, (unsigned long long)want, (unsigned long long)mm);
                check(rc == 0 && b == want && want == (mode ? 6u : 7u) && mm == 0, what);
            }
        }
    }
    printf("P1 API guards: %d/%d checks (pending error kept by 8 entries + 0-byte scrub, k=2 prove, io overlap, "
           "slot 1, wrapped shapes, HN0 |v| > 2^61)\n", n_ok, n_all);
    zkml_tv_b3_leaf_plan_destroy(L0), zkml_tv_b3_leaf_plan_destroy(L1);
    zkml_tv_b3_bzc_plan_destroy(pl);
    cudaFree(work), cudaFree(proof), cudaFree(tx), cudaFree(y.cells), cudaFree(y.mcells), cudaFree(nbad);
    cudaFree(cep), cudaFree(dl), cudaFree(tg), cudaFree(em), cudaFree(ec), cudaFree(tcol), cudaFree(gcol);
    cudaFree(c3), cudaFree(scr), cudaFree(hn), cudaFree(hq), cudaFree(hl), cudaFree(hr), cudaFree(q1);
    cudaFree(ctx), cudaFree(chal), cudaFree(lv), cudaFree(c4);
}

}  // namespace tv_kat

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int reps = (argc > 2 && argv[2][0] != '-') ? atoi(argv[2]) : 9;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--no-plant") tv_kat::g_no_plant = true;
    }
    const bool bench = mode == "bench" || mode == "all";
    cudaDeviceProp pr;
    CU(cudaGetDeviceProperties(&pr, 0));
    printf("device %s sm_%d%d\n", pr.name, pr.major, pr.minor);
    tv_kat::kat_transcript();
    tv_kat::kat_bzc(10, reps, bench);
    tv_kat::kat_bzc(20, reps, bench);
    tv_kat::kat_packers(reps, bench);
    tv_kat::kat_p1();
    printf("%s %d/%d checks\n", tv_kat::g_fail ? "KAT_FAIL" : "KAT_PASS", tv_kat::g_pass, tv_kat::g_pass + tv_kat::g_fail);
    return tv_kat::g_fail ? 1 : 0;
}
#endif
