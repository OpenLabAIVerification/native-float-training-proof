// Training verification, Stage B.3 (spec TV_STAGE_B3_E4M3_BWD_SPEC.md v2.6,
// sections 2.4, 3.1, 3.2 and 5.1): sm_90 Layer Oracle-2 (21, 3) C2P_CAST_Y
// factored LogUp* of the 26 per-layer backward E4M3 cast sites.
// Author: Deepak Buddha
//
// Inputs are the Layer O1 columns that cuda/tv/bwd_cast_b3.cu packs: the
// element code column (EC_CODE, tile-major x = (ti << tile_log) + u) and the
// tile columns in its spec 3.1 order (t_b 2, s_w 3, nz 5, tile_mul 6,
// delta_eff 11, fs 14, is_neg 17 at 2 limbs), canonical or Montgomery words.
//
// 1. Cast Y, the C2P_CAST_Y form of fasr_next::cast_exact (TYPE_FP8): per
//    site s the pushforwards of eq along the code map,
//      Y1_s(c) = sum_{x : code(x) = c} eq(rho1_s, x)   (the cast DS end point)
//      Y2_s(c) = sum_{x : code(x) = c} eq(rho2_s, x)   (the consumer matmul point)
//    with rho[0] on the LSB of x, in GF(p^3) = GF(p)[X]/(X^3 - 7), 3 base
//    coordinates each: 6 columns of 256 cells per site, slot (2 s + pf) 3 + k
//    (fasr order: instance, pushforward, coordinate), cell
//      o2_base + ((2 s + pf) 3 + k) 256 + c.
//    After the 1,586,688 forward cells the 26 sites end at 1,626,624 of
//    2,097,152 (spec 3.2). The verifier reads Y1 against M_lo, m_lo_adj,
//    M_hi, m_hi_adj (LO(c, t_b) = M_lo(c) t_b + m_lo_adj(c)) and Y2 against
//    m_0, and checks the LogUp* identity (fasr CodeWit and YTab trees)
//      sum_x (b1 eq(rho1, x) + b2 eq(rho2, x)) / (gamma - code(x))
//        = sum_{c < 256} (b1 Y1(c) + b2 Y2(c)) / (gamma - c).
//    Constant flow: thread c of a block reads every code of the block from
//    shared memory at a public address and adds weight * [code = c] (an
//    integer multiply by 0 or 1) to lazy 64-bit half-word sums.
// 2. Block-table multiplicities, 72 words per site in a side buffer: the
//    ShiftPair key (de, nz, s_w, t_b[, is_neg]) in 64 rows (tags 0x5301 and
//    0x5302, nz in the key as in fasr_next/b1_k17.rs) and the power key
//    (fs, nz, tile_mul) in 8 rows (tag 0x5305). A tile counts on the first
//    row equal to its key, so the sentinel copies hold 0. Spec v2.6 3.2
//    gives these layer lookups no cell (26 x 72 = 1,872 words).
// 3. Check (prover self-check, a witness is usable only at 0): per site the
//    identity of 1, both block-table balances
//      sum_tiles 1 / den(key) = sum_rows m(r) / den(row r),
//      den = gamma_b - mu_b tag - sum_i beta_b^i part_i (nonneg_div::leaf),
//    codes below 256 and canonical words. Fractions fold as (N, D) and are
//    compared by cross products: no inverse is taken.
//
// Entry points (enqueue-only on 1 stream; no host sync, no allocation, graph
// capturable). Each returns a pending CUDA error first, then -1 (null), -2
// (shape, offset, mont or overlapping buffers), else 0 or the launch error.
// Counters and site flags are never zeroed inside a launch.
//   zkml_tv_o2_cast_y_build_dev    3 kernels: eq tables, Y bins, O2 cells
//   zkml_tv_o2_cast_y_mult_dev     1 kernel: ShiftPair and power counts
//   zkml_tv_o2_cast_y_check_dev    4 kernels: eq tables, witness fractions,
//                                  LogUp* identity, block-table balances
//   zkml_tv_o2_cast_y_scrub_dev    R-SC3 zeroing of a secret scratch
//   zkml_tv_o2_cast_y_scratch, _cell, _census   host layout helpers
//
// Constant flow: secret words never reach a branch, a guard predicate, an
// address, MUFU or local memory, and no FP instruction runs. Loops, exits
// and shapes read public parameters and thread indices only.
//
// Library: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -cubin bwd_o2_cast_y.cu
// Harness: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -DTV_BWD_O2_CAST_Y_MAIN \
//          bwd_o2_cast_y.cu -o bwd_o2_cast_y  (mutants: -DTV_BWD_O2_CAST_Y_MUTANT=1..5)
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin bwd_o2_cast_y.cubin
//   --sig 'tv_o2_eq_k:ptr=0x210,0x218' --sig 'tv_o2_hist_k:ptr=0x210,0x218,0x220'
//   --sig 'tv_o2_reduce_k:ptr=0x210,0x218' --sig 'tv_o2_mult_k:ptr=0x210,0x218'
//   --sig 'tv_o2_wit_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240'
//   --sig 'tv_o2_fin_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240'
//   --sig 'tv_o2_blk_k:ptr=0x210,0x218,0x220,0x228,0x230,0x238'
// Run: bwd_o2_cast_y [--reps N] [--skip-bench] [--dump DIR]

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef TV_BWD_O2_CAST_Y_MUTANT
#define TV_BWD_O2_CAST_Y_MUTANT 0
#endif
#if TV_BWD_O2_CAST_Y_MUTANT != 0 && !defined(TV_BWD_O2_CAST_Y_MAIN)
#error "TV_BWD_O2_CAST_Y_MUTANT is harness-only"
#endif

extern "C" {
// One cast site of a layer: where its O1 columns sit (public offsets).
typedef struct TvO2Site {
    long long code_off;  // word of code(x = 0); 2^log_n words, tile-major x
    long long tile_off;  // word of tile column 0; column c at + c * tstride
    long long tstride;   // tile column stride, >= 2^(log_n - tile_log)
    int32_t log_n;       // element variables, 12 to 18
    int32_t tile_log;    // 6 (1x64) or 7 (1x128, 128x1)
    int32_t limbs;       // 1 (16 tile columns) or 2 (18)
    int32_t reserved;    // 0
} TvO2Site;
}

namespace tv_o2 {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

// Mutants (harness only): 1 a 7-bit code table, 2 a count-only identity
// (every denominator 1), 3 no t_b in the ShiftPair key, 4 no nz in the
// ShiftPair key (the spec 3.1 text), 5 no tile_mul in the power key.
constexpr int MUT = TV_BWD_O2_CAST_Y_MUTANT;
constexpr u64 P = 0xFFFFFFFF00000001ull;
constexpr u64 R64 = 0xFFFFFFFFull;           // 2^64 mod p (Montgomery R)
constexpr u64 RINV = 0xFFFFFFFE00000001ull;  // 2^-64 mod p
constexpr u64 NR = 7;                        // X^3 = 7
constexpr int TPB = 256, WPB = TPB / 32;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr int NB = 256;              // TYPE_FP8 rows, 1 thread per code
constexpr int NW = 6;                // (Y1, Y2) x 3 coordinates
constexpr int SITE_CELLS = NB * NW;  // 1,536 O2 cells per site
constexpr int LO_BITS = 12;          // elements per block, the low eq factor
constexpr int SUB = 512;             // elements per shared-memory pass
constexpr int LOGN_MIN = LO_BITS, LOGN_MAX = 18;
constexpr int MAXS = 32;
constexpr int NSP = 64, NPW = 8, NBT = NSP + NPW;
// Challenge words (public): per site rho1, rho2 (3 words per variable),
// b1, b2; then gamma, gamma_b, mu_b, beta_b.
constexpr int CH_SITE = 128, CH_R1 = 0, CH_R2 = 3 * LOGN_MAX, CH_B1 = 6 * LOGN_MAX, CH_B2 = CH_B1 + 3;
constexpr int CH_GLOB = 12, G_GAM = 0, G_GB = 3, G_MB = 6, G_BB = 9;
constexpr long long O2_CELLS = 1ll << 21;
constexpr long long O2_FWD = 1586688;  // forward C2P_CAST_Y cells (spec 3.1)
// Tile columns of bwd_cast_b3.cu (spec 3.1 order) that the lookups read.
enum { TC_TB = 2, TC_SW = 3, TC_NZ = 5, TC_TMUL = 6, TC_DEFF = 11, TC_FS = 14, TC_INEG = 17 };
constexpr int NTC1 = 16, NTC2 = 18;
constexpr u64 TAG_SP1 = 0x5301, TAG_SP2 = 0x5302, TAG_POW = 0x5305;
constexpr int KEY_SENT = 63, KEY_MAX1 = 24, KEY_MAX2 = 48, DELTA_MIN = -8, FS_MAX = 6;
constexpr uint64_t MAX_STRIDE = 1ull << 40;
static_assert(CH_B2 + 3 <= CH_SITE, "challenge block of a site");
static_assert(SUB % TPB == 0 && (1 << LO_BITS) % SUB == 0, "shared-memory passes");
static_assert(TC_INEG == NTC2 - 1, "is_neg is the last 2-limb tile column");
static_assert(O2_FWD % NB == 0 && O2_FWD + 26ll * SITE_CELLS <= O2_CELLS, "B3 block after the forward cells");
#ifndef TV_O2_MAXREG
#define TV_O2_MAXREG 96
#endif

// Check reasons (refusal names in brackets).
constexpr u32 FL_CODE_LS = 1u << 0;     // LogUp* identity of the cast Y [CastYLsIdentity]
constexpr u32 FL_CODE_DEN = 1u << 1;    // a zero fraction denominator [CastYLsIdentity]
constexpr u32 FL_CODE_RANGE = 1u << 2;  // a code word >= 256 [TypeFp8Lookup]
constexpr u32 FL_SP_LS = 1u << 3;       // ShiftPair balance [ShiftPairLookup]
constexpr u32 FL_PW_LS = 1u << 4;       // power balance [A17_CLAMP_FLOOR]
constexpr u32 FL_BLK_DEN = 1u << 5;     // a zero block-table denominator
constexpr u32 FL_CANON = 1u << 6;       // an input word >= p

#define DV __device__ __forceinline__

// ---- Constant-flow integer and field primitives

// Opaque to the optimizer, so 0/1 flags stay integer math (no ISETP or @P).
DV u64 opq(u64 x) {
    asm volatile("" : "+l"(x));
    return x;
}
DV u32 opq32(u32 x) {
    asm volatile("" : "+r"(x));
    return x;
}
DV u64 msk(u64 c) { return opq(0ull - (c & 1ull)); }
DV u64 sel(u64 c, u64 a, u64 b) {
    const u64 m = msk(c);
    return (a & m) | (b & ~m);
}
DV u64 lt(u64 a, u64 b) { return opq(((~a & b) | (~(a ^ b) & (a - b))) >> 63); }
DV u64 nz(u64 x) { return opq((x | (0ull - x)) >> 63); }
DV u64 eq(u64 a, u64 b) { return 1ull ^ nz(a ^ b); }
DV u64 ge(u64 a, u64 b) { return 1ull ^ lt(a, b); }
DV u32 eq32(u32 a, u32 b) {
    const u32 d = a ^ b;
    return 1u ^ opq32((d | (0u - d)) >> 31);
}
DV u64 cy3(u64 a, u64 b, u64 s) { return opq(((a & b) | ((a | b) & ~s)) >> 63); }

DV u64 fa(u64 a, u64 b) {
    const u64 s0 = a + b;
    u64 s = s0 + (R64 & msk(cy3(a, b, s0)));
    s -= P & msk(1ull ^ lt(s, P));
    return s;
}
DV u64 fsb(u64 a, u64 b) { return (a - b) + (P & msk(lt(a, b))); }
// (hi 2^64 + lo) mod p for any hi: 2^64 = 2^32 - 1 and 2^96 = -1.
DV u64 red(u64 lo, u64 hi) {
    const u64 hh = hi >> 32, hl = hi & R64;
    u64 t0 = lo - hh;
    t0 -= R64 & msk(lt(lo, hh));
    const u64 t1 = hl * R64;
    const u64 r0 = t0 + t1;
    u64 r = r0 + (R64 & msk(cy3(t0, t1, r0)));
    r -= P & msk(1ull ^ lt(r, P));
    return r;
}
DV u64 fm(u64 a, u64 b) { return red(a * b, __umul64hi(a, b)); }
// lo + 2^32 hi mod p (lazy half-word sums, each < 2^63).
DV u64 lazy(u64 lo, u64 hi) {
    const u64 l = lo + (hi << 32);
    return red(l, (hi >> 32) + lt(l, lo));
}
// A column word as a canonical value; bad = [word >= p] (value 0 then).
// Branchless in mont too: no predicate stays live across field arithmetic.
DV u64 rd(u64 raw, int mont, u64& bad) {
    bad = ge(raw, P);
    const u64 x = sel(bad, 0ull, raw);
    return sel((u64)mont, fm(x, RINV), x);
}
// A public challenge word reduced below p.
DV u64 cw(u64 x) { return sel(ge(x, P), x - P, x); }
// A tile word as a key part: a word >= p reads as ~0, which no row holds.
DV u64 tkey(const u64* t, long long at, int mont) {
    u64 b;
    const u64 v = rd(t[at], mont, b);
    return sel(b, ~0ull, v);
}
// A tile word as a field value; bad gains [word >= p].
DV u64 tval(const u64* t, long long at, int mont, u64& bad) {
    u64 b;
    const u64 v = rd(t[at], mont, b);
    bad |= b;
    return v;
}

// ---- GF(p^3) = GF(p)[X]/(X^3 - 7), coordinates (c0, c1, c2)

struct E3 {
    u64 a, b, c;
};
DV E3 e3(u64 a, u64 b, u64 c) {
    E3 r;
    r.a = a;
    r.b = b;
    r.c = c;
    return r;
}
DV E3 e3one() { return e3(1ull, 0ull, 0ull); }
DV E3 e3add(const E3& x, const E3& y) { return e3(fa(x.a, y.a), fa(x.b, y.b), fa(x.c, y.c)); }
DV E3 e3sub(const E3& x, const E3& y) { return e3(fsb(x.a, y.a), fsb(x.b, y.b), fsb(x.c, y.c)); }
DV E3 e3mulb(const E3& x, u64 b) { return e3(fm(x.a, b), fm(x.b, b), fm(x.c, b)); }
// Karatsuba: 6 products, then c0 += 7 (x1 y2 + x2 y1), c1 += 7 x2 y2.
DV E3 e3mul(const E3& x, const E3& y) {
    const u64 t0 = fm(x.a, y.a), t1 = fm(x.b, y.b), t2 = fm(x.c, y.c);
    const u64 u12 = fsb(fsb(fm(fa(x.b, x.c), fa(y.b, y.c)), t1), t2);
    const u64 u01 = fsb(fsb(fm(fa(x.a, x.b), fa(y.a, y.b)), t0), t1);
    const u64 u02 = fsb(fsb(fm(fa(x.a, x.c), fa(y.a, y.c)), t0), t2);
    return e3(fa(t0, fm(u12, NR)), fa(u01, fm(t2, NR)), fa(u02, t1));
}
DV u64 e3nz(const E3& x) { return nz(x.a | x.b | x.c); }
DV u64 e3eq(const E3& x, const E3& y) { return 1ull ^ nz((x.a ^ y.a) | (x.b ^ y.b) | (x.c ^ y.c)); }
DV E3 ld3c(const u64* p) { return e3(cw(p[0]), cw(p[1]), cw(p[2])); }

// A fraction sum N / D: N/D + p/q = (N q + p D) / (D q).
struct Fr {
    E3 n, d;
};
DV Fr fr0() {
    Fr f;
    f.n = e3(0ull, 0ull, 0ull);
    f.d = e3one();
    return f;
}
// p = 1.
DV void fr_add1(Fr& f, const E3& q) {
    f.n = e3add(e3mul(f.n, q), f.d);
    f.d = e3mul(f.d, q);
}
// p a base value.
DV void fr_addb(Fr& f, u64 p, const E3& q) {
    f.n = e3add(e3mul(f.n, q), e3mulb(f.d, p));
    f.d = e3mul(f.d, q);
}
DV Fr fr_comb(const Fr& x, const Fr& y) {
    Fr r;
    r.n = e3add(e3mul(x.n, y.d), e3mul(y.n, x.d));
    r.d = e3mul(x.d, y.d);
    return r;
}
// Block fold of 1 fraction by a rolled tree in sh[TPB] (public addresses);
// every thread returns the block value.
DV Fr fr_block(Fr f, Fr* sh) {
    __syncthreads();
    sh[threadIdx.x] = f;
#pragma unroll 1
    for (int h = TPB / 2; h > 0; h >>= 1) {
        __syncthreads();
        if ((int)threadIdx.x < h) sh[threadIdx.x] = fr_comb(sh[threadIdx.x], sh[threadIdx.x + h]);
    }
    __syncthreads();
    return sh[0];
}
DV u32 or_block(u32 v, u32* sh) {
    v = __reduce_or_sync(FULL, v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    u32 r = 0;
#pragma unroll
    for (int w = 0; w < WPB; ++w) r |= sh[w];
    return r;
}

// ---- Kernel arguments (secret pointers first: 1 taint signature each)

struct SiteG {
    long long code_off, tile_off, tstride;
    long long eqlo, eqhi;  // eq table entries (NW words each) of the low, high factor
    int log_n, tile_log, limbs, blk0, nblk, n_t;
};
static_assert(sizeof(SiteG) == 64, "site geometry");

struct EArgs {
    const u64* chal;  // 0x210
    u64* eq;          // 0x218
    long long n_lo, n_ent;
    int nsite;
    SiteG s[MAXS];
};
struct HArgs {
    const u64* codes;  // 0x210
    u64* part;         // 0x218
    const u64* eq;     // 0x220
    int nsite, mont;
    SiteG s[MAXS];
};
struct RArgs {
    const u64* part;  // 0x210
    u64* o2;          // 0x218
    long long base;
    int nsite;
    SiteG s[MAXS];
};
struct MArgs {
    const u64* tiles;  // 0x210
    u64* mult;         // 0x218
    int nsite, mont;
    SiteG s[MAXS];
};
struct WArgs {
    const u64* codes;           // 0x210
    u64* fw;                    // 0x218
    u32* flags;                 // 0x220
    unsigned long long* n_bad;  // 0x228
    u32* or_bad;                // 0x230
    const u64* eq;              // 0x238
    const u64* chal;            // 0x240
    int nsite, mont, has_or;
    SiteG s[MAXS];
};
struct FArgs {
    const u64* o2;              // 0x210
    const u64* fw;              // 0x218
    u64* frac;                  // 0x220
    u32* flags;                 // 0x228
    unsigned long long* n_bad;  // 0x230
    u32* or_bad;                // 0x238
    const u64* chal;            // 0x240
    long long base;
    int nsite, has_frac, has_or;
    SiteG s[MAXS];
};
struct BArgs {
    const u64* tiles;           // 0x210
    const u64* mult;            // 0x218
    u32* flags;                 // 0x220
    unsigned long long* n_bad;  // 0x228
    u32* or_bad;                // 0x230
    const u64* chal;            // 0x238
    int nsite, mont, has_or;
    SiteG s[MAXS];
};

// The site of a block of 2^LO_BITS elements (blocks are site-major).
template <class A>
DV int site_of(const A& a, int blk) {
    int k = 0;
    for (int j = 1; j < a.nsite; ++j) k = blk >= a.s[j].blk0 ? j : k;
    return k;
}

// ---- Public block-table rows (b1_k17.rs shift_rows and pow_rows)

// ShiftPair row r: keys 0..key_max at nz = 1, then the sentinel (63, 0, 0, 0, 0).
DV void sp_row(int r, int limbs, u64 v[5]) {
    const int kmax = limbs == 1 ? KEY_MAX1 : KEY_MAX2;
    if (r <= kmax) {
        const int d = r + DELTA_MIN;
        v[0] = (u64)r;
        v[1] = 1;
        v[2] = 1ull << (10 - d > 0 ? 10 - d : 0);
        v[3] = 1ull << (d - 10 > 0 ? d - 10 : 0);
        v[4] = (limbs == 2 && d < 0) ? 1ull : 0ull;
    } else {
        v[0] = (u64)KEY_SENT;
        v[1] = v[2] = v[3] = v[4] = 0;
    }
    if (MUT == 3) v[3] = 0;
    if (MUT == 4) v[1] = 0;
}
// Power row r: (f, 1, 2^f) for f in [0, 6], then (0, 0, 0).
DV void pw_row(int r, u64 v[5]) {
    v[0] = r <= FS_MAX ? (u64)r : 0ull;
    v[1] = r <= FS_MAX ? 1ull : 0ull;
    v[2] = r <= FS_MAX ? 1ull << r : 0ull;
    v[3] = v[4] = 0;
    if (MUT == 5) v[2] = 0;
}
// c - sum_i beta^i part_i by Horner in beta (parts canonical).
DV E3 sp_den(const E3& c, const E3& be, u64 de, u64 z, u64 sw, u64 tb, u64 ng) {
    E3 s = e3mulb(be, ng);
    s.a = fa(s.a, tb);
    s = e3mul(s, be);
    s.a = fa(s.a, sw);
    s = e3mul(s, be);
    s.a = fa(s.a, z);
    s = e3mul(s, be);
    s.a = fa(s.a, de);
    return e3sub(c, s);
}
DV E3 pw_den(const E3& c, const E3& be, u64 f, u64 z, u64 tm) {
    E3 s = e3mulb(be, tm);
    s.a = fa(s.a, z);
    s = e3mul(s, be);
    s.a = fa(s.a, f);
    return e3sub(c, s);
}

// ---- Build: eq tables, Y bins per block, O2 cells

// Thread per eq entry: the low factor (variables 0..11, 4096 entries per
// site) then the high factor (variables 12..log_n - 1). Public data only.
__global__ void __launch_bounds__(TPB) tv_o2_eq_k(const __grid_constant__ EArgs a) {
    const long long t = (long long)blockIdx.x * TPB + threadIdx.x;
    if (t >= a.n_ent) return;
    int k = 0, v0 = 0, nv = LO_BITS;
    long long j = t & ((1ll << LO_BITS) - 1);
    if (t < a.n_lo) {
        k = (int)(t >> LO_BITS);
    } else {
        for (int q = 1; q < a.nsite; ++q) k = t >= a.s[q].eqhi ? q : k;
        j = t - a.s[k].eqhi;
        v0 = LO_BITS;
        nv = a.s[k].log_n - LO_BITS;
    }
    const u64* ch = a.chal + (long long)k * CH_SITE;
    u64* dst = a.eq + t * NW;
#pragma unroll 1
    for (int pt = 0; pt < 2; ++pt) {
        const u64* rho = ch + (pt ? CH_R2 : CH_R1) + 3 * v0;
        E3 e = e3one();
#pragma unroll 1
        for (int v = 0; v < nv; ++v) {
            const E3 r = ld3c(rho + 3 * v);
            const E3 f = ((j >> v) & 1) ? r : e3(fsb(1ull, r.a), fsb(0ull, r.b), fsb(0ull, r.c));
            e = e3mul(e, f);
        }
        dst[3 * pt] = e.a;
        dst[3 * pt + 1] = e.b;
        dst[3 * pt + 2] = e.c;
    }
}

DV void mac(u64& lo, u64& hi, u64 w, u32 bit) {
    lo += (u64)(u32)w * bit;
    hi += (u64)(u32)(w >> 32) * bit;
}

// Block of 2^12 elements of 1 site, thread c = code bin c: Z(c) = sum over
// the block of eq_lo(x_lo) [code(x) = c] for both points, times eq_hi(h).
__global__ void __launch_bounds__(TPB) tv_o2_hist_k(const __grid_constant__ HArgs a) {
    __shared__ __align__(16) u64 s_w[SUB * NW];
    __shared__ u32 s_c[SUB];
    const int k = site_of(a, (int)blockIdx.x);
    const long long h = (long long)blockIdx.x - a.s[k].blk0;
    const long long cbase = a.s[k].code_off + (h << LO_BITS);
    const long long ebase = a.s[k].eqlo;
    const u32 bin = threadIdx.x;
    u64 acc[2 * NW];
#pragma unroll
    for (int i = 0; i < 2 * NW; ++i) acc[i] = 0;
#pragma unroll 1
    for (int sub = 0; sub < (1 << LO_BITS); sub += SUB) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < SUB / TPB; ++r) {
            const int j = (int)threadIdx.x + r * TPB;
            u64 bad;
            const u64 c = rd(a.codes[cbase + sub + j], a.mont, bad);
            s_c[j] = (u32)sel(bad | ge(c, (u64)NB), 0xFFFFull, c);
            const u64* src = a.eq + (ebase + sub + j) * NW;
#pragma unroll
            for (int w = 0; w < NW; ++w) s_w[j * NW + w] = src[w];
        }
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < SUB; ++j) {
            const u32 bit = eq32(s_c[j], bin);
            const ulonglong2* w2 = reinterpret_cast<const ulonglong2*>(s_w + j * NW);
            const ulonglong2 p0 = w2[0], p1 = w2[1], p2 = w2[2];
            mac(acc[0], acc[1], p0.x, bit);
            mac(acc[2], acc[3], p0.y, bit);
            mac(acc[4], acc[5], p1.x, bit);
            mac(acc[6], acc[7], p1.y, bit);
            mac(acc[8], acc[9], p2.x, bit);
            mac(acc[10], acc[11], p2.y, bit);
        }
    }
    const u64* th = a.eq + (a.s[k].eqhi + h) * NW;
    const E3 z1 = e3(lazy(acc[0], acc[1]), lazy(acc[2], acc[3]), lazy(acc[4], acc[5]));
    const E3 z2 = e3(lazy(acc[6], acc[7]), lazy(acc[8], acc[9]), lazy(acc[10], acc[11]));
    const E3 y1 = e3mul(z1, e3(th[0], th[1], th[2]));
    const E3 y2 = e3mul(z2, e3(th[3], th[4], th[5]));
    u64* dst = a.part + ((long long)blockIdx.x * NB + bin) * NW;
    dst[0] = y1.a;
    dst[1] = y1.b;
    dst[2] = y1.c;
    dst[3] = y2.a;
    dst[4] = y2.b;
    dst[5] = y2.c;
}

// Thread per O2 cell (site, slot, code): the sum over the site's blocks.
__global__ void __launch_bounds__(TPB) tv_o2_reduce_k(const __grid_constant__ RArgs a) {
    const long long t = (long long)blockIdx.x * TPB + threadIdx.x;
    const int k = (int)(t / SITE_CELLS), r = (int)(t % SITE_CELLS);
    if (k >= a.nsite) return;
    const int slot = r / NB, bin = r % NB;
    const long long b0 = a.s[k].blk0;
    u64 v = 0;
#pragma unroll 1
    for (int b = 0; b < a.s[k].nblk; ++b) v = fa(v, a.part[((b0 + b) * NB + bin) * NW + slot]);
    a.o2[a.base + ((long long)k * NW + slot) * NB + bin] = v;
}

// ---- Block-table multiplicities (block per site)

__global__ void __launch_bounds__(TPB) tv_o2_mult_k(const __grid_constant__ MArgs a) {
    __shared__ u32 s_cnt[WPB][NBT];
    __shared__ u64 s_row[NBT][5];
    __shared__ u32 s_live[NBT];
    const int k = blockIdx.x, limbs = a.s[k].limbs, nt = a.s[k].n_t;
    const long long to = a.s[k].tile_off, ts = a.s[k].tstride;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < WPB * NBT; i += TPB) (&s_cnt[0][0])[i] = 0;
    if (threadIdx.x < NBT) {
        const int r = threadIdx.x;
        u64 v[5];
        if (r < NSP) sp_row(r, limbs, v);
        else pw_row(r - NSP, v);
        u32 live = 1;
        for (int q = (r < NSP ? 0 : NSP); q < r; ++q) {
            u64 w[5];
            if (r < NSP) sp_row(q, limbs, w);
            else pw_row(q - NSP, w);
            live &= (u32)!(w[0] == v[0] && w[1] == v[1] && w[2] == v[2] && w[3] == v[3] && w[4] == v[4]);
        }
#pragma unroll
        for (int i = 0; i < 5; ++i) s_row[r][i] = v[i];
        s_live[r] = live;
    }
    __syncthreads();
#pragma unroll 1
    for (int t0 = 0; t0 < nt; t0 += TPB) {
        const int ti = t0 + (int)threadIdx.x;
        const u32 own = ti < nt;
        const long long tc = to + (own ? ti : nt - 1);
        const u64 de = tkey(a.tiles, tc + TC_DEFF * ts, a.mont);
        u64 z = tkey(a.tiles, tc + TC_NZ * ts, a.mont);
        const u64 sw = tkey(a.tiles, tc + TC_SW * ts, a.mont);
        u64 tb = tkey(a.tiles, tc + TC_TB * ts, a.mont);
        const u64 ng = limbs == 2 ? tkey(a.tiles, tc + TC_INEG * ts, a.mont) : 0ull;
        const u64 f = tkey(a.tiles, tc + TC_FS * ts, a.mont);
        u64 tm = tkey(a.tiles, tc + TC_TMUL * ts, a.mont);
        const u64 zp = z;
        if (MUT == 3) tb = 0;
        if (MUT == 4) z = 0;
        if (MUT == 5) tm = 0;
#pragma unroll 1
        for (int r = 0; r < NBT; ++r) {
            u64 m;
            if (r < NSP)
                m = eq(de, s_row[r][0]) & eq(z, s_row[r][1]) & eq(sw, s_row[r][2]) & eq(tb, s_row[r][3]) &
                    eq(ng, s_row[r][4]);
            else
                m = eq(f, s_row[r][0]) & eq(zp, s_row[r][1]) & eq(tm, s_row[r][2]);
            const u32 c = __reduce_add_sync(FULL, (u32)m & s_live[r] & own);
            if (lane == 0) s_cnt[wp][r] += c;
        }
    }
    __syncthreads();
    if (threadIdx.x < NBT) {
        u32 tot = 0;
#pragma unroll
        for (int w = 0; w < WPB; ++w) tot += s_cnt[w][threadIdx.x];
        a.mult[(long long)k * NBT + threadIdx.x] = tot;
    }
}

// ---- Check

// Block of 2^12 elements: the witness fraction sum p(x) / q(x) with
// p = b1 eq(rho1, x) + b2 eq(rho2, x) and q = gamma - code(x), 1 pass per
// point: (b_pt eq_hi_pt(h)) sum_j eq_lo_pt(j) / q(j).
__global__ void __maxnreg__(TV_O2_MAXREG) tv_o2_wit_k(const __grid_constant__ WArgs a) {
    __shared__ Fr s_f[TPB];
    __shared__ u32 s_y[WPB];
    __shared__ u32 s_why;
    const int k = site_of(a, (int)blockIdx.x);
    const long long h = (long long)blockIdx.x - a.s[k].blk0;
    const u64* cp = a.codes + a.s[k].code_off + (h << LO_BITS);
    const u64* lp = a.eq + a.s[k].eqlo * NW;
    const u64* ch = a.chal + (long long)k * CH_SITE;
    const u64* th = a.eq + (a.s[k].eqhi + h) * NW;
    const E3 gam = ld3c(a.chal + (long long)a.nsite * CH_SITE + G_GAM);
    u32 why = 0;
#pragma unroll 1
    for (int pt = 0; pt < 2; ++pt) {
        Fr f = fr0();
#pragma unroll 1
        for (int j = threadIdx.x; j < (1 << LO_BITS); j += TPB) {
            u64 bad;
            const u64 c = rd(cp[j], a.mont, bad);
            why |= (u32)(FL_CANON & msk(bad)) | (u32)(FL_CODE_RANGE & msk(ge(c, (u64)NB)));
            const u64 ce = MUT == 1 ? (c & 0x7Full) : c;
            const u64* l = lp + (long long)j * NW + 3 * pt;
            const E3 q = MUT == 2 ? e3one() : e3(fsb(gam.a, ce), gam.b, gam.c);
            f.n = e3add(e3mul(f.n, q), e3mul(e3(l[0], l[1], l[2]), f.d));
            f.d = e3mul(f.d, q);
        }
        const u64* b = ch + (pt ? CH_B2 : CH_B1);
        f.n = e3mul(f.n, e3mul(ld3c(b), e3(th[3 * pt], th[3 * pt + 1], th[3 * pt + 2])));
        // Point 0 waits in the thread's own slot during the pass of point 1.
        if (pt == 0) s_f[threadIdx.x] = f;
        else s_f[threadIdx.x] = fr_comb(s_f[threadIdx.x], f);
    }
    // The flags wait in shared memory, not in a register, during the fold.
    const u32 yr = or_block(why, s_y);
    if (threadIdx.x == 0) s_why = yr;
    const Fr f = fr_block(s_f[threadIdx.x], s_f);
    if (threadIdx.x == 0) {
        const u32 y = s_why;
        u64* dst = a.fw + (long long)blockIdx.x * NW;
        dst[0] = f.n.a;
        dst[1] = f.n.b;
        dst[2] = f.n.c;
        dst[3] = f.d.a;
        dst[4] = f.d.b;
        dst[5] = f.d.c;
        atomicOr(a.flags + k, y);
        atomicAdd(a.n_bad, (unsigned long long)nz(y));
        if (a.has_or) atomicOr(a.or_bad, y);
    }
}

// Block per site: the table fraction sum_c (b1 Y1(c) + b2 Y2(c)) / (gamma - c),
// the site's witness blocks folded, and the cross-product identity.
__global__ void __launch_bounds__(TPB) tv_o2_fin_k(const __grid_constant__ FArgs a) {
    __shared__ Fr s_f[TPB];
    __shared__ u32 s_y[WPB];
    const int k = blockIdx.x;
    const u64 c = threadIdx.x;
    const u64* ch = a.chal + (long long)k * CH_SITE;
    const u64* gl = a.chal + (long long)a.nsite * CH_SITE;
    const u64* y = a.o2 + a.base + (long long)k * SITE_CELLS + c;
    u64 bad = 0, b;
    u64 v[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        v[w] = rd(y[(long long)w * NB], 0, b);
        bad |= b;
    }
    const E3 gam = ld3c(gl + G_GAM);
    const E3 pn = e3add(e3mul(ld3c(ch + CH_B1), e3(v[0], v[1], v[2])), e3mul(ld3c(ch + CH_B2), e3(v[3], v[4], v[5])));
    const u64 ce = MUT == 1 ? (c & 0x7Full) : c;
    Fr t;
    t.n = pn;
    t.d = MUT == 2 ? e3one() : e3(fsb(gam.a, ce), gam.b, gam.c);
    t = fr_block(t, s_f);
    const u32 yb = or_block((u32)(FL_CANON & msk(bad)), s_y);
    if (threadIdx.x == 0) {
        Fr w = fr0();
        const long long b0 = a.s[k].blk0;
#pragma unroll 1
        for (int i = 0; i < a.s[k].nblk; ++i) {
            const u64* q = a.fw + (b0 + i) * NW;
            Fr o;
            o.n = e3(q[0], q[1], q[2]);
            o.d = e3(q[3], q[4], q[5]);
            w = fr_comb(w, o);
        }
        const u64 ok = e3eq(e3mul(w.n, t.d), e3mul(t.n, w.d));
        const u64 dz = (1ull ^ e3nz(w.d)) | (1ull ^ e3nz(t.d));
        const u32 why = yb | (u32)(FL_CODE_LS & msk(1ull ^ ok)) | (u32)(FL_CODE_DEN & msk(dz));
        atomicOr(a.flags + k, why);
        atomicAdd(a.n_bad, (unsigned long long)nz(why));
        if (a.has_or) atomicOr(a.or_bad, why);
        if (a.has_frac) {
            u64* o = a.frac + (long long)k * 12;
            o[0] = w.n.a;
            o[1] = w.n.b;
            o[2] = w.n.c;
            o[3] = w.d.a;
            o[4] = w.d.b;
            o[5] = w.d.c;
            o[6] = t.n.a;
            o[7] = t.n.b;
            o[8] = t.n.c;
            o[9] = t.d.a;
            o[10] = t.d.b;
            o[11] = t.d.c;
        }
    }
}

// Block per site: both block-table balances, tiles minus multiplicities,
// the ShiftPair pass and then the power pass.
__global__ void __maxnreg__(TV_O2_MAXREG) tv_o2_blk_k(const __grid_constant__ BArgs a) {
    __shared__ Fr s_f[TPB];
    __shared__ u32 s_y[WPB];
    const int k = blockIdx.x, limbs = a.s[k].limbs, nt = a.s[k].n_t;
    const long long to = a.s[k].tile_off, ts = a.s[k].tstride;
    const u64* gl = a.chal + (long long)a.nsite * CH_SITE;
    const u64* mrow = a.mult + (long long)k * NBT;
    const E3 be = ld3c(gl + G_BB);
    u64 bad = 0;
    const E3 csp = e3sub(ld3c(gl + G_GB), e3mulb(ld3c(gl + G_MB), limbs == 1 ? TAG_SP1 : TAG_SP2));
    // 1-limb sites read t_b again in place of is_neg and use 0.
    const u64 two = (u64)(limbs == 2);
    const long long ngc = (long long)(limbs == 2 ? TC_INEG : TC_TB) * ts;
    Fr fsp = fr0();
#pragma unroll 1
    for (int ti = threadIdx.x; ti < nt; ti += TPB) {
        const long long tc = to + ti;
        const u64 de = tval(a.tiles, tc + TC_DEFF * ts, a.mont, bad);
        u64 z = tval(a.tiles, tc + TC_NZ * ts, a.mont, bad);
        const u64 sw = tval(a.tiles, tc + TC_SW * ts, a.mont, bad);
        u64 tb = tval(a.tiles, tc + TC_TB * ts, a.mont, bad);
        const u64 ng = sel(two, tval(a.tiles, tc + ngc, a.mont, bad), 0ull);
        if (MUT == 3) tb = 0;
        if (MUT == 4) z = 0;
        fr_add1(fsp, sp_den(csp, be, de, z, sw, tb, ng));
    }
    if (threadIdx.x < NSP) {
        u64 b, v[5];
        const u64 m = rd(mrow[threadIdx.x], 0, b);
        bad |= b;
        sp_row(threadIdx.x, limbs, v);
        fr_addb(fsp, fsb(0ull, m), sp_den(csp, be, v[0], v[1], v[2], v[3], v[4]));
    }
    // The flags wait in shared memory, not in registers, during each fold.
    __shared__ u32 s_why;
    fsp = fr_block(fsp, s_f);
    if (threadIdx.x == 0)
        s_why = (u32)(FL_SP_LS & msk(e3nz(fsp.n))) | (u32)(FL_BLK_DEN & msk(1ull ^ e3nz(fsp.d)));
    const E3 cpw = e3sub(ld3c(gl + G_GB), e3mulb(ld3c(gl + G_MB), TAG_POW));
    Fr fpw = fr0();
#pragma unroll 1
    for (int ti = threadIdx.x; ti < nt; ti += TPB) {
        const long long tc = to + ti;
        const u64 f = tval(a.tiles, tc + TC_FS * ts, a.mont, bad);
        const u64 z = tval(a.tiles, tc + TC_NZ * ts, a.mont, bad);
        u64 tm = tval(a.tiles, tc + TC_TMUL * ts, a.mont, bad);
        if (MUT == 5) tm = 0;
        fr_add1(fpw, pw_den(cpw, be, f, z, tm));
    }
    if (threadIdx.x < NPW) {
        u64 b, v[5];
        const u64 m = rd(mrow[NSP + threadIdx.x], 0, b);
        bad |= b;
        pw_row(threadIdx.x, v);
        fr_addb(fpw, fsb(0ull, m), pw_den(cpw, be, v[0], v[1], v[2]));
    }
    const u32 yb = or_block((u32)(FL_CANON & msk(bad)), s_y);
    if (threadIdx.x == 0) s_why |= yb;
    fpw = fr_block(fpw, s_f);
    if (threadIdx.x == 0) {
        const u32 why = s_why | (u32)(FL_PW_LS & msk(e3nz(fpw.n))) | (u32)(FL_BLK_DEN & msk(1ull ^ e3nz(fpw.d)));
        atomicOr(a.flags + k, why);
        atomicAdd(a.n_bad, (unsigned long long)nz(why));
        if (a.has_or) atomicOr(a.or_bad, why);
    }
}

// ---- Host side (public shapes only)

typedef unsigned __int128 u128;
struct Span {
    u128 p, len;
};
inline Span span(const void* p, u128 len) { return Span{(u128)(uintptr_t)p, p != nullptr ? len : 0}; }
inline bool overlap(const Span& x, const Span& y) {
    return x.len != 0 && y.len != 0 && x.p < y.p + y.len && y.p < x.p + x.len;
}
template <int NO, int NI>
bool apart(const Span (&out)[NO], const Span (&in)[NI]) {
    for (int j = 0; j < NO; j++) {
        for (int k = j + 1; k < NO; k++)
            if (overlap(out[j], out[k])) return false;
        for (int k = 0; k < NI; k++)
            if (overlap(out[j], in[k])) return false;
    }
    return true;
}
inline int launched() {
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? 0 : (int)e;
}

struct Geo {
    SiteG s[MAXS];
    int n;
    long long n_lo, n_ent, nblk;
};
inline int o2_geo(const TvO2Site* in, int n, Geo& g) {
    if (in == nullptr || n < 1 || n > MAXS) return -2;
    g.n = n;
    g.n_lo = (long long)n << LO_BITS;
    long long hi = g.n_lo, blk = 0;
    for (int k = 0; k < n; ++k) {
        const TvO2Site& x = in[k];
        if (x.log_n < LOGN_MIN || x.log_n > LOGN_MAX || (x.tile_log != 6 && x.tile_log != 7)) return -2;
        if ((x.limbs != 1 && x.limbs != 2) || x.reserved != 0 || x.code_off < 0 || x.tile_off < 0) return -2;
        const long long nt = 1ll << (x.log_n - x.tile_log), nb = 1ll << (x.log_n - LO_BITS);
        if (x.tstride < nt || (uint64_t)x.tstride > MAX_STRIDE) return -2;
        SiteG& s = g.s[k];
        s.code_off = x.code_off;
        s.tile_off = x.tile_off;
        s.tstride = x.tstride;
        s.eqlo = (long long)k << LO_BITS;
        s.eqhi = hi;
        s.log_n = x.log_n;
        s.tile_log = x.tile_log;
        s.limbs = x.limbs;
        s.blk0 = (int)blk;
        s.nblk = (int)nb;
        s.n_t = (int)nt;
        hi += nb;
        blk += nb;
    }
    for (int k = n; k < MAXS; ++k) g.s[k] = SiteG{};
    g.n_ent = hi;
    g.nblk = blk;
    return 0;
}
inline bool codes_fit(const Geo& g, uint64_t words) {
    for (int k = 0; k < g.n; ++k)
        if ((u128)g.s[k].code_off + ((u128)1 << g.s[k].log_n) > words) return false;
    return true;
}
inline bool tiles_fit(const Geo& g, uint64_t words) {
    for (int k = 0; k < g.n; ++k) {
        const int nc = g.s[k].limbs == 1 ? NTC1 : NTC2;
        if ((u128)g.s[k].tile_off + (u128)(nc - 1) * g.s[k].tstride + g.s[k].n_t > words) return false;
    }
    return true;
}
inline bool base_ok(uint64_t base, int n) {
    return base % NB == 0 && base <= (uint64_t)O2_CELLS && (u128)base + (u128)(uint64_t)n * SITE_CELLS <= (u128)O2_CELLS;
}
inline uint64_t chal_words(int n) { return (uint64_t)n * CH_SITE + CH_GLOB; }
template <class A>
inline void put_sites(A& a, const Geo& g) {
    for (int k = 0; k < MAXS; ++k) a.s[k] = g.s[k];
    a.nsite = g.n;
}
inline unsigned cover(long long units, int per) { return (unsigned)((units + per - 1) / per); }
inline int eq_launch(const Geo& g, const uint64_t* d_chal, uint64_t* d_eq, cudaStream_t st) {
    EArgs e{};
    e.chal = d_chal;
    e.eq = d_eq;
    e.n_lo = g.n_lo;
    e.n_ent = g.n_ent;
    put_sites(e, g);
    tv_o2_eq_k<<<cover(g.n_ent, TPB), TPB, 0, st>>>(e);
    return launched();
}

// Layer census, spec 2.4 B: the 19 gradient sites then the 7 forward
// re-tile sites (log_n, tile_log, limbs; L16 token-major 1x64).
struct Census {
    const char* name;
    int log_n, tile_log, limbs;
};
constexpr int N_LAYER_SITES = 26;
static const Census CENSUS[N_LAYER_SITES] = {
    {"L1", 16, 7, 1},  {"L2", 16, 7, 1},  {"L3", 18, 7, 2},  {"L4", 18, 7, 2},  {"L5", 18, 7, 2},
    {"L6", 18, 7, 2},  {"L8", 16, 7, 1},  {"L9", 16, 7, 1},  {"L10", 16, 6, 1}, {"L11", 16, 7, 1},
    {"L13", 18, 7, 1}, {"L14", 18, 7, 2}, {"L15", 18, 7, 2}, {"L16", 16, 6, 2}, {"L17", 16, 7, 2},
    {"L18", 14, 6, 2}, {"L19", 14, 7, 2}, {"L20", 14, 6, 1}, {"L21", 14, 7, 1}, {"L23", 18, 7, 1},
    {"L24", 16, 7, 1}, {"L25", 16, 7, 1}, {"L26", 16, 7, 1}, {"L27", 14, 7, 1}, {"L28", 16, 7, 1},
    {"L29", 14, 6, 1}};

}  // namespace tv_o2

extern "C" {

// Scratch words for a site list: eq tables, per-block Y partials (secret)
// and per-block witness fractions (secret). Returns 0 or -2.
int zkml_tv_o2_cast_y_scratch(const TvO2Site* sites, int n_sites, uint64_t* eq_words, uint64_t* part_words,
                              uint64_t* fw_words) {
    using namespace tv_o2;
    Geo g;
    if (o2_geo(sites, n_sites, g) != 0) return -2;
    if (eq_words) *eq_words = (uint64_t)g.n_ent * NW;
    if (part_words) *part_words = (uint64_t)g.nblk * NB * NW;
    if (fw_words) *fw_words = (uint64_t)g.nblk * NW;
    return 0;
}

// O2 cell of Y_pf (pf 0: Y1, 1: Y2), coordinate coord, code c of site s.
long long zkml_tv_o2_cast_y_cell(int site, int pf, int coord, int code, uint64_t o2_base) {
    using namespace tv_o2;
    if (site < 0 || site >= MAXS || pf < 0 || pf > 1 || coord < 0 || coord > 2 || code < 0 || code >= NB) return -1;
    if (!base_ok(o2_base, site + 1)) return -1;
    return (long long)o2_base + ((long long)(2 * site + pf) * 3 + coord) * NB + code;
}

// Layer site s of the v2.6 census (offsets and stride left 0). Returns 0 or -2.
int zkml_tv_o2_cast_y_census(int site, TvO2Site* shape, const char** name) {
    using namespace tv_o2;
    if (site < 0 || site >= N_LAYER_SITES || shape == nullptr) return -2;
    *shape = TvO2Site{0, 0, 0, CENSUS[site].log_n, CENSUS[site].tile_log, CENSUS[site].limbs, 0};
    if (name) *name = CENSUS[site].name;
    return 0;
}

// Cast Y of n_sites sites into O2 cells [o2_base, o2_base + 1,536 n_sites);
// no other O2 cell is written. d_chal holds chal_words(n) public words.
int zkml_tv_o2_cast_y_build_dev(const uint64_t* d_codes, uint64_t codes_words, const TvO2Site* sites, int n_sites,
                                const uint64_t* d_chal, uint64_t* d_eq, uint64_t* d_part, uint64_t* d_o2,
                                uint64_t o2_base, int mont, cudaStream_t stream) {
    using namespace tv_o2;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_codes || !sites || !d_chal || !d_eq || !d_part || !d_o2) return -1;
    Geo g;
    if (o2_geo(sites, n_sites, g) != 0 || (mont != 0 && mont != 1) || !base_ok(o2_base, n_sites)) return -2;
    if (!codes_fit(g, codes_words)) return -2;
    const Span out[3] = {span(d_eq, (u128)g.n_ent * NW * 8), span(d_part, (u128)g.nblk * NB * NW * 8),
                         span(d_o2 + o2_base, (u128)n_sites * SITE_CELLS * 8)};
    const Span in[2] = {span(d_codes, (u128)codes_words * 8), span(d_chal, (u128)chal_words(n_sites) * 8)};
    if (!apart(out, in)) return -2;
    int rc = eq_launch(g, d_chal, d_eq, stream);
    if (rc != 0) return rc;
    HArgs h{};
    h.codes = d_codes;
    h.part = d_part;
    h.eq = d_eq;
    h.mont = mont;
    put_sites(h, g);
    tv_o2_hist_k<<<(unsigned)g.nblk, TPB, 0, stream>>>(h);
    if ((rc = launched()) != 0) return rc;
    RArgs r{};
    r.part = d_part;
    r.o2 = d_o2;
    r.base = (long long)o2_base;
    put_sites(r, g);
    tv_o2_reduce_k<<<cover((long long)n_sites * SITE_CELLS, TPB), TPB, 0, stream>>>(r);
    return launched();
}

// ShiftPair and power multiplicities: 72 words per site (rows 0..63
// ShiftPair, 64..71 power) at d_mult + 72 s.
int zkml_tv_o2_cast_y_mult_dev(const uint64_t* d_tiles, uint64_t tiles_words, const TvO2Site* sites, int n_sites,
                               uint64_t* d_mult, int mont, cudaStream_t stream) {
    using namespace tv_o2;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_tiles || !sites || !d_mult) return -1;
    Geo g;
    if (o2_geo(sites, n_sites, g) != 0 || (mont != 0 && mont != 1) || !tiles_fit(g, tiles_words)) return -2;
    const Span out[1] = {span(d_mult, (u128)n_sites * NBT * 8)};
    const Span in[1] = {span(d_tiles, (u128)tiles_words * 8)};
    if (!apart(out, in)) return -2;
    MArgs m{};
    m.tiles = d_tiles;
    m.mult = d_mult;
    m.mont = mont;
    put_sites(m, g);
    tv_o2_mult_k<<<(unsigned)n_sites, TPB, 0, stream>>>(m);
    return launched();
}

// Check the cast Y and the block-table multiplicities of n_sites sites.
// Per site *d_site_flags[s] gains the reason bits; *d_n_bad gains 1 per
// refused unit (a witness block, a site identity or a site balance) and
// *d_or_bad (nullable) every reason. d_frac (nullable) gets per site the
// witness and table fractions (W_N, W_D, T_N, T_D), 12 words.
int zkml_tv_o2_cast_y_check_dev(const uint64_t* d_codes, uint64_t codes_words, const uint64_t* d_tiles,
                                uint64_t tiles_words, const TvO2Site* sites, int n_sites, const uint64_t* d_o2,
                                uint64_t o2_base, const uint64_t* d_mult, const uint64_t* d_chal, uint64_t* d_eq,
                                uint64_t* d_fw, uint64_t* d_frac, uint32_t* d_site_flags,
                                unsigned long long* d_n_bad, uint32_t* d_or_bad, int mont, cudaStream_t stream) {
    using namespace tv_o2;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_codes || !d_tiles || !sites || !d_o2 || !d_mult || !d_chal || !d_eq || !d_fw || !d_site_flags || !d_n_bad)
        return -1;
    Geo g;
    if (o2_geo(sites, n_sites, g) != 0 || (mont != 0 && mont != 1) || !base_ok(o2_base, n_sites)) return -2;
    if (!codes_fit(g, codes_words) || !tiles_fit(g, tiles_words)) return -2;
    const Span out[6] = {span(d_eq, (u128)g.n_ent * NW * 8),     span(d_fw, (u128)g.nblk * NW * 8),
                         span(d_frac, (u128)n_sites * 12 * 8),   span(d_site_flags, (u128)n_sites * 4),
                         span(d_n_bad, 8),                       span(d_or_bad, 4)};
    const Span in[5] = {span(d_codes, (u128)codes_words * 8), span(d_tiles, (u128)tiles_words * 8),
                        span(d_o2 + o2_base, (u128)n_sites * SITE_CELLS * 8), span(d_mult, (u128)n_sites * NBT * 8),
                        span(d_chal, (u128)chal_words(n_sites) * 8)};
    if (!apart(out, in)) return -2;
    int rc = eq_launch(g, d_chal, d_eq, stream);
    if (rc != 0) return rc;
    WArgs w{};
    w.codes = d_codes;
    w.fw = d_fw;
    w.flags = d_site_flags;
    w.n_bad = d_n_bad;
    w.or_bad = d_or_bad;
    w.eq = d_eq;
    w.chal = d_chal;
    w.mont = mont;
    w.has_or = d_or_bad != nullptr;
    put_sites(w, g);
    tv_o2_wit_k<<<(unsigned)g.nblk, TPB, 0, stream>>>(w);
    if ((rc = launched()) != 0) return rc;
    FArgs f{};
    f.o2 = d_o2;
    f.fw = d_fw;
    f.frac = d_frac;
    f.flags = d_site_flags;
    f.n_bad = d_n_bad;
    f.or_bad = d_or_bad;
    f.chal = d_chal;
    f.base = (long long)o2_base;
    f.has_frac = d_frac != nullptr;
    f.has_or = d_or_bad != nullptr;
    put_sites(f, g);
    tv_o2_fin_k<<<(unsigned)n_sites, TPB, 0, stream>>>(f);
    if ((rc = launched()) != 0) return rc;
    BArgs b{};
    b.tiles = d_tiles;
    b.mult = d_mult;
    b.flags = d_site_flags;
    b.n_bad = d_n_bad;
    b.or_bad = d_or_bad;
    b.chal = d_chal;
    b.mont = mont;
    b.has_or = d_or_bad != nullptr;
    put_sites(b, g);
    tv_o2_blk_k<<<(unsigned)n_sites, TPB, 0, stream>>>(b);
    return launched();
}

// R-SC3: zero bytes of a secret device buffer (the Y partials and witness
// fractions) on the stream. Returns 0, -1 (null), the memset error, or the
// pending error (kept).
int zkml_tv_o2_cast_y_scrub_dev(void* d_buf, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (d_buf == nullptr) return -1;
    const cudaError_t e = cudaMemsetAsync(d_buf, 0, bytes, stream);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaPeekAtLastError();
}

}  // extern "C"

// ==========================================================================
#ifdef TV_BWD_O2_CAST_Y_MAIN

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tv_o2;
typedef long long ll;
typedef unsigned long long ull;
typedef unsigned __int128 hu128;

ll g_ok = 0, g_bad = 0;
void check(bool ok, int line, const char* fmt, ...) {
    if (ok) {
        ++g_ok;
        return;
    }
    if (++g_bad > 60) return;
    va_list ap;
    va_start(ap, fmt);
    printf("O2_CAST_Y FAIL line=%d ", line);
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            printf("O2_CAST_Y CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                                       \
        }                                                                                  \
    } while (0)

// ---- Host reference field: u128 remainders, schoolbook GF(p^3)

u64 hm(u64 a, u64 b) { return (u64)(((hu128)a * b) % P); }
u64 ha(u64 a, u64 b) { return (u64)(((hu128)a + b) % P); }
u64 hs(u64 a, u64 b) { return a >= b ? a - b : a + (P - b); }
u64 hpow(u64 a, u64 e) {
    u64 r = 1;
    while (e) {
        if (e & 1) r = hm(r, a);
        a = hm(a, a);
        e >>= 1;
    }
    return r;
}
struct H3 {
    u64 a, b, c;
};
H3 h3(u64 a, u64 b = 0, u64 c = 0) { return H3{a, b, c}; }
H3 hadd(H3 x, H3 y) { return h3(ha(x.a, y.a), ha(x.b, y.b), ha(x.c, y.c)); }
H3 hsub(H3 x, H3 y) { return h3(hs(x.a, y.a), hs(x.b, y.b), hs(x.c, y.c)); }
H3 hmul(H3 x, H3 y) {
    const u64 c0 = ha(hm(x.a, y.a), hm(7, ha(hm(x.b, y.c), hm(x.c, y.b))));
    const u64 c1 = ha(ha(hm(x.a, y.b), hm(x.b, y.a)), hm(7, hm(x.c, y.c)));
    const u64 c2 = ha(ha(hm(x.a, y.c), hm(x.b, y.b)), hm(x.c, y.a));
    return h3(c0, c1, c2);
}
H3 hmulb(H3 x, u64 b) { return h3(hm(x.a, b), hm(x.b, b), hm(x.c, b)); }
bool heq(H3 x, H3 y) { return x.a == y.a && x.b == y.b && x.c == y.c; }
bool hzero(H3 x) { return x.a == 0 && x.b == 0 && x.c == 0; }
// 1 / x over X^3 = 7 by the norm: x (t0 + t1 X + t2 X^2) = N in GF(p).
H3 hinv(H3 x) {
    const u64 t0 = hs(hm(x.a, x.a), hm(7, hm(x.b, x.c)));
    const u64 t1 = hs(hm(7, hm(x.c, x.c)), hm(x.a, x.b));
    const u64 t2 = hs(hm(x.b, x.b), hm(x.a, x.c));
    const u64 n = ha(hm(x.a, t0), hm(7, ha(hm(x.c, t1), hm(x.b, t2))));
    const u64 ni = hpow(n, P - 2);
    return h3(hm(t0, ni), hm(t1, ni), hm(t2, ni));
}
struct HFr {
    H3 n, d;
};
HFr hfr0() { return HFr{h3(0), h3(1)}; }
void hfr_add(HFr& f, H3 p, H3 q) {
    f.n = hadd(hmul(f.n, q), hmul(p, f.d));
    f.d = hmul(f.d, q);
}
bool hfr_same(const HFr& x, const HFr& y) { return heq(hmul(x.n, y.d), hmul(y.n, x.d)); }
H3 hval(const HFr& f) { return hmul(f.n, hinv(f.d)); }

struct Rng {
    u64 s;
    u64 next() {
        s += 0x9E3779B97F4A7C15ull;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    u64 fe() {
        u64 x;
        do x = next();
        while (x >= P);
        return x;
    }
};

// The harness census from bwd_cast_b3.cu (rows x k contraction view, tile,
// input bits): checked against the library census.
struct HSite {
    const char* name;
    int rows, k, tile, b_bits;
    bool grad;
};
const HSite SITES[N_LAYER_SITES] = {
    {"L1", 256, 256, 128, 24, true},   {"L2", 256, 256, 128, 24, true},   {"L3", 256, 1024, 128, 48, true},
    {"L4", 1024, 256, 128, 48, true},  {"L5", 256, 1024, 128, 48, true},  {"L6", 1024, 256, 128, 48, true},
    {"L8", 256, 256, 128, 24, true},   {"L9", 256, 256, 128, 24, true},   {"L10", 1024, 64, 64, 24, true},
    {"L11", 256, 256, 128, 24, true},  {"L13", 1024, 256, 128, 24, true}, {"L14", 1024, 256, 128, 48, true},
    {"L15", 1024, 256, 128, 48, true}, {"L16", 256, 256, 64, 48, true},   {"L17", 256, 256, 128, 48, true},
    {"L18", 256, 64, 64, 48, true},    {"L19", 64, 256, 128, 48, true},   {"L20", 256, 64, 64, 24, true},
    {"L21", 64, 256, 128, 24, true},   {"L23", 1024, 256, 128, 24, false}, {"L24", 256, 256, 128, 24, false},
    {"L25", 256, 256, 128, 24, false}, {"L26", 256, 256, 128, 24, false}, {"L27", 64, 256, 128, 24, false},
    {"L28", 256, 256, 128, 24, false}, {"L29", 256, 64, 64, 24, false}};

int ilog2(ll x) {
    int r = 0;
    while ((1ll << r) < x) ++r;
    return r;
}
int site_idx(const char* name) {
    for (int j = 0; j < N_LAYER_SITES; ++j)
        if (strcmp(SITES[j].name, name) == 0) return j;
    printf("O2_CAST_Y no site %s\n", name);
    exit(2);
}

const u64 GARB = P + 7;  // a non-canonical word in every gap and pad

struct Layer {
    std::vector<u64> codes, tiles, chal;
    std::vector<TvO2Site> sites;
};

u64 rand_code(Rng& r) {
    const u64 x = r.next();
    if ((x & 7) == 0) return 0;
    const u64 mag = (x >> 8) % 127;  // 0x00 .. 0x7E
    const u64 sgn = mag == 0 ? 0 : (x >> 20) & 1;
    return mag | (sgn << 7);
}

// Tile columns follow the bwd_cast_b3.cu rules: an active tile keys
// delta_eff = delta + 8 with (s_w, t_b, is_neg) = ShiftPair(delta) and
// tile_mul = 2^fs; an inactive tile keys the sentinel 63 with zeros.
Layer make_layer(u64 seed) {
    Layer L;
    Rng r{seed};
    ll cc = 0, tc = 0;
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        const HSite& h = SITES[s];
        TvO2Site x{};
        x.log_n = ilog2((ll)h.rows * h.k);
        x.tile_log = ilog2(h.tile);
        x.limbs = h.b_bits <= 24 ? 1 : 2;
        const ll nt = 1ll << (x.log_n - x.tile_log);
        x.code_off = cc + 64;
        cc = x.code_off + (1ll << x.log_n);
        x.tile_off = tc + 32;
        x.tstride = nt + 32;
        tc = x.tile_off + (ll)(x.limbs == 1 ? NTC1 : NTC2) * x.tstride;
        L.sites.push_back(x);
    }
    L.codes.assign(cc + 64, GARB);
    L.tiles.assign(tc + 32, GARB);
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        const TvO2Site& x = L.sites[s];
        const ll nt = 1ll << (x.log_n - x.tile_log), tsz = 1ll << x.tile_log;
        const int dmax = x.limbs == 1 ? 16 : 40;
        const int ncol = x.limbs == 1 ? NTC1 : NTC2;
        for (ll ti = 0; ti < nt; ++ti) {
            const bool act = (r.next() % 13) != 0;
            u64 col[NTC2];
            for (int c = 0; c < ncol; ++c) col[c] = act ? r.next() % 4096 : 0;
            if (act) {
                const int d = DELTA_MIN + (int)((ti * 7 + s * 3) % (dmax - DELTA_MIN + 1));
                const int fsv = (int)(r.next() % (FS_MAX + 1));
                col[TC_DEFF] = (u64)(d + 8);
                col[TC_NZ] = 1;
                col[TC_SW] = 1ull << std::max(0, 10 - d);
                col[TC_TB] = 1ull << std::max(0, d - 10);
                col[TC_FS] = (u64)fsv;
                col[TC_TMUL] = 1ull << fsv;
                if (x.limbs == 2) col[TC_INEG] = d < 0 ? 1 : 0;
            } else {
                col[TC_DEFF] = KEY_SENT;
            }
            for (int c = 0; c < ncol; ++c) L.tiles[x.tile_off + (ll)c * x.tstride + ti] = col[c];
            for (ll u = 0; u < tsz; ++u) L.codes[x.code_off + (ti << x.tile_log) + u] = act ? rand_code(r) : 0;
        }
        // Edge codes in every site: +-448, 256.0 (the L13 P_h = 2^24 code),
        // the smallest subnormal and its negative.
        const u64 edge[5] = {0x7E, 0xFE, 0x78, 0x01, 0x81};
        for (int e = 0; e < 5; ++e) {
            for (ll ti = 0; ti < nt; ++ti) {
                if (L.tiles[x.tile_off + (ll)TC_NZ * x.tstride + ti] != 1) continue;
                L.codes[x.code_off + (ti << x.tile_log) + e] = edge[e];
                break;
            }
        }
    }
    L.chal.resize(chal_words(N_LAYER_SITES));
    for (auto& w : L.chal) w = r.fe();
    return L;
}

// ---- Host reference of the O2 arm (a different algorithm than the kernels:
// full eq tables by doubling, sequential folds, a per-row key scan)

u64 hread(u64 raw, bool mont, bool& bad) {
    bad = raw >= P;
    if (bad) return 0;
    return mont ? hm(raw, RINV) : raw;
}
H3 chal3(const Layer& L, ll at) { return h3(L.chal[at], L.chal[at + 1], L.chal[at + 2]); }
std::vector<H3> eq_full(const Layer& L, int s, int pt) {
    const int n = L.sites[s].log_n;
    std::vector<H3> v((size_t)1 << n, h3(0));
    v[0] = h3(1);
    size_t len = 1;
    for (int i = 0; i < n; ++i) {
        const H3 z = chal3(L, (ll)s * CH_SITE + (pt ? CH_R2 : CH_R1) + 3 * i);
        const H3 om = hsub(h3(1), z);
        for (size_t j = len; j-- > 0;) {
            v[len + j] = hmul(v[j], z);
            v[j] = hmul(v[j], om);
        }
        len <<= 1;
    }
    return v;
}
// The 1,536 cells of site s, slot-major (slot (pf, k), then code).
void cpu_y(const Layer& L, int s, bool mont, u64* out) {
    const std::vector<H3> e1 = eq_full(L, s, 0), e2 = eq_full(L, s, 1);
    std::vector<H3> y1(NB, h3(0)), y2(NB, h3(0));
    const TvO2Site& x = L.sites[s];
    for (ll i = 0; i < (1ll << x.log_n); ++i) {
        bool bad;
        const u64 c = hread(L.codes[x.code_off + i], mont, bad);
        if (bad || c >= (u64)NB) continue;
        y1[c] = hadd(y1[c], e1[i]);
        y2[c] = hadd(y2[c], e2[i]);
    }
    for (int c = 0; c < NB; ++c) {
        const u64 w[NW] = {y1[c].a, y1[c].b, y1[c].c, y2[c].a, y2[c].b, y2[c].c};
        for (int k = 0; k < NW; ++k) out[(ll)k * NB + c] = w[k];
    }
}
void hsp_row(int r, int limbs, u64 v[5]) {
    const int kmax = limbs == 1 ? 24 : 48;
    for (int i = 0; i < 5; ++i) v[i] = 0;
    if (r <= kmax) {
        const int d = r - 8;
        v[0] = (u64)r;
        v[1] = 1;
        v[2] = d < 10 ? 1ull << (10 - d) : 1;
        v[3] = d > 10 ? 1ull << (d - 10) : 1;
        v[4] = (limbs == 2 && d < 0) ? 1 : 0;
    } else {
        v[0] = 63;
    }
    if (MUT == 3) v[3] = 0;
    if (MUT == 4) v[1] = 0;
}
void hpw_row(int r, u64 v[5]) {
    for (int i = 0; i < 5; ++i) v[i] = 0;
    if (r <= 6) {
        v[0] = (u64)r;
        v[1] = 1;
        v[2] = 1ull << r;
    }
    if (MUT == 5) v[2] = 0;
}
struct HKey {
    u64 sp[5], pw[3];
    bool bad;
};
HKey tile_key(const Layer& L, int s, ll ti, bool mont) {
    const TvO2Site& x = L.sites[s];
    HKey k{};
    auto col = [&](int c) {
        bool b;
        const u64 v = hread(L.tiles[x.tile_off + (ll)c * x.tstride + ti], mont, b);
        k.bad |= b;
        return v;
    };
    k.sp[0] = col(TC_DEFF);
    k.sp[1] = col(TC_NZ);
    k.sp[2] = col(TC_SW);
    k.sp[3] = col(TC_TB);
    k.sp[4] = x.limbs == 2 ? col(TC_INEG) : 0;
    k.pw[0] = col(TC_FS);
    k.pw[1] = k.sp[1];
    k.pw[2] = col(TC_TMUL);
    if (MUT == 3) k.sp[3] = 0;
    if (MUT == 4) k.sp[1] = 0;
    if (MUT == 5) k.pw[2] = 0;
    return k;
}
// 72 multiplicities: each tile on the lowest row equal to its key.
void cpu_mult(const Layer& L, int s, bool mont, u64* out) {
    const TvO2Site& x = L.sites[s];
    const ll nt = 1ll << (x.log_n - x.tile_log);
    for (int r = 0; r < NBT; ++r) out[r] = 0;
    for (ll ti = 0; ti < nt; ++ti) {
        const HKey k = tile_key(L, s, ti, mont);
        if (k.bad) continue;
        for (int r = 0; r < NSP; ++r) {
            u64 v[5];
            hsp_row(r, x.limbs, v);
            if (!memcmp(v, k.sp, sizeof v)) {
                ++out[r];
                break;
            }
        }
        for (int r = 0; r < NPW; ++r) {
            u64 v[5];
            hpw_row(r, v);
            if (v[0] == k.pw[0] && v[1] == k.pw[1] && v[2] == k.pw[2]) {
                ++out[NSP + r];
                break;
            }
        }
    }
}
// Reason bits of site s against the committed cells y (1,536) and m (72).
u32 cpu_check(const Layer& L, int s, bool mont, const u64* y, const u64* m, HFr& W, HFr& T) {
    const TvO2Site& x = L.sites[s];
    u32 why = 0;
    const std::vector<H3> e1 = eq_full(L, s, 0), e2 = eq_full(L, s, 1);
    const H3 b1 = chal3(L, (ll)s * CH_SITE + CH_B1), b2 = chal3(L, (ll)s * CH_SITE + CH_B2);
    const ll gl = (ll)N_LAYER_SITES * CH_SITE;
    const H3 gam = chal3(L, gl + G_GAM);
    W = hfr0();
    for (ll i = 0; i < (1ll << x.log_n); ++i) {
        bool bad;
        const u64 c = hread(L.codes[x.code_off + i], mont, bad);
        if (bad) why |= FL_CANON;
        if (c >= (u64)NB) why |= FL_CODE_RANGE;
        const u64 ce = MUT == 1 ? (c & 0x7F) : c;
        const H3 p = hadd(hmul(b1, e1[i]), hmul(b2, e2[i]));
        hfr_add(W, p, MUT == 2 ? h3(1) : hsub(gam, h3(ce)));
    }
    T = hfr0();
    for (int c = 0; c < NB; ++c) {
        u64 v[NW];
        for (int k = 0; k < NW; ++k) {
            v[k] = y[(ll)k * NB + c];
            if (v[k] >= P) {
                why |= FL_CANON;
                v[k] = 0;
            }
        }
        const H3 p = hadd(hmul(b1, h3(v[0], v[1], v[2])), hmul(b2, h3(v[3], v[4], v[5])));
        const u64 ce = MUT == 1 ? (c & 0x7F) : (u64)c;
        hfr_add(T, p, MUT == 2 ? h3(1) : hsub(gam, h3(ce)));
    }
    if (hzero(W.d) || hzero(T.d)) why |= FL_CODE_DEN;
    if (!hfr_same(W, T)) why |= FL_CODE_LS;
    // Block tables: sum over tiles of 1 / den(key) minus the rows.
    const H3 gb = chal3(L, gl + G_GB), mb = chal3(L, gl + G_MB), bb = chal3(L, gl + G_BB);
    const H3 bb2 = hmul(bb, bb), bb3 = hmul(bb2, bb), bb4 = hmul(bb3, bb);
    auto den_sp = [&](const u64* v) {
        H3 t = hsub(gb, hmulb(mb, x.limbs == 1 ? TAG_SP1 : TAG_SP2));
        t = hsub(t, h3(v[0]));
        t = hsub(t, hmulb(bb, v[1]));
        t = hsub(t, hmulb(bb2, v[2]));
        t = hsub(t, hmulb(bb3, v[3]));
        return hsub(t, hmulb(bb4, v[4]));
    };
    auto den_pw = [&](const u64* v) {
        H3 t = hsub(gb, hmulb(mb, TAG_POW));
        t = hsub(t, h3(v[0]));
        t = hsub(t, hmulb(bb, v[1]));
        return hsub(t, hmulb(bb2, v[2]));
    };
    HFr fsp = hfr0(), fpw = hfr0();
    const ll nt = 1ll << (x.log_n - x.tile_log);
    for (ll ti = 0; ti < nt; ++ti) {
        const HKey k = tile_key(L, s, ti, mont);
        if (k.bad) why |= FL_CANON;
        hfr_add(fsp, h3(1), den_sp(k.sp));
        hfr_add(fpw, h3(1), den_pw(k.pw));
    }
    for (int r = 0; r < NBT; ++r) {
        u64 mv = m[r];
        if (mv >= P) {
            why |= FL_CANON;
            mv = 0;
        }
        u64 v[5];
        if (r < NSP) {
            hsp_row(r, x.limbs, v);
            hfr_add(fsp, h3(hs(0, mv)), den_sp(v));
        } else {
            hpw_row(r - NSP, v);
            hfr_add(fpw, h3(hs(0, mv)), den_pw(v));
        }
    }
    if (hzero(fsp.d) || hzero(fpw.d)) why |= FL_BLK_DEN;
    if (!hzero(fsp.n)) why |= FL_SP_LS;
    if (!hzero(fpw.n)) why |= FL_PW_LS;
    return why;
}

u64 fnv(const u64* p, size_t n) {
    u64 h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i)
        for (int b = 0; b < 8; ++b) {
            h ^= (p[i] >> (8 * b)) & 0xFF;
            h *= 0x100000001B3ull;
        }
    return h;
}

// ---- Device context

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); }
    ~DevBuf() { cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), std::min(h.size(), n) * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

const u64 BASE = (u64)O2_FWD;
const ll REGION = (ll)N_LAYER_SITES * SITE_CELLS;
const u64 POISON = 0xA5A5A5A5A5A5A5A5ull;

struct Ctx {
    const Layer* L;
    uint64_t eqw, partw, fww;
    DevBuf<u64>*codes, *tiles, *chal, *eq, *part, *fw, *o2, *mult, *frac;
    DevBuf<u32>* flags;
    DevBuf<ull>* n_bad;
    DevBuf<u32>* or_bad;
    cudaStream_t st;
};

std::vector<u64> to_mont(const std::vector<u64>& v) {
    std::vector<u64> o(v);
    for (auto& w : o)
        if (w < P) w = hm(w, R64);
    return o;
}
void up_layer(Ctx& c, const Layer& L, bool mont) {
    c.codes->up(mont ? to_mont(L.codes) : L.codes);
    c.tiles->up(mont ? to_mont(L.tiles) : L.tiles);
    c.chal->up(L.chal);
}
int gpu_build(Ctx& c, u64* o2, bool mont) {
    return zkml_tv_o2_cast_y_build_dev(c.codes->p, c.codes->n, c.L->sites.data(), N_LAYER_SITES, c.chal->p, c.eq->p,
                                       c.part->p, o2, BASE, mont, c.st);
}
int gpu_mult(Ctx& c, bool mont) {
    return zkml_tv_o2_cast_y_mult_dev(c.tiles->p, c.tiles->n, c.L->sites.data(), N_LAYER_SITES, c.mult->p, mont, c.st);
}
int gpu_check(Ctx& c, bool mont) {
    CK(cudaMemsetAsync(c.flags->p, 0, c.flags->n * 4, c.st));
    CK(cudaMemsetAsync(c.n_bad->p, 0, 8, c.st));
    CK(cudaMemsetAsync(c.or_bad->p, 0, 4, c.st));
    return zkml_tv_o2_cast_y_check_dev(c.codes->p, c.codes->n, c.tiles->p, c.tiles->n, c.L->sites.data(),
                                       N_LAYER_SITES, c.o2->p, BASE, c.mult->p, c.chal->p, c.eq->p, c.fw->p,
                                       c.frac->p, c.flags->p, c.n_bad->p, c.or_bad->p, mont, c.st);
}

struct Verdict {
    std::vector<u32> g, c;
    ull n_bad;
    u32 or_bad;
};
// GPU and host verdicts of layer L against the committed O2 and mult now
// on the device (host side reads the same committed cells back).
Verdict verdict(Ctx& c, const Layer& L, bool mont, const std::vector<int>& host_sites) {
    Verdict v;
    CHECK(gpu_check(c, mont) == 0, "check launch");
    CK(cudaStreamSynchronize(c.st));
    v.g = c.flags->down();
    v.n_bad = c.n_bad->down()[0];
    v.or_bad = c.or_bad->down()[0];
    v.c.assign(N_LAYER_SITES, 0);
    const std::vector<u64> o2 = c.o2->down(), m = c.mult->down();
    for (int s : host_sites) {
        HFr W, T;
        v.c[s] = cpu_check(L, s, mont, o2.data() + BASE + (ll)s * SITE_CELLS, m.data() + (ll)s * NBT, W, T);
    }
    return v;
}

const char* yes(bool b) { return b ? "PASS" : "FAIL"; }

void census_check() {
    ll tiles = 0, tg = 0, tf = 0, e1 = 0, e2 = 0, n1 = 0, n2 = 0;
    bool same = true;
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        const HSite& h = SITES[s];
        const int ln = ilog2((ll)h.rows * h.k), tl = ilog2(h.tile), lb = h.b_bits <= 24 ? 1 : 2;
        TvO2Site x;
        const char* nm = nullptr;
        same &= zkml_tv_o2_cast_y_census(s, &x, &nm) == 0 && x.log_n == ln && x.tile_log == tl && x.limbs == lb &&
                strcmp(nm, h.name) == 0;
        const ll nt = (ll)h.rows * h.k / h.tile;
        tiles += nt;
        (h.grad ? tg : tf) += nt;
        (lb == 1 ? e1 : e2) += (ll)h.rows * h.k;
        (lb == 1 ? n1 : n2) += 1;
    }
    const ll used = (ll)BASE + REGION;
    const bool ok = same && tiles == 24704 && tg == 20224 && tf == 4480 && e1 == 1245184 && e2 == 1736704 &&
                    n1 == 16 && n2 == 10 && used == 1626624 && O2_CELLS - used == 470528;
    CHECK(ok, "census");
    printf("O2_CAST_Y CENSUS sites=26 (1-limb %lld, 2-limb %lld) tiles=%lld (grad %lld + fwd %lld) elems=%lld "
           "(1L %lld + 2L %lld) o2_used=%lld/%lld free=%lld b3_cells=%lld side_words=%d lib_census=%s %s\n",
           n1, n2, tiles, tg, tf, e1 + e2, e1, e2, used, O2_CELLS, O2_CELLS - used, REGION, N_LAYER_SITES * NBT,
           same ? "match" : "DIFF", yes(ok));
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 11;
    bool bench = true;
    std::string dump;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--skip-bench")) bench = false;
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("O2_CAST_Y device=%s sm_%d%d mutant=%d\n", prop.name, prop.major, prop.minor, MUT);
    census_check();

    const Layer L = make_layer(0x0B3021C0DE5EEDull);
    Ctx c{};
    c.L = &L;
    CHECK(zkml_tv_o2_cast_y_scratch(L.sites.data(), N_LAYER_SITES, &c.eqw, &c.partw, &c.fww) == 0, "scratch");
    DevBuf<u64> d_codes(L.codes.size()), d_tiles(L.tiles.size()), d_chal(L.chal.size()), d_eq(c.eqw),
        d_part(c.partw), d_fw(c.fww), d_o2((size_t)O2_CELLS), d_mult((size_t)N_LAYER_SITES * NBT),
        d_frac((size_t)N_LAYER_SITES * 12);
    DevBuf<u32> d_flags(N_LAYER_SITES), d_or(1);
    DevBuf<ull> d_nbad(1);
    c.codes = &d_codes;
    c.tiles = &d_tiles;
    c.chal = &d_chal;
    c.eq = &d_eq;
    c.part = &d_part;
    c.fw = &d_fw;
    c.o2 = &d_o2;
    c.mult = &d_mult;
    c.frac = &d_frac;
    c.flags = &d_flags;
    c.n_bad = &d_nbad;
    c.or_bad = &d_or;
    CK(cudaStreamCreate(&c.st));

    // Shape refusals of the entry points.
    {
        TvO2Site bad = L.sites[0];
        bad.log_n = 11;
        CHECK(zkml_tv_o2_cast_y_build_dev(d_codes.p, d_codes.n, &bad, 1, d_chal.p, d_eq.p, d_part.p, d_o2.p, BASE, 0,
                                          c.st) == -2,
              "log_n 11 refused");
        CHECK(zkml_tv_o2_cast_y_build_dev(d_codes.p, d_codes.n, L.sites.data(), N_LAYER_SITES, d_chal.p, d_eq.p,
                                          d_part.p, d_o2.p, BASE + 1, 0, c.st) == -2,
              "unaligned o2_base refused");
        CHECK(zkml_tv_o2_cast_y_build_dev(d_codes.p, d_codes.n, L.sites.data(), N_LAYER_SITES, d_chal.p, d_eq.p,
                                          d_part.p, d_o2.p, (u64)O2_CELLS - 1024, 0, c.st) == -2,
              "o2 region past 2^21 refused");
        CHECK(zkml_tv_o2_cast_y_build_dev(d_codes.p, d_codes.n - 100, L.sites.data(), N_LAYER_SITES, d_chal.p, d_eq.p,
                                          d_part.p, d_o2.p, BASE, 0, c.st) == -2,
              "short code arena refused");
        CHECK(zkml_tv_o2_cast_y_build_dev(d_codes.p, d_codes.n, L.sites.data(), N_LAYER_SITES, d_chal.p, d_eq.p,
                                          d_eq.p, d_o2.p, BASE, 0, c.st) == -2,
              "aliased scratch refused");
        CHECK(zkml_tv_o2_cast_y_build_dev(nullptr, d_codes.n, L.sites.data(), N_LAYER_SITES, d_chal.p, d_eq.p,
                                          d_part.p, d_o2.p, BASE, 0, c.st) == -1,
              "null refused");
        CHECK(zkml_tv_o2_cast_y_cell(25, 1, 2, 255, BASE) == (ll)BASE + REGION - 1, "last cell");
        CHECK(zkml_tv_o2_cast_y_cell(0, 0, 0, 0, BASE) == (ll)BASE, "first cell");
    }

    // 1. Build on a poisoned O2 and compare every cell with the host.
    up_layer(c, L, false);
    CK(cudaMemset(d_o2.p, 0xA5, d_o2.n * 8));
    CHECK(gpu_build(c, d_o2.p, false) == 0, "build launch");
    CK(cudaStreamSynchronize(c.st));
    const std::vector<u64> o2 = d_o2.down();
    std::vector<u64> ref((size_t)REGION);
    ll diffs = 0, poison_bad = 0;
    printf("O2_CAST_Y PARITY site digests (fnv64 of 1,536 cells, gpu == host):");
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        cpu_y(L, s, false, ref.data() + (ll)s * SITE_CELLS);
        ll d = 0;
        for (ll i = 0; i < SITE_CELLS; ++i) d += o2[BASE + (ll)s * SITE_CELLS + i] != ref[(ll)s * SITE_CELLS + i];
        diffs += d;
        printf(" %s=%016llx%s", SITES[s].name, (ull)fnv(o2.data() + BASE + (ll)s * SITE_CELLS, SITE_CELLS),
               d ? "(DIFF)" : "");
    }
    printf("\n");
    for (ll i = 0; i < O2_CELLS; ++i)
        if ((i < (ll)BASE || i >= (ll)BASE + REGION) && o2[i] != POISON) ++poison_bad;
    const u64 region_fnv = fnv(o2.data() + BASE, (size_t)REGION);
    CHECK(diffs == 0, "cast Y diffs %lld", diffs);
    CHECK(poison_bad == 0, "cells outside the B3 block written: %lld", poison_bad);
    printf("O2_CAST_Y PARITY cells=%lld diffs=%lld outside_written=%lld/%lld region_fnv=%016llx %s\n", REGION, diffs,
           poison_bad, O2_CELLS - REGION, (ull)region_fnv, yes(diffs == 0 && poison_bad == 0));

    // 2. Block-table multiplicities.
    CHECK(gpu_mult(c, false) == 0, "mult launch");
    CK(cudaStreamSynchronize(c.st));
    const std::vector<u64> mult = d_mult.down();
    std::vector<u64> mref((size_t)N_LAYER_SITES * NBT);
    ll mdiff = 0, mtiles = 0;
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        cpu_mult(L, s, false, mref.data() + (ll)s * NBT);
        ll sum_sp = 0, sum_pw = 0;
        for (int r = 0; r < NBT; ++r) {
            mdiff += mult[(ll)s * NBT + r] != mref[(ll)s * NBT + r];
            (r < NSP ? sum_sp : sum_pw) += (ll)mref[(ll)s * NBT + r];
        }
        const ll nt = 1ll << (L.sites[s].log_n - L.sites[s].tile_log);
        CHECK(sum_sp == nt && sum_pw == nt, "site %s honest keys all on the tables (%lld %lld of %lld)",
              SITES[s].name, sum_sp, sum_pw, nt);
        mtiles += nt;
    }
    CHECK(mdiff == 0, "multiplicity diffs %lld", mdiff);
    printf("O2_CAST_Y MULT words=%d diffs=%lld tiles_counted=%lld fnv=%016llx %s\n", N_LAYER_SITES * NBT, mdiff,
           mtiles, (ull)fnv(mult.data(), mult.size()), yes(mdiff == 0));
    if (!dump.empty()) {
        const std::string f1 = dump + "/o2_b3_region.bin", f2 = dump + "/o2_mult_side.bin";
        FILE* f = fopen(f1.c_str(), "wb");
        if (f) {
            fwrite(o2.data() + BASE, 8, (size_t)REGION, f);
            fclose(f);
        }
        f = fopen(f2.c_str(), "wb");
        if (f) {
            fwrite(mult.data(), 8, mult.size(), f);
            fclose(f);
        }
    }

    // 3. Honest check: GPU flags, host flags, fractions, balance.
    Verdict hv = verdict(c, L, false, std::vector<int>{});
    const std::vector<u64> frac = d_frac.down();
    ll gpu_rej = 0, cpu_rej = 0, frac_bad = 0, n_el = 0, n_ti = 0;
    H3 sum_w = h3(0), sum_t = h3(0);
    u64 wdig = 0xCBF29CE484222325ull;
    for (int s = 0; s < N_LAYER_SITES; ++s) {
        n_el += 1ll << L.sites[s].log_n;
        n_ti += 1ll << (L.sites[s].log_n - L.sites[s].tile_log);
        HFr W, T;
        hv.c[s] = cpu_check(L, s, false, o2.data() + BASE + (ll)s * SITE_CELLS, mult.data() + (ll)s * NBT, W, T);
        gpu_rej += hv.g[s] != 0;
        cpu_rej += hv.c[s] != 0;
        const u64* q = frac.data() + (ll)s * 12;
        const HFr gw{h3(q[0], q[1], q[2]), h3(q[3], q[4], q[5])}, gt{h3(q[6], q[7], q[8]), h3(q[9], q[10], q[11])};
        frac_bad += !hfr_same(gw, W) || !hfr_same(gt, T);
        const H3 wv = hval(W), tv = hval(T);
        frac_bad += !heq(wv, tv);
        sum_w = hadd(sum_w, wv);
        sum_t = hadd(sum_t, tv);
        const u64 wd[3] = {wv.a, wv.b, wv.c};
        for (int i = 0; i < 3; ++i)
            for (int b = 0; b < 8; ++b) {
                wdig ^= (wd[i] >> (8 * b)) & 0xFF;
                wdig *= 0x100000001B3ull;
            }
    }
    const bool hon = gpu_rej == 0 && cpu_rej == 0 && hv.n_bad == 0 && frac_bad == 0 && heq(sum_w, sum_t);
    CHECK(hon, "honest check gpu_rej=%lld cpu_rej=%lld n_bad=%llu frac_bad=%lld", gpu_rej, cpu_rej, hv.n_bad, frac_bad);
    printf("O2_CAST_Y BALANCE GF(p^3) sites=26 W==T %lld/26 gpu_frac==host %lld/26 n_bad=%llu elems=%lld tiles=%lld "
           "family_sum=(%016llx,%016llx,%016llx) W_digest=%016llx %s\n",
           (ll)N_LAYER_SITES - cpu_rej, (ll)N_LAYER_SITES - frac_bad, hv.n_bad, n_el, n_ti, (ull)sum_w.a,
           (ull)sum_w.b, (ull)sum_w.c, (ull)wdig, yes(hon));

    // 4. Forgery controls (1 site each) and their paired mutants.
    struct Ctl {
        const char* id;
        const char* what;
        const char* site;
        u32 want;
        int mutant;
    };
    const Ctl CTL[6] = {
        {"F1", "forged code: sign bit of 1 element, Y kept", "L14", FL_CODE_LS, 1},
        {"F2", "forged Y1 multiplicity: weight moved between 2 codes", "L3", FL_CODE_LS, 2},
        {"F3", "forged t_b: 2 t_b on 1 active tile", "L15", FL_SP_LS, 3},
        {"F4", "active tile keyed to the ShiftPair sentinel (de 63, nz 1, s_w = t_b = 0)", "L1", FL_SP_LS, 4},
        {"F5", "forged tile_mul: 2^(fs + 1) on 1 active tile", "L13", FL_PW_LS, 5},
        {"F6", "code word 256 on 1 element, Y rebuilt", "L20", FL_CODE_RANGE | FL_CODE_LS, 0}};
    int pair_ok = 0, pair_n = 0;
    for (const Ctl& t : CTL) {
        Layer F = L;
        std::vector<u64> fo2 = o2;
        const int s = site_idx(t.site);
        const TvO2Site& x = F.sites[s];
        const ll nt = 1ll << (x.log_n - x.tile_log);
        ll ti = -1;
        for (ll i = nt / 3; i < nt; ++i) {
            const ll at = x.tile_off + (ll)TC_NZ * x.tstride + i;
            if (F.tiles[at] == 1 && F.tiles[x.tile_off + (ll)TC_FS * x.tstride + i] < 6 &&
                F.tiles[x.tile_off + (ll)TC_TB * x.tstride + i] >= 1) {
                ti = i;
                break;
            }
        }
        CHECK(ti >= 0, "%s: no active tile", t.id);
        auto tcol = [&](int col) -> u64& { return F.tiles[x.tile_off + (ll)col * x.tstride + ti]; };
        bool rebuild_y = false, rebuild_m = false;
        if (!strcmp(t.id, "F1")) {
            ll e = x.code_off + (ti << x.tile_log);
            while (F.codes[e] == 0) ++e;
            F.codes[e] ^= 0x80;
        } else if (!strcmp(t.id, "F2")) {
            const ll at = BASE + (ll)s * SITE_CELLS;
            fo2[at + 0x10] = ha(fo2[at + 0x10], 12345);
            fo2[at + 0x20] = hs(fo2[at + 0x20], 12345);
        } else if (!strcmp(t.id, "F3")) {
            tcol(TC_TB) = 2 * tcol(TC_TB);
            rebuild_m = true;
        } else if (!strcmp(t.id, "F4")) {
            tcol(TC_DEFF) = KEY_SENT;
            tcol(TC_SW) = 0;
            tcol(TC_TB) = 0;
            rebuild_m = true;
        } else if (!strcmp(t.id, "F5")) {
            tcol(TC_TMUL) = 2 * tcol(TC_TMUL);
            rebuild_m = true;
        } else {
            F.codes[x.code_off + (ti << x.tile_log) + 3] = 256;
            rebuild_y = true;
        }
        c.L = &F;
        up_layer(c, F, false);
        d_o2.up(fo2);
        if (rebuild_y) CHECK(gpu_build(c, d_o2.p, false) == 0, "forger build");
        if (rebuild_m) {
            CHECK(gpu_mult(c, false) == 0, "forger mult");
            CK(cudaStreamSynchronize(c.st));
            const std::vector<u64> fm_ = d_mult.down();
            std::vector<u64> fr(NBT);
            cpu_mult(F, s, false, fr.data());
            CHECK(!memcmp(fr.data(), fm_.data() + (ll)s * NBT, NBT * 8), "%s forged multiplicities gpu == host", t.id);
        } else {
            d_mult.up(mult);
        }
        const Verdict v = verdict(c, F, false, std::vector<int>{s});
        bool others = true, same = true;
        for (int q = 0; q < N_LAYER_SITES; ++q) {
            same &= v.g[q] == v.c[q];
            if (q != s) others &= v.g[q] == 0;
        }
        const bool refused = v.g[s] != 0;
        const bool named = (v.g[s] & t.want) == t.want;
        if (MUT == 0) {
            const bool ok = refused && named && others && same && v.n_bad > 0;
            CHECK(ok, "%s refused by name on %s only (gpu 0x%x host 0x%x)", t.id, t.site, v.g[s], v.c[s]);
            printf("O2_CAST_Y CONTROL %s site=%s gpu=%s(0x%02x) host=%s(0x%02x) n_bad=%llu other_sites_clean=%d %s : %s\n",
                   t.id, t.site, refused ? "REFUSED" : "ACCEPTED", v.g[s], v.c[s] ? "REFUSED" : "ACCEPTED", v.c[s],
                   v.n_bad, (int)others, yes(ok), t.what);
        } else {
            printf("O2_CAST_Y MUTANT_ROW m=%d control=%s gpu=%s(0x%02x) host=%s(0x%02x)%s\n", MUT, t.id,
                   refused ? "REFUSED" : "ACCEPTED", v.g[s], v.c[s] ? "REFUSED" : "ACCEPTED", v.c[s],
                   t.mutant == MUT ? " (paired)" : "");
            CHECK(same, "%s mutant gpu == host", t.id);
            if (t.mutant == MUT) {
                ++pair_n;
                const bool ok = !refused && v.n_bad == 0 && same;
                pair_ok += ok;
                CHECK(ok, "mutant %d accepts its paired control %s", MUT, t.id);
            }
        }
        c.L = &L;
    }
    // Informational: a code forged consistently (Y rebuilt from it) balances
    // here; the CastFinal bracket of the cast DS refuses it.
    {
        Layer F = L;
        const int s = site_idx("L14");
        const TvO2Site& x = F.sites[s];
        ll e = x.code_off + (1ll << x.log_n) / 2;
        while (F.codes[e] == 0) ++e;
        F.codes[e] ^= 0x80;
        c.L = &F;
        up_layer(c, F, false);
        d_mult.up(mult);
        CHECK(gpu_build(c, d_o2.p, false) == 0, "info build");
        const Verdict v = verdict(c, F, false, std::vector<int>{s});
        printf("O2_CAST_Y INFO consistent code forgery (Y rebuilt) site=L14 gpu=%s(0x%02x) host=0x%02x: the O2 arm binds "
               "Y to the committed codes only; the bracket gate refuses the code\n",
               v.g[s] ? "REFUSED" : "ACCEPTED", v.g[s], v.c[s]);
        c.L = &L;
    }

    // 5. Montgomery inputs give the same cells, counts and verdict.
    {
        up_layer(c, L, true);
        CK(cudaMemset(d_o2.p, 0xA5, d_o2.n * 8));
        CHECK(gpu_build(c, d_o2.p, true) == 0, "mont build");
        CHECK(gpu_mult(c, true) == 0, "mont mult");
        CK(cudaStreamSynchronize(c.st));
        const std::vector<u64> o2m = d_o2.down(), mm = d_mult.down();
        const bool same = !memcmp(o2m.data(), o2.data(), o2.size() * 8) && mm == mult;
        Layer LM = L;
        LM.codes = to_mont(L.codes);
        LM.tiles = to_mont(L.tiles);
        const Verdict v = verdict(c, LM, true, std::vector<int>{site_idx("L16")});
        ll rej = 0;
        for (u32 f : v.g) rej += f != 0;
        const bool ok = same && rej == 0 && v.c[site_idx("L16")] == 0;
        CHECK(ok, "mont inputs");
        printf("O2_CAST_Y MONT cells_and_mult_equal=%d gpu_rejected_sites=%lld host_L16=0x%02x %s\n", (int)same, rej,
               v.c[site_idx("L16")], yes(ok));
    }

    // 6. R-SC3: the secret scratch reads back zero after the scrub.
    {
        CHECK(zkml_tv_o2_cast_y_scrub_dev(d_part.p, d_part.n * 8, c.st) == 0, "scrub part");
        CHECK(zkml_tv_o2_cast_y_scrub_dev(d_fw.p, d_fw.n * 8, c.st) == 0, "scrub fw");
        CK(cudaStreamSynchronize(c.st));
        const std::vector<u64> p = d_part.down(), w = d_fw.down();
        ll nzw = 0;
        for (u64 x : p) nzw += x != 0;
        for (u64 x : w) nzw += x != 0;
        CHECK(nzw == 0, "scrub");
        printf("O2_CAST_Y SCRUB words=%zu nonzero=%lld %s\n", p.size() + w.size(), nzw, yes(nzw == 0));
    }

    // 6b. P1-1 API guard: wrapped o2_base near 2^64 must be refused.
    {
        const u64 wrap_b = (u64)0 - (u64)SITE_CELLS;
        const u64 wrap_all = (u64)0 - (u64)N_LAYER_SITES * (u64)SITE_CELLS;
        const long long c1 = zkml_tv_o2_cast_y_cell(0, 0, 0, 0, wrap_b);
        const long long c2 = zkml_tv_o2_cast_y_cell(0, 0, 0, 0, wrap_all);
        const int rc_b = zkml_tv_o2_cast_y_build_dev(
            d_codes.p, d_codes.n, L.sites.data(), N_LAYER_SITES,
            d_chal.p, d_eq.p, d_part.p, d_o2.p, wrap_all, 0, c.st);
        const int rc_c = zkml_tv_o2_cast_y_check_dev(
            d_codes.p, d_codes.n, d_tiles.p, d_tiles.n, L.sites.data(), N_LAYER_SITES,
            d_o2.p, wrap_all, d_mult.p, d_chal.p, d_eq.p, d_fw.p,
            d_frac.p, d_flags.p, d_nbad.p, d_or.p, 0, c.st);
        const bool ok = c1 == -1 && c2 == -1 && rc_b == -2 && rc_c == -2;
        CHECK(ok, "base_ok wraparound guard");
        printf("O2_CAST_Y BASE_WRAP_GUARD cell=%lld,%lld build=%d check=%d %s\n", c1, c2, rc_b, rc_c, yes(ok));
    }

    // 7. Quick timing (constant flow: the time does not depend on the codes).
    if (bench && MUT == 0) {
        up_layer(c, L, false);
        const int NL = 8;
        DevBuf<u64> o2s((size_t)O2_CELLS * NL);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        auto timed = [&](auto&& fn) {
            CK(cudaEventRecord(e0, c.st));
            fn();
            CK(cudaEventRecord(e1, c.st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return (double)ms;
        };
        for (int w = 0; w < 3; ++w) gpu_build(c, o2s.p, false);
        std::vector<double> t1, t8, tm, tc;
        for (int r = 0; r < reps; ++r) t1.push_back(timed([&] { gpu_build(c, o2s.p, false); }));
        for (int r = 0; r < std::max(3, reps / 2); ++r)
            t8.push_back(timed([&] {
                for (int l = 0; l < NL; ++l) gpu_build(c, o2s.p + (size_t)l * O2_CELLS, false);
            }));
        CK(cudaMemcpy(d_o2.p, o2.data(), o2.size() * 8, cudaMemcpyHostToDevice));
        d_mult.up(mult);
        for (int r = 0; r < reps; ++r) tm.push_back(timed([&] { gpu_mult(c, false); }));
        for (int r = 0; r < reps; ++r) tc.push_back(timed([&] { gpu_check(c, false); }));
        CK(cudaStreamSynchronize(c.st));
        printf("O2_CAST_Y TIME build_ms_per_layer median=%.4f min=%.4f (reps=%d) build_ms_8_layers median=%.4f "
               "(reps=%zu) mult_ms_per_layer median=%.4f check_ms_per_layer median=%.4f\n",
               median(t1), *std::min_element(t1.begin(), t1.end()), reps, median(t8), t8.size(), median(tm),
               median(tc));
    }

    CK(cudaStreamDestroy(c.st));
    const bool pass = g_bad == 0 && (MUT == 0 || (pair_n == 1 && pair_ok == 1));
    printf("O2_CAST_Y %s checks_ok=%lld checks_bad=%lld mutant=%d%s\n", pass ? "PASS" : "FAIL", g_ok, g_bad, MUT,
           MUT ? (pair_ok ? " paired_control_accepted (killed against the base build)" : " paired_control_refused") : "");
    return pass ? 0 : 1;
}

#endif  // TV_BWD_O2_CAST_Y_MAIN
