// Training verification, Stage B.3 (spec TV_STAGE_B3_E4M3_BWD_SPEC.md v2.6,
// sections 2.3, 2.4, 3.1 and 4.2): constant-flow sm_90 witness packers and
// checkers for the backward E4M3 casts (Form-B1-K17) and the rounded 2^-24
// divisions of ce_probs and P_h.
// Author: Deepak Buddha
//
// GPU twin of the cast and division parts of src/tv/bwd_e4m3_ref.rs
// (cast_e4m3, check_cast, div_witness, check_div). The harness rebuilds every
// column on the host from the same rules and compares each word.
//
// 1. Form-B1-K17 cast of an integer tensor w (Goldilocks words, |w| <= 2^B,
//    B <= 48, and |w| <= 2^48 + 2^30 at B = 48 for the L14/L15 gsc_raw) on
//    per-tile grids 2^g. Tiles of T = 64 or 128 along the
//    contraction: 1xT (dgrad, input rows x k) or Tx1 (wgrad, input k x rows,
//    read as column strips). Element order is tile-major, x = ti T + u with
//    ti = i b_k + t. A floor group is group_rows contraction rows (1: per row;
//    64 or all rows: per head).
//      e_raw    = clamp(ceil(log2(amax 2^g / 448)), -126, 126) on active tiles
//      e_floor  = max e_raw - 6 per group, e_b = max(e_raw, e_floor)
//      tile_mul = 2^(e_b - e_floor), delta = e_b - g in [-8, B - 8]
//      ShiftPair[delta_eff] = (s_w, t_b, is_neg): delta_eff = delta + 8 on
//               an active tile, the sentinel 63 -> (0, 0, 0) on an inactive
//               one; s_w = 2^max(0, 10 - delta), t_b = 2^max(0, delta - 10),
//               is_neg = [delta < 0] (2 limbs only)
//      code     = RNE(w 2^(9 - delta)) on OCP E4M3FN, single zero 0x00
//      bracket  M_lo(c) t_b + m_lo_adj(c) <= s_w w <= M_hi(c) t_b - m_hi_adj(c)
//               as l = s_w w - LO, h = HI - s_w w (1 limb of 24 bits at
//               B <= 24, else 2 limbs). At 2 limbs the l gate is
//               l_lo + 2^24 (1 - is_neg) l_top = s_w w - LO, and is_neg = 1
//               sets l_top = w + 2^23 in [0, 2^24), so s_w w cannot wrap
//      lb_en    = (1 - at_floor) (1 - at_min126) nz, abs_vb = (1 - 2 sig) v_b
//               (v_b = the first max element of the tile)
//      A17 lower bracket lb_en (s_w abs_vb - 224 2^10 t_b - 1 - l0 - 2^24 l1)
//               = 0, every gate of degree <= 3
//      fs       = nz (e_b - e_floor); (fs, nz, tile_mul) in the 8-row power
//               table {(0, 0, 0)} + {(f, 1, 2^f) : f in [0, 6]}
//      inv_vb   = abs_vb^-1 on an active tile, 0 on an inactive one:
//               abs_vb inv_vb = nz and (1 - nz) inv_vb = 0 (keyed on nz)
//      row_max_oh on the first tile of the group with fs = 6.
//    Columns (SoA, col * stride + index, canonical or Montgomery):
//      element 1 limb: code, oh, l_top, h_top; 2 limbs: code, oh, l_lo,
//              l_top, h_lo, h_top
//      tile    sig, v_b, t_b, s_w, e_b, nz, tile_mul, row_max_oh, at_floor,
//              at_min126, l0, delta_eff, lb_en, abs_vb, fs, inv_vb (16;
//              + l1, is_neg at 2 limbs: 18)
//      group   e_floor, row_nz
//    plus optional int32 A_scaled = m0(code) tile_mul (< 2^24) and e_floor.
// 2. Rounded division p = floor((2^25 e + D) / (2D)) per row of e:
//      r_val = 2^25 e + D - 2 p D in [0, 2D), s_val = 2D - 1 - r_val,
//      p_one = [p = 2^24], p - p_one in [0, 2^24).
//    ce_probs (D private): columns r_lo, r_hi, s_lo, p_one, and D^-1 per row.
//    P_h (D public): columns r_lo, s_lo, p_one; r_hi and s_hi are affine.
//
// Entry points (enqueue-only on 1 stream; no host sync, no allocation, graph
// capturable). Each returns a pending CUDA error first, then -1 (null), -2
// (shape, stride, mont, or overlapping buffers), else 0 or the launch error.
// Counters are never zeroed inside a launch: *d_n_bad gains 1 per refused
// unit and *d_or_bad the reason bits; a witness is usable only at 0.
//   zkml_tv_b3_cast_k17_pack_dev    3 kernels (+3 with mont)
//   zkml_tv_b3_cast_k17_check_dev   2 kernels; every identity and range of 3.1,
//                                   and the input window |w| <= 2^B
//                                   (2^48 + 2^30 at B = 48) of 3.1 item 1
//   zkml_tv_b3_div24_pack_dev       2 kernels (+4 with mont)
//   zkml_tv_b3_div24_check_dev      2 kernels; every identity and range of 4.2
//   zkml_tv_b3_reset_dev, zkml_tv_b3_cast_scrub_dev   counters; R-SC3 zeroing
//
// Constant flow: secret words never reach a branch, a guard predicate, an
// address, MUFU or local memory, and no FP instruction runs. Compares are
// integer bit math behind a volatile barrier (no min, max or ?: on secrets);
// loops, exits and shapes read public parameters and thread indices only.
//
// Library: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -cubin bwd_cast_b3.cu
// Harness: nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo -DTV_BWD_CAST_B3_MAIN \
//          bwd_cast_b3.cu -o bwd_cast_b3
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin bwd_cast_b3.cubin
//   --sig "tv_b3_cast_:ptr=<11 words, 0x210 to 0x260 step 8, comma list>"
//   --sig 'tv_b3_div_:ptr=0x210,0x218,0x220,0x228,0x230,0x238,0x240,0x248'
//   --sig 'tv_b3_mont_k:ptr=0x210'
// Run: bwd_cast_b3 [full|san] [--no-plant] [--skip-bench] [--reps N]

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef TV_BWD_CAST_B3_MUTANT
#define TV_BWD_CAST_B3_MUTANT 0
#endif
#if TV_BWD_CAST_B3_MUTANT != 0 && !defined(TV_BWD_CAST_B3_MAIN)
#error "TV_BWD_CAST_B3_MUTANT is harness-only"
#endif

extern "C" {
// One cast site. rows and k are the contraction view (rows x k); wgrad = 1
// reads the input as k x rows row-major. k, tile, group_rows: powers of 2.
typedef struct TvB3CastShape {
    long long rows;
    long long k;
    int32_t tile;
    int32_t wgrad;
    int32_t group_rows;
    int32_t b_bits;
} TvB3CastShape;

// One division site: e is rows x cols row-major (cols a power of 2, >= 32),
// D = row sum. e <= 2^e_bits, D <= 2^d_bits, r_val, s_val < 2^(24 + d_top).
typedef struct TvB3DivShape {
    long long rows;
    long long cols;
    int32_t priv_den;
    int32_t e_bits;
    int32_t d_bits;
    int32_t d_top;
} TvB3DivShape;
}

namespace tv_b3 {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

constexpr u64 P = 0xFFFFFFFF00000001ull;
constexpr u64 HALF = P >> 1;
constexpr u64 R64 = 0xFFFFFFFFull;           // 2^64 mod p (Montgomery R)
constexpr u64 RINV = 0xFFFFFFFE00000001ull;  // 2^-64 = 2^128 mod p
constexpr u64 INV2_24 = 0xFFFFFEFF00000101ull;  // 2^-24
constexpr u64 TWO24 = 1ull << 24;
constexpr u64 M24 = TWO24 - 1;
constexpr u64 TWO48 = 1ull << 48;
constexpr u64 E4M3_TOP = 229376;  // 448 on the 2^-9 grid
constexpr u64 LOWER_K = 229376;   // 448 2^(e-1) on the 2^-10 grid at t_b = 1
constexpr int TPB = 256, WPB = TPB / 32, MAX_GRID = 1024;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr i64 UE_MIN = -126, UE_MAX = 126, FLOOR_W = 6;
constexpr i64 E_NONE = -(1ll << 20);
constexpr i64 GRID_LIM = 1ll << 20;
constexpr long long MAX_EL = 1ll << 30;
constexpr uint64_t MAX_STRIDE = 1ull << 40;

// Element columns.
enum { EC_CODE = 0, EC_OH = 1, EC_LLO = 2, EC_HLO = 4 };
__host__ __device__ constexpr int ec_ltop(int limbs) { return limbs == 1 ? 2 : 3; }
__host__ __device__ constexpr int ec_htop(int limbs) { return limbs == 1 ? 3 : 5; }
// Tile columns, spec 3.1 order: 16 shared, then l1 and is_neg at 2 limbs.
enum {
    TC_SIG,
    TC_VB,
    TC_TB,
    TC_SW,
    TC_EB,
    TC_NZ,
    TC_TMUL,
    TC_RMO,
    TC_ATF,
    TC_ATM,
    TC_L0,
    TC_DEFF,
    TC_LB_EN,
    TC_ABS_VB,
    TC_FS,
    TC_INV_VB,
    TC_L1,
    TC_INEG
};
constexpr int NTC1 = 16, NTC2 = 18;
static_assert(TC_DEFF == 11 && TC_LB_EN == 12 && TC_ABS_VB == 13 && TC_FS == 14 && TC_INV_VB == 15,
              "spec 3.1 block column order");
static_assert(NTC1 == TC_INV_VB + 1 && TC_L1 == NTC1 && NTC2 == TC_INEG + 1, "16 / 18 block columns");
constexpr i64 POW_FS_MAX = 6;             // power table rows f in [0, 6] (+ (0, 0, 0))
constexpr i64 KEY_SENT = 63;              // ShiftPair key of an inactive tile
constexpr u64 HALF23 = 1ull << 23;        // l_top = w + 2^23 at is_neg = 1
constexpr u64 LIM48 = TWO48 + (1ull << 30);  // |w| window at B = 48
enum { GC_EFLOOR = 0, GC_ROWNZ = 1, NGC = 2 };
// Division columns: ce_probs r_lo, r_hi, s_lo, p_one; P_h r_lo, s_lo, p_one.
enum { DC_RLO = 0, DC_RHI = 1 };
__host__ __device__ constexpr int dc_slo(int priv) { return priv ? 2 : 1; }
__host__ __device__ constexpr int dc_pone(int priv) { return priv ? 3 : 2; }

// Pack reasons (*d_or_bad of a pack).
constexpr u32 PK_CANON = 1u, PK_WIDE = 2u, PK_GRID = 4u, PK_SHIFT = 8u, PK_SAT = 16u, PK_LIMB = 32u,
              PK_LOWER = 64u, PK_DENOM = 128u, PK_DOMAIN = 256u;
// Cast check flags (spec refusal names in brackets).
constexpr u32 CF_CODE = 1u << 0;       // code off the 8-bit TYPE_FP8 table [CastCode]
constexpr u32 CF_FINAL = 1u << 1;      // RNE bracket limbs, is_neg wrap-kill [CastFinal]
constexpr u32 CF_INACTIVE = 1u << 2;   // nz = 0 tile off its zero state [CastInactive]
constexpr u32 CF_RANGE = 1u << 3;      // e_b + 126 in [0, 252], at_min126 [A17_UE8M0_RANGE]
constexpr u32 CF_FLOOR = 1u << 4;      // at_floor fs = 0 [A17_CLAMP_FLOOR]
constexpr u32 CF_TILEMUL = 1u << 5;    // (fs, nz, tile_mul) in the power table [TileMulLookup]
constexpr u32 CF_SHIFT = 1u << 6;      // delta_eff key or 63, its table row [ShiftPairLookup]
constexpr u32 CF_MAXSEL = 1u << 7;     // oh boolean, sum oh = nz, v_b = sum oh w [CastMaxSelect]
constexpr u32 CF_LOWER = 1u << 8;      // lb_en-gated A17 lower bracket [CastLowerBracket]
constexpr u32 CF_BOOL = 1u << 9;       // b (b - 1) = 0: nz, sig, at_floor, at_min126, is_neg
constexpr u32 CF_RMO_BOOL = 1u << 10;  // row_max_oh boolean, on active tiles [RowMaxBool]
constexpr u32 CF_RMO_ATT = 1u << 11;   // row_max_oh (fs - 6) = 0 [RowMaxAttained]
constexpr u32 CF_RMO_SUM = 1u << 12;   // sum row_max_oh = row_nz [RowMaxSum]
constexpr u32 CF_ROWNZ = 1u << 13;     // row_nz boolean, gates nz and e_floor [RowNzFloor]
constexpr u32 CF_CANON = 1u << 14;     // a column or input word >= p
constexpr u32 CF_WDOM = 1u << 15;      // |w| above 2^B (2^48 + 2^30 at B = 48)
constexpr u32 CF_INV_VB = 1u << 24;    // abs_vb inv_vb = nz, (1 - nz) inv_vb = 0 [CastActiveNonZero]
constexpr u32 CF_FS = 1u << 25;        // fs = nz (e_b - e_floor) [FloorSlackKey]
constexpr u32 CF_LB_DEF = 1u << 26;    // lb_en or abs_vb off its definition [CastLowerBracket]
// Division check flags.
constexpr u32 DF_PONE = 1u << 16;    // p_one boolean [QuotientRangeLogUp]
constexpr u32 DF_QRANGE = 1u << 17;  // p - p_one in [0, 2^24) [QuotientRangeLogUp]
constexpr u32 DF_RRANGE = 1u << 18;  // r_val limbs in range [NonNegDivFinal]
constexpr u32 DF_SRANGE = 1u << 19;  // s_val limbs in range [NonNegDivFinal]
constexpr u32 DF_DENOM = 1u << 20;   // D D^-1 = 1, or public D >= 1 [DenomNonZero]
constexpr u32 DF_DSUM = 1u << 21;    // D = sum of the row of e
constexpr u32 DF_DOMAIN = 1u << 22;  // e <= 2^e_bits, D <= 2^d_bits
constexpr u32 DF_CANON = 1u << 23;   // a column or input word >= p

#define DV __device__ __forceinline__

// ---- Constant-flow integer and field primitives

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
DV u64 ne(u64 a, u64 b) { return nz(a ^ b); }
DV u64 ge(u64 a, u64 b) { return 1ull ^ lt(a, b); }
DV u64 slt(i64 a, i64 b) { return opq((u64)(a - b) >> 63); }  // |a - b| < 2^63
DV i64 smax(i64 a, i64 b) { return (i64)sel(slt(a, b), (u64)b, (u64)a); }
DV i64 smin(i64 a, i64 b) { return (i64)sel(slt(a, b), (u64)a, (u64)b); }
DV u64 cy3(u64 a, u64 b, u64 s) { return opq(((a & b) | ((a | b) & ~s)) >> 63); }
// __clzll lowers to a move predicated on hi != 0; this mask select does not.
DV u64 clz64(u64 x) {
    const u32 hi = (u32)(x >> 32), lo = (u32)x;
    const u32 m = (u32)opq(0ull - (u64)((hi | (0u - hi)) >> 31));
    return (u64)((u32)__clz((int)((hi & m) | (lo & ~m))) + (32u & ~m));
}
DV u64 bitlen(u64 x) { return 64ull - clz64(x); }
DV u64 p2(u64 k) { return 1ull << (k & 63ull); }
// min(t, last) of 2 public indices.
DV long long min_idx(long long t, long long last) {
    const u64 over = opq((u64)(last - t) >> 63);
    return t ^ ((t ^ last) & -(long long)over);
}

DV u64 fa(u64 a, u64 b) {
    const u64 s0 = a + b;
    u64 s = s0 + (R64 & msk(cy3(a, b, s0)));
    s -= P & msk(1ull ^ lt(s, P));
    return s;
}
DV u64 fs(u64 a, u64 b) { return (a - b) + (P & msk(lt(a, b))); }
DV u64 fm(u64 a, u64 b) {
    const u64 lo = a * b, hi = __umul64hi(a, b);
    const u64 hh = hi >> 32, hl = hi & R64;
    u64 t0 = lo - hh;
    t0 -= R64 & msk(lt(lo, hh));
    const u64 t1 = hl * R64;
    const u64 r0 = t0 + t1;
    u64 r = r0 + (R64 & msk(cy3(t0, t1, r0)));
    r -= P & msk(1ull ^ lt(r, P));
    return r;
}
DV u64 fsqn(u64 a, int n) {  // n is a compile-time constant at every call
    for (int i = 0; i < n; i++) a = fm(a, a);
    return a;
}
// x^(p - 2), fixed 72-multiplication chain, 0 -> 0.
DV u64 finv(u64 x) {
    const u64 t2 = fm(fm(x, x), x);
    const u64 t3 = fm(fm(t2, t2), x);
    const u64 t6 = fm(fsqn(t3, 3), t3);
    const u64 t12 = fm(fsqn(t6, 6), t6);
    const u64 t24 = fm(fsqn(t12, 12), t12);
    const u64 t30 = fm(fsqn(t24, 6), t6);
    const u64 t31 = fm(fm(t30, t30), x);
    return fm(fm(fsqn(t31, 33), fm(t31, t31)), x);
}
// 1 unless b (b - 1) = 0 over GF(p) (b canonical).
DV u64 nbool(u64 b) { return nz(fm(b, fs(b, 1ull))); }
// Signed integer (|v| < 2^63) to its canonical word, and back (|v| < p/2).
DV u64 fe(i64 v) {
    const u64 ng = (u64)v >> 63;
    const u64 m = sel(ng, 0ull - (u64)v, (u64)v);
    return sel(ng, P - m, m);
}
DV i64 dec(u64 x) { return (i64)(x - (P & msk(lt(HALF, x)))); }
DV u64 canon_bad(u64 x) { return ge(x, P); }
// A column word as a canonical value (0 when the word is >= p).
DV u64 rdf(u64 raw, int mont) {
    const u64 x = sel(canon_bad(raw), 0ull, raw);
    return mont ? fm(x, RINV) : x;
}

DV u64 shx(u64 v, int m) {
    const u32 lo = __shfl_xor_sync(FULL, (u32)v, m), hi = __shfl_xor_sync(FULL, (u32)(v >> 32), m);
    return ((u64)hi << 32) | lo;
}
DV u64 wmax(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const u64 o = shx(v, m);
        v = sel(lt(v, o), o, v);
    }
    return v;
}
DV u64 wmin(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const u64 o = shx(v, m);
        v = sel(lt(o, v), o, v);
    }
    return v;
}
DV u64 wor(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v |= shx(v, m);
    return v;
}
DV u64 wadd(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += shx(v, m);
    return v;
}
DV u64 wfa(u64 v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fa(v, shx(v, m));
    return v;
}

// 1 atomic pair per block: the refused-unit count and the reason bits.
DV void block_flush(u32 cnt, u32 why, unsigned long long* n_bad, u32* or_bad, int has_or) {
    __shared__ u32 s_cnt[WPB], s_why[WPB];
    cnt = __reduce_add_sync(FULL, cnt);
    why = __reduce_or_sync(FULL, why);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (lane == 0) {
        s_cnt[wp] = cnt;
        s_why[wp] = why;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 c = 0, y = 0;
#pragma unroll
        for (int k = 0; k < WPB; ++k) {
            c += s_cnt[k];
            y |= s_why[k];
        }
        atomicAdd(n_bad, (unsigned long long)c);
        if (has_or) atomicOr(or_bad, y);
    }
}

// ---- OCP E4M3FN on integers

// Magnitude of the code u in [0, 0x7F] on the 2^-9 grid.
DV u64 e4m3_val(u64 u) {
    const u64 e = (u >> 3) & 15ull, m = u & 7ull, h = nz(e);
    return (m | (h << 3)) << ((e - h) & 63ull);
}
// The RNE fiber of a code on the 2^-10 grid at t_b = 1: M_lo, M_hi and the
// midpoint adjustments (1 at an interior midpoint next to an odd code).
DV void e4m3_fiber(u64 c, u64 adj_on, i64& lo, i64& hi, i64& la, i64& ha) {
    const u64 u = c & 0x7Full;
    const u64 g = e4m3_val(u), gm = e4m3_val((u - 1ull) & 0x7Full), gp = e4m3_val((u + 1ull) & 0x7Full);
    const u64 z = eqz(u), top = eq(u, 0x7Eull);
    const u64 plo = sel(z, ~0ull, g + gm);
    const u64 phi = sel(z, 1ull, sel(top, g + g, g + gp));
    const u64 s = (c >> 7) & 1ull;
    lo = (i64)sel(s, 0ull - phi, plo);
    hi = (i64)sel(s, 0ull - plo, phi);
    la = (i64)(u & adj_on & 1ull);  // 0x00 and 0x7E are even
    ha = la;
}
// RNE of mag 2^d onto the E4M3 grid (units 2^-9), d in [-31, 17]; *sat is 1
// above 448, where the result is held at 448.
DV u64 e4m3_round(u64 mag, i64 d, u64& sat) {
    const i64 top = (i64)bitlen(mag) - 1 + d;
    const i64 s = smax(smin(top, 18) - 3, 0);
    const i64 sh = s - d;  // [-17, 46]
    const u64 pos = slt(0, sh);
    const u64 shr = sel(pos, (u64)sh, 1ull) & 63ull;
    const u64 q = mag >> shr;
    const u64 rem = mag & ((1ull << shr) - 1ull);
    const u64 half = 1ull << (shr - 1ull);
    const u64 up = lt(half, rem) | (eq(rem, half) & q & 1ull);
    const u64 shl = sel(pos, 0ull, 0ull - (u64)sh) & 63ull;
    const u64 m = sel(pos, q + up, mag << shl);
    const u64 y = m << ((u64)s & 63ull);
    sat = slt(17, top) | lt(E4M3_TOP, y);
    return sel(sat, E4M3_TOP, y);
}
// Magnitude code of an exact E4M3 grid value y in [0, 229376].
DV u64 e4m3_encode(u64 y) {
    const u64 big = lt(7ull, y);
    const u64 ec = sel(big, bitlen(y) - 3ull, 0ull);
    const u64 sh = sel(big, ec - 1ull, 0ull) & 63ull;
    return (ec << 3) | ((y >> sh) - (big << 3));
}

// ---- Kernel arguments (secret pointers first: 1 taint signature per family)

struct CArgs {
    const u64* w;               // 0x210
    const int32_t* grid;        // 0x218
    u64* ecols;                 // 0x220
    u64* tcols;                 // 0x228
    u64* gcols;                 // 0x230
    int32_t* a_scaled;          // 0x238
    int32_t* e_floor;           // 0x240
    u32* tflags;                // 0x248
    u32* gflags;                // 0x250
    unsigned long long* n_bad;  // 0x258
    u32* or_bad;                // 0x260
    u64 estride, tstride, gstride;
    u64 lo_mask, top_mul;  // 2 limbs: ~0 and 2^24; 1 limb: 0 and 1
    u64 lim;               // input window: 2^B, or 2^48 + 2^30 at B = 48
    long long rows, n_t, n_g, n_el, b_k, ntg;
    long long es_i, es_x;  // input strides of contraction row i and index x
    int tsh, ksh, bksh, gtsh, nj, b_bits, limbs, has_as, has_ef, has_tf, has_gf, has_or;
    int c_llo, c_hlo, c_l1, c_ineg;  // 2-limb columns (a valid column at 1 limb)
};

struct DArgs {
    const u64* e;               // 0x210
    u64* p;                     // 0x218
    u64* cols;                  // 0x220
    u64* den;                   // 0x228
    u64* dinv;                  // 0x230
    u32* rflags;                // 0x238
    unsigned long long* n_bad;  // 0x240
    u32* or_bad;                // 0x248
    u64 stride;
    long long rows, cols_n, n;
    int csh, priv, e_bits, d_bits, d_top, has_rf, has_or;
};

struct MArgs {
    u64* p;  // 0x210
    u64 stride;
    long long n;
};

// ---- Cast pack

DV long long el_at(const CArgs& a, long long i, long long t, int u) {
    return i * a.es_i + ((t << a.tsh) + u) * a.es_x;
}

// An input word as (|w|, sign); a non-canonical or too wide word counts as 0.
DV void dec_w(u64 raw, int mont, u64 lim, u64& mag, u64& neg, u32& why) {
    const u64 bc = canon_bad(raw);
    const u64 x = rdf(raw, mont);
    const u64 ng = lt(HALF, x);
    const u64 m = sel(ng, P - x, x);
    const u64 bw = lt(lim, m);
    const u64 ok = 1ull ^ (bc | bw);
    mag = m & msk(ok);
    neg = ng & ok;
    why |= (u32)(bc * PK_CANON) | (u32)(bw * PK_WIDE);
}

DV i64 grid_at(const CArgs& a, long long ti, u64& bad) {
    const i64 g = (i64)__ldg(a.grid + ti);
    bad = slt(g, -GRID_LIM) | slt(GRID_LIM, g);
    return (i64)sel(bad, 0ull, (u64)g);
}

// Warp max of (|w| << 8 | 255 - u) over the tile: the first argmax. kl and nl
// are the lane's best key and its sign.
DV u64 tile_key(const CArgs& a, int mont, long long i, long long t, int lane, u64 lim, u64& kl, u64& nl, u32& why) {
    kl = 0;
    nl = 0;
    for (int j = 0; j < a.nj; ++j) {
        const int u = lane + (j << 5);
        u64 mag, neg;
        dec_w(__ldg(a.w + el_at(a, i, t, u)), mont, lim, mag, neg, why);
        const u64 k = (mag << 8) | (u64)(255 - u);
        const u64 up = lt(kl, k);
        kl = sel(up, k, kl);
        nl = sel(up, neg, nl);
    }
    return wmax(kl);
}

// Kernels with warp collectives run 1 warp (or thread) per unit in straight
// line code, so every shuffle sees a converged warp. A warp past the end
// repeats the last unit: it stores nothing and counts nothing.
DV long long warp_unit(long long n, u32& own) {
    const long long wi = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    own = (u32)(wi < n);
    return min_idx(wi, n - 1);
}

// Warp per tile: nz, v_b, sig, e_raw (in the e_b column until the group pass).
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_cast_scan_k(const __grid_constant__ CArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 lim = a.lim, ts = a.tstride;
    u32 own;
    const long long ti = warp_unit(a.n_t, own);
    const long long i = ti >> a.bksh, t = ti & (a.b_k - 1);
    u32 wy = 0;
    u64 kl, nl;
    const u64 key = tile_key(a, M, i, t, lane, lim, kl, nl, wy);
    const u64 amax = key >> 8;
    const u64 neg = wor(eq(kl, key) & nl);
    const u64 act = nz(amax);
    u64 gb;
    const i64 g = grid_at(a, ti, gb);
    const u64 b = bitlen(amax);
    const u64 up = lt(7ull << b, amax << 3);
    const i64 er = smin(smax((i64)b - 3 + (i64)up + g - 6, UE_MIN), UE_MAX);
    wy = (__reduce_or_sync(FULL, wy) | (u32)(gb * PK_GRID)) & (0u - own);
    if (lane == 0 && own) {
        a.tcols[TC_SIG * ts + ti] = neg;
        a.tcols[TC_VB * ts + ti] = sel(neg, P - amax, amax);
        a.tcols[TC_NZ * ts + ti] = act;
        a.tcols[TC_EB * ts + ti] = fe((i64)sel(act, (u64)er, 0ull));
    }
    block_flush(lane == 0 ? (u32)nz(wy) : 0u, wy, a.n_bad, a.or_bad, a.has_or);
}

// Warp per floor group: e_floor, row_nz, then every tile's e_b, tile_mul,
// at_floor, at_min126, delta_eff, ShiftPair, is_neg, row_max_oh, lb_en,
// abs_vb, fs, inv_vb and lower-bracket limbs. A lane past the group end
// repeats the last tile and stores nothing; a warp barrier puts every read of
// a pass before its stores. Lanes own tiles, so finv runs once per tile.
__global__ void __launch_bounds__(TPB) tv_b3_cast_group_k(const __grid_constant__ CArgs a) {
    const int lane = threadIdx.x & 31;
    const long long nw = (long long)gridDim.x * WPB;
    const u64 ts = a.tstride, gs = a.gstride;
    const i64 bb = a.b_bits;
    const u64 llim = a.limbs == 1 ? TWO24 : TWO48;
    u32 cnt = 0, why = 0;
    for (long long g = (long long)blockIdx.x * WPB + (threadIdx.x >> 5); g < a.n_g; g += nw) {
        const long long base = g << a.gtsh, last = a.ntg - 1;
        i64 em = E_NONE;
        for (long long t0 = 0; t0 < a.ntg; t0 += 32) {
            const long long ti = base + min_idx(t0 + lane, last);
            const u64 act = a.tcols[TC_NZ * ts + ti];
            const i64 er = dec(a.tcols[TC_EB * ts + ti]);
            em = smax(em, (i64)sel(act, (u64)er, (u64)E_NONE));
        }
        em = (i64)__reduce_max_sync(FULL, (int)em);
        const u64 has = slt(E_NONE, em);
        const i64 efl = (i64)sel(has, (u64)(em - FLOOR_W), 0ull);
        u64 first = ~0ull;
        for (long long t0 = 0; t0 < a.ntg; t0 += 32) {
            const long long ti = base + min_idx(t0 + lane, last);
            const u64 act = a.tcols[TC_NZ * ts + ti];
            const i64 er = dec(a.tcols[TC_EB * ts + ti]);
            const u64 c = act & eq((u64)er, (u64)em);
            first = sel(c & lt((u64)ti, first), (u64)ti, first);
        }
        first = wmin(first);
        u32 wy = 0, nb = 0;
        for (long long t0 = 0; t0 < a.ntg; t0 += 32) {
            const long long ti = base + min_idx(t0 + lane, last);
            const u64 act = a.tcols[TC_NZ * ts + ti];
            const i64 er = dec(a.tcols[TC_EB * ts + ti]);
            u64 gbad;
            const i64 gr = grid_at(a, ti, gbad);
            const i64 eb = (i64)sel(act, (u64)smax(er, efl), 0ull);
            const u64 slack = (u64)(eb - efl) & 7ull;
            const u64 atf = act & eq((u64)eb, (u64)efl);
            const u64 atm = act & eq((u64)eb, (u64)UE_MIN);
            const i64 key = eb - gr + 8;
            const u64 kbad = act & (slt(key, 0) | slt(bb, key));
            const i64 kc = smin(smax(key, 0), bb);
            const u64 sw = sel(act, p2((u64)smax(18 - kc, 0)), 0ull);
            const u64 tb = sel(act, p2((u64)smax(kc - 18, 0)), 0ull);
            const u64 deff = fe((i64)sel(act, (u64)key, (u64)KEY_SENT));
            const u64 ineg = act & slt(eb, gr);
            const u64 rmo = eq((u64)ti, first);
            const i64 vb = dec(a.tcols[TC_VB * ts + ti]);
            const u64 va = sel(slt(vb, 0), 0ull - (u64)vb, (u64)vb);
            const u64 gate = act & (1ull ^ atf) & (1ull ^ atm);
            const u64 ph = __umul64hi(va, sw), pl = va * sw;
            const u64 ovf = nz(ph | (pl >> 62));
            const i64 l = (i64)(pl & ((1ull << 62) - 1ull)) - (i64)(LOWER_K * tb) - 1;
            const u64 lbad = gate & (ovf | slt(l, 0) | ge((u64)l, llim));
            const u64 lv = sel(gate & (1ull ^ lbad), (u64)l, 0ull);
            const u64 inv = finv(va) & msk(act);
            __syncwarp(FULL);
            if (t0 + lane < a.ntg) {
                a.tcols[TC_EB * ts + ti] = fe(eb);
                a.tcols[TC_TMUL * ts + ti] = sel(act, p2(slack), 0ull);
                a.tcols[TC_ATF * ts + ti] = atf;
                a.tcols[TC_ATM * ts + ti] = atm;
                a.tcols[TC_SW * ts + ti] = sw;
                a.tcols[TC_TB * ts + ti] = tb;
                a.tcols[TC_RMO * ts + ti] = rmo;
                a.tcols[TC_DEFF * ts + ti] = deff;
                a.tcols[TC_LB_EN * ts + ti] = gate;
                a.tcols[TC_ABS_VB * ts + ti] = va;
                a.tcols[TC_FS * ts + ti] = sel(act, slack, 0ull);
                a.tcols[TC_INV_VB * ts + ti] = inv;
                if (a.limbs == 1) {
                    a.tcols[TC_L0 * ts + ti] = lv;
                } else {
                    a.tcols[TC_L0 * ts + ti] = lv & M24;
                    a.tcols[TC_L1 * ts + ti] = lv >> 24;
                    a.tcols[TC_INEG * ts + ti] = ineg;
                }
                nb += (u32)nz(kbad | lbad);
            }
            wy |= (u32)(kbad * PK_SHIFT) | (u32)(lbad * PK_LOWER);
        }
        if (lane == 0) {
            a.gcols[GC_EFLOOR * gs + g] = fe(efl);
            a.gcols[GC_ROWNZ * gs + g] = has;
            if (a.has_ef) a.e_floor[g] = (int32_t)efl;
        }
        cnt += nb;
        why |= wy;
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, a.has_or);
}

// Warp per tile: codes, the max one-hot, bracket limbs and A_scaled.
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_cast_elem_k(const __grid_constant__ CArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 lim = a.lim, ts = a.tstride, es = a.estride;
    const u64 llim = a.limbs == 1 ? TWO24 : TWO48;
    const int ltop = ec_ltop(a.limbs), htop = ec_htop(a.limbs);
    u32 own;
    const long long ti = warp_unit(a.n_t, own);
    const long long i = ti >> a.bksh, t = ti & (a.b_k - 1);
    u32 seen = 0;
    u64 kl, nl;
    const u64 key = tile_key(a, M, i, t, lane, lim, kl, nl, seen);
    const u64 arg = 255ull - (key & 255ull);
    const u64 act = a.tcols[TC_NZ * ts + ti];
    const i64 eb = dec(a.tcols[TC_EB * ts + ti]);
    const u64 sw = a.tcols[TC_SW * ts + ti], tb = a.tcols[TC_TB * ts + ti];
    const u64 tm = a.tcols[TC_TMUL * ts + ti];
    const u64 ineg = a.tcols[a.c_ineg * ts + ti] & a.lo_mask;
    u64 gbad;
    const i64 gr = grid_at(a, ti, gbad);
    const i64 d = 17 - smin(smax(eb - gr + 8, 0), (i64)a.b_bits);
    u32 wy = 0;
    if (own) {
        for (int j = 0; j < a.nj; ++j) {
            const int u = lane + (j << 5);
            const long long x = (ti << a.tsh) + u;
            u64 mag, neg;
            u32 dw = 0;
            dec_w(__ldg(a.w + el_at(a, i, t, u)), M, lim, mag, neg, dw);
            u64 sat;
            const u64 y = e4m3_round(mag, d, sat);
            const u64 code = sel(act, e4m3_encode(y) | ((neg & nz(y)) << 7), 0ull);
            const u64 oh = act & eq((u64)u, arg);
            i64 flo, fhi, fla, fha;
            e4m3_fiber(code, 1ull, flo, fhi, fla, fha);
            const u64 ph = __umul64hi(mag, sw), pl = mag * sw;
            const u64 ovf = nz(ph | (pl >> 62)), plm = pl & ((1ull << 62) - 1ull);
            const i64 ys = (i64)sel(neg, 0ull - plm, plm);
            const i64 l = ys - (flo * (i64)tb + fla);
            const i64 h = (fhi * (i64)tb - fha) - ys;
            const u64 lrep = fa(sel(neg, P - mag, mag), HALF23);
            const u64 bad = ovf | slt(l, 0) | slt(h, 0) | ge((u64)l, llim) | ge((u64)h, llim) |
                            (ineg & (ge(lrep, TWO24) | ge((u64)l, TWO24)));
            const u64 lv = sel(bad, 0ull, (u64)l), hv = sel(bad, 0ull, (u64)h);
            const u64 m0 = e4m3_val(code & 0x7Full);
            const i64 as = (i64)sel(code >> 7, 0ull - m0, m0) * (i64)tm;
            a.ecols[EC_CODE * es + x] = code;
            a.ecols[EC_OH * es + x] = oh;
            if (a.limbs == 1) {
                a.ecols[ltop * es + x] = lv;
                a.ecols[htop * es + x] = hv;
            } else {
                a.ecols[EC_LLO * es + x] = lv & M24;
                a.ecols[ltop * es + x] = sel(ineg, lrep, lv >> 24);
                a.ecols[EC_HLO * es + x] = hv & M24;
                a.ecols[htop * es + x] = hv >> 24;
            }
            if (a.has_as) a.a_scaled[x] = (int32_t)as;
            wy |= (u32)((sat & act) * PK_SAT) | (u32)(bad * PK_LIMB);
        }
    }
    wy = __reduce_or_sync(FULL, wy);
    block_flush(lane == 0 ? (u32)nz(wy) : 0u, wy, a.n_bad, a.or_bad, a.has_or);
}

// In-place canonical -> Montgomery of column blockIdx.y.
__global__ void __launch_bounds__(TPB) tv_b3_mont_k(const __grid_constant__ MArgs a) {
    u64* c = a.p + (u64)blockIdx.y * a.stride;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB)
        c[i] = fm(c[i], R64);
}

// ---- Cast check

// Warp per tile: every element and tile identity of 3.1 over GF(p), with the
// group's e_floor and row_nz. Writes the tile's flag word.
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_cast_chk_tile_k(const __grid_constant__ CArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 ts = a.tstride, es = a.estride, gs = a.gstride;
    const int ltop = ec_ltop(a.limbs), htop = ec_htop(a.limbs), mont = M;
    const u64 kmax = (u64)a.b_bits + 1ull, is2 = a.lo_mask & 1ull;
    u32 own;
    const long long ti = warp_unit(a.n_t, own);
    {
        const long long i = ti >> a.bksh, t = ti & (a.b_k - 1), g = ti >> a.gtsh;
        const u64 r_sig = __ldg(a.tcols + TC_SIG * ts + ti), r_vb = __ldg(a.tcols + TC_VB * ts + ti);
        const u64 r_tb = __ldg(a.tcols + TC_TB * ts + ti), r_sw = __ldg(a.tcols + TC_SW * ts + ti);
        const u64 r_eb = __ldg(a.tcols + TC_EB * ts + ti), r_nz = __ldg(a.tcols + TC_NZ * ts + ti);
        const u64 r_tm = __ldg(a.tcols + TC_TMUL * ts + ti), r_rmo = __ldg(a.tcols + TC_RMO * ts + ti);
        const u64 r_atf = __ldg(a.tcols + TC_ATF * ts + ti), r_atm = __ldg(a.tcols + TC_ATM * ts + ti);
        const u64 r_l0 = __ldg(a.tcols + TC_L0 * ts + ti), r_df = __ldg(a.tcols + TC_DEFF * ts + ti);
        const u64 r_l1 = __ldg(a.tcols + a.c_l1 * ts + ti) & a.lo_mask;
        const u64 r_ng = __ldg(a.tcols + a.c_ineg * ts + ti) & a.lo_mask;
        const u64 r_lbe = __ldg(a.tcols + TC_LB_EN * ts + ti), r_abv = __ldg(a.tcols + TC_ABS_VB * ts + ti);
        const u64 r_fs = __ldg(a.tcols + TC_FS * ts + ti), r_inv = __ldg(a.tcols + TC_INV_VB * ts + ti);
        const u64 r_efl = __ldg(a.gcols + GC_EFLOOR * gs + g), r_rnz = __ldg(a.gcols + GC_ROWNZ * gs + g);
        const u64 tcan = canon_bad(r_sig) | canon_bad(r_vb) | canon_bad(r_tb) | canon_bad(r_sw) | canon_bad(r_eb) |
                         canon_bad(r_nz) | canon_bad(r_tm) | canon_bad(r_rmo) | canon_bad(r_atf) | canon_bad(r_atm) |
                         canon_bad(r_l0) | canon_bad(r_df) | canon_bad(r_l1) | canon_bad(r_ng) | canon_bad(r_lbe) |
                         canon_bad(r_abv) | canon_bad(r_fs) | canon_bad(r_inv) | canon_bad(r_efl) | canon_bad(r_rnz);
        const u64 sig = rdf(r_sig, mont), vb = rdf(r_vb, mont), tb = rdf(r_tb, mont), sw = rdf(r_sw, mont);
        const u64 eb = rdf(r_eb, mont), nzv = rdf(r_nz, mont), tm = rdf(r_tm, mont), rmo = rdf(r_rmo, mont);
        const u64 atf = rdf(r_atf, mont), atm = rdf(r_atm, mont), l0 = rdf(r_l0, mont), l1 = rdf(r_l1, mont);
        const u64 deff = rdf(r_df, mont), ineg = rdf(r_ng, mont);
        const u64 lbe = rdf(r_lbe, mont), abv = rdf(r_abv, mont), fsl = rdf(r_fs, mont), inv = rdf(r_inv, mont);
        const u64 efl = rdf(r_efl, mont), rnz = rdf(r_rnz, mont);
        const i64 gr = (i64)__ldg(a.grid + ti);
        const u64 act = eq(nzv, 1ull), ina = eqz(nzv);

        // every boolean column: b (b - 1) = 0 over GF(p); is_neg reads 0 at 1 limb
#if TV_BWD_CAST_B3_MUTANT == 15
        const u64 bbool = nbool(nzv) | nbool(atf) | nbool(atm) | nbool(ineg);  // mutant: drops sig
#else
        const u64 bbool = nbool(nzv) | nbool(sig) | nbool(atf) | nbool(atm) | nbool(ineg);
#endif
        const u64 brmo = nbool(rmo) | nz(fm(rmo, fs(1ull, nzv)));
        const u64 eb126 = fa(eb, 126ull);
        const u64 brange = ge(eb126, 253ull) | nz(fm(atm, eb126));
        const u64 slack = fs(eb, efl);
#if TV_BWD_CAST_B3_MUTANT == 14
        const u64 key8 = slack;  // mutant: power table keyed on e_b - e_floor (v2.5)
#else
        const u64 key8 = fsl;
#endif
#if TV_BWD_CAST_B3_MUTANT == 16
        const u64 bfs = 0ull;  // mutant: drops fs - nz (e_b - e_floor) = 0
#else
        const u64 bfs = nz(fs(fsl, fm(nzv, slack)));
#endif
        const u64 bfloor = nz(fm(atf, key8));
        // power table: (0, 0, 0) and (f, 1, 2^f) for f in [0, 6]
        const u64 pw0 = eqz(nzv | key8 | tm);
        const u64 pw1 = act & lt(key8, (u64)POW_FS_MAX + 1ull) & eq(tm, p2(key8));
        const u64 btm = 1ull ^ (pw0 | pw1);
        // ShiftPair rows: keys 0..B and the sentinel 63 -> (0, 0, 0)
        const u64 key = fs(fa(eb, 8ull), fe(gr));
        const u64 is63 = eq(deff, (u64)KEY_SENT), kin = lt(deff, kmax);
        const u64 kc = sel(kin, deff, 0ull), live = msk(1ull ^ is63);
        const u64 wsw = p2(sel(lt(kc, 18ull), 18ull - kc, 0ull)) & live;
        const u64 wtb = p2(sel(lt(18ull, kc), kc - 18ull, 0ull)) & live;
        const u64 wng = lt(kc, 8ull) & is2 & live;
#if TV_BWD_CAST_B3_MUTANT == 8
        const u64 btab = 0ull;  // mutant: drops the ShiftPair table
#else
        const u64 btab = (1ull ^ (kin | is63)) | ne(sw, wsw) | ne(tb, wtb) | ne(ineg, wng);
#endif
#if TV_BWD_CAST_B3_MUTANT == 10
        const u64 bsent = 0ull;  // mutant: drops (1 - nz) (delta_eff - 63) = 0
#else
        const u64 bsent = ina & (1ull ^ is63);
#endif
        // an active tile is keyed by delta + 8 and never by the sentinel
        const u64 bshift = btab | bsent | (act & (ne(deff, key) | is63));
        // lower bracket on the committed lb_en and abs_vb (degree <= 3)
        const u64 gate = fm(fm(fs(1ull, atf), fs(1ull, atm)), nzv);
#if TV_BWD_CAST_B3_MUTANT == 17
        const u64 blbe = 0ull;  // mutant: drops lb_en - (1 - at_floor) (1 - at_min126) nz = 0
#else
        const u64 blbe = ne(lbe, gate);
#endif
        const u64 blbdef = blbe | ne(abv, fm(fs(1ull, fa(sig, sig)), vb));
        const u64 expr = fs(fs(fs(fm(sw, abv), fm(LOWER_K, tb)), 1ull), fa(l0, fm(TWO24, l1)));
        const u64 blower = nz(fm(lbe, expr)) | ge(l0, TWO24) | ge(l1, TWO24);
        // active-tile non-zero witness, keyed on the tile's nz (never row_nz)
#if TV_BWD_CAST_B3_MUTANT == 12
        const u64 binv = nz(fm(fs(1ull, nzv), inv));  // mutant: drops abs_vb inv_vb - nz = 0
#elif TV_BWD_CAST_B3_MUTANT == 13
        const u64 binv = ne(fm(abv, inv), rnz) | nz(fm(fs(1ull, rnz), inv));  // mutant: keyed on row_nz
#else
        const u64 binv = ne(fm(abv, inv), nzv) | nz(fm(fs(1ull, nzv), inv));
#endif
        const u64 bzero = ina & nz(eb | tm | vb | sig | atf | atm | l0 | l1 | rmo);
#if TV_BWD_CAST_B3_MUTANT == 2
        const u64 batt = 0ull;  // mutant: drops row_max_oh (fs - 6) = 0
#else
        const u64 batt = nz(fm(rmo, fs(key8, 6ull)));
#endif
        const u64 brnz = nz(fm(fs(1ull, rnz), nzv));
        u32 f = (u32)(tcan * CF_CANON) | (u32)(bbool * CF_BOOL) | (u32)(brmo * CF_RMO_BOOL) |
                (u32)(brange * CF_RANGE) | (u32)(bfloor * CF_FLOOR) | (u32)(btm * CF_TILEMUL) |
                (u32)(bshift * CF_SHIFT) | (u32)(blower * CF_LOWER) | (u32)(bzero * CF_INACTIVE) |
                (u32)(batt * CF_RMO_ATT) | (u32)(brnz * CF_ROWNZ) | (u32)(binv * CF_INV_VB) |
                (u32)(bfs * CF_FS) | (u32)(blbdef * CF_LB_DEF);

        u64 soh = 0, ssel = 0;
        for (int j = 0; j < a.nj; ++j) {
            const int u = lane + (j << 5);
            const long long x = (ti << a.tsh) + u;
            const u64 r_w = __ldg(a.w + el_at(a, i, t, u));
            const u64 r_c = __ldg(a.ecols + EC_CODE * es + x), r_oh = __ldg(a.ecols + EC_OH * es + x);
            const u64 r_lt = __ldg(a.ecols + ltop * es + x), r_ht = __ldg(a.ecols + htop * es + x);
            const u64 r_ll = __ldg(a.ecols + a.c_llo * es + x) & a.lo_mask;
            const u64 r_hl = __ldg(a.ecols + a.c_hlo * es + x) & a.lo_mask;
            const u64 ecan = canon_bad(r_w) | canon_bad(r_c) | canon_bad(r_oh) | canon_bad(r_lt) | canon_bad(r_ht) |
                             canon_bad(r_ll) | canon_bad(r_hl);
            const u64 wf = rdf(r_w, mont), cv = rdf(r_c, mont), ohv = rdf(r_oh, mont);
            const u64 ltv = rdf(r_lt, mont), htv = rdf(r_ht, mont), llv = rdf(r_ll, mont), hlv = rdf(r_hl, mont);
            const u64 cok = lt(cv, 256ull) & ne(cv & 0x7Full, 0x7Full) & ne(cv, 0x80ull);
#if TV_BWD_CAST_B3_MUTANT == 11
            const u64 bdom = 0ull;  // mutant: drops the input window
#else
            const u64 bdom = lt(a.lim, sel(lt(HALF, wf), P - wf, wf));
#endif
            i64 flo, fhi, fla, fha;
            e4m3_fiber(cv & 0xFFull, 1ull, flo, fhi, fla, fha);
            const u64 lo_f = fa(fm(fe(flo), tb), fe(fla)), hi_f = fs(fm(fe(fhi), tb), fe(fha));
            const u64 y = fm(sw, wf);
            const u64 lval = fs(y, lo_f), hval = fs(hi_f, y);
            // collapsed degree-3 gate: l_top leaves the l sum at is_neg = 1
            const u64 lw = fa(llv, fm(fm(fs(1ull, ineg), a.top_mul), ltv)), hw = fa(hlv, fm(a.top_mul, htv));
#if TV_BWD_CAST_B3_MUTANT == 1
            // mutant: also takes limbs that omit m_lo_adj and m_hi_adj
            const u64 bid = (ne(lw, lval) & ne(lw, fa(lval, (u64)fla))) | (ne(hw, hval) & ne(hw, fa(hval, (u64)fha)));
#else
            const u64 bid = ne(lw, lval) | ne(hw, hval);
#endif
#if TV_BWD_CAST_B3_MUTANT == 9
            const u64 brep = 0ull;  // mutant: drops is_neg (l_top - w - 2^23) = 0
#else
            const u64 brep = nz(fm(ineg, fs(ltv, fa(wf, HALF23))));
#endif
            const u64 bfin = bid | brep | ge(ltv, TWO24) | ge(htv, TWO24) | ge(llv, TWO24) | ge(hlv, TWO24);
#if TV_BWD_CAST_B3_MUTANT == 7
            const u64 bina = ina & nz(cv | ohv);  // mutant: drops w = 0 on inactive tiles
#else
            const u64 bina = ina & nz(wf | cv | ohv);
#endif
            f |= (u32)(ecan * CF_CANON) | (u32)((1ull ^ cok) * CF_CODE) | (u32)(bfin * CF_FINAL) |
                 (u32)(nbool(ohv) * CF_MAXSEL) | (u32)(bina * CF_INACTIVE) | (u32)(bdom * CF_WDOM);
            soh = fa(soh, ohv);
            ssel = fa(ssel, fm(ohv, wf));
        }
        f = __reduce_or_sync(FULL, f);
        soh = wfa(soh);
        ssel = wfa(ssel);
        f |= (u32)((ne(soh, nzv) | ne(ssel, vb)) * CF_MAXSEL);
        if (lane == 0 && a.has_tf && own) a.tflags[ti] = f;
        f &= 0u - own;
        block_flush(lane == 0 ? (u32)nz(f) : 0u, f, a.n_bad, a.or_bad, a.has_or);
    }
}

// Warp per group: row_nz bool, (1 - row_nz) e_floor = 0, sum rmo = row_nz.
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_cast_chk_group_k(const __grid_constant__ CArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 ts = a.tstride, gs = a.gstride;
    u32 own;
    const long long g = warp_unit(a.n_g, own);
    const long long base = g << a.gtsh, last = a.ntg - 1;
    const u64 r_efl = __ldg(a.gcols + GC_EFLOOR * gs + g), r_rnz = __ldg(a.gcols + GC_ROWNZ * gs + g);
    const u64 efl = rdf(r_efl, M), rnz = rdf(r_rnz, M);
    u64 sum = 0;
    for (long long t0 = 0; t0 < a.ntg; t0 += 32) {
        const long long ti = base + min_idx(t0 + lane, last);
        const u64 v = rdf(__ldg(a.tcols + TC_RMO * ts + ti), M);
        sum = fa(sum, v & msk((u64)(t0 + lane < a.ntg)));
    }
    sum = wfa(sum);
    const u64 bcan = canon_bad(r_efl) | canon_bad(r_rnz);
    const u64 brnz = nbool(rnz) | nz(fm(fs(1ull, rnz), efl));
    u32 f = (u32)(bcan * CF_CANON) | (u32)(brnz * CF_ROWNZ) | (u32)(ne(sum, rnz) * CF_RMO_SUM);
    if (lane == 0 && a.has_gf && own) a.gflags[g] = f;
    f &= 0u - own;
    block_flush(lane == 0 ? (u32)nz(f) : 0u, f, a.n_bad, a.or_bad, a.has_or);
}

// ---- Division pack and check

// Warp per row: D = sum e (exact), the denominator word and D^-1.
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_div_row_k(const __grid_constant__ DArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 elim = 1ull << a.e_bits, dlim = 1ull << a.d_bits;
    u32 own;
    const long long row = warp_unit(a.rows, own);
    u64 s = 0;
    u32 wy = 0;
    for (long long c0 = 0; c0 < a.cols_n; c0 += 32) {
        const u64 raw = __ldg(a.e + (row << a.csh) + c0 + lane);
        const u64 bc = canon_bad(raw), ev = rdf(raw, M);
        const u64 bd = lt(elim, ev);
        s += ev & msk(1ull ^ bd);
        wy |= (u32)(bc * PK_CANON) | (u32)(bd * PK_DOMAIN);
    }
    const u64 d = wadd(s);
    wy = __reduce_or_sync(FULL, wy) | (u32)(eqz(d) * PK_DENOM) | (u32)(lt(dlim, d) * PK_DOMAIN);
    if (lane == 0 && own) {
        a.den[row] = d;
        if (a.priv) a.dinv[row] = finv(d);
    }
    wy &= 0u - own;
    block_flush(lane == 0 ? (u32)nz(wy) : 0u, wy, a.n_bad, a.or_bad, a.has_or);
}

// Thread per element: p by 25-step restoring division (p <= 2^24 as e <= D).
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_div_elem_k(const __grid_constant__ DArgs a) {
    const long long nt = (long long)gridDim.x * TPB;
    const long long npad = (a.n + 31) & ~31ll;
    const u64 elim = 1ull << a.e_bits, st = a.stride;
    const int slo = dc_slo(a.priv), pone = dc_pone(a.priv);
    u32 cnt = 0, why = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < npad; i += nt) {
        const bool in = i < a.n;
        const long long ii = in ? i : a.n - 1;
        const u64 e0 = rdf(__ldg(a.e + ii), M);
        const u64 ev = e0 & msk(lt(e0, elim + 1ull));
        const u64 d = a.den[ii >> a.csh];
        const u64 dd = d << 1;
        u64 rem = (ev << 25) + d, q = 0;
#pragma unroll
        for (int b = 24; b >= 0; --b) {
            const u64 tt = dd << b;
            const u64 g1 = ge(rem, tt);
            rem -= tt & msk(g1);
            q |= g1 << b;
        }
        const u64 sv = dd - 1ull - rem;
        if (in) {
            a.p[i] = q;
            a.cols[DC_RLO * st + i] = rem & M24;
            if (a.priv) a.cols[DC_RHI * st + i] = (rem >> 24) & ((1ull << 40) - 1ull);
            a.cols[slo * st + i] = sv & M24;
            a.cols[pone * st + i] = eq(q, TWO24);
        }
        const u32 wy = in ? (u32)(lt(TWO24, q) * PK_DOMAIN) : 0u;
        cnt += (u32)nz(wy);
        why |= wy;
    }
    block_flush(cnt, why, a.n_bad, a.or_bad, a.has_or);
}

// Warp per row: D D^-1 = 1 (private D) or D >= 1 (public D), D <= 2^d_bits,
// and D = sum of the row. Stores the row flag word (the element pass ORs in).
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_div_chk_row_k(const __grid_constant__ DArgs a) {
    const int lane = threadIdx.x & 31;
    const u64 dlim = 1ull << a.d_bits;
    u32 own;
    const long long row = warp_unit(a.rows, own);
    u64 s = 0;
    for (long long c0 = 0; c0 < a.cols_n; c0 += 32) s = fa(s, rdf(__ldg(a.e + (row << a.csh) + c0 + lane), M));
    s = wfa(s);
    const u64 r_d = __ldg(a.den + row);
    const u64 r_i = a.priv ? __ldg(a.dinv + row) : 0ull;
    const u64 d = rdf(r_d, M), di = rdf(r_i, M);
#if TV_BWD_CAST_B3_MUTANT == 6
    const u64 bden = 0ull;  // mutant: drops D != 0 (with the s range below)
#else
    const u64 bden = a.priv ? ne(fm(d, di), 1ull) : eqz(d);
#endif
    u32 f = (u32)((canon_bad(r_d) | canon_bad(r_i)) * DF_CANON) | (u32)(bden * DF_DENOM) |
            (u32)(lt(dlim, d) * DF_DOMAIN) | (u32)(ne(s, d) * DF_DSUM);
    if (lane == 0 && a.has_rf && own) a.rflags[row] = f;
    f &= 0u - own;
    block_flush(lane == 0 ? (u32)nz(f) : 0u, f, a.n_bad, a.or_bad, a.has_or);
}

// Thread per element: p_one, p - p_one, r_val and s_val limbs over GF(p). A
// warp lies in 1 row (cols is a power of 2 >= 32), so 1 OR per warp.
template <int M>
__global__ void __launch_bounds__(TPB) tv_b3_div_chk_elem_k(const __grid_constant__ DArgs a) {
    const u64 elim1 = (1ull << a.e_bits) + 1ull, tlim = 1ull << a.d_top, st = a.stride;
    const int slo = dc_slo(a.priv), pone = dc_pone(a.priv), mont = M;
    const long long gid = (long long)blockIdx.x * TPB + threadIdx.x;
    const u32 in = (u32)(gid < a.n);
    const long long ii = min_idx(gid, a.n - 1);
    {
        const long long row = ii >> a.csh;
        const u64 r_e = __ldg(a.e + ii), r_p = __ldg(a.p + ii), r_d = __ldg(a.den + row);
        const u64 r_rl = __ldg(a.cols + DC_RLO * st + ii), r_sl = __ldg(a.cols + slo * st + ii);
        const u64 r_po = __ldg(a.cols + pone * st + ii);
        const u64 r_rh = a.priv ? __ldg(a.cols + DC_RHI * st + ii) : 0ull;
        const u64 bcan = canon_bad(r_e) | canon_bad(r_p) | canon_bad(r_d) | canon_bad(r_rl) | canon_bad(r_sl) |
                         canon_bad(r_po) | canon_bad(r_rh);
        const u64 ev = rdf(r_e, mont), pv = rdf(r_p, mont), d = rdf(r_d, mont);
        const u64 rl = rdf(r_rl, mont), sl = rdf(r_sl, mont), po = rdf(r_po, mont), rh = rdf(r_rh, mont);
#if TV_BWD_CAST_B3_MUTANT == 3
        const u64 bq = 0ull;  // mutant: drops p - p_one in [0, 2^24)
#else
        const u64 bq = ge(fs(pv, po), TWO24);
#endif
        const u64 rv = fs(fa(fm(1ull << 25, ev), d), fm(fm(2ull, pv), d));
        u64 br;
        if (a.priv) {
#if TV_BWD_CAST_B3_MUTANT == 4
            br = ne(fa(rl, fm(TWO24, rh)), rv);  // mutant: drops the r ranges
#else
            br = ne(fa(rl, fm(TWO24, rh)), rv) | ge(rl, TWO24) | ge(rh, tlim);
#endif
        } else {
#if TV_BWD_CAST_B3_MUTANT == 4
            br = 0ull;
#else
            br = ge(rl, TWO24) | ge(fm(fs(rv, rl), INV2_24), tlim);
#endif
        }
        const u64 sv = fs(fs(fa(d, d), 1ull), rv);
#if TV_BWD_CAST_B3_MUTANT == 5 || TV_BWD_CAST_B3_MUTANT == 6
        const u64 bs = 0ull;  // mutant: drops the s ranges
#else
        const u64 bs = ge(sl, TWO24) | ge(fm(fs(sv, sl), INV2_24), tlim);
#endif
        u32 f = (u32)(bcan * DF_CANON) | (u32)(ge(po, 2ull) * DF_PONE) | (u32)(bq * DF_QRANGE) |
                (u32)(br * DF_RRANGE) | (u32)(bs * DF_SRANGE) | (u32)(ge(ev, elim1) * DF_DOMAIN);
        f &= 0u - in;
        const u32 wf = __reduce_or_sync(FULL, f);
        if (a.has_rf && (threadIdx.x & 31) == 0 && in) atomicOr(a.rflags + row, wf);
        block_flush((u32)nz(f), f, a.n_bad, a.or_bad, a.has_or);
    }
}

// ---- Host side (public shapes only)

typedef unsigned __int128 u128;
struct Span {
    u128 p, len;
};
inline Span span(const void* p, u128 len) { return Span{(u128)(uintptr_t)p, p != nullptr ? len : 0}; }
inline Span soa(const void* p, uint64_t stride, long long n, int ncols, int width) {
    return span(p, ((u128)(ncols - 1) * stride + (u128)n) * (u128)width);
}
inline bool overlap(const Span& a, const Span& b) {
    return a.len != 0 && b.len != 0 && a.p < b.p + b.len && b.p < a.p + a.len;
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
inline bool pow2ll(long long x) { return x > 0 && (x & (x - 1)) == 0; }
inline int lg2(long long x) {
    int r = 0;
    while ((1ll << r) < x) ++r;
    return r;
}
inline bool stride_ok(uint64_t s, long long n) { return s >= (uint64_t)n && s <= MAX_STRIDE; }
inline unsigned blocks_for(long long units, int per_block) {
    const long long b = (units + per_block - 1) / per_block;
    return (unsigned)(b < 1 ? 1 : (b < MAX_GRID ? b : MAX_GRID));
}
// Grid of a straight-line kernel: every unit gets its own warp or thread.
inline unsigned cover(long long units, int per_block) { return (unsigned)((units + per_block - 1) / per_block); }
// 0, or the pending CUDA error (not cleared).
inline int launched() {
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? 0 : (int)e;
}

struct CGeo {
    long long rows, k, b_k, n_t, n_g, n_el, ntg;
    int tsh, ksh, bksh, gtsh, nj, limbs, ne, nt;
};
inline int cast_geo(const TvB3CastShape& s, CGeo& g) {
    if (s.tile != 64 && s.tile != 128) return -2;
    if (s.wgrad != 0 && s.wgrad != 1) return -2;
    if (s.b_bits < 1 || s.b_bits > 48) return -2;
    if (s.rows <= 0 || !pow2ll(s.k) || s.k < s.tile) return -2;
    if (s.group_rows <= 0 || !pow2ll(s.group_rows) || s.rows % s.group_rows != 0) return -2;
    if (s.rows > MAX_EL / s.k) return -2;
    g.rows = s.rows;
    g.k = s.k;
    g.tsh = lg2(s.tile);
    g.ksh = lg2(s.k);
    g.bksh = g.ksh - g.tsh;
    g.b_k = 1ll << g.bksh;
    g.n_t = s.rows << g.bksh;
    g.n_el = s.rows << g.ksh;
    g.n_g = s.rows / s.group_rows;
    g.gtsh = lg2(s.group_rows) + g.bksh;
    g.ntg = 1ll << g.gtsh;
    g.nj = s.tile >> 5;
    g.limbs = s.b_bits <= 24 ? 1 : 2;
    g.ne = 2 + 2 * g.limbs;
    g.nt = g.limbs == 1 ? NTC1 : NTC2;
    return 0;
}

inline CArgs cast_args(const CGeo& g, const TvB3CastShape& s) {
    CArgs a{};
    a.rows = g.rows;
    a.n_t = g.n_t;
    a.n_g = g.n_g;
    a.n_el = g.n_el;
    a.b_k = g.b_k;
    a.ntg = g.ntg;
    a.tsh = g.tsh;
    a.ksh = g.ksh;
    a.bksh = g.bksh;
    a.gtsh = g.gtsh;
    a.nj = g.nj;
    a.b_bits = s.b_bits;
    a.limbs = g.limbs;
    a.es_i = s.wgrad ? 1 : g.k;
    a.es_x = s.wgrad ? g.rows : 1;
    a.lo_mask = g.limbs == 2 ? ~0ull : 0ull;
    a.top_mul = g.limbs == 2 ? TWO24 : 1ull;
    a.lim = s.b_bits == 48 ? LIM48 : 1ull << s.b_bits;
    a.c_llo = g.limbs == 2 ? EC_LLO : EC_CODE;
    a.c_hlo = g.limbs == 2 ? EC_HLO : EC_CODE;
    a.c_l1 = g.limbs == 2 ? TC_L1 : TC_L0;
    a.c_ineg = g.limbs == 2 ? TC_INEG : TC_SIG;
    return a;
}

struct DGeo {
    long long rows, cols, n;
    int csh, ncols;
};
inline int div_geo(const TvB3DivShape& s, DGeo& g) {
    if (s.rows <= 0 || s.cols < 32 || !pow2ll(s.cols) || s.rows > MAX_EL / s.cols) return -2;
    if (s.priv_den != 0 && s.priv_den != 1) return -2;
    if (s.e_bits < 0 || s.e_bits > 32 || s.d_bits < 1 || s.d_bits > 32 || s.d_top < 1 || s.d_top > 16) return -2;
    if (s.d_bits + 1 > 24 + s.d_top) return -2;
    g.rows = s.rows;
    g.cols = s.cols;
    g.n = s.rows * s.cols;
    g.csh = lg2(s.cols);
    g.ncols = s.priv_den ? 4 : 3;
    return 0;
}
inline DArgs div_args(const DGeo& g, const TvB3DivShape& s) {
    DArgs a{};
    a.rows = g.rows;
    a.cols_n = g.cols;
    a.n = g.n;
    a.csh = g.csh;
    a.priv = s.priv_den;
    a.e_bits = s.e_bits;
    a.d_bits = s.d_bits;
    a.d_top = s.d_top;
    return a;
}

inline int mont_cols(u64* p, uint64_t stride, long long n, int ncols, cudaStream_t st) {
    MArgs m{p, stride, n};
    tv_b3_mont_k<<<dim3(blocks_for(n, TPB), (unsigned)ncols), TPB, 0, st>>>(m);
    return launched();
}

}  // namespace tv_b3

extern "C" {

// Pack 1 cast site: element, tile and group columns (strides >= their counts),
// optional int32 A_scaled (per element) and e_floor (per group). Adds 1 to
// *d_n_bad per refused tile of each pass (a word >= p or above the window
// 2^B, 2^48 + 2^30 at B = 48, a grid outside [-2^20, 2^20], delta outside
// [-8, B - 8], a code above 448, a limb out of range) and the reasons to
// *d_or_bad (nullable). Tile columns: 16 at B <= 24, 18 at B > 24.
int zkml_tv_b3_cast_k17_pack_dev(const uint64_t* d_w, const int32_t* d_grid, uint64_t* d_ecols, uint64_t estride,
                                 uint64_t* d_tcols, uint64_t tstride, uint64_t* d_gcols, uint64_t gstride,
                                 int32_t* d_a_scaled, int32_t* d_e_floor, unsigned long long* d_n_bad,
                                 uint32_t* d_or_bad, TvB3CastShape shape, int mont, cudaStream_t stream) {
    using namespace tv_b3;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_w || !d_grid || !d_ecols || !d_tcols || !d_gcols || !d_n_bad) return -1;
    CGeo g;
    if (cast_geo(shape, g) != 0 || (mont != 0 && mont != 1)) return -2;
    if (!stride_ok(estride, g.n_el) || !stride_ok(tstride, g.n_t) || !stride_ok(gstride, g.n_g)) return -2;
    const Span out[7] = {soa(d_ecols, estride, g.n_el, g.ne, 8),    soa(d_tcols, tstride, g.n_t, g.nt, 8),
                         soa(d_gcols, gstride, g.n_g, NGC, 8),      span(d_a_scaled, (u128)g.n_el * 4),
                         span(d_e_floor, (u128)g.n_g * 4),          span(d_n_bad, 8),
                         span(d_or_bad, 4)};
    const Span in[2] = {span(d_w, (u128)g.n_el * 8), span(d_grid, (u128)g.n_t * 4)};
    if (!apart(out, in)) return -2;
    CArgs a = cast_args(g, shape);
    a.w = d_w;
    a.grid = d_grid;
    a.ecols = d_ecols;
    a.tcols = d_tcols;
    a.gcols = d_gcols;
    a.a_scaled = d_a_scaled;
    a.e_floor = d_e_floor;
    a.n_bad = d_n_bad;
    a.or_bad = d_or_bad;
    a.estride = estride;
    a.tstride = tstride;
    a.gstride = gstride;
    a.has_as = d_a_scaled != nullptr;
    a.has_ef = d_e_floor != nullptr;
    a.has_or = d_or_bad != nullptr;
    if (mont)
        tv_b3_cast_scan_k<1><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_cast_scan_k<0><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3_cast_group_k<<<blocks_for(g.n_g, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont)
        tv_b3_cast_elem_k<1><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_cast_elem_k<0><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont) {
        if (const int rc = mont_cols(d_ecols, estride, g.n_el, g.ne, stream)) return rc;
        if (const int rc = mont_cols(d_tcols, tstride, g.n_t, g.nt, stream)) return rc;
        if (const int rc = mont_cols(d_gcols, gstride, g.n_g, NGC, stream)) return rc;
    }
    return 0;
}

// Check 1 cast site on its committed columns and inputs. Optional flag words
// per tile (d_tile_flags) and per group (d_group_flags); adds 1 to *d_n_bad
// per flagged tile and group, the flags to *d_or_bad (nullable).
int zkml_tv_b3_cast_k17_check_dev(const uint64_t* d_w, const int32_t* d_grid, const uint64_t* d_ecols,
                                  uint64_t estride, const uint64_t* d_tcols, uint64_t tstride,
                                  const uint64_t* d_gcols, uint64_t gstride, uint32_t* d_tile_flags,
                                  uint32_t* d_group_flags, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                                  TvB3CastShape shape, int mont, cudaStream_t stream) {
    using namespace tv_b3;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_w || !d_grid || !d_ecols || !d_tcols || !d_gcols || !d_n_bad) return -1;
    CGeo g;
    if (cast_geo(shape, g) != 0 || (mont != 0 && mont != 1)) return -2;
    if (!stride_ok(estride, g.n_el) || !stride_ok(tstride, g.n_t) || !stride_ok(gstride, g.n_g)) return -2;
    const Span out[4] = {span(d_tile_flags, (u128)g.n_t * 4), span(d_group_flags, (u128)g.n_g * 4),
                         span(d_n_bad, 8), span(d_or_bad, 4)};
    const Span in[5] = {span(d_w, (u128)g.n_el * 8), span(d_grid, (u128)g.n_t * 4),
                        soa(d_ecols, estride, g.n_el, g.ne, 8), soa(d_tcols, tstride, g.n_t, g.nt, 8),
                        soa(d_gcols, gstride, g.n_g, NGC, 8)};
    if (!apart(out, in)) return -2;
    CArgs a = cast_args(g, shape);
    a.w = d_w;
    a.grid = d_grid;
    a.ecols = const_cast<uint64_t*>(d_ecols);
    a.tcols = const_cast<uint64_t*>(d_tcols);
    a.gcols = const_cast<uint64_t*>(d_gcols);
    a.tflags = d_tile_flags;
    a.gflags = d_group_flags;
    a.n_bad = d_n_bad;
    a.or_bad = d_or_bad;
    a.estride = estride;
    a.tstride = tstride;
    a.gstride = gstride;
    a.has_tf = d_tile_flags != nullptr;
    a.has_gf = d_group_flags != nullptr;
    a.has_or = d_or_bad != nullptr;
    if (mont)
        tv_b3_cast_chk_tile_k<1><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_cast_chk_tile_k<0><<<cover(g.n_t, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont)
        tv_b3_cast_chk_group_k<1><<<cover(g.n_g, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_cast_chk_group_k<0><<<cover(g.n_g, WPB), TPB, 0, stream>>>(a);
    return launched();
}

// Pack 1 division site: p per element, the columns (stride >= rows * cols),
// D per row (d_den) and, for a private D, D^-1 per row (d_dinv, required).
// Adds 1 to *d_n_bad per refused row (e >= p or above 2^e_bits, D = 0, D above
// 2^d_bits) and per element with p above 2^24.
int zkml_tv_b3_div24_pack_dev(const uint64_t* d_e, uint64_t* d_p, uint64_t* d_cols, uint64_t stride,
                              uint64_t* d_den, uint64_t* d_dinv, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                              TvB3DivShape shape, int mont, cudaStream_t stream) {
    using namespace tv_b3;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_e || !d_p || !d_cols || !d_den || !d_n_bad || (shape.priv_den == 1 && !d_dinv)) return -1;
    DGeo g;
    if (div_geo(shape, g) != 0 || (mont != 0 && mont != 1) || !stride_ok(stride, g.n)) return -2;
    u64* dinv = shape.priv_den ? d_dinv : nullptr;
    const Span out[6] = {span(d_p, (u128)g.n * 8),     soa(d_cols, stride, g.n, g.ncols, 8),
                         span(d_den, (u128)g.rows * 8), span(dinv, (u128)g.rows * 8),
                         span(d_n_bad, 8),              span(d_or_bad, 4)};
    const Span in[1] = {span(d_e, (u128)g.n * 8)};
    if (!apart(out, in)) return -2;
    DArgs a = div_args(g, shape);
    a.e = d_e;
    a.p = d_p;
    a.cols = d_cols;
    a.den = d_den;
    a.dinv = dinv;
    a.n_bad = d_n_bad;
    a.or_bad = d_or_bad;
    a.stride = stride;
    a.has_or = d_or_bad != nullptr;
    if (mont)
        tv_b3_div_row_k<1><<<cover(g.rows, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_div_row_k<0><<<cover(g.rows, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont)
        tv_b3_div_elem_k<1><<<blocks_for(g.n, TPB), TPB, 0, stream>>>(a);
    else
        tv_b3_div_elem_k<0><<<blocks_for(g.n, TPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont) {
        if (const int rc = mont_cols(d_p, g.n, g.n, 1, stream)) return rc;
        if (const int rc = mont_cols(d_cols, stride, g.n, g.ncols, stream)) return rc;
        if (const int rc = mont_cols(d_den, g.rows, g.rows, 1, stream)) return rc;
        if (dinv) {
            if (const int rc = mont_cols(dinv, g.rows, g.rows, 1, stream)) return rc;
        }
    }
    return 0;
}

// Check 1 division site. Optional flag word per row (d_row_flags: the row's
// own flags OR the flags of its elements). Adds 1 to *d_n_bad per flagged row
// and per flagged element, the flags to *d_or_bad (nullable).
int zkml_tv_b3_div24_check_dev(const uint64_t* d_e, const uint64_t* d_p, const uint64_t* d_cols, uint64_t stride,
                               const uint64_t* d_den, const uint64_t* d_dinv, uint32_t* d_row_flags,
                               unsigned long long* d_n_bad, uint32_t* d_or_bad, TvB3DivShape shape, int mont,
                               cudaStream_t stream) {
    using namespace tv_b3;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_e || !d_p || !d_cols || !d_den || !d_n_bad || (shape.priv_den == 1 && !d_dinv)) return -1;
    DGeo g;
    if (div_geo(shape, g) != 0 || (mont != 0 && mont != 1) || !stride_ok(stride, g.n)) return -2;
    const uint64_t* dinv = shape.priv_den ? d_dinv : nullptr;
    const Span out[3] = {span(d_row_flags, (u128)g.rows * 4), span(d_n_bad, 8), span(d_or_bad, 4)};
    const Span in[5] = {span(d_e, (u128)g.n * 8), span(d_p, (u128)g.n * 8), soa(d_cols, stride, g.n, g.ncols, 8),
                        span(d_den, (u128)g.rows * 8), span(dinv, (u128)g.rows * 8)};
    if (!apart(out, in)) return -2;
    DArgs a = div_args(g, shape);
    a.e = d_e;
    a.p = const_cast<uint64_t*>(d_p);
    a.cols = const_cast<uint64_t*>(d_cols);
    a.den = const_cast<uint64_t*>(d_den);
    a.dinv = const_cast<uint64_t*>(dinv);
    a.rflags = d_row_flags;
    a.n_bad = d_n_bad;
    a.or_bad = d_or_bad;
    a.stride = stride;
    a.has_rf = d_row_flags != nullptr;
    a.has_or = d_or_bad != nullptr;
    if (mont)
        tv_b3_div_chk_row_k<1><<<cover(g.rows, WPB), TPB, 0, stream>>>(a);
    else
        tv_b3_div_chk_row_k<0><<<cover(g.rows, WPB), TPB, 0, stream>>>(a);
    if (const int rc = launched()) return rc;
    if (mont)
        tv_b3_div_chk_elem_k<1><<<cover(g.n, TPB), TPB, 0, stream>>>(a);
    else
        tv_b3_div_chk_elem_k<0><<<cover(g.n, TPB), TPB, 0, stream>>>(a);
    return launched();
}

// Zero a counter and the optional reason word (never done inside a pack or
// check). A pending error is returned first, so a reset never hides it.
int zkml_tv_b3_reset_dev(unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad) return -1;
    cudaError_t e = cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), stream);
    if (e == cudaSuccess && d_or_bad) e = cudaMemsetAsync(d_or_bad, 0, sizeof(uint32_t), stream);
    return (int)e;
}

// R-SC3: zero bytes of a secret device buffer on the stream. The memset is
// enqueued before the pending-error read, so a failed launch never skips it.
// Returns 0, -1 (null), the memset error, or else the pending error (kept).
int zkml_tv_b3_cast_scrub_dev(void* d_buf, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (d_buf == nullptr) return -1;
    const cudaError_t e = cudaMemsetAsync(d_buf, 0, bytes, stream);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaPeekAtLastError();
}

}  // extern "C"

// ==========================================================================
#ifdef TV_BWD_CAST_B3_MAIN

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace tv_b3;
typedef long long ll;
typedef unsigned __int128 hu128;
typedef __int128 hi128;

ll g_ok = 0, g_bad = 0;
bool g_no_plant = false;

void check(bool ok, int line, const char* fmt, ...) {
    if (ok) {
        ++g_ok;
        return;
    }
    if (++g_bad > 60) return;
    va_list ap;
    va_start(ap, fmt);
    printf("B3_CUDA FAIL line=%d ", line);
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CK(x)                                                                             \
    do {                                                                                  \
        cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                          \
            printf("B3_CUDA CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_));  \
            exit(2);                                                                      \
        }                                                                                 \
    } while (0)

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void fill(int byte) { CK(cudaMemset(p, byte, (n ? n : 1) * sizeof(T))); }
    void up(const std::vector<T>& h) {
        CK(cudaMemcpy(p, h.data(), std::min(h.size(), n) * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct SplitMix {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) {
        const uint64_t zone = UINT64_MAX - (UINT64_MAX % n);
        for (;;) {
            const uint64_t x = next();
            if (x < zone) return x % n;
        }
    }
};

struct Sha256 {
    uint32_t st[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t blen;
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    static uint32_t ror(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
    Sha256() {
        const uint32_t h0[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        memcpy(st, h0, sizeof st);
        bitlen = 0;
        blen = 0;
    }
    void block(const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) |
                   (uint32_t)p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        st[0] += a;
        st[1] += b;
        st[2] += c;
        st[3] += d;
        st[4] += e;
        st[5] += f;
        st[6] += g;
        st[7] += h;
    }
    void update(const void* data, size_t len) {
        const uint8_t* q = (const uint8_t*)data;
        bitlen += (uint64_t)len * 8ull;
        while (len > 0) {
            const size_t take = std::min(len, 64 - blen);
            memcpy(buf + blen, q, take);
            blen += take;
            q += take;
            len -= take;
            if (blen == 64) {
                block(buf);
                blen = 0;
            }
        }
    }
    template <class T>
    void vec(const std::vector<T>& v) {
        update(v.data(), v.size() * sizeof(T));
    }
    std::string hex() {
        buf[blen++] = 0x80u;
        if (blen > 56) {
            memset(buf + blen, 0, 64 - blen);
            block(buf);
            blen = 0;
        }
        memset(buf + blen, 0, 56 - blen);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
        block(buf);
        char out[65];
        for (int i = 0; i < 8; ++i) snprintf(out + i * 8, 9, "%08x", st[i]);
        return std::string(out, 64);
    }
};

// ---- Host field and E4M3 (a second formula: the reference's neighbour form)

u64 hmul(u64 a, u64 b) { return (u64)(((hu128)a * b) % P); }
u64 hadd(u64 a, u64 b) { return (u64)(((hu128)a + b) % P); }
u64 hsub(u64 a, u64 b) { return hadd(a, (P - b % P) % P); }
u64 hfe(ll v) { return v >= 0 ? (u64)v % P : P - (u64)(-v); }
u64 hfe128(hi128 v) {
    const hu128 m = (hu128)(v < 0 ? -v : v) % P;
    return v < 0 && m ? (u64)(P - (u64)m) : (u64)m;
}
ll hdec(u64 x) { return x <= HALF ? (ll)x : -(ll)(P - x); }
u64 hpow(u64 b, u64 e) {
    u64 r = 1;
    while (e) {
        if (e & 1) r = hmul(r, b);
        b = hmul(b, b);
        e >>= 1;
    }
    return r;
}
u64 hinv(u64 x) { return hpow(x, P - 2); }
u64 hmont(u64 x) { return hmul(x, R64); }
std::vector<u64> to_mont(const std::vector<u64>& v) {
    std::vector<u64> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = hmont(v[i]);
    return o;
}

bool h_m0(int code, ll& v) {
    if ((code & 0x7F) == 0x7F || code == 0x80 || code < 0 || code > 255) return false;
    const int e = (code >> 3) & 15, m = code & 7;
    const ll g = e == 0 ? m : (ll)(8 + m) << (e - 1);
    v = (code & 0x80) ? -g : g;
    return true;
}
int h_bitlen(hu128 x) {
    int b = 0;
    while (x) {
        ++b;
        x >>= 1;
    }
    return b;
}
hi128 h_rne_shr(hi128 n, int sh) {
    if (sh == 0) return n;
    if (sh >= 126) return 0;
    const hi128 fl = n >> sh, rem = n - (fl << sh), half = (hi128)1 << (sh - 1);
    return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}
// RNE of w 2^d onto E4M3 (2^-9 grid) as a code; -1 above 448.
int h_quantize(hi128 w, int d) {
    if (w == 0) return 0;
    const hu128 a = w < 0 ? (hu128)(-w) : (hu128)w;
    const int top = h_bitlen(a) - 1 + d;
    if (top > 17) return -1;
    const int s = std::max(top - 3, 0), sh = s - d;
    const hi128 m = sh <= 0 ? (hi128)(a << (-sh)) : h_rne_shr((hi128)a, sh);
    const hi128 y = m << s;
    if (y == 0) return 0;
    if (y > 229376) return -1;
    const unsigned yy = (unsigned)y;
    int mag;
    if (yy < 8) {
        mag = (int)yy;
    } else {
        const int e = 31 - __builtin_clz(yy) - 2;
        mag = (e << 3) | (int)((yy >> (e - 1)) - 8);
    }
    return w < 0 ? (mag | 0x80) : mag;
}
bool h_fiber(int code, ll& lo, ll& hi, ll& la, ll& ha) {
    ll v;
    if (!h_m0(code, v)) return false;
    const int mag = code & 0x7F;
    ll l, h, a, b;
    if (mag == 0) {
        l = -1;
        h = 1;
        a = 0;
        b = 0;
    } else {
        const ll g = v < 0 ? -v : v, odd = mag & 1;
        ll vm = 0, vp = 0;
        h_m0(mag - 1, vm);
        l = g + vm;
        if (mag == 0x7E) {
            h = 2 * g;
            b = 0;
        } else {
            h_m0(mag + 1, vp);
            h = g + vp;
            b = odd;
        }
        a = odd;
    }
    if (code & 0x80) {
        lo = -h;
        hi = -l;
        la = b;
        ha = a;
    } else {
        lo = l;
        hi = h;
        la = a;
        ha = b;
    }
    return true;
}

// ---- Host cast reference (bwd_e4m3_ref.rs cast_e4m3 rules, layout above)

CGeo geo_of(const TvB3CastShape& s) {
    CGeo g{};
    const int rc = cast_geo(s, g);
    if (rc != 0) {
        printf("B3_CUDA bad harness shape\n");
        exit(2);
    }
    return g;
}

struct HCast {
    TvB3CastShape s{};
    CGeo g{};
    std::vector<u64> src;
    std::vector<int32_t> grid;
    std::vector<ll> W;
    std::vector<u64> ec, tc, gc;
    std::vector<int32_t> as, ef;
    std::vector<int> nzv, er, eb, arg, rmo, efl, rnz;
    bool valid = true;
    u64& E(int c, ll x) { return ec[(size_t)(c * g.n_el + x)]; }
    u64& T(int c, ll ti) { return tc[(size_t)(c * g.n_t + ti)]; }
    u64& G(int c, ll gi) { return gc[(size_t)(c * g.n_g + gi)]; }
    u64 E(int c, ll x) const { return ec[(size_t)(c * g.n_el + x)]; }
    u64 T(int c, ll ti) const { return tc[(size_t)(c * g.n_t + ti)]; }
    ll src_idx(ll i, ll x) const { return s.wgrad ? x * g.rows + i : i * g.k + x; }
};

// Columns of tile ti at exponent e with floor fl (zero state when inactive).
void h_tile(HCast& H, ll ti, int e, int fl, bool rmo) {
    const int B = H.s.b_bits, limbs = H.g.limbs, TT = H.s.tile;
    const ll i = ti >> H.g.bksh, t = ti & (H.g.b_k - 1);
    const int lt_ = ec_ltop(limbs), ht_ = ec_htop(limbs);
    H.eb[ti] = H.nzv[ti] ? e : 0;
    H.rmo[ti] = rmo;
    for (int c = 0; c < H.g.nt; ++c) H.T(c, ti) = 0;
    H.T(TC_DEFF, ti) = (u64)KEY_SENT;
    if (!H.nzv[ti]) {
        for (int u = 0; u < TT; ++u) {
            const ll x = (ti << H.g.tsh) + u;
            for (int c = 0; c < H.g.ne; ++c) H.E(c, x) = 0;
            H.as[x] = 0;
        }
        return;
    }
    const int g = H.grid[ti], slack = e - fl, delta = e - g;
    if (delta < -8 || delta > B - 8 || slack < 0 || slack > 6) H.valid = false;
    const int dc = std::min(std::max(delta, -8), B - 8);
    const ll sw = 1ll << std::min(std::max(10 - dc, 0), 62), tb = 1ll << std::min(std::max(dc - 10, 0), 62);
    const ll tmul = 1ll << std::min(std::max(slack, 0), 6);
    const ll vb = H.W[i * H.g.k + (t << H.g.tsh) + H.arg[ti]];
    const bool atf = e == fl, atm = e == -126;
    H.T(TC_SIG, ti) = vb < 0;
    H.T(TC_VB, ti) = hfe(vb);
    H.T(TC_TB, ti) = (u64)tb;
    H.T(TC_SW, ti) = (u64)sw;
    H.T(TC_EB, ti) = hfe(e);
    H.T(TC_NZ, ti) = 1;
    H.T(TC_TMUL, ti) = (u64)tmul;
    H.T(TC_RMO, ti) = rmo;
    H.T(TC_ATF, ti) = atf;
    H.T(TC_ATM, ti) = atm;
    H.T(TC_DEFF, ti) = hfe(delta + 8);
    const ll av = vb < 0 ? -vb : vb;
    H.T(TC_LB_EN, ti) = !atf && !atm;
    H.T(TC_ABS_VB, ti) = hfe(av);
    H.T(TC_FS, ti) = hfe(slack);
    H.T(TC_INV_VB, ti) = hinv(hfe(av));
    const bool ng = limbs == 2 && delta < 0;
    if (limbs == 2) H.T(TC_INEG, ti) = ng;
    if (!atf && !atm) {
        hi128 l = (hi128)av * sw - (hi128)229376 * tb - 1;
        if (l < 0 || l >= ((hi128)1 << (24 * limbs))) {
            H.valid = false;
            l = 0;
        }
        H.T(TC_L0, ti) = limbs == 1 ? (u64)l : (u64)(l & (hi128)M24);
        if (limbs == 2) H.T(TC_L1, ti) = (u64)(l >> 24);
    }
    for (int u = 0; u < TT; ++u) {
        const ll x = (ti << H.g.tsh) + u;
        const ll w = H.W[i * H.g.k + (t << H.g.tsh) + u];
        int code = h_quantize((hi128)w, g - e + 9);
        if (code < 0) {
            H.valid = false;
            code = 0;
        }
        ll lo, hi, la, ha;
        h_fiber(code, lo, hi, la, ha);
        const hi128 y = (hi128)sw * w;
        hi128 l = y - ((hi128)lo * tb + la), h = ((hi128)hi * tb - ha) - y;
        const hi128 lim = (hi128)1 << (24 * limbs);
        const ll rep = w + (1ll << 23);
        if (l < 0 || h < 0 || l >= lim || h >= lim || (ng && (l >= (hi128)TWO24 || rep < 0 || rep >= (ll)TWO24))) {
            H.valid = false;
            l = 0;
            h = 0;
        }
        H.E(EC_CODE, x) = (u64)code;
        H.E(EC_OH, x) = u == H.arg[ti];
        if (limbs == 1) {
            H.E(lt_, x) = (u64)l;
            H.E(ht_, x) = (u64)h;
        } else if (ng) {
            H.E(EC_LLO, x) = (u64)l;
            H.E(lt_, x) = hfe(rep);
            H.E(EC_HLO, x) = (u64)(h & (hi128)M24);
            H.E(ht_, x) = (u64)(h >> 24);
        } else {
            H.E(EC_LLO, x) = (u64)(l & (hi128)M24);
            H.E(lt_, x) = (u64)(l >> 24);
            H.E(EC_HLO, x) = (u64)(h & (hi128)M24);
            H.E(ht_, x) = (u64)(h >> 24);
        }
        ll m0 = 0;
        h_m0(code, m0);
        H.as[x] = (int32_t)(m0 * tmul);
    }
}

HCast host_cast(const std::vector<u64>& src, const std::vector<int32_t>& grid, const TvB3CastShape& s) {
    HCast H;
    H.s = s;
    H.g = geo_of(s);
    const CGeo& g = H.g;
    H.src = src;
    H.grid = grid;
    H.W.assign((size_t)g.n_el, 0);
    H.ec.assign((size_t)(g.n_el * g.ne), 0);
    H.tc.assign((size_t)(g.n_t * g.nt), 0);
    H.gc.assign((size_t)(g.n_g * NGC), 0);
    H.as.assign((size_t)g.n_el, 0);
    H.ef.assign((size_t)g.n_g, 0);
    for (auto* v : {&H.nzv, &H.er, &H.eb, &H.arg, &H.rmo}) v->assign((size_t)g.n_t, 0);
    H.efl.assign((size_t)g.n_g, 0);
    H.rnz.assign((size_t)g.n_g, 0);
    const ll lim = s.b_bits == 48 ? (ll)LIM48 : 1ll << s.b_bits;
    for (ll i = 0; i < g.rows; ++i)
        for (ll x = 0; x < g.k; ++x) {
            const ll v = hdec(src[(size_t)H.src_idx(i, x)]);
            if (src[(size_t)H.src_idx(i, x)] >= P || v > lim || v < -lim) H.valid = false;
            H.W[(size_t)(i * g.k + x)] = v;
        }
    for (ll ti = 0; ti < g.n_t; ++ti) {
        const ll i = ti >> g.bksh, t = ti & (g.b_k - 1);
        ll amax = 0;
        int arg = 0;
        for (int u = 0; u < s.tile; ++u) {
            const ll w = H.W[(size_t)(i * g.k + (t << g.tsh) + u)], a = w < 0 ? -w : w;
            if (a > amax) {
                amax = a;
                arg = u;
            }
        }
        H.arg[ti] = arg;
        H.nzv[ti] = amax > 0;
        if (amax > 0) {
            const int b = h_bitlen((hu128)amax);
            const int tt = (hu128)amax * 8 <= ((hu128)7 << b) ? b - 3 : b - 2;
            H.er[ti] = std::min(std::max(tt + grid[ti] - 6, -126), 126);
        }
    }
    for (ll gi = 0; gi < g.n_g; ++gi) {
        bool has = false;
        int em = 0;
        for (ll ti = gi * g.ntg; ti < (gi + 1) * g.ntg; ++ti)
            if (H.nzv[ti]) {
                em = has ? std::max(em, H.er[ti]) : H.er[ti];
                has = true;
            }
        const int fl = has ? em - 6 : 0;
        H.efl[gi] = fl;
        H.rnz[gi] = has;
        bool got = false;
        for (ll ti = gi * g.ntg; ti < (gi + 1) * g.ntg; ++ti) {
            const int e = std::max(H.er[ti], fl);
            const bool r = H.nzv[ti] && !got && e == fl + 6;
            got = got || r;
            h_tile(H, ti, e, fl, r);
        }
        H.G(GC_EFLOOR, gi) = hfe(fl);
        H.G(GC_ROWNZ, gi) = has;
        H.ef[gi] = fl;
    }
    return H;
}

// ---- Host division reference (div_2p24: p = floor((2^24 e + floor(D/2)) / D))

struct HDiv {
    TvB3DivShape s{};
    DGeo g{};
    std::vector<u64> e, p, cols, den, dinv;
    bool valid = true;
    u64& C(int c, ll i) { return cols[(size_t)c * g.n + i]; }
};
// Columns of element i for quotient p (any integer): r_val = 2^25 e + D - 2pD
// and s_val = 2D - 1 - r_val split as lo mod 2^24 and hi = (val - lo) 2^-24.
void h_div_set(HDiv& H, ll i, hi128 p) {
    const u64 e = H.e[(size_t)i], d = H.den[(size_t)(i >> H.g.csh)];
    const hi128 r = ((hi128)e << 25) + d - (hi128)2 * p * d, s = (hi128)2 * d - 1 - r;
    const hi128 m = (hi128)1 << 24;
    const u64 rlo = (u64)(((r % m) + m) % m), slo = (u64)(((s % m) + m) % m);
    const int pr = H.s.priv_den;
    H.p[(size_t)i] = hfe128(p);
    H.C(DC_RLO, i) = rlo;
    if (pr) H.C(DC_RHI, i) = hmul(hsub(hfe128(r), rlo), INV2_24);
    H.C(dc_slo(pr), i) = slo;
    H.C(dc_pone(pr), i) = p == (hi128)TWO24;
}
HDiv host_div(const std::vector<u64>& e, const TvB3DivShape& s) {
    HDiv H;
    H.s = s;
    if (div_geo(s, H.g) != 0) {
        printf("B3_CUDA bad harness div shape\n");
        exit(2);
    }
    const DGeo& g = H.g;
    H.e = e;
    H.p.assign((size_t)g.n, 0);
    H.cols.assign((size_t)(g.n * g.ncols), 0);
    H.den.assign((size_t)g.rows, 0);
    H.dinv.assign((size_t)g.rows, 0);
    for (ll r = 0; r < g.rows; ++r) {
        u64 d = 0;
        for (ll c = 0; c < g.cols; ++c) {
            const u64 v = e[(size_t)(r * g.cols + c)];
            if (v > (1ull << s.e_bits)) H.valid = false;
            d += v;
        }
        if (d == 0 || d > (1ull << s.d_bits)) H.valid = false;
        H.den[(size_t)r] = d;
        if (s.priv_den) H.dinv[(size_t)r] = d ? hinv(d) : 0;
        for (ll c = 0; c < g.cols; ++c) {
            const ll i = r * g.cols + c;
            const u64 v = e[(size_t)i];
            const u64 p = d ? (u64)((((hu128)v << 24) + d / 2) / d) : 0;
            if (p > TWO24) H.valid = false;
            h_div_set(H, i, (hi128)p);
        }
    }
    return H;
}

// ---- Device buffers and runs

Dev<unsigned long long>* g_nb = nullptr;
Dev<u32>* g_ob = nullptr;

struct Res {
    unsigned long long nb = 0;
    u32 ob = 0;
};
Res read_res() {
    CK(cudaDeviceSynchronize());
    Res r;
    r.nb = g_nb->down()[0];
    r.ob = g_ob->down()[0];
    return r;
}
void reset_res(cudaStream_t st = 0) {
    const int rc = zkml_tv_b3_reset_dev(g_nb->p, g_ob->p, st);
    CHECK(rc == 0, "reset rc=%d", rc);
}

struct DCast {
    TvB3CastShape s{};
    CGeo g{};
    Dev<u64> w, ec, tc, gc;
    Dev<int32_t> grid, as, ef;
    Dev<u32> tf, gf;
    explicit DCast(const TvB3CastShape& s_)
        : s(s_),
          g(geo_of(s_)),
          w((size_t)g.n_el),
          ec((size_t)(g.n_el * g.ne)),
          tc((size_t)(g.n_t * g.nt)),
          gc((size_t)(g.n_g * NGC)),
          grid((size_t)g.n_t),
          as((size_t)g.n_el),
          ef((size_t)g.n_g),
          tf((size_t)g.n_t),
          gf((size_t)g.n_g) {}
    int pack(int mont, cudaStream_t st = 0) {
        return zkml_tv_b3_cast_k17_pack_dev(w.p, grid.p, ec.p, g.n_el, tc.p, g.n_t, gc.p, g.n_g, as.p, ef.p, g_nb->p,
                                            g_ob->p, s, mont, st);
    }
    int check(int mont, cudaStream_t st = 0) {
        return zkml_tv_b3_cast_k17_check_dev(w.p, grid.p, ec.p, g.n_el, tc.p, g.n_t, gc.p, g.n_g, tf.p, gf.p, g_nb->p,
                                             g_ob->p, s, mont, st);
    }
    void upload_wit(const HCast& H) {
        w.up(H.src);
        grid.up(H.grid);
        ec.up(H.ec);
        tc.up(H.tc);
        gc.up(H.gc);
    }
};

struct DDiv {
    TvB3DivShape s{};
    DGeo g{};
    Dev<u64> e, p, cols, den, dinv;
    Dev<u32> rf;
    explicit DDiv(const TvB3DivShape& s_)
        : s(s_),
          g(geo(s_)),
          e((size_t)g.n),
          p((size_t)g.n),
          cols((size_t)(g.n * g.ncols)),
          den((size_t)g.rows),
          dinv((size_t)g.rows),
          rf((size_t)g.rows) {}
    static DGeo geo(const TvB3DivShape& s) {
        DGeo g{};
        if (div_geo(s, g) != 0) {
            printf("B3_CUDA bad harness div shape\n");
            exit(2);
        }
        return g;
    }
    int pack(int mont, cudaStream_t st = 0) {
        return zkml_tv_b3_div24_pack_dev(e.p, p.p, cols.p, g.n, den.p, dinv.p, g_nb->p, g_ob->p, s, mont, st);
    }
    int check(int mont, cudaStream_t st = 0) {
        return zkml_tv_b3_div24_check_dev(e.p, p.p, cols.p, g.n, den.p, dinv.p, rf.p, g_nb->p, g_ob->p, s, mont, st);
    }
    void upload_wit(const HDiv& H) {
        e.up(H.e);
        p.up(H.p);
        cols.up(H.cols);
        den.up(H.den);
        dinv.up(H.dinv);
    }
};

template <class T>
ll count_diff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return -1;
    ll m = 0;
    for (size_t i = 0; i < a.size(); ++i) m += a[i] != b[i];
    return m;
}
// Word compare; every matching word counts as a check.
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b, const char* what, const char* site) {
    const ll m = count_diff(a, b);
    CHECK(m == 0, "%s %s mismatches=%lld", site, what, m);
    if (m >= 0) g_ok += (ll)a.size() - m;
    return m == 0;
}

// ---- Sites (contraction views of spec 2.4 at PE(1, 256, 8))

enum GridKind { G_ROW, G_COL, G_FIX };
struct Site {
    const char* name;
    long long rows, k;
    int tile, wgrad, group_rows, b_bits;
    GridKind gk;
    int goff;
    bool nonneg;
    bool head;
    bool n1b;  // ga = gs_norm silu': |gs_norm| <= 2^23, |silu'| <= 576
};
// v2.6 census at frozen gamma = 1: 26 layer and 4 head casts. L16 is token
// major (s, h, d_h): 256 rows of B_k = 4 1x64 tiles, 1 floor per token. H4
// casts the HN0 operand x_op_final (|w| <= 2^17, grid -op_frac_f = -12).
const Site SITES[] = {
    {"L1", 256, 256, 128, 0, 1, 24, G_ROW, 0, false, false},
    {"L2", 256, 256, 128, 1, 1, 24, G_COL, 0, false, false},
    {"L3", 256, 1024, 128, 0, 1, 48, G_ROW, -9, false, false, true},
    {"L4", 1024, 256, 128, 1, 1, 48, G_COL, -9, false, false, true},
    {"L5", 256, 1024, 128, 0, 1, 48, G_ROW, 0, false, false},
    {"L6", 1024, 256, 128, 1, 1, 48, G_COL, 0, false, false},
    {"L8", 256, 256, 128, 0, 1, 24, G_ROW, 0, false, false},
    {"L9", 256, 256, 128, 1, 1, 24, G_COL, 0, false, false},
    {"L10", 1024, 64, 64, 0, 1, 24, G_ROW, 0, false, false},
    {"L11", 256, 256, 128, 1, 64, 24, G_COL, 0, false, false},
    {"L13", 1024, 256, 128, 1, 1, 24, G_FIX, -24, true, false},
    {"L14", 1024, 256, 128, 0, 1, 48, G_ROW, -27, false, false},
    {"L15", 1024, 256, 128, 1, 1, 48, G_COL, -27, false, false},
    {"L16", 256, 256, 64, 0, 1, 48, G_ROW, 0, false, false},
    {"L17", 256, 256, 128, 1, 1, 48, G_COL, 0, false, false},
    {"L18", 256, 64, 64, 0, 1, 48, G_ROW, 0, false, false},
    {"L19", 64, 256, 128, 1, 1, 48, G_COL, 0, false, false},
    {"L20", 256, 64, 64, 0, 1, 24, G_ROW, 0, false, false},
    {"L21", 64, 256, 128, 1, 1, 24, G_COL, 0, false, false},
    {"L23", 1024, 256, 128, 1, 1, 24, G_FIX, -14, false, false},
    {"L24", 256, 256, 128, 1, 1, 24, G_FIX, -14, false, false},
    {"L25", 256, 256, 128, 1, 1, 24, G_FIX, -14, false, false},
    {"L26", 256, 256, 128, 1, 1, 24, G_FIX, -14, false, false},
    {"L27", 64, 256, 128, 1, 64, 24, G_FIX, -14, false, false},
    {"L28", 256, 256, 128, 1, 64, 24, G_FIX, -14, false, false},
    {"L29", 256, 64, 64, 0, 256, 24, G_FIX, -14, false, false},
    {"H2", 256, 4096, 128, 0, 1, 48, G_FIX, -40, false, true},
    {"H3", 4096, 256, 128, 1, 1, 48, G_FIX, -40, false, true},
    {"H4", 256, 256, 128, 1, 1, 17, G_FIX, -12, false, true},
    {"H6", 256, 256, 128, 1, 1, 24, G_COL, 0, false, true},
};
const int N_SITES = (int)(sizeof SITES / sizeof SITES[0]);
static_assert(sizeof SITES / sizeof SITES[0] == 30, "v2.6 census: 26 + 4 cast sites");

int site_idx(const char* name) {
    for (int j = 0; j < N_SITES; ++j)
        if (strcmp(SITES[j].name, name) == 0) return j;
    printf("B3_CUDA no site %s\n", name);
    exit(2);
}

TvB3CastShape shape_of(const Site& st) {
    TvB3CastShape s{};
    s.rows = st.rows;
    s.k = st.k;
    s.tile = st.tile;
    s.wgrad = st.wgrad;
    s.group_rows = st.group_rows;
    s.b_bits = st.b_bits;
    return s;
}

// Spec 2.4, 3.1 and 3.2 counts [D] from the site table: blocks, elements,
// cells, cast rows and activity bits per layer and in the head, L16 and H4.
void census_check() {
    ll lb = 0, lb2 = 0, le1 = 0, le2 = 0, lbc = 0, lec = 0, lrows = 0, lgrp = 0;
    ll hb = 0, he = 0, hbc = 0, hrows = 0;
    for (int k = 0; k < N_SITES; ++k) {
        const Site& st = SITES[k];
        const CGeo g = geo_of(shape_of(st));
        if (st.head) {
            hb += g.n_t;
            he += g.n_el;
            hbc += g.n_t * g.nt;
            hrows += g.rows;
            continue;
        }
        lb += g.n_t;
        lbc += g.n_t * g.nt;
        lec += g.n_el * g.ne;
        lrows += g.rows;
        lgrp += g.n_g;
        (g.limbs == 2 ? le2 : le1) += g.n_el;
        lb2 += g.limbs == 2 ? g.n_t : 0;
    }
    const CGeo l16 = geo_of(shape_of(SITES[site_idx("L16")]));
    const Site& h4 = SITES[site_idx("H4")];
    const CGeo g4 = geo_of(shape_of(h4));
    const bool ok = lb == 24704 && lb2 == 14208 && le1 == 1245184 && le2 == 1736704 && lbc == 423680 &&
                    lec == 15400960 && lrows == 11456 && lgrp == 10634 && hb == 17408 && he == 2228224 &&
                    hbc == 311296 && hrows == 4864 && l16.rows == 256 && l16.b_k == 4 && l16.n_t == 1024 &&
                    l16.n_g == 256 && lg2(l16.rows) == 8 && l16.bksh == 2 && g4.limbs == 1 && g4.nt == NTC1 &&
                    h4.b_bits == 17 && h4.b_bits - 8 == 9;
    printf("B3_CUDA census layer blocks=%lld (2L %lld) elems=%lld+%lld blk_cells=%lld elem_cells=%lld rows=%lld "
           "bits=%lld | head blocks=%lld elems=%lld blk_cells=%lld rows=%lld | L16 rows=%lld b_k=%lld n_t=%lld | "
           "H4 limbs=%d B=%d delta=[-8,%d] | %s\n",
           lb, lb2, le1, le2, lbc, lec, lrows, lgrp, hb, he, hbc, hrows, l16.rows, l16.b_k, l16.n_t, g4.limbs,
           h4.b_bits, h4.b_bits - 8, ok ? "PASS" : "FAIL");
    CHECK(ok, "v2.6 census counts");
}

// Integer data on the site's grids: zero rows and tiles, tile levels near B
// and far below it, |w| = 2^level edges and +-max ties. A col-grid spread of
// 3 binades keeps delta <= B - 8 under the floor clamp. N1b sites take
// q silu' with |q| <= 2^23 and silu' an E4M3 value in [-52, 576] on 2^-9.
void gen_site(const Site& st, uint64_t seed, std::vector<u64>& src, std::vector<int32_t>& grid) {
    const TvB3CastShape s = shape_of(st);
    const CGeo g = geo_of(s);
    SplitMix r{seed};
    const int B = st.b_bits;
    std::vector<ll> silu;
    for (int c = 0; c <= 0x39; ++c) {
        ll v = 0;
        h_m0(c, v);
        silu.push_back(v);
        if (v > 0 && v <= 52) silu.push_back(-v);
    }
    grid.assign((size_t)g.n_t, 0);
    const int base = -(int)r.below(31);
    std::vector<int> erow((size_t)((g.rows + 127) / 128)), ecol((size_t)g.b_k);
    for (auto& v : erow) v = base + (int)r.below(4);
    for (auto& v : ecol) v = base + (int)r.below(4);
    for (ll ti = 0; ti < g.n_t; ++ti) {
        const ll i = ti >> g.bksh, t = ti & (g.b_k - 1);
        grid[(size_t)ti] = (st.gk == G_ROW ? erow[(size_t)(i >> 7)] : st.gk == G_COL ? ecol[(size_t)t] : 0) + st.goff;
    }
    std::vector<ll> C((size_t)g.n_el, 0);
    for (ll i = 0; i < g.rows; ++i) {
        const bool zrow = r.below(64) == 0;
        for (ll t = 0; t < g.b_k; ++t) {
            if (zrow || r.below(16) == 0) continue;
            if (st.n1b) {
                const int lq = r.below(4) != 0 ? 23 - (int)r.below(4) : (int)r.below(24);
                for (int u = 0; u < st.tile; ++u) {
                    const int lb = std::max(lq - (int)r.below(13), 0);
                    const ll q = lb ? (ll)(r.next() & ((1ull << lb) - 1ull)) : 0;
                    const ll sv = silu[(size_t)r.below((uint64_t)silu.size())];
                    C[(size_t)(i * g.k + t * st.tile + u)] = ((r.next() >> 63) ? -q : q) * sv;
                }
                const int pu = (int)r.below((uint64_t)st.tile);
                const uint64_t kind = r.below(8);
                const ll qm = kind == 0 ? (1ll << lq) : std::max((1ll << lq) - 1 - (ll)r.below(4), 1ll);
                const bool neg = r.next() >> 63;
                C[(size_t)(i * g.k + t * st.tile + pu)] = (neg ? -qm : qm) * 576;
                if (kind == 1) {
                    const int pv = (pu + 1 + (int)r.below((uint64_t)st.tile - 1)) % st.tile;
                    C[(size_t)(i * g.k + t * st.tile + pv)] = (neg ? qm : -qm) * 576;
                }
                continue;
            }
            const int lv = r.below(4) != 0 ? B - (int)r.below(4) : (int)r.below((uint64_t)B + 1);
            for (int u = 0; u < st.tile; ++u) {
                const int lb = std::max(lv - (int)r.below(13), 0);
                const ll m = lb ? (ll)(r.next() & ((1ull << lb) - 1ull)) : 0;
                const bool neg = !st.nonneg && (r.next() >> 63);
                C[(size_t)(i * g.k + t * st.tile + u)] = neg ? -m : m;
            }
            const int pu = (int)r.below((uint64_t)st.tile);
            const uint64_t kind = r.below(8);
            ll mx = kind == 0 ? (1ll << lv) : std::max((1ll << lv) - 1 - (ll)r.below(4), 0ll);
            if (lv == 0) mx = kind == 0 ? 1 : 0;
            const bool neg = !st.nonneg && (r.next() >> 63);
            C[(size_t)(i * g.k + t * st.tile + pu)] = neg ? -mx : mx;
            if (kind == 1 && !st.nonneg) {
                const int pv = (pu + 1 + (int)r.below((uint64_t)st.tile - 1)) % st.tile;
                C[(size_t)(i * g.k + t * st.tile + pv)] = neg ? mx : -mx;
            }
        }
    }
    src.assign((size_t)g.n_el, 0);
    for (ll i = 0; i < g.rows; ++i)
        for (ll x = 0; x < g.k; ++x)
            src[(size_t)(st.wgrad ? x * g.rows + i : i * g.k + x)] = hfe(C[(size_t)(i * g.k + x)]);
}

// ---- Unit tests of the device E4M3 helpers against the host formulas

__global__ void tv_b3_t_fiber_k(long long* out) {
    const int c = threadIdx.x;
    i64 lo, hi, la, ha;
    e4m3_fiber((u64)c, 1ull, lo, hi, la, ha);
    out[c * 4 + 0] = lo;
    out[c * 4 + 1] = hi;
    out[c * 4 + 2] = la;
    out[c * 4 + 3] = ha;
}
__global__ void tv_b3_t_quant_k(const u64* mag, long long n, int d, u32* code, u32* sat) {
    const long long step = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        u64 s;
        const u64 y = e4m3_round(mag[i], d, s);
        code[i] = (u32)e4m3_encode(y);
        sat[i] = (u32)s;
    }
}

void e4m3_unit() {
    Dev<long long> fo(256 * 4);
    tv_b3_t_fiber_k<<<1, 256>>>(fo.p);
    CK(cudaGetLastError());
    const auto f = fo.down();
    int fib = 0;
    for (int c = 0; c < 256; ++c) {
        ll lo, hi, la, ha;
        if (!h_fiber(c, lo, hi, la, ha)) continue;
        CHECK(f[c * 4] == lo && f[c * 4 + 1] == hi && f[c * 4 + 2] == la && f[c * 4 + 3] == ha,
              "fiber code %#x dev (%lld %lld %lld %lld) host (%lld %lld %lld %lld)", c, f[c * 4], f[c * 4 + 1],
              f[c * 4 + 2], f[c * 4 + 3], lo, hi, la, ha);
        ++fib;
    }
    const size_t n = 1u << 17;
    std::vector<u64> mags(n);
    SplitMix r{0xB3E4A3ull};
    for (size_t i = 0; i < 65536; ++i) mags[i] = i;
    for (size_t i = 65536; i < n; ++i) {
        const int lb = 1 + (int)r.below(49);
        mags[i] = (r.next() >> (64 - lb)) | (1ull << (lb - 1));
        if (lb > 48) mags[i] = 1ull << 48;
    }
    mags[n - 2] = LIM48 - 1;
    mags[n - 1] = LIM48;
    Dev<u64> dm(n);
    Dev<u32> dc(n), ds(n);
    dm.up(mags);
    ll checked = 0, sats = 0, mism = 0;
    for (int d = -31; d <= 17; ++d) {
        tv_b3_t_quant_k<<<256, 256>>>(dm.p, (long long)n, d, dc.p, ds.p);
        CK(cudaGetLastError());
        const auto hc = dc.down(), hs = ds.down();
        for (size_t i = 0; i < n; ++i) {
            const int want = h_quantize((hi128)mags[i], d);
            const bool ok = want < 0 ? hs[i] == 1u : (hs[i] == 0u && (int)hc[i] == want);
            mism += !ok;
            sats += want < 0;
        }
        checked += (ll)n;
    }
    CHECK(mism == 0, "e4m3 round/encode mismatches=%lld", mism);
    g_ok += checked - mism;
    printf("B3_CUDA e4m3_unit fibers=%d round_checked=%lld saturated=%lld mismatches=%lld\n", fib, checked, sats, mism);
}

// ---- Cast parity: pack == host reference, honest checks accepted

struct CastOut {
    std::vector<u64> ec, tc, gc;
    std::vector<int32_t> as, ef;
};
CastOut down_cast(DCast& d) { return CastOut{d.ec.down(), d.tc.down(), d.gc.down(), d.as.down(), d.ef.down()}; }

bool compare_cast(const CastOut& o, const HCast& H, const char* site) {
    bool ok = same(o.ec, H.ec, "ecols", site);
    ok &= same(o.tc, H.tc, "tcols", site);
    ok &= same(o.gc, H.gc, "gcols", site);
    ok &= same(o.as, H.as, "a_scaled", site);
    ok &= same(o.ef, H.ef, "e_floor", site);
    return ok;
}

ll g_cast_tiles = 0, g_cast_groups = 0, g_cast_elems = 0, g_cast_inactive = 0, g_cast_atfloor = 0,
   g_cast_atmin = 0, g_cast_shift_hi = 0, g_cast_isneg = 0, g_cast_lben = 0, g_cast_ina_act = 0;

void stats_of(const HCast& H) {
    g_cast_tiles += H.g.n_t;
    g_cast_groups += H.g.n_g;
    g_cast_elems += H.g.n_el;
    for (ll ti = 0; ti < H.g.n_t; ++ti) {
        const ll gi = ti >> H.g.gtsh;
        g_cast_inactive += !H.nzv[ti];
        g_cast_atfloor += H.nzv[ti] && H.eb[ti] == H.efl[gi];
        g_cast_atmin += H.nzv[ti] && H.eb[ti] == -126;
        g_cast_shift_hi += H.nzv[ti] && (H.eb[ti] - H.grid[ti]) > 10;
        g_cast_isneg += H.g.limbs == 2 && H.T(TC_INEG, ti) == 1;
        g_cast_lben += H.T(TC_LB_EN, ti) == 1;
        // an inactive tile of an active row off e_floor = 0 (the fs key case)
        g_cast_ina_act += !H.nzv[ti] && H.rnz[gi] && H.efl[gi] != 0;
    }
}

// Pack in both modes, check in both modes, and (wgrad) the dgrad pack of the
// transposed view. Returns the canonical outputs.
CastOut run_cast_site(const char* name, const TvB3CastShape& s, const std::vector<u64>& src,
                      const std::vector<int32_t>& grid, const HCast& H, Sha256* dig) {
    DCast d(s);
    d.w.up(src);
    d.grid.up(grid);
    d.ec.fill(0xA5);
    d.tc.fill(0xA5);
    d.gc.fill(0xA5);
    d.as.fill(0xA5);
    d.ef.fill(0xA5);
    reset_res();
    int rc = d.pack(0);
    CHECK(rc == 0, "%s pack rc=%d", name, rc);
    Res r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s honest pack n_bad=%llu or=%#x", name, r.nb, r.ob);
    const CastOut o = down_cast(d);
    compare_cast(o, H, name);
    if (dig) {
        dig->vec(o.ec);
        dig->vec(o.tc);
        dig->vec(o.gc);
        dig->vec(o.as);
    }
    reset_res();
    rc = d.check(0);
    CHECK(rc == 0, "%s check rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s honest check n_bad=%llu or=%#x", name, r.nb, r.ob);
    // Montgomery: input and every column x 2^64; the checker accepts.
    d.w.up(to_mont(src));
    reset_res();
    rc = d.pack(1);
    CHECK(rc == 0, "%s mont pack rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0, "%s mont pack n_bad=%llu", name, r.nb);
    same(d.ec.down(), to_mont(H.ec), "mont ecols", name);
    same(d.tc.down(), to_mont(H.tc), "mont tcols", name);
    same(d.gc.down(), to_mont(H.gc), "mont gcols", name);
    reset_res();
    rc = d.check(1);
    CHECK(rc == 0, "%s mont check rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s mont check n_bad=%llu or=%#x", name, r.nb, r.ob);
    if (s.wgrad) {
        TvB3CastShape s2 = s;
        s2.wgrad = 0;
        std::vector<u64> csrc((size_t)H.g.n_el);
        for (ll i = 0; i < H.g.rows; ++i)
            for (ll x = 0; x < H.g.k; ++x) csrc[(size_t)(i * H.g.k + x)] = src[(size_t)(x * H.g.rows + i)];
        DCast d2(s2);
        d2.w.up(csrc);
        d2.grid.up(grid);
        reset_res();
        rc = d2.pack(0);
        CHECK(rc == 0, "%s dgrad-view pack rc=%d", name, rc);
        r = read_res();
        CHECK(r.nb == 0, "%s dgrad-view n_bad=%llu", name, r.nb);
        const CastOut o2 = down_cast(d2);
        same(o2.ec, o.ec, "wgrad==dgrad^T ecols", name);
        same(o2.tc, o.tc, "wgrad==dgrad^T tcols", name);
        same(o2.gc, o.gc, "wgrad==dgrad^T gcols", name);
    }
    return o;
}

std::string g_nano_digest, g_crafted_digest, g_div_digest;

void nano_cast_parity() {
    Sha256 dig;
    for (int k = 0; k < N_SITES; ++k) {
        const Site& st = SITES[k];
        std::vector<u64> src;
        std::vector<int32_t> grid;
        gen_site(st, 0xB3C0000ull + (uint64_t)k, src, grid);
        const TvB3CastShape s = shape_of(st);
        const HCast H = host_cast(src, grid, s);
        CHECK(H.valid, "%s host reference refused its own data", st.name);
        stats_of(H);
        run_cast_site(st.name, s, src, grid, H, &dig);
        if (strcmp(st.name, "H4") == 0) {
            int dmin = 99, dmax = -99;
            ll act = 0;
            for (ll ti = 0; ti < H.g.n_t; ++ti) {
                if (!H.nzv[ti]) continue;
                dmin = std::min(dmin, H.eb[ti] - H.grid[ti]);
                dmax = std::max(dmax, H.eb[ti] - H.grid[ti]);
                ++act;
            }
            printf("B3_CUDA H4 x_op_final^T active=%lld delta=[%d,%d] window=[-8,9]\n", act, dmin, dmax);
            CHECK(act > 0 && dmin >= -8 && dmax <= 9 && dmax >= 8, "H4 delta [%d, %d] off [-8, 9]", dmin, dmax);
        }
    }
    g_nano_digest = dig.hex();
    printf("B3_CUDA nano_cast sites=%d tiles=%lld groups=%lld elems=%lld inactive=%lld at_floor=%lld at_min126=%lld "
           "t_b_gt_1=%lld is_neg=%lld lb_en=%lld inactive_in_active_row=%lld\n",
           N_SITES, g_cast_tiles, g_cast_groups, g_cast_elems, g_cast_inactive, g_cast_atfloor, g_cast_atmin,
           g_cast_shift_hi, g_cast_isneg, g_cast_lben, g_cast_ina_act);
    CHECK(g_cast_ina_act > 0 && g_cast_lben > 0, "nano coverage: inactive tiles of active rows %lld, lb_en %lld",
          g_cast_ina_act, g_cast_lben);
}

// A non-tight stride layout on 1 site gives the same columns.
void stride_test() {
    const Site& st = SITES[2];  // L3, 2 limbs
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C5701ull, src, grid);
    const TvB3CastShape s = shape_of(st);
    const HCast H = host_cast(src, grid, s);
    const CGeo g = H.g;
    const uint64_t es = (uint64_t)g.n_el + 37, ts = (uint64_t)g.n_t + 5, gs = (uint64_t)g.n_g + 3;
    Dev<u64> w((size_t)g.n_el), ec((size_t)(es * g.ne)), tc((size_t)(ts * g.nt)), gc((size_t)(gs * NGC));
    Dev<int32_t> gr((size_t)g.n_t);
    w.up(src);
    gr.up(grid);
    ec.fill(0xA5);
    tc.fill(0xA5);
    gc.fill(0xA5);
    reset_res();
    int rc = zkml_tv_b3_cast_k17_pack_dev(w.p, gr.p, ec.p, es, tc.p, ts, gc.p, gs, nullptr, nullptr, g_nb->p, g_ob->p,
                                          s, 0, 0);
    CHECK(rc == 0, "stride pack rc=%d", rc);
    Res r = read_res();
    CHECK(r.nb == 0, "stride pack n_bad=%llu", r.nb);
    const auto e = ec.down(), t = tc.down(), gg = gc.down();
    ll m = 0;
    for (int c = 0; c < g.ne; ++c)
        for (ll x = 0; x < g.n_el; ++x) m += e[(size_t)(c * es + x)] != H.ec[(size_t)(c * g.n_el + x)];
    for (int c = 0; c < g.nt; ++c)
        for (ll x = 0; x < g.n_t; ++x) m += t[(size_t)(c * ts + x)] != H.tc[(size_t)(c * g.n_t + x)];
    for (int c = 0; c < NGC; ++c)
        for (ll x = 0; x < g.n_g; ++x) m += gg[(size_t)(c * gs + x)] != H.gc[(size_t)(c * g.n_g + x)];
    CHECK(m == 0, "stride layout mismatches=%lld", m);
    reset_res();
    rc = zkml_tv_b3_cast_k17_check_dev(w.p, gr.p, ec.p, es, tc.p, ts, gc.p, gs, nullptr, nullptr, g_nb->p, nullptr, s,
                                       0, 0);
    CHECK(rc == 0, "stride check rc=%d", rc);
    r = read_res();
    CHECK(r.nb == 0, "stride check n_bad=%llu", r.nb);
    printf("B3_CUDA stride_layout estride=+37 tstride=+5 gstride=+3 mismatches=%lld\n", m);
}

// ---- Crafted edge site: -126 clamp, ties, single zero, |w| = 2^B, zero row

struct Crafted {
    TvB3CastShape s{};
    std::vector<u64> src;
    std::vector<int32_t> grid;
    ll tie_x = -1, tie_neg_x = -1;  // elements at a midpoint next to an odd code
};

Crafted crafted_1limb() {
    Crafted c;
    c.s.rows = 8;
    c.s.k = 256;
    c.s.tile = 128;
    c.s.wgrad = 0;
    c.s.group_rows = 1;
    c.s.b_bits = 24;
    const ll k = 256;
    std::vector<ll> W((size_t)(8 * k), 0);
    c.grid.assign(16, 0);
    // row 0: tiny values, grid -125: both tiles at -126 (at_min126, fl -132)
    c.grid[0] = c.grid[1] = -125;
    for (int u = 0; u < 128; ++u) {
        W[(size_t)u] = (u % 17) - 8;
        W[(size_t)(128 + u)] = (u % 5) - 2;
    }
    // row 1: grid -125: tile 0 at -126 (at_min126, not floor), tile 1 at -123
    c.grid[2] = c.grid[3] = -125;
    W[(size_t)(k + 3)] = 3;
    W[(size_t)(k + 128 + 9)] = -1024;
    // row 2: grid 0, tile 0 at e = 10 (s_w = t_b = 1): midpoints 1088
    // (0x38|0x39), 1216 (0x39|0x3A), 1 and 3 (subnormal ties), -1 (single
    // zero); tile 1 empty
    W[(size_t)(2 * k + 0)] = 458752;
    W[(size_t)(2 * k + 1)] = 1088;
    W[(size_t)(2 * k + 2)] = -1088;
    W[(size_t)(2 * k + 3)] = 1216;
    W[(size_t)(2 * k + 4)] = 1;
    W[(size_t)(2 * k + 5)] = 3;
    W[(size_t)(2 * k + 6)] = -1;
    W[(size_t)(2 * k + 7)] = 458751;
    c.tie_x = 2 * k + 1;
    c.tie_neg_x = 2 * k + 2;
    // row 3: |w| = 2^24 = 2^B; tile 1 small, raised to the floor
    W[(size_t)(3 * k + 5)] = 1ll << 24;
    for (int u = 0; u < 128; ++u) W[(size_t)(3 * k + 128 + u)] = (u * 37) % 1000 - 500;
    // row 4: zero row (row_nz = 0)
    // row 5: equal magnitudes (argmax tie: the first wins)
    for (int u = 0; u < 256; ++u) W[(size_t)(5 * k + u)] = (u & 1) ? -7 : 7;
    // row 6: negative max (sig = 1)
    W[(size_t)(6 * k + 10)] = -(1ll << 20);
    W[(size_t)(6 * k + 11)] = (1ll << 20) - 1;
    W[(size_t)(6 * k + 200)] = 12345;
    // row 7: one nonzero per tile
    W[(size_t)(7 * k + 127)] = 99;
    W[(size_t)(7 * k + 128)] = -(1ll << 23);
    for (int t = 8; t < 16; ++t) c.grid[t] = t == 14 ? 3 : 0;
    c.src.resize(W.size());
    for (size_t i = 0; i < W.size(); ++i) c.src[i] = hfe(W[i]);
    return c;
}

Crafted crafted_2limb() {
    Crafted c;
    c.s.rows = 4;
    c.s.k = 256;
    c.s.tile = 128;
    c.s.wgrad = 0;
    c.s.group_rows = 2;
    c.s.b_bits = 48;
    const ll k = 256;
    std::vector<ll> W((size_t)(4 * k), 0);
    c.grid.assign(8, -5);
    // row 0: |w| = 2^48 (delta = 40, t_b = 2^30), midpoints at t_b scale
    const ll tb = 1ll << 30;
    W[0] = 1ll << 48;
    W[1] = (512 + 576) * tb;      // 0x38|0x39 midpoint at t_b
    W[2] = -(576 + 640) * tb;     // 0x39|0x3A midpoint
    W[3] = (512 + 576) * tb + 1;  // just above the midpoint
    W[4] = tb;                    // 0|1 midpoint: rounds to 0
    W[5] = 3 * tb;                // 1|2 midpoint: rounds to 2
    for (int u = 0; u < 128; ++u) W[(size_t)(128 + u)] = (ll)(u * 1000003) * (u & 1 ? -1 : 1);
    // row 1: same group as row 0, small values raised to the group floor
    for (int u = 0; u < 256; ++u) W[(size_t)(k + u)] = (u * 7919) % 100000 - 50000;
    // rows 2-3: second group, mixed levels
    for (int u = 0; u < 256; ++u) {
        W[(size_t)(2 * k + u)] = ((ll)u << 30) - (1ll << 37);
        W[(size_t)(3 * k + u)] = (u % 3) ? ((ll)u << 20) : -((ll)u << 21);
    }
    c.src.resize(W.size());
    for (size_t i = 0; i < W.size(); ++i) c.src[i] = hfe(W[i]);
    return c;
}

// 2 limbs, every tile is_neg: delta -8 (s_w = 2^18) on row 0, -2 and -7
// on row 1.
Crafted crafted_neg_delta() {
    Crafted c;
    c.s.rows = 2;
    c.s.k = 256;
    c.s.tile = 128;
    c.s.wgrad = 0;
    c.s.group_rows = 1;
    c.s.b_bits = 48;
    const ll k = 256;
    std::vector<ll> W((size_t)(2 * k), 0);
    c.grid.assign(4, 0);
    for (int u = 0; u < 256; ++u) W[(size_t)u] = (u % 3) - 1;
    W[0] = 1;
    for (int u = 0; u < 128; ++u) {
        W[(size_t)(k + u)] = (u * 37) % 201 - 100;
        W[(size_t)(k + 128 + u)] = (u % 7) - 3;
    }
    W[(size_t)k] = 100;
    c.src.resize(W.size());
    for (size_t i = 0; i < W.size(); ++i) c.src[i] = hfe(W[i]);
    return c;
}

void crafted_parity() {
    Sha256 dig;
    for (int which = 0; which < 3; ++which) {
        const Crafted c = which == 0 ? crafted_1limb() : which == 1 ? crafted_2limb() : crafted_neg_delta();
        const HCast H = host_cast(c.src, c.grid, c.s);
        const char* nm = which == 0 ? "crafted_1limb" : which == 1 ? "crafted_2limb" : "crafted_neg_delta";
        CHECK(H.valid, "%s host reference refused its own data", nm);
        run_cast_site(nm, c.s, c.src, c.grid, H, &dig);
        int atm = 0, atf = 0, ina = 0, sig = 0, rz = 0;
        for (ll ti = 0; ti < H.g.n_t; ++ti) {
            atm += H.nzv[ti] && H.eb[ti] == -126;
            atf += H.nzv[ti] && H.eb[ti] == H.efl[ti >> H.g.gtsh];
            ina += !H.nzv[ti];
            sig += H.T(TC_SIG, ti) == 1;
        }
        const HCast& Hm = H;
        for (ll gi = 0; gi < H.g.n_g; ++gi) rz += !H.rnz[gi];
        if (which == 0) {
            CHECK(atm >= 3 && ina >= 3 && rz == 1, "crafted_1limb coverage atm=%d inactive=%d zero_rows=%d", atm, ina,
                  rz);
            CHECK(Hm.E(EC_CODE, c.tie_x) == 0x38 && Hm.E(EC_CODE, c.tie_neg_x) == 0xB8, "crafted tie codes %#llx %#llx",
                  (unsigned long long)Hm.E(EC_CODE, c.tie_x), (unsigned long long)Hm.E(EC_CODE, c.tie_neg_x));
            CHECK(Hm.E(EC_CODE, 2 * 256 + 3) == 0x3A && Hm.E(EC_CODE, 2 * 256 + 4) == 0 &&
                      Hm.E(EC_CODE, 2 * 256 + 5) == 0x02 && Hm.E(EC_CODE, 2 * 256 + 6) == 0,
                  "crafted tie-to-even codes");
            CHECK(Hm.arg[10] == 0 && Hm.T(TC_SIG, 12) == 1, "crafted argmax tie / sign");
        } else if (which == 1) {
            CHECK(Hm.T(TC_TB, 0) == (1ull << 30) && Hm.E(EC_CODE, 1) == 0x38 && Hm.E(EC_CODE, 2) == 0xBA &&
                      Hm.E(EC_CODE, 3) == 0x39 && Hm.E(EC_CODE, 4) == 0 && Hm.E(EC_CODE, 5) == 0x02,
                  "crafted_2limb t_b=2^30 midpoint codes");
        } else {
            int ng = 0;
            for (ll ti = 0; ti < H.g.n_t; ++ti) ng += Hm.T(TC_INEG, ti) == 1;
            const int lt2 = ec_ltop(2);
            CHECK(ng == 4 && Hm.T(TC_DEFF, 0) == 0 && Hm.T(TC_DEFF, 2) == 6 && Hm.T(TC_DEFF, 3) == 1 &&
                      Hm.T(TC_SW, 0) == (1ull << 18) && Hm.T(TC_TB, 0) == 1,
                  "crafted_neg_delta is_neg=%d delta_eff %llu %llu %llu", ng, (unsigned long long)Hm.T(TC_DEFF, 0),
                  (unsigned long long)Hm.T(TC_DEFF, 2), (unsigned long long)Hm.T(TC_DEFF, 3));
            CHECK(Hm.E(EC_CODE, 0) == 0x78 && Hm.E(EC_LLO, 0) == 8192 && Hm.E(lt2, 0) == (1ull << 23) + 1,
                  "crafted_neg_delta x=0 code %#llx l_lo %llu l_top %llu", (unsigned long long)Hm.E(EC_CODE, 0),
                  (unsigned long long)Hm.E(EC_LLO, 0), (unsigned long long)Hm.E(lt2, 0));
            CHECK(Hm.W[3] == -1 && Hm.E(lt2, 3) == hfe(-1 + (1ll << 23)), "crafted_neg_delta w=-1 l_top %llu",
                  (unsigned long long)Hm.E(lt2, 3));
        }
        printf("B3_CUDA %s tiles=%lld at_min126=%d at_floor=%d inactive=%d zero_groups=%d signed=%d\n", nm, H.g.n_t,
               atm, atf, ina, rz, sig);
    }
    g_crafted_digest = dig.hex();
}

// L14/L15 gsc_raw at the window edge |w| = 2^48 + 2^30: delta_eff = 48 = B,
// t_b = 2^30, code 0x78 / 0xF8; pack == host and both checks accept.
int g_window_pass = 0, g_window_total = 0;
void window_test() {
    for (const char* nm : {"L14", "L15"}) {
        const int k = site_idx(nm);
        const Site& st = SITES[k];
        std::vector<u64> src;
        std::vector<int32_t> grid;
        gen_site(st, 0xB3C0000ull + (uint64_t)k, src, grid);
        const TvB3CastShape s = shape_of(st);
        const CGeo g = geo_of(s);
        const ll x1 = g.k / 2 + 5;
        src[0] = LIM48;
        src[(size_t)(st.wgrad ? x1 * g.rows + 1 : g.k + x1)] = P - LIM48;
        const HCast H = host_cast(src, grid, s);
        const ll bad0 = g_bad;
        CHECK(H.valid, "%s window host reference refused", nm);
        const ll t1 = g.b_k + (x1 >> g.tsh);
        const int lt2 = ec_ltop(2);
        bool ok = true;
        for (const ll ti : {0ll, t1}) {
            const ll x = ti == 0 ? 0 : (ti << g.tsh) + (x1 & (s.tile - 1));
            ok &= H.T(TC_DEFF, ti) == 48 && H.T(TC_TB, ti) == (1ull << 30) && H.T(TC_SW, ti) == 1 &&
                  H.T(TC_INEG, ti) == 0 && H.E(EC_CODE, x) == (ti == 0 ? 0x78ull : 0xF8ull) && H.E(EC_OH, x) == 1;
            printf("B3_CUDA window %s tile=%lld delta_eff=%llu t_b=%llu code=%#llx l_top=%llu h_top=%llu\n", nm, ti,
                   (unsigned long long)H.T(TC_DEFF, ti), (unsigned long long)H.T(TC_TB, ti),
                   (unsigned long long)H.E(EC_CODE, x), (unsigned long long)H.E(lt2, x),
                   (unsigned long long)H.E(ec_htop(2), x));
        }
        CHECK(ok, "%s window edge columns", nm);
        char tag[32];
        snprintf(tag, sizeof tag, "%s_window", nm);
        run_cast_site(tag, s, src, grid, H, nullptr);
        ++g_window_total;
        g_window_pass += g_bad == bad0;
    }
    printf("B3_CUDA window_2^48+2^30 %d/%d\n", g_window_pass, g_window_total);
}

// ---- The packer refuses inputs outside its domain (the checker its output)

void pack_refusals() {
    struct Case {
        const char* name;
        int b_bits;
        ll w0;
        u64 raw0;
        int32_t g0, g1;
        ll w1;
        u32 want;
        bool l0_zero;  // tile 0 lower limbs must be 0 (a refused lower bracket)
    };
    const Case cs[] = {
        {"wide_2^B_plus_1", 24, (1ll << 24) + 1, 0, 0, 0, 5, PK_WIDE, false},
        {"wide_2^48+2^30+1", 48, (ll)LIM48 + 1, 0, 0, 0, 5, PK_WIDE, false},
        {"noncanonical_P", 24, 0, P, 0, 0, 5, PK_CANON, false},
        {"grid_out_of_range", 24, 1000, 0, (1 << 20) + 1, 0, 5, PK_GRID, false},
        {"delta_below_-8_at_clamp_126", 24, 5, 0, 200, 200, 3, PK_SHIFT, false},
        {"floor_raise_above_B-8", 24, 1ll << 23, 0, 30, 0, 3, PK_SHIFT, false},
        {"e_raw_clamped_126_saturates", 24, 1ll << 24, 0, 125, 125, 1ll << 23, PK_SAT | PK_LIMB, false},
        {"pl_ge_2^63_at_clamp_126", 48, (1ll << 45) + (1ll << 22), 0, 134, 134, 5, PK_LOWER | PK_LIMB | PK_SAT,
         true},
    };
    int refused = 0, n = 0;
    for (const Case& c : cs) {
        TvB3CastShape s{};
        s.rows = 1;
        s.k = 256;
        s.tile = 128;
        s.group_rows = 1;
        s.b_bits = c.b_bits;
        std::vector<u64> src(256, 0);
        for (int u = 0; u < 256; ++u) src[(size_t)u] = hfe((u % 9) - 4);
        src[0] = c.raw0 ? c.raw0 : hfe(c.w0);
        src[128] = hfe(c.w1);
        std::vector<int32_t> grid = {c.g0, c.g1};
        DCast d(s);
        d.w.up(src);
        d.grid.up(grid);
        reset_res();
        int rc = d.pack(0);
        CHECK(rc == 0, "%s pack rc=%d", c.name, rc);
        Res r = read_res();
        bool ok = r.nb > 0 && (r.ob & c.want) == c.want;
        CHECK(ok, "pack refusal %s n_bad=%llu or=%#x want %#x", c.name, r.nb, r.ob, c.want);
        if (c.l0_zero) {
            const auto tc = d.tc.down();
            const u64 l0 = tc[(size_t)(TC_L0 * d.g.n_t)], l1 = tc[(size_t)(TC_L1 * d.g.n_t)];
            CHECK(l0 == 0 && l1 == 0, "%s refused lower bracket kept l0=%llu l1=%llu", c.name,
                  (unsigned long long)l0, (unsigned long long)l1);
            ok &= l0 == 0 && l1 == 0;
        }
        reset_res();
        rc = d.check(0);
        CHECK(rc == 0, "%s check rc=%d", c.name, rc);
        const Res r2 = read_res();
        CHECK(r2.nb > 0, "checker accepted the packer output of %s (or=%#x)", c.name, r2.ob);
        refused += ok && r2.nb > 0;
        ++n;
        printf("B3_CUDA pack_refusal %s pack_n_bad=%llu pack_or=%#x check_n_bad=%llu check_or=%#x\n", c.name, r.nb,
               r.ob, r2.nb, r2.ob);
    }
    printf("B3_CUDA pack_refusals %d/%d\n", refused, n);
}

// ---- Division parity

void gen_ce(uint64_t seed, ll rows, std::vector<u64>& e) {
    const ll cols = 4096;
    SplitMix r{seed};
    e.assign((size_t)(rows * cols), 0);
    for (ll i = 0; i < rows; ++i) {
        if (i % 61 == 7) {
            e[(size_t)(i * cols + (ll)r.below(cols))] = 1u << 16;  // one-hot: p = 2^24
            continue;
        }
        for (ll c = 0; c < cols; ++c) {
            const int lb = (int)r.below(18);
            e[(size_t)(i * cols + c)] = lb == 17 ? (1u << 16) : (lb ? (r.next() >> (64 - lb)) : 0);
        }
    }
}
void gen_ph(uint64_t seed, std::vector<u64>& e) {
    SplitMix r{seed};
    e.assign((size_t)(4 * 256 * 256), 0);
    for (ll h = 0; h < 4; ++h)
        for (ll q = 0; q < 256; ++q)
            for (ll k = 0; k <= q; ++k) {
                const int lb = 1 + (int)r.below(25);
                e[(size_t)((h * 256 + q) * 256 + k)] = lb == 25 ? (1u << 24) : ((r.next() >> (64 - lb)) | 1ull);
            }
}
TvB3DivShape ce_shape(ll rows) {
    TvB3DivShape s{};
    s.rows = rows;
    s.cols = 4096;
    s.priv_den = 1;
    s.e_bits = 16;
    s.d_bits = 28;
    s.d_top = 5;
    return s;
}
TvB3DivShape ph_shape(ll rows) {
    TvB3DivShape s{};
    s.rows = rows;
    s.cols = 256;
    s.priv_den = 0;
    s.e_bits = 32;
    s.d_bits = 32;
    s.d_top = 9;
    return s;
}

void run_div_site(const char* name, const TvB3DivShape& s, const std::vector<u64>& e, Sha256* dig) {
    const HDiv H = host_div(e, s);
    CHECK(H.valid, "%s host div refused its own data", name);
    DDiv d(s);
    d.e.up(e);
    d.p.fill(0xA5);
    d.cols.fill(0xA5);
    d.den.fill(0xA5);
    d.dinv.fill(0);
    reset_res();
    int rc = d.pack(0);
    CHECK(rc == 0, "%s div pack rc=%d", name, rc);
    Res r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s div pack n_bad=%llu or=%#x", name, r.nb, r.ob);
    const auto p = d.p.down(), cols = d.cols.down(), den = d.den.down(), dinv = d.dinv.down();
    same(p, H.p, "p", name);
    same(cols, H.cols, "cols", name);
    same(den, H.den, "den", name);
    if (s.priv_den) same(dinv, H.dinv, "dinv", name);
    if (dig) {
        dig->vec(p);
        dig->vec(cols);
        dig->vec(den);
        if (s.priv_den) dig->vec(dinv);
    }
    ll pone = 0;
    for (ll i = 0; i < H.g.n; ++i) pone += H.p[(size_t)i] == TWO24;
    reset_res();
    rc = d.check(0);
    CHECK(rc == 0, "%s div check rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s div check n_bad=%llu or=%#x", name, r.nb, r.ob);
    d.e.up(to_mont(e));
    reset_res();
    rc = d.pack(1);
    CHECK(rc == 0, "%s div mont pack rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0, "%s div mont pack n_bad=%llu", name, r.nb);
    same(d.p.down(), to_mont(H.p), "mont p", name);
    same(d.cols.down(), to_mont(H.cols), "mont cols", name);
    same(d.den.down(), to_mont(H.den), "mont den", name);
    if (s.priv_den) same(d.dinv.down(), to_mont(H.dinv), "mont dinv", name);
    reset_res();
    rc = d.check(1);
    CHECK(rc == 0, "%s div mont check rc=%d", name, rc);
    r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "%s div mont check n_bad=%llu or=%#x", name, r.nb, r.ob);
    CHECK(pone > 0, "%s no p = 2^24 element", name);
    printf("B3_CUDA div %s rows=%lld cols=%lld elems=%lld p_one=%lld\n", name, H.g.rows, H.g.cols, H.g.n, pone);
}

void div_parity() {
    Sha256 dig;
    std::vector<u64> e;
    gen_ce(0xB3D1C0ull, 256, e);
    run_div_site("ce_probs_256x4096", ce_shape(256), e, &dig);
    gen_ph(0xB3D194ull, e);
    run_div_site("P_h_4x256x256", ph_shape(1024), e, &dig);
    g_div_digest = dig.hex();
}

// The division pack's P_h buffer feeds the L13 cast pack and check in place:
// per head 256 keys x 256 queries (wgrad view), grid -24, 1 limb, both modes.
int g_handoff_pass = 0, g_handoff_total = 0;
void div_l13_handoff() {
    std::vector<u64> e;
    gen_ph(0xB3D194ull, e);
    const TvB3DivShape ds = ph_shape(1024);
    const HDiv HD = host_div(e, ds);
    CHECK(HD.valid, "handoff host div refused");
    TvB3CastShape s{};
    s.rows = 256;
    s.k = 256;
    s.tile = 128;
    s.wgrad = 1;
    s.group_rows = 1;
    s.b_bits = 24;
    const CGeo g = geo_of(s);
    const std::vector<int32_t> grid((size_t)g.n_t, -24);
    DDiv dd(ds);
    DCast dc(s);
    dc.grid.up(grid);
    ll top_tiles = 0;
    for (int mont = 0; mont < 2; ++mont) {
        dd.e.up(mont ? to_mont(e) : e);
        reset_res();
        int rc = dd.pack(mont);
        Res r = read_res();
        CHECK(rc == 0 && r.nb == 0, "handoff div pack mont=%d rc=%d n_bad=%llu", mont, rc, r.nb);
        for (int h = 0; h < 4; ++h) {
            const ll bad0 = g_bad;
            char nm[48];
            snprintf(nm, sizeof nm, "div_to_L13_h%d_mont%d", h, mont);
            const std::vector<u64> src(HD.p.begin() + (size_t)h * 65536, HD.p.begin() + (size_t)(h + 1) * 65536);
            const HCast H = host_cast(src, grid, s);
            CHECK(H.valid, "%s host cast refused", nm);
            const u64* pw = dd.p.p + (size_t)h * 65536;
            dc.ec.fill(0xA5);
            dc.tc.fill(0xA5);
            dc.gc.fill(0xA5);
            reset_res();
            rc = zkml_tv_b3_cast_k17_pack_dev(pw, dc.grid.p, dc.ec.p, g.n_el, dc.tc.p, g.n_t, dc.gc.p, g.n_g, nullptr,
                                              nullptr, g_nb->p, g_ob->p, s, mont, 0);
            r = read_res();
            CHECK(rc == 0 && r.nb == 0 && r.ob == 0, "%s pack rc=%d n_bad=%llu or=%#x", nm, rc, r.nb, r.ob);
            const auto ec = dc.ec.down(), tc = dc.tc.down(), gc = dc.gc.down();
            same(ec, mont ? to_mont(H.ec) : H.ec, "ecols", nm);
            same(tc, mont ? to_mont(H.tc) : H.tc, "tcols", nm);
            same(gc, mont ? to_mont(H.gc) : H.gc, "gcols", nm);
            reset_res();
            rc = zkml_tv_b3_cast_k17_check_dev(pw, dc.grid.p, dc.ec.p, g.n_el, dc.tc.p, g.n_t, dc.gc.p, g.n_g, nullptr,
                                               nullptr, g_nb->p, g_ob->p, s, mont, 0);
            r = read_res();
            CHECK(rc == 0 && r.nb == 0 && r.ob == 0, "%s check rc=%d n_bad=%llu or=%#x", nm, rc, r.nb, r.ob);
            for (ll ti = 0; ti < g.n_t; ++ti) top_tiles += mont == 0 && H.T(TC_VB, ti) == TWO24;
            if (h == 0 && mont == 0) {
                const ll nt = g.n_t, ne = g.n_el;
                const u64 inv = tc[(size_t)(TC_INV_VB * nt)];
                const bool edge = tc[(size_t)(TC_VB * nt)] == TWO24 && tc[(size_t)(TC_DEFF * nt)] == 24 &&
                                  tc[(size_t)(TC_SW * nt)] == 1 && tc[(size_t)(TC_TB * nt)] == 64 &&
                                  tc[(size_t)(TC_EB * nt)] == hfe(-8) && tc[(size_t)(TC_L0 * nt)] == 2097151 &&
                                  ec[(size_t)(EC_CODE * ne)] == 0x78 && ec[(size_t)(EC_OH * ne)] == 1 &&
                                  ec[(size_t)(ec_ltop(1) * ne)] == 524288 && ec[(size_t)(ec_htop(1) * ne)] == 1048576 &&
                                  tc[(size_t)(TC_LB_EN * nt)] == 1 && tc[(size_t)(TC_ABS_VB * nt)] == TWO24 &&
                                  tc[(size_t)(TC_FS * nt)] == 6 && tc[(size_t)(TC_RMO * nt)] == 1 &&
                                  hmul(TWO24, inv) == 1;
                printf("B3_CUDA handoff edge P_h=2^24 delta_eff=%llu t_b=%llu code=%#llx l_top=%llu h_top=%llu "
                       "l0=%llu lb_en=%llu abs_vb=%llu fs=%llu inv_vb=%#llx\n",
                       (unsigned long long)tc[(size_t)(TC_DEFF * nt)], (unsigned long long)tc[(size_t)(TC_TB * nt)],
                       (unsigned long long)ec[(size_t)(EC_CODE * ne)],
                       (unsigned long long)ec[(size_t)(ec_ltop(1) * ne)],
                       (unsigned long long)ec[(size_t)(ec_htop(1) * ne)], (unsigned long long)tc[(size_t)(TC_L0 * nt)],
                       (unsigned long long)tc[(size_t)(TC_LB_EN * nt)], (unsigned long long)tc[(size_t)(TC_ABS_VB * nt)],
                       (unsigned long long)tc[(size_t)(TC_FS * nt)], (unsigned long long)inv);
                CHECK(edge, "%s P_h = 2^24 edge columns", nm);
            }
            ++g_handoff_total;
            g_handoff_pass += g_bad == bad0;
        }
    }
    CHECK(top_tiles >= 4, "handoff: %lld tiles with v_b = 2^24", top_tiles);
    printf("B3_CUDA div_l13_handoff %d/%d tiles_vb_2^24=%lld\n", g_handoff_pass, g_handoff_total, top_tiles);
}

// ---- Malicious-prover controls (each forged witness is adversarially
// consistent: the exact flag word is the single targeted check)

struct Verdict {
    unsigned long long nb = 0;
    u32 ob = 0;
    std::vector<u32> tf, gf, rf;
};
Verdict check_cast_wit(const HCast& W) {
    DCast d(W.s);
    d.upload_wit(W);
    reset_res();
    const int rc = d.check(0);
    CHECK(rc == 0, "forged check rc=%d", rc);
    const Res r = read_res();
    Verdict v;
    v.nb = r.nb;
    v.ob = r.ob;
    v.tf = d.tf.down();
    v.gf = d.gf.down();
    return v;
}
Verdict check_div_wit(const HDiv& W) {
    DDiv d(W.s);
    d.upload_wit(W);
    reset_res();
    const int rc = d.check(0);
    CHECK(rc == 0, "forged div check rc=%d", rc);
    const Res r = read_res();
    Verdict v;
    v.nb = r.nb;
    v.ob = r.ob;
    v.rf = d.rf.down();
    return v;
}

int g_ctrl_total = 0, g_ctrl_refused = 0;
void control(const char* name, const Verdict& v, u32 want, unsigned long long want_nb) {
    const bool refused = v.nb > 0;
    const bool exact = v.ob == want && (want_nb == 0 || v.nb == want_nb);
    printf("B3_CONTROL %s refused=%d n_bad=%llu flags=%#x want=%#x\n", name, refused ? 1 : 0, v.nb, v.ob, want);
    CHECK(refused, "control %s ACCEPTED (flags=%#x)", name, v.ob);
    CHECK(exact, "control %s flags=%#x n_bad=%llu want %#x n_bad=%llu", name, v.ob, v.nb, want, want_nb);
    ++g_ctrl_total;
    g_ctrl_refused += refused;
}

// Element limbs of the forger for code c at x (adj as given).
void forge_limbs(HCast& F, ll x, ll w, ll sw, ll tb, int code, bool adj) {
    ll lo, hi, la, ha;
    h_fiber(code, lo, hi, la, ha);
    if (!adj) la = ha = 0;
    const hi128 y = (hi128)sw * w, l = y - ((hi128)lo * tb + la), h = ((hi128)hi * tb - ha) - y;
    const int limbs = F.g.limbs;
    F.E(EC_CODE, x) = (u64)code;
    if (limbs == 1) {
        F.E(ec_ltop(1), x) = hfe128(l);
        F.E(ec_htop(1), x) = hfe128(h);
    } else if (F.T(TC_INEG, x >> F.g.tsh) == 1) {
        F.E(EC_LLO, x) = hfe128(l);
        F.E(ec_ltop(2), x) = hfe(w + (1ll << 23));
        F.E(EC_HLO, x) = (u64)(h & (hi128)M24);
        F.E(ec_htop(2), x) = hfe128(h >> 24);
    } else {
        F.E(EC_LLO, x) = (u64)(l & (hi128)M24);
        F.E(ec_ltop(2), x) = hfe128(l >> 24);
        F.E(EC_HLO, x) = (u64)(h & (hi128)M24);
        F.E(ec_htop(2), x) = hfe128(h >> 24);
    }
}

// F1 (F-cast-bwd): an odd code at a midpoint that RNE gives to the even code.
void control_tie_flip() {
    const Crafted c = crafted_1limb();
    HCast F = host_cast(c.src, c.grid, c.s);
    const ll ti = c.tie_x >> F.g.tsh;
    const ll sw = (ll)F.T(TC_SW, ti), tb = (ll)F.T(TC_TB, ti);
    CHECK(sw == 1 && tb == 1 && F.W[(size_t)c.tie_x] == 1088, "tie setup sw=%lld tb=%lld", sw, tb);
    forge_limbs(F, c.tie_x, 1088, sw, tb, 0x39, false);
    forge_limbs(F, c.tie_neg_x, -1088, sw, tb, 0xB9, false);
    F.as[(size_t)c.tie_x] = F.as[(size_t)c.tie_neg_x] = 0;
    control("F1_cast_midpoint_odd_code", check_cast_wit(F), CF_FINAL, 1);
}

// F2 (F-scale-bwd): e_floor + 1 with no tile attaining the new e_floor + 6;
// every other cell is re-derived at the forged floor.
void control_floor_plus1() {
    const Site& st = SITES[0];  // L1
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull, src, grid);
    const HCast H = host_cast(src, grid, shape_of(st));
    for (ll gi = 0; gi < H.g.n_g; ++gi) {
        if (!H.rnz[gi]) continue;
        HCast F = H;
        const int fl = H.efl[gi] + 1;
        ll rmo_ti = -1;
        for (ll ti = gi * H.g.ntg; ti < (gi + 1) * H.g.ntg; ++ti) {
            if (H.rmo[ti]) rmo_ti = ti;
            h_tile(F, ti, std::max(H.eb[ti], fl), fl, H.rmo[ti] != 0);
        }
        if (!F.valid || rmo_ti < 0) continue;
        F.G(GC_EFLOOR, gi) = hfe(fl);
        const Verdict v = check_cast_wit(F);
        control("F2_scale_floor_plus1_unattained", v, CF_RMO_ATT, 1);
        CHECK(v.tf[(size_t)rmo_ti] == CF_RMO_ATT, "F2 flag on the old max tile %#x", v.tf[(size_t)rmo_ti]);
        return;
    }
    CHECK(false, "F2: no group gave an otherwise consistent forgery");
}

// F6 (extra): a nonzero tile claimed inactive (codes zeroed, w kept).
void control_nz_drop() {
    const Site& st = SITES[2];  // L3
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0002ull, src, grid);
    HCast F = host_cast(src, grid, shape_of(st));
    for (ll ti = 0; ti < F.g.n_t; ++ti) {
        if (!F.nzv[ti] || F.rmo[ti]) continue;
        F.nzv[ti] = 0;
        h_tile(F, ti, 0, 0, false);
        control("F6_nz_drop_tile_zeroing", check_cast_wit(F), CF_INACTIVE, 1);
        return;
    }
}

// F7 (F-cast-bwd 3): s_w = 2^96 = -1 mod p flips the sign of every code; limbs
// swap, sig flips and abs_vb = (1 - 2 sig) v_b follows (so s_w abs_vb and the
// lower bracket are unchanged): only the ShiftPair table refuses it.
void control_shift_wrap() {
    const Site& st = SITES[0];  // L1
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull, src, grid);
    HCast F = host_cast(src, grid, shape_of(st));
    CHECK(hpow(2, 96) == P - 1, "2^96 != -1 mod p");
    for (ll ti = 0; ti < F.g.n_t; ++ti) {
        if (!F.nzv[ti] || F.T(TC_SW, ti) != 1) continue;
        F.T(TC_SW, ti) = hpow(2, 96);
        F.T(TC_SIG, ti) ^= 1;
        const u64 ab = P - F.T(TC_ABS_VB, ti);
        F.T(TC_ABS_VB, ti) = ab;
        F.T(TC_INV_VB, ti) = hinv(ab);
        const int lt_ = ec_ltop(1), ht_ = ec_htop(1);
        for (int u = 0; u < F.s.tile; ++u) {
            const ll x = (ti << F.g.tsh) + u;
            const u64 c = F.E(EC_CODE, x);
            F.E(EC_CODE, x) = c ? c ^ 0x80 : 0;
            std::swap(F.E(lt_, x), F.E(ht_, x));
        }
        control("F7_shiftpair_2^96_sign_flip", check_cast_wit(F), CF_SHIFT, 1);
        return;
    }
    CHECK(false, "F7: no tile with s_w = 1");
}

// F8 (wrap-kill): w = (p - 1) / 2^18 on a delta = -8 tile gives s_w w = -1,
// inside code 0's fiber; l_top = 0 keeps every range, only is_neg refuses.
void control_wrap_kill() {
    const Crafted c = crafted_neg_delta();
    HCast F = host_cast(c.src, c.grid, c.s);
    const ll x = 5;
    const u64 wa = (P - 1) >> 18;
    CHECK(wa == 70368744161280ull && hmul(1ull << 18, wa) == P - 1, "F8 w_attack=%llu", (unsigned long long)wa);
    CHECK(F.T(TC_INEG, 0) == 1 && F.T(TC_SW, 0) == (1ull << 18) && F.T(TC_TB, 0) == 1 && F.E(EC_OH, x) == 0,
          "F8 setup");
    ll lo, hi, la, ha;
    h_fiber(0, lo, hi, la, ha);
    CHECK(-1 - (lo + la) == 0 && (hi - ha) + 1 == 2, "F8 code 0 fiber (%lld %lld %lld %lld)", lo, hi, la, ha);
    F.src[(size_t)x] = wa;
    F.E(EC_CODE, x) = 0;
    F.E(EC_LLO, x) = 0;
    F.E(ec_ltop(2), x) = 0;
    F.E(EC_HLO, x) = 2;
    F.E(ec_htop(2), x) = 0;
    control("F8_is_neg_wrap_kill_w_attack", check_cast_wit(F), CF_FINAL, 1);
}

// F9 (sentinel): an inactive tile keyed by the real row 18 (s_w = t_b = 1)
// with matching element limbs; only (1 - nz) (delta_eff - 63) = 0 refuses.
void control_sentinel() {
    const int k = site_idx("L4");
    const Site& st = SITES[k];
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull + (uint64_t)k, src, grid);
    HCast F = host_cast(src, grid, shape_of(st));
    for (ll ti = 0; ti < F.g.n_t; ++ti) {
        if (F.nzv[ti]) continue;
        F.T(TC_DEFF, ti) = 18;
        F.T(TC_SW, ti) = 1;
        F.T(TC_TB, ti) = 1;
        F.T(TC_INEG, ti) = 0;
        for (int u = 0; u < F.s.tile; ++u) forge_limbs(F, (ti << F.g.tsh) + u, 0, 1, 1, 0, true);
        control("F9_inactive_delta_eff_not_63", check_cast_wit(F), CF_SHIFT, 1);
        return;
    }
    CHECK(false, "F9: no inactive tile");
}

// F10 (F-scale-bwd (2)(f), B3-OC1): an all-zero tile of a zero row claimed
// active at e_b = -126 (at_min126, so lb_en = 0, v_b = abs_vb = 0) with fs = 6
// marks the row active; every other gate holds: only abs_vb inv_vb = nz
// refuses.
void control_zero_tile_active() {
    Crafted c = crafted_1limb();
    c.grid[8] = c.grid[9] = -120;  // row 4 is all zeros: no honest tile reads it
    HCast F = host_cast(c.src, c.grid, c.s);
    const ll ti = 8, gi = 4;
    CHECK(F.valid && !F.rnz[gi] && !F.nzv[ti] && !F.nzv[ti + 1] && check_cast_wit(F).nb == 0, "F10 honest setup");
    const u64 sw = 1ull << 16, tb = 1;
    F.T(TC_SW, ti) = sw;
    F.T(TC_TB, ti) = tb;
    F.T(TC_EB, ti) = hfe(-126);
    F.T(TC_NZ, ti) = 1;
    F.T(TC_TMUL, ti) = 1ull << POW_FS_MAX;
    F.T(TC_RMO, ti) = 1;
    F.T(TC_ATM, ti) = 1;
    F.T(TC_DEFF, ti) = hfe(-126 - (-120) + 8);
    F.T(TC_FS, ti) = (u64)POW_FS_MAX;
    F.G(GC_EFLOOR, gi) = hfe(-126 - POW_FS_MAX);
    F.G(GC_ROWNZ, gi) = 1;
    for (int u = 0; u < F.s.tile; ++u) {
        const ll x = (ti << F.g.tsh) + u;
        forge_limbs(F, x, 0, (ll)sw, (ll)tb, 0, true);
        F.E(EC_OH, x) = u == 0;
    }
    CHECK(F.T(TC_SIG, ti) == 0 && F.T(TC_VB, ti) == 0 && F.T(TC_LB_EN, ti) == 0 && F.T(TC_ABS_VB, ti) == 0 &&
              F.T(TC_INV_VB, ti) == 0 && F.T(TC_DEFF, ti) == 2,
          "F10 forged zero columns");
    const Verdict v = check_cast_wit(F);
    control("F10_scale_zero_tile_active_B3_OC1", v, CF_INV_VB, 1);
    CHECK(v.tf[(size_t)ti] == CF_INV_VB && v.tf[(size_t)ti + 1] == 0 && v.gf[(size_t)gi] == 0,
          "F10 flags tile %#x next %#x group %#x", v.tf[(size_t)ti], v.tf[(size_t)ti + 1], v.gf[(size_t)gi]);
}

// F11 (P1-2): sig = (1 - X v_b^-1) / 2 gives abs_vb = (1 - 2 sig) v_b = X for
// any X; at X = |v_b| + 1 the lower bracket and inv_vb read the false
// magnitude and hold, only sig (sig - 1) = 0 refuses.
void control_sig_nonbool() {
    const Site& st = SITES[0];  // L1, 1 limb
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull, src, grid);
    const HCast H = host_cast(src, grid, shape_of(st));
    for (ll ti = 0; ti < H.g.n_t; ++ti) {
        if (!H.nzv[ti] || H.T(TC_LB_EN, ti) != 1) continue;
        const u64 vb = H.T(TC_VB, ti), x = H.T(TC_ABS_VB, ti) + 1;
        const hi128 l = (hi128)x * H.T(TC_SW, ti) - (hi128)LOWER_K * H.T(TC_TB, ti) - 1;
        if (l < 0 || l >= (hi128)TWO24) continue;
        HCast F = H;
        const u64 sg = hmul(hsub(1, hmul(x, hinv(vb))), hinv(2));
        F.T(TC_SIG, ti) = sg;
        F.T(TC_ABS_VB, ti) = x;
        F.T(TC_INV_VB, ti) = hinv(x);
        F.T(TC_L0, ti) = (u64)l;
        CHECK(sg > 1 && hmul(hsub(1, hadd(sg, sg)), vb) == x, "F11 sig=%llu", (unsigned long long)sg);
        control("F11_scale_sig_non_boolean", check_cast_wit(F), CF_BOOL, 1);
        return;
    }
    CHECK(false, "F11: no lb_en tile");
}

// F12 (F-scale-bwd (6)): fs = e_b - e_floor - 1 on an active tile off the
// floor picks tile_mul = 2^fs; the power table and the at_floor and
// row_max_oh gates hold, only fs - nz (e_b - e_floor) = 0 refuses.
void control_fs_key() {
    const Site& st = SITES[0];  // L1
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull, src, grid);
    const HCast H = host_cast(src, grid, shape_of(st));
    for (ll ti = 0; ti < H.g.n_t; ++ti) {
        const int sl = H.eb[ti] - H.efl[ti >> H.g.gtsh];
        if (!H.nzv[ti] || H.rmo[ti] || sl < 1) continue;
        HCast F = H;
        F.T(TC_FS, ti) = (u64)(sl - 1);
        F.T(TC_TMUL, ti) = 1ull << (sl - 1);
        control("F12_scale_fs_off_definition", check_cast_wit(F), CF_FS, 1);
        return;
    }
    CHECK(false, "F12: no tile above its floor");
}

// F13 (F-cast-bwd (7)): e_b + 1 on a tile with at_floor = at_min126 = 0
// fails the honest lower bracket; lb_en = 0 makes it vacuous and every other
// column is re-derived at e_b + 1: only lb_en's definition refuses.
void control_lb_en_lift() {
    const Site& st = SITES[0];  // L1, B = 24
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull, src, grid);
    const HCast H = host_cast(src, grid, shape_of(st));
    for (ll ti = 0; ti < H.g.n_t; ++ti) {
        const int fl = H.efl[ti >> H.g.gtsh], e = H.eb[ti] + 1;
        if (!H.nzv[ti] || H.rmo[ti] || H.T(TC_LB_EN, ti) != 1 || e - fl > POW_FS_MAX || e > 126 ||
            e - H.grid[ti] > st.b_bits - 8)
            continue;
        HCast F = H;
        F.valid = true;
        h_tile(F, ti, e, fl, false);
        CHECK(!F.valid && F.T(TC_L0, ti) == 0, "F13: the lifted e_b passed the honest lower bracket");
        F.T(TC_LB_EN, ti) = 0;
        control("F13_cast_lb_en_off_definition_lifted_e_b", check_cast_wit(F), CF_LB_DEF, 1);
        return;
    }
    CHECK(false, "F13: no liftable tile");
}

// C1 (completeness, B3-OC1 and P0-3): causal L13 keys k >= 128 have no query
// in tile 0, so the row is active with an inactive tile and e_floor != 0;
// fs = 0 meets (0, 0, 0) and abs_vb inv_vb = nz = 0, so the checker accepts.
int g_complete_pass = 0;
void control_completeness() {
    std::vector<u64> e;
    gen_ph(0xB3D194ull, e);
    const HDiv HD = host_div(e, ph_shape(1024));
    TvB3CastShape s{};
    s.rows = 256;
    s.k = 256;
    s.tile = 128;
    s.wgrad = 1;
    s.group_rows = 1;
    s.b_bits = 24;
    const CGeo g = geo_of(s);
    const std::vector<int32_t> grid((size_t)g.n_t, -24);
    const std::vector<u64> src(HD.p.begin(), HD.p.begin() + 65536);
    const HCast H = host_cast(src, grid, s);
    ll n = 0;
    int fmin = 0, fmax = -999;
    for (ll ti = 0; ti < g.n_t; ++ti) {
        const ll gi = ti >> g.gtsh;
        if (H.nzv[ti] || !H.rnz[gi] || H.efl[gi] == 0) continue;
        ++n;
        fmin = std::min(fmin, H.efl[gi]);
        fmax = std::max(fmax, H.efl[gi]);
    }
    const Verdict v = check_cast_wit(H);
    const bool ok = HD.valid && H.valid && n == 128 && v.nb == 0 && v.ob == 0;
    printf("B3_COMPLETENESS L13_causal_inactive_tile_active_row tiles=%lld e_floor=[%d,%d] accepted=%d "
           "n_bad=%llu flags=%#x\n",
           n, fmin, fmax, v.nb == 0 ? 1 : 0, v.nb, v.ob);
    CHECK(ok, "completeness: honest inactive tiles of active rows refused (n=%lld n_bad=%llu flags=%#x)", n, v.nb,
          v.ob);
    g_complete_pass += ok;
}

// Division forgeries (ce: private D, 4096 cols; P_h: public D, 256 cols).
HDiv div_instance(bool priv) {
    const ll cols = priv ? 4096 : 256;
    std::vector<u64> e((size_t)(4 * cols), 0);
    SplitMix r{priv ? 0xB3F0C3ull : 0xB3F0F4ull};
    // row 0: D = 2^24 + 1 with e[0] = 0
    {
        const ll n = priv ? 4094 : 254;
        const u64 v = priv ? 4096 : (1ull << 16);
        for (ll c = 1; c <= n; ++c) e[(size_t)c] = v;
        e[(size_t)(cols - 1)] = (1ull << 24) + 1 - (u64)n * v;
    }
    // rows 1-3: moderate D
    for (ll i = 1; i < 4; ++i)
        for (ll c = 0; c < cols; ++c) e[(size_t)(i * cols + c)] = 1 + r.below(priv ? 4096 : 65536);
    return host_div(e, priv ? ce_shape(4) : ph_shape(4));
}

void forge_p(HDiv& F, ll i, hi128 p) { h_div_set(F, i, p); }

void control_div() {
    for (int priv = 1; priv >= 0; --priv) {
        const char* tag = priv ? "ce_probs" : "P_h";
        const HDiv H = div_instance(priv != 0);
        CHECK(H.valid, "%s control instance invalid", tag);
        CHECK(check_div_wit(H).nb == 0, "%s honest control instance refused", tag);
        // F3: quotient wrap p_fake = (D - 1) (2D)^-1 at D = 2^24 + 1, e = 0
        {
            HDiv F = H;
            const u64 d = F.den[0];
            const u64 pf = hmul(d - 1, hinv(hmul(2, d)));
            CHECK(d == (1ull << 24) + 1 && F.e[0] == 0, "%s wrap row setup", tag);
            CHECK(pf == 13834987958198861761ull, "%s p_fake=%llu", tag, (unsigned long long)pf);
            const int pr = F.s.priv_den;
            F.p[0] = pf;
            F.C(DC_RLO, 0) = 1;
            if (pr) F.C(DC_RHI, 0) = 0;
            F.C(dc_slo(pr), 0) = (2 * d - 2) & M24;
            F.C(dc_pone(pr), 0) = 0;
            const u64 rv = hsub(hadd(hmul(1ull << 25, 0), d), hmul(hmul(2, pf), d));
            CHECK(rv == 1, "%s wrap r_val=%llu", tag, (unsigned long long)rv);
            char nm[64];
            snprintf(nm, sizeof nm, "F3_div_quotient_wrap_%s", tag);
            control(nm, check_div_wit(F), DF_QRANGE, 1);
        }
        // F4: p + 1 and p - 1 on an interior quotient of a moderate row
        ll at = -1;
        for (ll i = H.g.cols; i < H.g.n; ++i)
            if (H.p[(size_t)i] >= 1 && H.p[(size_t)i] + 1 < TWO24) {
                at = i;
                break;
            }
        CHECK(at >= 0, "%s no interior quotient", tag);
        if (at >= 0) {
            HDiv F = H;
            forge_p(F, at, (hi128)H.p[(size_t)at] + 1);
            char nm[64];
            snprintf(nm, sizeof nm, "F4_div_p_plus_1_%s", tag);
            control(nm, check_div_wit(F), DF_RRANGE, 1);
            HDiv G = H;
            forge_p(G, at, (hi128)H.p[(size_t)at] - 1);
            snprintf(nm, sizeof nm, "F4_div_p_minus_1_%s", tag);
            control(nm, check_div_wit(G), DF_SRANGE, 1);
        }
        // F5: D = 0 on an all-zero row (D^-1 = 0, p = 0)
        {
            HDiv F = H;
            const ll row = 2, c0 = row * F.g.cols;
            for (ll c = 0; c < F.g.cols; ++c) F.e[(size_t)(c0 + c)] = 0;
            F.den[(size_t)row] = 0;
            F.dinv[(size_t)row] = 0;
            for (ll c = 0; c < F.g.cols; ++c) forge_p(F, c0 + c, 0);
            char nm[64];
            snprintf(nm, sizeof nm, "F5_div_D_zero_%s", tag);
            const Verdict v = check_div_wit(F);
            control(nm, v, DF_DENOM | DF_SRANGE, (unsigned long long)F.g.cols + 1);
            CHECK(v.rf[(size_t)row] == (DF_DENOM | DF_SRANGE), "%s D=0 row flags %#x", tag, v.rf[(size_t)row]);
        }
    }
}

// ---- Tamper sweeps: one tamper per group (cast) or row (div) per class; the
// tampered units must be refused and every other unit stay clean.

enum {
    TC_X_CODE,
    TC_X_LTOP,
    TC_X_EB,
    TC_X_TMUL,
    TC_X_SW,
    TC_X_TB,
    TC_X_VB,
    TC_X_NZ,
    TC_X_RMO,
    TC_X_EFLOOR,
    TC_X_ROWNZ,
    TC_X_W,
    TC_X_GRID,
    TC_X_OH,
    TC_X_SIGN,
    TC_X_DEFF,
    TC_X_INEG,
    TC_X_WWRAP,
    TC_X_LBEN,
    TC_X_ABSVB,
    TC_X_FS,
    TC_X_INV,
    TC_X_N
};
const char* TCX_NAMES[TC_X_N] = {"code+1",   "l_top+1",     "e_b+1",       "tile_mul*2",      "s_w*2",
                                 "t_b*2",    "v_b+1",       "nz=0",        "row_max_oh_move", "e_floor-1",
                                 "row_nz=0", "w+1",         "grid+1",      "oh_move",         "code_sign",
                                 "delta_eff+1", "is_neg_flip", "w_wrap",   "lb_en_flip",      "abs_vb+1",
                                 "fs+1",     "inv_vb+1"};

void cast_tamper_sweep(int site_idx, uint64_t seed, ll* tampered, ll* refused) {
    const Site& st = SITES[site_idx];
    std::vector<u64> src;
    std::vector<int32_t> grid;
    gen_site(st, 0xB3C0000ull + (uint64_t)site_idx, src, grid);
    const HCast H = host_cast(src, grid, shape_of(st));
    const CGeo& g = H.g;
    for (int cls = 0; cls < TC_X_N; ++cls) {
        HCast F = H;
        SplitMix r{seed ^ (0xB37A000ull + (uint64_t)cls)};
        std::vector<char> hit((size_t)g.n_g, 0);
        for (ll gi = 0; gi < g.n_g; ++gi) {
            std::vector<ll> el;
            for (ll ti = gi * g.ntg; ti < (gi + 1) * g.ntg; ++ti) {
                const bool act = H.nzv[ti] != 0;
                bool ok = act;
                if (cls == TC_X_RMO) ok = act && !H.rmo[ti] && H.eb[ti] != H.efl[gi] + 6;
                if (cls == TC_X_EFLOOR || cls == TC_X_ROWNZ) ok = act && H.rmo[ti];
                if (cls == TC_X_INEG) ok = act && g.limbs == 2;
                if (cls == TC_X_WWRAP) ok = act && H.T(TC_SW, ti) >= 2;
                if (ok) el.push_back(ti);
            }
            if (el.empty()) continue;
            const ll ti = el[(size_t)r.below(el.size())];
            const ll i = ti >> g.bksh, t = ti & (g.b_k - 1);
            const int u = (int)r.below((uint64_t)st.tile);
            const ll x = (ti << g.tsh) + u;
            bool done = true;
            switch (cls) {
                case TC_X_CODE: {
                    const u64 c = F.E(EC_CODE, x);
                    if ((c & 0x7F) >= 0x7E) {
                        done = false;
                        break;
                    }
                    F.E(EC_CODE, x) = c + 1;
                    break;
                }
                case TC_X_LTOP: F.E(ec_ltop(g.limbs), x) += 1; break;
                case TC_X_EB: F.T(TC_EB, ti) = hadd(F.T(TC_EB, ti), 1); break;
                case TC_X_TMUL: F.T(TC_TMUL, ti) *= 2; break;
                case TC_X_SW: F.T(TC_SW, ti) *= 2; break;
                case TC_X_TB: F.T(TC_TB, ti) *= 2; break;
                case TC_X_VB: F.T(TC_VB, ti) = hadd(F.T(TC_VB, ti), 1); break;
                case TC_X_NZ: F.T(TC_NZ, ti) = 0; break;
                case TC_X_RMO:
                    for (ll tj = gi * g.ntg; tj < (gi + 1) * g.ntg; ++tj) F.T(TC_RMO, tj) = tj == ti;
                    break;
                case TC_X_EFLOOR: F.G(GC_EFLOOR, gi) = hsub(F.G(GC_EFLOOR, gi), 1); break;
                case TC_X_ROWNZ: F.G(GC_ROWNZ, gi) = 0; break;
                case TC_X_W: {
                    const ll si = F.src_idx(i, (t << g.tsh) + u);
                    F.src[(size_t)si] = hadd(F.src[(size_t)si], 1);
                    break;
                }
                case TC_X_GRID: F.grid[(size_t)ti] += 1; break;
                case TC_X_OH: {
                    int v = -1;
                    for (int q = 0; q < st.tile; ++q) {
                        const ll w0 = H.W[(size_t)(i * g.k + (t << g.tsh) + q)];
                        if (q != H.arg[ti] && w0 != H.W[(size_t)(i * g.k + (t << g.tsh) + H.arg[ti])]) {
                            v = q;
                            break;
                        }
                    }
                    if (v < 0) {
                        done = false;
                        break;
                    }
                    F.E(EC_OH, (ti << g.tsh) + H.arg[ti]) = 0;
                    F.E(EC_OH, (ti << g.tsh) + v) = 1;
                    break;
                }
                case TC_X_SIGN: {
                    int v = -1;
                    for (int q = 0; q < st.tile; ++q)
                        if (H.ec[(size_t)(EC_CODE * g.n_el + (ti << g.tsh) + q)] != 0) {
                            v = q;
                            break;
                        }
                    if (v < 0) {
                        done = false;
                        break;
                    }
                    F.E(EC_CODE, (ti << g.tsh) + v) ^= 0x80;
                    break;
                }
                case TC_X_DEFF: F.T(TC_DEFF, ti) = hadd(F.T(TC_DEFF, ti), 1); break;
                case TC_X_INEG: F.T(TC_INEG, ti) ^= 1; break;
                case TC_X_LBEN: F.T(TC_LB_EN, ti) ^= 1; break;
                case TC_X_ABSVB: F.T(TC_ABS_VB, ti) = hadd(F.T(TC_ABS_VB, ti), 1); break;
                case TC_X_FS: F.T(TC_FS, ti) = hadd(F.T(TC_FS, ti), 1); break;
                case TC_X_INV: F.T(TC_INV_VB, ti) = hadd(F.T(TC_INV_VB, ti), 1); break;
                case TC_X_WWRAP: {
                    // s_w w = -1 mod p at a non-max element with code 0 limbs
                    const ll ua = (ti << g.tsh) + H.arg[ti];
                    const ll xw = ua == x ? (ti << g.tsh) + ((H.arg[ti] + 1) & (st.tile - 1)) : x;
                    const int uw = (int)(xw - (ti << g.tsh));
                    const u64 sw = H.T(TC_SW, ti), tb = H.T(TC_TB, ti);
                    const ll si = F.src_idx(i, (t << g.tsh) + uw);
                    F.src[(size_t)si] = (P - 1) / sw;
                    const hi128 l = (hi128)tb - 1, h = (hi128)tb + 1;
                    F.E(EC_CODE, xw) = 0;
                    F.E(EC_OH, xw) = 0;
                    if (g.limbs == 1) {
                        F.E(ec_ltop(1), xw) = (u64)l;
                        F.E(ec_htop(1), xw) = (u64)h;
                    } else {
                        const bool ng = H.T(TC_INEG, ti) == 1;
                        F.E(EC_LLO, xw) = ng ? (u64)l : (u64)(l & (hi128)M24);
                        F.E(ec_ltop(2), xw) = ng ? 0 : (u64)(l >> 24);
                        F.E(EC_HLO, xw) = (u64)(h & (hi128)M24);
                        F.E(ec_htop(2), xw) = (u64)(h >> 24);
                    }
                    break;
                }
                default: break;
            }
            if (done) hit[(size_t)gi] = 1;
        }
        const Verdict v = check_cast_wit(F);
        ll n_hit = 0, n_ref = 0, clean_bad = 0;
        for (ll gi = 0; gi < g.n_g; ++gi) {
            bool flagged = v.gf[(size_t)gi] != 0;
            for (ll ti = gi * g.ntg; ti < (gi + 1) * g.ntg; ++ti) flagged = flagged || v.tf[(size_t)ti] != 0;
            if (hit[(size_t)gi]) {
                ++n_hit;
                n_ref += flagged;
            } else {
                clean_bad += flagged;
            }
        }
        CHECK(n_ref == n_hit, "%s tamper %s refused %lld of %lld", st.name, TCX_NAMES[cls], n_ref, n_hit);
        CHECK(clean_bad == 0, "%s tamper %s flagged %lld untampered groups", st.name, TCX_NAMES[cls], clean_bad);
        tampered[cls] += n_hit;
        refused[cls] += n_ref;
    }
}

enum { TD_PPLUS, TD_PMINUS, TD_RLO, TD_SLO, TD_PONE, TD_E, TD_DEN, TD_DINV, TD_RHI, TD_N };
const char* TD_NAMES[TD_N] = {"p+1", "p-1", "r_lo+1", "s_lo+1", "p_one_flip", "e+1", "D+1", "D_inv+1", "r_hi+1"};

void div_tamper_sweep(bool priv, ll* tampered, ll* refused) {
    std::vector<u64> e;
    TvB3DivShape s;
    if (priv) {
        gen_ce(0xB3D1C0ull, 256, e);
        s = ce_shape(256);
    } else {
        gen_ph(0xB3D194ull, e);
        s = ph_shape(1024);
    }
    const HDiv H = host_div(e, s);
    for (int cls = 0; cls < TD_N; ++cls) {
        if (!priv && (cls == TD_DINV || cls == TD_RHI)) continue;
        HDiv F = H;
        SplitMix r{0xB3D7A00ull + (uint64_t)cls + (priv ? 100 : 0)};
        std::vector<char> hit((size_t)H.g.rows, 0);
        for (ll row = 0; row < H.g.rows; ++row) {
            ll i = row * H.g.cols + (ll)r.below((uint64_t)H.g.cols);
            const int pr = F.s.priv_den;
            if (cls == TD_PONE) {
                // p_one is free where p - p_one stays in range: flip where
                // it leaves
                ll at = -1;
                for (ll c = 0; c < H.g.cols && at < 0; ++c) {
                    const u64 pv = H.p[(size_t)(row * H.g.cols + c)];
                    if (pv == 0 || pv == TWO24) at = row * H.g.cols + c;
                }
                if (at < 0) continue;
                i = at;
            }
            switch (cls) {
                case TD_PPLUS: forge_p(F, i, (hi128)H.p[(size_t)i] + 1); break;
                case TD_PMINUS: forge_p(F, i, (hi128)H.p[(size_t)i] - 1); break;
                case TD_RLO: F.C(DC_RLO, i) += 1; break;
                case TD_SLO: F.C(dc_slo(pr), i) += 1; break;
                case TD_PONE: F.C(dc_pone(pr), i) ^= 1; break;
                case TD_E: F.e[(size_t)i] += 1; break;
                case TD_DEN: F.den[(size_t)row] += 1; break;
                case TD_DINV: F.dinv[(size_t)row] = hadd(F.dinv[(size_t)row], 1); break;
                case TD_RHI: F.C(DC_RHI, i) += 1; break;
                default: break;
            }
            hit[(size_t)row] = 1;
        }
        const Verdict v = check_div_wit(F);
        ll n_hit = 0, n_ref = 0, clean_bad = 0;
        for (ll row = 0; row < H.g.rows; ++row) {
            if (hit[(size_t)row]) {
                ++n_hit;
                n_ref += v.rf[(size_t)row] != 0;
            } else {
                clean_bad += v.rf[(size_t)row] != 0;
            }
        }
        CHECK(n_ref == n_hit && n_hit > 0, "div %s tamper %s refused %lld of %lld", priv ? "ce" : "P_h", TD_NAMES[cls],
              n_ref, n_hit);
        CHECK(clean_bad == 0, "div tamper %s flagged clean rows %lld", TD_NAMES[cls], clean_bad);
        tampered[cls] += n_hit;
        refused[cls] += n_ref;
    }
}

void tamper_sweeps() {
    ll t[TC_X_N] = {0}, rf[TC_X_N] = {0};
    // L4 and H3: 2 limbs (wgrad); L11 per head; L10 1x64
    for (const char* nm : {"L1", "L4", "L11", "L10", "L29", "H3"}) {
        const int s = site_idx(nm);
        cast_tamper_sweep(s, 0xB3A1ull + (uint64_t)s, t, rf);
    }
    ll tot = 0, totr = 0;
    for (int c = 0; c < TC_X_N; ++c) {
        printf("B3_CUDA cast_tamper %s groups=%lld refused=%lld\n", TCX_NAMES[c], t[c], rf[c]);
        CHECK(t[c] > 0 && rf[c] == t[c], "cast tamper %s refused %lld of %lld", TCX_NAMES[c], rf[c], t[c]);
        tot += t[c];
        totr += rf[c];
    }
    ll dt[TD_N] = {0}, dr[TD_N] = {0};
    div_tamper_sweep(true, dt, dr);
    div_tamper_sweep(false, dt, dr);
    ll dtot = 0, dtotr = 0;
    for (int c = 0; c < TD_N; ++c) {
        printf("B3_CUDA div_tamper %s rows=%lld refused=%lld\n", TD_NAMES[c], dt[c], dr[c]);
        dtot += dt[c];
        dtotr += dr[c];
    }
    printf("B3_CUDA tamper_total cast_groups=%lld refused=%lld div_rows=%lld refused=%lld\n", tot, totr, dtot, dtotr);
}

// ---- API refusals

void api_refusals() {
    TvB3CastShape s{};
    s.rows = 4;
    s.k = 256;
    s.tile = 128;
    s.group_rows = 1;
    s.b_bits = 24;
    DCast d(s);
    const CGeo& g = d.g;
    int n = 0, ok = 0;
    auto want = [&](int got, int w, const char* what) {
        CHECK(got == w, "api %s rc=%d want %d", what, got, w);
        ok += got == w;
        ++n;
    };
    auto pk = [&](const TvB3CastShape& sh, const u64* w, u64* ec, uint64_t es, u64* tc, int mont) {
        return zkml_tv_b3_cast_k17_pack_dev(w, d.grid.p, ec, es, tc, g.n_t, d.gc.p, g.n_g, nullptr, nullptr, g_nb->p,
                                            g_ob->p, sh, mont, 0);
    };
    want(pk(s, nullptr, d.ec.p, g.n_el, d.tc.p, 0), -1, "pack null w");
    want(pk(s, d.w.p, nullptr, g.n_el, d.tc.p, 0), -1, "pack null ecols");
    want(zkml_tv_b3_cast_k17_pack_dev(d.w.p, d.grid.p, d.ec.p, g.n_el, d.tc.p, g.n_t, d.gc.p, g.n_g, nullptr, nullptr,
                                      nullptr, nullptr, s, 0, 0),
         -1, "pack null n_bad");
    TvB3CastShape b = s;
    b.tile = 32;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack tile 32");
    b = s;
    b.k = 384;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack k not 2^n");
    b = s;
    b.group_rows = 3;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack group_rows 3");
    b = s;
    b.b_bits = 49;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack b_bits 49");
    b = s;
    b.b_bits = 0;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack b_bits 0");
    b = s;
    b.wgrad = 2;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack wgrad 2");
    b = s;
    b.rows = 0;
    want(pk(b, d.w.p, d.ec.p, g.n_el, d.tc.p, 0), -2, "pack rows 0");
    want(pk(s, d.w.p, d.ec.p, g.n_el, d.tc.p, 2), -2, "pack mont 2");
    want(pk(s, d.w.p, d.ec.p, g.n_el - 1, d.tc.p, 0), -2, "pack estride short");
    want(pk(s, d.w.p, d.ec.p, MAX_STRIDE + 1, d.tc.p, 0), -2, "pack estride huge");
    want(pk(s, d.w.p, d.ec.p, g.n_el, d.ec.p + 8, 0), -2, "pack ecols overlap tcols");
    want(pk(s, d.w.p, (u64*)d.w.p, g.n_el, d.tc.p, 0), -2, "pack ecols overlap w");
    want(zkml_tv_b3_cast_k17_check_dev(d.w.p, d.grid.p, d.ec.p, g.n_el, nullptr, g.n_t, d.gc.p, g.n_g, nullptr,
                                       nullptr, g_nb->p, g_ob->p, s, 0, 0),
         -1, "check null tcols");
    want(zkml_tv_b3_cast_k17_check_dev(d.w.p, d.grid.p, d.ec.p, g.n_el, d.tc.p, g.n_t, d.gc.p, g.n_g, (u32*)d.ec.p,
                                       nullptr, g_nb->p, g_ob->p, s, 0, 0),
         -2, "check flags overlap ecols");
    DDiv dd(ce_shape(2));
    TvB3DivShape ds = ce_shape(2);
    auto dp = [&](const TvB3DivShape& sh, const u64* e, u64* p, u64* dinv) {
        return zkml_tv_b3_div24_pack_dev(e, p, dd.cols.p, dd.g.n, dd.den.p, dinv, g_nb->p, g_ob->p, sh, 0, 0);
    };
    want(dp(ds, nullptr, dd.p.p, dd.dinv.p), -1, "div pack null e");
    want(dp(ds, dd.e.p, dd.p.p, nullptr), -1, "div pack private D null dinv");
    TvB3DivShape bd = ds;
    bd.cols = 48;
    want(dp(bd, dd.e.p, dd.p.p, dd.dinv.p), -2, "div pack cols 48");
    bd = ds;
    bd.cols = 16;
    want(dp(bd, dd.e.p, dd.p.p, dd.dinv.p), -2, "div pack cols 16");
    bd = ds;
    bd.d_top = 4;
    want(dp(bd, dd.e.p, dd.p.p, dd.dinv.p), -2, "div pack 2D above 2^(24 + d_top)");
    bd = ds;
    bd.e_bits = 33;
    want(dp(bd, dd.e.p, dd.p.p, dd.dinv.p), -2, "div pack e_bits 33");
    want(dp(ds, dd.e.p, (u64*)dd.e.p, dd.dinv.p), -2, "div pack p overlap e");
    want(zkml_tv_b3_div24_check_dev(dd.e.p, dd.p.p, dd.cols.p, dd.g.n, nullptr, dd.dinv.p, nullptr, g_nb->p, g_ob->p,
                                    ds, 0, 0),
         -1, "div check null den");
    want(zkml_tv_b3_div24_check_dev(dd.e.p, dd.p.p, dd.cols.p, dd.g.n, dd.den.p, dd.dinv.p, (u32*)dd.p.p, g_nb->p,
                                    g_ob->p, ds, 0, 0),
         -2, "div check row flags overlap p");
    want(zkml_tv_b3_reset_dev(nullptr, nullptr, 0), -1, "reset null");
    want(zkml_tv_b3_cast_scrub_dev(nullptr, 8, 0), -1, "scrub null");
    want(zkml_tv_b3_cast_scrub_dev(nullptr, 0, 0), 0, "scrub 0 bytes");
    printf("B3_CUDA api_refusals %d/%d\n", ok, n);
}

// ---- R-SC3 scrub canary and the pending-error path

__global__ void tv_b3_t_plant_k() {}
int bad_launch() {
    tv_b3_t_plant_k<<<1, 2048>>>();
    return (int)cudaPeekAtLastError();
}
__global__ void tv_b3_t_dirty_k(const u64* p, u64 n, unsigned long long* nzc) {
    unsigned long long k = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) k += p[i] != 0;
    if (k) atomicAdd(nzc, k);
}

void rsc3_tests() {
    const size_t words = 1 << 16, bytes = words * 8;
    Dev<u64> buf(words);
    Dev<unsigned long long> nzc(1);
    auto dirty = [&] {
        CK(cudaMemset(nzc.p, 0, 8));
        tv_b3_t_dirty_k<<<64, 256>>>(buf.p, words, nzc.p);
        CK(cudaDeviceSynchronize());
        return nzc.down()[0];
    };
    buf.fill(0xA5);
    const unsigned long long skipped = dirty();
    const int rc = zkml_tv_b3_cast_scrub_dev(buf.p, bytes, 0);
    CK(cudaDeviceSynchronize());
    const unsigned long long after = dirty();
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t gx;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int rc_cap = zkml_tv_b3_cast_scrub_dev(buf.p, bytes, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&gx, gr, 0));
    CK(cudaMemsetAsync(buf.p, 0xA5, bytes, st));
    CK(cudaGraphLaunch(gx, st));
    CK(cudaStreamSynchronize(st));
    const unsigned long long after_graph = dirty();
    CK(cudaGraphExecDestroy(gx));
    CK(cudaGraphDestroy(gr));
    CK(cudaStreamDestroy(st));
    int e0 = 0, rc_pend = 0, kept = 0;
    unsigned long long after_pend = 0;
    if (!g_no_plant) {
        buf.fill(0xA5);
        e0 = bad_launch();
        rc_pend = zkml_tv_b3_cast_scrub_dev(buf.p, bytes, 0);
        kept = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        after_pend = dirty();
    }
    const bool pend_ok = g_no_plant || (e0 != 0 && rc_pend == e0 && kept == e0 && after_pend == 0);
    const bool ok = skipped == words && rc == 0 && after == 0 && rc_cap == 0 && after_graph == 0 && pend_ok;
    printf("B3_CUDA R-SC3 canary: planted skip leaves %llu of %zu words nonzero (caught); scrub rc=%d nonzero=%llu; "
           "graph capture rc=%d nonzero=%llu; pending error %d: rc=%d kept=%d nonzero=%llu%s; verdict=%s\n",
           skipped, words, rc, after, rc_cap, after_graph, e0, rc_pend, kept, after_pend,
           g_no_plant ? " (skipped: --no-plant)" : "", ok ? "PASS" : "FAIL");
    CHECK(ok, "R-SC3 canary");
}

// A pending error makes every entry point return it before any launch.
void error_path_tests() {
    if (g_no_plant) return;
    TvB3CastShape s{};
    s.rows = 2;
    s.k = 256;
    s.tile = 128;
    s.group_rows = 1;
    s.b_bits = 24;
    DCast d(s);
    DDiv dd(ce_shape(2));
    std::vector<u64> src(512);
    for (size_t i = 0; i < src.size(); ++i) src[i] = hfe((ll)(i % 13) - 6);
    d.w.up(src);
    d.grid.up(std::vector<int32_t>(4, 0));
    d.ec.fill(0xA5);
    dd.p.fill(0xA5);
    int pass = 0, n = 0;
    auto expect = [&](const char* what, int e0, int rc) {
        const int kept = (int)cudaGetLastError();
        const bool ok = e0 != 0 && rc == e0 && kept == e0;
        CHECK(ok, "pending error %s: e0=%d rc=%d kept=%d", what, e0, rc, kept);
        pass += ok;
        ++n;
    };
    int e0 = bad_launch();
    expect("cast pack", e0, d.pack(0));
    e0 = bad_launch();
    expect("cast check", e0, d.check(0));
    e0 = bad_launch();
    expect("div pack", e0, dd.pack(0));
    e0 = bad_launch();
    expect("div check", e0, dd.check(0));
    e0 = bad_launch();
    expect("reset", e0, zkml_tv_b3_reset_dev(g_nb->p, g_ob->p, 0));
    CK(cudaDeviceSynchronize());
    const auto ec = d.ec.down();
    const auto pp = dd.p.down();
    ll untouched = 0;
    for (u64 v : ec) untouched += v == 0xA5A5A5A5A5A5A5A5ull;
    for (u64 v : pp) untouched += v == 0xA5A5A5A5A5A5A5A5ull;
    CHECK(untouched == (ll)(ec.size() + pp.size()), "pending error: outputs written (%lld of %zu untouched)",
          untouched, ec.size() + pp.size());
    printf("B3_CUDA pending_error_path %d/%d outputs_untouched=%lld\n", pass, n, untouched);
}

// ---- Llama Nano 8M benchmark (layer: 26 casts + P_h; head: ce + 4 casts)

void bench(int reps) {
    std::vector<std::unique_ptr<DCast>> ds;
    ll layer_el = 0, head_el = 0;
    for (int k = 0; k < N_SITES; ++k) {
        std::vector<u64> src;
        std::vector<int32_t> grid;
        gen_site(SITES[k], 0xB3C0000ull + (uint64_t)k, src, grid);
        ds.emplace_back(new DCast(shape_of(SITES[k])));
        ds.back()->w.up(src);
        ds.back()->grid.up(grid);
        (SITES[k].head ? head_el : layer_el) += ds.back()->g.n_el;
    }
    std::vector<u64> e;
    gen_ce(0xB3D1C0ull, 256, e);
    DDiv ce(ce_shape(256));
    ce.e.up(e);
    gen_ph(0xB3D194ull, e);
    DDiv ph(ph_shape(1024));
    ph.e.up(e);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto layer = [&](bool chk) {
        for (int k = 0; k < N_SITES; ++k)
            if (!SITES[k].head) (void)(chk ? ds[(size_t)k]->check(0, st) : ds[(size_t)k]->pack(0, st));
        (void)(chk ? ph.check(0, st) : ph.pack(0, st));
    };
    auto head = [&](bool chk) {
        (void)(chk ? ce.check(0, st) : ce.pack(0, st));
        for (int k = 0; k < N_SITES; ++k)
            if (SITES[k].head) (void)(chk ? ds[(size_t)k]->check(0, st) : ds[(size_t)k]->pack(0, st));
    };
    auto step = [&](bool chk) {
        for (int l = 0; l < 8; ++l) layer(chk);
        head(chk);
    };
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto timeit = [&](const char* nm, auto fn) {
        for (int i = 0; i < 3; ++i) fn();
        CK(cudaStreamSynchronize(st));
        std::vector<float> t((size_t)reps);
        for (int i = 0; i < reps; ++i) {
            CK(cudaEventRecord(a, st));
            fn();
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&t[(size_t)i], a, b));
        }
        std::sort(t.begin(), t.end());
        (void)nm;
        return std::make_pair(t[(size_t)reps / 2], t[0]);
    };
    // Graph replay of the full step (launch overhead removed).
    auto graph_time = [&](bool chk) {
        cudaGraph_t gr;
        cudaGraphExec_t gx;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        step(chk);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&gx, gr, 0));
        auto r = timeit("graph", [&] { CK(cudaGraphLaunch(gx, st)); });
        CK(cudaGraphExecDestroy(gx));
        CK(cudaGraphDestroy(gr));
        return r;
    };
    reset_res(st);
    const auto lp = timeit("layer_pack", [&] { layer(false); });
    const auto lc = timeit("layer_check", [&] { layer(true); });
    const auto hp = timeit("head_pack", [&] { head(false); });
    const auto hc = timeit("head_check", [&] { head(true); });
    const auto sp = timeit("step_pack", [&] { step(false); });
    const auto sc = timeit("step_check", [&] { step(true); });
    const auto gp = graph_time(false);
    const auto gc = graph_time(true);
    CK(cudaStreamSynchronize(st));
    const Res r = read_res();
    CHECK(r.nb == 0 && r.ob == 0, "bench honest n_bad=%llu or=%#x", r.nb, r.ob);
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const ll div_el = ce.g.n + ph.g.n;
    printf("B3_BENCH gpu=\"%s\" reps=%d layer_cast_elems=%lld head_cast_elems=%lld div_elems=%lld "
           "step_elems=%lld\n",
           prop.name, reps, layer_el, head_el, div_el, 8 * (layer_el + ph.g.n) + head_el + ce.g.n);
    printf("B3_BENCH median_ms layer_pack=%.4f layer_check=%.4f head_pack=%.4f head_check=%.4f step_pack=%.4f "
           "step_check=%.4f step_pack_graph=%.4f step_check_graph=%.4f\n",
           lp.first, lc.first, hp.first, hc.first, sp.first, sc.first, gp.first, gc.first);
    printf("B3_BENCH min_ms layer_pack=%.4f layer_check=%.4f head_pack=%.4f head_check=%.4f step_pack=%.4f "
           "step_check=%.4f step_pack_graph=%.4f step_check_graph=%.4f\n",
           lp.second, lc.second, hp.second, hc.second, sp.second, sc.second, gp.second, gc.second);
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaStreamDestroy(st));
}

void static_checks() {
    CHECK(hmul(INV2_24, TWO24) == 1, "INV2_24");
    CHECK(hmul(RINV, R64) == 1, "RINV");
    CHECK(hpow(2, 64) == R64, "R64");
    CHECK(hpow(2, 96) == P - 1, "2^96");
    const u64 d = (1ull << 24) + 1;
    CHECK(hmul(d - 1, hinv(hmul(2, d))) == 13834987958198861761ull, "spec 4.2 p_fake");
}

}  // namespace

int main(int argc, char** argv) {
    bool full = true, skip_bench = false;
    int reps = 30;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "san")) full = false;
        if (!strcmp(argv[i], "full")) full = true;
        if (!strcmp(argv[i], "--no-plant")) g_no_plant = true;
        if (!strcmp(argv[i], "--skip-bench")) skip_bench = true;
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::max(1, atoi(argv[++i]));
    }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("B3_CUDA device %s sm_%d%d mode=%s mutant=%d\n", p.name, p.major, p.minor, full ? "full" : "san",
           TV_BWD_CAST_B3_MUTANT);
    Dev<unsigned long long> nb(1);
    Dev<u32> ob(1);
    g_nb = &nb;
    g_ob = &ob;
    static_checks();
    census_check();
    api_refusals();
    e4m3_unit();
    crafted_parity();
    nano_cast_parity();
    stride_test();
    window_test();
    pack_refusals();
    div_parity();
    div_l13_handoff();
    control_tie_flip();
    control_floor_plus1();
    control_div();
    control_nz_drop();
    control_shift_wrap();
    control_wrap_kill();
    control_sentinel();
    control_zero_tile_active();
    control_sig_nonbool();
    control_fs_key();
    control_lb_en_lift();
    control_completeness();
    printf("B3_CUDA controls refused=%d/%d completeness accepted=%d/1\n", g_ctrl_refused, g_ctrl_total,
           g_complete_pass);
    tamper_sweeps();
    rsc3_tests();
    error_path_tests();
    if (full && !skip_bench) bench(reps);
    printf("B3_DIGEST nano_cast=%s crafted=%s div=%s\n", g_nano_digest.c_str(), g_crafted_digest.c_str(),
           g_div_digest.c_str());
    CK(cudaDeviceSynchronize());
    printf("TV_BWD_CAST_B3_KAT %s mutant=%d checks_ok=%lld checks_bad=%lld\n", g_bad == 0 ? "PASS" : "FAIL",
           TV_BWD_CAST_B3_MUTANT, g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}

#endif  // TV_BWD_CAST_B3_MAIN
