// Stage B.3 per-128-token-block RNE normalizer on the GPU (spec v2.4, 2.3,
// with the v2.5 P0-1 bind). Author: Deepak Buddha.
//
// GPU twin of the block normalizer of TV_STAGE_B3_E4M3_BWD_SPEC.md section
// 2.3 (v2.4, freeze_gamma_1_rec: Option (a) per block plus the Option (b)
// cross-block floor of item 5, NormShift_res flush at sh = 24, N8 Qcap = 2^23
// + 64 with r_one and s_one; v2.5 P0-1: sum leg_sel = blk_nz on every block,
// tight_row_oh only on an active row, and tight_row_oh is_zero_row = 0 only
// off the floor, so a block at the floor names an active row that may flush):
// normalize, build_norm_witness and
// check_norm_group of zkml-reduction/src/tv/bwd_e4m3_ref.rs, and the
// fixed-shift RNE of N8 (fixed_rne, check_fixed_rne). A group is 1 to 4 legs
// that share the block exponent e_blk (N2+N3, N4+N5, N10, N11, N12+N13+N14,
// N15+N16; every other site, N1b included, is 1 leg). A leg is N (rows x
// width, signed int64, |N| < 2^62) on the row grid 2^e_in[s] with the
// active-row flag row_nz_in[s] in {0, 1}. Frozen gamma = 1 drops N3b, N14b
// and HN1b from v2.4.
//
//   zkml_tv_b3_norm_group_pin_and_pack_dev  6 kernels: row amax and minimum
//       shift; Option (a) pin per block (e_raw = max over ACTIVE rows of
//       e_in + max(sh_min, min_shift), blk_nz); Option (b) floor per group
//       of floor_blocks blocks (e_max, e_blk = max(e_raw, e_max - 6),
//       at_floor, blk_max); NormShift row metadata at e_blk; element witness
//       (q, q_lsb, q_half, r and s limbs) with the first Case 2 candidate of
//       each row; Option (a) tightness on each block not at the floor (Case
//       1 first, else the first Case 2 element in (leg, row, column) order,
//       as the reference); on a block at the floor, tight_row_oh and leg_sel
//       on its first active row in (leg, row) order, with that row's S and
//       S_half as tight_S and tight_S_half.
//   zkml_tv_b3_norm_pin_and_pack_dev        the same for 1 leg.
//   zkml_tv_b3_norm_group_check_dev         3 kernels: every 2.3 constraint
//       over GF(p) and the canonical form of every witness word. Each failure
//       adds 1 to d_fail[class] and to *d_n_bad, once per element, row or
//       block and class (and once per group for sum blk_max); d_blk_flags
//       (optional) gets the class bits per block.
//   zkml_tv_b3_norm_check_dev               the same for 1 leg.
//   zkml_tv_b3_norm_fixed_pack_dev, zkml_tv_b3_norm_fixed_check_dev
//       N8: q = RNE(x / 2^sh), sh in [1, 24], |q| <= q_cap, witness (q,
//       q_lsb, q_half, r_val, r_one, s_one).
//   zkml_tv_b3_norm_scrub_dev               R-SC3: zero a secret buffer.
//   zkml_tv_b3_norm_work_words, _classes, _class_name   host helpers.
//
// Layouts (m leg, s row, j column, i = s * width + j, b = s / 128, nb blocks):
//   elem[(m * 9 + c) * estride + i]   q q_lsb q_half r0 r1 r2 s0 s1 s2
//   row [(m * 9 + c) * rstride + s]   sh_cap is_far far_excess S S_half Qcap
//                                     is_sh0 is_zero_row tight_row_oh
//   blk [c * nb + b]                  e_blk blk_nz at_floor blk_max grp_nz
//                                     e_max tight_is_sh0 is_edge_q tight_sig
//                                     tight_q tight_r_val tight_S tight_S_half
//                                     abs_tight_q tight_slack rem_signed
//                                     edge_slack leg_sel[0..3]
//   colh[b * width + j]               tight_col_oh
// grp_nz and e_max repeat on every block of a floor group. Every word is a
// canonical Goldilocks element. r_val and s_val are stored as their 24-bit
// split (x = x0 + 2^24 x1 + 2^48 x2): 1 limb needs x1 = x2 = 0, 2 limbs x2 =
// 0, 3 limbs x2 < 2^12. Residual legs (sh_min = 1, N5 and N16) are 1 limb
// with NormShift_res (sh in [1, 23], is_zero_row from sh = 24 on) and a
// block-constant e_in; the pack refuses |N| > 2^23 there. d_work is secret
// scratch of the pack and the check (scrub it with the witness). No counter
// is zeroed inside a launch.
//
// Constant flow (spec 3.0, R-SC5): no branch, guard, address or MUFU depends
// on N, e_in, row_nz_in or a witness word. Flags are 0/1 integer math behind
// an opaque barrier, shifts are masked to 0..63, and the selections (e_blk,
// e_max, blk_max, the Case 1 row, the Case 2 element and its values) are
// reductions over every block, row and element. Loops and branches depend only on public shapes, leg ids
// and thread indices. Every kernel takes the same by-value Args (secret
// pointers at 0x210..0x2b8) and stays within TV_B3N_MAXREG = 96 registers
// with no local memory.
//
// Build (library): nvcc -std=c++17 -arch=sm_90 -O3 -cubin bwd_norm_b3.cu
// Build (harness): nvcc -std=c++17 -arch=sm_90 -O3 -lineinfo
//                  -DTV_BWD_NORM_B3_MAIN bwd_norm_b3.cu -o bwd_norm_b3
// Run: bwd_norm_b3 [kat] [--no-plant] [--no-exhaustive] [--bench] [--reps N]

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {
// One leg of a normalizer group (device pointers; the descriptor is public).
struct TvB3NormLeg {
    const int64_t* n;       // rows x width, row-major
    const int32_t* e_in;    // rows
    const uint8_t* row_nz;  // rows, 0 or 1
    int32_t n_limbs;        // 1, 2 or 3
    int32_t sh_min;         // 0, or 1 for a residual passthrough leg (1 limb)
};
// Witness buffers written by the pack.
struct TvB3NormOut {
    uint64_t* elem;
    uint64_t estride;
    uint64_t* row;
    uint64_t rstride;
    uint64_t* blk;
    uint64_t* colh;
};
// The same buffers, read by the check.
struct TvB3NormWit {
    const uint64_t* elem;
    uint64_t estride;
    const uint64_t* row;
    uint64_t rstride;
    const uint64_t* blk;
    const uint64_t* colh;
};
}

namespace tv_b3n {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

constexpr u64 P = 0xFFFFFFFF00000001ull;
constexpr u64 R64 = 0xFFFFFFFFull;           // 2^64 mod p
constexpr u64 INV2 = 0x7FFFFFFF80000001ull;  // 2^-1
constexpr u64 HALFP = 0x7FFFFFFF80000000ull; // (p - 1) / 2: centered lift bound
constexpr u64 TWO24 = 1ull << 24, TWO48 = 1ull << 48, M24 = TWO24 - 1;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr int TPB = 256, WPB = TPB / 32;
constexpr int BLOCK = 128, LOG_BLOCK = 7;
constexpr int MAX_LEGS = 4, MAX_LOGC = 12;
constexpr long long MAX_ROWS = 1ll << 21, MAX_ELEMS = 1ll << 25, MAX_FIXED = 1ll << 25;
// Strides above this could overflow a 64-bit byte offset.
constexpr uint64_t MAX_STRIDE = 1ull << 40;
constexpr int MAX_GRID = 8192;
// No candidate; every key is below 4 * 128 * 4096 = 2^21.
constexpr u64 NO_KEY = 1ull << 40;
constexpr i64 NEG_E = -(1ll << 40);
#ifndef TV_B3N_MAXREG
#define TV_B3N_MAXREG 96
#endif

enum Ec { EQ, EQL, EQH, ER0, ER1, ER2, ES0, ES1, ES2, NEC };
enum Rc { RCAP, RFAR, RFX, RS, RSH, RQC, RIS0, RZ, ROH, NRC };
// BE..BEMAX are the pin and the Option (b) floor; BIS0.. the Option (a) tightness.
enum Bc {
    BE, BNZ, BATF, BMAX, BGNZ, BEMAX, BIS0, BEDGE, BSIG, BQ, BR, BS, BSH, BABS, BSLK, BREM, BESL, BLEG,
    NBC = BLEG + MAX_LEGS
};
enum Fc { FQ, FQL, FQH, FR, FR1, FS1, NFC };
constexpr int NWORK = 4;
constexpr int FLOOR_BINADES = 6;

// Refusal classes (the names of B3Refusal in the reference).
enum Cls {
    C_SHAPE, C_BLKFLAGS, C_FARFLAG, C_SHIFTBIND, C_FARRANGE, C_SHIFTLOOKUP, C_INACTIVE, C_LSBBOOL,
    C_ZEROROW, C_QCAP, C_REMEQ, C_REMRANGE, C_SHIFT0, C_TBOOL, C_TSIG, C_TONEHOT, C_TEXTRACT,
    C_TCASE1, C_TSLACK, C_TEDGE, C_NONCANON, C_FIXED, C_BLKFLOOR, NCLS
};
static const char* const CLS_NAME[NCLS] = {
    "B3_SHAPE",        "NormBlockFlags", "NormFarFlag",  "NormShiftBind", "NormFarRange",  "NormShiftLookup",
    "NormInactiveNonzero", "NormLsbBool", "NormZeroRow", "NormQcapRange", "NormRemEq",     "NormRemRange",
    "NormShift0Uniq",  "TightBool",      "TightSigBool", "TightOneHot",   "TightExtract",  "TightCase1",
    "TightSlack",      "BlockTightEdge", "NonCanonical", "FixedRne",      "NormBlockFloor"};

// Checker knobs: K_SPEC is v2.4 with the v2.5 P0-1 bind; each mutant clears 1
// bit (harness only). Without K_TSEL_BNZ, sum leg_sel = opt_a (v2.4); without
// K_TROW_ACT, tight_row_oh (1 - row_nz) = 0 is dropped.
constexpr u32 K_IS_SH0 = 1, K_QCAP = 2, K_SHIFT_BIND = 4, K_FAR_EXCESS = 8, K_SIG_BOOL = 16, K_EDGE_SLACK = 32,
              K_RES_GATE = 64, K_FLOOR = 128, K_TSEL_BNZ = 256, K_TROW_ACT = 512, K_SPEC = 1023;
// Pack refusal reasons (*d_or_bad). OR_RESMAG: |N| > 2^23 on a residual leg,
// which the flush at sh = 24 does not cover.
constexpr u32 OR_WIDTH = 1, OR_INACTIVE = 2, OR_ROWNZ = 4, OR_EBLK = 8, OR_NOTIGHT = 16, OR_RESMAG = 32;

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
DV i64 isel(u64 c, i64 a, i64 b) { return (i64)sel(c, (u64)a, (u64)b); }
DV u64 lt(u64 a, u64 b) { return opq(((~a & b) | (~(a ^ b) & (a - b))) >> 63); }
DV u64 nz(u64 x) { return opq((x | (0ull - x)) >> 63); }
DV u64 eqz(u64 x) { return 1ull ^ nz(x); }
DV u64 eq(u64 a, u64 b) { return eqz(a ^ b); }
DV u64 slt(i64 a, i64 b) { return opq((u64)(a - b) >> 63); }  // |a|, |b| < 2^62
DV u64 cy3(u64 a, u64 b, u64 s) { return opq(((a & b) | ((a | b) & ~s)) >> 63); }
// __clzll lowers to a move predicated on hi != 0; this mask select does not.
DV u64 clz64(u64 x) {
    const u32 hi = (u32)(x >> 32), lo = (u32)x;
    const u32 m = (u32)opq(0u - ((hi | (0u - hi)) >> 31));
    return (u64)((u32)__clz((int)((hi & m) | (lo & ~m))) + (32u & ~m));
}
DV u64 bitlen(u64 x) { return 64ull - clz64(x); }
DV u64 uabs(u64 x) { return sel(x >> 63, 0ull - x, x); }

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
DV u64 fi(i64 v) {  // the field element of a signed integer
    const u64 neg = (u64)v >> 63;
    const u64 mag = sel(neg, 0ull - (u64)v, (u64)v);
    return sel(neg, fs(0, mag), mag);
}

// RNE(x / 2^sh) for sh in [0, 63], ties to even.
DV i64 srne(i64 x, u64 sh) {
    const u32 k = (u32)sh & 63u;
    const i64 fl = x >> k;
    const u64 rem = (u64)x - ((u64)fl << k);
    const u64 s0 = eqz(sh & 63ull);
    const u64 half = (1ull << ((k - 1u) & 63u)) & ~msk(s0);
    const u64 up = (lt(half, rem) | (eq(rem, half) & ((u64)fl & 1ull))) & (1ull ^ s0);
    return fl + (i64)up;
}
DV u64 urne(u64 x, u64 sh) {
    const u32 k = (u32)sh & 63u;
    const u64 fl = x >> k;
    const u64 rem = x - (fl << k);
    const u64 s0 = eqz(sh & 63ull);
    const u64 half = (1ull << ((k - 1u) & 63u)) & ~msk(s0);
    const u64 up = (lt(half, rem) | (eq(rem, half) & (fl & 1ull))) & (1ull ^ s0);
    return fl + up;
}
// Least sh >= 0 with RNE(amax / 2^sh) <= 2^wq: L - wq - 1 or 1 more.
DV u64 min_shift(u64 amax, int wq) {
    const u64 lim = 1ull << wq;
    const u64 big = lt(lim, amax);
    const u64 sh0 = (bitlen(amax) - (u64)wq - 1ull) & msk(big);
    const u64 over = lt(lim, urne(amax, sh0));
    return (sh0 + over) & msk(big);
}

// NormShift[cap] of a leg (cap in [0, 63]); flush 48 (1 or 2 limbs), 60 (3
// limbs) or 24 (residual). The residual key 0 is checked by the caller.
struct Shift {
    u64 s, sh, qc, is0, z;
};
DV Shift shift_row(u64 cap, int flush, int wq) {
    const u64 c = cap & 63ull;
    const u64 live = lt(c, (u64)flush);
    const u64 nzc = nz(c);
    const i64 d = 62 - (i64)c;
    const i64 qe0 = isel(slt(d, 0), 0, d);
    const i64 qe = isel(slt((i64)wq, qe0), (i64)wq, qe0);
    Shift t;
    t.s = (1ull << c) & msk(live);
    t.sh = (1ull << ((c - 1ull) & 63ull)) & msk(live & nzc);
    t.qc = (1ull << ((u64)qe & 63ull)) & msk(live);
    t.is0 = live & (1ull ^ nzc);
    t.z = 1ull ^ live;
    return t;
}

// ---- Kernel arguments: secret pointers first (taint ptr=0x210..0x2b8)

struct Args {
    const int64_t* n0;
    const int64_t* n1;
    const int64_t* n2;
    const int64_t* n3;
    const int32_t* e0;
    const int32_t* e1;
    const int32_t* e2;
    const int32_t* e3;
    const uint8_t* z0;
    const uint8_t* z1;
    const uint8_t* z2;
    const uint8_t* z3;
    u64* elem;
    u64* row;
    u64* blk;
    u64* colh;
    u64* work;
    int32_t* eblk;
    unsigned long long* n_bad;
    uint32_t* or_bad;
    unsigned long long* fail;
    uint32_t* bflags;
    // public
    u64 estride, rstride;
    int floor_blocks;  // blocks per Option (b) floor group (1: Option (a) only)
    long long rows;    // rows per leg (the element count for N8)
    int n_legs, logc, wq, nb, ebits;
    int lm0, lm1, lm2, lm3;  // limbs
    int sm0, sm1, sm2, sm3;  // sh_min
    int has_eblk, has_bflags, fsh;
    long long fqcap;  // N8 Qcap
};
static_assert(offsetof(Args, n0) == 0 && offsetof(Args, bflags) == 0xa8 && offsetof(Args, estride) == 0xb0,
              "secret pointers at 0x210..0x2b8");

template <class T>
DV T pick(int m, T a0, T a1, T a2, T a3) {
    T r = a0;
    r = m == 1 ? a1 : r;
    r = m == 2 ? a2 : r;
    r = m == 3 ? a3 : r;
    return r;
}
DV const int64_t* leg_n(const Args& a, int m) { return pick(m, a.n0, a.n1, a.n2, a.n3); }
DV const int32_t* leg_e(const Args& a, int m) { return pick(m, a.e0, a.e1, a.e2, a.e3); }
DV const uint8_t* leg_z(const Args& a, int m) { return pick(m, a.z0, a.z1, a.z2, a.z3); }
DV int leg_lm(const Args& a, int m) { return pick(m, a.lm0, a.lm1, a.lm2, a.lm3); }
DV int leg_sm(const Args& a, int m) { return pick(m, a.sm0, a.sm1, a.sm2, a.sm3); }
DV int leg_flush(const Args& a, int m) { return leg_sm(a, m) ? 24 : (leg_lm(a, m) == 3 ? 60 : 48); }
// Per block after the row words: the Case 1 key, then e_raw (later e_blk).
DV u64 work_base(const Args& a) { return (u64)a.n_legs * (u64)a.rows * NWORK; }

// ---- Pack kernels

// One warp per (leg, row): amax of |N|, the minimum shift and the row's need
// e_in + max(sh_min, min_shift); domain flags of the row.
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_rows_k(const __grid_constant__ Args a) {
    __shared__ unsigned int s_bad;
    __shared__ unsigned int s_or;
    if (threadIdx.x == 0) {
        s_bad = 0;
        s_or = 0;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, m = blockIdx.y;
    const long long s = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    const int C = 1 << a.logc;
    const int64_t* xp = leg_n(a, m) + ((u64)s << a.logc);
    u64 amax = 0, orv = 0, wide = 0;
#pragma unroll 4
    for (int j = lane; j < C; j += 32) {
        const u64 x = (u64)xp[j];
        const u64 ax = uabs(x);
        amax = sel(lt(amax, ax), ax, amax);
        orv |= x;
        wide |= 1ull ^ lt(ax, 1ull << 62);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const u64 t = __shfl_xor_sync(FULL, amax, o);
        amax = sel(lt(amax, t), t, amax);
        orv |= __shfl_xor_sync(FULL, orv, o);
        wide |= __shfl_xor_sync(FULL, wide, o);
    }
    const u64 rz = leg_z(a, m)[s];
    const u64 act = eq(rz, 1);
    const i64 ms = (i64)min_shift(amax, a.wq);
    const i64 shm = (i64)leg_sm(a, m);
    const i64 need = (i64)leg_e(a, m)[s] + isel(slt(ms, shm), shm, ms);
    const u64 bad_nz = lt(1, rz), bad_in = (1ull ^ act) & nz(orv);
    const u64 resm = shm ? lt(1ull << 23, amax) : 0ull;
    if (lane == 0) {
        a.work[((u64)m * (u64)a.rows + (u64)s) * NWORK] = (u64)need;
        atomicAdd(&s_bad, (u32)(bad_nz | bad_in | wide | resm));
        atomicOr(&s_or, (u32)(wide * OR_WIDTH | bad_in * OR_INACTIVE | bad_nz * OR_ROWNZ | resm * OR_RESMAG));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(a.n_bad, (unsigned long long)s_bad);
        atomicOr(a.or_bad, s_or);
    }
}

// CTA-wide masked max of e and OR of v (every thread gets them).
DV void cta_max_or(i64& e, u64& v, u64* s_e, u64* s_a) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const i64 t = __shfl_xor_sync(FULL, e, o);
        e = isel(slt(e, t), t, e);
        v |= __shfl_xor_sync(FULL, v, o);
    }
    if (lane == 0) {
        s_e[w] = (u64)e;
        s_a[w] = v;
    }
    __syncthreads();
    e = (i64)s_e[0];
    v = s_a[0];
#pragma unroll
    for (int k = 1; k < WPB; k++) {
        const i64 t = (i64)s_e[k];
        e = isel(slt(e, t), t, e);
        v |= s_a[k];
    }
}

// CTA-wide minimum key (every thread gets it).
DV u64 cta_min(u64 k, u64* s_k) {
    for (int o = 16; o > 0; o >>= 1) {
        const u64 t = __shfl_xor_sync(FULL, k, o);
        k = sel(lt(t, k), t, k);
    }
    if ((threadIdx.x & 31) == 0) s_k[threadIdx.x >> 5] = k;
    __syncthreads();
    k = s_k[0];
#pragma unroll
    for (int j = 1; j < WPB; j++) k = sel(lt(s_k[j], k), s_k[j], k);
    return k;
}

// One CTA per block: the Option (a) pin e_raw and blk_nz over active rows only.
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_pin_raw_k(const __grid_constant__ Args a) {
    __shared__ u64 s_e[WPB], s_a[WPB];
    const int tid = threadIdx.x;
    const long long b = blockIdx.x, r0 = b << LOG_BLOCK;
    const int nid = a.n_legs << LOG_BLOCK, nb = a.nb;
    i64 emax = NEG_E;
    u64 any = 0;
    for (int id = tid; id < nid; id += TPB) {
        const int m = id >> LOG_BLOCK;
        const long long s = r0 + (id & (BLOCK - 1));
        const u64 act = eq(leg_z(a, m)[s], 1);
        const i64 need = (i64)a.work[((u64)m * (u64)a.rows + (u64)s) * NWORK];
        emax = isel(act & slt(emax, need), need, emax);
        any |= act;
    }
    cta_max_or(emax, any, s_e, s_a);
    if (tid == 0) {
        a.blk[BNZ * nb + b] = any;
        a.work[work_base(a) + (u64)nb + (u64)b] = (u64)isel(any, emax, 0);
    }
}

// One CTA per group of floor_blocks blocks: the Option (b) floor. e_max is the
// max e_raw over active blocks, e_blk = max(e_raw, e_max - 6) on active blocks,
// at_floor where e_raw < e_max - 6, blk_max on the first block at e_max.
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_blk_floor_k(const __grid_constant__ Args a) {
    __shared__ u64 s_e[WPB], s_a[WPB], s_k[WPB];
    __shared__ unsigned int s_bad;
    const int tid = threadIdx.x, nb = a.nb, fb = a.floor_blocks;
    if (tid == 0) s_bad = 0;
    const long long b0 = (long long)blockIdx.x * fb;
    u64* er = a.work + work_base(a) + (u64)nb + (u64)b0;
    const u64* bz = a.blk + BNZ * nb + b0;
    i64 emax = NEG_E;
    u64 gnz = 0;
    for (int k = tid; k < fb; k += TPB) {
        const u64 bnz = bz[k];
        const i64 e = (i64)er[k];
        emax = isel(bnz & slt(emax, e), e, emax);
        gnz |= bnz;
    }
    cta_max_or(emax, gnz, s_e, s_a);
    const i64 em = isel(gnz, emax, 0), fl = em - FLOOR_BINADES;
    u64 kmin = NO_KEY;
    for (int k = tid; k < fb; k += TPB) {
        const u64 cand = bz[k] & eq(er[k], (u64)em);
        kmin = sel(cand & lt((u64)k, kmin), (u64)k, kmin);
    }
    kmin = cta_min(kmin, s_k);
    u32 nbad = 0;
    for (int k = tid; k < fb; k += TPB) {
        const long long b = b0 + k;
        const u64 bnz = bz[k];
        const i64 e = (i64)er[k];
        const u64 atf = bnz & slt(e, fl);
        const i64 eb = isel(atf, fl, e);
        u64* bk = a.blk + b;
        bk[BE * nb] = fi(eb);
        bk[BATF * nb] = atf;
        bk[BMAX * nb] = eq((u64)k, kmin);
        bk[BGNZ * nb] = gnz;
        bk[BEMAX * nb] = fi(em);
        er[k] = (u64)eb;
        if (a.has_eblk) a.eblk[b] = (int32_t)eb;
        nbad += (u32)(slt(eb, (i64)INT32_MIN) | slt((i64)INT32_MAX, eb));
    }
    nbad = __reduce_add_sync(FULL, nbad);
    if ((tid & 31) == 0) atomicAdd(&s_bad, nbad);
    __syncthreads();
    if (tid == 0) {
        atomicAdd(a.n_bad, (unsigned long long)s_bad);
        atomicOr(a.or_bad, (u32)nz(s_bad) * OR_EBLK);
    }
}

// One CTA per block: the NormShift row metadata of every row at e_blk and the
// first Case 1 row (sh == sh_min).
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_row_meta_k(const __grid_constant__ Args a) {
    __shared__ u64 s_k[WPB];
    const int tid = threadIdx.x;
    const long long b = blockIdx.x, r0 = b << LOG_BLOCK;
    const int nid = a.n_legs << LOG_BLOCK, nb = a.nb, wq = a.wq;
    const u64 rs = a.rstride;
    const i64 e = (i64)a.work[work_base(a) + (u64)nb + (u64)b];
    u64 key1 = NO_KEY;
    for (int id = tid; id < nid; id += TPB) {
        const int m = id >> LOG_BLOCK;
        const long long s = r0 + (id & (BLOCK - 1));
        const u64 act = eq(leg_z(a, m)[s], 1);
        const i64 sh = e - (i64)leg_e(a, m)[s];
        const u64 far = act & (1ull ^ slt(sh, 64));
        const u64 live = act & (1ull ^ far);
        const u64 cap = sel(live, (u64)sh, 63ull);
        const Shift t = shift_row(cap, leg_flush(a, m), wq);
        u64* rc = a.row + (u64)m * NRC * rs + (u64)s;
        rc[RCAP * rs] = cap;
        rc[RFAR * rs] = far;
        rc[RFX * rs] = sel(far, fi(sh - 64), 0ull);
        rc[RS * rs] = t.s;
        rc[RSH * rs] = t.sh;
        rc[RQC * rs] = t.qc;
        rc[RIS0 * rs] = t.is0;
        rc[RZ * rs] = t.z;
        const u64 c1 = act & eq((u64)sh, (u64)leg_sm(a, m));
        key1 = sel(c1 & lt((u64)id, key1), (u64)id, key1);
    }
    key1 = cta_min(key1, s_k);
    if (tid == 0) a.work[work_base(a) + (u64)b] = key1;
}

// One warp per (leg, row): the element witness, and the row's first Case 2
// candidate (|q| > 2^(wq-1), or |q| == 2^(wq-1) with 4 rem - S - 1 >= 0) with
// its q and r_val, carried by the minimum key ((leg, row) << logc | j).
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_elem_k(const __grid_constant__ Args a) {
    const int lane = threadIdx.x & 31, m = blockIdx.y;
    const long long s = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    const int C = 1 << a.logc;
    const u64 rs = a.rstride, es = a.estride;
    const u64* rc = a.row + (u64)m * NRC * rs + (u64)s;
    const u64 cap = rc[RCAP * rs], S = rc[RS * rs], SH = rc[RSH * rs], QC = rc[RQC * rs];
    const u64 I0 = rc[RIS0 * rs], Z = rc[RZ * rs];
    const u64 live = eq(leg_z(a, m)[s], 1) & (1ull ^ Z);
    const u64 halfq = 1ull << (a.wq - 1);
    const int64_t* xp = leg_n(a, m) + ((u64)s << a.logc);
    u64* ec = a.elem + (u64)m * NEC * es + ((u64)s << a.logc);
    const u64 kbase = ((((u64)m << LOG_BLOCK) | ((u64)s & (BLOCK - 1))) << a.logc);
    u64 kmin = NO_KEY, cq = 0, cr = 0;
#pragma unroll 2
    for (int j = lane; j < C; j += 32) {
        const i64 x = xp[j];
        const i64 qi = isel(Z, 0, srne(x, cap));
        const u64 ql = (u64)qi & 1ull;
        const u64 eff = ql & (1ull ^ I0);
        const u64 qf = fi(qi);
        const u64 rv = fs(fa(fs(fi(isel(Z, 0, x)), fm(qf, S)), SH), eff);
        const u64 sv = fs(fs(fs(S, eff + eff), I0), rv);
        u64* e = ec + j;
        e[EQ * es] = qf;
        e[EQL * es] = ql;
        e[EQH * es] = fm(fs(fa(qf, QC), ql), INV2);
        e[ER0 * es] = rv & M24;
        e[ER1 * es] = (rv >> 24) & M24;
        e[ER2 * es] = rv >> 48;
        e[ES0 * es] = sv & M24;
        e[ES1 * es] = (sv >> 24) & M24;
        e[ES2 * es] = sv >> 48;
        const u64 aq = uabs((u64)qi);
        const u64 t = ((uabs((u64)x) - aq * S) << 2) - S - 1ull;
        const u64 cand = live & (lt(halfq, aq) | (eq(aq, halfq) & (1ull ^ opq(t >> 63))));
        const u64 key = kbase | (u64)j;
        const u64 take = cand & lt(key, kmin);
        kmin = sel(take, key, kmin);
        cq = sel(take, qf, cq);
        cr = sel(take, rv, cr);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const u64 k2 = __shfl_xor_sync(FULL, kmin, o);
        const u64 q2 = __shfl_xor_sync(FULL, cq, o);
        const u64 r2 = __shfl_xor_sync(FULL, cr, o);
        const u64 take = lt(k2, kmin);
        kmin = sel(take, k2, kmin);
        cq = sel(take, q2, cq);
        cr = sel(take, r2, cr);
    }
    if (lane == 0) {
        u64* wk = a.work + ((u64)m * (u64)a.rows + (u64)s) * NWORK;
        wk[1] = kmin;
        wk[2] = cq;
        wk[3] = cr;
    }
}

// One CTA per block: the Option (a) tightness witness on opt_a = blk_nz and
// not at_floor. Case 1 (shift floor tight) wins; else the minimum Case 2 key.
// On a block at the floor (lifted), the row of the first active (leg, row)
// key id << logc, which may flush. Writes tight_row_oh of every row,
// tight_col_oh of every column, leg_sel and the 11 block scalars; all 0 on an
// inactive block.
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_tight_k(const __grid_constant__ Args a) {
    __shared__ u64 s_v[7][WPB];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const long long b = blockIdx.x, r0 = b << LOG_BLOCK;
    const int nid = a.n_legs << LOG_BLOCK, nb = a.nb, C = 1 << a.logc;
    const u64 rs = a.rstride;
    const u64 key1 = a.work[work_base(a) + (u64)b];
    const u64 bnz = a.blk[BNZ * nb + b], atf = a.blk[BATF * nb + b];
    const u64 lift = bnz & atf;
    u64 s1 = 0, h1 = 0, k2 = NO_KEY, q2 = 0, r2 = 0, S2 = 0, H2 = 0;
    for (int id = tid; id < nid; id += TPB) {
        const int m = id >> LOG_BLOCK;
        const long long s = r0 + (id & (BLOCK - 1));
        const u64* rc = a.row + (u64)m * NRC * rs + (u64)s;
        const u64 S = rc[RS * rs], H = rc[RSH * rs];
        const u64 c1 = eq((u64)id, key1);
        s1 |= S & msk(c1);
        h1 |= H & msk(c1);
        const u64* wk = a.work + ((u64)m * (u64)a.rows + (u64)s) * NWORK;
        const u64 act = eq(leg_z(a, m)[s], 1);
        const u64 kk = sel(lift, sel(act, (u64)id << a.logc, NO_KEY), wk[1]);
        const u64 take = lt(kk, k2);
        k2 = sel(take, kk, k2);
        q2 = sel(take, wk[2], q2);
        r2 = sel(take, wk[3], r2);
        S2 = sel(take, S, S2);
        H2 = sel(take, H, H2);
    }
    for (int o = 16; o > 0; o >>= 1) {
        s1 |= __shfl_xor_sync(FULL, s1, o);
        h1 |= __shfl_xor_sync(FULL, h1, o);
        const u64 ko = __shfl_xor_sync(FULL, k2, o), qo = __shfl_xor_sync(FULL, q2, o);
        const u64 ro = __shfl_xor_sync(FULL, r2, o), So = __shfl_xor_sync(FULL, S2, o);
        const u64 Ho = __shfl_xor_sync(FULL, H2, o);
        const u64 take = lt(ko, k2);
        k2 = sel(take, ko, k2);
        q2 = sel(take, qo, q2);
        r2 = sel(take, ro, r2);
        S2 = sel(take, So, S2);
        H2 = sel(take, Ho, H2);
    }
    if (lane == 0) {
        s_v[0][w] = s1;
        s_v[1][w] = h1;
        s_v[2][w] = k2;
        s_v[3][w] = q2;
        s_v[4][w] = r2;
        s_v[5][w] = S2;
        s_v[6][w] = H2;
    }
    __syncthreads();
    s1 = s_v[0][0];
    h1 = s_v[1][0];
    k2 = s_v[2][0];
    q2 = s_v[3][0];
    r2 = s_v[4][0];
    S2 = s_v[5][0];
    H2 = s_v[6][0];
#pragma unroll
    for (int k = 1; k < WPB; k++) {
        s1 |= s_v[0][k];
        h1 |= s_v[1][k];
        const u64 take = lt(s_v[2][k], k2);
        k2 = sel(take, s_v[2][k], k2);
        q2 = sel(take, s_v[3][k], q2);
        r2 = sel(take, s_v[4][k], r2);
        S2 = sel(take, s_v[5][k], S2);
        H2 = sel(take, s_v[6][k], H2);
    }
    const u64 opt = bnz & (1ull ^ atf);
    const u64 has1 = opt & lt(key1, NO_KEY);
    const u64 c2 = opt & (1ull ^ has1) & lt(k2, NO_KEY);
    const u64 row2 = c2 | (lift & lt(k2, NO_KEY));
    const u64 any = has1 | row2;
    const u64 sid = sel(has1, key1, sel(row2, k2 >> a.logc, NO_KEY));
    const u64 j2 = k2 & (((u64)1 << a.logc) - 1ull);
    for (int id = tid; id < nid; id += TPB) {
        const int m = id >> LOG_BLOCK;
        const long long s = r0 + (id & (BLOCK - 1));
        a.row[((u64)m * NRC + ROH) * rs + (u64)s] = any & eq((u64)id, sid);
    }
    for (int j = tid; j < C; j += TPB) a.colh[((u64)b << a.logc) + (u64)j] = c2 & eq((u64)j, j2);
    if (tid == 0) {
        const u64 half = 1ull << (a.wq - 1);
        const u64 tq = sel(c2, q2, 0), tr = sel(c2, r2, 0);
        const u64 tS = sel(has1, s1, sel(row2, S2, 0)), tH = sel(has1, h1, sel(row2, H2, 0));
        const u64 neg = lt(HALFP, tq);
        const u64 edge = c2 & eq(sel(neg, P - tq, tq), half);
        const u64 sgn = fs(1, neg + neg);
        const u64 absq = fm(sgn, tq);
        const u64 rem = fm(sgn, fs(tr, tH));
        const u64 gate = fm(opt, fs(1, has1));
        u64* bk = a.blk + b;
        bk[BIS0 * nb] = has1;
        bk[BEDGE * nb] = edge;
        bk[BSIG * nb] = neg;
        bk[BQ * nb] = tq;
        bk[BR * nb] = tr;
        bk[BS * nb] = tS;
        bk[BSH * nb] = tH;
        bk[BABS * nb] = absq;
        bk[BSLK * nb] = fm(fm(gate, fs(1, edge)), fs(absq, half + 1));
        bk[BREM * nb] = rem;
        bk[BESL * nb] = fm(fm(gate, edge), fs(fs(fm(4, rem), tS), 1));
        const u64 lid = sid >> LOG_BLOCK;
#pragma unroll
        for (int k = 0; k < MAX_LEGS; k++) bk[(BLEG + k) * nb] = any & eq(lid, (u64)k);
        const u64 nt = bnz & (1ull ^ any);
        atomicAdd(a.n_bad, nt);
        atomicOr(a.or_bad, (u32)nt * OR_NOTIGHT);
    }
}

// ---- Check kernels

DV u64 canon(u64 x) { return lt(x, P); }

// Adds the 23 per-CTA class counts to d_fail and their sum to *d_n_bad. The
// CTA counts are 32-bit (MAX_ELEMS bounds them): sm_90 has no 64-bit ATOMS.ADD.
DV void flush_counts(const Args& a, const unsigned int* sc) {
    __syncthreads();
    if (threadIdx.x < NCLS) atomicAdd(&a.fail[threadIdx.x], (unsigned long long)sc[threadIdx.x]);
    if (threadIdx.x == 0) {
        unsigned long long t = 0;
#pragma unroll
        for (int k = 0; k < NCLS; k++) t += sc[k];
        atomicAdd(a.n_bad, t);
    }
}

// One warp per (leg, row): the row metadata (flags, NormShift, far range,
// generic Case 1, residual e_in shape, tight_row_oh (1 - row_nz) = 0 and (1 -
// at_floor) tight_row_oh is_zero_row = 0) and every element constraint; writes
// the row's tightness extraction partials (oh * sum_j col_oh q, r; oh S, S_half).
template <u32 KN>
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_chk_rows_k(const __grid_constant__ Args a) {
    __shared__ unsigned int sc[NCLS];
    for (int k = threadIdx.x; k < NCLS; k += TPB) sc[k] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, m = blockIdx.y, nb = a.nb;
    const long long s = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    const long long b = s >> LOG_BLOCK, r0 = b << LOG_BLOCK;
    const u64 rs = a.rstride, es = a.estride;
    const u64* rc = a.row + (u64)m * NRC * rs + (u64)s;
    const u64 cap = rc[RCAP * rs], far = rc[RFAR * rs], fx = rc[RFX * rs], S = rc[RS * rs], H = rc[RSH * rs];
    const u64 QC = rc[RQC * rs], I0 = rc[RIS0 * rs], Z = rc[RZ * rs], OH = rc[ROH * rs];
    const u64 rz = leg_z(a, m)[s];
    const int32_t* ep = leg_e(a, m);
    const i64 ein = ep[s];
    const u64 bnz = a.blk[BNZ * nb + b], be = a.blk[BE * nb + b], tis0 = a.blk[BIS0 * nb + b];
    const u64 atf = a.blk[BATF * nb + b];
    const u64 sht = fs(be, fi(ein));
    const int res = leg_sm(a, m);
    const u64 f_blk = lt(1, rz) | nz(fm(fs(1, bnz), rz));
    const u64 f_far = lt(1, far) | nz(fm(far, fs(1, rz)));
    const u64 c63 = fs(cap, 63);
    const u64 f_bind = nz(fm(fs(1, rz), c63)) | nz(fm(far, c63)) | nz(fm(fm(rz, fs(1, far)), fs(cap, sht)));
    u64 f_frng = nz(fx ^ fm(far, fs(sht, 64)));
    if (KN & K_FAR_EXCESS) f_frng |= 1ull ^ lt(fm(1ull << 14, fx), TWO24);
    u64 f_look = 1ull ^ (lt(cap, 64) & (1ull ^ ((u64)res & eqz(cap))));
    if (KN & K_SHIFT_BIND) {
        const Shift t = shift_row(cap, leg_flush(a, m), a.wq);
        f_look |= nz(S ^ t.s) | nz(H ^ t.sh) | nz(QC ^ t.qc) | nz(I0 ^ t.is0) | nz(Z ^ t.z);
    }
    const u64 f_tb = lt(1, OH);
    u64 f_toh = nz(fm(fs(1, atf), fm(OH, Z)));
    if (KN & K_TROW_ACT) f_toh |= nz(fm(OH, fs(1, rz)));
    const u64 f_shape = res ? nz((u64)(ein ^ (i64)ep[r0])) : 0ull;
    u64 f_c1 = 0;
    if (!res || !(KN & K_RES_GATE)) {
        u64 gate = 1;
        if (KN & K_RES_GATE) {
            u64 rsel = 0;
            if (a.sm0 && a.n_legs > 0) rsel = fa(rsel, a.blk[(BLEG + 0) * nb + b]);
            if (a.sm1 && a.n_legs > 1) rsel = fa(rsel, a.blk[(BLEG + 1) * nb + b]);
            if (a.sm2 && a.n_legs > 2) rsel = fa(rsel, a.blk[(BLEG + 2) * nb + b]);
            if (a.sm3 && a.n_legs > 3) rsel = fa(rsel, a.blk[(BLEG + 3) * nb + b]);
            gate = fs(1, rsel);
        }
        f_c1 = nz(fm(fm(tis0, gate), fm(OH, fs(1, I0))));
    }
    const u64 f_rcan = 1ull ^ (canon(cap) & canon(far) & canon(fx) & canon(S) & canon(H) & canon(QC) & canon(I0) &
                               canon(Z) & canon(OH));
    const int C = 1 << a.logc, lm = leg_lm(a, m);
    const u64 L1 = lm >= 2 ? TWO24 : 1ull, L2 = lm == 3 ? (1ull << 12) : 1ull;
    const u64 i0u = (KN & K_IS_SH0) ? I0 : 0ull;
    const u64 is0w = eq(I0, 1);
    const u64 omz = fs(1, Z), omi = fs(1, I0), omr = fs(1, rz);
    const int64_t* xp = leg_n(a, m) + ((u64)s << a.logc);
    const u64* ec = a.elem + (u64)m * NEC * es + ((u64)s << a.logc);
    const u64* co = a.colh + ((u64)b << a.logc);
    u32 cI = 0, cL = 0, cZ = 0, cQ = 0, cE = 0, cR = 0, c0 = 0, cN = 0;
    u64 pq = 0, pr = 0;
    for (int j = lane; j < C; j += 32) {
        const u64 n = fi(xp[j]);
        const u64* e = ec + j;
        const u64 q = e[EQ * es], ql = e[EQL * es], qh = e[EQH * es];
        const u64 x0 = e[ER0 * es], x1 = e[ER1 * es], x2 = e[ER2 * es];
        const u64 y0 = e[ES0 * es], y1 = e[ES1 * es], y2 = e[ES2 * es];
        cI += (u32)nz(fm(omr, n));
        cL += (u32)lt(1, ql);
        const u64 r = fa(fa(x0, fm(x1, TWO24)), fm(x2, TWO48));
        const u64 eff = fm(ql, omi);
        const u64 sv = fs(fs(fs(S, fa(eff, eff)), i0u), r);
        cZ += (u32)(nz(fm(Z, q)) | nz(fm(Z, ql)) | nz(fm(Z, r)) | nz(fm(Z, sv)));
        if (KN & K_QCAP) {
            cQ += (u32)(nz(qh ^ fm(fs(fa(q, QC), ql), INV2)) | (1ull ^ lt(qh, TWO24)) |
                        (1ull ^ lt(fs(fs(QC, ql), qh), TWO24)));
        }
        cE += (u32)nz(fs(fa(fs(fm(omz, n), fm(q, S)), H), fa(eff, r)));
        const u64 rb = (1ull ^ lt(x0, TWO24)) | (1ull ^ lt(x1, L1)) | (1ull ^ lt(x2, L2));
        const u64 srec = fa(fa(y0, fm(y1, TWO24)), fm(y2, TWO48));
        const u64 sb = nz(srec ^ sv) | (1ull ^ lt(y0, TWO24)) | (1ull ^ lt(y1, L1)) | (1ull ^ lt(y2, L2));
        c0 += (u32)(sb & is0w);
        cR += (u32)(rb | (sb & (1ull ^ is0w)));
        cN += (u32)(1ull ^ (canon(q) & canon(ql) & canon(qh) & canon(x0) & canon(x1) & canon(x2) & canon(y0) &
                            canon(y1) & canon(y2)));
        const u64 c = co[j];
        pq = fa(pq, fm(c, q));
        pr = fa(pr, fm(c, r));
    }
    cI = __reduce_add_sync(FULL, cI);
    cL = __reduce_add_sync(FULL, cL);
    cZ = __reduce_add_sync(FULL, cZ);
    cQ = __reduce_add_sync(FULL, cQ);
    cE = __reduce_add_sync(FULL, cE);
    cR = __reduce_add_sync(FULL, cR);
    c0 = __reduce_add_sync(FULL, c0);
    cN = __reduce_add_sync(FULL, cN);
    for (int o = 16; o > 0; o >>= 1) {
        pq = fa(pq, __shfl_xor_sync(FULL, pq, o));
        pr = fa(pr, __shfl_xor_sync(FULL, pr, o));
    }
    if (lane == 0) {
        u64* wk = a.work + ((u64)m * (u64)a.rows + (u64)s) * NWORK;
        wk[0] = fm(OH, pq);
        wk[1] = fm(OH, pr);
        wk[2] = fm(OH, S);
        wk[3] = fm(OH, H);
        atomicAdd(&sc[C_BLKFLAGS], (u32)f_blk);
        atomicAdd(&sc[C_FARFLAG], (u32)f_far);
        atomicAdd(&sc[C_SHIFTBIND], (u32)f_bind);
        atomicAdd(&sc[C_FARRANGE], (u32)f_frng);
        atomicAdd(&sc[C_SHIFTLOOKUP], (u32)f_look);
        atomicAdd(&sc[C_TBOOL], (u32)f_tb);
        atomicAdd(&sc[C_TONEHOT], (u32)f_toh);
        atomicAdd(&sc[C_SHAPE], (u32)f_shape);
        atomicAdd(&sc[C_TCASE1], (u32)f_c1);
        atomicAdd(&sc[C_NONCANON], (u32)(f_rcan + cN));
        atomicAdd(&sc[C_INACTIVE], (u32)cI);
        atomicAdd(&sc[C_LSBBOOL], (u32)cL);
        atomicAdd(&sc[C_ZEROROW], (u32)cZ);
        atomicAdd(&sc[C_QCAP], (u32)cQ);
        atomicAdd(&sc[C_REMEQ], (u32)cE);
        atomicAdd(&sc[C_REMRANGE], (u32)cR);
        atomicAdd(&sc[C_SHIFT0], (u32)c0);
        if (a.has_bflags) {
            const u32 bits =
                (u32)(f_blk << C_BLKFLAGS | f_far << C_FARFLAG | f_bind << C_SHIFTBIND | f_frng << C_FARRANGE |
                      f_look << C_SHIFTLOOKUP | f_tb << C_TBOOL | f_toh << C_TONEHOT | f_shape << C_SHAPE |
                      f_c1 << C_TCASE1 | (f_rcan | nz(cN)) << C_NONCANON | nz(cI) << C_INACTIVE |
                      nz(cL) << C_LSBBOOL | nz(cZ) << C_ZEROROW | nz(cQ) << C_QCAP | nz(cE) << C_REMEQ |
                      nz(cR) << C_REMRANGE | nz(c0) << C_SHIFT0);
            atomicOr(&a.bflags[b], bits);
        }
    }
    flush_counts(a, sc);
}

// One CTA per block: block flags, booleans, sum leg_sel = blk_nz (with the
// rows' tight_row_oh (1 - row_nz) = 0, a block with blk_nz = 1 has an active
// row), sum tight_col_oh = opt_a (1 - tight_is_sh0) with opt_a = blk_nz (1 -
// at_floor), the extraction of (tight_q, tight_r_val, tight_S, tight_S_half),
// the residual Case 1 rule, tight_slack and the binade-edge pin.
template <u32 KN>
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_chk_tight_k(const __grid_constant__ Args a) {
    __shared__ u64 s_v[10][WPB];
    __shared__ unsigned int sc[NCLS];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int k = tid; k < NCLS; k += TPB) sc[k] = 0;
    const long long b = blockIdx.x, r0 = b << LOG_BLOCK;
    const int nid = a.n_legs << LOG_BLOCK, nb = a.nb, C = 1 << a.logc;
    const u64 rs = a.rstride;
    u64 tq = 0, tr = 0, ts = 0, th = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    for (int id = tid; id < nid; id += TPB) {
        const int m = id >> LOG_BLOCK;
        const long long s = r0 + (id & (BLOCK - 1));
        const u64* wk = a.work + ((u64)m * (u64)a.rows + (u64)s) * NWORK;
        tq = fa(tq, wk[0]);
        tr = fa(tr, wk[1]);
        ts = fa(ts, wk[2]);
        th = fa(th, wk[3]);
        const u64 oh = a.row[((u64)m * NRC + ROH) * rs + (u64)s];
        o0 = fa(o0, m == 0 ? oh : 0ull);
        o1 = fa(o1, m == 1 ? oh : 0ull);
        o2 = fa(o2, m == 2 ? oh : 0ull);
        o3 = fa(o3, m == 3 ? oh : 0ull);
    }
    u64 cs = 0, cb = 0;
    for (int j = tid; j < C; j += TPB) {
        const u64 c = a.colh[((u64)b << a.logc) + (u64)j];
        cs = fa(cs, c);
        cb |= lt(1, c) | ((1ull ^ canon(c)) << 1);
    }
    for (int o = 16; o > 0; o >>= 1) {
        tq = fa(tq, __shfl_xor_sync(FULL, tq, o));
        tr = fa(tr, __shfl_xor_sync(FULL, tr, o));
        ts = fa(ts, __shfl_xor_sync(FULL, ts, o));
        th = fa(th, __shfl_xor_sync(FULL, th, o));
        o0 = fa(o0, __shfl_xor_sync(FULL, o0, o));
        o1 = fa(o1, __shfl_xor_sync(FULL, o1, o));
        o2 = fa(o2, __shfl_xor_sync(FULL, o2, o));
        o3 = fa(o3, __shfl_xor_sync(FULL, o3, o));
        cs = fa(cs, __shfl_xor_sync(FULL, cs, o));
        cb |= __shfl_xor_sync(FULL, cb, o);
    }
    if (lane == 0) {
        s_v[0][w] = tq;
        s_v[1][w] = tr;
        s_v[2][w] = ts;
        s_v[3][w] = th;
        s_v[4][w] = o0;
        s_v[5][w] = o1;
        s_v[6][w] = o2;
        s_v[7][w] = o3;
        s_v[8][w] = cs;
        s_v[9][w] = cb;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int k = 1; k < WPB; k++) {
            s_v[0][0] = fa(s_v[0][0], s_v[0][k]);
            s_v[1][0] = fa(s_v[1][0], s_v[1][k]);
            s_v[2][0] = fa(s_v[2][0], s_v[2][k]);
            s_v[3][0] = fa(s_v[3][0], s_v[3][k]);
            s_v[4][0] = fa(s_v[4][0], s_v[4][k]);
            s_v[5][0] = fa(s_v[5][0], s_v[5][k]);
            s_v[6][0] = fa(s_v[6][0], s_v[6][k]);
            s_v[7][0] = fa(s_v[7][0], s_v[7][k]);
            s_v[8][0] = fa(s_v[8][0], s_v[8][k]);
            s_v[9][0] |= s_v[9][k];
        }
        tq = s_v[0][0];
        tr = s_v[1][0];
        ts = s_v[2][0];
        th = s_v[3][0];
        cs = s_v[8][0];
        cb = s_v[9][0];
        const u64* bk = a.blk + b;
        const u64 be = bk[BE * nb], bnz = bk[BNZ * nb], is0 = bk[BIS0 * nb], edge = bk[BEDGE * nb];
        const u64 sig = bk[BSIG * nb], bq = bk[BQ * nb], br = bk[BR * nb], bs = bk[BS * nb], bh = bk[BSH * nb];
        const u64 babs = bk[BABS * nb], bslk = bk[BSLK * nb], brem = bk[BREM * nb], besl = bk[BESL * nb];
        const u64 l0 = bk[(BLEG + 0) * nb], l1 = bk[(BLEG + 1) * nb], l2 = bk[(BLEG + 2) * nb];
        const u64 l3 = bk[(BLEG + 3) * nb];
        const u64 opt = fm(bnz, fs(1, bk[BATF * nb]));
        const int nl = a.n_legs;
        const u64 f_blk = lt(1, bnz) | nz(fm(fs(1, bnz), be));
        const u64 f_tb =
            lt(1, is0) | lt(1, edge) | lt(1, l0) | lt(1, l1) | lt(1, l2) | lt(1, l3) | (cb & 1ull);
        const u64 f_sig = (KN & K_SIG_BOOL) ? lt(1, sig) : 0ull;
        u64 f_oh = nz(fa(fa(l0, l1), fa(l2, l3)) ^ ((KN & K_TSEL_BNZ) ? bnz : opt)) | nz(cs ^ fm(opt, fs(1, is0)));
        f_oh |= nl > 0 ? nz(s_v[4][0] ^ l0) : nz(l0);
        f_oh |= nl > 1 ? nz(s_v[5][0] ^ l1) : nz(l1);
        f_oh |= nl > 2 ? nz(s_v[6][0] ^ l2) : nz(l2);
        f_oh |= nl > 3 ? nz(s_v[7][0] ^ l3) : nz(l3);
        const u64 sgn = fs(1, fa(sig, sig));
        const u64 f_ex = nz(tq ^ bq) | nz(tr ^ br) | nz(ts ^ bs) | nz(th ^ bh) | nz(babs ^ fm(sgn, bq)) |
                         nz(brem ^ fm(sgn, fs(br, bh)));
        u64 f_c1 = 0;
        if (KN & K_RES_GATE) {
            if (a.sm0 && nl > 0) f_c1 |= nz(fm(fm(is0, l0), fs(fs(be, fi(a.e0[r0])), 1)));
            if (a.sm1 && nl > 1) f_c1 |= nz(fm(fm(is0, l1), fs(fs(be, fi(a.e1[r0])), 1)));
            if (a.sm2 && nl > 2) f_c1 |= nz(fm(fm(is0, l2), fs(fs(be, fi(a.e2[r0])), 1)));
            if (a.sm3 && nl > 3) f_c1 |= nz(fm(fm(is0, l3), fs(fs(be, fi(a.e3[r0])), 1)));
        }
        const u64 half = 1ull << (a.wq - 1);
        const u64 gate2 = fm(opt, fs(1, is0));
        const u64 ge = fm(gate2, edge);
        const u64 f_slk = nz(bslk ^ fm(fm(gate2, fs(1, edge)), fs(babs, half + 1))) | (1ull ^ lt(bslk, TWO24));
        u64 f_edge = nz(fm(ge, fs(babs, half))) | nz(besl ^ fm(ge, fs(fs(fm(4, brem), bs), 1)));
        if (KN & K_EDGE_SLACK) f_edge |= 1ull ^ lt(besl, 1ull << a.ebits);
        u64 bcan = 1;
#pragma unroll
        for (int k = 0; k < NBC; k++) bcan &= canon(bk[k * nb]);
        const u64 f_can = (1ull ^ bcan) | (cb >> 1);
        sc[C_BLKFLAGS] += f_blk;
        sc[C_TBOOL] += f_tb;
        sc[C_TSIG] += f_sig;
        sc[C_TONEHOT] += f_oh;
        sc[C_TEXTRACT] += f_ex;
        sc[C_TCASE1] += f_c1;
        sc[C_TSLACK] += f_slk;
        sc[C_TEDGE] += f_edge;
        sc[C_NONCANON] += f_can;
        if (a.has_bflags) {
            atomicOr(&a.bflags[b], (u32)(f_blk << C_BLKFLAGS | f_tb << C_TBOOL | f_sig << C_TSIG |
                                         f_oh << C_TONEHOT | f_ex << C_TEXTRACT | f_c1 << C_TCASE1 |
                                         f_slk << C_TSLACK | f_edge << C_TEDGE | f_can << C_NONCANON));
        }
    }
    flush_counts(a, sc);
}

// One CTA per floor group: the Option (b) floor of 2.3 item 5 (v2.4; at_floor
// is xfl_tight, blk_max is blk_max_oh). at_floor, blk_max, grp_nz boolean;
// at_floor and blk_max only on active blocks and apart;
// sum blk_max == grp_nz; blk_max (e_max - e_blk) == 0; at_floor (e_blk - e_max
// + 6) == 0; blk_nz (e_max - e_blk) in [0, 7); is_sh0 at_floor == 0; grp_nz
// and e_max constant over the group, grp_nz >= blk_nz, e_max 0 off grp_nz.
template <u32 KN>
__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_chk_floor_k(const __grid_constant__ Args a) {
    __shared__ u64 s_s[WPB];
    __shared__ unsigned int sc[NCLS];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nb = a.nb, fb = a.floor_blocks;
    for (int k = tid; k < NCLS; k += TPB) sc[k] = 0;
    __syncthreads();
    const long long b0 = (long long)blockIdx.x * fb;
    const u64 g_nz = a.blk[BGNZ * nb + b0], g_em = a.blk[BEMAX * nb + b0];
    u64 sb = 0;
    u32 cnt = 0;
    for (int k = tid; k < fb; k += TPB) {
        const long long b = b0 + k;
        const u64* bk = a.blk + b;
        const u64 be = bk[BE * nb], bnz = bk[BNZ * nb], atf = bk[BATF * nb], bmx = bk[BMAX * nb];
        const u64 gnz = bk[BGNZ * nb], em = bk[BEMAX * nb], is0 = bk[BIS0 * nb];
        sb = fa(sb, bmx);
        u64 f = 0;
        if (KN & K_FLOOR) {
            const u64 d = fs(em, be), omb = fs(1, bnz), omg = fs(1, gnz);
            f = lt(1, atf) | lt(1, bmx) | lt(1, gnz) | nz(fm(atf, omb)) | nz(fm(bmx, omb)) | nz(fm(bmx, atf)) |
                nz(fm(bmx, d)) | nz(fm(atf, fs(fa(be, FLOOR_BINADES), em))) |
                (1ull ^ lt(fm(bnz, d), FLOOR_BINADES + 1)) | nz(fm(is0, atf)) | nz(fm(omg, bnz)) |
                nz(fm(omg, em)) | nz(gnz ^ g_nz) | nz(em ^ g_em);
        }
        cnt += (u32)f;
        if (a.has_bflags) atomicOr(&a.bflags[b], (u32)f << C_BLKFLOOR);
    }
    cnt = __reduce_add_sync(FULL, cnt);
    for (int o = 16; o > 0; o >>= 1) sb = fa(sb, __shfl_xor_sync(FULL, sb, o));
    if (lane == 0) {
        s_s[w] = sb;
        atomicAdd(&sc[C_BLKFLOOR], cnt);
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int k = 1; k < WPB; k++) s_s[0] = fa(s_s[0], s_s[k]);
        const u64 fg = (KN & K_FLOOR) ? nz(s_s[0] ^ g_nz) : 0ull;
        sc[C_BLKFLOOR] += (u32)fg;
        if (a.has_bflags) atomicOr(&a.bflags[b0], (u32)fg << C_BLKFLOOR);
    }
    flush_counts(a, sc);
}

// ---- N8 fixed shift (q = RNE(x / 2^sh), r_val = x - q 2^sh + 2^(sh-1) - q_lsb)
// r_one = [r_val == 2^24] and s_one = [s_val == 2^24] carry the 25th bit of
// the 2 RNE ties at sh = 24 (v2.4).

__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_fix_pack_k(const __grid_constant__ Args a) {
    __shared__ unsigned int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    const u64 S = 1ull << a.fsh, H = S >> 1, es = a.estride, QC = (u64)a.fqcap;
    u64 wide = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.rows; i += (long long)gridDim.x * TPB) {
        const i64 x = a.n0[i];
        const i64 q = srne(x, (u64)a.fsh);
        const u64 ql = (u64)q & 1ull;
        a.elem[FQ * es + (u64)i] = fi(q);
        a.elem[FQL * es + (u64)i] = ql;
        a.elem[FQH * es + (u64)i] = fm(fs(fa(fi(q), QC), ql), INV2);
        const u64 rv = fs(fa(fs(fi(x), fm(fi(q), S)), H), ql);
        const u64 sv = fs(fs(S, ql + ql), rv);
        a.elem[FR * es + (u64)i] = rv;
        a.elem[FR1 * es + (u64)i] = eq(rv, TWO24);
        a.elem[FS1 * es + (u64)i] = eq(sv, TWO24);
        wide += (1ull ^ lt(uabs((u64)x), 1ull << 62)) | lt(QC, uabs((u64)q));
    }
    atomicAdd(&s_bad, (u32)wide);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(a.n_bad, (unsigned long long)s_bad);
}

__global__ void __maxnreg__(TV_B3N_MAXREG) tv_b3n_fix_chk_k(const __grid_constant__ Args a) {
    __shared__ unsigned int sc[NCLS];
    for (int k = threadIdx.x; k < NCLS; k += TPB) sc[k] = 0;
    __syncthreads();
    const u64 S = 1ull << a.fsh, H = S >> 1, es = a.estride, QC = (u64)a.fqcap;
    u64 cf = 0, cq = 0, cn = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.rows; i += (long long)gridDim.x * TPB) {
        const u64 q = a.elem[FQ * es + (u64)i], ql = a.elem[FQL * es + (u64)i];
        const u64 qh = a.elem[FQH * es + (u64)i], r = a.elem[FR * es + (u64)i];
        const u64 r1 = a.elem[FR1 * es + (u64)i], s1 = a.elem[FS1 * es + (u64)i];
        const u64 rhs = fa(fs(fa(fm(q, S), ql), H), r);
        const u64 sv = fs(fs(S, fa(ql, ql)), r);
        cf += lt(1, ql) | nz(fi(a.n0[i]) ^ rhs) | lt(1, r1) | lt(1, s1) | (1ull ^ lt(fs(r, r1), TWO24)) |
              (1ull ^ lt(fs(sv, s1), TWO24));
        cq += nz(qh ^ fm(fs(fa(q, QC), ql), INV2)) | (1ull ^ lt(qh, TWO24)) | (1ull ^ lt(fs(fs(QC, ql), qh), TWO24));
        cn += 1ull ^ (canon(q) & canon(ql) & canon(qh) & canon(r) & canon(r1) & canon(s1));
    }
    atomicAdd(&sc[C_FIXED], (u32)cf);
    atomicAdd(&sc[C_QCAP], (u32)cq);
    atomicAdd(&sc[C_NONCANON], (u32)cn);
    flush_counts(a, sc);
}

// ---- Host side: shape checks, spans, launches

inline int launched() {
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? 0 : (int)e;
}
inline unsigned grid_of(long long n) {
    const long long b = (n + TPB - 1) / TPB;
    return (unsigned)(b < MAX_GRID ? b : MAX_GRID);
}

typedef unsigned __int128 u128;
struct Span {
    u128 p, len;
};
inline Span span(const void* p, u128 len) { return Span{(u128)(uintptr_t)p, p != nullptr ? len : 0}; }
inline Span soa_span(const void* p, uint64_t stride, long long n, int ncols, int width) {
    return span(p, ((u128)(ncols - 1) * stride + (u128)n) * (u128)width);
}
inline bool overlap(const Span& a, const Span& b) {
    return a.len != 0 && b.len != 0 && a.p < b.p + b.len && b.p < a.p + a.len;
}
// Every output span is apart from the other outputs and from every input.
inline bool apart(const Span* out, int no, const Span* in, int ni) {
    for (int j = 0; j < no; j++) {
        for (int k = j + 1; k < no; k++)
            if (overlap(out[j], out[k])) return false;
        for (int k = 0; k < ni; k++)
            if (overlap(out[j], in[k])) return false;
    }
    return true;
}
inline bool stride_ok(uint64_t s, long long n) { return s >= (uint64_t)n && s <= MAX_STRIDE; }
inline bool al(const void* p, uintptr_t k) { return ((uintptr_t)p & (k - 1)) == 0; }

// Nulls first (-1), then the public shape (-2). Fills the leg part of Args and
// the input spans (3 per leg). floor_blocks: a power of 2 dividing rows / 128.
inline int fill_group(Args& a, const TvB3NormLeg* legs, int n_legs, long long rows, int width, int w_q,
                      int floor_blocks, Span* in, int& ni) {
    if (legs == nullptr) return -1;
    if (n_legs < 1 || n_legs > MAX_LEGS) return -2;
    for (int m = 0; m < n_legs; m++)
        if (!legs[m].n || !legs[m].e_in || !legs[m].row_nz) return -1;
    if (rows <= 0 || rows % BLOCK != 0 || rows > MAX_ROWS) return -2;
    if (width < 1 || width > (1 << MAX_LOGC) || (width & (width - 1)) != 0) return -2;
    if (rows * (long long)width > MAX_ELEMS || w_q < 2 || w_q > 23) return -2;
    if (floor_blocks < 1 || (floor_blocks & (floor_blocks - 1)) != 0 || (rows / BLOCK) % floor_blocks != 0)
        return -2;
    int logc = 0;
    while ((1 << logc) < width) logc++;
    const int64_t* np[MAX_LEGS];
    const int32_t* ep[MAX_LEGS];
    const uint8_t* zp[MAX_LEGS];
    int lm[MAX_LEGS], sm[MAX_LEGS];
    int ebits = 48;
    ni = 0;
    for (int m = 0; m < MAX_LEGS; m++) {
        const TvB3NormLeg& l = legs[m < n_legs ? m : 0];
        if (l.n_limbs < 1 || l.n_limbs > 3 || l.sh_min < 0 || l.sh_min > 1) return -2;
        if (l.sh_min == 1 && l.n_limbs != 1) return -2;
        if (!al(l.n, 8) || !al(l.e_in, 4)) return -2;
        np[m] = l.n;
        ep[m] = l.e_in;
        zp[m] = l.row_nz;
        lm[m] = l.n_limbs;
        sm[m] = l.sh_min;
        if (m < n_legs) {
            if (l.n_limbs == 3) ebits = 60;
            in[ni++] = span(l.n, (u128)rows * (u128)width * 8);
            in[ni++] = span(l.e_in, (u128)rows * 4);
            in[ni++] = span(l.row_nz, (u128)rows);
        }
    }
    a.n0 = np[0];
    a.n1 = np[1];
    a.n2 = np[2];
    a.n3 = np[3];
    a.e0 = ep[0];
    a.e1 = ep[1];
    a.e2 = ep[2];
    a.e3 = ep[3];
    a.z0 = zp[0];
    a.z1 = zp[1];
    a.z2 = zp[2];
    a.z3 = zp[3];
    a.lm0 = lm[0];
    a.lm1 = lm[1];
    a.lm2 = lm[2];
    a.lm3 = lm[3];
    a.sm0 = sm[0];
    a.sm1 = sm[1];
    a.sm2 = sm[2];
    a.sm3 = sm[3];
    a.rows = rows;
    a.n_legs = n_legs;
    a.logc = logc;
    a.wq = w_q;
    a.nb = (int)(rows / BLOCK);
    a.floor_blocks = floor_blocks;
    a.ebits = ebits;
    return 0;
}

inline long long work_words(int n_legs, long long rows) {
    return (long long)n_legs * rows * NWORK + 2 * (rows / BLOCK);
}

inline int pack_impl(const TvB3NormLeg* legs, int n_legs, long long rows, int width, int w_q, int floor_blocks,
                     const TvB3NormOut& o, int32_t* d_e_blk, uint64_t* d_work, unsigned long long* d_n_bad,
                     uint32_t* d_or_bad, cudaStream_t st) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!o.elem || !o.row || !o.blk || !o.colh || !d_work || !d_n_bad || !d_or_bad) return -1;
    Args a{};
    Span in[3 * MAX_LEGS];
    int ni = 0;
    if (const int rc = fill_group(a, legs, n_legs, rows, width, w_q, floor_blocks, in, ni)) return rc;
    const long long E = rows * (long long)width, nb = rows / BLOCK;
    if (!stride_ok(o.estride, E) || !stride_ok(o.rstride, rows)) return -2;
    if (!al(o.elem, 8) || !al(o.row, 8) || !al(o.blk, 8) || !al(o.colh, 8) || !al(d_work, 8) ||
        !al(d_n_bad, 8) || !al(d_or_bad, 4) || !al(d_e_blk, 4))
        return -2;
    const Span out[8] = {soa_span(o.elem, o.estride, E, n_legs * NEC, 8),
                         soa_span(o.row, o.rstride, rows, n_legs * NRC, 8),
                         span(o.blk, (u128)nb * NBC * 8),
                         span(o.colh, (u128)nb * (u128)width * 8),
                         span(d_work, (u128)work_words(n_legs, rows) * 8),
                         span(d_e_blk, (u128)nb * 4),
                         span(d_n_bad, 8),
                         span(d_or_bad, 4)};
    if (!apart(out, 8, in, ni)) return -2;
    a.elem = reinterpret_cast<u64*>(o.elem);
    a.row = reinterpret_cast<u64*>(o.row);
    a.blk = reinterpret_cast<u64*>(o.blk);
    a.colh = reinterpret_cast<u64*>(o.colh);
    a.work = reinterpret_cast<u64*>(d_work);
    a.eblk = d_e_blk;
    a.n_bad = d_n_bad;
    a.or_bad = d_or_bad;
    a.estride = o.estride;
    a.rstride = o.rstride;
    a.has_eblk = d_e_blk != nullptr;
    const dim3 rg((unsigned)(rows / WPB), (unsigned)n_legs);
    tv_b3n_rows_k<<<rg, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_pin_raw_k<<<(unsigned)nb, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_blk_floor_k<<<(unsigned)(nb / floor_blocks), TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_row_meta_k<<<(unsigned)nb, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_elem_k<<<rg, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_tight_k<<<(unsigned)nb, TPB, 0, st>>>(a);
    return launched();
}

template <u32 KN>
int check_impl(const TvB3NormLeg* legs, int n_legs, long long rows, int width, int w_q, int floor_blocks,
               const TvB3NormWit& wt, uint64_t* d_work, unsigned long long* d_n_bad, unsigned long long* d_fail,
               uint32_t* d_blk_flags, cudaStream_t st) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!wt.elem || !wt.row || !wt.blk || !wt.colh || !d_work || !d_n_bad || !d_fail) return -1;
    Args a{};
    Span in[3 * MAX_LEGS + 4];
    int ni = 0;
    if (const int rc = fill_group(a, legs, n_legs, rows, width, w_q, floor_blocks, in, ni)) return rc;
    const long long E = rows * (long long)width, nb = rows / BLOCK;
    if (!stride_ok(wt.estride, E) || !stride_ok(wt.rstride, rows)) return -2;
    if (!al(wt.elem, 8) || !al(wt.row, 8) || !al(wt.blk, 8) || !al(wt.colh, 8) || !al(d_work, 8) ||
        !al(d_n_bad, 8) || !al(d_fail, 8) || !al(d_blk_flags, 4))
        return -2;
    in[ni++] = soa_span(wt.elem, wt.estride, E, n_legs * NEC, 8);
    in[ni++] = soa_span(wt.row, wt.rstride, rows, n_legs * NRC, 8);
    in[ni++] = span(wt.blk, (u128)nb * NBC * 8);
    in[ni++] = span(wt.colh, (u128)nb * (u128)width * 8);
    const Span out[4] = {span(d_work, (u128)work_words(n_legs, rows) * 8), span(d_n_bad, 8),
                         span(d_fail, (u128)NCLS * 8), span(d_blk_flags, (u128)nb * 4)};
    if (!apart(out, 4, in, ni)) return -2;
    a.elem = const_cast<u64*>(reinterpret_cast<const u64*>(wt.elem));
    a.row = const_cast<u64*>(reinterpret_cast<const u64*>(wt.row));
    a.blk = const_cast<u64*>(reinterpret_cast<const u64*>(wt.blk));
    a.colh = const_cast<u64*>(reinterpret_cast<const u64*>(wt.colh));
    a.work = reinterpret_cast<u64*>(d_work);
    a.n_bad = d_n_bad;
    a.fail = d_fail;
    a.bflags = d_blk_flags;
    a.estride = wt.estride;
    a.rstride = wt.rstride;
    a.has_bflags = d_blk_flags != nullptr;
    const dim3 rg((unsigned)(rows / WPB), (unsigned)n_legs);
    tv_b3n_chk_rows_k<KN><<<rg, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_chk_tight_k<KN><<<(unsigned)nb, TPB, 0, st>>>(a);
    if (const int rc = launched()) return rc;
    tv_b3n_chk_floor_k<KN><<<(unsigned)(nb / floor_blocks), TPB, 0, st>>>(a);
    return launched();
}

// q_cap must be even and below 2^24: the q_half form is then exactly |q| <= q_cap.
inline int fixed_common(const int64_t* d_x, long long n, int sh, long long q_cap, const void* d_out,
                        uint64_t stride) {
    if (!d_x || !d_out) return -1;
    if (n <= 0 || n > MAX_FIXED || sh < 1 || sh > 24 || !stride_ok(stride, n)) return -2;
    if (q_cap < 2 || q_cap >= (1ll << 24) || (q_cap & 1)) return -2;
    if (!al(d_x, 8) || !al(d_out, 8)) return -2;
    return 0;
}

}  // namespace tv_b3n

extern "C" {

// Words of d_work for a group (n_legs * n_rows * 4 + 2 * n_rows / 128); -2
// for a bad shape.
long long zkml_tv_b3_norm_work_words(int n_legs, long long n_rows) {
    using namespace tv_b3n;
    if (n_legs < 1 || n_legs > MAX_LEGS || n_rows <= 0 || n_rows % BLOCK != 0 || n_rows > MAX_ROWS) return -2;
    return work_words(n_legs, n_rows);
}
int zkml_tv_b3_norm_classes(void) { return tv_b3n::NCLS; }
const char* zkml_tv_b3_norm_class_name(int k) {
    return k >= 0 && k < tv_b3n::NCLS ? tv_b3n::CLS_NAME[k] : "";
}

// Pin e_blk per 128-row block over the active rows of n_legs legs, apply the
// Option (b) floor over each group of floor_blocks consecutive blocks (the
// normalizer site; 1 = Option (a) only) and write the whole witness (layout
// above). *d_n_bad gets 1 per refused row (|N| >= 2^62, a nonzero on an
// inactive row, row_nz_in > 1, |N| > 2^23 on a residual leg) and per refused
// block (e_blk outside int32, no tightness witness); *d_or_bad the reason
// bits. d_e_blk (optional) gets e_blk as int32. Returns 0, -1 (null), -2
// (shape: n_legs, limbs, sh_min, rows a multiple of 128, width a power of 2
// up to 4096, w_q in [2, 23], floor_blocks a power of 2 dividing n_rows /
// 128, strides, alignment, or an output overlapping another buffer) or a CUDA
// error code (a pending one is returned before any launch).
int zkml_tv_b3_norm_group_pin_and_pack_dev(const TvB3NormLeg* legs, int n_legs, long long n_rows, int width,
                                           int w_q, int floor_blocks, TvB3NormOut out, int32_t* d_e_blk,
                                           uint64_t* d_work, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                                           cudaStream_t stream) {
    return tv_b3n::pack_impl(legs, n_legs, n_rows, width, w_q, floor_blocks, out, d_e_blk, d_work, d_n_bad,
                             d_or_bad, stream);
}

// One leg: N (n_rows x width), e_in, row_nz_in, sh_min (1 = residual leg),
// n_limbs.
int zkml_tv_b3_norm_pin_and_pack_dev(long long n_rows, int width, int w_q, int floor_blocks, int sh_min,
                                     int n_limbs, const int64_t* d_N, const int32_t* d_e_in,
                                     const uint8_t* d_row_nz_in, TvB3NormOut out, int32_t* d_e_blk,
                                     uint64_t* d_work, unsigned long long* d_n_bad, uint32_t* d_or_bad,
                                     cudaStream_t stream) {
    const TvB3NormLeg leg{d_N, d_e_in, d_row_nz_in, n_limbs, sh_min};
    return tv_b3n::pack_impl(&leg, 1, n_rows, width, w_q, floor_blocks, out, d_e_blk, d_work, d_n_bad, d_or_bad,
                             stream);
}

// Every 2.3 constraint of the group over GF(p) and the canonical form of
// every witness word. d_fail[NCLS] gets the failures per class
// (zkml_tv_b3_norm_class_name), *d_n_bad their sum, d_blk_flags (optional)
// the class bits of each block. The caller zeroes them. Returns as the pack.
int zkml_tv_b3_norm_group_check_dev(const TvB3NormLeg* legs, int n_legs, long long n_rows, int width, int w_q,
                                    int floor_blocks, TvB3NormWit wit, uint64_t* d_work,
                                    unsigned long long* d_n_bad, unsigned long long* d_fail,
                                    uint32_t* d_blk_flags, cudaStream_t stream) {
    return tv_b3n::check_impl<tv_b3n::K_SPEC>(legs, n_legs, n_rows, width, w_q, floor_blocks, wit, d_work, d_n_bad,
                                              d_fail, d_blk_flags, stream);
}

int zkml_tv_b3_norm_check_dev(long long n_rows, int width, int w_q, int floor_blocks, int sh_min, int n_limbs,
                              const int64_t* d_N, const int32_t* d_e_in, const uint8_t* d_row_nz_in,
                              TvB3NormWit wit, uint64_t* d_work, unsigned long long* d_n_bad,
                              unsigned long long* d_fail, uint32_t* d_blk_flags, cudaStream_t stream) {
    const TvB3NormLeg leg{d_N, d_e_in, d_row_nz_in, n_limbs, sh_min};
    return tv_b3n::check_impl<tv_b3n::K_SPEC>(&leg, 1, n_rows, width, w_q, floor_blocks, wit, d_work, d_n_bad,
                                              d_fail, d_blk_flags, stream);
}

// N8: d_out[c * stride + i], c = q, q_lsb, q_half, r_val, r_one, s_one;
// *d_n_bad += 1 per |x| >= 2^62 or |q| > q_cap. sh in [1, 24]; q_cap = 2^23 +
// 64 for N8 (v2.3).
int zkml_tv_b3_norm_fixed_pack_dev(const int64_t* d_x, long long n, int sh, long long q_cap, uint64_t* d_out,
                                   uint64_t stride, unsigned long long* d_n_bad, cudaStream_t stream) {
    using namespace tv_b3n;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad) return -1;
    if (const int rc = fixed_common(d_x, n, sh, q_cap, d_out, stride)) return rc;
    if (!al(d_n_bad, 8)) return -2;
    const Span out[2] = {soa_span(d_out, stride, n, NFC, 8), span(d_n_bad, 8)};
    const Span in[1] = {span(d_x, (u128)n * 8)};
    if (!apart(out, 2, in, 1)) return -2;
    Args a{};
    a.n0 = d_x;
    a.elem = reinterpret_cast<u64*>(d_out);
    a.n_bad = d_n_bad;
    a.estride = stride;
    a.rows = n;
    a.fsh = sh;
    a.fqcap = q_cap;
    tv_b3n_fix_pack_k<<<grid_of(n), TPB, 0, stream>>>(a);
    return launched();
}

// N8 check: q_lsb, r_one, s_one boolean, x == q 2^sh + q_lsb - 2^(sh-1) +
// r_val, r_val - r_one and s_val - s_one in [0, 2^24) with s_val = 2^sh - 2
// q_lsb - r_val (FixedRne); q_half == (q + q_cap - q_lsb) / 2 with q_half and
// q_cap - q_lsb - q_half in [0, 2^24) (NormQcapRange); canonical words.
int zkml_tv_b3_norm_fixed_check_dev(const int64_t* d_x, long long n, int sh, long long q_cap, const uint64_t* d_out,
                                    uint64_t stride, unsigned long long* d_n_bad, unsigned long long* d_fail,
                                    cudaStream_t stream) {
    using namespace tv_b3n;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad || !d_fail) return -1;
    if (const int rc = fixed_common(d_x, n, sh, q_cap, d_out, stride)) return rc;
    if (!al(d_n_bad, 8) || !al(d_fail, 8)) return -2;
    const Span out[2] = {span(d_n_bad, 8), span(d_fail, (u128)NCLS * 8)};
    const Span in[2] = {span(d_x, (u128)n * 8), soa_span(d_out, stride, n, NFC, 8)};
    if (!apart(out, 2, in, 2)) return -2;
    Args a{};
    a.n0 = d_x;
    a.elem = const_cast<u64*>(reinterpret_cast<const u64*>(d_out));
    a.n_bad = d_n_bad;
    a.fail = d_fail;
    a.estride = stride;
    a.rows = n;
    a.fsh = sh;
    a.fqcap = q_cap;
    tv_b3n_fix_chk_k<<<grid_of(n), TPB, 0, stream>>>(a);
    return launched();
}

// Zero bytes of a device buffer on the stream (witness, work or counters).
// Returns 0, -1 (null), the memset error, or else the pending CUDA error,
// which it does not clear.
int zkml_tv_b3_norm_scrub_dev(void* d_buf, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (d_buf == nullptr) return -1;
    const cudaError_t e = cudaMemsetAsync(d_buf, 0, bytes, stream);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaPeekAtLastError();
}

}  // extern "C"

// =========================================================================================
#ifdef TV_BWD_NORM_B3_MAIN

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace tv_b3n;
typedef __int128 i128;

static int g_ok = 0, g_bad = 0;
static bool g_no_plant = false;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            exit(2);                                                                             \
        }                                                                                        \
    } while (0)
#define CHECK(c, ...)                \
    do {                             \
        if (c) {                     \
            g_ok++;                  \
        } else {                     \
            g_bad++;                 \
            printf("CHECK FAIL ");   \
            printf(__VA_ARGS__);     \
            printf("\n");            \
        }                            \
    } while (0)

// ---- CPU twin: the same semantics from the spec and bwd_e4m3_ref.rs, in
// i128 integers and a plain Goldilocks reduction (no device code shared).

static u64 hred(u128 x) {
    const i128 lo = (i128)(u64)x;
    const u64 hi = (u64)(x >> 64);
    i128 t = lo + (i128)(hi & 0xFFFFFFFFull) * (i128)0xFFFFFFFFll - (i128)(hi >> 32);
    while (t < 0) t += (i128)P;
    while (t >= (i128)P) t -= (i128)P;
    return (u64)t;
}
static u64 hadd(u64 a, u64 b) { return hred((u128)a + b); }
static u64 hsub(u64 a, u64 b) { return hred((u128)hred(a) + P - hred(b)); }
static u64 hmul(u64 a, u64 b) { return hred((u128)a * b); }
static u64 hfe(i128 x) { return x >= 0 ? hred((u128)x) : hsub(0, hred((u128)(-x))); }
static i64 hto(u64 a) { return a <= HALFP ? (i64)a : -(i64)(P - a); }
static i128 hrne(i128 n, u32 sh) {
    if (sh == 0) return n;
    if (sh >= 126) return 0;
    const i128 one = 1;
    const i128 fl = n >> sh;
    const i128 rem = n - fl * (one << sh);
    const i128 half = one << (sh - 1);
    return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}
static u32 hbitlen(u128 x) {
    u32 n = 0;
    while (x) {
        n++;
        x >>= 1;
    }
    return n;
}
static u32 hminsh(u128 amax, int wq) {
    const i128 lim = (i128)1 << wq;
    if ((i128)amax <= lim) return 0;
    u32 sh = hbitlen(amax) - (u32)wq - 1;
    while (hrne((i128)amax, sh) > lim) sh++;
    return sh;
}
static u128 habs(i64 x) { return x < 0 ? (u128)(-(i128)x) : (u128)x; }

struct HLeg {
    std::vector<i64> n;
    std::vector<int32_t> e;
    std::vector<uint8_t> z;
    int limbs = 2, shmin = 0;
};
static int hflush(const HLeg& l) { return l.shmin ? 24 : (l.limbs == 3 ? 60 : 48); }

struct HGroup {
    std::vector<HLeg> legs;
    long long rows = 0;
    int C = 1, wq = 23;
    int fb = 1;  // blocks per Option (b) floor group
    int nl() const { return (int)legs.size(); }
    long long nb() const { return rows / BLOCK; }
    long long E() const { return rows * C; }
    int ebits() const {
        int e = 48;
        for (const HLeg& l : legs) e = std::max(e, l.limbs >= 3 ? 60 : 48);
        return e;
    }
};

struct HShift {
    u64 s = 0, sh = 0, qc = 0, is0 = 0, z = 0;
};
// NormShift[cap] (norm_shift of the reference); false off the table.
static bool hshift(const HLeg& l, int wq, u64 cap, HShift& t) {
    t = HShift{};
    if (cap > 63 || (l.shmin && cap == 0)) return false;
    const int sh = (int)cap;
    if (sh >= hflush(l)) {
        t.z = 1;
        return true;
    }
    const int qe = std::min(wq, std::max(62 - sh, 0));
    t.s = 1ull << sh;
    t.sh = sh ? 1ull << (sh - 1) : 0;
    t.qc = 1ull << qe;
    t.is0 = sh == 0;
    return true;
}

struct HWit {
    std::vector<u64> elem, row, blk, colh;
    std::vector<int32_t> eblk;
    u64 n_bad = 0;
    u32 or_bad = 0;
    void init(const HGroup& g) {
        elem.assign((size_t)g.nl() * NEC * g.E(), 0);
        row.assign((size_t)g.nl() * NRC * g.rows, 0);
        blk.assign((size_t)NBC * g.nb(), 0);
        colh.assign((size_t)g.nb() * g.C, 0);
        eblk.assign(g.nb(), 0);
        n_bad = 0;
        or_bad = 0;
    }
    u64& el(const HGroup& g, int m, int c, long long i) { return elem[((size_t)m * NEC + c) * g.E() + i]; }
    u64 el(const HGroup& g, int m, int c, long long i) const { return elem[((size_t)m * NEC + c) * g.E() + i]; }
    u64& rw(const HGroup& g, int m, int c, long long s) { return row[((size_t)m * NRC + c) * g.rows + s]; }
    u64 rw(const HGroup& g, int m, int c, long long s) const { return row[((size_t)m * NRC + c) * g.rows + s]; }
    u64& bk(const HGroup& g, int c, long long b) { return blk[(size_t)c * g.nb() + b]; }
    u64 bk(const HGroup& g, int c, long long b) const { return blk[(size_t)c * g.nb() + b]; }
};

struct Choice {
    int kind = 0;  // 0 inactive, 1 Case 1, 2 Case 2, 3 row only (at the floor)
    int m = 0;
    long long s = 0;
    int j = 0;
    bool edge = false;
};

static void limbs3(u64 v, u64& l0, u64& l1, u64& l2) {
    l0 = v & M24;
    l1 = (v >> 24) & M24;
    l2 = v >> 48;
}
static u64 hrec(u64 l0, u64 l1, u64 l2) { return hadd(hadd(l0, hmul(l1, TWO24)), hmul(l2, TWO48)); }

// The floor words of a group from given at_floor bits: e_max = max e_blk over
// active blocks, blk_max on the first block at e_max, grp_nz.
static void host_set_floor(const HGroup& g, HWit& w, const std::vector<i64>& e, const std::vector<u64>& atf) {
    for (long long b0 = 0; b0 < g.nb(); b0 += g.fb) {
        bool gnz = false;
        i64 em = 0;
        for (long long b = b0; b < b0 + g.fb; b++)
            if (w.bk(g, BNZ, b)) {
                em = gnz ? std::max(em, e[b]) : e[b];
                gnz = true;
            }
        long long bm = -1;
        for (long long b = b0; b < b0 + g.fb && bm < 0; b++)
            if (w.bk(g, BNZ, b) && e[b] == em) bm = b;
        for (long long b = b0; b < b0 + g.fb; b++) {
            w.bk(g, BATF, b) = atf[b];
            w.bk(g, BMAX, b) = b == bm;
            w.bk(g, BGNZ, b) = gnz;
            w.bk(g, BEMAX, b) = hfe(em);
        }
    }
}

// Rows and elements of the witness at a given e_blk (build_norm_witness, first
// half), with at_floor = 0. False if a shift is negative or off NormShift.
static bool host_build_rows(const HGroup& g, const std::vector<i64>& e_blk, HWit& w) {
    w.init(g);
    const long long nb = g.nb();
    for (long long b = 0; b < nb; b++) {
        u64 bnz = 0;
        for (const HLeg& l : g.legs)
            for (long long s = b * BLOCK; s < (b + 1) * BLOCK; s++) bnz |= l.z[s] == 1;
        w.bk(g, BE, b) = hfe(e_blk[b]);
        w.bk(g, BNZ, b) = bnz;
        w.eblk[b] = (int32_t)e_blk[b];
    }
    host_set_floor(g, w, e_blk, std::vector<u64>(nb, 0));
    for (int m = 0; m < g.nl(); m++) {
        const HLeg& l = g.legs[m];
        for (long long s = 0; s < g.rows; s++) {
            const long long b = s / BLOCK;
            u64 cap = 63, far = 0, fx = 0;
            if (l.z[s] == 1) {
                const i128 sh = (i128)e_blk[b] - l.e[s];
                if (sh < 0) return false;
                if (sh >= 64) {
                    far = 1;
                    fx = hfe(sh - 64);
                } else {
                    cap = (u64)sh;
                }
            }
            HShift t;
            if (!hshift(l, g.wq, cap, t)) return false;
            w.rw(g, m, RCAP, s) = cap;
            w.rw(g, m, RFAR, s) = far;
            w.rw(g, m, RFX, s) = fx;
            w.rw(g, m, RS, s) = t.s;
            w.rw(g, m, RSH, s) = t.sh;
            w.rw(g, m, RQC, s) = t.qc;
            w.rw(g, m, RIS0, s) = t.is0;
            w.rw(g, m, RZ, s) = t.z;
            if (t.z) continue;
            for (int j = 0; j < g.C; j++) {
                const long long i = s * g.C + j;
                const i128 x = l.n[i];
                const i128 q = hrne(x, (u32)cap);
                const i128 ql = q & 1;
                const i128 eff = ql * (1 - (i128)t.is0);
                const i128 r = x - q * (i128)t.s + (i128)t.sh - eff;
                const u64 qf = hfe(q), rv = hfe(r);
                w.el(g, m, EQ, i) = qf;
                w.el(g, m, EQL, i) = (u64)ql;
                w.el(g, m, EQH, i) = hmul(hsub(hadd(qf, t.qc), (u64)ql), INV2);
                limbs3(rv, w.el(g, m, ER0, i), w.el(g, m, ER1, i), w.el(g, m, ER2, i));
                const u64 sv = hsub(hsub(hsub(t.s, (u64)(2 * eff)), t.is0), rv);
                limbs3(sv, w.el(g, m, ES0, i), w.el(g, m, ES1, i), w.el(g, m, ES2, i));
            }
        }
    }
    return true;
}

// derive() of BlockTight: abs_q, rem_signed, slack and edge_slack.
static void host_derive(const HGroup& g, HWit& w, long long b) {
    const u64 sgn = hsub(1, hmul(2, w.bk(g, BSIG, b)));
    const u64 absq = hmul(sgn, w.bk(g, BQ, b));
    const u64 rem = hmul(sgn, hsub(w.bk(g, BR, b), w.bk(g, BSH, b)));
    const u64 opt = hmul(w.bk(g, BNZ, b), hsub(1, w.bk(g, BATF, b)));
    const u64 gate = hmul(opt, hsub(1, w.bk(g, BIS0, b)));
    const u64 half = 1ull << (g.wq - 1), edge = w.bk(g, BEDGE, b);
    w.bk(g, BABS, b) = absq;
    w.bk(g, BREM, b) = rem;
    w.bk(g, BSLK, b) = hmul(hmul(gate, hsub(1, edge)), hsub(absq, half + 1));
    w.bk(g, BESL, b) = hmul(hmul(gate, edge), hsub(hsub(hmul(4, rem), w.bk(g, BS, b)), 1));
}

// Tightness of every block from the choices (build_norm_witness, second half).
static bool host_build_tight(const HGroup& g, HWit& w, const std::vector<Choice>& ch) {
    for (long long b = 0; b < g.nb(); b++) {
        const long long r0 = b * BLOCK;
        for (int m = 0; m < g.nl(); m++)
            for (long long s = r0; s < r0 + BLOCK; s++) w.rw(g, m, ROH, s) = 0;
        for (int j = 0; j < g.C; j++) w.colh[b * g.C + j] = 0;
        for (int c = BIS0; c < NBC; c++) w.bk(g, c, b) = 0;
        const Choice& c = ch[b];
        if (c.kind != 0) {
            if (c.m < 0 || c.m >= g.nl() || c.s < r0 || c.s >= r0 + BLOCK || c.j < 0 || c.j >= g.C) return false;
            w.bk(g, BLEG + c.m, b) = 1;
            w.rw(g, c.m, ROH, c.s) = 1;
            if (c.kind == 1) {
                w.bk(g, BIS0, b) = 1;
            } else if (c.kind == 2) {
                w.colh[b * g.C + c.j] = 1;
                w.bk(g, BEDGE, b) = c.edge;
            }
        }
        u64 tq = 0, tr = 0, ts = 0, th = 0;
        for (int m = 0; m < g.nl(); m++)
            for (long long s = r0; s < r0 + BLOCK; s++) {
                const u64 oh = w.rw(g, m, ROH, s);
                if (!oh) continue;
                ts = hadd(ts, hmul(oh, w.rw(g, m, RS, s)));
                th = hadd(th, hmul(oh, w.rw(g, m, RSH, s)));
                for (int j = 0; j < g.C; j++) {
                    const u64 wt = hmul(oh, w.colh[b * g.C + j]);
                    if (!wt) continue;
                    const long long i = s * g.C + j;
                    tq = hadd(tq, hmul(wt, w.el(g, m, EQ, i)));
                    const u64 r = hrec(w.el(g, m, ER0, i), w.el(g, m, ER1, i), w.el(g, m, ER2, i));
                    tr = hadd(tr, hmul(wt, r));
                }
            }
        w.bk(g, BQ, b) = tq;
        w.bk(g, BR, b) = tr;
        w.bk(g, BS, b) = ts;
        w.bk(g, BSH, b) = th;
        w.bk(g, BSIG, b) = hto(tq) < 0;
        host_derive(g, w, b);
    }
    return true;
}

// The honest Option (a) prover (normalize + honest_choice of the reference):
// e_raw per block, its tightness choice at e_raw, and the per-row domain
// counters of the pack.
static void host_pin(const HGroup& g, std::vector<i64>& e_blk, std::vector<Choice>& ch, u64& n_bad, u32& or_bad) {
    const long long nb = g.nb();
    e_blk.assign(nb, 0);
    ch.assign(nb, Choice{});
    n_bad = 0;
    or_bad = 0;
    for (const HLeg& l : g.legs)
        for (long long s = 0; s < g.rows; s++) {
            bool anyv = false, wide = false;
            u128 amax = 0;
            for (int j = 0; j < g.C; j++) {
                const i64 x = l.n[s * g.C + j];
                anyv |= x != 0;
                wide |= habs(x) >= ((u128)1 << 62);
                amax = std::max(amax, habs(x));
            }
            const bool bnzr = l.z[s] > 1, bin = l.z[s] != 1 && anyv;
            const bool resm = l.shmin && amax > ((u128)1 << 23);
            if (bnzr || bin || wide || resm) n_bad++;
            or_bad |= (wide ? OR_WIDTH : 0) | (bin ? OR_INACTIVE : 0) | (bnzr ? OR_ROWNZ : 0) |
                      (resm ? OR_RESMAG : 0);
        }
    const i128 half = (i128)1 << (g.wq - 1);
    for (long long b = 0; b < nb; b++) {
        const long long r0 = b * BLOCK;
        bool any = false;
        i64 best = 0;
        for (const HLeg& l : g.legs)
            for (long long s = r0; s < r0 + BLOCK; s++) {
                if (l.z[s] != 1) continue;
                u128 amax = 0;
                for (int j = 0; j < g.C; j++) amax = std::max(amax, habs(l.n[s * g.C + j]));
                const i64 need = (i64)l.e[s] + std::max<i64>(l.shmin, hminsh(amax, g.wq));
                best = any ? std::max(best, need) : need;
                any = true;
            }
        if (!any) continue;
        e_blk[b] = best;
        Choice c;
        for (int m = 0; m < g.nl() && !c.kind; m++)
            for (long long s = r0; s < r0 + BLOCK && !c.kind; s++)
                if (g.legs[m].z[s] == 1 && best - g.legs[m].e[s] == g.legs[m].shmin) c = Choice{1, m, s, 0, false};
        for (int m = 0; m < g.nl() && !c.kind; m++) {
            const HLeg& l = g.legs[m];
            for (long long s = r0; s < r0 + BLOCK && !c.kind; s++) {
                const i128 sh = (i128)best - l.e[s];
                if (l.z[s] != 1 || sh >= hflush(l)) continue;
                for (int j = 0; j < g.C && !c.kind; j++) {
                    const i128 x = l.n[s * g.C + j];
                    i128 aq = hrne(x, (u32)sh);
                    aq = aq < 0 ? -aq : aq;
                    if (aq > half) {
                        c = Choice{2, m, s, j, false};
                    } else if (aq == half) {
                        const i128 rem = (x < 0 ? -x : x) - aq * ((i128)1 << sh);
                        if (4 * rem - ((i128)1 << sh) - 1 >= 0) c = Choice{2, m, s, j, true};
                    }
                }
            }
        }
        ch[b] = c;
    }
}

// The row choice of a block at the floor: its first active (leg, row).
static Choice host_lifted(const HGroup& g, long long b) {
    for (int m = 0; m < g.nl(); m++)
        for (long long s = b * BLOCK; s < (b + 1) * BLOCK; s++)
            if (g.legs[m].z[s] == 1) return Choice{3, m, s, 0, false};
    return Choice{};
}

// The Option (b) floor over each group: e_blk = max(e_raw, e_max - 6) and
// at_floor = [e_raw < e_max - 6] on active blocks.
static void host_floor(const HGroup& g, const std::vector<i64>& e_raw, std::vector<i64>& e_blk,
                       std::vector<u64>& atf) {
    const long long nb = g.nb();
    e_blk = e_raw;
    atf.assign(nb, 0);
    std::vector<bool> bnz(nb, false);
    for (const HLeg& l : g.legs)
        for (long long s = 0; s < g.rows; s++) bnz[s / BLOCK] = bnz[s / BLOCK] || l.z[s] == 1;
    for (long long b0 = 0; b0 < nb; b0 += g.fb) {
        bool gnz = false;
        i64 em = 0;
        for (long long b = b0; b < b0 + g.fb; b++) {
            if (!bnz[b]) continue;
            em = gnz ? std::max(em, e_raw[b]) : e_raw[b];
            gnz = true;
        }
        for (long long b = b0; b < b0 + g.fb; b++)
            if (bnz[b] && e_raw[b] < em - FLOOR_BINADES) {
                atf[b] = 1;
                e_blk[b] = em - FLOOR_BINADES;
            }
    }
}

static bool host_pack(const HGroup& g, HWit& w) {
    std::vector<i64> er, e;
    std::vector<u64> atf;
    std::vector<Choice> ch;
    u64 nbad;
    u32 orb;
    host_pin(g, er, ch, nbad, orb);
    host_floor(g, er, e, atf);
    for (long long b = 0; b < g.nb(); b++) {
        if (atf[b]) ch[b] = host_lifted(g, b);
        if (e[b] < INT32_MIN || e[b] > INT32_MAX) {
            nbad++;
            orb |= OR_EBLK;
        }
    }
    bool ok = host_build_rows(g, e, w);
    host_set_floor(g, w, e, atf);
    ok = ok && host_build_tight(g, w, ch);
    for (long long b = 0; b < g.nb(); b++)
        if (w.bk(g, BNZ, b) && !ch[b].kind) {
            nbad++;
            orb |= OR_NOTIGHT;
        }
    w.n_bad = nbad;
    w.or_bad = orb;
    // As normalize of the reference: |N| >= 2^62 has no witness.
    return ok && !(orb & OR_WIDTH);
}

typedef std::array<u64, NCLS> Counts;

// The checker with the device counting rule: each class once per element,
// row or block.
static Counts host_check(const HGroup& g, const HWit& w, u32 kn, std::vector<u32>* bfl = nullptr) {
    Counts cnt{};
    const long long nb = g.nb();
    if (bfl) bfl->assign(nb, 0);
    std::vector<u64> wk((size_t)g.nl() * g.rows * NWORK, 0);
    auto add = [&](int k, bool f, long long b) {
        if (f) {
            cnt[k]++;
            if (bfl) (*bfl)[b] |= 1u << k;
        }
    };
    for (int m = 0; m < g.nl(); m++) {
        const HLeg& l = g.legs[m];
        const u64 L1 = l.limbs >= 2 ? TWO24 : 1, L2 = l.limbs == 3 ? (1ull << 12) : 1;
        for (long long s = 0; s < g.rows; s++) {
            const long long b = s / BLOCK, r0 = b * BLOCK;
            const u64 cap = w.rw(g, m, RCAP, s), far = w.rw(g, m, RFAR, s), fx = w.rw(g, m, RFX, s);
            const u64 S = w.rw(g, m, RS, s), H = w.rw(g, m, RSH, s), QC = w.rw(g, m, RQC, s);
            const u64 I0 = w.rw(g, m, RIS0, s), Z = w.rw(g, m, RZ, s), OH = w.rw(g, m, ROH, s);
            const u64 rz = l.z[s];
            const u64 bnz = w.bk(g, BNZ, b), be = w.bk(g, BE, b), tis0 = w.bk(g, BIS0, b);
            const u64 atf = w.bk(g, BATF, b);
            const u64 sht = hsub(be, hfe(l.e[s]));
            add(C_BLKFLAGS, rz > 1 || hmul(hsub(1, bnz), rz) != 0, b);
            add(C_FARFLAG, far > 1 || hmul(far, hsub(1, rz)) != 0, b);
            const u64 c63 = hsub(cap, 63);
            add(C_SHIFTBIND,
                hmul(hsub(1, rz), c63) != 0 || hmul(far, c63) != 0 ||
                    hmul(hmul(rz, hsub(1, far)), hsub(cap, sht)) != 0,
                b);
            bool frng = fx != hmul(far, hsub(sht, 64));
            if (kn & K_FAR_EXCESS) frng |= !(hmul(1ull << 14, fx) < TWO24);
            add(C_FARRANGE, frng, b);
            HShift t;
            bool look = !hshift(l, g.wq, cap, t);
            if (!look && (kn & K_SHIFT_BIND)) look = S != t.s || H != t.sh || QC != t.qc || I0 != t.is0 || Z != t.z;
            add(C_SHIFTLOOKUP, look, b);
            add(C_TBOOL, OH > 1, b);
            add(C_TONEHOT,
                hmul(hsub(1, atf), hmul(OH, Z)) != 0 || ((kn & K_TROW_ACT) && hmul(OH, hsub(1, rz)) != 0), b);
            add(C_SHAPE, l.shmin && l.e[s] != l.e[r0], b);
            if (!l.shmin || !(kn & K_RES_GATE)) {
                u64 gate = 1;
                if (kn & K_RES_GATE) {
                    u64 rsel = 0;
                    for (int k = 0; k < g.nl(); k++)
                        if (g.legs[k].shmin) rsel = hadd(rsel, w.bk(g, BLEG + k, b));
                    gate = hsub(1, rsel);
                }
                add(C_TCASE1, hmul(hmul(tis0, gate), hmul(OH, hsub(1, I0))) != 0, b);
            }
            const bool rcan = cap < P && far < P && fx < P && S < P && H < P && QC < P && I0 < P && Z < P && OH < P;
            u64 ncan = rcan ? 0 : 1;
            u64 pq = 0, pr = 0;
            for (int j = 0; j < g.C; j++) {
                const long long i = s * g.C + j;
                const u64 n = hfe(l.n[i]);
                const u64 q = w.el(g, m, EQ, i), ql = w.el(g, m, EQL, i), qh = w.el(g, m, EQH, i);
                const u64 x0 = w.el(g, m, ER0, i), x1 = w.el(g, m, ER1, i), x2 = w.el(g, m, ER2, i);
                const u64 y0 = w.el(g, m, ES0, i), y1 = w.el(g, m, ES1, i), y2 = w.el(g, m, ES2, i);
                add(C_INACTIVE, hmul(hsub(1, rz), n) != 0, b);
                add(C_LSBBOOL, ql > 1, b);
                const u64 r = hrec(x0, x1, x2);
                const u64 eff = hmul(ql, hsub(1, I0));
                const u64 sv = hsub(hsub(hsub(S, hadd(eff, eff)), (kn & K_IS_SH0) ? I0 : 0), r);
                add(C_ZEROROW, hmul(Z, q) || hmul(Z, ql) || hmul(Z, r) || hmul(Z, sv), b);
                if (kn & K_QCAP)
                    add(C_QCAP,
                        qh != hmul(hsub(hadd(q, QC), ql), INV2) || !(qh < TWO24) || !(hsub(hsub(QC, ql), qh) < TWO24),
                        b);
                const u64 lhs = hadd(hsub(hmul(hsub(1, Z), n), hmul(q, S)), H);
                add(C_REMEQ, hsub(lhs, hadd(eff, r)) != 0, b);
                const bool rb = !(x0 < TWO24) || !(x1 < L1) || !(x2 < L2);
                const bool sb = hrec(y0, y1, y2) != sv || !(y0 < TWO24) || !(y1 < L1) || !(y2 < L2);
                const bool is0w = I0 == 1;
                add(C_SHIFT0, sb && is0w, b);
                add(C_REMRANGE, rb || (sb && !is0w), b);
                ncan += !(q < P && ql < P && qh < P && x0 < P && x1 < P && x2 < P && y0 < P && y1 < P && y2 < P);
                const u64 c = w.colh[b * g.C + j];
                pq = hadd(pq, hmul(c, q));
                pr = hadd(pr, hmul(c, r));
            }
            if (ncan) {
                cnt[C_NONCANON] += ncan;
                if (bfl) (*bfl)[b] |= 1u << C_NONCANON;
            }
            u64* p = &wk[((size_t)m * g.rows + s) * NWORK];
            p[0] = hmul(OH, pq);
            p[1] = hmul(OH, pr);
            p[2] = hmul(OH, S);
            p[3] = hmul(OH, H);
        }
    }
    for (long long b = 0; b < nb; b++) {
        const long long r0 = b * BLOCK;
        u64 tq = 0, tr = 0, ts = 0, th = 0, oh[MAX_LEGS] = {0, 0, 0, 0};
        for (int m = 0; m < g.nl(); m++)
            for (long long s = r0; s < r0 + BLOCK; s++) {
                const u64* p = &wk[((size_t)m * g.rows + s) * NWORK];
                tq = hadd(tq, p[0]);
                tr = hadd(tr, p[1]);
                ts = hadd(ts, p[2]);
                th = hadd(th, p[3]);
                oh[m] = hadd(oh[m], w.rw(g, m, ROH, s));
            }
        u64 cs = 0;
        bool cbool = false, ccan = false;
        for (int j = 0; j < g.C; j++) {
            const u64 c = w.colh[b * g.C + j];
            cs = hadd(cs, c);
            cbool |= c > 1;
            ccan |= c >= P;
        }
        const u64 be = w.bk(g, BE, b), bnz = w.bk(g, BNZ, b), is0 = w.bk(g, BIS0, b), edge = w.bk(g, BEDGE, b);
        const u64 sig = w.bk(g, BSIG, b), bq = w.bk(g, BQ, b), br = w.bk(g, BR, b), bs = w.bk(g, BS, b);
        const u64 bh = w.bk(g, BSH, b), babs = w.bk(g, BABS, b), bslk = w.bk(g, BSLK, b);
        const u64 brem = w.bk(g, BREM, b), besl = w.bk(g, BESL, b);
        u64 ls[MAX_LEGS];
        for (int k = 0; k < MAX_LEGS; k++) ls[k] = w.bk(g, BLEG + k, b);
        const u64 opt = hmul(bnz, hsub(1, w.bk(g, BATF, b)));
        add(C_BLKFLAGS, bnz > 1 || hmul(hsub(1, bnz), be) != 0, b);
        add(C_TBOOL, is0 > 1 || edge > 1 || ls[0] > 1 || ls[1] > 1 || ls[2] > 1 || ls[3] > 1 || cbool, b);
        if (kn & K_SIG_BOOL) add(C_TSIG, sig > 1, b);
        bool foh = hadd(hadd(ls[0], ls[1]), hadd(ls[2], ls[3])) != ((kn & K_TSEL_BNZ) ? bnz : opt) ||
                   cs != hmul(opt, hsub(1, is0));
        for (int k = 0; k < MAX_LEGS; k++) foh |= k < g.nl() ? oh[k] != ls[k] : ls[k] != 0;
        add(C_TONEHOT, foh, b);
        const u64 sgn = hsub(1, hadd(sig, sig));
        add(C_TEXTRACT,
            tq != bq || tr != br || ts != bs || th != bh || babs != hmul(sgn, bq) || brem != hmul(sgn, hsub(br, bh)),
            b);
        if (kn & K_RES_GATE) {
            bool f = false;
            for (int k = 0; k < g.nl(); k++)
                if (g.legs[k].shmin) f |= hmul(hmul(is0, ls[k]), hsub(hsub(be, hfe(g.legs[k].e[r0])), 1)) != 0;
            add(C_TCASE1, f, b);
        }
        const u64 half = 1ull << (g.wq - 1);
        const u64 gate2 = hmul(opt, hsub(1, is0)), ge = hmul(gate2, edge);
        add(C_TSLACK, bslk != hmul(hmul(gate2, hsub(1, edge)), hsub(babs, half + 1)) || !(bslk < TWO24), b);
        bool fe = hmul(ge, hsub(babs, half)) != 0 || besl != hmul(ge, hsub(hsub(hmul(4, brem), bs), 1));
        if (kn & K_EDGE_SLACK) fe |= !(besl < (1ull << g.ebits()));
        add(C_TEDGE, fe, b);
        bool bcan = !ccan;
        for (int k = 0; k < NBC; k++) bcan &= w.bk(g, k, b) < P;
        add(C_NONCANON, !bcan, b);
    }
    for (long long b0 = 0; b0 < nb && (kn & K_FLOOR); b0 += g.fb) {
        const u64 g_nz = w.bk(g, BGNZ, b0), g_em = w.bk(g, BEMAX, b0);
        u64 sb = 0;
        for (long long b = b0; b < b0 + g.fb; b++) {
            const u64 be = w.bk(g, BE, b), bnz = w.bk(g, BNZ, b), atf = w.bk(g, BATF, b), bmx = w.bk(g, BMAX, b);
            const u64 gnz = w.bk(g, BGNZ, b), em = w.bk(g, BEMAX, b), is0 = w.bk(g, BIS0, b);
            const u64 d = hsub(em, be), omb = hsub(1, bnz), omg = hsub(1, gnz);
            sb = hadd(sb, bmx);
            add(C_BLKFLOOR,
                atf > 1 || bmx > 1 || gnz > 1 || hmul(atf, omb) || hmul(bmx, omb) || hmul(bmx, atf) ||
                    hmul(bmx, d) || hmul(atf, hsub(hadd(be, FLOOR_BINADES), em)) ||
                    !(hmul(bnz, d) < FLOOR_BINADES + 1) || hmul(is0, atf) || hmul(omg, bnz) || hmul(omg, em) ||
                    gnz != g_nz || em != g_em,
                b);
        }
        add(C_BLKFLOOR, sb != g_nz, b0);
    }
    return cnt;
}

// The forger's s limbs: the lossless split of s_val under the checker's knobs.
static void host_relimb(const HGroup& g, HWit& w, u32 kn) {
    for (int m = 0; m < g.nl(); m++)
        for (long long s = 0; s < g.rows; s++) {
            const u64 S = w.rw(g, m, RS, s), I0 = w.rw(g, m, RIS0, s);
            for (int j = 0; j < g.C; j++) {
                const long long i = s * g.C + j;
                const u64 ql = w.el(g, m, EQL, i);
                const u64 r = hrec(w.el(g, m, ER0, i), w.el(g, m, ER1, i), w.el(g, m, ER2, i));
                const u64 eff = hmul(ql, hsub(1, I0));
                const u64 sv = hsub(hsub(hsub(S, hadd(eff, eff)), (kn & K_IS_SH0) ? I0 : 0), r);
                limbs3(sv, w.el(g, m, ES0, i), w.el(g, m, ES1, i), w.el(g, m, ES2, i));
            }
        }
}

// ---- Device buffers

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t k) { alloc(k); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { release(); }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        n = 0;
    }
    void alloc(size_t k) {
        release();
        n = k;
        if (k) CK(cudaMalloc(&p, k * sizeof(T)));
    }
    void fill(int byte) { CK(cudaMemset(p, byte, n * sizeof(T))); }
    void up(const T* v, size_t k, size_t off = 0) {
        CK(cudaMemcpy(p + off, v, k * sizeof(T), cudaMemcpyHostToDevice));
    }
    void up(const std::vector<T>& v) { up(v.data(), v.size()); }
    std::vector<T> down(size_t k, size_t off = 0) const {
        std::vector<T> v(k);
        CK(cudaMemcpy(v.data(), p + off, k * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct DG {
    int nl = 0, C = 0, wq = 0, fb = 1;
    long long rows = 0, E = 0, nb = 0;
    u64 es = 0, rs = 0;
    Dev<int64_t> n[MAX_LEGS];
    Dev<int32_t> e[MAX_LEGS];
    Dev<uint8_t> z[MAX_LEGS];
    Dev<u64> elem, row, blk, colh, work;
    Dev<int32_t> eblk;
    Dev<unsigned long long> nbad, fail;
    Dev<uint32_t> orbad, bfl;
    TvB3NormLeg legs[MAX_LEGS];
    void setup(const HGroup& g, u64 epad = 0, u64 rpad = 0) {
        nl = g.nl();
        rows = g.rows;
        C = g.C;
        wq = g.wq;
        fb = g.fb;
        E = g.E();
        nb = g.nb();
        es = (u64)E + epad;
        rs = (u64)rows + rpad;
        for (int m = 0; m < nl; m++) {
            n[m].alloc(E);
            e[m].alloc(rows);
            z[m].alloc(rows);
        }
        set_inputs(g);
        elem.alloc((size_t)nl * NEC * es);
        row.alloc((size_t)nl * NRC * rs);
        blk.alloc((size_t)NBC * nb);
        colh.alloc((size_t)nb * C);
        work.alloc((size_t)work_words(nl, rows));
        eblk.alloc(nb);
        nbad.alloc(1);
        fail.alloc(NCLS);
        orbad.alloc(1);
        bfl.alloc(nb);
    }
    void set_inputs(const HGroup& g) {
        for (int m = 0; m < nl; m++) {
            n[m].up(g.legs[m].n);
            e[m].up(g.legs[m].e);
            z[m].up(g.legs[m].z);
            legs[m] = TvB3NormLeg{n[m].p, e[m].p, z[m].p, g.legs[m].limbs, g.legs[m].shmin};
        }
    }
    TvB3NormOut out() { return TvB3NormOut{elem.p, es, row.p, rs, blk.p, colh.p}; }
    TvB3NormWit wit() { return TvB3NormWit{elem.p, es, row.p, rs, blk.p, colh.p}; }
    void poison() {
        elem.fill(0xA5);
        row.fill(0xA5);
        blk.fill(0xA5);
        colh.fill(0xA5);
        work.fill(0xA5);
        eblk.fill(0xA5);
    }
    void zero() {
        nbad.fill(0);
        fail.fill(0);
        orbad.fill(0);
        bfl.fill(0);
    }
    int pack(cudaStream_t st = 0) {
        return zkml_tv_b3_norm_group_pin_and_pack_dev(legs, nl, rows, C, wq, fb, out(), eblk.p, work.p, nbad.p,
                                                      orbad.p, st);
    }
    template <u32 KN>
    int check(cudaStream_t st = 0) {
        return check_impl<KN>(legs, nl, rows, C, wq, fb, wit(), work.p, nbad.p, fail.p, bfl.p, st);
    }
    HWit download(const HGroup& g) {
        HWit w;
        w.init(g);
        for (int c = 0; c < nl * NEC; c++) {
            const std::vector<u64> v = elem.down(E, (size_t)c * es);
            std::copy(v.begin(), v.end(), w.elem.begin() + (size_t)c * E);
        }
        for (int c = 0; c < nl * NRC; c++) {
            const std::vector<u64> v = row.down(rows, (size_t)c * rs);
            std::copy(v.begin(), v.end(), w.row.begin() + (size_t)c * rows);
        }
        w.blk = blk.down(blk.n);
        w.colh = colh.down(colh.n);
        w.eblk = eblk.down(eblk.n);
        w.n_bad = nbad.down(1)[0];
        w.or_bad = orbad.down(1)[0];
        return w;
    }
    void upload(const HWit& w) {
        for (int c = 0; c < nl * NEC; c++) elem.up(w.elem.data() + (size_t)c * E, E, (size_t)c * es);
        upload_rows_blocks(w);
    }
    void upload_rows_blocks(const HWit& w) {
        for (int c = 0; c < nl * NRC; c++) row.up(w.row.data() + (size_t)c * rows, rows, (size_t)c * rs);
        blk.up(w.blk);
        colh.up(w.colh);
    }
    // The tightness part only: tight_row_oh, the block scalars and tight_col_oh.
    void upload_tight(const HWit& w) {
        for (int m = 0; m < nl; m++) {
            const size_t c = (size_t)m * NRC + ROH;
            row.up(w.row.data() + c * rows, rows, c * rs);
        }
        blk.up(w.blk);
        colh.up(w.colh);
    }
    Counts counts() {
        const std::vector<unsigned long long> v = fail.down(NCLS);
        Counts c{};
        for (int k = 0; k < NCLS; k++) c[k] = v[k];
        return c;
    }
};

static long long diff_words(const HWit& a, const HWit& b) {
    long long d = 0;
    auto cmp = [&](const auto& x, const auto& y) {
        if (x.size() != y.size()) {
            d += 1 + (long long)std::max(x.size(), y.size());
            return;
        }
        for (size_t i = 0; i < x.size(); i++) d += x[i] != y[i];
    };
    cmp(a.elem, b.elem);
    cmp(a.row, b.row);
    cmp(a.blk, b.blk);
    cmp(a.colh, b.colh);
    cmp(a.eblk, b.eblk);
    return d + (a.n_bad != b.n_bad) + (a.or_bad != b.or_bad);
}

static u64 fnv(u64 h, const void* p, size_t k) {
    const unsigned char* c = (const unsigned char*)p;
    for (size_t i = 0; i < k; i++) h = (h ^ c[i]) * 0x100000001B3ull;
    return h;
}
template <class T>
static u64 fnv_v(u64 h, const std::vector<T>& v) {
    return fnv(h, v.data(), v.size() * sizeof(T));
}
static u64 fnv_w(u64 h, const HWit& w) {
    h = fnv_v(h, w.elem);
    h = fnv_v(h, w.row);
    h = fnv_v(h, w.blk);
    h = fnv_v(h, w.colh);
    h = fnv_v(h, w.eblk);
    return fnv(fnv(h, &w.n_bad, 8), &w.or_bad, 4);
}
static u64 g_dig = 0xCBF29CE484222325ull;

static u64 csum(const Counts& c) {
    u64 t = 0;
    for (u64 x : c) t += x;
    return t;
}
static std::string cstr(const Counts& c) {
    std::string s;
    for (int k = 0; k < NCLS; k++)
        if (c[k]) s += std::string(s.empty() ? "" : ",") + CLS_NAME[k] + "=" + std::to_string(c[k]);
    return s.empty() ? "none" : s;
}

// ---- Inputs

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    u64 below(u64 k) { return next() % k; }
    i64 sval(int bits) {  // |v| < 2^bits
        const i64 v = (i64)(next() & ((1ull << bits) - 1));
        return (next() & 1) ? -v : v;
    }
};

// Row S-1 of every 256-token sequence is inactive: zero data, bogus e_in = 100
// (the block e_in on a residual leg, whose e_in is block-constant).
static HLeg gen_leg(Rng& r, long long rows, int C, int limbs, int shmin, int mag, bool bconst, int base) {
    HLeg l;
    l.limbs = limbs;
    l.shmin = shmin;
    l.n.assign(rows * C, 0);
    l.e.assign(rows, 0);
    l.z.assign(rows, 1);
    std::vector<int32_t> eb(rows / BLOCK);
    for (auto& x : eb) x = base + (int32_t)r.below(7);
    for (long long s = 0; s < rows; s++) {
        l.e[s] = bconst ? eb[s / BLOCK] : base + (int32_t)r.below(7);
        if (s % 256 == 255) {
            l.z[s] = 0;
            if (!shmin) l.e[s] = 100;
            continue;
        }
        const int rb = std::max(1, mag - (int)r.below(13));
        for (int j = 0; j < C; j++) l.n[s * C + j] = r.sval(rb);
    }
    return l;
}

static i64 row_need(const HGroup& g, int m, long long s) {
    const HLeg& l = g.legs[m];
    u128 amax = 0;
    for (int j = 0; j < g.C; j++) amax = std::max(amax, habs(l.n[s * g.C + j]));
    return (i64)l.e[s] + std::max<i64>(l.shmin, hminsh(amax, g.wq));
}
static i64 block_need(const HGroup& g, long long b) {
    i64 best = NEG_E;
    for (int m = 0; m < g.nl(); m++)
        for (long long s = b * BLOCK; s < (b + 1) * BLOCK; s++)
            if (g.legs[m].z[s] == 1) best = std::max(best, row_need(g, m, s));
    return best;
}

constexpr int PL_QCAP = 1, PL_SHIFT2 = 2, PL_SHIFT3 = 4, PL_CASE1 = 8, PL_CLAMP = 16;

// Leg 0, block 0, row 0 pins e_blk with q = +Qcap, -Qcap and 3 RNE ties; rows
// 1..3 sit at planted shifts; block 1, row 128 makes a Case 1 block. PL_CLAMP
// lowers every e_in of each odd block by 12 on every leg (a residual e_in
// stays block-constant), so the Option (b) floor lifts those blocks.
static void plant(Rng& r, HGroup& g, int mag, int base, int flags) {
    if (flags & PL_CLAMP)
        for (HLeg& l : g.legs)
            for (long long s = 0; s < g.rows; s++)
                if ((s / BLOCK) % 2 == 1) l.e[s] -= 12;
    HLeg& l = g.legs[0];
    const int C = g.C, wq = g.wq, k = mag - wq;
    if (flags & PL_QCAP) {
        l.e[0] = base + 10;
        for (int j = 0; j < C; j++) l.n[j] = r.sval(mag - 1);
        const i64 h = k >= 1 ? 1ll << (k - 1) : 0;
        l.n[0] = 1ll << mag;
        l.n[1] = -(1ll << mag);
        l.n[2] = (((1ll << wq) - 1) << k) + h;
        l.n[3] = (((1ll << (wq - 1)) + 3) << k) + h;
        l.n[4] = -((((1ll << (wq - 1)) + 2) << k) + h);
    }
    const i64 e0 = block_need(g, 0);
    if (flags & (PL_SHIFT2 | PL_SHIFT3)) {
        const int sh2[3] = {44, 52, 70}, sh3[3] = {55, 61, 70};
        for (int t = 0; t < 3; t++) {
            l.e[1 + t] = (int32_t)(e0 - ((flags & PL_SHIFT3) ? sh3[t] : sh2[t]));
            for (int j = 0; j < C; j++) l.n[(1 + t) * C + j] = r.sval(mag - 1);
        }
    }
    if (flags & PL_CASE1) {
        const long long s = BLOCK;
        for (int j = 0; j < C; j++) l.n[s * C + j] = r.sval(wq - 2);
        l.e[s] = INT32_MIN / 2;
        l.e[s] = (int32_t)(block_need(g, 1) + 2);
    }
}

// v2.4 parts: 0 head (HN1, HN2), 1 layer (N1..N16, N1b), 2 the gain sites that
// frozen gamma = 1 drops (HN1b, N3b, N14b; kept as 1-limb coverage), 3 extra.
struct Site {
    std::string id;
    int part = 0;
    HGroup g;
    bool fixed = false, clamp = false;
    std::vector<i64> fx;
    int fsh = 24;
    u64 epad = 0, rpad = 0;
};

constexpr long long QCAP_N8 = (1ll << 23) + 64;

static HGroup mk_group(Rng& r, long long rows, int C, int wq, std::initializer_list<std::array<int, 4>> legs,
                       bool bconst, int base) {
    HGroup g;
    g.rows = rows;
    g.C = C;
    g.wq = wq;
    for (const auto& L : legs) g.legs.push_back(gen_leg(r, rows, C, L[0], L[1], L[2], bconst, base));
    return g;
}

// N4+N5 and N15+N16: a 2-limb RMSNorm VJP leg and a residual leg, both
// block-constant. b_res is the block where the residual floor binds (Case 1 on
// the residual leg, the P2-2 gate); the other block flushes the residual rows
// (sh >= 24) or keeps them live.
static HGroup mk_res_pair(Rng& r, int b_res, bool flush_other) {
    HGroup g;
    g.rows = 256;
    g.C = 256;
    g.wq = 22;
    HLeg a = gen_leg(r, 256, 256, 2, 0, 47, true, 0), c = gen_leg(r, 256, 256, 1, 1, 23, true, 0);
    for (long long b = 0; b < 2; b++) {
        const bool res = b == b_res;
        for (long long s = b * BLOCK; s < (b + 1) * BLOCK; s++) {
            if (s % 256 != 255) a.e[s] = 0;
            c.e[s] = res ? 20 : (flush_other ? -10 : 10);
            if (s % 256 == 255) continue;
            const int ma = res ? 30 - (int)r.below(7) : 47 - (int)r.below(13);
            for (int j = 0; j < 256; j++) {
                a.n[s * 256 + j] = r.sval(ma);
                c.n[s * 256 + j] = r.sval(23 - (int)r.below(5));
            }
        }
    }
    g.legs = {a, c};
    return g;
}

static std::vector<Site> make_sites() {
    std::vector<Site> v;
    auto add = [&](const char* id, int part, HGroup g) {
        Site s;
        s.id = id;
        s.part = part;
        s.g = std::move(g);
        v.push_back(std::move(s));
    };
    {
        Rng r(0xB3001);
        HGroup g = mk_group(r, 256, 256, 23, {{3, 0, 59, 0}}, false, -70);
        plant(r, g, 59, -70, PL_QCAP | PL_SHIFT3 | PL_CASE1);
        add("HN1", 0, std::move(g));
    }
    {
        Rng r(0xB3002);
        add("HN1b", 2, mk_group(r, 256, 256, 23, {{1, 0, 46, 0}}, true, -60));
    }
    {
        Rng r(0xB3003);
        add("HN2", 0, mk_group(r, 256, 256, 23, {{2, 0, 40, 0}}, true, -50));
    }
    {
        Rng r(0xB3004);
        HGroup g = mk_group(r, 256, 1024, 23, {{2, 0, 55, 0}}, false, -66);
        plant(r, g, 55, -66, PL_QCAP | PL_SHIFT2 | PL_CASE1);
        add("N1", 1, std::move(g));
    }
    {  // v2.4 N1b: gs = gh_norm * up (|gs| < 2^61), 2 limbs
        Rng r(0xB3012);
        HGroup g = mk_group(r, 256, 1024, 23, {{2, 0, 46, 0}}, false, -60);
        plant(r, g, 46, -60, PL_QCAP | PL_CASE1);
        add("N1b", 1, std::move(g));
    }
    {
        Rng r(0xB3005);
        HGroup g = mk_group(r, 256, 256, 22, {{2, 0, 57, 0}, {2, 0, 57, 0}}, false, -64);
        plant(r, g, 57, -64, PL_QCAP);
        add("N2+N3", 1, std::move(g));
    }
    {
        Rng r(0xB3006);
        add("N3b", 2, mk_group(r, 256, 256, 23, {{1, 0, 46, 0}}, true, -40));
    }
    {
        Rng r(0xB3007);
        add("N4+N5", 1, mk_res_pair(r, 0, true));
    }
    {
        Rng r(0xB3008);
        HGroup g = mk_group(r, 256, 256, 23, {{2, 0, 55, 0}}, false, -58);
        plant(r, g, 55, -58, PL_QCAP | PL_SHIFT2 | PL_CASE1);
        Site s;
        s.id = "N6";
        s.part = 1;
        s.g = std::move(g);
        s.epad = 96;
        s.rpad = 8;
        v.push_back(std::move(s));
    }
    {
        Rng r(0xB3009);
        HGroup g = mk_group(r, 1024, 256, 23, {{2, 0, 47, 0}}, false, -52);
        plant(r, g, 47, -52, PL_QCAP | PL_CASE1);
        add("N7", 1, std::move(g));
    }
    {
        Rng r(0xB300A);
        Site s;
        s.id = "N8";
        s.part = 1;
        s.fixed = true;
        s.fx.resize(1024);
        for (auto& x : s.fx) {
            x = r.sval(47 - (int)r.below(9));
            if ((x & (i64)M24) == (i64)(1 << 23)) x += 1;
        }
        // v2.3 worst case |dot_raw| = 2^47 + 2^30: q = +-Qcap(N8) exactly.
        s.fx[0] = (1ll << 47) + (1ll << 30);
        s.fx[1] = -s.fx[0];
        s.fx[2] = (QCAP_N8 - 1) * (1ll << 24) + (1ll << 23) + 1;
        // v2.4 ties at sh = 24: r_val = 2^24 (r_one) or s_val = 2^24 (s_one).
        s.fx[3] = (1ll << 30) + (1ll << 23);
        s.fx[4] = (3ll << 24) + (1ll << 23);
        s.fx[5] = -s.fx[3];
        s.fx[6] = -s.fx[4];
        v.push_back(std::move(s));
    }
    {
        Rng r(0xB300B);
        HGroup g = mk_group(r, 1024, 64, 23, {{3, 0, 55, 0}}, false, -61);
        plant(r, g, 55, -61, PL_QCAP | PL_SHIFT3 | PL_CLAMP);
        add("N9", 1, std::move(g));
        v.back().clamp = true;
    }
    {
        Rng r(0xB300C);
        HGroup g = mk_group(r, 256, 64, 21, {{3, 0, 55, 0}, {3, 0, 55, 0}, {3, 0, 55, 0}, {3, 0, 55, 0}}, false, -63);
        plant(r, g, 55, -63, PL_QCAP | PL_CASE1);
        add("N10", 1, std::move(g));
    }
    {
        Rng r(0xB300D);
        HGroup g = mk_group(r, 256, 64, 21, {{3, 0, 55, 0}, {3, 0, 55, 0}, {3, 0, 55, 0}, {3, 0, 55, 0}}, false, -45);
        plant(r, g, 55, -45, PL_CLAMP);
        add("N11", 1, std::move(g));
        v.back().clamp = true;
    }
    {
        Rng r(0xB300E);
        HGroup g = mk_group(r, 256, 256, 21, {{2, 0, 55, 0}, {2, 0, 41, 0}, {2, 0, 41, 0}}, false, -57);
        plant(r, g, 55, -57, PL_QCAP);
        add("N12+N13+N14", 1, std::move(g));
    }
    {
        Rng r(0xB300F);
        add("N14b", 2, mk_group(r, 256, 256, 23, {{1, 0, 46, 0}}, true, -48));
    }
    {
        Rng r(0xB3010);
        add("N15+N16", 1, mk_res_pair(r, 1, false));
    }
    {
        Rng r(0xB3011);
        HGroup g = mk_group(r, 1024, 64, 23, {{3, 0, 59, 0}}, false, -75);
        plant(r, g, 59, -75, PL_QCAP | PL_SHIFT3 | PL_CASE1);
        add("N9-3L", 3, std::move(g));
    }
    // v2.4: the Option (b) floor spans the whole site.
    for (Site& s : v)
        if (!s.fixed) s.g.fb = (int)s.g.nb();
    return v;
}

// ---- Site KAT: twin parity on poisoned outputs, honest check, statistics

struct Stats {
    long long case1 = 0, case2 = 0, edge = 0, zero_rows = 0, far_rows = 0, qpos = 0, qneg = 0, ties = 0, res_c1 = 0;
    long long clamped = 0;
};
static Stats site_stats(const HGroup& g, const HWit& w) {
    Stats st;
    for (long long b = 0; b < g.nb(); b++) {
        const bool nzb = w.bk(g, BNZ, b) == 1, c1 = w.bk(g, BIS0, b) == 1, fl = w.bk(g, BATF, b) == 1;
        st.clamped += nzb && fl;
        st.case1 += nzb && !fl && c1;
        st.case2 += nzb && !fl && !c1;
        st.edge += w.bk(g, BEDGE, b) == 1;
        for (int m = 0; m < g.nl(); m++) st.res_c1 += c1 && g.legs[m].shmin && w.bk(g, BLEG + m, b) == 1;
    }
    for (int m = 0; m < g.nl(); m++)
        for (long long s = 0; s < g.rows; s++) {
            if (g.legs[m].z[s] != 1) continue;
            st.zero_rows += w.rw(g, m, RZ, s) == 1;
            st.far_rows += w.rw(g, m, RFAR, s) == 1;
            if (w.rw(g, m, RZ, s)) continue;
            const u64 qc = w.rw(g, m, RQC, s), cap = w.rw(g, m, RCAP, s);
            for (int j = 0; j < g.C; j++) {
                const long long i = s * g.C + j;
                st.qpos += w.el(g, m, EQ, i) == qc;
                st.qneg += w.el(g, m, EQ, i) == P - qc;
                if (cap >= 1) {
                    const i64 x = g.legs[m].n[i];
                    st.ties += (x & (i64)((1ull << cap) - 1)) == (i64)(1ull << (cap - 1));
                }
            }
        }
    return st;
}

static void run_fixed_site(const Site& st) {
    const long long n = (long long)st.fx.size();
    Dev<int64_t> x(n);
    Dev<u64> out(NFC * n);
    Dev<unsigned long long> nbad(1), fail(NCLS);
    x.up(st.fx);
    out.fill(0xA5);
    nbad.fill(0);
    fail.fill(0);
    int rc = zkml_tv_b3_norm_fixed_pack_dev(x.p, n, st.fsh, QCAP_N8, out.p, n, nbad.p, 0);
    CK(cudaDeviceSynchronize());
    const std::vector<u64> got = out.down(NFC * n);
    long long mis = 0, at_cap = 0, r_one = 0, s_one = 0;
    for (long long i = 0; i < n; i++) {
        r_one += got[FR1 * n + i] == 1;
        s_one += got[FS1 * n + i] == 1;
        const i128 xv = st.fx[i];
        const i128 q = hrne(xv, st.fsh), ql = q & 1;
        const i128 r = xv - q * ((i128)1 << st.fsh) + ((i128)1 << (st.fsh - 1)) - ql;
        const i128 sv = ((i128)1 << st.fsh) - 2 * ql - r;
        mis += got[FQ * n + i] != hfe(q);
        mis += got[FQL * n + i] != (u64)ql;
        mis += got[FQH * n + i] != hfe((q + QCAP_N8 - ql) / 2);
        mis += got[FR * n + i] != hfe(r);
        mis += got[FR1 * n + i] != (u64)(r == ((i128)1 << 24));
        mis += got[FS1 * n + i] != (u64)(sv == ((i128)1 << 24));
        at_cap += q == QCAP_N8 || q == -QCAP_N8;
    }
    const int rc2 = zkml_tv_b3_norm_fixed_check_dev(x.p, n, st.fsh, QCAP_N8, out.p, n, nbad.p, fail.p, 0);
    CK(cudaDeviceSynchronize());
    const u64 bad = nbad.down(1)[0];
    std::vector<u64> forged = got;
    forged[FQ * n + 7] = hadd(forged[FQ * n + 7], 1);
    out.up(forged);
    nbad.fill(0);
    fail.fill(0);
    const int rc3 = zkml_tv_b3_norm_fixed_check_dev(x.p, n, st.fsh, QCAP_N8, out.p, n, nbad.p, fail.p, 0);
    CK(cudaDeviceSynchronize());
    const std::vector<unsigned long long> f = fail.down(NCLS);
    g_dig = fnv_v(g_dig, got);
    printf("[M] site %s fixed sh=%d Qcap=2^23+64 elems=%lld (q=+-Qcap: %lld; ties r_one=%lld s_one=%lld): "
           "pack==twin mismatches=%lld (poisoned out), honest check n_bad=%llu; q+1 forgery FixedRne=%llu (REFUSED)\n",
           st.id.c_str(), st.fsh, n, at_cap, r_one, s_one, mis, (unsigned long long)bad, f[C_FIXED]);
    CHECK(rc == 0 && rc2 == 0 && rc3 == 0 && mis == 0 && bad == 0 && at_cap == 3 && r_one == 2 && s_one == 2 &&
              f[C_FIXED] == 1 && f[C_NONCANON] == 0,
          "site %s fixed rc=%d/%d/%d mis=%lld bad=%llu r_one=%lld s_one=%lld", st.id.c_str(), rc, rc2, rc3, mis,
          (unsigned long long)bad, r_one, s_one);
}

// v2.3 Qcap(N8) = 2^23 + 64: q = +-Qcap accepted; q = +-(Qcap + 1) is out of
// the pack domain (n_bad) and refused by NormQcapRange alone.
static void n8_qcap_test() {
    const long long S = 1ll << 24;
    const std::vector<i64> xin = {QCAP_N8 * S, -QCAP_N8 * S}, xout = {(QCAP_N8 + 1) * S, -(QCAP_N8 + 1) * S};
    int pass = 0;
    for (int k = 0; k < 2; k++) {
        const std::vector<i64>& xv = k ? xout : xin;
        const long long n = (long long)xv.size();
        Dev<int64_t> x(n);
        Dev<u64> out(NFC * n);
        Dev<unsigned long long> nb_pack(1), nb_chk(1), fail(NCLS);
        x.up(xv);
        nb_pack.fill(0);
        nb_chk.fill(0);
        fail.fill(0);
        const int rc = zkml_tv_b3_norm_fixed_pack_dev(x.p, n, 24, QCAP_N8, out.p, n, nb_pack.p, 0);
        const int rc2 = zkml_tv_b3_norm_fixed_check_dev(x.p, n, 24, QCAP_N8, out.p, n, nb_chk.p, fail.p, 0);
        CK(cudaDeviceSynchronize());
        const u64 pb = nb_pack.down(1)[0], cb = nb_chk.down(1)[0];
        const std::vector<unsigned long long> f = fail.down(NCLS);
        const bool ok = rc == 0 && rc2 == 0 &&
                        (k ? pb == 2 && f[C_QCAP] == 2 && cb == 2 : pb == 0 && cb == 0 && f[C_QCAP] == 0);
        printf("[M] N8 Qcap (v2.3) q=%s: pack n_bad=%llu, check NormQcapRange=%llu FixedRne=%llu n_bad=%llu: %s\n",
               k ? "+-(2^23+65)" : "+-(2^23+64)", (unsigned long long)pb, f[C_QCAP], f[C_FIXED],
               (unsigned long long)cb, k ? (f[C_QCAP] == 2 ? "REFUSED" : "ACCEPTED") : (cb ? "REFUSED" : "ACCEPTED"));
        pass += ok;
    }
    CHECK(pass == 2, "N8 Qcap v2.3 %d/2", pass);
}

static void run_site(const Site& st) {
    if (st.fixed) {
        run_fixed_site(st);
        return;
    }
    const HGroup& g = st.g;
    HWit hw;
    const bool hok = host_pack(g, hw);
    DG d;
    d.setup(g, st.epad, st.rpad);
    d.poison();
    d.zero();
    const int rc = d.pack();
    CK(cudaDeviceSynchronize());
    const HWit gw = d.download(g);
    const long long mis = diff_words(hw, gw);
    bool pad_ok = true;
    if (st.epad) {
        const std::vector<u64> tail = d.elem.down(st.epad, (size_t)g.E());
        for (u64 x : tail) pad_ok &= x == 0xA5A5A5A5A5A5A5A5ull;
    }
    const int rc2 = d.check<K_SPEC>();
    CK(cudaDeviceSynchronize());
    const Counts gc = d.counts();
    const Counts hc = host_check(g, hw, K_SPEC);
    const Stats ss = site_stats(g, hw);
    g_dig = fnv_w(g_dig, gw);
    printf("[M] site %s legs=%d rows=%lld width=%d W_q=%d elems=%lld blocks=%lld floor_blocks=%d | case1=%lld (res "
           "%lld) case2=%lld edge=%lld clamped=%lld zero_rows=%lld far_rows=%lld q=+Qcap:%lld q=-Qcap:%lld ties=%lld "
           "| pack==twin words=%zu mismatches=%lld (poisoned out%s) | check gpu=%s host=%s\n",
           st.id.c_str(), g.nl(), g.rows, g.C, g.wq, g.E() * g.nl(), g.nb(), g.fb, ss.case1, ss.res_c1, ss.case2,
           ss.edge, ss.clamped, ss.zero_rows, ss.far_rows, ss.qpos, ss.qneg, ss.ties,
           gw.elem.size() + gw.row.size() + gw.blk.size() + gw.colh.size(), mis, st.epad ? ", padded strides" : "",
           cstr(gc).c_str(), cstr(hc).c_str());
    CHECK(hok && rc == 0 && rc2 == 0 && mis == 0 && pad_ok && csum(gc) == 0 && csum(hc) == 0 && hw.n_bad == 0 &&
              (!st.clamp || ss.clamped > 0),
          "site %s hok=%d rc=%d/%d mis=%lld pad=%d clamped=%lld gpu=%s host=%s", st.id.c_str(), hok, rc, rc2, mis,
          pad_ok, ss.clamped, cstr(gc).c_str(), cstr(hc).c_str());
}

// Option (a) only (floor_blocks = 1) on every block site: twin parity and the
// honest check, with no block at the floor.
static void option_a_only_test(const std::vector<Site>& sites) {
    int n = 0, good = 0;
    long long mis = 0, clamped = 0;
    for (const Site& st : sites) {
        if (st.fixed) continue;
        HGroup g = st.g;
        g.fb = 1;
        HWit hw;
        const bool hok = host_pack(g, hw);
        DG d;
        d.setup(g, st.epad, st.rpad);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const long long m = diff_words(hw, gw);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts();
        const Stats ss = site_stats(g, gw);
        g_dig = fnv_w(g_dig, gw);
        n++;
        mis += m;
        clamped += ss.clamped;
        good += hok && rc == 0 && rc2 == 0 && m == 0 && csum(gc) == 0 && hw.n_bad == 0 && ss.clamped == 0;
    }
    printf("[M] Option (a) only (floor_blocks=1) on %d block sites: pack==twin mismatches=%lld, clamped blocks=%lld, "
           "honest check accepted %d/%d\n",
           n, mis, clamped, good, n);
    CHECK(n > 0 && good == n && mis == 0, "Option (a) only %d/%d", good, n);
}

// ---- Forgery controls

// The edge group: block 0 row 0 holds v (e_in 0); row 1 sits at sh = 30 and row
// 2 at sh = 10 when e_blk = 17; block 1 is a Case 1 block (row 128, sh = 0).
static HGroup edge_group(i64 v) {
    Rng r(0xED6E + (u64)v);
    HGroup g;
    g.rows = 256;
    g.C = 64;
    g.wq = 23;
    HLeg l;
    l.limbs = 2;
    l.n.assign(256 * 64, 0);
    l.e.assign(256, 0);
    l.z.assign(256, 1);
    for (long long s = 0; s < 256; s++) {
        int bits = 35;
        if (s == 0) bits = 20;
        if (s == 1) {
            l.e[s] = -13;
            bits = 40;
        }
        if (s == 2) {
            l.e[s] = 7;
            bits = 30;
        }
        if (s == 128) {
            l.e[s] = 50;
            bits = 20;
        }
        if (s > 128) {
            l.e[s] = 20;
            bits = 45;
        }
        if (s == 255) {
            l.z[s] = 0;
            l.e[s] = 100;
            continue;
        }
        for (int j = 0; j < 64; j++) l.n[s * 64 + j] = r.sval(bits);
    }
    l.n[0] = v;
    g.legs = {l};
    return g;
}

struct Verdict {
    Counts gpu{}, host{};
    int rc = 0;
};
template <u32 KN>
static Verdict check_both(const HGroup& g, const HWit& w) {
    Verdict v;
    DG d;
    d.setup(g);
    d.upload(w);
    d.zero();
    v.rc = d.check<KN>();
    CK(cudaDeviceSynchronize());
    v.gpu = d.counts();
    v.host = host_check(g, w, KN);
    return v;
}

static HWit build_at(const HGroup& g, const std::vector<i64>& e, const std::vector<Choice>& ch) {
    HWit w;
    const bool ok = host_build_rows(g, e, w) && host_build_tight(g, w, ch);
    if (!ok) printf("CHECK FAIL build_at\n");
    return w;
}

// A control: the SPEC checker refuses the forgery by its class alone; the
// mutant without that constraint accepts the forger's best witness for it.
template <u32 MUT>
static void control(const char* name, const HGroup& g, HWit w, int cls) {
    HWit ws = w, wm = w;
    host_relimb(g, ws, K_SPEC);
    host_relimb(g, wm, MUT);
    const Verdict s = check_both<K_SPEC>(g, ws);
    const Verdict m = check_both<MUT>(g, wm);
    bool only = s.gpu[cls] > 0;
    for (int k = 0; k < NCLS; k++) only &= k == cls || s.gpu[k] == 0;
    const bool ok = s.rc == 0 && m.rc == 0 && only && s.gpu == s.host && csum(m.gpu) == 0 && m.gpu == m.host;
    g_dig = fnv(g_dig, s.gpu.data(), sizeof(Counts));
    printf("[M] %s: SPEC %s (gpu %s, host %s); mutant (knobs %u) %s (gpu %s, host %s)\n", name,
           s.gpu[cls] ? "REFUSED" : "ACCEPTED", cstr(s.gpu).c_str(), cstr(s.host).c_str(), MUT,
           csum(m.gpu) ? "refused" : "accepts", cstr(m.gpu).c_str(), cstr(m.host).c_str());
    CHECK(ok, "control %s", name);
}

static void edge_and_forgery_tests() {
    const i64 T40 = 1ll << 40, T16 = 1ll << 16;
    struct E {
        i64 v;
        i64 want;
        bool edge;
    };
    const E es[4] = {{T40, 17, false}, {-T40, 17, false}, {T40 + T16, 17, false}, {T40 + T16 + 1, 18, true}};
    for (const E& t : es) {
        const HGroup g = edge_group(t.v);
        HWit hw;
        host_pack(g, hw);
        DG d;
        d.setup(g);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts();
        const i64 q0 = hto(gw.el(g, 0, EQ, 0));
        const bool ok = rc == 0 && rc2 == 0 && gw.eblk[0] == t.want && gw.eblk[1] == 50 && diff_words(hw, gw) == 0 &&
                        csum(gc) == 0 && (gw.bk(g, BEDGE, 0) == 1) == t.edge && gw.bk(g, BIS0, 1) == 1;
        printf("[M] binade edge N=%s%s, W_q=23: e_blk=%d (want %lld) q=%lld is_edge_q=%llu; check %s; pack==twin "
               "%s\n",
               t.v < 0 ? "-" : "+", t.v == T40 || t.v == -T40 ? "2^40" : (t.v == T40 + T16 ? "(2^40+2^16)" : "(2^40+2^16+1)"),
               gw.eblk[0], (long long)t.want, (long long)q0, (unsigned long long)gw.bk(g, BEDGE, 0),
               csum(gc) ? "REFUSED" : "ACCEPTED", diff_words(hw, gw) == 0 ? "yes" : "NO");
        CHECK(ok, "binade edge v=%lld", (long long)t.v);
        g_dig = fnv_w(g_dig, gw);
    }
    // Wrong exponents on the edge: each is refused by its class.
    struct W {
        i64 v;
        i64 e;
        Choice c;
        int cls;
        const char* name;
    };
    const W ws[5] = {
        {T40, 18, Choice{2, 0, 0, 0, true}, C_TEDGE, "N=+2^40 at e=18 (edge witness)"},
        {T40, 18, Choice{2, 0, 0, 0, false}, C_TSLACK, "N=+2^40 at e=18 (interior witness)"},
        {T40, 18, Choice{1, 0, 0, 0, false}, C_TCASE1, "N=+2^40 at e=18 (Case 1 witness)"},
        {T40 + T16, 18, Choice{2, 0, 0, 0, true}, C_TEDGE, "N=2^40+2^16 at e=18 (edge witness)"},
        {-T40, 18, Choice{2, 0, 0, 0, true}, C_TEDGE, "N=-2^40 at e=18 (edge witness)"},
    };
    for (const W& t : ws) {
        const HGroup g = edge_group(t.v);
        HWit w = build_at(g, {t.e, 50}, {t.c, Choice{1, 0, 128, 0, false}});
        host_relimb(g, w, K_SPEC);
        const Verdict v = check_both<K_SPEC>(g, w);
        printf("[M] wrong exponent %s: %s (gpu %s, host %s)\n", t.name, v.gpu[t.cls] ? "REFUSED" : "ACCEPTED",
               cstr(v.gpu).c_str(), cstr(v.host).c_str());
        CHECK(v.rc == 0 && v.gpu[t.cls] > 0 && v.gpu == v.host, "wrong exponent %s", t.name);
    }
    // Active-row-only pin: block 1 exponent forged from the inactive row 255.
    {
        const HGroup g = edge_group(T40);
        HWit w = build_at(g, {17, 100}, {Choice{2, 0, 0, 0, false}, Choice{2, 0, 129, 0, false}});
        const Verdict v = check_both<K_SPEC>(g, w);
        printf("[M] active-row-only: e_blk[1]=100 from inactive row 255 (e_in=100): %s (gpu %s)\n",
               csum(v.gpu) ? "REFUSED" : "ACCEPTED", cstr(v.gpu).c_str());
        CHECK(v.rc == 0 && csum(v.gpu) > 0 && v.gpu == v.host, "active-row forgery");
    }

    // The 6 malicious-prover controls (forger's best witness for each).
    const HGroup g = edge_group(T40);
    HWit hon;
    host_pack(g, hon);
    {  // 1. shift 0: q = N - 1 at sh = 0 (row 128, column 5)
        HWit w = hon;
        const long long i = 128 * 64 + 5;
        const i64 nv = g.legs[0].n[i];
        const u64 q = hfe((i128)nv - 1), ql = (u64)((nv - 1) & 1);
        w.el(g, 0, EQ, i) = q;
        w.el(g, 0, EQL, i) = ql;
        w.el(g, 0, EQH, i) = hmul(hsub(hadd(q, w.rw(g, 0, RQC, 128)), ql), INV2);
        limbs3(1, w.el(g, 0, ER0, i), w.el(g, 0, ER1, i), w.el(g, 0, ER2, i));
        control<K_SPEC & ~K_IS_SH0>("F1 shift-0 q=N-1 at sh=0 (P0-A, - is_sh0)", g, w, C_SHIFT0);
    }
    {  // 2. non-boolean tight_sig with e_blk + 1 (interior: abs_q = 2^22 + 1)
        HWit w = build_at(g, {18, 50}, {Choice{2, 0, 0, 0, false}, Choice{1, 0, 128, 0, false}});
        const u64 q = w.bk(g, BQ, 0), half = 1ull << 22;
        const u64 inv = [&] {
            u64 r = 1, b = q, e = P - 2;
            while (e) {
                if (e & 1) r = hmul(r, b);
                b = hmul(b, b);
                e >>= 1;
            }
            return r;
        }();
        w.bk(g, BSIG, 0) = hmul(hsub(1, hmul(half + 1, inv)), INV2);
        host_derive(g, w, 0);
        control<K_SPEC & ~K_SIG_BOOL>("F2 non-boolean tight_sig at e_blk=18 (v2.2 P0, TightSigBool)", g, w, C_TSIG);
    }
    {  // 3. inflated e_blk = 18 at |N| = 2^40 (edge witness, edge_slack < 0)
        HWit w = build_at(g, {18, 50}, {Choice{2, 0, 0, 0, true}, Choice{1, 0, 128, 0, false}});
        control<K_SPEC & ~K_EDGE_SLACK>("F3 inflated e_blk=18 at |N|=2^40 (Option (a) edge_slack)", g, w, C_TEDGE);
    }
    {  // 4. false is_zero_row = 1 on the active row 2 at sh = 10
        HWit w = hon;
        const long long s = 2;
        CHECK(w.rw(g, 0, RCAP, s) == 10, "F4 setup sh=%llu", (unsigned long long)w.rw(g, 0, RCAP, s));
        for (int c : {RS, RSH, RQC, RIS0}) w.rw(g, 0, c, s) = 0;
        w.rw(g, 0, RZ, s) = 1;
        for (int j = 0; j < 64; j++)
            for (int c = 0; c < NEC; c++) w.el(g, 0, c, s * 64 + j) = 0;
        control<K_SPEC & ~K_SHIFT_BIND>("F4 false is_zero_row=1 at sh=10 (NormShift)", g, w, C_SHIFTLOOKUP);
    }
    {  // 5. false is_far = 1 on the active row 1 at e_blk - e_in = 30
        HWit w = hon;
        const long long s = 1;
        CHECK(w.rw(g, 0, RCAP, s) == 30, "F5 setup sh=%llu", (unsigned long long)w.rw(g, 0, RCAP, s));
        w.rw(g, 0, RFAR, s) = 1;
        w.rw(g, 0, RCAP, s) = 63;
        w.rw(g, 0, RFX, s) = hfe(30 - 64);
        for (int c : {RS, RSH, RQC, RIS0}) w.rw(g, 0, c, s) = 0;
        w.rw(g, 0, RZ, s) = 1;
        for (int j = 0; j < 64; j++)
            for (int c = 0; c < NEC; c++) w.el(g, 0, c, s * 64 + j) = 0;
        control<K_SPEC & ~K_FAR_EXCESS>("F5 false is_far=1 at e_blk-e_in=30 (far_excess)", g, w, C_FARRANGE);
    }
    {  // 6. |q| = Qcap + 1: N = +-(2^40 + 2^16 + 1) committed at e_blk = 17
        for (int sgn = 1; sgn >= -1; sgn -= 2) {
            const HGroup g6 = edge_group(sgn * (T40 + T16 + 1));
            HWit w = build_at(g6, {17, 50}, {Choice{2, 0, 0, 0, false}, Choice{1, 0, 128, 0, false}});
            const i64 q0 = hto(w.el(g6, 0, EQ, 0));
            CHECK(q0 == sgn * ((1ll << 23) + 1), "F6 setup q=%lld", (long long)q0);
            control<K_SPEC & ~K_QCAP>(sgn > 0 ? "F6 |q|=Qcap+1 (q=+2^23+1 at e_blk=17, Qcap range)"
                                              : "F6 |q|=Qcap+1 (q=-2^23-1 at e_blk=17, Qcap range)",
                                      g6, w, C_QCAP);
        }
    }
}

// P2-2: Case 1 on the residual leg N5 (sh = 1). The gate (1 - leg_sel[res])
// keeps the generic rule off it; the ungated mutant refuses the honest
// witness, and Case 1 claimed at e_blk + 1 fails the residual rule.
static void residual_gate_test() {
    Rng r(0xB3022);
    const HGroup g = mk_res_pair(r, 0, true);
    HWit hw;
    host_pack(g, hw);
    const bool setup = hw.bk(g, BIS0, 0) == 1 && hw.bk(g, BLEG + 1, 0) == 1;
    const Verdict hs = check_both<K_SPEC>(g, hw);
    const Verdict hu = check_both<K_SPEC & ~K_RES_GATE>(g, hw);
    std::vector<i64> e = {(i64)hw.eblk[0] + 1, hw.eblk[1]};
    std::vector<Choice> ch = {Choice{1, 1, 0, 0, false}, Choice{}};
    std::vector<i64> e0;
    std::vector<Choice> c0;
    u64 nb;
    u32 ob;
    host_pin(g, e0, c0, nb, ob);
    ch[1] = c0[1];
    HWit wf = build_at(g, e, ch);
    const Verdict fs_ = check_both<K_SPEC>(g, wf);
    printf("[M] P2-2 residual gate (N4+N5, Case 1 on the residual leg at sh=1): SPEC honest %s (gpu %s); ungated "
           "mutant honest %s (gpu %s); Case 1 claimed at e_blk+1 %s (gpu %s)\n",
           csum(hs.gpu) ? "REFUSED" : "ACCEPTED", cstr(hs.gpu).c_str(), csum(hu.gpu) ? "refused" : "accepted",
           cstr(hu.gpu).c_str(), fs_.gpu[C_TCASE1] ? "REFUSED" : "ACCEPTED", cstr(fs_.gpu).c_str());
    CHECK(setup && csum(hs.gpu) == 0 && hs.gpu == hs.host && hu.gpu[C_TCASE1] > 0 && hu.gpu == hu.host &&
              fs_.gpu[C_TCASE1] > 0 && fs_.gpu == fs_.host,
          "P2-2 residual gate");
}

// ---- Option (b) cross-block floor (v2.4 Bug #5)

constexpr int OFF = INT32_MIN;  // an inactive block in floor_group

// Block b: 128 active rows at e_in = raw[b] - 20 with |N| < 2^30, and N = 2^43
// at its row 0, column 0, so e_raw = raw[b] with a Case 2 interior witness.
static HGroup floor_group(const std::vector<int>& raw, int fb) {
    Rng r(0xF100 + (u64)raw.size() * 64 + (u64)(raw[0] & 63));
    HGroup g;
    g.rows = (long long)raw.size() * BLOCK;
    g.C = 64;
    g.wq = 23;
    g.fb = fb;
    HLeg l;
    l.limbs = 2;
    l.n.assign(g.rows * 64, 0);
    l.e.assign(g.rows, 0);
    l.z.assign(g.rows, 0);
    for (size_t b = 0; b < raw.size(); b++) {
        if (raw[b] == OFF) continue;
        for (long long s = (long long)b * BLOCK; s < (long long)(b + 1) * BLOCK; s++) {
            l.z[s] = 1;
            l.e[s] = raw[b] - 20;
            for (int j = 0; j < 64; j++) l.n[s * 64 + j] = r.sval(30);
        }
        l.n[(long long)b * BLOCK * 64] = 1ll << 43;
    }
    g.legs = {l};
    return g;
}

// A witness at given e_blk and at_floor bits (e_max, blk_max, grp_nz derived
// from them) with the given tightness choices.
static HWit floor_wit(const HGroup& g, const std::vector<i64>& e, const std::vector<u64>& atf,
                      const std::vector<Choice>& ch) {
    HWit w;
    bool ok = host_build_rows(g, e, w);
    host_set_floor(g, w, e, atf);
    ok = ok && host_build_tight(g, w, ch);
    CHECK(ok, "floor_wit build");
    return w;
}

static std::vector<Choice> honest_choices(const HGroup& g) {
    std::vector<i64> er;
    std::vector<Choice> ch;
    u64 nb;
    u32 ob;
    host_pin(g, er, ch, nb, ob);
    return ch;
}

// v2.5 completeness: 2 legs, block 1 lifted from e_raw = -40 to 14 (e_max 20).
// Leg 0 is inactive on block 1, leg 1 on block 0; leg 1 rows 128..131 are
// inactive, 132..191 sit at sh = 54 (flush) and 192..255 at sh = 74 (far), so
// every active row of block 1 has is_zero_row = 1, the tight row included.
static void lifted_flush_test() {
    HGroup g = floor_group({20, OFF}, 2);
    HLeg l1;
    l1.limbs = 2;
    l1.n.assign(g.rows * g.C, 0);
    l1.e.assign(g.rows, 0);
    l1.z.assign(g.rows, 0);
    Rng r(0xF1A5);
    for (long long s = BLOCK + 4; s < 2 * BLOCK; s++) {
        l1.z[s] = 1;
        l1.e[s] = s < BLOCK + 64 ? -40 : -60;
        for (int j = 0; j < g.C; j++) l1.n[s * g.C + j] = r.sval(20);
    }
    g.legs.push_back(l1);
    HWit hw;
    const bool hok = host_pack(g, hw);
    DG d;
    d.setup(g);
    d.poison();
    d.zero();
    const int rc = d.pack();
    CK(cudaDeviceSynchronize());
    const HWit gw = d.download(g);
    const long long mis = diff_words(hw, gw);
    const int rc2 = d.check<K_SPEC>();
    CK(cudaDeviceSynchronize());
    const Counts gc = d.counts();
    const Counts hc = host_check(g, hw, K_SPEC);
    long long act = 0, flushed = 0, far = 0, ohs = 0;
    for (int m = 0; m < 2; m++)
        for (long long s = BLOCK; s < 2 * BLOCK; s++) {
            ohs += gw.rw(g, m, ROH, s);
            if (g.legs[m].z[s] != 1) continue;
            act++;
            flushed += gw.rw(g, m, RZ, s) == 1;
            far += gw.rw(g, m, RFAR, s) == 1;
        }
    const long long k = BLOCK + 4;
    const bool shape = gw.eblk[1] == 14 && gw.bk(g, BATF, 1) == 1 && gw.bk(g, BLEG + 1, 1) == 1 &&
                       gw.bk(g, BLEG + 0, 1) == 0 && gw.rw(g, 1, ROH, k) == 1 && gw.rw(g, 1, RZ, k) == 1 && ohs == 1 &&
                       act == 124 && flushed == act && far == 64 && gw.bk(g, BS, 1) == 0 && gw.bk(g, BSH, 1) == 0;
    g_dig = fnv_w(g_dig, gw);
    printf("[M] v2.5 lifted block with every active row flushed (2 legs, raw (20, -40), e_blk=(%d,%d), at_floor=%llu): "
           "%lld active rows, is_zero_row=%lld (far %lld); tight row leg 1 row %lld (is_zero_row=%llu), rows named=%lld; "
           "pack==twin mismatches=%lld; check %s (host %s)\n",
           gw.eblk[0], gw.eblk[1], (unsigned long long)gw.bk(g, BATF, 1), act, flushed, far, k,
           (unsigned long long)gw.rw(g, 1, RZ, k), ohs, mis, csum(gc) ? cstr(gc).c_str() : "ACCEPTED",
           csum(hc) ? cstr(hc).c_str() : "ACCEPTED");
    CHECK(hok && rc == 0 && rc2 == 0 && shape && mis == 0 && csum(gc) == 0 && csum(hc) == 0 && gw.n_bad == 0,
          "v2.5 lifted flushed block");
}

static void floor_tests() {
    struct T {
        std::vector<int> raw;
        int fb;
        std::vector<i64> want;
        std::vector<u64> atf, bmax;
    };
    const T ts[6] = {
        {{20, 5}, 2, {20, 14}, {0, 1}, {1, 0}},
        {{20, 5}, 1, {20, 5}, {0, 0}, {1, 1}},
        {{5, 20, 20, 16}, 4, {14, 20, 20, 16}, {1, 0, 0, 0}, {0, 1, 0, 0}},
        {{5, 20, 20, 16}, 2, {14, 20, 20, 16}, {1, 0, 0, 0}, {0, 1, 1, 0}},
        {{-3, -10, OFF, OFF}, 4, {-3, -9, 0, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}},
        {{OFF, OFF}, 2, {0, 0}, {0, 0}, {0, 0}},
    };
    for (const T& t : ts) {
        const HGroup g = floor_group(t.raw, t.fb);
        HWit hw;
        const bool hok = host_pack(g, hw);
        DG d;
        d.setup(g);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const long long mis = diff_words(hw, gw);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts();
        bool want = true;
        std::string se, sa, sm, sr;
        for (long long b = 0; b < g.nb(); b++) {
            want &= gw.eblk[b] == t.want[b] && gw.bk(g, BATF, b) == t.atf[b] && gw.bk(g, BMAX, b) == t.bmax[b];
            const std::string sep = b ? "," : "";
            sr += sep + (t.raw[b] == OFF ? std::string("off") : std::to_string(t.raw[b]));
            se += sep + std::to_string(gw.eblk[b]);
            sa += sep + std::to_string(gw.bk(g, BATF, b));
            sm += sep + std::to_string(gw.bk(g, BMAX, b));
        }
        g_dig = fnv_w(g_dig, gw);
        printf("[M] Option (b) floor raw=(%s) floor_blocks=%d: e_blk=(%s) at_floor=(%s) blk_max=(%s) e_max=%lld; "
               "pack==twin mismatches=%lld; check %s\n",
               sr.c_str(), t.fb, se.c_str(), sa.c_str(), sm.c_str(), (long long)hto(gw.bk(g, BEMAX, 0)), mis,
               csum(gc) ? cstr(gc).c_str() : "ACCEPTED");
        CHECK(hok && rc == 0 && rc2 == 0 && want && mis == 0 && csum(gc) == 0 && gw.n_bad == 0,
              "Option (b) floor raw[0]=%d fb=%d", t.raw[0], t.fb);
    }
    // At the floor exactly (raw = e_max - 6): the at_floor witness of the same
    // e_blk is also accepted.
    {
        const HGroup g = floor_group({20, 14}, 2);
        std::vector<Choice> ch = honest_choices(g);
        ch[1] = host_lifted(g, 1);
        const HWit w = floor_wit(g, {20, 14}, {0, 1}, ch);
        const Verdict v = check_both<K_SPEC>(g, w);
        printf("[M] Option (b) raw=(20,14): at_floor=1 witness at e_blk=14 %s (gpu %s, host %s)\n",
               csum(v.gpu) ? "REFUSED" : "ACCEPTED", cstr(v.gpu).c_str(), cstr(v.host).c_str());
        CHECK(v.rc == 0 && csum(v.gpu) == 0 && v.gpu == v.host, "Option (b) at the floor exactly");
    }
    // The forgeries (each SPEC refuses by NormBlockFloor alone; the checker
    // without the floor constraints accepts the forger's witness).
    constexpr u32 MUT = K_SPEC & ~K_FLOOR;
    const HGroup g1 = floor_group({20, 5}, 2);
    const std::vector<Choice> c1 = honest_choices(g1);
    {
        const HWit w = floor_wit(g1, {21, 15}, {1, 1}, {host_lifted(g1, 0), host_lifted(g1, 1)});
        control<MUT>("FL1 e_max+1: blk_max = at_floor = 1 at e_blk=21, block 1 at 15 (raw 20, 5)", g1, w,
                     C_BLKFLOOR);
    }
    {
        const HWit w = floor_wit(g1, {20, 16}, {0, 1}, {c1[0], host_lifted(g1, 1)});
        control<MUT>("FL2 at_floor = 1 at the wrong floor e_blk=16 (raw 20, 5; floor 14)", g1, w, C_BLKFLOOR);
    }
    {
        const HGroup g2 = floor_group({20, 13}, 2);
        const HWit w = floor_wit(g2, {20, 13}, {0, 0}, honest_choices(g2));
        control<MUT>("FL3 e_blk = e_max - 7 with its Option (a) witness (raw 20, 13)", g2, w, C_BLKFLOOR);
    }
    {
        HWit w = floor_wit(g1, {20, 21}, {0, 1}, {c1[0], host_lifted(g1, 1)});
        for (long long b = 0; b < 2; b++) {
            w.bk(g1, BEMAX, b) = hfe(20);
            w.bk(g1, BMAX, b) = b == 0;
        }
        control<MUT>("FL4 e_blk = e_max + 1 at_floor = 1 (raw 20, 5; e_max 20)", g1, w, C_BLKFLOOR);
    }
    {
        const HGroup g3 = floor_group({-3, -10, OFF, OFF}, 4);
        const std::vector<Choice> c3 = honest_choices(g3);
        HWit w = floor_wit(g3, {-3, -6, 0, 0}, {0, 1, 0, 0}, {c3[0], host_lifted(g3, 1), Choice{}, Choice{}});
        for (long long b = 0; b < 4; b++) {
            w.bk(g3, BEMAX, b) = 0;
            w.bk(g3, BMAX, b) = b == 2;
        }
        control<MUT>("FL5 blk_max on an inactive block: e_max = 0 lifts block 1 to -6 (raw -3, -10; honest -9)", g3,
                     w, C_BLKFLOOR);
    }
    // v2.5 P0-1: the all-zero block 1 forged active and at the floor (blk_nz =
    // at_floor = 1, e_blk = e_max - 6) passes every floor rule; the tight row
    // it must now name is missing (FL6) or inactive (FL6b).
    {
        const HGroup g6 = floor_group({20, OFF}, 2);
        const std::vector<Choice> c6 = honest_choices(g6);
        HWit w = floor_wit(g6, {20, 14}, {0, 1}, {c6[0], Choice{}});
        w.bk(g6, BNZ, 1) = 1;
        control<K_SPEC & ~K_TSEL_BNZ>(
            "FL6 all-zero block 1 forged blk_nz = at_floor = 1 at e_blk = e_max - 6 = 14, no tight row (raw 20, off)",
            g6, w, C_TONEHOT);
        w.bk(g6, BLEG + 0, 1) = 1;
        w.rw(g6, 0, ROH, BLOCK) = 1;
        control<K_SPEC & ~K_TROW_ACT>(
            "FL6b the same forgery with tight_row_oh and leg_sel on its inactive row 128 (raw 20, off)", g6, w,
            C_TONEHOT);
    }
    lifted_flush_test();
}

// Row 255 (inactive) with e_in = 100, 0, -1000 or 10^6: same witness bytes.
static void active_row_test(const Site& st) {
    HGroup g = st.g;
    DG d;
    d.setup(g);
    std::vector<HWit> got;
    for (int32_t e : {100, 0, -1000, 1000000}) {
        g.legs[0].e[255] = e;
        d.set_inputs(g);
        d.poison();
        d.zero();
        CHECK(d.pack() == 0, "active-row pack");
        CK(cudaDeviceSynchronize());
        got.push_back(d.download(g));
    }
    long long dif = 0;
    for (size_t k = 1; k < got.size(); k++) dif += diff_words(got[0], got[k]);
    printf("[M] active-row-only pin (%s, row 255 inactive, e_in = 100 / 0 / -1000 / 10^6): e_blk[1] = %d %d %d %d, "
           "witness words differing = %lld\n",
           st.id.c_str(), got[0].eblk[1], got[1].eblk[1], got[2].eblk[1], got[3].eblk[1], dif);
    CHECK(dif == 0, "active-row-only pin");
}

// v2.4 Bug #1 gates: the exact tie |N| = 2^23 at sh = 24 on the residual leg
// N5 is a zero row (accepted), both N8 ties at sh = 24 are accepted through
// r_one / s_one, and 3 forged N8 witnesses are refused by FixedRne.
static void sh24_tie_tests() {
    {
        HGroup g;
        g.rows = 128;
        g.C = 64;
        g.wq = 22;
        HLeg a, c;
        a.limbs = 2;
        c.limbs = 1;
        c.shmin = 1;
        for (HLeg* l : {&a, &c}) {
            l->n.assign(128 * 64, 0);
            l->e.assign(128, 0);
            l->z.assign(128, 1);
        }
        for (long long s = 0; s < 128; s++) c.e[s] = -21;
        a.n[0] = 1ll << 25;
        c.n[0] = 1ll << 23;
        c.n[1] = -(1ll << 23);
        g.legs = {a, c};
        HWit hw;
        host_pack(g, hw);
        DG d;
        d.setup(g);
        d.zero();
        d.poison();
        CHECK(d.pack() == 0, "sh=24 tie pack");
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const Verdict v = check_both<K_SPEC>(g, gw);
        const u64 cap = gw.rw(g, 1, RCAP, 0), zr = gw.rw(g, 1, RZ, 0);
        const bool ok = diff_words(hw, gw) == 0 && v.rc == 0 && csum(v.gpu) == 0 && v.gpu == v.host && cap == 24 &&
                        zr == 1 && gw.n_bad == 0;
        printf("[M] v2.4 residual tie: N5 |N|=2^23 at sh=%llu (W_q=22, NormShift_res flush at 24): is_zero_row=%llu, "
               "honest witness %s (gpu %s, host %s); pack==twin %s\n",
               (unsigned long long)cap, (unsigned long long)zr, csum(v.gpu) ? "REFUSED" : "ACCEPTED",
               cstr(v.gpu).c_str(), cstr(v.host).c_str(), diff_words(hw, gw) == 0 ? "yes" : "NO");
        CHECK(ok, "v2.4 residual tie at sh=24");
        g_dig = fnv_w(g_dig, gw);
    }
    // N8 at sh = 24: k 2^24 + 2^23 with k even (r_val = 2^24) and k odd (s_val
    // = 2^24), and 3.5 * 2^24 + 2 for the r_val = 2^24 + 1 forgery.
    const long long S = 1ll << 24;
    const std::vector<i64> x = {(1ll << 30) + (1ll << 23), 3 * S + (1ll << 23), 3 * S + (1ll << 23) + 2};
    const long long n = (long long)x.size();
    Dev<int64_t> dx(n);
    Dev<u64> out(NFC * n);
    Dev<unsigned long long> nbad(1), fail(NCLS);
    dx.up(x);
    out.fill(0xA5);
    nbad.fill(0);
    const int rc = zkml_tv_b3_norm_fixed_pack_dev(dx.p, n, 24, QCAP_N8, out.p, n, nbad.p, 0);
    CK(cudaDeviceSynchronize());
    const std::vector<u64> hon = out.down(NFC * n);
    auto check = [&](const std::vector<u64>& w) {
        out.up(w);
        nbad.fill(0);
        fail.fill(0);
        const int c = zkml_tv_b3_norm_fixed_check_dev(dx.p, n, 24, QCAP_N8, out.p, n, nbad.p, fail.p, 0);
        CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> f = fail.down(NCLS);
        f.push_back((unsigned long long)c);
        return f;
    };
    const std::vector<unsigned long long> fh = check(hon);
    u64 fhs = 0;
    for (int k = 0; k < NCLS; k++) fhs += fh[k];
    const bool ties_ok = rc == 0 && fh[NCLS] == 0 && fhs == 0 && hon[FR * n + 0] == (u64)S && hon[FR1 * n + 0] == 1 &&
                         hon[FS1 * n + 0] == 0 && hon[FR1 * n + 1] == 0 && hon[FS1 * n + 1] == 1 &&
                         hon[FQ * n + 0] == 64 && hon[FQ * n + 1] == 4;
    printf("[M] v2.4 N8 ties at sh=24: x = 64.5 * 2^24 -> q=%llu r_val=2^24 r_one=%llu s_one=%llu; x = 3.5 * 2^24 -> "
           "q=%llu r_one=%llu s_one=%llu; honest check %s (%llu refusals)\n",
           (unsigned long long)hon[FQ * n + 0], (unsigned long long)hon[FR1 * n + 0], (unsigned long long)hon[FS1 * n + 0],
           (unsigned long long)hon[FQ * n + 1], (unsigned long long)hon[FR1 * n + 1], (unsigned long long)hon[FS1 * n + 1],
           fhs ? "REFUSED" : "ACCEPTED", (unsigned long long)fhs);
    CHECK(ties_ok, "v2.4 N8 ties accepted");
    // Each control breaks 1 FixedRne rule and keeps q_half exact.
    const char* names[3] = {"r_val = 2^24 + 1 with r_one = 1 (q' = 3, q_lsb' = 1 at x = 3.5 * 2^24 + 2)",
                            "r_one = 2 on the r_val = 2^24 tie (x = 64.5 * 2^24)",
                            "s_one = 2 on the s_val = 2^24 tie (x = 3.5 * 2^24)"};
    int refused = 0;
    for (int t = 0; t < 3; t++) {
        std::vector<u64> w = hon;
        if (t == 0) {
            w[FQ * n + 2] = 3;
            w[FQL * n + 2] = 1;
            w[FQH * n + 2] = hmul(hsub(hadd(3, (u64)QCAP_N8), 1), INV2);
            w[FR * n + 2] = (u64)S + 1;
            w[FR1 * n + 2] = 1;
            w[FS1 * n + 2] = 0;
        } else if (t == 1) {
            w[FR1 * n + 0] = 2;
        } else {
            w[FS1 * n + 1] = 2;
        }
        const std::vector<unsigned long long> f = check(w);
        bool only = f[C_FIXED] == 1 && f[NCLS] == 0;
        for (int k = 0; k < NCLS; k++) only &= k == C_FIXED || f[k] == 0;
        refused += only;
        g_dig = fnv(g_dig, f.data(), f.size() * sizeof(unsigned long long));
        printf("[M] N8 control %s: FixedRne=%llu NormQcapRange=%llu NonCanonical=%llu: %s\n", names[t], f[C_FIXED],
               f[C_QCAP], f[C_NONCANON], only ? "REFUSED (FixedRne only)" : "NOT REFUSED");
    }
    CHECK(refused == 3, "N8 r_one/s_one controls %d/3", refused);
}

// W_q = 4: every N in [-5000, 5000] \ {0} (1 active row per block, e_in = 0)
// against every e in [0, 16] and the 5 witness shapes (Case 1; Case 2 interior
// or edge, with the honest sign or the other boolean sign). Exactly one e is
// accepted per N, and it is the pin.
static void exhaustive_test() {
    const long long NB = 10000, rows = NB * BLOCK;
    HGroup g;
    g.rows = rows;
    g.C = 1;
    g.wq = 4;
    HLeg l;
    l.limbs = 2;
    l.n.assign(rows, 0);
    l.e.assign(rows, 0);
    l.z.assign(rows, 0);
    for (long long b = 0; b < NB; b++) {
        l.z[b * BLOCK] = 1;
        l.n[b * BLOCK] = b < 5000 ? b - 5000 : b - 4999;
    }
    g.legs = {l};
    HWit hw;
    host_pack(g, hw);
    DG d;
    d.setup(g);
    d.poison();
    d.zero();
    CHECK(d.pack() == 0, "exhaustive pack");
    CK(cudaDeviceSynchronize());
    const HWit gw = d.download(g);
    const long long mis = diff_words(hw, gw);
    d.zero();
    CHECK(d.check<K_SPEC>() == 0, "exhaustive honest check");
    CK(cudaDeviceSynchronize());
    const u64 hbad = d.nbad.down(1)[0];
    std::vector<u32> acc(NB, 0);
    long long pairs = 0;
    for (int e = 0; e <= 16; e++) {
        HWit w;
        host_build_rows(g, std::vector<i64>(NB, e), w);
        d.upload(w);
        for (int v = 0; v < 5; v++) {
            std::vector<Choice> ch(NB);
            for (long long b = 0; b < NB; b++) ch[b] = v == 0 ? Choice{1, 0, b * BLOCK, 0, false}
                                                              : Choice{2, 0, b * BLOCK, 0, v >= 3};
            host_build_tight(g, w, ch);
            if (v == 2 || v == 4)
                for (long long b = 0; b < NB; b++) {
                    w.bk(g, BSIG, b) ^= 1;
                    host_derive(g, w, b);
                }
            d.upload_tight(w);
            d.zero();
            CHECK(d.check<K_SPEC>() == 0, "exhaustive check");
            CK(cudaDeviceSynchronize());
            const std::vector<uint32_t> fl = d.bfl.down(NB);
            for (long long b = 0; b < NB; b++)
                if (fl[b] == 0) {
                    acc[b] |= 1u << e;
                    pairs++;
                }
        }
    }
    long long uniq = 0, match = 0;
    for (long long b = 0; b < NB; b++) {
        uniq += __builtin_popcount(acc[b]) == 1;
        match += acc[b] == (1u << gw.eblk[b]);
    }
    g_dig = fnv_v(g_dig, acc);
    printf("[M] exhaustive W_q=4 uniqueness: N in [-5000, 5000]\\{0} x e in [0, 16] x 5 witness shapes = %lld GPU "
           "block checks; accepted pairs=%lld; N with exactly 1 accepted e=%lld/10000; accepted e == GPU pin "
           "%lld/10000; pack==twin mismatches=%lld; honest n_bad=%llu\n",
           NB * 17 * 5, pairs, uniq, match, mis, (unsigned long long)hbad);
    CHECK(uniq == NB && match == NB && mis == 0 && hbad == 0, "exhaustive uniqueness");
}

// ---- Launcher refusals, pending errors, R-SC3

__global__ void tv_b3n_harness_plant_k() {}
static int bad_launch() {
    tv_b3n_harness_plant_k<<<1, 2048>>>();
    return (int)cudaPeekAtLastError();
}

static void refusal_tests() {
    const HGroup g = edge_group(1ll << 40);
    DG d;
    d.setup(g);
    d.zero();
    int pass = 0, total = 0;
    auto expect = [&](int got, int want, const char* what) {
        total++;
        if (got == want) {
            pass++;
        } else {
            printf("  refusal %s: got %d want %d\n", what, got, want);
        }
    };
    TvB3NormLeg L = d.legs[0];
    TvB3NormOut o = d.out();
    auto pk = [&](const TvB3NormLeg* lg, int nl, long long rows, int w, int wq, TvB3NormOut oo, int fb = 1) {
        return zkml_tv_b3_norm_group_pin_and_pack_dev(lg, nl, rows, w, wq, fb, oo, d.eblk.p, d.work.p, d.nbad.p,
                                                      d.orbad.p, 0);
    };
    expect(pk(nullptr, 1, 256, 64, 23, o), -1, "null legs");
    TvB3NormLeg ln = L;
    ln.n = nullptr;
    expect(pk(&ln, 1, 256, 64, 23, o), -1, "null leg N");
    expect(pk(&L, 0, 256, 64, 23, o), -2, "n_legs 0");
    expect(pk(&L, 5, 256, 64, 23, o), -2, "n_legs 5");
    TvB3NormLeg lb = L;
    lb.n_limbs = 4;
    expect(pk(&lb, 1, 256, 64, 23, o), -2, "limbs 4");
    lb = L;
    lb.sh_min = 1;
    expect(pk(&lb, 1, 256, 64, 23, o), -2, "residual with 2 limbs");
    lb.sh_min = 2;
    expect(pk(&lb, 1, 256, 64, 23, o), -2, "sh_min 2");
    expect(pk(&L, 1, 200, 64, 23, o), -2, "rows not a multiple of 128");
    expect(pk(&L, 1, 256, 48, 23, o), -2, "width not a power of 2");
    expect(pk(&L, 1, 256, 8192, 23, o), -2, "width 8192");
    expect(pk(&L, 1, 256, 64, 1, o), -2, "W_q 1");
    expect(pk(&L, 1, 256, 64, 24, o), -2, "W_q 24");
    expect(pk(&L, 1, 256, 64, 23, o, 0), -2, "floor_blocks 0");
    expect(pk(&L, 1, 256, 64, 23, o, -2), -2, "floor_blocks -2");
    expect(pk(&L, 1, 256, 64, 23, o, 3), -2, "floor_blocks 3 (not a power of 2)");
    expect(pk(&L, 1, 256, 64, 23, o, 4), -2, "floor_blocks 4 (does not divide 2 blocks)");
    TvB3NormOut ob = o;
    ob.estride = 100;
    expect(pk(&L, 1, 256, 64, 23, ob), -2, "estride below rows*width");
    ob = o;
    ob.rstride = MAX_STRIDE + 1;
    expect(pk(&L, 1, 256, 64, 23, ob), -2, "rstride past MAX_STRIDE");
    ob = o;
    ob.row = o.elem + 8;
    expect(pk(&L, 1, 256, 64, 23, ob), -2, "row overlaps elem");
    ob = o;
    ob.blk = (uint64_t*)d.n[0].p;
    expect(pk(&L, 1, 256, 64, 23, ob), -2, "blk overlaps the input N");
    ob = o;
    ob.colh = nullptr;
    expect(pk(&L, 1, 256, 64, 23, ob), -1, "null colh");
    expect(zkml_tv_b3_norm_group_pin_and_pack_dev(&L, 1, 256, 64, 23, 1, o, d.eblk.p, nullptr, d.nbad.p, d.orbad.p,
                                                  0),
           -1, "null work");
    expect(zkml_tv_b3_norm_group_check_dev(&L, 1, 256, 64, 23, 1, d.wit(), d.work.p, d.nbad.p, nullptr, nullptr, 0),
           -1, "check null fail");
    expect(zkml_tv_b3_norm_group_check_dev(&L, 1, 256, 64, 23, 1, d.wit(), (uint64_t*)d.elem.p, d.nbad.p, d.fail.p,
                                           nullptr, 0),
           -2, "check work overlaps the witness");
    expect(zkml_tv_b3_norm_group_check_dev(&L, 1, 256, 64, 23, 3, d.wit(), d.work.p, d.nbad.p, d.fail.p, nullptr, 0),
           -2, "check floor_blocks 3");
    expect(zkml_tv_b3_norm_pin_and_pack_dev(256, 64, 23, 2, 0, 2, L.n, L.e_in, L.row_nz, o, d.eblk.p, d.work.p,
                                            d.nbad.p, d.orbad.p, 0),
           0, "1-leg pack (floor_blocks 2)");
    expect(zkml_tv_b3_norm_check_dev(256, 64, 23, 2, 0, 2, L.n, L.e_in, L.row_nz, d.wit(), d.work.p, d.nbad.p,
                                     d.fail.p, d.bfl.p, 0),
           0, "1-leg check (floor_blocks 2)");
    CK(cudaDeviceSynchronize());
    expect((int)d.nbad.down(1)[0], 0, "1-leg pack + check n_bad");
    unsigned long long* nb4 = (unsigned long long*)((char*)d.nbad.p + 4);
    unsigned long long* fl4 = (unsigned long long*)((char*)d.fail.p + 4);
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 24, QCAP_N8, d.elem.p, 64, nb4, 0), -2,
           "fixed pack misaligned n_bad");
    expect(zkml_tv_b3_norm_fixed_check_dev(L.n, 64, 24, QCAP_N8, d.elem.p, 64, nb4, d.fail.p, 0), -2,
           "fixed check misaligned n_bad");
    expect(zkml_tv_b3_norm_fixed_check_dev(L.n, 64, 24, QCAP_N8, d.elem.p, 64, d.nbad.p, fl4, 0), -2,
           "fixed check misaligned fail");
    expect(zkml_tv_b3_norm_fixed_pack_dev((const int64_t*)((const char*)L.n + 4), 64, 24, QCAP_N8, d.elem.p, 64,
                                          d.nbad.p, 0),
           -2, "fixed pack misaligned x");
    expect(zkml_tv_b3_norm_fixed_check_dev(L.n, 64, 24, QCAP_N8, (const uint64_t*)((const char*)d.elem.p + 4), 64,
                                           d.nbad.p, d.fail.p, 0),
           -2, "fixed check misaligned out");
    expect(pk(&L, 1, 256, 64, 23, o), 0, "pack after the refusals");
    TvB3NormOut om = o;
    om.blk = (uint64_t*)((char*)o.blk + 4);
    expect(pk(&L, 1, 256, 64, 23, om), -2, "pack misaligned blk");
    expect(zkml_tv_b3_norm_group_pin_and_pack_dev(&L, 1, 256, 64, 23, 1, o, d.eblk.p, d.work.p, nb4, d.orbad.p, 0),
           -2, "pack misaligned n_bad");
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 0, QCAP_N8, d.elem.p, 64, d.nbad.p, 0), -2, "fixed sh 0");
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 25, QCAP_N8, d.elem.p, 64, d.nbad.p, 0), -2, "fixed sh 25");
    expect(zkml_tv_b3_norm_fixed_pack_dev(nullptr, 64, 24, QCAP_N8, d.elem.p, 64, d.nbad.p, 0), -1, "fixed null x");
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 24, QCAP_N8, d.elem.p, 32, d.nbad.p, 0), -2,
           "fixed stride below n");
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 24, QCAP_N8 + 1, d.elem.p, 64, d.nbad.p, 0), -2, "fixed odd Qcap");
    expect(zkml_tv_b3_norm_fixed_pack_dev(L.n, 64, 24, 0, d.elem.p, 64, d.nbad.p, 0), -2, "fixed Qcap 0");
    expect(zkml_tv_b3_norm_fixed_check_dev(L.n, 64, 24, 1ll << 24, d.elem.p, 64, d.nbad.p, d.fail.p, 0), -2,
           "fixed Qcap 2^24");
    expect((int)zkml_tv_b3_norm_work_words(1, 256), (int)(256 * 4 + 2 * 2), "work words");
    expect(zkml_tv_b3_norm_classes(), NCLS, "classes");
    expect(std::string(zkml_tv_b3_norm_class_name(C_BLKFLOOR)) == "NormBlockFloor" ? 0 : -9, 0, "class name");
    CK(cudaDeviceSynchronize());
    printf("[M] launcher refusals: %d/%d (nulls, n_legs, limbs, sh_min, rows, width, W_q, floor_blocks, strides, "
           "MAX_STRIDE, overlaps, misaligned pointers incl. fixed n_bad/fail, fixed sh/null/stride/Qcap, 1-leg "
           "wrappers)\n",
           pass, total);
    CHECK(pass == total && total > 0, "launcher refusals %d/%d", pass, total);
}

static void pending_error_tests() {
    if (g_no_plant) {
        printf("[M] pending-error tests skipped (--no-plant)\n");
        return;
    }
    const HGroup g = edge_group(1ll << 40);
    DG d;
    d.setup(g);
    int pass = 0, total = 0;
    auto one = [&](int (*f)(DG&), const char* what) {
        const int e0 = bad_launch();
        const int rc = f(d);
        const int kept = (int)cudaGetLastError();
        total++;
        if (e0 != 0 && rc == e0 && kept == e0) {
            pass++;
        } else {
            printf("  pending %s: e0=%d rc=%d kept=%d\n", what, e0, rc, kept);
        }
    };
    one([](DG& x) { return x.pack(); }, "pack");
    one([](DG& x) { return x.check<K_SPEC>(); }, "check");
    one(
        [](DG& x) {
            return zkml_tv_b3_norm_fixed_pack_dev(x.legs[0].n, 64, 24, QCAP_N8, x.elem.p, 64, x.nbad.p, 0);
        },
        "fixed pack");
    one(
        [](DG& x) {
            return zkml_tv_b3_norm_fixed_check_dev(x.legs[0].n, 64, 24, QCAP_N8, x.elem.p, 64, x.nbad.p, x.fail.p,
                                                   0);
        },
        "fixed check");
    CK(cudaDeviceSynchronize());
    printf("[M] pending CUDA error returned before any launch and kept: %d/%d entry points\n", pass, total);
    CHECK(pass == total, "pending errors");
}

__global__ void harness_dirty(const u64* p, u64 cnt, unsigned long long* nzc) {
    unsigned long long k = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += (u64)gridDim.x * blockDim.x) k += p[i] != 0;
    if (k) atomicAdd(nzc, k);
}

// R-SC3: a planted skip of the scrub is caught by the canary; scrub_dev zeroes
// alone and in a graph, refuses null, and reports (keeps) a pending error.
static void rsc3_tests() {
    const size_t words = 1 << 16, bytes = words * 8;
    Dev<u64> buf(words);
    Dev<unsigned long long> nzc(1);
    auto dirty = [&] {
        CK(cudaMemset(nzc.p, 0, 8));
        harness_dirty<<<64, 256>>>(buf.p, words, nzc.p);
        CK(cudaDeviceSynchronize());
        return nzc.down(1)[0];
    };
    buf.fill(0xA5);
    const unsigned long long skipped = dirty();
    const int rc = zkml_tv_b3_norm_scrub_dev(buf.p, bytes, 0);
    CK(cudaDeviceSynchronize());
    const unsigned long long after = dirty();
    const int rc_null = zkml_tv_b3_norm_scrub_dev(nullptr, 8, 0);
    const int rc_zero = zkml_tv_b3_norm_scrub_dev(nullptr, 0, 0);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t gx;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int rc_cap = zkml_tv_b3_norm_scrub_dev(buf.p, bytes, st);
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
        rc_pend = zkml_tv_b3_norm_scrub_dev(buf.p, bytes, 0);
        kept = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        after_pend = dirty();
    }
    const bool pend_ok = g_no_plant || (e0 != 0 && rc_pend == e0 && kept == e0 && after_pend == 0);
    const bool ok = skipped == words && rc == 0 && after == 0 && rc_null == -1 && rc_zero == 0 && rc_cap == 0 &&
                    after_graph == 0 && pend_ok;
    printf("[M] R-SC3 canary: planted skip leaves %llu of %zu words nonzero (caught); scrub_dev rc=%d nonzero=%llu; "
           "null rc=%d; 0 bytes rc=%d; graph capture rc=%d nonzero=%llu; pending error %d: rc=%d kept=%d "
           "nonzero=%llu%s; verdict=%s\n",
           skipped, words, rc, after, rc_null, rc_zero, rc_cap, after_graph, e0, rc_pend, kept, after_pend,
           g_no_plant ? " (skipped: --no-plant)" : "", ok ? "PASS" : "FAIL");
    CHECK(ok, "R-SC3 canary");
}

// ---- Benchmark: every site of one layer (and the head) back to back

static double median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

static void bench(const std::vector<Site>& sites, int reps) {
    std::vector<std::unique_ptr<DG>> dg(sites.size());
    struct Fx {
        Dev<int64_t> x;
        Dev<u64> out;
        Dev<unsigned long long> nbad, fail;
    };
    std::vector<std::unique_ptr<Fx>> fx(sites.size());
    for (size_t k = 0; k < sites.size(); k++) {
        if (sites[k].fixed) {
            fx[k].reset(new Fx);
            const long long n = (long long)sites[k].fx.size();
            fx[k]->x.alloc(n);
            fx[k]->x.up(sites[k].fx);
            fx[k]->out.alloc(NFC * n);
            fx[k]->nbad.alloc(1);
            fx[k]->fail.alloc(NCLS);
            fx[k]->nbad.fill(0);
            fx[k]->fail.fill(0);
        } else {
            dg[k].reset(new DG);
            dg[k]->setup(sites[k].g);
            dg[k]->zero();
        }
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto elems = [&](int mask) {
        long long t = 0;
        for (const Site& s : sites)
            if (mask >> s.part & 1) t += s.fixed ? (long long)s.fx.size() : s.g.E() * s.g.nl();
        return t;
    };
    int bad = 0;
    auto run = [&](int mask, bool chk) {
        for (size_t k = 0; k < sites.size(); k++) {
            if (!(mask >> sites[k].part & 1)) continue;
            if (sites[k].fixed) {
                Fx& f = *fx[k];
                const long long n = (long long)sites[k].fx.size();
                bad |= chk ? zkml_tv_b3_norm_fixed_check_dev(f.x.p, n, 24, QCAP_N8, f.out.p, n, f.nbad.p, f.fail.p, st)
                           : zkml_tv_b3_norm_fixed_pack_dev(f.x.p, n, 24, QCAP_N8, f.out.p, n, f.nbad.p, st);
            } else {
                bad |= chk ? dg[k]->check<K_SPEC>(st) : dg[k]->pack(st);
            }
        }
    };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto timeit = [&](auto&& fn) {
        for (int i = 0; i < 5; i++) fn();
        CK(cudaStreamSynchronize(st));
        std::vector<float> ms;
        for (int i = 0; i < reps; i++) {
            CK(cudaEventRecord(e0, st));
            fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float t = 0;
            CK(cudaEventElapsedTime(&t, e0, e1));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        return std::make_pair(median(ms), (double)ms.front());
    };
    auto graph_of = [&](int mask) {
        cudaGraph_t gr;
        cudaGraphExec_t gx;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        run(mask, false);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&gx, gr, 0));
        CK(cudaGraphDestroy(gr));
        return gx;
    };
    char host[128] = {0};
    gethostname(host, sizeof(host) - 1);
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    auto groups = [&](int mask) {
        int t = 0;
        for (const Site& s : sites) t += mask >> s.part & 1;
        return t;
    };
    const int L = 2, H = 1;
    const auto ps = timeit([&] { run(L, false); });
    cudaGraphExec_t gl = graph_of(L);
    const auto pg = timeit([&] { CK(cudaGraphLaunch(gl, st)); });
    const auto cs = timeit([&] { run(L, true); });
    const auto hs = timeit([&] { run(H, false); });
    cudaGraphExec_t gh = graph_of(H);
    const auto hg = timeit([&] { CK(cudaGraphLaunch(gh, st)); });
    const auto hc = timeit([&] { run(H, true); });
    CK(cudaStreamSynchronize(st));
    CK(cudaGraphExecDestroy(gl));
    CK(cudaGraphExecDestroy(gh));
    printf("[M] bench host=%s gpu=\"%s\" sm_%d%d reps=%d (CUDA events, median / min ms; v2.4 sets, floor over each "
           "site):\n",
           host, pr.name, pr.major, pr.minor, reps);
    printf("[M]   layer v2.4 N1..N16 + N1b (17 normalizers in %d groups, %lld elems): pack stream %.4f / %.4f, pack "
           "graph %.4f / %.4f, check stream %.4f / %.4f\n",
           groups(L), elems(L), ps.first, ps.second, pg.first, pg.second, cs.first, cs.second);
    printf("[M]   head v2.4 HN1 + HN2 (%d groups, %lld elems): pack stream %.4f / %.4f, pack graph %.4f / %.4f, "
           "check stream %.4f / %.4f\n",
           groups(H), elems(H), hs.first, hs.second, hg.first, hg.second, hc.first, hc.second);
    CHECK(elems(L) == 1639424 && elems(H) == 131072, "v2.4 bench sets %lld / %lld", elems(L), elems(H));
    u64 tb = 0;
    for (size_t k = 0; k < sites.size(); k++)
        if (dg[k]) tb += dg[k]->nbad.down(1)[0];
    printf("[M]   bench launches rc=%d, check n_bad over all reps=%llu\n", bad, (unsigned long long)tb);
    CHECK(bad == 0 && tb == 0, "bench rc=%d n_bad=%llu", bad, (unsigned long long)tb);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(st));
}

// v2.7 Qcap 62 - sh (FineWeb L4.N1b regime) and 3-limb N9/N10/N11 at sh = 52.
static void v27_qcap62_and_3l_tests() {
    const i64 rowmax = (1ll << 61) + (1ll << 59);
    // 1. rowmax = 2^61 + 2^59 passes pack + check with 0 errors and twin parity.
    {
        HGroup g;
        g.rows = BLOCK;
        g.C = 4;
        g.wq = 23;
        HLeg l;
        l.limbs = 2;
        l.n.assign(BLOCK * 4, 0);
        l.e.assign(BLOCK, 0);
        l.z.assign(BLOCK, 1);
        l.n[0] = rowmax;
        l.n[1] = -((1ll << 61) + (1ll << 58) - 12345);
        l.n[2] = (1ll << 60) + (1ll << 38);
        l.n[3] = (1ll << 60) + (1ll << 39) + (1ll << 38);
        g.legs = {l};
        HWit hw;
        const bool hok = host_pack(g, hw);
        DG d;
        d.setup(g);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts(), hc = host_check(g, gw, K_SPEC);
        const long long mis = diff_words(hw, gw);
        const bool ok = hok && rc == 0 && rc2 == 0 && mis == 0 && csum(gc) == 0 && csum(hc) == 0 && gw.n_bad == 0 &&
                        gw.eblk[0] == 39 && gw.rw(g, 0, RQC, 0) == (1ull << 23) &&
                        hto(gw.el(g, 0, EQ, 0)) == 5242880 && hto(gw.el(g, 0, EQ, 1)) == -4718592 &&
                        hto(gw.el(g, 0, EQ, 2)) == 2097152 && hto(gw.el(g, 0, EQ, 3)) == 2097154;
        printf("[M] v2.7 Qcap 62-sh rowmax=2^61+2^59: e_blk=%d q=[%lld,%lld,%lld,%lld] mis=%lld check=%s\n",
               gw.eblk[0], (long long)hto(gw.el(g, 0, EQ, 0)), (long long)hto(gw.el(g, 0, EQ, 1)),
               (long long)hto(gw.el(g, 0, EQ, 2)), (long long)hto(gw.el(g, 0, EQ, 3)), mis,
               csum(gc) ? "REFUSED" : "ACCEPTED");
        CHECK(ok, "v2.7 rowmax=2^61+2^59");
        g_dig = fnv_w(g_dig, gw);
    }
    // 2. Lifted 3-limb rowmax = 2^61 + 2^59 at sh = 55 and sh = 59.
    for (int k = 0; k < 2; k++) {
        const int sh = k == 0 ? 55 : 59;
        const i64 want_q = k == 0 ? 80 : 5;
        const u64 want_cap = k == 0 ? 128ull : 8ull;
        HGroup g;
        g.rows = BLOCK;
        g.C = 1;
        g.wq = 23;
        HLeg l;
        l.limbs = 3;
        l.n.assign(BLOCK, 0);
        l.e.assign(BLOCK, 0);
        l.z.assign(BLOCK, 1);
        l.e[0] = sh;
        l.n[0] = 1ll << 23;
        l.n[1] = rowmax;
        g.legs = {l};
        HWit hw;
        const bool hok = host_pack(g, hw);
        DG d;
        d.setup(g);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts();
        const long long mis = diff_words(hw, gw);
        const bool ok = hok && rc == 0 && rc2 == 0 && mis == 0 && csum(gc) == 0 && gw.eblk[0] == sh &&
                        gw.rw(g, 0, RQC, 1) == want_cap && hto(gw.el(g, 0, EQ, 1)) == want_q;
        CHECK(ok, "v2.7 lifted sh=%d", sh);
        g_dig = fnv_w(g_dig, gw);
    }
    // 3. |N| = 2^62 - 1 passes at sh = 39 (q = Qcap = 2^23); 2^62, -2^62,
    // 2^62 + 1 and INT64_MIN are refused by OR_WIDTH on host and GPU.
    {
        const i64 vals[5] = {(1ll << 62) - 1, 1ll << 62, -(1ll << 62), (1ll << 62) + 1, INT64_MIN};
        int good = 0;
        for (int k = 0; k < 5; k++) {
            HGroup g;
            g.rows = BLOCK;
            g.C = 1;
            g.wq = 23;
            HLeg l;
            l.limbs = 2;
            l.n.assign(BLOCK, 0);
            l.e.assign(BLOCK, 0);
            l.z.assign(BLOCK, 1);
            l.n[0] = vals[k];
            g.legs = {l};
            HWit hw;
            const bool hok = host_pack(g, hw);
            DG d;
            d.setup(g);
            d.poison();
            d.zero();
            const int rc = d.pack();
            CK(cudaDeviceSynchronize());
            const HWit gw = d.download(g);
            bool ok = rc == 0;
            if (k == 0) {
                const int rc2 = d.check<K_SPEC>();
                CK(cudaDeviceSynchronize());
                const Counts gc = d.counts(), hc = host_check(g, gw, K_SPEC);
                ok = ok && hok && rc2 == 0 && diff_words(hw, gw) == 0 && csum(gc) == 0 && csum(hc) == 0 &&
                     gw.n_bad == 0 && gw.eblk[0] == 39 && gw.rw(g, 0, RQC, 0) == (1ull << 23) &&
                     hto(gw.el(g, 0, EQ, 0)) == (1ll << 23);
            } else {
                ok = ok && !hok && gw.n_bad > 0 && (gw.or_bad & OR_WIDTH) != 0 && hw.n_bad > 0 &&
                     (hw.or_bad & OR_WIDTH) != 0;
            }
            printf("[M] v2.7 |N| boundary N=%lld: host_pack=%d gpu n_bad=%llu or_bad=%u host n_bad=%llu "
                   "or_bad=%u %s\n",
                   (long long)vals[k], (int)hok, (unsigned long long)gw.n_bad, gw.or_bad,
                   (unsigned long long)hw.n_bad, hw.or_bad, ok ? "ok" : "BAD");
            good += ok;
        }
        CHECK(good == 5, "v2.7 |N| = 2^62 boundary %d/5", good);
    }
    // 4. 3-limb leg (N9/N10/N11) at sh = 52 stays live (exact RNE, no flush).
    {
        HGroup g;
        g.rows = BLOCK;
        g.C = 2;
        g.wq = 23;
        HLeg l;
        l.limbs = 3;
        l.n.assign(BLOCK * 2, 0);
        l.e.assign(BLOCK, 0);
        l.z.assign(BLOCK, 1);
        l.e[0] = 52;
        l.n[0] = 1ll << 23;
        l.n[2] = 7ll << 52;
        l.n[3] = -((3ll << 52) + (1ll << 51) + 1);
        g.legs = {l};
        HWit hw;
        const bool hok = host_pack(g, hw);
        DG d;
        d.setup(g);
        d.poison();
        d.zero();
        const int rc = d.pack();
        CK(cudaDeviceSynchronize());
        const HWit gw = d.download(g);
        const int rc2 = d.check<K_SPEC>();
        CK(cudaDeviceSynchronize());
        const Counts gc = d.counts();
        const long long mis = diff_words(hw, gw);
        const bool ok = hok && rc == 0 && rc2 == 0 && mis == 0 && csum(gc) == 0 && gw.eblk[0] == 52 &&
                        gw.rw(g, 0, RZ, 1) == 0 && hto(gw.el(g, 0, EQ, 2)) == 7 && hto(gw.el(g, 0, EQ, 3)) == -4;
        printf("[M] v2.7 3-limb N9/N10/N11 sh=52: is_zero_row=%llu q=[%lld,%lld] mis=%lld check=%s\n",
               (unsigned long long)gw.rw(g, 0, RZ, 1), (long long)hto(gw.el(g, 0, EQ, 2)),
               (long long)hto(gw.el(g, 0, EQ, 3)), mis, csum(gc) ? "REFUSED" : "ACCEPTED");
        CHECK(ok, "v2.7 3-limb sh=52");
        g_dig = fnv_w(g_dig, gw);
    }
}

int main(int argc, char** argv) {
    bool do_bench = false, exhaustive = true;
    int reps = 50;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--no-plant") g_no_plant = true;
        if (a == "--no-exhaustive") exhaustive = false;
        if (a == "--bench") do_bench = true;
        if (a == "--reps" && i + 1 < argc) reps = std::max(1, atoi(argv[++i]));
    }
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    char host[128] = {0};
    gethostname(host, sizeof(host) - 1);
    printf("device %s sm_%d%d host=%s\n", pr.name, pr.major, pr.minor, host);
    const std::vector<Site> sites = make_sites();
    for (const Site& s : sites) run_site(s);
    option_a_only_test(sites);
    for (const Site& s : sites)
        if (s.id == "N6") active_row_test(s);
    edge_and_forgery_tests();
    residual_gate_test();
    floor_tests();
    n8_qcap_test();
    sh24_tie_tests();
    if (exhaustive) exhaustive_test();
    refusal_tests();
    pending_error_tests();
    rsc3_tests();
    v27_qcap62_and_3l_tests();
    printf("TV_BWD_NORM_B3_DIGEST %016llx\n", (unsigned long long)g_dig);
    if (do_bench) bench(sites, reps);
    printf("TV_BWD_NORM_B3_KAT %s checks_ok=%d checks_bad=%d\n", g_bad ? "FAIL" : "PASS", g_ok, g_bad);
    return g_bad ? 1 : 0;
}

#endif  // TV_BWD_NORM_B3_MAIN
