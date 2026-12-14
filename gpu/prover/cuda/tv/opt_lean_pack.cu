// Stage C.2 lean optimizer record on the GPU: pack, lookup leaves, gate check.
// Author: Deepak Buddha.
//
// GPU twin of zkml-reduction/src/tv/opt_lean_ref.rs (402 cells, 194 RG lookup
// leaves and 391 degree-2 gates per parameter) and of the chunk-16 gain tie of
// opt_lean_gates.rs (2 cells, 1 leaf, 2 gates). One launch fills a whole
// chunk of N <= 2^19 parameters in SoA form, d_cols[col * stride + i], from
// device FP32 words, with no host round trip.
//
//   zkml_tv_opt_lean_pack_dev     17 staged kernels, one op each (the unpacks
//                                 ride with SQ); each recomputes the A9 word
//                                 chain up to its op and writes its cells and
//                                 bridge atoms, the inverse cells by 1 batch
//                                 inversion per stage. The last stage adds 1
//                                 to *d_n_bad per refused parameter (the
//                                 refusals of pack_param_record). mont = 1
//                                 adds 1 in-place conversion kernel.
//   zkml_tv_opt_lean_gain_dev     chunk 16 after the pack: cells 402 and 403
//                                 (gsm, gpe) of every row from the UnpW cells,
//                                 MR14 = gsm gpe on the gain rows; optional
//                                 leaf 194 (Pow2E).
//   zkml_tv_opt_lean_lookups_dev  22 kernels (W2 in 2 passes): the 194 leaf
//                                 values, u32 at
//                                 d_leaves[j * lstride + i]; a leaf off its
//                                 table is 0xFFFFFFFF and adds 1 to *d_n_bad,
//                                 as do a non-canonical word read and the
//                                 atom domain. _lookups_gain_dev adds leaf 194.
//   zkml_tv_opt_lean_check_dev    27 kernels: the canonical form of every cell
//                                 and bridge atom (1 kernel), the 391 gates
//                                 over GF(p) and the atom domain (21 ops, 5 of
//                                 them in 2 passes); each failure adds 1.
//                                 _check_gain_dev adds gates 391 and 392 and
//                                 holds gate 390 off the gain rows.
//   zkml_tv_opt_lean_reset_dev, _scrub_dev   counters; R-SC3 zeroing.
//
// The B.3 forms of opt_lean_gates OptForm (form 1 B3Dense: 461 cells, 220
// leaves, 437 gates, 10 bridge atoms; form 2 B3Embed: 529, 251, 497 and 11
// with g_scat). The gradient is an exact integer N 2^e_G (|N| < 2^62, N a
// field word, e_G in [-512, 512]), cast in by the D63 core (CastIn; on the
// tied embedding also CastInS and their signed add GAdd), and each record
// adds the A10 heap node Tree over 2 child words:
//   zkml_tv_opt_lean_pack_b3_dev     the front stages (CastIn; CastInS, GAdd),
//                                    SQ (the heap leaves), the heap kernels
//                                    (rows [2^(k-1), 2^k) read the leaf
//                                    squares, the rows above read the Tree
//                                    words below them, row 0 adds +0 + +0),
//                                    then G1 to A11 as above; root = node 1
//   zkml_tv_opt_lean_b3_root_dev     the root word to a device word (O_tail)
//   zkml_tv_opt_lean_lookups_b3_dev, _check_b3_dev   leaves and gates
//
// Every kernel stays within TV_OL_MAXREG = 96 registers with no local memory.
//
// Inputs: the clip c is the device word d_c[0]; s_T of parameter i is
// d_s_t_tiles[i >> tile_shift]; d_dmask may be null (every parameter decays).
// The hyper words are public and checked on the host (return -3). Field
// outputs are canonical (mont = 0) or arkworks Montgomery x 2^64 (mont = 1).
// The gain rows are the public interval [gain_lo, gain_hi); gain_hi = 0 (and
// gain_lo = 0) turns the tie off (chunks 0 to 15). With the tie on, d_cols
// holds 404 columns and d_leaves 195 rows of lstride. No counter is zeroed
// inside a launch. A chunk is usable only if every counter stays 0.
//
// Constant flow (spec 3.0): no branch, index, predicate or MUFU on a secret;
// flags are 0/1 integer math behind a volatile barrier; shifts are masked to
// 0..63. The barrier is never removed, so a gate or leaf is evaluated only in
// the kernel mode that uses it and a pack stage stops at its own op. Every
// library kernel takes the same by-value Args, so one taint signature covers
// all (secret pointers at 0x210..0x258).
//
// Build (library): nvcc -std=c++17 -arch=sm_90 -O3 -cubin opt_lean_pack.cu
// Build (harness): nvcc -std=c++17 -arch=sm_90 -O3 -DTV_OPT_LEAN_PACK_MAIN
//                  opt_lean_pack.cu -o opt_lean_pack
// Run: opt_lean_pack <ol_kat.bin> [--reps N]   (KAT from the reference)

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {
// The C-D4 hyper words of 1 step (public).
struct TvOptLeanHyper {
    uint32_t wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep;
};
}

namespace tv_opt_lean {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

constexpr u64 P = 0xFFFFFFFF00000001ull;
constexpr u64 R64 = 0xFFFFFFFFull;           // 2^64 mod p (Montgomery R)
constexpr u64 RINV = 0xFFFFFFFE00000001ull;  // 2^-64 = 2^128 mod p
constexpr u64 INV2 = 0x7FFFFFFF80000001ull;  // 2^-1
constexpr u64 INV2_24 = 0xFFFFFEFF00000101ull;  // 2^-24
constexpr u64 INV2_48 = 0xFFFEFFFF00000001ull;  // 2^-48 = -2^48
constexpr u64 P2_M135 = 1ull << 57;          // 2^-135 = 2^57 since 2^192 = 1
constexpr u64 P2_M15 = 0xFFFDFFFF00020001ull;  // 2^-15
constexpr u64 M24 = (1ull << 24) - 1;
constexpr u32 ONE_BITS = 0x3F800000u;
constexpr u32 NONE = 0xFFFFFFFFu;
constexpr int TPB = 256;
#ifndef TV_OL_MAXREG
#define TV_OL_MAXREG 96
#endif
constexpr int MAX_GRID = 8192;
constexpr int NCELLS = 402, NLOOKS = 194, NGATES = 391, NBRIDGE = 10;
// The gain tie: cells gsm and gpe, leaf Pow2E, gates Decode and Link.
constexpr int GSM = NCELLS, GPE = NCELLS + 1, NCELLS_G = NCELLS + 2, NLOOKS_G = NLOOKS + 1;
constexpr long long MAX_N = 1ll << 19;
// Strides above this could overflow a 64-bit byte offset.
constexpr uint64_t MAX_STRIDE = 1ull << 40;

// Row flags of the check (optional per-row output).
constexpr u32 RF_GATE = 1u, RF_SHAPE = 2u, RF_DOMAIN = 4u;
// Pack reason bits (*d_or_bad); OR_CAST: a B.3 N off (-2^62, 2^62) or >= p.
constexpr u32 OR_DOMAIN = 1u, OR_NANINF = 2u, OR_OVERFLOW = 4u, OR_WITNESS = 8u, OR_CAST = 16u;
// The B.3 forms and the cast-in domain of opt_lean_ref.
constexpr int NCELLS_B3D = 461, NLOOKS_B3D = 220, NGATES_B3D = 437;
constexpr int NCELLS_B3E = 529, NLOOKS_B3E = 251, NGATES_B3E = 497, NBRIDGE_B3E = 11, BR_GSCAT = 10;
constexpr int CI_ZOFF = 320, CI_EG_MIN = -512, CI_EG_MAX = 512;
constexpr u64 CI_LIM = 1ull << 62;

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
DV u64 slt(i64 a, i64 b) { return opq((u64)(a - b) >> 63); }  // |a|, |b| < 2^62
DV i64 imax(i64 a, i64 b) { return (i64)sel(slt(b, a), (u64)a, (u64)b); }
DV i64 imin(i64 a, i64 b) { return (i64)sel(slt(a, b), (u64)a, (u64)b); }
DV u64 cy3(u64 a, u64 b, u64 s) { return opq(((a & b) | ((a | b) & ~s)) >> 63); }
// __clzll lowers to a move predicated on hi != 0; this mask select does not.
DV u64 clz64(u64 x) {
    const u32 hi = (u32)(x >> 32), lo = (u32)x;
    const u32 m = (u32)opq(0u - ((hi | (0u - hi)) >> 31));
    return (u64)((u32)__clz((int)((hi & m) | (lo & ~m))) + (32u & ~m));
}
DV u64 bitlen(u64 x) { return 64ull - clz64(x); }
DV u64 sh(u64 x, i64 k) { return x << ((u32)k & 63u); }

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
DV u64 fi(i64 v) {  // |v| < 2^63
    const u64 neg = (u64)v >> 63;
    const u64 mag = sel(neg, 0ull - (u64)v, (u64)v);
    return sel(neg, fs(0, mag), mag);
}
DV u64 fxor(u64 a, u64 b) { return fs(fa(a, b), fm(fa(a, a), b)); }

// floor(N / My) for N < My 2^26, 26 fixed trips.
DV u64 ldiv26(u64 nx, u64 my, u64& rem_out) {
    u64 rem = nx, q = 0;
#pragma unroll
    for (int i = 25; i >= 0; i--) {
        const u64 t = my << i;
        const u64 ge = 1ull ^ lt(rem, t);
        rem -= t & msk(ge);
        q |= ge << i;
    }
    rem_out = rem;
    return q;
}
// floor(sqrt(N)) for N < 2^52, 26 fixed trips.
DV u64 isqrt52(u64 n, u64& rem_out) {
    u64 num = n, res = 0, bit = 1ull << 50;
#pragma unroll
    for (int i = 0; i < 26; i++) {
        const u64 t = res + bit;
        const u64 ge = 1ull ^ lt(num, t);
        num -= t & msk(ge);
        res = (res >> 1) + (bit & msk(ge));
        bit >>= 2;
    }
    rem_out = num;
    return res;
}
// 2^(k - 135) mod p for k in [0, 255] (the Dec8 entry of key k - 135).
DV u64 pow2_m135(u32 k) {
    u64 p2 = 1ull << (k & 31u);
    p2 = sel((k >> 5) & 1u, fm(p2, 1ull << 32), p2);
    p2 = sel((k >> 6) & 1u, fm(p2, R64), p2);
    p2 = sel((k >> 7) & 1u, fm(p2, RINV), p2);
    return fm(p2, P2_M135);
}
// 2^(k - 150) mod p for k in [0, 255] (the Pow2E entry of key k).
DV u64 pow2_m150(u32 k) { return fm(pow2_m135(k), P2_M15); }

// FP32 word fields (integers).
DV u64 w_s(u32 w) { return w >> 31; }
DV u64 w_e(u32 w) { return (w >> 23) & 0xFFu; }
DV u64 w_f(u32 w) { return w & 0x7FFFFFu; }
DV u64 w_h(u32 w) { return nz(w_e(w)); }
DV u64 w_m(u32 w) { return w_f(w) | (w_h(w) << 23); }
DV i64 w_ee(u32 w) { return (i64)(w_e(w) + (1ull ^ w_h(w))); }
DV u64 w_key(u32 w) { return w & 0x7FFFFFFFu; }
DV u32 word(u64 s, i64 e, u64 f) { return (u32)((s << 31) | ((u64)(u32)e << 23) | f); }

// ---- Layout (opt_lean_ref.rs: OPS, CoreCfg, core_cells, kind_cost)

enum Tag { T_D49, T_D28, T_D27, T_D25, T_LSH, T_DC, T_SQK, T_DIVD, T_DEC8, T_POW2E, T_D63 };

// NLOX: N_lo is a front cell (the cast-in m0), so the core has no NLO cell
// and no Range(24) leaf of it. RBITS > 48: rlo = r0 + 2^24 r1 + 2^48 r2.
template <int MW_, int DMAX_, bool CL_, bool QC_, bool LS_, bool EX_, bool EU_, bool ZESC_, bool ELOOK_,
          int RBITS_, int TAG_, bool NLOX_ = false>
struct Cfg {
    static constexpr int MW = MW_, DMAX = DMAX_, RBITS = RBITS_, TAG = TAG_;
    static constexpr bool CL = CL_, QC = QC_, LS = LS_, EX = EX_, EU = EU_, ZESC = ZESC_, ELOOK = ELOOK_;
    static constexpr bool NLOX = NLOX_;
    static constexpr bool R2 = RBITS_ > 24, R3 = RBITS_ > 48;
    static constexpr int DPOS = 0, HFM1 = 1, NZ = 2, QCAP = 3;
    static constexpr int LSH = 3 + QC, PL = LSH + 1, NLO = LSH + 2;
    static constexpr int EUC = 3 + QC + (3 - NLOX) * LS;
    static constexpr int LSB = EUC + EU, Q1 = LSB + 1, HQ = LSB + 2, G = LSB + 3, R0 = LSB + 4;
    static constexpr int R1 = R0 + 1, R2C = R0 + 2, S0 = R0 + 2 + R3, S1 = R0 + 4;
    static constexpr int SR = R0 + 1 + 2 * R2 + 2 * R3, INVR = SR + 1;
    static constexpr int S = INVR + 1, TSL = INVR + 1 + EX, CLC = TSL + 1, CARRY = TSL + 1 + CL;
    static constexpr int E = CARRY + 1, F = CARRY + 2, H = CARRY + 3, N = CARRY + 4;
};
using CM = Cfg<24, 49, true, true, false, false, false, false, true, 48, T_D49>;
using CA = Cfg<24, 28, false, false, true, false, false, true, true, 27, T_D28>;
using CN = Cfg<24, 28, false, false, false, false, false, false, true, 27, T_D28>;
using CD = Cfg<24, 27, true, false, false, true, true, false, true, 26, T_D27>;
using C8 = Cfg<4, 25, true, false, false, false, false, false, false, 24, T_D25>;
// The cast-in core: D <= 63, so the clamp is exact for every N < 2^62.
using CC = Cfg<24, 63, true, true, true, false, false, true, true, 62, T_D63, true>;
static_assert(CM::N == 19 && CA::N == 20 && CN::N == 17 && CD::N == 20 && C8::N == 16, "core cells");
static_assert(CC::N == 23 && CC::EUC == 6 && CC::R0 == 10 && CC::S1 == 14 && CC::INVR == 16, "cast-in core");

// Gates and leaves of one ev_core, for split check passes.
template <class C>
__host__ __device__ constexpr u32 core_gates() {
    return 16 + C::EU + 2 * C::LS + 3 * C::CL + C::EX;
}
template <class C>
__host__ __device__ constexpr u32 core_leaves() {
    return 4 + C::QC + (2 - C::NLOX) * C::LS + (C::R3 ? 6 : C::R2 ? 4 : 2) + C::ELOOK;
}

enum Op { UNPW, UNPM, UNPV, UNPG, SQ, G1, W1, T1, T2, M1, GG, T3, T4, V1, SV, DD, DEN, U, T5, W2, A11, NOPS };
enum Br { BR_W, BR_M, BR_V, BR_G, BR_WN, BR_MN, BR_VN, BR_GSQ, BR_CODE, BR_FIELD };
// The gain tie checks as one more gadget after the record: cells from 402,
// leaf 194, gates 391 (Decode) and 392 (Link); gate 390 is the A11 field link.
constexpr int GAIN = NOPS;
constexpr u32 GATE_A11_FIELD = 390;

// First cell, first leaf and first gate of each gadget (gates of an op's
// atom link follow its gadget).
__host__ __device__ constexpr int off_of(int op) {
    switch (op) {
        case UNPW: return 0;
        case UNPM: return 4;
        case UNPV: return 8;
        case UNPG: return 11;
        case SQ: return 15;
        case G1: return 34;
        case W1: return 53;
        case T1: return 72;
        case T2: return 91;
        case M1: return 110;
        case GG: return 148;
        case T3: return 167;
        case T4: return 186;
        case V1: return 205;
        case SV: return 232;
        case DD: return 251;
        case DEN: return 264;
        case U: return 291;
        case T5: return 321;
        case W2: return 340;
        case A11: return 378;
        default: return 402;
    }
}
__host__ __device__ constexpr int lb_of(int op) {
    switch (op) {
        case UNPW: return 0;
        case UNPM: return 3;
        case UNPV: return 6;
        case UNPG: return 9;
        case SQ: return 12;
        case G1: return 22;
        case W1: return 32;
        case T1: return 42;
        case T2: return 52;
        case M1: return 62;
        case GG: return 77;
        case T3: return 87;
        case T4: return 97;
        case V1: return 107;
        case SV: return 120;
        case DD: return 129;
        case DEN: return 134;
        case U: return 147;
        case T5: return 161;
        case W2: return 171;
        case A11: return 186;
        default: return 194;
    }
}
__host__ __device__ constexpr int gb_of(int op) {
    switch (op) {
        case UNPW: return 0;
        case UNPM: return 4;
        case UNPV: return 8;
        case UNPG: return 11;
        case SQ: return 15;
        case G1: return 35;
        case W1: return 55;
        case T1: return 74;
        case T2: return 93;
        case M1: return 112;
        case GG: return 147;
        case T3: return 166;
        case T4: return 185;
        case V1: return 204;
        case SV: return 229;
        case DD: return 244;
        case DEN: return 258;
        case U: return 282;
        case T5: return 309;
        case W2: return 328;
        case A11: return 363;
        default: return 391;
    }
}
static_assert(lb_of(NOPS) == NLOOKS && gb_of(NOPS) == NGATES && off_of(NOPS) == NCELLS, "record size");
static_assert(off_of(GAIN) == GSM && lb_of(GAIN) == NLOOKS && gb_of(GAIN) == NGATES, "gain gadget");
static_assert(gb_of(NOPS) - 1 == (int)GATE_A11_FIELD, "the A11 field link is the last record gate");

// Fronts and tails of the ops whose check runs in 2 passes.
constexpr u32 ADD_S_FRONT_GATES = 16, ADD_S_FRONT_LEAVES = 4, ADD_N_FRONT_GATES = 8, ADD_N_FRONT_LEAVES = 4;
constexpr u32 DIVS_FRONT_GATES = 6, DIVS_FRONT_LEAVES = 5, CAST8_TAIL_GATES = 9, CAST8_TAIL_LEAVES = 2;
static_assert(gb_of(GG) - gb_of(M1) == ADD_S_FRONT_GATES + core_gates<CA>() + 1 &&
                  lb_of(GG) - lb_of(M1) == ADD_S_FRONT_LEAVES + core_leaves<CA>() &&
                  gb_of(A11) - gb_of(W2) == ADD_S_FRONT_GATES + core_gates<CA>() + 1,
              "signed add split");
static_assert(gb_of(U) - gb_of(DEN) == ADD_N_FRONT_GATES + core_gates<CN>() &&
                  lb_of(U) - lb_of(DEN) == ADD_N_FRONT_LEAVES + core_leaves<CN>(),
              "unsigned add split");
static_assert(gb_of(T5) - gb_of(U) == DIVS_FRONT_GATES + core_gates<CD>() &&
                  lb_of(T5) - lb_of(U) == DIVS_FRONT_LEAVES + core_leaves<CD>(),
              "div split");
static_assert(gb_of(NOPS) - gb_of(A11) == core_gates<C8>() + CAST8_TAIL_GATES &&
                  lb_of(NOPS) - lb_of(A11) == core_leaves<C8>() + CAST8_TAIL_LEAVES,
              "cast8 split");
static_assert(gb_of(G1) - gb_of(SQ) == core_gates<CM>() + 1 && lb_of(G1) - lb_of(SQ) == core_leaves<CM>(),
              "mul core");
__host__ __device__ constexpr bool split_chk(int op) {
    return op == M1 || op == W2 || op == DEN || op == U || op == A11;
}
// The lookup kernels split W2 only (its canonical reads fill 96 registers).
__host__ __device__ constexpr bool split_look(int op) { return op == W2; }

// Pack stages: one op per kernel (the unpacks ride with SQ) keeps every stage
// under the register cap; A11 runs last and counts the row flags.
__host__ __device__ constexpr int stage_of(int op) { return op <= SQ ? 0 : op - SQ; }
constexpr int NST = A11 - SQ + 1;
static_assert(off_of(A11) + C8::N + 8 == NCELLS && off_of(W2) + 18 + CA::N == off_of(A11), "cell layout");
static_assert(off_of(U) + 10 + CD::N == off_of(T5) && off_of(SV) + 19 == off_of(DD), "cell layout");

// The 27 inverse cells, batch inverted at the end of their op's stage.
constexpr int NINV = 27;
__host__ __device__ constexpr int inv_cell(int k) {
    switch (k) {
        case 0: return 27;
        case 1: return 46;
        case 2: return 65;
        case 3: return 84;
        case 4: return 103;
        case 5: return 121;
        case 6: return 125;
        case 7: return 142;
        case 8: return 160;
        case 9: return 179;
        case 10: return 198;
        case 11: return 214;
        case 12: return 226;
        case 13: return 236;
        case 14: return 241;
        case 15: return 254;
        case 16: return 273;
        case 17: return 285;
        case 18: return 298;
        case 19: return 300;
        case 20: return 313;
        case 21: return 333;
        case 22: return 351;
        case 23: return 355;
        case 24: return 372;
        case 25: return 387;
        case 26: return 398;
        default: return -1;
    }
}
__host__ __device__ constexpr int op_of_cell(int col) {
    int r = 0;
    for (int op = 0; op < NOPS; op++) r = off_of(op) <= col ? op : r;
    return r;
}
__host__ __device__ constexpr int ninv(int st) {
    int r = 0;
    for (int k = 0; k < NINV; k++) r += stage_of(op_of_cell(inv_cell(k))) == st ? 1 : 0;
    return r;
}
__host__ __device__ constexpr int inv_col(int st, int j) {
    int r = -1, c = 0;
    for (int k = 0; k < NINV; k++) {
        if (stage_of(op_of_cell(inv_cell(k))) == st) {
            r = c == j ? inv_cell(k) : r;
            c++;
        }
    }
    return r;
}
__host__ __device__ constexpr bool inv_ok() {
    int t = 0;
    for (int st = 0; st < NST; st++) t += ninv(st) > 0 ? ninv(st) : -NINV;
    return t == NINV;
}
static_assert(inv_ok() && stage_of(A11) == NST - 1, "every stage has an inverse; A11 is last");
__host__ __device__ constexpr int inv_slot(int st, int col) {
    int r = -1;
    for (int k = 0; k < ninv(st); k++) r = inv_col(st, k) == col ? k : r;
    return r;
}

// ---- The B.3 forms (FM 1 B3Dense, 2 B3Embed; FM 0 is the T7 record above)
//
// B3Dense: UnpW UnpM UnpV CastIn Sq Tree G1 .. A11; B3Embed: UnpW UnpM UnpV
// CastIn CastInS GAdd Sq Tree G1 .. A11. From G1 on the gadgets are those of
// T7, shifted. CastIn cells: e_G neg mag m0 m1 zN invN, then the CC core.
// Tree cells: l_e l_f l_h r_e r_f r_h, then the sign-0 add.
enum OpB3 { CASTIN = GAIN + 1, CASTINS, GADD, TREE };
constexpr int CI_N = 7 + CC::N, TREE_KIDS = 6;
constexpr u32 CI_FRONT_GATES = 5, CI_FRONT_LEAVES = 3;

template <int FM>
__host__ __device__ constexpr int nops_f() {
    return FM == 0 ? NOPS : FM == 1 ? NOPS + 1 : NOPS + 3;
}
// The op at position k of a record of form FM (NOPS past the end).
template <int FM>
__host__ __device__ constexpr int op_at(int k) {
    if (FM == 0 || k < 3) return k;
    if (k == 3) return CASTIN;
    if (FM == 2) {
        if (k == 4) return CASTINS;
        if (k == 5) return GADD;
        k -= 2;
    }
    return k == 4 ? SQ : k == 5 ? TREE : k - 6 + G1;
}
template <int FM>
__host__ __device__ constexpr int ncells_f() {
    return FM == 0 ? NCELLS : FM == 1 ? NCELLS_B3D : NCELLS_B3E;
}
template <int FM>
__host__ __device__ constexpr int nlooks_f() {
    return FM == 0 ? NLOOKS : FM == 1 ? NLOOKS_B3D : NLOOKS_B3E;
}
template <int FM>
__host__ __device__ constexpr int nbridge_f() {
    return FM == 2 ? NBRIDGE_B3E : NBRIDGE;
}
template <int FM>
__host__ __device__ constexpr int off_f(int op) {
    if (FM == 0) return off_of(op);
    const int e = FM == 2;
    switch (op) {
        case UNPW:
        case UNPM:
        case UNPV: return off_of(op);
        case UNPG: return -1;
        case CASTIN: return 11;
        case CASTINS: return e ? 41 : -1;
        case GADD: return e ? 71 : -1;
        case SQ: return e ? 109 : 41;
        case TREE: return e ? 128 : 60;
        default: return off_of(op) + (e ? 127 : 59);
    }
}
template <int FM>
__host__ __device__ constexpr int lb_f(int op) {
    if (FM == 0) return lb_of(op);
    const int e = FM == 2;
    switch (op) {
        case UNPW:
        case UNPM:
        case UNPV: return lb_of(op);
        case UNPG: return -1;
        case CASTIN: return 9;
        case CASTINS: return e ? 25 : -1;
        case GADD: return e ? 41 : -1;
        case SQ: return e ? 56 : 25;
        case TREE: return e ? 66 : 35;
        default: return lb_of(op) + (e ? 57 : 26);
    }
}
template <int FM>
__host__ __device__ constexpr int gb_f(int op) {
    if (FM == 0) return gb_of(op);
    const int e = FM == 2;
    switch (op) {
        case UNPW:
        case UNPM:
        case UNPV: return gb_of(op);
        case UNPG: return -1;
        case CASTIN: return 11;
        case CASTINS: return e ? 37 : -1;
        case GADD: return e ? 63 : -1;
        case SQ: return e ? 97 : 37;
        case TREE: return e ? 117 : 57;
        default: return gb_of(op) + (e ? 106 : 46);
    }
}
static_assert(off_f<1>(NOPS) == NCELLS_B3D && lb_f<1>(NOPS) == NLOOKS_B3D && gb_f<1>(NOPS) == NGATES_B3D, "dense");
static_assert(off_f<2>(NOPS) == NCELLS_B3E && lb_f<2>(NOPS) == NLOOKS_B3E && gb_f<2>(NOPS) == NGATES_B3E, "embed");
static_assert(off_f<1>(SQ) - off_f<1>(CASTIN) == CI_N && off_f<2>(CASTINS) - off_f<2>(CASTIN) == CI_N &&
                  off_f<2>(GADD) - off_f<2>(CASTINS) == CI_N && off_f<2>(SQ) - off_f<2>(GADD) == 18 + CA::N &&
                  off_f<1>(TREE) - off_f<1>(SQ) == CM::N && off_f<2>(TREE) - off_f<2>(SQ) == CM::N &&
                  off_f<1>(G1) - off_f<1>(TREE) == TREE_KIDS + 10 + CN::N &&
                  off_f<2>(G1) - off_f<2>(TREE) == TREE_KIDS + 10 + CN::N,
              "B.3 cells");
static_assert(lb_f<1>(SQ) - lb_f<1>(CASTIN) == CI_FRONT_LEAVES + core_leaves<CC>() &&
                  lb_f<2>(GADD) - lb_f<2>(CASTINS) == CI_FRONT_LEAVES + core_leaves<CC>() &&
                  lb_f<2>(SQ) - lb_f<2>(GADD) == ADD_S_FRONT_LEAVES + core_leaves<CA>() &&
                  lb_f<1>(TREE) - lb_f<1>(SQ) == core_leaves<CM>() &&
                  lb_f<1>(G1) - lb_f<1>(TREE) == ADD_N_FRONT_LEAVES + core_leaves<CN>() &&
                  lb_f<2>(G1) - lb_f<2>(TREE) == ADD_N_FRONT_LEAVES + core_leaves<CN>(),
              "B.3 leaves");
static_assert(gb_f<1>(SQ) - gb_f<1>(CASTIN) == CI_FRONT_GATES + core_gates<CC>() &&
                  gb_f<2>(GADD) - gb_f<2>(CASTINS) == CI_FRONT_GATES + core_gates<CC>() &&
                  gb_f<2>(SQ) - gb_f<2>(GADD) == ADD_S_FRONT_GATES + core_gates<CA>() &&
                  gb_f<1>(TREE) - gb_f<1>(SQ) == core_gates<CM>() + 1 &&
                  gb_f<1>(G1) - gb_f<1>(TREE) == ADD_N_FRONT_GATES + core_gates<CN>() &&
                  gb_f<2>(G1) - gb_f<2>(TREE) == ADD_N_FRONT_GATES + core_gates<CN>(),
              "B.3 gates");

// B.3 pack stages: 0 the unpacks and CastIn; on the embedding 1 CastInS and
// 2 GAdd; then SQ; the heap kernels (ST_TREE); then G1 to A11, 1 per stage.
constexpr int ST_TREE = 64;
template <int FM>
__host__ __device__ constexpr int st_sq() {
    return FM == 2 ? 3 : 1;
}
template <int FM>
__host__ __device__ constexpr int stage_f(int op) {
    if (FM == 0) return stage_of(op);
    if (op <= UNPV || op == CASTIN) return 0;
    if (op == CASTINS) return 1;
    if (op == GADD) return 2;
    if (op == SQ) return st_sq<FM>();
    if (op == TREE) return ST_TREE;
    return op - G1 + st_sq<FM>() + 1;
}
template <int FM>
__host__ __device__ constexpr int nst_f() {
    return stage_f<FM>(A11) + 1;
}

// The inverse cells of a form: T7's 27 (FM 0); B.3 adds 2 per cast-in, 3 of
// GAdd and 2 of Tree, and drops none (SQ keeps its 1).
template <int FM>
__host__ __device__ constexpr int ninv_all() {
    return FM == 0 ? NINV : FM == 1 ? NINV + 4 : NINV + 9;
}
template <int FM>
__host__ __device__ constexpr int inv_cell_f(int k) {
    if (FM == 0) return inv_cell(k);
    if (k == 0) return off_f<FM>(CASTIN) + 6;
    if (k == 1) return off_f<FM>(CASTIN) + 7 + CC::INVR;
    if (FM == 2) {
        if (k == 2) return off_f<FM>(CASTINS) + 6;
        if (k == 3) return off_f<FM>(CASTINS) + 7 + CC::INVR;
        if (k == 4) return off_f<FM>(GADD) + 11;
        if (k == 5) return off_f<FM>(GADD) + 15;
        if (k == 6) return off_f<FM>(GADD) + 18 + CA::INVR;
        k -= 5;
    }
    if (k == 2) return off_f<FM>(SQ) + CM::INVR;
    if (k == 3) return off_f<FM>(TREE) + TREE_KIDS + 9;
    if (k == 4) return off_f<FM>(TREE) + TREE_KIDS + 10 + CN::INVR;
    return k - 4 < NINV ? inv_cell(k - 4) + off_f<FM>(G1) - off_of(G1) : -1;
}
template <int FM>
__host__ __device__ constexpr int op_of_cell_f(int col) {
    int r = 0;
    for (int k = 0; k < nops_f<FM>(); k++) r = off_f<FM>(op_at<FM>(k)) <= col ? op_at<FM>(k) : r;
    return r;
}
template <int FM>
__host__ __device__ constexpr int ninv_f(int st) {
    int r = 0;
    for (int k = 0; k < ninv_all<FM>(); k++) r += stage_f<FM>(op_of_cell_f<FM>(inv_cell_f<FM>(k))) == st ? 1 : 0;
    return r;
}
template <int FM>
__host__ __device__ constexpr int inv_col_f(int st, int j) {
    int r = -1, c = 0;
    for (int k = 0; k < ninv_all<FM>(); k++) {
        if (stage_f<FM>(op_of_cell_f<FM>(inv_cell_f<FM>(k))) == st) {
            r = c == j ? inv_cell_f<FM>(k) : r;
            c++;
        }
    }
    return r;
}
template <int FM>
__host__ __device__ constexpr int inv_slot_f(int st, int col) {
    int r = -1;
    for (int k = 0; k < ninv_f<FM>(st); k++) r = inv_col_f<FM>(st, k) == col ? k : r;
    return r;
}
template <int FM>
__host__ __device__ constexpr bool inv_ok_f() {
    int t = ninv_f<FM>(ST_TREE) > 0 ? ninv_f<FM>(ST_TREE) : -1000;
    for (int st = 0; st < nst_f<FM>(); st++) t += ninv_f<FM>(st) > 0 ? ninv_f<FM>(st) : -1000;
    return t == ninv_all<FM>();
}
static_assert(inv_ok_f<1>() && inv_ok_f<2>() && ninv_f<1>(ST_TREE) == 2 && ninv_f<2>(2) == 3, "B.3 inverses");
static_assert(nst_f<1>() == NST + 1 && nst_f<2>() == NST + 3, "B.3 stages");
static_assert(off_f<1>(A11) + C8::N + 8 == NCELLS_B3D && off_f<2>(A11) + C8::N + 8 == NCELLS_B3E, "B.3 scratch");

template <bool B, class T, class F>
struct Cond {
    using type = T;
};
template <class T, class F>
struct Cond<false, T, F> {
    using type = F;
};

}  // namespace tv_opt_lean

// One by-value argument block for every library kernel. Secret pointers come
// first (taint signature ptr=0x210..0x258 on sm_90).
struct TvOptLeanArgs {
    const uint32_t* w;
    const uint32_t* m;
    const uint32_t* v;
    const uint32_t* g;
    const unsigned char* dmask;
    const uint32_t* c;
    const int* tiles;
    uint64_t* cols;
    uint64_t* bridge;
    uint32_t* leaves;
    unsigned long long* cnt;
    uint32_t* or_bad;
    uint32_t* row_first;
    uint32_t* row_flags;
    uint64_t stride, bstride, lstride;
    long long n;
    uint32_t tile_shift;
    uint32_t hw[8];             // wdfac b1 omb1 b2 omb2 bc2s eps negstep
    uint64_t gain_lo, gain_hi;  // public gain rows; gain_hi = 0 is off
    // B.3 only (secret pointers at 0x2D8..0x2F8): the N word and e_G of the
    // g leg (dU on the embedding), the scatter leg (embedding only) and the
    // node buffer of 4 n words: heap [0, 2n), the g word at 2n, CastInS at 3n.
    const uint64_t* gn;
    const int* geg;
    const uint64_t* gns;
    const int* gegs;
    uint32_t* node;
    uint32_t hlev, hnlev;  // public: top heap level and level count of a launch
};
static_assert(offsetof(TvOptLeanArgs, leaves) == 72 && offsetof(TvOptLeanArgs, cnt) == 80, "taint offsets");
static_assert(offsetof(TvOptLeanArgs, gn) == 200 && offsetof(TvOptLeanArgs, node) == 232, "B.3 taint offsets");

namespace tv_opt_lean {

typedef TvOptLeanArgs Args;

// ---- Pack (integer semantics of pack_inner)

// Inverse inputs wait in their own cells until the per-stage flush. Cells are
// canonical here; tv_ol_mont_k converts them in place when asked.
template <int ST, int FM_ = 0>
struct PackCtx {
    static constexpr int FM = FM_;
    u64* cols;
    u64 stride;
    u64 i;

    template <int COL>
    DV void put(u64 v) {
        static_assert(COL >= 0 && COL < ncells_f<FM>(), "column");
        cols[(u64)COL * stride + i] = v;
    }
    template <int COL>
    DV void inv(u64 v) {
        static_assert(inv_slot_f<FM>(ST, COL) >= 0, "an inverse cell of this stage");
        cols[(u64)COL * stride + i] = v;
    }
    template <int K>
    DV u64 held() const {
        return cols[(u64)inv_col_f<FM>(ST, K) * stride + i];
    }
    template <int K>
    DV void fwd(u64& acc, u64 (&pre)[ninv_f<FM>(ST)]) {
        if constexpr (K < ninv_f<FM>(ST)) {
            const u64 v = held<K>();
            acc = fm(acc, sel(nz(v), v, 1));
            pre[K] = acc;
            fwd<K + 1>(acc, pre);
        }
    }
    template <int K>
    DV void bwd(u64& t, const u64 (&pre)[ninv_f<FM>(ST)]) {
        if constexpr (K >= 0) {
            const u64 v = held<K>(), z = nz(v);
            u64 ik = t;
            if constexpr (K > 0) ik = fm(t, pre[K - 1]);
            t = fm(t, sel(z, v, 1));
            put<inv_col_f<FM>(ST, K)>(sel(z, ik, 0));
            bwd<K - 1>(t, pre);
        }
    }
    DV void flush() {
        u64 pre[ninv_f<FM>(ST)];
        u64 acc = 1;
        fwd<0>(acc, pre);
        u64 t = finv(acc);
        bwd<ninv_f<FM>(ST) - 1>(t, pre);
    }
};
static_assert(ninv_f<0>(0) == ninv(0) && inv_col_f<0>(NST - 1, 0) == inv_col(NST - 1, 0), "T7 inverse tables");

struct CoreW {
    i64 e;
    u64 f, h, q;
    i64 dpos;
};

// core_pack: D = max(L - mw, 1 - eraw), the left shift (add cores), the clamp
// above dmax, then RNE with the renormalizing carry.
template <class C, int B, bool EM, class X>
DV CoreW core_pack(X& x, u64 n, i64 eraw, u64 ex, u64 zx, u64& wit, u64& ovf) {
    constexpr u64 HALF = 1ull << (C::MW - 1);
    i64 er = eraw;
    if constexpr (C::EU) er = (i64)sel(zx, 1, (u64)eraw);
    if constexpr (C::R3) {
        wit |= nz(n >> 62);
    } else {
        wit |= nz(n >> 53);
    }
    const i64 d = imax((i64)bitlen(n) - C::MW, 1 - er);
    u64 zc = 0;
    if constexpr (C::ZESC) zc = eqz(n);
    const u64 dneg = slt(d, 0);
    const u64 lc = (1ull ^ zc) & dneg;
    const u64 cc = (1ull ^ zc) & (1ull ^ dneg) & slt(C::DMAX, d);
    if constexpr (C::LS) {
        wit |= lc & slt(d, -24);
    } else {
        wit |= lc;
    }
    if constexpr (!C::CL) wit |= cc;
    i64 dpos = (i64)sel(cc, (u64)C::DMAX, (u64)d);
    dpos = (i64)sel(lc, 0, (u64)dpos);
    dpos = (i64)sel(zc, (u64)imax(1 - er, 0), (u64)dpos);
    const i64 lsh = (i64)sel(lc, 0ull - (u64)d, 0);
    wit |= slt(C::DMAX, dpos);
    const u32 dp = (u32)dpos & 63u, s1 = (dp - 1u) & 63u;
    const u64 nsh = sh(n, lsh);
    const u64 q = nsh >> dp;
    const u64 rem = nsh & ((1ull << dp) - 1ull);
    const u64 g = (rem >> s1) & 1ull;
    const u64 low = (1ull << s1) - 1ull;
    const u64 rlo = rem & low;
    const u64 sr = nz(rlo), s = sr | ex, lsb = q & 1ull;
    const u64 out = q + (g & (s | lsb));
    const u64 carry = eq(out, 1ull << C::MW);
    const u64 mm = out - (HALF & msk(carry));
    const u64 h = mm >> (C::MW - 1);
    wit |= nz(q >> C::MW) | nz(h >> 1);
    const i64 e = (i64)h * (er + dpos - lsh + (i64)carry);
    if constexpr (C::ELOOK) ovf |= slt(254, e);
    if constexpr (EM) {
        const u64 hq = q >> (C::MW - 1);
        const u64 nzd = nz((u64)dpos);
        const u64 hfm1 = low & msk(nzd);
        x.template put<B + C::DPOS>(fi(dpos));
        x.template put<B + C::HFM1>(hfm1);
        x.template put<B + C::NZ>(nzd);
        if constexpr (C::QC) x.template put<B + C::QCAP>(sh(1, imax(imin(62 - dpos, 24), 0)));
        if constexpr (C::LS) {
            x.template put<B + C::LSH>((u64)lsh);
            x.template put<B + C::PL>(sh(1, lsh));
            if constexpr (!C::NLOX) x.template put<B + C::NLO>(n & M24);
        }
        if constexpr (C::EU) x.template put<B + C::EUC>(fi(er));
        x.template put<B + C::LSB>(lsb);
        x.template put<B + C::Q1>((q - lsb - hq * HALF) >> 1);
        x.template put<B + C::HQ>(hq);
        x.template put<B + C::G>(g);
        if constexpr (C::R3) {
            x.template put<B + C::R0>(rlo & M24);
            x.template put<B + C::R1>((rlo >> 24) & M24);
            x.template put<B + C::R2C>(rlo >> 48);
            x.template put<B + C::S0>((hfm1 - rlo) & M24);
            x.template put<B + C::S1>(((hfm1 - rlo) >> 24) & M24);
        } else if constexpr (C::R2) {
            x.template put<B + C::R0>(rlo & M24);
            x.template put<B + C::R1>(rlo >> 24);
            x.template put<B + C::S0>((hfm1 - rlo) & M24);
        } else {
            x.template put<B + C::R0>(rlo);
        }
        x.template put<B + C::SR>(sr);
        x.template inv<B + C::INVR>(rlo);
        if constexpr (C::EX) x.template put<B + C::S>(s);
        x.template put<B + C::TSL>(s & lsb);
        if constexpr (C::CL) x.template put<B + C::CLC>(cc);
        x.template put<B + C::CARRY>(carry);
        x.template put<B + C::E>(fi(e));
        x.template put<B + C::F>(mm & (HALF - 1));
        x.template put<B + C::H>(h);
    }
    return CoreW{e, mm & (HALF - 1), h, q, dpos};
}

struct C2W {
    i64 e;
    u64 f;
};

// c2_pack: the fixed-shift core D = 2 of sqrt and dd.
template <int B, bool EM, class X>
DV C2W c2_pack(X& x, u64 qop, u64 ex, u64 zx, i64 eraw, u64& wit, u64& ovf) {
    const u64 qc = qop >> 2, g = (qop >> 1) & 1ull, rb = qop & 1ull;
    const u64 s = rb | ex, lsb = qc & 1ull;
    const u64 out = qc + (g & (s | lsb));
    const u64 carry = eq(out, 1ull << 24);
    const u64 mm = out - (carry << 23);
    const u64 h = mm >> 23;
    const u64 hq = 1ull ^ zx;
    wit |= nz(h ^ hq) | nz((qc >> 23) ^ hq) | nz(qc >> 24);
    const u64 f = mm & 0x7FFFFFull;
    const i64 e = (i64)h * (eraw + 2 + (i64)carry);
    ovf |= slt(254, e);
    wit |= slt(e, 0);
    if constexpr (EM) {
        x.template put<B + 0>(lsb);
        x.template put<B + 1>((qc - lsb - (hq << 23)) >> 1);
        x.template put<B + 2>(g);
        x.template put<B + 3>(rb);
        x.template put<B + 4>(s);
        x.template put<B + 5>(s & lsb);
        x.template put<B + 6>(carry);
        x.template put<B + 7>(fi(e));
        x.template put<B + 8>(f);
    }
    return C2W{e, f};
}

template <int OP, bool SG, int ST, class X>
DV void p_unp(X& x, u32 w) {
    if constexpr (stage_f<X::FM>(OP) == ST) {
        constexpr int B = off_f<X::FM>(OP);
        if constexpr (SG) x.template put<B>(w_s(w));
        x.template put<B + SG>(w_e(w));
        x.template put<B + SG + 1>(w_f(w));
        x.template put<B + SG + 2>(w_h(w));
    }
}

// Each op counts its flags only in the stage that emits it.
template <bool EM>
DV void merge(u64& wit_out, u64& ovf_out, u64 wit, u64 ovf) {
    if constexpr (EM) {
        wit_out |= wit;
        ovf_out |= ovf;
    }
}

// An op after stage ST is not run in it (the barrier keeps dead code alive).
template <int OP, int ST, class X>
DV u32 p_mul(X& x, u32 a, u32 b, u64& wit_out, u64& ovf_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return 0;
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    u64 wit = 0, ovf = 0;
    const CoreW c =
        core_pack<CM, off_f<X::FM>(OP), EM>(x, w_m(a) * w_m(b), w_ee(a) + w_ee(b) - 150, 0, 0, wit, ovf);
    merge<EM>(wit_out, ovf_out, wit, ovf);
    return word(w_s(a) ^ w_s(b), c.e, c.f);
}

// KOFF: the cells of the add start KOFF after the op (the Tree kid copies).
template <int OP, bool SG, int ST, int KOFF = 0, class X>
DV u32 p_add(X& x, u32 xa, u32 ya, u64& wit_out, u64& ovf_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return 0;
    constexpr int B = off_f<X::FM>(OP) + KOFF;
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    constexpr int NF = SG ? 18 : 10;
    u64 wit = 0, ovf = 0;
    if constexpr (!SG) wit |= (w_s(xa) & nz(w_m(xa))) | (w_s(ya) & nz(w_m(ya)));
    const u64 kx = w_key(xa), ky = w_key(ya);
    const u64 w = lt(kx, ky);
    const u32 a = (u32)sel(w, ya, xa), b = (u32)sel(w, xa, ya);
    const u64 dl = sel(w, ky - kx - 1ull, kx - ky);
    const i64 ea = w_ee(a);
    const u64 ma = w_m(a), mb = w_m(b);
    const i64 d = ea - w_ee(b);
    wit |= slt(d, 0);
    const u64 big = slt(27, d);
    const i64 dc = (i64)sel(big, 27, (u64)d);
    const u64 nzb = nz(mb);
    const u64 mbp = sel(big, nzb, mb);
    u64 sub = 0;
    if constexpr (SG) sub = w_s(xa) ^ w_s(ya);
    const u64 xs = sh(ma, dc);
    wit |= sub & lt(xs, mbp);
    const u64 n = sel(sub, xs - mbp, xs + mbp);
    const u64 zn = eqz(n);
    const u64 tzs = zn & sub;
    u64 s = 0;
    if constexpr (SG) s = w_s(a) & (1ull ^ tzs);
    if constexpr (EM) {
        x.template put<B + 0>(w);
        x.template put<B + 1>(dl & M24);
        x.template put<B + 2>(dl >> 24);
        if constexpr (SG) {
            x.template put<B + 3>(w_s(a));
            x.template put<B + 4>((u64)ea);
            x.template put<B + 5>(ma);
            x.template put<B + 6>(sub);
            x.template put<B + 7>(big);
            x.template put<B + 8>((u64)dc);
            x.template put<B + 9>(sh(1, dc));
            x.template put<B + 10>(nzb);
            x.template inv<B + 11>(mb);
            x.template put<B + 12>(mbp);
            x.template put<B + 13>(n);
            x.template put<B + 14>(zn);
            x.template inv<B + 15>(n);
            x.template put<B + 16>(tzs);
            x.template put<B + 17>(s);
        } else {
            x.template put<B + 3>((u64)ea);
            x.template put<B + 4>(ma);
            x.template put<B + 5>(big);
            x.template put<B + 6>((u64)dc);
            x.template put<B + 7>(sh(1, dc));
            x.template put<B + 8>(nzb);
            x.template inv<B + 9>(mb);
        }
    }
    using C = typename Cond<SG, CA, CN>::type;
    const CoreW c = core_pack<C, B + NF, EM>(x, n, ea - dc, 0, zn, wit, ovf);
    merge<EM>(wit_out, ovf_out, wit, ovf);
    return word(s, c.e, c.f);
}

template <int OP, int ST, class X>
DV u32 p_sqrt(X& x, u32 xa, u64& wit_out, u64& ovf_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return 0;
    constexpr int B = off_f<X::FM>(OP);
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    u64 wit = w_s(xa), ovf = 0;
    const u64 mx = w_m(xa);
    const i64 ex = w_ee(xa);
    const u64 zx = eqz(mx);
    const i64 bx = (i64)bitlen(mx);
    const i64 par = (ex + bx + 1) & 1;
    const i64 k = (i64)sel(zx, (u64)(ex & 1), (u64)(51 - bx + par));
    u64 rem;
    const u64 qop = isqrt52(sh(mx, k), rem);
    const u64 exr = nz(rem);
    const C2W c = c2_pack<B + 10, EM>(x, qop, exr, zx, ((ex - k) >> 1) + 75, wit, ovf);
    if constexpr (EM) {
        x.template put<B + 0>((u64)k);
        x.template put<B + 1>(sh(1, k));
        x.template put<B + 2>(sh(1, imin(53 - k, 24)));
        x.template put<B + 3>(zx);
        x.template inv<B + 4>(mx);
        x.template put<B + 5>(rem & M24);
        x.template put<B + 6>(rem >> 24);
        x.template put<B + 7>((2ull * qop - rem) & M24);
        x.template put<B + 8>(exr);
        x.template inv<B + 9>(rem);
    }
    merge<EM>(wit_out, ovf_out, wit, ovf);
    return word(0, c.e, c.f);
}

template <int OP, int ST, class X>
DV u32 p_divk(X& x, u32 xa, u32 ya, u64& wit_out, u64& ovf_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return 0;
    constexpr int B = off_f<X::FM>(OP);
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    const u64 mx = w_m(xa), my = w_m(ya);
    const u64 zx = eqz(mx);
    u64 wit = (1ull ^ zx) & eqz(mx >> 23), ovf = 0;
    const u64 dsel = (1ull ^ zx) & lt(mx, my);
    u64 rem;
    const u64 qop = ldiv26(mx << (25u + (u32)dsel), my, rem);
    const u64 exr = nz(rem);
    const C2W c = c2_pack<B + 4, EM>(x, qop, exr, zx, w_ee(xa) - w_ee(ya) - 25 - (i64)dsel + 150, wit, ovf);
    if constexpr (EM) {
        x.template put<B + 0>(dsel);
        x.template put<B + 1>(rem);
        x.template put<B + 2>(exr);
        x.template inv<B + 3>(rem);
    }
    merge<EM>(wit_out, ovf_out, wit, ovf);
    return word(0, c.e, c.f);
}

template <int OP, int ST, class X>
DV u32 p_divs(X& x, u32 xa, u32 ya, u64& wit_out, u64& ovf_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return 0;
    constexpr int B = off_f<X::FM>(OP);
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    const u64 mx = w_m(xa), my = w_m(ya);
    u64 wit = eqz(my), ovf = 0;
    const u64 zx = eqz(mx);
    const i64 d0 = 25 + (i64)bitlen(my) - (i64)bitlen(mx);
    const u64 up = lt(sh(mx, d0), my << 25);
    const i64 d = (i64)sel(zx, 25, (u64)(d0 + (i64)up));
    wit |= slt(d, 2) | slt(49, d);
    u64 rem;
    const u64 qop = ldiv26(sh(mx, d), my, rem);
    wit |= (1ull ^ zx) & (lt(qop, 1ull << 25) | (1ull ^ lt(qop, 1ull << 26)));
    const u64 exr = nz(rem);
    const CoreW c = core_pack<CD, B + 10, EM>(x, qop, w_ee(xa) - w_ee(ya) - d + 150, exr, zx, wit, ovf);
    if constexpr (EM) {
        x.template put<B + 0>((u64)d);
        x.template put<B + 1>(sh(1, d));
        x.template put<B + 2>(sh(1, imin(51 - d, 24)));
        x.template put<B + 3>(qop & M24);
        x.template put<B + 4>((qop >> 24) - 2ull * (1ull ^ zx));
        x.template put<B + 5>(rem);
        x.template put<B + 6>(exr);
        x.template inv<B + 7>(rem);
        x.template put<B + 8>(zx);
        x.template inv<B + 9>(mx);
    }
    merge<EM>(wit_out, ovf_out, wit, ovf);
    return word(w_s(xa) ^ w_s(ya), c.e, c.f);
}

// A11 of the input w at scale 2^s_T: the E4M3 core, then the tail.
template <int OP, int ST, class X>
DV void p_cast8(X& x, u32 w, i64 st, u64& wit_out, u64& ovf_out, u64& code_out, u64& field_out) {
    if constexpr (stage_f<X::FM>(OP) > ST) return;
    constexpr int B = off_f<X::FM>(OP);
    constexpr bool EM = stage_f<X::FM>(OP) == ST;
    u64 wit = 0, ovf = 0;
    const u64 mw = w_m(w);
    const i64 eraw = w_ee(w) + st - 140;
    const CoreW c = core_pack<C8, B, EM>(x, mw, eraw, 0, 0, wit, ovf);
    const u64 sat = 1ull ^ slt(16 * (eraw + c.dpos) + (i64)c.q, 254);
    const u64 e8 = sel(sat, 15, (u64)(u32)c.e), m8 = sel(sat, 6, c.f);
    const u64 nzw = nz(mw);
    const u32 code = (u32)(((w_s(w) & nzw) << 7) | (e8 << 3) | m8);
    const u64 s8 = (code >> 7) & 1u, e8x = (code >> 3) & 15u, m8x = code & 7u;
    const u64 mag = m8x + 8ull * c.h;
    const u64 sm8 = sel(s8, fs(0, mag), mag);
    const u64 pe = pow2_m135((u32)((i64)e8x + 1 - (i64)c.h - 10 - st + 135));
    if constexpr (EM) {
        x.template put<B + 16>(sat);
        x.template put<B + 17>(e8x);
        x.template put<B + 18>(m8x);
        x.template put<B + 19>(nzw);
        x.template inv<B + 20>(mw);
        x.template put<B + 21>(s8);
        x.template put<B + 22>(sm8);
        x.template put<B + 23>(pe);
    }
    merge<EM>(wit_out, ovf_out, wit, ovf);
    code_out = code;
    field_out = fm(sm8, pe);
}

// CastIn of the field word nf = N at 2^eg; +0 for N = 0. Refusals: e_G off
// [-512, 512] (domain), N >= p or |N| >= 2^62 (cast); refused rows pack with
// e_G 0 and mag 0. Runs only in its own stage.
template <int OP, int ST, class X>
DV u32 p_castin(X& x, u64 nf, i64 eg, u64& wit_out, u64& ovf_out, u64& fl_out) {
    static_assert(stage_f<X::FM>(OP) == ST, "the cast-in stage");
    constexpr int B = off_f<X::FM>(OP);
    const u64 egb = slt(eg, CI_EG_MIN) | slt(CI_EG_MAX, eg);
    const i64 e = (i64)sel(egb, 0, (u64)eg);
    const u64 pn = P - nf;
    const u64 lo = lt(nf, CI_LIM), hi = (1ull ^ lo) & lt(nf, P) & lt(pn, CI_LIM);
    const u64 mag = sel(lo, nf, sel(hi, pn, 0));
    const u64 zn = eqz(mag);
    u64 wit = 0, ovf = 0;
    const CoreW c = core_pack<CC, B + 7, true>(x, mag, e + 150 + CI_ZOFF * (i64)zn, 0, 0, wit, ovf);
    x.template put<B + 0>(fi(e));
    x.template put<B + 1>(hi);
    x.template put<B + 2>(mag);
    x.template put<B + 3>(mag & M24);
    x.template put<B + 4>((mag >> 24) & M24);
    x.template put<B + 5>(zn);
    x.template inv<B + 6>(mag);
    fl_out |= egb * OR_DOMAIN | ((1ull ^ lo) & (1ull ^ hi)) * OR_CAST;
    wit_out |= wit;
    ovf_out |= ovf;
    return word(hi, c.e, c.f);
}

// A10 heap node of the child words l and r: copies, then the sign-0 add. A
// NaN or Inf child sets nan; a negative child is a witness refusal.
template <int ST, class X>
DV u32 p_tree(X& x, u32 l, u32 r, u64& wit_out, u64& ovf_out, u64& nan_out) {
    static_assert(stage_f<X::FM>(TREE) == ST, "the heap stage");
    constexpr int B = off_f<X::FM>(TREE);
    nan_out |= eq(w_e(l), 255) | eq(w_e(r), 255);
    wit_out |= w_s(l) | w_s(r);
    x.template put<B + 0>(w_e(l));
    x.template put<B + 1>(w_f(l));
    x.template put<B + 2>(w_h(l));
    x.template put<B + 3>(w_e(r));
    x.template put<B + 4>(w_f(r));
    x.template put<B + 5>(w_h(r));
    return p_add<TREE, false, ST, TREE_KIDS>(x, l, r, wit_out, ovf_out);
}

DV unsigned long long warp_sum(u32 v) { return (unsigned long long)__reduce_add_sync(0xFFFFFFFFu, v); }

// Earlier stages OR their row flags into an A11 cell the last stage writes.
constexpr int SCR = off_of(A11) + 23;
constexpr int LAST = NST - 1;
static_assert(stage_of(A11) == LAST && SCR + 1 == NCELLS, "scratch cell");

DV void bput(const Args& a, int k, u64 i, u64 v) { a.bridge[(u64)k * a.bstride + i] = v; }

// 1 on the public gain rows [gain_lo, gain_hi) of chunk 16.
DV u64 in_gain(const Args& a, u64 i) { return lt(i, a.gain_hi) & (1ull ^ lt(i, a.gain_lo)); }

template <int ST>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_pack_k(const __grid_constant__ Args a) {
    const long long n = a.n;
    const u32 c = a.c[0];
    u32 bad_local = 0, or_local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < n; i += (long long)gridDim.x * TPB) {
        const u64 ii = (u64)i;
        PackCtx<ST> x{a.cols, a.stride, ii};
        u64* const scr = a.cols + (u64)SCR * a.stride + ii;
        const u32 w = a.w[ii], m = a.m[ii], v = a.v[ii], g = a.g[ii];
        const u64 db = a.dmask != nullptr ? (u64)a.dmask[ii] : 1ull;
        i64 st = 0;
        u64 st_bad = 0;
        if constexpr (ST == LAST) {
            const i64 st_raw = (i64)a.tiles[ii >> a.tile_shift];
            st_bad = slt(st_raw, -9) | slt(126, st_raw);
            st = (i64)sel(st_bad, 0, (u64)st_raw);
        }
        u32 fac = ONE_BITS;
        if constexpr (ST >= stage_of(W1)) fac = (u32)sel(db & 1ull, a.hw[0], ONE_BITS);
        u64 wit = 0, ovf = 0, fl_prev = 0;
        if constexpr (ST > 0) fl_prev = *scr;
        p_unp<UNPW, true, ST>(x, w);
        p_unp<UNPM, true, ST>(x, m);
        p_unp<UNPV, false, ST>(x, v);
        p_unp<UNPG, true, ST>(x, g);
        const u32 sq = p_mul<SQ, ST>(x, g, g, wit, ovf);
        const u32 g1 = p_mul<G1, ST>(x, g, c, wit, ovf);
        const u32 w1 = p_mul<W1, ST>(x, fac, w, wit, ovf);
        const u32 t1 = p_mul<T1, ST>(x, a.hw[1], m, wit, ovf);
        const u32 t2 = p_mul<T2, ST>(x, a.hw[2], g1, wit, ovf);
        const u32 m1 = p_add<M1, true, ST>(x, t1, t2, wit, ovf);
        const u32 gg = p_mul<GG, ST>(x, g1, g1, wit, ovf);
        const u32 t3 = p_mul<T3, ST>(x, a.hw[3], v, wit, ovf);
        const u32 t4 = p_mul<T4, ST>(x, a.hw[4], gg, wit, ovf);
        const u32 v1 = p_add<V1, false, ST>(x, t3, t4, wit, ovf);
        const u32 sv = p_sqrt<SV, ST>(x, v1, wit, ovf);
        const u32 dd = p_divk<DD, ST>(x, sv, a.hw[5], wit, ovf);
        const u32 den = p_add<DEN, false, ST>(x, dd, a.hw[6], wit, ovf);
        const u32 u = p_divs<U, ST>(x, m1, den, wit, ovf);
        const u32 t5 = p_mul<T5, ST>(x, a.hw[7], u, wit, ovf);
        const u32 w2 = p_add<W2, true, ST>(x, w1, t5, wit, ovf);
        u64 code = 0, field = 0;
        p_cast8<A11, ST>(x, w, st, wit, ovf, code, field);
        x.flush();
        if (a.bridge != nullptr) {
            if constexpr (stage_of(UNPW) == ST) {
                bput(a, BR_W, ii, w);
                bput(a, BR_M, ii, m);
                bput(a, BR_V, ii, v);
                bput(a, BR_G, ii, g);
            }
            if constexpr (stage_of(SQ) == ST) bput(a, BR_GSQ, ii, sq);
            if constexpr (stage_of(M1) == ST) bput(a, BR_MN, ii, m1);
            if constexpr (stage_of(V1) == ST) bput(a, BR_VN, ii, v1);
            if constexpr (stage_of(W2) == ST) bput(a, BR_WN, ii, w2);
            if constexpr (stage_of(A11) == ST) {
                bput(a, BR_CODE, ii, code);
                bput(a, BR_FIELD, ii, field);
            }
        }
        if constexpr (ST < LAST) {
            *scr = fl_prev | ovf * OR_OVERFLOW | wit * OR_WITNESS;
        } else {
            const u64 dom = st_bad | nz(db >> 1) | (u64)(c >> 31) | eqz(w_e(c)) | lt(ONE_BITS, c) | w_s(v);
            const u64 nan = eq(w_e(w), 255) | eq(w_e(m), 255) | eq(w_e(v), 255) | eq(w_e(g), 255);
            const u64 fl = fl_prev | dom * OR_DOMAIN | nan * OR_NANINF | ovf * OR_OVERFLOW | wit * OR_WITNESS;
            bad_local += (u32)nz(fl);
            or_local |= (u32)fl;
        }
    }
    if constexpr (ST == LAST) {
        const unsigned long long tot = warp_sum(bad_local);
        const u32 orr = __reduce_or_sync(0xFFFFFFFFu, or_local);
        if ((threadIdx.x & 31u) == 0) {
            atomicAdd(a.cnt, tot);
            if (a.or_bad != nullptr) atomicOr(a.or_bad, orr);
        }
    }
}

// In place x -> x 2^64 mod p over one column per blockIdx.y (cells, then the
// bridge columns when the bridge is set).
__global__ void __launch_bounds__(TPB) tv_ol_mont_k(const __grid_constant__ Args a) {
    const u64 col = blockIdx.y;
    u64* const base = col < (u64)NCELLS ? a.cols + col * a.stride : a.bridge + (col - NCELLS) * a.bstride;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        base[i] = fm(base[i], R64);
    }
}

// Chunk-16 gain cells from the UnpW cells s e f h of every row: gsm = (1 - 2 s)
// (f + 2^23 h), gpe = 2^(E - 150) with E = e + 1 - h; MR14 = gsm gpe on the
// gain rows. Adds 1 per row with a non-canonical or out-of-range UnpW cell,
// E off [1, 254] or a decayed gain row.
template <bool MONT>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_gain_k(const __grid_constant__ Args a) {
    u32 local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        const u64 ii = (u64)i;
        u64 r[4], bad = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const u64 v = a.cols[(u64)k * a.stride + ii];
            bad |= 1ull ^ lt(v, P);
            r[k] = MONT ? fm(v, RINV) : v;
        }
        const u64 s = r[0], e = r[1], f = r[2], h = r[3];
        bad |= nz(s >> 1) | nz(e >> 8) | nz(f >> 23) | nz(h >> 1);
        const u64 ek = e + 1ull - h;
        bad |= eqz(ek) | lt(254, ek);
        const u64 db = a.dmask != nullptr ? (u64)a.dmask[ii] : 1ull;
        const u64 g = in_gain(a, ii);
        bad |= g & db & 1ull;
        const u64 sm = fm(fs(1, fa(s, s)), fa(f, fm(h, 1ull << 23)));
        const u64 pe = pow2_m150((u32)(ek & 255ull));
        const u64 gf = fm(sm, pe);
        u64* const field = a.bridge + (u64)BR_FIELD * a.bstride + ii;
        const u64 old = *field;
        a.cols[(u64)GSM * a.stride + ii] = MONT ? fm(sm, R64) : sm;
        a.cols[(u64)GPE * a.stride + ii] = MONT ? fm(pe, R64) : pe;
        *field = sel(g, MONT ? fm(gf, R64) : gf, old);
        local += (u32)bad;
    }
    const unsigned long long tot = warp_sum(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.cnt, tot);
}

// ---- Check: gates and lookup leaves over GF(p) (ev_* of opt_lean_ref.rs)

struct Fv {
    u64 s, e, f, h;
};
DV u64 fv_m(const Fv& x) { return fa(x.f, fm(x.h, 1ull << 23)); }
DV u64 fv_ee(const Fv& x) { return fs(fa(x.e, 1), x.h); }
DV u64 fv_key(const Fv& x) { return fa(fm(x.e, 1ull << 23), x.f); }
DV u64 fv_word(const Fv& x) { return fa(fm(x.s, 1ull << 31), fv_key(x)); }
DV Fv fv_pub(u32 w) { return Fv{w_s(w), w_e(w), w_f(w), w_h(w)}; }

struct Kv {
    u64 k, v0, v1, v2;
};

// Gate values and leaf keys are lambdas, run only in the kernel mode that
// uses them (gates: GATES; leaves: the lookup kernels).
template <bool GATES, bool MONT, int PT, int FM_ = 0>
struct Chk {
    static constexpr int PART = PT;
    static constexpr int FM = FM_;
    const u64* cols;
    u64 stride;
    u64 i;
    u32* leaves;
    u64 lstride;
    u32 gi, li;
    u32 nbad;   // failing gates (GATES) or failing leaves, and the atom domain
    u32 first;  // first failing gate index
    u32 flags;
    mutable u32 ncan;  // non-canonical words read (lookup kernels)

    // Gate kernels leave the canonical form to tv_ol_shape_k.
    DV u64 word(u64 r) const {
        if constexpr (!GATES) ncan += (u32)(1ull ^ lt(r, P));
        return MONT ? fm(r, RINV) : r;
    }
    template <int COL>
    DV u64 cell() const {
        return word(cols[(u64)COL * stride + i]);
    }
    // A cell of this op's gadget.
    template <int COL>
    DV u64 own() const {
        return cell<COL>();
    }
    DV u64 bridge(const Args& a, int k) const { return word(a.bridge[(u64)k * a.bstride + i]); }
    template <class F>
    DV void gate(F&& v) {
        if constexpr (GATES) {
            const u64 f = nz(v());
            nbad += (u32)f;
            flags |= (u32)f * RF_GATE;
            first = (u32)sel(f & eq(first, NONE), gi, first);
        }
        gi++;
    }
    DV void leaf(u64 member, u64 val) {
        leaves[(u64)li * lstride + i] = (u32)sel(member, val, NONE);
        nbad += (u32)(1ull ^ member);
    }
    template <int B, class F>
    DV void range(F&& kf) {
        if constexpr (!GATES) {
            const u64 key = kf();
            leaf(lt(key, 1ull << B), key);
        }
        li++;
    }
    template <int TAG, class F>
    DV void tuple(F&& kf) {
        if constexpr (!GATES) tuple_leaf<TAG>(kf());
        li++;
    }
    template <int TAG>
    DV void tuple_leaf(const Kv& t) {
        const u64 key = t.k, v0 = t.v0, v1 = t.v1, v2 = t.v2;
        if constexpr (TAG <= T_D25 || TAG == T_D63) {
            constexpr i64 DMAX =
                TAG == T_D63 ? 63 : TAG == T_D49 ? 49 : TAG == T_D28 ? 28 : TAG == T_D27 ? 27 : 25;
            const u64 in = lt(key, DMAX + 1);
            const i64 k = (i64)(key & 63ull);
            const u64 e0 = (sh(1, k - 1) - 1ull) & msk(nz((u64)k));
            const u64 e2 = TAG == T_D49 || TAG == T_D63 ? sh(1, imax(imin(62 - k, 24), 0)) : 0ull;
            leaf(in & eq(v0, e0) & eq(v1, nz((u64)k)) & eq(v2, e2), key);
        } else if constexpr (TAG == T_LSH || TAG == T_DC) {
            const u64 in = lt(key, TAG == T_LSH ? 25 : 28);
            leaf(in & eq(v0, sh(1, (i64)key)) & eqz(v1) & eqz(v2), key);
        } else if constexpr (TAG == T_SQK) {
            const i64 k = (i64)(key & 63ull);
            leaf(lt(key, 53) & eq(v0, sh(1, k)) & eq(v1, sh(1, imin(53 - k, 24))) & eqz(v2), key);
        } else if constexpr (TAG == T_DIVD) {
            const u64 idx = fs(key, 2);
            const i64 k = (i64)(idx & 63ull) + 2;
            leaf(lt(idx, 48) & eq(v0, sh(1, k)) & eq(v1, sh(1, imin(51 - k, 24))) & eqz(v2), key);
        } else if constexpr (TAG == T_DEC8) {
            const u64 idx = fa(key, 135);
            leaf(lt(idx, 150) & eq(v0, pow2_m135((u32)(idx & 255ull))) & eqz(v1) & eqz(v2), idx);
        } else {
            static_assert(TAG == T_POW2E, "tuple tag");
            leaf(lt(fs(key, 1), 254) & eq(v0, pow2_m150((u32)(key & 255ull))) & eqz(v1) & eqz(v2), key);
        }
    }
};

struct CoreF {
    u64 e, f, h, dpos, q;
};

// nlo_in: N_lo of a core with NLOX (the cast-in m0 cell); unused otherwise.
template <class C, int B, class X>
DV CoreF ev_core(X& x, u64 n, u64 eraw, u64 ex, u64 zesc, u64 zx, u64 nlo_in = 0) {
    constexpr u64 HALF = 1ull << (C::MW - 1);
    const u64 dpos = x.template own<B + C::DPOS>();
    const u64 hfm1 = x.template own<B + C::HFM1>();
    const u64 nzc = x.template own<B + C::NZ>();
    u64 qcap = 0, lsh = 0, pl = 1, nlo = 0, er = eraw, r1 = 0, r2 = 0, s0 = 0, s1 = 0, cl = 0;
    if constexpr (C::QC) qcap = x.template own<B + C::QCAP>();
    if constexpr (C::LS) {
        lsh = x.template own<B + C::LSH>();
        pl = x.template own<B + C::PL>();
        if constexpr (C::NLOX) {
            nlo = nlo_in;
        } else {
            nlo = x.template own<B + C::NLO>();
        }
    }
    if constexpr (C::EU) er = x.template own<B + C::EUC>();
    const u64 lsb = x.template own<B + C::LSB>();
    const u64 q1 = x.template own<B + C::Q1>();
    const u64 hq = x.template own<B + C::HQ>();
    const u64 gb = x.template own<B + C::G>();
    const u64 r0 = x.template own<B + C::R0>();
    if constexpr (C::R3) {
        r1 = x.template own<B + C::R1>();
        r2 = x.template own<B + C::R2C>();
        s0 = x.template own<B + C::S0>();
        s1 = x.template own<B + C::S1>();
    } else if constexpr (C::R2) {
        r1 = x.template own<B + C::R1>();
        s0 = x.template own<B + C::S0>();
    }
    const u64 sr = x.template own<B + C::SR>();
    const u64 invr = x.template own<B + C::INVR>();
    u64 s = sr;
    if constexpr (C::EX) s = x.template own<B + C::S>();
    const u64 tsl = x.template own<B + C::TSL>();
    if constexpr (C::CL) cl = x.template own<B + C::CLC>();
    const u64 carry = x.template own<B + C::CARRY>();
    const u64 e = x.template own<B + C::E>();
    const u64 f = x.template own<B + C::F>();
    const u64 h = x.template own<B + C::H>();

    const u64 q = fa(fa(lsb, fa(q1, q1)), fm(HALF, hq));
    const u64 hf = fa(hfm1, nzc);
    const u64 pd = fs(fa(fa(hf, hf), 1), nzc);
    u64 rlo = fa(r0, fm(1ull << 24, r1));
    if constexpr (C::R3) rlo = fa(rlo, fm(1ull << 48, r2));
    const u64 d = fs(dpos, lsh);
    const u64 g = fa(fs(d, 1), er);
    const u64 esc = C::ZESC ? zesc : 0ull;

    if constexpr (C::EU) x.gate([&] { return fs(fs(er, eraw), fm(zx, fs(1, eraw))); });
    x.gate([&] { return fs(fm(n, pl), fa(fa(fm(q, pd), fm(gb, hf)), rlo)); });
    x.gate([&] { return fm(gb, fs(1, nzc)); });
    x.gate([&] { return fm(lsb, fs(1, lsb)); });
    x.gate([&] { return fm(hq, fs(1, hq)); });
    x.gate([&] { return fm(gb, fs(1, gb)); });
    x.gate([&] { return fm(sr, fs(1, sr)); });
    x.gate([&] { return fm(h, fs(1, h)); });
    if constexpr (C::LS) {
        x.gate([&] { return fm(lsh, dpos); });
        x.gate([&] { return fm(lsh, fs(n, nlo)); });
    }
    x.gate([&] { return fm(g, fs(fs(fs(1, hq), cl), esc)); });
    if constexpr (C::CL) {
        x.gate([&] { return fm(cl, fs(1, cl)); });
        x.gate([&] { return fm(cl, hq); });
        x.gate([&] { return fm(cl, fs(dpos, (u64)C::DMAX)); });
    }
    x.gate([&] { return fs(fm(rlo, invr), sr); });
    x.gate([&] { return fm(rlo, fs(1, sr)); });
    if constexpr (C::EX) x.gate([&] { return fs(s, fs(fa(sr, ex), fm(sr, ex))); });
    x.gate([&] { return fs(tsl, fm(s, lsb)); });
    x.gate([&] { return fs(fa(f, fm(HALF, h)), fs(fa(q, fm(gb, fs(fa(s, lsb), tsl))), fm(HALF, carry))); });
    x.gate([&] { return fm(carry, fs(1, carry)); });
    x.gate([&] { return fm(carry, f); });
    x.gate([&] { return fm(carry, fs(1, h)); });
    x.gate([&] { return fs(e, fm(h, fa(fa(er, d), carry))); });

    x.template tuple<C::TAG>([&] { return Kv{dpos, hfm1, nzc, qcap}; });
    if constexpr (C::QC) x.template range<24>([&] { return fs(fs(qcap, 1), q); });
    if constexpr (C::LS) {
        x.template tuple<T_LSH>([&] { return Kv{lsh, pl, 0, 0}; });
        if constexpr (!C::NLOX) x.template range<24>([&] { return nlo; });
    }
    x.template range<C::MW - 2>([&] { return q1; });
    if constexpr (C::R3) {
        x.template range<24>([&] { return r0; });
        x.template range<24>([&] { return r1; });
        x.template range<C::RBITS - 48>([&] { return r2; });
        x.template range<24>([&] { return s0; });
        x.template range<24>([&] { return s1; });
        x.template range<C::RBITS - 48>(
            [&] { return fm(fs(fs(fs(hfm1, rlo), s0), fm(1ull << 24, s1)), INV2_48); });
    } else if constexpr (C::R2) {
        x.template range<24>([&] { return r0; });
        x.template range<C::RBITS - 24>([&] { return r1; });
        x.template range<24>([&] { return s0; });
        x.template range<C::RBITS - 24>([&] { return fm(fs(fs(hfm1, rlo), s0), INV2_24); });
    } else {
        x.template range<24>([&] { return r0; });
        x.template range<24>([&] { return fs(hfm1, rlo); });
    }
    x.template range<C::MW - 1>([&] { return f; });
    if constexpr (C::ELOOK) x.template range<8>([&] { return fs(254, e); });
    x.template range<10>([&] { return fa(g, fm(1024, cl)); });
    return CoreF{e, f, h, dpos, q};
}

template <int OP, bool SG, class X>
DV Fv ev_unp(X& x, u64 atom) {
    constexpr int B = off_f<X::FM>(OP);
    u64 s = 0;
    if constexpr (SG) s = x.template own<B>();
    const Fv v{s, x.template own<B + SG>(), x.template own<B + SG + 1>(), x.template own<B + SG + 2>()};
    if constexpr (SG) x.gate([&] { return fm(s, fs(1, s)); });
    x.gate([&] { return fm(v.h, fs(1, v.h)); });
    x.gate([&] { return fm(v.e, fs(1, v.h)); });
    x.gate([&] { return fs(atom, fv_word(v)); });
    x.template range<23>([&] { return v.f; });
    x.template range<8>([&] { return fs(254, v.e); });
    x.template range<8>([&] { return fs(v.e, v.h); });
    return v;
}

template <int OP, class X>
DV Fv ev_mul(X& x, const Fv& a, const Fv& b, u64 s) {
    const CoreF o =
        ev_core<CM, off_f<X::FM>(OP)>(x, fm(fv_m(a), fv_m(b)), fs(fa(fv_ee(a), fv_ee(b)), 150), 0, 0, 0);
    return Fv{s, o.e, o.f, o.h};
}

// PART 1 checks the front cells, PART 2 the core (operands from cells).
template <int OP, class X>
DV Fv ev_add_s(X& x, const Fv& a, const Fv& b) {
    constexpr int B = off_f<X::FM>(OP);
    if constexpr (X::PART == 2) {
        x.gi += ADD_S_FRONT_GATES;
        x.li += ADD_S_FRONT_LEAVES;
        const u64 ea = x.template cell<B + 4>(), dc = x.template cell<B + 8>();
        const u64 nn = x.template cell<B + 13>(), zn = x.template cell<B + 14>();
        const CoreF o = ev_core<CA, B + 18>(x, nn, fs(ea, dc), 0, zn, 0);
        return Fv{x.template cell<B + 17>(), o.e, o.f, o.h};
    }
    const u64 w = x.template own<B + 0>(), d0 = x.template own<B + 1>(), d1 = x.template own<B + 2>();
    const u64 sa = x.template own<B + 3>(), ea = x.template own<B + 4>(), ma = x.template own<B + 5>();
    const u64 sub = x.template own<B + 6>(), big = x.template own<B + 7>(), dc = x.template own<B + 8>();
    const u64 pdc = x.template own<B + 9>(), nzb = x.template own<B + 10>(), invb = x.template own<B + 11>();
    const u64 mbp = x.template own<B + 12>(), nn = x.template own<B + 13>(), zn = x.template own<B + 14>();
    const u64 invn = x.template own<B + 15>(), tzs = x.template own<B + 16>(), s = x.template own<B + 17>();
    const u64 eea = fv_ee(a), eeb = fv_ee(b), mav = fv_m(a), mbv = fv_m(b);
    const u64 mb = fs(fa(mav, mbv), ma);
    const u64 d = fs(ea, fs(fa(eea, eeb), ea));
    x.gate([&] { return fm(w, fs(1, w)); });
    x.gate([&] { return fs(fa(d0, fm(1ull << 24, d1)), fs(fm(fs(fa(w, w), 1), fs(fv_key(b), fv_key(a))), w)); });
    x.gate([&] { return fs(sa, fa(a.s, fm(w, fs(b.s, a.s)))); });
    x.gate([&] { return fs(ea, fa(eea, fm(w, fs(eeb, eea)))); });
    x.gate([&] { return fs(ma, fa(mav, fm(w, fs(mbv, mav)))); });
    x.gate([&] { return fs(sub, fxor(a.s, b.s)); });
    x.gate([&] { return fm(big, fs(1, big)); });
    x.gate([&] { return fs(dc, fa(d, fm(big, fs(27, d)))); });
    x.gate([&] { return fs(fm(mb, invb), nzb); });
    x.gate([&] { return fm(mb, fs(1, nzb)); });
    x.gate([&] { return fs(mbp, fa(mb, fm(big, fs(nzb, mb)))); });
    x.gate([&] { return fs(nn, fa(fm(ma, pdc), fm(fs(fs(1, sub), sub), mbp))); });
    x.gate([&] { return fs(fm(nn, invn), fs(1, zn)); });
    x.gate([&] { return fm(nn, zn); });
    x.gate([&] { return fs(tzs, fm(zn, sub)); });
    x.gate([&] { return fs(s, fm(sa, fs(1, tzs))); });
    x.template range<24>([&] { return d0; });
    x.template range<7>([&] { return d1; });
    x.template range<8>([&] { return fa(fs(d, 28), fm(256, fs(1, big))); });
    x.template tuple<T_DC>([&] { return Kv{dc, pdc, 0, 0}; });
    if constexpr (X::PART == 1) return Fv{s, 0, 0, 0};
    const CoreF o = ev_core<CA, B + 18>(x, nn, fs(ea, dc), 0, zn, 0);
    return Fv{s, o.e, o.f, o.h};
}

template <int OP, int KOFF = 0, class X>
DV Fv ev_add_n(X& x, const Fv& a, const Fv& b) {
    constexpr int B = off_f<X::FM>(OP) + KOFF;
    if constexpr (X::PART == 2) {
        x.gi += ADD_N_FRONT_GATES;
        x.li += ADD_N_FRONT_LEAVES;
        const u64 ea = x.template cell<B + 3>(), ma = x.template cell<B + 4>(), big = x.template cell<B + 5>();
        const u64 dc = x.template cell<B + 6>(), pdc = x.template cell<B + 7>(), nzb = x.template cell<B + 8>();
        const u64 mb = fs(fa(fv_m(a), fv_m(b)), ma);
        const u64 nn = fa(fa(fm(ma, pdc), mb), fm(big, fs(nzb, mb)));
        const CoreF o = ev_core<CN, B + 10>(x, nn, fs(ea, dc), 0, 0, 0);
        return Fv{0, o.e, o.f, o.h};
    }
    const u64 w = x.template own<B + 0>(), d0 = x.template own<B + 1>(), d1 = x.template own<B + 2>();
    const u64 ea = x.template own<B + 3>(), ma = x.template own<B + 4>(), big = x.template own<B + 5>();
    const u64 dc = x.template own<B + 6>(), pdc = x.template own<B + 7>(), nzb = x.template own<B + 8>();
    const u64 invb = x.template own<B + 9>();
    const u64 eea = fv_ee(a), eeb = fv_ee(b), mav = fv_m(a), mbv = fv_m(b);
    const u64 mb = fs(fa(mav, mbv), ma);
    const u64 nn = fa(fa(fm(ma, pdc), mb), fm(big, fs(nzb, mb)));
    const u64 d = fs(ea, fs(fa(eea, eeb), ea));
    x.gate([&] { return fm(w, fs(1, w)); });
    x.gate([&] { return fs(fa(d0, fm(1ull << 24, d1)), fs(fm(fs(fa(w, w), 1), fs(fv_key(b), fv_key(a))), w)); });
    x.gate([&] { return fs(ea, fa(eea, fm(w, fs(eeb, eea)))); });
    x.gate([&] { return fs(ma, fa(mav, fm(w, fs(mbv, mav)))); });
    x.gate([&] { return fm(big, fs(1, big)); });
    x.gate([&] { return fs(dc, fa(d, fm(big, fs(27, d)))); });
    x.gate([&] { return fs(fm(mb, invb), nzb); });
    x.gate([&] { return fm(mb, fs(1, nzb)); });
    x.template range<24>([&] { return d0; });
    x.template range<7>([&] { return d1; });
    x.template range<8>([&] { return fa(fs(d, 28), fm(256, fs(1, big))); });
    x.template tuple<T_DC>([&] { return Kv{dc, pdc, 0, 0}; });
    if constexpr (X::PART == 1) return Fv{0, 0, 0, 0};
    const CoreF o = ev_core<CN, B + 10>(x, nn, fs(ea, dc), 0, 0, 0);
    return Fv{0, o.e, o.f, o.h};
}

struct C2F {
    u64 lsb, q1, g, rb, s, tsl, carry, e, f;
};
template <int B, class X>
DV C2F rd_c2(X& x) {
    return C2F{x.template own<B + 0>(), x.template own<B + 1>(), x.template own<B + 2>(),
               x.template own<B + 3>(), x.template own<B + 4>(), x.template own<B + 5>(),
               x.template own<B + 6>(), x.template own<B + 7>(), x.template own<B + 8>()};
}
DV u64 c2_q(const C2F& c, u64 zx) { return fa(fa(c.lsb, fa(c.q1, c.q1)), fm(1ull << 23, fs(1, zx))); }
DV u64 c2_qop(const C2F& c, u64 zx) { return fa(fa(fm(4, c2_q(c, zx)), fa(c.g, c.g)), c.rb); }

template <class X>
DV void ev_c2(X& x, const C2F& c, u64 zx, u64 ex, u64 eraw) {
    constexpr u64 HALF = 1ull << 23;
    const u64 h = fs(1, zx);
    x.gate([&] { return fm(c.lsb, fs(1, c.lsb)); });
    x.gate([&] { return fm(c.g, fs(1, c.g)); });
    x.gate([&] { return fm(c.rb, fs(1, c.rb)); });
    x.gate([&] { return fs(c.s, fs(fa(c.rb, ex), fm(c.rb, ex))); });
    x.gate([&] { return fs(c.tsl, fm(c.s, c.lsb)); });
    x.gate([&] {
        return fs(fa(c.f, fm(HALF, h)), fs(fa(c2_q(c, zx), fm(c.g, fs(fa(c.s, c.lsb), c.tsl))), fm(HALF, c.carry)));
    });
    x.gate([&] { return fm(c.carry, fs(1, c.carry)); });
    x.gate([&] { return fm(c.carry, c.f); });
    x.gate([&] { return fm(c.carry, zx); });
    x.gate([&] { return fs(c.e, fm(h, fa(fa(eraw, 2), c.carry))); });
    x.template range<22>([&] { return c.q1; });
    x.template range<23>([&] { return c.f; });
    x.template range<8>([&] { return fs(254, c.e); });
}

template <int OP, class X>
DV void ev_sqrt(X& x, const Fv& xv) {
    constexpr int B = off_f<X::FM>(OP);
    const u64 k = x.template own<B + 0>(), pk = x.template own<B + 1>(), xcap = x.template own<B + 2>();
    const u64 zx = x.template own<B + 3>(), invx = x.template own<B + 4>(), a0 = x.template own<B + 5>();
    const u64 a1 = x.template own<B + 6>(), b0 = x.template own<B + 7>(), ex = x.template own<B + 8>();
    const u64 invr = x.template own<B + 9>();
    const C2F c = rd_c2<B + 10>(x);
    const u64 mx = fv_m(xv), qop = c2_qop(c, zx), rem = fa(a0, fm(1ull << 24, a1));
    x.gate([&] { return fs(fm(mx, invx), fs(1, zx)); });
    x.gate([&] { return fm(mx, zx); });
    x.gate([&] { return fs(fm(mx, pk), fa(fm(qop, qop), rem)); });
    x.gate([&] { return fs(fm(rem, invr), ex); });
    x.gate([&] { return fm(rem, fs(1, ex)); });
    x.template tuple<T_SQK>([&] { return Kv{k, pk, xcap, 0}; });
    x.template range<24>([&] { return fs(fs(xcap, 1), mx); });
    x.template range<24>([&] { return a0; });
    x.template range<3>([&] { return a1; });
    x.template range<24>([&] { return b0; });
    x.template range<3>([&] { return fm(fs(fs(fa(qop, qop), rem), b0), INV2_24); });
    ev_c2(x, c, zx, ex, fa(fm(fs(fv_ee(xv), k), INV2), 75));
}

template <int OP, class X>
DV void ev_divk(X& x, const Fv& xv, u64 zx, const Fv& yv) {
    constexpr int B = off_f<X::FM>(OP);
    const u64 dsel = x.template own<B + 0>(), rem = x.template own<B + 1>();
    const u64 ex = x.template own<B + 2>(), invr = x.template own<B + 3>();
    const C2F c = rd_c2<B + 4>(x);
    const u64 my = fv_m(yv);
    x.gate([&] { return fm(dsel, fs(1, dsel)); });
    x.gate([&] { return fs(fm(fm(fv_m(xv), 1ull << 25), fa(1, dsel)), fa(fm(c2_qop(c, zx), my), rem)); });
    x.gate([&] { return fs(fm(rem, invr), ex); });
    x.gate([&] { return fm(rem, fs(1, ex)); });
    x.template range<24>([&] { return rem; });
    x.template range<24>([&] { return fs(fs(my, 1), rem); });
    ev_c2(x, c, zx, ex, fa(fs(fs(fs(fv_ee(xv), fv_ee(yv)), 25), dsel), 150));
}

template <int OP, class X>
DV Fv ev_divs(X& x, const Fv& xv, const Fv& yv) {
    constexpr int B = off_f<X::FM>(OP);
    if constexpr (X::PART == 2) {
        x.gi += DIVS_FRONT_GATES;
        x.li += DIVS_FRONT_LEAVES;
        const u64 d = x.template cell<B + 0>(), qa = x.template cell<B + 3>(), qb = x.template cell<B + 4>();
        const u64 ex = x.template cell<B + 6>(), zx = x.template cell<B + 8>();
        const u64 qop = fa(qa, fm(1ull << 24, fa(qb, fm(2, fs(1, zx)))));
        const CoreF o = ev_core<CD, B + 10>(x, qop, fa(fs(fs(fv_ee(xv), fv_ee(yv)), d), 150), ex, 0, zx);
        return Fv{xv.s, o.e, o.f, o.h};
    }
    const u64 d = x.template own<B + 0>(), pd = x.template own<B + 1>(), xcap = x.template own<B + 2>();
    const u64 qa = x.template own<B + 3>(), qb = x.template own<B + 4>(), rem = x.template own<B + 5>();
    const u64 ex = x.template own<B + 6>(), invr = x.template own<B + 7>(), zx = x.template own<B + 8>();
    const u64 invx = x.template own<B + 9>();
    const u64 mx = fv_m(xv), my = fv_m(yv);
    const u64 qop = fa(qa, fm(1ull << 24, fa(qb, fm(2, fs(1, zx)))));
    x.gate([&] { return fs(fm(mx, invx), fs(1, zx)); });
    x.gate([&] { return fm(mx, zx); });
    x.gate([&] { return fm(qb, fs(1, qb)); });
    x.gate([&] { return fs(fm(mx, pd), fa(fm(qop, my), rem)); });
    x.gate([&] { return fs(fm(rem, invr), ex); });
    x.gate([&] { return fm(rem, fs(1, ex)); });
    x.template tuple<T_DIVD>([&] { return Kv{d, pd, xcap, 0}; });
    x.template range<24>([&] { return fs(fs(xcap, 1), mx); });
    x.template range<24>([&] { return qa; });
    x.template range<24>([&] { return rem; });
    x.template range<24>([&] { return fs(fs(my, 1), rem); });
    if constexpr (X::PART == 1) return Fv{0, 0, 0, 0};
    const CoreF o = ev_core<CD, B + 10>(x, qop, fa(fs(fs(fv_ee(xv), fv_ee(yv)), d), 150), ex, 0, zx);
    return Fv{xv.s, o.e, o.f, o.h};
}

// PART 1 checks the E4M3 core, PART 2 the tail (core outputs from cells).
template <class X, int B>
DV CoreF rd_core8(const X& x) {
    const u64 q = fa(fa(x.template cell<B + C8::LSB>(), fm(2, x.template cell<B + C8::Q1>())),
                     fm(1ull << (C8::MW - 1), x.template cell<B + C8::HQ>()));
    return CoreF{x.template cell<B + C8::E>(), x.template cell<B + C8::F>(), x.template cell<B + C8::H>(),
                 x.template cell<B + C8::DPOS>(), q};
}

template <int OP, class X>
DV void ev_cast8(X& x, const Fv& wv, u64 st, u64 code, u64 field, u64 not_gain) {
    constexpr int B = off_f<X::FM>(OP);
    const u64 eraw = fs(fa(fv_ee(wv), st), 140);
    const u64 mw = fv_m(wv);
    CoreF o;
    if constexpr (X::PART == 2) {
        x.gi += core_gates<C8>();
        x.li += core_leaves<C8>();
        o = rd_core8<X, B>(x);
    } else {
        o = ev_core<C8, B>(x, mw, eraw, 0, 0, 0);
        if constexpr (X::PART == 1) return;
    }
    const u64 sat = x.template own<B + 16>(), e8 = x.template own<B + 17>(), m8 = x.template own<B + 18>();
    const u64 nzw = x.template own<B + 19>(), invw = x.template own<B + 20>(), s8 = x.template own<B + 21>();
    const u64 sm8 = x.template own<B + 22>(), pe = x.template own<B + 23>();
    x.gate([&] { return fm(sat, fs(1, sat)); });
    x.gate([&] { return fs(e8, fa(o.e, fm(sat, fs(15, o.e)))); });
    x.gate([&] { return fs(m8, fa(o.f, fm(sat, fs(6, o.f)))); });
    x.gate([&] { return fs(fm(mw, invw), nzw); });
    x.gate([&] { return fm(mw, fs(1, nzw)); });
    x.gate([&] { return fs(s8, fm(wv.s, nzw)); });
    x.gate([&] { return fs(sm8, fm(fs(fs(1, s8), s8), fa(m8, fm(8, o.h)))); });
    x.gate([&] { return fs(code, fa(fa(fm(128, s8), fm(8, e8)), m8)); });
    x.gate([&] { return sel(not_gain, fs(field, fm(sm8, pe)), 0); });
    const u64 kk = fa(fm(16, fa(eraw, o.dpos)), o.q);
    x.template range<13>([&] { return fa(fs(kk, 254), fm(1ull << 13, fs(1, sat))); });
    x.template tuple<T_DEC8>([&] { return Kv{fs(fs(fa(e8, 1), o.h), fa(10, st)), pe, 0, 0}; });
}

// Operand values read from earlier gadgets.
template <int OP, bool SG, class X>
DV Fv rd_unp(const X& x) {
    constexpr int B = off_f<X::FM>(OP);
    u64 s = 0;
    if constexpr (SG) s = x.template cell<B>();
    return Fv{s, x.template cell<B + SG>(), x.template cell<B + SG + 1>(), x.template cell<B + SG + 2>()};
}
template <class C, int B, class X>
DV Fv rd_core(const X& x, u64 s) {
    return Fv{s, x.template cell<B + C::E>(), x.template cell<B + C::F>(), x.template cell<B + C::H>()};
}
template <class X>
DV u64 sign_m1(const X& x) {
    return x.template cell<off_f<X::FM>(M1) + 17>();
}
template <class X>
DV u64 zx_sv(const X& x) {
    return x.template cell<off_f<X::FM>(SV) + 3>();
}
// The g value of a form: UnpG (T7), the CastIn output (dense), GAdd (embed).
template <class X>
DV u64 g_sign(const X& x) {
    if constexpr (X::FM == 0) {
        return x.template cell<off_of(UNPG)>();
    } else if constexpr (X::FM == 1) {
        return x.template cell<off_f<1>(CASTIN) + 1>();
    } else {
        return x.template cell<off_f<2>(GADD) + 17>();
    }
}
template <class X>
DV Fv rd_g(const X& x) {
    if constexpr (X::FM == 0) {
        return rd_unp<UNPG, true>(x);
    } else if constexpr (X::FM == 1) {
        return rd_core<CC, off_f<1>(CASTIN) + 7>(x, g_sign(x));
    } else {
        return rd_core<CA, off_f<2>(GADD) + 18>(x, g_sign(x));
    }
}
template <int OP, class X>
DV Fv rd_ci(const X& x) {
    constexpr int B = off_f<X::FM>(OP);
    return rd_core<CC, B + 7>(x, x.template cell<B + 1>());
}
template <class X>
DV Fv rd_g1(const X& x) {
    return rd_core<CM, off_f<X::FM>(G1)>(x, g_sign(x));
}
template <class X>
DV Fv rd_gg(const X& x) {
    return rd_core<CM, off_f<X::FM>(GG)>(x, 0);
}
template <class X>
DV Fv rd_u(const X& x) {
    return rd_core<CD, off_f<X::FM>(U) + 10>(x, sign_m1(x));
}

// Cast-in: PART 1 checks the front, PART 2 the D63 core (from cells).
template <int OP, class X>
DV Fv ev_castin(X& x, u64 gatom) {
    constexpr int B = off_f<X::FM>(OP);
    const u64 eg = x.template own<B + 0>(), neg = x.template own<B + 1>(), mag = x.template own<B + 2>();
    const u64 m0 = x.template own<B + 3>(), zn = x.template own<B + 5>();
    if constexpr (X::PART == 2) {
        x.gi += CI_FRONT_GATES;
        x.li += CI_FRONT_LEAVES;
    } else {
        const u64 m1 = x.template own<B + 4>(), invn = x.template own<B + 6>();
        x.gate([&] { return fm(neg, fs(1, neg)); });
        x.gate([&] { return fs(mag, fm(gatom, fs(fs(1, neg), neg))); });
        x.gate([&] { return fs(fm(mag, invn), fs(1, zn)); });
        x.gate([&] { return fm(mag, zn); });
        x.gate([&] { return fm(neg, zn); });
        x.template range<24>([&] { return m0; });
        x.template range<24>([&] { return m1; });
        x.template range<14>([&] { return fm(fs(fs(mag, m0), fm(1ull << 24, m1)), INV2_48); });
        if constexpr (X::PART == 1) return Fv{neg, 0, 0, 0};
    }
    const u64 eraw = fa(fa(eg, 150), fm((u64)CI_ZOFF, zn));
    const CoreF o = ev_core<CC, B + 7>(x, mag, eraw, 0, zn, 0, m0);
    return Fv{neg, o.e, o.f, o.h};
}

// A10 heap node: the 6 child copies (sign 0), then the sign-0 add.
template <int OP, class X>
DV Fv ev_tree(X& x) {
    constexpr int B = off_f<X::FM>(OP);
    const Fv l{0, x.template own<B + 0>(), x.template own<B + 1>(), x.template own<B + 2>()};
    const Fv r{0, x.template own<B + 3>(), x.template own<B + 4>(), x.template own<B + 5>()};
    return ev_add_n<OP, TREE_KIDS>(x, l, r);
}

// Bridge words are read outside the gate lambdas, so the lookup kernels see
// (and count) each non-canonical one.
template <int OP, bool GATES, bool MONT, int PART, int FM>
DV void eval_op(Chk<GATES, MONT, PART, FM>& x, const Args& a, u32 c, u64 dm, i64 st) {
    const u64 i = x.i;
    auto B = [&](int k) { return x.bridge(a, k); };
    const u32* hw = a.hw;
    if constexpr (OP == UNPW) {
        const u64 ce = w_e(c), cf = w_f(c);
        const u64 cbad = eqz(ce) | lt(127, ce) | (eq(ce, 127) & nz(cf));
        const u64 sbad = slt(st, -9) | slt(126, st);
        const u64 dom = cbad | sbad | nz(dm >> 1);
        x.nbad += (u32)dom;
        if constexpr (GATES) x.flags |= (u32)dom * RF_DOMAIN;
        ev_unp<UNPW, true>(x, B(BR_W));
    } else if constexpr (OP == UNPM) {
        ev_unp<UNPM, true>(x, B(BR_M));
    } else if constexpr (OP == UNPV) {
        ev_unp<UNPV, false>(x, B(BR_V));
    } else if constexpr (OP == UNPG) {
        static_assert(FM == 0, "T7 only");
        ev_unp<UNPG, true>(x, B(BR_G));
    } else if constexpr (OP == CASTIN || OP == CASTINS) {
        static_assert(FM != 0 && (OP == CASTIN || FM == 2), "B.3 only");
        u64 ga = 0;
        if constexpr (PART != 2) ga = B(OP == CASTIN ? BR_G : BR_GSCAT);
        ev_castin<OP>(x, ga);
    } else if constexpr (OP == GADD) {
        static_assert(FM == 2, "embedding only");
        ev_add_s<GADD>(x, rd_ci<CASTIN>(x), rd_ci<CASTINS>(x));
    } else if constexpr (OP == TREE) {
        static_assert(FM != 0, "B.3 only");
        ev_tree<TREE>(x);
    } else if constexpr (OP == SQ) {
        const Fv g = rd_g(x);
        const Fv sq = ev_mul<SQ>(x, g, g, 0);
        const u64 gsq = B(BR_GSQ);
        x.gate([&] { return fs(gsq, fv_word(sq)); });
    } else if constexpr (OP == G1) {
        const Fv g = rd_g(x);
        const Fv cv{0, w_e(c), w_f(c), 1};
        ev_mul<G1>(x, g, cv, g.s);
        x.gate([&] { return fs((u64)c, fv_word(cv)); });
    } else if constexpr (OP == W1) {
        const Fv fac = fv_pub((u32)sel(dm & 1ull, hw[0], ONE_BITS));
        const Fv w = rd_unp<UNPW, true>(x);
        ev_mul<W1>(x, fac, w, fxor(fac.s, w.s));
    } else if constexpr (OP == T1) {
        const Fv b1 = fv_pub(hw[1]), m = rd_unp<UNPM, true>(x);
        ev_mul<T1>(x, b1, m, fxor(b1.s, m.s));
    } else if constexpr (OP == T2) {
        const Fv omb1 = fv_pub(hw[2]), g1 = rd_g1(x);
        ev_mul<T2>(x, omb1, g1, fxor(omb1.s, g1.s));
    } else if constexpr (OP == M1) {
        const Fv b1 = fv_pub(hw[1]), omb1 = fv_pub(hw[2]);
        const Fv t1 = rd_core<CM, off_f<FM>(T1)>(x, fxor(b1.s, x.template cell<off_f<FM>(UNPM)>()));
        const Fv t2 = rd_core<CM, off_f<FM>(T2)>(x, fxor(omb1.s, g_sign(x)));
        const Fv m1 = ev_add_s<M1>(x, t1, t2);
        if constexpr (PART != 1) {
            const u64 mn = B(BR_MN);
            x.gate([&] { return fs(mn, fv_word(m1)); });
        }
    } else if constexpr (OP == GG) {
        const Fv g1 = rd_g1(x);
        ev_mul<GG>(x, g1, g1, 0);
    } else if constexpr (OP == T3) {
        const Fv b2 = fv_pub(hw[3]), v = rd_unp<UNPV, false>(x);
        ev_mul<T3>(x, b2, v, fxor(b2.s, v.s));
    } else if constexpr (OP == T4) {
        const Fv omb2 = fv_pub(hw[4]), gg = rd_gg(x);
        ev_mul<T4>(x, omb2, gg, fxor(omb2.s, gg.s));
    } else if constexpr (OP == V1) {
        const Fv t3 = rd_core<CM, off_f<FM>(T3)>(x, fxor(w_s(hw[3]), 0));
        const Fv t4 = rd_core<CM, off_f<FM>(T4)>(x, fxor(w_s(hw[4]), 0));
        const Fv v1 = ev_add_n<V1>(x, t3, t4);
        const u64 vn = B(BR_VN);
        x.gate([&] { return fs(vn, fv_word(v1)); });
    } else if constexpr (OP == SV) {
        ev_sqrt<SV>(x, rd_core<CN, off_f<FM>(V1) + 10>(x, 0));
    } else if constexpr (OP == DD) {
        const u64 z = zx_sv(x);
        const Fv sv{0, x.template cell<off_f<FM>(SV) + 17>(), x.template cell<off_f<FM>(SV) + 18>(), fs(1, z)};
        ev_divk<DD>(x, sv, z, fv_pub(hw[5]));
    } else if constexpr (OP == DEN) {
        const u64 z = zx_sv(x);
        const Fv dd{0, x.template cell<off_f<FM>(DD) + 11>(), x.template cell<off_f<FM>(DD) + 12>(), fs(1, z)};
        ev_add_n<DEN>(x, dd, fv_pub(hw[6]));
    } else if constexpr (OP == U) {
        const Fv m1 = rd_core<CA, off_f<FM>(M1) + 18>(x, sign_m1(x));
        const Fv den = rd_core<CN, off_f<FM>(DEN) + 10>(x, 0);
        ev_divs<U>(x, m1, den);
    } else if constexpr (OP == T5) {
        const Fv ns = fv_pub(hw[7]), u = rd_u(x);
        ev_mul<T5>(x, ns, u, fxor(ns.s, u.s));
    } else if constexpr (OP == W2) {
        const Fv w1 = rd_core<CM, off_f<FM>(W1)>(x, fxor(w_s((u32)sel(dm & 1ull, hw[0], ONE_BITS)),
                                                     x.template cell<off_f<FM>(UNPW)>()));
        const Fv t5 = rd_core<CM, off_f<FM>(T5)>(x, fxor(w_s(hw[7]), rd_u(x).s));
        const Fv w2 = ev_add_s<W2>(x, w1, t5);
        if constexpr (PART != 1) {
            const u64 wn = B(BR_WN);
            x.gate([&] { return fs(wn, fv_word(w2)); });
        }
    } else if constexpr (OP == A11) {
        ev_cast8<A11>(x, rd_unp<UNPW, true>(x), fi(st), B(BR_CODE), B(BR_FIELD), 1ull ^ in_gain(a, i));
    } else {
        static_assert(OP == GAIN && FM == 0, "op");
        const Fv w = rd_unp<UNPW, true>(x);
        const u64 sm = x.template own<GSM>(), pe = x.template own<GPE>(), field = B(BR_FIELD);
        const u64 g = in_gain(a, i);
        const u64 dom = g & dm & 1ull;  // a gain row never decays
        x.nbad += (u32)dom;
        if constexpr (GATES) x.flags |= (u32)dom * RF_DOMAIN;
        x.gate([&] { return fs(sm, fm(fs(1, fa(w.s, w.s)), fv_m(w))); });
        x.gate([&] { return sel(g, fs(field, fm(sm, pe)), 0); });
        x.template tuple<T_POW2E>([&] { return Kv{fv_ee(w), pe, 0, 0}; });
    }
}

template <int OP, bool GATES, bool MONT, int PART>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_chk_k(const __grid_constant__ Args a) {
    const long long n = a.n;
    u32 c = 0;
    if constexpr (OP == UNPW || OP == G1) c = a.c[0];
    u32 local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < n; i += (long long)gridDim.x * TPB) {
        const u64 ii = (u64)i;
        Chk<GATES, MONT, PART> x{a.cols, a.stride, ii, a.leaves, a.lstride, (u32)gb_of(OP), (u32)lb_of(OP), 0u,
                                 NONE, 0u, 0u};
        const u64 dm = a.dmask != nullptr ? (u64)a.dmask[ii] : 1ull;
        i64 st = 0;
        if constexpr (OP == UNPW || OP == A11) st = (i64)a.tiles[ii >> a.tile_shift];
        eval_op<OP, GATES, MONT, PART>(x, a, c, dm, st);
        local += x.nbad + x.ncan;
        if constexpr (GATES) {
            if (a.row_first != nullptr) atomicMin(&a.row_first[ii], x.first);
            if (a.row_flags != nullptr) atomicOr(&a.row_flags[ii], x.flags);
        }
    }
    const unsigned long long tot = warp_sum(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.cnt, tot);
}

// RF_SHAPE: every cell (404 with the gain tie) and bridge word of a row is
// canonical (< p).
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_shape_k(const __grid_constant__ Args a) {
    const int ncols = a.gain_hi != 0 ? NCELLS_G : NCELLS;
    u32 local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        u32 bad = 0;
#pragma unroll 2
        for (int k = 0; k < ncols; k++) bad += (u32)(1ull ^ lt(a.cols[(u64)k * a.stride + i], P));
#pragma unroll
        for (int k = 0; k < NBRIDGE; k++) bad += (u32)(1ull ^ lt(a.bridge[(u64)k * a.bstride + i], P));
        local += bad;
        if (a.row_flags != nullptr) atomicOr(&a.row_flags[i], (u32)nz(bad) * RF_SHAPE);
    }
    const unsigned long long tot = warp_sum(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.cnt, tot);
}

// ---- B.3 kernels (FM 1 dense, 2 embedding)

template <int FM, int OP, bool GATES, bool MONT, int PART>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_chk_b3_k(const __grid_constant__ Args a) {
    const long long n = a.n;
    u32 c = 0;
    if constexpr (OP == UNPW || OP == G1) c = a.c[0];
    u32 local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < n; i += (long long)gridDim.x * TPB) {
        const u64 ii = (u64)i;
        Chk<GATES, MONT, PART, FM> x{a.cols, a.stride, ii, a.leaves, a.lstride, (u32)gb_f<FM>(OP),
                                     (u32)lb_f<FM>(OP), 0u, NONE, 0u, 0u};
        const u64 dm = a.dmask != nullptr ? (u64)a.dmask[ii] : 1ull;
        i64 st = 0;
        if constexpr (OP == UNPW || OP == A11) st = (i64)a.tiles[ii >> a.tile_shift];
        eval_op<OP, GATES, MONT, PART>(x, a, c, dm, st);
        local += x.nbad + x.ncan;
        if constexpr (GATES) {
            if (a.row_first != nullptr) atomicMin(&a.row_first[ii], x.first);
            if (a.row_flags != nullptr) atomicOr(&a.row_flags[ii], x.flags);
        }
    }
    const unsigned long long tot = warp_sum(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.cnt, tot);
}

// RF_SHAPE over the cells and bridge words of a B.3 row.
template <int FM>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_shape_b3_k(const __grid_constant__ Args a) {
    u32 local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        u32 bad = 0;
#pragma unroll 2
        for (int k = 0; k < ncells_f<FM>(); k++) bad += (u32)(1ull ^ lt(a.cols[(u64)k * a.stride + i], P));
#pragma unroll
        for (int k = 0; k < nbridge_f<FM>(); k++) bad += (u32)(1ull ^ lt(a.bridge[(u64)k * a.bstride + i], P));
        local += bad;
        if (a.row_flags != nullptr) atomicOr(&a.row_flags[i], (u32)nz(bad) * RF_SHAPE);
    }
    const unsigned long long tot = warp_sum(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.cnt, tot);
}

// The B.3 pack stages (stage_f). The g word of a row lives at node[2n + i]
// (the CastInS word at 3n + i); its square is heap leaf node[n + i].
template <int FM, int ST>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_pack_b3_k(const __grid_constant__ Args a) {
    constexpr int SQS = st_sq<FM>(), LASTB = nst_f<FM>() - 1, SCRB = off_f<FM>(A11) + 23;
    static_assert(stage_f<FM>(A11) == LASTB && SCRB + 1 == ncells_f<FM>(), "scratch cell");
    const long long n = a.n;
    const u32 c = a.c[0];
    u32 bad_local = 0, or_local = 0;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < n; i += (long long)gridDim.x * TPB) {
        const u64 ii = (u64)i;
        PackCtx<ST, FM> x{a.cols, a.stride, ii};
        u64* const scr = a.cols + (u64)SCRB * a.stride + ii;
        u32* const gw = a.node + 2 * (u64)n + ii;
        const u32 w = a.w[ii], m = a.m[ii], v = a.v[ii];
        const u64 db = a.dmask != nullptr ? (u64)a.dmask[ii] : 1ull;
        i64 st = 0;
        u64 st_bad = 0;
        if constexpr (ST == LASTB) {
            const i64 st_raw = (i64)a.tiles[ii >> a.tile_shift];
            st_bad = slt(st_raw, -9) | slt(126, st_raw);
            st = (i64)sel(st_bad, 0, (u64)st_raw);
        }
        u32 fac = ONE_BITS;
        if constexpr (ST >= stage_f<FM>(W1)) fac = (u32)sel(db & 1ull, a.hw[0], ONE_BITS);
        u64 wit = 0, ovf = 0, fl = 0;
        if constexpr (ST > 0) fl = *scr;
        p_unp<UNPW, true, ST>(x, w);
        p_unp<UNPM, true, ST>(x, m);
        p_unp<UNPV, false, ST>(x, v);
        u32 g = 0;
        if constexpr (ST == 0) {
            g = p_castin<CASTIN, 0>(x, a.gn[ii], (i64)a.geg[ii], wit, ovf, fl);
            *gw = g;
        }
        if constexpr (FM == 2 && ST == 1) {
            gw[(u64)n] = p_castin<CASTINS, 1>(x, a.gns[ii], (i64)a.gegs[ii], wit, ovf, fl);
        }
        if constexpr (FM == 2 && ST == 2) {
            g = p_add<GADD, true, 2>(x, *gw, gw[(u64)n], wit, ovf);
            *gw = g;
        }
        if constexpr (ST >= SQS) g = *gw;
        const u32 sq = p_mul<SQ, ST>(x, g, g, wit, ovf);
        const u32 g1 = p_mul<G1, ST>(x, g, c, wit, ovf);
        const u32 w1 = p_mul<W1, ST>(x, fac, w, wit, ovf);
        const u32 t1 = p_mul<T1, ST>(x, a.hw[1], m, wit, ovf);
        const u32 t2 = p_mul<T2, ST>(x, a.hw[2], g1, wit, ovf);
        const u32 m1 = p_add<M1, true, ST>(x, t1, t2, wit, ovf);
        const u32 gg = p_mul<GG, ST>(x, g1, g1, wit, ovf);
        const u32 t3 = p_mul<T3, ST>(x, a.hw[3], v, wit, ovf);
        const u32 t4 = p_mul<T4, ST>(x, a.hw[4], gg, wit, ovf);
        const u32 v1 = p_add<V1, false, ST>(x, t3, t4, wit, ovf);
        const u32 sv = p_sqrt<SV, ST>(x, v1, wit, ovf);
        const u32 dd = p_divk<DD, ST>(x, sv, a.hw[5], wit, ovf);
        const u32 den = p_add<DEN, false, ST>(x, dd, a.hw[6], wit, ovf);
        const u32 u = p_divs<U, ST>(x, m1, den, wit, ovf);
        const u32 t5 = p_mul<T5, ST>(x, a.hw[7], u, wit, ovf);
        const u32 w2 = p_add<W2, true, ST>(x, w1, t5, wit, ovf);
        u64 code = 0, field = 0;
        p_cast8<A11, ST>(x, w, st, wit, ovf, code, field);
        x.flush();
        if (a.bridge != nullptr) {
            if constexpr (ST == 0) {
                bput(a, BR_W, ii, w);
                bput(a, BR_M, ii, m);
                bput(a, BR_V, ii, v);
                bput(a, BR_G, ii, a.gn[ii]);
            }
            if constexpr (FM == 2 && ST == 1) bput(a, BR_GSCAT, ii, a.gns[ii]);
            if constexpr (ST == SQS) bput(a, BR_GSQ, ii, sq);
            if constexpr (stage_f<FM>(M1) == ST) bput(a, BR_MN, ii, m1);
            if constexpr (stage_f<FM>(V1) == ST) bput(a, BR_VN, ii, v1);
            if constexpr (stage_f<FM>(W2) == ST) bput(a, BR_WN, ii, w2);
            if constexpr (ST == LASTB) {
                bput(a, BR_CODE, ii, code);
                bput(a, BR_FIELD, ii, field);
            }
        }
        if constexpr (ST == SQS) a.node[(u64)n + ii] = sq;
        if constexpr (ST < LASTB) {
            *scr = fl | ovf * OR_OVERFLOW | wit * OR_WITNESS;
        } else {
            const u64 dom = st_bad | nz(db >> 1) | (u64)(c >> 31) | eqz(w_e(c)) | lt(ONE_BITS, c) | w_s(v);
            const u64 nan = eq(w_e(w), 255) | eq(w_e(m), 255) | eq(w_e(v), 255);
            fl |= dom * OR_DOMAIN | nan * OR_NANINF | ovf * OR_OVERFLOW | wit * OR_WITNESS;
            bad_local += (u32)nz(fl);
            or_local |= (u32)fl;
        }
    }
    if constexpr (ST == LASTB) {
        const unsigned long long tot = warp_sum(bad_local);
        const u32 orr = __reduce_or_sync(0xFFFFFFFFu, or_local);
        if ((threadIdx.x & 31u) == 0) {
            atomicAdd(a.cnt, tot);
            if (a.or_bad != nullptr) atomicOr(a.or_bad, orr);
        }
    }
}

// Heap row x of a B.3 chunk: kids node[2x], node[2x + 1]; row 0 adds +0 + +0.
template <int FM>
DV void tree_row(const Args& a, u64 x) {
    constexpr int SCRB = off_f<FM>(A11) + 23;
    PackCtx<ST_TREE, FM> c{a.cols, a.stride, x};
    const u64 top = nz(x);
    const u64 xl = sel(top, 2 * x, 2), xr = sel(top, 2 * x + 1, 3);
    const u32 l = (u32)sel(top, a.node[xl], 0), r = (u32)sel(top, a.node[xr], 0);
    u64 wit = 0, ovf = 0, nan = 0;
    const u32 o = p_tree<ST_TREE>(c, l, r, wit, ovf, nan);
    c.flush();
    a.node[x] = o;
    a.cols[(u64)SCRB * a.stride + x] |= nan * OR_NANINF | ovf * OR_OVERFLOW | wit * OR_WITNESS;
}

// Heap levels hlev down to hlev - hnlev + 1 (block-local subtrees of R =
// 2^(hnlev - 1) top rows); the launch with hlev + 1 = hnlev also packs row 0.
template <int FM>
__global__ void __maxnreg__(TV_OL_MAXREG) tv_ol_tree_k(const __grid_constant__ Args a) {
    const u32 top = a.hlev, nl = a.hnlev;
    for (u32 j = 0; j < nl; j++) {
        const u32 lev = top - j;
        const u64 cnt = 1ull << (nl - 1u - j), t = threadIdx.x;
        const bool row = t < cnt, zero = lev == 0u && t == 1u;
        if (row || zero) tree_row<FM>(a, row ? (1ull << lev) + (u64)blockIdx.x * cnt + t : 0ull);
        __syncthreads();
    }
}

// In place x -> x 2^64 mod p over the cells and bridge columns of a B.3 form.
template <int FM>
__global__ void __launch_bounds__(TPB) tv_ol_mont_b3_k(const __grid_constant__ Args a) {
    const u64 col = blockIdx.y;
    constexpr u64 NC = (u64)ncells_f<FM>();
    u64* const base = col < NC ? a.cols + col * a.stride : a.bridge + (col - NC) * a.bstride;
    for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < a.n; i += (long long)gridDim.x * TPB) {
        base[i] = fm(base[i], R64);
    }
}

// ---- Host side

inline bool exp_in(uint32_t x, uint32_t lo, uint32_t hi) {
    const uint32_t e = (x >> 23) & 0xFFu;
    return e >= lo && e <= hi;
}
// lean_pubs: every multiplier a normal with exponent field <= 150, wdfac and
// the beta words positive, bc2s a normal in (0, 1], eps finite and > 0.
inline bool hyper_ok(const TvOptLeanHyper& h) {
    auto posn = [](uint32_t x) { return (x >> 31) == 0 && exp_in(x, 1, 150); };
    if (!posn(h.wdfac) || !posn(h.b1) || !posn(h.omb1) || !posn(h.b2) || !posn(h.omb2)) return false;
    if (!exp_in(h.negstep, 1, 150)) return false;
    if ((h.bc2s >> 31) != 0 || !exp_in(h.bc2s, 1, 255) || h.bc2s > ONE_BITS) return false;
    if ((h.eps >> 31) != 0 || h.eps == 0 || ((h.eps >> 23) & 0xFFu) == 255) return false;
    return true;
}

inline unsigned grid_of(long long n) {
    const long long b = (n + TPB - 1) / TPB;
    return (unsigned)(b < MAX_GRID ? b : MAX_GRID);
}

inline void fill_hyper(Args& a, const TvOptLeanHyper& h) {
    const uint32_t hw[8] = {h.wdfac, h.b1, h.omb1, h.b2, h.omb2, h.bc2s, h.eps, h.negstep};
    for (int k = 0; k < 8; k++) a.hw[k] = hw[k];
}

#ifdef TV_OPT_LEAN_PACK_MAIN
// Harness only: an invalid launch (a non-sticky error) after this pack stage
// or check op, so the launchers must stop there.
static int g_plant_stage = -1, g_plant_op = -1;
__global__ void tv_ol_plant_k() {}
inline void plant(int at, int want) {
    if (at == want) tv_ol_plant_k<<<1, 2048>>>();
}
#endif

// 0, or the pending CUDA error (not cleared).
inline int launched() {
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? 0 : (int)e;
}

// Every launch is checked; the first error stops the chain.
template <bool GATES, bool MONT, int OP = 0>
int launch_chk(unsigned grid, cudaStream_t s, const Args& a) {
    if constexpr (GATES ? split_chk(OP) : split_look(OP)) {
        tv_ol_chk_k<OP, GATES, MONT, 1><<<grid, TPB, 0, s>>>(a);
        if (const int rc = launched()) return rc;
        tv_ol_chk_k<OP, GATES, MONT, 2><<<grid, TPB, 0, s>>>(a);
    } else {
        tv_ol_chk_k<OP, GATES, MONT, 0><<<grid, TPB, 0, s>>>(a);
    }
#ifdef TV_OPT_LEAN_PACK_MAIN
    plant(OP, g_plant_op);
#endif
    if (const int rc = launched()) return rc;
    if constexpr (OP + 1 < NOPS) {
        return launch_chk<GATES, MONT, OP + 1>(grid, s, a);
    } else {
        return 0;
    }
}

template <bool GATES, bool MONT>
int launch_gain_chk(unsigned grid, cudaStream_t s, const Args& a) {
    tv_ol_chk_k<GAIN, GATES, MONT, 0><<<grid, TPB, 0, s>>>(a);
    return launched();
}

template <int ST = 0>
int launch_pack(unsigned grid, cudaStream_t s, const Args& a) {
    tv_ol_pack_k<ST><<<grid, TPB, 0, s>>>(a);
#ifdef TV_OPT_LEAN_PACK_MAIN
    plant(ST, g_plant_stage);
#endif
    if (const int rc = launched()) return rc;
    if constexpr (ST + 1 < NST) {
        return launch_pack<ST + 1>(grid, s, a);
    } else {
        return 0;
    }
}

// B.3 gate kernels also split the cast-ins, GAdd and Tree (register cap).
constexpr bool split_chk_b3(int op) {
    return split_chk(op) || op == CASTIN || op == CASTINS || op == GADD || op == TREE;
}

template <int FM, bool GATES, bool MONT, int K = 0>
int launch_chk_b3(unsigned grid, cudaStream_t s, const Args& a) {
    constexpr int OP = op_at<FM>(K);
    if constexpr (GATES ? split_chk_b3(OP) : split_look(OP)) {
        tv_ol_chk_b3_k<FM, OP, GATES, MONT, 1><<<grid, TPB, 0, s>>>(a);
        if (const int rc = launched()) return rc;
        tv_ol_chk_b3_k<FM, OP, GATES, MONT, 2><<<grid, TPB, 0, s>>>(a);
    } else {
        tv_ol_chk_b3_k<FM, OP, GATES, MONT, 0><<<grid, TPB, 0, s>>>(a);
    }
    if (const int rc = launched()) return rc;
    if constexpr (K + 1 < nops_f<FM>()) {
        return launch_chk_b3<FM, GATES, MONT, K + 1>(grid, s, a);
    } else {
        return 0;
    }
}

// The heap of a 2^k-row chunk, bottom-up: each launch runs up to 9 levels
// as block-local subtrees of at most TPB top rows.
template <int FM>
int launch_tree(cudaStream_t s, Args a, int k) {
    for (int lev = k - 1; lev >= 0;) {
        const int lr = lev < 8 ? lev : 8, nl = lr + 1;
        a.hlev = (uint32_t)lev;
        a.hnlev = (uint32_t)nl;
        tv_ol_tree_k<FM><<<1u << (lev - lr), TPB, 0, s>>>(a);
        if (const int rc = launched()) return rc;
        lev -= nl;
    }
    return 0;
}

template <int FM, int ST = 0>
int launch_pack_b3(unsigned grid, cudaStream_t s, const Args& a, int k) {
    tv_ol_pack_b3_k<FM, ST><<<grid, TPB, 0, s>>>(a);
    if (const int rc = launched()) return rc;
    if constexpr (ST == st_sq<FM>()) {
        if (const int rc = launch_tree<FM>(s, a, k)) return rc;
    }
    if constexpr (ST + 1 < nst_f<FM>()) {
        return launch_pack_b3<FM, ST + 1>(grid, s, a, k);
    } else {
        return 0;
    }
}

// Byte span [p, p + len) of a device buffer, exact in 128 bits; null is empty.
typedef unsigned __int128 u128;
struct Span {
    u128 p, len;
};
inline Span span(const void* p, u128 len) { return Span{(u128)(uintptr_t)p, p != nullptr ? len : 0}; }
inline Span soa_span(const void* p, uint64_t stride, long long n, int ncols, int width) {
    return span(p, ((u128)(ncols - 1) * stride + (u128)n) * (u128)width);
}
inline Span tiles_span(const int* p, long long n, uint32_t tile_shift) {
    return span(p, ((u128)(((uint64_t)n - 1) >> tile_shift) + 1) * 4);
}
inline bool overlap(const Span& a, const Span& b) {
    return a.len != 0 && b.len != 0 && a.p < b.p + b.len && b.p < a.p + a.len;
}
// Every output span is apart from the other outputs and from every input.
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

inline bool stride_ok(uint64_t s, long long n) { return s >= (uint64_t)n && s <= MAX_STRIDE; }
inline bool mont_ok(int mont) { return mont == 0 || mont == 1; }
// The gain rows [lo, hi) inside the chunk, or off (hi = 0 and lo = 0).
inline bool gain_ok(uint64_t lo, uint64_t hi, long long n) { return hi == 0 ? lo == 0 : lo < hi && hi <= (uint64_t)n; }

inline int check_common(const uint64_t* cols, uint64_t stride, const uint64_t* bridge, uint64_t bstride,
                        const uint32_t* c, const int* tiles, uint32_t tile_shift, const TvOptLeanHyper& h,
                        long long n, int mont, uint64_t gain_lo, uint64_t gain_hi) {
    if (cols == nullptr || bridge == nullptr || c == nullptr || tiles == nullptr) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(stride, n) || !stride_ok(bstride, n) || tile_shift > 31) return -2;
    if (!mont_ok(mont) || !gain_ok(gain_lo, gain_hi, n)) return -2;
    if (!hyper_ok(h)) return -3;
    return 0;
}

// ---- In-proof A17 (opt19): chunk cells, Range(24) leaf patch, O_tail cells

constexpr u64 A17_M175 = 0x600000ull, A17_KEY_INF = 0x7F800000ull;
constexpr int A17_OT_ROWS = 2048, A17_OT_TPB = 1024, A17_OT_CELLS = 11;
constexpr u32 A17_NO_TENSOR = 255u;

DV u64 wred(u64 v, bool mx) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const u64 x = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        v = mx ? sel(lt(v, x), x, v) : sel(lt(x, v), x, v);
    }
    return v;
}

// Block max (mx) or min of v; every thread gets it. NW warps, sh of NW words.
template <int NW>
DV u64 bred(u64 v, bool mx, u64* sh) {
    v = wred(v, mx);
    if ((threadIdx.x & 31u) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    u64 r = sh[0];
#pragma unroll
    for (int i = 1; i < NW; i++) r = mx ? sel(lt(r, sh[i]), sh[i], r) : sel(lt(sh[i], r), sh[i], r);
    __syncthreads();
    return r;
}

struct A17ChunkArgs {
    const uint32_t* w;         // 0x210 FP32 master words (secret)
    uint64_t* sel;             // 0x218 C_k cell columns
    uint64_t* lo;              // 0x220
    uint64_t* hi;              // 0x228
    uint64_t* amax_c;          // 0x230 C_k amax slice, 1 word per tile
    uint32_t* amax_o;          // 0x238 amax per tile for the O_tail slots
    unsigned long long* nbad;  // 0x240 words off finite
    uint32_t tile_shift, pad_;
};

// 1 block per tile: amax = max key, the first row holding it, then per row
// sel = [row == argmax], gap = amax - key in 2 limbs of 24 bits.
__global__ void __launch_bounds__(TPB) tv_a17_chunk_k(const __grid_constant__ A17ChunkArgs a) {
    __shared__ u64 red[TPB / 32];
    const u64 len = 1ull << (a.tile_shift & 31u), r0 = (u64)blockIdx.x << (a.tile_shift & 31u);
    u64 mx = 0, bad = 0;
    for (u64 i = threadIdx.x; i < len; i += TPB) {
        const u64 k = w_key(a.w[r0 + i]);
        bad |= 1ull ^ lt(k, A17_KEY_INF);
        mx = sel(lt(mx, k), k, mx);
    }
    const u64 amax = bred<TPB / 32>(mx, true, red);
    u64 first = ~0ull;
    for (u64 i = threadIdx.x; i < len; i += TPB) {
        const u64 k = w_key(a.w[r0 + i]);
        first = sel(eq(k, amax) & lt(i, first), i, first);
    }
    const u64 arg = bred<TPB / 32>(first, false, red);
    for (u64 i = threadIdx.x; i < len; i += TPB) {
        const u64 gap = amax - w_key(a.w[r0 + i]);
        a.sel[r0 + i] = eq(i, arg);
        a.lo[r0 + i] = gap & M24;
        a.hi[r0 + i] = gap >> 24;
    }
    if (threadIdx.x == 0) {
        a.amax_c[blockIdx.x] = amax;
        a.amax_o[blockIdx.x] = (u32)amax;
    }
    bad = wred(bad, true);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.nbad, (unsigned long long)bad);
}

struct A17RgArgs {
    const uint64_t* lo;        // 0x210 gap_lo cells (secret)
    const uint64_t* hi;        // 0x218 gap_hi cells (secret)
    uint64_t* out;             // 0x220 leaves (null in the index pass)
    uint32_t* idx;             // 0x228 table index (null in the leaf pass)
    unsigned long long* nbad;  // 0x230 keys off [0, 2^24)
    uint64_t ostride;
    uint32_t j_lo, j_hi;
    long long n;
};

// The 2 Range(24) trees of the gap limbs, folded with key 0: index + key
// (NONE off the table), leaf q0 - key.
__global__ void __launch_bounds__(TPB) tv_a17_rgfix_k(const __grid_constant__ A17RgArgs a) {
    const u64 i = (u64)blockIdx.x * TPB + threadIdx.x;
    const bool live = i < (u64)a.n;
    const u64 r = live ? i : 0;
    u64 nb = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const u64 key = (j == 0 ? a.lo : a.hi)[r];
        const u64 ok = lt(key, 1ull << 24);
        const u64 at = (u64)(j == 0 ? a.j_lo : a.j_hi) * a.ostride + r;
        if (live && a.idx != nullptr) a.idx[at] = (u32)sel(ok, (u64)a.idx[at] + key, (u64)NONE);
        if (live && a.out != nullptr) a.out[6 * at + 3] = fs(a.out[6 * at + 3], key);
        nb += (u64)live & (1ull ^ ok);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nb += __shfl_xor_sync(0xFFFFFFFFu, nb, o);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.nbad, (unsigned long long)nb);
}

struct A17OtArgs {
    const uint32_t* amax;       // 0x210 amax per T_ST slot (secret)
    uint64_t* out;              // 0x218 11 columns of 2048 cells
    const int* st;              // 0x220 T_ST column (public)
    const unsigned char* map;   // 0x228 tensor per slot, 255 off (public)
    unsigned long long* nbad;   // 0x230 real amax off finite
    uint32_t ntensor, pad_;
};

// 1 block: per tensor its max and first max slot, then the 11 cells per slot
// (amax, ex, mt, up, d, nz, inv, sel, z, ub, w); off the real slots only amax.
__global__ void __launch_bounds__(A17_OT_TPB) tv_a17_ot_k(const __grid_constant__ A17OtArgs a) {
    __shared__ u64 red[A17_OT_TPB / 32];
    u64 key[2], tm[2] = {0, 0}, tf[2] = {0, 0}, s[2];
    u32 m[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        s[h] = threadIdx.x + (u64)h * A17_OT_TPB;
        key[h] = a.amax[s[h]];
        m[h] = a.map[s[h]];
    }
    for (u32 t = 0; t < a.ntensor; t++) {
        u64 v = 0;
#pragma unroll
        for (int h = 0; h < 2; h++) v = sel(eq(m[h], t) & lt(v, key[h]), key[h], v);
        const u64 mx = bred<A17_OT_TPB / 32>(v, true, red);
        u64 f = ~0ull;
#pragma unroll
        for (int h = 0; h < 2; h++) f = sel(eq(m[h], t) & eq(key[h], mx) & lt(s[h], f), s[h], f);
        const u64 fst = bred<A17_OT_TPB / 32>(f, false, red);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            tm[h] = sel(eq(m[h], t), mx, tm[h]);
            tf[h] = sel(eq(m[h], t), fst, tf[h]);
        }
    }
    u64 bad = 0;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const u64 k = key[h], rm = 1ull ^ eq(m[h], A17_NO_TENSOR);
        const u64 ex = k >> 23, mt = k & 0x7FFFFFull, up = lt(A17_M175, mt), g = ex + up;
        const i64 stv = a.st[s[h]];
        const u64 lo9 = eq((u64)(stv + 9), 0), seln = eq(s[h], tf[h]) & nz(tm[h]);
        u64 c[A17_OT_CELLS];
        c[0] = k;
        c[1] = ex;
        c[2] = mt;
        c[3] = up;
        c[4] = sel(up, mt - A17_M175 - 1, A17_M175 - mt);
        c[5] = nz(k);
        c[6] = finv(k);
        c[7] = seln;
        c[8] = eqz(tm[h]);
        c[9] = sel(lo9, 0, fi(135 - (i64)g - stv));
        c[10] = sel(lo9 & seln, fi((i64)g - 144), 0);
#pragma unroll
        for (int j = 0; j < A17_OT_CELLS; j++) a.out[(u64)j * A17_OT_ROWS + s[h]] = j == 0 ? c[0] : sel(rm, c[j], 0);
        bad |= rm & (1ull ^ lt(k, A17_KEY_INF));
    }
    bad = wred(bad, true);
    if ((threadIdx.x & 31u) == 0) atomicAdd(a.nbad, (unsigned long long)bad);
}

}  // namespace tv_opt_lean

extern "C" {

// Pack N parameters into the 402 SoA cell columns (and the bridge if not null).
// Returns 0, -1 (null), -2 (shape: n, a stride, tile_shift, mont not 0 or 1,
// or an output buffer overlapping another buffer), -3 (hyper words outside
// the lean domain) or a CUDA error code (a pending one is returned at entry,
// a launch error stops the stages). The checks of every entry point below
// follow the same order.
int zkml_tv_opt_lean_pack_dev(const uint32_t* d_w, const uint32_t* d_m, const uint32_t* d_v,
                              const uint32_t* d_g, const unsigned char* d_dmask, const uint32_t* d_c,
                              const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                              uint64_t* d_cols, uint64_t stride, uint64_t* d_bridge, uint64_t bstride,
                              unsigned long long* d_n_bad, uint32_t* d_or_bad, long long n, int mont,
                              cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_w || !d_m || !d_v || !d_g || !d_c || !d_s_t_tiles || !d_cols || !d_n_bad) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(stride, n) || tile_shift > 31 || !mont_ok(mont)) return -2;
    if (d_bridge != nullptr && !stride_ok(bstride, n)) return -2;
    const u128 w4 = (u128)n * 4;
    const Span out[4] = {soa_span(d_cols, stride, n, NCELLS, 8), soa_span(d_bridge, bstride, n, NBRIDGE, 8),
                         span(d_n_bad, 8), span(d_or_bad, 4)};
    const Span in[7] = {span(d_w, w4),       span(d_m, w4), span(d_v, w4),
                        span(d_g, w4),       span(d_dmask, (u128)n), span(d_c, 4),
                        tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    if (!hyper_ok(hyper)) return -3;
    Args a{};
    a.w = d_w;
    a.m = d_m;
    a.v = d_v;
    a.g = d_g;
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = d_cols;
    a.bridge = d_bridge;
    a.cnt = d_n_bad;
    a.or_bad = d_or_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.n = n;
    a.tile_shift = tile_shift;
    fill_hyper(a, hyper);
    const unsigned grid = grid_of(n);
    if (const int rc = launch_pack(grid, stream, a)) return rc;
    if (mont) {
        const dim3 mg(grid, (unsigned)(NCELLS + (d_bridge != nullptr ? NBRIDGE : 0)));
        tv_ol_mont_k<<<mg, TPB, 0, stream>>>(a);
        if (const int rc = launched()) return rc;
    }
    return 0;
}

// Chunk 16, after the pack on the same stream and in the same mode: cells 402
// and 403 (gsm, gpe) of every row from its UnpW cells, MR14 = gsm gpe on the
// gain rows [gain_lo, gain_hi) (gain_lo < gain_hi <= n), and leaf 194 (Pow2E)
// at d_leaves[194 * lstride + i] when d_leaves is not null. d_cols holds 404
// columns. Adds 1 to *d_n_bad per row with an UnpW cell off its domain, E =
// e + 1 - h off [1, 254] or a decayed gain row; with d_leaves, also the
// lookup count of the gain op (as zkml_tv_opt_lean_lookups_gain_dev).
int zkml_tv_opt_lean_gain_dev(uint64_t* d_cols, uint64_t stride, uint64_t* d_bridge, uint64_t bstride,
                              const unsigned char* d_dmask, uint32_t* d_leaves, uint64_t lstride,
                              uint64_t gain_lo, uint64_t gain_hi, unsigned long long* d_n_bad, long long n,
                              int mont, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_cols || !d_bridge || !d_n_bad) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(stride, n) || !stride_ok(bstride, n) || !mont_ok(mont)) return -2;
    if (gain_hi == 0 || !gain_ok(gain_lo, gain_hi, n)) return -2;
    if (d_leaves != nullptr && !stride_ok(lstride, n)) return -2;
    const Span out[4] = {soa_span(d_cols, stride, n, NCELLS_G, 8), soa_span(d_bridge, bstride, n, NBRIDGE, 8),
                         span(d_n_bad, 8), soa_span(d_leaves, lstride, n, NLOOKS_G, 4)};
    const Span in[1] = {span(d_dmask, (u128)n)};
    if (!apart(out, in)) return -2;
    Args a{};
    a.dmask = d_dmask;
    a.cols = d_cols;
    a.bridge = d_bridge;
    a.leaves = d_leaves;
    a.cnt = d_n_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.lstride = lstride;
    a.n = n;
    a.gain_lo = gain_lo;
    a.gain_hi = gain_hi;
    const unsigned grid = grid_of(n);
    if (mont) {
        tv_ol_gain_k<true><<<grid, TPB, 0, stream>>>(a);
    } else {
        tv_ol_gain_k<false><<<grid, TPB, 0, stream>>>(a);
    }
    if (const int rc = launched()) return rc;
    if (d_leaves == nullptr) return 0;
    return mont ? launch_gain_chk<false, true>(grid, stream, a) : launch_gain_chk<false, false>(grid, stream, a);
}

// The 194 lookup leaves per parameter (195 with the gain tie); a leaf off its
// table is 0xFFFFFFFF and adds 1 to *d_n_bad. Fail-closed alone: it also adds
// 1 per non-canonical word it reads (cell or bridge, >= p) and per row off
// the atom domain (c, s_T, dmask; a decayed gain row).
int zkml_tv_opt_lean_lookups_gain_dev(const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                                      uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                                      const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                      uint32_t* d_leaves, uint64_t lstride, unsigned long long* d_n_bad,
                                      long long n, int mont, uint64_t gain_lo, uint64_t gain_hi,
                                      cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_leaves || !d_n_bad) return -1;
    const int rc = check_common(d_cols, stride, d_bridge, bstride, d_c, d_s_t_tiles, tile_shift, hyper, n, mont,
                                gain_lo, gain_hi);
    if (rc != 0) return rc;
    if (!stride_ok(lstride, n)) return -2;
    const bool gain = gain_hi != 0;
    const Span out[2] = {soa_span(d_leaves, lstride, n, gain ? NLOOKS_G : NLOOKS, 4), span(d_n_bad, 8)};
    const Span in[5] = {soa_span(d_cols, stride, n, gain ? NCELLS_G : NCELLS, 8),
                        soa_span(d_bridge, bstride, n, NBRIDGE, 8), span(d_dmask, (u128)n), span(d_c, 4),
                        tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    Args a{};
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = const_cast<uint64_t*>(d_cols);
    a.bridge = const_cast<uint64_t*>(d_bridge);
    a.leaves = d_leaves;
    a.cnt = d_n_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.lstride = lstride;
    a.n = n;
    a.tile_shift = tile_shift;
    a.gain_lo = gain_lo;
    a.gain_hi = gain_hi;
    fill_hyper(a, hyper);
    const unsigned grid = grid_of(n);
    int lrc = mont ? launch_chk<false, true>(grid, stream, a) : launch_chk<false, false>(grid, stream, a);
    if (lrc == 0 && gain) {
        lrc = mont ? launch_gain_chk<false, true>(grid, stream, a) : launch_gain_chk<false, false>(grid, stream, a);
    }
    return lrc;
}

// zkml_tv_opt_lean_lookups_gain_dev with the gain tie off (chunks 0 to 15).
int zkml_tv_opt_lean_lookups_dev(const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                                 uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                                 const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                 uint32_t* d_leaves, uint64_t lstride, unsigned long long* d_n_bad, long long n,
                                 int mont, cudaStream_t stream) {
    return zkml_tv_opt_lean_lookups_gain_dev(d_cols, stride, d_bridge, bstride, d_dmask, d_c, d_s_t_tiles,
                                             tile_shift, hyper, d_leaves, lstride, d_n_bad, n, mont, 0, 0, stream);
}

// The 391 gates (393 with the gain tie), cell and atom canonical form and the
// atom domain; each failure adds 1 to *d_n_bad. Optional per-row outputs
// (caller-initialized): d_row_first (0xFFFFFFFF) gets the first failing gate
// index (atomicMin), d_row_flags (0) gets 1 gate, 2 non-canonical, 4 atom
// domain (atomicOr).
int zkml_tv_opt_lean_check_gain_dev(const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                                    uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                                    const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                    unsigned long long* d_n_bad, uint32_t* d_row_first, uint32_t* d_row_flags,
                                    long long n, int mont, uint64_t gain_lo, uint64_t gain_hi,
                                    cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad) return -1;
    const int rc = check_common(d_cols, stride, d_bridge, bstride, d_c, d_s_t_tiles, tile_shift, hyper, n, mont,
                                gain_lo, gain_hi);
    if (rc != 0) return rc;
    const bool gain = gain_hi != 0;
    const Span out[3] = {span(d_n_bad, 8), span(d_row_first, (u128)n * 4), span(d_row_flags, (u128)n * 4)};
    const Span in[5] = {soa_span(d_cols, stride, n, gain ? NCELLS_G : NCELLS, 8),
                        soa_span(d_bridge, bstride, n, NBRIDGE, 8), span(d_dmask, (u128)n), span(d_c, 4),
                        tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    Args a{};
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = const_cast<uint64_t*>(d_cols);
    a.bridge = const_cast<uint64_t*>(d_bridge);
    a.cnt = d_n_bad;
    a.row_first = d_row_first;
    a.row_flags = d_row_flags;
    a.stride = stride;
    a.bstride = bstride;
    a.n = n;
    a.tile_shift = tile_shift;
    a.gain_lo = gain_lo;
    a.gain_hi = gain_hi;
    fill_hyper(a, hyper);
    const unsigned grid = grid_of(n);
    tv_ol_shape_k<<<grid, TPB, 0, stream>>>(a);
    int lrc = launched();
    if (lrc == 0) lrc = mont ? launch_chk<true, true>(grid, stream, a) : launch_chk<true, false>(grid, stream, a);
    if (lrc == 0 && gain) {
        lrc = mont ? launch_gain_chk<true, true>(grid, stream, a) : launch_gain_chk<true, false>(grid, stream, a);
    }
    return lrc;
}

// zkml_tv_opt_lean_check_gain_dev with the gain tie off (chunks 0 to 15).
int zkml_tv_opt_lean_check_dev(const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                               uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                               const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                               unsigned long long* d_n_bad, uint32_t* d_row_first, uint32_t* d_row_flags,
                               long long n, int mont, cudaStream_t stream) {
    return zkml_tv_opt_lean_check_gain_dev(d_cols, stride, d_bridge, bstride, d_dmask, d_c, d_s_t_tiles, tile_shift,
                                           hyper, d_n_bad, d_row_first, d_row_flags, n, mont, 0, 0, stream);
}

// Zero a counter and the optional reason word (the caller's choice, never
// done inside the pack, lookup or check launches). A pending error is
// returned first, so a reset never hides a failed launch.
int zkml_tv_opt_lean_reset_dev(unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t stream) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad) return -1;
    cudaError_t e = cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), stream);
    if (e == cudaSuccess && d_or_bad) e = cudaMemsetAsync(d_or_bad, 0, sizeof(uint32_t), stream);
    return (int)e;
}

// Zero bytes of a device buffer on the stream (cells, bridge or leaves before
// a reuse). Returns 0, -1 (null), the memset error, or else the pending CUDA
// error, which it does not clear.
int zkml_tv_opt_lean_scrub_dev(void* d_buf, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (d_buf == nullptr) return -1;
    const cudaError_t e = cudaMemsetAsync(d_buf, 0, bytes, stream);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaPeekAtLastError();
}

// B.3 pack of a 2^k-row chunk (n = 2^k, 2 <= n <= 2^19) of form 1 (dense,
// 461 cells, 10 bridge columns) or 2 (tied embedding, 529 cells, 11 bridge
// columns). The gradient leg of row i is the field word N = d_gn[i] (|N| <
// 2^62) at 2^d_geg[i]; form 2 adds the scatter leg d_gns, d_gegs (null in
// form 1). d_node (4 n words, secret) holds the heap: node[n + i] is the
// leaf square of row i, node[x] for 1 <= x < n the Tree output of row x;
// words [2n, 4n) are scratch. Returns as zkml_tv_opt_lean_pack_dev; a cast-in
// refusal sets reason bit 16 (OR_CAST).
int zkml_tv_opt_lean_pack_b3_dev(int form, const uint32_t* d_w, const uint32_t* d_m, const uint32_t* d_v,
                                 const uint64_t* d_gn, const int* d_geg, const uint64_t* d_gns,
                                 const int* d_gegs, const unsigned char* d_dmask, const uint32_t* d_c,
                                 const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                 uint64_t* d_cols, uint64_t stride, uint64_t* d_bridge, uint64_t bstride,
                                 uint32_t* d_node, unsigned long long* d_n_bad, uint32_t* d_or_bad, long long n,
                                 int mont, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_w || !d_m || !d_v || !d_gn || !d_geg || !d_c || !d_s_t_tiles || !d_cols || !d_node || !d_n_bad)
        return -1;
    if (form == 2 && (!d_gns || !d_gegs)) return -1;
    if ((form != 1 && form != 2) || (form == 1 && (d_gns || d_gegs))) return -2;
    if (n < 2 || n > MAX_N || (n & (n - 1)) != 0 || !stride_ok(stride, n) || tile_shift > 31 || !mont_ok(mont))
        return -2;
    if (d_bridge != nullptr && !stride_ok(bstride, n)) return -2;
    const int nc = form == 1 ? ncells_f<1>() : ncells_f<2>();
    const int nb = form == 1 ? nbridge_f<1>() : nbridge_f<2>();
    const u128 w4 = (u128)n * 4, w8 = (u128)n * 8;
    const Span out[5] = {soa_span(d_cols, stride, n, nc, 8), soa_span(d_bridge, bstride, n, nb, 8),
                         span(d_node, w4 * 4), span(d_n_bad, 8), span(d_or_bad, 4)};
    const Span in[10] = {span(d_w, w4),   span(d_m, w4),   span(d_v, w4),    span(d_gn, w8),
                         span(d_geg, w4), span(d_gns, w8), span(d_gegs, w4), span(d_dmask, (u128)n),
                         span(d_c, 4),    tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    if (!hyper_ok(hyper)) return -3;
    Args a{};
    a.w = d_w;
    a.m = d_m;
    a.v = d_v;
    a.gn = d_gn;
    a.geg = d_geg;
    a.gns = d_gns;
    a.gegs = d_gegs;
    a.node = d_node;
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = d_cols;
    a.bridge = d_bridge;
    a.cnt = d_n_bad;
    a.or_bad = d_or_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.n = n;
    a.tile_shift = tile_shift;
    fill_hyper(a, hyper);
    int k = 0;
    while ((1ll << k) < n) k++;
    const unsigned grid = grid_of(n);
    const int rc = form == 1 ? launch_pack_b3<1>(grid, stream, a, k) : launch_pack_b3<2>(grid, stream, a, k);
    if (rc != 0) return rc;
    if (mont) {
        const dim3 mg(grid, (unsigned)(nc + (d_bridge != nullptr ? nb : 0)));
        if (form == 1) {
            tv_ol_mont_b3_k<1><<<mg, TPB, 0, stream>>>(a);
        } else {
            tv_ol_mont_b3_k<2><<<mg, TPB, 0, stream>>>(a);
        }
        if (const int rc2 = launched()) return rc2;
    }
    return 0;
}

// Copy the heap root node[1] (1 FP32 word, secret) of a packed B.3 chunk to
// d_root on the stream; no host copy. Returns 0, -1 (null), -2 (overlap) or
// a CUDA error (a pending one first, not cleared).
int zkml_tv_opt_lean_b3_root_dev(const uint32_t* d_node, uint32_t* d_root, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_node || !d_root) return -1;
    if (overlap(span(d_node + 1, 4), span(d_root, 4))) return -2;
    const cudaError_t e = cudaMemcpyAsync(d_root, d_node + 1, 4, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return (int)e;
    return launched();
}

// The lookup leaves of a B.3 record (220 dense, 251 embedding), as
// zkml_tv_opt_lean_lookups_dev with the gain tie off.
int zkml_tv_opt_lean_lookups_b3_dev(int form, const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                                    uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                                    const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                    uint32_t* d_leaves, uint64_t lstride, unsigned long long* d_n_bad,
                                    long long n, int mont, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_leaves || !d_n_bad) return -1;
    const int rc = check_common(d_cols, stride, d_bridge, bstride, d_c, d_s_t_tiles, tile_shift, hyper, n, mont,
                                0, 0);
    if (rc != 0) return rc;
    if ((form != 1 && form != 2) || !stride_ok(lstride, n)) return -2;
    const int nc = form == 1 ? ncells_f<1>() : ncells_f<2>();
    const int nb = form == 1 ? nbridge_f<1>() : nbridge_f<2>();
    const int nl = form == 1 ? nlooks_f<1>() : nlooks_f<2>();
    const Span out[2] = {soa_span(d_leaves, lstride, n, nl, 4), span(d_n_bad, 8)};
    const Span in[5] = {soa_span(d_cols, stride, n, nc, 8), soa_span(d_bridge, bstride, n, nb, 8),
                        span(d_dmask, (u128)n), span(d_c, 4), tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    Args a{};
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = const_cast<uint64_t*>(d_cols);
    a.bridge = const_cast<uint64_t*>(d_bridge);
    a.leaves = d_leaves;
    a.cnt = d_n_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.lstride = lstride;
    a.n = n;
    a.tile_shift = tile_shift;
    fill_hyper(a, hyper);
    const unsigned grid = grid_of(n);
    if (form == 1) return mont ? launch_chk_b3<1, false, true>(grid, stream, a)
                               : launch_chk_b3<1, false, false>(grid, stream, a);
    return mont ? launch_chk_b3<2, false, true>(grid, stream, a) : launch_chk_b3<2, false, false>(grid, stream, a);
}

// The gates of a B.3 record (437 dense, 497 embedding), cell and atom
// canonical form and the atom domain, as zkml_tv_opt_lean_check_dev.
int zkml_tv_opt_lean_check_b3_dev(int form, const uint64_t* d_cols, uint64_t stride, const uint64_t* d_bridge,
                                  uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                                  const int* d_s_t_tiles, uint32_t tile_shift, TvOptLeanHyper hyper,
                                  unsigned long long* d_n_bad, uint32_t* d_row_first, uint32_t* d_row_flags,
                                  long long n, int mont, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_n_bad) return -1;
    const int rc = check_common(d_cols, stride, d_bridge, bstride, d_c, d_s_t_tiles, tile_shift, hyper, n, mont,
                                0, 0);
    if (rc != 0) return rc;
    if (form != 1 && form != 2) return -2;
    const int nc = form == 1 ? ncells_f<1>() : ncells_f<2>();
    const int nb = form == 1 ? nbridge_f<1>() : nbridge_f<2>();
    const Span out[3] = {span(d_n_bad, 8), span(d_row_first, (u128)n * 4), span(d_row_flags, (u128)n * 4)};
    const Span in[5] = {soa_span(d_cols, stride, n, nc, 8), soa_span(d_bridge, bstride, n, nb, 8),
                        span(d_dmask, (u128)n), span(d_c, 4), tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    Args a{};
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.cols = const_cast<uint64_t*>(d_cols);
    a.bridge = const_cast<uint64_t*>(d_bridge);
    a.cnt = d_n_bad;
    a.row_first = d_row_first;
    a.row_flags = d_row_flags;
    a.stride = stride;
    a.bstride = bstride;
    a.n = n;
    a.tile_shift = tile_shift;
    fill_hyper(a, hyper);
    const unsigned grid = grid_of(n);
    if (form == 1) {
        tv_ol_shape_b3_k<1><<<grid, TPB, 0, stream>>>(a);
    } else {
        tv_ol_shape_b3_k<2><<<grid, TPB, 0, stream>>>(a);
    }
    if (const int lrc = launched()) return lrc;
    if (form == 1) return mont ? launch_chk_b3<1, true, true>(grid, stream, a)
                               : launch_chk_b3<1, true, false>(grid, stream, a);
    return mont ? launch_chk_b3<2, true, true>(grid, stream, a) : launch_chk_b3<2, true, false>(grid, stream, a);
}

// A17 chunk cells of n_tiles tiles of 2^tile_shift rows: sel, gap_lo and
// gap_hi (1 word per row each), the amax slice (amax_c, u64) and its copy
// (amax_o, u32), 1 word per tile. d_nbad grows if a key is off finite.
// Returns 0, -1 (null), -2 (shape or overlap) or a CUDA error.
int zkml_tv_a17_chunk_dev(const uint32_t* d_w, uint32_t tile_shift, uint32_t n_tiles, uint64_t* d_sel,
                          uint64_t* d_lo, uint64_t* d_hi, uint64_t* d_amax_c, uint32_t* d_amax_o,
                          unsigned long long* d_nbad, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_w || !d_sel || !d_lo || !d_hi || !d_amax_c || !d_amax_o || !d_nbad) return -1;
    if (tile_shift < 5 || tile_shift > 19 || n_tiles == 0 || n_tiles > 65535) return -2;
    const u128 n = (u128)n_tiles << tile_shift;
    if (n > (u128)MAX_N) return -2;
    const Span out[6] = {span(d_sel, n * 8),          span(d_lo, n * 8),          span(d_hi, n * 8),
                         span(d_amax_c, n_tiles * 8ull), span(d_amax_o, n_tiles * 4ull), span(d_nbad, 8)};
    const Span in[1] = {span(d_w, n * 4)};
    if (!apart(out, in)) return -2;
    A17ChunkArgs a{d_w, d_sel, d_lo, d_hi, d_amax_c, d_amax_o, d_nbad, tile_shift, 0};
    tv_a17_chunk_k<<<n_tiles, TPB, 0, stream>>>(a);
    return launched();
}

// Patch trees j_lo and j_hi (ostride leaves each) of a range fold whose 2
// A17 gap lookups were folded with key 0: the index pass (d_idx set, d_out
// null) adds the key (NONE off the table); the leaf pass (d_out set, d_idx
// null) subtracts it from q0. d_nbad += keys off [0, 2^24). Returns 0, -1,
// -2 or a CUDA error.
int zkml_tv_a17_rgfix_dev(const uint64_t* d_lo, const uint64_t* d_hi, uint64_t* d_out, uint32_t* d_idx,
                          uint64_t ostride, uint32_t j_lo, uint32_t j_hi, unsigned long long* d_nbad, long long n,
                          cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_lo || !d_hi || !d_nbad || (d_out == nullptr) == (d_idx == nullptr)) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(ostride, n) || j_lo == j_hi || j_lo > 4095 || j_hi > 4095) return -2;
    const u128 hi_tree = (u128)(j_lo > j_hi ? j_lo : j_hi) * ostride + (u128)n;
    const Span out[2] = {d_out ? span(d_out, hi_tree * 48) : span(d_idx, hi_tree * 4), span(d_nbad, 8)};
    const Span in[2] = {span(d_lo, (u128)n * 8), span(d_hi, (u128)n * 8)};
    if (!apart(out, in)) return -2;
    A17RgArgs a{d_lo, d_hi, d_out, d_idx, d_nbad, ostride, j_lo, j_hi, n};
    tv_a17_rgfix_k<<<grid_of(n), TPB, 0, stream>>>(a);
    return launched();
}

// The 11 A17 O_tail cell columns (2048 words each, column j at d_out + 2048 j)
// from the 2048 slot amax words, the public T_ST column and the public tensor
// map (255: no tensor; else < ntensor <= 64). d_nbad += real amax off finite.
// Returns 0, -1, -2 or a CUDA error.
int zkml_tv_a17_otail_dev(const uint32_t* d_amax, const int* d_st, const unsigned char* d_map, uint32_t ntensor,
                          uint64_t* d_out, unsigned long long* d_nbad, cudaStream_t stream) {
    using namespace tv_opt_lean;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_amax || !d_st || !d_map || !d_out || !d_nbad) return -1;
    if (ntensor == 0 || ntensor > 64) return -2;
    const Span out[2] = {span(d_out, (u128)A17_OT_CELLS * A17_OT_ROWS * 8), span(d_nbad, 8)};
    const Span in[3] = {span(d_amax, A17_OT_ROWS * 4), span(d_st, A17_OT_ROWS * 4), span(d_map, A17_OT_ROWS)};
    if (!apart(out, in)) return -2;
    A17OtArgs a{d_amax, d_out, d_st, d_map, d_nbad, ntensor, 0};
    tv_a17_ot_k<<<1, A17_OT_TPB, 0, stream>>>(a);
    return launched();
}

}  // extern "C"

// =========================================================================================
#ifdef TV_OPT_LEAN_PACK_MAIN

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace tv_opt_lean;

long long g_ok = 0, g_bad = 0;
bool g_no_plant = false;  // --no-plant: no planted CUDA errors (memcheck counts them)

void check(bool ok, int line, const char* fmt, ...) {
    if (ok) {
        ++g_ok;
        return;
    }
    if (++g_bad <= 60) {
        va_list ap;
        va_start(ap, fmt);
        printf("OL_CUDA FAIL line=%d ", line);
        vprintf(fmt, ap);
        printf("\n");
        va_end(ap);
    }
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            printf("OL_CUDA CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_));       \
            exit(2);                                                                           \
        }                                                                                      \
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
    void up(const T* h, size_t cnt) { CK(cudaMemcpy(p, h, cnt * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct Sha256 {
    uint32_t st[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t blen = 0;
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    static uint32_t ror(uint32_t x, unsigned k) { return (x >> k) | (x << (32 - k)); }
    Sha256() {
        const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        memcpy(st, iv, sizeof(iv));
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
    void update(const uint8_t* data, size_t len) {
        bitlen += (uint64_t)len * 8ull;
        if (blen) {
            const size_t take = std::min(len, 64 - blen);
            memcpy(buf + blen, data, take);
            blen += take;
            data += take;
            len -= take;
            if (blen == 64) {
                block(buf);
                blen = 0;
            }
        }
        while (len >= 64) {
            block(data);
            data += 64;
            len -= 64;
        }
        if (len) {
            memcpy(buf, data, len);
            blen = len;
        }
    }
    void digest(uint8_t out[32]) {
        buf[blen++] = 0x80u;
        if (blen > 56) {
            memset(buf + blen, 0, 64 - blen);
            block(buf);
            blen = 0;
        }
        memset(buf + blen, 0, 56 - blen);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
        block(buf);
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[4 * i + j] = (uint8_t)(st[i] >> (24 - 8 * j));
    }
};
constexpr uint32_t Sha256::K[64];

std::string hex(const uint8_t* p, size_t n) {
    std::string s;
    char b[3];
    for (size_t i = 0; i < n; i++) {
        snprintf(b, 3, "%02x", p[i]);
        s += b;
    }
    return s;
}

void sha256(const void* p, size_t n, uint8_t out[32]) {
    Sha256 h;
    h.update((const uint8_t*)p, n);
    h.digest(out);
}

// SHA-256 over the SHA-256 of each column (LE, `width` bytes a cell).
std::string colwise(const void* soa, size_t ncols, size_t nrows, size_t width) {
    std::vector<uint8_t> digs(ncols * 32);
    const unsigned nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; t++) {
        th.emplace_back([&, t] {
            for (size_t j = t; j < ncols; j += nt)
                sha256((const uint8_t*)soa + j * nrows * width, nrows * width, &digs[j * 32]);
        });
    }
    for (auto& x : th) x.join();
    uint8_t out[32];
    sha256(digs.data(), digs.size(), out);
    return hex(out, 32);
}

u64 hmul(u64 a, u64 b) { return (u64)((unsigned __int128)a * b % P); }
u64 hmont(u64 x) { return hmul(x, R64); }

// ---- KAT file (written by the reference exporter ol_kat)

constexpr int ROWW = NCELLS + NBRIDGE + NLOOKS;          // 606 words per expected row
constexpr int FROW = NCELLS + NBRIDGE;                   // 412 words per forged row
constexpr int ROWG = NCELLS_G + NBRIDGE + NLOOKS_G + 2;  // 611 words per gain row
constexpr int FROWG = NCELLS_G + NBRIDGE;                // 414 words per forged gain row

// Kinds: 0 full, 1 digest, 2 forged, 3 sweep; chunk 16 (gain tie): 4 full,
// 5 forged, 6 digest.
struct Group {
    uint32_t kind = 0, n = 0, tile_shift = 0, c = 0;
    uint64_t gain_lo = 0, gain_hi = 0;
    bool gain() const { return gain_hi != 0; }
    TvOptLeanHyper h{};
    std::vector<int> tiles;
    std::vector<uint32_t> w, m, v, g, ok;
    std::vector<unsigned char> dm;
    std::vector<u64> exp;
    std::vector<u64> rowhash;
    uint8_t dig[3][32] = {};
    std::vector<uint32_t> verdict;
};

struct Rd {
    std::vector<uint8_t> b;
    size_t at = 0;
    void need(size_t k) {
        if (at + k > b.size()) {
            printf("OL_CUDA KAT truncated at %zu\n", at);
            exit(2);
        }
    }
    uint32_t u32_() {
        need(4);
        uint32_t x;
        memcpy(&x, &b[at], 4);
        at += 4;
        return x;
    }
    void raw(void* p, size_t k) {
        need(k);
        memcpy(p, &b[at], k);
        at += k;
    }
};

std::vector<Group> load(const char* path, std::string& file_sha) {
    Rd r;
    FILE* f = fopen(path, "rb");
    if (!f) {
        printf("OL_CUDA cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    r.b.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(r.b.data(), 1, r.b.size(), f) != r.b.size()) exit(2);
    fclose(f);
    uint8_t d[32];
    sha256(r.b.data(), r.b.size(), d);
    file_sha = hex(d, 32);
    char magic[8];
    r.raw(magic, 8);
    if (memcmp(magic, "TVOLKAT2", 8) != 0) {
        printf("OL_CUDA bad KAT magic\n");
        exit(2);
    }
    const uint32_t ng = r.u32_();
    std::vector<Group> gs(ng);
    for (auto& G : gs) {
        G.kind = r.u32_();
        G.n = r.u32_();
        G.tile_shift = r.u32_();
        const uint32_t nt = r.u32_();
        G.c = r.u32_();
        uint32_t hw[8];
        for (auto& x : hw) x = r.u32_();
        G.h = TvOptLeanHyper{hw[0], hw[1], hw[2], hw[3], hw[4], hw[5], hw[6], hw[7]};
        if (G.kind >= 4) {
            G.gain_lo = r.u32_();
            G.gain_hi = r.u32_();
        }
        G.tiles.resize(nt);
        for (auto& t : G.tiles) t = (int)r.u32_();
        for (uint32_t i = 0; i < G.n; i++) {
            G.w.push_back(r.u32_());
            G.m.push_back(r.u32_());
            G.v.push_back(r.u32_());
            G.g.push_back(r.u32_());
            G.dm.push_back((unsigned char)r.u32_());
            G.ok.push_back(r.u32_());
        }
        if (G.kind == 0) {
            size_t nok = 0;
            for (auto o : G.ok) nok += o;
            G.exp.resize(nok * ROWW);
            r.raw(G.exp.data(), G.exp.size() * 8);
        } else if (G.kind == 1 || G.kind == 6) {
            G.rowhash.resize(G.n);
            r.raw(G.rowhash.data(), G.n * 8ull);
            r.raw(G.dig, sizeof(G.dig));
        } else if (G.kind == 4) {
            G.exp.resize((size_t)G.n * ROWG);
            r.raw(G.exp.data(), G.exp.size() * 8);
        } else if (G.kind == 2 || G.kind == 3 || G.kind == 5) {
            G.exp.resize((size_t)G.n * (G.kind == 5 ? FROWG : FROW));
            r.raw(G.exp.data(), G.exp.size() * 8);
            G.verdict.resize((size_t)G.n * 5);
            r.raw(G.verdict.data(), G.verdict.size() * 4);
        } else {
            printf("OL_CUDA KAT kind %u unknown\n", G.kind);
            exit(2);
        }
    }
    if (r.at != r.b.size()) {
        printf("OL_CUDA KAT trailing bytes\n");
        exit(2);
    }
    return gs;
}

// ---- Device buffers and runners

// Counters: 0 pack, 1 lookups, 2 gates, 3 gain tie.
struct Bufs {
    long long n;
    int nc, nl;
    Dev<uint32_t> w, m, v, g, c;
    Dev<unsigned char> dm;
    Dev<int> tiles;
    Dev<u64> cols, bridge;
    Dev<uint32_t> leaves, row_first, row_flags, orb;
    Dev<unsigned long long> cnt;
    Bufs(long long n_, size_t nt, bool gain = false)
        : n(n_), nc(gain ? NCELLS_G : NCELLS), nl(gain ? NLOOKS_G : NLOOKS), w(n_), m(n_), v(n_), g(n_), c(1),
          dm(n_), tiles(nt), cols((size_t)nc * n_), bridge((size_t)NBRIDGE * n_), leaves((size_t)nl * n_),
          row_first(n_), row_flags(n_), orb(1), cnt(4) {}
    void upload(const Group& G) {
        w.up(G.w.data(), G.n);
        m.up(G.m.data(), G.n);
        v.up(G.v.data(), G.n);
        g.up(G.g.data(), G.n);
        dm.up(G.dm.data(), G.n);
        c.up(&G.c, 1);
        tiles.up(G.tiles.data(), G.tiles.size());
    }
    unsigned long long counter(int k) {
        unsigned long long x;
        CK(cudaMemcpy(&x, cnt.p + k, 8, cudaMemcpyDeviceToHost));
        return x;
    }
    void zero_counters() {
        CK(cudaMemset(cnt.p, 0, 4 * sizeof(unsigned long long)));
        CK(cudaMemset(orb.p, 0, 4));
    }
};

int run_pack(Bufs& b, const Group& G, int mont, u64* cols, u64* bridge) {
    return zkml_tv_opt_lean_pack_dev(b.w.p, b.m.p, b.v.p, b.g.p, b.dm.p, b.c.p, b.tiles.p, G.tile_shift, G.h, cols,
                                     (u64)b.n, bridge, (u64)b.n, b.cnt.p + 0, b.orb.p, b.n, mont, 0);
}
// Chunks 0 to 15 go through the plain entry points, chunk 16 the gain ones.
int run_look(Bufs& b, const Group& G, int mont, const u64* cols, const u64* bridge, uint32_t* leaves = nullptr) {
    uint32_t* const lv = leaves != nullptr ? leaves : b.leaves.p;
    if (!G.gain())
        return zkml_tv_opt_lean_lookups_dev(cols, (u64)b.n, bridge, (u64)b.n, b.dm.p, b.c.p, b.tiles.p,
                                            G.tile_shift, G.h, lv, (u64)b.n, b.cnt.p + 1, b.n, mont, 0);
    return zkml_tv_opt_lean_lookups_gain_dev(cols, (u64)b.n, bridge, (u64)b.n, b.dm.p, b.c.p, b.tiles.p,
                                             G.tile_shift, G.h, lv, (u64)b.n, b.cnt.p + 1, b.n, mont, G.gain_lo,
                                             G.gain_hi, 0);
}
int run_chk(Bufs& b, const Group& G, int mont, const u64* cols, const u64* bridge, bool rows) {
    if (rows) {
        b.row_first.fill(0xFF);
        b.row_flags.fill(0);
    }
    uint32_t* const rf = rows ? b.row_first.p : nullptr;
    uint32_t* const fl = rows ? b.row_flags.p : nullptr;
    if (!G.gain())
        return zkml_tv_opt_lean_check_dev(cols, (u64)b.n, bridge, (u64)b.n, b.dm.p, b.c.p, b.tiles.p,
                                          G.tile_shift, G.h, b.cnt.p + 2, rf, fl, b.n, mont, 0);
    return zkml_tv_opt_lean_check_gain_dev(cols, (u64)b.n, bridge, (u64)b.n, b.dm.p, b.c.p, b.tiles.p, G.tile_shift,
                                           G.h, b.cnt.p + 2, rf, fl, b.n, mont, G.gain_lo, G.gain_hi, 0);
}
int run_gain(Bufs& b, const Group& G, int mont, u64* cols, u64* bridge, uint32_t* leaves) {
    return zkml_tv_opt_lean_gain_dev(cols, (u64)b.n, bridge, (u64)b.n, b.dm.p, leaves, (u64)b.n, G.gain_lo,
                                     G.gain_hi, b.cnt.p + 3, b.n, mont, 0);
}
// Pack, the gain tie (chunk 16), lookups and gates; the first nonzero rc.
int pipeline(Bufs& b, const Group& G, int mont, u64* cols, u64* bridge, uint32_t* leaves, bool rows) {
    int rc = run_pack(b, G, mont, cols, bridge);
    if (rc == 0 && G.gain()) rc = run_gain(b, G, mont, cols, bridge, nullptr);
    if (rc == 0) rc = run_look(b, G, mont, cols, bridge, leaves);
    if (rc == 0) rc = run_chk(b, G, mont, cols, bridge, rows);
    return rc;
}
// A non-sticky launch error (invalid block size), left pending.
int bad_launch() {
    tv_ol_plant_k<<<1, 2048>>>();
    return (int)cudaPeekAtLastError();
}

struct Stats {
    long long rows = 0, cells = 0, cell_bad = 0, bridge_bad = 0, leaf_bad = 0, gate_err = 0, look_err = 0;
    long long refused_rows = 0, refused_ok = 0, mont_rows = 0;
};

void kat_group(const Group& G, size_t gi, Stats& S) {
    Bufs b(G.n, G.tiles.size());
    b.upload(G);
    uint32_t nref = 0;
    for (auto o : G.ok) nref += (o == 0);
    for (int mont = 0; mont < 2; mont++) {
        b.zero_counters();
        b.cols.fill(0xA5);
        b.bridge.fill(0xA5);
        CHECK(run_pack(b, G, mont, b.cols.p, b.bridge.p) == 0, "group %zu pack launch", gi);
        CK(cudaDeviceSynchronize());
        const unsigned long long nb = b.counter(0);
        CHECK(nb == nref, "group %zu mont %d n_bad %llu want %u", gi, mont, nb, nref);
        if (nref == G.n) {
            if (mont == 0) {
                S.refused_rows += G.n;
                S.refused_ok += (nb == nref) ? G.n : 0;
            }
            continue;
        }
        CHECK(nref == 0, "group %zu mixes refused and packed rows", gi);
        CHECK(run_look(b, G, mont, b.cols.p, b.bridge.p) == 0, "group %zu lookups launch", gi);
        CHECK(run_chk(b, G, mont, b.cols.p, b.bridge.p, true) == 0, "group %zu check launch", gi);
        CK(cudaDeviceSynchronize());
        const auto cols = b.cols.down(), bridge = b.bridge.down();
        const auto leaves = b.leaves.down(), rf = b.row_first.down(), fl = b.row_flags.down();
        long long cb = 0, bb = 0, lb = 0, rowbad = 0;
        for (uint32_t r = 0; r < G.n; r++) {
            const u64* e = &G.exp[(size_t)r * ROWW];
            for (int j = 0; j < NCELLS; j++) {
                const u64 want = mont ? hmont(e[j]) : e[j];
                const u64 got = cols[(size_t)j * G.n + r];
                if (got != want) {
                    if (++cb <= 6)
                        printf("  group %zu mont %d row %u cell %d got %016llx want %016llx\n", gi, mont, r, j,
                               (unsigned long long)got, (unsigned long long)want);
                }
            }
            for (int k = 0; k < NBRIDGE; k++) {
                const u64 want = mont ? hmont(e[NCELLS + k]) : e[NCELLS + k];
                if (bridge[(size_t)k * G.n + r] != want) ++bb;
            }
            for (int j = 0; j < NLOOKS; j++) {
                const uint32_t got = leaves[(size_t)j * G.n + r];
                if ((u64)got != e[NCELLS + NBRIDGE + j]) {
                    if (++lb <= 6)
                        printf("  group %zu mont %d row %u leaf %d got %08x want %08llx\n", gi, mont, r, j, got,
                               (unsigned long long)e[NCELLS + NBRIDGE + j]);
                }
            }
            rowbad += (rf[r] != NONE) || (fl[r] != 0);
        }
        const unsigned long long ge = b.counter(2), le = b.counter(1);
        CHECK(cb == 0, "group %zu mont %d cell mismatches %lld", gi, mont, cb);
        CHECK(bb == 0, "group %zu mont %d bridge mismatches %lld", gi, mont, bb);
        CHECK(lb == 0, "group %zu mont %d leaf mismatches %lld", gi, mont, lb);
        CHECK(ge == 0 && rowbad == 0, "group %zu mont %d gate errors %llu rows %lld", gi, mont, ge, rowbad);
        CHECK(le == 0, "group %zu mont %d failing leaves %llu", gi, mont, le);
        S.cell_bad += cb;
        S.bridge_bad += bb;
        S.leaf_bad += lb;
        S.gate_err += (long long)ge;
        S.look_err += (long long)le;
        if (mont == 0) {
            S.rows += G.n;
            S.cells += (long long)G.n * NCELLS;
        } else {
            S.mont_rows += G.n;
        }
    }
}

// Chunk-16 gain rows (kind 4): pack, gain tie, lookups and gates against the
// reference in both forms; MR14 on gain rows against gain_fp32_to_field.
struct GStats {
    long long rows = 0, gain_rows = 0, field_eq = 0, cell_bad = 0, bridge_bad = 0, leaf_bad = 0, errs = 0;
    long long leaf194_bad = 0;
    int controls = 0;
};

void gain_kat_group(const Group& G, size_t gi, GStats& S) {
    const size_t n = G.n;
    Bufs b(n, G.tiles.size(), true);
    b.upload(G);
    for (int mont = 0; mont < 2; mont++) {
        b.zero_counters();
        b.cols.fill(0xA5);
        b.bridge.fill(0xA5);
        b.leaves.fill(0xA5);
        CHECK(pipeline(b, G, mont, b.cols.p, b.bridge.p, b.leaves.p, true) == 0, "gain group %zu mont %d launches",
              gi, mont);
        CK(cudaDeviceSynchronize());
        const auto cols = b.cols.down(), bridge = b.bridge.down();
        const auto leaves = b.leaves.down(), rf = b.row_first.down(), fl = b.row_flags.down();
        long long cb = 0, bb = 0, lb = 0, rowbad = 0, ng = 0, feq = 0;
        for (size_t r = 0; r < n; r++) {
            const u64* e = &G.exp[r * ROWG];
            for (int j = 0; j < NCELLS_G; j++) {
                const u64 want = mont ? hmont(e[j]) : e[j];
                const u64 got = cols[(size_t)j * n + r];
                if (got != want && ++cb <= 6)
                    printf("  gain group %zu mont %d row %zu cell %d got %016llx want %016llx\n", gi, mont, r, j,
                           (unsigned long long)got, (unsigned long long)want);
            }
            for (int k = 0; k < NBRIDGE; k++) {
                const u64 want = mont ? hmont(e[NCELLS_G + k]) : e[NCELLS_G + k];
                bb += bridge[(size_t)k * n + r] != want;
            }
            for (int j = 0; j < NLOOKS_G; j++) lb += (u64)leaves[(size_t)j * n + r] != e[NCELLS_G + NBRIDGE + j];
            const u64* gind = e + NCELLS_G + NBRIDGE + NLOOKS_G;
            if (r >= G.gain_lo && r < G.gain_hi) {
                ng++;
                const u64 field = bridge[(size_t)BR_FIELD * n + r];
                feq += field == (mont ? gind[1] : gind[0]) && gind[1] == hmont(gind[0]);
            }
            rowbad += rf[r] != NONE || fl[r] != 0;
        }
        const unsigned long long pk = b.counter(0), le = b.counter(1), ge = b.counter(2), gk = b.counter(3);
        CHECK(cb == 0 && bb == 0 && lb == 0, "gain group %zu mont %d mismatches cells %lld bridge %lld leaves %lld", gi,
              mont, cb, bb, lb);
        CHECK(ng > 0 && feq == ng, "gain group %zu mont %d gain field %lld of %lld", gi, mont, feq, ng);
        CHECK(pk == 0 && le == 0 && ge == 0 && gk == 0 && rowbad == 0,
              "gain group %zu mont %d counters pack %llu look %llu gate %llu gain %llu rows %lld", gi, mont, pk, le, ge,
              gk, rowbad);
        S.cell_bad += cb;
        S.bridge_bad += bb;
        S.leaf_bad += lb;
        S.errs += (long long)(pk + le + ge + gk) + rowbad;
        S.field_eq += feq;
        if (mont == 0) {
            S.rows += (long long)n;
            S.gain_rows += ng;
        }
    }
    {  // gain_dev alone writes leaf 194 (Pow2E)
        Dev<uint32_t> lv((size_t)NLOOKS_G * n);
        lv.fill(0xA5);
        b.zero_counters();
        CHECK(run_pack(b, G, 0, b.cols.p, b.bridge.p) == 0 && run_gain(b, G, 0, b.cols.p, b.bridge.p, lv.p) == 0,
              "gain group %zu gain_dev with leaves", gi);
        CK(cudaDeviceSynchronize());
        const auto l = lv.down();
        long long bad = 0;
        for (size_t r = 0; r < n; r++)
            bad += (u64)l[(size_t)NLOOKS * n + r] != G.exp[r * ROWG + NCELLS_G + NBRIDGE + NLOOKS];
        CHECK(bad == 0 && b.counter(3) == 0, "gain group %zu gain_dev leaf 194 mismatches %lld", gi, bad);
        S.leaf194_bad += bad;
    }
    {  // control: a decayed gain row is refused by the gain kernel, lookups and gates
        std::vector<unsigned char> dm = G.dm;
        const size_t x = (size_t)G.gain_lo;
        dm[x] = 1;
        b.dm.up(dm.data(), n);
        b.zero_counters();
        CHECK(pipeline(b, G, 0, b.cols.p, b.bridge.p, b.leaves.p, true) == 0, "decayed gain row launches");
        CK(cudaDeviceSynchronize());
        const auto fl = b.row_flags.down();
        const unsigned long long gk = b.counter(3), le = b.counter(1), ge = b.counter(2);
        const bool ok = gk == 1 && le >= 1 && ge >= 1 && (fl[x] & RF_DOMAIN) != 0;
        printf("[M] control c16 decayed gain row %zu: gain_dev n_bad=%llu lookups n_bad=%llu check n_bad=%llu "
               "atom_domain=%d verdict=%s\n",
               x, gk, le, ge, (fl[x] & RF_DOMAIN) != 0, ok ? "REFUSED" : "ACCEPTED");
        CHECK(ok, "decayed gain row control");
        S.controls += ok;
        b.dm.up(G.dm.data(), n);
    }
}

// Forged records (kind 2, kind 5 with the gain tie) and the mutation sweep
// (kind 3): GPU verdict and first refusal against the reference.
struct FStats {
    long long rows = 0, ref_refused = 0, ref_accepted = 0, verdict_bad = 0, site_bad = 0;
    int controls_refused = 0, c16_controls = 0, look_alone = 0;
};

const char* c16_label(uint32_t label) {
    switch (label) {
        case 7: return "BR_FIELD bit flip, gain row";
        case 8: return "gsm bit flip, gain row";
        case 9: return "gpe bit flip, gain row of +0.0 (gsm 0)";
        case 10: return "gpe bit flip, decayed row";
        case 11: return "BR_FIELD bit flip, decayed row";
        case 12: return "A11 field on a gain row";
        case 13: return "gsm bit flip with a matching BR_FIELD";
        case 14: return "gsm bit flip, padding row";
        case 15: return "gpe bit flip, gain row (gsm != 0)";
        default: return nullptr;
    }
}

void forged_group(const Group& G, size_t gi, FStats& S) {
    const size_t n = G.n;
    const bool gain = G.gain();
    const int nc = gain ? NCELLS_G : NCELLS, nl = gain ? NLOOKS_G : NLOOKS, fw = nc + NBRIDGE;
    Bufs b(n, G.tiles.size(), gain);
    b.upload(G);
    std::vector<u64> cols((size_t)nc * n), bridge((size_t)NBRIDGE * n);
    for (size_t r = 0; r < n; r++) {
        for (int j = 0; j < nc; j++) cols[(size_t)j * n + r] = G.exp[r * fw + j];
        for (int k = 0; k < NBRIDGE; k++) bridge[(size_t)k * n + r] = G.exp[r * fw + nc + k];
    }
    b.cols.up(cols.data(), cols.size());
    b.bridge.up(bridge.data(), bridge.size());
    b.zero_counters();
    CHECK(run_look(b, G, 0, b.cols.p, b.bridge.p) == 0, "forged %zu lookups launch", gi);
    CHECK(run_chk(b, G, 0, b.cols.p, b.bridge.p, true) == 0, "forged %zu check launch", gi);
    CK(cudaDeviceSynchronize());
    const auto leaves = b.leaves.down(), rf = b.row_first.down(), fl = b.row_flags.down();
    const unsigned long long gerr = b.counter(2), lerr = b.counter(1);
    for (size_t r = 0; r < n; r++) {
        const uint32_t* vd = &G.verdict[r * 5];
        int first_leaf = -1, nfail = 0, fail_lo = 1 << 30, fail_hi = -1;
        for (int j = 0; j < nl; j++) {
            if (leaves[(size_t)j * n + r] == NONE) {
                if (first_leaf < 0) first_leaf = j;
                nfail++;
                fail_lo = std::min(fail_lo, j);
                fail_hi = std::max(fail_hi, j);
            }
        }
        const bool gpu_refused = fl[r] != 0 || nfail > 0;
        const bool ref_refused = vd[0] == 1;
        S.rows++;
        (ref_refused ? S.ref_refused : S.ref_accepted)++;
        if (gpu_refused != ref_refused) {
            if (++S.verdict_bad <= 8)
                printf("  forged %zu row %zu label %u gpu %d ref %d flags %u first_gate %u first_leaf %d\n", gi, r,
                       vd[4], gpu_refused, ref_refused, fl[r], rf[r], first_leaf);
            continue;
        }
        if (!ref_refused) continue;
        bool site_ok;
        switch (vd[1]) {
            case 0: site_ok = (fl[r] & RF_SHAPE) != 0; break;
            case 2: site_ok = (fl[r] & RF_DOMAIN) != 0; break;
            case 3: site_ok = rf[r] == vd[3]; break;
            default: site_ok = first_leaf == (int)vd[3]; break;
        }
        if (!site_ok && ++S.site_bad <= 8)
            printf("  forged %zu row %zu label %u site %u ref index %u gpu first_gate %u first_leaf %d flags %u\n",
                   gi, r, vd[4], vd[1], vd[3], rf[r], first_leaf, fl[r]);
        const uint32_t label = vd[4];
        const bool refused = gpu_refused && site_ok;
        if (G.kind == 5 && c16_label(label) != nullptr) {
            printf("[M] control c16 label %u %s: first_gate=%u first_leaf=%d ref_site=%u ref_index=%u verdict=%s\n",
                   label, c16_label(label), rf[r], first_leaf, vd[1], vd[3], refused ? "REFUSED" : "ACCEPTED");
            CHECK(refused, "c16 control label %u", label);
            S.c16_controls += refused;
        }
        if (G.kind != 2) continue;
        if (label == 5) {
            const bool shape = gerr == 0 && nfail >= 3 && fail_lo >= lb_of(SQ) && fail_hi < lb_of(G1);
            printf("[M] control 3 wrap forgery 0*0 Dpos 63: gates_failed=%llu leaves_failed=%d leaf_span=[%d,%d] "
                   "first_leaf=%d ref_first_leaf=%u verdict=%s\n",
                   gerr, nfail, fail_lo, fail_hi, first_leaf, vd[3], refused && shape ? "REFUSED" : "ACCEPTED");
            CHECK(refused && shape, "control 3");
            S.controls_refused += refused && shape;
        } else if (label == 6) {
            b.zero_counters();
            Dev<u64> c2((size_t)NCELLS * n), b2((size_t)NBRIDGE * n);
            CHECK(run_pack(b, G, 0, c2.p, b2.p) == 0, "control 4 pack launch");
            CK(cudaDeviceSynchronize());
            const unsigned long long nb = b.counter(0);
            uint32_t orr;
            CK(cudaMemcpy(&orr, b.orb.p, 4, cudaMemcpyDeviceToHost));
            const bool ok4 = refused && nb == n && (orr & OR_DOMAIN);
            printf("[M] control 4 s_T=-10: pack n_bad=%llu or_bad=0x%x check atom_domain=%d verdict=%s\n", nb, orr,
                   (fl[r] & RF_DOMAIN) != 0, ok4 ? "REFUSED" : "ACCEPTED");
            CHECK(ok4, "control 4");
            S.controls_refused += ok4;
            const bool alone = lerr >= (unsigned long long)nfail + 1;
            printf("[M] control 4 lookups_dev alone: n_bad=%llu failing_leaves=%d (domain counted: %s)\n", lerr, nfail,
                   alone ? "REFUSED" : "ACCEPTED");
            CHECK(alone, "control 4 lookups alone");
            S.look_alone += alone;
        } else {
            const char* what = label == 1   ? "w_next bridge bit 0"
                               : label == 2 ? "W2 f cell 376 bit 0"
                               : label == 3 ? "m_next bridge bit 0"
                                            : "M1 f cell 146 bit 0";
            printf("[M] control %d %s: gates_failed=%llu first_gate=%u ref_first_gate=%u verdict=%s\n",
                   label <= 2 ? 1 : 2, what, gerr, rf[r], vd[3], refused ? "REFUSED" : "ACCEPTED");
            CHECK(refused && gerr > 0, "control label %u", label);
            S.controls_refused += refused;
        }
    }
}

// P1-4: the lookup launch alone counts a row off the atom domain (s_T = -10)
// and a non-canonical word (>= p) of a cell or of the bridge.
int lookups_alone(const Group& G) {
    const long long n = G.n;
    Bufs b(n, G.tiles.size());
    b.upload(G);
    b.zero_counters();
    CHECK(run_pack(b, G, 0, b.cols.p, b.bridge.p) == 0, "lookups-alone pack");
    CK(cudaDeviceSynchronize());
    auto look = [&](long long& nf) {
        CK(cudaMemset(b.cnt.p + 1, 0, 8));
        CHECK(run_look(b, G, 0, b.cols.p, b.bridge.p) == 0, "lookups-alone launch");
        CK(cudaDeviceSynchronize());
        const auto lv = b.leaves.down();
        nf = 0;
        for (auto x : lv) nf += x == NONE;
        return b.counter(1);
    };
    auto put = [&](u64* p, u64 v) { CK(cudaMemcpy(p, &v, 8, cudaMemcpyHostToDevice)); };
    auto get = [&](const u64* p) {
        u64 v;
        CK(cudaMemcpy(&v, p, 8, cudaMemcpyDeviceToHost));
        return v;
    };
    long long nf0 = 0, nf1 = 0, nf2 = 0, nf3 = 0;
    const unsigned long long c0 = look(nf0);
    std::vector<int> t = G.tiles;
    t[0] = -10;
    b.tiles.up(t.data(), t.size());
    const unsigned long long c1 = look(nf1);
    b.tiles.up(G.tiles.data(), G.tiles.size());
    const long long tile0 = std::min<long long>(n, 1ll << G.tile_shift);
    const u64 s0 = get(b.cols.p);
    put(b.cols.p, s0 + P);
    const unsigned long long c2 = look(nf2);
    put(b.cols.p, s0);
    u64* const gsq = b.bridge.p + (size_t)BR_GSQ * n;
    const u64 q0 = get(gsq);
    put(gsq, ~0ull);
    const unsigned long long c3 = look(nf3);
    put(gsq, q0);
    const bool ok0 = c0 == 0 && nf0 == 0 && s0 < 2;
    const bool ok1 = (long long)c1 - nf1 == tile0;
    const bool ok2 = (long long)c2 > nf2;
    const bool ok3 = c3 == 1 && nf3 == 0;
    printf("[M] lookups_dev alone: honest n_bad=%llu; s_T=-10 on tile 0 (%lld rows): n_bad=%llu failing_leaves=%lld "
           "(%s); cell 0 row 0 = %llu + p: n_bad=%llu failing_leaves=%lld (%s); bridge g_sq row 0 = 2^64-1: "
           "n_bad=%llu failing_leaves=%lld (%s)\n",
           c0, tile0, c1, nf1, ok1 ? "REFUSED" : "ACCEPTED", (unsigned long long)s0, c2, nf2,
           ok2 ? "REFUSED" : "ACCEPTED", c3, nf3, ok3 ? "REFUSED" : "ACCEPTED");
    CHECK(ok0 && ok1 && ok2 && ok3, "lookups alone controls %d %d %d %d", ok0, ok1, ok2, ok3);
    return (int)ok1 + (int)ok2 + (int)ok3;
}

__global__ void harness_dirty(const u64* p, u64 cnt, unsigned long long* nz) {
    unsigned long long k = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += (u64)gridDim.x * blockDim.x) k += p[i] != 0;
    if (k) atomicAdd(nz, k);
}

// R-SC3: a planted skip of the scrub is caught by the canary; scrub_dev zeroes
// alone and in a graph, refuses null, and reports (keeps) a pending error.
int rsc3_tests() {
    const size_t words = 1 << 16, bytes = words * 8;
    Dev<u64> buf(words);
    Dev<unsigned long long> nz(1);
    auto dirty = [&] {
        CK(cudaMemset(nz.p, 0, 8));
        harness_dirty<<<64, 256>>>(buf.p, words, nz.p);
        CK(cudaDeviceSynchronize());
        unsigned long long x = 0;
        CK(cudaMemcpy(&x, nz.p, 8, cudaMemcpyDeviceToHost));
        return x;
    };
    buf.fill(0xA5);
    const unsigned long long skipped = dirty();
    const int rc = zkml_tv_opt_lean_scrub_dev(buf.p, bytes, 0);
    CK(cudaDeviceSynchronize());
    const unsigned long long after = dirty();
    const int rc_null = zkml_tv_opt_lean_scrub_dev(nullptr, 8, 0);
    const int rc_zero = zkml_tv_opt_lean_scrub_dev(nullptr, 0, 0);
    buf.fill(0xA5);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t gx;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    const int rc_cap = zkml_tv_opt_lean_scrub_dev(buf.p, bytes, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&gx, gr, 0));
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
        rc_pend = zkml_tv_opt_lean_scrub_dev(buf.p, bytes, 0);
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
    return ok;
}

// P1-1 and P1-2: a pending error makes every entry point return it before any
// launch (reset_dev included); a launch error mid-chain stops the chain.
int error_path_tests(const Group& G, const Group& F) {
    int pass = 0;
    const size_t n = G.n;
    Bufs b(n, G.tiles.size());
    b.upload(G);
    const u64 A5 = 0xA5A5A5A5A5A5A5A5ull;
    {  // pending error at entry
        b.cols.fill(0xA5);
        b.leaves.fill(0xA5);
        b.zero_counters();
        const unsigned long long seven = 7;
        CK(cudaMemcpy(b.cnt.p, &seven, 8, cudaMemcpyHostToDevice));
        const int e0 = bad_launch();
        const int r1 = run_pack(b, G, 1, b.cols.p, b.bridge.p);
        const int r2 = run_look(b, G, 0, b.cols.p, b.bridge.p);
        const int r3 = run_chk(b, G, 0, b.cols.p, b.bridge.p, false);
        const int r4 = zkml_tv_opt_lean_reset_dev(b.cnt.p, b.orb.p, 0);
        const int kept = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        const auto cols = b.cols.down();
        const auto lv = b.leaves.down();
        long long touched = 0;
        for (u64 x : cols) touched += x != A5;
        for (uint32_t x : lv) touched += x != 0xA5A5A5A5u;
        const unsigned long long c0 = b.counter(0);
        const bool ok = e0 != 0 && r1 == e0 && r2 == e0 && r3 == e0 && r4 == e0 && kept == e0 && touched == 0 &&
                        c0 == 7;
        printf("[M] pending error %d at entry: pack=%d lookups=%d check=%d reset=%d kept=%d words_touched=%lld "
               "counter_kept=%llu verdict=%s\n",
               e0, r1, r2, r3, r4, kept, touched, c0, ok ? "PASS" : "FAIL");
        CHECK(ok, "pending error at entry");
        pass += ok;
    }
    {  // a launch error after pack stage 5 stops the stages and the Montgomery pass
        const int stop = 5, first_dead = off_of(SQ + stop + 1);
        b.cols.fill(0xA5);
        b.zero_counters();
        g_plant_stage = stop;
        const int rc = run_pack(b, G, 1, b.cols.p, b.bridge.p);
        g_plant_stage = -1;
        const int kept = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        const auto cols = b.cols.down();
        long long dead_bad = 0, live_bad = 0;
        for (size_t r = 0; r < n; r++) {
            for (int j = 0; j < first_dead; j++) live_bad += cols[(size_t)j * n + r] != G.exp[r * ROWW + j];
            for (int j = first_dead; j < SCR; j++) dead_bad += cols[(size_t)j * n + r] != A5;
        }
        const bool ok = rc != 0 && kept == rc && live_bad == 0 && dead_bad == 0;
        printf("[M] planted launch error after pack stage %d: rc=%d cells [0,%d) canonical (mismatches %lld), cells "
               "[%d,%d) untouched (touched %lld), Montgomery pass skipped; verdict=%s\n",
               stop, rc, first_dead, live_bad, first_dead, SCR, dead_bad, ok ? "PASS" : "FAIL");
        CHECK(ok, "planted pack stage error");
        pass += ok;
    }
    {  // a launch error after check op 7 stops the ops before W2 (the forged gate)
        Bufs f(F.n, F.tiles.size());
        f.upload(F);
        std::vector<u64> cols((size_t)NCELLS * F.n), bridge((size_t)NBRIDGE * F.n);
        for (size_t r = 0; r < F.n; r++) {
            for (int j = 0; j < NCELLS; j++) cols[(size_t)j * F.n + r] = F.exp[r * FROW + j];
            for (int k = 0; k < NBRIDGE; k++) bridge[(size_t)k * F.n + r] = F.exp[r * FROW + NCELLS + k];
        }
        f.cols.up(cols.data(), cols.size());
        f.bridge.up(bridge.data(), bridge.size());
        f.zero_counters();
        g_plant_op = 7;
        const int rc = run_chk(f, F, 0, f.cols.p, f.bridge.p, false);
        g_plant_op = -1;
        const int kept = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        const unsigned long long g_stop = f.counter(2);
        f.zero_counters();
        const int rc2 = run_chk(f, F, 0, f.cols.p, f.bridge.p, false);
        CK(cudaDeviceSynchronize());
        const unsigned long long g_full = f.counter(2);
        g_plant_op = 3;
        const int rc3 = run_look(f, F, 0, f.cols.p, f.bridge.p);
        g_plant_op = -1;
        const int kept3 = (int)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        const bool ok = rc != 0 && kept == rc && g_stop == 0 && rc2 == 0 && g_full > 0 && rc3 != 0 && kept3 == rc3;
        printf("[M] planted launch error after check op 7: rc=%d gate_failures=%llu (W2 not run); clean rerun rc=%d "
               "gate_failures=%llu; after lookup op 3: rc=%d; verdict=%s\n",
               rc, g_stop, rc2, g_full, rc3, ok ? "PASS" : "FAIL");
        CHECK(ok, "planted check op error");
        pass += ok;
    }
    return pass;
}

// ---- Chunk benchmark helpers

__global__ void harness_rowhash(const u64* cols, const u64* bridge, const uint32_t* leaves, u64 n, int nc, int nl,
                                u64* out) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 h = 0xCBF29CE484222325ull;
    for (int j = 0; j < nc; j++) h = (h ^ cols[(u64)j * n + i]) * 0x100000001B3ull;
    for (int k = 0; k < NBRIDGE; k++) h = (h ^ bridge[(u64)k * n + i]) * 0x100000001B3ull;
    for (int j = 0; j < nl; j++) h = (h ^ (u64)leaves[(u64)j * n + i]) * 0x100000001B3ull;
    out[i] = h;
}

__global__ void harness_mont_cmp(const u64* canon, const u64* mont, u64 cnt, unsigned long long* bad) {
    for (u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x; k < cnt; k += (u64)gridDim.x * blockDim.x)
        if (mont[k] != fm(canon[k], R64)) atomicAdd(bad, 1ull);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// Chunks 0 to 15 (kind 1) or chunk 16 with the gain tie (kind 6): digests
// against the reference, the Montgomery form, timings.
void chunk(const Group& G, int reps) {
    const long long n = G.n;
    const bool gain = G.gain();
    const char* tag = gain ? "c16" : "chunk";
    size_t free0 = 0, total = 0;
    CK(cudaMemGetInfo(&free0, &total));
    Bufs b(n, G.tiles.size(), gain);
    const int nc = b.nc, nl = b.nl;
    Dev<u64> cols_m((size_t)nc * n), bridge_m((size_t)NBRIDGE * n), rh(n);
    Dev<uint32_t> leaves_m((size_t)nl * n);
    Dev<unsigned long long> mbad(1);
    b.upload(G);
    b.zero_counters();
    b.cols.fill(0xA5);
    b.bridge.fill(0xA5);
    CHECK(pipeline(b, G, 0, b.cols.p, b.bridge.p, b.leaves.p, false) == 0, "%s launches", tag);
    CK(cudaDeviceSynchronize());
    const unsigned long long nb = b.counter(0), le = b.counter(1), ge = b.counter(2), gk = b.counter(3);
    CHECK(nb == 0 && le == 0 && ge == 0 && gk == 0, "%s n_bad %llu failing leaves %llu gate errors %llu gain %llu",
          tag, nb, le, ge, gk);
    harness_rowhash<<<(unsigned)((n + 255) / 256), 256>>>(b.cols.p, b.bridge.p, b.leaves.p, (u64)n, nc, nl, rh.p);
    CK(cudaDeviceSynchronize());
    const auto hv = rh.down();
    long long rows_bad = 0;
    for (long long i = 0; i < n; i++) rows_bad += hv[i] != G.rowhash[i];
    CHECK(rows_bad == 0, "%s rows with a hash mismatch %lld", tag, rows_bad);
    const auto cols = b.cols.down();
    const auto bridge = b.bridge.down();
    const auto leaves = b.leaves.down();
    const std::string dc = colwise(cols.data(), nc, n, 8);
    const std::string db = colwise(bridge.data(), NBRIDGE, n, 8);
    const std::string dl = colwise(leaves.data(), nl, n, 4);
    CHECK(dc == hex(G.dig[0], 32), "%s cells digest", tag);
    CHECK(db == hex(G.dig[1], 32), "%s bridge digest", tag);
    CHECK(dl == hex(G.dig[2], 32), "%s leaves digest", tag);
    printf("[M] %s k=%d rows=%lld tiles=%zu tile_shift=%u cells=%lld rows_hash_mismatch=%lld n_bad=%llu "
           "gate_errors=%llu failing_leaves=%llu",
           tag, (int)(63 - __builtin_clzll((unsigned long long)n)), n, G.tiles.size(), G.tile_shift,
           n * (long long)nc, rows_bad, nb, ge, le);
    if (gain) printf(" gain=[%llu,%llu) gain_n_bad=%llu", (unsigned long long)G.gain_lo,
                     (unsigned long long)G.gain_hi, gk);
    printf("\n");
    printf("[M] %s cells_colwise_sha256=%s ref=%s\n", tag, dc.c_str(), hex(G.dig[0], 32).c_str());
    printf("[M] %s bridge_colwise_sha256=%s ref=%s\n", tag, db.c_str(), hex(G.dig[1], 32).c_str());
    printf("[M] %s leaves_colwise_sha256=%s ref=%s\n", tag, dl.c_str(), hex(G.dig[2], 32).c_str());

    b.zero_counters();
    CHECK(pipeline(b, G, 1, cols_m.p, bridge_m.p, leaves_m.p, false) == 0, "%s mont launches", tag);
    CK(cudaMemset(mbad.p, 0, 8));
    harness_mont_cmp<<<1024, 256>>>(b.cols.p, cols_m.p, (u64)nc * n, mbad.p);
    harness_mont_cmp<<<64, 256>>>(b.bridge.p, bridge_m.p, (u64)NBRIDGE * n, mbad.p);
    CK(cudaDeviceSynchronize());
    unsigned long long mb = 0;
    CK(cudaMemcpy(&mb, mbad.p, 8, cudaMemcpyDeviceToHost));
    const unsigned long long nbm = b.counter(0), lem = b.counter(1), gem = b.counter(2), gkm = b.counter(3);
    const auto lm = leaves_m.down();
    const bool leaves_same = memcmp(lm.data(), leaves.data(), lm.size() * 4) == 0;
    CHECK(mb == 0 && nbm == 0 && lem == 0 && gem == 0 && gkm == 0 && leaves_same,
          "%s mont: mismatches %llu n_bad %llu leaves %llu gates %llu gain %llu leaves_same %d", tag, mb, nbm, lem,
          gem, gkm, leaves_same);
    const std::string dcm = colwise(cols_m.down().data(), nc, n, 8);
    const std::string dbm = colwise(bridge_m.down().data(), NBRIDGE, n, 8);
    printf("[M] %s mont: cells_not_equal_canonical_x_2^64=%llu n_bad=%llu gate_errors=%llu failing_leaves=%llu "
           "leaves_equal_canonical=%d\n",
           tag, mb, nbm, gem, lem, leaves_same);
    printf("[M] %s mont cells_colwise_sha256=%s bridge_colwise_sha256=%s\n", tag, dcm.c_str(), dbm.c_str());

    if (gain) {  // a 1-bit flip of MR14 on a gain row: the Link gate (392) refuses that row
        const size_t x = (size_t)G.gain_lo + 5;
        u64* const fp = b.bridge.p + (size_t)BR_FIELD * n + x;
        u64 v = 0;
        CK(cudaMemcpy(&v, fp, 8, cudaMemcpyDeviceToHost));
        const u64 f = (v ^ 1ull) < P ? v ^ 1ull : v ^ 2ull;
        CK(cudaMemcpy(fp, &f, 8, cudaMemcpyHostToDevice));
        b.zero_counters();
        CHECK(run_chk(b, G, 0, b.cols.p, b.bridge.p, true) == 0, "c16 forged check launch");
        CK(cudaDeviceSynchronize());
        uint32_t first = 0, flags = 0;
        CK(cudaMemcpy(&first, b.row_first.p + x, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&flags, b.row_flags.p + x, 4, cudaMemcpyDeviceToHost));
        const unsigned long long gf = b.counter(2);
        const bool ok = gf == 1 && first == gb_of(GAIN) + 1 && flags == RF_GATE;
        printf("[M] control c16 chunk MR14 bit flip on gain row %zu: gate_failures=%llu first_gate=%u flags=%u "
               "verdict=%s\n",
               x, gf, first, flags, ok ? "REFUSED" : "ACCEPTED");
        CHECK(ok, "c16 chunk MR14 flip");
        CK(cudaMemcpy(fp, &v, 8, cudaMemcpyHostToDevice));
        b.zero_counters();
    }

    size_t free1 = 0;
    CK(cudaMemGetInfo(&free1, &total));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto timed = [&](auto&& fn) {
        std::vector<double> t;
        for (int r = 0; r < reps + 2; r++) {
            CK(cudaEventRecord(e0));
            fn();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 2) t.push_back(ms);
        }
        return t;
    };
    const auto tp = timed([&] { run_pack(b, G, 0, b.cols.p, b.bridge.p); });
    const auto tpm = timed([&] { run_pack(b, G, 1, cols_m.p, bridge_m.p); });
    std::vector<double> tg;
    if (gain) tg = timed([&] { run_gain(b, G, 0, b.cols.p, b.bridge.p, nullptr); });
    const auto tl = timed([&] { run_look(b, G, 0, b.cols.p, b.bridge.p); });
    const auto tc = timed([&] { run_chk(b, G, 0, b.cols.p, b.bridge.p, false); });
    CK(cudaDeviceSynchronize());
    CHECK(b.counter(1) == 0 && b.counter(2) == 0 && b.counter(3) == 0, "%s timed runs stayed clean", tag);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const double mib = 1024.0 * 1024.0;
    const double used = (double)(total - free1) / mib;
    const double bufs = ((double)n * (2.0 * (nc + NBRIDGE) * 8 + 2.0 * nl * 4 + 8 + 4 * 4 + 1 + 8)) / mib;
    auto mn = [](const std::vector<double>& v) { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); };
    printf("[M] %s device=%s sms=%d reps=%d\n", tag, prop.name, prop.multiProcessorCount, reps);
    int nsplit = 0, nsplit_l = 0;
    for (int op = 0; op < NOPS; op++) {
        nsplit += split_chk(op) ? 1 : 0;
        nsplit_l += split_look(op) ? 1 : 0;
    }
    const int g1 = gain ? 1 : 0;
    printf("[M] %s pack_ms median=%.3f min=%.3f (%d kernels, canonical)\n", tag, median(tp), mn(tp), NST);
    printf("[M] %s pack_mont_ms median=%.3f min=%.3f (%d kernels, Montgomery)\n", tag, median(tpm), mn(tpm),
           NST + 1);
    if (gain) printf("[M] c16 gain_ms median=%.3f min=%.3f (1 kernel)\n", median(tg), mn(tg));
    printf("[M] %s lookups_%d_ms median=%.3f min=%.3f (%d kernels)\n", tag, nl, median(tl), mn(tl),
           NOPS + nsplit_l + g1);
    printf("[M] %s check_%d_gates_ms median=%.3f min=%.3f (%d kernels)\n", tag, NGATES + 2 * g1, median(tc), mn(tc),
           NOPS + nsplit + 1 + g1);
    printf("[M] %s vram_used_mib=%.1f (cudaMemGetInfo after all buffers, context included; harness buffers %.1f "
           "MiB: canonical + Montgomery copies)\n",
           tag, used, bufs);
    const double one_copy = (double)n * ((nc + NBRIDGE) * 8 + nl * 4) / mib;
    if (!gain) {
        printf("[D] one chunk (cells + bridge + u32 leaves) = %.1f MiB; 17 chunks resident = %.1f MiB; 17 x pack "
               "median = %.2f ms; 17 x (pack + lookups + check) = %.2f ms\n",
               one_copy, 17.0 * one_copy, 17.0 * median(tp), 17.0 * (median(tp) + median(tl) + median(tc)));
    } else {
        printf("[D] chunk 16 (404 cells + bridge + 195 u32 leaves) = %.1f MiB; pack + gain + lookups + check "
               "medians = %.2f ms\n",
               one_copy, median(tp) + median(tg) + median(tl) + median(tc));
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    (void)free0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s <ol_kat.bin> [--reps N] [--no-plant]\n", argv[0]);
        return 2;
    }
    int reps = 20;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        if (!strcmp(argv[i], "--no-plant")) g_no_plant = true;
    }
    std::string file_sha;
    const auto groups = load(argv[1], file_sha);
    printf("[M] KAT %s sha256=%s groups=%zu\n", argv[1], file_sha.c_str(), groups.size());

    {  // launcher argument checks (host only, no launch)
        Bufs b(4, 1);
        TvOptLeanHyper h = groups[0].h;
        auto pk = [&](const TvOptLeanHyper& hh, long long n, const uint32_t* w) {
            return zkml_tv_opt_lean_pack_dev(w, b.m.p, b.v.p, b.g.p, b.dm.p, b.c.p, b.tiles.p, 0, hh, b.cols.p, 4,
                                             b.bridge.p, 4, b.cnt.p, b.orb.p, n, 0, 0);
        };
        int bad_h = 0;
        const uint32_t bad_wd[4] = {0xBF000000u, 0x80000000u, 0u, 0x00000001u};
        for (uint32_t x : bad_wd) {
            TvOptLeanHyper hh = h;
            hh.wdfac = x;
            bad_h += pk(hh, 4, b.w.p) == -3;
        }
        TvOptLeanHyper hb = h;
        hb.bc2s = 0x3F800001u;
        bad_h += pk(hb, 4, b.w.p) == -3;
        hb = h;
        hb.eps = 0;
        bad_h += pk(hb, 4, b.w.p) == -3;
        CHECK(bad_h == 6, "public domain refusals %d of 6", bad_h);
        CHECK(pk(h, 0, b.w.p) == -2 && pk(h, MAX_N + 1, b.w.p) == -2 && pk(h, 4, nullptr) == -1,
              "shape and null refusals");
        // P2-5: bad mont, strides past MAX_STRIDE, overlaps, bad gain ranges
        Bufs bg(4, 1, true);
        for (auto* d : {&b.w, &b.m, &b.v, &b.g, &b.c}) d->fill(0);
        b.dm.fill(0);
        b.tiles.fill(0);
        bg.cols.fill(0);
        bg.bridge.fill(0);
        b.zero_counters();
        const uint64_t big = MAX_STRIDE + 1;
        auto pkx = [&](const uint32_t* w, u64* cols, u64 stride, u64* br, u64 bstride, unsigned long long* cnt,
                       int mont) {
            return zkml_tv_opt_lean_pack_dev(w, b.m.p, b.v.p, b.g.p, b.dm.p, b.c.p, b.tiles.p, 2, h, cols, stride, br,
                                             bstride, cnt, b.orb.p, 4, mont, 0);
        };
        auto lk = [&](const u64* cols, uint32_t* lv, u64 lstride, int mont, uint64_t lo, uint64_t hi) {
            return zkml_tv_opt_lean_lookups_gain_dev(cols, 4, bg.bridge.p, 4, b.dm.p, b.c.p, b.tiles.p, 2, h, lv,
                                                     lstride, b.cnt.p + 1, 4, mont, lo, hi, 0);
        };
        auto ck = [&](const u64* cols, uint32_t* rf, int mont, uint64_t lo, uint64_t hi) {
            return zkml_tv_opt_lean_check_gain_dev(cols, 4, bg.bridge.p, 4, b.dm.p, b.c.p, b.tiles.p, 2, h,
                                                   b.cnt.p + 2, rf, nullptr, 4, mont, lo, hi, 0);
        };
        auto gn = [&](u64* cols, u64 stride, u64* br, uint32_t* lv, uint64_t lo, uint64_t hi, int mont) {
            return zkml_tv_opt_lean_gain_dev(cols, stride, br, 4, b.dm.p, lv, 4, lo, hi, b.cnt.p + 3, 4, mont, 0);
        };
        const int r_ok[4] = {pkx(b.w.p, b.cols.p, 4, b.bridge.p, 4, b.cnt.p, 0) == 0,
                             lk(bg.cols.p, bg.leaves.p, 4, 0, 1, 3) == 0, ck(bg.cols.p, nullptr, 0, 1, 3) == 0,
                             gn(bg.cols.p, 4, bg.bridge.p, bg.leaves.p, 1, 3, 0) == 0};
        CK(cudaDeviceSynchronize());
        const int refusals[] = {
            pkx(b.w.p, b.cols.p, 4, b.bridge.p, 4, b.cnt.p, 2),
            pkx(b.w.p, b.cols.p, 4, b.bridge.p, 4, b.cnt.p, -1),
            lk(bg.cols.p, bg.leaves.p, 4, 2, 0, 0),
            ck(bg.cols.p, nullptr, 3, 0, 0),
            gn(bg.cols.p, 4, bg.bridge.p, nullptr, 1, 3, 2),
            pkx(b.w.p, b.cols.p, big, b.bridge.p, 4, b.cnt.p, 0),
            pkx(b.w.p, b.cols.p, 4, b.bridge.p, big, b.cnt.p, 0),
            lk(bg.cols.p, bg.leaves.p, big, 0, 0, 0),
            gn(bg.cols.p, big, bg.bridge.p, nullptr, 1, 3, 0),
            pkx(b.w.p, b.cols.p, 4, b.cols.p + 8, 4, b.cnt.p, 0),
            pkx((const uint32_t*)b.cols.p, b.cols.p, 4, b.bridge.p, 4, b.cnt.p, 0),
            pkx(b.w.p, b.cols.p, 4, b.bridge.p, 4, (unsigned long long*)(b.cols.p + 3), 0),
            lk(bg.cols.p, (uint32_t*)bg.cols.p, 4, 0, 0, 0),
            ck(bg.cols.p, (uint32_t*)bg.bridge.p, 0, 0, 0),
            gn(bg.cols.p, 4, bg.cols.p + 4 * NCELLS, nullptr, 1, 3, 0),
            lk(bg.cols.p, bg.leaves.p, 4, 0, 2, 1),
            lk(bg.cols.p, bg.leaves.p, 4, 0, 1, 5),
            lk(bg.cols.p, bg.leaves.p, 4, 0, 1, 0),
            ck(bg.cols.p, nullptr, 0, 3, 3),
            gn(bg.cols.p, 4, bg.bridge.p, nullptr, 0, 0, 0),
        };
        int nref = 0;
        for (int x : refusals) nref += x == -2;
        const int nr = (int)(sizeof(refusals) / sizeof(refusals[0]));
        CHECK(r_ok[0] && r_ok[1] && r_ok[2] && r_ok[3], "honest launcher calls accepted");
        CHECK(nref == nr, "P2-5 refusals %d of %d", nref, nr);
        printf("[M] launcher refusals: public domain %d/6, shape and null 3/3, mont/stride/overlap/gain range %d/%d "
               "(-2), honest twins accepted %d/4\n",
               bad_h, nref, nr, r_ok[0] + r_ok[1] + r_ok[2] + r_ok[3]);
    }

    Stats S;
    FStats F;
    GStats GS;
    size_t n_kat = 0, n_forged = 0, n_chunk = 0, n_gain = 0;
    const Group* honest = nullptr;
    const Group* forged1 = nullptr;
    for (size_t gi = 0; gi < groups.size(); gi++) {
        const Group& G = groups[gi];
        if (G.kind == 0) {
            kat_group(G, gi, S);
            n_kat++;
            uint32_t nok = 0;
            for (auto o : G.ok) nok += o;
            if (honest == nullptr && nok == G.n && G.n >= 2) honest = &G;
        } else if (G.kind == 4) {
            gain_kat_group(G, gi, GS);
            n_gain++;
        } else if (G.kind == 2 || G.kind == 3 || G.kind == 5) {
            forged_group(G, gi, F);
            n_forged++;
            if (forged1 == nullptr && G.kind == 2 && G.verdict[4] == 1) forged1 = &G;
        }
    }
    CHECK(honest != nullptr && forged1 != nullptr, "control groups present");
    const int look_alone = honest ? lookups_alone(*honest) : 0;
    const int rsc3 = rsc3_tests();
    const int errp = honest && forged1 && !g_no_plant ? error_path_tests(*honest, *forged1) : 0;
    printf("[M] chunk-16 gain parity: groups=%zu rows=%lld gain_rows=%lld gain_field_eq_ref=%lld/%lld (both forms) "
           "cell_mismatches=%lld bridge_mismatches=%lld leaf_mismatches=%lld errors=%lld gain_dev_leaf194_bad=%lld "
           "decayed_gain_control=%d/1\n",
           n_gain, GS.rows, GS.gain_rows, GS.field_eq, 2 * GS.gain_rows, GS.cell_bad, GS.bridge_bad, GS.leaf_bad,
           GS.errs, GS.leaf194_bad, GS.controls);
    CHECK(n_gain == 1 && GS.gain_rows > 0 && GS.field_eq == 2 * GS.gain_rows && GS.controls == 1, "gain parity");
    printf("[M] P1-4 lookups alone: %d/4 (s_T=-10 forged record, s_T=-10 tile, cell + p, bridge >= p); R-SC3 %d/1; "
           "error paths %d/3%s\n",
           look_alone + F.look_alone, rsc3, errp, g_no_plant ? " (skipped: --no-plant)" : "");
    CHECK(look_alone + F.look_alone == 4 && rsc3 == 1 && (g_no_plant || errp == 3), "P1 controls");
    printf("[M] parity: groups=%zu rows=%lld cells=%lld cell_mismatches=%lld bridge_mismatches=%lld "
           "leaf_mismatches=%lld gate_errors=%lld failing_leaves=%lld mont_rows=%lld refused_rows=%lld "
           "refused_and_counted=%lld\n",
           n_kat, S.rows, S.cells, S.cell_bad, S.bridge_bad, S.leaf_bad, S.gate_err, S.look_err, S.mont_rows,
           S.refused_rows, S.refused_ok);
    printf("[M] forged and sweep: groups=%zu records=%lld ref_refused=%lld ref_accepted=%lld verdict_mismatches=%lld "
           "first_refusal_mismatches=%lld controls_refused=%d/6 c16_gain_controls_refused=%d/9\n",
           n_forged, F.rows, F.ref_refused, F.ref_accepted, F.verdict_bad, F.site_bad, F.controls_refused,
           F.c16_controls);
    CHECK(S.rows > 0 && S.refused_rows > 0 && F.ref_accepted > 0 && F.ref_refused > 0, "nonzero coverage");
    CHECK(F.verdict_bad == 0 && F.site_bad == 0 && F.controls_refused == 6 && F.c16_controls == 9,
          "forged verdicts");
    size_t n_c16 = 0;
    for (const Group& G : groups) {
        if (G.kind == 1 || G.kind == 6) {
            chunk(G, reps);
            (G.kind == 1 ? n_chunk : n_c16)++;
        }
    }
    CHECK(n_chunk == 1 && n_c16 == 1, "one chunk group and one chunk-16 group");
    const bool pass = g_bad == 0 && g_ok > 0;
    printf("TV_OPT_LEAN_PACK_KAT %s checks_ok=%lld checks_bad=%lld\n", pass ? "PASS" : "FAIL", g_ok, g_bad);
    return pass ? 0 : 1;
}

#endif  // TV_OPT_LEAN_PACK_MAIN

// =========================================================================================
// Standalone KAT of the 3 A17 kernels against a host twin:
//   nvcc -std=c++17 -arch=sm_90 -O3 -DTV_A17_PACK_MAIN opt_lean_pack.cu -o a17_kat
#ifdef TV_A17_PACK_MAIN

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace tv_opt_lean;
long long a_ok = 0, a_bad = 0;
#define ACHK(c, ...)                                  \
    do {                                              \
        if (c) {                                      \
            ++a_ok;                                   \
        } else if (++a_bad <= 40) {                   \
            printf("A17_KAT FAIL line=%d ", __LINE__); \
            printf(__VA_ARGS__);                      \
            printf("\n");                             \
        }                                             \
    } while (0)
#define ACK(x)                                                                         \
    do {                                                                               \
        cudaError_t e_ = (x);                                                          \
        if (e_ != cudaSuccess) {                                                       \
            printf("A17_KAT CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                                   \
        }                                                                              \
    } while (0)

u64 rng = 0x9E3779B97F4A7C15ull;
u64 nxt() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}
u64 hmul(u64 a, u64 b) { return (u64)((u128)a * b % P); }
u64 hinv(u64 x) {
    u64 r = 1, e = P - 2;
    for (; e; e >>= 1, x = hmul(x, x))
        if (e & 1) r = hmul(r, x);
    return r;
}
u64 hfi(i64 v) { return v >= 0 ? (u64)v : P - (u64)(-v); }
template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ACK(cudaMalloc(&d, h.size() * sizeof(T)));
    ACK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ACK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

void kat_chunk() {
    const uint32_t ts = 10, nt = 8, len = 1u << ts, n = nt << ts;
    std::vector<uint32_t> w(n);
    for (uint32_t i = 0; i < n; i++) w[i] = (uint32_t)((nxt() % 30 + 110) << 23 | (nxt() & 0x7FFFFF)) | (uint32_t)(nxt() & 1) << 31;
    for (uint32_t i = 0; i < len; i++) w[i] = (i & 1) << 31;  // tile 0: +0 and -0
    w[len + 5] = w[len + 700] = 0x7F000001u;                    // tile 1: duplicate max
    w[len + 900] = 0xFF000001u;                                 // same key, sign set
    w[3 * len - 1] = 0x7F7FFFFFu;                               // tile 2: max in the last row
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) w[5 * len + 9] = 0x7FC00000u;  // a NaN in tile 5
        uint32_t* dw = dev(w);
        uint64_t* dc = dev(std::vector<uint64_t>(3 * (size_t)n + nt, 7));
        uint32_t* dao = dev(std::vector<uint32_t>(nt, 7));
        unsigned long long* dnb = dev(std::vector<unsigned long long>(1, 0));
        ACHK(zkml_tv_a17_chunk_dev(dw, ts, nt, dc, dc + n, dc + 2 * n, dc + 3 * n, dao, dnb, 0) == 0, "chunk launch");
        ACK(cudaDeviceSynchronize());
        const auto c = host(dc, 3 * (size_t)n + nt);
        const auto ao = host(dao, nt);
        const auto nb = host(dnb, 1);
        ACHK(nb[0] == (unsigned long long)pass, "chunk nbad %llu pass %d", nb[0], pass);
        for (uint32_t t = 0; t < nt; t++) {
            u64 am = 0, arg = 0;
            for (uint32_t i = 0; i < len; i++) am = std::max<u64>(am, w[t * len + i] & 0x7FFFFFFFu);
            for (uint32_t i = len; i-- > 0;)
                if ((w[t * len + i] & 0x7FFFFFFFu) == am) arg = i;
            ACHK(c[3 * (size_t)n + t] == am && ao[t] == (uint32_t)am, "tile %u amax", t);
            if (t == 1) ACHK(arg == 5, "tile 1 first max");
            if (t == 2) ACHK(arg == len - 1, "tile 2 last row");
            for (uint32_t i = 0; i < len; i++) {
                const size_t r = (size_t)t * len + i;
                const u64 gap = am - (w[r] & 0x7FFFFFFFu);
                ACHK(c[r] == (u64)(i == arg) && c[n + r] == (gap & M24) && c[2 * (size_t)n + r] == (gap >> 24),
                     "tile %u row %u cells", t, i);
            }
        }
        // Probes: null, shape and overlap are refused before a launch.
        ACHK(zkml_tv_a17_chunk_dev(nullptr, ts, nt, dc, dc + n, dc + 2 * n, dc + 3 * n, dao, dnb, 0) == -1, "null");
        ACHK(zkml_tv_a17_chunk_dev(dw, 4, nt, dc, dc + n, dc + 2 * n, dc + 3 * n, dao, dnb, 0) == -2, "shift");
        ACHK(zkml_tv_a17_chunk_dev(dw, ts, nt, dc, dc + 1, dc + 2 * n, dc + 3 * n, dao, dnb, 0) == -2, "overlap");
        ACK(cudaFree(dw));
        ACK(cudaFree(dc));
        ACK(cudaFree(dao));
        ACK(cudaFree(dnb));
    }
}

void kat_rgfix() {
    const long long n = 4096;
    const uint64_t os = n + 256, base = 0x10000;
    const uint32_t jl = 3, jh = 5, ntree = 8;
    std::vector<uint64_t> lo(n), hi(n);
    long long off = 0;
    for (long long i = 0; i < n; i++) {
        lo[i] = nxt() & M24;
        hi[i] = nxt() % 300;
        if (i % 97 == 0) lo[i] = (1ull << 24) + (nxt() & 0xFFFF);
        if (i % 131 == 0) hi[i] = P - 1 - (nxt() & 0xFF);
        off += (lo[i] >> 24 != 0) + (hi[i] >> 24 != 0);
    }
    const u64 t3[3] = {P - 5, 12345, P - 1};
    std::vector<uint32_t> ix0(ntree * os, 0xABCDu);
    std::vector<uint64_t> lv0(6 * ntree * os, 9);
    for (uint32_t j : {jl, jh}) {  // the fold with key 0
        for (long long i = 0; i < n; i++) {
            const uint64_t at = j * os + i;
            ix0[at] = (uint32_t)base;
            const u64 leaf[6] = {1, 0, 0, t3[0], t3[1], t3[2]};
            for (int h = 0; h < 6; h++) lv0[6 * at + h] = leaf[h];
        }
    }
    uint64_t* dl = dev(lo);
    uint64_t* dh = dev(hi);
    uint32_t* di = dev(ix0);
    uint64_t* dout = dev(lv0);
    unsigned long long* dnb = dev(std::vector<unsigned long long>(1, 0));
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, nullptr, di, os, jl, jh, dnb, n, 0) == 0, "index pass");
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, dout, nullptr, os, jl, jh, dnb, n, 0) == 0, "leaf pass");
    ACK(cudaDeviceSynchronize());
    const auto ix = host(di, ntree * os);
    const auto lv = host(dout, 6 * ntree * os);
    ACHK(host(dnb, 1)[0] == (unsigned long long)(2 * off), "rgfix nbad %lld", 2 * off);
    for (uint32_t j = 0; j < ntree; j++) {
        for (uint64_t i = 0; i < os; i++) {
            const uint64_t at = j * os + i;
            const bool mine = (j == jl || j == jh) && i < (uint64_t)n;
            if (!mine) {
                ACHK(ix[at] == 0xABCDu && lv[6 * at] == 9 && lv[6 * at + 5] == 9, "tree %u row %llu kept", j,
                     (unsigned long long)i);
                continue;
            }
            const u64 key = j == jl ? lo[i] : hi[i];
            const uint32_t want = key < (1ull << 24) ? (uint32_t)(base + key) : NONE;
            const u64 q0 = (u64)(((u128)t3[0] + P - key) % P);
            ACHK(ix[at] == want, "tree %u row %llu idx", j, (unsigned long long)i);
            ACHK(lv[6 * at] == 1 && lv[6 * at + 1] == 0 && lv[6 * at + 2] == 0 && lv[6 * at + 3] == q0 &&
                     lv[6 * at + 4] == t3[1] && lv[6 * at + 5] == t3[2],
                 "tree %u row %llu leaf", j, (unsigned long long)i);
        }
    }
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, dout, di, os, jl, jh, dnb, n, 0) == -1, "both outputs");
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, nullptr, nullptr, os, jl, jh, dnb, n, 0) == -1, "no output");
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, nullptr, di, os, jl, jl, dnb, n, 0) == -2, "same tree");
    ACHK(zkml_tv_a17_rgfix_dev(dl, dh, nullptr, di, n - 1, jl, jh, dnb, n, 0) == -2, "stride");
    ACHK(zkml_tv_a17_rgfix_dev(dl, dl + 1, nullptr, (uint32_t*)dl, os, jl, jh, dnb, n, 0) == -2, "overlap");
    ACK(cudaFree(dl));
    ACK(cudaFree(dh));
    ACK(cudaFree(di));
    ACK(cudaFree(dout));
    ACK(cudaFree(dnb));
}

void kat_otail() {
    const uint32_t ntensor = 57;
    std::vector<uint32_t> am(A17_OT_ROWS);
    std::vector<int> st(A17_OT_ROWS, 0);
    std::vector<unsigned char> map(A17_OT_ROWS, (unsigned char)A17_NO_TENSOR);
    for (int s = 0; s < A17_OT_ROWS; s++) am[s] = (uint32_t)(nxt() & 0x7FFFFFFF) % 0x7F800000u;
    for (uint32_t k = 0; k < ntensor; k++) {
        const uint32_t nt = 1 + (uint32_t)(nxt() % 16);
        for (uint32_t t = 0; t < nt; t++) {
            const int s = 32 * (int)k + 2 * (int)t - (t >= 8 ? 15 : 0);
            map[s] = (unsigned char)k;
            am[s] = (uint32_t)((nxt() % 40 + 100) << 23 | (nxt() & 0x7FFFFF));
            if (k == 1) am[s] = 0;                                    // tensor 1: all zero
            if (k == 2) am[s] = t % 2 ? 0x43600000u : 0x43000001u;    // duplicate max
            if (k == 3) am[s] = 0x7E700000u | (t ? 0 : 0x0FFFFF);     // high binade
            if (k == 4) am[s] = 0x00000003u + t;                      // subnormal keys
        }
    }
    for (uint32_t k = 0; k < ntensor; k++) {  // T_ST from the tensor max, -9 for tensor 3
        u64 mx = 0;
        for (int s = 0; s < A17_OT_ROWS; s++)
            if (map[s] == k) mx = std::max<u64>(mx, am[s]);
        const i64 g = (i64)(mx >> 23) + ((mx & 0x7FFFFF) > A17_M175);
        const int v = mx == 0 ? 126 : (int)std::min<i64>(126, std::max<i64>(-9, 135 - g));
        for (int s = 0; s < A17_OT_ROWS; s++)
            if (map[s] == k) st[s] = k == 3 ? -9 : v;
    }
    uint32_t* da = dev(am);
    int* dst = dev(st);
    unsigned char* dm = dev(map);
    uint64_t* dout = dev(std::vector<uint64_t>(A17_OT_CELLS * A17_OT_ROWS, 7));
    unsigned long long* dnb = dev(std::vector<unsigned long long>(1, 0));
    ACHK(zkml_tv_a17_otail_dev(da, dst, dm, ntensor, dout, dnb, 0) == 0, "otail launch");
    ACK(cudaDeviceSynchronize());
    const auto o = host(dout, A17_OT_CELLS * A17_OT_ROWS);
    ACHK(host(dnb, 1)[0] == 0, "otail nbad");
    long long n_w = 0, n_z = 0;
    for (int s = 0; s < A17_OT_ROWS; s++) {
        u64 want[A17_OT_CELLS] = {am[s], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (map[s] != A17_NO_TENSOR) {
            u64 tm = 0;
            int tf = -1;
            for (int u = 0; u < A17_OT_ROWS; u++)
                if (map[u] == map[s]) tm = std::max<u64>(tm, am[u]);
            for (int u = A17_OT_ROWS; u-- > 0;)
                if (map[u] == map[s] && am[u] == tm) tf = u;
            const u64 k = am[s], ex = k >> 23, mt = k & 0x7FFFFF, up = mt > A17_M175, g = ex + up;
            const u64 sl = s == tf && tm != 0;
            want[1] = ex;
            want[2] = mt;
            want[3] = up;
            want[4] = up ? mt - A17_M175 - 1 : A17_M175 - mt;
            want[5] = k != 0;
            want[6] = k ? hinv(k) : 0;
            want[7] = sl;
            want[8] = tm == 0;
            want[9] = st[s] == -9 ? 0 : hfi(135 - (i64)g - st[s]);
            want[10] = st[s] == -9 && sl ? hfi((i64)g - 144) : 0;
            n_w += want[10] != 0;
            n_z += want[8];
        }
        for (int j = 0; j < A17_OT_CELLS; j++)
            ACHK(o[(size_t)j * A17_OT_ROWS + s] == want[j], "slot %d cell %d", s, j);
    }
    ACHK(n_w == 1 && n_z > 0, "a -9 tensor and a zero tensor are covered");
    am[32 * 7] = 0x7F800000u;  // Inf on a real slot
    ACK(cudaMemcpy(da, am.data(), am.size() * 4, cudaMemcpyHostToDevice));
    ACHK(zkml_tv_a17_otail_dev(da, dst, dm, ntensor, dout, dnb, 0) == 0, "otail inf launch");
    ACK(cudaDeviceSynchronize());
    ACHK(host(dnb, 1)[0] == 1, "otail inf counted");
    ACHK(zkml_tv_a17_otail_dev(da, dst, dm, 65, dout, dnb, 0) == -2, "ntensor");
    ACHK(zkml_tv_a17_otail_dev(da, nullptr, dm, ntensor, dout, dnb, 0) == -1, "null st");
    ACK(cudaFree(da));
    ACK(cudaFree(dst));
    ACK(cudaFree(dm));
    ACK(cudaFree(dout));
    ACK(cudaFree(dnb));
}

}  // namespace

int main() {
    kat_chunk();
    kat_rgfix();
    kat_otail();
    const bool pass = a_bad == 0 && a_ok > 0;
    printf("TV_A17_PACK_KAT %s checks_ok=%lld checks_bad=%lld\n", pass ? "PASS" : "FAIL", a_ok, a_bad);
    return pass ? 0 : 1;
}

#endif  // TV_A17_PACK_MAIN
