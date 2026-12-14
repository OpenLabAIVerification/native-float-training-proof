// Stage C.2 shared RG table and LogUp leaves on the GPU.
// Author: Deepak Buddha.
//
// GPU side of the RG lookups of zkml-reduction/src/tv/opt_lean_gates.rs: the
// 2^25 shared table and the 194 affine leaves per parameter (195 in chunk 16),
// written as the fraction-tree leaves of cuda/e1ft/e1_ft.cu
// (zkml_e1ft_prove_masked): 6 canonical words (p, q) per leaf, GF(p^3) =
// GF(p)[X]/(X^3 - 7), coordinate 0 first, tree-major, pads (0, 1). No host
// round trip and no format change.
//
//   zkml_tv_rg_build_table_dev  the 2^25 table leaves (mult, gamma - fold)
//                               from the public challenges alone
//   zkml_tv_rg_fold_leaves_dev  the leaves (1, gamma - fold) of n_look lookups
//                               x N rows (N <= 2^19) from the 402 SoA cells,
//                               the 10 bridge atoms and the 4 scalars, by a
//                               CSR descriptor of the affine forms; the table
//                               index of each leaf (0xFFFFFFFF off the table);
//                               1 added to *d_n_bad per leaf off its table
//   zkml_tv_rg_fold_leaves_gain_dev  the same, gain = 1 for chunk 16: 404
//                               cells, atoms 416 and 417 (gsm, gpe) read
//                               cells 402 and 403 (the Pow2E leaf 194)
//   zkml_tv_rg_accum_mult_dev   d_mult[idx] += 1 per leaf (u64 atomics, never
//                               zeroed inside, so the 17 chunks of a step add)
//   zkml_tv_rg_zero_mult_dev    d_mult = 0, once per step
//   zkml_tv_rg_scrub_dev        R-SC3: zero a secret buffer
//   zkml_tv_rg_tuple_cols_dev   the 691 tuple entries (v0, v1, v2, v3)
//   zkml_tv_rg_layout           host: the table range of a leaf kind
//   zkml_tv_rg_*_form_dev,      the same for a form of opt_lean_gates OptForm:
//   zkml_tv_rg_layout_form      0 T7 (as above, gain 0), 1 B3Dense (461
//                               cells, 10 bridge atoms, atoms 0..474), 2
//                               B3Embed (529 cells, 11 bridge atoms with
//                               g_scat, atoms 0..543); the B.3 tuple block is
//                               the 691 entries, then the 64 D63 entries (RgTag
//                               10, table tag 35): 755 (RgTag::ALL_B3 order)
//
// Buffers: d_tab and d_out 16-byte aligned (128-bit stores); every output
// apart from the other outputs and from every input; strides at most 2^40.
// A launcher refuses any other call with -2 before it launches.
//
// Fold (rg_fold): fold = v0 + beta0 v1 + beta1 v2 + beta2 v3 + mu tag and
// q = gamma - fold; table tag b for Range(b), 24 for QBound, 25 + t for the
// tuple block of RgTag t (RgTag::ALL order). A leaf is p = 1, a table entry
// p = mult; both trees feed zkml_e1ft_prove_masked as they are.
//
// Table index e (region 1 blocks largest first, so each block is aligned):
//   [0, 2^24)            (e, 0, 0, 0) tag 24: Range(24) and QBound
//   2^24 + off(b) + x    (x, 0, 0, 0) tag b, x < 2^b, b in 23 22 14 13 10 8 7 4 3 2
//   2^24 + 12608512 + u  tuple entry u < 691 of rg_tuple_table_entries()
//   any other e          pad (0, 0, 0, 0) tag 24, mult 0
// off(b): 23 at 0, 22 at 8388608, 14 at 12582912, 13 at 12599296, 10 at
// 12607488, 8 at 12609536, 7 at 12609792, 4 at 12609920, 3 at 12609936, 2 at
// 12609944; region 1 ends at 12609948 (RG_REGION1_ENTRIES).
//
// A leaf is on the table (rg_check) iff its key is below 2^b (Range(b), and
// QBound with b = 24) or its centered key s is in the key range of its tag
// and (v1, v2, v3) equal the entry of s. Every cell and bridge word must be
// canonical (< p). A malformed descriptor row refuses its leaves.
//
// Constant flow (spec 3.0): build_table, fold_leaves, zero and tuple_cols
// have no branch, index, predicate or MUFU on a secret; flags are 0/1
// integer math behind an opaque barrier and shifts are masked to 0..63.
// The fold loops over its 8 public slots with no secret branch before its
// counter reduction, so no divergent region carries a uniform register
// between arms. Secret pointers come first in each by-value Args
// (taint ptr=0x210..).
// The only index boundary is accum_mult: the address of its atomic is the
// secret table index of a leaf (the LogUp multiplicity step); it reads only
// d_idx and writes only d_mult, with a warp vote (match) on the same index
// and no secret branch or guard. Its count of atomics is data independent,
// but the L2 contention of its address set is not, so k_rg_accum stays
// under open condition OC6 until an R-SC6 entry (seeded-pair timing and
// launch-log checks) and the R-SC4 fixed release close it, or an oblivious
// histogram replaces it; no hiding-on claim covers it before that. A caller
// that refuses a chunk (n_bad > 0) scrubs d_idx, the leaves and d_mult with
// zkml_tv_rg_scrub_dev.
//
// Build (library): nvcc -std=c++17 -arch=sm_90 -O3 -cubin rg_table.cu
// Build (harness): nvcc -std=c++17 -arch=sm_90 -O3 -DTV_RG_TABLE_MAIN
//                  rg_table.cu -o rg_table
// Run: rg_table selftest | kat <rg_kat.bin>
//      | all <rg_kat.bin> <rg_k19.bin> <rg_c16.bin> [reps]
//      | san <rg_kat.bin> <rg_k19.bin> <rg_c16.bin> (1 rep, for compute-sanitizer)

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include <vector>

extern "C" {

// Public challenges, canonical words, coordinate 0 first: the shift gamma,
// the fold coefficients beta[0..2] and the tag coefficient mu.
typedef struct {
    uint64_t gamma[3];
    uint64_t beta[3][3];
    uint64_t mu[3];
} ZkmlTvRgCh;

// The affine leaves (RgLookupSpec of opt_lean_gates), host arrays, public.
typedef struct {
    uint32_t n_look;             // 1..1024 lookups
    uint32_t n_terms;            // terms over all forms
    const uint32_t* look;        // 4 words per lookup: kind (0 Range, 1 QBound, 2 Tuple), arg, table tag, 0
    const uint32_t* form_ptr;    // 4 n_look + 1 term offsets; forms key, v1, v2, v3 of lookup j at 4j..4j+3
    const uint32_t* term_atom;   // cells 0..401, bridge 402..411, c, c_e, c_f, s_T, gain gsm 416, gpe 417
    const uint64_t* term_coef;   // canonical coefficient of each term
    const uint64_t* form_const;  // 2 canonical words per form: const_offset, dmask_coef
} ZkmlTvRgDesc;
}

#define TV_RG_BW 23, 22, 14, 13, 10, 8, 7, 4, 3, 2
#define TV_RG_BOFF 0, 8388608, 12582912, 12599296, 12607488, 12609536, 12609792, 12609920, 12609936, 12609944
#define TV_RG_TBASE 0, 50, 79, 107, 133, 158, 186, 239, 287, 437, 691
#define TV_RG_TLO 0, 0, 0, 0, 0, 0, 0, 2, -135, 1
#define TV_RG_TBASE_B3 TV_RG_TBASE, 755
#define TV_RG_TLO_B3 TV_RG_TLO, 0
#ifndef TV_RG_MAXREG_B3
#define TV_RG_MAXREG_B3 96
#endif

namespace tv_rg {

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;

constexpr u64 P = 0xFFFFFFFF00000001ull;
constexpr u64 R64 = 0xFFFFFFFFull;           // 2^64 mod p
constexpr u64 RINV = 0xFFFFFFFE00000001ull;  // 2^-64 = 2^128 mod p
constexpr u64 P2_M135 = 1ull << 57;          // 2^-135, since 2^192 = 1
constexpr u64 P2_M149 = 1ull << 43;          // 2^-149
constexpr u64 NTAB = 1ull << 25;
constexpr u64 R0 = 1ull << 24;
constexpr u64 R1_ENTRIES = 12609948;
constexpr u64 TOFF = 12608512;
constexpr u32 NONE = 0xFFFFFFFFu;
constexpr u32 NTUPLE = 691;
constexpr int NBLK = 10, NTAGS = 10;
constexpr u32 NCELLS = 402, NBRIDGE = 10, NATOMS = 416;
constexpr u32 NCELLS_G = NCELLS + 2, NATOMS_G = NATOMS + 2;  // chunk 16: gsm, gpe
// Device atom codes: cells 0..403 (gsm, gpe are 402, 403), bridge 404..413,
// then c, c_e, c_f, s_T.
constexpr u32 D_BR = NCELLS_G, D_C = D_BR + NBRIDGE, D_CE = D_C + 1, D_CF = D_C + 2, D_ST = D_C + 3;
inline u32 dev_atom(u32 at) { return at < NCELLS ? at : at >= NATOMS ? at - NATOMS + NCELLS : at + 2; }
static_assert(D_ST == 417, "device atom codes");
// The B.3 forms: device atom code = atom index (cells, bridge, 4 scalars).
constexpr u32 NTUPLE_B3 = 755;
constexpr int NTAGS_B3 = 11, T_D63 = 10;
constexpr u32 NCELLS_B3D = 461, NCELLS_B3E = 529, NBRIDGE_B3E = 11;
inline u32 form_cells(int f) { return f == 2 ? NCELLS_B3E : f == 1 ? NCELLS_B3D : NCELLS; }
inline u32 form_bridge(int f) { return f == 2 ? NBRIDGE_B3E : NBRIDGE; }
inline u32 form_atoms(int f) { return f == 0 ? NATOMS : form_cells(f) + form_bridge(f) + 4; }
static_assert(NTUPLE_B3 <= 1024, "the B.3 tuples fit the 1024-entry tuple block");
constexpr long long MAX_N = 1ll << 19;
constexpr u64 MAX_STRIDE = 1ull << 40;
constexpr u32 MAX_LOOK = 1024;
constexpr int TPB = 256;

__constant__ u32 c_bw[NBLK] = {TV_RG_BW};
__constant__ u32 c_boff[NBLK] = {TV_RG_BOFF};
__constant__ u32 c_tbase[NTAGS + 1] = {TV_RG_TBASE};
__constant__ int c_tlo[NTAGS] = {TV_RG_TLO};
static const u32 h_bw[NBLK] = {TV_RG_BW};
static const u32 h_boff[NBLK] = {TV_RG_BOFF};
static const u32 h_tbase[NTAGS + 1] = {TV_RG_TBASE};
static const int h_tlo[NTAGS] = {TV_RG_TLO};
__constant__ u32 c_tbase_b3[NTAGS_B3 + 1] = {TV_RG_TBASE_B3};
__constant__ int c_tlo_b3[NTAGS_B3] = {TV_RG_TLO_B3};
static const u32 h_tbase_b3[NTAGS_B3 + 1] = {TV_RG_TBASE_B3};
static const int h_tlo_b3[NTAGS_B3] = {TV_RG_TLO_B3};

#define RGD __device__ __forceinline__

// ---- Constant-flow integer and field helpers (canonical Goldilocks words)

RGD u64 opq(u64 x) {
    asm volatile("" : "+l"(x));
    return x;
}
RGD u64 msk(u64 c) { return opq(0ull - (c & 1ull)); }
RGD u64 sel(u64 c, u64 a, u64 b) {
    const u64 m = msk(c);
    return (a & m) | (b & ~m);
}
RGD u64 lt(u64 a, u64 b) { return opq(((~a & b) | (~(a ^ b) & (a - b))) >> 63); }
RGD u64 nz(u64 x) { return opq((x | (0ull - x)) >> 63); }
RGD u64 eq(u64 a, u64 b) { return 1ull ^ nz(a ^ b); }
RGD u64 slt(u64 a, u64 b) { return lt(a ^ (1ull << 63), b ^ (1ull << 63)); }
RGD u64 smin(u64 a, u64 b) { return sel(slt(a, b), a, b); }
RGD u64 smax(u64 a, u64 b) { return sel(slt(a, b), b, a); }
RGD u64 sh1(u64 s) { return 1ull << (s & 63ull); }
RGD u64 cy3(u64 a, u64 b, u64 s) { return opq(((a & b) | ((a | b) & ~s)) >> 63); }

RGD u64 fa(u64 a, u64 b) {
    const u64 s0 = a + b;
    u64 s = s0 + (R64 & msk(cy3(a, b, s0)));
    s -= P & msk(1ull ^ lt(s, P));
    return s;
}
RGD u64 fs(u64 a, u64 b) { return (a - b) + (P & msk(lt(a, b))); }
// Any 64-bit a, b; canonical result.
RGD u64 fm(u64 a, u64 b) {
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
// The canonical word of a signed value (its two's complement bits).
RGD u64 fi(u64 s) { return sel(s >> 63, s + P, s); }
// 2^e mod p for e < 256.
RGD u64 p2u8(u64 e) {
    u64 p = 1ull << (e & 31ull);
    p = sel((e >> 5) & 1ull, fm(p, 1ull << 32), p);
    p = sel((e >> 6) & 1ull, fm(p, R64), p);
    p = sel((e >> 7) & 1ull, fm(p, RINV), p);
    return p;
}

RGD u64 warp_sum(u64 x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    return x;
}

// (v1, v2, v3) of the entry at key lo(t) + pp of tuple tag t (rg_tuple_entry);
// t is public, pp may be secret (any value: off the range the entry is junk).
RGD void tuple_vals(u32 t, u64 pp, u64& e1, u64& e2, u64& e3) {
    const u64 k = pp & 63ull;
    e2 = 0;
    e3 = 0;
    switch (t) {
        case 0:
        case 1:
        case 2:
        case 3:
            e1 = (sh1(k - 1) - 1) & msk(nz(k));
            e2 = nz(k);
            if (t == 0) e3 = sh1(smax(smin(62 - k, 24), 0));
            break;
        case 4:
        case 5:
            e1 = sh1(k);
            break;
        case 6:
            e1 = sh1(k);
            e2 = sh1(smax(smin(53 - k, 24), 0));
            break;
        case 7: {
            const u64 kk = (pp + 2) & 63ull;
            e1 = sh1(kk);
            e2 = sh1(smax(smin(51 - kk, 24), 0));
            break;
        }
        case 8:
            e1 = fm(p2u8(pp & 255ull), P2_M135);
            break;
        default:
            e1 = fm(p2u8(pp & 255ull), P2_M149);
            break;
    }
}

// tuple_vals of the B.3 block: tag 10 is D63 (the D49 family with qcap).
RGD void tuple_vals_b3(u32 t, u64 pp, u64& e1, u64& e2, u64& e3) {
    if (t == (u32)T_D63) {
        const u64 k = pp & 63ull;
        e1 = (sh1(k - 1) - 1) & msk(nz(k));
        e2 = nz(k);
        e3 = sh1(smax(smin(62 - k, 24), 0));
        return;
    }
    tuple_vals(t, pp, e1, e2, e3);
}

// tuple_vals with no branch on t: every family is computed, then selected.
RGD void tuple_bf(u64 t, u64 pp, u64& e1, u64& e2, u64& e3) {
    const u64 k = pp & 63ull, kk = (pp + 2) & 63ull;
    const u64 a1 = (sh1(k - 1) - 1) & msk(nz(k)), a2 = nz(k), a3 = sh1(smax(smin(62 - k, 24), 0));
    const u64 s1 = sh1(k), c2 = sh1(smax(smin(53 - k, 24), 0));
    const u64 d1 = sh1(kk), d2 = sh1(smax(smin(51 - kk, 24), 0));
    const u64 ef = fm(p2u8(pp & 255ull), sel(eq(t, 8), P2_M135, P2_M149));
    const u64 g_a = lt(t, 4), g_s = lt(t, 7) & (1ull ^ g_a), g6 = eq(t, 6), g7 = eq(t, 7);
    e1 = sel(g_a, a1, sel(g_s, s1, sel(g7, d1, ef)));
    e2 = sel(g_a, a2, sel(g6, c2, sel(g7, d2, 0)));
    e3 = sel(eq(t, 0), a3, 0);
}

// tuple_bf of the B.3 block: D63 (tag 10) joins the D49 family with qcap.
RGD void tuple_bf_b3(u64 t, u64 pp, u64& e1, u64& e2, u64& e3) {
    const u64 k = pp & 63ull, kk = (pp + 2) & 63ull;
    const u64 a1 = (sh1(k - 1) - 1) & msk(nz(k)), a2 = nz(k), a3 = sh1(smax(smin(62 - k, 24), 0));
    const u64 s1 = sh1(k), c2 = sh1(smax(smin(53 - k, 24), 0));
    const u64 d1 = sh1(kk), d2 = sh1(smax(smin(51 - kk, 24), 0));
    const u64 ef = fm(p2u8(pp & 255ull), sel(eq(t, 8), P2_M135, P2_M149));
    const u64 d63 = eq(t, T_D63);
    const u64 g_a = lt(t, 4) | d63, g_s = lt(t, 7) & (1ull ^ g_a), g6 = eq(t, 6), g7 = eq(t, 7);
    e1 = sel(g_a, a1, sel(g_s, s1, sel(g7, d1, ef)));
    e2 = sel(g_a, a2, sel(g6, c2, sel(g7, d2, 0)));
    e3 = sel(eq(t, 0) | d63, a3, 0);
}

struct Ch {
    u64 g[3], b[9], mu[3];
};

// q = gamma - (v0 + beta0 v1 + beta1 v2 + beta2 v3 + mu tag).
RGD void qfold(const Ch& c, u64 tag, u64 v0, u64 v1, u64 v2, u64 v3, u64& q0, u64& q1, u64& q2) {
    u64 q[3];
#pragma unroll
    for (int h = 0; h < 3; h++) {
        const u64 s = fa(fa(fm(c.mu[h], tag), fm(c.b[h], v1)), fa(fm(c.b[3 + h], v2), fm(c.b[6 + h], v3)));
        q[h] = fs(c.g[h], s);
    }
    q0 = fs(q[0], v0);
    q1 = q[1];
    q2 = q[2];
}

RGD void st6(u64* o, u64 p0, u64 p1, u64 p2, u64 q0, u64 q1, u64 q2) {
    ulonglong2* v = reinterpret_cast<ulonglong2*>(o);
    v[0] = make_ulonglong2(p0, p1);
    v[1] = make_ulonglong2(p2, q0);
    v[2] = make_ulonglong2(q1, q2);
}

// Public: (tag, v0..v3) of table entry e.
RGD void tab_entry(u64 e, u64& tag, u64& v0, u64& v1, u64& v2, u64& v3) {
    tag = 24;
    v0 = v1 = v2 = v3 = 0;
    if (e < R0) {
        v0 = e;
        return;
    }
    const u64 r = e - R0;
#pragma unroll
    for (int k = 0; k < NBLK; k++) {
        const u64 o = c_boff[k], w = c_bw[k];
        if (r >= o && r < o + (1ull << w)) {
            tag = w;
            v0 = r - o;
        }
    }
    if (r >= TOFF && r < TOFF + NTUPLE) {
        const u32 u = (u32)(r - TOFF);
        u32 t = 0;
#pragma unroll
        for (int k = 1; k < NTAGS; k++) t = u >= c_tbase[k] ? (u32)k : t;
        const u64 pp = u - c_tbase[t];
        tag = 25 + t;
        v0 = fi((u64)((i64)c_tlo[t] + (i64)pp));
        tuple_vals(t, pp, v1, v2, v3);
    }
}

// tab_entry with the 755-entry B.3 tuple block.
RGD void tab_entry_b3(u64 e, u64& tag, u64& v0, u64& v1, u64& v2, u64& v3) {
    tag = 24;
    v0 = v1 = v2 = v3 = 0;
    if (e < R0) {
        v0 = e;
        return;
    }
    const u64 r = e - R0;
#pragma unroll
    for (int k = 0; k < NBLK; k++) {
        const u64 o = c_boff[k], w = c_bw[k];
        if (r >= o && r < o + (1ull << w)) {
            tag = w;
            v0 = r - o;
        }
    }
    if (r >= TOFF && r < TOFF + NTUPLE_B3) {
        const u32 u = (u32)(r - TOFF);
        u32 t = 0;
#pragma unroll
        for (int k = 1; k < NTAGS_B3; k++) t = u >= c_tbase_b3[k] ? (u32)k : t;
        const u64 pp = u - c_tbase_b3[t];
        tag = 25 + t;
        v0 = fi((u64)((i64)c_tlo_b3[t] + (i64)pp));
        tuple_vals_b3(t, pp, v1, v2, v3);
    }
}

// ---- Kernels (by-value Args, secret pointers first)

struct RgTabArgs {
    uint64_t* tab;                   // 0x210
    const unsigned long long* mult;  // 0x218 (null: p = 0)
    Ch ch;
};

// One lookup of a fold launch, packed on the host from the descriptor (all
// public): key terms 0..MAXK-1, then the 1 term of each value form v1..v3.
constexpr int FS = 8, MAXK = 16, NSLOT_T = MAXK + 3;
// The key term cap of a B.3 form: 8 keeps k_rg_fold_b3 within 96 registers.
constexpr int MAXK_B3 = 8;
constexpr u32 PADA = 0xFFFFu;  // a padding term: value 0, no load check
struct RgSlot {
    u64 base, tlo, tn, ttag;
    u64 k0[4], kd[4];
    u64 coef[NSLOT_T];
    u32 atom[NSLOT_T];
    u32 j, cnt, ok, b, tag, pad_;
};

struct RgFoldArgs {
    const uint64_t* cols;        // 0x210
    const uint64_t* bridge;      // 0x218
    const unsigned char* dmask;  // 0x220 (null: every row decays)
    const uint32_t* c;           // 0x228 (never null: g_zero if unread)
    const int* tiles;            // 0x230 (never null: g_zero, shift 31)
    uint64_t* out;               // 0x238
    uint32_t* idx;               // 0x240
    unsigned long long* nbad;    // 0x248
    uint64_t stride, bstride, ostride;
    long long n;
    uint32_t tile_shift, pad_;
    Ch ch;
    RgSlot s[FS];
    uint32_t d_br, d_c;  // B.3: the first bridge and scalar atom codes
};
static_assert(offsetof(RgFoldArgs, nbad) == 56, "taint offsets");
static_assert(sizeof(RgFoldArgs) <= 4096, "kernel parameter block");

struct RgAccArgs {
    const uint32_t* idx;         // 0x210
    unsigned long long* mult;    // 0x218
    unsigned long long* nnone;   // 0x220 (may be null)
    uint64_t istride;
    long long n;
};

struct RgZeroArgs {
    uint64_t* p;  // 0x210
    uint64_t nw;
};

struct RgColsArgs {
    uint64_t* out;  // 0x210
};

__global__ void __launch_bounds__(TPB) k_rg_table(const __grid_constant__ RgTabArgs a) {
    for (u64 e = (u64)blockIdx.x * TPB + threadIdx.x; e < NTAB; e += (u64)gridDim.x * TPB) {
        u64 tag, v0, v1, v2, v3, q0, q1, q2;
        tab_entry(e, tag, v0, v1, v2, v3);
        qfold(a.ch, tag, v0, v1, v2, v3, q0, q1, q2);
        const u64 m = a.mult != nullptr ? (u64)a.mult[e] : 0ull;
        st6(a.tab + 6 * e, m, 0, 0, q0, q1, q2);
    }
}

__global__ void __launch_bounds__(TPB) k_rg_table_b3(const __grid_constant__ RgTabArgs a) {
    for (u64 e = (u64)blockIdx.x * TPB + threadIdx.x; e < NTAB; e += (u64)gridDim.x * TPB) {
        u64 tag, v0, v1, v2, v3, q0, q1, q2;
        tab_entry_b3(e, tag, v0, v1, v2, v3);
        qfold(a.ch, tag, v0, v1, v2, v3, q0, q1, q2);
        const u64 m = a.mult != nullptr ? (u64)a.mult[e] : 0ull;
        st6(a.tab + 6 * e, m, 0, 0, q0, q1, q2);
    }
}

__device__ unsigned char g_one = 1;
__device__ u64 g_zero = 0;

// The value of device atom code `at` (public) in row r: a cell or bridge word
// (refused unless canonical), a scalar, or 0. One load from a selected
// address. Codes 402 and 403 (gsm, gpe) occur only with gain = 1, when d_cols
// holds 404 columns.
template <bool MONT>
RGD u64 atom_val(const RgFoldArgs& a, u32 at, u64 r, u64 cw, u64 ce, u64 cf, u64 st, u64& bad) {
    const u64 isc = at < D_BR ? 1ull : 0ull;
    const u64 isb = at >= D_BR && at < D_C ? 1ull : 0ull;
    const u64 bi = isb ? (u64)(at - D_BR) : 0ull;
    const u64 pc = (u64)a.cols + 8 * ((u64)at * a.stride + r);
    const u64 pb = (u64)a.bridge + 8 * (bi * a.bstride + r);
    u64 x = *reinterpret_cast<const u64*>(sel(isc, pc, sel(isb, pb, (u64)&g_zero)));
    const u64 isw = isc | isb;
    bad |= isw & (1ull ^ lt(x, P));
    if (MONT) x = fm(x, RINV);
    const u64 sc = sel(eq(at, D_C), cw, sel(eq(at, D_CE), ce, sel(eq(at, D_CF), cf, sel(eq(at, D_ST), st, 0))));
    return sel(isw, x, sc);
}

// atom_val of a B.3 form: the bridge and scalar codes start at a.d_br, a.d_c.
template <bool MONT>
RGD u64 atom_val_b3(const RgFoldArgs& a, u32 at, u64 r, u64 cw, u64 ce, u64 cf, u64 st, u64& bad) {
    const u32 dbr = a.d_br, dc = a.d_c;
    const u64 isc = lt(at, dbr);
    const u64 isb = (1ull ^ isc) & lt(at, dc);
    const u64 bi = ((u64)at - dbr) & msk(isb);
    const u64 pc = (u64)a.cols + 8 * ((u64)at * a.stride + r);
    const u64 pb = (u64)a.bridge + 8 * (bi * a.bstride + r);
    u64 x = *reinterpret_cast<const u64*>(sel(isc, pc, sel(isb, pb, (u64)&g_zero)));
    const u64 isw = isc | isb;
    bad |= isw & (1ull ^ lt(x, P));
    if (MONT) x = fm(x, RINV);
    const u32 k = at - dc;
    const u64 sc = sel(eq(k, 0), cw, sel(eq(k, 1), ce, sel(eq(k, 2), cf, sel(eq(k, 3), st, 0))));
    return sel(isw, x, sc);
}

// One row per thread, rolled FS slot loop (public index) to prevent --device-c
// register spills, NK key terms and NV (0 or 1) terms per value form.
template <int NK, int NV, bool MONT, bool WIDX, bool WOUT>
__global__ void __launch_bounds__(TPB) k_rg_fold(const __grid_constant__ RgFoldArgs a) {
    __shared__ unsigned long long part[TPB / 32];
    const u64 i = (u64)blockIdx.x * TPB + threadIdx.x;
    const u64 live = i < (u64)a.n ? 1ull : 0ull;
    const u64 r = sel(live, i, 0);
    const u64 cw = (u64)a.c[0];
    const u64 ce = (cw >> 23) & 0xFFull, cf = cw & 0x7FFFFFull;
    const u64 pdm = sel(a.dmask != nullptr ? 1ull : 0ull, (u64)a.dmask + r, (u64)&g_one);
    const u64 dm = nz((u64)*reinterpret_cast<const unsigned char*>(pdm));
    const u64 st = fi((u64)(i64)a.tiles[r >> a.tile_shift]);
    u64 nb = 0;
#pragma unroll 1
    for (int k = 0; k < FS; k++) {
        const RgSlot& s = a.s[k];
        u64 bad = 0, f[4];
        f[0] = fa(s.k0[0], s.kd[0] & msk(dm));
#pragma unroll
        for (int t = 0; t < NK; t++) f[0] = fa(f[0], fm(s.coef[t], atom_val<MONT>(a, s.atom[t], r, cw, ce, cf, st, bad)));
#pragma unroll
        for (int h = 1; h < 4; h++) {
            f[h] = 0;
            if (NV > 0) {
                const u64 x = atom_val<MONT>(a, s.atom[MAXK + h - 1], r, cw, ce, cf, st, bad);
                f[h] = fa(fa(s.k0[h], s.kd[h] & msk(dm)), fm(s.coef[MAXK + h - 1], x));
            }
        }
        const u64 key = f[0];
        u64 mem, e;
        if (NV > 0) {
            const u64 pos = fs(key, s.tlo);
            u64 e1, e2, e3;
            tuple_bf(s.tag, pos, e1, e2, e3);
            mem = lt(pos, s.tn) & eq(f[1], e1) & eq(f[2], e2) & eq(f[3], e3);
            e = s.base + pos;
        } else {
            mem = lt(key, sh1(s.b));
            e = s.base + key;
        }
        mem &= (1ull ^ bad) & (u64)s.ok & live;
        nb += (u64)s.cnt & live & (1ull ^ mem);
        const u64 at = (u64)s.j * a.ostride + i;
        if (WIDX) a.idx[at] = (u32)sel(mem, e, NONE);
        if (WOUT) {
            u64 q0, q1, q2;
            qfold(a.ch, s.ttag, key, f[1], f[2], f[3], q0, q1, q2);
            st6(a.out + 6 * at, live, 0, 0, sel(live, q0, 1), sel(live, q1, 0), sel(live, q2, 0));
        }
    }
    const u64 ws = warp_sum(nb);
    if ((threadIdx.x & 31u) == 0) part[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 tot = 0;
#pragma unroll
        for (int w = 0; w < TPB / 32; w++) tot += part[w];
        atomicAdd(a.nbad, (unsigned long long)tot);
    }
}

// k_rg_fold of a B.3 form: runtime bridge and scalar codes, D63 tuples, and
// a rolled slot loop (public index) to stay within TV_RG_MAXREG_B3.
template <int NK, int NV, bool MONT, bool WIDX, bool WOUT>
__global__ void __maxnreg__(TV_RG_MAXREG_B3) k_rg_fold_b3(const __grid_constant__ RgFoldArgs a) {
    __shared__ unsigned long long part[TPB / 32];
    const u64 i = (u64)blockIdx.x * TPB + threadIdx.x;
    const u64 live = i < (u64)a.n ? 1ull : 0ull;
    const u64 r = sel(live, i, 0);
    const u64 cw = (u64)a.c[0];
    const u64 ce = (cw >> 23) & 0xFFull, cf = cw & 0x7FFFFFull;
    const u64 pdm = sel(a.dmask != nullptr ? 1ull : 0ull, (u64)a.dmask + r, (u64)&g_one);
    const u64 dm = nz((u64)*reinterpret_cast<const unsigned char*>(pdm));
    const u64 st = fi((u64)(i64)a.tiles[r >> a.tile_shift]);
    u64 nb = 0;
    // k from blockIdx.y, not 0: sass_taint models CS2R as 1 register.
#pragma unroll 1
    for (u32 k = blockIdx.y; k < (u32)FS; k += gridDim.y) {
        const RgSlot& s = a.s[k];
        u64 bad = 0, f[4];
        f[0] = fa(s.k0[0], s.kd[0] & msk(dm));
#pragma unroll
        for (int t = 0; t < NK; t++)
            f[0] = fa(f[0], fm(s.coef[t], atom_val_b3<MONT>(a, s.atom[t], r, cw, ce, cf, st, bad)));
#pragma unroll
        for (int h = 1; h < 4; h++) {
            f[h] = 0;
            if (NV > 0) {
                const u64 x = atom_val_b3<MONT>(a, s.atom[MAXK + h - 1], r, cw, ce, cf, st, bad);
                f[h] = fa(fa(s.k0[h], s.kd[h] & msk(dm)), fm(s.coef[MAXK + h - 1], x));
            }
        }
        const u64 key = f[0];
        u64 mem, e;
        if (NV > 0) {
            const u64 pos = fs(key, s.tlo);
            u64 e1, e2, e3;
            tuple_bf_b3(s.tag, pos, e1, e2, e3);
            mem = lt(pos, s.tn) & eq(f[1], e1) & eq(f[2], e2) & eq(f[3], e3);
            e = s.base + pos;
        } else {
            mem = lt(key, sh1(s.b));
            e = s.base + key;
        }
        mem &= (1ull ^ bad) & (u64)s.ok & live;
        nb += (u64)s.cnt & live & (1ull ^ mem);
        const u64 at = (u64)s.j * a.ostride + i;
        if (WIDX) a.idx[at] = (u32)sel(mem, e, NONE);
        if (WOUT) {
            u64 q0, q1, q2;
            qfold(a.ch, s.ttag, key, f[1], f[2], f[3], q0, q1, q2);
            st6(a.out + 6 * at, live, 0, 0, sel(live, q0, 1), sel(live, q1, 0), sel(live, q2, 0));
        }
    }
    const u64 ws = warp_sum(nb);
    if ((threadIdx.x & 31u) == 0) part[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 tot = 0;
#pragma unroll
        for (int w = 0; w < TPB / 32; w++) tot += part[w];
        atomicAdd(a.nbad, (unsigned long long)tot);
    }
}

// The index boundary: the atomic address is the secret table index.
// Warp aggregation: the lowest lane of each equal-index group adds the group
// size; every other lane adds 0 to its own slot of the sink (tail pads, which
// stay 0), so the atomic count and the branch structure are data independent.
constexpr u64 SINK = 1ull << 20;
static_assert(NTAB - SINK >= R0 + R1_ENTRIES, "the sink lies in the tail pads");

// One leaf per thread (no loop, so the match runs converged); CNT adds the
// off-table leaves to *nnone, one atomic per block.
template <bool CNT>
__global__ void __launch_bounds__(TPB) k_rg_accum(const __grid_constant__ RgAccArgs a) {
    __shared__ unsigned long long part[TPB / 32];
    const u64 j = blockIdx.y;
    const u32 lane = threadIdx.x & 31u;
    const u64 i = (u64)blockIdx.x * TPB + threadIdx.x;
    const u64 live = i < (u64)a.n ? 1ull : 0ull;
    const u64 sink = NTAB - SINK + ((((u64)blockIdx.y * gridDim.x + blockIdx.x) * TPB + threadIdx.x) & (SINK - 1));
    const u32 v = (u32)sel(live, a.idx[j * a.istride + sel(live, i, 0)], NONE);
    const u64 ok = lt(v, NTAB);
    const u32 grp = __match_any_sync(0xFFFFFFFFu, v);
    const u64 take = eq(lane, (u32)(__ffs(grp) - 1)) & ok;
    atomicAdd(a.mult + sel(take, v, sink), (unsigned long long)(take * (u64)__popc(grp)));
    if (CNT) {
        const u64 ws = warp_sum((1ull ^ ok) & live);
        if (lane == 0) part[threadIdx.x >> 5] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            u64 tot = 0;
#pragma unroll
            for (int w = 0; w < TPB / 32; w++) tot += part[w];
            atomicAdd(a.nnone, (unsigned long long)tot);
        }
    }
}

__global__ void __launch_bounds__(TPB) k_rg_zero(const __grid_constant__ RgZeroArgs a) {
    for (u64 w = (u64)blockIdx.x * TPB + threadIdx.x; w < a.nw; w += (u64)gridDim.x * TPB) a.p[w] = 0ull;
}

__global__ void __launch_bounds__(TPB) k_rg_tuple_cols(const __grid_constant__ RgColsArgs a) {
    const u32 u = blockIdx.x * TPB + threadIdx.x;
    if (u >= NTUPLE) return;
    u32 t = 0;
#pragma unroll
    for (int k = 1; k < NTAGS; k++) t = u >= c_tbase[k] ? (u32)k : t;
    const u64 pp = u - c_tbase[t];
    u64 e1, e2, e3;
    tuple_vals(t, pp, e1, e2, e3);
    u64* o = a.out + 4 * (u64)u;
    o[0] = fi((u64)((i64)c_tlo[t] + (i64)pp));
    o[1] = e1;
    o[2] = e2;
    o[3] = e3;
}

__global__ void __launch_bounds__(TPB) k_rg_tuple_cols_b3(const __grid_constant__ RgColsArgs a) {
    const u32 u = blockIdx.x * TPB + threadIdx.x;
    if (u >= NTUPLE_B3) return;
    u32 t = 0;
#pragma unroll
    for (int k = 1; k < NTAGS_B3; k++) t = u >= c_tbase_b3[k] ? (u32)k : t;
    const u64 pp = u - c_tbase_b3[t];
    u64 e1, e2, e3;
    tuple_vals_b3(t, pp, e1, e2, e3);
    u64* o = a.out + 4 * (u64)u;
    o[0] = fi((u64)((i64)c_tlo_b3[t] + (i64)pp));
    o[1] = e1;
    o[2] = e2;
    o[3] = e3;
}

// ---- Host side

inline bool ch_ok(const ZkmlTvRgCh& c, Ch& o) {
    bool ok = true;
    for (int h = 0; h < 3; h++) {
        o.g[h] = c.gamma[h];
        o.mu[h] = c.mu[h];
        ok = ok && c.gamma[h] < P && c.mu[h] < P;
        for (int i = 0; i < 3; i++) {
            o.b[3 * i + h] = c.beta[i][h];
            ok = ok && c.beta[i][h] < P;
        }
    }
    return ok;
}

inline unsigned blocks_of(u64 n, unsigned cap) {
    const u64 b = (n + TPB - 1) / TPB;
    return (unsigned)(b < cap ? (b ? b : 1) : cap);
}

inline int launched() { return (int)cudaPeekAtLastError(); }

// Byte span [p, p + len) of a device buffer, exact in 128 bits; null is empty.
typedef unsigned __int128 u128;
struct Span {
    u128 p, len;
};
inline Span span(const void* p, u128 len) { return Span{(u128)(uintptr_t)p, p != nullptr ? len : 0}; }
inline Span soa_span(const void* p, uint64_t stride, long long n, u32 ncols, u32 width) {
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

// The inputs a packed lookup reads: 1 cells, 2 bridge, 4 c (c, c_e, c_f), 8 s_T.
inline u32 slot_reads(const RgSlot& s, u32 dbr = D_BR, u32 dc = D_C) {
    u32 m = 0;
    for (int t = 0; t < NSLOT_T; t++) {
        const u32 at = s.atom[t];
        if (at == PADA) continue;
        if (at < dbr) m |= 1;
        else if (at < dc) m |= 2;
        else if (at < dc + 3) m |= 4;
        else if (at == dc + 3) m |= 8;
    }
    return m;
}

// Host: pack lookup j of the descriptor into a slot. Returns the class
// (key bucket 1, 4, 16 times value terms 0 or 1) or -1 for a lookup too long
// for the kernels; a malformed row (an atom at or past natoms, a reserved
// word not 0) becomes an ok = 0 slot of class 0. form > 0: the B.3 tags and
// identity atom codes.
inline int pack_slot(const ZkmlTvRgDesc& d, u32 j, u32 natoms, RgSlot& s, int form = 0) {
    s = RgSlot{};
    s.j = j;
    s.cnt = 1;
    for (int t = 0; t < NSLOT_T; t++) s.atom[t] = PADA;
    const u32 kind = d.look[4 * j], arg = d.look[4 * j + 1], ttag = d.look[4 * j + 2];
    const u32 ntags = form ? (u32)NTAGS_B3 : (u32)NTAGS;
    const u32* tb = form ? h_tbase_b3 : h_tbase;
    const int* tl = form ? h_tlo_b3 : h_tlo;
    bool ok = d.look[4 * j + 3] == 0;
    u64 base = 0;
    if (kind == 2) {
        ok = ok && arg < ntags && ttag == 25 + arg;
        if (ok) base = R0 + TOFF + tb[arg];
    } else if (kind == 1) {
        ok = ok && arg == 24 && ttag == 24;
    } else if (kind == 0) {
        bool w = arg == 24;
        for (int k = 0; k < NBLK; k++) {
            if (h_bw[k] == arg) {
                w = true;
                base = R0 + h_boff[k];
            }
        }
        ok = ok && w && ttag == arg;
    } else {
        ok = false;
    }
    u32 nt[4] = {0, 0, 0, 0};
    for (int h = 0; h < 4 && ok; h++) {
        const u32 fo = 4 * j + h, t0 = d.form_ptr[fo], t1 = d.form_ptr[fo + 1];
        const u64 k0 = d.form_const[2 * fo], kd = d.form_const[2 * fo + 1];
        ok = t0 <= t1 && t1 <= d.n_terms && k0 < P && kd < P;
        if (h > 0 && kind != 2) ok = ok && t0 == t1 && k0 == 0 && kd == 0;
        for (u32 t = t0; t < t1 && ok; t++) ok = d.term_atom[t] < natoms && d.term_coef[t] < P;
        if (ok) nt[h] = t1 - t0;
    }
    if (!ok) {
        s.ttag = ttag;
        return 0;
    }
    if (nt[0] > (u32)(form ? MAXK_B3 : MAXK) || nt[1] > 1 || nt[2] > 1 || nt[3] > 1) return -1;
    s.ok = 1;
    s.base = base;
    s.ttag = ttag;
    s.b = kind == 1 ? 24u : arg;
    if (kind == 2) {
        s.tag = arg;
        s.tlo = (u64)(i64)tl[arg] + ((i64)tl[arg] < 0 ? P : 0);
        s.tn = tb[arg + 1] - tb[arg];
    }
    for (int h = 0; h < 4; h++) {
        const u32 fo = 4 * j + h, t0 = d.form_ptr[fo];
        s.k0[h] = d.form_const[2 * fo];
        s.kd[h] = d.form_const[2 * fo + 1];
        for (u32 t = 0; t < nt[h]; t++) {
            const int slot = h == 0 ? (int)t : MAXK + h - 1;
            const u32 at = d.term_atom[t0 + t];
            s.atom[slot] = form ? at : dev_atom(at);
            s.coef[slot] = d.term_coef[t0 + t];
        }
    }
    const int kb = nt[0] <= 1 ? 0 : nt[0] <= 4 ? 1 : 2;
    return kb + (kind == 2 ? 3 : 0);
}

template <int NK, int NV, bool MONT, bool WIDX, bool WOUT, bool B3>
void launch_fold_k(dim3 g, cudaStream_t st, const RgFoldArgs& a) {
    if constexpr (B3) {
        k_rg_fold_b3<NK, NV, MONT, WIDX, WOUT><<<g, TPB, 0, st>>>(a);
    } else {
        k_rg_fold<NK, NV, MONT, WIDX, WOUT><<<g, TPB, 0, st>>>(a);
    }
}

template <int NK, int NV, bool MONT, bool B3>
void launch_fold_w(dim3 g, cudaStream_t st, const RgFoldArgs& a) {
    if (a.idx && a.out) {
        launch_fold_k<NK, NV, MONT, true, true, B3>(g, st, a);
    } else if (a.idx) {
        launch_fold_k<NK, NV, MONT, true, false, B3>(g, st, a);
    } else {
        launch_fold_k<NK, NV, MONT, false, true, B3>(g, st, a);
    }
}

template <int NK, int NV, bool B3>
void launch_fold_m(dim3 g, cudaStream_t st, const RgFoldArgs& a, int mont) {
    if (mont) {
        launch_fold_w<NK, NV, true, B3>(g, st, a);
    } else {
        launch_fold_w<NK, NV, false, B3>(g, st, a);
    }
}

template <bool B3>
void launch_fold_c(int cls, dim3 g, cudaStream_t st, const RgFoldArgs& a, int mont) {
    constexpr int KW = B3 ? MAXK_B3 : MAXK;
    switch (cls) {
        case 0: launch_fold_m<1, 0, B3>(g, st, a, mont); break;
        case 1: launch_fold_m<4, 0, B3>(g, st, a, mont); break;
        case 2: launch_fold_m<KW, 0, B3>(g, st, a, mont); break;
        case 3: launch_fold_m<1, 1, B3>(g, st, a, mont); break;
        case 4: launch_fold_m<4, 1, B3>(g, st, a, mont); break;
        default: launch_fold_m<KW, 1, B3>(g, st, a, mont); break;
    }
}

inline void launch_fold(int cls, dim3 g, cudaStream_t st, const RgFoldArgs& a, int mont, int form) {
    if (form) {
        launch_fold_c<true>(cls, g, st, a, mont);
    } else {
        launch_fold_c<false>(cls, g, st, a, mont);
    }
}

inline bool form_ok(int f) { return f == 0 || f == 1 || f == 2; }

// The fold of zkml_tv_rg_fold_leaves_gain_dev (form 0) and of the B.3 forms
// (form 1 or 2, gain 0); the contract of the entries below.
int fold_leaves(const ZkmlTvRgDesc* desc, const ZkmlTvRgCh* ch, const uint64_t* d_cols, uint64_t stride,
                const uint64_t* d_bridge, uint64_t bstride, const unsigned char* d_dmask, const uint32_t* d_c,
                const int* d_s_t_tiles, uint32_t tile_shift, uint64_t* d_out, uint32_t* d_idx, uint64_t ostride,
                unsigned long long* d_n_bad, long long n, int mont, int gain, int form, cudaStream_t stream) {
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!desc || !d_n_bad || (!d_out && !d_idx)) return -1;
    if (!desc->look || !desc->form_ptr || !desc->form_const || (desc->n_terms && (!desc->term_atom || !desc->term_coef)))
        return -1;
    if (d_out && !ch) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(stride, n) || !stride_ok(bstride, n) || ostride < (uint64_t)n) return -2;
    if (ostride < (uint64_t)TPB || ostride > (uint64_t)MAX_N || (ostride & (ostride - 1)) != 0 || tile_shift > 31)
        return -2;
    if (desc->n_look == 0 || desc->n_look > MAX_LOOK || (mont != 0 && mont != 1) || (gain != 0 && gain != 1))
        return -2;
    if (!form_ok(form) || (form != 0 && gain != 0)) return -2;
    if (d_out && (reinterpret_cast<uintptr_t>(d_out) & 15u) != 0) return -2;
    const u32 ncells = form ? form_cells(form) : gain ? NCELLS_G : NCELLS;
    const u32 nbridge = form_bridge(form), natoms = form ? form_atoms(form) : gain ? NATOMS_G : NATOMS;
    const u32 dbr = form ? ncells : D_BR, dc = form ? ncells + nbridge : D_C;
    std::vector<RgSlot> cls[6];
    u32 reads = 0;
    for (u32 j = 0; j < desc->n_look; j++) {
        RgSlot s;
        const int c = pack_slot(*desc, j, natoms, s, form);
        if (c < 0) return -2;
        reads |= slot_reads(s, dbr, dc);
        cls[c].push_back(s);
    }
    if (((reads & 1) && !d_cols) || ((reads & 2) && !d_bridge) || ((reads & 4) && !d_c) ||
        ((reads & 8) && !d_s_t_tiles))
        return -1;
    const u128 nleaf = (u128)desc->n_look * ostride;
    const Span out[3] = {span(d_out, 48 * nleaf), span(d_idx, 4 * nleaf), span(d_n_bad, 8)};
    const Span in[5] = {soa_span(d_cols, stride, n, ncells, 8), soa_span(d_bridge, bstride, n, nbridge, 8),
                        span(d_dmask, (u128)n), span(d_c, 4), tiles_span(d_s_t_tiles, n, tile_shift)};
    if (!apart(out, in)) return -2;
    RgFoldArgs a{};
    if (d_out && !ch_ok(*ch, a.ch)) return -3;
    a.cols = d_cols;
    a.bridge = d_bridge;
    a.dmask = d_dmask;
    a.c = d_c;
    a.tiles = d_s_t_tiles;
    a.out = d_out;
    a.idx = d_idx;
    a.nbad = d_n_bad;
    a.stride = stride;
    a.bstride = bstride;
    a.ostride = ostride;
    a.n = n;
    a.tile_shift = tile_shift;
    a.d_br = dbr;
    a.d_c = dc;
    if (!d_c || !d_s_t_tiles) {
        void* z = nullptr;
        const cudaError_t e = cudaGetSymbolAddress(&z, g_zero);
        if (e != cudaSuccess) return (int)e;
        if (!d_c) a.c = static_cast<const uint32_t*>(z);
        if (!d_s_t_tiles) {
            a.tiles = static_cast<const int*>(z);
            a.tile_shift = 31;
        }
    }
    const dim3 grid((unsigned)(ostride / TPB));
    for (int c = 0; c < 6; c++) {
        for (size_t b = 0; b < cls[c].size(); b += FS) {
            for (int k = 0; k < FS; k++) {
                a.s[k] = cls[c][b + k < cls[c].size() ? b + k : b];
                a.s[k].cnt = b + k < cls[c].size() ? 1u : 0u;
            }
            launch_fold(c, grid, stream, a, mont, form);
            if (const int rc = launched()) return rc;
        }
    }
    return 0;
}

}  // namespace tv_rg

extern "C" {

// Table range of a leaf kind: kind 0 Range(arg), 1 QBound, 2 Tuple(arg), 3
// region 1 (blocks and tuple block). Returns 0, -1 (null) or -2 (no range).
int zkml_tv_rg_layout(uint32_t kind, uint32_t arg, uint64_t* base, uint64_t* count) {
    using namespace tv_rg;
    if (!base || !count) return -1;
    if ((kind == 0 && arg == 24) || (kind == 1 && arg == 24)) {
        *base = 0;
        *count = R0;
        return 0;
    }
    if (kind == 0) {
        for (int k = 0; k < NBLK; k++) {
            if (h_bw[k] == arg) {
                *base = R0 + h_boff[k];
                *count = 1ull << arg;
                return 0;
            }
        }
        return -2;
    }
    if (kind == 2 && arg < (uint32_t)NTAGS) {
        *base = R0 + TOFF + h_tbase[arg];
        *count = h_tbase[arg + 1] - h_tbase[arg];
        return 0;
    }
    if (kind == 3) {
        *base = R0;
        *count = R1_ENTRIES;
        return 0;
    }
    return -2;
}

// zkml_tv_rg_layout for a form: form 0 as above; 1 and 2 add Tuple(10), the
// 64 D63 entries at R0 + TOFF + 691. Returns 0, -1 or -2 (no range, bad form).
int zkml_tv_rg_layout_form(int form, uint32_t kind, uint32_t arg, uint64_t* base, uint64_t* count) {
    using namespace tv_rg;
    if (!base || !count) return -1;
    if (!form_ok(form)) return -2;
    if (form != 0 && kind == 2 && arg < (uint32_t)NTAGS_B3) {
        *base = R0 + TOFF + h_tbase_b3[arg];
        *count = h_tbase_b3[arg + 1] - h_tbase_b3[arg];
        return 0;
    }
    return zkml_tv_rg_layout(kind, arg, base, count);
}

// The 2^25 table leaves (p, q) = ((mult[e], 0, 0), gamma - fold(entry e)), 6
// words per entry at d_tab[6 e] (16-byte aligned); d_mult null gives p = 0.
// Returns 0, -1 (null), -2 (d_tab misaligned or overlapping d_mult), -3 (a
// challenge word not canonical) or a CUDA error code.
int zkml_tv_rg_build_table_dev(const ZkmlTvRgCh* ch, const unsigned long long* d_mult, uint64_t* d_tab,
                               cudaStream_t stream) {
    using namespace tv_rg;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!ch || !d_tab) return -1;
    if ((reinterpret_cast<uintptr_t>(d_tab) & 15u) != 0) return -2;
    const Span out[1] = {span(d_tab, (u128)48 * NTAB)};
    const Span in[1] = {span(d_mult, (u128)8 * NTAB)};
    if (!apart(out, in)) return -2;
    RgTabArgs a{};
    if (!ch_ok(*ch, a.ch)) return -3;
    a.tab = d_tab;
    a.mult = d_mult;
    k_rg_table<<<blocks_of(NTAB, 65536), TPB, 0, stream>>>(a);
    return launched();
}

// zkml_tv_rg_build_table_dev for a form: 0 as above; 1 and 2 the B.3 table
// (the 755-entry tuple block). Same returns; a bad form is -2.
int zkml_tv_rg_build_table_form_dev(const ZkmlTvRgCh* ch, const unsigned long long* d_mult, uint64_t* d_tab, int form,
                                    cudaStream_t stream) {
    using namespace tv_rg;
    if (form == 0) return zkml_tv_rg_build_table_dev(ch, d_mult, d_tab, stream);
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!ch || !d_tab) return -1;
    if (!form_ok(form) || (reinterpret_cast<uintptr_t>(d_tab) & 15u) != 0) return -2;
    const Span out[1] = {span(d_tab, (u128)48 * NTAB)};
    const Span in[1] = {span(d_mult, (u128)8 * NTAB)};
    if (!apart(out, in)) return -2;
    RgTabArgs a{};
    if (!ch_ok(*ch, a.ch)) return -3;
    a.tab = d_tab;
    a.mult = d_mult;
    k_rg_table_b3<<<blocks_of(NTAB, 65536), TPB, 0, stream>>>(a);
    return launched();
}

// The leaves of n_look lookups x n rows: leaf (j, i) at d_out[6 (j ostride + i)]
// is (1, gamma - fold), its table index at d_idx[j ostride + i] (0xFFFFFFFF off
// the table, which adds 1 to *d_n_bad); rows n..ostride - 1 are pads (0, 1) and
// 0xFFFFFFFF. ostride is a power of 2 in [256, 2^19] (the tree size of
// e1_ft). Either output may be null (the index pass needs no challenges: ch
// may then be null); d_out is 16-byte aligned. The descriptor is host memory
// (public): each launch carries 8 packed lookups in its parameters. A
// well-formed lookup may have at most 16 key terms and 1 term per value form
// (else -2); a malformed row refuses its leaves. gain = 0 (chunks 0 to 15):
// 402 cells, and a term on atom 416 or 417 is malformed; gain = 1 (chunk
// 16): 404 cells, atoms 416 and 417 are cells 402 and 403. Inputs as
// opt_lean_pack: canonical (mont = 0) or x 2^64 (mont = 1) cells and bridge,
// the clip word d_c[0], s_T = d_s_t_tiles[i >> tile_shift], d_dmask null for
// every row decaying; d_cols, d_bridge, d_c and d_s_t_tiles may be null when
// no well-formed lookup reads them (the O_tail checks). Returns 0, -1 (null,
// or a null input that a lookup reads), -2 (shape, alignment, a stride past
// 2^40, an overlap), -3 (challenge) or a CUDA error code; a launch error
// stops the batches. *d_n_bad is not zeroed here.
int zkml_tv_rg_fold_leaves_gain_dev(const ZkmlTvRgDesc* desc, const ZkmlTvRgCh* ch, const uint64_t* d_cols,
                                    uint64_t stride, const uint64_t* d_bridge, uint64_t bstride,
                                    const unsigned char* d_dmask, const uint32_t* d_c, const int* d_s_t_tiles,
                                    uint32_t tile_shift, uint64_t* d_out, uint32_t* d_idx, uint64_t ostride,
                                    unsigned long long* d_n_bad, long long n, int mont, int gain,
                                    cudaStream_t stream) {
    return tv_rg::fold_leaves(desc, ch, d_cols, stride, d_bridge, bstride, d_dmask, d_c, d_s_t_tiles, tile_shift,
                              d_out, d_idx, ostride, d_n_bad, n, mont, gain, 0, stream);
}

// zkml_tv_rg_fold_leaves_gain_dev with gain = 0 for form 0 (T7), 1 (B3Dense:
// 461 cells, 10 bridge columns, atoms 0..460 cells, 461..470 bridge, then c,
// c_e, c_f, s_T) or 2 (B3Embed: 529 cells, 11 bridge columns with g_scat,
// atoms 529..539 bridge, then the 4 scalars). Same returns; a bad form is -2.
int zkml_tv_rg_fold_leaves_form_dev(const ZkmlTvRgDesc* desc, const ZkmlTvRgCh* ch, const uint64_t* d_cols,
                                    uint64_t stride, const uint64_t* d_bridge, uint64_t bstride,
                                    const unsigned char* d_dmask, const uint32_t* d_c, const int* d_s_t_tiles,
                                    uint32_t tile_shift, uint64_t* d_out, uint32_t* d_idx, uint64_t ostride,
                                    unsigned long long* d_n_bad, long long n, int mont, int form,
                                    cudaStream_t stream) {
    return tv_rg::fold_leaves(desc, ch, d_cols, stride, d_bridge, bstride, d_dmask, d_c, d_s_t_tiles, tile_shift,
                              d_out, d_idx, ostride, d_n_bad, n, mont, 0, form, stream);
}

// zkml_tv_rg_fold_leaves_gain_dev with gain = 0 (chunks 0 to 15, 402 cells).
int zkml_tv_rg_fold_leaves_dev(const ZkmlTvRgDesc* desc, const ZkmlTvRgCh* ch, const uint64_t* d_cols,
                               uint64_t stride, const uint64_t* d_bridge, uint64_t bstride,
                               const unsigned char* d_dmask, const uint32_t* d_c, const int* d_s_t_tiles,
                               uint32_t tile_shift, uint64_t* d_out, uint32_t* d_idx, uint64_t ostride,
                               unsigned long long* d_n_bad, long long n, int mont, cudaStream_t stream) {
    return zkml_tv_rg_fold_leaves_gain_dev(desc, ch, d_cols, stride, d_bridge, bstride, d_dmask, d_c, d_s_t_tiles,
                                           tile_shift, d_out, d_idx, ostride, d_n_bad, n, mont, 0, stream);
}

// d_mult[d_idx[j istride + i]] += 1 for j < n_look, i < n; an index off the
// table adds 0 (to a pad entry) and 1 to *d_n_none (if not null). Never
// zeroes d_mult, so chunks add. Returns 0, -1, -2 (shape, istride past 2^40,
// an overlap) or a CUDA error code.
int zkml_tv_rg_accum_mult_dev(const uint32_t* d_idx, uint64_t istride, uint32_t n_look, long long n,
                              unsigned long long* d_mult, unsigned long long* d_n_none, cudaStream_t stream) {
    using namespace tv_rg;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_idx || !d_mult) return -1;
    if (n <= 0 || n > MAX_N || !stride_ok(istride, n) || n_look == 0 || n_look > MAX_LOOK) return -2;
    const Span out[2] = {span(d_mult, (u128)8 * NTAB), span(d_n_none, 8)};
    const Span in[1] = {soa_span(d_idx, istride, n, n_look, 4)};
    if (!apart(out, in)) return -2;
    RgAccArgs a{};
    a.idx = d_idx;
    a.mult = d_mult;
    a.nnone = d_n_none;
    a.istride = istride;
    a.n = n;
    const dim3 grid(blocks_of((u64)n, (unsigned)(MAX_N / TPB)), n_look);
    if (d_n_none) {
        k_rg_accum<true><<<grid, TPB, 0, stream>>>(a);
    } else {
        k_rg_accum<false><<<grid, TPB, 0, stream>>>(a);
    }
    return launched();
}

// d_mult[0 .. 2^25) = 0.
int zkml_tv_rg_zero_mult_dev(unsigned long long* d_mult, cudaStream_t stream) {
    using namespace tv_rg;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_mult) return -1;
    RgZeroArgs a{reinterpret_cast<uint64_t*>(d_mult), NTAB};
    k_rg_zero<<<blocks_of(NTAB, 8192), TPB, 0, stream>>>(a);
    return launched();
}

// R-SC3: zero bytes of a secret device buffer (any alignment and length), on
// the stream and graph capturable. The zeroing is queued even with a CUDA
// error pending (an abort path), which is then returned, not cleared.
// Returns 0, -1 (null), the memset error or the pending CUDA error code.
int zkml_tv_rg_scrub_dev(void* d_p, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return (int)cudaPeekAtLastError();
    if (!d_p) return -1;
    const cudaError_t e = cudaMemsetAsync(d_p, 0, bytes, stream);
    return e != cudaSuccess ? (int)e : (int)cudaPeekAtLastError();
}

// The 691 tuple entries (canonical key, v1, v2, v3) at d_cols4[4 u], in the
// order of rg_tuple_table_entries(). Returns 0, -1 or a CUDA error code.
int zkml_tv_rg_tuple_cols_dev(uint64_t* d_cols4, cudaStream_t stream) {
    using namespace tv_rg;
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_cols4) return -1;
    RgColsArgs a{d_cols4};
    k_rg_tuple_cols<<<blocks_of(NTUPLE, 16), TPB, 0, stream>>>(a);
    return launched();
}

// zkml_tv_rg_tuple_cols_dev for a form: 0 the 691 entries; 1 and 2 the 755 of
// rg_tuple_table_entries_b3(). Returns 0, -1, -2 (bad form) or a CUDA error.
int zkml_tv_rg_tuple_cols_form_dev(uint64_t* d_cols4, int form, cudaStream_t stream) {
    using namespace tv_rg;
    if (form == 0) return zkml_tv_rg_tuple_cols_dev(d_cols4, stream);
    const cudaError_t pre = cudaPeekAtLastError();
    if (pre != cudaSuccess) return (int)pre;
    if (!d_cols4) return -1;
    if (!form_ok(form)) return -2;
    RgColsArgs a{d_cols4};
    k_rg_tuple_cols_b3<<<blocks_of(NTUPLE_B3, 16), TPB, 0, stream>>>(a);
    return launched();
}

}  // extern "C"

// ---- Harness: parity (selftest, Rust KAT, k = 19), controls, timing

#ifdef TV_RG_TABLE_MAIN

#include "opt_lean_pack.cu"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using u64 = uint64_t;
using u32 = uint32_t;
using i64 = int64_t;
using u128 = unsigned __int128;
constexpr u64 GP = tv_rg::P;
constexpr u64 NTAB = tv_rg::NTAB;
constexpr u32 NONE = tv_rg::NONE;
constexpr u32 NATOMS = tv_rg::NATOMS;

long g_ok = 0, g_bad = 0;

void check(bool c, int line, const char* fmt, ...) {
    if (c) {
        g_ok++;
        return;
    }
    g_bad++;
    printf("CHECK FAIL line %d: ", line);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CU(x)                                                                                         \
    do {                                                                                              \
        const cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                      \
            printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_));           \
            exit(2);                                                                                  \
        }                                                                                             \
    } while (0)

template <class F>
void par_for(size_t n, F f) {
    const unsigned nt = std::max(1u, std::min(std::thread::hardware_concurrency(), 64u));
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; t++)
        th.emplace_back([&] {
            for (size_t k; (k = next.fetch_add(1)) < n;) f(k);
        });
    for (auto& x : th) x.join();
}

// ---- Host field (plain modular arithmetic, a separate code path)

u64 hred(u128 x) {
    const u64 lo = (u64)x, hi = (u64)(x >> 64);
    u128 t = (u128)lo + (u128)(hi & 0xFFFFFFFFull) * 0xFFFFFFFFull + GP - (hi >> 32);
    while (t >= GP) t -= GP;
    return (u64)t;
}
u64 hm(u64 a, u64 b) { return hred((u128)a * b); }
u64 ha(u64 a, u64 b) {
    const u128 s = (u128)a + b;
    return (u64)(s >= GP ? s - GP : s);
}
u64 hs(u64 a, u64 b) { return a >= b ? a - b : (u64)((u128)a + GP - b); }
u64 hfi(i64 s) { return s >= 0 ? (u64)s : GP - (u64)(-s); }
u64 hpow(u64 a, u64 e) {
    u64 r = 1;
    for (; e; e >>= 1) {
        if (e & 1) r = hm(r, a);
        a = hm(a, a);
    }
    return r;
}
u64 hinv(u64 a) { return hpow(a, GP - 2); }
i64 hcen(u64 a) { return a <= (GP - 1) / 2 ? (i64)a : -(i64)(GP - a); }
u64 hp2(i64 k) { return k >= 0 ? hpow(2, (u64)k) : hinv(hpow(2, (u64)(-k))); }

struct H3 {
    u64 c[3];
};
H3 h3(u64 a, u64 b = 0, u64 c = 0) { return H3{{a, b, c}}; }
H3 h3add(H3 a, H3 b) { return h3(ha(a.c[0], b.c[0]), ha(a.c[1], b.c[1]), ha(a.c[2], b.c[2])); }
H3 h3sub(H3 a, H3 b) { return h3(hs(a.c[0], b.c[0]), hs(a.c[1], b.c[1]), hs(a.c[2], b.c[2])); }
H3 h3smul(H3 a, u64 s) { return h3(hm(a.c[0], s), hm(a.c[1], s), hm(a.c[2], s)); }
H3 h3mul(H3 a, H3 b) {
    const u64 c0 = ha(hm(a.c[0], b.c[0]), hm(7, ha(hm(a.c[1], b.c[2]), hm(a.c[2], b.c[1]))));
    const u64 c1 = ha(ha(hm(a.c[0], b.c[1]), hm(a.c[1], b.c[0])), hm(7, hm(a.c[2], b.c[2])));
    const u64 c2 = ha(ha(hm(a.c[0], b.c[2]), hm(a.c[1], b.c[1])), hm(a.c[2], b.c[0]));
    return h3(c0, c1, c2);
}
bool h3eq(H3 a, H3 b) { return a.c[0] == b.c[0] && a.c[1] == b.c[1] && a.c[2] == b.c[2]; }
bool h3zero(H3 a) { return (a.c[0] | a.c[1] | a.c[2]) == 0; }
H3 h3inv(H3 a) {
    const u64 a0 = a.c[0], a1 = a.c[1], a2 = a.c[2];
    const u64 A0 = hs(hm(a0, a0), hm(7, hm(a1, a2)));
    const u64 A1 = hs(hm(7, hm(a2, a2)), hm(a0, a1));
    const u64 A2 = hs(hm(a1, a1), hm(a0, a2));
    const u64 N = ha(hm(a0, A0), hm(7, ha(hm(a2, A1), hm(a1, A2))));
    const u64 ni = hinv(N);
    return h3(hm(A0, ni), hm(A1, ni), hm(A2, ni));
}

struct Fr {
    H3 p, q;
};
Fr fr_zero() { return Fr{h3(0), h3(1)}; }
Fr fr_add(const Fr& a, const Fr& b) { return Fr{h3add(h3mul(a.p, b.q), h3mul(b.p, a.q)), h3mul(a.q, b.q)}; }
bool fr_same(const Fr& a, const Fr& b) { return h3eq(a.p, b.p) && h3eq(a.q, b.q); }
bool fr_equal(const Fr& a, const Fr& b) { return h3eq(h3mul(a.p, b.q), h3mul(b.p, a.q)); }
H3 fr_value(const Fr& a) { return h3mul(a.p, h3inv(a.q)); }

struct SplitMix {
    u64 s;
    u64 next() {
        s += 0x9E3779B97F4A7C15ull;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// ---- The RG relation on the host, written from rg_tuple_entry and rg_check

struct HTag {
    i64 lo, hi, koff;
};
const HTag H_TAGS[10] = {{0, 49, 0},  {0, 28, 0},  {0, 27, 0}, {0, 25, 0},     {0, 24, 0},
                         {0, 27, 0},  {0, 52, 0},  {2, 49, 0}, {-135, 14, 135}, {1, 254, 0}};
const char* const TAG_NAME[10] = {"D49", "D28", "D27", "D25", "Lsh", "Dc", "SqK", "DivD", "Dec8", "Pow2E"};
const u32 WIDTHS[11] = {24, 23, 22, 14, 13, 10, 8, 7, 4, 3, 2};

bool h_entry(int t, i64 key, u64 v[3]) {
    if (key < H_TAGS[t].lo || key > H_TAGS[t].hi) return false;
    auto dtab = [&](bool qc) {
        v[0] = key == 0 ? 0 : (1ull << (key - 1)) - 1;
        v[1] = key != 0;
        const i64 s = std::min<i64>(std::max<i64>(62 - key, 0), 24);
        v[2] = qc ? 1ull << s : 0;
    };
    v[1] = v[2] = 0;
    switch (t) {
        case 0: dtab(true); break;
        case 1:
        case 2:
        case 3: dtab(false); break;
        case 4:
        case 5:
        case 8: v[0] = hp2(key); break;
        case 6:
            v[0] = hp2(key);
            v[1] = 1ull << std::min<i64>(53 - key, 24);
            break;
        case 7:
            v[0] = hp2(key);
            v[1] = 1ull << std::min<i64>(51 - key, 24);
            break;
        default: v[0] = hp2(key - 150); break;
    }
    return true;
}

u64 h_base(u32 kind, u32 arg) {
    uint64_t b = 0, c = 0;
    if (zkml_tv_rg_layout(kind, arg, &b, &c) != 0) return ~0ull;
    return b;
}

// rg_check, plus the table index of a member.
bool h_check(u32 kind, u32 arg, u64 key, const u64 v[3], u64& e) {
    e = NONE;
    if (kind == 0 || kind == 1) {
        const u32 b = kind == 1 ? 24 : arg;
        if (key >= (1ull << b)) return false;
        e = h_base(kind, arg) + key;
        return true;
    }
    const i64 s = hcen(key);
    u64 ent[3];
    if (!h_entry((int)arg, s, ent) || ent[0] != v[0] || ent[1] != v[1] || ent[2] != v[2]) return false;
    e = h_base(2, arg) + (u64)(s - H_TAGS[arg].lo);
    return true;
}

H3 h_q(const ZkmlTvRgCh& ch, u64 tag, u64 v0, u64 v1, u64 v2, u64 v3) {
    auto e3 = [](const uint64_t* w) { return h3(w[0], w[1], w[2]); };
    H3 f = h3add(h3(v0), h3add(h3smul(e3(ch.beta[0]), v1), h3add(h3smul(e3(ch.beta[1]), v2), h3smul(e3(ch.beta[2]), v3))));
    f = h3add(f, h3smul(e3(ch.mu), tag));
    return h3sub(e3(ch.gamma), f);
}

// Table entry e: class 0 region 0, 1 range block, 2 tuple, 3 tuple-block pad, 4 tail pad.
int h_tab_entry(u64 e, u64& tag, u64 c[4]) {
    tag = 24;
    c[0] = c[1] = c[2] = c[3] = 0;
    if (e < tv_rg::R0) {
        c[0] = e;
        return 0;
    }
    for (int k = 1; k < 11; k++) {
        const u64 b = h_base(0, WIDTHS[k]);
        if (e >= b && e < b + (1ull << WIDTHS[k])) {
            tag = WIDTHS[k];
            c[0] = e - b;
            return 1;
        }
    }
    for (int t = 0; t < 10; t++) {
        uint64_t b = 0, cnt = 0;
        zkml_tv_rg_layout(2, t, &b, &cnt);
        if (e >= b && e < b + cnt) {
            const i64 key = H_TAGS[t].lo + (i64)(e - b);
            h_entry(t, key, c + 1);
            c[0] = hfi(key);
            tag = 25 + t;
            return 2;
        }
    }
    const u64 tb = tv_rg::R0 + tv_rg::TOFF;
    return (e >= tb && e < tb + 1024) ? 3 : 4;
}

// ---- SHA-256 and the chunked digest (SHA-256 of the 64 MiB chunk digests)

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64];
    uint64_t len = 0;
    size_t bl = 0;
    static uint32_t rr(uint32_t x, int k) { return (x >> k) | (x << (32 - k)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = hh + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }
    void update(const void* d, size_t n) {
        const uint8_t* p = (const uint8_t*)d;
        len += n;
        if (bl) {
            const size_t k = std::min(n, 64 - bl);
            memcpy(buf + bl, p, k);
            bl += k;
            p += k;
            n -= k;
            if (bl == 64) {
                block(buf);
                bl = 0;
            }
        }
        for (; n >= 64; p += 64, n -= 64) block(p);
        if (n) {
            memcpy(buf, p, n);
            bl = n;
        }
    }
    void final(uint8_t out[32]) {
        const uint64_t bits = len * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (bl != 56) update(&zero, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(lb, 8);
        for (int i = 0; i < 8; i++)
            for (int k = 0; k < 4; k++) out[4 * i + k] = (uint8_t)(h[i] >> (24 - 8 * k));
    }
};

std::string hexs(const uint8_t* d, size_t n) {
    static const char* x = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; i++) {
        s += x[d[i] >> 4];
        s += x[d[i] & 15];
    }
    return s;
}

std::string dig64(const void* data, size_t n) {
    const size_t C = 64ull << 20, nc = (n + C - 1) / C;
    std::vector<uint8_t> parts(32 * nc);
    par_for(nc, [&](size_t k) {
        Sha256 s;
        s.update((const uint8_t*)data + k * C, std::min(C, n - k * C));
        s.final(&parts[32 * k]);
    });
    Sha256 s;
    s.update(parts.data(), parts.size());
    uint8_t o[32];
    s.final(o);
    return hexs(o, 32);
}

// ---- Device buffers

template <class T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    DBuf() = default;
    explicit DBuf(size_t k) { alloc(k); }
    explicit DBuf(const std::vector<T>& v) {
        alloc(v.size());
        up(v);
    }
    void alloc(size_t k) {
        n = k;
        if (k) CU(cudaMalloc(&p, k * sizeof(T)));
    }
    ~DBuf() {
        if (p) cudaFree(p);
    }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void up(const std::vector<T>& v) {
        if (!v.empty()) CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        if (n) CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    size_t bytes() const { return n * sizeof(T); }
};

// ---- Descriptors (host forms and the device CSR)

struct Form {
    std::vector<std::pair<u32, u64>> t;
    u64 c = 0, dmc = 0;
};

struct Desc {
    std::vector<u32> kind, arg, ttag, rsv;
    std::vector<Form> forms;
    std::vector<u32> look, fptr, tatom;
    std::vector<u64> tcoef, fconst;
    u32 n_look() const { return (u32)kind.size(); }
    void add(u32 k, u32 a, u32 tt, const Form& f0, const Form& f1 = Form(), const Form& f2 = Form(),
             const Form& f3 = Form()) {
        kind.push_back(k);
        arg.push_back(a);
        ttag.push_back(tt);
        rsv.push_back(0);
        forms.push_back(f0);
        forms.push_back(f1);
        forms.push_back(f2);
        forms.push_back(f3);
    }
    void finalize() {
        look.clear();
        fptr.clear();
        tatom.clear();
        tcoef.clear();
        fconst.clear();
        for (u32 j = 0; j < n_look(); j++) {
            look.insert(look.end(), {kind[j], arg[j], ttag[j], rsv[j]});
            for (int h = 0; h < 4; h++) {
                const Form& f = forms[4 * j + h];
                fptr.push_back((u32)tatom.size());
                for (auto& pr : f.t) {
                    tatom.push_back(pr.first);
                    tcoef.push_back(pr.second);
                }
                fconst.push_back(f.c);
                fconst.push_back(f.dmc);
            }
        }
        fptr.push_back((u32)tatom.size());
    }
};

// The API view of a host descriptor (it must outlive this).
struct DescDev {
    ZkmlTvRgDesc d{};
    explicit DescDev(const Desc& h) {
        d.n_look = h.n_look();
        d.n_terms = (u32)h.tatom.size();
        d.look = h.look.data();
        d.form_ptr = h.fptr.data();
        d.term_atom = h.tatom.data();
        d.term_coef = h.tcoef.data();
        d.form_const = h.fconst.data();
    }
};

// Rows on the host (canonical words), SoA as on the device; nc = 404 holds the
// gain cells gsm, gpe (atoms 416, 417) of chunk 16 in columns 402 and 403.
struct HRows {
    u64 n = 0;
    u32 nc = 402;
    std::vector<u64> cols, bridge;
    std::vector<unsigned char> dm;
    u32 c = 0;
    std::vector<int> tiles;
    u32 ts = 31;
    u64 atom(u32 a, u64 r) const {
        if (a < 402) return cols[(u64)a * n + r];
        if (a < 412) return bridge[(u64)(a - 402) * n + r];
        if (a == 412) return c;
        if (a == 413) return (c >> 23) & 0xFF;
        if (a == 414) return c & 0x7FFFFF;
        if (a == 415) return hfi(tiles[r >> ts]);
        return cols[(u64)(a - 14) * n + r];
    }
};

// Mirror of the device descriptor checks (natoms 416, or 418 with the gain).
bool h_look_ok(const Desc& D, u32 j, u32 natoms) {
    const u32 k = D.kind[j], a = D.arg[j], tt = D.ttag[j];
    bool ok;
    if (k == 2) ok = a < 10 && tt == 25 + a;
    else if (k == 1) ok = a == 24 && tt == 24;
    else if (k == 0) ok = tt == a && h_base(0, a) != ~0ull;
    else ok = false;
    ok = ok && D.rsv[j] == 0;
    for (int h = 0; h < 4 && ok; h++) {
        const Form& f = D.forms[4 * j + h];
        ok = f.c < GP && f.dmc < GP;
        if (h > 0 && k != 2) ok = ok && f.t.empty() && f.c == 0 && f.dmc == 0;
        for (auto& pr : f.t) ok = ok && pr.first < natoms && pr.second < GP;
    }
    return ok;
}

struct HLeaf {
    bool mem, poison;
    u64 idx;
    H3 q;
};

HLeaf h_leaf(const Desc& D, u32 j, const HRows& R, u64 r, const ZkmlTvRgCh& ch) {
    const u32 natoms = R.nc == 404 ? 418 : 416;
    HLeaf L{false, !h_look_ok(D, j, natoms), NONE, h3(0)};
    bool bad = false;
    u64 f[4];
    for (int h = 0; h < 4; h++) {
        const Form& F = D.forms[4 * j + h];
        u64 acc = ha(F.c % GP, R.dm[r] ? F.dmc % GP : 0);
        for (auto& pr : F.t) {
            const u64 x = pr.first < natoms ? R.atom(pr.first, r) : 0;
            if ((pr.first < 412 || (pr.first >= 416 && pr.first < natoms)) && x >= GP) bad = true;
            acc = ha(acc, hm(pr.second, x));
        }
        f[h] = acc;
    }
    u64 e = NONE;
    const bool m = h_check(D.kind[j], D.arg[j], f[0], f + 1, e);
    L.mem = m && !bad && !L.poison;
    L.idx = L.mem ? e : NONE;
    L.q = h_q(ch, D.ttag[j], f[0], f[1], f[2], f[3]);
    return L;
}

// ---- GPU fraction sums (harness): (P, Q) of sum p / q over 6-word leaves

struct D3 {
    u64 c0, c1, c2;
};
__device__ D3 d3mul(D3 a, D3 b) {
    using namespace tv_rg;
    const u64 c0 = fa(fm(a.c0, b.c0), fm(7, fa(fm(a.c1, b.c2), fm(a.c2, b.c1))));
    const u64 c1 = fa(fa(fm(a.c0, b.c1), fm(a.c1, b.c0)), fm(7, fm(a.c2, b.c2)));
    const u64 c2 = fa(fa(fm(a.c0, b.c2), fm(a.c1, b.c1)), fm(a.c2, b.c0));
    return D3{c0, c1, c2};
}
__device__ D3 d3add(D3 a, D3 b) {
    using namespace tv_rg;
    return D3{fa(a.c0, b.c0), fa(a.c1, b.c1), fa(a.c2, b.c2)};
}

__global__ void k_frac(const u64* __restrict__ lv, u64 n, u64* __restrict__ part) {
    const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x, T = (u64)gridDim.x * blockDim.x;
    D3 Pn{0, 0, 0}, Qn{1, 0, 0};
    for (u64 l = tid; l < n; l += T) {
        const u64* r = lv + 6 * l;
        const D3 p{r[0], r[1], r[2]}, q{r[3], r[4], r[5]};
        Pn = d3add(d3mul(Pn, q), d3mul(p, Qn));
        Qn = d3mul(Qn, q);
    }
    u64* o = part + 6 * tid;
    o[0] = Pn.c0;
    o[1] = Pn.c1;
    o[2] = Pn.c2;
    o[3] = Qn.c0;
    o[4] = Qn.c1;
    o[5] = Qn.c2;
}

Fr gpu_frac(const u64* d_lv, u64 n) {
    const unsigned G = 528, T = 256;
    DBuf<u64> part((size_t)6 * G * T);
    k_frac<<<G, T>>>(d_lv, n, part.p);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    const std::vector<u64> h = part.get();
    Fr acc = fr_zero();
    for (size_t t = 0; t < (size_t)G * T; t++)
        acc = fr_add(acc, Fr{h3(h[6 * t], h[6 * t + 1], h[6 * t + 2]), h3(h[6 * t + 3], h[6 * t + 4], h[6 * t + 5])});
    return acc;
}

std::string fr_hex(const Fr& f) {
    uint8_t b[48];
    for (int h = 0; h < 3; h++) {
        memcpy(b + 8 * h, &f.p.c[h], 8);
        memcpy(b + 24 + 8 * h, &f.q.c[h], 8);
    }
    return hexs(b, 48);
}

struct Ev {
    cudaEvent_t a, b;
    Ev() {
        CU(cudaEventCreate(&a));
        CU(cudaEventCreate(&b));
    }
    ~Ev() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void start() { CU(cudaEventRecord(a)); }
    float stop() {
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

// ---- Fold of host rows on the device, then the comparisons

struct GOut {
    std::vector<u64> out;
    std::vector<u32> idx;
    unsigned long long nbad = 0;
    int rc = 0;
};

struct RowsDev {
    u64 ostride;
    DBuf<u64> cols, bridge;
    DBuf<unsigned char> dm;
    DBuf<u32> c;
    DBuf<int> tiles;
    RowsDev(const HRows& R, u64 os, bool mont)
        : ostride(os), cols(R.cols.size()), bridge(R.bridge.size()), dm(R.dm), c(std::vector<u32>{R.c}), tiles(R.tiles) {
        std::vector<u64> cc = R.cols, bb = R.bridge;
        if (mont) {
            for (auto& x : cc) x = x < GP ? hm(x, tv_rg::R64) : x;
            for (auto& x : bb) x = x < GP ? hm(x, tv_rg::R64) : x;
        }
        cols.up(cc);
        bridge.up(bb);
    }
};

GOut gpu_fold(const DescDev& D, const ZkmlTvRgCh* ch, const HRows& R, const RowsDev& X, int mont, bool want_out,
              bool want_idx) {
    GOut o;
    const u32 L = D.d.n_look;
    DBuf<u64> out(want_out ? (size_t)6 * L * X.ostride : 0);
    DBuf<u32> idx(want_idx ? (size_t)L * X.ostride : 0);
    DBuf<unsigned long long> nb(1);
    CU(cudaMemset(nb.p, 0, 8));
    o.rc = zkml_tv_rg_fold_leaves_gain_dev(&D.d, ch, X.cols.p, R.n, X.bridge.p, R.n, X.dm.p, X.c.p, X.tiles.p, R.ts,
                                           out.p, idx.p, X.ostride, nb.p, (long long)R.n, mont, R.nc == 404 ? 1 : 0,
                                           0);
    CU(cudaDeviceSynchronize());
    o.out = out.get();
    o.idx = idx.get();
    o.nbad = nb.get()[0];
    return o;
}

// The Rust table index of a leaf from (member, reported).
u64 rust_idx(const Desc& D, u32 j, bool mem, u64 rep) {
    if (!mem) return NONE;
    const u32 k = D.kind[j], a = D.arg[j];
    if (k == 2) return h_base(2, a) + (u64)((i64)rep - H_TAGS[a].koff - H_TAGS[a].lo);
    return h_base(k, a) + rep;
}

// ---- Table check (every entry against the host relation)

struct TabStats {
    u64 cls[5] = {0, 0, 0, 0, 0};
    u64 bad = 0;
};

TabStats check_table(const std::vector<u64>& tab, const ZkmlTvRgCh& ch, const unsigned long long* mult) {
    TabStats S;
    const size_t NB = 4096;
    std::vector<TabStats> part(NB);
    par_for(NB, [&](size_t b) {
        TabStats& s = part[b];
        for (u64 e = b * (NTAB / NB); e < (b + 1) * (NTAB / NB); e++) {
            u64 tag, c[4];
            const int cl = h_tab_entry(e, tag, c);
            s.cls[cl]++;
            const H3 q = h_q(ch, tag, c[0], c[1], c[2], c[3]);
            const u64* t = &tab[6 * e];
            const u64 m = mult ? mult[e] : 0;
            if (t[0] != m || t[1] || t[2] || t[3] != q.c[0] || t[4] != q.c[1] || t[5] != q.c[2]) s.bad++;
            if (cl >= 3 && m != 0) s.bad++;
        }
    });
    for (auto& s : part) {
        for (int k = 0; k < 5; k++) S.cls[k] += s.cls[k];
        S.bad += s.bad;
    }
    return S;
}

// ---- Selftest (no files): layout, tuple entries, table, corner leaves, API, R-SC3

ZkmlTvRgCh rand_ch(u64 seed) {
    SplitMix r{seed};
    ZkmlTvRgCh ch;
    for (int h = 0; h < 3; h++) {
        ch.gamma[h] = r.next() % GP;
        ch.mu[h] = r.next() % GP;
        for (int i = 0; i < 3; i++) ch.beta[i][h] = r.next() % GP;
    }
    return ch;
}

Form lin(std::initializer_list<std::pair<u32, u64>> t, u64 c = 0, u64 dmc = 0) {
    Form f;
    f.t = t;
    f.c = c;
    f.dmc = dmc;
    return f;
}

uint64_t dirty(const void* d_p, size_t bytes) {
    std::vector<uint64_t> h(bytes / 8);
    CU(cudaMemcpy(h.data(), d_p, bytes, cudaMemcpyDeviceToHost));
    uint64_t nz = 0;
    for (auto x : h) nz += x != 0;
    return nz;
}

struct Corner {
    GOut g0, gi;
    u64 nmem = 0, nref = 0, npois = 0;
};

// The corner rows folded 4 ways (canonical, x 2^64, idx only, leaves only),
// every leaf against the host relation.
Corner corner_fold(const Desc& D, const DescDev& DD, const HRows& R, const ZkmlTvRgCh& ch, u64 ostride, size_t first_nc,
                   size_t end_nc, const char* tag) {
    Corner C;
    const RowsDev X0(R, ostride, false), X1(R, ostride, true);
    C.g0 = gpu_fold(DD, &ch, R, X0, 0, true, true);
    const GOut g1 = gpu_fold(DD, &ch, R, X1, 1, true, true);
    C.gi = gpu_fold(DD, nullptr, R, X0, 0, false, true);
    const GOut go = gpu_fold(DD, &ch, R, X0, 0, true, false);
    const GOut& g0 = C.g0;
    CHECK(g0.rc == 0 && g1.rc == 0 && C.gi.rc == 0 && go.rc == 0, "corner %s fold rc %d %d %d %d", tag, g0.rc, g1.rc,
          C.gi.rc, go.rc);
    long vb = 0, qb = 0, mb = 0, pad_bad = 0, poison_bad = 0;
    const u32 L = D.n_look();
    for (u32 j = 0; j < L; j++) {
        for (u64 r = 0; r < ostride; r++) {
            const u64 at = (u64)j * ostride + r;
            const u64* o0 = &g0.out[6 * at];
            if (r >= R.n) {
                pad_bad += g0.idx[at] != NONE || o0[0] || o0[1] || o0[2] || o0[3] != 1 || o0[4] || o0[5];
                continue;
            }
            const HLeaf h = h_leaf(D, j, R, r, ch);
            (h.mem ? C.nmem : C.nref)++;
            C.npois += h.poison;
            vb += g0.idx[at] != (u32)h.idx;
            if (!h.poison) qb += o0[0] != 1 || o0[1] || o0[2] || o0[3] != h.q.c[0] || o0[4] != h.q.c[1] || o0[5] != h.q.c[2];
            if (h.poison) poison_bad += g0.idx[at] != NONE;
            const bool nc = r >= first_nc && r < end_nc;
            mb += g1.idx[at] != g0.idx[at] || (!nc && memcmp(&g1.out[6 * at], o0, 48) != 0);
        }
    }
    CHECK(vb == 0 && qb == 0 && pad_bad == 0 && poison_bad == 0,
          "corner %s leaves vs host: idx %ld q %ld pads %ld poison %ld", tag, vb, qb, pad_bad, poison_bad);
    CHECK(mb == 0, "corner %s leaves mont = 1 equal to mont = 0: %ld differ", tag, mb);
    CHECK(C.gi.idx == g0.idx && go.out == g0.out, "corner %s: idx-only and leaves-only passes equal the joint pass", tag);
    CHECK(g0.nbad == C.nref && g1.nbad == C.nref && C.gi.nbad == C.nref && go.nbad == C.nref && C.nmem > 0 && C.nref > 0,
          "corner %s n_bad %llu = refusals %llu (members %llu)", tag, g0.nbad, (unsigned long long)C.nref,
          (unsigned long long)C.nmem);
    printf("[M] selftest corner %s: lookups=%u rows=%llu ostride=%llu leaves=%llu members=%llu refused=%llu "
           "poisoned=%llu idx_mismatch=%ld q_mismatch=%ld mont_mismatch=%ld\n",
           tag, L, (unsigned long long)R.n, (unsigned long long)ostride, (unsigned long long)(C.nmem + C.nref),
           (unsigned long long)C.nmem, (unsigned long long)C.nref, (unsigned long long)C.npois, vb, qb, mb);
    return C;
}

// A non-sticky launch error (invalid block size), left pending; off under
// compute-sanitizer, which reports the planted API error.
bool g_no_plant = false;
__global__ void k_plant() {}
int plant_error() {
    k_plant<<<1, 2048>>>();
    return (int)cudaPeekAtLastError();
}

std::string g_self_digest;

void selftest() {
    {
        Sha256 s;
        s.update("abc", 3);
        uint8_t o[32];
        s.final(o);
        CHECK(hexs(o, 32) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    }
    // Layout: aligned, disjoint blocks inside region 1, the 691 tuple entries.
    uint64_t b = 0, c = 0;
    CHECK(zkml_tv_rg_layout(3, 0, &b, &c) == 0 && b == (1ull << 24) && c == 12609948, "region 1 = 12609948");
    CHECK(zkml_tv_rg_layout(0, 24, &b, &c) == 0 && b == 0 && c == (1ull << 24), "Range(24) is region 0");
    CHECK(zkml_tv_rg_layout(1, 24, &b, &c) == 0 && b == 0 && c == (1ull << 24), "QBound is region 0");
    CHECK(zkml_tv_rg_layout(0, 5, &b, &c) == -2 && zkml_tv_rg_layout(2, 10, &b, &c) == -2 &&
              zkml_tv_rg_layout(4, 0, &b, &c) == -2 && zkml_tv_rg_layout(0, 13, nullptr, &c) == -1,
          "layout refusals");
    std::vector<std::pair<u64, u64>> spans;
    u64 sum = 0;
    for (int k = 1; k < 11; k++) {
        zkml_tv_rg_layout(0, WIDTHS[k], &b, &c);
        CHECK(c == (1ull << WIDTHS[k]) && (b - (1ull << 24)) % c == 0, "block %u aligned", WIDTHS[k]);
        spans.push_back({b, b + c});
        sum += c;
    }
    u64 tuples = 0;
    for (int t = 0; t < 10; t++) {
        zkml_tv_rg_layout(2, t, &b, &c);
        CHECK(c == (u64)(H_TAGS[t].hi - H_TAGS[t].lo + 1), "tag %s count", TAG_NAME[t]);
        tuples += c;
    }
    spans.push_back({(1ull << 24) + 12608512, (1ull << 24) + 12608512 + 1024});
    sum += 1024;
    std::sort(spans.begin(), spans.end());
    bool disjoint = true;
    for (size_t k = 1; k < spans.size(); k++) disjoint = disjoint && spans[k - 1].second <= spans[k].first;
    CHECK(disjoint && spans.front().first == (1ull << 24) && spans.back().second == (1ull << 24) + 12609948 &&
              sum == 12609948 && tuples == 691,
          "region 1 blocks disjoint, sum %llu, tuples %llu", (unsigned long long)sum, (unsigned long long)tuples);

    // The 691 tuple entries against the host relation, bit for bit.
    DBuf<u64> tc(4 * 691);
    CHECK(zkml_tv_rg_tuple_cols_dev(tc.p, 0) == 0, "tuple_cols rc");
    CU(cudaDeviceSynchronize());
    const std::vector<u64> tch = tc.get();
    long tbad = 0;
    for (int t = 0, u = 0; t < 10; t++) {
        for (i64 key = H_TAGS[t].lo; key <= H_TAGS[t].hi; key++, u++) {
            u64 v[3];
            h_entry(t, key, v);
            tbad += tch[4 * u] != hfi(key) || tch[4 * u + 1] != v[0] || tch[4 * u + 2] != v[1] || tch[4 * u + 3] != v[2];
        }
    }
    CHECK(tbad == 0, "tuple entries vs host: %ld bad", tbad);
    CHECK(tch[4 * 287] == GP - 135 && tch[4 * 287 + 1] == hinv(hpow(2, 135)), "Dec8 kappa -135: v0 = p - 135");
    CHECK(tch[4 * (437 + 149)] == 150 && tch[4 * (437 + 149) + 1] == 1, "Pow2E key 150: 2^0");

    // The whole table at random challenges, with and without multiplicities.
    const ZkmlTvRgCh ch = rand_ch(0x5E1F7E57ull);
    DBuf<u64> tab(6 * NTAB);
    DBuf<unsigned long long> mult(NTAB);
    CHECK(zkml_tv_rg_build_table_dev(&ch, nullptr, tab.p, 0) == 0, "build_table rc");
    CU(cudaDeviceSynchronize());
    std::vector<u64> th = tab.get();
    TabStats S = check_table(th, ch, nullptr);
    CHECK(S.bad == 0 && S.cls[0] == (1ull << 24) && S.cls[1] == 12608924 && S.cls[2] == 691 && S.cls[3] == 333 &&
              S.cls[4] == 4167268,
          "table vs host: bad %llu classes %llu %llu %llu %llu %llu", (unsigned long long)S.bad,
          (unsigned long long)S.cls[0], (unsigned long long)S.cls[1], (unsigned long long)S.cls[2],
          (unsigned long long)S.cls[3], (unsigned long long)S.cls[4]);
    printf("[M] selftest table: entries=%llu region0=%llu range_blocks=%llu tuples=%llu tuple_pads=%llu tail_pads=%llu "
           "region1=%llu mismatches=%llu\n",
           (unsigned long long)NTAB, (unsigned long long)S.cls[0], (unsigned long long)S.cls[1],
           (unsigned long long)S.cls[2], (unsigned long long)S.cls[3], (unsigned long long)S.cls[4],
           (unsigned long long)(S.cls[1] + S.cls[2] + S.cls[3]), (unsigned long long)S.bad);
    {
        std::vector<unsigned long long> mh(NTAB, 0);
        SplitMix r{0x77};
        for (u64 e = 0; e < NTAB; e += 1 + r.next() % 97) {
            u64 tg, cc[4];
            if (h_tab_entry(e, tg, cc) < 3) mh[e] = r.next() % 100000;
        }
        CU(cudaMemcpy(mult.p, mh.data(), 8 * NTAB, cudaMemcpyHostToDevice));
        CHECK(zkml_tv_rg_build_table_dev(&ch, mult.p, tab.p, 0) == 0, "build_table mult rc");
        CU(cudaDeviceSynchronize());
        th = tab.get();
        const TabStats S2 = check_table(th, ch, mh.data());
        CHECK(S2.bad == 0, "table with mult: %llu bad", (unsigned long long)S2.bad);
    }

    // Corner leaves: every kind at its edges, wrong values, scalar atoms, dmask,
    // non-canonical words, the gain atoms and malformed descriptor rows; run
    // with 402 cells (the gain atoms malformed) and with 404 (chunk 16).
    Desc D;
    for (u32 w : WIDTHS) D.add(0, w, w, lin({{0, 1}}));
    D.add(1, 24, 24, lin({{0, 1}}));
    for (u32 t = 0; t < 10; t++) D.add(2, t, 25 + t, lin({{0, 1}}), lin({{1, 1}}), lin({{2, 1}}), lin({{3, 1}}));
    D.add(0, 13, 13, lin({{0, 1}}, 0, 5));
    D.add(0, 8, 8, lin({{413, 1}}));
    D.add(0, 23, 23, lin({{414, 1}}));
    D.add(0, 24, 24, lin({{412, 1}}));
    D.add(2, 8, 33, lin({{415, 1}}), lin({{1, 1}}));
    D.add(0, 10, 10, lin({{0, 3}, {1, 7}, {402, GP - 1}}, 11));
    D.add(2, 9, 34, lin({{0, 1}}), lin({{417, 1}}));
    D.add(0, 23, 23, lin({{416, 1}}));
    D.add(0, 8, 8, lin({{1, 1}, {416, GP - 1}, {416, 1}}));
    const u32 first_poison = D.n_look();
    D.add(0, 13, 14, lin({{0, 1}}));
    D.add(0, 5, 5, lin({{0, 1}}));
    D.add(2, 0, 25, lin({{0, 1}, {416, 1}}), lin({{1, 1}}), lin({{2, 1}}), lin({{3, 1}}));
    D.add(0, 13, 13, lin({{0, 1}}), lin({}, 1));
    D.add(3, 0, 24, lin({{0, 1}}));
    D.add(0, 13, 13, lin({{0, GP}}));
    D.add(0, 13, 13, lin({{418, 1}}));
    D.add(0, 13, 13, lin({{0, 1}}));
    D.rsv.back() = 1;
    D.finalize();
    CHECK(first_poison + 8 == D.n_look(), "corner descriptor rows");
    HRows R;
    std::vector<std::array<u64, 5>> rows;  // cells 0..3, bridge 0
    const u64 ks[] = {0,       1,        2,           3,           4,         5,          7,        8,        9,
                      127,     128,      255,         256,         1023,      1024,       1025,     8191,     8192,
                      16383,   16384,    (1u << 22) - 1, 1u << 22, (1u << 23) - 1, 1u << 23, (1u << 24) - 1,
                      1u << 24, 1u << 25, GP - 1,     GP - 2,      GP - 134,  GP - 135,   GP - 136, 14,       15,
                      24,      25,       27,          28,          49,        50,         52,       53,       149,
                      150,     253,      254,         255};
    for (u64 k : ks) rows.push_back({k, 0, 0, 0, 0});
    for (int t = 0; t < 10; t++) {
        const i64 lo = H_TAGS[t].lo, hi = H_TAGS[t].hi;
        for (i64 s : {lo - 1, lo, lo + 1, (lo + hi) / 2, hi - 1, hi, hi + 1}) {
            u64 v[3];
            h_entry(t, std::min(std::max(s, lo), hi), v);
            rows.push_back({hfi(s), v[0], v[1], v[2], 0});
            rows.push_back({hfi(s), ha(v[0], 1), v[1], v[2], 0});
            rows.push_back({hfi(s), v[0], ha(v[1], 1), v[2], 0});
            rows.push_back({hfi(s), v[0], v[1], ha(v[2], 1), 0});
        }
    }
    const size_t first_nc = rows.size();
    rows.push_back({GP, 0, 0, 0, 0});
    rows.push_back({0, GP + 3, 0, 0, 0});
    rows.push_back({~0ull, 0, 0, 0, 0});
    rows.push_back({0, 0, 0, 0, GP});
    const size_t end_nc = rows.size();
    SplitMix rr{0xC0FFEE};
    for (int k = 0; k < 64; k++) rows.push_back({rr.next() % GP, rr.next() % 64, rr.next() % 3, rr.next() % GP, rr.next() % 9});
    R.n = rows.size();
    R.cols.assign(402 * R.n, 0);
    R.bridge.assign(10 * R.n, 0);
    R.dm.resize(R.n);
    for (u64 r = 0; r < R.n; r++) {
        for (int a = 0; a < 4; a++) R.cols[(u64)a * R.n + r] = rows[r][a];
        R.cols[(u64)401 * R.n + r] = rr.next() % GP;
        R.bridge[r] = rows[r][4];
        R.dm[r] = (unsigned char)(r & 1);
    }
    R.c = 0x4B7FFFFFu;
    R.tiles = {-9, -10, 14, 15, 126, -135, -136, 0};
    R.ts = 6;
    const u64 ostride = 512;
    CHECK(R.n < ostride && (R.n >> R.ts) < R.tiles.size(), "corner shape");
    HRows RG = R;
    RG.nc = 404;
    RG.cols.resize((size_t)404 * R.n);
    for (u64 r = 0; r < R.n; r++) {
        RG.cols[(u64)402 * R.n + r] = R.cols[r];
        RG.cols[(u64)403 * R.n + r] = R.cols[R.n + r];
    }
    DescDev DD(D);
    const u32 L = D.n_look();
    const Corner A = corner_fold(D, DD, R, ch, ostride, first_nc, end_nc, "402");
    const Corner G = corner_fold(D, DD, RG, ch, ostride, first_nc, end_nc, "404 gain");
    CHECK(A.npois == 11 * R.n && G.npois == 7 * R.n && G.nmem > A.nmem,
          "gain atoms refused with 402 cells, read with 404: poisoned %llu %llu members %llu %llu",
          (unsigned long long)A.npois, (unsigned long long)G.npois, (unsigned long long)A.nmem,
          (unsigned long long)G.nmem);
    const GOut& g0 = A.g0;
    const GOut& gi = A.gi;
    const u64 nref = A.nref;
    const RowsDev X0(R, ostride, false), XG(RG, ostride, false);

    // Multiplicities: additive across chunks, off-table leaves add 0.
    {
        DBuf<u32> di(gi.idx);
        DBuf<unsigned long long> nn(1);
        CU(cudaMemset(nn.p, 0, 8));
        CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0, "zero_mult rc");
        CHECK(zkml_tv_rg_accum_mult_dev(di.p, ostride, L, (long long)R.n, mult.p, nn.p, 0) == 0, "accum rc");
        CHECK(zkml_tv_rg_accum_mult_dev(di.p, ostride, L, (long long)R.n, mult.p, nn.p, 0) == 0, "accum rc 2");
        CU(cudaDeviceSynchronize());
        std::vector<unsigned long long> mh(NTAB);
        CU(cudaMemcpy(mh.data(), mult.p, 8 * NTAB, cudaMemcpyDeviceToHost));
        std::vector<unsigned long long> want(NTAB, 0);
        for (u32 j = 0; j < L; j++)
            for (u64 r = 0; r < R.n; r++) {
                const u32 e = gi.idx[(u64)j * ostride + r];
                if (e != NONE) want[e] += 2;
            }
        CHECK(mh == want && nn.get()[0] == 2 * nref, "accum twice = 2 x histogram, none %llu", nn.get()[0]);
        // LogUp on the corner corpus: refusals break the balance, members alone keep it.
        for (const Corner* C : {&A, &G}) {
            DBuf<u32> dc(C->gi.idx);
            CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
                      zkml_tv_rg_accum_mult_dev(dc.p, ostride, L, (long long)R.n, mult.p, nullptr, 0) == 0 &&
                      zkml_tv_rg_build_table_dev(&ch, mult.p, tab.p, 0) == 0,
                  "corner logup launches");
            DBuf<u64> lv(C->g0.out);
            const Fr fl = gpu_frac(lv.p, (u64)L * ostride), ft = gpu_frac(tab.p, NTAB);
            Fr hm_ = fr_zero();
            for (u32 j = 0; j < L; j++)
                for (u64 r = 0; r < R.n; r++) {
                    const u64 at = (u64)j * ostride + r;
                    const u64* o = &C->g0.out[6 * at];
                    if (C->g0.idx[at] != NONE) hm_ = fr_add(hm_, Fr{h3(1), h3(o[3], o[4], o[5])});
                }
            CHECK(!fr_equal(fl, ft) && fr_equal(hm_, ft) && !h3zero(fl.q) && !h3zero(ft.q),
                  "corner logup (%s): all leaves unbalanced, members balanced", C == &A ? "402" : "404 gain");
        }
        Sha256 s;
        s.update(g0.out.data(), 8 * g0.out.size());
        s.update(g0.idx.data(), 4 * g0.idx.size());
        s.update(G.g0.out.data(), 8 * G.g0.out.size());
        s.update(G.g0.idx.data(), 4 * G.g0.idx.size());
        uint8_t o[32];
        s.final(o);
        g_self_digest = hexs(o, 32);
    }

    // Launcher refusals.
    {
        ZkmlTvRgCh bad = ch;
        bad.beta[1][2] = GP;
        int rcs = 0, want = 0;
        auto exp = [&](int rc, int w) {
            if (rc != w) printf("refusal %d: rc %d, want %d\n", want, rc, w);
            want++;
            rcs += rc == w;
        };
        DBuf<unsigned long long> nb(1);
        DBuf<u64> o((size_t)6 * 512 * L);
        DBuf<u32> ix((size_t)512 * L);
        const ZkmlTvRgDesc& d = DD.d;
        const long long rn = (long long)R.n;
        auto foldx = [&](const ZkmlTvRgDesc* dd, const ZkmlTvRgCh* cc, const u64* cols, u64 st, const u64* br, u64 bst,
                         const u32* cp, const int* tp, u64* op, u32* ip, unsigned long long* nbp, int gain) {
            return zkml_tv_rg_fold_leaves_gain_dev(dd, cc, cols, st, br, bst, nullptr, cp, tp, 6, op, ip, 512, nbp, rn, 0,
                                                   gain, 0);
        };
        auto fold = [&](const ZkmlTvRgDesc* dd, const ZkmlTvRgCh* cc, u64 st, u64 os, long long n, int mont, u64* op,
                         u32* ip, u32 ts) {
            return zkml_tv_rg_fold_leaves_dev(dd, cc, X0.cols.p, st, X0.bridge.p, st, nullptr, X0.c.p, X0.tiles.p, ts, op,
                                              ip, os, nb.p, n, mont, 0);
        };
        const u64 big = tv_rg::MAX_STRIDE + 1;
        exp(zkml_tv_rg_build_table_dev(nullptr, nullptr, tab.p, 0), -1);
        exp(zkml_tv_rg_build_table_dev(&ch, nullptr, nullptr, 0), -1);
        exp(zkml_tv_rg_build_table_dev(&bad, nullptr, tab.p, 0), -3);
        // Alignment, overlaps and strides.
        exp(zkml_tv_rg_build_table_dev(&ch, nullptr, tab.p + 1, 0), -2);
        exp(zkml_tv_rg_build_table_dev(&ch, reinterpret_cast<unsigned long long*>(tab.p), tab.p, 0), -2);
        exp(zkml_tv_rg_build_table_dev(&ch, reinterpret_cast<unsigned long long*>(tab.p + 6 * NTAB - 1), tab.p, 0), -2);
        exp(fold(&d, &ch, R.n, 512, rn, 0, o.p + 1, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n, 512, rn, 0, o.p, reinterpret_cast<u32*>(o.p + 6 * 511), 6), -2);
        exp(fold(&d, &ch, R.n, 512, rn, 0, const_cast<u64*>(X0.cols.p), nullptr, 6), -2);
        exp(fold(&d, &ch, R.n, 512, rn, 0, nullptr, reinterpret_cast<u32*>(const_cast<int*>(X0.tiles.p)), 6), -2);
        exp(foldx(&d, &ch, X0.cols.p, R.n, X0.bridge.p, R.n, X0.c.p, X0.tiles.p, o.p, ix.p,
                  reinterpret_cast<unsigned long long*>(ix.p + 7), 0),
            -2);
        exp(foldx(&d, &ch, X0.cols.p, big, X0.bridge.p, R.n, X0.c.p, X0.tiles.p, o.p, ix.p, nb.p, 0), -2);
        exp(foldx(&d, &ch, X0.cols.p, R.n, X0.bridge.p, big, X0.c.p, X0.tiles.p, o.p, ix.p, nb.p, 0), -2);
        exp(zkml_tv_rg_accum_mult_dev(ix.p, big, L, 8, mult.p, nullptr, 0), -2);
        exp(zkml_tv_rg_accum_mult_dev(ix.p, 512, L, 8, mult.p, mult.p + 5, 0), -2);
        exp(zkml_tv_rg_accum_mult_dev(ix.p, 512, L, 8, reinterpret_cast<unsigned long long*>(ix.p), nullptr, 0), -2);
        // The gain flag: 0 or 1, and with 1 the cells span 404 columns.
        exp(foldx(&d, &ch, XG.cols.p, R.n, XG.bridge.p, R.n, XG.c.p, XG.tiles.p, o.p, ix.p, nb.p, 2), -2);
        exp(foldx(&d, &ch, XG.cols.p, R.n, XG.bridge.p, R.n, XG.c.p, XG.tiles.p, o.p,
                  reinterpret_cast<u32*>(const_cast<u64*>(XG.cols.p) + 403 * R.n), nb.p, 1),
            -2);
        // Null inputs: refused only when a well-formed lookup reads them.
        Desc DO, DC;
        DO.add(0, 7, 7, lin({{413, 1}}, GP - 1));
        DO.add(0, 7, 7, lin({{413, GP - 1}}, 127));
        DO.add(0, 23, 23, lin({{414, 1}}));
        DO.add(0, 8, 8, lin({{415, 1}}, 9));
        DO.add(0, 8, 8, lin({{415, GP - 1}}, 126));
        DO.finalize();
        DC.add(0, 13, 13, lin({{0, 1}, {3, 2}}));
        DC.finalize();
        const DescDev DDO(DO), DDC(DC);
        exp(foldx(&DDO.d, &ch, X0.cols.p, R.n, X0.bridge.p, R.n, nullptr, X0.tiles.p, o.p, ix.p, nb.p, 0), -1);
        exp(foldx(&DDO.d, &ch, X0.cols.p, R.n, X0.bridge.p, R.n, X0.c.p, nullptr, o.p, ix.p, nb.p, 0), -1);
        exp(foldx(&d, &ch, nullptr, R.n, X0.bridge.p, R.n, X0.c.p, X0.tiles.p, o.p, ix.p, nb.p, 0), -1);
        exp(foldx(&d, &ch, X0.cols.p, R.n, nullptr, R.n, X0.c.p, X0.tiles.p, o.p, ix.p, nb.p, 0), -1);
        {
            DBuf<u64> o1(6 * 5 * 512), o2(6 * 5 * 512), o3(6 * 512), o4(6 * 512);
            DBuf<u32> i1(5 * 512), i2(5 * 512), i3(512), i4(512);
            DBuf<unsigned long long> n4(4);
            CU(cudaMemset(n4.p, 0, 32));
            const int r1 = foldx(&DDO.d, &ch, nullptr, R.n, nullptr, R.n, X0.c.p, X0.tiles.p, o1.p, i1.p, n4.p, 0);
            const int r2 = foldx(&DDO.d, &ch, X0.cols.p, R.n, X0.bridge.p, R.n, X0.c.p, X0.tiles.p, o2.p, i2.p, n4.p + 1, 0);
            const int r3 = foldx(&DDC.d, &ch, X0.cols.p, R.n, nullptr, R.n, nullptr, nullptr, o3.p, i3.p, n4.p + 2, 0);
            const int r4 = foldx(&DDC.d, &ch, X0.cols.p, R.n, X0.bridge.p, R.n, X0.c.p, X0.tiles.p, o4.p, i4.p, n4.p + 3, 0);
            CU(cudaDeviceSynchronize());
            const std::vector<unsigned long long> c4 = n4.get();
            CHECK(r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && o1.get() == o2.get() && i1.get() == i2.get() &&
                      o3.get() == o4.get() && i3.get() == i4.get() && c4[0] == c4[1] && c4[2] == c4[3] && c4[0] > 0 &&
                      c4[0] < 5 * R.n,
                  "null unread inputs fold as the full call: rc %d %d %d %d n_bad %llu %llu %llu %llu", r1, r2, r3, r4,
                  c4[0], c4[1], c4[2], c4[3]);
        }
        exp(fold(nullptr, &ch, R.n, 512, (long long)R.n, 0, o.p, ix.p, 6), -1);
        exp(fold(&d, &ch, R.n, 512, (long long)R.n, 0, nullptr, nullptr, 6), -1);
        exp(fold(&d, nullptr, R.n, 512, (long long)R.n, 0, o.p, nullptr, 6), -1);
        exp(fold(&d, &bad, R.n, 512, (long long)R.n, 0, o.p, nullptr, 6), -3);
        exp(fold(&d, &ch, R.n, 512, 0, 0, o.p, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n, 512, (1ll << 19) + 1, 0, o.p, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n - 1, 512, (long long)R.n, 0, o.p, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n, 500, (long long)R.n, 0, o.p, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n, 512, (long long)R.n, 2, o.p, ix.p, 6), -2);
        exp(fold(&d, &ch, R.n, 512, (long long)R.n, 0, o.p, ix.p, 32), -2);
        ZkmlTvRgDesc d0 = d;
        d0.n_look = 0;
        exp(fold(&d0, &ch, R.n, 512, (long long)R.n, 0, o.p, ix.p, 6), -2);
        Desc DL;
        std::vector<std::pair<u32, u64>> t17;
        for (u32 t = 0; t < 17; t++) t17.push_back({t, 1});
        Form f17;
        f17.t = t17;
        DL.add(0, 24, 24, f17);
        DL.add(2, 0, 25, lin({{0, 1}}), lin({{1, 1}, {2, 1}}));
        DL.finalize();
        const DescDev DDL(DL);
        ZkmlTvRgDesc d17 = DDL.d;
        d17.n_look = 1;
        exp(fold(&d17, &ch, R.n, 512, (long long)R.n, 0, o.p, ix.p, 6), -2);
        ZkmlTvRgDesc dv2 = DDL.d;
        dv2.look += 4;
        dv2.form_ptr += 4;
        dv2.form_const += 8;
        dv2.n_look = 1;
        exp(fold(&dv2, &ch, R.n, 512, (long long)R.n, 0, o.p, ix.p, 6), -2);
        exp(zkml_tv_rg_accum_mult_dev(nullptr, 512, L, 8, mult.p, nullptr, 0), -1);
        exp(zkml_tv_rg_accum_mult_dev(ix.p, 4, L, 8, mult.p, nullptr, 0), -2);
        exp(zkml_tv_rg_zero_mult_dev(nullptr, 0), -1);
        exp(zkml_tv_rg_scrub_dev(nullptr, 8, 0), -1);
        exp(zkml_tv_rg_scrub_dev(nullptr, 0, 0), 0);
        exp(zkml_tv_rg_tuple_cols_dev(nullptr, 0), -1);
        CU(cudaDeviceSynchronize());
        CHECK(rcs == want, "launcher refusals %d of %d", rcs, want);
        printf("[M] selftest launcher refusals: %d/%d\n", rcs, want);
    }

    // R-SC3 canaries: the scrub zeroes, a skipped scrub is caught, a graph scrubs.
    {
        DBuf<u32> di((size_t)L * ostride);
        DBuf<u64> dout((size_t)6 * L * ostride);
        long canaries = 0, dirt = 0;
        const std::pair<void*, size_t> bufs[3] = {{di.p, di.bytes()}, {dout.p, dout.bytes()}, {mult.p, 8 * NTAB}};
        for (auto& bb : bufs) {
            CU(cudaMemset(bb.first, 0xA5, bb.second));
            CHECK(zkml_tv_rg_scrub_dev(bb.first, bb.second, 0) == 0, "scrub rc");
            CU(cudaDeviceSynchronize());
            dirt += (long)dirty(bb.first, bb.second);
            canaries++;
        }
        CU(cudaMemset(di.p, 0xA5, di.bytes()));
        const uint64_t planted = dirty(di.p, di.bytes());
        CHECK(planted > 0, "a skipped scrub is caught by the canary");
        // Any alignment and length: bytes [4, 17) of a 0xA5 buffer, neighbours kept.
        {
            DBuf<unsigned char> u(32);
            CU(cudaMemset(u.p, 0xA5, 32));
            const int rc = zkml_tv_rg_scrub_dev(u.p + 4, 13, 0);
            CU(cudaDeviceSynchronize());
            const std::vector<unsigned char> h = u.get();
            int wrong = 0;
            for (int k = 0; k < 32; k++) wrong += h[k] != ((k >= 4 && k < 17) ? 0 : 0xA5);
            CHECK(rc == 0 && wrong == 0, "unaligned scrub: rc %d, %d bytes wrong", rc, wrong);
            canaries++;
            dirt += wrong;
        }
        // An abort path: with a launch error pending the scrub still zeroes, and
        // returns that error without clearing it.
        int e0 = 0, rc_pend = 0, kept = 0, rc_zero = 0, kept0 = 0;
        if (!g_no_plant) {
            CU(cudaMemset(di.p, 0xA5, di.bytes()));
            e0 = plant_error();
            rc_pend = zkml_tv_rg_scrub_dev(di.p, di.bytes(), 0);
            kept = (int)cudaGetLastError();
            CU(cudaDeviceSynchronize());
            const uint64_t pd = dirty(di.p, di.bytes());
            plant_error();
            rc_zero = zkml_tv_rg_scrub_dev(nullptr, 0, 0);
            kept0 = (int)cudaGetLastError();
            CHECK(e0 != 0 && rc_pend == e0 && kept == e0 && pd == 0 && rc_zero == e0 && kept0 == e0,
                  "pending error %d: scrub rc %d kept %d dirty %llu; 0 bytes rc %d kept %d", e0, rc_pend, kept,
                  (unsigned long long)pd, rc_zero, kept0);
            canaries++;
            dirt += (long)pd;
        }
        cudaStream_t st;
        CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t gr;
        cudaGraphExec_t gx;
        CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const int grc = zkml_tv_rg_scrub_dev(dout.p, dout.bytes(), st);
        CU(cudaStreamEndCapture(st, &gr));
        CU(cudaGraphInstantiate(&gx, gr, 0));
        CU(cudaMemsetAsync(dout.p, 0xA5, dout.bytes(), st));
        CU(cudaGraphLaunch(gx, st));
        CU(cudaStreamSynchronize(st));
        const uint64_t gd = dirty(dout.p, dout.bytes());
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(st);
        canaries++;
        dirt += (long)gd;
        CHECK(grc == 0 && dirt == 0, "R-SC3 scrub leaves 0 dirty words (%ld)", dirt);
        const bool pend_ok = g_no_plant || (e0 != 0 && rc_pend == e0 && kept == e0 && rc_zero == e0 && kept0 == e0);
        printf("TV_RSC3_CANARY %s canaries=%ld dirty=%ld planted_skip_nonzero=%llu graph_scrub=%d "
               "pending_error=%d scrub_rc=%d kept=%d unaligned=1%s\n",
               dirt == 0 && planted > 0 && grc == 0 && pend_ok ? "PASS" : "FAIL", canaries, dirt,
               (unsigned long long)planted, grc == 0, e0, rc_pend, kept,
               g_no_plant ? " (pending-error canary skipped: sanitizer run)" : "");
    }
    printf("RG_DIGEST selftest corner=%s\n", g_self_digest.c_str());
}

// ---- Rust KAT (opt_lean_gates): constants, tuple entries, table, leaves, LogUp

struct Rd {
    std::vector<uint8_t> b;
    size_t at = 0;
    bool load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        b.resize((size_t)ftell(f));
        fseek(f, 0, SEEK_SET);
        const bool ok = fread(b.data(), 1, b.size(), f) == b.size();
        fclose(f);
        return ok;
    }
    void need(size_t k) {
        if (at + k > b.size()) {
            printf("KAT truncated at byte %zu\n", at);
            exit(2);
        }
    }
    template <class T>
    T get() {
        need(sizeof(T));
        T x;
        memcpy(&x, &b[at], sizeof(T));
        at += sizeof(T);
        return x;
    }
};

struct KRow {
    u32 dmask;
    std::vector<u64> atoms;
    std::vector<uint8_t> mem;
    std::vector<u64> rep, q;
};
struct KGroup {
    u32 desc, label, c, ts;
    std::vector<int> tiles;
    u32 hyper[8];
    std::vector<KRow> rows;
};
struct KEnt {
    u32 tag;
    i64 key;
    u64 ttag, cols[4], q[3];
};
struct Kat {
    std::vector<uint8_t> widths;
    u64 r1 = 0, tblock = 0;
    i64 tlo[10], thi[10], tkoff[10];
    u64 tttag[10];
    ZkmlTvRgCh ch;
    std::vector<KEnt> ents;
    std::vector<Desc> descs;
    std::vector<KGroup> groups;
    u32 sq_s0 = 0;
    std::vector<u64> sq;
    u64 g_sq = 0;
    u32 j13 = 0, jd = 0;
};

// A descriptor as the exporter writes it: u32 n_look, then per lookup u32 op,
// u32 ref, u32 kind, u32 arg, u64 table tag and 4 forms.
Desc read_desc(Rd& r) {
    Desc D;
    const u32 nl = r.get<u32>();
    for (u32 j = 0; j < nl; j++) {
        r.get<u32>();
        r.get<u32>();
        const u32 kind = r.get<u32>(), arg = r.get<u32>();
        const u64 tt = r.get<u64>();
        Form f[4];
        for (auto& F : f) {
            const u32 nt = r.get<u32>();
            for (u32 t = 0; t < nt; t++) {
                const u32 a = r.get<u32>();
                F.t.push_back({a, r.get<u64>()});
            }
            F.c = r.get<u64>();
            F.dmc = r.get<u64>();
        }
        D.add(kind, arg, (u32)tt, f[0], f[1], f[2], f[3]);
    }
    D.finalize();
    return D;
}

bool load_kat(const char* path, Kat& K) {
    Rd r;
    if (!r.load(path)) return false;
    r.need(8);
    if (memcmp(r.b.data(), "TVRGKAT1", 8) != 0) return false;
    r.at = 8;
    if (r.get<u32>() != 1) return false;
    const u32 nw = r.get<u32>();
    for (u32 k = 0; k < nw; k++) K.widths.push_back(r.get<uint8_t>());
    K.r1 = r.get<u64>();
    K.tblock = r.get<u64>();
    if (r.get<u32>() != 10) return false;
    for (int t = 0; t < 10; t++) {
        K.tlo[t] = r.get<i64>();
        K.thi[t] = r.get<i64>();
        K.tkoff[t] = r.get<i64>();
        K.tttag[t] = r.get<u64>();
    }
    for (int h = 0; h < 3; h++) K.ch.gamma[h] = r.get<u64>();
    for (int i = 0; i < 3; i++)
        for (int h = 0; h < 3; h++) K.ch.beta[i][h] = r.get<u64>();
    for (int h = 0; h < 3; h++) K.ch.mu[h] = r.get<u64>();
    const u32 ne = r.get<u32>();
    for (u32 k = 0; k < ne; k++) {
        KEnt e;
        e.tag = r.get<u32>();
        e.key = r.get<i64>();
        e.ttag = r.get<u64>();
        for (auto& c : e.cols) c = r.get<u64>();
        for (auto& q : e.q) q = r.get<u64>();
        K.ents.push_back(e);
    }
    const u32 nd = r.get<u32>();
    for (u32 d = 0; d < nd; d++) K.descs.push_back(read_desc(r));
    const u32 ng = r.get<u32>();
    for (u32 gi = 0; gi < ng; gi++) {
        KGroup G;
        G.desc = r.get<u32>();
        G.label = r.get<u32>();
        G.c = r.get<u32>();
        G.ts = r.get<u32>();
        const u32 nt = r.get<u32>();
        for (u32 t = 0; t < nt; t++) G.tiles.push_back(r.get<int32_t>());
        for (auto& h : G.hyper) h = r.get<u32>();
        const u32 nr = r.get<u32>();
        const u32 L = K.descs.at(G.desc).n_look();
        for (u32 x = 0; x < nr; x++) {
            KRow R;
            R.dmask = r.get<u32>();
            for (u32 a = 0; a < NATOMS; a++) R.atoms.push_back(r.get<u64>());
            for (u32 j = 0; j < L; j++) {
                R.mem.push_back((uint8_t)r.get<u32>());
                R.rep.push_back(r.get<u64>());
                for (int h = 0; h < 3; h++) R.q.push_back(r.get<u64>());
            }
            G.rows.push_back(std::move(R));
        }
        K.groups.push_back(std::move(G));
    }
    K.sq_s0 = r.get<u32>();
    const u32 sl = r.get<u32>();
    for (u32 k = 0; k < sl; k++) K.sq.push_back(r.get<u64>());
    K.g_sq = r.get<u64>();
    K.j13 = r.get<u32>();
    K.jd = r.get<u32>();
    return r.at == r.b.size();
}

HRows rows_of(const KGroup& G) {
    HRows R;
    R.n = G.rows.size();
    R.cols.resize(402 * R.n);
    R.bridge.resize(10 * R.n);
    R.dm.resize(R.n);
    for (u64 x = 0; x < R.n; x++) {
        for (u32 a = 0; a < 402; a++) R.cols[(u64)a * R.n + x] = G.rows[x].atoms[a];
        for (u32 a = 0; a < 10; a++) R.bridge[(u64)a * R.n + x] = G.rows[x].atoms[402 + a];
        R.dm[x] = (unsigned char)G.rows[x].dmask;
    }
    R.c = G.c;
    R.tiles = G.tiles;
    R.ts = G.ts;
    return R;
}

const char* LABEL[4] = {"honest", "Range(13) key 8192", "Dec8 kappa 15 (s_T = -10)", "0*0 Dpos 63 wrap"};

void kat_mode(const Kat& K) {
    const uint8_t want_w[11] = {24, 23, 22, 14, 13, 10, 8, 7, 4, 3, 2};
    CHECK(K.widths.size() == 11 && memcmp(K.widths.data(), want_w, 11) == 0, "RG_RANGE_WIDTHS");
    uint64_t b = 0, c = 0;
    zkml_tv_rg_layout(3, 0, &b, &c);
    CHECK(K.r1 == 12609948 && c == K.r1 && K.tblock == 1024 && K.ents.size() == 691, "region 1 %llu, tuples %zu",
          (unsigned long long)K.r1, K.ents.size());
    int tag_bad = 0;
    for (int t = 0; t < 10; t++)
        tag_bad += K.tlo[t] != H_TAGS[t].lo || K.thi[t] != H_TAGS[t].hi || K.tkoff[t] != H_TAGS[t].koff ||
                   K.tttag[t] != (u64)(25 + t);
    CHECK(tag_bad == 0, "tag key ranges, offsets and table tags");
    // Tuple entries bit for bit, then the table against Rust and the host.
    DBuf<u64> tc(4 * 691);
    CHECK(zkml_tv_rg_tuple_cols_dev(tc.p, 0) == 0, "tuple_cols rc");
    CU(cudaDeviceSynchronize());
    const std::vector<u64> tch = tc.get();
    long cb = 0, kb = 0;
    for (u32 u = 0; u < 691; u++) {
        const KEnt& e = K.ents[u];
        for (int k = 0; k < 4; k++) cb += tch[4 * u + k] != e.cols[k];
        kb += e.ttag != 25 + e.tag;
    }
    const KEnt& d0 = K.ents[287];
    CHECK(cb == 0 && kb == 0, "691 tuple entries vs rg_tuple_table_entries: %ld words differ", cb);
    CHECK(d0.tag == 8 && d0.key == -135 && d0.cols[0] == GP - 135 && tch[4 * 287] == GP - 135,
          "Dec8 kappa -135 hashes as p - 135");
    DBuf<u64> tab(6 * NTAB);
    CHECK(zkml_tv_rg_build_table_dev(&K.ch, nullptr, tab.p, 0) == 0, "build_table rc");
    CU(cudaDeviceSynchronize());
    const std::vector<u64> th = tab.get();
    long rq = 0;
    for (u32 u = 0; u < 691; u++) {
        const u64* t = &th[6 * ((1ull << 24) + 12608512 + u)];
        for (int h = 0; h < 3; h++) rq += t[3 + h] != K.ents[u].q[h];
    }
    CHECK(rq == 0, "691 table q vs Rust gamma - rg_fold: %ld differ", rq);
    const TabStats S = check_table(th, K.ch, nullptr);
    CHECK(S.bad == 0, "table at the KAT challenges vs host: %llu bad", (unsigned long long)S.bad);
    printf("[M] kat table: region1=%llu tuples=691 tuple_q_mismatch=%ld tuple_cols_mismatch=%ld all_entries_mismatch=%llu "
           "dec8_v0=0x%016llx\n",
           (unsigned long long)K.r1, rq, cb, (unsigned long long)S.bad, (unsigned long long)tch[4 * 287]);

    DBuf<unsigned long long> mult(NTAB);
    Sha256 kd;
    long long leaves = 0, members = 0;
    int controls = 0, honest = 0;
    for (size_t gi = 0; gi < K.groups.size(); gi++) {
        const KGroup& G = K.groups[gi];
        const Desc& D = K.descs[G.desc];
        const u32 L = D.n_look();
        const HRows R = rows_of(G);
        u64 os = 256;
        while (os < R.n) os <<= 1;
        int sc_bad = 0;
        for (u64 x = 0; x < R.n; x++) {
            const u64 cw = G.c;
            sc_bad += G.rows[x].atoms[412] != cw || G.rows[x].atoms[413] != ((cw >> 23) & 0xFF) ||
                      G.rows[x].atoms[414] != (cw & 0x7FFFFF) || G.rows[x].atoms[415] != hfi(G.tiles[x >> G.ts]);
        }
        CHECK(sc_bad == 0, "group %zu: scalar atoms equal (c, c_e, c_f, s_T) of its inputs", gi);
        DescDev DD(D);
        const RowsDev X0(R, os, false), X1(R, os, true);
        const GOut g0 = gpu_fold(DD, &K.ch, R, X0, 0, true, true);
        const GOut g1 = gpu_fold(DD, &K.ch, R, X1, 1, true, true);
        const GOut gi_ = gpu_fold(DD, nullptr, R, X0, 0, false, true);
        CHECK(g0.rc == 0 && g1.rc == 0 && gi_.rc == 0, "group %zu fold rc", gi);
        long ib = 0, qb = 0;
        u64 nref = 0;
        Fr hl = fr_zero();
        for (u32 j = 0; j < L; j++) {
            for (u64 x = 0; x < R.n; x++) {
                const KRow& kr = G.rows[x];
                const u64 at = (u64)j * os + x;
                const bool m = kr.mem[j] != 0;
                nref += !m;
                members += m;
                ib += g0.idx[at] != (u32)rust_idx(D, j, m, kr.rep[j]);
                const u64* o = &g0.out[6 * at];
                qb += o[0] != 1 || o[1] || o[2] || o[3] != kr.q[3 * j] || o[4] != kr.q[3 * j + 1] || o[5] != kr.q[3 * j + 2];
                if (m) {
                    const u64* t = &th[6 * (u64)g0.idx[at]];
                    qb += t[3] != o[3] || t[4] != o[4] || t[5] != o[5];
                }
                hl = fr_add(hl, Fr{h3(1), h3(kr.q[3 * j], kr.q[3 * j + 1], kr.q[3 * j + 2])});
            }
        }
        leaves += (long long)L * R.n;
        CHECK(ib == 0 && qb == 0, "group %zu (%s): idx %ld q %ld differ from Rust", gi, LABEL[G.label], ib, qb);
        CHECK(g1.out == g0.out && g1.idx == g0.idx && gi_.idx == g0.idx, "group %zu: mont and idx-only passes equal", gi);
        CHECK(g0.nbad == nref && g1.nbad == nref && gi_.nbad == nref, "group %zu: n_bad %llu = Rust refusals %llu", gi,
              g0.nbad, (unsigned long long)nref);
        // LogUp: leaf fraction sum against the table weighted by the multiplicities.
        DBuf<u32> di(g0.idx);
        DBuf<u64> lv(g0.out);
        CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
                  zkml_tv_rg_accum_mult_dev(di.p, os, L, (long long)R.n, mult.p, nullptr, 0) == 0 &&
                  zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0,
              "group %zu logup launches", gi);
        const Fr fl = gpu_frac(lv.p, (u64)L * os), ft = gpu_frac(tab.p, NTAB);
        const bool bal = fr_equal(fl, ft) && !h3zero(fl.q) && !h3zero(ft.q);
        CHECK(fr_same(fl, hl), "group %zu: GPU leaf sum equals the Rust leaf sum exactly", gi);
        if (G.label == 0) {
            CHECK(bal && nref == 0, "group %zu honest: LogUp balanced", gi);
            honest++;
        } else {
            const bool refused = !bal && g0.nbad > 0;
            CHECK(refused, "control %s refused", LABEL[G.label]);
            controls += refused;
        }
        printf("[M] kat group %zu %-26s desc=%u rows=%llu leaves=%llu refused=%llu n_bad=%llu idx_mismatch=%ld "
               "q_mismatch=%ld logup=%s%s\n",
               gi, LABEL[G.label], G.desc, (unsigned long long)R.n, (unsigned long long)L * R.n,
               (unsigned long long)nref, g0.nbad, ib, qb, bal ? "BALANCED" : "MISMATCH",
               G.label ? (bal ? " ACCEPTED" : " REFUSED") : "");
        kd.update(g0.out.data(), 8 * g0.out.size());
        kd.update(g0.idx.data(), 4 * g0.idx.size());
    }
    CHECK(honest == 4 && controls == 3, "4 honest groups balanced, 3/3 controls refused");
    uint8_t o[32];
    kd.final(o);
    printf("[M] kat: groups=%zu leaves=%lld members=%lld honest_balanced=%d/4 controls_refused=%d/3\n", K.groups.size(),
           leaves, members, honest, controls);
    printf("RG_DIGEST kat leaves_idx=%s\n", hexs(o, 32).c_str());
}

// ---- k = 19: 1 honest chunk of Rust inputs through opt_lean_pack, the fold,
// the multiplicities and the table; Rust digests and sums; timing; controls.

struct K19 {
    u32 desc, k, c, ts;
    std::vector<int> tiles;
    u32 hyper[8];
    std::vector<u32> w, m, v, g;
    u64 n_bad, redraws;
    u64 lhs[6], rhs[6];
    std::string dig[4];
    u32 k14, wrap_row, r13_row;
};

bool load_k19(const char* path, K19& Z) {
    Rd r;
    if (!r.load(path)) return false;
    r.need(8);
    if (memcmp(r.b.data(), "TVRGK19\0", 8) != 0) return false;
    r.at = 8;
    if (r.get<u32>() != 1) return false;
    Z.desc = r.get<u32>();
    Z.k = r.get<u32>();
    Z.c = r.get<u32>();
    Z.ts = r.get<u32>();
    const u32 nt = r.get<u32>();
    for (u32 t = 0; t < nt; t++) Z.tiles.push_back(r.get<int32_t>());
    for (auto& h : Z.hyper) h = r.get<u32>();
    const u64 n = 1ull << Z.k;
    for (auto* vv : {&Z.w, &Z.m, &Z.v, &Z.g}) {
        vv->resize(n);
        for (u64 i = 0; i < n; i++) (*vv)[i] = r.get<u32>();
    }
    Z.n_bad = r.get<u64>();
    Z.redraws = r.get<u64>();
    for (auto& x : Z.lhs) x = r.get<u64>();
    for (auto& x : Z.rhs) x = r.get<u64>();
    for (auto& d : Z.dig) {
        r.need(32);
        d = hexs(&r.b[r.at], 32);
        r.at += 32;
    }
    Z.k14 = r.get<u32>();
    Z.wrap_row = r.get<u32>();
    Z.r13_row = r.get<u32>();
    return r.at == r.b.size();
}

struct Med {
    std::vector<float> v;
    void add(float x) { v.push_back(x); }
    float min() const { return *std::min_element(v.begin(), v.end()); }
    float med() {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};

void bench_mode(const Kat& K, const K19& Z, int reps) {
    const Desc& D = K.descs.at(Z.desc);
    const u32 L = D.n_look();
    const u64 n = 1ull << Z.k;
    const long long nn = (long long)n;
    cudaDeviceProp pr;
    CU(cudaGetDeviceProperties(&pr, 0));
    DescDev DD(D);
    DBuf<u32> dw(Z.w), dm_(Z.m), dv(Z.v), dg(Z.g), dc(std::vector<u32>{Z.c});
    DBuf<int> dt(Z.tiles);
    DBuf<u64> cols(402 * n), bridge(10 * n);
    DBuf<u32> rep((size_t)L * n), idx((size_t)L * n);
    DBuf<u64> out((size_t)6 * L * n), tab(6 * NTAB);
    DBuf<unsigned long long> mult(NTAB), cnt(8);
    DBuf<u32> orb(1);
    size_t fr = 0, tot = 0;
    CU(cudaMemGetInfo(&fr, &tot));
    const double used_mib = (double)(tot - fr) / (1 << 20);
    const double buf_mib = (double)(cols.bytes() + bridge.bytes() + rep.bytes() + idx.bytes() + out.bytes() + tab.bytes() +
                                    mult.bytes() + 4 * dw.bytes()) /
                           (1 << 20);
    CU(cudaMemset(cnt.p, 0, cnt.bytes()));
    CU(cudaMemset(orb.p, 0, 4));
    const TvOptLeanHyper hy{Z.hyper[0], Z.hyper[1], Z.hyper[2], Z.hyper[3],
                            Z.hyper[4], Z.hyper[5], Z.hyper[6], Z.hyper[7]};
    CHECK(zkml_tv_opt_lean_pack_dev(dw.p, dm_.p, dv.p, dg.p, nullptr, dc.p, dt.p, Z.ts, hy, cols.p, n, bridge.p, n, cnt.p,
                                    orb.p, nn, 0, 0) == 0,
          "opt_lean pack rc");
    CHECK(zkml_tv_opt_lean_check_dev(cols.p, n, bridge.p, n, nullptr, dc.p, dt.p, Z.ts, hy, cnt.p + 1, nullptr, nullptr,
                                     nn, 0, 0) == 0,
          "opt_lean check rc");
    CHECK(zkml_tv_opt_lean_lookups_dev(cols.p, n, bridge.p, n, nullptr, dc.p, dt.p, Z.ts, hy, rep.p, n, cnt.p + 2, nn,
                                       0, 0) == 0,
          "opt_lean lookups rc");
    auto fold = [&](u64* o, u32* ix, unsigned long long* nb) {
        return zkml_tv_rg_fold_leaves_dev(&DD.d, &K.ch, cols.p, n, bridge.p, n, nullptr, dc.p, dt.p, Z.ts, o, ix, n, nb,
                                          nn, 0, 0);
    };
    CHECK(fold(out.p, idx.p, cnt.p + 3) == 0, "fold rc");
    CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
              zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, cnt.p + 4, 0) == 0 &&
              zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0,
          "accum and table rc");
    CU(cudaDeviceSynchronize());
    const std::vector<unsigned long long> cn = cnt.get();
    CHECK(cn[0] == 0 && cn[1] == 0 && cn[2] == 0 && cn[3] == 0 && cn[4] == 0,
          "k19 counters: pack %llu gates %llu lookups %llu fold %llu none %llu", cn[0], cn[1], cn[2], cn[3], cn[4]);
    // Rust parity: digests, sums, and the indices against opt_lean_lookups.
    std::vector<u64> ho = out.get();
    const std::vector<u32> hi = idx.get(), hr = rep.get();
    const std::vector<unsigned long long> hmu = mult.get();
    const std::vector<u64> ht = tab.get();
    const std::string dl = dig64(ho.data(), 8 * ho.size()), di = dig64(hi.data(), 4 * hi.size()),
                      dmu = dig64(hmu.data(), 8 * hmu.size()), dtb = dig64(ht.data(), 8 * ht.size());
    CHECK(dl == Z.dig[0] && di == Z.dig[1] && dmu == Z.dig[2] && dtb == Z.dig[3], "k19 digests equal Rust");
    long long rb = 0;
    for (u32 j = 0; j < L; j++)
        for (u64 i = 0; i < n; i++) {
            const u32 r = hr[(u64)j * n + i];
            rb += hi[(u64)j * n + i] != (u32)rust_idx(D, j, r != NONE, r);
        }
    CHECK(rb == 0, "k19 idx vs opt_lean_lookups reported: %lld differ", rb);
    Ev ev;
    ev.start();
    const Fr fl = gpu_frac(out.p, (u64)L * n), ft = gpu_frac(tab.p, NTAB);
    const float frac_ms = ev.stop();
    const Fr rl{h3(Z.lhs[0], Z.lhs[1], Z.lhs[2]), h3(Z.lhs[3], Z.lhs[4], Z.lhs[5])};
    const Fr rt{h3(Z.rhs[0], Z.rhs[1], Z.rhs[2]), h3(Z.rhs[3], Z.rhs[4], Z.rhs[5])};
    const bool bal = fr_equal(fl, ft) && !h3zero(fl.q) && !h3zero(ft.q);
    CHECK(fr_same(fl, rl) && fr_same(ft, rt), "k19 leaf and table sums equal Rust exactly");
    CHECK(bal, "k19 LogUp: sum 1/(gamma - leaf) = sum mult/(gamma - table)");
    const H3 sv = fr_value(fl);
    printf("[M] k19 parity: rows=%llu leaves=%llu n_bad=%llu pack_refused=%llu gate_errors=%llu idx_vs_lookups_mismatch=%lld "
           "digests_vs_rust=%s logup=%s sum=(%llu,%llu,%llu)\n",
           (unsigned long long)n, (unsigned long long)L * n, cn[3], cn[0], cn[1], rb,
           (dl == Z.dig[0] && di == Z.dig[1] && dmu == Z.dig[2] && dtb == Z.dig[3]) ? "EQUAL" : "DIFFER",
           bal ? "BALANCED" : "MISMATCH", (unsigned long long)sv.c[0], (unsigned long long)sv.c[1],
           (unsigned long long)sv.c[2]);
    printf("RG_DIGEST k19 leaves=%s\nRG_DIGEST k19 idx=%s\nRG_DIGEST k19 mult=%s\nRG_DIGEST k19 table=%s\n", dl.c_str(),
           di.c_str(), dmu.c_str(), dtb.c_str());
    printf("RG_DIGEST k19 lhs=%s rhs=%s\n", fr_hex(fl).c_str(), fr_hex(ft).c_str());

    // Timing (each step alone, warm).
    Med t_tab, t_fold, t_fidx, t_fout, t_zero, t_acc;
    for (int r = 0; r < reps + 1; r++) {
        ev.start();
        CHECK(zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0, "timed table");
        const float a = ev.stop();
        ev.start();
        CHECK(fold(out.p, idx.p, cnt.p + 5) == 0, "timed fold");
        const float b = ev.stop();
        ev.start();
        CHECK(fold(nullptr, idx.p, cnt.p + 5) == 0, "timed fold idx");
        const float c = ev.stop();
        ev.start();
        CHECK(fold(out.p, nullptr, cnt.p + 5) == 0, "timed fold leaves");
        const float d = ev.stop();
        ev.start();
        CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0, "timed zero");
        const float e = ev.stop();
        ev.start();
        CHECK(zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, nullptr, 0) == 0, "timed accum");
        const float f = ev.stop();
        if (r == 0) continue;
        t_tab.add(a);
        t_fold.add(b);
        t_fidx.add(c);
        t_fout.add(d);
        t_zero.add(e);
        t_acc.add(f);
    }
    CU(cudaDeviceSynchronize());
    CHECK(cnt.get()[5] == 0, "timed folds refused nothing");
    CHECK(dig64(mult.get().data(), 8 * NTAB) == Z.dig[2], "timed multiplicities equal Rust");
    const double gb = (double)(out.bytes() + idx.bytes()) / 1e9;
    printf("[M] RG_BENCH dev=\"%s\" sm=%d.%d k=19 rows=%llu lookups=%u leaves=%llu table=%llu reps=%d "
           "build_table_ms=%.3f/%.3f fold_194_leaves_ms=%.3f/%.3f fold_idx_only_ms=%.3f/%.3f "
           "fold_leaves_only_ms=%.3f/%.3f accum_mult_ms=%.3f/%.3f zero_mult_ms=%.3f/%.3f (min/median) "
           "fold_write_GBps=%.0f vram_used_MiB=%.0f buffers_MiB=%.0f frac_check_ms=%.1f\n",
           pr.name, pr.major, pr.minor, (unsigned long long)n, L, (unsigned long long)L * n, (unsigned long long)NTAB,
           reps, t_tab.min(), t_tab.med(), t_fold.min(), t_fold.med(), t_fidx.min(), t_fidx.med(), t_fout.min(),
           t_fout.med(), t_acc.min(), t_acc.med(), t_zero.min(), t_zero.med(), gb / (t_fold.min() / 1e3), used_mib,
           buf_mib, frac_ms);
    if (reps > 1) {
        // Accum cost split: per lookup (hot entries) against spread addresses.
        std::vector<std::pair<float, u32>> pl;
        float sum_pl = 0;
        for (u32 j = 0; j < L; j++) {
            float best = 1e9f;
            for (int r = 0; r < 3; r++) {
                ev.start();
                CHECK(zkml_tv_rg_accum_mult_dev(idx.p + (u64)j * n, n, 1, nn, mult.p, nullptr, 0) == 0, "diag accum");
                best = std::min(best, ev.stop());
            }
            pl.push_back({best, j});
            sum_pl += best;
        }
        std::sort(pl.begin(), pl.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        printf("[M] accum_diag per_lookup_sum_ms=%.3f top:", sum_pl);
        for (int t = 0; t < 8; t++) {
            const u32 j = pl[t].second;
            std::vector<u32> col(hi.begin() + (u64)j * n, hi.begin() + (u64)(j + 1) * n);
            std::sort(col.begin(), col.end());
            u64 run = 1, top = 1, distinct = 1;
            for (u64 i = 1; i < n; i++) {
                run = col[i] == col[i - 1] ? run + 1 : 1;
                distinct += col[i] != col[i - 1];
                top = std::max(top, run);
            }
            printf(" j%u(kind%u,arg%u)=%.3fms,top%.3f,distinct%llu", j, D.kind[j], D.arg[j], pl[t].first,
                   (double)top / n, (unsigned long long)distinct);
        }
        printf("\n");
        std::vector<u32> sp((size_t)L * n);
        for (u64 i = 0; i < sp.size(); i++) sp[i] = (u32)((i * 0x9E3779B97F4A7C15ull) >> 39);
        DBuf<u32> dsp(sp);
        float best = 1e9f;
        for (int r = 0; r < 3; r++) {
            ev.start();
            CHECK(zkml_tv_rg_accum_mult_dev(dsp.p, n, L, nn, mult.p, nullptr, 0) == 0, "diag spread");
            best = std::min(best, ev.stop());
        }
        printf("[M] accum_diag spread_addresses_ms=%.3f (same %llu atomics, no hot entries)\n", best,
               (unsigned long long)L * n);
        CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
                  zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, nullptr, 0) == 0,
              "diag restore");
    }

    // Controls on the full chunk: patch, fold, refuse, unbalance, restore.
    auto run_ctl = [&](const char* name, auto&& site) {
        CU(cudaMemset(cnt.p + 6, 0, 16));
        CHECK(fold(out.p, idx.p, cnt.p + 6) == 0, "control fold rc");
        CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
                  zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, cnt.p + 7, 0) == 0 &&
                  zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0,
              "control table rc");
        CU(cudaDeviceSynchronize());
        const std::vector<unsigned long long> cc = cnt.get();
        const std::vector<u32> ci = idx.get();
        const bool s = site(ci);
        const Fr a = gpu_frac(out.p, (u64)L * n), b = gpu_frac(tab.p, NTAB);
        const bool mis = !fr_equal(a, b);
        const bool refused = cc[6] > 0 && s && mis;
        printf("[M] k19 control %-28s n_bad=%llu site_refused=%d logup=%s %s\n", name, cc[6], (int)s,
               mis ? "MISMATCH" : "BALANCED", refused ? "REFUSED" : "ACCEPTED");
        return refused;
    };
    auto atom_at = [&](u32 a, u64 r) -> u64 {
        u64 x = 0;
        if (a < 402) CU(cudaMemcpy(&x, cols.p + (u64)a * n + r, 8, cudaMemcpyDeviceToHost));
        else if (a < 412) CU(cudaMemcpy(&x, bridge.p + (u64)(a - 402) * n + r, 8, cudaMemcpyDeviceToHost));
        else if (a == 412) x = Z.c;
        else if (a == 413) x = (Z.c >> 23) & 0xFF;
        else if (a == 414) x = Z.c & 0x7FFFFF;
        else x = hfi(Z.tiles[r >> Z.ts]);
        return x;
    };
    int ctl = 0;
    {
        const u64 r = Z.r13_row;
        const u32 j = K.j13;
        const Form& F = D.forms[4 * j];
        u64 key = ha(F.c, F.dmc);
        for (auto& t : F.t) key = ha(key, hm(t.second, atom_at(t.first, r)));
        u32 a13 = NONE;
        u64 k13 = 0;
        for (auto& t : F.t)
            if (t.first < 402 && a13 == NONE) {
                a13 = t.first;
                k13 = t.second;
            }
        CHECK(D.kind[j] == 0 && D.arg[j] == 13 && a13 != NONE && key < 8192, "Range(13) leaf %u at row %llu", j,
              (unsigned long long)r);
        const u64 old = atom_at(a13, r), nw = ha(old, hm(hs(8192, key), hinv(k13)));
        CU(cudaMemcpy(cols.p + (u64)a13 * n + r, &nw, 8, cudaMemcpyHostToDevice));
        ctl += run_ctl("1 Range(13) key 8192", [&](const std::vector<u32>& ci) { return ci[(u64)j * n + r] == NONE; });
        CU(cudaMemcpy(cols.p + (u64)a13 * n + r, &old, 8, cudaMemcpyHostToDevice));
    }
    {
        const u32 j = K.jd;
        const u64 e149 = h_base(2, 8) + 149;
        std::vector<u64> k14;
        for (u64 i = 0; i < (1ull << Z.ts) && i < n; i++)
            if (hi[(u64)j * n + i] == e149) k14.push_back(i);
        CHECK(D.kind[j] == 2 && D.arg[j] == 8 && k14.size() == Z.k14 && Z.tiles[0] == -9, "Dec8 leaf %u: %zu kappa 14 rows",
              j, k14.size());
        const int t10 = -10;
        CU(cudaMemcpy(dt.p, &t10, 4, cudaMemcpyHostToDevice));
        ctl += run_ctl("2 Dec8 kappa 15 (s_T = -10)", [&](const std::vector<u32>& ci) {
            bool all = !k14.empty();
            for (u64 i : k14) all = all && ci[(u64)j * n + i] == NONE;
            return all;
        });
        CU(cudaMemcpy(dt.p, &Z.tiles[0], 4, cudaMemcpyHostToDevice));
    }
    {
        const u64 r = Z.wrap_row;
        const u32 s0 = K.sq_s0;
        std::vector<u64> old(K.sq.size());
        for (size_t k = 0; k < K.sq.size(); k++) old[k] = atom_at(s0 + (u32)k, r);
        const u64 old_gsq = atom_at(402 + 7, r);
        CHECK(Z.g[r] == 0 && s0 + K.sq.size() <= 402, "wrap row has g = 0");
        for (size_t k = 0; k < K.sq.size(); k++)
            CU(cudaMemcpy(cols.p + (u64)(s0 + k) * n + r, &K.sq[k], 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(bridge.p + 7 * n + r, &K.g_sq, 8, cudaMemcpyHostToDevice));
        u32 jd49 = NONE, jqb = NONE;
        for (const KGroup& G : K.groups)
            if (G.label == 3)
                for (u32 j = 0; j < L; j++)
                    if (!G.rows[0].mem[j]) {
                        if (D.kind[j] == 2 && D.arg[j] == 0 && jd49 == NONE) jd49 = j;
                        if (D.kind[j] == 1 && jqb == NONE) jqb = j;
                    }
        CHECK(jd49 != NONE && jqb != NONE, "wrap leaves from the KAT");
        ctl += run_ctl("3 0*0 Dpos 63 wrap", [&](const std::vector<u32>& ci) {
            return jd49 != NONE && jqb != NONE && ci[(u64)jd49 * n + r] == NONE && ci[(u64)jqb * n + r] == NONE;
        });
        for (size_t k = 0; k < K.sq.size(); k++)
            CU(cudaMemcpy(cols.p + (u64)(s0 + k) * n + r, &old[k], 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(bridge.p + 7 * n + r, &old_gsq, 8, cudaMemcpyHostToDevice));
    }
    CHECK(ctl == 3, "3/3 k19 controls refused");
    CU(cudaMemset(cnt.p + 6, 0, 8));
    CHECK(fold(out.p, idx.p, cnt.p + 6) == 0, "restored fold rc");
    CU(cudaDeviceSynchronize());
    ho = out.get();
    CHECK(cnt.get()[6] == 0 && dig64(ho.data(), 8 * ho.size()) == Z.dig[0], "restored chunk equals Rust again");
    printf("[M] k19 controls_refused=%d/3\n", ctl);
}

// ---- Chunk 16 at k = 19: the gain tie (404 cells, 195 leaves), Rust digests

struct C16 {
    u32 k = 0, c = 0, ts = 0;
    std::vector<int> tiles;
    u32 hyper[8];
    u64 dm_lo = 0, dm_hi = 0, gain_lo = 0, gain_hi = 0;
    Desc D;
    std::vector<u32> w, m, v, g;
    u64 redraws = 0;
    u64 lhs[6], rhs[6];
    std::string dig[4];
    u32 jg = 0, ctl_row = 0;
};

bool load_c16(const char* path, C16& Z) {
    Rd r;
    if (!r.load(path)) return false;
    r.need(8);
    if (memcmp(r.b.data(), "TVRGC16\0", 8) != 0) return false;
    r.at = 8;
    if (r.get<u32>() != 1) return false;
    Z.k = r.get<u32>();
    Z.c = r.get<u32>();
    Z.ts = r.get<u32>();
    const u32 nt = r.get<u32>();
    for (u32 t = 0; t < nt; t++) Z.tiles.push_back(r.get<int32_t>());
    for (auto& h : Z.hyper) h = r.get<u32>();
    Z.dm_lo = r.get<u64>();
    Z.dm_hi = r.get<u64>();
    Z.gain_lo = r.get<u64>();
    Z.gain_hi = r.get<u64>();
    Z.D = read_desc(r);
    if (Z.k > 19) return false;
    const u64 n = 1ull << Z.k;
    for (auto* vv : {&Z.w, &Z.m, &Z.v, &Z.g}) {
        vv->resize(n);
        for (u64 i = 0; i < n; i++) (*vv)[i] = r.get<u32>();
    }
    Z.redraws = r.get<u64>();
    for (auto& x : Z.lhs) x = r.get<u64>();
    for (auto& x : Z.rhs) x = r.get<u64>();
    for (auto& d : Z.dig) {
        r.need(32);
        d = hexs(&r.b[r.at], 32);
        r.at += 32;
    }
    Z.jg = r.get<u32>();
    Z.ctl_row = r.get<u32>();
    return r.at == r.b.size();
}

void c16_mode(const Kat& K, const C16& Z, int reps) {
    const Desc& D = Z.D;
    const u32 L = D.n_look();
    const u64 n = 1ull << Z.k;
    const long long nn = (long long)n;
    const u32 jg = Z.jg;
    int gain_reads = 0;
    for (u32 j = 0; j < L; j++)
        for (int h = 0; h < 4; h++)
            for (auto& t : D.forms[4 * j + h].t) gain_reads += (t.first >= 416) * (j == jg ? 1 : 1000);
    CHECK(L == 195 && jg == 194 && D.kind[jg] == 2 && D.arg[jg] == 9 && D.forms[4 * jg + 1].t.size() == 1 &&
              D.forms[4 * jg + 1].t[0].first == 417 && gain_reads == 1,
          "chunk 16: 195 leaves, leaf 194 Pow2E with v1 = gpe (atom 417) the only gain read (%d)", gain_reads);
    CHECK(Z.ctl_row >= Z.gain_lo && Z.ctl_row < Z.gain_hi && Z.dm_lo == 0 && Z.dm_hi <= Z.gain_lo && Z.gain_hi <= n,
          "chunk 16 row sets");
    cudaDeviceProp pr;
    CU(cudaGetDeviceProperties(&pr, 0));
    DescDev DD(D);
    std::vector<unsigned char> dmh(n);
    for (u64 i = 0; i < n; i++) dmh[i] = (unsigned char)(i >= Z.dm_lo && i < Z.dm_hi);
    DBuf<u32> dw(Z.w), dm_(Z.m), dv(Z.v), dg(Z.g), dc(std::vector<u32>{Z.c});
    DBuf<int> dt(Z.tiles);
    DBuf<unsigned char> ddm(dmh);
    DBuf<u64> cols((size_t)404 * n), bridge(10 * n);
    DBuf<u32> rep((size_t)L * n), idx((size_t)L * n);
    DBuf<u64> out((size_t)6 * L * n), tab(6 * NTAB);
    DBuf<unsigned long long> mult(NTAB), cnt(12);
    DBuf<u32> orb(1);
    size_t fr = 0, tot = 0;
    CU(cudaMemGetInfo(&fr, &tot));
    const double used_mib = (double)(tot - fr) / (1 << 20);
    CU(cudaMemset(cnt.p, 0, cnt.bytes()));
    CU(cudaMemset(orb.p, 0, 4));
    const TvOptLeanHyper hy{Z.hyper[0], Z.hyper[1], Z.hyper[2], Z.hyper[3],
                            Z.hyper[4], Z.hyper[5], Z.hyper[6], Z.hyper[7]};
    auto pack = [&](int mont) {
        return zkml_tv_opt_lean_pack_dev(dw.p, dm_.p, dv.p, dg.p, ddm.p, dc.p, dt.p, Z.ts, hy, cols.p, n, bridge.p, n,
                                         cnt.p, orb.p, nn, mont, 0) == 0 &&
               zkml_tv_opt_lean_gain_dev(cols.p, n, bridge.p, n, ddm.p, nullptr, n, Z.gain_lo, Z.gain_hi, cnt.p + 1, nn,
                                         mont, 0) == 0;
    };
    auto fold = [&](u64* o, u32* ix, unsigned long long* nb, int mont, int gain) {
        return zkml_tv_rg_fold_leaves_gain_dev(&DD.d, &K.ch, cols.p, n, bridge.p, n, ddm.p, dc.p, dt.p, Z.ts, o, ix, n,
                                               nb, nn, mont, gain, 0);
    };
    CHECK(pack(0), "c16 pack and gain tie rc");
    CHECK(zkml_tv_opt_lean_check_gain_dev(cols.p, n, bridge.p, n, ddm.p, dc.p, dt.p, Z.ts, hy, cnt.p + 2, nullptr,
                                          nullptr, nn, 0, Z.gain_lo, Z.gain_hi, 0) == 0,
          "c16 gates rc");
    CHECK(zkml_tv_opt_lean_lookups_gain_dev(cols.p, n, bridge.p, n, ddm.p, dc.p, dt.p, Z.ts, hy, rep.p, n, cnt.p + 3, nn,
                                            0, Z.gain_lo, Z.gain_hi, 0) == 0,
          "c16 opt_lean lookups rc");
    CHECK(fold(out.p, idx.p, cnt.p + 4, 0, 1) == 0, "c16 gain fold rc");
    CHECK(zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
              zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, cnt.p + 5, 0) == 0 &&
              zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0,
          "c16 accum and table rc");
    CU(cudaDeviceSynchronize());
    const std::vector<unsigned long long> cn = cnt.get();
    CHECK(cn[0] == 0 && cn[1] == 0 && cn[2] == 0 && cn[3] == 0 && cn[4] == 0 && cn[5] == 0,
          "c16 counters: pack %llu gain %llu gates %llu lookups %llu fold %llu none %llu", cn[0], cn[1], cn[2], cn[3],
          cn[4], cn[5]);
    std::vector<u64> ho = out.get();
    const std::vector<u32> hi = idx.get(), hr = rep.get();
    const std::vector<unsigned long long> hmu = mult.get();
    const std::vector<u64> ht = tab.get();
    const std::string dl = dig64(ho.data(), 8 * ho.size()), di = dig64(hi.data(), 4 * hi.size()),
                      dmu = dig64(hmu.data(), 8 * hmu.size()), dtb = dig64(ht.data(), 8 * ht.size());
    const bool deq = dl == Z.dig[0] && di == Z.dig[1] && dmu == Z.dig[2] && dtb == Z.dig[3];
    CHECK(deq, "c16 digests equal Rust");
    long long rb = 0;
    for (u32 j = 0; j < L; j++)
        for (u64 i = 0; i < n; i++) {
            const u32 r = hr[(u64)j * n + i];
            rb += hi[(u64)j * n + i] != (u32)rust_idx(D, j, r != NONE, r);
        }
    CHECK(rb == 0, "c16 idx vs opt_lean_lookups_gain reported: %lld differ", rb);
    u64 pow2e = 0;
    for (u64 i = 0; i < n; i++) pow2e += hi[(u64)jg * n + i] != NONE;
    CHECK(pow2e == n, "c16: all %llu Pow2E leaves on the table", (unsigned long long)n);
    const Fr fl = gpu_frac(out.p, (u64)L * n), ft = gpu_frac(tab.p, NTAB);
    const Fr rl{h3(Z.lhs[0], Z.lhs[1], Z.lhs[2]), h3(Z.lhs[3], Z.lhs[4], Z.lhs[5])};
    const Fr rt{h3(Z.rhs[0], Z.rhs[1], Z.rhs[2]), h3(Z.rhs[3], Z.rhs[4], Z.rhs[5])};
    const bool bal = fr_equal(fl, ft) && !h3zero(fl.q) && !h3zero(ft.q);
    CHECK(fr_same(fl, rl) && fr_same(ft, rt), "c16 leaf and table sums equal Rust exactly");
    CHECK(bal, "c16 LogUp balanced");
    const H3 sv = fr_value(fl);
    printf("[M] c16 parity: rows=%llu lookups=%u leaves=%llu decay=[%llu,%llu) gain=[%llu,%llu) tiles=%zu n_bad=%llu "
           "gate_errors=%llu gain_n_bad=%llu idx_vs_lookups_gain_mismatch=%lld pow2e_members=%llu digests_vs_rust=%s "
           "logup=%s sum=(%llu,%llu,%llu)\n",
           (unsigned long long)n, L, (unsigned long long)L * n, (unsigned long long)Z.dm_lo,
           (unsigned long long)Z.dm_hi, (unsigned long long)Z.gain_lo, (unsigned long long)Z.gain_hi, Z.tiles.size(),
           cn[4], cn[2], cn[1], rb, (unsigned long long)pow2e, deq ? "EQUAL" : "DIFFER", bal ? "BALANCED" : "MISMATCH",
           (unsigned long long)sv.c[0], (unsigned long long)sv.c[1], (unsigned long long)sv.c[2]);
    printf("RG_DIGEST c16 leaves=%s\nRG_DIGEST c16 idx=%s\nRG_DIGEST c16 mult=%s\nRG_DIGEST c16 table=%s\n", dl.c_str(),
           di.c_str(), dmu.c_str(), dtb.c_str());
    printf("RG_DIGEST c16 lhs=%s rhs=%s\n", fr_hex(fl).c_str(), fr_hex(ft).c_str());

    // Timing of the 195-leaf fold and its multiplicities.
    Ev ev;
    Med t_fold, t_acc;
    for (int r = 0; r < reps + 1; r++) {
        ev.start();
        CHECK(fold(out.p, idx.p, cnt.p + 6, 0, 1) == 0, "timed c16 fold");
        const float a = ev.stop();
        ev.start();
        CHECK(zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, nullptr, 0) == 0, "timed c16 accum");
        const float b = ev.stop();
        if (r == 0) continue;
        t_fold.add(a);
        t_acc.add(b);
    }
    CU(cudaDeviceSynchronize());
    CHECK(cnt.get()[6] == 0, "timed c16 folds refused nothing");
    printf("[M] RG_BENCH_C16 dev=\"%s\" k=%u lookups=%u leaves=%llu reps=%d fold_195_leaves_ms=%.3f/%.3f "
           "accum_mult_195_ms=%.3f/%.3f (min/median) vram_used_MiB=%.0f\n",
           pr.name, Z.k, L, (unsigned long long)L * n, reps, t_fold.min(), t_fold.med(), t_acc.min(), t_acc.med(),
           used_mib);

    // Controls: a forged gpe on a gain row, then the chunk through the 402-cell entry.
    int ctl = 0;
    {
        const u64 r = Z.ctl_row;
        u64* const pe = cols.p + (u64)403 * n + r;
        u64 old = 0;
        CU(cudaMemcpy(&old, pe, 8, cudaMemcpyDeviceToHost));
        const u64 forged = ha(old, old);
        CU(cudaMemcpy(pe, &forged, 8, cudaMemcpyHostToDevice));
        CU(cudaMemset(cnt.p + 7, 0, 16));
        CHECK(fold(out.p, idx.p, cnt.p + 7, 0, 1) == 0 && zkml_tv_rg_zero_mult_dev(mult.p, 0) == 0 &&
                  zkml_tv_rg_accum_mult_dev(idx.p, n, L, nn, mult.p, cnt.p + 8, 0) == 0 &&
                  zkml_tv_rg_build_table_dev(&K.ch, mult.p, tab.p, 0) == 0,
              "c16 control launches");
        CU(cudaDeviceSynchronize());
        const std::vector<unsigned long long> cc = cnt.get();
        u32 site = 0;
        CU(cudaMemcpy(&site, idx.p + (u64)jg * n + r, 4, cudaMemcpyDeviceToHost));
        const Fr a = gpu_frac(out.p, (u64)L * n), b = gpu_frac(tab.p, NTAB);
        const bool mis = !fr_equal(a, b);
        const bool refused = cc[7] == 1 && cc[8] == 1 && site == NONE && mis;
        printf("[M] c16 control 4 gpe doubled on gain row %llu: n_bad=%llu site_refused=%d logup=%s %s\n",
               (unsigned long long)r, cc[7], (int)(site == NONE), mis ? "MISMATCH" : "BALANCED",
               refused ? "REFUSED" : "ACCEPTED");
        ctl += refused;
        CU(cudaMemcpy(pe, &old, 8, cudaMemcpyHostToDevice));
    }
    {
        CU(cudaMemset(cnt.p + 9, 0, 8));
        CHECK(zkml_tv_rg_fold_leaves_dev(&DD.d, &K.ch, cols.p, n, bridge.p, n, ddm.p, dc.p, dt.p, Z.ts, out.p, idx.p, n,
                                         cnt.p + 9, nn, 0, 0) == 0,
              "c16 through the 402-cell entry rc");
        CU(cudaDeviceSynchronize());
        const unsigned long long nb0 = cnt.get()[9];
        const std::vector<u32> h0 = idx.get();
        u64 g_none = 0, other = 0;
        for (u32 j = 0; j < L; j++)
            for (u64 i = 0; i < n; i++) {
                const bool same = h0[(u64)j * n + i] == hi[(u64)j * n + i];
                if (j == jg) g_none += h0[(u64)j * n + i] == NONE;
                else other += !same;
            }
        const bool refused = nb0 == n && g_none == n && other == 0;
        printf("[M] c16 control 5 gain atoms without the gain flag: n_bad=%llu pow2e_refused=%llu other_changed=%llu %s\n",
               nb0, (unsigned long long)g_none, (unsigned long long)other, refused ? "REFUSED" : "ACCEPTED");
        ctl += refused;
    }
    CHECK(ctl == 2, "2/2 c16 controls refused");
    // Montgomery cells and bridge (pack and gain tie with mont = 1): the same leaves.
    CU(cudaMemset(cnt.p, 0, cnt.bytes()));
    CHECK(pack(1), "c16 mont pack rc");
    CHECK(fold(out.p, idx.p, cnt.p + 4, 1, 1) == 0, "c16 mont fold rc");
    CU(cudaDeviceSynchronize());
    const std::vector<unsigned long long> cm = cnt.get();
    ho = out.get();
    const bool meq = dig64(ho.data(), 8 * ho.size()) == Z.dig[0] && dig64(idx.get().data(), 4 * hi.size()) == Z.dig[1];
    CHECK(cm[0] == 0 && cm[1] == 0 && cm[4] == 0 && meq, "c16 mont = 1 leaves and idx equal Rust");
    printf("[M] c16 mont: n_bad=%llu leaves_idx_vs_rust=%s; controls_refused=%d/2\n", cm[4], meq ? "EQUAL" : "DIFFER",
           ctl);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "selftest" && mode != "kat" && mode != "all" && mode != "san") {
        printf("usage: rg_table selftest | kat <rg_kat.bin> | all <rg_kat.bin> <rg_k19.bin> <rg_c16.bin> [reps] | "
               "san <kat> <k19> <c16>\n");
        return 2;
    }
    CU(cudaSetDevice(0));
    const auto t0 = std::chrono::steady_clock::now();
    g_no_plant = mode == "san";
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--no-plant") g_no_plant = true;
    }
    selftest();
    if (mode != "selftest") {
        Kat K;
        if (argc < 3 || !load_kat(argv[2], K)) {
            printf("cannot read KAT %s\n", argc > 2 ? argv[2] : "");
            return 2;
        }
        kat_mode(K);
        if (mode == "all" || mode == "san") {
            const int reps = mode == "san" ? 1 : (argc > 5 ? atoi(argv[5]) : 10);
            {
                K19 Z;
                if (argc < 4 || !load_k19(argv[3], Z)) {
                    printf("cannot read k19 file %s\n", argc > 3 ? argv[3] : "");
                    return 2;
                }
                bench_mode(K, Z, reps);
            }
            C16 Z16;
            if (argc < 5 || !load_c16(argv[4], Z16)) {
                printf("cannot read c16 file %s\n", argc > 4 ? argv[4] : "");
                return 2;
            }
            c16_mode(K, Z16, reps);
        }
    }
    CU(cudaDeviceSynchronize());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("TV_RG_TABLE %s mode=%s checks_ok=%ld checks_bad=%ld wall_s=%.1f\n", g_bad == 0 ? "PASS" : "FAIL",
           mode.c_str(), g_ok, g_bad, s);
    return g_bad == 0 ? 0 : 1;
}

#endif  // TV_RG_TABLE_MAIN
