// Training verification (Stage B.3, Lane B3-C2): sm_90 kernels of the B.3
// cast-exponent bridge of tv_opt19_prove. Author: Deepak Buddha
//
// 2 jobs, both on secret cells, both constant flow:
//   fill  COL_EG of 1 chunk column: row x of piece p holds
//         sum_t F[off_t + ((x - row_p) >> lo_t) & (2^(hi_t - lo_t) - 1)] + cst_p
//         (F the 9 FLOOR blocks; rows outside every piece hold 0). This is the
//         spec 2.5 identity COL_EG(i, j) = a_floor[i] + b_floor[j] - 18.
//   eval  the multilinear value sum_(x < 2^m) eq(r, x) S[off + x] of a batch
//         of units (bit i of x against r[s0 + i]), with r in E = GF(p^3) =
//         GF(p)[X]/(X^3 - 7). It gives both sides of the 105 piece-level COL_EG
//         ties, the 9 FLOOR -> O_tail mirror ties, the 2 13-round gain ties of
//         all 4,352 (gsm, e_c) pairs and the T7 chunk ties.
//
// eval, per unit: blocks of 2^10 rows; each block builds eq(r_lo, .) for its
// 2^10 rows in shared memory, takes eq(r_hi, block) once, reduces by warp
// shuffle then shared memory into 1 partial; olin_sum_k adds the partials in
// block order (fixed tree, so the value is deterministic).
//
// Constant flow (strict sass_taint): every field op is a volatile PTX carry
// chain with borrow masks (no data compare, no data predicate); secret loads
// pass through opq; loops and branches read unit shapes, piece tables and row
// indices only (all public); every address comes from public values; no local
// memory; no float or MUFU op. The shared reduction slots are zeroed on exit.
//
// Host checks: every buffer span (unsigned __int128 ends) apart from every
// other, lengths <= 2^40 words, points canonical, piece words canonical.
//
// Build (tv-build1, CUDA 12.9):
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -cubin -Xptxas -v -o bwd_otail_lin.cubin bwd_otail_lin.cu
//   nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo -DTV_BWD_OTAIL_LIN_MAIN -o bwd_otail_lin_kat bwd_otail_lin.cu
// Taint: python3 scripts/tv/sass_taint.py --strict --cubin bwd_otail_lin.cubin
//   --sig 'olin_dot_k:ptr=0x210' --sig 'olin_sum_k:ptr=0x210' --sig 'olin_fill_k:ptr=0x220'
// Harness: ./bwd_otail_lin_kat kat | san | bench [reps]

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#define OL_HD __host__ __device__ __forceinline__

namespace tv_olin {

constexpr uint64_t P = 0xFFFFFFFF00000001ULL;
constexpr int TPB = 256;
constexpr int LO = 10;
constexpr int BLK_ROWS = 1 << LO;
constexpr int NWARP = TPB / 32;
constexpr int MAX_VARS = 24;
constexpr int PT_WORDS = 3 * MAX_VARS;
constexpr int UNIT_WORDS = 3;
constexpr int PIECE_WORDS = 6;
constexpr int MAX_TERMS = 2;
constexpr uint32_t MAX_UNITS = 65535;
constexpr uint32_t MAX_PIECES = 64;
constexpr uint32_t MAX_PTS = 256;
constexpr uint64_t MAX_STRIDE = 1ULL << 40;

enum { OL_ERR_NULL = -1, OL_ERR_SHAPE = -2, OL_ERR_LAUNCH = -3, OL_ERR_COPY = -4 };

// Hides a secret word from the compiler so no select or branch reads it.
__device__ __forceinline__ uint64_t opq(uint64_t x) {
    asm volatile("" : "+l"(x));
    return x;
}

// ---------------------------------------------------------------------------
// Goldilocks, constant flow (device: PTX carry chains; host: plain C)
// ---------------------------------------------------------------------------

#ifndef __CUDA_ARCH__
constexpr uint64_t EPS = 0xFFFFFFFFULL;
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

OL_HD uint64_t gl_add(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm volatile("{\n\t.reg .u64 np, t, m;\n\t"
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

OL_HD uint64_t gl_sub(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm volatile("{\n\t.reg .u64 t, m;\n\t"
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

OL_HD uint64_t gl_mul(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm volatile("{\n\t.reg .u64 lo, hi, hh, hl, t1, y, z, bm, cm, t, m;\n\t"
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
OL_HD uint64_t gl_sum3(uint64_t a0, uint64_t b0, uint64_t a1, uint64_t b1, uint64_t a2, uint64_t b2) {
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm volatile("{\n\t.reg .u64 w0, w1, w2, hh, hl, n, t1, y, z, bm, cm, t, m;\n\t"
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

// ---------------------------------------------------------------------------
// E = GF(p^3), X^3 = 7 (the coordinate order of goldilocks::Ext)
// ---------------------------------------------------------------------------

struct E3 {
    uint64_t c0, c1, c2;
};

OL_HD E3 e3(uint64_t a, uint64_t b, uint64_t c) {
    E3 r;
    r.c0 = a;
    r.c1 = b;
    r.c2 = c;
    return r;
}
OL_HD E3 e_zero() { return e3(0, 0, 0); }
OL_HD E3 e_one() { return e3(1, 0, 0); }
OL_HD E3 e_add(E3 a, E3 b) { return e3(gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)); }
OL_HD E3 e_sub(E3 a, E3 b) { return e3(gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)); }
OL_HD E3 e_mulb(E3 a, uint64_t s) { return e3(gl_mul(a.c0, s), gl_mul(a.c1, s), gl_mul(a.c2, s)); }
OL_HD E3 e_mul(E3 a, E3 b) {
    const uint64_t a1w = gl_mul(a.c1, 7), a2w = gl_mul(a.c2, 7);
    return e3(gl_sum3(a.c0, b.c0, a1w, b.c2, a2w, b.c1), gl_sum3(a.c0, b.c1, a.c1, b.c0, a2w, b.c2),
              gl_sum3(a.c0, b.c2, a.c1, b.c1, a.c2, b.c0));
}
OL_HD E3 ld3(const uint64_t* q) { return e3(q[0], q[1], q[2]); }
OL_HD void st3(uint64_t* q, E3 v) {
    q[0] = v.c0;
    q[1] = v.c1;
    q[2] = v.c2;
}

// eq(r[0..n), bits of x) with r public (bit i of x against r[i]).
__device__ __forceinline__ E3 eq_bits(const uint64_t* r, uint32_t n, uint64_t x) {
    E3 acc = e_one();
    for (uint32_t i = 0; i < n; i++) {
        const E3 ri = ld3(r + 3 * i);
        const E3 f = ((x >> i) & 1) ? ri : e_sub(e_one(), ri);
        acc = e_mul(acc, f);
    }
    return acc;
}

__device__ __forceinline__ E3 shfl_down3(E3 v, int off) {
    E3 o;
    o.c0 = __shfl_down_sync(0xffffffffu, (unsigned long long)v.c0, off);
    o.c1 = __shfl_down_sync(0xffffffffu, (unsigned long long)v.c1, off);
    o.c2 = __shfl_down_sync(0xffffffffu, (unsigned long long)v.c2, off);
    return o;
}

// Unit word 1: m (8 bits) | s0 << 8 (8 bits) | pt << 16.
OL_HD uint32_t unit_m(uint64_t w1) { return (uint32_t)(w1 & 0xFF); }
OL_HD uint32_t unit_s0(uint64_t w1) { return (uint32_t)((w1 >> 8) & 0xFF); }
OL_HD uint32_t unit_pt(uint64_t w1) { return (uint32_t)(w1 >> 16); }
OL_HD uint32_t unit_lo(uint32_t m) { return m < (uint32_t)LO ? m : (uint32_t)LO; }

// ---------------------------------------------------------------------------
// Kernels (all strictly constant flow on sm_90)
// ---------------------------------------------------------------------------

// Grid (blocks of the largest unit, units). Block b of unit u writes partial
// part[w2 + b] = sum over its 2^lo rows of eq(r, x) S[off + x].
__global__ void __launch_bounds__(TPB)
olin_dot_k(const uint64_t* __restrict__ src, const uint64_t* __restrict__ units, const uint64_t* __restrict__ pts,
           uint64_t* __restrict__ part) {
    __shared__ E3 eq_lo[BLK_ROWS];
    __shared__ E3 red[NWARP];
    const uint32_t u = blockIdx.y;
    const uint64_t off = units[UNIT_WORDS * u], w1 = units[UNIT_WORDS * u + 1], pbase = units[UNIT_WORDS * u + 2];
    const uint32_t m = unit_m(w1), lo = unit_lo(m);
    const uint64_t nb = 1ULL << (m - lo);
    if ((uint64_t)blockIdx.x >= nb) return;
    const uint64_t* r = pts + (size_t)unit_pt(w1) * PT_WORDS + 3 * unit_s0(w1);
    const uint32_t nrow = 1u << lo;
    for (uint32_t e = threadIdx.x; e < nrow; e += TPB) eq_lo[e] = eq_bits(r, lo, e);
    const E3 hi = eq_bits(r + 3 * lo, m - lo, blockIdx.x);
    __syncthreads();
    const uint64_t base = off + ((uint64_t)blockIdx.x << lo);
    E3 acc = e_zero();
    for (uint32_t e = threadIdx.x; e < nrow; e += TPB) acc = e_add(acc, e_mulb(eq_lo[e], opq(src[base + e])));
    acc = e_mul(acc, hi);
    for (int o = 16; o > 0; o >>= 1) acc = e_add(acc, shfl_down3(acc, o));
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        E3 v = lane < (uint32_t)NWARP ? red[lane] : e_zero();
        // Each lane clears the slot it read; no secret stays in shared memory.
        if (lane < (uint32_t)NWARP) red[lane] = e_zero();
        for (int o = 16; o > 0; o >>= 1) v = e_add(v, shfl_down3(v, o));
        if (lane == 0) st3(part + 3 * (pbase + blockIdx.x), v);
    }
}

// Thread u adds the partials of unit u in block order.
__global__ void __launch_bounds__(TPB)
olin_sum_k(const uint64_t* __restrict__ part, const uint64_t* __restrict__ units, uint32_t n_units,
           uint64_t* __restrict__ out) {
    const uint32_t u = blockIdx.x * TPB + threadIdx.x;
    if (u >= n_units) return;
    const uint64_t w1 = units[UNIT_WORDS * u + 1], pbase = units[UNIT_WORDS * u + 2];
    const uint32_t m = unit_m(w1);
    const uint64_t nb = 1ULL << (m - unit_lo(m));
    E3 acc = e_zero();
    for (uint64_t b = 0; b < nb; b++) acc = e_add(acc, ld3(part + 3 * (pbase + b)));
    st3(out + 3 * u, acc);
}

// Piece words: row, cst, off_0, off_1, m | nterm << 8 | lo_0 << 16 | hi_0 << 24
// | lo_1 << 32 | hi_1 << 40, 0. Grid-stride over the rows of 1 column.
__global__ void __launch_bounds__(TPB)
olin_fill_k(uint64_t* __restrict__ dst, uint64_t n_rows, const uint64_t* __restrict__ floors,
            const uint64_t* __restrict__ pieces, uint32_t n_pieces) {
    const uint64_t stride = (uint64_t)gridDim.x * TPB;
    for (uint64_t x = (uint64_t)blockIdx.x * TPB + threadIdx.x; x < n_rows; x += stride) {
        uint64_t v = 0;
        for (uint32_t p = 0; p < n_pieces; p++) {
            const uint64_t* pc = pieces + PIECE_WORDS * p;
            const uint64_t row = pc[0], sh = pc[4];
            const uint32_t m = (uint32_t)(sh & 0xFF), nt = (uint32_t)((sh >> 8) & 0xFF);
            if (x >= row && x - row < (1ULL << m)) {
                const uint64_t xl = x - row;
                v = pc[1];
                for (uint32_t t = 0; t < nt; t++) {
                    const uint32_t tlo = (uint32_t)((sh >> (16 + 16 * t)) & 0xFF);
                    const uint32_t thi = (uint32_t)((sh >> (24 + 16 * t)) & 0xFF);
                    const uint64_t idx = pc[2 + t] + ((xl >> tlo) & ((1ULL << (thi - tlo)) - 1));
                    v = gl_add(v, opq(floors[idx]));
                }
            }
        }
        dst[x] = v;
    }
}

// ---------------------------------------------------------------------------
// Host checks of the public tables
// ---------------------------------------------------------------------------

// Units inside the source, points inside the table, partial blocks apart and
// inside the partial buffer. Returns the largest block count, 0 on a refusal.
static uint64_t check_units(const uint64_t* units, uint32_t n_units, uint32_t n_pts, uint64_t src_len,
                            uint64_t n_part) {
    uint64_t nb_max = 0, used = 0;
    for (uint32_t u = 0; u < n_units; u++) {
        const uint64_t off = units[UNIT_WORDS * u], w1 = units[UNIT_WORDS * u + 1];
        const uint64_t pbase = units[UNIT_WORDS * u + 2];
        const uint32_t m = unit_m(w1), s0 = unit_s0(w1), pt = unit_pt(w1);
        if (m > (uint32_t)MAX_VARS || s0 + m > (uint32_t)MAX_VARS || pt >= n_pts) return 0;
        if (off > src_len || (1ULL << m) > src_len - off) return 0;
        const uint64_t nb = 1ULL << (m - unit_lo(m));
        if (pbase != used || pbase + nb > n_part) return 0;
        used += nb;
        nb_max = nb > nb_max ? nb : nb_max;
    }
    return nb_max;
}

static bool check_pieces(const uint64_t* pieces, uint32_t n_pieces, uint64_t n_rows, uint64_t n_floor) {
    for (uint32_t p = 0; p < n_pieces; p++) {
        const uint64_t* pc = pieces + PIECE_WORDS * p;
        const uint64_t row = pc[0], sh = pc[4];
        const uint32_t m = (uint32_t)(sh & 0xFF), nt = (uint32_t)((sh >> 8) & 0xFF);
        if (m > (uint32_t)MAX_VARS || nt > (uint32_t)MAX_TERMS || pc[1] >= P || pc[5] != 0) return false;
        if (row % (1ULL << m) != 0 || row > n_rows || (1ULL << m) > n_rows - row) return false;
        if ((sh >> (16 + 16 * MAX_TERMS)) != 0) return false;
        for (uint32_t t = 0; t < nt; t++) {
            const uint32_t tlo = (uint32_t)((sh >> (16 + 16 * t)) & 0xFF);
            const uint32_t thi = (uint32_t)((sh >> (24 + 16 * t)) & 0xFF);
            if (tlo > thi || thi > m || pc[2 + t] > n_floor || (1ULL << (thi - tlo)) > n_floor - pc[2 + t]) return false;
        }
        for (uint32_t t = nt; t < (uint32_t)MAX_TERMS; t++) {
            if (pc[2 + t] != 0 || ((sh >> (16 + 16 * t)) & 0xFFFF) != 0) return false;
        }
        for (uint32_t q = 0; q < p; q++) {
            const uint64_t* qc = pieces + PIECE_WORDS * q;
            const uint64_t qm = 1ULL << (qc[4] & 0xFF);
            if (qc[0] < row + (1ULL << m) && row < qc[0] + qm) return false;
        }
    }
    return true;
}

// Every point word canonical (< p).
static bool check_points(const uint64_t* pts, uint32_t n_pts) {
    for (uint64_t i = 0; i < (uint64_t)PT_WORDS * n_pts; i++)
        if (pts[i] >= P) return false;
    return true;
}

// A buffer of `words` 8-byte words at `p`, ends exact in 128 bits.
struct Span {
    unsigned __int128 lo, hi;
};
static Span span(const void* p, uint64_t words) {
    const unsigned __int128 a = (unsigned __int128)(uintptr_t)p;
    return Span{a, a + (unsigned __int128)words * 8u};
}

// All spans pairwise apart (device and host share 1 virtual address space).
static bool spans_apart(const Span* s, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            if (s[i].lo < s[j].hi && s[j].lo < s[i].hi) return false;
    return true;
}

}  // namespace tv_olin

// ---------------------------------------------------------------------------
// C entry points (stream ordered; each returns after a sync on its stream)
// ---------------------------------------------------------------------------

// The values of `n_units` units over `d_src` into `h_out` (3 words each).
// `h_units` and `h_pts` are public host tables (3 words per unit, 72 per
// point); `d_units`, `d_pts`, `d_part`, `d_out` are device scratch of at least
// 3 n_units, 72 n_pts, 3 n_part and 3 n_units words. All 8 buffers lie apart.
// The partials and outputs are zeroed before return, also on a launch error.
extern "C" int zkml_tv_olin_eval(const uint64_t* d_src, uint64_t src_len, const uint64_t* h_units, uint32_t n_units,
                                 const uint64_t* h_pts, uint32_t n_pts, uint64_t* d_units, uint64_t* d_pts,
                                 uint64_t* d_part, uint64_t n_part, uint64_t* d_out, uint64_t* h_out, void* stream) {
    using namespace tv_olin;
    if (!d_src || !h_units || !h_pts || !d_units || !d_pts || !d_part || !d_out || !h_out) return OL_ERR_NULL;
    if (n_units == 0 || n_units > MAX_UNITS || n_pts == 0 || n_pts > MAX_PTS) return OL_ERR_SHAPE;
    if (src_len == 0 || src_len > MAX_STRIDE || n_part == 0 || n_part > MAX_STRIDE) return OL_ERR_SHAPE;
    const uint64_t nu3 = 3ULL * n_units, np72 = (uint64_t)PT_WORDS * n_pts;
    const Span sp[8] = {span(d_src, src_len), span(d_units, nu3), span(d_pts, np72), span(d_part, 3 * n_part),
                        span(d_out, nu3),     span(h_units, nu3), span(h_pts, np72), span(h_out, nu3)};
    if (!spans_apart(sp, 8)) return OL_ERR_SHAPE;
    if (!check_points(h_pts, n_pts)) return OL_ERR_SHAPE;
    const uint64_t nb_max = check_units(h_units, n_units, n_pts, src_len, n_part);
    if (nb_max == 0 || nb_max > 65535) return OL_ERR_SHAPE;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t ub = sizeof(uint64_t) * UNIT_WORDS * n_units, pb = sizeof(uint64_t) * PT_WORDS * n_pts;
    if (cudaMemcpyAsync(d_units, h_units, ub, cudaMemcpyHostToDevice, st) != cudaSuccess) return OL_ERR_COPY;
    if (cudaMemcpyAsync(d_pts, h_pts, pb, cudaMemcpyHostToDevice, st) != cudaSuccess) return OL_ERR_COPY;
    uint64_t used = 0;
    for (uint32_t u = 0; u < n_units; u++) used += 1ULL << (unit_m(h_units[UNIT_WORDS * u + 1]) - unit_lo(unit_m(h_units[UNIT_WORDS * u + 1])));
    olin_dot_k<<<dim3((unsigned)nb_max, n_units), TPB, 0, st>>>(d_src, d_units, d_pts, d_part);
    int rc = cudaGetLastError() == cudaSuccess ? 0 : OL_ERR_LAUNCH;
    if (rc == 0) {
        olin_sum_k<<<(n_units + TPB - 1) / TPB, TPB, 0, st>>>(d_part, d_units, n_units, d_out);
        rc = cudaGetLastError() == cudaSuccess ? 0 : OL_ERR_LAUNCH;
    }
    if (rc == 0 && cudaMemcpyAsync(h_out, d_out, sizeof(uint64_t) * 3 * n_units, cudaMemcpyDeviceToHost, st) != cudaSuccess)
        rc = OL_ERR_COPY;
    const bool z0 = cudaMemsetAsync(d_part, 0, sizeof(uint64_t) * 3 * used, st) == cudaSuccess;
    const bool z1 = cudaMemsetAsync(d_out, 0, sizeof(uint64_t) * 3 * n_units, st) == cudaSuccess;
    if (cudaStreamSynchronize(st) != cudaSuccess && rc == 0) rc = OL_ERR_LAUNCH;
    if (!(z0 && z1) && rc == 0) rc = OL_ERR_COPY;
    return rc;
}

// COL_EG of 1 column of `n_rows` rows at `d_dst` from the FLOOR blocks
// `d_floors` (`n_floor` cells) and `n_pieces` public piece rows (6 words each).
// All 4 buffers lie apart.
extern "C" int zkml_tv_olin_fill(uint64_t* d_dst, uint64_t n_rows, const uint64_t* d_floors, uint64_t n_floor,
                                 const uint64_t* h_pieces, uint32_t n_pieces, uint64_t* d_pieces, void* stream) {
    using namespace tv_olin;
    if (!d_dst || !d_floors || !h_pieces || !d_pieces) return OL_ERR_NULL;
    if (n_rows == 0 || n_rows > (1ULL << MAX_VARS) || n_pieces == 0 || n_pieces > MAX_PIECES) return OL_ERR_SHAPE;
    if (n_floor == 0 || n_floor > MAX_STRIDE) return OL_ERR_SHAPE;
    const uint64_t npw = (uint64_t)PIECE_WORDS * n_pieces;
    const Span sp[4] = {span(d_dst, n_rows), span(d_floors, n_floor), span(h_pieces, npw), span(d_pieces, npw)};
    if (!spans_apart(sp, 4)) return OL_ERR_SHAPE;
    if (!check_pieces(h_pieces, n_pieces, n_rows, n_floor)) return OL_ERR_SHAPE;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t bytes = sizeof(uint64_t) * PIECE_WORDS * n_pieces;
    if (cudaMemcpyAsync(d_pieces, h_pieces, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) return OL_ERR_COPY;
    const uint64_t nblk = (n_rows + TPB - 1) / TPB;
    olin_fill_k<<<(unsigned)(nblk < 4096 ? nblk : 4096), TPB, 0, st>>>(d_dst, n_rows, d_floors, d_pieces, n_pieces);
    if (cudaGetLastError() != cudaSuccess) return OL_ERR_LAUNCH;
    return cudaStreamSynchronize(st) == cudaSuccess ? 0 : OL_ERR_LAUNCH;
}

// ---------------------------------------------------------------------------
// Harness: KAT against a fold reference, negative controls, scrub, timing
// (-DTV_BWD_OTAIL_LIN_MAIN; excluded from the library build)
// ---------------------------------------------------------------------------

#ifdef TV_BWD_OTAIL_LIN_MAIN
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tv_olin;

int g_ok = 0, g_bad = 0;

void check(bool c, const char* what) {
    if (c) {
        g_ok++;
    } else {
        g_bad++;
        printf("CHECK FAIL %s\n", what);
    }
}

uint64_t sm_state = 0x5EED0B3C2ULL;
uint64_t splitmix() {
    uint64_t z = (sm_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
uint64_t rand_fe() {
    uint64_t x;
    do x = splitmix();
    while (x >= P);
    return x;
}

// The reference: fold the 2^m values bit 0 first, x -> (1 - r_i) v[2j] + r_i v[2j + 1].
E3 ref_mle(const std::vector<uint64_t>& src, uint64_t off, uint32_t m, const uint64_t* r) {
    std::vector<E3> v(1ULL << m);
    for (uint64_t x = 0; x < v.size(); x++) v[x] = e3(src[off + x], 0, 0);
    for (uint32_t i = 0; i < m; i++) {
        const E3 ri = ld3(r + 3 * i);
        const size_t h = v.size() / 2;
        for (size_t j = 0; j < h; j++) v[j] = e_add(v[2 * j], e_mul(ri, e_sub(v[2 * j + 1], v[2 * j])));
        v.resize(h);
    }
    return v[0];
}

struct Piece {
    uint64_t row, cst;
    uint32_t m;
    std::vector<std::array<uint64_t, 3>> terms;  // off, lo, hi
};

std::vector<uint64_t> pack(const std::vector<Piece>& ps) {
    std::vector<uint64_t> w;
    for (const auto& p : ps) {
        uint64_t sh = p.m | ((uint64_t)p.terms.size() << 8), off[2] = {0, 0};
        for (size_t t = 0; t < p.terms.size(); t++) {
            off[t] = p.terms[t][0];
            sh |= (p.terms[t][1] << (16 + 16 * t)) | (p.terms[t][2] << (24 + 16 * t));
        }
        w.insert(w.end(), {p.row, p.cst, off[0], off[1], sh, 0});
    }
    return w;
}

std::vector<uint64_t> ref_fill(const std::vector<Piece>& ps, uint64_t n_rows, const std::vector<uint64_t>& fl) {
    std::vector<uint64_t> out(n_rows, 0);
    for (const auto& p : ps)
        for (uint64_t xl = 0; xl < (1ULL << p.m); xl++) {
            uint64_t v = p.cst;
            for (const auto& t : p.terms) v = gl_add(v, fl[t[0] + ((xl >> t[1]) & ((1ULL << (t[2] - t[1])) - 1))]);
            out[p.row + xl] = v;
        }
    return out;
}

struct Dev {
    uint64_t *src = nullptr, *units = nullptr, *pts = nullptr, *part = nullptr, *out = nullptr;
    uint64_t *dst = nullptr, *floors = nullptr, *pieces = nullptr;
    uint64_t src_len = 0, n_part = 0, n_rows = 0, n_floor = 0;
};

bool cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) printf("CHECK FAIL cuda %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

uint64_t unit_w1(uint32_t m, uint32_t s0, uint32_t pt) { return m | (s0 << 8) | ((uint64_t)pt << 16); }

// Builds the units with consecutive partial bases.
std::vector<uint64_t> make_units(const std::vector<std::array<uint64_t, 4>>& spec) {
    std::vector<uint64_t> u;
    uint64_t base = 0;
    for (const auto& s : spec) {
        const uint32_t m = (uint32_t)s[1];
        u.insert(u.end(), {s[0], unit_w1(m, (uint32_t)s[2], (uint32_t)s[3]), base});
        base += 1ULL << (m - unit_lo(m));
    }
    return u;
}

int run_eval(Dev& d, const std::vector<uint64_t>& units, const std::vector<uint64_t>& pts, std::vector<uint64_t>& out) {
    const uint32_t nu = (uint32_t)(units.size() / 3);
    out.assign(3 * nu, 0xA5A5A5A5A5A5A5A5ULL);
    return zkml_tv_olin_eval(d.src, d.src_len, units.data(), nu, pts.data(), (uint32_t)(pts.size() / PT_WORDS), d.units,
                             d.pts, d.part, d.n_part, d.out, out.data(), nullptr);
}

int kat(bool small) {
    const uint32_t log_src = small ? 15 : 20, m_cap = small ? 14 : 20;
    Dev d;
    d.src_len = 1ULL << log_src;
    d.n_part = 1 << 16;
    d.n_rows = small ? (1u << 14) : (1u << 19);
    d.n_floor = 9 * 8192;
    std::vector<uint64_t> src(d.src_len);
    for (auto& x : src) x = rand_fe();
    std::vector<uint64_t> pts(3 * PT_WORDS);
    for (auto& x : pts) x = rand_fe();
    bool ok = cu(cudaMalloc(&d.src, 8 * d.src_len), "src") && cu(cudaMalloc(&d.units, 8 * 3 * 256), "units") &&
              cu(cudaMalloc(&d.pts, 8 * 3 * PT_WORDS), "pts") && cu(cudaMalloc(&d.part, 8 * 3 * d.n_part), "part") &&
              cu(cudaMalloc(&d.out, 8 * 3 * 256), "out") && cu(cudaMalloc(&d.dst, 8 * d.n_rows), "dst") &&
              cu(cudaMalloc(&d.floors, 8 * d.n_floor), "floors") && cu(cudaMalloc(&d.pieces, 8 * 6 * MAX_PIECES), "pieces");
    if (!ok) return 1;
    cu(cudaMemcpy(d.src, src.data(), 8 * d.src_len, cudaMemcpyHostToDevice), "h2d src");
    cu(cudaMemset(d.part, 0, 8 * 3 * d.n_part), "part0");
    cu(cudaMemset(d.out, 0, 8 * 3 * 256), "out0");

    // 1. eval KAT: every m from 0 to m_cap, offsets aligned and not, 3 points, s0 0 / 3 / 8.
    std::vector<std::array<uint64_t, 4>> spec;
    for (uint32_t m = 0; m <= m_cap; m++) {
        const uint64_t span = 1ULL << m;
        const uint64_t off = (m * 7919ULL * 64) % (d.src_len - span + 1);
        spec.push_back({off, m, (uint64_t)(m % 3 == 0 ? 0 : (m % 3 == 1 ? 3 : 4)), (uint64_t)(m % 3)});
        spec.push_back({(d.src_len - span) & ~(span - 1), m, 0, (uint64_t)((m + 1) % 3)});
    }
    const auto units = make_units(spec);
    std::vector<uint64_t> out;
    int rc = run_eval(d, units, pts, out);
    check(rc == 0, "eval rc");
    int n_eq = 0;
    for (size_t u = 0; u < spec.size(); u++) {
        const E3 want = ref_mle(src, spec[u][0], (uint32_t)spec[u][1], pts.data() + spec[u][3] * PT_WORDS + 3 * spec[u][2]);
        const bool eq = out[3 * u] == want.c0 && out[3 * u + 1] == want.c1 && out[3 * u + 2] == want.c2;
        if (!eq) printf("CHECK FAIL eval unit %zu m=%llu\n", u, (unsigned long long)spec[u][1]);
        n_eq += eq;
        check(eq, "eval == fold reference");
    }
    printf("TV_BWD_OTAIL_LIN_EVAL units=%zu equal=%d m_max=%u\n", spec.size(), n_eq, m_cap);

    // 2. determinism: the same batch twice is byte-equal.
    std::vector<uint64_t> out2;
    check(run_eval(d, units, pts, out2) == 0 && out2 == out, "eval deterministic");

    // 3. scrub: partials and outputs are 0 after the call.
    {
        std::vector<uint64_t> p(3 * 4096), o(3 * spec.size());
        cu(cudaMemcpy(p.data(), d.part, 8 * p.size(), cudaMemcpyDeviceToHost), "d2h part");
        cu(cudaMemcpy(o.data(), d.out, 8 * o.size(), cudaMemcpyDeviceToHost), "d2h out");
        bool z = true;
        for (auto x : p) z &= x == 0;
        for (auto x : o) z &= x == 0;
        check(z, "partials and outputs scrubbed");
    }

    // 4. negative controls: a changed cell and a changed point change the value.
    {
        const size_t u = spec.size() - 2;
        const uint64_t at = spec[u][0] + (1ULL << spec[u][1]) - 1;
        const uint64_t old = src[at], neu = gl_add(old, 1);
        cu(cudaMemcpy(d.src + at, &neu, 8, cudaMemcpyHostToDevice), "plant");
        std::vector<uint64_t> o3;
        check(run_eval(d, units, pts, o3) == 0, "eval rc after plant");
        check(o3[3 * u] != out[3 * u] || o3[3 * u + 1] != out[3 * u + 1] || o3[3 * u + 2] != out[3 * u + 2],
              "negative control: planted cell changes the unit");
        bool others = true;
        for (size_t v = 0; v < spec.size(); v++) {
            const bool covers = at >= spec[v][0] && at < spec[v][0] + (1ULL << spec[v][1]);
            if (!covers) others &= o3[3 * v] == out[3 * v] && o3[3 * v + 1] == out[3 * v + 1] && o3[3 * v + 2] == out[3 * v + 2];
        }
        check(others, "planted cell leaves the other units");
        cu(cudaMemcpy(d.src + at, &old, 8, cudaMemcpyHostToDevice), "unplant");
        auto pts2 = pts;
        std::swap(pts2[0], pts2[3]);
        std::vector<uint64_t> o4;
        check(run_eval(d, units, pts2, o4) == 0, "eval rc point swap");
        const size_t ux = 2 * (m_cap - m_cap % 3);
        check(spec[ux][2] == 0 && spec[ux][3] == 0 && spec[ux][1] >= 2, "swap control reads point 0 from coordinate 0");
        check(o4[3 * ux] != out[3 * ux] || o4[3 * ux + 1] != out[3 * ux + 1] || o4[3 * ux + 2] != out[3 * ux + 2],
              "negative control: swapped point changes the value");
    }

    // 5. refusals: a unit past the source, partials that overlap, a point out of range.
    {
        std::vector<uint64_t> o;
        auto bad = make_units({{d.src_len - 4, 3, 0, 0}});
        check(run_eval(d, bad, pts, o) == OL_ERR_SHAPE, "refuse unit past source");
        auto bad2 = make_units({{0, 12, 0, 0}, {0, 12, 0, 0}});
        bad2[5] = 0;
        check(run_eval(d, bad2, pts, o) == OL_ERR_SHAPE, "refuse overlapping partials");
        auto bad3 = make_units({{0, 4, 0, 7}});
        check(run_eval(d, bad3, pts, o) == OL_ERR_SHAPE, "refuse point out of range");
        auto bad4 = make_units({{0, 4, 22, 0}});
        check(run_eval(d, bad4, pts, o) == OL_ERR_SHAPE, "refuse coordinates past the point");
    }

    // 5b. refusals: overlapping buffers, strides past 2^40, points not canonical or too many.
    {
        auto u1 = make_units({{0, 4, 0, 0}});
        const uint32_t np = (uint32_t)(pts.size() / PT_WORDS);
        std::vector<uint64_t> o(3, 0);
        auto ev = [&](const uint64_t* s, uint64_t sl, const uint64_t* hu, const uint64_t* hp, uint32_t n_p, uint64_t* dp,
                      uint64_t npart, uint64_t* dout, uint64_t* hout) {
            return zkml_tv_olin_eval(s, sl, hu, 1, hp, n_p, d.units, d.pts, dp, npart, dout, hout, nullptr);
        };
        check(ev(d.src, d.src_len, u1.data(), pts.data(), np, d.part, d.n_part, d.out, o.data()) == 0, "accept the base call");
        check(ev(d.src, d.src_len, u1.data(), pts.data(), np, d.part, d.n_part, d.part + 3, o.data()) == OL_ERR_SHAPE,
              "refuse outputs inside the partials");
        check(ev(d.part, 1024, u1.data(), pts.data(), np, d.part, d.n_part, d.out, o.data()) == OL_ERR_SHAPE,
              "refuse a source over the partials");
        check(ev(d.src, d.src_len, u1.data(), pts.data(), np, d.part, d.n_part, d.out, u1.data()) == OL_ERR_SHAPE,
              "refuse host outputs over the host units");
        check(ev(d.src, d.src_len, u1.data(), pts.data(), np, d.part, d.n_part, d.out, pts.data() + 3) == OL_ERR_SHAPE,
              "refuse host outputs over the host points");
        check(ev(d.src, MAX_STRIDE + 1, u1.data(), pts.data(), np, d.part, d.n_part, d.out, o.data()) == OL_ERR_SHAPE,
              "refuse a source past 2^40 words");
        check(ev(d.src, d.src_len, u1.data(), pts.data(), np, d.part, MAX_STRIDE + 1, d.out, o.data()) == OL_ERR_SHAPE,
              "refuse partials past 2^40 words");
        check(ev(d.src, d.src_len, u1.data(), pts.data(), MAX_PTS + 1, d.part, d.n_part, d.out, o.data()) == OL_ERR_SHAPE,
              "refuse more than MAX_PTS points");
        auto pbad = pts;
        pbad[5] = P;
        check(ev(d.src, d.src_len, u1.data(), pbad.data(), np, d.part, d.n_part, d.out, o.data()) == OL_ERR_SHAPE,
              "refuse a point word >= p");
        std::vector<uint64_t> p(3 * 1024), q(3 * 256);
        cu(cudaMemcpy(p.data(), d.part, 8 * p.size(), cudaMemcpyDeviceToHost), "d2h part");
        cu(cudaMemcpy(q.data(), d.out, 8 * q.size(), cudaMemcpyDeviceToHost), "d2h out");
        bool z = true;
        for (auto x : p) z &= x == 0;
        for (auto x : q) z &= x == 0;
        check(z, "partials and outputs 0 after the refusals");
    }

    // 6. fill KAT: a chunk-18 piece table (16 kv pieces + 17 gains) and an MLP table.
    std::vector<uint64_t> fl(d.n_floor);
    for (auto& x : fl) x = rand_fe() % 200;
    cu(cudaMemcpy(d.floors, fl.data(), 8 * d.n_floor, cudaMemcpyHostToDevice), "h2d floors");
    std::vector<std::vector<Piece>> tables(2);
    const uint64_t c18 = P - 18;
    if (small) {
        for (uint64_t t = 0; t < 8; t++) tables[0].push_back({t << 10, c18, 10, {{6656 + 4 * t, 8, 10}, {4352, 0, 8}}});
        for (uint64_t v = 0; v < 17; v++) tables[0].push_back({(1ULL << 13) + 256 * v, c18, 8, {{3840 + (v & 1) * 256, 0, 8}, {5120, 0, 8}}});
        tables[1].push_back({0, c18, 13, {{0, 8, 13}, {4864, 0, 8}}});
        tables[1].push_back({1ULL << 13, c18, 13, {{8192 + 3584, 10, 13}, {8192 + 2048, 0, 10}}});
    } else {
        for (uint64_t t = 0; t < 16; t++) {
            const uint64_t l = t / 2, a = (t & 1) ? 6720 : 6656;
            tables[0].push_back({t << 14, c18, 14, {{8192 * l + a, 8, 14}, {8192 * l + 4352, 0, 8}}});
        }
        for (uint64_t v = 0; v < 17; v++) {
            const uint64_t l = v / 2, b = v == 16 ? 8 : l;
            const uint64_t a = v == 16 ? 4608 : ((v & 1) ? 4096 : 3840), c = v == 16 ? 4864 : ((v & 1) ? 5376 : 5120);
            tables[0].push_back({(1ULL << 18) + 256 * v, c18, 8, {{8192 * b + a, 0, 8}, {8192 * b + c, 0, 8}}});
        }
        tables[1].push_back({0, c18, 18, {{8192 * 3 + 0, 8, 18}, {8192 * 3 + 4864, 0, 8}}});
        tables[1].push_back({1ULL << 18, c18, 18, {{8192 * 3 + 3584, 10, 18}, {8192 * 3 + 2048, 0, 10}}});
    }
    int fill_rows_ok = 0;
    for (size_t ti = 0; ti < tables.size(); ti++) {
        const auto w = pack(tables[ti]);
        std::vector<uint64_t> poison(d.n_rows, 0xDEADBEEFDEADBEEFULL), got(d.n_rows);
        cu(cudaMemcpy(d.dst, poison.data(), 8 * d.n_rows, cudaMemcpyHostToDevice), "poison dst");
        rc = zkml_tv_olin_fill(d.dst, d.n_rows, d.floors, d.n_floor, w.data(), (uint32_t)tables[ti].size(), d.pieces, nullptr);
        check(rc == 0, "fill rc");
        cu(cudaMemcpy(got.data(), d.dst, 8 * d.n_rows, cudaMemcpyDeviceToHost), "d2h dst");
        const auto want = ref_fill(tables[ti], d.n_rows, fl);
        size_t same = 0;
        for (uint64_t x = 0; x < d.n_rows; x++) same += got[x] == want[x];
        fill_rows_ok += (int)same;
        check(same == d.n_rows, "fill == reference on every row (padding 0)");
        // The fill and the eval agree: COL_EG(r) == a(r_hi) + b(r_lo) + cst for piece 0.
        const auto& p0 = tables[ti][0];
        const auto pu = make_units({{p0.row, p0.m, 0, 0}});
        std::vector<uint64_t> o;
        uint64_t* keep = d.src;
        d.src = d.dst;
        const uint64_t keep_len = d.src_len;
        d.src_len = d.n_rows;
        check(run_eval(d, pu, pts, o) == 0, "eval of the filled column");
        d.src = keep;
        d.src_len = keep_len;
        E3 rhs = e3(p0.cst, 0, 0);
        for (const auto& t : p0.terms) {
            const E3 a = ref_mle(fl, t[0], (uint32_t)(t[2] - t[1]), pts.data() + 3 * t[1]);
            rhs = e_add(rhs, a);
        }
        check(o[0] == rhs.c0 && o[1] == rhs.c1 && o[2] == rhs.c2, "MLE identity COL_EG~ == a~ + b~ + cst");
    }
    printf("TV_BWD_OTAIL_LIN_FILL tables=%zu rows_equal=%d\n", tables.size(), fill_rows_ok);

    // 7. fill negative control and refusals.
    {
        const auto w = pack(tables[0]);
        const uint64_t at = tables[0][0].terms[0][0] + 1, old = fl[at], neu = gl_add(old, 1);
        cu(cudaMemcpy(d.floors + at, &neu, 8, cudaMemcpyHostToDevice), "plant floor");
        check(zkml_tv_olin_fill(d.dst, d.n_rows, d.floors, d.n_floor, w.data(), (uint32_t)tables[0].size(), d.pieces, nullptr) == 0,
              "fill rc after plant");
        std::vector<uint64_t> got(d.n_rows);
        cu(cudaMemcpy(got.data(), d.dst, 8 * d.n_rows, cudaMemcpyDeviceToHost), "d2h planted");
        const auto want = ref_fill(tables[0], d.n_rows, fl);
        size_t diff = 0;
        for (uint64_t x = 0; x < d.n_rows; x++) diff += got[x] != want[x];
        const uint64_t lo = tables[0][0].terms[0][1];
        check(diff == (1ULL << lo), "negative control: planted floor changes exactly 2^lo rows");
        cu(cudaMemcpy(d.floors + at, &old, 8, cudaMemcpyHostToDevice), "unplant floor");
        auto bad = tables[0];
        bad[1].row = bad[0].row;
        const auto wb = pack(bad);
        check(zkml_tv_olin_fill(d.dst, d.n_rows, d.floors, d.n_floor, wb.data(), (uint32_t)bad.size(), d.pieces, nullptr) == OL_ERR_SHAPE,
              "refuse overlapping pieces");
        auto bad2 = tables[1];
        bad2[0].terms[0][0] = d.n_floor - 4;
        const auto wb2 = pack(bad2);
        check(zkml_tv_olin_fill(d.dst, d.n_rows, d.floors, d.n_floor, wb2.data(), (uint32_t)bad2.size(), d.pieces, nullptr) == OL_ERR_SHAPE,
              "refuse a term past the floors");
        auto wb3 = pack(tables[1]);
        wb3[4] |= 1ULL << 50;
        check(zkml_tv_olin_fill(d.dst, d.n_rows, d.floors, d.n_floor, wb3.data(), (uint32_t)tables[1].size(), d.pieces, nullptr) == OL_ERR_SHAPE,
              "refuse a piece word with bit 50 set");
        const std::vector<Piece> one = {{0, c18, 4, {{0, 0, 4}}}};
        const auto w1 = pack(one);
        auto fl1 = [&](uint64_t* dst, const uint64_t* f, uint64_t nf, uint64_t* dpc) {
            return zkml_tv_olin_fill(dst, 16, f, nf, w1.data(), 1, dpc, nullptr);
        };
        check(fl1(d.dst, d.floors, d.n_floor, d.pieces) == 0, "accept the base fill");
        check(fl1(d.floors + 8, d.floors, d.n_floor, d.pieces) == OL_ERR_SHAPE, "refuse a column over the floors");
        check(fl1(d.dst, d.floors, d.n_floor, d.dst + 4) == OL_ERR_SHAPE, "refuse a piece table over the column");
        check(fl1(d.dst, d.floors, MAX_STRIDE + 1, d.pieces) == OL_ERR_SHAPE, "refuse floors past 2^40 words");
    }
    cudaFree(d.src);
    cudaFree(d.units);
    cudaFree(d.pts);
    cudaFree(d.part);
    cudaFree(d.out);
    cudaFree(d.dst);
    cudaFree(d.floors);
    cudaFree(d.pieces);
    check(cudaDeviceSynchronize() == cudaSuccess, "device clean");
    if (g_bad == 0) {
        printf("TV_BWD_OTAIL_LIN_KAT PASS checks_ok=%d checks_bad=0 mode=%s\n", g_ok, small ? "san" : "kat");
        return 0;
    }
    printf("TV_BWD_OTAIL_LIN_KAT FAIL checks_ok=%d checks_bad=%d\n", g_ok, g_bad);
    return 1;
}

// 92 units of the tv_opt19 shape (35 of 2^19, 57 small) on 1 source.
int bench(int reps) {
    Dev d;
    d.src_len = 1ULL << 22;
    d.n_part = 1 << 16;
    std::vector<uint64_t> src(d.src_len);
    for (auto& x : src) x = rand_fe();
    std::vector<uint64_t> pts(3 * PT_WORDS);
    for (auto& x : pts) x = rand_fe();
    cu(cudaMalloc(&d.src, 8 * d.src_len), "src");
    cu(cudaMalloc(&d.units, 8 * 3 * 256), "units");
    cu(cudaMalloc(&d.pts, 8 * 3 * PT_WORDS), "pts");
    cu(cudaMalloc(&d.part, 8 * 3 * d.n_part), "part");
    cu(cudaMalloc(&d.out, 8 * 3 * 256), "out");
    cu(cudaMemcpy(d.src, src.data(), 8 * d.src_len, cudaMemcpyHostToDevice), "h2d");
    std::vector<std::array<uint64_t, 4>> spec;
    for (int i = 0; i < 35; i++) spec.push_back({(uint64_t)(i % 7) << 19, 19, 0, 0});
    for (int i = 0; i < 57; i++) spec.push_back({(uint64_t)i << 13, (uint64_t)(8 + i % 6), 0, 1});
    const auto units = make_units(spec);
    std::vector<uint64_t> out;
    run_eval(d, units, pts, out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) run_eval(d, units, pts, out);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    printf("TV_BWD_OTAIL_LIN_BENCH units=%zu ms_per_batch=%.3f reps=%d\n", spec.size(), ms, reps);
    cudaFree(d.src);
    cudaFree(d.units);
    cudaFree(d.pts);
    cudaFree(d.part);
    cudaFree(d.out);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "kat";
    if (mode == "kat") return kat(false);
    if (mode == "san") return kat(true);
    if (mode == "bench") return bench(argc > 2 ? atoi(argv[2]) : 20);
    printf("usage: %s kat | san | bench [reps]\n", argv[0]);
    return 2;
}
#endif  // TV_BWD_OTAIL_LIN_MAIN
