// Streamed batched fraction tree (LogUp-GKR) prover in GF(p^3), standalone.
// Contract: FT_HARNESS_IFACE.txt (spec v1.3.1 1.5.3). Memory layout:
//   level 0 (leaves) is virtual: each read recomputes (p, q) from the column
//     and the tree's challenges;
//   levels >= LS are stored (built from virtual leaves, 2^LS per thread);
//   levels < LS are streamed: GKR rounds 0 .. s of their layer re-read the
//     leaves (s = LS - 1 - L); round s also writes the folded table, the size
//     of level LS - 1 (= the build-end peak), as 2 halves (even, odd y'');
//     round s + 1 folds the halves in place; later rounds fold on read
//     into the other buffer of a ping-pong pair kept until the layer ends.
//   A stored level is freed once its layer is done, so the peak is 48 B x
//     2^(n - LS + 1) per tree: at the build end and at the streamed write.
// LS is a runtime parameter: env FT_LS in [FT_LS_MIN, FT_LS_MAX], default 4.
// Rounds use the eq split (Gruen): s_i(X) = c_i eq(z_i, X) h_i(X), h_i of
// degree 2; eq(z_>i, .) = eqA[lo] eqB[hi] (2 small tables). The device sums
// h(0) and h(2); h(1) follows from the claim (s(0) + s(1) = claim), except
// when z_i = 0 (or FT_FORCE_H1 / FT_SELFCHECK): then a 2nd pass sums h(1).
// Build: nvcc -O3 -arch=sm_90 [-DFASR_E3_PTX] [-DFT_ACC_S] -I<skill>/include
//   ft_gpu.cu -o ft_gpu;   run: [FT_LS=3] ./ft_gpu prove '<config>' > log 2> mem
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include "ext3.cuh"
#include "blake3.cuh"
using namespace fasr;

// ---- Local sm_90 branchless PTX Goldilocks & GF(p^3) primitives ----
// Zero ISETP, zero SEL, canonical < GL_P in and out; host delegates to fasr::.
static FASR_HD uint64_t ft_gl_add(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t r0, r1;
  asm("{\n\t"
      ".reg .u32 nb0, nb1, brw;\n\t"
      "sub.cc.u32  nb0, 1, %4;\n\t"
      "subc.u32    nb1, 0xffffffff, %5;\n\t"
      "sub.cc.u32  %0, %2, nb0;\n\t"
      "subc.cc.u32 %1, %3, nb1;\n\t"
      "subc.u32    brw, 0, 0;\n\t"
      "sub.cc.u32  %0, %0, brw;\n\t"
      "subc.u32    %1, %1, 0;\n\t"
      "}\n\t"
      : "=&r"(r0), "=&r"(r1)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_add(a, b);
#endif
}

static FASR_HD uint64_t ft_gl_sub(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t r0, r1;
  asm("{\n\t"
      ".reg .u32 brw;\n\t"
      "sub.cc.u32  %0, %2, %4;\n\t"
      "subc.cc.u32 %1, %3, %5;\n\t"
      "subc.u32    brw, 0, 0;\n\t"
      "sub.cc.u32  %0, %0, brw;\n\t"
      "subc.u32    %1, %1, 0;\n\t"
      "}\n\t"
      : "=&r"(r0), "=&r"(r1)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_sub(a, b);
#endif
}

static FASR_HD uint64_t ft_gl_neg(uint64_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  return ft_gl_sub(0ULL, a);
#else
  return fasr::gl_neg(a);
#endif
}

static FASR_HD uint64_t ft_gl_reduce_words(uint32_t lo0, uint32_t lo1, uint32_t hi0, uint32_t hi1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t r0, r1;
  asm("{\n\t"
      ".reg .u32 brw, np0, np1;\n\t"
      "sub.cc.u32   %0, %2, %5;\n\t"
      "subc.cc.u32  %1, %3, 0;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "add.cc.u32   np0, %4, 1;\n\t"
      "madc.lo.u32  np1, %4, 0xffffffff, 0xffffffff;\n\t"
      "sub.cc.u32   %0, %0, np0;\n\t"
      "subc.cc.u32  %1, %1, np1;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "}\n\t"
      : "=&r"(r0), "=&r"(r1)
      : "r"(lo0), "r"(lo1), "r"(hi0), "r"(hi1));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::gl_reduce(((uint64_t)hi1 << 32) | hi0, ((uint64_t)lo1 << 32) | lo0);
#endif
}

static FASR_HD uint64_t ft_gl_mul(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t lo0, lo1, hi0, hi1;
  asm("mul.lo.u32     %0, %4, %6;\n\t"
      "mul.hi.u32     %1, %4, %6;\n\t"
      "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
      "madc.hi.u32    %2, %4, %7, 0;\n\t"
      "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
      "addc.u32       %3, 0, 0;\n\t"
      "mad.lo.cc.u32  %2, %5, %7, %2;\n\t"
      "madc.hi.u32    %3, %5, %7, %3;\n\t"
      : "=&r"(lo0), "=&r"(lo1), "=&r"(hi0), "=&r"(hi1)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  return ft_gl_reduce_words(lo0, lo1, hi0, hi1);
#else
  return fasr::gl_mul(a, b);
#endif
}

// Branchless canonical u192 reduce for x.w2 <= 2^32 - 2 (zero ISETP/SEL/IMUL).
static FASR_HD uint64_t ft_u192_reduce_lt32(u192 x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t w0_lo = (uint32_t)x.w0, w0_hi = (uint32_t)(x.w0 >> 32);
  const uint32_t hl = (uint32_t)x.w1, hh = (uint32_t)(x.w1 >> 32);
  const uint32_t w2_lo = (uint32_t)x.w2;
  uint32_t r0, r1;
  asm("{\n\t"
      ".reg .u32 brw, np0, np1;\n\t"
      "sub.cc.u32   %0, %2, %4;\n\t"
      "subc.cc.u32  %1, %3, %5;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "add.cc.u32   np0, %6, 1;\n\t"
      "madc.lo.u32  np1, %6, 0xffffffff, 0xffffffff;\n\t"
      "sub.cc.u32   %0, %0, np0;\n\t"
      "subc.cc.u32  %1, %1, np1;\n\t"
      "subc.u32     brw, 0, 0;\n\t"
      "sub.cc.u32   %0, %0, brw;\n\t"
      "subc.u32     %1, %1, 0;\n\t"
      "}\n\t"
      : "=&r"(r0), "=&r"(r1)
      : "r"(w0_lo), "r"(w0_hi), "r"(hh), "r"(w2_lo), "r"(hl));
  return ((uint64_t)r1 << 32) | r0;
#else
  return fasr::u192_reduce_lt32(x);
#endif
}

static FASR_HD ext3 ft_e3_add(ext3 a, ext3 b) {
  return ext3{ft_gl_add(a.c0, b.c0), ft_gl_add(a.c1, b.c1), ft_gl_add(a.c2, b.c2)};
}
static FASR_HD ext3 ft_e3_sub(ext3 a, ext3 b) {
  return ext3{ft_gl_sub(a.c0, b.c0), ft_gl_sub(a.c1, b.c1), ft_gl_sub(a.c2, b.c2)};
}
static FASR_HD ext3 ft_e3_neg(ext3 a) {
  return ext3{ft_gl_neg(a.c0), ft_gl_neg(a.c1), ft_gl_neg(a.c2)};
}
static FASR_HD ext3 ft_e3_scale(ext3 a, uint64_t m) {
  return ext3{ft_gl_mul(a.c0, m), ft_gl_mul(a.c1, m), ft_gl_mul(a.c2, m)};
}
static FASR_HD ext3 ft_e3_mul(ext3 a, ext3 b) {
  u192 b0 = u192_prod(a.c1, b.c2);
  u192_add_prod(b0, a.c2, b.c1);
  u192 c0 = u192_mul7(b0);
  u192_add_prod(c0, a.c0, b.c0);
  u192 c1 = u192_mul7(u192_prod(a.c2, b.c2));
  u192_add_prod(c1, a.c0, b.c1);
  u192_add_prod(c1, a.c1, b.c0);
  u192 c2 = u192_prod(a.c0, b.c2);
  u192_add_prod(c2, a.c1, b.c1);
  u192_add_prod(c2, a.c2, b.c0);
  return ext3{ft_u192_reduce_lt32(c0), ft_u192_reduce_lt32(c1), ft_u192_reduce_lt32(c2)};
}

struct ft_u160 {
  uint64_t w0, w1;
  uint32_t w2;
};

static __device__ __forceinline__ ft_u160 ft_u160_zero() { return ft_u160{0ull, 0ull, 0u}; }

static __device__ __forceinline__ void ft_u160_add_prod(ft_u160& s, uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
  uint32_t p0, p1, p2, p3;
  asm("mul.lo.u32     %0, %4, %6;\n\t"
      "mul.hi.u32     %1, %4, %6;\n\t"
      "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
      "madc.hi.u32    %2, %4, %7, 0;\n\t"
      "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
      "addc.u32       %3, 0, 0;\n\t"
      "mad.lo.cc.u32  %2, %5, %7, %2;\n\t"
      "madc.hi.u32    %3, %5, %7, %3;\n\t"
      : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  uint32_t s0 = (uint32_t)s.w0, s1 = (uint32_t)(s.w0 >> 32);
  uint32_t s2 = (uint32_t)s.w1, s3 = (uint32_t)(s.w1 >> 32);
  uint32_t s4 = s.w2;
  asm("add.cc.u32   %0, %0, %5;\n\t"
      "addc.cc.u32  %1, %1, %6;\n\t"
      "addc.cc.u32  %2, %2, %7;\n\t"
      "addc.cc.u32  %3, %3, %8;\n\t"
      "addc.u32     %4, %4, 0;\n\t"
      : "+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(s4)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3));
  s.w0 = ((uint64_t)s1 << 32) | s0;
  s.w1 = ((uint64_t)s3 << 32) | s2;
  s.w2 = s4;
#else
  u192 t{s.w0, s.w1, (uint64_t)s.w2};
  u192_add_prod(t, a, b);
  s.w0 = t.w0; s.w1 = t.w1; s.w2 = (uint32_t)t.w2;
#endif
}

static __device__ __forceinline__ void ft_lz160_add(ft_u160 a[3], ext3 w, uint64_t v) {
  ft_u160_add_prod(a[0], w.c0, v);
  ft_u160_add_prod(a[1], w.c1, v);
  ft_u160_add_prod(a[2], w.c2, v);
}

static __device__ __forceinline__ uint64_t ft_u160_reduce(ft_u160 x) {
  return ft_u192_reduce_lt32(u192{x.w0, x.w1, (uint64_t)x.w2});
}

static __device__ __forceinline__ ulonglong2 ft_ld_nc_v2_u64(const ulonglong2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ulonglong2 v;
  asm("ld.global.nc.L1::no_allocate.v2.u64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

#define gl_add ft_gl_add
#define gl_sub ft_gl_sub
#define gl_neg ft_gl_neg
#define gl_mul ft_gl_mul
#define u192_reduce_lt32 ft_u192_reduce_lt32
#define e3_add ft_e3_add
#define e3_sub ft_e3_sub
#define e3_neg ft_e3_neg
#define e3_scale ft_e3_scale
#define e3_mul ft_e3_mul

#define FT_LS_MIN 2
#define FT_LS_MAX 5
#define FT_LS_DEFAULT 4
static int g_ls = FT_LS_DEFAULT;
#define FT_MAXT 1024  // trees per batch; descriptors live in device arrays
#define FT_TPB 128
#define FT_MM (FT_LS_MAX + 2)  // eq tables of r_q[m..] for m < FT_MM

// The engine build (FT_NO_MAIN) throws, so its caller scrubs and frees.
#ifdef FT_NO_MAIN
struct FtDie {
  int rc;
};
#define FT_DIE(rc_) throw FtDie{rc_}
#else
#define FT_DIE(rc_) exit(rc_)
#endif

#define CK(x)                                                                      \
  do {                                                                             \
    cudaError_t e_ = (x);                                                          \
    if (e_ != cudaSuccess) {                                                       \
      fprintf(stderr, "CUDA_ERROR %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
              __LINE__);                                                           \
      FT_DIE(5);                                                                   \
    }                                                                              \
  } while (0)

// ---- accumulator choice (schoolbook or Karatsuba lazy sums) ----------------
#ifdef FT_ACC_S
typedef e3acc_s Acc;
FASR_HD Acc acc_zero() { return e3acc_s_zero(); }
FASR_HD void acc_add(Acc& s, ext3 a, ext3 b) { e3acc_s_add_prod(s, a, b); }
// 3 reduces, not 5: n <= 30 with <= 1024 terms/thread => c0.w2 <= 15359 <= 2^32 - 2.
FASR_HD ext3 acc_red(const Acc& s) {
  u192 c0 = s.a0, c1 = s.a1;
  u192_add(c0, u192_mul7(s.b0));
  u192_add(c1, u192_mul7(s.b1));
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(s.a2)};
}
#else
typedef e3acc Acc;
FASR_HD Acc acc_zero() { return e3acc_zero(); }
FASR_HD void acc_add(Acc& s, ext3 a, ext3 b) { e3acc_add_prod(s, a, b); }
FASR_HD ext3 acc_red(const Acc& s) { return e3acc_reduce_lt32(s); }
#endif

struct Node {
  ext3 p, q;
};

// Exact fraction sum: (pa qb + pb qa, qa qb); no normalization.
FASR_HD Node merge(const Node& a, const Node& b) {
  Acc s = acc_zero();
  acc_add(s, a.p, b.q);
  acc_add(s, b.p, a.q);
  return Node{acc_red(s), e3_mul(a.q, b.q)};
}

FASR_HD ext3 lin(ext3 a, ext3 b, ext3 r) { return e3_add(a, e3_mul(r, e3_sub(b, a))); }
FASR_HD Node fold(const Node& a, const Node& b, ext3 r) {
  return Node{lin(a.p, b.p, r), lin(a.q, b.q, r)};
}
// Value at X = 2 of the line through (0, u) and (1, v).
FASR_HD ext3 at2(ext3 u, ext3 v) { return e3_sub(e3_add(v, v), u); }

// R range witness, W LS witness, M identity table (harness), Y LS table,
// T tagged range table (spec 1.5.5). q = c - v (c per tree, v base) holds for
// R, W, M, Y only: the T leaf has q = gamma - val - tag mu, so T trees take
// the generic merge path (leaf, merge, weighted folds), never a base form.
enum { K_R = 0, K_W = 1, K_M = 2, K_Y = 3, K_T = 4 };
#define FT_TWMAX 32  // widths of a T tree

struct TreeDev {
  int kind, nq;
  ext3 c;  // R: gamma - b mu; W, M, Y: gamma
  // R, W: q(x) = c - leaf_v(x) with v canonical; base forms read v only so.
  ext3 c2x, csq;  // 2 c, c^2
  ext3 k2[8];     // R level-2 constants (pair2r)
  const uint64_t* col;
  const ext3* ycol;
  const ext3* eqlo[4];
  const ext3* eqhi[4];  // beta_q folded in
  const ext3* elo[4];   // W: lo tables of r_q[m..] for every m, concatenated
  const ext3* ehi[4];   // W: hi tables for m > lobits (else eqhi)
  const ext3* wfix;     // W: c^3, -c^2, then 16 per point (pair2w, pair)
  int rt, nw;                  // T: RT = n - 1, number of widths
  int wb[FT_TWMAX];            // T: widths, descending
  uint64_t woff[FT_TWMAX];     // T: offset of width wb[i] in region 1
  ext3 ct[FT_TWMAX + 1];       // T: gamma - RT mu, then gamma - wb[i] mu
};

// Per-tree arrays (T entries each) in device memory; the pointers are constant.
__constant__ const TreeDev* c_tree;
__constant__ const ext3* c_eta;
__constant__ Node* const* c_src;
__constant__ Node* const* c_src2;  // odd-y'' half of a split table
__constant__ Node* const* c_dst;
__constant__ Node* const* c_dst2;
__constant__ int c_lobits;
__constant__ int c_elb[FT_MM], c_eoff[FT_MM], c_hoff[FT_MM];
// Layer-0 round-0 constants per tree (host, per layer): G = kA - kS S + eta' Pi
// (+ kP P - eta X for M, W, Y); see g0 below.
__constant__ const ext3 *c_kA, *c_kS, *c_kP;
// Layer-1 round-0 constants per R tree: K0, K_sigma, K_mu, K_pi, K_chi (g1).
__constant__ const ext3* c_g1;
// W leaf-layer constants per (tree, point), FT_WRS each (host, per round):
// round 0: X = 0, 1, 2 triples (eta c (al + be), -eta al, -eta be); round
// i >= 1: kappa(k) for the 4 children k = b + 2c. Level-1 layer, round
// i >= 1: gamma(k) (4), c eps, then per yl: w[yl] na, w[yl] nb (cut W-D).
#define FT_WRS 24
static_assert(5 + 2 * (1 << (FT_LS_MAX - 2)) <= FT_WRS, "W-D slots exceed FT_WRS");
__constant__ const ext3* c_wr;

// beta_q eq(r_q[m..n-1], u) for u < 2^(n-m), from the level-m split tables.
__device__ __forceinline__ ext3 eqm(const TreeDev& d, int q, int m, uint64_t u) {
  const int lb = c_elb[m];
  const ext3 lo = d.elo[q][c_eoff[m] + (u & ((1ull << lb) - 1))];
  const ext3 hi = m <= c_lobits ? d.eqhi[q][u >> lb] : d.ehi[q][c_hoff[m] + u];
  return e3_mul(lo, hi);
}

// ---- virtual leaves ---------------------------------------------------------
template <int K>
__device__ __forceinline__ Node leaf(const TreeDev& d, uint64_t x) {
  if constexpr (K == K_R || K == K_W) {
    __trap();  // R and W have base forms only (leaf_v); no path reads leaf()
    return Node{};
  } else if constexpr (K == K_M) {
    return Node{e3_from_base(d.col[x]), ext3{gl_sub(d.c.c0, x), d.c.c1, d.c.c2}};
  } else if constexpr (K == K_Y) {
    return Node{d.ycol[x], ext3{gl_sub(d.c.c0, x), d.c.c1, d.c.c2}};
  } else {
    static_assert(K == K_T, "unknown leaf kind");
    // Entry x: region 0 (x < 2^RT) is (x, RT); region 1 holds 1 block per
    // width b at woff (val = offset in the block, tag b), else (0, RT).
    uint64_t val = 0;
    int ti = 0;
    if (x < (1ull << d.rt)) {
      val = x;
    } else {
      const uint64_t r = x - (1ull << d.rt);
      for (int k = 0; k < d.nw; k++)
        if (r - d.woff[k] < (1ull << d.wb[k])) {
          val = r - d.woff[k];
          ti = k + 1;
          break;
        }
    }
    const ext3 c = d.ct[ti];
    return Node{e3_from_base(d.col[x]), ext3{gl_sub(c.c0, val), c.c1, c.c2}};
  }
}

// a += k v coordinate-wise, lazily (k canonical, v < 2^64).
FASR_HD void lz_add(u192 a[3], ext3 k, uint64_t v) {
  u192_add_prod(a[0], k.c0, v);
  u192_add_prod(a[1], k.c1, v);
  u192_add_prod(a[2], k.c2, v);
}

// Base value v of q(x) = c - v: the column for R and W, x for M and Y.
template <int K>
__device__ __forceinline__ uint64_t leaf_v(const TreeDev& d, uint64_t x) {
  static_assert(K != K_T, "T leaves have no base form q = c - v");
  return (K == K_R || K == K_W) ? d.col[x] : x;
}

// Vectorized pair/quad base-column loads (d.col is cudaMalloc-aligned, even index).
template <int K>
__device__ __forceinline__ void leaf_v2(const TreeDev& d, uint64_t x2, uint64_t& v0, uint64_t& v1) {
  static_assert(K != K_T, "T leaves have no base form q = c - v");
  if constexpr (K == K_R || K == K_W) {
    ulonglong2 p = *reinterpret_cast<const ulonglong2*>(d.col + x2);
    v0 = p.x; v1 = p.y;
  } else {
    v0 = x2; v1 = x2 + 1;
  }
}
template <int K>
__device__ __forceinline__ void leaf_v4(const TreeDev& d, uint64_t x4, uint64_t& v0, uint64_t& v1,
                                        uint64_t& v2, uint64_t& v3) {
  static_assert(K != K_T, "T leaves have no base form q = c - v");
  if constexpr (K == K_R || K == K_W) {
    const ulonglong2* p = reinterpret_cast<const ulonglong2*>(d.col + x4);
    ulonglong2 a = p[0], b = p[1];
    v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
  } else {
    v0 = x4; v1 = x4 + 1; v2 = x4 + 2; v3 = x4 + 3;
  }
}

// Level-1 node u = merge(leaf 2u, leaf 2u+1) with base-field products, as
// q = c - v with v in the base field: Q = c^2 - (va + vb) c + va vb and
// P = (pa + pb) c - (vb pa + va pb); R (p = 1): P = 2c - (va + vb).
template <int K>
__device__ __forceinline__ Node pair(const TreeDev& d, uint64_t u) {
  if constexpr (K == K_T) {
    return merge(leaf<K>(d, 2 * u), leaf<K>(d, 2 * u + 1));
  } else {
    const uint64_t xa = 2 * u, xb = xa + 1;
    uint64_t va, vb;
    leaf_v2<K>(d, xa, va, vb);
    const uint64_t s = gl_add(va, vb), m = gl_mul(va, vb);
    Node o;
    o.q = ext3{gl_add(gl_sub(d.csq.c0, gl_mul(d.c.c0, s)), m), gl_sub(d.csq.c1, gl_mul(d.c.c1, s)),
               gl_sub(d.csq.c2, gl_mul(d.c.c2, s))};
    if constexpr (K == K_R) {
      o.p = ext3{gl_sub(d.c2x.c0, s), d.c2x.c1, d.c2x.c2};
    } else if constexpr (K == K_M) {
      ulonglong2 mp = *reinterpret_cast<const ulonglong2*>(d.col + xa);
      const uint64_t ma = mp.x, mb = mp.y, ms = gl_add(ma, mb);
      const uint64_t cr = gl_add(gl_mul(ma, vb), gl_mul(mb, va));
      o.p = ext3{gl_sub(gl_mul(d.c.c0, ms), cr), gl_mul(d.c.c1, ms), gl_mul(d.c.c2, ms)};
    } else if constexpr (K == K_W) {
      // pa = sum_q (1 - r_q0) E_q, pb = sum_q r_q0 E_q with E_q = eqm(q, 1, u):
      // P = sum_q E_q (c - (1 - r_q0) vb - r_q0 va).
      ext3 sp = e3_zero();
      for (int q = 0; q < d.nq; q++) {
        const ext3* C = d.wfix + 2 + 16 * q;
        u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
        lz_add(z, C[12], vb);
        lz_add(z, C[13], va);
        const ext3 term = e3_mul(
            eqm(d, q, 1, u),
            e3_add(d.c, ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])}));
        sp = e3_add(sp, term);
      }
      o.p = sp;
    } else {
      const ext3 pa = leaf<K>(d, xa).p, pb = leaf<K>(d, xb).p;
      const ext3 cp = e3_mul(e3_add(pa, pb), d.c);
      u192 x0 = u192_prod(pa.c0, vb), x1 = u192_prod(pa.c1, vb), x2 = u192_prod(pa.c2, vb);
      u192_add_prod(x0, pb.c0, va);
      u192_add_prod(x1, pb.c1, va);
      u192_add_prod(x2, pb.c2, va);
      o.p = e3_sub(cp, ext3{u192_reduce_lt32(x0), u192_reduce_lt32(x1), u192_reduce_lt32(x2)});
    }
    return o;
  }
}

// Shared runtime-kind level-1 node for mixed batches (KF = -1); avoids 5x code bloat.
__device__ __forceinline__ Node pair_dyn(const TreeDev& d, int kind, uint64_t u) {
  if (kind == K_T) return merge(leaf<K_T>(d, 2 * u), leaf<K_T>(d, 2 * u + 1));
  const uint64_t xa = 2 * u, xb = xa + 1;
  const bool col_v = (kind == K_R || kind == K_W);
  const uint64_t va = col_v ? d.col[xa] : xa, vb = col_v ? d.col[xb] : xb;
  const uint64_t s = gl_add(va, vb), m = gl_mul(va, vb);
  Node o;
  o.q = ext3{gl_add(gl_sub(d.csq.c0, gl_mul(d.c.c0, s)), m), gl_sub(d.csq.c1, gl_mul(d.c.c1, s)),
             gl_sub(d.csq.c2, gl_mul(d.c.c2, s))};
  if (kind == K_R) {
    o.p = ext3{gl_sub(d.c2x.c0, s), d.c2x.c1, d.c2x.c2};
  } else if (kind == K_M) {
    const uint64_t ma = d.col[xa], mb = d.col[xb], ms = gl_add(ma, mb);
    const uint64_t cr = gl_add(gl_mul(ma, vb), gl_mul(mb, va));
    o.p = ext3{gl_sub(gl_mul(d.c.c0, ms), cr), gl_mul(d.c.c1, ms), gl_mul(d.c.c2, ms)};
  } else if (kind == K_W) {
    ext3 sp = e3_zero();
    for (int q = 0; q < d.nq; q++) {
      const ext3* C = d.wfix + 2 + 16 * q;
      u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
      lz_add(z, C[12], vb);
      lz_add(z, C[13], va);
      const ext3 term = e3_mul(
          eqm(d, q, 1, u),
          e3_add(d.c, ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])}));
      sp = e3_add(sp, term);
    }
    o.p = sp;
  } else {
    const ext3 pa = d.ycol[xa], pb = d.ycol[xb];
    const ext3 cp = e3_mul(e3_add(pa, pb), d.c);
    u192 x0 = u192_prod(pa.c0, vb), x1 = u192_prod(pa.c1, vb), x2 = u192_prod(pa.c2, vb);
    u192_add_prod(x0, pb.c0, va);
    u192_add_prod(x1, pb.c1, va);
    u192_add_prod(x2, pb.c2, va);
    o.p = e3_sub(cp, ext3{u192_reduce_lt32(x0), u192_reduce_lt32(x1), u192_reduce_lt32(x2)});
  }
  return o;
}

// W level-2 node: factored pairwise form Q = Q_L Q_R, B_q = P_L' Q_R + P_R' Q_L
// where P_L' = (C[4]+C[5]) + C[8]*v1 + C[9]*v0, P_R' = (C[6]+C[7]) + C[10]*v3 + C[11]*v2.
__device__ __forceinline__ Node pair2w(const TreeDev& d, uint64_t u) {
  uint64_t v0, v1, v2, v3;
  leaf_v4<K_W>(d, 4 * u, v0, v1, v2, v3);
  const uint64_t sa = gl_add(v0, v1), ma = gl_mul(v0, v1);
  const uint64_t sb = gl_add(v2, v3), mb = gl_mul(v2, v3);
  const ext3 ql{gl_add(gl_sub(d.csq.c0, gl_mul(d.c.c0, sa)), ma),
                gl_sub(d.csq.c1, gl_mul(d.c.c1, sa)),
                gl_sub(d.csq.c2, gl_mul(d.c.c2, sa))};
  const ext3 qr{gl_add(gl_sub(d.csq.c0, gl_mul(d.c.c0, sb)), mb),
                gl_sub(d.csq.c1, gl_mul(d.c.c1, sb)),
                gl_sub(d.csq.c2, gl_mul(d.c.c2, sb))};
  Node o;
  o.q = e3_mul(ql, qr);
  const ext3* K = d.wfix;
  ext3 sp = e3_zero();
  for (int q = 0; q < d.nq; q++) {
    const ext3* C = K + 2 + 16 * q;
    Acc s = acc_zero();
    {
      u192 zl[3] = {u192_zero(), u192_zero(), u192_zero()};
      lz_add(zl, C[8], v1);
      lz_add(zl, C[9], v0);
      const ext3 pl = e3_add(e3_add(C[4], C[5]),
                             ext3{u192_reduce_lt32(zl[0]), u192_reduce_lt32(zl[1]), u192_reduce_lt32(zl[2])});
      acc_add(s, pl, qr);
    }
    {
      u192 zr[3] = {u192_zero(), u192_zero(), u192_zero()};
      lz_add(zr, C[10], v3);
      lz_add(zr, C[11], v2);
      const ext3 pr = e3_add(e3_add(C[6], C[7]),
                             ext3{u192_reduce_lt32(zr[0]), u192_reduce_lt32(zr[1]), u192_reduce_lt32(zr[2])});
      acc_add(s, pr, ql);
    }
    sp = e3_add(sp, e3_mul(eqm(d, q, 2, u), acc_red(s)));
  }
  o.p = sp;
  return o;
}

// R level-2 node: with A = 2c, B = c^2 and level-1 (s, m) of the 2 halves,
// P = 2AB - (Ac + B) sigma + A mu + 2c pi - chi and
// Q = B^2 - Bc sigma + B mu + c^2 pi - c chi + omega (base monomials as g1r).
__device__ __forceinline__ Node pair2r(const TreeDev& d, uint64_t u) {
  uint64_t v0, v1, v2, v3;
  leaf_v4<K_R>(d, 4 * u, v0, v1, v2, v3);
  const uint64_t sa = gl_add(v0, v1), ma = gl_mul(v0, v1), sb = gl_add(v2, v3), mb = gl_mul(v2, v3);
  const uint64_t sg = gl_add(sa, sb), mu = gl_add(ma, mb), pi = gl_mul(sa, sb);
  const uint64_t chi = gl_add(gl_mul(sa, mb), gl_mul(sb, ma)), om = gl_mul(ma, mb);
  u192 zp[3] = {u192_zero(), u192_zero(), u192_zero()}, zq[3] = {u192_zero(), u192_zero(), u192_zero()};
  lz_add(zp, d.k2[1], sg);
  lz_add(zp, d.k2[2], mu);
  lz_add(zp, d.c2x, pi);
  lz_add(zq, d.k2[4], sg);
  lz_add(zq, d.csq, mu);
  lz_add(zq, d.k2[5], pi);
  lz_add(zq, d.k2[6], chi);
  Node o;
  o.p = e3_add(d.k2[0], ext3{gl_sub(u192_reduce_lt32(zp[0]), chi), u192_reduce_lt32(zp[1]), u192_reduce_lt32(zp[2])});
  o.q = e3_add(d.k2[3], ext3{gl_add(u192_reduce_lt32(zq[0]), om), u192_reduce_lt32(zq[1]), u192_reduce_lt32(zq[2])});
  return o;
}

template <int K>
__device__ __forceinline__ Node build2(const TreeDev& d, uint64_t u) {
  if constexpr (K == K_R) return pair2r(d, u);
  else if constexpr (K == K_W) return pair2w(d, u);
  else {
    Node c0, c1;
#pragma unroll 1
    for (int b = 0; b < 2; b++) {
      const Node nd = pair<K>(d, 2 * u + b);
      if (b == 0) c0 = nd;
      else c1 = nd;
    }
    return merge(c0, c1);
  }
}

__device__ __forceinline__ Node build2_dyn(const TreeDev& d, int kind, uint64_t u) {
  if (kind == K_R) return pair2r(d, u);
  if (kind == K_W) return pair2w(d, u);
  Node c0, c1;
#pragma unroll 1
  for (int b = 0; b < 2; b++) {
    const Node nd = pair_dyn(d, kind, 2 * u + b);
    if (b == 0) c0 = nd;
    else c1 = nd;
  }
  return merge(c0, c1);
}

// Iterative inline level-L node builder: 1 build2<K> copy, 0 ABI calls, 0 local spills.
template <int K, int L>
struct Build {
  static __device__ __forceinline__ Node at(const TreeDev& d, uint64_t u) {
    if constexpr (L == 0) {
      return leaf<K>(d, u);
    } else if constexpr (L == 1) {
      return pair<K>(d, u);
    } else if constexpr (L == 2) {
      return build2<K>(d, u);
    } else if constexpr (L == 3) {
      Node c0, c1;
#pragma unroll 1
      for (int b = 0; b < 2; b++) {
        const Node nd = build2<K>(d, 2 * u + b);
        if (b == 0) c0 = nd;
        else c1 = nd;
      }
      return merge(c0, c1);
    } else if constexpr (L == 4) {
      Node b0, b1;
#pragma unroll 1
      for (int hi = 0; hi < 2; hi++) {
        Node a0, a1;
#pragma unroll 1
        for (int lo = 0; lo < 2; lo++) {
          const Node nd = build2<K>(d, 4 * u + 2 * hi + lo);
          if (lo == 0) a0 = nd;
          else a1 = nd;
        }
        const Node m = merge(a0, a1);
        if (hi == 0) b0 = m;
        else b1 = m;
      }
      return merge(b0, b1);
    } else {
      static_assert(L == 5, "Build supports L in [0, 5]");
      Node t0, t1;
#pragma unroll 1
      for (int top = 0; top < 2; top++) {
        Node b0, b1;
#pragma unroll 1
        for (int hi = 0; hi < 2; hi++) {
          Node a0, a1;
#pragma unroll 1
          for (int lo = 0; lo < 2; lo++) {
            const Node nd = build2<K>(d, 8 * u + 4 * top + 2 * hi + lo);
            if (lo == 0) a0 = nd;
            else a1 = nd;
          }
          const Node m = merge(a0, a1);
          if (hi == 0) b0 = m;
          else b1 = m;
        }
        const Node m2 = merge(b0, b1);
        if (top == 0) t0 = m2;
        else t1 = m2;
      }
      return merge(t0, t1);
    }
  }
};

template <int L>
struct BuildDyn {
  static __device__ __forceinline__ Node at(const TreeDev& d, int kind, uint64_t u) {
    if constexpr (L == 0) {
      return leaf<K_T>(d, u);  // only K_T uses L=0 generic path
    } else if constexpr (L == 1) {
      return pair_dyn(d, kind, u);
    } else if constexpr (L == 2) {
      return build2_dyn(d, kind, u);
    } else if constexpr (L == 3) {
      Node c0, c1;
#pragma unroll 1
      for (int b = 0; b < 2; b++) {
        const Node nd = build2_dyn(d, kind, 2 * u + b);
        if (b == 0) c0 = nd;
        else c1 = nd;
      }
      return merge(c0, c1);
    } else {
      static_assert(L == 4, "BuildDyn supports L in [0, 4]");
      Node b0, b1;
#pragma unroll 1
      for (int hi = 0; hi < 2; hi++) {
        Node a0, a1;
#pragma unroll 1
        for (int lo = 0; lo < 2; lo++) {
          const Node nd = build2_dyn(d, kind, 4 * u + 2 * hi + lo);
          if (lo == 0) a0 = nd;
          else a1 = nd;
        }
        const Node m = merge(a0, a1);
        if (hi == 0) b0 = m;
        else b1 = m;
      }
      return merge(b0, b1);
    }
  }
};

template <int K, int LS>
__global__ __launch_bounds__(FT_TPB, (LS == 4 && K == K_R) || (LS == 3 && (K == K_R || K == K_W)) ? 3 : 2)
void k_build(int t, Node* __restrict__ out, uint64_t nodes) {
  const TreeDev& d = c_tree[t];
  __shared__ uint64_t stg[FT_TPB * 7];
  const unsigned lane = threadIdx.x & 31u;
  uint64_t* sh = stg + (threadIdx.x & ~31u) * 7u;
  uint64_t* sh_lane = sh + lane * 7u;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t u_init = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const bool warp_ok = (nodes >= 32ull) && ((nodes & 31ull) == 0ull);
  for (uint64_t u = u_init; u < nodes; u += stride) {
    const Node nd = Build<K, LS>::at(d, u);
    if (warp_ok) {
      sh_lane[0] = nd.p.c0; sh_lane[1] = nd.p.c1; sh_lane[2] = nd.p.c2;
      sh_lane[3] = nd.q.c0; sh_lane[4] = nd.q.c1; sh_lane[5] = nd.q.c2;
      __syncwarp();
      ulonglong2* dst = reinterpret_cast<ulonglong2*>(out + (u & ~31ull));
#pragma unroll
      for (int k = 0; k < 3; k++) {
        const unsigned w2 = 32u * (unsigned)k + lane;
        const unsigned lu = w2 / 3u;
        const unsigned f2 = w2 - 3u * lu;
        dst[w2] = make_ulonglong2(sh[lu * 7u + 2u * f2], sh[lu * 7u + 2u * f2 + 1u]);
      }
      __syncwarp();
    } else {
      out[u] = nd;
    }
  }
}

static __device__ __forceinline__ Node sh_load_node(const uint64_t* p) {
  return Node{ext3{p[0], p[1], p[2]}, ext3{p[3], p[4], p[5]}};
}
static __device__ __forceinline__ void sh_store_node(uint64_t* p, const Node& nd) {
  p[0] = nd.p.c0; p[1] = nd.p.c1; p[2] = nd.p.c2;
  p[3] = nd.q.c0; p[4] = nd.q.c1; p[5] = nd.q.c2;
}

__global__ void k_merge(const Node* __restrict__ in, Node* __restrict__ out, uint64_t nodes) {
  __shared__ uint64_t stg[FT_TPB * 13];
  const unsigned lane = threadIdx.x & 31u;
  uint64_t* sh = stg + (threadIdx.x & ~31u) * 13u;
  uint64_t* sh_lane = sh + lane * 13u;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  const uint64_t u_init = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  const bool warp_ok = (nodes >= 32ull) && ((nodes & 31ull) == 0ull);
  for (uint64_t u = u_init; u < nodes; u += stride) {
    if (warp_ok) {
      const uint64_t u0 = u & ~31ull;
      const ulonglong2* src = reinterpret_cast<const ulonglong2*>(in + 2ull * u0);
#pragma unroll
      for (int k = 0; k < 6; k++) {
        const unsigned w2 = 32u * (unsigned)k + lane;
        const unsigned lu = w2 / 6u;
        const unsigned f2 = w2 - 6u * lu;
        const ulonglong2 v = src[w2];
        sh[lu * 13u + 2u * f2] = v.x;
        sh[lu * 13u + 2u * f2 + 1u] = v.y;
      }
      __syncwarp();
      const Node m = merge(sh_load_node(sh_lane), sh_load_node(sh_lane + 6));
      __syncwarp();
      sh_store_node(sh_lane, m);
      __syncwarp();
      ulonglong2* dst = reinterpret_cast<ulonglong2*>(out + u0);
#pragma unroll
      for (int k = 0; k < 3; k++) {
        const unsigned w2 = 32u * (unsigned)k + lane;
        const unsigned lu = w2 / 3u;
        const unsigned f2 = w2 - 3u * lu;
        dst[w2] = make_ulonglong2(sh[lu * 13u + 2u * f2], sh[lu * 13u + 2u * f2 + 1u]);
      }
      __syncwarp();
    } else {
      out[u] = merge(in[2 * u], in[2 * u + 1]);
    }
  }
}

// ---- round sums ---------------------------------------------------------------
// Evaluates 1 point (A0, A1) of eta (p0 q1 + p1 q0) + etp q0 q1; shares the
// bv + Acc g tail between general nodes and p = 1 (R leaf layer) to save SASS.
FASR_HD ext3 atx(ext3 u, ext3 v, bool two) {
  ext3 w = at2(u, v);
  return two ? w : v;
}
__device__ __forceinline__ ext3 eval_g_one(const Node& A0, const Node& A1, ext3 eta, ext3 etp,
                                           bool g1p) {
  ext3 av;
  if (g1p) {
    av = e3_add(A0.q, A1.q);
  } else {
    Acc a = acc_zero();
    acc_add(a, A0.p, A1.q);
    acc_add(a, A1.p, A0.q);
    av = acc_red(a);
  }
  const ext3 bv = e3_mul(A0.q, A1.q);
  Acc g = acc_zero();
  acc_add(g, eta, av);
  acc_add(g, etp, bv);
  return acc_red(g);
}

// Shared outer y-step and epilogue helpers: 1 e3_mul instance instead of 2.
__device__ __forceinline__ void accum_h_pair(ext3& h0, ext3& h1, ext3 e, ext3 G0, ext3 G1) {
#pragma unroll 1
  for (int X = 0; X < 2; X++) {
    const ext3 prod = e3_mul(e, X == 0 ? G0 : G1);
    if (X == 0) h0 = e3_add(h0, prod);
    else h1 = e3_add(h1, prod);
  }
}
__device__ __forceinline__ void scale_pair(ext3& h0, ext3& h1, ext3 ea) {
#pragma unroll 1
  for (int X = 0; X < 2; X++) {
    const ext3 prod = e3_mul(ea, X == 0 ? h0 : h1);
    if (X == 0) h0 = prod;
    else h1 = prod;
  }
}

// Block sum of 2 values per thread; thread 0 writes part[2 b + X], b the
// linear block index (blockIdx.y = tree chunk).
static_assert((FT_TPB & (FT_TPB - 1)) == 0, "FT_TPB must be a power of 2");
__device__ __forceinline__ void block_out(ext3 h0, ext3 h1, ext3* part) {
  __shared__ ext3 sh[2][FT_TPB];
  sh[0][threadIdx.x] = h0; sh[1][threadIdx.x] = h1;
  __syncthreads();
  for (int w = FT_TPB / 2; w > 0; w >>= 1) {
    if (threadIdx.x < w)
      for (int X = 0; X < 2; X++) sh[X][threadIdx.x] = e3_add(sh[X][threadIdx.x], sh[X][threadIdx.x + w]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int X = 0; X < 2; X++) part[2 * (blockIdx.y * gridDim.x + blockIdx.x) + X] = sh[X][0];
}

// Block sum of 1 value per thread, split by parity (even -> part[2b], odd -> part[2b+1]).
__device__ __forceinline__ void block_out_split(ext3 h, ext3* part) {
  __shared__ ext3 sh[2][FT_TPB / 2];
  sh[threadIdx.x & 1u][threadIdx.x >> 1] = h;
  __syncthreads();
  for (int w = FT_TPB / 4; w > 0; w >>= 1) {
    if ((int)threadIdx.x < w) {
      sh[0][threadIdx.x] = e3_add(sh[0][threadIdx.x], sh[0][threadIdx.x + w]);
      sh[1][threadIdx.x] = e3_add(sh[1][threadIdx.x], sh[1][threadIdx.x + w]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part[2 * (blockIdx.y * gridDim.x + blockIdx.x)] = sh[0][0];
    part[2 * (blockIdx.y * gridDim.x + blockIdx.x) + 1] = sh[1][0];
  }
}

// Warp-staged streamed write (nY >= 32: a warp holds 32 consecutive y from y0):
// lane l's 4 nodes (24 words) go through shared memory and out in coalesced
// runs; 25 words per lane avoid Phase-1 bank conflicts.
#define FT_SHW 25
// Flush lane-staged nodes from sh to even (b0) and odd (b1) split halves via coalesced STG.128.
__device__ __forceinline__ void stage_out2_flush(Node* b0, Node* b1, const uint64_t* sh) {
  const unsigned lane = threadIdx.x & 31u;
  __syncwarp();
  ulonglong2* g0 = reinterpret_cast<ulonglong2*>(b0);
  ulonglong2* g1 = reinterpret_cast<ulonglong2*>(b1);
#pragma unroll
  for (int k = 0; k < 6; k++) {
    const unsigned w2 = 32u * (unsigned)k + lane;
    const unsigned blk = w2 / 12u;
    const unsigned f2 = w2 - 12u * blk;
    const unsigned off0 = (2u * blk) * FT_SHW + 2u * f2;
    const unsigned off1 = (2u * blk + 1u) * FT_SHW + 2u * f2;
    g0[w2] = make_ulonglong2(sh[off0], sh[off0 + 1u]);
    g1[w2] = make_ulonglong2(sh[off1], sh[off1 + 1u]);
  }
  __syncwarp();
}

// TabStride passes source/destination table bases and per-tree node strides by
// value to k_round_tab (eliminating per-round k_ptrs uploads). Null pointer -> 0 stride.
struct TabStride {
  Node* src;
  Node* src2;
  Node* dst;
  uint64_t sper;
  uint64_t dper;
};
static_assert(sizeof(TabStride) == 40 && alignof(TabStride) == 8, "TabStride ABI");

static inline TabStride make_tab_stride(Node* src, Node* src2, Node* dst,
                                        uint64_t sper, uint64_t dper) {
  return TabStride{src, src2, dst, src ? sper : 0ull, dst ? dper : 0ull};
}

// Rounds on a table in memory. FOLD: read C_{i-1} (8 nodes per y''), fold by
// r, write C_i (4 nodes per y''); else read C_i directly (round 0). split:
// the source is 2 halves (even y'' in ts.src, odd in ts.src2); a split fold may
// write in place (ts.dst = ts.src). Fast path (nY >= 16): 2 threads per y
// (even lane = X=0, odd lane = X=1), 16 contiguous y per warp, 100% coalesced
// LDG.128 / STG.128 and half the live registers.
template <bool FOLD>
__global__ __launch_bounds__(FT_TPB, 3)
void k_round_tab(int T, int tc, uint64_t nY, ext3 r, const ext3* __restrict__ eqA,
                 const ext3* __restrict__ eqB, int abits, int xb, int split,
                 int leaf_layer, ext3* part, TabStride ts) {
  const bool two = xb == 2;
  const int t0 = blockIdx.y * tc, t1 = min(T, t0 + tc);
  const uint64_t amask = (1ull << abits) - 1;
  const uint64_t y_stride = (uint64_t)gridDim.x * (FT_TPB / 2);
  const bool coop = (nY >= 16ull) && ((nY & 15ull) == 0ull) && ((y_stride & amask) == 0ull) &&
                    (((uint64_t)gridDim.x * (uint64_t)gridDim.y >= 256ull) ||
                     (nY > (uint64_t)gridDim.x * (uint64_t)FT_TPB));
  if (coop) {
    constexpr unsigned SH_W = FOLD ? 25u : 13u;
    __shared__ uint64_t stg[FT_TPB * SH_W];
    const unsigned warp_id = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned dy = lane >> 1;
    const unsigned xbit = lane & 1u;
    uint64_t* sh = stg + warp_id * (32u * SH_W);
    uint64_t* sh_in = sh + lane * SH_W;
    uint64_t* sh_out = sh + lane * 13u;
    const uint64_t y_init = ((uint64_t)blockIdx.x * 4ull + warp_id) * 16ull + dy;
    ext3 h = e3_zero();
    for (uint64_t y = y_init; y < nY; y += y_stride) {
      const uint64_t y_base = y - dy;
      ext3 G = e3_zero();
      for (int t = t0; t < t1; t++) {
        const bool g1p = leaf_layer && c_tree[t].kind == K_R;
        const uint64_t ts_off = (uint64_t)t * ts.sper;
        Node P0, P1;
        if constexpr (FOLD) {
          if (!split) {
            const ulonglong2* g = reinterpret_cast<const ulonglong2*>(ts.src + ts_off + 8ull * y_base);
#pragma unroll
            for (int k = 0; k < 12; k++) {
              const unsigned w2 = 32u * (unsigned)k + lane;
              const unsigned u = w2 / 12u;
              const unsigned f2 = w2 - 12u * u;
              const ulonglong2 v = ft_ld_nc_v2_u64(g + w2);
              sh[u * 25u + 2u * f2] = v.x;
              sh[u * 25u + 2u * f2 + 1u] = v.y;
            }
          } else {
            const ulonglong2* g0 = reinterpret_cast<const ulonglong2*>(ts.src + ts_off + 4ull * y_base);
            const ulonglong2* g1 = reinterpret_cast<const ulonglong2*>(ts.src2 + ts_off + 4ull * y_base);
#pragma unroll
            for (int k = 0; k < 6; k++) {
              const unsigned w2 = 32u * (unsigned)k + lane;
              const unsigned d = w2 / 12u;
              const unsigned f2 = w2 - 12u * d;
              const ulonglong2 v0 = ft_ld_nc_v2_u64(g0 + w2);
              const ulonglong2 v1 = ft_ld_nc_v2_u64(g1 + w2);
              sh[(2u * d) * 25u + 2u * f2] = v0.x;
              sh[(2u * d) * 25u + 2u * f2 + 1u] = v0.y;
              sh[(2u * d + 1u) * 25u + 2u * f2] = v1.x;
              sh[(2u * d + 1u) * 25u + 2u * f2 + 1u] = v1.y;
            }
          }
          __syncwarp();
          P0 = fold(sh_load_node(sh_in), sh_load_node(sh_in + 12), r);
          P1 = fold(sh_load_node(sh_in + 6), sh_load_node(sh_in + 18), r);
          __syncwarp();
          sh_store_node(sh_out, P0);
          sh_store_node(sh_out + 6, P1);
          __syncwarp();
          ulonglong2* gd = reinterpret_cast<ulonglong2*>(ts.dst + (uint64_t)t * ts.dper + 4ull * y_base);
#pragma unroll
          for (int k = 0; k < 6; k++) {
            const unsigned w2 = 32u * (unsigned)k + lane;
            const unsigned u = w2 / 6u;
            const unsigned f2 = w2 - 6u * u;
            const unsigned off = u * 13u + 2u * f2;
            gd[w2] = make_ulonglong2(sh[off], sh[off + 1u]);
          }
        } else {
          if (!split) {
            const ulonglong2* g = reinterpret_cast<const ulonglong2*>(ts.src + ts_off + 4ull * y_base);
#pragma unroll
            for (int k = 0; k < 6; k++) {
              const unsigned w2 = 32u * (unsigned)k + lane;
              const unsigned u = w2 / 6u;
              const unsigned f2 = w2 - 6u * u;
              const ulonglong2 v = ft_ld_nc_v2_u64(g + w2);
              sh[u * 13u + 2u * f2] = v.x;
              sh[u * 13u + 2u * f2 + 1u] = v.y;
            }
          } else {
            const ulonglong2* g0 = reinterpret_cast<const ulonglong2*>(ts.src + ts_off + 2ull * y_base);
            const ulonglong2* g1 = reinterpret_cast<const ulonglong2*>(ts.src2 + ts_off + 2ull * y_base);
#pragma unroll
            for (int k = 0; k < 3; k++) {
              const unsigned w2 = 32u * (unsigned)k + lane;
              const unsigned m = w2 / 12u;
              const unsigned r2 = w2 - 12u * m;
              const unsigned xb2 = (r2 >= 6u) ? 1u : 0u;
              const unsigned f2 = r2 - 6u * xb2;
              const ulonglong2 v0 = ft_ld_nc_v2_u64(g0 + w2);
              const ulonglong2 v1 = ft_ld_nc_v2_u64(g1 + w2);
              const unsigned u0 = 4u * m + xb2;
              const unsigned u1 = 4u * m + 2u + xb2;
              sh[u0 * 13u + 2u * f2] = v0.x;
              sh[u0 * 13u + 2u * f2 + 1u] = v0.y;
              sh[u1 * 13u + 2u * f2] = v1.x;
              sh[u1 * 13u + 2u * f2 + 1u] = v1.y;
            }
          }
          __syncwarp();
          P0 = sh_load_node(sh_out);
          P1 = sh_load_node(sh_out + 6);
        }
        if (xbit) {
          const uint64_t* sf = sh + (lane ^ 1u) * 13u;
          const Node F0 = sh_load_node(sf);
          const Node F1 = sh_load_node(sf + 6);
          P0 = Node{atx(F0.p, P0.p, two), atx(F0.q, P0.q, two)};
          P1 = Node{atx(F1.p, P1.p, two), atx(F1.q, P1.q, two)};
        }
        __syncwarp();
        G = e3_add(G, eval_g_one(P0, P1, c_eta[2 * t], c_eta[2 * t + 1], g1p));
      }
      h = e3_add(h, e3_mul(eqB[y >> abits], G));
    }
    h = e3_mul(eqA[y_init & amask], h);
    block_out_split(h, part);
    return;
  }
  ext3 h0 = e3_zero(), h1 = e3_zero();
  for (uint64_t y = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; y < nY;
       y += (uint64_t)gridDim.x * blockDim.x) {
    ext3 G0 = e3_zero(), G1 = e3_zero();
    for (int t = t0; t < t1; t++) {
      const bool g1p = leaf_layer && c_tree[t].kind == K_R;
      const uint64_t ts_off = (uint64_t)t * ts.sper;
      const Node* s0 = nullptr;
      const Node* s1 = nullptr;
      Node* o = nullptr;
      if constexpr (FOLD) {
        s0 = split ? ts.src + ts_off + 4 * y : ts.src + ts_off + 8 * y;
        s1 = split ? ts.src2 + ts_off + 4 * y : s0 + 4;
        o = ts.dst + (uint64_t)t * ts.dper + 4 * y;
      } else {
        s0 = split ? ((y & 1) ? ts.src2 : ts.src) + ts_off + 4 * (y >> 1)
                   : ts.src + ts_off + 4 * y;
      }
      Node F0, F1;
#pragma unroll 1
      for (int X = 0; X < 2; X++) {
        Node A0, A1;
        if constexpr (FOLD) {
          const Node* sb = X ? s1 : s0;
          Node* ob = o + 2 * X;
#pragma unroll 1
          for (int b = 0; b < 2; b++) {
            Node fk;
#pragma unroll 1
            for (int c = 0; c < 2; c++) {
              const ext3 va = (c == 0) ? sb[b].p : sb[b].q;
              const ext3 vb = (c == 0) ? sb[2 + b].p : sb[2 + b].q;
              const ext3 v = lin(va, vb, r);
              if (c == 0) fk.p = v;
              else fk.q = v;
            }
            ob[b] = fk;
            if (b == 0) A0 = fk;
            else A1 = fk;
          }
        } else {
          const Node* sb = s0 + 2 * X;
          A0 = sb[0];
          A1 = sb[1];
        }
        if (X == 0) {
          F0 = A0;
          F1 = A1;
        } else {
          A0 = Node{atx(F0.p, A0.p, two), atx(F0.q, A0.q, two)};
          A1 = Node{atx(F1.p, A1.p, two), atx(F1.q, A1.q, two)};
        }
        const ext3 dG = eval_g_one(A0, A1, c_eta[2 * t], c_eta[2 * t + 1], g1p);
        if (X == 0) G0 = e3_add(G0, dG);
        else G1 = e3_add(G1, dG);
      }
    }
    accum_h_pair(h0, h1, eqB[y >> abits], G0, G1);
  }
  const ext3 ea = eqA[(blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) & amask];
  scale_pair(h0, h1, ea);
  block_out(h0, h1, part);
}

// Single child k in {0..3} of streamed round i on level L < LS:
// F[k] = sum_{yl < 2^i} W[yl] x node_L(u0 + 2 yl), u0 = (y << (i+2)) + (k&1) + ((k>>1) << (i+1)).
// eq0 holds eqm(d, 0, i+2+L, y) when K == K_W, L <= 1, i > 0, d.nq > 0 (zero Eq[4] local spills).
template <int K, int L>
__device__ __forceinline__ Node stream_f_one(const TreeDev& d, int t, uint64_t y, int i,
                                             const ext3* W, int k, ext3 eq0) {
  const uint64_t base = y << (i + 2);
  const uint64_t u0 = base + (k & 1) + ((uint64_t)(k >> 1) << (i + 1));
  if constexpr (L == 0 && K != K_T) {
    if (i == 0) {
      if constexpr (K == K_R || K == K_W) {
        __trap();
        return Node{};
      } else {
        return leaf<K>(d, base + k);
      }
    }
    u192 a0 = u192_zero(), a1 = u192_zero(), a2 = u192_zero();
    u192 m0 = u192_zero(), m1 = u192_zero(), m2 = u192_zero();
    Acc ap = acc_zero();
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const ext3 w = W[yl];
      const uint64_t x = u0 + 2 * yl, v = leaf_v<K>(d, x);
      u192_add_prod(a0, w.c0, v);
      u192_add_prod(a1, w.c1, v);
      u192_add_prod(a2, w.c2, v);
      if constexpr (K == K_M) {
        const uint64_t mv = d.col[x];
        u192_add_prod(m0, w.c0, mv);
        u192_add_prod(m1, w.c1, mv);
        u192_add_prod(m2, w.c2, mv);
      } else if constexpr (K == K_Y) {
        acc_add(ap, w, leaf<K>(d, x).p);
      }
    }
    const ext3 fq = e3_sub(d.c, ext3{u192_reduce_lt32(a0), u192_reduce_lt32(a1), u192_reduce_lt32(a2)});
    ext3 fp;
    if constexpr (K == K_R) {
      fp = e3_one();
    } else if constexpr (K == K_M) {
      fp = ext3{u192_reduce_lt32(m0), u192_reduce_lt32(m1), u192_reduce_lt32(m2)};
    } else if constexpr (K == K_Y) {
      fp = acc_red(ap);
    } else {
      static_assert(K == K_W, "expected K_W");
      fp = e3_zero();
      for (int q = 0; q < d.nq; q++) {
        const ext3 eq = (q == 0) ? eq0 : eqm(d, q, i + 2, y);
        fp = e3_add(fp, e3_mul(c_wr[(4 * t + q) * FT_WRS + k], eq));
      }
    }
    return Node{fp, fq};
  } else if constexpr (L == 1 && K == K_R) {
    if (i == 0) return pair<K_R>(d, base + k);
    u192 a[3] = {u192_zero(), u192_zero(), u192_zero()};
    u192 b[3] = {u192_zero(), u192_zero(), u192_zero()};
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const uint64_t u = u0 + 2 * yl;
      uint64_t va, vb;
      leaf_v2<K_R>(d, 2 * u, va, vb);
      const ext3 w = W[yl];
      lz_add(a, w, gl_add(va, vb));
      lz_add(b, w, gl_mul(va, vb));
    }
    const ext3 S = ext3{u192_reduce_lt32(a[0]), u192_reduce_lt32(a[1]), u192_reduce_lt32(a[2])};
    const ext3 M = ext3{u192_reduce_lt32(b[0]), u192_reduce_lt32(b[1]), u192_reduce_lt32(b[2])};
    return Node{e3_sub(d.c2x, S), e3_add(e3_sub(d.csq, e3_mul(d.c, S)), M)};
  } else if constexpr (L == 1 && K == K_W) {
    if (i == 0) return pair<K_W>(d, base + k);
    const uint64_t nyl = 1ull << i;
    // Compact ft_u160 accumulators keep k_round_stream<1,1,1> at 0 B stack / 3 CTAs/SM.
    const ext3* C0 = c_wr + (4 * t) * FT_WRS;
    ft_u160 a[3] = {ft_u160_zero(), ft_u160_zero(), ft_u160_zero()};
    ft_u160 b[3] = {ft_u160_zero(), ft_u160_zero(), ft_u160_zero()};
    ft_u160 z[3] = {ft_u160_zero(), ft_u160_zero(), ft_u160_zero()};
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const uint64_t u = u0 + 2 * yl;
      uint64_t va, vb;
      leaf_v2<K_W>(d, 2 * u, va, vb);
      const ext3 w = W[yl];
      ft_lz160_add(a, w, gl_add(va, vb));
      ft_lz160_add(b, w, gl_mul(va, vb));
      if (d.nq > 0) {
        ft_lz160_add(z, C0[5 + 2 * yl], vb);
        ft_lz160_add(z, C0[6 + 2 * yl], va);
      }
    }
    const ext3 S = ext3{ft_u160_reduce(a[0]), ft_u160_reduce(a[1]), ft_u160_reduce(a[2])};
    const ext3 M = ext3{ft_u160_reduce(b[0]), ft_u160_reduce(b[1]), ft_u160_reduce(b[2])};
    const ext3 fq = e3_add(e3_sub(d.csq, e3_mul(d.c, S)), M);
    ext3 sp = e3_zero();
    for (int q = 0; q < d.nq; q++) {
      const ext3* C = c_wr + (4 * t + q) * FT_WRS;
      const ext3 eq = (q == 0) ? eq0 : eqm(d, q, i + 3, y);
      if (q > 0) {
        z[0] = ft_u160_zero();
        z[1] = ft_u160_zero();
        z[2] = ft_u160_zero();
        for (uint64_t yl = 0; yl < nyl; yl++) {
          const uint64_t u = u0 + 2 * yl;
          uint64_t va, vb;
          leaf_v2<K_W>(d, 2 * u, va, vb);
          ft_lz160_add(z, C[5 + 2 * yl], vb);
          ft_lz160_add(z, C[6 + 2 * yl], va);
        }
      }
      const ext3 B = e3_add(C[4], ext3{ft_u160_reduce(z[0]), ft_u160_reduce(z[1]), ft_u160_reduce(z[2])});
      sp = e3_add(sp, e3_mul(e3_mul(C[k], eq), B));
    }
    return Node{sp, fq};
  } else {
    Node fk = Node{e3_zero(), e3_zero()};
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const Node nd = Build<K, L>::at(d, u0 + 2 * yl);
      if (i == 0) {
        fk = nd;
      } else {
        const ext3 w = W[yl];
        fk.p = e3_add(fk.p, e3_mul(w, nd.p));
        fk.q = e3_add(fk.q, e3_mul(w, nd.q));
      }
    }
    return fk;
  }
}

// Runtime-kind stream_f_one for mixed batches (KF = -1): 1 shared body per L.
template <int L>
__device__ __forceinline__ Node stream_f_one_dyn(const TreeDev& d, int kind, int t, uint64_t y,
                                                 int i, const ext3* W, int k, ext3 eq0) {
  const uint64_t base = y << (i + 2);
  const uint64_t u0 = base + (k & 1) + ((uint64_t)(k >> 1) << (i + 1));
  if constexpr (L == 0) {
    if (kind == K_T) {
      Node fk = Node{e3_zero(), e3_zero()};
      const uint64_t nyl = 1ull << i;
      for (uint64_t yl = 0; yl < nyl; yl++) {
        const Node nd = leaf<K_T>(d, u0 + 2 * yl);
        if (i == 0) {
          fk = nd;
        } else {
          const ext3 w = W[yl];
          fk.p = e3_add(fk.p, e3_mul(w, nd.p));
          fk.q = e3_add(fk.q, e3_mul(w, nd.q));
        }
      }
      return fk;
    }
    if (i == 0) {
      if (kind == K_M) return leaf<K_M>(d, base + k);
      if (kind == K_Y) return leaf<K_Y>(d, base + k);
      __trap();
      return Node{};
    }
    const bool col_v = (kind == K_R || kind == K_W);
    u192 a0 = u192_zero(), a1 = u192_zero(), a2 = u192_zero();
    u192 m0 = u192_zero(), m1 = u192_zero(), m2 = u192_zero();
    Acc ap = acc_zero();
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const ext3 w = W[yl];
      const uint64_t x = u0 + 2 * yl, v = col_v ? d.col[x] : x;
      u192_add_prod(a0, w.c0, v);
      u192_add_prod(a1, w.c1, v);
      u192_add_prod(a2, w.c2, v);
      if (kind == K_M) {
        const uint64_t mv = d.col[x];
        u192_add_prod(m0, w.c0, mv);
        u192_add_prod(m1, w.c1, mv);
        u192_add_prod(m2, w.c2, mv);
      } else if (kind == K_Y) {
        acc_add(ap, w, d.ycol[x]);
      }
    }
    const ext3 fq = e3_sub(d.c, ext3{u192_reduce_lt32(a0), u192_reduce_lt32(a1), u192_reduce_lt32(a2)});
    ext3 fp;
    if (kind == K_R) {
      fp = e3_one();
    } else if (kind == K_M) {
      fp = ext3{u192_reduce_lt32(m0), u192_reduce_lt32(m1), u192_reduce_lt32(m2)};
    } else if (kind == K_Y) {
      fp = acc_red(ap);
    } else {
      fp = e3_zero();
      for (int q = 0; q < d.nq; q++) {
        const ext3 eq = (q == 0) ? eq0 : eqm(d, q, i + 2, y);
        fp = e3_add(fp, e3_mul(c_wr[(4 * t + q) * FT_WRS + k], eq));
      }
    }
    return Node{fp, fq};
  } else if constexpr (L == 1) {
    if (i == 0) return pair_dyn(d, kind, base + k);
    if (kind == K_R || kind == K_W) {
      const uint64_t nyl = 1ull << i;
      const bool is_w = (kind == K_W);
      const ext3* C0 = c_wr + (4 * t) * FT_WRS;
      u192 a[3] = {u192_zero(), u192_zero(), u192_zero()};
      u192 b[3] = {u192_zero(), u192_zero(), u192_zero()};
      u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
      for (uint64_t yl = 0; yl < nyl; yl++) {
        const uint64_t u = u0 + 2 * yl;
        const uint64_t va = d.col[2 * u], vb = d.col[2 * u + 1];
        const ext3 w = W[yl];
        lz_add(a, w, gl_add(va, vb));
        lz_add(b, w, gl_mul(va, vb));
        if (is_w && d.nq > 0) {
          lz_add(z, C0[5 + 2 * yl], vb);
          lz_add(z, C0[6 + 2 * yl], va);
        }
      }
      const ext3 S = ext3{u192_reduce_lt32(a[0]), u192_reduce_lt32(a[1]), u192_reduce_lt32(a[2])};
      const ext3 M = ext3{u192_reduce_lt32(b[0]), u192_reduce_lt32(b[1]), u192_reduce_lt32(b[2])};
      const ext3 fq = e3_add(e3_sub(d.csq, e3_mul(d.c, S)), M);
      if (!is_w) return Node{e3_sub(d.c2x, S), fq};
      ext3 sp = e3_zero();
      for (int q = 0; q < d.nq; q++) {
        const ext3* C = c_wr + (4 * t + q) * FT_WRS;
        const ext3 eq = (q == 0) ? eq0 : eqm(d, q, i + 3, y);
        if (q > 0) {
          z[0] = u192_zero();
          z[1] = u192_zero();
          z[2] = u192_zero();
          for (uint64_t yl = 0; yl < nyl; yl++) {
            const uint64_t u = u0 + 2 * yl;
            lz_add(z, C[5 + 2 * yl], d.col[2 * u + 1]);
            lz_add(z, C[6 + 2 * yl], d.col[2 * u]);
          }
        }
        const ext3 B = e3_add(C[4], ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])});
        sp = e3_add(sp, e3_mul(e3_mul(C[k], eq), B));
      }
      return Node{sp, fq};
    }
    Node fk = Node{e3_zero(), e3_zero()};
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const Node nd = pair_dyn(d, kind, u0 + 2 * yl);
      const ext3 w = W[yl];
      fk.p = e3_add(fk.p, e3_mul(w, nd.p));
      fk.q = e3_add(fk.q, e3_mul(w, nd.q));
    }
    return fk;
  } else {
    Node fk = Node{e3_zero(), e3_zero()};
    const uint64_t nyl = 1ull << i;
    for (uint64_t yl = 0; yl < nyl; yl++) {
      const Node nd = BuildDyn<L>::at(d, kind, u0 + 2 * yl);
      if (i == 0) {
        fk = nd;
      } else {
        const ext3 w = W[yl];
        fk.p = e3_add(fk.p, e3_mul(w, nd.p));
        fk.q = e3_add(fk.q, e3_mul(w, nd.q));
      }
    }
    return fk;
  }
}

// Round 0 of the leaf layer (children = leaves): G at X = 0 and X = xb with
// base products. q_b = c - v_b, S = v0 + v1, Pi = v0 v1 (base); R (p = 1):
// G = (2 eta c + eta' c^2) - (eta + eta' c) S + eta' Pi; M, W, Y:
// G = eta' c^2 - eta' c S + eta' Pi + eta c (p0 + p1) - eta (p0 v1 + p1 v0).
template <int K>
__device__ __forceinline__ void g0(const TreeDev& d, int t, uint64_t y, bool two, ext3& G0,
                                   ext3& G1) {
  const uint64_t x = 4 * y;
  uint64_t v0, v1, v2, v3;
  leaf_v4<K>(d, x, v0, v1, v2, v3);
  const ext3 eta = c_eta[2 * t], etp = c_eta[2 * t + 1], kA = c_kA[t], kS = c_kS[t], kP = c_kP[t];
  const uint64_t a1 = two ? gl_sub(gl_add(v2, v2), v0) : v2;
  const uint64_t b1 = two ? gl_sub(gl_add(v3, v3), v1) : v3;
  ext3 sw0 = e3_zero(), sw1 = e3_zero();
  if constexpr (K == K_W) {
    // Compute eqm(q, 2, y) in registers per q (zero Eq[4] local spills for all d.nq).
    for (int q = 0; q < d.nq; q++) {
      const ext3 eq = eqm(d, q, 2, y);
      const ext3* Cbase = c_wr + (4 * t + q) * FT_WRS;
#pragma unroll 1
      for (int X = 0; X < 2; X++) {
        const uint64_t a = X ? a1 : v0, b = X ? b1 : v1;
        const ext3* C = Cbase + (X == 0 ? 0 : (two ? 6 : 3));
        u192 zw[3] = {u192_zero(), u192_zero(), u192_zero()};
        lz_add(zw, C[1], b);
        lz_add(zw, C[2], a);
        const ext3 term = e3_mul(
            eq, e3_add(C[0], ext3{u192_reduce_lt32(zw[0]), u192_reduce_lt32(zw[1]), u192_reduce_lt32(zw[2])}));
        if (X == 0) sw0 = e3_add(sw0, term);
        else sw1 = e3_add(sw1, term);
      }
    }
  }
#pragma unroll 1
  for (int X = 0; X < 2; X++) {
    const uint64_t a = X ? a1 : v0, b = X ? b1 : v1;
    u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
    lz_add(z, kS, gl_neg(gl_add(a, b)));
    lz_add(z, etp, gl_mul(a, b));
    ext3 g = kA;
    if constexpr (K == K_M) {
      uint64_t ma = d.col[x], mb = d.col[x + 1];
      if (X == 1) {
        const uint64_t m2 = d.col[x + 2], m3 = d.col[x + 3];
        ma = two ? gl_sub(gl_add(m2, m2), ma) : m2;
        mb = two ? gl_sub(gl_add(m3, m3), mb) : m3;
      }
      lz_add(z, kP, gl_add(ma, mb));
      lz_add(z, eta, gl_neg(gl_add(gl_mul(ma, b), gl_mul(mb, a))));
    } else if constexpr (K == K_W) {
      g = e3_add(g, X ? sw1 : sw0);
    } else if constexpr (K == K_Y) {
      ext3 pa = leaf<K>(d, x).p, pb = leaf<K>(d, x + 1).p;
      if (X == 1) {
        const ext3 p2 = leaf<K>(d, x + 2).p, p3 = leaf<K>(d, x + 3).p;
        pa = atx(pa, p2, two);
        pb = atx(pb, p3, two);
      }
      u192 c0 = u192_prod(pa.c0, b), c1 = u192_prod(pa.c1, b), c2 = u192_prod(pa.c2, b);
      u192_add_prod(c0, pb.c0, a);
      u192_add_prod(c1, pb.c1, a);
      u192_add_prod(c2, pb.c2, a);
      const ext3 cr = ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
      Acc s = acc_zero();
      acc_add(s, kP, e3_add(pa, pb));
      acc_add(s, eta, e3_neg(cr));
      g = e3_add(g, acc_red(s));
    }
    g = e3_add(g, ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])});
    if (X == 0) G0 = e3_add(G0, g);
    else G1 = e3_add(G1, g);
  }
}

// Runtime-kind g0 for mixed batches (KF = -1); shares 1 loop across R, W, M, Y.
__device__ __forceinline__ void g0_dyn(const TreeDev& d, int kind, int t, uint64_t y, bool two,
                                       ext3& G0, ext3& G1) {
  const uint64_t x = 4 * y;
  const bool col_v = (kind == K_R || kind == K_W);
  const uint64_t v0 = col_v ? d.col[x] : x, v1 = col_v ? d.col[x + 1] : (x + 1);
  const uint64_t v2 = col_v ? d.col[x + 2] : (x + 2), v3 = col_v ? d.col[x + 3] : (x + 3);
  const ext3 eta = c_eta[2 * t], etp = c_eta[2 * t + 1], kA = c_kA[t], kS = c_kS[t], kP = c_kP[t];
  const uint64_t a1 = two ? gl_sub(gl_add(v2, v2), v0) : v2;
  const uint64_t b1 = two ? gl_sub(gl_add(v3, v3), v1) : v3;
  ext3 sw0 = e3_zero(), sw1 = e3_zero();
  if (kind == K_W) {
    for (int q = 0; q < d.nq; q++) {
      const ext3 eq = eqm(d, q, 2, y);
      const ext3* Cbase = c_wr + (4 * t + q) * FT_WRS;
#pragma unroll 1
      for (int X = 0; X < 2; X++) {
        const uint64_t a = X ? a1 : v0, b = X ? b1 : v1;
        const ext3* C = Cbase + (X == 0 ? 0 : (two ? 6 : 3));
        u192 zw[3] = {u192_zero(), u192_zero(), u192_zero()};
        lz_add(zw, C[1], b);
        lz_add(zw, C[2], a);
        const ext3 term = e3_mul(
            eq, e3_add(C[0], ext3{u192_reduce_lt32(zw[0]), u192_reduce_lt32(zw[1]), u192_reduce_lt32(zw[2])}));
        if (X == 0) sw0 = e3_add(sw0, term);
        else sw1 = e3_add(sw1, term);
      }
    }
  }
#pragma unroll 1
  for (int X = 0; X < 2; X++) {
    const uint64_t a = X ? a1 : v0, b = X ? b1 : v1;
    u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
    lz_add(z, kS, gl_neg(gl_add(a, b)));
    lz_add(z, etp, gl_mul(a, b));
    ext3 g = kA;
    if (kind == K_M) {
      uint64_t ma = d.col[x], mb = d.col[x + 1];
      if (X == 1) {
        const uint64_t m2 = d.col[x + 2], m3 = d.col[x + 3];
        ma = two ? gl_sub(gl_add(m2, m2), ma) : m2;
        mb = two ? gl_sub(gl_add(m3, m3), mb) : m3;
      }
      lz_add(z, kP, gl_add(ma, mb));
      lz_add(z, eta, gl_neg(gl_add(gl_mul(ma, b), gl_mul(mb, a))));
    } else if (kind == K_W) {
      g = e3_add(g, X ? sw1 : sw0);
    } else if (kind == K_Y) {
      ext3 pa = d.ycol[x], pb = d.ycol[x + 1];
      if (X == 1) {
        pa = atx(pa, d.ycol[x + 2], two);
        pb = atx(pb, d.ycol[x + 3], two);
      }
      u192 c0 = u192_prod(pa.c0, b), c1 = u192_prod(pa.c1, b), c2 = u192_prod(pa.c2, b);
      u192_add_prod(c0, pb.c0, a);
      u192_add_prod(c1, pb.c1, a);
      u192_add_prod(c2, pb.c2, a);
      const ext3 cr = ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
      Acc s = acc_zero();
      acc_add(s, kP, e3_add(pa, pb));
      acc_add(s, eta, e3_neg(cr));
      g = e3_add(g, acc_red(s));
    }
    g = e3_add(g, ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])});
    if (X == 0) G0 = e3_add(G0, g);
    else G1 = e3_add(G1, g);
  }
}

// Round 0 of the layer whose children are level-1 R nodes: P = 2c - s,
// Q = c^2 - s c + m (s = va + vb, m = va vb, base). G is affine in the base
// monomials sigma = s0 + s1, mu = m0 + m1, pi = s0 s1, chi = s0 m1 + s1 m0,
// omega = m0 m1: G = K0 + Ks sigma + Km mu + Kp pi + Kc chi + eta' omega.
__device__ __forceinline__ void g1r(const TreeDev& d, int t, uint64_t y, bool two, ext3& G0,
                                    ext3& G1) {
  uint64_t sv[4], mv[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    uint64_t va, vb;
    leaf_v2<K_R>(d, 8 * y + 2 * k, va, vb);
    sv[k] = gl_add(va, vb);
    mv[k] = gl_mul(va, vb);
  }
  const ext3* K = c_g1 + 5 * t;
  const ext3 etp = c_eta[2 * t + 1];
#pragma unroll 1
  for (int X = 0; X < 2; X++) {
    uint64_t s0 = sv[0], s1 = sv[1], m0 = mv[0], m1 = mv[1];
    if (X == 1) {
      s0 = two ? gl_sub(gl_add(sv[2], sv[2]), sv[0]) : sv[2];
      s1 = two ? gl_sub(gl_add(sv[3], sv[3]), sv[1]) : sv[3];
      m0 = two ? gl_sub(gl_add(mv[2], mv[2]), mv[0]) : mv[2];
      m1 = two ? gl_sub(gl_add(mv[3], mv[3]), mv[1]) : mv[3];
    }
    u192 z[3] = {u192_zero(), u192_zero(), u192_zero()};
    lz_add(z, K[1], gl_add(s0, s1));
    lz_add(z, K[2], gl_add(m0, m1));
    lz_add(z, K[3], gl_mul(s0, s1));
    lz_add(z, K[4], gl_add(gl_mul(s0, m1), gl_mul(s1, m0)));
    lz_add(z, etp, gl_mul(m0, m1));
    const ext3 dg = e3_add(K[0], ext3{u192_reduce_lt32(z[0]), u192_reduce_lt32(z[1]), u192_reduce_lt32(z[2])});
    if (X == 0) G0 = e3_add(G0, dg);
    else G1 = e3_add(G1, dg);
  }
}

// KF = -1: any kind (switch per tree). KF = K_R or K_W: every tree of the batch
// is that kind, fixed at compile time, so no other kind's code is in it.
// Target 4 CTAs/SM (128 regs, 25% Hopper occ) on <0,0,0>, 3 CTAs/SM (168 regs,
// 18.75% occ, 0 spills) on remaining L <= 1 homogeneous kernels, and 2 CTAs/SM
// on L >= 2 or mixed KF == -1 to keep local spills at zero.
template <int L, bool WRITE, int KF>
__global__ __launch_bounds__(FT_TPB, (L == 0 && !WRITE && KF == K_R) ? 4 : ((L <= 1 && KF >= 0) ? 3 : 2))
void k_round_stream(int T, int tc, int i, uint64_t nY, const ext3* __restrict__ Wg,
                    const ext3* __restrict__ eqA, const ext3* __restrict__ eqB,
                    int abits, int xb, int split, ext3* part) {
  const bool two = xb == 2;
  const int t0 = blockIdx.y * tc, t1 = min(T, t0 + tc);
  __shared__ ext3 W[1 << FT_LS_MAX];
  // Stage F0, F1, A0 in shared memory for L >= 1 or K_W (reuses write buffer when WRITE).
  constexpr bool STAGE_NODES = (L >= 1) || (KF == K_W);
  constexpr unsigned STG_W = WRITE ? FT_SHW : (STAGE_NODES ? 19u : 1u);
  __shared__ uint64_t stg[FT_TPB * STG_W];
  uint64_t* sh = stg + ((WRITE || STAGE_NODES) ? (threadIdx.x & ~31u) * STG_W : 0u);
  uint64_t* sh_lane = sh + ((WRITE || STAGE_NODES) ? (threadIdx.x & 31u) * STG_W : 0u);
  const bool warp = WRITE && nY >= 32;  // warp-uniform: nY, grid stride multiples of 32
  if (threadIdx.x < (1u << i)) W[threadIdx.x] = Wg[threadIdx.x];
  __syncthreads();
  ext3 h0 = e3_zero(), h1 = e3_zero();
  const uint64_t amask = (1ull << abits) - 1;
  for (uint64_t y = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; y < nY;
       y += (uint64_t)gridDim.x * blockDim.x) {
    ext3 G0 = e3_zero(), G1 = e3_zero();
    for (int t = t0; t < t1; t++) {
      const TreeDev& d = c_tree[t];
      const int kind = KF >= 0 ? KF : d.kind;
      if constexpr (L == 0 && !WRITE) {
        if (i == 0 && kind != K_T) {
          if constexpr (KF >= 0) {
            g0<KF>(d, t, y, two, G0, G1);
          } else {
            if (kind == K_R || kind == K_W || kind == K_M || kind == K_Y)
              g0_dyn(d, kind, t, y, two, G0, G1);
            else
              __trap();
          }
          continue;
        }
      }
      if constexpr (L == 1 && !WRITE && (KF == K_R || KF < 0)) {
        if (i == 0 && kind == K_R) {
          g1r(d, t, y, two, G0, G1);
          continue;
        }
      }
      ext3 eq0 = e3_zero();
      if constexpr (L == 0 && (KF == K_W || KF < 0)) {
        if (kind == K_W && i > 0 && d.nq > 0) eq0 = eqm(d, 0, i + 2, y);
      } else if constexpr (L == 1 && (KF == K_W || KF < 0)) {
        if (kind == K_W && i > 0 && d.nq > 0) eq0 = eqm(d, 0, i + 3, y);
      }
      Node* o_direct = nullptr;
      if constexpr (WRITE) {
        if (!(warp && split))
          o_direct = split ? ((y & 1) ? c_dst2[t] : c_dst[t]) + 4 * (y >> 1) : c_dst[t] + 4 * y;
      }
      if constexpr (STAGE_NODES) {
#pragma unroll 1
        for (int X = 0; X < 2; X++) {
#pragma unroll 1
          for (int b = 0; b < 2; b++) {
            const int k = 2 * X + b;
            Node fk;
            if constexpr (KF >= 0) {
              fk = stream_f_one<KF, L>(d, t, y, i, W, k, eq0);
            } else {
              fk = stream_f_one_dyn<L>(d, kind, t, y, i, W, k, eq0);
            }
            if constexpr (WRITE) {
              if (warp && split) {
                sh_store_node(sh_lane + 6 * k, fk);
              } else {
                o_direct[k] = fk;
                if (k < 3) sh_store_node(sh_lane + 6 * k, fk);
              }
            } else {
              if (k < 3) sh_store_node(sh_lane + 6 * k, fk);
            }
            if (b == 1) {
              Node A0 = sh_load_node(sh_lane + (X == 0 ? 0 : 12));
              Node A1 = fk;
              if (X == 1) {
                const Node F0 = sh_load_node(sh_lane);
                const Node F1 = sh_load_node(sh_lane + 6);
                A0 = Node{atx(F0.p, A0.p, two), atx(F0.q, A0.q, two)};
                A1 = Node{atx(F1.p, A1.p, two), atx(F1.q, A1.q, two)};
              }
              const bool g1p = (L == 0) && (KF == K_R || (KF < 0 && kind == K_R));
              const ext3 dG = eval_g_one(A0, A1, c_eta[2 * t], c_eta[2 * t + 1], g1p);
              if (X == 0) G0 = e3_add(G0, dG);
              else G1 = e3_add(G1, dG);
            }
          }
        }
      } else {
        Node F0, F1;
#pragma unroll 1
        for (int X = 0; X < 2; X++) {
          Node A0, A1;
#pragma unroll 1
          for (int b = 0; b < 2; b++) {
            const int k = 2 * X + b;
            Node fk;
            if constexpr (KF >= 0) {
              fk = stream_f_one<KF, L>(d, t, y, i, W, k, eq0);
            } else {
              fk = stream_f_one_dyn<L>(d, kind, t, y, i, W, k, eq0);
            }
            if constexpr (WRITE) {
              if (warp && split) {
                sh_store_node(sh_lane + 6 * k, fk);
              } else {
                o_direct[k] = fk;
              }
            }
            if (b == 0) A0 = fk;
            else A1 = fk;
          }
          if (X == 0) {
            F0 = A0;
            F1 = A1;
          } else {
            A0 = Node{atx(F0.p, A0.p, two), atx(F0.q, A0.q, two)};
            A1 = Node{atx(F1.p, A1.p, two), atx(F1.q, A1.q, two)};
          }
          const bool g1p = (KF == K_R || (KF < 0 && kind == K_R));
          const ext3 dG = eval_g_one(A0, A1, c_eta[2 * t], c_eta[2 * t + 1], g1p);
          if (X == 0) G0 = e3_add(G0, dG);
          else G1 = e3_add(G1, dG);
        }
      }
      if constexpr (WRITE) {
        if (warp && split) {
          const uint64_t y0 = y & ~31ull;
          stage_out2_flush(c_dst[t] + 2 * y0, c_dst2[t] + 2 * y0, sh);
        }
      }
    }
    accum_h_pair(h0, h1, eqB[y >> abits], G0, G1);
  }
  // The grid has 2^k >= 2^abits threads, so y & amask is fixed per thread.
  const ext3 ea = eqA[(blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) & amask];
  scale_pair(h0, h1, ea);
  block_out(h0, h1, part);
}

// ---- per-round helpers on the device (no host work, no copy, no sync) -------
// Eq split tables of a round: eqA[x] = prod_{k<a} eq(z[k], bit k of x),
// eqB[x] = the same over z[a .. a+b-1]; 1 thread per entry of A, then B.
__global__ void k_eq2(const ext3* __restrict__ z, int a, int b, ext3* eqA, ext3* eqB) {
  const uint64_t na = 1ull << a, w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (w >= na + (1ull << b)) return;
  const bool lo = w < na;
  const uint64_t x = lo ? w : w - na;
  const int m = lo ? a : b;
  const ext3* zz = lo ? z : z + a;
  ext3 v = e3_one();
  for (int k = 0; k < m; k++) v = e3_mul(v, ((x >> k) & 1) ? zz[k] : e3_sub(e3_one(), zz[k]));
  (lo ? eqA : eqB)[x] = v;
}

// Inputs must be canonical (< p); bad = the lowest tree index with a value >= p.
__global__ void k_canon(const uint64_t* __restrict__ w, uint64_t n, int t, int* bad) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
       i += (uint64_t)gridDim.x * blockDim.x)
    if (w[i] >= GL_P) atomicMin(bad, t);
}

// Per-tree table pointers: dst[t] = base + t per (all null if base is null).
__global__ void k_ptrs(Node** dst, Node* base, uint64_t per, int T) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < T) dst[t] = base ? base + t * per : nullptr;
}

// Pack k leading nodes per tree contiguously (replaces strided cudaMemcpy2D).
__global__ void k_gather_nodes(const Node* __restrict__ base, uint64_t stride, int T, int k,
                               Node* __restrict__ out) {
  const int tot = T * k;
  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int t = idx / k;
    const int j = idx - t * k;
    out[idx] = base[(uint64_t)t * stride + (uint64_t)j];
  }
}

// Sum of the nb block partials per round value (1 block): out[0], out[1].
__global__ void k_sum2(const ext3* __restrict__ part, uint64_t nb, ext3* out) {
  ext3 s0 = e3_zero(), s1 = e3_zero();
  for (uint64_t b = threadIdx.x; b < nb; b += blockDim.x) {
    s0 = e3_add(s0, part[2 * b]);
    s1 = e3_add(s1, part[2 * b + 1]);
  }
  block_out(s0, s1, out);
}

// Persistent pinned staging buffer for e1ft H2D/D2H (wiped on exit and call end).
static constexpr size_t kFtPinTotal = (size_t)2 << 20;
static constexpr size_t kFtPinSumOff = 64;
static constexpr size_t kFtPinRingCap = kFtPinTotal - kFtPinSumOff;
static uint8_t* g_ft_pin_buf = nullptr;
static bool g_ft_pin_hooked = false;
static void ft_pin_wipe(void* p, size_t n) {
  volatile uint64_t* q64 = (volatile uint64_t*)p;
  const size_t w = n / 8;
  for (size_t i = 0; i < w; i++) q64[i] = 0;
  volatile uint8_t* q8 = (volatile uint8_t*)p;
  for (size_t i = w * 8; i < n; i++) q8[i] = 0;
}
static int ft_pin_advise(void* p, size_t bytes) {
  const long pg = sysconf(_SC_PAGESIZE);
  if (pg <= 0) return -1;
  const uintptr_t m = (uintptr_t)pg - 1;
  const uintptr_t b = (uintptr_t)p & ~m, e = ((uintptr_t)p + bytes + m) & ~m;
  if (madvise((void*)b, e - b, MADV_DONTFORK) != 0) return -1;
  return madvise((void*)b, e - b, MADV_DONTDUMP) != 0 ? -1 : 0;
}
static void ft_pin_at_exit() {
  if (g_ft_pin_buf) {
    ft_pin_wipe(g_ft_pin_buf, kFtPinTotal);
    (void)cudaFreeHost(g_ft_pin_buf);
    g_ft_pin_buf = nullptr;
  }
}

// ---- host: memory accounting (allocator counters + cudaMemGetInfo) ---------
struct Mem {
  size_t live = 0, peak = 0, in_live = 0, base_used = 0, peak_used = 0, total = 0;
  ext3* sum_pin = nullptr;
  uint8_t* h_pin = nullptr;
  size_t pin_off = 0, pin_hi = 0;
  void ensure_sum_pin() {
    if (!g_ft_pin_buf) {
      if (cudaHostAlloc((void**)&g_ft_pin_buf, kFtPinTotal, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        g_ft_pin_buf = nullptr;
      } else if (ft_pin_advise(g_ft_pin_buf, kFtPinTotal) != 0) {
        (void)cudaFreeHost(g_ft_pin_buf);
        g_ft_pin_buf = nullptr;
      } else if (!g_ft_pin_hooked) {
        g_ft_pin_hooked = true;
        (void)atexit(ft_pin_at_exit);
      }
    }
    if (g_ft_pin_buf) {
      sum_pin = (ext3*)g_ft_pin_buf;
      h_pin = g_ft_pin_buf + kFtPinSumOff;
    } else {
      sum_pin = nullptr;
      h_pin = nullptr;
    }
    pin_off = 0;
    pin_hi = 0;
  }
  void reset_pin() { pin_off = 0; }
  void release_sum_pin() {
    if (g_ft_pin_buf) {
      (void)cudaStreamSynchronize(cudaStreamPerThread);
      ft_pin_wipe(g_ft_pin_buf, kFtPinSumOff + pin_hi);
    }
    sum_pin = nullptr;
    h_pin = nullptr;
    pin_off = 0;
    pin_hi = 0;
  }
  void sample() {
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    total = t;
    if (t - f > peak_used) peak_used = t - f;
  }
  void* alloc(size_t b, bool input = false) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, b);
#ifdef FT_NO_MAIN
    if (e == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      FT_DIE(7);  // out of device memory
    }
#endif
    CK(e);
    if (input) in_live += b;
    else {
      live += b;
      if (live > peak) {
        peak = live;
        static const bool prof_mem = (getenv("ZKML_PROFILE") != nullptr && getenv("ZKML_PROFILE")[0] == '1');
        if (prof_mem && b >= ((size_t)1 << 20)) sample();
      }
    }
    static const bool prof_mem_big = (getenv("ZKML_PROFILE") != nullptr && getenv("ZKML_PROFILE")[0] == '1');
    if (prof_mem_big && b >= ((size_t)16 << 20)) sample();
    return p;
  }
  void release(void* p, size_t b) {
    if (!p) return;
    CK(cudaFree(p));
    live -= b;
  }
  void release_scrubbed(void* p, size_t b, cudaStream_t s) {
    if (!p) return;
    if (b <= ((size_t)2 << 20)) { release(p, b); return; }
#ifdef ZKML_DEVPOOL_H
    CK((cudaError_t)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, s));
#else
    (void)s;
    CK(cudaFree(p));
#endif
    live -= b;
  }
} g_mem;

// ---- host: transcript (spec 2.2, harness init) -------------------------------
static const char* CTX_INIT = "fasr-zkml 2026-11-06 spec-v1 transcript init";
static const char* CTX_ABS = "fasr-zkml 2026-11-06 spec-v1 transcript absorb";
static const char* CTX_CH = "fasr-zkml 2026-11-06 spec-v1 transcript challenge";
static const char* CTX_RAT = "fasr-zkml 2026-11-06 spec-v1 transcript ratchet";

typedef std::vector<uint8_t> Bytes;
static void put_u(Bytes& b, uint64_t v, int n) {
  for (int i = 0; i < n; i++) b.push_back((uint8_t)(v >> (8 * i)));
}
static void put_e(Bytes& b, ext3 a) {
  uint8_t t[24];
  e3_store_le(a, t);
  b.insert(b.end(), t, t + 24);
}
static void dk(const char* ctx, const Bytes& m, uint8_t out[32]) {
  b3_derive_key((const uint8_t*)ctx, strlen(ctx), m.data(), m.size(), out, 32);
}

struct Transcript {
  uint8_t s[32];
  uint64_t idx = 0;
  Bytes head(uint8_t kind, const char* tag, uint64_t len) {
    Bytes m(s, s + 32);
    m.push_back(kind);
    m.push_back((uint8_t)strlen(tag));
    m.insert(m.end(), tag, tag + strlen(tag));
    put_u(m, len, 8);
    return m;
  }
  void init(const std::string& cfg) {
    const char* L = "fasr-cuda ft harness v1";
    Bytes m{'F', 'A', 'S', 'R', 'Z', 'K', 'M', 'L'};
    put_u(m, 1, 4);
    put_u(m, 3, 4);
    put_u(m, strlen(L), 8);
    m.insert(m.end(), L, L + strlen(L));
    m.push_back(0);
    put_u(m, EXT3_FIELD_ID, 4);
    for (int i = 0; i < 32; i++) m.push_back(0);
    dk(CTX_INIT, m, s);
    absorb("hx/config", Bytes(cfg.begin(), cfg.end()));
  }
  void absorb(const char* tag, const Bytes& pl) {
    Bytes m = head(0xA5, tag, pl.size());
    m.insert(m.end(), pl.begin(), pl.end());
    dk(CTX_ABS, m, s);
  }
  ext3 challenge(const char* tag) {
    uint64_t c[3];
    for (int i = 0; i < 3; i++) {
      Bytes m = head(0x5A, tag, 0);
      put_u(m, idx, 8);
      put_u(m, (uint64_t)i, 4);
      uint8_t d[32];
      dk(CTX_CH, m, d);
      uint64_t w[4] = {0, 0, 0, 0};
      for (int k = 0; k < 32; k++) w[k / 8] |= (uint64_t)d[k] << (8 * (k % 8));
      uint64_t r = gl_canon(w[3]);
      for (int k = 2; k >= 0; k--) r = gl_reduce(r, w[k]);
      c[i] = r;
    }
    Bytes m = head(0x5A, tag, 0);
    put_u(m, idx, 8);
    dk(CTX_RAT, m, s);
    idx++;
    return ext3{c[0], c[1], c[2]};
  }
};

// ---- host: config, generator, small field helpers ---------------------------
struct SplitMix {
  uint64_t s;
  uint64_t next() {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  ext3 ext() {
    uint64_t a = next() % GL_P;
    uint64_t b = next() % GL_P;
    uint64_t c = next() % GL_P;
    return ext3{a, b, c};
  }
};

struct TreeHost {
  int kind, b = 0, nq = 0;
  std::vector<int> w;  // T: widths
};

static void refuse(const char* why) {
  printf("CONFIG_REFUSED %s\n", why);
  exit(2);
}

static void parse(const std::string& cfg, int& n, uint64_t& seed, std::vector<TreeHost>& tr) {
  unsigned long long sd;
  int nn, off = 0;
  if (sscanf(cfg.c_str(), "n=%d;seed=%llu;trees=%n", &nn, &sd, &off) != 2 || off == 0)
    refuse("syntax");
  if (nn < g_ls + 2 || nn > 30) refuse("n_range");
  n = nn;
  seed = sd;
  std::string rest = cfg.substr(off);
  bool table_seen = false;
  size_t p = 0;
  while (p <= rest.size()) {
    size_t q = rest.find(',', p);
    if (q == std::string::npos) q = rest.size();
    std::string tok = rest.substr(p, q - p);
    if (tok.empty()) refuse("empty_token");
    TreeHost t;
    char k = tok[0];
    if (k == 'T') {  // T, or T<b1>.<b2>... strictly descending, each in [1, n - 2]
      t.kind = K_T;
      size_t a = 1;
      while (a < tok.size()) {
        size_t e = tok.find('.', a);
        if (e == std::string::npos) e = tok.size();
        const std::string ws = tok.substr(a, e - a);
        if (ws.empty() || ws.size() > 2 || (ws.size() > 1 && ws[0] == '0') ||
            ws.find_first_not_of("0123456789") != std::string::npos)
          refuse("table_width");
        const int b = atoi(ws.c_str());
        if (b < 1 || b > nn - 2 || (!t.w.empty() && b >= t.w.back())) refuse("table_width");
        t.w.push_back(b);
        if (e == tok.size()) break;
        a = e + 1;
        if (a == tok.size()) refuse("table_width");
      }
      if ((int)t.w.size() > FT_TWMAX) refuse("table_width");
      table_seen = true;
      tr.push_back(t);
      p = q + 1;
      continue;
    }
    int v = tok.size() > 1 ? atoi(tok.c_str() + 1) : 0;
    if (tok.size() > 1 && std::to_string(v) != tok.substr(1)) refuse("token");
    if (k == 'R') {
      if (v < 1 || v > 32) refuse("range_width");
      t.kind = K_R; t.b = v;
    } else if (k == 'W') {
      if (v < 1 || v > 4) refuse("points");
      t.kind = K_W; t.nq = v;
    } else if (k == 'M' && tok.size() == 1) {
      t.kind = K_M;
    } else if (k == 'Y' && tok.size() == 1) {
      t.kind = K_Y;
    } else {
      refuse("token");
    }
    bool table = t.kind == K_M || t.kind == K_Y;
    if (!table && table_seen) refuse("witness_before_table");
    table_seen |= table;
    tr.push_back(t);
    p = q + 1;
  }
  if (tr.empty() || tr.size() > FT_MAXT) refuse("tree_count");
}

// eq table over coords z[0..m-1]: T[w] = prod_k eq(z_k, bit k of w), times sc.
static std::vector<ext3> eq_table(const ext3* z, int m, ext3 sc) {
  std::vector<ext3> t(1, sc);
  for (int k = 0; k < m; k++) {
    size_t sz = t.size();
    t.resize(2 * sz);
    ext3 one_m = e3_sub(e3_one(), z[k]);
    for (size_t w = 0; w < sz; w++) {
      ext3 v = t[w];
      t[w] = e3_mul(v, one_m);
      t[w + sz] = e3_mul(v, z[k]);
    }
  }
  return t;
}

static ext3 eq1(ext3 z, ext3 x) {  // z x + (1 - z)(1 - x)
  return e3_add(e3_mul(z, x), e3_mul(e3_sub(e3_one(), z), e3_sub(e3_one(), x)));
}

// s(r) from s(0..3) by Lagrange on {0, 1, 2, 3}.
static ext3 lagrange4(const ext3 s[4], ext3 r) {
  ext3 d[4];
  for (int k = 0; k < 4; k++) d[k] = e3_sub(r, e3_from_base(k));
  const uint64_t inv6 = gl_inv(6), inv2 = gl_inv(2);
  ext3 l0 = e3_scale(e3_mul(e3_mul(d[1], d[2]), d[3]), gl_neg(inv6));
  ext3 l1 = e3_scale(e3_mul(e3_mul(d[0], d[2]), d[3]), inv2);
  ext3 l2 = e3_scale(e3_mul(e3_mul(d[0], d[1]), d[3]), gl_neg(inv2));
  ext3 l3 = e3_scale(e3_mul(e3_mul(d[0], d[1]), d[2]), inv6);
  ext3 o = e3_mul(s[0], l0);
  o = e3_add(o, e3_mul(s[1], l1));
  o = e3_add(o, e3_mul(s[2], l2));
  return e3_add(o, e3_mul(s[3], l3));
}

static std::string hexb(const Bytes& b) {
  static const char* H = "0123456789abcdef";
  std::string o;
  o.reserve(2 * b.size());
  for (uint8_t c : b) {
    o.push_back(H[c >> 4]);
    o.push_back(H[c & 15]);
  }
  return o;
}

static int g_blocks_cap = 1024;
static uint64_t nblocks(uint64_t items) {
  uint64_t b = (items + FT_TPB - 1) / FT_TPB;
  return b < (uint64_t)g_blocks_cap ? (b ? b : 1) : (uint64_t)g_blocks_cap;
}
// Round grids: a power of 2 blocks, at most FT_RBLK, so 2^k threads >= 2^abits
// (abits <= 14 < log2(FT_RBLK x FT_TPB)) and y & amask is fixed per thread.
#define FT_RBLK 2048
static uint64_t rblocks(uint64_t items) {
  uint64_t b = 1;
  while (b < FT_RBLK && b * FT_TPB < items) b <<= 1;
  return b;
}

// Round grid: x = rblocks(nY) (power of 2), y = tree chunks of tc trees, with
// x * y <= FT_RBLK blocks; big rounds keep y = 1 (1 chunk of all T trees).
struct RGrid {
  dim3 g;
  int tc;
  uint64_t nb;
};
static RGrid rgrid(uint64_t nY, int T, int abits) {
  const uint64_t bx = rblocks(nY);
  uint64_t by = FT_RBLK / bx;
  if (by > (uint64_t)T) by = T;
  if (by < 1) by = 1;
  const int tc = (int)((T + by - 1) / by);
  by = (T + tc - 1) / tc;
  if (((bx * FT_TPB) & ((1ull << abits) - 1)) != 0) {
    fprintf(stderr, "GRID_ABITS bx=%llu abits=%d\n", (unsigned long long)bx, abits);
    FT_DIE(6);
  }
  return RGrid{dim3((unsigned)bx, (unsigned)by), tc, bx * by};
}

static bool g_all_r = false;  // every tree of the batch is R: R-only kernels
static bool g_all_w = false;  // every tree of the batch is W: W-only kernels
template <int L>
static void launch_stream_l(bool write, int T, int i, uint64_t nY, const ext3* W, const ext3* eA,
                            const ext3* eB, int abits, int xb, int split, ext3* part,
                            const RGrid& rg) {
  if (g_all_r) {
    if (write)
      k_round_stream<L, true, K_R><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
    else
      k_round_stream<L, false, K_R><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
  } else if (g_all_w) {
    if (write)
      k_round_stream<L, true, K_W><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
    else
      k_round_stream<L, false, K_W><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
  } else {
    if (write)
      k_round_stream<L, true, -1><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
    else
      k_round_stream<L, false, -1><<<rg.g, FT_TPB>>>(T, rg.tc, i, nY, W, eA, eB, abits, xb, split, part);
  }
}
static void launch_stream(int L, bool write, int T, int i, uint64_t nY, const ext3* W,
                          const ext3* eA, const ext3* eB, int abits, int xb, int split,
                          ext3* part, const RGrid& rg) {
  switch (L) {
    case 0: launch_stream_l<0>(write, T, i, nY, W, eA, eB, abits, xb, split, part, rg); break;
    case 1: launch_stream_l<1>(write, T, i, nY, W, eA, eB, abits, xb, split, part, rg); break;
    case 2: launch_stream_l<2>(write, T, i, nY, W, eA, eB, abits, xb, split, part, rg); break;
    case 3: launch_stream_l<3>(write, T, i, nY, W, eA, eB, abits, xb, split, part, rg); break;
    default: launch_stream_l<4>(write, T, i, nY, W, eA, eB, abits, xb, split, part, rg); break;
  }
}
// Sum of the block partials per round value on the device; 1 copy of 48 B.
// d_sum is the spare tail of the partials buffer (nb <= FT_RBLK <= maxblk).
static void sum_parts(const ext3* d_part, ext3* d_sum, uint64_t nb, ext3 out[2]) {
  CK(cudaGetLastError());
  k_sum2<<<1, FT_TPB>>>(d_part, nb, d_sum);
  if (g_mem.sum_pin) {
    CK(cudaMemcpyAsync(g_mem.sum_pin, d_sum, 2 * sizeof(ext3), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    out[0] = g_mem.sum_pin[0];
    out[1] = g_mem.sum_pin[1];
    g_mem.reset_pin();
  } else {
    CK(cudaMemcpy(out, d_sum, 2 * sizeof(ext3), cudaMemcpyDeviceToHost));
  }
}

template <int LS>
static void launch_build_ls(int kind, int t, Node* out, uint64_t nodes) {
  switch (kind) {
    case K_R: k_build<K_R, LS><<<nblocks(nodes), FT_TPB>>>(t, out, nodes); break;
    case K_W: k_build<K_W, LS><<<nblocks(nodes), FT_TPB>>>(t, out, nodes); break;
    case K_M: k_build<K_M, LS><<<nblocks(nodes), FT_TPB>>>(t, out, nodes); break;
    case K_Y: k_build<K_Y, LS><<<nblocks(nodes), FT_TPB>>>(t, out, nodes); break;
    case K_T: k_build<K_T, LS><<<nblocks(nodes), FT_TPB>>>(t, out, nodes); break;
    default: fprintf(stderr, "BAD_KIND %d\n", kind); FT_DIE(6);
  }
}
static void launch_build(int kind, int t, Node* out, uint64_t nodes) {
  switch (g_ls) {
    case 2: launch_build_ls<2>(kind, t, out, nodes); break;
    case 3: launch_build_ls<3>(kind, t, out, nodes); break;
    case 4: launch_build_ls<4>(kind, t, out, nodes); break;
    default: launch_build_ls<5>(kind, t, out, nodes); break;
  }
}

#ifndef FT_NO_MAIN
int main(int argc, char** argv) {
  if (argc != 3 || strcmp(argv[1], "prove") != 0) {
    fprintf(stderr, "usage: ft_gpu prove '<config>'\n");
    return 2;
  }
  const std::string cfg = argv[2];
  if (const char* e = getenv("FT_LS")) {
    char* end = nullptr;
    long v = strtol(e, &end, 10);
    if (!*e || *end || v < FT_LS_MIN || v > FT_LS_MAX) {
      fprintf(stderr, "FT_LS must be in [%d, %d]\n", FT_LS_MIN, FT_LS_MAX);
      return 2;
    }
    g_ls = (int)v;
  }
  const int LS = g_ls;
  int n;
  uint64_t seed;
  std::vector<TreeHost> tr;
  parse(cfg, n, seed, tr);
  const int T = (int)tr.size();
  g_all_r = true;
  for (const TreeHost& h : tr) g_all_r = g_all_r && h.kind == K_R;
  g_all_w = true;
  for (const TreeHost& h : tr) g_all_w = g_all_w && h.kind == K_W;
  const uint64_t N = 1ull << n;
  const bool selfcheck = getenv("FT_SELFCHECK") != nullptr;
  const bool force_h1 = getenv("FT_FORCE_H1") != nullptr;

  int dev = 0, sms = 0;
  CK(cudaSetDevice(dev));
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  g_blocks_cap = 8 * sms;
  CK(cudaFree(0));
  {
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    g_mem.base_used = t - f;
  }

  // Inputs (section 3 of the contract), uploaded as resident witness columns.
  const int lobits = n / 2;
  // Level-m eq split of r_q[m..n-1]: lo = the next max(lobits - m, 0) coords.
  int elb[FT_MM] = {0}, eoff[FT_MM] = {0}, hoff[FT_MM] = {0};
  size_t elo_len = 0, ehi_len = 0;
  for (int m = 0; m < FT_MM && m <= n; m++) {
    elb[m] = lobits > m ? lobits - m : 0;
    eoff[m] = (int)elo_len;
    elo_len += (size_t)1 << elb[m];
    hoff[m] = (int)ehi_len;
    if (m > lobits) ehi_len += (size_t)1 << (n - m);
  }
  // Refusal tests only: FT_PLANT_NONCANON=t puts p in tree t's column,
  // FT_PLANT_ZERO_ROOT=t sets Q_t = 0 at the roots.
  const int plant_nc = getenv("FT_PLANT_NONCANON") ? atoi(getenv("FT_PLANT_NONCANON")) : -1;
  const uint64_t plant_at = getenv("FT_PLANT_NONCANON_AT") ? strtoull(getenv("FT_PLANT_NONCANON_AT"), nullptr, 10) : 0;
  const int plant_zr = getenv("FT_PLANT_ZERO_ROOT") ? atoi(getenv("FT_PLANT_ZERO_ROOT")) : -1;
  std::vector<TreeDev> hd(T);
  std::vector<std::vector<ext3>> hpts(T);  // W points r_q, n coords each
  bool any_w = false;
  std::vector<void*> in_ptrs;
  for (int t = 0; t < T; t++) {
    SplitMix g{seed ^ (0xD1B54A32D192ED03ULL * (uint64_t)(t + 1))};
    TreeDev& d = hd[t];
    memset(&d, 0, sizeof(d));
    d.kind = tr[t].kind;
    d.nq = tr[t].nq;
    ext3 gamma = g.ext();
    d.c = gamma;
    std::vector<ext3> beta, pts;
    if (d.kind == K_R) {
      ext3 mu = g.ext();
      d.c = e3_sub(gamma, e3_scale(mu, (uint64_t)tr[t].b));
    } else if (d.kind == K_T) {
      const ext3 mu = g.ext();
      d.rt = n - 1;
      d.nw = (int)tr[t].w.size();
      d.ct[0] = e3_sub(gamma, e3_scale(mu, (uint64_t)d.rt));
      uint64_t cur = 0;
      for (int k = 0; k < d.nw; k++) {
        const uint64_t sz = 1ull << tr[t].w[k];
        cur = (cur + sz - 1) & ~(sz - 1);
        d.wb[k] = tr[t].w[k];
        d.woff[k] = cur;
        d.ct[k + 1] = e3_sub(gamma, e3_scale(mu, (uint64_t)tr[t].w[k]));
        cur += sz;
      }
    } else if (d.kind == K_W) {
      for (int q = 0; q < d.nq; q++) beta.push_back(g.ext());
      for (int q = 0; q < d.nq; q++)
        for (int k = 0; k < n; k++) pts.push_back(g.ext());
      hpts[t] = pts;
      any_w = true;
    }
    d.c2x = e3_add(d.c, d.c);
    d.csq = e3_mul(d.c, d.c);
    {  // pair2r: k2 = {2AB, -(Ac + B), A, B^2, -Bc, c^2, -c} with A = 2c, B = c^2
      const ext3 A = d.c2x, B = d.csq, AB = e3_mul(A, B);
      d.k2[0] = e3_add(AB, AB);
      d.k2[1] = e3_neg(e3_add(e3_mul(A, d.c), B));
      d.k2[2] = A;
      d.k2[3] = e3_mul(B, B);
      d.k2[4] = e3_neg(e3_mul(B, d.c));
      d.k2[5] = B;
      d.k2[6] = e3_neg(d.c);
      d.k2[7] = e3_zero();
    }
    if (d.kind == K_Y) {
      std::vector<ext3> y(N);
      for (uint64_t x = 0; x < N; x++) y[x] = g.ext();
      if (t == plant_nc && plant_at < N) y[plant_at].c2 = GL_P;
      ext3* dy = (ext3*)g_mem.alloc(N * sizeof(ext3), true);
      CK(cudaMemcpy(dy, y.data(), N * sizeof(ext3), cudaMemcpyHostToDevice));
      d.ycol = dy;
      in_ptrs.push_back(dy);
    } else {
      std::vector<uint64_t> col(N);
      const uint64_t mask = d.kind == K_R ? (tr[t].b == 64 ? ~0ull : (1ull << tr[t].b) - 1)
                                          : (1ull << 20) - 1;
      for (uint64_t x = 0; x < N; x++) {
        uint64_t v = g.next();
        col[x] = (d.kind == K_M || d.kind == K_T) ? v % GL_P : (v & mask);
      }
      if (t == plant_nc && plant_at < N) col[plant_at] = GL_P;
      uint64_t* dc = (uint64_t*)g_mem.alloc(N * 8, true);
      CK(cudaMemcpy(dc, col.data(), N * 8, cudaMemcpyHostToDevice));
      d.col = dc;
      in_ptrs.push_back(dc);
    }
    for (int q = 0; q < d.nq; q++) {
      std::vector<ext3> lo = eq_table(&pts[q * n], lobits, e3_one());
      std::vector<ext3> hi = eq_table(&pts[q * n + lobits], n - lobits, beta[q]);
      ext3* dl = (ext3*)g_mem.alloc(lo.size() * sizeof(ext3), true);
      ext3* dh = (ext3*)g_mem.alloc(hi.size() * sizeof(ext3), true);
      CK(cudaMemcpy(dl, lo.data(), lo.size() * sizeof(ext3), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dh, hi.data(), hi.size() * sizeof(ext3), cudaMemcpyHostToDevice));
      d.eqlo[q] = dl;
      d.eqhi[q] = dh;
      in_ptrs.push_back(dl);
      in_ptrs.push_back(dh);
      std::vector<ext3> el, eh;
      for (int m = 0; m < FT_MM && m <= n; m++) {
        std::vector<ext3> a = eq_table(&pts[q * n + m], elb[m], e3_one());
        el.insert(el.end(), a.begin(), a.end());
        if (m > lobits) {
          std::vector<ext3> b = eq_table(&pts[q * n + m], n - m, beta[q]);
          eh.insert(eh.end(), b.begin(), b.end());
        }
      }
      ext3* de = (ext3*)g_mem.alloc(el.size() * sizeof(ext3), true);
      CK(cudaMemcpy(de, el.data(), el.size() * sizeof(ext3), cudaMemcpyHostToDevice));
      d.elo[q] = de;
      in_ptrs.push_back(de);
      if (!eh.empty()) {
        ext3* dh2 = (ext3*)g_mem.alloc(eh.size() * sizeof(ext3), true);
        CK(cudaMemcpy(dh2, eh.data(), eh.size() * sizeof(ext3), cudaMemcpyHostToDevice));
        d.ehi[q] = dh2;
        in_ptrs.push_back(dh2);
      }
    }
    if (d.kind == K_W) {
      // wfix: c^3, -c^2; per point q at 2 + 16 q: c^2 w_x, c w_x, -w_x (x = 0..3),
      // then -(1 - r_q0), -r_q0. w_x = eq(r_q0, bit 0 of x) eq(r_q1, bit 1 of x).
      std::vector<ext3> wf(2 + 16 * d.nq, e3_zero());
      wf[0] = e3_mul(d.csq, d.c);
      wf[1] = e3_neg(d.csq);
      for (int q = 0; q < d.nq; q++) {
        const ext3 r0 = pts[q * n], r1 = pts[q * n + 1];
        for (int x = 0; x < 4; x++) {
          const ext3 w = e3_mul((x & 1) ? r0 : e3_sub(e3_one(), r0), (x & 2) ? r1 : e3_sub(e3_one(), r1));
          wf[2 + 16 * q + x] = e3_mul(d.csq, w);
          wf[2 + 16 * q + 4 + x] = e3_mul(d.c, w);
          wf[2 + 16 * q + 8 + x] = e3_neg(w);
        }
        wf[2 + 16 * q + 12] = e3_neg(e3_sub(e3_one(), r0));
        wf[2 + 16 * q + 13] = e3_neg(r0);
      }
      ext3* dw = (ext3*)g_mem.alloc(wf.size() * sizeof(ext3), true);
      CK(cudaMemcpy(dw, wf.data(), wf.size() * sizeof(ext3), cudaMemcpyHostToDevice));
      d.wfix = dw;
      in_ptrs.push_back(dw);
    }
  }
  // Per-tree device arrays (descriptors; counted with the inputs, O(T) bytes).
  auto dalloc = [&](size_t b) {
    void* p = g_mem.alloc(b, true);
    in_ptrs.push_back(p);
    return p;
  };
  {
    int* d_bad = (int*)dalloc(sizeof(int));
    const int none = T;
    CK(cudaMemcpy(d_bad, &none, sizeof(int), cudaMemcpyHostToDevice));
    for (int t = 0; t < T; t++) {
      if (hd[t].kind == K_Y)
        k_canon<<<nblocks(3 * N), FT_TPB>>>((const uint64_t*)hd[t].ycol, 3 * N, t, d_bad);
      else
        k_canon<<<nblocks(N), FT_TPB>>>(hd[t].col, N, t, d_bad);
    }
    int bad = T;
    CK(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost));
    if (bad < T) {
      printf("REFUSE noncanonical_column %d\n", bad);
      return 3;
    }
  }
  TreeDev* d_tree = (TreeDev*)dalloc(sizeof(TreeDev) * T);
  CK(cudaMemcpy(d_tree, hd.data(), sizeof(TreeDev) * T, cudaMemcpyHostToDevice));
  ext3* d_eta = (ext3*)dalloc(sizeof(ext3) * 2 * T);
  ext3* d_kA = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_kS = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_kP = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_g1 = (ext3*)dalloc(sizeof(ext3) * 5 * T);
  Node** d_src = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_src2 = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_dst = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_dst2 = (Node**)dalloc(sizeof(Node*) * T);
  ext3* d_wr = (ext3*)dalloc(sizeof(ext3) * 4 * FT_WRS * T);
  CK(cudaMemcpyToSymbol(c_wr, &d_wr, sizeof(d_wr)));
  CK(cudaMemcpyToSymbol(c_tree, &d_tree, sizeof(d_tree)));
  CK(cudaMemcpyToSymbol(c_eta, &d_eta, sizeof(d_eta)));
  CK(cudaMemcpyToSymbol(c_kA, &d_kA, sizeof(d_kA)));
  CK(cudaMemcpyToSymbol(c_kS, &d_kS, sizeof(d_kS)));
  CK(cudaMemcpyToSymbol(c_kP, &d_kP, sizeof(d_kP)));
  CK(cudaMemcpyToSymbol(c_g1, &d_g1, sizeof(d_g1)));
  CK(cudaMemcpyToSymbol(c_src, &d_src, sizeof(d_src)));
  CK(cudaMemcpyToSymbol(c_src2, &d_src2, sizeof(d_src2)));
  CK(cudaMemcpyToSymbol(c_dst, &d_dst, sizeof(d_dst)));
  CK(cudaMemcpyToSymbol(c_dst2, &d_dst2, sizeof(d_dst2)));
  CK(cudaMemcpyToSymbol(c_lobits, &lobits, sizeof(int)));
  CK(cudaMemcpyToSymbol(c_elb, elb, sizeof(elb)));
  CK(cudaMemcpyToSymbol(c_eoff, eoff, sizeof(eoff)));
  CK(cudaMemcpyToSymbol(c_hoff, hoff, sizeof(hoff)));
  g_mem.sample();
  const size_t used_after_inputs = g_mem.peak_used;
  g_mem.peak_used = 0;

  // Small work buffers (counted in the FT working set).
  const uint64_t maxblk = (uint64_t)(g_blocks_cap > FT_RBLK ? g_blocks_cap : FT_RBLK);
  ext3* d_part = (ext3*)g_mem.alloc(3 * maxblk * sizeof(ext3));
  const size_t eqcap = (size_t)1 << ((n + 1) / 2);
  ext3* d_eqA = (ext3*)g_mem.alloc(eqcap * sizeof(ext3));
  ext3* d_eqB = (ext3*)g_mem.alloc(eqcap * sizeof(ext3));
  ext3* d_W = (ext3*)g_mem.alloc((1 << FT_LS_MAX) * sizeof(ext3));
  // Spare tail of the partials buffer: the 2 round sums, then the layer's z.
  ext3* d_sum = d_part + 2 * maxblk;
  ext3* d_z = d_sum + 2;
  static_assert(FT_RBLK >= 2 + 30, "z (n <= 30) must fit the partials tail");

  // FT_TIME=1 (bench box only): wall ms per phase on stderr; stdout unchanged.
  const bool timing = getenv("FT_TIME") != nullptr;
  cudaEvent_t ev0, ev1;
  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  auto tmark = [&]() { if (timing) CK(cudaEventRecord(ev0)); };
  auto tprint = [&](const char* what, int lvl) {
    if (!timing) return;
    float ms = 0;
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    fprintf(stderr, "TIME %s %d ms=%.3f\n", what, lvl, ms);
  };
  tmark();
  // Build: level LS from virtual leaves, then levels LS+1 .. n. Each level of
  // all T trees is 1 buffer (tree t at t x 2^(n-l) nodes).
  std::vector<Node*> lvlb(n + 1, nullptr);
  auto lvl_nodes = [&](int l) { return (size_t)(N >> l); };
  auto lvl_all = [&](int l) { return (size_t)T * lvl_nodes(l) * sizeof(Node); };
  lvlb[LS] = (Node*)g_mem.alloc(lvl_all(LS));
  for (int t = 0; t < T; t++) {
    launch_build(tr[t].kind, t, lvlb[LS] + t * lvl_nodes(LS), lvl_nodes(LS));
    CK(cudaGetLastError());
  }
  for (int l = LS + 1; l <= n; l++) {
    lvlb[l] = (Node*)g_mem.alloc(lvl_all(l));
    const uint64_t m = (uint64_t)T * lvl_nodes(l);  // a pair never spans 2 trees
    k_merge<<<nblocks(m), FT_TPB>>>(lvlb[l - 1], lvlb[l], m);
    CK(cudaGetLastError());
  }
  CK(cudaDeviceSynchronize());
  tprint("build", LS);
  g_mem.sample();
  const size_t build_end_live = g_mem.live;

  Transcript tx;
  tx.init(cfg);

  std::vector<ext3> P(T), Q(T);
  {
    std::vector<Node> rt(T);
    CK(cudaMemcpy(rt.data(), lvlb[n], T * sizeof(Node), cudaMemcpyDeviceToHost));
    if (plant_zr >= 0 && plant_zr < T) rt[plant_zr].q = e3_zero();
    Bytes pl;
    for (int t = 0; t < T; t++) {
      P[t] = rt[t].p;
      Q[t] = rt[t].q;
      put_e(pl, rt[t].p);
      put_e(pl, rt[t].q);
    }
    tx.absorb("ft/roots", pl);
    for (int t = 0; t < T; t++)
      if (e3_eq(Q[t], e3_zero())) {  // the log is this line only (contract 7.1)
        printf("REFUSE zero_root %d\n", t);
        return 3;
      }
    printf("FTH1 n=%d T=%d cfg=%s\n", n, T, cfg.c_str());
    printf("roots %s\n", hexb(pl).c_str());
    g_mem.release(lvlb[n], lvl_all(n));
    lvlb[n] = nullptr;
  }

  // The current table of every tree: tabb + t x tabn (a split table also has
  // its odd half at tab2b + t x tabn).
  std::vector<ext3> z;  // z_j, coordinate 0 = variable 0
  // A fold writes into the other buffer of a ping-pong pair (tabb, altb) or,
  // for a split source, in place; buffers live until the layer ends.
  Node *tabb = nullptr, *tab2b = nullptr, *altb = nullptr;
  size_t tabn = 0, altcap = 0;  // nodes per tree
  int tab_split = 0;
  std::vector<std::pair<Node*, size_t>> lay_bufs;  // this layer's buffers, bytes
  auto lay_alloc = [&](size_t per) {
    Node* p = (Node*)g_mem.alloc((size_t)T * per * sizeof(Node));
    lay_bufs.push_back({p, (size_t)T * per * sizeof(Node)});
    return p;
  };
  auto upl = [&](Node** dst, Node* base, size_t per) {
    k_ptrs<<<(T + FT_TPB - 1) / FT_TPB, FT_TPB>>>(dst, base, per, T);
  };
  std::vector<ext3> eta(2 * T), g1(5 * T), kA(T), kS(T), kP(T);
  std::vector<ext3> wr(4 * FT_WRS * (size_t)T, e3_zero());
  // W leaf-layer constants for round i (layer eta, challenges r[0..i-1]).
  auto upload_wr = [&](int i, const std::vector<ext3>& r) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      const ext3 e = eta[2 * t], ec = e3_mul(e, hd[t].c);
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        if (i == 0) {
          const ext3 n0 = e3_sub(e3_one(), rq[0]), n1 = e3_sub(e3_one(), rq[1]);
          ext3 al[3] = {e3_mul(n0, n1), e3_mul(n0, rq[1]), e3_zero()};
          ext3 be[3] = {e3_mul(rq[0], n1), e3_mul(rq[0], rq[1]), e3_zero()};
          al[2] = e3_sub(e3_add(al[1], al[1]), al[0]);
          be[2] = e3_sub(e3_add(be[1], be[1]), be[0]);
          for (int X = 0; X < 3; X++) {
            o[3 * X] = e3_mul(ec, e3_add(al[X], be[X]));
            o[3 * X + 1] = e3_neg(e3_mul(e, al[X]));
            o[3 * X + 2] = e3_neg(e3_mul(e, be[X]));
          }
        } else {
          ext3 ei = e3_one();
          for (int k = 0; k < i; k++) ei = e3_mul(ei, eq1(r[k], rq[k + 1]));
          for (int k = 0; k < 4; k++) {
            const ext3 fb = (k & 1) ? rq[0] : e3_sub(e3_one(), rq[0]);
            const ext3 fc = (k >> 1) ? rq[i + 1] : e3_sub(e3_one(), rq[i + 1]);
            o[k] = e3_mul(e3_mul(fb, ei), fc);
          }
        }
      }
    }
    CK(cudaMemcpy(d_wr, wr.data(), wr.size() * sizeof(ext3), cudaMemcpyHostToDevice));
  };
  // W level-1 layer constants for streamed round i >= 1 (W = eq(r[0..i-1], .)).
  auto upload_wr1 = [&](int i, const std::vector<ext3>& r, const std::vector<ext3>& Wt) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        ext3 eps = e3_one();
        for (int k = 0; k < i; k++) eps = e3_mul(eps, eq1(r[k], rq[k + 2]));
        for (int k = 0; k < 4; k++) {
          const ext3 fb = (k & 1) ? rq[1] : e3_sub(e3_one(), rq[1]);
          const ext3 fc = (k >> 1) ? rq[i + 2] : e3_sub(e3_one(), rq[i + 2]);
          o[k] = e3_mul(fb, fc);
        }
        o[4] = e3_mul(hd[t].c, eps);
        const ext3 na = e3_neg(e3_sub(e3_one(), rq[0])), nb = e3_neg(rq[0]);
        for (int yl = 0; yl < (1 << i); yl++) {
          ext3 w = Wt[yl];
          for (int k = 0; k < i; k++) w = e3_mul(w, ((yl >> k) & 1) ? rq[k + 2] : e3_sub(e3_one(), rq[k + 2]));
          o[5 + 2 * yl] = e3_mul(w, na);
          o[6 + 2 * yl] = e3_mul(w, nb);
        }
      }
    }
    CK(cudaMemcpy(d_wr, wr.data(), wr.size() * sizeof(ext3), cudaMemcpyHostToDevice));
  };
  for (int j = 0; j < n; j++) {
    const int L = n - 1 - j;
    tmark();
    const bool stored = L >= LS;
    const int s = stored ? 0 : LS - 1 - L;  // streamed write round
    for (int t = 0; t < 2 * T; t++) eta[t] = tx.challenge("ft/batch");
    CK(cudaMemcpy(d_eta, eta.data(), sizeof(ext3) * 2 * T, cudaMemcpyHostToDevice));
    if (L == 1) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c, A = hd[t].c2x, B = hd[t].csq;
        const ext3 eA = e3_mul(e, A), epB = e3_mul(ep, B);
        g1[5 * t] = e3_add(e3_mul(e3_add(eA, eA), B), e3_mul(epB, B));
        g1[5 * t + 1] = e3_neg(e3_add(e3_mul(e3_add(eA, epB), c), e3_mul(e, B)));
        g1[5 * t + 2] = e3_add(eA, epB);
        g1[5 * t + 3] = e3_add(e3_add(e3_mul(e, c), e3_mul(e, c)), e3_mul(ep, hd[t].csq));
        g1[5 * t + 4] = e3_neg(e3_add(e, e3_mul(ep, c)));
      }
      CK(cudaMemcpy(d_g1, g1.data(), sizeof(ext3) * 5 * T, cudaMemcpyHostToDevice));
    }
    if (L == 0) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c;
        kA[t] = e3_mul(ep, hd[t].csq);
        kS[t] = e3_mul(ep, c);
        kP[t] = e3_mul(e, c);
        if (hd[t].kind == K_R) {
          kA[t] = e3_add(kA[t], e3_mul(e, hd[t].c2x));
          kS[t] = e3_add(kS[t], e);
        }
      }
      CK(cudaMemcpy(d_kA, kA.data(), sizeof(ext3) * T, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_kS, kS.data(), sizeof(ext3) * T, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_kP, kP.data(), sizeof(ext3) * T, cudaMemcpyHostToDevice));
    }
    ext3 claim = e3_zero();
    for (int t = 0; t < T; t++)
      claim = e3_add(claim, e3_add(e3_mul(eta[2 * t], P[t]), e3_mul(eta[2 * t + 1], Q[t])));
    if (j > 0) CK(cudaMemcpy(d_z, z.data(), j * sizeof(ext3), cudaMemcpyHostToDevice));

    Bytes rounds;
    std::vector<ext3> r;
    ext3 cpre = e3_one();  // prod_{k<i} eq(z_k, r_k)
    for (int i = 0; i < j; i++) {
      const int rem = j - i - 1;
      const uint64_t nY = 1ull << rem;
      const int abits = rem / 2;
      const uint64_t neq = (1ull << abits) + (1ull << (rem - abits));
      k_eq2<<<(unsigned)((neq + FT_TPB - 1) / FT_TPB), FT_TPB>>>(d_z + i + 1, abits, rem - abits,
                                                                 d_eqA, d_eqB);
      const RGrid rg = rgrid(nY, T, abits);
      const bool streamed = !stored && i <= s;
      if (streamed) {
        std::vector<ext3> W = eq_table(r.data(), i, e3_one());
        CK(cudaMemcpy(d_W, W.data(), W.size() * sizeof(ext3), cudaMemcpyHostToDevice));
        if (L == 0 && any_w) upload_wr(i, r);
        if (L == 1 && any_w && i >= 1) upload_wr1(i, r, W);
        const bool write = i == s;
        if (write) {
          tab_split = nY >= 2;
          tabn = (tab_split ? 2 : 4) * nY;
          tabb = lay_alloc(tabn);
          tab2b = tab_split ? lay_alloc(tabn) : nullptr;
          upl(d_dst, tabb, tabn);
          upl(d_dst2, tab2b, tabn);
        }
        launch_stream(L, write, T, i, nY, d_W, d_eqA, d_eqB, abits, 2, write ? tab_split : 0,
                      d_part, rg);
      } else if (stored && i == 0) {
        tabb = lvlb[L];
        tabn = lvl_nodes(L);
        k_round_tab<false><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, e3_zero(), d_eqA, d_eqB, abits, 2, 0, L == 0, d_part,
            make_tab_stride(tabb, nullptr, nullptr, (uint64_t)tabn, 0));
      } else {
        // Split source: fold the 2 halves in place into the even half; the
        // odd half becomes the other buffer. Else write the other buffer.
        const int sp = tab_split;
        if (!sp && !altb) {
          altb = lay_alloc(4 * nY);
          altcap = 4 * nY;
        }
        if (!sp && altcap < 4 * nY) {
          fprintf(stderr, "PINGPONG_CAP %zu < %llu\n", altcap, (unsigned long long)(4 * nY));
          return 6;
        }
        Node* nxtb = sp ? tabb : altb;
        const uint64_t dper = sp ? (uint64_t)tabn : 4ull * nY;
        k_round_tab<true><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, r[i - 1], d_eqA, d_eqB, abits, 2, sp, L == 0, d_part,
            make_tab_stride(tabb, tab2b, nxtb, (uint64_t)tabn, dper));
        CK(cudaGetLastError());
        if (sp) {
          altb = tab2b;
          altcap = tabn;
          tab2b = nullptr;
        } else {
          altb = tabb;
          altcap = tabn;
        }
        tabb = nxtb;
        tabn = 4 * nY;
        tab_split = 0;
      }
      ext3 h[4], hs[2];
      sum_parts(d_part, d_sum, rg.nb, hs);
      h[0] = hs[0];
      h[2] = hs[1];
      ext3 msg[4];
      msg[0] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(0))), h[0]);
      const ext3 cz = e3_mul(cpre, z[i]);
      if (force_h1 || selfcheck || e3_eq(z[i], e3_zero())) {
        // h(1) pass: re-read the round's table, or re-stream when none exists.
        if (streamed && i < s) {
          launch_stream(L, false, T, i, nY, d_W, d_eqA, d_eqB, abits, 1, 0, d_part, rg);
        } else {
          k_round_tab<false><<<rg.g, FT_TPB>>>(
              T, rg.tc, nY, e3_zero(), d_eqA, d_eqB, abits, 1, tab_split, L == 0, d_part,
              make_tab_stride(tabb, tab2b, nullptr, (uint64_t)tabn, 0));
        }
        sum_parts(d_part, d_sum, rg.nb, hs);
        if (!e3_eq(hs[0], h[0])) {
          fprintf(stderr, "H1_PASS_MISMATCH layer=%d round=%d\n", j, i);
          return 6;
        }
        h[1] = hs[1];
      } else if (e3_eq(cz, e3_zero())) {
        h[1] = e3_zero();  // cpre = 0: every message is 0
      } else {
        h[1] = e3_mul(e3_sub(claim, msg[0]), e3_inv(cz));
      }
      // h has degree 2: h(3) = h(0) - 3 h(1) + 3 h(2).
      h[3] = e3_add(h[0], e3_scale(e3_sub(h[2], h[1]), 3));
      for (int X = 1; X < 4; X++) msg[X] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(X))), h[X]);
      if (selfcheck && !e3_eq(e3_add(msg[0], msg[1]), claim)) {
        fprintf(stderr, "SELFCHECK_FAIL layer=%d round=%d\n", j, i);
        return 6;
      }
      Bytes pl;
      for (int X = 0; X < 4; X++) put_e(pl, msg[X]);
      tx.absorb("sc/round", pl);
      rounds.insert(rounds.end(), pl.begin(), pl.end());
      ext3 ri = tx.challenge("sc/ch");
      claim = lagrange4(msg, ri);
      cpre = e3_mul(cpre, eq1(z[i], ri));
      r.push_back(ri);
    }

    // Children (p0, q0, p1, q1) per tree at y = r: 1 strided copy for all trees.
    std::vector<Node> ch(2 * T);
    if (j == 0) {
      CK(cudaMemcpy2D(ch.data(), 2 * sizeof(Node), lvlb[L], lvl_nodes(L) * sizeof(Node),
                      2 * sizeof(Node), T, cudaMemcpyDeviceToHost));
    } else {
      std::vector<Node> h4(4 * T);
      CK(cudaMemcpy2D(h4.data(), 4 * sizeof(Node), tabb, tabn * sizeof(Node), 4 * sizeof(Node), T,
                      cudaMemcpyDeviceToHost));
      const ext3 rl = r[j - 1];
      for (int t = 0; t < T; t++) {
        const Node* c4 = h4.data() + 4 * t;
        ch[2 * t] = fold(c4[0], c4[2], rl);
        ch[2 * t + 1] = fold(c4[1], c4[3], rl);
      }
    }
    Bytes cpl;
    for (int t = 0; t < T; t++) {
      put_e(cpl, ch[2 * t].p);
      put_e(cpl, ch[2 * t].q);
      put_e(cpl, ch[2 * t + 1].p);
      put_e(cpl, ch[2 * t + 1].q);
    }
    if (selfcheck) {
      ext3 g = e3_zero();
      for (int t = 0; t < T; t++) {
        const Node &a = ch[2 * t], &b = ch[2 * t + 1];
        ext3 num = e3_add(e3_mul(a.p, b.q), e3_mul(b.p, a.q));
        g = e3_add(g, e3_add(e3_mul(eta[2 * t], num), e3_mul(eta[2 * t + 1], e3_mul(a.q, b.q))));
      }
      ext3 e = e3_one();
      for (int k = 0; k < j; k++) e = e3_mul(e, eq1(z[k], r[k]));
      if (!e3_eq(e3_mul(e, g), claim)) {
        fprintf(stderr, "SELFCHECK_FAIL children layer=%d\n", j);
        return 6;
      }
    }
    tprint("layer_children_level", L);
    tx.absorb("ft/children", cpl);
    printf("L %d rounds %s\n", j, j == 0 ? "-" : hexb(rounds).c_str());
    printf("L %d children %s\n", j, hexb(cpl).c_str());
    ext3 xi = tx.challenge("ft/layer");
    for (int t = 0; t < T; t++) {
      P[t] = lin(ch[2 * t].p, ch[2 * t + 1].p, xi);
      Q[t] = lin(ch[2 * t].q, ch[2 * t + 1].q, xi);
    }
    std::vector<ext3> nz;
    nz.push_back(xi);
    nz.insert(nz.end(), r.begin(), r.end());
    z.swap(nz);
    for (const auto& pb : lay_bufs) g_mem.release(pb.first, pb.second);
    lay_bufs.clear();
    tabb = tab2b = altb = nullptr;
    altcap = 0;
    if (stored && lvlb[L]) {
      g_mem.release(lvlb[L], lvl_all(L));
      lvlb[L] = nullptr;
    }
  }

  Bytes cl, zb;
  for (int t = 0; t < T; t++) {
    put_e(cl, P[t]);
    put_e(cl, Q[t]);
  }
  for (int k = 0; k < n; k++) put_e(zb, z[k]);
  printf("claims %s\n", hexb(cl).c_str());
  printf("zeta %s\n", hexb(zb).c_str());
  printf("digest %s\n", hexb(Bytes(tx.s, tx.s + 32)).c_str());
  printf("END\n");
  fflush(stdout);

  size_t in_bytes = g_mem.in_live;
  fprintf(stderr,
          "MEM n=%d T=%d leaves=%llu ls=%d inputs_B=%zu ft_alloc_peak_B=%zu build_end_live_B=%zu "
          "used_base_B=%zu used_after_inputs_B=%zu used_peak_B=%zu ft_used_peak_minus_inputs_B=%zu "
          "dev_total_B=%zu\n",
          n, T, (unsigned long long)(N * T), LS, in_bytes, g_mem.peak, build_end_live,
          g_mem.base_used, used_after_inputs, g_mem.peak_used,
          g_mem.peak_used > used_after_inputs ? g_mem.peak_used - used_after_inputs : 0,
          g_mem.total);
  g_mem.release(d_part, 3 * maxblk * sizeof(ext3));
  g_mem.release(d_eqA, eqcap * sizeof(ext3));
  g_mem.release(d_eqB, eqcap * sizeof(ext3));
  g_mem.release(d_W, (1 << FT_LS_MAX) * sizeof(ext3));
  for (void* p : in_ptrs) CK(cudaFree(p));
  if (g_mem.live != 0) {
    fprintf(stderr, "MEM_LEAK live=%zu\n", g_mem.live);
    return 7;
  }
  return 0;
}
#endif  // FT_NO_MAIN

#undef gl_add
#undef gl_sub
#undef gl_neg
#undef gl_mul
#undef u192_reduce_lt32
#undef e3_add
#undef e3_sub
#undef e3_neg
#undef e3_scale
#undef e3_mul
