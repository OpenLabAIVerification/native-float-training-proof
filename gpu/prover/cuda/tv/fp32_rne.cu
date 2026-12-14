// A9 FP32 RNE witness gadgets over Goldilocks (sprint spec 4.1 to 4.5, Lane 2).
// Author: Deepak Buddha.
//
// Single translation unit: the gadgets, the kernels and the extern "C" launchers.
// `fp32_rne_harness.cu` includes this file (standalone KAT harness, spec 3.0).
// `-DTV_CPU_SHIM` builds the same text as plain C++ on a host with no CUDA, for the
// harness only (the mutant and CPU checks); a CUDA build never defines it.
//
// CONSTANT-FLOW (DEC-62), the rules of this file:
//  * No FP-typed variable, literal or instruction anywhere in this file (a grep for the two
//    C type names finds nothing). FP32 values are `uint32_t` bit patterns
//    and every operation is `uint32_t` / `uint64_t` integer math, or Goldilocks math mod
//    p = 2^64 - 2^32 + 1 on `uint64_t`.
//  * No `if`, `?:`, `switch`, `&&`, `||` or loop bound on a value derived from a secret
//    (operands, intermediate cells, results). Secret selects are `tv_sel` mask selects.
//    The only branches are on public values: n, the op code, the template flags, the
//    loop counters of the fixed-trip loops, and `cells != nullptr` (a public pointer);
//    the A10 level sizes, the step index t of the C-D4 chain and the lane id.
//  * No table lookup with a secret index. Powers of 2 are shifts, never a table.
//  * No local array indexed by a secret. The cell vectors are written straight to the
//    caller's buffer at compile-time-constant indices.
//  * Refusals (NaN or Inf input, overflow, division by 0, sqrt of a negative, a cast-in
//    out of range) set a bit in the per-item status word and the item still computes a
//    deterministic value, so the control flow does not depend on the refusal.
//
// CELL LAYOUT (every op writes the same 48 u64 per item; unused cells are 0):
//   [0, 24)   front cells of the op (index tables below)
//   [24, 48)  core cells of RNE-ROUND + renormalize (TV_CORE_* below)
// Signed values (eraw, D, E1, Efin, exp2) are stored as field elements (v < 0 as p + v).
//
// SEMANTICS. An unpacked FP32 is (s, e, f, h): M = f + 2^23 h, E = max(e, 1) = e + 1 - h,
// value (-1)^s M 2^(E - 150). Every op produces N, `ex` (1 when a nonzero fraction below
// N's unit is dropped) and `eraw` so that the exact result is (N + frac) 2^(eraw - 150),
// then the shared core rounds it:
//   L = bitlen(N), D = max(L - 24, 1 - eraw)         (the exponent equation; D < 0 is an
//   exact left shift), q = (N << Lsh) >> Dpos, G = guard bit, rlo = bits below the guard,
//   S = [rlo != 0] or ex, inc = G (S + lsb - S lsb), out = q + inc, carry on out = 2^24,
//   e = Efin = eraw + D + carry for a normal M, else 0 (subnormal or zero).
// Overflow (a normal result with Efin > 254) is refused by name; there is no Inf.
//
// PIN_ anchors name the lines that cuda/tv/mutants.sh edits (each mutant must FAIL).

#ifndef TV_FP32_RNE_CU
#define TV_FP32_RNE_CU

#include <cstdint>

#ifdef TV_CPU_SHIM
#include <cstddef>
#define TV_DEV static inline
#define TV_KERNEL static
struct TvDim { uint32_t x; };
static TvDim blockIdx, threadIdx, blockDim;
static inline uint64_t tv_clz(uint64_t x) { return x == 0 ? 64 : (uint64_t)__builtin_clzll(x); }
static inline uint64_t tv_mulhi(uint64_t a, uint64_t b) { return (uint64_t)(((unsigned __int128)a * b) >> 64); }
typedef int cudaStream_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
static inline int cudaGetLastError() { return 0; }
#define TV_GO(n, kern, ...)                                                       \
  do {                                                                            \
    (void)stream;                                                                 \
    blockDim.x = 1;                                                               \
    threadIdx.x = 0;                                                              \
    for (uint32_t tv_i = 0; tv_i < (n); tv_i++) { blockIdx.x = tv_i; kern(__VA_ARGS__); } \
  } while (0)
#else
#include <cuda_runtime.h>
#define TV_DEV __device__ __forceinline__
#define TV_KERNEL __global__
// __clzll lowers to a move predicated on hi != 0; this mask select does not.
TV_DEV uint64_t tv_clz(uint64_t x) {
  const uint32_t hi = (uint32_t)(x >> 32), lo = (uint32_t)x;
  const uint32_t m = 0u - ((hi | (0u - hi)) >> 31);
  return (uint64_t)((uint32_t)__clz((int)((hi & m) | (lo & ~m))) + (32u & ~m));
}
TV_DEV uint64_t tv_mulhi(uint64_t a, uint64_t b) { return __umul64hi(a, b); }
#define TV_GO(n, kern, ...) kern<<<((n) + 127) / 128, 128, 0, stream>>>(__VA_ARGS__)
#endif

typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
typedef int32_t i32;

#define TV_P 0xFFFFFFFF00000001ull
#define TV_EPS 0xFFFFFFFFull
#define TV_HALF_P 0x7FFFFFFF80000000ull  // (p - 1) / 2

// Status bits (refusals by name).
#define TV_ERR_NANINF 1u     // an input has e = 255 (Inf or NaN)
#define TV_ERR_OVERFLOW 2u   // a normal result above the largest finite
#define TV_ERR_DIV0 4u       // y = 0 in x / y
#define TV_ERR_NEGSQRT 8u    // sqrt of a negative nonzero
#define TV_ERR_RANGE 16u     // cast-in: g not canonical or |N| >= 2^62
#define TV_ERR_SIGN 32u      // min: a negative nonzero operand
#define TV_ERR_HYPER 64u     // a recipe word outside its domain, or t = 0
#define TV_ONE_BITS 0x3F800000u

// Cell layout.
#define TV_CELLS 48
#define TV_CORE0 24
#define TV_CORE_N 24
enum {  // core cell offsets (+ TV_CORE0)
  K_S = 0, K_N, K_EX, K_ERAW, K_L, K_D, K_LSH, K_DPOS, K_NSH, K_Q, K_G, K_RLO,
  K_SR, K_SS, K_INV, K_LSB, K_INC, K_OUT, K_CARRY, K_E1, K_EFIN, K_E, K_F, K_H
};
// Front cells: x = [0,4), y = [4,8) (s, e, f, h) in mul, add, div; sqrt and unpack use [0,4).
enum {  // op ids
  TV_OP_UNPACK = 0, TV_OP_MUL, TV_OP_ADD, TV_OP_DIV, TV_OP_SQRT, TV_OP_CASTIN, TV_NOPS
};
// Front cell counts per op (the verified cells; the rest of [0,24) is 0).
#define TV_FRONT_UNPACK 5   // bits, s, e, f, h
#define TV_FRONT_MUL 11     // x(4), y(4), P, z, invP
#define TV_FRONT_ADD 24     // x(4), y(4), w, sa, Ea, Ma, sb, Eb, Mb, d, dc, big, invMb, nzMb, Mbp, sub, zN, invN
#define TV_FRONT_DIV 22     // x(4), y(4), Lx, Ly, D1, q1, sel, D, q, rem, invrem, ex, zx, invMx, invMy, zy
#define TV_FRONT_SQRT 15    // x(4), Lx, par, c, k, q, rem, invrem, ex, zx, invMx, neg
#define TV_FRONT_CASTIN 4   // g, neg, mag, exp2
#define TV_FRONT_MIN 6      // a, b, key a, key b, w, out (front only; the core is 0)

// ---------------------------------------------------------------------------------------
// Branch-free integer and field primitives.

TV_DEV u64 tv_m(u64 c) { return (u64)0 - (c & 1ull); }  // 0/1 -> 0 / all ones
TV_DEV u64 tv_sel(u64 c, u64 a, u64 b) { const u64 m = tv_m(c); return (a & m) | (b & ~m); }
// Compares as bit math: no ISETP, so no predicate for ptxas to park in a GPR.
TV_DEV u64 tv_borrow(u64 a, u64 b) { return ((~a & b) | (~(a ^ b) & (a - b))) >> 63; }  // a < b
TV_DEV u64 tv_carry(u64 a, u64 b, u64 s) { return ((a & b) | ((a | b) & ~s)) >> 63; }  // s = a + b
TV_DEV u64 tv_nz(u64 x) { return (x | ((u64)0 - x)) >> 63; }                            // x != 0
TV_DEV u64 tv_slt(i64 a, i64 b) { return (u64)(a - b) >> 63; }  // a < b for |a|, |b| < 2^62
TV_DEV i64 tv_imax(i64 a, i64 b) { return (i64)tv_sel(tv_slt(b, a), (u64)a, (u64)b); }
TV_DEV i64 tv_imin(i64 a, i64 b) { return (i64)tv_sel(tv_slt(a, b), (u64)a, (u64)b); }
TV_DEV u64 tv_bitlen(u64 x) { return 64 - tv_clz(x); }
// |x| >= 2^40 as a signed integer (unsigned math, so no overflow).
TV_DEV u64 tv_big40(i64 x) { return tv_nz(((u64)x + (1ull << 40)) >> 41); }

// Recipe domains, 1 = outside. Inf and NaN are outside every domain.
TV_DEV u32 tv_not_pos(u32 b) {  // not a finite word > 0
  const u64 k = b & 0x7FFFFFFFu;
  return (u32)((b >> 31) | (1ull ^ tv_nz(k)) | (1ull ^ tv_nz((k >> 23) ^ 0xFFull)));
}
TV_DEV u32 tv_not_nonneg(u32 b) {  // not a finite word >= 0 (-0 is inside)
  const u64 k = b & 0x7FFFFFFFu;
  return (u32)(((b >> 31) & tv_nz(k)) | (1ull ^ tv_nz((k >> 23) ^ 0xFFull)));
}
TV_DEV u32 tv_not_unit(u32 b) {  // not in [0, 1) (-0 is inside)
  const u64 k = b & 0x7FFFFFFFu;
  return (u32)(((b >> 31) & tv_nz(k)) | (1ull ^ tv_borrow(k, TV_ONE_BITS)));
}

TV_DEV u64 tv_fadd(u64 a, u64 b) {
  const u64 s0 = a + b;
  u64 s = s0 + (TV_EPS & tv_m(tv_carry(a, b, s0)));  // 2^64 = 2^32 - 1 mod p
  s -= TV_P & tv_m(1ull ^ tv_borrow(s, TV_P));
  return s;
}
TV_DEV u64 tv_fsub(u64 a, u64 b) {
  u64 r = a - b;
  r += TV_P & tv_m(tv_borrow(a, b));
  return r;
}
TV_DEV u64 tv_fmul(u64 a, u64 b) {
  const u64 lo = a * b, hi = tv_mulhi(a, b);
  const u64 hh = hi >> 32, hl = hi & TV_EPS;
  u64 t0 = lo - hh;
  t0 -= TV_EPS & tv_m(tv_borrow(lo, hh));
  const u64 t1 = hl * TV_EPS;
  const u64 r0 = t0 + t1;
  u64 r = r0 + (TV_EPS & tv_m(tv_carry(t0, t1, r0)));
  r -= TV_P & tv_m(1ull ^ tv_borrow(r, TV_P));
  return r;
}
TV_DEV u64 tv_fsq(u64 a) { return tv_fmul(a, a); }
TV_DEV u64 tv_fsqn(u64 a, int n) {  // n is a compile-time constant at every call
  for (int i = 0; i < n; i++) a = tv_fsq(a);
  return a;
}
// Signed integer (|v| < 2^63) <-> field element.
TV_DEV u64 tv_fi(i64 v) {
  const u64 neg = (u64)v >> 63;
  const u64 mag = tv_sel(neg, (u64)0 - (u64)v, (u64)v);
  return tv_sel(neg, tv_fsub(0, mag), mag);
}
TV_DEV i64 tv_dec(u64 x) {  // field element of a small signed integer
  return (i64)tv_sel(tv_borrow(TV_HALF_P, x), x - TV_P, x);
}
// x^(p - 2) with the fixed 72-multiplication chain (0 -> 0). No secret-dependent control.
TV_DEV u64 tv_inv(u64 x) {
  const u64 t2 = tv_fmul(tv_fsq(x), x);           // 2^2 - 1
  const u64 t3 = tv_fmul(tv_fsq(t2), x);          // 2^3 - 1
  const u64 t6 = tv_fmul(tv_fsqn(t3, 3), t3);     // 2^6 - 1
  const u64 t12 = tv_fmul(tv_fsqn(t6, 6), t6);    // 2^12 - 1
  const u64 t24 = tv_fmul(tv_fsqn(t12, 12), t12); // 2^24 - 1
  const u64 t30 = tv_fmul(tv_fsqn(t24, 6), t6);   // 2^30 - 1
  const u64 t31 = tv_fmul(tv_fsq(t30), x);        // 2^31 - 1
  // p - 2 = (2^31 - 1) 2^33 + 2 (2^31 - 1) + 1
  return tv_fmul(tv_fmul(tv_fsqn(t31, 33), tv_fsq(t31)), x);
}

// ---------------------------------------------------------------------------------------
// Unpacked FP32.

struct TvUn { u64 s, e, f, h; };

TV_DEV u64 tv_E(const TvUn& x) { return x.e + (1 - x.h); }   // max(e, 1)
TV_DEV u64 tv_M(const TvUn& x) { return x.f + (x.h << 23); }
TV_DEV u32 tv_pack(u64 s, u64 e, u64 f) { return (u32)((s << 31) | ((e & 0xFF) << 23) | f); }
TV_DEV u32 tv_bits(const TvUn& x) { return tv_pack(x.s, x.e, x.f); }

TV_DEV TvUn tv_unpack_bits(u32 b, u32* st) {
  TvUn u;
  u.s = b >> 31;
  u.e = (b >> 23) & 0xFF;
  u.f = b & 0x7FFFFF;
  u.h = (u64)(u.e != 0);
  *st |= TV_ERR_NANINF * (u32)(u.e == 255);
  return u;
}

TV_DEV void tv_put_un(u64* c, const TvUn& x) { c[0] = x.s; c[1] = x.e; c[2] = x.f; c[3] = x.h; }

// ---------------------------------------------------------------------------------------
// The shared core: RNE-ROUND, renormalize, repack. (N + frac) 2^(eraw - 150), frac in [0, 1)
// nonzero iff ex. Writes core cells 24..47 when REC.

template <bool REC>
TV_DEV TvUn tv_core(u64 s, u64 N, u64 ex, i64 eraw, u32* st, u64* c) {
  const i64 L = (i64)tv_bitlen(N);
  const i64 D = tv_imax(L - 24, 1 - eraw);                    // PIN_NORM_D
  const i64 Lsh = tv_imax(-D, 0);
  const i64 Dpos = tv_imin(tv_imax(D, 0), 63);
  const u64 Nsh = N << (Lsh & 63);
  const u64 nzD = (u64)(Dpos != 0);
  const u32 sh1 = (u32)((Dpos + 63) & 63);
  const u64 half = nzD << sh1;
  const u64 r = Nsh & ((1ull << Dpos) - 1);
  const u64 q = Nsh >> Dpos;
  const u64 G = (r >> sh1) & 1ull & nzD;
  const u64 rlo = r & (half - 1);                             // PIN_RLO
  const u64 Sr = (u64)(rlo != 0);
  const u64 S = Sr | ex;                                      // PIN_RNE_STICKY
  const u64 lsb = q & 1ull;
  const u64 inc = G & (S | lsb);                              // PIN_RNE_TIE
  const u64 out = q + inc;
  const u64 carry = (out >> 24) & 1ull;                       // PIN_CARRY
  const u64 M = out - (carry << 23);
  const u64 h = (M >> 23) & 1ull;
  const u64 f = M & 0x7FFFFFull;
  const i64 E1 = eraw + D;
  const i64 Efin = E1 + (i64)carry;
  const u64 e = (u64)Efin & tv_m(h);
  *st |= TV_ERR_OVERFLOW * (u32)(h & (u64)(Efin > 254));      // PIN_OVF
  if (REC) {
    u64* k = c + TV_CORE0;
    k[K_S] = s; k[K_N] = N; k[K_EX] = ex; k[K_ERAW] = tv_fi(eraw); k[K_L] = (u64)L;
    k[K_D] = tv_fi(D); k[K_LSH] = (u64)Lsh; k[K_DPOS] = (u64)Dpos; k[K_NSH] = Nsh;
    k[K_Q] = q; k[K_G] = G; k[K_RLO] = rlo; k[K_SR] = Sr; k[K_SS] = S;
    k[K_INV] = tv_inv(rlo);
    k[K_LSB] = lsb; k[K_INC] = inc; k[K_OUT] = out; k[K_CARRY] = carry;
    k[K_E1] = tv_fi(E1); k[K_EFIN] = tv_fi(Efin); k[K_E] = e; k[K_F] = f; k[K_H] = h;
  }
  TvUn o;
  o.s = s; o.e = e & 0xFF; o.f = f; o.h = h;
  return o;
}

TV_DEV void tv_zero_front(u64* c) {
  for (int i = 0; i < TV_CORE0; i++) c[i] = 0;  // fixed trip count, constant indices
}

// ---------------------------------------------------------------------------------------
// Gadgets. `c` is the 48-cell record of the item (ignored when REC is false).

template <bool REC>
TV_DEV TvUn tv_unpack(u32 b, u32* st, u64* c) {
  const TvUn u = tv_unpack_bits(b, st);
  if (REC) {
    tv_zero_front(c);
    c[0] = b; c[1] = u.s; c[2] = u.e; c[3] = u.f; c[4] = u.h;
    // core cells of an unpack record stay 0
    for (int i = TV_CORE0; i < TV_CELLS; i++) c[i] = 0;
  }
  return u;
}

template <bool REC>
TV_DEV TvUn tv_mul(const TvUn& x, const TvUn& y, u32* st, u64* c) {
  const u64 P = tv_M(x) * tv_M(y);
  const u64 z = (u64)(P == 0);
  const i64 eraw = (i64)(tv_E(x) + tv_E(y)) - 150;
  const u64 s = x.s ^ y.s;
  if (REC) {
    tv_zero_front(c);
    tv_put_un(c, x); tv_put_un(c + 4, y);
    c[8] = P; c[9] = z; c[10] = tv_inv(P);
  }
  return tv_core<REC>(s, P, 0, eraw, st, c);
}

template <bool REC>
TV_DEV TvUn tv_add(const TvUn& x, const TvUn& y, u32* st, u64* c) {
  const u64 kx = (x.e << 23) | x.f, ky = (y.e << 23) | y.f;
  const u64 w = (u64)(kx < ky);                               // PIN_SWAP
  const u64 sa = tv_sel(w, y.s, x.s), sb = tv_sel(w, x.s, y.s);
  const u64 Ea = tv_sel(w, tv_E(y), tv_E(x)), Eb = tv_sel(w, tv_E(x), tv_E(y));
  const u64 Ma = tv_sel(w, tv_M(y), tv_M(x)), Mb = tv_sel(w, tv_M(x), tv_M(y));
  const u64 d = Ea - Eb;
  const u64 big = (u64)(d > 27);
  const u64 dc = tv_sel(big, 27, d);                          // PIN_ADD_CLAMP
  const u64 nzMb = (u64)(Mb != 0);
  const u64 Mbp = tv_sel(big, nzMb, Mb);                      // PIN_ADD_STICKY
  const u64 sub = sa ^ sb;
  const u64 N = (Ma << dc) + tv_sel(sub, (u64)0 - Mbp, Mbp);
  const u64 zN = (u64)(N == 0);
  const u64 s = sa & (1ull ^ (zN & sub));                     // PIN_ZERO_SIGN
  const i64 eraw = (i64)Ea - (i64)dc;
  if (REC) {
    tv_zero_front(c);
    tv_put_un(c, x); tv_put_un(c + 4, y);
    c[8] = w; c[9] = sa; c[10] = Ea; c[11] = Ma; c[12] = sb; c[13] = Eb; c[14] = Mb;
    c[15] = d; c[16] = dc; c[17] = big; c[18] = tv_inv(Mb); c[19] = nzMb; c[20] = Mbp;
    c[21] = sub; c[22] = zN; c[23] = tv_inv(N);
  }
  return tv_core<REC>(s, N, 0, eraw, st, c);
}

// q = floor(Nx / My) for q < 2^26 (precondition Nx < My 2^26), restoring division, fixed trips.
TV_DEV u64 tv_ldiv26(u64 Nx, u64 My, u64* rem_out) {
  u64 rem = Nx, q = 0;
  for (int i = 25; i >= 0; i--) {
    const u64 t = My << i;
    const u64 ge = 1ull ^ tv_borrow(rem, t);
    rem -= t & tv_m(ge);
    q |= ge << i;
  }
  *rem_out = rem;
  return q;
}

template <bool REC>
TV_DEV TvUn tv_div(const TvUn& x, const TvUn& y, u32* st, u64* c) {
  const u64 Mx = tv_M(x), My = tv_M(y);
  const u64 Lx = tv_bitlen(Mx), Ly = tv_bitlen(My);
  const u64 zy = (u64)(My == 0);
  *st |= TV_ERR_DIV0 * (u32)zy;
  const u64 D1 = 25 + Ly - Lx;
  u64 rem1;
  const u64 q1 = tv_ldiv26(Mx << D1, My, &rem1);
  const u64 sel = (u64)(q1 < (1ull << 25));                   // PIN_DIV_SEL
  const u64 D = D1 + sel;
  u64 rem;
  const u64 q = tv_ldiv26(Mx << D, My, &rem);
  const u64 ex = (u64)(rem != 0);
  const u64 zx = (u64)(Mx == 0);
  const i64 eraw = (i64)tv_E(x) - (i64)tv_E(y) - (i64)D + 150;
  const u64 s = x.s ^ y.s;
  if (REC) {
    tv_zero_front(c);
    tv_put_un(c, x); tv_put_un(c + 4, y);
    c[8] = Lx; c[9] = Ly; c[10] = D1; c[11] = q1; c[12] = sel; c[13] = D; c[14] = q;
    c[15] = rem; c[16] = tv_inv(rem); c[17] = ex; c[18] = zx; c[19] = tv_inv(Mx);
    c[20] = tv_inv(My); c[21] = zy;
  }
  return tv_core<REC>(s, q, ex, eraw, st, c);
}

TV_DEV u64 tv_isqrt52(u64 N, u64* rem_out) {  // floor(sqrt(N)) for N < 2^52, fixed 26 trips
  u64 num = N, res = 0, bit = 1ull << 50;
  for (int i = 0; i < 26; i++) {
    const u64 t = res + bit;
    const u64 ge = 1ull ^ tv_borrow(num, t);
    num -= t & tv_m(ge);
    res = (res >> 1) + (bit & tv_m(ge));
    bit >>= 2;
  }
  *rem_out = num;
  return res;
}

template <bool REC>
TV_DEV TvUn tv_sqrt(const TvUn& x, u32* st, u64* c) {
  const u64 Mx = tv_M(x);
  const u64 zx = (u64)(Mx == 0);
  const u64 neg = x.s & (1ull ^ zx);
  *st |= TV_ERR_NEGSQRT * (u32)neg;
  const u64 Lx = tv_bitlen(Mx);
  const u64 par = tv_E(x) & 1ull;                             // PIN_SQRT_PAR
  const u64 cc = (52 - (Lx + par)) >> 1;
  const u64 k = par + 2 * cc;
  u64 rem;
  const u64 q = tv_isqrt52(Mx << k, &rem);
  const u64 ex = (u64)(rem != 0);
  const i64 eraw = (i64)((tv_E(x) - par) >> 1) + 75 - (i64)cc;
  if (REC) {
    tv_zero_front(c);
    tv_put_un(c, x);
    c[4] = Lx; c[5] = par; c[6] = cc; c[7] = k; c[8] = q; c[9] = rem; c[10] = tv_inv(rem);
    c[11] = ex; c[12] = zx; c[13] = tv_inv(Mx); c[14] = neg;
  }
  return tv_core<REC>(x.s, q, ex, eraw, st, c);
}

// g: a canonical field element read as the signed integer N (|N| < 2^62); value N 2^exp2.
template <bool REC>
TV_DEV TvUn tv_cast_in(u64 g, i32 exp2, u32* st, u64* c) {
  const u64 neg = (u64)(g > TV_HALF_P);                       // PIN_CAST_SIGN
  const u64 mag = tv_sel(neg, TV_P - g, g);
  *st |= TV_ERR_RANGE * (u32)((u64)(g >= TV_P) | (u64)((mag >> 62) != 0));
  if (REC) {
    tv_zero_front(c);
    c[0] = g; c[1] = neg; c[2] = mag; c[3] = tv_fi((i64)exp2);
  }
  return tv_core<REC>(neg, mag, 0, 150 + (i64)exp2, st, c);
}

// ---------------------------------------------------------------------------------------
// Witness verification: recompute every relation of a record from its cells, in the field
// (mod p) or on canonical integers. Returns a nonzero bit mask on any failure. Reads the
// cells only at constant indices; no branch, no FP type.

#define TV_BAD(cond) ((u32)tv_nz((u64)(cond)))

TV_DEV u32 tv_chk_un(const u64* p) {
  const u64 s = p[0], e = p[1], f = p[2], h = p[3];
  u32 bad = 0;
  bad |= TV_BAD(tv_fmul(s, tv_fsub(1, s)));
  bad |= TV_BAD(tv_fmul(h, tv_fsub(1, h)));
  bad |= TV_BAD(tv_fmul(e, tv_fsub(1, h)));
  bad |= TV_BAD(f >> 23);
  bad |= TV_BAD(e > 254);
  bad |= TV_BAD(h > e);
  return bad;
}
TV_DEV u64 tv_cE(const u64* p) { return tv_fadd(p[1], tv_fsub(1, p[3])); }
TV_DEV u64 tv_cM(const u64* p) { return tv_fadd(p[2], tv_fmul(p[3], 1ull << 23)); }
TV_DEV u64 tv_cbits(const u64* p) { return (p[0] << 31) | (p[1] << 23) | p[2]; }
TV_DEV u64 tv_bit(u64 a) { return a & 1ull; }
TV_DEV u32 tv_isbit(u64 b) { return TV_BAD(tv_fmul(b, tv_fsub(1, b))); }
TV_DEV u32 tv_neq(u64 a, u64 b) { return (u32)tv_nz(a ^ b); }
// Is `v` (a canonical cell) the zero-test of `x`: x * inv == 1 - z and x * z == 0.
TV_DEV u32 tv_chk_zero(u64 x, u64 inv, u64 z) {
  return tv_isbit(z) | tv_neq(tv_fmul(x, inv), tv_fsub(1, z)) | TV_BAD(tv_fmul(x, z));
}

// The core block. `c` points at the record; N, ex, eraw and s are bound by the caller.
TV_DEV u32 tv_chk_core(const u64* c) {
  const u64* k = c + TV_CORE0;
  u32 bad = 0;
  const u64 N = k[K_N], ex = k[K_EX], L = k[K_L], Lsh = k[K_LSH], Dpos = k[K_DPOS];
  // |D|, |eraw| < 2^40 before any signed math (honest: below 2^32)
  const i64 Dr = tv_dec(k[K_D]), er = tv_dec(k[K_ERAW]);
  const u64 Dbig = tv_big40(Dr), ebig = tv_big40(er);
  bad |= (u32)(Dbig | ebig);
  const i64 D = (i64)tv_sel(Dbig, 0, (u64)Dr), eraw = (i64)tv_sel(ebig, 0, (u64)er);
  // every cell canonical
  for (int i = 0; i < TV_CELLS; i++) bad |= TV_BAD(c[i] >= TV_P);
  bad |= tv_isbit(ex) | tv_isbit(k[K_S]);
  // L = bitlen(N): 2^(L-1) <= N < 2^L, L <= 62 (every op has N < 2^62)
  const u64 Lc = L & 63;
  const u64 lo = tv_sel((u64)(L != 0), 1ull << ((L + 63) & 63), 0);
  bad |= TV_BAD(L > 62) | TV_BAD(N < lo) | TV_BAD((N >> Lc) != 0);
  // D = max(L - 24, 1 - eraw) and both bounds
  const i64 Li = (i64)Lc;
  bad |= TV_BAD(D < Li - 24) | TV_BAD(D < 1 - eraw) | TV_BAD((u64)(D != Li - 24) & (u64)(D != 1 - eraw));
  bad |= TV_BAD((i64)Lsh != tv_imax(-D, 0)) | TV_BAD((i64)Dpos != tv_imin(tv_imax(D, 0), 63));
  // Nsh = N 2^Lsh
  bad |= TV_BAD(Lsh > 24) | tv_neq(k[K_NSH], tv_fmul(N, 1ull << (Lsh & 63)));
  // q 2^Dpos + G 2^(Dpos - 1) + rlo = Nsh, rlo < 2^(Dpos - 1)
  const u64 nzD = (u64)(Dpos != 0);
  const u64 half = nzD << ((Dpos + 63) & 63);
  const u64 G = k[K_G], rlo = k[K_RLO], q = k[K_Q];
  bad |= tv_isbit(G);
  bad |= TV_BAD(Dpos > 63) | TV_BAD(G > nzD);
  const u64 sum = tv_fadd(tv_fadd(tv_fmul(q, 1ull << (Dpos & 63)), tv_fmul(G, half)), rlo);
  bad |= tv_neq(sum, k[K_NSH]) | TV_BAD(nzD & (u64)(rlo >= half)) | TV_BAD((1ull ^ nzD) & (u64)(rlo != 0));
  // q < 2^min(24, max(62 - Dpos, 0)): the sum stays below 2^62 < p, no wrap
  const i64 qbits = tv_imin(24, tv_imax(62 - (i64)(Dpos & 63), 0));
  bad |= TV_BAD(q >> ((u64)qbits & 63));
  // sticky: rlo inv = Sr, rlo (1 - Sr) = 0, S = Sr or ex
  const u64 Sr = k[K_SR], S = k[K_SS];
  bad |= tv_isbit(Sr) | tv_isbit(S);
  bad |= tv_neq(tv_fmul(rlo, k[K_INV]), Sr) | TV_BAD(tv_fmul(rlo, tv_fsub(1, Sr)));
  bad |= tv_neq(S, tv_fsub(tv_fadd(Sr, ex), tv_fmul(Sr, ex)));
  // lsb, inc, out, carry
  const u64 lsb = k[K_LSB], inc = k[K_INC], out = k[K_OUT], carry = k[K_CARRY];
  bad |= tv_isbit(lsb) | tv_isbit(inc) | tv_isbit(carry);
  bad |= tv_neq(lsb, q & 1ull);
  bad |= tv_neq(inc, tv_fmul(G, tv_fsub(tv_fadd(S, lsb), tv_fmul(S, lsb))));  // PIN_CHK_INC
  bad |= tv_neq(out, tv_fadd(q, inc));
  bad |= tv_neq(carry, (out >> 24) & 1ull) | TV_BAD(out > (1ull << 24));
  // M = out - carry 2^23 = f + h 2^23, h bit, f < 2^23
  const u64 f = k[K_F], h = k[K_H], e = k[K_E];
  bad |= tv_isbit(h) | TV_BAD(f >> 23);
  bad |= tv_neq(tv_fsub(out, tv_fmul(carry, 1ull << 23)), tv_fadd(f, tv_fmul(h, 1ull << 23)));
  // exponent: E1 = eraw + D, Efin = E1 + carry, e = h Efin, no overflow, subnormal at E = 1
  const u64 E1 = k[K_E1], Efin = k[K_EFIN];
  bad |= tv_neq(E1, tv_fadd(k[K_ERAW], k[K_D])) | tv_neq(Efin, tv_fadd(E1, carry));
  bad |= tv_neq(e, tv_fmul(h, Efin)) | TV_BAD(h & (u64)(tv_dec(Efin) > 254));
  bad |= TV_BAD(tv_fmul(tv_fmul(tv_fsub(1, h), f), tv_fsub(Efin, 1)));
  return bad;
}

// Bind the record's core to its op: N, ex, eraw (signed) and the sign.
TV_DEV u32 tv_chk_bind(const u64* c, u64 N, u64 ex, i64 eraw, u64 s) {
  const u64* k = c + TV_CORE0;
  return tv_neq(k[K_N], N) | tv_neq(k[K_EX], ex) | tv_neq(k[K_ERAW], tv_fi(eraw)) | tv_neq(k[K_S], s);
}
TV_DEV u64 tv_cxor(u64 a, u64 b) { return tv_fsub(tv_fadd(a, b), tv_fmul(2, tv_fmul(a, b))); }

TV_DEV u32 tv_chk_unpack(const u64* c, u32 bits) {
  u32 bad = tv_chk_un(c + 1);
  for (int i = 0; i < 5; i++) bad |= TV_BAD(c[i] >= TV_P);
  bad |= tv_neq(c[0], bits) | tv_neq((c[1] << 31) | (c[2] << 23) | c[3], (u64)bits);
  for (int i = 5; i < TV_CELLS; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

TV_DEV u32 tv_chk_mul(const u64* c, u32 xb, u32 yb) {
  u32 bad = tv_chk_un(c) | tv_chk_un(c + 4) | tv_chk_core(c);
  bad |= tv_neq(tv_cbits(c), xb) | tv_neq(tv_cbits(c + 4), yb);
  const u64 Mx = tv_cM(c), My = tv_cM(c + 4);
  const u64 P = c[8], z = c[9];
  bad |= tv_neq(P, tv_fmul(Mx, My)) | TV_BAD(P >> 48) | tv_chk_zero(P, c[10], z);
  const i64 eraw = (i64)(tv_dec(tv_fadd(tv_cE(c), tv_cE(c + 4)))) - 150;
  bad |= tv_chk_bind(c, P, 0, eraw, tv_cxor(c[0], c[4]));
  for (int i = 11; i < TV_CORE0; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

TV_DEV u32 tv_chk_add(const u64* c, u32 xb, u32 yb) {
  u32 bad = tv_chk_un(c) | tv_chk_un(c + 4) | tv_chk_core(c);
  bad |= tv_neq(tv_cbits(c), xb) | tv_neq(tv_cbits(c + 4), yb);
  const u64 kx = (c[1] << 23) | c[2], ky = (c[5] << 23) | c[6];
  const u64 w = c[8];
  bad |= tv_isbit(w) | tv_neq(w, (u64)(kx < ky));
  const u64 Ex = tv_cE(c), Ey = tv_cE(c + 4), Mx = tv_cM(c), My = tv_cM(c + 4);
  const u64 sa = c[9], Ea = c[10], Ma = c[11], sb = c[12], Eb = c[13], Mb = c[14];
  bad |= tv_neq(sa, tv_fadd(c[0], tv_fmul(w, tv_fsub(c[4], c[0]))));
  bad |= tv_neq(sb, tv_fadd(c[4], tv_fmul(w, tv_fsub(c[0], c[4]))));
  bad |= tv_neq(Ea, tv_fadd(Ex, tv_fmul(w, tv_fsub(Ey, Ex))));
  bad |= tv_neq(Eb, tv_fadd(Ey, tv_fmul(w, tv_fsub(Ex, Ey))));
  bad |= tv_neq(Ma, tv_fadd(Mx, tv_fmul(w, tv_fsub(My, Mx))));
  bad |= tv_neq(Mb, tv_fadd(My, tv_fmul(w, tv_fsub(Mx, My))));
  const u64 d = c[15], dc = c[16], big = c[17], nzMb = c[19], Mbp = c[20], sub = c[21], zN = c[22];
  bad |= tv_neq(d, tv_fsub(Ea, Eb)) | TV_BAD(d > 253) | tv_isbit(big) | tv_neq(big, (u64)(d > 27));  // PIN_CHK_BIG
  bad |= tv_neq(dc, tv_fsub(d, tv_fmul(big, tv_fsub(d, 27))));
  bad |= tv_chk_zero(Mb, c[18], tv_fsub(1, nzMb));
  bad |= tv_neq(Mbp, tv_fadd(Mb, tv_fmul(big, tv_fsub(nzMb, Mb))));
  bad |= tv_isbit(sub) | tv_neq(sub, tv_cxor(sa, sb));
  const u64 N = tv_fadd(tv_fmul(Ma, 1ull << (dc & 63)), tv_fmul(tv_fsub(1, tv_fmul(2, sub)), Mbp));
  bad |= tv_neq(c[TV_CORE0 + K_N], N) | TV_BAD(N >> 52) | tv_chk_zero(N, c[23], zN);
  const u64 s = tv_fmul(sa, tv_fsub(1, tv_fmul(zN, sub)));
  bad |= tv_chk_bind(c, N, 0, (i64)(Ea & 0x3FF) - (i64)(dc & 63), s);  // masks keep honest values
  return bad;
}

TV_DEV u32 tv_chk_div(const u64* c, u32 xb, u32 yb) {
  u32 bad = tv_chk_un(c) | tv_chk_un(c + 4) | tv_chk_core(c);
  bad |= tv_neq(tv_cbits(c), xb) | tv_neq(tv_cbits(c + 4), yb);
  const u64 Mx = tv_cM(c), My = tv_cM(c + 4);
  const u64 Lx = c[8], Ly = c[9], D1 = c[10], q1 = c[11], sel = c[12], D = c[13], q = c[14];
  const u64 rem = c[15], ex = c[17], zx = c[18], zy = c[21];
  bad |= tv_neq(Lx, tv_bitlen(Mx)) | tv_neq(Ly, tv_bitlen(My));
  bad |= tv_neq(D1, 25 + Ly - Lx) | TV_BAD(D1 > 60);
  // q1 = floor(Mx 2^D1 / My): q1 My <= Mx 2^D1 < (q1 + 1) My
  const u64 n1 = Mx << (D1 & 63);
  bad |= TV_BAD(q1 * My > n1) | TV_BAD(n1 >= (q1 + 1) * My) | TV_BAD(q1 >> 26);
  bad |= tv_isbit(sel) | tv_neq(sel, (u64)(q1 < (1ull << 25))) | tv_neq(D, D1 + sel);
  // q My + rem = Mx 2^D, rem < My, q in [2^25, 2^26) unless x = 0
  const u64 nn = Mx << (D & 63);
  bad |= tv_neq(tv_fadd(tv_fmul(q, My), rem), tv_fmul(Mx, 1ull << (D & 63)));
  bad |= TV_BAD(q * My + rem != nn) | TV_BAD(rem >= My);
  bad |= TV_BAD((1ull ^ zx) & (u64)((q >> 25) != 1)) | TV_BAD(q >> 26) | TV_BAD(zx & tv_nz(q));
  bad |= tv_chk_zero(rem, c[16], tv_fsub(1, ex)) | tv_chk_zero(Mx, c[19], zx) | tv_chk_zero(My, c[20], zy) | TV_BAD(zy);
  const i64 eraw = (i64)tv_cE(c) - (i64)tv_cE(c + 4) - (i64)(D & 63) + 150;  // D <= 61 when accepted
  bad |= tv_chk_bind(c, q, ex, eraw, tv_cxor(c[0], c[4]));
  for (int i = 22; i < TV_CORE0; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

TV_DEV u32 tv_chk_sqrt(const u64* c, u32 xb) {
  u32 bad = tv_chk_un(c) | tv_chk_core(c);
  bad |= tv_neq(tv_cbits(c), xb);
  const u64 Mx = tv_cM(c), Ex = tv_cE(c);
  const u64 Lx = c[4], par = c[5], cc = c[6], k = c[7], q = c[8], rem = c[9], ex = c[11], zx = c[12], neg = c[14];
  bad |= tv_neq(Lx, tv_bitlen(Mx)) | tv_isbit(par) | tv_neq(par, Ex & 1ull);
  bad |= tv_neq(cc, (52 - (Lx + par)) >> 1) | TV_BAD(Lx + par > 52) | tv_neq(k, par + 2 * cc);
  const u64 Nn = Mx << (k & 63);
  bad |= tv_neq(tv_fmul(Mx, 1ull << (k & 63)), Nn) | TV_BAD((1ull ^ zx) & (u64)((Nn >> 50) == 0)) | TV_BAD((Nn >> 52) != 0);
  bad |= TV_BAD(q >> 26) | tv_neq(tv_fadd(tv_fmul(q, q), rem), Nn) | TV_BAD(rem > 2 * q);
  bad |= tv_chk_zero(rem, c[10], tv_fsub(1, ex)) | tv_chk_zero(Mx, c[13], zx);
  bad |= tv_isbit(neg) | tv_neq(neg, tv_fmul(c[0], tv_fsub(1, zx))) | TV_BAD(neg);
  const i64 eraw = (((i64)Ex - (i64)(par & 1)) >> 1) + 75 - (i64)(cc & 63);  // cc <= 26 when accepted
  bad |= tv_chk_bind(c, q, ex, eraw, c[0]);
  for (int i = 15; i < TV_CORE0; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

TV_DEV u32 tv_chk_castin(const u64* c, u64 g, i32 exp2) {
  u32 bad = tv_chk_core(c);
  const u64 gg = c[0], neg = c[1], mag = c[2];
  bad |= tv_neq(gg, g) | TV_BAD(g >= TV_P) | tv_isbit(neg) | tv_neq(neg, (u64)(g > TV_HALF_P));
  bad |= tv_neq(mag, tv_fmul(g, tv_fsub(1, tv_fmul(2, neg)))) | TV_BAD(mag >> 62);
  bad |= tv_neq(c[3], tv_fi((i64)exp2));
  bad |= tv_chk_bind(c, mag, 0, 150 + (i64)exp2, neg);
  for (int i = 4; i < TV_CORE0; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

TV_DEV u32 tv_core_bits(const u64* c) {
  const u64* k = c + TV_CORE0;
  return tv_pack(k[K_S], k[K_E], k[K_F]);
}

// MIN (the A10 clamp, c = min(ratio, 1)): on non-negative finite words the
// IEEE order is the integer order of the keys bits & 0x7FFFFFFF, so
// out = w ? a : b, w = [key a < key b], is a mask select with no FP compare.
// A tie gives b. -0 counts as non-negative.
template <bool REC>
TV_DEV u32 tv_min_nonneg(u32 a, u32 b, u32* st, u64* c) {
  const u32 ka = a & 0x7FFFFFFFu, kb = b & 0x7FFFFFFFu;
  *st |= TV_ERR_NANINF * (u32)(((ka >> 23) == 255u) | ((kb >> 23) == 255u));
  *st |= TV_ERR_SIGN * (((a >> 31) & (u32)(ka != 0)) | ((b >> 31) & (u32)(kb != 0)));
  const u64 w = (u64)(ka < kb);
  const u32 out = (u32)tv_sel(w, a, b);
  if (REC) {
    for (int i = 0; i < TV_CELLS; i++) c[i] = 0;
    c[0] = a; c[1] = b; c[2] = ka; c[3] = kb; c[4] = w; c[5] = out;
  }
  return out;
}
TV_DEV u32 tv_min_out(const u64* c) { return (u32)c[5]; }

TV_DEV u32 tv_chk_min(const u64* c, u32 ab, u32 bb) {
  u32 bad = 0;
  for (int i = 0; i < TV_CELLS; i++) bad |= TV_BAD(c[i] >= TV_P);
  const u64 a = c[0], b = c[1], ka = c[2], kb = c[3], w = c[4];
  bad |= tv_neq(a, ab) | tv_neq(b, bb);
  bad |= tv_neq(ka, a & 0x7FFFFFFFull) | tv_neq(kb, b & 0x7FFFFFFFull);
  bad |= TV_BAD((a >> 31) & (u64)(ka != 0)) | TV_BAD((b >> 31) & (u64)(kb != 0));
  bad |= TV_BAD((ka >> 23) == 255) | TV_BAD((kb >> 23) == 255);
  bad |= tv_isbit(w) | tv_neq(w, (u64)(ka < kb));
  bad |= tv_neq(c[5], tv_fadd(b, tv_fmul(w, tv_fsub(a, b))));
  for (int i = TV_FRONT_MIN; i < TV_CELLS; i++) bad |= TV_BAD(c[i] != 0);
  return bad;
}

// cnt[0] += [bad != 0], cnt[1] += [bad == 0] over the items with in = 1. On a
// device every lane of a full warp calls it (no early return); lane 0 adds the
// warp sums.
#ifdef TV_CPU_SHIM
TV_DEV void tv_count(u32* cnt, u32 in, u32 bad) {
  cnt[0] += in & (u32)(bad != 0);
  cnt[1] += in & (u32)(bad == 0);
}
#else
TV_DEV void tv_count(u32* cnt, u32 in, u32 bad) {
  u32 nb = in & (u32)(bad != 0), ng = in & (u32)(bad == 0);
  for (int x = 16; x > 0; x >>= 1) {
    nb += __shfl_xor_sync(0xFFFFFFFFu, nb, x);
    ng += __shfl_xor_sync(0xFFFFFFFFu, ng, x);
  }
  if ((threadIdx.x & 31u) == 0) {
    atomicAdd(cnt, nb);
    atomicAdd(cnt + 1, ng);
  }
}
#endif

// ---------------------------------------------------------------------------------------
// Kernels: 1 thread per item. `cells` is nullptr (no record) or n * 48 u64.

TV_KERNEL void tv_unpack_kernel(u32 n, const u32* a, u32* out, u32* st, u64* cells) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  u32 s = 0;
  TvUn u;
  if (cells != nullptr) u = tv_unpack<true>(a[i], &s, cells + (size_t)i * TV_CELLS);
  else u = tv_unpack<false>(a[i], &s, nullptr);
  out[i] = tv_bits(u);
  st[i] = s;
}

template <int OP>
TV_KERNEL void tv_op_kernel(u32 n, const u32* a, const u32* b, const u64* ga, i32 exp2, u32* out, u32* st, u64* cells) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  u32 s = 0;
  u64* c = cells == nullptr ? nullptr : cells + (size_t)i * TV_CELLS;
  u32 r = 0;
#define TV_RUN(REC)                                                                          \
  if (OP == TV_OP_CASTIN) {                                                                  \
    r = tv_bits(tv_cast_in<REC>(ga[i], exp2, &s, c));                                        \
  } else {                                                                                   \
    const TvUn x = tv_unpack_bits(a[i], &s);                                                 \
    const TvUn y = tv_unpack_bits(OP == TV_OP_SQRT ? a[i] : b[i], &s);                       \
    if (OP == TV_OP_MUL) r = tv_bits(tv_mul<REC>(x, y, &s, c));                              \
    if (OP == TV_OP_ADD) r = tv_bits(tv_add<REC>(x, y, &s, c));                              \
    if (OP == TV_OP_DIV) r = tv_bits(tv_div<REC>(x, y, &s, c));                              \
    if (OP == TV_OP_SQRT) r = tv_bits(tv_sqrt<REC>(x, &s, c));                               \
  }
  if (c != nullptr) { TV_RUN(true) } else { TV_RUN(false) }
#undef TV_RUN
  out[i] = r;
  st[i] = s;
}

template <int OP>
TV_KERNEL void tv_verify_kernel(u32 n, const u32* a, const u32* b, const u64* ga, i32 exp2, const u64* cells, u32* fail) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u64* c = cells + (size_t)i * TV_CELLS;
  u32 bad = 0;
  if (OP == TV_OP_UNPACK) bad = tv_chk_unpack(c, a[i]);
  if (OP == TV_OP_MUL) bad = tv_chk_mul(c, a[i], b[i]);
  if (OP == TV_OP_ADD) bad = tv_chk_add(c, a[i], b[i]);
  if (OP == TV_OP_DIV) bad = tv_chk_div(c, a[i], b[i]);
  if (OP == TV_OP_SQRT) bad = tv_chk_sqrt(c, a[i]);
  if (OP == TV_OP_CASTIN) bad = tv_chk_castin(c, ga[i], exp2);
  fail[i] = bad;
}

// ---------------------------------------------------------------------------------------
// AdamW step (spec 4.5): PyTorch non-fused op order, every op RNE, no FMA.
//   g1 = g c; w1 = w fac; m1 = b1 m + (1 - b1) g1; v1 = b2 v + (1 - b2) (g1 g1);
//   den = sqrt(v1) / bc2s + eps; w2 = w1 + (-step) (m1 / den).
// 8 mul (incl. the clip), 4 add, 2 div, 1 sqrt. All scalars are FP32 bit patterns.
// `dmask[i] != 0` picks the decay factor `wdfac`, else the factor is 1.0 (same shape).

struct TvAdamParams {
  u32 c;       // clip coefficient
  u32 wdfac;   // 1 - lr * lambda
  u32 b1, omb1, b2, omb2;
  u32 bc2s;    // sqrt(bias correction 2)
  u32 eps;
  u32 negstep; // -(lr / bias correction 1)
};
// The public A9 words (decision C-D4). The clip coefficient is not one of them:
// the device-clip kernels read it from d_clip_c[0], written by the A10 tail.
struct TvAdamHyper {
  u32 wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep;
};
TV_DEV TvAdamHyper tv_hyper_of(const TvAdamParams& P) {
  TvAdamHyper H;
  H.wdfac = P.wdfac; H.b1 = P.b1; H.omb1 = P.omb1; H.b2 = P.b2;
  H.omb2 = P.omb2; H.bc2s = P.bc2s; H.eps = P.eps; H.negstep = P.negstep;
  return H;
}
#define TV_ADAM_OPS 15
enum { AO_G1 = 0, AO_W1, AO_T1, AO_T2, AO_M1, AO_GG, AO_T3, AO_T4, AO_V1, AO_SV, AO_DD, AO_DEN, AO_U, AO_T5, AO_W2 };

template <bool REC>
TV_DEV void tv_adam_item(const u32 wb, const u32 mb, const u32 vb, const u32 gb, const u32 dm, const u32 cb,
                         const TvAdamHyper& P, u32* w2o, u32* m1o, u32* v1o, u32* st, u64* c) {
#define TV_A(op) (REC ? c + (size_t)(op) * TV_CELLS : nullptr)
  u32 s = 0;
  const u32 dmk = (u32)0 - (u32)(dm != 0);
  const u32 facb = (P.wdfac & dmk) | (0x3F800000u & ~dmk);
  const TvUn w = tv_unpack_bits(wb, &s), m = tv_unpack_bits(mb, &s), v = tv_unpack_bits(vb, &s), g = tv_unpack_bits(gb, &s);
  const TvUn cc = tv_unpack_bits(cb, &s), fac = tv_unpack_bits(facb, &s);
  const TvUn b1 = tv_unpack_bits(P.b1, &s), omb1 = tv_unpack_bits(P.omb1, &s);
  const TvUn b2 = tv_unpack_bits(P.b2, &s), omb2 = tv_unpack_bits(P.omb2, &s);
  const TvUn bc2s = tv_unpack_bits(P.bc2s, &s), eps = tv_unpack_bits(P.eps, &s), nst = tv_unpack_bits(P.negstep, &s);
  const TvUn g1 = tv_mul<REC>(g, cc, &s, TV_A(AO_G1));
  const TvUn w1 = tv_mul<REC>(w, fac, &s, TV_A(AO_W1));
  const TvUn t1 = tv_mul<REC>(b1, m, &s, TV_A(AO_T1));
  const TvUn t2 = tv_mul<REC>(omb1, g1, &s, TV_A(AO_T2));
  const TvUn m1 = tv_add<REC>(t1, t2, &s, TV_A(AO_M1));
  const TvUn gg = tv_mul<REC>(g1, g1, &s, TV_A(AO_GG));
  const TvUn t3 = tv_mul<REC>(b2, v, &s, TV_A(AO_T3));
  const TvUn t4 = tv_mul<REC>(omb2, gg, &s, TV_A(AO_T4));
  const TvUn v1 = tv_add<REC>(t3, t4, &s, TV_A(AO_V1));
  const TvUn sv = tv_sqrt<REC>(v1, &s, TV_A(AO_SV));
  const TvUn dd = tv_div<REC>(sv, bc2s, &s, TV_A(AO_DD));
  const TvUn den = tv_add<REC>(dd, eps, &s, TV_A(AO_DEN));
  const TvUn u = tv_div<REC>(m1, den, &s, TV_A(AO_U));
  const TvUn t5 = tv_mul<REC>(nst, u, &s, TV_A(AO_T5));
  const TvUn w2 = tv_add<REC>(w1, t5, &s, TV_A(AO_W2));
#undef TV_A
  *w2o = tv_bits(w2);
  *m1o = tv_bits(m1);
  *v1o = tv_bits(v1);
  *st = s;
}

// n items; `dmask` may be nullptr (every parameter decays); `cells` may be nullptr (no record,
// else n * 15 * 48 u64, item-major, op order AO_*).
template <bool REC>
TV_KERNEL void tv_adamw_kernel(u32 n, const u32* w, const u32* m, const u32* v, const u32* g, const unsigned char* dmask,
                               TvAdamParams P, u32* w_out, u32* m_out, u32* v_out, u32* st, u64* cells) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 dm = dmask == nullptr ? 1u : (u32)dmask[i];
  u64* c = REC ? cells + (size_t)i * TV_ADAM_OPS * TV_CELLS : nullptr;
  tv_adam_item<REC>(w[i], m[i], v[i], g[i], dm, P.c, tv_hyper_of(P), w_out + i, m_out + i, v_out + i, st + i, c);
}

// The same step with the clip coefficient read from device memory (TV-C07):
// c is never a kernel argument. Every thread reads the 1 word d_clip_c[0].
template <bool REC>
TV_KERNEL void tv_adamw_dc_kernel(u32 n, const u32* w, const u32* m, const u32* v, const u32* g, const unsigned char* dmask,
                                  TvAdamHyper H, const u32* d_clip_c, u32* w_out, u32* m_out, u32* v_out, u32* st,
                                  u64* cells) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 dm = dmask == nullptr ? 1u : (u32)dmask[i];
  u64* c = REC ? cells + (size_t)i * TV_ADAM_OPS * TV_CELLS : nullptr;
  tv_adam_item<REC>(w[i], m[i], v[i], g[i], dm, d_clip_c[0], H, w_out + i, m_out + i, v_out + i, st + i, c);
}

// Chain verifier for the 15 records of one item, 1 launch per record (OP = AO_*, in order):
// the fused 15-check kernel spilled secret cells to local memory. Each operand is a public
// input or the output bits read back from an earlier record's cells. Launch AO_G1 writes
// `fail`, the others OR into it; launch AO_W2 also binds `w_out`, `m_out`, `v_out`.
template <int OP>
TV_DEV u32 tv_adam_chk(u32 i, const u32* w, const u32* m, const u32* v, const u32* g, const unsigned char* dmask, u32 cb,
                       const TvAdamHyper& P, const u32* w_out, const u32* m_out, const u32* v_out, const u64* cells) {
  const u64* r = cells + (size_t)i * TV_ADAM_OPS * TV_CELLS;
#define TV_R(op) (r + (size_t)(op) * TV_CELLS)
#define TV_O(op) tv_core_bits(TV_R(op))
  u32 bad = 0;
  if (OP == AO_G1) bad = tv_chk_mul(TV_R(AO_G1), g[i], cb);
  if (OP == AO_W1) {
    const u32 dm = dmask == nullptr ? 1u : (u32)dmask[i];
    const u32 dmk = (u32)0 - (u32)(dm != 0);
    bad = tv_chk_mul(TV_R(AO_W1), w[i], (P.wdfac & dmk) | (0x3F800000u & ~dmk));
  }
  if (OP == AO_T1) bad = tv_chk_mul(TV_R(AO_T1), P.b1, m[i]);
  if (OP == AO_T2) bad = tv_chk_mul(TV_R(AO_T2), P.omb1, TV_O(AO_G1));
  if (OP == AO_M1) bad = tv_chk_add(TV_R(AO_M1), TV_O(AO_T1), TV_O(AO_T2));
  if (OP == AO_GG) bad = tv_chk_mul(TV_R(AO_GG), TV_O(AO_G1), TV_O(AO_G1));
  if (OP == AO_T3) bad = tv_chk_mul(TV_R(AO_T3), P.b2, v[i]);
  if (OP == AO_T4) bad = tv_chk_mul(TV_R(AO_T4), P.omb2, TV_O(AO_GG));
  if (OP == AO_V1) bad = tv_chk_add(TV_R(AO_V1), TV_O(AO_T3), TV_O(AO_T4));
  if (OP == AO_SV) bad = tv_chk_sqrt(TV_R(AO_SV), TV_O(AO_V1));
  if (OP == AO_DD) bad = tv_chk_div(TV_R(AO_DD), TV_O(AO_SV), P.bc2s);
  if (OP == AO_DEN) bad = tv_chk_add(TV_R(AO_DEN), TV_O(AO_DD), P.eps);
  if (OP == AO_U) bad = tv_chk_div(TV_R(AO_U), TV_O(AO_M1), TV_O(AO_DEN));
  if (OP == AO_T5) bad = tv_chk_mul(TV_R(AO_T5), P.negstep, TV_O(AO_U));
  if (OP == AO_W2) {
    bad = tv_chk_add(TV_R(AO_W2), TV_O(AO_W1), TV_O(AO_T5));
    bad |= tv_neq(TV_O(AO_W2), w_out[i]) | tv_neq(TV_O(AO_M1), m_out[i]) | tv_neq(TV_O(AO_V1), v_out[i]);
  }
#undef TV_R
#undef TV_O
  return bad;
}

template <int OP>
TV_KERNEL void tv_adamw_verify_kernel(u32 n, const u32* w, const u32* m, const u32* v, const u32* g, const unsigned char* dmask,
                                      TvAdamParams P, const u32* w_out, const u32* m_out, const u32* v_out, const u64* cells,
                                      u32* fail) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 bad = tv_adam_chk<OP>(i, w, m, v, g, dmask, P.c, tv_hyper_of(P), w_out, m_out, v_out, cells);
  fail[i] = OP == AO_G1 ? bad : (fail[i] | bad);
}

// The device-clip chain verifier: AO_G1 binds the record to d_clip_c[0].
template <int OP>
TV_KERNEL void tv_adamw_dc_verify_kernel(u32 n, const u32* w, const u32* m, const u32* v, const u32* g,
                                         const unsigned char* dmask, TvAdamHyper H, const u32* d_clip_c, const u32* w_out,
                                         const u32* m_out, const u32* v_out, const u64* cells, u32* fail) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 cb = OP == AO_G1 ? d_clip_c[0] : 0u;
  const u32 bad = tv_adam_chk<OP>(i, w, m, v, g, dmask, cb, H, w_out, m_out, v_out, cells);
  fail[i] = OP == AO_G1 ? bad : (fail[i] | bad);
}

// ---------------------------------------------------------------------------------------
// A10 (TV-C07, decision C-D2): nu = SUM g_i^2 as 1 perfect binary tree over
// 2^L leaves (g padded with +0), every square and add an RNE record, then the
// tail norm = sqrt(nu), den = norm + clip_eps, ratio = max_norm / den,
// c = min(ratio, 1) (4 records). Level l keeps its first n_l = ceil(n / 2^l)
// nodes: a later node roots an all-pad subtree, whose sum is +0 exactly, so it
// is read as +0 and not stored. The right child exists iff 2j + 1 < n_{l-1}
// (a public index). Records: level 0, then each level, then the tail.
// c is written to d_clip_c[0] only; no kernel takes it as an argument.

TV_KERNEL void tv_a10_sq_kernel(u32 n, const u32* g, u64* rec, u32* val, u32* st) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  u32 s = 0;
  const TvUn x = tv_unpack_bits(g[i], &s);
  val[i] = tv_bits(tv_mul<true>(x, x, &s, rec + (size_t)i * TV_CELLS));
  st[i] = s;
}

TV_KERNEL void tv_a10_add_kernel(u32 n_out, u32 n_in, const u32* vin, u64* rec, u32* vout, u32* st) {
  const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_out) return;
  const u32 k = 2 * j + 1;
  const u32 yb = k < n_in ? vin[k] : 0u;
  u32 s = 0;
  const TvUn x = tv_unpack_bits(vin[2 * j], &s), y = tv_unpack_bits(yb, &s);
  vout[j] = tv_bits(tv_add<true>(x, y, &s, rec + (size_t)j * TV_CELLS));
  st[j] |= s;
}

// The 4 tail records from the root word; returns c. max_norm, clip_eps > 0.
TV_DEV u32 tv_a10_tail(u32 rootb, u32 max_norm, u32 clip_eps, u64* rec, u32* s) {
  *s |= TV_ERR_HYPER * (tv_not_pos(max_norm) | tv_not_pos(clip_eps));
  const TvUn nu = tv_unpack_bits(rootb, s);
  const TvUn mx = tv_unpack_bits(max_norm, s), ce = tv_unpack_bits(clip_eps, s);
  const TvUn nrm = tv_sqrt<true>(nu, s, rec);
  const TvUn den = tv_add<true>(nrm, ce, s, rec + TV_CELLS);
  const TvUn rat = tv_div<true>(mx, den, s, rec + 2 * TV_CELLS);
  return tv_min_nonneg<true>(tv_bits(rat), TV_ONE_BITS, s, rec + 3 * TV_CELLS);
}

TV_KERNEL void tv_a10_tail_kernel(const u32* vroot, u32 max_norm, u32 clip_eps, u64* rec, u32* d_clip_c, u32* st) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  u32 s = 0;
  d_clip_c[0] = tv_a10_tail(vroot[0], max_norm, clip_eps, rec, &s);
  st[0] |= s;
}

TV_KERNEL void tv_a10_sq_verify_kernel(u32 n, const u32* g, const u64* rec, u32* cnt) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 bad = 0;
  if (i < n) bad = tv_chk_mul(rec + (size_t)i * TV_CELLS, g[i], g[i]);
  tv_count(cnt, (u32)(i < n), bad);
}

TV_KERNEL void tv_a10_add_verify_kernel(u32 n_out, u32 n_in, const u64* rin, const u64* rout, u32* cnt) {
  const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  u32 bad = 0;
  if (j < n_out) {
    const u32 k = 2 * j + 1;
    // k < n_in as bit math (n_in <= 2^31): no predicate to park in a GPR
    const u32 has = (k - n_in) >> 31;
    const u32 yb = tv_core_bits(rin + (size_t)(k - (has ^ 1u)) * TV_CELLS) & (0u - has);
    bad = tv_chk_add(rout + (size_t)j * TV_CELLS, tv_core_bits(rin + (size_t)(2 * j) * TV_CELLS), yb);
  }
  tv_count(cnt, (u32)(j < n_out), bad);
}

enum { A10_SV = 0, A10_DEN, A10_RAT, A10_MIN, A10_TAIL };
// 1 launch per tail record (K = A10_*). A10_MIN binds d_clip_c[0] and writes
// the verified c to d_clip_v[0], the only c the A9 verifier reads.
template <int K>
TV_KERNEL void tv_a10_tail_verify_kernel(const u64* rroot, const u64* rec, u32 max_norm, u32 clip_eps, const u32* d_clip_c,
                                         u32* d_clip_v, u32* cnt) {
  const u32 t = blockIdx.x * blockDim.x + threadIdx.x;
  u32 bad = 0;
  if (t == 0) {
    if (K == A10_SV) bad = tv_chk_sqrt(rec, tv_core_bits(rroot));
    if (K == A10_DEN) bad = tv_chk_add(rec + TV_CELLS, tv_core_bits(rec), clip_eps) | tv_not_pos(clip_eps);
    if (K == A10_RAT) bad = tv_chk_div(rec + 2 * TV_CELLS, max_norm, tv_core_bits(rec + TV_CELLS)) | tv_not_pos(max_norm);
    if (K == A10_MIN) {
      const u64* q = rec + 3 * TV_CELLS;
      bad = tv_chk_min(q, tv_core_bits(rec + 2 * TV_CELLS), TV_ONE_BITS) | tv_neq(d_clip_c[0], tv_min_out(q));
      d_clip_v[0] = tv_min_out(q);
    }
  }
  tv_count(cnt, (u32)(t == 0), bad);
}

// C-D4: the public A9 words of step t (1 thread, t - 1 RNE products per power;
// t is public). hp = {lr, wd, beta1, beta2, eps}; out = {wdfac, b1, omb1, b2,
// omb2, bc2s, eps, negstep, b1_pow, b2_pow, bc1, bc2, inv_bc1, inv_sqrt_bc2}.
#define TV_HYPER_IN 5
#define TV_HYPER_WORDS 14
TV_DEV TvUn tv_neg(const TvUn& x) {
  TvUn r = x;
  r.s = x.s ^ 1ull;
  return r;
}
TV_KERNEL void tv_adam_hyper_kernel(const u32* hp, u32 t, u32* out, u32* st) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  u32 s = TV_ERR_HYPER * ((u32)(1ull ^ tv_nz(t)) | tv_not_pos(hp[0]) | tv_not_nonneg(hp[1]) | tv_not_unit(hp[2]) |
                          tv_not_unit(hp[3]) | tv_not_pos(hp[4]));
  const TvUn lr = tv_unpack_bits(hp[0], &s), wd = tv_unpack_bits(hp[1], &s);
  const TvUn b1 = tv_unpack_bits(hp[2], &s), b2 = tv_unpack_bits(hp[3], &s);
  const TvUn ep = tv_unpack_bits(hp[4], &s), one = tv_unpack_bits(TV_ONE_BITS, &s);
  TvUn p1 = b1, p2 = b2;
  for (u32 k = 1; k < t; k++) {
    p1 = tv_mul<false>(p1, b1, &s, nullptr);
    p2 = tv_mul<false>(p2, b2, &s, nullptr);
  }
  const TvUn bc1 = tv_add<false>(one, tv_neg(p1), &s, nullptr);
  const TvUn bc2 = tv_add<false>(one, tv_neg(p2), &s, nullptr);
  const TvUn bc2s = tv_sqrt<false>(bc2, &s, nullptr);
  out[0] = tv_bits(tv_add<false>(one, tv_neg(tv_mul<false>(lr, wd, &s, nullptr)), &s, nullptr));
  out[1] = tv_bits(b1);
  out[2] = tv_bits(tv_add<false>(one, tv_neg(b1), &s, nullptr));
  out[3] = tv_bits(b2);
  out[4] = tv_bits(tv_add<false>(one, tv_neg(b2), &s, nullptr));
  out[5] = tv_bits(bc2s);
  out[6] = tv_bits(ep);
  out[7] = tv_bits(tv_div<false>(lr, bc1, &s, nullptr)) ^ 0x80000000u;
  out[8] = tv_bits(p1);
  out[9] = tv_bits(p2);
  out[10] = tv_bits(bc1);
  out[11] = tv_bits(bc2);
  out[12] = tv_bits(tv_div<false>(one, bc1, &s, nullptr));
  out[13] = tv_bits(tv_div<false>(one, bc2s, &s, nullptr));
  st[0] = s;
}

// ---------------------------------------------------------------------------------------
// Optimizer utilities. Public indices only; a secret word is never branched on.

// P1-5 layout adapter: dst = src^T, src (rows x cols),
// dst[k rows + r] = src[r cols + k]. rows = 2^log_rows: shifts, not an integer
// division (which lowers to MUFU.RCP).
TV_KERNEL void tv_opt_transpose_kernel(u32 log_rows, u32 cols, const u32* src, u32* dst) {
  const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= (cols << log_rows)) return;
  const u32 k = j >> log_rows, r = j & ((1u << log_rows) - 1u);
  dst[j] = src[(size_t)r * cols + k];
}
TV_KERNEL void tv_opt_copy_kernel(u32 n, const u32* src, u32* dst) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = src[i];
}
// Montgomery form of each word: x R mod p, R = 2^64 mod p = 2^32 - 1.
TV_KERNEL void tv_opt_mont_kernel(u32 n, const u32* src, u64* dst) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = tv_fmul((u64)src[i], TV_EPS);
}
TV_KERNEL void tv_opt_xor_kernel(u32* buf, u64 idx, u32 mask) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  buf[idx] ^= mask;
}
// ---------------------------------------------------------------------------------------
// Negative controls: a malicious prover's consistent forgery of 1 record split
// (public debug data only). The forged record is rewritten with (q, G, rlo)
// and the core cells that follow from them; every record above it is proved
// again from the forged word, so only the forged record breaks a check.

TV_DEV u32 tv_core_resplit(u64* c, u64 q, u64 G, u64 rlo) {
  u64* k = c + TV_CORE0;
  const u64 Sr = tv_nz(rlo), S = Sr | k[K_EX], lsb = q & 1ull, inc = G & (S | lsb);
  const u64 out = q + inc, carry = (out >> 24) & 1ull, M = out - (carry << 23);
  const u64 h = (M >> 23) & 1ull, f = M & 0x7FFFFFull;
  const u64 E1 = tv_fadd(k[K_ERAW], k[K_D]), Efin = tv_fadd(E1, carry);
  const u64 e = Efin & tv_m(h);
  k[K_Q] = q; k[K_G] = G; k[K_RLO] = rlo; k[K_SR] = Sr; k[K_SS] = S; k[K_INV] = tv_inv(rlo);
  k[K_LSB] = lsb; k[K_INC] = inc; k[K_OUT] = out; k[K_CARRY] = carry;
  k[K_E1] = E1; k[K_EFIN] = Efin; k[K_E] = e; k[K_F] = f; k[K_H] = h;
  return tv_pack(k[K_S], e, f);
}

// A10: forge leaf 0, then prove node 0 of every level and the tail again.
TV_KERNEL void tv_a10_forge_spine_kernel(u32 n, u32 log_n, u64* rec, u32 max_norm, u32 clip_eps, u32* d_clip_c, u64 q,
                                         u64 G, u64 rlo) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  u32 s = 0;
  u32 vb = tv_core_resplit(rec, q, G, rlo);
  u64 off_in = 0, off = n;
  u32 nin = n;
  for (u32 l = 1; l <= log_n; l++) {
    const u32 nout = (nin + 1) / 2;
    const u32 yb = nin > 1 ? tv_core_bits(rec + (off_in + 1) * TV_CELLS) : 0u;
    const TvUn x = tv_unpack_bits(vb, &s), y = tv_unpack_bits(yb, &s);
    vb = tv_bits(tv_add<true>(x, y, &s, rec + off * TV_CELLS));
    off_in = off;
    off += nout;
    nin = nout;
  }
  d_clip_c[0] = tv_a10_tail(vb, max_norm, clip_eps, rec + off * TV_CELLS, &s);
}

// A9: forge AO_GG of item i, then prove AO_T4 .. AO_W2 again (the AdamW order).
TV_KERNEL void tv_adamw_forge_gg_kernel(TvAdamHyper H, u32 i, u64* cells, u32* w_out, u32* v_out, u64 q, u64 G, u64 rlo) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  u64* r = cells + (size_t)i * TV_ADAM_OPS * TV_CELLS;
#define TV_R(op) (r + (size_t)(op) * TV_CELLS)
  u32 s = 0;
  const TvUn gg = tv_unpack_bits(tv_core_resplit(TV_R(AO_GG), q, G, rlo), &s);
  const TvUn omb2 = tv_unpack_bits(H.omb2, &s), bc2s = tv_unpack_bits(H.bc2s, &s);
  const TvUn eps = tv_unpack_bits(H.eps, &s), nst = tv_unpack_bits(H.negstep, &s);
  const TvUn t3 = tv_unpack_bits(tv_core_bits(TV_R(AO_T3)), &s);
  const TvUn m1 = tv_unpack_bits(tv_core_bits(TV_R(AO_M1)), &s);
  const TvUn w1 = tv_unpack_bits(tv_core_bits(TV_R(AO_W1)), &s);
  const TvUn t4 = tv_mul<true>(omb2, gg, &s, TV_R(AO_T4));
  const TvUn v1 = tv_add<true>(t3, t4, &s, TV_R(AO_V1));
  const TvUn sv = tv_sqrt<true>(v1, &s, TV_R(AO_SV));
  const TvUn dd = tv_div<true>(sv, bc2s, &s, TV_R(AO_DD));
  const TvUn den = tv_add<true>(dd, eps, &s, TV_R(AO_DEN));
  const TvUn u = tv_div<true>(m1, den, &s, TV_R(AO_U));
  const TvUn t5 = tv_mul<true>(nst, u, &s, TV_R(AO_T5));
  const TvUn w2 = tv_add<true>(w1, t5, &s, TV_R(AO_W2));
#undef TV_R
  w_out[i] = tv_bits(w2);
  v_out[i] = tv_bits(v1);
}

// Flip the low bit of a record cell and keep it canonical (< p).
TV_KERNEL void tv_opt_flip_kernel(u64* buf, u64 idx) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  const u64 c = buf[idx], f = c ^ 1ull;
  buf[idx] = tv_sel((u64)(f < TV_P), f, c - 1);
}
TV_KERNEL void tv_opt_set_kernel(u32* buf, u64 idx, u32 val) {
  if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
  buf[idx] = val;
}
// cnt[0] += #(a != b), cnt[1] += #(a == b).
TV_KERNEL void tv_opt_cmp_kernel(u32 n, const u32* a, const u32* b, u32* cnt) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 bad = 0;
  if (i < n) bad = a[i] ^ b[i];
  tv_count(cnt, (u32)(i < n), bad);
}
// cnt[0] += #(a != 0), cnt[1] += #(a == 0).
TV_KERNEL void tv_opt_nz_kernel(u32 n, const u32* a, u32* cnt) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  u32 bad = 0;
  if (i < n) bad = a[i];
  tv_count(cnt, (u32)(i < n), bad);
}

// ---------------------------------------------------------------------------------------
// Host entry points for the FFI Probe wrappers (spec 3.0 step 4). In the CPU shim they run
// each item in a plain loop. 128 threads per block on a device.

extern "C" int tv_fp32_rne_adamw_launch(u32 n, const u32* w, const u32* m, const u32* v, const u32* g, const unsigned char* dmask,
                                        TvAdamParams P, u32* w_out, u32* m_out, u32* v_out, u32* st, u64* cells, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  if (cells != nullptr) TV_GO(n, tv_adamw_kernel<true>, n, w, m, v, g, dmask, P, w_out, m_out, v_out, st, cells);
  else TV_GO(n, tv_adamw_kernel<false>, n, w, m, v, g, dmask, P, w_out, m_out, v_out, st, cells);
  return (int)cudaGetLastError();
}

extern "C" int tv_fp32_rne_op_launch(int op, u32 n, const u32* a, const u32* b, const u64* ga, i32 exp2, u32* out, u32* st,
                                     u64* cells, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  switch (op) {  // public op code
    case TV_OP_UNPACK: TV_GO(n, tv_unpack_kernel, n, a, out, st, cells); break;
    case TV_OP_MUL: TV_GO(n, tv_op_kernel<TV_OP_MUL>, n, a, b, ga, exp2, out, st, cells); break;
    case TV_OP_ADD: TV_GO(n, tv_op_kernel<TV_OP_ADD>, n, a, b, ga, exp2, out, st, cells); break;
    case TV_OP_DIV: TV_GO(n, tv_op_kernel<TV_OP_DIV>, n, a, b, ga, exp2, out, st, cells); break;
    case TV_OP_SQRT: TV_GO(n, tv_op_kernel<TV_OP_SQRT>, n, a, b, ga, exp2, out, st, cells); break;
    case TV_OP_CASTIN: TV_GO(n, tv_op_kernel<TV_OP_CASTIN>, n, a, b, ga, exp2, out, st, cells); break;
    default: return (int)cudaErrorInvalidValue;
  }
  return (int)cudaGetLastError();
}

extern "C" int tv_fp32_rne_adamw_verify_launch(u32 n, const u32* w, const u32* m, const u32* v, const u32* g,
                                               const unsigned char* dmask, TvAdamParams P, const u32* w_out, const u32* m_out,
                                               const u32* v_out, const u64* cells, u32* fail, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
#define TV_AV(op) TV_GO(n, tv_adamw_verify_kernel<op>, n, w, m, v, g, dmask, P, w_out, m_out, v_out, cells, fail)
  TV_AV(AO_G1); TV_AV(AO_W1); TV_AV(AO_T1); TV_AV(AO_T2); TV_AV(AO_M1);
  TV_AV(AO_GG); TV_AV(AO_T3); TV_AV(AO_T4); TV_AV(AO_V1); TV_AV(AO_SV);
  TV_AV(AO_DD); TV_AV(AO_DEN); TV_AV(AO_U); TV_AV(AO_T5); TV_AV(AO_W2);
#undef TV_AV
  return (int)cudaGetLastError();
}

extern "C" int tv_fp32_rne_verify_launch(int op, u32 n, const u32* a, const u32* b, const u64* ga, i32 exp2, const u64* cells,
                                         u32* fail, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  switch (op) {  // public op code
    case TV_OP_UNPACK: TV_GO(n, tv_verify_kernel<TV_OP_UNPACK>, n, a, b, ga, exp2, cells, fail); break;
    case TV_OP_MUL: TV_GO(n, tv_verify_kernel<TV_OP_MUL>, n, a, b, ga, exp2, cells, fail); break;
    case TV_OP_ADD: TV_GO(n, tv_verify_kernel<TV_OP_ADD>, n, a, b, ga, exp2, cells, fail); break;
    case TV_OP_DIV: TV_GO(n, tv_verify_kernel<TV_OP_DIV>, n, a, b, ga, exp2, cells, fail); break;
    case TV_OP_SQRT: TV_GO(n, tv_verify_kernel<TV_OP_SQRT>, n, a, b, ga, exp2, cells, fail); break;
    case TV_OP_CASTIN: TV_GO(n, tv_verify_kernel<TV_OP_CASTIN>, n, a, b, ga, exp2, cells, fail); break;
    default: return (int)cudaErrorInvalidValue;
  }
  return (int)cudaGetLastError();
}

// Device-clip AdamW (TV-C07): the Rust driver binds these, never the scalar-c
// pair above (that pair serves the KAT harness on public vectors). The prover
// reads the prover's c; the verifier gets the A10 verifier's copy.
extern "C" int tv_fp32_rne_adamw_dc_launch(u32 n, const u32* w, const u32* m, const u32* v, const u32* g,
                                           const unsigned char* dmask, TvAdamHyper H, const u32* d_clip_c, u32* w_out,
                                           u32* m_out, u32* v_out, u32* st, u64* cells, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  if (d_clip_c == nullptr) return (int)cudaErrorInvalidValue;
  if (cells != nullptr) TV_GO(n, tv_adamw_dc_kernel<true>, n, w, m, v, g, dmask, H, d_clip_c, w_out, m_out, v_out, st, cells);
  else TV_GO(n, tv_adamw_dc_kernel<false>, n, w, m, v, g, dmask, H, d_clip_c, w_out, m_out, v_out, st, cells);
  return (int)cudaGetLastError();
}

extern "C" int tv_fp32_rne_adamw_dc_verify_launch(u32 n, const u32* w, const u32* m, const u32* v, const u32* g,
                                                  const unsigned char* dmask, TvAdamHyper H, const u32* d_clip_c,
                                                  const u32* w_out, const u32* m_out, const u32* v_out, const u64* cells,
                                                  u32* fail, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  if (d_clip_c == nullptr || cells == nullptr) return (int)cudaErrorInvalidValue;
#define TV_AV(op) TV_GO(n, tv_adamw_dc_verify_kernel<op>, n, w, m, v, g, dmask, H, d_clip_c, w_out, m_out, v_out, cells, fail)
  TV_AV(AO_G1); TV_AV(AO_W1); TV_AV(AO_T1); TV_AV(AO_T2); TV_AV(AO_M1);
  TV_AV(AO_GG); TV_AV(AO_T3); TV_AV(AO_T4); TV_AV(AO_V1); TV_AV(AO_SV);
  TV_AV(AO_DD); TV_AV(AO_DEN); TV_AV(AO_U); TV_AV(AO_T5); TV_AV(AO_W2);
#undef TV_AV
  return (int)cudaGetLastError();
}

// A10 records: n squares, ceil(n / 2^l) adds at level l = 1 .. log_n, 4 tail.
static inline u64 tv_a10_records(u32 n, u32 log_n) {
  u64 r = n;
  u32 m = n;
  for (u32 l = 1; l <= log_n; l++) {
    m = (m + 1) / 2;
    r += m;
  }
  return r + A10_TAIL;
}
extern "C" uint64_t tv_a10_record_count(u32 n, u32 log_n) { return tv_a10_records(n, log_n); }

// A10 prover: rec_cap records, va and vb hold n words each (level values,
// ping-pong), st n words (refusal bits, OR over the levels). Writes c to
// d_clip_c[0].
extern "C" int tv_a10_clip_launch(u32 n, u32 log_n, const u32* g, u64* rec, uint64_t rec_cap, u32* va, u32* vb, u32 max_norm,
                                  u32 clip_eps, u32* d_clip_c, u32* st, cudaStream_t stream) {
  if (n == 0 || log_n > 31 || (uint64_t)n > (1ull << log_n)) return (int)cudaErrorInvalidValue;
  if (rec_cap < tv_a10_records(n, log_n) || d_clip_c == nullptr) return (int)cudaErrorInvalidValue;
  TV_GO(n, tv_a10_sq_kernel, n, g, rec, va, st);
  u64 off = n;
  u32 nin = n;
  u32* src = va;
  u32* dst = vb;
  for (u32 l = 1; l <= log_n; l++) {
    const u32 nout = (nin + 1) / 2;
    TV_GO(nout, tv_a10_add_kernel, nout, nin, src, rec + off * TV_CELLS, dst, st);
    off += nout;
    nin = nout;
    u32* t = src;
    src = dst;
    dst = t;
  }
  TV_GO(1u, tv_a10_tail_kernel, src, max_norm, clip_eps, rec + off * TV_CELLS, d_clip_c, st);
  return (int)cudaGetLastError();
}

// A10 verifier: adds [reject, accept] counts of every record to cnt[0..2] and
// writes the verified c to d_clip_v[0] (the A9 verifier reads only that word).
extern "C" int tv_a10_verify_launch(u32 n, u32 log_n, const u32* g, const u64* rec, uint64_t rec_cap, u32 max_norm,
                                    u32 clip_eps, const u32* d_clip_c, u32* d_clip_v, u32* cnt, cudaStream_t stream) {
  if (n == 0 || log_n > 31 || (uint64_t)n > (1ull << log_n)) return (int)cudaErrorInvalidValue;
  if (rec_cap < tv_a10_records(n, log_n) || d_clip_c == nullptr || d_clip_v == nullptr) return (int)cudaErrorInvalidValue;
  TV_GO(n, tv_a10_sq_verify_kernel, n, g, rec, cnt);
  u64 off_in = 0, off = n;
  u32 nin = n;
  for (u32 l = 1; l <= log_n; l++) {
    const u32 nout = (nin + 1) / 2;
    TV_GO(nout, tv_a10_add_verify_kernel, nout, nin, rec + off_in * TV_CELLS, rec + off * TV_CELLS, cnt);
    off_in = off;
    off += nout;
    nin = nout;
  }
  const u64* root = rec + off_in * TV_CELLS;
  const u64* tail = rec + off * TV_CELLS;
  TV_GO(1u, tv_a10_tail_verify_kernel<A10_SV>, root, tail, max_norm, clip_eps, d_clip_c, d_clip_v, cnt);
  TV_GO(1u, tv_a10_tail_verify_kernel<A10_DEN>, root, tail, max_norm, clip_eps, d_clip_c, d_clip_v, cnt);
  TV_GO(1u, tv_a10_tail_verify_kernel<A10_RAT>, root, tail, max_norm, clip_eps, d_clip_c, d_clip_v, cnt);
  TV_GO(1u, tv_a10_tail_verify_kernel<A10_MIN>, root, tail, max_norm, clip_eps, d_clip_c, d_clip_v, cnt);
  return (int)cudaGetLastError();
}

// Negative controls (public debug data only): see the forge kernels.
extern "C" int tv_a10_forge_spine_launch(u32 n, u32 log_n, u64* rec, uint64_t rec_cap, u32 max_norm, u32 clip_eps,
                                         u32* d_clip_c, uint64_t q, uint64_t G, uint64_t rlo, cudaStream_t stream) {
  if (n == 0 || log_n > 31 || (uint64_t)n > (1ull << log_n)) return (int)cudaErrorInvalidValue;
  if (rec_cap < tv_a10_records(n, log_n) || d_clip_c == nullptr) return (int)cudaErrorInvalidValue;
  TV_GO(1u, tv_a10_forge_spine_kernel, n, log_n, rec, max_norm, clip_eps, d_clip_c, q, G, rlo);
  return (int)cudaGetLastError();
}
extern "C" int tv_adamw_forge_gg_launch(TvAdamHyper H, u32 i, u64* cells, u32* w_out, u32* v_out, uint64_t q, uint64_t G,
                                        uint64_t rlo, cudaStream_t stream) {
  if (cells == nullptr || w_out == nullptr || v_out == nullptr) return (int)cudaErrorInvalidValue;
  TV_GO(1u, tv_adamw_forge_gg_kernel, H, i, cells, w_out, v_out, q, G, rlo);
  return (int)cudaGetLastError();
}

extern "C" int tv_adam_hyper_launch(const u32* hp, u32 t, u32* out, u32* st, cudaStream_t stream) {
  if (t == 0) return (int)cudaErrorInvalidValue;
  TV_GO(1u, tv_adam_hyper_kernel, hp, t, out, st);
  return (int)cudaGetLastError();
}

extern "C" int tv_opt_transpose_launch(u32 log_rows, u32 cols, const u32* src, u32* dst, cudaStream_t stream) {
  if (log_rows > 31 || ((uint64_t)cols << log_rows) > 0xFFFFFFFFull) return (int)cudaErrorInvalidValue;
  if (cols == 0) return (int)cudaSuccess;
  TV_GO(cols << log_rows, tv_opt_transpose_kernel, log_rows, cols, src, dst);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_copy_launch(u32 n, const u32* src, u32* dst, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  TV_GO(n, tv_opt_copy_kernel, n, src, dst);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_mont_launch(u32 n, const u32* src, u64* dst, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  TV_GO(n, tv_opt_mont_kernel, n, src, dst);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_xor_launch(u32* buf, uint64_t idx, u32 mask, cudaStream_t stream) {
  TV_GO(1u, tv_opt_xor_kernel, buf, idx, mask);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_flip_launch(u64* buf, uint64_t idx, cudaStream_t stream) {
  TV_GO(1u, tv_opt_flip_kernel, buf, idx);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_set_launch(u32* buf, uint64_t idx, u32 val, cudaStream_t stream) {
  TV_GO(1u, tv_opt_set_kernel, buf, idx, val);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_cmp_launch(u32 n, const u32* a, const u32* b, u32* cnt, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  TV_GO(n, tv_opt_cmp_kernel, n, a, b, cnt);
  return (int)cudaGetLastError();
}
extern "C" int tv_opt_nz_launch(u32 n, const u32* a, u32* cnt, cudaStream_t stream) {
  if (n == 0) return (int)cudaSuccess;
  TV_GO(n, tv_opt_nz_kernel, n, a, cnt);
  return (int)cudaGetLastError();
}

// MUTANT HINTS for cuda/tv/mutants.sh (each edit must make the harness FAIL, the control PASS):
//   PIN_NORM_D 1 - eraw -> 2 - eraw        PIN_RLO drop the low bit of the mask    PIN_RNE_STICKY S = Sr
//   PIN_RNE_TIE G & S (ties down)          PIN_CARRY carry = 0                     PIN_OVF 254 -> 255
//   PIN_SWAP kx < ky -> kx > ky            PIN_ADD_CLAMP 27 -> 26                  PIN_ADD_STICKY 0 for nzMb
//   PIN_ZERO_SIGN s = sa                   PIN_DIV_SEL 1 << 25 -> 1 << 24          PIN_SQRT_PAR & 0
//   PIN_CAST_SIGN > -> <                   PIN_CHK_INC delete the check            PIN_CHK_BIG drop the d > 27 test

#endif  // TV_FP32_RNE_CU
