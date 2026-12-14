// fasr-cuda ext3.cuh: cubic extension GF(p^3) = GF(p)[X] / (X^3 - 7).
// field_id 0x474C0307. Element c0 + c1 X + c2 X^2, stored as 3 canonical u64,
// coordinate 0 first (the write_le bytes). 7 is not a cube mod p, so X^3 - 7
// is irreducible. Inputs canonical, outputs canonical. Host and device.
//
// Multiply forms (all KAT-checked against Python big ints, tests/kat3_*):
//   e3_mul        = e3_mul_school: 9 wide products, lazy 192-bit sums, 3
//                 reduces. Fewest SASS instructions of the 3 forms on sm_90
//   e3_mul_kara   Karatsuba, 6 wide products, lazy 192-bit combine (twin)
//   e3_mul_eager  Karatsuba, 6 reduced products, mod-p combine (twin)
// Sums of products: e3acc (Karatsuba, 6 lazy sums, reduce once) needs about
// half the instructions per term of a reduced running sum on sm_90.
// Lazy sums: a 128-bit accumulator overflows at 2 products of (p-1)^2, so
// every lazy sum uses 3 words (u192) and 1 reduce at the end, with
// 2^128 == -2^32 (mod p). Subtractions inside a lazy sum add a multiple of p
// (OFS = 2 p^2) first, so the integer never goes below 0.
// FASR_E3_PTX (device only): the 3 u192 helpers use PTX carry chains
// (add.cc/addc, sub.cc/subc, mad.lo.cc/madc.hi.cc); host code is unchanged.
#ifndef FASR_EXT3_CUH
#define FASR_EXT3_CUH

#include "gl64.cuh"
#ifdef FASR_E3_DEBUG
#include <assert.h>
#endif

namespace fasr {

constexpr uint64_t EXT3_W = 7;  // X^3 = 7
constexpr uint32_t EXT3_FIELD_ID = 0x474C0307u;
// Frobenius: omega = 7^((p-1)/3) = p - 2^32 == 2^128, omega^2 == 2^64 (mod p).
constexpr unsigned EXT3_FROB_K1 = 128;
constexpr unsigned EXT3_FROB_K2 = 64;

struct ext3 {
  uint64_t c0, c1, c2;
};

// 192-bit unsigned integer w2 2^128 + w1 2^64 + w0 for lazy sums.
struct u192 {
  uint64_t w0, w1, w2;
};

FASR_HD ext3 e3_make(uint64_t c0, uint64_t c1, uint64_t c2) { return ext3{c0, c1, c2}; }
FASR_HD ext3 e3_zero() { return ext3{0, 0, 0}; }
FASR_HD ext3 e3_one() { return ext3{1, 0, 0}; }
FASR_HD ext3 e3_from_base(uint64_t a) { return ext3{a, 0, 0}; }
FASR_HD bool e3_eq(ext3 a, ext3 b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2; }

// ---- canonical in and out --------------------------------------------------

FASR_HD bool e3_canonical(ext3 a) { return a.c0 < GL_P && a.c1 < GL_P && a.c2 < GL_P; }

// Any u64 is below 2p, so 1 conditional subtract gives x mod p.
FASR_HD uint64_t gl_canon(uint64_t x) { return x >= GL_P ? x - GL_P : x; }
FASR_HD ext3 e3_canon(ext3 a) { return ext3{gl_canon(a.c0), gl_canon(a.c1), gl_canon(a.c2)}; }

// 24 bytes, little endian, coordinate 0 first. Input must be canonical.
FASR_HD void e3_store_le(ext3 a, uint8_t* out) {
  const uint64_t c[3] = {a.c0, a.c1, a.c2};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 8; j++) out[8 * i + j] = (uint8_t)(c[i] >> (8 * j));
}

// Decoder: refuses (returns false, writes zero) a limb >= p; never reduces.
FASR_HD bool e3_load_le(const uint8_t* in, ext3* out) {
  uint64_t c[3] = {0, 0, 0};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 8; j++) c[i] |= (uint64_t)in[8 * i + j] << (8 * j);
  ext3 a{c[0], c[1], c[2]};
  bool ok = e3_canonical(a);
  *out = ok ? a : e3_zero();
  return ok;
}

// ---- add, sub, neg, scale ---------------------------------------------------

FASR_HD ext3 e3_add(ext3 a, ext3 b) {
  return ext3{gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)};
}
FASR_HD ext3 e3_sub(ext3 a, ext3 b) {
  return ext3{gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)};
}
FASR_HD ext3 e3_neg(ext3 a) { return ext3{gl_neg(a.c0), gl_neg(a.c1), gl_neg(a.c2)}; }

// Base element times extension element: 3 base products.
FASR_HD ext3 e3_scale(ext3 a, uint64_t m) {
  return ext3{gl_mul(a.c0, m), gl_mul(a.c1, m), gl_mul(a.c2, m)};
}

// 7 x = 8 x - x: 1 shift reduce, no general multiply.
static_assert(EXT3_W == 7, "gl_mul7 and u192_mul7 hard-code W = 7");
FASR_HD uint64_t gl_mul7(uint64_t x) { return gl_sub(gl_mul_pow2(x, 3), x); }

// ---- u192 helpers (plain C, or PTX carry chains under FASR_E3_PTX) --------

#if defined(__CUDA_ARCH__) && defined(FASR_E3_PTX)
#define FASR_E3_PTX_DEV 1
#endif

FASR_HD u192 u192_zero() { return u192{0, 0, 0}; }

FASR_HD u192 u192_prod(uint64_t a, uint64_t b) { return u192{a * b, gl_mulhi(a, b), 0}; }

FASR_HD void u192_add(u192& x, u192 y) {
#ifdef FASR_E3_PTX_DEV
  // 1 asm block: the carry flag does not survive between asm statements.
  asm("add.cc.u64 %0, %0, %3;\n\taddc.cc.u64 %1, %1, %4;\n\taddc.u64 %2, %2, %5;"
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(y.w0), "l"(y.w1), "l"(y.w2));
#else
  uint64_t l = x.w0 + y.w0;
  uint64_t c0 = l < y.w0;
  uint64_t m = x.w1 + y.w1;
  uint64_t c1 = m < y.w1;
  uint64_t m2 = m + c0;
  c1 += m2 < c0;
  x.w0 = l;
  x.w1 = m2;
  x.w2 += y.w2 + c1;
#endif
}

// x -= y; caller guarantees x >= y as integers.
FASR_HD void u192_sub(u192& x, u192 y) {
#ifdef FASR_E3_PTX_DEV
  asm("sub.cc.u64 %0, %0, %3;\n\tsubc.cc.u64 %1, %1, %4;\n\tsubc.u64 %2, %2, %5;"
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(y.w0), "l"(y.w1), "l"(y.w2));
#else
  uint64_t b0 = x.w0 < y.w0;
  uint64_t l = x.w0 - y.w0;
  uint64_t b1 = x.w1 < y.w1;
  uint64_t m = x.w1 - y.w1;
  b1 += m < b0;
  m -= b0;
  x.w0 = l;
  x.w1 = m;
  x.w2 = x.w2 - y.w2 - b1;
#endif
}

// Add the 128-bit product a b (a, b < 2^64) with carry into w2.
FASR_HD void u192_add_prod(u192& x, uint64_t a, uint64_t b) {
#ifdef FASR_E3_PTX_DEV
  asm("mad.lo.cc.u64 %0, %3, %4, %0;\n\tmadc.hi.cc.u64 %1, %3, %4, %1;\n\taddc.u64 %2, %2, 0;"
      : "+l"(x.w0), "+l"(x.w1), "+l"(x.w2)
      : "l"(a), "l"(b));
#else
  uint64_t lo = a * b, hi = gl_mulhi(a, b);
  uint64_t l = x.w0 + lo;
  uint64_t c0 = l < lo;
  uint64_t m = x.w1 + hi;
  uint64_t c1 = m < hi;
  uint64_t m2 = m + c0;
  c1 += m2 < c0;
  x.w0 = l;
  x.w1 = m2;
  x.w2 += c1;
#endif
}

// 7 x = 8 x - x as integers; caller keeps x < 2^189.
FASR_HD u192 u192_mul7(u192 x) {
  u192 e{x.w0 << 3, (x.w1 << 3) | (x.w0 >> 61), (x.w2 << 3) | (x.w1 >> 61)};
  u192_sub(e, x);
  return e;
}

// Canonical value of a u192: 2^128 == -2^32 (mod p). Any w2 < 2^64 is safe.
FASR_HD uint64_t u192_reduce(u192 x) {
  return gl_sub(gl_reduce(x.w1, x.w0), gl_reduce(x.w2 >> 32, x.w2 << 32));
}

// Single-fold reduce when x.w2 <= 2^32 - 2 (n = hh + (w2 << 32) <= p - 2, so
// y - GL_EPS cannot underflow at b = 1, c = 0). sm_90 uses a branchless PTX
// carry chain; host keeps u192_reduce.
FASR_HD uint64_t u192_reduce_lt32(u192 x) {
#ifdef FASR_E3_DEBUG
  assert(x.w2 <= (1ull << 32) - 2);
#endif
#if !defined(__CUDA_ARCH__)
  return u192_reduce(x);
#else
  const uint64_t hh = x.w1 >> 32, hl = x.w1 & GL_EPS;
  const uint64_t t1 = (hl << 32) - hl;
  const uint64_t n = hh + (x.w2 << 32);
#if __CUDA_ARCH__ == 900
  uint64_t y, mb, c;
  asm("{\n\t.reg .u64 x;\n\tsub.cc.u64 x, %3, %4;\n\tsubc.u64 %1, 0, 0;"
      "\n\tadd.cc.u64 %0, x, %5;\n\taddc.u64 %2, 0, 0;\n\t}"
      : "=l"(y), "=l"(mb), "=l"(c)
      : "l"(x.w0), "l"(n), "l"(t1));
  y += (c + mb) * GL_EPS;  // net wrap (c - b) * EPS mod 2^64
  return y >= GL_P ? y - GL_P : y;
#else
  uint64_t t0 = x.w0 - n;
  if (x.w0 < n) t0 -= GL_EPS;
  uint64_t r = t0 + t1;
  if (r < t0) r += GL_EPS;
  return r >= GL_P ? r - GL_P : r;
#endif
#endif
}

// 2 p^2 = 2^129 - 2^98 + 3 2^65 - 2^34 + 2: keeps lazy sums >= 0.
constexpr u192 E3_OFS = {0xFFFFFFFC00000002ULL, 0xFFFFFFFC00000005ULL, 0x0000000000000001ULL};

// ---- multiply ----------------------------------------------------------------

// Karatsuba with lazy 192-bit combine (test twin; more SASS than school).
// Pre-adds are canonical (gl_add): a raw sum is 65 bits and its product
// would not fit 128 bits. Products v_i, m_ij < p^2 < 2^128.
// Bounds (as integers, before the 3 reduces):
//   x12 = m12 + OFS - v1 - v2 in (0, 3 p^2); c0 = v0 + 7 x12 < 22 p^2 < 2^133
//   x01 = m01 + OFS - v0 - v1 in (0, 3 p^2); c1 = x01 + 7 v2 < 10 p^2
//   x02 = m02 + OFS - v0 - v2 in (0, 3 p^2); c2 = x02 + v1 < 4 p^2
// so w2 < 2^5 at every reduce. OFS = 2 p^2 == 0 (mod p).
FASR_HD ext3 e3_mul_kara(ext3 a, ext3 b) {
  u192 v0 = u192_prod(a.c0, b.c0);
  u192 v1 = u192_prod(a.c1, b.c1);
  u192 v2 = u192_prod(a.c2, b.c2);
  u192 m01 = u192_prod(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
  u192 m02 = u192_prod(gl_add(a.c0, a.c2), gl_add(b.c0, b.c2));
  u192 m12 = u192_prod(gl_add(a.c1, a.c2), gl_add(b.c1, b.c2));
  u192_add(m12, E3_OFS);
  u192_sub(m12, v1);
  u192_sub(m12, v2);
  u192 c0 = u192_mul7(m12);
  u192_add(c0, v0);
  u192_add(m01, E3_OFS);
  u192_sub(m01, v0);
  u192_sub(m01, v1);
  u192_add(m01, u192_mul7(v2));
  u192_add(m02, E3_OFS);
  u192_sub(m02, v0);
  u192_sub(m02, v2);
  u192_add(m02, v1);
  return ext3{u192_reduce(c0), u192_reduce(m01), u192_reduce(m02)};
}

// Schoolbook with lazy sums: 9 products, no subtraction.
// Bounds: B0 = a1b2 + a2b1 < 2 p^2; c0 = A0 + 7 B0 < 15 p^2; c1 = A1 + 7 B1
// < 9 p^2; c2 = A2 < 3 p^2. So w2 < 2^4 at every reduce.
FASR_HD ext3 e3_mul_school(ext3 a, ext3 b) {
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
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
}

// The shipped multiply.
FASR_HD ext3 e3_mul(ext3 a, ext3 b) { return e3_mul_school(a, b); }

// Karatsuba, every product reduced, mod-p combine (recipe 3 form; test twin).
FASR_HD ext3 e3_mul_eager(ext3 a, ext3 b) {
  uint64_t v0 = gl_mul(a.c0, b.c0), v1 = gl_mul(a.c1, b.c1), v2 = gl_mul(a.c2, b.c2);
  uint64_t m01 = gl_mul(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
  uint64_t m02 = gl_mul(gl_add(a.c0, a.c2), gl_add(b.c0, b.c2));
  uint64_t m12 = gl_mul(gl_add(a.c1, a.c2), gl_add(b.c1, b.c2));
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
  return ext3{c0, c1, c2};
}

// Square: 6 products, lazy. c0 = a0^2 + 14 a1a2 < 15 p^2; c1 = 2 a0a1 +
// 7 a2^2 < 9 p^2; c2 = 2 a0a2 + a1^2 < 3 p^2.
FASR_HD ext3 e3_sqr(ext3 a) {
  u192 t12 = u192_prod(a.c1, a.c2);
  u192_add(t12, t12);
  u192 c0 = u192_mul7(t12);
  u192_add_prod(c0, a.c0, a.c0);
  u192 c1 = u192_mul7(u192_prod(a.c2, a.c2));
  u192 t01 = u192_prod(a.c0, a.c1);
  u192_add(t01, t01);
  u192_add(c1, t01);
  u192 c2 = u192_prod(a.c0, a.c2);
  u192_add(c2, c2);
  u192_add_prod(c2, a.c1, a.c1);
  return ext3{u192_reduce_lt32(c0), u192_reduce_lt32(c1), u192_reduce_lt32(c2)};
}

// ---- Frobenius and inverse --------------------------------------------------

// a^(p^j): coordinate i times omega^(i j). Shift twiddles only.
FASR_HD ext3 e3_frob(ext3 a, unsigned j) {
  switch (j % 3) {
    case 1: return ext3{a.c0, gl_mul_pow2(a.c1, EXT3_FROB_K1), gl_mul_pow2(a.c2, EXT3_FROB_K2)};
    case 2: return ext3{a.c0, gl_mul_pow2(a.c1, EXT3_FROB_K2), gl_mul_pow2(a.c2, EXT3_FROB_K1)};
    default: return a;
  }
}

// Adjugate inverse for X^3 = 7. Host and setup paths only (1 base inverse).
// N = a0 t0 + 7 (a2 t1 + a1 t2) is the norm, nonzero for a != 0.
// inv(0) = 0 by convention only: batch inversion must handle zero itself.
FASR_HD ext3 e3_inv(ext3 a) {
  uint64_t t0 = gl_sub(gl_sqr(a.c0), gl_mul7(gl_mul(a.c1, a.c2)));
  uint64_t t1 = gl_sub(gl_mul7(gl_sqr(a.c2)), gl_mul(a.c0, a.c1));
  uint64_t t2 = gl_sub(gl_sqr(a.c1), gl_mul(a.c0, a.c2));
  uint64_t n = gl_add(gl_mul(a.c0, t0), gl_mul7(gl_add(gl_mul(a.c2, t1), gl_mul(a.c1, t2))));
  uint64_t ni = gl_inv(n);
  return ext3{gl_mul(t0, ni), gl_mul(t1, ni), gl_mul(t2, ni)};
}

// ---- lazy dot product: sum_i a_i b_i, 1 set of reduces at the end ---------

// Karatsuba accumulator: 6 sums of products, each term < p^2 < 2^128, so
// after n terms w2 < n. Safe for any n < 2^64; reduce, then combine mod p.
struct e3acc {
  u192 v0, v1, v2, m01, m02, m12;
};

FASR_HD e3acc e3acc_zero() {
  return e3acc{u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero()};
}

// Pre-added operand (hoist for a fixed challenge r: 3 gl_add per r, not per term).
struct e3pre {
  uint64_t c0, c1, c2, s01, s02, s12;
};

FASR_HD e3pre e3_pre(ext3 a) {
  return e3pre{a.c0, a.c1, a.c2, gl_add(a.c0, a.c1), gl_add(a.c0, a.c2), gl_add(a.c1, a.c2)};
}

FASR_HD void e3acc_add_pre(e3acc& s, e3pre a, e3pre b) {
  u192_add_prod(s.v0, a.c0, b.c0);
  u192_add_prod(s.v1, a.c1, b.c1);
  u192_add_prod(s.v2, a.c2, b.c2);
  u192_add_prod(s.m01, a.s01, b.s01);
  u192_add_prod(s.m02, a.s02, b.s02);
  u192_add_prod(s.m12, a.s12, b.s12);
}

FASR_HD void e3acc_add_prod(e3acc& s, ext3 a, ext3 b) { e3acc_add_pre(s, e3_pre(a), e3_pre(b)); }

// Subtractions happen only after the reduce (mod p), so no offset is needed.
FASR_HD ext3 e3acc_reduce(const e3acc& s) {
  uint64_t v0 = u192_reduce(s.v0), v1 = u192_reduce(s.v1), v2 = u192_reduce(s.v2);
  uint64_t m01 = u192_reduce(s.m01), m02 = u192_reduce(s.m02), m12 = u192_reduce(s.m12);
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
  return ext3{c0, c1, c2};
}

// Bounded variant for <= 2^32 - 1 accumulated products (each w2 <= 2^32 - 2).
FASR_HD ext3 e3acc_reduce_lt32(const e3acc& s) {
  uint64_t v0 = u192_reduce_lt32(s.v0), v1 = u192_reduce_lt32(s.v1), v2 = u192_reduce_lt32(s.v2);
  uint64_t m01 = u192_reduce_lt32(s.m01), m02 = u192_reduce_lt32(s.m02), m12 = u192_reduce_lt32(s.m12);
  uint64_t c0 = gl_add(v0, gl_mul7(gl_sub(m12, gl_add(v1, v2))));
  uint64_t c1 = gl_add(gl_sub(m01, gl_add(v0, v1)), gl_mul7(v2));
  uint64_t c2 = gl_add(gl_sub(m02, gl_add(v0, v2)), v1);
  return ext3{c0, c1, c2};
}

// Schoolbook accumulator (test twin): 5 sums, 9 products per term; w2 < 3 n.
struct e3acc_s {
  u192 a0, a1, a2, b0, b1;
};

FASR_HD e3acc_s e3acc_s_zero() {
  return e3acc_s{u192_zero(), u192_zero(), u192_zero(), u192_zero(), u192_zero()};
}

FASR_HD void e3acc_s_add_prod(e3acc_s& s, ext3 a, ext3 b) {
  u192_add_prod(s.a0, a.c0, b.c0);
  u192_add_prod(s.a1, a.c0, b.c1);
  u192_add_prod(s.a1, a.c1, b.c0);
  u192_add_prod(s.a2, a.c0, b.c2);
  u192_add_prod(s.a2, a.c1, b.c1);
  u192_add_prod(s.a2, a.c2, b.c0);
  u192_add_prod(s.b0, a.c1, b.c2);
  u192_add_prod(s.b0, a.c2, b.c1);
  u192_add_prod(s.b1, a.c2, b.c2);
}

FASR_HD ext3 e3acc_s_reduce(const e3acc_s& s) {
  uint64_t c0 = gl_add(u192_reduce(s.a0), gl_mul7(u192_reduce(s.b0)));
  uint64_t c1 = gl_add(u192_reduce(s.a1), gl_mul7(u192_reduce(s.b1)));
  return ext3{c0, c1, u192_reduce(s.a2)};
}

}  // namespace fasr
#endif
