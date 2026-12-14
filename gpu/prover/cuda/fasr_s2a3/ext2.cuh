// Lane copy of the fasr-cuda ext2.cuh: GF(p^2) = GF(p)[X] / (X^2 - 7).
// 7 is a non-residue mod p (same constant as crate::goldilocks::Goldilocks2
// in our port, cuda/goldilocks.cuh GL2_NONRESIDUE). Element = c0 + c1*X.
// Inputs canonical, outputs canonical. Host and device.
// Multiply is Karatsuba (3 base muls + 1 mul by 7), the same shape as the
// port's gl2_mul, written again here.
#ifndef FASR_EXT2_CUH
#define FASR_EXT2_CUH

#include "fasr/gl64.cuh"

namespace fasr {

constexpr uint64_t EXT2_NR = 7;  // X^2 = 7

struct ext2 {
  uint64_t c0, c1;
};

FASR_HD ext2 e2_make(uint64_t c0, uint64_t c1) { return ext2{c0, c1}; }
FASR_HD ext2 e2_from_base(uint64_t a) { return ext2{a, 0}; }
FASR_HD bool e2_eq(ext2 a, ext2 b) { return a.c0 == b.c0 && a.c1 == b.c1; }

FASR_HD ext2 e2_add(ext2 a, ext2 b) {
  return ext2{gl_add(a.c0, b.c0), gl_add(a.c1, b.c1)};
}
FASR_HD ext2 e2_sub(ext2 a, ext2 b) {
  return ext2{gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1)};
}
FASR_HD ext2 e2_neg(ext2 a) { return ext2{gl_neg(a.c0), gl_neg(a.c1)}; }

// Scale by a base element: 2 base muls.
FASR_HD ext2 e2_scale(ext2 a, uint64_t m) {
  return ext2{gl_mul(a.c0, m), gl_mul(a.c1, m)};
}

// (a0 + a1 X)(b0 + b1 X) = (a0 b0 + 7 a1 b1) + (a0 b1 + a1 b0) X
// with a0 b1 + a1 b0 = (a0 + a1)(b0 + b1) - a0 b0 - a1 b1.
FASR_HD ext2 e2_mul(ext2 a, ext2 b) {
  uint64_t t0 = gl_mul(a.c0, b.c0);
  uint64_t t1 = gl_mul(a.c1, b.c1);
  uint64_t t2 = gl_mul(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
  return ext2{gl_add(t0, gl_mul(t1, EXT2_NR)), gl_sub(t2, gl_add(t0, t1))};
}

FASR_HD ext2 e2_sqr(ext2 a) { return e2_mul(a, a); }

// Inverse: 1/(a0 + a1 X) = (a0 - a1 X) / (a0^2 - 7 a1^2). The norm is
// nonzero for a != 0 because 7 is a non-residue. inv(0) = 0 by convention.
FASR_HD ext2 e2_inv(ext2 a) {
  uint64_t n = gl_sub(gl_sqr(a.c0), gl_mul(gl_sqr(a.c1), EXT2_NR));
  uint64_t ni = gl_inv(n);
  return ext2{gl_mul(a.c0, ni), gl_mul(gl_neg(a.c1), ni)};
}

}  // namespace fasr
#endif
