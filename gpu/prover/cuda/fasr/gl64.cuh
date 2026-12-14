// fasr-cuda gl64.cuh: Goldilocks base field, p = 2^64 - 2^32 + 1.
// Host and device (FASR_HD). Header only. All inputs MUST be canonical
// (< p); all outputs are canonical (< p). No floats, no data-dependent
// memory access.
//
// Source of the arithmetic: derived from our own port header
// cuda/goldilocks.cuh in the s2 worktree (plonky2-style reduction), with the
// 64x64->128 product split so the same code runs on host (unsigned __int128)
// and device (__umul64hi). The identities used:
//   2^64 == 2^32 - 1 (= EPS)  and  2^96 == -1  (mod p).
//   x = lo + hi_lo*2^64 + hi_hi*2^96  ==  lo + hi_lo*EPS - hi_hi.
// PTX carry-chain variants (sppark style) are a later, measured step; this
// file is the portable reference twin. Do not add them here without the KAT.
#ifndef FASR_GL64_CUH
#define FASR_GL64_CUH

#include <cstdint>

#if defined(__CUDACC__)
#define FASR_HD __host__ __device__ __forceinline__
#else
#define FASR_HD inline
#endif

namespace fasr {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;   // 2^64 - 2^32 + 1
constexpr uint64_t GL_EPS = 0xFFFFFFFFULL;         // 2^32 - 1 == 2^64 mod p

FASR_HD uint64_t gl_mulhi(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
  return __umul64hi(a, b);
#else
  return (uint64_t)(((unsigned __int128)a * b) >> 64);
#endif
}

// Canonical add. Carry out of 64 bits adds EPS (2^64 == EPS); the second
// add cannot carry again because the wrapped sum is below p.
FASR_HD uint64_t gl_add(uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  if (s < a) s += GL_EPS;
  if (s >= GL_P) s -= GL_P;
  return s;
}

FASR_HD uint64_t gl_sub(uint64_t a, uint64_t b) {
  uint64_t r = a - b;
  if (a < b) r += GL_P;  // wraps mod 2^64: gives a - b + p
  return r;
}

FASR_HD uint64_t gl_neg(uint64_t a) { return a == 0 ? 0 : GL_P - a; }

// Reduce the 128-bit value hi*2^64 + lo to canonical form.
FASR_HD uint64_t gl_reduce(uint64_t hi, uint64_t lo) {
  uint64_t hi_hi = hi >> 32;
  uint64_t hi_lo = hi & GL_EPS;
  uint64_t t0 = lo - hi_hi;
  if (lo < hi_hi) t0 -= GL_EPS;  // borrow: add -2^64 == -EPS
  uint64_t t1 = hi_lo * GL_EPS;  // < 2^64, exact
  uint64_t r = t0 + t1;
  if (r < t0) r += GL_EPS;
  if (r >= GL_P) r -= GL_P;
  return r;
}

FASR_HD uint64_t gl_mul(uint64_t a, uint64_t b) {
  return gl_reduce(gl_mulhi(a, b), a * b);
}

FASR_HD uint64_t gl_sqr(uint64_t a) { return gl_mul(a, a); }

// a^e by square and multiply. e is public (loop count leaks only e).
FASR_HD uint64_t gl_pow(uint64_t a, uint64_t e) {
  uint64_t r = 1;
  while (e) {
    if (e & 1) r = gl_mul(r, a);
    a = gl_sqr(a);
    e >>= 1;
  }
  return r;
}

// Inverse by Fermat: a^(p-2). inv(0) = 0 by convention (callers must not
// rely on it; batch inversion must handle zero explicitly).
FASR_HD uint64_t gl_inv(uint64_t a) { return gl_pow(a, GL_P - 2); }

// a * 2^k for a public k < 192 (2 has order 192, 2^96 == -1). Shift
// twiddles for radix-4..64 NTT stages: 1 or 2 reduces, no general multiply.
FASR_HD uint64_t gl_mul_pow2(uint64_t a, unsigned k) {
  bool neg = k >= 96;
  if (neg) k -= 96;
  if (k >= 64) { a = gl_reduce(a >> 32, a << 32); k -= 32; }
  if (k) a = gl_reduce(a >> (64 - k), a << k);
  return neg ? gl_neg(a) : a;
}

}  // namespace fasr
#endif
