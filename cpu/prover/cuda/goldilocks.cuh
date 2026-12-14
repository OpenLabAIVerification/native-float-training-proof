// Shared device-side Goldilocks GF(p) + GF(p^2) arithmetic for the STARK-bet
// GPU kernels (p = 2^64 - 2^32 + 1; extension GF(p^2)=Fp[X]/(X^2-7), matching
// crate::goldilocks::Goldilocks2). GF(p) is the plonky2 reduction (same as
// cuda/goldilocks_ntt.cu). GF(p^2) mul is Karatsuba over GF(p). Header-only
// (inline), so include from one .cu at a time to avoid duplicate symbols.

#ifndef ZKML_GOLDILOCKS_CUH
#define ZKML_GOLDILOCKS_CUH

#include <cstdint>

#define GL_P    0xFFFFFFFF00000001ULL   // 2^64 - 2^32 + 1
#define GL_EPS  0xFFFFFFFFULL           // 2^32 - 1
#define GL2_NONRESIDUE 7ULL             // X^2 = 7

__device__ __forceinline__ uint64_t gl_reduce128(unsigned __int128 x) {
    uint64_t lo = (uint64_t)x;
    uint64_t hi = (uint64_t)(x >> 64);
    uint64_t hi_hi = hi >> 32;
    uint64_t hi_lo = hi & 0xFFFFFFFFULL;
    uint64_t t0 = lo - hi_hi;
    if (lo < hi_hi) t0 -= GL_EPS;
    uint64_t t1 = hi_lo * GL_EPS;
    uint64_t res = t0 + t1;
    if (res < t0) res += GL_EPS;
    if (res >= GL_P) res -= GL_P;
    return res;
}
__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) {
    return gl_reduce128((unsigned __int128)a * (unsigned __int128)b);
}
__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s < a) s += GL_EPS;
    if (s >= GL_P) s -= GL_P;
    return s;
}
__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    if (a < b) r += GL_P;
    return r;
}

// GF(p^2) element = c0 + c1*X.
struct gl2 { uint64_t c0, c1; };

__device__ __forceinline__ gl2 gl2_zero() { return {0ULL, 0ULL}; }
__device__ __forceinline__ gl2 gl2_add(gl2 a, gl2 b) { return {gl_add(a.c0, b.c0), gl_add(a.c1, b.c1)}; }
__device__ __forceinline__ gl2 gl2_sub(gl2 a, gl2 b) { return {gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1)}; }

// Scale a GF(p^2) element by a BASE scalar (the hot path: base-matrix entry ×
// ext eq-weight) -- just two base muls, no Karatsuba.
__device__ __forceinline__ gl2 gl2_scale_base(gl2 a, uint64_t m) {
    return {gl_mul(a.c0, m), gl_mul(a.c1, m)};
}

// Full GF(p^2) mul (Karatsuba): (a0+a1X)(b0+b1X) = (a0b0 + 7 a1b1) + (a0b1+a1b0)X.
__device__ __forceinline__ gl2 gl2_mul(gl2 a, gl2 b) {
    uint64_t t0 = gl_mul(a.c0, b.c0);
    uint64_t t1 = gl_mul(a.c1, b.c1);
    uint64_t t2 = gl_mul(gl_add(a.c0, a.c1), gl_add(b.c0, b.c1));
    uint64_t c0 = gl_add(t0, gl_mul(t1, GL2_NONRESIDUE));
    uint64_t c1 = gl_sub(t2, gl_add(t0, t1));
    return {c0, c1};
}

#endif // ZKML_GOLDILOCKS_CUH
