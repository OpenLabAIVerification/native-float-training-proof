// K6: field extras. Bodies are naive (correct, not fast). gl2_* are GF(p^2)
// at every degree (tests); ext_inv is the build's extension.
#ifndef ZKML_1TO1_K6_CUH
#define ZKML_1TO1_K6_CUH

#include "../ext_field.cuh"

namespace k6 {

__device__ __forceinline__ uint64_t gl_neg(uint64_t a) { return a == 0 ? 0 : GL_P - a; }

// Square-and-multiply.
__device__ __forceinline__ uint64_t gl_pow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = gl_mul(r, a);
        a = gl_mul(a, a);
        e >>= 1;
    }
    return r;
}

__device__ __forceinline__ uint64_t gl_sqn(uint64_t a, int n) {
    for (int i = 0; i < n; ++i) a = gl_mul(a, a);
    return a;
}

// a^(p-2), p-2 = (2^32-2)*2^32 + (2^32-1): 64 squarings and 10 multiplies.
__device__ __forceinline__ uint64_t gl_pow_p2(uint64_t a) {
    uint64_t t2 = gl_mul(gl_mul(a, a), a);         // a^(2^2-1)
    uint64_t t4 = gl_mul(gl_sqn(t2, 2), t2);       // 2^4-1
    uint64_t t8 = gl_mul(gl_sqn(t4, 4), t4);       // 2^8-1
    uint64_t t16 = gl_mul(gl_sqn(t8, 8), t8);      // 2^16-1
    uint64_t t24 = gl_mul(gl_sqn(t16, 8), t8);     // 2^24-1
    uint64_t t28 = gl_mul(gl_sqn(t24, 4), t4);     // 2^28-1
    uint64_t t30 = gl_mul(gl_sqn(t28, 2), t2);     // 2^30-1
    uint64_t t31 = gl_mul(gl_mul(t30, t30), a);    // 2^31-1
    uint64_t t32 = gl_mul(gl_mul(t31, t31), a);    // 2^32-1
    uint64_t hi = gl_mul(t31, t31);                // 2^32-2
    return gl_mul(gl_sqn(hi, 32), t32);
}

// a^(p-2). inv(0) returns 0 and sets *err = 1 (arkworks returns None for 0).
__device__ __forceinline__ uint64_t gl_inv(uint64_t a, int* err) {
    if (a == 0) {
        if (err) *err = 1;
        return 0;
    }
    return gl_pow_p2(a);
}

__device__ __forceinline__ gl2 gl2_neg(gl2 a) { return {gl_neg(a.c0), gl_neg(a.c1)}; }

__device__ __forceinline__ gl2 gl2_pow(gl2 a, uint64_t e) {
    gl2 r = {1ULL, 0ULL};
    while (e) {
        if (e & 1) r = gl2_mul(r, a);
        a = gl2_mul(a, a);
        e >>= 1;
    }
    return r;
}

// (a0 - a1 X) / (a0^2 - 7 a1^2), matching Fp[X]/(X^2-7).
__device__ __forceinline__ gl2 gl2_inv(gl2 a, int* err) {
    uint64_t n = gl_sub(gl_mul(a.c0, a.c0), gl_mul(GL2_NONRESIDUE, gl_mul(a.c1, a.c1)));
    int e = 0;
    uint64_t ni = gl_inv(n, &e);
    if (e) {
        if (err) *err = 1;
        return {0ULL, 0ULL};
    }
    return {gl_mul(a.c0, ni), gl_mul(gl_neg(a.c1), ni)};
}

// The build's extension inverse; inv(0) returns 0 and sets *err = 1.
__device__ __forceinline__ extf ext_inv(extf a, int* err) {
#if ZKML_EXT_DEGREE == 2
    return gl2_inv(a, err);
#else
    if (ext_is_zero(a)) {
        if (err) *err = 1;
        return ext_zero();
    }
    return fasr::e3_inv(a);
#endif
}

// Centred encode: x >= 0 -> x, else p - |x|.
__device__ __forceinline__ uint64_t gl_from_i64(int64_t x) {
    if (x >= 0) return (uint64_t)x;
    uint64_t m = (uint64_t)(-(x + 1)) + 1ULL;  // |x|, also for INT64_MIN
    return gl_neg(m);
}

// Reduce mod p.
__device__ __forceinline__ uint64_t gl_from_i128(__int128 x) {
    if (x >= 0) return gl_reduce128((unsigned __int128)x);
    unsigned __int128 m = (unsigned __int128)0 - (unsigned __int128)x;  // |x|
    return gl_neg(gl_reduce128(m));
}

// The centred representative: |x| <= (p-1)/2.
__device__ __forceinline__ __int128 gl_centred_i128(uint64_t v) {
    if (v <= (GL_P - 1) / 2) return (__int128)v;
    return (__int128)v - (__int128)GL_P;
}

// == zkml-reduction/src/stark/requant_ext.rs round_div_i128 (d > 0), the same
// integer arithmetic as round_div_i128_dev in cuda/resident_attn_ops.cu.
// d <= 0 returns 0 with no divide; the caller checks d and sets its err flag.
__device__ __forceinline__ __int128 i128_round_div(__int128 n, __int128 d) {
    if (d <= 0) return 0;
    __int128 q = n / d;
    __int128 r = n - q * d;
    __int128 two_r = 2 * r;
    if (two_r > d) return q + 1;
    if (two_r < -d) return q - 1;
    return q;
}

// A6: the one device embed_i128, pin semantics: v >= 0 -> B::from(v as u64),
// else -B::from((-v) as u64). |v| >= 2^64 TRUNCATES to the low 64 bits first.
__device__ __forceinline__ uint64_t embed_i128(__int128 v) {
    uint64_t lo = v >= 0 ? (uint64_t)v : (uint64_t)((unsigned __int128)0 - (unsigned __int128)v);
    uint64_t r = lo >= GL_P ? lo - GL_P : lo;
    return v >= 0 ? r : gl_neg(r);
}

}  // namespace k6

#endif  // ZKML_1TO1_K6_CUH
