// Integer quantization core shared by cast_quantize.cu and fwd3_silu.cu: the device
// twin of dyadic::quantize_fields (moved from cast_quantize.cu unchanged).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

typedef unsigned __int128 u128;

// Static description of a format's rounding geometry — the device twin of
// `dyadic::QParams`. `has_subnormals`/`has_ftz` are 0/1 flags (a device struct
// cannot carry the CPU's Option<i32>, so the presence flag is explicit).
struct QParams {
    int bias;
    unsigned mant_bits;
    unsigned max_exp;
    unsigned max_mant_field;
    unsigned long long sat_mant; // mantissa-int of the max representable value
    int sat_k;                   // its power-of-two exponent
    int has_subnormals;          // FP8/FP16 = 1, BF16 = 0
    int has_ftz;                 // BF16 = 1 (flush-to-zero), FP8/FP16 = 0
    int ftz_exp;                 // valid iff has_ftz
    int ties_even;               // FP8 OCP448 = 1 (dyadic::round_shr_even)
};

// floor(log2(mag)) for mag > 0 — the integer replacement for abs.log2().floor().
// Mirrors dyadic::leading_pos: 63 - mag.leading_zeros().
static __device__ __forceinline__ int leading_pos(unsigned long long mag) {
    return 63 - __clzll((long long)mag);
}

// Round-half-up of num / 2^sh for nonnegative num (== round-half-away, num >= 0).
// Mirrors dyadic::round_shr exactly, including the sh == 128 and sh > 128 tails.
static __device__ __forceinline__ u128 round_shr(u128 num, unsigned sh) {
    if (sh == 0) {
        return num;
    } else if (sh <= 127) {
        return (num >> sh) + ((num >> (sh - 1)) & 1);
    } else if (sh == 128) {
        // num < 2^128 => num/2^128 < 1; rounds to 1 iff num >= 2^127.
        return (num >> 127) & 1;
    } else {
        return 0;
    }
}

// dyadic::round_shr_even: num / 2^sh, ties to even, with every sh tail.
static __device__ __forceinline__ u128 round_shr_even(u128 num, unsigned sh) {
    if (sh == 0) return num;
    if (sh > 128) return 0;
    u128 q = sh == 128 ? (u128)0 : num >> sh;
    u128 rem = sh == 128 ? num : num & (((u128)1 << sh) - 1);
    u128 half = (u128)1 << (sh - 1);
    return (rem > half || (rem == half && (q & 1) == 1)) ? q + 1 : q;
}

// Compare mag_a * 2^e_a vs mag_b * 2^e_b (both magnitudes > 0) exactly, without
// materializing the powers of two. Returns -1 / 0 / 1. Mirrors dyadic::cmp_mag:
// compare the leading positions first, and only align (safe: |e_a-e_b| <= 63)
// when they tie.
static __device__ __forceinline__ int cmp_mag(unsigned long long mag_a, int e_a,
                                               unsigned long long mag_b, int e_b) {
    int top_a = leading_pos(mag_a) + e_a;
    int top_b = leading_pos(mag_b) + e_b;
    if (top_a != top_b) {
        return top_a < top_b ? -1 : 1;
    }
    u128 a, b;
    if (e_a >= e_b) {
        a = (u128)mag_a << (unsigned)(e_a - e_b);
        b = (u128)mag_b;
    } else {
        a = (u128)mag_a;
        b = (u128)mag_b << (unsigned)(e_b - e_a);
    }
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

// Integer quantization core — the device twin of dyadic::quantize_fields.
// Given |value| = magnitude * 2^exp2, writes (exp_field, mant_field) and returns
// false; returns true for the "collapses to +ZERO" case (true zero or a BF16
// flush-to-zero), where the caller drops the sign. A subnormal that rounds to
// mant == 0 returns false with (0, 0) — the caller KEEPS the sign, matching the
// f64 path's signed subnormal zero.
static __device__ __forceinline__ bool quantize_fields(unsigned long long magnitude, int exp2,
                                                        const QParams& p, unsigned& exp_out,
                                                        unsigned& mant_out) {
    if (magnitude == 0) {
        return true; // -> +ZERO
    }
    int l = leading_pos(magnitude);
    int top = l + exp2; // floor(log2 |value|)

    // Flush-to-zero (BF16): |value| < 2^ftz_exp <=> floor(log2) <= ftz_exp - 1.
    if (p.has_ftz && top <= p.ftz_exp - 1) {
        return true;
    }
    // Saturation: |value| >= max representable.
    if (cmp_mag(magnitude, exp2, p.sat_mant, p.sat_k) >= 0) {
        exp_out = p.max_exp;
        mant_out = p.max_mant_field;
        return false;
    }
    // Subnormal range (FP8/FP16): |value| < 2^(1-bias) <=> floor(log2) <= -bias.
    if (p.has_subnormals && top <= -p.bias) {
        int scaled_exp = exp2 + (int)p.mant_bits + p.bias - 1;
        u128 mant;
        if (scaled_exp >= 0) {
            // Bounded < 2^mant_bits in the subnormal range, so no overflow.
            mant = (u128)magnitude << (unsigned)scaled_exp;
        } else {
            unsigned sh = (unsigned)(-scaled_exp);
            mant = p.ties_even ? round_shr_even((u128)magnitude, sh) : round_shr((u128)magnitude, sh);
        }
        if (mant >= ((u128)1 << p.mant_bits)) {
            // Rounded up across the subnormal/normal boundary -> first normal.
            exp_out = 1;
            mant_out = 0;
            return false;
        }
        exp_out = 0;
        mant_out = (unsigned)mant;
        return false;
    }
    // Normal range: mantissa = round((magnitude - 2^L) / 2^L * 2^mant_bits).
    int exp_field = top + p.bias; // guaranteed in [1, max_exp] here
    u128 num = ((u128)(magnitude - (1ULL << l))) << p.mant_bits;
    u128 mant = p.ties_even ? round_shr_even(num, (unsigned)l) : round_shr(num, (unsigned)l);
    if (mant >= ((u128)1 << p.mant_bits)) {
        // Mantissa carried into the next exponent bucket.
        exp_field += 1;
        if (exp_field > (int)p.max_exp) {
            exp_out = p.max_exp;
            mant_out = p.max_mant_field;
            return false;
        }
        mant = 0;
    }
    exp_out = (unsigned)exp_field;
    mant_out = (unsigned)mant;
    return false;
}

