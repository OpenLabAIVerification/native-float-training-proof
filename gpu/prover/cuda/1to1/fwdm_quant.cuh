// fwdm: the fp8 quantize core shared by the module M kernels (a copy of the
// helpers of `a2a_castblk.cu` under FQ_ / fq_ names; the A2a TU keeps its own).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

typedef unsigned __int128 u128;

// Fp8 geometry of `Fp8::quantize_dyadic` (zkml-reduction/src/fp8.rs).
#define FQ_BIAS 7
#define FQ_MANT_BITS 3u
#define FQ_MAX_EXP 15u
#define FQ_MAX_MANT 7u
#define FQ_SAT_MANT 15ULL
#define FQ_SAT_K 5
// The OCP448 grid (statement v3): max 448 = 14 x 2^5, ties to even.
#define FQ_OCP_MAX_MANT 6u
#define FQ_OCP_SAT_MANT 14ULL

static __device__ __forceinline__ int fq_leading_pos(unsigned long long mag) {
    return 63 - __clzll((long long)mag);
}

static __device__ __forceinline__ u128 fq_round_shr(u128 num, unsigned sh) {
    if (sh == 0) return num;
    if (sh <= 127) return (num >> sh) + ((num >> (sh - 1)) & 1);
    if (sh == 128) return (num >> 127) & 1;
    return 0;
}

// Round-half-even (dyadic::round_shr_even), as in cuda/cast_quantize.cu.
static __device__ __forceinline__ u128 fq_round_shr_even(u128 num, unsigned sh) {
    if (sh == 0) return num;
    if (sh > 128) return 0;
    u128 q = sh == 128 ? (u128)0 : num >> sh;
    u128 rem = sh == 128 ? num : num & (((u128)1 << sh) - 1);
    u128 half = (u128)1 << (sh - 1);
    return (rem > half || (rem == half && (q & 1) == 1)) ? q + 1 : q;
}

static __device__ __forceinline__ u128 fq_round(u128 num, unsigned sh, bool ocp) {
    return ocp ? fq_round_shr_even(num, sh) : fq_round_shr(num, sh);
}

static __device__ __forceinline__ int fq_cmp_mag(unsigned long long ma, int ea, unsigned long long mb, int eb) {
    int ta = fq_leading_pos(ma) + ea, tb = fq_leading_pos(mb) + eb;
    if (ta != tb) return ta < tb ? -1 : 1;
    u128 a = ma, b = mb;
    if (ea >= eb) {
        a <<= (unsigned)(ea - eb);
    } else {
        b <<= (unsigned)(eb - ea);
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

// true = collapses to +ZERO (the caller drops the sign). ocp: the OCP448 grid.
static __device__ __forceinline__ bool fq_quantize(unsigned long long mag, int exp2, bool ocp, unsigned& eo,
                                                   unsigned& mo) {
    if (mag == 0) return true;
    const unsigned max_mant = ocp ? FQ_OCP_MAX_MANT : FQ_MAX_MANT;
    const unsigned long long sat_mant = ocp ? FQ_OCP_SAT_MANT : FQ_SAT_MANT;
    int l = fq_leading_pos(mag);
    int top = l + exp2;
    if (fq_cmp_mag(mag, exp2, sat_mant, FQ_SAT_K) >= 0) {
        eo = FQ_MAX_EXP;
        mo = max_mant;
        return false;
    }
    if (top <= -FQ_BIAS) {
        int se = exp2 + (int)FQ_MANT_BITS + FQ_BIAS - 1;
        u128 m = se >= 0 ? (u128)mag << (unsigned)se : fq_round((u128)mag, (unsigned)(-se), ocp);
        if (m >= ((u128)1 << FQ_MANT_BITS)) {
            eo = 1;
            mo = 0;
        } else {
            eo = 0;
            mo = (unsigned)m;
        }
        return false;
    }
    int ef = top + FQ_BIAS;
    u128 num = ((u128)(mag - (1ULL << l))) << FQ_MANT_BITS;
    u128 m = fq_round(num, (unsigned)l, ocp);
    if (m >= ((u128)1 << FQ_MANT_BITS)) {
        ef += 1;
        if (ef > (int)FQ_MAX_EXP) {
            eo = FQ_MAX_EXP;
            mo = max_mant;
            return false;
        }
        m = 0;
    }
    eo = (unsigned)ef;
    mo = (unsigned)m;
    return false;
}

