// GPU-residency Stage 2: the integer cast/requantize quantizer on the device.
//
// Takes an array of dyadic inputs (sign, magnitude, exp2) — the exact value is
// (-1)^sign * magnitude * 2^exp2 — and produces, per element, the PACKED bit
// encoding of the round-to-nearest quantization into a small float format
// (FP8: 8 bits, BF16/FP16: 16 bits). Pure integer arithmetic, NO float in the
// kernel: leading bit via __clzll, integer round-half-up shift, the FP8/FP16
// subnormal path and subnormal->normal promotion, and saturation.
//
// This mirrors, BIT-FOR-BIT, the CPU integer reference `dyadic::quantize_fields`
// (src/dyadic.rs) plus each format's packing (`Fp8/Bf16/Fp16::to_bits`), which
// is itself gated bit-identical to the f64 `quantize` on the cast domain
// (magnitude < 2^53). Correctness is validated on the box by
// `gpu_ntt::tests::cast_quantize_gpu_matches_cpu` (feature `cuda_kernels`).
//
// The heavy intermediate arithmetic uses `unsigned __int128` to match the CPU
// `round_shr`/`cmp_mag` u128 core exactly (nvcc supports __int128 in device
// code); every 128-bit shift amount is bounded < 128 or guarded, as on the CPU.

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
            mant = round_shr((u128)magnitude, (unsigned)(-scaled_exp));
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
    u128 mant = round_shr(num, (unsigned)l);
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

// One thread per element. Packs (sign, exp_field, mant_field) into the format's
// bit layout: bits = (sign << sign_shift) | (exp << exp_shift) | mant, with the
// mantissa at bit 0. On +ZERO the sign is dropped (bits = 0), matching the CPU
// `T::ZERO` (whose to_bits is 0).
static __global__ void cast_quantize_kernel(const unsigned char* __restrict__ sign,
                                            const unsigned long long* __restrict__ magnitude,
                                            const int* __restrict__ exp2,
                                            unsigned int* __restrict__ out_bits, int n, QParams p,
                                            unsigned sign_shift, unsigned exp_shift) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned exp_f = 0, mant_f = 0;
    bool is_zero = quantize_fields(magnitude[i], exp2[i], p, exp_f, mant_f);
    unsigned int bits;
    if (is_zero) {
        bits = 0u;
    } else {
        bits = ((unsigned int)(sign[i] & 1u) << sign_shift) | (exp_f << exp_shift) | mant_f;
    }
    out_bits[i] = bits;
}

// Host entry: quantize n dyadic inputs into packed format bits.
//   sign[i]      : 0/1 sign bit
//   magnitude[i] : u64 magnitude (< 2^53 on the cast domain)
//   exp2[i]      : i32 power-of-two exponent
//   out_bits[i]  : packed encoding (FP8 in the low 8 bits; BF16/FP16 16 bits)
//   format       : 0 = FP8, 1 = BF16, 2 = FP16
// Returns 0 on success, nonzero on a bad format or a CUDA error code.
extern "C" int zkml_cast_quantize_host(const unsigned char* sign, const unsigned long long* magnitude,
                                       const int* exp2, unsigned int* out_bits, int n, int format) {
    if (n <= 0) return 0;

    QParams p;
    unsigned sign_shift, exp_shift;
    switch (format) {
        case 0: // FP8 (E4M3-like): bias 7, 3 mantissa bits, subnormals, no FTZ.
            p = QParams{7, 3, 15, 7, 15ULL, 5, 1, 0, 0};
            sign_shift = 7;
            exp_shift = 3;
            break;
        case 1: // BF16: bias 127, 7 mantissa bits, no subnormals, FTZ at 2^-14.
            p = QParams{127, 7, 254, 127, 255ULL, 120, 0, 1, -14};
            sign_shift = 15;
            exp_shift = 7;
            break;
        case 2: // FP16 (E5M10): bias 15, 10 mantissa bits, subnormals, no FTZ.
            p = QParams{15, 10, 30, 1023, 2047ULL, 5, 1, 0, 0};
            sign_shift = 15;
            exp_shift = 10;
            break;
        default:
            return -2;
    }

    unsigned char* dSign = nullptr;
    unsigned long long* dMag = nullptr;
    int* dExp = nullptr;
    unsigned int* dOut = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dSign) cudaFree(dSign);
        if (dMag) cudaFree(dMag);
        if (dExp) cudaFree(dExp);
        if (dOut) cudaFree(dOut);
        return (int)rc;
    };

    if ((e = cudaMalloc(&dSign, (size_t)n * sizeof(unsigned char))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dMag, (size_t)n * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dExp, (size_t)n * sizeof(int))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dOut, (size_t)n * sizeof(unsigned int))) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(dSign, sign, (size_t)n * sizeof(unsigned char), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(dMag, magnitude, (size_t)n * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(dExp, exp2, (size_t)n * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);

    int block = 256;
    int grid = (n + block - 1) / block;
    cast_quantize_kernel<<<grid, block>>>(dSign, dMag, dExp, dOut, n, p, sign_shift, exp_shift);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(out_bits, dOut, (size_t)n * sizeof(unsigned int), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}
