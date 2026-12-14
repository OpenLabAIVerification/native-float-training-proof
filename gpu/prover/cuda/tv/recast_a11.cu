// Training verification, A11 (D9 = new, TV-C10): constant-flow sm_90 CUDA
// kernels for master FP32 -> OCP E4M3 scaled-field weight re-cast, exact FP32
// RMSNorm gain embedding, and constant-flow GPU verifier arm.
// Author: Deepak Buddha
//
// Twin of zkml-reduction/src/tv/recast_a11_ref.rs:
//   - Device-resident secret per-tensor export scale exponent `const int* d_s_t`
//     (s_T in [-9, 126]; s_T >= -9 prevents scaled_weight_frac clamping and
//     Goldilocks wrap since |W| <= 448 * 2^9 = 229,376; A17 e_T satisfies s_T = -e_T):
//       y     = x * 2^{s_T}
//       code  = OCP E4M3 RNE ties-to-even(y), saturating |y| >= 448 -> +-448
//               (0x7E / 0xFE; NaN codes 0x7F / 0xFF never emitted)
//       field = code.to_field() * 2^{-s_T} mod p  (canonical or arkworks Mont)
//     Zero/underflow sign semantics (exact match to Fp8::quantize_on(Ocp448)):
//       exact -0.0 (0x80000000) -> code 0x00, field 0;
//       nonzero negative underflow -> keeps sign code 0x80, field 0.
//   - 17 RMSNorm gain vectors (4,352 FP32 words on Llama Nano 8M):
//       exact (-1)^s * M * 2^{E - 150} mod p, canonicalizing -0.0 to 0.
//
// Fail-closed status accumulation:
//   - All launchers refuse null d_n_bad, preserve prior sticky CUDA errors via
//     cudaPeekAtLastError(), and NEVER reset *d_n_bad inside per-tensor calls.
//     Caller zeroes d_n_bad (and d_or_bad) once before a 74-tensor pass; each
//     kernel atomically adds its bad count so earlier tensor errors cannot be
//     overwritten by later tensors.
//
// Constant flow: secret FP32 weights, secret device s_T, E4M3 codes, and field
// values never reach a branch, guard predicate, memory address, MUFU, or local
// memory (LDL/STL), and zero FP instructions execute in any library kernel.

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

#ifndef TV_RECAST_A11_MUTANT
#define TV_RECAST_A11_MUTANT 0
#endif

#if TV_RECAST_A11_MUTANT != 0
#ifndef TV_RECAST_A11_MAIN
#error "TV_RECAST_A11_MUTANT is harness-only and forbidden in non-MAIN builds"
#endif
#endif

namespace tv_recast_a11 {

constexpr int TPB = 256;
constexpr int MAX_GRID = 2048;
constexpr unsigned FULL = 0xFFFFFFFFu;

constexpr uint64_t TV_P = 0xFFFFFFFF00000001ull;
constexpr uint64_t TV_EPS = 0xFFFFFFFFull;
constexpr uint64_t TV_INV2 = 0x7FFFFFFF80000001ull;
constexpr uint64_t TV_POW2_128 = 0xFFFFFFFE00000001ull;  // 2^128 mod p = p - 2^32

constexpr int A11_MIN_SCALE_SAFE = -9;
constexpr int A11_MAX_SCALE = 126;

constexpr uint32_t BAD_NONFINITE = 1u;
constexpr uint32_t BAD_CODE_NAN = 2u;
constexpr uint32_t BAD_SIGN = 4u;
constexpr uint32_t BAD_SAT = 8u;
constexpr uint32_t BAD_BRACKET = 16u;
constexpr uint32_t BAD_FIELD = 32u;
constexpr uint32_t BAD_SCALE = 64u;

// Opaque barriers keeping 0/1 flags in integer arithmetic (no ISETP / SEL / @P).
__device__ __forceinline__ uint32_t opq32(uint32_t x) {
    asm volatile("" : "+r"(x));
    return x;
}
__device__ __forceinline__ uint64_t opq64(uint64_t x) {
    asm volatile("" : "+l"(x));
    return x;
}

__device__ __forceinline__ uint32_t nz32(uint32_t x) { return opq32((x | (0u - x)) >> 31); }
__device__ __forceinline__ uint64_t nz64(uint64_t x) { return opq64((x | (0ull - x)) >> 63); }

__device__ __forceinline__ uint32_t u32_sel(uint32_t c, uint32_t a, uint32_t b) {
    const uint32_t m = 0u - (c & 1u);
    return (a & m) | (b & ~m);
}
__device__ __forceinline__ int i32_sel(uint32_t c, int a, int b) {
    return (int)u32_sel(c, (uint32_t)a, (uint32_t)b);
}
__device__ __forceinline__ uint64_t u64_sel(uint64_t c, uint64_t a, uint64_t b) {
    const uint64_t m = 0ull - (c & 1ull);
    return (a & m) | (b & ~m);
}

__device__ __forceinline__ int smax_cf(int a, int b) {
    const uint32_t lt = opq32((uint32_t)(a - b) >> 31);
    return a ^ ((a ^ b) & -(int)lt);
}
__device__ __forceinline__ int smin_cf(int a, int b) {
    const uint32_t lt = opq32((uint32_t)(a - b) >> 31);
    return b ^ ((a ^ b) & -(int)lt);
}

__device__ __forceinline__ uint64_t borrow64(uint64_t a, uint64_t b) {
    return opq64(((~a & b) | (~(a ^ b) & (a - b))) >> 63);
}
__device__ __forceinline__ uint64_t carry64(uint64_t a, uint64_t b, uint64_t s) {
    return opq64(((a & b) | ((a | b) & ~s)) >> 63);
}

__device__ __forceinline__ uint64_t tv_fmul(uint64_t a, uint64_t b) {
    const uint64_t lo = a * b;
    const uint64_t hi = __umul64hi(a, b);
    const uint64_t hh = hi >> 32;
    const uint64_t hl = hi & TV_EPS;
    uint64_t t0 = lo - hh;
    t0 -= TV_EPS & (0ull - borrow64(lo, hh));
    const uint64_t t1 = hl * TV_EPS;
    const uint64_t r0 = t0 + t1;
    uint64_t r = r0 + (TV_EPS & (0ull - carry64(t0, t1, r0)));
    r -= TV_P & (0ull - (1ull ^ borrow64(r, TV_P)));
    return r;
}

// Constant-flow device validation of secret s_T in [-9, 126] (64-bit safe for INT_MIN/MAX).
__device__ __forceinline__ uint32_t validate_scale_dev_cf(int s_t_raw, int* out_s_t) {
    const int64_t s64 = (int64_t)s_t_raw;
    const uint32_t too_lo = opq32((uint32_t)((uint64_t)(s64 - (int64_t)A11_MIN_SCALE_SAFE) >> 63));
    const uint32_t too_hi = opq32((uint32_t)((uint64_t)((int64_t)A11_MAX_SCALE - s64) >> 63));
    const uint32_t bad_scale = too_lo | too_hi;
    *out_s_t = i32_sel(bad_scale, 0, s_t_raw);
    return bad_scale;
}

// Constant-flow 2^(-9 - s_t) * (mont ? R : 1) = base_m135_f * 2^(126 - s_t) mod p
// via 8 explicit bit-selects over k = 126 - s_t in [0, 135]. Zero secret branches/tables.
__device__ __forceinline__ uint64_t dev_scale_factor_cf(int s_t, uint64_t base_m135_f) {
    const uint32_t k = (uint32_t)(126 - s_t);
    uint64_t p2 = 1ull;
    p2 = u64_sel(opq64((uint64_t)((k >> 0) & 1u)), p2 << 1, p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 1) & 1u)), p2 << 2, p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 2) & 1u)), p2 << 4, p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 3) & 1u)), p2 << 8, p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 4) & 1u)), p2 << 16, p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 5) & 1u)), tv_fmul(p2, 1ull << 32), p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 6) & 1u)), tv_fmul(p2, TV_EPS), p2);
    p2 = u64_sel(opq64((uint64_t)((k >> 7) & 1u)), tv_fmul(p2, TV_POW2_128), p2);
    return tv_fmul(p2, base_m135_f);
}

// Constant-flow OCP E4M3 code -> Goldilocks field (canon or Mont via scale_f).
__device__ __forceinline__ uint64_t code_to_field_cf(uint32_t sign, uint32_t exp, uint32_t man,
                                                     uint64_t scale_f) {
    const uint32_t h8 = nz32(exp);
    const uint32_t m4 = man | (h8 << 3);
    const uint32_t e_sh = exp - h8;
    const uint64_t mag = (uint64_t)(m4 << e_sh);
    const uint64_t pos = tv_fmul(mag, scale_f);
    const uint64_t neg = (TV_P - pos) & (0ull - nz64(pos));
    return u64_sel((uint64_t)sign, neg, pos);
}

// Constant-flow FP32 -> OCP E4M3 code + Goldilocks field + NaN/Inf indicator.
__device__ __forceinline__ uint32_t tv_recast_a11_one(uint32_t w, int s_t, uint64_t scale_f,
                                                      uint32_t bad_scale, uint8_t* out_code,
                                                      uint64_t* out_field) {
    const uint32_t sign = w >> 31;
    const uint32_t mag_bits = w & 0x7FFFFFFFu;
    const uint32_t e_in = (w >> 23) & 0xFFu;
    const uint32_t f_in = w & 0x007FFFFFu;

    const uint32_t is_bad = opq32((254u - e_in) >> 31);
    const uint32_t is_zero = opq32(((mag_bits - 1u) & ~mag_bits) >> 31);
    const uint32_t h_in = nz32(e_in);
    const uint32_t m24 = f_in | (h_in << 23);

    // 5-step constant-flow CLZ normalizing m24 to bit 23.
    uint32_t x = m24 << 8;
    uint32_t lz = 0u, t;
    t = opq32(((x >> 16) - 1u) >> 31); lz += t << 4; x <<= (t << 4);
    t = opq32(((x >> 24) - 1u) >> 31); lz += t << 3; x <<= (t << 3);
    t = opq32(((x >> 28) - 1u) >> 31); lz += t << 2; x <<= (t << 2);
    t = opq32(((x >> 30) - 1u) >> 31); lz += t << 1; x <<= (t << 1);
    t = opq32(((x >> 31) - 1u) >> 31); lz += t;      x <<= t;

    const uint32_t m_norm = x >> 8;
    const uint32_t frac23 = m_norm & 0x007FFFFFu;
    const int e_unbiased = (int)(e_in + (1u - h_in)) - 127 - (int)lz;
    const int e_scaled = e_unbiased + s_t;

    // Normal path (-6 <= e_scaled <= 8).
    const uint32_t q_nrm = frac23 >> 20;
    const uint32_t rem_nrm = frac23 & 0x000FFFFFu;
    const uint32_t gt_nrm = opq32((0x00080000u - rem_nrm) >> 31);
    const uint32_t eq_nrm = 1u - nz32(rem_nrm ^ 0x00080000u);
    const uint32_t inc_nrm = gt_nrm | (eq_nrm & (q_nrm & 1u));
    const uint32_t m_sum_nrm = q_nrm + inc_nrm;
    const uint32_t exp_nrm = (uint32_t)(e_scaled + 7) + (m_sum_nrm >> 3);
    const uint32_t man_nrm = m_sum_nrm & 7u;

    // Subnormal path (e_scaled <= -7): shift clamped to [21, 25].
    const uint32_t sh_c = (uint32_t)smin_cf(smax_cf(14 - e_scaled, 21), 25);
    const uint64_t m64 = (uint64_t)m_norm;
    const uint32_t q_sub = (uint32_t)(m64 >> sh_c);
    const uint64_t half_sub = 1ull << (sh_c - 1u);
    const uint64_t rem_sub = m64 & ((1ull << sh_c) - 1ull);
    const uint32_t gt_sub = opq32((uint32_t)((half_sub - rem_sub) >> 63));
    const uint32_t eq_sub = 1u - (uint32_t)nz64(rem_sub ^ half_sub);
    const uint32_t inc_sub = gt_sub | (eq_sub & (q_sub & 1u));
    const uint32_t m_sub = q_sub + inc_sub;
    const uint32_t exp_sub = m_sub >> 3;
    const uint32_t man_sub = m_sub & 7u;

    // Combine zero, saturation (|y| >= 448), subnormal, normal in constant flow.
    const uint32_t is_sub = opq32((uint32_t)(e_scaled + 6) >> 31);
    const uint32_t gt8 = opq32((uint32_t)(8 - e_scaled) >> 31);
    const uint32_t eq8 = 1u - nz32((uint32_t)(e_scaled - 8));
    const uint32_t ge175 = 1u - opq32((frac23 - 0x00600000u) >> 31);
    const uint32_t valid = (1u - is_zero) & (1u - is_bad) & (1u - bad_scale);
    const uint32_t is_sat = (gt8 | (eq8 & ge175)) & valid;

    const uint32_t exp_ns = u32_sel(is_sub, exp_sub, exp_nrm);
    const uint32_t man_ns = u32_sel(is_sub, man_sub, man_nrm);
    const uint32_t exp_ok = u32_sel(is_sat, 15u, exp_ns);
    const uint32_t man_ok = u32_sel(is_sat, 6u, man_ns);
    const uint32_t m_val = 0u - valid;
    const uint32_t exp_out = exp_ok & m_val;
    const uint32_t man_out = man_ok & m_val;
    const uint32_t sign_out = sign & valid;

    *out_code = (uint8_t)((sign_out << 7) | (exp_out << 3) | man_out);
    *out_field = code_to_field_cf(sign_out, exp_out, man_out, scale_f);
    return is_bad | bad_scale;
}

// Normalize 5-bit positive odd integer v in [1, 31] * 2^{exp2} to ordered key.
__device__ __forceinline__ uint64_t pack_dyadic5_cf(uint32_t v, int exp2) {
    uint32_t x = v << 27;
    uint32_t lz = 0u, t;
    t = opq32(((x >> 28) - 1u) >> 31); lz += t << 2; x <<= (t << 2);
    t = opq32(((x >> 30) - 1u) >> 31); lz += t << 1; x <<= (t << 1);
    t = opq32(((x >> 31) - 1u) >> 31); lz += t;      x <<= t;
    const int top = (4 - (int)lz) + exp2;
    const uint32_t f23 = (x >> 8) & 0x007FFFFFu;
    return (((uint64_t)(top + 512)) << 23) | (uint64_t)f23;
}

// Constant-flow GPU verifier checking (w, s_t, code, field_val) against exact brackets.
__device__ __forceinline__ uint32_t tv_recast_a11_verify_one(uint32_t w, int s_t, uint64_t scale_f,
                                                             uint32_t bad_scale, uint8_t code,
                                                             uint64_t field_val) {
    const uint32_t in_sign = w >> 31;
    const uint32_t mag_bits = w & 0x7FFFFFFFu;
    const uint32_t e_in = (w >> 23) & 0xFFu;
    const uint32_t f_in = w & 0x007FFFFFu;

    const uint32_t is_bad = opq32((254u - e_in) >> 31);
    const uint32_t is_zero = opq32(((mag_bits - 1u) & ~mag_bits) >> 31);
    const uint32_t h_in = nz32(e_in);
    const uint32_t m24 = f_in | (h_in << 23);

    uint32_t x = m24 << 8;
    uint32_t lz = 0u, t;
    t = opq32(((x >> 16) - 1u) >> 31); lz += t << 4; x <<= (t << 4);
    t = opq32(((x >> 24) - 1u) >> 31); lz += t << 3; x <<= (t << 3);
    t = opq32(((x >> 28) - 1u) >> 31); lz += t << 2; x <<= (t << 2);
    t = opq32(((x >> 30) - 1u) >> 31); lz += t << 1; x <<= (t << 1);
    t = opq32(((x >> 31) - 1u) >> 31); lz += t;      x <<= t;

    const uint32_t m_norm = x >> 8;
    const uint32_t frac23 = m_norm & 0x007FFFFFu;
    const int e_unbiased = (int)(e_in + (1u - h_in)) - 127 - (int)lz;
    const int e_scaled = e_unbiased + s_t;

    const uint32_t valid = (1u - is_zero) & (1u - is_bad) & (1u - bad_scale);
    const uint32_t gt8 = opq32((uint32_t)(8 - e_scaled) >> 31);
    const uint32_t eq8 = 1u - nz32((uint32_t)(e_scaled - 8));
    const uint32_t ge175 = 1u - opq32((frac23 - 0x00600000u) >> 31);
    const uint32_t is_sat = (gt8 | (eq8 & ge175)) & valid;

    const uint32_t c_u32 = (uint32_t)code;
    const uint32_t c_sign = c_u32 >> 7;
    const uint32_t u = c_u32 & 0x7Fu;
    const uint32_t c_exp = u >> 3;
    const uint32_t c_man = u & 7u;
    const uint32_t code_nan = 1u - nz32(u ^ 0x7Fu);

    const uint32_t want_sign = in_sign & (1u - is_zero);
    const uint32_t bad_sign = (c_sign ^ want_sign) & (1u - is_bad) & (1u - bad_scale);
    const uint32_t bad_zero = is_zero & nz32(u) & (1u - bad_scale);
#if TV_RECAST_A11_MUTANT == 1
    // Mutant 1 (harness-only): skip saturation code enforcement on |y| >= 448.
    const uint32_t bad_sat = bad_zero;
#else
    const uint32_t bad_sat = (is_sat & nz32(u ^ 0x7Eu)) | bad_zero;
#endif

    // Independent exact Voronoi bracket key comparison.
    const uint64_t key_y = (((uint64_t)(e_scaled + 512)) << 23) | (uint64_t)frac23;
    const uint32_t is_u_norm = nz32(c_exp);
    const uint32_t is_binade = (1u - nz32(c_man)) & opq32((1u - c_exp) >> 31);
    const uint32_t has_lo = nz32(u);
    const uint32_t v_lo_sub = u32_sel(has_lo, 2u * c_man - 1u, 1u);
    const uint32_t v_lo_nrm = u32_sel(is_binade, 31u, 15u + 2u * c_man);
    const int e_lo_nrm = ((int)c_exp - 11) - (int)is_binade;
    const uint32_t v_lo = u32_sel(is_u_norm, v_lo_nrm, v_lo_sub);
    const int e_lo = i32_sel(is_u_norm, e_lo_nrm, -10);
    const uint64_t key_lo = pack_dyadic5_cf(v_lo, e_lo);

    const uint32_t has_hi = nz32(u ^ 126u);
    const uint32_t v_hi = u32_sel(is_u_norm, 17u + 2u * c_man, 1u + 2u * c_man);
    const int e_hi = i32_sel(is_u_norm, (int)c_exp - 11, -10);
    const uint64_t key_hi = pack_dyadic5_cf(v_hi, e_hi);

#if TV_RECAST_A11_MUTANT == 2
    // Mutant 2 (harness-only): drop tie-to-even parity check at exact E4M3 midpoints.
    const uint64_t is_odd = 0ull;
#else
    const uint64_t is_odd = (uint64_t)(u & 1u);
#endif
    const uint64_t lt_lo = borrow64(key_y, key_lo);
    const uint64_t eq_lo = 1ull - nz64(key_y ^ key_lo);
    const uint64_t gt_hi = borrow64(key_hi, key_y);
    const uint64_t eq_hi = 1ull - nz64(key_y ^ key_hi);
    const uint64_t too_lo = (uint64_t)has_lo & (lt_lo | (eq_lo & is_odd));
    const uint64_t too_hi = (uint64_t)has_hi & (gt_hi | (eq_hi & is_odd));
    const uint32_t check_brk = valid & (1u - is_sat) & (1u - code_nan);
    const uint32_t bad_bracket = (uint32_t)(too_lo | too_hi) & check_brk;

    const uint64_t want_field = code_to_field_cf(c_sign, c_exp, c_man, scale_f);
    const uint32_t non_canon = 1u - (uint32_t)borrow64(field_val, TV_P);
    const uint32_t field_diff = (uint32_t)nz64(field_val ^ want_field);
#if TV_RECAST_A11_MUTANT == 3
    // Mutant 3 (harness-only): skip Goldilocks MR14 field-value verification.
    const uint32_t bad_field = 0u;
#else
    const uint32_t bad_field =
        (non_canon | field_diff) & (1u - code_nan) & (1u - is_bad) & (1u - bad_scale);
#endif

    return (is_bad * BAD_NONFINITE) | (code_nan * BAD_CODE_NAN) | (bad_sign * BAD_SIGN) |
           (bad_sat * BAD_SAT) | (bad_bracket * BAD_BRACKET) | (bad_field * BAD_FIELD) |
           (bad_scale * BAD_SCALE);
}

// Constant-flow exact FP32 -> Goldilocks field for RMSNorm gains.
__device__ __forceinline__ uint32_t tv_recast_a11_gain_one(uint32_t w, uint64_t pow2_m149_f,
                                                           uint64_t* out_field) {
    const uint32_t sign = w >> 31;
    const uint32_t e_in = (w >> 23) & 0xFFu;
    const uint32_t f_in = w & 0x007FFFFFu;
    const uint32_t is_bad = opq32((254u - e_in) >> 31);
    const uint32_t h_in = nz32(e_in);
    const uint64_t m24 = (uint64_t)(f_in | (h_in << 23));
    const uint32_t exp_pos = (e_in + (1u - h_in)) - 1u;
    const uint32_t lo5 = exp_pos & 31u;
    const uint64_t b5 = opq64((uint64_t)((exp_pos >> 5) & 1u));
    const uint64_t b6 = opq64((uint64_t)((exp_pos >> 6) & 1u));
    const uint64_t b7 = opq64((uint64_t)((exp_pos >> 7) & 1u));

    uint64_t acc = m24 << lo5;
    acc = u64_sel(b5, tv_fmul(acc, 1ull << 32), acc);
    acc = u64_sel(b6, tv_fmul(acc, TV_EPS), acc);
    acc = u64_sel(b7, tv_fmul(acc, TV_POW2_128), acc);
    const uint64_t pos = tv_fmul(acc, pow2_m149_f);
    const uint64_t neg = (TV_P - pos) & (0ull - nz64(pos));
    *out_field = u64_sel((uint64_t)sign, neg, pos) & (0ull - (uint64_t)(1u - is_bad));
    return is_bad;
}

// ----------------------------------------------------------------------------
// Production __global__ kernels (all strictly constant-flow on sm_90).
// Secret pointers: d_w, d_code, d_field, d_s_t (NO host secret s_T!).
// ----------------------------------------------------------------------------

__global__ void __launch_bounds__(TPB)
tv_recast_a11_kernel(const uint32_t* __restrict__ d_w, uint8_t* __restrict__ d_code,
                     uint64_t* __restrict__ d_field, const int* __restrict__ d_s_t,
                     unsigned long long* __restrict__ d_n_bad, long long n,
                     uint64_t base_m135_f) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long n_pad = (n + 31LL) & ~31LL;

    int s_t = 0;
    const uint32_t bad_scale = validate_scale_dev_cf(__ldg(d_s_t), &s_t);
    const uint64_t scale_f = dev_scale_factor_cf(s_t, base_m135_f);

    uint32_t local_bad = 0u;
    for (long long i = tid; i < n_pad; i += stride) {
        const uint32_t in_range = (i < n) ? 1u : 0u;
        const uint32_t w = in_range ? __ldg(d_w + i) : 0u;
        uint8_t code = 0;
        uint64_t fv = 0;
        const uint32_t bad = tv_recast_a11_one(w, s_t, scale_f, bad_scale, &code, &fv);
        if (in_range) {
            if (d_code != nullptr) d_code[i] = code;
            if (d_field != nullptr) d_field[i] = fv;
        }
        local_bad += bad & in_range;
    }

    const uint32_t wb = __reduce_add_sync(FULL, local_bad);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_n_bad, (unsigned long long)wb);
    }
}

__global__ void __launch_bounds__(TPB)
tv_recast_a11_gains_kernel(const uint32_t* __restrict__ d_w, uint64_t* __restrict__ d_field,
                           unsigned long long* __restrict__ d_n_bad, long long n,
                           uint64_t pow2_m149_f) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long n_pad = (n + 31LL) & ~31LL;
    uint32_t local_bad = 0u;

    for (long long i = tid; i < n_pad; i += stride) {
        const uint32_t in_range = (i < n) ? 1u : 0u;
        const uint32_t w = in_range ? __ldg(d_w + i) : 0u;
        uint64_t fv = 0;
        const uint32_t bad = tv_recast_a11_gain_one(w, pow2_m149_f, &fv);
        if (in_range) d_field[i] = fv;
        local_bad += bad & in_range;
    }

    const uint32_t wb = __reduce_add_sync(FULL, local_bad);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_n_bad, (unsigned long long)wb);
    }
}

__global__ void __launch_bounds__(TPB)
tv_recast_a11_verify_kernel(const uint32_t* __restrict__ d_w, const uint8_t* __restrict__ d_code,
                            const uint64_t* __restrict__ d_field, const int* __restrict__ d_s_t,
                            unsigned long long* __restrict__ d_n_bad,
                            uint32_t* __restrict__ d_or_bad, long long n, uint64_t base_m135_f) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long n_pad = (n + 31LL) & ~31LL;

    int s_t = 0;
    const uint32_t bad_scale = validate_scale_dev_cf(__ldg(d_s_t), &s_t);
    const uint64_t scale_f = dev_scale_factor_cf(s_t, base_m135_f);

    uint32_t local_bad = 0u;
    uint32_t local_or = 0u;
    for (long long i = tid; i < n_pad; i += stride) {
        const uint32_t in_range = (i < n) ? 1u : 0u;
        const uint32_t w = in_range ? __ldg(d_w + i) : 0u;
        const uint8_t c = in_range ? __ldg(d_code + i) : (uint8_t)0u;
        const uint64_t fv = in_range ? __ldg(d_field + i) : 0ull;
        const uint32_t fl = tv_recast_a11_verify_one(w, s_t, scale_f, bad_scale, c, fv);
        const uint32_t fm = fl & (0u - in_range);
        local_bad += nz32(fm);
        local_or |= fm;
    }

    const uint32_t wb = __reduce_add_sync(FULL, local_bad);
    const uint32_t wo = __reduce_or_sync(FULL, local_or);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_n_bad, (unsigned long long)wb);
        if (d_or_bad != nullptr) atomicOr(d_or_bad, wo);
    }
}

// Host integer-only Goldilocks helpers for fixed public constants (never touch secret s_T).
inline uint64_t host_gl_mul(uint64_t a, uint64_t b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t lo = (uint64_t)prod;
    uint64_t hi = (uint64_t)(prod >> 64);
    uint64_t hh = hi >> 32;
    uint64_t hl = hi & TV_EPS;
    uint64_t t0 = lo - hh;
    if (lo < hh) t0 -= TV_EPS;
    uint64_t t1 = hl * TV_EPS;
    uint64_t r = t0 + t1;
    if (r < t0) r += TV_EPS;
    if (r >= TV_P) r -= TV_P;
    return r;
}

inline uint64_t host_gl_pow2(int k) {
    uint64_t base = (k >= 0) ? 2ull : TV_INV2;
    unsigned int e = (k >= 0) ? (unsigned int)k : (unsigned int)(-k);
    uint64_t acc = 1ull;
    while (e > 0u) {
        if (e & 1u) acc = host_gl_mul(acc, base);
        base = host_gl_mul(base, base);
        e >>= 1;
    }
    return acc;
}

inline uint64_t host_base_m135(int mont) {
    uint64_t c = host_gl_pow2(-135);
    return mont ? host_gl_mul(c, TV_EPS) : c;
}

inline uint64_t host_pow2_m149(int mont) {
    uint64_t c = host_gl_pow2(-149);
    return mont ? host_gl_mul(c, TV_EPS) : c;
}

inline unsigned calc_grid(long long n) {
    long long blocks = (n + TPB - 1) / TPB;
    if (blocks < 1) blocks = 1;
    if (blocks > MAX_GRID) blocks = MAX_GRID;
    return (unsigned)blocks;
}

}  // namespace tv_recast_a11

// ----------------------------------------------------------------------------
// C FFI entry points (enqueue-only; fail-closed d_n_bad; preserves prior CUDA
// errors; never resets d_n_bad inside per-tensor launchers; device-resident d_s_t).
// ----------------------------------------------------------------------------

extern "C" int zkml_tv_recast_a11_reset_status_dev(unsigned long long* d_n_bad,
                                                   uint32_t* d_or_bad, cudaStream_t st) {
    cudaError_t prev = cudaPeekAtLastError();
    if (prev != cudaSuccess) return (int)prev;
    if (d_n_bad == nullptr) return -1;
    cudaError_t e = cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), st);
    if (e == cudaSuccess && d_or_bad != nullptr) {
        e = cudaMemsetAsync(d_or_bad, 0, sizeof(uint32_t), st);
    }
    return (int)e;
}

extern "C" int zkml_tv_recast_a11_dev(const uint32_t* d_w, uint8_t* d_code, uint64_t* d_field,
                                      const int* d_s_t, unsigned long long* d_n_bad, long long n,
                                      int mont, cudaStream_t st) {
    using namespace tv_recast_a11;
    cudaError_t prev = cudaPeekAtLastError();
    if (prev != cudaSuccess) return (int)prev;
    if (d_w == nullptr || d_s_t == nullptr || d_n_bad == nullptr ||
        (d_code == nullptr && d_field == nullptr)) {
        return -1;
    }
    if (n <= 0) return -2;
    const uint64_t base_m135_f = host_base_m135(mont);
    tv_recast_a11_kernel<<<calc_grid(n), TPB, 0, st>>>(d_w, d_code, d_field, d_s_t, d_n_bad, n,
                                                       base_m135_f);
    return (int)cudaPeekAtLastError();
}

// Explicit alias for device-resident secret scale launcher.
extern "C" int zkml_tv_recast_a11_dev_scale(const uint32_t* d_w, uint8_t* d_code,
                                            uint64_t* d_field, const int* d_s_t,
                                            unsigned long long* d_n_bad, long long n, int mont,
                                            cudaStream_t st) {
    return zkml_tv_recast_a11_dev(d_w, d_code, d_field, d_s_t, d_n_bad, n, mont, st);
}

extern "C" int zkml_tv_recast_a11_gains_dev(const uint32_t* d_w, uint64_t* d_field,
                                            unsigned long long* d_n_bad, long long n, int mont,
                                            cudaStream_t st) {
    using namespace tv_recast_a11;
    cudaError_t prev = cudaPeekAtLastError();
    if (prev != cudaSuccess) return (int)prev;
    if (d_w == nullptr || d_field == nullptr || d_n_bad == nullptr) return -1;
    if (n <= 0) return -2;
    const uint64_t pow_m149 = host_pow2_m149(mont);
    tv_recast_a11_gains_kernel<<<calc_grid(n), TPB, 0, st>>>(d_w, d_field, d_n_bad, n, pow_m149);
    return (int)cudaPeekAtLastError();
}

extern "C" int zkml_tv_recast_a11_verify_dev(const uint32_t* d_w, const uint8_t* d_code,
                                             const uint64_t* d_field, const int* d_s_t,
                                             unsigned long long* d_n_bad, uint32_t* d_or_bad,
                                             long long n, int mont, cudaStream_t st) {
    using namespace tv_recast_a11;
    cudaError_t prev = cudaPeekAtLastError();
    if (prev != cudaSuccess) return (int)prev;
    if (d_w == nullptr || d_code == nullptr || d_field == nullptr || d_s_t == nullptr ||
        d_n_bad == nullptr) {
        return -1;
    }
    if (n <= 0) return -2;
    const uint64_t base_m135_f = host_base_m135(mont);
    tv_recast_a11_verify_kernel<<<calc_grid(n), TPB, 0, st>>>(d_w, d_code, d_field, d_s_t, d_n_bad,
                                                              d_or_bad, n, base_m135_f);
    return (int)cudaPeekAtLastError();
}

// ============================================================================
// Standalone GPU Parity / Exhaustive 2^31 Sweep / Llama Nano 8M Bench / Mutant
// Harness (-DTV_RECAST_A11_MAIN; excluded from library .cubin).
// ============================================================================
#ifdef TV_RECAST_A11_MAIN

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tv_recast_a11;

const char* PIN_NANO8M_CODES_SHA256 =
    "16e21f9375233ca40dda461f5a372a0dd76f26634b45108fbb37be85abe345db";
const char* PIN_NANO8M_MR14_SHA256 =
    "dc51505364eaa7f602a2299f02f0f560417ba1dcc59b2a139755ab6b2d460f15";

long long g_ok = 0;
long long g_bad = 0;

void check(bool ok, int line, const char* fmt, ...) {
    if (ok) {
        ++g_ok;
        return;
    }
    if (++g_bad <= 40) {
        va_list ap;
        va_start(ap, fmt);
        printf("A11_CUDA FAIL line=%d ", line);
        vprintf(fmt, ap);
        printf("\n");
        va_end(ap);
    }
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            printf("A11_CUDA CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_));        \
            exit(2);                                                                             \
        }                                                                                        \
    } while (0)

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void poison() { CK(cudaMemset(p, 0xA5, n * sizeof(T))); }
    void zero() { CK(cudaMemset(p, 0, n * sizeof(T))); }
    void up(const std::vector<T>& h) {
        CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void up1(const T& v) { CK(cudaMemcpy(p, &v, sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct Sha256 {
    uint32_t st[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t blen;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};

    static inline uint32_t ror(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

    Sha256() { reset(); }
    void reset() {
        st[0] = 0x6a09e667u; st[1] = 0xbb67ae85u; st[2] = 0x3c6ef372u; st[3] = 0xa54ff53au;
        st[4] = 0x510e527fu; st[5] = 0x9b05688cu; st[6] = 0x1f83d9abu; st[7] = 0x5be0cd19u;
        bitlen = 0;
        blen = 0;
    }
    void block(const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) |
                   ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
        uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
    void update(const uint8_t* data, size_t len) {
        bitlen += (uint64_t)len * 8ull;
        while (len > 0) {
            size_t take = std::min(len, 64 - blen);
            memcpy(buf + blen, data, take);
            blen += take;
            data += take;
            len -= take;
            if (blen == 64) {
                block(buf);
                blen = 0;
            }
        }
    }
    std::string hex_digest() {
        buf[blen++] = 0x80u;
        if (blen > 56) {
            memset(buf + blen, 0, 64 - blen);
            block(buf);
            blen = 0;
        }
        memset(buf + blen, 0, 56 - blen);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bitlen >> (56 - 8 * i));
        block(buf);
        char out[65];
        for (int i = 0; i < 8; ++i) snprintf(out + i * 8, 9, "%08x", st[i]);
        out[64] = '\0';
        return std::string(out);
    }
};

constexpr uint32_t Sha256::K[64];

inline uint64_t splitmix64(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline uint32_t synth_weight_fp32(uint64_t* s, uint32_t exp_base) {
    uint64_t r = splitmix64(s);
    uint32_t sign = (uint32_t)(r >> 63) << 31;
    uint32_t sel = (uint32_t)(r & 0x3FFu);
    if (sel == 0u) return sign;
    if (sel == 1u) return sign | ((uint32_t)(r >> 10) & 0x007FFFFFu) | 1u;
    uint32_t e_off = (uint32_t)((r >> 10) & 7u);
    uint32_t exp = exp_base + e_off;
    if (exp > 254u) exp = 254u;
    uint32_t man = (uint32_t)(r >> 16) & 0x007FFFFFu;
    return sign | (exp << 23) | man;
}

inline uint32_t synth_gain_fp32(uint64_t* s) {
    uint64_t r = splitmix64(s);
    uint32_t exp = 126u + (uint32_t)(r & 1u);
    uint32_t man = (uint32_t)(r >> 8) & 0x007FFFFFu;
    return (exp << 23) | man;
}

inline uint64_t host_scale_factor_ref(int s_t, int mont) {
    uint64_t c = host_gl_pow2(-9 - s_t);
    return mont ? host_gl_mul(c, TV_EPS) : c;
}

void host_recast_ref(uint32_t w, int s_t, int mont, uint8_t* out_code, uint64_t* out_field) {
    uint32_t sign = w >> 31;
    uint32_t e_in = (w >> 23) & 0xFFu;
    uint32_t f_in = w & 0x007FFFFFu;
    if ((w & 0x7FFFFFFFu) == 0u) {
        *out_code = 0u;
        *out_field = 0ull;
        return;
    }
    uint32_t m_norm;
    int e_unbiased;
    if (e_in == 0u) {
        unsigned lz = (unsigned)__builtin_clz(f_in) - 8u;
        m_norm = f_in << lz;
        e_unbiased = -126 - (int)lz;
    } else {
        m_norm = (1u << 23) | f_in;
        e_unbiased = (int)e_in - 127;
    }
    uint32_t frac23 = m_norm & 0x007FFFFFu;
    int e_scaled = e_unbiased + s_t;
    uint32_t exp_out = 0, man_out = 0;
    if (e_scaled > 8 || (e_scaled == 8 && frac23 >= 0x00600000u)) {
        exp_out = 15u;
        man_out = 6u;
    } else if (e_scaled <= -7) {
        int sh = 14 - e_scaled;
        if (sh < 25) {
            uint64_t m64 = m_norm;
            uint32_t q = (uint32_t)(m64 >> sh);
            uint64_t half = 1ull << (sh - 1);
            uint64_t rem = m64 & ((1ull << sh) - 1ull);
            uint32_t inc = (rem > half || (rem == half && (q & 1u) == 1u)) ? 1u : 0u;
            uint32_t ms = q + inc;
            if (ms >= 8u) { exp_out = 1u; man_out = 0u; }
            else { exp_out = 0u; man_out = ms; }
        }
    } else {
        uint32_t q = frac23 >> 20;
        uint32_t rem = frac23 & 0x000FFFFFu;
        uint32_t inc = (rem > 0x00080000u || (rem == 0x00080000u && (q & 1u) == 1u)) ? 1u : 0u;
        uint32_t ms = q + inc;
        exp_out = (uint32_t)(e_scaled + 7) + (ms >> 3);
        man_out = ms & 7u;
    }
    *out_code = (uint8_t)((sign << 7) | (exp_out << 3) | man_out);
    uint64_t grid = (exp_out == 0u) ? (uint64_t)man_out : ((8ull + man_out) << (exp_out - 1u));
    uint64_t pos = host_gl_mul(grid, host_scale_factor_ref(s_t, mont));
    *out_field = (sign && pos != 0ull) ? (TV_P - pos) : pos;
}

uint64_t host_gain_ref(uint32_t w, int mont) {
    uint32_t sign = w >> 31;
    uint32_t e_in = (w >> 23) & 0xFFu;
    uint32_t f_in = w & 0x007FFFFFu;
    uint64_t m24 = (e_in == 0u) ? (uint64_t)f_in : (uint64_t)((1u << 23) | f_in);
    int exp2 = (e_in == 0u) ? -149 : ((int)e_in - 150);
    uint64_t c = host_gl_mul(m24, host_gl_pow2(exp2));
    if (sign && c != 0ull) c = TV_P - c;
    return mont ? host_gl_mul(c, TV_EPS) : c;
}

__global__ void fill_seq_kernel(uint32_t* d_w, uint32_t base, uint32_t sign_mask, long long n) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = tid; i < n; i += stride) {
        d_w[i] = sign_mask | (base + (uint32_t)i);
    }
}

__global__ void double_oracle_check_kernel(const uint32_t* __restrict__ d_w,
                                           const uint8_t* __restrict__ d_code,
                                           const uint64_t* __restrict__ d_field, long long n,
                                           double scale_d, uint64_t scale_f,
                                           unsigned long long* __restrict__ d_mismatches) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    unsigned long long local_mm = 0ull;
    for (long long i = tid; i < n; i += stride) {
        uint32_t w = d_w[i];
        if (((w >> 23) & 0xFFu) == 255u) continue;
        float xf = __uint_as_float(w);
        double a = (double)xf * scale_d;
        uint32_t sign = (a < 0.0) ? 1u : 0u;
        double ax = fabs(a);
        uint32_t exp_o = 0u, man_o = 0u;
        if (ax == 0.0) {
            sign = 0u;
        } else if (ax >= 448.0) {
            exp_o = 15u;
            man_o = 6u;
        } else if (ax < 0.015625) {
            int m = (int)rint(ax * 512.0);
            if (m >= 8) { exp_o = 1u; man_o = 0u; }
            else { exp_o = 0u; man_o = (uint32_t)m; }
        } else {
            int e = 0;
            double fr = frexp(ax, &e);
            e -= 1;
            double m_d = rint((2.0 * fr - 1.0) * 8.0);
            int m = (int)m_d;
            if (m >= 8) { e += 1; m = 0; }
            exp_o = (uint32_t)(e + 7);
            man_o = (uint32_t)m;
        }
        uint8_t want_code = (uint8_t)((sign << 7) | (exp_o << 3) | man_o);
        uint64_t want_field = code_to_field_cf(sign, exp_o, man_o, scale_f);
        if (d_code[i] != want_code || d_field[i] != want_field) {
            ++local_mm;
        }
    }
    if (local_mm != 0ull) atomicAdd(d_mismatches, local_mm);
}

void run_tamper_and_boundary_suite() {
    // 1. FIPS 180-4 SHA-256 "abc" KAT.
    {
        Sha256 h;
        h.update((const uint8_t*)"abc", 3);
        CHECK(h.hex_digest() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "sha256 abc kat");
    }

    // 2. Dense CPU vs GPU parity across all 254 exponents and safe scales [-9, 126].
    std::vector<uint32_t> corners;
    uint32_t ms[] = {0x000000u, 0x000001u, 0x07FFFFu, 0x080000u, 0x080001u, 0x400000u,
                     0x57FFFFu, 0x580000u, 0x580001u, 0x5FFFFFu, 0x600000u, 0x600001u,
                     0x77FFFFu, 0x780000u, 0x780001u, 0x7FFFFFu};
    for (uint32_t e = 0; e < 255u; ++e) {
        for (uint32_t m : ms) {
            corners.push_back((e << 23) | m);
            corners.push_back(0x80000000u | (e << 23) | m);
        }
    }
    const size_t nc = corners.size();
    Dev<uint32_t> dw(nc);
    Dev<uint8_t> dc(nc);
    Dev<uint64_t> df(nc);
    Dev<int> ds(1);
    Dev<unsigned long long> d_nbad(1);
    Dev<uint32_t> d_or(1);
    dw.up(corners);

    const int scales[] = {-9, -6, -1, 0, 1, 6, 12, 126};
    for (int s_t : scales) {
        ds.up1(s_t);
        for (int mont = 0; mont <= 1; ++mont) {
            dc.poison();
            df.poison();
            CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "reset status");
            CHECK(zkml_tv_recast_a11_dev_scale(dw.p, dc.p, df.p, ds.p, d_nbad.p, (long long)nc,
                                               mont, 0) == 0,
                  "recast corners launch s=%d mont=%d", s_t, mont);
            CHECK(zkml_tv_recast_a11_verify_dev(dw.p, dc.p, df.p, ds.p, d_nbad.p, d_or.p,
                                                (long long)nc, mont, 0) == 0,
                  "verify corners launch s=%d mont=%d", s_t, mont);
            CK(cudaDeviceSynchronize());
            auto h_c = dc.down();
            auto h_f = df.down();
            auto h_nb = d_nbad.down()[0];
            auto h_or = d_or.down()[0];
            CHECK(h_nb == 0ull && h_or == 0u, "corners verify s=%d mont=%d bad=%llu or=%#x", s_t,
                  mont, h_nb, h_or);
            size_t mm = 0;
            for (size_t i = 0; i < nc; ++i) {
                uint8_t rc = 0;
                uint64_t rf = 0;
                host_recast_ref(corners[i], s_t, mont, &rc, &rf);
                if (h_c[i] != rc || h_f[i] != rf) ++mm;
            }
            CHECK(mm == 0, "corners cpu-gpu parity s=%d mont=%d mm=%zu", s_t, mont, mm);
        }
    }

    // 3. Exact RMSNorm gains parity across all corners + 4,352 words.
    {
        std::vector<uint32_t> gw(4352);
        uint64_t rng = 0x4741494E5F313700ull;
        for (size_t i = 0; i < gw.size(); ++i) gw[i] = synth_gain_fp32(&rng);
        gw[0] = 0x00000000u;
        gw[1] = 0x80000000u;
        gw[2] = 0x3F800000u;
        gw[3] = 0xBF800000u;
        gw[4] = 0x00000001u;
        gw[5] = 0x7F7FFFFFu;
        Dev<uint32_t> dgw(gw.size());
        Dev<uint64_t> dgf(gw.size());
        dgw.up(gw);
        for (int mont = 0; mont <= 1; ++mont) {
            dgf.poison();
            CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0) == 0, "reset gains");
            CHECK(zkml_tv_recast_a11_gains_dev(dgw.p, dgf.p, d_nbad.p, (long long)gw.size(), mont,
                                               0) == 0,
                  "gains launch mont=%d", mont);
            CK(cudaDeviceSynchronize());
            auto hf = dgf.down();
            CHECK(d_nbad.down()[0] == 0ull, "gains n_bad mont=%d", mont);
            size_t mm = 0;
            for (size_t i = 0; i < gw.size(); ++i) {
                if (hf[i] != host_gain_ref(gw[i], mont)) ++mm;
            }
            CHECK(mm == 0, "gains cpu-gpu parity mont=%d mm=%zu", mont, mm);
        }
    }

    // 4. Negative controls (also kill TV_RECAST_A11_MUTANT = 1, 2, 3!).
    auto run_one_tamper = [&](const char* name, uint32_t w, int s_t, uint8_t code, uint64_t fv,
                              uint32_t want_flag) {
        Dev<uint32_t> tw(1);
        Dev<uint8_t> tc(1);
        Dev<uint64_t> tf(1);
        Dev<int> ts(1);
        tw.up1(w);
        tc.up1(code);
        tf.up1(fv);
        ts.up1(s_t);
        CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "reset %s", name);
        CHECK(zkml_tv_recast_a11_verify_dev(tw.p, tc.p, tf.p, ts.p, d_nbad.p, d_or.p, 1, 1, 0) == 0,
              "tamper %s launch", name);
        CK(cudaDeviceSynchronize());
        uint64_t nb = d_nbad.down()[0];
        uint32_t fl = d_or.down()[0];
        CHECK(nb == 1ull && (fl & want_flag) != 0u,
              "tamper %s MUST reject: got nb=%llu flags=%#x want_flag=%#x", name,
              (unsigned long long)nb, fl, want_flag);
    };

    auto field_for = [](uint8_t code) -> uint64_t {
        uint32_t s = code >> 7, e = (code >> 3) & 0xFu, m = code & 7u;
        uint64_t grid = (e == 0u) ? (uint64_t)m : ((8ull + m) << (e - 1u));
        uint64_t pos = host_gl_mul(grid, host_scale_factor_ref(0, 1));
        return (s && pos != 0ull) ? (TV_P - pos) : pos;
    };

    // Mutant 1 target: saturated input 500.0 forged to 0x7C (384.0) with consistent field.
    run_one_tamper("saturate_forged_code", 0x43FA0000u, 0, 0x7Cu, field_for(0x7Cu), BAD_SAT);
    // Mutant 2 target: exact midpoint tie 1.0625 forged to odd 0x39 instead of even 0x38.
    run_one_tamper("tie_even_forged_odd", 0x3F880000u, 0, 0x39u, field_for(0x39u), BAD_BRACKET);
    // Mutant 3 target: honest 1.5 (code 0x3C) with MR14 field cell corrupted by +1 mod p.
    run_one_tamper("mr14_field_corrupted", 0x3FC00000u, 0, 0x3Cu, (field_for(0x3Cu) + 1ull) % TV_P,
                   BAD_FIELD);
    // Additional negative controls: subnormal, sign, NaN code, NaN input, non-canonical field, bad s_T.
    run_one_tamper("subnormal_forged_bin", 0x3B500000u, 0, 0x05u, field_for(0x05u), BAD_BRACKET);
    run_one_tamper("sign_flipped", 0x3FC00000u, 0, 0xBCu, field_for(0xBCu), BAD_SIGN);
    run_one_tamper("code_nan_0x7F", 0x3F800000u, 0, 0x7Fu, 0ull, BAD_CODE_NAN);
    run_one_tamper("input_qnan", 0x7FC00000u, 0, 0x00u, 0ull, BAD_NONFINITE);
    run_one_tamper("field_non_canonical_P", 0x3FC00000u, 0, 0x3Cu, TV_P, BAD_FIELD);

    // P1-5: s_T = -10 (and -126, INT_MIN, 127, INT_MAX) MUST be flagged on device in BOTH kernels!
    const int bad_scales[] = {INT_MIN, -126, -10, 127, INT_MAX};
    for (int bs : bad_scales) {
        run_one_tamper("unsafe_scale_verify", 0x3F800000u, bs, 0x38u, field_for(0x38u), BAD_SCALE);
        Dev<uint32_t> tw(4);
        Dev<uint8_t> tc(4);
        Dev<uint64_t> tf(4);
        Dev<int> ts(1);
        tw.up({0x3F800000u, 0x3FC00000u, 0xBF800000u, 0x00000000u});
        ts.up1(bs);
        CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0) == 0, "reset bs=%d", bs);
        CHECK(zkml_tv_recast_a11_dev(tw.p, tc.p, tf.p, ts.p, d_nbad.p, 4, 1, 0) == 0,
              "unsafe scale recast launch bs=%d", bs);
        CK(cudaDeviceSynchronize());
        CHECK(d_nbad.down()[0] == 4ull, "unsafe scale recast bs=%d bad=%llu want 4", bs,
              d_nbad.down()[0]);
    }

    // P1-4: Fail-closed null d_n_bad / null d_s_t refused by all launchers.
    CHECK(zkml_tv_recast_a11_dev(dw.p, dc.p, df.p, ds.p, nullptr, 1, 1, 0) == -1, "null d_n_bad");
    CHECK(zkml_tv_recast_a11_dev(dw.p, dc.p, df.p, nullptr, d_nbad.p, 1, 1, 0) == -1, "null d_s_t");
    CHECK(zkml_tv_recast_a11_gains_dev(dw.p, df.p, nullptr, 1, 1, 0) == -1, "gains null d_n_bad");
    CHECK(zkml_tv_recast_a11_verify_dev(dw.p, dc.p, df.p, ds.p, nullptr, d_or.p, 1, 1, 0) == -1,
          "verify null d_n_bad");
    CHECK(zkml_tv_recast_a11_verify_dev(dw.p, dc.p, df.p, nullptr, d_nbad.p, d_or.p, 1, 1, 0) == -1,
          "verify null d_s_t");

    // Non-finite count accumulation across recast + gains without intermediate reset!
    {
        std::vector<uint32_t> bads = {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFFFFFFFu, 0x3F800000u};
        Dev<uint32_t> db(bads.size());
        Dev<uint8_t> dbc(bads.size());
        Dev<uint64_t> dbf(bads.size());
        db.up(bads);
        ds.up1(0);
        CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0) == 0, "reset accum");
        CHECK(zkml_tv_recast_a11_dev(db.p, dbc.p, dbf.p, ds.p, d_nbad.p, (long long)bads.size(), 1,
                                     0) == 0,
              "nonfinite recast launch");
        CHECK(zkml_tv_recast_a11_gains_dev(db.p, dbf.p, d_nbad.p, (long long)bads.size(), 1, 0) == 0,
              "nonfinite gains launch");
        CK(cudaDeviceSynchronize());
        CHECK(d_nbad.down()[0] == 8ull, "accumulated nonfinite count=%llu want 8 (4+4)",
              d_nbad.down()[0]);
    }
}

void run_exhaustive_2_to_31_sweep(bool quick) {
    const long long CHUNK = quick ? (1LL << 18) : (1LL << 24);
    const uint64_t TOTAL_MAGS = quick ? (uint64_t)CHUNK : (1ull << 31);
    const uint64_t FINITE_MAGS = 255ull * (1ull << 23);
    const uint64_t NONFIN_MAGS = (1ull << 23);

    Dev<uint32_t> dw((size_t)CHUNK);
    Dev<uint8_t> dc((size_t)CHUNK);
    Dev<uint64_t> df((size_t)CHUNK);
    Dev<int> ds(1);
    Dev<unsigned long long> d_nbad(1);
    Dev<unsigned long long> d_mm(1);
    Dev<uint32_t> d_or(1);

    const int sweep_scales[] = {-9, -6, 0, 6, 12};
    unsigned long long grand_finite_checked = 0ull;

    for (int s_t : sweep_scales) {
        ds.up1(s_t);
        double scale_d = ldexp(1.0, s_t);
        uint64_t scale_f = host_scale_factor_ref(s_t, 1);
        unsigned long long total_nonfin = 0ull;
        unsigned long long total_verify_bad = 0ull;
        unsigned long long total_mm = 0ull;

        for (uint64_t base = 0; base < TOTAL_MAGS; base += (uint64_t)CHUNK) {
            long long len = (long long)std::min((uint64_t)CHUNK, TOTAL_MAGS - base);
            fill_seq_kernel<<<calc_grid(len), TPB>>>(dw.p, (uint32_t)base, 0u, len);
            CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "sweep reset");
            CHECK(zkml_tv_recast_a11_dev(dw.p, dc.p, df.p, ds.p, d_nbad.p, len, 1, 0) == 0,
                  "sweep recast s=%d base=%#llx", s_t, (unsigned long long)base);
            CK(cudaDeviceSynchronize());
            total_nonfin += d_nbad.down()[0];

            long long fin_len = len;
            if (base >= FINITE_MAGS) {
                fin_len = 0;
            } else if (base + (uint64_t)len > FINITE_MAGS) {
                fin_len = (long long)(FINITE_MAGS - base);
            }
            if (fin_len > 0) {
                CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0,
                      "sweep vreset");
                CHECK(zkml_tv_recast_a11_verify_dev(dw.p, dc.p, df.p, ds.p, d_nbad.p, d_or.p,
                                                    fin_len, 1, 0) == 0,
                      "sweep verify s=%d base=%#llx", s_t, (unsigned long long)base);
                CK(cudaMemset(d_mm.p, 0, sizeof(unsigned long long)));
                double_oracle_check_kernel<<<calc_grid(fin_len), TPB>>>(
                    dw.p, dc.p, df.p, fin_len, scale_d, scale_f, d_mm.p);
                CK(cudaDeviceSynchronize());
                total_verify_bad += d_nbad.down()[0];
                total_mm += d_mm.down()[0];
                grand_finite_checked += (unsigned long long)fin_len;
            }
        }
        if (!quick) {
            CHECK(total_nonfin == NONFIN_MAGS, "sweep s=%d nonfin=%llu want %llu", s_t, total_nonfin,
                  (unsigned long long)NONFIN_MAGS);
        }
        CHECK(total_verify_bad == 0ull, "sweep s=%d verify_bad=%llu", s_t, total_verify_bad);
        CHECK(total_mm == 0ull, "sweep s=%d oracle_mismatches=%llu", s_t, total_mm);
    }

    if (!quick) {
        ds.up1(0);
        double scale_d = 1.0;
        uint64_t scale_f = host_scale_factor_ref(0, 1);
        unsigned long long neg_bad = 0ull, neg_mm = 0ull;
        for (uint64_t base = 0; base < FINITE_MAGS; base += (uint64_t)CHUNK) {
            long long len = (long long)std::min((uint64_t)CHUNK, FINITE_MAGS - base);
            fill_seq_kernel<<<calc_grid(len), TPB>>>(dw.p, (uint32_t)base, 0x80000000u, len);
            CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "neg reset");
            CHECK(zkml_tv_recast_a11_dev(dw.p, dc.p, df.p, ds.p, d_nbad.p, len, 1, 0) == 0,
                  "neg sweep recast");
            CHECK(zkml_tv_recast_a11_verify_dev(dw.p, dc.p, df.p, ds.p, d_nbad.p, d_or.p, len, 1,
                                                0) == 0,
                  "neg sweep verify");
            CK(cudaMemset(d_mm.p, 0, sizeof(unsigned long long)));
            double_oracle_check_kernel<<<calc_grid(len), TPB>>>(dw.p, dc.p, df.p, len, scale_d,
                                                                scale_f, d_mm.p);
            CK(cudaDeviceSynchronize());
            neg_bad += d_nbad.down()[0];
            neg_mm += d_mm.down()[0];
            grand_finite_checked += (unsigned long long)len;
        }
        CHECK(neg_bad == 0ull && neg_mm == 0ull, "neg 2^31 sweep bad=%llu mm=%llu", neg_bad, neg_mm);
    }

    printf("A11_SWEEP mode=%s finite_checked=%llu\n", quick ? "quick" : "exhaustive_2p31",
           grand_finite_checked);
}

struct NanoTensorSpec {
    size_t len;
    bool is_gain;
    int s_t;
    uint32_t exp_base;
};

std::vector<NanoTensorSpec> llama_nano_8m_schedule() {
    std::vector<NanoTensorSpec> v;
    v.reserve(74);
    v.push_back({1048576, false, 11, 118});
    for (int l = 0; l < 8; ++l) {
        int s_off = (l % 5) - 2;
        v.push_back({262144, false, 10 + s_off, 119});
        v.push_back({262144, false, 10 + s_off, 119});
        v.push_back({262144, false, 11 + s_off, 118});
        v.push_back({65536, false, 9 + s_off, 120});
        v.push_back({65536, false, 9 + s_off, 120});
        v.push_back({16384, false, 8 + s_off, 121});
        v.push_back({16384, false, 8 + s_off, 121});
        v.push_back({256, true, 0, 127});
        v.push_back({256, true, 0, 127});
    }
    v.push_back({256, true, 0, 127});
    return v;
}

void run_llama_nano_8m_benchmark(bool quick) {
    const auto sched = llama_nano_8m_schedule();
    const size_t TOTAL_PARAMS = 8655104;
    const size_t WEIGHT_PARAMS = 8650752;
    const size_t GAIN_PARAMS = 4352;

    std::vector<uint32_t> h_all(TOTAL_PARAMS);
    std::vector<int> h_scales(sched.size());
    uint64_t rng = 0x4131315F4E414E4Full;
    size_t off = 0;
    for (size_t t = 0; t < sched.size(); ++t) {
        const auto& sp = sched[t];
        h_scales[t] = sp.s_t;
        if (!sp.is_gain) {
            for (size_t i = 0; i < sp.len; ++i) h_all[off + i] = synth_weight_fp32(&rng, sp.exp_base);
        } else {
            for (size_t i = 0; i < sp.len; ++i) h_all[off + i] = synth_gain_fp32(&rng);
        }
        off += sp.len;
    }
    CHECK(off == TOTAL_PARAMS, "nano8m total params=%zu", off);

    Dev<uint32_t> d_w(TOTAL_PARAMS);
    Dev<uint8_t> d_codes(WEIGHT_PARAMS);
    Dev<uint64_t> d_mr14(TOTAL_PARAMS);
    Dev<int> d_scales(sched.size());
    Dev<unsigned long long> d_nbad(1);
    Dev<uint32_t> d_or(1);
    d_w.up(h_all);
    d_scales.up(h_scales);
    d_codes.poison();
    d_mr14.poison();

    auto launch_all = [&]() {
        size_t w_off = 0, c_off = 0;
        for (size_t t = 0; t < sched.size(); ++t) {
            const auto& sp = sched[t];
            if (!sp.is_gain) {
                int rc = zkml_tv_recast_a11_dev(d_w.p + w_off, d_codes.p + c_off, d_mr14.p + w_off,
                                                d_scales.p + t, d_nbad.p, (long long)sp.len, 1, 0);
                CHECK(rc == 0, "nano8m recast tensor t=%zu", t);
                c_off += sp.len;
            } else {
                int rc = zkml_tv_recast_a11_gains_dev(d_w.p + w_off, d_mr14.p + w_off, d_nbad.p,
                                                      (long long)sp.len, 1, 0);
                CHECK(rc == 0, "nano8m gain tensor t=%zu", t);
            }
            w_off += sp.len;
        }
        CHECK(c_off == WEIGHT_PARAMS && w_off == TOTAL_PARAMS, "nano8m offsets");
    };

    // Single reset before all 74 tensors -> accumulated d_n_bad must stay 0 for honest weights.
    CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "nano8m reset");
    launch_all();
    CK(cudaDeviceSynchronize());
    CHECK(d_nbad.down()[0] == 0ull, "nano8m honest 74-tensor d_n_bad=%llu", d_nbad.down()[0]);

    // Verify all 57 weight tensors with single reset before tensor 0.
    CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "nano8m vreset");
    {
        size_t w_off = 0, c_off = 0;
        for (size_t t = 0; t < sched.size(); ++t) {
            const auto& sp = sched[t];
            if (!sp.is_gain) {
                CHECK(zkml_tv_recast_a11_verify_dev(d_w.p + w_off, d_codes.p + c_off,
                                                    d_mr14.p + w_off, d_scales.p + t, d_nbad.p,
                                                    d_or.p, (long long)sp.len, 1, 0) == 0,
                      "nano8m verify tensor t=%zu", t);
                c_off += sp.len;
            }
            w_off += sp.len;
        }
        CK(cudaDeviceSynchronize());
        CHECK(d_nbad.down()[0] == 0ull && d_or.down()[0] == 0u,
              "nano8m 74-tensor verify rejects=%llu or=%#x", d_nbad.down()[0], d_or.down()[0]);
    }

    // Download outputs and verify pinned 3-way parity SHA-256 digests!
    auto h_codes = d_codes.down();
    auto h_mr14 = d_mr14.down();
    Sha256 sh_c, sh_m;
    sh_c.update(h_codes.data(), h_codes.size());
    sh_m.update(reinterpret_cast<const uint8_t*>(h_mr14.data()), h_mr14.size() * sizeof(uint64_t));
    std::string codes_sha = sh_c.hex_digest();
    std::string mr14_sha = sh_m.hex_digest();
    CHECK(codes_sha == PIN_NANO8M_CODES_SHA256, "codes_sha256 pin mismatch got=%s",
          codes_sha.c_str());
    CHECK(mr14_sha == PIN_NANO8M_MR14_SHA256, "mr14_sha256 pin mismatch got=%s", mr14_sha.c_str());

    // Check all 4,352 gain cells against host exact gain reference.
    {
        size_t w_off = 0, g_chk = 0, g_mm = 0;
        for (const auto& sp : sched) {
            if (sp.is_gain) {
                for (size_t i = 0; i < sp.len; ++i) {
                    if (h_mr14[w_off + i] != host_gain_ref(h_all[w_off + i], 1)) ++g_mm;
                    ++g_chk;
                }
            }
            w_off += sp.len;
        }
        CHECK(g_chk == GAIN_PARAMS && g_mm == 0, "nano8m gains chk=%zu mm=%zu", g_chk, g_mm);
    }

    // P1-4 NEGATIVE CONTROL: Plant 1 NaN in tensor 0 (embedding[0]), run ALL 74 tensors
    // with one reset before tensor 0, and confirm tensor 73 does NOT overwrite d_n_bad!
    {
        const uint32_t orig0 = h_all[0];
        const uint32_t nan_word = 0x7FC00000u;
        CK(cudaMemcpy(d_w.p, &nan_word, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK(zkml_tv_recast_a11_reset_status_dev(d_nbad.p, d_or.p, 0) == 0, "p14 reset");
        launch_all();
        CK(cudaDeviceSynchronize());
        const unsigned long long got_bad = d_nbad.down()[0];
        CHECK(got_bad == 1ull,
              "P1-4 74-tensor accumulated d_n_bad MUST preserve tensor-0 NaN: got=%llu want=1",
              got_bad);
        // Restore honest tensor 0 weight before timing benchmark.
        CK(cudaMemcpy(d_w.p, &orig0, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    // Timed GPU benchmark (median of 50 iters after 10 warmup; 3 iters in --quick mode).
    const int n_warm = quick ? 1 : 10;
    const int n_iter = quick ? 3 : 50;
    for (int i = 0; i < n_warm; ++i) {
        (void)zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0);
        launch_all();
    }
    CK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    std::vector<float> times_74(n_iter), times_1(n_iter);

    for (int it = 0; it < n_iter; ++it) {
        CK(cudaEventRecord(ev0, 0));
        (void)zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0);
        launch_all();
        CK(cudaEventRecord(ev1, 0));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&times_74[it], ev0, ev1));
    }
    Dev<uint8_t> d_codes_full(TOTAL_PARAMS);
    for (int it = 0; it < n_iter; ++it) {
        CK(cudaEventRecord(ev0, 0));
        (void)zkml_tv_recast_a11_reset_status_dev(d_nbad.p, nullptr, 0);
        (void)zkml_tv_recast_a11_dev(d_w.p, d_codes_full.p, d_mr14.p, d_scales.p, d_nbad.p,
                                     (long long)TOTAL_PARAMS, 1, 0);
        CK(cudaEventRecord(ev1, 0));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&times_1[it], ev0, ev1));
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));

    std::sort(times_74.begin(), times_74.end());
    std::sort(times_1.begin(), times_1.end());
    float med_74 = times_74[n_iter / 2];
    float med_1 = times_1[n_iter / 2];

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("A11_NANO8M_GPU gpu=\"%s\" sm=%d.%d params=%zu weights=%zu gains=%zu "
           "recast_74tensor_ms=%.4f recast_flat_ms=%.4f codes_sha256=%s mr14_sha256=%s\n",
           prop.name, prop.major, prop.minor, TOTAL_PARAMS, WEIGHT_PARAMS, GAIN_PARAMS, med_74,
           med_1, codes_sha.c_str(), mr14_sha.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) quick = true;
    }

    run_tamper_and_boundary_suite();
    run_exhaustive_2_to_31_sweep(quick);
    run_llama_nano_8m_benchmark(quick);

    const bool pass = (g_bad == 0 && g_ok > 0);
    printf("TV_RECAST_A11_KAT %s mutant=%d checks_ok=%lld checks_bad=%lld\n",
           pass ? "PASS" : "FAIL", TV_RECAST_A11_MUTANT, g_ok, g_bad);
    return pass ? 0 : 1;
}

#endif  // TV_RECAST_A11_MAIN
