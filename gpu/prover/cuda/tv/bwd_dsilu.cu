// Training verification (Lane 3): constant-flow d-SiLU derivative table lookup
// witness on device (sm_90, DEC-62: branch 0, index 0 on secret data).
// Author: Deepak Buddha
//
// Computes, for each element i in 0..n:
//   idx = silu_index(gate[i], gate_frac, gate_shift) in 0..255
//   silu_prime[i] = deriv_table[idx]
// and in the fused entry point also:
//   grad_gate[i] = grad_silu[i] * silu_prime[i] (mod GL_P)
//
// Bit-exact device twin of zkml_reduction::resident::mlp::sound::silu_index
// composed with silu_prime_public_table::<Fp8>().
//
// DEC-62 compliance:
//   - Secret input: gate[i] (and grad_silu[i] in the fused entry).
//   - Public parameters: table[256], n, pow2_frac, pow2_cap, frac_ok, exp2, format.
//   - Zero secret-predicated branches (only bitwise mask selects on secret words).
//   - Zero secret predicates at all: every secret comparison is a borrow chain or bit
//     arithmetic (cf_lt / cf_nz below), so ptxas cannot fold a select into a guard.
//   - Zero __clzll / FLO on secret words (6-step unrolled select bit-length).
//   - Zero secret-indexed loads (full 256-entry shared-memory mask scan).
//   - Canonical Goldilocks output (< GL_P) via PTX borrow-chain arithmetic.
//   - Standalone-compilable (no external headers beyond CUDA runtime and cstdint).

#include <cuda_runtime.h>
#include <cstdint>

namespace tv_dsilu {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t GL_HALF = (GL_P - 1ULL) / 2ULL;
constexpr uint64_t GL_EPS = 0xFFFFFFFFULL;
constexpr unsigned TABLE_LEN = 256u;
constexpr unsigned MANTISSA_BITS = 62u;
constexpr int TPB = 256;

// Branchless bitmask select: c in {0, 1} -> c ? a : b.
static __device__ __forceinline__ uint64_t sel64(uint64_t c, uint64_t a, uint64_t b) {
    uint64_t m = 0ULL - c;
    return (a & m) | (b & ~m);
}

// Constant-flow unsigned (a < b) -> {0, 1} via the PTX borrow chain (no ISETP).
static __device__ __forceinline__ uint64_t cf_lt(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t brw;
    asm(
        "{\n\t"
        ".reg .u32 d0, d1;\n\t"
        "sub.cc.u32  d0, %1, %3;\n\t"
        "subc.cc.u32 d1, %2, %4;\n\t"
        "subc.u32    %0, 0, 0;\n\t"
        "}\n\t"
        : "=r"(brw)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
    return (uint64_t)(brw & 1u);
#else
    return (a < b) ? 1ULL : 0ULL;
#endif
}

// Constant-flow (x != 0) -> {0, 1} by bit arithmetic.
static __device__ __forceinline__ uint64_t cf_nz(uint64_t x) {
    uint32_t w = (uint32_t)(x | (x >> 32));
    return (uint64_t)((w | (0u - w)) >> 31);
}

static __device__ __forceinline__ uint64_t cf_eq(uint64_t a, uint64_t b) { return 1ULL ^ cf_nz(a ^ b); }
static __device__ __forceinline__ uint64_t cf_le(uint64_t a, uint64_t b) { return 1ULL ^ cf_lt(b, a); }
static __device__ __forceinline__ uint64_t cf_ge(uint64_t a, uint64_t b) { return 1ULL ^ cf_lt(a, b); }
static __device__ __forceinline__ uint64_t cf_gt(uint64_t a, uint64_t b) { return cf_lt(b, a); }

// Signed (a < b) for small ints: flip the sign bit, then compare unsigned.
static __device__ __forceinline__ uint64_t cf_slt(int64_t a, int64_t b) {
    return cf_lt((uint64_t)a ^ (1ULL << 63), (uint64_t)b ^ (1ULL << 63));
}

// Constant-flow canonical Goldilocks multiply (PTX carry chain, 0 ISETP, 0 branches).
// Precondition: a < GL_P, b < GL_P. Postcondition: result < GL_P.
static __device__ __forceinline__ uint64_t gl_mul_cf(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 lo0, lo1, hi0, hi1, brw, np0, np1;\n\t"
        "mul.lo.u32     lo0, %2, %4;\n\t"
        "mul.hi.u32     lo1, %2, %4;\n\t"
        "mad.lo.cc.u32  lo1, %2, %5, lo1;\n\t"
        "madc.hi.u32    hi0, %2, %5, 0;\n\t"
        "mad.lo.cc.u32  lo1, %3, %4, lo1;\n\t"
        "madc.hi.cc.u32 hi0, %3, %4, hi0;\n\t"
        "addc.u32       hi1, 0, 0;\n\t"
        "mad.lo.cc.u32  hi0, %3, %5, hi0;\n\t"
        "madc.hi.u32    hi1, %3, %5, hi1;\n\t"
        "sub.cc.u32     %0, lo0, hi1;\n\t"
        "subc.cc.u32    %1, lo1, 0;\n\t"
        "subc.u32       brw, 0, 0;\n\t"
        "sub.cc.u32     %0, %0, brw;\n\t"
        "subc.u32       %1, %1, 0;\n\t"
        "add.cc.u32     np0, hi0, 1;\n\t"
        "madc.lo.u32    np1, hi0, 0xffffffff, 0xffffffff;\n\t"
        "sub.cc.u32     %0, %0, np0;\n\t"
        "subc.cc.u32    %1, %1, np1;\n\t"
        "subc.u32       brw, 0, 0;\n\t"
        "sub.cc.u32     %0, %0, brw;\n\t"
        "subc.u32       %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
    return ((uint64_t)r1 << 32) | (uint64_t)r0;
#else
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t lo = (uint64_t)prod;
    uint64_t hi = (uint64_t)(prod >> 64);
    uint64_t hi_hi = hi >> 32;
    uint64_t hi_lo = hi & GL_EPS;
    uint64_t t0 = lo - hi_hi;
    t0 = sel64((uint64_t)(lo < hi_hi), t0 - GL_EPS, t0);
    uint64_t t1 = hi_lo * GL_EPS;
    uint64_t r = t0 + t1;
    r = sel64((uint64_t)(r < t0), r + GL_EPS, r);
    return sel64((uint64_t)(r >= GL_P), r - GL_P, r);
#endif
}

// Constant-flow floor(log2(x)) for x > 0: 6 fixed select steps, zero FLO/clz.
static __device__ __forceinline__ unsigned leading_pos_cf(uint64_t x) {
    unsigned r = 0u;
#pragma unroll
    for (int s = 32; s > 0; s >>= 1) {
        uint64_t hi = x >> s;
        uint64_t m = 0ULL - cf_nz(hi);
        r += (unsigned)((uint64_t)s & m);
        x = (hi & m) | (x & ~m);
    }
    return r;
}

// Constant-flow silu_index(v, gate_frac, gate_shift) -> rank in 0..255.
// Public params: pow2_frac, pow2_cap, frac_ok, exp2, ocp (0 = FP8 480, 1 = OCP448).
static __device__ __forceinline__ unsigned silu_index_cf(uint64_t v, uint64_t pow2_frac, uint64_t pow2_cap,
                                                         int frac_ok, int exp2, int ocp) {
    // PIN_DSILU_SCALE: scale by 2^gate_frac and extract centred sign and magnitude.
    uint64_t scaled = gl_mul_cf(v, pow2_frac);
    uint64_t nonneg = cf_le(scaled, GL_HALF);
    uint64_t mag = sel64(nonneg, scaled, GL_P - scaled);
    uint64_t sign_bit = nonneg ^ 1ULL;

    // Exact dyadic budget guard: frac_ok && mag < 2^62.
    uint64_t in_budget = (uint64_t)(frac_ok != 0) & (1ULL ^ cf_nz(mag >> MANTISSA_BITS));

    // Zero check: mag == 0 collapses to +ZERO (rank 128).
    uint64_t is_zero = 1ULL ^ cf_nz(mag);
    uint64_t mag_nz = sel64(is_zero, 1ULL, mag);

    unsigned l = leading_pos_cf(mag_nz);
    int top = (int)l + exp2;
    const int64_t top64 = (int64_t)top;

    // FP8 E4M3 geometry (bias 7, mant_bits 3, max_exp 15, sat_k 5, sat_l 3 -> top_sat 8).
    const unsigned max_mant = ocp ? 6u : 7u;
    const uint64_t sat_mant = ocp ? 14ULL : 15ULL;

    // Saturation test: |value| >= sat_mant * 2^5 (top_sat == 8).
    uint64_t l_le3 = cf_lt((uint64_t)l, 4ULL);
    uint64_t l_gt3 = l_le3 ^ 1ULL;
    unsigned sh_a = (unsigned)sel64(l_le3, (uint64_t)(3u - l), 0ULL);
    unsigned sh_b = (unsigned)sel64(l_gt3, (uint64_t)(l - 3u), 0ULL);
    uint64_t cmp_a = mag_nz << sh_a;
    uint64_t cmp_b = sat_mant << sh_b;
    // PIN_DSILU_SAT: saturation comparison against FP8 max representable.
    uint64_t is_sat = cf_slt(8, top64) | (cf_eq((uint64_t)top64, 8ULL) & cf_ge(cmp_a, cmp_b));

    // Subnormal range (top <= -7): se = exp2 + mant_bits + bias - 1 = exp2 + 9 (public).
    int se = exp2 + 9;
    uint64_t sub_m = 0ULL;
    if (se >= 0) {
        unsigned sh_l = (se <= 63) ? (unsigned)se : 0u;
        sub_m = mag_nz << sh_l;
    } else {
        unsigned sh = (unsigned)(-se);
        if (sh <= 63u) {
            uint64_t q = mag_nz >> sh;
            uint64_t rem = mag_nz & ((1ULL << sh) - 1ULL);
            uint64_t half_r = 1ULL << (sh - 1u);
            uint64_t inc = ocp ? (cf_gt(rem, half_r) | (cf_eq(rem, half_r) & (q & 1ULL)))
                               : cf_ge(rem, half_r);
            sub_m = q + inc;
        } else if (sh == 64u) {
            uint64_t half64 = 1ULL << 63;
            sub_m = ocp ? cf_gt(mag_nz, half64) : cf_ge(mag_nz, half64);
        } else {
            sub_m = 0ULL;
        }
    }
    uint64_t sub_carry = cf_ge(sub_m, 8ULL);
    uint64_t sub_e = sub_carry;
    uint64_t sub_mant = sel64(sub_carry, 0ULL, sub_m);

    // Normal range: mantissa = round(((mag_nz - 2^l) << 3) / 2^l).
    uint64_t mag_frac = mag_nz ^ (1ULL << l);
    unsigned sh_nl = (unsigned)sel64(l_gt3, 0ULL, (uint64_t)(3u - l));
    unsigned sh_nr = (unsigned)sel64(l_gt3, (uint64_t)(l - 3u), 1ULL);
    uint64_t q_small = mag_frac << sh_nl;
    uint64_t q_big = mag_frac >> sh_nr;
    uint64_t rem_n = mag_frac & ((1ULL << sh_nr) - 1ULL);
    uint64_t half_n = 1ULL << (sh_nr - 1u);
    uint64_t inc_n = ocp ? (cf_gt(rem_n, half_n) | (cf_eq(rem_n, half_n) & (q_big & 1ULL)))
                         : cf_ge(rem_n, half_n);
    // PIN_DSILU_ROUND: normal-range mantissa rounding.
    uint64_t norm_m = sel64(l_gt3, q_big + inc_n, q_small);
    uint64_t norm_carry = cf_ge(norm_m, 8ULL);
    int ef_carry = (top + 7) + (int)norm_carry;
    uint64_t norm_ovf = cf_slt(15, (int64_t)ef_carry);
    uint64_t norm_e = sel64(norm_ovf, 15ULL, (uint64_t)(ef_carry & 0xFF));
    uint64_t norm_mant_no_ovf = sel64(norm_carry, 0ULL, norm_m);
    uint64_t norm_mant = sel64(norm_ovf, (uint64_t)max_mant, norm_mant_no_ovf);

    // Select among normal, subnormal, saturated.
    uint64_t is_sub = cf_slt(top64, -6);  // top <= -7
    uint64_t e_sel = sel64(is_sub, sub_e, norm_e);
    uint64_t m_sel = sel64(is_sub, sub_mant, norm_mant);
    e_sel = sel64(is_sat, 15ULL, e_sel);
    m_sel = sel64(is_sat, (uint64_t)max_mant, m_sel);

    // Order-preserving FP8 rank: negatives 127 - code, nonnegatives 128 + code.
    uint64_t code = (e_sel << 3) | m_sel;
    // PIN_DSILU_RANK: FP8 sign-magnitude rank mapping.
    uint64_t rank_signed = sel64(sign_bit, 127ULL - code, 128ULL + code);
    uint64_t rank_in = sel64(is_zero, 128ULL, rank_signed);

    // Out-of-budget fallback: sign off v * 2^min(gate_frac, 62).
    uint64_t s2 = gl_mul_cf(v, pow2_cap);
    uint64_t rank_oob = sel64(cf_le(s2, GL_HALF), (uint64_t)(TABLE_LEN - 1u), 0ULL);

    return (unsigned)sel64(in_budget, rank_in, rank_oob);
}

// Constant-flow d-SiLU table gather (optionally fused with grad_gate = grad_silu * silu_prime).
static __global__ void bwd_dsilu_cf_kernel(const uint64_t* __restrict__ gate,
                                           const uint64_t* __restrict__ grad_silu,
                                           const uint64_t* __restrict__ table,
                                           uint64_t* __restrict__ silu_prime_out,
                                           uint64_t* __restrict__ grad_gate_out,
                                           size_t n, uint64_t pow2_frac, uint64_t pow2_cap,
                                           int frac_ok, int exp2, int ocp) {
    __shared__ uint64_t s_tab[TABLE_LEN];
    // Public load of all 256 table entries before any thread exits on i >= n.
    s_tab[threadIdx.x] = table[threadIdx.x];
    __syncthreads();

    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;

    unsigned idx = silu_index_cf(gate[i], pow2_frac, pow2_cap, frac_ok, exp2, ocp);

    // DEC-62 index-0 constant-flow scan over all 256 shared-memory entries.
    uint64_t sp = 0ULL;
#pragma unroll 8
    for (unsigned k = 0u; k < TABLE_LEN; ++k) {
        const uint32_t d = k ^ idx;
        uint64_t mask = 0ULL - (uint64_t)(1u ^ ((d | (0u - d)) >> 31));
        sp |= (s_tab[k] & mask);  // PIN_DSILU_SCAN
    }
    silu_prime_out[i] = sp;

    // Public branch on whether fused grad_gate output was requested.
    if (grad_silu != nullptr && grad_gate_out != nullptr) {
        grad_gate_out[i] = gl_mul_cf(grad_silu[i], sp);  // PIN_DSILU_FUSED_MUL
    }
}

static inline int parse_ocp(int format, int* ocp_out) {
    if (format == 0) {
        *ocp_out = 0;
        return 0;
    }
    if (format == 3) {
        *ocp_out = 1;
        return 0;
    }
    return -2;
}

}  // namespace tv_dsilu

// Enqueue-only device entry: writes d_silu_prime (n canonical u64) on stream s.
// format: 0 = FP8 (480 grid), 3 = FP8 OCP448. Returns 0 on success, nonzero error otherwise.
extern "C" int zkml_tv_bwd_dsilu_dev(const uint64_t* d_gate, const uint64_t* d_table_out,
                                     uint64_t* d_silu_prime, size_t table_len, size_t n,
                                     uint64_t pow2_frac, uint64_t pow2_cap, int frac_ok,
                                     int exp2, int format, cudaStream_t s) {
    (void)cudaGetLastError();
    if (d_gate == nullptr || d_table_out == nullptr || d_silu_prime == nullptr) return -1;
    if (n == 0 || table_len != tv_dsilu::TABLE_LEN) return -2;
    int ocp = 0;
    if (tv_dsilu::parse_ocp(format, &ocp) != 0) return -2;
    size_t grid = (n + tv_dsilu::TPB - 1) / tv_dsilu::TPB;
    if (grid > 2147483647ULL) return -3;
    tv_dsilu::bwd_dsilu_cf_kernel<<<(unsigned)grid, tv_dsilu::TPB, 0, s>>>(
        d_gate, nullptr, d_table_out, d_silu_prime, nullptr, n, pow2_frac, pow2_cap, frac_ok, exp2, ocp);
    return (int)cudaGetLastError();
}

// Allocating device entry (syncs): allocates fresh d_silu_prime of n u64, returns nullptr on error.
extern "C" uint64_t* zkml_tv_bwd_dsilu_alloc(const uint64_t* d_gate, const uint64_t* d_table_out,
                                             size_t table_len, size_t n, uint64_t pow2_frac,
                                             uint64_t pow2_cap, int frac_ok, int exp2, int format,
                                             int* rc) {
    if (rc) *rc = 0;
    if (d_gate == nullptr || d_table_out == nullptr || n == 0 || table_len != tv_dsilu::TABLE_LEN) {
        if (rc) *rc = -2;
        return nullptr;
    }
    int ocp = 0;
    if (tv_dsilu::parse_ocp(format, &ocp) != 0) {
        if (rc) *rc = -2;
        return nullptr;
    }
    uint64_t* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_out, n * sizeof(uint64_t));
    if (e != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int lrc = zkml_tv_bwd_dsilu_dev(d_gate, d_table_out, d_out, table_len, n, pow2_frac, pow2_cap,
                                    frac_ok, exp2, format, nullptr);
    if (lrc != 0) {
        cudaFree(d_out);
        if (rc) *rc = lrc;
        return nullptr;
    }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out;
}

// Fused allocating device entry: computes both silu_prime and grad_gate = grad_silu * silu_prime.
extern "C" int zkml_tv_bwd_dsilu_fused_alloc(const uint64_t* d_gate, const uint64_t* d_grad_silu,
                                             const uint64_t* d_table_out, size_t table_len, size_t n,
                                             uint64_t pow2_frac, uint64_t pow2_cap, int frac_ok,
                                             int exp2, int format, uint64_t** out_silu_prime,
                                             uint64_t** out_grad_gate) {
    if (out_silu_prime) *out_silu_prime = nullptr;
    if (out_grad_gate) *out_grad_gate = nullptr;
    if (d_gate == nullptr || d_grad_silu == nullptr || d_table_out == nullptr ||
        out_silu_prime == nullptr || out_grad_gate == nullptr) {
        return -1;
    }
    if (n == 0 || table_len != tv_dsilu::TABLE_LEN) return -2;
    int ocp = 0;
    if (tv_dsilu::parse_ocp(format, &ocp) != 0) return -2;
    size_t grid = (n + tv_dsilu::TPB - 1) / tv_dsilu::TPB;
    if (grid > 2147483647ULL) return -3;

    uint64_t* d_sp = nullptr;
    uint64_t* d_gg = nullptr;
    cudaError_t e = cudaMalloc(&d_sp, n * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    e = cudaMalloc(&d_gg, n * sizeof(uint64_t));
    if (e != cudaSuccess) {
        cudaFree(d_sp);
        return (int)e;
    }
    (void)cudaGetLastError();
    tv_dsilu::bwd_dsilu_cf_kernel<<<(unsigned)grid, tv_dsilu::TPB>>>(
        d_gate, d_grad_silu, d_table_out, d_sp, d_gg, n, pow2_frac, pow2_cap, frac_ok, exp2, ocp);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        cudaFree(d_sp);
        cudaFree(d_gg);
        return (int)e;
    }
    *out_silu_prime = d_sp;
    *out_grad_gate = d_gg;
    return 0;
}
