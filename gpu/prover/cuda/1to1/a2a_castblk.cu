// A2a: the per-block fp8 operand cast of
// `GpuPipeline::cast_resident_blocked`. Per element: the 62-bit centred decode
// at 2^wide_frac, the fp8 quantize core of `dyadic::quantize_fields` at the
// block's exponent (a copy of `cuda/cast_quantize.cu:28-147`), the code byte,
// then the re-embed `table[code] * bfac[block]` (`blocked_operand_field`).
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

typedef unsigned __int128 u128;

// Fp8 geometry of `Fp8::quantize_dyadic` (zkml-reduction/src/fp8.rs).
#define CB_BIAS 7
#define CB_MANT_BITS 3u
#define CB_MAX_EXP 15u
#define CB_MAX_MANT 7u
#define CB_SAT_MANT 15ULL
#define CB_SAT_K 5
// The OCP448 grid (statement v3): max 448 = 14 x 2^5, ties to even.
#define CB_OCP_MAX_MANT 6u
#define CB_OCP_SAT_MANT 14ULL

static __device__ __forceinline__ int cb_leading_pos(unsigned long long mag) {
    return 63 - __clzll((long long)mag);
}

static __device__ __forceinline__ u128 cb_round_shr(u128 num, unsigned sh) {
    if (sh == 0) return num;
    if (sh <= 127) return (num >> sh) + ((num >> (sh - 1)) & 1);
    if (sh == 128) return (num >> 127) & 1;
    return 0;
}

// Round-half-even (dyadic::round_shr_even), as in cuda/cast_quantize.cu.
static __device__ __forceinline__ u128 cb_round_shr_even(u128 num, unsigned sh) {
    if (sh == 0) return num;
    if (sh > 128) return 0;
    u128 q = sh == 128 ? (u128)0 : num >> sh;
    u128 rem = sh == 128 ? num : num & (((u128)1 << sh) - 1);
    u128 half = (u128)1 << (sh - 1);
    return (rem > half || (rem == half && (q & 1) == 1)) ? q + 1 : q;
}

static __device__ __forceinline__ u128 cb_round(u128 num, unsigned sh, bool ocp) {
    return ocp ? cb_round_shr_even(num, sh) : cb_round_shr(num, sh);
}

static __device__ __forceinline__ int cb_cmp_mag(unsigned long long ma, int ea, unsigned long long mb, int eb) {
    int ta = cb_leading_pos(ma) + ea, tb = cb_leading_pos(mb) + eb;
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
static __device__ __forceinline__ bool cb_quantize(unsigned long long mag, int exp2, bool ocp, unsigned& eo,
                                                   unsigned& mo) {
    if (mag == 0) return true;
    const unsigned max_mant = ocp ? CB_OCP_MAX_MANT : CB_MAX_MANT;
    const unsigned long long sat_mant = ocp ? CB_OCP_SAT_MANT : CB_SAT_MANT;
    int l = cb_leading_pos(mag);
    int top = l + exp2;
    if (cb_cmp_mag(mag, exp2, sat_mant, CB_SAT_K) >= 0) {
        eo = CB_MAX_EXP;
        mo = max_mant;
        return false;
    }
    if (top <= -CB_BIAS) {
        int se = exp2 + (int)CB_MANT_BITS + CB_BIAS - 1;
        u128 m = se >= 0 ? (u128)mag << (unsigned)se : cb_round((u128)mag, (unsigned)(-se), ocp);
        if (m >= ((u128)1 << CB_MANT_BITS)) {
            eo = 1;
            mo = 0;
        } else {
            eo = 0;
            mo = (unsigned)m;
        }
        return false;
    }
    int ef = top + CB_BIAS;
    u128 num = ((u128)(mag - (1ULL << l))) << CB_MANT_BITS;
    u128 m = cb_round(num, (unsigned)l, ocp);
    if (m >= ((u128)1 << CB_MANT_BITS)) {
        ef += 1;
        if (ef > (int)CB_MAX_EXP) {
            eo = CB_MAX_EXP;
            mo = max_mant;
            return false;
        }
        m = 0;
    }
    eo = (unsigned)ef;
    mo = (unsigned)m;
    return false;
}

// bexp[b] = -fracs[b]; bfac[b] = 2^-(tensor_frac - fracs[b]); bad: lowest bad index.
static __global__ void a2a_cb_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                     const int* __restrict__ bexp, const uint64_t* __restrict__ bfac,
                                     const uint64_t* __restrict__ table, uint8_t* __restrict__ codes,
                                     uint64_t* __restrict__ out, unsigned long long* __restrict__ bad, bool ocp) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long b = i / block;
    uint64_t t = gl_mul(v[i], p2);
    bool sign = t > (GL_P - 1) / 2;
    uint64_t mag = sign ? GL_P - t : t;
    unsigned c = 0;
    if (mag >= (1ULL << 62)) {
        atomicMin(bad, (unsigned long long)i);
    } else {
        unsigned e = 0, m = 0;
        if (!cb_quantize(mag, bexp[b], ocp, e, m)) {
            c = ((sign ? 1u : 0u) << 7) | (e << CB_MANT_BITS) | m;
        }
    }
    codes[i] = (uint8_t)c;
    out[i] = gl_mul(table[c], bfac[b]);
}

// fp8_grid 1 = OCP448. *out: new cudaMalloc of n u64 (caller owns) or null.
extern "C" int zkml_1to1_a2a_cast_blocked(const uint64_t* v, long long n, uint64_t p2, long long block,
                                          const int* bexp, const uint64_t* bfac, const uint64_t* table,
                                          uint8_t* codes, unsigned long long* bad, uint64_t** out, int fp8_grid,
                                          cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (n <= 0 || block <= 0) return -20;
    if (fp8_grid != 0 && fp8_grid != 1) return -22;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)n * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    a2a_cb_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, block, bexp, bfac, table, codes, y, bad,
                                                   fp8_grid == 1);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}
