// A8 cast twin: the 62-bit centred decode at 2^wide_frac, the quantize core of
// `dyadic::quantize_fields`, the packed bits and the re-embed, all constant
// flow in the secret value (R-SC1): mask selects, a mask clz, no table read.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

struct A8QParams {
    int bias;
    unsigned mant_bits;
    unsigned exp_bits;
    unsigned max_exp;
    unsigned max_mant_field;
    unsigned long long sat_mant;
    int sat_k;
    int has_subnormals;
    int has_ftz;
    int ftz_exp;
    int ties_even;
};

// All-ones when c, else 0.
static __device__ __forceinline__ uint64_t a8_msk(bool c) { return (uint64_t)0 - (uint64_t)c; }

// Leading zeros of x (x != 0) by 6 mask steps: no FLO on a secret.
static __device__ __forceinline__ uint32_t a8_clz64(uint64_t x) {
    uint32_t n = 0;
#pragma unroll
    for (uint32_t s = 32; s >= 1; s >>= 1) {
        const uint32_t z = (uint32_t)a8_msk((x >> (64 - s)) == 0);
        n += z & s;
        x <<= (s & z);
    }
    return n;
}

// Round up of (q, rem) against half = 2^(sh-1): ties to even or away.
static __device__ __forceinline__ uint64_t a8_up(uint64_t q, uint64_t rem, uint64_t half, int ties_even) {
    const bool gt = rem > half, eq = rem == half;
    return ties_even ? (uint64_t)(gt | (eq & ((q & 1) != 0))) : (uint64_t)(gt | eq);
}

// 2^k mod p for k in [-133, 121]: 2^96 = -1 and 2^64 = 2^32 - 1 (mod p).
static __device__ __forceinline__ uint64_t a8_pow2(int k) {
    uint32_t j = (uint32_t)(k + 192);
    j -= 192u & (uint32_t)a8_msk(j >= 192);
    const uint32_t neg = (uint32_t)a8_msk(j >= 96);
    const uint32_t j2 = j - (96u & neg);
    const uint64_t v1 = 1ULL << (j2 & 63);
    const uint64_t lo = a8_msk(j2 < 64);
    const uint64_t r = (lo & v1) | (~lo & (v1 * 0xFFFFFFFFULL));
    const uint64_t ng = (uint64_t)neg | ((uint64_t)neg << 32);
    return (ng & (GL_P - r)) | (~ng & r);
}

// Field image of packed code b (the pin's `from_bits` then `to_field`).
static __device__ __forceinline__ uint64_t a8_embed(unsigned b, const A8QParams& p) {
    const unsigned mb = p.mant_bits;
    const unsigned e = (b >> mb) & ((1u << p.exp_bits) - 1);
    const unsigned m = b & ((1u << mb) - 1);
    const unsigned en = (unsigned)a8_msk(e != 0);
    const uint64_t M = (uint64_t)(m | ((1u << mb) & en));
    const int k = (int)((e & en) | (1u & ~en)) - p.bias - (int)mb;
    const uint64_t v = gl_mul(M, a8_pow2(k));
    const uint64_t ng = a8_msk((((b >> (p.exp_bits + mb)) & 1u) != 0) & (v != 0));
    return (ng & (GL_P - v)) | (~ng & v);
}

// Threshold t with (mag * 2^exp2 >= sat_mant * 2^sat_k) iff mag >= t; the
// first is public, so t is too. t = ~0 when no 62-bit mag reaches it.
static __device__ __forceinline__ uint64_t a8_sat_thr(int exp2, const A8QParams& p) {
    const int d = exp2 - p.sat_k;
    if (d >= 0) return d >= 9 ? 1ULL : (p.sat_mant + (1ULL << d) - 1) >> d;
    if (-d >= 64) return ~0ULL;
    const unsigned __int128 t = (unsigned __int128)p.sat_mant << (unsigned)(-d);
    return t >= ((unsigned __int128)1 << 62) ? ~0ULL : (uint64_t)t;
}

// Packed code of (sign, mag) at 2^exp2, mag < 2^62 (0 on a refused mag).
static __device__ __forceinline__ unsigned a8_code(uint64_t mag, uint64_t sign, int exp2, const A8QParams& p) {
    const unsigned mb = p.mant_bits;
    const uint32_t lz = a8_clz64(mag | 1);
    const int l = 63 - (int)lz;
    const int top = l + exp2;
    const uint64_t nz = a8_msk(mag != 0);
    uint64_t zero = ~nz;
    if (p.has_ftz) zero |= a8_msk(top <= p.ftz_exp - 1);
    const uint64_t sat0 = a8_msk(mag >= a8_sat_thr(exp2, p));
    // normal arm: fraction left aligned in 64 bits
    const uint64_t fn = (mag << lz) << 1;
    const uint64_t mt = fn >> (64 - mb);
    const uint64_t rem = fn & ((1ULL << (64 - mb)) - 1);
    const uint64_t mn = mt + a8_up(mt, rem, 1ULL << (63 - mb), p.ties_even);
    const uint64_t carry = a8_msk(mn >> mb != 0);
    const int ef = top + p.bias + (int)(carry & 1);
    const uint64_t sat1 = carry & a8_msk(ef > (int)p.max_exp);
    uint64_t en = (uint64_t)(unsigned)ef;
    uint64_t mf = mn & ~carry;
    // subnormal arm
    if (p.has_subnormals) {
        const int se = exp2 + (int)mb + p.bias - 1;
        uint64_t ms;
        if (se >= 0) {
            ms = se < 64 ? mag << se : 0;
        } else {
            const unsigned sh = (unsigned)(-se);
            const uint64_t q = sh < 63 ? mag >> sh : 0;
            const uint64_t r = sh < 63 ? mag & ((1ULL << sh) - 1) : mag;
            const uint64_t h = sh < 63 ? 1ULL << (sh - 1) : 1ULL << 62;
            ms = q + a8_up(q, r, h, p.ties_even);
        }
        const uint64_t c1 = a8_msk(ms >> mb != 0);
        const uint64_t sb = a8_msk(top <= -p.bias);
        const uint64_t es = c1 & 1, mss = ms & ~c1 & ((1ULL << mb) - 1);
        en = (sb & es) | (~sb & en);
        mf = (sb & mss) | (~sb & mf);
    }
    const uint64_t sat = sat0 | sat1;
    en = (sat & p.max_exp) | (~sat & en);
    mf = (sat & p.max_mant_field) | (~sat & mf);
    const uint64_t pack = (en << mb) | mf;
    const uint64_t sg = sign << (p.exp_bits + mb);
    return (unsigned)(~zero & (pack | sg));
}

// bits: nbytes (1 or 2, little endian) per element; bad: lowest bad index.
// Every thread runs the same instruction stream whatever the value; the 62-bit
// refusal is a per-warp min of an index selected by mask.
static __global__ void a8_cast_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, int exp2,
                                      A8QParams p, const uint64_t* __restrict__ table, uint8_t* __restrict__ bits,
                                      unsigned nbytes, uint64_t* __restrict__ out,
                                      unsigned long long* __restrict__ bad) {
    (void)table;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool in = i < n;
    const uint64_t t = gl_mul(v[in ? i : n - 1], p2);
    const uint64_t sg = a8_msk(t > (GL_P - 1) / 2);
    const uint64_t mag = (sg & (GL_P - t)) | (~sg & t);
    const uint64_t big = a8_msk(mag >= (1ULL << 62));
    const unsigned b = a8_code(mag & ~big, sg & 1, exp2, p);
    if (in) {
        bits[i * nbytes] = (uint8_t)b;
        if (nbytes == 2) bits[i * nbytes + 1] = (uint8_t)(b >> 8);
        out[i] = a8_embed(b, p);
    }
    const uint64_t sel = big & a8_msk(in);
    uint64_t w = (sel & (uint64_t)i) | ~sel;
    for (unsigned d = 16; d >= 1; d >>= 1) {
        const uint64_t o = ((uint64_t)__shfl_xor_sync(0xFFFFFFFFu, (uint32_t)(w >> 32), d) << 32) |
                           __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)w, d);
        w = min(w, o);
    }
    if ((threadIdx.x & 31) == 0) atomicMin(bad, (unsigned long long)w);
}

// fmt 0 FP8, 1 BF16, 2 FP8 OCP448. *out: new cudaMalloc of n u64 or null.
extern "C" int zkml_1to1_a8_cast(const uint64_t* v, long long n, uint64_t p2, int exp2, int fmt,
                                 const uint64_t* table, uint8_t* bits, unsigned long long* bad, uint64_t** out,
                                 cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    A8QParams p;
    unsigned nbytes;
    if (fmt == 0) {
        p = {7, 3, 4, 15, 7, 15ULL, 5, 1, 0, 0, 0};
        nbytes = 1;
    } else if (fmt == 1) {
        p = {127, 7, 8, 254, 127, 255ULL, 120, 0, 1, -14, 0};
        nbytes = 2;
    } else if (fmt == 2) {
        p = {7, 3, 4, 15, 6, 14ULL, 5, 1, 0, 0, 1};
        nbytes = 1;
    } else {
        return -22;
    }
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)n * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    a8_cast_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, exp2, p, table, bits, nbytes, y, bad);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}

// Enqueue-only cast (fwdm module): caller-owned `bits` and `out`, no allocation, no
// sync. bad: u64 scratch, lowest bad index (caller sets it to u64::MAX).
extern "C" int zkml_1to1_fwdm_cast(const uint64_t* v, long long n, uint64_t p2, int exp2, int fmt, uint8_t* bits,
                                   uint64_t* out, unsigned long long* bad, cudaStream_t st) {
    (void)cudaGetLastError();
    A8QParams p;
    unsigned nbytes;
    if (fmt == 0) {
        p = {7, 3, 4, 15, 7, 15ULL, 5, 1, 0, 0, 0};
        nbytes = 1;
    } else if (fmt == 1) {
        p = {127, 7, 8, 254, 127, 255ULL, 120, 0, 1, -14, 0};
        nbytes = 2;
    } else if (fmt == 2) {
        p = {7, 3, 4, 15, 6, 14ULL, 5, 1, 0, 0, 1};
        nbytes = 1;
    } else {
        return -22;
    }
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    a8_cast_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, exp2, p, nullptr, bits, nbytes, out, bad);
    return (int)cudaGetLastError();
}
