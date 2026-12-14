// A8 wide-exp twin: per row the centred decode at 2^frac, the
// i128 row max, delta = max - m, then the u128 digit chain of
// `exp_fixed_from_delta` (`cuda/wide_exp.cu:40-46`). One block per row.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"

typedef unsigned __int128 u128;
typedef __int128 i128;

#define A8_WEXP_THREADS 256

static __device__ __forceinline__ i128 a8_centred(uint64_t v) {
    return v <= (GL_P - 1) / 2 ? (i128)v : (i128)v - (i128)GL_P;
}

static __global__ void a8_wexp_kernel(const uint64_t* __restrict__ sc, long long cols, uint64_t p2, unsigned cap,
                                      const uint64_t* __restrict__ tab, unsigned db, unsigned nd, unsigned shift,
                                      uint64_t* __restrict__ out, unsigned* __restrict__ err) {
    __shared__ i128 red[A8_WEXP_THREADS];
    const uint64_t* row = sc + (long long)blockIdx.x * cols;
    uint64_t* o = out + (long long)blockIdx.x * cols;
    i128 m = (i128)((u128)1 << 127);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        i128 v = a8_centred(gl_mul(row[c], p2));
        if (v > m) m = v;
    }
    red[threadIdx.x] = m;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h && red[threadIdx.x + h] > red[threadIdx.x]) red[threadIdx.x] = red[threadIdx.x + h];
        __syncthreads();
    }
    const i128 mx = red[0];
    const uint64_t mask = (1ULL << db) - 1;
    const unsigned long long w = 1ULL << db;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        uint64_t delta = (uint64_t)(u128)(mx - a8_centred(gl_mul(row[c], p2)));
        if (cap < 64 && (delta >> cap) != 0) atomicOr(err, 1u);
        u128 acc = (u128)1 << shift;
        for (unsigned j = 0; j < nd; ++j) {
            unsigned sh = j * db;
            uint64_t d = sh >= 64 ? 0 : (delta >> sh) & mask;
            acc = (acc * (u128)tab[(unsigned long long)j * w + d]) >> shift;
        }
        uint64_t v = (uint64_t)acc;
        o[c] = v >= GL_P ? v - GL_P : v;
    }
}

// tab: nd x 2^db u64. *out: a new cudaMalloc of rows*cols u64; null on error.
extern "C" int zkml_1to1_a8_wexp(const uint64_t* sc, long long rows, long long cols, uint64_t p2, unsigned cap,
                                 const uint64_t* tab, unsigned db, unsigned nd, unsigned shift, unsigned* err,
                                 uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (rows <= 0 || cols <= 0 || rows > 2147483647LL) return -20;
    if (db == 0 || db > 63 || shift > 127) return -22;
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)(rows * cols) * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    a8_wexp_kernel<<<(unsigned)rows, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, nd, shift, y, err);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}

// Constant-flow wide exp (R-SC5): public loop bounds, masks on secret data.
#define A8_WEXP_CF_TAB 2048
#define A8_WEXP_CF_ND 16
#define A8_WEXP_CF_G 16
#define A8_WEXP_CF_SROW 4096
#define A8_WEXP_CF_BCACHE 4

struct A8WexpCfLens {
    unsigned n[A8_WEXP_CF_ND];
};

// Exact canonical Goldilocks multiply on FMA carry chain + zero-ISETP reduce.
static __device__ __forceinline__ uint64_t a8_gl_mul_cf(uint64_t a, uint64_t b) {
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
    return ((uint64_t)r1 << 32) | r0;
#else
    return gl_mul(a, b);
#endif
}

// Centred decode into signed int64_t (exact: |centred| <= 2^63 - 2^31 < 2^63).
static __device__ __forceinline__ int64_t a8_centred_cf64(uint64_t v) {
    const uint64_t half = (GL_P - 1) / 2;
    const uint64_t neg = (uint64_t)0 - ((half - v) >> 63);
    return (int64_t)(v + (0xFFFFFFFFULL & neg));
}

// Constant-flow signed 64-bit max via select (DEC-62 compliant, zero wrap).
static __device__ __forceinline__ int64_t a8_max_cf64(int64_t a, int64_t b) {
    return a < b ? b : a;
}

// One entry by a mask scan of the public prefix: e |= t[k] & (k == d).
static __device__ __forceinline__ uint64_t a8_sel_scan(const uint32_t* t, unsigned len, uint64_t d) {
    uint64_t e = 0;
    for (unsigned k = 0; k < len; ++k) {
        const uint64_t x = (uint64_t)k ^ d;
        const uint64_t ne = (uint64_t)0 - ((x | ((uint64_t)0 - x)) >> 63);
        e |= (uint64_t)t[k] & ~ne;
    }
    return e;
}

// Grouped scan: public loop over groups of 16, mask from d >> 4, lane by mask.
static __device__ __forceinline__ uint64_t a8_sel_grouped(const uint32_t* t, unsigned len, uint64_t d) {
    const unsigned dg = (unsigned)(d >> 4);
    const unsigned dl = (unsigned)d & 15u;
    constexpr int G = A8_WEXP_CF_G;
    uint32_t acc[G];
#pragma unroll
    for (int l = 0; l < G; ++l) acc[l] = 0;
    const unsigned ng = (len + G - 1) / G;
    for (unsigned g = 0; g < ng; ++g) {
        const unsigned x = dg ^ g;
        const uint32_t m = ~(uint32_t)((int)(x | (0u - x)) >> 31);
        uint4 v[G / 4];
        const uint4* tp = reinterpret_cast<const uint4*>(t + (size_t)g * G);
#pragma unroll
        for (int q = 0; q < G / 4; ++q) v[q] = tp[q];
        uint32_t w[G];
        __builtin_memcpy(w, v, sizeof(w));
#pragma unroll
        for (int l = 0; l < G; ++l) acc[l] |= w[l] & m;
    }
#pragma unroll
    for (int b = 3; b >= 0; --b) {
        const uint32_t mk = (uint32_t)0 - ((dl >> b) & 1u);
#pragma unroll
        for (int l = 0; l < (1 << b); ++l) acc[l] ^= (acc[l] ^ acc[l + (1 << b)]) & mk;
    }
    return (uint64_t)acc[0];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Load public table t_sm[0..len-1] (len <= 256) into IMMA B fragments (4 x uint2).
// Cols 0..3 hold bytes 0..3 of t[0..127]; cols 4..7 hold bytes 0..3 of t[128..255].
static __device__ __forceinline__ void a8_imma_load_b(const uint32_t* t_sm, unsigned len, uint2 B[4]) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned gid = lane >> 2;
    const unsigned tid4 = lane & 3u;
    const unsigned half = gid >> 2;
    const unsigned bsh = (gid & 3u) << 3;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const unsigned base0 = (half << 7) + (s << 5) + (tid4 << 2);
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (unsigned q = 0; q < 4u; ++q) {
            const unsigned i0 = base0 + q;
            const unsigned i1 = base0 + 16u + q;
            const uint32_t v0 = (i0 < len) ? ((t_sm[i0] >> bsh) & 0xFFu) : 0u;
            const uint32_t v1 = (i1 < len) ? ((t_sm[i1] >> bsh) & 0xFFu) : 0u;
            w0 |= v0 << (q << 3);
            w1 |= v1 << (q << 3);
        }
        B[s] = make_uint2(w0, w1);
    }
}

// Constant-flow 256-entry LUT via INT8 Tensor Core m16n8k32.u8.u8.s32.
// Takes pre-shuffled half-warp digits (d_h0_r0, d_h0_r1, d_h1_r0, d_h1_r1) and
// lane's own d; uses only 6 warp shuffles total (all public lane indices).
static __device__ __forceinline__ uint32_t a8_imma_lut256_pre(
    const uint2 B[4], uint32_t d_h0_r0, uint32_t d_h0_r1,
    uint32_t d_h1_r0, uint32_t d_h1_r1, uint32_t d_mine) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned tid4 = lane & 3u;
    const unsigned src_lo = ((lane & 7u) << 2) | ((lane >> 3) & 1u);
    const unsigned src_hi = src_lo | 2u;
    const bool odd_t4 = (lane & 1u) != 0u;
    const bool hi_half = (d_mine & 128u) != 0u;
    uint32_t res = 0u;
#pragma unroll
    for (unsigned h = 0; h < 2u; ++h) {
        const uint32_t d_r0 = (h == 0u) ? d_h0_r0 : d_h1_r0;
        const uint32_t d_r1 = (h == 0u) ? d_h0_r1 : d_h1_r1;
        const uint32_t w0 = (d_r0 & 127u) >> 2;
        const uint32_t w1 = (d_r1 & 127u) >> 2;
        const uint32_t oh0 = (d_r0 < 256u && ((w0 & 3u) == tid4)) ? (1u << ((d_r0 & 3u) << 3)) : 0u;
        const uint32_t oh1 = (d_r1 < 256u && ((w1 & 3u) == tid4)) ? (1u << ((d_r1 & 3u) << 3)) : 0u;
        const uint32_t g0 = w0 >> 2;
        const uint32_t g1 = w1 >> 2;
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const uint32_t a0 = (g0 == 2u * s) ? oh0 : 0u;
            const uint32_t a1 = (g1 == 2u * s) ? oh1 : 0u;
            const uint32_t a2 = (g0 == 2u * s + 1u) ? oh0 : 0u;
            const uint32_t a3 = (g1 == 2u * s + 1u) ? oh1 : 0u;
            asm(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(B[s].x), "r"(B[s].y)
            );
        }
        // Pack r0 (lo16) and r1 (hi16) into 1 u32 so 1 shfl_xor exchanges both.
        const uint32_t p_lo = (uint32_t)c0 + (uint32_t)c1 * 256u;
        const uint32_t p_hi = (uint32_t)c2 + (uint32_t)c3 * 256u;
        const uint32_t p01 = p_lo + p_hi * 65536u;
        const uint32_t p01_o = __shfl_xor_sync(0xffffffffu, p01, 1);
        const uint32_t val_mine = odd_t4
            ? __byte_perm(p01_o, p01, 0x7632u)
            : __byte_perm(p01, p01_o, 0x5410u);
        const uint32_t v_lo = __shfl_sync(0xffffffffu, val_mine, src_lo);
        const uint32_t v_hi = __shfl_sync(0xffffffffu, val_mine, src_hi);
        const uint32_t mine = hi_half ? v_hi : v_lo;
        if (h == 0u) res = mine;
        else if ((lane & 16u) != 0u) res = mine;
    }
    return res;
}

static __device__ __forceinline__ uint32_t a8_imma_lut256(const uint2 B[4], uint32_t d) {
    const unsigned gid = (threadIdx.x & 31u) >> 2;
    const uint32_t d_h0_r0 = __shfl_sync(0xffffffffu, d, gid);
    const uint32_t d_h0_r1 = __shfl_sync(0xffffffffu, d, gid + 8u);
    const uint32_t d_h1_r0 = __shfl_sync(0xffffffffu, d, 16u + gid);
    const uint32_t d_h1_r1 = __shfl_sync(0xffffffffu, d, 24u + gid);
    return a8_imma_lut256_pre(B, d_h0_r0, d_h0_r1, d_h1_r0, d_h1_r1, d);
}
#endif

// Exact 64x32 -> 96-bit multiply + right shift by shift in [16, 31].
// Caller guarantees result < 2^64 (holds for j=2 at shift>=16 and all j<8 at shift>=28).
static __device__ __forceinline__ uint64_t a8_mul64x32_shr(uint64_t a, uint32_t b, unsigned shift) {
    const uint32_t a0 = (uint32_t)a;
    const uint32_t a1 = (uint32_t)(a >> 32);
    const uint64_t p0 = (uint64_t)a0 * (uint64_t)b;
    const uint64_t p1 = (uint64_t)a1 * (uint64_t)b + (p0 >> 32);
    const uint32_t r0 = __funnelshift_r((uint32_t)p0, (uint32_t)p1, shift);
    const uint32_t r1 = __funnelshift_r((uint32_t)p1, (uint32_t)(p1 >> 32), shift);
    return ((uint64_t)r1 << 32) | r0;
}

// Exact wrapping (u128(lo, hi) * b) >> shift for shift in [1, 31], zero branches.
static __device__ __forceinline__ void a8_mul128x32_shr(
    uint64_t lo, uint64_t hi, uint32_t b, unsigned shift,
    uint64_t& out_lo, uint64_t& out_hi) {
    const uint64_t p0 = (uint64_t)(uint32_t)lo * (uint64_t)b;
    const uint64_t p1 = (uint64_t)(uint32_t)(lo >> 32) * (uint64_t)b + (p0 >> 32);
    const uint64_t p2 = (uint64_t)(uint32_t)hi * (uint64_t)b + (p1 >> 32);
    const uint32_t w0 = (uint32_t)p0;
    const uint32_t w1 = (uint32_t)p1;
    const uint32_t w2 = (uint32_t)p2;
    const uint32_t w3 = (uint32_t)(hi >> 32) * b + (uint32_t)(p2 >> 32);
    const uint32_t r0 = __funnelshift_r(w0, w1, shift);
    const uint32_t r1 = __funnelshift_r(w1, w2, shift);
    const uint32_t r2 = __funnelshift_r(w2, w3, shift);
    const uint32_t r3 = w3 >> shift;
    out_lo = ((uint64_t)r1 << 32) | r0;
    out_hi = ((uint64_t)r3 << 32) | r2;
}

// Lookup 1 digit with public len, t0_pub, t1_pub; uses SMEM IMMA B for j < BCACHE.
static __device__ __forceinline__ uint32_t a8_cf_digit(
    int j, unsigned len, uint32_t t0_pub, uint32_t t1_pub,
    const uint32_t* ts, const uint2 (*sb)[4][32], uint32_t d) {
    if (len == 0u) return 0u;
    if (len == 1u) {
        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
        return t0_pub & m0;
    }
    if (len == 2u) {
        const uint32_t m0 = ~(uint32_t)((int)(d | (0u - d)) >> 31);
        const uint32_t x1 = d ^ 1u;
        const uint32_t m1 = ~(uint32_t)((int)(x1 | (0u - x1)) >> 31);
        return (t0_pub & m0) | (t1_pub & m1);
    }
    if (len <= 4u) return (uint32_t)a8_sel_scan(ts, len, d);
    if (len <= 256u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 B[4];
        if (j < A8_WEXP_CF_BCACHE) {
            const unsigned lane = threadIdx.x & 31u;
#pragma unroll
            for (unsigned s = 0; s < 4u; ++s) B[s] = sb[j][s][lane];
        } else {
            a8_imma_load_b(ts, len, B);
        }
        return a8_imma_lut256(B, d);
#else
        return (uint32_t)a8_sel_grouped(ts, len, d);
#endif
    }
    return (uint32_t)a8_sel_grouped(ts, len, d);
}

// ND is a template parameter: lens.n[j] sits at a fixed constant-bank offset.
template <int ND>
static __global__ void __launch_bounds__(A8_WEXP_THREADS, 3) a8_wexp_cf_kernel(
    const uint64_t* __restrict__ sc, long long cols, uint64_t p2, unsigned cap,
    const uint64_t* __restrict__ tab, unsigned db, unsigned shift, A8WexpCfLens lens,
    uint64_t* __restrict__ out, unsigned* __restrict__ err) {
    __shared__ int64_t red[A8_WEXP_THREADS];
    __shared__ __align__(16) uint32_t stab[A8_WEXP_CF_TAB];
    __shared__ __align__(16) int64_t srow[A8_WEXP_CF_SROW];
    __shared__ __align__(16) uint2 sb[A8_WEXP_CF_BCACHE][4][32];

    // Phase 1 (public): load stab and pack IMMA B into SMEM.
    const unsigned lane = threadIdx.x & 31u;
    const unsigned w = 1u << db;
#pragma unroll
    for (int j = 0; j < ND; ++j) {
        const unsigned lj = lens.n[j];
        for (unsigned k = threadIdx.x; k < w; k += blockDim.x) {
            stab[(unsigned)j * w + k] = (k < lj) ? (uint32_t)tab[(unsigned)j * w + k] : 0u;
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (threadIdx.x < 32u) {
#pragma unroll
        for (int j = 0; j < A8_WEXP_CF_BCACHE; ++j) {
            if (j < ND && lens.n[j] > 4u && lens.n[j] <= 256u) {
                uint2 B[4];
                a8_imma_load_b(stab + (unsigned)j * w, lens.n[j], B);
#pragma unroll
                for (unsigned s = 0; s < 4u; ++s) sb[j][s][threadIdx.x] = B[s];
            }
        }
    }
    __syncthreads();
#endif

    // Phase 2 (secret): decode centred values, cache in srow when cols <= 4096,
    // and compute exact row max via public-offset warp shuffles + unguarded red store.
    const uint64_t* row = sc + (long long)blockIdx.x * cols;
    uint64_t* o = out + (long long)blockIdx.x * cols;
    const bool use_srow = (cols <= A8_WEXP_CF_SROW);
    int64_t m = (-9223372036854775807LL - 1LL);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        const int64_t cv = a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
        if (use_srow) srow[c] = cv;
        m = a8_max_cf64(m, cv);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = __shfl_xor_sync(0xffffffffu, (uint32_t)(uint64_t)m, off);
        const uint32_t hi = __shfl_xor_sync(0xffffffffu, (uint32_t)((uint64_t)m >> 32), off);
        m = a8_max_cf64(m, (int64_t)(((uint64_t)hi << 32) | lo));
    }
    red[threadIdx.x] = m;
    __syncthreads();

    int64_t mx = red[0];
#pragma unroll
    for (int k = 1; k < A8_WEXP_THREADS / 32; ++k) mx = a8_max_cf64(mx, red[k * 32]);

    // Phase 3 (secret): constant-flow exp digit product chain.
    const uint64_t mask = (1ULL << db) - 1;
    const unsigned capc = cap < 64 ? cap : 0;
    const uint64_t capm = cap < 64 ? ~0ULL : 0ULL;
    uint64_t bad = 0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Production hot path (100% public condition): ND==8, db==8, shift in [16,31],
    // j=0..2 hoist IMMA B in registers (0 LDS in c0 loop); j=3 <= 4, j=4..7 <= 1.
    const bool prod_imma = (ND == 8) && (db == 8u) && (shift >= 16u && shift <= 31u)
        && (lens.n[0] > 4u && lens.n[0] <= 256u)
        && (lens.n[1] > 4u && lens.n[1] <= 256u)
        && (lens.n[2] > 4u && lens.n[2] <= 256u)
        && (lens.n[3] <= 4u)
        && (lens.n[4] <= 1u) && (lens.n[5] <= 1u)
        && (lens.n[6] <= 1u) && (lens.n[7] <= 1u);
    if (prod_imma) {
        const unsigned gid = lane >> 2;
        uint2 B0[4], B1[4], B2[4];
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            B0[s] = sb[0][s][lane];
            B1[s] = sb[1][s][lane];
            B2[s] = sb[2][s][lane];
        }
        const unsigned len3 = lens.n[3];
        const uint32_t* ts3 = stab + 3u * 256u;
        for (long long c0 = 0; c0 < cols; c0 += blockDim.x) {
            const long long c = c0 + threadIdx.x;
            const bool inb = (c < cols);
            uint64_t delta = 0;
            if (inb) {
                const int64_t cv = use_srow ? srow[c] : a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
                delta = (uint64_t)mx - (uint64_t)cv;
                bad |= (delta >> capc) & capm;
            }
            // Shuffle low 32 bits of delta once for digits 0, 1, 2 (4 shuffles total).
            const uint32_t dlo = (uint32_t)delta;
            const uint32_t dl_h0_r0 = __shfl_sync(0xffffffffu, dlo, gid);
            const uint32_t dl_h0_r1 = __shfl_sync(0xffffffffu, dlo, gid + 8u);
            const uint32_t dl_h1_r0 = __shfl_sync(0xffffffffu, dlo, 16u + gid);
            const uint32_t dl_h1_r1 = __shfl_sync(0xffffffffu, dlo, 24u + gid);

            const uint32_t e0 = a8_imma_lut256_pre(
                B0, dl_h0_r0 & 255u, dl_h0_r1 & 255u, dl_h1_r0 & 255u, dl_h1_r1 & 255u, dlo & 255u);
            const uint32_t e1 = a8_imma_lut256_pre(
                B1, (dl_h0_r0 >> 8) & 255u, (dl_h0_r1 >> 8) & 255u,
                (dl_h1_r0 >> 8) & 255u, (dl_h1_r1 >> 8) & 255u, (dlo >> 8) & 255u);
            uint64_t acc = ((uint64_t)e0 * (uint64_t)e1) >> shift;
            const uint32_t e2 = a8_imma_lut256_pre(
                B2, (dl_h0_r0 >> 16) & 255u, (dl_h0_r1 >> 16) & 255u,
                (dl_h1_r0 >> 16) & 255u, (dl_h1_r1 >> 16) & 255u, (dlo >> 16) & 255u);
            acc = a8_mul64x32_shr(acc, e2, shift);

            const uint32_t d3 = (dlo >> 24) & 255u;
            uint32_t e3;
            if (len3 == 0u) {
                e3 = 0u;
            } else if (len3 == 1u) {
                const uint32_t m0 = ~(uint32_t)((int)(d3 | (0u - d3)) >> 31);
                e3 = ts3[0] & m0;
            } else if (len3 == 2u) {
                const uint32_t m0 = ~(uint32_t)((int)(d3 | (0u - d3)) >> 31);
                const uint32_t x1 = d3 ^ 1u;
                const uint32_t m1 = ~(uint32_t)((int)(x1 | (0u - x1)) >> 31);
                e3 = (ts3[0] & m0) | (ts3[1] & m1);
            } else {
                e3 = (uint32_t)a8_sel_scan(ts3, len3, d3);
            }
            const uint32_t dhi = (uint32_t)(delta >> 32);
            if (shift >= 28u) {
                acc = a8_mul64x32_shr(acc, e3, shift);
#pragma unroll
                for (int j = 4; j < 8; ++j) {
                    const uint32_t dj = (dhi >> ((unsigned)(j - 4) * 8u)) & 255u;
                    const uint32_t m0 = ~(uint32_t)((int)(dj | (0u - dj)) >> 31);
                    const uint32_t ej = (lens.n[j] == 0u) ? 0u : (stab[(unsigned)j * 256u] & m0);
                    acc = a8_mul64x32_shr(acc, ej, shift);
                }
                if (inb) o[c] = acc;
            } else {
                uint64_t acc_lo = acc, acc_hi = 0ULL;
                a8_mul128x32_shr(acc_lo, acc_hi, e3, shift, acc_lo, acc_hi);
#pragma unroll
                for (int j = 4; j < 8; ++j) {
                    const uint32_t dj = (dhi >> ((unsigned)(j - 4) * 8u)) & 255u;
                    const uint32_t m0 = ~(uint32_t)((int)(dj | (0u - dj)) >> 31);
                    const uint32_t ej = (lens.n[j] == 0u) ? 0u : (stab[(unsigned)j * 256u] & m0);
                    a8_mul128x32_shr(acc_lo, acc_hi, ej, shift, acc_lo, acc_hi);
                }
                if (inb) {
                    const uint64_t ge = (uint64_t)(((u128)acc_lo + (u128)0xFFFFFFFFULL) >> 64);
                    o[c] = acc_lo - (GL_P & ((uint64_t)0 - ge));
                }
            }
        }
    } else
#endif
    {
        unsigned lane_len = 0u;
        uint32_t lane_t0 = 0u, lane_t1 = 0u;
#pragma unroll
        for (int j = 0; j < ND; ++j) {
            if (lane == (unsigned)j) {
                lane_len = lens.n[j];
                lane_t0 = stab[(unsigned)j * w];
                lane_t1 = stab[(unsigned)j * w + 1u];
            }
        }
        for (long long c0 = 0; c0 < cols; c0 += blockDim.x) {
            const long long c = c0 + threadIdx.x;
            const bool inb = (c < cols);
            uint64_t delta = 0;
            if (inb) {
                const int64_t cv = use_srow ? srow[c] : a8_centred_cf64(a8_gl_mul_cf(row[c], p2));
                delta = (uint64_t)mx - (uint64_t)cv;
                bad |= (delta >> capc) & capm;
            }
            u128 acc = (u128)1 << shift;
#pragma unroll 1
            for (int j = 0; j < ND; ++j) {
                const unsigned sh = (unsigned)j * db;
                const uint32_t d = sh >= 64 ? 0u : (uint32_t)((delta >> sh) & mask);
                const unsigned len = __shfl_sync(0xffffffffu, lane_len, j);
                const uint32_t t0_pub = __shfl_sync(0xffffffffu, lane_t0, j);
                const uint32_t t1_pub = __shfl_sync(0xffffffffu, lane_t1, j);
                const uint32_t* ts = stab + (unsigned)j * w;
                const uint32_t e = a8_cf_digit(j, len, t0_pub, t1_pub, ts, sb, d);
                acc = (acc * (u128)e) >> shift;
            }
            if (inb) {
                const uint64_t v = (uint64_t)acc;
                // 2^64 - p = 2^32 - 1: the carry is 1 exactly when v >= p.
                const uint64_t ge = (uint64_t)(((u128)v + (u128)0xFFFFFFFFULL) >> 64);
                o[c] = v - (GL_P & ((uint64_t)0 - ge));
            }
        }
    }
    // One word gets the refusal bit; the writing lanes are public.
    const unsigned bit = (unsigned)((bad | ((uint64_t)0 - bad)) >> 63);
    __syncwarp();
    const unsigned r = __reduce_or_sync(0xffffffffu, bit);
    if (lane == 0u) atomicOr(err, r);
}

// lens: nd public prefix lengths on the host; nd 4 or 8, db 4 to 11.
extern "C" int zkml_1to1_a8_wexp_cf(const uint64_t* sc, long long rows, long long cols, uint64_t p2, unsigned cap,
                                    const uint64_t* tab, unsigned db, unsigned nd, unsigned shift, const unsigned* lens,
                                    unsigned* err, uint64_t** out, cudaStream_t st) {
    (void)cudaGetLastError();
    *out = nullptr;
    if (rows <= 0 || cols <= 0 || rows > 2147483647LL) return -20;
    if (db < 4 || db > 11 || shift > 127) return -22;
    if ((nd != 8 && nd != 4) || ((unsigned long long)nd << db) > A8_WEXP_CF_TAB || lens == nullptr) return -23;
    A8WexpCfLens l;
    for (unsigned j = 0; j < A8_WEXP_CF_ND; ++j) l.n[j] = 0;
    for (unsigned j = 0; j < nd; ++j) {
        if (lens[j] > (1u << db)) return -23;
        l.n[j] = lens[j];
    }
    uint64_t* y = nullptr;
    cudaError_t e = cudaMalloc(&y, (size_t)(rows * cols) * sizeof(uint64_t));
    if (e != cudaSuccess) return (int)e;
    const unsigned g = (unsigned)rows;
    if (nd == 8) {
        a8_wexp_cf_kernel<8><<<g, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, shift, l, y, err);
    } else {
        a8_wexp_cf_kernel<4><<<g, A8_WEXP_THREADS, 0, st>>>(sc, cols, p2, cap, tab, db, shift, l, y, err);
    }
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(y);
        return (int)e;
    }
    *out = y;
    return 0;
}
