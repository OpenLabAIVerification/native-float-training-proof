// GPU-residency LINCHPIN: device-handle-input Ozaki operand decompose.
//
// Decomposes a RESIDENT field `GpuMatrix` (canonical-u64 Goldilocks) into its
// Ozaki int8 balanced-residue limb planes ON DEVICE -- matching host
// `ozaki_grad::to_balanced_limbs_i128` / `decompose_operand_scaled` bit-for-bit.
// Pure integer/field, NO float, constant-flow (zero secret-derived branches or
// table indices).
//
// GOLDILOCKS-only (p = 2^64 - 2^32 + 1). A balanced residue g' in (-p/2, p/2]
// satisfies |g'| <= (p-1)/2 < 2^63, fitting int64 exactly (<= 9 balanced
// base-256 limbs).

#include "goldilocks.cuh"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <map>
#include <mutex>

using namespace nvcuda;

// cuda/ozaki_int8_gemm.cu: zero, sync, free (holds the block if the zero fails).
extern "C" void zkml_ozaki_scrub_free(void* p, size_t bytes);
extern "C" int zkml_ozaki_scrub_free_batch(void* const* ptrs, const size_t* bytes, int count);
extern "C" int zkml_ozaki_pool_alloc(void** pp, size_t bytes);
extern "C" void zkml_ozaki_pool_free_public(void* p);
extern "C" int zkml_ozaki_entry_check(int Kp);

// Byte size of each live compact plane buffer, so the free can scrub it.
static std::mutex g_planes_mu;
static std::map<void*, size_t> g_planes_bytes;

// 2^-1 mod p = (p+1)/2.
#define GL_INV2 0x7FFFFFFF80000001ULL
#define OZ_MAX_PAIRS 81

// ---- Host exact Goldilocks helpers (public scale/multiplier precompute) ----
static inline uint64_t host_gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    return (uint64_t)(s % GL_P);
}

static inline uint64_t host_gl_mul(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)(s % GL_P);
}

static inline uint64_t host_gl_pow2(long long e) {
    uint64_t base = (e >= 0) ? 2ULL : GL_INV2;
    unsigned long long ex = (e >= 0) ? (unsigned long long)e : (unsigned long long)(-e);
    uint64_t r = 1ULL, b = base;
    while (ex) {
        if (ex & 1ULL) r = host_gl_mul(r, b);
        b = host_gl_mul(b, b);
        ex >>= 1;
    }
    return r;
}

// Balanced l-digit positive tip 127 * (256^l - 1) / 255 as u64 (saturated at p/2).
static inline uint64_t host_balanced_span_u64(int l) {
    if (l >= 9) return GL_P >> 1;
    __int128 acc = 0, pw = 1;
    for (int i = 0; i < l; ++i) {
        acc += (__int128)127 * pw;
        pw *= 256;
    }
    return (uint64_t)acc;
}

static int balanced_limb_count_exact(unsigned long long max_abs) {
    if (max_abs == 0) return 1;
    int l = 1;
    for (;;) {
        __int128 acc = 0, pw = 1;
        for (int i = 0; i < l; ++i) {
            acc += (__int128)127 * pw;
            pw *= 256;
        }
        if ((__int128)max_abs <= acc) return l;
        ++l;
    }
}

// ---- Device sm_90 branchless PTX Goldilocks & balanced base-256 helpers ----
// Zero ISETP, zero SEL, zero secret-derived branches.

static __device__ __forceinline__ uint64_t oz_gl_add(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 nb0, nb1, brw;\n\t"
        "sub.cc.u32  nb0, 1, %4;\n\t"
        "subc.u32    nb1, 0xffffffff, %5;\n\t"
        "sub.cc.u32  %0, %2, nb0;\n\t"
        "subc.cc.u32 %1, %3, nb1;\n\t"
        "subc.u32    brw, 0, 0;\n\t"
        "sub.cc.u32  %0, %0, brw;\n\t"
        "subc.u32    %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    return ((uint64_t)r1 << 32) | r0;
#else
    return gl_add(a, b);
#endif
}

static __device__ __forceinline__ uint64_t oz_gl_sub(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 brw;\n\t"
        "sub.cc.u32  %0, %2, %4;\n\t"
        "subc.cc.u32 %1, %3, %5;\n\t"
        "subc.u32    brw, 0, 0;\n\t"
        "sub.cc.u32  %0, %0, brw;\n\t"
        "subc.u32    %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    return ((uint64_t)r1 << 32) | r0;
#else
    return gl_sub(a, b);
#endif
}

static __device__ __forceinline__ uint64_t oz_gl_reduce_words(uint32_t lo0, uint32_t lo1,
                                                              uint32_t hi0, uint32_t hi1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 brw, np0, np1;\n\t"
        "sub.cc.u32   %0, %2, %5;\n\t"
        "subc.cc.u32  %1, %3, 0;\n\t"
        "subc.u32     brw, 0, 0;\n\t"
        "sub.cc.u32   %0, %0, brw;\n\t"
        "subc.u32     %1, %1, 0;\n\t"
        "add.cc.u32   np0, %4, 1;\n\t"
        "madc.lo.u32  np1, %4, 0xffffffff, 0xffffffff;\n\t"
        "sub.cc.u32   %0, %0, np0;\n\t"
        "subc.cc.u32  %1, %1, np1;\n\t"
        "subc.u32     brw, 0, 0;\n\t"
        "sub.cc.u32   %0, %0, brw;\n\t"
        "subc.u32     %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(lo0), "r"(lo1), "r"(hi0), "r"(hi1));
    return ((uint64_t)r1 << 32) | r0;
#else
    const uint64_t lo = ((uint64_t)lo1 << 32) | lo0;
    uint64_t t0 = lo - (uint64_t)hi1;
    if (lo < (uint64_t)hi1) t0 -= GL_EPS;
    uint64_t t1 = (uint64_t)hi0 * GL_EPS;
    uint64_t r = t0 + t1;
    if (r < t0) r += GL_EPS;
    if (r >= GL_P) r -= GL_P;
    return r;
#endif
}

static __device__ __forceinline__ uint64_t oz_gl_mul(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t lo0, lo1, hi0, hi1;
    asm("mul.lo.u32     %0, %4, %6;\n\t"
        "mul.hi.u32     %1, %4, %6;\n\t"
        "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.u32    %2, %4, %7, 0;\n\t"
        "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
        "addc.u32       %3, 0, 0;\n\t"
        "mad.lo.cc.u32  %2, %5, %7, %2;\n\t"
        "madc.hi.u32    %3, %5, %7, %3;\n\t"
        : "=&r"(lo0), "=&r"(lo1), "=&r"(hi0), "=&r"(hi1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    return oz_gl_reduce_words(lo0, lo1, hi0, hi1);
#else
    return gl_mul(a, b);
#endif
}

// Branchless balanced residue of canonical c in [0, P):
// c <= half -> c; c > half -> c - P == c + GL_EPS (mod 2^64).
static __device__ __forceinline__ long long oz_balanced_residue(uint64_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t c0 = (uint32_t)c, c1 = (uint32_t)(c >> 32);
    uint32_t r0, r1;
    asm("{\n\t"
        ".reg .u32 brw, tmp;\n\t"
        "sub.cc.u32  tmp, 0x80000000, %2;\n\t"
        "subc.cc.u32 tmp, 0x7fffffff, %3;\n\t"
        "subc.u32    brw, 0, 0;\n\t"
        "add.cc.u32  %0, %2, brw;\n\t"
        "addc.u32    %1, %3, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(c0), "r"(c1));
    return (long long)(((uint64_t)r1 << 32) | r0);
#else
    const uint64_t half = GL_P >> 1;
    return (c <= half) ? (long long)c : -(long long)(GL_P - c);
#endif
}

static __device__ __forceinline__ uint64_t oz_abs_i64(long long r) {
    long long s = r >> 63;
    return (uint64_t)((r ^ s) - s);
}

// Returns 0xFFFFFFFF if a > b, else 0 (constant-flow borrow check).
static __device__ __forceinline__ uint32_t oz_gt_mask_u64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t brw;
    asm("{\n\t"
        ".reg .u64 tmp;\n\t"
        "sub.cc.u64 tmp, %2, %1;\n\t"
        "subc.u32   %0, 0, 0;\n\t"
        "}\n\t"
        : "=r"(brw)
        : "l"(a), "l"(b));
    return brw;
#else
    return (a > b) ? 0xFFFFFFFFu : 0u;
#endif
}

// Branchless O(1) next balanced base-256 digit in [-128, 127].
// Valid for |x| <= (P-1)/2 (x - d never overflows int64 and is exact multiple of 256).
static __device__ __forceinline__ signed char oz_next_balanced_limb(long long& x) {
    int32_t d = (int32_t)(signed char)(uint32_t)x;
    x = (x - (long long)d) >> 8;
    return (signed char)d;
}

static __device__ __forceinline__ uint64_t oz_max_u64(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t r;
    asm("max.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
#else
    return a > b ? a : b;
#endif
}

// ---- Step 1 (dynamic mode): residue_kernel with precomputed scale_mul ----
static __global__ void residue_kernel(const uint64_t* __restrict__ d_in, long long* __restrict__ d_res,
                                      unsigned long long* __restrict__ d_maxabs, int n, int apply_scale,
                                      uint64_t scale_mul) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    uint64_t a = 0;
    if (base + 1 < n) {
        ulonglong2 v = reinterpret_cast<const ulonglong2*>(d_in)[base >> 1];
        uint64_t c0 = apply_scale ? oz_gl_mul(v.x, scale_mul) : v.x;
        uint64_t c1 = apply_scale ? oz_gl_mul(v.y, scale_mul) : v.y;
        long long r0 = oz_balanced_residue(c0);
        long long r1 = oz_balanced_residue(c1);
        reinterpret_cast<longlong2*>(d_res)[base >> 1] = make_longlong2(r0, r1);
        a = oz_max_u64(oz_abs_i64(r0), oz_abs_i64(r1));
    } else if (base < n) {
        uint64_t c0 = d_in[base];
        if (apply_scale) c0 = oz_gl_mul(c0, scale_mul);
        long long r0 = oz_balanced_residue(c0);
        d_res[base] = r0;
        a = oz_abs_i64(r0);
    }
    for (int o = 16; o > 0; o >>= 1) {
        uint64_t b = __shfl_down_sync(0xffffffffu, a, o);
        a = oz_max_u64(a, b);
    }
    __shared__ unsigned long long wmax[8];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) wmax[w] = (unsigned long long)a;
    __syncthreads();
    if (w == 0) {
        a = (lane < 8) ? (uint64_t)wmax[lane] : 0ULL;
        for (int o = 4; o > 0; o >>= 1) {
            uint64_t b = __shfl_down_sync(0xffffffffu, a, o);
            a = oz_max_u64(a, b);
        }
        if (lane == 0) atomicMax(d_maxabs, (unsigned long long)a);
    }
}

// ---- Step 2 (compact): O(l) branchless balanced split ----
static __global__ void limb_split_compact_kernel(const long long* __restrict__ d_res,
                                                 signed char* __restrict__ d_planes, int n, int l) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long x = d_res[e];
    for (int i = 0; i < l; ++i) {
        d_planes[(size_t)i * n + e] = oz_next_balanced_limb(x);
    }
}

// ---- Padded limb split, row-major (transpose == 0, A matrix) ----
// 2D block (32, 8), 4 contiguous columns per thread -> coalesced LDG.128 & STG.32.
// Launches over (rows_pad, cols_pad) and deterministically zeroes padded entries so
// callers need no full-buffer pre-zero cudaMemsetAsync.
// FROM_U64=true fuses residue + scale + fixed-range check directly from d_in (no d_res).
template <bool FROM_U64>
static __global__ __launch_bounds__(256) void limb_split_padded_row_kernel(
    const void* __restrict__ src_ptr, signed char* __restrict__ d_planes, int rows, int cols,
    int rows_pad, int cols_pad, size_t plane_stride, int l, int apply_scale, uint64_t scale_mul,
    uint64_t max_allowed, uint32_t* __restrict__ d_exceeded) {
    const int c4 = blockIdx.x * 32 + threadIdx.x;
    const int r = blockIdx.y * 8 + threadIdx.y;
    const int c0 = c4 * 4;
    uint32_t exc = 0u;

    if (r < rows && c0 + 3 < cols) {
        long long x0, x1, x2, x3;
        const size_t in_idx = (size_t)r * cols + c0;
        if constexpr (FROM_U64) {
            const uint64_t* d_in = reinterpret_cast<const uint64_t*>(src_ptr);
            uint64_t v0, v1, v2, v3;
            if ((cols & 1) == 0) {
                ulonglong2 p0 = reinterpret_cast<const ulonglong2*>(d_in + in_idx)[0];
                ulonglong2 p1 = reinterpret_cast<const ulonglong2*>(d_in + in_idx)[1];
                v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
            } else {
                v0 = d_in[in_idx]; v1 = d_in[in_idx + 1];
                v2 = d_in[in_idx + 2]; v3 = d_in[in_idx + 3];
            }
            if (apply_scale) {
                v0 = oz_gl_mul(v0, scale_mul);
                v1 = oz_gl_mul(v1, scale_mul);
                v2 = oz_gl_mul(v2, scale_mul);
                v3 = oz_gl_mul(v3, scale_mul);
            }
            x0 = oz_balanced_residue(v0);
            x1 = oz_balanced_residue(v1);
            x2 = oz_balanced_residue(v2);
            x3 = oz_balanced_residue(v3);
            uint64_t m01 = oz_max_u64(oz_abs_i64(x0), oz_abs_i64(x1));
            uint64_t m23 = oz_max_u64(oz_abs_i64(x2), oz_abs_i64(x3));
            exc = oz_gt_mask_u64(oz_max_u64(m01, m23), max_allowed);
        } else {
            const long long* d_res = reinterpret_cast<const long long*>(src_ptr);
            if ((cols & 1) == 0) {
                longlong2 p0 = reinterpret_cast<const longlong2*>(d_res + in_idx)[0];
                longlong2 p1 = reinterpret_cast<const longlong2*>(d_res + in_idx)[1];
                x0 = p0.x; x1 = p0.y; x2 = p1.x; x3 = p1.y;
            } else {
                x0 = d_res[in_idx]; x1 = d_res[in_idx + 1];
                x2 = d_res[in_idx + 2]; x3 = d_res[in_idx + 3];
            }
        }
        const size_t out_off = (size_t)r * cols_pad + c0;
        for (int i = 0; i < l; ++i) {
            uint32_t b0 = (uint8_t)oz_next_balanced_limb(x0);
            uint32_t b1 = (uint8_t)oz_next_balanced_limb(x1);
            uint32_t b2 = (uint8_t)oz_next_balanced_limb(x2);
            uint32_t b3 = (uint8_t)oz_next_balanced_limb(x3);
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            *reinterpret_cast<uint32_t*>(d_planes + (size_t)i * plane_stride + out_off) = packed;
        }
    } else if (r < rows && c0 < cols) {
        const size_t in_idx = (size_t)r * cols + c0;
        const size_t out_off = (size_t)r * cols_pad + c0;
        long long x0 = 0, x1 = 0, x2 = 0, x3 = 0;
        auto load_tail = [&](int t) -> long long {
            if constexpr (FROM_U64) {
                uint64_t v = reinterpret_cast<const uint64_t*>(src_ptr)[in_idx + t];
                if (apply_scale) v = oz_gl_mul(v, scale_mul);
                long long xr = oz_balanced_residue(v);
                exc |= oz_gt_mask_u64(oz_abs_i64(xr), max_allowed);
                return xr;
            } else {
                return reinterpret_cast<const long long*>(src_ptr)[in_idx + t];
            }
        };
        const int rem = cols - c0;
        if (rem > 0) x0 = load_tail(0);
        if (rem > 1) x1 = load_tail(1);
        if (rem > 2) x2 = load_tail(2);
        if (rem > 3) x3 = load_tail(3);
        for (int i = 0; i < l; ++i) {
            uint32_t b0 = (uint8_t)oz_next_balanced_limb(x0);
            uint32_t b1 = (uint8_t)oz_next_balanced_limb(x1);
            uint32_t b2 = (uint8_t)oz_next_balanced_limb(x2);
            uint32_t b3 = (uint8_t)oz_next_balanced_limb(x3);
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            *reinterpret_cast<uint32_t*>(d_planes + (size_t)i * plane_stride + out_off) = packed;
        }
    } else if (r < rows_pad && c0 < cols_pad) {
        const size_t out_off = (size_t)r * cols_pad + c0;
        for (int i = 0; i < l; ++i) {
            *reinterpret_cast<uint32_t*>(d_planes + (size_t)i * plane_stride + out_off) = 0u;
        }
    }

    if constexpr (FROM_U64) {
        // Constant-flow block-level OR reduction into d_exceeded (public predicate only).
        for (int o = 16; o > 0; o >>= 1) exc |= __shfl_down_sync(0xffffffffu, exc, o);
        __shared__ uint32_t wexc[8];
        const int tid = threadIdx.y * 32 + threadIdx.x;
        const int lane = tid & 31, w = tid >> 5;
        if (lane == 0) wexc[w] = exc;
        __syncthreads();
        if (w == 0) {
            uint32_t e = (lane < 8) ? wexc[lane] : 0u;
            for (int o = 4; o > 0; o >>= 1) e |= __shfl_down_sync(0xffffffffu, e, o);
            if (lane == 0) atomicOr(d_exceeded, e);
        }
    }
}

// ---- Padded limb split, col-major transpose (transpose == 1, B matrix) ----
// 32x32 tile with 256 threads (32, 8). Launches over (rows_pad, cols_pad) and writes
// zero for padded entries so callers need no full-buffer pre-zero cudaMemsetAsync.
template <bool FROM_U64>
static __global__ __launch_bounds__(256) void limb_split_padded_tr_kernel(
    const void* __restrict__ src_ptr, signed char* __restrict__ d_planes, int rows, int cols,
    int rows_pad, int cols_pad, size_t plane_stride, int l, int apply_scale, uint64_t scale_mul,
    uint64_t max_allowed, uint32_t* __restrict__ d_exceeded) {
    __shared__ uint32_t tile[32][8];

    const int tx = threadIdx.x; // 0..31 -> col within tile
    const int ty = threadIdx.y; // 0..7  -> group of 4 rows within tile
    const int c_base = blockIdx.x * 32;
    const int r_base = blockIdx.y * 32;
    const int c = c_base + tx;
    const int r0 = r_base + ty * 4;

    long long x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    uint32_t exc = 0u;

    auto load_one = [&](int rr) -> long long {
        if constexpr (FROM_U64) {
            uint64_t v = reinterpret_cast<const uint64_t*>(src_ptr)[(size_t)rr * cols + c];
            if (apply_scale) v = oz_gl_mul(v, scale_mul);
            long long xr = oz_balanced_residue(v);
            exc |= oz_gt_mask_u64(oz_abs_i64(xr), max_allowed);
            return xr;
        } else {
            return reinterpret_cast<const long long*>(src_ptr)[(size_t)rr * cols + c];
        }
    };

    if (c < cols) {
        if (r0 + 3 < rows) {
            x0 = load_one(r0);
            x1 = load_one(r0 + 1);
            x2 = load_one(r0 + 2);
            x3 = load_one(r0 + 3);
        } else {
            if (r0 < rows) x0 = load_one(r0);
            if (r0 + 1 < rows) x1 = load_one(r0 + 1);
            if (r0 + 2 < rows) x2 = load_one(r0 + 2);
            if (r0 + 3 < rows) x3 = load_one(r0 + 3);
        }
    }

    const int tid = ty * 32 + tx;
    const int out_r4 = tid & 7;  // 0..7 (4 contiguous rows)
    const int out_c = tid >> 3;  // 0..31 (col within tile)
    const int gc = c_base + out_c;
    const int gr0 = r_base + out_r4 * 4;
    const bool valid_out = (gc < cols_pad) && (gr0 < rows_pad);
    const size_t dst_off = (size_t)gc * rows_pad + gr0;

    const int rd_c = out_c;
    const int rd_r = out_r4 ^ (out_c >> 2);
    const int wr_r = ty ^ (tx >> 2);
    const uint32_t smem_rd = (uint32_t)__cvta_generic_to_shared(&tile[rd_c][rd_r]);
    for (int i = 0; i < l; ++i) {
        uint32_t b0 = (uint8_t)oz_next_balanced_limb(x0);
        uint32_t b1 = (uint8_t)oz_next_balanced_limb(x1);
        uint32_t b2 = (uint8_t)oz_next_balanced_limb(x2);
        uint32_t b3 = (uint8_t)oz_next_balanced_limb(x3);
        tile[tx][wr_r] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        __syncthreads();

        uint32_t w;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w) : "r"(smem_rd) : "memory");
        if (valid_out) {
            *reinterpret_cast<uint32_t*>(d_planes + (size_t)i * plane_stride + dst_off) = w;
        }
        __syncthreads();
    }

    if constexpr (FROM_U64) {
        for (int o = 16; o > 0; o >>= 1) exc |= __shfl_down_sync(0xffffffffu, exc, o);
        __shared__ uint32_t wexc[8];
        const int lane = tid & 31, w = tid >> 5;
        if (lane == 0) wexc[w] = exc;
        __syncthreads();
        if (w == 0) {
            uint32_t e = (lane < 8) ? wexc[lane] : 0u;
            for (int o = 4; o > 0; o >>= 1) e |= __shfl_down_sync(0xffffffffu, e, o);
            if (lane == 0) atomicOr(d_exceeded, e);
        }
    }
}

// ---- Biased-unsigned 32x64 lazy 96-bit accumulator for op_recombine ----
// w_p = (uint32_t)v_p ^ 0x80000000u = v_p + 2^31 exactly for all int32_t v_p.
// sum_p v_p * M_p == (sum_p w_p * M_p) - (2^31 * sum_p M_p mod P) (mod P).
struct OzMultParam {
    uint32_t mlo[OZ_MAX_PAIRS];
    uint32_t mhi[OZ_MAX_PAIRS];
    uint64_t bias;
};

struct OzLazyAcc {
    uint32_t l0, l1, l2;
    uint32_t h0, h1, h2;
};

static __device__ __forceinline__ void oz_lazy_zero(OzLazyAcc& a) {
    a.l0 = 0; a.l1 = 0; a.l2 = 0;
    a.h0 = 0; a.h1 = 0; a.h2 = 0;
}

static __device__ __forceinline__ void oz_lazy_mad(OzLazyAcc& a, int32_t v, uint32_t mlo, uint32_t mhi) {
    uint32_t w = (uint32_t)v ^ 0x80000000u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mad.lo.cc.u32  %0, %6, %7, %0;\n\t"
        "madc.hi.cc.u32 %1, %6, %7, %1;\n\t"
        "addc.u32       %2, %2, 0;\n\t"
        "mad.lo.cc.u32  %3, %6, %8, %3;\n\t"
        "madc.hi.cc.u32 %4, %6, %8, %4;\n\t"
        "addc.u32       %5, %5, 0;\n\t"
        : "+r"(a.l0), "+r"(a.l1), "+r"(a.l2), "+r"(a.h0), "+r"(a.h1), "+r"(a.h2)
        : "r"(w), "r"(mlo), "r"(mhi));
#else
    uint64_t p0 = (uint64_t)w * mlo;
    uint64_t s0 = (uint64_t)a.l0 + (uint32_t)p0;
    uint64_t s1 = (uint64_t)a.l1 + (uint32_t)(p0 >> 32) + (s0 >> 32);
    a.l0 = (uint32_t)s0; a.l1 = (uint32_t)s1; a.l2 += (uint32_t)(s1 >> 32);
    uint64_t p1 = (uint64_t)w * mhi;
    uint64_t t0 = (uint64_t)a.h0 + (uint32_t)p1;
    uint64_t t1 = (uint64_t)a.h1 + (uint32_t)(p1 >> 32) + (t0 >> 32);
    a.h0 = (uint32_t)t0; a.h1 = (uint32_t)t1; a.h2 += (uint32_t)(t1 >> 32);
#endif
}

// Combine S = L + (H << 32) (< 81 * 2^96 < 2^103) and reduce mod P, minus bias.
static __device__ __forceinline__ uint64_t oz_lazy_finish(const OzLazyAcc& a, uint64_t bias) {
    uint32_t s0 = a.l0, s1, s2, s3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("add.cc.u32  %0, %3, %4;\n\t"
        "addc.cc.u32 %1, %5, %6;\n\t"
        "addc.u32    %2, %7, 0;\n\t"
        : "=&r"(s1), "=&r"(s2), "=&r"(s3)
        : "r"(a.l1), "r"(a.h0), "r"(a.l2), "r"(a.h1), "r"(a.h2));
#else
    uint64_t c1 = (uint64_t)a.l1 + a.h0;
    s1 = (uint32_t)c1;
    uint64_t c2 = (uint64_t)a.l2 + a.h1 + (c1 >> 32);
    s2 = (uint32_t)c2;
    s3 = a.h2 + (uint32_t)(c2 >> 32);
#endif
    uint64_t red = oz_gl_reduce_words(s0, s1, s2, s3);
    return oz_gl_sub(red, bias);
}

static __device__ __forceinline__ int4 oz_ld_i4_cs(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int4 r;
    asm("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
#else
    return *reinterpret_cast<const int4*>(p);
#endif
}

// Fast vectorized 2D op_recombine_kernel (n % 4 == 0 && row_stride % 4 == 0).
// 4 columns per thread via LDG.128 (L1::no_allocate) + 2x STG.128, zero integer div.
template <bool ACCUMULATE>
static __global__ __launch_bounds__(256) void op_recombine_vec4_kernel(
    const int32_t* __restrict__ planes, OzMultParam mp, uint64_t* __restrict__ out,
    int n_pairs, uint32_t m, uint32_t n, size_t plane_stride, uint32_t row_stride) {
    const uint32_t j4 = blockIdx.x * 32 + threadIdx.x;
    const uint32_t i = blockIdx.y * 8 + threadIdx.y;
    const uint32_t j = j4 * 4;
    if (i >= m || j >= n) return;

    OzLazyAcc a0, a1, a2, a3;
    oz_lazy_zero(a0); oz_lazy_zero(a1); oz_lazy_zero(a2); oz_lazy_zero(a3);

    const int32_t* p_ptr = planes + (size_t)i * row_stride + j;
    for (int p = 0; p < n_pairs; ++p) {
        int4 v = oz_ld_i4_cs(p_ptr);
        const uint32_t mlo = mp.mlo[p];
        const uint32_t mhi = mp.mhi[p];
        oz_lazy_mad(a0, v.x, mlo, mhi);
        oz_lazy_mad(a1, v.y, mlo, mhi);
        oz_lazy_mad(a2, v.z, mlo, mhi);
        oz_lazy_mad(a3, v.w, mlo, mhi);
        p_ptr += plane_stride;
    }

    uint64_t r0 = oz_lazy_finish(a0, mp.bias);
    uint64_t r1 = oz_lazy_finish(a1, mp.bias);
    uint64_t r2 = oz_lazy_finish(a2, mp.bias);
    uint64_t r3 = oz_lazy_finish(a3, mp.bias);

    ulonglong2* out2 = reinterpret_cast<ulonglong2*>(out + (size_t)i * n + j);
    if constexpr (ACCUMULATE) {
        ulonglong2 o0 = out2[0];
        ulonglong2 o1 = out2[1];
        r0 = oz_gl_add(o0.x, r0);
        r1 = oz_gl_add(o0.y, r1);
        r2 = oz_gl_add(o1.x, r2);
        r3 = oz_gl_add(o1.y, r3);
    }
    out2[0] = make_ulonglong2(r0, r1);
    out2[1] = make_ulonglong2(r2, r3);
}

// General scalar 2D op_recombine_kernel for arbitrary (m, n) (zero integer div).
template <bool ACCUMULATE>
static __global__ __launch_bounds__(256) void op_recombine_scalar_kernel(
    const int32_t* __restrict__ planes, OzMultParam mp, uint64_t* __restrict__ out,
    int n_pairs, uint32_t m, uint32_t n, size_t plane_stride, uint32_t row_stride) {
    const uint32_t j = blockIdx.x * 32 + threadIdx.x;
    const uint32_t i = blockIdx.y * 8 + threadIdx.y;
    if (i >= m || j >= n) return;

    OzLazyAcc a;
    oz_lazy_zero(a);
    const int32_t* p_ptr = planes + (size_t)i * row_stride + j;
    for (int p = 0; p < n_pairs; ++p) {
        oz_lazy_mad(a, *p_ptr, mp.mlo[p], mp.mhi[p]);
        p_ptr += plane_stride;
    }
    uint64_t r = oz_lazy_finish(a, mp.bias);
    const size_t e = (size_t)i * n + j;
    if constexpr (ACCUMULATE) r = oz_gl_add(out[e], r);
    out[e] = r;
}

// ---- Host decomposition helpers ----
#define ZKML_OZAKI_FIXED_EXCEEDED (-77)

static int decompose_residues(const uint64_t* d_in, int n, int scale, long long** d_res_io, int* out_l,
                              int l_min = 0) {
    cudaError_t e;
    long long* d_res = nullptr;
    unsigned long long* d_maxabs = nullptr;
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_res, (size_t)n * sizeof(long long))) != cudaSuccess)
        return (int)e;
    *d_res_io = d_res;
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_maxabs, sizeof(unsigned long long))) != cudaSuccess)
        return (int)e;
    if ((e = cudaMemset(d_maxabs, 0, sizeof(unsigned long long))) != cudaSuccess) {
        zkml_ozaki_scrub_free(d_maxabs, sizeof(unsigned long long));
        return (int)e;
    }
    const int apply_scale = (scale >= 0) ? 1 : 0;
    const uint64_t scale_mul = apply_scale ? host_gl_pow2((long long)scale) : 1ULL;
    const int tpb = 256;
    const int pairs = (n + 1) / 2;
    residue_kernel<<<(pairs + tpb - 1) / tpb, tpb>>>(d_in, d_res, d_maxabs, n, apply_scale, scale_mul);
    if ((e = cudaGetLastError()) != cudaSuccess) {
        zkml_ozaki_scrub_free(d_maxabs, sizeof(unsigned long long));
        return (int)e;
    }
    unsigned long long h_maxabs = 0;
    if ((e = cudaMemcpy(&h_maxabs, d_maxabs, sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess) {
        zkml_ozaki_scrub_free(d_maxabs, sizeof(unsigned long long));
        return (int)e;
    }
    zkml_ozaki_scrub_free(d_maxabs, sizeof(unsigned long long));
    int l = balanced_limb_count_exact(h_maxabs);
    if (l_min > 0 && l > l_min) return ZKML_OZAKI_FIXED_EXCEEDED;
    *out_l = l < l_min ? l_min : l;
    return 0;
}

extern "C" signed char* zkml_ozaki_operand_planes_dev(const uint64_t* d_in, int n, int scale, int* out_l,
                                                      int* out_scale, int* rc) {
    if (rc) *rc = 0;
    if (int crc = zkml_ozaki_entry_check(0)) {
        if (rc) *rc = crc;
        return nullptr;
    }
    long long* d_res = nullptr;
    signed char* d_planes = nullptr;
    int l = 0;
    auto fail = [&](int code) -> signed char* {
        zkml_ozaki_scrub_free(d_res, (size_t)n * sizeof(long long));
        zkml_ozaki_scrub_free(d_planes, (size_t)l * n);
        if (rc) *rc = code;
        return nullptr;
    };
    int drc = decompose_residues(d_in, n, scale, &d_res, &l);
    if (drc != 0) return fail(drc);
    cudaError_t e;
    if ((e = cudaMalloc(&d_planes, (size_t)l * n * sizeof(signed char))) != cudaSuccess) return fail((int)e);
    int tpb = 256;
    limb_split_compact_kernel<<<(n + tpb - 1) / tpb, tpb>>>(d_res, d_planes, n, l);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail((int)e);
    zkml_ozaki_scrub_free(d_res, (size_t)n * sizeof(long long));
    {
        std::lock_guard<std::mutex> lk(g_planes_mu);
        g_planes_bytes[d_planes] = (size_t)l * n;
    }
    if (out_l) *out_l = l;
    if (out_scale) *out_scale = (scale >= 0) ? scale : 0;
    return d_planes;
}

extern "C" void zkml_ozaki_operand_planes_free(signed char* d) {
    if (!d) return;
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_planes_mu);
        auto it = g_planes_bytes.find(d);
        if (it != g_planes_bytes.end()) {
            bytes = it->second;
            g_planes_bytes.erase(it);
        }
    }
    if (bytes == 0) {
        fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED planes_free: unknown pointer, freed unscrubbed\n");
        cudaFree(d);
        return;
    }
    zkml_ozaki_scrub_free(d, bytes);
}

extern "C" int zkml_download_i8(const signed char* d, signed char* h, size_t n) {
    cudaError_t e = cudaMemcpy(h, d, n * sizeof(signed char), cudaMemcpyDeviceToHost);
    return (int)e;
}

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

static inline int round_up_op(int x, int m) { return (x + m - 1) / m * m; }

extern "C" int zkml_ozaki_i8_gemm(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                  int N, int K, int b_col_major);
extern "C" int zkml_ozaki_i8_gemm_strided_batched_on(const signed char* dA, const signed char* dB,
                                                     int32_t* dC, int la, int Mp, int Np, int Kp,
                                                     int nb, int b_col_major, cudaStream_t stream);

// Test-only hooks for G-8 failing controls (wrong h_mult permutation + runtime dC/d_out poison).
static std::atomic<int> g_oz_plant_bad_perm{0};
static std::atomic<int> g_oz_poison_override{-2};  // -2: env, -1: off, 0..255: poison byte
extern "C" void zkml_ozaki_test_batched_hooks(int plant_bad_perm, int poison_override) {
    g_oz_plant_bad_perm = plant_bad_perm ? 1 : 0;
    g_oz_poison_override = poison_override;
}

#define ZKML_OZAKI_OP_CHUNK_BUDGET ((size_t)2 << 30)

static int fixed_limbs_for(int scale) {
    return scale >= 0 && scale <= 50 ? balanced_limb_count_exact(480ULL << scale) : 9;
}

static inline void launch_split_row_dyn(const long long* d_res, signed char* dA, int m, int k, int Mp, int Kp,
                                        size_t a_stride, int la) {
    dim3 blk(32, 8);
    dim3 grd(((Kp / 4) + 31) / 32, (Mp + 7) / 8);
    limb_split_padded_row_kernel<false><<<grd, blk>>>(d_res, dA, m, k, Mp, Kp, a_stride, la, 0, 1ULL, 0ULL, nullptr);
}

static inline void launch_split_tr_dyn(const long long* d_res, signed char* dB, int k, int n, int Kp, int Np,
                                       size_t b_stride, int lb) {
    dim3 blk(32, 8);
    dim3 grd((Np + 31) / 32, (Kp + 31) / 32);
    limb_split_padded_tr_kernel<false><<<grd, blk>>>(d_res, dB, k, n, Kp, Np, b_stride, lb, 0, 1ULL, 0ULL, nullptr);
}

static inline void launch_split_row_fused(const uint64_t* d_a, signed char* dA, int m, int k, int Mp, int Kp,
                                          size_t a_stride, int la, int s_a, uint32_t* d_exc) {
    const int apply_scale = (s_a >= 0) ? 1 : 0;
    const uint64_t scale_mul = apply_scale ? host_gl_pow2((long long)s_a) : 1ULL;
    const uint64_t max_allowed = host_balanced_span_u64(la);
    dim3 blk(32, 8);
    dim3 grd(((Kp / 4) + 31) / 32, (Mp + 7) / 8);
    limb_split_padded_row_kernel<true><<<grd, blk>>>(d_a, dA, m, k, Mp, Kp, a_stride, la, apply_scale,
                                                     scale_mul, max_allowed, d_exc);
}

static inline void launch_split_tr_fused(const uint64_t* d_b, signed char* dB, int k, int n, int Kp, int Np,
                                         size_t b_stride, int lb, int s_b, uint32_t* d_exc) {
    const int apply_scale = (s_b >= 0) ? 1 : 0;
    const uint64_t scale_mul = apply_scale ? host_gl_pow2((long long)s_b) : 1ULL;
    const uint64_t max_allowed = host_balanced_span_u64(lb);
    dim3 blk(32, 8);
    dim3 grd((Np + 31) / 32, (Kp + 31) / 32);
    limb_split_padded_tr_kernel<true><<<grd, blk>>>(d_b, dB, k, n, Kp, Np, b_stride, lb, apply_scale,
                                                    scale_mul, max_allowed, d_exc);
}

// Dynamic-mode (fixed == 0) decomposition via d_res_a/d_res_b + h_maxabs.
static int decompose_both_padded_dyn(const uint64_t* d_a, int m, int k, int Mp, int Kp, int s_a,
                                     const uint64_t* d_b, int n, int Np, int s_b,
                                     signed char** dA_io, int* out_la, signed char** dB_io, int* out_lb) {
    cudaError_t e;
    long long *d_res_a = nullptr, *d_res_b = nullptr;
    unsigned long long* d_maxabs = nullptr;
    signed char *dA = nullptr, *dB = nullptr;
    size_t na = (size_t)m * k, nb = (size_t)k * n;
    size_t res_a_bytes = na * sizeof(long long), res_b_bytes = nb * sizeof(long long);
    size_t max_bytes = 2 * sizeof(unsigned long long);
    size_t a_stride = (size_t)Mp * Kp, b_stride = (size_t)Kp * Np;
    int la = 0, lb = 0;
    auto scrub_tmp = [&]() -> int {
        void* ps[3] = {d_res_a, d_res_b, d_maxabs};
        size_t bs[3] = {res_a_bytes, res_b_bytes, max_bytes};
        d_res_a = nullptr; d_res_b = nullptr; d_maxabs = nullptr;
        return zkml_ozaki_scrub_free_batch(ps, bs, 3);
    };
    auto fail = [&](int code) -> int {
        void* ps[5] = {d_res_a, d_res_b, d_maxabs, dA, dB};
        size_t bs[5] = {res_a_bytes, res_b_bytes, max_bytes, a_stride * (size_t)la, b_stride * (size_t)lb};
        zkml_ozaki_scrub_free_batch(ps, bs, 5);
        return code;
    };
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_res_a, res_a_bytes)) != cudaSuccess) return fail((int)e);
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_res_b, res_b_bytes)) != cudaSuccess) return fail((int)e);
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_maxabs, max_bytes)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMemsetAsync(d_maxabs, 0, max_bytes, cudaStreamLegacy)) != cudaSuccess) return fail((int)e);
    const int tpb = 256;
    const int ap_a = (s_a >= 0) ? 1 : 0, ap_b = (s_b >= 0) ? 1 : 0;
    const uint64_t mul_a = ap_a ? host_gl_pow2((long long)s_a) : 1ULL;
    const uint64_t mul_b = ap_b ? host_gl_pow2((long long)s_b) : 1ULL;
    residue_kernel<<<(((int)na + 1) / 2 + tpb - 1) / tpb, tpb>>>(d_a, d_res_a, d_maxabs, (int)na, ap_a, mul_a);
    residue_kernel<<<(((int)nb + 1) / 2 + tpb - 1) / tpb, tpb>>>(d_b, d_res_b, d_maxabs + 1, (int)nb, ap_b, mul_b);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    unsigned long long h_maxabs[2] = {0, 0};
    if ((e = cudaMemcpy(h_maxabs, d_maxabs, max_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail((int)e);
    la = balanced_limb_count_exact(h_maxabs[0]);
    lb = balanced_limb_count_exact(h_maxabs[1]);
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&dA, a_stride * (size_t)la)) != cudaSuccess) return fail((int)e);
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&dB, b_stride * (size_t)lb)) != cudaSuccess) return fail((int)e);
    launch_split_row_dyn(d_res_a, dA, m, k, Mp, Kp, a_stride, la);
    launch_split_tr_dyn(d_res_b, dB, k, n, Kp, Np, b_stride, lb);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    if (int src = scrub_tmp()) return fail(src);
    *dA_io = dA;
    *out_la = la;
    *dB_io = dB;
    *out_lb = lb;
    return 0;
}

// `fixed` != 0: fused residue + range-check + limb-split with zero d_res buffers
// and zero mid-call D2H sync; range violation still refuses with ZKML_OZAKI_FIXED_EXCEEDED.
extern "C" uint64_t* zkml_ozaki_gemm_recombine_resident_dev(const uint64_t* d_a, const uint64_t* d_b, int s_a,
                                                            int s_b, int m, int k, int n, int chunk, int fixed,
                                                            int* out_la, int* out_lb, int* rc) {
    if (rc) *rc = 0;
    int Mp = round_up_op(m, WMMA_M), Kp = round_up_op(k, WMMA_K), Np = round_up_op(n, WMMA_N);
    if (int crc = zkml_ozaki_entry_check(Kp)) {
        if (rc) *rc = crc;
        return nullptr;
    }
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    uint32_t* d_exc = nullptr;
    uint64_t* d_out = nullptr;
    int la = 0, lb = 0;
    size_t nC = 0;
    cudaError_t e;
    const size_t aPlane = (size_t)Mp * Kp, bPlane = (size_t)Kp * Np;

    auto fail = [&](int code) -> uint64_t* {
        void* ps[5] = {dA, dB, dC, d_exc, d_out};
        size_t bs[5] = {aPlane * (size_t)la, bPlane * (size_t)lb, nC, sizeof(uint32_t),
                        (size_t)m * n * sizeof(uint64_t)};
        zkml_ozaki_scrub_free_batch(ps, bs, 5);
        if (rc) *rc = code;
        return nullptr;
    };

    if (fixed != 0) {
        la = fixed_limbs_for(s_a);
        lb = fixed_limbs_for(s_b);
        if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&dA, aPlane * (size_t)la)) != cudaSuccess)
            return fail((int)e);
        if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&dB, bPlane * (size_t)lb)) != cudaSuccess)
            return fail((int)e);
        if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&d_exc, sizeof(uint32_t))) != cudaSuccess)
            return fail((int)e);
        if ((e = cudaMemsetAsync(d_exc, 0, sizeof(uint32_t), cudaStreamLegacy)) != cudaSuccess)
            return fail((int)e);
        launch_split_row_fused(d_a, dA, m, k, Mp, Kp, aPlane, la, s_a, d_exc);
        launch_split_tr_fused(d_b, dB, k, n, Kp, Np, bPlane, lb, s_b, d_exc);
        if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    } else {
        int drc = decompose_both_padded_dyn(d_a, m, k, Mp, Kp, s_a, d_b, n, Np, s_b, &dA, &la, &dB, &lb);
        if (drc != 0) return fail(drc);
    }

    const int n_pairs = la * lb;
    if (n_pairs < 1 || n_pairs > OZ_MAX_PAIRS) return fail(-11);

    // G-7: batch ONLY in fixed-limb mode (fixed != 0) with overflow-safe M_eff = la * Mp <= INT_MAX.
    // Dynamic mode (fixed == 0) reads data-dependent la/lb and stays on the per-pair path.
    const bool use_batched = (fixed != 0) && ((long long)la * (long long)Mp <= (long long)INT_MAX);

    // Precompute all pair multipliers on host (public scales & limb counts; <= 81 entries).
    const int sca = (s_a >= 0) ? s_a : 0;
    const int scb = (s_b >= 0) ? s_b : 0;
    const int unscale_exp = -(sca + scb);
    uint64_t h_mult[OZ_MAX_PAIRS];
    uint64_t pow_sum[18];
    for (int s = 0; s <= la + lb - 2; ++s) {
        pow_sum[s] = host_gl_pow2(8LL * s + (long long)unscale_exp);
    }
    if (use_batched) {
        // Permuted (j * la + i) plane order matching M_eff = la * Mp strided-batched slabs.
        // Failing control (G-8): plant_bad_perm restores old i*lb+j indexing on rectangular (la != lb).
        const bool bad_perm = (g_oz_plant_bad_perm.load() != 0);
        for (int j = 0; j < lb; ++j)
            for (int i = 0; i < la; ++i) {
                const int p = j * la + i;
                h_mult[p] = bad_perm ? pow_sum[(p / lb) + (p % lb)] : pow_sum[i + j];
            }
    } else {
        for (int i = 0; i < la; ++i)
            for (int j = 0; j < lb; ++j)
                h_mult[i * lb + j] = pow_sum[i + j];
    }

    size_t cPlane = (size_t)Mp * Np, plane_bytes = cPlane * sizeof(int32_t);
    if (chunk <= 0) {
        size_t fit = plane_bytes ? (ZKML_OZAKI_OP_CHUNK_BUDGET / plane_bytes) : (size_t)n_pairs;
        chunk = (int)(fit < 1 ? 1 : (fit > (size_t)n_pairs ? (size_t)n_pairs : fit));
    } else if (chunk > n_pairs) {
        chunk = n_pairs;
    }
    nC = plane_bytes * (size_t)chunk;
    if ((e = (cudaError_t)zkml_ozaki_pool_alloc((void**)&dC, nC)) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&d_out, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    int oz_poison = -1;
    const int pz_ov = g_oz_poison_override.load();
    if (pz_ov >= -1) {
        oz_poison = pz_ov;
    } else if (const char* pz = getenv("ZKML_OZAKI_POISON")) {
        static int armed = 0;
        if (!armed++) fprintf(stderr, "[OZAKI-POISON] fills %d\n", armed);
        oz_poison = (int)strtol(pz, nullptr, 16) & 0xff;
    }
    if (oz_poison >= 0) {
        if ((e = cudaMemsetAsync(d_out, oz_poison, (size_t)m * n * sizeof(uint64_t),
                                 cudaStreamLegacy)) != cudaSuccess)
            return fail((int)e);
    }

    const bool use_vec4 = (((uint32_t)n & 3u) == 0u) && (((uint32_t)Np & 3u) == 0u);
    const dim3 rblk(32, 8);
    const dim3 rgrd_vec4((((uint32_t)n >> 2) + 31u) / 32u, ((uint32_t)m + 7u) / 8u);
    const dim3 rgrd_scal(((uint32_t)n + 31u) / 32u, ((uint32_t)m + 7u) / 8u);
    const uint64_t pow2_31 = 1ULL << 31;

    // G-8: fill dC with poison byte under Arm P / ZKML_OZAKI_POISON so any unwritten plane fails recombine.
    auto poison_dC = [&](int cnt) -> cudaError_t {
        if (oz_poison < 0) return cudaSuccess;
        return cudaMemsetAsync(dC, oz_poison, (size_t)cnt * plane_bytes, cudaStreamLegacy);
    };
    auto recombine_chunk = [&](int base_idx, int cnt, bool accum) -> cudaError_t {
        OzMultParam mp{};
        uint64_t sum_m = 0;
        for (int t = 0; t < cnt; ++t) {
            uint64_t mv = h_mult[base_idx + t];
            mp.mlo[t] = (uint32_t)mv;
            mp.mhi[t] = (uint32_t)(mv >> 32);
            sum_m = host_gl_add(sum_m, mv);
        }
        mp.bias = host_gl_mul(sum_m, pow2_31);
        if (use_vec4) {
            if (!accum) {
                op_recombine_vec4_kernel<false><<<rgrd_vec4, rblk>>>(dC, mp, d_out, cnt, (uint32_t)m,
                                                                     (uint32_t)n, cPlane, (uint32_t)Np);
            } else {
                op_recombine_vec4_kernel<true><<<rgrd_vec4, rblk>>>(dC, mp, d_out, cnt, (uint32_t)m,
                                                                    (uint32_t)n, cPlane, (uint32_t)Np);
            }
        } else {
            if (!accum) {
                op_recombine_scalar_kernel<false><<<rgrd_scal, rblk>>>(dC, mp, d_out, cnt, (uint32_t)m,
                                                                       (uint32_t)n, cPlane, (uint32_t)Np);
            } else {
                op_recombine_scalar_kernel<true><<<rgrd_scal, rblk>>>(dC, mp, d_out, cnt, (uint32_t)m,
                                                                      (uint32_t)n, cPlane, (uint32_t)Np);
            }
        }
        return cudaGetLastError();
    };

    if (use_batched && chunk >= la) {
        const int nb_chunk = chunk / la;
        for (int j0 = 0; j0 < lb; j0 += nb_chunk) {
            const int nb = (lb - j0 < nb_chunk) ? (lb - j0) : nb_chunk;
            const int cnt = nb * la;
            if ((e = poison_dC(cnt)) != cudaSuccess) return fail((int)e);
            int grc = zkml_ozaki_i8_gemm_strided_batched_on(dA, dB + (size_t)j0 * bPlane, dC, la, Mp,
                                                            Np, Kp, nb, /*b_col_major=*/1,
                                                            (cudaStream_t)0);
            if (grc != 0) return fail(grc);
            if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
            if ((e = recombine_chunk(j0 * la, cnt, j0 != 0)) != cudaSuccess) return fail((int)e);
        }
    } else if (use_batched) {
        // chunk < la: split each chunk into contiguous (j, i0..i0+li) slabs using the same M_eff path.
        for (int base = 0; base < n_pairs; base += chunk) {
            const int cnt = (n_pairs - base < chunk) ? (n_pairs - base) : chunk;
            if ((e = poison_dC(cnt)) != cudaSuccess) return fail((int)e);
            int t = 0;
            while (t < cnt) {
                const int p = base + t;
                const int j = p / la;
                const int i0 = p % la;
                const int li = std::min(cnt - t, la - i0);
                int grc = zkml_ozaki_i8_gemm_strided_batched_on(
                    dA + (size_t)i0 * aPlane, dB + (size_t)j * bPlane, dC + (size_t)t * cPlane, li,
                    Mp, Np, Kp, /*nb=*/1, /*b_col_major=*/1, (cudaStream_t)0);
                if (grc != 0) return fail(grc);
                t += li;
            }
            if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
            if ((e = recombine_chunk(base, cnt, base != 0)) != cudaSuccess) return fail((int)e);
        }
    } else {
        for (int base = 0; base < n_pairs; base += chunk) {
            const int cnt = (n_pairs - base < chunk) ? (n_pairs - base) : chunk;
            if ((e = poison_dC(cnt)) != cudaSuccess) return fail((int)e);
            for (int t = 0; t < cnt; t++) {
                int p = base + t;
                int grc = zkml_ozaki_i8_gemm(dA + (size_t)(p / lb) * aPlane, dB + (size_t)(p % lb) * bPlane,
                                             dC + (size_t)t * cPlane, Mp, Np, Kp, /*b_col_major=*/1);
                if (grc != 0) return fail(grc);
            }
            if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
            if ((e = recombine_chunk(base, cnt, base != 0)) != cudaSuccess) return fail((int)e);
        }
    }

    uint32_t h_exc = 0u;
    if (d_exc != nullptr) {
        if ((e = cudaMemcpy(&h_exc, d_exc, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess)
            return fail((int)e);
    }

    void* ps[4] = {dA, dB, dC, d_exc};
    size_t bs[4] = {aPlane * (size_t)la, bPlane * (size_t)lb, nC, sizeof(uint32_t)};
    dA = nullptr; dB = nullptr; dC = nullptr; d_exc = nullptr;
    int s_rc = zkml_ozaki_scrub_free_batch(ps, bs, 4);
    if (s_rc != 0) {
        zkml_ozaki_scrub_free(d_out, (size_t)m * n * sizeof(uint64_t));
        if (rc) *rc = s_rc;
        return nullptr;
    }
    if (h_exc != 0u) {
        zkml_ozaki_scrub_free(d_out, (size_t)m * n * sizeof(uint64_t));
        if (rc) *rc = ZKML_OZAKI_FIXED_EXCEEDED;
        return nullptr;
    }
    if (out_la) *out_la = la;
    if (out_lb) *out_lb = lb;
    return d_out;
}
