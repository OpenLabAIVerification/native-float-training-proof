// Constant-flow masked cross-entropy gradient and shifted/masked target one-hot
// builder for Llama Nano 8M (V = 4096, general S x V) over canonical Goldilocks.
//
// Author: Deepak Buddha
//
// Design invariants (TV_M1_SPRINT_SPEC.md sections 2.3(g), 3.0, 3.4):
// 1. Canonical Goldilocks output: every written word is strictly < GL_P.
// 2. Constant-flow SASS taint: zero branches predicated on secret registers
//    (probs, tgt, token_ids, mask) and zero LDL/STL of secret words.
// 3. Position S - 1 is unconditionally masked by the causal next-token shift
//    in tv_tgt_shift_dev (PIN_TGT_LAST_MASK).
// 4. All-masked batches (N = 0, inv_n = 0) produce exact zeros without div-by-0.
// 5. Compatible both standalone (nvcc -O3 -std=c++17 -arch=sm_90) and under
//    build.rs (--pre-include=cuda/devpool.h).

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace tv_ce {

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint64_t GL_EPS = 0xFFFFFFFFULL;
static constexpr int TPB = 256;
static constexpr uint32_t MAX_BLOCKS = 65535u;

// Constant-flow select: returns a when cond01 == 1, b when cond01 == 0.
static __device__ __forceinline__ uint64_t sel_u64(uint64_t cond01, uint64_t a, uint64_t b) {
    uint64_t m = 0ULL - cond01;
    return (a & m) | (b & ~m);
}

// Constant-flow inequality (x != y) -> {0, 1}, zero branches, zero ISETP.
static __device__ __forceinline__ uint64_t cf_ne_u64(uint64_t x, uint64_t y) {
    uint64_t d = x ^ y;
    d |= d >> 32;
    uint32_t w = (uint32_t)d;
    return (uint64_t)((w | (0u - w)) >> 31);
}

// Constant-flow equality (x == y) -> {0, 1}, zero branches, zero ISETP.
static __device__ __forceinline__ uint64_t cf_eq_u64(uint64_t x, uint64_t y) {
    return 1ULL ^ cf_ne_u64(x, y);  // PIN_CE_EQ
}

// Constant-flow unsigned less-than (a < b) -> {0, 1} via PTX carry chain.
static __device__ __forceinline__ uint64_t cf_lt_u64(uint64_t a, uint64_t b) {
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

// Constant-flow canonical Goldilocks subtract (a, b < GL_P -> result < GL_P).
// Zero ISETP, zero BRA.
static __device__ __forceinline__ uint64_t gl_sub_cf(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 d0, d1, brw;\n\t"
        "sub.cc.u32  d0, %2, %4;\n\t"
        "subc.cc.u32 d1, %3, %5;\n\t"
        "subc.u32    brw, 0, 0;\n\t"
        "sub.cc.u32  %0, d0, brw;\n\t"  // PIN_CE_SUB_BRW
        "subc.u32    %1, d1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
    return ((uint64_t)r1 << 32) | (uint64_t)r0;
#else
    uint64_t d = a - b;
    uint64_t brw = (a < b) ? GL_EPS : 0ULL;
    return d - brw;
#endif
}

// Constant-flow canonical Goldilocks multiply (a, b < GL_P -> result < GL_P).
// Exact FMA carry chain with zero ISETP and zero BRA.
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
        "sub.cc.u32     %0, %0, np0;\n\t"  // PIN_CE_MUL_RED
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
    return (uint64_t)(prod % (unsigned __int128)GL_P);
#endif
}

// Reduce an arbitrary u64 into canonical [0, GL_P) in constant flow.
static __device__ __forceinline__ uint64_t gl_canon_cf(uint64_t x) {
    uint64_t ge = 1ULL ^ cf_lt_u64(x, GL_P);
    return sel_u64(ge, x - GL_P, x);  // PIN_CE_CANON
}

static __device__ __forceinline__ uint32_t warp_or_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static inline uint32_t blocks_for(uint64_t n) {
    uint64_t b = (n + (uint64_t)TPB - 1ULL) / (uint64_t)TPB;
    if (b < 1ULL) b = 1ULL;
    if (b > (uint64_t)MAX_BLOCKS) b = (uint64_t)MAX_BLOCKS;
    return (uint32_t)b;
}

// 2D launch over a rows x cols matrix: x walks columns, y walks rows, both grid-stride.
// Works for any cols with no device-side division (a u64 idx / cols is a __udiv64 call).
static inline void launch_2d(uint64_t rows, uint64_t cols, dim3* grid, dim3* block) {
    uint32_t bx = (uint32_t)TPB;
    while (bx > 32u && (uint64_t)(bx >> 1) >= cols) bx >>= 1;
    const uint32_t by = (uint32_t)TPB / bx;
    uint64_t gx = (cols + bx - 1ULL) / bx;
    uint64_t gy = (rows + by - 1ULL) / by;
    if (gx > (uint64_t)MAX_BLOCKS) gx = (uint64_t)MAX_BLOCKS;
    if (gy > (uint64_t)MAX_BLOCKS) gy = (uint64_t)MAX_BLOCKS;
    *grid = dim3((uint32_t)gx, (uint32_t)gy, 1u);
    *block = dim3(bx, by, 1u);
}

// Constant-flow masked CE gradient:
//   out[r, c] = mask[r] * inv_n * (p[r, c] - one_scale * tgt[r, c]) mod GL_P
// All loop bounds and array indices are public (blockIdx, threadIdx, rows, cols).
// Zero branches depend on p, tgt, or mask.
static __global__ void ce_grad_kernel(
    const uint64_t* __restrict__ probs,
    const uint64_t* __restrict__ tgt,
    const uint64_t* __restrict__ mask,
    uint64_t inv_n,
    uint64_t one_scale,
    uint64_t rows,
    uint64_t cols,
    uint64_t* __restrict__ out
) {
    const uint64_t c0 = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t c_stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    const uint64_t r_stride = (uint64_t)gridDim.y * (uint64_t)blockDim.y;
    const uint64_t inv_n_c = gl_canon_cf(inv_n);
    const uint64_t one_c = gl_canon_cf(one_scale);
    for (uint64_t r = (uint64_t)blockIdx.y * (uint64_t)blockDim.y + (uint64_t)threadIdx.y;
         r < rows;
         r += r_stride) {
        const uint64_t m = gl_canon_cf(mask[r]);
        const uint64_t row_scale = gl_mul_cf(m, inv_n_c);    // PIN_CE_MASK_INVN
        const uint64_t base = r * cols;
        for (uint64_t c = c0; c < cols; c += c_stride) {
            const uint64_t idx = base + c;
            const uint64_t p = gl_canon_cf(probs[idx]);
            const uint64_t t = gl_canon_cf(tgt[idx]);
            const uint64_t scaled_t = gl_mul_cf(one_c, t);   // PIN_CE_ONE_SCALE
            const uint64_t diff = gl_sub_cf(p, scaled_t);    // PIN_CE_SUB
            out[idx] = gl_mul_cf(row_scale, diff);           // PIN_CE_OUT
        }
    }
}

// Constant-flow shifted/masked target one-hot builder:
//   For r < rows - 1:
//     eff_mask[r] = mask[r] (validated in {0, 1})
//     tgt[r, c]   = (ids[r + 1] == c) & eff_mask[r]
//   For r == rows - 1:
//     eff_mask[rows - 1] = 0
//     tgt[rows - 1, c]   = 0
// Note: every thread scans its own public (r, c) coordinate; no secret-indexed
// scatter write exists anywhere. Error bits: 1 = token id >= cols, 2 = mask > 1.
static __global__ void tgt_shift_mask_kernel(
    const uint64_t* __restrict__ ids,
    const uint64_t* __restrict__ mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t* __restrict__ eff_mask_out,
    uint32_t* __restrict__ err_out
) {
    uint32_t bad = 0u;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t r = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         r < rows;
         r += stride) {
        const uint64_t tok = ids[r];
        const uint64_t tok_ok = cf_lt_u64(tok, cols);
        bad |= (uint32_t)(1ULL ^ tok_ok) * 1u;               // PIN_TGT_VOCAB_CHK
        const uint64_t m = mask[r];
        const uint64_t m_ok = cf_lt_u64(m, 2ULL);
        bad |= (uint32_t)(1ULL ^ m_ok) * 2u;                 // PIN_TGT_MASK_BOOL
        // Public index check: position rows - 1 is ALWAYS masked by causal shift.
        const uint64_t not_last = (r + 1ULL < rows) ? 1ULL : 0ULL;  // PIN_TGT_LAST_MASK
        eff_mask_out[r] = sel_u64(not_last, m & 1ULL, 0ULL);
    }
    uint32_t w = warp_or_u32(bad);
    if ((threadIdx.x & 31) == 0 && err_out != nullptr) {
        atomicOr(err_out, w);
    }
}

static __global__ void tgt_shift_onehot_kernel(
    const uint64_t* __restrict__ ids,
    const uint64_t* __restrict__ eff_mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t* __restrict__ tgt_out
) {
    const uint64_t c0 = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t c_stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    const uint64_t r_stride = (uint64_t)gridDim.y * (uint64_t)blockDim.y;
    for (uint64_t r = (uint64_t)blockIdx.y * (uint64_t)blockDim.y + (uint64_t)threadIdx.y;
         r < rows;
         r += r_stride) {
        // Public row check: shifted source index is r + 1 when r + 1 < rows, else 0.
        const uint64_t has_next = (r + 1ULL < rows) ? 1ULL : 0ULL;  // PIN_TGT_SHIFT_IDX
        const uint64_t src_r = has_next ? (r + 1ULL) : 0ULL;
        const uint64_t tok = ids[src_r];
        const uint64_t m = eff_mask[r] & has_next;
        const uint64_t base = r * cols;
        for (uint64_t c = c0; c < cols; c += c_stride) {
            const uint64_t hit = cf_eq_u64(tok, c);
            tgt_out[base + c] = hit & m;                     // PIN_TGT_OUT
        }
    }
}

}  // namespace tv_ce

extern "C" int tv_ce_grad_clear_error(void) {
    return (int)cudaGetLastError();
}

// Write masked CE gradient into caller-allocated device buffer d_out (rows * cols u64).
// Does not synchronize unless caller synchronizes stream. Returns 0 on launch success.
extern "C" int tv_ce_grad_into_dev(
    const uint64_t* d_probs,
    const uint64_t* d_tgt,
    const uint64_t* d_mask,
    uint64_t inv_n,
    uint64_t one_scale,
    uint64_t rows,
    uint64_t cols,
    uint64_t* d_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_probs || !d_tgt || !d_mask || !d_out) return -10;
    if (rows == 0 || cols == 0) return -20;
    if (rows > 0xFFFFFFFFULL || cols > 0xFFFFFFFFULL) return -21;
    if (inv_n >= tv_ce::GL_P || one_scale >= tv_ce::GL_P) return -22;
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid, block;
    tv_ce::launch_2d(rows, cols, &grid, &block);
    tv_ce::ce_grad_kernel<<<grid, block, 0, st>>>(
        d_probs, d_tgt, d_mask, inv_n, one_scale, rows, cols, d_out
    );
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : (int)e;
}

// Allocate fresh device buffer *d_out (rows * cols u64), compute masked CE gradient,
// synchronize stream, and return 0 on success. Caller owns *d_out (free via cudaFree / zkml_gl2_free).
extern "C" int tv_ce_grad_dev(
    const uint64_t* d_probs,
    const uint64_t* d_tgt,
    const uint64_t* d_mask,
    uint64_t inv_n,
    uint64_t one_scale,
    uint64_t rows,
    uint64_t cols,
    uint64_t** d_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_out) return -10;
    *d_out = nullptr;
    if (!d_probs || !d_tgt || !d_mask) return -10;
    if (rows == 0 || cols == 0) return -20;
    if (rows > 0xFFFFFFFFULL || cols > 0xFFFFFFFFULL) return -21;
    if (inv_n >= tv_ce::GL_P || one_scale >= tv_ce::GL_P) return -22;
    const size_t bytes = (size_t)(rows * cols) * sizeof(uint64_t);
    uint64_t* out = nullptr;
    cudaError_t e = cudaMalloc(&out, bytes);
    if (e != cudaSuccess) return (int)e;
    int rc = tv_ce_grad_into_dev(d_probs, d_tgt, d_mask, inv_n, one_scale, rows, cols, out, stream);
    if (rc != 0) {
        cudaFree(out);
        return rc;
    }
    cudaStream_t st = (cudaStream_t)stream;
    e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        cudaFree(out);
        return (int)e;
    }
    *d_out = out;
    return 0;
}

// Write shifted/masked target one-hot (rows * cols u64) and effective row mask (rows u64)
// into caller-allocated device buffers. d_err_out must be zero-initialized before call (or nullptr).
extern "C" int tv_tgt_shift_into_dev(
    const uint64_t* d_ids,
    const uint64_t* d_mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t* d_tgt_out,
    uint64_t* d_eff_mask_out,
    uint32_t* d_err_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_ids || !d_mask || !d_tgt_out || !d_eff_mask_out) return -10;
    if (rows == 0 || cols == 0) return -20;
    if (rows > 0xFFFFFFFFULL || cols > 0xFFFFFFFFULL) return -21;
    cudaStream_t st = (cudaStream_t)stream;
    tv_ce::tgt_shift_mask_kernel<<<tv_ce::blocks_for(rows), tv_ce::TPB, 0, st>>>(
        d_ids, d_mask, rows, cols, d_eff_mask_out, d_err_out
    );
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    dim3 grid, block;
    tv_ce::launch_2d(rows, cols, &grid, &block);
    tv_ce::tgt_shift_onehot_kernel<<<grid, block, 0, st>>>(
        d_ids, d_eff_mask_out, rows, cols, d_tgt_out
    );
    e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : (int)e;
}

// Allocating resident wrapper for tv_tgt_shift_into_dev. Synchronizes stream and checks
// range/boolean error flag (-23 if any token id >= cols or mask > 1).
extern "C" int tv_tgt_shift_dev(
    const uint64_t* d_ids,
    const uint64_t* d_mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t** d_tgt_out,
    uint64_t** d_eff_mask_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_tgt_out || !d_eff_mask_out) return -10;
    *d_tgt_out = nullptr;
    *d_eff_mask_out = nullptr;
    if (!d_ids || !d_mask) return -10;
    if (rows == 0 || cols == 0) return -20;
    if (rows > 0xFFFFFFFFULL || cols > 0xFFFFFFFFULL) return -21;

    uint64_t* d_tgt = nullptr;
    uint64_t* d_em = nullptr;
    uint32_t* d_err = nullptr;
    cudaError_t e;
    auto fail = [&](int code) -> int {
        if (d_tgt) cudaFree(d_tgt);
        if (d_em) cudaFree(d_em);
        if (d_err) cudaFree(d_err);
        return code;
    };
    if ((e = cudaMalloc(&d_tgt, (size_t)(rows * cols) * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&d_em, (size_t)rows * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&d_err, sizeof(uint32_t))) != cudaSuccess) return fail((int)e);
    cudaStream_t st = (cudaStream_t)stream;
    if ((e = cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st)) != cudaSuccess) return fail((int)e);
    int rc = tv_tgt_shift_into_dev(d_ids, d_mask, rows, cols, d_tgt, d_em, d_err, stream);
    if (rc != 0) return fail(rc);
    uint32_t h_err = 0u;
    if ((e = cudaMemcpyAsync(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, st)) != cudaSuccess) {
        return fail((int)e);
    }
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return fail((int)e);
    cudaFree(d_err);
    d_err = nullptr;
    if (h_err != 0u) return fail(-23);
    *d_tgt_out = d_tgt;
    *d_eff_mask_out = d_em;
    return 0;
}
