// Training verification (Lane 3): constant-flow RoPE VJP (inverse rotation R^T)
// on device-resident canonical Goldilocks tensors (sm_90, DEC-62: branch 0, index 0).
// Author: Deepak Buddha
//
// Forward RoPE (cuda/rope_apply.cu):
//   Y[row, j] = C[row, j] * X[row, j] + S[row, j] * X[row, j ^ 1]
//
// RoPE VJP (R^T, matches zkml_reduction::stark::attn::backward_ext::swap_lsb):
//   grad_X[row, j] = C[row, j] * grad_Y[row, j] + S[row, j ^ 1] * grad_Y[row, j ^ 1]
//
// Since cols = 2^n_dim_vars >= 2 is even, row * cols has bit 0 equal to 0, so
// (row * cols + j) ^ 1 == row * cols + (j ^ 1) directly with zero division.
//
// DEC-62 compliance:
//   - Secret input: grad_Y. Public inputs: C, S, rows, cols.
//   - All addresses (k and k ^ 1) depend strictly on public thread index.
//   - Zero secret-predicated branches, zero ISETP, zero LDL/STL of secret words.
//   - Canonical Goldilocks outputs (< GL_P) via PTX borrow-chain arithmetic.
//   - Standalone-compilable (no external headers beyond CUDA runtime and cstdint).

#include <cuda_runtime.h>
#include <cstdint>

namespace tv_rope_vjp {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t GL_EPS = 0xFFFFFFFFULL;
constexpr int TPB = 256;

// Constant-flow canonical Goldilocks multiply (PTX carry chain, 0 ISETP, 0 branches).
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
    if (lo < hi_hi) t0 -= GL_EPS;
    uint64_t t1 = hi_lo * GL_EPS;
    uint64_t r = t0 + t1;
    if (r < t0) r += GL_EPS;
    return (r >= GL_P) ? (r - GL_P) : r;
#endif
}

// Constant-flow canonical Goldilocks add (PTX borrow chain, 0 ISETP, 0 branches).
// Precondition: a < GL_P, b < GL_P. Postcondition: (a + b) mod GL_P < GL_P.
static __device__ __forceinline__ uint64_t gl_add_cf(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint32_t r0, r1;
    asm(
        "{\n\t"
        ".reg .u32 np0, np1, brw;\n\t"
        "sub.cc.u32  np0, 1, %4;\n\t"
        "subc.u32    np1, 0xffffffff, %5;\n\t"
        "sub.cc.u32  %0, %2, np0;\n\t"
        "subc.cc.u32 %1, %3, np1;\n\t"
        "subc.u32    brw, 0, 0;\n\t"
        "sub.cc.u32  %0, %0, brw;\n\t"
        "subc.u32    %1, %1, 0;\n\t"
        "}\n\t"
        : "=&r"(r0), "=&r"(r1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
    return ((uint64_t)r1 << 32) | (uint64_t)r0;
#else
    uint64_t np = GL_P - b;
    uint64_t r = a - np;
    return (a < np) ? (r - GL_EPS) : r;
#endif
}

static __global__ void rope_vjp_cf_kernel(const uint64_t* __restrict__ c,
                                          const uint64_t* __restrict__ s,
                                          const uint64_t* __restrict__ grad_y,
                                          size_t total,
                                          uint64_t* __restrict__ grad_x) {
    size_t k = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (k >= total) return;
    size_t sw = k ^ 1ULL;                             // PIN_ROPE_VJP_SWAP
    uint64_t tc = gl_mul_cf(c[k], grad_y[k]);         // PIN_ROPE_VJP_TERM_C
    uint64_t ts = gl_mul_cf(s[sw], grad_y[sw]);       // PIN_ROPE_VJP_TERM_S
    grad_x[k] = gl_add_cf(tc, ts);                    // PIN_ROPE_VJP_ADD
}

}  // namespace tv_rope_vjp

// Enqueue-only device entry: writes d_grad_x (rows*cols canonical u64) on stream st.
// Requires cols >= 2 and cols even (paired RoPE layout). Returns 0 on success.
extern "C" int zkml_tv_rope_vjp_dev(const uint64_t* d_c, const uint64_t* d_s,
                                    const uint64_t* d_grad_y, size_t rows, size_t cols,
                                    uint64_t* d_grad_x, cudaStream_t st) {
    (void)cudaGetLastError();
    if (d_c == nullptr || d_s == nullptr || d_grad_y == nullptr || d_grad_x == nullptr) return -1;
    if (rows == 0 || cols < 2 || (cols & 1ULL) != 0ULL) return -2;
    size_t total = rows * cols;
    size_t grid = (total + tv_rope_vjp::TPB - 1) / tv_rope_vjp::TPB;
    if (grid > 2147483647ULL) return -3;
    tv_rope_vjp::rope_vjp_cf_kernel<<<(unsigned)grid, tv_rope_vjp::TPB, 0, st>>>(
        d_c, d_s, d_grad_y, total, d_grad_x);
    return (int)cudaGetLastError();
}

// Allocating device entry (syncs): allocates fresh d_grad_x of rows*cols u64.
extern "C" uint64_t* zkml_tv_rope_vjp_alloc(const uint64_t* d_c, const uint64_t* d_s,
                                            const uint64_t* d_grad_y, size_t rows, size_t cols,
                                            int* rc) {
    if (rc) *rc = 0;
    if (d_c == nullptr || d_s == nullptr || d_grad_y == nullptr || rows == 0 || cols < 2 || (cols & 1ULL) != 0ULL) {
        if (rc) *rc = -2;
        return nullptr;
    }
    size_t total = rows * cols;
    uint64_t* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_out, total * sizeof(uint64_t));
    if (e != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int lrc = zkml_tv_rope_vjp_dev(d_c, d_s, d_grad_y, rows, cols, d_out, nullptr);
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
