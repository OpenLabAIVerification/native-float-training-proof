// GPU-residency: attention's NON-SPINE, non-GEMM witness ops on device.
//
// These are the pieces of the faithful attention prove chain that sit AROUND the
// GEMM spine and the exp table-recombine (cuda/wide_exp.cu): the √d score scale,
// the softmax row-sum (denominator), the softmax division/requant to the
// probability-normalized output, and the softmax-backward per-row dot ⟨p,grad_p⟩.
// All are pure integer / Goldilocks-field arithmetic — NO float in any kernel
// (the only transcendental, libm exp, lives in wide_exp.cu's host-built tables).
// So they port bit-for-bit from their CPU references:
//
//   √d scale          -> stark/attn/faithful_ext.rs (scaled = scores·2^-½ + mask)
//   softmax rowsum     -> stark/attn/faithful_ext.rs (Σⱼ exp_int, u128 accumulate)
//   softmax requant    -> stark/requant_ext.rs (round_div_i128 witness q,rem)
//   dsoftmax rowdot    -> stark/train/ext.rs (dot[r]=Σ_c p·grad_p, Goldilocks)
//
// Operands are CANONICAL u64 Goldilocks (arkworks into_bigint().0[0]), same
// convention as cuda/goldilocks_ntt.cu / rope_apply.cu; gl_mul/gl_add take and
// return canonical u64. Validated bit-exact against the CPU by the pure-Rust
// kernel-model gates in src/resident/attn/ops.rs (default build) and, on the box,
// by FFI round-trip gates (feature cuda_kernels) in src/gpu_ntt.rs.

#include <cstdint>
#include <cuda_runtime.h>
#include "goldilocks.cuh"

typedef unsigned __int128 u128;

// ── √d scale: affine y = x·c + mask over Goldilocks ────────────────────────
// One thread per element. c is the scalar field constant 2^-½ (= pow2(-half)),
// passed canonical-u64 from the host (no transcendental on device). mask is the
// public causal-mask field matrix (additive, 0 or a large negative dyadic).
static __global__ void gl_affine_kernel(const uint64_t* __restrict__ x, uint64_t c,
                                        const uint64_t* __restrict__ mask, long long n,
                                        uint64_t* __restrict__ y) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    y[k] = gl_add(gl_mul(x[k], c), mask[k]);
}

__device__ __forceinline__ void add_u64_to_u128(uint64_t& lo, uint64_t& hi, uint64_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("add.cc.u64  %0, %0, %2;\n\t"
        "addc.u64    %1, %1, 0;\n\t"
        : "+l"(lo), "+l"(hi) : "l"(x));
#else
    uint64_t s = lo + x;
    hi += (s < lo) ? 1ull : 0ull;
    lo = s;
#endif
}

__device__ __forceinline__ void add_u128(uint64_t& lo, uint64_t& hi, uint64_t blo, uint64_t bhi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("add.cc.u64  %0, %0, %2;\n\t"
        "addc.u64    %1, %1, %3;\n\t"
        : "+l"(lo), "+l"(hi) : "l"(blo), "l"(bhi));
#else
    uint64_t s = lo + blo;
    uint64_t c = (s < lo) ? 1ull : 0ull;
    lo = s;
    hi = hi + bhi + c;
#endif
}

static __device__ __forceinline__ ulonglong2 ld_nc_v2_u64(const ulonglong2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ulonglong2 v;
    asm("ld.global.nc.L1::no_allocate.v2.u64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

// ── softmax rowsum: per-row Σ exp_int, exact u128 accumulate ───────────────
// Split-K over (rows, tiles) to saturate 132 H100 SMs when rows is small (e.g. 16),
// with streaming 128-bit loads and PTX carry-chain u128 adds (zero float, constant-flow).
static __global__ __launch_bounds__(256) void softmax_rowsum_kernel(
    const uint64_t* __restrict__ exp, int rows, int cols, int tiles,
    uint64_t* __restrict__ out_lo, uint64_t* __restrict__ out_hi) {
    const int r = blockIdx.x;
    const int tile = blockIdx.y;
    if (r >= rows || tile >= tiles) return;
    const int tid = threadIdx.x;
    const uint64_t* row = exp + (size_t)r * cols;
    uint64_t lo = 0ull, hi = 0ull;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int nvec = cols >> 1;
        const int c_beg = (int)(((long long)tile * nvec) / tiles);
        const int c_end = (int)(((long long)(tile + 1) * nvec) / tiles);
        const ulonglong2* row2 = (const ulonglong2*)row;
        for (int c = c_beg + tid; c < c_end; c += 256) {
            const ulonglong2 v = ld_nc_v2_u64(row2 + c);
            add_u64_to_u128(lo, hi, (uint64_t)v.x);
            add_u64_to_u128(lo, hi, (uint64_t)v.y);
        }
        if ((cols & 1) && tile == 0 && tid == 0) add_u64_to_u128(lo, hi, row[cols - 1]);
    } else {
        const int c_beg = (int)(((long long)tile * cols) / tiles);
        const int c_end = (int)(((long long)(tile + 1) * cols) / tiles);
        for (int c = c_beg + tid; c < c_end; c += 256) add_u64_to_u128(lo, hi, row[c]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t olo = __shfl_down_sync(0xFFFFFFFFu, lo, off);
        const uint64_t ohi = __shfl_down_sync(0xFFFFFFFFu, hi, off);
        add_u128(lo, hi, olo, ohi);
    }
    __shared__ uint64_t sh_lo[8], sh_hi[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        sh_lo[wid] = lo;
        sh_hi[wid] = hi;
    }
    __syncthreads();
    if (wid == 0) {
        lo = (lane < 8) ? sh_lo[lane] : 0ull;
        hi = (lane < 8) ? sh_hi[lane] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t olo = __shfl_down_sync(0xFFFFFFFFu, lo, off);
            const uint64_t ohi = __shfl_down_sync(0xFFFFFFFFu, hi, off);
            add_u128(lo, hi, olo, ohi);
        }
        if (lane == 0) {
            const size_t dst = (size_t)r * tiles + tile;
            out_lo[dst] = lo;
            out_hi[dst] = hi;
        }
    }
}

static __global__ __launch_bounds__(32) void softmax_rowsum_reduce_kernel(
    const uint64_t* __restrict__ part_lo, const uint64_t* __restrict__ part_hi,
    int rows, int tiles, uint64_t* __restrict__ out_lo, uint64_t* __restrict__ out_hi) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const size_t base = (size_t)r * tiles;
    uint64_t lo = (lane < tiles) ? part_lo[base + lane] : 0ull;
    uint64_t hi = (lane < tiles) ? part_hi[base + lane] : 0ull;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t olo = __shfl_down_sync(0xFFFFFFFFu, lo, off);
        const uint64_t ohi = __shfl_down_sync(0xFFFFFFFFu, hi, off);
        add_u128(lo, hi, olo, ohi);
    }
    if (lane == 0) {
        out_lo[r] = lo;
        out_hi[r] = hi;
    }
}

// Round n/d (d>0) to nearest, ties away from zero — the device twin of
// stark::requant_ext::round_div_i128 (bit-identical integer arithmetic).
static __device__ __int128 round_div_i128_dev(__int128 n, __int128 d) {
    __int128 q = n / d;         // truncates toward zero
    __int128 r = n - q * d;     // sign(r)==sign(n), |r|<d
    __int128 two_r = 2 * r;     // |2r|<2d; callers keep d<2^62 so no overflow
    if (two_r > d) return q + 1;
    if (two_r < -d) return q - 1;
    return q;
}

// ── softmax requant: per-element round_div witness (q, rem) ─────────────────
// One thread per output element (row r = i/cols). The numerator N is a signed
// i128 passed as its two's-complement (lo,hi) u64 halves; the per-row denominator
// D>0 is a u128 (lo,hi). Computes n_scaled = N<<up, q = round(n_scaled/D),
// rem = n_scaled − q·D, and reveals q (sign,magnitude) and rem (sign,magnitude),
// exactly as the CPU witness loop in prove_softmax_requant_matrix_ext. q and rem
// are REVEALED (absorbed into the transcript), so they leave the device; this
// kernel removes the per-element host round_div, not a residency round-trip.
static __global__ void softmax_requant_kernel(const uint64_t* __restrict__ num_lo,
                                              const uint64_t* __restrict__ num_hi,
                                              const uint64_t* __restrict__ d_lo,
                                              const uint64_t* __restrict__ d_hi, int up, int rows, int cols,
                                              uint8_t* __restrict__ q_sign, uint64_t* __restrict__ q_mag,
                                              uint8_t* __restrict__ rem_sign, uint64_t* __restrict__ rem_mag) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * cols;
    if (i >= total) return;
    int r = (int)(i / cols);
    u128 nu = ((u128)num_hi[i] << 64) | (u128)num_lo[i];
    __int128 n = (__int128)nu;               // reinterpret two's-complement bit pattern
    u128 du = ((u128)d_hi[r] << 64) | (u128)d_lo[r];
    __int128 d = (__int128)du;               // D > 0
    __int128 n_scaled = n << up;
    __int128 q = round_div_i128_dev(n_scaled, d);
    __int128 rem = n_scaled - q * d;
    q_sign[i] = q < 0 ? 1 : 0;
    q_mag[i] = (uint64_t)(q < 0 ? (u128)(-q) : (u128)q);
    rem_sign[i] = rem < 0 ? 1 : 0;
    rem_mag[i] = (uint64_t)(rem < 0 ? (u128)(-rem) : (u128)rem);
}

// ── dsoftmax rowdot: per-row ⟨p, grad_p⟩ over Goldilocks ────────────────────
// One thread per row; base-field multiply-accumulate. Bit-identical to the CPU
// `dot` in prove_dsoftmax_matrix_ext.
static __global__ void gl_rowdot_kernel(const uint64_t* __restrict__ p, const uint64_t* __restrict__ gp, int rows,
                                        int cols, uint64_t* __restrict__ out) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    uint64_t acc = 0;
    const uint64_t* pr = p + (size_t)r * cols;
    const uint64_t* gr = gp + (size_t)r * cols;
    for (int c = 0; c < cols; ++c) acc = gl_add(acc, gl_mul(pr[c], gr[c]));
    out[r] = acc;
}

// ===========================================================================
// Host entries (host-array round-trip; the box FFI gates + the CPU fallback).
// ===========================================================================

extern "C" int zkml_gl_affine_host(const uint64_t* x, uint64_t c, const uint64_t* mask, long long n, uint64_t* y) {
    if (n <= 0) return 0;
    uint64_t *dx = nullptr, *dm = nullptr, *dy = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dx) cudaFree(dx);
        if (dm) cudaFree(dm);
        if (dy) cudaFree(dy);
        return (int)rc;
    };
    size_t bytes = (size_t)n * sizeof(uint64_t);
    if ((e = cudaMalloc(&dx, bytes)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dm, bytes)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dy, bytes)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dm, mask, bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    int block = 256, grid = (int)((n + block - 1) / block);
    gl_affine_kernel<<<grid, block>>>(dx, c, dm, n, dy);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(y, dy, bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    return cleanup(cudaSuccess);
}

// Device-resident √d scale: x and mask are ALREADY resident (d_x from the QKᵀ
// recombine, d_mask a pinned public matrix); the scaled scores stay resident
// (returned device pointer, free via zkml_gl2_free) to feed the exp kernel with
// no host round-trip. nullptr on failure (sets *rc).
extern "C" uint64_t* zkml_gl_affine_dev(const uint64_t* d_x, uint64_t c, const uint64_t* d_mask, long long n,
                                        int* rc) {
    *rc = 0;
    if (n <= 0) {
        *rc = 1;
        return nullptr;
    }
    uint64_t* dy = nullptr;
    cudaError_t e = cudaMalloc(&dy, (size_t)n * sizeof(uint64_t));
    if (e != cudaSuccess) {
        *rc = (int)e;
        return nullptr;
    }
    int block = 256, grid = (int)((n + block - 1) / block);
    gl_affine_kernel<<<grid, block>>>(d_x, c, d_mask, n, dy);
    if ((e = cudaGetLastError()) != cudaSuccess) {
        cudaFree(dy);
        *rc = (int)e;
        return nullptr;
    }
    return dy;
}

static int softmax_rowsum_launch(const uint64_t* d_exp, int rows, int cols, uint64_t* out_lo,
                                 uint64_t* out_hi) {
    int tiles = 1;
    if (rows < 128 && cols >= 2048) {
        int target = (256 + rows - 1) / rows;
        int max_t = cols / 512;
        tiles = (target < max_t) ? target : max_t;
        if (tiles > 32) tiles = 32;
        if (tiles < 1) tiles = 1;
    }
    const size_t out_n = (size_t)rows;
    const size_t part_n = (tiles > 1) ? (size_t)rows * (size_t)tiles : 0;
    const size_t total_u64 = 2 * out_n + 2 * part_n;
    const size_t total_bytes = total_u64 * sizeof(uint64_t);
    uint64_t* dbuf = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dbuf) {
            cudaMemsetAsync(dbuf, 0, total_bytes, cudaStreamLegacy);
            cudaFree(dbuf);
        }
        return (int)rc;
    };
    if ((e = cudaMalloc(&dbuf, total_bytes)) != cudaSuccess) return cleanup(e);
    uint64_t* dlo = dbuf;
    uint64_t* dhi = dbuf + out_n;
    if (tiles == 1) {
        softmax_rowsum_kernel<<<dim3(rows, 1), 256>>>(d_exp, rows, cols, 1, dlo, dhi);
    } else {
        uint64_t* plo = dbuf + 2 * out_n;
        uint64_t* phi = plo + part_n;
        softmax_rowsum_kernel<<<dim3(rows, tiles), 256>>>(d_exp, rows, cols, tiles, plo, phi);
        if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
        softmax_rowsum_reduce_kernel<<<rows, 32>>>(plo, phi, rows, tiles, dlo, dhi);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(out_lo, dlo, out_n * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(out_hi, dhi, out_n * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}

extern "C" int zkml_softmax_rowsum_host(const uint64_t* exp, int rows, int cols, uint64_t* out_lo,
                                        uint64_t* out_hi) {
    if (rows <= 0 || cols <= 0) return 0;
    uint64_t* dexp = nullptr;
    cudaError_t e;
    const size_t nexp = (size_t)rows * cols;
    const size_t exp_bytes = nexp * sizeof(uint64_t);
    if ((e = cudaMalloc(&dexp, exp_bytes)) != cudaSuccess) return (int)e;
    if ((e = cudaMemcpy(dexp, exp, exp_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) {
        cudaFree(dexp);
        return (int)e;
    }
    int rc = softmax_rowsum_launch(dexp, rows, cols, out_lo, out_hi);
    cudaMemsetAsync(dexp, 0, exp_bytes, cudaStreamLegacy);
    cudaFree(dexp);
    return rc;
}

// Device-resident rowsum: exp already resident (d_exp, e.g. the exp table
// recombine output); only the small (lo,hi) per-row sums cross D->H.
extern "C" int zkml_softmax_rowsum_dev(const uint64_t* d_exp, int rows, int cols, uint64_t* out_lo,
                                       uint64_t* out_hi) {
    if (rows <= 0 || cols <= 0) return 0;
    return softmax_rowsum_launch(d_exp, rows, cols, out_lo, out_hi);
}

extern "C" int zkml_softmax_requant_host(const uint64_t* num_lo, const uint64_t* num_hi, const uint64_t* d_lo,
                                         const uint64_t* d_hi, int up, int rows, int cols, uint8_t* q_sign,
                                         uint64_t* q_mag, uint8_t* rem_sign, uint64_t* rem_mag) {
    if (rows <= 0 || cols <= 0) return 0;
    long long total = (long long)rows * cols;
    uint64_t *dnl = nullptr, *dnh = nullptr, *ddl = nullptr, *ddh = nullptr, *dqm = nullptr, *drm = nullptr;
    uint8_t *dqs = nullptr, *drs = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dnl) cudaFree(dnl);
        if (dnh) cudaFree(dnh);
        if (ddl) cudaFree(ddl);
        if (ddh) cudaFree(ddh);
        if (dqs) cudaFree(dqs);
        if (dqm) cudaFree(dqm);
        if (drs) cudaFree(drs);
        if (drm) cudaFree(drm);
        return (int)rc;
    };
    size_t nt = (size_t)total * sizeof(uint64_t);
    size_t nr = (size_t)rows * sizeof(uint64_t);
    if ((e = cudaMalloc(&dnl, nt)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dnh, nt)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&ddl, nr)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&ddh, nr)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dqs, (size_t)total)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dqm, nt)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&drs, (size_t)total)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&drm, nt)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dnl, num_lo, nt, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dnh, num_hi, nt, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(ddl, d_lo, nr, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(ddh, d_hi, nr, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    int block = 256, grid = (int)((total + block - 1) / block);
    softmax_requant_kernel<<<grid, block>>>(dnl, dnh, ddl, ddh, up, rows, cols, dqs, dqm, drs, drm);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(q_sign, dqs, (size_t)total, cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(q_mag, dqm, nt, cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(rem_sign, drs, (size_t)total, cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(rem_mag, drm, nt, cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    return cleanup(cudaSuccess);
}

extern "C" int zkml_gl_rowdot_host(const uint64_t* p, const uint64_t* gp, int rows, int cols, uint64_t* out) {
    if (rows <= 0 || cols <= 0) return 0;
    uint64_t *dp = nullptr, *dg = nullptr, *dout = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dp) cudaFree(dp);
        if (dg) cudaFree(dg);
        if (dout) cudaFree(dout);
        return (int)rc;
    };
    size_t nel = (size_t)rows * cols * sizeof(uint64_t);
    if ((e = cudaMalloc(&dp, nel)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dg, nel)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dout, (size_t)rows * sizeof(uint64_t))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dp, p, nel, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dg, gp, nel, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    int block = 256, grid = (rows + block - 1) / block;
    gl_rowdot_kernel<<<grid, block>>>(dp, dg, rows, cols, dout);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(out, dout, (size_t)rows * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}

// Device-resident dsoftmax dot: p and grad_p already resident; only the small
// per-row dot vector crosses D->H (it is revealed/absorbed anyway).
extern "C" int zkml_gl_rowdot_dev(const uint64_t* d_p, const uint64_t* d_gp, int rows, int cols, uint64_t* out) {
    if (rows <= 0 || cols <= 0) return 0;
    uint64_t* dout = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&dout, (size_t)rows * sizeof(uint64_t))) != cudaSuccess) return (int)e;
    int block = 256, grid = (rows + block - 1) / block;
    gl_rowdot_kernel<<<grid, block>>>(d_p, d_gp, rows, cols, dout);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(dout);
        return (int)e;
    }
    e = cudaMemcpy(out, dout, (size_t)rows * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    return (int)e;
}
