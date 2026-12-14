// DEGREE-3 GF(p^2) product sum-check on the GPU: `Sum_x f(x)*g(x)*h(x)` over
// three DEVICE-RESIDENT extension operands. The degree-2 twin lives in
// cuda/gl2_sumcheck.cu (`zkml_gl2_sc_*`); this file is its exact analogue with
// one more operand and one more evaluation point per round.
//
// WHY IT EXISTS: `GpuPipeline::sumcheck3_resident` was the last resident op with
// NO device path — it read all three host mirrors — so the crypto-side ext ops
// (eq / rlc / lift) could not drop their O(2^n) CPU-mirror oracle: the degree-3
// hadamard reduction (eq . a . b) would have folded on operands that are not
// there. Hence this kernel is a PREREQUISITE for flipping
// `GpuPipeline::skip_crypto_oracle` to include lazy-mirror mode, not a speedup.
//
// SHAPE (identical discipline to the degree-2 path): the host owns the
// transcript and drives the round loop; the device owns the O(2^n) state. Two
// kernels per round — a shared-memory block reduction emitting the degree-3
// round poly (evals at X = 0,1,2,3 => 8 u64 out) and a ping-pong fold
// e[k] = e[2k] + r*(e[2k+1]-e[2k]) applied to ALL THREE operands (ping-pong so
// no thread reads index 2k while another writes it). Only the round poly (8 u64
// D->H) and the challenge (2 u64 H->D) cross the bus per round.
//
// ROUND-POLY CONVENTION — mirrors src/sumcheck_ext.rs::round_poly3_ext exactly,
// including how the higher evaluation points are BUILT (repeated addition of the
// pair difference, not a multiply):
//     fd = f1 - f0 ;  f2 = f1 + fd ;  f3 = f2 + fd
//     s_i += f_i * g_i * h_i   for i = 0,1,2,3
// (so f2 = 2*f1 - f0 and f3 = 3*f1 - 2*f0, the multilinear extended to X=2,3.)
// The product is associated LEFT-to-right, `(f*g)*h`, matching the Rust
// `f2 * g2 * h2`; GF(p^2) multiplication is associative, so the grouping is
// immaterial to the value — the ADDITION order likewise, since GF(p^2) addition
// is exact modular arithmetic (associative + commutative, never rounded), which
// is why this block-tree reduction is bit-identical to the CPU's rayon reduce.
//
// The Rust-side driver is `gpu_ntt::sumcheck3_resident_dev`; the pre-hardware
// anchor is `gpu_ref_models::sumcheck3_round_poly_model` /
// `sumcheck3_fold_model` (they run on every build, no GPU), and the hardware
// gate is `gpu_ntt::gl2_sumcheck3_tests::sumcheck3_resident_dev_matches_cpu`.

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdlib>

#define SC3_THREADS 256
#define SC3_CAP_BLOCKS 1024  // partials buffer bound; grid-stride covers any half

// GF(p^2) buffers are interleaved [c0,c1] per element (2 u64/element), matching
// the Rust flatten (e.c0, e.c1) — the same layout as `register_ext`,
// `zkml_gl2_restrict_dev2` and `zkml_gl2_sc_init_dev`.

// Degree-3 round poly for Sum f*g*h over `half` pairs. Block-reduces into
// `partials` (8 u64 = 4 gl2 per block).
static __global__ void sc3_round_kernel(const uint64_t* __restrict__ f,
                                        const uint64_t* __restrict__ g,
                                        const uint64_t* __restrict__ h,
                                        uint64_t* __restrict__ partials, uint32_t half) {
    __shared__ gl2 sh0[SC3_THREADS];
    __shared__ gl2 sh1[SC3_THREADS];
    __shared__ gl2 sh2[SC3_THREADS];
    __shared__ gl2 sh3[SC3_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero(), a3 = gl2_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        gl2 f0 = {f[4 * k], f[4 * k + 1]};
        gl2 f1 = {f[4 * k + 2], f[4 * k + 3]};
        gl2 g0 = {g[4 * k], g[4 * k + 1]};
        gl2 g1 = {g[4 * k + 2], g[4 * k + 3]};
        gl2 h0 = {h[4 * k], h[4 * k + 1]};
        gl2 h1 = {h[4 * k + 2], h[4 * k + 3]};
        // Extend each multilinear pair to X = 2, 3 by repeated addition of the
        // difference — exactly `round_poly3_ext`'s (fd, f2 = f1+fd, f3 = f2+fd).
        gl2 fd = gl2_sub(f1, f0);
        gl2 gd = gl2_sub(g1, g0);
        gl2 hd = gl2_sub(h1, h0);
        gl2 f2 = gl2_add(f1, fd), g2 = gl2_add(g1, gd), h2 = gl2_add(h1, hd);
        gl2 f3 = gl2_add(f2, fd), g3 = gl2_add(g2, gd), h3 = gl2_add(h2, hd);
        a0 = gl2_add(a0, gl2_mul(gl2_mul(f0, g0), h0));
        a1 = gl2_add(a1, gl2_mul(gl2_mul(f1, g1), h1));
        a2 = gl2_add(a2, gl2_mul(gl2_mul(f2, g2), h2));
        a3 = gl2_add(a3, gl2_mul(gl2_mul(f3, g3), h3));
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    sh3[tid] = a3;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
            sh3[tid] = gl2_add(sh3[tid], sh3[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t o = 8 * blockIdx.x;
        partials[o + 0] = sh0[0].c0;
        partials[o + 1] = sh0[0].c1;
        partials[o + 2] = sh1[0].c0;
        partials[o + 3] = sh1[0].c1;
        partials[o + 4] = sh2[0].c0;
        partials[o + 5] = sh2[0].c1;
        partials[o + 6] = sh3[0].c0;
        partials[o + 7] = sh3[0].c1;
    }
}

// Single-block final reduction of the per-block partials into out8 (4 gl2).
static __global__ void sc3_reduce_partials(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                           uint64_t* __restrict__ out8) {
    __shared__ gl2 sh0[SC3_THREADS];
    __shared__ gl2 sh1[SC3_THREADS];
    __shared__ gl2 sh2[SC3_THREADS];
    __shared__ gl2 sh3[SC3_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero(), a3 = gl2_zero();
    for (uint32_t b = tid; b < nblocks; b += blockDim.x) {
        a0 = gl2_add(a0, (gl2){partials[8 * b + 0], partials[8 * b + 1]});
        a1 = gl2_add(a1, (gl2){partials[8 * b + 2], partials[8 * b + 3]});
        a2 = gl2_add(a2, (gl2){partials[8 * b + 4], partials[8 * b + 5]});
        a3 = gl2_add(a3, (gl2){partials[8 * b + 6], partials[8 * b + 7]});
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    sh3[tid] = a3;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
            sh3[tid] = gl2_add(sh3[tid], sh3[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out8[0] = sh0[0].c0;
        out8[1] = sh0[0].c1;
        out8[2] = sh1[0].c0;
        out8[3] = sh1[0].c1;
        out8[4] = sh2[0].c0;
        out8[5] = sh2[0].c1;
        out8[6] = sh3[0].c0;
        out8[7] = sh3[0].c1;
    }
}

// ONE-launch ping-pong fold of ALL THREE operands (one grid-stride pass, three
// independent src/dst pairs): dst[k] = src[2k] + r*(src[2k+1]-src[2k]).
static __global__ void sc3_fold_kernel(const uint64_t* __restrict__ fsrc, uint64_t* __restrict__ fdst,
                                       const uint64_t* __restrict__ gsrc, uint64_t* __restrict__ gdst,
                                       const uint64_t* __restrict__ hsrc, uint64_t* __restrict__ hdst,
                                       uint32_t half, gl2 r) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < half;
         k += gridDim.x * blockDim.x) {
        gl2 f0 = {fsrc[4 * k], fsrc[4 * k + 1]};
        gl2 f1 = {fsrc[4 * k + 2], fsrc[4 * k + 3]};
        gl2 fv = gl2_add(f0, gl2_mul(r, gl2_sub(f1, f0)));
        fdst[2 * k] = fv.c0;
        fdst[2 * k + 1] = fv.c1;
        gl2 g0 = {gsrc[4 * k], gsrc[4 * k + 1]};
        gl2 g1 = {gsrc[4 * k + 2], gsrc[4 * k + 3]};
        gl2 gv = gl2_add(g0, gl2_mul(r, gl2_sub(g1, g0)));
        gdst[2 * k] = gv.c0;
        gdst[2 * k + 1] = gv.c1;
        gl2 h0 = {hsrc[4 * k], hsrc[4 * k + 1]};
        gl2 h1 = {hsrc[4 * k + 2], hsrc[4 * k + 3]};
        gl2 hv = gl2_add(h0, gl2_mul(r, gl2_sub(h1, h0)));
        hdst[2 * k] = hv.c0;
        hdst[2 * k + 1] = hv.c1;
    }
}

// Device state held resident across the whole degree-3 sum-check.
struct Sc3Ctx {
    uint64_t* f_cur;
    uint64_t* f_nxt;
    uint64_t* g_cur;
    uint64_t* g_nxt;
    uint64_t* h_cur;
    uint64_t* h_nxt;
    uint64_t* partials;  // SC3_CAP_BLOCKS * 8
    uint64_t* d_out8;
    size_t n;  // element count (power of two)
};

static void sc3_free_ctx(Sc3Ctx* c) {
    if (c->f_cur) cudaFree(c->f_cur);
    if (c->f_nxt) cudaFree(c->f_nxt);
    if (c->g_cur) cudaFree(c->g_cur);
    if (c->g_nxt) cudaFree(c->g_nxt);
    if (c->h_cur) cudaFree(c->h_cur);
    if (c->h_nxt) cudaFree(c->h_nxt);
    if (c->partials) cudaFree(c->partials);
    if (c->d_out8) cudaFree(c->d_out8);
    free(c);
}

// Shared allocator for both init paths. `dir` = cudaMemcpyHostToDevice or
// cudaMemcpyDeviceToDevice for the f,g,h load. nullptr on any failure.
static void* sc3_alloc(const uint64_t* f, const uint64_t* g, const uint64_t* h, size_t n,
                       cudaMemcpyKind dir) {
    Sc3Ctx* c = (Sc3Ctx*)malloc(sizeof(Sc3Ctx));
    if (!c) return nullptr;
    c->n = n;
    size_t bytes = n * 2 * sizeof(uint64_t);
    c->f_cur = c->f_nxt = c->g_cur = c->g_nxt = c->h_cur = c->h_nxt = nullptr;
    c->partials = c->d_out8 = nullptr;
    int ok = 1;
    ok &= (cudaMalloc(&c->f_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->f_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->h_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->h_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, SC3_CAP_BLOCKS * 8 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out8, 8 * sizeof(uint64_t)) == cudaSuccess);
    if (!ok) {
        sc3_free_ctx(c);
        return nullptr;
    }
    ok &= (cudaMemcpy(c->f_cur, f, bytes, dir) == cudaSuccess);
    ok &= (cudaMemcpy(c->g_cur, g, bytes, dir) == cudaSuccess);
    ok &= (cudaMemcpy(c->h_cur, h, bytes, dir) == cudaSuccess);
    if (!ok) {
        sc3_free_ctx(c);
        return nullptr;
    }
    return c;
}

// Allocate device state and upload f,g,h (interleaved c0,c1, length n each ->
// 2n u64). Returns an opaque handle or nullptr on failure.
extern "C" void* zkml_gl2_sc3_init(const uint64_t* h_f, const uint64_t* h_g, const uint64_t* h_h,
                                   size_t n) {
    return sc3_alloc(h_f, h_g, h_h, n, cudaMemcpyHostToDevice);
}

// Like zkml_gl2_sc3_init but f,g,h are DEVICE pointers (resident ext operands
// from eq / lift / restrict) — device-to-device copy, so the O(2^n) operands
// never cross the bus H->D. d_f/d_g/d_h are NOT freed here (caller owns them).
extern "C" void* zkml_gl2_sc3_init_dev(const uint64_t* d_f, const uint64_t* d_g,
                                       const uint64_t* d_h, size_t n) {
    return sc3_alloc(d_f, d_g, d_h, n, cudaMemcpyDeviceToDevice);
}

// Compute the degree-3 round poly for the current `half` (= current_len/2);
// writes 8 u64 (s0.c0,s0.c1, s1.c0,s1.c1, s2.c0,s2.c1, s3.c0,s3.c1) to out8.
extern "C" int zkml_gl2_sc3_round(void* ctx, size_t half, uint64_t* out8) {
    Sc3Ctx* c = (Sc3Ctx*)ctx;
    uint32_t blocks = (uint32_t)((half + SC3_THREADS - 1) / SC3_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > SC3_CAP_BLOCKS) blocks = SC3_CAP_BLOCKS;
    sc3_round_kernel<<<blocks, SC3_THREADS>>>(c->f_cur, c->g_cur, c->h_cur, c->partials,
                                              (uint32_t)half);
    sc3_reduce_partials<<<1, SC3_THREADS>>>(c->partials, blocks, c->d_out8);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out8, c->d_out8, 8 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

// Fold f, g and h by challenge r=(r_c0,r_c1) at the current `half`, ping-pong
// swapping cur/nxt so the next round reads the folded state in place.
extern "C" int zkml_gl2_sc3_fold(void* ctx, size_t half, uint64_t r_c0, uint64_t r_c1) {
    Sc3Ctx* c = (Sc3Ctx*)ctx;
    gl2 r = {r_c0, r_c1};
    uint32_t blocks = (uint32_t)((half + SC3_THREADS - 1) / SC3_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;  // grid-stride covers the rest
    sc3_fold_kernel<<<blocks, SC3_THREADS>>>(c->f_cur, c->f_nxt, c->g_cur, c->g_nxt, c->h_cur,
                                             c->h_nxt, (uint32_t)half, r);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    t = c->h_cur; c->h_cur = c->h_nxt; c->h_nxt = t;
    return (int)cudaGetLastError();
}

// Download the final folded scalars f[0], g[0], h[0] (2 u64 each).
extern "C" int zkml_gl2_sc3_final(void* ctx, uint64_t* out_f2, uint64_t* out_g2, uint64_t* out_h2) {
    Sc3Ctx* c = (Sc3Ctx*)ctx;
    cudaMemcpy(out_f2, c->f_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_g2, c->g_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_h2, c->h_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_sc3_free(void* ctx) {
    if (!ctx) return;
    sc3_free_ctx((Sc3Ctx*)ctx);
}
