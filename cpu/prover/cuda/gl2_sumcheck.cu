// STARK bet, WS6 "on-device reduction chain": the GF(p^2) product sum-check on
// the GPU. `prove_ext` (both operands already in the extension) is the engine
// under every ext reduction after the first restriction; doing it on-device
// keeps f,g resident from the restrict so the per-round H2D/D2H roundtrips
// (currently one sync + transfer per fold, because the folded state fed the CPU
// sum-check) collapse to just the tiny per-round exchange the Fiat-Shamir loop
// genuinely needs: 3 GF(p^2) round-poly evals out, one GF(p^2) challenge in.
//
// The host drives the loop (it owns the transcript); the device owns the O(2^n)
// state. Two kernels per round: a shared-memory reduction that emits the
// degree-2 round poly (evals at X=0,1,2), and a ping-pong fold e[k]=e[2k]+
// r*(e[2k+1]-e[2k]) into a scratch buffer (ping-pong so no thread reads index
// 2k while another writes it). Mirrors src/sumcheck_ext.rs::prove_ext exactly.

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdlib>

#define SC_THREADS 256
#define SC_CAP_BLOCKS 1024  // partials buffer bound; grid-stride covers any half

// GF(p^2) buffers are interleaved [c0,c1] per element (2 u64/element), matching
// the Rust flatten (e.c0, e.c1).

// Round poly for Sum f*g over `half` pairs: each pair k contributes
//   s0 += f[2k]  *g[2k]
//   s1 += f[2k+1]*g[2k+1]
//   s2 += (2 f[2k+1]-f[2k])*(2 g[2k+1]-g[2k])
// Block-reduces into `partials` (6 u64 = 3 gl2 per block).
static __global__ void sc_round_kernel(const uint64_t* __restrict__ f, const uint64_t* __restrict__ g,
                                       uint64_t* __restrict__ partials, uint32_t half) {
    __shared__ gl2 sh0[SC_THREADS];
    __shared__ gl2 sh1[SC_THREADS];
    __shared__ gl2 sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        gl2 f0 = {f[4 * k], f[4 * k + 1]};
        gl2 f1 = {f[4 * k + 2], f[4 * k + 3]};
        gl2 g0 = {g[4 * k], g[4 * k + 1]};
        gl2 g1 = {g[4 * k + 2], g[4 * k + 3]};
        a0 = gl2_add(a0, gl2_mul(f0, g0));
        a1 = gl2_add(a1, gl2_mul(f1, g1));
        gl2 f2 = gl2_sub(gl2_add(f1, f1), f0);
        gl2 g2 = gl2_sub(gl2_add(g1, g1), g0);
        a2 = gl2_add(a2, gl2_mul(f2, g2));
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        partials[6 * blockIdx.x + 0] = sh0[0].c0;
        partials[6 * blockIdx.x + 1] = sh0[0].c1;
        partials[6 * blockIdx.x + 2] = sh1[0].c0;
        partials[6 * blockIdx.x + 3] = sh1[0].c1;
        partials[6 * blockIdx.x + 4] = sh2[0].c0;
        partials[6 * blockIdx.x + 5] = sh2[0].c1;
    }
}

// Single-block final reduction of the per-block partials into out6 (3 gl2).
static __global__ void sc_reduce_partials(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out6) {
    __shared__ gl2 sh0[SC_THREADS];
    __shared__ gl2 sh1[SC_THREADS];
    __shared__ gl2 sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero();
    for (uint32_t b = tid; b < nblocks; b += blockDim.x) {
        a0 = gl2_add(a0, (gl2){partials[6 * b + 0], partials[6 * b + 1]});
        a1 = gl2_add(a1, (gl2){partials[6 * b + 2], partials[6 * b + 3]});
        a2 = gl2_add(a2, (gl2){partials[6 * b + 4], partials[6 * b + 5]});
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out6[0] = sh0[0].c0;
        out6[1] = sh0[0].c1;
        out6[2] = sh1[0].c0;
        out6[3] = sh1[0].c1;
        out6[4] = sh2[0].c0;
        out6[5] = sh2[0].c1;
    }
}

// Ping-pong fold: dst[k] = src[2k] + r*(src[2k+1]-src[2k]) for k in [0,half).
static __global__ void sc_fold_kernel(const uint64_t* __restrict__ src, uint64_t* __restrict__ dst,
                                      uint32_t half, gl2 r) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half) return;
    gl2 e0 = {src[4 * k], src[4 * k + 1]};
    gl2 e1 = {src[4 * k + 2], src[4 * k + 3]};
    gl2 v = gl2_add(e0, gl2_mul(r, gl2_sub(e1, e0)));
    dst[2 * k] = v.c0;
    dst[2 * k + 1] = v.c1;
}

// Device state held resident across the whole sum-check.
struct ScCtx {
    uint64_t* f_cur;
    uint64_t* f_nxt;
    uint64_t* g_cur;
    uint64_t* g_nxt;
    uint64_t* partials;  // SC_CAP_BLOCKS * 6
    uint64_t* d_out6;
    size_t n;  // element count (power of two)
};

// Allocate device state and upload f,g (interleaved c0,c1, length n each -> 2n
// u64). Returns an opaque handle or nullptr on failure.
extern "C" void* zkml_gl2_sc_init(const uint64_t* h_f, const uint64_t* h_g, size_t n) {
    ScCtx* c = (ScCtx*)malloc(sizeof(ScCtx));
    if (!c) return nullptr;
    c->n = n;
    size_t bytes = n * 2 * sizeof(uint64_t);
    c->f_cur = c->f_nxt = c->g_cur = c->g_nxt = c->partials = c->d_out6 = nullptr;
    int ok = 1;
    ok &= (cudaMalloc(&c->f_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->f_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, SC_CAP_BLOCKS * 6 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 6 * sizeof(uint64_t)) == cudaSuccess);
    if (!ok) {
        if (c->f_cur) cudaFree(c->f_cur);
        if (c->f_nxt) cudaFree(c->f_nxt);
        if (c->g_cur) cudaFree(c->g_cur);
        if (c->g_nxt) cudaFree(c->g_nxt);
        if (c->partials) cudaFree(c->partials);
        if (c->d_out6) cudaFree(c->d_out6);
        free(c);
        return nullptr;
    }
    cudaMemcpy(c->f_cur, h_f, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(c->g_cur, h_g, bytes, cudaMemcpyHostToDevice);
    return c;
}

// Like zkml_gl2_sc_init but f,g are DEVICE pointers (from a resident
// zkml_gl2_restrict_dev2) -- device-to-device copy, so the O(2^n) operands never
// cross the bus H->D. This is the consuming half of the restrict->sum-check seam
// fix. d_f,d_g are NOT freed here (caller owns them). nullptr on failure.
extern "C" void* zkml_gl2_sc_init_dev(const uint64_t* d_f, const uint64_t* d_g, size_t n) {
    ScCtx* c = (ScCtx*)malloc(sizeof(ScCtx));
    if (!c) return nullptr;
    c->n = n;
    size_t bytes = n * 2 * sizeof(uint64_t);
    c->f_cur = c->f_nxt = c->g_cur = c->g_nxt = c->partials = c->d_out6 = nullptr;
    int ok = 1;
    ok &= (cudaMalloc(&c->f_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->f_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, SC_CAP_BLOCKS * 6 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 6 * sizeof(uint64_t)) == cudaSuccess);
    if (!ok) {
        if (c->f_cur) cudaFree(c->f_cur);
        if (c->f_nxt) cudaFree(c->f_nxt);
        if (c->g_cur) cudaFree(c->g_cur);
        if (c->g_nxt) cudaFree(c->g_nxt);
        if (c->partials) cudaFree(c->partials);
        if (c->d_out6) cudaFree(c->d_out6);
        free(c);
        return nullptr;
    }
    cudaMemcpy(c->f_cur, d_f, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(c->g_cur, d_g, bytes, cudaMemcpyDeviceToDevice);
    return c;
}

// Compute the round poly for the current `half` (= current_len/2); writes 6 u64
// (s0.c0,s0.c1, s1.c0,s1.c1, s2.c0,s2.c1) to out6.
extern "C" int zkml_gl2_sc_round(void* ctx, size_t half, uint64_t* out6) {
    ScCtx* c = (ScCtx*)ctx;
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > SC_CAP_BLOCKS) blocks = SC_CAP_BLOCKS;
    sc_round_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->g_cur, c->partials, (uint32_t)half);
    sc_reduce_partials<<<1, SC_THREADS>>>(c->partials, blocks, c->d_out6);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out6, c->d_out6, 6 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

// Fold both f and g by challenge r=(r_c0,r_c1) at the current `half`, ping-pong
// swapping cur/nxt so the next round reads the folded state in place.
extern "C" int zkml_gl2_sc_fold(void* ctx, size_t half, uint64_t r_c0, uint64_t r_c1) {
    ScCtx* c = (ScCtx*)ctx;
    gl2 r = {r_c0, r_c1};
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    sc_fold_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->f_nxt, (uint32_t)half, r);
    sc_fold_kernel<<<blocks, SC_THREADS>>>(c->g_cur, c->g_nxt, (uint32_t)half, r);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    return (int)cudaGetLastError();
}

// Download the final folded scalars f[0], g[0] (2 u64 each).
extern "C" int zkml_gl2_sc_final(void* ctx, uint64_t* out_f2, uint64_t* out_g2) {
    ScCtx* c = (ScCtx*)ctx;
    cudaMemcpy(out_f2, c->f_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_g2, c->g_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_sc_free(void* ctx) {
    if (!ctx) return;
    ScCtx* c = (ScCtx*)ctx;
    if (c->f_cur) cudaFree(c->f_cur);
    if (c->f_nxt) cudaFree(c->f_nxt);
    if (c->g_cur) cudaFree(c->g_cur);
    if (c->g_nxt) cudaFree(c->g_nxt);
    if (c->partials) cudaFree(c->partials);
    if (c->d_out6) cudaFree(c->d_out6);
    free(c);
}

// ===========================================================================
// LANE A (KEYSTONE): device-resident BATCHED-RLC sum-check round kernel.
//
// Collapses `prove_batch_instances_ext_gpu` from 2·m tiny kernel launches per
// round (each instance its own ScCtx — measured 10× slower, launch-latency
// bound) to ONE round launch + ONE fold launch over ALL m instances resident
// contiguously. Bit-for-bit oracle: sumcheck_ext::prove_batch_instances_ext.
//   Per round the host owns Fiat-Shamir; the device computes the α-combined
//   degree-2 round poly  combined[i] = Σ_h powers[h]·round_poly(f_h,g_h)[i]
//   (i in 0..3) and, after the host squeezes r, folds all m instances by r.
//
// BIT-EXACTNESS IS FREE: every reduction here is a sum of GF(p²) elements, and
// GF(p²) addition is exact modular addition — associative AND commutative — so
// ANY device reduction order yields the identical field element as the CPU's
// rayon reduction. The α-weight is applied by field multiplication, which
// distributes exactly over addition, so weighting each per-block partial and
// summing equals powers[h]·round_poly_h summed over h, element-for-element.
//   The m instances share ONE slot layout: instance h lives contiguously at
// gl2-offset h·slot in every buffer (slot = 2^n, the FULL arity). Folding
// shrinks the active prefix of each slot but never the slot base, so the next
// round reads the folded state in place at the same base.
// ===========================================================================

// Per-round round poly for ALL m instances in ONE 2-D launch. grid.x = half-
// chunks (grid-stride within an instance), grid.y = instance h. Each block
// emits its (s0,s1,s2) block-partial for instance h at
// partials[(h·SC_CAP_BLOCKS + blockIdx.x)·6]. `slot` = gl2 elements per
// instance (full 2^n); f_all/g_all are m·slot gl2 contiguous (2 u64 each).
static __global__ void bsc_round_kernel(const uint64_t* __restrict__ f_all,
                                        const uint64_t* __restrict__ g_all,
                                        uint64_t* __restrict__ partials, uint32_t half,
                                        uint32_t slot) {
    __shared__ gl2 sh0[SC_THREADS];
    __shared__ gl2 sh1[SC_THREADS];
    __shared__ gl2 sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    uint32_t h = blockIdx.y;
    const uint64_t* f = f_all + (size_t)h * slot * 2;
    const uint64_t* g = g_all + (size_t)h * slot * 2;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        gl2 f0 = {f[4 * k], f[4 * k + 1]};
        gl2 f1 = {f[4 * k + 2], f[4 * k + 3]};
        gl2 g0 = {g[4 * k], g[4 * k + 1]};
        gl2 g1 = {g[4 * k + 2], g[4 * k + 3]};
        a0 = gl2_add(a0, gl2_mul(f0, g0));
        a1 = gl2_add(a1, gl2_mul(f1, g1));
        gl2 f2 = gl2_sub(gl2_add(f1, f1), f0);
        gl2 g2 = gl2_sub(gl2_add(g1, g1), g0);
        a2 = gl2_add(a2, gl2_mul(f2, g2));
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t o = (h * SC_CAP_BLOCKS + blockIdx.x) * 6;
        partials[o + 0] = sh0[0].c0;
        partials[o + 1] = sh0[0].c1;
        partials[o + 2] = sh1[0].c0;
        partials[o + 3] = sh1[0].c1;
        partials[o + 4] = sh2[0].c0;
        partials[o + 5] = sh2[0].c1;
    }
}

// Single-block WEIGHTED reduce: combined = Σ_{h,b} powers[h]·partial[h][b],
// i.e. the α-combined degree-2 round poly. `powers` is 2m u64 (gl2 per
// instance). Distributivity makes this bit-identical to Σ_h powers[h]·rp_h.
static __global__ void bsc_reduce_partials(const uint64_t* __restrict__ partials,
                                           const uint64_t* __restrict__ powers, uint32_t m,
                                           uint32_t nblocks, uint64_t* __restrict__ out6) {
    __shared__ gl2 sh0[SC_THREADS];
    __shared__ gl2 sh1[SC_THREADS];
    __shared__ gl2 sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 a0 = gl2_zero(), a1 = gl2_zero(), a2 = gl2_zero();
    uint32_t total = m * nblocks;
    for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
        uint32_t h = idx / nblocks;
        uint32_t b = idx % nblocks;
        uint32_t o = (h * SC_CAP_BLOCKS + b) * 6;
        gl2 w = {powers[2 * h], powers[2 * h + 1]};
        a0 = gl2_add(a0, gl2_mul(w, (gl2){partials[o + 0], partials[o + 1]}));
        a1 = gl2_add(a1, gl2_mul(w, (gl2){partials[o + 2], partials[o + 3]}));
        a2 = gl2_add(a2, gl2_mul(w, (gl2){partials[o + 4], partials[o + 5]}));
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = gl2_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = gl2_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = gl2_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out6[0] = sh0[0].c0;
        out6[1] = sh0[0].c1;
        out6[2] = sh1[0].c0;
        out6[3] = sh1[0].c1;
        out6[4] = sh2[0].c0;
        out6[5] = sh2[0].c1;
    }
}

// ONE-launch ping-pong fold of BOTH f and g for ALL m instances: grid-stride
// over m·half, instance = idx/half. dst[k] = src[2k] + r·(src[2k+1]-src[2k]).
static __global__ void bsc_fold_kernel(const uint64_t* __restrict__ fsrc, uint64_t* __restrict__ fdst,
                                       const uint64_t* __restrict__ gsrc, uint64_t* __restrict__ gdst,
                                       uint32_t m, uint32_t half, uint32_t slot, gl2 r) {
    uint32_t total = m * half;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        uint32_t h = idx / half;
        uint32_t k = idx % half;
        size_t base = (size_t)h * slot * 2;
        gl2 fe0 = {fsrc[base + 4 * k], fsrc[base + 4 * k + 1]};
        gl2 fe1 = {fsrc[base + 4 * k + 2], fsrc[base + 4 * k + 3]};
        gl2 fv = gl2_add(fe0, gl2_mul(r, gl2_sub(fe1, fe0)));
        fdst[base + 2 * k] = fv.c0;
        fdst[base + 2 * k + 1] = fv.c1;
        gl2 ge0 = {gsrc[base + 4 * k], gsrc[base + 4 * k + 1]};
        gl2 ge1 = {gsrc[base + 4 * k + 2], gsrc[base + 4 * k + 3]};
        gl2 gv = gl2_add(ge0, gl2_mul(r, gl2_sub(ge1, ge0)));
        gdst[base + 2 * k] = gv.c0;
        gdst[base + 2 * k + 1] = gv.c1;
    }
}

// Gather each instance's folded scalar f[0],g[0] into contiguous out (2m u64).
static __global__ void bsc_gather_finals(const uint64_t* __restrict__ f_cur,
                                         const uint64_t* __restrict__ g_cur, uint32_t m,
                                         uint32_t slot, uint64_t* __restrict__ out_f,
                                         uint64_t* __restrict__ out_g) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= m) return;
    size_t base = (size_t)h * slot * 2;
    out_f[2 * h] = f_cur[base];
    out_f[2 * h + 1] = f_cur[base + 1];
    out_g[2 * h] = g_cur[base];
    out_g[2 * h + 1] = g_cur[base + 1];
}

// m instances held resident CONTIGUOUSLY (instance h at gl2-offset h·len).
struct BatchScCtx {
    uint64_t* f_cur;
    uint64_t* f_nxt;
    uint64_t* g_cur;
    uint64_t* g_nxt;
    uint64_t* powers;    // 2m u64 (gl2 per instance)
    uint64_t* partials;  // m · SC_CAP_BLOCKS · 6
    uint64_t* d_out6;    // α-combined round poly (6 u64)
    uint64_t* d_fin_f;   // 2m u64 gathered finals
    uint64_t* d_fin_g;   // 2m u64
    uint32_t m;
    size_t len;  // 2^n = slot size in gl2
};

// Shared allocator for both init paths. `dir` = cudaMemcpyHostToDevice or
// cudaMemcpyDeviceToDevice for the f,g load. Returns nullptr on any failure.
static void* bsc_alloc(const uint64_t* f_all, const uint64_t* g_all, size_t m, size_t n,
                       cudaMemcpyKind dir) {
    BatchScCtx* c = (BatchScCtx*)malloc(sizeof(BatchScCtx));
    if (!c) return nullptr;
    c->m = (uint32_t)m;
    c->len = (size_t)1 << n;
    size_t bytes = m * c->len * 2 * sizeof(uint64_t);
    c->f_cur = c->f_nxt = c->g_cur = c->g_nxt = nullptr;
    c->powers = c->partials = c->d_out6 = c->d_fin_f = c->d_fin_g = nullptr;
    int ok = 1;
    ok &= (cudaMalloc(&c->f_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->f_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->powers, m * 2 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, m * SC_CAP_BLOCKS * 6 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 6 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_fin_f, m * 2 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_fin_g, m * 2 * sizeof(uint64_t)) == cudaSuccess);
    if (!ok) {
        if (c->f_cur) cudaFree(c->f_cur);
        if (c->f_nxt) cudaFree(c->f_nxt);
        if (c->g_cur) cudaFree(c->g_cur);
        if (c->g_nxt) cudaFree(c->g_nxt);
        if (c->powers) cudaFree(c->powers);
        if (c->partials) cudaFree(c->partials);
        if (c->d_out6) cudaFree(c->d_out6);
        if (c->d_fin_f) cudaFree(c->d_fin_f);
        if (c->d_fin_g) cudaFree(c->d_fin_g);
        free(c);
        return nullptr;
    }
    cudaMemcpy(c->f_cur, f_all, bytes, dir);
    cudaMemcpy(c->g_cur, g_all, bytes, dir);
    return c;
}

// Allocate + upload m instances (host operands, contiguous m·2^n gl2 each).
extern "C" void* zkml_gl2_bsc_init(const uint64_t* h_f_all, const uint64_t* h_g_all, size_t m,
                                   size_t n) {
    return bsc_alloc(h_f_all, h_g_all, m, n, cudaMemcpyHostToDevice);
}

// Like zkml_gl2_bsc_init but f,g are DEVICE pointers (the Lane B seam:
// device-resident operands loaded D→D, never crossing the bus). Caller owns
// d_f_all/d_g_all (NOT freed here).
extern "C" void* zkml_gl2_bsc_init_dev(const uint64_t* d_f_all, const uint64_t* d_g_all, size_t m,
                                       size_t n) {
    return bsc_alloc(d_f_all, d_g_all, m, n, cudaMemcpyDeviceToDevice);
}

// Upload the m RLC powers (α^h) as 2m u64 (gl2 per instance).
extern "C" int zkml_gl2_bsc_set_powers(void* ctx, const uint64_t* powers) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    cudaMemcpy(c->powers, powers, c->m * 2 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    return (int)cudaGetLastError();
}

// ONE launch (2-D grid over half-chunks × instances) + one weighted single-block
// reduce → the α-combined degree-2 round poly (6 u64) for the current `half`.
extern "C" int zkml_gl2_bsc_round(void* ctx, size_t half, uint64_t* out6) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > SC_CAP_BLOCKS) blocks = SC_CAP_BLOCKS;
    dim3 grid(blocks, c->m);
    bsc_round_kernel<<<grid, SC_THREADS>>>(c->f_cur, c->g_cur, c->partials, (uint32_t)half,
                                           (uint32_t)c->len);
    bsc_reduce_partials<<<1, SC_THREADS>>>(c->partials, c->powers, c->m, blocks, c->d_out6);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out6, c->d_out6, 6 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

// Fold ALL m instances' f and g by r in ONE launch, ping-pong swapping cur/nxt.
extern "C" int zkml_gl2_bsc_fold(void* ctx, size_t half, uint64_t r_c0, uint64_t r_c1) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    gl2 r = {r_c0, r_c1};
    size_t total = (size_t)c->m * half;
    uint32_t blocks = (uint32_t)((total + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;  // grid-stride covers the rest
    bsc_fold_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->f_nxt, c->g_cur, c->g_nxt, c->m,
                                            (uint32_t)half, (uint32_t)c->len, r);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    return (int)cudaGetLastError();
}

// Download the m folded scalar finals f_h[0], g_h[0] (interleaved c0,c1) — 2m
// u64 each into out_f/out_g.
extern "C" int zkml_gl2_bsc_finals(void* ctx, uint64_t* out_f, uint64_t* out_g) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    uint32_t blocks = (c->m + SC_THREADS - 1) / SC_THREADS;
    if (blocks < 1) blocks = 1;
    bsc_gather_finals<<<blocks, SC_THREADS>>>(c->f_cur, c->g_cur, c->m, (uint32_t)c->len,
                                              c->d_fin_f, c->d_fin_g);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out_f, c->d_fin_f, c->m * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_g, c->d_fin_g, c->m * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_bsc_free(void* ctx) {
    if (!ctx) return;
    BatchScCtx* c = (BatchScCtx*)ctx;
    if (c->f_cur) cudaFree(c->f_cur);
    if (c->f_nxt) cudaFree(c->f_nxt);
    if (c->g_cur) cudaFree(c->g_cur);
    if (c->g_nxt) cudaFree(c->g_nxt);
    if (c->powers) cudaFree(c->powers);
    if (c->partials) cudaFree(c->partials);
    if (c->d_out6) cudaFree(c->d_out6);
    if (c->d_fin_f) cudaFree(c->d_fin_f);
    if (c->d_fin_g) cudaFree(c->d_fin_g);
    free(c);
}
