// FUSED LogUp-GKR fraction-tree LAYER sum-check on the GPU.
//
// WHY THIS FILE EXISTS. The first ftree GPU arm (`gpu_ntt::ftree_layer_
// sumcheck_gpu`) proved a layer with TWO `gl2_sumcheck3.cu` contexts stepped in
// lock step, because the layer summand has five operands and no kernel took
// five. That decomposition was chosen to avoid writing any CUDA, and it
// MEASURED 0.937x against 22 CPU threads at 2^24 — i.e. it lost. Its own
// analysis priced the two-context shape at 1.2-1.5x against a fused kernel:
// six operand-folds and two device syncs per round where a fused one needs
// four and one, plus the eq array uploaded and folded TWICE (once per context).
//
// This is the fused kernel, and `src/logup_ftree.rs`'s `Spec` rewrite makes it
// cheaper still than that estimate:
//
//   * eq is NOT an operand. The round polynomial factors as
//     `p_j(X) = c_j * L_j(X) * H_j(X)`, so the device computes only
//     `H(X) = Sum_x' t[x'] * G(X, x')` at X = 0,1,2 — THREE evaluation points,
//     not four — and the host multiplies by the linear `L_j` and the scalar
//     `c_j`. `t` is a per-round WEIGHT (the eq suffix tensor), not a folded
//     operand: it is uploaded at half-length each round and never folded.
//   * `c0 = a0 + lam*b0` folds the lambda term into the first operand
//     (folding is linear), so the bracket is `c0*b1 + a1*b0` — two products.
//   * On the WITNESS side's bottom layer, `a0 = a1 = 1` identically, so
//     `ones = 1` drops the two `a` arrays entirely and the bracket becomes
//     `b0 + b1 + lam*b0*b1`. That layer is HALF the tree's pair-visits.
//
// MEMORY. One context, `cur` at full length and `nxt` at half (the fold output
// can never be longer), plus the weight buffer: 4*1.5 + 0.5 = 6.5 layer-lengths
// against the two-context shape's 12 (six FULL-length buffers per context,
// never shrinking). That is what lets a 2^24 bottom layer fit alongside the
// host tree.
//
// BIT-EXACTNESS. Every step is exact GF(p^2): the extension to X=2 is repeated
// addition of the pair difference (never a multiply), the products are
// associated left-to-right, and the block-tree reduction is a sum of exact
// modular adds, so it is bit-identical to the host's rayon reduce whatever the
// block count. The ORACLE is `logup_ftree::{round_h, round_h_ones}`; the
// ungated mirror of the DRIVER loop is `gpu_ref_models::ftree_layer_spec_model`
// (a second, independent summation, so agreement is evidence and not a
// tautology); the hardware gate is
// `logup_ftree::tests::the_spec_device_arm_is_bit_identical_to_the_cpu_arm`.

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdlib>

#define FT_THREADS 256
#define FT_CAP_BLOCKS 1024

// GF(p^2) buffers are interleaved [c0,c1] per element — the same layout as
// gl2_sumcheck3.cu and the Rust `flat()` helper.

// H(X) = Sum_k t[k] * G(X, k) at X = 0,1,2. Block-reduces into `partials`
// (6 u64 = 3 gl2 per block).
static __global__ void ft_round_kernel(const uint64_t* __restrict__ t,
                                       const uint64_t* __restrict__ c0,
                                       const uint64_t* __restrict__ b0,
                                       const uint64_t* __restrict__ a1,
                                       const uint64_t* __restrict__ b1,
                                       uint64_t* __restrict__ partials, uint32_t half,
                                       int ones, gl2 lam) {
    __shared__ gl2 sh0[FT_THREADS];
    __shared__ gl2 sh1[FT_THREADS];
    __shared__ gl2 sh2[FT_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 s0 = gl2_zero(), s1 = gl2_zero(), s2 = gl2_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        gl2 w = {t[2 * k], t[2 * k + 1]};

        gl2 y00 = {b0[4 * k], b0[4 * k + 1]};
        gl2 y01 = {b0[4 * k + 2], b0[4 * k + 3]};
        gl2 y02 = gl2_add(y01, gl2_sub(y01, y00));
        gl2 y10 = {b1[4 * k], b1[4 * k + 1]};
        gl2 y11 = {b1[4 * k + 2], b1[4 * k + 3]};
        gl2 y12 = gl2_add(y11, gl2_sub(y11, y10));

        gl2 g0, g1, g2;
        if (ones) {
            // b0 + b1 + lam*(b0*b1)
            g0 = gl2_add(gl2_add(y00, y10), gl2_mul(lam, gl2_mul(y00, y10)));
            g1 = gl2_add(gl2_add(y01, y11), gl2_mul(lam, gl2_mul(y01, y11)));
            g2 = gl2_add(gl2_add(y02, y12), gl2_mul(lam, gl2_mul(y02, y12)));
        } else {
            gl2 x00 = {c0[4 * k], c0[4 * k + 1]};
            gl2 x01 = {c0[4 * k + 2], c0[4 * k + 3]};
            gl2 x02 = gl2_add(x01, gl2_sub(x01, x00));
            gl2 x10 = {a1[4 * k], a1[4 * k + 1]};
            gl2 x11 = {a1[4 * k + 2], a1[4 * k + 3]};
            gl2 x12 = gl2_add(x11, gl2_sub(x11, x10));
            // c0*b1 + a1*b0
            g0 = gl2_add(gl2_mul(x00, y10), gl2_mul(x10, y00));
            g1 = gl2_add(gl2_mul(x01, y11), gl2_mul(x11, y01));
            g2 = gl2_add(gl2_mul(x02, y12), gl2_mul(x12, y02));
        }
        s0 = gl2_add(s0, gl2_mul(w, g0));
        s1 = gl2_add(s1, gl2_mul(w, g1));
        s2 = gl2_add(s2, gl2_mul(w, g2));
    }
    sh0[tid] = s0;
    sh1[tid] = s1;
    sh2[tid] = s2;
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
        uint32_t o = 6 * blockIdx.x;
        partials[o + 0] = sh0[0].c0;
        partials[o + 1] = sh0[0].c1;
        partials[o + 2] = sh1[0].c0;
        partials[o + 3] = sh1[0].c1;
        partials[o + 4] = sh2[0].c0;
        partials[o + 5] = sh2[0].c1;
    }
}

static __global__ void ft_reduce_partials(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out6) {
    __shared__ gl2 sh0[FT_THREADS];
    __shared__ gl2 sh1[FT_THREADS];
    __shared__ gl2 sh2[FT_THREADS];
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

// ONE launch, ping-pong, all live operands: dst[k] = src[2k] + r*(src[2k+1]-src[2k]).
// `ones` skips the two `a` pairs, which do not exist on that path.
static __global__ void ft_fold_kernel(const uint64_t* __restrict__ c0s, uint64_t* __restrict__ c0d,
                                      const uint64_t* __restrict__ b0s, uint64_t* __restrict__ b0d,
                                      const uint64_t* __restrict__ a1s, uint64_t* __restrict__ a1d,
                                      const uint64_t* __restrict__ b1s, uint64_t* __restrict__ b1d,
                                      uint32_t half, int ones, gl2 r) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < half;
         k += gridDim.x * blockDim.x) {
        gl2 v0 = {b0s[4 * k], b0s[4 * k + 1]};
        gl2 v1 = {b0s[4 * k + 2], b0s[4 * k + 3]};
        gl2 v = gl2_add(v0, gl2_mul(r, gl2_sub(v1, v0)));
        b0d[2 * k] = v.c0;
        b0d[2 * k + 1] = v.c1;
        v0 = (gl2){b1s[4 * k], b1s[4 * k + 1]};
        v1 = (gl2){b1s[4 * k + 2], b1s[4 * k + 3]};
        v = gl2_add(v0, gl2_mul(r, gl2_sub(v1, v0)));
        b1d[2 * k] = v.c0;
        b1d[2 * k + 1] = v.c1;
        if (!ones) {
            v0 = (gl2){c0s[4 * k], c0s[4 * k + 1]};
            v1 = (gl2){c0s[4 * k + 2], c0s[4 * k + 3]};
            v = gl2_add(v0, gl2_mul(r, gl2_sub(v1, v0)));
            c0d[2 * k] = v.c0;
            c0d[2 * k + 1] = v.c1;
            v0 = (gl2){a1s[4 * k], a1s[4 * k + 1]};
            v1 = (gl2){a1s[4 * k + 2], a1s[4 * k + 3]};
            v = gl2_add(v0, gl2_mul(r, gl2_sub(v1, v0)));
            a1d[2 * k] = v.c0;
            a1d[2 * k + 1] = v.c1;
        }
    }
}

struct FtCtx {
    uint64_t* c0_cur;
    uint64_t* c0_nxt;
    uint64_t* b0_cur;
    uint64_t* b0_nxt;
    uint64_t* a1_cur;
    uint64_t* a1_nxt;
    uint64_t* b1_cur;
    uint64_t* b1_nxt;
    uint64_t* t;         // half-length weights, re-uploaded per round
    uint64_t* partials;  // FT_CAP_BLOCKS * 6
    uint64_t* d_out6;
    size_t n;
    int ones;
    gl2 lam;
};

static void ft_free_ctx(FtCtx* c) {
    uint64_t* ps[] = {c->c0_cur, c->c0_nxt, c->b0_cur, c->b0_nxt, c->a1_cur,
                      c->a1_nxt, c->b1_cur, c->b1_nxt, c->t,      c->partials,
                      c->d_out6};
    for (int i = 0; i < 11; ++i)
        if (ps[i]) cudaFree(ps[i]);
    free(c);
}

// `h_c0` / `h_a1` are ignored (and may be null) when `ones`. Length `n` each,
// interleaved c0,c1 (2n u64). nullptr on any failure — the caller falls through
// to the host loop with the transcript untouched.
extern "C" void* zkml_gl2_ft_init(const uint64_t* h_c0, const uint64_t* h_b0,
                                  const uint64_t* h_a1, const uint64_t* h_b1, size_t n, int ones,
                                  uint64_t lam_c0, uint64_t lam_c1) {
    FtCtx* c = (FtCtx*)malloc(sizeof(FtCtx));
    if (!c) return nullptr;
    c->n = n;
    c->ones = ones;
    c->lam = (gl2){lam_c0, lam_c1};
    c->c0_cur = c->c0_nxt = c->b0_cur = c->b0_nxt = nullptr;
    c->a1_cur = c->a1_nxt = c->b1_cur = c->b1_nxt = nullptr;
    c->t = c->partials = c->d_out6 = nullptr;
    size_t full = n * 2 * sizeof(uint64_t);
    size_t half = full / 2;  // a fold output is never longer than half the input
    int ok = 1;
    ok &= (cudaMalloc(&c->b0_cur, full) == cudaSuccess);
    ok &= (cudaMalloc(&c->b0_nxt, half ? half : full) == cudaSuccess);
    ok &= (cudaMalloc(&c->b1_cur, full) == cudaSuccess);
    ok &= (cudaMalloc(&c->b1_nxt, half ? half : full) == cudaSuccess);
    if (!ones) {
        ok &= (cudaMalloc(&c->c0_cur, full) == cudaSuccess);
        ok &= (cudaMalloc(&c->c0_nxt, half ? half : full) == cudaSuccess);
        ok &= (cudaMalloc(&c->a1_cur, full) == cudaSuccess);
        ok &= (cudaMalloc(&c->a1_nxt, half ? half : full) == cudaSuccess);
    }
    ok &= (cudaMalloc(&c->t, half ? half : full) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, FT_CAP_BLOCKS * 6 * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 6 * sizeof(uint64_t)) == cudaSuccess);
    if (ok) {
        ok &= (cudaMemcpy(c->b0_cur, h_b0, full, cudaMemcpyHostToDevice) == cudaSuccess);
        ok &= (cudaMemcpy(c->b1_cur, h_b1, full, cudaMemcpyHostToDevice) == cudaSuccess);
        if (!ones) {
            ok &= (cudaMemcpy(c->c0_cur, h_c0, full, cudaMemcpyHostToDevice) == cudaSuccess);
            ok &= (cudaMemcpy(c->a1_cur, h_a1, full, cudaMemcpyHostToDevice) == cudaSuccess);
        }
    }
    if (!ok) {
        ft_free_ctx(c);
        return nullptr;
    }
    return c;
}

// H at X = 0,1,2 for the current `half`, against the weight vector `h_t`
// (`half` gl2 = 2*half u64). Writes 6 u64 to out6.
extern "C" int zkml_gl2_ft_round(void* ctx, size_t half, const uint64_t* h_t, uint64_t* out6) {
    FtCtx* c = (FtCtx*)ctx;
    if (cudaMemcpy(c->t, h_t, half * 2 * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;
    uint32_t blocks = (uint32_t)((half + FT_THREADS - 1) / FT_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > FT_CAP_BLOCKS) blocks = FT_CAP_BLOCKS;
    ft_round_kernel<<<blocks, FT_THREADS>>>(c->t, c->c0_cur, c->b0_cur, c->a1_cur, c->b1_cur,
                                            c->partials, (uint32_t)half, c->ones, c->lam);
    ft_reduce_partials<<<1, FT_THREADS>>>(c->partials, blocks, c->d_out6);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out6, c->d_out6, 6 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

// ONE launch, ONE sync, every live operand.
extern "C" int zkml_gl2_ft_fold(void* ctx, size_t half, uint64_t r_c0, uint64_t r_c1) {
    FtCtx* c = (FtCtx*)ctx;
    gl2 r = {r_c0, r_c1};
    uint32_t blocks = (uint32_t)((half + FT_THREADS - 1) / FT_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    ft_fold_kernel<<<blocks, FT_THREADS>>>(c->c0_cur, c->c0_nxt, c->b0_cur, c->b0_nxt, c->a1_cur,
                                           c->a1_nxt, c->b1_cur, c->b1_nxt, (uint32_t)half,
                                           c->ones, r);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->b0_cur; c->b0_cur = c->b0_nxt; c->b0_nxt = t;
    t = c->b1_cur; c->b1_cur = c->b1_nxt; c->b1_nxt = t;
    if (!c->ones) {
        t = c->c0_cur; c->c0_cur = c->c0_nxt; c->c0_nxt = t;
        t = c->a1_cur; c->a1_cur = c->a1_nxt; c->a1_nxt = t;
    }
    return (int)cudaGetLastError();
}

// Download c0[0], b0[0], a1[0], b1[0] (2 u64 each). The `a` outputs are left
// untouched when `ones` — the host knows they are 1.
extern "C" int zkml_gl2_ft_final(void* ctx, uint64_t* out_c0, uint64_t* out_b0, uint64_t* out_a1,
                                 uint64_t* out_b1) {
    FtCtx* c = (FtCtx*)ctx;
    cudaMemcpy(out_b0, c->b0_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_b1, c->b1_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (!c->ones) {
        cudaMemcpy(out_c0, c->c0_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_a1, c->a1_cur, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_ft_free(void* ctx) {
    if (!ctx) return;
    ft_free_ctx((FtCtx*)ctx);
}
