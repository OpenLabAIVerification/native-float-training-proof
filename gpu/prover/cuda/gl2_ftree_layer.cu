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

// field_k3: read GF(p^2), 2 u64 and (c0,c1) below as GF(p^3), 3, (c0,c1,c2).
#include "ext_field.cuh"
#include <cuda_runtime.h>
#include <cstdlib>

#define FT_THREADS 256
#define FT_CAP_BLOCKS 1024

// GF(p^2) buffers are interleaved [c0,c1] per element — the same layout as
// gl2_sumcheck3.cu and the Rust `flat()` helper.

// H(X) = Sum_k t[k] * G(X, k) at X = 0,1,2. Block-reduces into `partials`
// (6 u64 = 3 extf per block).
static __global__ void ft_round_kernel(const uint64_t* __restrict__ t,
                                       const uint64_t* __restrict__ c0,
                                       const uint64_t* __restrict__ b0,
                                       const uint64_t* __restrict__ a1,
                                       const uint64_t* __restrict__ b1,
                                       uint64_t* __restrict__ partials, uint32_t half,
                                       int ones, extf lam) {
    __shared__ extf sh0[FT_THREADS];
    __shared__ extf sh1[FT_THREADS];
    __shared__ extf sh2[FT_THREADS];
    uint32_t tid = threadIdx.x;
    extf s0 = ext_zero(), s1 = ext_zero(), s2 = ext_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        extf w = ext_ld(t, k);

        extf y00 = ext_ld(b0, 2 * k);
        extf y01 = ext_ld(b0, 2 * k + 1);
        extf y02 = ext_add(y01, ext_sub(y01, y00));
        extf y10 = ext_ld(b1, 2 * k);
        extf y11 = ext_ld(b1, 2 * k + 1);
        extf y12 = ext_add(y11, ext_sub(y11, y10));

        extf g0, g1, g2;
        if (ones) {
            // b0 + b1 + lam*(b0*b1)
            g0 = ext_add(ext_add(y00, y10), ext_mul(lam, ext_mul(y00, y10)));
            g1 = ext_add(ext_add(y01, y11), ext_mul(lam, ext_mul(y01, y11)));
            g2 = ext_add(ext_add(y02, y12), ext_mul(lam, ext_mul(y02, y12)));
        } else {
            extf x00 = ext_ld(c0, 2 * k);
            extf x01 = ext_ld(c0, 2 * k + 1);
            extf x02 = ext_add(x01, ext_sub(x01, x00));
            extf x10 = ext_ld(a1, 2 * k);
            extf x11 = ext_ld(a1, 2 * k + 1);
            extf x12 = ext_add(x11, ext_sub(x11, x10));
            // c0*b1 + a1*b0
            g0 = ext_add(ext_mul(x00, y10), ext_mul(x10, y00));
            g1 = ext_add(ext_mul(x01, y11), ext_mul(x11, y01));
            g2 = ext_add(ext_mul(x02, y12), ext_mul(x12, y02));
        }
        s0 = ext_add(s0, ext_mul(w, g0));
        s1 = ext_add(s1, ext_mul(w, g1));
        s2 = ext_add(s2, ext_mul(w, g2));
    }
    sh0[tid] = s0;
    sh1[tid] = s1;
    sh2[tid] = s2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = ext_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = ext_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = ext_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t o = 3 * EXT_D * blockIdx.x;
        ext_st(partials + o, 0, sh0[0]);
        ext_st(partials + o, 1, sh1[0]);
        ext_st(partials + o, 2, sh2[0]);
    }
}

static __global__ void ft_reduce_partials(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out6) {
    __shared__ extf sh0[FT_THREADS];
    __shared__ extf sh1[FT_THREADS];
    __shared__ extf sh2[FT_THREADS];
    uint32_t tid = threadIdx.x;
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    for (uint32_t b = tid; b < nblocks; b += blockDim.x) {
        a0 = ext_add(a0, ext_ld(partials, 3 * b));
        a1 = ext_add(a1, ext_ld(partials, 3 * b + 1));
        a2 = ext_add(a2, ext_ld(partials, 3 * b + 2));
    }
    sh0[tid] = a0;
    sh1[tid] = a1;
    sh2[tid] = a2;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = ext_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = ext_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = ext_add(sh2[tid], sh2[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ext_st(out6, 0, sh0[0]);
        ext_st(out6, 1, sh1[0]);
        ext_st(out6, 2, sh2[0]);
    }
}

// ONE launch, ping-pong, all live operands: dst[k] = src[2k] + r*(src[2k+1]-src[2k]).
// `ones` skips the two `a` pairs, which do not exist on that path.
static __global__ void ft_fold_kernel(const uint64_t* __restrict__ c0s, uint64_t* __restrict__ c0d,
                                      const uint64_t* __restrict__ b0s, uint64_t* __restrict__ b0d,
                                      const uint64_t* __restrict__ a1s, uint64_t* __restrict__ a1d,
                                      const uint64_t* __restrict__ b1s, uint64_t* __restrict__ b1d,
                                      uint32_t half, int ones, extf r) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < half;
         k += gridDim.x * blockDim.x) {
        extf v0 = ext_ld(b0s, 2 * k);
        extf v1 = ext_ld(b0s, 2 * k + 1);
        extf v = ext_add(v0, ext_mul(r, ext_sub(v1, v0)));
        ext_st(b0d, k, v);
        v0 = ext_ld(b1s, 2 * k);
        v1 = ext_ld(b1s, 2 * k + 1);
        v = ext_add(v0, ext_mul(r, ext_sub(v1, v0)));
        ext_st(b1d, k, v);
        if (!ones) {
            v0 = ext_ld(c0s, 2 * k);
            v1 = ext_ld(c0s, 2 * k + 1);
            v = ext_add(v0, ext_mul(r, ext_sub(v1, v0)));
            ext_st(c0d, k, v);
            v0 = ext_ld(a1s, 2 * k);
            v1 = ext_ld(a1s, 2 * k + 1);
            v = ext_add(v0, ext_mul(r, ext_sub(v1, v0)));
            ext_st(a1d, k, v);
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
    int pinned;
    extf lam;
};

extern "C" int zkml_xfer_h2d(void* d, const void* h, size_t bytes);

// Nonzero on success. With pinned off this is the plain copy.
static int ft_upload(const FtCtx* c, void* d, const void* h, size_t bytes) {
    if (c->pinned) return zkml_xfer_h2d(d, h, bytes) == 0;
    return cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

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
static void* ft_init(const uint64_t* h_c0, const uint64_t* h_b0, const uint64_t* h_a1,
                     const uint64_t* h_b1, size_t n, int ones, const uint64_t* lam, int pinned) {
    FtCtx* c = (FtCtx*)malloc(sizeof(FtCtx));
    if (!c) return nullptr;
    c->n = n;
    c->ones = ones;
    c->pinned = pinned;
    c->lam = ext_from_ptr(lam);
    c->c0_cur = c->c0_nxt = c->b0_cur = c->b0_nxt = nullptr;
    c->a1_cur = c->a1_nxt = c->b1_cur = c->b1_nxt = nullptr;
    c->t = c->partials = c->d_out6 = nullptr;
    size_t full = n * EXT_D * sizeof(uint64_t);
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
    ok &= (cudaMalloc(&c->partials, FT_CAP_BLOCKS * 3 * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 3 * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    if (ok) {
        ok &= ft_upload(c, c->b0_cur, h_b0, full);
        ok &= ft_upload(c, c->b1_cur, h_b1, full);
        if (!ones) {
            ok &= ft_upload(c, c->c0_cur, h_c0, full);
            ok &= ft_upload(c, c->a1_cur, h_a1, full);
        }
    }
    if (!ok) {
        ft_free_ctx(c);
        return nullptr;
    }
    return c;
}

extern "C" void* zkml_gl2_ft_init(const uint64_t* h_c0, const uint64_t* h_b0,
                                  const uint64_t* h_a1, const uint64_t* h_b1, size_t n, int ones,
                                  const uint64_t* lam) {
    return ft_init(h_c0, h_b0, h_a1, h_b1, n, ones, lam, 0);
}

extern "C" void* zkml_gl2_ft_init_pinned(const uint64_t* h_c0, const uint64_t* h_b0,
                                         const uint64_t* h_a1, const uint64_t* h_b1, size_t n,
                                         int ones, const uint64_t* lam) {
    return ft_init(h_c0, h_b0, h_a1, h_b1, n, ones, lam, 1);
}

// H at X = 0,1,2 for the current `half`, against the weight vector `h_t`
// (`half` extf = 2*half u64). Writes 6 u64 to out6.
extern "C" int zkml_gl2_ft_round(void* ctx, size_t half, const uint64_t* h_t, uint64_t* out6) {
    FtCtx* c = (FtCtx*)ctx;
    if (!ft_upload(c, c->t, h_t, half * EXT_D * sizeof(uint64_t))) return -1;
    uint32_t blocks = (uint32_t)((half + FT_THREADS - 1) / FT_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > FT_CAP_BLOCKS) blocks = FT_CAP_BLOCKS;
    ft_round_kernel<<<blocks, FT_THREADS>>>(c->t, c->c0_cur, c->b0_cur, c->a1_cur, c->b1_cur,
                                            c->partials, (uint32_t)half, c->ones, c->lam);
    ft_reduce_partials<<<1, FT_THREADS>>>(c->partials, blocks, c->d_out6);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    cudaMemcpy(out6, c->d_out6, 3 * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

static void ft_fold_launch(FtCtx* c, size_t half, const uint64_t* r_in) {
    extf r = ext_from_ptr(r_in);
    uint32_t blocks = (uint32_t)((half + FT_THREADS - 1) / FT_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    ft_fold_kernel<<<blocks, FT_THREADS>>>(c->c0_cur, c->c0_nxt, c->b0_cur, c->b0_nxt, c->a1_cur,
                                           c->a1_nxt, c->b1_cur, c->b1_nxt, (uint32_t)half,
                                           c->ones, r);
}

static void ft_fold_swap(FtCtx* c) {
    uint64_t* t;
    t = c->b0_cur; c->b0_cur = c->b0_nxt; c->b0_nxt = t;
    t = c->b1_cur; c->b1_cur = c->b1_nxt; c->b1_nxt = t;
    if (!c->ones) {
        t = c->c0_cur; c->c0_cur = c->c0_nxt; c->c0_nxt = t;
        t = c->a1_cur; c->a1_cur = c->a1_nxt; c->a1_nxt = t;
    }
}

// ONE launch, ONE sync, every live operand.
extern "C" int zkml_gl2_ft_fold(void* ctx, size_t half, const uint64_t* r_in) {
    FtCtx* c = (FtCtx*)ctx;
    ft_fold_launch(c, half, r_in);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return (int)err;
    ft_fold_swap(c);
    return (int)cudaGetLastError();
}

// No sync: the next copy or sync on this stream waits for the launch.
extern "C" int zkml_gl2_ft_fold_nosync(void* ctx, size_t half, const uint64_t* r_in) {
    FtCtx* c = (FtCtx*)ctx;
    ft_fold_launch(c, half, r_in);
    ft_fold_swap(c);
    return (int)cudaGetLastError();
}

// Download c0[0], b0[0], a1[0], b1[0] (2 u64 each). The `a` outputs are left
// untouched when `ones` — the host knows they are 1.
extern "C" int zkml_gl2_ft_final(void* ctx, uint64_t* out_c0, uint64_t* out_b0, uint64_t* out_a1,
                                 uint64_t* out_b1) {
    FtCtx* c = (FtCtx*)ctx;
    cudaMemcpy(out_b0, c->b0_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_b1, c->b1_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (!c->ones) {
        cudaMemcpy(out_c0, c->c0_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_a1, c->a1_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_ft_free(void* ctx) {
    if (!ctx) return;
    ft_free_ctx((FtCtx*)ctx);
}
