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

// field_k3: read GF(p^2), 2 u64 and (c0,c1) below as GF(p^3), 3, (c0,c1,c2).
#include "ext_field.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <mutex>

#define SC_THREADS 256
#define SC_CAP_BLOCKS 1024  // partials buffer bound; grid-stride covers any half
#define SC_CACHE_MAX_BYTES ((size_t)32u * 1024u * 1024u)

static inline size_t sc_align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

struct SlabCache {
    std::mutex mu;
    void* ptr = nullptr;
    size_t cap = 0;
};
static SlabCache g_sc_cache;
static SlabCache g_msc_cache;

static void* slab_take(SlabCache& sc, size_t need, size_t* out_cap, bool* out_clean) {
    {
        std::lock_guard<std::mutex> lk(sc.mu);
        if (sc.ptr && sc.cap >= need) {
            void* p = sc.ptr;
            *out_cap = sc.cap;
            sc.ptr = nullptr;
            sc.cap = 0;
            *out_clean = true;
            return p;
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, need) != cudaSuccess) return nullptr;
    *out_cap = need;
    *out_clean = false;
    return p;
}

static void slab_give(SlabCache& sc, void* p, size_t cap, size_t max_cap) {
    if (!p) return;
    void* drop = nullptr;
    if (cap <= max_cap) {
        std::lock_guard<std::mutex> lk(sc.mu);
        if (!sc.ptr) {
            sc.ptr = p;
            sc.cap = cap;
            return;
        } else if (cap > sc.cap) {
            drop = sc.ptr;
            sc.ptr = p;
            sc.cap = cap;
        } else {
            drop = p;
        }
    } else {
        drop = p;
    }
    if (drop) cudaFree(drop);
}

// GF(p^2) buffers are interleaved [c0,c1] per element (2 u64/element), matching
// the Rust flatten (e.c0, e.c1).

// Round poly for Sum f*g over `half` pairs: each pair k contributes
//   s0 += f[2k]  *g[2k]
//   s1 += f[2k+1]*g[2k+1]
//   s2 += (2 f[2k+1]-f[2k])*(2 g[2k+1]-g[2k])
// Block-reduces into `partials` (6 u64 = 3 extf per block).
static __global__ void sc_round_kernel(const uint64_t* __restrict__ f, const uint64_t* __restrict__ g,
                                       uint64_t* __restrict__ partials, uint32_t half) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        extf f0 = ext_ld(f, 2 * k);
        extf f1 = ext_ld(f, 2 * k + 1);
        extf g0 = ext_ld(g, 2 * k);
        extf g1 = ext_ld(g, 2 * k + 1);
        a0 = ext_add(a0, ext_mul(f0, g0));
        a1 = ext_add(a1, ext_mul(f1, g1));
        extf f2 = ext_sub(ext_add(f1, f1), f0);
        extf g2 = ext_sub(ext_add(g1, g1), g0);
        a2 = ext_add(a2, ext_mul(f2, g2));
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
        ext_st(partials, 3 * blockIdx.x, sh0[0]);
        ext_st(partials, 3 * blockIdx.x + 1, sh1[0]);
        ext_st(partials, 3 * blockIdx.x + 2, sh2[0]);
    }
}

// Single-block final reduction of the per-block partials into out6 (3 extf).
static __global__ void sc_reduce_partials(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out6) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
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

// Ping-pong fold: dst[k] = src[2k] + r*(src[2k+1]-src[2k]) for k in [0,half).
static __global__ void sc_fold_kernel(const uint64_t* __restrict__ src, uint64_t* __restrict__ dst,
                                      uint32_t half, extf r) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half) return;
    extf e0 = ext_ld(src, 2 * k);
    extf e1 = ext_ld(src, 2 * k + 1);
    extf v = ext_add(e0, ext_mul(r, ext_sub(e1, e0)));
    ext_st(dst, k, v);
}

// Device state held resident across the whole sum-check (single contiguous slab).
struct ScCtx {
    void* slab;
    size_t slab_cap;
    size_t total_bytes;
    uint64_t* f_cur;
    uint64_t* f_nxt;
    uint64_t* g_cur;
    uint64_t* g_nxt;
    uint64_t* partials;  // SC_CAP_BLOCKS * 6
    uint64_t* d_out6;
    size_t n;  // element count (power of two)
};

static ScCtx* sc_alloc_ctx(size_t n, bool async_zero) {
    ScCtx* c = (ScCtx*)malloc(sizeof(ScCtx));
    if (!c) return nullptr;
    c->n = n;
    size_t b_vec = sc_align256(n * EXT_D * sizeof(uint64_t));
    size_t b_part = sc_align256((size_t)SC_CAP_BLOCKS * 3 * EXT_D * sizeof(uint64_t));
    size_t b_out = sc_align256(3 * EXT_D * sizeof(uint64_t));
    size_t off_gcur = b_vec;
    size_t off_fnxt = off_gcur + b_vec;
    size_t off_gnxt = off_fnxt + b_vec;
    size_t off_part = off_gnxt + b_vec;
    size_t off_out = off_part + b_part;
    size_t total = off_out + b_out;
    bool clean = false;
    size_t cap = 0;
    void* slab = slab_take(g_sc_cache, total, &cap, &clean);
    if (!slab) {
        free(c);
        return nullptr;
    }
    char* base = (char*)slab;
    c->slab = slab;
    c->slab_cap = cap;
    c->total_bytes = total;
    c->f_cur = (uint64_t*)(base);
    c->g_cur = (uint64_t*)(base + off_gcur);
    c->f_nxt = (uint64_t*)(base + off_fnxt);
    c->g_nxt = (uint64_t*)(base + off_gnxt);
    c->partials = (uint64_t*)(base + off_part);
    c->d_out6 = (uint64_t*)(base + off_out);
    if (!clean) {
        size_t zero_len = total - off_fnxt;
        cudaError_t e = async_zero
            ? cudaMemsetAsync(base + off_fnxt, 0, zero_len, cudaStreamLegacy)
            : cudaMemset(base + off_fnxt, 0, zero_len);
        if (e != cudaSuccess) {
            cudaFree(slab);
            free(c);
            return nullptr;
        }
    }
    return c;
}

// Allocate device state and upload f,g (interleaved c0,c1, length n each -> 2n
// u64). Returns an opaque handle or nullptr on failure.
extern "C" void* zkml_gl2_sc_init(const uint64_t* h_f, const uint64_t* h_g, size_t n) {
    ScCtx* c = sc_alloc_ctx(n, false);
    if (!c) return nullptr;
    size_t bytes = n * EXT_D * sizeof(uint64_t);
    cudaMemcpy(c->f_cur, h_f, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(c->g_cur, h_g, bytes, cudaMemcpyHostToDevice);
    return c;
}

// Like zkml_gl2_sc_init but f,g are DEVICE pointers (from a resident
// zkml_gl2_restrict_dev2) -- device-to-device copy, so the O(2^n) operands never
// cross the bus H->D. This is the consuming half of the restrict->sum-check seam
// fix. d_f,d_g are NOT freed here (caller owns them). nullptr on failure.
extern "C" void* zkml_gl2_sc_init_dev(const uint64_t* d_f, const uint64_t* d_g, size_t n) {
    ScCtx* c = sc_alloc_ctx(n, true);
    if (!c) return nullptr;
    size_t bytes = n * EXT_D * sizeof(uint64_t);
    cudaMemcpyAsync(c->f_cur, d_f, bytes, cudaMemcpyDeviceToDevice, cudaStreamLegacy);
    cudaMemcpyAsync(c->g_cur, d_g, bytes, cudaMemcpyDeviceToDevice, cudaStreamLegacy);
    return c;
}

// Compute the round poly for the current `half` (= current_len/2); writes 6 u64
// (s0.c0,s0.c1, s1.c0,s1.c1, s2.c0,s2.c1) to out6.
extern "C" int zkml_gl2_sc_round(void* ctx, size_t half, uint64_t* out6) {
    ScCtx* c = (ScCtx*)ctx;
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > SC_CAP_BLOCKS) blocks = SC_CAP_BLOCKS;
    if (blocks == 1) {
        sc_round_kernel<<<1, SC_THREADS>>>(c->f_cur, c->g_cur, c->d_out6, (uint32_t)half);
    } else {
        sc_round_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->g_cur, c->partials, (uint32_t)half);
        sc_reduce_partials<<<1, SC_THREADS>>>(c->partials, blocks, c->d_out6);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(out6, c->d_out6, 3 * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)err;
}

// Fold both f and g by challenge r=(r_c0,r_c1) at the current `half`, ping-pong
// swapping cur/nxt so the next round reads the folded state in place.
extern "C" int zkml_gl2_sc_fold(void* ctx, size_t half, const uint64_t* r_in) {
    ScCtx* c = (ScCtx*)ctx;
    extf r = ext_from_ptr(r_in);
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    sc_fold_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->f_nxt, (uint32_t)half, r);
    sc_fold_kernel<<<blocks, SC_THREADS>>>(c->g_cur, c->g_nxt, (uint32_t)half, r);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    return 0;
}

// Download the final folded scalars f[0], g[0] (2 u64 each).
extern "C" int zkml_gl2_sc_final(void* ctx, uint64_t* out_f2, uint64_t* out_g2) {
    ScCtx* c = (ScCtx*)ctx;
    cudaMemcpy(out_f2, c->f_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_g2, c->g_cur, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)cudaGetLastError();
}

extern "C" void zkml_gl2_sc_free(void* ctx) {
    if (!ctx) return;
    ScCtx* c = (ScCtx*)ctx;
    if (c->slab) {
        if (c->slab_cap <= SC_CACHE_MAX_BYTES
            && cudaMemsetAsync(c->slab, 0, c->total_bytes, cudaStreamLegacy) == cudaSuccess
            && cudaStreamSynchronize(cudaStreamLegacy) == cudaSuccess) {
            slab_give(g_sc_cache, c->slab, c->slab_cap, SC_CACHE_MAX_BYTES);
        } else {
            cudaFree(c->slab);
        }
    }
    free(c);
}

// Free with a zeroing of every device buffer first (R-SC3: the operands of a
// masked sum-check are secret). Returns 0, or 1 if a device call failed; the
// buffers are freed in every case.
extern "C" int zkml_gl2_sc_free_scrub(void* ctx) {
    if (!ctx) return 0;
    ScCtx* c = (ScCtx*)ctx;
    int rc = 0;
    if (c->slab && cudaMemsetAsync(c->slab, 0, c->total_bytes, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (c->slab) {
        if (rc == 0) {
            slab_give(g_sc_cache, c->slab, c->slab_cap, SC_CACHE_MAX_BYTES);
        } else {
            cudaFree(c->slab);
        }
    }
    free(c);
    return rc;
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
// extf-offset h·slot in every buffer (slot = 2^n, the FULL arity). Folding
// shrinks the active prefix of each slot but never the slot base, so the next
// round reads the folded state in place at the same base.
// ===========================================================================

// Per-round round poly for ALL m instances in ONE 2-D launch. grid.x = half-
// chunks (grid-stride within an instance), grid.y = instance h. Each block
// emits its (s0,s1,s2) block-partial for instance h at
// partials[(h·SC_CAP_BLOCKS + blockIdx.x)·6]. `slot` = extf elements per
// instance (full 2^n); f_all/g_all are m·slot extf contiguous (2 u64 each).
static __global__ void bsc_round_kernel(const uint64_t* __restrict__ f_all,
                                        const uint64_t* __restrict__ g_all,
                                        uint64_t* __restrict__ partials, uint32_t half,
                                        uint32_t slot) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    uint32_t h = blockIdx.y;
    const uint64_t* f = f_all + (size_t)h * slot * EXT_D;
    const uint64_t* g = g_all + (size_t)h * slot * EXT_D;
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t k = blockIdx.x * blockDim.x + tid; k < half; k += stride) {
        extf f0 = ext_ld(f, 2 * k);
        extf f1 = ext_ld(f, 2 * k + 1);
        extf g0 = ext_ld(g, 2 * k);
        extf g1 = ext_ld(g, 2 * k + 1);
        a0 = ext_add(a0, ext_mul(f0, g0));
        a1 = ext_add(a1, ext_mul(f1, g1));
        extf f2 = ext_sub(ext_add(f1, f1), f0);
        extf g2 = ext_sub(ext_add(g1, g1), g0);
        a2 = ext_add(a2, ext_mul(f2, g2));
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
        uint32_t o = (h * SC_CAP_BLOCKS + blockIdx.x) * 3 * EXT_D;
        ext_st(partials + o, 0, sh0[0]);
        ext_st(partials + o, 1, sh1[0]);
        ext_st(partials + o, 2, sh2[0]);
    }
}

// Single-block WEIGHTED reduce: combined = Σ_{h,b} powers[h]·partial[h][b],
// i.e. the α-combined degree-2 round poly. `powers` is 2m u64 (extf per
// instance). Distributivity makes this bit-identical to Σ_h powers[h]·rp_h.
static __global__ void bsc_reduce_partials(const uint64_t* __restrict__ partials,
                                           const uint64_t* __restrict__ powers, uint32_t m,
                                           uint32_t nblocks, uint64_t* __restrict__ out6) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
    uint32_t tid = threadIdx.x;
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    uint32_t total = m * nblocks;
    for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
        uint32_t h = idx / nblocks;
        uint32_t b = idx % nblocks;
        uint32_t o = (h * SC_CAP_BLOCKS + b) * 3 * EXT_D;
        extf w = ext_ld(powers, h);
        a0 = ext_add(a0, ext_mul(w, ext_ld(partials + o, 0)));
        a1 = ext_add(a1, ext_mul(w, ext_ld(partials + o, 1)));
        a2 = ext_add(a2, ext_mul(w, ext_ld(partials + o, 2)));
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

// ONE-launch ping-pong fold of BOTH f and g for ALL m instances: grid-stride
// over m·half, instance = idx/half. dst[k] = src[2k] + r·(src[2k+1]-src[2k]).
static __global__ void bsc_fold_kernel(const uint64_t* __restrict__ fsrc, uint64_t* __restrict__ fdst,
                                       const uint64_t* __restrict__ gsrc, uint64_t* __restrict__ gdst,
                                       uint32_t m, uint32_t half, uint32_t slot, extf r) {
    uint32_t total = m * half;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        uint32_t h = idx / half;
        uint32_t k = idx % half;
        size_t base = (size_t)h * slot * EXT_D;
        extf fe0 = ext_ld(fsrc + base, 2 * k);
        extf fe1 = ext_ld(fsrc + base, 2 * k + 1);
        extf fv = ext_add(fe0, ext_mul(r, ext_sub(fe1, fe0)));
        ext_st(fdst + base, k, fv);
        extf ge0 = ext_ld(gsrc + base, 2 * k);
        extf ge1 = ext_ld(gsrc + base, 2 * k + 1);
        extf gv = ext_add(ge0, ext_mul(r, ext_sub(ge1, ge0)));
        ext_st(gdst + base, k, gv);
    }
}

// Gather each instance's folded scalar f[0],g[0] into contiguous out (2m u64).
static __global__ void bsc_gather_finals(const uint64_t* __restrict__ f_cur,
                                         const uint64_t* __restrict__ g_cur, uint32_t m,
                                         uint32_t slot, uint64_t* __restrict__ out_f,
                                         uint64_t* __restrict__ out_g) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= m) return;
    size_t base = (size_t)h * slot * EXT_D;
    ext_st(out_f, h, ext_ld(f_cur + base, 0));
    ext_st(out_g, h, ext_ld(g_cur + base, 0));
}

// m instances held resident CONTIGUOUSLY (instance h at extf-offset h·len).
struct BatchScCtx {
    uint64_t* f_cur;
    uint64_t* f_nxt;
    uint64_t* g_cur;
    uint64_t* g_nxt;
    uint64_t* powers;    // 2m u64 (extf per instance)
    uint64_t* partials;  // m · SC_CAP_BLOCKS · 6
    uint64_t* d_out6;    // α-combined round poly (6 u64)
    uint64_t* d_fin_f;   // 2m u64 gathered finals
    uint64_t* d_fin_g;   // 2m u64
    uint32_t m;
    size_t len;  // 2^n = slot size in extf
};

// Shared allocator for both init paths. `dir` = cudaMemcpyHostToDevice or
// cudaMemcpyDeviceToDevice for the f,g load. Returns nullptr on any failure.
static void* bsc_alloc(const uint64_t* f_all, const uint64_t* g_all, size_t m, size_t n,
                       cudaMemcpyKind dir) {
    BatchScCtx* c = (BatchScCtx*)malloc(sizeof(BatchScCtx));
    if (!c) return nullptr;
    c->m = (uint32_t)m;
    c->len = (size_t)1 << n;
    size_t bytes = m * c->len * EXT_D * sizeof(uint64_t);
    c->f_cur = c->f_nxt = c->g_cur = c->g_nxt = nullptr;
    c->powers = c->partials = c->d_out6 = c->d_fin_f = c->d_fin_g = nullptr;
    int ok = 1;
    ok &= (cudaMalloc(&c->f_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->f_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_cur, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->g_nxt, bytes) == cudaSuccess);
    ok &= (cudaMalloc(&c->powers, m * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->partials, m * SC_CAP_BLOCKS * 3 * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_out6, 3 * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_fin_f, m * EXT_D * sizeof(uint64_t)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_fin_g, m * EXT_D * sizeof(uint64_t)) == cudaSuccess);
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

// Allocate + upload m instances (host operands, contiguous m·2^n extf each).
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

// Upload the m RLC powers (α^h) as 2m u64 (extf per instance).
extern "C" int zkml_gl2_bsc_set_powers(void* ctx, const uint64_t* powers) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    cudaMemcpy(c->powers, powers, c->m * EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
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
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(out6, c->d_out6, 3 * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)err;
}

// Fold ALL m instances' f and g by r in ONE launch, ping-pong swapping cur/nxt.
extern "C" int zkml_gl2_bsc_fold(void* ctx, size_t half, const uint64_t* r_in) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    extf r = ext_from_ptr(r_in);
    size_t total = (size_t)c->m * half;
    uint32_t blocks = (uint32_t)((total + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;  // grid-stride covers the rest
    bsc_fold_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->f_nxt, c->g_cur, c->g_nxt, c->m,
                                            (uint32_t)half, (uint32_t)c->len, r);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    return 0;
}

// Download the m folded scalar finals f_h[0], g_h[0] (interleaved c0,c1) — 2m
// u64 each into out_f/out_g.
extern "C" int zkml_gl2_bsc_finals(void* ctx, uint64_t* out_f, uint64_t* out_g) {
    BatchScCtx* c = (BatchScCtx*)ctx;
    uint32_t blocks = (c->m + SC_THREADS - 1) / SC_THREADS;
    if (blocks < 1) blocks = 1;
    bsc_gather_finals<<<blocks, SC_THREADS>>>(c->f_cur, c->g_cur, c->m, (uint32_t)c->len,
                                              c->d_fin_f, c->d_fin_g);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(out_f, c->d_fin_f, c->m * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(out_g, c->d_fin_g, c->m * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)err;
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

// ===========================================================================
// MSCDEV item 3a: the masked sum-check round on the device. The mask words
// (secret) are in a device buffer, the unmasked round values g_j(0..2) stay in
// d_out6 and are zeroed by the mask kernel; only the masked values h_j (and the
// public mu0, mu_t) cross to the host. Host form of every formula:
// zkml-reduction/src/skel/msc_prove.rs MaskedSc (round_d, fold, mu_t_d).
//   h_j(t) = eps g_j(t) + 2^(k-j-1) (sprev + s_j(t)) + [k-j>=2] 2^(k-j-2) tail_j
//   tail_j = sum_{q>j} (s_q(0)+s_q(1)),  mu_t = 2^(k-1) sum_j (s_j(0)+s_j(1)).
// g_j(t) for t>2 is the degree 2 extension g(t) = 3g(t-1) - 3g(t-2) + g(t-3).
// Layout of the mask words (D7): round j starts at coefficient D_j = sum_{i<j}
// (d'_i+1), each coefficient EXT_D words.
// ===========================================================================

#define MSC_DMAX 7

struct MscState {
    void* slab;
    size_t slab_cap;
    size_t secret_end;
    uint64_t* d_effs;   // SECRET: sum_j (d'_j+1) coefficients
    uint64_t* d_tail;   // SECRET: k ext values
    uint64_t* d_sprev;  // SECRET: 1 ext value
    uint64_t* d_pub;    // SECRET (SIGS): [0] mu_t, [1] mu0, [2+t] h_j(t)
    uint32_t* d_meta;   // PUBLIC: k pairs (d'_j, D_j)
    uint32_t meta_h[128]; // PUBLIC host copy held until free_scrub syncs
    size_t k;
    size_t ncoef;
    uint32_t base;      // base degree of the product round: 2 (two operands) or 3 (three)
    uint32_t degs_h[64]; // PUBLIC host copy of d'_j (no device read for it)
    // Z-L7 atoms (M-X146): A = V + m kappa(r_t) on operand atom_op at round atom_t.
    uint32_t natoms;
    uint32_t atom_t[2], atom_op[2]; // PUBLIC
    uint64_t* d_atom_m;      // SECRET: natoms ext values (null until set_atoms)
    uint64_t* d_q;           // SECRET: natoms * 4 ext values (null until set_atoms)
    uint64_t* d_atom_m_slot; // pre-reserved slab slot for d_atom_m
    uint64_t* d_q_slot;      // pre-reserved slab slot for d_q
    int pending_fold;        // 1 when fold of pf_j is deferred into next small round
    uint32_t pf_j;
    uint32_t pf_half;
    extf pf_r;
};

// D2H probe (P-CLAIM-78 GPU-NATIVE line): every protocol copy of the masked rounds goes through
// zkml_msc_d2h; the counters give calls and bytes. The nz counters of the scrub controls are apart.
static unsigned long long g_msc_d2h_calls = 0, g_msc_d2h_bytes = 0, g_msc_nz_calls = 0;
// Test hooks (poison row, mutant): a capture log of every word that crosses D2H, and a switch that
// restores the pre-fix mu0 copy at every round. Both are off by default and set only by tests.
static int g_msc_cap_on = 0;
#ifdef MSC_TEST_HOOKS_ON  // only the msc_test_hooks cargo feature defines it (build.rs)
static int g_msc_mut_mu0 = 0;
extern "C" void zkml_msc_test_mut_mu0(int on) { g_msc_mut_mu0 = on; }
static int g_msc_skip_pub_scrub = 0;  // control: the scrub leaves d_pub unzeroed
extern "C" void zkml_msc_test_skip_pub_scrub(int on) { g_msc_skip_pub_scrub = on; }
#define MSC_PUB_SCRUB_ON() (!g_msc_skip_pub_scrub)
#define MSC_MU0_COPY(j) ((j) == 0 || g_msc_mut_mu0)
#else
#define MSC_MU0_COPY(j) ((j) == 0)
#define MSC_PUB_SCRUB_ON() (1)
#endif
static unsigned long long g_msc_cap[8192];
static size_t g_msc_cap_n = 0;
extern "C" void zkml_msc_test_capture(int on) { g_msc_cap_on = on; g_msc_cap_n = 0; }
extern "C" size_t zkml_msc_test_capture_get(unsigned long long* out, size_t max) {
    size_t n = g_msc_cap_n < max ? g_msc_cap_n : max;
    for (size_t i = 0; i < n; ++i) out[i] = g_msc_cap[i];
    return n;
}
static std::mutex g_msc_pin_mu;
static void* g_msc_pin = nullptr;
static constexpr size_t MSC_PIN_BYTES = 512;

extern "C" cudaError_t zkml_msc_d2h(void* dst, const void* src, size_t bytes) {
    ++g_msc_d2h_calls; g_msc_d2h_bytes += bytes;
    cudaError_t e;
    if (bytes > 0 && bytes <= MSC_PIN_BYTES) {
        std::lock_guard<std::mutex> lk(g_msc_pin_mu);
        if (!g_msc_pin) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, MSC_PIN_BYTES, cudaHostAllocDefault) == cudaSuccess) g_msc_pin = p;
            else (void)cudaGetLastError();
        }
        if (g_msc_pin) {
            e = cudaMemcpyAsync(g_msc_pin, src, bytes, cudaMemcpyDeviceToHost, cudaStreamLegacy);
            if (e == cudaSuccess) e = cudaStreamSynchronize(cudaStreamLegacy);
            if (e == cudaSuccess) {
                memcpy(dst, g_msc_pin, bytes);
                volatile unsigned char* vp = (volatile unsigned char*)g_msc_pin;
                for (size_t i = 0; i < bytes; ++i) vp[i] = 0;
            }
        } else {
            e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
        }
    } else {
        e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    }
    if (e == cudaSuccess && g_msc_cap_on) {
        const unsigned long long* w = (const unsigned long long*)dst;
        for (size_t i = 0; i < bytes / 8 && g_msc_cap_n < 8192; ++i) g_msc_cap[g_msc_cap_n++] = w[i];
    }
    return e;
}
extern "C" void zkml_msc_d2h_reset() { g_msc_d2h_calls = g_msc_d2h_bytes = g_msc_nz_calls = 0; }
extern "C" void zkml_msc_d2h_stats(unsigned long long* calls, unsigned long long* bytes, unsigned long long* nz) {
    *calls = g_msc_d2h_calls; *bytes = g_msc_d2h_bytes; *nz = g_msc_nz_calls;
}


static __device__ __forceinline__ extf msc_ev(const uint64_t* coef, uint32_t deg, extf t) {
    extf a = ext_zero();
    for (int e = (int)deg; e >= 0; --e) a = ext_add(ext_mul(a, t), ext_ld(coef, (size_t)e));
    return a;
}

static __device__ __forceinline__ extf msc_pow2(uint32_t n) { return ext_from_base(1ULL << n); }

// tails and mu_t, 1 thread (k <= 64).
static __global__ void msc_prep_kernel(const uint64_t* __restrict__ effs, const uint32_t* __restrict__ meta,
                                       uint64_t* __restrict__ tail, uint64_t* __restrict__ pub, uint32_t k) {
    extf acc = ext_zero();
    for (int j = (int)k - 1; j >= 0; --j) {
        ext_st(tail, (size_t)j, acc);
        uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
        const uint64_t* c = effs + (size_t)off * EXT_D;
        acc = ext_add(acc, ext_add(msc_ev(c, deg, ext_zero()), msc_ev(c, deg, ext_one())));
    }
    ext_st(pub, 0, ext_mul(msc_pow2(k - 1), acc));
}

// h_j from the unmasked g_j(0..2) in out6, 1 thread; zeroes out6 after the read.
// Registers only: no array indexed by t, so no secret value lands in local memory.
static __global__ void msc_h_kernel(uint64_t* __restrict__ out6, const uint64_t* __restrict__ effs,
                                    const uint64_t* __restrict__ tail, const uint64_t* __restrict__ sprev,
                                    const uint32_t* __restrict__ meta, uint64_t* __restrict__ pub,
                                    uint32_t j, uint32_t k, extf eps, uint32_t base,
                                    const uint64_t* __restrict__ atom_m, uint64_t* __restrict__ atom_q) {
    extf p0 = ext_ld(out6, 0), p1 = ext_ld(out6, 1), p2 = ext_ld(out6, 2);
    extf p3 = ext_zero();
    if (base == 3) p3 = ext_ld(out6, 3);
    uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
    ext_st(pub, 1, ext_add(p0, p1));
    const uint64_t* c = effs + (size_t)off * EXT_D;
    extf sp = ext_ld(sprev, 0);
    extf w1 = msc_pow2(k - j - 1);
    extf tl = ext_ld(tail, (size_t)j);
    // Atom round: extra(t) = m kappa(t) Q(t), kappa(t) = t (1 - t), Q of degree base-1 from
    // atom_q[0..base-1]. Registers only.
    extf am = ext_zero(), qa = ext_zero(), qb = ext_zero(), qc = ext_zero();
    if (atom_m) { am = ext_ld(atom_m, 0); qa = ext_ld(atom_q, 0); qb = ext_ld(atom_q, 1); if (base == 3) qc = ext_ld(atom_q, 2); }
    extf q0 = qa, q1 = qb, q2 = qc;
    for (uint32_t t = 0; t <= deg; ++t) {
        extf gt;
        if (t == 0) gt = p0;
        else if (t == 1) gt = p1;
        else if (t == 2) gt = p2;
        else if (t == 3 && base == 3) gt = p3;
        else if (base == 2) {
            extf a3 = ext_add(ext_add(p2, p2), p2), b3 = ext_add(ext_add(p1, p1), p1);
            gt = ext_add(ext_sub(a3, b3), p0);
            p0 = p1; p1 = p2; p2 = gt;
        } else {
            // cubic extension: g(t) = 4g(t-1) - 6g(t-2) + 4g(t-3) - g(t-4)
            extf p3x2 = ext_add(p3, p3), p2x2 = ext_add(p2, p2), p1x2 = ext_add(p1, p1);
            extf a4 = ext_add(p3x2, p3x2);                        // 4 g(t-1)
            extf c6 = ext_add(ext_add(p2x2, p2x2), p2x2);         // 6 g(t-2)
            extf b4 = ext_add(p1x2, p1x2);                        // 4 g(t-3)
            gt = ext_sub(ext_add(ext_sub(a4, c6), b4), p0);
            p0 = p1; p1 = p2; p2 = p3; p3 = gt;
        }
        extf sj = msc_ev(c, deg, ext_from_base((uint64_t)t));
        extf hv = ext_add(ext_mul(eps, gt), ext_mul(w1, ext_add(sp, sj)));
        if (k - j >= 2) hv = ext_add(hv, ext_mul(msc_pow2(k - j - 2), tl));
        if (atom_m) {
            extf qt;
            if (t == 0) qt = q0;
            else if (t == 1) qt = q1;
            else if (t == 2 && base == 3) qt = q2;
            else if (base == 2) { qt = ext_sub(ext_add(qb, qb), qa); qa = qb; qb = qt; }
            else {
                extf c3 = ext_sub(qc, qb);
                c3 = ext_add(ext_add(c3, c3), c3);
                qt = ext_add(c3, qa);
                qa = qb; qb = qc; qc = qt;
            }
            if (t >= 2) {
                extf kt = ext_neg(ext_from_base((uint64_t)t * (uint64_t)(t - 1)));
                hv = ext_add(hv, ext_mul(eps, ext_mul(ext_mul(am, kt), qt)));
            }
        }
        ext_st(pub, (size_t)(2 + t), hv);
    }
    if (atom_m) for (uint32_t i = 0; i < 4 * EXT_D; ++i) atom_q[i] = 0;
    for (uint32_t i = 0; i < (base + 1) * EXT_D; ++i) out6[i] = 0;
}

// sprev += s_j(r).
static __global__ void msc_fold_kernel(const uint64_t* __restrict__ effs, const uint32_t* __restrict__ meta,
                                       uint64_t* __restrict__ sprev, uint32_t j, extf r) {
    uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
    extf s = msc_ev(effs + (size_t)off * EXT_D, deg, r);
    ext_st(sprev, 0, ext_add(ext_ld(sprev, 0), s));
}

static __global__ void msc_count_nz(const uint64_t* __restrict__ p, size_t n, unsigned long long* __restrict__ out) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += (p[i] != 0);
    atomicAdd(out, c);
}

static int msc_nz(const uint64_t* p, size_t words, unsigned long long* total) {
    if (!p || !words) return 0;
    unsigned long long* d = nullptr;
    if (cudaMalloc(&d, sizeof(*d)) != cudaSuccess) return 1;
    cudaMemset(d, 0, sizeof(*d));
    uint32_t blocks = (uint32_t)((words + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    msc_count_nz<<<blocks, 256>>>(p, words, d);
    unsigned long long h = 0;
    ++g_msc_nz_calls;
    int rc = (cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess);
    cudaFree(d);
    *total += h;
    return rc;
}

// Nonzero-word count of a device range, added into *total (for the scrub controls
// of the 3-operand context in gl2_sumcheck3.cu). Only the count leaves the device.
extern "C" int zkml_msc_nz(const uint64_t* p, size_t words, unsigned long long* total) { return msc_nz(p, words, total); }

extern "C" int zkml_msc_free_scrub(void* st, unsigned long long* nz_before, unsigned long long* nz_after);
extern "C" int zkml_gl2_sc3_round_dev(void* ctx, size_t half, uint64_t** out_dev);
extern "C" int zkml_gl2_sc3_fold(void* ctx, size_t half, const uint64_t* r_in);
extern "C" void zkml_gl2_sc3_ops(void* ctx, uint64_t** f, uint64_t** g, uint64_t** h);

// New state: `effs_h` = ncoef*EXT_D words on the host (copied up; the caller
// zeroes its copy) or, when null, `effs_d` = the same words on the device
// (copied device to device). degs: k values. nullptr on failure or bad input.
extern "C" void* zkml_msc_new_b(const uint64_t* effs_h, const uint64_t* effs_d, const uint32_t* degs, size_t k,
                                uint32_t base) {
    if (!degs || k == 0 || k > 64 || (!effs_h && !effs_d) || (base != 2 && base != 3)) return nullptr;
    MscState* m = (MscState*)calloc(1, sizeof(MscState));
    if (!m) return nullptr;
    m->k = k;
    m->base = base;
    uint32_t D = 0;
    for (size_t j = 0; j < k; ++j) {
        if (degs[j] < base || degs[j] > MSC_DMAX) { free(m); return nullptr; }
        m->meta_h[2 * j] = degs[j];
        m->degs_h[j] = degs[j];
        m->meta_h[2 * j + 1] = D;
        D += degs[j] + 1;
    }
    m->ncoef = D;
    const size_t b_effs = sc_align256((size_t)64u * (MSC_DMAX + 1u) * EXT_D * 8u);
    const size_t b_tail = sc_align256((size_t)64u * EXT_D * 8u);
    const size_t b_sprev = sc_align256((size_t)EXT_D * 8u);
    const size_t b_am = sc_align256((size_t)2u * EXT_D * 8u);
    const size_t b_q = sc_align256((size_t)2u * 4u * EXT_D * 8u);
    const size_t secret_end = b_effs + b_tail + b_sprev + b_am + b_q;
    const size_t b_pub = sc_align256((size_t)(2u + MSC_DMAX + 1u) * EXT_D * 8u);
    const size_t b_meta = sc_align256((size_t)2u * 64u * sizeof(uint32_t));
    const size_t total = secret_end + b_pub + b_meta;
    bool clean = false;
    size_t cap = 0;
    void* slab = slab_take(g_msc_cache, total, &cap, &clean);
    if (!slab) { free(m); return nullptr; }
    char* bp = (char*)slab;
    m->slab = slab;
    m->slab_cap = cap;
    m->secret_end = secret_end;
    m->d_effs = (uint64_t*)(bp);
    m->d_tail = (uint64_t*)(bp + b_effs);
    m->d_sprev = (uint64_t*)(bp + b_effs + b_tail);
    m->d_atom_m_slot = (uint64_t*)(bp + b_effs + b_tail + b_sprev);
    m->d_q_slot = (uint64_t*)(bp + b_effs + b_tail + b_sprev + b_am);
    m->d_pub = (uint64_t*)(bp + secret_end);
    m->d_meta = (uint32_t*)(bp + secret_end + b_pub);
    int ok = 1;
    if (!clean) {
        ok &= (cudaMemsetAsync(slab, 0, secret_end + b_pub, cudaStreamLegacy) == cudaSuccess);
    }
    if (ok) {
        ok &= (cudaMemcpyAsync(m->d_meta, m->meta_h, 2 * k * sizeof(uint32_t), cudaMemcpyHostToDevice, cudaStreamLegacy) == cudaSuccess);
        if (effs_h) {
            ok &= (cudaMemcpy(m->d_effs, effs_h, (size_t)D * EXT_D * 8, cudaMemcpyHostToDevice) == cudaSuccess);
        } else {
            ok &= (cudaMemcpyAsync(m->d_effs, effs_d, (size_t)D * EXT_D * 8, cudaMemcpyDeviceToDevice, cudaStreamLegacy) == cudaSuccess);
        }
    }
    if (!ok) { zkml_msc_free_scrub(m, nullptr, nullptr); return nullptr; }
    return m;
}

extern "C" void* zkml_msc_new(const uint64_t* effs_h, const uint64_t* effs_d, const uint32_t* degs, size_t k) {
    return zkml_msc_new_b(effs_h, effs_d, degs, k, 2);
}

// Tails and mu_t (public, EXT_D words) to out_mu_t.
extern "C" int zkml_msc_prep(void* st, uint64_t* out_mu_t) {
    MscState* m = (MscState*)st;
    msc_prep_kernel<<<1, 1>>>(m->d_effs, m->d_meta, m->d_tail, m->d_pub, (uint32_t)m->k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (zkml_msc_d2h(out_mu_t, m->d_pub, EXT_D * 8) != cudaSuccess) return 1;
    return 0;
}

// Q of the atom round: Q(t) = sum_i o1_i(t) [* o2_i(t)] for t in [0, base), pair layout
// (2i, 2i+1). o2 null: base 2. Atom rounds have half <= 4 (atoms bind last): 1 thread.
static __global__ void msc_q_kernel(const uint64_t* __restrict__ o1, const uint64_t* __restrict__ o2,
                                    uint32_t half, uint32_t base, uint64_t* __restrict__ q) {
    extf q0 = ext_zero(), q1 = ext_zero(), q2 = ext_zero();
    for (uint32_t i = 0; i < half; ++i) {
        extf a0 = ext_ld(o1, 2 * i), a1 = ext_ld(o1, 2 * i + 1);
        if (base == 2) { q0 = ext_add(q0, a0); q1 = ext_add(q1, a1); continue; }
        extf b0 = ext_ld(o2, 2 * i), b1 = ext_ld(o2, 2 * i + 1);
        extf a2 = ext_sub(ext_add(a1, a1), a0), b2 = ext_sub(ext_add(b1, b1), b0);
        q0 = ext_add(q0, ext_mul(a0, b0)); q1 = ext_add(q1, ext_mul(a1, b1));
        q2 = ext_add(q2, ext_mul(a2, b2));
    }
    ext_st(q, 0, q0); ext_st(q, 1, q1);
    if (base == 3) ext_st(q, 2, q2);
}

// table[i] += m * kappa(r), kappa(r) = r (1 - r): the folded atom operand (Z-L7).
static __global__ void msc_add_const_kernel(uint64_t* __restrict__ tab, uint32_t n,
                                            const uint64_t* __restrict__ m, extf r) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    extf kap = ext_mul(r, ext_sub(ext_one(), r));
    ext_st(tab, i, ext_add(ext_ld(tab, i), ext_mul(ext_ld(m, 0), kap)));
}

// Atoms (Z-L7, M-X146): operand `op[i]` of the product is A = V + m_i kappa(x_{t[i]}).
// m_h (natoms*EXT_D words, host; the caller zeroes it) or m_d (device). Refused when a
// round t[i] has d' < base + 1 (the atom round has degree base + 1). Public: t, op.
extern "C" int zkml_msc_set_atoms(void* st, uint32_t natoms, const uint32_t* t, const uint32_t* op,
                                  const uint64_t* m_h, const uint64_t* m_d) {
    MscState* m = (MscState*)st;
    if (!m || natoms == 0 || natoms > 2 || (!m_h && !m_d) || m->d_atom_m) return 2;
    for (uint32_t i = 0; i < natoms; ++i) {
        if (t[i] >= m->k || op[i] >= m->base || m->degs_h[t[i]] < m->base + 1) return 3;
        for (uint32_t l = 0; l < i; ++l) if (t[l] == t[i]) return 4;
        m->atom_t[i] = t[i]; m->atom_op[i] = op[i];
    }
    m->natoms = natoms;
    m->d_atom_m = m->d_atom_m_slot;
    m->d_q = m->d_q_slot;
    int ok = 1;
    if (m_h) {
        ok &= (cudaMemcpy(m->d_atom_m, m_h, (size_t)natoms * EXT_D * 8, cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
        ok &= (cudaMemcpyAsync(m->d_atom_m, m_d, (size_t)natoms * EXT_D * 8, cudaMemcpyDeviceToDevice, cudaStreamLegacy) == cudaSuccess);
    }
    return ok ? 0 : 1;
}

static int msc_atom_at(const MscState* m, uint32_t j) {
    for (uint32_t i = 0; i < m->natoms; ++i) if (m->atom_t[i] == j) return (int)i;
    return -1;
}

static constexpr uint32_t MSC_SMALL_ROUND_MAX_HALF = 4096u;
static constexpr uint32_t MSC_DEFER_FOLD_MAX_HALF = 4096u;

// Copy public round outputs from d_pub: at j == 0 (or under the mu0 test mutant),
// coalesce [mu0, h_j(0..deg)] from d_pub + EXT_D into 1 zkml_msc_d2h call;
// for j >= 1 in production, copy only h_j(0..deg) from d_pub + 2 * EXT_D.
static int msc_copy_round_out(const MscState* m, uint32_t j, uint64_t* out_h, uint64_t* out_mu0) {
    static_assert((size_t)(MSC_DMAX + 2) * EXT_D * sizeof(uint64_t) <= MSC_PIN_BYTES,
                  "msc coalesced D2H exceeds pinned bounce");
    uint32_t deg = m->degs_h[j];  // public, host side
    if (deg > MSC_DMAX) return 2;
    // MSC-MU0-D2H: mu0 is the unmasked claim for j >= 1; only the round 0 claim is public.
    if (MSC_MU0_COPY(j)) {
        uint64_t tmp[(MSC_DMAX + 2) * EXT_D];
        size_t words = (size_t)(deg + 2) * EXT_D;
        if (zkml_msc_d2h(tmp, m->d_pub + EXT_D, words * sizeof(uint64_t)) != cudaSuccess) return 1;
        memcpy(out_mu0, tmp, EXT_D * sizeof(uint64_t));
        memcpy(out_h, tmp + EXT_D, (size_t)(deg + 1) * EXT_D * sizeof(uint64_t));
        volatile uint64_t* vt = tmp;
        for (size_t i = 0; i < words; ++i) vt[i] = 0;
        return 0;
    }
    if (zkml_msc_d2h(out_h, m->d_pub + 2 * EXT_D, (size_t)(deg + 1) * EXT_D * sizeof(uint64_t)) != cudaSuccess) return 1;
    return 0;
}

// The mask add of round j on the unmasked round values in `d_out` (base+1 ext
// values, zeroed by the kernel). Only h_j(0..=d'_j) ((d'_j+1)*EXT_D words) and,
// at j == 0 only, mu0 = g_j(0)+g_j(1) (EXT_D words) reach the host.
static int msc_mask_round(MscState* m, uint64_t* d_out, uint32_t j, const uint64_t* eps_in, uint64_t* out_h,
                          uint64_t* out_mu0, const uint64_t* atom_m = nullptr, uint64_t* atom_q = nullptr) {
    msc_h_kernel<<<1, 1>>>(d_out, m->d_effs, m->d_tail, m->d_sprev, m->d_meta, m->d_pub, j, (uint32_t)m->k,
                           ext_from_ptr(eps_in), m->base, atom_m, atom_q);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    return msc_copy_round_out(m, j, out_h, out_mu0);
}

// Single-CTA fused round (half <= 4096, base == 2): sc_round + optional msc_q + msc_h.
// Constant flow: atom_op, half, j, k, meta are public; zero local-memory spills.
static __global__ void msc_round_small_kernel(
    const uint64_t* __restrict__ f, const uint64_t* __restrict__ g, uint32_t half,
    const uint64_t* __restrict__ effs, const uint64_t* __restrict__ tail,
    const uint64_t* __restrict__ sprev, const uint32_t* __restrict__ meta,
    uint64_t* __restrict__ pub, uint32_t j, uint32_t k, extf eps,
    int32_t atom_op, const uint64_t* __restrict__ atom_m) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
    __shared__ extf sh3[SC_THREADS];
    __shared__ extf sh4[SC_THREADS];
    uint32_t tid = threadIdx.x;
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    extf qa = ext_zero(), qb = ext_zero();
    for (uint32_t i = tid; i < half; i += SC_THREADS) {
        extf f0 = ext_ld(f, 2 * i), f1 = ext_ld(f, 2 * i + 1);
        extf g0 = ext_ld(g, 2 * i), g1 = ext_ld(g, 2 * i + 1);
        a0 = ext_add(a0, ext_mul(f0, g0));
        a1 = ext_add(a1, ext_mul(f1, g1));
        extf f2 = ext_sub(ext_add(f1, f1), f0);
        extf g2 = ext_sub(ext_add(g1, g1), g0);
        a2 = ext_add(a2, ext_mul(f2, g2));
        if (atom_op == 0) { qa = ext_add(qa, g0); qb = ext_add(qb, g1); }
        else if (atom_op == 1) { qa = ext_add(qa, f0); qb = ext_add(qb, f1); }
    }
    sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2;
    if (atom_op >= 0) { sh3[tid] = qa; sh4[tid] = qb; }
    __syncthreads();
    for (uint32_t s = SC_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = ext_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = ext_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = ext_add(sh2[tid], sh2[tid + s]);
            if (atom_op >= 0) {
                sh3[tid] = ext_add(sh3[tid], sh3[tid + s]);
                sh4[tid] = ext_add(sh4[tid], sh4[tid + s]);
            }
        }
        __syncthreads();
    }
    if (tid != 0) return;
    extf p0 = sh0[0], p1 = sh1[0], p2 = sh2[0];
    uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
    ext_st(pub, 1, ext_add(p0, p1));
    const uint64_t* c = effs + (size_t)off * EXT_D;
    extf sp = ext_ld(sprev, 0);
    extf w1 = msc_pow2(k - j - 1);
    extf tl = ext_ld(tail, (size_t)j);
    extf am = ext_zero(), q0 = ext_zero(), q1 = ext_zero(), qcur0 = ext_zero(), qcur1 = ext_zero();
    if (atom_op >= 0) { am = ext_ld(atom_m, 0); q0 = sh3[0]; q1 = sh4[0]; qcur0 = q0; qcur1 = q1; }
    for (uint32_t t = 0; t <= deg; ++t) {
        extf gt;
        if (t == 0) gt = p0;
        else if (t == 1) gt = p1;
        else if (t == 2) gt = p2;
        else {
            extf d = ext_sub(p2, p1);
            gt = ext_add(ext_add(p2, ext_add(d, d)), ext_sub(p0, p1));
            p0 = p1; p1 = p2; p2 = gt;
        }
        extf sj = msc_ev(c, deg, ext_from_base((uint64_t)t));
        extf hv = ext_add(ext_mul(eps, gt), ext_mul(w1, ext_add(sp, sj)));
        if (k - j >= 2) hv = ext_add(hv, ext_mul(msc_pow2(k - j - 2), tl));
        if (atom_op >= 0) {
            extf qt;
            if (t == 0) qt = q0;
            else if (t == 1) qt = q1;
            else { qt = ext_sub(ext_add(qcur1, qcur1), qcur0); qcur0 = qcur1; qcur1 = qt; }
            if (t >= 2) {
                extf kt = ext_neg(ext_from_base((uint64_t)t * (uint64_t)(t - 1)));
                hv = ext_add(hv, ext_mul(eps, ext_mul(ext_mul(am, kt), qt)));
            }
        }
        ext_st(pub, (size_t)(2 + t), hv);
    }
}

// Fused constant-flow round bind: sprev += s_j(r), fold f and g, and add atom
// constant m * r * (1 - r) to atom_op (0=f, 1=g, -1=none) in one launch.
static __global__ void msc_fold_both_kernel(
    const uint64_t* __restrict__ effs, const uint32_t* __restrict__ meta,
    uint64_t* __restrict__ sprev, uint32_t j,
    const uint64_t* __restrict__ fsrc, uint64_t* __restrict__ fdst,
    const uint64_t* __restrict__ gsrc, uint64_t* __restrict__ gdst,
    uint32_t half, extf r, int32_t atom_op, const uint64_t* __restrict__ atom_m) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
        extf s = msc_ev(effs + (size_t)off * EXT_D, deg, r);
        ext_st(sprev, 0, ext_add(ext_ld(sprev, 0), s));
    }
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half) return;
    extf f0 = ext_ld(fsrc, 2 * k), f1 = ext_ld(fsrc, 2 * k + 1);
    extf fv = ext_add(f0, ext_mul(r, ext_sub(f1, f0)));
    extf g0 = ext_ld(gsrc, 2 * k), g1 = ext_ld(gsrc, 2 * k + 1);
    extf gv = ext_add(g0, ext_mul(r, ext_sub(g1, g0)));
    if (atom_op >= 0) {
        extf kap = ext_mul(r, ext_sub(ext_one(), r));
        extf delta = ext_mul(ext_ld(atom_m, 0), kap);
        if (atom_op == 0) fv = ext_add(fv, delta);
        else gv = ext_add(gv, delta);
    }
    ext_st(fdst, k, fv);
    ext_st(gdst, k, gv);
}

// Single-CTA fused deferred fold(pf_j, pf_r) + small round(j, half <= 4096).
// Constant flow: pf_j, j, pf_half, half, atom ops, meta are public; zero spills.
static __global__ void msc_fold_round_small_kernel(
    const uint64_t* __restrict__ fsrc, uint64_t* __restrict__ fdst,
    const uint64_t* __restrict__ gsrc, uint64_t* __restrict__ gdst,
    uint32_t pf_half, uint32_t pf_j, extf pf_r,
    int32_t pf_atom_op, const uint64_t* __restrict__ pf_atom_m,
    uint32_t half, uint32_t j, uint32_t k, extf eps,
    int32_t cur_atom_op, const uint64_t* __restrict__ cur_atom_m,
    const uint64_t* __restrict__ effs, const uint64_t* __restrict__ tail,
    uint64_t* __restrict__ sprev, const uint32_t* __restrict__ meta,
    uint64_t* __restrict__ pub) {
    __shared__ extf sh0[SC_THREADS];
    __shared__ extf sh1[SC_THREADS];
    __shared__ extf sh2[SC_THREADS];
    __shared__ extf sh3[SC_THREADS];
    __shared__ extf sh4[SC_THREADS];
    uint32_t tid = threadIdx.x;

    // Step 1: deferred fold of round pf_j.
    if (tid == 0) {
        uint32_t pdeg = meta[2 * pf_j], poff = meta[2 * pf_j + 1];
        extf ps = msc_ev(effs + (size_t)poff * EXT_D, pdeg, pf_r);
        ext_st(sprev, 0, ext_add(ext_ld(sprev, 0), ps));
    }
    extf pdelta = ext_zero();
    if (pf_atom_op >= 0) {
        extf kap = ext_mul(pf_r, ext_sub(ext_one(), pf_r));
        pdelta = ext_mul(ext_ld(pf_atom_m, 0), kap);
    }
    for (uint32_t idx = tid; idx < pf_half; idx += SC_THREADS) {
        extf f0 = ext_ld(fsrc, 2 * idx), f1 = ext_ld(fsrc, 2 * idx + 1);
        extf fv = ext_add(f0, ext_mul(pf_r, ext_sub(f1, f0)));
        extf g0 = ext_ld(gsrc, 2 * idx), g1 = ext_ld(gsrc, 2 * idx + 1);
        extf gv = ext_add(g0, ext_mul(pf_r, ext_sub(g1, g0)));
        if (pf_atom_op == 0) fv = ext_add(fv, pdelta);
        else if (pf_atom_op == 1) gv = ext_add(gv, pdelta);
        ext_st(fdst, idx, fv);
        ext_st(gdst, idx, gv);
    }
    __syncthreads();

    // Step 2: small round j on (fdst, gdst).
    extf a0 = ext_zero(), a1 = ext_zero(), a2 = ext_zero();
    extf qa = ext_zero(), qb = ext_zero();
    for (uint32_t i = tid; i < half; i += SC_THREADS) {
        extf f0 = ext_ld(fdst, 2 * i), f1 = ext_ld(fdst, 2 * i + 1);
        extf g0 = ext_ld(gdst, 2 * i), g1 = ext_ld(gdst, 2 * i + 1);
        a0 = ext_add(a0, ext_mul(f0, g0));
        a1 = ext_add(a1, ext_mul(f1, g1));
        extf f2 = ext_sub(ext_add(f1, f1), f0);
        extf g2 = ext_sub(ext_add(g1, g1), g0);
        a2 = ext_add(a2, ext_mul(f2, g2));
        if (cur_atom_op == 0) { qa = ext_add(qa, g0); qb = ext_add(qb, g1); }
        else if (cur_atom_op == 1) { qa = ext_add(qa, f0); qb = ext_add(qb, f1); }
    }
    sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2;
    if (cur_atom_op >= 0) { sh3[tid] = qa; sh4[tid] = qb; }
    __syncthreads();
    for (uint32_t s = SC_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh0[tid] = ext_add(sh0[tid], sh0[tid + s]);
            sh1[tid] = ext_add(sh1[tid], sh1[tid + s]);
            sh2[tid] = ext_add(sh2[tid], sh2[tid + s]);
            if (cur_atom_op >= 0) {
                sh3[tid] = ext_add(sh3[tid], sh3[tid + s]);
                sh4[tid] = ext_add(sh4[tid], sh4[tid + s]);
            }
        }
        __syncthreads();
    }
    if (tid != 0) return;
    extf p0 = sh0[0], p1 = sh1[0], p2 = sh2[0];
    uint32_t deg = meta[2 * j], off = meta[2 * j + 1];
    ext_st(pub, 1, ext_add(p0, p1));
    const uint64_t* c = effs + (size_t)off * EXT_D;
    extf sp = ext_ld(sprev, 0);
    extf w1 = msc_pow2(k - j - 1);
    extf tl = ext_ld(tail, (size_t)j);
    extf am = ext_zero(), q0 = ext_zero(), q1 = ext_zero(), qcur0 = ext_zero(), qcur1 = ext_zero();
    if (cur_atom_op >= 0) { am = ext_ld(cur_atom_m, 0); q0 = sh3[0]; q1 = sh4[0]; qcur0 = q0; qcur1 = q1; }
    for (uint32_t t = 0; t <= deg; ++t) {
        extf gt;
        if (t == 0) gt = p0;
        else if (t == 1) gt = p1;
        else if (t == 2) gt = p2;
        else {
            extf d = ext_sub(p2, p1);
            gt = ext_add(ext_add(p2, ext_add(d, d)), ext_sub(p0, p1));
            p0 = p1; p1 = p2; p2 = gt;
        }
        extf sj = msc_ev(c, deg, ext_from_base((uint64_t)t));
        extf hv = ext_add(ext_mul(eps, gt), ext_mul(w1, ext_add(sp, sj)));
        if (k - j >= 2) hv = ext_add(hv, ext_mul(msc_pow2(k - j - 2), tl));
        if (cur_atom_op >= 0) {
            extf qt;
            if (t == 0) qt = q0;
            else if (t == 1) qt = q1;
            else { qt = ext_sub(ext_add(qcur1, qcur1), qcur0); qcur0 = qcur1; qcur1 = qt; }
            if (t >= 2) {
                extf kt = ext_neg(ext_from_base((uint64_t)t * (uint64_t)(t - 1)));
                hv = ext_add(hv, ext_mul(eps, ext_mul(ext_mul(am, kt), qt)));
            }
        }
        ext_st(pub, (size_t)(2 + t), hv);
    }
}

// Round j (two operands): the product round poly on the device, then the mask add.
extern "C" int zkml_msc_round(void* st, void* ctx, size_t half, uint32_t j, const uint64_t* eps_in,
                              uint64_t* out_h, uint64_t* out_mu0) {
    MscState* m = (MscState*)st;
    ScCtx* c = (ScCtx*)ctx;
    if (j >= m->k || m->base != 2) return 2;
    int ai = msc_atom_at(m, j);
    if (m->pending_fold) {
        m->pending_fold = 0;
        if (half <= MSC_SMALL_ROUND_MAX_HALF && m->pf_half == (uint32_t)(half * 2u)) {
            int pai = msc_atom_at(m, m->pf_j);
            int32_t paop = (pai >= 0) ? (int32_t)m->atom_op[pai] : -1;
            const uint64_t* pam = (pai >= 0) ? (m->d_atom_m + (size_t)pai * EXT_D) : nullptr;
            int32_t caop = (ai >= 0) ? (int32_t)m->atom_op[ai] : -1;
            const uint64_t* cam = (ai >= 0) ? (m->d_atom_m + (size_t)ai * EXT_D) : nullptr;
            msc_fold_round_small_kernel<<<1, SC_THREADS>>>(
                c->f_cur, c->f_nxt, c->g_cur, c->g_nxt,
                m->pf_half, m->pf_j, m->pf_r, paop, pam,
                (uint32_t)half, j, (uint32_t)m->k, ext_from_ptr(eps_in), caop, cam,
                m->d_effs, m->d_tail, m->d_sprev, m->d_meta, m->d_pub);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
            uint64_t* t;
            t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
            t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
            return msc_copy_round_out(m, j, out_h, out_mu0);
        }
        // Fallback flush if shape ever differs from expected.
        int pai = msc_atom_at(m, m->pf_j);
        int32_t paop = (pai >= 0) ? (int32_t)m->atom_op[pai] : -1;
        const uint64_t* pam = (pai >= 0) ? (m->d_atom_m + (size_t)pai * EXT_D) : nullptr;
        uint32_t fb = (m->pf_half + SC_THREADS - 1) / SC_THREADS;
        if (fb < 1) fb = 1;
        msc_fold_both_kernel<<<fb, SC_THREADS>>>(
            m->d_effs, m->d_meta, m->d_sprev, m->pf_j,
            c->f_cur, c->f_nxt, c->g_cur, c->g_nxt,
            m->pf_half, m->pf_r, paop, pam);
        cudaError_t ferr = cudaGetLastError();
        if (ferr != cudaSuccess) return (int)ferr;
        uint64_t* t;
        t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
        t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    }
    if (half <= MSC_SMALL_ROUND_MAX_HALF) {
        int32_t aop = (ai >= 0) ? (int32_t)m->atom_op[ai] : -1;
        const uint64_t* am = (ai >= 0) ? (m->d_atom_m + (size_t)ai * EXT_D) : nullptr;
        msc_round_small_kernel<<<1, SC_THREADS>>>(
            c->f_cur, c->g_cur, (uint32_t)half,
            m->d_effs, m->d_tail, m->d_sprev, m->d_meta, m->d_pub,
            j, (uint32_t)m->k, ext_from_ptr(eps_in), aop, am);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
        return msc_copy_round_out(m, j, out_h, out_mu0);
    }
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > SC_CAP_BLOCKS) blocks = SC_CAP_BLOCKS;
    if (blocks == 1) {
        sc_round_kernel<<<1, SC_THREADS>>>(c->f_cur, c->g_cur, c->d_out6, (uint32_t)half);
    } else {
        sc_round_kernel<<<blocks, SC_THREADS>>>(c->f_cur, c->g_cur, c->partials, (uint32_t)half);
        sc_reduce_partials<<<1, SC_THREADS>>>(c->partials, blocks, c->d_out6);
    }
    if (ai < 0) return msc_mask_round(m, c->d_out6, j, eps_in, out_h, out_mu0);
    uint64_t* q = m->d_q + (size_t)ai * 4 * EXT_D;
    msc_q_kernel<<<1, 1>>>(m->atom_op[ai] == 0 ? c->g_cur : c->f_cur, nullptr, (uint32_t)half, 2, q);
    return msc_mask_round(m, c->d_out6, j, eps_in, out_h, out_mu0, m->d_atom_m + (size_t)ai * EXT_D, q);
}

// Round j (three operands, base degree 3): g_j(0..3) stay in the Sc3Ctx device
// buffer and are zeroed by the mask kernel.
extern "C" int zkml_msc_round3(void* st, void* ctx3, size_t half, uint32_t j, const uint64_t* eps_in,
                               uint64_t* out_h, uint64_t* out_mu0) {
    MscState* m = (MscState*)st;
    if (j >= m->k || m->base != 3) return 2;
    uint64_t* d_out = nullptr;
    int rc = zkml_gl2_sc3_round_dev(ctx3, half, &d_out);
    if (rc != 0) return rc;
    int ai = msc_atom_at(m, j);
    if (ai < 0) return msc_mask_round(m, d_out, j, eps_in, out_h, out_mu0);
    uint64_t *f, *g, *h;
    zkml_gl2_sc3_ops(ctx3, &f, &g, &h);
    uint64_t* q = m->d_q + (size_t)ai * 4 * EXT_D;
    uint32_t op = m->atom_op[ai];  // 0 f, 1 g, 2 h: Q = product of the other two
    msc_q_kernel<<<1, 1>>>(op == 0 ? g : f, op == 2 ? g : h, (uint32_t)half, 3, q);
    return msc_mask_round(m, d_out, j, eps_in, out_h, out_mu0, m->d_atom_m + (size_t)ai * EXT_D, q);
}

// Bind round j at the public challenge r: sprev += s_j(r), fold f and g, optional atom.
extern "C" int zkml_msc_fold(void* st, void* ctx, size_t half, uint32_t j, const uint64_t* r_in) {
    MscState* m = (MscState*)st;
    ScCtx* c = (ScCtx*)ctx;
    if (j >= m->k || m->base != 2) return 2;
    if (j + 1u < m->k && half <= MSC_DEFER_FOLD_MAX_HALF) {
        m->pending_fold = 1;
        m->pf_j = j;
        m->pf_half = (uint32_t)half;
        m->pf_r = ext_from_ptr(r_in);
        return 0;
    }
    int ai = msc_atom_at(m, j);
    int32_t aop = (ai >= 0) ? (int32_t)m->atom_op[ai] : -1;
    const uint64_t* am = (ai >= 0) ? (m->d_atom_m + (size_t)ai * EXT_D) : nullptr;
    uint32_t blocks = (uint32_t)((half + SC_THREADS - 1) / SC_THREADS);
    if (blocks < 1) blocks = 1;
    msc_fold_both_kernel<<<blocks, SC_THREADS>>>(
        m->d_effs, m->d_meta, m->d_sprev, j,
        c->f_cur, c->f_nxt, c->g_cur, c->g_nxt,
        (uint32_t)half, ext_from_ptr(r_in), aop, am);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    uint64_t* t;
    t = c->f_cur; c->f_cur = c->f_nxt; c->f_nxt = t;
    t = c->g_cur; c->g_cur = c->g_nxt; c->g_nxt = t;
    return 0;
}

// The same for the three-operand context.
extern "C" int zkml_msc_fold3(void* st, void* ctx3, size_t half, uint32_t j, const uint64_t* r_in) {
    MscState* m = (MscState*)st;
    if (j >= m->k || m->base != 3) return 2;
    msc_fold_kernel<<<1, 1>>>(m->d_effs, m->d_meta, m->d_sprev, j, ext_from_ptr(r_in));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    int rc = zkml_gl2_sc3_fold(ctx3, half, r_in);
    int ai = msc_atom_at(m, j);
    if (rc != 0 || ai < 0) return rc;
    uint64_t *f, *g, *h;
    zkml_gl2_sc3_ops(ctx3, &f, &g, &h);
    uint32_t nn = (uint32_t)half;
    msc_add_const_kernel<<<(nn + 127) / 128, 128>>>(m->atom_op[ai] == 0 ? f : (m->atom_op[ai] == 1 ? g : h), nn,
                                                      m->d_atom_m + (size_t)ai * EXT_D, ext_from_ptr(r_in));
    return (int)cudaGetLastError();
}

// Zero the secret state of a mask state. nz_before / nz_after (nullable) count
// the nonzero secret words before and after the zero fill (a positive control
// for the scrub: the count never leaves the device as data). Returns 0 or 1.
extern "C" int zkml_msc_scrub(void* st, unsigned long long* nz_before, unsigned long long* nz_after) {
    if (!st) return 0;
    MscState* m = (MscState*)st;
    m->pending_fold = 0;
    m->pf_r = ext_zero();
    int rc = 0;
    size_t we = m->ncoef * EXT_D, wt = m->k * EXT_D;
    if (nz_before) {
        if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
        *nz_before = 0;
        rc |= msc_nz(m->d_effs, we, nz_before) | msc_nz(m->d_tail, wt, nz_before) | msc_nz(m->d_sprev, EXT_D, nz_before) | (m->d_pub ? msc_nz(m->d_pub, (2 + MSC_DMAX + 1) * EXT_D, nz_before) : 0);
        if (m->d_atom_m) {
            rc |= msc_nz(m->d_atom_m, (size_t)m->natoms * EXT_D, nz_before) | msc_nz(m->d_q, (size_t)m->natoms * 4 * EXT_D, nz_before);
        }
    }
    if (m->slab && cudaMemsetAsync(m->slab, 0, m->secret_end, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (m->d_pub && MSC_PUB_SCRUB_ON() && cudaMemsetAsync(m->d_pub, 0, (2 + MSC_DMAX + 1) * EXT_D * 8, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (nz_after) {
        *nz_after = 0;
        rc |= msc_nz(m->d_effs, we, nz_after) | msc_nz(m->d_tail, wt, nz_after) | msc_nz(m->d_sprev, EXT_D, nz_after) | (m->d_pub ? msc_nz(m->d_pub, (2 + MSC_DMAX + 1) * EXT_D, nz_after) : 0);
        if (m->d_atom_m) {
            rc |= msc_nz(m->d_atom_m, (size_t)m->natoms * EXT_D, nz_after) | msc_nz(m->d_q, (size_t)m->natoms * 4 * EXT_D, nz_after);
        }
    }
    return rc;
}

extern "C" int zkml_msc_free_scrub(void* st, unsigned long long* nz_before, unsigned long long* nz_after) {
    if (!st) return 0;
    MscState* m = (MscState*)st;
    int rc = zkml_msc_scrub(st, nz_before, nz_after);
    if (m->slab) {
        if (rc == 0 && MSC_PUB_SCRUB_ON()) {
            slab_give(g_msc_cache, m->slab, m->slab_cap, (size_t)64u * 1024u);
        } else {
            cudaFree(m->slab);
        }
    }
    free(m);
    return rc;
}

// Zero every secret device buffer of a sum-check ctx (idempotent; the ctx stays
// valid for a free). Counts as in zkml_msc_scrub.
extern "C" int zkml_gl2_sc_scrub(void* ctx, unsigned long long* nz_before, unsigned long long* nz_after) {
    if (!ctx) return 0;
    ScCtx* c = (ScCtx*)ctx;
    int rc = 0;
    size_t w = c->n * EXT_D, wp = (size_t)SC_CAP_BLOCKS * 3 * EXT_D, wo = 3 * EXT_D;
    if (nz_before) {
        if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
        *nz_before = 0;
        rc |= msc_nz(c->f_cur, w, nz_before) | msc_nz(c->f_nxt, w, nz_before) | msc_nz(c->g_cur, w, nz_before)
            | msc_nz(c->g_nxt, w, nz_before) | msc_nz(c->partials, wp, nz_before) | msc_nz(c->d_out6, wo, nz_before);
    }
    if (c->slab && cudaMemsetAsync(c->slab, 0, c->total_bytes, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (nz_after) {
        *nz_after = 0;
        rc |= msc_nz(c->f_cur, w, nz_after) | msc_nz(c->f_nxt, w, nz_after) | msc_nz(c->g_cur, w, nz_after)
            | msc_nz(c->g_nxt, w, nz_after) | msc_nz(c->partials, wp, nz_after) | msc_nz(c->d_out6, wo, nz_after);
    }
    return rc;
}

// Combined scrub + free of MscState and 2-operand ScCtx under 1 stream sync.
extern "C" int zkml_msc_free_scrub_pair(void* st, void* ctx) {
    int rc = 0;
    ScCtx* c = (ScCtx*)ctx;
    MscState* m = (MscState*)st;
    if (m) { m->pending_fold = 0; m->pf_r = ext_zero(); }
    if (c && c->slab && cudaMemsetAsync(c->slab, 0, c->total_bytes, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (m && m->slab && cudaMemsetAsync(m->slab, 0, m->secret_end, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (m && m->d_pub && MSC_PUB_SCRUB_ON()
        && cudaMemsetAsync(m->d_pub, 0, (2 + MSC_DMAX + 1) * EXT_D * 8, cudaStreamLegacy) != cudaSuccess) rc = 1;
    if ((c || m) && cudaStreamSynchronize(cudaStreamLegacy) != cudaSuccess) rc = 1;
    if (c) {
        if (c->slab) {
            if (rc == 0) slab_give(g_sc_cache, c->slab, c->slab_cap, SC_CACHE_MAX_BYTES);
            else cudaFree(c->slab);
        }
        free(c);
    }
    if (m) {
        if (m->slab) {
            if (rc == 0 && MSC_PUB_SCRUB_ON()) slab_give(g_msc_cache, m->slab, m->slab_cap, (size_t)64u * 1024u);
            else cudaFree(m->slab);
        }
        free(m);
    }
    return rc;
}

// Final folded f[0] only (the closing value c, public). The weight final g[0]
// is secret and is never downloaded on the device form.
extern "C" int zkml_msc_final_f(void* ctx, uint64_t* out_f) {
    ScCtx* c = (ScCtx*)ctx;
    if (zkml_msc_d2h(out_f, c->f_cur, EXT_D * sizeof(uint64_t)) != cudaSuccess) return 1;
    return (int)cudaGetLastError();
}
