// Deterministic embedding gradient scatter-add (grad_emb = O^T * grad_x0)
// via bitonic sort by (token_id, pos) + segmented inclusive scan + binary-search
// write-out over canonical Goldilocks.
//
// Author: Deepak Buddha
//
// Design invariants (TV_M1_SPRINT_SPEC.md sections 2.3(g), 3.0, 3.4):
// 1. ZERO atomicAdd anywhere: 100% deterministic, byte-equal to CPU reference
//    even under heavy repeated-token scatter collisions (up to all S tokens on 1 id).
// 2. Constant-flow SASS taint: zero branches predicated on secret registers
//    (token_ids, grad_x0) and zero LDL/STL of secret words.
// 3. Canonical Goldilocks output: every written word is strictly < GL_P.
// 4. Validates every token_id < vocab (returns -23 on out-of-range id, no OOB write).
// 5. Compatible both standalone (nvcc -O3 -std=c++17 -arch=sm_90) and under
//    build.rs (--pre-include=cuda/devpool.h).

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace tv_scat {

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint64_t GL_EPS = 0xFFFFFFFFULL;
static constexpr int TPB = 256;
static constexpr uint32_t MAX_BLOCKS = 65535u;
static constexpr uint32_t LOCAL_TILE = 1024u;  // 512 threads, 2 elements each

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

// Constant-flow equality (x == y) -> {0, 1}.
static __device__ __forceinline__ uint64_t cf_eq_u64(uint64_t x, uint64_t y) {
    return 1ULL ^ cf_ne_u64(x, y);  // PIN_SCAT_EQ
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

static __device__ __forceinline__ uint64_t cf_gt_u64(uint64_t a, uint64_t b) {
    return cf_lt_u64(b, a);
}

static __device__ __forceinline__ uint64_t cf_le_u64(uint64_t a, uint64_t b) {
    return 1ULL ^ cf_lt_u64(b, a);  // PIN_SCAT_LE
}

// Constant-flow canonical Goldilocks add (a, b < GL_P -> result < GL_P).
// Pure C++ unsigned carry math avoids CUDA 12.8 ptxas PLOP3/P3 miscompile
// on inline-PTX `not.b32 m, m`. Zero secret branches, zero LDL/STL.
static __device__ __forceinline__ uint64_t gl_add_cf(uint64_t a, uint64_t b) {
    const uint64_t s = a + b;
    const uint64_t c1 = cf_lt_u64(s, a);
    const uint64_t t = s + 0xFFFFFFFFULL;           // PIN_SCAT_ADD_RED
    const uint64_t c2 = cf_lt_u64(t, s);
    return sel_u64(c1 | c2, t, s);
}

static __device__ __forceinline__ uint64_t gl_canon_cf(uint64_t x) {
    uint64_t ge = 1ULL ^ cf_lt_u64(x, GL_P);
    return sel_u64(ge, x - GL_P, x);  // PIN_SCAT_CANON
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

static inline uint64_t next_pow2_u64(uint64_t x) {
    if (x <= 1ULL) return 1ULL;
    uint64_t p = 1ULL;
    while (p < x) p <<= 1;
    return p;
}

// Step 1: Pack (tok << 32) | pos into keys[0..s_pad). Out-of-range ids set err |= 1
// and are clamped to sentinel vocab so no OOB access can occur.
static __global__ void pack_keys_kernel(
    const uint64_t* __restrict__ ids,
    uint64_t rows,
    uint64_t s_pad,
    uint64_t vocab,
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ err_out
) {
    uint32_t bad = 0u;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < s_pad;
         i += stride) {
        if (i < rows) {
            const uint64_t tok = ids[i];
            const uint64_t ok = cf_lt_u64(tok, vocab);
            bad |= (uint32_t)(1ULL ^ ok);                       // PIN_SCAT_VOCAB_CHK
            const uint64_t safe_tok = sel_u64(ok, tok, vocab);
            keys[i] = (safe_tok << 32) | (i & 0xFFFFFFFFULL);   // PIN_SCAT_PACK
        } else {
            keys[i] = (vocab << 32) | (i & 0xFFFFFFFFULL);
        }
    }
    uint32_t w = warp_or_u32(bad);
    if ((threadIdx.x & 31) == 0 && err_out != nullptr) {
        atomicOr(err_out, w);
    }
}

// Step 2a: Shared-memory bitonic sort for tiles of size tile_n <= 1024 (power of 2 >= 2).
// Each block b sorts keys[b * tile_n .. (b + 1) * tile_n) with global bitonic direction
// determined by ((b * tile_n + lo) & k) == 0. Zero secret branches.
static __global__ void bitonic_init_local_kernel(
    uint64_t* __restrict__ keys,
    uint32_t tile_n
) {
    __shared__ uint64_t skeys[LOCAL_TILE];
    const uint32_t t = threadIdx.x;
    const uint32_t half = tile_n >> 1;
    const uint64_t base = (uint64_t)blockIdx.x * (uint64_t)tile_n;
    if (t < half) {
        skeys[t] = keys[base + t];
        skeys[t + half] = keys[base + t + half];
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= tile_n; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (t < half) {
                const uint32_t lo = ((t & ~(j - 1u)) << 1) | (t & (j - 1u));
                const uint32_t hi = lo | j;
                const uint64_t g_lo = base + (uint64_t)lo;
                // Public bitonic direction for stage k.
                const bool asc = ((g_lo & (uint64_t)k) == 0ULL);  // PIN_SCAT_BITONIC_DIR
                const uint64_t ka = skeys[lo];
                const uint64_t kb = skeys[hi];
                const uint64_t sw = asc ? cf_gt_u64(ka, kb) : cf_lt_u64(ka, kb);
                skeys[lo] = sel_u64(sw, kb, ka);                  // PIN_SCAT_BITONIC_SWAP
                skeys[hi] = sel_u64(sw, ka, kb);
            }
            __syncthreads();
        }
    }

    if (t < half) {
        keys[base + t] = skeys[t];
        keys[base + t + half] = skeys[t + half];
    }
}

// Step 2b: Global bitonic compare-swap step for j >= LOCAL_TILE / 2.
static __global__ void bitonic_global_step_kernel(
    uint64_t* __restrict__ keys,
    uint64_t n_pairs,
    uint64_t k,
    uint64_t j
) {
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t p = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         p < n_pairs;
         p += stride) {
        const uint64_t lo = ((p & ~(j - 1ULL)) << 1) | (p & (j - 1ULL));
        const uint64_t hi = lo | j;
        const bool asc = ((lo & k) == 0ULL);  // PIN_SCAT_GBIT_DIR
        const uint64_t ka = keys[lo];
        const uint64_t kb = keys[hi];
        const uint64_t sw = asc ? cf_gt_u64(ka, kb) : cf_lt_u64(ka, kb);
        keys[lo] = sel_u64(sw, kb, ka);
        keys[hi] = sel_u64(sw, ka, kb);
    }
}

// Step 2c: Shared-memory bitonic merge tail for j = 512, 256, ..., 1 at fixed k >= 2048.
static __global__ void bitonic_merge_local_kernel(
    uint64_t* __restrict__ keys,
    uint64_t k
) {
    __shared__ uint64_t skeys[LOCAL_TILE];
    const uint32_t t = threadIdx.x;
    const uint32_t half = LOCAL_TILE >> 1;
    const uint64_t base = (uint64_t)blockIdx.x * (uint64_t)LOCAL_TILE;
    const bool asc = ((base & k) == 0ULL);
    if (t < half) {
        skeys[t] = keys[base + t];
        skeys[t + half] = keys[base + t + half];
    }
    __syncthreads();

    for (uint32_t j = half; j > 0u; j >>= 1) {
        if (t < half) {
            const uint32_t lo = ((t & ~(j - 1u)) << 1) | (t & (j - 1u));
            const uint32_t hi = lo | j;
            const uint64_t ka = skeys[lo];
            const uint64_t kb = skeys[hi];
            const uint64_t sw = asc ? cf_gt_u64(ka, kb) : cf_lt_u64(ka, kb);
            skeys[lo] = sel_u64(sw, kb, ka);
            skeys[hi] = sel_u64(sw, ka, kb);
        }
        __syncthreads();
    }

    if (t < half) {
        keys[base + t] = skeys[t];
        keys[base + t + half] = skeys[t + half];
    }
}

// Step 3: Split sorted keys into tok_sorted[p] and gather permuted grad_x0 rows into buf[p, c].
static __global__ void gather_sorted_kernel(
    const uint64_t* __restrict__ keys,
    const uint64_t* __restrict__ grad_x0,
    uint64_t rows,
    uint64_t s_pad,
    uint64_t cols,
    uint64_t* __restrict__ tok_sorted,
    uint64_t* __restrict__ vals_out
) {
    const uint64_t c0 = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t c_stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    const uint64_t p_stride = (uint64_t)gridDim.y * (uint64_t)blockDim.y;
    for (uint64_t p = (uint64_t)blockIdx.y * (uint64_t)blockDim.y + (uint64_t)threadIdx.y;
         p < s_pad;
         p += p_stride) {
        const uint64_t key = keys[p];
        const uint64_t tok = key >> 32;
        const uint64_t pos = key & 0xFFFFFFFFULL;
        if (c0 == 0ULL) {
            tok_sorted[p] = tok;
        }
        const uint64_t valid = cf_lt_u64(pos, rows);
        const uint64_t safe_pos = sel_u64(valid, pos, 0ULL);
        const uint64_t* src_row = grad_x0 + safe_pos * cols;
        uint64_t* dst_row = vals_out + p * cols;
        for (uint64_t c = c0; c < cols; c += c_stride) {
            const uint64_t raw = gl_canon_cf(src_row[c]);
            dst_row[c] = sel_u64(valid, raw, 0ULL);  // PIN_SCAT_GATHER
        }
    }
}

// Step 4: One Hillis-Steele segmented inclusive prefix-sum pass at power-of-2 offset `dist`.
// Because tok_sorted is sorted, tok_sorted[p] == tok_sorted[p - dist] iff every position
// in [p - dist .. p] belongs to the same token segment. Zero secret branches.
static __global__ void seg_scan_step_kernel(
    const uint64_t* __restrict__ tok_sorted,
    const uint64_t* __restrict__ src,
    uint64_t* __restrict__ dst,
    uint64_t s_pad,
    uint64_t cols,
    uint64_t dist
) {
    const uint64_t c0 = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t c_stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    const uint64_t p_stride = (uint64_t)gridDim.y * (uint64_t)blockDim.y;
    for (uint64_t p = (uint64_t)blockIdx.y * (uint64_t)blockDim.y + (uint64_t)threadIdx.y;
         p < s_pad;
         p += p_stride) {
        const uint64_t base = p * cols;
        if (p >= dist) {
            const uint64_t prev_base = base - dist * cols;
            const uint64_t same = cf_eq_u64(tok_sorted[p], tok_sorted[p - dist]);  // PIN_SCAT_SEG_SAME
            for (uint64_t c = c0; c < cols; c += c_stride) {
                const uint64_t cur = src[base + c];
                const uint64_t summed = gl_add_cf(cur, src[prev_base + c]);           // PIN_SCAT_SEG_ADD
                dst[base + c] = sel_u64(same, summed, cur);
            }
        } else {
            for (uint64_t c = c0; c < cols; c += c_stride) {
                dst[base + c] = src[base + c];
            }
        }
    }
}

// Step 5: Branchless binary-search scatter-out. One block per vocabulary row `tok in 0..vocab`.
// Thread 0 performs a fixed log2(s_pad)-step branchless upper_bound - 1 on tok_sorted,
// broadcasts (lo, hit) via shared memory, and all threads write grad_emb[tok, c] coalesced.
// Every output word is written by exactly one thread (zero atomics, zero races, zero secret branches).
static __global__ void scatter_lookup_out_kernel(
    const uint64_t* __restrict__ tok_sorted,
    const uint64_t* __restrict__ seg_sum,
    uint64_t s_pad,
    uint64_t tok_base,
    uint64_t vocab,
    uint64_t cols,
    uint64_t* __restrict__ out
) {
    __shared__ uint64_t s_lo;
    __shared__ uint64_t s_hit;

    const uint64_t tok = tok_base + (uint64_t)blockIdx.x;
    if (tok >= vocab) return;

    if (threadIdx.x == 0) {
        uint64_t lo = 0ULL;
        for (uint64_t step = s_pad >> 1; step > 0ULL; step >>= 1) {
            const uint64_t cand = lo + step;
            const uint64_t le = cf_le_u64(tok_sorted[cand], tok);  // PIN_SCAT_BSEARCH
            lo = sel_u64(le, cand, lo);
        }
        s_lo = lo;
        s_hit = cf_eq_u64(tok_sorted[lo], tok);  // PIN_SCAT_HIT
    }
    __syncthreads();

    const uint64_t lo = s_lo;
    const uint64_t hit = s_hit;
    const uint64_t* seg_row = seg_sum + lo * cols;
    uint64_t* out_row = out + tok * cols;
    for (uint64_t c = (uint64_t)threadIdx.x; c < cols; c += (uint64_t)blockDim.x) {
        out_row[c] = sel_u64(hit, seg_row[c], 0ULL);  // PIN_SCAT_OUT
    }
}

}  // namespace tv_scat

extern "C" int tv_scatter_add_clear_error(void) {
    return (int)cudaGetLastError();
}

// Deterministic scatter-add into caller-allocated device buffer d_out (vocab * cols u64).
// d_err_out must be zero-initialized before call (or nullptr).
// Note: synchronizes internally only on error cleanup; caller synchronizes stream on success.
extern "C" int tv_scatter_add_into_dev(
    const uint64_t* d_ids,
    const uint64_t* d_grad_x0,
    uint64_t rows,
    uint64_t vocab,
    uint64_t cols,
    uint64_t* d_out,
    uint32_t* d_err_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_ids || !d_grad_x0 || !d_out) return -10;
    if (rows == 0 || vocab == 0 || cols == 0) return -20;
    if (rows >= (1ULL << 31) || vocab >= (1ULL << 31) || cols > 0xFFFFFFFFULL) return -21;

    const uint64_t s_pad = tv_scat::next_pow2_u64(rows);
    cudaStream_t st = (cudaStream_t)stream;

    uint64_t* d_keys = nullptr;
    uint64_t* d_tok = nullptr;
    uint64_t* d_buf_a = nullptr;
    uint64_t* d_buf_b = nullptr;
    cudaError_t e;
    auto cleanup = [&](int code) -> int {
        if (d_keys) cudaFree(d_keys);
        if (d_tok) cudaFree(d_tok);
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        return code;
    };

    if ((e = cudaMalloc(&d_keys, (size_t)s_pad * sizeof(uint64_t))) != cudaSuccess) return cleanup((int)e);
    if ((e = cudaMalloc(&d_tok, (size_t)s_pad * sizeof(uint64_t))) != cudaSuccess) return cleanup((int)e);
    if ((e = cudaMalloc(&d_buf_a, (size_t)(s_pad * cols) * sizeof(uint64_t))) != cudaSuccess) return cleanup((int)e);
    if ((e = cudaMalloc(&d_buf_b, (size_t)(s_pad * cols) * sizeof(uint64_t))) != cudaSuccess) return cleanup((int)e);

    // 1. Pack keys and validate ids < vocab.
    tv_scat::pack_keys_kernel<<<tv_scat::blocks_for(s_pad), tv_scat::TPB, 0, st>>>(
        d_ids, rows, s_pad, vocab, d_keys, d_err_out
    );
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);

    // 2. Deterministic bitonic sort over s_pad keys.
    if (s_pad >= 2ULL) {
        const uint32_t tile_n = (s_pad < (uint64_t)tv_scat::LOCAL_TILE) ? (uint32_t)s_pad : tv_scat::LOCAL_TILE;
        const uint32_t n_tiles = (uint32_t)(s_pad / (uint64_t)tile_n);
        const uint32_t tpb_local = tile_n >> 1;
        tv_scat::bitonic_init_local_kernel<<<n_tiles, tpb_local, 0, st>>>(d_keys, tile_n);
        if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);

        for (uint64_t k = (uint64_t)tile_n << 1; k <= s_pad; k <<= 1) {
            for (uint64_t j = k >> 1; j > (uint64_t)(tv_scat::LOCAL_TILE >> 1); j >>= 1) {
                const uint64_t n_pairs = s_pad >> 1;
                tv_scat::bitonic_global_step_kernel<<<tv_scat::blocks_for(n_pairs), tv_scat::TPB, 0, st>>>(
                    d_keys, n_pairs, k, j
                );
                if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);
            }
            const uint32_t m_tiles = (uint32_t)(s_pad / (uint64_t)tv_scat::LOCAL_TILE);
            tv_scat::bitonic_merge_local_kernel<<<m_tiles, tv_scat::LOCAL_TILE >> 1, 0, st>>>(d_keys, k);
            if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);
        }
    }

    // 3. Gather permuted rows and split tok_sorted.
    dim3 sc_grid, sc_block;
    tv_scat::launch_2d(s_pad, cols, &sc_grid, &sc_block);
    tv_scat::gather_sorted_kernel<<<sc_grid, sc_block, 0, st>>>(
        d_keys, d_grad_x0, rows, s_pad, cols, d_tok, d_buf_a
    );
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);

    // 4. Segmented inclusive prefix sum (log2(s_pad) passes, ping-pong d_buf_a / d_buf_b).
    uint64_t* cur = d_buf_a;
    uint64_t* nxt = d_buf_b;
    for (uint64_t dist = 1ULL; dist < s_pad; dist <<= 1) {
        tv_scat::seg_scan_step_kernel<<<sc_grid, sc_block, 0, st>>>(
            d_tok, cur, nxt, s_pad, cols, dist
        );
        if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);
        uint64_t* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    // 5. Branchless binary-search scatter-out: 1 block per vocab row (up to 65535 per launch chunk).
    const uint32_t tpb_out = (cols < (uint64_t)tv_scat::TPB) ? (uint32_t)cols : (uint32_t)tv_scat::TPB;
    for (uint64_t v0 = 0ULL; v0 < vocab; v0 += (uint64_t)tv_scat::MAX_BLOCKS) {
        uint64_t chunk = vocab - v0;
        if (chunk > (uint64_t)tv_scat::MAX_BLOCKS) chunk = (uint64_t)tv_scat::MAX_BLOCKS;
        // Offset vocab rows cleanly for vocab > 65535 (e.g. Llama 3.2 128,256).
        // For chunk starting at v0 = 0 (all Nano / Micro shapes), runs in 1 launch.
        tv_scat::scatter_lookup_out_kernel<<<(uint32_t)chunk, tpb_out, 0, st>>>(
            d_tok, cur, s_pad, v0, vocab, cols, d_out
        );
        if ((e = cudaGetLastError()) != cudaSuccess) return cleanup((int)e);
    }

    // Synchronize before freeing temporary scratch buffers (safe against async reuse).
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return cleanup((int)e);
    return cleanup(0);
}

// Allocating resident wrapper for tv_scatter_add_into_dev. Returns fresh device buffer
// *d_out (vocab * cols u64). Returns -23 if any token_id >= vocab.
extern "C" int tv_scatter_add_dev(
    const uint64_t* d_ids,
    const uint64_t* d_grad_x0,
    uint64_t rows,
    uint64_t vocab,
    uint64_t cols,
    uint64_t** d_out,
    void* stream
) {
    (void)cudaGetLastError();
    if (!d_out) return -10;
    *d_out = nullptr;
    if (!d_ids || !d_grad_x0) return -10;
    if (rows == 0 || vocab == 0 || cols == 0) return -20;

    uint64_t* out = nullptr;
    uint32_t* d_err = nullptr;
    cudaError_t e;
    auto fail = [&](int code) -> int {
        if (out) cudaFree(out);
        if (d_err) cudaFree(d_err);
        return code;
    };
    if ((e = cudaMalloc(&out, (size_t)(vocab * cols) * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    if ((e = cudaMalloc(&d_err, sizeof(uint32_t))) != cudaSuccess) return fail((int)e);
    cudaStream_t st = (cudaStream_t)stream;
    if ((e = cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st)) != cudaSuccess) return fail((int)e);

    int rc = tv_scatter_add_into_dev(d_ids, d_grad_x0, rows, vocab, cols, out, d_err, stream);
    if (rc != 0) return fail(rc);

    uint32_t h_err = 0u;
    if ((e = cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost)) != cudaSuccess) {
        return fail((int)e);
    }
    cudaFree(d_err);
    d_err = nullptr;
    if (h_err != 0u) return fail(-23);
    *d_out = out;
    return 0;
}
