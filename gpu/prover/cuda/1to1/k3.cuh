// K3: device side of the sum-check engine, for the zero-check round-0
// kernels of the argument twins. The stacked round-0 bodies are multi-block;
// the naive bodies stay as test-only references.
#ifndef ZKML_1TO1_K3_CUH
#define ZKML_1TO1_K3_CUH

#include "k1.cuh"

namespace k3 {

// == StackedRow<S> = (E, [[E; 2]; S]) (src/sumcheck_ext.rs).
template <int S> struct Row { extf w; extf fg[S][2]; };

namespace detail {
// Evaluations at X = 0, 1, 2, 3 of the line through (a, b).
__device__ __forceinline__ void line4(extf a, extf b, extf out[4]) {
    extf d = ext_sub(b, a);
    extf x2 = ext_add(b, d);
    out[0] = a; out[1] = b; out[2] = x2; out[3] = ext_add(x2, d);
}
__device__ __forceinline__ extf fold1(extf a, extf b, extf r) { return ext_add(a, ext_mul(r, ext_sub(b, a))); }

template <int S, class At>
static __global__ void r0_msg_k(At at, size_t half, uint32_t live_mask, uint64_t* d_msg8) {
    __shared__ extf sh[256][4];
    extf acc[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
    for (size_t k = threadIdx.x; k < half; k += blockDim.x) {
        Row<S> a = at(2 * k), b = at(2 * k + 1);
        extf fg[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
        for (int j = 0; j < S; ++j) {
            if (!((live_mask >> j) & 1u)) continue;
            extf f[4], g[4];
            line4(a.fg[j][0], b.fg[j][0], f);
            line4(a.fg[j][1], b.fg[j][1], g);
            for (int x = 0; x < 4; ++x) fg[x] = ext_add(fg[x], ext_mul(f[x], g[x]));
        }
        extf w[4];
        line4(a.w, b.w, w);
        for (int x = 0; x < 4; ++x) acc[x] = ext_add(acc[x], ext_mul(w[x], fg[x]));
    }
    for (int x = 0; x < 4; ++x) sh[threadIdx.x][x] = acc[x];
    __syncthreads();
    if (threadIdx.x == 0) {
        extf t[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
        for (unsigned i = 0; i < blockDim.x; ++i)
            for (int x = 0; x < 4; ++x) t[x] = ext_add(t[x], sh[i][x]);
        for (int x = 0; x < 4; ++x) ext_st(d_msg8, x, t[x]);
    }
}

template <int S, class At>
static __global__ void r0_fold_k(At at, size_t half, uint32_t live_mask, extf r, extf* d_out) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half) return;
    Row<S> a = at(2 * k), b = at(2 * k + 1);
    extf w = fold1(a.w, b.w, r);
    for (int j = 0; j < S; ++j) {
        bool live = (live_mask >> j) & 1u;
        d_out[(0 * S + j) * half + k] = live ? w : ext_zero();
        d_out[(1 * S + j) * half + k] = live ? fold1(a.fg[j][0], b.fg[j][0], r) : ext_zero();
        d_out[(2 * S + j) * half + k] = live ? fold1(a.fg[j][1], b.fg[j][1], r) : ext_zero();
    }
}
}  // namespace detail

// Mailbox layout: [seq, w0..w(MB_WORDS-1), err]. Words first, then seq at
// mb[0] by a system-scope release store (orders the words before it).
static __device__ __forceinline__ void mailbox_post(uint64_t* mb, uint64_t seq, const uint64_t* words, int n) {
    volatile uint64_t* v = mb;
    for (int i = 0; i < n; ++i) v[1 + i] = words[i];
    asm volatile("st.release.sys.u64 [%0], %1;" ::"l"(mb), "l"(seq) : "memory");
}

// Message words of 4 E (round-0 message, degree-3 round): 8 at EXT_D = 2.
constexpr int MB_WORDS = 4 * EXT_D;

namespace eng {
// Engine geometry: threads per block, block cap, partial words per block
// (up to 4 E), scratch u64 words.
constexpr int T = 256;
constexpr int MAXB = 1024;
constexpr int PART = 4 * EXT_D;
constexpr size_t SCRATCH_WORDS = (size_t)MAXB * PART + 2;

static inline unsigned grid_for(size_t items) {
    size_t b = (items + T - 1) / T;
    if (b < 1) b = 1;
    if (b > (size_t)MAXB) b = MAXB;
    return (unsigned)b;
}

__device__ __forceinline__ extf warp_sum(extf v) {
    for (int o = 16; o > 0; o >>= 1) v = ext_add(v, ext_shfl_down(v, o));
    return v;
}

// Sums W accumulators over the block (blockDim.x a multiple of 32, <= 1024);
// thread 0 gets the sums.
template <int W>
__device__ __forceinline__ void block_sum(extf (&acc)[W]) {
    __shared__ extf sh[W][32];
    unsigned lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int w = 0; w < W; ++w) acc[w] = warp_sum(acc[w]);
    if (lane == 0)
        for (int w = 0; w < W; ++w) sh[w][wp] = acc[w];
    __syncthreads();
    if (wp == 0)
        for (int w = 0; w < W; ++w) acc[w] = warp_sum(lane < nw ? sh[w][lane] : ext_zero());
    __syncthreads();
}

// Block-reduce W accumulators; the last block to finish sums the partials and
// posts EXT_D W words (a 1-block grid posts at once). scratch = [MAXB * PART,
// counter].
template <int W>
__device__ __forceinline__ void finish(extf (&acc)[W], uint64_t* scratch, uint64_t* mb, uint64_t seq) {
    static_assert(W <= 4, "a partial holds at most 4 E (PART words)");
    __shared__ int last;
    unsigned tid = threadIdx.x;
    block_sum<W>(acc);
    if (gridDim.x == 1) {
        if (tid == 0) {
            uint64_t words[EXT_D * W];
            for (int w = 0; w < W; ++w) ext_to_ptr(acc[w], words + EXT_D * w);
            mailbox_post(mb, seq, words, EXT_D * W);
        }
        return;
    }
    unsigned* counter = (unsigned*)(scratch + (size_t)MAXB * PART);
    if (tid == 0) {
        volatile uint64_t* p = scratch + (size_t)blockIdx.x * PART;
        for (int w = 0; w < W; ++w)
            for (int j = 0; j < EXT_D; ++j) p[EXT_D * w + j] = ext_coord(acc[w], j);
        __threadfence();
        unsigned t = atomicAdd(counter, 1u);
        last = (t == gridDim.x - 1);
    }
    __syncthreads();
    if (!last) return;
    extf a[W];
    for (int w = 0; w < W; ++w) a[w] = ext_zero();
    const volatile uint64_t* vp = scratch;
    for (unsigned b = tid; b < gridDim.x; b += blockDim.x)
        for (int w = 0; w < W; ++w) {
            uint64_t c[EXT_D];
            for (int j = 0; j < EXT_D; ++j) c[j] = vp[(size_t)b * PART + EXT_D * w + j];
            a[w] = ext_add(a[w], ext_from_ptr(c));
        }
    block_sum<W>(a);
    if (tid == 0) {
        uint64_t words[EXT_D * W];
        for (int w = 0; w < W; ++w) ext_to_ptr(a[w], words + EXT_D * w);
        *counter = 0u;
        mailbox_post(mb, seq, words, EXT_D * W);
    }
}

// Resident tail: command block [cseq, r (EXT_D words), post_seq, abort]
// in mapped host memory; the host writes the words, then cseq.
constexpr uint64_t WAIT_NS = 10ull * 1000 * 1000 * 1000;

__device__ __forceinline__ uint64_t ld_acq_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// Relaxed loads after the acquire: issued together, one PCIe round trip.
__device__ __forceinline__ uint64_t ld_rlx_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Thread 0 waits for command cseq; every thread gets r and post_seq. Returns
// false on abort or after WAIT_NS, so a dead host never leaves a hung kernel.
__device__ __forceinline__ bool wait_cmd(const uint64_t* cmd, uint64_t cseq, extf& r, uint64_t& post) {
    // s_w = [ok, r (EXT_D), post]; the abort word is cmd[EXT_D + 2].
    __shared__ uint64_t s_w[EXT_D + 2];
    if (threadIdx.x == 0) {
        uint64_t t0 = gtimer(), ok = 0;
        for (unsigned it = 1;; ++it) {
            if (ld_acq_sys(cmd) == cseq) { ok = 1; break; }
            if ((it & 255) == 0 && (ld_rlx_sys(cmd + EXT_D + 2) != 0 || gtimer() - t0 > WAIT_NS)) break;
        }
        s_w[0] = ok;
        if (ok) {
            uint64_t w[EXT_D + 1];
            for (int i = 0; i < EXT_D + 1; ++i) w[i] = ld_rlx_sys(cmd + 1 + i);
            for (int i = 0; i < EXT_D + 1; ++i) s_w[1 + i] = w[i];
        }
    }
    __syncthreads();
    bool ok = s_w[0] != 0;
    if (ok) { r = ext_from_ptr(s_w + 1); post = s_w[EXT_D + 1]; }
    __syncthreads();
    return ok;
}

// Resident tail block size: 4 lanes per quad, 128 quads per pass.
constexpr int TT = 512;
__device__ __forceinline__ extf shfl2(extf v, unsigned src) { return ext_shfl(v, (int)src); }

// ld2 / st2: element i of an interleaved ext buffer (EXT_D limbs each).
__device__ __forceinline__ extf ld2(const uint64_t* p, size_t i) { return ext_ld(p, i); }
__device__ __forceinline__ void st2(uint64_t* p, size_t i, extf v) { ext_st(p, i, v); }
// Element i of a level: base (lifted) or ext.
template <bool BASE> __device__ __forceinline__ extf ld(const uint64_t* p, size_t i) {
    if (BASE) return ext_from_base(p[i]);
    return ld2(p, i);
}
}  // namespace eng

namespace detail {
// Grid-stride pairs; each block writes its PART-word partial to scratch.
template <int S, class At>
static __global__ void r0_msg_fast_k(At at, size_t half, uint32_t live_mask, uint64_t* scratch) {
    extf acc[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride) {
        Row<S> a = at(2 * k), b = at(2 * k + 1);
        extf fg[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
        for (int j = 0; j < S; ++j) {
            if (!((live_mask >> j) & 1u)) continue;
            extf f[4], g[4];
            line4(a.fg[j][0], b.fg[j][0], f);
            line4(a.fg[j][1], b.fg[j][1], g);
            for (int x = 0; x < 4; ++x) fg[x] = ext_add(fg[x], ext_mul(f[x], g[x]));
        }
        extf w[4];
        line4(a.w, b.w, w);
        for (int x = 0; x < 4; ++x) acc[x] = ext_add(acc[x], ext_mul(w[x], fg[x]));
    }
    __shared__ extf sh[4][eng::T];
    for (int x = 0; x < 4; ++x) sh[x][threadIdx.x] = acc[x];
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int x = 0; x < 4; ++x) sh[x][threadIdx.x] = ext_add(sh[x][threadIdx.x], sh[x][threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int x = 0; x < 4; ++x) eng::st2(scratch + (size_t)blockIdx.x * eng::PART, x, sh[x][0]);
}

// One block sums the nb block partials of r0_msg_fast_k into d_msg8.
static __global__ void r0_msg_reduce_k(const uint64_t* scratch, unsigned nb, uint64_t* d_msg8) {
    __shared__ extf sh[4][eng::T];
    extf a[4] = {ext_zero(), ext_zero(), ext_zero(), ext_zero()};
    for (unsigned b = threadIdx.x; b < nb; b += blockDim.x)
        for (int x = 0; x < 4; ++x) a[x] = ext_add(a[x], eng::ld2(scratch + (size_t)b * eng::PART, x));
    for (int x = 0; x < 4; ++x) sh[x][threadIdx.x] = a[x];
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int x = 0; x < 4; ++x) sh[x][threadIdx.x] = ext_add(sh[x][threadIdx.x], sh[x][threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int x = 0; x < 4; ++x) eng::st2(d_msg8, x, sh[x][0]);
}

template <int S, class At>
static __global__ void r0_fold_fast_k(At at, size_t half, uint32_t live_mask, extf r, extf* d_out) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride) {
        Row<S> a = at(2 * k), b = at(2 * k + 1);
        extf w = fold1(a.w, b.w, r);
        for (int j = 0; j < S; ++j) {
            bool live = (live_mask >> j) & 1u;
            d_out[(0 * S + j) * half + k] = live ? w : ext_zero();
            d_out[(1 * S + j) * half + k] = live ? fold1(a.fg[j][0], b.fg[j][0], r) : ext_zero();
            d_out[(2 * S + j) * half + k] = live ? fold1(a.fg[j][1], b.fg[j][1], r) : ext_zero();
        }
    }
}
}  // namespace detail

// Device scratch bytes for stacked_round0_msg: one PART-word partial per block.
static inline size_t scratch_bytes(size_t n) {
    return (size_t)eng::grid_for(n / 2) * eng::PART * sizeof(uint64_t);
}

// At: struct with  __device__ Row<S> operator()(size_t i) const;
// Message: sum over k < n/2 of line(at(2k), at(2k+1)) at X = 0..3, as
// stacked_round0. Writes [E;4] (MB_WORDS u64) to d_msg8. d_scratch:
// scratch_bytes(n) bytes (any contents); nullptr runs the one-block body.
template <int S, class At>
int stacked_round0_msg(cudaStream_t s, At at, size_t n, uint32_t live_mask, uint64_t* d_scratch, uint64_t* d_msg8) {
    if (d_msg8 == nullptr) return -1;
    size_t half = n / 2;
    if (d_scratch == nullptr) {
        detail::r0_msg_k<S, At><<<1, 256, 0, s>>>(at, half, live_mask, d_msg8);
        return (int)cudaGetLastError();
    }
    unsigned nb = eng::grid_for(half);
    detail::r0_msg_fast_k<S, At><<<nb, eng::T, 0, s>>>(at, half, live_mask, d_scratch);
    int e = (int)cudaGetLastError();
    if (e != 0) return e;
    detail::r0_msg_reduce_k<<<1, eng::T, 0, s>>>(d_scratch, nb, d_msg8);
    return (int)cudaGetLastError();
}

// Folds: out[x][j][k] = fold(at(2k), at(2k+1)) for x in {w, f_j, g_j}, the
// order of stacked_round0 (3 columns, each S slots of n/2). Dead slots write 0.
template <int S, class At>
int stacked_round0_fold(cudaStream_t s, At at, size_t n, uint32_t live_mask, extf r, extf* d_out) {
    size_t half = n / 2;
    if (half == 0) return 0;
    detail::r0_fold_fast_k<S, At><<<eng::grid_for(half), eng::T, 0, s>>>(at, half, live_mask, r, d_out);
    return (int)cudaGetLastError();
}

#ifdef ZKML_1TO1_TEST
// The naive bodies, kept as the reference oracle (device test only).
template <int S, class At>
int stacked_round0_msg_ref(cudaStream_t s, At at, size_t n, uint32_t live_mask, uint64_t* d_msg8) {
    detail::r0_msg_k<S, At><<<1, 256, 0, s>>>(at, n / 2, live_mask, d_msg8);
    return (int)cudaGetLastError();
}
template <int S, class At>
int stacked_round0_fold_ref(cudaStream_t s, At at, size_t n, uint32_t live_mask, extf r, extf* d_out) {
    size_t half = n / 2;
    if (half == 0) return 0;
    detail::r0_fold_k<S, At><<<(unsigned)((half + 255) / 256), 256, 0, s>>>(at, half, live_mask, r, d_out);
    return (int)cudaGetLastError();
}
#endif  // ZKML_1TO1_TEST

}  // namespace k3

#endif  // ZKML_1TO1_K3_CUH
