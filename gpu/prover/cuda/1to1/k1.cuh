// K1: generic kernel library, device templates.
// Grid-stride loops with the grid capped at 65535 blocks, so
// n > 2^31 works; n = 0 launches nothing. Each entry returns 0 or a cudaError_t
// and checks cudaGetLastError(). No entry synchronizes.
// Scan and reduce overloads take the caller's scratch of
// scratch_bytes(n, sizeof(T)) bytes; the other forms allocate it themselves
// (cudaMallocAsync) and zero it before the free.
#ifndef ZKML_1TO1_K1_CUH
#define ZKML_1TO1_K1_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../ext_field.cuh"
#include "k6.cuh"

namespace k1 {

struct GlAdd { __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return gl_add(a, b); } };
struct GlMul { __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return gl_mul(a, b); } };
struct ExtAdd { __device__ extf operator()(extf a, extf b) const { return ext_add(a, b); } };
struct ExtMul { __device__ extf operator()(extf a, extf b) const { return ext_mul(a, b); } };
// The Gl2 names mean the build's extension (GF(p^2) or GF(p^3)).
typedef ExtAdd Gl2Add;
typedef ExtMul Gl2Mul;
struct U64Add { __device__ uint64_t operator()(uint64_t a, uint64_t b) const { return a + b; } };

namespace detail {
constexpr unsigned NT = 256;          // threads per block
constexpr unsigned SI = 8;            // scan items per thread
constexpr size_t TILE = (size_t)NT * SI;  // scan tile
// Elements over 16 B scan 4 items per thread: static shared memory <= 48 KB.
__host__ __device__ constexpr unsigned si_for(size_t elem_bytes) { return elem_bytes > 16 ? 4u : SI; }
__host__ __device__ constexpr size_t tile_for(size_t elem_bytes) { return (size_t)NT * si_for(elem_bytes); }
constexpr unsigned RED_MAX = 1024;    // reduce stage-1 blocks at most
constexpr unsigned FULL = 0xffffffffu;

static inline unsigned grid(size_t n) {
    size_t b = (n + NT - 1) / NT;
    if (b > 65535) b = 65535;
    return (unsigned)(b ? b : 1);
}
static inline unsigned grid_of(size_t blocks) { return (unsigned)(blocks > 65535 ? 65535 : (blocks ? blocks : 1)); }
__device__ __forceinline__ size_t tid() { return (size_t)blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __forceinline__ size_t stride() { return (size_t)gridDim.x * blockDim.x; }

template <class T>
__device__ __forceinline__ T shfl_down(T v, unsigned d) {
    constexpr int W = (int)((sizeof(T) + 3) / 4);
    unsigned w[W];
    memcpy(w, &v, sizeof(T));
#pragma unroll
    for (int k = 0; k < W; ++k) w[k] = __shfl_down_sync(FULL, w[k], d);
    memcpy(&v, w, sizeof(T));
    return v;
}

template <class In, class Out, class F>
static __global__ void map_k(const In* in, Out* out, size_t n, F f) {
    for (size_t i = tid(); i < n; i += stride()) out[i] = f(i, in[i]);
}
template <class A, class Bt, class Out, class F>
static __global__ void zip_k(const A* a, const Bt* b, Out* out, size_t n, F f) {
    for (size_t i = tid(); i < n; i += stride()) out[i] = f(i, a[i], b[i]);
}
template <class Out, class F>
static __global__ void tab_k(Out* out, size_t n, F f) {
    for (size_t i = tid(); i < n; i += stride()) out[i] = f(i);
}

// Inclusive Hillis-Steele scan of one value per thread; returns the thread's
// exclusive prefix and writes the block total to *total.
template <class T, class Op>
__device__ T block_excl(T v, T id, Op op, T* sh, T* total) {
    unsigned t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (unsigned off = 1; off < NT; off <<= 1) {
        T x = t >= off ? sh[t - off] : id;
        __syncthreads();
        if (t >= off) sh[t] = op(x, sh[t]);
        __syncthreads();
    }
    T ex = t > 0 ? sh[t - 1] : id;
    *total = sh[NT - 1];
    __syncthreads();
    return ex;
}

// Phase 1: sums[b] = op over tile b.
template <class T, class Op>
static __global__ void __launch_bounds__(NT) tile_sum_k(const T* in, size_t n, T* sums, size_t nt, T id, Op op) {
    constexpr unsigned SIT = si_for(sizeof(T));
    constexpr size_t TT = tile_for(sizeof(T));
    __shared__ T data[TT];
    __shared__ T sh[NT];
    for (size_t b = blockIdx.x; b < nt; b += gridDim.x) {
        size_t base = b * TT;
        for (unsigned k = 0; k < SIT; ++k) {
            size_t j = (size_t)k * NT + threadIdx.x;
            data[j] = base + j < n ? in[base + j] : id;
        }
        __syncthreads();
        T acc = id;
        for (unsigned k = 0; k < SIT; ++k) acc = op(acc, data[threadIdx.x * SIT + k]);
        T total;
        block_excl(acc, id, op, sh, &total);
        if (threadIdx.x == 0) sums[b] = total;
        __syncthreads();
    }
}

// Phase 3: scan each tile with its offset (offs == nullptr: no offset).
template <class T, class Op>
static __global__ void __launch_bounds__(NT) tile_scan_k(const T* in, T* out, size_t n, size_t nt, const T* offs, T id,
                                                         bool excl, Op op) {
    constexpr unsigned SIT = si_for(sizeof(T));
    constexpr size_t TT = tile_for(sizeof(T));
    __shared__ T data[TT];
    __shared__ T sh[NT];
    for (size_t b = blockIdx.x; b < nt; b += gridDim.x) {
        size_t base = b * TT;
        for (unsigned k = 0; k < SIT; ++k) {
            size_t j = (size_t)k * NT + threadIdx.x;
            data[j] = base + j < n ? in[base + j] : id;
        }
        __syncthreads();
        T acc = id;
        for (unsigned k = 0; k < SIT; ++k) acc = op(acc, data[threadIdx.x * SIT + k]);
        T total;
        T run = block_excl(acc, id, op, sh, &total);
        if (offs) run = op(offs[b], run);
        for (unsigned k = 0; k < SIT; ++k) {
            unsigned j = threadIdx.x * SIT + k;
            T v = data[j];
            T inc = op(run, v);
            data[j] = excl ? run : inc;
            run = inc;
        }
        __syncthreads();
        for (unsigned k = 0; k < SIT; ++k) {
            size_t j = (size_t)k * NT + threadIdx.x;
            if (base + j < n) out[base + j] = data[j];
        }
        __syncthreads();
    }
}

static inline size_t scan_scratch_elems(size_t n, size_t tile = TILE) {
    size_t s = 0;
    while (n > tile) {
        n = (n + tile - 1) / tile;
        s += n;
    }
    return s;
}
static inline size_t reduce_blocks(size_t n) {
    size_t b = (n + TILE - 1) / TILE;
    return b > RED_MAX ? RED_MAX : (b ? b : 1);
}

template <class T, class Op>
int scan_impl(cudaStream_t s, const T* in, T* out, size_t n, T id, bool excl, Op op, T* scratch) {
    const size_t tt = tile_for(sizeof(T));
    if (n <= tt) {
        tile_scan_k<T, Op><<<1, NT, 0, s>>>(in, out, n, 1, nullptr, id, excl, op);
        return (int)cudaGetLastError();
    }
    size_t nt = (n + tt - 1) / tt;
    T* sums = scratch;
    tile_sum_k<T, Op><<<grid_of(nt), NT, 0, s>>>(in, n, sums, nt, id, op);
    int rc = (int)cudaGetLastError();
    if (rc) return rc;
    rc = scan_impl(s, sums, sums, nt, id, true, op, scratch + nt);
    if (rc) return rc;
    tile_scan_k<T, Op><<<grid_of(nt), NT, 0, s>>>(in, out, n, nt, sums, id, excl, op);
    return (int)cudaGetLastError();
}

template <class T, class Op>
__device__ T block_reduce(T v, T id, Op op, T* sh) {
    unsigned t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (unsigned h = NT / 2; h > 0; h >>= 1) {
        if (t < h) sh[t] = op(sh[t], sh[t + h]);
        __syncthreads();
    }
    T r = sh[0];
    __syncthreads();
    return r;
}

template <class T, class Op>
static __global__ void __launch_bounds__(NT) reduce_k(const T* in, size_t n, T* part, T id, Op op) {
    __shared__ T sh[NT];
    T acc = id;
    for (size_t i = tid(); i < n; i += stride()) acc = op(acc, in[i]);
    T r = block_reduce(acc, id, op, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

template <class T, class Op>
int reduce_impl(cudaStream_t s, const T* in, size_t n, T* d_out, T id, Op op, T* scratch) {
    size_t g = reduce_blocks(n);
    if (g == 1) {
        reduce_k<T, Op><<<1, NT, 0, s>>>(in, n, d_out, id, op);
        return (int)cudaGetLastError();
    }
    reduce_k<T, Op><<<(unsigned)g, NT, 0, s>>>(in, n, scratch, id, op);
    int rc = (int)cudaGetLastError();
    if (rc) return rc;
    reduce_k<T, Op><<<1, NT, 0, s>>>(scratch, g, d_out, id, op);
    return (int)cudaGetLastError();
}

// One warp per segment. A bad offset pair (hi < lo, or past n) sets *d_err.
template <class T, class Acc, class Op>
__device__ __forceinline__ bool seg_warp(const T* in, const uint64_t* off, size_t k, size_t n, Acc id, Op op,
                                         Acc* res) {
    unsigned lane = threadIdx.x & 31;
    uint64_t lo = off[k], hi = off[k + 1];
    bool bad = hi < lo || (n != (size_t)-1 && hi > n);
    Acc acc = id;
    if (!bad)
        for (uint64_t i = lo + lane; i < hi; i += 32) acc = op(acc, (Acc)in[i]);
    for (unsigned d = 16; d > 0; d >>= 1) acc = op(acc, shfl_down(acc, d));
    *res = acc;
    return bad;
}

template <class T, class Op>
static __global__ void seg_k(const T* in, const uint64_t* off, size_t n_seg, size_t n, T* out, T id, Op op, int* d_err) {
    size_t w = tid() >> 5, nw = stride() >> 5;
    for (size_t k = w; k < n_seg; k += nw) {
        T r;
        bool bad = seg_warp<T, T, Op>(in, off, k, n, id, op, &r);
        if ((threadIdx.x & 31) == 0) {
            if (bad && d_err) *d_err = 1;
            out[k] = bad ? id : r;
        }
    }
}

template <class TIn, class Acc, class Op>
static __global__ void seg_wide_k(const TIn* in, const uint64_t* off, size_t n_seg, size_t n, uint64_t* out, int* d_err,
                                  Op op) {
    size_t w = tid() >> 5, nw = stride() >> 5;
    for (size_t k = w; k < n_seg; k += nw) {
        Acc r;
        bool bad = seg_warp<TIn, Acc, Op>(in, off, k, n, (Acc)0, op, &r);
        if ((threadIdx.x & 31) == 0) {
            if (bad) atomicOr(d_err, 2);
            else if (r > (Acc)UINT64_MAX) atomicOr(d_err, 1);
            out[k] = (uint64_t)r;
        }
    }
}

template <class T>
static __global__ void gather_k(const T* src, const uint32_t* idx, T* out, size_t n) {
    for (size_t i = tid(); i < n; i += stride()) out[i] = src[idx[i]];
}
template <class T>
static __global__ void scatter_k(const T* src, const uint32_t* idx, T* out, size_t n) {
    for (size_t i = tid(); i < n; i += stride()) out[idx[i]] = src[i];
}

// Batch inverse: each thread owns K slots of a block span (interleaved, so the
// loads coalesce), one inverse per thread. A zero or masked slot counts as 1.
struct GlF {
    typedef uint64_t T;
    static __device__ __forceinline__ T one() { return 1ULL; }
    static __device__ __forceinline__ bool is_zero(T a) { return a == 0; }
    static __device__ __forceinline__ T zero() { return 0ULL; }
    static __device__ __forceinline__ T mul(T a, T b) { return gl_mul(a, b); }
    static __device__ __forceinline__ T inv(T a) { return k6::gl_inv(a, nullptr); }
};
struct ExtF {
    typedef extf T;
    static __device__ __forceinline__ T one() { return ext_one(); }
    static __device__ __forceinline__ bool is_zero(T a) { return ext_is_zero(a); }
    static __device__ __forceinline__ T zero() { return ext_zero(); }
    static __device__ __forceinline__ T mul(T a, T b) { return ext_mul(a, b); }
    static __device__ __forceinline__ T inv(T a) { return k6::ext_inv(a, nullptr); }
};

template <class F, unsigned K>
static __global__ void __launch_bounds__(NT) binv_k(const typename F::T* x, const uint8_t* mask, typename F::T* out,
                                                    size_t n, int z2z, int* d_err) {
    typedef typename F::T T;
    const size_t span = (size_t)NT * K;
    for (size_t base = (size_t)blockIdx.x * span; base < n; base += (size_t)gridDim.x * span) {
        T v[K], pre[K];
        unsigned dead = 0;
        T acc = F::one();
        bool zero_err = false;
#pragma unroll
        for (unsigned j = 0; j < K; ++j) {
            size_t i = base + (size_t)j * NT + threadIdx.x;
            bool live = i < n && (!mask || mask[i] != 0);
            T a = live ? x[i] : F::one();
            if (live && F::is_zero(a)) {
                live = false;
                if (!z2z) zero_err = true;
            }
            if (!live) {
                dead |= 1u << j;
                a = F::one();
            }
            v[j] = a;
            pre[j] = acc;
            acc = F::mul(acc, a);
        }
        if (zero_err && d_err) *d_err = 1;
        T inv = F::inv(acc);
#pragma unroll
        for (int j = (int)K - 1; j >= 0; --j) {
            size_t i = base + (size_t)j * NT + threadIdx.x;
            if (i < n) out[i] = (dead >> j) & 1 ? F::zero() : F::mul(inv, pre[j]);
            inv = F::mul(inv, v[j]);
        }
    }
}

// Histogram, block-private: shared u32 counts, flushed once per block. The
// per-block element count stays below 2^32 for n < 2^42 (at most 1024 blocks).
constexpr size_t HIST_SH_BINS = 12288;
static __global__ void hist_sh_k(const uint32_t* key, size_t n, unsigned long long* counts, size_t n_bins, int* d_err) {
    extern __shared__ unsigned int shc[];
    for (size_t b = threadIdx.x; b < n_bins; b += blockDim.x) shc[b] = 0;
    __syncthreads();
    bool bad = false;
    unsigned lane = threadIdx.x & 31;
    size_t st = stride();
    for (size_t b0 = (size_t)blockIdx.x * blockDim.x + (threadIdx.x & ~31u); b0 < n; b0 += st) {
        size_t i = b0 + lane;
        bool in_range = i < n;
        uint32_t k = in_range ? key[i] : 0;
        bool ok = in_range && (size_t)k < n_bins;
        if (in_range && !ok) bad = true;
        unsigned act = __ballot_sync(FULL, ok);
        if (ok) {
            unsigned peers = __match_any_sync(act, k);
            if ((int)lane == __ffs(peers) - 1) atomicAdd(&shc[k], (unsigned)__popc(peers));
        }
    }
    if (bad && d_err) *d_err = 1;
    __syncthreads();
    for (size_t b = threadIdx.x; b < n_bins; b += blockDim.x)
        if (shc[b]) atomicAdd(&counts[b], (unsigned long long)shc[b]);
}
// Histogram, global: warp-aggregated atomics (equal keys: 1 atomic per warp).
static __global__ void hist_gl_k(const uint32_t* key, size_t n, unsigned long long* counts, size_t n_bins, int* d_err) {
    bool bad = false;
    unsigned lane = threadIdx.x & 31;
    size_t st = stride();
    for (size_t b0 = (size_t)blockIdx.x * blockDim.x + (threadIdx.x & ~31u); b0 < n; b0 += st) {
        size_t i = b0 + lane;
        bool in_range = i < n;
        uint32_t k = in_range ? key[i] : 0;
        bool ok = in_range && (size_t)k < n_bins;
        if (in_range && !ok) bad = true;
        unsigned act = __ballot_sync(FULL, ok);
        if (ok) {
            unsigned peers = __match_any_sync(act, k);
            if ((int)lane == __ffs(peers) - 1) atomicAdd(&counts[k], (unsigned long long)__popc(peers));
        }
    }
    if (bad && d_err) *d_err = 1;
}

template <class T>
static inline int with_scratch(cudaStream_t s, size_t bytes, T** p) {
    *p = nullptr;
    if (bytes == 0) return 0;
    return (int)cudaMallocAsync((void**)p, bytes, s);
}
template <class T>
static inline int free_scratch(cudaStream_t s, T* p, size_t bytes) {
    if (!p) return 0;
    int rc = (int)cudaMemsetAsync(p, 0, bytes, s);
    int rc2 = (int)cudaFreeAsync(p, s);
    return rc ? rc : rc2;
}
}  // namespace detail

// Device scratch bytes a scan or reduce needs (the caller allocates them, K2).
// seg_reduce needs none.
static inline size_t scratch_bytes(size_t n, size_t elem_bytes) {
    return (detail::scan_scratch_elems(n, detail::tile_for(elem_bytes)) + detail::reduce_blocks(n)) * elem_bytes;
}

// out[i] = f(i, in[i])
template <class In, class Out, class F>
int map(cudaStream_t s, const In* in, Out* out, size_t n, F f) {
    if (n == 0) return 0;
    detail::map_k<<<detail::grid(n), detail::NT, 0, s>>>(in, out, n, f);
    return (int)cudaGetLastError();
}
// out[i] = f(i, a[i], b[i])
template <class A, class Bt, class Out, class F>
int zip(cudaStream_t s, const A* a, const Bt* b, Out* out, size_t n, F f) {
    if (n == 0) return 0;
    detail::zip_k<<<detail::grid(n), detail::NT, 0, s>>>(a, b, out, n, f);
    return (int)cudaGetLastError();
}
// out[i] = f(i): generators, fused reads
template <class Out, class F>
int tabulate(cudaStream_t s, Out* out, size_t n, F f) {
    if (n == 0) return 0;
    detail::tab_k<<<detail::grid(n), detail::NT, 0, s>>>(out, n, f);
    return (int)cudaGetLastError();
}
// Inclusive or exclusive scan with identity; in == out is allowed. The
// scratch form: scratch holds scratch_bytes(n, sizeof(T)) bytes.
template <class T, class Op>
int scan(cudaStream_t s, const T* in, T* out, size_t n, T identity, bool exclusive, Op op, T* scratch) {
    if (n == 0) return 0;
    return detail::scan_impl(s, in, out, n, identity, exclusive, op, scratch);
}
template <class T, class Op>
int scan(cudaStream_t s, const T* in, T* out, size_t n, T identity, bool exclusive, Op op) {
    if (n == 0) return 0;
    size_t bytes = detail::scan_scratch_elems(n, detail::tile_for(sizeof(T))) * sizeof(T);
    T* sc;
    int rc = detail::with_scratch(s, bytes, &sc);
    if (rc) return rc;
    rc = detail::scan_impl(s, in, out, n, identity, exclusive, op, sc);
    int rc2 = detail::free_scratch(s, sc, bytes);
    return rc ? rc : rc2;
}
// out[k] = op over in[off[k] .. off[k+1]); off has n_seg + 1 entries.
template <class T, class Op>
int seg_reduce(cudaStream_t s, const T* in, const uint64_t* off, size_t n_seg, T* out, T id, Op op) {
    if (n_seg == 0) return 0;
    detail::seg_k<T, Op><<<detail::grid_of((n_seg * 32 + detail::NT - 1) / detail::NT), detail::NT, 0, s>>>(
        in, off, n_seg, (size_t)-1, out, id, op, nullptr);
    return (int)cudaGetLastError();
}
// One value, written to *d_out. The scratch form takes the caller's scratch.
template <class T, class Op>
int reduce(cudaStream_t s, const T* in, size_t n, T* d_out, T identity, Op op, T* scratch) {
    return detail::reduce_impl(s, in, n, d_out, identity, op, scratch);
}
template <class T, class Op>
int reduce(cudaStream_t s, const T* in, size_t n, T* d_out, T identity, Op op) {
    size_t g = detail::reduce_blocks(n);
    size_t bytes = g > 1 ? g * sizeof(T) : 0;
    T* sc;
    int rc = detail::with_scratch(s, bytes, &sc);
    if (rc) return rc;
    rc = detail::reduce_impl(s, in, n, d_out, identity, op, sc);
    int rc2 = detail::free_scratch(s, sc, bytes);
    return rc ? rc : rc2;
}
template <class T>
int gather(cudaStream_t s, const T* src, const uint32_t* idx, T* out, size_t n) {
    if (n == 0) return 0;
    detail::gather_k<<<detail::grid(n), detail::NT, 0, s>>>(src, idx, out, n);
    return (int)cudaGetLastError();
}
template <class T>
int scatter(cudaStream_t s, const T* src, const uint32_t* idx, T* out, size_t n) {
    if (n == 0) return 0;
    detail::scatter_k<<<detail::grid(n), detail::NT, 0, s>>>(src, idx, out, n);
    return (int)cudaGetLastError();
}
// Montgomery batch inverse. zero_to_zero=1: out = 0 where x = 0 (the wide-exp
// C_HINV rule); zero_to_zero=0: *err = 1 on a zero. mask (may be null): out = 0
// where mask[i] == 0, and x[i] is not read. out may alias x.
static inline int batch_inverse_gl(cudaStream_t s, const uint64_t* x, const uint8_t* mask, uint64_t* out, size_t n,
                                   int zero_to_zero, int* d_err) {
    if (n == 0) return 0;
    const unsigned K = 16;
    detail::binv_k<detail::GlF, K><<<detail::grid_of((n + detail::NT * K - 1) / (detail::NT * K)), detail::NT, 0, s>>>(
        x, mask, out, n, zero_to_zero, d_err);
    return (int)cudaGetLastError();
}
// The build's extension (the gl2 name is kept for callers).
static inline int batch_inverse_gl2(cudaStream_t s, const extf* x, const uint8_t* mask, extf* out, size_t n,
                                    int zero_to_zero, int* d_err) {
    if (n == 0) return 0;
    const unsigned K = 8;
    detail::binv_k<detail::ExtF, K><<<detail::grid_of((n + detail::NT * K - 1) / (detail::NT * K)), detail::NT, 0, s>>>(
        x, mask, out, n, zero_to_zero, d_err);
    return (int)cudaGetLastError();
}
// counts[key[i]] += 1 (exact; adds, the caller zeroes). A key >= n_bins sets
// *d_err = 1 and is not counted.
static inline int histogram_u32(cudaStream_t s, const uint32_t* key, size_t n, uint64_t* counts, size_t n_bins,
                                int* d_err) {
    if (n == 0) return 0;
    unsigned long long* c = (unsigned long long*)counts;
    size_t blocks = (n + detail::NT * 16 - 1) / (detail::NT * 16);
    if (n_bins <= detail::HIST_SH_BINS && n_bins > 0) {
        if (blocks > 1024) blocks = 1024;
        detail::hist_sh_k<<<(unsigned)blocks, detail::NT, n_bins * sizeof(unsigned), s>>>(key, n, c, n_bins, d_err);
    } else {
        detail::hist_gl_k<<<detail::grid_of(blocks), detail::NT, 0, s>>>(key, n, c, n_bins, d_err);
    }
    return (int)cudaGetLastError();
}
// out[k] = sum of in[off[k] .. off[k+1]) in an unsigned __int128
// accumulator; *d_err |= 1 when a sum passes u64::MAX (|= 2: bad offsets).
template <class TIn, class Acc, class Op>
int seg_reduce_wide(cudaStream_t s, const TIn* in, const uint64_t* off, size_t n_seg, uint64_t* out, int* d_err, Op op) {
    if (n_seg == 0) return 0;
    detail::seg_wide_k<TIn, Acc, Op><<<detail::grid_of((n_seg * 32 + detail::NT - 1) / detail::NT), detail::NT, 0, s>>>(
        in, off, n_seg, (size_t)-1, out, d_err, op);
    return (int)cudaGetLastError();
}

}  // namespace k1

#endif  // ZKML_1TO1_K1_CUH
