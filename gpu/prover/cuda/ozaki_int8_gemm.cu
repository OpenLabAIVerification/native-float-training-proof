// Ozaki-I Front-1: the inner int8 x int8 -> int32 limb-pair GEMM on the
// tensor cores (WMMA). This is the ONLY device primitive the Ozaki-I witness
// path needs -- the operand decompose (field -> balanced base-256 int8 limbs)
// and the exact recombination (C = sum 2^(8(i+j))*(A_i.B_j), lifted to the
// field) stay in generic Rust (src/ozaki_int8.rs). The GEMM is field-INDEPENDENT:
// pure signed 8-bit integer multiply-accumulate into int32, which the tensor
// cores do at native throughput and bit-exactly (int32 accumulation is exact
// for our K: digits are in [-128, 127], |sum| <= 2^14 * K < 2^31 iff K < 2^17).
//
// WMMA 16x16x16 signed-int8 tiles; A row-major (lda=K), B row-major (ldb=N),
// C row-major (ldc=N). Shapes are padded up to a multiple of 16 on the host so
// arbitrary M,K,N (the witness shapes are powers of two >=16 in practice) work.
//
// ---------------------------------------------------------------------------
// 2026-08-26: THE BACKEND IS cuBLAS, and the WMMA kernel below is the fallback.
//
// The hand-rolled kernel is naive -- one warp per 16x16 output tile, NO shared
// memory, A and B reloaded from GLOBAL memory on every k-step. Measured at L=4
// it runs the layer GEMMs at 2.46e11 limb-MAC/s, about 0.025% of H100 dense int8
// peak: ~4000x off, against a limb-count factor of only 9.5x. `res.witness_gemm`
// is the largest witness leaf, so that 4000x is the largest single multiplier
// in the tree.
//
// The fix is NOT to hand-tile it. int8 x int8 -> int32 GEMM is exactly what
// `cublasGemmEx(CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I)` is, the
// toolkit ships it tuned, and it is already a dependency (we link cudart; cublas
// is the same install). Reuse beats a re-implementation we cannot even run on
// the dev laptop.
//
// BIT-EXACTNESS IS FREE HERE. The accumulation is signed-integer into int32 with
// no rounding, so it is associative and commutative: ANY tiling/ordering gives
// the identical result, provided no overflow (|sum| <= 2^14*K < 2^31 for K < 2^17,
// enforced by `ozaki_k_ok`).
// A cuBLAS result that differs from the WMMA kernel's would mean an overflow or a
// LAYOUT error, not a numerical one -- and the layout mapping is what
// `ozaki_grad::dev_i8_gemm_layout_model` gates on the CPU.
//
// `ZKML_OZAKI_CUBLAS=0` forces the WMMA kernel (the A/B). A cuBLAS status other
// than SUCCESS disables cuBLAS for the rest of the process, prints the status
// ONCE, and falls through to the WMMA kernel -- a degraded run, never a wrong
// one, and never a silent one.
// ---------------------------------------------------------------------------

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// B-operand memory layout selector for the fallback kernel. BCOL=0: B row-major
// (N-major, ldb=N). BCOL=1: B COLUMN-major (K-major, ldb=K) -- the layout the
// int8 tensor cores actually want (both operands K-major, cuBLAS "TN"), which the
// fused resident arm stages directly because it WRITES its own limb planes.
template <int BCOL>
struct b_layout;
template <>
struct b_layout<0> {
    using type = wmma::row_major;
};
template <>
struct b_layout<1> {
    using type = wmma::col_major;
};

// One warp computes one 16x16 output tile. blockDim = (128,4) => 4x4 = 16 warps
// per block; grid tiles the padded M x N output.
//
// Offsets are `size_t`: `aRow * N` overflows int32 at the unembedding shape
// (131072 x 131072 padded output = 1.7e10), which would index the wrong plane.
template <int BCOL>
static __global__ void wmma_int8_gemm_kernel(const signed char* __restrict__ A,
                                             const signed char* __restrict__ B,
                                             int32_t* __restrict__ C, int M, int N, int K) {
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = blockIdx.y * blockDim.y + threadIdx.y;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, signed char, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, signed char, typename b_layout<BCOL>::type>
        b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    int aRow = warpM * WMMA_M;
    int bCol = warpN * WMMA_N;
    if (aRow >= M || bCol >= N) return;

    for (int k = 0; k < K; k += WMMA_K) {
        wmma::load_matrix_sync(a_frag, A + (size_t)aRow * K + k, K); // row-major A
        if (BCOL) {
            wmma::load_matrix_sync(b_frag, B + (size_t)bCol * K + k, K); // col-major B
        } else {
            wmma::load_matrix_sync(b_frag, B + (size_t)k * N + bCol, N); // row-major B
        }
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
    wmma::store_matrix_sync(C + (size_t)aRow * N + bCol, acc_frag, N, wmma::mem_row_major);
}

// rc of every Ozaki GEMM entry when K is at or above 2^17 (int32 would wrap).
#define ZKML_OZAKI_K_TOO_LARGE (-78)

// Balanced digits are in [-128, 127]: a product is at most 2^14, a K-sum at most
// K * 2^14, which fits int32 (max 2^31 - 1) iff K < 2^17.
static bool ozaki_k_ok(int Kp) {
    if (Kp < (1 << 17)) return true;
    fprintf(stderr, "[zkml] OZAKI_K_TOO_LARGE K=%d >= 2^17: int32 exactness bound, GEMM refused\n", Kp);
    return false;
}

// Backend mode. 0 = default (env, then cuBLAS), 1 = WMMA forced, 2 = every
// cuBLAS call reports a forced failure. Set only by the test hooks below.
static std::atomic<int> g_mode{0};
static std::atomic<int> g_fallbacks{0};
static std::atomic<int> g_batched_fallbacks{0};

// `ZKML_OZAKI_CUBLAS=0` -> WMMA kernel. Read once.
static bool cublas_wanted() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("ZKML_OZAKI_CUBLAS");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0 && g_mode.load() != 1;
}

// Sticky: set on the first non-SUCCESS status so a card/toolkit that cannot do
// int8 GEMM does not pay a failed cuBLAS call per limb pair.
static bool g_cublas_off = false;

// cuBLAS is documented thread-safe once created; only the CREATE is raced.
static cublasHandle_t cublas_handle() {
    static cublasHandle_t h = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    });
    return h;
}

// -----------------------------------------------------------------------------
// THE ONE int8 limb-pair GEMM in the tree. All three Ozaki entries call it, so a
// backend change lands everywhere at once (the three private copies of the naive
// kernel it replaces are exactly the "fix one, grep for siblings" shape).
//
//   C(M x N) int32 row-major, ldc = N  =  A(M x K) int8 row-major, lda = K
//                                       . B(K x N) int8, layout per `b_col_major`
//
// M, N, K are the PADDED (multiple-of-16) extents; every caller pads.
// ASYNC on the default (legacy) stream -- no sync here, the caller syncs.
//
// STREAM CONTRACT: the legacy stream does NOT order with a non-blocking stream.
// Every producer of dA, dB (and every reader of an earlier dC) must be done, or
// on the legacy stream, when this is called. A caller that writes an input on a
// non-blocking stream calls `zkml_ozaki_i8_gemm_on` with that stream instead, or
// syncs it first. No caller on this tree writes an input off the legacy stream.
//
// THE cuBLAS ARGUMENT MAPPING, which is the only part that can be wrong (and is
// gated on the CPU by `ozaki_grad::dev_i8_gemm_layout_model`): cuBLAS is
// COLUMN-major, so ask it for C^T and feed the operands swapped.
//
//   our row-major C(M x N), ldc=N   ==  col-major C'(N x M), ld=N
//   C' = (A.B)^T = B^T . A^T, so cuBLAS computes (N x M) = op(X)(N x K) . op(Y)(K x M):
//     Y = our A, row-major (M x K, ld K)  ==  col-major (K x M, ld K)  -> op = N, ldb = K
//     X = our B:
//        b_col_major=0: row-major (K x N, ld N) == col-major (N x K, ld N) -> op = N, lda = N
//        b_col_major=1: col-major (K x N, ld K)                           -> op = T, lda = K
//
// `b_col_major=1` is the TN form the IMMA kernels document as their fast path
// (both operands K-major); `=0` is what the host-plane entries have, whose planes
// arrive row-major from the CPU and are not worth a device transpose.
// -----------------------------------------------------------------------------
static std::mutex g_gemm_mu;

extern "C" int zkml_ozaki_entry_check(int Kp);

extern "C" int zkml_ozaki_i8_gemm_on(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                     int N, int K, int b_col_major, cudaStream_t stream) {
    if (int crc = zkml_ozaki_entry_check(K)) return crc;
    if (!g_cublas_off && cublas_wanted()) {
        cublasHandle_t h = cublas_handle();
        if (h) {
            const int32_t alpha = 1, beta = 0;
            cublasStatus_t st;
            if (g_mode.load() == 2) {
                st = CUBLAS_STATUS_NOT_SUPPORTED;
            } else {
                std::lock_guard<std::mutex> lk(g_gemm_mu);
                cublasSetStream(h, stream);
                st = cublasGemmEx(h, b_col_major ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                  &alpha, dB, CUDA_R_8I, b_col_major ? K : N, dA, CUDA_R_8I, K, &beta,
                                  dC, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            }
            if (st == CUBLAS_STATUS_SUCCESS) return 0;
            g_cublas_off = true;
            g_fallbacks++;
            // The run_row.sh check counts lines containing OZAKI_FALLBACK_WMMA.
            fprintf(stderr,
                    "[zkml] OZAKI_FALLBACK_WMMA reason=cublas_status status=%d M=%d N=%d K=%d "
                    "b_col_major=%d: cuBLAS DISABLED for this process, naive WMMA kernel (~4000x off "
                    "peak). Set ZKML_OZAKI_CUBLAS=0 to skip cuBLAS deliberately.\n",
                    (int)st, M, N, K, b_col_major);
        } else {
            g_cublas_off = true;
            g_fallbacks++;
            fprintf(stderr, "[zkml] OZAKI_FALLBACK_WMMA reason=cublas_create\n");
        }
    }
    dim3 block(128, 4);
    dim3 grid((M / WMMA_M + 3) / 4, (N / WMMA_N + 3) / 4);
    if (b_col_major) {
        wmma_int8_gemm_kernel<1><<<grid, block, 0, stream>>>(dA, dB, dC, M, N, K);
    } else {
        wmma_int8_gemm_kernel<0><<<grid, block, 0, stream>>>(dA, dB, dC, M, N, K);
    }
    return (int)cudaGetLastError();
}

extern "C" int zkml_ozaki_i8_gemm(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                  int N, int K, int b_col_major) {
    return zkml_ozaki_i8_gemm_on(dA, dB, dC, M, N, K, b_col_major, (cudaStream_t)0);
}

// Pillar C1 (G-7 / G-9): zero-copy M_eff = la * Mp strided-batched int8 GEMM across
// `nb` B-planes (strideB = Kp * Np, shared A_tall with strideA = 0, strideC = M_eff * Np).
// Output planes land in dC in (b * la + i) order. Only called for fixed != 0, b_col_major = 1.
// On batched cuBLAS failure: does NOT set sticky g_cublas_off, prints distinct
// OZAKI_BATCHED_FALLBACK line, and falls back to per-pair cublasGemmEx.
// WMMA (Arm I) runs wmma_int8_gemm_kernel<1> over the identical M_eff layout.
extern "C" int zkml_ozaki_i8_gemm_strided_batched_on(const signed char* dA, const signed char* dB,
                                                     int32_t* dC, int la, int Mp, int Np, int Kp,
                                                     int nb, int b_col_major, cudaStream_t stream) {
    if (int crc = zkml_ozaki_entry_check(Kp)) return crc;
    if (b_col_major != 1 || la <= 0 || nb <= 0 || Mp <= 0 || Np <= 0 || Kp <= 0)
        return (int)cudaErrorInvalidValue;
    if ((Mp % WMMA_M) != 0 || (Np % WMMA_N) != 0 || (Kp % WMMA_K) != 0)
        return (int)cudaErrorInvalidValue;
    const long long m_eff_ll = (long long)la * (long long)Mp;
    if (m_eff_ll <= 0 || m_eff_ll > (long long)INT_MAX) return (int)cudaErrorInvalidValue;
    const int M_eff = (int)m_eff_ll;
    const long long strideB = (long long)Kp * (long long)Np;
    const long long strideA = 0LL;
    const long long strideC = (long long)M_eff * (long long)Np;
    const size_t aPlane = (size_t)Mp * (size_t)Kp;
    const size_t bPlane = (size_t)Kp * (size_t)Np;
    const size_t cPlane = (size_t)Mp * (size_t)Np;

    if (!g_cublas_off && cublas_wanted()) {
        cublasHandle_t h = cublas_handle();
        if (h) {
            const int32_t alpha = 1, beta = 0;
            cublasStatus_t st;
            if (g_mode.load() == 2) {
                st = CUBLAS_STATUS_NOT_SUPPORTED;
            } else {
                std::lock_guard<std::mutex> lk(g_gemm_mu);
                cublasSetStream(h, stream);
                st = cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N, Np, M_eff, Kp, &alpha, dB, CUDA_R_8I, Kp, strideB,
                    dA, CUDA_R_8I, Kp, strideA, &beta, dC, CUDA_R_32I, Np, strideC, nb,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            }
            if (st == CUBLAS_STATUS_SUCCESS) return 0;
            // G-7: never flip sticky g_cublas_off on a batched failure; fall back per pair.
            g_batched_fallbacks++;
            fprintf(stderr,
                    "[zkml] OZAKI_BATCHED_FALLBACK reason=cublas_status status=%d la=%d Mp=%d Np=%d "
                    "Kp=%d nb=%d: falling back to per-pair cublasGemmEx (g_cublas_off unchanged).\n",
                    (int)st, la, Mp, Np, Kp, nb);
            for (int b = 0; b < nb; ++b) {
                for (int i = 0; i < la; ++i) {
                    cublasStatus_t pst;
                    {
                        std::lock_guard<std::mutex> lk(g_gemm_mu);
                        cublasSetStream(h, stream);
                        pst = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Np, Mp, Kp, &alpha,
                                           dB + (size_t)b * bPlane, CUDA_R_8I, Kp,
                                           dA + (size_t)i * aPlane, CUDA_R_8I, Kp, &beta,
                                           dC + (size_t)(b * la + i) * cPlane, CUDA_R_32I, Np,
                                           CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
                    }
                    if (pst != CUBLAS_STATUS_SUCCESS) {
                        int rcp = zkml_ozaki_i8_gemm_on(dA + (size_t)i * aPlane,
                                                        dB + (size_t)b * bPlane,
                                                        dC + (size_t)(b * la + i) * cPlane, Mp, Np,
                                                        Kp, 1, stream);
                        if (rcp != 0) return rcp;
                    }
                }
            }
            return 0;
        } else {
            g_cublas_off = true;
            g_fallbacks++;
            fprintf(stderr, "[zkml] OZAKI_FALLBACK_WMMA reason=cublas_create\n");
        }
    }
    // G-9: Arm I WMMA path uses the identical M_eff = la * Mp layout and (b * la + i) plane order.
    dim3 block(128, 4);
    dim3 grid((M_eff / WMMA_M + 3) / 4, (Np / WMMA_N + 3) / 4);
    for (int b = 0; b < nb; ++b) {
        wmma_int8_gemm_kernel<1><<<grid, block, 0, stream>>>(
            dA, dB + (size_t)b * bPlane, dC + (size_t)b * (size_t)strideC, M_eff, Np, Kp);
    }
    return (int)cudaGetLastError();
}

// rc of every Ozaki entry after a scrub failed in this process (sticky).
#define ZKML_OZAKI_SCRUB_FAILED (-79)

// First failing scrub (cudaError, 0 = none) and the blocks held back since.
static std::atomic<int> g_scrub_err{0};
static std::atomic<int> g_scrub_held{0};
// Test hooks: scrub mode 0 normal, 1 skip the memset, 2 force the memset error
// `g_scrub_forced`; the probe reads each buffer after the scrub, before free.
static std::atomic<int> g_scrub_mode{0};
static std::atomic<int> g_scrub_forced{0};
static std::atomic<int> g_probe_on{0};
static std::atomic<long long> g_probe_calls{0}, g_probe_bytes{0}, g_probe_nonzero{0};

// Scratch pool for the resident Ozaki entry: exact size classes (512 B), blocks of
// at most ZKML_OZAKI_POOL_MAX_BLOCK_MIB (default 2048) each, at most ZKML_OZAKI_POOL_MIB
// (default 4096; 0 = off) cached, and
// nothing cached once a miss saw under ZKML_OZAKI_POOL_MIN_FREE_MIB (8192) free.
// A block enters the cache only after a checked scrub (all zero) and never in a
// scrub test mode; the host trims the cache after each forward. Size, grid and
// launch list never depend on data.
static std::mutex g_pool_mu;
static std::unordered_map<void*, size_t> g_pool_live; // handed out, class size
static std::map<size_t, std::vector<std::pair<void*, bool>>> g_pool_free;
static size_t g_pool_cached = 0;
// Set when a fresh cudaMalloc left less than the minimum free device memory:
// no block is cached until the next trim (the pool never takes the headroom
// below it). Read once per miss, so the hot path makes no extra call.
static bool g_pool_bypass = false;
static std::atomic<long long> g_pool_min_free_test{-1};
extern "C" void zkml_ozaki_test_pool_min_free(long long bytes) { g_pool_min_free_test = bytes; }
static size_t pool_min_free() {
    long long t = g_pool_min_free_test.load();
    if (t >= 0) return (size_t)t;
    static size_t v = [] {
        const char* e = getenv("ZKML_OZAKI_POOL_MIN_FREE_MIB");
        long long mib = e ? atoll(e) : 8192;
        return (size_t)(mib < 0 ? 0 : mib) << 20;
    }();
    return v;
}
// Largest cached block: ZKML_OZAKI_POOL_MAX_BLOCK_MIB (default 2048, max 16384).
static std::atomic<long long> g_pool_max_block_test{-1};
extern "C" void zkml_ozaki_test_pool_max_block(long long bytes) { g_pool_max_block_test = bytes; }
static size_t pool_max_block() {
    long long t = g_pool_max_block_test.load();
    if (t >= 0) return (size_t)t;
    static size_t v = [] {
        const char* e = getenv("ZKML_OZAKI_POOL_MAX_BLOCK_MIB");
        long long mib = e ? atoll(e) : 2048;
        return (size_t)(mib < 0 ? 0 : (mib > 16384 ? 16384 : mib)) << 20;
    }();
    return v;
}
static size_t pool_cap() {
    static size_t cap = [] {
        const char* v = getenv("ZKML_OZAKI_POOL_MIB");
        long long mib = v ? atoll(v) : 4096;
        return (size_t)(mib < 0 ? 0 : mib) << 20;
    }();
    return cap;
}
extern "C" size_t zkml_ozaki_pool_trim() {
    std::map<size_t, std::vector<std::pair<void*, bool>>> drop;
    size_t freed = 0;
    {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        drop.swap(g_pool_free);
        freed = g_pool_cached;
        g_pool_cached = 0;
        g_pool_bypass = false;
    }
    bool any_scrubbed = false;
    for (auto& kv : drop)
        for (auto& e : kv.second) if (e.second) { any_scrubbed = true; break; }
    bool sync_ok = true;
    if (any_scrubbed) {
        cudaError_t es = cudaStreamSynchronize(cudaStreamLegacy);
        if (es != cudaSuccess) {
            sync_ok = false;
            int zero = 0;
            g_scrub_err.compare_exchange_strong(zero, (int)es);
            int held = 0;
            for (auto& kv : drop)
                for (auto& e : kv.second) if (e.second) held++;
            g_scrub_held += held;
            fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED scrub failed: trim cudaStreamSynchronize error %d, %d block(s) held\n",
                    (int)es, held);
        }
    }
    for (auto& kv : drop)
        for (auto& e : kv.second) {
            if (e.second) {
                if (!sync_ok) continue; // hold scrubbed block whose async zero failed sync
#ifdef ZKML_DEVPOOL_H
                (void)zkml_pool_free_scrubbed_c(e.first, ZKML_POOL_SITE, cudaStreamLegacy);
#else
                cudaFree(e.first);
#endif
            } else {
                cudaFree(e.first);
            }
        }
    return freed;
}
#ifdef ZKML_DEVPOOL_H
static void ozaki_devpool_trim_cb() { (void)zkml_ozaki_pool_trim(); }
static const int g_ozaki_trim_reg = (zkml_devpool_register_trim_cb(&ozaki_devpool_trim_cb), 0);
#endif
// cudaMalloc-compatible: returns the cudaError; *pp is never zero-filled.
extern "C" int zkml_ozaki_pool_alloc(void** pp, size_t bytes) {
    size_t cls = (bytes + 511) & ~(size_t)511;
    if (cls == 0) cls = 512;
    if (bytes > pool_max_block() || pool_cap() == 0) return (int)cudaMalloc(pp, bytes);
    {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        auto it = g_pool_free.find(cls);
        if (it != g_pool_free.end() && !it->second.empty()) {
            void* q = it->second.back().first;
            it->second.pop_back();
            g_pool_cached -= cls;
            g_pool_live[q] = cls;
            *pp = q;
            return 0;
        }
    }
    // Call cudaMalloc and retry trim outside g_pool_mu so s2pool trim callbacks
    // invoking zkml_ozaki_pool_trim() never self-deadlock on g_pool_mu.
    cudaError_t e = cudaMalloc(pp, cls);
    if (e != cudaSuccess) {
        cudaGetLastError();
        (void)zkml_ozaki_pool_trim();
        e = cudaMalloc(pp, cls);
    }
    if (e == cudaSuccess) {
        size_t fr = 0, tot = 0;
        bool low = (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < pool_min_free());
        if (low) cudaGetLastError();
        std::lock_guard<std::mutex> lk(g_pool_mu);
        g_pool_live[*pp] = cls;
        if (low) g_pool_bypass = true;
    }
    return (int)e;
}
static bool pool_try_cache(void* p, bool scrubbed) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto it = g_pool_live.find(p);
    if (it != g_pool_live.end()) {
        size_t cls = it->second;
        g_pool_live.erase(it);
        if (!g_pool_bypass && g_pool_cached + cls <= pool_cap()) {
            g_pool_free[cls].push_back({p, scrubbed});
            g_pool_cached += cls;
            return true;
        }
    }
    return false;
}
// Release a block made by zkml_ozaki_pool_alloc whose content is already zero or
// public (after a checked scrub). Other pointers: plain cudaFree.
static void pool_release(void* p, bool scrubbed = false) {
    if (pool_try_cache(p, scrubbed)) return;
#ifdef ZKML_DEVPOOL_H
    if (scrubbed) { (void)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, cudaStreamLegacy); return; }
#endif
    cudaFree(p);
}
static void pool_drop(void* p) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    g_pool_live.erase(p);
}
// Public scratch (shift tables, the max-abs word is NOT public: use the scrub).
extern "C" void zkml_ozaki_pool_free_public(void* p) {
    if (p) pool_release(p, false);
}

// Zero a device buffer, then free it (operand planes are secret-derived). A
// failed memset or sync is sticky: the block is held (never freed, so it is not
// reused unscrubbed) and every later Ozaki entry refuses by name (R-SC3).
extern "C" void zkml_ozaki_scrub_free(void* p, size_t bytes) {
    if (!p) return;
    cudaError_t e = cudaSuccess;
    const char* what = "cudaMemset";
    if (bytes) {
        int mode = g_scrub_mode.load();
        if (mode == 2) e = (cudaError_t)g_scrub_forced.load();
        else if (mode == 0) e = cudaMemset(p, 0, bytes);
    }
    cudaError_t es = cudaDeviceSynchronize();
    if (e == cudaSuccess && es != cudaSuccess) {
        e = es;
        what = "cudaDeviceSynchronize";
    }
    if (e != cudaSuccess) {
        int zero = 0;
        g_scrub_err.compare_exchange_strong(zero, (int)e);
        g_scrub_held++;
        fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED scrub failed: %s error %d, block held, later Ozaki calls refused\n",
                what, (int)e);
        return;
    }
    if (g_probe_on.load() && bytes) {
        std::vector<unsigned char> h(std::min(bytes, (size_t)1 << 20));
        long long nz = 0;
        for (size_t off = 0; off < bytes; off += h.size()) {
            size_t len = std::min(h.size(), bytes - off);
            if (cudaMemcpy(h.data(), (unsigned char*)p + off, len, cudaMemcpyDeviceToHost) != cudaSuccess) {
                nz += (long long)len; // unreadable counts as not zero
                continue;
            }
            for (size_t i = 0; i < len; i++) nz += h[i] != 0;
        }
        g_probe_calls++;
        g_probe_bytes += (long long)bytes;
        g_probe_nonzero += nz;
    }
    if (g_scrub_mode.load() == 0) pool_release(p, true);
    else { pool_drop(p); cudaFree(p); }
}

// Batched checked scrub + free on legacy stream: queues async memsets; syncs
// only on error, probe/test modes, or blocks returning to s2pool/driver.
extern "C" int zkml_ozaki_scrub_free_batch(void* const* ptrs, const size_t* bytes, int count) {
    int any = 0;
    for (int i = 0; i < count; ++i) if (ptrs[i]) { any = 1; break; }
    if (!any) return 0;
    int mode = g_scrub_mode.load();
    cudaError_t e = cudaSuccess;
    const char* what = "cudaMemsetAsync";
    for (int i = 0; i < count; ++i) {
        if (!ptrs[i] || !bytes[i]) continue;
        if (mode == 2) {
            if (e == cudaSuccess) e = (cudaError_t)g_scrub_forced.load();
        } else if (mode == 0) {
            cudaError_t em = cudaMemsetAsync(ptrs[i], 0, bytes[i], cudaStreamLegacy);
            if (e == cudaSuccess && em != cudaSuccess) e = em;
        }
    }
    const bool need_sync = (e != cudaSuccess) || (mode != 0) || (g_probe_on.load() != 0);
    if (need_sync) {
        cudaError_t es = cudaDeviceSynchronize();
        if (e == cudaSuccess && es != cudaSuccess) {
            e = es;
            what = "cudaDeviceSynchronize";
        }
        if (e != cudaSuccess) {
            int zero = 0;
            g_scrub_err.compare_exchange_strong(zero, (int)e);
            int held = 0;
            for (int i = 0; i < count; ++i) if (ptrs[i]) held++;
            g_scrub_held += held;
            fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED scrub failed: %s error %d, %d block(s) held, later Ozaki calls refused\n",
                    what, (int)e, held);
            return (int)e;
        }
        if (g_probe_on.load()) {
            std::vector<unsigned char> h;
            for (int i = 0; i < count; ++i) {
                if (!ptrs[i] || !bytes[i]) continue;
                size_t b = bytes[i];
                if (h.size() < std::min(b, (size_t)1 << 20)) h.resize(std::min(b, (size_t)1 << 20));
                long long nz = 0;
                for (size_t off = 0; off < b; off += h.size()) {
                    size_t len = std::min(h.size(), b - off);
                    if (cudaMemcpy(h.data(), (unsigned char*)ptrs[i] + off, len, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        nz += (long long)len;
                        continue;
                    }
                    for (size_t j = 0; j < len; j++) nz += h[j] != 0;
                }
                g_probe_calls++;
                g_probe_bytes += (long long)b;
                g_probe_nonzero += nz;
            }
        }
        for (int i = 0; i < count; ++i) {
            if (!ptrs[i]) continue;
            if (mode == 0) pool_release(ptrs[i], true);
            else { pool_drop(ptrs[i]); cudaFree(ptrs[i]); }
        }
        return 0;
    }
    // Hot path: mode == 0, probe off, all async memsets queued on legacy stream.
    // Cached blocks are only reused on legacy stream (in-order after memset).
    // Uncached blocks sync legacy stream once before releasing to s2pool/driver.
    std::vector<void*> uncached;
    for (int i = 0; i < count; ++i) {
        if (!ptrs[i]) continue;
        if (!pool_try_cache(ptrs[i], true)) uncached.push_back(ptrs[i]);
    }
    if (!uncached.empty()) {
        cudaError_t es = cudaStreamSynchronize(cudaStreamLegacy);
        if (es != cudaSuccess) {
            int zero = 0;
            g_scrub_err.compare_exchange_strong(zero, (int)es);
            g_scrub_held += (int)uncached.size();
            fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED scrub failed: cudaStreamSynchronize error %d, %zu block(s) held, later Ozaki calls refused\n",
                    (int)es, uncached.size());
            return (int)es;
        }
        for (void* q : uncached) {
#ifdef ZKML_DEVPOOL_H
            (void)zkml_pool_free_scrubbed_c(q, ZKML_POOL_SITE, cudaStreamLegacy);
#else
            cudaFree(q);
#endif
        }
    }
    return 0;
}

// Test hook: a block filled with 0xAB is released (mode 0: through the checked
// scrub, mode 1: unscrubbed, as a defect would) and the next same-size alloc must
// be the same block. Returns its nonzero byte count, -1 if not reused, -2 on error.
// Mode 2 frees like mode 0, then zero-fills the second block before the read, so a
// fresh driver block (over-limit call) is never read unwritten (initcheck clean).
extern "C" long long zkml_ozaki_test_pool_canary(size_t bytes, int mode) {
    void* p = nullptr;
    if (zkml_ozaki_pool_alloc(&p, bytes) != 0) return -2;
    if (cudaMemset(p, 0xAB, bytes) != cudaSuccess) return -2;
    if (mode == 0 || mode == 2) zkml_ozaki_scrub_free(p, bytes);
    else zkml_ozaki_pool_free_public(p);
    void* q = nullptr;
    if (zkml_ozaki_pool_alloc(&q, bytes) != 0) return -2;
    if (mode == 2 && cudaMemset(q, 0, bytes) != cudaSuccess) return -2;
    long long nz = -1;
    if (q == p) {
        std::vector<unsigned char> h(bytes);
        if (cudaMemcpy(h.data(), q, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) nz = -2;
        else {
            nz = 0;
            for (size_t i = 0; i < bytes; i++) nz += h[i] != 0;
        }
    }
    zkml_ozaki_scrub_free(q, bytes);
    return nz;
}

// Entry check, first line of every Ozaki entry that touches secret planes:
// 0, ZKML_OZAKI_SCRUB_FAILED, or ZKML_OZAKI_K_TOO_LARGE for a padded K >= 2^17.
extern "C" int zkml_ozaki_entry_check(int Kp) {
    int se = g_scrub_err.load();
    if (se) {
        fprintf(stderr, "[zkml] OZAKI_SCRUB_FAILED scrub failed: cudaMemset error %d earlier, Ozaki entry refused\n", se);
        return ZKML_OZAKI_SCRUB_FAILED;
    }
    return ozaki_k_ok(Kp) ? 0 : ZKML_OZAKI_K_TOO_LARGE;
}

// Test hooks: mode as g_mode; the fallback count is since the last set.
extern "C" void zkml_ozaki_test_set_mode(int mode) {
    g_mode = mode;
    g_cublas_off = false;
    g_fallbacks = 0;
    g_batched_fallbacks = 0;
}
extern "C" int zkml_ozaki_test_fallbacks() { return g_fallbacks.load(); }
extern "C" int zkml_ozaki_test_batched_fallbacks() { return g_batched_fallbacks.load(); }
extern "C" int zkml_ozaki_test_cublas_off() { return g_cublas_off ? 1 : 0; }
extern "C" int zkml_ozaki_test_cublas_wanted() { return cublas_wanted() ? 1 : 0; }

// Scrub test hook: mode as g_scrub_mode, `err` the forced memset error. Clears
// the sticky failure and the probe counters; `probe` != 0 turns the reader on.
extern "C" void zkml_ozaki_test_scrub(int mode, int err, int probe) {
    g_scrub_mode = mode;
    g_scrub_forced = err;
    g_probe_on = probe;
    g_scrub_err = 0;
    g_scrub_held = 0;
    g_probe_calls = g_probe_bytes = g_probe_nonzero = 0;
}
// out[0..4] = probe calls, bytes read, nonzero bytes, sticky error, held blocks.
extern "C" void zkml_ozaki_test_scrub_stats(long long* out) {
    out[0] = g_probe_calls.load();
    out[1] = g_probe_bytes.load();
    out[2] = g_probe_nonzero.load();
    out[3] = g_scrub_err.load();
    out[4] = g_scrub_held.load();
}

static inline int round_up(int x, int m) { return (x + m - 1) / m * m; }

// Host entry core: C(m x n) = A(m x k) . B(k x n), signed int8 -> int32.
// A row-major. B row-major (b_col_major = 0, b is k x n) or column-major
// (b_col_major = 1, b is n x k, ld k). C row-major. Returns 0 or a CUDA error.
static int ozaki_host_gemm(const signed char* a, const signed char* b, int32_t* c, int m, int k, int n,
                           int b_col_major) {
    int Mp = round_up(m, WMMA_M), Kp = round_up(k, WMMA_K), Np = round_up(n, WMMA_N);
    if (int crc = zkml_ozaki_entry_check(Kp)) return crc;
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    size_t nA = (size_t)Mp * Kp, nB = (size_t)Kp * Np, nC = (size_t)Mp * Np * sizeof(int32_t);
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        zkml_ozaki_scrub_free(dA, nA);
        zkml_ozaki_scrub_free(dB, nB);
        zkml_ozaki_scrub_free(dC, nC);
        return (int)rc;
    };
    if ((e = cudaMalloc(&dA, nA)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dB, nB)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dC, nC)) != cudaSuccess) return cleanup(e);
    // Zero-pad the borders (the padded rows/cols must contribute 0).
    if ((e = cudaMemset(dA, 0, nA)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemset(dB, 0, nB)) != cudaSuccess) return cleanup(e);
    // Copy the (possibly smaller) input into the top-left of the padded buffers.
    if ((e = cudaMemcpy2D(dA, Kp, a, k, k, m, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if (b_col_major) {
        if ((e = cudaMemcpy2D(dB, Kp, b, k, k, n, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    } else {
        if ((e = cudaMemcpy2D(dB, Np, b, n, n, k, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    }

    if ((e = (cudaError_t)zkml_ozaki_i8_gemm(dA, dB, dC, Mp, Np, Kp, b_col_major)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    // Copy the m x n result back (drop the padding).
    if ((e = cudaMemcpy2D(c, (size_t)n * sizeof(int32_t), dC, (size_t)Np * sizeof(int32_t),
                          (size_t)n * sizeof(int32_t), m, cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}

// Host entry: B row-major (k x n). Returns 0 on success, else a CUDA error code.
extern "C" int zkml_ozaki_int8_gemm_host(const signed char* a, const signed char* b, int32_t* c, int m,
                                         int k, int n) {
    return ozaki_host_gemm(a, b, c, m, k, n, 0);
}

// Same, B column-major (n x k, ld k): the b_col_major = 1 arm of the limb GEMM.
extern "C" int zkml_ozaki_int8_gemm_host_bcol(const signed char* a, const signed char* b, int32_t* c,
                                              int m, int k, int n) {
    return ozaki_host_gemm(a, b, c, m, k, n, 1);
}

// Batched Ozaki-I limb GEMM: run all la*lb limb-pair products in ONE call.
// a holds la planes of (m x k) row-major int8, contiguous plane-major
// (plane i at a + i*m*k); b holds lb planes of (k x n); c receives la*lb output
// planes of (m x n) plane-major (pair (i,j) at c + (i*lb + j)*m*n).
//
// The orchestration win over calling zkml_ozaki_int8_gemm_host la*lb times: ONE
// malloc set (dA/dB reused across every pair), the tensor-core GEMMs queued
// back-to-back on the default stream, and no per-pair malloc + free + sync --
// which is what made the naive integration slower than CPU. This is the launch
// the OFF-GRID backward gradient GEMM (9 * l_b pairs) rides on.
//
// dC is sized for ONE CHUNK of pairs, not all la*lb of them, and each chunk is
// downloaded before the next overwrites it. All la*lb planes still land in `c`
// on the HOST -- that is this entry's contract -- so this bounds the DEVICE peak
// only (it is what turns `cudaErrorMemoryAllocation` at a real witness shape
// into a working call). The leg that actually costs the head backward its 6.9 s
// is the 35 GiB host round-trip, and the fix for THAT is to not come back to the
// host at all: zkml_ozaki_gemm_recombine_dev, which is also chunked.
#define ZKML_OZAKI_CHUNK_BUDGET ((size_t)2 << 30) // 2 GiB of int32 planes

extern "C" int zkml_ozaki_int8_gemm_batched(const signed char* a, int la, const signed char* b,
                                            int lb, int32_t* c, int m, int k, int n) {
    int Mp = round_up(m, WMMA_M), Kp = round_up(k, WMMA_K), Np = round_up(n, WMMA_N);
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    cudaError_t e;
    size_t nA = 0, nB = 0, nC = 0;
    auto cleanup = [&](cudaError_t rc) -> int {
        zkml_ozaki_scrub_free(dA, nA);
        zkml_ozaki_scrub_free(dB, nB);
        zkml_ozaki_scrub_free(dC, nC);
        return (int)rc;
    };
    if (int crc = zkml_ozaki_entry_check(Kp)) return crc;
    size_t aPlane = (size_t)Mp * Kp, bPlane = (size_t)Kp * Np, cPlane = (size_t)Mp * Np;
    int n_pairs = la * lb;
    size_t plane_bytes = cPlane * sizeof(int32_t);
    size_t fit = plane_bytes ? (ZKML_OZAKI_CHUNK_BUDGET / plane_bytes) : (size_t)n_pairs;
    int chunk = (int)(fit < 1 ? 1 : (fit > (size_t)n_pairs ? (size_t)n_pairs : fit));
    // ONE malloc set: the int8 operands whole, the int32 output ONE CHUNK deep.
    nA = aPlane * la, nB = bPlane * lb, nC = plane_bytes * (size_t)chunk;
    if ((e = cudaMalloc(&dA, nA)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dB, nB)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dC, nC)) != cudaSuccess) return cleanup(e);
    // Zero the padded borders once (dC need not be zeroed: every element is
    // written by store_matrix_sync over the padded tile).
    if ((e = cudaMemset(dA, 0, aPlane * la)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemset(dB, 0, bPlane * lb)) != cudaSuccess) return cleanup(e);
    // Upload every a-plane / b-plane into the top-left of its padded slot.
    for (int i = 0; i < la; i++) {
        if ((e = cudaMemcpy2D(dA + (size_t)i * aPlane, Kp, a + (size_t)i * m * k, k, k, m,
                              cudaMemcpyHostToDevice)) != cudaSuccess)
            return cleanup(e);
    }
    for (int j = 0; j < lb; j++) {
        if ((e = cudaMemcpy2D(dB + (size_t)j * bPlane, Np, b + (size_t)j * k * n, n, n, k,
                              cudaMemcpyHostToDevice)) != cudaSuccess)
            return cleanup(e);
    }

    // Queue one CHUNK of GEMMs back-to-back on the default stream, download it
    // (pageable memcpy2D is stream-ordered and blocking, so the next chunk's
    // kernels cannot overwrite dC before the copy has drained), repeat.
    for (int base = 0; base < n_pairs; base += chunk) {
        int cnt = (n_pairs - base < chunk) ? (n_pairs - base) : chunk;
        for (int t = 0; t < cnt; t++) {
            int p = base + t;
            if ((e = (cudaError_t)zkml_ozaki_i8_gemm(dA + (size_t)(p / lb) * aPlane,
                                                     dB + (size_t)(p % lb) * bPlane,
                                                     dC + (size_t)t * cPlane, Mp, Np, Kp, 0)) !=
                cudaSuccess)
                return cleanup(e);
        }
        if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
        if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);
        // Download this chunk's m x n result planes (drop the per-plane padding).
        for (int t = 0; t < cnt; t++) {
            if ((e = cudaMemcpy2D(c + (size_t)(base + t) * m * n, (size_t)n * sizeof(int32_t),
                                  dC + (size_t)t * cPlane, (size_t)Np * sizeof(int32_t),
                                  (size_t)n * sizeof(int32_t), m, cudaMemcpyDeviceToHost)) != cudaSuccess)
                return cleanup(e);
        }
    }
    return cleanup(cudaSuccess);
}

// -----------------------------------------------------------------------------
// Self-test of the stream contract. A slow producer fills A and B with ones on a
// NON-BLOCKING stream (so every C element must equal K), then the GEMM runs:
//   how 0: zkml_ozaki_i8_gemm_on(that stream), no sync        -> must be right
//   how 1: cudaStreamSynchronize, then the legacy entry        -> must be right
//   how 2: legacy entry, no sync (the bug)                     -> reads zeros
// Returns the number of wrong trials (of `trials`), or a negative CUDA error.
// -----------------------------------------------------------------------------
static __global__ void ns_slow_fill(signed char* p, size_t n, long long spin) {
    long long t0 = clock64();
    while (clock64() - t0 < spin) {
    }
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        p[i] = 1;
}

extern "C" int zkml_ozaki_test_stream_hazard(int how, int trials) {
    const int M = 16, N = 16, K = 4096;
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    cudaStream_t s;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return -1;
    if (cudaMalloc(&dA, (size_t)M * K) != cudaSuccess || cudaMalloc(&dB, (size_t)K * N) != cudaSuccess ||
        cudaMalloc(&dC, (size_t)M * N * sizeof(int32_t)) != cudaSuccess)
        return -2;
    int wrong = 0;
    std::vector<int32_t> h((size_t)M * N);
    for (int t = 0; t < trials; t++) {
        cudaMemsetAsync(dA, 0, (size_t)M * K, s);
        cudaMemsetAsync(dB, 0, (size_t)K * N, s);
        cudaStreamSynchronize(s);
        cudaMemset(dC, 0xff, (size_t)M * N * sizeof(int32_t));
        ns_slow_fill<<<4, 128, 0, s>>>(dA, (size_t)M * K, 20000000LL);
        ns_slow_fill<<<4, 128, 0, s>>>(dB, (size_t)K * N, 20000000LL);
        int rc;
        if (how == 0) {
            rc = zkml_ozaki_i8_gemm_on(dA, dB, dC, M, N, K, 0, s);
        } else {
            if (how == 1) cudaStreamSynchronize(s);
            rc = zkml_ozaki_i8_gemm(dA, dB, dC, M, N, K, 0);
        }
        if (rc != 0) return -3;
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), dC, h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        bool bad = false;
        for (int32_t v : h) bad |= (v != K);
        wrong += bad;
    }
    cudaStreamDestroy(s);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return wrong;
}
