// Ozaki-I Front-1: the inner int8 x int8 -> int32 limb-pair GEMM on the
// tensor cores (WMMA). This is the ONLY device primitive the Ozaki-I witness
// path needs -- the operand decompose (field -> balanced base-256 int8 limbs)
// and the exact recombination (C = sum 2^(8(i+j))*(A_i.B_j), lifted to the
// field) stay in generic Rust (src/ozaki_int8.rs). The GEMM is field-INDEPENDENT:
// pure signed 8-bit integer multiply-accumulate into int32, which the tensor
// cores do at native throughput and bit-exactly (int32 accumulation is exact
// for our K: |sum| <= 127^2 * K < 2^31 even at K=8192).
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
// the identical result, provided no overflow (|sum| <= 127^2*K < 2^31 for our K).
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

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

// `ZKML_OZAKI_CUBLAS=0` -> WMMA kernel. Read once.
static bool cublas_wanted() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("ZKML_OZAKI_CUBLAS");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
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
// ASYNC on the default stream -- no sync here, the caller syncs.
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
extern "C" int zkml_ozaki_i8_gemm(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                  int N, int K, int b_col_major) {
    if (!g_cublas_off && cublas_wanted()) {
        cublasHandle_t h = cublas_handle();
        if (h) {
            const int32_t alpha = 1, beta = 0;
            cublasStatus_t st = cublasGemmEx(
                h, b_col_major ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB,
                CUDA_R_8I, b_col_major ? K : N, dA, CUDA_R_8I, K, &beta, dC, CUDA_R_32I, N,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            if (st == CUBLAS_STATUS_SUCCESS) return 0;
            g_cublas_off = true;
            fprintf(stderr,
                    "[zkml] cublasGemmEx(int8) status=%d at M=%d N=%d K=%d b_col_major=%d -- cuBLAS "
                    "DISABLED for this process, falling back to the naive WMMA kernel (~4000x off "
                    "peak). Set ZKML_OZAKI_CUBLAS=0 to skip cuBLAS deliberately.\n",
                    (int)st, M, N, K, b_col_major);
        } else {
            g_cublas_off = true;
            fprintf(stderr, "[zkml] cublasCreate failed -- falling back to the naive WMMA kernel.\n");
        }
    }
    dim3 block(128, 4);
    dim3 grid((M / WMMA_M + 3) / 4, (N / WMMA_N + 3) / 4);
    if (b_col_major) {
        wmma_int8_gemm_kernel<1><<<grid, block>>>(dA, dB, dC, M, N, K);
    } else {
        wmma_int8_gemm_kernel<0><<<grid, block>>>(dA, dB, dC, M, N, K);
    }
    return (int)cudaGetLastError();
}

static inline int round_up(int x, int m) { return (x + m - 1) / m * m; }

// Host entry: C(m x n) = A(m x k) . B(k x n), all signed int8 -> int32,
// row-major. Returns 0 on success, nonzero CUDA error code otherwise.
extern "C" int zkml_ozaki_int8_gemm_host(const signed char* a, const signed char* b, int32_t* c, int m,
                                         int k, int n) {
    int Mp = round_up(m, WMMA_M), Kp = round_up(k, WMMA_K), Np = round_up(n, WMMA_N);
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        return (int)rc;
    };
    if ((e = cudaMalloc(&dA, (size_t)Mp * Kp)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dB, (size_t)Kp * Np)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dC, (size_t)Mp * Np * sizeof(int32_t))) != cudaSuccess) return cleanup(e);
    // Zero-pad the borders (the padded rows/cols must contribute 0).
    if ((e = cudaMemset(dA, 0, (size_t)Mp * Kp)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemset(dB, 0, (size_t)Kp * Np)) != cudaSuccess) return cleanup(e);
    // Copy the (possibly smaller) input into the top-left of the padded buffers.
    if ((e = cudaMemcpy2D(dA, Kp, a, k, k, m, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy2D(dB, Np, b, n, n, k, cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);

    if ((e = (cudaError_t)zkml_ozaki_i8_gemm(dA, dB, dC, Mp, Np, Kp, 0)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    // Copy the m x n result back (drop the padding).
    if ((e = cudaMemcpy2D(c, (size_t)n * sizeof(int32_t), dC, (size_t)Np * sizeof(int32_t),
                          (size_t)n * sizeof(int32_t), m, cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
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
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        return (int)rc;
    };
    size_t aPlane = (size_t)Mp * Kp, bPlane = (size_t)Kp * Np, cPlane = (size_t)Mp * Np;
    int n_pairs = la * lb;
    size_t plane_bytes = cPlane * sizeof(int32_t);
    size_t fit = plane_bytes ? (ZKML_OZAKI_CHUNK_BUDGET / plane_bytes) : (size_t)n_pairs;
    int chunk = (int)(fit < 1 ? 1 : (fit > (size_t)n_pairs ? (size_t)n_pairs : fit));
    // ONE malloc set: the int8 operands whole, the int32 output ONE CHUNK deep.
    if ((e = cudaMalloc(&dA, aPlane * la)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dB, bPlane * lb)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dC, plane_bytes * (size_t)chunk)) != cudaSuccess) return cleanup(e);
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
