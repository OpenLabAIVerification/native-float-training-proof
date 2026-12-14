// GPU-residency LINCHPIN: device-handle-input Ozaki operand decompose.
//
// The island this eliminates: `witness_gemm` (src/gpu_pipeline.rs) today rebuilds
// `am`/`bm` from the HOST mirror and calls `ozaki_grad::ozaki_gemm_recombine_resident`,
// whose `recombine_plan_auto` decomposes each operand to int8 balanced-residue
// planes ON THE HOST (`decompose_operand_scaled`) and RE-UPLOADS them every call.
// So every spine GEMM re-uploads its operands from a host mirror -- only the OUTPUT
// stays resident. That breaks the residency INVARIANT (no O(2^n) buffer re-crosses
// the bus mid-proof).
//
// This kernel decomposes a RESIDENT field `GpuMatrix` (canonical-u64 Goldilocks)
// into its Ozaki int8 balanced-residue limb planes ON DEVICE -- the same limbs
// `ozaki_grad::to_balanced_limbs_i128` / `decompose_operand_scaled` build on host,
// computed straight from the resident buffer (integer/bit-exact by construction).
// The fused GEMM entry decomposes BOTH resident operands, runs the WMMA int8 GEMM,
// and recombines -- with NO host `Matrix` input and NO operand re-upload.
//
// GOLDILOCKS-only (p = 2^64 - 2^32 + 1). A balanced residue g' in (-p/2, p/2]
// satisfies |g'| <= (p-1)/2 < 2^63, so it fits int64 exactly (the host uses i128
// for generality; for Goldilocks these values fit i64 -- the base-256 limb split
// is identical). Pure integer/field, NO float.
//
// CPU-oracle model (the laptop gate, no GPU): src/ozaki_grad.rs
//   `operand_planes_dev_model` (this kernel's per-element decompose) and
//   `resident_dev_gemm_model` (the fused GEMM). Both proven bit-for-bit ==
//   `decompose_operand_scaled` / `matmul_field` / `ozaki_grad_gemm_scaled`.

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

// 2^-1 mod p = (p+1)/2 -- the base for negative exponents (unused here since
// operand scales s>=0, but kept for parity with ozaki_recombine.cu's gl_pow2).
#define GL_INV2 0x7FFFFFFF80000001ULL

// 2^e in Goldilocks (canonical residue). Bit-identical to crate::wide::pow2 and
// ozaki_recombine.cu's gl_pow2 (exp-by-squaring, exact modular arithmetic). This
// TU has internal linkage on all statics, so no symbol clash with that file.
static __device__ __forceinline__ uint64_t gl_pow2(long long e) {
    uint64_t base = (e >= 0) ? 2ULL : GL_INV2;
    unsigned long long ex = (e >= 0) ? (unsigned long long)e : (unsigned long long)(-e);
    uint64_t r = 1ULL, b = base;
    while (ex) {
        if (ex & 1ULL) r = gl_mul(r, b);
        b = gl_mul(b, b);
        ex >>= 1;
    }
    return r;
}

// The balanced residue of a canonical Goldilocks value `c` in [0,p): the unique
// g' in (-p/2, p/2] with g' == c (mod p). Threshold (p-1)/2 = GL_P>>1 (p odd),
// matching ozaki_grad::balanced_residue's integer `if c <= p/2` (u128 floor div).
// Returns int64: c when c <= (p-1)/2, else c - p (negative, |.| < p/2 < 2^63).
static __device__ __forceinline__ long long gl_balanced_residue(uint64_t c) {
    const uint64_t half = GL_P >> 1; // (p-1)/2 (p is odd)
    if (c <= half) return (long long)c;
    // c - p is negative; compute as -(p - c) so it stays in range.
    return -(long long)(GL_P - c);
}

// The i-th balanced base-256 digit of x (digit in [-128,127]), matching
// ozaki_grad::nth_balanced_limb / to_balanced_limbs_i128 exactly (rem_euclid 256,
// then map [128,255] -> [-128,-1]). Pure integer.
static __device__ __forceinline__ signed char nth_balanced_limb(long long x, int i) {
    for (int q = 0; q < i; ++q) {
        long long d = x % 256;
        if (d < 0) d += 256;      // rem_euclid: 0..255
        if (d >= 128) d -= 256;   // -> -128..127
        x = (x - d) / 256;        // exact
    }
    long long d = x % 256;
    if (d < 0) d += 256;
    if (d >= 128) d -= 256;
    return (signed char)d;
}

// Step 1: for each element, compute its balanced residue (with the optional
// on-grid scale mul x*2^s) into d_res, and atomically track max |residue| for the
// host to derive the limb count l = balanced_limb_count_exact(max_abs). `scale<0`
// = off-grid (residue of the value itself). d_maxabs is a single u64 (init 0).
static __global__ void residue_kernel(const uint64_t* __restrict__ d_in, long long* __restrict__ d_res,
                                      unsigned long long* __restrict__ d_maxabs, int n, int scale) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    uint64_t c = d_in[e];
    if (scale >= 0) c = gl_mul(c, gl_pow2((long long)scale)); // on-grid: x*2^s (field, canonical)
    long long r = gl_balanced_residue(c);
    d_res[e] = r;
    unsigned long long a = (r >= 0) ? (unsigned long long)r : (unsigned long long)(-r);
    atomicMax(d_maxabs, a);
}

// Step 2 (compact): split each residue into `l` balanced base-256 int8 limbs,
// writing plane-major COMPACT planes: out[i*n + e] = i-th limb of d_res[e]. This
// is the exact layout of ozaki_grad::flatten_planes(&split_planes_i128(res, l)).
static __global__ void limb_split_compact_kernel(const long long* __restrict__ d_res,
                                                 signed char* __restrict__ d_planes, int n, int l) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long x = d_res[e];
    for (int i = 0; i < l; ++i) {
        d_planes[(size_t)i * n + e] = nth_balanced_limb(x, i);
    }
}

// Step 2 (padded): split residues of a (rows x cols) operand into `l` planes laid
// out PADDED to (rows_pad x cols_pad), plane i at i*rows_pad*cols_pad. The padded
// buffer must be pre-zeroed so the pad region is 0 (a valid int8 limb).
//
// `transpose = 0` -> ROW-major: element e = r*cols + c at plane pos r*cols_pad + c.
// `transpose = 1` -> COLUMN-major (K-major): plane pos c*rows_pad + r -- the same
// padded (rows_pad x cols_pad) matrix, stored column-major.
//
// WHY THE TRANSPOSE EXISTS: the int8 tensor cores want BOTH GEMM operands K-major
// (that is cuBLAS's documented IMMA "TN" fast path). A(m x k) row-major already is
// K-major; B(k x n) row-major is not. This is the ONE place in the tree that
// WRITES its own limb planes, so it can choose the layout for free instead of
// paying a device transpose. The writes are strided in this mode (one byte per
// rows_pad stride), which costs O(operand) scattered bytes against an
// O(operand * K) GEMM.
//
// CPU model of BOTH layouts AND the GEMM that consumes them:
// `ozaki_grad::dev_i8_gemm_layout_model`.
static __global__ void limb_split_padded_kernel(const long long* __restrict__ d_res,
                                                signed char* __restrict__ d_planes, int rows, int cols,
                                                int rows_pad, int cols_pad, size_t plane_stride, int l,
                                                int transpose) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (e >= total) return;
    int r = e / cols;
    int c = e - r * cols;
    long long x = d_res[e];
    size_t pos = transpose ? ((size_t)c * rows_pad + r) : ((size_t)r * cols_pad + c);
    for (int i = 0; i < l; ++i) {
        d_planes[(size_t)i * plane_stride + pos] = nth_balanced_limb(x, i);
    }
}

// l = balanced_limb_count_exact(max_abs) on host (matches ozaki_grad exactly):
// smallest l s.t. max_abs <= 127*(256^l - 1)/255 (the positive tip of the
// balanced l-digit range is the binding limit).
static int balanced_limb_count_exact(unsigned long long max_abs) {
    if (max_abs == 0) return 1;
    int l = 1;
    for (;;) {
        // span = 127*(256^l - 1)/255 = 127 * sum_{i<l} 256^i, as __int128 (guards overflow).
        __int128 acc = 0, pw = 1;
        for (int i = 0; i < l; ++i) { acc += (__int128)127 * pw; pw *= 256; }
        if ((__int128)max_abs <= acc) return l;
        ++l;
    }
}

// Decompose a resident buffer -> residues + l. Fills *d_res_io (int64, n; caller
// frees) and returns l via *out_l. Returns a CUDA error code (0 ok). Does sync.
static int decompose_residues(const uint64_t* d_in, int n, int scale, long long** d_res_io, int* out_l) {
    cudaError_t e;
    long long* d_res = nullptr;
    unsigned long long* d_maxabs = nullptr;
    if ((e = cudaMalloc(&d_res, (size_t)n * sizeof(long long))) != cudaSuccess) return (int)e;
    *d_res_io = d_res;
    if ((e = cudaMalloc(&d_maxabs, sizeof(unsigned long long))) != cudaSuccess) return (int)e;
    if ((e = cudaMemset(d_maxabs, 0, sizeof(unsigned long long))) != cudaSuccess) { cudaFree(d_maxabs); return (int)e; }
    int tpb = 256;
    residue_kernel<<<(n + tpb - 1) / tpb, tpb>>>(d_in, d_res, d_maxabs, n, scale);
    if ((e = cudaGetLastError()) != cudaSuccess) { cudaFree(d_maxabs); return (int)e; }
    unsigned long long h_maxabs = 0;
    if ((e = cudaMemcpy(&h_maxabs, d_maxabs, sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess) {
        cudaFree(d_maxabs);
        return (int)e;
    }
    cudaFree(d_maxabs);
    *out_l = balanced_limb_count_exact(h_maxabs);
    return 0;
}

// ---------------------------------------------------------------------------
// Deliverable #1: standalone device operand decompose. From a RESIDENT u64 buffer
// (n canonical Goldilocks), produce COMPACT int8 balanced-residue planes (l*n,
// plane-major) RESIDENT on the device; returns their device pointer (caller frees
// via cudaFree / a dedicated free). *out_l = limb count, *out_scale = scale used
// (0 off-grid). scale param: >=0 known dyadic scale, <0 off-grid. nullptr on any
// CUDA error (sets *rc).
// ---------------------------------------------------------------------------
extern "C" signed char* zkml_ozaki_operand_planes_dev(const uint64_t* d_in, int n, int scale, int* out_l,
                                                      int* out_scale, int* rc) {
    if (rc) *rc = 0;
    long long* d_res = nullptr;
    signed char* d_planes = nullptr;
    int l = 0;
    auto fail = [&](int code) -> signed char* {
        if (d_res) cudaFree(d_res);
        if (d_planes) cudaFree(d_planes);
        if (rc) *rc = code;
        return nullptr;
    };
    int drc = decompose_residues(d_in, n, scale, &d_res, &l);
    if (drc != 0) return fail(drc);
    cudaError_t e;
    if ((e = cudaMalloc(&d_planes, (size_t)l * n * sizeof(signed char))) != cudaSuccess) return fail((int)e);
    int tpb = 256;
    limb_split_compact_kernel<<<(n + tpb - 1) / tpb, tpb>>>(d_res, d_planes, n, l);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail((int)e);
    cudaFree(d_res);
    if (out_l) *out_l = l;
    if (out_scale) *out_scale = (scale >= 0) ? scale : 0;
    return d_planes; // resident; caller frees
}

// Free the compact int8 plane buffer returned above.
extern "C" void zkml_ozaki_operand_planes_free(signed char* d) {
    if (d) cudaFree(d);
}

// D->H download of n int8 from a device buffer (GpuI8Planes gate validation).
extern "C" int zkml_download_i8(const signed char* d, signed char* h, size_t n) {
    cudaError_t e = cudaMemcpy(h, d, n * sizeof(signed char), cudaMemcpyDeviceToHost);
    return (int)e;
}

// ---------------------------------------------------------------------------
// Deliverable #2/#3: fused device-handle-input GEMM. Decompose BOTH resident
// operands to int8 planes ON DEVICE (via the residue+limb-split kernels), run the
// WMMA int8 limb GEMM over all l_a*l_b pairs, and recombine -- returning the
// resident m*n canonical-Goldilocks witness tensor. NO host Matrix, NO operand
// re-upload: only d_a/d_b (already resident) are read, only the small max-abs
// scalar + shift table cross the bus. Mirror of resident_dev_gemm_model.
// ---------------------------------------------------------------------------

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

static inline int round_up_op(int x, int m) { return (x + m - 1) / m * m; }

// THE limb-pair GEMM (cuda/ozaki_int8_gemm.cu): cuBLAS int8 -> int32 with the
// naive WMMA kernel as fallback. `b_col_major = 1` here -- this entry writes its
// own B planes, so it stages them K-major and gets the IMMA "TN" fast path.
// This file used to carry a private copy of the naive kernel, which is how the
// witness path stayed ~4000x off int8 peak.
extern "C" int zkml_ozaki_i8_gemm(const signed char* dA, const signed char* dB, int32_t* dC, int M,
                                  int N, int K, int b_col_major);

// Per-pair field multiplier mult[p] = 2^(shifts[p] + unscale_exp) (field
// distributivity folds the 2^-(s_a+s_b) unscale into each pair -- identical to
// ozaki_recombine.cu, ADD not subtract since unscale_exp is negative).
static __global__ void op_mult_kernel(uint64_t* __restrict__ mult, const int* __restrict__ shifts,
                                      int n_pairs, int unscale_exp) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    mult[p] = gl_pow2((long long)shifts[p] + (long long)unscale_exp);
}

// out[e] = sum_p mult[p] * lift(planes[p][e]) over Goldilocks. Planes PADDED:
// plane p element (i,j) at planes[p*plane_stride + i*row_stride + j]; the compact
// m x n output reads only the valid top-left region. lift(v): v>=0 -> v; v<0 -> p-|v|.
//
// `accumulate` folds this call's pairs INTO out[e] instead of overwriting -- what
// makes the pair loop chunkable (identical to ozaki_recombine.cu's kernel; its
// ungated CPU model is `ozaki_grad::tests::recombine_planes_chunked_cpu`, and the
// argument that chunked == whole is that field addition is exact and the pairs are
// still walked in ascending order).
static __global__ void op_recombine_kernel(const int32_t* __restrict__ planes,
                                           const uint64_t* __restrict__ mult, uint64_t* __restrict__ out,
                                           int n_pairs, uint32_t m, uint32_t n, size_t plane_stride,
                                           uint32_t row_stride, int accumulate) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * n;
    if (e >= total) return;
    uint32_t i = (uint32_t)(e / n);
    uint32_t j = (uint32_t)(e - (size_t)i * n);
    size_t src = (size_t)i * row_stride + j;
    uint64_t acc = accumulate ? out[e] : 0ULL;
    for (int p = 0; p < n_pairs; ++p) {
        int32_t v = planes[(size_t)p * plane_stride + src];
        uint64_t lift = (v >= 0) ? (uint64_t)v : (GL_P - (uint64_t)(-(long long)v));
        acc = gl_add(acc, gl_mul(lift, mult[p]));
    }
    out[e] = acc;
}

// Decompose a resident operand straight into PADDED int8 planes (rows_pad x cols_pad),
// returning the padded plane buffer + l. `transpose` = stage each plane COLUMN-major
// (see limb_split_padded_kernel). d_planes_io freed by caller.
static int decompose_padded(const uint64_t* d_in, int rows, int cols, int rows_pad, int cols_pad, int scale,
                            int transpose, signed char** d_planes_io, int* out_l) {
    cudaError_t e;
    long long* d_res = nullptr;
    int l = 0;
    int drc = decompose_residues(d_in, rows * cols, scale, &d_res, &l);
    if (drc != 0) { if (d_res) cudaFree(d_res); return drc; }
    size_t plane_stride = (size_t)rows_pad * cols_pad;
    signed char* d_planes = nullptr;
    if ((e = cudaMalloc(&d_planes, plane_stride * (size_t)l)) != cudaSuccess) { cudaFree(d_res); return (int)e; }
    if ((e = cudaMemset(d_planes, 0, plane_stride * (size_t)l)) != cudaSuccess) { cudaFree(d_res); cudaFree(d_planes); return (int)e; }
    int total = rows * cols, tpb = 256;
    limb_split_padded_kernel<<<(total + tpb - 1) / tpb, tpb>>>(d_res, d_planes, rows, cols, rows_pad,
                                                               cols_pad, plane_stride, l, transpose);
    if ((e = cudaGetLastError()) != cudaSuccess) { cudaFree(d_res); cudaFree(d_planes); return (int)e; }
    cudaFree(d_res);
    *d_planes_io = d_planes;
    *out_l = l;
    return 0;
}

// Fused device-handle-input GEMM. d_a (m*k), d_b (k*n) are RESIDENT canonical-u64
// Goldilocks. s_a/s_b: >=0 known dyadic scale, <0 off-grid. Returns the resident
// m*n recombined tensor (canonical u64; caller frees via zkml_gl2_free). Writes
// *out_la/*out_lb (limb counts). nullptr on any CUDA error (sets *rc).
//
// **THE PAIR LOOP IS CHUNKED**, same as ozaki_recombine.cu's host-plane entry. It
// used to size dC for ALL la*lb planes at once: Mp*Np*la*lb*4 bytes, which is
// 154.6 GB at the seq-4096 unembedding with 72 limb pairs and 32.2 GB even at 15.
// That cudaMalloc fails, the whole entry returns nullptr, `res.witness_gemm` falls
// back to the host mirror -- and the census reported it as a DEVICE hit (see
// `gpu_dispatch::Probe::attempt_fallback`). Peak is now
//   dA + dB (int8 operand planes) + chunk * Mp*Np*4 + m*n*8,
// i.e. the hard OOM cliff becomes a bandwidth cost. Bit-identical: field addition
// is exact and the pairs are still walked in ascending order (CPU model:
// `ozaki_grad::tests::recombine_planes_chunked_cpu`).
//
// `chunk <= 0` = AUTO from the plane budget below (the caller passes
// `ZKML_OZAKI_CHUNK`, so a sweep costs no rebuild).
#define ZKML_OZAKI_OP_CHUNK_BUDGET ((size_t)2 << 30) // 2 GiB of int32 planes

extern "C" uint64_t* zkml_ozaki_gemm_recombine_resident_dev(const uint64_t* d_a, const uint64_t* d_b, int s_a,
                                                            int s_b, int m, int k, int n, int chunk,
                                                            int* out_la, int* out_lb, int* rc) {
    if (rc) *rc = 0;
    int Mp = round_up_op(m, WMMA_M), Kp = round_up_op(k, WMMA_K), Np = round_up_op(n, WMMA_N);
    signed char *dA = nullptr, *dB = nullptr;
    int32_t* dC = nullptr;
    int* d_shifts = nullptr;
    uint64_t *d_mult = nullptr, *d_out = nullptr;
    int la = 0, lb = 0;
    cudaError_t e;
    auto fail = [&](int code) -> uint64_t* {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        if (d_shifts) cudaFree(d_shifts);
        if (d_mult) cudaFree(d_mult);
        if (d_out) cudaFree(d_out);
        if (rc) *rc = code;
        return nullptr;
    };
    // Decompose both resident operands to PADDED int8 planes on device (no
    // re-upload). B is staged COLUMN-major (transpose=1) so both GEMM operands are
    // K-major -- the IMMA "TN" fast path.
    int drc = decompose_padded(d_a, m, k, Mp, Kp, s_a, /*transpose=*/0, &dA, &la);
    if (drc != 0) return fail(drc);
    drc = decompose_padded(d_b, k, n, Kp, Np, s_b, /*transpose=*/1, &dB, &lb);
    if (drc != 0) return fail(drc);

    // Shift table (host) + unscale exponent -- both derived from l_a/l_b/scales,
    // known only now the residue reductions have set l_a/l_b. shifts[i*lb+j]=8*(i+j).
    int n_pairs = la * lb;
    int* h_shifts = (int*)malloc((size_t)n_pairs * sizeof(int));
    if (!h_shifts) return fail((int)cudaErrorMemoryAllocation);
    for (int i = 0; i < la; i++)
        for (int j = 0; j < lb; j++) h_shifts[i * lb + j] = 8 * (i + j);
    int sca = (s_a >= 0) ? s_a : 0;
    int scb = (s_b >= 0) ? s_b : 0;
    int unscale_exp = -(sca + scb);

    if ((e = cudaMalloc(&d_shifts, (size_t)n_pairs * sizeof(int))) != cudaSuccess) { free(h_shifts); return fail((int)e); }
    if ((e = cudaMemcpy(d_shifts, h_shifts, (size_t)n_pairs * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess) {
        free(h_shifts);
        return fail((int)e);
    }
    free(h_shifts);
    if ((e = cudaMalloc(&d_mult, (size_t)n_pairs * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    int tpb = 128;
    op_mult_kernel<<<(n_pairs + tpb - 1) / tpb, tpb>>>(d_mult, d_shifts, n_pairs, unscale_exp);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);

    size_t cPlane = (size_t)Mp * Np, plane_bytes = cPlane * sizeof(int32_t);
    if (chunk <= 0) {
        size_t fit = plane_bytes ? (ZKML_OZAKI_OP_CHUNK_BUDGET / plane_bytes) : (size_t)n_pairs;
        chunk = (int)(fit < 1 ? 1 : (fit > (size_t)n_pairs ? (size_t)n_pairs : fit));
    } else if (chunk > n_pairs) {
        chunk = n_pairs;
    }
    if ((e = cudaMalloc(&dC, plane_bytes * (size_t)chunk)) != cudaSuccess) return fail((int)e);
    // d_out accumulates across chunks, so it must start at the field zero.
    if ((e = cudaMalloc(&d_out, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);
    if ((e = cudaMemset(d_out, 0, (size_t)m * n * sizeof(uint64_t))) != cudaSuccess) return fail((int)e);

    size_t aPlane = (size_t)Mp * Kp, bPlane = (size_t)Kp * Np;
    int tpb2 = 256;
    size_t total = (size_t)m * n;
    size_t blocks = (total + tpb2 - 1) / tpb2;
    for (int base = 0; base < n_pairs; base += chunk) {
        int cnt = (n_pairs - base < chunk) ? (n_pairs - base) : chunk;
        for (int t = 0; t < cnt; t++) {
            int p = base + t;
            int grc = zkml_ozaki_i8_gemm(dA + (size_t)(p / lb) * aPlane, dB + (size_t)(p % lb) * bPlane,
                                         dC + (size_t)t * cPlane, Mp, Np, Kp, /*b_col_major=*/1);
            if (grc != 0) return fail(grc);
        }
        if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
        // Same stream, so the recombine is ordered after this chunk's GEMMs and
        // before the next chunk overwrites dC. dC is PADDED: plane_stride=Mp*Np,
        // row_stride=Np; the compact m x n output reads the top-left region.
        op_recombine_kernel<<<(unsigned int)blocks, tpb2>>>(dC, d_mult + base, d_out, cnt, (uint32_t)m,
                                                            (uint32_t)n, cPlane, (uint32_t)Np,
                                                            /*accumulate=*/1);
        if ((e = cudaGetLastError()) != cudaSuccess) return fail((int)e);
    }
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail((int)e);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFree(d_shifts);
    cudaFree(d_mult);
    if (out_la) *out_la = la;
    if (out_lb) *out_lb = lb;
    return d_out; // resident; caller frees via zkml_gl2_free
}
