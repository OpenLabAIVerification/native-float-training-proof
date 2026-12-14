// Device-side small-alphabet expansion: out[i] = table[indices[i]].
//
// Every quantized operand format has a tiny alphabet (FP8: 256 bit
// patterns, BF16/FP16: 65536), so the value -> field-element conversion
// feeding a commitment MSM is a pure gather from a precomputed table of
// 32-byte field elements (bn254 Fr in ICICLE's byte layout, uploaded once
// per format). The host then ships 1-2 bytes per element instead of 32,
// and the per-element Montgomery conversion that used to run on the CPU
// happens once per TABLE ENTRY instead of once per weight.
//
// The kernel does no field arithmetic at all -- it moves bytes -- so its
// output is bit-identical to the host-side table path in dyadic.rs.

#include <cuda_runtime.h>
#include <stdint.h>

// One 32-byte field element, moved as two 16-byte vector loads/stores.
struct __align__(16) Record32 {
    uint4 lo;
    uint4 hi;
};

template <typename Idx>
static __global__ void expand_kernel(const Idx* __restrict__ indices,
                                     const Record32* __restrict__ table,
                                     Record32* __restrict__ out,
                                     size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = table[indices[i]];
    }
}

// All launchers here enqueue on the legacy default stream and return
// WITHOUT synchronizing: work queued later on the default stream (the
// fold path's vec-ops) is ordered after the expansion for free. A caller
// handing the buffer to a consumer that may use its own non-blocking
// streams (ICICLE's MSM) must call zkml_device_sync() first.
extern "C" int zkml_device_sync(void) {
    return cudaDeviceSynchronize();
}

// All pointers are device pointers. Returns a cudaError_t (0 = success).
extern "C" int zkml_expand_table32(const void* d_indices,
                                   int index_bytes,
                                   const void* d_table,
                                   void* d_out,
                                   size_t n) {
    if (n == 0) {
        return cudaSuccess;
    }
    const int threads = 256;
    // Callers chunk uploads well below 2^31 * threads elements, so a flat
    // 1-D grid never overflows gridDim.x.
    unsigned int blocks = (unsigned int)((n + threads - 1) / threads);
    if (index_bytes == 1) {
        expand_kernel<uint8_t><<<blocks, threads>>>(
            (const uint8_t*)d_indices, (const Record32*)d_table, (Record32*)d_out, n);
    } else if (index_bytes == 2) {
        expand_kernel<uint16_t><<<blocks, threads>>>(
            (const uint16_t*)d_indices, (const Record32*)d_table, (Record32*)d_out, n);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Strided gather for DEVICE-RESIDENT packed matrices: expands a
// (n_rows x n_cols) window of a row-major byte matrix into field
// elements, optionally reading TRANSPOSED (out row r, col c <- source
// [c][row_offset + r]) so the column-combine orientation needs no
// host-side transposed re-pack. `src_stride` is the source matrix's
// row length; `row_offset` selects the chunk (in normalized rows).
template <typename Idx>
static __global__ void expand_gather_kernel(const Idx* __restrict__ src,
                                            const Record32* __restrict__ table,
                                            Record32* __restrict__ out,
                                            size_t n_rows,
                                            size_t n_cols,
                                            size_t src_stride,
                                            size_t row_offset,
                                            int transposed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_rows * n_cols) {
        size_t r = i / n_cols;
        size_t c = i % n_cols;
        size_t src_idx = transposed ? c * src_stride + row_offset + r
                                    : (row_offset + r) * src_stride + c;
        out[i] = table[src[src_idx]];
    }
}

// Exact int64 GEMV over a device-resident row-major byte matrix W
// (k_dim x out_dim, element W[k*out_dim + j]) against an int64 activation
// vector `a` (length k_dim), through a 256-entry signed int64 table that
// maps each W byte to its integer value:
//   out[j] = sum_k a[k] * itable[W[k*out_dim + j]]
// The result is exact provided |out[j]| < 2^63 (the caller's range guard
// ensures this: a_max * w_max * k_dim stays well under 2^62 for the decode
// shapes). One thread per output column j; for each k, consecutive threads
// read consecutive W bytes, so the dominant W traffic is fully coalesced.
// This is the M=1 decode matmul run on the GPU's integer units instead of
// expanding every weight to a 254-bit field element and field-folding.
static __global__ void gemv_i64_kernel(const uint8_t* __restrict__ w,
                                       const long long* __restrict__ itable,
                                       const long long* __restrict__ a,
                                       long long* __restrict__ out,
                                       int k_dim,
                                       int out_dim) {
    __shared__ long long s_tab[256];
    for (int t = threadIdx.x; t < 256; t += blockDim.x) {
        s_tab[t] = itable[t];
    }
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= out_dim) {
        return;
    }
    long long acc = 0;
    size_t idx = (size_t)j;
    for (int k = 0; k < k_dim; ++k) {
        acc += a[k] * s_tab[w[idx]];
        idx += (size_t)out_dim;
    }
    out[j] = acc;
}

// Launch-only (legacy default stream); the caller syncs before copy-back.
extern "C" int zkml_gemv_i64(const void* d_w,
                             const void* d_itable,
                             const void* d_a,
                             void* d_out,
                             int k_dim,
                             int out_dim) {
    if (k_dim <= 0 || out_dim <= 0) {
        return cudaSuccess;
    }
    const int threads = 256;
    unsigned int blocks = (unsigned int)((out_dim + threads - 1) / threads);
    gemv_i64_kernel<<<blocks, threads>>>(
        (const uint8_t*)d_w, (const long long*)d_itable, (const long long*)d_a,
        (long long*)d_out, k_dim, out_dim);
    return cudaGetLastError();
}

extern "C" int zkml_expand_gather32(const void* d_src,
                                    int index_bytes,
                                    const void* d_table,
                                    void* d_out,
                                    size_t n_rows,
                                    size_t n_cols,
                                    size_t src_stride,
                                    size_t row_offset,
                                    int transposed) {
    size_t n = n_rows * n_cols;
    if (n == 0) {
        return cudaSuccess;
    }
    const int threads = 256;
    unsigned int blocks = (unsigned int)((n + threads - 1) / threads);
    if (index_bytes == 1) {
        expand_gather_kernel<uint8_t><<<blocks, threads>>>(
            (const uint8_t*)d_src, (const Record32*)d_table, (Record32*)d_out,
            n_rows, n_cols, src_stride, row_offset, transposed);
    } else if (index_bytes == 2) {
        expand_gather_kernel<uint16_t><<<blocks, threads>>>(
            (const uint16_t*)d_src, (const Record32*)d_table, (Record32*)d_out,
            n_rows, n_cols, src_stride, row_offset, transposed);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
