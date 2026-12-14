// SiLU gather on the device: out[i] = table[silu_index(gate[i])], the device twin of
// faithful_inference::derive_perm + gather_resident (mlp::sound::silu_index).
// Open profile only: the quantize core branches on the gate value and the table is
// read at a gate-derived index (R-SC5); the caller refuses a hiding profile by name.
#include <cuda_runtime.h>
#include <cstdint>

#include "goldilocks.cuh"
#include "quantize_core.cuh"

#define FWD3_SILU_TABLE_LEN 256
#define FWD3_MANTISSA_BITS 62

// fp8_rank of an (optionally zero) quantized value, as mlp::sound::fp8_rank.
static __device__ __forceinline__ unsigned fwd3_rank(bool sign, unsigned exp_f, unsigned mant_f) {
    unsigned code = (exp_f << 3) | mant_f;
    return sign ? 127u - code : 128u + code;
}

static __global__ void fwd3_silu_kernel(const uint64_t* __restrict__ gate, const uint64_t* __restrict__ table,
                                        uint64_t* __restrict__ out, size_t n, uint64_t pow2_frac,
                                        uint64_t pow2_cap, int frac_ok, int exp2, QParams p) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t half = (GL_P - 1) / 2;
    uint64_t v = gate[i];
    uint64_t scaled = gl_mul(v, pow2_frac);
    bool nonneg = scaled <= half;
    uint64_t mag = nonneg ? scaled : GL_P - scaled;
    unsigned idx;
    if (frac_ok && mag < (1ULL << FWD3_MANTISSA_BITS)) {
        unsigned e = 0, m = 0;
        bool zero = quantize_fields(mag, exp2, p, e, m);
        idx = zero ? fwd3_rank(false, 0, 0) : fwd3_rank(!nonneg, e, m);
    } else {
        uint64_t s2 = gl_mul(v, pow2_cap);
        idx = (s2 <= half) ? (FWD3_SILU_TABLE_LEN - 1) : 0u;
    }
    out[i] = table[idx];
}

// d_gate (n canonical Goldilocks, resident) -> a fresh resident u64 buffer (n); the
// caller frees it via zkml_gl2_free. `format`: 0 = FP8 (480 grid), 3 = FP8 OCP448.
// nullptr on any CUDA error or a bad format (sets *rc).
extern "C" uint64_t* zkml_fwd3_silu_gather(const uint64_t* d_gate, const uint64_t* d_table_out, size_t table_len,
                                           size_t n, uint64_t pow2_frac, uint64_t pow2_cap, int frac_ok,
                                           int exp2, int format, int* rc) {
    if (rc) *rc = 0;
    if (n == 0 || table_len != FWD3_SILU_TABLE_LEN) {
        if (rc) *rc = -2;
        return nullptr;
    }
    QParams p;
    if (format == 0) p = QParams{7, 3, 15, 7, 15ULL, 5, 1, 0, 0, 0};
    else if (format == 3) p = QParams{7, 3, 15, 6, 14ULL, 5, 1, 0, 0, 1};
    else {
        if (rc) *rc = -2;
        return nullptr;
    }
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int tpb = 256;
    fwd3_silu_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_gate, d_table_out, d_out, n, pow2_frac,
                                                                   pow2_cap, frac_ok, exp2, p);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out;
}

// Enqueue-only form for the forward module: writes d_out (n words, caller's arena
// region) on `s`; no allocation, no sync. 0, a cudaError_t, or -2 on a bad shape.
extern "C" int zkml_fwd3_silu_gather_dst(const uint64_t* d_gate, const uint64_t* d_table_out, uint64_t* d_out,
                                         size_t table_len, size_t n, uint64_t pow2_frac, uint64_t pow2_cap,
                                         int frac_ok, int exp2, int format, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0 || table_len != FWD3_SILU_TABLE_LEN) return -2;
    QParams p;
    if (format == 0) p = QParams{7, 3, 15, 7, 15ULL, 5, 1, 0, 0, 0};
    else if (format == 3) p = QParams{7, 3, 15, 6, 14ULL, 5, 1, 0, 0, 1};
    else return -2;
    int tpb = 256;
    fwd3_silu_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb, 0, s>>>(d_gate, d_table_out, d_out, n, pow2_frac,
                                                                         pow2_cap, frac_ok, exp2, p);
    return (int)cudaGetLastError();
}
