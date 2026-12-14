// GPU-residency: the wide-softmax exp recombine on device (non-GEMM witness).
//
// Reproduces, BIT-FOR-BIT, the CPU integer reference
// `wide_exp::WideExpTables::exp_fixed_from_digits` (src/wide_exp.rs): given a
// softmax row's base-2^digit_bits digits of delta = s_max - s_i (all >= 0), the
// fixed-point exp(-delta) at `out_frac_bits` is a u128 RESCALE CHAIN over the
// per-digit-position public tables:
//     acc = 1 << shift;                       // 1.0 at out_frac
//     for j in 0..num_digits:
//         acc = (acc * T[j][digit_j]) >> shift;
//     out = (u64)acc;
// Pure integer/table arithmetic — NO float in the kernel. The tables T carry the
// only transcendental (libm exp), and they are built ONCE on the host (identical
// for prover and verifier) and uploaded. exp(-x) <= 1 keeps every intermediate
// <= 2^shift so the u128 never overflows (shift = out_frac_bits <= 62).
//
// Layout (flat, the FFI's contract):
//   tables : num_digits * table_size u64, position-major (T[j][d] at j*table_size + d),
//            table_size = 1 << digit_bits.
//   digits : n_rows * num_digits u64, row-major (digit j of row r at r*num_digits + j).
//   out    : n_rows u64 (the fixed-point exp numerators).
//
// Correctness is validated against the CPU by the pure-Rust kernel model gate
// `wide_exp::tests::exp_fixed_kernel_model_matches_cpu_bit_for_bit` (default
// build) and, on the box, by an FFI round-trip gate (feature `cuda_kernels`).

#include <cuda_runtime.h>
#include <cstdint>

typedef unsigned __int128 u128;

// One thread per softmax row: the u128 rescale chain, byte-identical to
// exp_fixed_from_digits.
static __global__ void wide_exp_fixed_kernel(const unsigned long long* __restrict__ tables,
                                             int table_size, int num_digits,
                                             const unsigned long long* __restrict__ digits, int n_rows,
                                             unsigned shift, unsigned long long* __restrict__ out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    u128 acc = (u128)1 << shift; // 1.0 at out_frac
    const unsigned long long* drow = digits + (size_t)row * num_digits;
    for (int j = 0; j < num_digits; ++j) {
        unsigned long long d = drow[j]; // in range by construction (verifier range-checks it)
        u128 factor = (u128)tables[(size_t)j * table_size + d];
        acc = (acc * factor) >> shift;
    }
    out[row] = (unsigned long long)acc;
}

// Host entry: fixed-point exp(-delta) for n_rows softmax rows.
//   tables[j*table_size + d] : round(exp(-d * 2^(j*digit_bits - frac_bits)) * 2^out_frac_bits)
//   digits[row*num_digits + j]: base-2^digit_bits digit j of delta_row
//   out[row]                 : exp numerator at out_frac_bits (u64)
//   shift                    : out_frac_bits (<= 62)
// Returns 0 on success, nonzero CUDA error otherwise.
extern "C" int zkml_wide_exp_fixed_host(const unsigned long long* tables, int table_size, int num_digits,
                                        const unsigned long long* digits, int n_rows, unsigned shift,
                                        unsigned long long* out) {
    if (n_rows <= 0 || num_digits <= 0 || table_size <= 0) return 0;

    unsigned long long* dTables = nullptr;
    unsigned long long* dDigits = nullptr;
    unsigned long long* dOut = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dTables) cudaFree(dTables);
        if (dDigits) cudaFree(dDigits);
        if (dOut) cudaFree(dOut);
        return (int)rc;
    };

    size_t n_tab = (size_t)num_digits * table_size;
    size_t n_dig = (size_t)n_rows * num_digits;
    if ((e = cudaMalloc(&dTables, n_tab * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dDigits, n_dig * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dOut, (size_t)n_rows * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(dTables, tables, n_tab * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);
    if ((e = cudaMemcpy(dDigits, digits, n_dig * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);

    int block = 256;
    int grid = (n_rows + block - 1) / block;
    wide_exp_fixed_kernel<<<grid, block>>>(dTables, table_size, num_digits, dDigits, n_rows, shift, dOut);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(out, dOut, (size_t)n_rows * sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}
