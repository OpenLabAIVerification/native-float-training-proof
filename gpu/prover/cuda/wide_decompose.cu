// GPU-residency: integer digit decompose / recompose on device (non-GEMM
// witness). Pure shifts + masks — NO float, NO field arithmetic — so this ports
// bit-for-bit from the CPU reference `wide::decompose_digits` /
// `wide::recompose_digits` (src/wide.rs) by construction.
//
//   decompose: out[e*num_digits + d] = (mag[e] >> (d*digit_bits)) & mask
//   recompose: out[e] = sum_d digits[e*num_digits + d] << (d*digit_bits)
//
// with num_digits = total_bits / digit_bits and
//   mask = digit_bits >= 64 ? ~0ULL : (1ULL << digit_bits) - 1
// (the >=64 guard avoids the UB the CPU `(1u64<<digit_bits)-1` would also hit;
// in practice digit_bits is 8/12/16). A shift amount >= 64 yields 0, matching
// the CPU where such a digit position lies entirely above the magnitude's bits.
//
// Validated against the CPU by the pure-Rust kernel model gate
// `wide::tests::decompose_recompose_kernel_model_matches_cpu_bit_for_bit`
// (default build) and, on the box, by an FFI round-trip gate (feature
// `cuda_kernels`).

#include <cuda_runtime.h>
#include <cstdint>

// One thread per (element, digit): a single shift + mask.
static __global__ void decompose_digits_kernel(const unsigned long long* __restrict__ mag, int n,
                                               int total_bits, int digit_bits,
                                               unsigned long long* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_digits = total_bits / digit_bits;
    long long total = (long long)n * num_digits;
    if (idx >= total) return;
    int e = idx / num_digits;
    int d = idx % num_digits;
    unsigned long long mask = (digit_bits >= 64) ? ~0ULL : ((1ULL << digit_bits) - 1ULL);
    int sh = d * digit_bits;
    out[idx] = (sh >= 64) ? 0ULL : ((mag[e] >> sh) & mask);
}

// One thread per element: fold the digits back (wrapping add, matching u64).
static __global__ void recompose_digits_kernel(const unsigned long long* __restrict__ digits, int n,
                                               int num_digits, int digit_bits,
                                               unsigned long long* __restrict__ out) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long acc = 0ULL;
    const unsigned long long* drow = digits + (size_t)e * num_digits;
    for (int d = 0; d < num_digits; ++d) {
        int sh = d * digit_bits;
        if (sh < 64) acc += (drow[d] << sh);
    }
    out[e] = acc;
}

// Host entry: decompose n magnitudes into n*num_digits little-endian digits.
// Returns 0 on success, nonzero CUDA error otherwise.
extern "C" int zkml_wide_decompose_host(const unsigned long long* mag, int n, int total_bits, int digit_bits,
                                        unsigned long long* out) {
    if (n <= 0 || digit_bits <= 0 || total_bits % digit_bits != 0) return (n <= 0) ? 0 : -2;
    int num_digits = total_bits / digit_bits;

    unsigned long long* dMag = nullptr;
    unsigned long long* dOut = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dMag) cudaFree(dMag);
        if (dOut) cudaFree(dOut);
        return (int)rc;
    };

    size_t n_out = (size_t)n * num_digits;
    if ((e = cudaMalloc(&dMag, (size_t)n * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dOut, n_out * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dMag, mag, (size_t)n * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);

    int block = 256;
    int grid = (int)((n_out + block - 1) / block);
    decompose_digits_kernel<<<grid, block>>>(dMag, n, total_bits, digit_bits, dOut);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(out, dOut, n_out * sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}

// Host entry: recompose n*num_digits digits back into n magnitudes.
// Returns 0 on success, nonzero CUDA error otherwise.
extern "C" int zkml_wide_recompose_host(const unsigned long long* digits, int n, int num_digits, int digit_bits,
                                        unsigned long long* out) {
    if (n <= 0 || num_digits <= 0 || digit_bits <= 0) return (n <= 0) ? 0 : -2;

    unsigned long long* dDigits = nullptr;
    unsigned long long* dOut = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dDigits) cudaFree(dDigits);
        if (dOut) cudaFree(dOut);
        return (int)rc;
    };

    size_t n_dig = (size_t)n * num_digits;
    if ((e = cudaMalloc(&dDigits, n_dig * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dOut, (size_t)n * sizeof(unsigned long long))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dDigits, digits, n_dig * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess)
        return cleanup(e);

    int block = 256;
    int grid = (n + block - 1) / block;
    recompose_digits_kernel<<<grid, block>>>(dDigits, n, num_digits, digit_bits, dOut);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(out, dOut, (size_t)n * sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return cleanup(e);
    return cleanup(cudaSuccess);
}
