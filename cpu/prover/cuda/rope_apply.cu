// GPU-residency: the RoPE apply witness on device (non-GEMM witness), over base
// Goldilocks. Reproduces the CPU witness `rope::rope_apply` (src/rope.rs):
//     Y = C ⊙ X + S ⊙ X̃,   X̃ = swap_pairs(X)
// i.e. per element y[row,j] = C[row,j]·X[row,j] + S[row,j]·X[row, j^1].
//
// C and S are PUBLIC field matrices (the FP8/BF16-quantized cos / ±sin tables);
// the only transcendental (libm cos/sin) lives in the HOST build-once table
// construction (`RopeConfig::tables`), never in the kernel. The applied op here
// is PURE field multiply-add — so it ports bit-exact. The single structural
// point vs the CPU (which materializes X̃) is that the adjacent-column-pair swap
// is a toggle of the lowest column bit: index j ↦ j^1 within each row.
//
// Operands are CANONICAL u64 Goldilocks (arkworks `into_bigint().0[0]`), the same
// convention as cuda/goldilocks_ntt.cu; gl_mul/gl_add (goldilocks.cuh) take and
// return canonical u64. Layout: row-major, n = rows*cols, cols = 1<<n_dim_vars
// (>= 2, columns come in pairs).
//
// Validated against the CPU by the pure-Rust kernel model gate
// `rope::tests::rope_apply_kernel_model_matches_cpu_bit_for_bit` (default build,
// pins the multiply-add structure + XOR-swap indexing over Goldilocks) and, on
// the box, by an FFI round-trip gate (feature `cuda_kernels`). The device
// gl_mul/gl_add are separately gated bit-exact vs arkworks in the goldilocks_ntt
// suite.

#include <cstdint>
#include <cuda_runtime.h>
#include "goldilocks.cuh"

// One thread per element k = row*cols + j.
static __global__ void rope_apply_kernel(const uint64_t* __restrict__ c, const uint64_t* __restrict__ s,
                                         const uint64_t* __restrict__ x, int rows, int cols,
                                         uint64_t* __restrict__ y) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * cols;
    if (k >= total) return;
    int j = (int)(k % cols);
    long long base = k - j;             // row * cols
    long long swapped = base + (j ^ 1); // adjacent-pair swap = toggle lowest col bit
    uint64_t term_c = gl_mul(c[k], x[k]);
    uint64_t term_s = gl_mul(s[k], x[swapped]);
    y[k] = gl_add(term_c, term_s);
}

// Host entry: RoPE apply over canonical-u64 Goldilocks operands.
//   c, s, x : rows*cols canonical u64 each (C, S public tables; X the committed input)
//   y       : rows*cols canonical u64 output (wide dyadic at ROPE_OUT_FRAC_BITS)
// Returns 0 on success, nonzero CUDA error otherwise.
extern "C" int zkml_rope_apply_host(const uint64_t* c, const uint64_t* s, const uint64_t* x, int rows, int cols,
                                    uint64_t* y) {
    if (rows <= 0 || cols <= 0) return 0;
    size_t n = (size_t)rows * cols;

    uint64_t* dC = nullptr;
    uint64_t* dS = nullptr;
    uint64_t* dX = nullptr;
    uint64_t* dY = nullptr;
    cudaError_t e;
    auto cleanup = [&](cudaError_t rc) -> int {
        if (dC) cudaFree(dC);
        if (dS) cudaFree(dS);
        if (dX) cudaFree(dX);
        if (dY) cudaFree(dY);
        return (int)rc;
    };

    if ((e = cudaMalloc(&dC, n * sizeof(uint64_t))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dS, n * sizeof(uint64_t))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dX, n * sizeof(uint64_t))) != cudaSuccess) return cleanup(e);
    if ((e = cudaMalloc(&dY, n * sizeof(uint64_t))) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(dC, c, n * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dS, s, n * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);
    if ((e = cudaMemcpy(dX, x, n * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess) return cleanup(e);

    int block = 256;
    int grid = (int)((n + block - 1) / block);
    rope_apply_kernel<<<grid, block>>>(dC, dS, dX, rows, cols, dY);
    if ((e = cudaGetLastError()) != cudaSuccess) return cleanup(e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return cleanup(e);

    if ((e = cudaMemcpy(y, dY, n * sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) return cleanup(e);
    return cleanup(cudaSuccess);
}
