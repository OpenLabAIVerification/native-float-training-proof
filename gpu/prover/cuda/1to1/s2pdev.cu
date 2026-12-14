// PORT-DEV: m dot products sum_i f_h[i] * g_h[i] over resident extension buffers.
// One launch pair and one result block for all m instances. Field addition is
// exact, so the sum does not depend on the grouping.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../ext_field.cuh"

extern "C" void zkml_1to1_ak3_log_ext(uint32_t id, uint64_t a, uint32_t b, uint32_t c);

namespace {

constexpr unsigned T = 256;
// T-SC1 launch-log ids (< M_PUSH_ACC = 100 in s2ak3_e3.cu).
constexpr uint32_t K_PDEV_DOT_PART = 43;
constexpr uint32_t K_PDEV_DOT_FIN = 44;

// Block (b, h) sums its slice of instance h; thread results meet in shared memory.
static __global__ void pd_dot_part(const uint64_t* ptrs, size_t m, size_t n, size_t per, uint64_t* part) {
    __shared__ uint64_t sh[T * EXT_D];
    const uint64_t* const* pp = reinterpret_cast<const uint64_t* const*>(ptrs);
    const uint64_t* a = pp[blockIdx.y];
    const uint64_t* b = pp[m + blockIdx.y];
    size_t lo = (size_t)blockIdx.x * per, hi = lo + per < n ? lo + per : n;
    extf acc = ext_zero();
    for (size_t i = lo + threadIdx.x; i < hi; i += blockDim.x) acc = ext_add(acc, ext_mul(ext_ld(a, i), ext_ld(b, i)));
    ext_st(sh, threadIdx.x, acc);
    __syncthreads();
    for (unsigned s = T / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ext_st(sh, threadIdx.x, ext_add(ext_ld(sh, threadIdx.x), ext_ld(sh, threadIdx.x + s)));
        __syncthreads();
    }
    if (threadIdx.x == 0) ext_st(part, (size_t)blockIdx.y * gridDim.x + blockIdx.x, ext_ld(sh, 0));
}

// Block h folds the nb partials of instance h.
static __global__ void pd_dot_fin(const uint64_t* part, size_t nb, uint64_t* out) {
    __shared__ uint64_t sh[T * EXT_D];
    extf acc = ext_zero();
    for (size_t k = threadIdx.x; k < nb; k += blockDim.x) acc = ext_add(acc, ext_ld(part, (size_t)blockIdx.x * nb + k));
    ext_st(sh, threadIdx.x, acc);
    __syncthreads();
    for (unsigned s = T / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ext_st(sh, threadIdx.x, ext_add(ext_ld(sh, threadIdx.x), ext_ld(sh, threadIdx.x + s)));
        __syncthreads();
    }
    if (threadIdx.x == 0) ext_st(out, blockIdx.x, ext_ld(sh, 0));
}

}  // namespace

// ptrs: 2m device pointers (f_0..f_{m-1}, g_0..g_{m-1}) as u64 words;
// part: m * nb secret block partials (Class::Secret, scrubbed, never downloaded);
// out: m public final dot sums.
extern "C" int zkml_1to1_pdev_dot(const uint64_t* ptrs, size_t m, size_t n, size_t nb,
                                  uint64_t* part, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (ptrs == nullptr || part == nullptr || out == nullptr || m == 0 || n == 0 || nb == 0 || nb > 65535 || m > 65535) return -1;
    size_t per = (n + nb - 1) / nb;
    zkml_1to1_ak3_log_ext(K_PDEV_DOT_PART, ((uint64_t)m << 16) | (uint64_t)nb, T, 0);
    pd_dot_part<<<dim3((unsigned)nb, (unsigned)m), T, 0, s>>>(ptrs, m, n, per, part);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    zkml_1to1_ak3_log_ext(K_PDEV_DOT_FIN, (uint64_t)m, T, 0);
    pd_dot_fin<<<(unsigned)m, T, 0, s>>>(part, nb, out);
    return (int)cudaGetLastError();
}
