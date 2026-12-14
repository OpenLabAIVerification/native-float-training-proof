// A1C fused element message: the columns slot-major,
// column c at out[c * n ..], zero from n_cols * n to total.
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" int zkml_1to1_a1c_fused_msg(const uint64_t* const* cols, size_t n, size_t n_cols, size_t total,
                                       uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (cols == nullptr || out == nullptr || n == 0 || n_cols > total / n) return -1;
    for (size_t c = 0; c < n_cols; ++c) {
        if (cols[c] == nullptr) return -1;
        cudaError_t e = cudaMemcpyAsync(out + c * n, cols[c], n * sizeof(uint64_t), cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return (int)e;
    }
    size_t used = n_cols * n;
    if (total > used) {
        cudaError_t e = cudaMemsetAsync(out + used, 0, (total - used) * sizeof(uint64_t), s);
        if (e != cudaSuccess) return (int)e;
    }
    return (int)cudaStreamSynchronize(s);
}

#ifdef ZKML_1TO1_TEST
static __global__ void a1c_noop_k() {}

// Leaves a pending (non-sticky) launch error, for the fallback test.
extern "C" int zkml_1to1_a1c_test_plant_error(void) {
    (void)cudaGetLastError();
    a1c_noop_k<<<0, 1>>>();
    return (int)cudaPeekAtLastError();
}
#endif  // ZKML_1TO1_TEST
