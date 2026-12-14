// A1A device entry points: the error clear a hook runs, the free-memory
// query of the publish budget, and the test-only entries. Kernels are
// `static __global__` (the build does not use -rdc).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" int zkml_1to1_a1a_clear_error(void) {
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_a1a_mem_free(size_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    size_t free_b = 0, total_b = 0;
    cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    *out = e == cudaSuccess ? free_b : 0;
    return (int)e;
}

#ifdef ZKML_1TO1_TEST
// Leaves a non-sticky cudaErrorInvalidValue pending (fallback test).
extern "C" int zkml_1to1_a1a_plant_error(void) {
    (void)cudaGetLastError();
    return (int)cudaMemset(NULL, 0, 1);
}

// Raw device bytes, so a device test sees a non-canonical value.
extern "C" int zkml_1to1_a1a_test_d2h(uint64_t* dst, const uint64_t* src, size_t n) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    return (int)cudaMemcpy(dst, src, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
}
#endif
