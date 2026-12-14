// A8 test-only entries: forced faults for `a8_gk_fallback`.
#ifdef ZKML_1TO1_TEST
#include <cstdint>
#include <cuda_runtime.h>

static __global__ void a8_test_flag_kernel(unsigned* err) { atomicOr(err, 1u); }

static __global__ void a8_test_nop_kernel() {}

// Sets a twin's device error flag, as a kernel refusal would.
extern "C" int zkml_1to1_a8_test_force_flag(unsigned* err) {
    (void)cudaGetLastError();
    a8_test_flag_kernel<<<1, 1>>>(err);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaDeviceSynchronize();
}

// Leaves a pending (non-sticky) launch error: 4096 threads per block.
extern "C" int zkml_1to1_a8_test_bad_launch(void) {
    a8_test_nop_kernel<<<1, 4096>>>();
    return (int)cudaPeekAtLastError();
}
#endif
