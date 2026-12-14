// K4 device entry points: the error clear a hook runs.
// Kernels are `static __global__` (the build does not use -rdc).
#include <cuda_runtime.h>

extern "C" int zkml_1to1_k4_clear_error(void) {
    return (int)cudaGetLastError();
}

#ifdef ZKML_1TO1_TEST
static __global__ void k4_test_noop(void) {}

// Device test fault injection: an invalid launch leaves a pending CUDA error.
extern "C" int zkml_1to1_k4_test_poison(void) {
    k4_test_noop<<<1, 4096>>>();
    return 0;
}
#endif
