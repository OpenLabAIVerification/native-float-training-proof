// A1B device entry points: the CUDA error clear a hook runs before it returns
// None. Kernels are `static __global__` (the build does not use -rdc).
#include <cuda_runtime.h>

extern "C" int zkml_1to1_a1b_clear_error(void) {
    return (int)cudaGetLastError();
}
