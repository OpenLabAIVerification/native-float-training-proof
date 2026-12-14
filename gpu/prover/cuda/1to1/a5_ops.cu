// A5 device entry points: the error clear a hook runs and a D2H of a read-only
// view. Kernels: a5_w, a5_collapse.
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" int zkml_1to1_a5_clear_error(void) {
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_a5_d2h(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}
