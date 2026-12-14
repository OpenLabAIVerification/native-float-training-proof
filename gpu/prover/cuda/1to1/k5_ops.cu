// K5 device entry points: the error clear a hook runs,
// raw copies and the resident-message clone.
#include <cuda_runtime.h>
#include "k5.cuh"

extern "C" int zkml_1to1_k5_clear_error(void) {
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k5_sync(cudaStream_t s) {
    (void)cudaGetLastError();
    return (int)cudaStreamSynchronize(s);
}

// Raw device-to-host copy (no element conversion).
extern "C" int zkml_1to1_k5_d2h(void* dst, const void* src, size_t bytes) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

// Raw device-to-device copy.
extern "C" int zkml_1to1_k5_d2d(void* dst, const void* src, size_t bytes) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
}

// A new plain cudaMalloc copy of n u64 (freed with cudaFree, as GpuMatrix does).
extern "C" int zkml_1to1_k5_clone(const uint64_t* src, size_t n, uint64_t** out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = NULL;
    if (n == 0) return -1;
    uint64_t* d = NULL;
    int e = (int)cudaMalloc(&d, n * sizeof(uint64_t));
    if (e) { (void)cudaGetLastError(); return e; }
    e = (int)cudaMemcpy(d, src, n * sizeof(uint64_t), cudaMemcpyDeviceToDevice);
    if (e) { cudaFree(d); (void)cudaGetLastError(); return e; }
    *out = d;
    return 0;
}
