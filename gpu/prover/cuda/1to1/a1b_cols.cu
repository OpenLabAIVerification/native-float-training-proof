// A1B fused messages: the device copy of a message built from
// mirror views of its columns (device-to-device copies and a zero tail).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" int zkml_1to1_a1b_d2d(uint64_t* dst, const uint64_t* src, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    if (!dst || !src) return -11;
    return (int)cudaMemcpyAsync(dst, src, n * sizeof(uint64_t), cudaMemcpyDeviceToDevice, s);
}

extern "C" int zkml_1to1_a1b_zero(uint64_t* dst, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    return (int)cudaMemsetAsync(dst, 0, n * sizeof(uint64_t), s);
}
