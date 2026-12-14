// Module A helpers: enqueue-only copies for the (b) ops (existing entry, result
// copied into an arena region). No allocation, no sync.
#include <cstddef>
#include <cuda_runtime.h>

extern "C" int zkml_1to1_fwdm_attn_d2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
    (void)cudaGetLastError();
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st);
}
