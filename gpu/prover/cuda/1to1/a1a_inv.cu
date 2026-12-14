// A1A inverse table: inv[k] = k^(p-2) for k in 0..=2^hib, inv[0] = 0
// (the C_HINV rule). Built with k1::tabulate and k6::gl_inv.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "k1.cuh"

namespace {
struct InvAt {
    __device__ uint64_t operator()(size_t i) const { return k6::gl_inv((uint64_t)i, nullptr); }
};
}  // namespace

extern "C" int zkml_1to1_a1a_inv_table(uint64_t* out, uint32_t hib, cudaStream_t s) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    if (hib > 26) return -2;
    size_t n = ((size_t)1 << hib) + 1;
    int rc = k1::tabulate(s, out, n, InvAt{});
    if (rc != 0) return rc;
    return (int)cudaStreamSynchronize(s);
}
