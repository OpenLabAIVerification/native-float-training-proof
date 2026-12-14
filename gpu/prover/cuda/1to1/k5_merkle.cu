// K5 leaves, levels and paths: entries over the k5.cuh templates.
// Launch only on stream s; the caller syncs. Return 0 or a cudaError_t.
#include <cuda_runtime.h>
#include "k5.cuh"

extern "C" int zkml_1to1_k5_leaves_cols(const uint64_t* enc, size_t m_rows, size_t n_enc, size_t b,
                                        size_t poly_stride, size_t out_stride, uint8_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    return k5::leaves_cols_b<k5::KeccakH>(s, enc, m_rows, n_enc, b, poly_stride, out_stride, out);
}

extern "C" int zkml_1to1_k5_leaves_ext(const uint64_t* enc, size_t n, uint8_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    return k5::leaves_ext<k5::KeccakH>(s, (const extf*)enc, n, out);
}

extern "C" int zkml_1to1_k5_levels(uint8_t* flat, size_t n_leaves, size_t b, cudaStream_t s) {
    (void)cudaGetLastError();
    return k5::levels_b<k5::KeccakH>(s, flat, n_leaves, b);
}

extern "C" int zkml_1to1_k5_paths(const uint8_t* flat, size_t n_leaves, const uint64_t* idx, size_t n_idx,
                                  uint8_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    return k5::paths(s, flat, n_leaves, idx, n_idx, out);
}
