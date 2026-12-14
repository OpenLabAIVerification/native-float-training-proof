// K5 layout and encode: fill_padded on the device, then the pin
// batched NTT (zkml_goldilocks_ntt_batch_on, launch only, on a stream).
#include <cuda_runtime.h>
#include "k5.cuh"

extern "C" int zkml_goldilocks_ntt_batch_on(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n,
                                            cudaStream_t st);

static __global__ void k5_layout_k(const uint64_t* __restrict__ msg, const uint64_t* __restrict__ pad,
                                   uint64_t* __restrict__ out, size_t rows, size_t m_cols, size_t pad_cols,
                                   size_t n_enc) {
    size_t total = rows * n_enc;
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += step) {
        size_t r = t / n_enc, c = t % n_enc;
        uint64_t v = 0;
        if (c < m_cols) v = msg[r * m_cols + c];
        else if (c < m_cols + pad_cols) v = pad[r * pad_cols + (c - m_cols)];
        out[t] = v;
    }
}

// rows x n_enc row-major [msg | pad | 0]; pad may be null when pad_cols == 0.
extern "C" int zkml_1to1_k5_layout(const uint64_t* msg, const uint64_t* pad, uint64_t* out, size_t rows,
                                   size_t m_cols, size_t pad_cols, size_t n_enc, cudaStream_t s) {
    (void)cudaGetLastError();
    size_t total = rows * n_enc;
    if (total == 0) return 0;
    size_t blocks = (total + 255) / 256;
    if (blocks > 65536) blocks = 65536;
    k5_layout_k<<<(unsigned)blocks, 256, 0, s>>>(msg, pad, out, rows, m_cols, pad_cols, n_enc);
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k5_ntt(uint64_t* data, const uint64_t* tw, size_t rows, size_t n_enc, cudaStream_t s) {
    (void)cudaGetLastError();
    return zkml_goldilocks_ntt_batch_on(data, tw, rows, n_enc, s);
}
