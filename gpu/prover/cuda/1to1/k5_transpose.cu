// K5 transpose: row-major rows x cols -> column-major, tiled 32x32 in
// shared memory. mont = 1 writes the Montgomery limb x * (2^32 - 1) mod p.
#include <cuda_runtime.h>
#include "k5.cuh"

#define K5_TT 32
#define K5_TY 8

static __global__ void k5_transpose_k(const uint64_t* __restrict__ in, uint64_t* __restrict__ out, size_t rows,
                                      size_t cols, int mont) {
    __shared__ uint64_t tile[K5_TT][K5_TT + 1];
    size_t c0 = (size_t)blockIdx.x * K5_TT;
    for (size_t r0 = (size_t)blockIdx.y * K5_TT; r0 < rows; r0 += (size_t)gridDim.y * K5_TT) {
        for (int k = threadIdx.y; k < K5_TT; k += K5_TY) {
            size_t r = r0 + k, c = c0 + threadIdx.x;
            if (r < rows && c < cols) tile[k][threadIdx.x] = in[r * cols + c];
        }
        __syncthreads();
        for (int k = threadIdx.y; k < K5_TT; k += K5_TY) {
            size_t c = c0 + k, r = r0 + threadIdx.x;
            if (r < rows && c < cols) {
                uint64_t v = tile[threadIdx.x][k];
                out[c * rows + r] = mont ? gl_mul(v, GL_EPS) : v;
            }
        }
        __syncthreads();
    }
}

extern "C" int zkml_1to1_k5_transpose(const uint64_t* in, uint64_t* out, size_t rows, size_t cols, int mont,
                                      cudaStream_t s) {
    (void)cudaGetLastError();
    if (rows == 0 || cols == 0) return 0;
    size_t gx = (cols + K5_TT - 1) / K5_TT, gy = (rows + K5_TT - 1) / K5_TT;
    if (gx > 0x7fffffff) return (int)cudaErrorInvalidValue;
    if (gy > 65535) gy = 65535;
    dim3 grid((unsigned)gx, (unsigned)gy), block(K5_TT, K5_TY);
    k5_transpose_k<<<grid, block, 0, s>>>(in, out, rows, cols, mont);
    return (int)cudaGetLastError();
}
