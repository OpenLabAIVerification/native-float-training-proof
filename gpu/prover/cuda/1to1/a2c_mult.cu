// A2C multiplicities (H7): last-wins table index, position keys, then the K1
// histogram. Values are canonical extf (EXT_D limbs); keys are all limbs.
#include <cuda_runtime.h>
#include <stdint.h>
#include "k1.cuh"

#define A2C_EMPTY 0xFFFFFFFFu

static __device__ __forceinline__ uint64_t a2c_mix(extf v) {
    uint64_t h = v.c0 ^ (v.c1 * 0xC2B2AE3D27D4EB4FULL);
#if EXT_D == 3
    h ^= v.c2 * 0x165667B19E3779F9ULL;
#endif
    h ^= h >> 31;
    h *= 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 29);
}

static __device__ __forceinline__ bool a2c_eq(extf a, extf b) { return ext_eq(a, b); }

// Equal keys meet in one slot; atomicMax keeps the largest position.
static __global__ void a2c_index_k(const extf* table, uint32_t n_t, uint32_t* slots, uint64_t mask) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_t) return;
    extf k = table[j];
    uint64_t p = a2c_mix(k) & mask;
    for (;;) {
        uint32_t prev = atomicCAS(&slots[p], A2C_EMPTY, j);
        if (prev == A2C_EMPTY) return;
        if (a2c_eq(table[prev], k)) {
            atomicMax(&slots[p], j);
            return;
        }
        p = (p + 1) & mask;
    }
}

// keys[i] = the table position of w[i], or A2C_EMPTY when it is in none.
static __global__ void a2c_pos_k(const extf* w, uint64_t n_w, const extf* table, const uint32_t* slots, uint64_t mask,
                                 uint32_t* keys) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n_w; i += (uint64_t)gridDim.x * blockDim.x) {
        extf k = w[i];
        uint64_t p = a2c_mix(k) & mask;
        uint32_t out = A2C_EMPTY;
        for (;;) {
            uint32_t s = slots[p];
            if (s == A2C_EMPTY) break;
            if (a2c_eq(table[s], k)) {
                out = s;
                break;
            }
            p = (p + 1) & mask;
        }
        keys[i] = out;
    }
}

static unsigned a2c_grid(uint64_t n) {
    uint64_t b = (n + 255) / 256;
    return (unsigned)(b > 65535ULL * 64ULL ? 65535ULL * 64ULL : b);
}

// counts (n_t u64, zeroed by the caller) += hits. slots: cap u32, cap a power
// of two >= 2 n_t. keys: n_w u32. d_err: 1 int, zeroed by the caller.
// Returns 0, a cudaError_t, or -10 when a w value is in no table position.
extern "C" int zkml_1to1_a2c_mult(const uint64_t* w, uint64_t n_w, const uint64_t* table, uint32_t n_t,
                                  uint32_t* slots, uint64_t cap, uint32_t* keys, uint64_t* counts, int* d_err,
                                  cudaStream_t s) {
    (void)cudaGetLastError();
    if (n_t == 0 || cap < 2 || (cap & (cap - 1)) != 0 || cap < 2ULL * n_t) return -11;
    cudaError_t e = cudaMemsetAsync(slots, 0xFF, cap * sizeof(uint32_t), s);
    if (e != cudaSuccess) return (int)e;
    const extf* tw = (const extf*)w;
    const extf* tt = (const extf*)table;
    a2c_index_k<<<(n_t + 255) / 256, 256, 0, s>>>(tt, n_t, slots, cap - 1);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    if (n_w > 0) {
        a2c_pos_k<<<a2c_grid(n_w), 256, 0, s>>>(tw, n_w, tt, slots, cap - 1, keys);
        e = cudaGetLastError();
        if (e != cudaSuccess) return (int)e;
    }
    int rc = k1::histogram_u32(s, keys, (size_t)n_w, counts, (size_t)n_t, d_err);
    if (rc != 0) return rc;
    int h_err = 0;
    e = cudaMemcpyAsync(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return (int)e;
    e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return (int)e;
    return h_err ? -10 : 0;
}
