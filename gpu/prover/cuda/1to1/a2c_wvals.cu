// A2C witness values (H24): one launch over S * n with a host-built slot plan.
// Plan row (5 x u64): kind, col_a, col_b, coef, add. Canonical Goldilocks.
//   kind 0: cols[a][i] + coef * cols[b][i] + add   (Fold: a + lambda q)
//   kind 1: cols[a][i] + add                       (Range)
//   kind 2: add                                    (Pad)
#include <cuda_runtime.h>
#include <stdint.h>
#include "../ext_field.cuh"

static __global__ void a2c_wvals_k(const uint64_t* const* cols, const uint64_t* plan, uint64_t n_slots, uint64_t n,
                            uint64_t* out) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = n_slots * n;
    for (; idx < total; idx += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t s = idx / n, i = idx - s * n;
        const uint64_t* r = plan + 5 * s;
        uint64_t v;
        if (r[0] == 0) {
            v = gl_add(gl_add(cols[r[1]][i], gl_mul(r[3], cols[r[2]][i])), r[4]);
        } else if (r[0] == 1) {
            v = gl_add(cols[r[1]][i], r[4]);
        } else {
            v = r[4];
        }
        out[idx] = v;
    }
}

// cols: device array of column pointers; plan: device, 5 * n_slots u64.
extern "C" int zkml_1to1_a2c_wvals(const uint64_t* const* cols, const uint64_t* plan, uint64_t n_slots, uint64_t n,
                                   uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    uint64_t total = n_slots * n;
    if (total == 0) return 0;
    uint64_t blocks = (total + 255) / 256;
    if (blocks > 65535ULL * 64ULL) blocks = 65535ULL * 64ULL;
    a2c_wvals_k<<<(unsigned)blocks, 256, 0, s>>>(cols, plan, n_slots, n, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

// k = 3 fold (lambda, mu in the extension). Plan row (3 + 2 EXT_D u64): kind, col_a,
// col_b, coef[EXT_D], add[EXT_D]; out: EXT_D u64 per value, same kinds as above.
static __global__ void a2c_wvals_ext_k(const uint64_t* const* cols, const uint64_t* plan, uint64_t n_slots,
                                       uint64_t n, uint64_t* out) {
    const uint64_t rs = 3 + 2 * EXT_D;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = n_slots * n;
    for (; idx < total; idx += (uint64_t)gridDim.x * blockDim.x) {
        uint64_t s = idx / n, i = idx - s * n;
        const uint64_t* r = plan + rs * s;
        extf add = ext_from_ptr(r + 3 + EXT_D);
        extf v;
        if (r[0] == 0) {
            v = ext_add(ext_add(ext_from_base(cols[r[1]][i]), ext_scale_base(ext_from_ptr(r + 3), cols[r[2]][i])), add);
        } else if (r[0] == 1) {
            v = ext_add(ext_from_base(cols[r[1]][i]), add);
        } else {
            v = add;
        }
        ext_st(out, idx, v);
    }
}

// As zkml_1to1_a2c_wvals with the extension plan; out holds EXT_D * n_slots * n u64.
extern "C" int zkml_1to1_a2c_wvals_ext(const uint64_t* const* cols, const uint64_t* plan, uint64_t n_slots,
                                       uint64_t n, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    uint64_t total = n_slots * n;
    if (total == 0) return 0;
    uint64_t blocks = (total + 255) / 256;
    if (blocks > 65535ULL * 64ULL) blocks = 65535ULL * 64ULL;
    a2c_wvals_ext_k<<<(unsigned)blocks, 256, 0, s>>>(cols, plan, n_slots, n, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

