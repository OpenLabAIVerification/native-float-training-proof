// K6 device entry points. Kernels are `static __global__` (the
// build does not use -rdc). Production: only the error clear a hook runs.
#include <cuda_runtime.h>
#include "k6.cuh"

extern "C" int zkml_1to1_k6_clear_error(void) {
    return (int)cudaGetLastError();
}

#ifdef ZKML_1TO1_TEST
namespace {
// Words in and out per element, by op (see zkml_1to1_k6_apply).
__host__ __device__ inline unsigned in_w(unsigned op) {
    const unsigned w[11] = {1, 2, 1, 2, 3, 2, 1, 2, 1, 4, 2};
    return op < 11 ? w[op] : 0;
}
__host__ __device__ inline unsigned out_w(unsigned op) {
    const unsigned w[11] = {1, 1, 1, 2, 2, 2, 1, 1, 2, 2, 1};
    return op < 11 ? w[op] : 0;
}
__device__ inline __int128 i128_at(const uint64_t* p) {
    return (__int128)(((unsigned __int128)p[1] << 64) | (unsigned __int128)p[0]);
}
__device__ inline void put_i128(uint64_t* p, __int128 v) {
    p[0] = (uint64_t)v;
    p[1] = (uint64_t)((unsigned __int128)v >> 64);
}

static __global__ void apply_k(unsigned op, const uint64_t* in, uint64_t* out, size_t n, int* err) {
    size_t step = (size_t)gridDim.x * blockDim.x;
    unsigned wi = in_w(op), wo = out_w(op);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint64_t* a = in + i * wi;
        uint64_t* o = out + i * wo;
        int e = 0;
        switch (op) {
            case 0: o[0] = k6::gl_neg(a[0]); break;
            case 1: o[0] = k6::gl_pow(a[0], a[1]); break;
            case 2: o[0] = k6::gl_inv(a[0], &e); break;
            case 3: { gl2 r = k6::gl2_neg(gl2{a[0], a[1]}); o[0] = r.c0; o[1] = r.c1; break; }
            case 4: { gl2 r = k6::gl2_pow(gl2{a[0], a[1]}, a[2]); o[0] = r.c0; o[1] = r.c1; break; }
            case 5: { gl2 r = k6::gl2_inv(gl2{a[0], a[1]}, &e); o[0] = r.c0; o[1] = r.c1; break; }
            case 6: o[0] = k6::gl_from_i64((int64_t)a[0]); break;
            case 7: o[0] = k6::gl_from_i128(i128_at(a)); break;
            case 8: put_i128(o, k6::gl_centred_i128(a[0])); break;
            case 9: {
                __int128 d = i128_at(a + 2);
                if (d <= 0) { e = 1; put_i128(o, 0); break; }
                put_i128(o, k6::i128_round_div(i128_at(a), d));
                break;
            }
            case 10: o[0] = k6::embed_i128(i128_at(a)); break;
            default: e = 2; break;
        }
        err[i] = e;
    }
}

// A launch with too many threads: a non-sticky cudaErrorInvalidConfiguration.
static __global__ void fault_k() {}
}  // namespace

// Test entry: out = op(in) per element; err[i] is the device err flag.
// ops: 0 neg, 1 pow(a, e), 2 inv, 3 gl2_neg, 4 gl2_pow, 5 gl2_inv, 6 from_i64,
// 7 from_i128, 8 centred_i128, 9 round_div(n, d), 10 embed_i128.
extern "C" int zkml_1to1_k6_apply(unsigned op, const uint64_t* in, uint64_t* out, size_t n, int* err,
                                  cudaStream_t s) {
    (void)cudaGetLastError();
    if (in_w(op) == 0) return -1;
    if (n == 0) return 0;
    size_t blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    apply_k<<<(unsigned)blocks, 256, 0, s>>>(op, in, out, n, err);
    return (int)cudaGetLastError();
}

// Leaves a pending CUDA error (fallback tests) and returns its code.
extern "C" int zkml_1to1_k6_test_fault(void) {
    (void)cudaGetLastError();
    fault_k<<<1, 4096>>>();
    return (int)cudaPeekAtLastError();
}
#endif  // ZKML_1TO1_TEST
