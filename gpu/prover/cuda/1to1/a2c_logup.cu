// A2C MLP gate logup (H37, phase 3): g = alpha - w, h = 1/g (K1 batch
// inverse, zero is an error), the h limbs zero-extended, and the ones column.
// Values are canonical extf (EXT_D limbs).
#include <cuda_runtime.h>
#include <stdint.h>
#include "k1.cuh"

struct A2cCSub {
    extf a;
    __device__ extf operator()(size_t, extf w) const { return ext_sub(a, w); }
};
struct A2cLimbExt {
    const extf* h;
    uint64_t n;
    int limb;
    __device__ uint64_t operator()(size_t i) const { return i < n ? ext_coord(h[i], limb) : 0; }
};
struct A2cOne {
    __device__ extf operator()(size_t) const { return ext_one(); }
};

static int a2c_logup_done(int rc, cudaStream_t s) {
    if (rc != 0) return rc;
    return (int)cudaStreamSynchronize(s);
}

// g[i] = alpha - w[i]; h[i] = 1 / g[i]. d_err: 1 int, zeroed by the caller.
// alpha: EXT_D limbs (a host pointer).
// Returns 0, a cudaError_t, or -12 on a zero g[i].
extern "C" int zkml_1to1_a2c_logup_gh(const extf* w, uint64_t n, const uint64_t* alpha, extf* g, extf* h,
                                      int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (alpha == nullptr) return -10;
    extf a = ext_from_ptr(alpha);
    int rc = k1::map(s, w, g, (size_t)n, A2cCSub{a});
    if (rc != 0) return rc;
    rc = a2c_logup_done(k1::batch_inverse_gl2(s, g, nullptr, h, (size_t)n, 0, d_err), s);
    if (rc != 0) return rc;
    int h_err = 0;
    cudaError_t e = cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return (int)e;
    return h_err ? -12 : 0;
}

// out[i] = limb of h[i] for i < n, else 0, for i < len (len >= n).
extern "C" int zkml_1to1_a2c_logup_limb(const extf* h, uint64_t n, uint64_t len, int limb, uint64_t* out,
                                        cudaStream_t s) {
    (void)cudaGetLastError();
    return a2c_logup_done(k1::tabulate(s, out, (size_t)len, A2cLimbExt{h, n, limb}), s);
}

extern "C" int zkml_1to1_a2c_logup_ones(extf* out, uint64_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    return a2c_logup_done(k1::tabulate(s, out, (size_t)n, A2cOne{}), s);
}
