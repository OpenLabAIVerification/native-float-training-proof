// A7 H15: the causal-mask MLE of zkml_reduction's causal_mask_mle,
// one thread, extf ops of ext_field.cuh. `mag` = 2^26 comes from the host.
#include <cuda_runtime.h>
#include <stddef.h>
#include "../ext_field.cuh"

#ifdef ZKML_1TO1_TEST
static int s_force = 0;
extern "C" void zkml_1to1_a7_force_fail(int step) { s_force = step; }
extern "C" int zkml_1to1_a7_forced(int step) { return s_force == step; }
#define A7_FORCED(step) (s_force == (step))
#else
#define A7_FORCED(step) 0
#endif

static __global__ void a7_causal_k(const extf* pt, size_t ns, uint64_t mag, extf* out) {
    const extf one = ext_one();
    extf prefix = one, acc = ext_zero();
    for (size_t k = ns; k-- > 0;) {
        extf y = pt[k], x = pt[ns + k];  // j-bit, i-bit
        extf omx = ext_sub(one, x), omy = ext_sub(one, y);
        acc = ext_add(acc, ext_mul(ext_mul(prefix, omx), y));
        prefix = ext_mul(prefix, ext_add(ext_mul(x, y), ext_mul(omx, omy)));
    }
    out[0] = ext_sub(ext_zero(), ext_scale_base(acc, mag));
}

extern "C" int zkml_1to1_a7_causal(const uint64_t* pt, size_t ns, uint64_t mag, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (out == NULL || (ns > 0 && pt == NULL)) return -1;
    if (A7_FORCED(1)) return -2;
    a7_causal_k<<<1, 1, 0, s>>>((const extf*)pt, ns, mag, (extf*)out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}
