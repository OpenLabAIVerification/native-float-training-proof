// K5 test-only instantiations of the k5.cuh templates, inside
// ZKML_1TO1_TEST, so the gk_test build compiles every template body.
#ifdef ZKML_1TO1_TEST
#include <cuda_runtime.h>
#include "k5.cuh"

extern "C" int zkml_1to1_k5_test_instantiate(const uint64_t* enc, const extf* ext, size_t m_rows, size_t n_enc,
                                             uint8_t* flat, cudaStream_t s) {
    (void)cudaGetLastError();
    int rc = 0;
    if ((rc = k5::leaves_cols<k5::KeccakH>(s, enc, m_rows, n_enc, flat))) return rc;
    if ((rc = k5::leaves_ext<k5::KeccakH>(s, ext, n_enc, flat))) return rc;
    return k5::levels<k5::KeccakH>(s, flat, n_enc);
}
static __global__ void k5_test_noop_k() {}

// k5_gk_fallback: a zero-block launch leaves a pending (non-sticky) error.
extern "C" int zkml_1to1_k5_test_fault(void) {
    (void)cudaGetLastError();
    k5_test_noop_k<<<0, 1>>>();
    return (int)cudaPeekAtLastError();
}
#endif  // ZKML_1TO1_TEST
