// K1 test-only entries, inside ZKML_1TO1_TEST: template
// instantiations, the no-scratch forms, device-built keys and a fault.
#ifdef ZKML_1TO1_TEST
#include <cuda_runtime.h>
#include "k1.cuh"

namespace {
struct NegF { __device__ uint64_t operator()(size_t, uint64_t a) const { return k6::gl_neg(a); } };
struct MulF { __device__ extf operator()(size_t, extf a, extf b) const { return ext_mul(a, b); } };
struct IdxF { __device__ uint64_t operator()(size_t i) const { return (uint64_t)i; } };
struct WideAdd { __device__ unsigned __int128 operator()(unsigned __int128 a, unsigned __int128 b) const { return a + b; } };
// mode 0: key = c; mode 1: key = i mod m; mode 2: key = (i * 2654435761) mod m.
struct KeyF {
    unsigned mode; uint32_t c; uint64_t m;
    __device__ uint32_t operator()(size_t i) const {
        if (mode == 0) return c;
        if (mode == 1) return (uint32_t)(i % m);
        return (uint32_t)(((unsigned __int128)i * 2654435761ULL) % m);
    }
};
static __global__ void fault_k() {}
}  // namespace

extern "C" int zkml_1to1_k1_test_instantiate(uint64_t* a, extf* e, uint64_t* off, uint32_t* idx, uint8_t* mask,
                                             int* d_err, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    int rc = 0;
    if ((rc = k1::map(s, a, a, n, NegF{}))) return rc;
    if ((rc = k1::zip(s, e, e, e, n, MulF{}))) return rc;
    if ((rc = k1::tabulate(s, a, n, IdxF{}))) return rc;
    if ((rc = k1::scan(s, a, a, n, (uint64_t)0, true, k1::GlAdd{}))) return rc;
    if ((rc = k1::scan(s, e, e, n, ext_one(), false, k1::ExtMul{}))) return rc;
    if ((rc = k1::seg_reduce(s, a, off, 1, a, (uint64_t)0, k1::GlAdd{}))) return rc;
    if ((rc = k1::reduce(s, e, n, e, ext_zero(), k1::ExtAdd{}))) return rc;
    if ((rc = k1::gather(s, a, idx, a, n))) return rc;
    if ((rc = k1::scatter(s, e, idx, e, n))) return rc;
    if ((rc = k1::batch_inverse_gl(s, a, mask, a, n, 1, d_err))) return rc;
    if ((rc = k1::batch_inverse_gl2(s, e, nullptr, e, n, 0, d_err))) return rc;
    if ((rc = k1::histogram_u32(s, idx, n, a, n, d_err))) return rc;
    return k1::seg_reduce_wide<uint64_t, unsigned __int128>(s, a, off, 1, a, d_err, WideAdd{});
}

// The no-scratch forms on u64 sums: which 0 = exclusive scan, 1 =
// inclusive scan, 2 = reduce into out[0], 3 = seg_reduce (GlAdd) with off.
extern "C" int zkml_1to1_k1_test_frozen(unsigned which, const uint64_t* x, uint64_t* out, size_t n,
                                        const uint64_t* off, size_t n_seg, cudaStream_t s) {
    (void)cudaGetLastError();
    switch (which) {
        case 0: return k1::scan(s, x, out, n, (uint64_t)0, true, k1::U64Add{});
        case 1: return k1::scan(s, x, out, n, (uint64_t)0, false, k1::U64Add{});
        case 2: return k1::reduce(s, x, n, out, (uint64_t)0, k1::U64Add{});
        case 3: return k1::seg_reduce(s, x, off, n_seg, out, (uint64_t)0, k1::GlAdd{});
        default: return -1;
    }
}

// Keys built on the device (no upload) for the count-limit cases.
extern "C" int zkml_1to1_k1_test_keys(uint32_t* out, size_t n, unsigned mode, uint32_t c, uint64_t m,
                                      cudaStream_t s) {
    (void)cudaGetLastError();
    if (mode > 0 && m == 0) return -1;
    return k1::tabulate(s, out, n, KeyF{mode, c, m});
}

// Leaves a pending (non-sticky) CUDA error and returns its code.
extern "C" int zkml_1to1_k1_test_fault(void) {
    (void)cudaGetLastError();
    fault_k<<<1, 4096>>>();
    return (int)cudaPeekAtLastError();
}
#endif  // ZKML_1TO1_TEST
