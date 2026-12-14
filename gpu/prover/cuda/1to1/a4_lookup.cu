// A4 lookup-witness twin: out[s*n + i] = col_s[i] + mu*tag_s, a
// pad slot has no column. == committed_requant::lookup_witness (H26).
#include <cuda_runtime.h>
#include <cstdint>
#include "../ext_field.cuh"

// Must match `LookParamsC` in src/gpu1to1/a4.rs (repr(C)).
struct A4LookParams {
    uint64_t n;
    uint64_t mu[EXT_D];
    uint32_t n_slots;
    uint32_t block;
    int32_t col[32];    // -1: a pad slot
    uint64_t tag[32];
};

static __global__ void a4_lookup_k(A4LookParams pp, const uint64_t* const* cols, extf* out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pp.n * pp.n_slots) return;
    size_t s = t / pp.n, i = t % pp.n;
    extf mt = ext_scale_base(ext_from_ptr(pp.mu), pp.tag[s]);
    int c = pp.col[s];
    out[t] = c < 0 ? mt : ext_add(ext_from_base(cols[c][i]), mt);
}

extern "C" int zkml_1to1_a4_lookup(const A4LookParams* pp, const uint64_t* const* cols, uint64_t* out,
                                   cudaStream_t s) {
    (void)cudaGetLastError();
    uint64_t total = pp->n * pp->n_slots;
    if (total == 0) return 0;
    uint32_t b = pp->block;
    uint64_t g = (total + (b ? b : 1) - 1) / (b ? b : 1);
    a4_lookup_k<<<(unsigned)g, b, 0, s>>>(*pp, cols, (extf*)out);
    return (int)cudaGetLastError();
}
