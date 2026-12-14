// K5 host-arm open.v (H11b): the pin row combine zkml_gl2_restrict
// (collapse_rows = 1) on device pointers, then a sync. Legacy stream only.
// eq: rows elements, out: cols elements, each EXT_D limbs (ext_field.cuh).
#include <cuda_runtime.h>
#include "k5.cuh"

extern "C" int zkml_gl2_restrict(const uint64_t* d_M, const uint64_t* d_eq, uint64_t* d_out, size_t rows,
                                 size_t cols, int collapse_rows);

extern "C" int zkml_1to1_k5_rowcombine(const uint64_t* msg, const uint64_t* eq, uint64_t* out, size_t rows,
                                       size_t cols, cudaStream_t s) {
    (void)cudaGetLastError();
    int rc = zkml_gl2_restrict(msg, eq, out, rows, cols, 1);
    if (rc) return rc;
    return (int)cudaStreamSynchronize(s);
}
