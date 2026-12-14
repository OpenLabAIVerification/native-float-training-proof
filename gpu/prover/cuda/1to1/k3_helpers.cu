// K3 helpers: eq, fold, fold_base.
// Twins of zkml-reduction eq_weights (little-endian), fold_ext and
// fold_base_by_ext. One thread per output element, on stream s.
#include <cuda_runtime.h>
#include "k3.cuh"

using namespace k3::eng;

namespace {

// out[i] = prod_j (bit j of i ? z_j : 1 - z_j), the product from j = 0 up.
static __global__ void eq_k(const uint64_t* pt, size_t n_vars, uint64_t* out, size_t len) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const extf one = ext_one();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride) {
        extf v = one;
        for (size_t j = 0; j < n_vars; ++j) {
            extf z = ld2(pt, j);
            v = ext_mul(v, ((i >> j) & 1) ? z : ext_sub(one, z));
        }
        st2(out, i, v);
    }
}

template <bool BASE>
static __global__ void fold_k(const uint64_t* x, uint64_t* out, size_t half, extf r) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride) {
        extf a = ld<BASE>(x, 2 * k), b = ld<BASE>(x, 2 * k + 1);
        st2(out, k, ext_add(a, ext_mul(r, ext_sub(b, a))));
    }
}

template <bool BASE>
static __global__ void first_k(const uint64_t* x, uint64_t* out) {
    st2(out, 0, ld<BASE>(x, 0));
}

// collapse_rows: out[c] = sum_r eq[r] M[r][c]; else out[r] = sum_c eq[c] M[r][c].
// Sums of canonical products (gl_mul output) commute, so the split order of
// these kernels gives the bytes of the serial loop.
constexpr int RC_TX = 16;  // columns per block (128 B per row segment)
constexpr int RC_TY = 64;  // row slices per block

// collapse_rows: a block = RC_TX columns x RC_TY row slices; no scratch.
static __global__ void __launch_bounds__(RC_TX * RC_TY)
restrict_cols_k(const uint64_t* __restrict__ m, const uint64_t* __restrict__ eq, size_t rows, size_t cols,
                uint64_t* __restrict__ out) {
    __shared__ extf sh[RC_TY][RC_TX];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const size_t col = (size_t)blockIdx.x * RC_TX + tx;
    extf acc = ext_zero();
    if (col < cols) {
#pragma unroll 4
        for (size_t r = ty; r < rows; r += RC_TY) acc = ext_add(acc, ext_scale_base(ld2(eq, r), m[r * cols + col]));
    }
    sh[ty][tx] = acc;
    __syncthreads();
    for (unsigned s = RC_TY / 2; s > 0; s >>= 1) {
        if (ty < s) sh[ty][tx] = ext_add(sh[ty][tx], sh[ty + s][tx]);
        __syncthreads();
    }
    if (ty == 0 && col < cols) st2(out, col, sh[0][tx]);
}

// not collapse_rows, cols < 512: 1 warp per output row, 8 rows per block.
static __global__ void restrict_rows_warp_k(const uint64_t* __restrict__ m, const uint64_t* __restrict__ eq,
                                            size_t rows, size_t cols, uint64_t* __restrict__ out) {
    const size_t row = (size_t)blockIdx.x * (T / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;  // whole warp leaves together
    const unsigned lane = threadIdx.x & 31;
    extf acc = ext_zero();
#pragma unroll 4
    for (size_t c = lane; c < cols; c += 32) acc = ext_add(acc, ext_scale_base(ld2(eq, c), m[row * cols + c]));
    acc = warp_sum(acc);
    if (lane == 0) st2(out, row, acc);
}

// not collapse_rows, cols >= 512: 1 block per output row.
static __global__ void restrict_rows_block_k(const uint64_t* __restrict__ m, const uint64_t* __restrict__ eq,
                                             size_t rows, size_t cols, uint64_t* __restrict__ out) {
    const size_t row = blockIdx.x;
    extf acc[1] = {ext_zero()};
#pragma unroll 4
    for (size_t c = threadIdx.x; c < cols; c += T) acc[0] = ext_add(acc[0], ext_scale_base(ld2(eq, c), m[row * cols + c]));
    block_sum<1>(acc);
    if (threadIdx.x == 0) st2(out, row, acc[0]);
}

// out[i] = sum_t coef[t] buf_t[i]; bufs and coefs are device arrays of m terms.
static __global__ void rlc_k(const uint64_t* const* bufs, const uint64_t* coefs, size_t m, size_t n, uint64_t* out) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        extf acc = ext_zero();
        for (size_t t = 0; t < m; ++t) acc = ext_add(acc, ext_mul(ld2(coefs, t), ld2(bufs[t], i)));
        st2(out, i, acc);
    }
}

}  // namespace

extern "C" int zkml_1to1_k3_restrict(const uint64_t* m, const uint64_t* eq, size_t rows, size_t cols,
                                     int collapse_rows, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    size_t n_out = collapse_rows ? cols : rows;
    if (n_out == 0) return 0;
    if (m == nullptr || eq == nullptr || out == nullptr) return -1;
    if (n_out > 0x7fffffffULL) return -1;
    if (collapse_rows) {
        restrict_cols_k<<<(unsigned)((cols + RC_TX - 1) / RC_TX), dim3(RC_TX, RC_TY), 0, s>>>(m, eq, rows, cols, out);
    } else if (cols >= 512) {
        restrict_rows_block_k<<<(unsigned)rows, T, 0, s>>>(m, eq, rows, cols, out);
    } else {
        restrict_rows_warp_k<<<(unsigned)((rows + T / 32 - 1) / (T / 32)), T, 0, s>>>(m, eq, rows, cols, out);
    }
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k3_rlc(const uint64_t* const* d_bufs, const uint64_t* d_coefs, size_t m, size_t n,
                                uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    if (d_bufs == nullptr || d_coefs == nullptr || out == nullptr || m == 0) return -1;
    rlc_k<<<grid_for(n), T, 0, s>>>(d_bufs, d_coefs, m, n, out);
    return (int)cudaGetLastError();
}

// pt: n_vars ext limbs on the device; out: 2^n_vars ext elements.
extern "C" int zkml_1to1_k3_eq(const uint64_t* pt, size_t n_vars, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (out == nullptr || (n_vars > 0 && pt == nullptr) || n_vars >= 48) return -1;
    size_t len = (size_t)1 << n_vars;
    eq_k<<<grid_for(len), T, 0, s>>>(pt, n_vars, out, len);
    return (int)cudaGetLastError();
}

// out[k] = x[2k] + r (x[2k+1] - x[2k]) for k < len / 2; base: x holds B values.
extern "C" int zkml_1to1_k3_fold(const uint64_t* x, size_t len, int base, const uint64_t* rp, uint64_t* out,
                                 cudaStream_t s) {
    (void)cudaGetLastError();
    size_t half = len / 2;
    if (half == 0) return 0;
    if (x == nullptr || out == nullptr || rp == nullptr) return -1;
    extf r = ext_from_ptr(rp);
    if (base) fold_k<true><<<grid_for(half), T, 0, s>>>(x, out, half, r);
    else fold_k<false><<<grid_for(half), T, 0, s>>>(x, out, half, r);
    return (int)cudaGetLastError();
}

// out = x[0] as an E (a B is lifted); the MLE at an empty point.
extern "C" int zkml_1to1_k3_first(const uint64_t* x, int base, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (x == nullptr || out == nullptr) return -1;
    if (base) first_k<true><<<1, 1, 0, s>>>(x, out);
    else first_k<false><<<1, 1, 0, s>>>(x, out);
    return (int)cudaGetLastError();
}
