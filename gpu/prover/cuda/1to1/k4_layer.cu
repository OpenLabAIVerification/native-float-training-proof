// K4 layer sum-check and eq suffixes. Arithmetic as
// cuda/gl2_ftree_layer.cu (ft_round, ft_fold), with size_t indices and an
// error code on every path. Buffers hold EXT_D-limb elements.
#include <cuda_runtime.h>
#include "k3.cuh"
#include "k4_leaf.cuh"

#define K4_THREADS 256
#define K4_CAP_BLOCKS 1024

// suf[s][m] = (m odd ? z : 1 - z) * suf[s-1][m >> 1], m < len.
static __global__ void k4_eq_step(const uint64_t* __restrict__ prev, uint64_t* __restrict__ cur, size_t len,
                                  extf z) {
    extf om = ext_sub(ext_one(), z);
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x; m < len; m += stride) {
        size_t h = m >> 1;
        extf v = ext_mul((m & 1) ? z : om, ext_ld(prev, h));
        ext_st(cur, m, v);
    }
}

// z: EXT_D host limbs.
extern "C" int zkml_1to1_k4_eq_step(const uint64_t* prev, uint64_t* cur, size_t len, const uint64_t* z,
                                    cudaStream_t s) {
    (void)cudaGetLastError();
    if (prev == nullptr || cur == nullptr || len == 0 || z == nullptr) return -10;
    k4_eq_step<<<k4::grid_for(len), K4_THREADS, 0, s>>>(prev, cur, len, ext_from_ptr(z));
    return (int)cudaGetLastError();
}

#define K4_EQ_MAXZ 40

struct K4Z {
    uint64_t v[EXT_D * K4_EQ_MAXZ];
};

// suf[k-1][m] = prod_j (bit j of m ? z[1+j] : 1 - z[1+j]), m < 2^(k-1).
static __global__ void k4_eq_top(K4Z z, unsigned k, uint64_t* __restrict__ out, size_t len) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t m = (size_t)blockIdx.x * blockDim.x + threadIdx.x; m < len; m += stride) {
        extf v = ext_one();
        for (unsigned j = 0; j + 1 < k; ++j) {
            extf zj = ext_from_ptr(z.v + EXT_D * (1 + j));
            v = ext_mul(v, ((m >> j) & 1) ? zj : ext_sub(ext_one(), zj));
        }
        ext_st(out, m, v);
    }
}

// z: k elements of EXT_D limbs on the host; out: 2^(k-1) elements on the
// device, k >= 1.
extern "C" int zkml_1to1_k4_eq_top(const uint64_t* z, unsigned k, uint64_t* out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (z == nullptr || out == nullptr || k == 0 || k > K4_EQ_MAXZ) return -10;
    K4Z zz;
    for (unsigned i = 0; i < EXT_D * k; ++i) zz.v[i] = z[i];
    size_t len = (size_t)1 << (k - 1);
    k4_eq_top<<<k4::grid_for(len), K4_THREADS, 0, s>>>(zz, k, out, len);
    return (int)cudaGetLastError();
}

static __device__ __forceinline__ extf ld(const uint64_t* v, size_t i) { return ext_ld(v, i); }
static __device__ __forceinline__ extf ext2(extf v0, extf v1) { return ext_add(v1, ext_sub(v1, v0)); }

// H(X) = sum_j t[j] * G(X, j) at X = 0, 1, 2; one partial (3 E) per block.
static __global__ void k4_round(const uint64_t* __restrict__ t, const uint64_t* __restrict__ c0,
                                const uint64_t* __restrict__ b0, const uint64_t* __restrict__ a1,
                                const uint64_t* __restrict__ b1, uint64_t* __restrict__ partials, size_t half,
                                int ones, extf lam) {
    __shared__ extf sh[3][K4_THREADS];
    unsigned tid = threadIdx.x;
    extf s0 = ext_zero(), s1 = ext_zero(), s2 = ext_zero();
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t j = (size_t)blockIdx.x * blockDim.x + tid; j < half; j += stride) {
        extf w = ld(t, j);
        extf y00 = ld(b0, 2 * j), y01 = ld(b0, 2 * j + 1), y02 = ext2(y00, y01);
        extf y10 = ld(b1, 2 * j), y11 = ld(b1, 2 * j + 1), y12 = ext2(y10, y11);
        extf g0, g1, g2;
        if (ones) {
            g0 = ext_add(ext_add(y00, y10), ext_mul(lam, ext_mul(y00, y10)));
            g1 = ext_add(ext_add(y01, y11), ext_mul(lam, ext_mul(y01, y11)));
            g2 = ext_add(ext_add(y02, y12), ext_mul(lam, ext_mul(y02, y12)));
        } else {
            extf x00 = ld(c0, 2 * j), x01 = ld(c0, 2 * j + 1), x02 = ext2(x00, x01);
            extf x10 = ld(a1, 2 * j), x11 = ld(a1, 2 * j + 1), x12 = ext2(x10, x11);
            g0 = ext_add(ext_mul(x00, y10), ext_mul(x10, y00));
            g1 = ext_add(ext_mul(x01, y11), ext_mul(x11, y01));
            g2 = ext_add(ext_mul(x02, y12), ext_mul(x12, y02));
        }
        s0 = ext_add(s0, ext_mul(w, g0));
        s1 = ext_add(s1, ext_mul(w, g1));
        s2 = ext_add(s2, ext_mul(w, g2));
    }
    sh[0][tid] = s0;
    sh[1][tid] = s1;
    sh[2][tid] = s2;
    __syncthreads();
    for (unsigned st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) {
            for (int i = 0; i < 3; ++i) sh[i][tid] = ext_add(sh[i][tid], sh[i][tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int i = 0; i < 3; ++i) ext_st(partials, 3 * (size_t)blockIdx.x + i, sh[i][0]);
    }
}

static __global__ void k4_reduce(const uint64_t* __restrict__ partials, unsigned nblocks, uint64_t* mb,
                                 uint64_t seq) {
    __shared__ extf sh[3][K4_THREADS];
    unsigned tid = threadIdx.x;
    extf a[3] = {ext_zero(), ext_zero(), ext_zero()};
    for (unsigned b = tid; b < nblocks; b += blockDim.x) {
        for (int i = 0; i < 3; ++i) a[i] = ext_add(a[i], ld(partials, 3 * (size_t)b + i));
    }
    for (int i = 0; i < 3; ++i) sh[i][tid] = a[i];
    __syncthreads();
    for (unsigned st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) {
            for (int i = 0; i < 3; ++i) sh[i][tid] = ext_add(sh[i][tid], sh[i][tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint64_t w[3 * EXT_D];
        for (int i = 0; i < 3; ++i) ext_to_ptr(sh[i][0], w + EXT_D * i);
        k3::mailbox_post(mb, seq, w, 3 * EXT_D);
    }
}

// Blocks of the round grid for `half` pairs: the pin's cap of 1024.
extern "C" size_t zkml_1to1_k4_round_blocks(size_t half) {
    size_t b = (half + K4_THREADS - 1) / K4_THREADS;
    if (b == 0) b = 1;
    return b > K4_CAP_BLOCKS ? K4_CAP_BLOCKS : b;
}

// partials: 3 * EXT_D * zkml_1to1_k4_round_blocks(half) u64; mb: a K3
// mailbox of at least 3 * EXT_D words (device alias), posted with `seq`.
// lam: EXT_D host limbs. No sync.
extern "C" int zkml_1to1_k4_round(const uint64_t* t, const uint64_t* c0, const uint64_t* b0, const uint64_t* a1,
                                  const uint64_t* b1, size_t half, int ones, const uint64_t* lam,
                                  uint64_t* partials, uint64_t* mb, uint64_t seq, cudaStream_t s) {
    (void)cudaGetLastError();
    if (t == nullptr || b0 == nullptr || b1 == nullptr || partials == nullptr || mb == nullptr || half == 0)
        return -10;
    if (lam == nullptr) return -10;
    if (!ones && (c0 == nullptr || a1 == nullptr)) return -10;
    unsigned nb = (unsigned)zkml_1to1_k4_round_blocks(half);
    k4_round<<<nb, K4_THREADS, 0, s>>>(t, c0, b0, a1, b1, partials, half, ones, ext_from_ptr(lam));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    k4_reduce<<<1, K4_THREADS, 0, s>>>(partials, nb, mb, seq);
    return (int)cudaGetLastError();
}

static __device__ __forceinline__ void fold1(const uint64_t* src, uint64_t* dst, size_t k, extf r) {
    extf v0 = ld(src, 2 * k), v1 = ld(src, 2 * k + 1);
    extf v = ext_add(v0, ext_mul(r, ext_sub(v1, v0)));
    ext_st(dst, k, v);
}

// dst[k] = src[2k] + r*(src[2k+1] - src[2k]) on every live operand, k < half.
// ts != null: td[k] = ts[2k] + ts[2k+1], k < half/2 (the next eq suffix).
static __global__ void k4_fold(const uint64_t* __restrict__ c0s, uint64_t* __restrict__ c0d,
                               const uint64_t* __restrict__ b0s, uint64_t* __restrict__ b0d,
                               const uint64_t* __restrict__ a1s, uint64_t* __restrict__ a1d,
                               const uint64_t* __restrict__ b1s, uint64_t* __restrict__ b1d,
                               const uint64_t* __restrict__ ts, uint64_t* __restrict__ td, size_t half, int ones,
                               extf r) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < half; k += stride) {
        fold1(b0s, b0d, k, r);
        fold1(b1s, b1d, k, r);
        if (!ones) {
            fold1(c0s, c0d, k, r);
            fold1(a1s, a1d, k, r);
        }
        if (ts != nullptr && k < half / 2) {
            extf v = ext_add(ld(ts, 2 * k), ld(ts, 2 * k + 1));
            ext_st(td, k, v);
        }
    }
}

extern "C" int zkml_1to1_k4_fold(const uint64_t* c0s, uint64_t* c0d, const uint64_t* b0s, uint64_t* b0d,
                                 const uint64_t* a1s, uint64_t* a1d, const uint64_t* b1s, uint64_t* b1d,
                                 const uint64_t* ts, uint64_t* td, size_t half, int ones, const uint64_t* r,
                                 cudaStream_t s) {
    (void)cudaGetLastError();
    if (b0s == nullptr || b0d == nullptr || b1s == nullptr || b1d == nullptr || half == 0) return -10;
    if (r == nullptr) return -10;
    if (!ones && (c0s == nullptr || c0d == nullptr || a1s == nullptr || a1d == nullptr)) return -10;
    if (ts != nullptr && td == nullptr && half > 1) return -10;
    k4_fold<<<k4::grid_for(half), K4_THREADS, 0, s>>>(c0s, c0d, b0s, b0d, a1s, a1d, b1s, b1d, ts, td, half, ones,
                                                      ext_from_ptr(r));
    return (int)cudaGetLastError();
}
