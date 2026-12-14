// A1B histogram: the table screen and the per-side keys. The count is
// k1::histogram_u32; this file has no count kernel of its own.
// Table rows are EXT_D canonical limbs, coordinate 0 first. Error bits: 1 pair row, 2 range
// row, 4 lo out of range, 8 hi out of range, 16 leaf != table[pos].
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "k1.cuh"

namespace {
__device__ __forceinline__ size_t a1b_tid() { return (size_t)blockIdx.x * blockDim.x + threadIdx.x; }
inline unsigned a1b_grid(size_t n) { return (unsigned)((n + 255) / 256); }
}  // namespace

// lambda and mu by value: EXT_D limbs each, copied from the host pointers.
struct A1bLm {
    uint64_t l[EXT_D];
    uint64_t m[EXT_D];
};

static inline A1bLm a1b_lm(const uint64_t* lambda, const uint64_t* mu) {
    A1bLm v;
    for (int j = 0; j < EXT_D; ++j) {
        v.l[j] = lambda[j];
        v.m[j] = mu[j];
    }
    return v;
}

// Pair row v < nl: with t = c1 * w (w = 1 / l1), row = v + lambda t and
// c1 != m1. Range row nl + u: u + mu.
static __global__ void a1b_screen_k(const uint64_t* tb, size_t nl, size_t len, A1bLm lm, uint64_t w, int* err) {
    size_t i = a1b_tid();
    if (i >= len) return;
    const uint64_t* row = tb + (size_t)EXT_D * i;
    if (i < nl) {
        uint64_t t = gl_mul(row[1], w);
        bool bad = row[0] != gl_add((uint64_t)i, gl_mul(lm.l[0], t)) || row[1] == lm.m[1];
        for (int j = 2; j < EXT_D; ++j) bad = bad || row[j] != gl_mul(lm.l[j], t);
        if (bad) atomicOr(err, 1);
    } else {
        uint64_t u = (uint64_t)(i - nl);
        bool bad = row[0] != gl_add(u, lm.m[0]);
        for (int j = 1; j < EXT_D; ++j) bad = bad || row[j] != lm.m[j];
        if (bad) atomicOr(err, 2);
    }
}

// Leaf i < n: lo + lambda t0 at pos lo; leaf n + i: hi + mu at pos nl + hi.
// The key is pos when the leaf equals table[pos].
static __global__ void a1b_keys_k(const uint64_t* lo, const uint64_t* t0, const uint64_t* hi, size_t n,
                                  const uint64_t* tb, uint64_t nl, uint64_t nh, A1bLm lm, uint32_t* keys, int* err) {
    size_t i = a1b_tid();
    if (i >= 2 * n) return;
    uint64_t pos, c[EXT_D];
    if (i < n) {
        uint64_t a = lo[i], t = t0[i];
        if (a >= nl) { atomicOr(err, 4); keys[i] = 0; return; }
        pos = a;
        c[0] = gl_add(a, gl_mul(lm.l[0], t));
        for (int j = 1; j < EXT_D; ++j) c[j] = gl_mul(lm.l[j], t);
    } else {
        uint64_t b = hi[i - n];
        if (b >= nh) { atomicOr(err, 8); keys[i] = 0; return; }
        pos = nl + b;
        c[0] = gl_add(b, lm.m[0]);
        for (int j = 1; j < EXT_D; ++j) c[j] = lm.m[j];
    }
    bool bad = false;
    for (int j = 0; j < EXT_D; ++j) bad = bad || tb[(size_t)EXT_D * pos + j] != c[j];
    if (bad) atomicOr(err, 16);
    keys[i] = (uint32_t)pos;
}

extern "C" int zkml_1to1_a1b_screen(const uint64_t* tb, size_t nl, size_t len, const uint64_t* lambda, uint64_t w,
                                    const uint64_t* mu, int* err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (len == 0) return 0;
    a1b_screen_k<<<a1b_grid(len), 256, 0, s>>>(tb, nl, len, a1b_lm(lambda, mu), w, err);
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_a1b_keys(const uint64_t* lo, const uint64_t* t0, const uint64_t* hi, size_t n,
                                  const uint64_t* tb, uint64_t nl, uint64_t nh, const uint64_t* lambda,
                                  const uint64_t* mu, uint32_t* keys, int* err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    a1b_keys_k<<<a1b_grid(2 * n), 256, 0, s>>>(lo, t0, hi, n, tb, nl, nh, a1b_lm(lambda, mu), keys, err);
    return (int)cudaGetLastError();
}

// counts[keys[i]] += 1 through the one device histogram.
extern "C" int zkml_1to1_a1b_count(const uint32_t* keys, size_t n, uint64_t* counts, size_t n_bins, int* err,
                                   cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::histogram_u32(s, keys, n, counts, n_bins, err);
}
