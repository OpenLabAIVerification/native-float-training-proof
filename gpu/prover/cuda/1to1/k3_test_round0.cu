// K3 test-only round-0 entries for the device test. Inside
// ZKML_1TO1_TEST: only the `gk_test` build defines it, so no production
// binary carries these.
#ifdef ZKML_1TO1_TEST
#include <cuda_runtime.h>
#include "k3.cuh"
#if ZKML_EXT_DEGREE != 2
#error "the K3 test entries build rows of 2 coordinates (gk_test is GF(p^2) only)"
#endif

namespace {
// Rows from flat device columns: w[i], and fg[(j * 2 + c) * n + i].
template <int S> struct ColsAt {
    const gl2* w;
    const gl2* fg;
    size_t n;
    __device__ k3::Row<S> operator()(size_t i) const {
        k3::Row<S> r;
        r.w = w[i];
        for (int j = 0; j < S; ++j)
            for (int c = 0; c < 2; ++c) r.fg[j][c] = fg[(j * 2 + c) * n + i];
        return r;
    }
};
}  // namespace

extern "C" int zkml_1to1_k3_test_round0_msg2(const uint64_t* w, const uint64_t* fg, size_t n, uint32_t live_mask,
                                             uint64_t* d_msg8, cudaStream_t s) {
    (void)cudaGetLastError();
    ColsAt<2> at{(const gl2*)w, (const gl2*)fg, n};
    return k3::stacked_round0_msg_ref<2>(s, at, n, live_mask, d_msg8);
}

extern "C" int zkml_1to1_k3_test_round0_fold2(const uint64_t* w, const uint64_t* fg, size_t n, uint32_t live_mask,
                                              const uint64_t* rp, uint64_t* d_out, cudaStream_t s) {
    (void)cudaGetLastError();
    if (rp == nullptr) return -1;
    ColsAt<2> at{(const gl2*)w, (const gl2*)fg, n};
    return k3::stacked_round0_fold_ref<2>(s, at, n, live_mask, ext_from_ptr(rp), (gl2*)d_out);
}
// Hash-like rows: every value is a pure function of (seed, i,
// tag), so the host twin in tests/k3.rs builds the same rows with no upload.
namespace {
__host__ __device__ inline uint64_t k3t_mix(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
__host__ __device__ inline uint64_t k3t_val(uint64_t seed, uint64_t i, uint64_t tag) {
    return k3t_mix(seed ^ k3t_mix(i * 0x100ULL + tag)) % GL_P;
}
struct HashCtx { uint64_t seed; };
template <int S> struct HashAt {
    uint64_t seed;
    __device__ k3::Row<S> operator()(size_t i) const {
        k3::Row<S> r;
        r.w = gl2{k3t_val(seed, i, 0), k3t_val(seed, i, 1)};
        for (int j = 0; j < S; ++j)
            for (int c = 0; c < 2; ++c)
                r.fg[j][c] = gl2{k3t_val(seed, i, 2 + 4 * j + 2 * c), k3t_val(seed, i, 3 + 4 * j + 2 * c)};
        return r;
    }
};
template <int S> int hash_msg(const void* ctx, size_t n, uint32_t mask, uint64_t* scr, uint64_t* d_msg8, cudaStream_t s) {
    if (ctx == nullptr) return -1;
    HashAt<S> at{((const HashCtx*)ctx)->seed};
    return k3::stacked_round0_msg<S>(s, at, n, mask, scr, d_msg8);
}
template <int S> int hash_fold(const void* ctx, size_t n, uint32_t mask, const uint64_t* rp, uint64_t* d_out, cudaStream_t s) {
    if (ctx == nullptr || rp == nullptr) return -1;
    HashAt<S> at{((const HashCtx*)ctx)->seed};
    return k3::stacked_round0_fold<S>(s, at, n, mask, ext_from_ptr(rp), (gl2*)d_out);
}
}  // namespace

#define K3T_ENTRIES(S)                                                                                                \
    extern "C" int zkml_1to1_k3_test_hash_msg_s##S(const void* ctx, size_t n, uint32_t mask, uint64_t* scr,          \
                                                   uint64_t* d_msg8, cudaStream_t s) {                               \
        (void)cudaGetLastError();                                                                                     \
        return hash_msg<S>(ctx, n, mask, scr, d_msg8, s);                                                             \
    }                                                                                                                 \
    extern "C" int zkml_1to1_k3_test_hash_fold_s##S(const void* ctx, size_t n, uint32_t mask, const uint64_t* rp,     \
                                                    uint64_t* d_out, cudaStream_t s) {                                \
        (void)cudaGetLastError();                                                                                     \
        return hash_fold<S>(ctx, n, mask, rp, d_out, s);                                                              \
    }
#define K3T_REF_ENTRIES(S)                                                                                            \
    extern "C" int zkml_1to1_k3_test_hash_msg_ref_s##S(const void* ctx, size_t n, uint32_t mask, uint64_t* scr,      \
                                                       uint64_t* d_msg8, cudaStream_t s) {                           \
        (void)cudaGetLastError();                                                                                     \
        (void)scr;                                                                                                    \
        if (ctx == nullptr) return -1;                                                                                \
        HashAt<S> at{((const HashCtx*)ctx)->seed};                                                                    \
        return k3::stacked_round0_msg_ref<S>(s, at, n, mask, d_msg8);                                                 \
    }                                                                                                                 \
    extern "C" int zkml_1to1_k3_test_hash_fold_ref_s##S(const void* ctx, size_t n, uint32_t mask, const uint64_t* rp, \
                                                        uint64_t* d_out, cudaStream_t s) {                            \
        (void)cudaGetLastError();                                                                                     \
        if (ctx == nullptr || rp == nullptr) return -1;                                                               \
        HashAt<S> at{((const HashCtx*)ctx)->seed};                                                                    \
        return k3::stacked_round0_fold_ref<S>(s, at, n, mask, ext_from_ptr(rp), (gl2*)d_out);                         \
    }
// Round0 entries over uploaded columns: ctx is a ColsCtx.
namespace {
struct ColsCtx { const uint64_t* w; const uint64_t* fg; size_t n; };
}  // namespace
#define K3T_COLS_ENTRIES(S)                                                                                           \
    extern "C" int zkml_1to1_k3_test_cols_msg_s##S(const void* ctx, size_t n, uint32_t mask, uint64_t* scr,          \
                                                   uint64_t* d_msg8, cudaStream_t s) {                               \
        (void)cudaGetLastError();                                                                                     \
        if (ctx == nullptr) return -1;                                                                                \
        const ColsCtx* c = (const ColsCtx*)ctx;                                                                       \
        if (c->n != n) return -1;                                                                                     \
        ColsAt<S> at{(const gl2*)c->w, (const gl2*)c->fg, n};                                                         \
        return k3::stacked_round0_msg<S>(s, at, n, mask, scr, d_msg8);                                                \
    }                                                                                                                 \
    extern "C" int zkml_1to1_k3_test_cols_fold_s##S(const void* ctx, size_t n, uint32_t mask, const uint64_t* rp,     \
                                                    uint64_t* d_out, cudaStream_t s) {                                \
        (void)cudaGetLastError();                                                                                     \
        if (ctx == nullptr || rp == nullptr) return -1;                                                               \
        const ColsCtx* c = (const ColsCtx*)ctx;                                                                       \
        if (c->n != n) return -1;                                                                                     \
        ColsAt<S> at{(const gl2*)c->w, (const gl2*)c->fg, n};                                                         \
        return k3::stacked_round0_fold<S>(s, at, n, mask, ext_from_ptr(rp), (gl2*)d_out);                             \
    }
K3T_COLS_ENTRIES(1)
K3T_COLS_ENTRIES(2)
K3T_COLS_ENTRIES(4)
K3T_COLS_ENTRIES(8)
K3T_REF_ENTRIES(2)
K3T_REF_ENTRIES(8)
K3T_ENTRIES(1)
K3T_ENTRIES(2)
K3T_ENTRIES(4)
K3T_ENTRIES(8)
#endif  // ZKML_1TO1_TEST
