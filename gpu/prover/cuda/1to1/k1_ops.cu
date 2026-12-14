// K1 device entry points. Kernels are `static __global__` (the build does not
// use -rdc). Each entry clears a stale error first, returns 0 or a
// cudaError_t (negative: ours), and does not synchronize.
#include <cuda_runtime.h>
#include "k1.cuh"

extern "C" int zkml_1to1_k1_clear_error(void) {
    return (int)cudaGetLastError();
}

namespace {
constexpr int BAD_OP = -1;

struct W1 { uint8_t v; };
struct W4 { uint32_t v; };
struct W8 { uint64_t v; };
struct W16 { uint64_t a, b; };
struct W24 { uint64_t a, b, c; };
struct W32 { uint64_t a, b, c, d; };

__device__ __forceinline__ uint64_t map_b(unsigned op, uint64_t x, uint64_t c) {
    switch (op) {
        case 0: return k6::gl_neg(x);
        case 1: return gl_mul(x, x);
        case 2: return gl_add(x, c);
        case 3: return gl_sub(x, c);
        case 4: return gl_mul(x, c);
        default: return gl_sub(c, x);
    }
}
__device__ __forceinline__ extf map_e(unsigned op, extf x, extf c) {
    switch (op) {
        case 0: return ext_neg(x);
        case 1: return ext_mul(x, x);
        case 2: return ext_add(x, c);
        case 3: return ext_sub(x, c);
        case 4: return ext_mul(x, c);
        default: return ext_sub(c, x);
    }
}
__device__ __forceinline__ uint64_t zip_b(unsigned op, uint64_t a, uint64_t b, uint64_t c) {
    switch (op) {
        case 0: return gl_add(a, b);
        case 1: return gl_sub(a, b);
        case 2: return gl_mul(a, b);
        case 3: return gl_add(gl_mul(a, b), c);
        default: return gl_add(a, gl_mul(c, b));
    }
}
__device__ __forceinline__ extf zip_e(unsigned op, extf a, extf b, extf c) {
    switch (op) {
        case 0: return ext_add(a, b);
        case 1: return ext_sub(a, b);
        case 2: return ext_mul(a, b);
        case 3: return ext_add(ext_mul(a, b), c);
        default: return ext_add(a, ext_mul(c, b));
    }
}

struct MapB { unsigned op; uint64_t c;
    __device__ uint64_t operator()(size_t, uint64_t x) const { return map_b(op, x, c); } };
struct MapE { unsigned op; extf c;
    __device__ extf operator()(size_t, extf x) const { return map_e(op, x, c); } };
struct ZipB { unsigned op; uint64_t c;
    __device__ uint64_t operator()(size_t, uint64_t a, uint64_t b) const { return zip_b(op, a, b, c); } };
struct ZipE { unsigned op; extf c;
    __device__ extf operator()(size_t, extf a, extf b) const { return zip_e(op, a, b, c); } };
struct ZipBE { unsigned op; extf c;
    __device__ extf operator()(size_t, uint64_t a, extf b) const {
        if (op == 2) return ext_scale_base(b, a);
        return zip_e(op, ext_from_base(a), b, c);
    } };
struct Lift { __device__ extf operator()(size_t, uint64_t x) const { return ext_from_base(x); } };
struct Canon { __device__ uint64_t operator()(size_t, uint64_t x) const { return x >= GL_P ? x - GL_P : x; } };
struct WideAdd {
    __device__ unsigned __int128 operator()(unsigned __int128 a, unsigned __int128 b) const { return a + b; } };

template <class T>
static __global__ void gather_chk_k(const T* src, size_t src_len, const uint32_t* idx, T* out, size_t n, int* d_err) {
    bool bad = false;
    for (size_t i = k1::detail::tid(); i < n; i += k1::detail::stride()) {
        uint32_t j = idx[i];
        if ((size_t)j < src_len) out[i] = src[j];
        else bad = true;
    }
    if (bad) *d_err = 1;
}
template <class T>
static __global__ void scatter_chk_k(const T* src, const uint32_t* idx, T* out, size_t out_len, size_t n,
                                     unsigned* mark, int* d_err) {
    bool bad = false;
    for (size_t i = k1::detail::tid(); i < n; i += k1::detail::stride()) {
        uint32_t j = idx[i];
        if ((size_t)j >= out_len) { bad = true; continue; }
        if (mark && atomicAdd(&mark[j], 1u) != 0) bad = true;
        out[j] = src[i];
    }
    if (bad) *d_err = 1;
}

template <class T>
int gather_t(const void* src, size_t src_len, const uint32_t* idx, void* out, size_t n, int* d_err, cudaStream_t s) {
    gather_chk_k<T><<<k1::detail::grid(n), k1::detail::NT, 0, s>>>((const T*)src, src_len, idx, (T*)out, n, d_err);
    return (int)cudaGetLastError();
}
template <class T>
int scatter_t(const void* src, const uint32_t* idx, void* out, size_t out_len, size_t n, unsigned* mark, int* d_err,
              cudaStream_t s) {
    scatter_chk_k<T><<<k1::detail::grid(n), k1::detail::NT, 0, s>>>((const T*)src, idx, (T*)out, out_len, n, mark,
                                                                     d_err);
    return (int)cudaGetLastError();
}
}  // namespace

extern "C" size_t zkml_1to1_k1_scratch_bytes(size_t n, size_t elem) { return k1::scratch_bytes(n, elem); }

extern "C" int zkml_1to1_k1_zero(void* p, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (!p || bytes == 0) return 0;
    return (int)cudaMemsetAsync(p, 0, bytes, s);
}

extern "C" int zkml_1to1_k1_map_b(unsigned op, const uint64_t* x, uint64_t c, uint64_t* out, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (op > 5) return BAD_OP;
    return k1::map(s, x, out, n, MapB{op, c});
}
// c: EXT_D canonical limbs on the host.
extern "C" int zkml_1to1_k1_map_e(unsigned op, const extf* x, const uint64_t* c, extf* out, size_t n,
                                  cudaStream_t s) {
    (void)cudaGetLastError();
    if (op > 5 || !c) return BAD_OP;
    return k1::map(s, x, out, n, MapE{op, ext_from_ptr(c)});
}
extern "C" int zkml_1to1_k1_lift(const uint64_t* x, extf* out, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::map(s, x, out, n, Lift{});
}
extern "C" int zkml_1to1_k1_zip_b(unsigned op, const uint64_t* a, const uint64_t* b, uint64_t c, uint64_t* out,
                                  size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (op > 4) return BAD_OP;
    return k1::zip(s, a, b, out, n, ZipB{op, c});
}
extern "C" int zkml_1to1_k1_zip_e(unsigned op, const extf* a, const extf* b, const uint64_t* c, extf* out,
                                  size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (op > 4 || !c) return BAD_OP;
    return k1::zip(s, a, b, out, n, ZipE{op, ext_from_ptr(c)});
}
extern "C" int zkml_1to1_k1_zip_be(unsigned op, const uint64_t* a, const extf* b, const uint64_t* c, extf* out,
                                   size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    if (op > 4 || !c) return BAD_OP;
    return k1::zip(s, a, b, out, n, ZipBE{op, ext_from_ptr(c)});
}

// kind: 0 sum incl, 1 sum excl, 2 product incl, 3 product excl.
extern "C" int zkml_1to1_k1_scan_b(unsigned kind, const uint64_t* x, uint64_t* out, size_t n, uint64_t* scratch,
                                   cudaStream_t s) {
    (void)cudaGetLastError();
    if (kind > 3) return BAD_OP;
    bool ex = kind & 1;
    if (kind < 2) return k1::scan(s, x, out, n, (uint64_t)0, ex, k1::GlAdd{}, scratch);
    return k1::scan(s, x, out, n, (uint64_t)1, ex, k1::GlMul{}, scratch);
}
extern "C" int zkml_1to1_k1_scan_e(unsigned kind, const extf* x, extf* out, size_t n, extf* scratch, cudaStream_t s) {
    (void)cudaGetLastError();
    if (kind > 3) return BAD_OP;
    bool ex = kind & 1;
    if (kind < 2) return k1::scan(s, x, out, n, ext_zero(), ex, k1::ExtAdd{}, scratch);
    return k1::scan(s, x, out, n, ext_one(), ex, k1::ExtMul{}, scratch);
}
extern "C" int zkml_1to1_k1_scan_u64(int excl, const uint64_t* x, uint64_t* out, size_t n, uint64_t* scratch,
                                     cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::scan(s, x, out, n, (uint64_t)0, excl != 0, k1::U64Add{}, scratch);
}

// Offsets: n_seg + 1 entries, checked against n on the device (*d_err).
extern "C" int zkml_1to1_k1_seg_sum_b(const uint64_t* x, size_t n, const uint64_t* off, size_t n_seg, uint64_t* out,
                                      int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n_seg == 0) return 0;
    k1::detail::seg_k<uint64_t, k1::GlAdd><<<k1::detail::grid_of((n_seg * 32 + 255) / 256), 256, 0, s>>>(
        x, off, n_seg, n, out, (uint64_t)0, k1::GlAdd{}, d_err);
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_k1_seg_sum_e(const extf* x, size_t n, const uint64_t* off, size_t n_seg, extf* out, int* d_err,
                                      cudaStream_t s) {
    (void)cudaGetLastError();
    if (n_seg == 0) return 0;
    k1::detail::seg_k<extf, k1::ExtAdd><<<k1::detail::grid_of((n_seg * 32 + 255) / 256), 256, 0, s>>>(
        x, off, n_seg, n, out, ext_zero(), k1::ExtAdd{}, d_err);
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_k1_seg_sum_u64_wide(const uint64_t* x, size_t n, const uint64_t* off, size_t n_seg,
                                             uint64_t* out, int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n_seg == 0) return 0;
    k1::detail::seg_wide_k<uint64_t, unsigned __int128, WideAdd>
        <<<k1::detail::grid_of((n_seg * 32 + 255) / 256), 256, 0, s>>>(x, off, n_seg, n, out, d_err, WideAdd{});
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k1_sum_b(const uint64_t* x, size_t n, uint64_t* d_out, uint64_t* scratch, cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::reduce(s, x, n, d_out, (uint64_t)0, k1::GlAdd{}, scratch);
}
extern "C" int zkml_1to1_k1_sum_e(const extf* x, size_t n, extf* d_out, extf* scratch, cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::reduce(s, x, n, d_out, ext_zero(), k1::ExtAdd{}, scratch);
}

// out[i] = src[idx[i]]; an index >= src_len sets *d_err (no read).
extern "C" int zkml_1to1_k1_gather(unsigned elem, const void* src, size_t src_len, const uint32_t* idx, void* out,
                                   size_t n, int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    switch (elem) {
        case 1: return gather_t<W1>(src, src_len, idx, out, n, d_err, s);
        case 4: return gather_t<W4>(src, src_len, idx, out, n, d_err, s);
        case 8: return gather_t<W8>(src, src_len, idx, out, n, d_err, s);
        case 16: return gather_t<W16>(src, src_len, idx, out, n, d_err, s);
        case 24: return gather_t<W24>(src, src_len, idx, out, n, d_err, s);
        case 32: return gather_t<W32>(src, src_len, idx, out, n, d_err, s);
        default: return BAD_OP;
    }
}
// out[idx[i]] = src[i]; an index >= out_len sets *d_err (no write). mark (0,
// out_len entries, may be null): a duplicate index sets *d_err.
extern "C" int zkml_1to1_k1_scatter(unsigned elem, const void* src, const uint32_t* idx, void* out, size_t out_len,
                                    size_t n, unsigned* mark, int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    switch (elem) {
        case 1: return scatter_t<W1>(src, idx, out, out_len, n, mark, d_err, s);
        case 4: return scatter_t<W4>(src, idx, out, out_len, n, mark, d_err, s);
        case 8: return scatter_t<W8>(src, idx, out, out_len, n, mark, d_err, s);
        case 16: return scatter_t<W16>(src, idx, out, out_len, n, mark, d_err, s);
        case 24: return scatter_t<W24>(src, idx, out, out_len, n, mark, d_err, s);
        case 32: return scatter_t<W32>(src, idx, out, out_len, n, mark, d_err, s);
        default: return BAD_OP;
    }
}

extern "C" int zkml_1to1_k1_batch_inverse_b(const uint64_t* x, const uint8_t* mask, uint64_t* out, size_t n, int z2z,
                                            int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::batch_inverse_gl(s, x, mask, out, n, z2z, d_err);
}
extern "C" int zkml_1to1_k1_batch_inverse_e(const extf* x, const uint8_t* mask, extf* out, size_t n, int z2z, int* d_err,
                                            cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::batch_inverse_gl2(s, x, mask, out, n, z2z, d_err);
}

extern "C" int zkml_1to1_k1_histogram(const uint32_t* keys, size_t n, uint64_t* counts, size_t n_bins, int* d_err,
                                      cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::histogram_u32(s, keys, n, counts, n_bins, d_err);
}

// counts to field elements: B::from(u64) reduces mod p.
extern "C" int zkml_1to1_k1_counts_to_field(const uint64_t* counts, uint64_t* out, size_t n, cudaStream_t s) {
    (void)cudaGetLastError();
    return k1::map(s, counts, out, n, Canon{});
}
