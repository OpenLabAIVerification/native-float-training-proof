// The build's challenge extension for the port kernels: GF(p^2) (default) or
// GF(p^3) when build.rs sets ZKML_EXT_DEGREE=3 (cargo feature field_k3).
// 1 build = 1 field, as `goldilocks::Ext` on the host. The `zkml_gl2_*` entry
// names stay; "gl2" there means "the build's extension".
//
//   extf          element type: gl2 {c0,c1} or fasr::ext3 {c0,c1,c2}
//   EXT_D         u64 limbs per element (2 or 3); buffers are interleaved,
//                 coordinate 0 first, the same order as goldilocks::ext_coords
//   ext_ld/ext_st load/store element i of an interleaved u64 buffer
//   ext_zero, ext_one, ext_add, ext_sub, ext_mul, ext_neg, ext_sqr, ext_pow,
//   ext_scale_base, ext_from_ptr, ext_from_base, ext_to_ptr, ext_coord,
//   ext_eq, ext_is_zero, ext_shfl, ext_shfl_down, ext_shfl_xor
//   Never brace-init an extf ({a, b} leaves c2 = 0 at degree 3): use
//   ext_from_ptr, ext_from_base or ext_zero.
//
// At degree 2 every op is the goldilocks.cuh gl2 op itself, and ext3.cuh is not
// included, so a default build compiles the same arithmetic as before.
#ifndef ZKML_EXT_FIELD_CUH
#define ZKML_EXT_FIELD_CUH

#ifndef ZKML_EXT_DEGREE
#define ZKML_EXT_DEGREE 2
#endif

#if ZKML_EXT_DEGREE == 3
#ifdef ZKML_GOLDILOCKS_CUH
#error "include ext_field.cuh before goldilocks.cuh (GL_P macro vs fasr::GL_P)"
#endif
#ifndef FASR_E3_PTX
#define FASR_E3_PTX 1
#endif
#include "fasr_gen/ext3.cuh"
#endif

#include "goldilocks.cuh"

#if ZKML_EXT_DEGREE == 2

#define EXT_D 2
typedef gl2 extf;
__host__ __device__ __forceinline__ extf ext_zero() { return gl2{0ULL, 0ULL}; }
__host__ __device__ __forceinline__ extf ext_one() { return gl2{1ULL, 0ULL}; }
__device__ __forceinline__ extf ext_add(extf a, extf b) { return gl2_add(a, b); }
__device__ __forceinline__ extf ext_sub(extf a, extf b) { return gl2_sub(a, b); }
__device__ __forceinline__ extf ext_mul(extf a, extf b) { return gl2_mul(a, b); }
__device__ __forceinline__ extf ext_scale_base(extf a, uint64_t m) { return gl2_scale_base(a, m); }
__host__ __device__ __forceinline__ extf ext_from_ptr(const uint64_t* p) { return gl2{p[0], p[1]}; }
__host__ __device__ __forceinline__ extf ext_from_base(uint64_t a) { return gl2{a, 0ULL}; }
__host__ __device__ __forceinline__ void ext_to_ptr(extf a, uint64_t* p) { p[0] = a.c0; p[1] = a.c1; }
__host__ __device__ __forceinline__ uint64_t ext_coord(extf a, int j) { return j == 0 ? a.c0 : a.c1; }
__host__ __device__ __forceinline__ bool ext_eq(extf a, extf b) { return a.c0 == b.c0 && a.c1 == b.c1; }
__device__ __forceinline__ extf ext_shfl_down(extf v, unsigned d, unsigned mask = 0xffffffffu) {
    return gl2{__shfl_down_sync(mask, v.c0, d), __shfl_down_sync(mask, v.c1, d)};
}
__device__ __forceinline__ extf ext_shfl(extf v, int src, unsigned mask = 0xffffffffu) {
    return gl2{__shfl_sync(mask, v.c0, src), __shfl_sync(mask, v.c1, src)};
}
__device__ __forceinline__ extf ext_shfl_xor(extf v, int m, unsigned mask = 0xffffffffu) {
    return gl2{__shfl_xor_sync(mask, v.c0, m), __shfl_xor_sync(mask, v.c1, m)};
}

#elif ZKML_EXT_DEGREE == 3

#define EXT_D 3
typedef fasr::ext3 extf;
__host__ __device__ __forceinline__ extf ext_zero() { return fasr::e3_zero(); }
__host__ __device__ __forceinline__ extf ext_one() { return fasr::e3_one(); }
__device__ __forceinline__ extf ext_add(extf a, extf b) { return fasr::e3_add(a, b); }
__device__ __forceinline__ extf ext_sub(extf a, extf b) { return fasr::e3_sub(a, b); }
__device__ __forceinline__ extf ext_mul(extf a, extf b) { return fasr::e3_mul(a, b); }
__device__ __forceinline__ extf ext_scale_base(extf a, uint64_t m) { return fasr::e3_scale(a, m); }
__host__ __device__ __forceinline__ extf ext_from_ptr(const uint64_t* p) { return extf{p[0], p[1], p[2]}; }
__host__ __device__ __forceinline__ extf ext_from_base(uint64_t a) { return extf{a, 0ULL, 0ULL}; }
__host__ __device__ __forceinline__ void ext_to_ptr(extf a, uint64_t* p) { p[0] = a.c0; p[1] = a.c1; p[2] = a.c2; }
__host__ __device__ __forceinline__ uint64_t ext_coord(extf a, int j) { return j == 0 ? a.c0 : (j == 1 ? a.c1 : a.c2); }
__host__ __device__ __forceinline__ bool ext_eq(extf a, extf b) { return fasr::e3_eq(a, b); }
__device__ __forceinline__ extf ext_shfl_down(extf v, unsigned d, unsigned mask = 0xffffffffu) {
    return extf{__shfl_down_sync(mask, v.c0, d), __shfl_down_sync(mask, v.c1, d), __shfl_down_sync(mask, v.c2, d)};
}
__device__ __forceinline__ extf ext_shfl(extf v, int src, unsigned mask = 0xffffffffu) {
    return extf{__shfl_sync(mask, v.c0, src), __shfl_sync(mask, v.c1, src), __shfl_sync(mask, v.c2, src)};
}
__device__ __forceinline__ extf ext_shfl_xor(extf v, int m, unsigned mask = 0xffffffffu) {
    return extf{__shfl_xor_sync(mask, v.c0, m), __shfl_xor_sync(mask, v.c1, m), __shfl_xor_sync(mask, v.c2, m)};
}

#else
#error "ZKML_EXT_DEGREE must be 2 or 3"
#endif

// Degree-free helpers: 0 - a is the canonical negation at both degrees.
__host__ __device__ __forceinline__ bool ext_is_zero(extf a) { return ext_eq(a, ext_zero()); }
__device__ __forceinline__ extf ext_neg(extf a) { return ext_sub(ext_zero(), a); }
__device__ __forceinline__ extf ext_sqr(extf a) { return ext_mul(a, a); }
__device__ __forceinline__ extf ext_pow(extf a, uint64_t e) {
    extf r = ext_one();
    while (e) {
        if (e & 1) r = ext_mul(r, a);
        a = ext_mul(a, a);
        e >>= 1;
    }
    return r;
}
__device__ __forceinline__ extf ext_ld(const uint64_t* buf, size_t i) { return ext_from_ptr(buf + EXT_D * i); }
__device__ __forceinline__ void ext_st(uint64_t* buf, size_t i, extf a) { ext_to_ptr(a, buf + EXT_D * i); }

#endif  // ZKML_EXT_FIELD_CUH
