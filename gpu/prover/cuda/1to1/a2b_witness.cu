// A2b witness kernel: the element loop of `build_witness`
// (`src/committed_cast_lean.rs`) for the 16-slot layouts, one thread each.
#include <cuda_runtime.h>
#include "k6.cuh"
#include "a2b_desc.cuh"

static __device__ __forceinline__ __int128 a2b_i128(const uint64_t w[2]) {
    return (__int128)(((unsigned __int128)w[1] << 64) | (unsigned __int128)w[0]);
}

// Low limbs of v by widths; bits above the total width are dropped (pin rule).
static __device__ __forceinline__ void a2b_limbs(unsigned __int128 v, const uint32_t* ws, uint32_t nl,
                                                 uint32_t base, uint64_t* const* cols, size_t i) {
    for (uint32_t k = 0; k < nl; ++k) {
        uint32_t w = ws[k];
        cols[base + k][i] = (uint64_t)(v & (((unsigned __int128)1 << w) - 1));
        v >>= w;
    }
}

// L_W, L_A, L_Q through the one device embed.
static __device__ __forceinline__ void a2b_put3(uint64_t* const* cols, size_t i, __int128 w, __int128 a,
                                                __int128 q) {
    cols[0][i] = k6::embed_i128(w);
    cols[1][i] = k6::embed_i128(a);
    cols[2][i] = k6::embed_i128(q);
}

static __global__ void a2b_witness_k(const uint64_t* wide, const uint32_t* code, const A2bEntry* table,
                                     uint32_t n_codes, CastDesc d, size_t n, uint64_t* const* cols,
                                     uint8_t* sat, uint32_t* flags) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const __int128 hbc = a2b_i128(d.hb), t = a2b_i128(d.t), woff = a2b_i128(d.woff);
    const bool scaled = d.scaled != 0, fp8 = d.fp8 != 0;
    const uint64_t lim = 1ULL << (d.w_bits - 1);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint64_t x = gl_mul(wide[i], d.pow2f);
        bool sgn = x > (GL_P - 1) / 2;
        uint64_t mag = sgn ? GL_P - x : x;
        uint32_t c = code[i];
        if (mag >= lim || c >= n_codes || table[c].ok != 1) { flags[1] = 1; continue; }
        __int128 w = sgn ? -(__int128)mag : (__int128)mag;
        __int128 a = a2b_i128(table[c].a), q = a2b_i128(table[c].second);
        bool s = fp8 && (__int128)mag >= t;
        if (s) {
            __int128 top = scaled ? (__int128)1 : hbc;
            if (a != (sgn ? -t : t) || q != top) { flags[1] = 1; continue; }
            atomicAdd(&flags[0], 1u);
        }
        __int128 hb = scaled ? hbc : q;
        __int128 u = s ? hb : (scaled ? hb - q * (w - a) : hb - (w - a));
        __int128 v = 2 * hb - u;
        __int128 sh = w + woff;
        if (u < 0 || v < 0 || sh < 0) { flags[1] = 1; continue; }
        a2b_put3(cols, i, w, a, q);
        a2b_limbs((unsigned __int128)u, d.u_w, d.nu, d.u_base, cols, i);
        a2b_limbs((unsigned __int128)v, d.v_w, d.nv, d.v_base, cols, i);
        a2b_limbs((unsigned __int128)sh, d.w_w, d.nw, d.w_base, cols, i);
        sat[i] = s ? 1 : 0;
    }
}

// flags[0] = saturating count, flags[1] = refusal; both zeroed here.
extern "C" int zkml_1to1_a2b_witness(const uint64_t* wide, const uint32_t* code, const A2bEntry* table,
                                     uint32_t n_codes, const CastDesc* d_host, size_t n,
                                     uint64_t* const* cols, uint8_t* sat, uint32_t* flags,
                                     cudaStream_t s) {
    (void)cudaGetLastError();
    if (d_host == nullptr || d_host->w_bits < 2 || d_host->w_bits > 63) return -1;
    if (d_host->nu > 4 || d_host->nv > 4 || d_host->nw > 4) return -1;
    cudaError_t rc = cudaMemsetAsync(flags, 0, 2 * sizeof(uint32_t), s);
    if (rc != cudaSuccess) return (int)rc;
    if (n == 0) return 0;
    const unsigned threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > (1u << 20)) blocks = 1u << 20;
    a2b_witness_k<<<(unsigned)blocks, threads, 0, s>>>(wide, code, table, n_codes, *d_host, n, cols, sat, flags);
    rc = cudaGetLastError();
    return (int)rc;
}

// Sizes and offsets for the Rust-side layout check.
extern "C" int zkml_1to1_a2b_desc_layout(uint64_t* out, int cap) {
    const uint64_t v[] = {sizeof(CastDesc), offsetof(CastDesc, t), offsetof(CastDesc, woff),
                          offsetof(CastDesc, n_cols), offsetof(CastDesc, nu), offsetof(CastDesc, scaled),
                          offsetof(CastDesc, u_w), offsetof(CastDesc, w_w), sizeof(A2bEntry),
                          offsetof(A2bEntry, ok)};
    int k = (int)(sizeof(v) / sizeof(v[0]));
    if (out == nullptr || cap < k) return -k;
    for (int i = 0; i < k; ++i) out[i] = v[i];
    return k;
}

#ifdef ZKML_1TO1_TEST
static __global__ void a2b_test_put3_k(const uint64_t* in, size_t n, uint64_t* const* cols) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        __int128 v = a2b_i128(in + 2 * i);
        a2b_put3(cols, i, v, -v, v);
    }
}

// Test only: the 3 encoded columns of i128 values `in` ([lo, hi] each).
extern "C" int zkml_1to1_a2b_test_put3(const uint64_t* in, size_t n, uint64_t* const* cols, cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    a2b_test_put3_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(in, n, cols);
    return (int)cudaGetLastError();
}
#endif  // ZKML_1TO1_TEST
