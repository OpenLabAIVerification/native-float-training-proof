// GPU-residency: the MLP block's NON-SPINE faithful ops, on device.
//
// The spine of an MLP block (gate/up/down projections) is the Ozaki int8 GEMM
// (cuda/ozaki_int8_gemm.cu + ozaki_recombine.cu) → restrict (cuda/gl2_restrict.cu)
// → sum-check (cuda/gl2_sumcheck.cu) → cast (cuda/cast_quantize.cu). BETWEEN those
// GEMMs sit the elementwise / lookup ops:
//
//   silu   = lookup(gate)                     (table gather)
//   dsilu  = lookup_deriv(gate)               (table gather, derivative table)
//   h      = silu ⊙ up                        (elementwise field mul)     [hadamard]
//   dmul   : grad_silu = grad_h ⊙ up,         (elementwise field mul)     [d-hadamard]
//            grad_up   = grad_h ⊙ silu
//   normed = x · r                            (field mul by per-row scalar r) [rmsnorm]
//   grad_x = r·grad_normed − cr·x             (field, cr from a per-row dot)  [drmsnorm]
//
// Today those run host-side on downloaded `Vec`s, so the witness tensor crosses
// the bus BETWEEN the resident GEMMs — exactly the CPU island the residency
// invariant forbids (RESIDENT_PROVER_ARCH.md: "no O(2ⁿ) buffer ever re-crosses
// the bus mid-proof"). These kernels keep every one of them ON device, returning
// a fresh RESIDENT device u64 buffer (canonical Goldilocks) the next op consumes
// in place. Pure integer/table/field — NO float in any kernel — so each is
// bit-exact BY CONSTRUCTION vs the CPU witness math (gated on the box by the
// *_gpu_matches_cpu tests in src/resident/mlp/ops.rs).
//
// The rmsnorm/drmsnorm per-row reciprocal-sqrt scalar `r` (and, for drmsnorm, the
// combined coefficient `coef = r³·2^-nm`) stays HOST-computed — O(seq) transcendental,
// sanctioned by the arch's "host rsqrt scalar" split — and is passed down as a
// small canonical-Goldilocks array. All the O(seq·features) field arithmetic is
// on device.
//
// goldilocks.cuh provides gl_mul/gl_add/gl_sub + GL_P (header-only inline; safe to
// include from this one .cu — no cross-TU symbol clash).

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdint>

// ── elementwise base-Goldilocks product: out[i] = a[i]·b[i] ──────────────────
static __global__ void hadamard_kernel(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                        uint64_t* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = gl_mul(a[i], b[i]);
}

// The hadamard product h = A ⊙ B of two DEVICE-RESIDENT base tensors (n canonical
// Goldilocks u64 each). Returns a fresh resident u64 buffer (n) whose pointer the
// caller frees via zkml_gl2_free. nullptr on any CUDA error (sets *rc). Bit-exact
// vs the CPU `hadamard::hadamard` over Goldilocks (field mul, no rounding).
extern "C" uint64_t* zkml_resident_hadamard(const uint64_t* d_a, const uint64_t* d_b, size_t n, int* rc) {
    if (rc) *rc = 0;
    if (n == 0) return nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int tpb = 256;
    hadamard_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_a, d_b, d_out, n);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out; // resident
}

// ── d-hadamard (VJP of h = silu ⊙ up) ────────────────────────────────────────
//   grad_silu[i] = grad_h[i]·up[i]
//   grad_up[i]   = grad_h[i]·silu[i]
static __global__ void dmul_kernel(const uint64_t* __restrict__ grad_h, const uint64_t* __restrict__ up,
                                   const uint64_t* __restrict__ silu, uint64_t* __restrict__ grad_silu,
                                   uint64_t* __restrict__ grad_up, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t g = grad_h[i];
    grad_silu[i] = gl_mul(g, up[i]);
    grad_up[i] = gl_mul(g, silu[i]);
}

// The hadamard-product gradient: from DEVICE-RESIDENT grad_h, up, silu (n each),
// produce the two resident gradient tensors grad_silu, grad_up (n each), written
// to *out_grad_silu / *out_grad_up (caller frees both via zkml_gl2_free). Returns
// 0 on success, a CUDA error code otherwise (nothing allocated on failure).
extern "C" int zkml_resident_dmul(const uint64_t* d_grad_h, const uint64_t* d_up, const uint64_t* d_silu,
                                  size_t n, uint64_t** out_grad_silu, uint64_t** out_grad_up) {
    *out_grad_silu = nullptr;
    *out_grad_up = nullptr;
    if (n == 0) return 0;
    uint64_t *d_gs = nullptr, *d_gu = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_gs, n * sizeof(uint64_t))) != cudaSuccess) return (int)e;
    if ((e = cudaMalloc(&d_gu, n * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_gs);
        return (int)e;
    }
    int tpb = 256;
    dmul_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_grad_h, d_up, d_silu, d_gs, d_gu, n);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_gs);
        cudaFree(d_gu);
        return (int)e;
    }
    *out_grad_silu = d_gs;
    *out_grad_up = d_gu;
    return 0;
}

// ── silu / dsilu: table gather out[i] = table_out[perm[i]] ────────────────────
// The lookup argument reveals `perm` (the table index each value maps to) into the
// transcript; the silu / silu' witness IS the gather of the public table's outputs
// by that perm. A gather is bit-exact BY CONSTRUCTION (an indexed field copy). The
// SAME kernel serves silu (silu table) and dsilu (derivative table); only the
// resident table buffer differs.
static __global__ void gather_kernel(const uint64_t* __restrict__ table_out, size_t table_len,
                                     const unsigned int* __restrict__ perm, uint64_t* __restrict__ out,
                                     size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int p = perm[i];
    // Range guard: an out-of-range index (would be caught by the verifier's perm
    // range-check) reads element 0 rather than out-of-bounds — the CPU oracle path
    // never produces such a perm, so honest runs are unaffected.
    out[i] = table_out[(size_t)p < table_len ? (size_t)p : 0];
}

// Gather the resident public-table outputs (`d_table_out`, table_len canonical
// Goldilocks) by the host permutation `h_perm` (n u32 indices) into a fresh
// resident u64 buffer (n). Caller frees via zkml_gl2_free. nullptr on any CUDA
// error (sets *rc). The device gather is bit-identical to the CPU
// `perm.iter().map(|&p| table.outputs[p])` (lookup.rs).
extern "C" uint64_t* zkml_resident_gather(const uint64_t* d_table_out, size_t table_len,
                                          const unsigned int* h_perm, size_t n, int* rc) {
    if (rc) *rc = 0;
    if (n == 0) return nullptr;
    unsigned int* d_perm = nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    auto fail = [&](cudaError_t code) -> uint64_t* {
        if (d_perm) cudaFree(d_perm);
        if (d_out) cudaFree(d_out);
        if (rc) *rc = (int)code;
        return nullptr;
    };
    if ((e = cudaMalloc(&d_perm, n * sizeof(unsigned int))) != cudaSuccess) return fail(e);
    if ((e = cudaMalloc(&d_out, n * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMemcpy(d_perm, h_perm, n * sizeof(unsigned int), cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail(e);
    int tpb = 256;
    gather_kernel<<<(unsigned int)((n + tpb - 1) / tpb), tpb>>>(d_table_out, table_len, d_perm, d_out, n);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) return fail(e);
    cudaFree(d_perm);
    return d_out; // resident
}

// ── rmsnorm (forward): normed[r,c] = x[r,c] · rf[r] ──────────────────────────
// rf[r] is the HOST-computed per-row reciprocal-sqrt scalar (canonical Goldilocks);
// the O(rows·cols) field mul is on device.
static __global__ void rmsnorm_kernel(const uint64_t* __restrict__ x, const uint64_t* __restrict__ rf,
                                      uint64_t* __restrict__ normed, size_t rows, size_t cols) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    if (e >= total) return;
    size_t r = e / cols;
    normed[e] = gl_mul(x[e], rf[r]);
}

// RMSNorm forward on a DEVICE-RESIDENT x (rows×cols row-major, canonical
// Goldilocks): normed[r,c] = x[r,c]·rf[r], with `h_rf` the host per-row rsqrt
// scalar (rows u64). Returns a fresh resident u64 buffer (rows·cols); caller frees
// via zkml_gl2_free. nullptr on any CUDA error (sets *rc). Bit-exact vs the CPU
// `normed[r*dm+c] = x[r*dm+c] * rf` (stark/mlp/backward_ext.rs).
extern "C" uint64_t* zkml_resident_rmsnorm(const uint64_t* d_x, const uint64_t* h_rf, size_t rows,
                                           size_t cols, int* rc) {
    if (rc) *rc = 0;
    size_t total = rows * cols;
    if (total == 0) return nullptr;
    uint64_t *d_rf = nullptr, *d_out = nullptr;
    cudaError_t e;
    auto fail = [&](cudaError_t code) -> uint64_t* {
        if (d_rf) cudaFree(d_rf);
        if (d_out) cudaFree(d_out);
        if (rc) *rc = (int)code;
        return nullptr;
    };
    if ((e = cudaMalloc(&d_rf, rows * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMalloc(&d_out, total * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMemcpy(d_rf, h_rf, rows * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail(e);
    int tpb = 256;
    rmsnorm_kernel<<<(unsigned int)((total + tpb - 1) / tpb), tpb>>>(d_x, d_rf, d_out, rows, cols);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) return fail(e);
    cudaFree(d_rf);
    return d_out; // resident
}

// ── drmsnorm (backward VJP): grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c] ─
//   dot[r] = Σ_c grad_normed[r,c]·x[r,c]
//   cr[r]  = coef[r]·dot[r]           (coef[r] = rf[r]³·2^-nm, HOST-computed)
// Pass 1: one thread per row computes cr[r]. Pass 2: one thread per element writes
// grad_x. Splitting the per-row reduction out keeps the elementwise pass fully
// parallel and avoids re-reducing per element.
static __global__ void drmsnorm_cr_kernel(const uint64_t* __restrict__ grad_normed,
                                          const uint64_t* __restrict__ x, const uint64_t* __restrict__ coef,
                                          uint64_t* __restrict__ cr, size_t rows, size_t cols) {
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    uint64_t dot = 0ULL;
    size_t base = r * cols;
    for (size_t c = 0; c < cols; ++c) {
        dot = gl_add(dot, gl_mul(grad_normed[base + c], x[base + c]));
    }
    cr[r] = gl_mul(coef[r], dot);
}

static __global__ void drmsnorm_gx_kernel(const uint64_t* __restrict__ grad_normed,
                                          const uint64_t* __restrict__ x, const uint64_t* __restrict__ rf,
                                          const uint64_t* __restrict__ cr, uint64_t* __restrict__ grad_x,
                                          size_t rows, size_t cols) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    if (e >= total) return;
    size_t r = e / cols;
    uint64_t lhs = gl_mul(rf[r], grad_normed[e]);
    uint64_t rhs = gl_mul(cr[r], x[e]);
    grad_x[e] = gl_sub(lhs, rhs);
}

// RMSNorm backward VJP on DEVICE-RESIDENT grad_normed, x (rows×cols row-major).
// `h_rf` = per-row rsqrt scalar; `h_coef[r]` = rf[r]³·2^-nm — both HOST-computed
// (rows u64 each). Returns a fresh resident grad_x (rows·cols); caller frees via
// zkml_gl2_free. nullptr on any CUDA error (sets *rc). Bit-exact vs the CPU
//   dot = Σ_c grad_normed[r,c]·x[r,c]; cr = rf³·inv_n·dot;
//   grad_x[r,c] = rf·grad_normed[r,c] − cr·x[r,c]   (stark/mlp/backward_ext.rs).
extern "C" uint64_t* zkml_resident_drmsnorm(const uint64_t* d_grad_normed, const uint64_t* d_x,
                                            const uint64_t* h_rf, const uint64_t* h_coef, size_t rows,
                                            size_t cols, int* rc) {
    if (rc) *rc = 0;
    size_t total = rows * cols;
    if (total == 0) return nullptr;
    uint64_t *d_rf = nullptr, *d_coef = nullptr, *d_cr = nullptr, *d_out = nullptr;
    cudaError_t e;
    auto fail = [&](cudaError_t code) -> uint64_t* {
        if (d_rf) cudaFree(d_rf);
        if (d_coef) cudaFree(d_coef);
        if (d_cr) cudaFree(d_cr);
        if (d_out) cudaFree(d_out);
        if (rc) *rc = (int)code;
        return nullptr;
    };
    if ((e = cudaMalloc(&d_rf, rows * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMalloc(&d_coef, rows * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMalloc(&d_cr, rows * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMalloc(&d_out, total * sizeof(uint64_t))) != cudaSuccess) return fail(e);
    if ((e = cudaMemcpy(d_rf, h_rf, rows * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail(e);
    if ((e = cudaMemcpy(d_coef, h_coef, rows * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail(e);
    int tpb = 256;
    drmsnorm_cr_kernel<<<(unsigned int)((rows + tpb - 1) / tpb), tpb>>>(d_grad_normed, d_x, d_coef, d_cr, rows,
                                                                       cols);
    drmsnorm_gx_kernel<<<(unsigned int)((total + tpb - 1) / tpb), tpb>>>(d_grad_normed, d_x, d_rf, d_cr, d_out,
                                                                        rows, cols);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) return fail(e);
    cudaFree(d_rf);
    cudaFree(d_coef);
    cudaFree(d_cr);
    return d_out; // resident
}
