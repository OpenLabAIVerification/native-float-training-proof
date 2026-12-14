// GPU-residency: the four EXTENSION-FIELD (GF(p^2)) ops the resident reduction
// chain still ran on the HOST, so every one of them handed `gpu_pipeline` a
// host-backed buffer -- which is why `sumcheck_resident` silently fell back to
// the host fold (its device path needs BOTH operands to carry device handles),
// and why a box profile at real 1B dims prices `res.eq` at 1.30 s (1648 calls)
// and `res.rlc` at 0.67 s (160 calls), the two largest identified buckets of the
// 5.5 s reduction chain.
//
//   eq          : out[i] = prod_j (bit_j(i) ? z_j : 1 - z_j)   (2^n_vars ext)
//   rlc         : out[i] = sum_t coef_t * buf_t[i]             (n ext)
//   lift        : out[i] = (base[i], 0)                        (n ext)
//   product_sum : sum_i f[i]*g[i]                              (one ext scalar)
//
// LAYOUT (the house convention, see cuda/gl2_restrict.cu and cuda/gl2_sumcheck.cu
// and the Rust `register_ext`): an EXT element is TWO interleaved u64 (c0, c1), so
// a buffer of `n` ext elements is `2n` u64. GF(p^2) = Fp[X]/(X^2-7) and every
// arithmetic op here goes through goldilocks.cuh's gl2_add/gl2_sub/gl2_mul, i.e.
// the SAME Karatsuba/non-residue convention the sum-check kernel already uses --
// nothing is re-derived, so ext values are bit-for-bit comparable across kernels.
//
// BIT-EXACTNESS. Every op below is exact modular arithmetic in GF(p^2): addition
// is associative AND commutative with no rounding whatsoever, and multiplication
// distributes over it exactly. That -- not luck -- is what makes the parallel
// reductions here bit-identical to the CPU's sequential folds: ANY reduction
// ORDER yields the identical field element. (This is the opposite of a float
// reduction, where the block-reduction order would change the result.) So the
// device results equal the host oracle exactly, and the *_model_matches_ref gates
// in src/gpu_ntt.rs anchor the INDEXING (the part that can actually be wrong).
//
// Each entry returns a fresh RESIDENT device buffer (caller frees via
// zkml_gl2_free) plus an `int* rc`, and nullptr on ANY CUDA error so the Rust
// caller falls back to the host path (default build byte-identical).

#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstdint>

#define EXT_THREADS 256
#define EXT_CAP_BLOCKS 1024  // product-sum partials bound; grid-stride covers n
#define EQ_MAX_VARS 40       // 2^40 ext elements is far past any real buffer

// ── eq-weights: out[i] = prod_j (bit_j(i) ? z_j : 1 - z_j) ───────────────────
//
// SHAPE CHOICE: ONE THREAD PER OUTPUT ELEMENT, each looping over the n_vars
// factors selected by the bits of its own index -- NOT the host's iterative
// tensor-product doubling (`v = [v*(1-z), v*z]` per variable).
//
// The doubling would need n_vars SEQUENTIAL kernel launches (each round depends
// on the previous), i.e. n_vars * (launch + sync) latency for buffers whose whole
// point is that they are small enough to be launch-bound; the independent form is
// ONE launch, embarrassingly parallel, at the cost of n_vars muls per element
// instead of ~1 amortized (a trade of ~n_vars x arithmetic -- which the GPU has
// in abundance -- for (n_vars-1) fewer launches, which it does not).
//
// It is the same value: the host doubling assigns v_new[i] = v_old[i mod 2^j] *
// f_j at step j, so after all n_vars steps v[i] = prod_j f_j(bit_j(i)) with
// bit_j = (i >> j) & 1 -- the LITTLE-ENDIAN convention (z[j] <-> bit j) that
// crate::resident::reduce::eq_weights_ext and gpu_ntt's eq_evals_gl2 use. Field
// multiplication is exact and commutative, so accumulating the factors in
// ascending j (as here, and as the host does) -- or in any other order -- gives
// the identical element.
//
// `z` holds the n_vars point coordinates (2 u64 each); the per-variable "0-side"
// factor 1 - z_j is derived on device as gl2_sub({1,0}, z_j), which is exactly
// the arkworks `E::from(1u64) - z_j` (c0 = 1 - z.c0, c1 = -z.c1) in canonical
// form. Both factor sets are staged in shared memory once per block: the loop is
// then n_vars shared-memory reads + n_vars gl2 muls, with fully coalesced writes.
static __global__ void eq_ext_kernel(const uint64_t* __restrict__ z, uint64_t* __restrict__ out,
                                     uint32_t n_vars, size_t n_out) {
    __shared__ gl2 sh_z[EQ_MAX_VARS];   // z_j        (bit set)
    __shared__ gl2 sh_om[EQ_MAX_VARS];  // 1 - z_j    (bit clear)
    if (threadIdx.x < n_vars) {
        gl2 zj = {z[2 * threadIdx.x], z[2 * threadIdx.x + 1]};
        gl2 one = {1ULL, 0ULL};
        sh_z[threadIdx.x] = zj;
        sh_om[threadIdx.x] = gl2_sub(one, zj);
    }
    __syncthreads();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_out;
         i += (size_t)gridDim.x * blockDim.x) {
        gl2 acc = {1ULL, 0ULL};
        for (uint32_t j = 0; j < n_vars; ++j) {
            acc = gl2_mul(acc, ((i >> j) & 1ULL) ? sh_z[j] : sh_om[j]);
        }
        out[2 * i] = acc.c0;
        out[2 * i + 1] = acc.c1;
    }
}

// Build the eq-weight vector of an ext point ON DEVICE. `h_point` is the host
// n_vars coordinates (2 u64 each) -- the ONLY thing that crosses H->D, O(n_vars);
// the 2^n_vars result stays RESIDENT (returned device buffer of 2*2^n_vars u64,
// caller frees via zkml_gl2_free). n_vars == 0 yields the single element 1.
extern "C" uint64_t* zkml_gl2_eq_weights(const uint64_t* h_point, size_t n_vars, int* rc) {
    if (rc) *rc = 0;
    if (n_vars > EQ_MAX_VARS) {
        if (rc) *rc = 1;
        return nullptr;
    }
    size_t n_out = (size_t)1 << n_vars;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n_out * 2 * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if (n_vars == 0) {
        // eq of the empty point is the length-1 vector [1] (matches the host's
        // `vec![E::one()]` seed). One tiny H->D, no kernel.
        uint64_t one2[2] = {1ULL, 0ULL};
        if ((e = cudaMemcpy(d_out, one2, 2 * sizeof(uint64_t), cudaMemcpyHostToDevice)) != cudaSuccess) {
            cudaFree(d_out);
            if (rc) *rc = (int)e;
            return nullptr;
        }
        return d_out;
    }
    uint64_t* d_z = nullptr;
    if ((e = cudaMalloc(&d_z, n_vars * 2 * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if ((e = cudaMemcpy(d_z, h_point, n_vars * 2 * sizeof(uint64_t), cudaMemcpyHostToDevice)) !=
        cudaSuccess) {
        cudaFree(d_z);
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    size_t want = (n_out + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 65535) want = 65535;  // grid-stride covers the rest
    eq_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>(d_z, d_out, (uint32_t)n_vars, n_out);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_z);
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    cudaFree(d_z);
    return d_out;  // resident
}

// ── RLC: out[i] = sum_t coef_t * buf_t[i] ────────────────────────────────────
// One thread per OUTPUT element (grid-stride), accumulating the m terms in term
// order -- the same order the host fold uses, though in a field any order gives
// the identical sum. m is small (the number of batched claims), so the per-term
// pointer/coef reads are broadcast and served from cache.
static __global__ void rlc_ext_kernel(const uint64_t* const* __restrict__ bufs,
                                      const uint64_t* __restrict__ coefs, uint32_t m,
                                      uint64_t* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        gl2 acc = gl2_zero();
        for (uint32_t t = 0; t < m; ++t) {
            const uint64_t* b = bufs[t];
            gl2 c = {coefs[2 * t], coefs[2 * t + 1]};
            gl2 v = {b[2 * i], b[2 * i + 1]};
            acc = gl2_add(acc, gl2_mul(c, v));
        }
        out[2 * i] = acc.c0;
        out[2 * i + 1] = acc.c1;
    }
}

// Random-linear-combine m DEVICE-RESIDENT ext buffers (each n_elems GF(p^2)
// elements = 2*n_elems u64) with host coefficients: out = sum_t coef_t * buf_t,
// RESIDENT (2*n_elems u64; caller frees via zkml_gl2_free). `d_bufs` is a HOST
// array of m device pointers (staged to the device here, since the kernel indexes
// it); `h_coefs` is 2m u64 (c0,c1 per coefficient) -- the only O(m) H->D. The
// O(2^n) buffers never move. nullptr on any CUDA error (sets *rc).
extern "C" uint64_t* zkml_gl2_rlc(const uint64_t* const* d_bufs, const uint64_t* h_coefs, size_t m,
                                  size_t n_elems, int* rc) {
    if (rc) *rc = 0;
    if (m == 0 || n_elems == 0) {
        if (rc) *rc = 1;
        return nullptr;
    }
    uint64_t** d_ptrs = nullptr;
    uint64_t* d_coefs = nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_ptrs, m * sizeof(uint64_t*))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if ((e = cudaMalloc(&d_coefs, m * 2 * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_ptrs);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if ((e = cudaMalloc(&d_out, n_elems * 2 * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_ptrs);
        cudaFree(d_coefs);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    cudaMemcpy(d_ptrs, d_bufs, m * sizeof(uint64_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_coefs, h_coefs, m * 2 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    size_t want = (n_elems + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 65535) want = 65535;
    rlc_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>((const uint64_t* const*)d_ptrs, d_coefs,
                                                        (uint32_t)m, d_out, n_elems);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_ptrs);
        cudaFree(d_coefs);
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    cudaFree(d_ptrs);
    cudaFree(d_coefs);
    return d_out;  // resident
}

// ── lift: base -> ext, out[i] = (base[i], 0) ─────────────────────────────────
// A pure widening copy (c1 = 0), so it is exact by construction; the point is
// that it happens DEVICE-TO-DEVICE, which is what lets a witness buffer become a
// sum-check operand without a D->H/H->D round trip.
static __global__ void lift_ext_kernel(const uint64_t* __restrict__ base, uint64_t* __restrict__ out,
                                       size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        out[2 * i] = base[i];
        out[2 * i + 1] = 0ULL;
    }
}

// Lift a DEVICE-RESIDENT BASE buffer (n_elems canonical Goldilocks u64) into the
// extension: c0 = value, c1 = 0. Returns a fresh RESIDENT ext buffer (2*n_elems
// u64; caller frees via zkml_gl2_free). nullptr on any CUDA error (sets *rc).
extern "C" uint64_t* zkml_gl2_lift_base(const uint64_t* d_base, size_t n_elems, int* rc) {
    if (rc) *rc = 0;
    if (n_elems == 0) return nullptr;
    uint64_t* d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_out, n_elems * 2 * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    size_t want = (n_elems + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 65535) want = 65535;  // grid-stride covers the rest
    lift_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>(d_base, d_out, n_elems);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    return d_out;  // resident
}

// ── product sum: s = sum_i f[i]*g[i] ─────────────────────────────────────────
//
// SHAPE CHOICE: the standard TWO-STAGE reduction -- a grid-stride pass whose
// blocks each shared-memory tree-reduce their partial into `partials`, then ONE
// single-block pass folding the (<= EXT_CAP_BLOCKS) partials into the scalar.
// This is the same shape as sc_round_kernel/sc_reduce_partials in
// cuda/gl2_sumcheck.cu (deliberately: one reviewed reduction pattern in the
// codebase), minus the X=1/X=2 evaluations this op does not need.
//
// The reduction ORDER differs from the host's sequential fold, and that is FINE:
// GF(p^2) addition is EXACT MODULAR ARITHMETIC -- associative and commutative,
// never rounded -- so every grouping yields the identical field element. (Worth
// saying out loud, because for a float dot product the same code would NOT be
// bit-reproducible; the bit-exactness here is a property of the field, not of the
// launch geometry.) Only the resulting scalar (2 u64) returns D->H.
static __global__ void product_sum_kernel(const uint64_t* __restrict__ f,
                                          const uint64_t* __restrict__ g,
                                          uint64_t* __restrict__ partials, size_t n) {
    __shared__ gl2 sh[EXT_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 acc = gl2_zero();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        gl2 a = {f[2 * i], f[2 * i + 1]};
        gl2 b = {g[2 * i], g[2 * i + 1]};
        acc = gl2_add(acc, gl2_mul(a, b));
    }
    sh[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = gl2_add(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        partials[2 * blockIdx.x] = sh[0].c0;
        partials[2 * blockIdx.x + 1] = sh[0].c1;
    }
}

// Single-block fold of the per-block partials into the final scalar (2 u64).
static __global__ void product_sum_reduce(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out2) {
    __shared__ gl2 sh[EXT_THREADS];
    uint32_t tid = threadIdx.x;
    gl2 acc = gl2_zero();
    for (uint32_t b = tid; b < nblocks; b += blockDim.x) {
        acc = gl2_add(acc, (gl2){partials[2 * b], partials[2 * b + 1]});
    }
    sh[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = gl2_add(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        out2[0] = sh[0].c0;
        out2[1] = sh[0].c1;
    }
}

// sum_i f[i]*g[i] over two DEVICE-RESIDENT ext buffers (n_elems GF(p^2) elements
// = 2*n_elems u64 each). Writes the GF(p^2) scalar to `out2` (2 u64) -- the ONLY
// D->H. Returns 0 on success, non-zero (a CUDA error code) otherwise, in which
// case `out2` is untouched and the Rust caller falls back to the host path.
extern "C" int zkml_gl2_product_sum(const uint64_t* d_f, const uint64_t* d_g, size_t n_elems,
                                    uint64_t* out2) {
    if (n_elems == 0) return 1;
    uint64_t* d_partials = nullptr;
    uint64_t* d_out2 = nullptr;
    cudaError_t e;
    uint32_t blocks = (uint32_t)((n_elems + EXT_THREADS - 1) / EXT_THREADS);
    if (blocks < 1) blocks = 1;
    if (blocks > EXT_CAP_BLOCKS) blocks = EXT_CAP_BLOCKS;  // grid-stride covers n
    if ((e = cudaMalloc(&d_partials, (size_t)blocks * 2 * sizeof(uint64_t))) != cudaSuccess) {
        return (int)e;
    }
    if ((e = cudaMalloc(&d_out2, 2 * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_partials);
        return (int)e;
    }
    product_sum_kernel<<<blocks, EXT_THREADS>>>(d_f, d_g, d_partials, n_elems);
    product_sum_reduce<<<1, EXT_THREADS>>>(d_partials, blocks, d_out2);
    if ((e = cudaGetLastError()) != cudaSuccess || (e = cudaDeviceSynchronize()) != cudaSuccess) {
        cudaFree(d_partials);
        cudaFree(d_out2);
        return (int)e;
    }
    e = cudaMemcpy(out2, d_out2, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_partials);
    cudaFree(d_out2);
    return (int)e;
}
