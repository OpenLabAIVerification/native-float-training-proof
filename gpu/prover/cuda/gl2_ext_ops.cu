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
// arithmetic op here goes through goldilocks.cuh's ext_add/ext_sub/ext_mul, i.e.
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

// field_k3: read GF(p^2), 2 u64 and (c0,c1) below as GF(p^3), 3, (c0,c1,c2).
#include "ext_field.cuh"
#include <cuda_runtime.h>
#include <cstdint>

#define EXT_THREADS 256
#define EXT_CAP_BLOCKS 1024  // product-sum partials bound; grid-stride covers n
#define EQ_MAX_VARS 40       // 2^40 ext elements is far past any real buffer

// ── eq-weights: out[i] = prod_j (bit_j(i) ? z_j : 1 - z_j) ───────────────────
//
// TWO-LEVEL TENSOR PRODUCT. With a = n_vars / 2, the low bits 0..a-1 and the
// high bits a..n_vars-1 factor: out[i] = lo[i & (2^a - 1)] * hi[i >> a], where
// lo and hi are the eq tables of the 2 coordinate halves (little-endian: z[j]
// <-> bit j, the convention of crate::resident::reduce::eq_weights_ext). The
// tables are built by 1 block (doubling, one __syncthreads per variable); the
// output kernel is 1 ext multiply per element with coalesced writes, 2 launches
// and no host round trip beyond the wrapper's existing sync. Every table entry
// and output is a gl_mul product (canonical), so the bytes equal the former
// per-element product of n_vars factors for any input limbs.
//
// `z` holds the n_vars point coordinates (2 u64 each); the "0-side" factor
// 1 - z_j is ext_sub({1,0}, z_j), the arkworks `E::from(1u64) - z_j`.
#define EQ_TAB_THREADS 1024
static __global__ void __launch_bounds__(EQ_TAB_THREADS)
eq_tab_kernel(const uint64_t* __restrict__ z, uint32_t n_vars, uint32_t a, uint64_t* __restrict__ tab) {
    __shared__ extf sh_z[EQ_MAX_VARS];   // z_j        (bit set)
    __shared__ extf sh_om[EQ_MAX_VARS];  // 1 - z_j    (bit clear)
    if (threadIdx.x < n_vars) {
        extf zj = ext_ld(z, threadIdx.x);
        sh_z[threadIdx.x] = zj;
        sh_om[threadIdx.x] = ext_sub(ext_from_base(1ULL), zj);
    }
    __syncthreads();
    // lo = tab[0 .. 2^a), hi = tab[2^a .. 2^a + 2^(n-a)); variable of hi bit k is a + k.
    for (int half = 0; half < 2; ++half) {
        uint64_t* t = tab + (half ? (size_t)EXT_D << a : 0);
        const uint32_t nv = half ? n_vars - a : a, v0 = half ? a : 0;
        if (threadIdx.x == 0) ext_st(t, 0, ext_from_base(1ULL));
        __syncthreads();
        for (uint32_t j = 0; j < nv; ++j) {
            const size_t w = (size_t)1 << j;
            const extf zj = sh_z[v0 + j], om = sh_om[v0 + j];
            for (size_t idx = threadIdx.x; idx < w; idx += blockDim.x) {
                extf v = ext_ld(t, idx);
                ext_st(t, idx + w, ext_mul(v, zj));
                ext_st(t, idx, ext_mul(v, om));
            }
            __syncthreads();
        }
    }
}

static __global__ void eq_ext_kernel(const uint64_t* __restrict__ tab, uint64_t* __restrict__ out, uint32_t a,
                                     size_t n_out) {
    const uint64_t* lo = tab;
    const uint64_t* hi = tab + ((size_t)EXT_D << a);
    const size_t mask = ((size_t)1 << a) - 1;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_out;
         i += (size_t)gridDim.x * blockDim.x) {
        ext_st(out, i, ext_mul(ext_ld(lo, i & mask), ext_ld(hi, i >> a)));
    }
}

static uint64_t* s_eq_z = nullptr;
static size_t s_eq_z_cap = 0;
static uint64_t* s_eq_tab = nullptr;
static size_t s_eq_tab_cap = 0;

static cudaError_t ensure_eq_buf(uint64_t** buf, size_t* cap, size_t need_bytes) {
    if (need_bytes <= *cap) return cudaSuccess;
    if (*buf) {
        cudaFree(*buf);
        *buf = nullptr;
        *cap = 0;
    }
    cudaError_t e = cudaMalloc(buf, need_bytes);
    if (e == cudaSuccess) *cap = need_bytes;
    return e;
}

// Build eq(h_point, .) into caller-owned device buffer `d_out` (EXT_D * 2^n_vars u64).
// Uses grow-only static scratch for the tiny point/table buffers (default stream).
extern "C" int zkml_gl2_eq_weights_into(const uint64_t* h_point, size_t n_vars, uint64_t* d_out) {
    if (n_vars > EQ_MAX_VARS || !d_out) return 1;
    cudaError_t e;
    if (n_vars == 0) {
        uint64_t one2[EXT_D] = {1ULL};
        e = cudaMemcpy(d_out, one2, EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
        return (int)e;
    }
    if (!h_point) return 1;
    const size_t n_out = (size_t)1 << n_vars;
    const uint32_t a = (uint32_t)(n_vars / 2);
    const size_t z_bytes = n_vars * EXT_D * sizeof(uint64_t);
    const size_t tab_bytes = (((size_t)1 << a) + ((size_t)1 << (n_vars - a))) * EXT_D * sizeof(uint64_t);
    if ((e = ensure_eq_buf(&s_eq_z, &s_eq_z_cap, z_bytes)) != cudaSuccess) return (int)e;
    if ((e = ensure_eq_buf(&s_eq_tab, &s_eq_tab_cap, tab_bytes)) != cudaSuccess) return (int)e;
    if ((e = cudaMemcpy(s_eq_z, h_point, z_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return (int)e;
    size_t want = (n_out + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 262144) want = 262144;
    eq_tab_kernel<<<1, EQ_TAB_THREADS>>>(s_eq_z, (uint32_t)n_vars, a, s_eq_tab);
    eq_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>(s_eq_tab, d_out, a, n_out);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;
    return 0;
}

// Build the eq-weight vector of an ext point ON DEVICE. `h_point` is the host
// n_vars coordinates (EXT_D u64 each) -- the ONLY thing that crosses H->D, O(n_vars);
// the 2^n_vars result stays RESIDENT (returned device buffer of EXT_D*2^n_vars u64,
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
    if ((e = cudaMalloc(&d_out, n_out * EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    int irc = zkml_gl2_eq_weights_into(h_point, n_vars, d_out);
    if (irc != 0) {
        cudaFree(d_out);
        if (rc) *rc = irc;
        return nullptr;
    }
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
        extf acc = ext_zero();
        for (uint32_t t = 0; t < m; ++t) {
            const uint64_t* b = bufs[t];
            extf c = ext_ld(coefs, t);
            extf v = ext_ld(b, i);
            acc = ext_add(acc, ext_mul(c, v));
        }
        ext_st(out, i, acc);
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
    if ((e = cudaMalloc(&d_coefs, m * EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_ptrs);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if ((e = cudaMalloc(&d_out, n_elems * EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_ptrs);
        cudaFree(d_coefs);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    cudaMemcpy(d_ptrs, d_bufs, m * sizeof(uint64_t*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_coefs, h_coefs, m * EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
    size_t want = (n_elems + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 65535) want = 65535;
    rlc_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>((const uint64_t* const*)d_ptrs, d_coefs,
                                                        (uint32_t)m, d_out, n_elems);
    if ((e = cudaGetLastError()) != cudaSuccess) {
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
        ext_st(out, i, ext_from_base(base[i]));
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
    if ((e = cudaMalloc(&d_out, n_elems * EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    size_t want = (n_elems + EXT_THREADS - 1) / EXT_THREADS;
    if (want < 1) want = 1;
    if (want > 65535) want = 65535;  // grid-stride covers the rest
    lift_ext_kernel<<<(unsigned int)want, EXT_THREADS>>>(d_base, d_out, n_elems);
    if ((e = cudaGetLastError()) != cudaSuccess) {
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
    __shared__ extf sh[EXT_THREADS];
    uint32_t tid = threadIdx.x;
    extf acc = ext_zero();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        extf a = ext_ld(f, i);
        extf b = ext_ld(g, i);
        acc = ext_add(acc, ext_mul(a, b));
    }
    sh[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = ext_add(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        ext_st(partials, blockIdx.x, sh[0]);
    }
}

// Single-block fold of the per-block partials into the final scalar (2 u64).
static __global__ void product_sum_reduce(const uint64_t* __restrict__ partials, uint32_t nblocks,
                                          uint64_t* __restrict__ out2) {
    __shared__ extf sh[EXT_THREADS];
    uint32_t tid = threadIdx.x;
    extf acc = ext_zero();
    for (uint32_t b = tid; b < nblocks; b += blockDim.x) {
        acc = ext_add(acc, ext_ld(partials, b));
    }
    sh[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = ext_add(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        ext_st(out2, 0, sh[0]);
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
    if ((e = cudaMalloc(&d_partials, (size_t)blocks * EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        return (int)e;
    }
    if ((e = cudaMalloc(&d_out2, EXT_D * sizeof(uint64_t))) != cudaSuccess) {
        cudaFree(d_partials);
        return (int)e;
    }
    product_sum_kernel<<<blocks, EXT_THREADS>>>(d_f, d_g, d_partials, n_elems);
    product_sum_reduce<<<1, EXT_THREADS>>>(d_partials, blocks, d_out2);
    if ((e = cudaGetLastError()) != cudaSuccess) {
        cudaFree(d_partials);
        cudaFree(d_out2);
        return (int)e;
    }
    e = cudaMemcpy(out2, d_out2, EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_partials);
    cudaFree(d_out2);
    return (int)e;
}

// Allocate a zero-filled device ext buffer of `n_elems` elements (EXT_D u64 each)
// and scatter `n_entries` sparse (index, ext-value) pairs directly via host-side
// cudaMemsetAsync + cudaMemcpyAsync (0 __global__ kernels, 0 D2H, public eq points).
extern "C" uint64_t* zkml_gl2_sparse_ext(size_t n_elems, const uint64_t* h_idxs,
                                         const uint64_t* h_vals, size_t n_entries, int* rc) {
    if (n_elems == 0) {
        if (rc) *rc = 1;
        return nullptr;
    }
    const size_t bytes = n_elems * EXT_D * sizeof(uint64_t);
    uint64_t* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_out, bytes);
    if (e != cudaSuccess) {
        if (rc) *rc = (int)e;
        return nullptr;
    }
    e = cudaMemsetAsync(d_out, 0, bytes, 0);
    if (e != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    for (size_t i = 0; i < n_entries; i++) {
        const uint64_t idx = h_idxs[i];
        if (idx >= n_elems) {
            cudaFree(d_out);
            if (rc) *rc = 2;
            return nullptr;
        }
        e = cudaMemcpyAsync(d_out + (size_t)idx * EXT_D, h_vals + i * EXT_D,
                            EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice, 0);
        if (e != cudaSuccess) {
            cudaFree(d_out);
            if (rc) *rc = (int)e;
            return nullptr;
        }
    }
    e = cudaStreamSynchronize(0);
    if (e != cudaSuccess) {
        cudaFree(d_out);
        if (rc) *rc = (int)e;
        return nullptr;
    }
    if (rc) *rc = 0;
    return d_out;
}
