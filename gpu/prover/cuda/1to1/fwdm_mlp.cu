// fwdm module M kernels (MLP half): hedge block scan, per-block frac arrays,
// blocked fp8 cast with device fracs, and the operand spread words. Every
// entry enqueues only: no stream sync, no allocation, no download. A refusal
// is a failing index + 1 written to a caller word (0 = ok). Fixed grids from
// the public shape; no secret sets a size.
#include <cstdint>
#include <cuda_runtime.h>
#include "../ext_field.cuh"
#include "fwdm_quant.cuh"

#define FWDM_T 128

// bmax[b] = max centred magnitude of block b at 2^frac; glob[0] = max, glob[1] = OR
// over all (zeroed by the caller).
static __global__ void fwdm_hscan_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                         unsigned long long* __restrict__ bmax,
                                         unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[FWDM_T];
    __shared__ unsigned long long so[FWDM_T];
    long long b = blockIdx.x;
    long long lo = b * block;
    long long hi = lo + block < n ? lo + block : n;
    unsigned long long mx = 0, orv = 0;
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        uint64_t t = gl_mul(v[i], p2);
        uint64_t mag = t > (GL_P - 1) / 2 ? GL_P - t : t;
        mx = mag > mx ? mag : mx;
        orv |= mag;
    }
    sm[threadIdx.x] = mx;
    so[threadIdx.x] = orv;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
            so[threadIdx.x] |= so[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        bmax[b] = sm[0];
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

extern "C" int zkml_1to1_fwdm_hscan(const uint64_t* v, long long n, uint64_t p2, long long block,
                                    unsigned long long* bmax, unsigned long long* glob, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0) return -20;
    long long nb = (n + block - 1) / block;
    if (nb > 2147483647LL) return -21;
    fwdm_hscan_kernel<<<(unsigned)nb, FWDM_T, 0, st>>>(v, n, p2, block, bmax, glob);
    return (int)cudaGetLastError();
}

// scale::operand_frac for sat = sat_m * 2^sat_k (closed form).
static __device__ __forceinline__ unsigned fwdm_opf(unsigned long long m, unsigned sat_m, int sat_k) {
    if (m == 0) return 0;
    unsigned long long sat = (unsigned long long)sat_m << sat_k;
    if (m <= sat) return 0;
    unsigned f0 = (unsigned)(63 - __clzll((long long)m)) - (unsigned)(63 - __clzll((long long)sat));
    unsigned __int128 s = (unsigned __int128)sat << f0;
    return s >= (unsigned __int128)m ? f0 : f0 + 1;
}

// 2^-k in the field: inv2^k by square and multiply (k < 64).
static __device__ __forceinline__ uint64_t fwdm_pow2_neg(unsigned k) {
    uint64_t base = (GL_P + 1) / 2, r = 1;
    for (unsigned e = k; e != 0; e >>= 1) {
        if (e & 1) r = gl_mul(r, base);
        base = gl_mul(base, base);
    }
    return r;
}

// From the block maxima and glob[0]: fb[b] (u32 block frac), bexp[b] = -fb[b],
// bfac[b] = 2^-(tf - fb[b]); words[0] = tf, words[1] = min fb, words[2] = max fb
// (words[1] zeroed to 0xFFFFFFFF, words[0] and [2] to 0 by the caller).
static __global__ void fwdm_fb_kernel(const unsigned long long* __restrict__ bmax, long long nb,
                                      const unsigned long long* __restrict__ glob, unsigned sat_m, int sat_k,
                                      uint32_t* __restrict__ fb, int* __restrict__ bexp,
                                      uint64_t* __restrict__ bfac, unsigned* __restrict__ words) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    unsigned tf = fwdm_opf(glob[0], sat_m, sat_k);
    unsigned f = fwdm_opf(bmax[b], sat_m, sat_k);
    fb[b] = f;
    bexp[b] = -(int)f;
    bfac[b] = fwdm_pow2_neg(tf - f);
    atomicMin(&words[1], f);
    atomicMax(&words[2], f);
    if (b == 0) words[0] = tf;
}

extern "C" int zkml_1to1_fwdm_fb(const unsigned long long* bmax, long long nb, const unsigned long long* glob,
                                 unsigned sat_m, int sat_k, uint32_t* fb, int* bexp, uint64_t* bfac,
                                 unsigned* words, cudaStream_t st) {
    (void)cudaGetLastError();
    if (nb <= 0 || sat_k < 0 || sat_k > 30) return -20;
    long long grid = (nb + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_fb_kernel<<<(unsigned)grid, 256, 0, st>>>(bmax, nb, glob, sat_m, sat_k, fb, bexp, bfac, words);
    return (int)cudaGetLastError();
}

// ---- Constant-flow twins of the h-edge scan and frac kernels (private row) ----------------
// Same arguments and outputs as fwdm_hscan / fwdm_fb. The inputs v and bmax are Secret: they
// feed select and predicated ALU only (no branch, no secret address, no guarded memory op, no
// FLO/clz); loop bounds, grids and buffer sizes come from the public shape. Only
// tf and min fb (words[0..2], F and F_lo of the statement) cross to the host under
// WXREG-Y7; bmax, fb, bexp, bfac and words[2] stay on the device.
static __device__ __forceinline__ uint64_t fcf_sel(bool c, uint64_t a, uint64_t b) {
    uint64_t m = 0ull - (uint64_t)c;
    return (a & m) | (b & ~m);
}

// Bit length of x (0 for 0): 6 fixed select steps.
static __device__ __forceinline__ unsigned fcf_bitlen(unsigned long long x) {
    unsigned b = 0;
#pragma unroll
    for (int s = 32; s > 0; s >>= 1) {
        bool t = (x >> s) != 0ull;
        b += t ? (unsigned)s : 0u;
        x = fcf_sel(t, x >> s, x);
    }
    return b + (x != 0ull ? 1u : 0u);
}

// scale::operand_frac for sat = sat_m * 2^sat_k (sat_k in [0, 30]): bit-length difference
// plus one correction, all selects. When m > sat the shift sat << f0 stays below 2^64.
static __device__ __forceinline__ unsigned fcf_opf(unsigned long long m, unsigned sat_m, int sat_k) {
    unsigned long long sat = (unsigned long long)sat_m << sat_k;
    unsigned d = fcf_bitlen(m) - fcf_bitlen(sat);
    unsigned f0 = d & (0u - (unsigned)(m > sat));
    unsigned long long s64 = sat << f0;
    return f0 + (s64 < m ? 1u : 0u);
}

// 2^-k in the field for k < 128 (k <= 64 here): 7 fixed square and select steps.
static __device__ __forceinline__ uint64_t fcf_pow2_neg(unsigned k) {
    uint64_t base = (GL_P + 1) / 2, r = 1;
#pragma unroll
    for (int i = 0; i < 7; i++) {
        r = fcf_sel(((k >> i) & 1u) != 0u, gl_mul(r, base), r);
        base = gl_mul(base, base);
    }
    return r;
}

static __global__ void fwdm_hscan_cf_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                            unsigned long long* __restrict__ bmax,
                                            unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[FWDM_T];
    __shared__ unsigned long long so[FWDM_T];
    long long b = blockIdx.x;
    long long lo = b * block;
    long long hi = lo + block < n ? lo + block : n;
    unsigned long long mx = 0, orv = 0;
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        uint64_t t = gl_mul(v[i], p2);
        uint64_t mag = fcf_sel(t > (GL_P - 1) / 2, GL_P - t, t);
        mx = fcf_sel(mag > mx, mag, mx);
        orv |= mag;
    }
    sm[threadIdx.x] = mx;
    so[threadIdx.x] = orv;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            unsigned long long a = sm[threadIdx.x], c = sm[threadIdx.x + w];
            sm[threadIdx.x] = fcf_sel(c > a, c, a);
            so[threadIdx.x] |= so[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        bmax[b] = sm[0];
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

extern "C" int zkml_1to1_fwdm_hscan_cf(const uint64_t* v, long long n, uint64_t p2, long long block,
                                       unsigned long long* bmax, unsigned long long* glob, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0) return -20;
    long long nb = (n + block - 1) / block;
    if (nb > 2147483647LL) return -21;
    fwdm_hscan_cf_kernel<<<(unsigned)nb, FWDM_T, 0, st>>>(v, n, p2, block, bmax, glob);
    return (int)cudaGetLastError();
}

static __global__ void fwdm_fb_cf_kernel(const unsigned long long* __restrict__ bmax, long long nb,
                                         const unsigned long long* __restrict__ glob, unsigned sat_m, int sat_k,
                                         uint32_t* __restrict__ fb, int* __restrict__ bexp,
                                         uint64_t* __restrict__ bfac, unsigned* __restrict__ words) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    unsigned tf = fcf_opf(glob[0], sat_m, sat_k);
    unsigned f = fcf_opf(bmax[b], sat_m, sat_k);
    fb[b] = f;
    bexp[b] = -(int)f;
    bfac[b] = fcf_pow2_neg(tf - f);
    atomicMin(&words[1], f);
    atomicMax(&words[2], f);
    if (b == 0) words[0] = tf;
}

extern "C" int zkml_1to1_fwdm_fb_cf(const unsigned long long* bmax, long long nb, const unsigned long long* glob,
                                    unsigned sat_m, int sat_k, uint32_t* fb, int* bexp, uint64_t* bfac,
                                    unsigned* words, cudaStream_t st) {
    (void)cudaGetLastError();
    if (nb <= 0 || sat_m == 0 || sat_k < 0 || sat_k > 30) return -20;
    long long grid = (nb + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_fb_cf_kernel<<<(unsigned)grid, 256, 0, st>>>(bmax, nb, glob, sat_m, sat_k, fb, bexp, bfac, words);
    return (int)cudaGetLastError();
}

// Blocked fp8 cast: codes[i] and the re-embed table[code] * bfac[block]. A value
// with magnitude >= 2^62 writes i + 1 to *refuse (max wins; 0 = ok).
static __global__ void fwdm_castb_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                         const int* __restrict__ bexp, const uint64_t* __restrict__ bfac,
                                         const uint64_t* __restrict__ table, uint8_t* __restrict__ codes,
                                         uint64_t* __restrict__ out, unsigned* __restrict__ refuse, bool ocp) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long b = i / block;
    uint64_t t = gl_mul(v[i], p2);
    bool sign = t > (GL_P - 1) / 2;
    uint64_t mag = sign ? GL_P - t : t;
    unsigned c = 0;
    if (mag >= (1ULL << 62)) {
        atomicMax(refuse, (unsigned)(i + 1));
    } else {
        unsigned e = 0, m = 0;
        if (!fq_quantize(mag, bexp[b], ocp, e, m)) {
            c = ((sign ? 1u : 0u) << 7) | (e << FQ_MANT_BITS) | m;
        }
    }
    codes[i] = (uint8_t)c;
    out[i] = gl_mul(table[c], bfac[b]);
}

extern "C" int zkml_1to1_fwdm_castb(const uint64_t* v, long long n, uint64_t p2, long long block, const int* bexp,
                                    const uint64_t* bfac, const uint64_t* table, uint8_t* codes, uint64_t* out,
                                    unsigned* refuse, int fp8_grid, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0 || n >= 4294967295LL) return -20;
    if (fp8_grid != 0 && fp8_grid != 1) return -22;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_castb_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, block, bexp, bfac, table, codes, out, refuse,
                                                       fp8_grid == 1);
    return (int)cudaGetLastError();
}

// Operand spread words from the per-row opedge sums and maxima (lo, hi u64 pairs):
// words[0] = max over rows of the row L1 (lo), [1] = (hi), [2] = max |m| (lo), [3] = (hi);
// one block, fixed loop over rows.
static __global__ void fwdm_spread_kernel(const unsigned long long* __restrict__ sums,
                                          const unsigned long long* __restrict__ maxs, long long rows,
                                          unsigned long long* __restrict__ words) {
    __shared__ unsigned __int128 ss[256];
    __shared__ unsigned __int128 sm[256];
    unsigned __int128 s = 0, m = 0;
    for (long long r = threadIdx.x; r < rows; r += blockDim.x) {
        unsigned __int128 a = ((unsigned __int128)sums[2 * r + 1] << 64) | sums[2 * r];
        unsigned __int128 b = ((unsigned __int128)maxs[2 * r + 1] << 64) | maxs[2 * r];
        if (a > s) s = a;
        if (b > m) m = b;
    }
    ss[threadIdx.x] = s;
    sm[threadIdx.x] = m;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            if (ss[threadIdx.x + w] > ss[threadIdx.x]) ss[threadIdx.x] = ss[threadIdx.x + w];
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        words[0] = (unsigned long long)ss[0];
        words[1] = (unsigned long long)(ss[0] >> 64);
        words[2] = (unsigned long long)sm[0];
        words[3] = (unsigned long long)(sm[0] >> 64);
    }
}

extern "C" int zkml_1to1_fwdm_spread(const unsigned long long* sums, const unsigned long long* maxs, long long rows,
                                     unsigned long long* words, cudaStream_t st) {
    (void)cudaGetLastError();
    if (rows <= 0) return -20;
    fwdm_spread_kernel<<<1, 256, 0, st>>>(sums, maxs, rows, words);
    return (int)cudaGetLastError();
}

// Operand row L1 and max from the device codes; tensor frac tf = words[0] and
// operand frac of = (tf - words[1]) + kneg (the committed alphabet offset) are
// read from the fb kernel's words, so the launch needs no host value.
#define FWDM_OT 256
static __global__ void fwdm_opedge_kernel(const uint8_t* __restrict__ q, long long n,
                                          const uint32_t* __restrict__ fracs, long long block,
                                          const unsigned* __restrict__ words, int kneg, long long chunk,
                                          unsigned long long* __restrict__ sums,
                                          unsigned long long* __restrict__ maxs) {
    __shared__ u128 ss[FWDM_OT];
    __shared__ u128 sm[FWDM_OT];
    long long tf = (long long)words[0];
    long long of = tf - (long long)words[1] + (long long)kneg;
    long long r = blockIdx.x;
    long long lo = r * chunk;
    long long hi = lo + chunk < n ? lo + chunk : n;
    u128 s = 0, mx = 0;
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        unsigned b = q[i];
        unsigned ex = (b >> 3) & 15u, man = b & 7u;
        unsigned m = ex == 0 ? man : 8u + man;
        if (m != 0) {
            long long k = ex == 0 ? -9 : (long long)ex - 10;
            long long d = tf - (long long)fracs[i / block];
            long long e = of + k - d;
            unsigned sh = e > 0 ? (unsigned)(e & 127) : 0u;
            u128 mag = (u128)m << sh;
            s += mag;
            if (mag > mx) mx = mag;
        }
    }
    ss[threadIdx.x] = s;
    sm[threadIdx.x] = mx;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            ss[threadIdx.x] += ss[threadIdx.x + w];
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums[2 * r] = (unsigned long long)ss[0];
        sums[2 * r + 1] = (unsigned long long)(ss[0] >> 64);
        maxs[2 * r] = (unsigned long long)sm[0];
        maxs[2 * r + 1] = (unsigned long long)(sm[0] >> 64);
    }
}

extern "C" int zkml_1to1_fwdm_opedge(const uint8_t* q, long long n, const uint32_t* fracs, long long block,
                                     const unsigned* words, int kneg, long long chunk, long long rows,
                                     unsigned long long* sums, unsigned long long* maxs, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0 || chunk <= 0 || rows <= 0 || rows > 2147483647LL) return -20;
    if ((rows - 1) * chunk >= n || rows * chunk < n) return -21;
    fwdm_opedge_kernel<<<(unsigned)rows, FWDM_OT, 0, st>>>(q, n, fracs, block, words, kneg, chunk, sums, maxs);
    return (int)cudaGetLastError();
}

// The wall-7 bound: sp = spread words (row L1 lo, hi, max lo, hi); out[0] = row L1 bits,
// out[1] = max bits, out[2] = implied = row L1 bits + down_bits. *refuse = 1 when
// implied > budget (the pin panics there); 0 words untouched otherwise.
static __global__ void fwdm_bound_kernel(const unsigned long long* __restrict__ sp, unsigned down_bits,
                                         unsigned budget, unsigned* __restrict__ out,
                                         unsigned* __restrict__ refuse) {
    unsigned __int128 l1 = ((unsigned __int128)sp[1] << 64) | sp[0];
    unsigned __int128 mx = ((unsigned __int128)sp[3] << 64) | sp[2];
    unsigned lb = sp[1] ? 128u - (unsigned)__clzll((long long)sp[1]) : (sp[0] ? 64u - (unsigned)__clzll((long long)sp[0]) : 0u);
    unsigned mb = sp[3] ? 128u - (unsigned)__clzll((long long)sp[3]) : (sp[2] ? 64u - (unsigned)__clzll((long long)sp[2]) : 0u);
    (void)l1;
    (void)mx;
    out[0] = lb;
    out[1] = mb;
    out[2] = lb + down_bits;
    if (lb + down_bits > budget) atomicMax(refuse, 1u);
}

extern "C" int zkml_1to1_fwdm_bound(const unsigned long long* sp, unsigned down_bits, unsigned budget,
                                    unsigned* out, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_bound_kernel<<<1, 1, 0, st>>>(sp, down_bits, budget, out, refuse);
    return (int)cudaGetLastError();
}

// M8: the measured mantissa bits of the out buffer (red words: max, or) must not
// exceed the wall-7 bound (bound word) and the budget; *refuse = 1 otherwise.
static __global__ void fwdm_outchk_kernel(const unsigned long long* __restrict__ red, const unsigned* __restrict__ bound,
                                          unsigned budget, unsigned* __restrict__ bits_out,
                                          unsigned* __restrict__ refuse) {
    unsigned long long m = red[0] ? red[0] : 1ULL;
    unsigned bits = 64u - (unsigned)__clzll((long long)m);
    bits_out[0] = bits;
    if (bits > bound[2] || bits > budget) atomicMax(refuse, 1u);
}

extern "C" int zkml_1to1_fwdm_outchk(const unsigned long long* red, const unsigned* bound, unsigned budget,
                                     unsigned* bits_out, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_outchk_kernel<<<1, 1, 0, st>>>(red, bound, budget, bits_out, refuse);
    return (int)cudaGetLastError();
}

// out[i] = a[i] + b[i] in the field (residual adds; used by modules A and M).
static __global__ void fwdm_add_kernel(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, long long n,
                                       uint64_t* __restrict__ y) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = gl_add(a[i], b[i]);
}

extern "C" int zkml_1to1_fwdm_add(const uint64_t* a, const uint64_t* b, long long n, uint64_t* y, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_add_kernel<<<(unsigned)grid, 256, 0, st>>>(a, b, n, y);
    return (int)cudaGetLastError();
}

// Layer-start init of the h edge scratch: glob = 0, words = [0, 0xFFFFFFFF, 0].
static __global__ void fwdm_hinit_kernel(unsigned long long* glob, unsigned* words) {
    glob[0] = 0;
    glob[1] = 0;
    words[0] = 0;
    words[1] = 0xFFFFFFFFu;
    words[2] = 0;
}

extern "C" int zkml_1to1_fwdm_hinit(unsigned long long* glob, unsigned* words, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_hinit_kernel<<<1, 1, 0, st>>>(glob, words);
    return (int)cudaGetLastError();
}

// dst[i] = (u64)src[i]: publishes u32 words as scalar words.
static __global__ void fwdm_pub32_kernel(const unsigned* __restrict__ src, int n, unsigned long long* __restrict__ dst) {
    int i = threadIdx.x;
    if (i < n) dst[i] = (unsigned long long)src[i];
}

extern "C" int zkml_1to1_fwdm_pub32(const unsigned* src, int n, unsigned long long* dst, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || n > 1024) return -20;
    fwdm_pub32_kernel<<<1, 1024, 0, st>>>(src, n, dst);
    return (int)cudaGetLastError();
}

// *refuse = 1 when a[idx] != want (a declared public value checked on the device).
static __global__ void fwdm_chk_eq_kernel(const unsigned* __restrict__ a, int idx, unsigned want,
                                          unsigned* __restrict__ refuse) {
    if (a[idx] != want) atomicMax(refuse, 1u);
}

extern "C" int zkml_1to1_fwdm_chk_eq(const unsigned* a, int idx, unsigned want, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_chk_eq_kernel<<<1, 1, 0, st>>>(a, idx, want, refuse);
    return (int)cudaGetLastError();
}

// out buffer reduction at a frac read from the device: f = (tf - minfb) + kneg + s_down
// with tf, minfb = words[0], words[1]; red = (max, OR) of the centred magnitudes of
// out * 2^f (zeroed here by block 0 of a prior init kernel); words[6] = f.
static __global__ void fwdm_outinit_kernel(const unsigned* __restrict__ words, int kneg, unsigned s_down,
                                           unsigned long long* red, unsigned* wout) {
    red[0] = 0;
    red[1] = 0;
    wout[0] = words[0] - words[1] + (unsigned)kneg + s_down;
}

static __device__ __forceinline__ uint64_t fwdm_pow2_pos(unsigned k) {
    uint64_t base = 2, r = 1;
    for (unsigned e = k; e != 0; e >>= 1) {
        if (e & 1) r = gl_mul(r, base);
        base = gl_mul(base, base);
    }
    return r;
}

static __global__ void fwdm_redf_kernel(const uint64_t* __restrict__ v, long long n, const unsigned* __restrict__ wf,
                                        unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[FWDM_T];
    __shared__ unsigned long long so[FWDM_T];
    uint64_t p2 = fwdm_pow2_pos(wf[0]);
    unsigned long long mx = 0, orv = 0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint64_t t = gl_mul(v[i], p2);
        uint64_t mag = t > (GL_P - 1) / 2 ? GL_P - t : t;
        mx = mag > mx ? mag : mx;
        orv |= mag;
    }
    sm[threadIdx.x] = mx;
    so[threadIdx.x] = orv;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            if (sm[threadIdx.x + w] > sm[threadIdx.x]) sm[threadIdx.x] = sm[threadIdx.x + w];
            so[threadIdx.x] |= so[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

// words: the h edge words (u32 x 8); red: 2 u64 scratch; kneg = -K_MIN.
extern "C" int zkml_1to1_fwdm_outred(const uint64_t* out, long long n, unsigned* words, int kneg, unsigned s_down,
                                     unsigned long long* red, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    fwdm_outinit_kernel<<<1, 1, 0, st>>>(words, kneg, s_down, red, words + 6);
    long long want = (n + FWDM_T * 8 - 1) / (FWDM_T * 8);
    unsigned grid = (unsigned)(want < 1 ? 1 : (want > 4096 ? 4096 : want));
    fwdm_redf_kernel<<<grid, FWDM_T, 0, st>>>(out, n, words + 6, red);
    return (int)cudaGetLastError();
}

// Normed edge prep: from the (max, OR) reduction of the normed buffer: op_frac =
// operand_frac(max) -> bexp[0] = -op_frac, bfac[0] = 1 (a per-tensor cast is the
// blocked cast with 1 block); nw[0] = op_frac, nw[1] = mantissa bits of the buffer.
// *refuse = 1 when the bits exceed the budget (check_headroom).
static __global__ void fwdm_nprep_kernel(const unsigned long long* __restrict__ red, unsigned sat_m, int sat_k,
                                         unsigned budget, int* __restrict__ bexp, uint64_t* __restrict__ bfac,
                                         unsigned* __restrict__ nw, unsigned* __restrict__ refuse) {
    unsigned long long m = red[0];
    unsigned of = fwdm_opf(m, sat_m, sat_k);
    unsigned long long mm = m ? m : 1ULL;
    unsigned bits = 64u - (unsigned)__clzll((long long)mm);
    bexp[0] = -(int)of;
    bfac[0] = 1;
    nw[0] = of;
    nw[1] = bits;
    if (bits > budget) atomicMax(refuse, 1u);
}

extern "C" int zkml_1to1_fwdm_nprep(const unsigned long long* red, unsigned sat_m, int sat_k, unsigned budget,
                                    int* bexp, uint64_t* bfac, unsigned* nw, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    if (sat_k < 0 || sat_k > 30) return -20;
    fwdm_nprep_kernel<<<1, 1, 0, st>>>(red, sat_m, sat_k, budget, bexp, bfac, nw, refuse);
    return (int)cudaGetLastError();
}

// bad scratch (u64, init u64::MAX) -> refusal word (index + 1); and its init.
static __global__ void fwdm_bad_init_kernel(unsigned long long* bad) { bad[0] = 0xFFFFFFFFFFFFFFFFULL; }
static __global__ void fwdm_bad2refuse_kernel(const unsigned long long* __restrict__ bad, unsigned* __restrict__ refuse) {
    unsigned long long b = bad[0];
    if (b != 0xFFFFFFFFFFFFFFFFULL) atomicMax(refuse, (unsigned)(b + 1ULL));
}
extern "C" int zkml_1to1_fwdm_bad_init(unsigned long long* bad, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_bad_init_kernel<<<1, 1, 0, st>>>(bad);
    return (int)cudaGetLastError();
}
extern "C" int zkml_1to1_fwdm_bad2refuse(const unsigned long long* bad, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_bad2refuse_kernel<<<1, 1, 0, st>>>(bad, refuse);
    return (int)cudaGetLastError();
}

// x3 budget: from the (max, OR) of x3_wide at the analytic frac: tight frac as
// guard_budget; final = committed ? analytic : tight; words[0] = final frac,
// words[1] = bits at the tight frac. *refuse_budget = 1 when bits > budget;
// *refuse_frac = 1 when final != want.
static __global__ void fwdm_x3chk_kernel(const unsigned long long* __restrict__ red, unsigned analytic, int committed,
                                         unsigned want, unsigned budget, unsigned* __restrict__ words,
                                         unsigned* __restrict__ refuse_budget, unsigned* __restrict__ refuse_frac) {
    unsigned long long mx = red[0], orv = red[1];
    unsigned tight = 0, bits = 0;
    if (mx != 0) {
        unsigned need = 64u - (unsigned)__clzll((long long)mx);
        unsigned tz = orv ? (unsigned)__ffsll((long long)orv) - 1u : 64u;
        unsigned drop = tz < analytic ? tz : analytic;
        tight = analytic - drop;
        bits = need - drop;
    }
    unsigned fin = committed ? analytic : tight;
    words[0] = fin;
    words[1] = bits;
    if (bits > budget) atomicMax(refuse_budget, 1u);
    if (fin != want) atomicMax(refuse_frac, 1u);
}
extern "C" int zkml_1to1_fwdm_x3chk(const unsigned long long* red, unsigned analytic, int committed, unsigned want,
                                    unsigned budget, unsigned* words, unsigned* refuse_budget, unsigned* refuse_frac,
                                    cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_x3chk_kernel<<<1, 1, 0, st>>>(red, analytic, committed, want, budget, words, refuse_budget, refuse_frac);
    return (int)cudaGetLastError();
}

// out[i] = a[i] * b[i] in the field (the Hadamard product silu .* up).
static __global__ void fwdm_mul_kernel(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, long long n,
                                       uint64_t* __restrict__ y) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = gl_mul(a[i], b[i]);
}

extern "C" int zkml_1to1_fwdm_mul(const uint64_t* a, const uint64_t* b, long long n, uint64_t* y, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_mul_kernel<<<(unsigned)grid, 256, 0, st>>>(a, b, n, y);
    return (int)cudaGetLastError();
}

// Non-saturable bound (spec T-5): the centred magnitude of v * p2 must not exceed
// sat_m * 2^(sat_k + f). The failing index + 1 goes to *refuse (max wins).
static __global__ void fwdm_nonsat_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, unsigned sat_m,
                                          unsigned sh, unsigned* __restrict__ refuse) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t t = gl_mul(v[i], p2);
    uint64_t mag = t > (GL_P - 1) / 2 ? GL_P - t : t;
    if ((unsigned __int128)mag > ((unsigned __int128)sat_m << sh)) atomicMax(refuse, (unsigned)(i + 1));
}

extern "C" int zkml_1to1_fwdm_nonsat(const uint64_t* v, long long n, uint64_t p2, unsigned sat_m, unsigned sh,
                                     unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || n >= 4294967295LL || sh > 100) return -20;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_nonsat_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, sat_m, sh, refuse);
    return (int)cudaGetLastError();
}

// ---- W5_FWD_HEDGE constant-flow twins (DEC-62: branch 0, index 0, guard 0, varlat 0) ----
// Every helper below uses fixed mask-select steps only: no secret branch, no table lookup,
// no FLO/BREV/clz/ffs, no guarded memory or collective op.

static __device__ __forceinline__ uint64_t fcf_msk(bool c) { return 0ULL - (uint64_t)c; }

// Leading zeros of x (x != 0): 6 fixed mask-select steps, no FLO.
static __device__ __forceinline__ uint32_t fcf_clz64(uint64_t x) {
    uint32_t n = 0;
#pragma unroll
    for (uint32_t s = 32; s >= 1; s >>= 1) {
        const uint32_t z = (uint32_t)fcf_msk((x >> (64u - s)) == 0ULL);
        n += z & s;
        x <<= (s & z);
    }
    return n;
}

// Trailing zeros of x (64 for 0): 6 fixed mask-select steps, no FLO/BREV.
static __device__ __forceinline__ unsigned fcf_ctz64(unsigned long long x) {
    unsigned n = 0;
#pragma unroll
    for (unsigned s = 32; s >= 1; s >>= 1) {
        unsigned long long mask = (1ULL << s) - 1ULL;
        bool z = (x & mask) == 0ULL;
        n += z ? s : 0u;
        x = fcf_sel(z, x >> s, x);
    }
    return n + (x == 0ULL ? 1u : 0u);
}

// Bit length of a 128-bit unsigned integer (lo, hi) with no FLO.
static __device__ __forceinline__ unsigned fcf_bitlen128(unsigned long long lo, unsigned long long hi) {
    unsigned bl_hi = 64u + fcf_bitlen(hi);
    unsigned bl_lo = fcf_bitlen(lo);
    return (unsigned)fcf_sel(hi != 0ULL, bl_hi, bl_lo);
}

// Round-up bit of (q, rem) against half = 2^(sh-1): ties to even or away.
static __device__ __forceinline__ uint64_t fcf_up(uint64_t q, uint64_t rem, uint64_t half, int ties_even) {
    const bool gt = rem > half, eq = rem == half;
    return ties_even ? (uint64_t)(gt | (eq & ((q & 1ULL) != 0ULL))) : (uint64_t)(gt | eq);
}

// 2^k mod GL_P for k in [-133, 121]: 2^96 = -1, 2^64 = 2^32 - 1 (mod p); mask-select only.
static __device__ __forceinline__ uint64_t fcf_pow2_signed(int k) {
    uint32_t j = (uint32_t)(k + 192);
    j -= 192u & (uint32_t)fcf_msk(j >= 192u);
    const uint32_t neg = (uint32_t)fcf_msk(j >= 96u);
    const uint32_t j2 = j - (96u & neg);
    const uint64_t v1 = 1ULL << (j2 & 63u);
    const uint64_t lo = fcf_msk(j2 < 64u);
    const uint64_t r = (lo & v1) | (~lo & (v1 * 0xFFFFFFFFULL));
    const uint64_t ng = (uint64_t)neg | ((uint64_t)neg << 32);
    return (ng & (GL_P - r)) | (~ng & r);
}

// Field image of packed E4M3 FP8 code b (bias 7, mant 3, exp 4); no table lookup.
static __device__ __forceinline__ uint64_t fcf_embed_fp8(unsigned b) {
    const unsigned e = (b >> 3) & 15u;
    const unsigned m = b & 7u;
    const unsigned en = (unsigned)fcf_msk(e != 0u);
    const uint64_t M = (uint64_t)(m | (8u & en));
    const int k = (int)((e & en) | (1u & ~en)) - 10;
    const uint64_t v = gl_mul(M, fcf_pow2_signed(k));
    const uint64_t ng = fcf_msk((((b >> 7) & 1u) != 0u) & (v != 0ULL));
    return (ng & (GL_P - v)) | (~ng & v);
}

// Constant-flow E4M3 FP8 quantize of (sign, mag < 2^62) at 2^(-f), secret in both mag and f.
// ocp = 1: OCP E4M3 (max 448, ties-to-even); ocp = 0: Pierre480 (max 480, ties-away).
static __device__ __forceinline__ unsigned fcf_code_fp8(uint64_t mag, uint64_t sign, uint32_t f, int ocp) {
    const uint32_t lz = fcf_clz64(mag | 1ULL);
    const int l = 63 - (int)lz;
    const int top = l - (int)f;
    const uint64_t zero = fcf_msk(mag == 0ULL);
    const uint64_t sat_m = ocp ? 14ULL : 15ULL;
    const uint64_t max_mant = ocp ? 6ULL : 7ULL;
    const uint32_t sh_sat = (5u + f) & 63u;
    const uint64_t thr = sat_m << sh_sat;
    const uint64_t sat0 = fcf_msk(f <= 53u) & fcf_msk(mag >= thr);
    // Normal arm (mb = 3, bias = 7, max_exp = 15)
    const uint64_t fn = (mag << lz) << 1;
    const uint64_t mt = fn >> 61;
    const uint64_t rem = fn & ((1ULL << 61) - 1ULL);
    const uint64_t mn = mt + fcf_up(mt, rem, 1ULL << 60, ocp);
    const uint64_t carry = fcf_msk((mn >> 3) != 0ULL);
    const int ef = top + 7 + (int)(carry & 1ULL);
    const uint64_t sat1 = carry & fcf_msk(ef > 15);
    uint64_t en = (uint64_t)(unsigned)ef;
    uint64_t mf = mn & ~carry;
    // Subnormal arm: se = 9 - f; constant-flow across f <= 9 and f > 9
    const uint64_t ms_a = mag << ((9u - f) & 63u);
    const uint32_t sh = f - 9u;
    const uint32_t sh6 = sh & 63u;
    const uint32_t shm1 = (sh - 1u) & 63u;
    const uint64_t q = mag >> sh6;
    const uint64_t r = mag & ((1ULL << sh6) - 1ULL);
    const uint64_t h = 1ULL << shm1;
    const uint64_t ms_b = fcf_sel(sh < 63u, q + fcf_up(q, r, h, ocp), 0ULL);
    const uint64_t ms = fcf_sel(f <= 9u, ms_a, ms_b);
    const uint64_t c1 = fcf_msk((ms >> 3) != 0ULL);
    const uint64_t sb = fcf_msk(top <= -7);
    const uint64_t es = c1 & 1ULL;
    const uint64_t mss = ms & ~c1 & 7ULL;
    en = (sb & es) | (~sb & en);
    mf = (sb & mss) | (~sb & mf);
    const uint64_t sat = sat0 | sat1;
    en = (sat & 15ULL) | (~sat & en);
    mf = (sat & max_mant) | (~sat & mf);
    const uint64_t pack = (en << 3) | mf;
    const uint64_t sg = sign << 7;
    return (unsigned)(~zero & (pack | sg));
}

// Constant-flow guard_budget check on h from glob = (max_all, or_all).
static __global__ void fwdm_hchk_cf_kernel(const unsigned long long* __restrict__ glob, unsigned analytic,
                                           unsigned budget, unsigned* __restrict__ refuse) {
    unsigned long long mx = glob[0], orv = glob[1];
    unsigned need = fcf_bitlen(mx);
    unsigned tz = fcf_ctz64(orv);
    unsigned drop = (unsigned)fcf_sel(tz < analytic, tz, analytic);
    bool nz = mx != 0ULL;
    unsigned bits = (unsigned)fcf_sel(nz, need, 0u) - (unsigned)fcf_sel(nz, drop, 0u);
    atomicMax(refuse, (unsigned)fcf_sel(bits > budget, 1u, 0u));
}

extern "C" int zkml_1to1_fwdm_hchk_cf(const unsigned long long* glob, unsigned analytic, unsigned budget,
                                      unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_hchk_cf_kernel<<<1, 1, 0, st>>>(glob, analytic, budget, refuse);
    return (int)cudaGetLastError();
}

// Constant-flow blocked FP8 cast: no table lookup, no secret branch, warp-reduced refusal.
static __global__ void fwdm_castb_cf_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2, long long block,
                                            const uint32_t* __restrict__ fb, const uint64_t* __restrict__ bfac,
                                            uint8_t* __restrict__ codes, uint64_t* __restrict__ out,
                                            unsigned* __restrict__ refuse, int ocp) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool in = i < n;
    const long long idx = in ? i : (n - 1);
    const long long b = idx / block;
    const uint64_t t = gl_mul(v[idx], p2);
    const uint64_t sg = fcf_msk(t > (GL_P - 1) / 2);
    const uint64_t mag = (sg & (GL_P - t)) | (~sg & t);
    const uint64_t big = fcf_msk(mag >= (1ULL << 62));
    const uint32_t f = fb[b];
    const unsigned c = fcf_code_fp8(mag & ~big, sg & 1ULL, f, ocp);
    const uint64_t re = gl_mul(fcf_embed_fp8(c), bfac[b]);
    if (in) {
        if (codes != nullptr) codes[i] = (uint8_t)c;
        out[i] = re;
    }
    uint32_t w = (uint32_t)fcf_sel((big != 0ULL) & in, 1ULL, 0ULL);
    for (unsigned d = 16; d >= 1; d >>= 1) {
        uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, w, d);
        w = (uint32_t)fcf_sel(o > w, o, w);
    }
    if ((threadIdx.x & 31) == 0) atomicMax(refuse, w);
}

extern "C" int zkml_1to1_fwdm_castb_cf(const uint64_t* v, long long n, uint64_t p2, long long block,
                                       const uint32_t* fb, const uint64_t* bfac, uint8_t* codes, uint64_t* out,
                                       unsigned* refuse, int fp8_grid, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0 || n >= 4294967295LL) return -20;
    if (fp8_grid != 0 && fp8_grid != 1) return -22;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_castb_cf_kernel<<<(unsigned)grid, 256, 0, st>>>(v, n, p2, block, fb, bfac, codes, out, refuse, fp8_grid);
    return (int)cudaGetLastError();
}

// Constant-flow row L1 sums and maxima from device FP8 codes and block fracs.
static __global__ void fwdm_opedge_cf_kernel(const uint8_t* __restrict__ q, long long n,
                                             const uint32_t* __restrict__ fracs, long long block,
                                             const unsigned* __restrict__ words, int kneg, long long chunk,
                                             unsigned long long* __restrict__ sums,
                                             unsigned long long* __restrict__ maxs) {
    __shared__ unsigned long long ss_lo[FWDM_OT];
    __shared__ unsigned long long ss_hi[FWDM_OT];
    __shared__ unsigned long long sm_lo[FWDM_OT];
    __shared__ unsigned long long sm_hi[FWDM_OT];
    long long tf = (long long)words[0];
    long long of = tf - (long long)words[1] + (long long)kneg;
    long long r = blockIdx.x;
    long long lo = r * chunk;
    long long hi = lo + chunk < n ? lo + chunk : n;
    unsigned long long s_lo = 0, s_hi = 0, mx_lo = 0, mx_hi = 0;
#pragma unroll 1
    for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        unsigned b = q[i];
        unsigned ex = (b >> 3) & 15u, man = b & 7u;
        uint64_t m = fcf_sel(ex == 0u, (uint64_t)man, (uint64_t)(8u + man));
        long long k = (long long)fcf_sel(ex == 0u, (uint64_t)(-9LL), (uint64_t)((long long)ex - 10LL));
        long long d = tf - (long long)fracs[i / block];
        long long e = of + k - d;
        uint32_t sh = (uint32_t)fcf_sel(e > 0, (uint64_t)(e & 127), 0ULL);
        uint32_t s6 = sh & 63u;
        bool hi_half = sh >= 64u;
        uint64_t lo_a = m << s6;
        uint64_t hi_a = fcf_sel(s6 != 0u, (m >> 1) >> (63u - s6), 0ULL);
        uint64_t hi_b = m << s6;
        uint64_t mag_lo = fcf_sel(hi_half, 0ULL, lo_a);
        uint64_t mag_hi = fcf_sel(hi_half, hi_b, hi_a);
        uint64_t nlo = s_lo + mag_lo;
        uint64_t cy = (uint64_t)(nlo < s_lo);
        s_lo = nlo;
        s_hi = s_hi + mag_hi + cy;
        bool gt = (mag_hi > mx_hi) | ((mag_hi == mx_hi) & (mag_lo > mx_lo));
        mx_lo = fcf_sel(gt, mag_lo, mx_lo);
        mx_hi = fcf_sel(gt, mag_hi, mx_hi);
    }
    ss_lo[threadIdx.x] = s_lo;
    ss_hi[threadIdx.x] = s_hi;
    sm_lo[threadIdx.x] = mx_lo;
    sm_hi[threadIdx.x] = mx_hi;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            unsigned long long alo = ss_lo[threadIdx.x], ahi = ss_hi[threadIdx.x];
            unsigned long long blo = ss_lo[threadIdx.x + w], bhi = ss_hi[threadIdx.x + w];
            unsigned long long nlo = alo + blo;
            ss_lo[threadIdx.x] = nlo;
            ss_hi[threadIdx.x] = ahi + bhi + (unsigned long long)(nlo < alo);
            unsigned long long mlo = sm_lo[threadIdx.x], mhi = sm_hi[threadIdx.x];
            unsigned long long clo = sm_lo[threadIdx.x + w], chi = sm_hi[threadIdx.x + w];
            bool gt = (chi > mhi) | ((chi == mhi) & (clo > mlo));
            sm_lo[threadIdx.x] = fcf_sel(gt, clo, mlo);
            sm_hi[threadIdx.x] = fcf_sel(gt, chi, mhi);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums[2 * r] = ss_lo[0];
        sums[2 * r + 1] = ss_hi[0];
        maxs[2 * r] = sm_lo[0];
        maxs[2 * r + 1] = sm_hi[0];
    }
}

extern "C" int zkml_1to1_fwdm_opedge_cf(const uint8_t* q, long long n, const uint32_t* fracs, long long block,
                                        const unsigned* words, int kneg, long long chunk, long long rows,
                                        unsigned long long* sums, unsigned long long* maxs, cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0 || block <= 0 || chunk <= 0 || rows <= 0 || rows > 2147483647LL) return -20;
    if ((rows - 1) * chunk >= n || rows * chunk < n) return -21;
    fwdm_opedge_cf_kernel<<<(unsigned)rows, FWDM_OT, 0, st>>>(q, n, fracs, block, words, kneg, chunk, sums, maxs);
    return (int)cudaGetLastError();
}

// Constant-flow max over rows of (sums, maxs) into 4 u64 words.
static __global__ void fwdm_spread_cf_kernel(const unsigned long long* __restrict__ sums,
                                             const unsigned long long* __restrict__ maxs, long long rows,
                                             unsigned long long* __restrict__ words) {
    __shared__ unsigned long long ss_lo[256];
    __shared__ unsigned long long ss_hi[256];
    __shared__ unsigned long long sm_lo[256];
    __shared__ unsigned long long sm_hi[256];
    unsigned long long s_lo = 0, s_hi = 0, m_lo = 0, m_hi = 0;
    for (long long r = threadIdx.x; r < rows; r += blockDim.x) {
        unsigned long long alo = sums[2 * r], ahi = sums[2 * r + 1];
        bool gs = (ahi > s_hi) | ((ahi == s_hi) & (alo > s_lo));
        s_lo = fcf_sel(gs, alo, s_lo);
        s_hi = fcf_sel(gs, ahi, s_hi);
        unsigned long long blo = maxs[2 * r], bhi = maxs[2 * r + 1];
        bool gm = (bhi > m_hi) | ((bhi == m_hi) & (blo > m_lo));
        m_lo = fcf_sel(gm, blo, m_lo);
        m_hi = fcf_sel(gm, bhi, m_hi);
    }
    ss_lo[threadIdx.x] = s_lo;
    ss_hi[threadIdx.x] = s_hi;
    sm_lo[threadIdx.x] = m_lo;
    sm_hi[threadIdx.x] = m_hi;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            unsigned long long alo = ss_lo[threadIdx.x], ahi = ss_hi[threadIdx.x];
            unsigned long long blo = ss_lo[threadIdx.x + w], bhi = ss_hi[threadIdx.x + w];
            bool gs = (bhi > ahi) | ((bhi == ahi) & (blo > alo));
            ss_lo[threadIdx.x] = fcf_sel(gs, blo, alo);
            ss_hi[threadIdx.x] = fcf_sel(gs, bhi, ahi);
            unsigned long long mlo = sm_lo[threadIdx.x], mhi = sm_hi[threadIdx.x];
            unsigned long long clo = sm_lo[threadIdx.x + w], chi = sm_hi[threadIdx.x + w];
            bool gm = (chi > mhi) | ((chi == mhi) & (clo > mlo));
            sm_lo[threadIdx.x] = fcf_sel(gm, clo, mlo);
            sm_hi[threadIdx.x] = fcf_sel(gm, chi, mhi);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        words[0] = ss_lo[0];
        words[1] = ss_hi[0];
        words[2] = sm_lo[0];
        words[3] = sm_hi[0];
    }
}

extern "C" int zkml_1to1_fwdm_spread_cf(const unsigned long long* sums, const unsigned long long* maxs, long long rows,
                                        unsigned long long* words, cudaStream_t st) {
    (void)cudaGetLastError();
    if (rows <= 0) return -20;
    fwdm_spread_cf_kernel<<<1, 256, 0, st>>>(sums, maxs, rows, words);
    return (int)cudaGetLastError();
}

// Constant-flow wall-7 bound from spread words: out = [row_l1_bits, max_bits, implied].
static __global__ void fwdm_bound_cf_kernel(const unsigned long long* __restrict__ sp, unsigned down_bits,
                                            unsigned budget, unsigned* __restrict__ out,
                                            unsigned* __restrict__ refuse) {
    unsigned lb = fcf_bitlen128(sp[0], sp[1]);
    unsigned mb = fcf_bitlen128(sp[2], sp[3]);
    unsigned implied = lb + down_bits;
    out[0] = lb;
    out[1] = mb;
    out[2] = implied;
    atomicMax(refuse, (unsigned)fcf_sel(implied > budget, 1u, 0u));
}

extern "C" int zkml_1to1_fwdm_bound_cf(const unsigned long long* sp, unsigned down_bits, unsigned budget,
                                       unsigned* out, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_bound_cf_kernel<<<1, 1, 0, st>>>(sp, down_bits, budget, out, refuse);
    return (int)cudaGetLastError();
}

// Constant-flow (max, OR) reduction of centred |v[i] * p2| into glob[0..2].
static __global__ void fwdm_red_cf_kernel(const uint64_t* __restrict__ v, long long n, uint64_t p2,
                                          unsigned long long* __restrict__ glob) {
    __shared__ unsigned long long sm[256];
    __shared__ unsigned long long so[256];
    unsigned long long mx = 0, orv = 0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        uint64_t t = gl_mul(v[i], p2);
        uint64_t mag = fcf_sel(t > (GL_P - 1) / 2, GL_P - t, t);
        mx = fcf_sel(mag > mx, mag, mx);
        orv |= mag;
    }
    sm[threadIdx.x] = mx;
    so[threadIdx.x] = orv;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            unsigned long long a = sm[threadIdx.x], c = sm[threadIdx.x + w];
            sm[threadIdx.x] = fcf_sel(c > a, c, a);
            so[threadIdx.x] |= so[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(&glob[0], sm[0]);
        atomicOr(&glob[1], so[0]);
    }
}

extern "C" int zkml_1to1_fwdm_red_cf(const uint64_t* v, long long n, uint64_t p2, unsigned long long* glob,
                                     cudaStream_t st) {
    (void)cudaGetLastError();
    if (n <= 0) return -20;
    long long want = (n + 256 * 8 - 1) / (256 * 8);
    unsigned grid = (unsigned)(want < 1 ? 1 : (want > 4096 ? 4096 : want));
    fwdm_red_cf_kernel<<<grid, 256, 0, st>>>(v, n, p2, glob);
    return (int)cudaGetLastError();
}

// Constant-flow wall-7 outbits check: bit 1 exceeds bound[2], bit 2 exceeds budget.
static __global__ void fwdm_outchk_cf_kernel(const unsigned long long* __restrict__ red,
                                             const unsigned* __restrict__ bound, unsigned budget,
                                             unsigned* __restrict__ refuse) {
    unsigned long long m = fcf_sel(red[0] != 0ULL, red[0], 1ULL);
    unsigned bits = fcf_bitlen(m);
    unsigned bad = (unsigned)fcf_sel(bits > bound[2], 1u, 0u) | (unsigned)fcf_sel(bits > budget, 2u, 0u);
    atomicOr(refuse, bad);
}

extern "C" int zkml_1to1_fwdm_outchk_cf(const unsigned long long* red, const unsigned* bound, unsigned budget,
                                        unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_outchk_cf_kernel<<<1, 1, 0, st>>>(red, bound, budget, refuse);
    return (int)cudaGetLastError();
}

// Constant-flow normed-edge prep: op_out[0] = op_frac (public ledger scalar); *refuse = 1 if bits > budget.
static __global__ void fwdm_nprep_cf_kernel(const unsigned long long* __restrict__ red, unsigned sat_m, int sat_k,
                                            unsigned budget, unsigned* __restrict__ op_out,
                                            unsigned* __restrict__ refuse) {
    unsigned long long m = red[0];
    unsigned of = fcf_opf(m, sat_m, sat_k);
    unsigned bits = fcf_bitlen(fcf_sel(m != 0ULL, m, 1ULL));
    op_out[0] = of;
    atomicMax(refuse, (unsigned)fcf_sel(bits > budget, 1u, 0u));
}

extern "C" int zkml_1to1_fwdm_nprep_cf(const unsigned long long* red, unsigned sat_m, int sat_k, unsigned budget,
                                       unsigned* op_out, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    if (sat_m == 0 || sat_k < 0 || sat_k > 30) return -20;
    fwdm_nprep_cf_kernel<<<1, 1, 0, st>>>(red, sat_m, sat_k, budget, op_out, refuse);
    return (int)cudaGetLastError();
}

// Constant-flow x3 guard_budget + bf16_cast_committed frac: frac_out[0] = fin_frac (public ledger scalar).
static __global__ void fwdm_x3chk_cf_kernel(const unsigned long long* __restrict__ red, unsigned analytic,
                                            int committed, unsigned budget, unsigned* __restrict__ frac_out,
                                            unsigned* __restrict__ refuse) {
    unsigned long long mx = red[0], orv = red[1];
    unsigned need = fcf_bitlen(mx);
    unsigned tz = fcf_ctz64(orv);
    unsigned drop = (unsigned)fcf_sel(tz < analytic, tz, analytic);
    bool nz = mx != 0ULL;
    unsigned tight = (unsigned)fcf_sel(nz, analytic - drop, 0u);
    unsigned bits = (unsigned)fcf_sel(nz, need, 0u) - (unsigned)fcf_sel(nz, drop, 0u);
    unsigned fin = (unsigned)fcf_sel(committed != 0, analytic, tight);
    frac_out[0] = fin;
    atomicMax(refuse, (unsigned)fcf_sel(bits > budget, 1u, 0u));
}

extern "C" int zkml_1to1_fwdm_x3chk_cf(const unsigned long long* red, unsigned analytic, int committed, unsigned budget,
                                       unsigned* frac_out, unsigned* refuse, cudaStream_t st) {
    (void)cudaGetLastError();
    fwdm_x3chk_cf_kernel<<<1, 1, 0, st>>>(red, analytic, committed, budget, frac_out, refuse);
    return (int)cudaGetLastError();
}

// Constant-flow head-domain attention requant directly from resident field av (gl64) and row sums (u64).
// Same bounds and rounding as fwd5_req_kernel: |av| < 2^50, 1 <= d < 2^62, up < 64, |q| < 2^64.
#define FCF_REQ_AV_LOG2 50
#define FCF_REQ_ERR_AV 1u
#define FCF_REQ_ERR_DEN 2u
#define FCF_REQ_ERR_QWIDE 4u

static __global__ void fwdm_av_req_cf_kernel(const uint64_t* __restrict__ av_gl, uint64_t p2,
                                             const uint64_t* __restrict__ den, long long total, long long cols, int up,
                                             uint64_t inv2, uint64_t* __restrict__ quot, uint64_t* __restrict__ qmag_o,
                                             uint64_t* __restrict__ rmag_o, uint64_t* __restrict__ flg_o,
                                             uint32_t* __restrict__ err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    bool live = i < total;
    uint32_t bad = 0;
    if (live) {
        uint64_t t = gl_mul(av_gl[i], p2);
        bool neg = t > (GL_P - 1) / 2;
        uint64_t m = fcf_sel(neg, GL_P - t, t);
        uint64_t d = den[i / cols];
        bool av_bad = m >= (1ULL << FCF_REQ_AV_LOG2);
        bool d_bad = (d == 0ULL) | (d >= (1ULL << 62));
        bad |= av_bad ? FCF_REQ_ERR_AV : 0u;
        bad |= d_bad ? FCF_REQ_ERR_DEN : 0u;
        m &= ~fcf_msk(av_bad);
        d = (d & ~fcf_msk(d_bad)) | (1ULL & fcf_msk(d_bad));
        uint64_t nl = m << up;
        uint64_t nh = (m >> 1) >> (63 - up);
        uint64_t ql = 0, qh = 0, r = 0;
        const int nb = FCF_REQ_AV_LOG2 + up;
        for (int b = nb - 1; b >= 0; --b) {
            uint64_t bit = b >= 64 ? ((nh >> (b - 64)) & 1ULL) : ((nl >> b) & 1ULL);
            r = (r << 1) | bit;
            uint64_t ge = (uint64_t)(r >= d);
            r -= d & fcf_msk(ge != 0ULL);
            uint64_t sl = ge << (b & 63);
            ql |= (b < 64) ? sl : 0ULL;
            qh |= (b >= 64) ? sl : 0ULL;
        }
        uint64_t rnd = (uint64_t)((r << 1) > d);
        uint64_t ql1 = ql + rnd;
        uint64_t qh1 = qh + (uint64_t)(ql1 < ql);
        bad |= (qh1 != 0ULL) ? FCF_REQ_ERR_QWIDE : 0u;
        uint64_t qm = ql1;
        bool qz = qm == 0ULL;
        bool qsign = neg & !qz;
        uint64_t rk = 0ULL - rnd;
        uint64_t rm = ((d - r) & rk) | (r & ~rk);
        bool rem_neg = (bool)((rnd & (uint64_t)!neg) | ((rnd ^ 1ULL) & (uint64_t)(neg & (r != 0ULL))));
        uint64_t qc = qm - (GL_P & fcf_msk(qm >= GL_P));
        uint64_t pr = gl_mul(qc, inv2);
        uint64_t sk = fcf_msk(qsign & (pr != 0ULL));
        uint64_t out = ((GL_P - pr) & sk) | (pr & ~sk);
        quot[i] = out;
        if (qmag_o != nullptr) {
            qmag_o[i] = qm;
            rmag_o[i] = rm;
            flg_o[i] = (uint64_t)((qsign ? 1 : 0) | (rem_neg ? 2 : 0));
        }
    }
    for (int k = 16; k > 0; k >>= 1) bad |= __shfl_xor_sync(0xffffffffu, bad, k);
    if ((threadIdx.x & 31) == 0) atomicOr(err, bad);
}

extern "C" int zkml_1to1_fwdm_av_req_cf(const uint64_t* av_gl, uint64_t p2, const uint64_t* den, long long rows,
                                        long long cols, int up, uint64_t inv2, uint32_t* err, uint64_t* quot,
                                        uint64_t* qmag, uint64_t* rmag, uint64_t* flg, cudaStream_t st) {
    (void)cudaGetLastError();
    if (rows <= 0 || cols <= 0) return -20;
    if (up < 0 || up > 63) return -22;
    if (inv2 >= GL_P) return -23;
    long long total = rows * cols;
    long long grid = (total + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_av_req_cf_kernel<<<(unsigned)grid, 256, 0, st>>>(av_gl, p2, den, total, cols, up, inv2, quot, qmag, rmag, flg,
                                                          err);
    return (int)cudaGetLastError();
}

// Constant-flow SiLU FP8 bin rank + 256-entry public table gather (DEC-62: 0/0/0/0).
// Matches zkml_reduction::resident::mlp::sound::silu_index bit-for-bit across all exp2 in [-4096, 4096].
static __global__ void fwdm_silu_gather_cf_kernel(const uint64_t* __restrict__ gate,
                                                  const uint64_t* __restrict__ tab, long long n, uint64_t p2,
                                                  int exp2, int frac_ok, int ocp, uint64_t* __restrict__ out) {
    __shared__ __align__(16) uint64_t stab[256];
    if (threadIdx.x < 256) {
        stab[threadIdx.x] = tab[threadIdx.x];
    }
    __syncthreads();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t t = gl_mul(gate[i], p2);
    const bool neg = t > (GL_P - 1) / 2;
    const uint64_t mag = fcf_sel(neg, GL_P - t, t);
    const uint64_t zero = fcf_msk(mag == 0ULL);
    const uint32_t lz = fcf_clz64(mag | 1ULL);
    const int l = 63 - (int)lz;
    const int top = l + exp2;
    const uint64_t norm = mag << lz;
    const uint64_t sat_m = ocp ? 14ULL : 15ULL;
    const uint64_t max_mant = ocp ? 6ULL : 7ULL;
    const uint64_t sat0 = fcf_msk(top > 8) | (fcf_msk(top == 8) & fcf_msk((norm >> 60) >= sat_m));
    // Normal arm (mb = 3, bias = 7, max_exp = 15)
    const uint64_t fn = norm << 1;
    const uint64_t mt = fn >> 61;
    const uint64_t rem = fn & ((1ULL << 61) - 1ULL);
    const uint64_t mn = mt + fcf_up(mt, rem, 1ULL << 60, ocp);
    const uint64_t carry = fcf_msk((mn >> 3) != 0ULL);
    const int ef = top + 7 + (int)(carry & 1ULL);
    const uint64_t sat1 = carry & fcf_msk(ef > 15);
    uint64_t en = (uint64_t)(unsigned)ef;
    uint64_t mf = mn & ~carry;
    // Subnormal arm: scaled_exp = exp2 + 9 (public scalar).
    const int se = exp2 + 9;
    uint64_t ms = 0ULL;
    if (se >= 0) {
        ms = mag << ((uint32_t)se & 63u);
    } else {
        const uint32_t sh = (uint32_t)(-se);
        if (sh < 63u) {
            const uint64_t q = mag >> sh;
            const uint64_t r = mag & ((1ULL << sh) - 1ULL);
            const uint64_t h = 1ULL << (sh - 1u);
            ms = q + fcf_up(q, r, h, ocp);
        }
    }
    const uint64_t c1 = fcf_msk((ms >> 3) != 0ULL);
    const uint64_t sb = fcf_msk(top <= -7);
    const uint64_t es = c1 & 1ULL;
    const uint64_t mss = ms & ~c1 & 7ULL;
    en = (sb & es) | (~sb & en);
    mf = (sb & mss) | (~sb & mf);
    const uint64_t sat = sat0 | sat1;
    en = (sat & 15ULL) | (~sat & en);
    mf = (sat & max_mant) | (~sat & mf);
    const uint64_t code = ((en & 15ULL) << 3) | (mf & 7ULL);
    const uint64_t ng = fcf_msk(neg);
    const uint64_t r_nz = (ng & (127ULL - code)) | (~ng & (128ULL + code));
    const uint64_t r_ok = (zero & 128ULL) | (~zero & r_nz);
    const uint64_t ok = fcf_msk((frac_ok != 0) & (mag < (1ULL << 62)));
    const uint64_t r_fb = (~ng) & 255ULL;
    const uint32_t rank = (uint32_t)((ok & r_ok) | (~ok & r_fb));
    // Constant-flow 256-entry select over shared table: 64 groups of 4 scalar accumulators (0 LDL/STL).
    const uint32_t dg = rank >> 2;
    const uint32_t dl = rank & 3u;
    uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;
#pragma unroll 4
    for (uint32_t g = 0u; g < 64u; ++g) {
        const uint64_t m = 0ULL - (uint64_t)(dg == g);
        a0 |= stab[(g << 2) + 0u] & m;
        a1 |= stab[(g << 2) + 1u] & m;
        a2 |= stab[(g << 2) + 2u] & m;
        a3 |= stab[(g << 2) + 3u] & m;
    }
    const uint64_t m0 = 0ULL - (uint64_t)(dl & 1u);
    const uint64_t b0 = (a1 & m0) | (a0 & ~m0);
    const uint64_t b1 = (a3 & m0) | (a2 & ~m0);
    const uint64_t m1 = 0ULL - (uint64_t)((dl >> 1) & 1u);
    out[i] = (b1 & m1) | (b0 & ~m1);
}

extern "C" int zkml_1to1_fwdm_silu_gather_cf(const uint64_t* gate, const uint64_t* tab, long long n, uint64_t p2,
                                             int exp2, int frac_ok, int fp8_grid, uint64_t* out, cudaStream_t st) {
    (void)cudaGetLastError();
    if (!gate || !tab || !out || n <= 0) return -20;
    if (fp8_grid != 0 && fp8_grid != 1) return -22;
    long long grid = (n + 255) / 256;
    if (grid > 2147483647LL) return -21;
    fwdm_silu_gather_cf_kernel<<<(unsigned)grid, 256, 0, st>>>(gate, tab, n, p2, exp2, frac_ok, fp8_grid, out);
    return (int)cudaGetLastError();
}

// Allocate n u64 words via cudaMalloc for GpuMatrix::from_device_secret ownership.
extern "C" int zkml_1to1_fwdm_alloc_u64(long long n, uint64_t** out) {
    (void)cudaGetLastError();
    if (!out || n <= 0) return -20;
    *out = nullptr;
    cudaError_t e = cudaMalloc(out, (size_t)n * sizeof(uint64_t));
    return (int)e;
}

