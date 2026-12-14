// FWD5 device requant: av (i64) and the row sums (u64) to the revealed cells
// (q, rem) and the field quotient q * inv2, with no host pass.
// Constant flow: the division runs a fixed 50 + up steps (public) and every
// choice is a select. A value outside the bound sets a bit of the refusal word.
#include <cstdint>
#include <cuda_runtime.h>
#include "../goldilocks.cuh"

#define F5_THREADS 256
#define F5_AV_LOG2 50                 // |av| < 2^50
#define F5_ERR_AV 1u                  // |av| >= 2^50
#define F5_ERR_DEN 2u                 // row sum 0 or >= 2^62
#define F5_ERR_QWIDE 4u               // |q| >= 2^64
#define F5_ERR_NONCANON 8u            // inv2 not canonical (host checks too)

__device__ __forceinline__ uint64_t f5_msk(bool c) { return 0ull - (uint64_t)c; }

static __global__ void fwd5_req_kernel(const int64_t* __restrict__ av, const uint64_t* __restrict__ den,
                                       long long total, long long cols, int up, uint64_t inv2,
                                       uint64_t* __restrict__ quot, uint64_t* __restrict__ qmag_o,
                                       uint64_t* __restrict__ rmag_o, uint64_t* __restrict__ flg_o,
                                       uint32_t* __restrict__ err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    bool live = i < total;
    uint32_t bad = 0;
    if (live) {
        int64_t v = av[i];
        uint64_t d = den[i / cols];
        bool neg = v < 0;
        uint64_t nm = f5_msk(neg);
        uint64_t m = ((0ull - (uint64_t)v) & nm) | ((uint64_t)v & ~nm);
        bool av_bad = m >= (1ull << F5_AV_LOG2);
        bool d_bad = (d == 0) | (d >= (1ull << 62));
        bad |= av_bad ? F5_ERR_AV : 0u;
        bad |= d_bad ? F5_ERR_DEN : 0u;
        // Neutral operands on a bad lane: the lane still runs the same steps.
        m &= ~f5_msk(av_bad);
        d = (d & ~f5_msk(d_bad)) | (1ull & f5_msk(d_bad));
        // N = m * 2^up as (nh, nl); restoring division by d, high bit first.
        uint64_t nl = m << up;
        uint64_t nh = (m >> 1) >> (63 - up);  // m >> (64 - up), 0 at up = 0
        uint64_t ql = 0, qh = 0, r = 0;
        const int nb = F5_AV_LOG2 + up;  // N < 2^nb
        for (int b = nb - 1; b >= 0; --b) {
            uint64_t bit = b >= 64 ? ((nh >> (b - 64)) & 1ull) : ((nl >> b) & 1ull);
            r = (r << 1) | bit;  // r < 2d < 2^63
            uint64_t ge = (uint64_t)(r >= d);
            r -= d & f5_msk(ge);
            uint64_t sl = ge << (b & 63);
            ql |= (b < 64) ? sl : 0ull;
            qh |= (b >= 64) ? sl : 0ull;
        }
        // Round to nearest, ties toward zero: up iff 2r > d.
        uint64_t rnd = (uint64_t)((r << 1) > d);
        uint64_t ql1 = ql + rnd;
        uint64_t qh1 = qh + (uint64_t)(ql1 < ql);
        bad |= (qh1 != 0) ? F5_ERR_QWIDE : 0u;
        uint64_t qm = ql1;
        bool qz = qm == 0;
        bool qsign = neg & !qz;
        // rem = sign(n) * (r - rnd * d): magnitude r or d - r.
        uint64_t rk = 0ull - rnd;
        uint64_t rm = ((d - r) & rk) | (r & ~rk);
        bool rem_neg = (bool)((rnd & (uint64_t)!neg) | ((rnd ^ 1ull) & (uint64_t)(neg & (r != 0))));
        // Field quotient: +-(qm mod p) * inv2.
        uint64_t qc = qm - (GL_P & f5_msk(qm >= GL_P));
        uint64_t pr = gl_mul(qc, inv2);
        uint64_t sk = f5_msk(qsign & (pr != 0));
        uint64_t out = ((GL_P - pr) & sk) | (pr & ~sk);
        quot[i] = out;
        if (qmag_o != nullptr) {
            qmag_o[i] = qm;
            rmag_o[i] = rm;
            flg_o[i] = (uint64_t)((qsign ? 1 : 0) | (rem_neg ? 2 : 0));
        }
    }
    // One warp-wide OR, then one atomic per warp (refusal word only).
    for (int k = 16; k > 0; k >>= 1) bad |= __shfl_xor_sync(0xffffffffu, bad, k);
    if ((threadIdx.x & 31) == 0) atomicOr(err, bad);
}

// quot: new cudaMalloc of total u64 (the caller frees through zkml_gl2_free);
// cells (want_cells != 0): qmag, rmag and flg u64 (bit 0 q sign, bit 1 rem
// sign) per cell, new cudaMalloc (zkml_gl2_free). err: device u32 word the kernel ORs into.
extern "C" int zkml_1to1_fwd5_req(const int64_t* av, const uint64_t* den, long long rows, long long cols, int up,
                                  uint64_t inv2, int want_cells, uint32_t* err, uint64_t** quot,
                                  uint64_t** qmag, uint64_t** rmag, uint64_t** flg, cudaStream_t st) {
    (void)cudaGetLastError();
    *quot = nullptr;
    *qmag = nullptr;
    *rmag = nullptr;
    *flg = nullptr;
    if (rows <= 0 || cols <= 0) return -20;
    if (up < 0 || up > 63) return -22;
    if (inv2 >= GL_P) return -23;
    long long total = rows * cols;
    long long grid = (total + F5_THREADS - 1) / F5_THREADS;
    if (grid > 2147483647LL) return -21;
    size_t nt = (size_t)total * sizeof(uint64_t);
    uint64_t *q = nullptr, *qm = nullptr, *rm = nullptr;
    uint64_t* fl = nullptr;
    cudaError_t e = cudaMalloc(&q, nt);
    if (e == cudaSuccess && want_cells) {
        e = cudaMalloc(&qm, nt);
        if (e == cudaSuccess) e = cudaMalloc(&rm, nt);
        if (e == cudaSuccess) e = cudaMalloc(&fl, nt);
    }
    if (e == cudaSuccess) {
        fwd5_req_kernel<<<(unsigned)grid, F5_THREADS, 0, st>>>(av, den, total, cols, up, inv2, q, qm, rm, fl, err);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
        if (q) { (void)cudaMemset(q, 0, nt); cudaFree(q); }
        if (qm) { (void)cudaMemset(qm, 0, nt); cudaFree(qm); }
        if (rm) { (void)cudaMemset(rm, 0, nt); cudaFree(rm); }
        if (fl) { (void)cudaMemset(fl, 0, nt); cudaFree(fl); }
        return (int)e;
    }
    *quot = q;
    *qmag = qm;
    *rmag = rm;
    *flg = fl;
    return 0;
}

// Arena form: outputs go to caller regions (qmag null: no cells), the refusal word
// is the caller's slot. No allocation, no sync: it only enqueues on `st`.
extern "C" int zkml_1to1_fwd5_req_dst(const int64_t* av, const uint64_t* den, long long rows, long long cols, int up,
                                      uint64_t inv2, uint32_t* err, uint64_t* quot, uint64_t* qmag, uint64_t* rmag,
                                      uint64_t* flg, cudaStream_t st) {
    (void)cudaGetLastError();
    if (rows <= 0 || cols <= 0) return -20;
    if (up < 0 || up > 63) return -22;
    if (inv2 >= GL_P) return -23;
    long long total = rows * cols;
    long long grid = (total + F5_THREADS - 1) / F5_THREADS;
    if (grid > 2147483647LL) return -21;
    fwd5_req_kernel<<<(unsigned)grid, F5_THREADS, 0, st>>>(av, den, total, cols, up, inv2, quot, qmag, rmag, flg, err);
    return (int)cudaGetLastError();
}
