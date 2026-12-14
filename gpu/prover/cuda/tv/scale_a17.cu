// Training verification, A17 (D12 = K1-7, clamped_max_abs): constant-flow sm_90
// kernels for the power-of-2 E4M3 tile scale rule and its verifier arm.
// Author: Deepak Buddha
//
// Twin of zkml-reduction/src/tv/scale_a17_ref.rs: its `twin` module holds these
// formulas on 32-bit words, its `kat` module the KAT data the harness rebuilds.
//
// Rule per tile (1x128 or 128x128 FP32 words along K):
//   amax  = max_i (x_i & 0x7FFFFFFF)            integer max of magnitude bits
//   e_raw = clamp(ceil(log2(amax / 448)), -126, 126)   from the bits, no division
//   e     = max(e_raw, e_max - 6) on active tiles (amax != 0), 0 elsewhere
// The clamp (clamp_126_rec) keeps e a UE8M0 byte 1 to 253; only amax <=
// 448 * 2^-127 moves, and no finite word reaches 126 (the largest e_raw is 120).
// A NaN or Inf word (or a set sign bit in a crafted amax) marks the row bad.
//
// Verifier flags per tile: -126 <= c <= 126, amax <= 448 * 2^c, amax >
// 448 * 2^(c-1) unless c is the floor or -126, c >= e_max - 6, nz == (amax !=
// 0), inactive tiles claim c == 0.
//
// Constant flow: secret words never reach a branch, a guard predicate, an
// address or local memory, and no FP instruction runs. Loops and early exits
// depend on public shapes and thread indices only.

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

#ifndef TV_SCALE_A17_MUTANT
#define TV_SCALE_A17_MUTANT 0
#endif

namespace tv_scale_a17 {

constexpr int TILE = 128;
constexpr int WPB = 8;
constexpr int TPB = WPB * 32;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr uint32_t MAG = 0x7FFFFFFFu;
constexpr uint32_t MAN = 0x007FFFFFu;
constexpr uint32_t MAN_175 = 0x00600000u;
constexpr int CLAMP = 6;
constexpr int UE8M0_MIN_EXP = -126, UE8M0_MAX_EXP = 126;
constexpr int E_NONE = -(1 << 20);
constexpr uint32_t BAD_AMAX = 1, BAD_NZ = 2, BAD_INACTIVE_E = 4;
constexpr uint32_t BAD_UPPER = 8, BAD_FLOOR = 16, BAD_LOWER = 32, BAD_RANGE = 64;

// Hides a 0/1 value from the compiler so it stays arithmetic, not a select.
__device__ __forceinline__ uint32_t opq(uint32_t x) {
    asm volatile("" : "+r"(x));
    return x;
}

// 1 for NaN, Inf, or a set sign bit.
__device__ __forceinline__ uint32_t is_bad(uint32_t a) { return opq((254u - (a >> 23)) >> 31); }

__device__ __forceinline__ uint32_t is_zero(uint32_t a) { return opq(((a - 1u) & ~a) >> 31); }

__device__ __forceinline__ uint32_t nonzero(uint32_t x) { return opq((x | (0u - x)) >> 31); }

// Arithmetic max and min: sm_90 fuses min/max into opcodes the taint gate
// does not decode (VIMNMX3, VIADDMNMX), so values feeding them avoid it.
// max of 2 words below 2^31.
__device__ __forceinline__ uint32_t umax31(uint32_t a, uint32_t b) {
    const uint32_t lt = opq((a - b) >> 31);
    return a ^ ((a ^ b) & (0u - lt));
}

// max of 2 ints whose difference fits in 31 bits.
__device__ __forceinline__ int smax_cf(int a, int b) {
    const uint32_t lt = opq((uint32_t)(a - b) >> 31);
    return a ^ ((a ^ b) & -(int)lt);
}

// min of 2 ints whose difference fits in 31 bits.
__device__ __forceinline__ int smin_cf(int a, int b) {
    const uint32_t lt = opq((uint32_t)(a - b) >> 31);
    return b ^ ((a ^ b) & -(int)lt);
}

// min(t, last) of 2 public indices in [0, 2^31).
__device__ __forceinline__ int min_idx(int t, int last) {
    const uint32_t over = opq((uint32_t)(last - t) >> 31);
    return t ^ ((t ^ last) & -(int)over);
}

// ceil(log2(a / 448)) of a finite nonzero magnitude word; 5-step clz search.
__device__ __forceinline__ int e_raw_cf(uint32_t a) {
    const uint32_t ef = a >> 23;
    uint32_t x = ((a & MAN) | (min(ef, 1u) << 23)) << 8;
    uint32_t n = 0u, t;
    t = opq(((x >> 16) - 1u) >> 31); n += t << 4; x <<= t << 4;
    t = opq(((x >> 24) - 1u) >> 31); n += t << 3; x <<= t << 3;
    t = opq(((x >> 28) - 1u) >> 31); n += t << 2; x <<= t << 2;
    t = opq(((x >> 30) - 1u) >> 31); n += t << 1; x <<= t << 1;
    t = opq(((x >> 31) - 1u) >> 31); n += t;      x <<= t;
    const uint32_t gt = opq((MAN_175 - ((x >> 8) & MAN)) >> 31);  // PIN_A17_ERAW
    return (int)max(ef, 1u) - (int)n - 135 + (int)gt;
}

// e_raw held to the UE8M0 range [-126, 126] (D12 = K1-7, clamp_126_rec).
__device__ __forceinline__ int e_raw_126_cf(uint32_t a) {
    return smin_cf(smax_cf(e_raw_cf(a), UE8M0_MIN_EXP), UE8M0_MAX_EXP);  // PIN_A17_RANGE
}

// a > 448 * 2^c for a finite nonzero magnitude word, c in [-1025, 1024]:
// m24 * 2^d > 7 with d = ef - 156 - c; fixed outside -21 <= d <= 2.
__device__ __forceinline__ uint32_t gt448_cf(uint32_t a, int c) {
    const uint32_t ef = a >> 23;
    const unsigned long long m24 = (a & MAN) | (min(ef, 1u) << 23);
    const int d = (int)max(ef, 1u) - 156 - c;
    const uint32_t hi = opq((uint32_t)(2 - d) >> 31);
    const uint32_t lo = opq((uint32_t)(d + 21) >> 31);
    const uint32_t sh = (uint32_t)(d + 22) & ~(0u - (hi | lo));
    const uint32_t gt = (uint32_t)(((7ull << 22) - (m24 << sh)) >> 63);
    return opq((hi | gt) & (1u - lo));  // PIN_A17_GT448
}

// One warp per tile: amax[rb * b_k + b] and a NaN/Inf count in n_bad.
__global__ void __launch_bounds__(TPB)
tv_scale_a17_tile_amax_kernel(const uint32_t* __restrict__ x, uint32_t* __restrict__ amax,
                              unsigned long long* __restrict__ n_bad, long long k, int tile_rows,
                              int b_k, long long n_rb) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (b >= b_k) return;
    const long long k4 = k >> 2;
    for (long long rb = blockIdx.y; rb < n_rb; rb += gridDim.y) {
        const uint4* p = reinterpret_cast<const uint4*>(x + rb * tile_rows * k + (long long)b * TILE) + lane;
        uint32_t m = 0u;
#pragma unroll 4
        for (int i = 0; i < tile_rows; ++i) {
            const uint4 v = __ldg(p + i * k4);
            m = umax31(m, umax31(umax31(v.x & MAG, v.y & MAG), umax31(v.z & MAG, v.w & MAG)));
        }
        m = __reduce_max_sync(FULL, m);  // PIN_A17_AMAX
        if (lane == 0) {
            amax[rb * b_k + b] = m;
            atomicAdd(n_bad, (unsigned long long)is_bad(m));
        }
    }
}

// One warp per operand row of b_k tiles: e, nz, and status 1 on a bad word.
__global__ void __launch_bounds__(TPB)
tv_scale_a17_clamp_kernel(const uint32_t* __restrict__ amax, int32_t* __restrict__ e_out,
                          uint8_t* __restrict__ nz_out, uint32_t* __restrict__ status, long long rows,
                          int b_k) {
    const int lane = threadIdx.x & 31;
    const long long row = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= rows) return;
    const long long base = row * b_k;
    int emax = E_NONE;
    uint32_t bad = 0u;
    // Warp-uniform trip count: a lane past the row end repeats the last tile
    // (max and OR are idempotent; its store rewrites the same value).
#pragma unroll 1
    for (int t0 = 0; t0 < b_k; t0 += 32) {
        const uint32_t a = __ldg(amax + base + min_idx(t0 + lane, b_k - 1));
        const uint32_t ab = is_bad(a);
        const int m = -(int)(is_zero(a & MAG) | ab);
        emax = max(emax, (e_raw_126_cf(a) & ~m) | (E_NONE & m));
        bad |= ab;
    }
    emax = __reduce_max_sync(FULL, emax);
    bad = __reduce_or_sync(FULL, bad);
    const int floor_e = emax - CLAMP;
    const int keep = (int)bad - 1;
#pragma unroll 1
    for (int t0 = 0; t0 < b_k; t0 += 32) {
        const long long i = base + min_idx(t0 + lane, b_k - 1);
        const uint32_t a = __ldg(amax + i);
        const uint32_t act = 1u - (is_zero(a & MAG) | is_bad(a));
        const int am = -(int)act & keep;
        e_out[i] = smax_cf(e_raw_126_cf(a), floor_e) & am;  // PIN_A17_CLAMP
        nz_out[i] = (uint8_t)(act & (uint32_t)keep);
    }
    if (lane == 0) status[row] = bad;
}

// One warp per row: row_bad = OR of tile flags; n_bad counts flagged tiles.
__global__ void __launch_bounds__(TPB)
tv_scale_a17_verify_kernel(const uint32_t* __restrict__ amax, const int32_t* __restrict__ ce,
                           const uint8_t* __restrict__ cnz, uint32_t* __restrict__ row_bad,
                           unsigned long long* __restrict__ n_bad, uint32_t* __restrict__ or_bad,
                           long long rows, int b_k) {
    const int lane = threadIdx.x & 31;
    const long long row = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= rows) return;
    const long long base = row * b_k;
    int emax = E_NONE;
    // Warp-uniform trip count; a repeated last tile is masked out of the count.
#pragma unroll 1
    for (int t0 = 0; t0 < b_k; t0 += 32) {
        const long long i = base + min_idx(t0 + lane, b_k - 1);
        const uint32_t a = __ldg(amax + i);
        const int c = __ldg(ce + i);
        const int m = -(int)(1u - (is_zero(a) | is_bad(a)));
        emax = max(emax, (c & m) | (E_NONE & ~m));
    }
    emax = __reduce_max_sync(FULL, emax);
    const long long floor_e = (long long)emax - CLAMP;
    uint32_t orf = 0u, cnt = 0u;
#pragma unroll 1
    for (int t0 = 0; t0 < b_k; t0 += 32) {
        const uint32_t in = opq((uint32_t)(t0 + lane - b_k) >> 31);
        const long long i = base + min_idx(t0 + lane, b_k - 1);
        const uint32_t a = __ldg(amax + i);
        const int c = __ldg(ce + i);
        const uint32_t z = __ldg(cnz + i);
        const uint32_t bad = is_bad(a);
        const uint32_t zero = is_zero(a);
        const uint32_t ne_nz = nonzero(z ^ (1u - zero));
        const uint32_t c_nz = nonzero((uint32_t)c);
        const int cc = min(max(c, -1024), 1024);
        uint32_t up = gt448_cf(a, cc);
        uint32_t lo_ok = gt448_cf(a, cc - 1);
        const unsigned long long dd = (unsigned long long)((long long)c - floor_e);
        uint32_t below = opq((uint32_t)(dd >> 63));
        const uint32_t eq = 1u - opq((uint32_t)((dd | (0ull - dd)) >> 63));
        // c + 126 as a 32-bit word: above 252 is outside [-126, 126]; 0 is c == -126
        const uint32_t c126 = (uint32_t)c - (uint32_t)UE8M0_MIN_EXP;
        uint32_t rng = opq((uint32_t)(((unsigned long long)(UE8M0_MAX_EXP - UE8M0_MIN_EXP) -
                                       (unsigned long long)c126) >> 63));  // PIN_A17_RANGE_FLAG
        uint32_t at_min = 1u - nonzero(c126);
#if TV_SCALE_A17_MUTANT == 1
        up = 0u;
#elif TV_SCALE_A17_MUTANT == 2
        lo_ok = 1u;
#elif TV_SCALE_A17_MUTANT == 3
        below = 0u;
#elif TV_SCALE_A17_MUTANT == 4
        rng = 0u;
#elif TV_SCALE_A17_MUTANT == 5
        at_min = 0u;
#endif
        const uint32_t g = 0u - (1u - (zero | bad));
        const uint32_t fl = (0u - in) &
                            ((bad * BAD_AMAX) | (ne_nz * BAD_NZ) | ((zero & c_nz) * BAD_INACTIVE_E) |
                             (g & ((rng * BAD_RANGE) | (up * BAD_UPPER) | (below * BAD_FLOOR) |
                                   (((1u - lo_ok) & (1u - eq) & (1u - at_min)) * BAD_LOWER))));  // PIN_A17_FLAGS
        orf |= fl;
        cnt += nonzero(fl);
    }
    orf = __reduce_or_sync(FULL, orf);
    cnt = __reduce_add_sync(FULL, cnt);
    // No barrier and no divergent region: lane 0 alone runs past this exit.
    if (lane != 0) return;
    row_bad[row] = orf;
    atomicAdd(n_bad, (unsigned long long)cnt);
    atomicOr(or_bad, orf);
}

}  // namespace tv_scale_a17

// Enqueue-only: tile magnitude words of a rows x k row-major FP32 matrix
// (tiles of tile_rows x 128, tile_rows 1 or 128; x 16-byte aligned), row-block
// major, and the NaN/Inf tile count in *d_n_bad (zeroed here). Returns 0 or rc.
extern "C" int zkml_tv_scale_a17_amax_dev(const uint32_t* d_x, long long rows, long long k, int tile_rows,
                                          uint32_t* d_amax, unsigned long long* d_n_bad, cudaStream_t st) {
    using namespace tv_scale_a17;
    (void)cudaGetLastError();
    if (d_x == nullptr || d_amax == nullptr || d_n_bad == nullptr) return -1;
    if (tile_rows != 1 && tile_rows != TILE) return -2;
    if (k <= 0 || k % TILE != 0 || k / TILE > INT_MAX - WPB) return -3;
    if (rows <= 0 || rows % tile_rows != 0) return -4;
    if ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) return -5;
    const int b_k = (int)(k / TILE);
    const long long n_rb = rows / tile_rows;
    const dim3 grid((unsigned)((b_k + WPB - 1) / WPB), (unsigned)(n_rb < 65535 ? n_rb : 65535));
    cudaError_t e = cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), st);
    if (e != cudaSuccess) return (int)e;
    tv_scale_a17::tv_scale_a17_tile_amax_kernel<<<grid, TPB, 0, st>>>(d_x, d_amax, d_n_bad, k, tile_rows,
                                                                      b_k, n_rb);
    return (int)cudaGetLastError();
}

// Enqueue-only: the clamp on rows x b_k tile words: e (in [-126, 126] on active
// tiles) and nz per tile, status per row (1: a NaN, Inf or signed word; that
// row's e and nz are 0).
extern "C" int zkml_tv_scale_a17_clamp_dev(const uint32_t* d_amax, long long rows, int b_k, int32_t* d_e,
                                           uint8_t* d_nz, uint32_t* d_status, cudaStream_t st) {
    using namespace tv_scale_a17;
    (void)cudaGetLastError();
    if (d_amax == nullptr || d_e == nullptr || d_nz == nullptr || d_status == nullptr) return -1;
    if (rows <= 0) return -2;
    if (b_k <= 0) return -3;
    const long long grid = (rows + WPB - 1) / WPB;
    if (grid > INT_MAX) return -4;
    tv_scale_a17::tv_scale_a17_clamp_kernel<<<(unsigned)grid, TPB, 0, st>>>(d_amax, d_e, d_nz, d_status, rows,
                                                                            b_k);
    return (int)cudaGetLastError();
}

// Enqueue-only: the verifier arm on claimed e and nz: flag word per row, the
// flagged tile count and the OR of all flags (both zeroed here; 0 = accept).
extern "C" int zkml_tv_scale_a17_verify_dev(const uint32_t* d_amax, const int32_t* d_e, const uint8_t* d_nz,
                                            long long rows, int b_k, uint32_t* d_row_bad,
                                            unsigned long long* d_n_bad, uint32_t* d_or_bad, cudaStream_t st) {
    using namespace tv_scale_a17;
    (void)cudaGetLastError();
    if (d_amax == nullptr || d_e == nullptr || d_nz == nullptr || d_row_bad == nullptr || d_n_bad == nullptr ||
        d_or_bad == nullptr)
        return -1;
    if (rows <= 0) return -2;
    if (b_k <= 0) return -3;
    const long long grid = (rows + WPB - 1) / WPB;
    if (grid > INT_MAX) return -4;
    cudaError_t e = cudaMemsetAsync(d_n_bad, 0, sizeof(unsigned long long), st);
    if (e == cudaSuccess) e = cudaMemsetAsync(d_or_bad, 0, sizeof(uint32_t), st);
    if (e != cudaSuccess) return (int)e;
    tv_scale_a17::tv_scale_a17_verify_kernel<<<(unsigned)grid, TPB, 0, st>>>(d_amax, d_e, d_nz, d_row_bad,
                                                                             d_n_bad, d_or_bad, rows, b_k);
    return (int)cudaGetLastError();
}

#ifdef TV_SCALE_A17_HARNESS
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tv_scale_a17;

long long g_ok = 0, g_bad = 0;

void check(bool ok, int line, const char* fmt, ...) {
    if (ok) {
        ++g_ok;
        return;
    }
    if (++g_bad > 40) return;
    va_list ap;
    va_start(ap, fmt);
    printf("A17_CUDA FAIL line=%d ", line);
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
#define CHECK(c, ...) check((c), __LINE__, __VA_ARGS__)
#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            printf("A17_CUDA CUDA_ERROR line=%d %s\n", __LINE__, cudaGetErrorString(e_));     \
            exit(2);                                                                          \
        }                                                                                     \
    } while (0)

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void poison() { CK(cudaMemset(p, 0xA5, n * sizeof(T))); }
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

// SplitMix64 and its rejection sampler, as crate::tv::SplitMix.
struct SplitMix {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) {
        const uint64_t zone = UINT64_MAX - (UINT64_MAX % n);
        for (;;) {
            const uint64_t x = next();
            if (x < zone) return x % n;
        }
    }
};

uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// As crate::tv::digest_hex.
std::string digest_hex(const std::vector<uint64_t>& w) {
    uint64_t a[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
    for (size_t i = 0; i < w.size(); ++i) {
        const size_t k = i & 3;
        uint64_t z = a[k] ^ (w[i] + (uint64_t)i * 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        a[k] = z ^ (z >> 31);
        a[(k + 1) & 3] = rotl(a[(k + 1) & 3], 7) ^ a[k];
    }
    char buf[40];
    snprintf(buf, sizeof buf, "%016llx%016llx", (unsigned long long)(a[0] ^ rotl(a[2], 13) ^ (uint64_t)w.size()),
             (unsigned long long)(a[1] ^ rotl(a[3], 29)));
    return buf;
}

uint64_t tile_word(uint32_t amax, int32_t e, uint8_t nz) {
    return (uint64_t)amax | ((uint64_t)(uint16_t)(int16_t)e << 32) | ((uint64_t)nz << 48);
}

const uint32_t EDGES[6] = {0x5FFFFFu, 0x600000u, 0x600001u, 0x7FFFFFu, 0u, 1u};

struct KatShape {
    const char* name;
    uint64_t seed;
    long long rows, k;
    int tile_rows;
    const char* digest;
};

const KatShape SHAPES[6] = {
    {"w_down_256x1024_t128", 0xA170001ull, 256, 1024, 128, "db22e49e74d297fc0c228375bb153727"},
    {"act_256x1024_t1", 0xA170002ull, 256, 1024, 1, "403d8a75d58f1e088900cf32e5ef3f3e"},
    {"act_8192x256_t1", 0xA170003ull, 8192, 256, 1, "0256ca4c9a534e10afa35786fb511a15"},
    {"wgrad_xT_256x8192_t1", 0xA170004ull, 256, 8192, 1, "bb9ef7b550abc0f0e9abf6639b8ee2dd"},
    {"w_up_1024x256_t128", 0xA170005ull, 1024, 256, 128, "195a1b02126541a703ab2a8e7a18e893"},
    {"wgrad_dyT_256x8192_t1", 0xA170006ull, 256, 8192, 1, "baca4fa6664eedd8039929bcdcf9e2b4"},
};

// As kat::tensor: same stream, same draw order.
std::vector<uint32_t> kat_tensor(uint64_t seed, long long rows, long long k, int group) {
    const long long bk = k / TILE;
    SplitMix r{seed};
    std::vector<uint32_t> x((size_t)(rows * k), 0u);
    for (long long g = 0; g < rows / group; ++g) {
        long long base;
        const uint64_t cls = r.below(16);
        if (cls == 0)
            base = (long long)r.below(4);
        else if (cls == 1)
            base = 240 + (long long)r.below(15);
        else
            base = 100 + (long long)r.below(40);
        for (long long b = 0; b < bk; ++b) {
            const bool zero = r.below(16) == 0;
            const long long tt = std::max(base - (long long)r.below(13), 0LL);
            const uint32_t edge = EDGES[r.below(6)];
            const uint64_t pick = r.below((uint64_t)group * TILE);
            for (int i = 0; i < group; ++i) {
                for (int j = 0; j < TILE; ++j) {
                    const uint32_t sign = (uint32_t)(r.next() >> 63);
                    const uint64_t v = r.next();
                    const long long drop = 1 + (long long)((v >> 32) % 23);
                    const uint32_t ef = (uint32_t)std::max(tt - drop, 0LL);
                    const uint32_t mag = zero ? 0u : ((ef << 23) | ((uint32_t)v & MAN));
                    x[(size_t)((g * group + i) * k + b * TILE + j)] = (sign << 31) | mag;
                }
            }
            if (!zero) {
                const size_t idx = (size_t)((g * group + (long long)(pick / TILE)) * k + b * TILE +
                                            (long long)(pick % TILE));
                x[idx] = (x[idx] & 0x80000000u) | ((uint32_t)tt << 23) | edge;
            }
        }
    }
    return x;
}

std::vector<uint32_t> host_amax(const std::vector<uint32_t>& x, long long rows, long long k, int tr) {
    const long long bk = k / TILE;
    std::vector<uint32_t> out((size_t)(rows / tr * bk), 0u);
    for (size_t i = 0; i < x.size(); ++i) {
        const long long ii = (long long)i;
        const size_t t = (size_t)((ii / k / tr) * bk + (ii % k) / TILE);
        out[t] = std::max(out[t], x[i] & MAG);
    }
    return out;
}

// The rule, literal: 0 for +-0, 1 for a finite word (sets *e), 2 if NaN or Inf.
int spec_e(uint32_t bits, int* e) {
    const uint32_t a = bits & MAG;
    if (a == 0u) return 0;
    if (a >= 0x7F800000u) return 2;
    const int ex = (int)(a >> 23);
    const uint32_t man = a & MAN;
    if (ex >= 1) {
        *e = ex - 135 + (man > MAN_175 ? 1 : 0);
        return 1;
    }
    const int lz = __builtin_clz(man) - 9;
    const uint32_t f = (man << (lz + 1)) & MAN;
    *e = (-127 - lz) - 8 + (f > MAN_175 ? 1 : 0);
    return 1;
}

int clamp126(int e) { return std::min(std::max(e, UE8M0_MIN_EXP), UE8M0_MAX_EXP); }

bool bracket_f64(uint32_t a, int e) {
    const uint32_t m = a & MAG;
    float f;
    memcpy(&f, &m, 4);
    const double v = f;
    return v <= 448.0 * ldexp(1.0, e) && v > 448.0 * ldexp(1.0, e - 1);
}

// Exact sign of amax - 448 * 2^c, as cmp_amax_448_pow2.
int cmp448(uint32_t a, long long c) {
    a &= MAG;
    const long long ex = a >> 23;
    const unsigned __int128 m = (a & MAN) | (ex > 0 ? (1u << 23) : 0u);
    if (m == 0) return -1;
    const long long s = std::max(ex, 1LL) - 150 - (c + 6);
    if (s >= 0) {
        if (s > 100) return 1;
        const unsigned __int128 l = m << s;
        return l > 7 ? 1 : (l == 7 ? 0 : -1);
    }
    if (s < -100) return -1;
    const unsigned __int128 r = (unsigned __int128)7 << (-s);
    return m > r ? 1 : (m == r ? 0 : -1);
}

struct RowRef {
    std::vector<int> er;
    std::vector<int32_t> e;
    std::vector<uint8_t> nz;
    uint32_t status = 0;
    bool has = false;
    int m = 0;
    int n_clamped = 0;
    int n_range = 0;
};

// The clamp on 1 row, with the kernel's convention for a bad row (all 0).
RowRef ref_row(const uint32_t* a, int bk) {
    RowRef r;
    r.er.assign(bk, 0);
    r.e.assign(bk, 0);
    r.nz.assign(bk, 0);
    for (int t = 0; t < bk; ++t) {
        int e = 0;
        const int kind = spec_e(a[t], &e);
        if ((a[t] & 0x80000000u) != 0u || kind == 2) r.status = 1;
        if (kind == 1) {
            r.er[t] = clamp126(e);
            r.n_range += r.er[t] != e;
            r.nz[t] = 1;
            r.m = r.has ? std::max(r.m, r.er[t]) : r.er[t];
            r.has = true;
        }
    }
    if (r.status != 0u) {
        r.nz.assign(bk, 0);
        r.has = false;
        r.n_range = 0;
        return r;
    }
    if (r.has) {
        const int fl = r.m - CLAMP;
        for (int t = 0; t < bk; ++t) {
            if (r.nz[t] == 0) continue;
            r.e[t] = std::max(r.er[t], fl);
            r.n_clamped += r.e[t] != r.er[t];
        }
    }
    return r;
}

// Verifier flags of 1 row by exact comparisons (the kernel's flag semantics).
std::vector<uint32_t> ref_flags(const uint32_t* a, const int32_t* c, const uint8_t* z, int bk) {
    long long em = E_NONE;
    for (int t = 0; t < bk; ++t)
        if (a[t] != 0u && a[t] < 0x7F800000u) em = std::max(em, (long long)c[t]);
    const long long fl = em - CLAMP;
    std::vector<uint32_t> f(bk, 0u);
    for (int t = 0; t < bk; ++t) {
        const bool zero = a[t] == 0u, bad = a[t] >= 0x7F800000u;
        if (bad) f[t] |= BAD_AMAX;
        if (z[t] != (zero ? 0 : 1)) f[t] |= BAD_NZ;
        if (zero && c[t] != 0) f[t] |= BAD_INACTIVE_E;
        if (!zero && !bad) {
            if (c[t] < UE8M0_MIN_EXP || c[t] > UE8M0_MAX_EXP) f[t] |= BAD_RANGE;
            if (cmp448(a[t], c[t]) > 0) f[t] |= BAD_UPPER;
            if (c[t] < fl) f[t] |= BAD_FLOOR;
            if (c[t] != fl && c[t] != UE8M0_MIN_EXP && cmp448(a[t], (long long)c[t] - 1) <= 0) f[t] |= BAD_LOWER;
        }
    }
    return f;
}

struct VerifyOut {
    std::vector<uint32_t> row_bad;
    unsigned long long n_bad = 0;
    uint32_t or_bad = 0;
};

VerifyOut run_verify(const uint32_t* d_a, const int32_t* d_e, const uint8_t* d_nz, long long rows, int bk) {
    Dev<uint32_t> rb((size_t)rows);
    Dev<unsigned long long> nb(1);
    Dev<uint32_t> ob(1);
    rb.poison();
    nb.poison();
    ob.poison();
    const int rc = zkml_tv_scale_a17_verify_dev(d_a, d_e, d_nz, rows, bk, rb.p, nb.p, ob.p, nullptr);
    CHECK(rc == 0, "verify rc=%d", rc);
    CK(cudaDeviceSynchronize());
    VerifyOut o;
    o.row_bad = rb.down();
    o.n_bad = nb.down()[0];
    o.or_bad = ob.down()[0];
    return o;
}

// Compares the kernel verdict on claims (a, e, nz) with ref_flags, row by row.
void expect_verdict(const VerifyOut& o, const std::vector<uint32_t>& a, const std::vector<int32_t>& e,
                    const std::vector<uint8_t>& nz, int bk, std::vector<uint32_t>* row_or,
                    std::vector<int>* row_cnt, const char* what) {
    const long long rows = (long long)a.size() / bk;
    unsigned long long cnt = 0;
    uint32_t all = 0;
    long long mism = 0;
    row_or->assign((size_t)rows, 0u);
    row_cnt->assign((size_t)rows, 0);
    for (long long r = 0; r < rows; ++r) {
        const auto f = ref_flags(&a[(size_t)(r * bk)], &e[(size_t)(r * bk)], &nz[(size_t)(r * bk)], bk);
        uint32_t o2 = 0;
        int c2 = 0;
        for (uint32_t x : f) {
            o2 |= x;
            c2 += x != 0u;
        }
        (*row_or)[(size_t)r] = o2;
        (*row_cnt)[(size_t)r] = c2;
        cnt += (unsigned long long)c2;
        all |= o2;
        mism += o.row_bad[(size_t)r] != o2;
    }
    CHECK(mism == 0, "%s row_bad mismatches=%lld", what, mism);
    CHECK(o.n_bad == cnt, "%s n_bad=%llu want %llu", what, o.n_bad, cnt);
    CHECK(o.or_bad == all, "%s or=%#x want %#x", what, o.or_bad, all);
}

uint32_t word_e(int e) { return ((uint32_t)(e + 135) << 23) | 0x400000u; }

// amax = 448 * 2^-127: the largest word whose unclamped e_raw is -127.
const uint32_t B127 = (8u << 23) | 0x600000u;

void api_refusals() {
    Dev<uint32_t> x(256), a(4), st(4), rb(4);
    Dev<int32_t> e(4);
    Dev<uint8_t> z(4);
    Dev<unsigned long long> nb(1);
    Dev<uint32_t> ob(1);
    int n = 0;
    auto want = [&](int got, int w, const char* what) {
        CHECK(got == w, "api %s rc=%d want %d", what, got, w);
        ++n;
    };
    want(zkml_tv_scale_a17_amax_dev(nullptr, 1, 128, 1, a.p, nb.p, nullptr), -1, "amax null");
    want(zkml_tv_scale_a17_amax_dev(x.p, 1, 128, 2, a.p, nb.p, nullptr), -2, "amax tile_rows");
    want(zkml_tv_scale_a17_amax_dev(x.p, 1, 100, 1, a.p, nb.p, nullptr), -3, "amax k");
    want(zkml_tv_scale_a17_amax_dev(x.p, 1, 0, 1, a.p, nb.p, nullptr), -3, "amax k0");
    want(zkml_tv_scale_a17_amax_dev(x.p, 100, 128, 128, a.p, nb.p, nullptr), -4, "amax rows");
    want(zkml_tv_scale_a17_amax_dev(x.p, 0, 128, 1, a.p, nb.p, nullptr), -4, "amax rows0");
    want(zkml_tv_scale_a17_amax_dev(x.p + 1, 1, 128, 1, a.p, nb.p, nullptr), -5, "amax align");
    want(zkml_tv_scale_a17_clamp_dev(nullptr, 1, 1, e.p, z.p, st.p, nullptr), -1, "clamp null");
    want(zkml_tv_scale_a17_clamp_dev(a.p, 0, 1, e.p, z.p, st.p, nullptr), -2, "clamp rows");
    want(zkml_tv_scale_a17_clamp_dev(a.p, 1, 0, e.p, z.p, st.p, nullptr), -3, "clamp b_k");
    want(zkml_tv_scale_a17_verify_dev(a.p, e.p, nullptr, 1, 1, rb.p, nb.p, ob.p, nullptr), -1, "verify null");
    want(zkml_tv_scale_a17_verify_dev(a.p, e.p, z.p, 0, 1, rb.p, nb.p, ob.p, nullptr), -2, "verify rows");
    want(zkml_tv_scale_a17_verify_dev(a.p, e.p, z.p, 1, -1, rb.p, nb.p, ob.p, nullptr), -3, "verify b_k");
    printf("A17_CUDA api_refusals=%d\n", n);
}

enum {
    T_PLUS1,
    T_MINUS1,
    T_UNCLAMPED,
    T_OVERRAISE,
    T_NZ_DROP,
    T_NZ_ADD,
    T_INACTIVE_E,
    T_NAN,
    T_INF,
    T_SIGNED,
    T_PLUS1_ARGMAX,
    T_SHIFT_ALL_MINUS1,
    T_RANGE_LO,
    T_RANGE_HI,
    T_N
};
const char* T_NAMES[T_N] = {"plus1",      "minus1", "unclamped", "overraised", "nz_drop",
                            "nz_add",     "inactive_e", "nan",   "inf",        "signed",
                            "plus1_argmax", "shift_all_minus1", "range_lo", "range_hi"};
// The exact row flag word of a single-tile tamper (0: compare with ref only).
const uint32_t T_EXACT[T_N] = {BAD_LOWER, BAD_UPPER, BAD_FLOOR, BAD_LOWER, 0, BAD_NZ, BAD_INACTIVE_E,
                               BAD_AMAX,  BAD_AMAX,  BAD_AMAX,  0,         0, 0,      0};
// Bits of which the row flag word must hold at least 1.
const uint32_t T_MUST[T_N] = {BAD_LOWER,      BAD_UPPER, BAD_FLOOR, BAD_LOWER, BAD_NZ,    BAD_NZ,
                              BAD_INACTIVE_E, BAD_AMAX,  BAD_AMAX,  BAD_AMAX,  BAD_LOWER, BAD_UPPER | BAD_RANGE,
                              BAD_RANGE,      BAD_RANGE};
long long g_tampered[T_N] = {0};
long long g_refused[T_N] = {0};
long long g_range_tiles = 0;

void tamper_suite(const KatShape& s, const std::vector<uint32_t>& amax, const std::vector<RowRef>& ref,
                  const std::vector<int32_t>& e, const std::vector<uint8_t>& nz, const Dev<uint32_t>& d_amax) {
    const int bk = (int)(s.k / TILE);
    const long long rows = (long long)ref.size();
    Dev<uint32_t> da2(amax.size());
    Dev<int32_t> de2(e.size());
    Dev<uint8_t> dz2(nz.size());
    for (int cls = 0; cls < T_N; ++cls) {
        SplitMix r{s.seed ^ (0xA17A000000ull + (uint64_t)cls)};
        std::vector<uint32_t> a2 = amax;
        std::vector<int32_t> e2 = e;
        std::vector<uint8_t> z2 = nz;
        std::vector<char> hit((size_t)rows, 0);
        std::vector<int> el;
        for (long long row = 0; row < rows; ++row) {
            const RowRef& w = ref[(size_t)row];
            if (!w.has) continue;
            const int fl = w.m - CLAMP;
            const size_t o = (size_t)(row * bk);
            el.clear();
            for (int t = 0; t < bk; ++t) {
                const bool act = w.nz[t] != 0;
                const int er = w.er[t];
                bool ok = false;
                switch (cls) {
                    case T_PLUS1: ok = act && er >= fl && er < w.m; break;
                    case T_MINUS1: ok = act && er > fl && er < w.m && er > UE8M0_MIN_EXP; break;
                    case T_UNCLAMPED:
                    case T_OVERRAISE: ok = act && er < fl; break;
                    case T_NZ_ADD:
                    case T_INACTIVE_E: ok = !act; break;
                    case T_PLUS1_ARGMAX:
                    case T_RANGE_HI: ok = act && er == w.m; break;
                    case T_SHIFT_ALL_MINUS1: ok = t == 0; break;
                    case T_RANGE_LO: ok = act && w.e[t] == UE8M0_MIN_EXP; break;
                    default: ok = act && er < w.m; break;
                }
                if (ok) el.push_back(t);
            }
            if (el.empty()) continue;
            const int t = el[(size_t)r.below(el.size())];
            const size_t i = o + (size_t)t;
            switch (cls) {
                case T_PLUS1: e2[i] = w.er[t] + 1; break;
                case T_MINUS1: e2[i] = w.er[t] - 1; break;
                case T_UNCLAMPED: e2[i] = w.er[t]; break;
                case T_OVERRAISE: e2[i] = fl + 1; break;
                case T_NZ_DROP: e2[i] = 0; z2[i] = 0; break;
                case T_NZ_ADD: z2[i] = 1; break;
                case T_INACTIVE_E: e2[i] = 7; break;
                case T_NAN: a2[i] = 0x7FC00000u | ((uint32_t)r.next() & 0x3FFFFFu); break;
                case T_INF: a2[i] = 0x7F800000u; break;
                case T_SIGNED: a2[i] |= 0x80000000u; break;
                case T_PLUS1_ARGMAX: e2[i] = w.m + 1; break;
                case T_RANGE_LO: e2[i] = UE8M0_MIN_EXP - 1; break;
                case T_RANGE_HI: e2[i] = UE8M0_MAX_EXP + 1; break;
                default:
                    for (int u = 0; u < bk; ++u)
                        if (w.nz[u] != 0) e2[o + (size_t)u] -= 1;
                    break;
            }
            hit[(size_t)row] = 1;
        }
        const bool amax_cls = cls == T_NAN || cls == T_INF || cls == T_SIGNED;
        if (amax_cls) da2.up(a2);
        de2.up(e2);
        dz2.up(z2);
        const VerifyOut o = run_verify(amax_cls ? da2.p : d_amax.p, de2.p, dz2.p, rows, bk);
        std::vector<uint32_t> ror;
        std::vector<int> rcnt;
        char what[96];
        snprintf(what, sizeof what, "%s %s", s.name, T_NAMES[cls]);
        expect_verdict(o, a2, e2, z2, bk, &ror, &rcnt, what);
        long long n_hit = 0, n_ref = 0, bad_exact = 0, bad_clean = 0;
        for (long long row = 0; row < rows; ++row) {
            const uint32_t f = ror[(size_t)row];
            if (!hit[(size_t)row]) {
                bad_clean += f != 0u;
                continue;
            }
            ++n_hit;
            n_ref += o.row_bad[(size_t)row] != 0u;
            if (T_EXACT[cls] != 0u)
                bad_exact += f != T_EXACT[cls] || rcnt[(size_t)row] != 1;
            else
                bad_exact += (f & T_MUST[cls]) == 0u;
        }
        CHECK(bad_clean == 0, "%s untampered rows flagged=%lld", what, bad_clean);
        CHECK(bad_exact == 0, "%s rows off the expected flags=%lld", what, bad_exact);
        CHECK(n_ref == n_hit, "%s refused=%lld of %lld", what, n_ref, n_hit);
        g_tampered[cls] += n_hit;
        g_refused[cls] += n_ref;
    }
}

void run_shape(const KatShape& s) {
    const int bk = (int)(s.k / TILE);
    const long long n_rows = s.rows / s.tile_rows;
    const size_t n_tiles = (size_t)(n_rows * bk);
    const std::vector<uint32_t> x = kat_tensor(s.seed, s.rows, s.k, s.tile_rows);
    const std::vector<uint32_t> amax = host_amax(x, s.rows, s.k, s.tile_rows);
    std::vector<RowRef> ref((size_t)n_rows);
    std::vector<int32_t> e(n_tiles);
    std::vector<uint8_t> nz(n_tiles);
    long long clamped = 0, inactive = 0, range = 0;
    std::vector<uint64_t> words(n_tiles);
    for (long long r = 0; r < n_rows; ++r) {
        ref[(size_t)r] = ref_row(&amax[(size_t)(r * bk)], bk);
        const RowRef& w = ref[(size_t)r];
        CHECK(w.status == 0u, "%s host row %lld status", s.name, r);
        clamped += w.n_clamped;
        range += w.n_range;
        for (int t = 0; t < bk; ++t) {
            const size_t i = (size_t)(r * bk + t);
            e[i] = w.e[t];
            nz[i] = w.nz[t];
            inactive += w.nz[t] == 0;
            words[i] = tile_word(amax[i], e[i], nz[i]);
        }
    }
    const std::string host_d = digest_hex(words);
    CHECK(host_d == s.digest, "%s host digest %s != pin '%s'", s.name, host_d.c_str(), s.digest);

    Dev<uint32_t> dx(x.size()), da(n_tiles), dst((size_t)n_rows);
    Dev<int32_t> de(n_tiles);
    Dev<uint8_t> dnz(n_tiles);
    Dev<unsigned long long> nb(1);
    dx.up(x);
    da.poison();
    de.poison();
    dnz.poison();
    dst.poison();
    nb.poison();
    int rc = zkml_tv_scale_a17_amax_dev(dx.p, s.rows, s.k, s.tile_rows, da.p, nb.p, nullptr);
    CHECK(rc == 0, "%s amax rc=%d", s.name, rc);
    rc = zkml_tv_scale_a17_clamp_dev(da.p, n_rows, bk, de.p, dnz.p, dst.p, nullptr);
    CHECK(rc == 0, "%s clamp rc=%d", s.name, rc);
    CK(cudaDeviceSynchronize());
    const auto ga = da.down();
    const auto ge = de.down();
    const auto gz = dnz.down();
    const auto gs = dst.down();
    long long ma = 0, me = 0, mz = 0, ms = 0;
    std::vector<uint64_t> gw(n_tiles);
    for (size_t i = 0; i < n_tiles; ++i) {
        ma += ga[i] != amax[i];
        me += ge[i] != e[i];
        mz += gz[i] != nz[i];
        gw[i] = tile_word(ga[i], ge[i], gz[i]);
    }
    for (uint32_t v : gs) ms += v != 0u;
    CHECK(ma == 0, "%s amax mismatches=%lld", s.name, ma);
    CHECK(me == 0, "%s e mismatches=%lld", s.name, me);
    CHECK(mz == 0, "%s nz mismatches=%lld", s.name, mz);
    CHECK(ms == 0, "%s status nonzero=%lld", s.name, ms);
    CHECK(nb.down()[0] == 0ull, "%s amax n_bad", s.name);
    const std::string gpu_d = digest_hex(gw);
    CHECK(gpu_d == host_d, "%s gpu digest %s != host %s", s.name, gpu_d.c_str(), host_d.c_str());
    CHECK(gpu_d == s.digest, "%s gpu digest != pin", s.name);

    const VerifyOut o = run_verify(da.p, de.p, dnz.p, n_rows, bk);
    std::vector<uint32_t> ror;
    std::vector<int> rcnt;
    expect_verdict(o, amax, e, nz, bk, &ror, &rcnt, s.name);
    CHECK(o.n_bad == 0ull && o.or_bad == 0u, "%s honest claims refused", s.name);
    tamper_suite(s, amax, ref, e, nz, da);
    g_range_tiles += range;
    printf("A17_CUDA kat %s rows=%lld tiles=%zu clamped=%lld range_clamped=%lld inactive=%lld digest=%s\n", s.name,
           n_rows, n_tiles, clamped, range, inactive, gpu_d.c_str());
}

// Crafted words: the amax kernel on +-0, -NaN, -Inf and corner words; the
// clamp and verify kernels on hand rows with edges, bad words and subnormals.
void crafted() {
    for (int tr : {1, 128}) {
        const long long rows = 128, k = 256;
        std::vector<uint32_t> x((size_t)(rows * k));
        SplitMix r{0xA17C0DEull + (uint64_t)tr};
        for (auto& w : x) w = (uint32_t)r.next() & 0xBF7FFFFFu;
        for (long long i = 0; i < rows; ++i) x[(size_t)(i * k + 5)] = (i & 1) ? 0x80000000u : 0u;
        for (long long i = 0; i < rows; ++i)
            for (long long j = 128; j < 256; ++j) x[(size_t)(i * k + j)] &= 0x803FFFFFu;
        x[(size_t)(127 * k + 255)] = 0xFF7FFFFFu;
        x[(size_t)(3 * k + 7)] = 0xFFC00001u;
        x[(size_t)(9 * k + 200)] = 0xFF800000u;
        for (long long j = 0; j < 128; ++j) x[(size_t)(64 * k + j)] = (j & 1) ? 0x80000000u : 0u;
        const auto want = host_amax(x, rows, k, tr);
        unsigned long long want_bad = 0;
        for (uint32_t v : want) want_bad += v >= 0x7F800000u;
        Dev<uint32_t> dx(x.size()), da(want.size());
        Dev<unsigned long long> nb(1);
        dx.up(x);
        da.poison();
        const int rc = zkml_tv_scale_a17_amax_dev(dx.p, rows, k, tr, da.p, nb.p, nullptr);
        CHECK(rc == 0, "crafted amax rc=%d", rc);
        CK(cudaDeviceSynchronize());
        const auto got = da.down();
        long long mism = 0;
        for (size_t i = 0; i < want.size(); ++i) mism += got[i] != want[i];
        CHECK(mism == 0, "crafted amax tile_rows=%d mismatches=%lld", tr, mism);
        CHECK(nb.down()[0] == want_bad && want_bad > 0, "crafted amax n_bad tile_rows=%d", tr);
        if (tr == 1) CHECK(want[64 * 2] == 0u && want[127 * 2 + 1] == 0x7F7FFFFFu, "crafted amax corners");
    }

    const int bk = 8;
    const uint32_t doc = (8u << 23) | 0x600001u;
    const std::vector<std::vector<uint32_t>> rows_h = {
        {word_e(10), word_e(3), word_e(9), word_e(2), 0u, word_e(10), word_e(4), word_e(-5)},
        {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u},
        {word_e(10), word_e(3), 0u, word_e(9), word_e(2), 0u, word_e(4), 0x7FC00000u},
        {0x7F800000u, word_e(1), 0u, 0u, 0u, 0u, 0u, 0u},
        {word_e(1), 0x80000000u, 0u, 0u, 0u, 0u, 0u, 0u},
        {word_e(1), 0xFF800000u, 0u, 0u, 0u, 0u, 0u, 0u},
        {1u, 0x7FFFFFu, 0x800000u, 0x600000u, 0x5FFFFFu, 0x600001u, 0x400000u, 2u},
        {1u, 0x7F7FFFFFu, 0u, 0u, 0u, 0u, 0u, 0u},
        {doc, (9u << 23) | 0x600000u, (10u << 23), 1u, 0u, 0u, 0u, 0u},
        {0x43E00000u, 0x43E00001u, 0x43600000u, 0x43DFFFFFu, 0u, 0u, 0u, 0u},
        {B127, B127 + 1u, 1u, 0x7FFFFFu, 0u, (7u << 23) | 0x600000u, (9u << 23) | 0x600001u, 0u},
    };
    std::vector<uint32_t> a;
    for (const auto& r : rows_h) a.insert(a.end(), r.begin(), r.end());
    const long long nr = (long long)rows_h.size();
    std::vector<int32_t> e((size_t)(nr * bk));
    std::vector<uint8_t> z((size_t)(nr * bk));
    std::vector<uint32_t> st((size_t)nr);
    for (long long r = 0; r < nr; ++r) {
        const RowRef w = ref_row(&a[(size_t)(r * bk)], bk);
        st[(size_t)r] = w.status;
        for (int t = 0; t < bk; ++t) {
            e[(size_t)(r * bk + t)] = w.e[t];
            z[(size_t)(r * bk + t)] = w.nz[t];
        }
    }
    const int32_t hand[8] = {10, 4, 9, 4, 0, 10, 4, 4};
    CHECK(std::equal(hand, hand + 8, e.begin()), "hand row clamp");
    CHECK(e[(size_t)(7 * bk)] == 114 && e[(size_t)(7 * bk + 1)] == 120, "spread row clamp");
    CHECK(e[(size_t)(8 * bk)] == -126, "doc word e");
    CHECK(e[(size_t)(9 * bk)] == 0 && e[(size_t)(9 * bk + 1)] == 1 && e[(size_t)(9 * bk + 2)] == -1, "448 seam");
    for (int t = 0; t < bk; ++t) CHECK(e[(size_t)(6 * bk + t)] == UE8M0_MIN_EXP, "subnormal row held at -126 t=%d", t);
    const int32_t row10[8] = {-126, -126, -126, -126, 0, -126, -125, 0};
    CHECK(std::equal(row10, row10 + 8, e.begin() + 10 * bk), "clamp_126_rec boundary row");
    for (int t = 0; t < 8; ++t) {
        int v = 0;
        const uint32_t w = rows_h[6][t];
        CHECK(spec_e(w, &v) == 1 && bracket_f64(w, v), "subnormal edge %#x", w);
    }
    Dev<uint32_t> da(a.size()), dst((size_t)nr);
    Dev<int32_t> de(e.size());
    Dev<uint8_t> dz(z.size());
    da.up(a);
    de.poison();
    dz.poison();
    dst.poison();
    const int rc = zkml_tv_scale_a17_clamp_dev(da.p, nr, bk, de.p, dz.p, dst.p, nullptr);
    CHECK(rc == 0, "crafted clamp rc=%d", rc);
    CK(cudaDeviceSynchronize());
    CHECK(de.down() == e, "crafted clamp e");
    CHECK(dz.down() == z, "crafted clamp nz");
    CHECK(dst.down() == st, "crafted clamp status");
    const VerifyOut o = run_verify(da.p, de.p, dz.p, nr, bk);
    std::vector<uint32_t> ror;
    std::vector<int> rcnt;
    expect_verdict(o, a, e, z, bk, &ror, &rcnt, "crafted");
    for (long long r = 0; r < nr; ++r)
        CHECK((ror[(size_t)r] != 0u) == (st[(size_t)r] != 0u), "crafted row %lld verdict", r);
    long long nbad = 0;
    for (uint32_t v : st) nbad += v != 0u;
    printf("A17_CUDA crafted amax_tiles=%d rows=%lld bad_rows=%lld\n", 2 * 256, nr, nbad);
}

// Claims at the [-126, 126] clamp, 1 row of 2 tiles each: the exact flag word
// of the verify kernel. c = -126 passes on amax <= 448 * 2^-126 only where the
// floor allows it; c outside [-126, 126] sets BAD_RANGE.
void range_claims() {
    struct Case {
        const char* name;
        uint32_t a0, a1;
        int32_t c0, c1;
        uint32_t want;
    };
    const Case cs[] = {
        {"honest_b127", B127, 0u, -126, 0, 0u},
        {"honest_min_subnormal", 1u, 0u, -126, 0, 0u},
        {"honest_max_finite", 0x7F7FFFFFu, 0u, 120, 0, 0u},
        {"honest_floor_below_min", word_e(-122), 1u, -122, -126, 0u},
        {"honest_floor_above_min", word_e(-118), 1u, -118, -124, 0u},
        {"range_lo_b127_true_bracket", B127, 0u, -127, 0, BAD_RANGE},
        {"range_lo_min_subnormal", 1u, 0u, -127, 0, BAD_RANGE | BAD_LOWER},
        {"range_lo_min_subnormal_unclamped", 1u, 0u, -157, 0, BAD_RANGE},
        {"range_lo_at_floor", word_e(-122), 1u, -122, -128, BAD_RANGE},
        {"range_lo_pre_clamp_rule", 1u, 0x7FFFFFu, -140, -134, BAD_RANGE},
        {"range_hi_127", 0x7F7FFFFFu, 0u, 127, 0, BAD_RANGE | BAD_LOWER},
        {"hi_126", 0x7F7FFFFFu, 0u, 126, 0, BAD_LOWER},
        {"minus126_above_bracket", word_e(-125), 0u, -126, 0, BAD_UPPER},
        {"minus126_below_floor", word_e(-118), 1u, -118, -126, BAD_FLOOR},
        {"range_int_max", word_e(3), 0u, INT_MAX, 0, BAD_RANGE | BAD_LOWER},
        {"range_int_min", word_e(3), 0u, INT_MIN, 0, BAD_RANGE | BAD_UPPER | BAD_FLOOR},
    };
    const int n = (int)(sizeof cs / sizeof cs[0]);
    std::vector<uint32_t> a;
    std::vector<int32_t> e;
    std::vector<uint8_t> z;
    for (const Case& c : cs) {
        a.insert(a.end(), {c.a0, c.a1});
        e.insert(e.end(), {c.c0, c.c1});
        z.insert(z.end(), {(uint8_t)(c.a0 != 0u), (uint8_t)(c.a1 != 0u)});
    }
    Dev<uint32_t> da(a.size());
    Dev<int32_t> de(e.size());
    Dev<uint8_t> dz(z.size());
    da.up(a);
    de.up(e);
    dz.up(z);
    const VerifyOut o = run_verify(da.p, de.p, dz.p, n, 2);
    std::vector<uint32_t> ror;
    std::vector<int> rcnt;
    expect_verdict(o, a, e, z, 2, &ror, &rcnt, "range_claims");
    int refused = 0, accepted = 0, range = 0;
    for (int r = 0; r < n; ++r) {
        CHECK(o.row_bad[(size_t)r] == cs[r].want && ror[(size_t)r] == cs[r].want, "range %s flags=%#x ref=%#x want %#x",
              cs[r].name, o.row_bad[(size_t)r], ror[(size_t)r], cs[r].want);
        refused += o.row_bad[(size_t)r] != 0u;
        accepted += o.row_bad[(size_t)r] == 0u;
        range += (o.row_bad[(size_t)r] & BAD_RANGE) != 0u;
    }
    printf("A17_CUDA range_claims cases=%d refused=%d accepted=%d range_flagged=%d\n", n, refused, accepted, range);
}

__global__ void tv_scale_a17_iota_kernel(uint32_t* p, uint32_t base, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = base + (uint32_t)i;
}

__global__ void tv_scale_a17_add_kernel(int32_t* p, int d, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += d;
}

// Every FP32 word as its own 1-tile row: e from the clamp kernel, checked by
// the verify kernel (a second formula) on every word, and on the host chunks
// word by word against the literal rule held to [-126, 126] and an f64
// bracket. Then the claims e - 1 and e + 1 of every word must be refused.
void sweep(bool full) {
    const long long ch = full ? (1LL << 24) : (1LL << 20);
    std::vector<uint32_t> bases;
    std::vector<char> host;
    if (full) {
        const int hc[] = {0, 3, 4, 63, 67, 68, 126, 127};
        for (int c = 0; c < 128; ++c) {
            bases.push_back((uint32_t)c << 24);
            host.push_back(std::find(std::begin(hc), std::end(hc), c) != std::end(hc));
        }
    } else {
        bases = {0u, 0x7F800000u - (1u << 19)};
        host = {1, 1};
    }
    Dev<uint32_t> da((size_t)ch), dst((size_t)ch);
    Dev<int32_t> de((size_t)ch);
    Dev<uint8_t> dz((size_t)ch);
    const unsigned grid = (unsigned)((ch + 255) / 256);
    long long words = 0, finite = 0, nonfinite = 0, zero = 0, checked = 0, range = 0, host_range = 0;
    long long pm_refused = 0;
    uint32_t or_minus = 0u, or_plus = 0u;
    for (size_t bi = 0; bi < bases.size(); ++bi) {
        const uint32_t base = bases[bi];
        tv_scale_a17_iota_kernel<<<grid, 256>>>(da.p, base, ch);
        CK(cudaGetLastError());
        int rc = zkml_tv_scale_a17_clamp_dev(da.p, ch, 1, de.p, dz.p, dst.p, nullptr);
        CHECK(rc == 0, "sweep clamp rc=%d", rc);
        const VerifyOut o = run_verify(da.p, de.p, dz.p, ch, 1);
        const unsigned long long hi = (unsigned long long)base + (unsigned long long)ch;
        const unsigned long long lo = std::max<unsigned long long>(base, 0x7F800000ull);
        const unsigned long long n_bad = hi > lo ? hi - lo : 0ull;
        CHECK(o.n_bad == n_bad, "sweep base=%#x n_bad=%llu want %llu", base, o.n_bad, n_bad);
        CHECK(o.or_bad == (n_bad ? (BAD_AMAX | BAD_NZ) : 0u), "sweep base=%#x or=%#x", base, o.or_bad);
        // words 1 to B127 have e_raw below -126
        const unsigned long long r_lo = std::max<unsigned long long>(base, 1ull);
        const unsigned long long r_hi = std::min<unsigned long long>(hi, (unsigned long long)B127 + 1ull);
        range += r_hi > r_lo ? (long long)(r_hi - r_lo) : 0LL;
        words += ch;
        nonfinite += (long long)n_bad;
        zero += base == 0u;
        finite += ch - (long long)n_bad - (base == 0u);
        std::vector<int32_t> ge;
        std::vector<uint8_t> gz;
        std::vector<uint32_t> gs;
        if (host[bi]) {
            ge = de.down();
            gz = dz.down();
            gs = dst.down();
        }
        // e - 1 and e + 1 on every word: each row must be flagged
        for (int d : {-1, 2}) {
            tv_scale_a17_add_kernel<<<grid, 256>>>(de.p, d, ch);
            CK(cudaGetLastError());
            const VerifyOut t = run_verify(da.p, de.p, dz.p, ch, 1);
            CHECK(t.n_bad == (unsigned long long)ch, "sweep base=%#x e%+d refused=%llu of %lld", base, d == 2 ? 1 : -1,
                  t.n_bad, ch);
            pm_refused += (long long)t.n_bad;
            (d == 2 ? or_plus : or_minus) |= t.or_bad;
        }
        if (!host[bi]) continue;
        long long mism = 0;
        for (long long i = 0; i < ch; ++i) {
            const uint32_t a = base + (uint32_t)i;
            int v = 0;
            const int kind = spec_e(a, &v);
            bool ok;
            if (kind == 0)
                ok = ge[i] == 0 && gz[i] == 0 && gs[i] == 0u && o.row_bad[i] == 0u;
            else if (kind == 2)
                ok = ge[i] == 0 && gz[i] == 0 && gs[i] == 1u && o.row_bad[i] == (BAD_AMAX | BAD_NZ);
            else
                ok = ge[i] == clamp126(v) && gz[i] == 1 && gs[i] == 0u && o.row_bad[i] == 0u && bracket_f64(a, v);
            host_range += kind == 1 && v < UE8M0_MIN_EXP;
            mism += !ok;
        }
        checked += ch;
        g_ok += ch - mism;
        CHECK(mism == 0, "sweep base=%#x host mismatches=%lld", base, mism);
    }
    CHECK((or_minus & (BAD_RANGE | BAD_UPPER)) == (BAD_RANGE | BAD_UPPER), "sweep e-1 or=%#x", or_minus);
    CHECK((or_plus & BAD_LOWER) != 0u && (or_plus & BAD_RANGE) == 0u, "sweep e+1 or=%#x", or_plus);
    CHECK(range == (full ? (long long)B127 : (1LL << 20) - 1), "sweep range_clamped=%lld", range);
    printf("A17_CUDA sweep words=%lld finite=%lld zero=%lld nonfinite=%lld host_checked=%lld range_clamped=%lld "
           "host_range_clamped=%lld pm1_refused=%lld or_minus=%#x or_plus=%#x\n",
           words, finite, zero, nonfinite, checked, range, host_range, pm_refused, or_minus, or_plus);
}

}  // namespace

int main(int argc, char** argv) {
    const bool full = !(argc > 1 && strcmp(argv[1], "san") == 0);
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("A17_CUDA device %s sm_%d%d\n", p.name, p.major, p.minor);
    printf("A17_CUDA mode=%s mutant=%d\n", full ? "full" : "san", TV_SCALE_A17_MUTANT);
    api_refusals();
    crafted();
    range_claims();
    for (const KatShape& s : SHAPES) run_shape(s);
    CHECK(g_range_tiles > 0, "no KAT tile met the -126 clamp");
    long long tampered = 0;
    for (int c = 0; c < T_N; ++c) {
        printf("A17_CUDA tamper %s rows=%lld refused=%lld\n", T_NAMES[c], g_tampered[c], g_refused[c]);
        CHECK(g_tampered[c] > 0, "tamper class %s never ran", T_NAMES[c]);
        tampered += g_tampered[c];
    }
    printf("A17_CUDA tamper total_rows=%lld\n", tampered);
    sweep(full);
    CK(cudaDeviceSynchronize());
    printf("TV_SCALE_A17_KAT %s checks_ok=%lld checks_bad=%lld\n", g_bad == 0 ? "PASS" : "FAIL", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
#endif  // TV_SCALE_A17_HARNESS
