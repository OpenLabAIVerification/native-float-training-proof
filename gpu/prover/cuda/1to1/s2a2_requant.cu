// Form-H requant witness twin (spec 1.7.1, 5, 9.1).
#include <cuda_runtime.h>
#include <stdint.h>

namespace s2a2 {

constexpr uint64_t P = 0xFFFFFFFF00000001ull;
constexpr uint64_t HALF = (P - 1) / 2;  // largest non-negative centred value
constexpr uint32_t SPLIT = 24;          // low-limb width of every leg (9.1)
constexpr uint64_t LO_MASK = (uint64_t(1) << SPLIT) - 1;

// Columns of n words: the 5 slots in 9.1 order, q, then A'_hi and B'_hi.
constexpr int C_SIGMA = 0, C_MLO = 1, C_MHI = 2, C_ALO = 3, C_BLO = 4;
constexpr int C_Q = 5, C_AHI = 6, C_BHI = 7, N_COLS = 8;

// Row words: D, floor((D-1)/2), floor(D/2), floor((2^64-1)/D).
constexpr int R_D = 0, R_H1 = 1, R_H2 = 2, R_RCP = 3, N_RW = 4;

// Error bits of the one u32 word per call.
constexpr uint32_t E_DENOM = 1u;     // a row with D outside [1, 2^dmb]
constexpr uint32_t E_QWIDE = 2u;     // an element with |q| >= 2^qb
constexpr uint32_t E_NONCANON = 4u;  // an input z >= p

constexpr int TPB = 256;
constexpr int MAX_BLOCKS = 4096;

// 24 < qb, 24 < dmb <= 32 and (2^qb - 1) 2^dmb + 2^(dmb-1) <= (p-1)/2.
__host__ __device__ inline bool params_ok(uint32_t dmb, uint32_t qb) {
  if (!(SPLIT < qb && SPLIT < dmb && dmb <= 32)) return false;
  if (qb > 62) return false;
  // The left side equals 2^(qb+dmb) - 2^(dmb-1).
  uint32_t e = qb + dmb;
  if (e > 63) return false;
  uint64_t y = (uint64_t(1) << e) - (uint64_t(1) << (dmb - 1));
  return y <= HALF;
}

__host__ __device__ inline bool shape_ok(uint32_t n_vars, uint32_t row_vars) {
  return n_vars <= 40 && row_vars <= n_vars;
}

__device__ __forceinline__ uint64_t sel(uint64_t c, uint64_t a, uint64_t b) {
  // c is 0 or 1; no branch.
  uint64_t m = 0ull - c;
  return (a & m) | (b & ~m);
}

__device__ __forceinline__ uint32_t warp_or(uint32_t v) {
  for (int k = 16; k > 0; k >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, k);
  return v;
}

// Public row constants and the D screen.
__global__ void k_req_rows(const uint64_t* __restrict__ d, uint64_t rows, uint32_t dmb,
                           uint64_t* __restrict__ rw, uint32_t* __restrict__ err) {
  uint32_t bad = 0;
  const uint64_t max_d = uint64_t(1) << dmb;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride) {
    uint64_t dv = d[r];
    uint64_t ok = (dv >= 1 && dv <= max_d) ? 1ull : 0ull;
    bad |= uint32_t(ok ^ 1ull) * E_DENOM;
    uint64_t ds = sel(ok, dv, 1ull);
    uint64_t* o = rw + r * N_RW;
    o[R_D] = ds;
    o[R_H1] = (ds - 1) >> 1;
    o[R_H2] = ds >> 1;
    o[R_RCP] = 0xFFFFFFFFFFFFFFFFull / ds;
  }
  uint32_t w = warp_or(bad);
  if ((threadIdx.x & 31) == 0 && w != 0) atomicOr(err, w);
}

// z is secret: selects and fixed arithmetic; only the public row picks memory.
__global__ void k_req_witness(const uint64_t* __restrict__ z, uint64_t n, uint32_t col_vars,
                              uint32_t qb, const uint64_t* __restrict__ rw,
                              uint64_t* __restrict__ cols, uint32_t* __restrict__ err) {
  uint32_t bad = 0;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const uint64_t* row = rw + (i >> col_vars) * N_RW;
    const uint64_t dv = row[R_D], h1 = row[R_H1], h2 = row[R_H2], rcp = row[R_RCP];
    uint64_t zi = z[i];
    uint64_t canon = zi < P ? 1ull : 0ull;
    bad |= uint32_t(canon ^ 1ull) * E_NONCANON;
    zi = sel(canon, zi, 0ull);
    // Honest sign: sigma = [centred z < 0]; a = |centred z|.
    uint64_t sigma = zi > HALF ? 1ull : 0ull;
    uint64_t a = sel(sigma, P - zi, zi);
    // Ties toward zero: m = floor((a + h1) / D); the estimate is low by <= 1.
    uint64_t num = a + h1;
    uint64_t m = __umul64hi(num, rcp);
    uint64_t rem = num - m * dv;
    m += rem >= dv ? 1ull : 0ull;
    bad |= uint32_t((m >> qb) != 0 ? 1u : 0u) * E_QWIDE;
    // A' = a - m D + h1 and B' = h2 + m D - a, both in [0, D-1].
    uint64_t ap = num - m * dv;
    uint64_t bp = h2 + m * dv - a;
    uint64_t q = sel(sigma & (m != 0 ? 1ull : 0ull), P - m, m);
    cols[C_SIGMA * n + i] = sigma;
    cols[C_MLO * n + i] = m & LO_MASK;
    cols[C_MHI * n + i] = m >> SPLIT;
    cols[C_ALO * n + i] = ap & LO_MASK;
    cols[C_BLO * n + i] = bp & LO_MASK;
    cols[C_Q * n + i] = q;
    cols[C_AHI * n + i] = ap >> SPLIT;
    cols[C_BHI * n + i] = bp >> SPLIT;
  }
  uint32_t w = warp_or(bad);
  if ((threadIdx.x & 31) == 0 && w != 0) atomicOr(err, w);
}

inline bool stream_ok(cudaStream_t st) {
  return st != NULL && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

inline int blocks_for(uint64_t n) {
  uint64_t b = (n + TPB - 1) / TPB;
  if (b < 1) b = 1;
  if (b > MAX_BLOCKS) b = MAX_BLOCKS;
  return int(b);
}

}  // namespace s2a2

extern "C" int zkml_1to1_s2a2_clear_error(void) {
  return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_s2a2_params_ok(uint32_t dmb, uint32_t qb) {
  (void)cudaGetLastError();
  return s2a2::params_ok(dmb, qb) ? 1 : 0;
}

extern "C" int zkml_1to1_s2a2_stream_create(cudaStream_t* out) {
  (void)cudaGetLastError();
  if (out == NULL) return -12;
  *out = NULL;
  cudaError_t e = cudaStreamCreateWithFlags(out, cudaStreamNonBlocking);
  if (e != cudaSuccess) {
    *out = NULL;
    (void)cudaGetLastError();
    return (int)e;
  }
  return 0;
}

// Boundary sync only, never inside a captured region.
extern "C" int zkml_1to1_s2a2_sync(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  return (int)cudaStreamSynchronize(st);
}

// Zeroes err, then the row and element passes on st; no sync, no alloc.
extern "C" int zkml_1to1_s2a2_requant(uint32_t dmb, uint32_t qb, uint32_t n_vars,
                                      uint32_t row_vars, const uint64_t* d, const uint64_t* z,
                                      uint64_t* rw, uint64_t* cols, uint32_t* err,
                                      cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (!s2a2::params_ok(dmb, qb) || !s2a2::shape_ok(n_vars, row_vars)) return -11;
  if (!d || !z || !rw || !cols || !err) return -12;
  const uint64_t n = uint64_t(1) << n_vars, rows = uint64_t(1) << row_vars;
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return (int)e;
  s2a2::k_req_rows<<<s2a2::blocks_for(rows), s2a2::TPB, 0, st>>>(d, rows, dmb, rw, err);
  e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  s2a2::k_req_witness<<<s2a2::blocks_for(n), s2a2::TPB, 0, st>>>(z, n, n_vars - row_vars, qb, rw,
                                                                cols, err);
  return (int)cudaGetLastError();
}

// Graph capture helpers for the capture tests.
extern "C" int zkml_1to1_s2a2_capture_begin(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  return (int)cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
}

// *active: 1 capturing, 0 not, -1 the capture was voided.
extern "C" int zkml_1to1_s2a2_capture_status(cudaStream_t st, int* active) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (active == NULL) return -12;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  cudaError_t e = cudaStreamIsCapturing(st, &cs);
  if (e != cudaSuccess) return (int)e;
  *active = cs == cudaStreamCaptureStatusActive ? 1 : (cs == cudaStreamCaptureStatusNone ? 0 : -1);
  return 0;
}

// Ends the capture, counts the graph nodes and instantiates it.
extern "C" int zkml_1to1_s2a2_capture_end(cudaStream_t st, cudaGraphExec_t* out, size_t* nodes) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (out == NULL || nodes == NULL) return -12;
  *out = NULL;
  *nodes = 0;
  cudaGraph_t g = NULL;
  cudaError_t e = cudaStreamEndCapture(st, &g);
  if (e != cudaSuccess) {
    if (g != NULL) (void)cudaGraphDestroy(g);
    (void)cudaGetLastError();
    return (int)e;
  }
  e = cudaGraphGetNodes(g, NULL, nodes);
  if (e == cudaSuccess) e = cudaGraphInstantiate(out, g, 0);
  (void)cudaGraphDestroy(g);
  if (e != cudaSuccess) {
    *out = NULL;
    (void)cudaGetLastError();
  }
  return (int)e;
}

extern "C" int zkml_1to1_s2a2_graph_launch(cudaGraphExec_t x, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (x == NULL) return -12;
  return (int)cudaGraphLaunch(x, st);
}

extern "C" int zkml_1to1_s2a2_graph_destroy(cudaGraphExec_t x) {
  (void)cudaGetLastError();
  if (x == NULL) return 0;
  return (int)cudaGraphExecDestroy(x);
}

// Async fill and device copy on st, for test poison and input swaps.
extern "C" int zkml_1to1_s2a2_fill(void* dst, int byte, size_t bytes, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (dst == NULL) return -12;
  return (int)cudaMemsetAsync(dst, byte, bytes, st);
}

extern "C" int zkml_1to1_s2a2_copy(void* dst, const void* src, size_t bytes, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  if (dst == NULL || src == NULL) return -12;
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st);
}

extern "C" int zkml_1to1_s2a2_stream_destroy(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a2::stream_ok(st)) return -10;
  return (int)cudaStreamDestroy(st);
}
