// LogUp* wide-exp witness, block split and pushforwards (spec 1.8, 9.7).
#include <cuda_runtime.h>
#include <stdint.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>

#include "fasr_s2a3/ext2.cuh"
#include "fasr/gl64.cuh"

namespace s2a3 {

using fasr::ext2;

constexpr uint32_t MAXB = 8;
constexpr uint32_t NS_MAX = 16;
constexpr uint32_t LB_MAX = 25;
constexpr uint32_t THREADS = 256;
constexpr uint64_t SAT = ~uint64_t(0);

// Error bits (one u32 word per batch).
constexpr uint32_t E_NONCANON = 1u;  // a score limb >= p
constexpr uint32_t E_RANGE = 2u;     // |score| >= 2^(span-1)
constexpr uint32_t E_SPAN = 4u;      // u outside [0, 2^(LB+HB))
constexpr uint32_t E_NOATT = 8u;     // a block row with no attained position
constexpr uint32_t E_DENOM = 16u;    // a row denominator >= p
constexpr uint32_t E_INDEX = 32u;    // a pushed index outside its table
constexpr uint32_t E_POINT = 64u;    // a point or batch coordinate >= p

// The cover of one head and the offsets of its blocks (public).
struct Cover {
  uint32_t ns, nb;
  uint32_t nr[MAXB], nc[MAXB], row_lo[MAXB];
  uint64_t soff[MAXB];  // stack offset, 4 * 2^n_b words per block
  uint64_t eoff[MAXB];  // element offset, 2^n_b per block
  uint64_t poff[MAXB];  // point offset, 2 n_b + 4 words per block
  uint64_t n_elems, n_stack, n_pts;
};

__device__ __forceinline__ uint64_t sat_add(uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return s < a ? SAT : s;
}

__device__ __forceinline__ uint64_t to_field(int64_t v) {
  return v >= 0 ? uint64_t(v) : fasr::GL_P - (uint64_t(0) - uint64_t(v));
}

// Centred lift of a canonical field element: v <= (p-1)/2 is v, else v - p.
__device__ __forceinline__ int64_t centred(uint64_t v) {
  const uint64_t half = (fasr::GL_P - 1) / 2;
  return v <= half ? int64_t(v) : -int64_t(fasr::GL_P - v);
}

__device__ __forceinline__ uint32_t block_of_row(const Cover& cv, uint32_t i) {
  uint32_t b = 0;
  for (uint32_t k = 0; k < cv.nb; k++) {
    bool in = cv.row_lo[k] <= i && i - cv.row_lo[k] < (1u << cv.nr[k]);
    b = in ? k : b;
  }
  return b;
}

// One thread block per row i: row max, lo, hi, denominator, then att.
__global__ void k_head(Cover cv, uint32_t lb, uint32_t hb, uint32_t span, uint32_t h,
                       const uint64_t* tab, const uint64_t* scores, uint64_t* stacks,
                       uint64_t* smax_col, uint64_t* denoms, uint32_t* err) {
  __shared__ int64_t s_max[THREADS];
  __shared__ uint64_t s_sum[THREADS];
  __shared__ uint32_t s_first[THREADS];
  const uint32_t t = threadIdx.x, i = blockIdx.x, S = 1u << cv.ns;
  const uint64_t* row = scores + uint64_t(i) * S;
  const int64_t lim = int64_t(1) << (span - 1);
  uint32_t flags = 0;
  int64_t m = INT64_MIN;
  for (uint32_t j = t; j < S; j += THREADS) {
    uint64_t v = row[j];
    bool ok = v < fasr::GL_P;
    int64_t s = ok ? centred(v) : 0;
    flags |= ok ? 0u : E_NONCANON;
    flags |= (s <= -lim || s >= lim) ? E_RANGE : 0u;
    m = (j <= i && s > m) ? s : m;
  }
  s_max[t] = m;
  __syncthreads();
  for (uint32_t d = THREADS / 2; d > 0; d >>= 1) {
    if (t < d) s_max[t] = s_max[t + d] > s_max[t] ? s_max[t + d] : s_max[t];
    __syncthreads();
  }
  const int64_t smax = s_max[0];
  const uint32_t b = block_of_row(cv, i);
  const uint32_t nc = cv.nc[b], r = i - cv.row_lo[b], cols = 1u << nc;
  const uint64_t n = uint64_t(1) << (cv.nr[b] + nc);
  uint64_t* base = stacks + cv.soff[b];
  const uint64_t off = uint64_t(1) << span, umax = uint64_t(1) << (lb + hb);
  const uint64_t lmask = (uint64_t(1) << lb) - 1;
  uint32_t first = cols;
  uint64_t dsum = 0;
  for (uint32_t c = t; c < cols; c += THREADS) {
    bool mm = c > i;
    uint64_t v = row[c];
    int64_t s = v < fasr::GL_P ? centred(v) : 0;
    uint64_t u = uint64_t(smax) - uint64_t(s) + (mm ? off : 0);
    flags |= u >= umax ? E_SPAN : 0u;
    uint64_t lo = u & lmask, hi = u >> lb;
    uint64_t e = tab[lo];
    e = (!mm && hi == 0) ? e : 0;
    first = (!mm && u == 0 && c < first) ? c : first;
    dsum = sat_add(dsum, e);
    uint64_t x = uint64_t(c) + (uint64_t(r) << nc);
    base[x] = lo;
    base[n + x] = hi;
    base[3 * n + x] = 0;
  }
  s_sum[t] = dsum;
  s_first[t] = first;
  __syncthreads();
  for (uint32_t d = THREADS / 2; d > 0; d >>= 1) {
    if (t < d) {
      s_sum[t] = sat_add(s_sum[t], s_sum[t + d]);
      s_first[t] = s_first[t + d] < s_first[t] ? s_first[t + d] : s_first[t];
    }
    __syncthreads();
  }
  const uint32_t fst = s_first[0];
  for (uint32_t c = t; c < cols; c += THREADS) {
    uint64_t x = uint64_t(c) + (uint64_t(r) << nc);
    base[2 * n + x] = c == fst ? 1u : 0u;
  }
  if (t == 0) {
    uint64_t d = s_sum[0];
    flags |= fst == cols ? E_NOATT : 0u;
    flags |= d >= fasr::GL_P ? E_DENOM : 0u;
    smax_col[uint64_t(i) + (uint64_t(h) << cv.ns)] = to_field(smax);
    denoms[(uint64_t(h) << cv.ns) + i] = d < fasr::GL_P ? d : 0;
  }
  if (flags) atomicOr(err, flags);
}

__device__ __forceinline__ ext2 ld_e2(const uint64_t* p) { return ext2{p[0], p[1]}; }

// Per element: keys lo, hi and values beta_lo eq(rho_b, x), beta_hi eq(..).
__global__ void k_pairs(Cover cv, uint32_t lb, uint32_t hb, const uint64_t* stacks,
                        const uint64_t* pts, uint32_t* keys_lo, ext2* vals_lo, uint32_t* keys_hi,
                        ext2* vals_hi, uint32_t* err) {
  uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= cv.n_elems) return;
  uint32_t b = 0;
  for (uint32_t k = 1; k < cv.nb; k++) b = t >= cv.eoff[k] ? k : b;
  const uint32_t nv = cv.nr[b] + cv.nc[b];
  const uint64_t xl = t - cv.eoff[b], n = uint64_t(1) << nv;
  const uint64_t* P = pts + cv.poff[b];
  uint32_t flags = 0;
  if (xl == 0) {
    for (uint32_t k = 0; k < 2 * nv + 4; k++) flags |= P[k] < fasr::GL_P ? 0u : E_POINT;
  }
  const ext2 one = fasr::e2_from_base(1);
  ext2 eq = one;
  for (uint32_t k = 0; k < nv; k++) {
    ext2 rk = ld_e2(P + 2 * k);
    eq = fasr::e2_mul(eq, ((xl >> k) & 1) ? rk : fasr::e2_sub(one, rk));
  }
  uint64_t lo = stacks[cv.soff[b] + xl], hi = stacks[cv.soff[b] + n + xl];
  bool okl = lo < (uint64_t(1) << lb), okh = hi < (uint64_t(1) << hb);
  flags |= (okl && okh) ? 0u : E_INDEX;
  const ext2 z = fasr::e2_from_base(0);
  keys_lo[t] = okl ? uint32_t(lo) : 0u;
  keys_hi[t] = okh ? uint32_t(hi) : 0u;
  vals_lo[t] = okl ? fasr::e2_mul(ld_e2(P + 2 * nv), eq) : z;
  vals_hi[t] = okh ? fasr::e2_mul(ld_e2(P + 2 * nv + 2), eq) : z;
  if (flags) atomicOr(err, flags);
}

// y[key[t]] += agg[t] for the runs of one reduce by key (keys are unique).
__global__ void k_acc(const uint32_t* keys, const ext2* agg, const int* nruns, uint64_t cap,
                      ext2* y) {
  uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t nr = uint64_t(*nruns);
  if (t >= cap || t >= nr) return;
  uint32_t k = keys[t];
  y[k] = fasr::e2_add(y[k], agg[t]);
}

// Per element: eq(r_e, c + S (row_lo_b + r)) (1 - mm) TabExp[lo] [hi == 0].
__global__ void k_split(Cover cv, uint32_t lb, uint32_t hb, const uint64_t* tab,
                        const uint64_t* stacks, const uint64_t* re, ext2* vals, uint32_t* err) {
  uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= cv.n_elems) return;
  uint32_t b = 0;
  for (uint32_t k = 1; k < cv.nb; k++) b = t >= cv.eoff[k] ? k : b;
  const uint32_t nc = cv.nc[b], nv = cv.nr[b] + nc;
  const uint64_t xl = t - cv.eoff[b], n = uint64_t(1) << nv;
  const uint64_t c = xl & ((uint64_t(1) << nc) - 1), r = xl >> nc;
  const uint64_t row = cv.row_lo[b] + r, pos = c + (row << cv.ns);
  uint32_t flags = 0;
  if (t == 0) {
    for (uint32_t k = 0; k < 4 * cv.ns; k++) flags |= re[k] < fasr::GL_P ? 0u : E_POINT;
  }
  const ext2 one = fasr::e2_from_base(1);
  ext2 w = one;
  for (uint32_t k = 0; k < 2 * cv.ns; k++) {
    ext2 rk = ld_e2(re + 2 * k);
    w = fasr::e2_mul(w, ((pos >> k) & 1) ? rk : fasr::e2_sub(one, rk));
  }
  uint64_t lo = stacks[cv.soff[b] + xl], hi = stacks[cv.soff[b] + n + xl];
  bool okl = lo < (uint64_t(1) << lb), okh = hi < (uint64_t(1) << hb);
  flags |= (okl && okh) ? 0u : E_INDEX;
  uint64_t e = okl ? tab[lo] : 0;
  e = (c <= row && hi == 0) ? e : 0;
  vals[t] = fasr::e2_scale(w, e);
  if (flags) atomicOr(err, flags);
}

struct E2Add {
  __device__ __forceinline__ ext2 operator()(const ext2& a, const ext2& b) const {
    return fasr::e2_add(a, b);
  }
};

inline bool stream_ok(cudaStream_t st) {
  return st != 0 && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

// The cover from (nr, nc, row_lo) triples; false fails a 9.7 R-a assert.
inline bool make_cover(uint32_t ns, const uint32_t* desc, uint32_t nb, Cover* cv) {
  if (ns < 1 || ns > NS_MAX || desc == NULL || nb < 1 || nb > MAXB) return false;
  cv->ns = ns;
  cv->nb = nb;
  uint64_t next = 0, so = 0, eo = 0, po = 0;
  for (uint32_t k = 0; k < nb; k++) {
    uint32_t nr = desc[3 * k], nc = desc[3 * k + 1], rl = desc[3 * k + 2];
    if (nr > ns || nc > ns || rl != next || rl % (1u << nr) != 0) return false;
    if (uint64_t(rl) + (uint64_t(1) << nr) > (uint64_t(1) << nc)) return false;
    cv->nr[k] = nr;
    cv->nc[k] = nc;
    cv->row_lo[k] = rl;
    cv->soff[k] = so;
    cv->eoff[k] = eo;
    cv->poff[k] = po;
    uint64_t n = uint64_t(1) << (nr + nc);
    so += 4 * n;
    eo += n;
    po += 2 * uint64_t(nr + nc) + 4;
    next += uint64_t(1) << nr;
  }
  if (next != (uint64_t(1) << ns) || eo >= (uint64_t(1) << 31)) return false;
  for (uint32_t k = nb; k < MAXB; k++) {
    cv->nr[k] = cv->nc[k] = cv->row_lo[k] = 0;
    cv->soff[k] = cv->eoff[k] = cv->poff[k] = 0;
  }
  cv->n_elems = eo;
  cv->n_stack = so;
  cv->n_pts = po;
  return true;
}

inline bool bits_ok(uint32_t lb, uint32_t hb, uint32_t span) {
  return lb >= 1 && lb <= LB_MAX && hb >= 1 && hb <= 31 && lb + hb <= 62 && span >= 1 &&
         span < lb + hb;
}

// Temp bytes of the cub calls of a push or a split over n items (the max).
inline cudaError_t cub_bytes(int n, uint32_t lb, uint32_t hb, size_t* out) {
  size_t a = 0, c = 0, d = 0;
  cudaError_t e = cub::DeviceRadixSort::SortPairs(NULL, a, (const uint32_t*)NULL, (uint32_t*)NULL,
                                                  (const ext2*)NULL, (ext2*)NULL, n, 0, int(lb));
  if (e != cudaSuccess) return e;
  e = cub::DeviceRadixSort::SortPairs(NULL, c, (const uint32_t*)NULL, (uint32_t*)NULL,
                                      (const ext2*)NULL, (ext2*)NULL, n, 0, int(hb));
  if (e != cudaSuccess) return e;
  e = cub::DeviceReduce::ReduceByKey(NULL, d, (const uint32_t*)NULL, (uint32_t*)NULL,
                                     (const ext2*)NULL, (ext2*)NULL, (int*)NULL, E2Add(), n);
  if (e != cudaSuccess) return e;
  size_t f = 0;
  e = cub::DeviceReduce::Reduce(NULL, f, (const ext2*)NULL, (ext2*)NULL, n, E2Add(),
                                fasr::e2_from_base(0));
  if (e != cudaSuccess) return e;
  size_t m = a > c ? a : c;
  m = m > d ? m : d;
  *out = m > f ? m : f;
  return cudaSuccess;
}

// Sort (keys, vals) on the index, reduce by key, add the runs into y.
inline cudaError_t push_one(const uint32_t* keys, const ext2* vals, uint32_t bits, int n,
                            uint32_t* ks, ext2* vs, uint32_t* uk, ext2* agg, int* nruns,
                            void* temp, size_t temp_bytes, ext2* y, cudaStream_t st) {
  size_t tb = temp_bytes;
  cudaError_t e =
      cub::DeviceRadixSort::SortPairs(temp, tb, keys, ks, vals, vs, n, 0, int(bits), st);
  if (e != cudaSuccess) return e;
  tb = temp_bytes;
  e = cub::DeviceReduce::ReduceByKey(temp, tb, ks, uk, vs, agg, nruns, E2Add(), n, st);
  if (e != cudaSuccess) return e;
  unsigned g = unsigned((uint64_t(n) + THREADS - 1) / THREADS);
  k_acc<<<g, THREADS, 0, st>>>(uk, agg, nruns, uint64_t(n), y);
  return cudaGetLastError();
}

}  // namespace s2a3

extern "C" int zkml_1to1_s2a3_clear_error(void) { return (int)cudaGetLastError(); }

// The twin's own non-blocking stream (tests only; the twin uses K2's).
extern "C" int zkml_1to1_s2a3_stream_create(cudaStream_t* out) {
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

// Boundary sync of the twin stream (setup and checks, never captured).
extern "C" int zkml_1to1_s2a3_sync(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  return (int)cudaStreamSynchronize(st);
}

// Temp bytes of one push or split over n items (setup only).
extern "C" int zkml_1to1_s2a3_temp_bytes(int64_t n, uint32_t lb, uint32_t hb, size_t* out) {
  (void)cudaGetLastError();
  if (out == NULL) return -12;
  *out = 0;
  if (n <= 0 || n >= (int64_t(1) << 31)) return -13;
  if (!s2a3::bits_ok(lb, hb, lb + hb - 1)) return -11;
  return (int)s2a3::cub_bytes(int(n), lb, hb, out);
}

// Witness of head h: stacks, smax_col[row + S h], denoms[S h + row].
extern "C" int zkml_1to1_s2a3_witness(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb,
                                      uint32_t hb, uint32_t span, uint32_t heads, uint32_t h,
                                      const uint64_t* tab, const uint64_t* scores,
                                      uint64_t* stacks, uint64_t* smax_col, uint64_t* denoms,
                                      uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  s2a3::Cover cv;
  if (!s2a3::make_cover(ns, desc, nb, &cv) || !s2a3::bits_ok(lb, hb, span)) return -11;
  if (heads < 1 || h >= heads) return -11;
  if (!tab || !scores || !stacks || !smax_col || !denoms || !err) return -12;
  s2a3::k_head<<<1u << ns, s2a3::THREADS, 0, st>>>(cv, lb, hb, span, h, tab, scores, stacks,
                                                   smax_col, denoms, err);
  return (int)cudaGetLastError();
}

// Adds head h pushforwards into y_lo, y_hi; pts = per block rho_b, betas.
extern "C" int zkml_1to1_s2a3_push(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb,
                                   uint32_t hb, const uint64_t* stacks, const uint64_t* pts,
                                   uint32_t* keys_lo, uint64_t* vals_lo, uint32_t* keys_hi,
                                   uint64_t* vals_hi, uint32_t* keys_s, uint64_t* vals_s,
                                   uint32_t* keys_u, uint64_t* aggs, int* nruns, void* temp,
                                   size_t temp_bytes, uint64_t* y_lo, uint64_t* y_hi,
                                   uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  s2a3::Cover cv;
  if (!s2a3::make_cover(ns, desc, nb, &cv) || !s2a3::bits_ok(lb, hb, lb + hb - 1)) return -11;
  if (!stacks || !pts || !keys_lo || !vals_lo || !keys_hi || !vals_hi || !keys_s || !vals_s ||
      !keys_u || !aggs || !nruns || !temp || !y_lo || !y_hi || !err) {
    return -12;
  }
  using fasr::ext2;
  int n = int(cv.n_elems);
  unsigned g = unsigned((cv.n_elems + s2a3::THREADS - 1) / s2a3::THREADS);
  ext2* vl = reinterpret_cast<ext2*>(vals_lo);
  ext2* vh = reinterpret_cast<ext2*>(vals_hi);
  ext2* vs = reinterpret_cast<ext2*>(vals_s);
  ext2* ag = reinterpret_cast<ext2*>(aggs);
  s2a3::k_pairs<<<g, s2a3::THREADS, 0, st>>>(cv, lb, hb, stacks, pts, keys_lo, vl, keys_hi, vh,
                                            err);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  e = s2a3::push_one(keys_lo, vl, lb, n, keys_s, vs, keys_u, ag, nruns, temp, temp_bytes,
                     reinterpret_cast<ext2*>(y_lo), st);
  if (e != cudaSuccess) return (int)e;
  e = s2a3::push_one(keys_hi, vh, hb, n, keys_s, vs, keys_u, ag, nruns, temp, temp_bytes,
                     reinterpret_cast<ext2*>(y_hi), st);
  return (int)e;
}

// Block split of head h: v_parts[b] = sum_x W_b(x) e(x); re = r_e, 2 ns E.
extern "C" int zkml_1to1_s2a3_split(uint32_t ns, const uint32_t* desc, uint32_t nb, uint32_t lb,
                                    uint32_t hb, const uint64_t* tab, const uint64_t* stacks,
                                    const uint64_t* re, uint64_t* vals, void* temp,
                                    size_t temp_bytes, uint64_t* v_parts, uint32_t* err,
                                    cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  s2a3::Cover cv;
  if (!s2a3::make_cover(ns, desc, nb, &cv) || !s2a3::bits_ok(lb, hb, lb + hb - 1)) return -11;
  if (!tab || !stacks || !re || !vals || !temp || !v_parts || !err) return -12;
  using fasr::ext2;
  ext2* v = reinterpret_cast<ext2*>(vals);
  ext2* out = reinterpret_cast<ext2*>(v_parts);
  unsigned g = unsigned((cv.n_elems + s2a3::THREADS - 1) / s2a3::THREADS);
  s2a3::k_split<<<g, s2a3::THREADS, 0, st>>>(cv, lb, hb, tab, stacks, re, v, err);
  cudaError_t e = cudaGetLastError();
  for (uint32_t b = 0; b < cv.nb && e == cudaSuccess; b++) {
    size_t tb = temp_bytes;
    int n = int(uint64_t(1) << (cv.nr[b] + cv.nc[b]));
    e = cub::DeviceReduce::Reduce(temp, tb, v + cv.eoff[b], out + b, n, s2a3::E2Add(),
                                  fasr::e2_from_base(0), st);
  }
  return (int)e;
}

// R-11 capture: global mode, so any alloc, sync or host copy voids it.
extern "C" int zkml_1to1_s2a3_capture_begin(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  return (int)cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
}

// *active = 1 while st captures, 0 when not, -1 when the capture was voided.
extern "C" int zkml_1to1_s2a3_capture_status(cudaStream_t st, int* active) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  if (active == NULL) return -12;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  cudaError_t e = cudaStreamIsCapturing(st, &cs);
  if (e != cudaSuccess) return (int)e;
  *active = cs == cudaStreamCaptureStatusActive ? 1 : (cs == cudaStreamCaptureStatusNone ? 0 : -1);
  return 0;
}

// Ends the capture on st, counts the graph nodes and instantiates it.
extern "C" int zkml_1to1_s2a3_capture_end(cudaStream_t st, cudaGraphExec_t* out, size_t* nodes) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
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

extern "C" int zkml_1to1_s2a3_graph_launch(cudaGraphExec_t x, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  if (x == NULL) return -12;
  return (int)cudaGraphLaunch(x, st);
}

extern "C" int zkml_1to1_s2a3_graph_destroy(cudaGraphExec_t x) {
  (void)cudaGetLastError();
  if (x == NULL) return 0;
  return (int)cudaGraphExecDestroy(x);
}

// Async byte fill on st (zeroing at a batch start; test poison).
extern "C" int zkml_1to1_s2a3_fill(void* dst, int byte, size_t bytes, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  if (dst == NULL) return -12;
  return (int)cudaMemsetAsync(dst, byte, bytes, st);
}

// Destroys a test stream made by zkml_1to1_s2a3_stream_create.
extern "C" int zkml_1to1_s2a3_stream_destroy(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a3::stream_ok(st)) return -10;
  return (int)cudaStreamDestroy(st);
}
