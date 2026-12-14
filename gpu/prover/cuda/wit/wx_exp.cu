// WX: device glue for the P2 exp witness. The witness kernel is the A3 twin
// (cuda/1to1/s2a3_exp.cu); these 2 kernels feed and check it.
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <vector>

#include "fasr/gl64.cuh"

namespace wx {

constexpr uint32_t E_NONCANON = 1u;
constexpr uint32_t E_PORT = 128u;  // the port's exp value differs from TabExp[lo]

__device__ __forceinline__ int64_t centred(uint64_t v) {
  const uint64_t half = (fasr::GL_P - 1) / 2;
  return v <= half ? int64_t(v) : -int64_t(fasr::GL_P - v);
}

// score = (x - mask) 2^f mod p: D1's lifted integer score, as a field word.
__global__ void k_score(const uint64_t* x, const uint64_t* mask, uint64_t two_f, uint64_t n,
                        uint64_t* out, uint32_t* err) {
  uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n) return;
  uint64_t a = x[t], m = mask[t];
  bool ok = a < fasr::GL_P && m < fasr::GL_P;
  out[t] = ok ? fasr::gl_mul(fasr::gl_sub(a, m), two_f) : 0;
  if (!ok) atomicOr(err, E_NONCANON);
}

// Every cell: the port's exp value is TabExp[lo] [hi == 0] if c <= i, else 0.
__global__ void k_ecmp(uint32_t ns, uint32_t lb, const uint64_t* scores, const uint64_t* smax,
                       const uint64_t* tab, const uint64_t* e_port, uint32_t* err) {
  const uint32_t i = blockIdx.x, S = 1u << ns;
  const uint64_t lmask = (uint64_t(1) << lb) - 1;
  const int64_t m = centred(smax[i]);
  uint32_t flags = 0;
  for (uint32_t c = threadIdx.x; c < S; c += blockDim.x) {
    uint64_t u = uint64_t(m) - uint64_t(centred(scores[uint64_t(i) * S + c]));
    uint64_t lo = u & lmask, hi = u >> lb;
    // Constant flow: lo is masked into the table, the select is a mask.
    uint64_t e = tab[lo] & (0 - (uint64_t(c <= i) & uint64_t(hi == 0)));
    flags |= e_port[uint64_t(i) * S + c] == e ? 0u : E_PORT;
  }
  if (flags) atomicOr(err, flags);
}


// K-ATTN D_b check: den[i] == lo[i] and hi[i] == 0 (the port's u128 value as 2
// words). Only the refusal word leaves; no branch or index depends on a value.
constexpr uint32_t E_DEN = 256u;
__global__ void k_dcmp(const uint64_t* den, const uint64_t* exp, uint64_t n, uint32_t* err) {
  uint32_t flags = 0;
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t d = den[x], lo = exp[x], hi = exp[n + x];
    flags |= ((d ^ lo) | hi) != 0 ? E_DEN : 0u;
  }
  if (flags) atomicOr(err, flags);
}

// Handoff kernels (WX s2): the consumers read the device stack, not host copies.
constexpr uint32_t E_INDEX = 2u;

// lo, hi, att (canonical words) to 5 lifted slots [v, 0, 0]: A = TabExp[lo], Bz = (hi == 0).
// The TabExp read at the secret index lo is register row WX-3 (gather).
__global__ void k_slots(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                        const uint64_t* att, uint64_t n, uint64_t* oa, uint64_t* obz, uint64_t* oatt,
                        uint64_t* olo, uint64_t* ohi, uint32_t* err) {
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t l = lo[x], h = hi[x], t = att[x];
    bool bad_i = l >= (uint64_t(1) << lb);
    bool bad_w = l >= fasr::GL_P || h >= fasr::GL_P || t >= fasr::GL_P;
    // Constant flow: the gather index is masked in range; a mask zeroes bad_i.
    uint64_t a = tab[l & ((uint64_t(1) << lb) - 1)] & (0 - uint64_t(!bad_i));
    uint64_t z = (h == 0) ? 1 : 0;
    if (bad_i) atomicOr(err, E_INDEX);
    if (bad_w) atomicOr(err, E_NONCANON);
    oa[3 * x] = a; oa[3 * x + 1] = 0; oa[3 * x + 2] = 0;
    obz[3 * x] = z; obz[3 * x + 1] = 0; obz[3 * x + 2] = 0;
    oatt[3 * x] = t; oatt[3 * x + 1] = 0; oatt[3 * x + 2] = 0;
    olo[3 * x] = l; olo[3 * x + 1] = 0; olo[3 * x + 2] = 0;
    ohi[3 * x] = h; ohi[3 * x + 1] = 0; ohi[3 * x + 2] = 0;
  }
}

// e = (1 - mm) A Bz of a block as canonical words (register row WX-4, gather).
__global__ void k_e(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                    uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* out, uint32_t* err) {
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t l = lo[x];
    bool bad_i = l >= (uint64_t(1) << lb);
    if (bad_i) atomicOr(err, E_INDEX);
    uint64_t a = tab[l & ((uint64_t(1) << lb) - 1)] & (0 - uint64_t(!bad_i));
    bool mm = (x & ((uint64_t(1) << nc) - 1)) > row_lo + (x >> nc);
    out[x] = (!mm && hi[x] == 0) ? a : 0;
  }
}

// Public mask columns of a block (1 - mm and mm) as lifted slots.
__global__ void k_mask(uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* omm1, uint64_t* omm) {
  for (uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; x < n;
       x += uint64_t(gridDim.x) * blockDim.x) {
    uint64_t m = (x & ((uint64_t(1) << nc) - 1)) > row_lo + (x >> nc) ? 1 : 0;
    omm1[3 * x] = 1 - m; omm1[3 * x + 1] = 0; omm1[3 * x + 2] = 0;
    omm[3 * x] = m; omm[3 * x + 1] = 0; omm[3 * x + 2] = 0;
  }
}

// T-SC1 launch log: (id, grid, block, dynamic smem or bytes) in issue order.
static std::mutex g_m;
static std::vector<uint32_t> g_log;
static bool g_on = false;
static void wlog(uint32_t id, uint64_t a, uint32_t b, uint32_t c) {
  std::lock_guard<std::mutex> l(g_m);
  if (!g_on) return;
  g_log.push_back(id); g_log.push_back(uint32_t(a)); g_log.push_back(b); g_log.push_back(c);
}

}  // namespace wx

extern "C" int zkml_wx_score(const uint64_t* x, const uint64_t* mask, uint64_t two_f, uint64_t n,
                             uint64_t* out, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!x || !mask || !out || !err) return -12;
  wx::wlog(1, (n + 255) / 256, 256, 0);
  wx::k_score<<<unsigned((n + 255) / 256), 256, 0, st>>>(x, mask, two_f, n, out, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_ecmp(uint32_t ns, uint32_t lb, const uint64_t* scores, const uint64_t* smax,
                            const uint64_t* tab, const uint64_t* e_port, uint32_t* err,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (ns < 1 || ns > 16 || lb < 1 || lb > 25) return -11;
  if (!scores || !smax || !tab || !e_port || !err) return -12;
  wx::wlog(2, 1u << ns, 256, 0);
  wx::k_ecmp<<<1u << ns, 256, 0, st>>>(ns, lb, scores, smax, tab, e_port, err);
  return (int)cudaGetLastError();
}

static inline unsigned wx_grid(uint64_t n) {
  uint64_t g = (n + 255) / 256;
  return unsigned(g > 65535 ? 65535 : (g ? g : 1));
}

extern "C" int zkml_wx_slots(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                             const uint64_t* att, uint64_t n, uint64_t* oa, uint64_t* obz, uint64_t* oatt,
                             uint64_t* olo, uint64_t* ohi, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (lb < 1 || lb > 25) return -11;
  if (!tab || !lo || !hi || !att || !oa || !obz || !oatt || !olo || !ohi || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(3, wx_grid(n), 256, 0);
  wx::k_slots<<<wx_grid(n), 256, 0, st>>>(tab, lb, lo, hi, att, n, oa, obz, oatt, olo, ohi, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_e(const uint64_t* tab, uint32_t lb, const uint64_t* lo, const uint64_t* hi,
                         uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* out, uint32_t* err,
                         cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (lb < 1 || lb > 25) return -11;
  if (!tab || !lo || !hi || !out || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(4, wx_grid(n), 256, 0);
  wx::k_e<<<wx_grid(n), 256, 0, st>>>(tab, lb, lo, hi, nc, row_lo, n, out, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_mask(uint32_t nc, uint64_t row_lo, uint64_t n, uint64_t* omm1, uint64_t* omm,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!omm1 || !omm) return -12;
  if (n == 0) return 0;
  wx::wlog(5, wx_grid(n), 256, 0);
  wx::k_mask<<<wx_grid(n), 256, 0, st>>>(nc, row_lo, n, omm1, omm);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_dcmp(const uint64_t* den, const uint64_t* exp, uint64_t n, uint32_t* err,
                            cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!den || !exp || !err) return -12;
  if (n == 0) return 0;
  wx::wlog(7, wx_grid(n), 256, 0);
  wx::k_dcmp<<<wx_grid(n), 256, 0, st>>>(den, exp, n, err);
  return (int)cudaGetLastError();
}

extern "C" int zkml_wx_copy(const uint64_t* src, uint64_t* dst, uint64_t n, cudaStream_t st) {
  (void)cudaGetLastError();
  if (st == 0 || st == cudaStreamLegacy || st == cudaStreamPerThread) return -10;
  if (!src || !dst) return -12;
  if (n == 0) return 0;
  wx::wlog(6, uint32_t(8 * n), uint32_t((8 * n) >> 32), 0);
  return (int)cudaMemcpyAsync(dst, src, 8 * n, cudaMemcpyDeviceToDevice, st);
}

extern "C" void zkml_wx_log(int on) {
  std::lock_guard<std::mutex> l(wx::g_m);
  if (on) wx::g_log.clear();
  wx::g_on = on != 0;
}

// Words logged so far (4 per launch); copies min(cap, n) words to out.
extern "C" uint64_t zkml_wx_log_read(uint32_t* out, uint64_t cap) {
  std::lock_guard<std::mutex> l(wx::g_m);
  uint64_t n = wx::g_log.size();
  for (uint64_t i = 0; out && i < n && i < cap; i++) out[i] = wx::g_log[i];
  return n;
}
