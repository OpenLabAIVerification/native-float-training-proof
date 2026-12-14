// Engine entry of the streamed fraction tree (FASR lane E1): 1 FT batch of
// the k = 3 layer prover (spec v1.3.2 1.5.3). Kernels and host helpers are
// ft_gpu.cu (the gated harness; under FT_NO_MAIN its error paths throw, the
// rest is the lane copy); this file adds the batch driver with caller columns
// and a callback transcript.
// Build (build.rs): --default-stream per-thread, -DFASR_E3_PTX -DFT_ACC_S,
// ptxas -O1 for sm_120 under nvcc < 12.9.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define FT_NO_MAIN
namespace e1ft {
#include "ft_gpu.cu"
}  // namespace e1ft

extern "C" {
// 1 tree of the batch. kind: 0 R, 1 W, 3 Y, 4 T (ft_gpu.cu K_*).
typedef struct {
  uint32_t kind, nq;     // nq: W points (1..4)
  uint64_t c[3];         // R: gamma - b mu; W, Y, T: gamma
  uint64_t mu[3];        // T: mu
  const uint64_t* col;   // R, W: base column v; T: multiplicities m (device)
  const uint64_t* ycol;  // Y: the p column, 3 words per entry (device)
  const uint64_t* beta;  // W: nq E (host)
  const uint64_t* pts;   // W: nq points of n E each, coordinate 0 first (host)
  uint32_t rt, nw;       // T: RT (n = RT + 1), region-1 blocks
  uint32_t wb[32];       // T: block widths, descending
  uint64_t woff[32];     // T: block offsets inside region 1
} zkml_e1ft_tree;

// Transcript events. tag: 0 ft/roots, 2 sc/round, 4 ft/children (absorb, E
// values as 3 words each); 1 ft/batch, 3 sc/ch, 5 ft/layer (1 E challenge).
typedef struct {
  void* ctx;
  int32_t (*absorb)(void* ctx, uint32_t tag, const uint64_t* w, uint64_t nw);
  int32_t (*challenge)(void* ctx, uint32_t tag, uint64_t* out3);
} zkml_e1ft_tx;

typedef struct {
  uint64_t ft_alloc_peak_B, build_end_live_B, aux_B, used_before_B, used_peak_B, dev_total_B;
  uint64_t need_B, free_B, held_B;  // memory bound, device free at entry, unscrubbed bytes held
  int32_t ls, bad_tree, scrub_fail, scrubbed;  // scrubbed: blocks zeroed and freed on exit
  int32_t allocs, released;  // blocks taken, blocks given back before exit
} zkml_e1ft_stats;
}

namespace e1ft {

enum {
  TG_ROOTS = 0, TG_BATCH = 1, TG_ROUND = 2, TG_CH = 3, TG_CHILDREN = 4, TG_LAYER = 5,
  TG_STACK = 6, TG_STACK_LAM = 7, TG_UNSTACK = 8  // stacked mode (flags & 16)
};

// Per block h: sum_l elo[l] col[(h << lb) + l] (col: base words, or E if EXT).
template <bool EXT>
__global__ void k_mle(const uint64_t* col, const ext3* elo, int lb, ext3* out) {
  __shared__ ext3 sh[FT_TPB];
  const uint64_t h = blockIdx.x, L = 1ull << lb;
  ext3 acc = e3_zero();
  for (uint64_t l = threadIdx.x; l < L; l += FT_TPB) {
    const uint64_t x = (h << lb) + l;
    if constexpr (EXT) acc = e3_add(acc, e3_mul(elo[l], ((const ext3*)col)[x]));
    else acc = e3_add(acc, e3_scale(elo[l], col[x]));
  }
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int w = FT_TPB / 2; w > 0; w >>= 1) {
    if ((int)threadIdx.x < w) sh[threadIdx.x] = e3_add(sh[threadIdx.x], sh[threadIdx.x + w]);
    __syncthreads();
  }
  if (threadIdx.x == 0) out[h] = sh[0];
}

struct Fail {
  int rc;
};

#define CKE(x)                                                                         \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      fprintf(stderr, "E1FT_CUDA_ERROR %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
              __LINE__);                                                               \
      throw Fail{5};                                                                   \
    }                                                                                  \
  } while (0)

// Staged async H2D through g_mem.h_pin; syncs only on ring wrap.
static void h2d_async(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (g_mem.h_pin && a <= kFtPinRingCap) {
    if (g_mem.pin_off + a > kFtPinRingCap) {
      CKE(cudaStreamSynchronize(cudaStreamPerThread));
      g_mem.reset_pin();
    }
    uint8_t* slot = g_mem.h_pin + g_mem.pin_off;
    memcpy(slot, src, bytes);
    CKE(cudaMemcpyAsync(dst, slot, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
    g_mem.pin_off += a;
    if (g_mem.pin_off > g_mem.pin_hi) g_mem.pin_hi = g_mem.pin_off;
    return;
  }
  CKE(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

// Staged D2H through g_mem.h_pin; scrubs staged bytes right after copy out.
static void d2h_sync(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (g_mem.h_pin && a <= kFtPinRingCap) {
    if (g_mem.pin_off + a > kFtPinRingCap) {
      CKE(cudaStreamSynchronize(cudaStreamPerThread));
      g_mem.reset_pin();
    }
    uint8_t* slot = g_mem.h_pin + g_mem.pin_off;
    CKE(cudaMemcpyAsync(slot, src, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CKE(cudaStreamSynchronize(cudaStreamPerThread));
    memcpy(dst, slot, bytes);
    ft_pin_wipe(slot, bytes);
    g_mem.reset_pin();
    return;
  }
  CKE(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

struct TxCb {
  const zkml_e1ft_tx* t;
  void absorb(int tag, const Bytes& pl) {
    std::vector<uint64_t> w(pl.size() / 8);
    memcpy(w.data(), pl.data(), 8 * w.size());
    // A nonzero rc is a failed callback: stop (Owned scrubs) and return 8.
    if (t->absorb(t->ctx, (uint32_t)tag, w.data(), (uint64_t)w.size()) != 0) throw Fail{8};
  }
  ext3 challenge(int tag) {
    uint64_t o[3] = {0, 0, 0};
    if (t->challenge(t->ctx, (uint32_t)tag, o) != 0) throw Fail{8};
    if (o[0] >= GL_P || o[1] >= GL_P || o[2] >= GL_P) throw Fail{6};
    return ext3{o[0], o[1], o[2]};
  }
};

// Every device buffer of the call: scrubbed (zeroed) before its free (R-SC3).
// A block whose zero-fill fails is held, not freed, and counted in st.
struct Owned {
  zkml_e1ft_stats* st;
  bool fail_scrub;
  std::vector<std::pair<void*, size_t>> v;
  explicit Owned(zkml_e1ft_stats* s, bool fail_s = false) : st(s), fail_scrub(fail_s) { g_mem.ensure_sum_pin(); }
  void* alloc(size_t b, bool input) {
    void* p = g_mem.alloc(b, input);
    st->allocs++;
    v.push_back({p, b});
    return p;
  }
  void rel(void* p) {
    for (size_t i = 0; i < v.size(); i++)
      if (v[i].first == p) {
        if (fail_scrub) throw Fail{5};
        CKE(cudaMemsetAsync(p, 0, v[i].second, cudaStreamPerThread));
        CKE(cudaStreamSynchronize(cudaStreamPerThread));
        g_mem.reset_pin();
        g_mem.release_scrubbed(p, v[i].second, cudaStreamPerThread);
        st->released++;
        v[i] = v.back();
        v.pop_back();
        return;
      }
    throw Fail{6};
  }
  void rel_many(const std::vector<void*>& ps) {
    // Keep in `v` until memset+sync succeed so `~Owned()` holds on failure.
    std::vector<std::pair<void*, size_t>> found;
    found.reserve(ps.size());
    for (void* p : ps) {
      if (!p) continue;
      bool hit = false;
      for (size_t i = 0; i < v.size(); i++) {
        if (v[i].first == p) {
          found.push_back(v[i]);
          hit = true;
          break;
        }
      }
      if (!hit) throw Fail{6};
    }
    if (found.empty()) return;
    if (fail_scrub) throw Fail{5};
    for (auto& b : found) CKE(cudaMemsetAsync(b.first, 0, b.second, cudaStreamPerThread));
    CKE(cudaStreamSynchronize(cudaStreamPerThread));
    g_mem.reset_pin();
    for (auto& b : found) {
      for (size_t i = 0; i < v.size(); i++) {
        if (v[i].first == b.first) {
          v[i] = v.back();
          v.pop_back();
          break;
        }
      }
      g_mem.release_scrubbed(b.first, b.second, cudaStreamPerThread);
      st->released++;
    }
  }
  ~Owned() {
    g_mem.release_sum_pin();
    if (v.empty()) return;
    std::vector<uint8_t> ok(v.size(), 0);
    for (size_t i = 0; i < v.size(); i++)
      ok[i] = (!fail_scrub && cudaMemsetAsync(v[i].first, 0, v[i].second, cudaStreamPerThread) == cudaSuccess) ? 1 : 0;
    const bool synced = (cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    for (size_t i = 0; i < v.size(); i++) {
#ifdef ZKML_DEVPOOL_H
      const bool freed = ok[i] && synced &&
                         (v[i].second > ((size_t)2 << 20)
                              ? zkml_pool_free_scrubbed_c(v[i].first, ZKML_POOL_SITE, cudaStreamPerThread) == 0
                              : cudaFree(v[i].first) == cudaSuccess);
#else
      const bool freed = ok[i] && synced && cudaFree(v[i].first) == cudaSuccess;
#endif
      if (freed) {
        st->scrubbed++;
        continue;
      }
      st->scrub_fail++;
      st->held_B += v[i].second;
    }
    (void)cudaGetLastError();
  }
};

// EQDEV (flags & 32): eq tables built on the device. Same values as the host
// eq_table: T[w] = sc prod_k (bit k of w ? z_k : 1 - z_k), in the same index
// order; the product of the same factors in another association is the same
// canonical element. lo covers z[0..a), hi covers z[a..m) and carries sc.
__device__ void eq_fac(const ext3* z, int m, ext3 sc, ext3* t) {
  if (threadIdx.x == 0) t[0] = sc;
  __syncthreads();
  for (int k = 0; k < m; k++) {
    const size_t sz = (size_t)1 << k;
    const ext3 zk = z[k], one_m = e3_sub(e3_one(), zk);
    for (size_t w = threadIdx.x; w < sz; w += blockDim.x) {
      const ext3 v = t[w];
      t[w] = e3_mul(v, one_m);
      t[w + sz] = e3_mul(v, zk);
    }
    __syncthreads();
  }
}

struct EqPt {  // the point, by value: no memcpy, no scratch word
  ext3 v[28];
};

__global__ void k_eq_fac(EqPt zz, int m, int a, ext3 sc, ext3* lo, ext3* hi) {
  eq_fac(zz.v, a, e3_one(), lo);
  eq_fac(zz.v + a, m - a, sc, hi);
}

__global__ void k_eq_comb(const ext3* lo, const ext3* hi, int a, uint64_t cnt, ext3* out) {
  const uint64_t mask = ((uint64_t)1 << a) - 1;
  for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < cnt; w += (uint64_t)gridDim.x * blockDim.x)
    out[w] = e3_mul(hi[w >> a], lo[w & mask]);
}

// One batched eq-table job descriptor (public metadata, 24 B, align 8).
struct EqJob {
  uint32_t zoff;
  uint32_t m;
  int32_t si;
  uint32_t pad;
  uint64_t outoff;
};
static_assert(sizeof(EqJob) == 24 && alignof(EqJob) == 8, "EqJob ABI");

// Batched eq-table builder: job = blockIdx.x, strip = blockIdx.y.
// Writes out[outoff + w] = s * prod_{k < m} eq(z[zoff + k], bit k of w).
// Constant flow: job metadata and w are public; z and sc use branchless PTX ops.
__global__ void k_eq_jobs(const ext3* __restrict__ z, const ext3* __restrict__ sc,
                          const EqJob* __restrict__ meta, int njob, ext3* __restrict__ out) {
  const int j = (int)blockIdx.x;
  if (j >= njob) return;
  const EqJob job = meta[j];
  const uint32_t m = job.m;
  const uint64_t cnt = 1ull << m;
  const ext3* zz = z + job.zoff;
  ext3* dst = out + job.outoff;
  const ext3 s = (job.si >= 0) ? sc[job.si] : e3_one();
  const uint64_t w0 = (uint64_t)blockIdx.y * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
  const uint64_t ws = (uint64_t)gridDim.y * (uint64_t)blockDim.x;
  for (uint64_t w = w0; w < cnt; w += ws) {
    ext3 v = s;
    for (uint32_t k = 0; k < m; k++) {
      const ext3 zk = zz[k];
      const ext3 f = ((w >> k) & 1ull) ? zk : e3_sub(e3_one(), zk);
      v = e3_mul(v, f);
    }
    dst[w] = v;
  }
}

static void launch_eq_jobs(const ext3* d_z, const ext3* d_sc, const EqJob* d_meta, int njob,
                           int max_m, ext3* d_out) {
  if (njob <= 0) return;
  if (max_m < 0 || max_m > 28) throw Fail{6};
  const uint64_t max_blk = ((1ull << max_m) + FT_TPB - 1) / FT_TPB;
  const uint64_t target = 2ull * (uint64_t)g_blocks_cap;
  uint64_t by = target / (uint64_t)njob;
  if (by < 1) by = 1;
  if (by > max_blk) by = max_blk;
  if (by > 65535ull) by = 65535ull;
  k_eq_jobs<<<dim3((unsigned)njob, (unsigned)by), FT_TPB>>>(d_z, d_sc, d_meta, njob, d_out);
  CKE(cudaGetLastError());
}

// lin(a, b, X) for X = 0, 1, 2 without a multiplication (exact field ops, same canonical value).
static inline ext3 lin012(ext3 a, ext3 b, int X) {
  if (X == 0) return a;
  if (X == 1) return b;
  const ext3 d = e3_sub(b, a);
  return e3_add(a, e3_add(d, d));
}

// Scratch (device): e_lo and e_hi hold cap >= 2^ceil(m/2) ext3 each; m <= 28.
static void eq_dev_into(ext3* e_lo, ext3* e_hi, size_t cap, const ext3* z, int m, ext3 sc, ext3* out) {
  if (m < 0 || m > 28 || ((size_t)1 << ((m + 1) / 2)) > cap) throw Fail{6};
  EqPt pt;
  for (int i = 0; i < 28; i++) pt.v[i] = i < m ? z[i] : e3_zero();
  const int a = m / 2;
  k_eq_fac<<<1, FT_TPB>>>(pt, m, a, sc, e_lo, e_hi);
  CKE(cudaGetLastError());
  const uint64_t cnt = (uint64_t)1 << m;
  k_eq_comb<<<(unsigned)nblocks(cnt), FT_TPB>>>(e_lo, e_hi, a, cnt, out);
  CKE(cudaGetLastError());
}

static bool table_kind(int k) { return k == K_M || k == K_Y || k == K_T; }

static int run(int n, int T, const zkml_e1ft_tree* in, const zkml_e1ft_tx* txp, int ls, int flags,
               cudaStream_t caller, zkml_e1ft_stats* st) {
  if (ls < FT_LS_MIN || ls > FT_LS_MAX || n < ls + 2 || n > 30 || T < 1 || T > FT_MAXT) return 2;
  bool table_seen = false;
  for (int t = 0; t < T; t++) {
    const zkml_e1ft_tree& a = in[t];
    const int k = (int)a.kind;
    if (k != K_R && k != K_W && k != K_Y && k != K_T) return 2;
    if (table_kind(k)) table_seen = true;
    else if (table_seen) return 2;  // witness trees before table trees
    if (k == K_Y ? !a.ycol : !a.col) return 2;
    if (k == K_W && (a.nq < 1 || a.nq > 4 || !a.beta || !a.pts)) return 2;
    if (k == K_T) {
      if (a.rt + 1 != (uint32_t)n || a.nw > FT_TWMAX) return 2;
      for (uint32_t i = 0; i < a.nw; i++) {
        if (a.wb[i] < 1 || a.wb[i] >= a.rt || (i > 0 && a.wb[i] >= a.wb[i - 1])) return 2;
        if ((a.woff[i] & ((1ull << a.wb[i]) - 1)) || a.woff[i] + (1ull << a.wb[i]) > (1ull << a.rt))
          return 2;
        if (i > 0 && a.woff[i] < a.woff[i - 1] + (1ull << a.wb[i - 1])) return 2;
      }
    }
  }
  g_ls = ls;
  const int LS = g_ls;
  g_all_r = true;
  for (int t = 0; t < T; t++) g_all_r = g_all_r && in[t].kind == K_R;
  g_all_w = true;
  for (int t = 0; t < T; t++) g_all_w = g_all_w && in[t].kind == K_W;
  const uint64_t N = 1ull << n;
  const bool selfcheck = flags & 2;
  const bool force_h1 = flags & 1;
  const bool stacked = flags & 16;  // B2 stacked batch (statement version 4)
  const bool eqdev = flags & 32;    // eq tables on the device (same bytes)
  int ks = 0;
  while (stacked && (1 << ks) < T) ks++;

  // The caller's columns come from its own stream.
  if (caller) CKE(cudaStreamSynchronize(caller));
  int dev = 0, sms = 0;
  CKE(cudaGetDevice(&dev));
  CKE(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  g_blocks_cap = 8 * sms;
  g_mem = Mem{};
  {
    size_t f, t;
    CKE(cudaMemGetInfo(&f, &t));
    g_mem.base_used = t - f;
  }
  const int lobits = n / 2;
  int elb[FT_MM] = {0}, eoff[FT_MM] = {0}, hoff[FT_MM] = {0};
  size_t elo_len = 0, ehi_len = 0;
  for (int m = 0; m < FT_MM && m <= n; m++) {
    elb[m] = lobits > m ? lobits - m : 0;
    eoff[m] = (int)elo_len;
    elo_len += (size_t)1 << elb[m];
    hoff[m] = (int)ehi_len;
    if (m > lobits) ehi_len += (size_t)1 << (n - m);
  }
  const uint64_t maxblk = (uint64_t)(g_blocks_cap > FT_RBLK ? g_blocks_cap : FT_RBLK);
  const size_t eqcap = (size_t)1 << ((n + 1) / 2);
  // C2c: total ext3 slots for all round eqA/eqB tables of the largest layer (j = n - 1).
  uint64_t eqall_cap = 0;
  for (int rem = 0; rem + 1 < n; rem++) {
    const int a = rem / 2;
    eqall_cap += (1ull << a) + (1ull << (rem - a));
  }
  {
    // R-10 bound before any allocation or absorb: levels and layer tables
    // (2^(n-LS+1) nodes per tree), work tables, inputs, 2 MiB per allocation.
    const uint64_t E = sizeof(ext3), MiB2 = 2ull << 20;
    uint64_t need = (uint64_t)T * sizeof(Node) * (1ull << (n - LS + 1));
    need += (3 * maxblk + 2 * eqcap + eqall_cap + (1u << FT_LS_MAX)) * E;
    need += (uint64_t)(2 * n) * sizeof(EqJob);
    need += 4 + T * (sizeof(TreeDev) + 10 * E + 4 * sizeof(Node*) + 4 * FT_WRS * E);
    uint64_t nal = 20 + 2 * (uint64_t)(n - LS + 1) + 3 * (uint64_t)n;
    for (int t = 0; t < T; t++) {
      if (in[t].kind != K_W) continue;
      const uint64_t q = in[t].nq;
      need += q * (((1ull << lobits) + (1ull << (n - lobits)) + elo_len + ehi_len) * E) + (2 + 16 * q) * E;
      nal += 4 * q + 1;
    }
    need += nal * MiB2;
    size_t f = 0, tot = 0;
    CKE(cudaMemGetInfo(&f, &tot));
    st->need_B = need;
    st->free_B = f;
    if (need > f || (flags & 4)) return 7;  // no fit (4: test): nothing allocated or absorbed
  }
  Owned own{st, (flags & 64) != 0};
  TxCb tx{txp};
  std::vector<TreeDev> hd(T);
  // EQDEV scratch: the call's own eqA/eqB blocks (allocated here, not later), so the
  // path makes no allocation of its own; the per-round table borrows d_part.
  ext3 *d_eqA = nullptr, *d_eqB = nullptr;
  ext3 *e_lo = nullptr, *e_hi = nullptr;
  size_t e_cap = 0;
  if (eqdev) {
    const size_t eqc = (size_t)1 << ((n + 1) / 2);
    d_eqA = (ext3*)own.alloc(eqc * sizeof(ext3), false);
    d_eqB = (ext3*)own.alloc(eqc * sizeof(ext3), false);
    e_lo = d_eqA;
    e_hi = d_eqB;
    e_cap = eqc;
  }
  auto eq_dev = [&](const ext3* z, int m, ext3 sc, ext3* out) { eq_dev_into(e_lo, e_hi, e_cap, z, m, sc, out); };
  std::vector<std::vector<ext3>> hpts(T);  // W points r_q, n coords each
  bool any_w = false;
  auto up = [&](const std::vector<ext3>& v) {
    ext3* d = (ext3*)own.alloc(v.size() * sizeof(ext3), true);
    h2d_async(d, v.data(), v.size() * sizeof(ext3));
    return d;
  };
  // C2b: accumulate all K_W eq-table jobs into one 256-B-aligned slab (32 ext3 = 768 B)
  // and build them with a single k_eq_jobs launch after all trees pass validation.
  struct KwRec {
    int t, q;
    uint64_t off_lo, off_hi, off_el, off_eh;
  };
  std::vector<ext3> kw_z, kw_sc;
  std::vector<EqJob> kw_jobs;
  std::vector<KwRec> kw_recs;
  uint64_t kw_slab_elems = 0;
  int kw_max_m = 0;
  auto align32 = [](uint64_t x) -> uint64_t { return (x + 31ull) & ~31ull; };
  auto add_kw_job = [&](uint32_t zoff, int m, int32_t si, uint64_t outoff) {
    if (m < 0 || m > 28) throw Fail{6};
    if (m > kw_max_m) kw_max_m = m;
    kw_jobs.push_back(EqJob{zoff, (uint32_t)m, si, 0u, outoff});
  };
  for (int t = 0; t < T; t++) {
    const zkml_e1ft_tree& a = in[t];
    TreeDev& d = hd[t];
    memset(&d, 0, sizeof(d));
    d.kind = (int)a.kind;
    d.nq = d.kind == K_W ? (int)a.nq : 0;
    d.c = ext3{a.c[0], a.c[1], a.c[2]};
    const ext3 mu{a.mu[0], a.mu[1], a.mu[2]};
    if (!e3_canonical(d.c) || !e3_canonical(mu)) return 2;
    std::vector<ext3> beta, pts;
    if (d.kind == K_T) {
      d.rt = (int)a.rt;
      d.nw = (int)a.nw;
      d.ct[0] = e3_sub(d.c, e3_scale(mu, (uint64_t)d.rt));
      for (int k = 0; k < d.nw; k++) {
        d.wb[k] = (int)a.wb[k];
        d.woff[k] = a.woff[k];
        d.ct[k + 1] = e3_sub(d.c, e3_scale(mu, (uint64_t)a.wb[k]));
      }
    } else if (d.kind == K_W) {
      for (int q = 0; q < d.nq; q++) beta.push_back(ext3{a.beta[3 * q], a.beta[3 * q + 1], a.beta[3 * q + 2]});
      for (size_t i = 0; i < (size_t)d.nq * n; i++) pts.push_back(ext3{a.pts[3 * i], a.pts[3 * i + 1], a.pts[3 * i + 2]});
      for (const ext3& e : beta) if (!e3_canonical(e)) return 2;
      for (const ext3& e : pts) if (!e3_canonical(e)) return 2;
      hpts[t] = pts;
      any_w = true;
    }
    d.c2x = e3_add(d.c, d.c);
    d.csq = e3_mul(d.c, d.c);
    {  // pair2r: k2 = {2AB, -(Ac + B), A, B^2, -Bc, c^2, -c} with A = 2c, B = c^2
      const ext3 A = d.c2x, B = d.csq, AB = e3_mul(A, B);
      d.k2[0] = e3_add(AB, AB);
      d.k2[1] = e3_neg(e3_add(e3_mul(A, d.c), B));
      d.k2[2] = A;
      d.k2[3] = e3_mul(B, B);
      d.k2[4] = e3_neg(e3_mul(B, d.c));
      d.k2[5] = B;
      d.k2[6] = e3_neg(d.c);
      d.k2[7] = e3_zero();
    }
    if (d.kind == K_Y) d.ycol = (const ext3*)a.ycol;
    else d.col = a.col;
    for (int q = 0; q < d.nq; q++) {
      if (eqdev) {
        const uint32_t zbase = (uint32_t)kw_z.size();
        kw_z.insert(kw_z.end(), pts.begin() + (size_t)q * n, pts.begin() + (size_t)(q + 1) * n);
        const int32_t si = (int32_t)kw_sc.size();
        kw_sc.push_back(beta[q]);
        const uint64_t off_lo = kw_slab_elems;
        add_kw_job(zbase, lobits, -1, off_lo);
        kw_slab_elems = align32(kw_slab_elems + (1ull << lobits));
        const uint64_t off_hi = kw_slab_elems;
        add_kw_job(zbase + (uint32_t)lobits, n - lobits, si, off_hi);
        kw_slab_elems = align32(kw_slab_elems + (1ull << (n - lobits)));
        const uint64_t off_el = kw_slab_elems;
        for (int m = 0; m < FT_MM && m <= n; m++)
          add_kw_job(zbase + (uint32_t)m, elb[m], -1, off_el + (uint64_t)eoff[m]);
        kw_slab_elems = align32(kw_slab_elems + (uint64_t)elo_len);
        uint64_t off_eh = 0;
        if (ehi_len > 0) {
          off_eh = kw_slab_elems;
          for (int m = 0; m < FT_MM && m <= n; m++)
            if (m > lobits) add_kw_job(zbase + (uint32_t)m, n - m, si, off_eh + (uint64_t)hoff[m]);
          kw_slab_elems = align32(kw_slab_elems + (uint64_t)ehi_len);
        }
        kw_recs.push_back(KwRec{t, q, off_lo, off_hi, off_el, off_eh});
        continue;
      }
      d.eqlo[q] = up(eq_table(&pts[q * n], lobits, e3_one()));
      d.eqhi[q] = up(eq_table(&pts[q * n + lobits], n - lobits, beta[q]));
      std::vector<ext3> el, eh;
      for (int m = 0; m < FT_MM && m <= n; m++) {
        std::vector<ext3> x = eq_table(&pts[q * n + m], elb[m], e3_one());
        el.insert(el.end(), x.begin(), x.end());
        if (m > lobits) {
          std::vector<ext3> y = eq_table(&pts[q * n + m], n - m, beta[q]);
          eh.insert(eh.end(), y.begin(), y.end());
        }
      }
      d.elo[q] = up(el);
      if (!eh.empty()) d.ehi[q] = up(eh);
    }
    if (d.kind == K_W) {
      // wfix: c^3, -c^2; per point q at 2 + 16 q: c^2 w_x, c w_x, -w_x (x = 0..3),
      // then -(1 - r_q0), -r_q0. w_x = eq(r_q0, bit 0 of x) eq(r_q1, bit 1 of x).
      std::vector<ext3> wf(2 + 16 * d.nq, e3_zero());
      wf[0] = e3_mul(d.csq, d.c);
      wf[1] = e3_neg(d.csq);
      for (int q = 0; q < d.nq; q++) {
        const ext3 r0 = pts[q * n], r1 = pts[q * n + 1];
        for (int x = 0; x < 4; x++) {
          const ext3 w = e3_mul((x & 1) ? r0 : e3_sub(e3_one(), r0), (x & 2) ? r1 : e3_sub(e3_one(), r1));
          wf[2 + 16 * q + x] = e3_mul(d.csq, w);
          wf[2 + 16 * q + 4 + x] = e3_mul(d.c, w);
          wf[2 + 16 * q + 8 + x] = e3_neg(w);
        }
        wf[2 + 16 * q + 12] = e3_neg(e3_sub(e3_one(), r0));
        wf[2 + 16 * q + 13] = e3_neg(r0);
      }
      d.wfix = up(wf);
    }
  }
  if (eqdev && !kw_jobs.empty()) {
    ext3* d_kw_slab = (ext3*)own.alloc((size_t)kw_slab_elems * sizeof(ext3), true);
    ext3* d_kw_z = (ext3*)own.alloc(kw_z.size() * sizeof(ext3), true);
    ext3* d_kw_sc = (ext3*)own.alloc(kw_sc.size() * sizeof(ext3), true);
    EqJob* d_kw_jobs = (EqJob*)own.alloc(kw_jobs.size() * sizeof(EqJob), true);
    h2d_async(d_kw_z, kw_z.data(), kw_z.size() * sizeof(ext3));
    h2d_async(d_kw_sc, kw_sc.data(), kw_sc.size() * sizeof(ext3));
    h2d_async(d_kw_jobs, kw_jobs.data(), kw_jobs.size() * sizeof(EqJob));
    launch_eq_jobs(d_kw_z, d_kw_sc, d_kw_jobs, (int)kw_jobs.size(), kw_max_m, d_kw_slab);
    for (const KwRec& rec : kw_recs) {
      TreeDev& d = hd[rec.t];
      d.eqlo[rec.q] = d_kw_slab + rec.off_lo;
      d.eqhi[rec.q] = d_kw_slab + rec.off_hi;
      d.elo[rec.q] = d_kw_slab + rec.off_el;
      if (ehi_len > 0) d.ehi[rec.q] = d_kw_slab + rec.off_eh;
    }
  }
  auto dalloc = [&](size_t b) { return own.alloc(b, true); };
  {
    int* d_bad = (int*)dalloc(sizeof(int));
    const int none = T;
    h2d_async(d_bad, &none, sizeof(int));
    for (int t = 0; t < T; t++) {
      if (hd[t].kind == K_Y)
        k_canon<<<nblocks(3 * N), FT_TPB>>>((const uint64_t*)hd[t].ycol, 3 * N, t, d_bad);
      else
        k_canon<<<nblocks(N), FT_TPB>>>(hd[t].col, N, t, d_bad);
    }
    int bad = T;
    d2h_sync(&bad, d_bad, sizeof(int));
    if (bad < T) {
      st->bad_tree = bad;
      return 3;  // noncanonical column
    }
  }
  TreeDev* d_tree = (TreeDev*)dalloc(sizeof(TreeDev) * T);
  h2d_async(d_tree, hd.data(), sizeof(TreeDev) * T);
  ext3* d_eta = (ext3*)dalloc(sizeof(ext3) * 2 * T);
  ext3* d_kA = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_kS = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_kP = (ext3*)dalloc(sizeof(ext3) * T);
  ext3* d_g1 = (ext3*)dalloc(sizeof(ext3) * 5 * T);
  Node** d_src = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_src2 = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_dst = (Node**)dalloc(sizeof(Node*) * T);
  Node** d_dst2 = (Node**)dalloc(sizeof(Node*) * T);
  ext3* d_wr = (ext3*)dalloc(sizeof(ext3) * 4 * FT_WRS * T);
  CKE(cudaMemcpyToSymbolAsync(c_wr, &d_wr, sizeof(d_wr), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_tree, &d_tree, sizeof(d_tree), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_eta, &d_eta, sizeof(d_eta), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kA, &d_kA, sizeof(d_kA), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kS, &d_kS, sizeof(d_kS), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_kP, &d_kP, sizeof(d_kP), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_g1, &d_g1, sizeof(d_g1), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_src, &d_src, sizeof(d_src), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_src2, &d_src2, sizeof(d_src2), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_dst, &d_dst, sizeof(d_dst), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_dst2, &d_dst2, sizeof(d_dst2), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_lobits, &lobits, sizeof(int), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_elb, elb, sizeof(elb), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_eoff, eoff, sizeof(eoff), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  CKE(cudaMemcpyToSymbolAsync(c_hoff, hoff, sizeof(hoff), 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
  g_mem.sample();
  st->used_before_B = g_mem.peak_used;
  g_mem.peak_used = 0;

  ext3* d_part = (ext3*)own.alloc(3 * maxblk * sizeof(ext3), false);
  if (!d_eqA) d_eqA = (ext3*)own.alloc(eqcap * sizeof(ext3), false);
  if (!d_eqB) d_eqB = (ext3*)own.alloc(eqcap * sizeof(ext3), false);
  ext3* d_W = (ext3*)own.alloc((1 << FT_LS_MAX) * sizeof(ext3), false);
  // C2c: non-aliasing per-layer eqA/eqB table buffer and job descriptor array (scrubbed by Owned).
  ext3* d_eqall = eqdev ? (ext3*)own.alloc((size_t)eqall_cap * sizeof(ext3), false) : nullptr;
  EqJob* d_eq_jobs = eqdev ? (EqJob*)own.alloc((size_t)(2 * n) * sizeof(EqJob), false) : nullptr;
  ext3* d_sum = d_part + 2 * maxblk;
  ext3* d_z = d_sum + 2;

  std::vector<Node*> lvlb(n + 1, nullptr);
  auto lvl_nodes = [&](int l) { return (size_t)(N >> l); };
  auto lvl_all = [&](int l) { return (size_t)T * lvl_nodes(l) * sizeof(Node); };
  lvlb[LS] = (Node*)own.alloc(lvl_all(LS), false);
  for (int t = 0; t < T; t++) {
    launch_build(hd[t].kind, t, lvlb[LS] + t * lvl_nodes(LS), lvl_nodes(LS));
    CKE(cudaGetLastError());
  }
  for (int l = LS + 1; l <= n; l++) {
    lvlb[l] = (Node*)own.alloc(lvl_all(l), false);
    const uint64_t m = (uint64_t)T * lvl_nodes(l);
    k_merge<<<nblocks(m), FT_TPB>>>(lvlb[l - 1], lvlb[l], m);
    CKE(cudaGetLastError());
  }
  CKE(cudaStreamSynchronize(cudaStreamPerThread));
  g_mem.reset_pin();
  g_mem.sample();
  st->build_end_live_B = g_mem.live;
  if (flags & 8) throw Fail{5};  // test: a fault with every buffer live, before any absorb

  std::vector<ext3> P(T), Q(T);
  {
    std::vector<Node> rt(T);
    d2h_sync(rt.data(), lvlb[n], T * sizeof(Node));
    Bytes pl;
    for (int t = 0; t < T; t++) {
      P[t] = rt[t].p;
      Q[t] = rt[t].q;
      put_e(pl, rt[t].p);
      put_e(pl, rt[t].q);
    }
    tx.absorb(TG_ROOTS, pl);
    for (int t = 0; t < T; t++)
      if (e3_eq(Q[t], e3_zero())) {
        st->bad_tree = t;
        return 4;  // zero root
      }
    own.rel(lvlb[n]);
    lvlb[n] = nullptr;
  }

  std::vector<ext3> z;
  ext3 Ps = e3_zero(), Qs = e3_zero();  // stacked running pair (P, Q)
  if (stacked) {
    for (int b = 0; b < ks; b++) z.push_back(tx.challenge(TG_STACK));
    const std::vector<ext3> tb = eq_table(z.data(), ks, e3_one());
    for (int t = 0; t < T; t++) {
      Ps = e3_add(Ps, e3_mul(tb[t], P[t]));
      Qs = e3_add(Qs, e3_mul(tb[t], Q[t]));
    }
    for (size_t t = T; t < tb.size(); t++) Qs = e3_add(Qs, tb[t]);
  }
  Node *tabb = nullptr, *tab2b = nullptr, *altb = nullptr;
  size_t tabn = 0, altcap = 0;
  int tab_split = 0;
  std::vector<Node*> lay_bufs;
  auto lay_alloc = [&](size_t per) {
    Node* p = (Node*)own.alloc((size_t)T * per * sizeof(Node), false);
    lay_bufs.push_back(p);
    return p;
  };
  auto upl = [&](Node** dst, Node* base, size_t per) {
    k_ptrs<<<(T + FT_TPB - 1) / FT_TPB, FT_TPB>>>(dst, base, per, T);
  };
  std::vector<ext3> eta(2 * T), g1(5 * T), kA(T), kS(T), kP(T);
  std::vector<ext3> wr(4 * FT_WRS * (size_t)T, e3_zero());
  auto upload_wr = [&](int i, const std::vector<ext3>& r) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      const ext3 e = eta[2 * t], ec = e3_mul(e, hd[t].c);
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        if (i == 0) {
          const ext3 n0 = e3_sub(e3_one(), rq[0]), n1 = e3_sub(e3_one(), rq[1]);
          ext3 al[3] = {e3_mul(n0, n1), e3_mul(n0, rq[1]), e3_zero()};
          ext3 be[3] = {e3_mul(rq[0], n1), e3_mul(rq[0], rq[1]), e3_zero()};
          al[2] = e3_sub(e3_add(al[1], al[1]), al[0]);
          be[2] = e3_sub(e3_add(be[1], be[1]), be[0]);
          for (int X = 0; X < 3; X++) {
            o[3 * X] = e3_mul(ec, e3_add(al[X], be[X]));
            o[3 * X + 1] = e3_neg(e3_mul(e, al[X]));
            o[3 * X + 2] = e3_neg(e3_mul(e, be[X]));
          }
        } else {
          ext3 ei = e3_one();
          for (int k = 0; k < i; k++) ei = e3_mul(ei, eq1(r[k], rq[k + 1]));
          for (int k = 0; k < 4; k++) {
            const ext3 fb = (k & 1) ? rq[0] : e3_sub(e3_one(), rq[0]);
            const ext3 fc = (k >> 1) ? rq[i + 1] : e3_sub(e3_one(), rq[i + 1]);
            o[k] = e3_mul(e3_mul(fb, ei), fc);
          }
        }
      }
    }
    h2d_async(d_wr, wr.data(), wr.size() * sizeof(ext3));
  };
  auto upload_wr1 = [&](int i, const std::vector<ext3>& r, const std::vector<ext3>& Wt) {
    for (int t = 0; t < T; t++) {
      if (hd[t].kind != K_W) continue;
      for (int q = 0; q < hd[t].nq; q++) {
        const ext3* rq = &hpts[t][(size_t)q * n];
        ext3* o = &wr[(4 * (size_t)t + q) * FT_WRS];
        ext3 eps = e3_one();
        for (int k = 0; k < i; k++) eps = e3_mul(eps, eq1(r[k], rq[k + 2]));
        for (int k = 0; k < 4; k++) {
          const ext3 fb = (k & 1) ? rq[1] : e3_sub(e3_one(), rq[1]);
          const ext3 fc = (k >> 1) ? rq[i + 2] : e3_sub(e3_one(), rq[i + 2]);
          o[k] = e3_mul(fb, fc);
        }
        o[4] = e3_mul(hd[t].c, eps);
        const ext3 na = e3_neg(e3_sub(e3_one(), rq[0])), nb = e3_neg(rq[0]);
        for (int yl = 0; yl < (1 << i); yl++) {
          ext3 w = Wt[yl];
          for (int k = 0; k < i; k++) w = e3_mul(w, ((yl >> k) & 1) ? rq[k + 2] : e3_sub(e3_one(), rq[k + 2]));
          o[5 + 2 * yl] = e3_mul(w, na);
          o[6 + 2 * yl] = e3_mul(w, nb);
        }
      }
    }
    h2d_async(d_wr, wr.data(), wr.size() * sizeof(ext3));
  };
  for (int j = 0; j < n; j++) {
    const int L = n - 1 - j;
    const bool stored = L >= LS;
    const int s = stored ? 0 : LS - 1 - L;
    ext3 lam = e3_zero(), padc = e3_zero();
    if (stacked) {
      // eta_t = (w_t, lam w_t), w_t = eq(z[j..], t); pads add lam sum w_t to every t(X)
      lam = tx.challenge(TG_STACK_LAM);
      const std::vector<ext3> wt = eq_table(z.data() + j, ks, e3_one());
      ext3 pw = e3_zero();
      for (size_t t = T; t < wt.size(); t++) pw = e3_add(pw, wt[t]);
      padc = e3_mul(lam, pw);
      for (int t = 0; t < T; t++) {
        eta[2 * t] = wt[t];
        eta[2 * t + 1] = e3_mul(lam, wt[t]);
      }
    } else {
      for (int t = 0; t < 2 * T; t++) eta[t] = tx.challenge(TG_BATCH);
    }
    h2d_async(d_eta, eta.data(), sizeof(ext3) * 2 * T);
    if (L == 1) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c, A = hd[t].c2x, B = hd[t].csq;
        const ext3 eA = e3_mul(e, A), epB = e3_mul(ep, B);
        g1[5 * t] = e3_add(e3_mul(e3_add(eA, eA), B), e3_mul(epB, B));
        g1[5 * t + 1] = e3_neg(e3_add(e3_mul(e3_add(eA, epB), c), e3_mul(e, B)));
        g1[5 * t + 2] = e3_add(eA, epB);
        g1[5 * t + 3] = e3_add(e3_add(e3_mul(e, c), e3_mul(e, c)), e3_mul(ep, hd[t].csq));
        g1[5 * t + 4] = e3_neg(e3_add(e, e3_mul(ep, c)));
      }
      h2d_async(d_g1, g1.data(), sizeof(ext3) * 5 * T);
    }
    if (L == 0) {
      for (int t = 0; t < T; t++) {
        const ext3 e = eta[2 * t], ep = eta[2 * t + 1], c = hd[t].c;
        kA[t] = e3_mul(ep, hd[t].csq);
        kS[t] = e3_mul(ep, c);
        kP[t] = e3_mul(e, c);
        if (hd[t].kind == K_R) {
          kA[t] = e3_add(kA[t], e3_mul(e, hd[t].c2x));
          kS[t] = e3_add(kS[t], e);
        }
      }
      h2d_async(d_kA, kA.data(), sizeof(ext3) * T);
      h2d_async(d_kS, kS.data(), sizeof(ext3) * T);
      h2d_async(d_kP, kP.data(), sizeof(ext3) * T);
    }
    ext3 claim = e3_zero();
    if (stacked) claim = e3_add(Ps, e3_mul(lam, Qs));
    else
      for (int t = 0; t < T; t++)
        claim = e3_add(claim, e3_add(e3_mul(eta[2 * t], P[t]), e3_mul(eta[2 * t + 1], Q[t])));
    if (j > 0) h2d_async(d_z, z.data(), j * sizeof(ext3));
    std::vector<uint64_t> eqA_off(j, 0), eqB_off(j, 0);
    if (eqdev && j > 0) {
      std::vector<EqJob> ej;
      ej.reserve((size_t)(2 * j));
      uint64_t cur = 0;
      int max_m = 0;
      for (int i = 0; i < j; i++) {
        const int rem = j - i - 1;
        const int a = rem / 2;
        const int b = rem - a;
        if (a > 28 || b > 28) throw Fail{6};
        if (a > max_m) max_m = a;
        if (b > max_m) max_m = b;
        eqA_off[i] = cur;
        ej.push_back(EqJob{(uint32_t)(i + 1), (uint32_t)a, -1, 0u, cur});
        cur += 1ull << a;
        eqB_off[i] = cur;
        ej.push_back(EqJob{(uint32_t)(i + 1 + a), (uint32_t)b, -1, 0u, cur});
        cur += 1ull << b;
      }
      if (cur > eqall_cap || ej.size() > (size_t)(2 * n)) throw Fail{6};
      h2d_async(d_eq_jobs, ej.data(), ej.size() * sizeof(EqJob));
      launch_eq_jobs(d_z, nullptr, d_eq_jobs, (int)ej.size(), max_m, d_eqall);
    }

    std::vector<ext3> r;
    ext3 cpre = e3_one();  // prod_{k<i} eq(z_k, r_k)
    for (int i = 0; i < j; i++) {
      const int rem = j - i - 1;
      const uint64_t nY = 1ull << rem;
      const int abits = rem / 2;
      const ext3* r_eqA = nullptr;
      const ext3* r_eqB = nullptr;
      if (eqdev) {
        r_eqA = d_eqall + eqA_off[i];
        r_eqB = d_eqall + eqB_off[i];
      } else {
        const uint64_t neq = (1ull << abits) + (1ull << (rem - abits));
        k_eq2<<<(unsigned)((neq + FT_TPB - 1) / FT_TPB), FT_TPB>>>(d_z + i + 1, abits, rem - abits,
                                                                   d_eqA, d_eqB);
        r_eqA = d_eqA;
        r_eqB = d_eqB;
      }
      const RGrid rg = rgrid(nY, T, abits);
      const bool streamed = !stored && i <= s;
      if (streamed) {
        std::vector<ext3> W;
        if (eqdev && !(L == 1 && any_w && i >= 1)) {
          eq_dev_into(d_part, d_part + maxblk / 2, maxblk / 2, r.data(), i, e3_one(), d_W);  // d_sum starts at 2 maxblk
        } else {
          W = eq_table(r.data(), i, e3_one());
          h2d_async(d_W, W.data(), W.size() * sizeof(ext3));
        }
        if (L == 0 && any_w) upload_wr(i, r);
        if (L == 1 && any_w && i >= 1) upload_wr1(i, r, W);
        const bool write = i == s;
        if (write) {
          tab_split = nY >= 2;
          tabn = (tab_split ? 2 : 4) * nY;
          tabb = lay_alloc(tabn);
          tab2b = tab_split ? lay_alloc(tabn) : nullptr;
          upl(d_dst, tabb, tabn);
          upl(d_dst2, tab2b, tabn);
        }
        launch_stream(L, write, T, i, nY, d_W, r_eqA, r_eqB, abits, 2, write ? tab_split : 0,
                      d_part, rg);
      } else if (stored && i == 0) {
        tabb = lvlb[L];
        tabn = lvl_nodes(L);
        k_round_tab<false><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, e3_zero(), r_eqA, r_eqB, abits, 2, 0, L == 0, d_part,
            make_tab_stride(tabb, nullptr, nullptr, (uint64_t)tabn, 0));
      } else {
        const int sp = tab_split;
        if (!sp && !altb) {
          altb = lay_alloc(4 * nY);
          altcap = 4 * nY;
        }
        if (!sp && altcap < 4 * nY) {
          fprintf(stderr, "E1FT_PINGPONG_CAP %zu < %llu\n", altcap, (unsigned long long)(4 * nY));
          return 6;
        }
        Node* nxtb = sp ? tabb : altb;
        const uint64_t dper = sp ? (uint64_t)tabn : 4ull * nY;
        k_round_tab<true><<<rg.g, FT_TPB>>>(
            T, rg.tc, nY, r[i - 1], r_eqA, r_eqB, abits, 2, sp, L == 0, d_part,
            make_tab_stride(tabb, tab2b, nxtb, (uint64_t)tabn, dper));
        CKE(cudaGetLastError());
        if (sp) {
          altb = tab2b;
          altcap = tabn;
          tab2b = nullptr;
        } else {
          altb = tabb;
          altcap = tabn;
        }
        tabb = nxtb;
        tabn = 4 * nY;
        tab_split = 0;
      }
      ext3 h[4], hs[2];
      sum_parts(d_part, d_sum, rg.nb, hs);
      h[0] = e3_add(hs[0], padc);
      h[2] = e3_add(hs[1], padc);
      ext3 msg[4];
      msg[0] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(0))), h[0]);
      const ext3 cz = e3_mul(cpre, z[i]);
      if (force_h1 || selfcheck || e3_eq(z[i], e3_zero())) {
        if (streamed && i < s) {
          launch_stream(L, false, T, i, nY, d_W, r_eqA, r_eqB, abits, 1, 0, d_part, rg);
        } else {
          k_round_tab<false><<<rg.g, FT_TPB>>>(
              T, rg.tc, nY, e3_zero(), r_eqA, r_eqB, abits, 1, tab_split, L == 0, d_part,
              make_tab_stride(tabb, tab2b, nullptr, (uint64_t)tabn, 0));
        }
        sum_parts(d_part, d_sum, rg.nb, hs);
        if (!e3_eq(e3_add(hs[0], padc), h[0])) {
          fprintf(stderr, "E1FT_H1_PASS_MISMATCH layer=%d round=%d\n", j, i);
          return 6;
        }
        h[1] = e3_add(hs[1], padc);
      } else if (e3_eq(cz, e3_zero())) {
        h[1] = e3_zero();  // cpre = 0: every message is 0
      } else {
        h[1] = e3_mul(e3_sub(claim, msg[0]), e3_inv(cz));
      }
      h[3] = e3_add(h[0], e3_scale(e3_sub(h[2], h[1]), 3));
      for (int X = 1; X < 4; X++) msg[X] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(X))), h[X]);
      if (selfcheck && !e3_eq(e3_add(msg[0], msg[1]), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL layer=%d round=%d\n", j, i);
        return 6;
      }
      Bytes pl;
      if (stacked) {  // form (a): t(0), t(2)
        put_e(pl, h[0]);
        put_e(pl, h[2]);
      } else {
        for (int X = 0; X < 4; X++) put_e(pl, msg[X]);
      }
      tx.absorb(TG_ROUND, pl);
      ext3 ri = tx.challenge(TG_CH);
      claim = lagrange4(msg, ri);
      cpre = e3_mul(cpre, eq1(z[i], ri));
      r.push_back(ri);
    }

    std::vector<Node> ch(2 * T);
    if (j == 0) {
      const size_t bytes = (size_t)2 * T * sizeof(Node);
      if (bytes <= 2 * maxblk * sizeof(ext3)) {
        k_gather_nodes<<<1, FT_TPB>>>(lvlb[L], lvl_nodes(L), T, 2, (Node*)d_part);
        CKE(cudaGetLastError());
        d2h_sync(ch.data(), d_part, bytes);
      } else {
        CKE(cudaMemcpy2D(ch.data(), 2 * sizeof(Node), lvlb[L], lvl_nodes(L) * sizeof(Node),
                         2 * sizeof(Node), T, cudaMemcpyDeviceToHost));
      }
    } else {
      std::vector<Node> h4(4 * T);
      const size_t bytes = (size_t)4 * T * sizeof(Node);
      if (bytes <= 2 * maxblk * sizeof(ext3)) {
        k_gather_nodes<<<1, FT_TPB>>>(tabb, tabn, T, 4, (Node*)d_part);
        CKE(cudaGetLastError());
        d2h_sync(h4.data(), d_part, bytes);
      } else {
        CKE(cudaMemcpy2D(h4.data(), 4 * sizeof(Node), tabb, tabn * sizeof(Node), 4 * sizeof(Node), T,
                         cudaMemcpyDeviceToHost));
      }
      const ext3 rl = r[j - 1];
      for (int t = 0; t < T; t++) {
        const Node* c4 = h4.data() + 4 * t;
        ch[2 * t] = fold(c4[0], c4[2], rl);
        ch[2 * t + 1] = fold(c4[1], c4[3], rl);
      }
    }
    ext3 fin[4];  // stacked: (a0, b0, a1, b1) of the stacked tree
    if (stacked) {
      // The top ks variables run over the trees: 4 vectors of 2^ks, pads (0, 1, 0, 1).
      const size_t S = (size_t)1 << ks;
      std::vector<ext3> v[4];
      for (int c = 0; c < 4; c++) v[c].assign(S, c & 1 ? e3_one() : e3_zero());
      for (int t = 0; t < T; t++) {
        v[0][t] = ch[2 * t].p;
        v[1][t] = ch[2 * t].q;
        v[2][t] = ch[2 * t + 1].p;
        v[3][t] = ch[2 * t + 1].q;
      }
      auto G = [&](const ext3* a) {
        return e3_add(e3_add(e3_mul(a[0], a[3]), e3_mul(a[2], a[1])), e3_mul(lam, e3_mul(a[1], a[3])));
      };
      for (int u = 0; u < ks; u++) {
        const int i = j + u;
        const size_t s2 = v[0].size() / 2;
        const std::vector<ext3> er = eq_table(z.data() + i + 1, ks - u - 1, e3_one());
        ext3 h[4];
        for (int X = 0; X < 3; X++) {
          const ext3 x = e3_from_base(X);
          ext3 acc = e3_zero();
          for (size_t w = 0; w < s2; w++) {
            ext3 a[4];
            for (int c = 0; c < 4; c++) a[c] = eqdev ? lin012(v[c][2 * w], v[c][2 * w + 1], X) : lin(v[c][2 * w], v[c][2 * w + 1], x);
            acc = e3_add(acc, e3_mul(er[w], G(a)));
          }
          h[X] = acc;
        }
        h[3] = e3_add(h[0], e3_scale(e3_sub(h[2], h[1]), 3));
        ext3 msg[4];
        for (int X = 0; X < 4; X++) msg[X] = e3_mul(e3_mul(cpre, eq1(z[i], e3_from_base(X))), h[X]);
        if (selfcheck && !e3_eq(e3_add(msg[0], msg[1]), claim)) {
          fprintf(stderr, "E1FT_SELFCHECK_FAIL layer=%d tree round=%d\n", j, u);
          return 6;
        }
        Bytes pl;
        put_e(pl, h[0]);
        put_e(pl, h[2]);
        tx.absorb(TG_ROUND, pl);
        const ext3 ri = tx.challenge(TG_CH);
        claim = lagrange4(msg, ri);
        cpre = e3_mul(cpre, eq1(z[i], ri));
        r.push_back(ri);
        for (int c = 0; c < 4; c++) {
          for (size_t w = 0; w < s2; w++) v[c][w] = lin(v[c][2 * w], v[c][2 * w + 1], ri);
          v[c].resize(s2);
        }
      }
      for (int c = 0; c < 4; c++) fin[c] = v[c][0];
    }
    Bytes cpl;
    if (stacked) {
      for (int c = 0; c < 4; c++) put_e(cpl, fin[c]);
    } else {
      for (int t = 0; t < T; t++) {
        put_e(cpl, ch[2 * t].p);
        put_e(cpl, ch[2 * t].q);
        put_e(cpl, ch[2 * t + 1].p);
        put_e(cpl, ch[2 * t + 1].q);
      }
    }
    if (selfcheck && stacked) {
      ext3 e = e3_one();
      for (size_t k = 0; k < r.size(); k++) e = e3_mul(e, eq1(z[k], r[k]));
      const ext3 g = e3_add(e3_add(e3_mul(fin[0], fin[3]), e3_mul(fin[2], fin[1])), e3_mul(lam, e3_mul(fin[1], fin[3])));
      if (!e3_eq(e3_mul(e, g), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL children layer=%d\n", j);
        return 6;
      }
    } else if (selfcheck) {
      ext3 g = e3_zero();
      for (int t = 0; t < T; t++) {
        const Node &a = ch[2 * t], &b = ch[2 * t + 1];
        ext3 num = e3_add(e3_mul(a.p, b.q), e3_mul(b.p, a.q));
        g = e3_add(g, e3_add(e3_mul(eta[2 * t], num), e3_mul(eta[2 * t + 1], e3_mul(a.q, b.q))));
      }
      ext3 e = e3_one();
      for (int k = 0; k < j; k++) e = e3_mul(e, eq1(z[k], r[k]));
      if (!e3_eq(e3_mul(e, g), claim)) {
        fprintf(stderr, "E1FT_SELFCHECK_FAIL children layer=%d\n", j);
        return 6;
      }
    }
    tx.absorb(TG_CHILDREN, cpl);
    ext3 xi = tx.challenge(TG_LAYER);
    if (stacked) {
      Ps = lin(fin[0], fin[2], xi);
      Qs = lin(fin[1], fin[3], xi);
    } else {
      for (int t = 0; t < T; t++) {
        P[t] = lin(ch[2 * t].p, ch[2 * t + 1].p, xi);
        Q[t] = lin(ch[2 * t].q, ch[2 * t + 1].q, xi);
      }
    }
    std::vector<ext3> nz;
    nz.push_back(xi);
    nz.insert(nz.end(), r.begin(), r.end());
    z.swap(nz);
    std::vector<void*> to_rel;
    to_rel.reserve(lay_bufs.size() + 1);
    for (Node* pb : lay_bufs) to_rel.push_back(pb);
    lay_bufs.clear();
    tabb = tab2b = altb = nullptr;
    altcap = 0;
    if (stored && lvlb[L]) {
      to_rel.push_back(lvlb[L]);
      lvlb[L] = nullptr;
    }
    own.rel_many(to_rel);
  }
  if (stacked) {
    // ft/unstack: per tree the 1 leaf value at zeta_leaf the verifier cannot
    // compute: q~ for R, W (public p), p~ for Y, T (public q).
    const int lb = n / 2;
    const size_t H = (size_t)1 << (n - lb);
    const std::vector<ext3> ehi = eq_table(z.data() + lb, n - lb, e3_one());
    ext3* d_elo;
    if (eqdev) {
      d_elo = (ext3*)own.alloc(((size_t)1 << lb) * sizeof(ext3), true);
      eq_dev(z.data(), lb, e3_one(), d_elo);
    } else {
      d_elo = up(eq_table(z.data(), lb, e3_one()));
    }
    ext3* d_o = (ext3*)own.alloc(H * sizeof(ext3), false);
    std::vector<ext3> ho(H);
    Bytes pl;
    for (int t = 0; t < T; t++) {
      const bool ext = hd[t].kind == K_Y;
      if (ext) k_mle<true><<<(unsigned)H, FT_TPB>>>((const uint64_t*)hd[t].ycol, d_elo, lb, d_o);
      else k_mle<false><<<(unsigned)H, FT_TPB>>>(hd[t].col, d_elo, lb, d_o);
      CKE(cudaGetLastError());
      d2h_sync(ho.data(), d_o, H * sizeof(ext3));
      ext3 m = e3_zero();
      for (size_t h = 0; h < H; h++) m = e3_add(m, e3_mul(ehi[h], ho[h]));
      put_e(pl, (hd[t].kind == K_R || hd[t].kind == K_W) ? e3_sub(hd[t].c, m) : m);
    }
    tx.absorb(TG_UNSTACK, pl);
  }
  CKE(cudaStreamSynchronize(cudaStreamPerThread));
  st->ft_alloc_peak_B = g_mem.peak;
  st->aux_B = g_mem.in_live;
  st->used_peak_B = g_mem.peak_used;
  st->dev_total_B = g_mem.total;
  return 0;
}

}  // namespace e1ft

extern "C" int32_t zkml_e1ft_prove(int32_t n, int32_t T, const zkml_e1ft_tree* trees,
                                   const zkml_e1ft_tx* tx, int32_t ls, int32_t flags, void* stream,
                                   zkml_e1ft_stats* st) {
  if (!trees || !tx || !tx->absorb || !tx->challenge || !st) return 2;
  memset(st, 0, sizeof(*st));
  st->ls = ls;
  st->bad_tree = -1;
  // Owned's destructor has scrubbed and freed (or held) every block here.
  try {
    return e1ft::run(n, T, trees, tx, ls, flags, (cudaStream_t)stream, st);
  } catch (const e1ft::Fail& f) {
    (void)cudaGetLastError();
    return f.rc;
  } catch (const e1ft::FtDie& f) {
    (void)cudaGetLastError();
    return f.rc;
  } catch (...) {
    (void)cudaGetLastError();
    return 6;
  }
}

#include "ft_ragged.cu"

// ---- Masked stack, Form (b) (K-C2 design 5.1 to 5.3) ------------------------
// The device twin of verify_ft_stack_masked (fasr_next/ft_stack.rs): T
// blinded roots ((P + c Q) d, Q d) with c, d in the R-C frame; then level A
// (atoms P + c Q, Q, d), level B (P, Q, c) and the deep layers, each 1 masked
// unit F = eps (eq g + 2^-n delta) + S, S = sum_l s_l(y_l) from the R-B
// blocks (degree 3, the last round raised to 5 with atoms V + kappa(X) u).
// R-B frames: level A 0 .. k-1, level B k .. 2k-1, then the deep layers. The
// leaves are read in place with pads by index, so k + depth <= 27. The host
// sees only the blinded roots, mu_t, the round values and the masked
// children; levels, work arrays, sums and the slot are secret class and
// scrubbed before their free.
// Tags of the callback: 2 sc/round, 3 sc/ch, 16 ftm/roots, 17 ftm/zeta,
// 18 ftm/lam, 19 ftm/children, 20 ftm/xi, 21 msc/mu_t, 22 msc/eps.
#include <algorithm>

extern "C" {
typedef struct {
  uint32_t T, depth;         // trees (1 .. 1024), depth >= 1, k + depth <= 27
  const uint64_t* leaves;    // device: T x 2^depth leaves (p, q), 6 canonical words, tree-major
  const uint64_t* slot;      // device: the chunk slot (R-B, R-F)
  uint64_t slot_cells;       // cells of slot
  const uint64_t* tail;      // device: the oracle of the R-C frame, O_tail (null: slot)
  uint64_t tail_cells;       // cells of tail (unused when tail is null)
  uint64_t rb, rf, rc;       // R-B round frame 0, R-F level 0 (slot); R-C frame (tail)
} zkml_e1ft_mft_in;

typedef struct {
  float ms_levels, ms_ragged, ms_deep, ms_total;  // device event times
  uint64_t dev_B;                                 // device bytes taken
  uint64_t need_B;                                // bound checked against free memory first
  uint64_t used_B;                                // device bytes in use after the allocations
  uint64_t held_B;                                // bytes held, not freed (scrub failed)
  uint32_t k, rounds, absorbs, squeezes;
  int32_t scrubbed;                               // every block zeroed before its free
  int32_t scrub_fail;                             // blocks held
} zkml_e1ft_mft_stats;
}

namespace e1ft {

enum { TG_M_ROOTS = 16, TG_M_ZETA = 17, TG_M_LAM = 18, TG_M_CHILDREN = 19, TG_M_XI = 20, TG_MU_T = 21, TG_EPS = 22 };

#define MFT_TPB 128
#define MFT_MAXV 27
#define MFT_KMAX 10
#define MFT_NB_MAX 1024
#define MFT_INV2 0x7FFFFFFF80000001ull

// (a0, b0, a1, b1): nodes 2y, 2y + 1 of the level below, in memory order.
struct Q4 {
  ext3 v[4];
};

struct MftScal {
  ext3 G[5];             // round sums at the sent nodes
  ext3 P;                // sum_{l < i} s_l(r_l)
  ext3 delta;            // incoming shift of the unit
  ext3 tail[MFT_MAXV];   // sum_{l > i} (s_l(0) + s_l(1))
};

struct MftBegin {
  uint64_t cell[4];  // R-F groups of the shift
  ext3 w[4];         // their weights
  uint64_t rb0;      // R-B cell of round 0
  uint32_t n;
};

struct MftComb {
  ext3 eps, cpre, zi, rprev;
  uint64_t cprev, ccur, inv_pow, scale;
  uint32_t i, dcur, nx, has_prev;
};

// Public metadata of 1 ragged round.
struct MftRag {
  ext3 z[MFT_KMAX];  // eq point of the level
  ext3 lam;
  uint32_t k, i;
};

__device__ __forceinline__ ext3 mft_ld(const uint64_t* p, uint64_t stride) {
  return ext3{p[0], p[stride], p[2 * stride]};
}
__device__ __forceinline__ void mft_st(uint64_t* p, ext3 v) {
  p[0] = v.c0;
  p[1] = v.c1;
  p[2] = v.c2;
}

// s(x) of the R-B block at cell (degree 3: cell e + 4 t; 4 .. 7: e + 8 t).
__device__ __forceinline__ ext3 mft_block(const uint64_t* slot, uint64_t cell, uint32_t d, ext3 x) {
  const uint64_t st = d <= 3 ? 4 : 8;
  ext3 acc = e3_zero();
  for (int e = (int)d; e >= 0; e--) acc = e3_add(e3_mul(acc, x), mft_ld(slot + cell + e, st));
  return acc;
}

// g = a0 b1 + a1 b0 + lam b0 b1 on (a0, b0, a1, b1).
__device__ __forceinline__ ext3 mft_g(const ext3* a, ext3 lam) {
  return e3_add(e3_add(e3_mul(a[0], a[3]), e3_mul(a[2], a[1])), e3_mul(lam, e3_mul(a[1], a[3])));
}

// g of a ragged level on (a0, a1, a2): MODE 0 (A) (X + lam Y) Z; 1 (B) X + (Z + lam) Y.
template <uint32_t MODE>
__device__ __forceinline__ ext3 mft_rag_g(const ext3* a, ext3 lam) {
  if constexpr (MODE == 0) return e3_mul(e3_add(a[0], e3_mul(lam, a[1])), a[2]);
  else return e3_add(a[0], e3_mul(e3_add(a[2], lam), a[1]));
}

// Q4 entry q of src, the pad (0, 1, 0, 1) from entry nq on (public index).
__device__ __forceinline__ Q4 mft_q4(const Q4* __restrict__ src, uint64_t q, uint64_t nq) {
  Q4 v{{e3_zero(), e3_one(), e3_zero(), e3_one()}};
  if (q < nq) v = src[q];
  return v;
}

__device__ __forceinline__ Node mft_leaf(const uint64_t* __restrict__ leaves, uint64_t i, uint64_t nreal) {
  Node v{e3_zero(), e3_one()};
  if (i < nreal) v = Node{mft_ld(leaves + 6 * i, 1), mft_ld(leaves + 6 * i + 3, 1)};
  return v;
}

// Constant flow: bad |= (w >= p) over n words, 1 atomicOr per thread.
__global__ void k_mft_canon(const uint64_t* __restrict__ w, uint64_t n, uint32_t* __restrict__ bad) {
  uint32_t acc = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    acc |= (uint32_t)(w[i] >= GL_P);
  atomicOr(bad, acc);
}

// Level NV - 1 from the leaves in place; leaves from nreal on are pads (0, 1).
__global__ void k_mft_merge_leaf(const uint64_t* __restrict__ leaves, Node* __restrict__ dst, uint64_t n,
                                 uint64_t nreal) {
  for (uint64_t y = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; y < n;
       y += (uint64_t)gridDim.x * blockDim.x) {
    const Node a = mft_leaf(leaves, 2 * y, nreal), b = mft_leaf(leaves, 2 * y + 1, nreal);
    dst[y] = Node{e3_add(e3_mul(a.p, b.q), e3_mul(b.p, a.q)), e3_mul(a.q, b.q)};
  }
}

__global__ void k_mft_merge(const Node* __restrict__ src, Node* __restrict__ dst, uint64_t n) {
  for (uint64_t y = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; y < n;
       y += (uint64_t)gridDim.x * blockDim.x) {
    const Node a = src[2 * y], b = src[2 * y + 1];
    dst[y] = Node{e3_add(e3_mul(a.p, b.q), e3_mul(b.p, a.q)), e3_mul(a.q, b.q)};
  }
}

__global__ void k_mft_blind(const Node* __restrict__ roots, const uint64_t* __restrict__ cd,
                            uint64_t* __restrict__ out, uint32_t T, uint32_t k) {
  const uint64_t n = 1ull << k;
  for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < T; u += gridDim.x * blockDim.x) {
    const ext3 c = mft_ld(cd + u, 2 * n), d = mft_ld(cd + u + n, 2 * n);
    const Node r = roots[u];
    mft_st(out + 6 * (uint64_t)u, e3_mul(e3_add(r.p, e3_mul(c, r.q)), d));
    mft_st(out + 6 * (uint64_t)u + 3, e3_mul(r.q, d));
  }
}

// 1 thread: delta, the tails and mu_t = 2^(n-1) sum_l (s_l(0) + s_l(1)) (public).
__global__ void k_mft_begin(const uint64_t* __restrict__ slot, MftScal* __restrict__ sc,
                            uint64_t* __restrict__ out, MftBegin a) {
  ext3 dl = e3_zero();
  for (int q = 0; q < 4; q++) dl = e3_add(dl, e3_mul(a.w[q], mft_ld(slot + a.cell[q], 1)));
  sc->delta = dl;
  sc->P = e3_zero();
  ext3 run = e3_zero();
  for (int l = (int)a.n - 1; l >= 0; l--) {
    sc->tail[l] = run;
    const uint32_t d = l + 1 == (int)a.n ? 5 : 3;
    const uint64_t cell = a.rb0 + 32ull * (uint64_t)l;
    run = e3_add(run, e3_add(mft_block(slot, cell, d, e3_zero()), mft_block(slot, cell, d, e3_one())));
  }
  mft_st(out, e3_scale(run, 1ull << (a.n - 1)));
}

// Round sums at X = 0, 2, 3 of 1 non-last deep round; weight eqA[m lo] eqB[m hi].
__global__ void k_mft_round(const Q4* __restrict__ src, const ext3* __restrict__ eqA,
                            const ext3* __restrict__ eqB, ext3* __restrict__ part, uint64_t npairs,
                            int abits, ext3 lam, uint64_t nq) {
  __shared__ ext3 sh[3][MFT_TPB];
  ext3 acc[3] = {e3_zero(), e3_zero(), e3_zero()};
  const uint64_t amask = (1ull << abits) - 1;
  for (uint64_t m = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; m < npairs;
       m += (uint64_t)gridDim.x * blockDim.x) {
    const Q4 lo = mft_q4(src, 2 * m, nq), hi = mft_q4(src, 2 * m + 1, nq);
    const ext3 w = e3_mul(eqA[m & amask], eqB[m >> abits]);
    ext3 dd[4], at[4];
#pragma unroll
    for (int c = 0; c < 4; c++) dd[c] = e3_sub(hi.v[c], lo.v[c]);
    acc[0] = e3_add(acc[0], e3_mul(w, mft_g(lo.v, lam)));
#pragma unroll
    for (int c = 0; c < 4; c++) at[c] = e3_add(lo.v[c], e3_add(dd[c], dd[c]));
    acc[1] = e3_add(acc[1], e3_mul(w, mft_g(at, lam)));
#pragma unroll
    for (int c = 0; c < 4; c++) at[c] = e3_add(at[c], dd[c]);
    acc[2] = e3_add(acc[2], e3_mul(w, mft_g(at, lam)));
  }
#pragma unroll
  for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = acc[x];
  __syncthreads();
  for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = e3_add(sh[x][threadIdx.x], sh[x][threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int x = 0; x < 3; x++) part[3 * (uint64_t)blockIdx.x + x] = sh[x][0];
}

// 1 block: the nb block partials into G[0..2].
__global__ void k_mft_sum(const ext3* __restrict__ part, MftScal* __restrict__ sc, uint64_t nb) {
  __shared__ ext3 sh[3][MFT_TPB];
  ext3 s3[3] = {e3_zero(), e3_zero(), e3_zero()};
  for (uint64_t b = threadIdx.x; b < nb; b += blockDim.x)
    for (int x = 0; x < 3; x++) s3[x] = e3_add(s3[x], part[3 * b + x]);
  for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = s3[x];
  __syncthreads();
  for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = e3_add(sh[x][threadIdx.x], sh[x][threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int x = 0; x < 3; x++) sc->G[x] = sh[x][0];
}

// 1 thread: the raised last deep round at X = 0, 2, 3, 4, 5, atoms + kappa(X) u.
__global__ void k_mft_last(const Q4* __restrict__ src, const uint64_t* __restrict__ slot,
                           MftScal* __restrict__ sc, uint64_t gcell, ext3 lam, uint64_t nq) {
  const uint64_t xs[5] = {0, 2, 3, 4, 5};
  const uint64_t kx[5] = {0, GL_P - 2, GL_P - 6, GL_P - 12, GL_P - 20};
  const int hm[4] = {0, 2, 1, 3};
  const Q4 lo = mft_q4(src, 0, nq), hi = mft_q4(src, 1, nq);
  ext3 u[4], dd[4], at[4];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    u[c] = mft_ld(slot + gcell + 4 * hm[c], 1);
    dd[c] = e3_sub(hi.v[c], lo.v[c]);
  }
#pragma unroll
  for (int j = 0; j < 5; j++) {
#pragma unroll
    for (int c = 0; c < 4; c++) at[c] = e3_add(e3_add(lo.v[c], e3_scale(dd[c], xs[j])), e3_scale(u[c], kx[j]));
    sc->G[j] = mft_g(at, lam);
  }
}

// 1 thread: P += s_(i-1)(r_(i-1)), then h(X) = eps (cpre eq1(z_i, X) G(X) + 2^-(i+1) delta)
// + 2^(n-1-i) (P + s_i(X) + tail_i / 2) at the nx sent nodes (public).
__global__ void k_mft_combine(MftScal* __restrict__ sc, const uint64_t* __restrict__ slot,
                              uint64_t* __restrict__ out, MftComb a) {
  if (a.has_prev) sc->P = e3_add(sc->P, mft_block(slot, a.cprev, 3, a.rprev));
  const ext3 one = e3_one();
  const ext3 P = sc->P, dl = e3_scale(sc->delta, a.inv_pow), tl = e3_scale(sc->tail[a.i], MFT_INV2);
  for (uint32_t j = 0; j < a.nx; j++) {
    const ext3 xe = e3_from_base(j == 0 ? 0 : j + 1);
    const ext3 eq1 = e3_add(e3_mul(e3_sub(one, a.zi), e3_sub(one, xe)), e3_mul(a.zi, xe));
    const ext3 lhs = e3_mul(a.eps, e3_add(e3_mul(e3_mul(a.cpre, eq1), sc->G[j]), dl));
    const ext3 rhs = e3_scale(e3_add(e3_add(P, mft_block(slot, a.ccur, a.dcur, xe)), tl), a.scale);
    mft_st(out + 3 * j, e3_add(lhs, rhs));
  }
}

// 1 thread: masked children V(r) + kappa(r) u in wire order (a0, b0, a1, b1) (public).
__global__ void k_mft_children(const Q4* __restrict__ src, const uint64_t* __restrict__ slot,
                               uint64_t* __restrict__ out, uint64_t gcell, ext3 r, uint64_t nq) {
  const int hm[4] = {0, 2, 1, 3};
  const Q4 lo = mft_q4(src, 0, nq), hi = mft_q4(src, 1, nq);
  const ext3 kr = e3_mul(r, e3_sub(e3_one(), r));
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const ext3 v = e3_add(lo.v[c], e3_mul(r, e3_sub(hi.v[c], lo.v[c])));
    mft_st(out + 3 * c, e3_add(v, e3_mul(kr, mft_ld(slot + gcell + 4 * hm[c], 1))));
  }
}

__global__ void k_mft_fold(const Q4* __restrict__ src, Q4* __restrict__ dst, uint64_t npairs, ext3 r, uint64_t nq) {
  for (uint64_t m = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; m < npairs;
       m += (uint64_t)gridDim.x * blockDim.x) {
    const Q4 lo = mft_q4(src, 2 * m, nq), hi = mft_q4(src, 2 * m + 1, nq);
    Q4 o;
#pragma unroll
    for (int c = 0; c < 4; c++) o.v[c] = e3_add(lo.v[c], e3_mul(r, e3_sub(hi.v[c], lo.v[c])));
    dst[m] = o;
  }
}

// Atoms of a ragged level at tab[h 2^k + u]: A (P + c Q, Q, d), B (P, Q, c); c, d of u >= T are 0, 1.
__global__ void k_mft_rag_atoms(const Node* __restrict__ roots, const uint64_t* __restrict__ cd,
                                ext3* __restrict__ tab, uint32_t T, uint32_t k, uint32_t mode) {
  const uint64_t n = 1ull << k;
  for (uint64_t u = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; u < n; u += (uint64_t)gridDim.x * blockDim.x) {
    const Node r = roots[u];
    ext3 c = e3_zero(), d = e3_one();
    if (u < T) {
      c = mft_ld(cd + u, 2 * n);
      d = mft_ld(cd + u + n, 2 * n);
    }
    const ext3 x = e3_add(r.p, e3_mul(c, r.q));
    tab[u] = mode ? r.p : x;
    tab[n + u] = r.q;
    tab[2 * n + u] = mode ? c : d;
  }
}

// 1 block: non-last round a.i of a ragged level at X = 0, 2, 3 into G[0..2]; atoms at stride cap.
template <uint32_t MODE>
__global__ void k_mft_rag_round(const ext3* __restrict__ tab, MftScal* __restrict__ sc, uint64_t cap,
                                uint64_t npairs, MftRag a) {
  __shared__ ext3 sh[3][MFT_TPB];
  ext3 acc[3] = {e3_zero(), e3_zero(), e3_zero()};
  for (uint64_t m = threadIdx.x; m < npairs; m += blockDim.x) {
    ext3 w = e3_one();
    for (uint32_t b = 0; a.i + 1 + b < a.k; b++) {
      const ext3 zb = a.z[a.i + 1 + b];
      w = e3_mul(w, ((m >> b) & 1) ? zb : e3_sub(e3_one(), zb));
    }
    ext3 lo[3], dd[3], at[3];
#pragma unroll
    for (int h = 0; h < 3; h++) {
      lo[h] = tab[h * cap + 2 * m];
      dd[h] = e3_sub(tab[h * cap + 2 * m + 1], lo[h]);
    }
    acc[0] = e3_add(acc[0], e3_mul(w, mft_rag_g<MODE>(lo, a.lam)));
#pragma unroll
    for (int h = 0; h < 3; h++) at[h] = e3_add(lo[h], e3_add(dd[h], dd[h]));
    acc[1] = e3_add(acc[1], e3_mul(w, mft_rag_g<MODE>(at, a.lam)));
#pragma unroll
    for (int h = 0; h < 3; h++) at[h] = e3_add(at[h], dd[h]);
    acc[2] = e3_add(acc[2], e3_mul(w, mft_rag_g<MODE>(at, a.lam)));
  }
#pragma unroll
  for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = acc[x];
  __syncthreads();
  for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      for (int x = 0; x < 3; x++) sh[x][threadIdx.x] = e3_add(sh[x][threadIdx.x], sh[x][threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int x = 0; x < 3; x++) sc->G[x] = sh[x][0];
}

// 1 thread: the raised last ragged round at X = 0, 2, 3, 4, 5, atoms + kappa(X) u.
template <uint32_t MODE>
__global__ void k_mft_rag_last(const ext3* __restrict__ tab, const uint64_t* __restrict__ u0,
                               const uint64_t* __restrict__ u1, const uint64_t* __restrict__ u2,
                               MftScal* __restrict__ sc, uint64_t cap, ext3 lam) {
  const uint64_t xs[5] = {0, 2, 3, 4, 5};
  const uint64_t kx[5] = {0, GL_P - 2, GL_P - 6, GL_P - 12, GL_P - 20};
  const ext3 u[3] = {mft_ld(u0, 1), mft_ld(u1, 1), mft_ld(u2, 1)};
  ext3 lo[3], dd[3], at[3];
#pragma unroll
  for (int h = 0; h < 3; h++) {
    lo[h] = tab[h * cap];
    dd[h] = e3_sub(tab[h * cap + 1], lo[h]);
  }
#pragma unroll
  for (int j = 0; j < 5; j++) {
#pragma unroll
    for (int h = 0; h < 3; h++) at[h] = e3_add(e3_add(lo[h], e3_scale(dd[h], xs[j])), e3_scale(u[h], kx[j]));
    sc->G[j] = mft_rag_g<MODE>(at, lam);
  }
}

// 1 thread: masked children V(r) + kappa(r) u of a ragged level (X, Y, Z) (public).
__global__ void k_mft_rag_children(const ext3* __restrict__ tab, const uint64_t* __restrict__ u0,
                                   const uint64_t* __restrict__ u1, const uint64_t* __restrict__ u2,
                                   uint64_t* __restrict__ out, uint64_t cap, ext3 r) {
  const uint64_t* u[3] = {u0, u1, u2};
  const ext3 kr = e3_mul(r, e3_sub(e3_one(), r));
#pragma unroll
  for (int h = 0; h < 3; h++) {
    const ext3 lo = tab[h * cap], v = e3_add(lo, e3_mul(r, e3_sub(tab[h * cap + 1], lo)));
    mft_st(out + 3 * h, e3_add(v, e3_mul(kr, mft_ld(u[h], 1))));
  }
}

__global__ void k_mft_rag_fold(const ext3* __restrict__ src, ext3* __restrict__ dst, uint64_t cap,
                               uint64_t npairs, ext3 r) {
  for (uint64_t m = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; m < npairs;
       m += (uint64_t)gridDim.x * blockDim.x) {
#pragma unroll
    for (int h = 0; h < 3; h++) {
      const ext3 lo = src[h * cap + 2 * m];
      dst[h * cap + m] = e3_add(lo, e3_mul(r, e3_sub(src[h * cap + 2 * m + 1], lo)));
    }
  }
}

// Device blocks of 1 call. Each is zeroed on the stream and synced before
// its free; a block whose scrub fails is held, not freed (stats held_B).
struct MftBufs {
  cudaStream_t s;
  zkml_e1ft_mft_stats* st;
  std::vector<std::pair<void*, size_t>> b;
  uint64_t bytes = 0;
  MftBufs(cudaStream_t sm, zkml_e1ft_mft_stats* so) : s(sm), st(so) {}
  template <class X>
  X* get(size_t n) {
    void* p = nullptr;
    const size_t by = n * sizeof(X);
    if (cudaMalloc(&p, by) != cudaSuccess) throw Fail{3};
    b.push_back({p, by});
    bytes += by;
    CKE(cudaMemsetAsync(p, 0, by, s));
    return (X*)p;
  }
  // Zero 1 block now (it stays allocated and is scrubbed again on exit).
  void scrub(void* p) {
    for (auto& x : b)
      if (x.first == p) CKE(cudaMemsetAsync(p, 0, x.second, s));
  }
  ~MftBufs() {
    std::vector<uint8_t> ok(b.size(), 0);
    for (size_t i = 0; i < b.size(); i++) ok[i] = cudaMemsetAsync(b[i].first, 0, b[i].second, s) == cudaSuccess;
    const bool synced = cudaStreamSynchronize(s) == cudaSuccess;
    int32_t good = 1;
    for (size_t i = 0; i < b.size(); i++) {
#ifdef ZKML_DEVPOOL_H
      const bool freed = ok[i] && synced &&
                         (b[i].second > ((size_t)2 << 20)
                              ? zkml_pool_free_scrubbed_c(b[i].first, ZKML_POOL_SITE, s) == 0
                              : cudaFree(b[i].first) == cudaSuccess);
#else
      const bool freed = ok[i] && synced && cudaFree(b[i].first) == cudaSuccess;
#endif
      if (freed) continue;
      good = 0;
      st->scrub_fail++;
      st->held_B += b[i].second;
    }
    (void)cudaGetLastError();
    st->scrubbed = good;
  }
};

struct MftTx {
  const zkml_e1ft_tx* t;
  uint32_t absorbs = 0, squeezes = 0;
  void absorb(uint32_t tag, const ext3* v, size_t n) {
    std::vector<uint64_t> w(3 * n);
    for (size_t i = 0; i < n; i++) {
      w[3 * i] = gl_canon(v[i].c0);
      w[3 * i + 1] = gl_canon(v[i].c1);
      w[3 * i + 2] = gl_canon(v[i].c2);
    }
    if (t->absorb(t->ctx, tag, w.data(), w.size()) != 0) throw Fail{4};
    absorbs++;
  }
  ext3 challenge(uint32_t tag) {
    uint64_t o[3];
    if (t->challenge(t->ctx, tag, o) != 0) throw Fail{4};
    if (o[0] >= GL_P || o[1] >= GL_P || o[2] >= GL_P) throw Fail{4};
    squeezes++;
    return ext3{o[0], o[1], o[2]};
  }
};

static uint32_t mft_blocks(uint64_t n) {
  const uint64_t b = (n + MFT_TPB - 1) / MFT_TPB;
  return (uint32_t)(b < 1 ? 1 : (b > 65535 ? 65535 : b));
}

static void mft_d2h(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  CKE(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s));
  CKE(cudaStreamSynchronize(s));
}

static ext3 mft_e(const uint64_t* w) { return ext3{w[0], w[1], w[2]}; }

static ext3 mft_kappa(ext3 y) { return e3_mul(y, e3_sub(e3_one(), y)); }

static bool mft_is(ext3 v, uint64_t c0) {
  return gl_canon(v.c0) == c0 && gl_canon(v.c1) == 0 && gl_canon(v.c2) == 0;
}

// The verifier refuses a zero eps, lam or kappa: so does the prover (rc 12).
static ext3 mft_nonzero(ext3 v) {
  if (mft_is(v, 0)) throw Fail{12};
  return v;
}

static ext3 mft_eq1(ext3 z, ext3 r) {
  const ext3 one = e3_one();
  return e3_add(e3_mul(e3_sub(one, z), e3_sub(one, r)), e3_mul(z, r));
}

// Device state of 1 call.
struct MftWork {
  const uint64_t* slot;
  MftScal* sc;
  uint64_t* dout;
  ext3* tab[2];
};

// 1 ragged level v (0 A, 1 B) as 1 Form (b) unit: R-B frames from b.rb0,
// shift b, masks u (R-F, R-C homes). Returns its point.
static std::vector<ext3> mft_level(uint32_t v, uint32_t k, uint32_t T, const Node* roots, const uint64_t* cd,
                                   const uint64_t* const* u, MftBegin b, const std::vector<ext3>& z, ext3 lam,
                                   MftWork& wk, MftTx& tx, cudaStream_t s) {
  const uint64_t cap = 1ull << k;
  k_mft_rag_atoms<<<mft_blocks(cap), MFT_TPB, 0, s>>>(roots, cd, wk.tab[0], T, k, v);
  CKE(cudaGetLastError());
  b.n = k;
  k_mft_begin<<<1, 1, 0, s>>>(wk.slot, wk.sc, wk.dout, b);
  CKE(cudaGetLastError());
  uint64_t o[3 * 5];
  mft_d2h(o, wk.dout, 24, s);
  const ext3 mu = mft_e(o);
  tx.absorb(TG_MU_T, &mu, 1);
  const ext3 eps = mft_nonzero(tx.challenge(TG_EPS));
  MftRag a{};
  for (uint32_t i = 0; i < k; i++) a.z[i] = z[i];
  a.lam = lam;
  a.k = k;
  ext3 cpre = e3_one(), rprev = e3_zero();
  uint64_t inv_pow = MFT_INV2;
  std::vector<ext3> rho;
  int cur = 0;
  for (uint32_t i = 0; i < k; i++) {
    const bool last = i + 1 == k;
    const uint64_t npairs = 1ull << (k - 1 - i);
    if (!last) {
      a.i = i;
      if (v) k_mft_rag_round<1><<<1, MFT_TPB, 0, s>>>(wk.tab[cur], wk.sc, cap, npairs, a);
      else k_mft_rag_round<0><<<1, MFT_TPB, 0, s>>>(wk.tab[cur], wk.sc, cap, npairs, a);
    } else if (v) {
      k_mft_rag_last<1><<<1, 1, 0, s>>>(wk.tab[cur], u[0], u[1], u[2], wk.sc, cap, lam);
    } else {
      k_mft_rag_last<0><<<1, 1, 0, s>>>(wk.tab[cur], u[0], u[1], u[2], wk.sc, cap, lam);
    }
    CKE(cudaGetLastError());
    MftComb c{};
    c.eps = eps;
    c.cpre = cpre;
    c.zi = z[i];
    c.rprev = rprev;
    c.has_prev = i > 0;
    c.cprev = i > 0 ? b.rb0 + 32 * (i - 1) : 0;
    c.ccur = b.rb0 + 32 * i;
    c.dcur = last ? 5 : 3;
    c.nx = last ? 5 : 3;
    c.i = i;
    c.inv_pow = inv_pow;
    c.scale = 1ull << (k - 1 - i);
    k_mft_combine<<<1, 1, 0, s>>>(wk.sc, wk.slot, wk.dout, c);
    CKE(cudaGetLastError());
    mft_d2h(o, wk.dout, 24 * c.nx, s);
    ext3 h[5];
    for (uint32_t x = 0; x < c.nx; x++) h[x] = mft_e(o + 3 * x);
    tx.absorb(TG_ROUND, h, c.nx);
    const ext3 r = tx.challenge(TG_CH);
    cpre = e3_mul(cpre, mft_eq1(z[i], r));
    rprev = r;
    inv_pow = gl_mul(inv_pow, MFT_INV2);
    rho.push_back(r);
    if (!last) {
      k_mft_rag_fold<<<mft_blocks(npairs), MFT_TPB, 0, s>>>(wk.tab[cur], wk.tab[cur ^ 1], cap, npairs, r);
      CKE(cudaGetLastError());
      cur ^= 1;
    }
  }
  mft_nonzero(mft_kappa(rprev));
  k_mft_rag_children<<<1, 1, 0, s>>>(wk.tab[cur], u[0], u[1], u[2], wk.dout, cap, rprev);
  CKE(cudaGetLastError());
  mft_d2h(o, wk.dout, 24 * 3, s);
  const ext3 ch[3] = {mft_e(o), mft_e(o + 3), mft_e(o + 6)};
  tx.absorb(TG_M_CHILDREN, ch, 3);
  ft_pin_wipe(o, sizeof(o));
  return rho;
}

// Public geometry: alignment, bounds and disjoint regions (rc 10).
static int mft_geom(const zkml_e1ft_mft_in* in, uint32_t k, uint32_t depth, uint64_t tail_cells, bool one) {
  const uint64_t nk = 1ull << k;
  const uint64_t nrb = 32 * (2ull * k + (uint64_t)depth * k + (uint64_t)depth * (depth - 1) / 2);
  const uint64_t nrf = 16ull * (2 + depth), nrc = 6 * nk + 8;
  if (in->rb % 32 || in->rf % 4 || in->rc % nk || in->rc % 4) return 10;
  if (in->rb > in->slot_cells || nrb > in->slot_cells - in->rb) return 10;
  if (in->rf > in->slot_cells || nrf > in->slot_cells - in->rf) return 10;
  if (in->rc > tail_cells || nrc > tail_cells - in->rc) return 10;
  auto apart = [](uint64_t a, uint64_t na, uint64_t b, uint64_t nb) { return a + na <= b || b + nb <= a; };
  if (!apart(in->rb, nrb, in->rf, nrf)) return 10;
  if (one && (!apart(in->rc, nrc, in->rb, nrb) || !apart(in->rc, nrc, in->rf, nrf))) return 10;
  return 0;
}

static int mft_run(const zkml_e1ft_mft_in* in, const zkml_e1ft_tx* txp, cudaStream_t s, zkml_e1ft_mft_stats* st) {
  const uint32_t T = in->T, depth = in->depth;
  if (T < 1 || T > RAG_N || depth < 1 || depth > MFT_MAXV) return 1;
  uint32_t k = 1;
  while ((1u << k) < T) k++;
  const uint32_t NV = k + depth;
  if (k > MFT_KMAX || NV > MFT_MAXV) return 1;
  if (!in->leaves || !in->slot) return 2;
  st->k = k;
  const bool one = !in->tail || in->tail == in->slot;
  const uint64_t* tail = one ? in->slot : in->tail;
  const uint64_t tail_cells = one ? in->slot_cells : in->tail_cells;
  if (const int g = mft_geom(in, k, depth, tail_cells, one)) return g;
  const uint64_t nk = 1ull << k, nall = 1ull << NV, nreal = (uint64_t)T << depth;
  const uint64_t nlv = nall - nk;
  const uint64_t wcap = NV >= 2 ? 1ull << (NV - 2) : 1;
  const uint64_t eqcap = 1ull << ((NV - 1) / 2);
  st->need_B = sizeof(Node) * nlv + sizeof(Q4) * (wcap + (wcap > 1 ? wcap / 2 : 1)) + 2 * sizeof(ext3) * eqcap +
               3 * sizeof(ext3) * MFT_NB_MAX + sizeof(MftScal) + sizeof(ext3) * MFT_MAXV + 8 * 24 + 48ull * T +
               2 * 3 * sizeof(ext3) * nk + 64;
  {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 5;
    if (st->need_B + (64ull << 20) > fr) return 7;
  }
  MftTx tx{txp};
  cudaEvent_t ev[4];
  for (auto& e : ev) CKE(cudaEventCreate(&e));
  struct EvGuard {
    cudaEvent_t* e;
    ~EvGuard() {
      for (int i = 0; i < 4; i++) cudaEventDestroy(e[i]);
    }
  } evg{ev};
  MftBufs mb(s, st);
  uint32_t* bad = mb.get<uint32_t>(1);
  k_mft_canon<<<mft_blocks(6 * nreal), MFT_TPB, 0, s>>>(in->leaves, 6 * nreal, bad);
  CKE(cudaGetLastError());
  k_mft_canon<<<mft_blocks(in->slot_cells), MFT_TPB, 0, s>>>(in->slot, in->slot_cells, bad);
  CKE(cudaGetLastError());
  if (!one) {
    k_mft_canon<<<mft_blocks(tail_cells), MFT_TPB, 0, s>>>(tail, tail_cells, bad);
    CKE(cudaGetLastError());
  }
  uint32_t hbad = 0;
  mft_d2h(&hbad, bad, sizeof(hbad), s);
  if (hbad) return 9;
  Node* lv = mb.get<Node>(nlv);
  auto lvl = [&](uint32_t n) { return lv + ((1ull << n) - nk); };
  Q4* W[2] = {mb.get<Q4>(wcap), mb.get<Q4>(wcap > 1 ? wcap / 2 : 1)};
  ext3* part = mb.get<ext3>(3 * MFT_NB_MAX);
  ext3* eqA = mb.get<ext3>(eqcap);
  ext3* eqB = mb.get<ext3>(eqcap);
  ext3* dz = mb.get<ext3>(MFT_MAXV);
  MftWork wk{in->slot, mb.get<MftScal>(1), mb.get<uint64_t>(3 * 8), {mb.get<ext3>(3 * nk), mb.get<ext3>(3 * nk)}};
  uint64_t* bro = mb.get<uint64_t>(6 * (size_t)T);
  st->dev_B = mb.bytes;
  {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) st->used_B = tot - fr;
  }
  const uint64_t* slot = in->slot;
  const uint64_t* cd = tail + in->rc;
  const uint64_t rf = in->rf, rb = in->rb;

  CKE(cudaEventRecord(ev[0], s));
  k_mft_merge_leaf<<<mft_blocks(nall / 2), MFT_TPB, 0, s>>>(in->leaves, lvl(NV - 1), nall / 2, nreal);
  CKE(cudaGetLastError());
  for (int n = (int)NV - 2; n >= (int)k; n--) {
    k_mft_merge<<<mft_blocks(1ull << n), MFT_TPB, 0, s>>>(lvl(n + 1), lvl(n), 1ull << n);
    CKE(cudaGetLastError());
  }
  k_mft_blind<<<mft_blocks(T), MFT_TPB, 0, s>>>(lvl(k), cd, bro, T, k);
  CKE(cudaGetLastError());
  CKE(cudaEventRecord(ev[1], s));
  std::vector<uint64_t> hb(6 * (size_t)T);
  mft_d2h(hb.data(), bro, 8 * hb.size(), s);
  std::vector<ext3> broots(2 * (size_t)T);
  for (size_t i = 0; i < broots.size(); i++) broots[i] = mft_e(hb.data() + 3 * i);
  for (uint32_t u = 0; u < T; u++)
    if (mft_is(broots[2 * u + 1], 0)) return 8;
  tx.absorb(TG_M_ROOTS, broots.data(), broots.size());
  std::vector<ext3> zeta(k);
  for (auto& x : zeta) x = tx.challenge(TG_M_ZETA);
  const ext3 zero = e3_zero(), one3 = e3_one();
  const uint64_t home = in->rc + 6 * nk;
  const ext3 lamA = mft_nonzero(tx.challenge(TG_M_LAM));
  const uint64_t* ua[3] = {slot + rf, slot + rf + 4, tail + home};
  MftBegin ba{};
  for (int q = 0; q < 4; q++) ba.cell[q] = rf;
  ba.rb0 = rb;
  const std::vector<ext3> rhoA = mft_level(0, k, T, lvl(k), cd, ua, ba, zeta, lamA, wk, tx, s);
  const ext3 lamB = mft_nonzero(tx.challenge(TG_M_LAM));
  const ext3 kA = mft_kappa(rhoA[k - 1]);
  const uint64_t* ub[3] = {slot + rf + 16, slot + rf + 20, tail + home + 4};
  MftBegin bb{};
  bb.cell[0] = rf;
  bb.cell[1] = rf + 4;
  bb.cell[2] = bb.cell[3] = rf;
  bb.w[0] = kA;
  bb.w[1] = e3_mul(lamB, kA);
  bb.rb0 = rb + 32ull * k;
  const std::vector<ext3> rhoB = mft_level(1, k, T, lvl(k), cd, ub, bb, rhoA, lamB, wk, tx, s);
  mb.scrub(wk.tab[0]);
  mb.scrub(wk.tab[1]);
  CKE(cudaEventRecord(ev[2], s));

  const uint64_t rbd = rb + 64ull * k;
  const ext3 kB = mft_kappa(rhoB[k - 1]);
  uint64_t cell[4] = {rf + 16, rf + 16, rf + 20, rf + 20};
  ext3 wp[2] = {kB, zero}, wq[2] = {kB, zero};
  std::vector<ext3> z = rhoB;
  uint64_t gr = 0, o[3 * 5];
  uint32_t rounds = 2 * k;
  for (uint32_t j = 0; j < depth; j++) {
    const uint32_t n = k + j;
    const ext3 lam = mft_nonzero(tx.challenge(TG_M_LAM));
    MftBegin b{};
    for (int q = 0; q < 4; q++) b.cell[q] = cell[q];
    b.w[0] = wp[0];
    b.w[1] = wp[1];
    b.w[2] = e3_mul(lam, wq[0]);
    b.w[3] = e3_mul(lam, wq[1]);
    b.rb0 = rbd + 32 * gr;
    b.n = n;
    k_mft_begin<<<1, 1, 0, s>>>(slot, wk.sc, wk.dout, b);
    CKE(cudaGetLastError());
    mft_d2h(o, wk.dout, 24, s);
    const ext3 mu = mft_e(o);
    tx.absorb(TG_MU_T, &mu, 1);
    const ext3 eps = mft_nonzero(tx.challenge(TG_EPS));
    CKE(cudaMemcpyAsync(dz, z.data(), sizeof(ext3) * n, cudaMemcpyHostToDevice, s));
    const uint64_t gcell = rf + 16ull * (2 + j);
    const bool leaf = n + 1 == NV;
    const Q4* cur = leaf ? (const Q4*)in->leaves : (const Q4*)lvl(n + 1);
    uint64_t nq = leaf ? nreal / 2 : ~0ull;
    ext3 cpre = one3, rprev = zero;
    uint64_t inv_pow = MFT_INV2;
    std::vector<ext3> point;
    for (uint32_t i = 0; i < n; i++) {
      const bool last = i + 1 == n;
      const uint64_t npairs = 1ull << (n - 1 - i);
      if (!last) {
        const int rem = (int)(n - 1 - i), a = rem / 2;
        k_eq2<<<mft_blocks((1ull << a) + (1ull << (rem - a))), MFT_TPB, 0, s>>>(dz + i + 1, a, rem - a, eqA, eqB);
        CKE(cudaGetLastError());
        const uint64_t nb = std::min<uint64_t>((npairs + MFT_TPB - 1) / MFT_TPB, MFT_NB_MAX);
        k_mft_round<<<(uint32_t)nb, MFT_TPB, 0, s>>>(cur, eqA, eqB, part, npairs, a, lam, nq);
        CKE(cudaGetLastError());
        k_mft_sum<<<1, MFT_TPB, 0, s>>>(part, wk.sc, nb);
      } else {
        k_mft_last<<<1, 1, 0, s>>>(cur, slot, wk.sc, gcell, lam, nq);
      }
      CKE(cudaGetLastError());
      MftComb c{};
      c.eps = eps;
      c.cpre = cpre;
      c.zi = z[i];
      c.rprev = rprev;
      c.has_prev = i > 0;
      c.cprev = i > 0 ? rbd + 32 * (gr + i - 1) : 0;
      c.ccur = rbd + 32 * (gr + i);
      c.dcur = last ? 5 : 3;
      c.nx = last ? 5 : 3;
      c.i = i;
      c.inv_pow = inv_pow;
      c.scale = 1ull << (n - 1 - i);
      k_mft_combine<<<1, 1, 0, s>>>(wk.sc, slot, wk.dout, c);
      CKE(cudaGetLastError());
      mft_d2h(o, wk.dout, 24 * c.nx, s);
      ext3 h[5];
      for (uint32_t x = 0; x < c.nx; x++) h[x] = mft_e(o + 3 * x);
      tx.absorb(TG_ROUND, h, c.nx);
      const ext3 r = tx.challenge(TG_CH);
      cpre = e3_mul(cpre, mft_eq1(z[i], r));
      rprev = r;
      inv_pow = gl_mul(inv_pow, MFT_INV2);
      point.push_back(r);
      if (!last) {
        Q4* dst = W[i & 1];
        k_mft_fold<<<mft_blocks(npairs), MFT_TPB, 0, s>>>(cur, dst, npairs, r, nq);
        CKE(cudaGetLastError());
        cur = dst;
        nq = ~0ull;
      }
    }
    const ext3 kr = mft_nonzero(mft_kappa(rprev));
    k_mft_children<<<1, 1, 0, s>>>(cur, slot, wk.dout, gcell, rprev, nq);
    CKE(cudaGetLastError());
    mft_d2h(o, wk.dout, 24 * 4, s);
    const ext3 ch[4] = {mft_e(o), mft_e(o + 3), mft_e(o + 6), mft_e(o + 9)};
    tx.absorb(TG_M_CHILDREN, ch, 4);
    const ext3 xi = tx.challenge(TG_M_XI);
    if (mft_is(xi, 0) || mft_is(xi, 1)) throw Fail{12};
    wp[0] = wq[0] = e3_mul(kr, e3_sub(one3, xi));
    wp[1] = wq[1] = e3_mul(kr, xi);
    cell[0] = gcell;
    cell[1] = gcell + 4;
    cell[2] = gcell + 8;
    cell[3] = gcell + 12;
    std::vector<ext3> zn;
    zn.reserve(n + 1);
    zn.push_back(xi);
    zn.insert(zn.end(), point.begin(), point.end());
    z.swap(zn);
    gr += n;
    rounds += n;
  }
  ft_pin_wipe(o, sizeof(o));
  CKE(cudaEventRecord(ev[3], s));
  CKE(cudaEventSynchronize(ev[3]));
  CKE(cudaEventElapsedTime(&st->ms_levels, ev[0], ev[1]));
  CKE(cudaEventElapsedTime(&st->ms_ragged, ev[1], ev[2]));
  CKE(cudaEventElapsedTime(&st->ms_deep, ev[2], ev[3]));
  CKE(cudaEventElapsedTime(&st->ms_total, ev[0], ev[3]));
  st->rounds = rounds;
  st->absorbs = tx.absorbs;
  st->squeezes = tx.squeezes;
  return 0;
}

}  // namespace e1ft

// rc 0 ok; 1 T, depth or k + depth off range; 2 null pointer; 3 device
// allocation; 4 transcript callback refused or a challenge word >= p; 5 CUDA
// error; 6 other; 7 the work does not fit in free device memory; 8 a blinded
// root with a zero denominator; 9 an input word >= p; 10 slot geometry
// (alignment, bounds, overlap); 11 a block not scrubbed (held, not freed);
// 12 a challenge the verifier refuses (eps, lam or kappa 0, xi in {0, 1}).
extern "C" int32_t zkml_e1ft_prove_masked(const zkml_e1ft_mft_in* in, const zkml_e1ft_tx* tx, void* stream,
                                          zkml_e1ft_mft_stats* st) {
  if (!in || !tx || !tx->absorb || !tx->challenge || !st) return 2;
  memset(st, 0, sizeof(*st));
  cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
  int rc = 6;
  try {
    rc = e1ft::mft_run(in, tx, s, st);
  } catch (const e1ft::Fail& f) {
    (void)cudaGetLastError();
    rc = f.rc;
  } catch (...) {
    (void)cudaGetLastError();
    rc = 6;
  }
  if (rc == 0 && st->scrubbed != 1) rc = 11;
  return rc;
}

#ifdef E1FT_MFT_KAT
// KAT harness: the inputs of the Rust reference (ft_stack.rs masked_tests), the
// BLAKE3 chain of fs.rs (minor 2, label ftm-kat-v1), 1 log line per event.
// Usage: mft_kat T depth out.txt [reps]. Prints the per-run times and memory.
#include <algorithm>
#include <chrono>
namespace mftkat {
using namespace e1ft;
static const uint64_t KAT_WSEED = 0x46544D4B41543031ull, KAT_MSEED = KAT_WSEED ^ 0x5A5A5A5A5A5A5A5Aull;
static const uint64_t R_F = 458752, R_C = 491520, SLOT_CELLS = 1ull << 19;

struct Log {
  Transcript tr;
  std::string text;
};

static const char* tag_name(uint32_t t) {
  switch (t) {
    case TG_ROUND: return "sc/round";
    case TG_CH: return "sc/ch";
    case TG_M_ROOTS: return "ftm/roots";
    case TG_M_ZETA: return "ftm/zeta";
    case TG_M_LAM: return "ftm/lam";
    case TG_M_CHILDREN: return "ftm/children";
    case TG_M_XI: return "ftm/xi";
    case TG_MU_T: return "msc/mu_t";
    case TG_EPS: return "msc/eps";
    default: return nullptr;
  }
}

static std::string hexb(const Bytes& b) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (uint8_t x : b) {
    s += d[x >> 4];
    s += d[x & 15];
  }
  return s;
}

static int32_t cb_absorb(void* ctx, uint32_t tag, const uint64_t* w, uint64_t nw) {
  Log* L = (Log*)ctx;
  const char* nm = tag_name(tag);
  if (!nm) return 1;
  Bytes pl;
  for (uint64_t i = 0; i < nw; i++) put_u(pl, w[i], 8);
  L->tr.absorb(nm, pl);
  L->text += std::string("A ") + nm + " " + hexb(pl) + "\n";
  return 0;
}

static int32_t cb_challenge(void* ctx, uint32_t tag, uint64_t* out3) {
  Log* L = (Log*)ctx;
  const char* nm = tag_name(tag);
  if (!nm) return 1;
  const ext3 c = L->tr.challenge(nm);
  out3[0] = c.c0;
  out3[1] = c.c1;
  out3[2] = c.c2;
  Bytes b;
  for (int i = 0; i < 3; i++) put_u(b, out3[i], 8);
  L->text += std::string("S ") + nm + " " + hexb(b) + "\n";
  return 0;
}

static void kat_init(Transcript& t) {
  const char* lab = "ftm-kat-v1";
  Bytes m{'F', 'A', 'S', 'R', 'Z', 'K', 'M', 'L'};
  put_u(m, 1, 4);
  put_u(m, 2, 4);
  put_u(m, strlen(lab), 8);
  m.insert(m.end(), lab, lab + strlen(lab));
  m.push_back(0);
  put_u(m, EXT3_FIELD_ID, 4);
  for (int i = 0; i < 32; i++) m.push_back(0);
  dk(CTX_INIT, m, t.s);
  t.idx = 0;
}

static void put3(uint64_t* w, ext3 v) {
  w[0] = gl_canon(v.c0);
  w[1] = gl_canon(v.c1);
  w[2] = gl_canon(v.c2);
}

// Leaves (tree-major) and slot cells in the order of Sim::new and Sim::fill_slot.
static void gen(uint32_t T, uint32_t depth, uint32_t k, std::vector<uint64_t>& leaves, std::vector<uint64_t>& slot) {
  SplitMix w{KAT_WSEED};
  const ext3 gamma = w.ext();
  const uint64_t nl = 1ull << depth;
  leaves.assign(6 * (size_t)T * nl, 0);
  for (uint64_t t = 0; t < T; t++)
    for (uint64_t x = 0; x < nl; x++) {
      const uint64_t i = x + nl * t;
      ext3 p, q;
      if (t % 3 == 1) {
        p = e3_from_base(w.next() % 1000);
        q = e3_sub(gamma, e3_from_base(i));
      } else {
        p = e3_one();
        q = e3_sub(gamma, e3_from_base(w.next() % (1ull << 20)));
      }
      put3(leaves.data() + 6 * i, p);
      put3(leaves.data() + 6 * i + 3, q);
    }
  slot.assign(SLOT_CELLS, 0);
  SplitMix m{KAT_MSEED};
  std::vector<uint32_t> degs;
  for (int v = 0; v < 2; v++)
    for (uint32_t i = 0; i < k; i++) degs.push_back(i + 1 == k ? 5 : 3);
  for (uint32_t j = 0; j < depth; j++)
    for (uint32_t i = 0; i < k + j; i++) degs.push_back(i + 1 == k + j ? 5 : 3);
  for (size_t g = 0; g < degs.size(); g++) {
    const uint32_t d = degs[g], st = d <= 3 ? 4 : 8;
    for (uint32_t e = 0; e <= d; e++)
      for (uint32_t t = 0; t < 3; t++) slot[32 * g + e + st * t] = m.next() % GL_P;
  }
  for (uint64_t v = 0; v < 2 + depth; v++)
    for (uint64_t h = 0; h < (v < 2 ? 2u : 4u); h++)
      for (uint64_t t = 0; t < 3; t++) slot[R_F + 16 * v + 4 * h + t] = m.next() % GL_P;
  for (uint64_t u = 0; u < T; u++)
    for (uint64_t ww = 0; ww < 2; ww++)
      for (uint64_t t = 0; t < 3; t++) slot[R_C + u + (1ull << k) * (ww + 2 * t)] = m.next() % GL_P;
  for (uint64_t v = 0; v < 2; v++)
    for (uint64_t t = 0; t < 3; t++) slot[R_C + 6 * (1ull << k) + 4 * v + t] = m.next() % GL_P;
}

static int main_kat(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s T depth out.txt [reps]\n", argv[0]);
    return 2;
  }
  const uint32_t T = (uint32_t)atoi(argv[1]), depth = (uint32_t)atoi(argv[2]);
  const int reps = argc > 4 ? atoi(argv[4]) : 1;
  uint32_t k = 1;
  while ((1u << k) < T) k++;
  std::vector<uint64_t> hl, hs;
  gen(T, depth, k, hl, hs);
  uint64_t *dl = nullptr, *ds = nullptr;
  if (cudaMalloc(&dl, 8 * hl.size()) || cudaMalloc(&ds, 8 * hs.size())) return 3;
  cudaMemcpy(dl, hl.data(), 8 * hl.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ds, hs.data(), 8 * hs.size(), cudaMemcpyHostToDevice);
  zkml_e1ft_mft_in in{T, depth, dl, ds, SLOT_CELLS, nullptr, 0, 0, R_F, R_C};
  std::string first;
  std::vector<double> wall, dev;
  int rc = 0;
  uint64_t used_max = 0;
  for (int r = 0; r < reps; r++) {
    Log L;
    kat_init(L.tr);
    zkml_e1ft_tx tx{&L, cb_absorb, cb_challenge};
    zkml_e1ft_mft_stats st;
    const auto t0 = std::chrono::steady_clock::now();
    rc = zkml_e1ft_prove_masked(&in, &tx, nullptr, &st);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc) {
      fprintf(stderr, "MFT_KAT_FAIL rc %d (scrubbed %d, held %llu B)\n", rc, st.scrubbed,
              (unsigned long long)st.held_B);
      break;
    }
    Bytes dg(L.tr.s, L.tr.s + 32);
    L.text += "D " + hexb(dg) + "\n";
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    wall.push_back(ms);
    dev.push_back(st.ms_total);
    used_max = std::max<uint64_t>(used_max, st.used_B);
    printf("run %d: wall %.3f ms, device %.3f ms (levels %.3f, ragged %.3f, deep %.3f), k %u, rounds %u, "
           "absorbs %u, squeezes %u, dev %.1f MiB, need %.1f MiB, in use %.1f MiB, scrubbed %d, held %llu B\n",
           r, ms, st.ms_total, st.ms_levels, st.ms_ragged, st.ms_deep, st.k, st.rounds, st.absorbs, st.squeezes,
           st.dev_B / 1048576.0, st.need_B / 1048576.0, st.used_B / 1048576.0, st.scrubbed,
           (unsigned long long)st.held_B);
    if (r == 0) {
      first = L.text;
      FILE* f = fopen(argv[3], "w");
      if (!f) return 4;
      fwrite(first.data(), 1, first.size(), f);
      fclose(f);
    } else if (L.text != first) {
      fprintf(stderr, "MFT_KAT_FAIL run %d transcript differs from run 0\n", r);
      rc = 7;
      break;
    }
  }
  const double in_mib = 8.0 * (hl.size() + hs.size()) / 1048576.0;
  if (!rc && wall.size() > 1) {
    std::vector<double> warm(wall.begin() + 1, wall.end()), wd(dev.begin() + 1, dev.end());
    std::sort(warm.begin(), warm.end());
    std::sort(wd.begin(), wd.end());
    printf("MFT_KAT_OK T %u depth %u NV %u leaves %llu: cold %.3f ms, warm median %.3f ms (device %.3f ms) over %zu "
           "runs, input %.1f MiB, peak in use %.1f MiB\n",
           T, depth, k + depth, (unsigned long long)T << depth, wall[0], warm[warm.size() / 2], wd[wd.size() / 2],
           warm.size(), in_mib, used_max / 1048576.0);
  } else if (!rc) {
    printf("MFT_KAT_OK T %u depth %u NV %u leaves %llu: 1 run %.3f ms (device %.3f ms), input %.1f MiB, peak in use "
           "%.1f MiB\n",
           T, depth, k + depth, (unsigned long long)T << depth, wall[0], dev[0], in_mib, used_max / 1048576.0);
  }
  cudaMemset(dl, 0, 8 * hl.size());
  cudaMemset(ds, 0, 8 * hs.size());
  cudaFree(dl);
  cudaFree(ds);
  return rc;
}
}  // namespace mftkat

int main(int argc, char** argv) { return mftkat::main_kat(argc, argv); }
#endif  // E1FT_MFT_KAT
