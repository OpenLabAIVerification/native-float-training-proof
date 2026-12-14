// C2' engine: device NTT plan, commit (fused and unfused), opening of base
// leaves, stored tree levels. Shared by the harness and the FFI library.
#ifndef C2P_ENGINE_CUH
#define C2P_ENGINE_CUH

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "c2p_ntt16.cuh"
#include "c2p_leaf.cuh"
#include "c2p_fused.cuh"
#include "c2p_seed.cuh"

using namespace c2p;

// The harness exits on a CUDA fault; the library throws (C2P_CK_FAIL).
#ifndef C2P_CK_FAIL
#define C2P_CK_FAIL(msg) exit(2)
#endif
#define CK(x)                                                                     \
  do {                                                                            \
    cudaError_t e_ = (x);                                                         \
    if (e_ != cudaSuccess) {                                                      \
      fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      C2P_CK_FAIL("cuda");                                                                    \
    }                                                                             \
  } while (0)

static int g_ok = 0, g_bad = 0;

// Scrub audit (gate only): each scrubbed buffer is read back as all zero.
inline int g_scrub_audit = 0;
inline unsigned long long g_scrub_checked = 0, g_scrub_bad = 0;
// cudaMemset failures at a scrub (the call that ends in guard() then refuses).
inline unsigned long long g_scrub_fail = 0;
inline int g_scrub_fail_err = 0, g_scrub_inject = 0;

__global__ void k_any_nonzero(const uint64_t* p, size_t nw, unsigned* flag) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nw; i += (size_t)gridDim.x * blockDim.x)
    if (p[i]) {
      atomicOr(flag, 1u);
      return;
    }
}

inline void scrub_audit(const void* p, size_t n) {
  static unsigned* flag = nullptr;
  if (!flag && cudaMalloc(&flag, sizeof(unsigned)) != cudaSuccess) {
    (void)cudaGetLastError();
    flag = nullptr;
    g_scrub_bad++;
    return;
  }
  unsigned h = 1;
  const size_t nw = n / 8;
  const unsigned nb = (unsigned)std::min<size_t>(4096, std::max<size_t>(1, (nw + 255) / 256));
  if (cudaMemset(flag, 0, sizeof(unsigned)) == cudaSuccess) {
    k_any_nonzero<<<nb, 256>>>(static_cast<const uint64_t*>(p), nw, flag);
    if (cudaMemcpy(&h, flag, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) h = 1;
  }
  (void)cudaGetLastError();
  g_scrub_checked++;
  if (h) g_scrub_bad++;
}

// R-SC3: zero a device buffer of secret-derived words, then free it. No
// throw (destructors, unwind paths): a failed cudaMemset is counted and the
// guard of the API call refuses it by name.
inline bool scrub_only(void* p, size_t n) {
  if (!p) return true;
  cudaError_t e = cudaMemsetAsync(p, 0, n, cudaStreamLegacy);
#ifdef C2P_TEST_SEED
  if (g_scrub_inject) e = cudaErrorUnknown;
#endif
  if (e != cudaSuccess) {
    g_scrub_fail++;
    g_scrub_fail_err = (int)e;
    (void)cudaGetLastError();
  }
#ifdef C2P_TEST_SEED
  if (g_scrub_audit) scrub_audit(p, n);
#endif
  return e == cudaSuccess;
}
inline void scrub_free(void* p, size_t n) {
  if (!p) return;
  const bool ok = scrub_only(p, n);
#ifdef ZKML_DEVPOOL_H
  if (ok) {
    (void)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, cudaStreamLegacy);
    return;
  }
#else
  (void)ok;
#endif
  cudaFree(p);
}

// Set by the driver: frees the DBuf cache (R-10 headroom before a failed alloc is final).
inline void (*g_on_oom)() = nullptr;

// Owned device bytes, scrubbed at free, also when a throw unwinds.
struct DevBuf {
  void* p = nullptr;
  size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(size_t bytes) : n(bytes) {
    if (!bytes) return;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess && g_on_oom) {  // drop the DBuf cache, retry once
      (void)cudaGetLastError();
      g_on_oom();
      p = nullptr;
      e = cudaMalloc(&p, bytes);
    }
    CK(e);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { scrub_free(p, n); }
  template <class T>
  T* as() const { return static_cast<T*>(p); }
  void* release() {
    void* q = p;
    p = nullptr;
    n = 0;
    return q;
  }
};

// ------------------------------------------------------------ GPU drivers
static int g_logt = 0, g_minlogc = 3, g_big = 0, g_bigc = 0, g_fused = 0, g_thr = 512, g_allcoset = 0, g_cpl = 1,
           g_noprune = 0, g_nofold = 0, g_ocpl = 0, g_last_ocpl = 0, g_orows = 8, g_last_orows = 0;
static size_t g_obuf_cap = (size_t)2 << 30;  // chunked re-encode buffer, bytes

static int default_logt() {
  int dev = 0, optin = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  return optin >= (1 << 17) + (1 << 13) + 15 * 64 * 8 ? 14 : 13;  // 2^14 tile + pad + step-1 table
}

template <typename T>
static T* up(const std::vector<T>& h) {
  T* d;
  CK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
  if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

static const uint32_t* keys_dev() {
  static uint32_t* d = nullptr;
  if (!d) {
    uint32_t k[16];
    context_key(LEAF_CTX, k);
    context_key(NODE_CTX, k + 8);
    CK(cudaMalloc(&d, 64));
    CK(cudaMemcpy(d, k, 64, cudaMemcpyHostToDevice));
  }
  return d;
}

// Device NTT for 1 shape: tables and plan.
struct DevNtt {
  NttArgs a;
  std::vector<Pass> plan;
  int rows;
  size_t N;
  int E;
  std::vector<uint64_t*> owned;
};

static DevNtt ntt_setup(int rows, int logn, int loge, const std::vector<uint64_t>& shifts, int maxlast = 64) {
  DevNtt d;
  NttTables tb = make_tables(logn, shifts);
  uint64_t *twa = up(tb.twa), *twb = up(tb.twb);
  uint64_t *sha = shifts.empty() ? nullptr : up(tb.sha), *shb = shifts.empty() ? nullptr : up(tb.shb);
  d.owned = {twa, twb};
  if (sha) { d.owned.push_back(sha); d.owned.push_back(shb); }
  d.E = 1 << loge;
  d.N = (size_t)1 << logn;
  d.a = NttArgs{nullptr, nullptr, logn, loge, twa, twb, sha, shb, tb.shbs, 0, d.E, (size_t)d.E * d.N};
  d.plan = plan_passes(logn, g_logt ? g_logt : default_logt(), g_minlogc, maxlast);
  d.rows = rows;
  if (!shifts.empty() && !g_nofold && d.plan.size() > 1 && d.plan[0].lo > 0) {  // coset fold of pass 0
    uint64_t* sht = up(fold_table(shifts, d.plan[0].lo, d.plan[0].lp));
    d.owned.push_back(sht);
    d.a.sht = sht;
  }
  if (d.plan.back().lp <= 9) {  // fused last pass: w_P^j table
    uint64_t* twp = up(last_table(d.plan.back().lp));
    d.owned.push_back(twp);
    d.a.twp = twp;
  }
  return d;
}

template <bool PAD, bool LIST, bool FOLD>
static void launch_pass_t(const NttArgs& a, const Pass& ps, int first, dim3 grid, int thr, size_t smem) {
  CK(cudaFuncSetAttribute(k_ntt16_pass<PAD, LIST, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  k_ntt16_pass<PAD, LIST, FOLD><<<grid, thr, smem>>>(a, ps, first);
}

template <bool LIST, bool FOLD>
static void launch_pass_p(const NttArgs& a, const Pass& ps, int first, dim3 grid, int thr) {
  const bool pad = pass_pad(ps);
  const size_t smem = pass_smem(ps, pad);
  if (pad) launch_pass_t<true, LIST, FOLD>(a, ps, first, grid, thr, smem);
  else launch_pass_t<false, LIST, FOLD>(a, ps, first, grid, thr, smem);
}

// The fold runs on the first pass when it is the top pass of a multi-pass
// plan (lo > 0, so step 0 has a general twiddle) and the shapes are cosets.
static void launch_pass(const NttArgs& a, const Pass& ps, int first, dim3 grid, int thr) {
  const bool fold = first && a.sht && ps.lo > 0 && ps.lo + ps.lp == a.logn && ps.nsteps > 0;
  if (a.tlist) {
    if (fold) launch_pass_p<true, true>(a, ps, first, grid, thr);
    else launch_pass_p<true, false>(a, ps, first, grid, thr);
  } else {
    if (fold) launch_pass_p<false, true>(a, ps, first, grid, thr);
    else launch_pass_p<false, false>(a, ps, first, grid, thr);
  }
  CK(cudaGetLastError());
}

// Passes [0, np) for nr rows: in = [nr][N] coefficients; io holds blocks
// b0 .. b0 + nb - 1 at rstride words per row. ev: np + 1 events (optional).
// tl: the last pass runs only the ntl listed tiles (an opening re-encode).
static void ntt_run(const DevNtt& d, const uint64_t* in, uint64_t* io, int nr, cudaEvent_t* ev = nullptr,
                    int b0 = 0, int nb = -1, size_t rstride = 0, int np = -1, const uint32_t* tl = nullptr,
                    unsigned ntl = 0) {
  NttArgs a = d.a;
  a.in = in;
  a.io = io;
  a.b0 = b0;
  a.nb = nb < 0 ? d.E : nb;
  a.rstride = rstride ? rstride : (size_t)a.nb * d.N;
  const size_t npass = np < 0 ? d.plan.size() : (size_t)np;
  if (ev) CK(cudaEventRecord(ev[0]));
  for (size_t pi = 0; pi < npass; pi++) {
    const Pass& ps = d.plan[pi];
    const int T = 1 << (ps.lp + ps.logc);
    const size_t tiles = d.N >> (ps.lp + ps.logc);
    int thr = T / 16;
    if (thr > g_thr) thr = g_thr;  // < 512 lets 2 or more blocks share an SM
    if (thr < 32) thr = 32;
    dim3 grid((unsigned)(pi == 0 ? tiles : tiles * a.nb), (unsigned)nr);
    NttArgs ap = a;
    if (tl && pi + 1 == npass) { ap.tlist = tl; grid.x = ntl; }
    launch_pass(ap, ps, pi == 0 ? 1 : 0, grid, thr);
    if (ev) CK(cudaEventRecord(ev[pi + 1]));
  }
}

static void ntt_free(DevNtt& d) {
  for (auto p : d.owned) cudaFree(p);
  d.owned.clear();
}

// Public deterministic NTT twiddle/shift table cache (0 secret bytes; refcounted so
// mid-call drain, OOM, trim callback, or eviction never frees an in-flight DevNtt).
inline std::atomic<size_t> g_ntt_live_entries{0};

struct DevNttDeleter {
  void operator()(DevNtt* p) const noexcept {
    if (p) {
      ntt_free(*p);
      delete p;
      g_ntt_live_entries.fetch_sub(1, std::memory_order_relaxed);
    }
  }
};

struct NttCacheKey {
  int logn, loge, maxlast, logt, minlogc, nofold;
  std::vector<uint64_t> shifts;
  bool operator<(const NttCacheKey& o) const {
    if (logn != o.logn) return logn < o.logn;
    if (loge != o.loge) return loge < o.loge;
    if (maxlast != o.maxlast) return maxlast < o.maxlast;
    if (logt != o.logt) return logt < o.logt;
    if (minlogc != o.minlogc) return minlogc < o.minlogc;
    if (nofold != o.nofold) return nofold < o.nofold;
    return shifts < o.shifts;
  }
};
struct NttCacheEntry {
  std::shared_ptr<DevNtt> d;
  size_t bytes;
};
inline std::mutex g_ntt_cache_mu;
inline std::map<NttCacheKey, NttCacheEntry> g_ntt_cache;
inline size_t g_ntt_cache_bytes = 0;
constexpr size_t kNttCacheMaxEntries = 16;

#if !defined(C2P_LIB) || defined(C2P_TEST_SEED)
// Test-only hook invoked right after ntt_borrow in commit_fused / open_fused.
inline void (*g_ntt_post_borrow_hook)() = nullptr;
#endif

inline size_t ntt_cache_bytes() {
  std::lock_guard<std::mutex> lk(g_ntt_cache_mu);
  return g_ntt_cache_bytes;
}

inline size_t ntt_live_entries() {
  return g_ntt_live_entries.load(std::memory_order_relaxed);
}

inline void ntt_cache_clear() {
  std::map<NttCacheKey, NttCacheEntry> drop;
  {
    std::lock_guard<std::mutex> lk(g_ntt_cache_mu);
    drop.swap(g_ntt_cache);
    g_ntt_cache_bytes = 0;
  }
  // `drop` releases only the cache's shared_ptr refs outside g_ntt_cache_mu;
  // idle tables free immediately while in-flight borrowers keep theirs alive.
}

static std::shared_ptr<DevNtt> ntt_borrow(int rows, int logn, int loge, const std::vector<uint64_t>& shifts,
                                          int maxlast = 64) {
  const int logt = g_logt ? g_logt : default_logt();
  NttCacheKey key{logn, loge, maxlast, logt, g_minlogc, g_nofold, shifts};
  {
    std::lock_guard<std::mutex> lk(g_ntt_cache_mu);
    auto it = g_ntt_cache.find(key);
    if (it != g_ntt_cache.end()) return it->second.d;
  }
  DevNtt* raw = new DevNtt(ntt_setup(rows, logn, loge, shifts, maxlast));
  g_ntt_live_entries.fetch_add(1, std::memory_order_relaxed);
  std::shared_ptr<DevNtt> built(raw, DevNttDeleter{});
  // Estimate device bytes held by twiddle/shift tables for zero-state accounting.
  const size_t est = ((size_t)1 << std::max(0, logn - 4)) * 16 + 4096;
  std::shared_ptr<DevNtt> evicted;
  std::shared_ptr<DevNtt> out;
  {
    std::lock_guard<std::mutex> lk(g_ntt_cache_mu);
    auto existing = g_ntt_cache.find(key);
    if (existing != g_ntt_cache.end()) {
      out = existing->second.d;
    } else {
      if (g_ntt_cache.size() >= kNttCacheMaxEntries) {
        auto old = g_ntt_cache.begin();
        evicted = std::move(old->second.d);
        g_ntt_cache_bytes -= std::min(g_ntt_cache_bytes, old->second.bytes);
        g_ntt_cache.erase(old);
      }
      auto res = g_ntt_cache.emplace(std::move(key), NttCacheEntry{built, est});
      if (res.second) g_ntt_cache_bytes += est;
      out = res.first->second.d;
    }
  }
  return out;
}

// rows x E N output from rows x N coefficients; shifts empty = plain NTT.
static std::vector<uint64_t> gpu_ntt(const std::vector<uint64_t>& in, int rows, int logn, int loge,
                                     const std::vector<uint64_t>& shifts) {
  const size_t N = (size_t)1 << logn;
  const int E = 1 << loge;
  uint64_t* din = up(in);
  uint64_t* io;
  CK(cudaMalloc(&io, (size_t)rows * E * N * 8));
  DevNtt d = ntt_setup(rows, logn, loge, shifts);
  ntt_run(d, din, io, rows);
  CK(cudaDeviceSynchronize());
  std::vector<uint64_t> out((size_t)rows * E * N);
  CK(cudaMemcpy(out.data(), io, out.size() * 8, cudaMemcpyDeviceToHost));
  ntt_free(d);
  cudaFree(din);
  cudaFree(io);
  return out;
}

// Stored tree levels lo .. d of 1 commitment (device); level l has 2^(d - l)
// nodes. The opening reads the levels at and above its tile size.
struct Tree {
  int d = 0, lo = 0;
  std::vector<uint32_t*> lev;
  void up_from(int lo_, uint32_t* base) {
    lo = lo_;
    lev.assign(d + 1, nullptr);
    lev[lo] = base;
    for (int l = lo + 1; l <= d; l++) {
      const size_t n = (size_t)1 << (d - l);
      CK(cudaMalloc(&lev[l], n * 32));
      k_level<<<(unsigned)((n + 255) / 256), 256>>>(lev[l - 1], n, keys_dev(), lev[l]);
      CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
  }
  std::vector<uint32_t> level(int l) const {
    std::vector<uint32_t> h;
    if (l < lo || l > d || !lev[l]) return h;
    h.resize(((size_t)1 << (d - l)) * 8);
    CK(cudaMemcpy(h.data(), lev[l], h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
  }
  std::vector<uint32_t> root() const { return level(d); }
  void free_all() {
    for (auto p : lev) if (p) cudaFree(p);
    lev.clear();
  }
};

// 1 commitment: shape, ids, message rows on the device (kept for the
// opening's re-encode), stored tree; host copies for the KAT.
struct Commit {
  int log_n = 0, log_m = 0, m = 0, ell = 0, loge = 2;  // rate 2^-loge
  bool salted = true;
  size_t N = 0, Q = 0;
  uint32_t layer = 0, oracle = 0, domain = 0;
  uint64_t* rows = nullptr;      // [m][N] coefficients, row j = cells j, j + m, ...
  Tree tree;
  std::vector<uint64_t> cw;      // unfused: [m][Q] codeword
  std::vector<uint32_t> dig;     // [Q][8] leaf digests (public)
  std::map<size_t, std::vector<uint32_t>> words;  // unfused: leaf words of asked leaves
  void free_all() {
    scrub_free(rows, (size_t)m * N * 8);
    rows = nullptr;
    tree.free_all();
  }
};

static void commit_shape(Commit& c, int log_n, int log_m, uint32_t layer, uint32_t oracle, uint32_t domain,
                         int loge = 2, bool salted = true) {
  c.log_n = log_n; c.log_m = log_m; c.m = 1 << log_m; c.ell = log_n - log_m;
  c.loge = loge; c.salted = salted;
  c.N = (size_t)1 << c.ell; c.Q = c.N << loge;
  c.layer = layer; c.oracle = oracle; c.domain = domain;
  c.tree.d = c.ell + loge;
}

static void commit_cells(Commit& c, const std::vector<uint64_t>& cells) {
  std::vector<uint64_t> rows((size_t)c.m * c.N);
  for (int j = 0; j < c.m; j++)
    for (size_t i = 0; i < c.N; i++) rows[j * c.N + i] = cells[j + (size_t)c.m * i];
  c.rows = up(rows);
}

template <bool SALT>
static void launch_leaf_s(int M, const LeafArgs& la, unsigned grid, unsigned P) {
  switch (M) {
    case 4: k_leaf_subtree<4, SALT><<<grid, P>>>(la); break;
    case 6: k_leaf_subtree<6, SALT><<<grid, P>>>(la); break;
    case 8: k_leaf_subtree<8, SALT><<<grid, P>>>(la); break;
    case 16: k_leaf_subtree<16, SALT><<<grid, P>>>(la); break;
    case 48: k_leaf_subtree<48, SALT><<<grid, P>>>(la); break;
    case 64: k_leaf_subtree<64, SALT><<<grid, P>>>(la); break;
    default: fprintf(stderr, "M=%d not built\n", M); C2P_CK_FAIL("M");
  }
  CK(cudaGetLastError());
}
static void launch_leaf(int M, const LeafArgs& la, unsigned grid, unsigned P, bool salted = true) {
  if (salted) launch_leaf_s<true>(M, la, grid, P);
  else launch_leaf_s<false>(M, la, grid, P);
}

// Test kernel: the leaf words of 1 leaf (same leaf_word as the hash) for the
// LEAFBYTES KAT. Lives in the harness only (it writes 1 salt).
template <int M>
__global__ void k_leaf_words(LeafArgs a, size_t q, uint32_t* out) {
  if (threadIdx.x || blockIdx.x) return;
  uint32_t seed[8], salt[8];
  for (int i = 0; i < 8; i++) seed[i] = a.seed[i];
  leaf_salt(seed, a.layer, a.oracle, q, salt);
  uint64_t v = 0;
  for (int idx = 0; idx < 11 + 2 * M; idx++) out[idx] = leaf_word<M>(a, q, salt, idx, v);
}
static void launch_words(int M, const LeafArgs& la, size_t q, uint32_t* out) {
  switch (M) {
    case 8: k_leaf_words<8><<<1, 1>>>(la, q, out); break;
    case 16: k_leaf_words<16><<<1, 1>>>(la, q, out); break;
    case 48: k_leaf_words<48><<<1, 1>>>(la, q, out); break;
    case 64: k_leaf_words<64><<<1, 1>>>(la, q, out); break;
    default: C2P_CK_FAIL("M");
  }
  CK(cudaGetLastError());
}

// Unfused leaves + tree over a device codeword [M][Q]: digests to c.dig, the
// tree from the digests (all levels), and the subtree + k_tree_up root as a
// second path that must agree.
static void leaf_tree(Commit& c, const uint64_t* dcw, const uint32_t* seed, const std::vector<size_t>& askq,
                      bool host_dig = true) {
  const size_t Q = c.Q;
  const unsigned P = (unsigned)std::min<size_t>(512, Q);
  const size_t nsub = Q / P;
  uint32_t *sub, *dd;
  CK(cudaMalloc(&sub, nsub * 32));
  CK(cudaMalloc(&dd, Q * 32));
  LeafArgs la{dcw, Q, c.domain, c.layer, c.oracle, seed, keys_dev(), sub, dd};
  launch_leaf(c.m, la, (unsigned)nsub, P, c.salted);
  for (size_t q : askq) {
    uint32_t* w;
    CK(cudaMalloc(&w, (11 + 2 * c.m) * 4));
    launch_words(c.m, la, q, w);
    std::vector<uint32_t> hw(11 + 2 * c.m);
    CK(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost));
    c.words[q] = hw;
    cudaFree(w);
  }
  CK(cudaDeviceSynchronize());
  if (host_dig) {
    c.dig.resize(Q * 8);
    CK(cudaMemcpy(c.dig.data(), dd, Q * 32, cudaMemcpyDeviceToHost));
  }
  size_t n = nsub;
  uint32_t* cur = sub;
  while (n > 1) {
    const size_t pairs = n / 2;
    const unsigned P2 = (unsigned)std::min<size_t>(512, pairs);
    const size_t g = pairs / P2;
    uint32_t* nxt;
    CK(cudaMalloc(&nxt, g * 32));
    k_tree_up<<<(unsigned)g, P2>>>(cur, keys_dev(), nxt);
    CK(cudaGetLastError());
    cudaFree(cur);
    cur = nxt;
    n = g;
  }
  std::vector<uint32_t> r1(8);
  CK(cudaMemcpy(r1.data(), cur, 32, cudaMemcpyDeviceToHost));
  cudaFree(cur);
  c.tree.up_from(0, dd);
  if (c.tree.root() != r1) {
#ifdef C2P_LIB
    C2P_CK_FAIL("unfused subtree root != level root");
#else
    printf("CHECK FAIL unfused subtree root != level root\n");
    g_bad++;
#endif
  }
}

static void commit_unfused(Commit& c, const uint32_t* seed, const std::vector<size_t>& askq) {
  DevNtt d = ntt_setup(c.m, c.ell, c.loge, coset_shifts(c.ell, c.loge));
  uint64_t* io;
  CK(cudaMalloc(&io, (size_t)c.m * c.Q * 8));
  ntt_run(d, c.rows, io, c.m);
  CK(cudaDeviceSynchronize());
  c.cw.resize((size_t)c.m * c.Q);
  CK(cudaMemcpy(c.cw.data(), io, c.cw.size() * 8, cudaMemcpyDeviceToHost));
  leaf_tree(c, io, seed, askq);
  scrub_free(io, (size_t)c.m * c.Q * 8);
  ntt_free(d);
}

// Unfused commit that keeps the codeword [m][Q] on the device (tail oracles,
// m = 4 mask): no host copy. The caller frees *dcw.
static void commit_unfused_dev(Commit& c, const uint32_t* seed, uint64_t** dcw) {
  DevNtt d = ntt_setup(c.m, c.ell, c.loge, coset_shifts(c.ell, c.loge));
  DevBuf io((size_t)c.m * c.Q * 8);
  ntt_run(d, c.rows, io.as<uint64_t>(), c.m);
  CK(cudaDeviceSynchronize());
  leaf_tree(c, io.as<uint64_t>(), seed, {}, false);
  ntt_free(d);
  *dcw = static_cast<uint64_t*>(io.release());
}

template <bool OPEN, bool SALT>
static void launch_fused_s(int M, const NttArgs& a, const Pass& ps, int first, const LeafArgs& la,
                           const OpenArgs& oa, unsigned grid) {
  const size_t smem = fused_smem(ps);
  const unsigned thr = (1u << ps.lp) >> 1;  // 2 leaves per thread
  if (thr < 1 || ps.lp > 9 || !a.twp) { fprintf(stderr, "fused last pass needs 1 <= lp <= 9\n"); C2P_CK_FAIL("lp"); }
  switch (M) {
#define C2P_FUSED_CASE(MM)                                                                                  \
  case MM:                                                                                                  \
    CK(cudaFuncSetAttribute(k_fused_last<MM, OPEN, SALT>, cudaFuncAttributeMaxDynamicSharedMemorySize,       \
                            (int)smem));                                                                    \
    k_fused_last<MM, OPEN, SALT><<<grid, thr, smem>>>(a, ps, first, la, oa);                                \
    break;
    C2P_FUSED_CASE(8) C2P_FUSED_CASE(16) C2P_FUSED_CASE(48) C2P_FUSED_CASE(64)
#undef C2P_FUSED_CASE
    default: fprintf(stderr, "M=%d not built\n", M); C2P_CK_FAIL("M");
  }
  CK(cudaGetLastError());
}
template <bool OPEN>
static void launch_fused(int M, const NttArgs& a, const Pass& ps, int first, const LeafArgs& la,
                         const OpenArgs& oa, unsigned grid, bool salted = true) {
  if (salted) launch_fused_s<OPEN, true>(M, a, ps, first, la, oa, grid);
  else launch_fused_s<OPEN, false>(M, a, ps, first, la, oa, grid);
}

// Fused commit: head passes write the intermediate, the last pass hashes the
// leaves in SMEM. 1 launch set per coset block (intermediate m x N), or all
// blocks at once with --allcoset (m x 4N, the v1 path).
static void commit_fused(Commit& c, const uint32_t* seed, bool want_dig) {
  std::shared_ptr<DevNtt> dp = ntt_borrow(c.m, c.ell, c.loge, coset_shifts(c.ell, c.loge), 9);
  const DevNtt& d = *dp;
#if !defined(C2P_LIB) || defined(C2P_TEST_SEED)
  if (g_ntt_post_borrow_hook) g_ntt_post_borrow_hook();
#endif
  const Pass last = d.plan.back();
  const int np = (int)d.plan.size() - 1;
  const size_t tiles = c.N >> last.lp, nsub = c.Q >> last.lp;
  uint32_t *sub, *dd = nullptr;
  CK(cudaMalloc(&sub, nsub * 32));
  if (want_dig) CK(cudaMalloc(&dd, c.Q * 32));
  LeafArgs la{nullptr, c.Q, c.domain, c.layer, c.oracle, seed, keys_dev(), sub, dd};
  const int per = g_allcoset ? d.E : g_cpl;
  DevBuf iob(np > 0 ? (size_t)c.m * per * c.N * 8 : 0);  // codeword part: scrubbed at free
  uint64_t* io = iob.as<uint64_t>();
  for (int b0 = 0; b0 < d.E; b0 += per) {
    if (np > 0) ntt_run(d, c.rows, io, c.m, nullptr, b0, per, (size_t)per * c.N, np);
    NttArgs a = d.a;
    a.in = c.rows; a.io = io; a.b0 = b0; a.nb = per; a.rstride = (size_t)per * c.N;
    launch_fused<false>(c.m, a, last, np == 0 ? 1 : 0, la, OpenArgs{}, (unsigned)(tiles * per), c.salted);
  }
  CK(cudaDeviceSynchronize());
  if (dd) {
    c.dig.resize(c.Q * 8);
    CK(cudaMemcpy(c.dig.data(), dd, c.Q * 32, cudaMemcpyDeviceToHost));
    cudaFree(dd);
  }
  c.tree.up_from(last.lp, sub);
}

// Count of tiles k whose recomputed root sr[k] differs from lev[tl[k]].
__global__ void k_cmp_roots(const uint32_t* lev, const uint32_t* tl, const uint32_t* sr, size_t n, unsigned* bad) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (k >= n) return;
  unsigned d = 0;
  for (int i = 0; i < 8; i++) d |= lev[(size_t)tl[k] * 8 + i] ^ sr[k * 8 + i];  // PIN_CMP
  if (d) atomicAdd(bad, 1u);
}

// Compact the listed last-pass tiles of rows r0 .. r0 + mc - 1: tile k (id
// tl[k] of coset block b0 + ...) from io into slot k of cio, row r.
__global__ void k_gather_tiles(const uint64_t* io, size_t rstride, const uint32_t* tl, size_t tiles, int b0, size_t N,
                               int lp, uint64_t* cio, size_t cstride, int r0) {
  const size_t gt = tl[blockIdx.x];
  const size_t src = (gt / tiles - b0) * N + ((gt % tiles) << lp);
  const int r = blockIdx.y;
  const uint64_t* s = io + (size_t)r * rstride + src;
  uint64_t* d = cio + (size_t)(r0 + r) * cstride + ((size_t)blockIdx.x << lp);
  for (int i = threadIdx.x; i < (1 << lp); i += blockDim.x) d[i] = s[i];
}

// Cosets per opening launch set: --ocpl, else max(--cpl, 2) (chunked rows:
// as many as fit g_obuf_cap); halved while the re-encode buffer of `rows`
// rows does not fit in free device memory.
static int open_cpl(const Commit& c, int E, int rows) {
  int per = std::min(g_ocpl ? g_ocpl : std::max(g_cpl, 2), E);
  if (rows < c.m && !g_ocpl) {
    per = E;
    while (per > 1 && (size_t)rows * per * c.N * 8 > g_obuf_cap) per /= 2;
  }
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  const int want = per;
  while (per > 1 && (size_t)rows * per * c.N * 8 + ((size_t)1 << 30) > fr) per /= 2;
  if (per != want) printf("NOTE opening cpl %d does not fit: %d\n", want, per);
  return per;
}

// Bounded reusable scratch for open_fused (small buffers + 2 events; drec scrubbed on every exit).
struct OpenScratch {
  uint8_t* drec = nullptr;
  size_t drec_cap = 0;
  uint32_t* dsr = nullptr;
  size_t dsr_cap = 0;
  const uint32_t** dlev = nullptr;
  size_t dlev_cap = 0;
  unsigned* dbad = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
};
inline std::mutex g_open_sc_mu;
inline OpenScratch g_open_sc;
inline size_t g_open_sc_bytes = 0;
constexpr size_t kOpenScDrecMax = (size_t)8 << 20;
constexpr size_t kOpenScDsrMax = (size_t)2 << 20;
constexpr size_t kOpenScDlevMax = 4096;

inline size_t open_scratch_bytes() {
  std::lock_guard<std::mutex> lk(g_open_sc_mu);
  return g_open_sc_bytes;
}

inline void open_scratch_clear() {
  OpenScratch drop;
  {
    std::lock_guard<std::mutex> lk(g_open_sc_mu);
    drop = g_open_sc;
    g_open_sc = OpenScratch{};
    g_open_sc_bytes = 0;
  }
  if (drop.drec) scrub_free(drop.drec, drop.drec_cap);
  if (drop.dsr) cudaFree(drop.dsr);
  if (drop.dlev) cudaFree(drop.dlev);
  if (drop.dbad) cudaFree(drop.dbad);
  if (drop.e0) (void)cudaEventDestroy(drop.e0);
  if (drop.e1) (void)cudaEventDestroy(drop.e1);
}

// Opening of the sorted distinct leaves U (spec 10.7 wire item 7): per leaf
// salt || m x u64 || dep x 32 B siblings, bottom-up. Re-encodes per coset
// block that holds a queried tile; no codeword is stored. Returns false if a
// recomputed tile root differs from the stored level (determinism fault).
static bool open_fused(const Commit& c, const uint32_t* seed, const std::vector<uint64_t>& U,
                       std::vector<uint8_t>& out, size_t& rec_bytes, float* ms = nullptr) {
  std::shared_ptr<DevNtt> dp = ntt_borrow(c.m, c.ell, c.loge, coset_shifts(c.ell, c.loge), 9);
  const DevNtt& d = *dp;
#if !defined(C2P_LIB) || defined(C2P_TEST_SEED)
  if (g_ntt_post_borrow_hook) g_ntt_post_borrow_hook();
#endif
  const Pass last = d.plan.back();
  const int np = (int)d.plan.size() - 1;
  const int lp = last.lp, P = 1 << lp, mw = (P + 31) / 32, dep = c.ell + c.loge;
  const size_t tiles = c.N >> lp;
  const size_t rs = c.salted ? 32 : 0;
  rec_bytes = rs + 8 * (size_t)c.m + 32 * (size_t)dep;
  if (c.tree.lo > lp || U.empty()) { return false; }
  std::vector<uint32_t> tl, mk, fi;
  for (size_t i = 0; i < U.size();) {
    const uint64_t gt = U[i] >> lp;
    if (i && U[i] <= U[i - 1]) { return false; }  // sorted, distinct
    tl.push_back((uint32_t)gt);
    fi.push_back((uint32_t)i);
    mk.resize(mk.size() + mw, 0);
    for (; i < U.size() && (U[i] >> lp) == gt; i++) {
      const int o = (int)(U[i] & (P - 1));
      mk[(tl.size() - 1) * mw + o / 32] |= 1u << (o & 31);
    }
  }
  const size_t drec_need = U.size() * rec_bytes;
  const size_t dsr_need = tl.size() * 32;
  const size_t dlev_need = (size_t)(dep + 1) * sizeof(uint32_t*);
  // Borrow bounded scratch slots (single-threaded driver; fallback to fresh alloc if over bound).
  OpenScratch sc;
  {
    std::lock_guard<std::mutex> lk(g_open_sc_mu);
    sc = g_open_sc;
    g_open_sc = OpenScratch{};
    g_open_sc_bytes = 0;
  }
  uint8_t* drec = sc.drec;
  size_t drec_cap = sc.drec_cap;
  bool drec_owned_fresh = false;
  uint32_t* dsr = sc.dsr;
  size_t dsr_cap = sc.dsr_cap;
  bool dsr_owned_fresh = false;
  const uint32_t** dlev = sc.dlev;
  size_t dlev_cap = sc.dlev_cap;
  bool dlev_owned_fresh = false;
  unsigned* dbad = sc.dbad;
  cudaEvent_t e0 = sc.e0, e1 = sc.e1;
  struct ScReturn {
    uint8_t*& drec; size_t& drec_cap; bool& drec_fresh; size_t drec_used;
    uint32_t*& dsr; size_t& dsr_cap; bool& dsr_fresh;
    const uint32_t**& dlev; size_t& dlev_cap; bool& dlev_fresh;
    unsigned*& dbad;
    cudaEvent_t& e0; cudaEvent_t& e1;
    ~ScReturn() {
      if (drec) {
        const size_t sn = std::min(drec_used, drec_cap);
        if (drec_fresh) {
          scrub_free(drec, sn ? sn : drec_cap);
          drec = nullptr; drec_cap = 0;
        } else if (sn > 0 && !scrub_only(drec, sn)) {
          cudaFree(drec);
          drec = nullptr; drec_cap = 0;
        }
      }
      if (dsr && dsr_fresh) { cudaFree(dsr); dsr = nullptr; dsr_cap = 0; }
      if (dlev && dlev_fresh) { cudaFree(dlev); dlev = nullptr; dlev_cap = 0; }
      std::lock_guard<std::mutex> lk(g_open_sc_mu);
      if (g_open_sc.drec) scrub_free(g_open_sc.drec, g_open_sc.drec_cap);
      if (g_open_sc.dsr) cudaFree(g_open_sc.dsr);
      if (g_open_sc.dlev) cudaFree(g_open_sc.dlev);
      if (g_open_sc.dbad) cudaFree(g_open_sc.dbad);
      if (g_open_sc.e0) (void)cudaEventDestroy(g_open_sc.e0);
      if (g_open_sc.e1) (void)cudaEventDestroy(g_open_sc.e1);
      g_open_sc = OpenScratch{drec, drec_cap, dsr, dsr_cap, dlev, dlev_cap, dbad, e0, e1};
      g_open_sc_bytes = drec_cap + dsr_cap + dlev_cap + (dbad ? 4 : 0);
    }
  } sc_ret{drec, drec_cap, drec_owned_fresh, drec_need, dsr, dsr_cap, dsr_owned_fresh,
           dlev, dlev_cap, dlev_owned_fresh, dbad, e0, e1};
  if (drec_need <= kOpenScDrecMax) {
    if (!drec || drec_cap < drec_need) {
      if (drec) { scrub_free(drec, drec_cap); drec = nullptr; drec_cap = 0; }
      CK(cudaMalloc(&drec, drec_need));
      drec_cap = drec_need;
    }
  } else {
    if (drec) { scrub_free(drec, drec_cap); drec = nullptr; drec_cap = 0; }
    CK(cudaMalloc(&drec, drec_need));
    drec_cap = drec_need;
    drec_owned_fresh = true;
  }
  if (dsr_need <= kOpenScDsrMax) {
    if (!dsr || dsr_cap < dsr_need) {
      if (dsr) { cudaFree(dsr); dsr = nullptr; dsr_cap = 0; }
      CK(cudaMalloc(&dsr, dsr_need));
      dsr_cap = dsr_need;
    }
  } else {
    if (dsr) { cudaFree(dsr); dsr = nullptr; dsr_cap = 0; }
    CK(cudaMalloc(&dsr, dsr_need));
    dsr_cap = dsr_need;
    dsr_owned_fresh = true;
  }
  if (dlev_need <= kOpenScDlevMax) {
    if (!dlev || dlev_cap < dlev_need) {
      if (dlev) { cudaFree(dlev); dlev = nullptr; dlev_cap = 0; }
      CK(cudaMalloc(&dlev, dlev_need));
      dlev_cap = dlev_need;
    }
  } else {
    if (dlev) { cudaFree(dlev); dlev = nullptr; dlev_cap = 0; }
    CK(cudaMalloc(&dlev, dlev_need));
    dlev_cap = dlev_need;
    dlev_owned_fresh = true;
  }
  if (!dbad) CK(cudaMalloc(&dbad, 4));
  if (!e0) CK(cudaEventCreate(&e0));
  if (!e1) CK(cudaEventCreate(&e1));

  uint32_t *dtl = up(tl), *dmk = up(mk), *dfi = up(fi);
  uint64_t* dleaf = up(U);
  // Mandatory zero-fill of drec before every open_fused call (B3).
  CK(cudaMemset(drec, 0, drec_need));
  // Row-chunked re-encode: the head passes run on mc rows at a time and only
  // the listed tiles are kept (all m rows) for the fused last pass.
  const int mc = (np > 0 && g_orows > 0 && g_orows < c.m && c.m % g_orows == 0 && g_orows % 8 == 0) ? g_orows : c.m;
  const bool chunked = mc < c.m;
  const int per = open_cpl(c, d.E, mc);
  g_last_ocpl = per;
  g_last_orows = mc;
  DevBuf iob(np > 0 ? (size_t)mc * per * c.N * 8 : 0);  // re-encoded codeword: scrubbed at free
  uint64_t* io = iob.as<uint64_t>();
  size_t maxntl = 0;
  if (chunked) {
    for (size_t e = 0, s0 = 0; s0 < tl.size(); s0 = e) {
      const size_t set = tl[s0] / tiles / per;
      for (e = s0; e < tl.size() && tl[e] / tiles / per == set; e++) {}
      maxntl = std::max(maxntl, e - s0);
    }
  }
  DevBuf ciob(chunked ? (size_t)c.m * maxntl * P * 8 : 0);  // the listed tiles of all m rows
  uint64_t* cio = ciob.as<uint64_t>();
  LeafArgs la{nullptr, c.Q, c.domain, c.layer, c.oracle, seed, keys_dev(), nullptr, nullptr};
  // Last head pass: only the tiles that feed a listed last-pass tile (bits
  // [hp.lo + hp.lp, ell) of the position fixed). The first pass loops blocks.
  std::vector<std::vector<uint32_t>> hl((d.E + per - 1) / per);
  std::vector<uint32_t*> dhl(hl.size(), nullptr);
  if (np > 0 && !g_noprune) {
    const Pass hp = d.plan[np - 1];
    const int ltp = c.ell - hp.lp - hp.logc;
    for (size_t k = 0; k < tl.size(); k++) {
      const size_t bb = tl[k] / tiles, H = (tl[k] % tiles) >> hp.lp;  // PIN_PRUNE
      const size_t ta = (H << hp.lo) >> hp.logc, tz = std::max(ta + 1, ((H + 1) << hp.lo) >> hp.logc);
      const size_t set = bb / per;
      for (size_t t = ta; t < tz; t++)
        hl[set].push_back(np == 1 ? (uint32_t)t : (uint32_t)(((bb - set * per) << ltp) | t));
    }
    for (size_t k = 0; k < hl.size(); k++) {
      std::sort(hl[k].begin(), hl[k].end());
      hl[k].erase(std::unique(hl[k].begin(), hl[k].end()), hl[k].end());
      if (!hl[k].empty()) dhl[k] = up(hl[k]);
    }
  }
  // No stale tiles: when the pruned pass is the first pass (np 1); a full
  // first pass (np > 1) writes every word of io.
  if (io && !g_noprune && np == 1) CK(cudaMemset(io, 0xa5, (size_t)mc * per * c.N * 8));
  CK(cudaEventRecord(e0));
  size_t s = 0;
  for (int b = 0; b < d.E; b += per) {
    size_t e = s;
    while (e < tl.size() && tl[e] / tiles < (size_t)(b + per)) e++;
    if (e == s) continue;
    NttArgs a = d.a;
    a.in = c.rows; a.io = io; a.b0 = b; a.nb = per; a.rstride = (size_t)per * c.N;
    OpenArgs oa{dtl + s, dmk + s * mw, dfi + s, drec, (uint32_t)rec_bytes, dsr + s * 8};
    if (chunked) {
      const size_t ntl = e - s;
      for (int r0 = 0; r0 < c.m; r0 += mc) {
        ntt_run(d, c.rows + (size_t)r0 * c.N, io, mc, nullptr, b, per, (size_t)per * c.N, np, dhl[b / per],
                (unsigned)hl[b / per].size());
        k_gather_tiles<<<dim3((unsigned)ntl, (unsigned)mc), 128>>>(io, (size_t)per * c.N, dtl + s, tiles, b, c.N, lp,
                                                                    cio, ntl << lp, r0);
        CK(cudaGetLastError());
      }
      a.io = cio; a.rstride = ntl << lp;
      oa.compact = 1;
    } else if (np > 0) {
      ntt_run(d, c.rows, io, c.m, nullptr, b, per, (size_t)per * c.N, np, dhl[b / per], (unsigned)hl[b / per].size());
    }
    launch_fused<true>(c.m, a, last, np == 0 ? 1 : 0, la, oa, (unsigned)(e - s), c.salted);
    s = e;
  }
  if (dep > lp) {
    CK(cudaMemcpy(dlev, c.tree.lev.data(), dlev_need, cudaMemcpyHostToDevice));
    UpperArgs ua{dleaf, drec, (uint32_t)rec_bytes, (uint32_t)(rs + 8 * c.m), lp, dep, dlev};
    const size_t n = U.size() * (dep - lp);
    k_open_upper<<<(unsigned)((n + 255) / 256), 256>>>(ua, U.size());
    CK(cudaGetLastError());
    // G-6: keep pool-fence sync (devpool.h maps this to zkml_pool_devsync_c to drain ap_pending).
    CK(cudaDeviceSynchronize());
  }
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  if (ms) CK(cudaEventElapsedTime(ms, e0, e1));
  out.resize(drec_need);
  CK(cudaMemcpy(out.data(), drec, out.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemset(dbad, 0, 4));
  k_cmp_roots<<<(unsigned)((tl.size() + 255) / 256), 256>>>(c.tree.lev[lp], dtl, dsr, tl.size(), dbad);
  CK(cudaGetLastError());
  unsigned nbad = 1;
  CK(cudaMemcpy(&nbad, dbad, 4, cudaMemcpyDeviceToHost));
  const bool ok = s == tl.size() && nbad == 0;
  cudaFree(dtl); cudaFree(dmk); cudaFree(dfi); cudaFree(dleaf);
  for (auto p : dhl) if (p) cudaFree(p);
  return ok;
}

static void do_commit(Commit& c, const std::vector<uint64_t>& cells, const uint32_t* seed,
                      const std::vector<size_t>& askq) {
  commit_cells(c, cells);
  if (g_fused) commit_fused(c, seed, true);
  else commit_unfused(c, seed, askq);
}

#endif
