// C2' prover on the device, host driver (spec v1.3.2 10.5-10.7): commit of a
// base commitment from cells in cell order, the H1 pads and ZK mask, and 1
// batched opening of K commitments with 1 shared tail. The caller owns the
// Fiat-Shamir chain (C2pTr): the driver absorbs, squeezes challenges and
// draws indices through it, in the T1-T11 order. OOD must be 0.
#ifndef C2P_DRIVER_CUH
#define C2P_DRIVER_CUH

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "c2p_engine.cuh"
#include "c2p_open.cuh"

namespace c2pd {

using c2p::ext3;

// Tags of T1-T11 (the caller maps them to its own tag values).
enum TagId : uint32_t {
  T_OPEN = 0, T_CLAIMS, T_GAMMA, T_RED_ROUND, T_RED_CH, T_ROW_VALS, T_ALPHA, T_ROOT,
  T_OOD, T_OOD_ANS, T_QUERY, T_COMB, T_SC_ROUND, T_SC_CH, T_FINAL,
  // group end of deferred layer openings (spec v1.4.3 11.7 (d) E1-E5)
  T_DEFER, T_BETA, T_DRED_ROUND, T_DRED_CH, T_DVALS, T_DELTA
};

// The caller's chain. Each call returns 0 on success.
struct C2pTr {
  void* ctx;
  int (*absorb)(void* ctx, uint32_t tag, const uint8_t* p, size_t n);
  int (*challenge)(void* ctx, uint32_t tag, uint64_t out[3]);
  int (*index)(void* ctx, uint32_t tag, uint64_t n, uint64_t* out);
};

struct Fail : std::runtime_error {
  explicit Fail(const char* m) : std::runtime_error(m) {}
};

// Every DBuf block (live or cached) by address. The DBuf cache is safe only
// because no DBuf byte is touched on a non-blocking stream; the one place that
// makes such a stream (stage_slots_to_rows) refuses any DBuf byte by this map.
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
#error "the C2' DBuf cache needs the legacy default stream (no --default-stream per-thread)"
#endif
inline std::mutex g_dreg_mu;
inline std::map<uintptr_t, size_t> g_dreg;
inline void dreg_add(const void* p, size_t bytes) {
  std::lock_guard<std::mutex> lk(g_dreg_mu);
  g_dreg[reinterpret_cast<uintptr_t>(p)] = bytes;
}
inline void dreg_del(const void* p) {
  std::lock_guard<std::mutex> lk(g_dreg_mu);
  g_dreg.erase(reinterpret_cast<uintptr_t>(p));
}
// Release and debug builds alike: a DBuf byte in [p, p + bytes) throws.
inline void dbuf_assert_not(const void* p, size_t bytes, const char* what) {
  if (!p || !bytes) return;
  const uintptr_t a = reinterpret_cast<uintptr_t>(p), b = a + bytes;
  std::lock_guard<std::mutex> lk(g_dreg_mu);
  auto it = g_dreg.upper_bound(a);
  bool hit = it != g_dreg.end() && it->first < b;
  if (!hit && it != g_dreg.begin()) {
    --it;
    hit = it->first + it->second > a;
  }
  if (hit) {
    fprintf(stderr, "C2P DBuf byte used on a non-blocking stream: %s\n", what);
    throw Fail("DBuf byte used on a non-blocking stream");
  }
}

constexpr uint32_t ORACLE_MAIN = 1, ORACLE_EXP_Y = 3, ORACLE_ZK_MASK = 4, TAIL_ORACLE_BASE = 0x100;
constexpr uint32_t MAX_LOG_M = 8, MAX_LAYER = 0xFFFF, TWO_ADICITY = 32;
constexpr uint64_t ZK_PAD_COEFFS = 256, ZK_PAD_COEFFS_E = 2048, ZK_PAD_COEFFS_BOUNDARY = 4096, ZK_PAD_COEFFS_MODEL = 1ull << 19;  // pads per row: mode 3, mode 7, oracle 6 (2-open), oracles 5/8/9
constexpr int ZK_MASK_LOG_M = 2, ZK_MASK_E_LOG_M = 1, ZK_K = 3, E_CELL_COORDS = 3;

inline uint64_t pad_coeffs(bool zk_e, uint32_t oracle) {
  return zk_e ? ((oracle == 5u || oracle == 8u || oracle == 9u) ? ZK_PAD_COEFFS_MODEL
                 : (oracle == 6u) ? ZK_PAD_COEFFS_BOUNDARY : ZK_PAD_COEFFS_E)
              : ZK_PAD_COEFFS;
}

// Proof-end opening O_end (spec v1.4.3 11.4, Stage C): oracles 5 (model), 6
// (boundary), 8 (opt_in), 9 (opt_out), 10 (tail), mask 7 (2-oracle) or 15
// (extended); label field a = 0x00010000 (opening index o = 1 in bits 16-31).
constexpr uint32_t ORACLE_MODEL = 5, ORACLE_BOUNDARY = 6, ORACLE_END_MASK = 7;
constexpr uint32_t ORACLE_OPT_IN = 8, ORACLE_OPT_OUT = 9, ORACLE_TAIL = 10, ORACLE_END_MASK_EXT = 15;
constexpr uint32_t END_LAYER = 0x00010000u, END_MASK_EXT_LAYER = END_LAYER | ORACLE_END_MASK_EXT;
// Head-backward opening (spec v2.6 6.1): data 11 (O_head_bwd), mask 12; label
// field a = 0x00020000 (opening index o = 2), mode 7 only.
constexpr uint32_t ORACLE_HEAD_BWD = 11, ORACLE_HEAD_MASK = 12, HEAD_LAYER = 0x00020000u;

inline uint32_t open_index(uint32_t layer) { return layer >> 16; }
inline bool layer_field_ok(uint32_t layer) {
  return layer <= MAX_LAYER || layer == END_LAYER || layer == HEAD_LAYER;
}
inline uint32_t commit_oracle(uint32_t oracle) { return oracle == ORACLE_OPT_OUT ? ORACLE_OPT_IN : oracle; }
inline uint32_t mask_oracle(uint32_t layer) {
  switch (open_index(layer)) {
    case 0: return ORACLE_ZK_MASK;
    case 1: return ORACLE_END_MASK;
    default: return ORACLE_HEAD_MASK;
  }
}
inline bool is_mask_oracle_for(uint32_t layer, uint32_t oracle) {
  switch (open_index(layer)) {
    case 0: return oracle == ORACLE_ZK_MASK;
    case 1: return oracle == ORACLE_END_MASK || oracle == ORACLE_END_MASK_EXT;
    default: return oracle == ORACLE_HEAD_MASK;
  }
}
// Data oracles: layer 1-3; O_end {5, 6, 8, 9, 10}; head {11}.
inline bool data_oracle_ok(uint32_t layer, uint32_t oracle) {
  switch (open_index(layer)) {
    case 0: return oracle != ORACLE_ZK_MASK && oracle < ORACLE_MODEL;
    case 1:
      return oracle == ORACLE_MODEL || oracle == ORACLE_BOUNDARY || oracle == ORACLE_OPT_IN ||
             oracle == ORACLE_OPT_OUT || oracle == ORACLE_TAIL;
    default: return oracle == ORACLE_HEAD_BWD;
  }
}
// Opening index a mask oracle carries in bits 8-15 of its base domain.
inline uint32_t mask_domain_index(uint32_t co) {
  if (co == ORACLE_END_MASK || co == ORACLE_END_MASK_EXT) return 1u;
  if (co == ORACLE_HEAD_MASK) return 2u;
  return 0u;
}

inline uint32_t base_tree_domain(uint32_t oracle) {
  const uint32_t co = commit_oracle(oracle);
  return 0xC2000000u | (mask_domain_index(co) << 8) | (co & 0xFFFF);
}
// The mask and the tails carry o in bits 8-15 (0xC2000107, 0xC200010F,
// 0xC200020C; tails 0xC2010100 | i, 0xC2010200 | i).
inline uint32_t mask_tree_domain(uint32_t layer) {
  return base_tree_domain(mask_oracle(layer));
}
inline uint32_t tail_tree_domain(uint32_t i, uint32_t layer) {
  return 0xC2010000u | (open_index(layer) << 8) | (i & 0xFF);
}

// Per-proof secret seed on the device (spec 10.5).
struct Seed {
  c2p::DevSeed s;
#if defined(C2P_TEST_SEED) || defined(C2P_LEAK_SEED)
  explicit Seed(uint8_t* host32) : s(host32) {}
#endif
  Seed() : s(c2p::DevSeed::from_os()) {}
};

// 1 base commitment: rows [m][len] on the device (kept for the opening),
// the stored tree levels, and a device codeword when m < 8.
struct GCommit {
  Commit c;
  uint32_t log_n = 0, log_m = 0, layer = 0, oracle = 0;
  bool salted = false, zk = false, zk_e = false;  // zk_e: mode 7 (the mask has E cells)
  const Seed* seed = nullptr;
  uint64_t* dcw = nullptr;
  uint8_t root[32];
  uint64_t rows_dig = 0;   // digest of the rows at drop_rows (restore_rows checks it)
  bool rows_dropped = false;
  ~GCommit() {  // R-SC3: rows (cells, pads, mask) and the codeword are scrubbed
    scrub_free(dcw, (size_t)c.m * c.Q * 8);
    c.free_all();
  }
};

// Launch defaults of the timed rows (sm_90: t12 x 128), clamped to the
// device SMEM limit. The harness sets its own first.
inline void engine_init() {
  static bool done = false;
  if (done) return;
  done = true;
  int dev = 0, major = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  if (major == 9 && g_logt == 0) { g_logt = 12; g_thr = 128; }
  if (g_logt > default_logt()) g_logt = default_logt();
}

inline unsigned blocks(size_t n, unsigned t = 256) { return (unsigned)std::max<size_t>(1, (n + t - 1) / t); }

inline void check_shape(uint32_t log_n, uint32_t log_m, uint32_t rate0) {
  if (log_m > MAX_LOG_M || log_m > log_n) throw Fail("log_m");
  if (log_n - log_m + rate0 > TWO_ADICITY) throw Fail("round 0 over 2^32");
}

inline const uint32_t* seed_ptr(const GCommit& g) { return g.seed ? g.seed->s.get() : nullptr; }

// Encode and hash the rows already in g.c.rows; set the root.
inline void commit_rows(GCommit& g) {
  Commit& c = g.c;
  if (c.m % 8 == 0 && c.ell >= 1) commit_fused(c, seed_ptr(g), false);
  else commit_unfused_dev(c, seed_ptr(g), &g.dcw);
  std::vector<uint32_t> r = c.tree.root();
  memcpy(g.root, r.data(), 32);
}

// Digest of the n words of a device buffer.
inline uint64_t rows_digest(const uint64_t* d, size_t n) {
  DevBuf acc(8);
  CK(cudaMemset(acc.p, 0, 8));
  const unsigned nb = (unsigned)std::min<size_t>(4096, std::max<size_t>(1, (n + 255) / 256));
  c2p::k_rows_digest<<<nb, 256>>>(d, n, acc.as<unsigned long long>());
  CK(cudaGetLastError());
  unsigned long long h = 0;
  CK(cudaMemcpy(&h, acc.p, 8, cudaMemcpyDeviceToHost));
  return h;
}

// Free the rows (scrubbed) and keep the tree levels and the root: the opening
// needs the rows again only after restore_rows (L6: no redo of the commit).
inline void drop_rows(GCommit& g) {
  Commit& c = g.c;
  if (g.rows_dropped || !c.rows) return;
  g.rows_dig = rows_digest(c.rows, (size_t)c.m * c.N);
  scrub_free(c.rows, (size_t)c.m * c.N * 8);
  c.rows = nullptr;
  g.rows_dropped = true;
}

// Cells as host slots: slot j is len[j] words (arkworks Montgomery if mont)
// that go to cells off[j].. (sorted, no overlap, inside 2^log_n); the rest is 0.
struct SlotSrc {
  size_t n;
  const uint64_t* const* ptr;
  const uint64_t* off;
  const uint64_t* len;
  bool mont;  // false: canonical words (the host entry: 1 slot of all cells)
  bool dev = false;  // ptr[j] in device memory (resident weights): no staging
};

// Volatile wipe + fail-closed MADV_DONTFORK|MADV_DONTDUMP for secret pinned host buffers.
inline void c2p_pin_wipe(void* p, size_t n) {
  volatile uint64_t* q64 = static_cast<volatile uint64_t*>(p);
  const size_t w = n / 8;
  for (size_t i = 0; i < w; i++) q64[i] = 0;
  volatile uint8_t* q8 = static_cast<volatile uint8_t*>(p);
  for (size_t i = w * 8; i < n; i++) q8[i] = 0;
}
inline int c2p_pin_advise(void* p, size_t bytes) {
  const long pg = sysconf(_SC_PAGESIZE);
  if (pg <= 0) return -1;
  const uintptr_t m = (uintptr_t)pg - 1;
  const uintptr_t b = (uintptr_t)p & ~m, e = ((uintptr_t)p + bytes + m) & ~m;
  if (madvise((void*)b, e - b, MADV_DONTFORK) != 0) return -1;
  return madvise((void*)b, e - b, MADV_DONTDUMP) != 0 ? -1 : 0;
}

// Pinned staging, 2 chunks, wiped at p_begin and freed at proof end / abort (G-10).
struct PinRing {
  uint8_t* p[2] = {nullptr, nullptr};
  size_t bytes = 0;
};
inline PinRing& pin_ring() {
  static PinRing r;
  return r;
}
inline std::mutex& pin_mu() {  // 1 staged commit at a time
  static std::mutex m;
  return m;
}
inline void pin_ring_free_locked() {
  PinRing& r = pin_ring();
  for (auto& q : r.p) {
    if (!q) continue;
    c2p_pin_wipe(q, r.bytes);  // witness bytes: volatile-wiped before free
    if (cudaFreeHost(q) != cudaSuccess) (void)cudaGetLastError();
    q = nullptr;
  }
  r.bytes = 0;
}
inline void pin_ring_free() {
  std::lock_guard<std::mutex> l(pin_mu());
  pin_ring_free_locked();
}
// Wipe PinRing contents without unpinning (used at p_begin so warm proofs avoid cuMemHostRegister).
inline void pin_ring_wipe() {
  std::lock_guard<std::mutex> l(pin_mu());
  PinRing& r = pin_ring();
  for (auto& q : r.p) {
    if (q && r.bytes) c2p_pin_wipe(q, r.bytes);
  }
}
inline size_t pin_ring_live_bytes() {
  std::lock_guard<std::mutex> l(pin_mu());
  PinRing& r = pin_ring();
  size_t live = 0;
  for (auto& q : r.p) if (q) live += r.bytes;
  return live;
}
inline void pin_ring_ensure(size_t bytes) {
  PinRing& r = pin_ring();
  if (r.bytes >= bytes) return;
  pin_ring_free_locked();
  for (auto& q : r.p) {
    void* v = nullptr;
    if (cudaMallocHost(&v, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      pin_ring_free_locked();
      throw Fail("pinned staging");
    }
    // Fail-closed MADV_DONTFORK | MADV_DONTDUMP on secret witness staging pages (G-10).
    if (c2p_pin_advise(v, bytes) != 0) {
      c2p_pin_wipe(v, bytes);
      if (cudaFreeHost(v) != cudaSuccess) (void)cudaGetLastError();
      pin_ring_free_locked();
      throw Fail("pinned staging madvise");
    }
    q = static_cast<uint8_t*>(v);
  }
  r.bytes = bytes;
}

inline void par_copy(uint8_t* d, const uint8_t* s, size_t n) {
  const size_t part_min = (size_t)4 << 20;
  const size_t nt = std::min<size_t>(8, n / part_min);
  if (nt < 2) {
    memcpy(d, s, n);
    return;
  }
  const size_t per = n / nt;
  std::vector<std::thread> th;
  for (size_t i = 1; i < nt; i++) {
    const size_t len = i + 1 == nt ? n - i * per : per;
    th.emplace_back([=] { memcpy(d + i * per, s + i * per, len); });
  }
  memcpy(d, s, per);
  for (auto& t : th) t.join();
}

// The slots through pinned chunks into the transposed rows (no host cell
// array, no device cell array); the same pass counts bad cells.
inline void stage_slots_to_rows(const SlotSrc& S, uint32_t log_m, uint64_t N, uint64_t* rows, uint64_t pad,
                                unsigned long long* dcnt, size_t chunk_i) {
  const size_t m = (size_t)1 << log_m, cwords = chunk_i * m, cbytes = cwords * 8;
  dbuf_assert_not(rows, m * N * 8, "rows");
  dbuf_assert_not(dcnt, 16, "dcnt");
  if (S.dev)
    for (size_t j = 0; j < S.n; j++) dbuf_assert_not(S.ptr[j], S.len[j] * 8, "device slot");
  std::unique_lock<std::mutex> ring_lock(pin_mu(), std::defer_lock);  // the ring is shared
  if (!S.dev) {
    ring_lock.lock();
    pin_ring_ensure(cbytes);
  }
  PinRing& pr = pin_ring();
  DevBuf ds0(cbytes), ds1(cbytes);
  uint64_t* ds[2] = {ds0.as<uint64_t>(), ds1.as<uint64_t>()};
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t ev[2];
  CK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
  bool used[2] = {false, false};
  CK(cudaDeviceSynchronize());  // the caller's legacy-stream work (rows, dcnt) is done
  CK(cudaMemsetAsync(dcnt, 0, 16, st));  // ordered before the counting kernels
  struct End {  // sync before the buffers go; wipe the pinned chunks
    cudaStream_t st;
    cudaEvent_t* ev;
    PinRing* pr;
    size_t wipe;
    ~End() {
      (void)cudaStreamSynchronize(st);
      (void)cudaStreamDestroy(st);
      (void)cudaEventDestroy(ev[0]);
      (void)cudaEventDestroy(ev[1]);
      for (auto q : pr->p) if (q && wipe) c2p_pin_wipe(q, wipe);
    }
  } end{st, ev, &pr, S.dev ? 0 : cbytes};
  size_t si = 0, ci = 0;
  for (size_t i0 = 0; i0 < N; i0 += chunk_i, ci++) {
    const size_t ni = std::min<size_t>(chunk_i, N - i0), b = ci & 1;
    const uint64_t lo = i0 * m, hi = lo + ni * m;
    if (used[b]) CK(cudaEventSynchronize(ev[b]));  // chunk ci - 2 left this buffer
    CK(cudaMemsetAsync(ds[b], 0, ni * m * 8, st));
    while (si < S.n && S.off[si] + S.len[si] <= lo) si++;
    for (size_t j = si; j < S.n && S.off[j] < hi; j++) {
      const uint64_t from = std::max<uint64_t>(S.off[j], lo), to = std::min<uint64_t>(S.off[j] + S.len[j], hi);
      const uint8_t* src = reinterpret_cast<const uint8_t*>(S.ptr[j] + (from - S.off[j]));
      if (S.dev) {
        CK(cudaMemcpyAsync(ds[b] + (from - lo), src, (to - from) * 8, cudaMemcpyDeviceToDevice, st));
        continue;
      }
      par_copy(pr.p[b] + (from - lo) * 8, src, (to - from) * 8);
      CK(cudaMemcpyAsync(ds[b] + (from - lo), pr.p[b] + (from - lo) * 8, (to - from) * 8, cudaMemcpyHostToDevice, st));
    }
    CK(cudaEventRecord(ev[b], st));
    used[b] = true;
    if (S.mont) {
      c2p::k_mont_to_canon<<<blocks(ni * m), 256, 0, st>>>(ds[b], ni * m);
      CK(cudaGetLastError());
    }
    c2p::k_cells_to_rows_chk<<<blocks(ni * m), 256, 0, st>>>(ds[b], (int)log_m, ni, N, i0, lo, pad, rows, dcnt);
    CK(cudaGetLastError());
  }
  CK(cudaStreamSynchronize(st));
}

// An 8-byte aligned pointer into device memory of the current device.
inline void check_dev_ptr(const void* p) {
  if (reinterpret_cast<uintptr_t>(p) % 8 != 0) throw Fail("cells pointer not 8-byte aligned");
  cudaPointerAttributes at{};
  if (cudaPointerGetAttributes(&at, p) != cudaSuccess) {
    cudaGetLastError();
    throw Fail("cells pointer is not a CUDA pointer");
  }
  int cur = -1;
  CK(cudaGetDevice(&cur));
  if ((at.type != cudaMemoryTypeDevice && at.type != cudaMemoryTypeManaged) || at.device != cur)
    throw Fail("cells pointer is not device memory of the current device");
}

// Base commitment of 2^log_n canonical cells in cell order, in host memory
// (dev = false) or device memory (dev = true, read only; the prover's
// buffer). Under H1 (zk) the pad slot must be 0; the pads come from the seed
// (256 per row, 2048 under H1-K3E: zk_e).
inline GCommit* commit_cells_any(const Seed* seed, const uint64_t* cells, bool dev, uint32_t log_n,
                                 uint32_t log_m, uint32_t layer, uint32_t oracle, bool salted, bool zk,
                                 bool zk_e, uint32_t rate0, const SlotSrc* slots = nullptr, GCommit* reuse = nullptr) {
  engine_init();
  if (slots) {  // layout checks before any device work
    uint64_t at = 0;
    for (size_t j = 0; j < slots->n; j++) {
      const uint64_t o = slots->off[j], l = slots->len[j];
      if (!slots->ptr[j] && l) throw Fail("slot layout");
      const uint64_t cap = log_n < 63 ? (1ull << log_n) : 0;
      if (o < at || o > cap || l > cap - o) throw Fail("slot layout");
      at = o + l;
    }
  }
  if (slots && slots->dev) {  // resident slots: device memory of the current device
    for (size_t j = 0; j < slots->n; j++)
      if (slots->len[j]) check_dev_ptr(slots->ptr[j]);
    CK(cudaDeviceSynchronize());  // the caller's writes on any stream of this device are done
  } else if (dev) {  // the caller's buffer: 8-byte aligned device memory of the current device
    check_dev_ptr(cells);
    CK(cudaDeviceSynchronize());
  }
  check_shape(log_n, log_m, rate0);
  if (oracle >= TAIL_ORACLE_BASE) throw Fail("base oracle id");
  if (!layer_field_ok(layer)) throw Fail("layer");
  if (!is_mask_oracle_for(layer, oracle) && !data_oracle_ok(layer, oracle)) throw Fail("oracle id");
  if (open_index(layer) && (salted != zk || zk != zk_e)) throw Fail("mode");  // O_end: mode 0 or 7
  if (layer == HEAD_LAYER && !zk_e) throw Fail("mode");                      // head opening: mode 7
  if ((salted || zk) && !seed) throw Fail("seed");
  const uint64_t n = 1ull << log_n;
  // Refusal order: cell checks, then the zk layout, then the pad slot.
  const char* zk_err = nullptr;
  uint64_t start = n;
  const uint64_t P = pad_coeffs(zk_e, oracle);
  if (zk_e && !zk) zk_err = "mode";
  else if (zk) {
    if (is_mask_oracle_for(layer, oracle)) zk_err = "zk mask: use the mask commit";
    else if (!salted) zk_err = "zk needs salted leaves";
    else if ((1ull << (log_n - log_m)) <= P) zk_err = "row too short for the zk pads";
    else start = n - P * (1ull << log_m);
  }
  const uint32_t co = commit_oracle(oracle);
  // reuse: restore the rows of a commitment whose rows were dropped (shape, ids and tree kept).
  if (reuse && (!reuse->rows_dropped || reuse->log_n != log_n || reuse->log_m != log_m || reuse->layer != layer ||
                commit_oracle(reuse->oracle) != co || reuse->salted != salted || reuse->zk != zk || reuse->zk_e != zk_e))
    throw Fail("restore rows: not a dropped commitment of this shape");
  std::unique_ptr<GCommit> gown(reuse ? nullptr : new GCommit());  // scrubbed and freed on a throw
  GCommit* const g = reuse ? reuse : gown.get();
  if (!reuse) {
    g->log_n = log_n; g->log_m = log_m; g->layer = layer; g->oracle = oracle;
    g->salted = salted; g->zk = zk; g->zk_e = zk_e; g->seed = seed;
    commit_shape(g->c, (int)log_n, (int)log_m, layer, co, base_tree_domain(oracle), (int)rate0, salted);
  }
  Commit& c = g->c;
  if (reuse && c.rows) { scrub_free(c.rows, (size_t)c.m * c.N * 8); c.rows = nullptr; }  // an earlier refused restore
  CK(cudaMalloc(&c.rows, (size_t)n * 8));
  // Transposed on the device in chunks (no host transpose); the same pass
  // counts bad cells. A host source goes through pinned chunks.
  const size_t m = (size_t)1 << log_m, chunk_i = std::max<size_t>(1, ((size_t)1 << 24) >> log_m);
  DevBuf cntb(16);
  unsigned long long* dcnt = cntb.as<unsigned long long>();
  CK(cudaMemset(dcnt, 0, 16));
  // Host cells are 1 canonical slot: staged through the pinned chunks.
  const uint64_t zero_off = 0, all_len = n;
  const SlotSrc one{1, &cells, &zero_off, &all_len, false};
  if (slots || !dev) stage_slots_to_rows(slots ? *slots : one, log_m, c.N, c.rows, start, dcnt, chunk_i);
  for (size_t i0 = 0; dev && !slots && i0 < c.N; i0 += chunk_i) {
    const size_t ni = std::min(chunk_i, c.N - i0);
    const uint64_t* src = cells + i0 * m;
    c2p::k_cells_to_rows_chk<<<blocks(ni * m), 256>>>(src, (int)log_m, ni, c.N, i0, i0 * m, start, c.rows, dcnt);
    CK(cudaGetLastError());
  }
  unsigned long long cnt[2] = {0, 0};
  CK(cudaMemcpy(cnt, dcnt, 16, cudaMemcpyDeviceToHost));
  if (cnt[0]) throw Fail("non-canonical cell");
  if (zk_err) throw Fail(zk_err);
  if (zk && cnt[1]) throw Fail("pad slot not zero");
  if (zk) {
    c2p::k_pad_cells<<<blocks(n - start), 256>>>(c.rows, (int)log_m, c.N, seed->s.get(), layer, co, start,
                                                 n - start);
    CK(cudaGetLastError());
  }
  if (reuse) {
    if (rows_digest(c.rows, (size_t)c.m * c.N) != g->rows_dig) throw Fail("restore rows: digest differs from the commit");
    g->oracle = oracle;
    g->rows_dropped = false;
    return g;
  }
  commit_rows(*g);
  return gown.release();
}

inline GCommit* commit_cells_host(const Seed* seed, const uint64_t* cells, uint32_t log_n, uint32_t log_m,
                                  uint32_t layer, uint32_t oracle, bool salted, bool zk, uint32_t rate0,
                                  bool zk_e = false) {
  return commit_cells_any(seed, cells, false, log_n, log_m, layer, oracle, salted, zk, zk_e, rate0);
}

// The ZK mask (H1): 2^ell_max coefficients x 4 rows, every cell from the seed.
inline GCommit* commit_zk_mask(const Seed* seed, uint32_t ell_max, uint32_t layer, uint32_t rate0) {
  engine_init();
  const uint32_t log_n = ell_max + ZK_MASK_LOG_M, log_m = ZK_MASK_LOG_M;
  check_shape(log_n, log_m, rate0);
  if (!seed) throw Fail("seed");
  if (layer > MAX_LAYER) throw Fail("layer");  // mode 3 is not an O_end mode
  std::unique_ptr<GCommit> g(new GCommit());
  g->log_n = log_n; g->log_m = log_m; g->layer = layer; g->oracle = ORACLE_ZK_MASK;
  g->salted = true; g->zk = true; g->seed = seed;
  commit_shape(g->c, (int)log_n, (int)log_m, layer, ORACLE_ZK_MASK, base_tree_domain(ORACLE_ZK_MASK), (int)rate0,
               true);
  Commit& c = g->c;
  const uint64_t n = 1ull << log_n;
  CK(cudaMalloc(&c.rows, (size_t)n * 8));
  c2p::k_pad_cells<<<blocks(n), 256>>>(c.rows, (int)log_m, c.N, seed->s.get(), layer, ORACLE_ZK_MASK, 0, n);
  CK(cudaGetLastError());
  commit_rows(*g);
  return g.release();
}

// The H1-K3E mask (mode 7): 2 rows of 2^ell_max E cells, shape (ell_max + 1,
// 1) in E cells; 6 base rows (row 3 j + t = coordinate t of E row j), so a
// leaf body is 48 B. Every coordinate from the seed (label 3 c + t).
inline GCommit* commit_zk_mask_e(const Seed* seed, uint32_t ell_max, uint32_t layer, uint32_t rate0) {
  engine_init();
  const uint32_t log_n = ell_max + ZK_MASK_E_LOG_M, log_m = ZK_MASK_E_LOG_M;
  check_shape(log_n, log_m, rate0);
  if (!seed) throw Fail("seed");
  const bool ext_end = (layer == END_MASK_EXT_LAYER);
  const uint32_t real_layer = ext_end ? END_LAYER : layer;
  if (!layer_field_ok(real_layer)) throw Fail("layer");
  const uint32_t mo = ext_end ? ORACLE_END_MASK_EXT : mask_oracle(real_layer);
  std::unique_ptr<GCommit> g(new GCommit());
  g->log_n = log_n; g->log_m = log_m; g->layer = real_layer; g->oracle = mo;
  g->salted = true; g->zk = true; g->zk_e = true; g->seed = seed;
  Commit& c = g->c;
  c.m = 2 * E_CELL_COORDS; c.log_m = -1; c.log_n = -1;
  c.ell = (int)ell_max; c.loge = (int)rate0; c.salted = true;
  c.N = (size_t)1 << c.ell; c.Q = c.N << c.loge;
  c.layer = real_layer; c.oracle = mo; c.domain = base_tree_domain(mo);
  c.tree.d = c.ell + c.loge;
  CK(cudaMalloc(&c.rows, (size_t)c.m * c.N * 8));
  c2p::k_pad_mask_e<<<blocks((size_t)c.m * c.N), 256>>>(c.rows, c.N, seed->s.get(), real_layer, mo);
  CK(cudaGetLastError());
  commit_rows(*g);
  return g.release();
}

// ---------------------------------------------------------------- opening

struct Params {
  uint32_t rate0, rate_tail, fold, final_log, sec_bits, ood, t0, t_tail;
};

struct Claim {
  uint32_t x;            // commitment index
  uint64_t offset;
  uint32_t log_size;
  std::vector<ext3> point;
  ext3 value;
};

// A linear claim of O_end (spec 11.6 (b)): sum over terms of coef times the
// MLE of the term's slot at point equals value. term.x: commitment index.
struct LinTerm {
  uint32_t x;
  uint64_t offset;
  uint32_t log_size;
  std::vector<ext3> point;
  ext3 coef;
};
struct LinClaim {
  std::vector<LinTerm> terms;
  ext3 value;
};

struct Tail {
  uint32_t msg, leaf_log;
};

inline void put_u32(std::vector<uint8_t>& v, uint32_t x) { for (int i = 0; i < 4; i++) v.push_back((uint8_t)(x >> (8 * i))); }
inline void put_u64(std::vector<uint8_t>& v, uint64_t x) { for (int i = 0; i < 8; i++) v.push_back((uint8_t)(x >> (8 * i))); }
inline void put_e(std::vector<uint8_t>& v, ext3 e) { put_u64(v, e.c0); put_u64(v, e.c1); put_u64(v, e.c2); }

struct Chain {
  C2pTr tr;
  void absorb(TagId t, const std::vector<uint8_t>& b) {
    if (tr.absorb(tr.ctx, t, b.data(), b.size())) throw Fail("transcript absorb");
  }
  ext3 chal(TagId t) {
    uint64_t o[3];
    if (tr.challenge(tr.ctx, t, o)) throw Fail("transcript challenge");
    if (o[0] >= GL_P || o[1] >= GL_P || o[2] >= GL_P) throw Fail("non-canonical challenge");
    return ext3{o[0], o[1], o[2]};
  }
  uint64_t index(uint64_t n) {
    uint64_t o;
    if (tr.index(tr.ctx, T_QUERY, n, &o)) throw Fail("transcript index");
    if (o >= n) throw Fail("index out of range");
    return o;
  }
};

// Device ext3 buffer.
// Device ext3 buffer; sec = secret-derived (scrubbed at free, R-SC3), else
// public data (claim points, challenges, eq and weight tables).
inline double g_peak_used_mib = 0;  // max device use seen at a large DBuf alloc
// This process's own DBuf bytes (other tenants of the GPU not counted), and
// the secret bytes scrubbed at release.
inline unsigned long long g_dbuf_live = 0, g_dbuf_peak = 0, g_dbuf_sec_scrubbed = 0;
// Free small DBuf blocks of the running API call, by byte size. A block enters
// with an event recorded on the legacy stream after its last use (and after the
// scrub of a secret block); a reuse waits on that event on the legacy stream,
// which orders every blocking-stream kernel that follows. No DBuf is touched on
// a non-blocking stream. Secret blocks are zeroed before they enter; the guard
// drains the cache at the end of the call.
struct DCEntry {
  void* p;
  cudaEvent_t ev;
  bool zeroed;
};
inline std::mutex g_dcache_mu;
inline std::map<size_t, std::vector<DCEntry>> g_dcache;
inline std::vector<cudaEvent_t> g_dc_ev_free;
inline size_t g_dcache_bytes = 0;
inline unsigned long long g_dcache_hits = 0, g_dcache_zero_checked = 0;
constexpr size_t kDCacheBlock = (size_t)1600 << 20, kDCacheTotal = (size_t)2048 << 20;
constexpr size_t kDCacheRetainBlock = (size_t)64 << 20, kDCacheRetainTotal = (size_t)512 << 20;
constexpr size_t kDCacheBigThresh = (size_t)32 << 20, kDCacheMinFree = (size_t)3072 << 20;
inline int g_dcache_retain_override = -1;  // -1: env/default, 0: drain every call, 1: retain <= 512 MiB
inline int g_dcache_poison_override = -2;  // -2: env, -1: off, 0..255: poison byte on hit

// Persistent pinned staging ring for small/medium c2p H2D/D2H transfers.
constexpr size_t kC2pPinBytes = (size_t)2 << 20;
inline std::mutex g_c2p_pin_mu;
inline uint8_t* g_c2p_pin = nullptr;
inline size_t g_c2p_pin_off = 0;
inline bool g_c2p_pin_hooked = false;
inline void c2p_pin_at_exit() {
  std::lock_guard<std::mutex> lk(g_c2p_pin_mu);
  if (g_c2p_pin) {
    c2p_pin_wipe(g_c2p_pin, kC2pPinBytes);
    (void)cudaFreeHost(g_c2p_pin);
    g_c2p_pin = nullptr;
    g_c2p_pin_off = 0;
  }
}
inline uint8_t* c2p_pin_ensure_locked() {
  if (!g_c2p_pin) {
    if (cudaHostAlloc(reinterpret_cast<void**>(&g_c2p_pin), kC2pPinBytes, cudaHostAllocDefault) != cudaSuccess) {
      (void)cudaGetLastError();
      g_c2p_pin = nullptr;
      return nullptr;
    }
    if (c2p_pin_advise(g_c2p_pin, kC2pPinBytes) != 0) {
      (void)cudaFreeHost(g_c2p_pin);
      g_c2p_pin = nullptr;
      return nullptr;
    }
    if (!g_c2p_pin_hooked) {
      g_c2p_pin_hooked = true;
      (void)atexit(c2p_pin_at_exit);
    }
  }
  return g_c2p_pin;
}
inline void c2p_pin_drain() {
  std::lock_guard<std::mutex> lk(g_c2p_pin_mu);
  if (g_c2p_pin && g_c2p_pin_off > 0) {
    (void)cudaStreamSynchronize(cudaStreamLegacy);
    c2p_pin_wipe(g_c2p_pin, g_c2p_pin_off);
    g_c2p_pin_off = 0;
  }
}
inline void c2p_h2d_pinned(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (a <= kC2pPinBytes) {
    std::lock_guard<std::mutex> lk(g_c2p_pin_mu);
    uint8_t* pin = c2p_pin_ensure_locked();
    if (pin) {
      if (g_c2p_pin_off + a > kC2pPinBytes) {
        CK(cudaStreamSynchronize(cudaStreamLegacy));
        c2p_pin_wipe(pin, g_c2p_pin_off);
        g_c2p_pin_off = 0;
      }
      uint8_t* slot = pin + g_c2p_pin_off;
      memcpy(slot, src, bytes);
      CK(cudaMemcpyAsync(dst, slot, bytes, cudaMemcpyHostToDevice, cudaStreamLegacy));
      g_c2p_pin_off += a;
      return;
    }
  }
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}
inline void c2p_d2h_pinned(void* dst, const void* src, size_t bytes) {
  if (!bytes) return;
  const size_t a = (bytes + 15) & ~(size_t)15;
  if (a <= kC2pPinBytes) {
    std::lock_guard<std::mutex> lk(g_c2p_pin_mu);
    uint8_t* pin = c2p_pin_ensure_locked();
    if (pin) {
      if (g_c2p_pin_off + a > kC2pPinBytes) {
        CK(cudaStreamSynchronize(cudaStreamLegacy));
        c2p_pin_wipe(pin, g_c2p_pin_off);
        g_c2p_pin_off = 0;
      }
      uint8_t* slot = pin + g_c2p_pin_off;
      CK(cudaMemcpyAsync(slot, src, bytes, cudaMemcpyDeviceToHost, cudaStreamLegacy));
      CK(cudaStreamSynchronize(cudaStreamLegacy));
      memcpy(dst, slot, bytes);
      c2p_pin_wipe(pin, g_c2p_pin_off + bytes);
      g_c2p_pin_off = 0;
      return;
    }
  }
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
inline int dcache_poison_active() {
  if (g_dcache_poison_override >= -1) return g_dcache_poison_override;
  static const int env_pz = [] {
    const char* pz = getenv("ZKML_DEVPOOL_POISON");
    if (!pz || !*pz) return -1;
    char* end = nullptr;
    long x = strtol(pz, &end, 16);
    if (end == pz || *end != 0 || x < 0 || x > 255) return -1;
    return (int)x;
  }();
  return env_pz;
}
inline bool dcache_on() {  // ZKML_C2P_DCACHE=0 turns the cache off (A/B gate)
  static const bool on = [] {
    const char* v = getenv("ZKML_C2P_DCACHE");
    return !(v && v[0] == '0');
  }();
  return on;
}
inline bool dcache_retain_eval_env(const char* dc, const char* ret, const char* cb, const char* pm, const char* pz) {
  if (dc && (dc[0] == '0' || strcmp(dc, "call") == 0)) return false;
  if (ret && ret[0] == '0') return false;
  if (cb && cb[0] == '0' && pm && pm[0] == '0' && (!pz || !*pz)) return false;
  return true;
}
// Cross-call retention (bounded <= 512 MiB, <= 64 MiB/block; OFF in Arm I initcheck).
inline bool dcache_retain_on() {
  if (!dcache_on()) return false;
  if (g_dcache_retain_override >= 0) return g_dcache_retain_override != 0;
  static const bool env_on = dcache_retain_eval_env(
      getenv("ZKML_C2P_DCACHE"), getenv("C2P_DCACHE_RETAIN"),
      getenv("ZKML_OZAKI_CUBLAS"), getenv("ZKML_OZAKI_POOL_MIB"), getenv("ZKML_DEVPOOL_POISON"));
  return env_on;
}
inline void* dcache_take(size_t bytes) {
  if (bytes > kDCacheBlock) return nullptr;
  DCEntry e;
  {
    std::lock_guard<std::mutex> lk(g_dcache_mu);
    auto it = g_dcache.find(bytes);
    if (it == g_dcache.end() || it->second.empty()) return nullptr;
    e = it->second.back();
    it->second.pop_back();
    g_dcache_bytes -= bytes;
    g_dcache_hits++;
  }
  if (cudaStreamWaitEvent(cudaStreamLegacy, e.ev, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaDeviceSynchronize();  // fallback: nothing can still use the block
  }
  if (e.zeroed && g_scrub_audit) {  // gate: a reused secret block reads all zero
    scrub_audit(e.p, bytes);
    g_dcache_zero_checked++;
  }
  // G-4: Arm P poison-fill on dcache hit so uninitialized reads cannot hide behind zero-fill.
  const int pz = dcache_poison_active();
  if (pz >= 0) {
#ifdef ZKML_DEVPOOL_H
    const cudaError_t pe = zkml_real_memset_async(e.p, pz, bytes, cudaStreamLegacy);
#else
    const cudaError_t pe = cudaMemsetAsync(e.p, pz, bytes, cudaStreamLegacy);
#endif
    if (pe != cudaSuccess) {
      dreg_del(e.p);
      (void)cudaFree(e.p);
      {
        std::lock_guard<std::mutex> lk(g_dcache_mu);
        g_dc_ev_free.push_back(e.ev);
      }
      CK(pe);
    }
  }
  std::lock_guard<std::mutex> lk(g_dcache_mu);
  g_dc_ev_free.push_back(e.ev);
  return e.p;
}
inline bool dcache_put(void* p, size_t bytes, bool zeroed) {
  if (bytes > kDCacheBlock || !dcache_on()) return false;
  if (bytes > kDCacheBigThresh) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < kDCacheMinFree) {
      (void)cudaGetLastError();
      return false;
    }
  }
  cudaEvent_t ev = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_dcache_mu);
    if (g_dcache_bytes + bytes > kDCacheTotal) return false;
    if (!g_dc_ev_free.empty()) {
      ev = g_dc_ev_free.back();
      g_dc_ev_free.pop_back();
    }
  }
  if (!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaEventRecord(ev, cudaStreamLegacy) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaEventDestroy(ev);
    return false;
  }
  std::lock_guard<std::mutex> lk(g_dcache_mu);
  g_dcache[bytes].push_back(DCEntry{p, ev, zeroed});
  g_dcache_bytes += bytes;
  return true;
}
// G-2: cap cross-call dcache retention to <= 512 MiB total and <= 64 MiB per block.
inline void dcache_trim_retain() {
  std::vector<DCEntry> drop;
  {
    std::lock_guard<std::mutex> lk(g_dcache_mu);
    for (auto it = g_dcache.begin(); it != g_dcache.end();) {
      if (it->first > kDCacheRetainBlock) {
        for (auto& e : it->second) {
          g_dcache_bytes -= std::min(g_dcache_bytes, it->first);
          drop.push_back(e);
        }
        it = g_dcache.erase(it);
      } else {
        ++it;
      }
    }
    while (g_dcache_bytes > kDCacheRetainTotal && !g_dcache.empty()) {
      auto it = std::prev(g_dcache.end());
      if (it->second.empty()) {
        g_dcache.erase(it);
        continue;
      }
      drop.push_back(it->second.back());
      it->second.pop_back();
      g_dcache_bytes -= std::min(g_dcache_bytes, it->first);
      if (it->second.empty()) g_dcache.erase(it);
    }
  }
  for (auto& e : drop) {
    dreg_del(e.p);
#ifdef ZKML_DEVPOOL_H
    if (e.zeroed) (void)zkml_pool_free_scrubbed_c(e.p, ZKML_POOL_SITE, cudaStreamLegacy);
    else cudaFree(e.p);
#else
    cudaFree(e.p);
#endif
    (void)cudaEventDestroy(e.ev);
  }
}
inline size_t dcache_bytes() {
  size_t b = 0;
  {
    std::lock_guard<std::mutex> lk(g_dcache_mu);
    b = g_dcache_bytes;
  }
  return b + ntt_cache_bytes() + open_scratch_bytes();
}
inline void dcache_drain() {
  c2p_pin_drain();
  ntt_cache_clear();
  open_scratch_clear();
  std::map<size_t, std::vector<DCEntry>> drop;
  std::vector<cudaEvent_t> evs;
  {
    std::lock_guard<std::mutex> lk(g_dcache_mu);
    drop.swap(g_dcache);
    evs.swap(g_dc_ev_free);
    g_dcache_bytes = 0;
  }
  for (auto& kv : drop)
    for (auto& e : kv.second) {
      dreg_del(e.p);
#ifdef ZKML_DEVPOOL_H
      if (e.zeroed) (void)zkml_pool_free_scrubbed_c(e.p, ZKML_POOL_SITE, cudaStreamLegacy);
      else cudaFree(e.p);  // implicit sync: the block is idle
#else
      cudaFree(e.p);  // implicit sync: the block is idle
#endif
      (void)cudaEventDestroy(e.ev);
    }
  for (auto ev : evs) (void)cudaEventDestroy(ev);
}
// DevBuf (engine) frees the cache and retries once when its cudaMalloc fails.
inline const int g_oom_hook_init = (g_on_oom = &dcache_drain, 0);
#ifdef ZKML_DEVPOOL_H
inline const int g_dcache_devpool_trim_reg = (zkml_devpool_register_trim_cb(&dcache_drain), 0);
#endif
struct DBuf {
  ext3* p = nullptr;
  size_t n = 0;
  bool sec = true;
  DBuf() = default;
  explicit DBuf(size_t k, bool secret = true) : n(k), sec(secret) {
    const size_t bytes = std::max<size_t>(1, k) * sizeof(ext3);
    void* hit = dcache_take(bytes);
    if (!hit && bytes >= ((size_t)256 << 20)) {
      size_t cur = 0;
      { std::lock_guard<std::mutex> lk(g_dcache_mu); cur = g_dcache_bytes; }
      if (cur > 0) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr < bytes + kDCacheMinFree) dcache_drain();
        else (void)cudaGetLastError();
      }
    }
    cudaError_t e = hit ? (p = static_cast<ext3*>(hit), cudaSuccess) : cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {  // free the cached blocks and retry once
      (void)cudaGetLastError();
      dcache_drain();
      p = nullptr;
      e = cudaMalloc(&p, bytes);
    }
    if (e == cudaSuccess && !hit) dreg_add(p, bytes);
    if (e != cudaSuccess) {  // the failing request and the device state, for the memory trace
      size_t fr = 0, tot = 0;
      (void)cudaGetLastError();
      (void)cudaMemGetInfo(&fr, &tot);
      fprintf(stderr, "C2P_OOM DBuf %zu ext3 = %.1f MiB, free %.1f MiB of %.1f\n", k, k * 24.0 / 1048576,
              fr / 1048576.0, tot / 1048576.0);
      CK(e);
    }
    g_dbuf_live += std::max<size_t>(1, k) * sizeof(ext3);
    const bool new_peak = g_dbuf_live > g_dbuf_peak;
    if (new_peak) g_dbuf_peak = g_dbuf_live;
    if (new_peak && k >= ((size_t)1 << 20)) {
      size_t fr = 0, tot = 0;
      if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) g_peak_used_mib = std::max(g_peak_used_mib, (tot - fr) / 1048576.0);
    }
  }
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  DBuf(DBuf&& o) noexcept : p(o.p), n(o.n), sec(o.sec) { o.p = nullptr; o.n = 0; }
  void release() {
    if (!p) return;
    const size_t b = std::max<size_t>(1, n) * sizeof(ext3);
    if (sec) {
      const bool zeroed = scrub_only(p, b);
      g_dbuf_sec_scrubbed += b;
      if (!zeroed || !dcache_put(p, b, true)) {
        dreg_del(p);
#ifdef ZKML_DEVPOOL_H
        if (zeroed) (void)zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, cudaStreamLegacy);
        else cudaFree(p);
#else
        cudaFree(p);
#endif
      }
    } else if (!dcache_put(p, b, false)) {
      dreg_del(p);
      cudaFree(p);
    }
    g_dbuf_live -= std::min<unsigned long long>(g_dbuf_live, b);
    p = nullptr; n = 0;
  }
  DBuf& operator=(DBuf&& o) noexcept {
    release();
    p = o.p; n = o.n; sec = o.sec; o.p = nullptr; o.n = 0;
    return *this;
  }
  ~DBuf() { release(); }
  void zero() { CK(cudaMemsetAsync(p, 0, n * sizeof(ext3), cudaStreamLegacy)); }
  std::vector<ext3> host(size_t k) const {
    std::vector<ext3> h(k);
    if (k) CK(cudaMemcpy(h.data(), p, k * sizeof(ext3), cudaMemcpyDeviceToHost));
    return h;
  }
};

inline std::vector<ext3>& host_sum3_buf() {
  static thread_local std::vector<ext3> h;
  return h;
}

inline ext3 host_sum(const DBuf& part, unsigned nb, int slot) {
  std::vector<ext3> h(3 * (size_t)nb);
  struct Wipe {
    ext3* p;
    size_t b;
    ~Wipe() { if (p && b) c2p_pin_wipe(p, b); }
  } wipe{h.data(), h.size() * sizeof(ext3)};
  c2p_d2h_pinned(h.data(), part.p, h.size() * sizeof(ext3));
  ext3 s = c2p::e3_zero();
  for (unsigned b = 0; b < nb; b++) s = c2p::e3_add(s, h[3 * (size_t)b + slot]);
  return s;
}

// Single D2H copy of all 3 round slots (replaces 3x host_sum copies per round).
inline void host_sum3(const DBuf& part, unsigned nb, ext3 s[3]) {
  auto& h = host_sum3_buf();
  const size_t n = 3 * (size_t)nb;
  if (h.size() < n) h.resize(n);
  // Secret block partials: RAII wipe covers normal return and CK throw paths.
  struct Wipe {
    ext3* p;
    size_t b;
    ~Wipe() { if (p && b) c2p_pin_wipe(p, b); }
  } wipe{h.data(), n * sizeof(ext3)};
  c2p_d2h_pinned(h.data(), part.p, n * sizeof(ext3));
  ext3 s0 = c2p::e3_zero(), s1 = c2p::e3_zero(), s2 = c2p::e3_zero();
  for (unsigned b = 0; b < nb; b++) {
    s0 = c2p::e3_add(s0, h[3 * (size_t)b + 0]);
    s1 = c2p::e3_add(s1, h[3 * (size_t)b + 1]);
    s2 = c2p::e3_add(s2, h[3 * (size_t)b + 2]);
  }
  s[0] = s0; s[1] = s1; s[2] = s2;
}

inline unsigned red_blocks(size_t n) { return (unsigned)std::min<size_t>(1024, std::max<size_t>(1, (n + 255) / 256)); }

// s(0), s(1), s(2) of sum a b over pairs.
inline void round_poly(const DBuf& a, const DBuf& b, size_t n, DBuf& part, ext3 s[3]) {
  const unsigned nb = red_blocks(n / 2);
  c2p::k_round<<<nb, c2p::RED_THREADS>>>(a.p, b.p, n / 2, part.p);
  CK(cudaGetLastError());
  host_sum3(part, nb, s);
}

inline ext3 dot(const DBuf& a, const DBuf& b, size_t n, DBuf& part) {
  const unsigned nb = red_blocks(n);
  c2p::k_dot<<<nb, c2p::RED_THREADS>>>(a.p, b.p, n, part.p);
  CK(cudaGetLastError());
  return host_sum(part, nb, 0);
}

inline DBuf fold(const DBuf& a, size_t n, ext3 r) {
  DBuf o(n / 2, a.sec);
  c2p::k_fold<<<blocks(n / 2), 256>>>(a.p, n / 2, r, o.p);
  CK(cudaGetLastError());
  return o;
}

inline DBuf upload_e(const std::vector<ext3>& v) {  // public values only
  DBuf d(v.size(), false);
  if (!v.empty()) c2p_h2d_pinned(d.p, v.data(), v.size() * sizeof(ext3));
  return d;
}

// w[i] += sum_k c_k y_k^i, y_k in GF(p), i < n. For n = 2^L >= 4: i =
// i_lo + 2^A i_hi, tables c_k y_k^i_lo and y_k^(2^A i_hi), lazy sums.
inline void add_pow_base(DBuf& w, size_t n, const std::vector<uint64_t>& y, const std::vector<ext3>& c) {
  if (y.empty()) return;
  int L = 0;
  while (((size_t)1 << L) < n) L++;
  DBuf dc = upload_e(c);
  uint64_t* dy = up(y);
  uint64_t* dyA = nullptr;
  uint64_t* Ht = nullptr;
  const int nq = (int)y.size();
  if (((size_t)1 << L) != n || L < 2) {
    const size_t thr = (n + c2p::POW_CH - 1) / c2p::POW_CH;
    c2p::k_addpow_base<<<blocks(thr), 256>>>(w.p, n, dy, dc.p, nq);
  } else {
    int A = std::min(L - 2, 12);
    if (L - A > 17) A = L - 17;  // grid.y <= 2^15
    const int B = L - A;
    std::vector<uint64_t> yA(y.size());
    for (size_t k = 0; k < y.size(); k++) yA[k] = c2p::h_pow(y[k], 1ull << A);
    dyA = up(yA);
    DBuf Lt((size_t)nq << A, false);
    CK(cudaMalloc(&Ht, ((size_t)nq << B) * 8));
    c2p::k_pow_tabs<<<blocks(((size_t)nq << A) + ((size_t)nq << B)), 256>>>(dy, dyA, dc.p, nq, A, B, Lt.p, Ht);
    CK(cudaGetLastError());
    const dim3 grid((unsigned)((((size_t)1 << A) + c2p::PM_T - 1) / c2p::PM_T), (unsigned)(((size_t)1 << B) / c2p::PM_RH));
    c2p::k_addpow_mm<<<grid, c2p::PM_T>>>(w.p, Lt.p, Ht, nq, A, B);
    CK(cudaGetLastError());
  }
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  if (Ht) cudaFree(Ht);
  if (dyA) cudaFree(dyA);
  cudaFree(dy);
}

// eq table out[x] = scale prod_b (x_b ? r_b : 1 - r_b), bit 0 first; from
// 2 half tables when 2^nv is large (1 product per entry).
inline void eq_table(const std::vector<ext3>& r, ext3 scale, ext3* out) {
  const int nv = (int)r.size();
  DBuf dr = upload_e(r);
  if (nv <= 12) {
    c2p::k_eq<<<blocks((size_t)1 << nv), 256>>>(dr.p, nv, scale, out);
    CK(cudaGetLastError());
    return;
  }
  const int A = nv / 2;
  DBuf lo((size_t)1 << A, false), hi((size_t)1 << (nv - A), false);
  c2p::k_eq<<<blocks(lo.n), 256>>>(dr.p, A, scale, lo.p);
  c2p::k_eq<<<blocks(hi.n), 256>>>(dr.p + A, nv - A, c2p::e3_one(), hi.p);
  c2p::k_eq_tensor<<<blocks((size_t)1 << nv), 256>>>(lo.p, hi.p, A, (size_t)1 << nv, out);
  CK(cudaGetLastError());
}

// Tables of 1 sum-check of sum f w in ping-pong buffers: f secret (scrubbed
// at free), w public. Level 0 may read f from base rows. sp: the pending
// round polynomial of the current level (from a fused fold).
struct SumTab {
  DBuf f[2], w[2];
  int c = 0;
  size_t len = 0;
  const uint64_t* base = nullptr;
  bool have = false;
  ext3 sp[3];
  const void* fp() const { return base ? static_cast<const void*>(base) : static_cast<const void*>(f[c].p); }
};

inline void tab_round(SumTab& t, DBuf& part, ext3 s[3]) {
  if (t.have) {
    for (int k = 0; k < 3; k++) s[k] = t.sp[k];
    return;
  }
  const unsigned nb = red_blocks(t.len / 2);
  if (t.base) c2p::k_round_t<true><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, t.len / 2, part.p);
  else c2p::k_round_t<false><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, t.len / 2, part.p);
  CK(cudaGetLastError());
  host_sum3(part, nb, s);
}

inline ext3 tab_dot(const SumTab& t, DBuf& part) {
  const unsigned nb = red_blocks(t.len);
  if (t.base) c2p::k_dot_t<true><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, t.len, part.p);
  else c2p::k_dot_t<false><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, t.len, part.p);
  CK(cudaGetLastError());
  return host_sum(part, nb, 0);
}

constexpr size_t TAB_FREE_MIN = (size_t)1 << 22;  // ext3 cells (100 MB)
inline size_t g_tab_free_min = TAB_FREE_MIN;  // gate knob (tabfree)
// Levels released after a fold; f levels (secret) whose release did not
// scrub exactly their bytes (gate tabfree: must stay 0).
inline unsigned long long g_tab_rel = 0, g_tab_rel_f_bytes = 0, g_tab_scrub_miss = 0;

// Release 1 old level: f (secret) must scrub all its bytes.
inline void tab_release(DBuf& b, bool f_level) {
  const unsigned long long s0 = g_dbuf_sec_scrubbed, bytes = (unsigned long long)b.n * sizeof(ext3);
  b = DBuf();
  g_tab_rel++;
  if (!f_level) return;
  g_tab_rel_f_bytes += bytes;
  if (g_dbuf_sec_scrubbed - s0 != bytes) g_tab_scrub_miss++;
}

// Fold the current level by r into the other buffers; with poly (the next
// round exists: folded length >= 2), also its round polynomial.
inline void tab_fold(SumTab& t, ext3 r, bool poly, DBuf& part) {
  const size_t h = t.len / 2;
  const int o = 1 - t.c;
  if (t.f[o].n < h) t.f[o] = DBuf(h, true);
  if (t.w[o].n < h) t.w[o] = DBuf(h, false);
  if (h >= 2) {
    const unsigned nb = red_blocks(h / 2);
    if (t.base)
      c2p::k_fold_round<true><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, h / 2, r, poly ? 1 : 0, t.f[o].p,
                                                        t.w[o].p, part.p);
    else
      c2p::k_fold_round<false><<<nb, c2p::RED_THREADS>>>(t.fp(), t.w[t.c].p, h / 2, r, poly ? 1 : 0, t.f[o].p,
                                                         t.w[o].p, part.p);
    CK(cudaGetLastError());
    if (poly) host_sum3(part, nb, t.sp);
  } else {
    if (poly) throw Fail("fold: no next round at length 1");
    if (t.base) c2p::k_fold_t<true><<<1, 32>>>(t.fp(), t.w[t.c].p, h, r, t.f[o].p, t.w[o].p);
    else c2p::k_fold_t<false><<<1, 32>>>(t.fp(), t.w[t.c].p, h, r, t.f[o].p, t.w[o].p);
    CK(cudaGetLastError());
  }
  t.have = poly;
  t.base = nullptr;
  // Free the old large level (scrubbed): it is not reused, the next one is half.
  if (t.f[t.c].n >= g_tab_free_min) tab_release(t.f[t.c], true);
  if (t.w[t.c].n >= g_tab_free_min) tab_release(t.w[t.c], false);
  t.c = o;
  t.len = h;
}

// The current f values (len of them).
inline std::vector<ext3> tab_host(const SumTab& t) {
  if (!t.base) return t.f[t.c].host(t.len);
  std::vector<uint64_t> b(t.len);
  CK(cudaMemcpy(b.data(), t.base, t.len * 8, cudaMemcpyDeviceToHost));
  std::vector<ext3> e(t.len);
  for (size_t i = 0; i < t.len; i++) e[i] = ext3{b[i], 0, 0};
  return e;
}

inline uint64_t gl_point(uint32_t d, uint64_t q) {
  return fasr::gl_mul(sigma_of((int)d), h_pow(root_of((int)d), bitrev((size_t)q, (int)d)));
}

inline std::vector<uint64_t> sorted_unique(std::vector<uint64_t> v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

// Records of the sorted leaves U of a commitment with a stored codeword and
// all tree levels.
inline std::vector<uint8_t> gather_records(const Commit& c, const uint64_t* dcw, const uint32_t* seed, bool salted,
                                           uint32_t salt_oracle, const std::vector<uint64_t>& U) {
  const int dep = c.tree.d;
  const size_t rb = (salted ? 32 : 0) + 8 * (size_t)c.m + 32 * (size_t)dep;
  std::vector<uint8_t> out(U.size() * rb);
  if (U.empty()) return out;
  const uint32_t** dlev;
  CK(cudaMalloc(&dlev, (dep + 1) * sizeof(uint32_t*)));
  CK(cudaMemcpy(dlev, c.tree.lev.data(), (dep + 1) * sizeof(uint32_t*), cudaMemcpyHostToDevice));
  uint64_t* dU = up(U);
  uint8_t* drec;
  CK(cudaMalloc(&drec, out.size()));
  c2p::RecArgs ra{dcw, c.Q, c.m, dep, salted ? 1 : 0, c.layer, salt_oracle, seed, dlev, dU, U.size(), drec, rb};
  c2p::k_rec_gather<<<blocks(U.size(), 128), 128>>>(ra);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out.data(), drec, out.size(), cudaMemcpyDeviceToHost));
  cudaFree(dlev); cudaFree(dU); cudaFree(drec);
  return out;
}

// A committed tail oracle g_i: rows [3 W][len] encoded at the tail rate.
struct TailCommit {
  Commit c;
  uint64_t* dcw = nullptr;
  uint8_t root[32];
  ~TailCommit() {
    scrub_free(dcw, (size_t)c.m * c.Q * 8);
    c.free_all();
  }
};

inline TailCommit* commit_tail(const DBuf& h, size_t nh, const Params& p, const Tail& t, uint32_t round,
                               uint32_t layer, const uint32_t* seed, bool salted) {
  std::unique_ptr<TailCommit> tc(new TailCommit());
  Commit& c = tc->c;
  const int W = 1 << p.fold;
  c.m = 3 * W; c.log_m = -1; c.log_n = -1;
  c.ell = (int)t.msg - (int)p.fold;
  c.loge = (int)p.rate_tail;
  c.salted = salted;
  c.N = (size_t)1 << c.ell; c.Q = c.N << c.loge;
  c.layer = layer; c.oracle = TAIL_ORACLE_BASE + round; c.domain = tail_tree_domain(round, layer);
  c.tree.d = c.ell + c.loge;
  if ((uint32_t)c.tree.d != t.leaf_log) throw Fail("tail leaf_log");
  CK(cudaMalloc(&c.rows, (size_t)c.m * c.N * 8));
  c2p::k_tail_rows<<<blocks(nh), 256>>>(h.p, nh, (int)p.fold, c.rows);
  CK(cudaGetLastError());
  commit_unfused_dev(c, seed, &tc->dcw);
  std::vector<uint32_t> r = c.tree.root();
  memcpy(tc->root, r.data(), 32);
  return tc.release();
}

// Phase log (bench diagnostics): C2P_PHASE <name> <ms> after a device sync.
static int g_phase = 0;
struct Phase {
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void mark(const char* name) {
    if (!g_phase) return;
    CK(cudaDeviceSynchronize());
    const auto now = std::chrono::steady_clock::now();
    size_t fr = 0, tot = 0;
    (void)cudaMemGetInfo(&fr, &tot);
    printf("C2P_PHASE %s %.3f\n", name, std::chrono::duration<double, std::milli>(now - t).count());
    printf("C2P_MEM %s used_MiB %.1f peak_alloc_MiB %.1f own_peak_MiB %.1f\n", name, (tot - fr) / 1048576.0,
           g_peak_used_mib, g_dbuf_peak / 1048576.0);
    g_dbuf_peak = g_dbuf_live;
    g_peak_used_mib = 0;
    fflush(stdout);
    t = now;
  }
};

// Virtual first rounds: -1 auto (a stretch-0 commitment whose GF(p^3)
// tables pass VR_AUTO_BYTES), 0 never, 2 always (tests). Bytes do not change.
// 3 rounds: the first GF(p^3) tables of a 2^31 main are 2^28 (6 GiB each).
static int g_vr = -1;
constexpr size_t VR_AUTO_BYTES = (size_t)4 << 30;
constexpr uint32_t VR_ROUNDS = 3;

inline ext3 e3c(uint64_t bit) { return ext3{bit, 0, 0}; }
inline ext3 eq1(ext3 a, ext3 r) {  // a r + (1 - a)(1 - r)
  const ext3 one = c2p::e3_one();
  return c2p::e3_add(c2p::e3_mul(a, r), c2p::e3_mul(c2p::e3_sub(one, a), c2p::e3_sub(one, r)));
}

// Free-bit layout of claim c of a (log_n, log_m) commitment at fold level b:
// the folded message bits [log_m, log_m + b) enter kfac; with `round`, bit
// vb = log_m + b is the round bit (factors e0, e1). Message bits come first
// in u, so a warp reads consecutive positions.
struct VPlan {
  c2p::VClaim vc;
  std::vector<ext3> zlo, zhi;
  ext3 kfac, e0, e1;
  int vb;
};
inline VPlan vplan(const Claim& c, ext3 g, uint32_t log_n, uint32_t log_m, uint32_t b, const std::vector<ext3>& rf,
                   bool round) {
  VPlan v{};
  const uint32_t ls = c.log_size, vb = log_m + b;
  auto off = [&](uint32_t bit) { return (c.offset >> bit) & 1ull; };
  auto a = [&](uint32_t bit) { return bit < ls ? c.point[bit] : e3c(off(bit)); };
  v.kfac = g;
  for (uint32_t k = 0; k < b; k++) v.kfac = c2p::e3_mul(v.kfac, eq1(a(log_m + k), rf[k]));
  std::vector<uint32_t> fb;
  for (uint32_t bit = round ? vb + 1 : vb; bit < ls; bit++) fb.push_back(bit);
  for (uint32_t bit = 0; bit < std::min(ls, log_m); bit++) fb.push_back(bit);
  v.vc.fixed = 0;
  for (uint32_t bit = ls; bit < log_n; bit++) {
    if (bit >= log_m && bit < vb) continue;
    if (round && bit == vb) continue;
    v.vc.fixed |= off(bit) << bit;
  }
  if (fb.size() > 64) throw Fail("free bits");
  v.vc.nf = (int)fb.size();
  v.vc.L = std::min(v.vc.nf, 10);
  for (size_t k = 0; k < fb.size(); k++) v.vc.fb[k] = (uint8_t)fb[k];
  v.vc.nu = 1ull << fb.size();
  for (size_t k = 0; k < fb.size(); k++) (k < (size_t)v.vc.L ? v.zlo : v.zhi).push_back(c.point[fb[k]]);
  v.vb = (int)vb;
  const ext3 av = a(vb);
  v.e0 = c2p::e3_sub(c2p::e3_one(), av);
  v.e1 = av;
  return v;
}

// W[j len + i] += g eq(z, x) for the cells of 1 claim. From ls >= WT_MIN_LS the
// weight comes from 2 eq tables (1 product per cell instead of ls); C2P_WT=0
// keeps the per-cell chain (A/B and the twin test).
constexpr int WT_MIN_LS = 12;
inline int& g_wt() {
  static int v = -1;
  if (v < 0) { const char* e = getenv("C2P_WT"); v = (e && e[0] == '0') ? 0 : 1; }
  return v;
}
inline void weight_claim(DBuf& W, int log_m, size_t len, uint64_t off, int ls, const ext3* z, ext3 g) {
  if (!g_wt() || ls < WT_MIN_LS) {
    c2p::k_weight_claim<<<blocks((size_t)1 << ls), 256>>>(W.p, log_m, len, off, ls, z, g);
    CK(cudaGetLastError());
    return;
  }
  const int A = ls / 2;
  DBuf lo((size_t)1 << A, false), hi((size_t)1 << (ls - A), false);
  c2p::k_eq<<<blocks(lo.n), 256>>>(z, A, c2p::e3_one(), lo.p);
  c2p::k_eq<<<blocks(hi.n), 256>>>(z + A, ls - A, g, hi.p);
  c2p::k_weight_claim_t<<<blocks((size_t)1 << ls), 256>>>(W.p, log_m, len, off, ls, A, lo.p, hi.p);
  CK(cudaGetLastError());
}

inline void vtables(const VPlan& v, DBuf& tlo, DBuf& thi) {
  DBuf zl = upload_e(v.zlo), zh = upload_e(v.zhi);
  tlo = DBuf((size_t)1 << v.zlo.size(), false);
  thi = DBuf((size_t)1 << v.zhi.size(), false);
  c2p::k_eq<<<blocks(tlo.n), 256>>>(zl.p, (int)v.zlo.size(), c2p::e3_one(), tlo.p);
  c2p::k_eq<<<blocks(thi.n), 256>>>(zh.p, (int)v.zhi.size(), v.kfac, thi.p);
  CK(cudaGetLastError());
}

// s(0), s(1), s(2) of 1 claim of a virtual commitment at its own round b < VR_ROUNDS
// (the per-claim path: 1 launch and 3 read-backs per claim; C2P_VB=0 and the twin test).
inline void vround_one(const GCommit& g, const Claim& cl, ext3 coef, uint32_t b, const std::vector<ext3>& rf,
                       DBuf& part, ext3 s[3]) {
  VPlan v = vplan(cl, coef, g.log_n, g.log_m, b, rf, true);
  DBuf tlo, thi;
  vtables(v, tlo, thi);
  const unsigned nb = red_blocks(v.vc.nu);
  const ext3 r0 = b > 0 ? rf[0] : c2p::e3_zero(), r1 = b > 1 ? rf[1] : c2p::e3_zero();
  c2p::k_vround<<<nb, c2p::RED_THREADS>>>(g.c.rows, g.c.N, (int)g.log_m, (int)b, r0, r1, v.vc, v.vb, v.e0, v.e1,
                                          thi.p, tlo.p, part.p);
  CK(cudaGetLastError());
  ext3 loc[3];
  host_sum3(part, nb, loc);
  for (int k = 0; k < 3; k++) s[k] = c2p::e3_add(s[k], loc[k]);
}

inline int& g_vb() {
  static int v = -1;
  if (v < 0) { const char* e = getenv("C2P_VB"); v = (e && e[0] == '0') ? 0 : 1; }
  return v;
}

// ZKML_C2P_VBF=1: weight and fold out of the cell loop (k_vround_bf,
// k_f3_round_l); unset keeps k_vround_b and k_f3_round. Bytes do not change.
inline int& g_vbf() {
  static int v = -1;
  if (v < 0) {
    if (getenv("C2P_VBF")) throw Fail("C2P_VBF was renamed ZKML_C2P_VBF");  // no silent off arm
    const char* e = getenv("ZKML_C2P_VBF");
    v = (e && e[0] == '1') ? 1 : 0;
  }
  return v;
}
// Device counter of the blocks that take the factored branch (tests set it).
inline unsigned long long*& g_vbf_dblk() {
  static unsigned long long* p = nullptr;
  return p;
}
inline uint64_t& g_vbf_n() {  // factored launches (the twin test reads it)
  static uint64_t n = 0;
  return n;
}
// Compute capability major of the current device (cached).
inline int cc_major() {
  static int m = -1;
  if (m < 0) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev));
  }
  return m;
}

// Blocks of 1 claim on the factored path: a power of 2 in [2^(L-8), 1024]
// with at least 8 u per thread where the claim allows (stride % 2^L == 0).
inline unsigned vbf_blocks(uint64_t nu, int L) {
  unsigned p = 1;
  while (p < 1024 && (uint64_t)p * 2048 < nu) p <<= 1;
  return std::max(p, L > 8 ? 1u << (L - 8) : 1u);
}

// The free bits of a claim as at most 4 ascending runs (u bit k -> coordinate bit fb[k]).
inline bool vruns(const c2p::VClaim& vc, c2p::VDesc& d) {
  d.nrun = 0;
  int k = 0;
  while (k < vc.nf) {
    if (d.nrun == 4) return false;
    int e = k + 1;
    while (e < vc.nf && vc.fb[e] == vc.fb[e - 1] + 1) e++;
    d.us[d.nrun] = (uint8_t)k; d.len[d.nrun] = (uint8_t)(e - k); d.cs[d.nrun] = vc.fb[k];
    d.nrun++;
    k = e;
  }
  return true;
}

// Host staging of metadata arrays: 1 device buffer, 16-byte aligned parts.
struct MetaPack {
  std::vector<uint8_t> h;
  size_t add(const void* p, size_t bytes) {
    const size_t at = (h.size() + 15) & ~(size_t)15;
    h.resize(at + bytes);
    if (bytes) memcpy(h.data() + at, p, bytes);
    return at;
  }
};

// ---- linear-claim term scatter (ZB-04): the terms of 1 opening, 1 launch.
// A term is an aligned sub-cube of table widx with its point and coefficient
// (gamma power included). All values are public (claims), no secret index.
struct LinIn {
  uint32_t widx;
  uint64_t off;
  uint32_t ls;
  size_t zoff;  // first point coordinate in the caller's zpool
  ext3 coef;
};
struct LinPlan {
  std::vector<c2p::LinSeg> segs;
  std::vector<c2p::LinTermD> terms;
  std::vector<uint32_t> chain;
  std::vector<uint64_t> cum;  // cum[s] = cells before segment s; back() = total
};
// Cut the cells covered by the terms into segments of constant cover (a
// stack sweep over the sorted terms). Terms that are neither nested nor
// disjoint are refused by name.
inline LinPlan lin_plan(const std::vector<LinIn>& in, size_t nw) {
  LinPlan p;
  std::vector<std::vector<size_t>> byw(nw);
  for (size_t i = 0; i < in.size(); i++) {
    if (in[i].widx >= nw) throw Fail("lin scatter: table index");
    if (in[i].ls > 62 || (in[i].off & ((1ull << in[i].ls) - 1))) throw Fail("lin scatter: term not aligned");
    byw[in[i].widx].push_back(i);
  }
  for (size_t w = 0; w < nw; w++) {
    auto& v = byw[w];
    std::stable_sort(v.begin(), v.end(), [&](size_t a, size_t b) {
      return in[a].off != in[b].off ? in[a].off < in[b].off : in[a].ls > in[b].ls;
    });
    const uint32_t t0 = (uint32_t)p.terms.size();
    for (size_t i : v) {
      if (in[i].zoff > 0xffffffffull) throw Fail("lin scatter: zpool over 2^32");
      p.terms.push_back(c2p::LinTermD{in[i].off, in[i].ls, (uint32_t)in[i].zoff, in[i].coef});
    }
    std::vector<uint64_t> bs;
    for (size_t k = 0; k < v.size(); k++) {
      bs.push_back(p.terms[t0 + k].off);
      bs.push_back(p.terms[t0 + k].off + (1ull << p.terms[t0 + k].ls));
    }
    std::sort(bs.begin(), bs.end());
    bs.erase(std::unique(bs.begin(), bs.end()), bs.end());
    std::vector<uint32_t> st;  // open terms, outer to inner
    size_t nx = 0;
    auto tend = [&](uint32_t t) { return p.terms[t].off + (1ull << p.terms[t].ls); };
    for (size_t bi = 0; bi < bs.size(); bi++) {
      const uint64_t b = bs[bi];
      while (!st.empty() && tend(st.back()) <= b) st.pop_back();
      while (nx < v.size() && p.terms[t0 + nx].off == b) {
        const uint32_t t = t0 + (uint32_t)nx++;
        if (!st.empty() && tend(t) > tend(st.back())) throw Fail("lin scatter: terms neither nested nor disjoint");
        st.push_back(t);
      }
      if (st.empty() || bi + 1 == bs.size()) continue;
      c2p::LinSeg s{};
      s.cell0 = b; s.ncell = bs[bi + 1] - b; s.widx = (uint32_t)w;
      s.chain0 = (uint32_t)p.chain.size(); s.nchain = (uint32_t)st.size();
      p.chain.insert(p.chain.end(), st.begin(), st.end());
      p.segs.push_back(s);
    }
  }
  p.cum.assign(1, 0);
  for (auto& s : p.segs) p.cum.push_back(p.cum.back() + s.ncell);
  return p;
}
inline unsigned long long& g_linsc_launches() { static unsigned long long n = 0; return n; }
inline unsigned long long& g_linsc_terms() { static unsigned long long n = 0; return n; }
// 1 launch for every table of the opening: W[widx] += sum of its terms.
inline void lin_scatter(const std::vector<c2p::LinWd>& ws, const std::vector<LinIn>& in,
                        const std::vector<ext3>& zpool) {
  if (in.empty()) return;
  const LinPlan p = lin_plan(in, ws.size());
  const uint64_t total = p.cum.back();
  if (p.segs.empty() || total == 0) throw Fail("lin scatter: no cells");
  MetaPack mp;
  const size_t o_sg = mp.add(p.segs.data(), p.segs.size() * sizeof(c2p::LinSeg));
  const size_t o_cu = mp.add(p.cum.data(), p.cum.size() * 8);
  const size_t o_tm = mp.add(p.terms.data(), p.terms.size() * sizeof(c2p::LinTermD));
  const size_t o_ch = mp.add(p.chain.data(), p.chain.size() * 4);
  const size_t o_ws = mp.add(ws.data(), ws.size() * sizeof(c2p::LinWd));
  const size_t o_zp = mp.add(zpool.data(), zpool.size() * sizeof(ext3));
  mp.h.resize((mp.h.size() + 23) / 24 * 24);
  DBuf meta(mp.h.size() / 24, false);
  c2p_h2d_pinned(meta.p, mp.h.data(), mp.h.size());
  const uint8_t* mb = reinterpret_cast<const uint8_t*>(meta.p);
  const unsigned nb = (unsigned)std::min<uint64_t>((total + 255) / 256, (uint64_t)1 << 24);
  c2p::k_lin_scatter<<<nb, 256>>>(reinterpret_cast<const c2p::LinSeg*>(mb + o_sg),
                                  reinterpret_cast<const uint64_t*>(mb + o_cu), (uint32_t)p.segs.size(),
                                  reinterpret_cast<const c2p::LinTermD*>(mb + o_tm),
                                  reinterpret_cast<const uint32_t*>(mb + o_ch),
                                  reinterpret_cast<const c2p::LinWd*>(mb + o_ws),
                                  reinterpret_cast<const ext3*>(mb + o_zp), total);
  CK(cudaGetLastError());
  g_linsc_launches()++;
  g_linsc_terms() += in.size();
  fprintf(stderr, "[C2P-LINSC] scatter launches=1 tables=%zu terms=%zu segs=%zu cells=%llu\n", ws.size(), in.size(),
          p.segs.size(), (unsigned long long)total);
}

// s(0), s(1), s(2) of a virtual commitment at its own round b < VR_ROUNDS.
// Batched: claims go to the device in chunks, 1 launch per stage and 1 read-back of
// 72 B per chunk. Field sums are exact, so the values equal the per-claim path.
inline void vround(const GCommit& g, const std::vector<Claim>& cs, const std::vector<ext3>& coef, uint32_t b,
                   const std::vector<ext3>& rf, DBuf& part, ext3 s[3]) {
  for (int k = 0; k < 3; k++) s[k] = c2p::e3_zero();
  if (!g_vb()) {
    for (size_t i = 0; i < cs.size(); i++) vround_one(g, cs[i], coef[i], b, rf, part, s);
    return;
  }
  constexpr size_t BLK_CAP = 1 << 16, TAB_CAP = (size_t)1 << 22;
  const ext3 r0 = b > 0 ? rf[0] : c2p::e3_zero(), r1 = b > 1 ? rf[1] : c2p::e3_zero();
  size_t i = 0;
  while (i < cs.size()) {
    std::vector<c2p::VDesc> ds;
    std::vector<c2p::TJob> jobs;
    std::vector<uint32_t> bclaim, bjob;
    std::vector<ext3> zpool;
    size_t tabn = 0;
    for (; i < cs.size(); i++) {
      VPlan v = vplan(cs[i], coef[i], g.log_n, g.log_m, b, rf, true);
      c2p::VDesc d{};
      d.fixed = v.vc.fixed; d.nu = v.vc.nu; d.L = v.vc.L; d.vb = v.vb; d.e0 = v.e0; d.e1 = v.e1;
      if (!vruns(v.vc, d)) {  // more than 4 runs: the per-claim path
        vround_one(g, cs[i], coef[i], b, rf, part, s);
        continue;
      }
      const unsigned nb = g_vbf() ? vbf_blocks(d.nu, d.L) : red_blocks(d.nu);
      const size_t nlo = (size_t)1 << v.zlo.size(), nhi = (size_t)1 << v.zhi.size();
      if (!ds.empty() && (bclaim.size() + nb > BLK_CAP || tabn + nlo + nhi > TAB_CAP)) break;
      d.tlo = (uint32_t)tabn; d.thi = (uint32_t)(tabn + nlo); d.blk0 = (uint32_t)bclaim.size(); d.nb = nb;
      const uint32_t id = (uint32_t)ds.size();
      jobs.push_back(c2p::TJob{(uint32_t)zpool.size(), (uint32_t)v.zlo.size(), d.tlo, (uint32_t)bjob.size(), c2p::e3_one()});
      zpool.insert(zpool.end(), v.zlo.begin(), v.zlo.end());
      for (size_t k = 0; k < (nlo + 255) / 256; k++) bjob.push_back((uint32_t)jobs.size() - 1);
      jobs.push_back(c2p::TJob{(uint32_t)zpool.size(), (uint32_t)v.zhi.size(), d.thi, (uint32_t)bjob.size(), v.kfac});
      zpool.insert(zpool.end(), v.zhi.begin(), v.zhi.end());
      for (size_t k = 0; k < (nhi + 255) / 256; k++) bjob.push_back((uint32_t)jobs.size() - 1);
      for (unsigned k = 0; k < nb; k++) bclaim.push_back(id);
      tabn += nlo + nhi;
      ds.push_back(d);
    }
    if (ds.empty()) continue;
    MetaPack mp;
    const size_t o_ds = mp.add(ds.data(), ds.size() * sizeof(c2p::VDesc));
    const size_t o_jb = mp.add(jobs.data(), jobs.size() * sizeof(c2p::TJob));
    const size_t o_bc = mp.add(bclaim.data(), bclaim.size() * 4);
    const size_t o_bj = mp.add(bjob.data(), bjob.size() * 4);
    const size_t o_zp = mp.add(zpool.data(), zpool.size() * sizeof(ext3));
    mp.h.resize((mp.h.size() + 23) / 24 * 24);
    DBuf meta(mp.h.size() / 24, false);
    c2p_h2d_pinned(meta.p, mp.h.data(), mp.h.size());
    uint8_t* mb = reinterpret_cast<uint8_t*>(meta.p);
    DBuf pool(tabn, false), prt(3 * bclaim.size(), true), outb(3 * ds.size() + 3, true);
    c2p::k_eq_multi<<<(unsigned)bjob.size(), 256>>>(reinterpret_cast<const c2p::TJob*>(mb + o_jb),
                                                    reinterpret_cast<const uint32_t*>(mb + o_bj),
                                                    reinterpret_cast<const ext3*>(mb + o_zp), pool.p);
    const c2p::VDesc* dsp = reinterpret_cast<const c2p::VDesc*>(mb + o_ds);
    const uint32_t* bcp = reinterpret_cast<const uint32_t*>(mb + o_bc);
    const unsigned nbk = (unsigned)bclaim.size();
    if (g_vbf()) {
      for (const auto& d : ds) {  // 1 lo per thread needs nb x 256 to be a multiple of 2^L
        const uint64_t st = (uint64_t)d.nb * c2p::RED_THREADS;
        if (st & ((1ull << d.L) - 1)) throw Fail("vround: stride not a multiple of 2^L");
        if ((d.nu + st - 1) / st > (1ull << 32) - 1) throw Fail("vround: u160 terms >= 2^32");
      }
      g_vbf_n()++;
      unsigned long long* fc = g_vbf_dblk();
      if (b == 0) c2p::k_vround_bf<0><<<nbk, c2p::RED_THREADS>>>(g.c.rows, g.c.N, (int)g.log_m, r0, r1, dsp, bcp, pool.p, prt.p, fc);
      else if (b == 1) c2p::k_vround_bf<1><<<nbk, c2p::RED_THREADS>>>(g.c.rows, g.c.N, (int)g.log_m, r0, r1, dsp, bcp, pool.p, prt.p, fc);
      else c2p::k_vround_bf<2><<<nbk, c2p::RED_THREADS>>>(g.c.rows, g.c.N, (int)g.log_m, r0, r1, dsp, bcp, pool.p, prt.p, fc);
    } else {
      c2p::k_vround_b<<<nbk, c2p::RED_THREADS>>>(g.c.rows, g.c.N, (int)g.log_m, (int)b, r0, r1, dsp, bcp, pool.p,
                                                 prt.p);
    }
    c2p::k_vround_fin<<<(unsigned)ds.size(), c2p::RED_THREADS>>>(reinterpret_cast<const c2p::VDesc*>(mb + o_ds), prt.p,
                                                                  outb.p);
    c2p::k_vround_sum<<<1, c2p::RED_THREADS>>>(outb.p, ds.size(), outb.p + 3 * ds.size());
    CK(cudaGetLastError());
    ext3 f[3];
    c2p_d2h_pinned(f, outb.p + 3 * ds.size(), sizeof f);
    for (int k = 0; k < 3; k++) s[k] = c2p::e3_add(s[k], f[k]);
  }
  if (g_vbf()) fprintf(stderr, "[C2P-VBF] factored virtual round b=%u claims=%zu\n", b, cs.size());
}

inline unsigned long long& g_vscat_launches() { static unsigned long long n = 0; return n; }
// W[at] += claim weights at fold level VR_ROUNDS. Batched (C2P_VB != 0): claims go
// in chunks, 1 table launch + 1 scatter launch + 1 metadata copy per chunk, no
// allocation per claim; C2P_VB=0 keeps the per-claim path (reference, twin).
inline void vscatter_all(const GCommit& g, const std::vector<Claim>& cs, const std::vector<ext3>& coef,
                         const std::vector<ext3>& rf, DBuf& W, size_t len) {
  auto one = [&](size_t i) {
    VPlan v = vplan(cs[i], coef[i], g.log_n, g.log_m, VR_ROUNDS, rf, false);
    DBuf tlo, thi;
    vtables(v, tlo, thi);
    c2p::k_vscatter<<<blocks(v.vc.nu), 256>>>(W.p, len, (int)g.log_m, (int)VR_ROUNDS, v.vc, thi.p, tlo.p);
    CK(cudaGetLastError());
  };
  if (!g_vb()) {
    for (size_t i = 0; i < cs.size(); i++) one(i);
    return;
  }
  constexpr size_t BLK_CAP = 1 << 16, TAB_CAP = (size_t)1 << 22;
  size_t i = 0;
  while (i < cs.size()) {
    std::vector<c2p::VDesc> ds;
    std::vector<c2p::TJob> jobs;
    std::vector<uint32_t> bclaim, bjob;
    std::vector<ext3> zpool;
    size_t tabn = 0;
    for (; i < cs.size(); i++) {
      VPlan v = vplan(cs[i], coef[i], g.log_n, g.log_m, VR_ROUNDS, rf, false);
      c2p::VDesc d{};
      d.fixed = v.vc.fixed; d.nu = v.vc.nu; d.L = v.vc.L;
      if (!vruns(v.vc, d)) {  // more than 4 runs: the per-claim path
        one(i);
        continue;
      }
      const unsigned nb = red_blocks(d.nu);
      const size_t nlo = (size_t)1 << v.zlo.size(), nhi = (size_t)1 << v.zhi.size();
      if (!ds.empty() && (bclaim.size() + nb > BLK_CAP || tabn + nlo + nhi > TAB_CAP)) break;
      d.tlo = (uint32_t)tabn; d.thi = (uint32_t)(tabn + nlo); d.blk0 = (uint32_t)bclaim.size(); d.nb = nb;
      const uint32_t id = (uint32_t)ds.size();
      jobs.push_back(c2p::TJob{(uint32_t)zpool.size(), (uint32_t)v.zlo.size(), d.tlo, (uint32_t)bjob.size(), c2p::e3_one()});
      zpool.insert(zpool.end(), v.zlo.begin(), v.zlo.end());
      for (size_t k = 0; k < (nlo + 255) / 256; k++) bjob.push_back((uint32_t)jobs.size() - 1);
      jobs.push_back(c2p::TJob{(uint32_t)zpool.size(), (uint32_t)v.zhi.size(), d.thi, (uint32_t)bjob.size(), v.kfac});
      zpool.insert(zpool.end(), v.zhi.begin(), v.zhi.end());
      for (size_t k = 0; k < (nhi + 255) / 256; k++) bjob.push_back((uint32_t)jobs.size() - 1);
      for (unsigned k = 0; k < nb; k++) bclaim.push_back(id);
      tabn += nlo + nhi;
      ds.push_back(d);
    }
    if (ds.empty()) continue;
    MetaPack mp;
    const size_t o_ds = mp.add(ds.data(), ds.size() * sizeof(c2p::VDesc));
    const size_t o_jb = mp.add(jobs.data(), jobs.size() * sizeof(c2p::TJob));
    const size_t o_bc = mp.add(bclaim.data(), bclaim.size() * 4);
    const size_t o_bj = mp.add(bjob.data(), bjob.size() * 4);
    const size_t o_zp = mp.add(zpool.data(), zpool.size() * sizeof(ext3));
    mp.h.resize((mp.h.size() + 23) / 24 * 24);
    DBuf meta(mp.h.size() / 24, false);
    c2p_h2d_pinned(meta.p, mp.h.data(), mp.h.size());
    const uint8_t* mb = reinterpret_cast<const uint8_t*>(meta.p);
    DBuf pool(tabn, false);
    c2p::k_eq_multi<<<(unsigned)bjob.size(), 256>>>(reinterpret_cast<const c2p::TJob*>(mb + o_jb),
                                                    reinterpret_cast<const uint32_t*>(mb + o_bj),
                                                    reinterpret_cast<const ext3*>(mb + o_zp), pool.p);
    CK(cudaGetLastError());
    c2p::k_vscatter_b<<<(unsigned)bclaim.size(), 256>>>(W.p, len, (int)g.log_m, (int)VR_ROUNDS,
                                                        reinterpret_cast<const c2p::VDesc*>(mb + o_ds),
                                                        reinterpret_cast<const uint32_t*>(mb + o_bc), pool.p);
    CK(cudaGetLastError());
    g_vscat_launches()++;
  }
}

// The tables of a virtual commitment after its virtual rounds (level
// VR_ROUNDS), with the next round polynomial when 2 or more values remain.
inline void vmaterialize(const GCommit& g, const std::vector<Claim>& cs, const std::vector<ext3>& coef,
                         const std::vector<ext3>& rf, SumTab& t, DBuf& part) {
  const size_t len = g.c.N >> VR_ROUNDS, n = (size_t)g.c.m * len;
  t.c = 0; t.base = nullptr; t.len = n; t.have = false;
  t.f[0] = DBuf(n, true);
  t.w[0] = DBuf(n, false);
  t.w[0].zero();
  vscatter_all(g, cs, coef, rf, t.w[0], len);
  static_assert(VR_ROUNDS == 3, "materialize kernels fold 3 rounds");
  if (len >= 2) {
    const unsigned nb = red_blocks(n / 2);
    if (g_vbf() && cc_major() < 10) {  // sm_120 ptxas spills k_f3_round_l: the old kernel there
      g_vbf_n()++;
      fprintf(stderr, "[C2P-VBF] factored 3-bit fold n=%zu\n", n);
      c2p::k_f3_round_l<<<nb, c2p::RED_THREADS>>>(g.c.rows, g.c.N, g.c.m, rf[0], rf[1], rf[2], t.w[0].p, t.f[0].p,
                                                  part.p);
    } else {
      if (g_vbf()) fprintf(stderr, "[C2P-VBF] 3-bit fold old kernel (cc %d) n=%zu\n", cc_major(), n);
      c2p::k_f3_round<<<nb, c2p::RED_THREADS>>>(g.c.rows, g.c.N, g.c.m, rf[0], rf[1], rf[2], t.w[0].p, t.f[0].p,
                                                part.p);
    }
    CK(cudaGetLastError());
    host_sum3(part, nb, t.sp);
    t.have = true;
  } else {
    c2p::k_f3<<<blocks(n), 256>>>(g.c.rows, g.c.N, g.c.m, rf[0], rf[1], rf[2], t.f[0].p);
    CK(cudaGetLastError());
  }
}

// The prefix of 1 opening (10.7 T1-T6) and its deferred record (11.7 (d)
// item 2): h = sum_k alpha^k c'_k on the device (secret), r, alpha, v.
struct Prefix {
  std::vector<GCommit*> coms;  // not owned
  Params p{};
  uint32_t layer = 0, ell_max = 0;
  bool salted = false, zk = false, zk_e = false;
  const Seed* seed = nullptr;
  std::vector<uint32_t> stretch;
  std::vector<ext3> r;
  ext3 alpha{}, v{};
  DBuf h;                     // 2^ell_max E
  DBuf w;                     // eq(r) (public), kept for an opening of its own
  std::vector<uint8_t> rec;   // u32 K ++ the K T1 records (c2p/open after Params)
  std::vector<uint8_t> wire;  // wire items 0-2: zk values, reduction rounds, row values
};

// Tail schedule from ell_max (10.7): tail oracles and the final message size.
inline uint32_t tail_schedule(uint32_t ell_max, const Params& p, std::vector<Tail>& tails) {
  if (ell_max + p.rate0 > TWO_ADICITY) throw Fail("round 0 over 2^32");
  uint32_t msg = ell_max;
  while (msg > p.final_log) {
    if (msg + p.rate_tail > TWO_ADICITY) throw Fail("tail over 2^32");
    tails.push_back({msg, msg + p.rate_tail - p.fold});
    msg -= p.fold;
  }
  return msg;
}

// 10.7 T1-T6 of coms (1 layer, 1 seed) on tr, and h.
inline void prefix_open(const std::vector<GCommit*>& coms, std::vector<Claim> claims, const Params& p, Chain& tr,
                        const std::vector<LinClaim>& lin, Prefix& out, Phase& ph) {
  engine_init();
  const size_t K = coms.size();
  if (K == 0) throw Fail("commitment count");
  for (auto* g : coms) {
    if (!g) throw Fail("null commitment");
    if (g->rows_dropped || !g->c.rows) throw Fail("commitment rows dropped");
  }
  if (p.ood != 0) throw Fail("ood > 0 is not built on the device");
  if (p.rate0 == 0 || p.rate_tail == 0 || p.fold == 0 || p.fold > 8 || p.final_log + 1 < p.fold)
    throw Fail("params");
  const bool zk = coms[0]->zk, salted = coms[0]->salted, zk_e = coms[0]->zk_e;
  if (zk_e && !zk) throw Fail("mode");
  const uint32_t layer = coms[0]->layer;
  if (!layer_field_ok(layer)) throw Fail("layer");
  // O_end: {5, 6 (, 7)} or {5, 6, 8, 9, 10 (, 15)}; head opening: {11, 12}.
  const bool end = open_index(layer) != 0;
  const bool oend = open_index(layer) == 1, head = layer == HEAD_LAYER;
  bool has_ext_data = false, has_opt_in = false, has_opt_out = false;
  const Seed* seed = coms[0]->seed;
  const GCommit* opt_in_com = nullptr;
  for (auto* g : coms) {
    if (oend && data_oracle_ok(layer, g->oracle) && g->oracle >= ORACLE_OPT_IN) has_ext_data = true;
    if (g->oracle == ORACLE_OPT_IN) { has_opt_in = true; opt_in_com = g; }
    if (g->oracle == ORACLE_OPT_OUT) has_opt_out = true;
  }
  for (auto* g : coms) {
    if (g->oracle != ORACLE_OPT_IN) { seed = g->seed; break; }
  }
  const bool opt_handoff = oend && has_opt_in && has_opt_out;
  for (auto* g : coms)
    if (g->seed != seed && !(opt_handoff && g->oracle == ORACLE_OPT_IN)) throw Fail("1 seed per proof");
  // Oracles 8 and 9 share commit_oracle = 8; identical seeds yield identical
  // pads and leak body(8) - body(9). Check both pointer and device seed digest.
  if (opt_handoff && (salted || zk)) {
    if (!opt_in_com || !opt_in_com->seed || !seed) throw Fail("seed");
    if (opt_in_com->seed == seed ||
        rows_digest(reinterpret_cast<const uint64_t*>(opt_in_com->seed->s.get()), 4) ==
            rows_digest(reinterpret_cast<const uint64_t*>(seed->s.get()), 4))
      throw Fail("opt_in and opt_out must not share a seed");
  }
  const uint32_t mo = (oend && has_ext_data) ? ORACLE_END_MASK_EXT : mask_oracle(layer);
  if (end && (salted != zk || zk != zk_e)) throw Fail("mode");
  if (head && !zk_e) throw Fail("mode");
  uint32_t ell_max = 0;
  for (size_t x = 0; x < K; x++) {
    const GCommit& g = *coms[x];
    check_shape(g.log_n, g.log_m, p.rate0);
    if (g.layer != layer || g.salted != salted || g.zk != zk || g.zk_e != zk_e) throw Fail("batch config");
    if (!(zk && g.oracle == mo) && !data_oracle_ok(layer, g.oracle)) throw Fail("oracle id");
    if (!end && g.oracle < ORACLE_MAIN) throw Fail("oracle id");
    for (size_t y = 0; y < x; y++)
      if (coms[y]->oracle == g.oracle) throw Fail("duplicate oracle id");
    if (x > 0 && g.oracle < coms[x - 1]->oracle) throw Fail("oracle order: ascending oracle ids (spec 10.7 T1)");
    if (!(zk && g.oracle == mo)) ell_max = std::max(ell_max, g.log_n - g.log_m);  // data only
  }
  // A layer opening with linear claims (F-O4) needs mode 7; none: version-4 bytes.
  if (!end && !lin.empty() && !(zk && zk_e)) throw Fail("linear claim in a layer opening without mode 7");
  const bool lin_on = end || !lin.empty();
  std::vector<std::vector<Claim>> cl(K);
  for (auto& c : claims) {
    if (c.x >= K) throw Fail("claim commitment");
    const GCommit& g = *coms[c.x];
    if (c.log_size > g.log_n || c.point.size() != c.log_size) throw Fail("slot size or point length");
    if ((c.offset & ((1ull << c.log_size) - 1)) || (c.offset >> c.log_size) >= (1ull << (g.log_n - c.log_size)))
      throw Fail("slot not aligned or outside");
    for (auto& e : c.point)
      if (!fasr::e3_canonical(e)) throw Fail("non-canonical point");
    if (!fasr::e3_canonical(c.value)) throw Fail("non-canonical value");
    if (end && zk && (g.oracle == ORACLE_MODEL || g.oracle == ORACLE_OPT_IN || g.oracle == ORACLE_OPT_OUT))
      throw Fail("weight claim in clear");
    if (zk && ((oend && g.oracle == ORACLE_TAIL) || (head && g.oracle == ORACLE_HEAD_BWD)))
      throw Fail("secret claim in clear");
    cl[c.x].push_back(c);
  }
  // Linear claims (O_end, or a layer under F-O4): input checks, then the encoded bytes (terms
  // sorted by their bytes) and the claim order (sorted by bytes).
  std::vector<std::vector<uint8_t>> lbytes(lin.size());
  std::vector<size_t> lord(lin.size());
  std::vector<size_t> nterm(K, 0);
  for (size_t i = 0; i < lin.size(); i++) {
    const LinClaim& lc = lin[i];
    if (lc.terms.size() < 2) throw Fail("linear claim with fewer than 2 terms");
    std::vector<std::vector<uint8_t>> tb;
    for (const LinTerm& t : lc.terms) {
      if (t.x >= K) throw Fail("claim commitment");
      const GCommit& g = *coms[t.x];
      if (zk && g.oracle == mo) throw Fail("linear claim term on the mask");
      if (t.log_size > g.log_n || t.point.size() != t.log_size) throw Fail("slot size or point length");
      if ((t.offset & ((1ull << t.log_size) - 1)) || (t.offset >> t.log_size) >= (1ull << (g.log_n - t.log_size)))
        throw Fail("slot not aligned or outside");
      for (auto& e : t.point)
        if (!fasr::e3_canonical(e)) throw Fail("non-canonical point");
      if (!fasr::e3_canonical(t.coef)) throw Fail("non-canonical value");
      if (t.coef.c0 == 0 && t.coef.c1 == 0 && t.coef.c2 == 0)
        throw Fail("linear claim term with zero coefficient");
      std::vector<uint8_t> e;
      put_u32(e, g.oracle);
      put_u64(e, t.offset);
      put_u32(e, t.log_size);
      for (auto& v : t.point) put_e(e, v);
      put_e(e, t.coef);
      tb.push_back(std::move(e));
      nterm[t.x]++;
    }
    if (!fasr::e3_canonical(lc.value)) throw Fail("non-canonical value");
    // Repeated term: same oracle, slot and point (the bytes without coef).
    for (size_t a = 0; a < tb.size(); a++)
      for (size_t c = 0; c < a; c++)
        if (tb[a].size() == tb[c].size() && std::equal(tb[a].begin(), tb[a].end() - 24, tb[c].begin()))
          throw Fail("linear claim with a repeated term");
    std::sort(tb.begin(), tb.end());
    put_u32(lbytes[i], (uint32_t)tb.size());
    for (auto& e : tb) lbytes[i].insert(lbytes[i].end(), e.begin(), e.end());
    put_e(lbytes[i], lc.value);
    lord[i] = i;
  }
  std::stable_sort(lord.begin(), lord.end(), [&](size_t a, size_t c) { return lbytes[a] < lbytes[c]; });
  // H1: the mask's 3 claims at the public points, values from its cells.
  std::vector<ext3> zk_vals;
  if (zk) {
    size_t xm = K;
    for (size_t x = 0; x < K; x++)
      if (coms[x]->oracle == mo) xm = x;
    if (xm == K) throw Fail("zk mask missing");
    if (K < 2) throw Fail("zk mask alone");
    if (!cl[xm].empty()) throw Fail("zk mask claims are built, not given");
    const GCommit& mk = *coms[xm];
    const uint32_t mlm = zk_e ? ZK_MASK_E_LOG_M : ZK_MASK_LOG_M;
    if (mk.log_m != mlm || mk.log_n - mk.log_m != ell_max) throw Fail("zk mask shape");
    const size_t nm = (size_t)1 << mk.log_n;  // cells (E cells in mode 7)
    DBuf f(nm, true), w(nm, false), part(3 * 1024, true);
    if (zk_e) c2p::k_rows_to_e<<<blocks(nm), 256>>>(mk.c.rows, mk.c.N, f.p);
    else c2p::k_lift<<<blocks(nm), 256>>>(mk.c.rows, nm, f.p);
    static const uint64_t ZC[3][3] = {{0, 1, 0}, {0, 0, 1}, {0, 1, 1}};
    for (int k = 0; k < ZK_K; k++) {
      Claim z;
      z.x = (uint32_t)xm; z.offset = 0; z.log_size = mk.log_n;
      z.point.assign(mk.log_n, ext3{ZC[k][0], ZC[k][1], ZC[k][2]});
      DBuf dz = upload_e(z.point);
      w.zero();
      weight_claim(w, (int)mk.log_m, mk.c.N, 0, (int)mk.log_n, dz.p, c2p::e3_one());
      z.value = dot(f, w, nm, part);
      zk_vals.push_back(z.value);
      cl[xm].push_back(z);
    }
    for (size_t x = 0; x < K; x++) {
      if (x == xm) continue;
      const GCommit& g = *coms[x];
      const uint64_t P = pad_coeffs(zk_e, g.oracle);
      if ((1ull << (g.log_n - g.log_m)) <= P) throw Fail("row too short for the zk pads");
      const uint64_t start = (1ull << g.log_n) - P * (1ull << g.log_m);
      for (auto& c : cl[x])
        if (c.offset + (1ull << c.log_size) > start) throw Fail("claim on the pad slot");
      for (auto& lc : lin)
        for (auto& t : lc.terms)
          if (t.x == x && t.offset + (1ull << t.log_size) > start) throw Fail("claim on the pad slot");
    }
  }
  for (size_t x = 0; x < K; x++)
    if (cl[x].empty() && nterm[x] == 0) throw Fail("commitment with 0 claims");
  ph.mark("zk_claims");
  // Schedule (the tail itself runs in TailRun).
  {
    std::vector<Tail> tails;
    (void)tail_schedule(ell_max, p, tails);
  }
  // T1, T2: public data and the claims in canonical order.
  std::vector<uint8_t> b;
  for (uint32_t v : {p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood}) put_u32(b, v);
  put_u32(b, (uint32_t)K);
  for (auto* g : coms) {
    b.insert(b.end(), g->root, g->root + 32);
    for (uint32_t v : {g->log_n, g->log_m, g->layer, g->oracle}) put_u32(b, v);
    b.push_back((uint8_t)((g->salted ? 1 : 0) | (g->zk ? 2 : 0) | (g->zk_e ? 4 : 0)));
  }
  tr.absorb(T_OPEN, b);
  out.rec.assign(b.begin() + 24, b.end());
  b.clear();
  std::vector<std::vector<size_t>> ord(K);
  auto key = [](const Claim& c) {
    std::vector<uint8_t> k;
    for (int i = 7; i >= 0; i--) k.push_back((uint8_t)(c.offset >> (8 * i)));  // big-endian sorts as u64
    for (int i = 3; i >= 0; i--) k.push_back((uint8_t)(c.log_size >> (8 * i)));
    for (auto& e : c.point) put_e(k, e);
    put_e(k, c.value);
    return k;
  };
  // O_end: u32 n_lin and the linear claims after the data sections, before
  // the mask section (spec 11.6 (b); R4 keeps the mask claims last).
  auto lin_section = [&] {
    put_u32(b, (uint32_t)lin.size());
    for (size_t i : lord) b.insert(b.end(), lbytes[i].begin(), lbytes[i].end());
  };
  bool lin_done = !lin_on;
  for (size_t x = 0; x < K; x++) {
    if (!lin_done && zk && coms[x]->oracle == mo) {
      lin_section();
      lin_done = true;
    }
    std::vector<std::vector<uint8_t>> keys;
    for (auto& c : cl[x]) keys.push_back(key(c));
    ord[x].resize(cl[x].size());
    for (size_t i = 0; i < ord[x].size(); i++) ord[x][i] = i;
    std::stable_sort(ord[x].begin(), ord[x].end(), [&](size_t a, size_t bb) { return keys[a] < keys[bb]; });
    put_u32(b, (uint32_t)cl[x].size());
    for (size_t i : ord[x]) {
      const Claim& c = cl[x][i];
      put_u64(b, c.offset);
      put_u32(b, c.log_size);
      for (auto& e : c.point) put_e(b, e);
      put_e(b, c.value);
    }
  }
  if (!lin_done) lin_section();
  tr.absorb(T_CLAIMS, b);
  const ext3 gamma = tr.chal(T_GAMMA);
  // gamma power of each claim in T2 order; a linear claim's terms join the
  // weights of their commitments (coefficient gamma^i coef).
  std::vector<std::vector<ext3>> coef(K);
  std::vector<size_t> n_ord(K, 0);  // claims before the linear-claim terms
  {
    ext3 gp = c2p::e3_one();
    auto take = [&](size_t x) {
      for (size_t i : ord[x]) { coef[x][i] = gp; gp = c2p::e3_mul(gp, gamma); }
    };
    for (size_t x = 0; x < K; x++) coef[x].assign(cl[x].size(), ext3{});
    for (size_t x = 0; x < K; x++)
      if (!(zk && coms[x]->oracle == mo)) take(x);
    for (size_t x = 0; x < K; x++) n_ord[x] = cl[x].size();
    std::vector<std::vector<Claim>> extra(K);
    std::vector<std::vector<ext3>> extra_c(K);
    for (size_t i : lord) {
      for (const LinTerm& t : lin[i].terms) {
        extra[t.x].push_back(Claim{t.x, t.offset, t.log_size, t.point, c2p::e3_zero()});
        extra_c[t.x].push_back(c2p::e3_mul(gp, t.coef));
      }
      gp = c2p::e3_mul(gp, gamma);
    }
    for (size_t x = 0; x < K; x++)
      if (zk && coms[x]->oracle == mo) take(x);
    for (size_t x = 0; x < K; x++) {
      cl[x].insert(cl[x].end(), extra[x].begin(), extra[x].end());
      coef[x].insert(coef[x].end(), extra_c[x].begin(), extra_c[x].end());
    }
  }
  // Reduction sum-check over the ell_max message variables. Per commitment
  // the tables live in ping-pong buffers; level 0 reads f from the rows.
  DBuf part(3 * 1024, true);  // block partial sums of f w: secret
  const bool use_sc = zk && !lin.empty();  // private profile: term scatter
  std::vector<LinIn> lin_in;
  std::vector<c2p::LinWd> lin_w;
  std::vector<ext3> lin_zp;
  std::vector<SumTab> tb(K);
  std::vector<uint32_t> stretch(K);
  std::vector<ext3> kappa(K, c2p::e3_one()), tot(K, c2p::e3_zero());
  std::vector<int> virt(K, 0);
  std::vector<std::vector<ext3>> rown(K);
  for (size_t x = 0; x < K; x++) {
    const GCommit& g = *coms[x];
    const size_t n = (size_t)1 << g.log_n;
    stretch[x] = ell_max - (g.log_n - g.log_m);
    const bool big = 2 * n * sizeof(ext3) > VR_AUTO_BYTES;
    const bool emask = g.zk_e && g.oracle == mo;
    virt[x] = !emask && stretch[x] == 0 && g.log_n - g.log_m >= VR_ROUNDS && (g_vr == 2 || (g_vr < 0 && big));
    if (virt[x]) continue;
    SumTab& t = tb[x];
    t.len = n;
    if (emask) {  // f: the E cells (2 rows)
      t.f[0] = DBuf(n, true);
      c2p::k_rows_to_e<<<blocks(n), 256>>>(g.c.rows, g.c.N, t.f[0].p);
      CK(cudaGetLastError());
    } else {
      t.base = g.c.rows;
    }
    t.w[0] = DBuf(n, false);
    t.w[0].zero();
    // Every point of this commitment in 1 upload (O_end: thousands of terms).
    std::vector<ext3> allp;
    std::vector<size_t> po(cl[x].size());
    for (size_t i = 0; i < cl[x].size(); i++) {
      po[i] = allp.size();
      allp.insert(allp.end(), cl[x][i].point.begin(), cl[x][i].point.end());
    }
    DBuf dz = upload_e(allp);
    for (size_t i = 0; i < cl[x].size(); i++) {
      const Claim& c = cl[x][i];
      if (use_sc && i >= n_ord[x]) {  // linear-claim terms: 1 launch per opening
        lin_in.push_back(LinIn{(uint32_t)lin_w.size(), c.offset, c.log_size, lin_zp.size(), coef[x][i]});
        lin_zp.insert(lin_zp.end(), c.point.begin(), c.point.end());
        continue;
      }
      weight_claim(t.w[0], (int)g.log_m, g.c.N, c.offset, (int)c.log_size, dz.p + po[i], coef[x][i]);
    }
    if (use_sc) lin_w.push_back(c2p::LinWd{t.w[0].p, g.c.N, g.log_m, 0});
    if (stretch[x] > 0 && !use_sc) tot[x] = tab_dot(t, part);
  }
  if (use_sc) {
    lin_scatter(lin_w, lin_in, lin_zp);
    for (size_t x = 0; x < K; x++)
      if (!virt[x] && stretch[x] > 0) tot[x] = tab_dot(tb[x], part);
  }
  std::vector<uint8_t> wire_red, wire_rows;
  std::vector<ext3> r_red;
  for (uint32_t bb = 0; bb < ell_max; bb++) {
    ext3 s[3] = {c2p::e3_zero(), c2p::e3_zero(), c2p::e3_zero()};
    for (size_t x = 0; x < K; x++) {
      if (bb < stretch[x]) {
        const ext3 kt = c2p::e3_mul(kappa[x], tot[x]);
        s[0] = c2p::e3_add(s[0], kt);
        s[2] = c2p::e3_sub(s[2], kt);
      } else {
        ext3 rp[3];
        if (virt[x] && rown[x].size() < VR_ROUNDS) vround(*coms[x], cl[x], coef[x], (uint32_t)rown[x].size(), rown[x], part, rp);
        else tab_round(tb[x], part, rp);
        for (int k = 0; k < 3; k++) s[k] = c2p::e3_add(s[k], c2p::e3_mul(kappa[x], rp[k]));
      }
    }
    std::vector<uint8_t> sb;
    for (auto& e : s) put_e(sb, e);
    tr.absorb(T_RED_ROUND, sb);
    wire_red.insert(wire_red.end(), sb.begin(), sb.end());
    const ext3 r = tr.chal(T_RED_CH);
    for (size_t x = 0; x < K; x++) {
      if (bb < stretch[x]) {
        kappa[x] = c2p::e3_mul(kappa[x], c2p::e3_sub(c2p::e3_one(), r));
      } else if (virt[x] && rown[x].size() < VR_ROUNDS) {
        rown[x].push_back(r);
        if (rown[x].size() == VR_ROUNDS) vmaterialize(*coms[x], cl[x], coef[x], rown[x], tb[x], part);
      } else {
        tab_fold(tb[x], r, bb + 1 < ell_max, part);
      }
    }
    r_red.push_back(r);
  }
  std::vector<std::vector<ext3>> rowv(K);
  for (size_t x = 0; x < K; x++) {
    rowv[x] = tab_host(tb[x]);
    for (auto& e : rowv[x]) put_e(wire_rows, e);
  }
  tb.clear();  // f scrubbed, w freed
  tr.absorb(T_ROW_VALS, wire_rows);
  ph.mark("reduction");
  // Round 0: h = sum_k alpha^k row_k over every row of every commitment.
  const ext3 alpha = tr.chal(T_ALPHA);
  out.coms = coms; out.p = p; out.layer = layer; out.ell_max = ell_max; out.salted = salted; out.zk = zk;
  out.zk_e = zk_e;
  out.seed = seed; out.stretch = stretch; out.r = r_red; out.alpha = alpha;
  for (auto& e : zk_vals) put_e(out.wire, e);
  out.wire.insert(out.wire.end(), wire_red.begin(), wire_red.end());
  out.wire.insert(out.wire.end(), wire_rows.begin(), wire_rows.end());
  size_t m_tot = 0;
  for (auto* g : coms) m_tot += (size_t)1 << g->log_m;
  std::vector<ext3> ap(m_tot);
  {
    ext3 c = c2p::e3_one();
    for (auto& e : ap) { e = c; c = c2p::e3_mul(c, alpha); }
  }
  const size_t nh0 = (size_t)1 << ell_max;
  out.h = DBuf(nh0, true);
  out.h.zero();
  {
    DBuf dap = upload_e(ap);
    size_t k0 = 0;
    for (size_t x = 0; x < K; x++) {
      const GCommit& g = *coms[x];
      if (g.zk_e && g.oracle == mo)
        c2p::k_hbuild_e<<<blocks(g.c.N), 256>>>(g.c.rows, g.c.N, dap.p + k0, (int)stretch[x], out.h.p);
      else
        c2p::k_hbuild_lazy<<<blocks(g.c.N), 256>>>(g.c.rows, g.c.m, g.c.N, dap.p + k0, (int)stretch[x], out.h.p);
      CK(cudaGetLastError());
      k0 += (size_t)1 << g.log_m;
    }
    CK(cudaDeviceSynchronize());
  }
  // v = sum_k alpha^k kappa_k u_k (the T6 claim of 10.7 step 4) from the
  // row values, and h~(r) on the device: equal for an honest prover.
  {
    ext3 v = c2p::e3_zero();
    size_t k = 0;
    for (size_t x = 0; x < K; x++)
      for (auto& u : rowv[x]) v = c2p::e3_add(v, c2p::e3_mul(c2p::e3_mul(ap[k++], kappa[x]), u));
    out.w = DBuf(nh0, false);
    eq_table(r_red, c2p::e3_one(), out.w.p);
    DBuf part2(3 * 1024, true);
    const ext3 hv = dot(out.h, out.w, nh0, part2);
    if (!(hv.c0 == v.c0 && hv.c1 == v.c1 && hv.c2 == v.c2)) throw Fail("prefix self-check (h at r != row values)");
    out.v = v;
  }
}

// T7-T11 of 1 opening on (h, w): the root of g_1 (T7), the round-0 indices
// (T8), then base openings (any number of base sets, in order), then the
// tail and final rounds (T9-T11). Wire items 3-8.
struct TailRun {
  Chain* tr = nullptr;
  Params p{};
  std::vector<Tail> tails;
  uint32_t final_msg = 0, base_leaf_log = 0, layer = 0;
  bool salted = false;
  const uint32_t* sp = nullptr;
  SumTab st;
  DBuf part{3 * 1024, true};
  std::vector<std::unique_ptr<TailCommit>> tcs;
  std::vector<uint64_t> q0;
  std::vector<uint8_t> wire_roots, wire_final, wire_sc, wire_base, wire_tail;

  void next_oracle(size_t i) {  // commit g_(i+1) or send the final message
    if (i < tails.size()) {
      tcs.emplace_back(commit_tail(st.f[st.c], st.len, p, tails[i], (uint32_t)i + 1, layer, sp, salted));
      std::vector<uint8_t> rb(tcs.back()->root, tcs.back()->root + 32);
      tr->absorb(T_ROOT, rb);
      wire_roots.insert(wire_roots.end(), rb.begin(), rb.end());
    } else {
      std::vector<uint8_t> fb;
      for (auto& e : tab_host(st)) put_e(fb, e);
      tr->absorb(T_FINAL, fb);
      wire_final = fb;
    }
  }
  // h and w (2^ell_max E each) move in; seed: the tail salts' (salted only).
  void begin(Chain& c, const Params& pp, uint32_t ell_max, uint32_t lay, bool salt, const Seed* seed, DBuf&& h,
             DBuf&& w, Phase& ph) {
    tr = &c; p = pp; layer = lay; salted = salt;
    final_msg = tail_schedule(ell_max, p, tails);
    base_leaf_log = ell_max + p.rate0;
    sp = salted ? seed->s.get() : nullptr;
    st.f[0] = std::move(h);
    st.w[0] = std::move(w);
    st.c = 0; st.len = (size_t)1 << ell_max; st.base = nullptr; st.have = false;
    ph.mark("h_eq");
    next_oracle(0);
    ph.mark("g1_commit");
    q0.resize(p.t0);
    for (auto& q : q0) q = tr->index(1ull << base_leaf_log);
  }
  void base(const std::vector<GCommit*>& coms, const std::vector<uint32_t>& stretch) {
    for (size_t x = 0; x < coms.size(); x++) {
      GCommit& g = *coms[x];
      std::vector<uint64_t> U(q0.size());
      for (size_t k = 0; k < q0.size(); k++) U[k] = q0[k] >> stretch[x];
      U = sorted_unique(U);
      std::vector<uint8_t> rec;
      if (g.dcw) {
        rec = gather_records(g.c, g.dcw, seed_ptr(g), g.salted, g.c.oracle, U);
      } else {
        size_t rb = 0;
        if (!open_fused(g.c, seed_ptr(g), U, rec, rb)) throw Fail("opening self-check (tile root != stored level)");
      }
      wire_base.insert(wire_base.end(), rec.begin(), rec.end());
    }
  }
  std::vector<uint8_t> finish(Phase& ph) {
    ph.mark("base_open");
    const size_t n_tail = tails.size();
    if (n_tail > 0) {
      const ext3 gc = tr->chal(T_COMB);
      std::vector<uint64_t> ys(q0.size());
      std::vector<ext3> cs(q0.size());
      ext3 gp = gc;
      for (size_t k = 0; k < q0.size(); k++) {
        ys[k] = gl_point(base_leaf_log, q0[k]);
        cs[k] = gp;
        gp = c2p::e3_mul(gp, gc);
      }
      add_pow_base(st.w[st.c], st.len, ys, cs);
      st.have = false;
    }
    ph.mark("addpow0");
    // poly_next: the next round runs on these tables with w unchanged.
    auto sc_round = [&](bool poly_next) {
      ext3 s[3];
      tab_round(st, part, s);
      std::vector<uint8_t> sb;
      for (auto& e : s) put_e(sb, e);
      tr->absorb(T_SC_ROUND, sb);
      wire_sc.insert(wire_sc.end(), sb.begin(), sb.end());
      const ext3 r = tr->chal(T_SC_CH);
      tab_fold(st, r, poly_next, part);
    };
    for (size_t i = 0; i < n_tail; i++) {
      for (uint32_t k = 0; k < p.fold; k++)
        sc_round(k + 1 < p.fold || (i + 1 == n_tail && final_msg > 0));
      next_oracle(i + 1);
      TailCommit& tc = *tcs[i];
      std::vector<uint64_t> qs(p.t_tail);
      for (auto& q : qs) q = tr->index(1ull << tails[i].leaf_log);
      std::vector<uint8_t> rec =
          gather_records(tc.c, tc.dcw, sp, salted, TAIL_ORACLE_BASE + (uint32_t)i + 1, sorted_unique(qs));
      wire_tail.insert(wire_tail.end(), rec.begin(), rec.end());
      if (i + 1 < n_tail) {
        const ext3 gc = tr->chal(T_COMB);
        std::vector<uint64_t> ys(qs.size());
        std::vector<ext3> cs(qs.size());
        ext3 gp = gc;
        for (size_t k = 0; k < qs.size(); k++) {
          ys[k] = gl_point(tails[i].leaf_log, qs[k]);
          cs[k] = gp;
          gp = c2p::e3_mul(gp, gc);
        }
        add_pow_base(st.w[st.c], st.len, ys, cs);
        st.have = false;
      }
      scrub_free(tc.dcw, (size_t)tc.c.m * tc.c.Q * 8);
      tc.dcw = nullptr;
      tc.c.free_all();
    }
    for (uint32_t k = 0; k < final_msg; k++) sc_round(k + 1 < final_msg);
    ph.mark("tails_final");
    // Wire items 3-8 (verifier_spec_v0 5): tail roots, OOD answers (none),
    // final message, tail and final rounds, base openings, tail openings.
    std::vector<uint8_t> out;
    out.insert(out.end(), wire_roots.begin(), wire_roots.end());
    out.insert(out.end(), wire_final.begin(), wire_final.end());
    out.insert(out.end(), wire_sc.begin(), wire_sc.end());
    out.insert(out.end(), wire_base.begin(), wire_base.end());
    out.insert(out.end(), wire_tail.begin(), wire_tail.end());
    st = SumTab();
    tcs.clear();
    return out;
  }
};

// 1 batched opening of coms (1 layer, 1 seed): returns the wire bytes.
inline std::vector<uint8_t> open(const std::vector<GCommit*>& coms, std::vector<Claim> claims, const Params& p,
                                 C2pTr trc, const std::vector<LinClaim>& lin = {}) {
  Phase ph;
  Chain tr{trc};
  Prefix pf;
  prefix_open(coms, std::move(claims), p, tr, lin, pf, ph);
  TailRun t;
  t.begin(tr, p, pf.ell_max, pf.layer, pf.salted, pf.seed, std::move(pf.h), std::move(pf.w), ph);
  t.base(coms, pf.stretch);
  std::vector<uint8_t> out = std::move(pf.wire);
  const std::vector<uint8_t> rest = t.finish(ph);
  out.insert(out.end(), rest.begin(), rest.end());
  return out;
}

// ------------------------------------------------- deferred group end

inline bool e3_same(ext3 a, ext3 b) { return a.c0 == b.c0 && a.c1 == b.c1 && a.c2 == b.c2; }

// p(r) of the degree-2 round polynomial given by p(0), p(1), p(2).
inline ext3 quad_at(const ext3 s[3], ext3 r) {
  const ext3 one = c2p::e3_one(), two{2, 0, 0}, inv2{0x7FFFFFFF80000001ull, 0, 0};
  const ext3 r1 = c2p::e3_sub(r, one), r2 = c2p::e3_sub(r, two);
  const ext3 l0 = c2p::e3_mul(c2p::e3_mul(r1, r2), inv2);
  const ext3 l1 = c2p::e3_sub(c2p::e3_zero(), c2p::e3_mul(r, r2));
  const ext3 l2 = c2p::e3_mul(c2p::e3_mul(r, r1), inv2);
  return c2p::e3_add(c2p::e3_add(c2p::e3_mul(s[0], l0), c2p::e3_mul(s[1], l1)), c2p::e3_mul(s[2], l2));
}

__global__ void k_axpy_e3(ext3* y, const ext3* x, size_t n, ext3 c) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = c2p::e3_add(y[i], c2p::e3_mul(c, x[i]));
}

// h in pinned host memory (K1: kept to the group end); wiped at free.
struct HostE {
  ext3* p = nullptr;
  size_t n = 0;
  HostE() = default;
  HostE(const HostE&) = delete;
  HostE& operator=(const HostE&) = delete;
  ~HostE() {
    if (!p) return;
    volatile uint64_t* q = reinterpret_cast<volatile uint64_t*>(p);
    for (size_t i = 0; i < 3 * n; i++) q[i] = 0;
    if (cudaFreeHost(p) != cudaSuccess) (void)cudaGetLastError();
  }
};
struct DeferPrefix {
  Prefix pf;
  HostE h_host;
  bool on_host = false;
};
inline void prefix_spill(DeferPrefix& d) {
  const size_t n = d.pf.h.n;
  void* v = nullptr;
  if (cudaMallocHost(&v, std::max<size_t>(1, n) * sizeof(ext3)) != cudaSuccess) {
    (void)cudaGetLastError();
    throw Fail("pinned host memory for h");
  }
  d.h_host.p = static_cast<ext3*>(v);
  d.h_host.n = n;
  CK(cudaMemcpy(d.h_host.p, d.pf.h.p, n * sizeof(ext3), cudaMemcpyDeviceToHost));
  d.pf.h = DBuf();
  d.pf.w = DBuf();
  d.on_host = true;
}
inline DBuf prefix_h_copy(const DeferPrefix& d) {  // a device copy of h (secret)
  const size_t n = (size_t)1 << d.pf.ell_max;
  DBuf o(n, true);
  if (d.on_host) CK(cudaMemcpy(o.p, d.h_host.p, n * sizeof(ext3), cudaMemcpyHostToDevice));
  else CK(cudaMemcpy(o.p, d.pf.h.p, n * sizeof(ext3), cudaMemcpyDeviceToDevice));
  return o;
}

// Group end (spec v1.4.3 11.7 (d) item 3) on the chain of l_b, right after
// the prefix of l_b: E1-E5, then T7-T11 on H = sum_s delta^s h_s. Base sets
// come per layer (ascending l, rebuilt by the caller, roots asserted).
struct GroupEnd {
  Chain tr{};
  Phase ph;
  std::vector<const DeferPrefix*> pf;  // ascending l, not owned
  TailRun t;
  size_t next = 0;
  std::vector<uint8_t> wire_dred, wire_dvals;
};

inline void group_end_begin(GroupEnd& G, const std::vector<const DeferPrefix*>& pf) {
  const size_t n = pf.size();
  if (n < 2) throw Fail("C2' schedule differs from the statement");  // n_g = 1 is the per-layer opening
  const Prefix& b0 = pf[0]->pf;
  for (size_t s = 0; s < n; s++) {
    const Prefix& q = pf[s]->pf;
    if (q.ell_max != b0.ell_max) throw Fail("ell_max differs in a group");
    if (s > 0 && q.layer <= pf[s - 1]->pf.layer) throw Fail("group layers not ascending");
    if (q.salted != b0.salted || q.zk != b0.zk || memcmp(&q.p, &b0.p, sizeof(Params)) != 0) throw Fail("batch config");
    if (open_index(q.layer) != 0) throw Fail("layer");
  }
  // Modes 0 and 7 only (11.7 (d) item 8).
  if (b0.salted != b0.zk_e || b0.zk != b0.zk_e) throw Fail("C2' schedule not allowed in a hiding mode");
  G.pf = pf;
  const uint32_t ell = b0.ell_max;
  const size_t nh = (size_t)1 << ell;
  // E1 c2p/defer: u32 n_g ++ per layer: u32 K ++ T1 records ++ r ++ alpha ++ v.
  std::vector<uint8_t> e1;
  put_u32(e1, (uint32_t)n);
  for (auto* d : pf) {
    e1.insert(e1.end(), d->pf.rec.begin(), d->pf.rec.end());
    for (auto& e : d->pf.r) put_e(e1, e);
    put_e(e1, d->pf.alpha);
    put_e(e1, d->pf.v);
  }
  G.tr.absorb(T_DEFER, e1);
  const ext3 beta = G.tr.chal(T_BETA);
  // E3: sum_x sum_s beta^s eq(r_s, x) h_s(x) = sum_s beta^s v_s, ell rounds.
  std::vector<SumTab> tb(n);
  DBuf part(3 * 1024, true);
  ext3 claim = c2p::e3_zero(), bp = c2p::e3_one();
  std::vector<ext3> bpow(n);
  for (size_t s = 0; s < n; s++) {
    bpow[s] = bp;
    claim = c2p::e3_add(claim, c2p::e3_mul(bp, pf[s]->pf.v));
    tb[s].f[0] = prefix_h_copy(*pf[s]);
    tb[s].w[0] = DBuf(nh, false);
    eq_table(pf[s]->pf.r, bp, tb[s].w[0].p);
    tb[s].len = nh;
    bp = c2p::e3_mul(bp, beta);
  }
  std::vector<ext3> rs;
  for (uint32_t i = 0; i < ell; i++) {
    ext3 sm[3] = {c2p::e3_zero(), c2p::e3_zero(), c2p::e3_zero()};
    for (size_t s = 0; s < n; s++) {
      ext3 rp[3];
      tab_round(tb[s], part, rp);
      for (int k = 0; k < 3; k++) sm[k] = c2p::e3_add(sm[k], rp[k]);
    }
    if (!e3_same(c2p::e3_add(sm[0], sm[1]), claim)) throw Fail("group end self-check (end reduction)");
    std::vector<uint8_t> sb;
    for (auto& e : sm) put_e(sb, e);
    G.tr.absorb(T_DRED_ROUND, sb);
    G.wire_dred.insert(G.wire_dred.end(), sb.begin(), sb.end());
    const ext3 r = G.tr.chal(T_DRED_CH);
    claim = quad_at(sm, r);
    rs.push_back(r);
    for (size_t s = 0; s < n; s++) tab_fold(tb[s], r, i + 1 < ell, part);
  }
  // E4 c2p/dvals: w_s = h_s~(r*); the last claim is sum_s beta^s eq(r_s, r*) w_s.
  std::vector<ext3> wv(n);
  ext3 fin = c2p::e3_zero();
  for (size_t s = 0; s < n; s++) {
    wv[s] = tab_host(tb[s])[0];
    ext3 eqv = c2p::e3_one();
    for (uint32_t i = 0; i < ell; i++) eqv = c2p::e3_mul(eqv, eq1(pf[s]->pf.r[i], rs[i]));
    fin = c2p::e3_add(fin, c2p::e3_mul(c2p::e3_mul(bpow[s], eqv), wv[s]));
    put_e(G.wire_dvals, wv[s]);
  }
  tb.clear();
  if (!e3_same(fin, claim)) throw Fail("group end self-check (final)");
  G.tr.absorb(T_DVALS, G.wire_dvals);
  const ext3 delta = G.tr.chal(T_DELTA);
  G.ph.mark("group_reduce");
  // H = sum_s delta^s h_s, w = eq(r*); then T7, T8 on C_(l_b).
  DBuf H(nh, true), w(nh, false);
  H.zero();
  ext3 dp = c2p::e3_one();
  for (size_t s = 0; s < n; s++) {
    DBuf hs = prefix_h_copy(*pf[s]);
    k_axpy_e3<<<blocks(nh), 256>>>(H.p, hs.p, nh, dp);
    CK(cudaGetLastError());
    dp = c2p::e3_mul(dp, delta);
  }
  eq_table(rs, c2p::e3_one(), w.p);
  G.t.begin(G.tr, b0.p, ell, b0.layer, b0.salted, b0.seed, std::move(H), std::move(w), G.ph);
}

// Base openings of layer s of the group (ascending): coms rebuilt by the
// caller; each T1 record must equal the one its prefix absorbed.
inline void check_rec(const Prefix& q, const std::vector<GCommit*>& coms) {
  std::vector<uint8_t> rec;
  put_u32(rec, (uint32_t)coms.size());
  for (auto* g : coms) {
    rec.insert(rec.end(), g->root, g->root + 32);
    for (uint32_t v : {g->log_n, g->log_m, g->layer, g->oracle}) put_u32(rec, v);
    rec.push_back((uint8_t)((g->salted ? 1 : 0) | (g->zk ? 2 : 0) | (g->zk_e ? 4 : 0)));
  }
  if (rec != q.rec) throw Fail("regenerated commitment differs from its root");
}

inline void group_end_base(GroupEnd& G, size_t s, const std::vector<GCommit*>& coms) {
  if (s != G.next || s >= G.pf.size()) throw Fail("group base order");
  check_rec(G.pf[s]->pf, coms);
  G.t.base(coms, G.pf[s]->pf.stretch);
  G.next++;
}

// n_g = 1 from a deferred prefix: T7-T11 on its own h (the 10.7 opening).
inline std::vector<uint8_t> prefix_rest(DeferPrefix& d, Chain& tr, const std::vector<GCommit*>& coms) {
  check_rec(d.pf, coms);
  Phase ph;
  const size_t nh = (size_t)1 << d.pf.ell_max;
  DBuf h = prefix_h_copy(d), w(nh, false);
  eq_table(d.pf.r, c2p::e3_one(), w.p);
  TailRun t;
  t.begin(tr, d.pf.p, d.pf.ell_max, d.pf.layer, d.pf.salted, d.pf.seed, std::move(h), std::move(w), ph);
  t.base(coms, d.pf.stretch);
  return t.finish(ph);
}

// T9-T11; the group-end wire: end-reduction rounds, w values, items 3-8.
inline std::vector<uint8_t> group_end_finish(GroupEnd& G) {
  if (G.next != G.pf.size()) throw Fail("group base order");
  std::vector<uint8_t> out = G.wire_dred;
  out.insert(out.end(), G.wire_dvals.begin(), G.wire_dvals.end());
  const std::vector<uint8_t> rest = G.t.finish(G.ph);
  out.insert(out.end(), rest.begin(), rest.end());
  return out;
}

}  // namespace c2pd
#endif
