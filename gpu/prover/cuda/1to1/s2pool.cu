// Device allocation cache (ZKML_DEVPOOL) and counting shim (ZKML_PROFILE=1).
// A freed block is reused only after an event on every known stream (and the
// legacy stream, which covers all blocking streams) has completed, so it is
// never handed out while a kernel that read it can still run. Idle blocks
// are trimmed and the malloc retried once on failure. Block content is not
// touched: a Secret DevBuf is scrubbed before it reaches the free path.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <execinfo.h>
#include <array>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

unsigned long long now_ns_fwd_impl();
namespace {
unsigned long long now_ns_fwd() { return now_ns_fwd_impl(); }
// ---- R-SC3 read-back on the device: only an 8-byte count comes back ----
constexpr unsigned NZ_THREADS = 256;
constexpr size_t NZ_MAX_BLOCKS = 1024;
// Per byte, bit 7 of ((w & 0x7f) + 0x7f) | w is set iff the byte is not 0.
__device__ __forceinline__ unsigned nz_bytes32(unsigned w) {
  return __popc((((w & 0x7f7f7f7fu) + 0x7f7f7f7fu) | w) & 0x80808080u);
}
__device__ __forceinline__ unsigned nz_bytes128(uint4 v) {
  return nz_bytes32(v.x) + nz_bytes32(v.y) + nz_bytes32(v.z) + nz_bytes32(v.w);
}
// Adds the nonzero bytes of [dev, dev + len) to *d_bad, any alignment and length.
// Constant flow: read bytes feed only adds and popcounts; 1 atomic add per block.
__global__ void __launch_bounds__(NZ_THREADS)
    s2pool_count_nonzero_bytes_k(const unsigned char* __restrict__ dev, size_t len, unsigned long long* __restrict__ d_bad) {
  const size_t mis = (size_t)((16u - ((unsigned)reinterpret_cast<uintptr_t>(dev) & 15u)) & 15u);
  const size_t head = mis < len ? mis : len;
  const size_t nv = (len - head) >> 4;
  const size_t tail0 = head + (nv << 4);
  const uint4* __restrict__ body = reinterpret_cast<const uint4*>(dev + head);
  const size_t tid = (size_t)blockIdx.x * NZ_THREADS + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * NZ_THREADS;
  unsigned long long acc = 0;
  size_t i = tid;
  for (; i + 3 * stride < nv; i += 4 * stride) {
    const uint4 a = body[i], b = body[i + stride], c = body[i + 2 * stride], d = body[i + 3 * stride];
    acc += nz_bytes128(a) + nz_bytes128(b) + nz_bytes128(c) + nz_bytes128(d);
  }
  for (; i < nv; i += stride) acc += nz_bytes128(body[i]);
  if (tid < head) acc += nz_bytes32(dev[tid]);
  if (tid < len - tail0) acc += nz_bytes32(dev[tail0 + tid]);
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  __shared__ unsigned long long part[NZ_THREADS / 32];
  if ((threadIdx.x & 31u) == 0) part[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 32) {
    unsigned long long s = threadIdx.x < NZ_THREADS / 32 ? part[threadIdx.x] : 0ull;
    for (int o = (int)(NZ_THREADS / 64); o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (threadIdx.x == 0) atomicAdd(d_bad, s);
  }
}
// 8-byte device total (real cudaMalloc, never a pool block); guarded by mu.
unsigned long long* g_nz_dev = NULL;
void nz_at_exit();
// Legacy stream: the counts run after the zero fills queued before them.
bool nz_begin_locked() {
  (void)(cudaGetLastError)();
  if (g_nz_dev == NULL) {
    void* d = NULL;
    if ((cudaMalloc)(&d, sizeof(unsigned long long)) != cudaSuccess || d == NULL) { (void)(cudaGetLastError)(); return false; }
    g_nz_dev = static_cast<unsigned long long*>(d);
    // Set after the first cudaMalloc, so it runs before the CUDA runtime's own exit teardown.
    static bool exit_hook = false;
    if (!exit_hook) exit_hook = atexit(nz_at_exit) == 0;
  }
  if (zkml_real_memset_async(g_nz_dev, 0, sizeof(unsigned long long), cudaStreamLegacy) != cudaSuccess) {
    (void)(cudaGetLastError)();
    return false;
  }
  return true;
}
bool nz_add_locked(const void* dev, size_t len) {
  if (len == 0) return true;
  const size_t nb = std::min(NZ_MAX_BLOCKS, std::max<size_t>(1, ((len >> 4) + NZ_THREADS - 1) / NZ_THREADS));
  s2pool_count_nonzero_bytes_k<<<(unsigned)nb, NZ_THREADS, 0, cudaStreamLegacy>>>(static_cast<const unsigned char*>(dev), len, g_nz_dev);
  return (cudaGetLastError)() == cudaSuccess;
}
// Count since nz_begin_locked, or -1 on a copy, sync or launch error.
long long nz_end_locked() {
  unsigned long long h = 0;
  const bool ok = (cudaMemcpyAsync)(&h, g_nz_dev, sizeof(h), cudaMemcpyDeviceToHost, cudaStreamLegacy) == cudaSuccess &&
                  (cudaDeviceSynchronize)() == cudaSuccess && (cudaGetLastError)() == cudaSuccess;
  if (!ok) {
    (void)(cudaGetLastError)();
    return -1;
  }
  return (long long)h;
}
void nz_free_locked() {
  if (g_nz_dev != NULL) {
    (void)(cudaFree)(g_nz_dev);
    g_nz_dev = NULL;
  }
}
struct Fence { std::vector<cudaEvent_t> ev; std::vector<cudaStream_t> st; };
using FencePtr = std::shared_ptr<Fence>;
struct Cached {
  void* p;
  FencePtr f;
  unsigned long long seq = 0;
  uint8_t scrubbed = 0;
};
struct DropItem {
  void* p;
  size_t n;
  uint8_t scrubbed;
};
struct Site {
  unsigned long long calls = 0, hits = 0, bytes = 0, ns = 0;
  std::vector<std::pair<size_t, unsigned long long>> sz;  // up to 16 distinct sizes
  unsigned long long sz_other = 0;
};
void note_size(Site& s, size_t n) {
  for (auto& x : s.sz) if (x.first == n) { x.second++; return; }
  if (s.sz.size() < 16) s.sz.push_back({n, 1}); else s.sz_other++;
}
std::mutex mu;
// try_lock: another thread may still hold mu at exit.
void nz_at_exit() {
  std::unique_lock<std::mutex> g(mu, std::try_to_lock);
  if (g.owns_lock()) nz_free_locked();
}
std::unordered_map<void*, size_t> live;
// Memset split (ZKML_PROFILE=1): per live block, bytes of its last memset when
// that was the last op seen (class 1 = a rewrite, scrub if a free follows).
struct Ms { int fresh = 1; size_t last = 0; int last_rewrite = 0; };
std::unordered_map<void*, Ms> msx;
std::unordered_map<std::string, Site> memsite;
// Allocation trace for the arena planner (ZKML_DEVPOOL_TRACE=<path>): one line per wrapped malloc and free.
// ZKML_DEVPOOL_BT4=1: keep the call stack of every request of 8 bytes or less; blocks still live at the report are printed.
int bt4_on = 0;
std::unordered_map<void*, std::array<void*, 20>> bt4;
FILE* trace = NULL;
unsigned long long trace_idx = 0;
std::unordered_map<std::string, unsigned> seqmap;
void tr_malloc(const char* site, size_t n, void* p) {
  if (bt4_on && n <= 8) { std::array<void*, 20> a; a.fill(NULL); backtrace(a.data(), 20); bt4[p] = a; }
  if (!trace) return;
  unsigned q = seqmap[site]++;
  fprintf(trace, "M %llu %ld %s %u %zu %p %llu\n", trace_idx++, (long)syscall(SYS_gettid), site, q, n, p, now_ns_fwd());
}
void tr_free(const char* site, size_t n, void* p) {
  if (bt4_on) bt4.erase(p);
  if (!trace) return;
  fprintf(trace, "F %llu %ld %s 0 %zu %p %llu\n", trace_idx++, (long)syscall(SYS_gettid), site, n, p, now_ns_fwd());
}
// Blocks of 64 MiB or more (ZKML_PROFILE=1): site, alloc time, lifetime, driver time.
const size_t BIG = (size_t)64 << 20;
struct BigMeta { const char* site; unsigned long long t0, mns; };
std::unordered_map<void*, BigMeta> bigm;
struct BigSite {
  unsigned long long calls = 0, bytes = 0, mns = 0, fns = 0, lsum = 0, lmin = ~0ull, lmax = 0;
  std::vector<std::pair<size_t, unsigned long long>> sz;
};
std::unordered_map<std::string, BigSite> bigsite;
void big_note(const BigMeta& m, size_t n, unsigned long long fns) {
  BigSite& b = bigsite[m.site];
  unsigned long long life = now_ns_fwd() - m.t0;
  b.calls++; b.bytes += n; b.mns += m.mns; b.fns += fns; b.lsum += life;
  if (life < b.lmin) b.lmin = life;
  if (life > b.lmax) b.lmax = life;
  for (auto& x : b.sz) if (x.first == n) { x.second++; return; }
  if (b.sz.size() < 12) b.sz.push_back({n, 1});
}
unsigned long long ms_zf = 0, ms_zf_calls = 0, ms_scrub = 0, ms_scrub_calls = 0, ms_other = 0, ms_other_calls = 0, ms_int = 0, ms_int_calls = 0;
std::unordered_map<size_t, std::deque<Cached>> cache;
std::unordered_map<size_t, std::deque<Cached>> big_cache;
std::vector<cudaEvent_t> evfree;
std::vector<cudaStream_t> streams;
std::unordered_map<std::string, Site> msite, fsite;
size_t idle = 0, big_idle = 0, live_b = 0, peak_total = 0, cap = 0;
std::atomic<size_t> g_idle_plus_pend{0};
const size_t CACHE_MAX_BLOCK = (size_t)1792 << 20;
const size_t SMALL_CACHE_MAX = (size_t)256 << 20;
const size_t BIG_CACHE_MIN_CAP = (size_t)512 << 20;
const size_t BIG_CACHE_MAX = (size_t)17 << 30;
const size_t BIG_CACHE_CAP = (size_t)32 << 30;
const size_t BIG_HEADROOM_FLOOR = (size_t)4096 << 20;
const size_t PROACTIVE_TRIM_MIN = (size_t)256 << 20;
const size_t ASYNC_POOL_MIN = (size_t)2 << 20;
const size_t ASYNC_POOL_SOFT_CAP = (size_t)64 << 30;
const size_t ASYNC_POOL_TRIM_CAP = (size_t)69 << 30;
const size_t ASYNC_POOL_TRIM_TARGET = (size_t)68 << 30;
// Drained-late async frees stay allocated until the drain. A cap of 256 MiB keeps them out of the process peak
// (review of W6, F-1: 2 GiB held there raised the NVML process peak by about 2 GiB).
const size_t AP_PEND_MAX = (size_t)256 << 20;
const size_t AP_PEND_IDLE_MAX = (size_t)512 << 20;
const size_t AP_PEND_IDLE_HEADROOM = (size_t)16 << 30;
// F-1: a big async block must not grow the pool into the last GiB of the device. Under n + AP_HEAD of real free
// memory, drain the pending frees and call the external trims first (the recovery the OOM retry runs).
const size_t AP_HEAD = (size_t)2560 << 20;
const size_t AP_ROOM_MIN = (size_t)128 << 20;
// G-5: bounded exact-size front-cache fed ONLY after devsync + zero-fill + clean read-back.
const size_t AP_FRONT_MAX_BLOCK = (size_t)64 << 20;
const size_t AP_FRONT_CAP = (size_t)512 << 20;
inline size_t small_cache_limit() { return cap >= BIG_CACHE_MIN_CAP ? SMALL_CACHE_MAX : CACHE_MAX_BLOCK; }
inline bool big_cache_enabled() { return cap >= BIG_CACHE_MIN_CAP; }
unsigned long long hist[64] = {0}, hhit[64] = {0};
unsigned long long n_trim = 0, n_retry = 0, n_busy = 0, cache_lru_seq = 0, n_proactive_trim = 0, n_evict = 0;
// Stream-ordered CUDA memory pool (cudaMemPool_t) backing > 64 KiB allocs in
// deferred+scrub_on_free arena mode: O(us) alloc/free with coalescing across all sizes,
// zero cudaEventRecord calls (avoids CUPTI cuEventRecord self-deadlock under nsys).
struct ApPend { void* p; size_t n; unsigned long long seq; uint8_t caller_scrubbed; cudaStream_t scrub_stream; };
cudaMemPool_t g_async_pool = NULL;
cudaStream_t g_pool_stream = NULL;
int g_async_state = 0;  // 0 uninit, 1 ready, -1 unavailable
std::unordered_map<void*, size_t> async_live;
std::deque<ApPend> ap_pending;
size_t ap_pending_b = 0;
unsigned long long ap_pend_seq = 0;
size_t ap_idle_cached = 0;
std::unordered_map<size_t, std::deque<void*>> ap_front;
size_t ap_front_b = 0;
int g_ap_front_override = -1;  // -1: env/default, 0: off, 1: on (test hook)
unsigned long long n_ap_front_hits = 0, n_ap_front_parked = 0, n_ap_front_evict = 0;
unsigned long long n_ap_alloc = 0, n_ap_free = 0, n_ap_fast_free = 0, n_ap_trim = 0, n_ap_oom = 0, n_ap_drains = 0;
unsigned long long ns_ap_alloc = 0, ns_ap_free = 0, ns_ap_trim = 0, ns_ap_drain = 0, ns_ap_room = 0;
bool ap_fast_unsynced = false;
size_t ap_res_peak = 0, ap_res_last = 0;
// Read-back of a drained async-pool block (review of W6, B-1): after its zero fill and the stream sync, before
// cudaFreeAsync. Always at the proof-end scrub (devpool_scrub verify 1); on every drain under poison (Arm P)
// or the test capture switch. The bytes are counted on the device; no block byte is copied to the host.
unsigned long long n_ap_vblocks = 0, n_ap_vbytes = 0, n_ap_vbad = 0, n_ap_vfail = 0;
int g_ap_capture = 0;   // test hook: a nonzero read-back is counted, not fatal
// Construct-on-first-use: safe if another TU registers a trim callback before s2pool.cu static ctors run.
std::mutex& ext_trims_mu() { static std::mutex m; return m; }
std::vector<void (*)(void)>& ext_trims_vec() { static std::vector<void (*)(void)> v; return v; }
std::atomic<size_t> g_ext_trims_n{0};
int poison = -1, on = 0, prof = 0, inited = 0, bad = 0, hooked = 0;
long long last_bad = -1, last_blocks = 0, scrub_runs = 0;
int arena = 0;
size_t seg_sz = (size_t)512 << 20, arena_min = 0, seg_bytes = 0, arena_live = 0;
size_t reserve_b = (size_t)8192 << 20, last_free = (size_t)-1, last_total = 0;
std::atomic<size_t> g_last_free{(size_t)-1}, g_last_total{0};
// Telemetry only: how often the macro'd cudaMemGetInfo ran, and how often (and how long) it really called the driver.
std::atomic<unsigned long long> g_mi_calls{0}, g_mi_real{0}, g_mi_real_ns{0};
inline size_t effective_reserve_floor() { return reserve_b; }
inline void sync_last_free_atomic() {
  g_last_free.store(last_free, std::memory_order_relaxed);
  if (last_total) g_last_total.store(last_total, std::memory_order_relaxed);
}
inline void note_driver_malloc(size_t n) {
  if (last_free != (size_t)-1) {
    last_free = (last_free > n) ? (last_free - n) : 0;
    sync_last_free_atomic();
  }
}
inline void note_driver_free(size_t n) {
  if (last_free != (size_t)-1) {
    last_free += n;
    if (last_total && last_free > last_total) last_free = last_total;
    sync_last_free_atomic();
  }
}
unsigned since_info = 0, test_fail = 0;
unsigned long long n_ev_create = 0, n_released = 0, n_sync_fail = 0, n_ev_rec = 0, n_ev_query = 0, n_reserve_skip = 0, n_info = 0, ns_cache = 0, ns_wait = 0, ns_info = 0;
const int PROF_EARLY = (getenv("ZKML_PROFILE") != NULL && !strcmp(getenv("ZKML_PROFILE"), "1"));

unsigned long long now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (unsigned long long)t.tv_sec * 1000000000ull + t.tv_nsec;
}

void fence_init();
void init() {
  if (inited) return;
  inited = 1;
  const char* v = getenv("ZKML_DEVPOOL");
  if (v == NULL || !strcmp(v, "0")) on = 0;
  else if (!strcmp(v, "1")) on = 1;
  else { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL=\"%s\" must be 0 or 1\n", v); bad = 1; }
  const char* m = getenv("ZKML_DEVPOOL_MAX_MIB");
  cap = (size_t)4096 << 20;
  if (m != NULL) {
    char* e = NULL;
    unsigned long long x = strtoull(m, &e, 10);
    if (*m == 0 || *e != 0 || x > (1ull << 40)) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_MAX_MIB=\"%s\" is not a MiB count\n", m); bad = 1; }
    else cap = (size_t)x << 20;
  }
  const char* ar = getenv("ZKML_DEVPOOL_ARENA");
  if (ar != NULL) { if (!strcmp(ar, "1")) arena = 1; else if (strcmp(ar, "0")) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_ARENA=\"%s\" must be 0 or 1\n", ar); bad = 1; } }
  const char* sm = getenv("ZKML_DEVPOOL_SEG_MIB");
  if (sm != NULL) { char* e = NULL; unsigned long long x = strtoull(sm, &e, 10); if (*sm == 0 || *e != 0 || x < 2 || x > 65536) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_SEG_MIB=\"%s\" must be 2 to 65536\n", sm); bad = 1; } else seg_sz = (size_t)x << 20; }
  const char* am = getenv("ZKML_DEVPOOL_ARENA_MIN_MIB");
  if (am != NULL) { char* e = NULL; unsigned long long x = strtoull(am, &e, 10); if (*am == 0 || *e != 0 || x > 65536) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_ARENA_MIN_MIB=\"%s\" is not a MiB count\n", am); bad = 1; } else arena_min = (size_t)x << 20; }
  { const char* b4 = getenv("ZKML_DEVPOOL_BT4"); bt4_on = (b4 != NULL && !strcmp(b4, "1")); }
  const char* tp = getenv("ZKML_DEVPOOL_TRACE");
  if (tp != NULL && *tp) { trace = fopen(tp, "w"); if (!trace) { fprintf(stderr, "[DEVPOOL] cannot open ZKML_DEVPOOL_TRACE=%s\n", tp); bad = 1; } }
  const char* rv = getenv("ZKML_DEVPOOL_RESERVE_MIB");
  if (rv != NULL) {
    char* e = NULL;
    unsigned long long x = strtoull(rv, &e, 10);
    if (*rv == 0 || *e != 0 || x > (1ull << 40)) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_RESERVE_MIB=\"%s\" is not a MiB count\n", rv); bad = 1; }
    else reserve_b = (size_t)x << 20;
  }
  const char* pz = getenv("ZKML_DEVPOOL_POISON");
  if (pz != NULL) {
    char* e = NULL;
    long x = strtol(pz, &e, 16);
    if (*pz == 0 || *e != 0 || x < 0 || x > 255) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_POISON=\"%s\" must be a hex byte (00 to ff)\n", pz); bad = 1; }
    else poison = (int)x;
  }
  const char* p = getenv("ZKML_PROFILE");
  prof = (p != NULL && !strcmp(p, "1"));
  fence_init();
}

cudaEvent_t ev_get() {
  if (!evfree.empty()) { cudaEvent_t e = evfree.back(); evfree.pop_back(); return e; }
  cudaEvent_t e = NULL;
  n_ev_create++;
  if ((cudaEventCreateWithFlags)(&e, cudaEventDisableTiming) != cudaSuccess) return NULL;
  return e;
}


// ---- fences: what a freed range waits for before a new tenant uses it ----
// ctx (default): one event recorded for the whole context (cuCtxRecordEvent, CUDA 12.5): it covers every
// stream, wrapped or not (AK3, K2, cuBLAS internals, graphs); consumers wait with cuCtxWaitEvent.
// streams: events on the legacy stream and the wrapped streams only (misses unwrapped streams).
// device: cudaDeviceSynchronize at every free (the cudaFree behaviour); the fallback when ctx is unavailable.
int mode_printed = 0;
unsigned long long n_scrub_fail = 0;
bool g_shutdown = false;   // set first at exit: fence deleters must not touch destroyed globals
unsigned long long a_waits_n = 0;
void a_waits_inc() { a_waits_n++; }
int fmode = 3, scrub_on_free = 0, keep_segs = 0, keep_segs_set = 0;
// deferred (default): a free appends to `pending`; no event is recorded or created. A pending range
// is reusable only after a cudaDeviceSynchronize that started after the free (see release_pending_upto).
struct Seg;
struct Pend { void* p; Seg* sg; size_t n; int arena; unsigned long long seq; uint8_t scrubbed; };
std::deque<Pend> pending;
std::unordered_map<size_t, unsigned> pend_cache_cnt;
std::unordered_map<size_t, unsigned> pend_big_cnt;
size_t pend_arena_b = 0, pend_cache_b = 0, pend_big_b = 0, pend_peak_b = 0;
size_t empty_big_segs = 0, empty_small_segs = 0, empty_seg_bytes = 0;
const size_t DEFAULT_KEEP_BIG = 4, DEFAULT_KEEP_SMALL = 8;
unsigned long long pend_seq = 0, n_deferred = 0, n_sync_drains = 0, n_miss_drains = 0;
cudaEvent_t g_scrub_ev = NULL;
std::atomic<unsigned long long> g_scrub_gen{0}, g_scrub_synced_gen{0};
void mark_scrub_synced_upto(unsigned long long gen) {
  unsigned long long cur = g_scrub_synced_gen.load(std::memory_order_acquire);
  while (cur < gen && !g_scrub_synced_gen.compare_exchange_weak(cur, gen, std::memory_order_acq_rel)) {}
}
void ensure_scrub_ev_synced(const char* where);
void sync_idle_atomic() { g_idle_plus_pend.store(idle + pend_cache_b + big_idle + pend_big_b + ap_idle_cached + ap_pending_b + ap_front_b, std::memory_order_relaxed); }
void release_pending_upto(unsigned long long upto);
bool reserve_ok(size_t n);
void call_ext_trims_unlocked() {
  static thread_local bool in_ext = false;
  if (in_ext || g_ext_trims_n.load(std::memory_order_relaxed) == 0) return;
  std::vector<void (*)(void)> cbs;
  { std::lock_guard<std::mutex> g(ext_trims_mu()); cbs = ext_trims_vec(); }
  if (cbs.empty()) return;
  in_ext = true;
  for (auto cb : cbs) if (cb) cb();
  in_ext = false;
}
int plant_mode = 0;   // test plants: 1 arena, 2 cache, 3 trim, 4 scrub release a pending free before the sync; 5 the async drain skips its zero fill
int (*p_ctx_rec)(void*, void*) = NULL;
int (*p_ctx_wait)(void*, void*) = NULL;
int (*p_ctx_cur)(void**) = NULL;
unsigned long long n_waits_ctx = 0, n_drain = 0;
const char* fmode_name() { return fmode == 0 ? "ctx" : fmode == 1 ? "streams" : fmode == 2 ? "device" : "deferred"; }
FencePtr make_fence() {
  return FencePtr(new Fence, [](Fence* f) { if (!g_shutdown) for (auto e : f->ev) evfree.push_back(e); delete f; });
}
bool load_ctx_fns() {
  if (p_ctx_rec && p_ctx_wait && p_ctx_cur) return true;
  cudaDriverEntryPointQueryResult q1, q2, q3;
  void *f1 = NULL, *f2 = NULL, *f3 = NULL;
  if ((cudaGetDriverEntryPoint)("cuCtxRecordEvent", &f1, cudaEnableDefault, &q1) == cudaSuccess && q1 == cudaDriverEntryPointSuccess &&
      (cudaGetDriverEntryPoint)("cuCtxWaitEvent", &f2, cudaEnableDefault, &q2) == cudaSuccess && q2 == cudaDriverEntryPointSuccess &&
      (cudaGetDriverEntryPoint)("cuCtxGetCurrent", &f3, cudaEnableDefault, &q3) == cudaSuccess && q3 == cudaDriverEntryPointSuccess) {
    p_ctx_rec = (int (*)(void*, void*))f1; p_ctx_wait = (int (*)(void*, void*))f2; p_ctx_cur = (int (*)(void**))f3;
    return true;
  }
  (void)(cudaGetLastError)();
  return false;
}
void* cur_ctx() {
  void* cx = NULL;
  if (p_ctx_cur) { p_ctx_cur(&cx); if (!cx) { (void)(cudaFree)(0); p_ctx_cur(&cx); } }
  return cx;
}
void fence_init() {
  const char* fm = getenv("ZKML_DEVPOOL_FENCE");
  int want = 3;
  if (fm != NULL) { if (!strcmp(fm, "deferred")) want = 3; else if (!strcmp(fm, "ctx")) want = 0; else if (!strcmp(fm, "streams")) want = 1; else if (!strcmp(fm, "device")) want = 2;
    else { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_FENCE=\"%s\" must be deferred, ctx, streams or device\n", fm); bad = 1; } }
  const char* ks = getenv("ZKML_DEVPOOL_KEEP_SEGS");
  if (ks != NULL) { keep_segs_set = 1; if (!strcmp(ks, "1")) keep_segs = 1; else if (strcmp(ks, "0")) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_KEEP_SEGS=\"%s\" must be 0 or 1\n", ks); bad = 1; } }
  const char* sf = getenv("ZKML_DEVPOOL_SCRUB_FREE");
  if (sf != NULL) { if (!strcmp(sf, "1")) scrub_on_free = 1; else if (strcmp(sf, "0")) { fprintf(stderr, "[DEVPOOL] ZKML_DEVPOOL_SCRUB_FREE=\"%s\" must be 0 or 1\n", sf); bad = 1; } }
  fmode = want;
  if (want == 0 && !load_ctx_fns()) {
    fmode = 2; fprintf(stderr, "[DEVPOOL] cuCtxRecordEvent unavailable: fence mode device\n");
  }
}
// The tier stays on under poison, test plants and test_fail, so DEC-51 Arm P, the PRIVPAIR poison
// arms and the scrub-failure plants run the path of record (review of W6, B-1).
inline bool async_pool_eligible() {
  return on && hooked && !bad && arena && scrub_on_free && fmode == 3 &&
         reserve_b <= ((size_t)16 << 30) && trace == NULL && !bt4_on;
}
// G-5: exact-size front-cache stays ON under Arm P (poison >= 0) and OFF in Arm I (initcheck).
inline bool ap_front_eligible() {
  if (!async_pool_eligible() || cap == 0) return false;
  if (g_ap_front_override >= 0) return g_ap_front_override != 0;
  static const bool env_on = [] {
    const char* fc = getenv("DEVPOOL_FRONT_CACHE");
    return fc && fc[0] == '1';
  }();
  if (!env_on) return false;
  if (poison < 0) {
    static const bool arm_i = [] {
      const char* cb = getenv("ZKML_OZAKI_CUBLAS");
      const char* pm = getenv("ZKML_OZAKI_POOL_MIB");
      return cb && cb[0] == '0' && pm && pm[0] == '0';
    }();
    if (arm_i) return false;
  }
  return true;
}
bool ensure_async_pool_locked() {
  if (g_async_state == 1) return true;
  if (g_async_state < 0) return false;
  int dev = 0, supp = 0;
  if ((cudaGetDevice)(&dev) != cudaSuccess ||
      (cudaDeviceGetAttribute)(&supp, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess || !supp) {
    (void)(cudaGetLastError)();
    g_async_state = -1;
    return false;
  }
  cudaMemPoolProps props;
  memset(&props, 0, sizeof(props));
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = dev;
  if ((cudaMemPoolCreate)(&g_async_pool, &props) != cudaSuccess || g_async_pool == NULL) {
    (void)(cudaGetLastError)();
    g_async_pool = NULL;
    g_async_state = -1;
    return false;
  }
  uint64_t thr = ~0ull;
  (void)(cudaMemPoolSetAttribute)(g_async_pool, cudaMemPoolAttrReleaseThreshold, &thr);
  if ((cudaStreamCreateWithFlags)(&g_pool_stream, cudaStreamNonBlocking) != cudaSuccess || g_pool_stream == NULL) {
    (void)(cudaGetLastError)();
    (void)(cudaMemPoolDestroy)(g_async_pool);
    g_async_pool = NULL;
    g_pool_stream = NULL;
    g_async_state = -1;
    return false;
  }
  g_async_state = 1;
  return true;
}
void ap_refresh_stats_locked(bool maybe_trim) {
  if (g_async_state != 1 || g_async_pool == NULL) return;
  if (ap_fast_unsynced) {
    if ((cudaStreamSynchronize)(g_pool_stream) == cudaSuccess) ap_fast_unsynced = false;
    else (void)(cudaGetLastError)();
  }
  uint64_t res = 0, used = 0;
  if ((cudaMemPoolGetAttribute)(g_async_pool, cudaMemPoolAttrReservedMemCurrent, &res) == cudaSuccess &&
      (cudaMemPoolGetAttribute)(g_async_pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess) {
    if (res > ap_res_peak) ap_res_peak = (size_t)res;
    if (maybe_trim && res > ASYNC_POOL_TRIM_CAP && res > used + ((size_t)4 << 30)) {
      const size_t keep = std::max<size_t>(ASYNC_POOL_TRIM_TARGET, (size_t)used);
      if (keep < (size_t)res) {
        unsigned long long tt0 = prof ? now_ns() : 0;
        (void)(cudaMemPoolTrimTo)(g_async_pool, keep);
        if (prof) ns_ap_trim += now_ns() - tt0;
        n_ap_trim++;
        if ((cudaMemPoolGetAttribute)(g_async_pool, cudaMemPoolAttrReservedMemCurrent, &res) != cudaSuccess) {
          (void)(cudaGetLastError)();
        }
      }
    }
    if ((size_t)res > ap_res_last) note_driver_malloc((size_t)res - ap_res_last);
    else if (ap_res_last > (size_t)res) note_driver_free(ap_res_last - (size_t)res);
    ap_res_last = (size_t)res;
    ap_idle_cached = res > used ? (size_t)(res - used) : 0;
    sync_idle_atomic();
  } else {
    (void)(cudaGetLastError)();
  }
}
[[noreturn]] void scrub_abort(const char* where);
// Bytes of [p, p+n) that read back nonzero, or -1 on a CUDA error. The caller holds the lock and has synced
// the stream that zeroed the block.
long long ap_readback_block_locked(const void* p, size_t n) {
  if (!nz_begin_locked() || !nz_add_locked(p, n)) {
    (void)(cudaStreamSynchronize)(cudaStreamLegacy);
    (void)(cudaGetLastError)();
    return -1;
  }
  return nz_end_locked();
}
void ap_front_evict_locked(size_t target_b) {
  if (g_async_state != 1 || g_async_pool == NULL || ap_front.empty()) return;
  bool any = false;
  for (auto it = ap_front.begin(); it != ap_front.end() && ap_front_b > target_b;) {
    while (!it->second.empty() && ap_front_b > target_b) {
      void* fp = it->second.back();
      it->second.pop_back();
      const size_t bn = it->first;
      ap_front_b -= std::min(ap_front_b, bn);
      if (plant_mode != 0 || test_fail) {
        if (zkml_real_memset_async(fp, 0, bn, g_pool_stream) != cudaSuccess)
          scrub_abort("async_pool front evict scrub");
      }
      if ((cudaFreeAsync)(fp, g_pool_stream) != cudaSuccess)
        scrub_abort("async_pool front evict free");
      n_ap_front_evict++;
      any = true;
    }
    if (it->second.empty()) it = ap_front.erase(it);
    else ++it;
  }
  if (any) {
    if ((cudaStreamSynchronize)(g_pool_stream) != cudaSuccess)
      scrub_abort("async_pool front evict sync");
    ap_refresh_stats_locked(false);
  }
}

// Zero and free (or park in bounded ap_front) every pending block with seq < upto; the caller holds the lock
// and has synced the device (or synced common_s with every tracked stream idle). verify: read each block back
// after its zero fill (also forced under poison and the test capture switch). A nonzero or failed read-back is
// fatal unless `report`.
// G-5: admission to ap_front happens ONLY here, AFTER sync + zero fill + clean read-back (never plant 5).
long long ap_drain_after_devsync_locked(unsigned long long upto, bool verify = false, bool report = false,
                                        bool allow_front = true) {
  if (g_async_state != 1 || g_async_pool == NULL || ap_pending.empty()) return 0;
  const bool vfy = verify || poison >= 0 || g_ap_capture != 0;
  const bool fatal = !report && g_ap_capture == 0;
  long long bad_total = 0;
  bool read_err = false, did = false, parked_any = false;
  while (!ap_pending.empty() && ap_pending.front().seq < upto) {
    ApPend e = ap_pending.front();
    ap_pending.pop_front();
    ap_pending_b -= e.n;
    bool zero_ok = (plant_mode != 5) && !test_fail;
    if (plant_mode == 5) {
      // planted fault: the zero fill is skipped (the read-back must see it)
    } else if (!e.caller_scrubbed || plant_mode != 0) {
      if (zkml_real_memset_async(e.p, 0, e.n, g_pool_stream) != cudaSuccess)
        scrub_abort("async_pool scrub on drain");
    }
    if (vfy) {
      if ((cudaStreamSynchronize)(g_pool_stream) != cudaSuccess) scrub_abort("async_pool drain sync before read-back");
      const long long b = ap_readback_block_locked(e.p, e.n);
      n_ap_vblocks++;
      if (b < 0) {
        n_ap_vfail++; n_scrub_fail++; read_err = true; zero_ok = false;
        if (fatal) scrub_abort("async_pool read-back copy");
      } else {
        n_ap_vbytes += e.n;
        if (b > 0) {
          n_ap_vbad += (unsigned long long)b; bad_total += b; n_scrub_fail++; zero_ok = false;
          fprintf(stderr, "[DEVPOOL] SCRUB FAILED: async_pool block of %zu bytes read back %lld nonzero bytes after its zero fill\n", e.n, b);
          if (fatal) scrub_abort("async_pool read-back found nonzero bytes");
        }
      }
    }
    const bool can_park = allow_front && !verify && zero_ok &&
                          ap_front_eligible() &&
                          e.n > ASYNC_POOL_MIN && e.n <= AP_FRONT_MAX_BLOCK &&
                          ap_front_b + e.n <= AP_FRONT_CAP;
    if (can_park) {
      ap_front[e.n].push_back(e.p);
      ap_front_b += e.n;
      n_ap_front_parked++;
      parked_any = true;
    } else {
      if ((cudaFreeAsync)(e.p, g_pool_stream) != cudaSuccess)
        scrub_abort("async_pool free on drain");
      did = true;
    }
  }
  if (did || parked_any) {
    if ((cudaStreamSynchronize)(g_pool_stream) != cudaSuccess)
      scrub_abort("async_pool drain sync");
    ap_fast_unsynced = false;
    n_ap_drains++;
    ap_refresh_stats_locked(false);
  }
  return read_err ? -1 : bad_total;
}
bool ap_streams_idle_locked() {
  for (auto t : streams) if ((cudaStreamQuery)(t) != cudaSuccess) return false;
  return true;
}
void ap_sync_and_drain_locked(std::unique_lock<std::mutex>& g, bool allow_front = true) {
  if (ap_pending.empty()) return;
  unsigned long long td0 = prof ? now_ns() : 0;
  unsigned long long upto = ap_pending.back().seq + 1;
  bool all_same_scrub = (plant_mode == 0);
  cudaStream_t common_s = ap_pending.front().scrub_stream;
  for (const auto& e : ap_pending) {
    if (e.seq >= upto) break;
    if (!e.caller_scrubbed || e.scrub_stream != common_s) {
      all_same_scrub = false;
      break;
    }
  }
  if (all_same_scrub && (common_s == cudaStreamPerThread || !ap_streams_idle_locked()))
    all_same_scrub = false;
  g.unlock();
  cudaError_t se = all_same_scrub ? (cudaStreamSynchronize)(common_s) : (cudaDeviceSynchronize)();
  g.lock();
  if (se != cudaSuccess) scrub_abort("async_pool devsync before drain");
  ap_drain_after_devsync_locked(upto, false, false, allow_front);
  if (prof) ns_ap_drain += now_ns() - td0;
}
unsigned long long n_ap_room = 0, n_ap_room_checks = 0, n_ap_room_skip = 0, n_ap_room_growth = 0;
bool ap_force_room_check = false;
// Returns true if cudaMemGetInfo was short-circuited (caller must verify reserved did not grow, G-11).
bool ap_make_room_locked(std::unique_lock<std::mutex>& g, size_t n) {
  if (n < AP_ROOM_MIN || g_async_state != 1 || g_async_pool == NULL) return false;
  if (!ap_force_room_check && ap_idle_cached >= n) {
    n_ap_room_skip++;
    return true;
  }
  ap_force_room_check = false;
  n_ap_room_checks++;
  size_t fr = 0, tot = 0;
  if ((cudaMemGetInfo)(&fr, &tot) != cudaSuccess) { (void)(cudaGetLastError)(); return false; }
  if (fr >= n + AP_HEAD) return false;
  unsigned long long tr0 = prof ? now_ns() : 0;
  n_ap_room++;
  ap_front_evict_locked(0);
  if (!ap_pending.empty()) ap_sync_and_drain_locked(g, false);
  g.unlock();
  call_ext_trims_unlocked();
  g.lock();
  if (prof) ns_ap_room += now_ns() - tr0;
  return false;
}
FencePtr fence_new() {
  FencePtr f = make_fence();
  if (fmode == 0) {
    void* cx = cur_ctx();
    cudaEvent_t e = ev_get();
    if (cx && e && p_ctx_rec(cx, e) == 0) { f->ev.push_back(e); f->st.push_back(NULL); n_ev_rec++; return f; }
    if (e) evfree.push_back(e);
  } else if (fmode == 1) {
    bool ok = true;
    auto rec = [&](cudaStream_t t) {
      cudaEvent_t e = ev_get();
      if (e == NULL || (cudaEventRecord)(e, t) != cudaSuccess) { ok = false; (void)(cudaGetLastError)(); return; }
      f->ev.push_back(e); f->st.push_back(t); n_ev_rec++;
    };
    rec(cudaStreamLegacy);
    for (auto t : streams) rec(t);
    if (ok) return f;
  }
  n_drain++;
  (void)(cudaDeviceSynchronize)();   // device mode, or a failed record: the free is ordered by a full drain
  for (auto e : f->ev) evfree.push_back(e);
  f->ev.clear(); f->st.clear();
  return f;
}
// Queue the waits of a new tenant's consumer streams (no host sync).
void fence_wait(std::vector<FencePtr>& fn) {
  for (auto& f : fn) {
    if (!f) continue;
    bool done = true;
    for (auto e : f->ev) { n_ev_query++; if ((cudaEventQuery)(e) != cudaSuccess) { done = false; break; } }
    (void)(cudaGetLastError)();
    if (done) continue;
    if (fmode == 0) {
      void* cx = cur_ctx();
      for (auto e : f->ev) { if (!cx || p_ctx_wait(cx, e) != 0) { n_drain++; (void)(cudaDeviceSynchronize)(); } n_waits_ctx++; a_waits_inc(); }
    } else {
      std::vector<cudaStream_t> cons; cons.push_back(cudaStreamLegacy);
      for (auto t : streams) cons.push_back(t);
      for (auto t : cons)
        for (size_t i = 0; i < f->ev.size(); i++)
          if (f->st[i] != t) { (void)(cudaStreamWaitEvent)(t, f->ev[i], 0); a_waits_inc(); }
    }
    (void)(cudaGetLastError)();
  }
  fn.clear();
}
// A failed scrub must not go unnoticed: name it and stop (fail closed).
[[noreturn]] void scrub_abort(const char* where) {
  n_scrub_fail++;
  fprintf(stderr, "[DEVPOOL] SCRUB FAILED at %s: idle device blocks may keep old bytes; aborting\n", where);
  fflush(stderr);
  abort();
}

// The fence of a freed range. With scrub on free the scrub runs on the legacy stream after all
// earlier work on the block (waited by event), and the fence is recorded AFTER the scrub, so a
// new tenant on any stream cannot have its bytes zeroed by the old block's scrub.
FencePtr free_fence(void* p, size_t n) {
  if (!scrub_on_free) return fence_new();
  FencePtr use = fence_new();
  for (auto e : use->ev) (void)(cudaStreamWaitEvent)(cudaStreamLegacy, e, 0);
  if (test_fail || zkml_real_memset_async(p, 0, n, cudaStreamLegacy) != cudaSuccess) scrub_abort("scrub on free");
  return fence_new();
}

cudaError_t scrub_block(void* p, size_t n) {
  if (test_fail) return cudaErrorUnknown;
  cudaError_t e = zkml_real_memset_async(p, 0, n, cudaStreamLegacy);
  if (e != cudaSuccess) return e;
  return (cudaDeviceSynchronize)();
}

void ensure_scrub_ev_synced(const char* where) {
  const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
  if (g_scrub_synced_gen.load(std::memory_order_acquire) >= gen) return;
  if ((cudaStreamSynchronize)(cudaStreamLegacy) != cudaSuccess) scrub_abort(where);
  mark_scrub_synced_upto(gen);
}

void scrub_free_vec(const std::vector<DropItem>& batch, const char* where) {
  if (batch.empty()) return;
  if (test_fail) scrub_abort(where);
  bool need_dev_sync = false;
  for (const auto& b : batch) {
    if (!b.scrubbed || plant_mode != 0) {
      if (zkml_real_memset_async(b.p, 0, b.n, cudaStreamLegacy) != cudaSuccess) scrub_abort(where);
      need_dev_sync = true;
    }
  }
  if (need_dev_sync) {
    const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
    if ((cudaDeviceSynchronize)() != cudaSuccess) scrub_abort(where);
    mark_scrub_synced_upto(gen);
  } else {
    ensure_scrub_ev_synced(where);
  }
  for (const auto& b : batch) (void)(cudaFree)(b.p);
}

void release_empty_segs_locked();
size_t partial_trim_locked(size_t deficit, bool allow_big = true);
void trim_locked() {
  const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
  cudaError_t se = plant_mode == 3 ? cudaSuccess : (cudaDeviceSynchronize)();
  if (se != cudaSuccess) { n_sync_fail++; (void)(cudaGetLastError)(); fprintf(stderr, "[DEVPOOL] device sync failed in trim: pending frees stay pending\n"); }
  else { if (plant_mode != 3) mark_scrub_synced_upto(gen); release_pending_upto(~0ull); release_empty_segs_locked(); }
  std::vector<DropItem> drop;
  for (auto& kv : cache) {
    for (auto& c : kv.second) drop.push_back({c.p, kv.first, c.scrubbed});
    kv.second.clear();
  }
  cache.clear();
  idle = 0;
  for (auto& kv : big_cache) {
    for (auto& c : kv.second) drop.push_back({c.p, kv.first, c.scrubbed});
    kv.second.clear();
  }
  big_cache.clear();
  big_idle = 0;
  if (g_async_state == 1 && g_async_pool != NULL) {
    // Fail closed (review of W6, F-2): evict parked front-cache blocks, drain pending frees only after a
    // successful device sync, and return idle pool memory.
    ap_front_evict_locked(0);
    if (se == cudaSuccess) {
      ap_drain_after_devsync_locked(~0ull, false, false, false);
      if (ap_fast_unsynced && (cudaStreamSynchronize)(g_pool_stream) == cudaSuccess) ap_fast_unsynced = false;
    }
    unsigned long long tt0 = prof ? now_ns() : 0;
    (void)(cudaMemPoolTrimTo)(g_async_pool, 0);
    if (prof) ns_ap_trim += now_ns() - tt0;
    n_ap_trim++;
    ap_refresh_stats_locked(false);
  }
  sync_idle_atomic();
  n_trim++;
  scrub_free_vec(drop, "trim");
}

// ---- segmented proof arena (ZKML_DEVPOOL_ARENA=1, needs ZKML_DEVPOOL=1 and the guard hook) ----
// Requests up to SEG/2 bytes are served from segments taken from the driver once and given back when
// their last tenant is freed. A freed range keeps a fence (events on the legacy stream and every
// wrapped stream); the next tenant's consumer streams wait on it, no host sync.
struct Hole { size_t len; std::vector<FencePtr> fn; };
struct Seg { char* base; size_t size; unsigned tenants; std::map<size_t, Hole> holes; int small; uint8_t all_scrubbed; };
// Requests up to SMALL_MAX go to small segments (SMALL_SEG each): a tiny never-freed block must not pin a big segment.
const size_t SMALL_MAX = 65536, SMALL_SEG = (size_t)8 << 20;
std::vector<Seg*> segs;
struct AOwn { Seg* sg; size_t na, n; };   // na: size rounded to the alignment, n: the request
std::unordered_map<void*, AOwn> aown;
const size_t AARENA = 512;   // arena range alignment (cudaMalloc gives at least 256)
unsigned long long a_alloc = 0, a_free = 0, a_segmalloc = 0, a_segfree = 0, a_fallback = 0, a_big = 0, a_c2p = 0;

bool arena_eligible(const char* site, size_t n) {
  if (n == 0 || n < arena_min) return false;
  if (strncmp(site, "cuda/c2p/", 9) == 0) {
    const size_t c2p_lim = (size_t)32 << 20;
    const bool api_ok = strncmp(site + 9, "c2p_api.cu:", 11) == 0;
    const bool eng_ok = strncmp(site + 9, "c2p_engine.cuh:", 15) == 0 && n <= c2p_lim;
    const bool drv_ok = strncmp(site + 9, "c2p_driver.cuh:", 15) == 0 && n <= c2p_lim;
    if (!api_ok && !eng_ok && !drv_ok) { a_c2p++; return false; }
  }
  if (((n + 511) & ~(size_t)511) > seg_sz / 2) { a_big++; return false; }
  return true;
}
// 0: served; -1: not served (caller uses the normal path); -2: drain the pending frees and retry.
int arena_alloc(size_t n0, void** out, bool may_drain) {
  size_t n = (n0 + AARENA - 1) & ~(AARENA - 1);
  Seg* bs = NULL; std::map<size_t, Hole>::iterator bh; size_t blen = (size_t)-1;
  const int small = n0 <= SMALL_MAX;
  const size_t ssz = small ? SMALL_SEG : seg_sz;
  for (Seg* sg : segs)
    if (sg->small == small)
    for (auto h = sg->holes.begin(); h != sg->holes.end(); ++h)
      if (h->second.len >= n && h->second.len < blen) { bs = sg; bh = h; blen = h->second.len; }
  if (!bs && may_drain && fmode == 3 && pend_arena_b >= n) return -2;   // caller drains, then retries
  bool fresh_seg = false;
  if (!bs) {
    if (big_idle + pend_big_b > 0 && last_free != (size_t)-1 && last_free < ssz + BIG_HEADROOM_FLOOR) {
      size_t freed = partial_trim_locked(ssz + BIG_HEADROOM_FLOOR - last_free, true);
      note_driver_free(freed);
    }
    void* b = NULL;
    cudaError_t e = (cudaMalloc)(&b, ssz);
    if (e != cudaSuccess) { (void)(cudaGetLastError)(); trim_locked(); last_free = (size_t)-1; n_retry++; e = (cudaMalloc)(&b, ssz); }
    if (e != cudaSuccess) {
      (void)(cudaGetLastError)(); a_fallback++;
      if (a_fallback <= 8) fprintf(stderr, "[DEVPOOL] FALLBACK #%llu: arena segment cudaMalloc of %zu bytes failed (request %zu bytes): plain cudaMalloc used\n", a_fallback, ssz, n0);
      return -1;
    }
    note_driver_malloc(ssz);
    Seg* sg = new Seg{(char*)b, ssz, 0, {}, small, 1};
    sg->holes[0] = Hole{ssz, {}};
    segs.push_back(sg); a_segmalloc++; seg_bytes += ssz;
    bs = sg; bh = sg->holes.begin(); fresh_seg = true;
  }
  if (!fresh_seg && bs->tenants == 0) {
    if (bs->small) empty_small_segs--; else empty_big_segs--;
    empty_seg_bytes -= bs->size;
  }
  size_t off = bh->first; Hole h = bh->second;
  bs->holes.erase(bh);
  fence_wait(h.fn);
  if (h.len > n) bs->holes[off + n] = Hole{h.len - n, {}};
  bs->tenants++;
  void* p = bs->base + off;
  aown[p] = AOwn{bs, n, n0}; arena_live += n0; a_alloc++;
  *out = p;
  return 0;
}
void arena_release_range(Seg* sg, void* p, size_t n, FencePtr f, std::vector<DropItem>* seg_drop = nullptr, uint8_t range_scrubbed = 0) {
  if (!range_scrubbed) sg->all_scrubbed = 0;
  size_t off = (char*)p - sg->base;
  Hole h{n, {}};
  if (f && !f->ev.empty()) h.fn.push_back(f);
  auto nx = sg->holes.find(off + n);
  if (nx != sg->holes.end()) { h.len += nx->second.len; for (auto& x : nx->second.fn) h.fn.push_back(x); sg->holes.erase(nx); }
  auto pv = sg->holes.lower_bound(off);
  if (pv != sg->holes.begin()) {
    --pv;
    if (pv->first + pv->second.len == off) { off = pv->first; h.len += pv->second.len; for (auto& x : pv->second.fn) h.fn.push_back(x); sg->holes.erase(pv); }
  }
  sg->holes[off] = h;
  if (--sg->tenants == 0) {
    bool keep_it = false;
    if (hooked) {
      const size_t eff_free = (last_free == (size_t)-1) ? (size_t)-1 : (last_free + big_idle + pend_big_b);
      if (keep_segs_set) keep_it = (keep_segs != 0) && reserve_ok(sg->size);
      else if (reserve_ok(sg->size))
        keep_it = sg->small ? (empty_small_segs < DEFAULT_KEEP_SMALL) : (empty_big_segs < DEFAULT_KEEP_BIG);
      else if (eff_free >= ((size_t)4096 << 20))
        keep_it = sg->small ? (empty_small_segs < DEFAULT_KEEP_SMALL) : (empty_big_segs < 8);
    }
    if (keep_it) {
      if (sg->small) empty_small_segs++; else empty_big_segs++;
      empty_seg_bytes += sg->size;
    } else {
      if (seg_drop) {
        seg_drop->push_back({sg->base, sg->size, sg->all_scrubbed});
      } else {
        if (sg->all_scrubbed && !test_fail && plant_mode == 0) {
          ensure_scrub_ev_synced("segment release");
        } else {
          if (scrub_block(sg->base, sg->size) != cudaSuccess) scrub_abort("segment release");
        }
        (void)(cudaFree)(sg->base);
      }
      seg_bytes -= sg->size; a_segfree++;
      note_driver_free(sg->size);
      segs.erase(std::remove(segs.begin(), segs.end(), sg), segs.end());
      delete sg;
    }
  }
}
// Segments kept empty by ZKML_DEVPOOL_KEEP_SEGS or bounded default retention: scrub, then give them back.
void release_empty_segs_locked() {
  std::vector<DropItem> drop;
  for (size_t i = 0; i < segs.size();) {
    Seg* sg = segs[i];
    if (sg->tenants != 0) { i++; continue; }
    if (sg->small && empty_small_segs > 0) empty_small_segs--;
    else if (!sg->small && empty_big_segs > 0) empty_big_segs--;
    if (empty_seg_bytes >= sg->size) empty_seg_bytes -= sg->size; else empty_seg_bytes = 0;
    drop.push_back({sg->base, sg->size, sg->all_scrubbed});
    seg_bytes -= sg->size; a_segfree++;
    segs.erase(segs.begin() + i);
    delete sg;
  }
  scrub_free_vec(drop, "segment release");
}
// Evict only enough blocks to cover `deficit`, protecting >= 4 GiB and >= 12 GiB
// blocks until smaller big_cache, empty segments, and small cache are exhausted.
size_t partial_trim_locked(size_t deficit, bool allow_big) {
  if (!pending.empty()) {
    const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
    cudaError_t se = plant_mode == 3 ? cudaSuccess : (cudaDeviceSynchronize)();
    if (se != cudaSuccess) {
      n_sync_fail++;
      (void)(cudaGetLastError)();
      fprintf(stderr, "[DEVPOOL] device sync failed in proactive trim: pending frees stay pending\n");
    } else {
      if (plant_mode != 3) mark_scrub_synced_upto(gen);
      release_pending_upto(~0ull);
    }
  }
  std::vector<DropItem> drop;
  size_t freed = 0;
  auto evict_big_tier = [&](size_t max_sz_excl) {
    while (freed < deficit && !big_cache.empty()) {
      const size_t rem = deficit - freed;
      size_t fit_sz = 0;
      size_t lru_sz = 0;
      unsigned long long lru_seq = ~0ull;
      for (auto& kv : big_cache) {
        if (kv.second.empty() || kv.first >= max_sz_excl) continue;
        if (kv.first >= rem && (fit_sz == 0 || kv.first < fit_sz)) fit_sz = kv.first;
        if (kv.second.front().seq < lru_seq) {
          lru_seq = kv.second.front().seq;
          lru_sz = kv.first;
        }
      }
      const size_t pick = fit_sz ? fit_sz : lru_sz;
      if (pick == 0) break;
      auto& dq = big_cache[pick];
      drop.push_back({dq.front().p, pick, dq.front().scrubbed});
      dq.pop_front();
      if (dq.empty()) big_cache.erase(pick);
      big_idle -= pick; n_evict++;
      freed += pick;
    }
  };
  if (allow_big) evict_big_tier((size_t)4 << 30);
  for (int pass = 0; pass < 2 && freed < deficit; pass++) {
    const int want_small = pass;
    for (size_t i = 0; i < segs.size() && freed < deficit;) {
      Seg* sg = segs[i];
      if (sg->tenants != 0 || sg->small != want_small) { i++; continue; }
      if (sg->small && empty_small_segs > 0) empty_small_segs--;
      else if (!sg->small && empty_big_segs > 0) empty_big_segs--;
      if (empty_seg_bytes >= sg->size) empty_seg_bytes -= sg->size; else empty_seg_bytes = 0;
      drop.push_back({sg->base, sg->size, sg->all_scrubbed});
      seg_bytes -= sg->size; a_segfree++;
      freed += sg->size;
      segs.erase(segs.begin() + i);
      delete sg;
    }
  }
  while (freed < deficit && !cache.empty()) {
    size_t best_sz = 0; unsigned long long best_seq = ~0ull;
    for (auto& kv : cache) {
      if (!kv.second.empty() && kv.second.front().seq < best_seq) {
        best_seq = kv.second.front().seq; best_sz = kv.first;
      }
    }
    if (best_sz == 0) break;
    auto& dq = cache[best_sz];
    drop.push_back({dq.front().p, best_sz, dq.front().scrubbed});
    dq.pop_front();
    if (dq.empty()) cache.erase(best_sz);
    idle -= best_sz; n_evict++;
    freed += best_sz;
  }
  if (allow_big && freed < deficit) evict_big_tier((size_t)12 << 30);
  if (allow_big && freed < deficit) evict_big_tier((size_t)-1);
  sync_idle_atomic();
  if (!drop.empty()) {
    n_trim++;
    scrub_free_vec(drop, "proactive_trim");
  }
  return freed;
}
void arena_free(void* p, uint8_t caller_scrubbed) {
  auto it = aown.find(p);
  Seg* sg = it->second.sg; size_t n = it->second.na;
  arena_live -= it->second.n; aown.erase(it); a_free++;
  if (fmode == 3 && plant_mode == 1) { arena_release_range(sg, p, n, nullptr, nullptr, 0); return; }   // test plant: reuse before the sync
  if (fmode == 3) {
    pending.push_back(Pend{p, sg, n, 1, pend_seq++, caller_scrubbed}); pend_arena_b += n; n_deferred++;
    if (pend_arena_b + pend_cache_b > pend_peak_b) pend_peak_b = pend_arena_b + pend_cache_b;
    return;
  }
  arena_release_range(sg, p, n, free_fence(p, n), nullptr, (scrub_on_free && !test_fail && plant_mode == 0) ? 1 : 0);
}
// Called with mu held after a cudaDeviceSynchronize that started after every non-async free with seq < upto.
void release_pending_upto(unsigned long long upto) {
  std::vector<Pend> out;
  while (!pending.empty() && pending.front().seq < upto) { out.push_back(pending.front()); pending.pop_front(); }
  if (out.empty()) return;
  n_released += out.size();
  const uint8_t scrub_ok = (scrub_on_free && !test_fail && plant_mode == 0) ? 1 : 0;
  if (scrub_on_free) {
    bool any_scrub = false;
    for (auto& d : out) {
      if (test_fail) scrub_abort("scrub on free");
      if (!d.scrubbed || plant_mode != 0) {
        if (zkml_real_memset_async(d.p, 0, d.n, cudaStreamLegacy) != cudaSuccess)
          scrub_abort("scrub on free");
        any_scrub = true;
      }
    }
    if (any_scrub) {
      bool ev_ok = (g_scrub_ev != NULL) ||
                   ((cudaEventCreateWithFlags)(&g_scrub_ev, cudaEventDisableTiming) == cudaSuccess && g_scrub_ev != NULL);
      if (ev_ok && (cudaEventRecord)(g_scrub_ev, cudaStreamLegacy) == cudaSuccess) {
        bool waits_ok = true;
        for (auto s : streams) {
          if ((cudaStreamWaitEvent)(s, g_scrub_ev, 0) != cudaSuccess) { waits_ok = false; break; }
        }
        if (waits_ok) {
          g_scrub_gen.fetch_add(1, std::memory_order_release);
        } else {
          (void)(cudaGetLastError)();
          if ((cudaStreamSynchronize)(cudaStreamLegacy) != cudaSuccess) scrub_abort("scrub on free sync");
          mark_scrub_synced_upto(g_scrub_gen.load(std::memory_order_acquire));
        }
      } else {
        (void)(cudaGetLastError)();
        if ((cudaStreamSynchronize)(cudaStreamLegacy) != cudaSuccess) scrub_abort("scrub on free sync");
        mark_scrub_synced_upto(g_scrub_gen.load(std::memory_order_acquire));
      }
    }
  }
  std::vector<DropItem> seg_drop;
  for (auto& d : out) {
    if (d.arena == 1) {
      pend_arena_b -= d.n;
      arena_release_range(d.sg, d.p, d.n, nullptr, &seg_drop, (scrub_ok || d.scrubbed) ? 1 : 0);
    } else if (d.arena == 2) {
      pend_big_b -= d.n;
      auto pc = pend_big_cnt.find(d.n);
      if (pc != pend_big_cnt.end()) { if (--pc->second == 0) pend_big_cnt.erase(pc); }
      Cached c; c.p = d.p; c.seq = ++cache_lru_seq; c.scrubbed = (scrub_ok || d.scrubbed) ? 1 : 0;
      big_cache[d.n].push_back(std::move(c));
      big_idle += d.n;
    } else {
      pend_cache_b -= d.n;
      auto pc = pend_cache_cnt.find(d.n);
      if (pc != pend_cache_cnt.end()) { if (--pc->second == 0) pend_cache_cnt.erase(pc); }
      Cached c; c.p = d.p; c.seq = ++cache_lru_seq; c.scrubbed = (scrub_ok || d.scrubbed) ? 1 : 0;
      cache[d.n].push_back(std::move(c));
      idle += d.n;
    }
  }
  scrub_free_vec(seg_drop, "segment release");
  sync_idle_atomic();
}

// Device free memory, sampled: big_cache is evictable on demand, so reserve_ok
// counts effective free = last_free + big_idle + pend_big_b against effective floor.
bool reserve_ok(size_t n) {
  const size_t rfloor = effective_reserve_floor();
  if (rfloor == 0) return true;
  const size_t eff0 = (last_free == (size_t)-1) ? 0 : (last_free + big_idle + pend_big_b);
  if (last_free == (size_t)-1 || eff0 < rfloor + ((size_t)512 << 20) ||
      (n >= ((size_t)256 << 20) && ++since_info >= 64) || ++since_info >= 512) {
    since_info = 0;
    size_t f = 0, t = 0;
    unsigned long long t0 = PROF_EARLY ? now_ns() : 0;
    if ((cudaMemGetInfo)(&f, &t) == cudaSuccess) { last_free = f; last_total = t; sync_last_free_atomic(); }
    else { (void)(cudaGetLastError)(); last_free = 0; sync_last_free_atomic(); }
    n_info++;
    if (PROF_EARLY) ns_info += now_ns() - t0;
  }
  return (last_free + big_idle + pend_big_b) >= rfloor;
}

void note_total() {
  size_t tot = live_b - arena_live + seg_bytes + idle + pend_cache_b + big_idle + pend_big_b + ap_idle_cached + ap_pending_b + ap_front_b;
  if (tot > peak_total) peak_total = tot;
}

// Test gate (D-1 gate 4): every block handed out, cached or fresh, starts
// filled with the poison byte, after all prior work on it finished.
int poison_fill(void* p, size_t n) {
  if (poison < 0 || n == 0) return 0;
  if (zkml_real_memset(p, poison, n) != cudaSuccess) return -1;
  return (cudaDeviceSynchronize)() == cudaSuccess ? 0 : -1;
}

int lg(size_t n) { int k = 0; while (n > 1) { n >>= 1; k++; } return k; }
}  // namespace

extern "C" int zkml_pool_stream_new_c(cudaStream_t* s, unsigned flags, int prio) {
  cudaError_t e = (prio & 0x40000000) ? (cudaStreamCreateWithPriority)(s, flags, prio & 0xffff)
                                       : (cudaStreamCreateWithFlags)(s, flags);
  if (e == cudaSuccess && s != NULL) {
    std::lock_guard<std::mutex> g(mu);
    if (g_scrub_ev != NULL && g_scrub_synced_gen.load(std::memory_order_acquire) < g_scrub_gen.load(std::memory_order_acquire))
      (void)(cudaStreamWaitEvent)(*s, g_scrub_ev, 0);
    streams.push_back(*s);
  }
  return (int)e;
}

extern "C" int zkml_pool_stream_del_c(cudaStream_t s) {
  { std::lock_guard<std::mutex> g(mu); streams.erase(std::remove(streams.begin(), streams.end(), s), streams.end()); }
  return (int)(cudaStreamDestroy)(s);
}

extern "C" int zkml_pool_meminfo_c(size_t* f, size_t* t) {
  g_mi_calls.fetch_add(1, std::memory_order_relaxed);
  size_t rf = 0, rt = 0;
  const unsigned long long tmi0 = now_ns();
  cudaError_t e = (cudaMemGetInfo)(&rf, &rt);
  g_mi_real.fetch_add(1, std::memory_order_relaxed);
  g_mi_real_ns.fetch_add(now_ns() - tmi0, std::memory_order_relaxed);
  if (e == cudaSuccess) {
    g_last_free.store(rf, std::memory_order_relaxed);
    g_last_total.store(rt, std::memory_order_relaxed);
    if (f != NULL) {
      const size_t add = g_idle_plus_pend.load(std::memory_order_relaxed);
      *f = (rf + add > rt) ? rt : (rf + add);
    }
    if (t != NULL) *t = rt;
  }
  return (int)e;
}

extern "C" int zkml_pool_malloc_c(void** out, size_t n, const char* site) {
  if (out == NULL) return (int)cudaErrorInvalidValue;
  unsigned long long tw0 = PROF_EARLY ? now_ns() : 0;
  std::unique_lock<std::mutex> g(mu);
  if (PROF_EARLY) ns_wait += now_ns() - tw0;
  init();
  if (bad) { *out = NULL; return (int)cudaErrorInvalidValue; }
  if (n > ASYNC_POOL_MIN && async_pool_eligible() && ensure_async_pool_locked()) {
    unsigned long long ta0 = prof ? now_ns() : 0;
    // G-5: exact-size front-cache hand-out (fed ONLY after devsync + zero-fill + clean read-back).
    if (ap_front_b >= n && n <= AP_FRONT_MAX_BLOCK && ap_front_eligible()) {
      auto fit = ap_front.find(n);
      if (fit != ap_front.end() && !fit->second.empty()) {
        void* fp = fit->second.back();
        fit->second.pop_back();
        if (fit->second.empty()) ap_front.erase(fit);
        ap_front_b -= n;
        sync_idle_atomic();
        if (poison_fill(fp, n) != 0) {
          (void)(cudaGetLastError)();
          (void)(cudaFreeAsync)(fp, g_pool_stream);
          (void)(cudaStreamSynchronize)(g_pool_stream);
          ap_refresh_stats_locked(false);
          *out = NULL;
          return (int)cudaErrorUnknown;
        }
        n_ap_alloc++;
        n_ap_front_hits++;
        async_live[fp] = n;
        live[fp] = n;
        live_b += n;
        note_total();
        tr_malloc(site, n, fp);
        unsigned long long dta = prof ? now_ns() - ta0 : 0;
        if (prof) {
          ns_ap_alloc += dta;
          msx[fp] = Ms();
          if (n >= BIG) bigm[fp] = BigMeta{site, now_ns_fwd() - dta, dta};
          Site& st = msite[site]; st.calls++; st.hits++; st.bytes += n; st.ns += dta; note_size(st, n);
          hist[lg(n)]++; hhit[lg(n)]++;
        }
        *out = fp;
        return 0;
      }
    }
    const bool room_skipped = ap_make_room_locked(g, n);
    const size_t res_before = ap_res_last;
    const size_t pend_cap = (ap_idle_cached >= n + AP_PEND_IDLE_HEADROOM)
                                ? AP_PEND_IDLE_MAX
                                : AP_PEND_MAX;
    if (!ap_pending.empty() &&
        ((ap_idle_cached < n && ap_res_last + n > ASYNC_POOL_SOFT_CAP) ||
         ap_pending_b >= pend_cap)) {
      ap_sync_and_drain_locked(g);
    }
    void* ap = NULL;
    cudaError_t ae = (cudaMallocFromPoolAsync)(&ap, n, g_async_pool, g_pool_stream);
    if (ae == cudaErrorMemoryAllocation) {
      (void)(cudaGetLastError)();
      if (ap_front_b > 0 || !ap_pending.empty()) {
        ap_front_evict_locked(0);
        if (!ap_pending.empty()) ap_sync_and_drain_locked(g, false);
        ae = (cudaMallocFromPoolAsync)(&ap, n, g_async_pool, g_pool_stream);
      }
      if (ae == cudaErrorMemoryAllocation) {
        (void)(cudaGetLastError)();
        g.unlock();
        call_ext_trims_unlocked();
        g.lock();
        ap_front_evict_locked(0);
        if (!ap_pending.empty()) ap_sync_and_drain_locked(g, false);
        n_ap_oom++;
        n_retry++;
        ae = (cudaMallocFromPoolAsync)(&ap, n, g_async_pool, g_pool_stream);
      }
      if (ae == cudaErrorMemoryAllocation) {
        (void)(cudaGetLastError)();
        // trim_locked drains the pending frees after its own successful device sync and trims the pool (F-2):
        // no second drain here, so a failed sync leaves them pending.
        trim_locked();
        ae = (cudaMallocFromPoolAsync)(&ap, n, g_async_pool, g_pool_stream);
      }
    }
    if (ae == cudaSuccess && ap != NULL) {
      if ((cudaStreamSynchronize)(g_pool_stream) != cudaSuccess) {
        (void)(cudaGetLastError)();
        (void)(cudaFreeAsync)(ap, g_pool_stream);
        (void)(cudaStreamSynchronize)(g_pool_stream);
        *out = NULL;
        return (int)cudaErrorUnknown;
      }
      ap_fast_unsynced = false;
      // G-11: if ap_make_room_locked short-circuited, verify reserved memory did not grow;
      // on any growth force real cudaMemGetInfo on the next >= 128 MiB allocation.
      if (room_skipped) {
        uint64_t res_after = 0;
        if ((cudaMemPoolGetAttribute)(g_async_pool, cudaMemPoolAttrReservedMemCurrent, &res_after) == cudaSuccess) {
          if ((size_t)res_after > res_before) {
            ap_force_room_check = true;
            n_ap_room_growth++;
          }
          ap_refresh_stats_locked(true);
        } else {
          (void)(cudaGetLastError)();
          ap_force_room_check = true;
        }
      }
      if (poison_fill(ap, n) != 0) {
        (void)(cudaGetLastError)();
        (void)(cudaFreeAsync)(ap, g_pool_stream);
        (void)(cudaStreamSynchronize)(g_pool_stream);
        *out = NULL;
        return (int)cudaErrorUnknown;
      }
      n_ap_alloc++;
      if (!room_skipped && ((n_ap_alloc & 31u) == 0u || n >= ((size_t)16 << 20))) ap_refresh_stats_locked(true);
      async_live[ap] = n;
      live[ap] = n;
      live_b += n;
      note_total();
      tr_malloc(site, n, ap);
      unsigned long long dta = prof ? now_ns() - ta0 : 0;
      if (prof) {
        ns_ap_alloc += dta;
        msx[ap] = Ms();
        if (n >= BIG) bigm[ap] = BigMeta{site, now_ns_fwd() - dta, dta};
        Site& st = msite[site]; st.calls++; st.hits++; st.bytes += n; st.ns += dta; note_size(st, n);
        hist[lg(n)]++; hhit[lg(n)]++;
      }
      *out = ap;
      return 0;
    }
    *out = NULL;
    if (prof) { Site& st = msite[site]; st.calls++; st.bytes += n; note_size(st, n); hist[lg(n)]++; }
    return (int)ae;
  }
  if (arena && on && hooked && arena_eligible(site, n)) {
    void* ap = NULL;
    int rc = arena_alloc(n, &ap, true);
    if (rc == -2) {
      unsigned long long upto = pending.back().seq + 1;
      const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
      g.unlock();
      cudaError_t se = (cudaDeviceSynchronize)();
      g.lock();
      if (se == cudaSuccess) { mark_scrub_synced_upto(gen); n_miss_drains++; release_pending_upto(upto); rc = arena_alloc(n, &ap, false); }
      else { n_sync_fail++; (void)(cudaGetLastError)(); fprintf(stderr, "[DEVPOOL] device sync failed on an arena miss: pending frees stay pending\n"); rc = -1; }
    }
    if (rc == 0) {
      live[ap] = n; live_b += n; note_total(); tr_malloc(site, n, ap);
      if (prof) { Site& st = msite[site]; st.calls++; st.hits++; st.bytes += n; note_size(st, n); hist[lg(n)]++; hhit[lg(n)]++; }
      if (poison_fill(ap, n) != 0) { *out = NULL; return (int)cudaErrorUnknown; }
      *out = ap;
      return 0;
    }
  }
  const size_t sc_lim = small_cache_limit();
  if (on && hooked && n > 0 && n <= sc_lim) {
    auto take_cached = [&]() -> void* {
      auto it = cache.find(n);
      if (it == cache.end() || it->second.empty()) return NULL;
      void* cp = it->second.front().p;
      std::vector<FencePtr> fv{it->second.front().f};
      it->second.pop_front();
      if (it->second.empty()) cache.erase(it);
      fence_wait(fv);
      idle -= n;
      sync_idle_atomic();
      return cp;
    };
    void* cp = take_cached();
    if (!cp && fmode == 3 && !pending.empty()) {
      auto pc = pend_cache_cnt.find(n);
      if (pc != pend_cache_cnt.end() && pc->second > 0) {
        unsigned long long upto = pending.back().seq + 1;
        const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
        g.unlock();
        cudaError_t se = (cudaDeviceSynchronize)();
        g.lock();
        if (se == cudaSuccess) {
          mark_scrub_synced_upto(gen);
          n_miss_drains++;
          release_pending_upto(upto);
          cp = take_cached();
        } else {
          n_sync_fail++; (void)(cudaGetLastError)();
          fprintf(stderr, "[DEVPOOL] device sync failed on a cache miss: pending frees stay pending\n");
        }
      }
    }
    if (cp) {
      live[cp] = n; live_b += n; note_total(); tr_malloc(site, n, cp);
      if (prof) { msx[cp] = Ms(); if (n >= BIG) bigm[cp] = BigMeta{site, now_ns_fwd(), 0}; }
      if (prof) { Site& s = msite[site]; s.calls++; s.hits++; s.bytes += n; note_size(s, n); }
      if (prof) { hist[lg(n)]++; hhit[lg(n)]++; }
      if (poison_fill(cp, n) != 0) { *out = NULL; return (int)cudaErrorUnknown; }
      *out = cp;
      return 0;
    }
  }
  if (on && hooked && big_cache_enabled() && n > sc_lim && n <= BIG_CACHE_MAX) {
    auto take_big = [&]() -> void* {
      auto it = big_cache.find(n);
      if (it == big_cache.end() || it->second.empty()) return NULL;
      void* cp = it->second.front().p;
      std::vector<FencePtr> fv{it->second.front().f};
      it->second.pop_front();
      if (it->second.empty()) big_cache.erase(it);
      fence_wait(fv);
      big_idle -= n;
      sync_idle_atomic();
      return cp;
    };
    void* cp = take_big();
    if (!cp && fmode == 3 && !pending.empty()) {
      auto pc = pend_big_cnt.find(n);
      if (pc != pend_big_cnt.end() && pc->second > 0) {
        unsigned long long upto = pending.back().seq + 1;
        const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
        g.unlock();
        cudaError_t se = (cudaDeviceSynchronize)();
        g.lock();
        if (se == cudaSuccess) {
          mark_scrub_synced_upto(gen);
          n_miss_drains++;
          release_pending_upto(upto);
          cp = take_big();
        } else {
          n_sync_fail++; (void)(cudaGetLastError)();
          fprintf(stderr, "[DEVPOOL] device sync failed on a big cache miss: pending frees stay pending\n");
        }
      }
    }
    if (cp) {
      live[cp] = n; live_b += n; note_total(); tr_malloc(site, n, cp);
      if (prof) { msx[cp] = Ms(); if (n >= BIG) bigm[cp] = BigMeta{site, now_ns_fwd(), 0}; }
      if (prof) { Site& s = msite[site]; s.calls++; s.hits++; s.bytes += n; note_size(s, n); }
      if (prof) { hist[lg(n)]++; hhit[lg(n)]++; }
      if (poison_fill(cp, n) != 0) { *out = NULL; return (int)cudaErrorUnknown; }
      *out = cp;
      return 0;
    }
  }
  const size_t cur_big_b = big_idle + pend_big_b;
  const size_t rfloor = effective_reserve_floor();
  const bool check_big = on && hooked && cur_big_b > 0 && n >= BIG;
  const bool check_small = on && hooked && n >= PROACTIVE_TRIM_MIN && rfloor > 0 &&
                           (idle + pend_cache_b > 0 || empty_seg_bytes > 0 || g_ext_trims_n.load(std::memory_order_relaxed) > 0);
  const size_t big_floor = (reserve_b > 0 && reserve_b < BIG_HEADROOM_FLOOR) ? reserve_b : BIG_HEADROOM_FLOOR;
  const size_t need_big = n + big_floor;
  const size_t need_small = n + rfloor;
  const bool force_probe = reserve_b > ((size_t)100 << 30);
  const bool need_probe = (check_big || check_small) &&
      (force_probe || last_free == (size_t)-1 ||
       (check_big && last_free < need_big + ((size_t)512 << 20)) ||
       (check_small && last_free + cur_big_b < need_small + ((size_t)512 << 20)));
  g.unlock();
  if (need_probe) {
    size_t fr = 0, tot = 0;
    unsigned long long ti0 = PROF_EARLY ? now_ns() : 0;
    const bool ok_mi = (cudaMemGetInfo)(&fr, &tot) == cudaSuccess;
    if (ok_mi) {
      g.lock();
      last_free = fr; last_total = tot; since_info = 0; n_info++;
      sync_last_free_atomic();
      if (PROF_EARLY) ns_info += now_ns() - ti0;
      if (check_big && fr < need_big) {
        const size_t deficit = need_big - fr;
        const size_t freed = partial_trim_locked(deficit, true);
        n_proactive_trim++;
        fr += freed;
        last_free = fr;
        sync_last_free_atomic();
        g.unlock();
        if (freed < deficit) call_ext_trims_unlocked();
      } else if (check_small && (fr + big_idle + pend_big_b) < need_small) {
        const size_t eff = fr + big_idle + pend_big_b;
        const size_t deficit = need_small - eff;
        const size_t freed = partial_trim_locked(deficit, false);
        n_proactive_trim++;
        last_free = fr + freed;
        sync_last_free_atomic();
        g.unlock();
        if (freed < deficit) call_ext_trims_unlocked();
      } else {
        g.unlock();
      }
    } else {
      (void)(cudaGetLastError)();
    }
  }
  unsigned long long t0 = prof ? now_ns() : 0;
  void* p = NULL;
  cudaError_t e = (cudaMalloc)(&p, n);
  if (e != cudaSuccess && on) {
    (void)(cudaGetLastError)();
    call_ext_trims_unlocked();
    g.lock(); trim_locked(); last_free = (size_t)-1; sync_last_free_atomic(); n_retry++; g.unlock();
    e = (cudaMalloc)(&p, n);
  }
  unsigned long long dt = prof ? now_ns() - t0 : 0;
  g.lock();
  if (e == cudaSuccess && poison_fill(p, n) != 0) e = cudaErrorUnknown;
  if (e == cudaSuccess) { note_driver_malloc(n); live[p] = n; live_b += n; note_total(); tr_malloc(site, n, p); if (prof) { msx[p] = Ms(); if (n >= BIG) bigm[p] = BigMeta{site, now_ns_fwd() - dt, dt}; } *out = p; }
  else *out = NULL;
  if (prof) { Site& s = msite[site]; s.calls++; s.bytes += n; s.ns += dt; note_size(s, n); }
  if (prof) hist[lg(n ? n : 1)]++;
  return (int)e;
}

static int zkml_pool_free_impl(void* p, const char* site, uint8_t caller_scrubbed, cudaStream_t scrub_stream) {
  if (p == NULL) return (int)(cudaFree)(p);
  unsigned long long tw1 = PROF_EARLY ? now_ns() : 0;
  std::unique_lock<std::mutex> g(mu);
  if (PROF_EARLY) ns_wait += now_ns() - tw1;
  init();
  auto it = live.find(p);
  if (it == live.end()) { g.unlock(); return (int)(cudaFree)(p); }
  size_t n = it->second;
  tr_free(site, n, p);
  if (prof) {
    auto m = msx.find(p);
    if (m != msx.end()) {
      if (m->second.last_rewrite) { ms_other -= m->second.last; ms_other_calls--; ms_scrub += m->second.last; ms_scrub_calls++; }
      msx.erase(m);
    }
  }
  bool isbig = false; BigMeta bm{nullptr, 0, 0};
  if (prof) { auto b = bigm.find(p); if (b != bigm.end()) { isbig = true; bm = b->second; bigm.erase(b); } }
  auto ait = async_live.find(p);
  if (ait != async_live.end()) {
    unsigned long long tf0 = prof ? now_ns() : 0;
    if (test_fail) scrub_abort("async_pool scrub on free");
    // Fast return when caller already zeroed [p, p+n), scrub_stream is idle, and all tracked streams are idle.
    // Under poison >= 0 or g_ap_capture == 2, verify by read-back before returning to pool.
    if (caller_scrubbed && plant_mode == 0 && g_ap_capture != 1 &&
        (cudaStreamQuery)(scrub_stream) == cudaSuccess && ap_streams_idle_locked()) {
      if (poison >= 0 || g_ap_capture == 2) {
        const long long b = ap_readback_block_locked(p, n);
        n_ap_vblocks++;
        if (b < 0) {
          n_ap_vfail++; n_scrub_fail++;
          if (g_ap_capture != 2) scrub_abort("async_pool fast free read-back copy");
        } else {
          n_ap_vbytes += n;
          if (b > 0) {
            n_ap_vbad += (unsigned long long)b; n_scrub_fail++;
            fprintf(stderr, "[DEVPOOL] SCRUB FAILED: async_pool fast-freed block of %zu bytes read back %lld nonzero bytes\n", n, b);
            if (g_ap_capture != 2) scrub_abort("async_pool fast free read-back found nonzero bytes");
            (void)zkml_real_memset_async(p, 0, n, g_pool_stream);
          }
        }
      }
      if ((cudaFreeAsync)(p, g_pool_stream) != cudaSuccess)
        scrub_abort("async_pool fast free_scrubbed");
      ap_fast_unsynced = true;
      async_live.erase(ait);
      live.erase(it);
      live_b -= n;
      ap_idle_cached = std::min(ap_res_last, ap_idle_cached + n);
      n_ap_free++;
      n_ap_fast_free++;
      sync_idle_atomic();
      unsigned long long dtf = prof ? now_ns() - tf0 : 0;
      if (prof) {
        ns_ap_free += dtf;
        if (isbig) big_note(bm, n, dtf);
        Site& st = fsite[site]; st.calls++; st.hits++; st.bytes += n; st.ns += dtf;
      }
      return 0;
    }
    ap_pending.push_back(ApPend{p, n, ++ap_pend_seq, caller_scrubbed, scrub_stream});
    ap_pending_b += n;
    async_live.erase(ait);
    live.erase(it);
    live_b -= n;
    n_ap_free++;
    sync_idle_atomic();
    unsigned long long dtf = prof ? now_ns() - tf0 : 0;
    if (prof) {
      ns_ap_free += dtf;
      if (isbig) big_note(bm, n, dtf);
      Site& st = fsite[site]; st.calls++; st.hits++; st.bytes += n; st.ns += dtf;
    }
    return 0;
  }
  if (aown.count(p)) {
    arena_free(p, caller_scrubbed);
    live.erase(it); live_b -= n;
    if (prof) { Site& st = fsite[site]; st.calls++; st.hits++; st.bytes += n; }
    return 0;
  }
  std::vector<DropItem> evict;
  const size_t sc_lim = small_cache_limit();
  const bool can_cache = on && !bad && hooked && cap > 0 && n > 0 && n <= sc_lim && n <= cap;
  if (can_cache && !reserve_ok(n)) {
    n_reserve_skip++;
  } else if (can_cache && pend_cache_b + n <= cap) {
    while (idle > 0 && idle + pend_cache_b + n > cap) {
      size_t best_sz = 0; unsigned long long best_seq = ~0ull;
      for (auto& kv : cache) {
        if (!kv.second.empty() && kv.second.front().seq < best_seq) {
          best_seq = kv.second.front().seq; best_sz = kv.first;
        }
      }
      if (best_sz == 0) break;
      auto& dq = cache[best_sz];
      evict.push_back({dq.front().p, best_sz, dq.front().scrubbed});
      dq.pop_front();
      if (dq.empty()) cache.erase(best_sz);
      idle -= best_sz; n_evict++;
      note_driver_free(best_sz);
    }
    if (idle + pend_cache_b + n <= cap) {
      live.erase(it); live_b -= n;
      if (fmode == 3 && plant_mode == 2) {
        Cached c; c.p = p; c.seq = ++cache_lru_seq; c.scrubbed = 0;
        cache[n].push_back(std::move(c)); idle += n;
        sync_idle_atomic();
        g.unlock();
        scrub_free_vec(evict, "evict");
        return 0;   // test plant
      } else if (fmode == 3) {
        pending.push_back(Pend{p, NULL, n, 0, pend_seq++, caller_scrubbed});
        pend_cache_b += n; pend_cache_cnt[n]++; n_deferred++;
        if (pend_arena_b + pend_cache_b > pend_peak_b) pend_peak_b = pend_arena_b + pend_cache_b;
        sync_idle_atomic();
        if (isbig) big_note(bm, n, 0);
        if (prof) { Site& s = fsite[site]; s.calls++; s.hits++; s.bytes += n; }
        g.unlock();
        scrub_free_vec(evict, "evict");
        return 0;
      } else {
        unsigned long long tc0 = PROF_EARLY ? now_ns() : 0;
        Cached c; c.p = p; c.f = free_fence(p, n); c.seq = ++cache_lru_seq;
        c.scrubbed = (scrub_on_free && !test_fail && plant_mode == 0) ? 1 : 0;
        cache[n].push_back(std::move(c)); idle += n;
        sync_idle_atomic();
        if (PROF_EARLY) ns_cache += now_ns() - tc0;
        if (isbig) big_note(bm, n, 0);
        if (prof) { Site& s = fsite[site]; s.calls++; s.hits++; s.bytes += n; }
        g.unlock();
        scrub_free_vec(evict, "evict");
        return 0;
      }
    }
    sync_idle_atomic();
  } else if (on && !bad && hooked && big_cache_enabled() && n > sc_lim && n <= BIG_CACHE_MAX && n <= BIG_CACHE_CAP) {
    const size_t big_floor = (reserve_b > 0 && reserve_b < BIG_HEADROOM_FLOOR) ? reserve_b : BIG_HEADROOM_FLOOR;
    if (last_free == (size_t)-1 || last_free < big_floor + ((size_t)512 << 20)) {
      size_t fr = 0, tot = 0;
      unsigned long long t0 = PROF_EARLY ? now_ns() : 0;
      if ((cudaMemGetInfo)(&fr, &tot) == cudaSuccess) { last_free = fr; last_total = tot; sync_last_free_atomic(); }
      else { (void)(cudaGetLastError)(); last_free = 0; sync_last_free_atomic(); }
      since_info = 0; n_info++;
      if (PROF_EARLY) ns_info += now_ns() - t0;
    }
    size_t fr = last_free;
    const size_t need_evict = (reserve_b > 0 && fr < big_floor) ? (big_floor - fr) : 0;
    if (need_evict > big_idle) {
      n_reserve_skip++;
    } else if (pend_big_b + n <= BIG_CACHE_CAP) {
      size_t evicted = 0;
      while (big_idle > 0 && (big_idle + pend_big_b + n > BIG_CACHE_CAP || evicted < need_evict)) {
        size_t best_sz = 0; unsigned long long best_seq = ~0ull;
        // Protect >= 12 GiB blocks unless no smaller big_cache block exists.
        for (int pass = 0; pass < 2 && best_sz == 0; pass++) {
          const size_t lim = (pass == 0 && n < ((size_t)12 << 30)) ? ((size_t)12 << 30) : (size_t)-1;
          for (auto& kv : big_cache) {
            if (!kv.second.empty() && kv.first < lim && kv.second.front().seq < best_seq) {
              best_seq = kv.second.front().seq; best_sz = kv.first;
            }
          }
        }
        if (best_sz == 0) break;
        auto& dq = big_cache[best_sz];
        evict.push_back({dq.front().p, best_sz, dq.front().scrubbed});
        dq.pop_front();
        if (dq.empty()) big_cache.erase(best_sz);
        big_idle -= best_sz; n_evict++; evicted += best_sz;
        note_driver_free(best_sz);
      }
      if (big_idle + pend_big_b + n <= BIG_CACHE_CAP && evicted >= need_evict) {
        live.erase(it); live_b -= n;
        if (fmode == 3) {
          pending.push_back(Pend{p, NULL, n, 2, pend_seq++, caller_scrubbed});
          pend_big_b += n; pend_big_cnt[n]++; n_deferred++;
          if (pend_arena_b + pend_cache_b + pend_big_b > pend_peak_b)
            pend_peak_b = pend_arena_b + pend_cache_b + pend_big_b;
          sync_idle_atomic();
          if (isbig) big_note(bm, n, 0);
          if (prof) { Site& s = fsite[site]; s.calls++; s.hits++; s.bytes += n; }
          g.unlock();
          scrub_free_vec(evict, "big_evict");
          return 0;
        } else {
          unsigned long long tc0 = PROF_EARLY ? now_ns() : 0;
          Cached c; c.p = p; c.f = free_fence(p, n); c.seq = ++cache_lru_seq;
          c.scrubbed = (scrub_on_free && !test_fail && plant_mode == 0) ? 1 : 0;
          big_cache[n].push_back(std::move(c)); big_idle += n;
          sync_idle_atomic();
          if (PROF_EARLY) ns_cache += now_ns() - tc0;
          if (isbig) big_note(bm, n, 0);
          if (prof) { Site& s = fsite[site]; s.calls++; s.hits++; s.bytes += n; }
          g.unlock();
          scrub_free_vec(evict, "big_evict");
          return 0;
        }
      }
      sync_idle_atomic();
    }
  }
  live.erase(it); live_b -= n;
  note_driver_free(n);
  bool scrub_free = on && !bad && hooked;
  g.unlock();
  scrub_free_vec(evict, "evict");
  // A block that leaves the proof (cap exceeded) is scrubbed at free (D-1).
  if (scrub_free) {
    if (caller_scrubbed && !test_fail && plant_mode == 0) {
      if ((cudaStreamSynchronize)(scrub_stream) != cudaSuccess) scrub_abort("release to the driver");
    } else {
      if (scrub_block(p, n) != cudaSuccess) scrub_abort("release to the driver");
    }
  }
  unsigned long long t0 = prof ? now_ns() : 0;
  cudaError_t e = (cudaFree)(p);
  if (prof) { unsigned long long dt = now_ns() - t0; g.lock(); Site& s = fsite[site]; s.calls++; s.bytes += n; s.ns += dt; if (isbig) big_note(bm, n, dt); }
  return (int)e;
}

extern "C" int zkml_pool_free_c(void* p, const char* site) {
  return zkml_pool_free_impl(p, site, 0, NULL);
}

extern "C" int zkml_pool_free_scrubbed_c(void* p, const char* site, cudaStream_t scrub_stream) {
  return zkml_pool_free_impl(p, site, 1, scrub_stream);
}

// Zero every idle block (memset, then sync), optionally verify by read-back
// (tests), then give the blocks back. Returns the nonzero byte count seen
// (0 when not verified), or -1 on a CUDA error. Call at proof end and abort.
extern "C" int zkml_pool_memset_c(void* p, int v, size_t n, cudaStream_t st, int async, const char* site) {
  cudaError_t e = async ? zkml_real_memset_async(p, v, n, st) : zkml_real_memset(p, v, n);
  if (e != cudaSuccess) return (int)e;
  if (!inited) { std::lock_guard<std::mutex> g(mu); init(); }
  if (!prof) return 0;
  std::lock_guard<std::mutex> g(mu);
  Site& s = memsite[site];
  s.calls++; s.bytes += n;
  auto m = msx.find(p);
  if (m == msx.end()) { ms_int += n; ms_int_calls++; return 0; }
  Ms& b = m->second;
  if (b.fresh && v == 0 && n == live[p]) { ms_zf += n; ms_zf_calls++; b.last_rewrite = 0; }
  else { ms_other += n; ms_other_calls++; b.last_rewrite = 1; b.last = n; }
  b.fresh = 0;
  return 0;
}

// Every cudaDeviceSynchronize of the lib .cu files (devpool.h macro): the sync runs outside the lock;
// the frees that were pending before it started become reusable after it.
extern "C" int zkml_pool_devsync_c(void) {
  unsigned long long upto = 0, ap_upto = 0;
  unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
  {
    std::lock_guard<std::mutex> g(mu);
    init();
    if (fmode == 3 && !pending.empty()) upto = pending.back().seq + 1;
    if (g_async_state == 1 && !ap_pending.empty()) ap_upto = ap_pending.back().seq + 1;
  }
  cudaError_t e = (cudaDeviceSynchronize)();
  if (e == cudaSuccess) mark_scrub_synced_upto(gen);
  if (upto || ap_upto) {
    std::lock_guard<std::mutex> g(mu);
    if (e == cudaSuccess) {
      if (upto) { n_sync_drains++; release_pending_upto(upto); }
      if (ap_upto) ap_drain_after_devsync_locked(ap_upto);
    } else {
      n_sync_fail++; fprintf(stderr, "[DEVPOOL] device sync failed: pending frees stay pending\n");
    }
  }
  return (int)e;
}

extern "C" long long zkml_devpool_scrub(int release, int verify) {
  if (release) call_ext_trims_unlocked();
  std::lock_guard<std::mutex> g(mu);
  long long bad_b = 0, blocks = 0;
  const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
  if (plant_mode != 4 && (cudaDeviceSynchronize)() != cudaSuccess) { n_scrub_fail++; n_sync_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED: device sync before the scrub\n"); return -1; }
  if (plant_mode != 4) mark_scrub_synced_upto(gen);
  release_pending_upto(~0ull);
  if (g_async_state == 1 && g_async_pool != NULL && ap_fast_unsynced) {
    if ((cudaStreamSynchronize)(g_pool_stream) == cudaSuccess) ap_fast_unsynced = false;
    else (void)(cudaGetLastError)();
  }
  {
    // Async tier (review of W6, B-1): with verify, every block drained here is read back after its zero fill
    // and before it goes back to the pool; nonzero bytes join the return value, a failed copy returns -1.
    const unsigned long long vb0 = n_ap_vblocks;
    const long long apb = ap_drain_after_devsync_locked(~0ull, verify != 0, true, false);
    if (apb < 0) { fprintf(stderr, "[DEVPOOL] SCRUB FAILED in the proof-end scrub (async_pool read-back)\n"); return -1; }
    bad_b += apb;
    blocks += (long long)(n_ap_vblocks - vb0);
  }
  for (Seg* sg : segs)
    for (auto& h : sg->holes) {
      blocks++;
      if (test_fail || zkml_real_memset(sg->base + h.first, 0, h.second.len) != cudaSuccess) { n_scrub_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED in the proof-end scrub (segment hole)\n"); return -1; }
    }
  for (auto& kv : cache)
    for (auto& c : kv.second)
      { blocks++; if (test_fail || zkml_real_memset(c.p, 0, kv.first) != cudaSuccess) { n_scrub_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED in the proof-end scrub\n"); return -1; } }
  for (auto& kv : big_cache)
    for (auto& c : kv.second)
      { blocks++; if (test_fail || zkml_real_memset(c.p, 0, kv.first) != cudaSuccess) { n_scrub_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED in the proof-end scrub (big_cache)\n"); return -1; } }
  // G-5: cover parked front-cache blocks in proof-end scrub (plant_mode == 6 skips zero-fill as failing control).
  for (auto& kv : ap_front)
    for (void* fp : kv.second) {
      blocks++;
      if (plant_mode == 6) continue;
      if (test_fail || zkml_real_memset(fp, 0, kv.first) != cudaSuccess) { n_scrub_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED in the proof-end scrub (ap_front)\n"); return -1; }
    }
  if (plant_mode != 4 && (cudaDeviceSynchronize)() != cudaSuccess) { n_scrub_fail++; fprintf(stderr, "[DEVPOOL] SCRUB FAILED: sync after the scrub\n"); return -1; }
  if (verify) {
    bool started = false;
    auto check_range = [&](const unsigned char* dev, size_t len, const char* tag) -> bool {
      if (!started) {
        if (!nz_begin_locked()) {
          n_scrub_fail++;
          fprintf(stderr, "[DEVPOOL] SCRUB FAILED: read-back counter%s\n", tag);
          return false;
        }
        started = true;
      }
      if (nz_add_locked(dev, len)) return true;
      n_scrub_fail++;
      fprintf(stderr, "[DEVPOOL] SCRUB FAILED: read-back launch%s\n", tag);
      return false;
    };
    bool ok = true;
    for (Seg* sg : segs)
      for (auto& ho : sg->holes)
        if (ok && !check_range(reinterpret_cast<const unsigned char*>(sg->base) + ho.first, ho.second.len, "")) ok = false;
    for (auto& kv : cache)
      for (auto& c : kv.second)
        if (ok && !check_range(reinterpret_cast<const unsigned char*>(c.p), kv.first, "")) ok = false;
    for (auto& kv : big_cache)
      for (auto& c : kv.second)
        if (ok && !check_range(reinterpret_cast<const unsigned char*>(c.p), kv.first, " (big_cache)")) ok = false;
    for (auto& kv : ap_front)
      for (void* fp : kv.second)
        if (ok && !check_range(reinterpret_cast<const unsigned char*>(fp), kv.first, " (ap_front)")) ok = false;
    if (!ok) {
      if (started) (void)(cudaStreamSynchronize)(cudaStreamLegacy);
      return -1;
    }
    if (started) {
      const long long nz = nz_end_locked();
      if (nz < 0) {
        n_scrub_fail++;
        fprintf(stderr, "[DEVPOOL] SCRUB FAILED: read-back sync\n");
        return -1;
      }
      bad_b += nz;
    }
  }
  if (release) { trim_locked(); last_free = (size_t)-1; sync_last_free_atomic(); nz_free_locked(); }
  last_bad = verify ? bad_b : -1; last_blocks = blocks; scrub_runs++;
  return bad_b;
}

// Mid-proof headroom trim: drain deferred frees (1 sync, R-SC3 scrubbed) and evict
// idle pool blocks ONLY if actual free VRAM is below BIG_HEADROOM_FLOOR (4 GiB).
extern "C" void zkml_devpool_trim_headroom(void) {
  const size_t HEADROOM_FLOOR = BIG_HEADROOM_FLOOR;
  std::unique_lock<std::mutex> g(mu);
  if (g_async_state == 1 && g_async_pool != NULL && pending.empty()) {
    ap_front_evict_locked(0);
    if (!ap_pending.empty()) ap_sync_and_drain_locked(g, false);
    ap_refresh_stats_locked(false);
    size_t fr = 0, tot = 0;
    if ((cudaMemGetInfo)(&fr, &tot) == cudaSuccess) {
      last_free = fr; last_total = tot; since_info = 0; n_info++;
      sync_last_free_atomic();
      if (fr < HEADROOM_FLOOR) {
        unsigned long long tt0 = prof ? now_ns() : 0;
        (void)(cudaMemPoolTrimTo)(g_async_pool, 0);
        if (prof) ns_ap_trim += now_ns() - tt0;
        n_ap_trim++;
        ap_refresh_stats_locked(false);
        if ((cudaMemGetInfo)(&fr, &tot) == cudaSuccess) {
          last_free = fr; last_total = tot; sync_last_free_atomic();
        }
        if (fr < HEADROOM_FLOOR) {
          g.unlock();
          call_ext_trims_unlocked();
          g.lock();
          ap_front_evict_locked(0);
          if (!ap_pending.empty()) ap_sync_and_drain_locked(g, false);
          if (ap_fast_unsynced && (cudaStreamSynchronize)(g_pool_stream) == cudaSuccess) ap_fast_unsynced = false;
          unsigned long long tt1 = prof ? now_ns() : 0;
          (void)(cudaMemPoolTrimTo)(g_async_pool, 0);
          if (prof) ns_ap_trim += now_ns() - tt1;
          n_ap_trim++;
          ap_refresh_stats_locked(false);
        }
      }
    } else {
      (void)(cudaGetLastError)();
    }
    return;
  }
  if (fmode == 3 && !pending.empty()) {
    unsigned long long upto = pending.back().seq + 1;
    const unsigned long long gen = g_scrub_gen.load(std::memory_order_acquire);
    g.unlock();
    cudaError_t se = (cudaDeviceSynchronize)();
    g.lock();
    if (se == cudaSuccess) {
      mark_scrub_synced_upto(gen);
      n_sync_drains++;
      release_pending_upto(upto);
    } else {
      n_sync_fail++; (void)(cudaGetLastError)();
    }
  }
  size_t fr = 0, tot = 0;
  if ((cudaMemGetInfo)(&fr, &tot) == cudaSuccess) {
    last_free = fr; last_total = tot; since_info = 0; n_info++;
    sync_last_free_atomic();
    if (fr < HEADROOM_FLOOR) {
      const size_t deficit = HEADROOM_FLOOR - fr;
      const size_t freed = partial_trim_locked(deficit, true);
      last_free = fr + freed;
      sync_last_free_atomic();
      g.unlock();
      if (freed < deficit) call_ext_trims_unlocked();
    }
  } else {
    (void)(cudaGetLastError)();
    trim_locked();
    last_free = (size_t)-1;
    sync_last_free_atomic();
    g.unlock();
    call_ext_trims_unlocked();
  }
}

// The proof guard calls this at proof begin: the scrub hook is wired. The
// pool caches nothing before it. Returns 1 if the pool is on and usable.
extern "C" int zkml_devpool_hook_register(void) {
  std::lock_guard<std::mutex> g(mu);
  init();
  hooked = 1;
  if (!mode_printed) {
    mode_printed = 1;
    fprintf(stderr, "[DEVPOOL] mode: pool %s arena %s seg_MiB %zu arena_min_MiB %zu cache_cap_MiB %zu reserve_MiB %zu fence %s scrub_on_free %d keep_segs %d poison %d trace %d bt4 %d bad_flags %d\n",
            on ? "on" : "off", arena ? "on" : "off", seg_sz >> 20, arena_min >> 20, cap >> 20, reserve_b >> 20,
            fmode_name(), scrub_on_free, keep_segs, poison, trace != NULL, bt4_on, bad);
  }
  return on && !bad;
}

extern "C" void zkml_devpool_test_plant_early_reuse(int on_) {
  std::lock_guard<std::mutex> g(mu);
  plant_mode = on_ ? 1 : 0;
}

extern "C" void zkml_devpool_test_plant(int mode) {
  std::lock_guard<std::mutex> g(mu);
  plant_mode = mode;
}

// Counters: events created, events recorded, frees released, device-sync failures.
extern "C" void zkml_devpool_counts(unsigned long long* v) {
  std::lock_guard<std::mutex> g(mu);
  v[0] = n_ev_create; v[1] = n_ev_rec; v[2] = n_released; v[3] = n_sync_fail;
}

extern "C" void zkml_devpool_test_trim(void) {
  std::lock_guard<std::mutex> g(mu);
  trim_locked();
}

extern "C" void zkml_devpool_test_fail_scrub(int on_) {
  std::lock_guard<std::mutex> g(mu);
  test_fail = on_;
}

// 1 only if a free of this live wrapped block now is covered by the proof-end
// scrub on every exit path: pool on, scrub hook registered, no refused flag.
// Arena counters: segment mallocs, segment frees, served, fallbacks, fence waits.
extern "C" void zkml_devpool_arena_info(unsigned long long* v) {
  std::lock_guard<std::mutex> g(mu);
  v[0] = a_segmalloc; v[1] = a_segfree; v[2] = a_alloc; v[3] = a_fallback; v[4] = a_waits_n;
}

extern "C" int zkml_devpool_covers(const void* p) {
  std::lock_guard<std::mutex> g(mu);
  if (!inited || !on || bad || !hooked || p == NULL) return 0;
  return live.find(const_cast<void*>(p)) != live.end();
}

extern "C" int zkml_devpool_hook_registered(void) {
  std::lock_guard<std::mutex> g(mu);
  return hooked;
}

extern "C" unsigned long long zkml_devpool_idle_bytes(void) {
  std::lock_guard<std::mutex> g(mu);
  return idle + pend_cache_b + big_idle + pend_big_b + ap_idle_cached + ap_pending_b + ap_front_b;
}

extern "C" size_t zkml_devpool_front_bytes(void) {
  std::lock_guard<std::mutex> g(mu);
  return ap_front_b;
}

extern "C" void zkml_devpool_evict_front(void) {
  std::lock_guard<std::mutex> g(mu);
  ap_front_evict_locked(0);
}

// Last scrub: blocks zeroed, nonzero bytes found by read-back (-1 not read), runs.
extern "C" void zkml_devpool_scrub_stats(long long* blocks, long long* bad_bytes, long long* runs) {
  std::lock_guard<std::mutex> g(mu);
  *blocks = last_blocks; *bad_bytes = last_bad; *runs = scrub_runs;
}

extern "C" void zkml_devpool_register_trim_cb(void (*cb)(void)) {
  if (!cb) return;
  std::lock_guard<std::mutex> g(ext_trims_mu());
  auto& v = ext_trims_vec();
  if (std::find(v.begin(), v.end(), cb) == v.end()) {
    v.push_back(cb);
    g_ext_trims_n.store(v.size(), std::memory_order_relaxed);
  }
}

// Positive-control device test for the loose-block deferred cache and scrub_on_free:
// allocates `bytes`, writes 0xAB, frees into deferred pending, immediately re-allocates
// (verifying exact pointer reuse via pending-loose drain), and returns nonzero bytes read back.
// Returns -2 if the pending block was not reused, -1 on CUDA error.
extern "C" long long zkml_devpool_test_loose_canary(size_t bytes, int skip_scrub) {
  if (bytes == 0 || bytes > CACHE_MAX_BLOCK) return -1;
  int sv_on, sv_hooked, sv_arena, sv_fmode, sv_scrub, sv_bad, sv_poison;
  size_t sv_cap, sv_reserve;
  {
    std::lock_guard<std::mutex> g(mu);
    init();
    trim_locked();
    sv_on = on; sv_hooked = hooked; sv_arena = arena; sv_fmode = fmode;
    sv_scrub = scrub_on_free; sv_bad = bad; sv_poison = poison;
    sv_cap = cap; sv_reserve = reserve_b;
    on = 1; hooked = 1; arena = 0; fmode = 3;
    scrub_on_free = skip_scrub ? 0 : 1;
    bad = 0; poison = -1;
    cap = std::max(sv_cap, bytes * 4);
    reserve_b = 0;
  }
  long long rc = -1;
  void* p1 = NULL;
  void* p2 = NULL;
  if (zkml_pool_malloc_c(&p1, bytes, "test:loose_canary") == 0 && p1 != NULL) {
    if (zkml_real_memset(p1, 0xAB, bytes) == cudaSuccess && (cudaDeviceSynchronize)() == cudaSuccess) {
      (void)zkml_pool_free_c(p1, "test:loose_canary");
      if (zkml_pool_malloc_c(&p2, bytes, "test:loose_canary") == 0 && p2 != NULL) {
        if (p2 != p1) {
          rc = -2;
        } else {
          const size_t CH = std::min<size_t>(bytes, (size_t)1 << 20);
          std::vector<unsigned char> h(CH);
          long long nz = 0;
          bool ok = true;
          for (size_t off = 0; off < bytes; off += CH) {
            size_t len = std::min(CH, bytes - off);
            if ((cudaMemcpy)(h.data(), (unsigned char*)p2 + off, len, cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
            for (size_t i = 0; i < len; i++) nz += (h[i] != 0);
          }
          rc = ok ? nz : -1;
        }
        (void)zkml_pool_free_c(p2, "test:loose_canary");
      }
    } else {
      (void)zkml_pool_free_c(p1, "test:loose_canary");
    }
  }
  (void)zkml_devpool_scrub(1, 0);
  {
    std::lock_guard<std::mutex> g(mu);
    on = sv_on; hooked = sv_hooked; arena = sv_arena; fmode = sv_fmode;
    scrub_on_free = sv_scrub; bad = sv_bad; poison = sv_poison;
    cap = sv_cap; reserve_b = sv_reserve;
  }
  return rc;
}

// Test hook (review of W6, B-1): drives the async tier (cudaMemPool_t, blocks > 2 MiB) under record-like pool
// state. mode bit 0: poison arm (0xA5 at handout); bit 1: plant 5, the drain skips its zero fill; bit 2: the
// mid-proof read-back (capture switch plus the device-sync drain) instead of the proof-end scrub (verify 1).
// out[0..7]: async allocs, async frees, drains, read-back blocks, read-back bytes, nonzero bytes seen by the
// read-back, handout bytes that differ from 0xA5, tier usable (1). Returns 0, or a negative step code.
// A planted run leaves dirty idle pool memory: the pool is trimmed to 0 before the state is restored.
extern "C" int zkml_devpool_test_async_tier(size_t bytes, int mode, long long* out) {
  (void)(cudaGetLastError)();
  if (out == NULL || bytes <= ASYNC_POOL_MIN || bytes > ((size_t)256 << 20)) return -1;
  for (int i = 0; i < 8; i++) out[i] = 0;
  const int NB = 4;
  int sv_on, sv_hooked, sv_arena, sv_fmode, sv_scrub, sv_bad, sv_poison, sv_plant, sv_capture;
  size_t sv_reserve;
  unsigned long long sv_fail, sv_vbad, sv_vfail;
  {
    std::lock_guard<std::mutex> g(mu);
    init();
    trim_locked();
    sv_on = on; sv_hooked = hooked; sv_arena = arena; sv_fmode = fmode; sv_scrub = scrub_on_free;
    sv_bad = bad; sv_poison = poison; sv_plant = plant_mode; sv_capture = g_ap_capture;
    sv_reserve = reserve_b; sv_fail = n_scrub_fail; sv_vbad = n_ap_vbad; sv_vfail = n_ap_vfail;
    on = 1; hooked = 1; arena = 1; fmode = 3; scrub_on_free = 1; bad = 0; reserve_b = 0;
    poison = (mode & 1) ? 0xA5 : -1;
    plant_mode = 0; g_ap_capture = 0;
  }
  auto restore = [&]() {
    std::lock_guard<std::mutex> g(mu);
    plant_mode = 0; g_ap_capture = 0;
    trim_locked();
    nz_free_locked();
    on = sv_on; hooked = sv_hooked; arena = sv_arena; fmode = sv_fmode; scrub_on_free = sv_scrub;
    bad = sv_bad; poison = sv_poison; plant_mode = sv_plant; g_ap_capture = sv_capture;
    reserve_b = sv_reserve; n_scrub_fail = sv_fail; n_ap_vbad = sv_vbad; n_ap_vfail = sv_vfail;
  };
  unsigned long long a0 = 0, f0 = 0, d0 = 0, vb0 = 0, vy0 = 0, bad0 = 0;
  bool usable = false;
  {
    std::lock_guard<std::mutex> g(mu);
    usable = async_pool_eligible() && ensure_async_pool_locked();
    out[7] = usable ? 1 : 0;
    a0 = n_ap_alloc; f0 = n_ap_free; d0 = n_ap_drains; vb0 = n_ap_vblocks; vy0 = n_ap_vbytes; bad0 = n_ap_vbad;
  }
  if (!usable) { restore(); return -3; }
  {
    int rc = 0;
    void* b[4] = {NULL, NULL, NULL, NULL};
    for (int i = 0; i < NB && rc == 0; i++)
      if (zkml_pool_malloc_c(&b[i], bytes, "test:async_tier") != 0 || b[i] == NULL) rc = -4;
    if (rc == 0) {
      std::lock_guard<std::mutex> g(mu);
      for (int i = 0; i < NB; i++) if (async_live.find(b[i]) == async_live.end()) rc = -5;
    }
    if (rc == 0) {
      const size_t CH = std::min<size_t>(bytes, (size_t)4 << 20);
      std::vector<unsigned char> h(CH);
      for (int i = 0; i < NB && rc == 0; i++)
        for (size_t off = 0; off < bytes && rc == 0; off += CH) {
          const size_t len = std::min(CH, bytes - off);
          if ((cudaMemcpy)(h.data(), (unsigned char*)b[i] + off, len, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -6; break; }
          for (size_t k = 0; k < len; k++) out[6] += (h[k] != 0xA5);
        }
      std::fill(h.begin(), h.end(), 0);
    }
    for (int i = 0; i < NB && rc == 0; i++)
      if (zkml_real_memset(b[i], 0xAB, bytes) != cudaSuccess) rc = -7;
    if (rc == 0 && (cudaDeviceSynchronize)() != cudaSuccess) rc = -7;
    for (int i = 0; i < NB; i++)
      if (b[i] != NULL) (void)zkml_pool_free_c(b[i], "test:async_tier");
    if (rc == 0) {
      { std::lock_guard<std::mutex> g(mu); plant_mode = (mode & 2) ? 5 : 0; g_ap_capture = (mode & 4) ? 1 : 0; }
      if (mode & 4) {
        if (zkml_pool_devsync_c() != 0) rc = -8;
        std::lock_guard<std::mutex> g(mu);
        out[5] = (long long)(n_ap_vbad - bad0);
      } else {
        const long long sb = zkml_devpool_scrub(0, 1);
        if (sb < 0) rc = -9; else out[5] = sb;
      }
    }
    {
      std::lock_guard<std::mutex> g(mu);
      out[0] = (long long)(n_ap_alloc - a0); out[1] = (long long)(n_ap_free - f0);
      out[2] = (long long)(n_ap_drains - d0); out[3] = (long long)(n_ap_vblocks - vb0);
      out[4] = (long long)(n_ap_vbytes - vy0);
    }
    restore();
    return rc;
  }
}

// Test hook: the device count against the exact count at all 16 start phases and edge lengths, with
// 0xFF bytes around each range so an over-read counts. Returns the failed cases (0 = pass) or < 0.
extern "C" int zkml_devpool_test_nz_edges(void) {
  static const size_t LENS[] = {0, 1, 7, 15, 16, 17, 31, 33, 4097};
  static const unsigned char VALS[] = {0x01, 0x7F, 0x80, 0xFF};
  const size_t CAP = 16 + 4097 + 16;
  std::lock_guard<std::mutex> g(mu);
  (void)(cudaGetLastError)();
  void* d = NULL;
  if ((cudaMalloc)(&d, CAP) != cudaSuccess || d == NULL) {
    (void)(cudaGetLastError)();
    return -1;
  }
  unsigned char* base = static_cast<unsigned char*>(d);
  std::vector<unsigned char> h(CAP);
  int cases = 0, fails = 0;
  auto check = [&](size_t off, size_t len, long long want) {
    long long got = -1;
    if ((cudaMemcpyAsync)(base, h.data(), CAP, cudaMemcpyHostToDevice, cudaStreamLegacy) == cudaSuccess &&
        nz_begin_locked() && nz_add_locked(base + off, len))
      got = nz_end_locked();
    else
      (void)(cudaStreamSynchronize)(cudaStreamLegacy);
    cases++;
    if (got != want && fails++ == 0)
      fprintf(stderr, "[DEVPOOL] nz_edges FAILED: off %zu len %zu got %lld want %lld\n", off, len, got, want);
  };
  for (size_t off = 0; off < 16; off++)
    for (size_t len : LENS) {
      std::fill(h.begin(), h.end(), (unsigned char)0xFF);
      std::fill(h.begin() + off, h.begin() + off + len, (unsigned char)0);
      check(off, len, 0);
      if (len == 0) continue;
      const size_t pos[3] = {0, len / 2, len - 1};
      for (unsigned char v : VALS) {
        for (size_t p : pos) {
          h[off + p] = v;
          check(off, len, 1);
          h[off + p] = 0;
        }
        std::fill(h.begin() + off, h.begin() + off + len, v);
        check(off, len, (long long)len);
        std::fill(h.begin() + off, h.begin() + off + len, (unsigned char)0);
      }
    }
  nz_free_locked();
  (void)(cudaFree)(d);
  fprintf(stderr, "[DEVPOOL] nz_edges cases %d fails %d\n", cases, fails);
  return cases > 0 ? fails : -2;
}

// Test hook for G-5 (front-cache safety, poison-on-hit, plant 5 no-park, plant 6 scrub read-back)
// and G-11 (ap_make_room short-circuit + reserved-growth fallback).
// mode 0: roundtrip hit + zero content + evict_front -> 0;
// mode 1: Arm P poison 0xA5 on front-cache hit (out[4] == 0 non-0xA5 bytes);
// mode 2: failing control poison off (out[4] == bytes non-0xA5 bytes);
// mode 3: plant 5 failing control (block NOT parked: out[1] == 0, read-back nonzero out[3] == bytes);
// mode 4: zkml_devpool_test_nz_edges (rc -11 on a miss), then plant 6 failing control (parked block dirtied +
//         scrub skipped -> scrub(0,1) returns bytes, then clean scrub returns 0);
// mode 5: G-11 room skip + reserved-growth fallback (out[5] skips, out[6] growths, out[7] forced real checks).
// mode 6: W8C-1 caller_scrubbed read-back (clean zeroed -> out[3] == 0, out[0] >= 1; lied -> out[4] == bytes).
// out[0..7]: front_hits/vblocks, front_bytes_after_drain, same_ptr, bad_bytes, non_a5/lied_bytes, room_skips, room_growths, room_checks.
extern "C" int zkml_devpool_test_front_cache(size_t bytes, int mode, long long* out) {
  (void)(cudaGetLastError)();
  if (out == NULL) return -1;
  for (int i = 0; i < 8; i++) out[i] = 0;
  if (mode != 5 && (bytes <= ASYNC_POOL_MIN || bytes > AP_FRONT_MAX_BLOCK)) return -1;
  int sv_on, sv_hooked, sv_arena, sv_fmode, sv_scrub, sv_bad, sv_poison, sv_plant, sv_capture, sv_front_ov;
  size_t sv_cap, sv_reserve;
  unsigned long long sv_fail, sv_vbad, sv_vfail;
  {
    std::lock_guard<std::mutex> g(mu);
    init();
    trim_locked();
    sv_on = on; sv_hooked = hooked; sv_arena = arena; sv_fmode = fmode; sv_scrub = scrub_on_free;
    sv_bad = bad; sv_poison = poison; sv_plant = plant_mode; sv_capture = g_ap_capture; sv_front_ov = g_ap_front_override;
    sv_cap = cap; sv_reserve = reserve_b; sv_fail = n_scrub_fail; sv_vbad = n_ap_vbad; sv_vfail = n_ap_vfail;
    on = 1; hooked = 1; arena = 1; fmode = 3; scrub_on_free = 1; bad = 0; reserve_b = 0;
    cap = std::max<size_t>(sv_cap, AP_FRONT_CAP);
    poison = (mode == 1 || mode == 7) ? 0xA5 : -1;
    plant_mode = 0; g_ap_capture = (mode == 6) ? 1 : (mode == 7 ? 2 : 0);
    g_ap_front_override = (mode == 5 || mode == 6 || mode == 7 || mode == 8) ? 0 : 1;
    ap_force_room_check = false;
  }
  auto restore = [&]() {
    std::lock_guard<std::mutex> g(mu);
    plant_mode = 0; g_ap_capture = 0; ap_force_room_check = false;
    trim_locked();
    nz_free_locked();
    on = sv_on; hooked = sv_hooked; arena = sv_arena; fmode = sv_fmode; scrub_on_free = sv_scrub;
    bad = sv_bad; poison = sv_poison; plant_mode = sv_plant; g_ap_capture = sv_capture; g_ap_front_override = sv_front_ov;
    cap = sv_cap; reserve_b = sv_reserve; n_scrub_fail = sv_fail; n_ap_vbad = sv_vbad; n_ap_vfail = sv_vfail;
  };
  bool usable = false;
  {
    std::lock_guard<std::mutex> g(mu);
    usable = async_pool_eligible() && ensure_async_pool_locked();
  }
  if (!usable) { restore(); return -3; }
  int rc = 0;
  if (mode == 5) {
    const size_t BIG128 = AP_ROOM_MIN;
    unsigned long long sk0 = 0, gr0 = 0, ch0 = 0;
    void *a = NULL, *b = NULL, *c = NULL;
    if (zkml_pool_malloc_c(&a, BIG128, "test:g11") != 0 || a == NULL) rc = -4;
    if (rc == 0) {
      (void)zkml_pool_free_c(a, "test:g11");
      if (zkml_pool_devsync_c() != 0) rc = -5;
    }
    {
      std::lock_guard<std::mutex> g(mu);
      sk0 = n_ap_room_skip; gr0 = n_ap_room_growth; ch0 = n_ap_room_checks;
    }
    // Step 1: ap_idle_cached >= 128 MiB -> short-circuit cudaMemGetInfo.
    if (rc == 0 && (zkml_pool_malloc_c(&b, BIG128, "test:g11") != 0 || b == NULL)) rc = -6;
    if (b) { (void)zkml_pool_free_c(b, "test:g11"); (void)zkml_pool_devsync_c(); }
    // Step 2: simulate stale ap_idle_cached on a trimmed pool so reserved grows on a short-circuited alloc.
    if (rc == 0) {
      {
        std::lock_guard<std::mutex> g(mu);
        trim_locked();
        ap_idle_cached = BIG128;
        ap_force_room_check = false;
      }
      if (zkml_pool_malloc_c(&b, BIG128, "test:g11") != 0 || b == NULL) rc = -7;
      // Re-arm synthetic ap_idle_cached so ONLY ap_force_room_check forces a real cudaMemGetInfo on `c`.
      if (rc == 0) {
        std::lock_guard<std::mutex> g(mu);
        ap_idle_cached = BIG128;
      }
      if (rc == 0 && (zkml_pool_malloc_c(&c, BIG128, "test:g11") != 0 || c == NULL)) rc = -8;
      if (b) (void)zkml_pool_free_c(b, "test:g11");
      if (c) (void)zkml_pool_free_c(c, "test:g11");
      (void)zkml_pool_devsync_c();
    }
    {
      std::lock_guard<std::mutex> g(mu);
      out[5] = (long long)(n_ap_room_skip - sk0);
      out[6] = (long long)(n_ap_room_growth - gr0);
      out[7] = (long long)(n_ap_room_checks - ch0);
    }
    restore();
    return rc;
  }
  if (mode == 6) {
    unsigned long long vb0 = 0;
    {
      std::lock_guard<std::mutex> g(mu);
      vb0 = n_ap_vblocks;
    }
    void *p1 = NULL, *p2 = NULL;
    if (zkml_pool_malloc_c(&p1, bytes, "test:w8c_scrub") != 0 || p1 == NULL) rc = -4;
    if (rc == 0 && (zkml_real_memset(p1, 0xAB, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -5;
    if (rc == 0 && (zkml_real_memset_async(p1, 0, bytes, cudaStreamPerThread) != cudaSuccess ||
                    (cudaStreamSynchronize)(cudaStreamPerThread) != cudaSuccess)) rc = -6;
    if (rc == 0 && zkml_pool_free_scrubbed_c(p1, "test:w8c_scrub", cudaStreamPerThread) != 0) rc = -7;
    if (rc == 0) {
      out[3] = zkml_devpool_scrub(0, 1);
      std::lock_guard<std::mutex> g(mu);
      out[0] = (long long)(n_ap_vblocks - vb0);
    }
    if (rc == 0 && (zkml_pool_malloc_c(&p2, bytes, "test:w8c_scrub_ctl") != 0 || p2 == NULL)) rc = -8;
    if (rc == 0 && (zkml_real_memset(p2, 0xAB, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -9;
    if (rc == 0 && zkml_pool_free_scrubbed_c(p2, "test:w8c_scrub_ctl", cudaStreamPerThread) != 0) rc = -10;
    if (rc == 0) out[4] = zkml_devpool_scrub(0, 1);
    restore();
    return rc;
  }
  if (mode == 7) {
    unsigned long long ff0 = 0, vb0 = 0, vbad0 = 0;
    {
      std::lock_guard<std::mutex> g(mu);
      ff0 = n_ap_fast_free; vb0 = n_ap_vblocks; vbad0 = n_ap_vbad;
    }
    void *p1 = NULL, *p2 = NULL;
    if (zkml_pool_malloc_c(&p1, bytes, "test:w8c_fast") != 0 || p1 == NULL) rc = -4;
    if (rc == 0 && (zkml_real_memset(p1, 0xAB, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -5;
    if (rc == 0 && (zkml_real_memset_async(p1, 0, bytes, cudaStreamPerThread) != cudaSuccess ||
                    (cudaStreamSynchronize)(cudaStreamPerThread) != cudaSuccess)) rc = -6;
    if (rc == 0 && zkml_pool_free_scrubbed_c(p1, "test:w8c_fast", cudaStreamPerThread) != 0) rc = -7;
    unsigned long long ff1 = 0, vbad1 = 0;
    if (rc == 0) {
      std::lock_guard<std::mutex> g(mu);
      out[0] = (long long)(n_ap_fast_free - ff0);
      out[1] = (long long)(n_ap_vblocks - vb0);
      out[2] = (long long)ap_pending.size();
      out[3] = (long long)(n_ap_vbad - vbad0);
      ff1 = n_ap_fast_free; vbad1 = n_ap_vbad;
    }
    if (rc == 0 && (zkml_pool_malloc_c(&p2, bytes, "test:w8c_fast_ctl") != 0 || p2 == NULL)) rc = -8;
    if (rc == 0 && (zkml_real_memset(p2, 0xAB, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -9;
    if (rc == 0 && (cudaStreamSynchronize)(cudaStreamPerThread) != cudaSuccess) rc = -10;
    if (rc == 0 && zkml_pool_free_scrubbed_c(p2, "test:w8c_fast_ctl", cudaStreamPerThread) != 0) rc = -11;
    if (rc == 0) {
      std::lock_guard<std::mutex> g(mu);
      out[4] = (long long)(n_ap_fast_free - ff1);
      out[5] = (long long)(n_ap_vbad - vbad1);
    }
    restore();
    return rc;
  }
  if (mode == 8) {
    // Busy tracked non-blocking stream control: fast-free MUST defer to ap_pending while another tracked stream runs.
    struct SleepCb { static void CUDART_CB run(void*) { usleep(200000); } };
    cudaStream_t ts = NULL;
    void* p1 = NULL;
    unsigned long long ff0 = 0;
    if (zkml_pool_stream_new_c(&ts, cudaStreamNonBlocking, 0) != 0 || ts == NULL) rc = -4;
    if (rc == 0 && (zkml_pool_malloc_c(&p1, bytes, "test:w8c_busy") != 0 || p1 == NULL)) rc = -5;
    if (rc == 0 && (zkml_real_memset_async(p1, 0, bytes, cudaStreamLegacy) != cudaSuccess ||
                    (cudaStreamSynchronize)(cudaStreamLegacy) != cudaSuccess)) rc = -6;
    if (rc == 0) {
      std::lock_guard<std::mutex> g(mu);
      ff0 = n_ap_fast_free;
    }
    if (rc == 0 && (cudaLaunchHostFunc)(ts, &SleepCb::run, NULL) != cudaSuccess) rc = -7;
    if (rc == 0 && zkml_pool_free_scrubbed_c(p1, "test:w8c_busy", cudaStreamLegacy) != 0) rc = -8;
    if (rc == 0) {
      std::lock_guard<std::mutex> g(mu);
      out[0] = (long long)(n_ap_fast_free - ff0);
      out[1] = (long long)ap_pending.size();
    }
    if (ts != NULL) {
      (void)(cudaStreamSynchronize)(ts);
      (void)zkml_pool_stream_del_c(ts);
    }
    if (rc == 0) out[2] = zkml_devpool_scrub(0, 1);
    restore();
    return rc;
  }
  unsigned long long fh0 = 0, bad0 = 0;
  {
    std::lock_guard<std::mutex> g(mu);
    fh0 = n_ap_front_hits; bad0 = n_ap_vbad;
  }
  void *p1 = NULL, *p2 = NULL;
  if (zkml_pool_malloc_c(&p1, bytes, "test:front") != 0 || p1 == NULL) rc = -4;
  if (rc == 0 && (zkml_real_memset(p1, 0xAB, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -5;
  if (p1) (void)zkml_pool_free_c(p1, "test:front");
  if (rc == 0 && mode == 3) {
    std::lock_guard<std::mutex> g(mu);
    plant_mode = 5; g_ap_capture = 1;
  }
  if (rc == 0 && zkml_pool_devsync_c() != 0) rc = -6;
  out[1] = (long long)zkml_devpool_front_bytes();
  if (rc == 0 && mode == 3) {
    { std::lock_guard<std::mutex> g(mu); out[3] = (long long)(n_ap_vbad - bad0); }
    restore();
    return 0;
  }
  if (rc == 0 && mode == 4) {
    if (zkml_devpool_test_nz_edges() != 0) rc = -11;
    // Dirty the parked front-cache block and verify scrub(0,1) catches it under plant_mode=6 and cleans it under 0.
    if (rc == 0 && (zkml_real_memset(p1, 0xCD, bytes) != cudaSuccess || (cudaDeviceSynchronize)() != cudaSuccess)) rc = -7;
    if (rc == 0) {
      { std::lock_guard<std::mutex> g(mu); plant_mode = 6; }
      const long long sb_bad = zkml_devpool_scrub(0, 1);
      { std::lock_guard<std::mutex> g(mu); plant_mode = 0; }
      const long long sb_clean = zkml_devpool_scrub(0, 1);
      if (sb_bad < 0 || sb_clean < 0) rc = -8;
      else { out[3] = sb_bad; out[4] = sb_clean; }
    }
    restore();
    return rc;
  }
  if (rc == 0 && (zkml_pool_malloc_c(&p2, bytes, "test:front") != 0 || p2 == NULL)) rc = -9;
  if (rc == 0) {
    out[2] = (p2 == p1) ? 1 : 0;
    const size_t CH = std::min<size_t>(bytes, (size_t)4 << 20);
    std::vector<unsigned char> h(CH);
    for (size_t off = 0; off < bytes && rc == 0; off += CH) {
      const size_t len = std::min(CH, bytes - off);
      if ((cudaMemcpy)(h.data(), (unsigned char*)p2 + off, len, cudaMemcpyDeviceToHost) != cudaSuccess) { rc = -10; break; }
      for (size_t k = 0; k < len; k++) {
        out[3] += (h[k] != 0);
        out[4] += (h[k] != 0xA5);
      }
    }
    std::fill(h.begin(), h.end(), 0);
  }
  if (p2) (void)zkml_pool_free_c(p2, "test:front");
  if (rc == 0) {
    (void)zkml_pool_devsync_c();
    zkml_devpool_evict_front();
    out[5] = (long long)zkml_devpool_front_bytes();
  }
  {
    std::lock_guard<std::mutex> g(mu);
    out[0] = (long long)(n_ap_front_hits - fh0);
  }
  restore();
  return rc;
}

// Test hook: arm or disarm s2pool proactive-trim headroom mode (returns current
// proactive trim counter so tests verify the callback path actually ran).
extern "C" unsigned long long zkml_devpool_test_proactive_reserve(int enable, size_t reserve_bytes) {
  static int sv_saved = 0, sv_on = 0, sv_hooked = 0, sv_bad = 0;
  static size_t sv_reserve = 0;
  std::lock_guard<std::mutex> g(mu);
  init();
  if (enable) {
    if (!sv_saved) {
      sv_on = on; sv_hooked = hooked; sv_bad = bad; sv_reserve = reserve_b;
      sv_saved = 1;
    }
    on = 1; hooked = 1; bad = 0; reserve_b = reserve_bytes;
  } else if (sv_saved) {
    on = sv_on; hooked = sv_hooked; bad = sv_bad; reserve_b = sv_reserve;
    sv_saved = 0;
  }
  return n_proactive_trim;
}

// Destroy every event the pool holds (free list and idle-block fences). Orderly shutdown.
extern "C" void zkml_devpool_release_events(void) {
  std::lock_guard<std::mutex> g(mu);
  for (auto& kv : cache) for (auto& c : kv.second) if (c.f) { for (auto e : c.f->ev) (void)(cudaEventDestroy)(e); c.f->ev.clear(); c.f->st.clear(); }
  for (auto& kv : big_cache) for (auto& c : kv.second) if (c.f) { for (auto e : c.f->ev) (void)(cudaEventDestroy)(e); c.f->ev.clear(); c.f->st.clear(); }
  for (Seg* sg : segs) for (auto& h : sg->holes) for (auto& f : h.second.fn) { for (auto e : f->ev) (void)(cudaEventDestroy)(e); f->ev.clear(); f->st.clear(); }
  for (auto e : evfree) (void)(cudaEventDestroy)(e);
  evfree.clear();
  if (g_scrub_ev != NULL) { (void)(cudaEventDestroy)(g_scrub_ev); g_scrub_ev = NULL; }
  mark_scrub_synced_upto(g_scrub_gen.load(std::memory_order_acquire));
  (void)(cudaGetLastError)();
}

extern "C" void zkml_devpool_report(void) {
  std::lock_guard<std::mutex> g(mu);
  if (trace) fflush(trace);
  if (!prof && !on) return;
  auto dump = [](const char* k, std::unordered_map<std::string, Site>& m) {
    std::vector<std::pair<std::string, Site>> v(m.begin(), m.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.ns > b.second.ns; });
    unsigned long long c = 0, h = 0, b = 0, ns = 0;
    for (auto& x : v) { c += x.second.calls; h += x.second.hits; b += x.second.bytes; ns += x.second.ns; }
    fprintf(stderr, "[DEVPOOL] %s total calls %llu pool_hits %llu GiB %.2f real_s %.3f\n", k, c, h, b / 1073741824.0, ns / 1e9);
    for (size_t i = 0; i < v.size() && i < 40; i++)
      fprintf(stderr, "[DEVPOOL] %s site %s calls %llu hits %llu MiB %.1f real_s %.4f\n", k, v[i].first.c_str(),
              v[i].second.calls, v[i].second.hits, v[i].second.bytes / 1048576.0, v[i].second.ns / 1e9);
  };
  { unsigned long long rm = 0, rf = 0, am = 0, af = 0;
    for (auto& x : msite) { rm += x.second.calls - x.second.hits; am += x.second.calls; }
    for (auto& x : fsite) { rf += x.second.calls - x.second.hits; af += x.second.calls; }
    fprintf(stderr, "[DEVPOOL] calls malloc %llu free %llu; real driver calls malloc %llu free %llu\n", am, af, rm, rf); }
  if (on && !bad && !hooked)
    fprintf(stderr, "[DEVPOOL] REFUSED: ZKML_DEVPOOL=1 but no proof guard registered the scrub hook "
                    "(zkml_devpool_hook_register); nothing was cached\n");
  fprintf(stderr, "[DEVPOOL] cost: event_records %llu event_queries %llu cache_path_s %.3f mutex_wait_s %.3f meminfo_calls %llu meminfo_s %.3f reserve_skips %llu reserve_MiB %zu\n", n_ev_rec, n_ev_query, ns_cache / 1e9, ns_wait / 1e9, n_info, ns_info / 1e9, n_reserve_skip, reserve_b >> 20);
  if (bt4_on)
    for (auto& kv : bt4) {
      fprintf(stderr, "[DEVPOOL] leak<=8B live block %p, stack:\n", kv.first);
      int k = 0; while (k < 20 && kv.second[k]) k++;
      char** sy = backtrace_symbols(kv.second.data(), k);
      for (int i = 0; sy && i < k; i++) fprintf(stderr, "[DEVPOOL]   #%d %s\n", i, sy[i]);
      free(sy);
    }
  if (arena)
    fprintf(stderr, "[DEVPOOL] arena seg_MiB %zu min_MiB %zu: served %llu freed %llu segment_mallocs %llu segment_frees %llu fallbacks %llu fence_waits %llu live_segments %zu seg_MiB_now %zu skipped_big(>seg/2) %llu skipped_c2p %llu\n",
            seg_sz >> 20, arena_min >> 20, a_alloc, a_free, a_segmalloc, a_segfree, a_fallback, a_waits_n, segs.size(), seg_bytes >> 20, a_big, a_c2p);
  fprintf(stderr, "[DEVPOOL] counts: arena_fallbacks %llu scrub_failures %llu fence_drains %llu refused_flags %d\n", a_fallback, n_scrub_fail, n_drain, bad);
  fprintf(stderr, "[DEVPOOL] fence path: mode %s ctx_events_recorded %llu ctx_waits_queued %llu drains(device sync fallback) %llu scrub_on_free %d\n", fmode_name(), n_ev_rec, n_waits_ctx, n_drain, scrub_on_free);
  fprintf(stderr, "[DEVPOOL] deferred frees: mode %s deferred %llu sync_drains %llu miss_drains %llu pending_now_MiB %zu pending_peak_MiB %zu released %llu sync_fail %llu events_created %llu\n", fmode_name(), n_deferred, n_sync_drains, n_miss_drains, (pend_arena_b + pend_cache_b + pend_big_b) >> 20, pend_peak_b >> 20, n_released, n_sync_fail, n_ev_create);
  fprintf(stderr, "[DEVPOOL] hook %d scrub_runs %lld poison %d last_scrub_nonzero %lld\n", hooked, scrub_runs, poison, last_bad);
  fprintf(stderr, "[DEVPOOL] on %d cap_MiB %zu idle_MiB %zu big_idle_MiB %zu peak_live_plus_idle_GiB %.2f trims %llu retries %llu busy_skips %llu streams %zu proactive_trims %llu evicts %llu\n", on,
          cap >> 20, idle >> 20, big_idle >> 20, peak_total / 1073741824.0, n_trim, n_retry, n_busy, streams.size(), n_proactive_trim, n_evict);
  fprintf(stderr, "[DEVPOOL] meminfo_c: calls %llu real_driver_calls %llu real_s %.3f\n",
          g_mi_calls.load(), g_mi_real.load(), g_mi_real_ns.load() / 1e9);
  fprintf(stderr, "[DEVPOOL] async_pool_readback: blocks %llu GiB %.2f nonzero_bytes %llu copy_fail %llu poison_arm %d\n",
          n_ap_vblocks, n_ap_vbytes / 1073741824.0, n_ap_vbad, n_ap_vfail, poison >= 0);
  if (g_async_state == 1)
    fprintf(stderr, "[DEVPOOL] async_pool: allocs %llu frees %llu fast_frees %llu alloc_s %.3f free_s %.3f trim_s %.3f drain_s %.3f room_s %.3f res_peak_GiB %.2f idle_MiB %zu front_MiB %zu front_hits %llu front_parked %llu trims %llu oom_retries %llu drains %llu room %llu room_checks %llu room_skip %llu room_growth %llu\n",
            n_ap_alloc, n_ap_free, n_ap_fast_free, ns_ap_alloc / 1e9, ns_ap_free / 1e9,
            ns_ap_trim / 1e9, ns_ap_drain / 1e9, ns_ap_room / 1e9, ap_res_peak / 1073741824.0,
            (ap_idle_cached + ap_pending_b) >> 20, ap_front_b >> 20, n_ap_front_hits, n_ap_front_parked,
            n_ap_trim, n_ap_oom, n_ap_drains, n_ap_room, n_ap_room_checks, n_ap_room_skip, n_ap_room_growth);
  fprintf(stderr, "[DEVPOOL] memset split (heuristic, bytes): alloc_zero_fill %.3f GiB in %llu calls; rewrite_before_free (scrub) %.3f GiB in %llu; other on live block %.3f GiB in %llu; interior or non-pool pointer %.3f GiB in %llu\n",
          ms_zf / 1073741824.0, ms_zf_calls, ms_scrub / 1073741824.0, ms_scrub_calls, ms_other / 1073741824.0, ms_other_calls, ms_int / 1073741824.0, ms_int_calls);
  dump("memset", memsite);
  { std::vector<std::pair<std::string, BigSite>> v(bigsite.begin(), bigsite.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.mns + a.second.fns > b.second.mns + b.second.fns; });
    unsigned long long c = 0, ns = 0; double gib = 0;
    for (auto& x : v) { c += x.second.calls; ns += x.second.mns + x.second.fns; gib += x.second.bytes / 1073741824.0; }
    fprintf(stderr, "[DEVPOOL] big(>=64MiB) total calls %llu GiB %.1f driver_s %.3f\n", c, gib, ns / 1e9);
    for (auto& x : v) {
      const BigSite& b = x.second;
      fprintf(stderr, "[DEVPOOL] big site %s calls %llu MiB %.0f malloc_s %.4f free_s %.4f life_ms avg %.1f min %.1f max %.1f sizes:", x.first.c_str(), b.calls,
              b.bytes / 1048576.0, b.mns / 1e9, b.fns / 1e9, b.lsum / 1e6 / b.calls, b.lmin / 1e6, b.lmax / 1e6);
      for (auto& y : b.sz) fprintf(stderr, " %zux%llu", y.first, y.second);
      fprintf(stderr, "\n");
    } }
  dump("malloc", msite);
  { std::vector<std::pair<std::string, Site>> v(msite.begin(), msite.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.bytes > b.second.bytes; });
    for (size_t i = 0; i < v.size() && i < 12; i++) {
      fprintf(stderr, "[DEVPOOL] size_audit site %s distinct %zu%s sizes:", v[i].first.c_str(), v[i].second.sz.size(), v[i].second.sz_other ? "+" : "");
      for (auto& x : v[i].second.sz) fprintf(stderr, " %zux%llu", x.first, x.second);
      fprintf(stderr, "\n");
    } }
  dump("free", fsite);
  for (int i = 0; i < 64; i++) if (hist[i]) fprintf(stderr, "[DEVPOOL] size_class log2=%d allocs %llu hits %llu hit_pct %.1f\n", i, hist[i], hhit[i], 100.0 * hhit[i] / hist[i]);
}

namespace { struct AtExit { ~AtExit() { if (getenv("ZKML_PROFILE") != NULL) zkml_devpool_report(); g_shutdown = true; } } at_exit_dump; }

unsigned long long now_ns_fwd_impl() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (unsigned long long)t.tv_sec * 1000000000ull + t.tv_nsec;
}
