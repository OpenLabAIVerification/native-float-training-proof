// Force-included in every lib .cu (nvcc --pre-include). Routes device
// alloc and free through the pool of cuda/1to1/s2pool.cu (ZKML_DEVPOOL).
#ifndef ZKML_DEVPOOL_H
#define ZKML_DEVPOOL_H
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" {
int zkml_pool_malloc_c(void** p, size_t n, const char* site);
int zkml_pool_free_c(void* p, const char* site);
int zkml_pool_free_scrubbed_c(void* p, const char* site, cudaStream_t scrub_stream);
int zkml_pool_meminfo_c(size_t* f, size_t* t);
int zkml_pool_devsync_c(void);
int zkml_pool_stream_new_c(cudaStream_t* s, unsigned flags, int prio);
int zkml_pool_stream_del_c(cudaStream_t s);
void zkml_devpool_report(void);
int zkml_pool_memset_c(void* p, int v, size_t n, cudaStream_t st, int async, const char* site);
long long zkml_devpool_scrub(int release, int verify);
int zkml_devpool_hook_register(void);
void zkml_devpool_test_fail_scrub(int on);
void zkml_devpool_test_plant_early_reuse(int on);
void zkml_devpool_test_plant(int mode);
void zkml_devpool_test_trim(void);
void zkml_devpool_counts(unsigned long long* v);
int zkml_devpool_hook_registered(void);
int zkml_devpool_covers(const void* p);
void zkml_devpool_arena_info(unsigned long long* v);
void zkml_devpool_release_events(void);
unsigned long long zkml_devpool_idle_bytes(void);
size_t zkml_devpool_front_bytes(void);
void zkml_devpool_evict_front(void);
void zkml_devpool_scrub_stats(long long* blocks, long long* bad_bytes, long long* runs);
void zkml_devpool_register_trim_cb(void (*cb)(void));
long long zkml_devpool_test_loose_canary(size_t bytes, int skip_scrub);
}

template <class T>
static inline cudaError_t zkml_pool_malloc_t(T** p, size_t n, const char* site) {
  return (cudaError_t)zkml_pool_malloc_c((void**)p, n, site);
}

#define ZKML_POOL_S2(x) #x
#define ZKML_POOL_S1(x) ZKML_POOL_S2(x)
#define ZKML_POOL_SITE __FILE__ ":" ZKML_POOL_S1(__LINE__)

#define cudaMalloc(p, n) zkml_pool_malloc_t((p), (n), ZKML_POOL_SITE)
#define cudaFree(p) ((cudaError_t)zkml_pool_free_c((void*)(p), ZKML_POOL_SITE))
// The real calls, bound before the redirect so the per-thread default stream
// mapping of cuda_runtime_api.h (cudaMemset to cudaMemset_ptds) still applies.
static inline cudaError_t zkml_real_memset(void* p, int v, size_t n) { return cudaMemset(p, v, n); }
static inline cudaError_t zkml_real_memset_async(void* p, int v, size_t n, cudaStream_t s) {
  return cudaMemsetAsync(p, v, n, s);
}
#undef cudaMemset
#undef cudaMemsetAsync
static inline cudaError_t zkml_pool_memset_a(void* p, int v, size_t n, const char* site, cudaStream_t s = 0) {
  return (cudaError_t)zkml_pool_memset_c(p, v, n, s, 1, site);
}
#define cudaMemset(p, v, n) ((cudaError_t)zkml_pool_memset_c((void*)(p), (v), (n), 0, 0, ZKML_POOL_SITE))
#define cudaMemsetAsync(p, v, n, ...) zkml_pool_memset_a((void*)(p), (v), (n), ZKML_POOL_SITE, ##__VA_ARGS__)
// Reuse requires either a device sync or caller-scrubbed stream idle with every tracked stream idle.
#define cudaDeviceSynchronize() ((cudaError_t)zkml_pool_devsync_c())
#define cudaMemGetInfo(f, t) ((cudaError_t)zkml_pool_meminfo_c((f), (t)))
#define cudaStreamCreate(s) ((cudaError_t)zkml_pool_stream_new_c((s), cudaStreamDefault, 0))
#define cudaStreamCreateWithFlags(s, fl) ((cudaError_t)zkml_pool_stream_new_c((s), (fl), 0))
#define cudaStreamCreateWithPriority(s, fl, pr) ((cudaError_t)zkml_pool_stream_new_c((s), (fl), (pr) | 0x40000000))
#define cudaStreamDestroy(s) ((cudaError_t)zkml_pool_stream_del_c((s)))
#endif
