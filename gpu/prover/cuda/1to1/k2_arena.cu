// K2 device arena: the plain path, the copy
// stream and the pinned staging of the pin (cuda/host_xfer.cu).
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" int zkml_xfer_h2d(void* d, const void* h, size_t bytes);
extern "C" int zkml_xfer_d2h(void* h, const void* d, size_t bytes);

// Device test only: fail one FFI step on purpose (0 off), after `skip` calls.
#ifdef ZKML_1TO1_TEST
// R-13 gate: a slow reader. Spins for `ns`, then copies `n` u64 from `src`.
__global__ void k2_test_slow_copy(unsigned long long* dst, const unsigned long long* src, size_t n,
                                  unsigned long long ns) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t0 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (;;) {
            unsigned long long t = 0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 >= ns) break;
            __nanosleep(1000);
        }
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
extern "C" int zkml_1to1_k2_test_slow_copy(void* dst, const void* src, size_t n, unsigned long long ns,
                                           cudaStream_t s) {
    (void)cudaGetLastError();
    k2_test_slow_copy<<<1, 256, 0, s>>>((unsigned long long*)dst, (const unsigned long long*)src, n, ns);
    return (int)cudaGetLastError();
}
// A spin only: delays later work on `s` by `ns`.
extern "C" int zkml_1to1_k2_test_spin(unsigned long long ns, cudaStream_t s) {
    (void)cudaGetLastError();
    k2_test_slow_copy<<<1, 32, 0, s>>>(NULL, NULL, 0, ns);
    return (int)cudaGetLastError();
}
// R-11 capture tests: dst[i] = src[i] * k + i (mod 2^64), no host sync.
__global__ void k2_test_mix(unsigned long long* dst, const unsigned long long* src, size_t n,
                            unsigned long long k) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = src[i] * k + (unsigned long long)i;
}
extern "C" int zkml_1to1_k2_test_mix(void* dst, const void* src, size_t n, unsigned long long k,
                                     cudaStream_t s) {
    (void)cudaGetLastError();
    if (n == 0) return 0;
    k2_test_mix<<<64, 256, 0, s>>>((unsigned long long*)dst, (const unsigned long long*)src, n, k);
    return (int)cudaGetLastError();
}
// Global mode: any unsafe call (malloc, free, sync) breaks the capture.
extern "C" int zkml_1to1_k2_test_capture_begin(cudaStream_t s) {
    (void)cudaGetLastError();
    return (int)cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
}
extern "C" int zkml_1to1_k2_test_capture_end(cudaStream_t s, void** exec) {
    (void)cudaGetLastError();
    if (exec == NULL) return -1;
    *exec = NULL;
    cudaGraph_t g = NULL;
    cudaError_t e = cudaStreamEndCapture(s, &g);
    if (e != cudaSuccess) { if (g) (void)cudaGraphDestroy(g); return (int)e; }
    cudaGraphExec_t x = NULL;
    e = cudaGraphInstantiate(&x, g, 0);
    (void)cudaGraphDestroy(g);
    if (e != cudaSuccess) return (int)e;
    *exec = (void*)x;
    return 0;
}
extern "C" int zkml_1to1_k2_test_graph_launch(void* exec, cudaStream_t s) {
    (void)cudaGetLastError();
    if (exec == NULL) return -1;
    return (int)cudaGraphLaunch((cudaGraphExec_t)exec, s);
}
extern "C" int zkml_1to1_k2_test_graph_destroy(void* exec) {
    (void)cudaGetLastError();
    if (exec == NULL) return 0;
    return (int)cudaGraphExecDestroy((cudaGraphExec_t)exec);
}
// R-12 (b0) test: *out = 1 if `p` is page-locked host memory.
extern "C" int zkml_1to1_k2_test_is_pinned(const void* p, int* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = 0;
    cudaPointerAttributes a;
    cudaError_t e = cudaPointerGetAttributes(&a, p);
    if (e != cudaSuccess) { (void)cudaGetLastError(); return (int)e; }
    *out = a.type == cudaMemoryTypeHost;
    return 0;
}
static int s_force = 0;
static int s_skip = 0;
extern "C" void zkml_1to1_k2_force_fail(int step) { s_force = step; s_skip = 0; }
extern "C" void zkml_1to1_k2_force_fail_skip(int step, int skip) { s_force = step; s_skip = skip; }
static int k2_forced(int step) {
    if (s_force != step) return 0;
    if (s_skip > 0) { s_skip--; return 0; }
    return 1;
}
#define K2_FORCED(step) k2_forced(step)
#else
#define K2_FORCED(step) 0
#endif

enum { K2_MALLOC = 1, K2_H2D = 2, K2_D2H = 3, K2_MEMSET = 4, K2_STREAM = 5, K2_EVENT = 6, K2_HOST = 7,
       K2_FREE = 8, K2_SYNC = 9, K2_MAP = 10, K2_ADVISE = 11 };

extern "C" int zkml_1to1_k2_clear_error(void) {
    return (int)cudaGetLastError();
}

extern "C" int zkml_1to1_k2_malloc(void** out, size_t bytes) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = NULL;
    if (K2_FORCED(K2_MALLOC)) return (int)cudaErrorMemoryAllocation;
    cudaError_t e = cudaMalloc(out, bytes);
    if (e != cudaSuccess) { *out = NULL; (void)cudaGetLastError(); return (int)e; }
    return 0;
}

extern "C" int zkml_1to1_k2_free(void* p) {
    (void)cudaGetLastError();
    if (p == NULL) return 0;
    // Forced: free the block, then leave a pending error (a bad-pointer free).
    if (K2_FORCED(K2_FREE)) { (void)cudaFree(p); return (int)cudaFree((void*)0x1); }
    return (int)cudaFree(p);
}

extern "C" int zkml_1to1_k2_free_scrubbed(void* p, cudaStream_t s) {
    (void)cudaGetLastError();
    if (p == NULL) return 0;
    if (K2_FORCED(K2_FREE)) { (void)cudaFree(p); return (int)cudaFree((void*)0x1); }
#ifdef ZKML_DEVPOOL_H
    return zkml_pool_free_scrubbed_c(p, ZKML_POOL_SITE, s);
#else
    (void)s;
    return (int)cudaFree(p);
#endif
}

// pinned != 0: the pin's staged copy (synchronous, legacy stream semantics).
extern "C" int zkml_1to1_k2_h2d_by(void* dst, const void* src, size_t bytes, cudaStream_t s, int pinned) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    if (dst == NULL || src == NULL) return -1;
    if (K2_FORCED(K2_H2D)) return -2;
    if (pinned) {
        int rc = zkml_xfer_h2d(dst, src, bytes);
        if (rc != 0) { (void)cudaGetLastError(); return -3; }
        return 0;
    }
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

extern "C" int zkml_1to1_k2_d2h_by(void* dst, const void* src, size_t bytes, cudaStream_t s, int pinned) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    if (dst == NULL || src == NULL) return -1;
    if (K2_FORCED(K2_D2H)) return -2;
    if (pinned) {
        int rc = zkml_xfer_d2h(dst, src, bytes);
        if (rc != 0) { (void)cudaGetLastError(); return -3; }
        return 0;
    }
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

// One async copy on `s`, no sync.
// dir 1: host to device; dir 2: device to host.
extern "C" int zkml_1to1_k2_copy_async(void* dst, const void* src, size_t bytes, int dir, cudaStream_t s) {
    (void)cudaGetLastError();
    if (bytes == 0) return 0;
    if (dst == NULL || src == NULL) return -1;
    if (dir == 1 && K2_FORCED(K2_H2D)) return -2;
    if (dir == 2 && K2_FORCED(K2_D2H)) return -2;
    cudaMemcpyKind k = dir == 1 ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    if (dir != 1 && dir != 2) return -1;
    return (int)cudaMemcpyAsync(dst, src, bytes, k, s);
}

// The plain, unstaged copy (K4 calls it).
extern "C" int zkml_1to1_k2_d2h(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    return zkml_1to1_k2_d2h_by(dst, src, bytes, s, 0);
}

extern "C" int zkml_1to1_k2_memset(void* p, int v, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (bytes == 0 || p == NULL) return 0;
    if (K2_FORCED(K2_MEMSET)) return -2;
    cudaError_t e = cudaMemsetAsync(p, v, bytes, s);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(s);
}

// R-12 (a), R-13: the scrub only; events order it, never a host sync.
extern "C" int zkml_1to1_k2_memset_async(void* p, int v, size_t bytes, cudaStream_t s) {
    (void)cudaGetLastError();
    if (bytes == 0 || p == NULL) return 0;
    if (K2_FORCED(K2_MEMSET)) return -2;
    return (int)cudaMemsetAsync(p, v, bytes, s);
}

extern "C" int zkml_1to1_k2_event_create(cudaEvent_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = NULL;
    if (K2_FORCED(K2_EVENT)) return -2;
    cudaError_t e = cudaEventCreateWithFlags(out, cudaEventDisableTiming);
    if (e != cudaSuccess) { *out = NULL; (void)cudaGetLastError(); return (int)e; }
    return 0;
}

extern "C" int zkml_1to1_k2_event_destroy(cudaEvent_t ev) {
    (void)cudaGetLastError();
    if (ev == NULL) return 0;
    return (int)cudaEventDestroy(ev);
}

extern "C" int zkml_1to1_k2_event_record(cudaEvent_t ev, cudaStream_t s) {
    (void)cudaGetLastError();
    if (ev == NULL) return -1;
    if (K2_FORCED(K2_EVENT)) return -2;
    return (int)cudaEventRecord(ev, s);
}

// `s` waits for the last record of `ev` (no host sync).
extern "C" int zkml_1to1_k2_wait_event(cudaStream_t s, cudaEvent_t ev) {
    (void)cudaGetLastError();
    if (ev == NULL) return -1;
    if (K2_FORCED(K2_EVENT)) return -2;
    return (int)cudaStreamWaitEvent(s, ev, 0);
}

// R-12 (f): slab calls refuse a capturing stream.
extern "C" int zkml_1to1_k2_is_capturing(cudaStream_t s, int* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = 0;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t e = cudaStreamIsCapturing(s, &st);
    if (e != cudaSuccess) return (int)e;
    *out = st != cudaStreamCaptureStatusNone;
    return 0;
}

// Slab teardown and the drop of a port-form secret read on another stream.
extern "C" int zkml_1to1_k2_device_sync(void) {
    (void)cudaGetLastError();
    if (K2_FORCED(K2_SYNC)) return -2;
    return (int)cudaDeviceSynchronize();
}

extern "C" int zkml_1to1_k2_sync(cudaStream_t s) {
    (void)cudaGetLastError();
    if (K2_FORCED(K2_SYNC)) return -2;
    return (int)cudaStreamSynchronize(s);
}

// The K2 copy stream: non-blocking, so it never waits for stream 0 by itself.
extern "C" int zkml_1to1_k2_stream_create(cudaStream_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = NULL;
    if (K2_FORCED(K2_STREAM)) return -2;
    cudaError_t e = cudaStreamCreateWithFlags(out, cudaStreamNonBlocking);
    if (e != cudaSuccess) { *out = NULL; (void)cudaGetLastError(); return (int)e; }
    return 0;
}

// `waiter` waits for all work queued on `after` so far (no host sync).
extern "C" int zkml_1to1_k2_stream_wait(cudaStream_t waiter, cudaStream_t after) {
    (void)cudaGetLastError();
    if (K2_FORCED(K2_EVENT)) return -2;
    cudaEvent_t ev;
    cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
    e = cudaEventRecord(ev, after);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(waiter, ev, 0);
    cudaError_t d = cudaEventDestroy(ev);
    if (e != cudaSuccess) return (int)e;
    return (int)d;
}

extern "C" int zkml_1to1_k2_mem_total(size_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    size_t free_b = 0, total_b = 0;
    cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) { *out = 0; return (int)e; }
    *out = total_b;
    return 0;
}

extern "C" int zkml_1to1_k2_mem_free(size_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    size_t free_b = 0, total_b = 0;
    cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) { *out = 0; return (int)e; }
    *out = free_b;
    return 0;
}

// Driver free bytes, never the pool's estimate: the macro in devpool.h adds idle and pending pool bytes to
// `free`, the parenthesised call below skips it. C4-MEM and AK3-MEM read this (review of W6, F-1).
extern "C" int zkml_1to1_k2_mem_free_raw(size_t* out) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    size_t free_b = 0, total_b = 0;
    cudaError_t e = (cudaMemGetInfo)(&free_b, &total_b);
    if (e != cudaSuccess) { *out = 0; return (int)e; }
    *out = free_b;
    return 0;
}

// Pinned host memory for the staging slots.
extern "C" int zkml_1to1_k2_host_alloc(void** out, size_t bytes) {
    (void)cudaGetLastError();
    if (out == NULL) return -1;
    *out = NULL;
    if (K2_FORCED(K2_HOST)) return (int)cudaErrorMemoryAllocation;
    cudaError_t e = cudaHostAlloc(out, bytes, cudaHostAllocDefault);
    if (e != cudaSuccess) { *out = NULL; (void)cudaGetLastError(); return (int)e; }
    return 0;
}

// Staged bytes may be private: zero them before the free.
extern "C" int zkml_1to1_k2_host_free(void* p, size_t bytes) {
    (void)cudaGetLastError();
    if (p == NULL) return 0;
    explicit_bzero(p, bytes);
    return (int)cudaFreeHost(p);
}

// MADV_DONTFORK and MADV_DONTDUMP over the whole pages of [p, p + bytes).
static int k2_advise(void* p, size_t bytes) {
    if (K2_FORCED(K2_ADVISE)) return -3;
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return -3;
    uintptr_t m = (uintptr_t)pg - 1, b = (uintptr_t)p & ~m, e = (uintptr_t)p + bytes;
    if (e < (uintptr_t)p || e + m < e) return -1;
    e = (e + m) & ~m;
    if (madvise((void*)b, e - b, MADV_DONTFORK) != 0 || madvise((void*)b, e - b, MADV_DONTDUMP) != 0) return -3;
    return 0;
}

// R-12 (b0) store chunk: anonymous, 2 MiB aligned, huge pages advised, not
// in a fork child or a core dump. The caller faults it in, then registers.
extern "C" int zkml_1to1_k2_host_map(void** out, size_t bytes) {
    (void)cudaGetLastError();
    if (out == NULL || bytes == 0) return -1;
    *out = NULL;
    if (K2_FORCED(K2_MAP)) return (int)cudaErrorMemoryAllocation;
    const size_t a = (size_t)2 << 20;
    size_t len = (bytes + 4095) & ~(size_t)4095;
    if (len < bytes || len + a < len) return -1;
    void* p = mmap(NULL, len + a, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return -2;
    uintptr_t b = ((uintptr_t)p + a - 1) & ~(uintptr_t)(a - 1);
    size_t head = b - (uintptr_t)p, tail = a - head;
    if (head) (void)munmap(p, head);
    if (tail) (void)munmap((char*)b + len, tail);
    (void)madvise((void*)b, len, MADV_HUGEPAGE);
    if (k2_advise((void*)b, len) != 0) {
        (void)munmap((void*)b, len);
        return -3;
    }
    *out = (void*)b;
    return 0;
}

// The store's cudaHostAlloc fallback chunk gets the advice of a mapped one.
extern "C" int zkml_1to1_k2_host_advise(void* p, size_t bytes) {
    (void)cudaGetLastError();
    if (p == NULL || bytes == 0) return -1;
    return k2_advise(p, bytes);
}

// Page-locks a mapped chunk for the driver (cudaMemoryTypeHost after).
extern "C" int zkml_1to1_k2_host_register(void* p, size_t bytes) {
    (void)cudaGetLastError();
    if (p == NULL || bytes == 0) return -1;
    return (int)cudaHostRegister(p, bytes, cudaHostRegisterDefault);
}

extern "C" int zkml_1to1_k2_host_unregister(void* p) {
    (void)cudaGetLastError();
    if (p == NULL) return 0;
    return (int)cudaHostUnregister(p);
}

// The caller scrubbed every byte it handed out; this only unmaps.
extern "C" int zkml_1to1_k2_host_unmap(void* p, size_t bytes) {
    (void)cudaGetLastError();
    if (p == NULL) return 0;
    size_t len = (bytes + 4095) & ~(size_t)4095;
    return munmap(p, len) == 0 ? 0 : -1;
}
