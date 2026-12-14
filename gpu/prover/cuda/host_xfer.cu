// Pinned staging copies, no kernels. Workers only ever move host bytes.

#include <cuda_runtime.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <system_error>
#include <thread>

#define XFER_MIB ((size_t)1 << 20)
#define XFER_SLOTS 10
#define XFER_WORKERS_H2D 4
#define XFER_WORKERS_D2H 8
#define XFER_CHUNK_MAX (16 * XFER_MIB)
#ifndef XFER_MIN_H2D
#define XFER_MIN_H2D (1 * XFER_MIB)
#endif
#ifndef XFER_MIN_D2H
#define XFER_MIN_D2H (1 * XFER_MIB)
#endif
#define XFER_HUGE ((size_t)2 << 20)
// The pool refused MADV_DONTFORK or MADV_DONTDUMP: the copy goes pageable.
#define XFER_ADVISE_REFUSED (-4)

static std::mutex s_mu;  // held for one whole transfer
static uint8_t* s_pool = nullptr;
static size_t s_pool_bytes = 0;
static std::once_flag s_exit_hook;
static std::atomic<size_t> s_min_h2d{XFER_MIN_H2D};
static std::atomic<size_t> s_min_d2h{XFER_MIN_D2H};
static std::atomic<int> s_force_fail{0};
static std::atomic<uint64_t> s_staged[2];   // by direction: 1 is H2D
static std::atomic<uint64_t> s_pageable[2];  // by direction: 1 is H2D
static std::atomic<uint64_t> s_fallbacks{0};
static std::atomic<uint64_t> s_advise_err{0};

// Staging holds private witness bytes, so it is wiped before it goes back.
static void pool_free_locked() {
    if (!s_pool) return;
    explicit_bzero(s_pool, s_pool_bytes);
    if (cudaFreeHost(s_pool) != cudaSuccess) (void)cudaGetLastError();
    s_pool = nullptr;
    s_pool_bytes = 0;
}

static void pool_at_exit();
static void hook_exit() {
    std::call_once(s_exit_hook, [] { (void)atexit(pool_at_exit); });
}

// Staging holds witness bytes: none in a fork child or a core dump.
static int pool_advise(void* p, size_t bytes) {
    if (s_force_fail.load() == 3) return -1;
    const long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return -1;
    const uintptr_t m = (uintptr_t)pg - 1;
    const uintptr_t b = (uintptr_t)p & ~m, e = ((uintptr_t)p + bytes + m) & ~m;
    if (madvise((void*)b, e - b, MADV_DONTFORK) != 0) return -1;
    return madvise((void*)b, e - b, MADV_DONTDUMP) != 0 ? -1 : 0;
}

static int pool_ensure_locked(size_t bytes) {
    size_t alloc_bytes = bytes;
    if (s_force_fail.load() == 1) {
        pool_free_locked();
        alloc_bytes = SIZE_MAX / 2;  // a real failed pin
    } else if (s_pool_bytes >= bytes && s_force_fail.load() != 3) {
        return 0;
    } else if (s_force_fail.load() == 0 && bytes >= (size_t)XFER_SLOTS * XFER_MIB) {
        // Pre-size once to full 160 MiB ring so larger chunks never re-pin.
        const size_t full = (size_t)XFER_SLOTS * XFER_CHUNK_MAX;
        if (alloc_bytes < full) alloc_bytes = full;
    }
    pool_free_locked();
    void* p = nullptr;
    cudaError_t e = cudaMallocHost(&p, alloc_bytes);
    if (e != cudaSuccess) return (int)e;
    if (pool_advise(p, alloc_bytes) != 0) {
        // Never written, so nothing to wipe.
        if (cudaFreeHost(p) != cudaSuccess) (void)cudaGetLastError();
        if (s_advise_err.fetch_add(1) == 0) {
            fprintf(stderr, "[XFER] staging pool refused MADV_DONTFORK/DONTDUMP; took the pageable copy\n");
        }
        return XFER_ADVISE_REFUSED;
    }
    memset(p, 0, alloc_bytes);
    s_pool = (uint8_t*)p;
    s_pool_bytes = alloc_bytes;
    return 0;
}

struct XferRing {
    std::mutex mu;
    std::condition_variable cv;
    uint8_t* pool;
    uint8_t* host;
    size_t bytes, chunk, n_chunks, n_slots, n_touched, zero_len;
    bool h2d;
    size_t next_chunk, next_zero, n_moving;
    bool stop, caller_done;
    // Per slot: even means step 1 of a use may run, odd means step 2 may run.
    uint64_t gen[XFER_SLOTS];
};

static void ring_zero(XferRing* r) {
    for (;;) {
        size_t s;
        {
            std::lock_guard<std::mutex> l(r->mu);
            s = r->next_zero++;
        }
        if (s >= r->n_touched) return;
        explicit_bzero(r->pool + s * r->chunk, r->zero_len);
    }
}

static void ring_worker(XferRing* r) {
    const uint64_t phase = r->h2d ? 0 : 1;
    for (;;) {
        size_t i;
        {
            std::lock_guard<std::mutex> l(r->mu);
            if (r->stop || r->next_chunk >= r->n_chunks) break;
            i = r->next_chunk++;
        }
        const size_t s = i % r->n_slots;
        const uint64_t want = 2 * (uint64_t)(i / r->n_slots) + phase;
        {
            std::unique_lock<std::mutex> l(r->mu);
            r->cv.wait(l, [&] { return r->stop || r->gen[s] == want; });
            if (r->stop) break;
        }
        uint8_t* slot = r->pool + s * r->chunk;
        uint8_t* host = r->host + i * r->chunk;
        const size_t left = r->bytes - i * r->chunk;
        const size_t len = left < r->chunk ? left : r->chunk;
        if (r->h2d) {
            memcpy(slot, host, len);
        } else {
            memcpy(host, slot, len);
        }
        {
            std::lock_guard<std::mutex> l(r->mu);
            r->gen[s]++;
        }
        r->cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> l(r->mu);
        r->n_moving--;
        r->cv.notify_all();
        r->cv.wait(l, [&] { return r->caller_done && r->n_moving == 0; });
    }
    ring_zero(r);
}

static size_t xfer_workers(bool h2d) {
    const size_t want = h2d ? XFER_WORKERS_H2D : XFER_WORKERS_D2H;
    const size_t hw = std::thread::hardware_concurrency();
    return (hw != 0 && hw < want) ? hw : want;
}

// Persistent workers avoid per-transfer pthread create/join overhead.
struct XferWorkerPool {
    std::mutex mu;
    std::condition_variable cv, done_cv;
    XferRing* active = nullptr;
    uint64_t job_id = 0;
    size_t want_workers = 0;
    size_t running = 0;
    size_t n_threads = 0;
    bool shutdown = false;
    std::thread threads[XFER_WORKERS_D2H];

    void worker_loop(size_t idx) {
        uint64_t seen = 0;
        for (;;) {
            XferRing* r = nullptr;
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return shutdown || (job_id != seen && idx < want_workers); });
                if (shutdown) return;
                seen = job_id;
                r = active;
            }
            ring_worker(r);
            {
                std::lock_guard<std::mutex> l(mu);
                if (--running == 0) {
                    active = nullptr;
                    done_cv.notify_one();
                }
            }
        }
    }

    size_t launch(XferRing* r, size_t want) {
        if (want > XFER_WORKERS_D2H) want = XFER_WORKERS_D2H;
        std::unique_lock<std::mutex> l(mu);
        if (shutdown) return 0;
        try {
            while (n_threads < want) {
                const size_t idx = n_threads;
                threads[idx] = std::thread(&XferWorkerPool::worker_loop, this, idx);
                n_threads++;
            }
        } catch (const std::system_error&) {
        }
        const size_t started = n_threads < want ? n_threads : want;
        if (started == 0) return 0;
        r->n_moving = started;
        active = r;
        want_workers = started;
        running = started;
        job_id++;
        l.unlock();
        cv.notify_all();
        return started;
    }

    void wait_done() {
        std::unique_lock<std::mutex> l(mu);
        done_cv.wait(l, [&] { return running == 0; });
    }

    void stop_all() {
        size_t n = 0;
        {
            std::lock_guard<std::mutex> l(mu);
            if (shutdown && n_threads == 0) return;
            shutdown = true;
            n = n_threads;
        }
        cv.notify_all();
        for (size_t i = 0; i < n; ++i) {
            if (threads[i].joinable()) threads[i].join();
        }
        std::lock_guard<std::mutex> l(mu);
        n_threads = 0;
    }

    ~XferWorkerPool() { stop_all(); }
};

static XferWorkerPool s_wpool;

static void pool_at_exit() {
    std::unique_lock<std::mutex> l(s_mu, std::try_to_lock);
    if (!l.owns_lock()) return;
    s_wpool.stop_all();
    fprintf(stderr,
            "[XFER] h2d staged=%llu pageable=%llu d2h staged=%llu pageable=%llu fallbacks=%llu advise_err=%llu\n",
            (unsigned long long)s_staged[1].load(), (unsigned long long)s_pageable[1].load(),
            (unsigned long long)s_staged[0].load(), (unsigned long long)s_pageable[0].load(),
            (unsigned long long)s_fallbacks.load(), (unsigned long long)s_advise_err.load());
    pool_free_locked();
}

// 0 on success. On failure the destination holds no promised bytes.
static int xfer_staged(bool h2d, uint8_t* dev, uint8_t* host, size_t bytes, size_t chunk) {
    if (bytes == 0) return 0;
    hook_exit();
    // A pending error belongs to an earlier call; the pageable path keeps it.
    if (cudaPeekAtLastError() != cudaSuccess) return -1;
    std::unique_lock<std::mutex> busy(s_mu, std::try_to_lock);
    if (!busy.owns_lock()) return -2;
    int rc = pool_ensure_locked(chunk * XFER_SLOTS);
    if (rc != 0) {
        (void)cudaGetLastError();
        return rc;
    }

    // Single-chunk fast path avoids waking worker threads.
    if (bytes <= chunk) {
        cudaError_t e;
        if (h2d) {
            memcpy(s_pool, host, bytes);
            e = cudaMemcpy(dev, s_pool, bytes, cudaMemcpyHostToDevice);
        } else {
            e = cudaMemcpy(s_pool, dev, bytes, cudaMemcpyDeviceToHost);
            if (e == cudaSuccess) memcpy(host, s_pool, bytes);
        }
        explicit_bzero(s_pool, bytes);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return (int)e;
        }
        s_staged[h2d ? 1 : 0].fetch_add(bytes);
        return 0;
    }

    const size_t max_workers = xfer_workers(h2d);
    XferRing r;
    r.pool = s_pool;
    r.host = host;
    r.bytes = bytes;
    r.chunk = chunk;
    r.n_chunks = (bytes + chunk - 1) / chunk;
    r.n_slots = max_workers + 2;
    r.n_touched = r.n_chunks < r.n_slots ? r.n_chunks : r.n_slots;
    r.zero_len = bytes < chunk ? bytes : chunk;
    r.h2d = h2d;
    r.next_chunk = r.next_zero = 0;
    r.stop = r.caller_done = false;
    for (size_t s = 0; s < XFER_SLOTS; ++s) r.gen[s] = 0;
    const size_t want = r.n_chunks < max_workers ? r.n_chunks : max_workers;
    if (s_wpool.launch(&r, want) == 0) return -3;

    const uint64_t phase = h2d ? 1 : 0;
    for (size_t i = 0; i < r.n_chunks; ++i) {
        const size_t s = i % r.n_slots;
        const uint64_t want_gen = 2 * (uint64_t)(i / r.n_slots) + phase;
        {
            std::unique_lock<std::mutex> l(r.mu);
            r.cv.wait(l, [&] { return r.gen[s] == want_gen; });
        }
        uint8_t* slot = r.pool + s * chunk;
        const size_t left = bytes - i * chunk;
        const size_t len = left < chunk ? left : chunk;
        uint8_t* d = (s_force_fail.load() == 2 && i == 1) ? nullptr : dev + i * chunk;
        cudaError_t e = h2d ? cudaMemcpy(d, slot, len, cudaMemcpyHostToDevice)
                            : cudaMemcpy(slot, d, len, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            rc = (int)e;
            break;
        }
        {
            std::lock_guard<std::mutex> l(r.mu);
            r.gen[s]++;
        }
        r.cv.notify_all();
    }
    {
        // Wipe a slot only once no worker can still move bytes through it.
        std::unique_lock<std::mutex> l(r.mu);
        if (rc != 0) r.stop = true;
        r.caller_done = true;
        r.cv.notify_all();
        r.cv.wait(l, [&] { return r.n_moving == 0; });
    }
    ring_zero(&r);
    s_wpool.wait_done();
    if (rc != 0) {
        (void)cudaGetLastError();
        return rc;
    }
    s_staged[h2d ? 1 : 0].fetch_add(bytes);
    return 0;
}

static size_t auto_chunk(bool h2d, size_t bytes) {
    size_t c = bytes / xfer_workers(h2d);
    if (c < XFER_MIB) c = XFER_MIB;
    if (c > XFER_CHUNK_MAX) c = XFER_CHUNK_MAX;
    return c;
}

static void note_fallback(int rc) {
    if (s_fallbacks.fetch_add(1) == 0) {
        fprintf(stderr, "[XFER] staged copy failed (rc=%d); took the pageable copy\n", rc);
    }
}

// 4 KiB first touch is the slow part of a download into a fresh buffer.
static void advise_huge(void* h, size_t bytes) {
    const uintptr_t lo = ((uintptr_t)h + XFER_HUGE - 1) & ~(uintptr_t)(XFER_HUGE - 1);
    const uintptr_t hi = ((uintptr_t)h + bytes) & ~(uintptr_t)(XFER_HUGE - 1);
    if (hi > lo) (void)madvise((void*)lo, hi - lo, MADV_HUGEPAGE);
}

// Pinned when it pays, else the pageable copy. 0 on success.
extern "C" int zkml_xfer_h2d(void* d, const void* h, size_t bytes) {
    hook_exit();
    if (bytes != 0 && bytes >= s_min_h2d.load()) {
        int rc = xfer_staged(true, (uint8_t*)d, (uint8_t*)h, bytes, auto_chunk(true, bytes));
        if (rc == 0) return 0;
        note_fallback(rc);
    }
    s_pageable[1].fetch_add(bytes);
    return cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : 1;
}

extern "C" int zkml_xfer_d2h(void* h, const void* d, size_t bytes) {
    hook_exit();
    if (bytes != 0 && bytes >= s_min_d2h.load()) {
        advise_huge(h, bytes);
        int rc = xfer_staged(false, (uint8_t*)d, (uint8_t*)h, bytes, auto_chunk(false, bytes));
        if (rc == 0) return 0;
        note_fallback(rc);
    }
    s_pageable[0].fetch_add(bytes);
    return cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : 1;
}

// SIZE_MAX restores the default floor.
extern "C" void zkml_xfer_set_floors(size_t h2d, size_t d2h) {
    s_min_h2d.store(h2d == SIZE_MAX ? XFER_MIN_H2D : h2d);
    s_min_d2h.store(d2h == SIZE_MAX ? XFER_MIN_D2H : d2h);
}

// The staged path alone, at a given chunk, with no floor and no fallback.
extern "C" int zkml_xfer_staged(int h2d, void* d, void* h, size_t bytes, size_t chunk) {
    return xfer_staged(h2d != 0, (uint8_t*)d, (uint8_t*)h, bytes, chunk);
}

// Test hook: 0 off, 1 fail the pin, 2 fail the second chunk copy, 3 fail
// the fork and dump advice of a fresh pool.
extern "C" void zkml_xfer_force_failure(int mode) {
    s_force_fail.store(mode);
}

extern "C" void zkml_xfer_counters(uint64_t* staged_bytes, uint64_t* fallbacks) {
    *staged_bytes = s_staged[0].load() + s_staged[1].load();
    *fallbacks = s_fallbacks.load();
}

// Staging pools refused because the fork and dump advice failed.
extern "C" uint64_t zkml_xfer_advise_refusals(void) {
    return s_advise_err.load();
}

// Test hook: the staging pool (null and 0 if none).
extern "C" void zkml_xfer_pool_span(void** p, size_t* bytes) {
    std::lock_guard<std::mutex> l(s_mu);
    *p = s_pool;
    *bytes = s_pool_bytes;
}

extern "C" int zkml_xfer_pool_is_zero(void) {
    std::lock_guard<std::mutex> l(s_mu);
    for (size_t i = 0; i < s_pool_bytes; ++i) {
        if (s_pool[i] != 0) return 0;
    }
    return 1;
}
