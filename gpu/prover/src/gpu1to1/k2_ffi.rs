//! K2 FFI. Entry points in `cuda/1to1/k2_arena.cu`. Each returns 0,
//! a `cudaError_t` or a negative code of ours.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k2_clear_error() -> i32;
    pub(crate) fn zkml_1to1_k2_malloc(out: *mut *mut c_void, bytes: usize) -> i32;
    pub(crate) fn zkml_1to1_k2_free(p: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_free_scrubbed(p: *mut c_void, s: *mut c_void) -> i32;
    /// The plain copy on stream `s`, then a sync.
    pub(crate) fn zkml_1to1_k2_d2h(dst: *mut c_void, src: *const c_void, bytes: usize, s: *mut c_void) -> i32;
    /// `pinned != 0`: the pin's staged copy `zkml_xfer_h2d` (`cuda/host_xfer.cu`).
    pub(crate) fn zkml_1to1_k2_h2d_by(dst: *mut c_void, src: *const c_void, bytes: usize, s: *mut c_void, pinned: i32)
    -> i32;
    pub(crate) fn zkml_1to1_k2_d2h_by(dst: *mut c_void, src: *const c_void, bytes: usize, s: *mut c_void, pinned: i32)
    -> i32;
    /// One `cudaMemcpyAsync` on `s`, no sync; `dir` 1 is H2D, 2 is D2H.
    pub(crate) fn zkml_1to1_k2_copy_async(dst: *mut c_void, src: *const c_void, bytes: usize, dir: i32, s: *mut c_void)
    -> i32;
    pub(crate) fn zkml_1to1_k2_memset(p: *mut c_void, v: i32, bytes: usize, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_sync(s: *mut c_void) -> i32;
    /// `cudaMemsetAsync` on `s` only, no sync (R-12 (a) scrub).
    pub(crate) fn zkml_1to1_k2_memset_async(p: *mut c_void, v: i32, bytes: usize, s: *mut c_void) -> i32;
    /// A timing-free event.
    pub(crate) fn zkml_1to1_k2_event_create(out: *mut *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_event_destroy(ev: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_event_record(ev: *mut c_void, s: *mut c_void) -> i32;
    /// `cudaStreamWaitEvent(s, ev)`: no host sync.
    pub(crate) fn zkml_1to1_k2_wait_event(s: *mut c_void, ev: *mut c_void) -> i32;
    /// `cudaStreamIsCapturing`: `*out` is 1 while `s` captures a graph.
    pub(crate) fn zkml_1to1_k2_is_capturing(s: *mut c_void, out: *mut i32) -> i32;
    /// `cudaDeviceSynchronize`: teardown and the port-form drop fallback.
    pub(crate) fn zkml_1to1_k2_device_sync() -> i32;
    pub(crate) fn zkml_1to1_k2_stream_create(out: *mut *mut c_void) -> i32;
    /// `waiter` waits for the work queued on `after` so far (an event, no host sync).
    pub(crate) fn zkml_1to1_k2_stream_wait(waiter: *mut c_void, after: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_mem_total(out: *mut usize) -> i32;
    /// Free device bytes now (`cudaMemGetInfo`).
    pub(crate) fn zkml_1to1_k2_mem_free(out: *mut usize) -> i32;
    /// Driver free bytes without the pool's idle and pending bytes (telemetry only).
    pub(crate) fn zkml_1to1_k2_mem_free_raw(out: *mut usize) -> i32;
    /// `cudaHostAlloc` for the staging slots.
    pub(crate) fn zkml_1to1_k2_host_alloc(out: *mut *mut c_void, bytes: usize) -> i32;
    /// Zeroes `bytes`, then `cudaFreeHost`.
    pub(crate) fn zkml_1to1_k2_host_free(p: *mut c_void, bytes: usize) -> i32;
    /// A 2 MiB aligned anonymous map of `bytes`, huge pages advised, kept out
    /// of fork children and core dumps; not faulted in, not registered.
    pub(crate) fn zkml_1to1_k2_host_map(out: *mut *mut c_void, bytes: usize) -> i32;
    /// `cudaHostRegister` of a mapped range.
    pub(crate) fn zkml_1to1_k2_host_register(p: *mut c_void, bytes: usize) -> i32;
    pub(crate) fn zkml_1to1_k2_host_unregister(p: *mut c_void) -> i32;
    /// `munmap`; the caller scrubbed the bytes first.
    pub(crate) fn zkml_1to1_k2_host_unmap(p: *mut c_void, bytes: usize) -> i32;
    /// `MADV_DONTFORK` and `MADV_DONTDUMP` over the pages of a host range.
    pub(crate) fn zkml_1to1_k2_host_advise(p: *mut c_void, bytes: usize) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Device test only: 1 malloc, 2 h2d, 3 d2h, 4 memset, 5 stream, 6 event,
    /// 7 host alloc, 8 free, 9 sync, 10 host map, 11 host advise; 0 off.
    pub(crate) fn zkml_1to1_k2_force_fail(step: i32);
    /// As `zkml_1to1_k2_force_fail`, after `skip` calls of that step pass.
    pub(crate) fn zkml_1to1_k2_force_fail_skip(step: i32, skip: i32);
    /// R-13 gate: on `s`, spin `ns` ns, then copy `n` u64 `src` to `dst`.
    pub(crate) fn zkml_1to1_k2_test_slow_copy(dst: *mut c_void, src: *const c_void, n: usize, ns: u64, s: *mut c_void)
    -> i32;
    /// On `s`, spin `ns` nanoseconds.
    pub(crate) fn zkml_1to1_k2_test_spin(ns: u64, s: *mut c_void) -> i32;
    /// R-11: on `s`, `dst[i] = src[i] * k + i` over `n` u64, no sync.
    pub(crate) fn zkml_1to1_k2_test_mix(dst: *mut c_void, src: *const c_void, n: usize, k: u64, s: *mut c_void)
    -> i32;
    /// R-11: `cudaStreamBeginCapture(s, global mode)`.
    pub(crate) fn zkml_1to1_k2_test_capture_begin(s: *mut c_void) -> i32;
    /// R-11: end the capture of `s` and instantiate it into `*exec`.
    pub(crate) fn zkml_1to1_k2_test_capture_end(s: *mut c_void, exec: *mut *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_test_graph_launch(exec: *mut c_void, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k2_test_graph_destroy(exec: *mut c_void) -> i32;
    /// R-12 (b0): `*out` is 1 if `p` is page-locked host memory.
    pub(crate) fn zkml_1to1_k2_test_is_pinned(p: *const c_void, out: *mut i32) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k2_clear_error() }
}
