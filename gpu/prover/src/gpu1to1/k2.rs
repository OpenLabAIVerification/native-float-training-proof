//! K2: device memory arena.
//!
//! With `ZKML_1TO1_K2` off `alloc` is a plain `cudaMalloc` and drop is
//! `cudaFree`. Transfers take the pin's pinned staging (`zkml_xfer_h2d/d2h`)
//! when `ZKML_GPU_XFER_PINNED` is on, else a pageable copy; bytes do not depend
//! on the path. The pool and the cap come with the K2 flag.
//!
//! Owner-thread rule: a `Block` (or a mirror view) dropped on a rayon worker is
//! not freed there. It goes to a deferred list, and the next K2 call on a
//! non-worker thread frees it, so every CUDA call of K2 stays off the workers.
//!
//! Streams (spec R-1, R-12 (c)): every copy and scrub entry takes a
//! stream. The `*_on` forms and `SecretBuf`'s stream forms are for v1 twins;
//! the forms without a stream are the 1:1 port's and pass `Stream::main()`.
//!
//! Exit line (gate logs): `[1TO1-ARENA] peak= cap= in_use= pool_hits=
//! evicted= overcap= deferred= stale=
//! hash_calls= hash_bytes= hash_ms=`, once, at process exit, if K2 allocated,
//! after the `[1TO1-MIRROR]` lines (`mirror::print_exit_lines`).

use crate::gpu1to1::core::{B, DevElem, DevErr, DevResult, E, TwinProbe};
use crate::gpu1to1::k2_ffi as ffi;
use crate::gpu1to1::mirror::DevView;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

/// The census keys of the 3 transfer twins.
pub const KEYS: &[&str] = &["sub.1to1.k2.materialize", "sub.1to1.k2.adopt", "sub.1to1.k2.materialize_ext"];

/// One switch for the 3 transfer twins, apart from the pool.
pub const XFER_TWINS: bool = true;

/// H34 (`gpu_pipeline.rs`, `materialize_at`, device arm): the host values of a
/// device-only base buffer of `n` elements. A length that is not the handle's
/// returns `None` before the probe, so the pin line runs as before.
pub fn hook_materialize(h: &crate::gpu_ntt::GpuMatrix, n: usize) -> Option<Vec<B>> {
    if !XFER_TWINS || n == 0 || h.len_u64() != n {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.k2.materialize");
    let r = crate::profile::timed("sub.1to1.k2.materialize", || p.try_dev(|| xfer::materialize(h.dev_ptr(), n)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// `gpu_pipeline.rs`, `materialize_ext_at`, device arm: `n` ext elements
/// from the `EXT_D n` interleaved u64. Another length returns `None` before the
/// probe, so the pin's length assert fires as before.
pub fn hook_materialize_ext(h: &crate::gpu_ntt::GpuMatrix, n: usize) -> Option<Vec<E>> {
    if !XFER_TWINS || n == 0 || Some(h.len_u64()) != n.checked_mul(crate::gpu1to1::core::EXT_D) {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.k2.materialize_ext");
    let r = crate::profile::timed("sub.1to1.k2.materialize_ext", || p.try_dev(|| xfer::materialize_ext(h.dev_ptr(), n)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

/// H35 (`gpu_pipeline.rs`, `adopt_marked`, the backing): the device copy of
/// `out` that `GpuMatrix::register(&conv_to_u64(out))` would make. An empty
/// `out` returns `None` before the probe (the pin line decides it).
pub fn hook_adopt(out: &[B]) -> Option<crate::gpu_ntt::GpuMatrix> {
    if !XFER_TWINS || out.is_empty() {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.k2.adopt");
    let r = crate::profile::timed("sub.1to1.k2.adopt", || p.try_dev(|| xfer::adopt(out)));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Scratch for one twin call; returned to the pool at drop.
    Work,
    /// Lives across twin calls (published mirrors, resident trees).
    Persist,
    /// Pads and masks: never pooled or published.
    Secret,
}

static IN_USE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static OVERCAP: AtomicU64 = AtomicU64::new(0);
static DEFERRED_TOTAL: AtomicU64 = AtomicU64::new(0);
static USED: AtomicBool = AtomicBool::new(false);

/// A device allocation that has left its `Block` (deferred or being freed).
pub(crate) struct RawBlock {
    ptr: usize,
    /// Device bytes held: the size class for a pooled block, else `bytes`.
    held: usize,
    class: Class,
    pooled: bool,
    /// Slab memory (R-12): the slab owns it, so a release frees nothing.
    borrowed: bool,
}

static DEFERRED: Mutex<Vec<RawBlock>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// True on a rayon worker thread, where K2 makes no CUDA call.
pub(crate) fn on_worker() -> bool {
    rayon::current_thread_index().is_some()
}

/// Every K2 entry calls this first: the exit line, then the deferred frees.
pub(crate) fn enter() {
    if on_worker() {
        return;
    }
    if !USED.swap(true, Ordering::Relaxed) {
        register_exit();
    }
    drain_deferred();
}

/// A pin matrix whose last view dropped on a worker; freed by the owner.
struct DeferredMatrix(#[allow(dead_code)] std::sync::Arc<crate::gpu_ntt::GpuMatrix>);
// SAFETY: the handle only moves to the owner thread, which drops it.
unsafe impl Send for DeferredMatrix {}

static DEFERRED_MATRICES: Mutex<Vec<DeferredMatrix>> = Mutex::new(Vec::new());

/// Drops `m` now (owner thread) or defers it (rayon worker).
pub(crate) fn release_matrix(m: std::sync::Arc<crate::gpu_ntt::GpuMatrix>) {
    if on_worker() {
        DEFERRED_TOTAL.fetch_add(1, Ordering::Relaxed);
        lock(&DEFERRED_MATRICES).push(DeferredMatrix(m));
    }
}

fn drain_deferred() {
    let list = std::mem::take(&mut *lock(&DEFERRED));
    for raw in list {
        release(raw);
    }
    drop(std::mem::take(&mut *lock(&DEFERRED_MATRICES)));
}

/// (evicted, overcap) since start.
pub fn arena_counts() -> (u64, u64) {
    (EVICTED.load(Ordering::Relaxed), OVERCAP.load(Ordering::Relaxed))
}

pub(crate) fn count_evicted(n: u64) {
    EVICTED.fetch_add(n, Ordering::Relaxed);
}

pub(crate) use secret::count_mismatched;

/// Returns pooled free blocks to the driver.
pub(crate) fn trim_pool() {
    crate::gpu1to1::a8::trim_scratch();
    let _ = pool::trim();
}

#[cfg(test)]
pub(crate) fn pool_trim_for_tests() -> usize {
    pool::trim()
}

/// Number of blocks and matrices waiting for the owner thread.
pub fn deferred_len() -> usize {
    lock(&DEFERRED).len() + lock(&DEFERRED_MATRICES).len()
}

/// Frees a block now (owner thread) or defers it (rayon worker).
pub(crate) fn release(raw: RawBlock) {
    if raw.ptr == 0 || raw.borrowed {
        return;
    }
    if on_worker() {
        DEFERRED_TOTAL.fetch_add(1, Ordering::Relaxed);
        lock(&DEFERRED).push(raw);
        return;
    }
    if raw.pooled && k2_on() {
        pool::put(raw);
        return;
    }
    free_now(raw, Stream::main());
}

/// Scrubs a `Secret` block on `s` (stream-ordered), then frees it.
fn free_now(raw: RawBlock, s: Stream) {
    if raw.borrowed {
        return;
    }
    // SAFETY: `ptr` is a live allocation of `bytes` made by `alloc`.
    unsafe {
        let mut scrubbed = false;
        if raw.class == Class::Secret {
            let skip = crate::gpu1to1::k2_test_hooks::skip_zero();
            let rc = if skip { 0 } else { ffi::zkml_1to1_k2_memset_async(raw.ptr as *mut c_void, 0, raw.held, s.raw()) };
            if rc != 0 {
                let _ = ffi::clear_error();
                secret::count_mismatched(if rc == 4 { "free.scrub_memset.cudart_unloading" } else { "free.scrub_memset" });
            } else if !skip {
                scrubbed = true;
            }
            crate::gpu1to1::k2_test_hooks::after_zero(raw.ptr as *const c_void, raw.held, s.raw());
        }
        let frc = if scrubbed {
            ffi::zkml_1to1_k2_free_scrubbed(raw.ptr as *mut c_void, s.raw())
        } else {
            ffi::zkml_1to1_k2_free(raw.ptr as *mut c_void)
        };
        if frc != 0 {
            let _ = ffi::clear_error();
        }
    }
    IN_USE.fetch_sub(raw.held, Ordering::Relaxed);
}

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> i32;
}

extern "C" fn at_exit() {
    if !on_worker() {
        drain_deferred();
        drain_quarantine();
        pool::trim();
        slab::teardown();
        host_store::teardown();
    }
    secret::print_priv_line();
    crate::gpu1to1::mirror::print_exit_lines();
    let (hc, hb, hn) = crate::gpu1to1::mirror::hash_counts();
    eprintln!(
        "[1TO1-ARENA] peak={} cap={} in_use={} pool_hits={} evicted={} overcap={} deferred={} stale={} hash_calls={} hash_bytes={} hash_ms={:.3}",
        peak_bytes(),
        CAP.get().copied().unwrap_or(0),
        in_use_bytes(),
        pool::hits(),
        EVICTED.load(Ordering::Relaxed),
        OVERCAP.load(Ordering::Relaxed),
        DEFERRED_TOTAL.load(Ordering::Relaxed),
        crate::gpu1to1::mirror::stale_count(),
        hc,
        hb,
        hn as f64 / 1e6,
    );
}

fn register_exit() {
    static ONCE: Once = Once::new();
    // SAFETY: `at_exit` is a plain `extern "C" fn()` with no arguments.
    ONCE.call_once(|| {
        // Init CUDA first: atexit is LIFO, so this runs before its teardown.
        let mut total = 0usize;
        // SAFETY: `total` is a valid out pointer.
        let _ = unsafe { ffi::zkml_1to1_k2_mem_total(&mut total) };
        let _ = ffi::clear_error();
        let _ = unsafe { atexit(at_exit) };
    });
}

/// One device allocation. Drop scrubs a `Secret` block, then frees it.
pub struct Block {
    ptr: usize,
    bytes: usize,
    held: usize,
    class: Class,
    pooled: bool,
    id: u64,
    borrowed: bool,
}

impl Block {
    pub fn ptr(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn class(&self) -> Class {
        self.class
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Device bytes behind the block (its size class when pooled).
    pub fn held_bytes(&self) -> usize {
        self.held
    }
    pub(crate) fn null(class: Class) -> Block {
        Block { ptr: 0, bytes: 0, held: 0, class, pooled: false, id: 0, borrowed: false }
    }
    /// Leaves the block without freeing it; the caller owns the allocation.
    /// A `Secret` block inside the slab (R-12); its drop frees nothing.
    pub(crate) fn borrowed(ptr: usize, bytes: usize) -> Block {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Block { ptr, bytes, held: 0, class: Class::Secret, pooled: false, id, borrowed: true }
    }
    pub(crate) fn into_raw(mut self) -> RawBlock {
        let raw =
            RawBlock { ptr: self.ptr, held: self.held, class: self.class, pooled: self.pooled, borrowed: self.borrowed };
        self.ptr = 0;
        raw
    }
    /// A pad or mask class is never pooled.
    pub(crate) fn set_class(&mut self, class: Class) {
        self.class = class;
        if class == Class::Secret {
            self.pooled = false;
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let raw =
            RawBlock { ptr: self.ptr, held: self.held, class: self.class, pooled: self.pooled, borrowed: self.borrowed };
        self.ptr = 0;
        release(raw);
    }
}

/// A device block of `bytes` (uninitialised). Zero bytes is a null block.
/// K2 on: `Work` and `Persist` come from the size-class pool, and an alloc past
/// the cap or a driver OOM runs the pressure path.
pub fn alloc(bytes: usize, class: Class) -> DevResult<Block> {
    enter();
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    if bytes == 0 {
        return Ok(Block { id, ..Block::null(class) });
    }
    if on_worker() {
        return Err(DevErr::Shape("k2::alloc on a rayon worker"));
    }
    let k2 = k2_on();
    let cs = if k2 && matches!(class, Class::Work | Class::Persist) { pool::class_size(bytes) } else { None };
    let held = cs.unwrap_or(bytes);
    if let Some(c) = cs {
        if let Some(p) = pool::take(c) {
            return Ok(handed_out(p, bytes, c, class, true, id));
        }
    }
    if k2 {
        let need = || in_use_bytes().saturating_add(pool::free_bytes()).saturating_add(held);
        if let Some(cap) = bound_cap().filter(|&c| need() > c) {
            pressure(need() - cap);
            let cap = bound_cap().unwrap_or(cap);
            if need() > cap {
                OVERCAP.fetch_add(1, Ordering::Relaxed);
                return Err(DevErr::OverCap { bytes, cap });
            }
        }
    }
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out pointer.
    let mut rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, held) };
    if rc == CUDA_ERROR_MEMORY_ALLOCATION && k2 && pressure(held) > 0 {
        // SAFETY: as above.
        rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, held) };
    }
    if rc != 0 || p.is_null() {
        return Err(DevErr::Alloc { bytes: held, rc });
    }
    Ok(handed_out(p as usize, bytes, held, class, cs.is_some(), id))
}

fn handed_out(ptr: usize, bytes: usize, held: usize, class: Class, pooled: bool, id: u64) -> Block {
    let now = IN_USE.fetch_add(held, Ordering::Relaxed) + held;
    PEAK.fetch_max(now, Ordering::Relaxed);
    Block { ptr, bytes, held, class, pooled, id, borrowed: false }
}

/// Frees at least `need` bytes if it can: (a) the free list, (b) unheld
/// mirror views LRU, then the free list again. Returns the bytes freed.
fn pressure(need: usize) -> usize {
    // Freed = the drop of in_use + free list: an evicted view passes the pool.
    let start = in_use_bytes().saturating_add(pool::free_bytes());
    let freed = || start.saturating_sub(in_use_bytes().saturating_add(pool::free_bytes()));
    pool::trim();
    if freed() < need {
        let _ = crate::gpu1to1::mirror::evict_lru(need - freed());
        pool::trim();
    }
    freed()
}

static CAP: OnceLock<usize> = OnceLock::new();
const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;

/// `ZKML_1TO1_K2`: the cap, the mirror registry and the pool.
pub(crate) fn k2_on() -> bool {
    crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K2)
}

#[cfg(test)]
pub(crate) static TEST_CAP: AtomicUsize = AtomicUsize::new(0);

/// `ZKML_ARENA_MAX_BYTES`, else 0.90 x total VRAM at first use (0 if unknown).
pub fn cap_bytes() -> usize {
    #[cfg(test)]
    if TEST_CAP.load(Ordering::Relaxed) != 0 {
        return TEST_CAP.load(Ordering::Relaxed);
    }
    *CAP.get_or_init(|| {
        if let Some(b) = crate::gpu1to1::flags::arena_max_bytes() {
            return b;
        }
        let mut total = 0usize;
        // SAFETY: `total` is a valid out pointer.
        let rc = unsafe { ffi::zkml_1to1_k2_mem_total(&mut total) };
        if rc != 0 { 0 } else { total / 10 * 9 }
    })
}

/// Free VRAM that K2 leaves to the pin's own allocator [E].
pub const VRAM_RESERVE: usize = 8 << 30;

#[cfg(test)]
pub(crate) static TEST_RESERVE: AtomicUsize = AtomicUsize::new(0);

fn vram_reserve() -> usize {
    #[cfg(test)]
    if TEST_RESERVE.load(Ordering::Relaxed) != 0 {
        return TEST_RESERVE.load(Ordering::Relaxed);
    }
    VRAM_RESERVE
}

/// The cap an alloc checks: `min(cap_bytes(), in_use + free VRAM -
/// VRAM_RESERVE)`, free VRAM read at each call; `None` if neither is known.
pub fn bound_cap() -> Option<usize> {
    let cap = Some(cap_bytes()).filter(|&c| c > 0);
    let mut free = 0usize;
    // SAFETY: `free` is a valid out pointer.
    if unsafe { ffi::zkml_1to1_k2_mem_free(&mut free) } != 0 {
        let _ = ffi::clear_error();
        return cap;
    }
    let b = in_use_bytes().saturating_add(free).saturating_sub(vram_reserve());
    Some(cap.map_or(b, |c| c.min(b)))
}

pub fn in_use_bytes() -> usize {
    IN_USE.load(Ordering::Relaxed)
}

/// Printed in the `[1TO1-ARENA]` line at exit (gate logs).
pub fn peak_bytes() -> usize {
    PEAK.load(Ordering::Relaxed)
}

// A flag read (it sets the pin's floors for `all`), not a device entry.
use crate::gpu_ntt::xfer_pinned as pin_xfer_pinned;

/// `ZKML_GPU_XFER_PINNED` through the pin's own reader.
fn xfer_pinned() -> bool {
    pin_xfer_pinned()
}

/// A stream handle. The 1:1 port computes on `main()`, the legacy default
/// stream 0; `copy()` is K2's own stream for staged copies; `compute()` is the
/// one non-blocking compute stream of v1 twins (R-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream(usize);

impl Stream {
    pub fn main() -> Stream {
        Stream(0)
    }
    /// One non-blocking stream, made at first use; stream 0 if that fails.
    pub fn copy() -> Stream {
        static COPY: OnceLock<usize> = OnceLock::new();
        Stream(*COPY.get_or_init(|| {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            let rc = unsafe { ffi::zkml_1to1_k2_stream_create(&mut s) };
            if rc != 0 { 0 } else { s as usize }
        }))
    }
    /// The non-blocking compute stream (R-1), made at first use; stream 0
    /// if that fails.
    pub fn compute() -> Stream {
        static COMPUTE: OnceLock<usize> = OnceLock::new();
        Stream(*COMPUTE.get_or_init(|| {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            let rc = unsafe { ffi::zkml_1to1_k2_stream_create(&mut s) };
            if rc != 0 { 0 } else { s as usize }
        }))
    }
    /// A new non-blocking stream (device tests: a 2nd stream).
    #[cfg(all(test, feature = "gk_test"))]
    pub(crate) fn fresh_for_tests() -> Stream {
        let mut s: *mut c_void = std::ptr::null_mut();
        // SAFETY: `s` is a valid out pointer.
        let rc = unsafe { ffi::zkml_1to1_k2_stream_create(&mut s) };
        if rc != 0 { Stream(0) } else { Stream(s as usize) }
    }
    pub(crate) fn from_raw_usize(s: usize) -> Stream {
        Stream(s)
    }
    pub(crate) fn as_usize(self) -> usize {
        self.0
    }
    pub fn raw(self) -> *mut c_void {
        self.0 as *mut c_void
    }
    pub fn is_main(self) -> bool {
        self.0 == 0
    }
    pub fn sync(self) -> DevResult<()> {
        // SAFETY: a stream handle from `main()` or `copy()`.
        let rc = unsafe { ffi::zkml_1to1_k2_sync(self.raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "k2::Stream::sync" }) } else { Ok(()) }
    }
    /// This stream waits for the work queued on stream 0 so far (no host sync).
    pub fn wait_main(self) -> DevResult<()> {
        self.wait_for(Stream::main())
    }
    /// This stream waits for the work queued on `other` so far.
    pub fn wait_for(self, other: Stream) -> DevResult<()> {
        if self.0 == other.0 {
            return Ok(());
        }
        // SAFETY: both are stream handles from `main()` or `copy()`.
        let rc = unsafe { ffi::zkml_1to1_k2_stream_wait(self.raw(), other.raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "k2::Stream::wait_for" }) } else { Ok(()) }
    }
}

/// Bytes per rayon task of a large scrub.
const SCRUB_PAR: usize = 4 << 20;

fn scrub_seq(b: &mut [u8]) {
    if b.is_empty() {
        return;
    }
    // SAFETY: `b` is a valid exclusive slice of `b.len()` bytes.
    unsafe { scrub_raw_bytes(b.as_mut_ptr(), b.len()) };
}

/// Zeroes `bytes` at raw pointer `ptr` (safe on uninitialized capacity).
pub(crate) unsafe fn scrub_raw_bytes(ptr: *mut u8, bytes: usize) {
    if bytes == 0 || ptr.is_null() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn explicit_bzero(s: *mut std::ffi::c_void, n: usize);
        }
        // SAFETY: caller guarantees `[ptr .. ptr + bytes)` is writable.
        unsafe { explicit_bzero(ptr as *mut std::ffi::c_void, bytes) };
    }
    #[cfg(not(target_os = "linux"))]
    {
        for i in 0..bytes {
            // SAFETY: caller guarantees `[ptr .. ptr + bytes)` is writable.
            unsafe { std::ptr::write_volatile(ptr.add(i), 0) };
        }
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Zeroes a host copy of secret bytes so the compiler cannot drop the stores:
/// volatile word stores, split over rayon for a large buffer.
pub(crate) fn scrub(b: &mut [u8]) {
    if b.len() >= 2 * SCRUB_PAR {
        use rayon::prelude::*;
        b.par_chunks_mut(SCRUB_PAR).for_each(scrub_seq);
    } else {
        scrub_seq(b);
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// R-12 (c), (d): host to device on `s` through the async 2-slot ring.
#[allow(dead_code)]
pub(crate) fn h2d_bytes_on(dst: *mut c_void, bytes: &[u8], s: Stream) -> DevResult<()> {
    xfer::h2d_ring(dst as *mut u8, bytes.len(), xfer::SLOT_BYTES, s, |off, b| {
        b.copy_from_slice(&bytes[off..off + b.len()]);
        Ok(())
    })
}

/// R-12 (c), (d): device to host on `s` through the async 2-slot ring.
pub(crate) fn d2h_bytes_on(out: &mut [u8], src: *const c_void, s: Stream) -> DevResult<()> {
    crate::gpu1to1::ak3_mem::note_d2h(out.len());
    xfer::d2h_ring(src as *const u8, out.len(), xfer::SLOT_BYTES, s, |off, b| {
        out[off..off + b.len()].copy_from_slice(b);
        Ok(())
    })
}

/// Host to device of `bytes.len()` bytes into `dst`, by the pin's flag.
pub(crate) fn h2d_bytes(dst: *mut c_void, bytes: &[u8], at: &'static str) -> DevResult<()> {
    h2d_bytes_by(dst, bytes, xfer_pinned(), at)
}

/// As `h2d_bytes`, with the path given (the device test covers both).
pub(crate) fn h2d_bytes_by(dst: *mut c_void, bytes: &[u8], pinned: bool, at: &'static str) -> DevResult<()> {
    enter();
    // SAFETY: `dst` is a device block of at least `bytes.len()` bytes.
    let rc = unsafe {
        ffi::zkml_1to1_k2_h2d_by(dst, bytes.as_ptr() as *const c_void, bytes.len(), Stream::main().raw(), pinned as i32)
    };
    if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
}

/// Device to host of `out.len()` bytes from `src`, by the pin's flag.
pub(crate) fn d2h_bytes(out: &mut [u8], src: *const c_void, at: &'static str) -> DevResult<()> {
    d2h_bytes_by(out, src, xfer_pinned(), at)
}

/// As `d2h_bytes`, with the path given (the device test covers both).
pub(crate) fn d2h_bytes_by(out: &mut [u8], src: *const c_void, pinned: bool, at: &'static str) -> DevResult<()> {
    enter();
    crate::gpu1to1::ak3_mem::note_d2h(out.len());
    // SAFETY: `src` is a device block of at least `out.len()` bytes.
    let rc = unsafe {
        ffi::zkml_1to1_k2_d2h_by(out.as_mut_ptr() as *mut c_void, src, out.len(), Stream::main().raw(), pinned as i32)
    };
    if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
}

/// A typed device buffer of `len` elements.
pub struct DevBuf<T: DevElem> {
    block: Block,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: DevElem> DevBuf<T> {
    /// Uninitialised.
    pub fn alloc(len: usize, class: Class) -> DevResult<Self> {
        let bytes = len.checked_mul(T::BYTES).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        Ok(DevBuf { block: alloc(bytes, class)?, len, _t: PhantomData })
    }

    pub fn zeroed(len: usize, class: Class) -> DevResult<Self> {
        let b = Self::alloc(len, class)?;
        // SAFETY: the block is `len * BYTES` bytes.
        let rc = unsafe { ffi::zkml_1to1_k2_memset_async(b.block.ptr(), 0, b.block.bytes, Stream::main().raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "k2::DevBuf::zeroed" }) } else { Ok(b) }
    }

    /// Packs `host` into a temp buffer (scrubbed on every path for `Secret`),
    /// then copies it.
    pub fn upload(host: &[T], class: Class) -> DevResult<Self> {
        let n = host.len().checked_mul(T::BYTES).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        let (mut sec, mut plain);
        let bytes: &mut [u8] = if class == Class::Secret {
            sec = host_store::PageCopy::<u8>::of_len(n);
            &mut sec
        } else {
            plain = vec![0u8; n];
            &mut plain
        };
        T::pack(host, bytes);
        Self::upload_packed(bytes, host.len(), class)
    }

    /// `bytes` is `len` packed elements.
    pub(crate) fn upload_packed(bytes: &[u8], len: usize, class: Class) -> DevResult<Self> {
        let b = Self::alloc(len, class)?;
        if b.block.bytes != bytes.len() {
            return Err(DevErr::Shape("k2::DevBuf::upload_packed: byte count"));
        }
        if !bytes.is_empty() {
            h2d_bytes(b.block.ptr(), bytes, "k2::DevBuf::upload")?;
        }
        Ok(b)
    }

    /// The raw device bytes (use `download_secret_bytes` for a `Secret` block).
    pub(crate) fn download_bytes(&self) -> DevResult<Vec<u8>> {
        let mut bytes = crate::backend::d2h_dest::<u8>(self.block.bytes);
        self.copy_out(&mut bytes)?;
        Ok(bytes)
    }

    /// The raw device bytes in a copy scrubbed on every drop (R-SC3).
    pub(crate) fn download_secret_bytes(&self) -> DevResult<host_store::PageCopy<u8>> {
        let mut bytes = host_store::PageCopy::<u8>::of_len(self.block.bytes);
        self.copy_out(&mut bytes)?;
        Ok(bytes)
    }

    fn copy_out(&self, out: &mut [u8]) -> DevResult<()> {
        if out.is_empty() {
            return Ok(());
        }
        d2h_bytes(out, self.block.ptr() as *const c_void, "k2::DevBuf::download")
    }

    /// Into a `backend::d2h_dest` buffer (`src/backend.rs:263`), then unpacked.
    /// A `Secret` block's bytes are scrubbed on every path.
    pub fn download(&self) -> DevResult<Vec<T>> {
        if self.block.bytes == 0 {
            return Ok(Vec::new());
        }
        if self.block.class == Class::Secret {
            return Ok(T::unpack(&self.download_secret_bytes()?));
        }
        Ok(T::unpack(&self.download_bytes()?))
    }

    pub fn download_into(&self, dst: &mut [T]) -> DevResult<()> {
        if dst.len() != self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_into: length differs"));
        }
        let v = self.download()?;
        if self.block.class == Class::Secret {
            dst.copy_from_slice(&host_store::PageCopy::adopt(v));
        } else {
            dst.copy_from_slice(&v);
        }
        Ok(())
    }

    /// R-12 (c): zeroed on `s` (`cudaMemsetAsync`, no host sync).
    pub fn zeroed_on(len: usize, class: Class, s: Stream) -> DevResult<Self> {
        slab::refuse_capture(s, "k2::DevBuf::zeroed_on inside a capture")?;
        let b = Self::alloc(len, class)?;
        // SAFETY: the block is `len * BYTES` bytes.
        let rc = unsafe { ffi::zkml_1to1_k2_memset_async(b.block.ptr(), 0, b.block.bytes, s.raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "k2::DevBuf::zeroed_on" }) } else { Ok(b) }
    }

    /// R-12 (d): `host` packed straight into the pinned ring slots and copied
    /// on `s`; no pageable or whole-buffer host copy.
    pub fn upload_on(host: &[T], class: Class, s: Stream) -> DevResult<Self> {
        slab::refuse_capture(s, "k2::DevBuf::upload_on inside a capture")?;
        let b = Self::alloc(host.len(), class)?;
        b.write_on(host, s)?;
        Ok(b)
    }

    /// Writes `host` (exactly `len` elements) into this buffer on `s`.
    pub(crate) fn write_on(&self, host: &[T], s: Stream) -> DevResult<()> {
        if host.len() != self.len {
            return Err(DevErr::Shape("k2::DevBuf::write_on: length differs"));
        }
        let esz = T::BYTES;
        xfer::h2d_ring(self.block.ptr() as *mut u8, self.block.bytes, xfer::chunk_for(esz), s, |off, b| {
            let i = off / esz;
            T::pack(&host[i..i + b.len() / esz], b);
            Ok(())
        })
    }

    /// R-12 (d): the ring on `s`, unpacked directly into `out` per chunk.
    pub fn download_on(&self, s: Stream) -> DevResult<Vec<T>> {
        let esz = T::BYTES;
        let mut out = Vec::new();
        out.try_reserve_exact(self.len).map_err(|_| DevErr::Shape("k2::DevBuf::download_on: host alloc"))?;
        xfer::d2h_ring(self.block.ptr() as *const u8, self.block.bytes, xfer::chunk_for(esz), s, |_, b| {
            T::unpack_into_vec(b, &mut out);
            Ok(())
        })?;
        if out.len() != self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_on: chunks do not cover the buffer"));
        }
        Ok(out)
    }

    /// R-12 (d): the ring on `s`, unpacked directly into caller-owned `out`
    /// (`out.len() == self.len`), avoiding per-call host allocation and page faults.
    pub fn download_into_slice_on(&self, out: &mut [T], s: Stream) -> DevResult<()> {
        if out.len() != self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: length differs"));
        }
        if self.len == 0 {
            return Ok(());
        }
        let esz = T::BYTES;
        let mut written = 0usize;
        xfer::d2h_ring(self.block.ptr() as *const u8, self.block.bytes, xfer::chunk_for(esz), s, |off, b| {
            if off % esz != 0 || b.len() % esz != 0 {
                return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: unaligned chunk"));
            }
            let start = off / esz;
            let cnt = b.len() / esz;
            let Some(end) = start.checked_add(cnt) else {
                return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: overflow"));
            };
            let Some(dst) = out.get_mut(start..end) else {
                return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: out of bounds"));
            };
            if !T::unpack_into_slice(b, dst) {
                return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: unpack size mismatch"));
            }
            written += cnt;
            Ok(())
        })?;
        if written != self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_into_slice_on: chunks do not cover the buffer"));
        }
        Ok(())
    }

    pub fn download_slice_on(&self, start: usize, len: usize, s: Stream) -> DevResult<Vec<T>> {
        let Some(end) = start.checked_add(len) else {
            return Err(DevErr::Shape("k2::DevBuf::download_slice_on: overflow"));
        };
        if end > self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_slice_on: out of bounds"));
        }
        let v = self.download_on(s)?;
        Ok(v[start..end].to_vec())
    }

    pub fn download_range_into_on(&self, start: usize, out: &mut [T], s: Stream) -> DevResult<()> {
        if start == 0 && out.len() == self.len {
            return self.download_into_slice_on(out, s);
        }
        let Some(end) = start.checked_add(out.len()) else {
            return Err(DevErr::Shape("k2::DevBuf::download_range_into_on: overflow"));
        };
        if end > self.len {
            return Err(DevErr::Shape("k2::DevBuf::download_range_into_on: out of bounds"));
        }
        let v = self.download_on(s)?;
        out.copy_from_slice(&v[start..end]);
        Ok(())
    }

    pub(crate) fn drop_synced(self, _scrubbed: bool) {
        drop(self);
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn class(&self) -> Class {
        self.block.class
    }
    pub fn ptr(&self) -> *const u64 {
        self.block.ptr as *const u64
    }
    pub fn ptr_mut(&mut self) -> *mut u64 {
        self.block.ptr as *mut u64
    }

    /// Freeze into a read-only view.
    pub fn view(self) -> DevView<T> {
        let (len, class) = (self.len, self.block.class);
        DevView::from_block(self.block, len, class)
    }

    pub(crate) fn into_block(self) -> Block {
        self.block
    }
    pub(crate) fn set_class(&mut self, class: Class) {
        self.block.set_class(class);
    }
}

pub mod host_store;
mod pool;
mod secret;
pub mod slab;
pub(crate) mod xfer;
#[cfg(test)]
pub(crate) use pool::class_size as pool_class_size;
pub use pool::{POOL_FREE_MAX, POOL_MIN_CLASS, free_bytes as pool_free_bytes, hits as pool_hits};
pub(crate) use secret::drain_quarantine;
#[cfg(test)]
pub(crate) use secret::seen_uses;
pub use secret::{Origin, SecretBuf, priv_counts, quarantine_bytes};
