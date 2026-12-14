//! GF(p^3) device engine for the new arguments (spec v1.3); not wired.

#[cfg(feature = "field_k3")]
pub use crate::gpu1to1::ak3_mem::{Class, DevBuf, DevErr, DevResult, Stream};
#[cfg(feature = "field_k3")]
use crate::gpu1to1::ak3_mem::RawBlock;
#[cfg(all(test, feature = "field_k3"))]
use crate::gpu1to1::ak3_mem::release;
#[cfg(not(feature = "field_k3"))]
pub use crate::gpu1to1::core::{DevErr, DevResult};
#[cfg(not(feature = "field_k3"))]
pub use crate::gpu1to1::k2::{Class, DevBuf, Stream};
#[cfg(not(feature = "field_k3"))]
use crate::gpu1to1::k2::RawBlock;
#[cfg(all(test, not(feature = "field_k3")))]
use crate::gpu1to1::k2::release;
use crate::gpu1to1::ak3_ffi as ffi;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Once, OnceLock};

/// One GF(p^3) element: canonical coordinates, coordinate 0 first.
pub type E3 = [u64; 3];

pub const P: u64 = 0xFFFF_FFFF_0000_0001;
pub const ZERO: E3 = [0, 0, 0];
pub const ONE: E3 = [1, 0, 0];

/// Device error bits, as in `cuda/1to1/s2ak3_e3.cu`.
pub const E_NONCANON: u32 = 1;
pub const E_INDEX: u32 = 2;
/// Host bit: a block of this engine failed its scrub (R-SC3, fail closed).
pub const E_SCRUB: u32 = 4;

/// Limits of the device entries.
pub const PT_MAX: usize = 40;
pub const LC_MAX: usize = 32;
pub const DEG_MAX: usize = 4;
pub const MAX_BLOCKS: usize = 1024;
/// Words per monomial: `c0, c1, c2`, degree, 4 x u16 table indices.
pub const MONO_WORDS: usize = 5;

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
}

static SCRUBBED_BYTES: AtomicU64 = AtomicU64::new(0);
static SCRUB_FAILED: AtomicU64 = AtomicU64::new(0);
static SCRUB_MEMSETS: AtomicU64 = AtomicU64::new(0);
static SCRUB_SYNCS: AtomicU64 = AtomicU64::new(0);

/// Bytes zeroed and released, and failed scrubs, since process start.
pub fn scrub_counts() -> (u64, u64) {
    (SCRUBBED_BYTES.load(Ordering::Relaxed), SCRUB_FAILED.load(Ordering::Relaxed))
}

/// (scrub memsets queued, scrub stream syncs) since process start.
pub fn scrub_calls() -> (u64, u64) {
    (SCRUB_MEMSETS.load(Ordering::Relaxed), SCRUB_SYNCS.load(Ordering::Relaxed))
}

/// A block whose scrub failed: held, never freed or pooled (R-SC3).
struct Held {
    _raw: RawBlock,
    at: usize,
    bytes: u64,
}

static HELD: Mutex<Vec<Held>> = Mutex::new(Vec::new());

fn held() -> std::sync::MutexGuard<'static, Vec<Held>> {
    HELD.lock().unwrap_or_else(|p| p.into_inner())
}

/// (blocks, bytes) held after a failed scrub since process start.
pub fn held_counts() -> (u64, u64) {
    let h = held();
    (h.len() as u64, h.iter().map(|x| x.bytes).sum())
}

/// (device address, bytes) of each held block, in hold order.
pub fn held_blocks() -> Vec<(usize, u64)> {
    held().iter().map(|x| (x.at, x.bytes)).collect()
}

/// Our code for a proof refused after a failed scrub.
pub const RC_SCRUB_FAILED: i32 = -40;

/// Default bytes of freed blocks that wait for 1 sync before a flush.
pub const SCRUB_CAP_DEFAULT: u64 = 1 << 30;
/// Freed blocks that wait for 1 sync, at most.
pub const SCRUB_MAX_BLOCKS: usize = 4096;

static POOL_HITS: AtomicU64 = AtomicU64::new(0);

/// Allocations of this process served from an engine pool.
pub fn pool_hits() -> u64 {
    POOL_HITS.load(Ordering::Relaxed)
}

/// Verified-zero blocks by length in words. A block enters only after the
/// sync that shows its scrub done, and serves only this engine's Secret
/// allocations (R-SC3 pool ruling).
#[derive(Default)]
struct Pool {
    by_len: HashMap<usize, Vec<DevBuf<u64>>>,
    bytes: u64,
}

/// Queues the zeroing of `bytes` at `p` on `s`; no wait.
fn scrub_queue(p: *mut u64, bytes: u64, s: Stream) -> Result<(), i32> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    #[cfg(test)]
    match scrub_test::mode() {
        scrub_test::Mode::Skip => return Ok(()),
        scrub_test::Mode::Fail => return Err(scrub_test::FORCED_RC),
        scrub_test::Mode::Normal | scrub_test::Mode::FailSync => {}
    }
    // SAFETY: the block holds `bytes` bytes and stays allocated until a sync.
    let rc = unsafe { ffi::zkml_1to1_ak3_scrub_async(p as *mut c_void, bytes, s.raw()) };
    if rc != 0 {
        // SAFETY: no arguments.
        unsafe { ffi::zkml_1to1_ak3_clear_error() };
        return Err(rc);
    }
    SCRUB_MEMSETS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Waits for `s`; 0 means every scrub queued on `s` before is done.
fn scrub_wait(s: Stream, bytes: u64, blocks: usize) -> i32 {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    // SAFETY: a stream handle; no pointers.
    let rc = unsafe { ffi::zkml_1to1_ak3_scrub_sync(s.raw(), bytes, blocks.min(u32::MAX as usize) as u32) };
    SCRUB_SYNCS.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    if scrub_test::mode() == scrub_test::Mode::FailSync {
        return scrub_test::FORCED_RC;
    }
    if rc != 0 {
        // SAFETY: no arguments.
        unsafe { ffi::zkml_1to1_ak3_clear_error() };
    }
    rc
}

/// A freed block whose zeroing is queued on the stream, not yet awaited.
struct Retired {
    b: DevBuf<u64>,
    bytes: u64,
    /// Successful syncs of the engine when its zeroing was queued.
    #[cfg_attr(not(test), allow(dead_code))]
    epoch: u64,
}

#[derive(Default)]
struct Queue {
    list: Vec<Retired>,
    bytes: u64,
    epoch: u64,
}

/// Shared by an engine and its blocks: failed scrubs, and the freed blocks
/// that stay allocated until 1 stream sync shows their zeroing done.
struct Pend {
    s: Stream,
    fail: AtomicU64,
    cap: AtomicU64,
    q: Mutex<Queue>,
    pool_cap: AtomicU64,
    pool: Mutex<Pool>,
}

impl Pend {
    fn pool(&self) -> std::sync::MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// A zero block of `words` from the pool, labeled Secret again.
    fn take(&self, words: usize) -> Option<DevBuf<u64>> {
        let mut pl = self.pool();
        let mut b = pl.by_len.get_mut(&words)?.pop()?;
        pl.bytes -= 8 * words as u64;
        drop(pl);
        crate::gpu1to1::ak3_mem::secret_idle_sub(8 * words as u64);
        #[cfg(test)]
        scrub_test::probe_reuse(&b, self.s);
        b.set_class(Class::Secret);
        POOL_HITS.fetch_add(1, Ordering::Relaxed);
        Some(b)
    }

    /// Frees every pooled block (each was verified zero when it entered).
    fn drain_pool(&self) {
        let list: Vec<DevBuf<u64>> = {
            let mut pl = self.pool();
            crate::gpu1to1::ak3_mem::secret_idle_sub(pl.bytes);
            pl.bytes = 0;
            std::mem::take(&mut pl.by_len).into_values().flatten().collect()
        };
        #[cfg(test)]
        let scrubbed = scrub_test::mode() != scrub_test::Mode::Skip;
        #[cfg(not(test))]
        let scrubbed = true;
        for b in list {
            #[cfg(test)]
            scrub_test::probe_drain(&b, self.s);
            b.drop_synced(scrubbed);
        }
    }

    /// Keeps a verified-zero block if the pool has room, else frees it.
    fn give(&self, mut b: DevBuf<u64>) {
        let bytes = 8 * b.len() as u64;
        // Labeled Work while idle: a drop frees it with no second scrub.
        b.set_class(Class::Work);
        let mut pl = self.pool();
        if pl.bytes + bytes <= self.pool_cap.load(Ordering::Relaxed) && crate::gpu1to1::ak3_mem::secret_idle_add(bytes) {
            pl.bytes += bytes;
            pl.by_len.entry(b.len()).or_default().push(b);
        } else {
            drop(pl);
            #[cfg(test)]
            let scrubbed = scrub_test::mode() != scrub_test::Mode::Skip;
            #[cfg(not(test))]
            let scrubbed = true;
            b.drop_synced(scrubbed);
        }
    }

    fn q(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn hold(&self, b: DevBuf<u64>, bytes: u64, rc: i32) {
        #[cfg(test)]
        scrub_test::probe(&b, self.s, false);
        SCRUB_FAILED.fetch_add(1, Ordering::Relaxed);
        self.fail.fetch_add(1, Ordering::Relaxed);
        let at = b.ptr() as usize;
        let mut h = held();
        h.push(Held { _raw: b.into_block().into_raw(), at, bytes });
        if h.len() <= 4 {
            eprintln!("[AK3-SCRUB] scrub before free failed: rc {rc}, {bytes} B held, never freed");
        }
    }

    /// Queues the block's zeroing and keeps the block; flushes past the cap.
    fn retire(&self, b: DevBuf<u64>) {
        let bytes = 8 * b.len() as u64;
        if let Err(rc) = scrub_queue(b.ptr() as *mut u64, bytes, self.s) {
            return self.hold(b, bytes, rc);
        }
        let full = {
            let mut q = self.q();
            let epoch = q.epoch;
            q.list.push(Retired { b, bytes, epoch });
            q.bytes += bytes;
            q.bytes > self.cap.load(Ordering::Relaxed) || q.list.len() >= SCRUB_MAX_BLOCKS
        };
        if full {
            self.flush(0);
        }
    }

    /// 1 sync, then each retired block is freed (sync ok) or held (failed).
    /// `inplace` scrubs queued by the caller count as failed if it fails.
    fn flush(&self, inplace: u64) -> bool {
        let (list, bytes) = {
            let mut q = self.q();
            let b = std::mem::take(&mut q.bytes);
            (std::mem::take(&mut q.list), b)
        };
        if list.is_empty() && inplace == 0 {
            return true;
        }
        let rc = scrub_wait(self.s, bytes, list.len());
        let epoch = {
            let mut q = self.q();
            if rc == 0 {
                q.epoch += 1;
            }
            q.epoch
        };
        if rc != 0 && inplace > 0 {
            SCRUB_FAILED.fetch_add(inplace, Ordering::Relaxed);
            self.fail.fetch_add(inplace, Ordering::Relaxed);
            eprintln!("[AK3-SCRUB] sync after {inplace} in-place scrubs failed: rc {rc}");
        }
        for r in list {
            if rc != 0 {
                self.hold(r.b, r.bytes, rc);
                continue;
            }
            let b = r.b;
            #[cfg(test)]
            scrub_test::probe(&b, self.s, epoch <= r.epoch);
            #[cfg(not(test))]
            let _ = epoch;
            SCRUBBED_BYTES.fetch_add(r.bytes, Ordering::Relaxed);
            // Zero awaited: kept for this engine's Secret allocations or freed
            // with no second scrub.
            self.give(b);
        }
        rc == 0
    }
}

impl Drop for Pend {
    fn drop(&mut self) {
        self.flush(0);
        self.drain_pool();
    }
}

/// Engine scratch (secret-derived words) in `Class::Secret` blocks: never
/// pooled. At drop the zeroing is queued on the engine stream and the block
/// stays allocated until 1 sync shows it done; then K2 frees it. A failed
/// scrub counts against the engine (its proof is refused) and the block is
/// held, never freed (R-SC3). Derefs to the buffer.
#[cfg(feature = "field_k3")]
fn alloc_unwritten(words: usize, s: Stream) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::uninit_on(words, Class::Secret, s)
}

#[cfg(not(feature = "field_k3"))]
fn alloc_unwritten(words: usize, s: Stream) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::zeroed_on(words, Class::Secret, s)
}

pub struct ScrubBuf {
    b: ManuallyDrop<DevBuf<u64>>,
    p: Arc<Pend>,
}

impl std::ops::Deref for ScrubBuf {
    type Target = DevBuf<u64>;
    fn deref(&self) -> &DevBuf<u64> {
        &self.b
    }
}

impl std::ops::DerefMut for ScrubBuf {
    fn deref_mut(&mut self) -> &mut DevBuf<u64> {
        &mut self.b
    }
}

impl Drop for ScrubBuf {
    fn drop(&mut self) {
        // SAFETY: taken once, here; `self.b` is not used after.
        let b = unsafe { ManuallyDrop::take(&mut self.b) };
        self.p.retire(b);
    }
}

/// Test hooks: a probe of every engine block at its release or hold, and
/// the scrub modes (skip: control; fail: queue fails; fail_sync: sync fails).
#[cfg(test)]
pub(crate) mod scrub_test {
    use super::{DevBuf, Stream};
    use std::cell::Cell;
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Mode {
        Normal,
        Skip,
        Fail,
        FailSync,
    }
    /// The rc a forced failure reports (cudaErrorIllegalAddress).
    pub(crate) const FORCED_RC: i32 = 700;
    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static MODE: Cell<Mode> = const { Cell::new(Mode::Normal) };
        static SEEN: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
        static EARLY: Cell<u64> = const { Cell::new(0) };
        static REUSE: Cell<(u64, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
        static CAP: Cell<Option<u64>> = const { Cell::new(None) };
        static SIZES: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        static CY_FAULT: Cell<bool> = const { Cell::new(false) };
    }
    /// (words, 1 if any nonzero word) of every probed block, in release order.
    pub(crate) fn sizes() -> Vec<(u64, u64)> {
        SIZES.with(|x| x.borrow().clone())
    }
    /// Makes `commit_ys` return an error after its first block (test fault).
    pub(crate) fn set_commit_fault(on: bool) {
        CY_FAULT.with(|c| c.set(on));
    }
    pub(crate) fn commit_fault() -> bool {
        CY_FAULT.with(|c| c.get())
    }
    /// A scrub cap for the next engines of this thread (None: the default).
    pub(crate) fn set_cap(c: Option<u64>) {
        CAP.with(|x| x.set(c));
    }
    pub(crate) fn cap() -> Option<u64> {
        CAP.with(|x| x.get())
    }
    /// Probes the frees on this thread; `skip` turns the scrub off (control).
    pub(crate) fn start(skip: bool) {
        start_mode(if skip { Mode::Skip } else { Mode::Normal });
    }
    pub(crate) fn start_mode(m: Mode) {
        ON.with(|c| c.set(true));
        MODE.with(|c| c.set(m));
        SEEN.with(|c| c.set((0, 0, 0)));
        EARLY.with(|c| c.set(0));
        REUSE.with(|c| c.set((0, 0, 0, 0)));
        SIZES.with(|x| x.borrow_mut().clear());
    }
    /// (blocks freed, bytes freed, blocks with a nonzero word at the free).
    pub(crate) fn stop() -> (u64, u64, u64) {
        ON.with(|c| c.set(false));
        MODE.with(|c| c.set(Mode::Normal));
        SEEN.with(|c| c.get())
    }
    /// Blocks released with no successful sync after their zeroing was queued.
    pub(crate) fn early_releases() -> u64 {
        EARLY.with(|c| c.get())
    }
    /// (pool hits, hits with a nonzero word, drained blocks, drained nonzero).
    pub(crate) fn reuse_counts() -> (u64, u64, u64, u64) {
        REUSE.with(|c| c.get())
    }
    fn nonzero(b: &DevBuf<u64>, s: Stream) -> u64 {
        let v = b.download_on(s).unwrap_or_else(|_| vec![1]);
        v.iter().any(|&w| w != 0) as u64
    }
    /// A pooled block at its reuse: it must read back as zero.
    pub(crate) fn probe_reuse(b: &DevBuf<u64>, s: Stream) {
        if ON.with(|c| c.get()) {
            let z = nonzero(b, s);
            REUSE.with(|c| {
                let (h, nz, d, dz) = c.get();
                c.set((h + 1, nz + z, d, dz));
            });
        }
    }
    /// A pooled block at the pool's free.
    pub(crate) fn probe_drain(b: &DevBuf<u64>, s: Stream) {
        if ON.with(|c| c.get()) {
            let z = nonzero(b, s);
            REUSE.with(|c| {
                let (h, nz, d, dz) = c.get();
                c.set((h, nz, d + 1, dz + z));
            });
        }
    }
    pub(crate) fn mode() -> Mode {
        MODE.with(|c| c.get())
    }
    pub(crate) fn probe(b: &DevBuf<u64>, s: Stream, early: bool) {
        if !ON.with(|c| c.get()) {
            return;
        }
        EARLY.with(|c| c.set(c.get() + early as u64));
        let v = b.download_on(s).unwrap_or_else(|_| vec![1]);
        let nz = v.iter().any(|&w| w != 0) as u64;
        SEEN.with(|c| {
            let (k, by, z) = c.get();
            c.set((k + 1, by + 8 * v.len() as u64, z + nz));
        });
        SIZES.with(|x| x.borrow_mut().push((v.len() as u64, nz)));
    }
    /// Zeroes and frees the held blocks, so later tests get the memory back.
    pub(crate) fn release_held() -> usize {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let list = std::mem::take(&mut *super::held());
        let n = list.len();
        for h in list {
            // SAFETY: a live held block of `bytes` bytes; the entry syncs.
            let _ = unsafe {
                super::ffi::zkml_1to1_ak3_scrub(h.at as *mut std::ffi::c_void, h.bytes, Stream::compute().raw())
            };
            super::release(h._raw);
        }
        n
    }
}

/// Kernel ids of the launch log (`cuda/1to1/s2ak3_e3.cu`); 100+ are memsets.
pub const LOG_NAMES: &[(u32, &str)] = &[
    (1, "k_eq"),
    (2, "k_lift"),
    (3, "k_affine"),
    (4, "k_lincomb"),
    (5, "k_sc_round"),
    (6, "k_final"),
    (7, "k_dot"),
    (8, "k_fold"),
    (9, "k_ft_up"),
    (10, "k_ft_split"),
    (11, "k_push"),
    (12, "k_push_fin"),
    (13, "k_push_fold"),
    (14, "k_push_b"),
    (15, "k_final_tx"),
    (16, "k_tail_loop"),
    (17, "k_fold_sc_round"),
    (50, "k_exp_split_init"),
    (51, "k_exp_split_dot"),
    (52, "k_exp_mle3_dot"),
    (53, "k_exp_reduce_out"),
    (54, "k_exp_init_pub"),
    (55, "k_exp_r0_unpacked"),
    (56, "k_exp_r0_packed"),
    (57, "k_exp_col_row_fold_eval"),
    (58, "k_exp_col_row_fold_eval_j1"),
    (59, "k_exp_col_row_fold_eval_j1_packed"),
    (60, "k_exp_col_small_fold_eval"),
    (61, "k_exp_col_small_fold_eval_j1"),
    (62, "k_exp_col_small_fold_eval_j1_packed"),
    (63, "k_exp_col_pub_step"),
    (64, "k_exp_row_fold_eval"),
    (65, "k_exp_finals_smax"),
    (100, "memset push acc"),
    (101, "memset scrub"),
    (102, "scrub sync"),
];

/// Starts (and clears) the engine's launch log (T-SC1).
pub fn launch_log_start() {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    // SAFETY: no pointers.
    unsafe { ffi::zkml_1to1_ak3_log(1) };
}

/// Stops the log; returns `(id, grid or bytes low, block or bytes high,
/// dynamic smem)` per launch or memset, in issue order.
pub fn launch_log_take() -> Vec<[u32; 4]> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    let mut n = 0u64;
    // SAFETY: a null `out` only counts; then `out` holds `n` words.
    unsafe {
        ffi::zkml_1to1_ak3_log(0);
        ffi::zkml_1to1_ak3_log_read(std::ptr::null_mut(), 0, &mut n);
        let mut w = vec![0u32; n as usize];
        ffi::zkml_1to1_ak3_log_read(w.as_mut_ptr(), n, &mut n);
        w.truncate(n as usize);
        w.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    }
}

/// A table of `n` E values on the device (`3 n` words).
pub struct Tab {
    pub buf: ScrubBuf,
    pub n: usize,
}

impl Tab {
    pub fn ptr(&self) -> *const u64 {
        self.buf.ptr()
    }
}

/// Bytes of the pinned host stage of an engine (1 owner, 1 lock).
/// Page-locked host stage for big transfers (`upload_staged` / `download_chunks`).
const STAGE_BYTES: usize = 32 << 20;
/// Copies below this many bytes keep the non-staged path.
const STAGE_MIN_BYTES: usize = 256 << 10;

/// Process-lifetime pool of zeroed, MADV_DONTFORK|MADV_DONTDUMP pinned host rings.
static STAGE_PIN_POOL: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
static SMALL_PIN_POOL: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
static H2D_PIN_POOL: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
static PIN_POOL_EXIT: Once = Once::new();

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn drain_ak3_pin_pools() {
    for (pool, bytes) in [
        (&STAGE_PIN_POOL, STAGE_BYTES),
        (&SMALL_PIN_POOL, SMALL_PIN_BYTES),
        (&H2D_PIN_POOL, H2D_PIN_BYTES),
    ] {
        if let Some(m) = pool.get() {
            let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
            for addr in g.drain(..) {
                // SAFETY: `addr` came from `zkml_1to1_k2_host_alloc(bytes)` and was zeroed.
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(addr as *mut c_void, bytes) };
            }
        }
    }
}

fn hook_pin_pool_exit() {
    PIN_POOL_EXIT.call_once(|| {
        // SAFETY: registering process-exit pool cleanup callback.
        let _ = unsafe { atexit(drain_ak3_pin_pools) };
    });
}

fn pin_pool_pop(pool: &OnceLock<Mutex<Vec<usize>>>) -> Option<*mut c_void> {
    let m = pool.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
    g.pop().map(|a| a as *mut c_void)
}

fn pin_pool_push(pool: &OnceLock<Mutex<Vec<usize>>>, p: *mut c_void, bytes: usize, cap: usize) {
    hook_pin_pool_exit();
    let m = pool.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < cap {
        g.push(p as usize);
        return;
    }
    drop(g);
    // SAFETY: `p` came from `zkml_1to1_k2_host_alloc(bytes)` and was zeroed.
    let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(p, bytes) };
}

/// Page-locked host ring for big transfers; synced and zeroed on wrap/release.
struct PinStage {
    p: *mut u8,
    off: usize,
    s: Stream,
}

// SAFETY: a host address owned by this struct, used under the engine's lock.
unsafe impl Send for PinStage {}

fn wipe_host_u64(ptr: *mut u64, words: usize) {
    if words == 0 {
        return;
    }
    // SAFETY: `words` u64s inside the owned pinned staging buffer.
    let s = unsafe { std::slice::from_raw_parts_mut(ptr, words) };
    crate::gpu_pipeline::scrub_plain(s);
}

impl PinStage {
    fn ensure(&mut self) -> DevResult<Option<*mut u8>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if self.p.is_null() {
            if let Some(p) = pin_pool_pop(&STAGE_PIN_POOL) {
                self.p = p as *mut u8;
                self.off = 0;
                return Ok(Some(self.p));
            }
            let mut p: *mut c_void = std::ptr::null_mut();
            // SAFETY: a valid out pointer.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_alloc(&mut p, STAGE_BYTES) };
            if rc != 0 || p.is_null() {
                return Err(DevErr::Cuda { rc, at: "ak3::stage alloc" });
            }
            // SAFETY: advise MADV_DONTFORK|MADV_DONTDUMP; fall back pageable on refusal.
            if unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_advise(p, STAGE_BYTES) } != 0 {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(p, STAGE_BYTES) };
                return Ok(None);
            }
            self.p = p as *mut u8;
            self.off = 0;
        }
        Ok(Some(self.p))
    }

    /// Wait for queued H2D copies from the ring, wipe used prefix, reset `off`.
    fn flush(&mut self) -> DevResult<()> {
        if !self.p.is_null() && self.off > 0 {
            // SAFETY: stream is valid; wait before wiping/overwriting ring.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
            rc_ok(rc, "ak3::stage flush sync")?;
            wipe_host_u64(self.p as *mut u64, self.off / 8);
            self.off = 0;
        }
        Ok(())
    }

    fn release(&mut self) {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if !self.p.is_null() {
            if self.off > 0 {
                // SAFETY: wait for in-flight async copies before wiping/pooling.
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
                wipe_host_u64(self.p as *mut u64, self.off / 8);
            }
            let p = self.p as *mut c_void;
            self.p = std::ptr::null_mut();
            self.off = 0;
            pin_pool_push(&STAGE_PIN_POOL, p, STAGE_BYTES, 2);
        }
    }
}

impl Drop for PinStage {
    fn drop(&mut self) {
        self.release();
    }
}

/// Page-locked host buffer for tiny round/dot D2H copies; zeroed on release.
const SMALL_PIN_WORDS: usize = 512;
const SMALL_PIN_BYTES: usize = SMALL_PIN_WORDS * 8;
/// Max columns batched into one `Eng::out` D2H sync (3 * 64 = 192 <= SMALL_PIN_WORDS).
const DOT_BATCH_MAX: usize = 64;

struct SmallPin {
    p: *mut u64,
}

// SAFETY: a host address owned by this struct, used under the engine's lock.
unsafe impl Send for SmallPin {}

impl SmallPin {
    fn ensure(&mut self) -> Option<&mut [u64]> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if self.p.is_null() {
            if let Some(p) = pin_pool_pop(&SMALL_PIN_POOL) {
                self.p = p as *mut u64;
            } else {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: a valid out pointer for `SMALL_PIN_BYTES`.
                let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_alloc(&mut p, SMALL_PIN_BYTES) };
                if rc != 0 || p.is_null() {
                    return None;
                }
                // SAFETY: advise MADV_DONTFORK|MADV_DONTDUMP; fall back pageable on refusal.
                if unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_advise(p, SMALL_PIN_BYTES) } != 0 {
                    let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(p, SMALL_PIN_BYTES) };
                    return None;
                }
                self.p = p as *mut u64;
            }
        }
        // SAFETY: `self.p` is 8-byte aligned and holds `SMALL_PIN_WORDS` u64s.
        Some(unsafe { std::slice::from_raw_parts_mut(self.p, SMALL_PIN_WORDS) })
    }

    fn release(&mut self) {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if !self.p.is_null() {
            wipe_host_u64(self.p, SMALL_PIN_WORDS);
            let p = self.p as *mut c_void;
            self.p = std::ptr::null_mut();
            pin_pool_push(&SMALL_PIN_POOL, p, SMALL_PIN_BYTES, 4);
        }
    }
}

impl Drop for SmallPin {
    fn drop(&mut self) {
        self.release();
    }
}

/// Page-locked host ring for small async H2D uploads; synced and zeroed on wrap/drop.
const H2D_PIN_WORDS: usize = 8192;
const H2D_PIN_BYTES: usize = H2D_PIN_WORDS * 8;

struct H2dPin {
    p: *mut u64,
    off: usize,
    s: Stream,
}

// SAFETY: a host address owned by this struct, used under the engine's lock.
unsafe impl Send for H2dPin {}

impl H2dPin {
    fn stage_copy(&mut self, dst: *mut u64, w: &[u64]) -> Option<DevResult<()>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if w.len() > H2D_PIN_WORDS {
            return None;
        }
        if self.p.is_null() {
            if let Some(p) = pin_pool_pop(&H2D_PIN_POOL) {
                self.p = p as *mut u64;
                self.off = 0;
            } else {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: valid out pointer for `H2D_PIN_BYTES`.
                let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_alloc(&mut p, H2D_PIN_BYTES) };
                if rc != 0 || p.is_null() {
                    return None;
                }
                // SAFETY: advise MADV_DONTFORK|MADV_DONTDUMP; fall back pageable on refusal.
                if unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_advise(p, H2D_PIN_BYTES) } != 0 {
                    let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(p, H2D_PIN_BYTES) };
                    return None;
                }
                self.p = p as *mut u64;
                self.off = 0;
            }
        }
        if self.off + w.len() > H2D_PIN_WORDS {
            // SAFETY: wait for prior async copies from this ring before reuse.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
            if rc != 0 {
                return Some(Err(DevErr::Cuda { rc, at: "ak3::h2d_pin sync" }));
            }
            wipe_host_u64(self.p, self.off);
            self.off = 0;
        }
        // SAFETY: `self.off + w.len() <= H2D_PIN_WORDS`; disjoint slot.
        let slot = unsafe { std::slice::from_raw_parts_mut(self.p.add(self.off), w.len()) };
        slot.copy_from_slice(w);
        // SAFETY: `dst` holds `w.len()` words; `slot` stays untouched until sync.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(
                dst as *mut c_void,
                slot.as_ptr() as *const c_void,
                8 * w.len(),
                1,
                self.s.raw(),
            )
        };
        if rc != 0 {
            wipe_host_u64(slot.as_mut_ptr(), slot.len());
            return Some(Err(DevErr::Cuda { rc, at: "ak3::h2d_pin copy" }));
        }
        self.off += w.len();
        Some(Ok(()))
    }

    fn release(&mut self) {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if !self.p.is_null() {
            if self.off > 0 {
                // SAFETY: ensure in-flight async copies finish before wipe and pooling.
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
                wipe_host_u64(self.p, self.off);
            }
            let p = self.p as *mut c_void;
            self.p = std::ptr::null_mut();
            self.off = 0;
            pin_pool_push(&H2D_PIN_POOL, p, H2D_PIN_BYTES, 4);
        }
    }
}

impl Drop for H2dPin {
    fn drop(&mut self) {
        self.release();
    }
}

/// Compute stream, batch error word, scrub state and reduce scratch. The
/// error word holds only the refusal bits (R-SC1 (c)), so it is `Work`.
pub struct Eng {
    s: Stream,
    err: DevBuf<u32>,
    p: Arc<Pend>,
    partials: ScrubBuf,
    out: ScrubBuf,
    stage: Mutex<PinStage>,
    small_pin: Mutex<SmallPin>,
    h2d_pin: Mutex<H2dPin>,
}

fn flat(v: &[E3]) -> Vec<u64> {
    v.iter().flat_map(|e| e.iter().copied()).collect()
}

fn unflat(w: &[u64]) -> Vec<E3> {
    w.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

impl Eng {
    /// Refuses stream 0 (R-1).
    pub fn new() -> DevResult<Eng> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let s = Stream::compute();
        if s.is_main() {
            return Err(DevErr::Shape("ak3: no non-blocking compute stream"));
        }
        let cfg = crate::gpu1to1::ak3_mem::pool_cfg()
            .map_err(|m| DevErr::Shape(Box::leak(format!("ak3_mem: {m}").into_boxed_str())))?;
        // SAFETY: no arguments.
        unsafe { ffi::zkml_1to1_ak3_clear_error() };
        let p = Arc::new(Pend {
            s,
            fail: AtomicU64::new(0),
            cap: AtomicU64::new(SCRUB_CAP_DEFAULT),
            q: Mutex::new(Queue::default()),
            pool_cap: AtomicU64::new(cfg.secret),
            pool: Mutex::new(Pool::default()),
        });
        let sb = |w: usize| -> DevResult<ScrubBuf> {
            Ok(ScrubBuf { b: ManuallyDrop::new(DevBuf::<u64>::zeroed_on(w, Class::Secret, s)?), p: p.clone() })
        };
        #[cfg(test)]
        if let Some(c) = scrub_test::cap() {
            p.cap.store(c, Ordering::Relaxed);
        }
        Ok(Eng {
            s,
            err: DevBuf::<u32>::zeroed_on(1, Class::Work, s)?,
            partials: sb(3 * MAX_BLOCKS * (DEG_MAX + 1))?,
            out: sb(3 * (DEG_MAX + 1).max(DOT_BATCH_MAX))?,
            stage: Mutex::new(PinStage { p: std::ptr::null_mut(), off: 0, s }),
            small_pin: Mutex::new(SmallPin { p: std::ptr::null_mut() }),
            h2d_pin: Mutex::new(H2dPin { p: std::ptr::null_mut(), off: 0, s }),
            p,
        })
    }

    /// Downloads `dst.len()` u64s from `self.out` via pinned staging if ready.
    #[track_caller]
    fn download_out(&self, dst: &mut [u64]) -> DevResult<()> {
        let n = dst.len();
        if n <= SMALL_PIN_WORDS {
            let mut pin = self.small_pin.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = pin.ensure() {
                let r = self.out.download_range_into_on(0, &mut buf[..n], self.s);
                if r.is_ok() {
                    dst.copy_from_slice(&buf[..n]);
                }
                buf[..n].fill(0);
                return r;
            }
        }
        self.out.download_range_into_on(0, dst, self.s)
    }

    pub fn stream(&self) -> Stream {
        self.s
    }

    /// Proof end (R-SC3): queues the zeroing of the reduce scratch, flushes
    /// (1 sync for it and every freed block), then refuses if any block of
    /// this engine failed its scrub. Drop the engine's other buffers first;
    /// a dropped engine scrubs the scratch anyway.
    pub fn scrub_scratch(&mut self) -> DevResult<()> {
        let mut queued = 0;
        for b in [&mut self.partials, &mut self.out] {
            let bytes = 8 * b.len() as u64;
            match scrub_queue(b.ptr_mut(), bytes, self.s) {
                Ok(()) => queued += 1,
                Err(rc) => {
                    SCRUB_FAILED.fetch_add(1, Ordering::Relaxed);
                    self.p.fail.fetch_add(1, Ordering::Relaxed);
                    eprintln!("[AK3-SCRUB] scrub of the reduce scratch failed: rc {rc}");
                }
            }
        }
        self.p.flush(queued);
        tx::report();
        let pf = crate::gpu1to1::ak3_mem::POISON_FILLS.load(Ordering::Relaxed);
        if pf > 0 {
            eprintln!("[AK3-POISON] fills {pf}");
        }
        eprintln!("[AK3-POOL] proof end: {} pool hits so far, cap {} B", pool_hits(), self.p.pool_cap.load(Ordering::Relaxed));
        self.p.drain_pool();
        self.stage.lock().unwrap_or_else(|e| e.into_inner()).release();
        self.small_pin.lock().unwrap_or_else(|e| e.into_inner()).release();
        self.h2d_pin.lock().unwrap_or_else(|e| e.into_inner()).release();
        self.check_scrubs()
    }

    /// 1 stream sync; then the freed blocks whose zeroing it shows done are
    /// freed, the others held. Layer end; `err_word` and the proof end call it.
    pub fn flush_scrubs(&self) {
        self.p.flush(0);
        // `p.flush(0)` synced `self.s` when non-empty; also flush any H2D ring prefix.
        let _ = self.stage.lock().unwrap_or_else(|e| e.into_inner()).flush();
    }

    /// Flush past this many bytes of freed blocks (public sizes only).
    pub fn set_scrub_cap(&self, bytes: u64) {
        self.p.cap.store(bytes, Ordering::Relaxed);
    }

    /// Bytes of verified-zero blocks kept for reuse, at most (0: no pool).
    pub fn set_pool_cap(&self, bytes: u64) {
        self.p.pool_cap.store(bytes, Ordering::Relaxed);
        if bytes == 0 {
            self.p.drain_pool();
        }
    }

    /// (blocks, bytes) in the pool now.
    pub fn pool_held(&self) -> (usize, u64) {
        let pl = self.p.pool();
        (pl.by_len.values().map(Vec::len).sum(), pl.bytes)
    }

    /// (blocks, bytes) freed by this engine that wait for a sync.
    pub fn scrub_pending(&self) -> (usize, u64) {
        let q = self.p.q();
        (q.list.len(), q.bytes)
    }

    /// Failed scrubs of this engine's blocks; any one refuses its proof.
    pub fn scrub_failures(&self) -> u64 {
        self.p.fail.load(Ordering::Relaxed)
    }

    /// The named refusal after a failed scrub (R-SC3, fail closed); flushes
    /// first, so every block freed so far is counted.
    pub fn check_scrubs(&self) -> DevResult<()> {
        self.p.flush(0);
        let n = self.scrub_failures();
        if n > 0 {
            eprintln!("[AK3-SCRUB] proof refused: {n} failed scrubs; held blocks {:?}", held_counts());
            return Err(DevErr::Cuda { rc: RC_SCRUB_FAILED, at: "ak3::scrub_failed" });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_pin_stage_wipe_and_ctl(&self) -> DevResult<(usize, usize, usize)> {
        let vals: Vec<crate::gpu1to1::core::B> = (1..=64u64).map(crate::gpu1to1::core::B::from).collect();
        let _sb = self.upload_canon_ring(&vals)?;
        let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        st.flush()?;
        let p = st.p as *const u64;
        if p.is_null() {
            return Err(DevErr::Shape("ak3::pin_stage inactive"));
        }
        let count_nz = |ptr: *const u64, n: usize| -> usize {
            // SAFETY: `n <= STAGE_BYTES / 8` inside active pinned stage.
            unsafe { std::slice::from_raw_parts(ptr, n) }.iter().filter(|&&x| x != 0).count()
        };
        let after_flush = count_nz(p, vals.len());
        // Control: unwiped write into the same ring slot is caught by count_nz.
        for i in 0..vals.len() {
            // SAFETY: inside `STAGE_BYTES`.
            unsafe { std::ptr::write_volatile((p as *mut u64).add(i), 0xA5A5_0000 + i as u64) };
        }
        let ctl_nz = count_nz(p, vals.len());
        wipe_host_u64(p as *mut u64, vals.len());
        let after_ctl_wipe = count_nz(p, vals.len());
        Ok((after_flush, ctl_nz, after_ctl_wipe))
    }

    fn st(&self) -> *mut c_void {
        self.s.raw()
    }

    fn err_ptr(&self) -> *mut u32 {
        self.err.ptr() as *mut u32
    }

    /// Clears the batch error word.
    pub fn begin_batch(&mut self) -> DevResult<()> {
        self.err.write_on(&[0u32], self.s)
    }

    /// The batch error word (1 host read at the batch boundary); flushes
    /// first. `E_SCRUB` stays set after any failed scrub of this engine.
    pub fn err_word(&self) -> DevResult<u32> {
        self.p.flush(0);
        let w = self.err.download_on(self.s)?.first().copied().unwrap_or(E_NONCANON);
        Ok(if self.scrub_failures() > 0 { w | E_SCRUB } else { w })
    }

    /// A block of `words`: a verified-zero pooled one (then `fill` writes it)
    /// or a fresh one from `fresh`. If a fresh allocation fails, the freed
    /// blocks waiting are flushed, the pool is freed and it tries once more.
    fn wrap(
        &self,
        words: usize,
        fill: impl Fn(&DevBuf<u64>) -> DevResult<()>,
        fresh: impl Fn() -> DevResult<DevBuf<u64>>,
    ) -> DevResult<ScrubBuf> {
        if let Some(b) = self.p.take(words) {
            let sb = ScrubBuf { b: ManuallyDrop::new(b), p: self.p.clone() };
            fill(&sb)?;
            return Ok(sb);
        }
        let b = match fresh() {
            Err(_) if self.scrub_pending().0 > 0 || self.pool_held().0 > 0 => {
                self.p.flush(0);
                self.p.drain_pool();
                fresh()?
            }
            r => r?,
        };
        Ok(ScrubBuf { b: ManuallyDrop::new(b), p: self.p.clone() })
    }

    pub fn zeroed(&self, words: usize) -> DevResult<ScrubBuf> {
        let w = words.max(1);
        self.wrap(w, |_| Ok(()), || DevBuf::<u64>::zeroed_on(w, Class::Secret, self.s))
    }

    /// A new engine buffer holding the `n` words at device pointer `src`
    /// (device to device on the engine stream; the caller has synced the
    /// stream that wrote `src`).
    pub fn copy_dev(&self, src: *const u64, n: usize) -> DevResult<ScrubBuf> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if n == 0 {
            return self.zeroed(1);
        }
        // The copy below writes all `n` words, so the block needs no zero fill.
        let mut d = self.wrap(n, |_| Ok(()), || alloc_unwritten(n, self.s))?;
        // SAFETY: `src` holds `n` words (caller) and `d` holds `n`.
        rc_ok(unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(d.ptr_mut(), src, n, self.st()) }, "ak3::copy_dev")?;
        Ok(d)
    }

    /// A block no kernel has filled: the caller writes every word it reads.
    /// A pooled block is zero; a fresh one is not (`ZKML_AK3_POISON` fills both).
    pub fn uninit(&self, words: usize) -> DevResult<ScrubBuf> {
        let w = words.max(1);
        self.wrap(w, |b| self.poison(b), || uninit_dev(w, self.s))
    }

    /// `tab` with no fill: see [`Eng::uninit`].
    pub fn tab_uninit(&self, n: usize) -> DevResult<Tab> {
        Ok(Tab { buf: self.uninit(3 * n)?, n })
    }

    /// Test poison of a pooled block (`ZKML_AK3_POISON`); no-op otherwise.
    fn poison(&self, b: &DevBuf<u64>) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let Some(v) = crate::gpu1to1::ak3_mem::poison_byte() else {
            return Ok(());
        };
        crate::gpu1to1::ak3_mem::POISON_FILLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the block holds `len` words.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(b.ptr() as *mut c_void, v as i32, 8 * b.len(), self.s.raw()) };
        rc_ok(rc, "ak3::poison")
    }

    fn write_small(&self, b: &DevBuf<u64>, w: &[u64]) -> DevResult<()> {
        if w.len() <= H2D_PIN_WORDS {
            let mut pin = self.h2d_pin.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(r) = pin.stage_copy(b.ptr() as *mut u64, w) {
                return r;
            }
        }
        b.write_on(w, self.s)
    }

    pub fn upload(&self, w: &[u64]) -> DevResult<ScrubBuf> {
        if w.is_empty() {
            return self.zeroed(1);
        }
        if w.len() <= H2D_PIN_WORDS {
            return self.wrap(
                w.len(),
                |b| self.write_small(b, w),
                || {
                    let b = uninit_dev(w.len(), self.s)?;
                    self.write_small(&b, w)?;
                    Ok(b)
                },
            );
        }
        self.wrap(w.len(), |b| b.write_on(w, self.s), || DevBuf::<u64>::upload_on(w, Class::Secret, self.s))
    }

    pub fn tab(&self, n: usize) -> DevResult<Tab> {
        Ok(Tab { buf: self.zeroed(3 * n)?, n })
    }

    pub fn download(&self, t: &Tab) -> DevResult<Vec<E3>> {
        let w = t.buf.download_on(self.s)?;
        Ok(unflat(&w[..3 * t.n]))
    }

    /// Entries of `t` through the pinned stage, in chunks: `f(first, words)`
    /// gets the `3 k` words of entries `first .. first + k`. Small tables take
    /// the pageable path. The stage is zeroed and freed at proof end.
    pub fn download_chunks(&self, t: &Tab, mut f: impl FnMut(usize, &[u64])) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if 24 * t.n < STAGE_MIN_BYTES {
            let v = self.download(t)?;
            let w = flat(&v);
            f(0, &w);
            return Ok(());
        }
        let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        st.flush()?;
        let Some(host) = st.ensure()? else {
            return Err(DevErr::Shape("ak3::stage madvise refused"));
        };
        let per = STAGE_BYTES / 24;
        let mut off = 0;
        while off < t.n {
            let k = per.min(t.n - off);
            // SAFETY: entries `off .. off + k` are inside the table.
            let src = unsafe { t.buf.ptr().add(3 * off) } as *const c_void;
            // SAFETY: the stage holds `STAGE_BYTES` >= 24 k bytes; the copy is
            // complete (stream sync) before the slice is read.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(host as *mut c_void, src, 24 * k, 2, self.s.raw()) };
            rc_ok(rc, "ak3::stage d2h")?;
            rc_ok(unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) }, "ak3::stage d2h sync")?;
            struct ChunkWipe(*mut u64, usize);
            impl Drop for ChunkWipe {
                fn drop(&mut self) {
                    wipe_host_u64(self.0, self.1);
                }
            }
            let _wipe = ChunkWipe(host as *mut u64, 3 * k);
            // SAFETY: `3 k` words just written by the copy; 8-byte aligned.
            f(off, unsafe { std::slice::from_raw_parts(host as *const u64, 3 * k) });
            off += k;
        }
        Ok(())
    }

    /// Async-ring H2D upload of `words` u64s filled in place by `fill(off, dst)`.
    /// Syncs and wipes the pinned ring only when the 32 MiB ring wraps or drains.
    pub fn upload_ring_with(
        &self,
        words: usize,
        mut fill: impl FnMut(usize, &mut [u64]),
    ) -> DevResult<ScrubBuf> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if words == 0 {
            return self.zeroed(1);
        }
        let sb = self.wrap(words, |_| Ok(()), || uninit_dev(words, self.s))?;
        let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = st.ensure()? else {
            drop(st);
            // Advise refused: upload in scrubbed pageable SecretVec chunks.
            let chunk = (1usize << 20).min(words);
            let mut tmp = zkml_reduction::wipe::SecretVec::new(vec![0u64; chunk]);
            let mut off = 0usize;
            while off < words {
                let k = chunk.min(words - off);
                fill(off, &mut tmp[..k]);
                // SAFETY: `sb` holds `words` words; `k2_h2d_by` syncs before return.
                let at = unsafe { sb.ptr().add(off) } as *mut c_void;
                let rc = unsafe {
                    crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                        at,
                        tmp[..k].as_ptr() as *const c_void,
                        8 * k,
                        self.s.raw(),
                        0,
                    )
                };
                rc_ok(rc, "ak3::stage h2d fallback")?;
                off += k;
            }
            return Ok(sb);
        };
        let half_bytes = STAGE_BYTES / 2;
        let half = half_bytes / 8;
        let max_chunk = STAGE_BYTES / 8;
        if words > max_chunk {
            // Double-buffer across the 2 x 16 MiB halves of `PinStage`: fill slot `1-k`
            // on CPU while slot `k` DMAs on `self.s`, wiping used bytes once at end.
            if st.off > 0 {
                st.flush()?;
            }
            struct DbufWipe {
                host: *mut u8,
                half_bytes: usize,
                used: [usize; 2],
                s: Stream,
                synced: bool,
            }
            impl Drop for DbufWipe {
                fn drop(&mut self) {
                    if !self.synced {
                        // SAFETY: stream is valid; wait before wiping in-flight slots.
                        let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
                    }
                    if self.used[0] > 0 {
                        wipe_host_u64(self.host as *mut u64, self.used[0] / 8);
                    }
                    if self.used[1] > 0 {
                        // SAFETY: second half starts at `half_bytes` inside `STAGE_BYTES`.
                        let p1 = unsafe { self.host.add(self.half_bytes) } as *mut u64;
                        wipe_host_u64(p1, self.used[1] / 8);
                    }
                    if crate::gpu1to1::flags::gate_mode() {
                        let nz = |p: *const u64, w: usize| -> bool {
                            // SAFETY: `p` covers `w` words inside an idle `PinStage` half.
                            w > 0 && unsafe { std::slice::from_raw_parts(p, w) }.iter().any(|&x| x != 0)
                        };
                        // SAFETY: second half starts at `half_bytes` inside `STAGE_BYTES`.
                        let p1 = unsafe { self.host.add(self.half_bytes) } as *const u64;
                        if nz(self.host as *const u64, self.used[0] / 8) || nz(p1, self.used[1] / 8) {
                            crate::gpu1to1::k2::count_mismatched("ak3.dbuf_not_wiped");
                        }
                    }
                }
            }
            let n_chunks = words.div_ceil(half);
            let mut guard = DbufWipe { host, half_bytes, used: [0; 2], s: self.s, synced: false };
            let mut stage_one = |ci: usize, used: &mut [usize; 2]| {
                if ci >= n_chunks {
                    return;
                }
                let off = ci * half;
                let k = (words - off).min(half);
                let slot = ci & 1;
                used[slot] = used[slot].max(8 * k);
                // SAFETY: `slot * half_bytes` holds `half_bytes` aligned inside `STAGE_BYTES`.
                let slot_ptr = unsafe { host.add(slot * half_bytes) } as *mut u64;
                let dst = unsafe { std::slice::from_raw_parts_mut(slot_ptr, k) };
                fill(off, dst);
            };
            stage_one(0, &mut guard.used);
            for ci in 0..n_chunks {
                let off = ci * half;
                let k = (words - off).min(half);
                let bytes = 8 * k;
                let slot = ci & 1;
                // SAFETY: `slot_ptr` was filled above; `sb` holds `words` u64s.
                let slot_ptr = unsafe { host.add(slot * half_bytes) } as *const c_void;
                let at = unsafe { sb.ptr().add(off) } as *mut c_void;
                let rc = unsafe {
                    crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(at, slot_ptr, bytes, 1, self.s.raw())
                };
                if rc != 0 {
                    return rc_ok(rc, "ak3::stage h2d").map(|()| sb);
                }
                stage_one(ci + 1, &mut guard.used);
                // SAFETY: wait for chunk `ci` to land before reusing slot `ci & 1`.
                let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.s.raw()) };
                rc_ok(rc, "ak3::stage dbuf sync")?;
            }
            guard.synced = true;
            return Ok(sb);
        }
        let mut off = 0usize;
        while off < words {
            let rem = words - off;
            let k = if rem <= max_chunk { rem } else { half.min(rem) };
            let bytes = 8 * k;
            if st.off + bytes > STAGE_BYTES {
                st.flush()?;
            }
            // SAFETY: `[st.off .. st.off + bytes]` is 8-aligned inside `STAGE_BYTES`.
            let slot_ptr = unsafe { host.add(st.off) } as *mut u64;
            let dst = unsafe { std::slice::from_raw_parts_mut(slot_ptr, k) };
            fill(off, dst);
            // SAFETY: `sb` holds `words` words; `slot_ptr` stays untouched until `flush`.
            let at = unsafe { sb.ptr().add(off) } as *mut c_void;
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(at, slot_ptr as *const c_void, bytes, 1, self.s.raw())
            };
            if rc != 0 {
                wipe_host_u64(slot_ptr, k);
                return rc_ok(rc, "ak3::stage h2d").map(|()| sb);
            }
            st.off += bytes;
            off += k;
        }
        Ok(sb)
    }

    /// Canonicalizes `src: &[B]` directly into the pinned H2D ring in parallel.
    pub fn upload_canon_ring(&self, src: &[crate::gpu1to1::core::B]) -> DevResult<ScrubBuf> {
        use rayon::prelude::*;
        use zkml_reduction::fasr_next::field::canon;
        if src.is_empty() {
            return self.zeroed(1);
        }
        self.upload_ring_with(src.len(), |off, dst| {
            let sub = &src[off..off + dst.len()];
            if dst.len() >= (1 << 15) {
                dst.par_chunks_mut(1 << 15)
                    .zip(sub.par_chunks(1 << 15))
                    .for_each(|(o, c)| {
                        for (x, b) in o.iter_mut().zip(c) {
                            *x = canon(*b);
                        }
                    });
            } else {
                for (x, b) in dst.iter_mut().zip(sub) {
                    *x = canon(*b);
                }
            }
        })
    }

    /// Like `upload`; a big input goes through the async pinned ring.
    pub fn upload_staged(&self, w: &[u64]) -> DevResult<ScrubBuf> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if 8 * w.len() < STAGE_MIN_BYTES {
            return self.upload(w);
        }
        use rayon::prelude::*;
        self.upload_ring_with(w.len(), |off, dst| {
            let part = &w[off..off + dst.len()];
            if part.len() >= (1 << 18) {
                dst.par_chunks_mut(1 << 17)
                    .zip(part.par_chunks(1 << 17))
                    .for_each(|(d, s)| d.copy_from_slice(s));
            } else {
                dst.copy_from_slice(part);
            }
        })
    }

    pub fn upload_tab(&self, v: &[E3]) -> DevResult<Tab> {
        Ok(Tab { buf: self.upload(&flat(v))?, n: v.len() })
    }

    /// `eq(z, x)` for every `x` (bit `i` of `x` is variable `i`) into `out`.
    pub fn eq_into(&self, z: &[E3], out: *mut u64) -> DevResult<()> {
        self.eq_skip_into(z, 0, out)
    }

    /// `eq(z, x >> skip)` over `2^(z.len() + skip)` entries into `out`.
    pub fn eq_skip_into(&self, z: &[E3], skip: usize, out: *mut u64) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if z.len() > PT_MAX || z.len() + skip > PT_MAX {
            return Err(DevErr::Shape("ak3::eq: point too long"));
        }
        let w = flat(z);
        // SAFETY: `out` holds `3 * 2^(z.len() + skip)` words; `w` is a host array.
        rc_ok(
            unsafe { ffi::zkml_1to1_ak3_eq(w.as_ptr(), z.len() as u32, skip as u32, out, self.st()) },
            "ak3::eq",
        )
    }

    pub fn eq(&self, z: &[E3]) -> DevResult<Tab> {
        let mut t = self.tab_uninit(1usize << z.len())?;
        self.eq_into(z, t.buf.ptr_mut())?;
        Ok(t)
    }

    /// Base words to E values (`c1 = c2 = 0`) into `out`.
    pub fn lift_into(&self, b: &DevBuf<u64>, n: usize, out: *mut u64) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if b.len() < n {
            return Err(DevErr::Shape("ak3::lift: short input"));
        }
        // SAFETY: `b` holds `n` words, `out` `3 n`.
        rc_ok(unsafe { ffi::zkml_1to1_ak3_lift(b.ptr(), n as u64, out, self.err_ptr(), self.st()) }, "ak3::lift")
    }

    /// [`Eng::lift_into`] for `n` words at device pointer `p` (a view of a larger block).
    pub fn lift_ptr_into(&self, p: *const u64, n: usize, out: *mut u64) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        // SAFETY: `p` holds `n` words (caller), `out` `3 n`.
        rc_ok(unsafe { ffi::zkml_1to1_ak3_lift(p, n as u64, out, self.err_ptr(), self.st()) }, "ak3::lift")
    }

    pub fn lift(&self, b: &[u64]) -> DevResult<Tab> {
        let d = self.upload(b)?;
        let mut t = self.tab_uninit(b.len())?;
        self.lift_into(&d, b.len(), t.buf.ptr_mut())?;
        Ok(t)
    }

    /// `out[x] = a + s1 v1[x] + s2 v2[x]`; `v1 = None` is `v1[x] = x`.
    #[allow(clippy::too_many_arguments)]
    pub fn affine_into(
        &self,
        a: E3,
        s1: E3,
        v1: Option<&DevBuf<u64>>,
        s2: E3,
        v2: Option<&DevBuf<u64>>,
        n: usize,
        out: *mut u64,
    ) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if v1.is_some_and(|v| v.len() < n) || v2.is_some_and(|v| v.len() < n) {
            return Err(DevErr::Shape("ak3::affine: short input"));
        }
        let p1 = v1.map_or(std::ptr::null(), |v| v.ptr());
        let p2 = v2.map_or(std::ptr::null(), |v| v.ptr());
        // SAFETY: inputs hold `n` words, `out` `3 n`; scalars are host arrays.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_affine(
                    a.as_ptr(),
                    s1.as_ptr(),
                    p1,
                    s2.as_ptr(),
                    p2,
                    n as u64,
                    out,
                    self.err_ptr(),
                    self.st(),
                )
            },
            "ak3::affine",
        )
    }

    pub fn affine(&self, a: E3, s1: E3, v1: Option<&DevBuf<u64>>, s2: E3, v2: Option<&DevBuf<u64>>, n: usize) -> DevResult<Tab> {
        let mut t = self.tab_uninit(n)?;
        self.affine_into(a, s1, v1, s2, v2, n, t.buf.ptr_mut())?;
        Ok(t)
    }

    /// `out[x] = sum_j c_j T_j[x]` over any number of tables of `n` entries.
    pub fn lincomb_into(&self, parts: &[(*const u64, E3)], n: usize, out: *mut u64) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if parts.is_empty() {
            let ptrs: [*const u64; 0] = [];
            // SAFETY: k = 0 writes zeros to `out` (3 n words).
            return rc_ok(
                unsafe { ffi::zkml_1to1_ak3_lincomb(ptrs.as_ptr(), [].as_ptr(), 0, n as u64, 0, out, self.st()) },
                "ak3::lincomb",
            );
        }
        for (k, ch) in parts.chunks(LC_MAX).enumerate() {
            let ptrs: Vec<*const u64> = ch.iter().map(|p| p.0).collect();
            let cs: Vec<u64> = ch.iter().flat_map(|p| p.1).collect();
            // SAFETY: every table holds `3 n` words, `out` too.
            rc_ok(
                unsafe {
                    ffi::zkml_1to1_ak3_lincomb(
                        ptrs.as_ptr(),
                        cs.as_ptr(),
                        ch.len() as u32,
                        n as u64,
                        (k > 0) as i32,
                        out,
                        self.st(),
                    )
                },
                "ak3::lincomb",
            )?;
        }
        Ok(())
    }

    pub fn lincomb(&self, parts: &[(&Tab, E3)], n: usize) -> DevResult<Tab> {
        if parts.iter().any(|p| p.0.n != n) {
            return Err(DevErr::Shape("ak3::lincomb: length differs"));
        }
        let raw: Vec<(*const u64, E3)> = parts.iter().map(|p| (p.0.ptr(), p.1)).collect();
        let mut t = self.tab_uninit(n)?;
        self.lincomb_into(&raw, n, t.buf.ptr_mut())?;
        Ok(t)
    }

    /// `Y[j] = sum_{x : idx[x] = j} e[x]` over `m` entries (LS step 1).
    pub fn push(&self, e: &Tab, idx: &DevBuf<u64>, m: usize) -> DevResult<Tab> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if idx.len() < e.n {
            return Err(DevErr::Shape("ak3::push: short index"));
        }
        // The launch zeroes `acc` and writes all of `t`.
        let acc = self.uninit(6 * m)?;
        let mut t = self.tab_uninit(m)?;
        // SAFETY: `e` holds `3 n`, `idx` `n`, `acc` `6 m`, `out` `3 m` words.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_push(
                    e.ptr(),
                    idx.ptr(),
                    e.n as u64,
                    m as u64,
                    acc.ptr() as *mut u64,
                    t.buf.ptr_mut(),
                    self.err_ptr(),
                    self.st(),
                )
            },
            "ak3::push",
        )?;
        Ok(t)
    }

    /// `out[j] += beta Y[j]`, `Y` the pushforward of the first `n` entries of
    /// `e` through `idx`, in 1 pass: no `Y` table, no per-call buffers (`acc`
    /// is scratch of at least `6 m` words, reused by the caller).
    pub fn push_fold(
        &self,
        e: *const u64,
        n: usize,
        idx: &DevBuf<u64>,
        m: usize,
        beta: E3,
        acc: &mut ScrubBuf,
        out: &mut Tab,
    ) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if idx.len() < n {
            return Err(DevErr::Shape("ak3::push_fold: short index"));
        }
        if acc.len() < 6 * m || out.n != m {
            return Err(DevErr::Shape("ak3::push_fold: scratch or output length"));
        }
        // SAFETY: `e` holds `3 n`, `idx` `n`, `acc` `6 m`, `out` `3 m` words.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_push_fold(
                    e,
                    idx.ptr(),
                    n as u64,
                    m as u64,
                    beta.as_ptr(),
                    acc.ptr_mut(),
                    out.buf.ptr_mut(),
                    self.err_ptr(),
                    self.st(),
                )
            },
            "ak3::push_fold",
        )
    }

    /// `acc += beta Y`, `Y` the pushforward of the first `n` entries of `e`
    /// through `idx`: no zeroing and no fold. `acc` is `6 m` words that the
    /// caller zeroed once; each addend is canonical, the sums are 128-bit.
    pub fn push_acc(
        &self,
        e: *const u64,
        n: usize,
        idx: &DevBuf<u64>,
        m: usize,
        beta: E3,
        acc: &mut ScrubBuf,
    ) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if idx.len() < n {
            return Err(DevErr::Shape("ak3::push_acc: short index"));
        }
        if acc.len() < 6 * m {
            return Err(DevErr::Shape("ak3::push_acc: scratch length"));
        }
        // SAFETY: `e` holds `3 n`, `idx` `n`, `acc` `6 m` words.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_push_acc(
                    e,
                    idx.ptr(),
                    n as u64,
                    m as u64,
                    beta.as_ptr(),
                    acc.ptr_mut(),
                    self.err_ptr(),
                    self.st(),
                )
            },
            "ak3::push_acc",
        )
    }

    /// `out = reduce(acc)` over `m` entries (the end of a `push_acc` run).
    pub fn push_fin(&self, acc: &ScrubBuf, m: usize, out: &mut Tab) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if acc.len() < 6 * m || out.n != m {
            return Err(DevErr::Shape("ak3::push_fin: scratch or output length"));
        }
        // SAFETY: `acc` holds `6 m`, `out` `3 m` words.
        rc_ok(
            unsafe { ffi::zkml_1to1_ak3_push_fin(acc.ptr() as *const u64, m as u64, out.buf.ptr_mut(), self.st()) },
            "ak3::push_fin",
        )
    }

    /// `sum_x e[x] b[stride x]`: the MLE of a base column at the point of `e`.
    pub fn dot(&self, e: &Tab, b: *const u64, stride: u32) -> DevResult<E3> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        // SAFETY: `b` holds `stride * e.n` words.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_dot(
                    e.ptr(),
                    b,
                    stride,
                    e.n as u64,
                    self.partials.ptr() as *mut u64,
                    self.out.ptr() as *mut u64,
                    self.st(),
                )
            },
            "ak3::dot",
        )?;
        let mut w = [0u64; 3];
        self.download_out(&mut w)?;
        Ok(w)
    }

    /// Batched [`dot`]: launches all dots on `self.st()` into `self.out[3*i..]`
    /// and syncs once per chunk of up to `DOT_BATCH_MAX` columns.
    pub fn dot_batch(&self, e: &Tab, bs: &[*const u64], stride: u32) -> DevResult<Vec<E3>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if bs.is_empty() {
            return Ok(Vec::new());
        }
        let mut res = Vec::with_capacity(bs.len());
        let mut w = [0u64; 3 * DOT_BATCH_MAX];
        for ch in bs.chunks(DOT_BATCH_MAX) {
            for (i, &b) in ch.iter().enumerate() {
                // SAFETY: `b` holds `stride * e.n` words; `self.out` holds `3 * DOT_BATCH_MAX`.
                rc_ok(
                    unsafe {
                        ffi::zkml_1to1_ak3_dot(
                            e.ptr(),
                            b,
                            stride,
                            e.n as u64,
                            self.partials.ptr() as *mut u64,
                            self.out.ptr().add(3 * i) as *mut u64,
                            self.st(),
                        )
                    },
                    "ak3::dot_batch",
                )?;
            }
            let slice = &mut w[..3 * ch.len()];
            self.download_out(slice)?;
            for c in slice.chunks_exact(3) {
                res.push([c[0], c[1], c[2]]);
            }
            slice.fill(0);
        }
        Ok(res)
    }

    /// Levels `[t][p | q][2^j]` for `j = 0 ..= depth` from the leaves.
    pub fn ft_levels(&self, leaves: Tab, nt: usize, depth: usize) -> DevResult<Vec<Tab>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if leaves.n != nt * 2 * (1usize << depth) {
            return Err(DevErr::Shape("ak3::ft_levels: leaf count"));
        }
        let mut lv = vec![leaves];
        for j in (0..depth).rev() {
            let hj = 1usize << j;
            let mut t = self.tab_uninit(nt * 2 * hj)?;
            let Some(src) = lv.last() else { return Err(DevErr::Shape("ak3::ft_levels: no level")) };
            // SAFETY: `src` is level j + 1 of `nt` trees, `t` level j.
            rc_ok(
                unsafe { ffi::zkml_1to1_ak3_ft_up(src.ptr(), nt as u32, hj as u64, t.buf.ptr_mut(), self.st()) },
                "ak3::ft_up",
            )?;
            lv.push(t);
        }
        lv.reverse();
        Ok(lv)
    }

    /// Level `j` of `nt` trees at `out` from their level `j + 1` at `src`
    /// (`[t][p | q][2 hj]` in, `[t][p | q][hj]` out); raw device pointers.
    pub fn ft_up_raw(&self, src: *const u64, nt: usize, hj: usize, out: *mut u64) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if nt == 0 || hj == 0 || src.is_null() || out.is_null() {
            return Err(DevErr::Shape("ak3::ft_up_raw: shapes"));
        }
        // SAFETY: the caller holds `4 nt hj` entries at `src`, `2 nt hj` at `out`.
        rc_ok(unsafe { ffi::zkml_1to1_ak3_ft_up(src, nt as u32, hj as u64, out, self.st()) }, "ak3::ft_up")
    }

    /// Tree `t`'s 4 child tables of its level `j + 1` (`[p | q][2 sc.len]` at
    /// `src`) into slots `1 + 4 t ..= 4 + 4 t`: `ft_split` for 1 tree.
    pub fn ft_split_tree(&self, src: *const u64, t: usize, sc: &mut Sc) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if src.is_null() || 4 + 4 * t >= sc.ntab {
            return Err(DevErr::Shape("ak3::ft_split_tree: tree out of range"));
        }
        let hj = sc.len;
        // SAFETY: slots 1 + 4 t .. 4 + 4 t lie inside the buffer (checked).
        let base = unsafe { sc.base_mut().add(3 * hj * 4 * t) };
        rc_ok(unsafe { ffi::zkml_1to1_ak3_ft_split(src, 1, hj as u64, base, self.st()) }, "ak3::ft_split")
    }

    /// The 4 child tables per tree of level `j + 1` into slots 1 .. 4 nt.
    pub fn ft_split(&self, lv: &Tab, nt: usize, j: usize, sc: &mut Sc) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let hj = 1usize << j;
        if sc.len != hj || sc.ntab != 1 + 4 * nt || lv.n != nt * 4 * hj {
            return Err(DevErr::Shape("ak3::ft_split: shapes"));
        }
        // SAFETY: `lv` is level j + 1 of `nt` trees; `sc` holds 1 + 4 nt slots.
        rc_ok(
            unsafe { ffi::zkml_1to1_ak3_ft_split(lv.ptr(), nt as u32, hj as u64, sc.base_mut(), self.st()) },
            "ak3::ft_split",
        )
    }
}

#[cfg(feature = "field_k3")]
fn uninit_dev(w: usize, s: Stream) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::uninit_on(w, Class::Secret, s)
}

// K2 packs GF(p^2): its blocks keep the zero-fill.
#[cfg(not(feature = "field_k3"))]
fn uninit_dev(w: usize, s: Stream) -> DevResult<DevBuf<u64>> {
    DevBuf::<u64>::zeroed_on(w, Class::Secret, s)
}

/// Bytes from which an FT batch builds its leaves per tree and a sum-check
/// folds in place (`ZKML_C3_FT_LAZY_MIN`; default 1 GiB; same bytes).
pub fn lazy_min() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("ZKML_C3_FT_LAZY_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 30)
    })
}

/// In-place folds from a 16th of [`lazy_min`], so the last folds allocate
/// (and `finals` downloads a small buffer).
fn inplace_min() -> usize {
    #[cfg(test)]
    if let Some(m) = fold_test::MIN.with(|c| c.get()) {
        return m;
    }
    lazy_min() / 16
}

/// Test hooks of this thread: the in-place threshold in bytes and the count
/// of (first, later) in-place folds.
#[cfg(test)]
pub(crate) mod fold_test {
    use std::cell::Cell;
    thread_local! {
        pub(crate) static MIN: Cell<Option<usize>> = const { Cell::new(None) };
        pub(crate) static COUNT: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }
}

/// One in-place fold of `ntab` tables of `len` entries at entry `off` of the
/// buffer at `base` (`cap` entries); `fold(src, n, dst)` binds variable 0 of
/// `n` tables at `src` into `dst`. Gives the entry offset of the folded slot 0.
/// The first fold of a full buffer (`*mid == 0`): table 0 through `tmp`, then
/// slot groups straight to their compact place (model `fold_plan`). A later
/// fold: 1 launch into the half of the buffer that the tables do not use.
/// No launch writes an entry that it or a later launch reads (same values).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_inplace(
    eng: &Eng,
    base: *mut u64,
    cap: usize,
    ntab: usize,
    len: usize,
    off: usize,
    mid: &mut usize,
    tmp: &mut Option<ScrubBuf>,
    fold: &mut dyn FnMut(*const u64, usize, *mut u64) -> DevResult<()>,
) -> DevResult<usize> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    let h = len / 2;
    if base.is_null() || ntab == 0 || h == 0 {
        return Err(DevErr::Shape("ak3::fold: in-place shape"));
    }
    if *mid != 0 {
        let to = crate::gpu1to1::model::fold_plan::other_half(off, *mid, ntab, len)
            .filter(|_| cap >= 2 * *mid)
            .ok_or(DevErr::Shape("ak3::fold: tables outside a half of the buffer"))?;
        // SAFETY: both halves hold `mid >= ntab len` entries (checked).
        let (src, dst) = unsafe { (base.add(3 * off) as *const u64, base.add(3 * to)) };
        fold(src, ntab, dst)?;
        #[cfg(test)]
        fold_test::COUNT.with(|c| c.set((c.get().0, c.get().1 + 1)));
        return Ok(to);
    }
    if off != 0 || ntab.checked_mul(len) != Some(cap) {
        return Err(DevErr::Shape("ak3::fold: in-place fold of a buffer that is not full"));
    }
    // The plan is checked before any launch: a group must end at or before its own source.
    let waves = crate::gpu1to1::model::fold_plan::fold_waves(ntab);
    if waves.iter().any(|&(a, b)| a == 0 || a >= b || b > ntab || b > 2 * a) {
        return Err(DevErr::Shape("ak3::fold: group overlaps its source"));
    }
    if tmp.as_ref().map(|t| t.len() < 3 * h).unwrap_or(true) {
        *tmp = Some(eng.uninit(3 * h)?);
    }
    let tp = tmp.as_mut().map(|t| t.ptr_mut()).ok_or(DevErr::Shape("ak3::fold: scratch"))?;
    // Table 0: its target is its own lower half, so it goes through `tmp`.
    fold(base as *const u64, 1, tp)?;
    eng.lincomb_into(&[(tp as *const u64, ONE)], h, base)?;
    for (a, b) in waves {
        // SAFETY: slots a .. b of `len` entries are in the buffer; the target
        // [a h, b h) ends at or before slot a (b <= 2 a).
        let (src, dst) = unsafe { (base.add(3 * len * a) as *const u64, base.add(3 * h * a)) };
        fold(src, b - a, dst)?;
    }
    *mid = ntab * h;
    #[cfg(test)]
    fold_test::COUNT.with(|c| c.set((c.get().0 + 1, c.get().1)));
    Ok(0)
}

/// `ntab` E tables of `len` entries; slot `k` at word `3 (off + len k)`.
pub struct Sc {
    pub buf: ScrubBuf,
    alt: Option<ScrubBuf>,
    pub len: usize,
    pub ntab: usize,
    /// Entry of slot 0 in `buf`: 0, or `mid` after an in-place fold.
    off: usize,
    /// Half of `buf` in entries once an in-place fold ran on it, else 0.
    mid: usize,
}

impl Sc {
    pub fn new(eng: &Eng, ntab: usize, len: usize) -> DevResult<Sc> {
        if ntab == 0 || ntab > 0xFFFF || !len.is_power_of_two() {
            return Err(DevErr::Shape("ak3::Sc: shape"));
        }
        Ok(Sc { buf: eng.zeroed(3 * ntab * len)?, alt: None, len, ntab, off: 0, mid: 0 })
    }

    /// `new` for a caller that writes every slot in full before the first round.
    pub fn new_uninit(eng: &Eng, ntab: usize, len: usize) -> DevResult<Sc> {
        if ntab == 0 || ntab > 0xFFFF || !len.is_power_of_two() {
            return Err(DevErr::Shape("ak3::Sc: shape"));
        }
        Ok(Sc { buf: eng.uninit(3 * ntab * len)?, alt: None, len, ntab, off: 0, mid: 0 })
    }

    /// Slot 0: the `ntab` tables of `len` entries start here.
    pub fn base(&self) -> *const u64 {
        // SAFETY: `off` is 0 or the half set by an in-place fold (inside the buffer).
        unsafe { self.buf.ptr().add(3 * self.off) }
    }

    fn base_mut(&mut self) -> *mut u64 {
        // SAFETY: as `base`.
        unsafe { self.buf.ptr_mut().add(3 * self.off) }
    }

    /// Null for `k >= ntab`; every entry refuses a null pointer (-12).
    pub fn slot(&mut self, k: usize) -> *mut u64 {
        if k >= self.ntab {
            return std::ptr::null_mut();
        }
        // SAFETY: inside the `3 ntab len` words at slot 0.
        unsafe { self.base_mut().add(3 * self.len * k) }
    }

    /// Copies a table of `len` entries into slot `k`.
    pub fn set(&mut self, eng: &Eng, k: usize, t: &Tab) -> DevResult<()> {
        if t.n != self.len {
            return Err(DevErr::Shape("ak3::Sc::set: length differs"));
        }
        let out = self.slot(k);
        eng.lincomb_into(&[(t.ptr(), ONE)], self.len, out)
    }

    /// `s(0) .. s(d)` of the round on variable 0.
    pub fn round(&self, eng: &Eng, prog: &DevBuf<u64>, nmono: usize, d: usize) -> DevResult<Vec<E3>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if d > DEG_MAX || self.len < 2 || prog.len() < MONO_WORDS * nmono {
            return Err(DevErr::Shape("ak3::Sc::round: shape"));
        }
        // SAFETY: shapes checked above; scratch sized for MAX_BLOCKS.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_sc_round(
                    self.base(),
                    self.len as u64,
                    self.ntab as u32,
                    prog.ptr(),
                    nmono as u32,
                    d as u32,
                    eng.partials.ptr() as *mut u64,
                    eng.out.ptr() as *mut u64,
                    eng.st(),
                )
            },
            "ak3::sc_round",
        )?;
        let need = 3 * (d + 1);
        let mut w = [0u64; 3 * (DEG_MAX + 1)];
        eng.download_out(&mut w[..need])?;
        Ok(unflat(&w[..need]))
    }

    /// `s(0) .. s(d)` of the round on variable 0, using a host-encoded program plan.
    pub fn round_host(
        &self,
        eng: &Eng,
        prog: &DevBuf<u64>,
        prog_host: &[u64],
        nmono: usize,
        d: usize,
    ) -> DevResult<Vec<E3>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if d > DEG_MAX || self.len < 2 || prog.len() < MONO_WORDS * nmono || prog_host.len() < MONO_WORDS * nmono {
            return Err(DevErr::Shape("ak3::Sc::round_host: shape"));
        }
        // SAFETY: shapes checked above; scratch sized for MAX_BLOCKS.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_sc_round_plan(
                    self.base(),
                    self.len as u64,
                    self.ntab as u32,
                    prog.ptr(),
                    prog_host.as_ptr(),
                    nmono as u32,
                    d as u32,
                    eng.partials.ptr() as *mut u64,
                    eng.out.ptr() as *mut u64,
                    eng.st(),
                )
            },
            "ak3::sc_round_plan",
        )?;
        let need = 3 * (d + 1);
        let mut w = [0u64; 3 * (DEG_MAX + 1)];
        eng.download_out(&mut w[..need])?;
        Ok(unflat(&w[..need]))
    }

    /// Fused fold on variable 0 (`len -> len / 2`) plus the next round's `s(0) .. s(d)`.
    /// Requires `self.len >= 4`. Falls back to separate `fold` + `round_host` on the
    /// first wave-based in-place fold (`mid == 0`) to preserve peak device memory.
    pub fn fold_and_round(
        &mut self,
        eng: &Eng,
        r: E3,
        prog: &DevBuf<u64>,
        prog_host: &[u64],
        nmono: usize,
        d: usize,
    ) -> DevResult<Vec<E3>> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if d > DEG_MAX || self.len < 4 || prog.len() < MONO_WORDS * nmono || prog_host.len() < MONO_WORDS * nmono {
            return Err(DevErr::Shape("ak3::Sc::fold_and_round: shape"));
        }
        let h = self.len / 2;
        if 24 * self.ntab * h >= inplace_min() {
            if self.mid == 0 {
                self.fold(eng, r)?;
                return self.round_host(eng, prog, prog_host, nmono, d);
            }
            let cap = self.buf.len() / 3;
            let to = crate::gpu1to1::model::fold_plan::other_half(self.off, self.mid, self.ntab, self.len)
                .filter(|_| cap >= 2 * self.mid)
                .ok_or(DevErr::Shape("ak3::fold: tables outside a half of the buffer"))?;
            let base = self.buf.ptr_mut();
            // SAFETY: both halves hold `mid >= ntab len` entries and are disjoint (checked).
            let (src, dst) = unsafe { (base.add(3 * self.off) as *const u64, base.add(3 * to)) };
            rc_ok(
                unsafe {
                    ffi::zkml_1to1_ak3_fold_sc_round_plan(
                        src,
                        dst,
                        self.len as u64,
                        self.ntab as u32,
                        r.as_ptr(),
                        prog.ptr(),
                        prog_host.as_ptr(),
                        nmono as u32,
                        d as u32,
                        eng.partials.ptr() as *mut u64,
                        eng.out.ptr() as *mut u64,
                        eng.st(),
                    )
                },
                "ak3::fold_sc_round",
            )?;
            self.off = to;
            self.len = h;
            #[cfg(test)]
            fold_test::COUNT.with(|c| c.set((c.get().0, c.get().1 + 1)));
            let need = 3 * (d + 1);
            let mut w = [0u64; 3 * (DEG_MAX + 1)];
            eng.download_out(&mut w[..need])?;
            return Ok(unflat(&w[..need]));
        }
        let need_buf = 3 * self.ntab * h;
        let mut nb = match self.alt.take() {
            Some(b) if b.len() >= need_buf => b,
            _ => eng.uninit(need_buf)?,
        };
        // SAFETY: `nb` is disjoint from `self.base()` and holds at least `3 ntab h` words.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3_fold_sc_round_plan(
                    self.base(),
                    nb.ptr_mut(),
                    self.len as u64,
                    self.ntab as u32,
                    r.as_ptr(),
                    prog.ptr(),
                    prog_host.as_ptr(),
                    nmono as u32,
                    d as u32,
                    eng.partials.ptr() as *mut u64,
                    eng.out.ptr() as *mut u64,
                    eng.st(),
                )
            },
            "ak3::fold_sc_round",
        )?;
        let old = std::mem::replace(&mut self.buf, nb);
        // Reuse small ping-pong buffer across rounds; both scrub on drop.
        if h > 1 && 8 * old.len() <= inplace_min() {
            self.alt = Some(old);
        }
        self.len = h;
        self.off = 0;
        self.mid = 0;
        let need = 3 * (d + 1);
        let mut w = [0u64; 3 * (DEG_MAX + 1)];
        eng.download_out(&mut w[..need])?;
        Ok(unflat(&w[..need]))
    }

    /// Binds variable 0 of every table to `r`. A large result folds in place
    /// ([`fold_inplace`]): the buffer keeps its size and slot 0 may move to its
    /// other half (same values).
    pub fn fold(&mut self, eng: &Eng, r: E3) -> DevResult<()> {
        #[cfg(test)]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let h = self.len / 2;
        let (len, st) = (self.len, eng.st());
        if 24 * self.ntab * h >= inplace_min() && h > 0 {
            let mut tmp = None;
            let cap = self.buf.len() / 3;
            let base = self.buf.ptr_mut();
            // SAFETY: `fold_inplace` gives `n` slots of `len` entries at `src`
            // and room for `n h` entries at `dst`.
            let mut f = |src: *const u64, n: usize, dst: *mut u64| {
                rc_ok(unsafe { ffi::zkml_1to1_ak3_fold(src, len as u64, n as u32, r.as_ptr(), dst, st) }, "ak3::fold")
            };
            self.off = fold_inplace(eng, base, cap, self.ntab, len, self.off, &mut self.mid, &mut tmp, &mut f)?;
            self.len = h;
            return Ok(());
        }
        let need = 3 * self.ntab * h;
        let mut nb = match self.alt.take() {
            Some(b) if b.len() >= need => b,
            _ => eng.uninit(need)?,
        };
        // SAFETY: `nb` holds at least `3 ntab h` words.
        rc_ok(
            unsafe { ffi::zkml_1to1_ak3_fold(self.base(), self.len as u64, self.ntab as u32, r.as_ptr(), nb.ptr_mut(), eng.st()) },
            "ak3::fold",
        )?;
        let old = std::mem::replace(&mut self.buf, nb);
        // Reuse small ping-pong buffer across rounds; both scrub on drop.
        if h > 1 && 8 * old.len() <= inplace_min() {
            self.alt = Some(old);
        }
        self.len = h;
        self.off = 0;
        self.mid = 0;
        Ok(())
    }

    /// The table values once every variable is bound.
    pub fn finals(&self, eng: &Eng) -> DevResult<Vec<E3>> {
        if self.len != 1 {
            return Err(DevErr::Shape("ak3::Sc::finals: variables left"));
        }
        let at = 3 * self.off;
        let need = 3 * self.ntab;
        if at.checked_add(need).is_none_or(|e| e > self.buf.len()) {
            return Err(DevErr::Shape("ak3::Sc::finals: slot 0 outside the buffer"));
        }
        let w = self.buf.download_slice_on(at, need, eng.s)?;
        Ok(unflat(&w))
    }
}

// GPU-TX2: the device transcript round loop (flag ZKML_AK3_DEVTX, default off).
#[path = "ak3_tx.rs"]
pub(crate) mod tx;
