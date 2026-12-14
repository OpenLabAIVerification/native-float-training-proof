//! AK3 device words and stream in field_k3 builds (K2 packs GF(p^2)), and
//! the pool flags of both pools (Work here, the engines' Secret pools in ak3).
#![cfg_attr(not(feature = "field_k3"), allow(dead_code))]

use crate::gpu1to1::k2_ffi as ffi;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Live and peak bytes of every AK3 device buffer (outside the K2 budget).
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Free blocks by (class, bytes, stream); a block is reused only on its own stream.
type PoolKey = (Class, usize, usize);
static POOL: Mutex<Option<HashMap<PoolKey, Vec<usize>>>> = Mutex::new(None);
static POOLED: AtomicUsize = AtomicUsize::new(0);

/// Idle bytes of the engines' Secret pools (verified zero, scrubbed).
static SECRET_IDLE: AtomicUsize = AtomicUsize::new(0);

/// Tests: counter-asserting tests hold the write side; each pool counter writer the read side.
/// Also the D2H ledger, the D2H counters and the ak3, WX and K-ATTN launch logs (A1).
#[cfg(test)]
pub(crate) mod pool_iso {
    use std::cell::Cell;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    static RW: RwLock<()> = RwLock::new(());
    thread_local! {
        static HOLDER: Cell<bool> = const { Cell::new(false) };
        static DEPTH: Cell<u32> = const { Cell::new(0) };
        static BYPASS: Cell<bool> = const { Cell::new(false) };
    }

    /// The read side for 1 writer call; none on the holder's thread, nested or bypassed.
    pub(crate) struct Entry(Option<RwLockReadGuard<'static, ()>>);
    pub(crate) fn entry() -> Entry {
        if HOLDER.with(|h| h.get()) || DEPTH.with(|d| d.get()) > 0 || BYPASS.with(|b| b.get()) {
            return Entry(None);
        }
        let g = RW.read().unwrap_or_else(|e| e.into_inner());
        DEPTH.with(|d| d.set(1));
        Entry(Some(g))
    }
    impl Drop for Entry {
        fn drop(&mut self) {
            if self.0.is_some() {
                DEPTH.with(|d| d.set(0));
            }
        }
    }

    /// The write side for a counter-asserting test's whole body.
    pub(crate) struct Hooks(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
    pub(crate) fn hooks() -> Hooks {
        let g = RW.write().unwrap_or_else(|e| e.into_inner());
        HOLDER.with(|h| h.set(true));
        Hooks(g)
    }
    impl Drop for Hooks {
        fn drop(&mut self) {
            HOLDER.with(|h| h.set(false));
        }
    }

    /// Control only: this thread skips the read side (its writes land in a held window).
    pub(crate) fn bypass(on: bool) {
        BYPASS.with(|b| b.set(on));
    }
}

pub const WORK_POOL_MIB_DEFAULT: u64 = 1024;
pub const SECRET_POOL_MIB_DEFAULT: u64 = 1024;
pub const POOL_SUM_MIB_DEFAULT: u64 = 2048;

/// Pool caps in bytes: the Work pool, the Secret pools, and the sum of both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolCfg {
    pub work: u64,
    pub secret: u64,
    pub sum: u64,
}

fn mib_flag(name: &str, v: &str) -> Result<u64, String> {
    let m: u64 = v.parse().map_err(|_| format!("{name}={v:?} is not a whole number of MiB"))?;
    m.checked_mul(1 << 20).ok_or_else(|| format!("{name}={v} MiB overflows 64 bits"))
}

/// Parses the pool flags (`get` reads one) against the device total, if known.
/// Every bad value is refused by name; nothing falls back to a default.
pub fn parse_pool_cfg(get: impl Fn(&str) -> Option<String>, total: Option<u64>) -> Result<PoolCfg, String> {
    if get("ZKML_AK3_POOL_GIB").is_some() {
        return Err("ZKML_AK3_POOL_GIB is retired: use ZKML_AK3_POOL_WORK_MIB".to_string());
    }
    let on = match get("ZKML_AK3_POOL").as_deref() {
        None | Some("1") => true,
        Some("0") => false,
        Some(v) => return Err(format!("ZKML_AK3_POOL={v:?} must be 0 or 1")),
    };
    let one = |name: &str, dflt: u64| match get(name) {
        Some(v) => mib_flag(name, &v),
        None => Ok(dflt << 20),
    };
    let work = one("ZKML_AK3_POOL_WORK_MIB", WORK_POOL_MIB_DEFAULT)?;
    let secret = one("ZKML_AK3_POOL_MIB", SECRET_POOL_MIB_DEFAULT)?;
    let sum = one("ZKML_AK3_POOL_SUM_MIB", POOL_SUM_MIB_DEFAULT)?;
    for (name, v) in [("ZKML_AK3_POOL_WORK_MIB", work), ("ZKML_AK3_POOL_MIB", secret)] {
        if v > sum {
            return Err(format!("{name} is above ZKML_AK3_POOL_SUM_MIB ({} MiB)", sum >> 20));
        }
    }
    if let Some(t) = total {
        if sum > t {
            return Err(format!("ZKML_AK3_POOL_SUM_MIB ({} MiB) is above the device total", sum >> 20));
        }
    }
    Ok(if on { PoolCfg { work, secret, sum } } else { PoolCfg { work: 0, secret: 0, sum: 0 } })
}

/// The pool flags, parsed once (the first call needs the CUDA context).
pub fn pool_cfg() -> Result<PoolCfg, String> {
    static CFG: OnceLock<Result<PoolCfg, String>> = OnceLock::new();
    CFG.get_or_init(|| {
        let mut total = 0usize;
        // SAFETY: valid out pointer.
        let ok = unsafe { ffi::zkml_1to1_k2_mem_total(&mut total) == 0 };
        if !ok {
            let _ = ffi::clear_error();
        }
        parse_pool_cfg(|k| std::env::var(k).ok(), ok.then_some(total as u64))
    })
    .clone()
}

/// The flag refusal as a `DevErr` naming the flag (first allocation).
fn pool_cfg_checked() -> DevResult<PoolCfg> {
    pool_cfg().map_err(|m| DevErr::Shape(Box::leak(format!("ak3_mem: {m}").into_boxed_str())))
}

/// True if `b` more idle bytes fit under the sum cap of both pools.
fn sum_room(b: usize, sum: u64) -> bool {
    (POOLED.load(Ordering::Relaxed) + SECRET_IDLE.load(Ordering::Relaxed) + b) as u64 <= sum
}

/// A Secret pool takes `b` idle bytes if the sum cap allows; counts them.
pub fn secret_idle_add(b: u64) -> bool {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    let Ok(c) = pool_cfg() else { return false };
    if !sum_room(b as usize, c.sum) {
        return false;
    }
    SECRET_IDLE.fetch_add(b as usize, Ordering::Relaxed);
    true
}

/// A Secret pool gave `b` idle bytes back (reuse or free).
pub fn secret_idle_sub(b: u64) {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    SECRET_IDLE.fetch_sub(b as usize, Ordering::Relaxed);
}

/// Idle bytes of the Secret pools.
pub fn secret_idle_bytes() -> usize {
    SECRET_IDLE.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static INJECT: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Test hook: after `skip` mallocs of this thread pass, the next `count` fail.
#[cfg(test)]
pub(crate) fn inject_malloc_fail(skip: u32, count: u32) {
    INJECT.with(|c| c.set((skip, count)));
}

/// Failures of the injected window not yet used.
#[cfg(test)]
pub(crate) fn inject_left() -> u32 {
    INJECT.with(|c| c.get().1)
}

fn dev_malloc(p: &mut *mut c_void, bytes: usize) -> i32 {
    #[cfg(test)]
    {
        let hit = INJECT.with(|c| {
            let (skip, count) = c.get();
            if skip > 0 {
                c.set((skip - 1, count));
                false
            } else if count > 0 {
                c.set((0, count - 1));
                true
            } else {
                false
            }
        });
        if hit {
            *p = std::ptr::null_mut();
            return 2;
        }
    }
    // SAFETY: `p` is a valid out pointer.
    unsafe { ffi::zkml_1to1_k2_malloc(p, bytes) }
}

/// Blocks filled with the poison byte (a gate reads it at proof end).
pub(crate) static POISON_FILLS: AtomicU64 = AtomicU64::new(0);
/// Device-to-host copies of `Class::Secret` blocks (the D2H probe of R-201).
static SECRET_D2H: AtomicU64 = AtomicU64::new(0);

pub fn secret_d2h_count() -> u64 {
    SECRET_D2H.load(Ordering::Relaxed)
}

/// Counts a direct secret-column copy that bypasses `DevBuf::download_on`.
#[track_caller]
pub(crate) fn note_secret_d2h() {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    SECRET_D2H.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    note_secret_site(std::panic::Location::caller());
}

/// Every device-to-host copy of the gpu1to1 layer, any class: (calls, bytes).
static ALL_D2H_CALLS: AtomicU64 = AtomicU64::new(0);
static ALL_D2H_BYTES: AtomicU64 = AtomicU64::new(0);

/// R-284 ledger counter: a new D2H site without this call is a gap.
#[track_caller]
pub(crate) fn note_d2h(bytes: usize) {
    note_d2h_at(bytes, std::panic::Location::caller());
}

fn note_d2h_at(bytes: usize, _at: &'static std::panic::Location<'static>) {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    ALL_D2H_CALLS.fetch_add(1, Ordering::Relaxed);
    ALL_D2H_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    #[cfg(test)]
    {
        let mut m = SITES.lock().unwrap_or_else(|e| e.into_inner());
        *m.entry((_at.file(), _at.line(), bytes as u64)).or_insert(0) += 1;
    }
}

/// Test ledger: D2H calls per (file, line of the copy site, bytes of the copy).
#[cfg(test)]
static SITES: std::sync::Mutex<std::collections::BTreeMap<(&'static str, u32, u64), u64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
pub fn d2h_sites() -> std::collections::BTreeMap<(&'static str, u32, u64), u64> {
    SITES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Test ledger of the Secret-class copies: calls per (file, line of the copy site).
#[cfg(test)]
static SECRET_SITES: std::sync::Mutex<std::collections::BTreeMap<(&'static str, u32), u64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(test)]
fn note_secret_site(at: &'static std::panic::Location<'static>) {
    *SECRET_SITES.lock().unwrap_or_else(|e| e.into_inner()).entry((at.file(), at.line())).or_insert(0) += 1;
}

#[cfg(test)]
pub fn secret_sites() -> std::collections::BTreeMap<(&'static str, u32), u64> {
    SECRET_SITES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn all_d2h_count() -> (u64, u64) {
    (ALL_D2H_CALLS.load(Ordering::Relaxed), ALL_D2H_BYTES.load(Ordering::Relaxed))
}

/// The poison byte of `ZKML_AK3_POISON` (a5, 3c, 00), read once.
pub(crate) fn poison_byte() -> Option<u8> {
    static P: OnceLock<Option<u8>> = OnceLock::new();
    *P.get_or_init(|| std::env::var("ZKML_AK3_POISON").ok().and_then(|v| u8::from_str_radix(v.trim(), 16).ok()))
}

/// Idle pooled bytes (device memory held for reuse).
pub fn pooled_bytes() -> usize {
    POOLED.load(Ordering::Relaxed)
}

fn pool_take(k: PoolKey) -> Option<*mut c_void> {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let p = g.as_mut()?.get_mut(&k)?.pop()?;
    POOLED.fetch_sub(k.1, Ordering::Relaxed);
    Some(p as *mut c_void)
}

/// Give every idle block back to the driver (the streams must be idle).
/// Releases both device scratch and host pinned `PinCast` (proof-end / OOM / tests).
pub fn trim_pool() {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    // Release A8 scratch (k2::DevBuf + pinned host) alongside draining ak3 POOL.
    crate::gpu1to1::a8::trim_scratch();
    drain_pool_blocks();
}

/// Per-layer trim: releases AK3 pooled device blocks and A8 device scratch while
/// keeping the 2 MiB host `PinCast` alive across layers (released at proof end, G-12).
pub fn trim_device_pool() {
    #[cfg(test)]
    let _iso = pool_iso::entry();
    crate::gpu1to1::a8::trim_device_scratch();
    drain_pool_blocks();
}

fn drain_pool_blocks() {
    let blocks: Vec<(usize, usize, usize)> = {
        let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
        g.take().map_or(Vec::new(), |m| {
            m.into_iter().flat_map(|(k, v)| v.into_iter().map(move |p| (p, k.1, k.2))).collect()
        })
    };
    for (p, bytes, s) in blocks {
        let _ = Stream(s).sync("ak3_mem::trim sync");
        // SAFETY: `p` came from `zkml_1to1_k2_malloc` and is freed once.
        let _ = unsafe { ffi::zkml_1to1_k2_free(p as *mut c_void) };
        POOLED.fetch_sub(bytes, Ordering::Relaxed);
    }
}

pub fn live_bytes() -> usize {
    LIVE.load(Ordering::Relaxed)
}

pub fn peak_bytes() -> usize {
    PEAK.load(Ordering::Relaxed)
}

/// Device bytes in use by the whole process (total - free), if known.
pub fn device_used_bytes() -> Option<usize> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: valid out pointers. The raw entry: idle pool bytes count as used (review of W6, F-1).
    let ok = unsafe { ffi::zkml_1to1_k2_mem_free_raw(&mut free) == 0 && ffi::zkml_1to1_k2_mem_total(&mut total) == 0 };
    if !ok {
        let _ = ffi::clear_error();
        return None;
    }
    Some(total.saturating_sub(free))
}

/// One `[AK3-MEM]` line: AK3 live and peak, and the device's used bytes.
pub fn report(tag: &str) {
    const G: f64 = (1u64 << 30) as f64;
    let used = device_used_bytes().map_or("?".to_string(), |b| format!("{:.2}", b as f64 / G));
    eprintln!(
        "[AK3-MEM] {tag}: ak3 live {:.2} GiB, ak3 peak {:.2} GiB, device used {used} GiB",
        live_bytes() as f64 / G,
        peak_bytes() as f64 / G
    );
}

#[derive(Debug)]
pub enum DevErr {
    Alloc { bytes: usize, rc: i32 },
    /// `rc`: a `cudaError_t`, or a negative code of ours.
    Cuda { rc: i32, at: &'static str },
    Shape(&'static str),
}

pub type DevResult<T> = Result<T, DevErr>;

/// Only `Work` blocks are pooled; `Secret` blocks are scrubbed and freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Work,
    Secret,
}

/// A block taken out of its `DevBuf` and never freed (K2 parity: a block
/// whose scrub failed is held).
pub struct RawBlock {
    p: *mut c_void,
    bytes: usize,
}

// SAFETY: a device address only; no host data behind it.
unsafe impl Send for RawBlock {}

/// Free a held block (tests: give the memory back).
#[allow(dead_code)]
pub(crate) fn release(raw: RawBlock) {
    // SAFETY: `p` came from `zkml_1to1_k2_malloc` and is freed once, here.
    let _ = unsafe { ffi::zkml_1to1_k2_free(raw.p) };
    LIVE.fetch_sub(raw.bytes, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug)]
pub struct Stream(usize);

impl Stream {
    /// The non-blocking compute stream, made once; stream 0 on failure.
    pub fn compute() -> Stream {
        static COMPUTE: OnceLock<usize> = OnceLock::new();
        Stream(*COMPUTE.get_or_init(|| {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            let rc = unsafe { ffi::zkml_1to1_k2_stream_create(&mut s) };
            if rc != 0 { 0 } else { s as usize }
        }))
    }
    pub fn raw(self) -> *mut c_void {
        self.0 as *mut c_void
    }
    pub fn is_main(self) -> bool {
        self.0 == 0
    }
    pub(crate) fn sync(self, at: &'static str) -> DevResult<()> {
        // SAFETY: a handle from `compute()` (or stream 0).
        let rc = unsafe { ffi::zkml_1to1_k2_sync(self.raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
    }
    /// This stream waits for the work queued on stream 0 so far (event record on stream 0, then
    /// `cudaStreamWaitEvent`; no host sync). Same stream: nothing to do.
    pub fn wait_main(self) -> DevResult<()> {
        if self.0 == 0 {
            return Ok(());
        }
        // SAFETY: `self` is a handle from `compute()`; a null `after` is the legacy stream 0.
        let rc = unsafe { ffi::zkml_1to1_k2_stream_wait(self.raw(), std::ptr::null_mut()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "ak3_mem::Stream::wait_main" }) } else { Ok(()) }
    }
}

/// Plain device words.
///
/// # Safety
/// `Self` is plain old data: any bit pattern is a valid value.
pub unsafe trait Word: Copy + Default + 'static {}
// SAFETY: integers.
unsafe impl Word for u32 {}
// SAFETY: integers.
unsafe impl Word for u64 {}

/// `len` words on the device, freed at drop after its stream drains.
pub struct DevBuf<T: Word> {
    p: *mut c_void,
    len: usize,
    s: Stream,
    c: Class,
    _t: PhantomData<T>,
}

impl<T: Word> DevBuf<T> {
    fn bytes(len: usize) -> DevResult<usize> {
        len.checked_mul(std::mem::size_of::<T>()).ok_or(DevErr::Shape("ak3_mem: byte count overflows"))
    }

    fn alloc(len: usize, c: Class, s: Stream) -> DevResult<Self> {
        let bytes = Self::bytes(len.max(1))?;
        pool_cfg_checked()?;
        let mut p: *mut c_void = std::ptr::null_mut();
        if let Some(q) = pool_take((c, bytes, s.0)) {
            p = q;
        } else {
            let mut rc = dev_malloc(&mut p, bytes);
            if rc != 0 || p.is_null() {
                // Idle blocks may hold the memory this needs.
                trim_pool();
                p = std::ptr::null_mut();
                rc = dev_malloc(&mut p, bytes);
            }
            if rc != 0 || p.is_null() {
                report("alloc failed");
                return Err(DevErr::Alloc { bytes, rc });
            }
        }
        let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        PEAK.fetch_max(now, Ordering::Relaxed);
        Ok(DevBuf { p, len, s, c, _t: PhantomData })
    }

    pub fn zeroed_on(len: usize, c: Class, s: Stream) -> DevResult<Self> {
        let b = Self::alloc(len, c, s)?;
        // SAFETY: the block holds at least `len` words.
        let rc = unsafe { ffi::zkml_1to1_k2_memset_async(b.p, 0, Self::bytes(len)?, s.raw()) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "ak3_mem::zeroed_on" }) } else { Ok(b) }
    }

    /// A block with no fill: the caller's kernels write every word they read.
    /// `ZKML_AK3_POISON` (a5, 3c or 00) fills it with that byte (tests).
    pub fn uninit_on(len: usize, c: Class, s: Stream) -> DevResult<Self> {
        let b = Self::alloc(len, c, s)?;
        if let Some(v) = poison_byte() {
            POISON_FILLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: the block holds at least `len` words.
            let rc = unsafe { ffi::zkml_1to1_k2_memset_async(b.p, v as i32, Self::bytes(len)?, s.raw()) };
            if rc != 0 {
                return Err(DevErr::Cuda { rc, at: "ak3_mem::uninit_on poison" });
            }
        }
        Ok(b)
    }

    pub fn upload_on(host: &[T], c: Class, s: Stream) -> DevResult<Self> {
        let b = Self::alloc(host.len(), c, s)?;
        b.write_on(host, s)?;
        Ok(b)
    }

    /// Pageable (small) or pinned-staged (`>= 1 MiB`) copy on `s`.
    pub fn write_on(&self, host: &[T], s: Stream) -> DevResult<()> {
        if host.len() != self.len {
            return Err(DevErr::Shape("ak3_mem::write_on: length differs"));
        }
        let n = Self::bytes(host.len())?;
        let pinned = (n >= (1 << 20) && crate::gpu_ntt::xfer_pinned()) as i32;
        if pinned != 0 && !s.is_main() {
            s.sync("ak3_mem::write_on pre")?;
        }
        // SAFETY: `host` holds `n` bytes; the block at least as many; `s` synced if pinned.
        let rc = unsafe { ffi::zkml_1to1_k2_h2d_by(self.p, host.as_ptr() as *const c_void, n, s.raw(), pinned) };
        if rc != 0 { Err(DevErr::Cuda { rc, at: "ak3_mem::write_on" }) } else { Ok(()) }
    }

    #[track_caller]
    pub fn download_on(&self, s: Stream) -> DevResult<Vec<T>> {
        let mut out = vec![T::default(); self.len];
        self.download_range_into_on(0, &mut out, s)?;
        Ok(out)
    }

    #[track_caller]
    pub fn download_slice_on(&self, start: usize, len: usize, s: Stream) -> DevResult<Vec<T>> {
        let mut out = vec![T::default(); len];
        self.download_range_into_on(start, &mut out, s)?;
        Ok(out)
    }

    #[track_caller]
    pub fn download_range_into_on(&self, start: usize, out: &mut [T], s: Stream) -> DevResult<()> {
        #[cfg(test)]
        let _iso = pool_iso::entry();
        let Some(end) = start.checked_add(out.len()) else {
            return Err(DevErr::Shape("ak3_mem::download_range_into_on: overflow"));
        };
        if end > self.len {
            return Err(DevErr::Shape("ak3_mem::download_range_into_on: out of bounds"));
        }
        if self.c == Class::Secret {
            SECRET_D2H.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            note_secret_site(std::panic::Location::caller());
        }
        let n = Self::bytes(out.len())?;
        note_d2h_at(n, std::panic::Location::caller());
        if n == 0 {
            return Ok(());
        }
        let pinned = (n >= (1 << 20) && crate::gpu_ntt::xfer_pinned()) as i32;
        if pinned != 0 && !s.is_main() {
            s.sync("ak3_mem::download_on pre")?;
        }
        // SAFETY: `[start..end]` in block; `s` synced before pinned or inside `k2_d2h_by`.
        let src = unsafe { (self.p as *const T).add(start) as *const c_void };
        let rc = unsafe { ffi::zkml_1to1_k2_d2h_by(out.as_mut_ptr() as *mut c_void, src, n, s.raw(), pinned) };
        if rc != 0 {
            return Err(DevErr::Cuda { rc, at: "ak3_mem::download_on" });
        }
        Ok(())
    }

    /// Frees a block whose stream `s` has already been synchronized.
    pub(crate) fn drop_synced(self, scrubbed: bool) {
        #[cfg(test)]
        let _iso = pool_iso::entry();
        if let Ok(b) = Self::bytes(self.len.max(1)) {
            LIVE.fetch_sub(b, Ordering::Relaxed);
        }
        let p = self.p;
        let s = self.s.raw();
        std::mem::forget(self);
        // SAFETY: `p` came from `zkml_1to1_k2_malloc`; stream already synced.
        if scrubbed {
            let _ = unsafe { ffi::zkml_1to1_k2_free_scrubbed(p, s) };
        } else {
            let _ = unsafe { ffi::zkml_1to1_k2_free(p) };
        }
    }

    pub fn class(&self) -> Class {
        self.c
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn ptr(&self) -> *const u64 {
        self.p as *const u64
    }
    pub fn ptr_mut(&mut self) -> *mut u64 {
        self.p as *mut u64
    }
    /// No-op: the class is fixed at alloc, so a Secret block is never pooled
    /// as Work and a pooled block never changes class (K2 parity).
    pub(crate) fn set_class(&mut self, _class: Class) {}
    /// K2 parity for `into_block().into_raw()`.
    pub(crate) fn into_block(self) -> Self {
        self
    }
    /// The block, never freed by this buffer (still counted live).
    pub(crate) fn into_raw(self) -> RawBlock {
        let r = RawBlock { p: self.p, bytes: Self::bytes(self.len.max(1)).unwrap_or(0) };
        std::mem::forget(self);
        r
    }
}

impl<T: Word> Drop for DevBuf<T> {
    fn drop(&mut self) {
        #[cfg(test)]
        let _iso = pool_iso::entry();
        let Ok(b) = Self::bytes(self.len.max(1)) else { return };
        LIVE.fetch_sub(b, Ordering::Relaxed);
        // Stream order covers work still queued on `s`: no sync before reuse.
        // Secret blocks are never pooled (AK3 scrubs them before this drop).
        if self.c == Class::Work && pooled_ok(b) {
            POOLED.fetch_add(b, Ordering::Relaxed);
            POOL.lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .entry((self.c, b, self.s.0))
                .or_default()
                .push(self.p as usize);
            return;
        }
        // Work queued on `s` may still read this block.
        let _ = self.s.sync("ak3_mem::drop sync");
        // SAFETY: `p` came from `zkml_1to1_k2_malloc` and is freed once.
        let _ = unsafe { ffi::zkml_1to1_k2_free(self.p) };
    }
}

/// Room in the Work pool for `b` more bytes, under its cap and the sum cap.
fn pooled_ok(b: usize) -> bool {
    let Ok(c) = pool_cfg() else { return false };
    POOLED.load(Ordering::Relaxed) + b <= c.work as usize && sum_room(b, c.sum)
}

/// Addresses in the Work pool (tests).
#[cfg(test)]
pub(crate) fn work_pool_addrs() -> Vec<usize> {
    let g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().map_or(Vec::new(), |m| m.values().flatten().copied().collect())
}
