//! R-12 (a): the one `Secret` slab (spec section 5).
//!
//! Made at setup (`setup_planned`), before proving, at the high-water mark
//! of the R-12 (g) plan (`model::slab`), which sums the R-3 workspaces of
//! the slab users; `ZKML_1TO1_SLAB_BYTES` overrides the size for tests
//! only. After setup no allocation or release calls `cudaMalloc`,
//! `cudaFree` or a host sync. Space comes back only in LIFO regions:
//! `mark()` and `release_to(mark, s)`. Dropping a slab buffer makes no CUDA
//! call (R-13): it hands its writer and reader streams to the slab.
//! `release_to` first makes `s` wait for each of those streams, then
//! enqueues one `cudaMemsetAsync` scrub of the range (0xA5 poison in gate
//! mode) and records an event on `s`. A later allocation that overlaps a
//! scrubbed range makes its own stream wait on that event. A `release_to`
//! below a live buffer is refused, so no live buffer can see the scrub.
//! `alloc` and `release_to` refuse a capturing stream (R-12 (f)).
//!
//! Faults: each refusal (below a live buffer, a stale mark, a capture)
//! counts; under `OverPlan::Fault` (v1) so does a request past the plan,
//! and so does a v1 run with no slab (`require_v1`).
//! `verdict()` is an error after any fault since setup, and the prover
//! turns it into a proof failure.
//!
//! The slab is outside the arena counters (`in_use`, `peak`): it is one fixed
//! block, and `bound_cap` sees it through the free VRAM it reads.
//!
//! Exit line: `[1TO1-SLAB] cap= plan= peak= max_req= allocs= releases=
//! refused= capture_refused= over_plan= over_plan_fault= no_slab= waits=
//! scrub_bytes= poison_seen= live_at_exit= hw_ok=`, at process exit, if the
//! slab was made.

use super::{Stream, enter, lock, on_worker};
use crate::gpu1to1::core::{DevErr, DevResult};
use crate::gpu1to1::k2_ffi as ffi;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The u64 a gate-mode scrub leaves (byte 0xA5); a download that holds it
/// counts `poison_seen` (a real field value equals it with chance 2^-64).
pub(crate) const POISON_WORD: u64 = 0xA5A5_A5A5_A5A5_A5A5;
const POISON: i32 = 0xA5;
/// Sub-allocation alignment (the `cudaMalloc` guarantee).
pub const ALIGN: usize = crate::gpu1to1::model::slab::ALIGN;

static NEXT_SLAB: AtomicU64 = AtomicU64::new(1);
static NEXT_BUF: AtomicU64 = AtomicU64::new(1);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static RELEASES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static SCRUB_BYTES: AtomicU64 = AtomicU64::new(0);
static POISON_SEEN: AtomicU64 = AtomicU64::new(0);
static CAPTURE_REFUSED: AtomicU64 = AtomicU64::new(0);
static OVER_PLAN: AtomicU64 = AtomicU64::new(0);
static OVER_PLAN_FAULT: AtomicU64 = AtomicU64::new(0);
static MAX_REQ: AtomicU64 = AtomicU64::new(0);
static NO_SLAB: AtomicU64 = AtomicU64::new(0);
/// Faults (refused + capture_refused + over_plan_fault + no_slab) at the
/// last setup.
static FAULT_BASE: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) static TEST_POISON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Mutant switch of the device tests: `release_to` skips the reader waits.
#[cfg(test)]
pub(crate) static TEST_SKIP_READER_WAIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Mutant switch of the device tests: `release_to` skips the writer waits.
#[cfg(test)]
pub(crate) static TEST_SKIP_WRITER_WAIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Mutant switch of the device tests: `alloc` skips its waits.
#[cfg(test)]
pub(crate) static TEST_SKIP_REUSE_WAIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The scrub value is the poison in gate mode (and in the device tests).
fn poison() -> bool {
    #[cfg(test)]
    if TEST_POISON.load(Ordering::Relaxed) {
        return true;
    }
    crate::gpu1to1::flags::gate_mode()
}

/// What a request past the plan is. The port keeps its block path (same
/// bytes), so `Fallback` only counts it; v1 sizes every Secret buffer in
/// the plan (R-10), so under `Fault` it fails the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverPlan {
    Fallback,
    Fault,
}

/// A point of the LIFO stack, from `mark()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    top: usize,
    slab: u64,
}

impl Mark {
    pub fn offset(self) -> usize {
        self.top
    }
}

/// One slab sub-allocation; `SecretBuf` owns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub(crate) ptr: usize,
    pub(crate) off: usize,
    pub(crate) end: usize,
    pub(crate) id: u64,
}

/// `[off, end)` with an event: `ev` done means the range's work is done.
#[derive(Clone, Copy)]
struct Span {
    off: usize,
    end: usize,
    ev: usize,
}

impl Span {
    fn overlaps(&self, off: usize, end: usize) -> bool {
        self.off < end && off < self.end
    }
}

struct Slab {
    id: u64,
    base: usize,
    cap: usize,
    /// The plan's high-water mark (equals `cap` without the test override).
    plan: usize,
    over: OverPlan,
    top: usize,
    peak: usize,
    /// Live buffers: (off, end, buf id).
    live: Vec<(usize, usize, u64)>,
    /// Dropped buffers: (off, end, reader streams, writer stream).
    retired: Vec<(usize, usize, Vec<usize>, usize)>,
    /// Scrubbed ranges: the scrub is done when `ev` completes.
    pending: Vec<Span>,
    free_events: Vec<usize>,
}

// SAFETY: the raw pointers are device addresses and event handles, used only
// on the owner thread (every entry refuses rayon workers).
unsafe impl Send for Slab {}

static SLAB: Mutex<Option<Slab>> = Mutex::new(None);

fn cuda(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 {
        let _ = ffi::clear_error();
        Err(DevErr::Cuda { rc, at })
    } else {
        Ok(())
    }
}

fn owner(at: &'static str) -> DevResult<()> {
    enter();
    if on_worker() { Err(DevErr::Shape(at)) } else { Ok(()) }
}

impl Slab {
    fn event(&mut self) -> DevResult<usize> {
        if let Some(e) = self.free_events.pop() {
            return Ok(e);
        }
        let mut e: *mut c_void = std::ptr::null_mut();
        // SAFETY: `e` is a valid out pointer.
        cuda(unsafe { ffi::zkml_1to1_k2_event_create(&mut e) }, "k2::slab event")?;
        Ok(e as usize)
    }

    /// `s` waits on `ev` (device side only).
    fn wait(s: Stream, ev: usize) -> DevResult<()> {
        WAITS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ev` is an event of this slab, recorded at least once.
        cuda(unsafe { ffi::zkml_1to1_k2_wait_event(s.raw(), ev as *mut c_void) }, "k2::slab wait")
    }
}

/// Makes the slab: one `cudaMalloc` of `bytes` (rounded up to `ALIGN`),
/// zeroed. Setup only. A slab already made is kept if it is at least
/// `bytes`. The plan size is `bytes` (tests call this directly).
pub fn setup(bytes: usize) -> DevResult<()> {
    setup_sized(bytes, bytes, OverPlan::Fallback)
}

fn setup_sized(bytes: usize, plan: usize, over: OverPlan) -> DevResult<()> {
    owner("k2::slab::setup on a rayon worker")?;
    let bytes = bytes.checked_next_multiple_of(ALIGN).ok_or(DevErr::Shape("k2::slab: size overflows"))?;
    let mut g = lock(&SLAB);
    if let Some(s) = g.as_mut() {
        if s.cap < bytes {
            return Err(DevErr::OverCap { bytes, cap: s.cap });
        }
        s.over = over;
        return Ok(());
    }
    if bytes == 0 {
        return Err(DevErr::Shape("k2::slab: zero size"));
    }
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out pointer.
    let rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, bytes) };
    if rc != 0 || p.is_null() {
        let _ = ffi::clear_error();
        return Err(DevErr::Alloc { bytes, rc });
    }
    // SAFETY: `p` holds `bytes`; setup may sync (outside the hot path).
    let rc = unsafe { ffi::zkml_1to1_k2_memset(p, 0, bytes, Stream::main().raw()) };
    if rc != 0 {
        // SAFETY: `p` was made above.
        let _ = unsafe { ffi::zkml_1to1_k2_free(p) };
        let _ = ffi::clear_error();
        return Err(DevErr::Cuda { rc, at: "k2::slab::setup zero" });
    }
    let id = NEXT_SLAB.fetch_add(1, Ordering::Relaxed);
    FAULT_BASE.store(faults(), Ordering::Relaxed);
    *g = Some(Slab {
        id,
        base: p as usize,
        cap: bytes,
        plan,
        over,
        top: 0,
        peak: 0,
        live: Vec::new(),
        retired: Vec::new(),
        pending: Vec::new(),
        free_events: Vec::new(),
    });
    Ok(())
}

/// R-12 (a), (g), R-10: the slab at the plan's high-water mark `plan`,
/// before proving. Refused (no slab made) when the plan is past the free
/// device memory less `VRAM_RESERVE` or past `cap_bytes()`. The test
/// override `ZKML_1TO1_SLAB_BYTES` replaces the size, not the check.
/// The port's form: a request past the plan falls back (`OverPlan`).
pub fn setup_planned(plan: usize) -> Result<usize, String> {
    setup_planned_as(plan, OverPlan::Fallback)
}

/// `setup_planned` with the over-plan rule given; v1 passes `Fault`.
pub fn setup_planned_as(plan: usize, over: OverPlan) -> Result<usize, String> {
    let mut free = 0usize;
    // SAFETY: `free` is a valid out pointer.
    if unsafe { ffi::zkml_1to1_k2_mem_free(&mut free) } != 0 {
        let _ = ffi::clear_error();
        return Err("[1TO1-SLAB-PLAN] refused: free device memory unknown".into());
    }
    let room = free.saturating_sub(super::VRAM_RESERVE).min(super::cap_bytes());
    if plan > room {
        return Err(format!(
            "[1TO1-SLAB-PLAN] refused: plan {plan} B is past the room {room} B \
             (free {free} B less the reserve, capped by the arena cap)"
        ));
    }
    let bytes = crate::gpu1to1::flags::slab_bytes().unwrap_or(plan);
    setup_sized(bytes, plan, over).map_err(|e| format!("[1TO1-SLAB-PLAN] setup failed: {e:?}"))?;
    Ok(bytes)
}

/// The slab under `ZKML_1TO1_SLAB`, if setup made it. `false`: the
/// per-buffer path. No slab is made here (R-12 (a): setup only).
pub fn ensure() -> bool {
    crate::gpu1to1::flags::slab_on() && is_setup()
}

/// True if allocations of `sizes` (in order) fit above the current top.
/// `false` counts `over_plan` (and a fault under `OverPlan::Fault`): the
/// caller takes its per-buffer path.
pub fn fits(sizes: &[usize]) -> bool {
    let g = lock(&SLAB);
    let Some(sl) = g.as_ref() else { return false };
    let mut top = sl.top;
    for &b in sizes {
        MAX_REQ.fetch_max(b as u64, Ordering::Relaxed);
        match crate::gpu1to1::model::slab::rounded(b).and_then(|r| top.checked_add(r)) {
            Some(t) if t <= sl.cap => top = t,
            _ => {
                OVER_PLAN.fetch_add(1, Ordering::Relaxed);
                if sl.over == OverPlan::Fault {
                    OVER_PLAN_FAULT.fetch_add(1, Ordering::Relaxed);
                }
                return false;
            }
        }
    }
    true
}

fn faults() -> u64 {
    REFUSED.load(Ordering::Relaxed)
        + CAPTURE_REFUSED.load(Ordering::Relaxed)
        + OVER_PLAN_FAULT.load(Ordering::Relaxed)
        + NO_SLAB.load(Ordering::Relaxed)
}

/// R-12 (a): a v1 run proves only on a slab set up under `OverPlan::Fault`
/// with the slab flag on. Else it counts `no_slab` (a fault, so `verdict`
/// fails even with no slab) and the run must stop before its first commit.
pub fn require_v1() -> DevResult<()> {
    let ok = crate::gpu1to1::flags::slab_on() && lock(&SLAB).as_ref().is_some_and(|s| s.over == OverPlan::Fault);
    if ok {
        return Ok(());
    }
    NO_SLAB.fetch_add(1, Ordering::Relaxed);
    Err(DevErr::Shape("k2::slab: a v1 run with no v1 slab"))
}

/// v1 runs refused for want of a slab (`require_v1`).
pub fn no_slab() -> u64 {
    NO_SLAB.load(Ordering::Relaxed)
}

/// An error after any fault since setup; the prover fails the
/// proof on it, before the proof file is written.
pub fn verdict() -> Result<(), String> {
    let n = faults().saturating_sub(FAULT_BASE.load(Ordering::Relaxed));
    if n == 0 {
        return Ok(());
    }
    let (r, c) = (REFUSED.load(Ordering::Relaxed), CAPTURE_REFUSED.load(Ordering::Relaxed));
    let (o, ns) = (OVER_PLAN_FAULT.load(Ordering::Relaxed), NO_SLAB.load(Ordering::Relaxed));
    Err(format!(
        "[1TO1-SLAB] proof refused: {n} slab fault(s) (refused={r} capture_refused={c} \
         over_plan_fault={o} no_slab={ns})"
    ))
}

pub fn is_setup() -> bool {
    lock(&SLAB).is_some()
}

/// (cap, top, peak) in bytes; `None` before setup.
pub fn usage() -> Option<(usize, usize, usize)> {
    lock(&SLAB).as_ref().map(|s| (s.cap, s.top, s.peak))
}

/// The plan size of the slab; `None` before setup.
pub fn plan_bytes() -> Option<usize> {
    lock(&SLAB).as_ref().map(|s| s.plan)
}

/// The current top of the LIFO stack.
pub fn mark() -> DevResult<Mark> {
    let g = lock(&SLAB);
    let s = g.as_ref().ok_or(DevErr::Shape("k2::slab: not set up"))?;
    Ok(Mark { top: s.top, slab: s.id })
}

/// A sub-allocation of `bytes` on `s`: `s` waits for the scrub of every
/// released range it overlaps. Past the cap: `OverCap` (no driver call).
pub(crate) fn alloc(bytes: usize, s: Stream) -> DevResult<Range> {
    refuse_capture(s, "k2::slab::alloc inside a capture")?;
    owner("k2::slab::alloc on a rayon worker")?;
    let mut g = lock(&SLAB);
    let sl = g.as_mut().ok_or(DevErr::Shape("k2::slab: not set up"))?;
    let off = sl.top;
    let len = bytes.max(1).checked_next_multiple_of(ALIGN).ok_or(DevErr::Shape("k2::slab: size overflows"))?;
    MAX_REQ.fetch_max(bytes as u64, Ordering::Relaxed);
    let end = off.checked_add(len).filter(|&e| e <= sl.cap).ok_or(DevErr::OverCap { bytes, cap: sl.cap })?;
    #[cfg(test)]
    let skip = TEST_SKIP_REUSE_WAIT.load(Ordering::Relaxed);
    #[cfg(not(test))]
    let skip = false;
    for sp in sl.pending.iter().filter(|p| !skip && p.overlaps(off, end)) {
        Slab::wait(s, sp.ev)?;
    }
    let id = NEXT_BUF.fetch_add(1, Ordering::Relaxed);
    sl.top = end;
    sl.peak = sl.peak.max(end);
    sl.live.push((off, end, id));
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    Ok(Range { ptr: sl.base + off, off, end, id })
}

/// A dropped buffer leaves the live list; its `readers` and `writer` are
/// waited for by the `release_to` that scrubs it. No CUDA call, so it is
/// safe on any thread.
pub(crate) fn retire(r: Range, readers: Vec<usize>, writer: usize) {
    if let Some(sl) = lock(&SLAB).as_mut() {
        sl.live.retain(|&(_, _, id)| id != r.id);
        sl.retired.push((r.off, r.end, readers, writer));
    }
}

/// True if `s` is capturing (a graph); `release_to` and `alloc` refuse it.
pub(crate) fn capturing(s: Stream) -> DevResult<bool> {
    let mut c = 0i32;
    // SAFETY: `c` is a valid out pointer.
    cuda(unsafe { ffi::zkml_1to1_k2_is_capturing(s.raw(), &mut c) }, "k2::slab capture query")?;
    Ok(c != 0)
}

/// Releases `[mark, top)` on `s`: `s` waits for the writer and readers of
/// every buffer retired there, then one `cudaMemsetAsync` scrub, then an
/// event. Refused (nothing released) while a buffer above `mark` is still
/// live.
pub fn release_to(mark: Mark, s: Stream) -> DevResult<()> {
    refuse_capture(s, "k2::slab::release_to inside a capture")?;
    owner("k2::slab::release_to on a rayon worker")?;
    let mut g = lock(&SLAB);
    let sl = g.as_mut().ok_or(DevErr::Shape("k2::slab: not set up"))?;
    if mark.slab != sl.id || mark.top > sl.top {
        REFUSED.fetch_add(1, Ordering::Relaxed);
        return Err(DevErr::Shape("k2::slab: stale mark"));
    }
    let (off, end) = (mark.top, sl.top);
    if off == end {
        return Ok(());
    }
    if sl.live.iter().any(|&(_, e, _)| e > off) {
        REFUSED.fetch_add(1, Ordering::Relaxed);
        return Err(DevErr::Shape("k2::slab: release_to below a live buffer"));
    }
    // Writers and readers of the released buffers, then older scrubs.
    #[cfg(test)]
    let (skip_r, skip_w) =
        (TEST_SKIP_READER_WAIT.load(Ordering::Relaxed), TEST_SKIP_WRITER_WAIT.load(Ordering::Relaxed));
    #[cfg(not(test))]
    let (skip_r, skip_w) = (false, false);
    let mut streams: Vec<usize> = Vec::new();
    for (_, _, rd, w) in sl.retired.iter().filter(|r| r.0 < end && off < r.1) {
        let rd = rd.iter().filter(|_| !skip_r);
        for &t in rd.chain(Some(w).filter(|_| !skip_w)) {
            if t != s.as_usize() && !streams.contains(&t) {
                streams.push(t);
            }
        }
    }
    for t in streams {
        WAITS.fetch_add(1, Ordering::Relaxed);
        s.wait_for(Stream::from_raw_usize(t))?;
    }
    for sp in sl.pending.iter().filter(|p| p.overlaps(off, end)) {
        Slab::wait(s, sp.ev)?;
    }
    let v = if poison() { POISON } else { 0 };
    // SAFETY: `[off, end)` lies in the slab; no live buffer is in it.
    cuda(
        unsafe { ffi::zkml_1to1_k2_memset_async((sl.base + off) as *mut c_void, v, end - off, s.raw()) },
        "k2::slab scrub",
    )?;
    let ev = sl.event()?;
    // SAFETY: `ev` is an event of this slab.
    if let Err(e) = cuda(unsafe { ffi::zkml_1to1_k2_event_record(ev as *mut c_void, s.raw()) }, "k2::slab record") {
        sl.free_events.push(ev);
        return Err(e);
    }
    SCRUB_BYTES.fetch_add((end - off) as u64, Ordering::Relaxed);
    RELEASES.fetch_add(1, Ordering::Relaxed);
    // `ev` follows every span it waited for: spans inside the range retire.
    let inside = |p: &Span| p.off >= off && p.end <= end;
    let mut freed = Vec::new();
    sl.retired.retain(|r| !(r.0 < end && off < r.1));
    sl.pending.retain(|p| {
        let keep = !inside(p);
        if !keep {
            freed.push(p.ev);
        }
        keep
    });
    sl.free_events.extend(freed);
    sl.pending.push(Span { off, end, ev });
    sl.top = off;
    Ok(())
}

/// A LIFO region on stream `s`: `close` (or drop) releases it to its mark.
pub struct Region {
    mark: Mark,
    s: Stream,
    open: bool,
}

impl Region {
    pub fn open(s: Stream) -> DevResult<Region> {
        Ok(Region { mark: mark()?, s, open: true })
    }
    pub fn stream(&self) -> Stream {
        self.s
    }
    pub fn mark(&self) -> Mark {
        self.mark
    }
    pub fn close(mut self) -> DevResult<()> {
        self.open = false;
        release_to(self.mark, self.s)
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if self.open && release_to(self.mark, self.s).is_err() {
            super::count_mismatched("slab.region_drop");
        }
    }
}

pub(crate) fn count_poison_seen(n: u64) {
    if n > 0 {
        POISON_SEEN.fetch_add(n, Ordering::Relaxed);
        super::secret::note_event_pub("poison_seen", "download");
    }
}

/// (allocs, releases, refused, waits, scrub_bytes, poison_seen).
pub fn counts() -> (u64, u64, u64, u64, u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        RELEASES.load(Ordering::Relaxed),
        REFUSED.load(Ordering::Relaxed),
        WAITS.load(Ordering::Relaxed),
        SCRUB_BYTES.load(Ordering::Relaxed),
        POISON_SEEN.load(Ordering::Relaxed),
    )
}

/// (capture_refused, over_plan, max_req); `over_plan_fault()` is apart.
pub fn counts2() -> (u64, u64, u64) {
    (CAPTURE_REFUSED.load(Ordering::Relaxed), OVER_PLAN.load(Ordering::Relaxed), MAX_REQ.load(Ordering::Relaxed))
}

/// Over-plan requests counted as faults (`OverPlan::Fault`).
pub fn over_plan_fault() -> u64 {
    OVER_PLAN_FAULT.load(Ordering::Relaxed)
}

/// R-11, R-12 (f): a K2 entry refuses a capturing stream before any other
/// CUDA call; the refusal is a fault.
pub(crate) fn refuse_capture(s: Stream, at: &'static str) -> DevResult<()> {
    // Stream 0 cannot capture; a rayon worker makes no CUDA call (R-8).
    if s.is_main() || on_worker() {
        return Ok(());
    }
    if capturing(s)? {
        CAPTURE_REFUSED.fetch_add(1, Ordering::Relaxed);
        return Err(DevErr::Shape(at));
    }
    Ok(())
}

/// At exit: sync, zero the whole slab, free it, print the line.
pub(crate) fn teardown() {
    let Some(sl) = lock(&SLAB).take() else { return };
    // SAFETY: teardown runs once, on the owner thread, after all work.
    unsafe {
        let _ = ffi::zkml_1to1_k2_device_sync();
        let _ = ffi::zkml_1to1_k2_memset(sl.base as *mut c_void, 0, sl.cap, Stream::main().raw());
        let _ = ffi::zkml_1to1_k2_free(sl.base as *mut c_void);
        for sp in sl.pending.iter() {
            let _ = ffi::zkml_1to1_k2_event_destroy(sp.ev as *mut c_void);
        }
        for &e in &sl.free_events {
            let _ = ffi::zkml_1to1_k2_event_destroy(e as *mut c_void);
        }
    }
    let _ = ffi::clear_error();
    let (a, r, f, w, b, p) = counts();
    let (c, o, m) = counts2();
    let (opf, ns) = (over_plan_fault(), no_slab());
    eprintln!(
        "[1TO1-SLAB] cap={} plan={} peak={} max_req={m} allocs={a} releases={r} refused={f} \
         capture_refused={c} over_plan={o} over_plan_fault={opf} no_slab={ns} waits={w} \
         scrub_bytes={b} poison_seen={p} live_at_exit={} hw_ok={}",
        sl.cap,
        sl.plan,
        sl.peak,
        sl.live.len(),
        u8::from(sl.peak <= sl.plan)
    );
}

/// Tests: frees the slab so the next test sets up a fresh one.
#[cfg(test)]
pub(crate) fn teardown_for_tests() {
    teardown();
}
