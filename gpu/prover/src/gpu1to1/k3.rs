//! K3: sum-check engine.
//!
//! `Mailbox`, `fs2`, `fs3`; the degree-2, degree-3, batched and stacked
//! engines with their host resume; the eq, fold, MLE and restrict helpers;
//! hooks H1, H2 (`hook_prove_ext`), H3 (`hook_zc_tail`), and the batched and
//! resident hooks `hook_batch`, `hook_sumcheck_resident`,
//! `hook_sumcheck3_resident`.

use crate::gpu1to1::core::{B, DevElem, DevErr, DevResult, E, EXT_D, S, TwinProbe, e_limbs};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k3_ffi as ffi;
use crate::gpu1to1::mirror::DevView;
use crate::sumcheck_ext::{StackedRow, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::Zero;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::time::{Duration, Instant};

/// Census keys of K3. An engine records a mid-run fallback on its own key.
pub const KEYS: &[&str] = &[
    "sub.1to1.k3.sc2",
    "sub.1to1.k3.sc3",
    "sub.1to1.k3.zc_tail",
    "sub.1to1.k3.batch",
    "sub.1to1.k3.res2",
    "sub.1to1.k3.res3",
];

const P: u64 = 0xFFFF_FFFF_0000_0001;
const MB_WORDS: usize = ffi::MB_WORDS;
/// Posted words of 3 E (degree-2 round, degree-3 finals) and of 2 E (finals).
const W3: usize = 3 * EXT_D;
const W2: usize = 2 * EXT_D;
const WAIT_LIMIT: Duration = Duration::from_secs(10);
/// A level of at most this many elements runs in the resident tail (step 12).
const TAIL_LIM: usize = 1 << 12;

/// Mapped pinned host words plus a sequence number. Layout
/// `[seq, w0..w(words-1), err]`.
pub struct Mailbox {
    host: *mut u64,
    dev: *mut u64,
    words: usize,
    next: Cell<u64>,
}

impl Mailbox {
    pub fn new(words: usize) -> DevResult<Self> {
        let total = words.checked_add(2).ok_or(DevErr::Shape("k3: mailbox size"))?;
        let (mut h, mut d): (*mut u64, *mut u64) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: valid out pointers; the entry allocates `total` u64.
        let rc = unsafe { ffi::zkml_1to1_k3_mailbox_alloc(total, &mut h, &mut d) };
        if rc != 0 || h.is_null() || d.is_null() {
            return Err(DevErr::Alloc { bytes: total * 8, rc });
        }
        Ok(Mailbox { host: h, dev: d, words, next: Cell::new(0) })
    }
    pub fn dev_ptr(&self) -> *mut u64 {
        self.dev
    }
    /// Spin, query, timeout (10 s, `DevErr::Timeout`).
    pub fn wait(&self, seq: u64) -> DevResult<&[u64]> {
        self.spin(seq, WAIT_LIMIT)?;
        // SAFETY: `host` holds `words + 2` u64; the post of `seq` is complete.
        Ok(unsafe { std::slice::from_raw_parts(self.host.add(1), self.words) })
    }

    fn next_seq(&self) -> u64 {
        let s = self.next.get().wrapping_add(1);
        self.next.set(s);
        s
    }

    fn spin(&self, seq: u64, limit: Duration) -> DevResult<()> {
        let t0 = Instant::now();
        let mut spins: u32 = 0;
        // SAFETY: `host` is live mapped memory the device writes.
        let start = unsafe { std::ptr::read_volatile(self.host) };
        loop {
            // SAFETY: as above.
            let v = unsafe { std::ptr::read_volatile(self.host) };
            if v != seq && v != start {
                return Err(DevErr::Cuda { rc: -10, at: "mailbox: no post" });
            }
            if v == seq {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                // SAFETY: the err word is at `1 + words`, inside the block.
                let err = unsafe { std::ptr::read_volatile(self.host.add(1 + self.words)) };
                if err != 0 {
                    return Err(DevErr::Cuda { rc: -20, at: "k3 mailbox: device error word" });
                }
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if spins % 4096 == 0 {
                if t0.elapsed() >= limit {
                    // A hung per-round kernel still blocks the cudaFree of its buffers.
                    return Err(DevErr::Timeout { at: "k3 mailbox" });
                }
                // SAFETY: the main stream handle.
                let rc = unsafe { ffi::zkml_1to1_k3_stream_query(Stream::main().raw()) };
                if rc == 0 {
                    // SAFETY: as above.
                    if unsafe { std::ptr::read_volatile(self.host) } == seq {
                        continue;
                    }
                    return Err(DevErr::Cuda { rc: -10, at: "mailbox: no post" });
                }
                if rc != ffi::NOT_READY {
                    return Err(DevErr::Cuda { rc, at: "k3 mailbox: stream" });
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Host to device: write `w`, then the next seq; returns that seq.
    fn send(&self, w: &[u64]) -> u64 {
        let seq = self.next_seq();
        for (i, x) in w.iter().enumerate().take(self.words) {
            // SAFETY: `i < words`, inside the block.
            unsafe { std::ptr::write_volatile(self.host.add(1 + i), *x) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: word 0 of the block.
        unsafe { std::ptr::write_volatile(self.host, seq) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        seq
    }

    /// Sets the last word (the abort word of a command block).
    fn abort(&self) {
        // SAFETY: `1 + words` is inside the block.
        unsafe { std::ptr::write_volatile(self.host.add(1 + self.words), 1) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// The first `N` words after a completed post.
    fn read<const N: usize>(&self) -> [u64; N] {
        let mut w = [0u64; N];
        for (i, x) in w.iter_mut().enumerate().take(self.words) {
            // SAFETY: `i < words`, inside the block.
            *x = unsafe { std::ptr::read_volatile(self.host.add(1 + i)) };
        }
        w
    }
}

impl Drop for Mailbox {
    fn drop(&mut self) {
        // SAFETY: `host` came from `zkml_1to1_k3_mailbox_alloc`.
        let _ = unsafe { ffi::zkml_1to1_k3_mailbox_free(self.host) };
    }
}

/// A mailbox and a zeroed round scratch, reused on this thread. An engine that
/// fails drops its context, so a dirty counter is never reused.
struct Ctx {
    mb: Mailbox,
    /// Command block of the resident tail: `[cseq, r (EXT_D words), post_seq, abort]`.
    cmd: Mailbox,
    scratch: DevBuf<u64>,
}

thread_local! {
    static CTX: RefCell<Option<Ctx>> = const { RefCell::new(None) };
}

fn take_ctx() -> DevResult<Ctx> {
    if let Some(c) = CTX.with(|c| c.borrow_mut().take()) {
        return Ok(c);
    }
    Ok(Ctx {
        mb: Mailbox::new(MB_WORDS)?,
        cmd: Mailbox::new(EXT_D + 1)?,
        scratch: DevBuf::zeroed(ffi::SCRATCH_WORDS, Class::Work)?,
    })
}

fn put_ctx(c: Ctx) {
    CTX.with(|s| *s.borrow_mut() = Some(c));
}

/// One thread at a time runs K3 work on stream 0, so no call queues
/// behind another thread's live resident tail. Holder's thread id, 0 = free.
static LEASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NEXT_TID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
thread_local! {
    static TID: u64 = NEXT_TID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Held for one engine run or helper call; nested on one thread is free.
struct Lease {
    held: bool,
}

/// `Err` at once (the caller's host path) when another thread holds stream 0.
fn lease() -> DevResult<Lease> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let me = TID.with(|t| *t);
    match LEASE.compare_exchange(0, me, AcqRel, Acquire) {
        Ok(_) => Ok(Lease { held: true }),
        Err(o) if o == me => Ok(Lease { held: false }),
        Err(_) => Err(DevErr::Shape("k3: another thread's K3 run holds stream 0")),
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.held {
            LEASE.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

// ---- fault injection (cfg(test)) ----------------------------------------

/// A forced device failure. Step 0 is the round-0 message, step `i` in `1..n`
/// the fold+round `i`, step `n` the finals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Fault {
    Upload,
    Launch(usize),
    NoPost(usize),
    Timeout(usize),
    /// A real pending CUDA error before the first transcript write (gk_test).
    CudaErr,
    /// Stacked round 0: the twin's message launch, its post, its fold.
    StackedMsg,
    StackedNoPost,
    StackedFold,
}

#[cfg(test)]
thread_local! {
    static FAULT: Cell<Option<Fault>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_fault(f: Option<Fault>) {
    FAULT.with(|c| c.set(f));
}

#[inline]
fn fault(f: Fault) -> bool {
    #[cfg(test)]
    if FAULT.with(|c| c.get()) == Some(f) {
        return true;
    }
    let _ = f;
    false
}

/// The round closure: absorb `msg` and return the challenge, as the pin loop.
pub type Fs2<'a> = &'a mut dyn FnMut(&[E; 3]) -> E;
pub type Fs3<'a> = &'a mut dyn FnMut(&[E; 4]) -> E;

/// Degree 2: `absorb_ext`, then `challenge_goldilocks2`.
pub fn fs2(t: &mut Transcript) -> impl FnMut(&[E; 3]) -> E + '_ {
    move |m: &[E; 3]| {
        zkml_reduction::sumcheck_form_b::absorb_round3(t, m);
        crate::goldilocks::challenge_goldilocks2(t)
    }
}

/// Degree 3: `absorb_ext4`, then `challenge_goldilocks2`.
pub fn fs3(t: &mut Transcript) -> impl FnMut(&[E; 4]) -> E + '_ {
    move |m: &[E; 4]| {
        zkml_reduction::sumcheck_form_b::absorb_round4(t, m);
        crate::goldilocks::challenge_goldilocks2(t)
    }
}

/// An operand: a host slice the engine uploads, or a device view with an
/// optional host copy (the resume source).
pub enum Src<'a, T: DevElem> {
    Host(&'a [T]),
    Dev { dev: DevView<T>, host: Option<&'a [T]> },
}

pub struct Sc2 {
    pub claimed_sum: E,
    pub proof: SumcheckExtProof,
    pub point: Vec<E>,
    pub f_final: E,
    pub g_final: E,
}

pub struct Sc3 {
    pub claimed_sum: E,
    pub proof: Sumcheck3ExtProof,
    pub point: Vec<E>,
    pub finals: [E; 3],
}

/// == `sumcheck_ext::prove_ext`, round polys at X = 0, 1, 2.
pub fn prove2(f: Src<'_, E>, g: Src<'_, E>, fs: Fs2<'_>) -> DevResult<Sc2> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc2");
    crate::profile::timed("sub.1to1.k3.sc2", || prove2_inner(f, g, fs, &mut p))
}

/// Base operands lifted on the device; == `sumcheck_ext::prove`.
pub fn prove2_base(f: Src<'_, B>, g: Src<'_, B>, fs: Fs2<'_>) -> DevResult<(B, Sc2)> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc2");
    crate::profile::timed("sub.1to1.k3.sc2", || prove2_base_inner(f, g, fs, &mut p))
}

fn prove2_inner(f: Src<'_, E>, g: Src<'_, E>, fs: Fs2<'_>, p: &mut TwinProbe) -> DevResult<Sc2> {
    if src_len(&f) == 1 && src_len(&g) == 1 {
        // n = 0: no rounds, sum f[0] g[0] (prove_ext :1033).
        return match (host_of(&f).and_then(|h| h.first()), host_of(&g).and_then(|h| h.first())) {
            (Some(&a), Some(&b)) => Ok(Sc2 {
                claimed_sum: a * b,
                proof: SumcheckExtProof { round_polys: Vec::new() },
                point: Vec::new(),
                f_final: a,
                g_final: b,
            }),
            _ => Err(DevErr::Shape("k3: n = 0 on a device-only operand")),
        };
    }
    let o = run2(&f, &g, fs, p)?;
    Ok(Sc2 {
        claimed_sum: o.rps[0][0] + o.rps[0][1],
        proof: SumcheckExtProof { round_polys: o.rps },
        point: o.point,
        f_final: o.ff,
        g_final: o.gf,
    })
}

fn prove2_base_inner(f: Src<'_, B>, g: Src<'_, B>, fs: Fs2<'_>, p: &mut TwinProbe) -> DevResult<(B, Sc2)> {
    if src_len(&f) < 2 {
        // The pin panics at n = 0; the host path keeps that.
        return Err(DevErr::Shape("k3: prove2_base needs n >= 1"));
    }
    let o = run2(&f, &g, fs, p)?;
    let sum = o.rps[0][0].c0 + o.rps[0][1].c0;
    Ok((
        sum,
        Sc2 {
            claimed_sum: o.rps[0][0] + o.rps[0][1],
            proof: SumcheckExtProof { round_polys: o.rps },
            point: o.point,
            f_final: o.ff,
            g_final: o.gf,
        },
    ))
}

/// A level-0 element type: ext, or base lifted on the device.
trait Lvl0: DevElem {
    const BASE: bool;
    fn first_fold(x: &[Self], r: E) -> Vec<E>;
}
impl Lvl0 for E {
    const BASE: bool = false;
    fn first_fold(x: &[E], r: E) -> Vec<E> {
        crate::sumcheck_ext::fold_ext(x, r)
    }
}
impl Lvl0 for B {
    const BASE: bool = true;
    fn first_fold(x: &[B], r: E) -> Vec<E> {
        crate::sumcheck_ext::fold_base_by_ext(x, r)
    }
}

fn src_len<T: DevElem>(s: &Src<'_, T>) -> usize {
    match s {
        Src::Host(h) => h.len(),
        Src::Dev { dev, .. } => dev.len(),
    }
}

fn host_of<'a, T: DevElem>(s: &Src<'a, T>) -> Option<&'a [T]> {
    match s {
        Src::Host(h) => Some(h),
        Src::Dev { host, .. } => *host,
    }
}

fn log2_exact(len: usize) -> Option<usize> {
    if len == 0 || !len.is_power_of_two() { None } else { Some(len.trailing_zeros() as usize) }
}

fn limb(x: u64) -> DevResult<B> {
    if x >= P { Err(DevErr::Shape("k3: non-canonical limb")) } else { Ok(crate::spec_gl::from_u64(x)) }
}

/// The E of `EXT_D` posted limbs, each checked canonical.
fn to_e(c: &[u64]) -> DevResult<E> {
    if c.len() != EXT_D {
        return Err(DevErr::Shape("k3: limb count"));
    }
    let mut l = [B::zero(); EXT_D];
    for (x, &w) in l.iter_mut().zip(c) {
        *x = limb(w)?;
    }
    Ok(crate::goldilocks::ext_from_coords(l))
}

/// `N` E from `N * EXT_D` posted words.
fn es_of<const N: usize>(w: &[u64]) -> DevResult<[E; N]> {
    if w.len() != N * EXT_D {
        return Err(DevErr::Shape("k3: posted word count"));
    }
    let mut out = [E::zero(); N];
    for (x, c) in out.iter_mut().zip(w.chunks_exact(EXT_D)) {
        *x = to_e(c)?;
    }
    Ok(out)
}

fn rc(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

/// Device state of a degree-2 run: level 0 (upload or view), then the
/// ping-pong levels B (odd, len/2) and C (even >= 2, len/4).
/// First step of the resident tail: the first `i >= 1` whose source level has
/// at most `TAIL_LIM` elements; `n + 1` (no tail) when none has.
fn tail_i0(len: usize, n: usize) -> usize {
    let lim = tail_lim();
    (1..=n).find(|&i| (len >> (i - 1)) <= lim).unwrap_or(n + 1)
}

#[cfg(test)]
thread_local! {
    static TAIL_LIM_T: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Device test: `Some(1)` turns the tail off, so the per-round kernels run
/// every step.
#[cfg(test)]
pub(crate) fn set_tail_lim(l: Option<usize>) {
    TAIL_LIM_T.with(|c| c.set(l));
}

fn tail_lim() -> usize {
    #[cfg(test)]
    if let Some(l) = TAIL_LIM_T.with(|c| c.get()) {
        return l;
    }
    TAIL_LIM
}

/// Step `step`'s message through the tail: send `r` and the post seq.
fn tail_post<const N: usize>(ctx: &Ctx, step: usize, r: E) -> DevResult<[u64; N]> {
    if fault(Fault::Launch(step)) {
        return Err(DevErr::Cuda { rc: -100, at: "k3: injected launch fault" });
    }
    let seq = ctx.mb.next_seq();
    let posted = if fault(Fault::NoPost(step)) { seq.wrapping_add(1 << 40) } else { seq };
    let limit = if fault(Fault::Timeout(step)) {
        Duration::ZERO
    } else {
        let mut c = [0u64; EXT_D + 1];
        c[..EXT_D].copy_from_slice(&e_limbs(&r));
        c[EXT_D] = posted;
        ctx.cmd.send(&c);
        WAIT_LIMIT
    };
    ctx.mb.spin(seq, limit)?;
    Ok(ctx.mb.read::<N>())
}

/// Ends a live tail: set the abort word, then wait for the stream.
fn tail_stop(ctx: &Ctx) {
    ctx.cmd.abort();
    // SAFETY: the main stream handle.
    let _ = unsafe { ffi::zkml_1to1_k3_stream_sync(Stream::main().raw()) };
    let _ = ffi::clear_error();
}

struct Dev2<T: DevElem> {
    ctx: Option<Ctx>,
    _lease: Lease,
    /// First tail step and whether the tail kernel may still wait.
    i0: usize,
    tail_live: Cell<bool>,
    _up: (Option<DevBuf<T>>, Option<DevBuf<T>>),
    _views: (Option<DevView<T>>, Option<DevView<T>>),
    _bc: Vec<DevBuf<E>>,
    lv: [(usize, usize); 3],
    len: usize,
}

impl<T: Lvl0> Dev2<T> {
    fn new(f: &Src<'_, T>, g: &Src<'_, T>, len: usize) -> DevResult<Self> {
        if fault(Fault::Upload) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected upload fault" });
        }
        #[cfg(all(test, feature = "gk_test"))]
        if fault(Fault::CudaErr) {
            // SAFETY: test entry with no arguments.
            let e = unsafe { ffi::zkml_1to1_k3_test_bad_launch() };
            return Err(DevErr::Cuda { rc: e, at: "k3: injected pending CUDA error" });
        }
        let lease = lease()?;
        let ctx = take_ctx()?;
        let lvl0 = |s: &Src<'_, T>| -> DevResult<(Option<DevBuf<T>>, Option<DevView<T>>, usize)> {
            match s {
                Src::Host(h) => {
                    let b = DevBuf::upload(h, Class::Work)?;
                    let a = b.ptr() as usize;
                    Ok((Some(b), None, a))
                }
                Src::Dev { dev, .. } => {
                    if dev.len() != len {
                        return Err(DevErr::Shape("k3: view length"));
                    }
                    Ok((None, Some(dev.clone()), dev.ptr() as usize))
                }
            }
        };
        let (uf, vf, pf) = lvl0(f)?;
        let (ug, vg, pg) = lvl0(g)?;
        let mut bc: Vec<DevBuf<E>> = Vec::new();
        let mut lv = [(pf, pg), (0, 0), (0, 0)];
        if len >= 4 {
            let (bf, bg) = (DevBuf::<E>::alloc(len / 2, Class::Work)?, DevBuf::<E>::alloc(len / 2, Class::Work)?);
            lv[1] = (bf.ptr() as usize, bg.ptr() as usize);
            bc.push(bf);
            bc.push(bg);
        }
        if len >= 8 {
            // A private upload (>= 8 len bytes) is free after round 0: reuse it as C.
            lv[2] = match (&uf, &ug) {
                (Some(a), Some(b)) => (a.ptr() as usize, b.ptr() as usize),
                _ => {
                    let (cf, cg) = (DevBuf::<E>::alloc(len / 4, Class::Work)?, DevBuf::<E>::alloc(len / 4, Class::Work)?);
                    let p = (cf.ptr() as usize, cg.ptr() as usize);
                    bc.push(cf);
                    bc.push(cg);
                    p
                }
            };
        }
        let i0 = tail_i0(len, log2_exact(len).ok_or(DevErr::Shape("k3: length"))?);
        Ok(Dev2 { ctx: Some(ctx), _lease: lease, i0, tail_live: Cell::new(false), _up: (uf, ug), _views: (vf, vg), _bc: bc, lv, len })
    }

    fn level(&self, i: usize) -> (usize, usize) {
        if i == 0 { self.lv[0] } else if i % 2 == 1 { self.lv[1] } else { self.lv[2] }
    }

    /// Launch step `step` and wait for its post; returns the posted words.
    fn post<const N: usize>(&self, step: usize, launch: impl FnOnce(*mut u64, *mut u64, u64) -> i32) -> DevResult<[u64; N]> {
        let ctx = self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?;
        if fault(Fault::Launch(step)) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected launch fault" });
        }
        let seq = ctx.mb.next_seq();
        let bad = fault(Fault::NoPost(step)) || fault(Fault::Timeout(step));
        let posted = if bad { seq.wrapping_add(1 << 40) } else { seq };
        rc(launch(ctx.scratch.ptr() as *mut u64, ctx.mb.dev_ptr(), posted), "k3 sc2 launch")?;
        if step + 1 == self.i0 {
            self.launch_tail(ctx)?;
        }
        let limit = if fault(Fault::Timeout(step)) { Duration::ZERO } else { WAIT_LIMIT };
        ctx.mb.spin(seq, limit)?;
        Ok(ctx.mb.read::<N>())
    }

    /// Queues the tail kernel behind step `i0 - 1`; it waits for step `i0`.
    fn launch_tail(&self, ctx: &Ctx) -> DevResult<()> {
        let n = log2_exact(self.len).ok_or(DevErr::Shape("k3: length"))?;
        if self.i0 > n {
            return Ok(());
        }
        let ptrs: Vec<*const u64> = (0..3)
            .flat_map(|l| {
                let (f, g) = self.level(l);
                [f as *const u64, g as *const u64]
            })
            .collect();
        let cseq0 = ctx.cmd.next.get().wrapping_add(1);
        // SAFETY: 6 level pointers of this run; scratch, mailbox and command block are live.
        let e = unsafe {
            ffi::zkml_1to1_k3_sc2_tail(
                ptrs.as_ptr(),
                self.len,
                self.i0 as u32,
                n as u32,
                T::BASE as i32,
                ctx.scratch.ptr() as *mut u64,
                ctx.mb.dev_ptr(),
                ctx.cmd.dev_ptr(),
                cseq0,
                Stream::main().raw(),
            )
        };
        rc(e, "k3 sc2 tail launch")?;
        self.tail_live.set(true);
        Ok(())
    }

    fn msg0(&self) -> DevResult<[u64; W3]> {
        let (f, g) = self.level(0);
        let (len, base) = (self.len, T::BASE as i32);
        self.post::<W3>(0, |scr, mb, seq| {
            // SAFETY: level 0 holds `len` elements; scratch and mailbox are live.
            unsafe { ffi::zkml_1to1_k3_sc2_round(f as *const u64, g as *const u64, len, base, scr, mb, seq, Stream::main().raw()) }
        })
    }

    /// Step `i` in `1..n`: fold level i-1 by `r` into level i, post its message.
    fn msg(&self, i: usize, r: E) -> DevResult<[u64; W3]> {
        if i >= self.i0 {
            return tail_post::<W3>(self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?, i, r);
        }
        let ((sf, sg), (df, dg)) = (self.level(i - 1), self.level(i));
        let src_len = self.len >> (i - 1);
        let base_src = (T::BASE && i == 1) as i32;
        let rl: S = e_limbs(&r);
        self.post::<W3>(i, |scr, mb, seq| {
            // SAFETY: src holds src_len, dst src_len / 2 elements; disjoint levels.
            unsafe {
                ffi::zkml_1to1_k3_sc2_fold_round(
                    sf as *const u64,
                    sg as *const u64,
                    df as *mut u64,
                    dg as *mut u64,
                    src_len,
                    base_src,
                    rl.as_ptr(),
                    scr,
                    mb,
                    seq,
                    Stream::main().raw(),
                )
            }
        })
    }

    /// Step `n`: the last fold of level n-1 (2 elements) by `r`.
    fn finals(&self, n: usize, r: E) -> DevResult<(E, E)> {
        if n >= self.i0 {
            let w = tail_post::<W2>(self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?, n, r)?;
            self.tail_live.set(false);
            let [a, b] = es_of::<2>(&w)?;
            return Ok((a, b));
        }
        let (sf, sg) = self.level(n - 1);
        let base_src = (T::BASE && n == 1) as i32;
        let rl: S = e_limbs(&r);
        let w = self.post::<W2>(n, |_scr, mb, seq| {
            // SAFETY: level n-1 holds 2 elements; rl holds EXT_D limbs; the mailbox is live.
            unsafe {
                ffi::zkml_1to1_k3_sc2_last(sf as *const u64, sg as *const u64, base_src, rl.as_ptr(), mb, seq, Stream::main().raw())
            }
        })?;
        let [a, b] = es_of::<2>(&w)?;
        Ok((a, b))
    }

    /// Return the context to the pool after a clean run.
    fn release(mut self) {
        if let Some(c) = self.ctx.take() {
            put_ctx(c);
        }
    }
}

impl<T: DevElem> Drop for Dev2<T> {
    fn drop(&mut self) {
        if let (true, Some(c)) = (self.tail_live.get(), self.ctx.as_ref()) {
            tail_stop(c);
        }
    }
}

fn rp_of(w: [u64; W3], base: bool) -> DevResult<[E; 3]> {
    if base && w.chunks_exact(EXT_D).any(|c| c[1..].iter().any(|&x| x != 0)) {
        return Err(DevErr::Shape("k3: base round posted a nonzero coordinate above 0"));
    }
    es_of::<3>(&w)
}

/// The host state at level `point.len()`: the host source folded by `point`.
fn resume2<T: Lvl0>(f: &Src<'_, T>, g: &Src<'_, T>, point: &[E]) -> DevResult<(Vec<E>, Vec<E>)> {
    let (hf, hg) = match (host_of(f), host_of(g)) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(DevErr::Cuda { rc: -11, at: "unrecoverable" }),
    };
    let (r0, rest) = point.split_first().ok_or(DevErr::Shape("k3: resume before round 0"))?;
    let (mut a, mut b) = (T::first_fold(hf, *r0), T::first_fold(hg, *r0));
    for &r in rest {
        a = crate::sumcheck_ext::fold_ext(&a, r);
        b = crate::sumcheck_ext::fold_ext(&b, r);
    }
    Ok((a, b))
}

struct Run2 {
    rps: Vec<[E; 3]>,
    point: Vec<E>,
    ff: E,
    gf: E,
}

fn first(v: &[E]) -> DevResult<E> {
    v.first().copied().ok_or(DevErr::Shape("k3: empty fold"))
}

/// The degree-2 rounds (n >= 1). `Err` only before the first `fs`, or
/// `unrecoverable` for a device-only operand that fails later.
fn run2<T: Lvl0>(f: &Src<'_, T>, g: &Src<'_, T>, fs: Fs2<'_>, p: &mut TwinProbe) -> DevResult<Run2> {
    let len = src_len(f);
    if src_len(g) != len {
        return Err(DevErr::Shape("k3: operand lengths differ"));
    }
    let n = match log2_exact(len) {
        Some(n) if n >= 1 => n,
        _ => return Err(DevErr::Shape("k3: length is not 2^n, n >= 1")),
    };
    let mut err = DevErr::Shape("k3: setup");
    let setup = p.try_dev(|| {
        let r = Dev2::<T>::new(f, g, len).and_then(|d| {
            let w = d.msg0()?;
            Ok((d, rp_of(w, T::BASE)?))
        });
        if let Err(e) = &r {
            err = *e;
        }
        r
    });
    let (dev, rp0) = match setup {
        Some(v) => v,
        None => return Err(err),
    };
    let mut dev = Some(dev);
    let mut host: Option<(Vec<E>, Vec<E>)> = None;
    let mut rps = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    point.push(fs(&rp0));
    rps.push(rp0);
    for i in 1..n {
        let r_prev = point[i - 1];
        let dev_rp = match &dev {
            Some(d) => {
                let res = d.msg(i, r_prev).and_then(|w| rp_of(w, false));
                p.step(|| res.map(Some), || None)
            }
            None => None,
        };
        let rp = match dev_rp {
            Some(rp) => rp,
            None => {
                let (a, b) = match host.take() {
                    Some((a, b)) => {
                        (crate::sumcheck_ext::fold_ext(&a, r_prev), crate::sumcheck_ext::fold_ext(&b, r_prev))
                    }
                    None => {
                        dev = None;
                        let _ = ffi::clear_error();
                        resume2(f, g, &point)?
                    }
                };
                let rp = crate::sumcheck_ext::round_poly_ext(&a, &b);
                host = Some((a, b));
                rp
            }
        };
        point.push(fs(&rp));
        rps.push(rp);
    }
    let r_last = point[n - 1];
    let dev_fin = match &dev {
        Some(d) => {
            let res = d.finals(n, r_last);
            p.step(|| res.map(Some), || None)
        }
        None => None,
    };
    let (ff, gf) = match dev_fin {
        Some(v) => v,
        None => {
            let (a, b) = match host.take() {
                Some((a, b)) => (crate::sumcheck_ext::fold_ext(&a, r_last), crate::sumcheck_ext::fold_ext(&b, r_last)),
                None => {
                    dev = None;
                    let _ = ffi::clear_error();
                    resume2(f, g, &point)?
                }
            };
            (first(&a)?, first(&b)?)
        }
    };
    if let Some(d) = dev {
        d.release();
    }
    Ok(Run2 { rps, point, ff, gf })
}

/// == `prove3_ext`, at X = 0, 1, 2, 3.
pub fn prove3(f: Src<'_, E>, g: Src<'_, E>, h: Src<'_, E>, fs: Fs3<'_>) -> DevResult<Sc3> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc3");
    crate::profile::timed("sub.1to1.k3.sc3", || prove3_inner([f, g, h], fs, &mut p))
}

/// Rounds 1.. from round 0's message, challenge and folds; == `prove3_ext_tail`.
pub fn prove3_tail(rp0: [E; 4], r0: E, folds: [Src<'_, E>; 3], fs: Fs3<'_>) -> DevResult<Sc3> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc3");
    crate::profile::timed("sub.1to1.k3.sc3", || {
        let s = prove3_inner(folds, fs, &mut p)?;
        let mut rps = Vec::with_capacity(s.proof.round_polys.len() + 1);
        rps.push(rp0);
        rps.extend(s.proof.round_polys);
        let mut point = Vec::with_capacity(s.point.len() + 1);
        point.push(r0);
        point.extend(s.point);
        Ok(Sc3 { claimed_sum: rp0[0] + rp0[1], proof: Sumcheck3ExtProof { round_polys: rps }, point, finals: s.finals })
    })
}

fn prove3_inner(ops: [Src<'_, E>; 3], fs: Fs3<'_>, p: &mut TwinProbe) -> DevResult<Sc3> {
    if ops.iter().all(|o| src_len(o) == 1) {
        // n = 0: sum zero, finals the inputs (prove3_ext :318-320).
        let mut fin = [E::zero(); 3];
        for (x, o) in fin.iter_mut().zip(ops.iter()) {
            *x = *host_of(o).and_then(|h| h.first()).ok_or(DevErr::Shape("k3: n = 0 on a device-only operand"))?;
        }
        return Ok(Sc3 {
            claimed_sum: E::zero(),
            proof: Sumcheck3ExtProof { round_polys: Vec::new() },
            point: Vec::new(),
            finals: fin,
        });
    }
    let o = run3(&ops, fs, p, &|pt| resume3(&ops, pt))?;
    Ok(Sc3 {
        claimed_sum: o.rps[0][0] + o.rps[0][1],
        proof: Sumcheck3ExtProof { round_polys: o.rps },
        point: o.point,
        finals: o.fin,
    })
}

/// Device state of a degree-3 run: as `Dev2`, with 3 operands.
struct Dev3 {
    ctx: Option<Ctx>,
    _lease: Lease,
    i0: usize,
    tail_live: Cell<bool>,
    _up: Vec<DevBuf<E>>,
    _views: Vec<DevView<E>>,
    _bc: Vec<DevBuf<E>>,
    lv: [[usize; 3]; 3],
    len: usize,
}

impl Dev3 {
    fn new(ops: &[Src<'_, E>; 3], len: usize) -> DevResult<Self> {
        if fault(Fault::Upload) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected upload fault" });
        }
        #[cfg(all(test, feature = "gk_test"))]
        if fault(Fault::CudaErr) {
            // SAFETY: test entry with no arguments.
            let e = unsafe { ffi::zkml_1to1_k3_test_bad_launch() };
            return Err(DevErr::Cuda { rc: e, at: "k3: injected pending CUDA error" });
        }
        let lease = lease()?;
        let ctx = take_ctx()?;
        let (mut up, mut views) = (Vec::new(), Vec::new());
        let mut lv = [[0usize; 3]; 3];
        for (x, o) in ops.iter().enumerate() {
            lv[0][x] = match o {
                Src::Host(h) => {
                    let b = DevBuf::upload(h, Class::Work)?;
                    let a = b.ptr() as usize;
                    up.push(b);
                    a
                }
                Src::Dev { dev, .. } => {
                    if dev.len() != len {
                        return Err(DevErr::Shape("k3: view length"));
                    }
                    views.push(dev.clone());
                    dev.ptr() as usize
                }
            };
        }
        let mut bc = Vec::new();
        for (lvl, (min, div)) in [(1usize, (4usize, 2usize)), (2, (8, 4))] {
            if len < min {
                continue;
            }
            if lvl == 2 && up.len() == 3 {
                // Private uploads are free after round 0: reuse them as C.
                for x in 0..3 {
                    lv[2][x] = up[x].ptr() as usize;
                }
                continue;
            }
            for x in 0..3 {
                let b = DevBuf::<E>::alloc(len / div, Class::Work)?;
                lv[lvl][x] = b.ptr() as usize;
                bc.push(b);
            }
        }
        let i0 = tail_i0(len, log2_exact(len).ok_or(DevErr::Shape("k3: length"))?);
        Ok(Dev3 { ctx: Some(ctx), _lease: lease, i0, tail_live: Cell::new(false), _up: up, _views: views, _bc: bc, lv, len })
    }

    fn level(&self, i: usize) -> [usize; 3] {
        if i == 0 { self.lv[0] } else if i % 2 == 1 { self.lv[1] } else { self.lv[2] }
    }

    fn post<const N: usize>(&self, step: usize, launch: impl FnOnce(*mut u64, *mut u64, u64) -> i32) -> DevResult<[u64; N]> {
        let ctx = self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?;
        if fault(Fault::Launch(step)) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected launch fault" });
        }
        let seq = ctx.mb.next_seq();
        let bad = fault(Fault::NoPost(step)) || fault(Fault::Timeout(step));
        let posted = if bad { seq.wrapping_add(1 << 40) } else { seq };
        rc(launch(ctx.scratch.ptr() as *mut u64, ctx.mb.dev_ptr(), posted), "k3 sc3 launch")?;
        if step + 1 == self.i0 {
            self.launch_tail(ctx)?;
        }
        let limit = if fault(Fault::Timeout(step)) { Duration::ZERO } else { WAIT_LIMIT };
        ctx.mb.spin(seq, limit)?;
        Ok(ctx.mb.read::<N>())
    }

    /// As `Dev2::launch_tail`, 3 operands.
    fn launch_tail(&self, ctx: &Ctx) -> DevResult<()> {
        let n = log2_exact(self.len).ok_or(DevErr::Shape("k3: length"))?;
        if self.i0 > n {
            return Ok(());
        }
        let ptrs: Vec<*const u64> = (0..3).flat_map(|l| self.level(l).map(|p| p as *const u64)).collect();
        let cseq0 = ctx.cmd.next.get().wrapping_add(1);
        // SAFETY: 9 level pointers of this run; scratch, mailbox and command block are live.
        let e = unsafe {
            ffi::zkml_1to1_k3_sc3_tail(
                ptrs.as_ptr(),
                self.len,
                self.i0 as u32,
                n as u32,
                ctx.scratch.ptr() as *mut u64,
                ctx.mb.dev_ptr(),
                ctx.cmd.dev_ptr(),
                cseq0,
                Stream::main().raw(),
            )
        };
        rc(e, "k3 sc3 tail launch")?;
        self.tail_live.set(true);
        Ok(())
    }

    fn msg0(&self) -> DevResult<[u64; MB_WORDS]> {
        let [f, g, h] = self.level(0);
        let len = self.len;
        self.post::<MB_WORDS>(0, |scr, mb, seq| {
            // SAFETY: level 0 holds `len` elements; scratch and mailbox are live.
            unsafe {
                ffi::zkml_1to1_k3_sc3_round(f as *const u64, g as *const u64, h as *const u64, len, scr, mb, seq, Stream::main().raw())
            }
        })
    }

    fn msg(&self, i: usize, r: E) -> DevResult<[u64; MB_WORDS]> {
        if i >= self.i0 {
            return tail_post::<MB_WORDS>(self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?, i, r);
        }
        let ([sf, sg, sh], [df, dg, dh]) = (self.level(i - 1), self.level(i));
        let src_len = self.len >> (i - 1);
        let rl: S = e_limbs(&r);
        self.post::<MB_WORDS>(i, |scr, mb, seq| {
            // SAFETY: src holds src_len, dst src_len / 2 elements; disjoint levels.
            unsafe {
                ffi::zkml_1to1_k3_sc3_fold_round(
                    sf as *const u64,
                    sg as *const u64,
                    sh as *const u64,
                    df as *mut u64,
                    dg as *mut u64,
                    dh as *mut u64,
                    src_len,
                    rl.as_ptr(),
                    scr,
                    mb,
                    seq,
                    Stream::main().raw(),
                )
            }
        })
    }

    fn finals(&self, n: usize, r: E) -> DevResult<[E; 3]> {
        if n >= self.i0 {
            let w = tail_post::<W3>(self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?, n, r)?;
            self.tail_live.set(false);
            return es_of::<3>(&w);
        }
        let [sf, sg, sh] = self.level(n - 1);
        let rl: S = e_limbs(&r);
        let w = self.post::<W3>(n, |_scr, mb, seq| {
            // SAFETY: level n-1 holds 2 elements; rl holds EXT_D limbs; the mailbox is live.
            unsafe {
                ffi::zkml_1to1_k3_sc3_last(
                    sf as *const u64,
                    sg as *const u64,
                    sh as *const u64,
                    rl.as_ptr(),
                    mb,
                    seq,
                    Stream::main().raw(),
                )
            }
        })?;
        es_of::<3>(&w)
    }

    fn release(mut self) {
        if let Some(c) = self.ctx.take() {
            put_ctx(c);
        }
    }
}

impl Drop for Dev3 {
    fn drop(&mut self) {
        if let (true, Some(c)) = (self.tail_live.get(), self.ctx.as_ref()) {
            tail_stop(c);
        }
    }
}

fn rp4_of(w: [u64; MB_WORDS]) -> DevResult<[E; 4]> {
    es_of::<4>(&w)
}

fn resume3(ops: &[Src<'_, E>; 3], point: &[E]) -> DevResult<[Vec<E>; 3]> {
    let mut out: [Vec<E>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (x, o) in ops.iter().enumerate() {
        let h = host_of(o).ok_or(DevErr::Cuda { rc: -11, at: "unrecoverable" })?;
        let (r0, rest) = point.split_first().ok_or(DevErr::Shape("k3: resume before round 0"))?;
        let mut v = crate::sumcheck_ext::fold_ext(h, *r0);
        for &r in rest {
            v = crate::sumcheck_ext::fold_ext(&v, r);
        }
        out[x] = v;
    }
    Ok(out)
}

fn fold3(v: &[Vec<E>; 3], r: E) -> [Vec<E>; 3] {
    std::array::from_fn(|x| crate::sumcheck_ext::fold_ext(&v[x], r))
}

struct Run3 {
    rps: Vec<[E; 4]>,
    point: Vec<E>,
    fin: [E; 3],
}

/// The degree-3 rounds (n >= 1); the return contract of `run2`.
/// `resume(point)`: the host state folded by `point` (the challenges so far).
#[allow(clippy::type_complexity)]
fn run3(
    ops: &[Src<'_, E>; 3],
    fs: Fs3<'_>,
    p: &mut TwinProbe,
    resume: &dyn Fn(&[E]) -> DevResult<[Vec<E>; 3]>,
) -> DevResult<Run3> {
    let len = src_len(&ops[0]);
    if ops.iter().any(|o| src_len(o) != len) {
        return Err(DevErr::Shape("k3: operand lengths differ"));
    }
    let n = match log2_exact(len) {
        Some(n) if n >= 1 => n,
        _ => return Err(DevErr::Shape("k3: length is not 2^n, n >= 1")),
    };
    let mut err = DevErr::Shape("k3: setup");
    let setup = p.try_dev(|| {
        let r = Dev3::new(ops, len).and_then(|d| {
            let w = d.msg0()?;
            Ok((d, rp4_of(w)?))
        });
        if let Err(e) = &r {
            err = *e;
        }
        r
    });
    let (dev, rp0) = match setup {
        Some(v) => v,
        None => return Err(err),
    };
    let mut dev = Some(dev);
    let mut host: Option<[Vec<E>; 3]> = None;
    let mut rps = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    point.push(fs(&rp0));
    rps.push(rp0);
    for i in 1..n {
        let r_prev = point[i - 1];
        let dev_rp = match &dev {
            Some(d) => {
                let res = d.msg(i, r_prev).and_then(rp4_of);
                p.step(|| res.map(Some), || None)
            }
            None => None,
        };
        let rp = match dev_rp {
            Some(rp) => rp,
            None => {
                let v = match host.take() {
                    Some(v) => fold3(&v, r_prev),
                    None => {
                        dev = None;
                        let _ = ffi::clear_error();
                        resume(&point)?
                    }
                };
                let rp = crate::sumcheck_ext::round_poly3_ext(&v[0], &v[1], &v[2]);
                host = Some(v);
                rp
            }
        };
        point.push(fs(&rp));
        rps.push(rp);
    }
    let r_last = point[n - 1];
    let dev_fin = match &dev {
        Some(d) => {
            let res = d.finals(n, r_last);
            p.step(|| res.map(Some), || None)
        }
        None => None,
    };
    let fin = match dev_fin {
        Some(v) => v,
        None => {
            let v = match host.take() {
                Some(v) => fold3(&v, r_last),
                None => {
                    dev = None;
                    let _ = ffi::clear_error();
                    resume(&point)?
                }
            };
            [first(&v[0])?, first(&v[1])?, first(&v[2])?]
        }
    };
    if let Some(d) = dev {
        d.release();
    }
    Ok(Run3 { rps, point, fin })
}

/// N instances, one shared point; == the round loop of
/// `prove_batch_instances_ext`; the caller absorbs the sums, squeezes alpha.
/// Returns (round polys, point, f finals, g finals). Each operand needs a host
/// copy: the engine uploads it and resumes from it.
#[allow(clippy::type_complexity)]
pub fn prove2_batched(
    fs_all: &[Src<'_, E>],
    gs_all: &[Src<'_, E>],
    powers: &[E],
    fs: Fs2<'_>,
) -> DevResult<(Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>)> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc2");
    crate::profile::timed("sub.1to1.k3.sc2", || prove2_batched_inner(fs_all, gs_all, powers, fs, &mut p))
}

/// Device state of a batched run: level 0 (the upload, reused for the even
/// levels >= 2), the odd levels, the weights and the m finals.
struct DevB {
    ctx: Option<Ctx>,
    _lease: Lease,
    m: usize,
    len: usize,
    w: DevBuf<E>,
    l0: (DevBuf<E>, DevBuf<E>),
    l1: (DevBuf<E>, DevBuf<E>),
    fin: (DevBuf<E>, DevBuf<E>),
}

impl DevB {
    fn new(hf: &[&[E]], hg: &[&[E]], w: &[E], len: usize) -> DevResult<Self> {
        if fault(Fault::Upload) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected upload fault" });
        }
        #[cfg(all(test, feature = "gk_test"))]
        if fault(Fault::CudaErr) {
            // SAFETY: test entry with no arguments.
            let e = unsafe { ffi::zkml_1to1_k3_test_bad_launch() };
            return Err(DevErr::Cuda { rc: e, at: "k3: injected pending CUDA error" });
        }
        let m = hf.len();
        let total = m.checked_mul(len).ok_or(DevErr::Shape("k3 batch: size"))?;
        let cat = |v: &[&[E]]| -> Vec<E> {
            let mut c = Vec::with_capacity(total);
            for x in v {
                c.extend_from_slice(x);
            }
            c
        };
        let lease = lease()?;
        let ctx = take_ctx()?;
        let l0 = (DevBuf::upload(&cat(hf), Class::Work)?, DevBuf::upload(&cat(hg), Class::Work)?);
        let l1 = (DevBuf::<E>::alloc(total / 2, Class::Work)?, DevBuf::<E>::alloc(total / 2, Class::Work)?);
        let fin = (DevBuf::<E>::alloc(m, Class::Work)?, DevBuf::<E>::alloc(m, Class::Work)?);
        let w = DevBuf::upload(w, Class::Work)?;
        Ok(DevB { ctx: Some(ctx), _lease: lease, m, len, w, l0, l1, fin })
    }

    /// Level 0 copied device to device from resident views (no host copy).
    fn new_dev(fv: &[DevView<E>], gv: &[DevView<E>], w: &[E], len: usize) -> DevResult<Self> {
        let m = fv.len();
        let total = m.checked_mul(len).ok_or(DevErr::Shape("k3 batch: size"))?;
        let class =
            if fv.iter().chain(gv).any(|v| matches!(v.class(), Class::Secret)) { Class::Secret } else { Class::Work };
        let lease = lease()?;
        let ctx = take_ctx()?;
        let mut l0 = (DevBuf::<E>::alloc(total, class)?, DevBuf::<E>::alloc(total, class)?);
        for (dst, src) in [(&mut l0.0, fv), (&mut l0.1, gv)] {
            for (h, v) in src.iter().enumerate() {
                // SAFETY: slot h of the block holds `len` elements; the view as many.
                let e = unsafe {
                    crate::gpu1to1::k5_ffi::zkml_1to1_k5_d2d(
                        dst.ptr_mut().add(h * len * EXT_D) as *mut c_void,
                        v.ptr() as *const c_void,
                        8 * EXT_D * len,
                    )
                };
                rc(e, "k3 batch d2d")?;
            }
        }
        let l1 = (DevBuf::<E>::alloc(total / 2, class)?, DevBuf::<E>::alloc(total / 2, class)?);
        let fin = (DevBuf::<E>::alloc(m, Class::Work)?, DevBuf::<E>::alloc(m, Class::Work)?);
        let w = DevBuf::<E>::upload_on(w, Class::Work, Stream::main())?;
        Ok(DevB { ctx: Some(ctx), _lease: lease, m, len, w, l0, l1, fin })
    }

    fn level(&self, i: usize) -> (*const u64, *const u64) {
        let l = if i % 2 == 1 { &self.l1 } else { &self.l0 };
        (l.0.ptr(), l.1.ptr())
    }

    /// Launch step `step` and wait for its 3 E post.
    fn post(&self, step: usize, launch: impl FnOnce(*mut u64, *mut u64, u64) -> i32) -> DevResult<[u64; W3]> {
        let ctx = self.ctx.as_ref().ok_or(DevErr::Shape("k3: no context"))?;
        if fault(Fault::Launch(step)) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected launch fault" });
        }
        let seq = ctx.mb.next_seq();
        let bad = fault(Fault::NoPost(step)) || fault(Fault::Timeout(step));
        let posted = if bad { seq.wrapping_add(1 << 40) } else { seq };
        rc(launch(ctx.scratch.ptr() as *mut u64, ctx.mb.dev_ptr(), posted), "k3 batch launch")?;
        let limit = if fault(Fault::Timeout(step)) { Duration::ZERO } else { WAIT_LIMIT };
        ctx.mb.spin(seq, limit)?;
        Ok(ctx.mb.read::<W3>())
    }

    fn msg0(&self) -> DevResult<[u64; W3]> {
        let (f, g) = self.level(0);
        let (w, m, len) = (self.w.ptr(), self.m, self.len);
        self.post(0, |scr, mb, seq| {
            // SAFETY: level 0 has m * len, w m; scratch, mailbox live.
            unsafe { ffi::zkml_1to1_k3_b2_round(f, g, w, m, len, scr, mb, seq, Stream::main().raw()) }
        })
    }

    /// Step `i` in `1..n`: fold level i-1 by `r`, post its message.
    fn msg(&self, i: usize, r: E) -> DevResult<[u64; W3]> {
        let ((sf, sg), (df, dg)) = (self.level(i - 1), self.level(i));
        let (w, m, src_len) = (self.w.ptr(), self.m, self.len >> (i - 1));
        let rl: S = e_limbs(&r);
        self.post(i, |scr, mb, seq| {
            // SAFETY: src m * src_len, dst half of it; disjoint.
            unsafe {
                ffi::zkml_1to1_k3_b2_fold_round(
                    sf,
                    sg,
                    df as *mut u64,
                    dg as *mut u64,
                    w,
                    m,
                    src_len,
                    rl.as_ptr(),
                    scr,
                    mb,
                    seq,
                    Stream::main().raw(),
                )
            }
        })
    }

    /// Step `n`: the last fold, then download the m finals.
    fn finals(&self, n: usize, r: E) -> DevResult<(Vec<E>, Vec<E>)> {
        if fault(Fault::Launch(n)) || fault(Fault::NoPost(n)) || fault(Fault::Timeout(n)) {
            return Err(DevErr::Cuda { rc: -100, at: "k3: injected launch fault" });
        }
        let (sf, sg) = self.level(n - 1);
        let rl: S = e_limbs(&r);
        let (df, dg) = (self.fin.0.ptr() as *mut u64, self.fin.1.ptr() as *mut u64);
        // SAFETY: level n-1 holds m * 2 elements, each final buffer m; rl EXT_D limbs.
        let e = unsafe { ffi::zkml_1to1_k3_b2_last(sf, sg, df, dg, self.m, rl.as_ptr(), Stream::main().raw()) };
        rc(e, "k3 batch last")?;
        Stream::main().sync()?;
        Ok((exts_of(&self.fin.0)?, exts_of(&self.fin.1)?))
    }

    fn release(mut self) {
        if let Some(c) = self.ctx.take() {
            put_ctx(c);
        }
    }
}

fn hosts_of<'a>(v: &[Src<'a, E>]) -> Option<Vec<&'a [E]>> {
    v.iter().map(host_of).collect()
}

/// The raw limbs of `b`, each checked canonical (6.1 hazard).
fn exts_of(b: &DevBuf<E>) -> DevResult<Vec<E>> {
    let le = |c: &[u8]| c.iter().rev().fold(0u64, |a, &x| (a << 8) | u64::from(x));
    b.download_bytes()?
        .chunks_exact(8 * EXT_D)
        .map(|c| {
            let mut w = [0u64; EXT_D];
            for (x, b8) in w.iter_mut().zip(c.chunks_exact(8)) {
                *x = le(b8);
            }
            to_e(&w)
        })
        .collect()
}

/// Host state at level `point.len()`: every instance folded by `point`.
fn resume_b(hf: &[&[E]], hg: &[&[E]], point: &[E]) -> (Vec<Vec<E>>, Vec<Vec<E>>) {
    let fold_all = |v: &[&[E]]| -> Vec<Vec<E>> {
        v.iter()
            .map(|x| point.iter().fold(x.to_vec(), |c, &r| crate::sumcheck_ext::fold_ext(&c, r)))
            .collect()
    };
    (fold_all(hf), fold_all(hg))
}

/// The pin's combined round poly: sum over h of `w[h] * round_poly_ext`.
fn host_round_b(a: &[Vec<E>], b: &[Vec<E>], w: &[E]) -> [E; 3] {
    let mut c = [E::zero(); 3];
    for ((x, y), &wh) in a.iter().zip(b).zip(w) {
        let rp = crate::sumcheck_ext::round_poly_ext(x, y);
        for (ci, ri) in c.iter_mut().zip(rp) {
            *ci += wh * ri;
        }
    }
    c
}

fn fold_b(v: &[Vec<E>], r: E) -> Vec<Vec<E>> {
    v.iter().map(|x| crate::sumcheck_ext::fold_ext(x, r)).collect()
}

#[allow(clippy::type_complexity)]
fn prove2_batched_inner(
    fa: &[Src<'_, E>],
    ga: &[Src<'_, E>],
    w: &[E],
    fs: Fs2<'_>,
    p: &mut TwinProbe,
) -> DevResult<(Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>)> {
    let m = fa.len();
    if m == 0 || ga.len() != m || w.len() != m {
        return Err(DevErr::Shape("k3 batch: instance counts differ"));
    }
    let len = src_len(&fa[0]);
    if fa.iter().chain(ga).any(|s| src_len(s) != len) {
        return Err(DevErr::Shape("k3 batch: operand lengths differ"));
    }
    let n = match log2_exact(len) {
        Some(n) if n >= 1 => n,
        _ => return Err(DevErr::Shape("k3 batch: length is not 2^n, n >= 1")),
    };
    let (hf, hg) = match (hosts_of(fa), hosts_of(ga)) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(DevErr::Shape("k3 batch: an operand has no host copy")),
    };
    let mut err = DevErr::Shape("k3: setup");
    let setup = p.try_dev(|| {
        let r = DevB::new(&hf, &hg, w, len).and_then(|d| {
            let wd = d.msg0()?;
            Ok((d, rp_of(wd, false)?))
        });
        if let Err(e) = &r {
            err = *e;
        }
        r
    });
    let (dev, rp0) = match setup {
        Some(v) => v,
        None => return Err(err),
    };
    let mut dev = Some(dev);
    let mut host: Option<(Vec<Vec<E>>, Vec<Vec<E>>)> = None;
    let mut rps = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    point.push(fs(&rp0));
    rps.push(rp0);
    for i in 1..n {
        let r_prev = point[i - 1];
        let dev_rp = match &dev {
            Some(d) => {
                let res = d.msg(i, r_prev).and_then(|wd| rp_of(wd, false));
                p.step(|| res.map(Some), || None)
            }
            None => None,
        };
        let rp = match dev_rp {
            Some(rp) => rp,
            None => {
                let (a, b) = match host.take() {
                    Some((a, b)) => (fold_b(&a, r_prev), fold_b(&b, r_prev)),
                    None => {
                        dev = None;
                        let _ = ffi::clear_error();
                        resume_b(&hf, &hg, &point)
                    }
                };
                let rp = host_round_b(&a, &b, w);
                host = Some((a, b));
                rp
            }
        };
        point.push(fs(&rp));
        rps.push(rp);
    }
    let r_last = point[n - 1];
    let dev_fin = match &dev {
        Some(d) => {
            let res = d.finals(n, r_last);
            p.step(|| res.map(Some), || None)
        }
        None => None,
    };
    let (ff, gf) = match dev_fin {
        Some(v) => v,
        None => {
            let (a, b) = match host.take() {
                Some((a, b)) => (fold_b(&a, r_last), fold_b(&b, r_last)),
                None => {
                    dev = None;
                    let _ = ffi::clear_error();
                    resume_b(&hf, &hg, &point)
                }
            };
            let firsts = |v: &[Vec<E>]| -> DevResult<Vec<E>> { v.iter().map(|x| first(x)).collect() };
            (firsts(&a)?, firsts(&b)?)
        }
    };
    if let Some(d) = dev {
        d.release();
    }
    Ok((rps, point, ff, gf))
}

/// The two round-0 kernels an argument twin supplies.
pub struct Round0<'a, const N: usize> {
    pub msg: unsafe extern "C" fn(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut c_void,
    ) -> i32,
    /// `r`: the challenge as `EXT_D` canonical u64 (a host pointer).
    pub fold: unsafe extern "C" fn(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut c_void,
    ) -> i32,
    /// The twin's device-side row source.
    pub ctx: *const c_void,
    /// The resume source.
    pub host: &'a (dyn Fn(usize) -> StackedRow<N> + Sync),
}

/// Stacked round 0 on the device, then `prove3_tail`; == `prove3_ext_stacked`.
#[allow(clippy::type_complexity)]
pub fn prove3_stacked<const N: usize>(
    n: usize,
    live: [bool; N],
    r0: &Round0<'_, N>,
    fs: Fs3<'_>,
) -> DevResult<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let mut p = TwinProbe::new("sub.1to1.k3.sc3");
    crate::profile::timed("sub.1to1.k3.sc3", || prove3_stacked_inner(n, live, r0, fs, &mut p))
}

#[allow(clippy::type_complexity)]
fn prove3_stacked_inner<const N: usize>(
    n: usize,
    live: [bool; N],
    r0: &Round0<'_, N>,
    fs: Fs3<'_>,
    p: &mut TwinProbe,
) -> DevResult<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    if N == 0 || !N.is_power_of_two() || N > 32 || n == 0 || !n.is_power_of_two() {
        return Err(DevErr::Shape("k3: stacked shape"));
    }
    let host: &dyn Fn(usize) -> StackedRow<N> = r0.host;
    if n < 2 {
        // One-element slots: materialise and take prove3 (prove3_ext_stacked :471-481).
        let c = crate::gpu1to1::model::k3::stacked_cols(n, live, host);
        let s = prove3_inner([Src::Host(&c[0]), Src::Host(&c[1]), Src::Host(&c[2])], fs, p)?;
        return Ok((s.claimed_sum, s.proof, s.point, s.finals[0], s.finals[1], s.finals[2]));
    }
    let mask = live.iter().enumerate().fold(0u32, |m, (j, &l)| if l { m | (1u32 << j) } else { m });
    let half = n / 2;
    let tl = N * half;
    let mut err = DevErr::Shape("k3: stacked setup");
    let setup = p.try_dev(|| {
        let r = stacked_setup(r0, n, mask, tl);
        if let Err(e) = &r {
            err = *e;
        }
        r
    });
    let (st, rp0) = match setup {
        Some(v) => v,
        None => return Err(err),
    };
    let r = fs(&rp0);
    let level1 = || -> [Vec<E>; 3] { crate::gpu1to1::model::k3::stacked_fold(n, live, host, r) };
    // Round-0 fold on the device; d_out holds the 3 columns back to back.
    let rl: S = e_limbs(&r);
    let folded = {
        let res = if fault(Fault::StackedFold) {
            Err(DevErr::Cuda { rc: -100, at: "k3: injected stacked fold fault" })
        } else {
            // SAFETY: d_out holds 3 * tl elements; ctx is the twin's rows; rl EXT_D limbs.
            rc(unsafe { (r0.fold)(r0.ctx, n, mask, rl.as_ptr(), st.out.ptr() as *mut u64, Stream::main().raw()) }, "k3 stacked fold")
        };
        p.step(|| res.map(|_| true), || false)
    };
    if !folded {
        let _ = ffi::clear_error();
    }
    let (tail, fin) = if folded {
        let col = |x: usize| DevView::<E>::from_raw(st.out.ptr() as usize + x * tl * E::BYTES, tl, Class::Work);
        let cols = [Src::Dev { dev: col(0), host: None }, Src::Dev { dev: col(1), host: None }, Src::Dev { dev: col(2), host: None }];
        let resume = |pt: &[E]| -> DevResult<[Vec<E>; 3]> {
            let mut v = level1();
            for &x in pt {
                v = fold3(&v, x);
            }
            Ok(v)
        };
        if tl == 1 {
            let res = st.out.download().and_then(|d| match d.as_slice() {
                [a, b, c] => Ok([*a, *b, *c]),
                _ => Err(DevErr::Shape("k3: stacked out length")),
            });
            let fin = p.step(|| res, || {
                let _ = ffi::clear_error();
                let v = level1();
                [v[0][0], v[1][0], v[2][0]]
            });
            ((Vec::new(), Vec::new()), fin)
        } else {
            match run3(&cols, fs, p, &resume) {
                Ok(o) => ((o.rps, o.point), o.fin),
                Err(_) => {
                    let _ = ffi::clear_error();
                    host_tail3(level1(), fs)?
                }
            }
        }
    } else {
        host_tail3(level1(), fs)?
    };
    drop(st);
    let (trps, tpt) = tail;
    let mut rps = Vec::with_capacity(trps.len() + 1);
    rps.push(rp0);
    rps.extend(trps);
    let mut point = Vec::with_capacity(tpt.len() + 1);
    point.push(r);
    point.extend(tpt);
    Ok((rp0[0] + rp0[1], Sumcheck3ExtProof { round_polys: rps }, point, fin[0], fin[1], fin[2]))
}

/// Device buffers of a stacked run, allocated before the first `fs`.
struct Stacked {
    out: DevBuf<E>,
    _scratch: DevBuf<u64>,
    _msg: DevBuf<u64>,
    _lease: Lease,
}

fn stacked_setup<const N: usize>(r0: &Round0<'_, N>, n: usize, mask: u32, tl: usize) -> DevResult<(Stacked, [E; 4])> {
    if fault(Fault::Upload) {
        return Err(DevErr::Cuda { rc: -100, at: "k3: injected upload fault" });
    }
    let lease = lease()?;
    let ctx = take_ctx()?;
    let out = DevBuf::<E>::alloc(3 * tl, Class::Work)?;
    let scratch = DevBuf::<u64>::alloc(stacked_scratch_words(n), Class::Work)?;
    let msg = DevBuf::<u64>::zeroed(MB_WORDS, Class::Work)?;
    if fault(Fault::StackedMsg) {
        return Err(DevErr::Cuda { rc: -100, at: "k3: injected stacked msg fault" });
    }
    // SAFETY: the twin's entry writes MB_WORDS u64 to d_msg8 on stream 0.
    rc(
        unsafe { (r0.msg)(r0.ctx, n, mask, scratch.ptr() as *mut u64, msg.ptr() as *mut u64, Stream::main().raw()) },
        "k3 stacked msg",
    )?;
    let seq = ctx.mb.next_seq();
    let posted = if fault(Fault::StackedNoPost) { seq.wrapping_add(1 << 40) } else { seq };
    // SAFETY: msg holds MB_WORDS u64; the mailbox is live.
    rc(unsafe { ffi::zkml_1to1_k3_post8(msg.ptr(), ctx.mb.dev_ptr(), posted, Stream::main().raw()) }, "k3 post8")?;
    ctx.mb.spin(seq, WAIT_LIMIT)?;
    let rp0 = rp4_of(ctx.mb.read::<MB_WORDS>())?;
    put_ctx(ctx);
    Ok((Stacked { out, _scratch: scratch, _msg: msg, _lease: lease }, rp0))
}

/// `k3::scratch_bytes(n)` of `k3.cuh` in u64 words.
fn stacked_scratch_words(n: usize) -> usize {
    // SAFETY: a pure size query.
    unsafe { ffi::zkml_1to1_k3_stacked_scratch_bytes(n) }.div_ceil(8)
}

/// The host rounds of `prove3_ext_tail` from level-1 folds (round_poly3_ext).
#[allow(clippy::type_complexity)]
fn host_tail3(mut v: [Vec<E>; 3], fs: Fs3<'_>) -> DevResult<((Vec<[E; 4]>, Vec<E>), [E; 3])> {
    let (mut rps, mut pt) = (Vec::new(), Vec::new());
    while v[0].len() > 1 {
        let rp = crate::sumcheck_ext::round_poly3_ext(&v[0], &v[1], &v[2]);
        let r = fs(&rp);
        rps.push(rp);
        pt.push(r);
        v = fold3(&v, r);
    }
    Ok(((rps, pt), [first(&v[0])?, first(&v[1])?, first(&v[2])?]))
}

// ---- eq, fold, MLE, restrict ----------------------------------------

/// == `zkml_reduction::goldilocks::eq_weights` (bit `j` of the index is `point[j]`).
pub fn eq(point: &[E], s: Stream) -> DevResult<DevBuf<E>> {
    if point.len() >= 48 {
        return Err(DevErr::Shape("k3::eq: too many variables"));
    }
    let _l = lease()?;
    let pt = DevBuf::upload(point, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(1usize << point.len(), Class::Work)?;
    // SAFETY: pt holds point.len() elements, out 2^len.
    rc(unsafe { ffi::zkml_1to1_k3_eq(pt.ptr(), point.len(), out.ptr_mut(), s.raw()) }, "k3::eq")?;
    s.sync()?;
    Ok(out)
}

/// == `fold_ext`: `x[2k] + r (x[2k+1] - x[2k])`, length `x.len() / 2`.
pub fn fold(x: &DevView<E>, r: E, s: Stream) -> DevResult<DevBuf<E>> {
    fold_any(x.ptr(), x.len(), false, r, s)
}

/// == `fold_base_by_ext`.
pub fn fold_base(x: &DevView<B>, r: E, s: Stream) -> DevResult<DevBuf<E>> {
    fold_any(x.ptr(), x.len(), true, r, s)
}

fn fold_any(x: *const u64, len: usize, base: bool, r: E, s: Stream) -> DevResult<DevBuf<E>> {
    let _l = lease()?;
    let mut out = DevBuf::<E>::alloc(len / 2, Class::Work)?;
    if len / 2 == 0 {
        return Ok(out);
    }
    let rl: S = e_limbs(&r);
    // SAFETY: x holds len elements, out len / 2; rl holds EXT_D limbs.
    rc(unsafe { ffi::zkml_1to1_k3_fold(x, len, base as i32, rl.as_ptr(), out.ptr_mut(), s.raw()) }, "k3::fold")?;
    s.sync()?;
    Ok(out)
}

/// == `eval_base_at_ext_multi`: each point folds `x` fully (point 0 first).
pub fn mle_base(x: &DevView<B>, points: &[Vec<E>], s: Stream) -> DevResult<Vec<E>> {
    points.iter().map(|p| mle_any(x.ptr(), x.len(), true, p, s)).collect()
}

/// == `eval_ext_mle`: fold by each coordinate, element 0.
pub fn mle_ext(x: &DevView<E>, point: &[E], s: Stream) -> DevResult<E> {
    mle_any(x.ptr(), x.len(), false, point, s)
}

fn mle_any(x: *const u64, len: usize, base: bool, point: &[E], s: Stream) -> DevResult<E> {
    let Some((r0, rest)) = point.split_first() else {
        // eval_base_at_ext panics at an empty point; eval_ext_mle gives x[0].
        return if base { Err(DevErr::Shape("k3::mle_base: empty point")) } else { mle_first(x, len, s) };
    };
    let mut cur = fold_any(x, len, base, *r0, s)?;
    for &r in rest {
        cur = fold_any(cur.ptr(), cur.len(), false, r, s)?;
    }
    if cur.is_empty() {
        return Err(DevErr::Shape("k3::mle: point longer than log2(len)"));
    }
    first(&cur.download()?)
}

/// `mle_ext` at an empty point: `x[0]`, as the oracle's `cur[0]` with no fold.
fn mle_first(x: *const u64, len: usize, s: Stream) -> DevResult<E> {
    if len == 0 {
        return Err(DevErr::Shape("k3::mle: empty table"));
    }
    let _l = lease()?;
    let mut out = DevBuf::<E>::alloc(1, Class::Work)?;
    // SAFETY: x holds len >= 1 elements, out one E.
    rc(unsafe { ffi::zkml_1to1_k3_first(x, 0, out.ptr_mut(), s.raw()) }, "k3::mle first")?;
    s.sync()?;
    first(&out.download()?)
}

/// == `restrict_base_by_ext` (`m` row-major `rows x cols`).
pub fn restrict(
    m: &DevView<B>,
    eq: &DevView<E>,
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    s: Stream,
) -> DevResult<DevBuf<E>> {
    let n_eq = if collapse_rows { rows } else { cols };
    if rows.checked_mul(cols) != Some(m.len()) || eq.len() != n_eq {
        return Err(DevErr::Shape("k3::restrict: shape"));
    }
    let _l = lease()?;
    let mut out = DevBuf::<E>::alloc(if collapse_rows { cols } else { rows }, Class::Work)?;
    // SAFETY: m holds rows * cols, eq n_eq, out the output axis.
    rc(
        unsafe { ffi::zkml_1to1_k3_restrict(m.ptr(), eq.ptr(), rows, cols, collapse_rows as i32, out.ptr_mut(), s.raw()) },
        "k3::restrict",
    )?;
    s.sync()?;
    Ok(out)
}

/// == `rlc_ext_gpu`: `out[i] = sum_t coef_t buf_t[i]`, all terms one length.
pub fn rlc(terms: &[(E, &DevView<E>)], s: Stream) -> DevResult<DevBuf<E>> {
    let n = terms.first().map(|t| t.1.len()).ok_or(DevErr::Shape("k3::rlc: no terms"))?;
    if terms.iter().any(|t| t.1.len() != n) {
        return Err(DevErr::Shape("k3::rlc: lengths differ"));
    }
    let _l = lease()?;
    let ptrs: Vec<u64> = terms.iter().map(|t| t.1.ptr() as u64).collect();
    let coefs: Vec<E> = terms.iter().map(|t| t.0).collect();
    let (dp, dc) = (DevBuf::upload(&ptrs, Class::Work)?, DevBuf::upload(&coefs, Class::Work)?);
    let mut out = DevBuf::<E>::alloc(n, Class::Work)?;
    // SAFETY: dp holds terms.len() device pointers of n elements each.
    rc(
        unsafe { ffi::zkml_1to1_k3_rlc(dp.ptr() as *const *const u64, dc.ptr(), terms.len(), n, out.ptr_mut(), s.raw()) },
        "k3::rlc",
    )?;
    s.sync()?;
    Ok(out)
}

// ---- hooks -------------------------------------------------------------------

/// H1 (`stark/attn/ext.rs`, `prove_ext_dispatch`) and H2 (`sumcheck_ext.rs`,
/// `prove_ext_accel`). n = 0 or a bad shape: `None` before any device work.
#[allow(clippy::type_complexity)]
pub fn hook_prove_ext(f: &[E], g: &[E], t: &mut Transcript) -> Option<(E, SumcheckExtProof, Vec<E>, E, E)> {
    if f.len() != g.len() || f.len() < 2 || !f.len().is_power_of_two() {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.k3.sc2");
    let r = crate::profile::timed("sub.1to1.k3.sc2", || {
        let mut fs = fs2(t);
        prove2_inner(Src::Host(f), Src::Host(g), &mut fs, &mut p)
    });
    match r {
        Ok(s) => Some((s.claimed_sum, s.proof, s.point, s.f_final, s.g_final)),
        Err(_) => {
            let _ = ffi::clear_error();
            None
        }
    }
}

/// H3 (`sumcheck_ext.rs`, `prove3_ext_stacked`): the tail after round 0, as
/// `prove3_ext` on the folds. Folded length < 2: `None` before any device work.
#[allow(clippy::type_complexity)]
pub fn hook_zc_tail(folds: &[Vec<E>; 3], t: &mut Transcript) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let len = folds[0].len();
    if len < 2 || !len.is_power_of_two() || folds.iter().any(|v| v.len() != len) {
        return None;
    }
    let mut p = TwinProbe::new("sub.1to1.k3.zc_tail");
    let r = crate::profile::timed("sub.1to1.k3.zc_tail", || {
        let mut fs = fs3(t);
        prove3_inner([Src::Host(&folds[0]), Src::Host(&folds[1]), Src::Host(&folds[2])], &mut fs, &mut p)
    });
    match r {
        Ok(s) => Some((s.claimed_sum, s.proof, s.point, s.finals[0], s.finals[1], s.finals[2])),
        Err(_) => {
            let _ = ffi::clear_error();
            None
        }
    }
}

/// `hook_k3_batch` (`prove_batch_instances_ext`, after the pin's sums absorb
/// and alpha squeeze): the round loop on the device. Returns (round polys,
/// point, f finals, g finals). n = 0 or a bad shape: `None` before any work.
#[allow(clippy::type_complexity)]
pub fn hook_batch(
    fs: &[Vec<E>],
    gs: &[Vec<E>],
    powers: &[E],
    t: &mut Transcript,
) -> Option<(Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>)> {
    let len = fs.first().map(|v| v.len())?;
    if gs.len() != fs.len() || powers.len() != fs.len() || len < 2 || !len.is_power_of_two() {
        return None;
    }
    if fs.iter().chain(gs).any(|v| v.len() != len) {
        return None;
    }
    let fa: Vec<Src<'_, E>> = fs.iter().map(|v| Src::Host(v.as_slice())).collect();
    let ga: Vec<Src<'_, E>> = gs.iter().map(|v| Src::Host(v.as_slice())).collect();
    let mut p = TwinProbe::new("sub.1to1.k3.batch");
    let r = crate::profile::timed("sub.1to1.k3.batch", || {
        let mut f2 = fs2(t);
        prove2_batched_inner(&fa, &ga, powers, &mut f2, &mut p)
    });
    match r {
        Ok(v) => Some(v),
        Err(_) => {
            let _ = ffi::clear_error();
            None
        }
    }
}

/// Secret intermediate partial-sum buffer: `Class::Secret`, never downloaded,
/// scrubbed on `Stream::main()` on drop.
struct ScrubBuf(DevBuf<u64>);

impl ScrubBuf {
    fn alloc(words: usize) -> DevResult<Self> {
        Ok(Self(DevBuf::<u64>::alloc(words, Class::Secret)?))
    }

    fn ptr_mut(&mut self) -> *mut u64 {
        self.0.ptr() as *mut u64
    }
}

/// `sum_i f_h[i] g_h[i]` for each of m resident instances: 2 launches, 1 pointer
/// upload, 1 result copy (public final sums only), a stream sync (no device-wide sync).
pub fn dot_sums_dev(fp: &[usize], gp: &[usize], len: usize) -> DevResult<Vec<E>> {
    #[cfg(all(test, feature = "cuda_kernels"))]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    let m = fp.len();
    if m == 0 || gp.len() != m || len == 0 {
        return Err(DevErr::Shape("k3 dot: instance counts differ"));
    }
    let nb = (len / (T_DOT * 16)).clamp(1, 1024);
    let n_part = EXT_D
        .checked_mul(m)
        .and_then(|v| v.checked_mul(nb))
        .ok_or(DevErr::Shape("k3 dot: partial buffer size overflows"))?;
    let n_out = EXT_D.checked_mul(m).ok_or(DevErr::Shape("k3 dot: output size overflows"))?;
    let mut ptrs: Vec<u64> = Vec::with_capacity(2 * m);
    ptrs.extend(fp.iter().map(|&p| p as u64));
    ptrs.extend(gp.iter().map(|&p| p as u64));
    let dptrs = DevBuf::<u64>::upload_on(&ptrs, Class::Work, Stream::main())?;
    let mut part = ScrubBuf::alloc(n_part)?;
    let out = DevBuf::<u64>::alloc(n_out, Class::Work)?;
    // SAFETY: ptrs holds 2m device pointers of buffers of len ext elements;
    // part holds m * nb secret block partials (Class::Secret, scrubbed on drop, never downloaded);
    // out holds m final public claimed sums.
    let e = unsafe {
        crate::gpu1to1::portdev::zkml_1to1_pdev_dot(
            dptrs.ptr(),
            m,
            len,
            nb,
            part.ptr_mut(),
            out.ptr() as *mut u64,
            Stream::main().raw(),
        )
    };
    rc(e, "k3 dot launch")?;
    // download_on waits on the stream: only the m public claimed sums reach the host.
    crate::gpu1to1::ak3_mem::note_d2h(8 * n_out); // D2H-SITE portdev_dot_sums
    let words = out.download_on(Stream::main())?;
    drop(part);
    words.chunks_exact(EXT_D).map(to_e).collect()
}

const T_DOT: usize = 256;

/// Clears a pending CUDA error left by a refused dot launch.
pub fn clear_pending_error() {
    let _ = ffi::clear_error();
}

/// The batched round loop on resident operands: no host copy, so a device failure
/// after round 0 cannot resume on the host and is returned as an error (the caller
/// aborts by name; the transcript has moved).
#[allow(clippy::type_complexity)]
pub fn prove2_batched_dev(
    fv: &[DevView<E>],
    gv: &[DevView<E>],
    w: &[E],
    fs: Fs2<'_>,
) -> Result<(Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>), PdErr> {
    let m = fv.len();
    if m == 0 || gv.len() != m || w.len() != m {
        return Err(PdErr::Setup(DevErr::Shape("k3 batch: instance counts differ")));
    }
    let len = fv[0].len();
    if fv.iter().chain(gv).any(|v| v.len() != len) {
        return Err(PdErr::Setup(DevErr::Shape("k3 batch: operand lengths differ")));
    }
    let n = match log2_exact(len) {
        Some(n) if n >= 1 => n,
        _ => return Err(PdErr::Setup(DevErr::Shape("k3 batch: length is not 2^n, n >= 1"))),
    };
    let dev = DevB::new_dev(fv, gv, w, len).map_err(PdErr::Setup)?;
    // Setup ends with round 0: nothing has reached the transcript before its message.
    let rp0 = match dev.msg0().and_then(|m0| rp_of(m0, false)) {
        Ok(v) => v,
        Err(e) => {
            let _ = ffi::clear_error();
            dev.release();
            return Err(PdErr::Setup(e));
        }
    };
    let mut run = || -> DevResult<(Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>)> {
        let mut rps = Vec::with_capacity(n);
        let mut point = Vec::with_capacity(n);
        point.push(fs(&rp0));
        rps.push(rp0);
        for i in 1..n {
            let rp = rp_of(dev.msg(i, point[i - 1])?, false)?;
            point.push(fs(&rp));
            rps.push(rp);
        }
        let (ff, gf) = dev.finals(n, point[n - 1])?;
        Ok((rps, point, ff, gf))
    };
    let out = run();
    if out.is_err() {
        let _ = ffi::clear_error();
    }
    dev.release();
    out.map_err(PdErr::Run)
}

/// Where the device batch loop failed: `Setup` before the first round message
/// reached the transcript (the caller may continue on the host), `Run` after.
#[derive(Debug)]
pub enum PdErr {
    Setup(DevErr),
    Run(DevErr),
}

/// A resident operand: the pin's device copy as a view (no upload) with the
/// host mirror as the resume source, else the host mirror alone. The matrix
/// handle keeps the view's memory alive. A lazy operand with no handle: `None`.
#[allow(clippy::type_complexity)]
fn res_src(
    d: &crate::gpu_pipeline::DeviceResident<E>,
) -> Option<(Src<'_, E>, Option<std::sync::Arc<crate::gpu_ntt::GpuMatrix>>)> {
    let len = d.len();
    let host = if d.is_absent() { None } else { Some(d.host_view()).filter(|v| v.len() == len) };
    match d.device_handle() {
        Some(h) if h.len_u64() == EXT_D * len => {
            let dev = DevView::from_raw(h.dev_ptr() as usize, len, Class::Persist);
            Some((Src::Dev { dev, host }, Some(h)))
        }
        _ => host.map(|v| (Src::Host(v), None)),
    }
}

/// `hook_k3_res2` (`GpuPipeline::sumcheck_resident`): `prove_ext` on the
/// resident operands. n = 0 or a bad shape: `None` before any device work.
#[allow(clippy::type_complexity)]
pub fn hook_sumcheck_resident(
    f: &crate::gpu_pipeline::DeviceResident<E>,
    g: &crate::gpu_pipeline::DeviceResident<E>,
    t: &mut Transcript,
) -> Option<(E, SumcheckExtProof, Vec<E>, E, E)> {
    let len = f.len();
    if g.len() != len || len < 2 || !len.is_power_of_two() {
        return None;
    }
    let ((sf, _hf), (sg, _hg)) = (res_src(f)?, res_src(g)?);
    let mut p = TwinProbe::new("sub.1to1.k3.res2");
    let r = crate::profile::timed("sub.1to1.k3.res2", || {
        let mut fs = fs2(t);
        prove2_inner(sf, sg, &mut fs, &mut p)
    });
    match r {
        Ok(s) => Some((s.claimed_sum, s.proof, s.point, s.f_final, s.g_final)),
        Err(_) => {
            let _ = ffi::clear_error();
            None
        }
    }
}

/// `hook_k3_res3` (`GpuPipeline::sumcheck3_resident`): `prove3_ext` on the
/// resident operands. n = 0 or a bad shape: `None` before any device work.
#[allow(clippy::type_complexity)]
pub fn hook_sumcheck3_resident(
    f: &crate::gpu_pipeline::DeviceResident<E>,
    g: &crate::gpu_pipeline::DeviceResident<E>,
    h: &crate::gpu_pipeline::DeviceResident<E>,
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let len = f.len();
    if g.len() != len || h.len() != len || len < 2 || !len.is_power_of_two() {
        return None;
    }
    let ((sf, _hf), (sg, _hg), (sh, _hh)) = (res_src(f)?, res_src(g)?, res_src(h)?);
    let mut p = TwinProbe::new("sub.1to1.k3.res3");
    let r = crate::profile::timed("sub.1to1.k3.res3", || {
        let mut fs = fs3(t);
        prove3_inner([sf, sg, sh], &mut fs, &mut p)
    });
    match r {
        Ok(s) => Some((s.claimed_sum, s.proof, s.point, s.finals[0], s.finals[1], s.finals[2])),
        Err(_) => {
            let _ = ffi::clear_error();
            None
        }
    }
}
