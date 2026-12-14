//! R-12 (b0): the host Secret store (spec section 5).
//!
//! Before C4, the encodings and messages of a commitment leave the device
//! after its root absorb and come back for each opening; under design
//! option H the pads stay here too. Each entry is pinned host memory (never
//! swapped) carved from a pool of chunks. A chunk is an anonymous map with
//! huge pages advised, kept out of fork children and core dumps, faulted in
//! by rayon, then `cudaHostRegister`ed. If that fails, the chunk is a
//! `cudaHostAlloc` with the same fork and dump advice, or a named refusal. The
//! pool keeps its chunks until `trim` (end of PROVE) or teardown, so the hot
//! path makes no pin or unpin call. Drop scrubs every byte of the entry, then
//! gives its range back (coalesced, `model::k2::Arena`). Trim and teardown
//! scrub every byte an idle chunk ever handed out before the chunk goes back
//! to the OS. Transfers go through the (d) ring on the caller's stream.
//!
//! R-10: `setup(cap)` sets the bound of pinned bytes (live and free); a new
//! chunk past it first releases the idle chunks, then is refused
//! (`OverCap`). Without a cap the pool grows to the peak and stays there.
//!
//! `Held<T>` is the prover state's typed form: the message, pad and
//! codeword of a Ligero commitment from its commit to its drop. With the
//! slab on it is a store entry; off, it is the pin's plain `Vec`. With the
//! slab on but no store entry (a refused chunk, the cap, a rayon worker) it
//! is a `Vec` scrubbed on drop; gate mode counts a refused entry as a
//! mismatch, so the privacy gates fail when a secret leaves the store.
//!
//! A registered commitment (H8, H9) keeps no device copy of its message
//! while the store is on (`device_msg`): its openings use the host arm.
//!
//! `PageCopy<T>` is a pageable host copy of secret bytes that a download
//! needs when the store cannot take them (store off, a rayon worker): it is
//! scrubbed on every drop, unwind included, and gate mode reads it back. A
//! site that makes one with the store on counts a mismatch in gate mode.
//!
//! Exit line: `[1TO1-HSTORE] cap= pinned= peak_live= puts= gets= reused=
//! scrub_bytes= live_at_exit= held= heap_worker= heap_err= msg_dev_kept=
//! msg_dev_dropped= chunks= chunk_alloc= chunk_frees= peak_pinned= chunk_ms=
//! free_ms= give_err= free_err= trims= trim_frees= advise_err=
//! slot_advise_err= page_copies= page_bytes= page_on=`, at process
//! exit, if the store was used. Each `trim` that frees a chunk prints
//! `[1TO1-HSTORE-TRIM]`.

use super::{Origin, SecretBuf, Stream, lock, on_worker, scrub, xfer};
use crate::gpu1to1::core::{DevElem, DevErr, DevResult};
use crate::gpu1to1::k2_ffi as ffi;
use crate::gpu1to1::model::k2::{Arena, IdleChunk};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// What an entry holds (R-12 (b0)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Message,
    Encoding,
    Pad,
}

/// How a chunk was pinned.
const TAG_REGISTERED: u8 = 1;
const TAG_HOST_ALLOC: u8 = 2;
/// A copy at or past this many bytes runs over rayon.
const COPY_PAR: usize = 4 << 20;

struct Store {
    cap: Option<usize>,
    arena: Arena,
    live: usize,
    peak_live: usize,
    peak_pinned: usize,
}

static STORE: Mutex<Store> =
    Mutex::new(Store { cap: None, arena: Arena::new(), live: 0, peak_live: 0, peak_pinned: 0 });
static PUTS: AtomicU64 = AtomicU64::new(0);
static GETS: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static SCRUB_BYTES: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static HEAP_WORKER: AtomicU64 = AtomicU64::new(0);
static HEAP_ERR: AtomicU64 = AtomicU64::new(0);
static MSG_DEV_KEPT: AtomicU64 = AtomicU64::new(0);
/// C4: commitments made from now on keep no device copy of their message
/// (their openings use the host arm), whether or not the store is on.
static DROP_DEV_MSG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the weight commitments of a multi-layer proof.
pub fn set_drop_device_msg(on: bool) {
    DROP_DEV_MSG.store(on, Ordering::Relaxed);
}
static MSG_DEV_DROPPED: AtomicU64 = AtomicU64::new(0);
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static CHUNK_ALLOC: AtomicU64 = AtomicU64::new(0);
static CHUNK_FREES: AtomicU64 = AtomicU64::new(0);
static CHUNK_NS: AtomicU64 = AtomicU64::new(0);
static FREE_NS: AtomicU64 = AtomicU64::new(0);
static GIVE_ERR: AtomicU64 = AtomicU64::new(0);
static FREE_ERR: AtomicU64 = AtomicU64::new(0);
static TRIMS: AtomicU64 = AtomicU64::new(0);
static TRIM_FREES: AtomicU64 = AtomicU64::new(0);
static ADVISE_ERR: AtomicU64 = AtomicU64::new(0);
static PAGE_COPIES: AtomicU64 = AtomicU64::new(0);
static PAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static PAGE_ON: AtomicU64 = AtomicU64::new(0);

/// Sets the R-10 bound of pinned bytes; `None` is no bound.
pub fn setup(cap: Option<usize>) {
    lock(&STORE).cap = cap;
}

/// (cap, pinned, live, peak_live) in bytes.
pub fn usage() -> (Option<usize>, usize, usize, usize) {
    let g = lock(&STORE);
    (g.cap, g.arena.pinned(), g.live, g.peak_live)
}

/// (held, heap_worker, heap_err): `Held` entries made in the store, and
/// those left in a `Vec` with the flag on (made on a worker; no pinned room).
pub fn held_counts() -> (u64, u64, u64) {
    (HELD.load(Ordering::Relaxed), HEAP_WORKER.load(Ordering::Relaxed), HEAP_ERR.load(Ordering::Relaxed))
}

/// (puts, gets, reused, scrub_bytes).
pub fn counts() -> (u64, u64, u64, u64) {
    (
        PUTS.load(Ordering::Relaxed),
        GETS.load(Ordering::Relaxed),
        REUSED.load(Ordering::Relaxed),
        SCRUB_BYTES.load(Ordering::Relaxed),
    )
}

/// (chunks made, of them by `cudaHostAlloc`, chunks freed): the pin calls.
pub fn chunk_counts() -> (u64, u64, u64) {
    (CHUNKS.load(Ordering::Relaxed), CHUNK_ALLOC.load(Ordering::Relaxed), CHUNK_FREES.load(Ordering::Relaxed))
}

/// `cudaHostAlloc` chunks refused because the advice failed.
pub fn advise_refusals() -> u64 {
    ADVISE_ERR.load(Ordering::Relaxed)
}

/// (copies, bytes, made with the store on): `PageCopy` values made.
pub fn page_counts() -> (u64, u64, u64) {
    (PAGE_COPIES.load(Ordering::Relaxed), PAGE_BYTES.load(Ordering::Relaxed), PAGE_ON.load(Ordering::Relaxed))
}

/// Device tests: called with each `PageCopy`'s bytes after the scrub.
#[cfg(test)]
pub(crate) static PAGE_HOOK: Mutex<Option<fn(&[u8])>> = Mutex::new(None);

/// A pageable host copy of secret bytes (R-SC3): zeroed at birth, so the
/// guard exists before the first secret byte; scrubbed on every drop.
pub struct PageCopy<T: Copy + 'static> {
    v: Vec<T>,
}

impl<T: Copy + 'static> PageCopy<T> {
    /// Takes `v` (scrubbed on drop from here on) and counts it.
    pub fn adopt(v: Vec<T>) -> PageCopy<T> {
        let bytes = v.len() * std::mem::size_of::<T>();
        if bytes > 0 {
            PAGE_COPIES.fetch_add(1, Ordering::Relaxed);
            PAGE_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        PageCopy { v }
    }

    /// As `adopt`, for a site the store should have taken: with the store on
    /// it counts `page_on`, and in gate mode a mismatch at `at`.
    pub fn bypassing_store(v: Vec<T>, at: &'static str) -> PageCopy<T> {
        if !v.is_empty() && std::mem::size_of::<T>() > 0 && on() {
            PAGE_ON.fetch_add(1, Ordering::Relaxed);
            if crate::gpu1to1::flags::gate_mode() {
                super::count_mismatched(at);
            }
        }
        PageCopy::adopt(v)
    }
}

impl<T: Copy + Default + Send + 'static> PageCopy<T> {
    /// `n` zero elements in a `backend::d2h_dest` buffer.
    pub fn of_len(n: usize) -> PageCopy<T> {
        PageCopy::adopt(crate::backend::d2h_dest::<T>(n))
    }
}

impl<T: Copy + 'static> std::ops::Deref for PageCopy<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v
    }
}

impl<T: Copy + 'static> std::ops::DerefMut for PageCopy<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.v
    }
}

impl<T: Copy + 'static> Drop for PageCopy<T> {
    fn drop(&mut self) {
        let bytes = self.v.len() * std::mem::size_of::<T>();
        if bytes == 0 {
            return;
        }
        // SAFETY: `v` holds `bytes` bytes of a `Copy` type, freed after this.
        let b = unsafe { std::slice::from_raw_parts_mut(self.v.as_mut_ptr() as *mut u8, bytes) };
        scrub(b);
        if crate::gpu1to1::flags::gate_mode() && b.iter().any(|&x| x != 0) {
            super::count_mismatched("host_store.page_copy_not_scrubbed");
        }
        #[cfg(test)]
        if let Some(f) = *lock(&PAGE_HOOK) {
            f(b);
        }
    }
}

/// Writes 1 word per page of a fresh map, so every page is resident.
fn touch(p: usize, bytes: usize) {
    use rayon::prelude::*;
    (0..bytes.div_ceil(4096)).into_par_iter().with_min_len(4096).for_each(|i| {
        // SAFETY: page `i` of the `bytes` mapped read-write by `host_map`.
        unsafe { std::ptr::write_volatile((p + i * 4096) as *mut u64, 0) };
    });
}

/// A pinned chunk of `bytes`: mapped, faulted in and registered, or else
/// `cudaHostAlloc` with the same advice. Fresh pages are zero either way.
fn new_chunk(bytes: usize) -> DevResult<(usize, u8)> {
    let t0 = Instant::now();
    let mut p: *mut c_void = std::ptr::null_mut();
    let mut tag = 0u8;
    // SAFETY: `p` is a valid out pointer.
    if unsafe { ffi::zkml_1to1_k2_host_map(&mut p, bytes) } == 0 && !p.is_null() {
        touch(p as usize, bytes);
        // SAFETY: `p` maps `bytes` read-write.
        if unsafe { ffi::zkml_1to1_k2_host_register(p, bytes) } == 0 {
            tag = TAG_REGISTERED;
        } else {
            let _ = ffi::clear_error();
            // SAFETY: the map made above, never handed out.
            let _ = unsafe { ffi::zkml_1to1_k2_host_unmap(p, bytes) };
        }
    }
    if tag == 0 {
        p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out pointer.
        let rc = unsafe { ffi::zkml_1to1_k2_host_alloc(&mut p, bytes) };
        if rc != 0 || p.is_null() {
            let _ = ffi::clear_error();
            return Err(DevErr::Alloc { bytes, rc });
        }
        // SAFETY: `p` holds `bytes` pinned bytes made above.
        let adv = unsafe { ffi::zkml_1to1_k2_host_advise(p, bytes) };
        if adv != 0 {
            // SAFETY: the chunk made above, never handed out.
            let _ = unsafe { ffi::zkml_1to1_k2_host_free(p, bytes) };
            let _ = ffi::clear_error();
            ADVISE_ERR.fetch_add(1, Ordering::Relaxed);
            let at = "k2::host_store: cudaHostAlloc chunk refused MADV_DONTFORK/DONTDUMP";
            return Err(DevErr::Cuda { rc: adv, at });
        }
        tag = TAG_HOST_ALLOC;
        CHUNK_ALLOC.fetch_add(1, Ordering::Relaxed);
    }
    CHUNKS.fetch_add(1, Ordering::Relaxed);
    CHUNK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok((p as usize, tag))
}

/// Scrubs every byte the chunk handed out, then gives it back to the OS.
fn free_chunk(c: IdleChunk) {
    let t0 = Instant::now();
    // SAFETY: `hw <= len` bytes of the chunk, no entry live in it.
    scrub(unsafe { std::slice::from_raw_parts_mut(c.base as *mut u8, c.hw) });
    let p = c.base as *mut c_void;
    // SAFETY: a chunk made by `new_chunk` with this tag and length.
    let rc = unsafe {
        if c.tag == TAG_REGISTERED {
            let r = ffi::zkml_1to1_k2_host_unregister(p);
            let u = ffi::zkml_1to1_k2_host_unmap(p, c.len);
            if r != 0 { r } else { u }
        } else {
            ffi::zkml_1to1_k2_host_free(p, c.len)
        }
    };
    // The bytes are scrubbed, so a failed unpin (CUDA unloading) leaks none.
    if rc != 0 {
        let _ = ffi::clear_error();
        FREE_ERR.fetch_add(1, Ordering::Relaxed);
    }
    CHUNK_FREES.fetch_add(1, Ordering::Relaxed);
    FREE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// A pinned block for `bytes` (owner thread): free room in the pool first,
/// else a new chunk. Past the cap the idle chunks go first, then `OverCap`.
fn take(bytes: usize) -> DevResult<usize> {
    if bytes == 0 {
        return Err(DevErr::Shape("k2::host_store: empty entry"));
    }
    let mut g = lock(&STORE);
    if let Some(p) = g.arena.take(bytes) {
        REUSED.fetch_add(1, Ordering::Relaxed);
        g.live += bytes;
        g.peak_live = g.peak_live.max(g.live);
        return Ok(p);
    }
    let room = |g: &Store| g.cap.map(|c| c.saturating_sub(g.arena.pinned()));
    let size = match g.arena.next_chunk(bytes, room(&g)) {
        Some(s) => s,
        None => {
            let cap = g.cap.unwrap_or(0);
            let idle = g.arena.drain_idle();
            let next = g.arena.next_chunk(bytes, room(&g));
            drop(g);
            idle.into_iter().for_each(free_chunk);
            let Some(s) = next else { return Err(DevErr::OverCap { bytes, cap }) };
            g = lock(&STORE);
            s
        }
    };
    // The chunk is made unlocked: only the owner thread takes, so the free
    // room seen above cannot shrink meanwhile.
    drop(g);
    let (base, tag) = new_chunk(size)?;
    let mut g = lock(&STORE);
    g.arena.add_chunk(base, size, tag);
    g.peak_pinned = g.peak_pinned.max(g.arena.pinned());
    let p = g.arena.take(bytes).ok_or(DevErr::Shape("k2::host_store: a new chunk did not fit its entry"))?;
    g.live += bytes;
    g.peak_live = g.peak_live.max(g.live);
    Ok(p)
}

/// Copies `src` into `dst` (equal lengths), over rayon when large.
fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    if src.len() >= 2 * COPY_PAR {
        use rayon::prelude::*;
        dst.par_chunks_mut(COPY_PAR).zip(src.par_chunks(COPY_PAR)).for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        dst.copy_from_slice(src);
    }
}

/// One stored secret: `bytes` of packed elements in pinned host memory.
pub struct HostSecret {
    ptr: usize,
    bytes: usize,
    len: usize,
    kind: Kind,
}

// SAFETY: the pinned block is owned by this value only.
unsafe impl Send for HostSecret {}

impl HostSecret {
    fn new(bytes: usize, len: usize, kind: Kind) -> DevResult<HostSecret> {
        if on_worker() {
            return Err(DevErr::Shape("k2::host_store on a rayon worker"));
        }
        Ok(HostSecret { ptr: take(bytes)?, bytes, len, kind })
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` holds `bytes` pinned bytes owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }

    fn slice(&self) -> &[u8] {
        // SAFETY: as `slice_mut`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
    }

    /// R-12 (b0): the device secret `src` into the store on `s` (the ring
    /// syncs `s` per chunk, so no copy is in flight on return).
    pub fn from_device_on<T: DevElem>(src: &SecretBuf<T>, kind: Kind, s: Stream) -> DevResult<HostSecret> {
        let (dp, bytes) = src.dev_bytes_on(s)?;
        let mut h = HostSecret::new(bytes, bytes / T::BYTES.max(1), kind)?;
        let dst = h.slice_mut();
        xfer::d2h_ring(dp, bytes, xfer::chunk_for(T::BYTES), s, |off, b| {
            dst[off..off + b.len()].copy_from_slice(b);
            Ok(())
        })?;
        PUTS.fetch_add(1, Ordering::Relaxed);
        Ok(h)
    }

    /// A host-drawn secret (a pad) into the store; the caller scrubs `host`.
    pub fn from_host<T: DevElem>(host: &[T], kind: Kind) -> DevResult<HostSecret> {
        let n = host.len().checked_mul(T::BYTES).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        let mut h = HostSecret::new(n, host.len(), kind)?;
        T::pack(host, h.slice_mut());
        PUTS.fetch_add(1, Ordering::Relaxed);
        Ok(h)
    }

    /// R-12 (b0), (d): back to the device on `s` for an opening, into the
    /// slab when it is on (a region of the caller's).
    pub fn upload_on<T: DevElem>(&self, origin: Origin, s: Stream) -> DevResult<SecretBuf<T>> {
        if self.len.checked_mul(T::BYTES) != Some(self.bytes) {
            return Err(DevErr::Shape("k2::host_store: element size differs from the stored bytes"));
        }
        let src = self.slice();
        let r = SecretBuf::upload_with(self.len, origin, s, |off, b| {
            b.copy_from_slice(&src[off..off + b.len()]);
            Ok(())
        });
        GETS.fetch_add(1, Ordering::Relaxed);
        r
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    /// The pinned address (device tests: the pinned check and reuse).
    pub fn host_ptr(&self) -> usize {
        self.ptr
    }
}

impl Drop for HostSecret {
    fn drop(&mut self) {
        scrub(self.slice_mut());
        SCRUB_BYTES.fetch_add(self.bytes as u64, Ordering::Relaxed);
        if crate::gpu1to1::flags::gate_mode() && self.slice().iter().any(|&x| x != 0) {
            super::count_mismatched("host_store.not_scrubbed");
        }
        give_back(self.ptr, self.bytes);
    }
}

/// Gives a scrubbed block back to the pool (no CUDA call).
fn give_back(ptr: usize, bytes: usize) {
    let mut g = lock(&STORE);
    if g.arena.give(ptr, bytes) {
        g.live -= bytes;
    } else {
        GIVE_ERR.fetch_add(1, Ordering::Relaxed);
        drop(g);
        super::count_mismatched("host_store.give_unknown");
    }
}

/// The store is on when the slab is (flag on and set up before proving).
pub fn on() -> bool {
    super::slab::ensure()
}

/// R-12 (b0): may a registered commitment keep a device copy of its
/// message? Not while the store is on; the answer is counted.
pub fn device_msg() -> bool {
    let keep = !on() && !DROP_DEV_MSG.load(Ordering::Relaxed);
    let c = if keep { &MSG_DEV_KEPT } else { &MSG_DEV_DROPPED };
    c.fetch_add(1, Ordering::Relaxed);
    keep
}

/// (kept, dropped): registered messages with and without a device copy.
pub fn msg_dev_counts() -> (u64, u64) {
    (MSG_DEV_KEPT.load(Ordering::Relaxed), MSG_DEV_DROPPED.load(Ordering::Relaxed))
}

/// A block `Held::fill` has not yet handed on: dropped (an `Err` or an
/// unwind out of the closure), it scrubs the block and gives it back.
struct FillGuard {
    ptr: usize,
    bytes: usize,
}

impl Drop for FillGuard {
    fn drop(&mut self) {
        // SAFETY: `bytes` pinned bytes taken for this guard, no other owner.
        scrub(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) });
        give_back(self.ptr, self.bytes);
    }
}

enum Repr<T> {
    Heap(Vec<T>),
    /// A secret the store did not take (store on): scrubbed on drop.
    Spill(Vec<T>),
    Pinned { ptr: usize, len: usize, kind: Kind },
}

/// A secret vector of the prover state (R-12 (b0)): a store entry, or with
/// the store off the pin's `Vec`. Reads as `[T]`.
pub struct Held<T: Copy + 'static> {
    repr: Repr<T>,
}

// SAFETY: a pinned block is owned by this value only and read through `&`.
unsafe impl<T: Copy + Send + 'static> Send for Held<T> {}
// SAFETY: as above; `&Held` gives only shared reads.
unsafe impl<T: Copy + Sync + 'static> Sync for Held<T> {}

fn bytes_of<T>(len: usize) -> Option<usize> {
    len.checked_mul(std::mem::size_of::<T>())
}

/// A secret the store refused stays in `v`, scrubbed on drop; gate mode
/// counts it as a mismatch.
fn spill_refused<T: Copy + 'static>(v: Vec<T>) -> Held<T> {
    HEAP_ERR.fetch_add(1, Ordering::Relaxed);
    if crate::gpu1to1::flags::gate_mode() {
        super::count_mismatched("host_store.secret_left_the_store");
    }
    Held { repr: Repr::Spill(v) }
}

impl<T: Copy + 'static> Held<T> {
    /// `v` into the store when it is on (`v` is scrubbed, then freed); else
    /// `v` itself. A message leaves the mirror first: its key is its address.
    pub fn store(mut v: Vec<T>, kind: Kind) -> Held<T> {
        if !on() || v.is_empty() || std::mem::size_of::<T>() == 0 {
            return Held { repr: Repr::Heap(v) };
        }
        if on_worker() {
            HEAP_WORKER.fetch_add(1, Ordering::Relaxed);
            return Held { repr: Repr::Spill(v) };
        }
        let Some(bytes) = bytes_of::<T>(v.len()) else {
            return spill_refused(v);
        };
        let ptr = match take(bytes) {
            Ok(p) => p,
            Err(_) => return spill_refused(v),
        };
        if kind == Kind::Message {
            crate::gpu1to1::mirror::forget_any(&v[..]);
        }
        let len = v.len();
        // SAFETY: `ptr` holds `bytes` pinned bytes (page aligned) owned here;
        // `v` holds `len` elements of `T`, which is `Copy`, so `bytes` bytes.
        let (dst, src) = unsafe {
            (std::slice::from_raw_parts_mut(ptr as *mut u8, bytes), std::slice::from_raw_parts(v.as_ptr() as *const u8, bytes))
        };
        copy_bytes(dst, src);
        // SAFETY: `v` is `bytes` bytes of a `Copy` type, freed, never read.
        scrub(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, bytes) });
        drop(v);
        HELD.fetch_add(1, Ordering::Relaxed);
        PUTS.fetch_add(1, Ordering::Relaxed);
        Held { repr: Repr::Pinned { ptr, len, kind } }
    }

    /// A store entry of `len` elements that `f` writes in full (every slot).
    /// Owner thread only. On `Err` or a panic in `f` the block is scrubbed
    /// and given back.
    pub fn fill(
        len: usize,
        kind: Kind,
        f: impl FnOnce(&mut [MaybeUninit<T>]) -> DevResult<()>,
    ) -> DevResult<Held<T>> {
        if on_worker() {
            return Err(DevErr::Shape("k2::host_store::Held::fill on a rayon worker"));
        }
        if len == 0 {
            return Ok(Held { repr: Repr::Heap(Vec::new()) });
        }
        let bytes = bytes_of::<T>(len).ok_or(DevErr::Shape("k2: byte count overflows"))?;
        let guard = FillGuard { ptr: take(bytes)?, bytes };
        let ptr = guard.ptr;
        // SAFETY: `ptr` holds `len` slots of `T` owned here.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr as *mut MaybeUninit<T>, len) };
        f(dst)?;
        std::mem::forget(guard);
        HELD.fetch_add(1, Ordering::Relaxed);
        PUTS.fetch_add(1, Ordering::Relaxed);
        Ok(Held { repr: Repr::Pinned { ptr, len, kind } })
    }

    /// True for a store entry (pinned).
    pub fn is_pinned(&self) -> bool {
        matches!(self.repr, Repr::Pinned { .. })
    }

    pub fn kind(&self) -> Option<Kind> {
        match self.repr {
            Repr::Heap(_) | Repr::Spill(_) => None,
            Repr::Pinned { kind, .. } => Some(kind),
        }
    }
}

impl<T: Copy + 'static> std::ops::Deref for Held<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match &self.repr {
            Repr::Heap(v) | Repr::Spill(v) => v,
            // SAFETY: `ptr` holds `len` initialised `T` owned by `self`.
            Repr::Pinned { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr as *const T, *len) },
        }
    }
}

impl<'a, T: Copy + 'static> IntoIterator for &'a Held<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Copy + 'static> From<Vec<T>> for Held<T> {
    /// Always the plain `Vec` (a test or a host result off the store).
    fn from(v: Vec<T>) -> Held<T> {
        Held { repr: Repr::Heap(v) }
    }
}

impl<T: Copy + PartialEq + 'static> PartialEq for Held<T> {
    fn eq(&self, o: &Held<T>) -> bool {
        **self == **o
    }
}

impl<T: Copy + PartialEq + 'static> PartialEq<Vec<T>> for Held<T> {
    fn eq(&self, o: &Vec<T>) -> bool {
        **self == o[..]
    }
}

impl<T: Copy + 'static> std::fmt::Debug for Held<T> {
    /// Length and place only: the elements are secret.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Held(len={}, pinned={})", self.len(), self.is_pinned())
    }
}

/// Device tests: called with each spilled `Vec`'s bytes after the scrub.
#[cfg(test)]
pub(crate) static SPILL_HOOK: Mutex<Option<fn(&[u8])>> = Mutex::new(None);

impl<T: Copy + 'static> Drop for Held<T> {
    fn drop(&mut self) {
        if let Repr::Spill(v) = &mut self.repr {
            let bytes = v.len() * std::mem::size_of::<T>();
            // SAFETY: `v` holds `bytes` bytes of a `Copy` type, freed after this.
            let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, bytes) };
            scrub(b);
            if crate::gpu1to1::flags::gate_mode() && b.iter().any(|&x| x != 0) {
                super::count_mismatched("host_store.spill_not_scrubbed");
            }
            #[cfg(test)]
            if let Some(f) = *lock(&SPILL_HOOK) {
                f(b);
            }
            return;
        }
        let Repr::Pinned { ptr, len, .. } = self.repr else { return };
        let bytes = len * std::mem::size_of::<T>();
        // SAFETY: `ptr` holds `bytes` pinned bytes owned by `self`.
        let b = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, bytes) };
        scrub(b);
        SCRUB_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        if crate::gpu1to1::flags::gate_mode() && b.iter().any(|&x| x != 0) {
            super::count_mismatched("host_store.held_not_scrubbed");
        }
        give_back(ptr, bytes);
    }
}

/// Device tests: every free byte the pool ever handed out is zero.
#[cfg(test)]
pub(crate) fn free_all_zero() -> bool {
    let g = lock(&STORE);
    // SAFETY: each extent is pinned memory of a live chunk, no entry in it.
    g.arena.free_touched().iter().all(|&(p, b)| unsafe { std::slice::from_raw_parts(p as *const u8, b) }.iter().all(|&x| x == 0))
}

/// Scrubs and frees every chunk with no live entry; (chunks, bytes).
fn free_idle() -> (usize, usize) {
    let idle = lock(&STORE).arena.drain_idle();
    let n = (idle.len(), idle.iter().map(|c| c.len).sum());
    idle.into_iter().for_each(free_chunk);
    n
}

/// End of PROVE (owner thread): scrub and free every idle chunk, so the
/// pool shrinks to the chunks of the live entries. Which chunks are idle
/// follows from the request sizes only. Returns the chunks freed.
pub fn trim() -> usize {
    if on_worker() {
        return 0;
    }
    let t0 = Instant::now();
    let (n, bytes) = free_idle();
    TRIMS.fetch_add(1, Ordering::Relaxed);
    TRIM_FREES.fetch_add(n as u64, Ordering::Relaxed);
    if n > 0 {
        let (_, pinned, live, _) = usage();
        eprintln!(
            "[1TO1-HSTORE-TRIM] chunks={n} bytes={bytes} ms={} pinned_left={pinned} live={live}",
            t0.elapsed().as_millis()
        );
    }
    n
}

/// At exit (or in tests): scrub and free every chunk with no live entry,
/// print the line if used.
pub(crate) fn teardown() {
    free_idle();
    let (cap, pinned, live, peak, peak_pinned) = {
        let mut g = lock(&STORE);
        let out = (g.cap, g.arena.pinned(), g.live, g.peak_live, g.peak_pinned);
        g.peak_live = g.live;
        g.peak_pinned = g.arena.pinned();
        out
    };
    let (pu, ge, re, sb) = counts();
    let (he, hw, hx) = held_counts();
    let (mk, md) = msg_dev_counts();
    let (ch, ca, cf) = chunk_counts();
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) / 1_000_000;
    let (pc, pb, po) = page_counts();
    if pu > 0 || hw > 0 || hx > 0 || pc > 0 {
        let cap = cap.map_or("none".to_string(), |c| c.to_string());
        eprintln!(
            "[1TO1-HSTORE] cap={cap} pinned={pinned} peak_live={peak} puts={pu} gets={ge} \
             reused={re} scrub_bytes={sb} live_at_exit={live} held={he} heap_worker={hw} \
             heap_err={hx} msg_dev_kept={mk} msg_dev_dropped={md} chunks={ch} chunk_alloc={ca} \
             chunk_frees={cf} peak_pinned={peak_pinned} chunk_ms={} free_ms={} give_err={} free_err={} \
             trims={} trim_frees={} advise_err={} slot_advise_err={} page_copies={pc} \
             page_bytes={pb} page_on={po}",
            ms(&CHUNK_NS),
            ms(&FREE_NS),
            GIVE_ERR.load(Ordering::Relaxed),
            FREE_ERR.load(Ordering::Relaxed),
            TRIMS.load(Ordering::Relaxed),
            TRIM_FREES.load(Ordering::Relaxed),
            advise_refusals(),
            xfer::advise_refusals()
        );
    }
}
