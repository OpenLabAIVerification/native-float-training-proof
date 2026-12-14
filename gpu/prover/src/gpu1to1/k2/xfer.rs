//! Brief steps 17-19 (10.4): the twins of `res.materialize`,
//! `res.materialize_ext` and `res.adopt`. The copy runs in chunks through 2
//! pinned K2 slots on the copy stream, and host workers convert between slot
//! and destination in the same pass, so the pin's zero-fill, ring `memcpy` and
//! separate conversion pass go away. The conversion is the pin's, per element
//! (`Goldilocks::from`, `to_u64`): `Goldilocks` is Montgomery form, so a bit
//! cast would be wrong. Slots hold witness bytes: every used byte is wiped
//! after each transfer, also on an error or a panic in the caller's closure,
//! and gate mode (privacy gate) checks the wipe. Each
//! slot is kept out of fork children and core dumps (MADV_DONTFORK,
//! MADV_DONTDUMP); a slot that refuses the advice is freed and refused by name.

use super::{Stream, enter, on_worker, scrub};
use crate::gpu1to1::core::{B, DevErr, DevResult, E, EXT_D};
use crate::gpu1to1::k2_ffi as ffi;
use crate::gpu1to1::model::k2::{xfer_chunks, xfer_slot_of};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes per pinned slot (the chunk of the pin ring, `cuda/host_xfer.cu:19`).
pub const SLOT_BYTES: usize = 16 << 20;
/// Below this many elements a conversion runs on one thread.
const PAR_CHUNK: usize = 1 << 14;
const DIR_H2D: i32 = 1;
const DIR_D2H: i32 = 2;

/// The 2 pinned slots, made at first use and kept; the lock spans 1 transfer.
static SLOTS: Mutex<Option<[usize; 2]>> = Mutex::new(None);
/// Slots refused because the fork and dump advice failed.
static ADVISE_ERR: AtomicU64 = AtomicU64::new(0);

/// Staging slots refused because MADV_DONTFORK or MADV_DONTDUMP failed.
pub fn advise_refusals() -> u64 {
    ADVISE_ERR.load(Ordering::Relaxed)
}

fn lock_slots() -> std::sync::MutexGuard<'static, Option<[usize; 2]>> {
    SLOTS.lock().unwrap_or_else(|p| p.into_inner())
}

fn ensure_slots(g: &mut Option<[usize; 2]>) -> DevResult<[usize; 2]> {
    if let Some(s) = *g {
        return Ok(s);
    }
    let mut s = [0usize; 2];
    for i in 0..2 {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: `p` is a valid out pointer.
        let rc = unsafe { ffi::zkml_1to1_k2_host_alloc(&mut p, SLOT_BYTES) };
        let err = if rc != 0 || p.is_null() {
            DevErr::Alloc { bytes: SLOT_BYTES, rc }
        } else {
            // SAFETY: `p` holds `SLOT_BYTES` pinned bytes made above.
            let adv = unsafe { ffi::zkml_1to1_k2_host_advise(p, SLOT_BYTES) };
            if adv == 0 {
                s[i] = p as usize;
                continue;
            }
            // SAFETY: the slot made above, never handed out.
            let _ = unsafe { ffi::zkml_1to1_k2_host_free(p, SLOT_BYTES) };
            ADVISE_ERR.fetch_add(1, Ordering::Relaxed);
            DevErr::Cuda { rc: adv, at: "k2::xfer: staging slot refused MADV_DONTFORK/DONTDUMP" }
        };
        for &q in s.iter().take(i) {
            // SAFETY: `q` is a slot of `SLOT_BYTES` made just above.
            let _ = unsafe { ffi::zkml_1to1_k2_host_free(q as *mut c_void, SLOT_BYTES) };
        }
        let _ = ffi::clear_error();
        return Err(err);
    }
    *g = Some(s);
    Ok(s)
}

/// Wipes the used prefix of each slot; in gate mode, checks it is zero.
fn wipe(slots: [usize; 2], used: [usize; 2]) {
    for k in 0..2 {
        if used[k] == 0 {
            continue;
        }
        // SAFETY: a slot is `SLOT_BYTES` of pinned host memory; `used <= SLOT_BYTES`
        // and no copy is in flight (the caller synced the copy stream).
        let b = unsafe { std::slice::from_raw_parts_mut(slots[k] as *mut u8, used[k]) };
        scrub(b);
        if crate::gpu1to1::flags::gate_mode() && b.iter().any(|&x| x != 0) {
            super::count_mismatched("xfer.slot_not_wiped");
        }
    }
}

/// Wipes the used slot bytes when dropped: on `Ok`, on `Err` and on an
/// unwind out of the caller's closure. Made after the slot lock, so it runs
/// before the lock is released.
struct RingWipe {
    slots: [usize; 2],
    used: [usize; 2],
    s: Stream,
    synced: bool,
}

impl Drop for RingWipe {
    fn drop(&mut self) {
        // After an error or a panic a copy may still be in flight on a slot.
        if !self.synced {
            let _ = self.s.sync();
        }
        wipe(self.slots, self.used);
    }
}

fn copy_async(dst: *mut c_void, src: *const c_void, bytes: usize, dir: i32, s: Stream, at: &'static str) -> DevResult<()> {
    // SAFETY: the caller passes a device block and a slot of at least `bytes`.
    let rc = unsafe { ffi::zkml_1to1_k2_copy_async(dst, src, bytes, dir, s.raw()) };
    if rc != 0 { Err(DevErr::Cuda { rc, at }) } else { Ok(()) }
}

/// Every transfer starts here: owner thread only, slots ready.
fn begin() -> DevResult<()> {
    enter();
    if on_worker() {
        return Err(DevErr::Shape("k2::xfer on a rayon worker"));
    }
    Ok(())
}

/// An output `Vec`'s reserved bytes, zeroed (volatile) on drop unless
/// disarmed: an error or an unwind leaves no copied chunk in freed memory.
struct CapWipe {
    ptr: usize,
    words: usize,
}

impl CapWipe {
    fn of<T>(v: &mut Vec<T>) -> CapWipe {
        CapWipe { ptr: v.as_mut_ptr() as usize, words: v.capacity() * std::mem::size_of::<T>() / 8 }
    }
    fn disarm(self) {
        std::mem::forget(self);
    }
}

impl Drop for CapWipe {
    fn drop(&mut self) {
        let p = self.ptr as *mut u8;
        // SAFETY: `self.words * 8` bytes of the `Vec`'s allocation, still owned.
        unsafe { super::scrub_raw_bytes(p, self.words * 8) };
        #[cfg(test)]
        if let Some(f) = *super::lock(&super::host_store::PAGE_HOOK) {
            // SAFETY: every byte was written just above.
            f(unsafe { std::slice::from_raw_parts(p as *const u8, self.words * 8) });
        }
    }
}

/// Device `src` (n u64) to the host; `put(off, slot)` takes each chunk. The
/// 1:1 port's form: K2's copy stream, after the work queued on stream 0.
fn d2h_chunked(src: *const u64, n: usize, mut put: impl FnMut(usize, &[u64]) -> DevResult<()>) -> DevResult<()> {
    begin()?;
    let copy = Stream::copy();
    // Pin kernels write on stream 0; the copy stream does not wait by itself.
    copy.wait_for(Stream::main())?;
    // Whole extension elements per chunk (at EXT_D = 2 this is SLOT_BYTES).
    d2h_ring(src as *const u8, n * 8, chunk_for(8 * EXT_D), copy, |off, b| {
        // SAFETY: a chunk starts on a slot (8-aligned) and holds whole u64.
        put(off / 8, unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u64, b.len() / 8) })
    })
}

/// Host to device `dst` (n u64); `fill(off, slot)` writes each chunk.
fn h2d_chunked(dst: *mut u64, n: usize, mut fill: impl FnMut(usize, &mut [u64]) -> DevResult<()>) -> DevResult<()> {
    begin()?;
    h2d_ring(dst as *mut u8, n * 8, SLOT_BYTES, Stream::copy(), |off, b| {
        // SAFETY: as in `d2h_chunked`.
        fill(off / 8, unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut u64, b.len() / 8) })
    })
}

/// Gate mode: u64 words equal to the slab poison in a landed chunk.
fn note_poison(b: &[u8]) {
    if crate::gpu1to1::flags::gate_mode() {
        let n = b.chunks_exact(8).filter(|w| *w == super::slab::POISON_WORD.to_le_bytes()).count();
        super::slab::count_poison_seen(n as u64);
    }
}

/// R-12 (d): device `src` (`n` bytes) to the host through the 2 pinned slots,
/// on the caller's stream `s`, in chunks of `chunk` bytes; `put(off, bytes)`
/// takes each chunk. Every used slot byte is wiped before return.
pub(crate) fn d2h_ring(
    src: *const u8,
    n: usize,
    chunk: usize,
    s: Stream,
    mut put: impl FnMut(usize, &[u8]) -> DevResult<()>,
) -> DevResult<()> {
    super::slab::refuse_capture(s, "k2::xfer::d2h_ring inside a capture")?;
    begin()?;
    if chunk == 0 || chunk > SLOT_BYTES {
        return Err(DevErr::Shape("k2::xfer: chunk size"));
    }
    let mut g = lock_slots();
    let slots = ensure_slots(&mut g)?;
    let chunks = xfer_chunks(n, chunk);
    let mut w = RingWipe { slots, used: [0; 2], s, synced: false };
    let issue = |i: usize, used: &mut [usize; 2]| -> DevResult<()> {
        let Some(&(off, len)) = chunks.get(i) else { return Ok(()) };
        let k = xfer_slot_of(i);
        used[k] = used[k].max(len);
        copy_async(slots[k] as *mut c_void, src.wrapping_add(off) as *const c_void, len, DIR_D2H, s, "k2::xfer d2h")
    };
    let r = (|| {
        issue(0, &mut w.used)?;
        for (i, &(off, len)) in chunks.iter().enumerate() {
            s.sync()?;
            issue(i + 1, &mut w.used)?;
            // SAFETY: chunk `i` landed in its slot (synced above); the next copy
            // writes the other slot, so this one is not written while read.
            let b = unsafe { std::slice::from_raw_parts(slots[xfer_slot_of(i)] as *const u8, len) };
            note_poison(b);
            put(off, b)?;
        }
        Ok(())
    })();
    w.synced = r.is_ok();
    r
}

/// R-12 (d): host to device `dst` (`n` bytes) through the 2 pinned slots on
/// the caller's stream `s`; `fill(off, bytes)` writes each chunk. Returns once
/// the last chunk landed; every used slot byte is wiped.
pub(crate) fn h2d_ring(
    dst: *mut u8,
    n: usize,
    chunk: usize,
    s: Stream,
    mut fill: impl FnMut(usize, &mut [u8]) -> DevResult<()>,
) -> DevResult<()> {
    super::slab::refuse_capture(s, "k2::xfer::h2d_ring inside a capture")?;
    begin()?;
    if chunk == 0 || chunk > SLOT_BYTES {
        return Err(DevErr::Shape("k2::xfer: chunk size"));
    }
    let mut g = lock_slots();
    let slots = ensure_slots(&mut g)?;
    let chunks = xfer_chunks(n, chunk);
    let mut w = RingWipe { slots, used: [0; 2], s, synced: false };
    let mut stage = |i: usize, used: &mut [usize; 2]| -> DevResult<()> {
        let Some(&(off, len)) = chunks.get(i) else { return Ok(()) };
        let k = xfer_slot_of(i);
        used[k] = used[k].max(len);
        // SAFETY: the last copy out of this slot (chunk i-2) was synced.
        let b = unsafe { std::slice::from_raw_parts_mut(slots[k] as *mut u8, len) };
        fill(off, b)
    };
    let r = (|| {
        stage(0, &mut w.used)?;
        for (i, &(off, len)) in chunks.iter().enumerate() {
            let to = dst.wrapping_add(off) as *mut c_void;
            copy_async(to, slots[xfer_slot_of(i)] as *const c_void, len, DIR_H2D, s, "k2::xfer h2d")?;
            stage(i + 1, &mut w.used)?;
            s.sync()?;
        }
        Ok(())
    })();
    w.synced = r.is_ok();
    r
}

/// Chunk bytes for elements of `esz` bytes: whole elements per slot.
pub(crate) fn chunk_for(esz: usize) -> usize {
    if esz == 0 || esz > SLOT_BYTES { SLOT_BYTES } else { SLOT_BYTES / esz * esz }
}

fn conv_from(dst: &mut [MaybeUninit<B>], src: &[u64]) {
    use rayon::prelude::*;
    dst.par_chunks_mut(PAR_CHUNK).zip(src.par_chunks(PAR_CHUNK)).for_each(|(d, s)| {
        for (d, &x) in d.iter_mut().zip(s) {
            d.write(B::from(x));
        }
    });
}

fn conv_ext_from(dst: &mut [MaybeUninit<E>], src: &[u64]) {
    use rayon::prelude::*;
    dst.par_chunks_mut(PAR_CHUNK).zip(src.par_chunks(EXT_D * PAR_CHUNK)).for_each(|(d, s)| {
        for (d, c) in d.iter_mut().zip(s.chunks_exact(EXT_D)) {
            d.write(crate::gpu1to1::core::e_of_limbs(c));
        }
    });
}

fn conv_to(dst: &mut [u64], src: &[B]) {
    use rayon::prelude::*;
    dst.par_chunks_mut(PAR_CHUNK).zip(src.par_chunks(PAR_CHUNK)).for_each(|(d, s)| {
        for (d, &x) in d.iter_mut().zip(s) {
            *d = crate::gpu_ref_models::to_u64(x);
        }
    });
}

/// `download_u64` + `conv_from_u64` of a device buffer of `n` canonical u64.
pub(crate) fn materialize(src: *const u64, n: usize) -> DevResult<Vec<B>> {
    let mut out: Vec<B> = Vec::new();
    out.try_reserve_exact(n).map_err(|_| DevErr::Shape("k2::materialize: host alloc"))?;
    let wipe = CapWipe::of(&mut out);
    let mut done = 0usize;
    d2h_chunked(src, n, |off, s| {
        let d = out.spare_capacity_mut().get_mut(off..off + s.len()).ok_or(DevErr::Shape("k2::materialize: chunk"))?;
        conv_from(d, s);
        done += s.len();
        Ok(())
    })?;
    if done != n {
        return Err(DevErr::Shape("k2::materialize: chunks do not cover the buffer"));
    }
    wipe.disarm();
    // SAFETY: the chunks cover [0, n) once each and every element was written.
    unsafe { out.set_len(n) };
    Ok(out)
}

/// `download_u64` + `conv_ext_from_u64` of `n` interleaved elements of `EXT_D` limbs.
pub(crate) fn materialize_ext(src: *const u64, n: usize) -> DevResult<Vec<E>> {
    let mut out: Vec<E> = Vec::new();
    out.try_reserve_exact(n).map_err(|_| DevErr::Shape("k2::materialize_ext: host alloc"))?;
    let wipe = CapWipe::of(&mut out);
    let mut done = 0usize;
    d2h_chunked(src, EXT_D * n, |off, s| {
        if off % EXT_D != 0 || s.len() % EXT_D != 0 {
            return Err(DevErr::Shape("k2::materialize_ext: odd chunk"));
        }
        let d = out
            .spare_capacity_mut()
            .get_mut(off / EXT_D..(off + s.len()) / EXT_D)
            .ok_or(DevErr::Shape("k2::materialize_ext: chunk"))?;
        conv_ext_from(d, s);
        done += s.len() / EXT_D;
        Ok(())
    })?;
    if done != n {
        return Err(DevErr::Shape("k2::materialize_ext: chunks do not cover the buffer"));
    }
    wipe.disarm();
    // SAFETY: the chunks cover [0, n) once each and every element was written.
    unsafe { out.set_len(n) };
    Ok(out)
}

/// `GpuMatrix::register(&conv_to_u64(host))`: a plain `cudaMalloc` (freed by
/// `GpuMatrix::drop`, outside the K2 pool and counters, like pin memory).
pub(crate) fn adopt(host: &[B]) -> DevResult<crate::gpu_ntt::GpuMatrix> {
    let n = host.len();
    let bytes = n.checked_mul(8).ok_or(DevErr::Shape("k2::adopt: byte count overflows"))?;
    begin()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out pointer.
    let rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, bytes) };
    if rc != 0 || p.is_null() {
        return Err(DevErr::Alloc { bytes, rc });
    }
    let mut done = 0usize;
    let r = h2d_chunked(p as *mut u64, n, |off, s| {
        let src = host.get(off..off + s.len()).ok_or(DevErr::Shape("k2::adopt: chunk"))?;
        conv_to(s, src);
        done += s.len();
        Ok(())
    });
    match r {
        Ok(()) if done == n => Ok(crate::gpu_ntt::GpuMatrix::from_device(p as usize, n)),
        other => {
            // SAFETY: `p` is the block made above; nothing else holds it.
            if unsafe { ffi::zkml_1to1_k2_free(p) } != 0 {
                let _ = ffi::clear_error();
            }
            other.and(Err(DevErr::Shape("k2::adopt: chunks do not cover the buffer")))
        }
    }
}

/// Pinned double-buffered H2D upload of pre-converted canonical `u64` words.
pub(crate) fn adopt_u64(words: &[u64]) -> DevResult<crate::gpu_ntt::GpuMatrix> {
    let n = words.len();
    let bytes = n.checked_mul(8).ok_or(DevErr::Shape("k2::adopt_u64: byte count overflows"))?;
    begin()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out pointer.
    let rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, bytes) };
    if rc != 0 || p.is_null() {
        return Err(DevErr::Alloc { bytes, rc });
    }
    let mut done = 0usize;
    let r = h2d_chunked(p as *mut u64, n, |off, s| {
        let src = words.get(off..off + s.len()).ok_or(DevErr::Shape("k2::adopt_u64: chunk"))?;
        if s.len() >= (1 << 18) {
            use rayon::prelude::*;
            s.par_chunks_mut(1 << 17)
                .zip(src.par_chunks(1 << 17))
                .for_each(|(d, r)| d.copy_from_slice(r));
        } else {
            s.copy_from_slice(src);
        }
        done += s.len();
        Ok(())
    });
    match r {
        Ok(()) if done == n => Ok(crate::gpu_ntt::GpuMatrix::from_device(p as usize, n)),
        other => {
            // SAFETY: `p` is the block made above; nothing else holds it.
            if unsafe { ffi::zkml_1to1_k2_free(p) } != 0 {
                let _ = ffi::clear_error();
            }
            other.and(Err(DevErr::Shape("k2::adopt_u64: chunks do not cover the buffer")))
        }
    }
}

/// Single-slab double-buffered pinned H2D upload of a layer's committed weight matrices.
/// Uses 1 `cudaMalloc` / 1 `cudaFree` (256 B aligned per matrix) and streams all matrices
/// through the persistent 2 x 16 MiB pinned ring on `Stream::copy()`.
pub(crate) fn adopt_batch(items: &[&[B]]) -> DevResult<Vec<crate::gpu_ntt::GpuMatrix>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    const ALIGN_WORDS: usize = 32; // 256-byte CUDA alignment
    let mut offsets: Vec<usize> = Vec::with_capacity(items.len());
    let mut total_words: usize = 0;
    for it in items {
        if it.is_empty() {
            return Err(DevErr::Shape("k2::adopt_batch: empty item"));
        }
        offsets.push(total_words);
        let aligned = it.len().next_multiple_of(ALIGN_WORDS);
        total_words = total_words
            .checked_add(aligned)
            .ok_or(DevErr::Shape("k2::adopt_batch: word count overflows"))?;
    }
    if total_words == 0 {
        return Ok(Vec::new());
    }
    let bytes = total_words
        .checked_mul(8)
        .ok_or(DevErr::Shape("k2::adopt_batch: byte count overflows"))?;
    begin()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: `p` is a valid out pointer.
    let rc = unsafe { ffi::zkml_1to1_k2_malloc(&mut p, bytes) };
    if rc != 0 || p.is_null() {
        return Err(DevErr::Alloc { bytes, rc });
    }
    struct SlabOwner(usize);
    impl Drop for SlabOwner {
        fn drop(&mut self) {
            if self.0 != 0 {
                // SAFETY: `self.0` was allocated by `zkml_1to1_k2_malloc` above.
                if unsafe { ffi::zkml_1to1_k2_free(self.0 as *mut c_void) } != 0 {
                    let _ = ffi::clear_error();
                }
            }
        }
    }
    let owner = std::sync::Arc::new(SlabOwner(p as usize));
    let mut done = 0usize;
    let r = h2d_chunked(p as *mut u64, total_words, |off, dst| {
        let end = off + dst.len();
        // Find first item whose aligned span reaches past `off`.
        let mut idx = offsets.partition_point(|&o| o <= off).saturating_sub(1);
        while idx < items.len() {
            let item_off = offsets[idx];
            if item_off >= end {
                break;
            }
            let src = items[idx];
            let item_end = item_off + src.len();
            let lo = off.max(item_off);
            let hi = end.min(item_end);
            if lo < hi {
                conv_to(&mut dst[lo - off..hi - off], &src[lo - item_off..hi - item_off]);
            }
            // Zero any inter-matrix alignment pad inside this chunk.
            let next_off = offsets.get(idx + 1).copied().unwrap_or(total_words);
            let pad_lo = off.max(item_end);
            let pad_hi = end.min(next_off);
            if pad_lo < pad_hi {
                #[cfg(test)]
                let skip_pad = SKIP_PAD_ZERO.with(|c| c.get());
                #[cfg(not(test))]
                let skip_pad = false;
                if !skip_pad {
                    dst[pad_lo - off..pad_hi - off].fill(0);
                }
            }
            idx += 1;
        }
        done += dst.len();
        Ok(())
    });
    r?;
    if done != total_words {
        return Err(DevErr::Shape("k2::adopt_batch: chunks do not cover the slab"));
    }
    let owner_any: std::sync::Arc<dyn std::any::Any + Send + Sync> = owner;
    let out = items
        .iter()
        .zip(offsets.iter())
        .map(|(it, &off)| {
            crate::gpu_ntt::GpuMatrix::borrowed(p as usize + off * 8, it.len(), std::sync::Arc::clone(&owner_any))
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
thread_local! {
    static SKIP_PAD_ZERO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_skip_pad_zero_for_test(skip: bool) -> bool {
    SKIP_PAD_ZERO.with(|c| c.replace(skip))
}

/// Device test: every slot byte is zero (the wipe ran); `None` if unused.
#[cfg(test)]
pub(crate) fn slots_zero() -> Option<bool> {
    let g = lock_slots();
    let s = (*g)?;
    // SAFETY: each slot is `SLOT_BYTES` of pinned host memory, no copy in flight.
    Some(s.iter().all(|&p| unsafe { std::slice::from_raw_parts(p as *const u8, SLOT_BYTES) }.iter().all(|&x| x == 0)))
}

/// Device test: the slots, made if absent (the first transfer's path).
#[cfg(test)]
pub(crate) fn slots_for_tests() -> DevResult<[usize; 2]> {
    ensure_slots(&mut lock_slots())
}

/// Device test: the slot addresses, `None` if no slot is kept.
#[cfg(test)]
pub(crate) fn slot_addrs() -> Option<[usize; 2]> {
    *lock_slots()
}

/// Device test: frees the slots, so the next transfer allocates them again.
#[cfg(test)]
pub(crate) fn free_slots_for_tests() {
    let mut g = lock_slots();
    if let Some(s) = g.take() {
        for p in s {
            // SAFETY: a slot of `SLOT_BYTES` made by `ensure_slots`.
            let _ = unsafe { ffi::zkml_1to1_k2_host_free(p as *mut c_void, SLOT_BYTES) };
        }
    }
}

#[cfg(test)]
#[path = "../tests/k2_xfer.rs"]
mod xfer_tests;
