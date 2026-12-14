//! Test probe of the free of a Secret device block (k2 `free_now`, R-SC3). A non-test build has `skip_zero` = false and
//! `after_zero` empty: nothing here reads or keeps a secret. In a test with the probe on, `after_zero` reads the block back
//! after the zeroing and counts the blocks that hold a nonzero word; `skip_zero` makes the canary run (the zeroing is
//! skipped, so the probe must see nonzero words). Thread-local: the probe sees the frees of its own thread.
use std::ffi::c_void;

#[cfg(test)]
thread_local! {
    /// 0 off, 1 probe, 2 probe with the zeroing skipped (the canary).
    static MODE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static SEEN: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// Is the zeroing of this free skipped (canary run only)?
#[cfg(test)]
pub(crate) fn skip_zero() -> bool {
    MODE.with(|m| m.get() == 2)
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn skip_zero() -> bool {
    false
}

/// Called after the zeroing of a Secret block of `bytes` bytes at `ptr`, on stream `s`.
#[cfg(test)]
pub(crate) fn after_zero(ptr: *const c_void, bytes: usize, s: *mut c_void) {
    if MODE.with(|m| m.get()) == 0 || bytes == 0 {
        return;
    }
    let mut out = vec![0u8; bytes];
    // SAFETY: `ptr` is a live block of `bytes` bytes; `out` holds `bytes` bytes; the stream orders the copy after the zeroing.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(out.as_mut_ptr() as *mut c_void, ptr, bytes, s, 0) };
    let nz = rc != 0 || out.iter().any(|&b| b != 0);
    SEEN.with(|c| {
        let (k, by, z) = c.get();
        c.set((k + 1, by + bytes as u64, z + nz as u64));
    });
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn after_zero(_ptr: *const c_void, _bytes: usize, _s: *mut c_void) {}

/// Start the probe on this thread; `canary` skips the zeroing of every free (the probe must then read nonzero words).
#[cfg(test)]
pub(crate) fn start(canary: bool) {
    MODE.with(|m| m.set(if canary { 2 } else { 1 }));
    SEEN.with(|c| c.set((0, 0, 0)));
}

/// Stop the probe: (Secret blocks freed, bytes, blocks with a nonzero word after the zeroing).
#[cfg(test)]
pub(crate) fn stop() -> (u64, u64, u64) {
    MODE.with(|m| m.set(0));
    SEEN.with(|c| c.get())
}
