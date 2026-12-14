//! A1B FFI. Entry points `zkml_1to1_a1b_<name>` live in
//! `cuda/1to1/a1b_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a1b_clear_error() -> i32;

    pub(crate) fn zkml_1to1_a1b_screen(
        tb: *const u64,
        nl: usize,
        len: usize,
        lambda: *const u64,
        w: u64,
        mu: *const u64,
        err: *mut i32,
        s: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a1b_keys(
        lo: *const u64,
        t0: *const u64,
        hi: *const u64,
        n: usize,
        tb: *const u64,
        nl: u64,
        nh: u64,
        lambda: *const u64,
        mu: *const u64,
        keys: *mut u32,
        err: *mut i32,
        s: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a1b_count(
        keys: *const u32,
        n: usize,
        counts: *mut u64,
        n_bins: usize,
        err: *mut i32,
        s: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a1b_fold(
        f: *const u64,
        lo: u32,
        n_chunks: usize,
        eqlo: *const u64,
        eqhi: *const u64,
        k: u32,
        partial: *mut u64,
        off: *const u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a1b_d2d(dst: *mut u64, src: *const u64, n: usize, s: *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_a1b_zero(dst: *mut u64, n: usize, s: *mut c_void) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a1b_clear_error() }
}
