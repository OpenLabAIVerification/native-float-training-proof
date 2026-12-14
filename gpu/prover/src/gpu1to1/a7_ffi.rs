//! A7 FFI. Entry points `zkml_1to1_a7_<name>` live in
//! `cuda/1to1/a7_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a7_clear_error() -> i32;
    /// H15: `out[0] = causal_mask_mle(ns, pt)`, `mag` = 2^26; syncs `s`.
    pub(crate) fn zkml_1to1_a7_causal(pt: *const u64, ns: usize, mag: u64, out: *mut u64, s: *mut c_void) -> i32;
    /// H14: `out[j] = (rows[j], rows[n + j], ...)`, EXT_D rows; syncs `s`.
    pub(crate) fn zkml_1to1_a7_interleave(rows: *const u64, n: usize, out: *mut u64, s: *mut c_void) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Device test only: 1 fails the causal launch, 2 the interleave; 0 off.
    pub(crate) fn zkml_1to1_a7_force_fail(step: i32);
}

use std::ffi::c_void;

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a7_clear_error() }
}
