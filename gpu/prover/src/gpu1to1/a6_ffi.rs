//! A6 FFI. Entry points `zkml_1to1_a6_<name>` live in
//! `cuda/1to1/a6_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a6_clear_error() -> i32;
    pub(crate) fn zkml_1to1_a6_rope_w(eq: *const u64, c: *const u64, s: *const u64, n: u64, w: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_a6_lift(x: *const u64, n: u64, out: *mut u64, st: *mut c_void) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a6_clear_error() }
}
