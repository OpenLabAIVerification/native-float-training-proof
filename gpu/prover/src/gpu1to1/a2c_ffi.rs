//! A2C FFI. Entry points `zkml_1to1_a2c_<name>` live in
//! `cuda/1to1/a2c_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

/// `zkml_1to1_a2c_mult`: a `w` value is in no table position.
pub(crate) const RC_OFF_TABLE: i32 = -10;
/// `zkml_1to1_a2c_logup_gh`: a zero in `g = alpha - w`.
pub(crate) const RC_ZERO_G: i32 = -12;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a2c_clear_error() -> i32;
    pub(crate) fn zkml_1to1_a2c_wvals(
        cols: *const *const u64,
        plan: *const u64,
        n_slots: u64,
        n: u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    /// The k = 3 plan (3 + 2 EXT_D u64 per slot); `out` holds EXT_D u64 per value.
    #[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
    pub(crate) fn zkml_1to1_a2c_wvals_ext(
        cols: *const *const u64,
        plan: *const u64,
        n_slots: u64,
        n: u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a2c_mult(
        w: *const u64,
        n_w: u64,
        table: *const u64,
        n_t: u32,
        slots: *mut u32,
        cap: u64,
        keys: *mut u32,
        counts: *mut u64,
        d_err: *mut i32,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a2c_logup_gh(
        w: *const u64,
        n: u64,
        alpha: *const u64,
        g: *mut u64,
        h: *mut u64,
        d_err: *mut i32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a2c_logup_limb(h: *const u64, n: u64, len: u64, limb: i32, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_a2c_logup_ones(out: *mut u64, n: u64, s: *mut c_void) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a2c_clear_error() }
}
