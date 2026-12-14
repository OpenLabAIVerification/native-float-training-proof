//! A3 FFI. Entry points `zkml_1to1_a3_<name>` live in
//! `cuda/1to1/a3_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours: -10 is a bad argument. Ext arguments point at EXT_D host limbs.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a3_clear_error() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a3_split(
        cp: *const u64,
        cq: *const u64,
        lam: *const u64,
        c0: *mut u64,
        b0: *mut u64,
        a1: *mut u64,
        b1: *mut u64,
        half: usize,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a3_split_leaf(
        kind: u32,
        a: *const u64,
        b: *const u64,
        c: *const u64,
        n_lo: usize,
        lambda: *const u64,
        mu: *const u64,
        num: *const u64,
        alpha: *const u64,
        lam: *const u64,
        c0: *mut u64,
        b0: *mut u64,
        a1: *mut u64,
        b1: *mut u64,
        half: usize,
        s: *mut c_void,
    ) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a3_clear_error() }
}
