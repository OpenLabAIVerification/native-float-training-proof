//! K5 FFI. Entry points `zkml_1to1_k5_<name>` live in
//! `cuda/1to1/k5_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k5_clear_error() -> i32;
    pub(crate) fn zkml_1to1_k5_sync(s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k5_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(crate) fn zkml_1to1_k5_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(crate) fn zkml_1to1_k5_clone(src: *const u64, n: usize, out: *mut *mut u64) -> i32;
    pub(crate) fn zkml_1to1_k5_leaves_cols(
        enc: *const u64,
        m_rows: usize,
        n_enc: usize,
        b: usize,
        poly_stride: usize,
        out_stride: usize,
        out: *mut u8,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k5_leaves_ext(enc: *const u64, n: usize, out: *mut u8, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k5_levels(flat: *mut u8, n_leaves: usize, b: usize, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k5_paths(
        flat: *const u8,
        n_leaves: usize,
        idx: *const u64,
        n_idx: usize,
        out: *mut u8,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k5_layout(
        msg: *const u64,
        pad: *const u64,
        out: *mut u64,
        rows: usize,
        m_cols: usize,
        pad_cols: usize,
        n_enc: usize,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k5_ntt(data: *mut u64, tw: *const u64, rows: usize, n_enc: usize, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k5_transpose(
        input: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        mont: i32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k5_rowcombine(
        msg: *const u64,
        eq: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        s: *mut c_void,
    ) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Leaves a pending `cudaErrorInvalidConfiguration` and returns its code.
    pub(crate) fn zkml_1to1_k5_test_fault() -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k5_clear_error() }
}
