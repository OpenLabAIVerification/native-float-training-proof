//! A1C FFI. Entry points `zkml_1to1_a1c_<name>` live in
//! `cuda/1to1/a1c_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use crate::gpu1to1::core::S;
use std::ffi::c_void;

/// Mirrors `A1cZcCtx` in `cuda/1to1/a1c_zc0.cu`, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ZcCtx {
    pub col: [*const u64; 7],
    pub mm: *const u64,
    pub eq: *const u64,
    pub nu1: S,
    pub nu2: S,
    pub nu3: S,
    pub nu4: S,
    pub ls: u64,
}

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a1c_clear_error() -> i32;
    pub(crate) fn zkml_1to1_a1c_fused_msg(
        cols: *const *const u64,
        n: usize,
        n_cols: usize,
        total: usize,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a1c_zc0_msg(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a1c_zc0_fold(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a1c_zc0_scratch_bytes(n: usize) -> usize;
    pub(crate) fn zkml_1to1_a1c_zc_ctx_layout(off: *mut usize) -> usize;
}

// Test-only entry (`cuda/1to1/a1c_commit.cu`): only the `gk_test` build.
#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    pub(crate) fn zkml_1to1_a1c_test_plant_error() -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a1c_clear_error() }
}

/// True when the C and Rust layouts of the zero-check ctx agree.
pub(crate) fn ctx_layout_ok() -> bool {
    let mut off = [0usize; 8];
    // SAFETY: the entry writes 8 offsets into `off`.
    let size = unsafe { zkml_1to1_a1c_zc_ctx_layout(off.as_mut_ptr()) };
    use std::mem::{offset_of, size_of};
    size == size_of::<ZcCtx>()
        && off
            == [
                offset_of!(ZcCtx, col),
                offset_of!(ZcCtx, mm),
                offset_of!(ZcCtx, eq),
                offset_of!(ZcCtx, nu1),
                offset_of!(ZcCtx, nu2),
                offset_of!(ZcCtx, nu3),
                offset_of!(ZcCtx, nu4),
                offset_of!(ZcCtx, ls),
            ]
}
