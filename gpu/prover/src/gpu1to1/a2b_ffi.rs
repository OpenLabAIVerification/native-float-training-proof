//! A2B FFI. Entry points `zkml_1to1_a2b_<name>` live in
//! `cuda/1to1/a2b_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use crate::gpu1to1::model::a2b::{A2bEntry, CastDesc};
use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a2b_clear_error() -> i32;
    /// Sizes and offsets of `CastDesc` and `A2bEntry` (10 words).
    pub(crate) fn zkml_1to1_a2b_desc_layout(out: *mut u64, cap: i32) -> i32;
    /// The witness kernel. `cols`: device array of `n_cols` device pointers;
    /// `flags[0]` saturating count, `flags[1]` refusal. `d` is a host pointer.
    pub(crate) fn zkml_1to1_a2b_witness(
        wide: *const u64,
        code: *const u32,
        table: *const A2bEntry,
        n_codes: u32,
        d: *const CastDesc,
        n: usize,
        cols: *const *mut u64,
        sat: *mut u8,
        flags: *mut u32,
        s: *mut c_void,
    ) -> i32;
    /// `Round0.msg` for the cast row source (`ctx`: host `CastAtC`).
    pub(crate) fn zkml_1to1_a2b_zc0_msg(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut c_void,
    ) -> i32;
    /// `Round0.fold`: 3 columns of 2 slots of n/2 E.
    pub(crate) fn zkml_1to1_a2b_zc0_fold(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    /// `sizeof(CastAt)` on the C side.
    pub(crate) fn zkml_1to1_a2b_zc0_ctx_bytes() -> i32;
    /// `out[i]` = the Montgomery limb of the canonical `in[i]` (n elements).
    pub(crate) fn zkml_1to1_a2b_mont(in_: *const u64, out: *mut u64, n: usize, s: *mut c_void) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Test only: `cols[0..3][i]` = embed of `(v, -v, v)`, `v = in[i]` as i128.
    pub(crate) fn zkml_1to1_a2b_test_put3(in_: *const u64, n: usize, cols: *const *mut u64, s: *mut c_void) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a2b_clear_error() }
}
