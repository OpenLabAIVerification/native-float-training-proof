//! A1A FFI. Entry points `zkml_1to1_a1a_<name>` live in
//! `cuda/1to1/a1a_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a1a_clear_error() -> i32;
    /// `cudaMemGetInfo` free bytes (0 on an error).
    pub(crate) fn zkml_1to1_a1a_mem_free(out: *mut usize) -> i32;
    /// `inv[k]` for `k` in `0..=2^hib` into `out` (`2^hib + 1` u64).
    pub(crate) fn zkml_1to1_a1a_inv_table(out: *mut u64, hib: u32, s: *mut c_void) -> i32;
    /// The row kernel; `outs` holds 9 device pointers (7 columns, `mm`, `e_raw`).
    pub(crate) fn zkml_1to1_a1a_witness(
        rho: *const i64,
        t: *const u64,
        inv: *const u64,
        rows: u64,
        cols: u64,
        row_lo: u64,
        has_mask: i32,
        off: u64,
        live_bits: u32,
        hib: u32,
        outs: *const *mut u64,
        d_err: *mut u32,
        s: *mut c_void,
    ) -> i32;
    /// Per-row `u128` sum of `e_raw`; `*d_err = 1` over `u64::MAX`.
    pub(crate) fn zkml_1to1_a1a_row_sum(
        e_raw: *const u64,
        off: *const u64,
        rows: u64,
        out: *mut u64,
        d_err: *mut i32,
        s: *mut c_void,
    ) -> i32;
}

// Test-only entries (`cuda/1to1/a1a_ops.cu`): only the `gk_test` build has
// them.
#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Leaves a non-sticky CUDA error pending.
    pub(crate) fn zkml_1to1_a1a_plant_error() -> i32;
    /// Raw device-to-host copy of `n` u64.
    pub(crate) fn zkml_1to1_a1a_test_d2h(dst: *mut u64, src: *const u64, n: usize) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a1a_clear_error() }
}

/// Free device bytes, or 0 when the query fails.
pub(crate) fn mem_free() -> usize {
    let mut f = 0usize;
    // SAFETY: `f` is a valid out pointer.
    let rc = unsafe { zkml_1to1_a1a_mem_free(&mut f) };
    if rc != 0 { 0 } else { f }
}
