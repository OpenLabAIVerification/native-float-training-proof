//! K4 FFI. Entry points `zkml_1to1_k4_<name>` live in
//! `cuda/1to1/k4_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours: -10 is a bad argument. Scalars are `*const u64` to EXT_D host limbs.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k4_clear_error() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k4_build(
        kind: u32,
        a: *const u64,
        b: *const u64,
        c: *const u64,
        n_lo: usize,
        lam: *const u64,
        mu: *const u64,
        num: *const u64,
        al: *const u64,
        n: u32,
        pl: *const *mut u64,
        ql: *const *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k4_eq_step(prev: *const u64, cur: *mut u64, len: usize, z: *const u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k4_eq_top(z: *const u64, k: u32, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k4_round_blocks(half: usize) -> usize;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k4_round(
        t: *const u64,
        c0: *const u64,
        b0: *const u64,
        a1: *const u64,
        b1: *const u64,
        half: usize,
        ones: i32,
        lam: *const u64,
        partials: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k4_fold(
        c0s: *const u64,
        c0d: *mut u64,
        b0s: *const u64,
        b0d: *mut u64,
        a1s: *const u64,
        a1d: *mut u64,
        b1s: *const u64,
        b1d: *mut u64,
        ts: *const u64,
        td: *mut u64,
        half: usize,
        ones: i32,
        r: *const u64,
        s: *mut c_void,
    ) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// Test only: an invalid launch that leaves a pending CUDA error.
    pub(crate) fn zkml_1to1_k4_test_poison() -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k4_clear_error() }
}

/// 0 -> `Ok`, else `DevErr::Cuda` at `at`.
pub(crate) fn rc(rc: i32, at: &'static str) -> crate::gpu1to1::core::DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(crate::gpu1to1::core::DevErr::Cuda { rc, at }) }
}
