//! A8 FFI. Entry points `zkml_1to1_a8_<name>` live in
//! `cuda/1to1/a8_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a8_clear_error() -> i32;

    pub(crate) fn zkml_1to1_a8_rope(
        x: *const u64,
        c: *const u64,
        s: *const u64,
        n: i64,
        out: *mut *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_wexp(
        sc: *const u64,
        rows: i64,
        cols: i64,
        p2: u64,
        cap: u32,
        tab: *const u64,
        db: u32,
        nd: u32,
        shift: u32,
        err: *mut u32,
        out: *mut *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_wexp_cf(
        sc: *const u64,
        rows: i64,
        cols: i64,
        p2: u64,
        cap: u32,
        tab: *const u64,
        db: u32,
        nd: u32,
        shift: u32,
        lens: *const u32,
        err: *mut u32,
        out: *mut *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_cast(
        v: *const u64,
        n: i64,
        p2: u64,
        exp2: i32,
        fmt: i32,
        table: *const u64,
        bits: *mut u8,
        bad: *mut u64,
        out: *mut *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_fwdm_cast(
        v: *const u64,
        n: i64,
        p2: u64,
        exp2: i32,
        fmt: i32,
        bits: *mut u8,
        out: *mut u64,
        bad: *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_opedge(
        q: *const u8,
        n: i64,
        fracs: *const u32,
        block: i64,
        tf: i64,
        of: i64,
        chunk: i64,
        rows: i64,
        sums: *mut u64,
        maxs: *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_gather(
        ids: *const u64,
        s: i64,
        eq: *const u64,
        v: i64,
        out: *mut *mut u64,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_a8_add(a: *const u64, b: *const u64, n: i64, out: *mut *mut u64, st: *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_a8_decode(
        v: *const u64,
        n: i64,
        p2: u64,
        mag: *mut u64,
        sgn: *mut u8,
        bad: *mut u64,
        st: *mut c_void,
    ) -> i32;
}

#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    pub(crate) fn zkml_1to1_a8_test_force_flag(err: *mut u32) -> i32;
    pub(crate) fn zkml_1to1_a8_test_bad_launch() -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a8_clear_error() }
}
