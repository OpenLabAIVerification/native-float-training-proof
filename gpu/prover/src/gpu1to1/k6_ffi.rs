//! K6 FFI. Entry points `zkml_1to1_k6_<name>` live in
//! `cuda/1to1/k6_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k6_clear_error() -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
#[allow(dead_code)]
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k6_clear_error() }
}

// Test-only entries (`cuda/1to1/k6_ops.cu`): only in the `gk_test` build.
#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    /// `out = op(in)` per element; `err[i]` is the device err flag of element i.
    pub(crate) fn zkml_1to1_k6_apply(
        op: u32,
        input: *const u64,
        out: *mut u64,
        n: usize,
        err: *mut i32,
        s: *mut std::ffi::c_void,
    ) -> i32;
    /// Leaves a pending (non-sticky) CUDA error and returns its code.
    pub(crate) fn zkml_1to1_k6_test_fault() -> i32;
}
