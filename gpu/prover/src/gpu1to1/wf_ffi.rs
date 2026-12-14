//! WF FFI. Entry points `zkml_1to1_wf_<name>` live in `cuda/1to1/wf_*.cu`; each
//! returns 0, a `cudaError_t` or a negative code of ours.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_wf_clear_error() -> i32;

    pub(crate) fn zkml_1to1_wf_hedge(
        v: *const u64,
        n: i64,
        p2: u64,
        block: i64,
        bmax: *mut u64,
        glob: *mut u64,
        st: *mut c_void,
    ) -> i32;
}

pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments.
    unsafe { zkml_1to1_wf_clear_error() }
}
