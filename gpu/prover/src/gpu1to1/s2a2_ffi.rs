//! FFI of the form-H requant twin (`cuda/1to1/s2a2_requant.cu`).
//! Returns 0, a `cudaError_t`, -10 bad stream, -11 parameters, -12 null.

use std::ffi::c_void;

unsafe extern "C" {
    pub(crate) fn zkml_1to1_s2a2_clear_error() -> i32;

    /// 1 when the device accepts `(dmb, qb)`, else 0.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_params_ok(dmb: u32, qb: u32) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_stream_create(out: *mut *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_s2a2_sync(st: *mut c_void) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_s2a2_requant(
        dmb: u32,
        qb: u32,
        n_vars: u32,
        row_vars: u32,
        d: *const u64,
        z: *const u64,
        rw: *mut u64,
        cols: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_capture_begin(st: *mut c_void) -> i32;

    /// `*active`: 1 capturing, 0 not, -1 the capture was voided.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_capture_status(st: *mut c_void, active: *mut i32) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_capture_end(st: *mut c_void, out: *mut *mut c_void, nodes: *mut usize) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_graph_destroy(exec: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_fill(dst: *mut c_void, byte: i32, bytes: usize, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_copy(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a2_stream_destroy(st: *mut c_void) -> i32;
}

/// Clears a pending CUDA error; returns it.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments.
    unsafe { zkml_1to1_s2a2_clear_error() }
}
