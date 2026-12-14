//! Exact-cast twin FFI. Entry points `zkml_1to1_s2a1_<name>` live in
//! `cuda/1to1/s2a1_cast.cu`; each returns 0, a `cudaError_t` or a negative
//! code of ours (-10 legacy or null stream, -11 parameters, -12 null pointer,
//! -13 length).

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_s2a1_clear_error() -> i32;

    /// A non-blocking stream of a test's own (the twins use K2's).
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_stream_create(out: *mut *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_s2a1_sync(st: *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_s2a1_ct_check(
        ty: i32,
        grid: i32,
        f: u32,
        sat: i32,
        kcap: u32,
        lo: *const i64,
        hi: *const i64,
        sp: *const u8,
        sn: *const u8,
        keys: *mut i64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_s2a1_ct_digest(bytes: *const u8, len: usize, digest: *mut u8, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_s2a1_ct_build(
        ty: i32,
        grid: i32,
        f: u32,
        sat: i32,
        kcap: u32,
        val: *mut i64,
        lo: *mut i64,
        hi: *mut i64,
        sp: *mut u8,
        sn: *mut u8,
        keys: *mut i64,
        bytes: *mut u8,
        digest: *mut u8,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_s2a1_witness(
        ty: i32,
        f: u32,
        sat: i32,
        lo: *const i64,
        hi: *const i64,
        sp: *const u8,
        sn: *const u8,
        keys: *const i64,
        w: *const u64,
        n: i64,
        code: *mut u32,
        ls: *mut u64,
        legs: *mut u64,
        limbs: *mut u64,
        mult: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    // Graph capture and test copies (R-11 tests only).
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_capture_begin(st: *mut c_void) -> i32;

    /// `*active`: 1 capturing, 0 not, -1 the capture was voided.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_capture_status(st: *mut c_void, active: *mut i32) -> i32;

    /// Ends the capture, sets the node count and the instantiated graph.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_capture_end(st: *mut c_void, out: *mut *mut c_void, nodes: *mut usize) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_graph_destroy(exec: *mut c_void) -> i32;

    /// `cudaMemsetAsync` on a non-blocking stream.
    pub(crate) fn zkml_1to1_s2a1_fill(dst: *mut c_void, byte: i32, bytes: usize, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_copy(dst: *mut c_void, src: *const c_void, bytes: usize, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a1_stream_destroy(st: *mut c_void) -> i32;
}

/// Clears a pending CUDA error; returns it.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments.
    unsafe { zkml_1to1_s2a1_clear_error() }
}
