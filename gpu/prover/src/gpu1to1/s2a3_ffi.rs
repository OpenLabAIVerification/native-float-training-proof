//! Wide-exp twin FFI. Entry points `zkml_1to1_s2a3_<name>` live in
//! `cuda/1to1/s2a3_exp.cu`; each returns 0, a `cudaError_t` or a negative
//! code of ours (-10 legacy or null stream, -11 parameters, -12 null pointer,
//! -13 length).

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_s2a3_clear_error() -> i32;

    /// A non-blocking stream of a test's own (the twin uses K2's).
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_stream_create(out: *mut *mut c_void) -> i32;

    pub(crate) fn zkml_1to1_s2a3_sync(st: *mut c_void) -> i32;

    /// Temp bytes of one push over `n` items.
    pub(crate) fn zkml_1to1_s2a3_temp_bytes(n: i64, lb: u32, hb: u32, out: *mut usize) -> i32;

    pub(crate) fn zkml_1to1_s2a3_witness(
        ns: u32,
        desc: *const u32,
        nb: u32,
        lb: u32,
        hb: u32,
        span: u32,
        heads: u32,
        h: u32,
        tab: *const u64,
        scores: *const u64,
        stacks: *mut u64,
        smax_col: *mut u64,
        denoms: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_s2a3_push(
        ns: u32,
        desc: *const u32,
        nb: u32,
        lb: u32,
        hb: u32,
        stacks: *const u64,
        pts: *const u64,
        keys_lo: *mut u32,
        vals_lo: *mut u64,
        keys_hi: *mut u32,
        vals_hi: *mut u64,
        keys_s: *mut u32,
        vals_s: *mut u64,
        keys_u: *mut u32,
        aggs: *mut u64,
        nruns: *mut i32,
        temp: *mut c_void,
        temp_bytes: usize,
        y_lo: *mut u64,
        y_hi: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    pub(crate) fn zkml_1to1_s2a3_split(
        ns: u32,
        desc: *const u32,
        nb: u32,
        lb: u32,
        hb: u32,
        tab: *const u64,
        stacks: *const u64,
        re: *const u64,
        vals: *mut u64,
        temp: *mut c_void,
        temp_bytes: usize,
        v_parts: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;

    // Graph capture and test copies (R-11 tests only).
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_capture_begin(st: *mut c_void) -> i32;

    /// `*active`: 1 capturing, 0 not, -1 the capture was voided.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_capture_status(st: *mut c_void, active: *mut i32) -> i32;

    /// Ends the capture, sets the node count and the instantiated graph.
    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_capture_end(st: *mut c_void, out: *mut *mut c_void, nodes: *mut usize) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_graph_launch(exec: *mut c_void, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_graph_destroy(exec: *mut c_void) -> i32;

    /// `cudaMemsetAsync` on a non-blocking stream.
    pub(crate) fn zkml_1to1_s2a3_fill(dst: *mut c_void, byte: i32, bytes: usize, st: *mut c_void) -> i32;

    #[cfg(test)]
    pub(crate) fn zkml_1to1_s2a3_stream_destroy(st: *mut c_void) -> i32;
}

/// Clears a pending CUDA error; returns it.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments.
    unsafe { zkml_1to1_s2a3_clear_error() }
}
