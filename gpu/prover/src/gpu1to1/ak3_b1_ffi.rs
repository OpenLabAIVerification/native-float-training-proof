//! FFI of `cuda/1to1/ak3b1_b1.cu`; rc -10 stream, -11 params, -12 null.

use std::ffi::c_void;

pub(crate) const TD_MAX: usize = 24;

/// A table of a low DS round: kind 0 full (slot), 1 block, 2 low eq, 3 base column.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Td {
    pub p: *const u64,
    pub kind: u32,
    pub slot: u32,
}

unsafe extern "C" {
    pub(crate) fn zkml_1to1_ak3b1_fold0(
        td: *const Td,
        ncol: u32,
        l: u64,
        r: *const u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_round(
        td: *const Td,
        tabs: *const u64,
        l: u64,
        rl: u32,
        prog: *const u64,
        nmono: u32,
        partials: *mut u64,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_clear_error() -> i32;
    pub(crate) fn zkml_1to1_ak3b1_log(on: i32) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_log_read(out: *mut u32, cap: u64, n: *mut u64) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_scan(
        w: *const u64,
        ncl: u32,
        nb: u64,
        fb: *mut u32,
        xs: *mut u32,
        wv: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_red(fb: *const u32, nb: u64, out: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_oh(xs: *const u32, ncl: u32, n: u64, oh: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_blk(
        fb: *const u32,
        wv: *const u64,
        summary: *const u64,
        nb: u64,
        cols: *const *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_pow(f_lo: u32, out: *mut u64, st: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_cast(
        w: *const u64,
        fb: *const u32,
        ncl: u32,
        n: u64,
        f_lo: u32,
        kk: u32,
        wf: *mut u64,
        lf: *mut u64,
        hf: *mut u64,
        idx: *mut u32,
        code: *mut u32,
        ell: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_ak3b1_expand(
        col: *const u64,
        ncl: u32,
        n: u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}
