//! FFI of `cuda/1to1/s2txs.cu` (the port transcript t on the device); rc -10 stream, -11 params, -12 null.

use std::ffi::c_void;

unsafe extern "C" {
    pub(crate) fn zkml_1to1_txs_init(st: *mut c_void, label: *const u8, n: u32, k3: u32, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_txs_absorb_bytes(st: *mut c_void, p: *const u8, n: u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_txs_absorb_words(
        st: *mut c_void,
        w: *const u64,
        count: u64,
        canon: u32,
        refusal: *mut u32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_absorb_packed(
        st: *mut c_void,
        w: *const u64,
        count: u64,
        width: u32,
        refusal: *mut u32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_tview_absorb(
        st: *mut c_void,
        tag: *const u8,
        tl: u32,
        kind: u32,
        p: *const u8,
        n: u64,
        refusal: *mut u32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_bulk_image(
        st: *mut c_void,
        blob_len: u64,
        chunk: u64,
        root: *const u8,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_digest(st: *const c_void, out32: *mut u8, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_txs_squeeze3(st: *mut c_void, out3: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_txs_tview_squeeze3(
        st: *mut c_void,
        tag: *const u8,
        tl: u32,
        out3: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_tview_index(
        st: *mut c_void,
        tag: *const u8,
        tl: u32,
        n: u64,
        out1: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_txs_round(
        st: *mut c_void,
        poly: *const u64,
        nelem: u32,
        deg: u32,
        pick: u32,
        chal: *mut u64,
        log: *mut u64,
        refusal: *mut u32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_b3_absorb_par(
        st: *mut c_void,
        tag: *const u8,
        tl: u32,
        pay: *const u8,
        plen: u64,
        scratch: *mut u32,
        scratch_words: u64,
        s: *mut c_void,
    ) -> i32;
}
