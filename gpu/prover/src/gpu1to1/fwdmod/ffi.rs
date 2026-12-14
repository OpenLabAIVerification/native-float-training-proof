//! FFI of `cuda/1to1/fwdm_core.cu`: 0 or a `cudaError_t`.

use std::ffi::c_void;

unsafe extern "C" {
    pub fn zkml_1to1_fwdm_memset(p: *mut u8, v: i32, bytes: usize, s: *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_read(host: *mut u8, dev: *const u8, bytes: usize, s: *mut c_void) -> i32;
}

unsafe extern "C" {
    pub fn zkml_1to1_fwdm_mem_free(free_b: *mut usize, total_b: *mut usize) -> i32;
}

unsafe extern "C" {
    pub fn zkml_1to1_fwdm_pin_alloc(p: *mut *mut u8, bytes: usize) -> i32;
    pub fn zkml_1to1_fwdm_pin_free(p: *mut u8) -> i32;
    pub fn zkml_1to1_fwdm_d2h_async(host: *mut u8, dev: *const u8, bytes: usize, s: *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_event_create(ev: *mut *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_event_record(ev: *mut c_void, s: *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_event_sync(ev: *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_event_wait(s: *mut c_void, ev: *mut c_void) -> i32;
    pub fn zkml_1to1_fwdm_event_destroy(ev: *mut c_void) -> i32;
}

unsafe extern "C" {
    pub fn zkml_1to1_fwdm_write(dev: *mut u8, host: *const u8, bytes: usize, s: *mut c_void) -> i32;
}
