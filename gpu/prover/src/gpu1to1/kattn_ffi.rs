//! K-ATTN FFI (`cuda/kattn/kattn.h`): 0, a `cudaError_t` or a code below.

use std::ffi::c_void;

pub const ABI: u32 = 2;
pub const MAXB: usize = 8;
pub const DHEAD: usize = 64;

pub const RC_STREAM: i32 = -10;
pub const RC_SHAPE: i32 = -11;
pub const RC_NULL: i32 = -12;
pub const RC_WS: i32 = -13;
pub const RC_ABI: i32 = -14;
pub const RC_ALIGN: i32 = -15;
pub const RC_LEN: i32 = -16;
pub const RC_LOG: i32 = -17;

/// Refusal bits of the device word.
pub const E_NAN: u32 = 1;
pub const E_RANGE: u32 = 2;
pub const E_SPAN: u32 = 4;
pub const E_NOATT: u32 = 8;
pub const E_DENOM: u32 = 16;
pub const E_AVFRAC: u32 = 32;

/// Write slot 3 of every stack as zeros.
pub const ZERO_SLOT3: u32 = 1;
/// Test: pass 2 and the av pass take the runtime R-h chain.
pub const GENERIC: u32 = 2;

/// `KattnArgs` of `kattn.h`, field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KattnArgs {
    pub abi: u32,
    pub flags: u32,
    pub ns: u32,
    pub heads: u32,
    pub kv: u32,
    pub nb: u32,
    pub desc: [u32; 3 * MAXB],
    pub lb: u32,
    pub hb: u32,
    pub span: u32,
    pub db: u32,
    pub out: u32,
    pub vf: u32,
    pub q_codes: *const u8,
    pub k_codes: *const u8,
    pub v_codes: *const u8,
    pub tj: *const u32,
    pub ws: *mut c_void,
    pub ws_bytes: u64,
    pub stacks: *mut u64,
    pub acol: *mut u64,
    pub packed: *mut u64,
    pub smax_col: *mut u64,
    pub argf: *mut u32,
    pub denoms: *mut u64,
    pub av_int: *mut i64,
    pub av_field: *mut u64,
    pub err: *mut u32,
    /// Element counts of the buffers above (ABI 2); least values in `kattn.h`.
    pub q_len: u64,
    pub k_len: u64,
    pub v_len: u64,
    pub tj_len: u64,
    pub stacks_len: u64,
    pub acol_len: u64,
    pub packed_len: u64,
    pub smax_len: u64,
    pub argf_len: u64,
    pub denoms_len: u64,
    pub av_int_len: u64,
    pub av_field_len: u64,
    pub err_len: u64,
}

/// Launch-log ids of `kattn.h` (`KATTN_LG_*`).
pub const LG_NAMES: [&str; 8] = ["k_decode_q", "k_decode_k", "k_decode_v", "k_pass1", "k_pass2", "k_av", "k_tj", "memset_slot3"];

unsafe extern "C" {
    #[link_name = "zkml_1to1_kattn_abi"]
    pub fn kattn_abi() -> i32;
    #[link_name = "zkml_1to1_kattn_ws_bytes"]
    pub fn kattn_ws_bytes(a: *const KattnArgs, out: *mut u64) -> i32;
    #[link_name = "zkml_1to1_kattn_sizes"]
    pub fn kattn_sizes(a: *const KattnArgs, n_stack: *mut u64, n_elems: *mut u64) -> i32;
    #[link_name = "zkml_1to1_kattn_run"]
    pub fn kattn_run(a: *const KattnArgs, st: *mut c_void) -> i32;
    #[link_name = "zkml_1to1_kattn_tj_from_tab"]
    pub fn kattn_tj_from_tab(tab: *const u64, lb: u32, db: u32, out: u32, tj: *mut u32, st: *mut c_void) -> i32;
    /// Non-zero clears and starts the launch log; 0 stops it.
    #[link_name = "zkml_1to1_kattn_launch_log"]
    pub fn kattn_launch_log(on: i32) -> i32;
    /// Word count (5 per launch); a null `out` only counts; `RC_LOG` on overflow.
    #[link_name = "zkml_1to1_kattn_launch_read"]
    pub fn kattn_launch_read(out: *mut u32, cap: u32) -> i32;
}
