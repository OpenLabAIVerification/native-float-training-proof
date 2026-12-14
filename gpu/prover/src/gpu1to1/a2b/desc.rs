//! The layout descriptor for the device, and its C layout check.

use crate::committed_cast_lean::LeanParams;
use crate::gpu1to1::a2b_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult};
pub use crate::gpu1to1::model::a2b::CastDesc;
use crate::gpu1to1::model::a2b::{cast_desc, rust_desc_layout, DESC_LAYOUT};
use std::sync::OnceLock;

/// Rust and C agree on `CastDesc` and `A2bEntry` (checked once per process).
pub fn check_layout() -> DevResult<()> {
    static OK: OnceLock<bool> = OnceLock::new();
    let ok = *OK.get_or_init(|| {
        let mut v = [0u64; 10];
        // SAFETY: `v` holds 10 words and the entry writes at most `cap`.
        let k = unsafe { ffi::zkml_1to1_a2b_desc_layout(v.as_mut_ptr(), v.len() as i32) };
        k == 10 && v == DESC_LAYOUT && rust_desc_layout() == DESC_LAYOUT
    });
    if ok { Ok(()) } else { Err(DevErr::Shape("a2b: CastDesc layout differs between Rust and C")) }
}

/// The descriptor of `p`; `DevErr::Shape` outside the 16-slot class.
pub fn desc_for(p: &LeanParams) -> DevResult<CastDesc> {
    check_layout()?;
    cast_desc(p).map_err(DevErr::Shape)
}
