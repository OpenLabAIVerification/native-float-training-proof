//! The exception list from the device saturation flags.

use crate::gpu1to1::core::{DevErr, DevResult};
use crate::gpu1to1::k2::DevBuf;

/// Ascending indices with `sat[i] == 1`. No download when `nsat == 0`.
pub fn exceptions(nsat: u32, sat: &DevBuf<u8>) -> DevResult<Vec<usize>> {
    if nsat == 0 {
        return Ok(Vec::new());
    }
    let v = sat.download()?;
    let e: Vec<usize> = v.iter().enumerate().filter(|(_, s)| **s == 1).map(|(i, _)| i).collect();
    if e.len() != nsat as usize {
        return Err(DevErr::Shape("a2b: saturation count differs from the flags"));
    }
    Ok(e)
}
