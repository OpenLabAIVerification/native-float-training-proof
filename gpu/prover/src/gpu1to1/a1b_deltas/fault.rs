#![cfg(test)]
//! Device-test fault points of the deltas twin (test builds only).

use crate::gpu1to1::core::{DevErr, DevResult};
use std::cell::Cell;

thread_local! {
    /// The device step that fails on purpose (1-based), 0 = none.
    pub(crate) static FAIL_AT: Cell<u32> = const { Cell::new(0) };
}

/// A forced `DevErr` at step `k` when `FAIL_AT` is `k`.
pub(crate) fn forced(k: u32, at: &'static str) -> DevResult<()> {
    if FAIL_AT.with(|c| c.get()) == k {
        return Err(DevErr::Cuda { rc: -99, at });
    }
    Ok(())
}
