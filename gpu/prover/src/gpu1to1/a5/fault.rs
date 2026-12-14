#![cfg(test)]
//! Device-test fault points of the A5 twins (test builds only).

use crate::gpu1to1::core::{DevErr, DevResult};
use std::cell::Cell;

thread_local! {
    /// The device step that fails on purpose (1-based), 0 = none.
    pub(crate) static FAIL_AT: Cell<u32> = const { Cell::new(0) };
    static STEP_NO: Cell<u32> = const { Cell::new(0) };
    /// Host resumes after a K3 failure past its first `fs`.
    pub(crate) static RESUMED: Cell<u32> = const { Cell::new(0) };
}

/// A forced `DevErr` at the chosen step.
pub(crate) fn forced(at: &'static str) -> DevResult<()> {
    let n = STEP_NO.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if FAIL_AT.with(|c| c.get()) == n {
        return Err(DevErr::Cuda { rc: -99, at });
    }
    Ok(())
}

pub(crate) fn reset_steps() {
    STEP_NO.with(|c| c.set(0));
}

pub(crate) fn note_resume() {
    RESUMED.with(|c| c.set(c.get() + 1));
}
