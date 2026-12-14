//! A1b deltas leaf: the twin of `stark::wide_exp_ext::block_witness` (hook
//! H36). Flag `ZKML_1TO1_A1B`. Device code: `cuda/1to1/a1b_deltas.cu`.
//! Model and device test cases: `model/a1b_deltas.rs`, `tests/a1b_deltas.rs`.
//!
//! No transcript call. On any failed pin check the twin returns `None`, so the
//! pin body runs and panics with its own message. `scaled` is never published:
//! at the shared-alpha arm it is a temporary or a reused per-head buffer.
//! The device `rho` is published for H16 only, which forgets it.

use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror;
use crate::gpu1to1::model::a1b_deltas as model;
use crate::wide_exp::WideExpConfig;
use std::ffi::c_void;

pub const KEYS: &[&str] = &["sub.1to1.a1b.deltas"];

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    fn zkml_1to1_a1b_deltas_clear_error() -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zkml_1to1_a1b_deltas_rows(
        scaled: *const u64,
        rows: usize,
        cols: usize,
        p2: u64,
        has_mask: i32,
        row_lo: u64,
        mask_term: i64,
        dig_w: u32,
        cap: i64,
        rho: *mut u64,
        rowmax: *mut u64,
        err: *mut u64,
        s: *mut c_void,
    ) -> i32;
}

/// Clears a pending CUDA error before the hook returns `None`.
fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a1b_deltas_clear_error() }
}

/// The device-test fault points live in a test-only file.
#[cfg(test)]
pub(crate) mod fault;
#[cfg(test)]
use fault::forced;

/// Non-test builds have no fault point.
#[cfg(not(test))]
#[inline(always)]
fn forced(_k: u32, _at: &'static str) -> DevResult<()> {
    Ok(())
}

/// H16 reads and forgets `rho` right after this hook: publish only then.
fn rho_consumer_on() -> bool {
    crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A1a) && crate::committed_wide_exp::committed_wide_exp_on()
}

/// H36 (`stark/wide_exp_ext.rs`, `block_witness`, after the shape assert):
/// `(s_max, rho)` as the pin returns them.
pub fn hook_block_witness(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> Option<(Vec<B>, Vec<i64>)> {
    let mut pr = TwinProbe::new("sub.1to1.a1b.deltas");
    let r = crate::profile::timed("sub.1to1.a1b.deltas", || {
        pr.try_dev(|| dev_block_witness(scaled, n_row_vars, n_col_vars, mask, cfg))
    });
    match r {
        Some(Some(out)) => Some(out),
        _ => {
            let _ = clear_error();
            None
        }
    }
}

/// `Ok(None)`: a pin check failed (the pin panics there).
fn dev_block_witness(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> DevResult<Option<(Vec<B>, Vec<i64>)>> {
    if n_row_vars >= 31 || n_col_vars >= 40 {
        return Err(DevErr::Shape("a1b_deltas: shape"));
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if rows.checked_mul(cols) != Some(scaled.len()) {
        return Err(DevErr::Shape("a1b_deltas: length"));
    }
    let p2 = model::canon(crate::wide::pow2::<B>(cfg.frac_bits as i32));
    forced(1, "a1b_deltas::upload")?;
    let sv = match mirror::lookup(scaled) {
        Some(v) => v,
        None => DevBuf::upload(scaled, Class::Work)?.view(),
    };
    let mut rho = DevBuf::<i64>::alloc(rows * cols, Class::Work)?;
    let mut rowmax = DevBuf::<i64>::alloc(rows, Class::Work)?;
    let mut err = DevBuf::<u64>::zeroed(1, Class::Work)?;
    forced(2, "a1b_deltas::rows")?;
    // SAFETY: `sv` holds rows*cols words; outputs are sized rows*cols, rows, 1.
    let rc = unsafe {
        zkml_1to1_a1b_deltas_rows(
            sv.ptr(),
            rows,
            cols,
            p2,
            mask.is_some() as i32,
            mask.unwrap_or(0) as u64,
            model::mask_term(cfg.frac_bits),
            cfg.num_digits.wrapping_mul(cfg.digit_bits),
            model::cap(cfg),
            rho.ptr_mut(),
            rowmax.ptr_mut(),
            err.ptr_mut(),
            Stream::main().raw(),
        )
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a1b_deltas::rows" });
    }
    forced(3, "a1b_deltas::download")?;
    let e = err.download()?;
    if e.first().copied().unwrap_or(1) != 0 {
        return Ok(None);
    }
    let m = rowmax.download()?;
    if m.iter().any(|v| v.unsigned_abs() >= 1u64 << model::MAX_SMAX) {
        return Ok(None);
    }
    let s_max = m.iter().map(|&v| crate::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), cfg.frac_bits)).collect();
    let host_rho = rho.download()?;
    if rho_consumer_on() {
        mirror::publish(&host_rho, rho);
    }
    Ok(Some((s_max, host_rho)))
}
