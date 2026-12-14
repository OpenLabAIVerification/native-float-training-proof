//! `ZKML_V13_CENSUS=1`: per-site maxima that the spec v1.3 bounds assume.
//!
//! Read-only, like `ZKML_WEXP_DELTA_CENSUS`: it prints `[V13-CENSUS]` lines
//! and feeds no value, no transcript byte and no dispatch decision.

use crate::goldilocks::Goldilocks as B;
use crate::wide::decompose_exact_dyadic;

/// `(p - 1) / 2` for Goldilocks.
const HALF_P: u128 = (1u128 << 63) - (1u128 << 31);

pub fn on() -> bool {
    crate::runtime::flag("ZKML_V13_CENSUS")
}

fn lg(v: u128) -> f64 {
    if v == 0 { f64::NEG_INFINITY } else { (v as f64).log2() }
}

fn signed(v: B, frac: u32) -> Option<i128> {
    decompose_exact_dyadic(v, frac, 64).map(|(s, m)| if s { -(m as i128) } else { m as i128 })
}

/// RMSNorm input at `frac`: max per-row `sum_sq` of the integers `x 2^frac`.
pub fn rms_site(site: &str, layer: usize, x: &[B], frac: u32, rows: usize, cols: usize) {
    let (mut best, mut best_row, mut max_abs, mut fails) = (0u128, 0usize, 0u64, 0usize);
    for r in 0..rows {
        let mut ss = 0u128;
        for &v in &x[r * cols..(r + 1) * cols] {
            match decompose_exact_dyadic(v, frac, 64) {
                Some((_, m)) => {
                    ss = ss.saturating_add(m as u128 * m as u128);
                    max_abs = max_abs.max(m);
                }
                None => fails += 1,
            }
        }
        if ss > best {
            (best, best_row) = (ss, r);
        }
    }
    let unit = 2f64.powi(-(frac as i32));
    let rms = ((best as f64) / cols as f64).sqrt() * unit;
    println!(
        "[V13-CENSUS] rms site={site} L{layer} frac={frac} rows={rows} cols={cols} \
         max_sum_sq=2^{:.3} row={best_row} over_half_p={} wrap_margin_bits={:.3} \
         max_abs_x=2^{:.3} max_abs_x_real={:.4} max_row_rms_real={rms:.4} \
         sum_sq_at_frac19=2^{:.3} decode_fail={fails}",
        lg(best),
        best > HALF_P,
        lg(HALF_P) - lg(best),
        lg(max_abs as u128),
        max_abs as f64 * unit,
        lg(best) + 2.0 * (19.0 - frac as f64),
    );
}

/// One head: the scaled scores at `frac` (mask term added back on masked
/// cells), the row maxima and the denominators, against `B_s` and `2^span`.
#[allow(clippy::too_many_arguments)]
pub fn head(
    layer: usize,
    head: usize,
    scaled: &[B],
    frac: u32,
    s: usize,
    sk: usize,
    denom: &[u128],
    n_dim_vars: usize,
) {
    let mask_term = 1i128 << (crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 + frac);
    let (mut max_u, mut max_m, mut max_rho, mut max_excess) = (0i128, 0i128, 0i128, i128::MIN);
    let (mut smax_lo, mut smax_hi, mut fails) = (i128::MAX, i128::MIN, 0usize);
    for r in 0..s {
        let row = &scaled[r * sk..(r + 1) * sk];
        let raw: Vec<Option<i128>> = row
            .iter()
            .enumerate()
            .map(|(c, &v)| signed(v, frac).map(|i| if c > r { i + mask_term } else { i }))
            .collect();
        let live = || raw.iter().take((r + 1).min(sk)).flatten();
        let Some(&smax) = live().max() else { continue };
        let smin = *live().min().unwrap();
        (smax_lo, smax_hi) = (smax_lo.min(smax), smax_hi.max(smax));
        max_rho = max_rho.max(smax - smin);
        for (c, v) in raw.iter().enumerate() {
            match v {
                None => fails += 1,
                Some(i) if c > r => {
                    max_m = max_m.max(i.abs());
                    max_excess = max_excess.max(i - smax);
                }
                Some(i) => max_u = max_u.max(i.abs()),
            }
        }
    }
    let n = n_dim_vars as u32;
    let span = 18 + n.div_ceil(2) + frac + 1;
    let bound = |sat: u128| (sat * sat) << (n + frac - n / 2);
    let (b480, b448) = (bound(480), bound(448));
    let max_abs = max_u.max(max_m) as u128;
    let d_max = denom.iter().copied().max().unwrap_or(0);
    let d_min = denom.iter().copied().min().unwrap_or(0);
    let at_cap = denom.iter().filter(|&&d| d == 1u128 << 32).count();
    let over = denom.iter().filter(|&&d| d > 1u128 << 32).count();
    println!(
        "[V13-CENSUS] head L{layer} h{head} frac={frac} span={span} \
         max_abs_score_unmasked=2^{:.3} max_abs_score_masked=2^{:.3} \
         B_s480=2^{:.3} B_s448=2^{:.3} margin480_bits={:.3} margin448_bits={:.3} \
         measured_margin_bits={:.3} max_rho_unmasked=2^{:.3} max_masked_excess={} \
         smax=[{smax_lo},{smax_hi}] D_max={d_max} (2^{:.4}) D_min={d_min} \
         D_eq_2^32={at_cap} D_over_2^32={over} decode_fail={fails}",
        lg(max_u as u128),
        lg(max_m as u128),
        lg(b480),
        lg(b448),
        span as f64 - lg(2 * b480),
        span as f64 - lg(2 * b448),
        span as f64 - lg(2 * max_abs),
        lg(max_rho as u128),
        max_excess,
        lg(d_max),
    );
}

/// One head's requant cells: the largest `|q|` against `2^31`.
pub fn requant(layer: usize, head: usize, cells: &[crate::resident::attn::ops::RequantCell], frac: u32) {
    let q = cells.iter().map(|c| c.q_mag).max().unwrap_or(0);
    let rem = cells.iter().map(|c| c.rem_mag).max().unwrap_or(0);
    println!(
        "[V13-CENSUS] requant L{layer} h{head} out_frac={frac} max_abs_q=2^{:.3} q_cap=2^31 \
         over_cap={} max_abs_rem=2^{:.3}",
        lg(q as u128),
        q >= 1u64 << 31,
        lg(rem as u128),
    );
}

/// The layer's requant domain: `avn` is `Some` in the head domain.
pub fn layer(layer: usize, avn: Option<u32>, attn_frac: u32) {
    println!("[V13-CENSUS] layer L{layer} avn={avn:?} attn_frac={attn_frac}");
}
