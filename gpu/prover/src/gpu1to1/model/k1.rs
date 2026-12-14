//! K1: ungated host model. It shares no code with the pin oracle:
//! field ops on `spec_gl` limbs, integers in plain loops. The
//! laptop test below compares model and pin; `tests/k1.rs` adds the device.

use crate::gpu1to1::model::k6 as k6m;
use crate::spec_gl::{self, S};

/// `MapOp` / `ZipOp` / `ScanKind` codes as in `k1.rs` (repr values).
pub fn map_b(op: u32, x: &[u64], c: u64) -> Vec<u64> {
    x.iter()
        .map(|&a| match op {
            0 => k6m::neg(a),
            1 => spec_gl::mul(a, a),
            2 => spec_gl::add(a, c),
            3 => spec_gl::sub(a, c),
            4 => spec_gl::mul(a, c),
            _ => spec_gl::sub(c, a),
        })
        .collect()
}

pub fn map_e(op: u32, x: &[S], c: S) -> Vec<S> {
    x.iter()
        .map(|&a| match op {
            0 => k6m::s_neg(a),
            1 => spec_gl::s_mul(a, a),
            2 => spec_gl::s_add(a, c),
            3 => spec_gl::s_sub(a, c),
            4 => spec_gl::s_mul(a, c),
            _ => spec_gl::s_sub(c, a),
        })
        .collect()
}

pub fn lift(x: &[u64]) -> Vec<S> {
    x.iter().map(|&a| spec_gl::base_s(a)).collect()
}

fn zip1_b(op: u32, a: u64, b: u64, c: u64) -> u64 {
    match op {
        0 => spec_gl::add(a, b),
        1 => spec_gl::sub(a, b),
        2 => spec_gl::mul(a, b),
        3 => spec_gl::add(spec_gl::mul(a, b), c),
        _ => spec_gl::add(a, spec_gl::mul(c, b)),
    }
}

fn zip1_e(op: u32, a: S, b: S, c: S) -> S {
    match op {
        0 => spec_gl::s_add(a, b),
        1 => spec_gl::s_sub(a, b),
        2 => spec_gl::s_mul(a, b),
        3 => spec_gl::s_add(spec_gl::s_mul(a, b), c),
        _ => spec_gl::s_add(a, spec_gl::s_mul(c, b)),
    }
}

pub fn zip_b(op: u32, a: &[u64], b: &[u64], c: u64) -> Vec<u64> {
    a.iter().zip(b).map(|(&x, &y)| zip1_b(op, x, y, c)).collect()
}

pub fn zip_e(op: u32, a: &[S], b: &[S], c: S) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| zip1_e(op, x, y, c)).collect()
}

pub fn zip_be(op: u32, a: &[u64], b: &[S], c: S) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| zip1_e(op, spec_gl::base_s(x), y, c)).collect()
}

/// Serial scan. kind: 0 sum incl, 1 sum excl, 2 product incl, 3 product excl.
pub fn scan_b(kind: u32, x: &[u64]) -> Vec<u64> {
    let (id, op): (u64, fn(u64, u64) -> u64) = if kind < 2 { (0, spec_gl::add) } else { (1, spec_gl::mul) };
    let mut acc = id;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = op(acc, v);
            if kind & 1 == 1 { before } else { acc }
        })
        .collect()
}

pub fn scan_e(kind: u32, x: &[S]) -> Vec<S> {
    let (id, op): (S, fn(S, S) -> S) =
        if kind < 2 { (spec_gl::ZERO, spec_gl::s_add) } else { (spec_gl::ONE, spec_gl::s_mul) };
    let mut acc = id;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = op(acc, v);
            if kind & 1 == 1 { before } else { acc }
        })
        .collect()
}

pub fn scan_u64(exclusive: bool, x: &[u64]) -> Vec<u64> {
    let mut acc = 0u64;
    x.iter()
        .map(|&v| {
            let before = acc;
            acc = acc.wrapping_add(v);
            if exclusive { before } else { acc }
        })
        .collect()
}

fn segs(off: &[u64], n: usize) -> Option<Vec<(usize, usize)>> {
    let mut v = Vec::new();
    for w in off.windows(2) {
        let (lo, hi) = (w[0] as usize, w[1] as usize);
        if hi < lo || hi > n {
            return None;
        }
        v.push((lo, hi));
    }
    Some(v)
}

/// `None` on offsets that are not monotone or pass `x`.
pub fn seg_sum_b(x: &[u64], off: &[u64]) -> Option<Vec<u64>> {
    Some(segs(off, x.len())?.iter().map(|&(lo, hi)| x[lo..hi].iter().fold(0, |a, &v| spec_gl::add(a, v))).collect())
}

pub fn seg_sum_e(x: &[S], off: &[u64]) -> Option<Vec<S>> {
    Some(
        segs(off, x.len())?
            .iter()
            .map(|&(lo, hi)| x[lo..hi].iter().fold(spec_gl::ZERO, |a, &v| spec_gl::s_add(a, v)))
            .collect(),
    )
}

/// `None` on bad offsets or a row sum over `u64::MAX`.
pub fn seg_sum_u64_wide(x: &[u64], off: &[u64]) -> Option<Vec<u64>> {
    segs(off, x.len())?
        .iter()
        .map(|&(lo, hi)| {
            let mut d: u128 = 0;
            for &v in &x[lo..hi] {
                d += v as u128;
            }
            if d > u64::MAX as u128 { None } else { Some(d as u64) }
        })
        .collect()
}

pub fn sum_b(x: &[u64]) -> u64 {
    x.iter().fold(0, |a, &v| spec_gl::add(a, v))
}

pub fn sum_e(x: &[S]) -> S {
    x.iter().fold(spec_gl::ZERO, |a, &v| spec_gl::s_add(a, v))
}

pub fn gather<T: Copy>(src: &[T], idx: &[u32]) -> Option<Vec<T>> {
    idx.iter().map(|&i| src.get(i as usize).copied()).collect()
}

/// `None` on an index past `out` or a duplicate index.
pub fn scatter<T: Copy>(src: &[T], idx: &[u32], out: &mut [T]) -> Option<()> {
    let mut seen = vec![false; out.len()];
    for (&v, &i) in src.iter().zip(idx) {
        let i = i as usize;
        if i >= out.len() || seen[i] {
            return None;
        }
        seen[i] = true;
        out[i] = v;
    }
    Some(())
}

/// Element-wise inverse. `z2z`: 0 -> 0, else a zero is `None`. `mask[i] == 0`:
/// 0 and `x[i]` unread.
pub fn batch_inverse_b(x: &[u64], mask: Option<&[u8]>, z2z: bool) -> Option<Vec<u64>> {
    let mut v = Vec::with_capacity(x.len());
    for (i, &a) in x.iter().enumerate() {
        if mask.is_some_and(|m| m[i] == 0) {
            v.push(0);
        } else if a == 0 {
            if !z2z {
                return None;
            }
            v.push(0);
        } else {
            v.push(k6m::inv(a)?);
        }
    }
    Some(v)
}

pub fn batch_inverse_e(x: &[S], mask: Option<&[u8]>, z2z: bool) -> Option<Vec<S>> {
    let mut v = Vec::with_capacity(x.len());
    for (i, &a) in x.iter().enumerate() {
        if mask.is_some_and(|m| m[i] == 0) {
            v.push(spec_gl::ZERO);
        } else if a == spec_gl::ZERO {
            if !z2z {
                return None;
            }
            v.push(spec_gl::ZERO);
        } else {
            v.push(k6m::s_inv(a)?);
        }
    }
    Some(v)
}

/// `None` on a key `>= n_bins`.
pub fn histogram(keys: &[u32], n_bins: usize) -> Option<Vec<u64>> {
    let mut c = vec![0u64; n_bins];
    for &k in keys {
        *c.get_mut(k as usize)? += 1;
    }
    Some(c)
}

pub fn counts_to_field(c: &[u64]) -> Vec<u64> {
    c.iter().map(|&x| if x >= k6m::P { x - k6m::P } else { x }).collect()
}

/// Table index of each witness value, last table position wins; `None`
/// for a value in no position. The consumer's map, for the oracle check.
pub fn last_wins_keys(w: &[u64], table: &[u64]) -> Option<Vec<u32>> {
    let mut at = std::collections::HashMap::new();
    for (j, &t) in table.iter().enumerate() {
        at.insert(t, j as u32);
    }
    w.iter().map(|v| at.get(v).copied()).collect()
}

/// Lengths of the K1 cases.
pub const LENS: &[usize] = &[0, 1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 2047, 2048, 2049, 8191, 8192, 8193];

/// Field values with the edges first, then a deterministic stream.
pub fn vals(n: usize, seed: u64) -> Vec<u64> {
    let e = k6m::base_edges();
    let mut v: Vec<u64> = e.into_iter().take(n).collect();
    v.extend(k6m::lcg(seed, n.saturating_sub(v.len())).map(|x| x % k6m::P));
    v
}

pub fn ext_vals(n: usize, seed: u64) -> Vec<S> {
    let a = vals(n, seed);
    let b = vals(n, seed ^ 0x55);
    // Coordinates above 1 repeat coordinate 1 (k = 2 values unchanged).
    a.iter().zip(b.iter().rev()).map(|(&x, &y)| std::array::from_fn(|i| if i == 0 { x } else { y })).collect()
}

/// Wide-exp shapes (pin `src/committed_wide_exp/tests.rs`): `(s_max, rho)`
/// built as the reveal path builds it; `big` puts residuals near the span top.
pub mod wexp {
    use zkml_reduction::committed_wide_exp::{rho_span_bits, WexpParams};
    use zkml_reduction::goldilocks::Goldilocks as B;
    use zkml_reduction::stark::wide_exp_ext::is_masked;
    use zkml_reduction::wide::fixed_point_to_field;
    use zkml_reduction::wide_exp::WideExpConfig;

    pub const CFG: WideExpConfig = WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

    pub fn params(nrv: usize, ncv: usize, mask: Option<usize>) -> WexpParams {
        WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: 0, cfg: CFG }
    }

    pub fn witness(p: &WexpParams, seed: u64, big: bool) -> (Vec<B>, Vec<i64>) {
        let (rows, cols) = (p.rows(), p.cols());
        let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
        let mut r = super::k6m::lcg(seed, rows * cols * 2);
        let mut s_max = Vec::with_capacity(rows);
        let mut rho = vec![0i64; rows * cols];
        for row in 0..rows {
            let raw: Vec<i64> = (0..cols)
                .map(|c| {
                    let x = r.next().unwrap_or(1);
                    if big {
                        let d = ((1i64 << span) - 1 - (x % 8) as i64) * if c % 3 == 0 { -1 } else { 1 };
                        d / 2
                    } else {
                        (x % (1 << (p.cfg.frac_bits + 4))) as i64 - (1 << (p.cfg.frac_bits + 3))
                    }
                })
                .collect();
            let m = (0..cols).filter(|&c| !is_masked(p.mask, row, c)).map(|c| raw[c]).max().unwrap_or(0);
            s_max.push(fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), p.cfg.frac_bits));
            for c in 0..cols {
                rho[row * cols + c] = m - raw[c];
            }
        }
        (s_max, rho)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu1to1::core::{B, E};
    use ark_ff::{Field, PrimeField, Zero};
    use zkml_reduction::committed_cast_logup as logup;
    use zkml_reduction::committed_wide_exp as cwe;

    fn u(x: B) -> u64 {
        x.into_bigint().0[0]
    }
    fn su(x: E) -> S {
        crate::goldilocks::ext_coords(&x).map(u)
    }
    fn e(s: S) -> E {
        crate::goldilocks::ext_from_coords(s.map(B::from))
    }

    #[test]
    fn k1_model_elementwise_matches_arkworks() {
        let a = vals(300, 1);
        let b = vals(300, 2);
        let c = 0x1234_5678_9abc_u64;
        let ar = |op: u32, x: B, y: B, k: B| match op {
            0 => x + y,
            1 => x - y,
            2 => x * y,
            3 => x * y + k,
            _ => x + k * y,
        };
        for op in 0..5 {
            for (i, v) in zip_b(op, &a, &b, c).into_iter().enumerate() {
                assert_eq!(v, u(ar(op, B::from(a[i]), B::from(b[i]), B::from(c))), "zip_b {op} {i}");
            }
        }
        let mr = |op: u32, x: B, k: B| match op {
            0 => -x,
            1 => x * x,
            2 => x + k,
            3 => x - k,
            4 => x * k,
            _ => k - x,
        };
        for op in 0..6 {
            for (i, v) in map_b(op, &a, c).into_iter().enumerate() {
                assert_eq!(v, u(mr(op, B::from(a[i]), B::from(c))), "map_b {op} {i}");
            }
        }
        let ae = ext_vals(200, 3);
        let be = ext_vals(200, 4);
        let ce: S = std::array::from_fn(|i| [5, 9, 13][i]);
        for op in 0..5 {
            for (i, v) in zip_e(op, &ae, &be, ce).into_iter().enumerate() {
                let r = match op {
                    0 => e(ae[i]) + e(be[i]),
                    1 => e(ae[i]) - e(be[i]),
                    2 => e(ae[i]) * e(be[i]),
                    3 => e(ae[i]) * e(be[i]) + e(ce),
                    _ => e(ae[i]) + e(ce) * e(be[i]),
                };
                assert_eq!(v, su(r), "zip_e {op} {i}");
            }
            for (i, v) in zip_be(op, &a[..200], &be, ce).into_iter().enumerate() {
                let x = zkml_reduction::goldilocks::lift(B::from(a[i]));
                let r = match op {
                    0 => x + e(be[i]),
                    1 => x - e(be[i]),
                    2 => x * e(be[i]),
                    3 => x * e(be[i]) + e(ce),
                    _ => x + e(ce) * e(be[i]),
                };
                assert_eq!(v, su(r), "zip_be {op} {i}");
            }
        }
    }

    #[test]
    fn k1_model_batch_inverse_matches_the_pin() {
        for &n in &[1usize, 2, 8191, 8192, 8193, 20000] {
            let x = ext_vals(n, n as u64);
            let x: Vec<S> = x.into_iter().map(|s| if s == spec_gl::ZERO { spec_gl::ONE } else { s }).collect();
            let pin = logup::batch_inverse(&x.iter().map(|&s| e(s)).collect::<Vec<_>>()).map(|v| v.into_iter().map(su).collect::<Vec<_>>());
            assert_eq!(batch_inverse_e(&x, None, false), pin, "n {n}");
            for z in [0, 8191, 8192, n - 1] {
                if z >= n {
                    continue;
                }
                let mut y = x.clone();
                y[z] = spec_gl::ZERO;
                let ye: Vec<E> = y.iter().map(|&s| e(s)).collect();
                assert!(logup::batch_inverse(&ye).is_none());
                assert_eq!(batch_inverse_e(&y, None, false), None, "zero at {z}");
            }
        }
    }

    #[test]
    fn k1_model_zero_to_zero_and_row_sum_match_build_witness() {
        let tab = cwe::TabExp::new(wexp::CFG).expect("tab");
        let mut hits = (0, 0);
        for (seed, big, mask) in [(1u64, false, Some(8usize)), (2, true, Some(8)), (3, false, None), (4, true, None)] {
            let p = wexp::params(3, 4, mask);
            let (s_max, rho) = wexp::witness(&p, seed, big);
            let wit = cwe::build_witness(&p, &tab, &s_max, &rho).expect("honest witness");
            let hm: Vec<u64> = wit.cols[cwe::C_HI]
                .iter()
                .zip(&wit.mm)
                .map(|(&h, &m)| spec_gl::add(u(h), u(m)))
                .collect();
            let hinv: Vec<u64> = wit.cols[cwe::C_HINV].iter().map(|&x| u(x)).collect();
            assert_eq!(batch_inverse_b(&hm, None, true), Some(hinv), "C_HINV seed {seed}");
            hits.0 += hm.iter().filter(|&&v| v == 0).count();
            hits.1 += wit.cols[cwe::C_HI].iter().zip(&wit.mm).filter(|(h, m)| !h.is_zero() && m.is_zero()).count();
            let ev: Vec<u64> = wit.cols[cwe::C_E].iter().map(|&x| u(x)).collect();
            let off: Vec<u64> = (0..=p.rows()).map(|r| (r * p.cols()) as u64).collect();
            assert_eq!(seg_sum_u64_wide(&ev, &off), Some(wit.denom.clone()), "denom seed {seed}");
        }
        assert!(hits.0 > 0 && hits.1 > 0, "fixture must hit hm = 0 and (hi != 0, m = 0): {hits:?}");
        let big = vec![u64::MAX / 2 + 1, u64::MAX / 2 + 1];
        assert_eq!(seg_sum_u64_wide(&big, &[0, 2]), None, "a row sum over u64::MAX");
    }

    #[test]
    fn k1_model_histogram_matches_multiplicities() {
        let table: Vec<u64> = (0..300u64).map(|i| (i * 7919) % 257).collect();
        let w: Vec<u64> = vals(5000, 9).into_iter().map(|x| table[(x % 300) as usize]).collect();
        let keys = last_wins_keys(&w, &table).expect("in table");
        let tb: Vec<B> = table.iter().map(|&x| B::from(x)).collect();
        let wb: Vec<B> = w.iter().map(|&x| B::from(x)).collect();
        assert_eq!(histogram(&keys, table.len()), logup::multiplicities(&wb, &tb));
        assert_eq!(histogram(&[3], 3), None);
        let mut wb2 = wb.clone();
        wb2.push(B::from(100_000u64));
        assert!(logup::multiplicities(&wb2, &tb).is_none());
        assert!(last_wins_keys(&[100_000], &table).is_none());
    }

    #[test]
    fn k1_model_scans_and_sums_are_serial_loops() {
        let x = vals(5000, 5);
        let sb = scan_b(0, &x);
        assert_eq!(sb.last().copied(), Some(sum_b(&x)));
        let pe = scan_b(3, &x[..10]);
        let mut acc = B::from(1u64);
        for i in 0..10 {
            assert_eq!(pe[i], u(acc));
            acc *= B::from(x[i]);
        }
        assert_eq!(scan_u64(true, &[1, 2, 3]), vec![0, 1, 3]);
        assert_eq!(seg_sum_b(&[1, 2, 3], &[0, 0, 3, 3]), Some(vec![0, 6, 0]));
        assert_eq!(seg_sum_b(&[1, 2, 3], &[0, 4]), None);
        let inv = B::from(x[7]).inverse().map(u);
        assert_eq!(batch_inverse_b(&x[7..8], None, false), inv.map(|v| vec![v]));
    }
}
