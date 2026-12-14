//! TV M1 (DEV, not of record): the public pieces of the head backward that
//! the verifier computes itself (sprint spec 2.3 (g); ruling D-S3 3.6).
//!
//! * Target binding. `tgt(rho_v, rho_s) = sum_s' K(rho_s, s') O(s', rho_v)`,
//!   `O` the token one-hot. At the full loss mask `K` is `Sh`, the
//!   next-position relation (`s' = s + 1`, no wrap), whose multilinear
//!   extension costs O(log S). Position `S - 1` has no next token, and `Sh`
//!   is 0 there by construction. A public mask that is not full (debug rows)
//!   takes the O(S) kernel `sum_s m(s) eq(rho_s, s) eq(g, s + 1)`.
//! * Masks. The data-side loss mask is token-indexed (bit `t`: token `t` is a
//!   scored target, as `tv::head_ref`). The kernel reads the row mask after
//!   the shift, `row[s] = token[s + 1]`, row `S - 1` always off. The two are
//!   distinct types: a [`RowMask`] is built only from a token mask.
//! * Cross-entropy scale `1 / N`, `N` the number of target positions, from
//!   the statement only. The declared recipe rounds `1 / N` to FP32 (RNE):
//!   `1 / N ~ mant 2^-shift`, `mant` an integer in `[2^23, 2^24)`. The field
//!   multiplier is `mant` and the exponent `-shift` is declared metadata; no
//!   field inverse of `N` (or of `2^shift`) enters, so `p - tgt` times the
//!   scale stays a small signed integer. A wire count or scale that differs
//!   is refused.
//!
//! The loss mask is the auditor's (statement), never the proof's.
use super::{no, Refused, V4Site};
use crate::fasr_next::site::{self, Site};
use crate::goldilocks::{lift, Ext as E, Goldilocks};
use ark_ff::{One, Zero};

pub const NAME_TGT_SHIFT: &str = "target shift: loss mask not of the statement's shape";
pub const NAME_CE_SCALE: &str = "cross-entropy count differs from the statement's";
pub const NAME_MASK_PRIVATE: &str = "private loss mask has no committed slot";
pub const NAME_TGT_ARITY: &str = "target kernel: point arity differs from the mask's";

/// The row mask after the next-token shift: bit `s` keeps row `s`, whose
/// target is token `s + 1`; bit `S - 1` is always off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMask(Vec<bool>);

impl RowMask {
    /// `row[s] = s + 1 < S && token_mask[s + 1]`; `token_mask[0]` is unused.
    pub fn from_tokens(token_mask: &[bool]) -> Self {
        let s = token_mask.len();
        RowMask((0..s).map(|i| i + 1 < s && token_mask[i + 1]).collect())
    }
    pub fn rows(&self) -> &[bool] {
        &self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// The number of kept rows `N`.
    pub fn weight(&self) -> u64 {
        self.0.iter().filter(|b| **b).count() as u64
    }
    /// A row mask taken as is (negative tests only).
    #[cfg(test)]
    pub(crate) fn raw(rows: Vec<bool>) -> Self {
        RowMask(rows)
    }
}

/// The loss mask the statement fixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LossMask {
    /// Every position that has a next token: rows `0 ..= S - 2`.
    Full,
    /// A public mask of `S` rows (debug rows), from the token mask.
    Public(RowMask),
    /// A private mask (D11): refused until it has a committed slot.
    Private,
}

/// The position relation of the target kernel. `Next` is the only one of
/// record; the others exist as the paired mutants of the F-mask forgeries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftRule {
    Next,
    Identity,
    Cyclic,
    By2,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static RULE: std::cell::Cell<ShiftRule> = const { std::cell::Cell::new(ShiftRule::Next) };
    static SCALE_FROM_PROOF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Verifier mutants of the head backward; each lives until the guard drops.
#[cfg(any(test, feature = "test-support"))]
pub struct HeadMutant;

#[cfg(any(test, feature = "test-support"))]
impl HeadMutant {
    /// F-mask: the target kernel evaluates `rule` in place of `Next`.
    pub fn shift(rule: ShiftRule) -> Self {
        RULE.with(|c| c.set(rule));
        HeadMutant
    }
    /// F-scale: the cross-entropy count and scale are taken from the proof.
    pub fn scale_from_proof() -> Self {
        SCALE_FROM_PROOF.with(|c| c.set(true));
        HeadMutant
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for HeadMutant {
    fn drop(&mut self) {
        RULE.with(|c| c.set(ShiftRule::Next));
        SCALE_FROM_PROOF.with(|c| c.set(false));
    }
}

fn rule() -> ShiftRule {
    #[cfg(any(test, feature = "test-support"))]
    return RULE.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    ShiftRule::Next
}

fn scale_from_proof() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SCALE_FROM_PROOF.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

fn bit(b: bool) -> E {
    if b {
        E::one()
    } else {
        E::zero()
    }
}

/// The Boolean point of `z` on `n` variables, bit 0 first.
pub fn bits(z: u64, n: usize) -> Vec<E> {
    (0..n).map(|i| bit((z >> i) & 1 == 1)).collect()
}

/// `eq(x, y) = prod_i (x_i y_i + (1 - x_i)(1 - y_i))`.
pub fn eq_mle(x: &[E], y: &[E]) -> E {
    let one = E::one();
    x.iter().zip(y).fold(one, |a, (&xi, &yi)| a * (xi * yi + (one - xi) * (one - yi)))
}

/// Multilinear extension of `[int(y) = int(x) + 1]` (bit 0 lowest, no wrap)
/// in O(n): sum over the carry length `k` of `prod_{i<k} x_i (1 - y_i)`,
/// `(1 - x_k) y_k` and `prod_{i>k} eq(x_i, y_i)`. `x`, `y` of equal length
/// (callers check: [`tgt_kernel`] refuses a mismatch).
pub fn shift_mle(x: &[E], y: &[E]) -> E {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    let one = E::one();
    let mut suffix = vec![one; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] * (x[i] * y[i] + (one - x[i]) * (one - y[i]));
    }
    let (mut prefix, mut acc) = (one, E::zero());
    for k in 0..n {
        acc += prefix * (one - x[k]) * y[k] * suffix[k + 1];
        prefix *= x[k] * (one - y[k]);
    }
    acc
}

/// The relation `r` at `(x, y)`. `By2` sums over the hypercube: O(2^n n),
/// mutant use only.
pub fn shift_rule_mle(r: ShiftRule, x: &[E], y: &[E]) -> E {
    match r {
        ShiftRule::Next => shift_mle(x, y),
        ShiftRule::Identity => eq_mle(x, y),
        ShiftRule::Cyclic => {
            let one = E::one();
            shift_mle(x, y) + x.iter().zip(y).fold(one, |a, (&xi, &yi)| a * xi * (one - yi))
        }
        ShiftRule::By2 => {
            let n = x.len();
            (0..1u64 << n).fold(E::zero(), |a, z| {
                let zb = bits(z, n);
                a + shift_mle(x, &zb) * shift_mle(&zb, y)
            })
        }
    }
}

/// The target row of source row `s` under `r` (`None`: no target).
fn target_row(r: ShiftRule, s: u64, len: u64) -> Option<u64> {
    let t = match r {
        ShiftRule::Next => s + 1,
        ShiftRule::Identity => s,
        ShiftRule::Cyclic => (s + 1) % len,
        ShiftRule::By2 => s + 2,
    };
    (t < len).then_some(t)
}

/// `sum_s m(s) eq(rho_s, s) eq(g, s + 1)` over the kept rows: O(S), debug
/// rows only. `None` unless `|m| = 2^n` and `|g| = n`.
pub fn masked_kernel(mask: &RowMask, rho_s: &[E], g: &[E]) -> Option<E> {
    let n = rho_s.len();
    if g.len() != n || n >= 32 || mask.len() != 1usize << n {
        return None;
    }
    let (r, len) = (rule(), mask.len() as u64);
    let kept = mask.rows().iter().enumerate().filter(|(_, m)| **m);
    Some(kept.fold(E::zero(), |a, (s, _)| match target_row(r, s as u64, len) {
        Some(t) => a + eq_mle(rho_s, &bits(s as u64, n)) * eq_mle(g, &bits(t, n)),
        None => a,
    }))
}

/// The MLE at `r` of `eq(a, s) em(s)` with `em(s) = 1 - eq(s, S - 1)` (row
/// `S - 1` has no target): `eq(a, r) - eq(a, 1) eq(r, 1)`.
pub fn eq_row_masked(a: &[E], r: &[E]) -> E {
    let ones = |x: &[E]| x.iter().fold(E::one(), |p, &v| p * v);
    eq_mle(a, r) - ones(a) * ones(r)
}

/// The target kernel `K(rho_s, g)` of the statement's mask; `None` on a
/// point arity mismatch or a private mask ([`check_tgt_mask`] refuses it
/// before any unit runs).
pub fn tgt_kernel(mask: &LossMask, rho_s: &[E], g: &[E]) -> Option<E> {
    match mask {
        LossMask::Full => (rho_s.len() == g.len()).then(|| shift_rule_mle(rule(), rho_s, g)),
        LossMask::Public(m) => masked_kernel(m, rho_s, g),
        LossMask::Private => None,
    }
}

/// `NAME_TGT_SHIFT`: `S >= 2` and a power of 2; a public mask is `S` rows
/// with row `S - 1` off and at least 1 kept row; a private mask is refused
/// by name.
pub fn check_tgt_mask(mask: &LossMask, seq: u32) -> Result<(), Refused> {
    let s = seq as usize;
    let shape = s >= 2 && s.is_power_of_two();
    let ok = match mask {
        LossMask::Full => shape,
        LossMask::Private => return no(V4Site::Statement, NAME_MASK_PRIVATE),
        LossMask::Public(m) => shape && m.len() == s && !m.rows()[s - 1] && m.weight() > 0,
    };
    if site::check(Site::TgtShift, ok).is_none() {
        let bits = match mask {
            LossMask::Public(m) => m.len(),
            _ => s,
        };
        return no(V4Site::Statement, format!("{NAME_TGT_SHIFT}: {bits} rows, S = {s}"));
    }
    Ok(())
}

/// FP32 round-to-nearest-even of `1 / n` (`1 <= n < 2^40`): `(bits, mant,
/// shift)` with `fl(1 / n) = mant 2^-shift`, `mant` in `[2^23, 2^24)`.
/// Integer code only.
pub fn fp32_rne_recip(n: u64) -> Option<(u32, u32, u32)> {
    if n == 0 || n >= 1 << 40 {
        return None;
    }
    let b = 64 - n.leading_zeros();
    let (mant, shift) = if n.is_power_of_two() {
        (1u64 << 23, 23 + b - 1)
    } else {
        let (num, d) = (1u128 << (23 + b), u128::from(n));
        let (q, r) = (num / d, num % d);
        let up = 2 * r > d || (2 * r == d && q & 1 == 1);
        let m = q as u64 + u64::from(up);
        if m == 1 << 24 {
            (1 << 23, 23 + b - 1)
        } else {
            (m, 23 + b)
        }
    };
    let bits = ((150 - shift) << 23) | (mant as u32 & 0x7F_FFFF);
    Some((bits, mant as u32, shift))
}

/// The cross-entropy scale of the statement: `N` target positions and the
/// FP32 RNE value of `1 / N` as `mant 2^-shift` (`bits` its FP32 word).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeScale {
    pub n: u64,
    pub bits: u32,
    pub mant: u32,
    pub shift: u32,
}

impl CeScale {
    pub fn of_count(n: u64) -> Option<Self> {
        let (bits, mant, shift) = fp32_rne_recip(n)?;
        Some(CeScale { n, bits, mant, shift })
    }
    /// The field multiplier of `p - tgt`: the integer `mant`, never `1 / N`.
    pub fn multiplier(&self) -> E {
        lift(Goldilocks::from(u64::from(self.mant)))
    }
    /// The declared binary exponent of the scaled gradient: `-shift`.
    pub fn exp2(&self) -> i32 {
        -(self.shift as i32)
    }
}

/// `N = S - 1` at the full mask, the row mask's weight at a public one.
pub fn ce_scale(mask: &LossMask, seq: u32) -> Result<CeScale, Refused> {
    check_tgt_mask(mask, seq)?;
    let n = match mask {
        LossMask::Full => u64::from(seq).saturating_sub(1),
        LossMask::Public(m) => m.weight(),
        LossMask::Private => 0,
    };
    match CeScale::of_count(n) {
        Some(c) => Ok(c),
        None => no(V4Site::Statement, format!("{NAME_CE_SCALE}: no target position")),
    }
}

/// `NAME_CE_SCALE`: a count and an FP32 scale word the proof carries must
/// equal the statement's.
pub fn check_ce_scale(stmt: CeScale, wire: Option<(u64, u32)>) -> Result<CeScale, Refused> {
    let Some((n, bits)) = wire else {
        return Ok(stmt);
    };
    if scale_from_proof() {
        let (mant, shift) = (0x80_0000 | (bits & 0x7F_FFFF), 150u32.saturating_sub(bits >> 23));
        return Ok(CeScale { n, bits, mant, shift });
    }
    if site::check(Site::CeScale, n == stmt.n && bits == stmt.bits).is_none() {
        return no(V4Site::Input, format!("{NAME_CE_SCALE}: wire ({n}, {bits:#010x}), statement ({}, {:#010x})", stmt.n, stmt.bits));
    }
    Ok(stmt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::{fp32_rne_ref, head_ref};
    use ark_ff::{Field, UniformRand};
    use ark_std::rand::SeedableRng;

    fn rng() -> ark_std::rand::rngs::StdRng {
        ark_std::rand::rngs::StdRng::seed_from_u64(0x7651)
    }

    fn full_rows(s: usize) -> RowMask {
        RowMask::from_tokens(&vec![true; s])
    }

    /// TV M1 F-mask (author: Deepak Buddha): `Sh` is the next-position table.
    #[test]
    fn shift_mle_is_the_next_position_table_on_the_cube() {
        let n = 3;
        let mut ones = 0;
        for x in 0..8u64 {
            for y in 0..8u64 {
                let v = shift_mle(&bits(x, n), &bits(y, n));
                let want = bit(y == x + 1);
                assert_eq!(v, want, "x {x} y {y}");
                ones += usize::from(v == E::one());
            }
        }
        assert_eq!(ones, 7, "7 next pairs; position 7 has none");
    }

    #[test]
    fn shift_mle_equals_the_cube_sum_off_the_cube() {
        let mut r = rng();
        let n = 4;
        for _ in 0..3 {
            let x: Vec<E> = (0..n).map(|_| E::rand(&mut r)).collect();
            let y: Vec<E> = (0..n).map(|_| E::rand(&mut r)).collect();
            let mut want = E::zero();
            for a in 0..15u64 {
                want += eq_mle(&x, &bits(a, n)) * eq_mle(&y, &bits(a + 1, n));
            }
            assert_eq!(shift_mle(&x, &y), want);
            assert_eq!(masked_kernel(&full_rows(16), &x, &y), Some(want), "full public mask is the O(log S) kernel");
        }
    }

    /// Author: Deepak Buddha. The CE gradient row weight at S = 256:
    /// `eq_row_masked` is the MLE of `eq(a, s) em(s)` off the cube, so the
    /// chained `ce_grad` sum holds on a row-masked `dlogits` and fails on one
    /// whose row `S - 1` is nonzero.
    #[test]
    fn the_ce_grad_row_weight_refuses_a_nonzero_last_row() {
        let mut r = rng();
        let n = 8;
        let s = 1usize << n;
        let a: Vec<E> = (0..n).map(|_| E::rand(&mut r)).collect();
        let x: Vec<E> = (0..n).map(|_| E::rand(&mut r)).collect();
        let table: Vec<E> = (0..s as u64).map(|i| eq_mle(&a, &bits(i, n)) * bit(i + 1 < s as u64)).collect();
        let folded = (0..s as u64).fold(E::zero(), |acc, i| acc + eq_mle(&x, &bits(i, n)) * table[i as usize]);
        assert_eq!(eq_row_masked(&a, &x), folded, "the MLE of the masked anchor");
        assert_eq!(table[s - 1], E::zero());
        assert_ne!(eq_row_masked(&a, &x), eq_mle(&a, &x), "the mask moves the closing");
        let mant = E::from(0x80_0000u64 + 77);
        let diff: Vec<E> = (0..s).map(|_| E::rand(&mut r)).collect();
        let honest: Vec<E> = (0..s).map(|i| if i + 1 < s { mant * diff[i] } else { E::zero() }).collect();
        let mut forged = honest.clone();
        forged[s - 1] = mant * diff[s - 1];
        let mle = |t: &[E]| (0..s as u64).fold(E::zero(), |acc, i| acc + eq_mle(&a, &bits(i, n)) * t[i as usize]);
        let sum = (0..s).fold(E::zero(), |acc, i| acc + table[i] * mant * diff[i]);
        assert_eq!(mle(&honest), sum, "a row-masked dlogits meets the sum");
        assert_ne!(mle(&forged), sum, "a nonzero row S - 1 is refused");
    }

    #[test]
    fn each_mutant_rule_differs_from_next() {
        let n = 3;
        let (z, s) = (bits(0, n), bits(7, n));
        assert_eq!(shift_rule_mle(ShiftRule::Identity, &z, &z), E::one());
        assert_eq!(shift_mle(&z, &z), E::zero());
        assert_eq!(shift_rule_mle(ShiftRule::Cyclic, &s, &z), E::one());
        assert_eq!(shift_mle(&s, &z), E::zero());
        let two = bits(2, n);
        assert_eq!(shift_rule_mle(ShiftRule::By2, &z, &two), E::one());
        assert_eq!(shift_mle(&z, &two), E::zero());
    }

    #[test]
    fn the_shift_mutant_changes_the_kernel_until_dropped() {
        let n = 3;
        let (s, z) = (bits(7, n), bits(0, n));
        assert_eq!(tgt_kernel(&LossMask::Full, &s, &z), Some(E::zero()));
        {
            let _m = HeadMutant::shift(ShiftRule::Cyclic);
            assert_eq!(tgt_kernel(&LossMask::Full, &s, &z), Some(E::one()));
        }
        assert_eq!(tgt_kernel(&LossMask::Full, &s, &z), Some(E::zero()));
    }

    /// TV M1 F-mask: the mutant also moves the public (O(S)) kernel.
    #[test]
    fn the_shift_mutant_also_moves_the_public_kernel() {
        let n = 3;
        let m = LossMask::Public(full_rows(8));
        let (a, b) = (bits(2, n), bits(3, n));
        assert_eq!(tgt_kernel(&m, &a, &b), Some(E::one()));
        let _g = HeadMutant::shift(ShiftRule::Identity);
        assert_eq!(tgt_kernel(&m, &a, &b), Some(E::zero()), "identity rule: row 2 aims at row 2");
        assert_eq!(tgt_kernel(&m, &a, &a), Some(E::one()));
    }

    #[test]
    fn tgt_kernel_refuses_a_point_arity_mismatch() {
        let (x3, x4) = (bits(1, 3), bits(1, 4));
        assert_eq!(tgt_kernel(&LossMask::Full, &x3, &x4), None);
        assert_eq!(tgt_kernel(&LossMask::Public(full_rows(8)), &x3, &x4), None);
        assert_eq!(tgt_kernel(&LossMask::Public(full_rows(16)), &x3, &x3), None, "mask of 16 rows, point of 3 bits");
        assert_eq!(tgt_kernel(&LossMask::Private, &x3, &x3), None);
        assert!(tgt_kernel(&LossMask::Full, &x3, &x3).is_some(), "control");
    }

    #[test]
    fn tgt_mask_refuses_by_name() {
        assert!(check_tgt_mask(&LossMask::Full, 256).is_ok());
        let ok = full_rows(256);
        assert!(!ok.rows()[255], "row S - 1 is off by construction");
        assert!(check_tgt_mask(&LossMask::Public(ok.clone()), 256).is_ok());
        site::clear_reject();
        let mut bad = ok.rows().to_vec();
        bad[255] = true;
        let e = check_tgt_mask(&LossMask::Public(RowMask::raw(bad)), 256).unwrap_err();
        assert!(e.why.starts_with(NAME_TGT_SHIFT));
        assert_eq!(site::last_reject(), Some(Site::TgtShift));
        assert!(check_tgt_mask(&LossMask::Public(RowMask::raw(ok.rows()[..128].to_vec())), 256).is_err());
        assert!(check_tgt_mask(&LossMask::Public(RowMask::from_tokens(&[false; 256])), 256).is_err(), "N = 0");
        assert_eq!(check_tgt_mask(&LossMask::Private, 256).unwrap_err().why, NAME_MASK_PRIVATE);
        for s in [0u32, 1, 3, 255] {
            assert!(check_tgt_mask(&LossMask::Full, s).is_err(), "S = {s}");
        }
    }

    /// TV M1 F-06: the verifier's row mask is the reference's (no off-by-1).
    #[test]
    fn the_row_mask_is_the_reference_row_mask_with_no_shift_error() {
        let lm = [true, true, false, true, true];
        let rm = RowMask::from_tokens(&lm);
        assert_eq!(rm.rows(), head_ref::row_mask(head_ref::HeadCfg::SPEC, &lm).as_slice());
        assert_eq!(rm.rows(), &[true, false, true, true, false], "row s keeps token s + 1; row S - 1 off");
        assert_ne!(rm.rows(), &lm[..], "control: the token mask is not the row mask");
        let mut r = 0x0F_06u64;
        for s in [2usize, 8, 16, 64] {
            let tm: Vec<bool> = (0..s)
                .map(|_| {
                    r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    r >> 63 == 1
                })
                .collect();
            let rm = RowMask::from_tokens(&tm);
            assert_eq!(rm.rows(), head_ref::row_mask(head_ref::HeadCfg::SPEC, &tm).as_slice(), "S = {s}");
            assert!(!rm.rows()[s - 1]);
        }
    }

    /// TV M1 F-06: the kernel on the cube is the reference `tgt` slot's row map.
    #[test]
    fn the_public_kernel_matches_the_reference_tgt_rows() {
        let (n, v) = (3usize, 5usize);
        let s = 1usize << n;
        let tokens: Vec<u32> = (0..s as u32).map(|i| (3 * i + 1) % v as u32).collect();
        let mut tm = vec![true; s];
        tm[3] = false;
        tm[s - 1] = true;
        let t = head_ref::tgt_matrix(head_ref::HeadCfg::SPEC, &tokens, &tm, v).unwrap();
        let m = LossMask::Public(RowMask::from_tokens(&tm));
        for row in 0..s as u64 {
            for col in 0..v {
                let want = (0..s as u64)
                    .filter(|&g| tokens[g as usize] as usize == col)
                    .fold(E::zero(), |a, g| a + tgt_kernel(&m, &bits(row, n), &bits(g, n)).unwrap());
                assert_eq!(want, bit(t.at(row as usize, col) == 1), "row {row} col {col}");
            }
        }
    }

    /// TV M1 F-06: `1 / N` is the FP32 RNE word of the reference divider.
    #[test]
    fn ce_scale_is_the_fp32_rne_reciprocal_and_never_a_field_inverse() {
        let c = ce_scale(&LossMask::Full, 256).unwrap();
        assert_eq!((c.n, c.bits, c.mant, c.shift), (255, 0x3B80_8081, 8_421_505, 31));
        assert_eq!(c.multiplier(), lift(Goldilocks::from(8_421_505u64)));
        assert_eq!(c.exp2(), -31);
        let field_inv = lift(Goldilocks::from(255u64)).inverse().unwrap();
        assert_eq!(field_inv, lift(Goldilocks::from(18_374_403_896_593_350_657u64)), "p - (p - 1) / 255: the wrap");
        assert_ne!(c.multiplier(), field_inv, "the multiplier is the integer mantissa");
        let one = 0x3F80_0000u32;
        for n in (1u64..=4096).chain([8191, 8192, 65_535, 1 << 20, (1 << 24) - 1]) {
            let want = fp32_rne_ref::div(one, fp32_rne_ref::cast_in(n, 0).unwrap()).unwrap();
            let got = CeScale::of_count(n).unwrap();
            assert_eq!(got.bits, want, "n {n}");
            assert!((1 << 23..1 << 24).contains(&got.mant), "n {n}");
            assert_eq!(got.bits >> 23, 150 - got.shift, "n {n}");
        }
        assert!(CeScale::of_count(0).is_none());
    }

    /// TV M1 F-scale (author: Deepak Buddha): count and scale are the statement's.
    #[test]
    fn ce_scale_comes_from_the_statement_and_the_mutant_takes_the_wire() {
        let c = ce_scale(&LossMask::Full, 256).unwrap();
        assert_eq!(check_ce_scale(c, None).unwrap(), c);
        assert_eq!(check_ce_scale(c, Some((255, c.bits))).unwrap(), c);
        site::clear_reject();
        let e = check_ce_scale(c, Some((256, c.bits))).unwrap_err();
        assert!(e.why.starts_with(NAME_CE_SCALE));
        assert_eq!(site::last_reject(), Some(Site::CeScale));
        let field_word = 0x3B80_8080u32;
        assert!(check_ce_scale(c, Some((255, field_word))).is_err(), "a scale word off by 1 ulp");
        let _m = HeadMutant::scale_from_proof();
        assert_eq!(check_ce_scale(c, Some((256, c.bits))).unwrap().n, 256, "mutant: the wire count passes");
    }
}
