//! Half-open requant in form H, verifier side (spec v1.2.1 1.7).
//!
//! Per head: `q = round_div(z, D)`, ties toward zero. Committed per element:
//! `sigma, m_lo, m_hi, A'_lo, B'_lo`; virtual: `z` (the numerator) and the
//! high limbs `A'_hi, B'_hi`. The legs, in leg order:
//! `m_lo, m_hi, A'_lo, A'_hi, B'_lo, B'_hi`, with
//! `A' = (1 - 2 sigma) z - m D + floor((D-1)/2)` and
//! `B' = floor(D/2) + m D - (1 - 2 sigma) z`. The verifier never checks the
//! choice of `sigma`: at `m = 0` both values give `q = 0`.

use super::field::{B, ChallengeField, table_mle};
use ark_ff::Field;
use zkml_verifier::fasr_next::{REQ_DMB, REQ_QB, ReqParams};

/// Legs per head.
pub const N_LEGS: usize = 6;
/// Committed slots of the requant stack (padded to 8 with zero slots).
pub const N_SLOTS: usize = 5;
/// DS atoms: `sigma, m_lo, m_hi, A'_lo, B'_lo, z`.
pub const N_ATOMS: usize = 6;

/// One requant head with its public denominators (one per row).
#[derive(Clone, Debug)]
pub struct ReqInst {
    pub p: ReqParams,
    /// Row variables `ns`; the column variables are the low ones.
    pub row_vars: u32,
    /// `D[row]`, `2^row_vars` entries.
    pub d: Vec<u64>,
}

/// Why a requant statement is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqRefusal {
    Params,
    Denom,
    /// `out_frac < num_frac` at statement version 4 and later.
    FracOrder,
}

/// Refusal text of the frac-order screen (site `ReqFracOrder`).
pub const NAME_FRAC_ORDER: &str = "requant out_frac below num_frac";

impl ReqInst {
    pub fn n(&self) -> usize {
        self.p.n_vars as usize
    }
    pub fn col_vars(&self) -> usize {
        (self.p.n_vars - self.row_vars) as usize
    }

    /// Leg widths in leg order, low limbs at `split`.
    pub fn leg_widths(&self, split: u32) -> [u32; N_LEGS] {
        let (q, d) = (self.p.qb - split, self.p.dmb - split);
        [split, q, split, d, split, d]
    }

    /// Statement screen before any challenge. `pinned` (production) also
    /// requires the digest values `(qb, dmb) = (31, 32)`.
    pub fn screen(&self, split: u32, pinned: bool) -> Result<(), ReqRefusal> {
        self.screen_at(split, pinned, zkml_verifier::fasr_next::STMT_V3)
    }

    /// [`Self::screen`] at statement version `sv` (v4 refuses order NONE).
    /// From version 4 (and 0xF4, 0xF5) `out_frac < num_frac` is refused: there
    /// `z = num 2^(out_frac - num_frac)` holds a field inverse of a power of 2.
    pub fn screen_at(&self, split: u32, pinned: bool, sv: u8) -> Result<(), ReqRefusal> {
        let p = &self.p;
        if !p.shape_ok_at(sv) || self.row_vars > p.n_vars || !p.form_h_ok(split) {
            return Err(ReqRefusal::Params);
        }
        if pinned && (p.qb, p.dmb) != (REQ_QB, REQ_DMB) {
            return Err(ReqRefusal::Params);
        }
        if self.d.len() != 1usize << self.row_vars {
            return Err(ReqRefusal::Params);
        }
        let max_d = 1u64 << p.dmb;
        if self.d.iter().any(|&d| d == 0 || d > max_d) {
            return Err(ReqRefusal::Denom);
        }
        // Last: a disabled ReqFracOrder site must skip no other screen.
        let v4 = zkml_verifier::fasr_next::base_version(sv) >= zkml_verifier::fasr_next::STMT_V4;
        if v4 && p.out_frac < p.num_frac {
            return Err(ReqRefusal::FracOrder);
        }
        Ok(())
    }

    /// `D` per row as base elements.
    pub fn d_col(&self) -> Vec<B> {
        self.d.iter().map(|&d| B::from(d)).collect()
    }
    /// `floor(D/2)` per row.
    pub fn dh_col(&self) -> Vec<B> {
        self.d.iter().map(|&d| B::from(d / 2)).collect()
    }
    /// `D~` and `Dh~` at `rho`: only the row coordinates matter.
    pub fn d_at<C: ChallengeField>(&self, rho: &[C]) -> Option<(C, C)> {
        let r = rho.get(self.col_vars()..)?;
        Some((table_mle(&self.d_col(), r)?, table_mle(&self.dh_col(), r)?))
    }
}

/// The form-H legs from the atoms and `D, floor(D/2)`, in leg order.
#[allow(clippy::too_many_arguments)]
pub fn req_legs<T: Field>(
    split: u32,
    sigma: T,
    m_lo: T,
    m_hi: T,
    a_lo: T,
    b_lo: T,
    z: T,
    d: T,
    dh: T,
) -> [T; N_LEGS] {
    let two_s = T::from(2u64).pow([split as u64]);
    let inv = two_s.inverse().expect("2^k != 0");
    let s = T::one() - sigma - sigma;
    let m = m_lo + two_s * m_hi;
    let dl = d - T::one() - dh;
    let a = s * z - m * d + dl;
    let b = dh + m * d - s * z;
    [m_lo, m_hi, a_lo, (a - a_lo) * inv, b_lo, (b - b_lo) * inv]
}

/// `2^e` in the field for a signed `e`.
pub fn pow2<C: ChallengeField>(e: i64) -> C {
    let t = C::from(2u64).pow([e.unsigned_abs()]);
    if e >= 0 {
        t
    } else if let Some(b) = super::field::inv_pow2_base(e.unsigned_abs()) {
        // `2^-k` from the table of base inverses (the field element `t.inverse()` is)
        C::from_base(b)
    } else {
        t.inverse().expect("2^k != 0")
    }
}

/// Refusal text of the attention value cap (the prover's mirror of R2').
pub const NAME_V_CAP: &str = "attention value code above its cap";

/// Largest `out_frac` the exact `u128` cap math takes.
pub const AV_A_MAX: u32 = 63;

/// The `av` alias-edge condition of R2' for one denominator. `mag` is the
/// magnitude of a V code in units of `2^-9`; `a` is `out_frac`. True iff
/// `d * mag * 2^(a-9) + Q d + floor(d/2) < p` with `Q = 2^qb - 1`, which is
/// the no-alias condition of Lemma NA on every cell `|z| <= value * 2^a * d`.
/// All math is in `u128`; `a > 63`, `qb > 64`, `d = 0` and any overflow give
/// `false`.
pub fn av_alias_ok(d: u64, mag: u64, a: u32, qb: u32) -> bool {
    if a > AV_A_MAX || qb > 64 || d == 0 {
        return false;
    }
    let (d, p) = (d as u128, super::field::P as u128);
    let q = (1u128 << qb) - 1;
    let lhs = d.checked_mul(mag as u128).and_then(|x| x.checked_mul(1u128 << a));
    let rhs = q.checked_mul(d).and_then(|x| x.checked_add(d / 2)).and_then(|x| x.checked_mul(512));
    match (lhs, rhs) {
        (Some(l), Some(r)) => l.checked_add(r).is_some_and(|t| t < p * 512),
        _ => false,
    }
}

/// The R2' cap for a KV group: the largest OCP E4M3 magnitude code `k` in
/// `1..=126` with [`av_alias_ok`] true at `d_max`, the largest denominator of
/// the group. `None` if no code passes (the statement is refused by name).
pub fn v_cap_code(d_max: u64, a: u32, qb: u32) -> Option<u32> {
    (1..=126u32)
        .rev()
        .find(|&k| av_alias_ok(d_max, super::cast_table::mag(k) as u64, a, qb))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::{embed_i128, lift_centred};
    use zkml_verifier::fasr_next::{REQ_FORM_H, REQ_ORDER_AVN};

    fn inst(qb: u32, dmb: u32, d: Vec<u64>) -> ReqInst {
        ReqInst {
            p: ReqParams {
                head: 0,
                out_frac: 20,
                num_frac: 20,
                dmb,
                qb,
                n_vars: 4,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars: 1,
            d,
        }
    }

    /// Form H on integers, brute force over `z` and both `sigma`: a leg
    /// tuple in range exists only for the true quotient (any `sigma` at 0).
    #[test]
    fn form_h_accepts_only_the_rounded_quotient() {
        let (qb, dmb) = (4u32, 5u32);
        for d in 1i128..=(1 << dmb) {
            let dh = d / 2;
            let dl = d - 1 - dh;
            for z in -(d << qb)..=(d << qb) {
                let az = z.abs();
                let true_m = (az + dl) / d;
                for sg in 0..2i128 {
                    for m in 0..(1i128 << qb) {
                        let s = 1 - 2 * sg;
                        let a = s * z - m * d + dl;
                        let b = dh + m * d - s * z;
                        let ok = (0..1 << dmb).contains(&a) && (0..1 << dmb).contains(&b);
                        if ok {
                            assert_eq!(m, true_m, "z={z} D={d} sigma={sg}");
                            if m != 0 {
                                assert_eq!(sg, (z < 0) as i128, "z={z} D={d}");
                            }
                        }
                    }
                }
            }
            // The sign rule at z = -D/2 (D even): only sigma = 1.
            if d % 2 == 0 {
                let z = -d / 2;
                let leg = |sg: i128| (1 - 2 * sg) * z + dl;
                assert_eq!(leg(0), -1, "sigma = 0 gives A' = -1");
                assert_eq!(leg(1), d - 1);
            }
        }
    }

    #[test]
    fn the_field_legs_match_the_integer_legs_and_split_at_the_low_width() {
        let split = 4u32;
        let ri = inst(6, 7, vec![6, 7]);
        assert_eq!(ri.leg_widths(split), [4, 2, 4, 3, 4, 3]);
        let e = embed_i128;
        let (z, d) = (-27i128, 6i128);
        let m = (z.abs() + (d - 1 - d / 2)) / d;
        let a = z.abs() - m * d + (d - 1 - d / 2);
        let b = d / 2 + m * d - z.abs();
        let g = req_legs::<B>(
            split,
            e(1),
            e(m & 15),
            e(m >> 4),
            e(a & 15),
            e(b & 15),
            e(z),
            e(d),
            e(d / 2),
        );
        let want = [m & 15, m >> 4, a & 15, a >> 4, b & 15, b >> 4];
        for (gi, wi) in g.iter().zip(want) {
            assert_eq!(lift_centred(*gi), wi);
        }
    }

    #[test]
    fn the_screen_refuses_bad_denominators_and_widths() {
        let ok = inst(6, 7, vec![1, 128]);
        assert_eq!(ok.screen(4, false), Ok(()));
        assert_eq!(ok.screen(4, true), Err(ReqRefusal::Params), "pinned");
        // v4 refuses order NONE by Params; v3 unchanged; AVN accepted at v4.
        use zkml_verifier::fasr_next::{REQ_ORDER_AVN, REQ_ORDER_NONE, STMT_V3, STMT_V4};
        let mut o = ok.clone();
        o.p.order = REQ_ORDER_NONE;
        assert_eq!(o.screen_at(4, false, STMT_V4), Err(ReqRefusal::Params));
        assert_eq!(o.screen_at(4, false, STMT_V3), Ok(()));
        o.p.order = REQ_ORDER_AVN;
        assert_eq!(o.screen_at(4, false, STMT_V4), Ok(()));
        assert_eq!(
            inst(6, 7, vec![0, 5]).screen(4, false),
            Err(ReqRefusal::Denom)
        );
        assert_eq!(
            inst(6, 7, vec![129, 5]).screen(4, false),
            Err(ReqRefusal::Denom)
        );
        assert_eq!(
            inst(4, 7, vec![1, 1]).screen(4, false),
            Err(ReqRefusal::Params)
        );
        assert_eq!(
            inst(6, 4, vec![1, 1]).screen(4, false),
            Err(ReqRefusal::Params)
        );
        assert_eq!(
            inst(6, 7, vec![1]).screen(4, false),
            Err(ReqRefusal::Params)
        );
    }

    #[test]
    fn the_frac_order_screen_refuses_out_frac_below_num_frac_from_version_4() {
        use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B, STMT_V2, STMT_V3, STMT_V4};
        let at = |out_frac: u32, num_frac: u32| {
            let mut r = inst(6, 7, vec![1, 128]);
            r.p.out_frac = out_frac;
            r.p.num_frac = num_frac;
            r
        };
        for sv in [STMT_V4, 5, 6, STMT_DEV, STMT_DEV_C1B] {
            for (o, n) in [(20, 21), (20, 22), (0, 1), (20, 116), (0, u32::MAX)] {
                let r = at(o, n).screen_at(4, false, sv);
                assert_eq!(r, Err(ReqRefusal::FracOrder), "out {o} num {n} at {sv:#x}");
            }
            for (o, n) in [(20, 20), (0, 0), (22, 20), (u32::MAX, 0)] {
                assert_eq!(at(o, n).screen_at(4, false, sv), Ok(()), "out {o} num {n} at {sv:#x}");
            }
            // The tier B av row (avn 28 over v_s 22) is not in this direction.
            assert_eq!(at(28, 22).screen_at(4, false, sv), Ok(()), "tier B fracs pass this screen");
        }
        for sv in [STMT_V2, STMT_V3] {
            assert_eq!(at(20, 22).screen_at(4, false, sv), Ok(()), "version {sv} fixtures keep (20, 22)");
        }
        assert_eq!(at(20, 22).screen(4, false), Ok(()), "screen() is version 3");
        let mut both = at(20, 22);
        both.d[0] = 0;
        assert_eq!(both.screen_at(4, false, STMT_V4), Err(ReqRefusal::Denom), "Denom first");
        both.p.qb = 4;
        assert_eq!(both.screen_at(4, false, STMT_V4), Err(ReqRefusal::Params), "Params first");
        assert_eq!(NAME_FRAC_ORDER, "requant out_frac below num_frac");
    }

    // R2' KATs. The table comes from an independent exact Python (Fractions,
    // the E4M3 format and the lemma written out), not from this module.
    const KAT_CAPS: &[(u32, u64, Option<u32>)] = &[
        (10, 1048576, Some(126)),
        (10, 134217728, Some(126)),
        (10, 201326592, Some(126)),
        (10, 536870912, Some(126)),
        (10, 4294967296, Some(126)),
        (11, 1048576, Some(126)),
        (11, 134217728, Some(126)),
        (11, 201326592, Some(126)),
        (11, 536870912, Some(126)),
        (11, 4294967296, Some(126)),
        (12, 1048576, Some(126)),
        (12, 134217728, Some(126)),
        (12, 201326592, Some(126)),
        (12, 536870912, Some(126)),
        (12, 4294967296, Some(126)),
        (13, 1048576, Some(126)),
        (13, 134217728, Some(126)),
        (13, 201326592, Some(126)),
        (13, 536870912, Some(126)),
        (13, 4294967296, Some(126)),
        (14, 1048576, Some(126)),
        (14, 134217728, Some(126)),
        (14, 201326592, Some(126)),
        (14, 536870912, Some(126)),
        (14, 4294967296, Some(126)),
        (15, 1048576, Some(126)),
        (15, 134217728, Some(126)),
        (15, 201326592, Some(126)),
        (15, 536870912, Some(126)),
        (15, 4294967296, Some(126)),
        (16, 1048576, Some(126)),
        (16, 134217728, Some(126)),
        (16, 201326592, Some(126)),
        (16, 536870912, Some(126)),
        (16, 4294967296, Some(126)),
        (17, 1048576, Some(126)),
        (17, 134217728, Some(126)),
        (17, 201326592, Some(126)),
        (17, 536870912, Some(126)),
        (17, 4294967296, Some(126)),
        (18, 1048576, Some(126)),
        (18, 134217728, Some(126)),
        (18, 201326592, Some(126)),
        (18, 536870912, Some(126)),
        (18, 4294967296, Some(126)),
        (19, 1048576, Some(126)),
        (19, 134217728, Some(126)),
        (19, 201326592, Some(126)),
        (19, 536870912, Some(126)),
        (19, 4294967296, Some(126)),
        (20, 1048576, Some(126)),
        (20, 134217728, Some(126)),
        (20, 201326592, Some(126)),
        (20, 536870912, Some(126)),
        (20, 4294967296, Some(126)),
        (21, 1048576, Some(126)),
        (21, 134217728, Some(126)),
        (21, 201326592, Some(126)),
        (21, 536870912, Some(126)),
        (21, 4294967296, Some(126)),
        (22, 1048576, Some(126)),
        (22, 134217728, Some(126)),
        (22, 201326592, Some(126)),
        (22, 536870912, Some(126)),
        (22, 4294967296, Some(126)),
        (23, 1048576, Some(126)),
        (23, 134217728, Some(126)),
        (23, 201326592, Some(126)),
        (23, 536870912, Some(126)),
        (23, 4294967296, Some(119)),
        (24, 1048576, Some(126)),
        (24, 134217728, Some(126)),
        (24, 201326592, Some(126)),
        (24, 536870912, Some(126)),
        (24, 4294967296, Some(111)),
        (25, 1048576, Some(126)),
        (25, 134217728, Some(126)),
        (25, 201326592, Some(126)),
        (25, 536870912, Some(126)),
        (25, 4294967296, Some(103)),
        (26, 1048576, Some(126)),
        (26, 134217728, Some(126)),
        (26, 201326592, Some(126)),
        (26, 536870912, Some(126)),
        (26, 4294967296, Some(95)),
        (27, 1048576, Some(126)),
        (27, 134217728, Some(126)),
        (27, 201326592, Some(126)),
        (27, 536870912, Some(118)),
        (27, 4294967296, Some(87)),
        (28, 1048576, Some(126)),
        (28, 134217728, Some(126)),
        (28, 201326592, Some(122)),
        (28, 536870912, Some(110)),
        (28, 4294967296, Some(79)),
        (29, 1048576, Some(126)),
        (29, 134217728, Some(119)),
        (29, 201326592, Some(114)),
        (29, 536870912, Some(102)),
        (29, 4294967296, Some(71)),
        (30, 1048576, Some(126)),
        (30, 134217728, Some(111)),
        (30, 201326592, Some(106)),
        (30, 536870912, Some(94)),
        (30, 4294967296, Some(63)),
        (31, 1048576, Some(126)),
        (31, 134217728, Some(103)),
        (31, 201326592, Some(98)),
        (31, 536870912, Some(86)),
        (31, 4294967296, Some(55)),
        (32, 1048576, Some(126)),
        (32, 134217728, Some(95)),
        (32, 201326592, Some(90)),
        (32, 536870912, Some(78)),
        (32, 4294967296, Some(47)),
        (33, 1048576, Some(126)),
        (33, 134217728, Some(87)),
        (33, 201326592, Some(82)),
        (33, 536870912, Some(70)),
        (33, 4294967296, Some(39)),
        (34, 1048576, Some(126)),
        (34, 134217728, Some(79)),
        (34, 201326592, Some(74)),
        (34, 536870912, Some(62)),
        (34, 4294967296, Some(31)),
        (35, 1048576, Some(126)),
        (35, 134217728, Some(71)),
        (35, 201326592, Some(66)),
        (35, 536870912, Some(54)),
        (35, 4294967296, Some(23)),
        (36, 1048576, Some(119)),
        (36, 134217728, Some(63)),
        (36, 201326592, Some(58)),
        (36, 536870912, Some(46)),
        (36, 4294967296, Some(15)),
        (37, 1048576, Some(111)),
        (37, 134217728, Some(55)),
        (37, 201326592, Some(50)),
        (37, 536870912, Some(38)),
        (37, 4294967296, Some(7)),
    ];

    #[test]
    fn v_cap_code_matches_the_independent_table() {
        let mut checked = 0;
        for &(a, d, want) in KAT_CAPS {
            assert_eq!(v_cap_code(d, a, REQ_QB), want, "a {a} d {d}");
            if let Some(k) = want {
                let m = |k: u32| crate::fasr_next::cast_table::mag(k) as u64;
                assert!(av_alias_ok(d, m(k), a, REQ_QB), "at cap a {a} d {d}");
                if k < 126 {
                    assert!(!av_alias_ok(d, m(k + 1), a, REQ_QB), "above cap a {a} d {d}");
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 140);
        // Design fixtures, in value units (mag / 512).
        let val = |d, a| v_cap_code(d, a, REQ_QB).map(|k| crate::fasr_next::cast_table::mag(k) / 512);
        assert_eq!(val(1u64 << 29, 28), Some(112));
        assert_eq!(val(1u64 << 29, 27), Some(224));
        assert_eq!(val(1u64 << 24, 36), Some(15));
    }

    #[test]
    fn av_alias_ok_refuses_wide_or_overflowing_input() {
        assert!(!av_alias_ok(1 << 20, 1, 64, REQ_QB));
        assert!(!av_alias_ok(1 << 20, 1, 100, REQ_QB));
        assert!(!av_alias_ok(0, 1, 20, REQ_QB));
        assert!(!av_alias_ok(1 << 20, 1, 20, 65));
        assert!(!av_alias_ok(u64::MAX, u64::MAX, 63, REQ_QB));
        assert!(!av_alias_ok(u64::MAX, 1, 63, 64));
        assert_eq!(v_cap_code(u64::MAX, 63, REQ_QB), None);
        assert_eq!(v_cap_code(1 << 32, 64, REQ_QB), None);
        // A small input passes at the top code.
        assert_eq!(v_cap_code(1, 10, REQ_QB), Some(126));
    }
}
