//! K6 edge set: field extras. Every case is one scalar call of a device
//! function (`gl_inv`, `gl2_pow`, `i128_round_div`, `embed_i128`, ...); the
//! device test maps a table of them over arrays. The oracles are arkworks
//! `inverse`/`pow` and the pin `round_div_i128`.
#![allow(dead_code)]
use super::*;

/// One scalar call. Field values are canonical limbs (< P) except where the variant says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    NegB(u64),
    NegE([u64; 2]),
    /// `gl_pow(a, e)`.
    PowB(u64, u64),
    /// `gl2_pow(a, e)`.
    PowE([u64; 2], u64),
    /// `gl_inv(a)`; `a = 0` gives 0 and sets the error word.
    InvB(u64),
    /// `gl2_inv(a)`; `a = (0, 0)` gives 0 and sets the error word.
    InvE([u64; 2]),
    /// Centred encode of an `i64`.
    FromI64(i64),
    /// Reduction mod p of an `i128` (NOT `embed_i128`).
    FromI128(i128),
    /// `gl_centred_i128(v)`, `v` canonical.
    Centred(u64),
    /// `i128_round_div(n, d)`: `d > 0` and `d < 2^62`, as the pin callers keep it.
    RoundDiv(i128, i128),
    /// `embed_i128(v)` with the pin truncation (low 64 bits of `v`, or of `-v`).
    Embed(i128),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub op: Op,
}

/// Canonical B values: list (0, 1, 2, p-1, p-2, 2^32-1, 2^32, 2^63, random)
/// plus `B_EDGES`.
pub fn b_values() -> Vec<u64> {
    let mut v = B_EDGES.to_vec();
    for &s in SEEDS {
        v.extend(Sm64(s).vec_b(8));
    }
    v
}

/// GF(p^2) values: c0 = 0, c1 = 0, both 0, both p-1, the pair edges and random.
pub fn e_values() -> Vec<[u64; 2]> {
    let mut v = vec![[0, 0], [P - 1, P - 1], [1, 0], [0, 1], [0, P - 1], [P - 1, 0]];
    for &a in &[0u64, 1, 2, P - 1, (1 << 32) - 1, 1 << 32, 1 << 63] {
        v.push([a, 0]);
        v.push([0, a]);
        v.push([a, a]);
        v.push([a, P - 1]);
    }
    for &s in SEEDS {
        v.extend(Sm64(s).vec_e(8));
    }
    v.sort();
    v.dedup();
    v
}

/// Exponents: 0, 1, 2, p-2, p-1, 2^64-1 and a few mixed ones.
pub const EXPONENTS: [u64; 9] = [0, 1, 2, 3, 63, P - 2, P - 1, 1 << 63, u64::MAX];

pub fn i64_values() -> Vec<i64> {
    vec![0, 1, -1, 2, -2, i64::MAX, i64::MIN, i64::MIN + 1, 1 << 32, -(1 << 32), (P >> 1) as i64, -((P >> 1) as i64)]
}

/// `from_i128` (mod p): 0, +-1, +-p, +-2^64, `i128::MIN + 1`, `i128::MAX`.
pub fn from_i128_values() -> Vec<i128> {
    let p = P as i128;
    let t64 = 1i128 << 64;
    let mut v = vec![
        0, 1, -1, p, -p, p - 1, -(p - 1), p + 1, -(p + 1), 2 * p, -2 * p, t64, -t64, t64 + 1, -(t64 + 1),
        i128::MIN + 1, i128::MAX, 1i128 << 100, -(1i128 << 100), 1i128 << 126, -(1i128 << 126),
    ];
    v.sort();
    v.dedup();
    v
}

/// `centred` takes a canonical v: the ends, and both sides of (p-1)/2.
pub fn centred_values() -> Vec<u64> {
    let h = (P - 1) / 2;
    let mut v = vec![0, 1, 2, h - 1, h, h + 1, h + 2, P - 2, P - 1, 1 << 32, 1 << 62, 1 << 63];
    v.sort();
    v.dedup();
    v
}

/// `(n, d)` pairs for `i128_round_div`: ties at `2r = +-d`, `2r = +-d +- 1`, `n = 0`, `n < 0`,
/// `d = 1`, `d = 2^61`, and `|n|` near 2^126 with `d < 2^62`.
pub fn round_div_pairs() -> Vec<(i128, i128)> {
    let ds: [i128; 14] = [
        1, 2, 3, 4, 5, 7, 10, 255, 256, 1 << 31, (1 << 32) + 1, 1 << 61, (1 << 61) + 1, (1 << 62) - 1,
    ];
    let qs: [i128; 9] = [0, 1, -1, 2, -2, 5, -5, 1 << 40, -(1 << 40)];
    let mut v = Vec::new();
    for &d in ds.iter() {
        let half = d / 2;
        // remainders r: 0, +-1, +-d/2 (tie when d is even), the two odd-d near ties, +-(d-1)
        let mut rs = vec![0i128, 1, -1, half, -half, half + 1, -(half + 1), (d + 1) / 2, -((d + 1) / 2), d - 1, -(d - 1)];
        rs.sort();
        rs.dedup();
        for &q in qs.iter() {
            for &r in rs.iter() {
                if let Some(n) = q.checked_mul(d).and_then(|x| x.checked_add(r)) {
                    v.push((n, d));
                }
            }
        }
        // |n| near 2^126
        let top: i128 = 1i128 << 126;
        for off in [-1i128, 0, 1] {
            v.push((top + off, d));
            v.push((-(top + off), d));
        }
        // the largest n that still has a tie at this d (even d), and one below and above it
        let q_big = top / d;
        for dq in [-1i128, 0, 1] {
            for r in [half, -half, half + 1, -(half + 1)] {
                if let Some(n) = (q_big + dq).checked_mul(d).and_then(|x| x.checked_add(r)) {
                    v.push((n, d));
                    v.push((-n, d));
                }
            }
        }
    }
    v.push((0, 1));
    v.push((i128::MAX / 4, 1));
    v.push((-(i128::MAX / 4), (1 << 62) - 1));
    v.sort();
    v.dedup();
    v
}

/// `embed_i128` with the pin truncation. One list; a2a and a2b re-export it.
/// `i128::MIN` is in the list: the pin's `-v` wraps there (release), so the result is 0.
pub fn embed_cases() -> Vec<i128> {
    let t64: i128 = 1i128 << 64;
    let mut v = vec![
        0, 1, -1, 2, -2, 1i128 << 63, -(1i128 << 63), (1i128 << 63) - 1, t64 - 1, -(t64 - 1), t64, -t64,
        t64 + 1, -(t64 + 1), 2 * t64 + 5, -(2 * t64 + 5), (P as i128), -(P as i128), (P as i128) + 1,
        1i128 << 100, -(1i128 << 100), i128::MIN, i128::MAX,
    ];
    v.sort();
    v.dedup();
    v
}

fn op_cases() -> Vec<(&'static str, Op)> {
    let mut v: Vec<(&'static str, Op)> = Vec::new();
    for a in b_values() {
        v.push(("neg_b", Op::NegB(a)));
        v.push(("inv_b", Op::InvB(a)));
    }
    for a in e_values() {
        v.push(("neg_e", Op::NegE(a)));
        v.push(("inv_e", Op::InvE(a)));
    }
    // powers: the value list against every exponent
    let bases = B_EDGES.iter().copied().chain(Sm64(SEEDS[0]).vec_b(4)).collect::<Vec<_>>();
    for &a in &bases {
        for &e in EXPONENTS.iter() {
            v.push(("pow_b", Op::PowB(a, e)));
        }
    }
    for a in e_values().into_iter().take(40) {
        for &e in EXPONENTS.iter() {
            v.push(("pow_e", Op::PowE(a, e)));
        }
    }
    for x in i64_values() {
        v.push(("from_i64", Op::FromI64(x)));
    }
    for x in from_i128_values() {
        v.push(("from_i128", Op::FromI128(x)));
    }
    for x in centred_values() {
        v.push(("centred", Op::Centred(x)));
    }
    for (n, d) in round_div_pairs() {
        v.push(("round_div", Op::RoundDiv(n, d)));
    }
    for x in embed_cases() {
        v.push(("embed_i128", Op::Embed(x)));
    }
    v
}

pub fn cases() -> Vec<Case> {
    op_cases()
        .into_iter()
        .enumerate()
        .map(|(i, (class, op))| Case { name: format!("k6/{class}/{i}"), class, op })
        .collect()
}

/// K6 is scalar functions: no case needs more than 2^20 elements.
pub fn big_cases() -> Vec<Case> {
    Vec::new()
}

#[cfg(test)]
mod selftest {
    use super::*;
    use ark_ff::{Field, Zero};

    fn pin_embed(v: i128) -> B {
        // the pin body (committed_cast_lean.rs:424-426), with the release wrap at i128::MIN
        if v >= 0 { B::from(v as u64) } else { -B::from(v.wrapping_neg() as u64) }
    }
    fn mod_p(v: i128) -> B {
        let r = v.rem_euclid(P as i128) as u64;
        b_of(r)
    }

    #[test]
    fn non_empty_deterministic_canonical() {
        let c = cases();
        assert!(c.len() > 500);
        assert_eq!(c, cases(), "cases() is not deterministic");
        assert!(names_unique(&c.iter().map(|x| x.name.clone()).collect::<Vec<_>>()));
        for x in &c {
            match x.op {
                Op::NegB(a) | Op::InvB(a) | Op::PowB(a, _) | Op::Centred(a) => assert!(a < P, "{}", x.name),
                Op::NegE(a) | Op::InvE(a) | Op::PowE(a, _) => assert!(a[0] < P && a[1] < P, "{}", x.name),
                Op::RoundDiv(_, d) => assert!(d > 0 && d < (1i128 << 62), "{}", x.name),
                _ => {}
            }
        }
    }

    #[test]
    fn every_class_is_present() {
        let c = cases();
        for k in [
            "neg_b", "neg_e", "inv_b", "inv_e", "pow_b", "pow_e", "from_i64", "from_i128", "centred", "round_div",
            "embed_i128",
        ] {
            assert!(c.iter().any(|x| x.class == k), "class {k} missing");
        }
    }

    #[test]
    fn b_values_hold_the_l4_list() {
        let v = b_values();
        for x in [0u64, 1, 2, P - 1, P - 2, (1 << 32) - 1, 1 << 32, 1 << 63] {
            assert!(v.contains(&x), "{x}");
        }
        assert!(v.len() >= B_EDGES.len() + 8);
    }

    #[test]
    fn e_values_hold_the_zero_and_max_limbs() {
        let v = e_values();
        assert!(v.contains(&[0, 0]) && v.contains(&[P - 1, P - 1]));
        assert!(v.iter().any(|x| x[0] == 0 && x[1] != 0), "c0 = 0 missing");
        assert!(v.iter().any(|x| x[1] == 0 && x[0] != 0), "c1 = 0 missing");
        assert!(v.iter().all(|x| x[0] < P && x[1] < P));
    }

    #[test]
    fn exponents_hold_the_l4_list() {
        for e in [0u64, 1, 2, P - 2, P - 1, u64::MAX] {
            assert!(EXPONENTS.contains(&e));
        }
    }

    #[test]
    fn inverse_cases_include_the_zero_that_errors_and_a_non_zero_that_does_not() {
        let c = cases();
        assert!(c.iter().any(|x| x.op == Op::InvB(0)));
        assert!(c.iter().any(|x| x.op == Op::InvE([0, 0])));
        // every other value inverts (arkworks oracle), so the error word is only the zero case
        for x in &c {
            if let Op::InvB(a) = x.op {
                assert_eq!(b_of(a).inverse().is_none(), a == 0);
            }
            if let Op::InvE(a) = x.op {
                assert_eq!(e_of(a).inverse().is_none(), a == [0, 0]);
            }
        }
    }

    #[test]
    fn centred_values_straddle_the_half() {
        let h = (P - 1) / 2;
        let v = centred_values();
        assert!(v.contains(&h) && v.contains(&(h + 1)) && v.contains(&(h - 1)));
        assert!(v.iter().all(|&x| x < P));
    }

    #[test]
    fn round_div_hits_ties_both_signs_and_the_range_ends() {
        let pin = |n, d| zkml_reduction::stark::requant_ext::round_div_i128(n, d);
        let p = round_div_pairs();
        assert!(p.iter().all(|&(_, d)| d > 0 && d < (1i128 << 62)));
        let tie = |n: i128, d: i128| {
            let r = n - (n / d) * d;
            2 * r == d || 2 * r == -d
        };
        assert!(p.iter().any(|&(n, d)| tie(n, d) && n > 0), "no positive tie");
        assert!(p.iter().any(|&(n, d)| tie(n, d) && n < 0), "no negative tie");
        assert!(p.iter().any(|&(n, d)| tie(n, d) && d == 1 << 61), "no tie at d = 2^61");
        assert!(p.iter().any(|&(n, d)| 2 * (n - (n / d) * d) == d + 1 || 2 * (n - (n / d) * d) == d - 1));
        assert!(p.iter().any(|&(n, _)| n == 0));
        assert!(p.iter().any(|&(_, d)| d == 1));
        assert!(p.iter().any(|&(n, d)| n.unsigned_abs() >= 1u128 << 125 && d < 1 << 62), "no |n| near 2^126");
        // ties go toward zero (the pin rule): 3/2 -> 1, -3/2 -> -1, 5/2 -> 2
        assert_eq!((pin(3, 2), pin(-3, 2), pin(5, 2), pin(-5, 2)), (1, -1, 2, -2));
        // a rule that rounds ties away from zero would change at least one case
        let away = |n: i128, d: i128| {
            let q = n / d;
            let r = n - q * d;
            if 2 * r >= d { q + 1 } else if 2 * r <= -d { q - 1 } else { q }
        };
        assert!(p.iter().any(|&(n, d)| away(n, d) != pin(n, d)));
        // no case overflows the pin body
        for &(n, d) in &p {
            let _ = pin(n, d);
        }
    }

    #[test]
    fn embed_cases_hold_the_truncation_edges() {
        let v = embed_cases();
        for x in [0i128, 1, -1, 1 << 63, -(1 << 63), (1 << 64) - 1, -((1 << 64) - 1), 1 << 64, -(1 << 64),
                  (1 << 64) + 1, -((1 << 64) + 1), 1 << 100, -(1 << 100), i128::MIN, i128::MAX] {
            assert!(v.contains(&x), "{x}");
        }
        assert_eq!(v, embed_cases());
        // embed_i128 truncates; a mod-p reduction (gl_from_i128) must differ on the >= 2^64 cases
        for x in [1i128 << 64, -(1 << 64), (1 << 64) + 1, -((1 << 64) + 1), 1 << 100, -(1 << 100)] {
            assert_ne!(pin_embed(x), mod_p(x), "case {x} cannot tell embed from gl_from_i128");
        }
        // and they agree below 2^64 in magnitude, so the split is exactly the truncation
        for x in [0i128, 1, -1, (1 << 63) - 1, -(1 << 63), (1 << 64) - 2] {
            assert_eq!(pin_embed(x), mod_p(x), "{x}");
        }
        // the negative branch takes the low 64 bits of -v, not of v
        let x = -((1i128 << 64) + 1);
        assert_eq!(pin_embed(x), -B::from(1u64));
        assert!(pin_embed(i128::MIN).is_zero());
    }

    #[test]
    fn from_i128_values_hold_the_l4_list() {
        let v = from_i128_values();
        let p = P as i128;
        for x in [0i128, 1, -1, p, -p, 1 << 64, -(1 << 64), i128::MIN + 1, i128::MAX] {
            assert!(v.contains(&x), "{x}");
        }
        // both signs of a multiple of p reduce to 0
        assert!(mod_p(p).is_zero() && mod_p(-p).is_zero() && mod_p(2 * p).is_zero());
    }
}
