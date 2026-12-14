//! **Goldilocks and GF(p²) without Montgomery.** The prover-side arithmetic
//! kernel the fraction tree runs on.
//!
//! `zkml_reduction::goldilocks` defines the field as arkworks
//! `Fp64<MontBackend<_,1>>` / `Fp2<_>`. That is the right choice for the
//! VERIFIER (generic, audited, one code path) and the wrong one for a hot
//! prover loop: every base multiply is a Montgomery reduction through a generic
//! `1`-limb backend, and `Fp2::mul` goes through arkworks' `CubicExtField`
//! machinery. `examples/field_floor.rs` on branch `fieldstudy-0825` measured the
//! specialised alternative at **2.88×** on a sum-check body.
//!
//! This module is that alternative, promoted out of the example so a real
//! prover can run on it. Values are **canonical `u64` in `[0, p)`** — NOT
//! Montgomery form — so a value cannot be handed to arkworks (or taken from it)
//! without [`from_b`] / [`to_b`]. That is deliberate: the two representations
//! are different types in spirit, and this repo's single largest defect family
//! is a scale (or here, a representation) carried out of band.
//!
//! Bit-exactness against arkworks is gated in [`tests`], on the composite
//! operations the tree actually performs, not just on `mul`.

use zkml_reduction::goldilocks::{Goldilocks as B, Ext as E};

/// p = 2^64 − 2^32 + 1.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// 2^64 − p = 2^32 − 1.
const EPS: u64 = 0xFFFF_FFFF;

/// Plonky2's `reduce128`: a 128-bit product to a `u64` congruent mod p, in
/// `[0, 2^64)`. Since `2^64 − p < p`, one conditional subtraction
/// ([`canon`]) makes it canonical.
#[inline(always)]
pub fn reduce128(x: u128) -> u64 {
    let x_lo = x as u64;
    let x_hi = (x >> 64) as u64;
    let x_hi_hi = x_hi >> 32;
    let x_hi_lo = x_hi & 0xFFFF_FFFF;
    let (t0, borrow) = x_lo.overflowing_sub(x_hi_hi);
    let t0 = if borrow { t0.wrapping_sub(EPS) } else { t0 };
    let t1 = x_hi_lo.wrapping_mul(EPS);
    let (res, carry) = t0.overflowing_add(t1);
    if carry { res.wrapping_add(EPS) } else { res }
}

#[inline(always)]
pub fn canon(x: u64) -> u64 {
    if x >= P { x - P } else { x }
}

#[inline(always)]
pub fn mul(a: u64, b: u64) -> u64 {
    canon(reduce128((a as u128) * (b as u128)))
}

#[inline(always)]
pub fn add(a: u64, b: u64) -> u64 {
    let (s, carry) = a.overflowing_add(b);
    let s = if carry { s.wrapping_add(EPS) } else { s };
    if s >= P { s - P } else { s }
}

#[inline(always)]
pub fn sub(a: u64, b: u64) -> u64 {
    let (d, borrow) = a.overflowing_sub(b);
    let d = if borrow { d.wrapping_sub(EPS) } else { d };
    if d >= P { d.wrapping_add(P) } else { d }
}

/// `GF(p²) = Goldilocks[X]/(X² − 7)` — the repo's challenge field
/// (`Goldilocks2Config::NONRESIDUE = 7`), as a canonical limb pair `c0 + c1·X`.
#[cfg(not(feature = "field_k3"))]
pub type S = [u64; 2];
/// `GF(p^3) = Goldilocks[X]/(X^3 - 7)` in a `field_k3` build: 3 canonical limbs.
#[cfg(feature = "field_k3")]
pub type S = [u64; 3];

pub const ZERO: S = [0; zkml_reduction::goldilocks::EXT_DEGREE];
pub const ONE: S = {
    let mut o = ZERO;
    o[0] = 1;
    o
};

/// A canonical base limb as an `S` (zero in the higher coordinates).
#[inline(always)]
pub fn base_s(x: u64) -> S {
    let mut s = ZERO;
    s[0] = x;
    s
}

#[cfg(not(feature = "field_k3"))]
#[inline(always)]
pub fn s_add(a: S, b: S) -> S {
    [add(a[0], b[0]), add(a[1], b[1])]
}

#[cfg(not(feature = "field_k3"))]
#[inline(always)]
pub fn s_sub(a: S, b: S) -> S {
    [sub(a[0], b[0]), sub(a[1], b[1])]
}

#[cfg(feature = "field_k3")]
#[inline(always)]
pub fn s_add(a: S, b: S) -> S {
    [add(a[0], b[0]), add(a[1], b[1]), add(a[2], b[2])]
}

#[cfg(feature = "field_k3")]
#[inline(always)]
pub fn s_sub(a: S, b: S) -> S {
    [sub(a[0], b[0]), sub(a[1], b[1]), sub(a[2], b[2])]
}

/// `7 x`, canonical (`7 x < 2^67`, one `reduce128`).
#[cfg(feature = "field_k3")]
#[inline(always)]
fn mul7(x: u64) -> u64 {
    canon(reduce128(7u128 * (x as u128)))
}

/// Karatsuba: three base multiplies. The `×7` folds into a single
/// `reduce128` (`7·v1 < 2^67`), which beats both a general multiply and the
/// three-doubling chain the example used.
#[cfg(not(feature = "field_k3"))]
#[inline(always)]
pub fn s_mul(a: S, b: S) -> S {
    let v0 = mul(a[0], b[0]);
    let v1 = mul(a[1], b[1]);
    let m = mul(add(a[0], a[1]), add(b[0], b[1]));
    let seven_v1 = canon(reduce128(7u128 * (v1 as u128)));
    [add(v0, seven_v1), sub(sub(m, v0), v1)]
}

/// Karatsuba over `X^3 = 7`: six base multiplies, canonical pre-adds.
#[cfg(feature = "field_k3")]
#[inline(always)]
pub fn s_mul(a: S, b: S) -> S {
    let (v0, v1, v2) = (mul(a[0], b[0]), mul(a[1], b[1]), mul(a[2], b[2]));
    let m01 = mul(add(a[0], a[1]), add(b[0], b[1]));
    let m02 = mul(add(a[0], a[2]), add(b[0], b[2]));
    let m12 = mul(add(a[1], a[2]), add(b[1], b[2]));
    [
        add(v0, mul7(sub(sub(m12, v1), v2))),
        add(sub(sub(m01, v0), v1), mul7(v2)),
        add(sub(sub(m02, v0), v2), v1),
    ]
}

/// `a * x` for a canonical base limb `x`.
#[inline(always)]
pub fn s_scale(a: S, x: u64) -> S {
    let mut s = a;
    for c in s.iter_mut() {
        *c = mul(*c, x);
    }
    s
}

/// `a·b + c·d` — the shape every fraction-tree layer node is. A name, not an
/// optimisation: the two Karatsubas share nothing worth sharing.
#[inline(always)]
pub fn s_mul_add_mul(a: S, b: S, c: S, d: S) -> S {
    s_add(s_mul(a, b), s_mul(c, d))
}

// ---------------------------------------------------------------------------
// The representation boundary. O(1) per transcript element, never per leaf in
// the inner loop.
// ---------------------------------------------------------------------------

/// arkworks base element (Montgomery) to a canonical limb.
#[inline]
pub fn to_u64(b: B) -> u64 {
    use ark_ff::PrimeField;
    b.into_bigint().0[0]
}

/// Canonical limb to an arkworks base element.
#[inline]
pub fn from_u64(x: u64) -> B {
    B::from(x)
}

#[inline]
pub fn to_s(e: E) -> S {
    zkml_reduction::goldilocks::ext_coords(&e).map(to_u64)
}

#[inline]
pub fn from_s(s: S) -> E {
    zkml_reduction::goldilocks::ext_from_coords(s.map(from_u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{Field, UniformRand};
    use ark_std::test_rng;

    /// The gate: the specialised arithmetic must agree with arkworks on the
    /// EXACT composite the fraction tree evaluates, not merely on `mul` in
    /// isolation. `a·d + c·b`, `b·d`, the linear fold `x + r(y − x)` and the
    /// layer summand `eq·(a0·b1 + a1·b0 + λ·b0·b1)` are the four shapes in
    /// `logup_ftree`; if any one of them disagrees the tree's transcript
    /// diverges and the bit-exactness assert in that module fires — but this
    /// gate says WHICH operation broke.
    #[test]
    fn the_specialised_field_is_bit_exact_with_arkworks() {
        let mut rng = test_rng();
        for _ in 0..20_000 {
            let (a, b, c, d, r) = (
                E::rand(&mut rng),
                E::rand(&mut rng),
                E::rand(&mut rng),
                E::rand(&mut rng),
                E::rand(&mut rng),
            );
            let (sa, sb, sc, sd, sr) = (to_s(a), to_s(b), to_s(c), to_s(d), to_s(r));

            assert_eq!(from_s(s_mul(sa, sb)), a * b, "mul");
            assert_eq!(from_s(s_add(sa, sb)), a + b, "add");
            assert_eq!(from_s(s_sub(sa, sb)), a - b, "sub");
            // The fraction-addition rule.
            assert_eq!(from_s(s_mul_add_mul(sa, sd, sc, sb)), a * d + c * b, "a·d + c·b");
            // The multilinear fold.
            assert_eq!(
                from_s(s_add(sa, s_mul(sr, s_sub(sb, sa)))),
                a + r * (b - a),
                "fold"
            );
            // The layer summand `eq·(a0·b1 + a1·b0 + λ·b0·b1)`, with
            // (eq, a0, b0, a1, b1, λ) = (r, a, b, c, d, r).
            assert_eq!(
                from_s(s_mul(
                    sr,
                    s_add(s_mul_add_mul(sa, sd, sc, sb), s_mul(sr, s_mul(sb, sd)))
                )),
                r * (a * d + c * b + r * (b * d)),
                "layer summand"
            );

            // Canonicality is a precondition of every operation above; an
            // output at or beyond p would silently poison the next multiply.
            for v in [s_mul(sa, sb), s_add(sa, sb), s_sub(sa, sb)] {
                assert!(v.iter().all(|&c| c < P), "output not canonical");
            }
        }
    }

    #[test]
    fn the_boundary_round_trips() {
        let mut rng = test_rng();
        for _ in 0..1000 {
            let e = E::rand(&mut rng);
            assert_eq!(from_s(to_s(e)), e);
        }
        assert_eq!(from_s(ONE), E::ONE);
        assert_eq!(from_s(ZERO), E::from(0u64));
        // p − 1 is representable and p is not produced.
        assert_eq!(to_u64(from_u64(P - 1)), P - 1);
    }
}
