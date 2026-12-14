#![cfg(test)]
use super::*;
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::test_rng;

// -----------------------------------------------------------------------
// RED TEAM (redteam-bab6aba), CHANGE A — the `d_int < 2^62` bound.
// -----------------------------------------------------------------------

/// RED TEAM A-5 — the rider-2 tie ("`d_field` is the integer row sum
/// embedded, and `denominators_ok`'s `< 2^62` clause is what makes that the
/// FIELD row sum too") rests on a bound that must be discharged in the
/// INTEGER domain, not in `u64`.
///
/// Both new call sites build `d_field` as `B::from(d as u64)` from a `u128`
/// `d_int`, so a `d_int >= 2^64` would TRUNCATE silently and the surviving
/// `f == B::from(d as u64)` clause of `denominators_ok` would be satisfied by
/// the truncated value. Executed: the `d < (1u128 << MAX_MAG_BITS)` clause is
/// what refuses it, and it is evaluated on the `u128`.
///
/// Also recorded: at the two rider-2 call sites the `f == B::from(d as u64)`
/// clause is now VACUOUS — `d_field` is constructed by that exact expression
/// one line above the call — so `d > 0` and the 62-bit cap are the only live
/// clauses there.
#[test]
fn redteam_the_denominator_bound_is_discharged_in_u128_not_u64() {
    assert_eq!(MAX_MAG_BITS, 62);
    // The honest shape.
    assert!(denominators_ok(&[7u128], &[B::from(7u64)], D_MAX_LOOSE));

    // A `d_int` whose low 64 bits are the honest denominator. `d as u64` == 7,
    // so the field-form clause PASSES; only the u128 magnitude cap refuses.
    let wrapped = (1u128 << 64) + 7;
    assert_eq!(wrapped as u64, 7u64, "the truncation the bound has to survive");
    assert!(
        !denominators_ok(&[wrapped], &[B::from(7u64)], D_MAX_LOOSE),
        "BREAK: a 2^64-aliased denominator was accepted — the bound is being checked \
         after the u64 narrowing"
    );

    // Exactly at and just under the cap.
    assert!(!denominators_ok(&[1u128 << MAX_MAG_BITS], &[B::from((1u128 << MAX_MAG_BITS) as u64)], D_MAX_LOOSE));
    assert!(denominators_ok(&[(1u128 << MAX_MAG_BITS) - 1], &[B::from(((1u128 << MAX_MAG_BITS) - 1) as u64)], D_MAX_LOOSE));
    // Zero is refused (an all-underflow softmax row cannot normalise).
    assert!(!denominators_ok(&[0u128], &[B::from(0u64)], D_MAX_LOOSE));
    // And 2^62 is genuinely below the modulus, which is what makes
    // "integer row sum == field row sum" hold at all.
    assert!((1u128 << MAX_MAG_BITS) < 0xFFFF_FFFF_0000_0001u128, "2^62 < p");
}

/// **The ceiling is an argument, and it cannot be opted out of.**
///
/// [`D_MAX_LOOSE`] is the widest value `denominators_ok` accepts; anything at
/// or above `2^MAX_MAG_BITS` — including the `u128::MAX` a caller might reach
/// for to mean "unbounded" — makes the whole predicate false rather than
/// disabling the clause. Without this a plumbing mistake reads as a passing
/// verifier.
#[test]
fn a_max_d_at_or_above_the_field_cap_refuses_everything() {
    let (d, f) = (&[7u128][..], &[B::from(7u64)][..]);
    assert!(denominators_ok(d, f, D_MAX_LOOSE), "the loose ceiling still accepts an honest D");
    for bad in [1u128 << MAX_MAG_BITS, 1u128 << 63, u128::MAX, 0] {
        assert!(
            !denominators_ok(d, f, bad),
            "BREAK: max_d = {bad} was honoured — a caller can opt out of the bound"
        );
    }
}

/// **`D = 2^61` — the executed CE-head normalizer forgery — is refused by the
/// SHAPE-DERIVED ceiling, with no tie to Σexp.**
///
/// `stark::train::ext::verify_ce_grad_ext` documents the attack: proving with
/// `D = 2^61` in place of the true `Σexp` is accepted by the requant (which
/// reconstructs exactly for ANY `D > 0`), the emitted logits claim is still
/// the TRUE logits' MLE, and the proven `grad_logits` comes out as exactly
/// `−onehot` — every softmax probability forced to zero, on the whole-model
/// SGD path. It was closed by TYING `D` to the exp row sums the wide-exp
/// argument bound: one equality loop, which the residency port had already
/// dropped once on the attention twin.
///
/// The ceiling is the second, independent net. `D = Σ_c exp_c` over `cols`
/// columns with `exp_c ≤ 2^out_frac_bits` is a property of the SHAPE, so the
/// verifier bounds `D` before it looks at a single exp value. This pins that
/// the derived ceiling is (a) far below `2^61` at every deployed shape and
/// (b) still above every honest denominator.
#[test]
fn the_derived_ceiling_refuses_the_d_equals_2_pow_61_normalizer_forgery() {
    use crate::stark::wide_exp_ext::denominator_ceiling;
    use crate::wide_exp::WideExpConfig;

    // The deployed attention config (`WIDE_EXP_SPEC_CONFIGS`' fourth entry).
    let cfg = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 };
    let forged = 1u128 << 61;

    // seq 32 (the testbed) through seq 4096 (the reference shape), and a
    // 2^17 vocabulary (the CE head, where D is a PUBLIC PARAMETER).
    for cols_log2 in [5u32, 9, 12, 17] {
        let cols = 1usize << cols_log2;
        let ceiling = denominator_ceiling(cols, &cfg).expect("a deployed shape has a ceiling");
        assert_eq!(ceiling, (cols as u128) << cfg.out_frac_bits);
        assert!(
            ceiling < forged,
            "the ceiling at cols=2^{cols_log2} is {ceiling}, which does NOT refuse 2^61"
        );
        assert!(
            !denominators_ok(&[forged], &[B::from(forged as u64)], ceiling),
            "BREAK: D = 2^61 accepted at cols = 2^{cols_log2}"
        );
        // …and the widest honest denominator — every column at exp = 1.0 —
        // is still accepted. The bound is inclusive for exactly this reason.
        assert!(
            denominators_ok(&[ceiling], &[B::from(ceiling as u64)], ceiling),
            "the all-ones row is honest and must verify"
        );
    }

    // At the reference shape the ceiling is 2^32 — thirty bits tighter than
    // the cap it replaces.
    assert_eq!(denominator_ceiling(1 << 12, &cfg), Some(1u128 << 32));
    assert_eq!(D_MAX_LOOSE, (1u128 << 62) - 1);
}

/// The ceiling refuses a shape too wide to bound, rather than falling back to
/// the loose cap — a `None` the caller must propagate, never `unwrap_or`.
#[test]
fn the_derived_ceiling_refuses_an_unboundable_shape() {
    use crate::stark::wide_exp_ext::denominator_ceiling;
    use crate::wide_exp::WideExpConfig;

    let cfg = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 };
    assert_eq!(denominator_ceiling(0, &cfg), None, "an empty row has no denominator");
    // 2^42 columns × 2^20 = 2^62, which IS the cap, not below it.
    assert_eq!(denominator_ceiling(1usize << 42, &cfg), None);
    assert!(denominator_ceiling(1usize << 41, &cfg).is_some());
    // An `out_frac_bits` at the field width cannot bound anything either.
    let wide = WideExpConfig { out_frac_bits: 62, ..cfg };
    assert_eq!(denominator_ceiling(2, &wide), None);
}

/// The `2^s_wo`-folded ceiling the faithful and decode paths need.
///
/// Those two fold `Wo`'s fp8 unscale into the denominator, so the value the
/// requant sees is `Σexp · 2^s_wo`. Three things are pinned here: the scale
/// multiplies the bound, a non-positive scale leaves it alone (scaling down
/// only shrinks `D`, so the unscaled ceiling still bounds it), and a scale
/// large enough to push the product past `2^62` is a REFUSAL rather than a
/// silent fallback to the loose cap.
///
/// The headroom is the reassuring number: at the real faithful shape the
/// unscaled ceiling is `2^32`, so `s_wo` has THIRTY bits of room before the
/// bound stops existing. An fp8 weight scale exponent anywhere near that
/// would mean weights of magnitude 2^30.
#[test]
fn the_scaled_ceiling_carries_the_wo_unscale_and_refuses_when_it_cannot() {
    use crate::stark::wide_exp_ext::{denominator_ceiling, denominator_ceiling_scaled};
    use crate::wide_exp::WideExpConfig;

    let cfg = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 };
    let cols = 1usize << 12;
    let base = denominator_ceiling(cols, &cfg).expect("the unscaled ceiling exists");
    assert_eq!(base, 1u128 << 32, "thirty bits of headroom to the 2^62 cap");

    for s in [1i32, 7, 29] {
        assert_eq!(
            denominator_ceiling_scaled(cols, &cfg, s),
            Some(base << s),
            "the fold must multiply the bound"
        );
    }
    // Scaling DOWN only shrinks D, so the unscaled ceiling still bounds it.
    for s in [0i32, -1, -64] {
        assert_eq!(denominator_ceiling_scaled(cols, &cfg, s), Some(base));
    }
    // 2^32 << 30 = 2^62, which IS the cap: refuse, do not fall back.
    assert_eq!(denominator_ceiling_scaled(cols, &cfg, 30), None);
    assert!(denominator_ceiling_scaled(cols, &cfg, 29).is_some());
    // …and an absurd scale is a refusal, not a shift overflow.
    assert_eq!(denominator_ceiling_scaled(cols, &cfg, 1_000_000), None);
}

// ── red-team helpers ───────────────────────────────────────────────────
// The forgeries below are the executed attacks from the soundness sweep.
// They exploit the fact that `q`/`rem` are revealed AFTER the evaluation
// point exists, so the prover can solve for them.

/// `eqᵢ(z)`: the multilinear Lagrange weight of index `i` at `z`, i.e. the
/// coefficient of `v[i]` in `eval_base_at_ext(v, z)`. Computed by evaluating
/// the indicator vector, so it is convention-agnostic.
fn eq_weight(i: usize, n: usize, z: &[E]) -> E {
    let mut e = vec![B::from(0u64); n];
    e[i] = B::from(1u64);
    eval_base_at_ext(&e, z)
}

/// Gaussian elimination over the base field: solve `M·x = t` (`k×k`).
fn solve(m: &mut [Vec<B>], t: &mut [B], k: usize) -> Vec<B> {
    for col in 0..k {
        let piv = (col..k).find(|&r| !m[r][col].is_zero()).expect("nonsingular system");
        m.swap(col, piv);
        t.swap(col, piv);
        let inv = m[col][col].inverse().unwrap();
        for c in col..k {
            m[col][c] *= inv;
        }
        t[col] *= inv;
        for r in 0..k {
            if r != col && !m[r][col].is_zero() {
                let f = m[r][col];
                for c in col..k {
                    let d = m[col][c] * f;
                    m[r][c] -= d;
                }
                let d = t[col] * f;
                t[r] -= d;
            }
        }
    }
    t.to_vec()
}

/// Honest 2-row × 4-col requant fixture at `out_frac = 0` (two DIFFERENT row
/// denominators — the `q` forgery needs the D-weighting to differ from the
/// plain q-weighting). Returns (numerator, d_int, d_field, point, attn_claim).
#[allow(clippy::type_complexity)]
fn matrix_fixture() -> (Vec<i128>, Vec<u128>, Vec<B>, Vec<E>, EvalClaim<E>) {
    let mut rng = test_rng();
    let (rows, cols) = (2usize, 4usize);
    let d_int: Vec<u128> = vec![900, 1300];
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    let numerator_int: Vec<i128> =
        (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng)) as i128 - 32768) * 40).collect();
    let attn_field: Vec<B> = (0..rows * cols)
        .map(|i| {
            let q = round_div_i128(numerator_int[i], d_int[i / cols] as i128);
            if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) }
        })
        .collect();
    let point: Vec<E> = (0..3).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let attn_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_field, &point) };
    (numerator_int, d_int, d_field, point, attn_claim)
}

/// GAP 1 (executed attack). The revealed quotient `q` was tied by exactly ONE
/// GF(p²) equation (`q(ρ)·2^-f = attn(ρ)`) and had no range or integrality
/// check. Since `q` is revealed AFTER `ρ` exists, a prover can solve a small
/// linear system for a `q` that keeps that binding intact while shifting the
/// emitted NUMERATOR claim — the claim the whole chain below is reduced to —
/// by an arbitrary target of its choosing.
#[test]
fn softmax_requant_rejects_unconstrained_q_forgery() {
    let (numerator_int, d_int, d_field, point, attn_claim) = matrix_fixture();
    let (rows, cols) = (2usize, 4usize);
    let n = rows * cols;
    let mut pt = Transcript::new(b"sr-forge");
    let (honest_claim, mut proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, 0, 0, 1, 2, &attn_claim, &mut pt,
    );

    // 2K free coordinates (K = EXT_DEGREE: 3 under field_k3), K per row (so the
    // D-weighting is not a scalar multiple of the q-weighting). Unknowns
    // a_j ∈ GF(p); constraints:
    //   Σ a_j·eq_j      = 0    (the output binding q(point) is UNCHANGED)
    //   Σ a_j·eq_j·D_j  = Δ    (the numerator claim moves by Δ, chosen)
    // Each extension equation is K base equations ⇒ a 2K×2K base system. At
    // k = 3 a 4×4 system without the c2 rows leaves c2 unconstrained, so the
    // forgery would fail for want of c2 and the test would show nothing.
    const K: usize = crate::goldilocks::EXT_DEGREE;
    let idx: Vec<usize> = (0..K).chain(cols..cols + K).collect();
    let nu = idx.len();
    assert_eq!(nu, 2 * K, "one unknown per coordinate per row");
    let mut drng = test_rng();
    let delta = crate::test_ext::ext_draw(|| B::rand(&mut drng));
    let eqs: Vec<E> = idx.iter().map(|&i| eq_weight(i, n, &point)).collect();
    let mut m: Vec<Vec<B>> = vec![vec![B::from(0u64); nu]; nu];
    for (j, (&i, e)) in idx.iter().zip(&eqs).enumerate() {
        let d = d_field[i / cols];
        let ec = crate::goldilocks::ext_coords(e);
        for c in 0..K {
            m[c][j] = ec[c];
            m[K + c][j] = ec[c] * d;
        }
    }
    let dc = crate::goldilocks::ext_coords(&delta);
    let mut t: Vec<B> = (0..K).map(|_| B::from(0u64)).chain(dc.iter().copied()).collect();
    let (m0, t0) = (m.clone(), t.clone());
    let a = solve(&mut m, &mut t, nu);
    // FIT, in the field: all 2K base equations hold EXACTLY (every coordinate,
    // c2 included), so the forgery is a real one and not a 2-coordinate fit.
    for r in 0..nu {
        let lhs: B = (0..nu).map(|j| m0[r][j] * a[j]).sum();
        assert_eq!(lhs, t0[r], "base equation {r} of {nu} must hold exactly");
    }
    let q_shift: E = idx.iter().zip(&a).map(|(&i, &aj)| eq_weight(i, n, &point) * crate::goldilocks::lift(aj)).sum();
    assert!(q_shift.is_zero(), "output binding q(point) is unchanged by the forgery, all coordinates");
    let num_shift: E = idx
        .iter()
        .zip(&a)
        .map(|(&i, &aj)| eq_weight(i, n, &point) * crate::goldilocks::lift(aj * d_field[i / cols]))
        .sum();
    assert_eq!(num_shift, delta, "numerator claim shifts by exactly the chosen delta, all coordinates");
    // In `z` coordinates: shifting the quotient by `a_j` shifts the
    // recombination by `a_j·D_row`. (Under the recombination reveal the
    // quotient is DERIVED, so this is the only way to express the attack —
    // and it is refused by the magnitude cap on the derived quotient,
    // because `a_j` is a pseudo-random field element.)
    for (j, &i) in idx.iter().enumerate() {
        proof.z[i] += a[j] * d_field[i / cols];
    }
    // The cap-off CONTROL for this refuser sits in zkml-reduction
    // (requant_ext::cap_control): the switch is #[cfg(test)] of that crate only.
    let q_bits = q_mag_bits(0);
    assert!(
        derive_quotients(&proof.z, q_bits, &d_int, cols).is_none(),
        "REFUSED by derive_quotients: the derived quotient exceeds the magnitude cap 2^{q_bits}"
    );

    let mut vt = Transcript::new(b"sr-forge");
    match verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, 0, 1, 2, &attn_claim, &mut vt, &proof) {
        None => {} // fixed: `q` must be a small canonical integer
        Some(nc) => panic!(
            "forged unconstrained q ACCEPTED: numerator claim moved by the attacker's target \
             (honest {:?}, forged {:?}, wanted shift {delta:?})",
            honest_claim.value, nc.value
        ),
    }
}

/// GAP 1 (second half): `d_field` and `d_int` are INDEPENDENT verifier inputs.
/// Nothing checked that the field denominator used in the reconstruction is
/// the same number the remainders are range-checked against, so a prover
/// could normalize by one value and range-check against another.
#[test]
fn softmax_requant_rejects_denominator_field_int_mismatch() {
    let (numerator_int, d_int, d_field, _point, attn_claim) = matrix_fixture();
    let mut pt = Transcript::new(b"sr-dmismatch");
    let (_c, proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, 0, 0, 1, 2, &attn_claim, &mut pt,
    );
    // Same integer denominators (so the |rem| ≤ D/2 checks still pass), a
    // different FIELD denominator — the reconstruction silently uses it.
    let mut bad_field = d_field.clone();
    bad_field[0] += B::from(1u64);
    let mut vt = Transcript::new(b"sr-dmismatch");
    assert!(
        verify_softmax_requant_matrix_ext(&d_int, &bad_field, D_MAX_LOOSE, 0, 1, 2, &attn_claim, &mut vt, &proof).is_none(),
        "d_field that does not equal d_int must be rejected"
    );
}

/// The emitted numerator claim must be evaluated at a Fiat–Shamir point
/// squeezed AFTER `q`/`rem` are absorbed — that post-reveal challenge is what
/// makes the reconstruction `N=(q·D+rem)·2^-f` a statement about the whole
/// vector rather than about one point the prover already knew.
#[test]
fn softmax_requant_numerator_claim_uses_a_post_reveal_point() {
    let (numerator_int, d_int, d_field, point, attn_claim) = matrix_fixture();
    let mut pt = Transcript::new(b"sr-rho");
    let (claim, proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, 0, 0, 1, 2, &attn_claim, &mut pt,
    );
    assert_ne!(claim.point, point, "numerator claim must NOT be emitted at the (pre-reveal) output point");
    let mut vt = Transcript::new(b"sr-rho");
    let v = verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, 0, 1, 2, &attn_claim, &mut vt, &proof)
        .expect("honest proof verifies");
    assert_eq!(v.point, claim.point, "prover and verifier must derive the SAME post-reveal point");
    // …and the claim is still the true numerator's MLE, now at that point.
    let n_field: Vec<B> = numerator_int
        .iter()
        .map(|&x| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) })
        .collect();
    assert_eq!(v.value, eval_base_at_ext(&n_field, &v.point), "reduced N claim == true N MLE at ρ");
}

/// Synthetic division-requant: random dyadic numerator N, denominator D;
/// prove the requantized output claim reduces to the correct N claim, and
/// that the reduced N-claim matches N's true MLE at the (extension) point.
fn run(n_vars: usize, tamper: bool) -> bool {
    let mut rng = test_rng();
    let d_int: u128 = 1000 + (u64::from(u16::rand(&mut rng)) as u128); // D > 0
    let d_field = B::from(d_int as u64);
    let n = 1usize << n_vars;

    // N: random signed integers (a stand-in for the dyadic numerator).
    let numerator_int: Vec<i128> =
        (0..n).map(|_| (i64::from(u16::rand(&mut rng)) as i128 - 32768) * 50).collect();
    let n_field: Vec<B> =
        numerator_int.iter().map(|&x| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) }).collect();
    // attn = round(N/D) as field integers (the requantized output witness).
    let attn_field: Vec<B> = numerator_int
        .iter()
        .map(|&x| { let q = ((x as f64) / (d_int as f64)).round() as i128; if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) } })
        .collect();

    // consumed claim on attn at an EXTENSION point.
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let attn_val = eval_base_at_ext(&attn_field, &point);
    let attn_claim = EvalClaim { point: point.clone(), value: attn_val };

    let mut pt = Transcript::new(b"stark-softmax-requant");
    let (n_claim, proof) =
        prove_softmax_requant_ext(&numerator_int, d_int, d_field, 0, n_vars, &attn_claim, &mut pt);
    // the reduced N-claim must equal N's true MLE at the POST-REVEAL point.
    assert_eq!(n_claim.value, eval_base_at_ext(&n_field, &n_claim.point), "reduced N claim == true N MLE");

    let verify_attn = if tamper {
        EvalClaim { point, value: attn_val + E::one() }
    } else {
        attn_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-softmax-requant");
    match verify_softmax_requant_ext(d_int, d_field, D_MAX_LOOSE, 0, n_vars, &verify_attn, &mut vt, &proof) {
        Some(nc) => !tamper && nc.value == n_claim.value && nc.value == eval_base_at_ext(&n_field, &nc.point),
        None => tamper,
    }
}

#[test]
fn softmax_requant_ext_verifies_and_rejects() {
    assert!(run(5, false), "division-requant honest verifies + reduces to true N");
    assert!(run(5, true), "tampered attn claim rejected");
}

/// Multi-row (S-query) division-requant: each query row normalizes by its own
/// denominator; the requantized output-matrix claim reduces to the correct
/// numerator-matrix claim, and a tampered remainder in one row is rejected.
#[test]
fn softmax_requant_matrix_verifies_and_rejects() {
    let mut rng = test_rng();
    let (n_row_vars, n_col_vars) = (1usize, 2usize); // 2 query rows x 4 dims
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let d_int: Vec<u128> = (0..rows).map(|r| 700 + 300 * r as u128).collect();
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    let numerator_int: Vec<i128> =
        (0..rows * cols).map(|_| (i64::from(u16::rand(&mut rng)) as i128 - 32768) * 40).collect();
    let n_field: Vec<B> =
        numerator_int.iter().map(|&x| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) }).collect();
    let attn_field: Vec<B> = (0..rows * cols)
        .map(|i| {
            let q = ((numerator_int[i] as f64) / (d_int[i / cols] as f64)).round() as i128;
            if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) }
        })
        .collect();
    let point: Vec<E> = (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let attn_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_field, &point) };

    let mut pt = Transcript::new(b"sr-matrix");
    let (n_claim, proof) =
        prove_softmax_requant_matrix_ext(&numerator_int, &d_int, &d_field, 0, 0, n_row_vars, n_col_vars, &attn_claim, &mut pt);
    assert_eq!(
        n_claim.value,
        eval_base_at_ext(&n_field, &n_claim.point),
        "reduced N-matrix claim == true N MLE (at the post-reveal point)"
    );

    let mut vt = Transcript::new(b"sr-matrix");
    assert!(verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, 0, n_row_vars, n_col_vars, &attn_claim, &mut vt, &proof).is_some());

    // Tamper the recombination in the SECOND row by a whole quotient step, so
    // the DERIVED quotient moves and the output binding breaks.
    let mut bad = proof;
    bad.z[cols] += B::from(d_int[1] as u64);
    let mut vt2 = Transcript::new(b"sr-matrix");
    assert!(verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, 0, n_row_vars, n_col_vars, &attn_claim, &mut vt2, &bad).is_none());
}

/// **A WRONG `z` MUST BE REFUSED** — the negative gate the recombination
/// reveal replaces the remainder range check with.
///
/// The old test forged `rem_mag[0] = D + 5`, an out-of-range remainder. That
/// is UNREPRESENTABLE now: the verifier derives `(q, rem)` by
/// round-to-nearest division, which cannot emit `2|rem| > D`. So the reveal
/// is attacked directly, and it is refused two different ways depending on
/// how far it is moved — both of which this pins:
///
/// * a shift of a whole quotient step (`z += D`) moves the DERIVED quotient,
///   so the output binding `q(point)·2^-f = attn` fails: refused LOCALLY;
/// * a shift inside the rounding window (`z += 1`) leaves the quotient
///   alone, so the local verifier accepts — and emits a DIFFERENT numerator
///   claim. That is the Schwartz-Zippel arm: the point is squeezed AFTER the
///   reveal, so the chain below is reduced to a claim that is not the true
///   numerator's and fails there. A wrong `z` is refused either way; only
///   the site differs.
#[test]
fn softmax_requant_rejects_a_tampered_recombination() {
    let mut rng = test_rng();
    let n_vars = 4;
    let d_int: u128 = 500;
    let d_field = B::from(d_int as u64);
    let n = 1usize << n_vars;
    let numerator_int: Vec<i128> = (0..n).map(|_| (i64::from(u16::rand(&mut rng)) as i128) % 100000).collect();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let attn_field: Vec<B> = numerator_int
        .iter()
        .map(|&x| { let q = ((x as f64) / (d_int as f64)).round() as i128; if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) } })
        .collect();
    let attn_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_field, &point) };
    let mut pt = Transcript::new(b"sr");
    let (honest, proof) = prove_softmax_requant_ext(&numerator_int, d_int, d_field, 0, n_vars, &attn_claim, &mut pt);

    // (a) a whole quotient step: refused locally, by the output binding.
    let mut big = proof.clone();
    big.z[0] += B::from(d_int as u64);
    let mut vt = Transcript::new(b"sr");
    assert!(
        verify_softmax_requant_ext(d_int, d_field, D_MAX_LOOSE, 0, n_vars, &attn_claim, &mut vt, &big).is_none(),
        "a recombination shifted by a whole D must be refused: the derived quotient moves"
    );

    // (b) inside the rounding window: the derived quotient is unchanged, so
    // the local verifier accepts — and the numerator claim it emits is NOT
    // the honest one, which is what the chain below refuses.
    let mut small = proof;
    small.z[0] += B::from(1u64);
    let mut vt2 = Transcript::new(b"sr");
    let got = verify_softmax_requant_ext(d_int, d_field, D_MAX_LOOSE, 0, n_vars, &attn_claim, &mut vt2, &small)
        .expect("a sub-ulp shift still decomposes");
    assert_ne!(
        got.value, honest.value,
        "a tampered recombination must move the emitted numerator claim — the post-reveal \
         point is what makes that a statement about the whole vector"
    );
}

// ── the field-wrap ALIAS attack ────────────────────────────────────────
// Realistic resident-attention parameters: `out_frac = attn_frac = 18`,
// `D = Σexp ≈ 2^32` (seq ~4, wide-exp `out_frac_bits = 30`), honest attention
// magnitude ~1 (so honest `|q| ≈ 2^18`).

/// The Goldilocks modulus as a signed integer (the alias stride).
fn p_int() -> i128 {
    P_U128 as i128
}

/// A realistic resident-attention requant fixture: 4 query rows × 4 model
/// dims, `D_r ≈ 2^32`, numerators sized so the honest output is O(1) at
/// `out_frac = 18`. Returns (numerator, d_int, d_field, out_frac, point,
/// honest attn claim).
#[allow(clippy::type_complexity)]
fn resident_fixture() -> (Vec<i128>, Vec<u128>, Vec<B>, u32, Vec<E>, EvalClaim<E>) {
    let mut rng = test_rng();
    let (n_row_vars, n_col_vars) = (2usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let out_frac = 18u32;
    // D_r = Σⱼ exp: seq ≈ 4 rows of wide-exp values at out_frac_bits = 30.
    let d_int: Vec<u128> = (0..rows).map(|r| (1u128 << 32) + 12_345 * (r as u128 + 1)).collect();
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    // N ≈ ±(a few)·D  ⇒  honest attn = N/D is O(1), honest q ≈ 2^18..2^20.
    let numerator_int: Vec<i128> = (0..rows * cols)
        .map(|i| {
            let m = (i64::from(u16::rand(&mut rng)) as i128) - 32768;
            m * (d_int[i / cols] as i128) / 8192
        })
        .collect();
    let attn_field: Vec<B> = (0..rows * cols)
        .map(|i| {
            let q = round_div_i128(numerator_int[i] << out_frac, d_int[i / cols] as i128);
            if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) }
        })
        .collect();
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let attn_claim =
        EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_field, &point) * inv_f };
    (numerator_int, d_int, d_field, out_frac, point, attn_claim)
}

/// GAP (executed attack), now **UNREPRESENTABLE** — and this test asserts
/// BOTH halves of that, the way `wide_exp_rejects_plus_p_digit_alias` does.
///
/// The attack: the verifier enforced `q·D + rem == N·2^up` over the FIELD,
/// so for any integer `k` the ALIAS `q' = round_div(N·2^up + k·p, D)`,
/// `rem' = N·2^up + k·p − q'·D` satisfied the identity, had `2|rem'| ≤ D` by
/// construction, and passed the magnitude cap for the whole band
/// `|k| ≲ 2^(out_frac+24)·D/p`. The post-reveal point was no defence: the
/// reconstruction is bit-identical to the honest one, so the emitted
/// numerator claim was the TRUE `N`'s MLE and everything below verified —
/// while the CONSUMED output claim `attn = q'·2^-f` was attacker-chosen. It
/// was closed by the D-dependent uniqueness cap `2|q|D + D < p`.
///
/// Under the recombination reveal there is no pair to alias. `N·2^up` and
/// `N·2^up + k·p` are ONE field element, so:
///
/// 1. **the alias VALUE is still submissible** — `z` is a free field element
///    and the forger may write the aliased integer into it (the test asserts
///    `q'` is a legal-magnitude quotient, i.e. the old cap's band is real);
/// 2. **it denotes the honest decomposition anyway** — the reveal is
///    bit-identical to the honest one, the DERIVED quotient is the honest
///    `q`, and the attacker's output claim is refused.
///
/// The uniqueness cap survives only as the prover's completeness assert.
#[test]
fn softmax_requant_rejects_field_wrap_alias_forgery() {
    let (numerator_int, d_int, d_field, out_frac, point, attn_claim) = resident_fixture();
    let (n_row_vars, n_col_vars) = (2usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n = rows * cols;

    let mut pt = Transcript::new(b"sr-alias");
    let (_honest_claim, honest) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, out_frac, 0, n_row_vars, n_col_vars, &attn_claim, &mut pt,
    );

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let q_cap = 1i128 << (out_frac + Q_INT_BITS);
    for k in [1i128, -1, 900] {
        let mut forged = honest.clone();
        let (mut q_hon, mut q_forged) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let di = d_int[i / cols] as i128;
            let m = numerator_int[i] << out_frac;
            let qh = round_div_i128(m, di);
            let aliased = m + k * p_int();
            let qf = round_div_i128(aliased, di);
            let rf = aliased - qf * di;
            assert!(2 * rf.unsigned_abs() <= d_int[i / cols], "alias remainder is free (round-to-nearest)");
            assert!(qf.abs() < q_cap, "alias quotient sits inside the |q| < 2^{} cap", out_frac + Q_INT_BITS);
            // HALF ONE: the alias is a submissible VALUE. Write the aliased
            // recombination `q'·D + rem'` into the reveal, exactly as the
            // forger would.
            let z_alias = embed_i128(qf) * d_field[i / cols] + embed_i128(rf);
            // HALF TWO: it is the SAME field element as the honest reveal —
            // `k·p ≡ 0`, so the two spellings are one encoding.
            assert_eq!(z_alias, honest.z[i], "the k={k} alias must be unrepresentable in the reveal");
            forged.z[i] = z_alias;
            q_hon.push(qh);
            q_forged.push(qf);
        }
        assert_ne!(q_forged[0], q_hon[0], "the forger did aim at a different output");
        // The attacker also picks the CONSUMED output claim: attn = q'·2^-f.
        let forged_q: Vec<B> = q_forged.iter().map(|&q| embed_i128(q)).collect();
        let bad_attn_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_q, &point) * inv_f };
        assert_ne!(bad_attn_claim.value, attn_claim.value, "the forged output claim must differ");

        let mut vt = Transcript::new(b"sr-alias");
        assert!(
            verify_softmax_requant_matrix_ext(
                &d_int, &d_field, D_MAX_LOOSE, out_frac, n_row_vars, n_col_vars, &bad_attn_claim, &mut vt, &forged,
            )
            .is_none(),
            "field-wrap ALIAS forgery ACCEPTED at k={k}: the derived quotient must be the \
             honest one, so the attacker-chosen output claim must fail its binding"
        );
        // …and the honest claim still verifies against the same reveal.
        let mut vt2 = Transcript::new(b"sr-alias");
        assert!(
            verify_softmax_requant_matrix_ext(
                &d_int, &d_field, D_MAX_LOOSE, out_frac, n_row_vars, n_col_vars, &attn_claim, &mut vt2, &forged,
            )
            .is_some(),
            "the alias IS the honest reveal, so the honest claim must still verify"
        );
    }
}

/// COMPLETENESS of the uniqueness cap at the REAL deployed configurations.
/// The cap bounds `|q|·D + D/2`, which for an honest prover is essentially the
/// SCALED NUMERATOR `|N·2^up|` — so it does not tighten as `D` grows (honest
/// `q` shrinks in step). This pins the headroom numbers quoted in the module
/// doc so a future scale change that eats them fails here rather than in a
/// box run.
#[test]
fn softmax_requant_headroom_at_real_configs() {
    // (name, D, honest |q| bound, honest |q|·D bound = |N·2^up|)
    let cases: [(&str, u128, u128); 4] = [
        // resident attention (`resident::attn::sound`): attn_frac = 18, seq ~4,
        // wide-exp out_frac_bits = 30 ⇒ D = Σexp ≈ 2^32, honest attn O(1).
        ("resident attn (attn_frac=18, D=2^32)", 1u128 << 32, 1u128 << 18),
        // long context: seq 8192 at out_frac_bits = 30 ⇒ D ≈ 2^43. The tight one.
        ("long-ctx attn (attn_frac=18, D=2^43)", 1u128 << 43, 1u128 << 18),
        // LM-head CE softmax (`prove_ce_grad_ext`): HEAD_SOFTMAX_FRAC = 20,
        // numerator = exp ≤ 2^30, so honest |q| = exp·2^20/D. Two extremes of D:
        // a peaked distribution (D ≈ 2^30) and a flat one over 128k vocab
        // (D ≈ 2^47) — honest |q|·D = exp·2^20 ≤ 2^50 in BOTH.
        ("LM head (frac=20, peaked D=2^30)", 1u128 << 30, 1u128 << 20),
        ("LM head (frac=20, flat D=2^47)", 1u128 << 47, 1u128 << 3),
    ];
    for (name, d, q_hon) in cases {
        // Largest |q| the cap admits: 2·|q|·D + D < p.
        let q_max = (P_U128 - d) / (2 * d);
        let lg = |x: u128| (x as f64).log2();
        let headroom = lg(q_max) - lg(q_hon);
        assert!(
            q_ok(B::from(q_hon as u64), MAX_OUT_FRAC + Q_INT_BITS, d),
            "{name}: honest |q| = 2^{:.0} REJECTED by the uniqueness cap (allowed 2^{:.1})",
            lg(q_hon),
            lg(q_max)
        );
        assert!(
            headroom >= 1.5,
            "{name}: only {headroom:.1} bits of honest headroom (allowed 2^{:.1}, honest 2^{:.0})",
            lg(q_max),
            lg(q_hon)
        );
        println!("{name}: allowed |q| < 2^{:.1}, honest ~2^{:.0} ⇒ {headroom:.1} bits", lg(q_max), lg(q_hon));
    }
    // …and an honest proof at the resident config really does verify.
    let (numerator_int, d_int, d_field, out_frac, _pt, attn_claim) = resident_fixture();
    let mut pt = Transcript::new(b"sr-headroom");
    let (claim, proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, out_frac, 0, 2, 2, &attn_claim, &mut pt,
    );
    let mut vt = Transcript::new(b"sr-headroom");
    let got = verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, out_frac, 2, 2, &attn_claim, &mut vt, &proof)
        .expect("honest resident-config proof must verify");
    assert_eq!(got.value, claim.value);
    let n_field: Vec<B> = numerator_int
        .iter()
        .map(|&x| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) })
        .collect();
    assert_eq!(got.value, eval_base_at_ext(&n_field, &got.point), "reduced claim == true N MLE");
}

/// GATE: the uniqueness cap must report its MARGIN at prove time, not only its
/// failure — and the margin arithmetic must be the cap's own inequality.
///
/// Hand-computed case: `q = [3, 6]`, one row, `D = 5`. The worst cell is the
/// one maximising `2|q|D + D` — index 1 (65) over index 0 (35). For it,
/// `|q| = 6` (3 bits), `D = 5` (3 bits), and the cap's left side
/// `|q|·D + D/2 = 30 + 2 = 32` (6 bits), so the margin against the 63-bit
/// half-modulus budget is `63 − 6 = 57` bits. Every number in the line is
/// derivable by hand from those three.
#[test]
fn cap_margin_line_matches_a_hand_computed_case() {
    let q = vec![B::from(3u64), B::from(6u64)];
    let line = uniqueness_cap_margin_line("SITE", &q, 54, &[5u128], 2)
        .expect("both cells decode, so a worst cell exists");
    assert_eq!(
        line,
        "[CAP] site=SITE cell 1 (row 0 of 1) worst |q|~2^3 D_row~2^3 lhs 2^6 vs 2^63 \
         -> margin 57 bits"
    );
    // The margin IS the cap's own headroom: doubling `D` costs exactly 1 bit.
    let doubled = uniqueness_cap_margin_line("SITE", &q, 54, &[10u128], 2).unwrap();
    assert!(doubled.contains("-> margin 56 bits"), "got {doubled}");
    // A cell that does not decode at `bits` is the MAGNITUDE cap's business and
    // must not be named here (same rule as the failure diagnosis).
    assert!(uniqueness_cap_margin_line("SITE", &[B::from(1u64 << 40)], 4, &[5u128], 1).is_none());
}

/// GATE: the line actually PRINTS from the real prover, on the SUCCESS path,
/// on both the matrix and single-row paths — and only when the trace is on.
/// (`cap_trace_on` is forced per-thread here; production reads `ZKML_PROFILE` /
/// `ZKML_FRAC_TRACE`, the `[OPERAND-EDGE]` convention.)
#[test]
fn cap_margin_line_prints_from_both_provers_and_only_when_traced() {
    let (numerator_int, d_int, d_field, out_frac, _pt, attn_claim) = resident_fixture();
    let prove_matrix = || {
        let mut t = Transcript::new(b"sr-margin");
        let _ = prove_softmax_requant_matrix_ext(
            &numerator_int, &d_int, &d_field, out_frac, 0, 2, 2, &attn_claim, &mut t,
        );
    };
    // OFF: not a line.
    cap_sink::force(Some(false));
    let _ = cap_sink::take();
    prove_matrix();
    assert!(cap_sink::take().is_empty(), "the report must cost nothing when the trace is off");

    // ON: exactly one `[CAP]` line, naming this file as the call site, with a
    // margin that agrees with the same fixture's worst cell.
    cap_sink::force(Some(true));
    prove_matrix();
    let lines = cap_sink::take();
    assert_eq!(lines.len(), 1, "one margin line per prove call; got {lines:?}");
    assert!(lines[0].starts_with("[CAP] site=src/stark/requant_ext.rs:"), "got {}", lines[0]);
    assert!(lines[0].contains("vs 2^63 -> margin "), "got {}", lines[0]);
    // Honest resident config ⇒ the cap is nowhere near lost.
    let margin: i64 = lines[0]
        .rsplit_once("-> margin ")
        .and_then(|(_, tail)| tail.split_whitespace().next())
        .unwrap()
        .parse()
        .unwrap();
    assert!(margin > 8, "honest resident fixture should have real headroom, got {margin}");

    // The single-row twin reports too (fix one, report at BOTH sites).
    // N = [3, 5], D = 4, out_frac 20 ⇒ q = [3·2^18, 5·2^18] exactly; at the
    // point [0] the consumed claim is q[0]·2^-20, so this prove is honest and
    // its `attn claim must equal q·2^-f` debug_assert holds.
    let mut t = Transcript::new(b"sr-margin-1row");
    let claim1 = EvalClaim {
        point: vec![E::from(0u64)],
        value: lift(B::from(3u64 << 18) * wide::pow2::<B>(-20)),
    };
    let _ = prove_softmax_requant_ext(&[3i128, 5i128], 4u128, B::from(4u64), 20, 1, &claim1, &mut t);
    let one_row = cap_sink::take();
    assert_eq!(one_row.len(), 1, "single-row path must report as well; got {one_row:?}");
    assert!(one_row[0].contains("D_row~2^3"), "D = 4 is 3 bits; got {}", one_row[0]);
    cap_sink::force(None);
}

/// GATE: the live-exp flush report — the review's ask, because a real
/// checkpoint's attention sinks may flush harder at the 20-bit exp scale than
/// any fixture does. Both denominators are pinned, since conflating causally
/// masked cells (structurally zero) with flushed ones would overstate the loss.
#[test]
fn live_exp_fraction_reports_both_bounds() {
    cap_sink::force(Some(true));
    let _ = cap_sink::take();
    // 2x4, causal-shaped: row 0 has 1 live cell then a masked tail; row 1 has
    // 2 live, then one FLUSHED cell inside its live prefix, then a masked tail.
    // all-cells: 3/8 = 37.5%. live prefix: row0 1, row1 3 ⇒ 3/4 = 75%.
    let exp = vec![7u64, 0, 0, 0, 7, 0, 9, 0];
    crate::resident::attn::ops::rowsum_u128_model(&exp, 2, 4);
    let lines = cap_sink::take();
    assert_eq!(lines.len(), 1, "one live-exp line per row-sum; got {lines:?}");
    // The site is the CALLER (`#[track_caller]`), i.e. this file — spelt with
    // `file!()` so the PR #54 re-split (`requant_ext.rs` → `requant_ext/tests.rs`)
    // cannot break it a second time.
    assert!(
        lines[0].starts_with(&format!("[CAP] live-exp site={}:", file!())),
        "got {}",
        lines[0]
    );
    assert!(lines[0].contains("nonzero 3/8 = 37.50% of ALL"), "got {}", lines[0]);
    assert!(lines[0].contains("3/4 = 75.00% of the per-row live prefix"), "got {}", lines[0]);
    // Off ⇒ silent.
    cap_sink::force(Some(false));
    crate::resident::attn::ops::rowsum_u128_model(&exp, 2, 4);
    assert!(cap_sink::take().is_empty());
    cap_sink::force(None);
}

/// Run `f`, returning the panic message as a `String` (with the default panic
/// hook silenced so an EXPECTED panic does not scribble on the test output).
fn panic_message<F: FnOnce() + std::panic::UnwindSafe>(f: F) -> String {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let err = std::panic::catch_unwind(f).expect_err("must panic");
    std::panic::set_hook(prev);
    err.downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .expect("panic payload must be a string")
}

/// A crafted OVER-CAP requant: `|q|` well inside the magnitude cap, `|q|·D`
/// well outside the uniqueness cap. Two rows with different `D` so the
/// "worst cell" report has something to choose between.
///
/// `out_frac = 30` ⇒ magnitude cap `|q| < 2^54`, and `|q| = 2^40` clears it by
/// 14 bits; `D_row1 = 2^32` ⇒ `2·|q|·D + D = 2^73 + 2^32`, i.e. 74 bits against
/// the 64-bit modulus — **10 bits OVER**. `num_frac = out_frac` (`up = 0`), so
/// the numerator is `q·D` exactly and the quotient is `q` with no rounding.
#[allow(clippy::type_complexity)]
fn over_cap_fixture() -> (Vec<i128>, Vec<u128>, Vec<B>, u32, u32, EvalClaim<E>) {
    let (rows, cols) = (2usize, 2usize);
    let d_int: Vec<u128> = vec![1u128 << 31, 1u128 << 32];
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    let (out_frac, num_frac) = (30u32, 30u32);
    let q_target: i128 = 1 << 40;
    let numerator_int: Vec<i128> =
        (0..rows * cols).map(|i| q_target * (d_int[i / cols] as i128)).collect();
    // The consumed claim is irrelevant: both caps are checked BEFORE the
    // claim is touched (that ordering is itself part of the contract).
    let point = vec![E::from(7u64), E::from(11u64)];
    let claim = EvalClaim { point, value: E::from(0u64) };
    (numerator_int, d_int, d_field, out_frac, num_frac, claim)
}

/// GATE: the uniqueness-cap panic must NAME ITS OWN CURE.
///
/// The real Llama-3.2-1B checkpoint died on the bare inequality
/// (`bench_logs/m0v3_box/10_gate_real_small.log`) and the message could say
/// neither by how much nor which scale to move. This pins every load-bearing
/// part of the replacement: the worst cell's numbers, the bit deficit, the
/// scale decomposition, all three levers, and the counter-intuitive
/// "an operand-edge fp8 cast will NOT move this" fact.
#[test]
fn softmax_requant_uniqueness_cap_diagnosis_names_the_levers() {
    let (numerator_int, d_int, d_field, out_frac, num_frac, claim) = over_cap_fixture();
    let msg = panic_message(move || {
        let mut t = Transcript::new(b"sr-diag");
        let _ = prove_softmax_requant_matrix_ext(
            &numerator_int, &d_int, &d_field, out_frac, num_frac, 1, 1, &claim, &mut t,
        );
    });
    for want in [
        // the inequality itself, unchanged
        "|q|·D_row + D_row/2 must be < p/2",
        // the worst cell, located and quantified
        "WORST CELL",
        "row 1 of 2",
        "(~2^41)", // |q| = 2^40 needs 41 bits
        "10 bits OVER",
        // the scale decomposition
        "out_frac 30",
        "num_frac 30",
        "up 0",
        // the three levers, in order
        "(a) D_row",
        "WideExpConfig::out_frac_bits",
        "ONE-FOR-ONE",
        "(b) out_frac",
        "residual",
        "(c) the OUTPUT MAGNITUDE",
        // and the fix that looks obvious and is NOT one
        "WHAT WILL NOT HELP",
        "VALUE-PRESERVING",
        "Do NOT raise MAX_MAG_BITS",
    ] {
        assert!(msg.contains(want), "diagnosis is missing {want:?}; got:\n{msg}");
    }
}

/// The two caps must stay DISTINGUISHABLE. A quotient that overflows the
/// MAGNITUDE cap is a different fault with a different cure (the output is
/// absurdly large, or `q` is a forged field element) — reporting it against
/// the uniqueness cap would send the reader to the wrong scale. `q_bits`
/// failures are skipped by `worst_uniqueness_cell` for exactly this reason.
#[test]
fn softmax_requant_magnitude_cap_is_reported_separately() {
    let (rows, cols) = (1usize, 2usize);
    let d_int = vec![2u128];
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    let out_frac = 30u32; // magnitude cap |q| < 2^54
    let numerator_int: Vec<i128> = vec![(1i128 << 55) * 2; rows * cols];
    let claim = EvalClaim { point: vec![E::from(3u64)], value: E::from(0u64) };
    let msg = panic_message(move || {
        let mut t = Transcript::new(b"sr-diag-mag");
        let _ = prove_softmax_requant_matrix_ext(
            &numerator_int, &d_int, &d_field, out_frac, out_frac, 0, 1, &claim, &mut t,
        );
    });
    assert!(msg.contains("output magnitude cap"), "expected the magnitude cap; got:\n{msg}");
    assert!(!msg.contains("WORST CELL"), "the uniqueness diagnosis must not claim this one:\n{msg}");
    // …and the helper itself refuses to name an undecodable cell.
    let junk = vec![B::from(u64::MAX / 3)];
    assert!(
        worst_uniqueness_cell(&junk, 54, &[2u128], 1).is_none(),
        "a cell that fails the magnitude cap is not the uniqueness cap's business"
    );
}

/// SIBLING SWEEP: the single-row twin `prove_softmax_requant_ext` carries the
/// same cap, so it must carry the same diagnosis. (Its numerator is at frac 0
/// and scaled by the full `2^out_frac`, so it reports `num_frac 0`, `up 30`.)
#[test]
fn softmax_requant_single_row_twin_has_the_same_diagnosis() {
    // n·2^30/2^32 = 2^40 ⇒ n = 2^42; |q| = 2^40 clears the 2^54 magnitude cap.
    let numerator_int: Vec<i128> = vec![1i128 << 42; 2];
    let (d_int, out_frac) = (1u128 << 32, 30u32);
    let d_field = B::from(d_int as u64);
    let claim = EvalClaim { point: vec![E::from(5u64)], value: E::from(0u64) };
    let msg = panic_message(move || {
        let mut t = Transcript::new(b"sr-diag-row");
        let _ = prove_softmax_requant_ext(
            &numerator_int, d_int, d_field, out_frac, 1, &claim, &mut t,
        );
    });
    for want in ["WORST CELL", "num_frac 0", "up 30", "(a) D_row", "WHAT WILL NOT HELP"] {
        assert!(msg.contains(want), "single-row diagnosis is missing {want:?}; got:\n{msg}");
    }
}

/// The post-reveal point must be a function of ALL the public inputs of the
/// reconstruction it authorises — `D`, `out_frac` and the arity, not just
/// `(q, rem)`. Two different public parameter sets must not share a challenge
/// point.
#[test]
fn softmax_requant_post_reveal_point_binds_public_inputs() {
    let (numerator_int, d_int, d_field, out_frac, _pt, attn_claim) = resident_fixture();
    let mut pt = Transcript::new(b"sr-absorb");
    let (_c, proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, out_frac, 0, 2, 2, &attn_claim, &mut pt,
    );
    let rho = |d: &[u128], f: u32| {
        let mut t = Transcript::new(b"sr-absorb");
        absorb(&mut t, &proof, d, f, 4);
        post_reveal_point(&mut t, 4)
    };
    let base = rho(&d_int, out_frac);
    let mut other_d = d_int.clone();
    other_d[0] += 1;
    assert_ne!(base, rho(&other_d, out_frac), "the point must depend on the denominator D");
    assert_ne!(base, rho(&d_int, out_frac + 1), "the point must depend on out_frac");
    let mut t = Transcript::new(b"sr-absorb");
    absorb(&mut t, &proof, &d_int, out_frac, 5);
    assert_ne!(base, post_reveal_point(&mut t, 4), "the point must depend on the arity");
}

/// `out_frac` is a prover-supplied PUBLIC parameter feeding the quotient
/// magnitude cap. Unbounded, the cap saturates at `MAX_MAG_BITS` and
/// `is_small_signed_int` accepts about half the field — the unconstrained-`q`
/// class again. It must be rejected outright above `MAX_OUT_FRAC`.
#[test]
fn softmax_requant_rejects_out_of_range_out_frac() {
    assert!(MAX_OUT_FRAC + Q_INT_BITS < MAX_MAG_BITS, "the magnitude cap must never saturate");
    let (numerator_int, d_int, d_field, out_frac, _pt, attn_claim) = resident_fixture();
    let mut pt = Transcript::new(b"sr-frac");
    let (_c, proof) = prove_softmax_requant_matrix_ext(
        &numerator_int, &d_int, &d_field, out_frac, 0, 2, 2, &attn_claim, &mut pt,
    );
    for bad in [MAX_OUT_FRAC + 1, 38, 40, 64] {
        let mut vt = Transcript::new(b"sr-frac");
        assert!(
            verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, bad, 2, 2, &attn_claim, &mut vt, &proof).is_none(),
            "out_frac = {bad} > MAX_OUT_FRAC must be rejected"
        );
    }
}

/// Round-to-nearest is now **UNREPRESENTABLE TO VIOLATE**, and both halves
/// are asserted.
///
/// The attack was: forge `q → q+1`, `rem → rem − D` (so the identity still
/// holds and the remainder lands in `(D/2, D)`), and forge the consumed
/// claim to `(q+1)·2^-f` so the output binding still passes — leaving only
/// the `2|rem| ≤ D` range check to reject it. That check no longer exists,
/// because the off-by-one witness has NO ENCODING: `(q+1)·D + (rem−D)` is
/// the same integer as `q·D + rem`, hence the same reveal, and the verifier
/// divides it back to the NEAREST quotient.
///
/// So: (1) the off-by-one recombination equals the honest one, and (2) the
/// forged output claim it was built to justify is refused.
#[test]
fn softmax_requant_rejects_off_by_one_rounding() {
    let mut rng = test_rng();
    let n_vars = 4;
    let d_int: u128 = 1000;
    let d_field = B::from(d_int as u64);
    let n = 1usize << n_vars;
    // Numerators with a small remainder so q+1 lands rem in (D/2, D).
    let numerator_int: Vec<i128> = (0..n).map(|_| (i64::from(u16::rand(&mut rng)) as i128 % 40) + (d_int as i128) * 7).collect();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let q_hon: Vec<i128> = numerator_int.iter().map(|&x| ((x as f64) / (d_int as f64)).round() as i128).collect();
    let attn_hon: Vec<B> = q_hon.iter().map(|&q| embed_i128(q)).collect();
    let attn_hon_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_hon, &point) };
    let mut pt = Transcript::new(b"sr-off");
    let (_n, mut proof) = prove_softmax_requant_ext(&numerator_int, d_int, d_field, 0, n_vars, &attn_hon_claim, &mut pt);

    // The off-by-one witness (q+1, rem = N − (q+1)·D, |rem| ∈ (D/2, D)) and
    // the output claim it exists to justify.
    let q_off: Vec<i128> = q_hon.iter().map(|&q| q + 1).collect();
    let attn_off: Vec<B> = q_off.iter().map(|&q| embed_i128(q)).collect();
    let attn_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&attn_off, &point) };
    for i in 0..n {
        let q = q_off[i];
        let r = numerator_int[i] - q * d_int as i128;
        assert!(r.unsigned_abs() < d_int && 2 * r.unsigned_abs() > d_int, "off-by-one rem in (D/2, D)");
        // HALF ONE: the witness recombines to the HONEST reveal. There is no
        // second encoding to submit.
        let z_off = embed_i128(q) * d_field + embed_i128(r);
        assert_eq!(z_off, proof.z[i], "an off-by-one rounding must be unrepresentable in the reveal");
        proof.z[i] = z_off;
    }
    // HALF TWO: the claim it was built to justify is refused, because the
    // verifier's own division returns the nearest quotient.
    let mut vt = Transcript::new(b"sr-off");
    assert!(
        verify_softmax_requant_ext(d_int, d_field, D_MAX_LOOSE, 0, n_vars, &attn_claim, &mut vt, &proof).is_none(),
        "off-by-one rounding (D/2 < |rem| < D) must be rejected by round-to-nearest"
    );
    // …and the honest claim still verifies against the same bytes.
    let mut vt2 = Transcript::new(b"sr-off");
    assert!(
        verify_softmax_requant_ext(d_int, d_field, D_MAX_LOOSE, 0, n_vars, &attn_hon_claim, &mut vt2, &proof).is_some(),
        "the honest claim must still verify — the reveal never changed"
    );
}

// ── the reveal's byte image, pinned ────────────────────────────────────
//
// The `legacy_absorb` / `legacy_prove_matrix` A/B pair and
// `absorb_batched_matches_per_element` / `matrix_prover_rewrite_is_bit_
// identical` are GONE with the encoding they pinned: they were verbatim
// copies of the pre-2026-07 three-vector prover, A/B'd against the live one
// to prove a PERFORMANCE rewrite moved no byte. The recombination reveal
// moves every byte deliberately, so a copy of the old code proves nothing;
// what replaces them is a pin of the NEW image against a hand-rolled
// concatenation (the `delta_absorb_matches_the_hand_rolled_image` pattern
// from the wide-exp delta reveal) plus a rebaselined golden below.

/// The Fiat-Shamir image is `params ‖ z`, each element in the transcript's
/// canonical little-endian encoding, hashed as ONE `absorb_bytes`. Pinned
/// against a hand-rolled concatenation at 11 sizes, across the
/// serial/parallel threshold — Sha256 is streaming, so a per-element loop
/// and one buffer must leave the transcript in the same state, and the
/// parallel fill must write the same bytes as the serial one.
#[test]
fn absorb_matches_the_hand_rolled_image() {
    for n in [0usize, 1, 2, 7, 64, PAR_MIN - 1, PAR_MIN, PAR_MIN + 3, 1 << 13, 1 << 14, 5000] {
        let proof = SoftmaxRequantProofExt {
            z: (0..n)
                .map(|i| {
                    let v = B::from((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    if i % 3 == 0 { -v } else { v }
                })
                .collect(),
        };
        let d_int: Vec<u128> = (0..4).map(|r| (1u128 << 32) + 7 * r as u128).collect();
        let mut t_new = Transcript::new(b"absorb-ab");
        absorb(&mut t_new, &proof, &d_int, 18, 11);

        // By hand: the params as field elements, then the LE limbs of `z`.
        let mut t_ref = Transcript::new(b"absorb-ab");
        let params: Vec<B> = d_int
            .iter()
            .map(|&d| B::from(d as u64))
            .chain([B::from(18u64), B::from(11u64)])
            .collect();
        t_ref.absorb_field_elements(&params);
        let mut bytes = Vec::with_capacity(n * FE_BYTES);
        for e in &proof.z {
            for limb in e.into_bigint().as_ref() {
                bytes.extend_from_slice(&limb.to_le_bytes());
            }
        }
        assert_eq!(bytes.len(), n * FE_BYTES, "one field element per element, n={n}");
        t_ref.absorb_bytes(&bytes);

        assert_eq!(
            post_reveal_point(&mut t_new, 6),
            post_reveal_point(&mut t_ref, 6),
            "the reveal's byte image moved at n={n}"
        );
    }
}

/// A hardcoded GOLDEN at the production shape, so the encoding is pinned
/// even without a reference implementation to A/B against. **Rebaselined by
/// the recombination reveal** — this is the second deliberate transcript
/// fingerprint break (the first was the wide-exp delta reveal), and these
/// three constants are where it is recorded for this argument.
/// (Values printed by `softmax_requant_prod_shape_bench`.)
#[test]
fn matrix_prover_matches_the_reveal_golden() {
    let (nrv, ncv) = (5usize, 11usize);
    let (num, d_int, d_field, out_frac, num_frac, attn_claim) = prod_fixture(nrv, ncv);
    let mut t = Transcript::new(b"sr-golden");
    let (claim, proof) = prove_softmax_requant_matrix_ext(
        &num, &d_int, &d_field, out_frac, num_frac, nrv, ncv, &attn_claim, &mut t,
    );
    // A cheap order-sensitive digest of the whole reveal.
    let mut h = Transcript::new(b"sr-golden-digest");
    absorb(&mut h, &proof, &d_int, out_frac, nrv + ncv);
    let digest = post_reveal_point(&mut h, 1)[0];
    // The goldens are GF(p^2) values; a field_k3 build checks the rest only.
    #[cfg(not(feature = "field_k3"))]
    {
        let show = |x: E| format!("{},{}", x.c0, x.c1);
        assert_eq!(show(claim.value), GOLDEN_CLAIM_VALUE, "emitted numerator claim moved");
        assert_eq!(show(claim.point[0]), GOLDEN_CLAIM_POINT0, "post-reveal point moved");
        assert_eq!(show(digest), GOLDEN_REVEAL_DIGEST, "the revealed recombination moved");
    }
    #[cfg(feature = "field_k3")]
    let _ = digest;

    // …and the verifier reproduces it, at a shape well above `PAR_MIN` so the
    // parallel derive/absorb paths are the ones under test.
    let mut vt = Transcript::new(b"sr-golden");
    let got = verify_softmax_requant_matrix_ext(&d_int, &d_field, D_MAX_LOOSE, out_frac, nrv, ncv, &attn_claim, &mut vt, &proof)
        .expect("honest production-shape proof must verify");
    assert_eq!((got.point, got.value), (claim.point.clone(), claim.value));
}

// Captured on the recombination reveal via the printer in
// `softmax_requant_prod_shape_bench`. The pre-rewrite lineage (commit
// 09b53a9) ended here.
#[cfg(not(feature = "field_k3"))]
const GOLDEN_CLAIM_VALUE: &str = "4753447599295432567,17465372271530383634";
#[cfg(not(feature = "field_k3"))]
const GOLDEN_CLAIM_POINT0: &str = "14032026015802967112,14862542617677923512";
#[cfg(not(feature = "field_k3"))]
const GOLDEN_REVEAL_DIGEST: &str = "8361444882599978499,15370335032887609074";

// ── production-shape microbenchmark ────────────────────────────────────
//
// `resident::attn::sound::prove_attn_half_sound` calls
// `prove_softmax_requant_matrix_ext` once PER QUERY HEAD PER LAYER with
// `n_row_vars = n_s_vars` and `n_col_vars = n_model_vars`. At real
// Llama-3.2-1B dims (ZKML_SEQ_VARS=5, ZKML_D_MODEL_VARS=11) that is a
// 32 × 2048 = 65536-element matrix, 32·L times per token.

/// Production-shaped fixture: `2^5` query rows × `2^11` model dims,
/// `D_r ≈ 2^32`, `out_frac = 18`, `num_frac = 16` (so `up = 2`), honest
/// output O(1).
#[allow(clippy::type_complexity)]
fn prod_fixture(n_row_vars: usize, n_col_vars: usize) -> (Vec<i128>, Vec<u128>, Vec<B>, u32, u32, EvalClaim<E>) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let (out_frac, num_frac) = (18u32, 16u32);
    let up = out_frac - num_frac;
    let d_int: Vec<u128> = (0..rows).map(|r| (1u128 << 32) + 12_345 * (r as u128 + 1)).collect();
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    // Deterministic spread (no rng dependency, so the golden values below are
    // reproducible): N ≈ ±O(1)·D at num_frac.
    let numerator_int: Vec<i128> = (0..rows * cols)
        .map(|i| {
            let m = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) as i128 - 32768;
            m * (d_int[i / cols] as i128) / 8192
        })
        .collect();
    let attn_field: Vec<B> = (0..rows * cols)
        .map(|i| {
            let q = round_div_i128(numerator_int[i] << up, d_int[i / cols] as i128);
            if q >= 0 { B::from(q as u64) } else { -B::from((-q) as u64) }
        })
        .collect();
    // A deterministic extension point.
    let point: Vec<E> = (0..n_row_vars + n_col_vars)
        .map(|k| {
            let a = (k as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
            let b = (k as u64 + 7).wrapping_mul(0xA0761_D6478BD642F);
            crate::test_ext::ext(B::from(a), B::from(b))
        })
        .collect();
    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let value = eval_base_at_ext(&attn_field, &point) * inv_f;
    (numerator_int, d_int, d_field, out_frac, num_frac, EvalClaim { point, value })
}

/// Per-call cost of the `arg.requant` bucket at the production shape.
/// `cargo test --release --lib -- --ignored --nocapture softmax_requant_prod_shape_bench`
/// (`ZKML_REQUANT_ITERS`, `RAYON_NUM_THREADS`.)
///
/// **ONE ARM NOW.** This used to run OLD (pre-rewrite) against NEW,
/// interleaved so machine load perturbed both equally, selected by an
/// `old|new` env knob. `legacy_prove_matrix` went with the encoding it
/// pinned in `ac9f989` ("REVEAL THE RECOMBINATION, NOT THE PAIR") — see the
/// note above `GOLDEN_CLAIM_VALUE` — so there is no `old` arm to select, the
/// knob was deleted with it, and it left the S-class census on 2026-08-27.
/// The table below is the 2026-07-25 RECORD of that A/B, kept for the phase
/// attribution; it is not something this bench can still reproduce.
///
/// Measured 2026-07-25 on a quiet 22-core laptop at 32×2048:
/// **7.0–7.7 ms/call → 2.6–2.9 ms/call (2.7×)**; 1.78× with
/// `RAYON_NUM_THREADS=1`, i.e. most of the win is algorithmic, not just
/// threads. Where the OLD 11.5 ms (loaded) went, per phase:
///
/// | phase                          | old ms | %    | new ms |
/// |--------------------------------|-------:|-----:|-------:|
/// | `absorb` (Fiat–Shamir)         |   5.99 | 52 % |   1.62 |
/// | witness loop (i128 round-div)  |   1.59 | 14 % |   0.63 |
/// | numerator reconstruction       |   1.52 | 13 % |   0.38 |
/// | `eval_base_at_ext`             |   1.06 |  9 % |   0.72 |
/// | `q_ok` scan                    |   0.77 |  7 % |   0.35 |
/// | `is_small_signed_int` scan     |   0.59 |  5 % |  (merged) |
///
/// `absorb` was the whole story: `Transcript::absorb_field_element`
/// heap-allocates a `Vec<u8>` per element and hands Sha256 an 8-byte
/// update, and this argument absorbs 3·2^16 = 196 608 elements. What is
/// left of it (1.62 ms) is 1.39 ms of Sha256 over the 1.5 MiB the protocol
/// requires it to hash — an irreducible floor short of a transcript change.
/// The `wide::pow2`-inside-the-closure suspicion was real but secondary:
/// 2^16 bare `pow2` calls measure 0.35 ms (the `registry::Registry` read
/// path is lock-free, so this is nothing like the old mutex hot-loop), ~2/3
/// of the reconstruction phase but under 4 % of the call.
#[test]
#[ignore]
fn softmax_requant_prod_shape_bench() {
    let (nrv, ncv) = (5usize, 11usize);
    let iters: usize = std::env::var("ZKML_REQUANT_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let (num, d_int, d_field, out_frac, num_frac, attn_claim) = prod_fixture(nrv, ncv);
    println!(
        "shape {}x{} = {} elems, out_frac={out_frac} num_frac={num_frac}, iters={iters}",
        1usize << nrv,
        1usize << ncv,
        num.len()
    );
    // Print the goldens `matrix_prover_matches_the_reveal_golden` pins.
    {
        let mut t = Transcript::new(b"sr-golden");
        let (claim, proof) = prove_softmax_requant_matrix_ext(
            &num, &d_int, &d_field, out_frac, num_frac, nrv, ncv, &attn_claim, &mut t,
        );
        let mut h = Transcript::new(b"sr-golden-digest");
        absorb(&mut h, &proof, &d_int, out_frac, nrv + ncv);
        let digest = post_reveal_point(&mut h, 1)[0];
        println!("GOLDEN_CLAIM_VALUE   = \"{},{}\"", claim.value.c0, claim.value.c1);
        println!("GOLDEN_CLAIM_POINT0  = \"{},{}\"", claim.point[0].c0, claim.point[0].c1);
        println!("GOLDEN_REVEAL_DIGEST = \"{},{}\"", digest.c0, digest.c1);
    }
    // warm the pow2 registry / rayon pool
    let mut wt = Transcript::new(b"sr-bench-warm");
    let _ = prove_softmax_requant_matrix_ext(&num, &d_int, &d_field, out_frac, num_frac, nrv, ncv, &attn_claim, &mut wt);

    // The OLD (three-vector) arm is gone with the encoding: `legacy_prove_
    // matrix` was a verbatim copy of the pre-2026-07 body and comparing the
    // recombination reveal against it would be comparing two protocols, not
    // two implementations. What is left is the deployed per-call cost, plus
    // the verifier's, since the reveal moved the division across the line.
    let (mut t_new, mut t_vfy) = (0f64, 0f64);
    let mut sink = B::from(0u64);
    for _ in 0..iters {
        let t = std::time::Instant::now();
        let mut tr = Transcript::new(b"sr-bench");
        let (c, p) = prove_softmax_requant_matrix_ext(
            &num, &d_int, &d_field, out_frac, num_frac, nrv, ncv, &attn_claim, &mut tr,
        );
        t_new += t.elapsed().as_secs_f64();
        sink += c.value.c0 + p.z[0];

        let t = std::time::Instant::now();
        let mut vt = Transcript::new(b"sr-bench");
        let got = verify_softmax_requant_matrix_ext(
            &d_int, &d_field, D_MAX_LOOSE, out_frac, nrv, ncv, &attn_claim, &mut vt, &p,
        );
        t_vfy += t.elapsed().as_secs_f64();
        sink -= got.expect("honest").value.c0;
    }
    let (ms_new, ms_vfy) = (t_new * 1e3 / iters as f64, t_vfy * 1e3 / iters as f64);
    println!("(sink {sink})");
    println!("prove_softmax_requant_matrix_ext:  {ms_new:8.3} ms/call");
    println!("verify_softmax_requant_matrix_ext: {ms_vfy:8.3} ms/call");
    // 512 calls = 32 heads x 16 layers, the L=16 box configuration.
    println!(
        "=> at L=16 (512 calls): arg.requant {:.3} s, vfy.requant {:.3} s",
        ms_new * 512.0 / 1e3,
        ms_vfy * 512.0 / 1e3
    );
}

// `requant_reveal_encoding_probe` is DELETED. It existed to decide between
// encoding A (the deployed `q ‖ rem_sign ‖ rem_mag`), encoding B (absorb the
// recombination, ship the pair) and encoding C (reveal the recombination) —
// REQUANT_REVEAL_REDUCTION.md §0/§2.4 records what it measured, including
// the verifier divmod at 4.76-9.13 ns/element against the deployed checks at
// 4.14-11.20. Encoding C shipped, so two of its three arms no longer compile
// against the struct and the third is the production path
// `softmax_requant_prod_shape_bench` already times.
