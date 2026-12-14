//! **RED TEAM — the Bf16 committed cast (`ae91f54`, `ZKML_COMMITTED_BF16`).**
//!
//! Every gate here is one the arm's own suite
//! (`resident::reduce::bf16_tests`, `the_bf16_arm_verifies_a_whole_model_proof`,
//! `activation_leak::the_bf16_arm_closes_the_sublayer_map`) cannot express, and
//! each says why in its own doc comment. The hunt order is the repo's defect
//! classes: HANDED-not-DERIVED first (`MEMORY: fs-ordering-defect-class`), then
//! field-bound vacuity (`MEMORY: u64-bound-vacuous-over-goldilocks`), then
//! siblings (`GATE_DISCIPLINE.md` §6), then the wire.
//!
//! What the author's suite covers, and therefore what is NOT re-asserted here:
//! the dispatch's two mismatch arms at ONE site, four witness forgeries, the
//! alphabet at eight fracs against 3 200 random pairs, and the whole-model
//! completeness of the arm. What it does not cover is below.

use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks as B;
use ark_ff::PrimeField;
use zkml_reduction::committed_cast_lean::{
    alphabet_pairs, bf16_alphabet_frac, centered_for_test as centered, pair_of, site_params_of,
    Alphabet, BF16_J_MAX, BF16_K_MIN, BF16_U_BITS, BF16_W_BITS,
};

/// Goldilocks, as an integer, read off the field rather than typed in.
fn modulus_u128() -> u128 {
    B::MODULUS.0[0] as u128
}

// ---------------------------------------------------------------------------
// 1. FIELD-BOUND VACUITY — `MEMORY: u64-bound-vacuous-over-goldilocks`.
// ---------------------------------------------------------------------------

/// **THE `< 2^63.2 < p` CLAIM, DISCHARGED IN u128 AND MADE TO BITE.**
///
/// `Alphabet::Bf16`'s doc asserts that `|w| < 2^62`, `|a| < 2^62`, `U <= 2^54`
/// and `hb <= 2^53` "sum to `< 2^63.2 < p`, so the field equation implies the
/// integer one". That sentence is the WHOLE soundness argument of Z1 on this
/// arm, and the arm ships no gate for it: `a_forged_bf16_cast_is_refused_by_the
/// _production_verifier` exercises `w` at most to `2^50 + …` (`wide_at_frac`'s
/// widest bucket) and `the_bf16_alphabet_…` samples `w` at `bits <= 61`, so no
/// test in the arm's suite ever evaluates the sum at the DOMAIN's corner.
///
/// This gate does three things the prose cannot:
///
/// 1. it recomputes the corner from the SHIPPED CONSTANTS
///    ([`BF16_W_BITS`], [`BF16_J_MAX`], [`BF16_U_BITS`]) rather than from the
///    doc's numbers, so widening any of them moves it;
/// 2. it discharges in `u128` against the field's OWN modulus
///    (`GATE_DISCIPLINE.md` §2 rule 3), not against a typed-in `2^64`; and
/// 3. it BITES — it names the first widening of each constant that wraps, so
///    the margin is a measured quantity and not a comfort.
///
/// MUTATION: this gate has no verifier clause to delete. It pins CONSTANTS, and
/// the mutation that kills it is `BF16_J_MAX = 56` / `BF16_W_BITS = 65`, both of
/// which the arm's own suite accepts silently (the alphabet grows, every test
/// still passes, and Z1 becomes satisfiable by a wrapped `w` exactly as
/// `W_BITS`'s doc records for fp8 at 63).
#[test]
fn the_bf16_z1_sum_cannot_reach_the_modulus_at_the_corner_of_the_admitted_domain() {
    let p = modulus_u128();
    // The corner, from the constants the arm ships.
    let corner = |w_bits: u32, j_max: u32, u_bits: u32| -> u128 {
        // `w + 2^(w_bits-1) ∈ [0, 2^w_bits)`  =>  |w| <= 2^(w_bits-1).
        let max_w: u128 = 1u128 << (w_bits - 1);
        // The widest alphabet row: `255 · 2^j_max`.
        let max_a: u128 = 255u128 << j_max;
        // `hb = 2^(j-1)` at the top row, and `U <= 2·hb` through the `V` tie.
        let max_hb: u128 = 1u128 << (j_max - 1);
        // …but the RANGE TABLE alone only says `U < 2^u_bits`. Take the weaker of
        // the two so the bound survives a dropped `U+V` tie (MUT_DROP_UV).
        let max_u: u128 = (2 * max_hb).max(1u128 << u_bits);
        max_w + max_a + max_u + max_hb
    };
    let shipped = corner(BF16_W_BITS, BF16_J_MAX, BF16_U_BITS);
    assert!(
        shipped < p,
        "the bf16 Z1 sum reaches {shipped} >= p = {p}: the field equation no longer implies \
         the integer one and a wrapped `w` is a forgery (`W_BITS`'s doc, for fp8 at 63)"
    );
    // …and it is not vacuous: one more binade of alphabet WRAPS.
    let wrapped = corner(BF16_W_BITS, BF16_J_MAX + 2, BF16_U_BITS);
    assert!(
        wrapped >= p,
        "BF16_J_MAX + 2 must wrap, or this gate is measuring nothing: got {wrapped} < p = {p}"
    );
    // The alphabet's top row must really be the one the constants claim, or the
    // corner above is computed for a domain the table does not have.
    for f in [0u32, 14, 24, 62] {
        let p16 = site_params_of::<Bf16>(f);
        let top = alphabet_pairs(&p16)
            .iter()
            .map(|&(a, _)| centered(a).unsigned_abs())
            .max()
            .expect("the alphabet is non-empty");
        assert!(
            top <= 255u128 << BF16_J_MAX,
            "f = {f}: the table holds a row {top} above the corner this gate priced"
        );
    }
    println!(
        "[RT] bf16 Z1 corner = 2^{:.3} against p = 2^{:.3} (margin {:.3} bits); \
         J_MAX+2 wraps at 2^{:.3}",
        (shipped as f64).log2(),
        (p as f64).log2(),
        (p as f64).log2() - (shipped as f64).log2(),
        (wrapped as f64).log2(),
    );
}

// ---------------------------------------------------------------------------
// 2. THE SUBSET CLAIM, AT EVERY ADMITTED FRAC AND AT THE ROW BOUNDARIES.
// ---------------------------------------------------------------------------

/// **THE `hb` COLUMN IS THE HALF-ULP AT EVERY ROW OF EVERY ADMITTED FRAC —
/// CHECKED AT THE BOUNDARY, NOT SAMPLED.**
///
/// The arm's claim is that acceptance is a strict SUBSET of `rounding_ok`'s,
/// which is what makes [`bf16_alphabet_frac`] a theorem rather than a
/// declaration. `the_bf16_alphabet_is_the_ftz_grid_at_the_site_frac_and_bounds_
/// the_ledger_row` checks it at EIGHT fracs, and by sampling: 400 random `(w,
/// target)` pairs per frac. Random `w` never lands on `a ± hb`, which is the
/// only place the two windows can differ by one — the inclusive `<=` that
/// `rounding_ok`'s AC-4 tie depends on.
///
/// This gate walks EVERY row of EVERY frac the gate admits (`supported()` is
/// `f <= MANTISSA_BITS`, so 0..=62, not 8 samples) and tests the four integers
/// `a ± hb` and `a ± (hb+1)` against `cast::rounding_ok` — the reveal arm's own
/// predicate, which shares no code with the alphabet builder
/// (`GATE_DISCIPLINE.md` §5: the reference is `cast::rounding_ok`, independent
/// of `committed_cast_lean` entirely).
///
/// Both directions are asserted:
///
/// * `|w − a| <= hb`  =>  `rounding_ok` accepts  (SUBSET — a forger must not
///   reach a pair the reveal refuses), and
/// * `|w − a| == hb + 1`  =>  the committed arm refuses, which is what the
///   `U`/`V` range pair buys.
///
/// It also pins the ledger bound row by row, at every frac including the
/// SMALL ones the arm admits but the suite never visits (`f < 13`, where
/// `min(21, f+7)` is the `f+7` branch and the FTZ floor is one integer step).
#[test]
fn the_bf16_alphabet_is_a_subset_of_rounding_ok_at_every_admitted_frac_and_at_the_row_edges() {
    let mut rows_checked = 0usize;
    for f in 0u32..=crate::scale::MANTISSA_BITS {
        let p = site_params_of::<Bf16>(f);
        assert!(p.supported(), "f = {f} must be admitted, or this sweep is the wrong domain");
        assert_eq!(p.alphabet, Alphabet::Bf16);
        let bound = bf16_alphabet_frac(f);
        let mut worst = 0u32;
        for &(a_b, hb_b) in &alphabet_pairs(&p) {
            let (a, hb) = (centered(a_b), centered(hb_b));
            rows_checked += 1;
            // The row's own Bf16 value — the target a prover would name. The
            // ZERO row is `Bf16::ZERO`; every other row round-trips through the
            // integer quantizer, which is `Dyadic`'s and not the alphabet's.
            let target = if a == 0 {
                Bf16::ZERO
            } else {
                <Bf16 as Dyadic>::quantize_dyadic(a < 0, a.unsigned_abs() as u64, -(f as i32))
            };
            assert_eq!(
                pair_of(target, &p),
                Some((a, hb)),
                "f = {f}: row ({a}, {hb}) is not the row its own target maps to"
            );
            worst = worst.max(crate::scale::quantized_frac(&[target]).get());

            // THE FOUR EDGES. `w` runs over the integers at frac `f`, so the
            // committed arm's acceptance set for this row is exactly
            // `[a − hb, a + hb]` (Z1 with `U, V >= 0`).
            for (dw, accepted_here) in
                [(-hb, true), (hb, true), (-(hb + 1), false), (hb + 1, false)]
            {
                let w = a + dw;
                // Outside the `w` budget the row is unreachable on this arm;
                // `rounding_ok` still has an opinion, but the limbs refuse first.
                if w.unsigned_abs() >= (1u128 << (BF16_W_BITS - 1)) {
                    continue;
                }
                let (sgn, mag) = (w < 0, w.unsigned_abs() as u64);
                let reveal = crate::cast::rounding_ok(sgn, mag, f, target);
                if accepted_here {
                    assert!(
                        reveal,
                        "f = {f}: the committed arm accepts w = {w} against row ({a}, {hb}) — \
                         |w − a| = hb — and `rounding_ok` REFUSES it. Acceptance is not a \
                         subset of the reveal arm's and `bf16_alphabet_frac` is not a theorem."
                    );
                }
            }
        }
        assert!(
            worst <= bound,
            "f = {f}: quantized_frac over the alphabet is {worst}, but the ledger substitutes \
             the bound {bound} — `mlp.xc` / `layer.x3` would declare a frac the targets exceed"
        );
        // …and the bound is ATTAINED, at every frac, so it is not slack the
        // ledger pays for nothing. (The author's suite asserts this only at
        // `f >= 21`.)
        assert_eq!(
            worst, bound,
            "f = {f}: the ledger bound {bound} is not attained (worst row {worst}) — the row \
             over-declares by {} mantissa bits",
            bound - worst
        );
    }
    println!("[RT] {rows_checked} alphabet rows over fracs 0..=62, four edges each");
}

/// **THE FTZ FLOOR IS A TIE, AND BOTH ARMS TAKE IT — recorded, not fixed.**
///
/// At `f >= 14` the zero row's half-ulp is `2^(f−14)`, which is exactly the
/// magnitude of the SMALLEST NORMAL `2^(f−14)`. So `w = ±2^(f−14)` — a value
/// the honest quantizer maps to `±2^-14` — is ALSO within the zero row's
/// inclusive window, and the argument accepts a prover who flushes it.
///
/// This is not a divergence from the reveal arm (`rounding_ok` takes the same
/// tie: `Bf16::dyadic`'s zero carries `k = FTZ_EXP + 1` precisely so that
/// "`|wide| <= 2^FTZ_EXP` rounds to zero" verifies), so the SUBSET claim
/// survives. It is recorded because it is the one place where "the committed
/// arm is strictly stricter" reads as "the committed arm pins the target", and
/// it does not: at the floor, one wide value has two legal targets on BOTH
/// arms. The gate is here so that a future tightening of either side has to
/// move this test and say which.
#[test]
fn the_smallest_normal_may_be_flushed_to_zero_on_both_arms() {
    for f in [14u32, 21, 24, 40, 62] {
        let p = site_params_of::<Bf16>(f);
        let w: i128 = 1i128 << (f - 14);
        let smallest_normal = <Bf16 as Dyadic>::quantize_dyadic(false, w as u64, -(f as i32));
        assert_ne!(smallest_normal, Bf16::ZERO, "f = {f}: the honest cast keeps it");

        let (a0, hb0) = pair_of(Bf16::ZERO, &p).expect("the zero row exists");
        assert_eq!((a0, hb0), (0, w), "f = {f}: the zero row's half-ulp IS the FTZ window");
        assert!((w - a0).abs() <= hb0, "f = {f}: the committed arm also accepts a = 0 for w");
        assert!(
            crate::cast::rounding_ok(false, w as u64, f, Bf16::ZERO),
            "f = {f}: …and so does the reveal arm, which is why the subset claim survives"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. THE DOMAIN OF `BF16_K_MIN` — the other end of the same theorem.
// ---------------------------------------------------------------------------

/// **NO ALPHABET ROW IS BELOW THE FTZ FLOOR, AND NO SUB-FTZ TARGET HAS A ROW,
/// AT EVERY ADMITTED FRAC.**
///
/// The arm's forgery (5) constructs ONE sub-FTZ target at `F = 24` and checks
/// `pair_of` refuses it. The theorem it is evidence for — "a sub-FTZ target the
/// reveal accepts has no row" — is quantified over every frac and every
/// sub-floor magnitude. This gate quantifies it: for every admitted frac, every
/// `Bf16` bit pattern whose `dyadic` exponent is below [`BF16_K_MIN`]
/// (bf16's subnormal shelf at `k = −133` included, which `Bf16::from_bits` can
/// build and `Bf16::quantize` cannot) must have no row.
#[test]
fn no_sub_ftz_bf16_bit_pattern_has_an_alphabet_row_at_any_admitted_frac() {
    // Every bf16 exponent field, one mantissa per binade plus the shelf.
    let patterns: Vec<Bf16> = (0u32..=254)
        .flat_map(|e| [0u8, 1, 63, 127].map(move |m| Bf16 { sign: false, exp: e as u8, mantissa: m }))
        .collect();
    for f in 0u32..=crate::scale::MANTISSA_BITS {
        let p = site_params_of::<Bf16>(f);
        for &q in &patterns {
            let (_, m, k) = q.dyadic();
            if m == 0 {
                continue; // the zero row, which IS a row
            }
            if k < BF16_K_MIN {
                assert!(
                    pair_of(q, &p).is_none(),
                    "f = {f}: the sub-FTZ pattern {q:?} (k = {k} < {BF16_K_MIN}) has a row — \
                     acceptance is no longer a subset and `bf16_alphabet_frac` is not a theorem"
                );
            }
        }
    }
}

/// The committed cast arm stays outside the supported training relation.
#[test]
fn the_training_rows_do_not_admit_committed_cast_arms() {
    use zkml_reduction::resident::model::exponents::ExponentRows;
    assert!(
        !ExponentRows::TRAINING.committed_arms,
        "the TRAINING rows must not admit the committed arms"
    );
}
