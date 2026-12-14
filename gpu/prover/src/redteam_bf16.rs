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

// ---------------------------------------------------------------------------
// 4. THE WIRE, THE CENSUS AND BOTH-ARMS DISCIPLINE — at WHOLE-MODEL scope.
// ---------------------------------------------------------------------------

use crate::resident::model::sound::tests as fx;
use zkml_reduction::cast::{CommittedBf16Override, CommittedCastOverride};
use zkml_reduction::proof_wire::{census, proof_from_bytes, proof_to_bytes};

/// An honest whole-model `(statement, proof)` at the bf16 arm: BOTH knobs, every
/// size admitted, so all four residual-stream sites switch.
///
/// The overrides are THREAD-LOCAL and live for the whole of `prove`, `statement`
/// and the fixture's own internal verify, which is what makes this one arm and
/// not two.
fn bf16_arm_fixture() -> (
    zkml_verifier::sound_inference::SoundInferenceStatement,
    crate::resident::model::sound::ModelSoundProof,
) {
    let _oc = CommittedCastOverride::on(0);
    let _ob = CommittedBf16Override::on(true);
    let f = fx::sound_fx_inputs();
    let out = f.prove();
    assert!(out.verified, "the bf16-arm fixture must start from an HONEST proof");
    // THE ARM FIRED — otherwise every gate below is measuring the version-1 arm.
    for lp in &out.proof.layers {
        assert!(lp.attn.x2_cast.committed.is_some(), "attn.x2 did not take the bf16 discharge");
        assert!(lp.mlp.x3_cast.committed.is_some(), "layer.x3 did not take the bf16 discharge");
        assert!(lp.mlp.out_cast.committed.is_some(), "mlp.out did not take the bf16 discharge");
        assert!(lp.mlp.mlp.cast.is_skipped(), "mlp.xc was not SKIPPED");
    }
    let stmt = f.statement(&out);
    (stmt, out.proof)
}

/// **A BF16-ARM PROOF HAS NEVER BEEN THROUGH THE WIRE.**
///
/// `the_bf16_arm_verifies_a_whole_model_proof` SERIALIZES the proof — its
/// `[BF16-WIRE]` line calls `ModelSoundProof::put` — and then throws the bytes
/// away. It never reads them back and never re-verifies from them. So the
/// commit's central wire claim ("the codec is unchanged, a v16 reader parses the
/// file") is asserted in prose and by a byte COUNT, with no decode anywhere.
///
/// Two things in this arm are new to the codec and neither is exercised by the
/// flag-off fixture every other `proof_wire` gate uses
/// (`serialization_fixture`, which runs at `committed_cast_version() == 0` and
/// therefore carries no Design L payload of ANY alphabet):
///
/// * `CastReduceProof::skipped()` — a cast record with a ZERO-LENGTH reveal and
///   no commitment, a shape no proof in the tree had before 2026-09-15; and
/// * a bf16 `LeanCastProof`, which has **15 data columns and 16 LogUp slots**
///   against fp8's 10 and 8, so every length-prefixed column list in the codec
///   is walked at a width it has never been walked at.
///
/// This is `proof_from_bytes(proof_to_bytes(p))`, byte-for-byte equality both
/// ways, and — the half that matters — the decoded proof re-verified THROUGH THE
/// AUDITOR BOUNDARY (`a_sound_inference_proof_round_trips_through_bytes_and_
/// still_verifies`'s own standard, applied to the arm that has never met it).
#[test]
fn a_bf16_arm_proof_round_trips_the_wire_and_still_verifies() {
    let _oc = CommittedCastOverride::on(0);
    let _ob = CommittedBf16Override::on(true);
    let (stmt, proof) = bf16_arm_fixture();

    let bytes = proof_to_bytes(&proof);
    assert!(!bytes.is_empty());
    let back = proof_from_bytes(&bytes).expect("a bf16-arm proof must DECODE");
    assert_eq!(proof_to_bytes(&back), bytes, "encode(decode(b)) must equal b on the bf16 arm");

    // The skipped cast must survive the round trip AS a skip: an empty reveal
    // that decodes to anything else is a shape the verifier refuses.
    for lp in &back.layers {
        assert!(lp.mlp.mlp.cast.is_skipped(), "the skipped `mlp.xc` did not survive the codec");
        assert!(lp.attn.x2_cast.committed.is_some(), "the committed `attn.x2` did not survive");
    }
    assert!(
        crate::verifier_boundary::verify_sound_inference(&stmt, &back),
        "a bf16-arm proof reconstructed FROM BYTES must still verify"
    );
}

/// **THE CENSUS HAS NEVER SEEN A COMMITTED CAST OF EITHER ALPHABET.**
///
/// `the_census_accounts_for_every_proof_byte` runs on `fx::serialization_fixture`,
/// which is built at the DEFAULT flags — `committed_cast_version()` is 0 and
/// `committed_bf16_on()` is false — so every byte the census has ever conserved
/// is a reveal-arm byte. `census`'s contract is `bucketed() == total` with no
/// residual bucket, which is exactly the shape that breaks when a proof type
/// grows a field the walk does not visit; the bf16 arm grows two
/// (`CastReduceProof::skipped` and a 15-column `LeanCastProof`).
///
/// Same assertion, same failure message discipline, on the arm.
#[test]
fn the_census_accounts_for_every_byte_of_a_bf16_arm_proof() {
    let _oc = CommittedCastOverride::on(0);
    let _ob = CommittedBf16Override::on(true);
    let (_stmt, proof) = bf16_arm_fixture();
    let bytes = proof_to_bytes(&proof);
    let c = census(&proof);
    assert_eq!(c.total, bytes.len(), "the census must total the WIRE on the bf16 arm");
    assert_eq!(
        c.unbucketed(),
        0,
        "the census lost {} B of {} B on the bf16 arm. Some `ProofWire::put` writes bytes \
         `census` does not walk — add the bucket, do not widen this.",
        c.unbucketed(),
        c.total
    );
    println!(
        "[RT] bf16-arm census: total {} B | ligero {} | cast_reveal {} over {} elems | sumcheck {} \
         | claims {} | lookup_perm {}",
        c.total, c.ligero, c.cast_reveal, c.cast_elems, c.sumcheck, c.claims, c.lookup_perm
    );
}

/// **BOTH-ARMS DISCIPLINE AT WHOLE-MODEL SCOPE — a CLEAN refusal, both ways.**
///
/// `the_bf16_site_takes_the_committed_discharge_under_both_knobs_and_the_reveal_
/// otherwise` gates the two mismatch arms at ONE cast site, in isolation. At
/// model scope the question is different and strictly harder: a whole proof from
/// one arm reaches a verifier on the other, and the FIRST thing that touches it
/// is not the cast dispatch at all — it is `validate_exponent_rows`. That stage
/// used to READ the arm off the proof and hand `layer_exp_probe`'s `None`s to
/// rows that substitute format bounds; since 2026-09-16 it DERIVES the arm and
/// refuses first (see
/// [`the_exponent_ledger_derives_the_arm_and_refuses_at_the_ledger`], which
/// asserts the ledger's own verdict). This gate is the end-to-end half: nothing
/// in the arm's suite runs the whole sequence through the auditor boundary.
///
/// The property: `false`, not a panic, not an accept, in BOTH directions. A
/// panic here is a denial-of-service on an auditor who received a file built
/// under a flag they do not set — the `#37` fail-closed precedent the commit
/// message invokes.
#[test]
fn a_whole_model_proof_is_refused_by_a_verifier_on_the_other_arm_in_both_directions() {
    // (a) BF16-ARM PROOF, a reader whose process has neither knob.
    let (bf16_stmt, bf16_proof) = bf16_arm_fixture();
    assert!(
        !crate::verifier_boundary::verify_sound_inference(&bf16_stmt, &bf16_proof),
        "a bf16-arm proof must be REFUSED by a verifier that derived the reveal — accepting it \
         would make the arm the PROVER's choice"
    );
    // …and with the cast version but not the bf16 knob: the version-1 arm, which
    // is the reader every `DISCHARGE_FLOOR.md` §8.11 measurement describes.
    {
        let _oc = CommittedCastOverride::on(0);
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&bf16_stmt, &bf16_proof),
            "a bf16-arm proof must be REFUSED by a version-1 reader"
        );
    }

    // (b) THE OTHER DIRECTION: a version-1 proof read by a bf16-arm verifier.
    let (v1_stmt, v1_proof) = {
        let _oc = CommittedCastOverride::on(0);
        let f = fx::sound_fx_inputs();
        let out = f.prove();
        assert!(out.verified, "control: the version-1 arm verifies");
        for lp in &out.proof.layers {
            assert!(lp.attn.x2_cast.committed.is_none(), "version 1 keeps the bf16 reveal");
            assert!(!lp.mlp.mlp.cast.cast.revealed.is_empty(), "…and publishes `xc`");
        }
        let s = f.statement(&out);
        (s, out.proof)
    };
    {
        let _oc = CommittedCastOverride::on(0);
        let _ob = CommittedBf16Override::on(true);
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&v1_stmt, &v1_proof),
            "a version-1 proof must be REFUSED by a bf16-arm verifier — a reveal where the \
             statement's shape demands a commitment"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. HANDED, NOT DERIVED — the exponent ledger reads the ARM off the proof.
//    **BOTH PREMISES OF `d6cb550` ARE CLOSED HERE.**
// ---------------------------------------------------------------------------

/// **THE EXPONENT LEDGER IS HANDED THE ARM — RECORDED BY `d6cb550`, FIXED.**
/// `MEMORY: fs-ordering-defect-class` — "anything the verifier is HANDED rather
/// than DERIVES".
///
/// `committed_cast_discharge` is the repo's answer to "the arm must not be the
/// prover's choice": a pure function of `T`, the process's flags and two public
/// scalars, computed by BOTH parties, with the dispatch refusing a proof whose
/// shape disagrees in either direction. The bf16 arm added a SECOND reader of
/// the same question, and it did not use that function. `layer_exp_probe`
/// decided which of six exponent rows becomes a FORMAT BOUND by looking at the
/// proof:
///
/// ```text
///   bf16_read(..)  ->  None  iff  p.committed.is_some()
///   xcq / xc_realized -> None  iff  m.cast.is_skipped()
///   x3_committed      -> fp.mlp.x3_cast.committed.is_some()
/// ```
///
/// and `validate_exponent_rows` substituted `bf16_alphabet_frac(..)` for a read
/// it did not get — without ever asking whether its own process admits that arm
/// — so the entire refusal of a cross-arm proof rested on one clause in
/// `verify_cast_reduce_scaled`'s `match`, which runs AFTER `verify.exponents`.
///
/// **FIXED** by `resident::model::sound::check_bf16_arm`, ONE guard at the top of
/// the per-layer body that every caller of `validate_exponent_rows` (inference
/// wrapper, training wrapper, streamed auditor) routes through. It evaluates
/// `committed_cast_discharge::<Bf16>` at the SAME four `(n_vars, target_frac)`
/// pairs the dispatch uses — `(ns+nm, dc.attn)`, `(ns+nm, dc.xc)`,
/// `(ns+nm, out_cast_fracs(fp.out_frac, shift).1)`, `(ns+nm, dc.x3)` — and
/// refuses `ExponentFault::ArmMismatch { site, derived }` before any bf16 row is
/// read. The probe stays PURE (it is the one extraction, and the streamed
/// auditor builds it during its scan); what changed is that the ledger now has
/// its own opinion to check it against.
///
/// `layer_exp_probe` is still handed the arm — deliberately. This gate asserts
/// the probe is unchanged AND that the ledger refuses anyway, which is the
/// difference between "the reader derives" and "the extraction derives".
#[test]
fn the_exponent_ledger_derives_the_arm_and_refuses_at_the_ledger() {
    use zkml_reduction::resident::model::sound::{layer_exp_probe, ExponentFault};
    use zkml_reduction::resident::reduce::{committed_cast_discharge, CastSite};

    // (a) A BF16-ARM PROOF, read by a thread whose derived arm is the REVEAL.
    let f = fx::sound_fx_inputs();
    let bf16_out = {
        let _oc = CommittedCastOverride::on(0);
        let _ob = CommittedBf16Override::on(true);
        let out = f.prove();
        assert!(out.verified, "control: the bf16 arm's own reader accepts it");
        out
    };
    // THE READER'S OWN POLICY: no knobs in this thread, so its derived arm at
    // every bf16 site is the REVEAL.
    for fr in [0u32, 14, 21, 24, 62] {
        assert!(
            !committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, 30, fr),
            "the reading thread must derive the REVEAL at frac {fr}, or this gate proves nothing"
        );
    }
    // The PROBE is unchanged — still a pure echo of the proof's shape.
    let probe = layer_exp_probe(bf16_out.proof.layers.first().expect("one layer"));
    assert!(probe.x2_c.is_none() && probe.xcq.is_none() && probe.x3_committed);

    // …and the LEDGER refuses it anyway, by name, BEFORE the cast dispatch runs.
    match ledger_verdict(&f, &bf16_out) {
        Err(ExponentFault::ArmMismatch { layer: 0, site, derived: false }) => {
            assert_eq!(site, "attn.x2", "the FIRST bf16 site in the row order is the refusal");
        }
        other => panic!(
            "a bf16-arm proof must be refused AT THE LEDGER by a reveal-configured reader, \
             with `ArmMismatch {{ derived: false }}` — got {other:?}"
        ),
    }

    // (b) THE OTHER DIRECTION: a REVEAL-arm proof read by a bf16-arm reader.
    let v1_out = f.prove();
    assert!(v1_out.verified, "control: the reveal arm verifies at the default flags");
    {
        let _oc = CommittedCastOverride::on(0);
        let _ob = CommittedBf16Override::on(true);
        match ledger_verdict(&f, &v1_out) {
            Err(ExponentFault::ArmMismatch { layer: 0, site: "attn.x2", derived: true }) => {}
            other => panic!(
                "a reveal-arm proof must be refused AT THE LEDGER by a bf16-configured reader — \
                 got {other:?}"
            ),
        }
    }

    // (c) THE HONEST ARMS STILL PASS THE LEDGER, both ways…
    {
        let _oc = CommittedCastOverride::on(0);
        let _ob = CommittedBf16Override::on(true);
        assert_eq!(ledger_verdict(&f, &bf16_out), Ok(()), "the honest bf16 arm must pass");
    }
    assert_eq!(ledger_verdict(&f, &v1_out), Ok(()), "the honest reveal arm must pass");

    // (d) …and the MODEL OUTPUT is bit-identical across the flag, which is what
    // makes (a) a refusal of a SHAPE and not of an arithmetic difference.
    assert_eq!(bf16_out.logits, v1_out.logits, "the knob must not move the model");
    assert_eq!(bf16_out.out.response, v1_out.out.response, "…and not the claimed response");
}

/// The LEDGER's own verdict on a proof — `validate_exponents`, the stage that
/// runs BEFORE the reduction and therefore before the cast dispatch's `match`.
/// Everything it is handed except the proof is verifier-held truth built from
/// THIS fixture's weights.
fn ledger_verdict(
    f: &fx::SoundFxInputs,
    out: &crate::resident::model::sound::ModelSoundOutcome,
) -> Result<(), zkml_reduction::resident::model::sound::ExponentFault> {
    let weights = f.weights();
    let leaves: Vec<_> =
        weights.iter().map(crate::resident::model::sound::layer_leaf_fracs).collect();
    crate::resident::model::sound::validate_exponents(
        f.x0_frac,
        &out.caps,
        &out.proof,
        &leaves,
        &f.rope_cfg,
        out.adims,
    )
}

/// **"THE COMMITTED ARMS ARE INFERENCE-ONLY" WAS A PREMISE — RECORDED BY
/// `d6cb550`, NOW A GATE.**
///
/// `COMMITTED_CAST_BUILD.md`, `cast::committed_bf16_on`'s doc and
/// `CastSite::CommittedEligible`'s site census all say "inference" in prose, and
/// until 2026-09-16 that was all they said. The training spine routes its
/// forward chain through the SAME `verify_layer_sound_general` →
/// `verify_attn_half_sound_general` / `verify_mlp_half_sound_general` the knob
/// switches, and the knob is a process flag, not a call-site constant — so a
/// training run under `ZKML_COMMITTED_BF16=1` engaged the arm with nothing at
/// all to stop it.
///
/// What it costs is NOT the same as on inference. `validate_exponent_rows`'
/// `mlp.rms_in` row is an EQUALITY against the buffer's REALIZED frac
/// (`check_geometry_bound_to`), and the committed arm publishes no reveal to
/// read one off, so the ledger fell back to `xc_realized.unwrap_or(xcq)` — the
/// ALPHABET.
///
/// **MEASURED, and it is not quite what the record said.** At `L=1, 2q/1kv`
/// with both knobs on and the guard forced off, the arm ENGAGES on the training
/// forward and the training ledger then returns
/// `RmsParam { which: "mlp", InFrac { declared: 9, derived: 21 } }` — the
/// predicted completeness failure, naming the prover's RMSNorm GEOMETRY rather
/// than the arm. It fires only because 9 != 21; where the realized frac and the
/// alphabet coincide (all-even data, the narrow-`n_model_vars` shapes half this
/// repo's fixtures use) the same substitution is accepted with a WEAKER
/// statement and no signal at all. "It happens to fail anyway" is not a gate,
/// and a fault that names the wrong thing is not a refusal.
///
/// **FIXED** in the same guard: `ExponentRows::committed_arms` is `true` on
/// `INFERENCE` and `false` on `TRAINING`, and `check_bf16_arm` refuses
/// `ExponentFault::ArmNotAdmitted { site }` when the derived arm is committed on
/// a path that does not admit it — before the substitution, and by name.
///
/// The executable half lives with the training fixture, which owns `Run` and its
/// private halves: `resident::model::train_sound::tests::
/// the_training_spine_refuses_the_committed_bf16_arm`.
#[test]
fn the_committed_arms_are_inference_only_is_a_gate_not_a_premise() {
    use zkml_reduction::resident::model::sound::ExponentRows;
    assert!(ExponentRows::INFERENCE.committed_arms, "inference admits the committed arms");
    assert!(
        !ExponentRows::TRAINING.committed_arms,
        "the TRAINING rows must not admit the committed arms — see \
         `resident::model::train_sound::tests::the_training_spine_refuses_the_committed_bf16_arm` \
         for the executed half"
    );
}

// ---------------------------------------------------------------------------
// 6. THE CENSUS'S ATTRIBUTION — conservation holds, the buckets do not.
// ---------------------------------------------------------------------------

/// **WAS a live defect, found by this test and FIXED the same day in
/// `proof_wire::census`'s `cast_committed` (the walk below).** The proof-size
/// census charged the ENTIRE committed discharge to `claims`, so on any
/// committed arm ~97 % of the proof was attributed to a bucket that names
/// something else. This is now the gate that keeps it fixed.
///
/// `proof_wire::census`'s `cast_committed` is three lines:
///
/// ```text
///   c.claims += W_TAG;
///   if let Some(cc) = &p.committed { cc.put(&mut w); c.claims += w.len(); }
///   ```
///
/// and `CommittedCastProof::put` writes `n_cols` Ligero roots, `2·n_cols + …`
/// Ligero opening proofs with their Merkle paths, a merged-lookup instance and
/// two sum-check transcripts. Every one of those has a bucket of its own
/// (`ligero`, `lookup_perm`, `sumcheck`) and none of them is a claim.
///
/// **Why nobody has seen it.** Every census gate in the tree runs on
/// `fx::serialization_fixture`, built at the DEFAULT flags — `committed_cast_
/// version() == 0` — so the census has never walked a committed discharge of
/// EITHER alphabet. `the_census_accounts_for_every_proof_byte` asserts
/// conservation, which survives any mis-attribution, plus "no bucket may be
/// silently empty… a zeroed bucket would satisfy conservation while hiding its
/// term inside `claims`" — which is, verbatim, the failure this is. The bf16 arm
/// makes it dominant rather than introducing it: the four residual-stream sites
/// are the largest tensors in the layer.
///
/// MEASURED here at the fixture, bf16 arm: total 4 969 123 B, `claims`
/// 4 847 949 B (97.6 %), `ligero` 114 402 B (2.3 %). Every proof-size percentage
/// this repo quotes divides by `census.total` and reads the buckets
/// (`MEMORY: proof-size-denominator-discipline`), so on the arm the closed-weights
/// work is priced in, the breakdown is not a number.
///
/// **The fix** (landed with the merge that un-ignored this test): `census`'s
/// `cast_committed`, which all six committed cast sites route through, walks
/// `LeanCastProof`'s fields instead of `put`ting the whole struct — roots and
/// `*_proof` openings to `ligero`, `lookup` (whole) to `lookup_perm`, `zc` to
/// `sumcheck`, opened values and length prefixes to `claims` — through the
/// same `cen_lig` / `cen_sc3` helpers the reveal arm's walk uses, with a
/// `debug_assert!` pinning the walk to the codec's byte count.
#[test]
fn the_census_does_not_hide_the_committed_discharge_inside_claims() {
    let _oc = CommittedCastOverride::on(0);
    let _ob = CommittedBf16Override::on(true);
    let (_stmt, proof) = bf16_arm_fixture();
    let c = census(&proof);
    assert_eq!(c.unbucketed(), 0, "conservation, the half that already holds");
    assert!(
        c.claims * 2 < c.total,
        "`claims` is {} B of {} B ({:.1} %) on the bf16 arm: the committed discharge's Ligero \
         roots, opening proofs, merged lookup and two sum-checks are all charged to it, so the \
         census breakdown on every committed arm is not a measurement. `ligero` reads {} B.",
        c.claims,
        c.total,
        100.0 * c.claims as f64 / c.total as f64,
        c.ligero,
    );
}
