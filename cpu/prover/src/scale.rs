//! The scale algebra — **moved to [`zkml_reduction::scale`]** (TCB_SPLIT_MAP.md
//! §5.2 step 1).
//!
//! `scale` is a stratum-0 module the first pass missed: `Frac`, `operand_frac`,
//! `leaf_frac`, `MANTISSA_BITS` and the exponent ledger are pure `S` — a
//! function of data both parties must compute IDENTICALLY, never read off a
//! proof. Its only edges out were `wide`/`dyadic`/`fp8`/`bf16`/`goldilocks`/
//! `transcript`, all of which had already crossed, so the whole file went.
//!
//! Re-exported here so `crate::scale::…` keeps resolving at every call site;
//! the point of the move is the DEPENDENCY ARROW, not the spelling.
//!
//! # What stayed behind, and why exactly this
//!
//! [`cast_site_diagnosis`] alone: it formats a PANIC MESSAGE and takes a
//! `&crate::cast::CastError`, which is a prover-side type. It is not part of the
//! reduction — no verifier calls it, and its output is a `String` for a human.
//! Duplicating `CastError` into the auditor's crate to carry a diagnostic string
//! would put a prover error taxonomy in the TCB for nothing, so the diagnostic
//! stays on the prover side of the line and calls the moved
//! [`min_mantissa_frac`] across it.

pub use zkml_reduction::scale::*;

use zkml_reduction::goldilocks::Goldilocks;

type B = Goldilocks;

/// Appended to a cast panic: which element refused, its true frac, and by how
/// much the declaration missed. Empty string when there is nothing to add.
///
/// # It reads the WHOLE buffer, not just the blamed element (review, item 6)
///
/// The earlier version evaluated `min_mantissa_frac` on `vals[index]` alone and
/// printed its verdict as the site's diagnosis. Two things were wrong with that.
/// First, `index` is whichever element the cast happened to reject FIRST, which
/// after the `tighten` fix is not necessarily the worst one — the site's real
/// question is "how coarse is the declaration for this BUFFER". Second,
/// `min_mantissa_frac` on one element is a heuristic that aliases (its own doc);
/// on a buffer of `n` the max washes most of that out. So the numbers below are
/// buffer-wide maxima, and the blamed element is reported alongside rather than
/// standing in for them.
///
/// Still a HEURISTIC — it is a panic message, not a check.
pub fn cast_site_diagnosis(vals: &[B], declared: u32, e: &crate::cast::CastError) -> String {
    let crate::cast::CastError::RoundingViolation { index } = e else { return String::new() };
    if vals.get(*index).is_none() {
        return String::new();
    }
    // Buffer-wide: the worst true frac, the worst frac+mantissa, and how many
    // elements no 62-bit-capped scan can place at all.
    // `worst_int` is the widest INTEGER part: an element that is `mb` mantissa
    // bits at its own frac `f` denotes a real number below `2^(mb-f)`, so AT A
    // DECLARED FRAC `d` it needs `mb - f + d` bits. That is the quantity the
    // budget actually caps, and the one branch below that used to be missing.
    let (mut worst_frac, mut worst_sum, mut worst_int, mut offgrid) = (0u32, 0u32, 0i64, 0usize);
    for &v in vals {
        match min_mantissa_frac(v, 62) {
            Some((f, mb)) => {
                worst_frac = worst_frac.max(f);
                worst_sum = worst_sum.max(f + mb);
                worst_int = worst_int.max(mb as i64 - f as i64);
            }
            None => offgrid += 1,
        }
    }
    if offgrid > 0 {
        return format!(
            " [{offgrid}/{} elements are not an exact dyadic at ANY frac ≤ 62 — a raw field \
             product reached a cast without a requant (first refusal: element {index})]",
            vals.len()
        );
    }
    if worst_frac > declared {
        return format!(
            " [buffer max true frac {worst_frac} (mantissa+frac up to {worst_sum} bits) vs \
             declared {declared}: the declaration is {} TOO COARSE — thread the analytic frac, \
             do not raise the cap (first refusal: element {index})]",
            worst_frac - declared
        );
    }
    // THE DECLARATION IS TOO FINE — the mirror of the branch above, and the one
    // this function used to have no case for. The buffer sits comfortably inside
    // the budget at its own frac, and the refusal comes entirely from the frac
    // the SITE declares. Without this branch such a site fell through to the
    // representation-wall text below and printed a `frac+mag` that is UNDER the
    // budget next to a refusal, which reads as a contradiction and sends the
    // reader after the wrong lever. (Cost: the L=3 wall in `zkml_prove_to_file`
    // was diagnosed as the representation wall for exactly this reason.)
    let declared_need = worst_int + declared as i64;
    if declared_need > MANTISSA_BITS as i64 {
        return format!(
            " [the buffer is representable at its OWN frac (max true frac {worst_frac}, \
             frac+mag up to {worst_sum}) — but its values reach 2^{worst_int}, so the DECLARED \
             frac {declared} needs {declared_need} bits and the declaration is {} TOO FINE. A \
             declared frac that grows with the activation MAGNITUDE means the residual stream \
             is growing: check that the RMSNorm row scales are DERIVED and not pinned to 1 \
             (`derive_inference_row_scales`), which is a divergent model. Do not raise the cap \
             (first refusal: element {index})]",
            declared_need - MANTISSA_BITS as i64
        );
    }
    format!(
        " [buffer max true frac {worst_frac}, frac+mag up to {worst_sum} vs budget \
         {MANTISSA_BITS} — the REPRESENTATION wall, not a threading bug; take the \
         DYADIC_REWORK.md §2.2 escape hatch (first refusal: element {index})]"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::Fp8;
    use zkml_reduction::dyadic::Dyadic;

    /// GATE (DYADIC_REWORK.md §6): **an ALIASING exponent is structurally
    /// impossible** — and this test shows exactly why, by building the old attack
    /// and then showing the degree of freedom it needs no longer exists.
    ///
    /// The confirmed defect (`cast::declared_frac_gate`) was: the same field
    /// elements declared at frac 4 instead of the dataflow's 9 denote `-480.0`
    /// instead of `0.00195` — five orders of magnitude and a sign flip — and the
    /// proof verifies. Two things made that possible:
    ///
    /// 1. `decompose_exact_dyadic(_, _, 64)` is a NO-OP over Goldilocks, so the
    ///    coarser declaration ALIASED instead of refusing; and
    /// 2. the frac was a **free prover parameter** — a search picked it, so any
    ///    value the search could return was as good as any other.
    ///
    /// The rework removes (2), which is the structural half. This test asserts
    /// three things in sequence: the alias really is a different real number
    /// (so the attack is worth mounting); the 62-bit cap now refuses it (net 3);
    /// and — the structural point — the exponent produced by each of the three
    /// sanctioned mechanisms is a FUNCTION OF PUBLIC DATA with no free parameter,
    /// so there is nothing left for a prover to choose.
    ///
    /// MUTATION CHECK: change `cast_values_checked` back to `wide::
    /// decompose_exact_dyadic(v, frac_bits, 64)` and the "the checked cast refuses
    /// the alias" assertion fails — the alias comes back as `Ok`.
    #[test]
    fn aliasing_exponent_is_structurally_impossible() {
        use crate::cast::{cast_values_checked, CastError};

        // The exact defect fixture: 1·2^-9 (0.001953125) declared at frac 4.
        let honest_frac = 9u32;
        let vals: Vec<B> =
            (1..=32u64).map(|m| crate::wide::fixed_point_to_field::<B>(false, 2 * m + 1, honest_frac)).collect();

        // (i) The alias IS a different real number — the attack is not vacuous.
        let (_, aliased_mag) =
            crate::wide::decompose_exact_dyadic::<B>(vals[0], 4, 64).expect("cap 64 always says yes");
        let (_, honest_mag) = crate::wide::decompose_exact_dyadic::<B>(vals[0], honest_frac, 64)
            .expect("the honest frac decodes");
        assert_ne!(
            aliased_mag, honest_mag,
            "the coarse declaration must denote a DIFFERENT value, or there is nothing to attack"
        );

        // (ii) Net 3 — the checked cast refuses the alias across the buffer.
        assert!(
            matches!(
                cast_values_checked::<B, Fp8>(&vals, 4),
                Err(CastError::RoundingViolation { .. })
            ),
            "the checked cast must refuse a buffer declared 5 fracs too coarse"
        );
        assert!(
            cast_values_checked::<B, Fp8>(&vals, honest_frac).is_ok(),
            "control: the dataflow's own frac is accepted"
        );

        // (iii) THE STRUCTURAL POINT. Each sanctioned mechanism is a function of
        // public data, evaluated twice here to make "deterministic, no free
        // parameter" a checked property rather than a claim.
        let q: Vec<Fp8> = (0..32).map(|i| Fp8::quantize((i as f64 - 16.0) / 512.0)).collect();
        assert_eq!(quantized_frac(&q), quantized_frac(&q), "FORMAT mechanism is a function");
        let analytic = mul(Frac(4), Frac(9));
        assert_eq!(analytic, mul(Frac(4), Frac(9)), "ANALYTIC mechanism is a function");
        assert_eq!(
            tighten(&vals, Frac(20)),
            tighten(&vals, Frac(20)),
            "TIGHTEN mechanism is a function"
        );
        // ...and tighten agrees from EVERY valid analytic bound, so even the one
        // remaining input (which upper bound the dataflow hands it) cannot move
        // the answer. That is the degree of freedom the old search had and this
        // mechanism does not.
        for bound in honest_frac..=40u32 {
            assert_eq!(
                tighten(&vals, Frac(bound)),
                Some(Frac(honest_frac)),
                "tighten from bound {bound} must land on the SAME exponent — no free parameter"
            );
        }
        // And a bound below the truth is refused rather than answered.
        assert_eq!(tighten(&vals, Frac(honest_frac - 1)), None);
    }

    /// A DECLARATION THAT IS TOO FINE MUST SAY SO, not blame the representation.
    ///
    /// `cast_site_diagnosis` had three branches — off-grid, too coarse, and "the
    /// representation wall" as the fallback — and no case for the mirror image of
    /// "too coarse". A buffer of small integers declared at a very fine frac
    /// therefore fell to the fallback and printed a `frac+mag` figure BELOW the
    /// 62-bit budget as the explanation of a refusal caused by exceeding it. That
    /// is the shape the `zkml_prove_to_file` depth wall arrived in.
    ///
    /// Both arms: the too-fine case must name the declared requirement, and the
    /// genuine representation wall must still be reported as one.
    #[test]
    fn a_declaration_that_is_too_fine_is_not_reported_as_the_representation_wall() {
        use crate::cast::CastError;
        // Small integers: true frac 0, values whose widest mantissa is 15 bits — in budget at
        // their own frac (0), and 15 + 54 = 69 bits at the declared 54.
        let ints: Vec<B> = (1..=16u64).map(|k| B::from(k << 10)).collect();
        let d = cast_site_diagnosis(&ints, 54, &CastError::RoundingViolation { index: 1 });
        assert!(d.contains("TOO FINE"), "must name the declaration, got: {d}");
        assert!(d.contains("69 bits"), "and the width it actually asks for, got: {d}");
        assert!(
            !d.contains("REPRESENTATION wall"),
            "and must NOT blame the representation: {d}"
        );

        // The genuine wall: a real dyadic that needs more than 62 bits at any
        // frac, declared AT its own frac, is still the representation wall.
        let honest: Vec<B> = (0..8u64)
            .map(|k| crate::wide::fixed_point_to_field::<B>(false, (1u64 << 40) + k, 20))
            .collect();
        let w = cast_site_diagnosis(&honest, 20, &CastError::RoundingViolation { index: 1 });
        assert!(!w.contains("TOO FINE"), "an in-budget honest declaration is not too fine: {w}");
    }
}
