//! Wide-precision softmax exp via digit decomposition -- for attention
//! scores that are exact wide dyadics (outputs of the exact-in-field
//! FP8 matmul), whose alphabet is far too large for the 256-entry FP8
//! exp table in `lookup.rs`.
//!
//! Uses softmax's shift invariance: softmax(s) = softmax(s - max(s)),
//! so only exp(-delta) for non-negative deltas is ever needed. Each
//! delta's integer form is decomposed into `num_digits` base-2^digit_bits
//! digits, and since exp(a + b) = exp(a) * exp(b):
//!     exp(-delta) = prod_j T_j[digit_j],
//! with T_j a small per-digit-position table (2^digit_bits entries),
//! entries quantized to `out_frac_bits` fixed-point.
//!
//! Trust structure (this prototype's declared non-hiding scope):
//! - digits and s_max are REVEALED; the cryptographic content is binding
//!   them to the *committed* scores via a beta-binding on the
//!   homomorphically-derived delta commitment (deferred into the
//!   caller's `reduce::BindingBatch` -- one stacked binding per width
//!   group instead of one per softmax row).
//! - digit range checks prove every delta >= 0 (a negative delta wraps
//!   mod p to a huge value that cannot be recomposed from
//!   num_digits * digit_bits << 254 bits), i.e. s_max is an upper bound.
//! - one all-zero digit row proves s_max is attained by a committed
//!   score, so it is exactly the max.
//! - given bound digits, exp/softmax outputs are recomputed identically
//!   by both sides from the public tables: no further proof needed, and
//!   the resulting probabilities are public field values consumable
//!   downstream via the verifier-recommits pattern (as with mlp.rs's Y).
//!
//! Spec approximation (documented, deterministic, identical for both
//! sides): table entries are fixed-point roundings of exp(); deltas
//! large enough that exp underflows the table get probability exactly 0.

use crate::pcs::{MatrixCommitment, PcsParams};
use crate::reduce::{self, BindingBatch};
use crate::transcript::Transcript;
use crate::wide;
use ark_ec::CurveGroup;
use ark_ff::{Field, One, PrimeField};

// **The SPECIFICATION half of this module lives in `zkml_reduction::wide_exp`**
// (TCB_SPLIT_MAP.md §5.2 step 2b): `WideExpConfig` + its Fiat-Shamir `absorb`,
// `WIDE_EXP_CFG_TAG`, `WideExpTables` + `matches_spec` + the digit evaluators,
// and `score_digits`. These are not a prover/verifier split — they are the
// DEFINITION of the exponential being proven, and `matches_spec` is the
// verifier obligation that closes the constant-table forgery in which a proven
// LM-head softmax was exactly uniform regardless of the logits.
// Re-exported, so every call site is unchanged and no transcript byte moves.
pub use zkml_reduction::wide_exp::*;
#[derive(Clone, Debug)]
pub struct WideExpProof<F: PrimeField> {
    pub s_max: F,
    /// digits[i][j] = j-th digit of (s_max - scores[i]) * 2^frac_bits.
    pub digits: Vec<Vec<u64>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum WideExpError {
    DigitOutOfRange,
    MaxNotAttained,
    ZeroDenominator,
    /// RT7: the caller-supplied digit tables are not `WideExpTables::new(cfg)`.
    TablesDoNotMatchConfig,
}

/// Derives the delta-vector commitment from the scores commitment:
/// delta_i = s_max - s_i = -(s_i - s_max).
fn delta_commitment<G: CurveGroup>(
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    s_max: G::ScalarField,
) -> MatrixCommitment<G> {
    let shifted = reduce::shift_commitment_by_constant(scores_commitment, scores_params, s_max);
    reduce::scale_commitment(&shifted, -G::ScalarField::one())
}

/// The digit reveal used to be one heap `Vec<u8>` and one Sha256 `update` per
/// ROW. `absorb_records` stages the identical concatenation into one reused
/// buffer -- BIT-IDENTICAL, since Sha256 streams.
///
/// The TABLES go in FIRST -- the config AND a digest of the digit tables (see
/// [`WideExpTables::absorb`]): they are the statement the reveal is a witness
/// for, so they must precede both the reveal and the beta-binding challenge the
/// caller's `BindingBatch` squeezes afterwards.
fn absorb_revealed<F: PrimeField>(
    transcript: &mut Transcript,
    tables: &WideExpTables<F>,
    s_max: &F,
    digits: &[Vec<u64>],
) {
    tables.absorb(transcript);
    transcript.absorb_field_element(s_max);
    let Some(first) = digits.first() else { return };
    let per_row = first.len();
    assert!(digits.iter().all(|r| r.len() == per_row), "digit rows must be uniform");
    transcript.absorb_records(digits, 8 * per_row, |row: &Vec<u64>, out| {
        for (d, o) in row.iter().zip(out.chunks_exact_mut(8)) {
            o.copy_from_slice(&d.to_le_bytes());
        }
    });
}

/// Returns (probabilities, proof). Probabilities are the exact field
/// values e_i / sum(e), public by construction (they derive from
/// revealed digits); the vector sums to exactly 1 in the field.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    scores: &[F],
    n_vars: usize,
    tables: &WideExpTables<F>,
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<F, G>,
) -> (Vec<F>, WideExpProof<F>) {
    assert_eq!(scores.len(), 1usize << n_vars);
    let cfg = tables.cfg;
    let (s_max, digits) = score_digits(scores, &cfg);

    // Bind revealed data, then bind the delta vector to the commitment
    // (deferred: pushed into the caller's batch).
    absorb_revealed(transcript, tables, &s_max, &digits);
    let deltas_field: Vec<F> = scores.iter().map(|s| s_max - *s).collect();
    let delta_comm = delta_commitment(scores_commitment, scores_params, s_max);
    binds.push(transcript, &delta_comm, scores_params, &deltas_field);

    // Public recomputation of the softmax outputs.
    let exps: Vec<F> = digits.iter().map(|row| tables.exp_from_digits(row)).collect();
    let denom: F = exps.iter().sum();
    let denom_inv = denom.inverse().expect("denominator nonzero: the max row has all-zero digits");
    let probs: Vec<F> = exps.iter().map(|e| *e * denom_inv).collect();

    (probs, WideExpProof { s_max, digits })
}

/// Returns the (public) probability vector on success; the caller feeds
/// it to the downstream attention-weights matmul, recommitting to it
/// itself (same pattern as the public output in mlp::verify).
pub fn verify<G: CurveGroup>(
    scores_commitment: &MatrixCommitment<G>,
    scores_params: &PcsParams<G>,
    n_vars: usize,
    tables: &WideExpTables<G::ScalarField>,
    transcript: &mut Transcript,
    binds: &mut BindingBatch<G::ScalarField, G>,
    proof: &WideExpProof<G::ScalarField>,
) -> Result<Vec<G::ScalarField>, WideExpError> {
    let cfg = tables.cfg;
    // RT7 (2026-08-03): the digit TABLES are a caller-supplied parameter and only
    // `cfg` enters the transcript — recompute or refuse (see `matches_spec`).
    if !tables.matches_spec() {
        return Err(WideExpError::TablesDoNotMatchConfig);
    }
    let n = 1usize << n_vars;
    if proof.digits.len() != n {
        return Err(WideExpError::DigitOutOfRange);
    }

    // 1. Range checks on revealed digits (proves all deltas >= 0).
    for row in &proof.digits {
        if row.len() != cfg.num_digits as usize {
            return Err(WideExpError::DigitOutOfRange);
        }
        if row.iter().any(|d| *d >= (1u64 << cfg.digit_bits)) {
            return Err(WideExpError::DigitOutOfRange);
        }
    }

    // 2. Max attained: some committed score equals s_max exactly.
    if !proof.digits.iter().any(|row| row.iter().all(|d| *d == 0)) {
        return Err(WideExpError::MaxNotAttained);
    }

    // 3. Bind digit recompositions to the committed scores (deferred:
    // the expected deltas are pushed into the caller's batch).
    absorb_revealed(transcript, tables, &proof.s_max, &proof.digits);
    let delta_comm = delta_commitment(scores_commitment, scores_params, proof.s_max);
    let inv_scale = G::ScalarField::from(2u64)
        .pow([cfg.frac_bits as u64])
        .inverse()
        .expect("2^frac_bits invertible");
    let expected_deltas: Vec<G::ScalarField> = proof
        .digits
        .iter()
        .map(|row| {
            let recomposed = wide::recompose_digits(row, cfg.digit_bits as usize);
            G::ScalarField::from(recomposed) * inv_scale
        })
        .collect();
    binds.push_expected(transcript, &delta_comm, scores_params, &expected_deltas);

    // 4. Public recomputation of exp/softmax from the now-bound digits.
    let exps: Vec<G::ScalarField> = proof.digits.iter().map(|row| tables.exp_from_digits(row)).collect();
    let denom: G::ScalarField = exps.iter().sum();
    let denom_inv = denom.inverse().ok_or(WideExpError::ZeroDenominator)?;
    Ok(exps.iter().map(|e| *e * denom_inv).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::{self, setup};
    use ark_bn254::{Fr, G1Projective};
    use ark_std::test_rng;

    const CFG: WideExpConfig = WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 };

    /// Scores as exact dyadics at frac_bits=16, mimicking exact-matmul
    /// outputs: value_i = raw_i / 2^16 for signed integer raw_i.
    fn fixture() -> (Vec<Fr>, Vec<f64>, usize) {
        // Realistic attention-logit-ish spread, including negatives.
        let raw: [i64; 4] = [91_022, -13_500, 45_871, 91_022 - 65_536];
        let scores: Vec<Fr> = raw
            .iter()
            .map(|m| {
                if *m >= 0 {
                    wide::fixed_point_to_field(false, *m as u64, CFG.frac_bits)
                } else {
                    wide::fixed_point_to_field(true, (-*m) as u64, CFG.frac_bits)
                }
            })
            .collect();
        let reals: Vec<f64> = raw.iter().map(|m| *m as f64 / 2f64.powi(CFG.frac_bits as i32)).collect();
        (scores, reals, 2)
    }

    struct Setup {
        scores: Vec<Fr>,
        reals: Vec<f64>,
        n_vars: usize,
        tables: WideExpTables<Fr>,
        params: PcsParams<G1Projective>,
        commitment: MatrixCommitment<G1Projective>,
    }

    fn build() -> Setup {
        let (scores, reals, n_vars) = fixture();
        let tables = WideExpTables::<Fr>::new(CFG);
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &scores, 0, n_vars);
        Setup { scores, reals, n_vars, tables, params, commitment }
    }

    #[test]
    fn honest_wide_softmax_verifies_and_matches_f64_softmax() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"wide-exp-test");
        let mut pb = BindingBatch::new();
        let (probs, proof) =
            prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
        let binding_proofs = pb.finalize_prove(&mut prover_transcript);

        // Field probabilities sum to exactly one.
        let sum: Fr = probs.iter().sum();
        assert_eq!(sum, Fr::from(1u64));

        let mut verifier_transcript = Transcript::new(b"wide-exp-test");
        let mut vb = BindingBatch::new();
        let result =
            verify(&s.commitment, &s.params, s.n_vars, &s.tables, &mut verifier_transcript, &mut vb, &proof);
        assert!(result.is_ok(), "{result:?}");
        assert!(vb.finalize_verify(&mut verifier_transcript, &binding_proofs).is_ok());
        assert_eq!(result.unwrap(), probs, "verifier must recompute the identical public probabilities");

        // Cross-check against an independent f64 softmax. The field
        // probabilities are exact rationals e_i/E; compare via the
        // revealed digits' integer exps (u128) to avoid field-to-float.
        let exps_int: Vec<f64> = proof
            .digits
            .iter()
            .map(|row| {
                row.iter().enumerate().fold(1f64, |acc, (j, d)| {
                    let scale = 2f64.powi(j as i32 * CFG.digit_bits as i32 - CFG.frac_bits as i32);
                    acc * (-(*d as f64) * scale).exp()
                })
            })
            .collect();
        let denom: f64 = exps_int.iter().sum();
        let max_real = s.reals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let reference: Vec<f64> = {
            let e: Vec<f64> = s.reals.iter().map(|r| (r - max_real).exp()).collect();
            let d: f64 = e.iter().sum();
            e.iter().map(|x| x / d).collect()
        };
        for (ours, theirs) in exps_int.iter().map(|e| e / denom).zip(reference.iter()) {
            assert!((ours - theirs).abs() < 1e-6, "softmax mismatch: {ours} vs {theirs}");
        }
    }

    #[test]
    fn tampered_digit_is_rejected_by_binding() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"wide-exp-test");
        let mut pb = BindingBatch::new();
        let (_probs, mut proof) =
            prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
        let binding_proofs = pb.finalize_prove(&mut prover_transcript);
        // Tamper a digit of a non-max row (keep it in range so only the
        // binding, not the cheap range check, can catch it).
        proof.digits[1][0] ^= 1;

        let mut verifier_transcript = Transcript::new(b"wide-exp-test");
        let mut vb = BindingBatch::new();
        let result =
            verify(&s.commitment, &s.params, s.n_vars, &s.tables, &mut verifier_transcript, &mut vb, &proof);
        assert!(result.is_ok(), "local checks pass; the binding is deferred");
        let result = vb.finalize_verify(&mut verifier_transcript, &binding_proofs);
        assert!(result.is_err(), "tampered digit must be rejected at finalize");
    }

    #[test]
    fn forged_smax_above_true_max_is_rejected() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"wide-exp-test");
        let mut pb = BindingBatch::new();
        let (_probs, mut proof) =
            prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
        let _ = pb.finalize_prove(&mut prover_transcript);
        // Claim a larger max and shift every digit row accordingly so the
        // recompositions stay consistent with the new claim -- the "max
        // attained" check must catch that no row is all-zero any more.
        let bump = 1u64; // +1 ulp at frac_bits
        proof.s_max += wide::fixed_point_to_field::<Fr>(false, bump, CFG.frac_bits);
        for row in proof.digits.iter_mut() {
            let m = wide::recompose_digits(row, CFG.digit_bits as usize) + bump;
            *row = wide::decompose_digits(
                m,
                (CFG.num_digits * CFG.digit_bits) as usize,
                CFG.digit_bits as usize,
            );
        }

        let mut verifier_transcript = Transcript::new(b"wide-exp-test");
        let mut vb = BindingBatch::new();
        let result =
            verify(&s.commitment, &s.params, s.n_vars, &s.tables, &mut verifier_transcript, &mut vb, &proof);
        assert_eq!(result, Err(WideExpError::MaxNotAttained));
    }

    // ── The config must be in the transcript (M0_REVIEW claim 6) ───────────
    //
    // `tables` is a CALLER-SUPPLIED object on both sides, so nothing in this
    // module ever forced the verifier's `cfg` to be the prover's. See
    // [`WideExpConfig::absorb`] for why that is a statement-level hole rather
    // than a hygiene issue.

    fn cfg_mutations() -> Vec<(&'static str, WideExpConfig)> {
        vec![
            ("digit_bits", WideExpConfig { digit_bits: CFG.digit_bits - 4, ..CFG }),
            ("num_digits", WideExpConfig { num_digits: CFG.num_digits - 1, ..CFG }),
            ("frac_bits", WideExpConfig { frac_bits: CFG.frac_bits + 4, ..CFG }),
            ("out_frac_bits", WideExpConfig { out_frac_bits: CFG.out_frac_bits - 1, ..CFG }),
        ]
    }

    /// Every field of the config must move the next Fiat-Shamir challenge — the
    /// beta the caller's `BindingBatch` squeezes right after this reveal. Without
    /// `WideExpConfig::absorb` all four assertions fail (the transcripts are
    /// bit-identical).
    #[test]
    fn wide_exp_cfg_is_bound_to_the_transcript() {
        let (scores, _reals, n_vars) = fixture();
        let (s_max, digits) = score_digits::<Fr>(&scores, &CFG);
        let _ = n_vars;
        let beta_after = |cfg: &WideExpConfig| {
            let mut t = Transcript::new(b"wide-exp-cfg");
            absorb_revealed(&mut t, &WideExpTables::<Fr>::new(*cfg), &s_max, &digits);
            t.challenge_field_element::<Fr>()
        };
        let base = beta_after(&CFG);
        for (name, bad) in cfg_mutations() {
            assert_ne!(
                base,
                beta_after(&bad),
                "the wide-exp reveal does not bind cfg.{name}: the same digits under a different \
                 config leave the transcript bit-identical"
            );
        }
    }

    /// End-to-end: a verifier handed a config the prover did not use must not
    /// accept. `out_frac_bits` is the mutation-sensitive arm — it changes only the
    /// public exp TABLE, which this family never binds (the deltas, and hence the
    /// beta-binding, are identical), so before the config absorb the swap was
    /// accepted with near-identical probabilities and a valid binding.
    #[test]
    fn wide_exp_cfg_swap_is_rejected_by_the_binding() {
        let s = build();
        for (name, bad) in cfg_mutations() {
            let mut prover_transcript = Transcript::new(b"wide-exp-test");
            let mut pb = BindingBatch::new();
            let (_probs, proof) =
                prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
            let binding_proofs = pb.finalize_prove(&mut prover_transcript);

            let bad_tables = WideExpTables::<Fr>::new(bad);
            let mut verifier_transcript = Transcript::new(b"wide-exp-test");
            let mut vb = BindingBatch::new();
            let local =
                verify(&s.commitment, &s.params, s.n_vars, &bad_tables, &mut verifier_transcript, &mut vb, &proof);
            if local.is_err() {
                continue; // rejected by a local (shape/range) check
            }
            assert!(
                vb.finalize_verify(&mut verifier_transcript, &binding_proofs).is_err(),
                "a verifier handed a config differing in {name} accepted the proof outright"
            );
        }
    }

    /// RT7 (2026-08-03): forged digit-table CONTENTS under an HONEST `cfg`.
    ///
    /// `cfg_swap` above only covers a different cfg — the transcript notices
    /// that. Here the cfg is untouched (so the transcript is byte-identical and
    /// the delta binding is unaffected: the deltas do not depend on the tables at
    /// all) and only the table entries move. Over the curve family the whole
    /// returned probability vector is `exp_from_digits`-derived, so accepting
    /// these means accepting an arbitrary attention weight distribution.
    #[test]
    fn forged_digit_table_contents_are_refused() {
        let s = build();
        assert!(s.tables.matches_spec(), "the honest tables ARE the cfg's spec");
        let mut prover_transcript = Transcript::new(b"wide-exp-test");
        let mut pb = BindingBatch::new();
        let (_probs, proof) =
            prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
        let _ = pb.finalize_prove(&mut prover_transcript);

        let sync = |t: &mut WideExpTables<Fr>| {
            t.tables = t.int_tables.iter().map(|r| r.iter().map(|&e| Fr::from(e)).collect()).collect();
        };
        let one = 1u64 << s.tables.cfg.out_frac_bits;
        let mut flat = s.tables.clone();
        flat.int_tables.iter_mut().for_each(|t| t.iter_mut().for_each(|e| *e = one));
        sync(&mut flat);
        let mut anti = s.tables.clone();
        anti.int_tables[0].reverse();
        sync(&mut anti);
        let mut nudge = s.tables.clone();
        nudge.int_tables[0][1] += 1;
        sync(&mut nudge);
        let mut desync = s.tables.clone(); // int_tables honest, field mirror moved
        desync.tables[0][1] += Fr::from(1u64);

        for (name, bad) in
            [("uniform-exp1", flat), ("digit0-reversed", anti), ("one-ulp", nudge), ("field-mirror-desync", desync)]
        {
            assert_eq!(bad.cfg, s.tables.cfg, "{name}: cfg untouched");
            let mut vt = Transcript::new(b"wide-exp-test");
            let mut vb = BindingBatch::new();
            assert!(
                matches!(
                    verify(&s.commitment, &s.params, s.n_vars, &bad, &mut vt, &mut vb, &proof),
                    Err(WideExpError::TablesDoNotMatchConfig)
                ),
                "{name}: forged digit-table CONTENTS accepted under an honest cfg"
            );
        }
    }

    // ── GPU-residency gate: the kernel-shaped exp recombine ────────────────
    //
    // The device kernel (`cuda/wide_exp.cu`, FFI `wide_exp_fixed_gpu`) runs one
    // thread per softmax row, computing `exp(-delta)` at fixed point by the SAME
    // u128 rescale chain as `WideExpTables::exp_fixed_from_digits`, but over FLAT
    // arrays: the per-position tables concatenated row-major
    // (`tables_flat[j*table_size + d]`) and the digit rows concatenated
    // (`digits_flat[row*num_digits + j]`). This model IS that per-thread
    // computation in Rust; the gate pins it byte-for-byte to the CPU oracle so
    // the port is bit-exact by construction (pure integer/table, NO float).
    fn exp_fixed_kernel_model(
        tables_flat: &[u64],
        table_size: usize,
        num_digits: usize,
        digits_flat: &[u64],
        n_rows: usize,
        shift: u32,
    ) -> Vec<u64> {
        (0..n_rows)
            .map(|row| {
                let mut acc: u128 = 1u128 << shift; // 1.0 at out_frac (device: (u128)1 << shift)
                for j in 0..num_digits {
                    let d = digits_flat[row * num_digits + j] as usize;
                    acc = (acc * tables_flat[j * table_size + d] as u128) >> shift;
                }
                acc as u64
            })
            .collect()
    }

    #[test]
    fn exp_fixed_kernel_model_matches_cpu_bit_for_bit() {
        // Two representative configs incl. a wide (num_digits=8) case.
        for cfg in [
            WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
            WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 },
        ] {
            let tables = WideExpTables::<Fr>::new(cfg);
            let table_size = 1usize << cfg.digit_bits;
            let num_digits = cfg.num_digits as usize;

            // Flat table layout the device kernel consumes.
            let mut tables_flat = Vec::with_capacity(num_digits * table_size);
            for j in 0..num_digits {
                assert_eq!(tables.int_tables[j].len(), table_size);
                tables_flat.extend_from_slice(&tables.int_tables[j]);
            }

            // Representative digit rows, INCLUDING edge cases:
            //  - all-zero (delta = 0, exp = exactly 1.0 => the max row),
            //  - all-max digit (largest delta => exp underflows to 0),
            //  - single boundary digit in each position,
            //  - a spread of interior values.
            let max_d = (table_size - 1) as u64;
            let mut rows: Vec<Vec<u64>> = vec![vec![0u64; num_digits], vec![max_d; num_digits]];
            for j in 0..num_digits {
                let mut r = vec![0u64; num_digits];
                r[j] = 1; // smallest nonzero in position j
                rows.push(r.clone());
                r[j] = max_d; // largest in position j
                rows.push(r);
            }
            for step in 0..17u64 {
                rows.push((0..num_digits).map(|j| (step * 37 + j as u64 * 11) % table_size as u64).collect());
            }

            let n_rows = rows.len();
            let digits_flat: Vec<u64> = rows.iter().flatten().copied().collect();

            let oracle: Vec<u64> = rows.iter().map(|r| tables.exp_fixed_from_digits(r)).collect();
            let model =
                exp_fixed_kernel_model(&tables_flat, table_size, num_digits, &digits_flat, n_rows, cfg.out_frac_bits);

            assert_eq!(model, oracle, "kernel-shaped exp recombine must equal exp_fixed_from_digits byte-for-byte");
            // Sanity on the pinned edge cases.
            assert_eq!(oracle[0], 1u64 << cfg.out_frac_bits, "all-zero digits => exp(0) = 1.0 fixed-point");
            assert_eq!(oracle[1], 0, "all-max digits => exp underflows the table to exactly 0");
        }
    }

    #[test]
    fn out_of_range_digit_is_rejected() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"wide-exp-test");
        let mut pb = BindingBatch::new();
        let (_probs, mut proof) =
            prove(&s.scores, s.n_vars, &s.tables, &s.commitment, &s.params, &mut prover_transcript, &mut pb);
        let _ = pb.finalize_prove(&mut prover_transcript);
        proof.digits[1][0] = 1u64 << CFG.digit_bits;

        let mut verifier_transcript = Transcript::new(b"wide-exp-test");
        let mut vb = BindingBatch::new();
        let result =
            verify(&s.commitment, &s.params, s.n_vars, &s.tables, &mut verifier_transcript, &mut vb, &proof);
        assert_eq!(result, Err(WideExpError::DigitOutOfRange));
    }
}
