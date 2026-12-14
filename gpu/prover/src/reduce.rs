//! Small algebraic building blocks needed for softmax normalization and
//! layernorm, all reusing existing machinery rather than inventing new
//! lookup tables:
//!
//! - **Vector sum**: `sum_i values[i]` bound to a commitment, via our
//!   existing sumcheck engine against an all-ones second factor (same
//!   trick `lookup.rs` already uses internally, generalized and exposed).
//! - **Sum of squares**: `sum_i values[i]^2`, via the SAME sumcheck engine
//!   with `f = g = values` -- no new protocol at all, just a different
//!   choice of the second factor.
//! - **Reciprocal / rsqrt checks**: proving `r = 1/s` or `r = 1/sqrt(s)`
//!   is a single exact field identity (`r*s = 1`, or `r*r*s = 1` with a
//!   root-selection range check) -- no lookup table needed, because field
//!   inverses are field-native, unlike `exp()`.
//! - **Homomorphic scale/shift**: Pedersen row commitments are additively
//!   *and* scalar-multiplicatively homomorphic, so "multiply every
//!   committed entry by a public scalar" or "add a public constant to
//!   every entry" are cheap group-element operations on the commitment,
//!   needing no new proof at all.

use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;

#[derive(Clone, Debug)]
pub struct SumProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub final_eval: F,
    pub eval_proof: EvalProof<F>,
}

fn ones_mle<F: PrimeField>(n_vars: usize) -> DenseMultilinearExtension<F> {
    DenseMultilinearExtension::from_evaluations_vec(n_vars, vec![F::one(); 1usize << n_vars])
}

/// Proves `sum_i values[i] = claimed_sum` and binds it to `values` via a
/// PCS opening (n_row_vars = 0, flat vector commitment convention).
/// `commitment` is absorbed into the transcript before any challenge is
/// drawn, exactly like `matmul::prove` -- without this, the challenge
/// point wouldn't depend on what was actually committed.
pub fn prove_sum<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, SumProof<F>) {
    pcs::absorb_commitment(transcript, commitment);
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let ones = ones_mle(n_vars);
    let (claimed_sum, sumcheck_proof, point, final_eval, ones_final) = sumcheck::prove(&values_mle, &ones, transcript);
    debug_assert_eq!(ones_final, F::one());
    let (check, eval_proof) = pcs::open(values, 0, n_vars, &point);
    debug_assert_eq!(check, final_eval);
    (claimed_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
}

#[derive(Debug, PartialEq, Eq)]
pub enum SumError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    Pcs(PcsError),
    /// Batched-binding proof list doesn't match the accumulated groups.
    BatchShape,
}

pub fn verify_sum<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    n_vars: usize,
    claimed_sum: G::ScalarField,
    transcript: &mut Transcript,
    proof: &SumProof<G::ScalarField>,
) -> Result<(), SumError> {
    pcs::absorb_commitment(transcript, commitment);
    let (point, expected) =
        sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck_proof, transcript).map_err(SumError::Sumcheck)?;
    // The second factor is the all-ones MLE, which evaluates to 1
    // everywhere (it's the constant polynomial 1), so expected == final_eval.
    if expected != proof.final_eval {
        return Err(SumError::FinalEvalMismatch);
    }
    pcs::verify(params, commitment, &point, proof.final_eval, &proof.eval_proof).map_err(SumError::Pcs)
}

/// Binds a committed vector to verifier-recomputable data via a random
/// linear combination: draws `beta` from the transcript (AFTER the
/// commitment is absorbed -- and the caller must absorb any revealed
/// side data, e.g. digit decompositions, before calling), then proves
/// `S = sum_i beta^i * values[i]` against the commitment. The caller
/// compares `S` with the same combination of its independently
/// recomputed per-entry values; by Schwartz-Zippel a mismatching vector
/// escapes detection with probability <= n/|F| over beta.
///
/// This is the core primitive behind digit-decomposition arguments
/// (wide-precision exp, requantization): the digits themselves are
/// revealed (this prototype's non-hiding scope), and this check is what
/// ties them to the *committed* values.
pub fn prove_beta_binding<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, F, SumProof<F>) {
    // The commitment may be matrix-shaped (n_row x n_col); the sumcheck
    // is shape-agnostic over all n_vars, but the PCS opening must use
    // the commitment's own row/column split.
    assert_eq!(n_vars, commitment.n_row + commitment.n_col, "commitment shape mismatch");
    pcs::absorb_commitment(transcript, commitment);
    let beta: F = transcript.challenge_field_element();

    let beta_powers = powers(beta, values.len());
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (weighted_sum, sumcheck_proof, point, final_eval, _beta_final) =
        sumcheck::prove(&values_mle, &beta_mle, transcript);
    let (check, eval_proof) = pcs::open(values, commitment.n_row, commitment.n_col, &point);
    debug_assert_eq!(check, final_eval);
    (beta, weighted_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
}

// `verify_beta_binding` -- the single-instance verifier for the beta-binding
// above -- was DELETED 2026-08-06: zero callers of any kind outside its own
// two unit tests, and it was not the sole gate for any binding. The binding
// argument production actually uses is the BATCHED one below
// (`BindingBatch` / `finalize_verify`), which carries its own forgery gates
// including the direct analogue of the deleted test
// (`batched_binding_rejects_one_tampered_entry_in_any_instance`).

fn powers<F: PrimeField>(base: F, n: usize) -> Vec<F> {
    let mut v = Vec::with_capacity(n);
    let mut cur = F::one();
    for _ in 0..n {
        v.push(cur);
        cur *= base;
    }
    v
}

/// `powers`, parallelized by chunk for the stacked (multi-million entry)
/// batched-binding vectors: chunk starting points are `base^(k*chunk)`,
/// each chunk then fills serially.
fn powers_par<F: PrimeField>(base: F, n: usize) -> Vec<F> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 14;
    if n <= CHUNK {
        return powers(base, n);
    }
    let n_chunks = n.div_ceil(CHUNK);
    let chunk_base = base.pow([CHUNK as u64]);
    let starts = powers(chunk_base, n_chunks);
    let mut out = vec![F::one(); n];
    out.par_chunks_mut(CHUNK).zip(starts.par_iter()).for_each(|(chunk, start)| {
        let mut cur = *start;
        for slot in chunk.iter_mut() {
            *slot = cur;
            cur *= base;
        }
    });
    out
}

/// The beta-powers vector (v_i = beta^i) is multiplicative over the bits
/// of i, so its multilinear extension factors per variable:
///   eval(x) = prod_j ((1 - x_j) + x_j * beta^(2^j))
/// (little-endian: x_0 is bit 0). O(n_vars) instead of materializing and
/// evaluating the dense 2^n_vars vector.
fn beta_powers_mle_eval<F: PrimeField>(beta: F, point: &[F]) -> F {
    let mut acc = F::one();
    let mut b = beta;
    for x in point {
        acc *= F::one() - *x + *x * b;
        b.square_in_place();
    }
    acc
}

// --- deferred (batched) beta-bindings ---------------------------------
//
// A transformer block runs thousands of beta-bindings (one per softmax
// row, two per cast/requantize), each paying its own transcript
// challenge, its own sumcheck, and its own PCS opening -- the dominant
// per-instance protocol overhead in the prove profile. All bindings over
// rows of the same width stack for free: Hyrax row commitments are
// independent group elements, so the concatenation of instances IS a
// committed matrix. Pushing an instance absorbs its commitment
// immediately (the caller absorbs its revealed side data before pushing,
// exactly as with the inline primitive); `finalize_*` then draws ONE
// beta per width group -- strictly after everything in the batch is
// absorbed -- and proves the single claim
//     S_g = sum_i beta^i * stacked_values_g[i]
// with one sumcheck and one opening per group. Soundness is the same
// Schwartz-Zippel argument as the per-instance binding, over the
// concatenated vector: any single mismatching entry in any instance
// escapes with probability <= |group|/|F| over beta. Entry positions are
// fixed on both sides by push order, so values cannot be shuffled
// between instances.

#[derive(Clone, Debug)]
pub struct BatchBindingProof<F: PrimeField> {
    pub weighted_sum: F,
    pub binding: SumProof<F>,
}

struct BindingGroup<F: PrimeField, G: CurveGroup<ScalarField = F>> {
    n_col: usize,
    /// The group's generator set: instances stack only over IDENTICAL
    /// generators (same width is not enough -- e.g. a requantize's wide
    /// and out sides may use different same-width sets), or the stacked
    /// opening check would mix bases.
    params: PcsParams<G>,
    rows: Vec<G>,
    /// Prover: the actual bound values. Verifier: the expected values
    /// independently recomputed from revealed data.
    values: Vec<F>,
    /// Unpadded instance count marker absorbed before the beta draw.
    n_instances: u64,
}

pub struct BindingBatch<F: PrimeField, G: CurveGroup<ScalarField = F>> {
    groups: Vec<BindingGroup<F, G>>,
}

impl<F: PrimeField, G: CurveGroup<ScalarField = F>> Default for BindingBatch<F, G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField, G: CurveGroup<ScalarField = F>> BindingBatch<F, G> {
    pub fn new() -> Self {
        BindingBatch { groups: Vec::new() }
    }

    fn push_inner(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        values: &[F],
    ) {
        assert_eq!(
            values.len(),
            commitment.row_commitments.len() << commitment.n_col,
            "values/commitment shape mismatch"
        );
        assert_eq!(1usize << commitment.n_col, params.col_generators.len(), "params/commitment width mismatch");
        pcs::absorb_commitment(transcript, commitment);
        // Group by generator-set CONTENT (pointer identity as the fast
        // path): same width is not enough, and content-based grouping is
        // what keeps prover and verifier grouping identical even when one
        // side rebuilt an equal params object.
        let idx = match self.groups.iter().position(|g| {
            g.n_col == commitment.n_col
                && (g.params.col_generators.as_ptr() == params.col_generators.as_ptr()
                    || g.params.col_generators == params.col_generators)
        }) {
            Some(i) => i,
            None => {
                self.groups.push(BindingGroup {
                    n_col: commitment.n_col,
                    params: params.clone(),
                    rows: Vec::new(),
                    values: Vec::new(),
                    n_instances: 0,
                });
                self.groups.len() - 1
            }
        };
        let group = &mut self.groups[idx];
        group.rows.extend_from_slice(&commitment.row_commitments);
        group.values.extend_from_slice(values);
        group.n_instances += 1;
    }

    /// Prover-side push: `values` is the committed vector the instance
    /// binds. The caller must have absorbed any revealed side data
    /// (digits, revealed dyadics) into the transcript first, exactly as
    /// with `prove_beta_binding`.
    pub fn push(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        values: &[F],
    ) {
        self.push_inner(transcript, commitment, params, values);
    }

    /// Verifier-side push: `expected` is the per-entry vector the
    /// verifier recomputed from revealed data. (The deleted single-instance
    /// `verify_beta_binding` took this as a closure over `beta`; here the
    /// vector is pushed before `beta` is drawn, which serves the same
    /// draw-order discipline.)
    pub fn push_expected(
        &mut self,
        transcript: &mut Transcript,
        commitment: &MatrixCommitment<G>,
        params: &PcsParams<G>,
        expected: &[F],
    ) {
        self.push_inner(transcript, commitment, params, expected);
    }

    /// Pads a group to a power-of-two row count. Zero rows commit to the
    /// identity (no blinding in this non-hiding scope), so the padded
    /// stacked commitment is exactly the commitment of the zero-padded
    /// value matrix.
    fn pad(group: &mut BindingGroup<F, G>) -> usize {
        let n_rows = group.rows.len().next_power_of_two();
        let n_row_vars = n_rows.trailing_zeros() as usize;
        group.rows.resize(n_rows, G::zero());
        group.values.resize(n_rows << group.n_col, F::zero());
        n_row_vars
    }

    fn absorb_descriptor(transcript: &mut Transcript, group: &BindingGroup<F, G>) {
        transcript.absorb_bytes(&(group.n_col as u64).to_le_bytes());
        transcript.absorb_bytes(&(group.rows.len() as u64).to_le_bytes());
        transcript.absorb_bytes(&group.n_instances.to_le_bytes());
    }

    /// One proof per width group, in group-creation (= first-push) order.
    pub fn finalize_prove(mut self, transcript: &mut Transcript) -> Vec<BatchBindingProof<F>> {
        crate::profile::timed("sc.bind", || {
            self.groups
                .iter_mut()
                .map(|group| {
                    Self::absorb_descriptor(transcript, group);
                    let n_row_vars = Self::pad(group);
                    let n_vars = n_row_vars + group.n_col;
                    let beta: F = transcript.challenge_field_element();
                    let beta_powers = powers_par(beta, group.values.len());
                    let values_mle =
                        DenseMultilinearExtension::from_evaluations_slice(n_vars, &group.values);
                    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
                    let (weighted_sum, sumcheck_proof, point, final_eval, _beta_final) =
                        sumcheck::prove(&values_mle, &beta_mle, transcript);
                    let (check, eval_proof) = pcs::open(&group.values, n_row_vars, group.n_col, &point);
                    debug_assert_eq!(check, final_eval);
                    BatchBindingProof { weighted_sum, binding: SumProof { sumcheck_proof, final_eval, eval_proof } }
                })
                .collect()
        })
    }

    /// Mirror of `finalize_prove`: checks each group's claimed weighted
    /// sum against the accumulated expected values, then the sumcheck and
    /// the single stacked opening.
    pub fn finalize_verify(
        mut self,
        transcript: &mut Transcript,
        proofs: &[BatchBindingProof<F>],
    ) -> Result<(), SumError> {
        if proofs.len() != self.groups.len() {
            return Err(SumError::BatchShape);
        }
        for (group, proof) in self.groups.iter_mut().zip(proofs.iter()) {
            Self::absorb_descriptor(transcript, group);
            let n_row_vars = Self::pad(group);
            let n_vars = n_row_vars + group.n_col;
            let beta: F = transcript.challenge_field_element();

            let beta_powers = powers_par(beta, group.values.len());
            let expected: F = {
                use rayon::prelude::*;
                group.values.par_iter().zip(beta_powers.par_iter()).map(|(v, b)| *v * b).sum()
            };
            if expected != proof.weighted_sum {
                return Err(SumError::FinalEvalMismatch);
            }

            let (point, expected_product) =
                sumcheck::verify(proof.weighted_sum, n_vars, &proof.binding.sumcheck_proof, transcript)
                    .map_err(SumError::Sumcheck)?;
            if expected_product != proof.binding.final_eval * beta_powers_mle_eval(beta, &point) {
                return Err(SumError::FinalEvalMismatch);
            }

            let stacked = MatrixCommitment {
                row_commitments: std::mem::take(&mut group.rows),
                n_row: n_row_vars,
                n_col: group.n_col,
            };
            pcs::verify(&group.params, &stacked, &point, proof.binding.final_eval, &proof.binding.eval_proof)
                .map_err(SumError::Pcs)?;
        }
        Ok(())
    }
}

/// Proves `sum_i values[i]^2 = claimed_sum`, reusing the generic product
/// sumcheck with both factors set to the same MLE -- literally the same
/// engine as `matmul`'s, just with `f = g`.
pub fn prove_sum_of_squares<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    n_vars: usize,
    commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (F, SumProof<F>) {
    pcs::absorb_commitment(transcript, commitment);
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let (claimed_sum, sumcheck_proof, point, final_eval, final_eval_2) =
        sumcheck::prove(&values_mle, &values_mle, transcript);
    debug_assert_eq!(final_eval, final_eval_2);
    let (check, eval_proof) = pcs::open(values, 0, n_vars, &point);
    debug_assert_eq!(check, final_eval);
    (claimed_sum, SumProof { sumcheck_proof, final_eval, eval_proof })
}

pub fn verify_sum_of_squares<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    n_vars: usize,
    claimed_sum: G::ScalarField,
    transcript: &mut Transcript,
    proof: &SumProof<G::ScalarField>,
) -> Result<(), SumError> {
    pcs::absorb_commitment(transcript, commitment);
    let (point, expected) =
        sumcheck::verify(claimed_sum, n_vars, &proof.sumcheck_proof, transcript).map_err(SumError::Sumcheck)?;
    if expected != proof.final_eval * proof.final_eval {
        return Err(SumError::FinalEvalMismatch);
    }
    pcs::verify(params, commitment, &point, proof.final_eval, &proof.eval_proof).map_err(SumError::Pcs)
}

// **MOVED to `zkml_reduction::rsqrt`** — the rsqrt ACCURACY BAND (the
// verifier half of this file's rsqrt certificate) and the two reciprocal
// leaves. TCB_SPLIT_MAP.md §5.2 step 3's real prerequisite: `stark::norm`'s
// seven verifiers had exactly ONE unresolved out-edge and it was
// `check_rsqrt_approx`, which in turn gates ~24 more `verify_*` downstream.
//
// `rsqrt_magnitude`, `prove_rsqrt_approx` and `prove_rsqrt_normalized` STAYED:
// they are witness builders over `f64`, and every line that crosses is a line
// of the auditor's TCB. `prove_rsqrt_approx` still calls `check_rsqrt_approx`
// through the re-export below — across the arrow, in the legal direction.
pub use zkml_reduction::rsqrt::{
    check_reciprocal, check_rsqrt_approx, check_rsqrt_normalized, reciprocal,
    RsqrtNorm, MIN_RSQRT_ACCURACY_BITS,
};


/// Proves `r ~ 1/sqrt(s)` WITHOUT relying on a field square root at all --
/// avoiding two real gaps a naive `r*r*s=1` field identity has: (1) only
/// ~half of field elements are quadratic residues (a genuinely
/// non-negative real value's reciprocal need not be one), and (2) even
/// where a root exists, picking "the non-negative one" via
/// centered-representation is unsound for fractional field values (see
/// `wide::decompose_exact_dyadic`'s docs). Instead: the prover reveals an
/// explicitly non-negative fixed-point approximation `r`, and the verifier
/// RECOMPUTES the exact signed residual `r*r*s - 1` as an integer and
/// range-checks it. `r` is constructed directly from the known-non-negative
/// real value `s_real` (never inferred from `s`'s bigint), so there is no
/// sign ambiguity to resolve.
///
/// `s_real` is the prover's own real-number value for `s` (they have this
/// from whatever real computation produced `s`, e.g. LayerNorm's
/// variance+epsilon computed from real quantized inputs) -- required
/// because computing an actual square root needs real analysis, not field
/// arithmetic.
///
/// `s`'s own exact denominator (its accumulated fractional bits from
/// whatever computation produced it) IS known analytically to the
/// caller: if `s` is an exact dyadic at `s_frac_bits`, then
/// `r*r*s - 1` is an exact dyadic at exactly
/// `2*r_frac_bits + s_frac_bits` -- so the residual scale is computed,
/// not searched. (An earlier version searched by doubling, which
/// skipped the exact denominator and then overflowed u64 at the next
/// doubling -- masked in one test by a lucky fixture.)
///
/// **The residual is NO LONGER REVEALED** (see the `REMOVED` note under
/// [`check_rsqrt_approx`]): given the integer forms of `r` and `s` — both
/// already pinned by the verifier — the residual is a *function*, so the
/// prover has nothing to say about it. This function therefore returns only
/// `r_magnitude`, and it ASSERTS that `r_magnitude` actually meets
/// `accuracy_bits` (the honest-prover liveness check the old
/// `decompose_exact_dyadic` failure used to provide).
///
/// `accuracy_bits` bounds the *relative* error `|r*r*s - 1| < 2^-accuracy_bits`
/// -- NOT an absolute magnitude cap: the allowed integer magnitude is
/// `2^(residual_frac_bits - accuracy_bits)`, scaling with the resolution.
///
/// **HISTORICAL NOTE, do not restore.** This doc used to argue that the
/// verifier therefore needed *no independent check* of the claimed
/// `residual_frac_bits`, because "any (frac, magnitude) pair passing the
/// bound certifies |residual| < 2^-accuracy_bits". That is true over the
/// reals, and true over BN254 where `p ~ 2^254` makes a u64 magnitude a
/// GENUINE cap. It is FALSE over Goldilocks (`p < 2^64`): every field
/// element's canonical representative fits in a u64, so `(sign, magnitude)`
/// can encode ANY residual whatsoever and the "range check" ranges over
/// nothing. Combined with the free `residual_frac_bits` (pick
/// `64 + accuracy_bits` and the old `max_magnitude_bits < 64` guard skipped
/// the check outright), `check_rsqrt_approx` was a TOTAL predicate: it
/// accepted every `r`, i.e. one free per-row diagonal scale at every
/// RMSNorm of every Goldilocks proof, forward and backward. See
/// `check_rsqrt_approx`, which now discharges the whole accuracy argument
/// in the u128 INTEGER domain against a `decompose_exact_dyadic`-pinned
/// integer form of `s`, and the
/// `rsqrt_certificate_is_not_forgeable_over_goldilocks` /
/// `rsqrt_certificate_cannot_be_ground_by_field_wraparound` gates.
/// The `r` magnitude an honest prover reveals, with NO satisfiability assert:
/// `round(2^r_frac_bits / sqrt(s_real))`. Split out of [`prove_rsqrt_approx`]
/// for the callers that *search* for a workable `r_frac` (e.g.
/// `resident::model::train_sound::rms_site`) and must be able to ask
/// [`check_rsqrt_approx`] about a candidate without panicking on the misses.
pub fn rsqrt_magnitude(s_real: f64, r_frac_bits: u32) -> u64 {
    assert!(s_real > 0.0, "rsqrt requires a positive real value");
    ((1.0 / s_real.sqrt()) * 2f64.powi(r_frac_bits as i32)).round() as u64
}

pub fn prove_rsqrt_approx<F: PrimeField>(
    s: F,
    s_real: f64,
    r_frac_bits: u32,
    s_frac_bits: u32,
    accuracy_bits: u32,
    s_max_magnitude_bits: u32,
) -> u64 {
    let r_real = 1.0 / s_real.sqrt();
    let r_magnitude = rsqrt_magnitude(s_real, r_frac_bits);
    // Liveness: fail LOUDLY here rather than emitting an `r` the verifier will
    // silently reject. The old panic came from `decompose_exact_dyadic` running
    // out of u64 — which over Goldilocks (`p < 2^64`) did not fire even when the
    // residual was 8x too big to represent: the wrapped representative just
    // looked like some other, small, WRONG residual, and the proof failed at
    // verification instead. This asks the real question directly.
    if !check_rsqrt_approx::<F>(s, r_magnitude, r_frac_bits, s_frac_bits, accuracy_bits, s_max_magnitude_bits) {
        // Report the accuracy of the ROUNDED `r` the prover actually reveals. The
        // old message used the unrounded `r_real`, whose residual is pure f64
        // cancellation noise (it printed "2^-52 (target 2^-8)" while failing).
        let r_rounded = (r_magnitude as f64) * 2f64.powi(-(r_frac_bits as i32));
        let achieved = (r_rounded * r_rounded * s_real - 1.0).abs().max(1e-300).log2();
        let residual_frac_bits = 2 * r_frac_bits + s_frac_bits;
        panic!(
            "rsqrt certificate not satisfiable: s_real={s_real:.4e} r_real={r_real:.4e} \
             r_magnitude={r_magnitude} achieved_rel_err=2^{achieved:.1} (target 2^-{accuracy_bits}); \
             r_frac={r_frac_bits} s_frac={s_frac_bits} residual_frac={residual_frac_bits}"
        );
    }
    r_magnitude
}

/// The weakest rsqrt certificate ANY verifier in this repo accepts, enforced




/// Witness side. `base_r_frac`/`sn_frac` set the normalized precision
/// (e.g. 20/30 -> ~16-bit accurate rsqrt for any `s`); `s_frac` is `s`'s
/// exact-dyadic frac.
pub fn prove_rsqrt_normalized<F: PrimeField>(s: F, s_real: f64, base_r_frac: u32, sn_frac: u32, s_frac: u32) -> RsqrtNorm {
    assert!(s_real > 0.0, "rsqrt requires positive s");
    // e with s/4^e in [1,4).
    let mut e = (s_real.log2() / 2.0).floor() as i32;
    let mut s_norm = s_real * 2f64.powi(-2 * e);
    while s_norm >= 4.0 {
        e += 1;
        s_norm = s_real * 2f64.powi(-2 * e);
    }
    while s_norm < 1.0 {
        e -= 1;
        s_norm = s_real * 2f64.powi(-2 * e);
    }
    let sn = (s_norm * 2f64.powi(sn_frac as i32)).round() as u64;
    let sn_real = (sn as f64) * 2f64.powi(-(sn_frac as i32));
    let r_norm_real = 1.0 / sn_real.sqrt();
    let r_norm_mag = (r_norm_real * 2f64.powi(base_r_frac as i32)).round() as u64;

    // (A) normalized residual, u128 integer.
    let prod = (r_norm_mag as u128) * (r_norm_mag as u128) * (sn as u128);
    let target = 1u128 << (2 * base_r_frac + sn_frac);
    let (resid_sign, resid_mag) =
        if prod >= target { (false, prod - target) } else { (true, target - prod) };

    // (B) reconstruction remainder, field.
    let recon: F = F::from(sn) * crate::wide::pow2::<F>(2 * e - sn_frac as i32);
    let rem_field = s - recon;
    let rem_frac = s_frac.max((sn_frac as i32 - 2 * e).max(0) as u32);
    let (rem_sign, rem_mag) = crate::wide::decompose_exact_dyadic(rem_field, rem_frac, 64)
        .expect("rsqrt reconstruction remainder not an exact dyadic / too large");

    RsqrtNorm { e, base_r_frac, r_norm_mag, sn, sn_frac, resid_sign, resid_mag, rem_sign, rem_mag, rem_frac }
}


/// Scales every committed entry by a public scalar: Commitment(c*v) =
/// c*Commitment(v), a cheap per-row group-element scaling, no new proof.
pub fn scale_commitment<G: CurveGroup>(commitment: &MatrixCommitment<G>, scalar: G::ScalarField) -> MatrixCommitment<G> {
    MatrixCommitment {
        row_commitments: commitment.row_commitments.iter().map(|c| *c * scalar).collect(),
        n_row: commitment.n_row,
        n_col: commitment.n_col,
    }
}

/// Shifts every committed entry by a public constant: Commitment(v - c) =
/// Commitment(v) - c*Commitment(ONES), where Commitment(ONES) is the sum
/// of the column generators (public, precomputable).
pub fn shift_commitment_by_constant<G: CurveGroup>(
    commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    constant: G::ScalarField,
) -> MatrixCommitment<G> {
    let ones_commitment: G = params.col_generators.iter().map(|g| G::from(*g)).sum();
    let shift = ones_commitment * constant;
    MatrixCommitment {
        row_commitments: commitment.row_commitments.iter().map(|c| *c - shift).collect(),
        n_row: commitment.n_row,
        n_col: commitment.n_col,
    }
}

#[cfg(test)]
mod tests {
    /// The magnitude bound these gates hand clause (2). It is deliberately the
    /// LOOSEST width the field still lets reject anything — the same value the
    /// RMSNorm sites clamp to at real Llama dims — so no gate here passes on a
    /// flatteringly tight bound.
    fn gl_bound() -> u32 {
        crate::wide::effective_magnitude_bound_ceiling::<Gl>()
    }
    #[allow(dead_code)]
    fn fr_bound() -> u32 {
        crate::wide::effective_magnitude_bound_ceiling::<Fr>()
    }

    use super::*;
    use crate::goldilocks::Goldilocks as Gl;
    use crate::pcs::setup;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    #[test]
    fn honest_vector_sum_verifies() {
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"sum-test");
        let (claimed_sum, proof) = prove_sum(&values, n_vars, &commitment, &mut prover_transcript);
        assert_eq!(claimed_sum, values.iter().sum::<Fr>());

        let mut verifier_transcript = Transcript::new(b"sum-test");
        let result = verify_sum(&commitment, &params, n_vars, claimed_sum, &mut verifier_transcript, &proof);
        assert!(result.is_ok(), "{result:?}");
    }

    // Two tests were DELETED here on 2026-08-06 together with
    // `verify_beta_binding`, the only function they exercised:
    //   * `honest_beta_binding_verifies`
    //   * `beta_binding_rejects_mismatching_revealed_values`
    // The second was a forgery gate ("the prover's revealed side data
    // disagrees with the committed vector in one entry"). Its coverage is
    // NOT lost: the batched binding is the one production uses, and
    // `batched_binding_rejects_one_tampered_entry_in_any_instance` is the
    // same attack against it, plus
    // `batched_binding_rejects_values_swapped_between_instances`.

    #[test]
    fn wrong_claimed_sum_is_rejected() {
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"sum-test");
        let (claimed_sum, proof) = prove_sum(&values, n_vars, &commitment, &mut prover_transcript);
        let lied_sum = claimed_sum + Fr::from(1u64);

        let mut verifier_transcript = Transcript::new(b"sum-test");
        let result = verify_sum(&commitment, &params, n_vars, lied_sum, &mut verifier_transcript, &proof);
        assert!(result.is_err());
    }

    #[test]
    fn sum_proof_against_mismatched_commitment_is_rejected() {
        // Regression test for the same soundness class fixed in matmul.rs:
        // the commitment must be absorbed before the challenge is drawn.
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);
        let other_values: Vec<Fr> = values.iter().map(|v| *v + Fr::from(1u64)).collect();
        let wrong_commitment = pcs::commit(&params, &other_values, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"sum-test");
        let (claimed_sum, proof) = prove_sum(&values, n_vars, &commitment, &mut prover_transcript);

        let mut verifier_transcript = Transcript::new(b"sum-test");
        let result = verify_sum(&wrong_commitment, &params, n_vars, claimed_sum, &mut verifier_transcript, &proof);
        assert!(result.is_err(), "mismatched commitment must be rejected, got {result:?}");
    }

    #[test]
    fn honest_sum_of_squares_verifies() {
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"sumsq-test");
        let (claimed_sum, proof) = prove_sum_of_squares(&values, n_vars, &commitment, &mut prover_transcript);
        let expected: Fr = values.iter().map(|v| *v * v).sum();
        assert_eq!(claimed_sum, expected);

        let mut verifier_transcript = Transcript::new(b"sumsq-test");
        let result = verify_sum_of_squares(&commitment, &params, n_vars, claimed_sum, &mut verifier_transcript, &proof);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn reciprocal_check_accepts_correct_and_rejects_wrong() {
        let mut rng = test_rng();
        let s = Fr::rand(&mut rng);
        let r = reciprocal(s);
        assert!(check_reciprocal(s, r));
        assert!(!check_reciprocal(s, r + Fr::from(1u64)));
    }

    #[test]
    fn scale_commitment_matches_committing_the_scaled_vector_directly() {
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let scalar = Fr::rand(&mut rng);
        let scaled_values: Vec<Fr> = values.iter().map(|v| *v * scalar).collect();

        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);
        let expected_commitment = pcs::commit(&params, &scaled_values, 0, n_vars);

        let via_homomorphism = scale_commitment(&commitment, scalar);
        assert_eq!(via_homomorphism.row_commitments, expected_commitment.row_commitments);
    }

    #[test]
    fn shift_commitment_matches_committing_the_shifted_vector_directly() {
        let mut rng = test_rng();
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|_| Fr::rand(&mut rng)).collect();
        let constant = Fr::rand(&mut rng);
        let shifted_values: Vec<Fr> = values.iter().map(|v| *v - constant).collect();

        let params = setup::<G1Projective, _>(n_vars, &mut rng);
        let commitment = pcs::commit(&params, &values, 0, n_vars);
        let expected_commitment = pcs::commit(&params, &shifted_values, 0, n_vars);

        let via_homomorphism = shift_commitment_by_constant(&commitment, &params, constant);
        assert_eq!(via_homomorphism.row_commitments, expected_commitment.row_commitments);
    }

    /// COMPLETENESS + naive tamper for `check_rsqrt_approx`.
    ///
    /// **This is NOT the gate for the Goldilocks forgeability fix (`f3b33f0`),
    /// despite the name it used to carry.** Its "forgery" is `r_magnitude + 1`,
    /// which the PRE-fix field-identity verifier already rejected — a
    /// gate-integrity audit reverted the whole u128 discharge and this test stayed
    /// GREEN. It is a useful completeness check and nothing more.
    ///
    /// The real gates, all mutation-verified to go red under that revert, are
    /// `rsqrt_certificate_is_not_forgeable_over_goldilocks`,
    /// `rsqrt_certificate_cannot_be_ground_by_field_wraparound`,
    /// `rsqrt_rejects_non_canonical_magnitudes`, and
    /// `stark::train::ext::drmsnorm_rejects_a_forged_rsqrt_certificate`. What they
    /// exploit and this one does not: `p < 2^64`, so a magnitude that is "small"
    /// as a u64 still denotes an arbitrary field element, and `residual_frac_bits`
    /// was prover-chosen.
    #[test]
    fn rsqrt_approx_completeness_and_naive_tamper() {
        // Deliberately use a value whose reciprocal is NOT a quadratic
        // residue -- exactly the case that broke the old field-sqrt-based
        // approach. This one now works fine because we never call .sqrt()
        // on a field element at all.
        let s_real = 37.0f64; // an ordinary positive real; no QR concept applies
        let s = Fr::from(37u64);
        // s is a plain integer: s_frac_bits = 0.
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (24u32, 0u32, 20u32);

        let r_magnitude = prove_rsqrt_approx::<Fr>(s, s_real, r_frac_bits, s_frac_bits, accuracy_bits, fr_bound());

        assert!(check_rsqrt_approx::<Fr>(s, r_magnitude, r_frac_bits, s_frac_bits, accuracy_bits, fr_bound()));

        // Forged r (wrong magnitude) must be rejected — but only once it leaves
        // the CERTIFIED band. `r_magnitude + 1` is 2^-21.4 relative, i.e. still
        // inside `2^-accuracy_bits = 2^-20`, and is therefore ACCEPTED: it is a
        // legal rsqrt at this accuracy.
        //
        // It used to be rejected, and that rejection was an artefact: the old
        // check compared a prover-REVEALED residual against `r`, and this test
        // moved `r` while holding the honest reveal fixed — an inconsistency no
        // adversary would ever ship, since the reveal was theirs to choose. The
        // accepted set of `r` was, then as now, exactly
        // `{r : |r²s − 1| < 2^-accuracy_bits}`.
        assert!(check_rsqrt_approx::<Fr>(s, r_magnitude + 1, r_frac_bits, s_frac_bits, accuracy_bits, fr_bound()));
        for delta in [-2i64, -1, 2, 3, 2758 /* 0.1% */] {
            let bad = (r_magnitude as i64 + delta) as u64;
            assert!(
                !check_rsqrt_approx::<Fr>(s, bad, r_frac_bits, s_frac_bits, accuracy_bits, fr_bound()),
                "r_magnitude{delta:+} is outside the 2^-{accuracy_bits} band and must be rejected"
            );
        }
    }

    #[test]
    fn rsqrt_approx_is_actually_close_to_the_real_rsqrt() {
        // Sanity: the revealed r isn't just algebraically self-consistent
        // (which a garbage value could also satisfy for some contrived
        // residual) -- it must be numerically close to the true rsqrt.
        let s_real = 2.0f64;
        let s = Fr::from(2u64);
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (24u32, 0u32, 20u32);
        let r_magnitude = prove_rsqrt_approx::<Fr>(s, s_real, r_frac_bits, s_frac_bits, accuracy_bits, fr_bound());

        let r_approx = (r_magnitude as f64) / 2f64.powi(r_frac_bits as i32);
        let r_true = 1.0 / s_real.sqrt();
        assert!((r_approx - r_true).abs() < 1e-6, "r_approx={r_approx} r_true={r_true}");
    }

    #[test]
    fn rsqrt_normalized_verifies_and_is_accurate_across_a_huge_range() {
        // s spanning ~2^-20 .. ~2^50: the whole point is magnitude-independence.
        let (base_r_frac, sn_frac, accuracy) = (20u32, 30u32, 14u32);
        let s_frac = 16u32;
        for exp in (-20i32..=50).step_by(1) {
            for mant in [1.0f64, 1.37, 2.9, 3.99] {
                let s_real = mant * 2f64.powi(exp);
                // Represent s exactly as a dyadic at s_frac (skip if it needs >63 bits).
                let s_scaled = s_real * 2f64.powi(s_frac as i32);
                if s_scaled >= (1u64 << 62) as f64 || s_scaled < 1.0 {
                    continue;
                }
                let s_mag = s_scaled.round() as u64;
                let s: Fr = crate::wide::fixed_point_to_field(false, s_mag, s_frac);
                let s_exact = (s_mag as f64) * 2f64.powi(-(s_frac as i32));

                let p = prove_rsqrt_normalized::<Fr>(s, s_exact, base_r_frac, sn_frac, s_frac);
                assert!(check_rsqrt_normalized::<Fr>(s, &p, accuracy), "check failed at s=2^{exp}*{mant}");

                // r_field really is ~1/sqrt(s), to the target relative accuracy.
                let r_field: Fr = p.r_field();
                let recovered = {
                    let f = p.r_frac_eff();
                    // r_field = r_norm_mag * 2^-f ; recover as f64.
                    (p.r_norm_mag as f64) * 2f64.powi(-f)
                };
                let r_true = 1.0 / s_exact.sqrt();
                let rel = ((recovered - r_true) / r_true).abs();
                assert!(rel < 2f64.powi(-(accuracy as i32) + 2), "rsqrt off at s=2^{exp}*{mant}: {recovered} vs {r_true} rel={rel}");
                let _ = r_field;
            }
        }
    }

    /// Multi-width, multi-instance batched-binding fixture: two widths
    /// (2^2 and 2^3 cols), three instances at the narrow width (one of
    /// them matrix-shaped, forcing a 3-row -> 4-row pad) and one wide.
    fn batch_fixture() -> (
        PcsParams<G1Projective>,
        PcsParams<G1Projective>,
        Vec<(Vec<Fr>, MatrixCommitment<G1Projective>, usize)>, // (values, commitment, which params: 0/1)
    ) {
        let mut rng = test_rng();
        let params_narrow = setup::<G1Projective, _>(2, &mut rng);
        let params_wide = setup::<G1Projective, _>(3, &mut rng);
        let mut instances = Vec::new();
        // flat 1x4 vector
        let v0: Vec<Fr> = (0..4).map(|_| Fr::rand(&mut rng)).collect();
        let c0 = pcs::commit(&params_narrow, &v0, 0, 2);
        instances.push((v0, c0, 0));
        // 2x4 matrix (2 rows)
        let v1: Vec<Fr> = (0..8).map(|_| Fr::rand(&mut rng)).collect();
        let c1 = pcs::commit(&params_narrow, &v1, 1, 2);
        instances.push((v1, c1, 0));
        // 1x8 at the other width
        let v2: Vec<Fr> = (0..8).map(|_| Fr::rand(&mut rng)).collect();
        let c2 = pcs::commit(&params_wide, &v2, 0, 3);
        instances.push((v2, c2, 1));
        (params_narrow, params_wide, instances)
    }

    fn run_batch_verify(
        tamper: impl FnOnce(&mut Vec<(Vec<Fr>, MatrixCommitment<G1Projective>, usize)>),
    ) -> Result<(), SumError> {
        let (params_narrow, params_wide, instances) = batch_fixture();

        let mut pt = Transcript::new(b"batch-binding-test");
        let mut batch = BindingBatch::<Fr, G1Projective>::new();
        for (values, commitment, which) in &instances {
            let params = if *which == 0 { &params_narrow } else { &params_wide };
            batch.push(&mut pt, commitment, params, values);
        }
        let proofs = batch.finalize_prove(&mut pt);
        assert_eq!(proofs.len(), 2, "two width groups");

        let mut verifier_instances = instances;
        tamper(&mut verifier_instances);

        let mut vt = Transcript::new(b"batch-binding-test");
        let mut vbatch = BindingBatch::<Fr, G1Projective>::new();
        for (expected, commitment, which) in &verifier_instances {
            let params = if *which == 0 { &params_narrow } else { &params_wide };
            vbatch.push_expected(&mut vt, commitment, params, expected);
        }
        vbatch.finalize_verify(&mut vt, &proofs)
    }

    #[test]
    fn honest_batched_bindings_verify() {
        let result = run_batch_verify(|_| {});
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn batched_bindings_verify_under_deferred_opening_guard() {
        // The model-level verifiers run inside pcs::BatchGuard, so the
        // stacked openings (including their zero-padded identity rows)
        // must survive the folded binding check too.
        let guard = crate::pcs::BatchGuard::<G1Projective>::activate();
        let result = run_batch_verify(|_| {});
        assert!(result.is_ok(), "{result:?}");
        let mut t = Transcript::new(b"guard-finalize");
        let g = guard.finalize(&mut t);
        assert!(g.is_ok(), "{g:?}");
    }

    #[test]
    fn batched_binding_rejects_one_tampered_entry_in_any_instance() {
        for instance in 0..3 {
            let result = run_batch_verify(|insts| {
                insts[instance].0[1] += Fr::from(1u64);
            });
            assert_eq!(result, Err(SumError::FinalEvalMismatch), "instance {instance} tamper must be caught");
        }
    }

    #[test]
    fn batched_binding_rejects_values_swapped_between_instances() {
        // Instances 0 (1x4) and 1's first row are both width-4 rows of the
        // same group; swapping their expected values must fail even though
        // the multiset of values is unchanged.
        let result = run_batch_verify(|insts| {
            let row: Vec<Fr> = insts[1].0[..4].to_vec();
            let head: Vec<Fr> = insts[0].0.clone();
            insts[1].0[..4].copy_from_slice(&head);
            insts[0].0.copy_from_slice(&row);
        });
        assert_eq!(result, Err(SumError::FinalEvalMismatch));
    }

    #[test]
    fn batched_binding_rejects_wrong_proof_count() {
        let (params_narrow, params_wide, instances) = batch_fixture();
        let mut pt = Transcript::new(b"batch-binding-test");
        let mut batch = BindingBatch::<Fr, G1Projective>::new();
        for (values, commitment, which) in &instances {
            let params = if *which == 0 { &params_narrow } else { &params_wide };
            batch.push(&mut pt, commitment, params, values);
        }
        let proofs = batch.finalize_prove(&mut pt);

        // Verifier only registers the first instance -> one group, two proofs.
        let mut vt = Transcript::new(b"batch-binding-test");
        let mut vbatch = BindingBatch::<Fr, G1Projective>::new();
        vbatch.push_expected(&mut vt, &instances[0].1, &params_narrow, &instances[0].0);
        assert_eq!(vbatch.finalize_verify(&mut vt, &proofs), Err(SumError::BatchShape));
    }

    #[test]
    fn beta_powers_mle_eval_matches_dense_evaluation() {
        use ark_poly::Polynomial;
        let mut rng = test_rng();
        let beta = Fr::rand(&mut rng);
        for n_vars in [1usize, 3, 5] {
            let dense = DenseMultilinearExtension::from_evaluations_vec(n_vars, powers(beta, 1 << n_vars));
            let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
            assert_eq!(beta_powers_mle_eval(beta, &point), dense.evaluate(&point));
        }
    }

    #[test]
    fn powers_par_matches_serial_powers() {
        let mut rng = test_rng();
        let base = Fr::rand(&mut rng);
        let n = (1usize << 14) + 37; // spans the parallel path with a ragged tail
        assert_eq!(powers_par(base, n), powers(base, n));
    }

    #[test]
    fn rsqrt_normalized_rejects_tampering() {
        let (base_r_frac, sn_frac, s_frac, accuracy) = (20u32, 30u32, 16u32, 14u32);
        let s_mag = (12345.678 * 2f64.powi(s_frac as i32)).round() as u64;
        let s: Fr = crate::wide::fixed_point_to_field(false, s_mag, s_frac);
        let s_exact = (s_mag as f64) * 2f64.powi(-(s_frac as i32));
        let good = prove_rsqrt_normalized::<Fr>(s, s_exact, base_r_frac, sn_frac, s_frac);
        assert!(check_rsqrt_normalized::<Fr>(s, &good, accuracy));

        // Bump r_norm_mag: breaks the residual consistency.
        let mut t = good.clone();
        t.r_norm_mag += 100;
        assert!(!check_rsqrt_normalized::<Fr>(s, &t, accuracy));
        // Wrong e: breaks reconstruction (s != recon + rem).
        let mut t2 = good.clone();
        t2.e += 1;
        assert!(!check_rsqrt_normalized::<Fr>(s, &t2, accuracy));
        // sn out of [1,4) range.
        let mut t3 = good.clone();
        t3.sn = 1u64 << (sn_frac + 2);
        assert!(!check_rsqrt_normalized::<Fr>(s, &t3, accuracy));
    }

    /// LIVENESS. `check_rsqrt_normalized`'s scale guard admitted any
    /// `|e| <= 4096`, but the reconstruction step then calls
    /// `pow2(2e - sn_frac)`, and `pow2` ASSERTS `|exponent| < 1024`. A
    /// prover-supplied `e` anywhere in `[512, 4096]` (or its negative)
    /// therefore aborted the verifier process instead of returning `false` —
    /// a denial of service that also destroys the verdict. Nothing before the
    /// `pow2` call can catch it: `e` plays no part in the sn-range check or in
    /// part (A)'s integer residual bound, so a wild `e` glued onto an
    /// otherwise honest witness sails straight into the panic.
    #[test]
    fn rsqrt_normalized_rejects_a_wild_exponent_instead_of_panicking() {
        let (base_r_frac, sn_frac, s_frac, accuracy) = (20u32, 30u32, 16u32, 14u32);
        let s_mag = (12345.678 * 2f64.powi(s_frac as i32)).round() as u64;
        let s: Fr = crate::wide::fixed_point_to_field(false, s_mag, s_frac);
        let s_exact = (s_mag as f64) * 2f64.powi(-(s_frac as i32));
        let good = prove_rsqrt_normalized::<Fr>(s, s_exact, base_r_frac, sn_frac, s_frac);
        assert!(check_rsqrt_normalized::<Fr>(s, &good, accuracy), "completeness fixture");

        // The whole band the old `|e| <= 4096` guard let through, both signs,
        // plus the exact boundary of `pow2`'s cached range.
        for e in [512i32, 513, 527, 1000, 4096, -512, -527, -1000, -4096] {
            let mut t = good.clone();
            t.e = e;
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let verdict = std::panic::catch_unwind(|| check_rsqrt_normalized::<Fr>(s, &t, accuracy)).ok();
            std::panic::set_hook(prev);
            assert_eq!(verdict, Some(false), "e = {e} must be REJECTED, not panic (and not accepted)");
        }
    }

    /// COMPLETENESS for the tightened scale guard: every `e` an honest
    /// `prove_rsqrt_normalized` can emit must still be accepted. `e` is
    /// `floor(log2(s)/2)`, so it is bounded by half the dynamic range of the
    /// fixed-point `s` — tens, not hundreds. This sweeps `s` across the whole
    /// range the prover itself can represent, in both directions.
    #[test]
    fn rsqrt_normalized_scale_guard_admits_every_honest_exponent() {
        let (base_r_frac, sn_frac, accuracy) = (20u32, 30u32, 14u32);
        let mut seen = Vec::new();
        // s = mant * 2^-s_frac for s_frac from tiny up to the widest the
        // PRE-EXISTING guards allow (`rem_frac = max(s_frac, sn_frac - 2e)`
        // must stay under 127, which by itself already pins honest `e` above
        // ~-48), and mantissas from 1 to nearly 2^62.
        for s_frac in [0u32, 1, 8, 16, 30, 60, 96] {
            for shift in [0u32, 1, 7, 21, 40, 61] {
                let s_mag = 1u64 << shift;
                let s: Fr = crate::wide::fixed_point_to_field(false, s_mag, s_frac);
                let s_exact = (s_mag as f64) * 2f64.powi(-(s_frac as i32));
                let p = prove_rsqrt_normalized::<Fr>(s, s_exact, base_r_frac, sn_frac, s_frac);
                seen.push(p.e);
                assert!(
                    check_rsqrt_normalized::<Fr>(s, &p, accuracy),
                    "honest witness rejected at s_frac={s_frac}, s=2^{shift}·2^-{s_frac} (e={})",
                    p.e
                );
            }
        }
        let (lo, hi) = (*seen.iter().min().unwrap(), *seen.iter().max().unwrap());
        // Pin the observed honest band so a future guard change has to notice
        // how much headroom it is actually removing.
        assert!(lo >= -64 && hi <= 32, "honest e band moved: [{lo}, {hi}]");
    }

    // -----------------------------------------------------------------------
    // Soundness gates for `check_rsqrt_approx` over a 64-BIT field.
    //
    // The original design argued that the verifier needed no independent check
    // of the prover-supplied `residual_frac_bits`, because "any (frac,
    // magnitude) pair passing the bound certifies |residual| < 2^-accuracy".
    // That is true over the reals and over BN254 (p ~ 2^254, where a u64
    // magnitude IS a real cap) and FALSE over Goldilocks (p < 2^64, where
    // EVERY field element has a u64 canonical representative). These gates
    // pin the Goldilocks behaviour.
    // -----------------------------------------------------------------------

    /// REGRESSION, real checkpoint: the REPRESENTATION gap that made
    /// `stark::model::faithful_ext::tests::real_llama_faithful_argmax_and_proof`
    /// fail at `final_norm` on Llama-3.2-1B (measured on the box: forward fine,
    /// argmax 12366 == HF, proof rejected).
    ///
    /// The final RMSNorm there runs at `in_frac = 19`, `n_col = 11` (d_model
    /// 2048), `r_frac = 16`, so `ms_frac = 49` and the residual scale is
    /// `2·16 + 49 = 81`. Row mean-squares are ≈ 100, and at that magnitude the
    /// HONEST residual `r²s − 2^81` is ≈ 1.6e20: about 8x past `u64::MAX` and
    /// ~8.7x past the Goldilocks modulus. The old proof revealed that residual as
    /// a `u64`, so the honest prover COULD NOT state it — and, because every
    /// field element has a u64 representative, `decompose_exact_dyadic` did not
    /// even fail: it returned a wrapped, small, WRONG residual, which is why the
    /// box saw a verification failure rather than a prover panic. This test pins
    /// all three facts and the fix.
    #[test]
    fn rsqrt_residual_exceeds_u64_at_real_llama_final_norm_scale() {
        use ark_ff::PrimeField;
        let (in_frac, n_col, r_frac, accuracy_bits) = (19u32, 11u32, 16u32, 8u32);
        let ms_frac = 2 * in_frac + n_col;
        let residual_frac_bits = 2 * r_frac + ms_frac;
        assert_eq!((ms_frac, residual_frac_bits), (49, 81), "the real final_norm scales");

        // A row mean-square of ~100 (RMS ~10), i.e. real Llama x_final magnitudes.
        let s_mag = (100.7f64 * 2f64.powi(ms_frac as i32)).round() as u64;
        let s: Gl = crate::wide::fixed_point_to_field(false, s_mag, ms_frac);
        let s_real = (s_mag as f64) * 2f64.powi(-(ms_frac as i32));

        let rm = prove_rsqrt_approx::<Gl>(s, s_real, r_frac, ms_frac, accuracy_bits, gl_bound());
        assert!(check_rsqrt_approx::<Gl>(s, rm, r_frac, ms_frac, accuracy_bits, gl_bound()), "honest r rejected");

        // (a) the honest residual is 8x too large for the u64 the proof used to
        //     carry — and larger than the modulus, so no field element denotes it.
        let prod = (rm as u128) * (rm as u128) * (s_mag as u128);
        let residual = prod.abs_diff(1u128 << residual_frac_bits);
        let modulus = <Gl as PrimeField>::MODULUS.0[0] as u128;
        assert!(
            residual > u64::MAX as u128 && residual > modulus,
            "fixture must reproduce the overflow: residual={residual} u64::MAX={} p={modulus}",
            u64::MAX
        );
        // (b) …while being WELL inside the accuracy band. The check was never too
        //     strict; the encoding was too narrow. (r is ~13.7 bits accurate.)
        assert!(residual < (1u128 << (residual_frac_bits - accuracy_bits)));

        // (c) the old reveal did not fail loudly — it silently produced a DIFFERENT
        //     number, which the (correct) u128 identity then rejected.
        let r: Gl = crate::wide::fixed_point_to_field(false, rm, r_frac);
        let residual_field = r * r * s - Gl::from(1u64);
        let (_wrapped_sign, wrapped_mag) =
            crate::wide::decompose_exact_dyadic(residual_field, residual_frac_bits, 63)
                .expect("over Goldilocks the wrapped representative always 'fits'");
        assert_ne!(
            wrapped_mag as u128, residual,
            "the u64 reveal must be the WRONG number here — that is the whole bug"
        );

        // (d) the fix does not buy liveness at the cost of soundness: a 10%-wrong
        //     row scale is still rejected at exactly these scales.
        assert!(!check_rsqrt_approx::<Gl>(s, rm + rm / 10, r_frac, ms_frac, accuracy_bits, gl_bound()));
        assert!(!check_rsqrt_approx::<Gl>(s, rm - rm / 10, r_frac, ms_frac, accuracy_bits, gl_bound()));
    }

    /// A1: an arbitrary claimed `r` must not be certifiable.
    ///
    /// Historically this test ALSO had to defeat a forged residual certificate:
    /// the prover chose `residual_frac_bits` (so `frac - accuracy >= 64` skipped
    /// the range check) and, over a 64-bit prime, could encode ANY residual as a
    /// u64 magnitude. Both halves of that break are now structurally impossible —
    /// the certificate is not part of the proof and the residual is recomputed —
    /// so what remains to gate is the recomputation itself.
    #[test]
    fn rsqrt_certificate_is_not_forgeable_over_goldilocks() {
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (16u32, 21u32, 16u32);
        let mut accepted = 0usize;
        for i in 1u64..=200 {
            // An arbitrary s (a legal exact dyadic at s_frac_bits) and an
            // arbitrary claimed r, unrelated to rsqrt(s).
            let s: Gl = crate::wide::fixed_point_to_field(false, i * 1_000 + 7, s_frac_bits);
            let r_magnitude = i * 37 + 1;
            if check_rsqrt_approx::<Gl>(s, r_magnitude, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()) {
                accepted += 1;
            }
        }
        assert_eq!(accepted, 0, "{accepted}/200 forged rsqrt claims accepted");

        // The headline instance: r = 1.0 passed off as rsqrt(123456789).
        let s: Gl = Gl::from(123_456_789u64);
        let r_magnitude = 1u64 << r_frac_bits; // r = 1.0
        assert!(
            !check_rsqrt_approx::<Gl>(s, r_magnitude, r_frac_bits, 0, accuracy_bits, gl_bound()),
            "r = 1.0 certified as rsqrt(123456789)"
        );
    }

    /// A1b: even with `residual_frac_bits` PINNED to its analytic value and the
    /// `>= 64` fall-through turned into a rejection (fix steps 1+2), a cheat is
    /// still only ~2^-(64 - max_magnitude_bits) away: grind `r_magnitude` until
    /// `r^2*s - 1` happens to wrap around p into a small canonical
    /// representative. Only the u128 integer-domain check kills this.
    #[test]
    fn rsqrt_certificate_cannot_be_ground_by_field_wraparound() {
        use ark_ff::PrimeField;
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (16u32, 21u32, 8u32);
        let residual_frac_bits = 2 * r_frac_bits + s_frac_bits; // the honest, pinned value = 53
        let cap = 1u128 << (residual_frac_bits - accuracy_bits); // 2^45
        let s: Gl = crate::wide::fixed_point_to_field(false, 3_145_729u64, s_frac_bits); // ~1.5
        // The prover-side encoding of a residual: sign + canonical magnitude,
        // exactly what `decompose_exact_dyadic` would emit.
        let modulus = <Gl as PrimeField>::MODULUS.0[0] as u128;
        let scale = crate::wide::pow2::<Gl>(residual_frac_bits as i32);
        // Honest r is ~2^16/sqrt(1.5) ~ 53500. Grind FAR away from it: the whole
        // point is that ~2^-19 of the r's wrap around p into a "small" residual.
        let mut forged = None;
        for r_magnitude in 1_000_000u64..9_000_000u64 {
            let r: Gl = crate::wide::fixed_point_to_field(false, r_magnitude, r_frac_bits);
            let m = ((r * r * s - Gl::from(1u64)) * scale).into_bigint().as_ref()[0] as u128;
            if m < cap {
                forged = Some((r_magnitude, false, m as u64));
                break;
            }
            if modulus - m < cap {
                forged = Some((r_magnitude, true, (modulus - m) as u64));
                break;
            }
        }
        let (r_magnitude, _sign, _magnitude) = forged.expect("grinding found a wraparound-small residual");
        assert!(
            !check_rsqrt_approx::<Gl>(s, r_magnitude, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()),
            "ground-out r={r_magnitude} (~{:.2}, honest ~0.816) accepted as rsqrt(1.5)",
            r_magnitude as f64 / 65536.0
        );
    }

    /// Honest certificates must still verify over Goldilocks (completeness).
    #[test]
    fn rsqrt_approx_round_trips_over_goldilocks() {
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (16u32, 21u32, 12u32);
        for k in 1u64..=64 {
            let s_mag = k * 40_000 + 1;
            let s: Gl = crate::wide::fixed_point_to_field(false, s_mag, s_frac_bits);
            let s_real = (s_mag as f64) * 2f64.powi(-(s_frac_bits as i32));
            let rm = prove_rsqrt_approx::<Gl>(s, s_real, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound());
            assert!(
                check_rsqrt_approx::<Gl>(s, rm, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()),
                "honest rsqrt certificate rejected for s_mag={s_mag}"
            );
            // A materially wrong r (10% off) must be rejected.
            let bad_rm = rm + rm / 10 + 1;
            assert!(
                !check_rsqrt_approx::<Gl>(s, bad_rm, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()),
                "a 10%-wrong r was accepted for s_mag={s_mag}"
            );
        }
    }

    /// The residual scale is analytically determined; an `r` that is only
    /// consistent at some OTHER scale must be rejected.
    ///
    /// A REAL forgery, not a perturbation: the residual scale is what fixes the
    /// "1" that `r*r*s` is compared against, so shifting it by `k` lets the
    /// prover pass off `r' = r·2^(k/2)` with a perfectly consistent, in-bound
    /// residual. The scale used to be a prover-supplied `residual_frac_bits` and
    /// the verifier had to pin it; it is now RECOMPUTED from `r_frac`/`s_frac`, so
    /// this test asks the shape the attack takes today: the shifted-scale `r'` is
    /// handed in with the honest, public fracs and must not verify.
    #[test]
    fn rsqrt_rejects_a_mis_declared_residual_scale() {
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (16u32, 21u32, 8u32);
        let s_mag = 3_145_729u64; // ~1.5
        let s: Gl = crate::wide::fixed_point_to_field(false, s_mag, s_frac_bits);
        let s_real = (s_mag as f64) * 2f64.powi(-(s_frac_bits as i32));
        let rfr = 2 * r_frac_bits + s_frac_bits;
        let rm = prove_rsqrt_approx::<Gl>(s, s_real, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound());
        assert!(check_rsqrt_approx::<Gl>(s, rm, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()));
        let honest_r = rm as f64 / 65536.0;

        for wrong in [rfr - 2, rfr - 1, rfr + 1, rfr + 2, 64 + accuracy_bits] {
            // Build the r that is INTERNALLY CONSISTENT at the shifted scale.
            let target = 1u128 << wrong;
            let bad_rm = ((target / s_mag as u128) as f64).sqrt().round() as u64;
            let prod = (bad_rm as u128) * (bad_rm as u128) * (s_mag as u128);
            let mag = prod.abs_diff(target);
            let bad_r = bad_rm as f64 / 65536.0;
            if wrong < 64 && mag < (1u128 << (wrong - accuracy_bits)) {
                // It satisfies the integer identity AND the accuracy bound at the
                // shifted scale — a genuine forgery of r if the scale were free.
                assert!(
                    (bad_r - honest_r).abs() / honest_r > 0.1,
                    "scale shift must move r materially: {bad_r} vs {honest_r}"
                );
            }
            assert!(
                !check_rsqrt_approx::<Gl>(s, bad_rm, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()),
                "an r consistent only at residual scale {wrong} (analytic value {rfr}) was accepted; \
                 it passes off r={bad_r:.4} for rsqrt(1.5) whose true value is {honest_r:.4}"
            );
        }
    }

    /// Non-canonical magnitudes alias: `(false, m)` and `(true, p-m)` are the
    /// same field element, and `m in [p, 2^64)` aliases onto `m - p`. The
    /// pre-fix verifier ACCEPTED the alias (this test fails against it).
    ///
    /// Honest note on what kills it now: under the u128 integer check the alias is
    /// already rejected by `checked_mul` overflow — `(m + p)^2 >= 2^127` for
    /// Goldilocks — so the explicit `magnitude_is_canonical` guard is
    /// belt-and-braces here rather than load-bearing. It is kept because the
    /// guard's necessity depends on the field size, not on this reduction: over a
    /// smaller prime `m + p` would not overflow and the alias would be live.
    ///
    /// (The residual half of this test is gone with the residual reveal.)
    #[test]
    fn rsqrt_rejects_non_canonical_magnitudes() {
        use ark_ff::PrimeField;
        let (r_frac_bits, s_frac_bits, accuracy_bits) = (16u32, 21u32, 12u32);
        let s_mag = 3_145_729u64;
        let s: Gl = crate::wide::fixed_point_to_field(false, s_mag, s_frac_bits);
        let s_real = (s_mag as f64) * 2f64.powi(-(s_frac_bits as i32));
        let rm = prove_rsqrt_approx::<Gl>(s, s_real, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound());
        assert!(check_rsqrt_approx::<Gl>(s, rm, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()));
        // p = 2^64 - 2^32 + 1; rm + p wraps to rm as a field element.
        let modulus = <Gl as PrimeField>::MODULUS.0[0];
        let aliased = rm.wrapping_add(modulus);
        assert!(
            !check_rsqrt_approx::<Gl>(s, aliased, r_frac_bits, s_frac_bits, accuracy_bits, gl_bound()),
            "non-canonical r magnitude accepted"
        );
    }

    // -----------------------------------------------------------------------
    // Clause (4a): the ONE-SIDED accuracy band.
    // -----------------------------------------------------------------------

    /// The band at `accuracy_bits = 0` is `prod ∈ (0, 2·target)`, so every `r`
    /// BELOW the honest one is admitted and the cap can only ever reject an `r`
    /// that is too LARGE. This gate MEASURES that asymmetry (the numbers it
    /// asserts on are the ones `MIN_RSQRT_ACCURACY_BITS`' doc quotes) and then
    /// asserts the floor refuses the whole degenerate range.
    ///
    /// Mutation-checked: setting `MIN_RSQRT_ACCURACY_BITS = 0`, or deleting
    /// clause (4a), turns the `refused` counts to `0` and this gate goes RED at
    /// the first assertion. Deleting only the `check_rsqrt_normalized` half
    /// leaves the last block RED.
    #[test]
    fn rsqrt_accuracy_band_below_the_floor_is_refused() {
        let (r_frac, s_frac) = (16u32, 21u32);
        let s_mag = 3_145_729u64; // ~1.5
        let s: Gl = crate::wide::fixed_point_to_field(false, s_mag, s_frac);
        let s_real = (s_mag as f64) * 2f64.powi(-(s_frac as i32));
        let honest = rsqrt_magnitude(s_real, r_frac);
        assert_eq!(honest, 53_510, "fixture: the honest r_magnitude at r_frac=16, s~1.5");

        // (a) WITHOUT the floor the band is one-sided: measured against the
        //     analytic prediction rather than a hand-copied number.
        //     `residual < 2^rfb` with `target = 2^rfb` means `prod < 2·target`,
        //     i.e. `r_mag² · s_mag < 2^(rfb+1)`, i.e. every `r_mag` from 1 up to
        //     `sqrt(2)·honest` — and NOTHING below is excluded.
        let rfb = 2 * r_frac + s_frac;
        let one_sided_ceiling = {
            let mut m = 1u64;
            while (m as u128) * (m as u128) * (s_mag as u128) < (1u128 << (rfb + 1)) {
                m += 1;
            }
            m - 1
        };
        assert_eq!(one_sided_ceiling, 75_674, "the acc=0 band's UPPER end");
        let ratio = one_sided_ceiling as f64 / honest as f64;
        assert!((ratio - 2f64.sqrt()).abs() < 1e-3, "the upper end is sqrt(2)·honest, measured {ratio}");
        // The lower end is the grid floor `r_mag = 1`, i.e. `r = 2^-16`: a row
        // scale 53500x too small, certified.
        for m in [1u64, 2, 100, 1 << 10, honest / 2] {
            assert!(m < one_sided_ceiling);
            // What the band WOULD have said with the floor removed, computed
            // directly so the gate does not depend on the code under test:
            let prod = (m as u128) * (m as u128) * (s_mag as u128);
            assert!(prod.abs_diff(1u128 << rfb) < (1u128 << rfb), "acc=0 would admit r_mag={m}");
        }

        // (b) WITH the floor: every declaration under it is refused, for EVERY
        //     `r_magnitude` including the honest one — the DECLARATION is what is
        //     refused, not just the small `r`.
        for acc in 0..MIN_RSQRT_ACCURACY_BITS {
            for m in [1u64, 2, 100, honest / 2, honest, one_sided_ceiling] {
                assert!(
                    !check_rsqrt_approx::<Gl>(s, m, r_frac, s_frac, acc, gl_bound()),
                    "accuracy_bits={acc} admitted r_magnitude={m}"
                );
            }
        }

        // (c) LIVENESS: at and above the floor the honest certificate is admitted
        //     and the degenerate ones are not, so (b) is the floor and not a
        //     verifier that stopped working.
        for acc in [MIN_RSQRT_ACCURACY_BITS, 12, 16] {
            assert!(
                check_rsqrt_approx::<Gl>(s, honest, r_frac, s_frac, acc, gl_bound()),
                "honest certificate refused at accuracy_bits={acc}"
            );
            for m in [1u64, 2, 100, honest / 2, one_sided_ceiling] {
                assert!(!check_rsqrt_approx::<Gl>(s, m, r_frac, s_frac, acc, gl_bound()));
            }
        }

        // (d) the LATENT twin, `check_rsqrt_normalized`, carries the same
        //     `saturating_sub(accuracy_bits)` shape and the same floor.
        let p = prove_rsqrt_normalized::<Gl>(s, s_real, 30, 40, s_frac);
        assert!(check_rsqrt_normalized::<Gl>(s, &p, MIN_RSQRT_ACCURACY_BITS), "twin: honest refused");
        for acc in 0..MIN_RSQRT_ACCURACY_BITS {
            assert!(!check_rsqrt_normalized::<Gl>(s, &p, acc), "twin admitted accuracy_bits={acc}");
        }
    }

    /// SIBLING CENSUS — the question "does any other consumer still pass 0 or an
    /// unvalidated value?", asked of the source rather than of memory.
    ///
    /// Two rows, both over `src/`, `tests/`, `benches/`, `examples/` **and
    /// `zkml-reduction/src/`**:
    ///
    ///  * every `check_rsqrt_approx` / `check_rsqrt_normalized` call site passes
    ///    its accuracy argument through from a parameter, never as a literal
    ///    below the floor — so no call site can locally re-open the band; and
    ///  * every `RmsNormParams` / `*rsqrt_accuracy_bits` LITERAL in the tree
    ///    declares at least `MIN_RSQRT_ACCURACY_BITS`, so no fixture is sitting
    ///    on a statement the primitive will refuse at runtime.
    ///
    /// The second row is what makes this a gate rather than a comment: the floor
    /// alone would have turned three fixtures RED at runtime instead of naming
    /// them, and the next fixture written at `0` would be found here.
    ///
    /// # `zkml-reduction/src` IS IN THE WALK, and the reason is an executed miss
    ///
    /// This is a SOURCE-TEXT gate, and the TCB split moves source text across a
    /// crate boundary the walk did not know about. When `check_rsqrt_approx` and
    /// the six RMSNorm verifiers that ride it crossed into `zkml-reduction`, the
    /// walk over `zkml-proto/src` stopped seeing them: the census went from 13
    /// call sites to 7 and would have kept passing on the remainder, silently
    /// covering half of what it claims to cover.
    ///
    /// It did NOT go silent, and that is the point worth keeping: the
    /// `call_sites >= 8` tripwire is not decoration, it is the clause that made
    /// a lost-coverage refactor a RED test instead of a quiet one. Every
    /// source-text gate in this repo needs a floor of that shape, because the
    /// thing it is scanning can move out from under it.
    #[test]
    fn no_call_site_or_fixture_declares_an_rsqrt_accuracy_below_the_floor() {
        // EVERY WORKSPACE CRATE, FROM THE MANIFEST — not a hand-maintained list
        // of five directory names. The `zkml-reduction/src` entry above had to
        // be added by hand after `check_rsqrt_approx` crossed; the next crate
        // does not.
        let files: Vec<std::path::PathBuf> =
            zkml_reduction::tcb_scan::workspace_crates().iter().flat_map(|c| c.rust_files()).collect();
        assert!(files.len() > 100, "the census found only {} source files", files.len());

        let mut literals = 0usize;
        let mut call_sites = 0usize;
        let mut offences: Vec<String> = Vec::new();
        for f in &files {
            let src = std::fs::read_to_string(f).expect("source file");
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            for (i, line) in src.lines().enumerate() {
                let t = line.trim();
                // `CENSUS-EXEMPT` marks the NEGATIVE fixtures — the gates whose
                // whole job is to hand the verifier a degenerate declaration and
                // watch it refuse. Anything else below the floor is an offence.
                if t.starts_with("//") || t.starts_with("///") || t.contains("CENSUS-EXEMPT") {
                    continue;
                }
                // Row 1: declarations. `accuracy_bits: N` / `rsqrt_accuracy_bits: N`.
                for key in ["accuracy_bits:", "rsqrt_accuracy_bits:"] {
                    let Some(k) = t.find(key) else { continue };
                    // `rsqrt_accuracy_bits:` also matches `accuracy_bits:`; count once.
                    if key == "accuracy_bits:" && t[..k].ends_with("rsqrt_") {
                        continue;
                    }
                    let rest = t[k + key.len()..].trim_start();
                    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if digits.is_empty() {
                        continue; // a type (`u32`) or an expression, not a literal
                    }
                    literals += 1;
                    let v: u32 = digits.parse().unwrap();
                    if v < MIN_RSQRT_ACCURACY_BITS {
                        offences.push(format!("{name}:{}: declares accuracy_bits = {v}", i + 1));
                    }
                }
                // Row 2: call sites passing a literal accuracy.
                if t.contains("check_rsqrt_approx(") || t.contains("check_rsqrt_normalized(") {
                    call_sites += 1;
                }
            }
            // A call site's accuracy argument is the 5th (`check_rsqrt_approx`) or
            // 3rd (`check_rsqrt_normalized`); rather than parse it, forbid the one
            // shape that could re-open the band locally — a bare `, 0,` or `, 0)`
            // in the argument list of either call.
            for pat in ["check_rsqrt_approx", "check_rsqrt_normalized"] {
                let mut from = 0usize;
                while let Some(k) = src[from..].find(pat) {
                    let start = from + k;
                    let tail = &src[start..];
                    let close = tail.find(");").unwrap_or(tail.len()).min(600);
                    let args = tail.get(..close).unwrap_or("");
                    if args.contains(", 0,") || args.contains(", 0)") {
                        // `s_frac_bits = 0` is a legal (and tested) argument, so
                        // only flag it when it is unambiguous.
                        if args.matches(", 0,").count() + args.matches(", 0)").count() > 1 {
                            offences.push(format!("{name}: {pat} called with two zero arguments"));
                        }
                    }
                    from = start + pat.len();
                }
            }
        }
        assert!(literals >= 40, "the census found only {literals} accuracy literals — the scan broke");
        assert!(call_sites >= 8, "the census found only {call_sites} call sites — the scan broke");
        assert!(offences.is_empty(), "rsqrt accuracy below the floor:\n  {}", offences.join("\n  "));
    }
}
