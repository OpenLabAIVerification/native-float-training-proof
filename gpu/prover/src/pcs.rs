//! A minimal Hyrax-style multilinear polynomial commitment scheme.
//!
//! The evaluation vector (length 2^n) is viewed as a 2^n_row x 2^n_col
//! matrix (row-major, row = high-order bits, col = low-order bits, matching
//! `DenseMultilinearExtension`'s little-endian variable convention). We
//! commit to each row independently with a Pedersen vector commitment over
//! shared column generators. To open at a point (col_vars ++ row_vars):
//!   - the prover reveals `y = eq(row_vars)^T * M`, a single combined row
//!     (length 2^n_col) -- this is NOT hiding, only binding: soundness
//!     relies on the discrete-log binding of the Pedersen commitment, not
//!     on secrecy of intermediate values. Sufficient for this prototype,
//!     which targets a real *sound* verifier, not zero-knowledge.
//!   - the verifier checks (a) the row commitments, linearly combined by
//!     eq(row_vars), equal a fresh commitment to the revealed y, and
//!     (b) <y, eq(col_vars)> equals the claimed evaluation.
//
// ---------------------------------------------------------------------------
// DELETION ASSESSED AND NOT TAKEN — 2026-08-06, the BN254-family deletion pass
//
// This module is the last edge holding `ark-ec` in `zkml-proto`'s dependency
// table, and retiring it was the stated prize of that pass:
// TCB_SPLIT_MAP.md §8.4 measured "`pcs` is used in PRODUCTION by only three
// live modules and only for two TYPES (`cast`, `wide_exp`, `requantize` name
// `MatrixCommitment`/`PcsParams` in signatures) … so `ark-ec`/`ark-std` can
// leave the tree with the family."
//
// **THAT MEASUREMENT IS WRONG, and the pass re-measured it after deleting the
// family it was conditioned on.** With `attention`/`block`/`model`/
// `llama_mixed`/`llama_block`/`gpt2_*`/`layernorm` gone and `rmsnorm`/`mixed`
// gutted, the remaining non-test sites naming `MatrixCommitment` / `PcsParams`
// / `EvalProof` / `CurveGroup`, per module:
//
//     matmul 35   reduce 34   hadamard 15   gkr 15   rope 13
//     lookup 12   transpose 12   wide_exp 12   requantize 12
//     hash_pcs 7   cast 3                                 = 170 sites, 11 modules
//
// §8.4 counted three of those eleven. The seven it missed (`matmul`, `reduce`,
// `hadamard`, `rope`, `lookup`, `transpose`, `gkr`) are the BN254-era
// PRIMITIVES — and they are exactly the eight `verify_*` §8.4 itself listed as
// "blocked … alive under the COMPILED root set". The base family was only ONE
// of the two things keeping them alive.
//
// THE SECOND, AND THE REASON THIS STAYS: `hash_pcs::HyraxPcs` is the second
// `MultilinearPcs` backend, and it is built on this module. Eleven differential
// gates run their argument on BOTH backends and would lose the Hyrax arm:
//
//     stark::mlp::base::  chained_matmul_verifies_and_rejects_under_hyrax_bn254
//                  two_layer_commit_nothing_chains_under_hyrax_bn254
//                  mixed_mlp_spine_verifies_and_rejects_under_hyrax_bn254
//                  mixed_mlp_spine_silu_table_must_be_silu_bn254
//     stark::attn::base:: attention_inner_verifies_and_rejects_under_hyrax_bn254
//                  attention_inner_exp_table_must_be_the_exponential_bn254
//                  canonical_exp_shape_bn254 / canonical_exp_fails_closed_bn254
//     stark::norm:: rmsnorm_chained_verifies_and_rejects_under_hyrax_bn254
//                  rope_chained_verifies_and_rejects_under_hyrax_bn254
//     stark::block::attention_block_verifies_and_rejects_under_hyrax_bn254
//
// `stark::mlp::base` and `stark::block` are census bucket (C) — PROTECTED reference
// implementations — and `src/cast.rs`'s own refusal record names
// `mixed_mlp_spine_silu_table_must_be_silu_bn254` as one of five live forgery
// gates that must not be lost. `stark::block`'s (C) citation is literally "the
// only end-to-end attention-block gate that runs on BOTH PCS backends".
// Deleting this module deletes the second backend, so it deletes all eleven.
//
// VERDICT: NOT TAKEN. `ark-ec` stays, and this comment is the edge that holds
// it. The pass that removes it is a different piece of work with a different
// shape — de-genericise the eleven modules over `MultilinearPcs` instead of
// `CurveGroup`, so the Ligero arm keeps a partner to be differential against,
// and only then drop the Pedersen one. Doing it as a deletion is
// coverage-NEGATIVE by eleven gates.
//
// AND THERE IS A SECOND, INDEPENDENT REASON, which holds even if all of the
// above were resolved. `cargo tree -i ark-ec` on the post-deletion tree:
//
//     ark-ec v0.6.0 (vendor/ark-ec-0.6.0)
//     ├── ark-bn254 v0.6.0            -> zkml-proto  (and [dev-dependencies])
//     ├── ark-crypto-primitives v0.6.0 -> zkml-proto
//     └── zkml-proto
//
// Deleting this module removes only the third arrow. `ark-bn254` stays because
// ~30 test modules pin `Dyadic` against a SECOND FIELD on purpose --
// `zkml-reduction/Cargo.toml` states that policy in as many words -- and
// `ark-bn254` depends on `ark-ec` regardless. Same for `ark-std`: it is a
// transitive dependency of `ark-ff`, so it cannot leave the build graph at all;
// moving it to `[dev-dependencies]` would shrink the direct table and nothing
// else. (Its production footprint is already tiny: 6 files outside
// `#[cfg(test)]` -- this module, two `stark_*` synthetic builders via
// `ark_std::rand::Rng`, and two `src/bin/` probes via `test_rng`.)
//
// So "delete `pcs` and `ark-ec`/`ark-std` leave the dependency graph" is false
// twice over: the eleven-gate cost is the near reason, and the `ark-bn254` /
// `ark-ff` edges are the far one.
// ---------------------------------------------------------------------------

use ark_ec::CurveGroup;
use ark_ff::{One, PrimeField, Zero};
use ark_std::rand::Rng;
use rayon::prelude::*;

/// eq(r)[i] = product_j ( r_j if bit_j(i)==1 else 1-r_j ), little-endian,
/// matching `DenseMultilinearExtension`'s indexing (bit0 = r[0]).
pub use crate::goldilocks::eq_weights as eq_evals;

#[derive(Clone)]
pub struct PcsParams<G: CurveGroup> {
    pub col_generators: Vec<G::Affine>, // length 2^n_col
}

pub fn setup<G: CurveGroup, R: Rng>(n_col: usize, rng: &mut R) -> PcsParams<G> {
    // normalize_batch below is internally parallel under arkworks'
    // `parallel` feature -- it must not be the call that implicitly
    // builds rayon's global pool with default (too-small) worker stacks.
    crate::backend::ensure_parallel_pool();
    let generators: Vec<G> = (0..(1usize << n_col)).map(|_| G::rand(rng)).collect();
    PcsParams {
        col_generators: G::normalize_batch(&generators),
    }
}

/// One master generator list from which every row width's params are
/// PREFIXES. With prefix-shared generators, appending zero columns to a
/// row leaves its Pedersen commitment unchanged (zero exponents
/// contribute the identity), which makes two things free:
/// - padding real-model dimensions (768 -> 1024, 50257 -> 65536) is
///   commitment-invariant, and
/// - bias columns / public constant matrices can be added to committed
///   activations purely homomorphically across widths.
pub struct MasterParams<G: CurveGroup> {
    generators: Vec<G::Affine>,
}

pub fn master_setup<G: CurveGroup, R: Rng>(max_n_col: usize, rng: &mut R) -> MasterParams<G> {
    MasterParams { generators: setup::<G, R>(max_n_col, rng).col_generators }
}

impl<G: CurveGroup> MasterParams<G> {
    /// Width-2^n_col params sharing this master's generator prefix.
    pub fn width(&self, n_col: usize) -> PcsParams<G> {
        assert!(
            (1usize << n_col) <= self.generators.len(),
            "master generator list too short for width 2^{n_col}"
        );
        PcsParams { col_generators: self.generators[..(1usize << n_col)].to_vec() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixCommitment<G: CurveGroup> {
    pub row_commitments: Vec<G>, // length 2^n_row
    pub n_row: usize,
    pub n_col: usize,
}

/// Binds a commitment into the Fiat-Shamir transcript. Must be called
/// before deriving any challenge that depends on what was committed --
/// otherwise a prover could adaptively pick the witness after learning
/// the challenge.
pub fn absorb_commitment<G: CurveGroup>(
    transcript: &mut crate::transcript::Transcript,
    commitment: &MatrixCommitment<G>,
) {
    for c in &commitment.row_commitments {
        let mut bytes = Vec::new();
        c.serialize_compressed(&mut bytes).expect("serialization is infallible for in-memory buffers");
        transcript.absorb_bytes(&bytes);
    }
}

fn commit_row<G: CurveGroup>(params: &PcsParams<G>, row: &[G::ScalarField]) -> G {
    crate::backend::msm::<G>(&params.col_generators[..row.len()], row)
}

pub fn commit<G: CurveGroup>(
    params: &PcsParams<G>,
    evals: &[G::ScalarField],
    n_row: usize,
    n_col: usize,
) -> MatrixCommitment<G> {
    assert_eq!(evals.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();
    // One batched MSM over shared bases for the whole matrix: on GPU
    // this is a single kernel launch with the generators converted once
    // (per-row dispatch was slower than CPU from launch/conversion
    // overhead); on CPU the backend fans rows out with rayon.
    let row_commitments = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch::<G>(&params.col_generators, evals, 1usize << n_row)
    });
    MatrixCommitment {
        row_commitments,
        n_row,
        n_col,
    }
}

/// Commits `k` same-width matrices in ONE backend dispatch (lever #3,
/// batched witness commits): matrices whose values are independent
/// witness data (per-head z/O/S tensors) concatenate row-wise into a
/// single shared-bases MSM launch. Measured on the RTX 4090 (run-11
/// probe): 4.4x for the model-width class, 1.8x for ff-width; TINY
/// widths (<= 2^7) batch poorly on GPU (64-point sub-MSMs) and stay on
/// the per-matrix path, where the CPU small-grid MSM already wins.
/// Bit-identical to committing each matrix separately.
pub fn commit_many<G: CurveGroup>(
    params: &PcsParams<G>,
    matrices: &[&[G::ScalarField]],
    n_row_vars: usize,
    n_col: usize,
) -> Vec<MatrixCommitment<G>> {
    let rows = 1usize << n_row_vars;
    for m in matrices {
        assert_eq!(m.len(), rows << n_col, "matrix shape mismatch");
    }
    crate::backend::ensure_parallel_pool();

    // Tiny widths: per-matrix dispatch (CPU small-grid path) is faster
    // than one GPU launch of many tiny sub-MSMs.
    const MIN_BATCH_COL_VARS: usize = 8;
    if n_col < MIN_BATCH_COL_VARS {
        return matrices.iter().map(|m| commit(params, m, n_row_vars, n_col)).collect();
    }

    let concat: Vec<G::ScalarField> = matrices.iter().flat_map(|m| m.iter().copied()).collect();
    let all_rows = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch::<G>(&params.col_generators, &concat, rows * matrices.len())
    });
    all_rows
        .chunks(rows)
        .map(|c| MatrixCommitment { row_commitments: c.to_vec(), n_row: n_row_vars, n_col })
        .collect()
}

/// `commit`, but straight from small-alphabet dyadic values (FP8/BF16
/// weights and embeddings) without materializing the field-element matrix
/// on the host. The backend's GPU path ships the packed bits (1-2 bytes
/// per element) and expands them on device from a cached embedding table;
/// the CPU path expands through the same table (dyadic.rs). Both are
/// bit-identical to `commit` over `to_field`-converted values.
pub fn commit_dyadic<T, G>(params: &PcsParams<G>, values: &[T], n_row: usize, n_col: usize) -> MatrixCommitment<G>
where
    T: crate::dyadic::Dyadic + Send + Sync,
    G: CurveGroup,
{
    assert_eq!(values.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();
    let row_commitments = crate::profile::timed("pcs.commit", || {
        crate::backend::msm_batch_dyadic::<T, G>(&params.col_generators, values, 1usize << n_row)
    });
    MatrixCommitment {
        row_commitments,
        n_row,
        n_col,
    }
}

#[derive(Clone, Debug)]
pub struct EvalProof<F: PrimeField> {
    pub combined_row: Vec<F>, // y, length 2^n_col
}

/// point = [col_vars (n_col of them) ++ row_vars (n_row of them)], matching
/// `DenseMultilinearExtension::evaluate`'s variable order.
pub fn open<F: PrimeField>(
    evals: &[F],
    n_row: usize,
    n_col: usize,
    point: &[F],
) -> (F, EvalProof<F>) {
    assert_eq!(point.len(), n_row + n_col);
    crate::backend::ensure_parallel_pool();
    crate::profile::timed("pcs.open_field", || {
        let (col_vars, row_vars) = point.split_at(n_col);
        let row_len = 1usize << n_col;
        let l = eq_evals(row_vars); // length 2^n_row

        // Each output entry is an independent weighted sum down its column.
        // Serial below the parallel threshold: at M=1 decode (n_row=0) the
        // inner loop is length 1 over `row_len` columns, so rayon dispatch
        // dominates the arithmetic (8725 of these per token). Bit-identical.
        let combine = |j: usize| {
            let mut acc = F::zero();
            for (row_idx, weight) in l.iter().enumerate() {
                acc += *weight * evals[row_idx * row_len + j];
            }
            acc
        };
        let combined_row: Vec<F> = if row_len >= crate::backend::par_min() {
            (0..row_len).into_par_iter().map(combine).collect()
        } else {
            (0..row_len).map(combine).collect()
        };

        let col_eq = eq_evals(col_vars);
        let claimed_eval: F = if row_len >= crate::backend::par_min() {
            combined_row.par_iter().zip(col_eq.par_iter()).map(|(a, b)| *a * b).sum()
        } else {
            combined_row.iter().zip(col_eq.iter()).map(|(a, b)| *a * b).sum()
        };

        (claimed_eval, EvalProof { combined_row })
    })
}

/// `open`, but reading the matrix from packed small-alphabet dyadic bits:
/// the combined-row computation (the expensive full-matrix pass) runs
/// through `backend::row_combine_dyadic`, which is GPU-served for large
/// matrices and bit-identical to the field-eval path.
pub fn open_dyadic<T, F>(values: &[T], n_row: usize, n_col: usize, point: &[F]) -> (F, EvalProof<F>)
where
    T: crate::dyadic::Dyadic + Send + Sync,
    F: PrimeField,
{
    assert_eq!(point.len(), n_row + n_col);
    assert_eq!(values.len(), 1usize << (n_row + n_col));
    crate::backend::ensure_parallel_pool();
    crate::profile::timed("pcs.open", || {
        let (col_vars, row_vars) = point.split_at(n_col);
        let l = eq_evals(row_vars);
        let combined_row = crate::backend::row_combine_dyadic(values, 1usize << n_row, 1usize << n_col, &l);

        let col_eq = eq_evals(col_vars);
        let claimed_eval: F = if combined_row.len() >= crate::backend::par_min() {
            combined_row.par_iter().zip(col_eq.par_iter()).map(|(a, b)| *a * b).sum()
        } else {
            combined_row.iter().zip(col_eq.iter()).map(|(a, b)| *a * b).sum()
        };

        (claimed_eval, EvalProof { combined_row })
    })
}

// **`PcsError` lives in `zkml_reduction::pcs`** and is re-exported here. It is
// the ONE item of this module in the auditor's TCB, and it crossed for TYPE
// CLOSURE rather than for its own sake: `hadamard::HadamardError` wraps it in
// three variants, so `hadamard::verify_chained`/`verify_chained_ext` could not
// move until it had. `MatrixCommitment`, `PcsParams`, `commit`, `open` and
// `verify` deliberately did NOT follow: they are generic over
// `ark_ec::CurveGroup` and `setup` draws from an `ark_std` RNG, so moving them
// would add two crates to the auditor's dependency allowlist for a family
// `DEAD_CODE_CENSUS.md` records as PRODUCTION-DEAD. See TCB_SPLIT_MAP.md §5.2
// step 2b.
pub use zkml_reduction::pcs::PcsError;

// --- deferred (batched) binding checks -------------------------------
//
// A transformer verify makes thousands of openings, each paying a small
// binding MSM (50% of verify wall time, measured). All binding checks
// are Pedersen equalities over the same handful of generator sets, so a
// verifier may DEFER them and check one random linear combination at
// the end: with rho unpredictable to the prover, a single forged
// opening makes the folded equality fail except with probability
// ~|checks|/|F|. The eval check (b) stays immediate -- it's cheap field
// arithmetic and keeps error reporting local.
//
// Activation is scoped and explicit: `BatchGuard::activate()` makes
// every `pcs::verify` on this thread defer its binding check until
// `guard.finalize(transcript)`. Dropping the guard without finalizing
// panics -- silently skipping soundness checks must be impossible.

struct DeferredCheck<G: CurveGroup> {
    rows: Vec<G>,
    l: Vec<G::ScalarField>,
    y: Vec<G::ScalarField>,
}

struct BatchGroup<G: CurveGroup> {
    gens: Vec<G::Affine>,
    checks: Vec<DeferredCheck<G>>,
}

struct OpeningBatch<G: CurveGroup> {
    groups: Vec<BatchGroup<G>>,
}

impl<G: CurveGroup> OpeningBatch<G> {
    fn push(&mut self, params: &PcsParams<G>, commitment: &MatrixCommitment<G>, l: &[G::ScalarField], y: &[G::ScalarField]) {
        // Group by generator-set CONTENT. Pointer identity is NOT a safe
        // key: short-lived params clones (e.g. inside a per-block
        // reduce::BindingBatch) can be freed and a different same-width
        // set reallocated at the same address, which would fold a check
        // with the wrong bases. Groups are few, so a linear scan with a
        // same-length content compare is cheap.
        let gens = &params.col_generators;
        let idx = match self
            .groups
            .iter()
            .position(|g| g.gens.len() == gens.len() && (g.gens.as_ptr() == gens.as_ptr() || g.gens == *gens))
        {
            Some(i) => i,
            None => {
                self.groups.push(BatchGroup { gens: gens.clone(), checks: Vec::new() });
                self.groups.len() - 1
            }
        };
        self.groups[idx].checks.push(DeferredCheck {
            rows: commitment.row_commitments.clone(),
            l: l.to_vec(),
            y: y.to_vec(),
        });
    }

    /// The folded check: sum_i rho^i * <l_i, rows_i>  ==  sum_groups
    /// MSM(gens_g, sum_{i in g} rho^i * y_i).
    fn check(&self, transcript: &mut crate::transcript::Transcript) -> Result<(), PcsError> {
        if self.groups.is_empty() {
            return Ok(());
        }
        crate::backend::ensure_parallel_pool();
        let rho: G::ScalarField = transcript.challenge_field_element();

        let mut lhs_points: Vec<G> = Vec::new();
        let mut lhs_scalars: Vec<G::ScalarField> = Vec::new();
        let mut rhs = G::zero();
        let mut power = G::ScalarField::one();
        for group in &self.groups {
            let mut folded_y = vec![G::ScalarField::zero(); group.gens.len()];
            for check in &group.checks {
                power *= rho;
                lhs_points.extend_from_slice(&check.rows);
                lhs_scalars.extend(check.l.iter().map(|w| power * w));
                for (acc, yj) in folded_y.iter_mut().zip(check.y.iter()) {
                    *acc += power * yj;
                }
            }
            rhs += crate::backend::msm::<G>(&group.gens, &folded_y);
        }
        let lhs_bases = G::normalize_batch(&lhs_points);
        let lhs = crate::backend::msm::<G>(&lhs_bases, &lhs_scalars);
        if lhs == rhs {
            Ok(())
        } else {
            Err(PcsError::CommitmentMismatch)
        }
    }
}

thread_local! {
    static ACTIVE_BATCH: std::cell::RefCell<Option<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(None) };
}

/// Scoped activation of deferred binding checks (see module notes above).
pub struct BatchGuard<G: CurveGroup> {
    finalized: bool,
    _curve: std::marker::PhantomData<G>,
}

impl<G: CurveGroup> BatchGuard<G> {
    pub fn activate() -> Self {
        ACTIVE_BATCH.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none(), "an OpeningBatch is already active on this thread");
            *slot = Some(Box::new(OpeningBatch::<G> { groups: Vec::new() }));
        });
        BatchGuard { finalized: false, _curve: std::marker::PhantomData }
    }

    /// Runs the single folded binding check over every deferred opening.
    /// `rho` is drawn from the transcript AFTER all proof data has been
    /// absorbed, so a forger would have to beat a challenge that depends
    /// on their forgery.
    pub fn finalize(mut self, transcript: &mut crate::transcript::Transcript) -> Result<(), PcsError> {
        self.finalized = true;
        let batch = ACTIVE_BATCH
            .with(|slot| slot.borrow_mut().take())
            .expect("guard is active, so the slot is occupied");
        let batch = batch.downcast::<OpeningBatch<G>>().expect("slot holds the curve this guard activated");
        batch.check(transcript)
    }

    /// Drops the deferred checks WITHOUT running them. Only valid on
    /// paths where verification has already failed for another reason.
    pub fn dismiss(mut self) {
        self.finalized = true;
        ACTIVE_BATCH.with(|slot| slot.borrow_mut().take());
    }
}

impl<G: CurveGroup> Drop for BatchGuard<G> {
    fn drop(&mut self) {
        if !self.finalized {
            ACTIVE_BATCH.with(|slot| slot.borrow_mut().take());
            if !std::thread::panicking() {
                panic!("BatchGuard dropped without finalize(): deferred binding checks never ran");
            }
        }
    }
}

pub fn verify<G: CurveGroup>(
    params: &PcsParams<G>,
    commitment: &MatrixCommitment<G>,
    point: &[G::ScalarField],
    claimed_eval: G::ScalarField,
    proof: &EvalProof<G::ScalarField>,
) -> Result<(), PcsError> {
    let (col_vars, row_vars) = point.split_at(commitment.n_col);
    let l = eq_evals(row_vars);

    // (a) binding check: combining the published row commitments by `l`
    // must equal a fresh commitment to the revealed `y`. These group ops
    // (a 2^n_row scalar-mul sum + a 2^n_col MSM) are the verifier's MSM
    // cost, profiled separately from the field-side eval check. Under an
    // active BatchGuard the check is deferred into one folded MSM.
    let deferred = ACTIVE_BATCH.with(|slot| {
        if let Some(batch) = slot.borrow_mut().as_mut() {
            if let Some(batch) = batch.downcast_mut::<OpeningBatch<G>>() {
                batch.push(params, commitment, &l, &proof.combined_row);
                return true;
            }
        }
        false
    });
    if !deferred {
        let binding_ok = crate::profile::timed("pcs.vopen", || {
            let combined_commitment: G = commitment
                .row_commitments
                .iter()
                .zip(l.iter())
                .map(|(c, w)| *c * w)
                .sum();
            let fresh_commitment = commit_row(params, &proof.combined_row);
            combined_commitment == fresh_commitment
        });
        if !binding_ok {
            return Err(PcsError::CommitmentMismatch);
        }
    }

    // (b) the revealed y must actually evaluate to the claimed value.
    let col_eq = eq_evals(col_vars);
    let recomputed: G::ScalarField = proof
        .combined_row
        .iter()
        .zip(col_eq.iter())
        .map(|(a, b)| *a * b)
        .sum();
    if recomputed != claimed_eval {
        return Err(PcsError::EvalMismatch);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    use ark_std::test_rng;

    fn setup_instance(n_row: usize, n_col: usize) -> (PcsParams<G1Projective>, Vec<Fr>) {
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_col, &mut rng);
        let evals: Vec<Fr> = (0..(1usize << (n_row + n_col))).map(|_| Fr::rand(&mut rng)).collect();
        (params, evals)
    }

    #[test]
    fn honest_open_verifies_and_matches_mle_evaluation() {
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();

        let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);

        // Cross-check against the actual MLE evaluation (ark-poly is our
        // independent source of truth for what "the right answer" is).
        let mle = DenseMultilinearExtension::from_evaluations_slice(n_row + n_col, &evals);
        assert_eq!(mle.evaluate(&point), claimed_eval);

        assert!(verify(&params, &commitment, &point, claimed_eval, &proof).is_ok());
    }

    #[test]
    fn commit_dyadic_matches_commit_of_expanded_values() {
        use crate::dyadic::Dyadic;
        use crate::fp8::Fp8;

        // 2^12 scalars: past the GPU routing threshold, so on a cuda
        // build this checks the device expand path produces the same
        // commitment as host expansion.
        let (n_row, n_col) = (4usize, 8usize);
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_col, &mut rng);
        let values: Vec<Fp8> =
            (0..(1usize << (n_row + n_col))).map(|i| Fp8::from_bits(((i as u64).wrapping_mul(0x9E3779B9) & 0xFF) as u32)).collect();
        let expanded: Vec<Fr> = values.iter().map(|v| v.to_field()).collect();

        let via_dyadic = commit_dyadic(&params, &values, n_row, n_col);
        let reference = commit(&params, &expanded, n_row, n_col);
        assert_eq!(via_dyadic, reference);
    }

    #[test]
    fn commit_many_matches_per_matrix_commits() {
        let mut rng = test_rng();
        // Width 2^8 exercises the concatenated batch path; width 2^3 the
        // tiny-width per-matrix fallback.
        for n_col in [8usize, 3] {
            let params = setup::<G1Projective, _>(n_col, &mut rng);
            let n_row_vars = 2;
            let mats: Vec<Vec<Fr>> = (0..5)
                .map(|_| (0..(1usize << (n_row_vars + n_col))).map(|_| Fr::rand(&mut rng)).collect())
                .collect();
            let refs: Vec<&[Fr]> = mats.iter().map(|m| m.as_slice()).collect();
            let batched = commit_many(&params, &refs, n_row_vars, n_col);
            for (m, b) in mats.iter().zip(batched.iter()) {
                assert_eq!(*b, commit(&params, m, n_row_vars, n_col));
            }
        }
    }

    #[test]
    fn tampered_combined_row_is_rejected() {
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (claimed_eval, mut proof) = open(&evals, n_row, n_col, &point);

        proof.combined_row[0] += Fr::from(1u64);

        let result = verify(&params, &commitment, &point, claimed_eval, &proof);
        assert_eq!(result, Err(PcsError::CommitmentMismatch));
    }

    #[test]
    fn tampered_claimed_eval_is_rejected() {
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);

        let lied_eval = claimed_eval + Fr::from(1u64);
        let result = verify(&params, &commitment, &point, lied_eval, &proof);
        assert_eq!(result, Err(PcsError::EvalMismatch));
    }

    #[test]
    fn opening_against_a_different_commitment_is_rejected() {
        // NOTE: ark_std::test_rng() is deterministically seeded, so two
        // independent calls that perform the same sequence of draws would
        // produce identical output. Draw everything from one continuing
        // RNG so `other_evals` is actually different from `evals`.
        let (n_row, n_col) = (2, 3);
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_col, &mut rng);
        let evals: Vec<Fr> = (0..(1usize << (n_row + n_col))).map(|_| Fr::rand(&mut rng)).collect();
        let other_evals: Vec<Fr> = (0..(1usize << (n_row + n_col))).map(|_| Fr::rand(&mut rng)).collect();
        assert_ne!(evals, other_evals, "test fixture sanity check");

        let wrong_commitment = commit(&params, &other_evals, n_row, n_col);
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);

        let result = verify(&params, &wrong_commitment, &point, claimed_eval, &proof);
        assert_eq!(result, Err(PcsError::CommitmentMismatch));
    }

    #[test]
    fn absorbing_different_commitments_diverges_transcript_challenges() {
        use crate::transcript::Transcript;

        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(3, &mut rng);
        let evals: Vec<Fr> = (0..(1usize << (2 + 3))).map(|_| Fr::rand(&mut rng)).collect();
        let other_evals: Vec<Fr> = (0..(1usize << (2 + 3))).map(|_| Fr::rand(&mut rng)).collect();

        let commitment_a = commit(&params, &evals, 2, 3);
        let commitment_b = commit(&params, &other_evals, 2, 3);

        let mut t1 = Transcript::new(b"absorb-test");
        absorb_commitment(&mut t1, &commitment_a);
        let c1: Fr = t1.challenge_field_element();

        let mut t2 = Transcript::new(b"absorb-test");
        absorb_commitment(&mut t2, &commitment_b);
        let c2: Fr = t2.challenge_field_element();

        assert_ne!(c1, c2, "different commitments must yield different downstream challenges");
    }

    #[test]
    fn batched_openings_accept_valid_and_match_immediate_mode() {
        // Several openings at two widths, deferred behind a BatchGuard:
        // each verify() must pass its immediate eval check, and the single
        // folded binding check at finalize() must accept.
        let mut rng = test_rng();
        let master = master_setup::<G1Projective, _>(4, &mut rng);
        let params_a = master.width(3);
        let params_b = master.width(4);

        let guard = BatchGuard::<G1Projective>::activate();
        for (n_row, n_col, params) in [(2usize, 3usize, &params_a), (1, 4, &params_b), (2, 3, &params_a)] {
            let evals: Vec<Fr> = (0..(1usize << (n_row + n_col))).map(|_| Fr::rand(&mut rng)).collect();
            let commitment = commit(params, &evals, n_row, n_col);
            let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
            let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);
            assert!(verify(params, &commitment, &point, claimed_eval, &proof).is_ok());
        }
        let mut transcript = crate::transcript::Transcript::new(b"batch-test");
        assert!(guard.finalize(&mut transcript).is_ok());
    }

    #[test]
    fn batched_openings_catch_binding_forgery_at_finalize() {
        // Tamper the revealed row AND recompute the claimed eval so the
        // immediate eval check passes -- only the (deferred) binding check
        // can catch this, so it must surface at finalize().
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);
        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (_, mut proof) = open(&evals, n_row, n_col, &point);
        proof.combined_row[0] += Fr::from(1u64);
        let col_eq = eq_evals(&point[..n_col]);
        let forged_eval: Fr = proof.combined_row.iter().zip(col_eq.iter()).map(|(a, b)| *a * b).sum();

        // Immediate mode rejects it outright (fixture sanity).
        assert_eq!(verify(&params, &commitment, &point, forged_eval, &proof), Err(PcsError::CommitmentMismatch));

        let guard = BatchGuard::<G1Projective>::activate();
        assert!(verify(&params, &commitment, &point, forged_eval, &proof).is_ok(), "binding is deferred");
        let mut transcript = crate::transcript::Transcript::new(b"batch-test");
        assert_eq!(guard.finalize(&mut transcript), Err(PcsError::CommitmentMismatch));
    }

    #[test]
    fn batched_mode_still_rejects_bad_eval_immediately() {
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);
        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);

        let guard = BatchGuard::<G1Projective>::activate();
        let result = verify(&params, &commitment, &point, claimed_eval + Fr::from(1u64), &proof);
        assert_eq!(result, Err(PcsError::EvalMismatch));
        let mut transcript = crate::transcript::Transcript::new(b"batch-test");
        assert!(guard.finalize(&mut transcript).is_ok(), "the one deferred binding check is genuine");
    }

    #[test]
    #[should_panic(expected = "without finalize")]
    fn dropping_an_unfinalized_batch_guard_panics() {
        let (n_row, n_col) = (2, 3);
        let (params, evals) = setup_instance(n_row, n_col);
        let commitment = commit(&params, &evals, n_row, n_col);
        let mut rng = test_rng();
        let point: Vec<Fr> = (0..(n_row + n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let (claimed_eval, proof) = open(&evals, n_row, n_col, &point);

        let guard = BatchGuard::<G1Projective>::activate();
        let _ = verify(&params, &commitment, &point, claimed_eval, &proof);
        drop(guard); // deferred check silently skipped -> must panic
    }

    #[test]
    fn zero_padding_is_commitment_invariant_under_prefix_generators() {
        // The property the whole real-model padding/bias plan rests on:
        // committing a row at width 8, and the same row zero-padded to
        // width 16, yields the SAME group element when both widths'
        // generators are prefixes of one master list.
        let mut rng = test_rng();
        let master = master_setup::<G1Projective, _>(4, &mut rng);
        let params_8 = master.width(3);
        let params_16 = master.width(4);

        let row: Vec<Fr> = (0..8).map(|_| Fr::rand(&mut rng)).collect();
        let mut padded = row.clone();
        padded.resize(16, Fr::from(0u64));

        let c_narrow = commit(&params_8, &row, 0, 3);
        let c_wide = commit(&params_16, &padded, 0, 4);
        assert_eq!(c_narrow.row_commitments[0], c_wide.row_commitments[0]);

        // And openings verify at the wide width against the wide params
        // (padding changes the MLE's variable count, not its soundness).
        let point: Vec<Fr> = (0..4).map(|_| Fr::rand(&mut rng)).collect();
        let (v, proof) = open(&padded, 0, 4, &point);
        assert!(verify(&params_16, &c_wide, &point, v, &proof).is_ok());
    }

    #[test]
    fn homomorphic_property_holds_for_row_commitments() {
        // Directly exercises the additive-homomorphism argument from our
        // design discussion: committing to a sum of two rows equals the
        // group-sum of their individual commitments.
        let n_col = 3;
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(n_col, &mut rng);

        let row_a: Vec<Fr> = (0..(1usize << n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let row_b: Vec<Fr> = (0..(1usize << n_col)).map(|_| Fr::rand(&mut rng)).collect();
        let row_sum: Vec<Fr> = row_a.iter().zip(row_b.iter()).map(|(a, b)| *a + b).collect();

        let commit_a = commit_row(&params, &row_a);
        let commit_b = commit_row(&params, &row_b);
        let commit_sum = commit_row(&params, &row_sum);

        assert_eq!(commit_a + commit_b, commit_sum);
    }
}
