//! **`stark::train::ext`'s NINETEENTH verifier** — TCB_SPLIT_MAP.md §5.2 step 5's
//! last item, and §8.5's "blocked on `stark::norm`".
//!
//! HUB 2 moved eighteen of `stark::train::ext`'s nineteen `verify_*`;
//! `verify_drmsnorm_matrix_chained_ext` stayed because its signature named
//! `stark::norm::RmsNormParams` and its body called `reduce::check_rsqrt_approx`,
//! both of which were another workstream's files at the time. Both crossed in
//! the two preceding commits, so it follows them here, body unedited.
//!
//! It lives in its own module rather than in `stark::train::ext` only so the
//! d-RMSNorm block stays one readable unit; `zkml_proto::stark::train::ext`
//! re-exports it under its old path, and `resident::reduce::verify_drmsnorm_reduce`
//! — its three-line delegation, the twelfth and last of that file's `verify_*` —
//! goes with it.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::stark::attn::ext::{verify_batch_n_multi_ext, BatchNMultiProofExt};
use crate::stark::train::ext::{eq_ext, lift};
use crate::transcript::Transcript;
use crate::wide::pow2;

type B = Goldilocks;
type E = crate::goldilocks::Ext;


// ---------------------------------------------------------------------------
// d-RMSNorm: the VJP of a per-row RMSNorm `y = x·r`, `r = rsqrt(mean(x²)+eps)`.
// With `grad_n` = grad w.r.t. the output `y`, `dot_r = ⟨grad_n_r, x_r⟩`, and
// `N = 2^n_col` the row width:
//     grad_x_i = r_row·grad_n_i − (r³/N)_row·dot_row·x_i.
// A `grad_x`-claim (S×N, from downstream) reduces to a `grad_n`-claim + an
// `x`-claim (the forward input, opens committed x). Soundness pins:
//   (a) r_r is the rsqrt of the SAME committed x — reveal `sum_sq_r`, publicly
//       rsqrt-check it, and bind `sum_sq` to x by an RLC-over-rows
//       `Σ_r eq(τ_a,r)·Σ_c x²  = prove3(eq_row, x, x)` (mirrors the forward);
//   (d) `dot_r = ⟨grad_n_r, x_r⟩` by an RLC `Σ_r eq(τ_d,r)·dot_r =
//       prove3(eq_row, grad_n, x)`;
//   (b) `grad_x(ρ) = Term1 − Term2` where `Term1 = Σ_i (eq_ρ·r_row)·grad_n_i`
//       (revealed `t1`) and `Term2 = Σ_i (eq_ρ·(r³/N)·dot_row)·x_i` — each a
//       public-weight product sum-check reducing to grad_n / x.
// The two grad_n-claims (Term1 + dot) batch; the three x-claims (sum_sq + dot +
// Term2) batch. Structurally the backward twin of
// `prove_rmsnorm_matrix_chained_ext`.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DrmsNormMatrixProofExt {
    pub sum_sq: Vec<B>,
    pub r_magnitude: Vec<u64>,
    pub dot: Vec<B>, // per-row ⟨grad_n, x⟩ (revealed, bound by (d))
    pub t1: E,       // Term1(ρ) (revealed; Term2 = t1 − grad_x(ρ))
    pub sumsq3: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub x_final_ss: E,
    pub dot3: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub gn_final_dot: E,
    pub x_final_dot: E,
    pub t1_sumcheck: crate::sumcheck_ext::SumcheckExtProof,
    pub gn_final_t1: E,
    pub t2_sumcheck: crate::sumcheck_ext::SumcheckExtProof,
    pub x_final_t2: E,
    /// CLAIM-PLUMBING FUSION: grad_n (Term1, dot) and x (sum_sq, dot, Term2)
    /// share the arity `n_vars`, so their former `batch_two` + `batch_n` pair
    /// is ONE batched-instances walk — instance 0 = grad_n, 1 = x.
    pub gnx_batch: BatchNMultiProofExt,
}

/// Reduce a `grad_x` claim (S×N, `p.n_col` per-row cols, `n_row_vars` rows) to a
/// `grad_n`-claim + an `x`-claim. `grad_n_evals`/`x_evals` are S×N; `x_real` the
/// prover's real inputs (for the rsqrt analysis). Returns (grad_n-claim, x-claim).

/// Verifier for `prove_drmsnorm_matrix_chained_ext`. Returns (grad_n-claim, x-claim).
#[allow(clippy::too_many_arguments)]
pub fn verify_drmsnorm_matrix_chained_ext(
    p: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DrmsNormMatrixProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    use crate::sumcheck_ext::{eval_ext_mle, verify3_ext, verify_ext};
    // §5.6 ROW 5, THE TWIN. Same defect as `verify_rmsnorm_matrix_chained_ext`
    // and one worse: this one also spends `pow2(-(n_col as i32))` below, which is
    // a **release** panic at `n_col >= 1024`, not just a debug shift overflow.
    if !p.is_admissible() || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM {
        return None;
    }
    let n_col = p.n_col;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    let n_vars = n_row_vars + n_col;
    if grad_x_claim.point.len() != n_vars
        || proof.sum_sq.len() != rows
        || proof.r_magnitude.len() != rows
        || proof.dot.len() != rows
    {
        return None;
    }
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));

    // Per-row rsqrt correctness (public check on revealed sum_sq_r, r_r).
    let mut r_field = Vec::with_capacity(rows);
    for r in 0..rows {
        let s_field = proof.sum_sq[r] * inv_n + eps_field;
        if !crate::rsqrt::check_rsqrt_approx(
            s_field, proof.r_magnitude[r], p.r_frac, ms_frac, p.accuracy_bits, p.s_mag_bits::<B>(),
        ) {
            return None;
        }
        r_field.push(crate::wide::fixed_point_to_field::<B>(false, proof.r_magnitude[r], p.r_frac));
    }
    let c_r: Vec<B> = (0..rows).map(|r| r_field[r] * r_field[r] * r_field[r] * inv_n * proof.dot[r]).collect();

    transcript.absorb_field_elements(&proof.sum_sq);
    transcript.absorb_field_elements(&r_field);
    transcript.absorb_field_elements(&proof.dot);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.t1));

    // (a) sum_sq RLC: claimed = Σ_r eq(τ_a,r)·sum_sq_r.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_a = eq_ext(&tau_a);
    let claimed_ss: E = (0..rows).map(|r| eq_tau_a[r] * lift(proof.sum_sq[r])).sum();
    let (pt_ss, expected_ss) = verify3_ext(claimed_ss, n_vars, &proof.sumsq3, transcript)?;
    let a_ss: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    if expected_ss != eval_ext_mle(&a_ss, &pt_ss) * proof.x_final_ss * proof.x_final_ss {
        return None;
    }
    let x_claim_ss = EvalClaim { point: pt_ss, value: proof.x_final_ss };

    // (d) dot RLC: claimed = Σ_r eq(τ_d,r)·dot_r.
    let tau_d: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_d = eq_ext(&tau_d);
    let claimed_dot: E = (0..rows).map(|r| eq_tau_d[r] * lift(proof.dot[r])).sum();
    let (pt_dot, expected_dot) = verify3_ext(claimed_dot, n_vars, &proof.dot3, transcript)?;
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau_d[i / cols]).collect();
    if expected_dot != eval_ext_mle(&a_dot, &pt_dot) * proof.gn_final_dot * proof.x_final_dot {
        return None;
    }
    let gn_claim_dot = EvalClaim { point: pt_dot.clone(), value: proof.gn_final_dot };
    let x_claim_dot = EvalClaim { point: pt_dot, value: proof.x_final_dot };

    // (b1) Term1 = t1.
    let eq_rho = eq_ext(&grad_x_claim.point);
    let w1: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(r_field[i / cols])).collect();
    let (pt_t1, expected_t1) = verify_ext(proof.t1, n_vars, &proof.t1_sumcheck, transcript)?;
    if expected_t1 != eval_ext_mle(&w1, &pt_t1) * proof.gn_final_t1 {
        return None;
    }
    let gn_claim_t1 = EvalClaim { point: pt_t1, value: proof.gn_final_t1 };

    // (b2) Term2 = t1 − grad_x(ρ).
    let t2 = proof.t1 - grad_x_claim.value;
    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(c_r[i / cols])).collect();
    let (pt_t2, expected_t2) = verify_ext(t2, n_vars, &proof.t2_sumcheck, transcript)?;
    if expected_t2 != eval_ext_mle(&w2, &pt_t2) * proof.x_final_t2 {
        return None;
    }
    let x_claim_t2 = EvalClaim { point: pt_t2, value: proof.x_final_t2 };

    // Mirror the fused claim plumbing: instance 0 = grad_n (2), 1 = x (3).
    let gn_claims = [gn_claim_t1, gn_claim_dot];
    let x_claims = [x_claim_ss, x_claim_dot, x_claim_t2];
    let out = verify_batch_n_multi_ext(n_vars, &[&gn_claims, &x_claims], transcript, &proof.gnx_batch)?;
    Some((out[0].clone(), out[1].clone()))
}
/// Verifier for [`crate::resident::reduce`]'s `drmsnorm_reduce` — a thin alias
/// for the HOST verifier above (argument order matched to `drmsnorm_reduce`'s),
/// so the resident and host provers share ONE verifier.
///
/// That sharing is the invariant that stops the four parallel argument families
/// drifting (`fix one, grep for siblings`), which is why the delegation crossed
/// rather than being re-implemented here.
///
/// Returns `(grad_n-claim, x-claim)`; rejects a bumped `grad_x` claim at the
/// Term2 sum-check, a perturbed row scale at the public rsqrt check, and a
/// prover that INVENTS `dot` (and proves the `grad_x` its invention implies) at
/// the (d) RLC.
pub fn verify_drmsnorm_reduce(
    rms: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &DrmsNormMatrixProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.drmsnorm");
    verify_drmsnorm_matrix_chained_ext(rms, n_row_vars, grad_x_claim, t, proof)
}
