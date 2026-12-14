//! MPORTV: the masked verifier arm of the attention matmul units (av_mm,
//! scores_mm), from the PORTMM form: sum over k of f(k) g(k) = v, n = n_k_vars
//! >= 2, d = 2, 2 atoms (A then B), rounds n - 2 and n - 1 raised to 3;
//! phi(pt, f) = f[0] * f[1]; claims out A = [pt || r_i], B = [r_j || pt].
use super::{mark_clear, run, shape, vf_gate, MaskRefusal, NAME_ARITY};
use super::super::E;
use crate::matmul::EvalClaim;
use crate::resident::reduce::MatmulReduceProof;
use crate::skel::v4v::{Refused, V4Site};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    pub(super) static MUTANT_PHI_X2: Cell<bool> = const { Cell::new(false) };
}

pub const NAME_MM_SHELL_MU_T: &str = "mm shell carries mu_t";
pub const NAME_MM_KVARS: &str = "masked matmul unit needs at least 2 k variables";

pub fn mm(
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    mm_at("mm", n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof)
}

/// The mm arm at call `site`: a C1a class A site sends final 0 clear in a_final (vf).
pub fn mm_at(
    site: &str,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    super::super::masked_arm::require_masked(super::statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if c_claim.point.len() != n_b_col_vars + n_a_row_vars {
        return Err(shape(NAME_ARITY));
    }
    if n_k_vars < 2 {
        return Err(shape(NAME_MM_KVARS));
    }
    if proof.mu_t.is_some() {
        return Err(Refused { site: V4Site::Statement, why: NAME_MM_SHELL_MU_T.to_string() });
    }
    let clear = vf_gate(site, "mm", 0, !proof.a_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty()
        && (clear || proof.a_final.is_zero())
        && proof.b_final.is_zero()
        && proof.mu_t.is_none();
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    let (r_j, r_i) = c_claim.point.split_at(n_b_col_vars);
    let phi = |_pt: &[E], f: &[E]| {
        #[cfg(test)]
        if MUTANT_PHI_X2.with(|m| m.get()) {
            return f[0] * f[1] * (E::one() + E::one());
        }
        f[0] * f[1]
    };
    let out = run(t, "mm", &proof.masked, true, c_claim.value, n_k_vars, 2, 2, phi)?;
    let m = proof.masked.as_ref().expect("gated");
    let a_value = if clear {
        mark_clear(t, site, &[(0, proof.a_final)]);
        proof.a_final
    } else {
        m.finals[0]
    };
    let a_point: Vec<E> = out.point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(out.point.iter()).copied().collect();
    Ok((
        EvalClaim { point: a_point, value: a_value },
        EvalClaim { point: b_point, value: m.finals[1] },
    ))
}

/// The call-site entry for the activation matmuls: the masked arm when the
/// statement or the proof says masked (a statement-on proof with no masked
/// block REFUSES by name, never the clear path), else the clear verifier.
pub fn verify(
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_at("mm", n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof)
}

/// `verify` at a named call site (C1a class A: av_mm).
pub fn verify_at(
    site: &str,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if super::arm_runs(&proof.masked) {
        return super::report(site, mm_at(site, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof));
    }
    crate::resident::reduce::verify_matmul_reduce(n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof)
}

#[cfg(test)]
#[path = "tests_mm.rs"]
mod tests_mm;
