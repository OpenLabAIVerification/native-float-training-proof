//! MPORTV: the masked verifier arm of the rope unit (q_rope, k_rope), from the
//! PORTROPE draft form: claim Y(rho) = y, one sum-check sum_i w_i X_i = y over
//! n = ns + nd vars, d = 2, one masked atom (final x_final), raised round
//! n - 1; phi(pt, f) = MLE(w)(pt) * f[0] with MLE(w) from `rope_weights_at`.
use super::{run, shape, MaskRefusal, NAME_ARITY};
use super::super::{B, E};
use crate::matmul::EvalClaim;
use crate::skel::v4v::{Refused, V4Site};
use crate::stark::attn::ext::{rope_weights_at, GenRopeProofExt};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    pub(super) static MUTANT_PHI_X2: Cell<bool> = const { Cell::new(false) };
}

pub const NAME_ROPE_TABLE: &str = "masked rope public table";

pub fn rope(
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Result<EvalClaim<E>, Refused> {
    rope_at("rope", n_vars, c, s, y_claim, t, proof)
}

/// The rope arm at call `site`: a listed class C site sends x_final clear (vf, [D22] scratch).
pub fn rope_at(
    site: &str,
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Result<EvalClaim<E>, Refused> {
    super::super::masked_arm::require_masked(super::statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if y_claim.point.len() != n_vars || n_vars < 2 {
        return Err(shape(NAME_ARITY));
    }
    if c.len() != 1usize << n_vars || s.len() != 1usize << n_vars {
        return Err(shape(NAME_ROPE_TABLE));
    }
    let clear = super::vf_gate(site, "rope", 0, !proof.x_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty() && (clear || proof.x_final.is_zero());
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    let bad = Cell::new(false);
    let phi = |pt: &[E], f: &[E]| match rope_weights_at(&y_claim.point, pt, c, s) {
        Some(w) => {
            #[cfg(test)]
            if MUTANT_PHI_X2.with(|m| m.get()) {
                return w * f[0] * (E::one() + E::one());
            }
            w * f[0]
        }
        None => {
            bad.set(true);
            E::zero()
        }
    };
    let out = run(t, "rope", &proof.masked, true, y_claim.value, n_vars, 2, 1, phi)?;
    if bad.get() {
        return Err(shape(NAME_ROPE_TABLE));
    }
    let m = proof.masked.as_ref().expect("gated");
    if clear {
        super::mark_clear(t, site, &[(0, proof.x_final)]);
        return Ok(EvalClaim { point: out.point, value: proof.x_final });
    }
    Ok(EvalClaim { point: out.point, value: m.finals[0] })
}

/// The call-site entry: the masked arm when the statement or the proof says
/// masked, else the clear verifier (unchanged).
pub fn verify(
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Option<EvalClaim<E>> {
    verify_at("rope", n_vars, c, s, y_claim, t, proof)
}

/// [`verify`] at call `site` (q_rope, k_rope).
pub fn verify_at(
    site: &str,
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Option<EvalClaim<E>> {
    if super::arm_runs(&proof.masked) {
        return super::report(site, rope_at(site, n_vars, c, s, y_claim, t, proof));
    }
    crate::stark::attn::ext::verify_gen_rope_chained_ext(n_vars, c, s, y_claim, t, proof)
}

#[cfg(test)]
#[path = "tests_rope.rs"]
mod tests_rope;
