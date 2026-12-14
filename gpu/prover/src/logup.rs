//! Committed LogUp lookup argument (STARK bet, #1) — the O(log n) replacement
//! for the reveal-based cast's O(n) tensor dump (measured 2026-07-21 to be the
//! dominant prove-time cost, ~1.3 s/layer of `cast.*` on real 1B dims).
//!
//! Layers built here (all TDD'd — verify + reject):
//!   1. `prove/verify_lookup` — the reduction core: returns reduced claims for
//!      a caller to open (used when h & w are already committed elsewhere).
//!   2. `prove/verify_committed_lookup` — SELF-CONTAINED: commits w and the
//!      extension helper h (as two base columns, recombined via `open_ext`) and
//!      discharges the claims itself. Resolves the ext-column commitment wrinkle.
//!   3. `prove/verify_fixed_cast_lookup` — the CAST composition (fixed ulp):
//!      residual range-check + output range-check + linear tie ⇒ a committed
//!      `out = round(wide)` argument in O(log n). The floating-ulp (fp8/bf16)
//!      version — the one the live pipeline needs — is the reviewed extension
//!      (see the note above `prove_fixed_cast_lookup` and SESSION_LOG).
//!
//! It proves the multiset relation {w_i} ⊆ {t_j} — every witness value appears
//! in the PUBLIC table, with revealed multiplicities m_j (table-sized, small) —
//! via Haböck's fractional identity, reduced to two sum-checks over the existing
//! GF(p²) machinery:
//!
//!   Σ_i 1/(α − w_i)  =  Σ_j m_j/(α − t_j)      (α random; equal rational
//!                                               functions ⇒ equal poles ⇒ equal
//!                                               multiset, by Schwartz–Zippel)
//!
//! The helper column h_i = 1/(α − w_i) is extension-valued. Two sum-checks pin it:
//!   A (grand sum):    Σ_x h(x)                    = S = Σ_j m_j/(α − t_j)  [RHS public]
//!   B (well-formed):  Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1     ⇔ h(x)(α−w(x))=1 ∀x
//!
//! Together, A pins the grand sum to the public RHS and B pins h to the true
//! reciprocal, so a witness with an out-of-table value (or wrong multiplicities)
//! is rejected. `verify_lookup` returns the reduced claims on h (at the two
//! sum-check points) and on w (at B's point) — the caller discharges them by
//! opening the committed h and w, exactly as every other `_ext` reducer here.
//!
//! DONE this pass: the ext-helper commitment (layer 2) and the fixed-ulp cast
//! composition (layer 3). What REMAINS for the live pipeline (a reviewed
//! follow-up): the FLOATING-ulp cast. fp8/bf16 outputs carry a per-element
//! exponent k, so the residual bound 2^(k+F) is data-dependent — the single
//! residual range table of layer 3 becomes a per-element shift keyed on the
//! committed exponent (an exponent lookup + a shifted/limb range-check), and the
//! whole thing must slot into the commit-nothing chain in place of
//! `cast::prove_chained_multi_ext`. That is the soundness-critical, architecture-
//! touching step deliberately left for review, not rushed unattended.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{
    eval_base_at_ext, prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

/// LogUp proof: the revealed multiplicities plus the two sum-checks and the
/// helper/witness openings at sum-check B's point (checked against commitments
/// by the caller).
pub struct LookupProof {
    pub multiplicities: Vec<u64>,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h_at_b: E,
    pub w_at_b: E,
}

/// Reduced claims the caller must discharge by opening the committed helper
/// column `h` (at `h_at_a` and `h_at_b`) and the committed witness `w` (at
/// `w_at_b`). `h_at_b.point == w_at_b.point`.
pub struct LookupClaims {
    pub h_at_a: EvalClaim<E>,
    pub h_at_b: EvalClaim<E>,
    pub w_at_b: EvalClaim<E>,
}

use crate::goldilocks::lift;

#[inline]
fn e_from_u64(x: u64) -> E {
    lift(B::from(x))
}

/// The Fp2 generator `u` (u² = 7). An extension element is `c0 + c1·u` with base
/// components `.c0`/`.c1`, so a base-split helper column recombines as
/// `h(pt) = h0(pt) + u·h1(pt)` — the mechanism the committed wiring uses to
/// commit the extension-valued `h` as two BASE Ligero columns.
#[inline]
fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
}

/// eq(z, ·) weights over GF(p²); z[0] is the LSB variable (matches `fold_ext`
/// and `eq_weights` conventions in the sum-check modules).
use crate::goldilocks::eq_weights as eq_weights_ext;

/// Value of the eq(τ, ·) multilinear at an extension point: Π_i [τ_i·p_i +
/// (1−τ_i)(1−p_i)]. ONE body for the repo — see `eq_eval`'s doc for why the
/// nine former copies merge bit-identically despite contracting an axis.
use crate::goldilocks::eq_eval as eq_point;

/// Multiplicity of each table entry among the witness values, or `None` if any
/// witness value is not in the table (the honest prover cannot construct a proof
/// for an out-of-table witness).
/// Commit a LogUp column, on the GPU when one is available.
///
/// `MultilinearPcs::commit` has NO cuda branch — `commit_gpu` is a separate
/// entry point a caller must choose (`stark::model::faithful_ext::commit_evals` is
/// the existing instance of this pattern). Without this helper the committed
/// LogUp path is CPU-only even on a GPU box, so the measurement
/// `measure::cast_reveal_vs_range_check_logup` would reproduce its CPU numbers
/// and tell us nothing new.
///
/// This matters because Ligero commitment of the helper columns is the DOMINANT
/// term in committed LogUp's prove time (measured ~75x the cast reveal's prove
/// on CPU at 2^18), and it is also the term that offloads best — GPU commit was
/// measured 8-12x cheaper than the CPU path, and its root is bit-identical.
fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    crate::profile::timed("logup.commit", || {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            // `false` is the host arm's `commit`, which takes no pad.
            pcs.commit_gpu(evals, n_vars, false)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            MultilinearPcs::<B>::commit(pcs, evals, n_vars)
        }
    })
}

/// **ONE BODY**, in `zkml_reduction::committed_cast_logup` — this file's copy was
/// byte-identical to the one the committed/lean cast arm already used, so the
/// serial-`HashMap` fix had to land in both or in neither
/// (`MEMORY: fix-one-grep-for-siblings`). Read that module for the measurement
/// and for the transcript-visible tie-break the fast index preserves.
pub use zkml_reduction::committed_cast_logup::multiplicities;

/// Public inputs (table + revealed multiplicities) absorbed before drawing α so
/// the challenge binds them. Prover and verifier absorb identically.
fn absorb_public(transcript: &mut Transcript, table: &[B], m: &[u64]) {
    transcript.absorb_field_elements(table);
    transcript.absorb_u64s(m);
}

/// `1/(α − v_i)` for a whole column, in ONE field inversion instead of `n`.
///
/// Every LogUp helper column in this file is a reciprocal of a shifted column,
/// and a GF(p²) inversion costs a norm plus a base-field Fermat exponentiation
/// (~70–100 base multiplications). Montgomery's trick replaces `n` of those with
/// `3n` multiplications and a single inversion; `ark_ff::batch_inversion` is that
/// trick, already in the dependency graph and already rayon-parallel (the crate
/// is built with ark-ff's `parallel` feature), so there is nothing to write here
/// beyond the shift and the zero screen.
///
/// Field arithmetic is exact, so this returns bit-identical values to the
/// per-element `.inverse()` loop it replaces — no transcript moves.
///
/// `None` if some `v_i == α`. That is the case the callers previously handled
/// per element (`?` or `.expect`), and it MUST stay explicit: `batch_inversion`
/// silently leaves a zero as zero rather than failing, so without this screen a
/// zero denominator would produce a wrong helper column instead of a loud one.
fn batch_shifted_inverses(alpha: E, v: impl IntoIterator<Item = E>) -> Option<Vec<E>> {
    crate::profile::timed("logup.h_inverse", || {
        let mut d: Vec<E> = v.into_iter().map(|vi| alpha - vi).collect();
        if d.iter().any(|x| x.is_zero()) {
            return None; // α = v_i only with negligible probability
        }
        ark_ff::batch_inversion(&mut d);
        Some(d)
    })
}

/// The helper column `h_i = 1/(α − w_i)`. Panics if `α = w_i`, matching the
/// per-element `.expect` this replaced: a transcript-derived α collides with a
/// witness value only with negligible probability, and if it ever does we want
/// the panic, not a silently wrong column.
fn helper_column(alpha: E, w: impl IntoIterator<Item = E>) -> Vec<E> {
    batch_shifted_inverses(alpha, w).expect("α ≠ w_i whp")
}

/// Compute S = Σ_j m_j/(α − t_j) from the public table and multiplicities.
fn rhs_sum(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    let inv = batch_shifted_inverses(alpha, table.iter().copied().map(lift))?;
    Some(inv.iter().zip(m).map(|(&i, &mj)| e_from_u64(mj) * i).sum())
}

/// Prove {w_i} ⊆ {table_j}. `w.len()` must be a power of two. Returns the reduced
/// claims (for the caller to open committed h & w) and the proof, or `None` if
/// the witness contains an out-of-table value.
pub fn prove_lookup(w: &[B], table: &[B], transcript: &mut Transcript) -> Option<(LookupClaims, LookupProof)> {
    let n = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w.len(), "witness length must be a power of two");
    let m = multiplicities(w, table)?;

    absorb_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper column h_i = 1/(α − w_i) and the RHS grand sum S.
    let h = helper_column(alpha, w.iter().copied().map(lift));
    let s = rhs_sum(alpha, table, &m)?;

    // Sum-check A: Σ_x h(x)·1 = S.
    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _eq_b, h_b, g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    let w_at_b = eval_base_at_ext(w, &pt_b);
    debug_assert_eq!(g_b, alpha - w_at_b, "B's third operand is α − w(ptB)");

    let claims = LookupClaims {
        h_at_a: EvalClaim { point: pt_a, value: h_a },
        h_at_b: EvalClaim { point: pt_b.clone(), value: h_b },
        w_at_b: EvalClaim { point: pt_b, value: w_at_b },
    };
    Some((claims, LookupProof { multiplicities: m, sc_a, sc_b, h_at_b: h_b, w_at_b }))
}

/// Verify a LogUp proof against the public `table`. `n_vars` is log2 of the
/// witness length. Returns the reduced claims (to open against committed h & w)
/// or `None` on any inconsistency.
pub fn verify_lookup(
    table: &[B],
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &LookupProof,
) -> Option<LookupClaims> {
    if proof.multiplicities.len() != table.len() {
        return None;
    }
    absorb_public(transcript, table, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &proof.multiplicities)?;

    // Sum-check A must discharge to the verifier-computed S (not a prover value).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;

    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Tie B's final product to the opened helper/witness: prod_b must equal
    // eq(τ,ptB)·h(ptB)·(α − w(ptB)).
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * proof.h_at_b * (alpha - proof.w_at_b) {
        return None;
    }

    Some(LookupClaims {
        h_at_a: EvalClaim { point: pt_a, value: h_a },
        h_at_b: EvalClaim { point: pt_b.clone(), value: proof.h_at_b },
        w_at_b: EvalClaim { point: pt_b, value: proof.w_at_b },
    })
}

// ---------------------------------------------------------------------------
// Committed LogUp — the live-cast wiring core. `prove_lookup` above returns
// reduced claims for the CALLER to open; here we close the loop by committing
// the witness `w` and the extension helper `h` (as its two base components) with
// the hash PCS and discharging the reduced claims ourselves. This makes the
// LogUp a SELF-CONTAINED sound argument (no recompute-trust), and concretely
// resolves the deferred wrinkle: the Ligero PCS commits BASE-field vectors, and
// `h` is extension-valued, so we commit h.c0 and h.c1 separately and reconstruct
// h at the reduced points via `open_ext` (a base column at a GF(p²) point).
// ---------------------------------------------------------------------------

/// Ligero query count for the committed columns — **the protocol's, not this
/// module's**.
///
/// This is the SAME Ligero proximity/consistency argument
/// [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`] governs, so it takes the
/// same `T`. It used to be a local `40` with the comment "at rate 1/2, 40
/// queries ≈ 2^-40". The formula was right and the conclusion was wrong: at
/// rate 1/2 the expression is `0.75^T`, so 40 queries is **2^-16.6**, and this
/// path's every quoted byte figure was a 16.6-bit figure. See `MIN_PCS_QUERIES`
/// for the two error terms and why 241 is the conjecture-free 100-bit point.
///
/// Nothing shipped was affected — the committed-LogUp path is default-off — but
/// it is on the reveal-elimination route, so its byte numbers are about to be
/// quoted against the reveal's.
use zkml_verifier::sound_inference::MIN_PCS_QUERIES as LOOKUP_QUERIES;

/// A fully committed LogUp proof: the revealed (small) multiplicities, the
/// witness/helper commitments, the two sum-checks, and the PCS openings that
/// discharge the reduced claims. Unlike [`LookupProof`], nothing here is trusted
/// to the caller — the helper/witness openings are checked against commitments.
pub struct CommittedLookupProof {
    pub multiplicities: Vec<u64>,
    pub w_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    // Helper openings at sum-check A's point (h split into base components).
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    // Helper + witness openings at sum-check B's point.
    pub h0_b: E,
    pub h1_b: E,
    pub w_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub w_b_proof: LigeroProofExt,
}

/// Run the committed LogUp on a witness whose commitment is ALREADY absorbed
/// into the transcript (so a caller committing several columns up front — e.g.
/// the cast, which also opens the wide/output columns at a shared point — can
/// bind them all before any α). Both `pt_a` and `pt_b` are returned so the
/// caller can open additional committed columns at the LogUp's reduced points if
/// it wants; the cast instead draws its own fresh tie point after the LogUps.
#[allow(clippy::too_many_arguments)]
fn prove_committed_lookup_core(
    w: &[B],
    w_prover: &LigeroProverState<B>,
    w_comm: LigeroCommitment,
    table: &[B],
    m: Vec<u64>,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let n = w.len().trailing_zeros() as usize;
    absorb_public(transcript, table, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper h_i = 1/(α − w_i) and the public RHS grand sum S.
    let h = helper_column(alpha, w.iter().copied().map(lift));
    let s = rhs_sum(alpha, table, &m)?;

    // Commit h as its two base components. h depends on α, so it is committed
    // only now — bound (via its commitment) before the sum-check challenges.
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = commit_col(pcs, &h0, n);
    let (h1_prover, h1_comm) = commit_col(pcs, &h1, n);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, transcript);

    // Sum-check A: Σ_x h(x) = S.
    let ones = vec![E::one(); w.len()];
    let (sum_a, sc_a, pt_a, h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - lift(wi)).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims by opening the committed columns (same order
    // the verifier replays).
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (w_b, w_b_proof) = pcs.open_ext(w_prover, &pt_b, transcript);

    #[cfg(not(feature = "field_k3"))]
    debug_assert_eq!(h0_a + ext_unit() * h1_a, h_a, "reconstructed h(ptA) must equal sum-check A's value");
    #[cfg(feature = "field_k3")]
    debug_assert_eq!(
        h0_a + ext_unit() * h1_a + crate::goldilocks::ext_basis(2) * h2_a,
        h_a,
        "reconstructed h(ptA) must equal sum-check A's value"
    );

    Some(CommittedLookupProof {
        multiplicities: m,
        w_comm,
        h0_comm,
        h1_comm,
        sc_a,
        sc_b,
        h0_a,
        h1_a,
        h0_a_proof,
        h1_a_proof,
        h0_b,
        h1_b,
        w_b,
        h0_b_proof,
        h1_b_proof,
        #[cfg(feature = "field_k3")]
        h2: zkml_reduction::committed_cast_logup::HelperCol2 {
            comm: h2_comm,
            a: h2_a,
            a_proof: h2_a_proof,
            b: h2_b,
            b_proof: h2_b_proof,
        },
        w_b_proof,
    })
}

/// Prove {w_i} ⊆ {table_j} as a self-contained committed argument. `w.len()`
/// must be a power of two. Returns `None` if the witness is out of table.
pub fn prove_committed_lookup(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let n = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w.len(), "witness length must be a power of two");
    let m = multiplicities(w, table)?;

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit the witness up front — it is fixed before any challenge.
    let (w_prover, w_comm) = commit_col(&pcs, w, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    prove_committed_lookup_core(w, &w_prover, w_comm, table, m, &pcs, transcript)
}

/// Verify the committed LogUp given the witness commitment is ALREADY absorbed
/// (mirror of [`prove_committed_lookup_core`]).
fn verify_committed_lookup_core(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    absorb_public(transcript, table, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = match rhs_sum(alpha, table, &proof.multiplicities) {
        Some(s) => s,
        None => return false,
    };
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &proof.h2.comm, transcript);

    // Sum-check A must discharge to the verifier-computed S; its value is h(ptA)
    // since the second operand is the all-ones MLE (≡ 1).
    let (pt_a, h_a) = match verify_ext(s, n_vars, &proof.sc_a, transcript) {
        Some(x) => x,
        None => return false,
    };
    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = match verify3_ext(E::one(), n_vars, &proof.sc_b, transcript) {
        Some(x) => x,
        None => return false,
    };

    // Verify the PCS openings (same order the prover emitted them).
    if !pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript) {
        return false;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript) {
        return false;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.w_comm, &pt_b, proof.w_b, &proof.w_b_proof, n_vars, transcript) {
        return false;
    }

    // Tie sum-check A's reduced value to the committed helper opening at ptA.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return false;
    }
    // Tie sum-check B's product to the committed helper + witness at ptB.
    let h_b_open = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * h_b_open * (alpha - proof.w_b) {
        return false;
    }
    true
}

/// Verify a [`CommittedLookupProof`] against the public `table`. `n_vars` is
/// log2 of the witness length. Returns `true` iff the proof is sound.
pub fn verify_committed_lookup(
    table: &[B],
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    if proof.multiplicities.len() != table.len() {
        return false;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    verify_committed_lookup_core(table, n_vars, &pcs, transcript, proof)
}

// ---------------------------------------------------------------------------
// Fixed-point cast via committed lookups — the composition that turns the
// committed LogUp into a *cast* argument. Proves `out = round(wide / 2^D)`
// (round-to-nearest, ties toward +∞) for committed columns, in O(log n) proof:
//
//   • residual  r_i = wide_i − out_i·2^D  is range-checked to [−2^(D−1), 2^(D−1))
//     (a committed lookup): this is |wide − dequant(out)| ≤ ½·ulp, the rounding
//     relation, with ulp = 2^D CONSTANT (the fixed-point case).
//   • output    out_i is range-checked to [−2^(ob−1), 2^(ob−1)) (a second
//     committed lookup): bounds |out| so 2^D·out cannot wrap the field, and is
//     the fixed-point analog of the fp8-FORMAT lookup the floating cast needs.
//   • linear tie r = wide − 2^D·out is checked at a FRESH random point by
//     opening the three committed columns there (Schwartz–Zippel: a multilinear
//     identity that holds at a random point holds everywhere).
//
// Together these pin out to the unique correct rounding of the committed wide
// input. This is the fixed-ulp proof-of-concept for the reveal-based cast's
// O(log n) replacement; the FLOATING-ulp version (fp8/bf16) replaces the single
// residual table with a per-element shift keyed on the output exponent — see the
// module note and SESSION_LOG for that (reviewed) extension.
// ---------------------------------------------------------------------------

/// Embed a signed integer into the base field (negative → field negation).
#[inline]
fn embed_signed(v: i64) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}

/// The signed range table [−2^(bits−1), 2^(bits−1)) embedded into the field.
fn signed_range_table(bits: u32) -> Vec<B> {
    let half = 1i64 << (bits - 1);
    (-half..half).map(embed_signed).collect()
}

/// A fixed-point cast argument: the input commitment, the two range lookups
/// (residual + output), and the linear-tie openings at a fresh point.
pub struct FixedCastLookupProof {
    pub w_comm: LigeroCommitment,
    pub r_lookup: CommittedLookupProof,
    pub o_lookup: CommittedLookupProof,
    pub w_lin: E,
    pub o_lin: E,
    pub r_lin: E,
    pub w_lin_proof: LigeroProofExt,
    pub o_lin_proof: LigeroProofExt,
    pub r_lin_proof: LigeroProofExt,
}

/// Prove `out = round(wide / 2^d)` (ties → +∞) as a committed argument. `d` is
/// the (constant) log2 ulp; `ob` bounds the output magnitude to [−2^(ob−1),
/// 2^(ob−1)). `wide.len()` must be a power of two. Returns `None` if the derived
/// output falls out of the `ob` range (the honest prover cannot then build it).
pub fn prove_fixed_cast_lookup(
    wide: &[i64],
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
) -> Option<FixedCastLookupProof> {
    let n = wide.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, wide.len(), "witness length must be a power of two");
    assert!(d >= 1, "ulp exponent must be ≥ 1");
    let pow = 1i64 << d;
    let half = 1i64 << (d - 1);

    // Round-to-nearest, ties → +∞: out = ⌊(wide + ½ulp) / ulp⌋, so the residual
    // r = wide − out·2^d lands in [−½ulp, ½ulp) by construction.
    let out: Vec<i64> = wide.iter().map(|&w| (w + half).div_euclid(pow)).collect();
    let r: Vec<i64> = wide.iter().zip(&out).map(|(&w, &o)| w - o * pow).collect();

    let w_f: Vec<B> = wide.iter().map(|&v| embed_signed(v)).collect();
    let o_f: Vec<B> = out.iter().map(|&v| embed_signed(v)).collect();
    let r_f: Vec<B> = r.iter().map(|&v| embed_signed(v)).collect();

    let (proof, _w_prover, _o_prover, _pcs) = prove_fixed_cast_core(&w_f, &r_f, &o_f, d, ob, transcript)?;
    Some(proof)
}

/// The committed-column engine shared by [`prove_fixed_cast_lookup`] and the
/// commit-nothing-chain drop-in [`prove_cast_via_logup_fixed`]: given the three
/// PRE-EMBEDDED integer columns (wide `w_f`, residual `r_f`, output `o_f`, all
/// signed-embedded into the field), it commits them, discharges the residual +
/// output range lookups, and opens the linear tie `r = w − 2^d·o` at a fresh
/// point. Returns the proof AND the wide/output provers so the drop-in can open
/// those two committed columns at the caller's out-claim points (to tie the
/// incoming out-claim to the committed output and to emit the wide in-claim).
/// `verify_fixed_cast_lookup` mirrors the transcript exactly.
#[allow(clippy::type_complexity)]
fn prove_fixed_cast_core(
    w_f: &[B],
    r_f: &[B],
    o_f: &[B],
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
) -> Option<(FixedCastLookupProof, LigeroProverState<B>, LigeroProverState<B>, LigeroPcs)> {
    let n = w_f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, w_f.len(), "witness length must be a power of two");
    assert!(d >= 1, "ulp exponent must be ≥ 1");
    assert_eq!(r_f.len(), w_f.len());
    assert_eq!(o_f.len(), w_f.len());

    let r_table = signed_range_table(d);
    let o_table = signed_range_table(ob);
    let rm = multiplicities(r_f, &r_table)?;
    let om = multiplicities(o_f, &o_table)?;

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit wide, residual, output up front (all fixed) and bind all three
    // before any challenge, so both lookups AND the tie point are bound to them.
    let (w_prover, w_comm) = commit_col(&pcs, w_f, n);
    let (r_prover, r_comm) = commit_col(&pcs, r_f, n);
    let (o_prover, o_comm) = commit_col(&pcs, o_f, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &r_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &o_comm, transcript);

    let r_lookup = prove_committed_lookup_core(r_f, &r_prover, r_comm, &r_table, rm, &pcs, transcript)?;
    let o_lookup = prove_committed_lookup_core(o_f, &o_prover, o_comm, &o_table, om, &pcs, transcript)?;

    // Linear tie r = wide − 2^d·out at a fresh (post-lookup) random point.
    let pt_lin: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let (w_lin, w_lin_proof) = pcs.open_ext(&w_prover, &pt_lin, transcript);
    let (o_lin, o_lin_proof) = pcs.open_ext(&o_prover, &pt_lin, transcript);
    let (r_lin, r_lin_proof) = pcs.open_ext(&r_prover, &pt_lin, transcript);
    debug_assert_eq!(r_lin, w_lin - lift(B::from(1u64 << d)) * o_lin, "linear tie must hold at pt_lin");

    let proof = FixedCastLookupProof {
        w_comm,
        r_lookup,
        o_lookup,
        w_lin,
        o_lin,
        r_lin,
        w_lin_proof,
        o_lin_proof,
        r_lin_proof,
    };
    Some((proof, w_prover, o_prover, pcs))
}

/// Verify a [`FixedCastLookupProof`]. `n_vars` = log2 length; `d`, `ob` are the
/// public ulp/output-range parameters. Returns `true` iff sound.
pub fn verify_fixed_cast_lookup(
    n_vars: usize,
    d: u32,
    ob: u32,
    transcript: &mut Transcript,
    proof: &FixedCastLookupProof,
) -> bool {
    let r_table = signed_range_table(d);
    let o_table = signed_range_table(ob);
    if proof.r_lookup.multiplicities.len() != r_table.len()
        || proof.o_lookup.multiplicities.len() != o_table.len()
    {
        return false;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Absorb the three column commitments (R/O commitments live in the lookups),
    // mirroring the prover.
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.r_lookup.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.o_lookup.w_comm, transcript);

    if !verify_committed_lookup_core(&r_table, n_vars, &pcs, transcript, &proof.r_lookup) {
        return false;
    }
    if !verify_committed_lookup_core(&o_table, n_vars, &pcs, transcript, &proof.o_lookup) {
        return false;
    }

    let pt_lin: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    if !pcs.verify_ext(&proof.w_comm, &pt_lin, proof.w_lin, &proof.w_lin_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.o_lookup.w_comm, &pt_lin, proof.o_lin, &proof.o_lin_proof, n_vars, transcript) {
        return false;
    }
    if !pcs.verify_ext(&proof.r_lookup.w_comm, &pt_lin, proof.r_lin, &proof.r_lin_proof, n_vars, transcript) {
        return false;
    }
    // Tie: r(pt) = wide(pt) − 2^d·out(pt).
    let pow = lift(B::from(1u64 << d));
    proof.r_lin == proof.w_lin - pow * proof.o_lin
}

// ---------------------------------------------------------------------------
// Fixed-ulp cast DROP-IN for the commit-nothing chain — the piece that makes the
// reveal→LogUp swap A/B-able. It matches the CLAIM interface of
// `cast::prove_chained_multi_ext` / `verify_chained_multi_ext`: it consumes the
// downstream OUT-claims (`EvalClaim<E>` on the output tensor) and returns the
// upstream IN-claims (`EvalClaim<E>` on the wide tensor, at the SAME points), so
// the surrounding commit-nothing chain is preserved bit-for-bit. The ONLY change
// vs the reveal path is HOW the `out = round(wide)` relation is discharged: a
// committed LogUp (`prove_fixed_cast_lookup`'s residual + output range checks +
// linear tie) instead of `cast::absorb_revealed` dumping 18 B/entry.
//
// FIXED-ulp only: this requires every output element to share ONE exponent `k`
// (`out[i].dyadic().2` constant), so the residual bound `2^(k+frac)` is a single
// range table. fp8/bf16 outputs carry a per-element exponent — the FLOATING-ulp
// case — which is a sibling increment (COMMITTED_LOGUP_DESIGN §5 risk 1); this
// fn returns `None` if the outputs are not fixed-exponent.
//
// Bit-identical claims (the drop-in guarantee): let `w_f[i] = ±wide_mag[i]`
// (integer) and `o_f[i] = ±out_mant[i]` (integer) be the committed columns.
//   • honest wide_values[i] = w_f[i]·2^(−frac)  (exact dyadic), so the returned
//     in-claim value = wide(pt)·2^(−frac)·2^(frac) ... = wide_values-MLE(pt),
//     EXACTLY the reveal path's `eval_base_at_ext(wide_values, pt)`.
//   • the incoming out-claim value = out_field-MLE(pt) = 2^k · o_f-MLE(pt), so
//     the tie `o_open · 2^k == c.value` reproduces the reveal path's
//     `out_v == c.value` check against a BINDING commitment.
// ---------------------------------------------------------------------------

/// A fixed-ulp cast argument in the commit-nothing chain: the committed-lookup
/// cast proof plus the output openings at each incoming out-claim's point (which
/// tie those claims), plus ONE wide opening at the post-reveal point `ρ` (which
/// emits the in-claim).
pub struct CastViaLogupProof {
    pub fixed: FixedCastLookupProof,
    pub o_at: Vec<E>,
    pub o_at_proof: Vec<LigeroProofExt>,
    /// The wide column opened at `ρ` — ONE opening, whatever the claim count.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

/// Signed field embedding of an `i128` (residual-sized) integer.
#[inline]
fn embed_signed_i128(v: i128) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from((-v) as u64)
    }
}

/// Signed field embedding from a (sign, u64 magnitude) pair — the wide/output
/// integer columns, whose magnitudes can span the full u64 (wide) range.
#[inline]
fn embed_signed_mag(sign: bool, mag: u64) -> B {
    if sign {
        -B::from(mag)
    } else {
        B::from(mag)
    }
}

/// Drop-in replacement for `cast::prove_chained_multi_ext` for the FIXED-ulp
/// case. `wide_values` is the exact-dyadic accumulator at `frac_bits`; `out` is
/// the (constant-exponent) output tensor; `ob` bounds the output magnitude to
/// [−2^(ob−1), 2^(ob−1)). Returns the wide in-claims (the reveal path's arity:
/// one entry per out-claim, all the SAME claim) and the committed-lookup proof,
/// or `None` if the outputs are not fixed-exponent (the floating case).
///
/// The in-claim's point is squeezed from the transcript after the committed
/// lookup and the out-claim ties, exactly like the reveal path's
/// [`crate::cast::post_reveal_point`]. Here the wide column is COMMITTED, so any
/// point would already be binding; the squeeze keeps the two discharges the same
/// SHAPE (one transcript-derived in-claim per cast) so the `ZKML_LOGUP_CAST` A/B
/// swaps a discharge and nothing else. It does mean the claims can no longer be
/// bit-identical across discharges — two different transcripts cannot hash to
/// the same point.
pub fn prove_cast_via_logup_fixed<T: crate::dyadic::Dyadic>(
    wide_values: &[B],
    out: &[T],
    n_vars: usize,
    frac_bits: u32,
    ob: u32,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, CastViaLogupProof)> {
    assert_eq!(wide_values.len(), 1usize << n_vars, "wide length must be 2^n_vars");
    assert_eq!(out.len(), wide_values.len(), "out length must match wide");

    // FIXED-ulp precondition: one shared output exponent k.
    let k0 = out.first()?.dyadic().2;
    if out.iter().any(|o| o.dyadic().2 != k0) {
        return None; // floating-ulp case → sibling increment
    }
    let d_i = frac_bits as i32 + k0;
    if d_i < 1 {
        return None; // no fractional rounding to prove
    }
    let d = d_i as u32;
    let pow_d = 1i128 << d;

    // Build the three integer columns. `w_f`/`o_f` are the signed integers
    // (wide mantissa at frac_bits, output mantissa at 2^k); `r_f` is the exact
    // rounding residual r = w − 2^d·o.
    let mut w_f = Vec::with_capacity(out.len());
    let mut o_f = Vec::with_capacity(out.len());
    let mut r_f = Vec::with_capacity(out.len());
    for (&wv, &ov) in wide_values.iter().zip(out) {
        let (ws, wm) = crate::wide::decompose_exact_dyadic::<B>(wv, frac_bits, 64)?;
        let (os, om, _k) = ov.dyadic();
        let w_int: i128 = if ws { -(wm as i128) } else { wm as i128 };
        let o_int: i128 = if os { -(om as i128) } else { om as i128 };
        let r_int: i128 = w_int - o_int * pow_d;
        w_f.push(embed_signed_mag(ws, wm));
        o_f.push(embed_signed_mag(os, om as u64));
        r_f.push(embed_signed_i128(r_int));
    }

    let (fixed, w_prover, o_prover, pcs) = prove_fixed_cast_core(&w_f, &r_f, &o_f, d, ob, transcript)?;

    // Per out-claim: open the committed output at the claim point (tie to the
    // incoming out-claim), and the committed wide (emit the in-claim). Scale by
    // public powers of two so both live in the reveal path's UNITS: the output
    // opening is the integer mantissa → ×2^k gives the out tensor value; the wide
    // opening is the integer at frac_bits → ×2^(−frac) gives the wide value.
    let inv_frac = lift(crate::wide::pow2::<B>(-(frac_bits as i32)));
    let k_scale = lift(crate::wide::pow2::<B>(k0));
    let mut o_at = Vec::with_capacity(out_claims.len());
    let mut o_at_proof = Vec::with_capacity(out_claims.len());
    for c in out_claims {
        assert_eq!(c.point.len(), n_vars, "out claim arity mismatch");
        let (ov, op) = pcs.open_ext(&o_prover, &c.point, transcript);
        debug_assert_eq!(ov * k_scale, c.value, "output opening must tie to the incoming out-claim");
        o_at.push(ov);
        o_at_proof.push(op);
    }
    // ONE in-claim, at the transcript-squeezed point (mirror of the reveal path).
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (w_at, w_at_proof) = pcs.open_ext(&w_prover, &rho, transcript);
    let in_claims = vec![EvalClaim { point: rho, value: w_at * inv_frac }; out_claims.len()];

    Some((in_claims, CastViaLogupProof { fixed, o_at, o_at_proof, w_at, w_at_proof }))
}

/// Verifier for [`prove_cast_via_logup_fixed`]: verifies the committed-lookup
/// cast, then for each out-claim checks the output opening ties to the incoming
/// claim value and returns the wide in-claim. `out_k` is the (public) shared
/// output exponent, `frac_bits` the wide scale — the analogs of the reveal
/// path's `frac_bits`. Returns the in-claims (bit-identical points/values to the
/// prover) or `None` on any inconsistency.
pub fn verify_cast_via_logup_fixed(
    n_vars: usize,
    frac_bits: u32,
    out_k: i32,
    ob: u32,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &CastViaLogupProof,
) -> Option<Vec<EvalClaim<E>>> {
    let d_i = frac_bits as i32 + out_k;
    if d_i < 1 {
        return None;
    }
    let d = d_i as u32;
    if proof.o_at.len() != out_claims.len() || proof.o_at_proof.len() != out_claims.len() {
        return None;
    }
    if !verify_fixed_cast_lookup(n_vars, d, ob, transcript, &proof.fixed) {
        return None;
    }

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    let inv_frac = lift(crate::wide::pow2::<B>(-(frac_bits as i32)));
    let k_scale = lift(crate::wide::pow2::<B>(out_k));
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            return None;
        }
        // Output opening (against the committed output column) ties to the claim.
        if !pcs.verify_ext(&proof.fixed.o_lookup.w_comm, &c.point, proof.o_at[i], &proof.o_at_proof[i], n_vars, transcript)
        {
            return None;
        }
        if proof.o_at[i] * k_scale != c.value {
            return None;
        }
    }
    // Wide opening at the squeezed point (mirror of the prover) emits the in-claim.
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.fixed.w_comm, &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript) {
        return None;
    }
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::{rand::Rng, test_rng, UniformRand};

    /// A residual-style table: the legal rounding residuals for a fixed ulp, i.e.
    /// the integers in [−2^(k−1), 2^(k−1)) mapped into the field (signed).
    fn residual_table(k: u32) -> Vec<B> {
        let half = 1i64 << (k - 1);
        (-half..half).map(|v| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }).collect()
    }

    fn make_witness(n: usize, table: &[B], rng: &mut impl Rng) -> Vec<B> {
        (0..1usize << n).map(|_| table[rng.gen_range(0..table.len())]).collect()
    }

    /// The per-element reciprocal loop that [`batch_shifted_inverses`] replaced,
    /// kept ONLY as the reference the batch version is checked against. Its
    /// challenge is bound to `chal`, not `alpha`, so the source gate below (which
    /// forbids `.inverse()` on a line mentioning the challenge) does not fire here.
    fn naive_shifted_inverses(chal: E, v: &[E]) -> Vec<E> {
        v.iter().map(|&vi| (chal - vi).inverse().expect("nonzero")).collect()
    }

    /// Montgomery's trick must agree with the naive loop ELEMENTWISE, not just in
    /// aggregate — an off-by-one in the backward pass permutes the column, and a
    /// permuted helper still sums to the right grand total.
    #[test]
    fn batch_inverses_match_the_naive_loop_elementwise() {
        let mut rng = test_rng();
        for len in [1usize, 2, 3, 17, 1024] {
            let alpha = E::rand(&mut rng);
            let v: Vec<E> = (0..len).map(|_| E::rand(&mut rng)).collect();
            let batch = batch_shifted_inverses(alpha, v.iter().copied()).expect("no collision");
            assert_eq!(batch, naive_shifted_inverses(alpha, &v), "len {len}");
            for (b, vi) in batch.iter().zip(&v) {
                assert_eq!(*b * (alpha - *vi), E::one(), "each entry is the true reciprocal");
            }
        }
    }

    /// `ark_ff::batch_inversion` leaves a zero as zero instead of failing, so a
    /// denominator collision has to be caught by our own screen. Without it the
    /// helper column would be silently wrong — and not just at that index, since
    /// a zero poisons the running product for the whole chunk.
    #[test]
    fn batch_inverses_reject_a_denominator_collision() {
        let alpha = crate::test_ext::ext(B::from(7u64), B::from(11u64));
        let v = vec![crate::test_ext::ext(B::from(1u64), B::from(2u64)), alpha, crate::test_ext::ext(B::from(3u64), B::from(4u64))];
        assert!(
            batch_shifted_inverses(alpha, v.iter().copied()).is_none(),
            "α = v_i must be reported, not absorbed"
        );
    }

    #[test]
    #[should_panic(expected = "α ≠ w_i whp")]
    fn helper_column_panics_on_a_denominator_collision() {
        let alpha = crate::test_ext::ext(B::from(7u64), B::from(11u64));
        helper_column(alpha, [E::one(), alpha]);
    }

    /// Regression gate for the defect this file used to carry: a per-element
    /// `(alpha − x).inverse()` loop over a witness-sized column, measured at 56%
    /// of committed-LogUp prove time at 2^18. Every reciprocal of a shifted
    /// column must route through [`batch_shifted_inverses`], which does the whole
    /// column in ONE inversion.
    #[test]
    fn no_per_element_inversion_survives_in_this_file() {
        // Assembled at runtime so that this line — which necessarily mentions the
        // pattern — is not itself an offender. Comments are skipped for the same
        // reason: the doc comment above names the defect it forbids.
        let needle = format!(").{}()", "inverse");
        let offenders: Vec<&str> = include_str!("logup.rs")
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .filter(|l| l.contains(&needle) && (l.contains("alpha") || l.contains('α')))
            .collect();
        assert!(
            offenders.is_empty(),
            "per-element inversion reintroduced; route it through batch_shifted_inverses:\n{offenders:#?}"
        );
    }

    #[test]
    fn lookup_verifies_for_in_table_witness() {
        let mut rng = test_rng();
        let table = residual_table(4); // 16 entries: [-8, 8)
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-test");
        let (claims, proof) = prove_lookup(&w, &table, &mut pt).expect("prove");

        let mut vt = Transcript::new(b"logup-test");
        let out = verify_lookup(&table, n, &mut vt, &proof).expect("verify");

        // The returned claims must match what the prover produced (the caller
        // opens the committed h & w at these points/values).
        assert_eq!(out.h_at_a.point, claims.h_at_a.point);
        assert_eq!(out.h_at_a.value, claims.h_at_a.value);
        assert_eq!(out.h_at_b.value, claims.h_at_b.value);
        assert_eq!(out.w_at_b.value, claims.w_at_b.value);
        // And the witness claim really is w(ptB): recompute directly.
        assert_eq!(out.w_at_b.value, eval_base_at_ext(&w, &out.w_at_b.point));
    }

    #[test]
    fn lookup_rejects_tampered_multiplicities() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-test");
        let (_c, mut proof) = prove_lookup(&w, &table, &mut pt).expect("prove");

        // Move one count between buckets: RHS S changes, A's sum ≠ S → reject.
        let src = proof.multiplicities.iter().position(|&x| x > 0).unwrap();
        proof.multiplicities[src] -= 1;
        proof.multiplicities[(src + 1) % table.len()] += 1;

        let mut vt = Transcript::new(b"logup-test");
        assert!(verify_lookup(&table, n, &mut vt, &proof).is_none(), "tampered multiplicities must reject");
    }

    #[test]
    fn lookup_rejects_out_of_table_witness() {
        // A witness with an out-of-table value: the honest prover cannot even
        // build multiplicities. A cheating prover would have to fabricate them,
        // which changes S away from Σ 1/(α−w_i) → sum-check A rejects. We model
        // the cheat by taking a valid proof for w' (in-table) but verifying it
        // as if the multiplicities describe a different multiset.
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;

        // Out-of-table witness: honest multiplicities are impossible.
        let mut w = make_witness(n, &table, &mut rng);
        w[0] = B::from(1000u64); // far outside [-8, 8)
        assert!(multiplicities(&w, &table).is_none());
        assert!(prove_lookup(&w, &table, &mut Transcript::new(b"logup-test")).is_none());
    }

    #[test]
    fn lookup_rejects_tampered_helper_opening() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-test");
        let (_c, mut proof) = prove_lookup(&w, &table, &mut pt).expect("prove");

        // Corrupt the helper opening: B's product relation no longer holds.
        proof.h_at_b += E::one();

        let mut vt = Transcript::new(b"logup-test");
        assert!(verify_lookup(&table, n, &mut vt, &proof).is_none(), "tampered helper opening must reject");
    }

    #[test]
    fn lookup_rejects_tampered_witness_opening() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-test");
        let (_c, mut proof) = prove_lookup(&w, &table, &mut pt).expect("prove");

        proof.w_at_b += E::one();

        let mut vt = Transcript::new(b"logup-test");
        assert!(verify_lookup(&table, n, &mut vt, &proof).is_none(), "tampered witness opening must reject");
    }

    // --- committed lookup (self-contained: commits + opens h & w) ---

    #[test]
    fn committed_lookup_verifies_for_in_table_witness() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-committed");
        let proof = prove_committed_lookup(&w, &table, &mut pt).expect("prove");

        let mut vt = Transcript::new(b"logup-committed");
        assert!(verify_committed_lookup(&table, n, &mut vt, &proof), "honest committed lookup must verify");
    }

    #[test]
    fn committed_lookup_rejects_tampered_multiplicities() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-committed");
        let mut proof = prove_committed_lookup(&w, &table, &mut pt).expect("prove");
        let src = proof.multiplicities.iter().position(|&x| x > 0).unwrap();
        proof.multiplicities[src] -= 1;
        proof.multiplicities[(src + 1) % table.len()] += 1;

        let mut vt = Transcript::new(b"logup-committed");
        assert!(!verify_committed_lookup(&table, n, &mut vt, &proof), "tampered multiplicities must reject");
    }

    #[test]
    fn committed_lookup_rejects_out_of_table_witness() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let mut w = make_witness(n, &table, &mut rng);
        w[0] = B::from(1000u64);
        assert!(prove_committed_lookup(&w, &table, &mut Transcript::new(b"logup-committed")).is_none());
    }

    #[test]
    fn committed_lookup_rejects_tampered_helper_opening() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-committed");
        let mut proof = prove_committed_lookup(&w, &table, &mut pt).expect("prove");
        // Corrupt a helper opening value: the PCS open no longer matches the
        // committed column, so `verify_ext` on h0_b fails.
        proof.h0_b += E::one();

        let mut vt = Transcript::new(b"logup-committed");
        assert!(!verify_committed_lookup(&table, n, &mut vt, &proof), "tampered helper opening must reject");
    }

    #[test]
    fn committed_lookup_rejects_tampered_witness_opening() {
        let mut rng = test_rng();
        let table = residual_table(4);
        let n = 8;
        let w = make_witness(n, &table, &mut rng);

        let mut pt = Transcript::new(b"logup-committed");
        let mut proof = prove_committed_lookup(&w, &table, &mut pt).expect("prove");
        proof.w_b += E::one();

        let mut vt = Transcript::new(b"logup-committed");
        assert!(!verify_committed_lookup(&table, n, &mut vt, &proof), "tampered witness opening must reject");
    }

    // --- fixed-point cast via committed lookups ---

    fn make_wide(n: usize, d: u32, rng: &mut impl Rng) -> Vec<i64> {
        // Values whose round-to-nearest output stays well inside a modest range.
        let bound = (1i64 << (d + 3)) - 1;
        (0..1usize << n).map(|_| rng.gen_range(-bound..=bound)).collect()
    }

    #[test]
    fn fixed_cast_lookup_verifies_and_rejects_tamper() {
        let mut rng = test_rng();
        let (n, d, ob) = (8, 4u32, 10u32);
        let wide = make_wide(n, d, &mut rng);

        let mut pt = Transcript::new(b"fixed-cast");
        let proof = prove_fixed_cast_lookup(&wide, d, ob, &mut pt).expect("prove");
        let mut vt = Transcript::new(b"fixed-cast");
        assert!(verify_fixed_cast_lookup(n, d, ob, &mut vt, &proof), "honest cast must verify");

        // Tamper the linear-tie output opening: its PCS open no longer matches.
        let mut bad = prove_fixed_cast_lookup(&wide, d, ob, &mut Transcript::new(b"fixed-cast")).unwrap();
        bad.o_lin += E::one();
        let mut vt2 = Transcript::new(b"fixed-cast");
        assert!(!verify_fixed_cast_lookup(n, d, ob, &mut vt2, &bad), "tampered output opening must reject");
    }

    #[test]
    fn fixed_cast_lookup_rejects_tampered_residual_range() {
        let mut rng = test_rng();
        let (n, d, ob) = (8, 4u32, 10u32);
        let wide = make_wide(n, d, &mut rng);

        let mut pt = Transcript::new(b"fixed-cast");
        let mut proof = prove_fixed_cast_lookup(&wide, d, ob, &mut pt).expect("prove");
        // Move a residual multiplicity between buckets: sum-check A of the
        // residual lookup discharges to the wrong S.
        let src = proof.r_lookup.multiplicities.iter().position(|&x| x > 0).unwrap();
        let rt_len = proof.r_lookup.multiplicities.len();
        proof.r_lookup.multiplicities[src] -= 1;
        proof.r_lookup.multiplicities[(src + 1) % rt_len] += 1;

        let mut vt = Transcript::new(b"fixed-cast");
        assert!(!verify_fixed_cast_lookup(n, d, ob, &mut vt, &proof), "tampered residual range must reject");
    }

    #[test]
    fn fixed_cast_lookup_wrong_rounding_is_structurally_unprovable() {
        // Off-by-one output pushes the residual out of [−½ulp, ½ulp): the honest
        // prover cannot even build multiplicities, so no proof exists.
        let d = 4u32;
        let pow = 1i64 << d;
        let half = 1i64 << (d - 1);
        let r_table = signed_range_table(d);
        // A correctly-rounded pair.
        let w = 37i64;
        let out = (w + half).div_euclid(pow);
        let r_ok = w - out * pow;
        assert!(multiplicities(&[embed_signed(r_ok)], &r_table).is_some(), "correct residual is in range");
        // Output bumped by 1: residual leaves the table.
        let r_bad = w - (out + 1) * pow;
        assert!(multiplicities(&[embed_signed(r_bad)], &r_table).is_none(), "off-by-one residual is out of range");
    }

    // --- fixed-ulp cast DROP-IN for the commit-nothing chain ---

    use crate::dyadic::Dyadic;
    use crate::fixed::Fixed12;

    /// Build a matched (wide_values, out) pair for a FIXED cast: wide is exact
    /// dyadic at `frac_bits`, out is the round-half-up requant to Fixed12 (k=-8).
    /// d = frac_bits + k. Returns (wide_values, out, out_field).
    fn build_fixed_cast(
        n_vars: usize,
        frac_bits: u32,
        rng: &mut impl Rng,
    ) -> (Vec<B>, Vec<Fixed12>, Vec<B>) {
        let k = -(crate::fixed::LN_FRAC as i32);
        let d = frac_bits as i32 + k;
        assert!(d >= 1);
        let pow = 1i64 << d;
        let half = 1i64 << (d - 1);
        let n = 1usize << n_vars;
        let mut wide_values = Vec::with_capacity(n);
        let mut out = Vec::with_capacity(n);
        let mut out_field = Vec::with_capacity(n);
        for _ in 0..n {
            let w_int: i64 = rng.gen_range(-2000..2000);
            let o_int: i64 = (w_int + half).div_euclid(pow); // ties → +∞
            wide_values.push(crate::wide::fixed_point_to_field::<B>(w_int < 0, w_int.unsigned_abs(), frac_bits));
            let o = Fixed12 { sign: o_int < 0, mag: o_int.unsigned_abs() };
            out_field.push(o.to_field::<B>());
            out.push(o);
        }
        (wide_values, out, out_field)
    }

    fn rand_point(n_vars: usize, rng: &mut impl Rng) -> Vec<E> {
        (0..n_vars).map(|_| crate::test_ext::ext(B::from(rng.gen_range(0u64..u64::MAX)), B::from(rng.gen_range(0u64..u64::MAX)))).collect()
    }

    #[test]
    fn cast_via_logup_fixed_matches_reveal_path_claims() {
        // The drop-in must return in-claims with the SAME SHAPE and the SAME
        // MEANING as the reveal-based
        // `cast::prove_chained_multi_ext`/`verify_chained_multi_ext`: one claim
        // per incoming out-claim, all at a single transcript-squeezed point, each
        // equal to the wide MLE there. Only the cast relation's discharge changes
        // (committed LogUp vs reveal).
        //
        // NOT bit-identical any more, and cannot be: since the post-reveal-point
        // fix (cast.rs module doc) the point is a hash of the transcript, and the
        // two discharges write different things into it. What has to hold is that
        // each path's claim is TRUE of the same wide tensor at its own point, so
        // the surrounding commit-nothing chain is interchangeable.
        let mut rng = test_rng();
        let (n_vars, frac_bits, ob) = (6usize, 12u32, 10u32);
        let out_k = -(crate::fixed::LN_FRAC as i32);
        let (wide_values, out, out_field) = build_fixed_cast(n_vars, frac_bits, &mut rng);

        // Two out-claims (multi-claim path), each an evaluation of the OUTPUT MLE.
        let out_claims: Vec<EvalClaim<E>> = (0..2)
            .map(|_| {
                let point = rand_point(n_vars, &mut rng);
                EvalClaim { value: eval_base_at_ext(&out_field, &point), point }
            })
            .collect();

        // Reveal path (the reference).
        let mut rt = Transcript::new(b"cast-drop-in");
        let (reveal_in, _rproof) = crate::cast::prove_chained_multi_ext::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, &out_claims, &mut rt,
        );

        // LogUp drop-in.
        let mut pt = Transcript::new(b"cast-logup");
        let (logup_in, proof) = prove_cast_via_logup_fixed::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, ob, &out_claims, &mut pt,
        )
        .expect("fixed cast is provable via logup");

        // Same arity, and each path collapses to ONE point for all out-claims.
        assert_eq!(logup_in.len(), reveal_in.len());
        assert_eq!(logup_in.len(), out_claims.len());
        assert!(logup_in.iter().all(|c| c.point == logup_in[0].point), "one in-claim point per cast");
        assert!(reveal_in.iter().all(|c| c.point == reveal_in[0].point), "one in-claim point per cast");
        // Neither path emits at a point the caller chose (that is the whole fix).
        for oc in &out_claims {
            assert_ne!(logup_in[0].point, oc.point, "the in-claim point must be transcript-derived");
            assert_ne!(reveal_in[0].point, oc.point, "the in-claim point must be transcript-derived");
        }
        // And BOTH in-claims really are the wide_values MLE at their own point.
        for a in logup_in.iter().chain(&reveal_in) {
            assert_eq!(a.value, eval_base_at_ext(&wide_values, &a.point));
        }

        // Verify accepts and returns the same in-claims.
        let mut vt = Transcript::new(b"cast-logup");
        let got = verify_cast_via_logup_fixed(n_vars, frac_bits, out_k, ob, &out_claims, &mut vt, &proof)
            .expect("drop-in cast must verify");
        for (a, b) in got.iter().zip(&logup_in) {
            assert_eq!((a.point.clone(), a.value), (b.point.clone(), b.value));
        }
    }

    #[test]
    fn cast_via_logup_fixed_rejects_tampered_out_claim() {
        // A tampered incoming out-claim (not the committed output at its point)
        // breaks the output-tie check — the analog of the reveal path's
        // `out_v == c.value`, now against a BINDING commitment.
        let mut rng = test_rng();
        let (n_vars, frac_bits, ob) = (6usize, 12u32, 10u32);
        let out_k = -(crate::fixed::LN_FRAC as i32);
        let (wide_values, out, out_field) = build_fixed_cast(n_vars, frac_bits, &mut rng);

        let point = rand_point(n_vars, &mut rng);
        let good = EvalClaim { value: eval_base_at_ext(&out_field, &point), point: point.clone() };
        let out_claims = vec![good];

        let mut pt = Transcript::new(b"cast-logup");
        let (_in, proof) = prove_cast_via_logup_fixed::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, ob, &out_claims, &mut pt,
        )
        .expect("prove");

        // Tamper the out-claim VALUE the verifier is asked to accept.
        let bad = vec![EvalClaim { value: out_claims[0].value + E::one(), point }];
        let mut vt = Transcript::new(b"cast-logup");
        assert!(
            verify_cast_via_logup_fixed(n_vars, frac_bits, out_k, ob, &bad, &mut vt, &proof).is_none(),
            "a tampered out-claim must be rejected by the output tie"
        );
    }

    #[test]
    fn cast_via_logup_fixed_rejects_tampered_wide_opening() {
        let mut rng = test_rng();
        let (n_vars, frac_bits, ob) = (6usize, 12u32, 10u32);
        let out_k = -(crate::fixed::LN_FRAC as i32);
        let (wide_values, out, out_field) = build_fixed_cast(n_vars, frac_bits, &mut rng);
        let point = rand_point(n_vars, &mut rng);
        let out_claims = vec![EvalClaim { value: eval_base_at_ext(&out_field, &point), point }];

        let mut pt = Transcript::new(b"cast-logup");
        let (_in, mut proof) = prove_cast_via_logup_fixed::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, ob, &out_claims, &mut pt,
        )
        .expect("prove");
        // Corrupt the wide opening: its Ligero opening no longer matches.
        proof.w_at += E::one();
        let mut vt = Transcript::new(b"cast-logup");
        assert!(
            verify_cast_via_logup_fixed(n_vars, frac_bits, out_k, ob, &out_claims, &mut vt, &proof).is_none(),
            "a tampered wide opening must reject"
        );
    }

    #[test]
    fn cast_via_logup_fixed_rejects_tampered_residual_range() {
        // Move a residual multiplicity: the residual range lookup discharges to
        // the wrong S — the rounding relation itself is broken.
        let mut rng = test_rng();
        let (n_vars, frac_bits, ob) = (6usize, 12u32, 10u32);
        let out_k = -(crate::fixed::LN_FRAC as i32);
        let (wide_values, out, out_field) = build_fixed_cast(n_vars, frac_bits, &mut rng);
        let point = rand_point(n_vars, &mut rng);
        let out_claims = vec![EvalClaim { value: eval_base_at_ext(&out_field, &point), point }];

        let mut pt = Transcript::new(b"cast-logup");
        let (_in, mut proof) = prove_cast_via_logup_fixed::<Fixed12>(
            &wide_values, &out, n_vars, frac_bits, ob, &out_claims, &mut pt,
        )
        .expect("prove");
        let src = proof.fixed.r_lookup.multiplicities.iter().position(|&x| x > 0).unwrap();
        let rl = proof.fixed.r_lookup.multiplicities.len();
        proof.fixed.r_lookup.multiplicities[src] -= 1;
        proof.fixed.r_lookup.multiplicities[(src + 1) % rl] += 1;
        let mut vt = Transcript::new(b"cast-logup");
        assert!(
            verify_cast_via_logup_fixed(n_vars, frac_bits, out_k, ob, &out_claims, &mut vt, &proof).is_none(),
            "tampered residual range must reject the rounding relation"
        );
    }

    #[test]
    fn cast_via_logup_fixed_returns_none_for_floating_ulp() {
        // A per-element exponent (fp8/bf16) is the FLOATING case — a sibling
        // increment. The fixed drop-in declines it rather than proving a wrong
        // (single-table) relation.
        use crate::bf16::Bf16;
        let n_vars = 4usize;
        let frac_bits = 12u32;
        let n = 1usize << n_vars;
        // Values with genuinely different magnitudes → different bf16 exponents.
        let reals = [0.5f64, 8.0, 0.03, 130.0];
        let wide_values: Vec<B> = (0..n)
            .map(|i| {
                let x = reals[i % reals.len()];
                let scaled = (x * 2f64.powi(frac_bits as i32)).round() as i64;
                crate::wide::fixed_point_to_field::<B>(scaled < 0, scaled.unsigned_abs(), frac_bits)
            })
            .collect();
        let out: Vec<Bf16> = (0..n).map(|i| Bf16::quantize(reals[i % reals.len()])).collect();
        // Confirm the exponents really differ (else the test would be vacuous).
        let k0 = out[0].dyadic().2;
        assert!(out.iter().any(|o| o.dyadic().2 != k0), "test needs varying exponents");

        let out_claims: Vec<EvalClaim<E>> = vec![];
        let mut pt = Transcript::new(b"cast-logup");
        assert!(
            prove_cast_via_logup_fixed::<Bf16>(&wide_values, &out, n_vars, frac_bits, 16, &out_claims, &mut pt).is_none(),
            "floating-ulp outputs must be declined by the fixed drop-in"
        );
    }
}

// ---------------------------------------------------------------------------
// Committed activation-table lookup — the PRECOMPILE (see PRECOMPILE_CONTRACTS.md).
//
// This is the drop-in replacement for `stark::attn::ext::{prove,verify}_lookup_chained_ext`,
// which proves the SAME relation (`outputs[i] = table(values[i])`) by REVEALING a
// `perm: Vec<usize>` — one table index per element — and having the verifier
// recompute both vectors from it. That reveal, combined with a known input,
// republishes the activations and hence the weights: it disqualifies the argument
// for the private-model product (PRODUCT_REQUIREMENTS.md).
//
// Here the two vectors are COMMITTED HANDLES (Ligero base columns) and the relation
// is discharged by a committed LogUp:
//
//   • fold the PAIR relation to a single column with a squeezed λ:
//         w_i = values_i + λ·outputs_i        t_j = inputs_j + λ·outputs_j
//     `(values_i, outputs_i)` is a table ROW iff `w_i = t_j` for the (unique, the
//     table's inputs are strictly increasing) j — up to a Schwartz–Zippel error
//     n·|table|/|GF(p²)| over λ, which is drawn AFTER both columns are committed.
//   • certify {w_i} ⊆ {t_j} by Haböck's fractional identity at a squeezed α, with
//     the multiplicities m_j revealed (table-sized) and the helper h_i = 1/(α−w_i)
//     committed as its two base components. Exactly `prove_committed_lookup_core`'s
//     two sum-checks, but over a VIRTUAL extension column w built from two
//     committed base columns, so B's third operand opens as v(ptB) + λ·o(ptB).
//
// The claim interface is unchanged, so the surrounding commit-nothing chain is
// preserved: consumes the out-claim on `outputs`, returns the in-claim on `values`
// at the post-reveal point ρ.
//
// NOT in scope (stated in the contract): zero-knowledge. `m` is a revealed
// histogram of the activation multiset, and Ligero is not hiding.
// ---------------------------------------------------------------------------

use crate::lookup::Table;

/// A committed activation-table lookup proof. Everything the prover supplies is
/// either checked against a verifier-computed quantity (`multiplicities` → `S`)
/// or against a binding commitment (every opening).
pub struct CommittedChainedLookupProof {
    /// Class 3 — CERTIFIED: revealed, discharged via `S` and sum-check A.
    pub multiplicities: Vec<u64>,
    pub v_comm: LigeroCommitment,
    pub o_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    pub h0_b: E,
    pub h1_b: E,
    pub v_b: E,
    pub o_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub v_b_proof: LigeroProofExt,
    pub o_b_proof: LigeroProofExt,
    /// `outputs` opened at the caller's out-claim point (ties the incoming claim).
    pub o_at: E,
    pub o_at_proof: LigeroProofExt,
    /// `values` opened at ρ (emits the in-claim).
    pub v_at: E,
    pub v_at_proof: LigeroProofExt,
}

/// Absorb the public statement (both table columns) and the class-3 multiplicities
/// BEFORE either challenge is squeezed. Prover and verifier absorb identically.
fn absorb_public_pairs(transcript: &mut Transcript, table: &Table<B>, m: &[u64]) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
    transcript.absorb_u64s(m);
}

/// MUTATION SWITCH (tests only). When set, the λ pair-fold is disabled (λ = 0),
/// which reverts this argument to a membership check on `values` ALONE and leaves
/// the `outputs` column algebraically unconstrained. It exists so the
/// lying-prover gate can be mutation-checked: with the binding reverted the gate
/// must FAIL (the forged output must be ACCEPTED), which is the only way to know
/// the gate tests the binding and not something incidental. Compiled out entirely
/// outside `cfg(test)`.
#[cfg(test)]
thread_local! {
    static MUTATION_DISABLE_PAIR_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Squeeze the pair-folding challenge λ (class 2 — VERIFIER-COMPUTED). Prover and
/// verifier call this at the same transcript position.
#[inline]
fn pair_fold_lambda(transcript: &mut Transcript) -> E {
    #[allow(clippy::let_and_return)]
    let lambda = challenge_goldilocks2(transcript);
    #[cfg(test)]
    if MUTATION_DISABLE_PAIR_FOLD.with(|c| c.get()) {
        return E::zero();
    }
    lambda
}

/// The λ-folded table column `t_j = inputs_j + λ·outputs_j`.
fn folded_table(table: &Table<B>, lambda: E) -> Vec<E> {
    table.inputs.iter().zip(&table.outputs).map(|(&i, &o)| lift(i) + lambda * lift(o)).collect()
}

/// `S = Σ_j m_j/(α − t_j)` over the λ-folded table — VERIFIER-COMPUTED.
fn rhs_sum_ext(alpha: E, t: &[E], m: &[u64]) -> Option<E> {
    let inv = batch_shifted_inverses(alpha, t.iter().copied())?;
    Some(inv.iter().zip(m).map(|(&i, &mj)| e_from_u64(mj) * i).sum())
}

/// Multiplicity of each table row among the witness PAIRS, or `None` if some
/// pair is not a table row (an honest prover cannot build a proof for a forged
/// output — the pair simply has no bucket).
fn pair_multiplicities(values: &[B], outputs: &[B], table: &Table<B>) -> Option<Vec<u64>> {
    let idx: HashMap<(B, B), usize> =
        table.inputs.iter().zip(&table.outputs).enumerate().map(|(j, (&i, &o))| ((i, o), j)).collect();
    let mut m = vec![0u64; table.inputs.len()];
    for (&v, &o) in values.iter().zip(outputs) {
        m[*idx.get(&(v, o))?] += 1;
    }
    Some(m)
}

/// Prove `outputs[i] = table(values[i])` as a COMMITTED argument. Consumes the
/// out-claim on `outputs`, returns the in-claim on `values` at the post-reveal
/// point ρ (same claim interface as `stark::attn::ext::prove_lookup_chained_ext`).
///
/// Returns `None` if some `(values[i], outputs[i])` is not a table row.
///
/// # Precompile contract (full text: `PRECOMPILE_CONTRACTS.md`)
///
/// **COMMITTED IN** `values` (Ligero, absorbed before any challenge; exposed
/// upward as an `EvalClaim<E>` at ρ, discharged by a PCS opening).
/// **COMMITTED OUT** `outputs` (Ligero, absorbed before any challenge; tied to the
/// caller's incoming out-claim by a PCS opening at that claim's own point).
/// Internal: the helper `h = 1/(α − w)`, two Ligero base columns, committed after
/// α because it depends on α.
///
/// Classes, in `SCALE_THREADING_PLAN.md` §3's vocabulary:
///  * **1 PUBLIC** — `n_vars`; the table AND its spec (bind it with
///    [`verify_lookup_chained_committed_spec_ext`], whose `spec` the verifier's
///    caller must build from public block constants); the fracs baked into that
///    spec; the transcript domain separator; the Ligero query count.
///  * **2 VERIFIER-COMPUTED** — λ (the pair fold), α (the LogUp challenge), the
///    RHS `S = Σ_j m_j/(α − t_j)`, τ, every sum-check fold challenge, and ρ. All
///    squeezed from the transcript; none is ever read from the proof.
///  * **3 CERTIFIED** — the multiplicity vector (revealed, length-checked against
///    `|table|`, and discharged by forcing sum-check A to `S` while sum-check B
///    pins `h(x)(α − w(x)) = 1` against the COMMITTED columns) and every PCS
///    opening (verified against its commitment before it is used in any tie).
///
/// **No parameter is read from the proof and used unchecked.** That is the
/// invariant the whole register exists to enforce; this repo has shipped its
/// violation more than once (`stark_model_ext.rs:618` — that file has since
/// been deleted, `cast::declared_frac_gate`, the unbound SiLU table, and the
/// unbound wide-exp digit TABLES on the CE head), and each time the proof
/// still verified.
///
/// **Not zero-knowledge.** `m` is a revealed histogram of the activation multiset,
/// and Ligero is not hiding: its 40 queried columns are real codeword symbols.
/// Removing the `perm` reveal is a necessary step toward the private-model
/// product, not a sufficient one.
///
/// **No magnitude cap is load-bearing anywhere here.** The tables are exact
/// enumerated alphabets and membership in an enumerated set is not a range bound —
/// which matters, because a per-element magnitude cap has been measured (2026-07-27)
/// to admit an aliased element with probability ≈ 0.5 at real dims.
pub fn prove_lookup_chained_committed_ext(
    values: &[B],
    outputs: &[B],
    table: &Table<B>,
    n_vars: usize,
    out_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, CommittedChainedLookupProof)> {
    assert_eq!(values.len(), 1usize << n_vars, "values length must be 2^n_vars");
    assert_eq!(outputs.len(), values.len(), "outputs length must match values");
    assert_eq!(out_claim.point.len(), n_vars, "outputs claim arity mismatch");
    let m = pair_multiplicities(values, outputs, table)?;
    prove_lookup_chained_committed_core(values, outputs, table, n_vars, out_claim, m, transcript)
}

/// The prover engine, with the multiplicity vector supplied rather than derived.
///
/// Split out for ONE reason: the lying-prover gate needs to run a prover that
/// fabricates `m` (an honest prover cannot, [`pair_multiplicities`] returns `None`
/// for a forged pair), so the forgery is EXECUTED against the same code the honest
/// path runs rather than asserted about. There is deliberately no `debug_assert`
/// that `Σ h = S` here: that equality is precisely what the verifier checks, and
/// asserting it prover-side would turn the forgery into a panic instead of a
/// rejection.
#[allow(clippy::too_many_arguments)]
fn prove_lookup_chained_committed_core(
    values: &[B],
    outputs: &[B],
    table: &Table<B>,
    n_vars: usize,
    out_claim: &EvalClaim<E>,
    m: Vec<u64>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, CommittedChainedLookupProof)> {
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit both handles up front: they are fixed before any challenge exists.
    let (v_prover, v_comm) = commit_col(&pcs, values, n_vars);
    let (o_prover, o_comm) = commit_col(&pcs, outputs, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &v_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &o_comm, transcript);

    // Class-2 challenges, squeezed only after the statement + m are bound.
    absorb_public_pairs(transcript, table, &m);
    let lambda = pair_fold_lambda(transcript);
    let alpha = challenge_goldilocks2(transcript);

    let t = folded_table(table, lambda);
    let _s = rhs_sum_ext(alpha, &t, &m)?;

    // Virtual folded witness + helper. h depends on α, so it is committed now.
    let w: Vec<E> = values.iter().zip(outputs).map(|(&v, &o)| lift(v) + lambda * lift(o)).collect();
    let h = helper_column(alpha, w.iter().copied());
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = commit_col(&pcs, &h0, n_vars);
    let (h1_prover, h1_comm) = commit_col(&pcs, &h1, n_vars);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        commit_col(&pcs, &h2, n_vars)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h2_comm, transcript);

    // A: Σ_x h(x) = S.
    let ones = vec![E::one(); values.len()];
    let (_sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);

    // B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims against the commitments.
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (v_b, v_b_proof) = pcs.open_ext(&v_prover, &pt_b, transcript);
    let (o_b, o_b_proof) = pcs.open_ext(&o_prover, &pt_b, transcript);

    // Tie the INCOMING out-claim to the committed `outputs` column.
    let (o_at, o_at_proof) = pcs.open_ext(&o_prover, &out_claim.point, transcript);
    debug_assert_eq!(o_at, out_claim.value, "outputs opening must tie to the incoming out-claim");

    // Emit the in-claim on the committed `values` column at ρ.
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (v_at, v_at_proof) = pcs.open_ext(&v_prover, &rho, transcript);

    Some((
        EvalClaim { point: rho, value: v_at },
        CommittedChainedLookupProof {
            multiplicities: m,
            v_comm,
            o_comm,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            v_b,
            o_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
            v_b_proof,
            o_b_proof,
            o_at,
            o_at_proof,
            v_at,
            v_at_proof,
        },
    ))
}

impl CommittedChainedLookupProof {
    /// Serialized-size accounting, for the reveal-vs-committed size delta.
    /// Goldilocks = 8 B, GF(p²) = 16 B, Merkle root/node = 32 B, multiplicity
    /// = 8 B (a `u64`; see the measurement note on the sparse/u32 alternative).
    /// Not the Fiat-Shamir preimage — a size metric only.
    pub fn proof_bytes(&self) -> usize {
        let m = self.multiplicities.len() * 8;
        let roots = 4 * 32;
        let sc = self.sc_a.round_polys.len() * 3 * 16 + self.sc_b.round_polys.len() * 4 * 16;
        let scalars = 8 * 16; // h0/h1 at ptA+ptB, v_b, o_b, o_at, v_at
        let opens = self.h0_a_proof.proof_bytes()
            + self.h1_a_proof.proof_bytes()
            + self.h0_b_proof.proof_bytes()
            + self.h1_b_proof.proof_bytes()
            + self.v_b_proof.proof_bytes()
            + self.o_b_proof.proof_bytes()
            + self.o_at_proof.proof_bytes()
            + self.v_at_proof.proof_bytes();
        m + roots + sc + scalars + opens
    }
}

/// Verifier for [`prove_lookup_chained_committed_ext`].
///
/// **Does NOT bind the table** — use [`verify_lookup_chained_committed_spec_ext`]
/// unless the table is bound by other means. Same split, and the same reason, as
/// `stark::attn::ext::verify_lookup_chained_ext` vs `..._spec_ext`: a prover-supplied
/// table with `outputs ≡ 42` passes every check here, because the argument proves
/// consistency WITH the table, not that the table is the map it claims to be.
pub fn verify_lookup_chained_committed_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &CommittedChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return None;
    }
    if proof.multiplicities.len() != table.inputs.len() {
        return None;
    }
    if out_claim.point.len() != n_vars {
        return None;
    }

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.v_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.o_comm, transcript);

    absorb_public_pairs(transcript, table, &proof.multiplicities);
    let lambda = pair_fold_lambda(transcript);
    let alpha = challenge_goldilocks2(transcript);
    let t = folded_table(table, lambda);
    let s = rhs_sum_ext(alpha, &t, &proof.multiplicities)?;

    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h2.comm, transcript);

    // A must discharge to the VERIFIER-COMPUTED S (never a prover value).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Every opening is checked against its commitment, in the prover's order,
    // BEFORE it is used in any algebraic tie.
    let ok = pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript);
    #[cfg(feature = "field_k3")]
    let ok = ok && pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript);
    let ok = ok
        && pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript);
    #[cfg(feature = "field_k3")]
    let ok = ok && pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript);
    let ok = ok
        && pcs.verify_ext(&proof.v_comm, &pt_b, proof.v_b, &proof.v_b_proof, n_vars, transcript)
        && pcs.verify_ext(&proof.o_comm, &pt_b, proof.o_b, &proof.o_b_proof, n_vars, transcript);
    if !ok {
        return None;
    }
    if !pcs.verify_ext(&proof.o_comm, &out_claim.point, proof.o_at, &proof.o_at_proof, n_vars, transcript) {
        return None;
    }

    // A's reduced value is h(ptA) (second operand ≡ 1): tie to the committed helper.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return None;
    }
    // B's product: eq(τ,ptB)·h(ptB)·(α − w(ptB)), with w(ptB) = v(ptB) + λ·o(ptB)
    // read from the COMMITTED columns.
    let h_b = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let w_b = proof.v_b + lambda * proof.o_b;
    if prod_b != eq_point(&tau, &pt_b) * h_b * (alpha - w_b) {
        return None;
    }
    // The incoming out-claim must be the committed `outputs` column at its point.
    if proof.o_at != out_claim.value {
        return None;
    }

    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.v_comm, &rho, proof.v_at, &proof.v_at_proof, n_vars, transcript) {
        return None;
    }
    Some(EvalClaim { point: rho, value: proof.v_at })
}

/// [`verify_lookup_chained_committed_ext`] plus the class-1 table binding
/// (`stark::attn::ext::check_table_spec`): `outputs[j] == spec(inputs[j])` for every
/// row and `inputs` strictly increasing (so the table is a FUNCTION — which is what
/// makes pair-membership imply `outputs[i] = spec(values[i])`).
///
/// `spec` must be built by the caller from PUBLIC block constants. A closure that
/// captures anything read out of the proof reintroduces the free-parameter defect.
pub fn verify_lookup_chained_committed_spec_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    spec: crate::stark::attn::ext::TableSpec<'_>,
    transcript: &mut Transcript,
    proof: &CommittedChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if !crate::stark::attn::ext::check_table_spec(table, spec) {
        return None;
    }
    verify_lookup_chained_committed_ext(out_claim, n_vars, table, transcript, proof)
}

#[cfg(test)]
mod committed_chained_tests {
    use super::*;
    use crate::lookup::relu_table;
    use ark_ff::PrimeField as _;
    use ark_std::{rand::Rng, test_rng};

    /// A ReLU table over `-8..=8` in the base field. It has a fat output class:
    /// every negative input maps to 0. That class is what the reveal-based path's
    /// executed forgery (`lookup::chained_lookup_output_forgery_is_executable`)
    /// exploits, and it is what makes the forgery below meaningful.
    fn table() -> Table<B> {
        relu_table::<B>(8)
    }

    fn honest_pair(n_vars: usize, rng: &mut impl Rng) -> (Vec<B>, Vec<B>, Table<B>) {
        let t = table();
        let values: Vec<B> =
            (0..1usize << n_vars).map(|_| t.inputs[rng.gen_range(0..t.inputs.len())]).collect();
        let idx: HashMap<B, usize> = t.inputs.iter().enumerate().map(|(j, &i)| (i, j)).collect();
        let outputs: Vec<B> = values.iter().map(|v| t.outputs[idx[v]]).collect();
        (values, outputs, t)
    }

    fn out_claim_for(outputs: &[B], n_vars: usize) -> EvalClaim<E> {
        // A downstream-style claim: an arbitrary fixed extension point.
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let value = eval_base_at_ext(outputs, &point);
        EvalClaim { point, value }
    }

    #[test]
    fn committed_chained_lookup_verifies_and_emits_the_values_claim() {
        let mut rng = test_rng();
        let n_vars = 6;
        let (values, outputs, t) = honest_pair(n_vars, &mut rng);
        let oc = out_claim_for(&outputs, n_vars);

        let mut pt = Transcript::new(b"logup-chained");
        let (claim, proof) =
            prove_lookup_chained_committed_ext(&values, &outputs, &t, n_vars, &oc, &mut pt).expect("prove");

        let mut vt = Transcript::new(b"logup-chained");
        let got = verify_lookup_chained_committed_ext(&oc, n_vars, &t, &mut vt, &proof).expect("verify");
        assert_eq!(got.point, claim.point);
        assert_eq!(got.value, claim.value);
        // The emitted in-claim really is the values-MLE at ρ (what the upstream
        // chain will discharge).
        assert_eq!(got.value, eval_base_at_ext(&values, &got.point));
        // And nothing perm-shaped is in the proof: the only revealed vector is the
        // table-sized multiplicity histogram.
        assert_eq!(proof.multiplicities.len(), t.inputs.len());
        assert_eq!(proof.multiplicities.iter().sum::<u64>(), values.len() as u64);
    }

    /// THE LYING-PROVER GATE. A prover that forges an output — replacing the true
    /// `relu(v_k) = 0` with another table output — cannot build honest
    /// multiplicities, so it fabricates them (the honest INPUT histogram, which is
    /// what a `perm`-reveal forger hands over) and runs the rest of the protocol
    /// faithfully on the forged column. The pair `(v_k, forged)` is not a table
    /// row, so `Σ 1/(α − w_i) ≠ S` and sum-check A must reject.
    ///
    /// Executed, not asserted: the forged proof is really constructed and really
    /// handed to the verifier.
    fn forge(n_vars: usize) -> (Table<B>, EvalClaim<E>, CommittedChainedLookupProof) {
        let mut rng = test_rng();
        let (values, honest_outputs, t) = honest_pair(n_vars, &mut rng);
        // Pick an index whose true output is 0 (a negative input): the fat class.
        let k = values
            .iter()
            .position(|v| *v != B::zero() && (-*v).into_bigint() < v.into_bigint())
            .expect("some negative input");
        let mut forged = honest_outputs.clone();
        let five = t.outputs[t.inputs.iter().position(|&i| i == B::from(5u64)).unwrap()];
        assert_ne!(forged[k], five, "forgery must actually change the output");
        forged[k] = five;
        // An honest prover CANNOT build this: the pair has no bucket.
        assert!(pair_multiplicities(&values, &forged, &t).is_none(), "forged pair is not a table row");

        // The cheat: fabricate m as the honest input histogram (ignoring outputs).
        let idx: HashMap<B, usize> = t.inputs.iter().enumerate().map(|(j, &i)| (i, j)).collect();
        let mut m = vec![0u64; t.inputs.len()];
        for v in &values {
            m[idx[v]] += 1;
        }
        // The attacker's downstream sees the FORGED outputs, so the out-claim is
        // taken on them (the proof must tie to whatever the caller was handed).
        let oc = out_claim_for(&forged, n_vars);
        let mut pt = Transcript::new(b"logup-chained-forge");
        let (_c, proof) =
            prove_lookup_chained_committed_core(&values, &forged, &t, n_vars, &oc, m, &mut pt)
                .expect("the cheating prover CAN build a proof object");
        (t, oc, proof)
    }

    #[test]
    fn committed_chained_lookup_rejects_a_forged_output() {
        let n_vars = 6;
        let (t, oc, proof) = forge(n_vars);
        let mut vt = Transcript::new(b"logup-chained-forge");
        let verdict = verify_lookup_chained_committed_ext(&oc, n_vars, &t, &mut vt, &proof);
        assert!(verdict.is_none(), "a forged output must be REJECTED");
    }

    /// MUTATION CHECK for the gate above. Revert the binding the gate is supposed
    /// to test — the λ pair-fold, which is the only thing tying the `outputs`
    /// column into the membership argument — and the SAME forgery must now be
    /// ACCEPTED. If this test fails, the gate above is passing for some incidental
    /// reason and proves nothing.
    #[test]
    fn mutation_reverting_the_pair_fold_makes_the_forgery_verify() {
        let n_vars = 6;
        MUTATION_DISABLE_PAIR_FOLD.with(|c| c.set(true));
        let (t, oc, proof) = forge(n_vars);
        let mut vt = Transcript::new(b"logup-chained-forge");
        let verdict = verify_lookup_chained_committed_ext(&oc, n_vars, &t, &mut vt, &proof);
        MUTATION_DISABLE_PAIR_FOLD.with(|c| c.set(false));
        assert!(
            verdict.is_some(),
            "MUTATION FAILED TO BITE: with the pair fold reverted the forgery should verify, \
             so the rejection above was not caused by the pair binding"
        );
    }

    #[test]
    fn committed_chained_lookup_rejects_tampered_multiplicities() {
        let mut rng = test_rng();
        let n_vars = 6;
        let (values, outputs, t) = honest_pair(n_vars, &mut rng);
        let oc = out_claim_for(&outputs, n_vars);
        let mut pt = Transcript::new(b"logup-chained");
        let (_c, mut proof) =
            prove_lookup_chained_committed_ext(&values, &outputs, &t, n_vars, &oc, &mut pt).expect("prove");
        let src = proof.multiplicities.iter().position(|&x| x > 0).unwrap();
        let len = proof.multiplicities.len();
        proof.multiplicities[src] -= 1;
        proof.multiplicities[(src + 1) % len] += 1;

        let mut vt = Transcript::new(b"logup-chained");
        assert!(verify_lookup_chained_committed_ext(&oc, n_vars, &t, &mut vt, &proof).is_none());
    }

    #[test]
    fn committed_chained_lookup_rejects_a_tampered_out_claim() {
        let mut rng = test_rng();
        let n_vars = 6;
        let (values, outputs, t) = honest_pair(n_vars, &mut rng);
        let oc = out_claim_for(&outputs, n_vars);
        let mut pt = Transcript::new(b"logup-chained");
        let (_c, proof) =
            prove_lookup_chained_committed_ext(&values, &outputs, &t, n_vars, &oc, &mut pt).expect("prove");
        // A caller handing in a different out-claim value must not be satisfied by
        // this proof: the committed `outputs` column says otherwise.
        let bad = EvalClaim { point: oc.point.clone(), value: oc.value + E::one() };
        let mut vt = Transcript::new(b"logup-chained");
        assert!(verify_lookup_chained_committed_ext(&bad, n_vars, &t, &mut vt, &proof).is_none());
    }

    #[test]
    fn committed_chained_lookup_rejects_a_tampered_values_opening() {
        let mut rng = test_rng();
        let n_vars = 6;
        let (values, outputs, t) = honest_pair(n_vars, &mut rng);
        let oc = out_claim_for(&outputs, n_vars);
        let mut pt = Transcript::new(b"logup-chained");
        let (_c, mut proof) =
            prove_lookup_chained_committed_ext(&values, &outputs, &t, n_vars, &oc, &mut pt).expect("prove");
        // Move the emitted in-claim: it is a PCS opening of the committed column,
        // so lying about it is caught by the commitment, not merely by the chain.
        proof.v_at += E::one();
        let mut vt = Transcript::new(b"logup-chained");
        assert!(verify_lookup_chained_committed_ext(&oc, n_vars, &t, &mut vt, &proof).is_none());
    }

    /// The table is a class-1 STATEMENT parameter, not proof data. A prover-supplied
    /// table that is internally consistent but is not the map it claims to be is
    /// rejected by the `_spec_` verifier (and, deliberately, NOT by the bare one —
    /// same split as `stark::attn::ext`).
    #[test]
    fn spec_verifier_rejects_a_prover_supplied_table_that_is_not_the_map() {
        let mut rng = test_rng();
        let n_vars = 6;
        let t = table();
        // A "relu" table whose outputs are all 42: the prover gathers against it
        // perfectly consistently.
        let liar = Table::<B> { inputs: t.inputs.clone(), outputs: vec![B::from(42u64); t.inputs.len()] };
        let values: Vec<B> =
            (0..1usize << n_vars).map(|_| liar.inputs[rng.gen_range(0..liar.inputs.len())]).collect();
        let outputs: Vec<B> = vec![B::from(42u64); values.len()];
        let oc = out_claim_for(&outputs, n_vars);
        let mut pt = Transcript::new(b"logup-chained-badtable");
        let (_c, proof) =
            prove_lookup_chained_committed_ext(&values, &outputs, &liar, n_vars, &oc, &mut pt).expect("prove");

        // Bare verifier: consistent with the supplied table, so it ACCEPTS.
        let mut vt = Transcript::new(b"logup-chained-badtable");
        assert!(
            verify_lookup_chained_committed_ext(&oc, n_vars, &liar, &mut vt, &proof).is_some(),
            "the bare verifier does not bind the table — documented, not a surprise"
        );
        // Spec verifier: the table is not relu, so it REJECTS.
        let relu = |x: B| -> B {
            if (-x).into_bigint() < x.into_bigint() {
                B::zero()
            } else {
                x
            }
        };
        let mut vt2 = Transcript::new(b"logup-chained-badtable");
        assert!(
            verify_lookup_chained_committed_spec_ext(&oc, n_vars, &liar, &relu, &mut vt2, &proof).is_none(),
            "a table that is not the public map must be rejected"
        );
    }
}

/// BEFORE-vs-AFTER measurement for the activation-lookup precompile: the LIVE
/// reveal path (`stark::attn::ext::{prove,verify}_lookup_chained_ext`, which dumps a
/// `perm: Vec<usize>`) against the committed LogUp above, on the SAME relation at
/// the SAME dims. Run with:
///
/// ```text
/// cargo test --release --lib logup_measure -- --ignored --nocapture
/// ```
#[cfg(test)]
mod measure {
    use super::*;
    use crate::lookup::{silu_bf16_table, silu_table, Table};
    use crate::stark::attn::ext::prove_lookup_chained_ext;
    // §5.6 row 6: the bare verifier is `pub(crate)` in `zkml-reduction` now; the
    // forgery gates below reach it through its test-only door.
    use zkml_reduction::stark::attn::ext::verify_lookup_chained_ext_unbound_for_test as verify_lookup_chained_ext;
    use ark_std::{rand::Rng, test_rng};
    use std::time::Instant;

    /// Bytes the `perm` reveal costs, charitably: the minimal fixed-width encoding
    /// of a table index (1 B for a 256-row table, 2 B for 65 280), not the 8 B/entry
    /// the `Vec<usize>` actually occupies. The in-memory figure is printed too.
    fn perm_bytes_minimal(n: usize, table_rows: usize) -> usize {
        let bits = (usize::BITS - (table_rows - 1).leading_zeros()) as usize;
        n * bits.div_ceil(8)
    }

    fn run(label: &str, table: &Table<B>, n_vars: usize) {
        let mut rng = test_rng();
        let n = 1usize << n_vars;
        let values: Vec<B> = (0..n).map(|_| table.inputs[rng.gen_range(0..table.inputs.len())]).collect();
        // Gather the outputs through the SAME index the reveal path uses, so a
        // table with duplicate input rows (the bf16 alphabet has several field
        // collisions) cannot make the two paths disagree about what is honest.
        let perm = crate::lookup::table_perm(&values, table);
        let outputs: Vec<B> = perm.iter().map(|&j| table.outputs[j]).collect();
        let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7u64 + i as u64), B::from(3u64))).collect();
        let value = eval_base_at_ext(&outputs, &point);
        let oc = EvalClaim { point, value };

        // --- BEFORE: the reveal path (commit-nothing, perm revealed).
        let t0 = Instant::now();
        let mut pt = Transcript::new(b"measure");
        let (_c, rp) = prove_lookup_chained_ext(&values, n_vars, table, &oc, &mut pt);
        let reveal_prove = t0.elapsed();
        let t1 = Instant::now();
        let mut vt = Transcript::new(b"measure");
        assert!(verify_lookup_chained_ext(&oc, n_vars, table, &mut vt, &rp).is_some(), "reveal path must verify");
        let reveal_verify = t1.elapsed();
        let reveal_min = perm_bytes_minimal(n, table.inputs.len());
        let reveal_mem = rp.perm.len() * std::mem::size_of::<usize>();

        // --- AFTER: the committed LogUp.
        let t2 = Instant::now();
        let mut pt2 = Transcript::new(b"measure");
        let (_c2, cp) =
            prove_lookup_chained_committed_ext(&values, &outputs, table, n_vars, &oc, &mut pt2).expect("prove");
        let logup_prove = t2.elapsed();
        let t3 = Instant::now();
        let mut vt2 = Transcript::new(b"measure");
        assert!(
            verify_lookup_chained_committed_ext(&oc, n_vars, table, &mut vt2, &cp).is_some(),
            "committed path must verify"
        );
        let logup_verify = t3.elapsed();
        let logup_bytes = cp.proof_bytes();
        let m_bytes = cp.multiplicities.len() * 8;

        println!(
            "{label}: n=2^{n_vars} ({n}) table={} rows\n  \
             prove   reveal {:>9.3} ms | logup {:>9.3} ms | x{:.2}\n  \
             verify  reveal {:>9.3} ms | logup {:>9.3} ms | x{:.2}\n  \
             bytes   reveal {:>9} (min) / {:>9} (in-mem) | logup {:>9} (of which m = {})  | x{:.2} vs min",
            table.inputs.len(),
            reveal_prove.as_secs_f64() * 1e3,
            logup_prove.as_secs_f64() * 1e3,
            logup_prove.as_secs_f64() / reveal_prove.as_secs_f64(),
            reveal_verify.as_secs_f64() * 1e3,
            logup_verify.as_secs_f64() * 1e3,
            logup_verify.as_secs_f64() / reveal_verify.as_secs_f64(),
            reveal_min,
            reveal_mem,
            logup_bytes,
            m_bytes,
            logup_bytes as f64 / reveal_min as f64,
        );
    }

    #[test]
    #[ignore = "measurement, not a gate"]
    /// THE MEASUREMENT PART B TURNS ON.
    ///
    /// The lookup measurement above says committed LogUp LOSES for WIDE
    /// activation tables. That is the cheapest reveal in the repo (one table
    /// index per entry) and the worst case for LogUp. The expensive reveal is
    /// the CAST — 18 B/entry of `(sign, magnitude, target)` checked entry-by-
    /// entry by `rounding_ok` — and under part B (integer mantissa + public
    /// exponent) a cast stops being float rounding and becomes
    /// `m = m'·2^k + r` with `0 <= r < 2^k`: a RANGE CHECK over a SMALL table.
    ///
    /// Small-table / large-witness is the regime where LogUp should win. This
    /// measures whether it actually does, against the real cast reveal at
    /// matched `n`. If the range-check column does not beat the cast column,
    /// part B's PRIVACY justification collapses and we need to know before
    /// building it.
    #[test]
    #[ignore = "measurement"]
    fn cast_reveal_vs_range_check_logup() {
        use crate::cast::{prove_chained_ext, reveal_record_len, verify_chained_ext};
        use crate::fp8::Fp8;
        let mut rng = test_rng();
        println!("\n=== CAST reveal vs RANGE-CHECK committed LogUp (the part-B question) ===");
        println!("{:<7} {:>26} {:>30} {:>10}", "n", "CAST reveal (the today path)", "RANGE-CHECK LogUp (part B)", "verdict");

        // ZKML_MEASURE_NVARS lets the box push this to model scale without a
        // rebuild. The default stops at 2^18; a real 1B cast is ~2^24, and the
        // ratio trend matters more than any single point.
        let nvars: Vec<usize> = std::env::var("ZKML_MEASURE_NVARS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![13usize, 16, 18]);
        for n_vars in nvars {
            let n = 1usize << n_vars;

            // ---- A. the CAST reveal, as shipped ----
            let wide: Vec<B> = (0..n)
                .map(|_| {
                    let m = rng.gen_range(0u64..(1 << 12));
                    crate::wide::fixed_point_to_field::<B>(rng.gen_bool(0.5), m, 9)
                })
                .collect();
            let out: Vec<Fp8> = crate::cast::cast_values(&wide, 9);
            let out_f: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
            let pt: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(5u64 + i as u64), B::from(11u64))).collect();
            let oc = EvalClaim { value: eval_base_at_ext(&out_f, &pt), point: pt };

            let t0 = Instant::now();
            let mut tp = Transcript::new(b"cast-meas");
            let (_c, cast_proof) = prove_chained_ext::<Fp8>(&wide, &out, n_vars, 9, &oc, &mut tp);
            let cast_prove = t0.elapsed();
            let t0 = Instant::now();
            let mut tv = Transcript::new(b"cast-meas");
            assert!(verify_chained_ext::<Fp8>(&oc, n_vars, 9, &mut tv, &cast_proof).is_ok());
            let cast_verify = t0.elapsed();
            let cast_bytes = cast_proof.revealed.len() * reveal_record_len::<Fp8>();

            // ---- B. the RANGE CHECK part B replaces it with ----
            // r in [0, 2^8): a 256-row table, identity outputs. Large witness,
            // small table — LogUp's best regime.
            let bits = 8usize;
            let rows = 1usize << bits;
            let tbl = Table {
                inputs: (0..rows as u64).map(B::from).collect(),
                outputs: (0..rows as u64).map(B::from).collect(),
            };
            let rs: Vec<B> = (0..n).map(|_| B::from(rng.gen_range(0u64..rows as u64))).collect();
            let ro = rs.clone(); // identity table: output == input
            let pt2: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(3u64 + i as u64), B::from(7u64))).collect();
            let oc2 = EvalClaim { value: eval_base_at_ext(&ro, &pt2), point: pt2 };

            // Under ZKML_PROFILE=1 this reports the LogUp prover's internal split
            // (`logup.h_inverse` vs `logup.commit`), which is how the helper-column
            // inversion was caught eating 56% of this arm at 2^18.
            crate::profile::reset();
            let t0 = Instant::now();
            let mut tp2 = Transcript::new(b"rc-meas");
            let (_c2, rc_proof) =
                prove_lookup_chained_committed_ext(&rs, &ro, &tbl, n_vars, &oc2, &mut tp2)
                    .expect("range check proves");
            let rc_prove = t0.elapsed();
            crate::profile::print_report(&format!("LogUp prove 2^{n_vars}"), rc_prove);
            let t0 = Instant::now();
            let mut tv2 = Transcript::new(b"rc-meas");
            assert!(
                verify_lookup_chained_committed_ext(&oc2, n_vars, &tbl, &mut tv2, &rc_proof).is_some()
            );
            let rc_verify = t0.elapsed();
            let rc_bytes = rc_proof.proof_bytes();

            let win = if rc_prove < cast_prove && rc_bytes < cast_bytes { "LogUp WINS" } else { "cast wins" };
            println!(
                "2^{:<5} prove {:>7.2?} vfy {:>7.2?} {:>8} B | prove {:>7.2?} vfy {:>7.2?} {:>8} B | {}",
                n_vars, cast_prove, cast_verify, cast_bytes, rc_prove, rc_verify, rc_bytes, win
            );
        }
    }

    fn logup_measure_reveal_vs_committed() {
        let fp8 = silu_table::<B>();
        let bf16 = silu_bf16_table::<B>();
        for n_vars in [10usize, 13, 16] {
            run("fp8-silu (256)", &fp8, n_vars);
        }
        for n_vars in [13usize, 16, 18] {
            run("bf16-silu (65280)", &bf16, n_vars);
        }
    }
}
