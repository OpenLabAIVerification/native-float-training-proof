//! **The movable part of the resident claim-plumbing toolkit's VERIFIER half.**
//!
//! `TCB_SPLIT_MAP.md` §4.1 called `resident::reduce` "a PERFECT alternating
//! split" — `X_reduce` / `verify_X_reduce`, pair by pair, 4 `S` + 20 `V` + 22
//! `P`. The classification is right and the ordering in §5.2 is WRONG, which
//! this module records by being smaller than that count implies:
//!
//! **11 of the 16 `verify_*` in `resident::reduce` are THIN DELEGATIONS** into
//! `stark::attn::ext`, `stark::train::ext`, `cast`, `lookup` or `stark::norm` — the
//! resident prover shares one verifier with the host prover ON PURPOSE, which is
//! the invariant that stops the four parallel argument families drifting. And
//! three of the proof STRUCTS (`CastReduceProof`, `LookupReduceProof`,
//! `MatmulBtReduceProof`'s consumers) embed a struct owned by one of those
//! modules. So `resident::reduce`'s verifier half cannot precede the stratum-1
//! remainder; it FOLLOWS it.
//!
//! What is here is what needs nothing else: the pure `S` leaves, the two
//! Fiat-Shamir absorbs, and the four self-contained verifiers.

pub mod masked_arm;
pub mod masked_port;
use crate::goldilocks::Goldilocks;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::SumcheckExtProof;
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use crate::goldilocks::lift;

/// eq-weights of an extension point, little-endian (`bit_j(i) ↔ z[j]`).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// `eq(a, b) = Π_j [a_j·b_j + (1−a_j)(1−b_j)]` — the multilinear eq kernel at two
/// extension points, which the verifier needs to evaluate an eq-weight MLE
/// without materializing it. ONE body, beside the tensor it pairs with.
pub use crate::goldilocks::eq_eval as eq_at;

// ---------------------------------------------------------------------------
// rowscale
// ---------------------------------------------------------------------------

pub struct RowscaleReduceProof {
    pub sumcheck: SumcheckExtProof,
    /// Final evaluation of the PUBLIC row-weight operand (verifier recomputes it).
    pub u_final: E,
    pub x_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

impl RowscaleReduceProof {
    /// The empty shape option (c) at `mlp.h` carries (no row-scale reduction).
    pub fn stub() -> Self {
        RowscaleReduceProof {
            sumcheck: SumcheckExtProof { round_polys: Vec::new() },
            u_final: E::zero(),
            x_final: E::zero(),
            masked: None,
        }
    }
    pub fn is_stub(&self) -> bool {
        self.sumcheck.round_polys.is_empty() && self.u_final.is_zero() && self.x_final.is_zero()
    }
}

/// Domain tag for the row-scale vector's Fiat–Shamir binding.
pub const ROWSCALE_TAG: &[u8] = b"zkml/rowscale-vector/v1";

/// Bind the PUBLIC row-scale vector into the transcript BEFORE the sum-check
/// draws its first challenge.
///
/// # Why this exists (the `attn_r` / `rf` reciprocal-binding gap)
///
/// `scale` is a public proof parameter that both sides rebuild the sum-check's
/// first operand from, and the verifier's rebuild is what makes the row scaling
/// binding *given that both sides hold the same vector*. Nothing forced that.
/// `AttnPublic::attn_r` and `verify_mlp_half_sound_general`'s `rf` reach the
/// verifier as ARGUMENTS, so a prover and a verifier could agree on a wrong row
/// scale and be wrong together — the same "BINDS without VALIDATING" shape the
/// exponent ledger closed for the fracs (`SOUNDNESS.md`, net (2)), and the same
/// unbound-public-parameter class as the Ligero opening and `WideExpConfig`.
///
/// Absorbing here does NOT certify that `scale` is the true per-row rsqrt — only
/// `reduce::check_rsqrt_approx` does that, and only the TRAINING chain has one.
/// What it buys on the inference chain, which has no such certificate, is that
/// the row scale is fixed before THIS reduce's first challenge only (earlier
/// challenges of the composed order precede it; at version 4 RS14 binds it first).
pub fn absorb_row_scales(t: &mut Transcript, scale: &[B]) {
    t.absorb_bytes(ROWSCALE_TAG);
    t.absorb_u64s(&[scale.len() as u64]);
    t.absorb_field_elements(scale);
}

/// Verifier for `rowscale_reduce`. Rebuilds the PUBLIC row-weight operand from
/// `scale` and checks the sum-check's final evaluation of it — this is what makes
/// the (host-computed, O(seq)) row scaling binding.
pub fn verify_rowscale_reduce(
    scale: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &RowscaleReduceProof,
) -> Option<EvalClaim<E>> {
    verify_rowscale_reduce_arm(scale, None, n_row_vars, n_col_vars, n_claim, t, proof)
}

/// [`verify_rowscale_reduce`] with the row scales EITHER in the clear (`link ==
/// None`, what ships) OR committed (`ZKML_COMMITTED_ROWSCALE=1`,
/// `crate::committed_rowscale`).
///
/// ONE body and not two, because the two arms differ in exactly two lines and a
/// second copy of a verifier is the defect class this repo keeps re-finding
/// (`leaner-code-and-gate-discipline`): the absorb takes the commitment ROOT in
/// the vector's place at the same point in the stream, and the `u_final` check
/// becomes a CLAIM on the committed concatenation instead of an O(2ⁿ)
/// recomputation. Everything else — the arity of the incoming claim, the
/// sum-check, the product tie, the outgoing claim point — is shared.
///
/// The committed arm CANNOT check `scale.len()`; the arity it loses is
/// re-established once, at the concatenation
/// (`committed_rowscale::concat_message`), and the claim it raises is at
/// `n_row_vars + n_slot_vars` variables so a site of the wrong row arity raises
/// a point of the wrong length and `verify_batch_claims` refuses it.
#[allow(clippy::too_many_arguments)]
pub fn verify_rowscale_reduce_arm(
    scale: &[B],
    link: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &RowscaleReduceProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.rowscale");
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report("rowscale", masked_port::rowscale(scale, link, n_row_vars, n_col_vars, n_claim, t, proof));
    }
    if n_claim.point.len() != n_row_vars + n_col_vars {
        return None;
    }
    match link {
        None => {
            if scale.len() != 1usize << n_row_vars {
                return None;
            }
            absorb_row_scales(t, scale);
        }
        Some(rs) => {
            // NOT `scale.is_empty()`: the PROVER's own `AttnPublic` carries the
            // plaintext beside the link (it has to — `rowscale_reduce` folds it
            // into the sum-check's public operand), and the prover self-check
            // runs this very verifier over that struct. The emptiness of the
            // SHIPPED vectors is a property of the PROOF, so it is screened
            // where the proof is (`resident::model::sound::verify_model_sound_views`'s
            // arm screen), which is also the only place it is testable.
            if rs.n_row_vars != n_row_vars {
                return None;
            }
            crate::committed_rowscale::absorb_row_scale_link(t, 1usize << n_row_vars, rs.c);
        }
    }
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let (r_r2, expected) =
        crate::sumcheck_ext::verify_ext(n_claim.value, n_row_vars, &proof.sumcheck, t)?;
    if expected != proof.u_final * proof.x_final {
        return None;
    }
    match link {
        None => {
            let eq_r = eq_weights_ext(r_r);
            let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
            if proof.u_final != crate::sumcheck_ext::eval_ext_mle(&u, &r_r2) {
                return None;
            }
        }
        Some(rs) => rs.push_u_final(r_r, &r_r2, proof.u_final)?,
    }
    let x_point: Vec<E> = r_c.iter().chain(&r_r2).copied().collect();
    Some(EvalClaim { point: x_point, value: proof.x_final })
}

// ---------------------------------------------------------------------------
// split_sum
// ---------------------------------------------------------------------------

/// Verifier for `split_sum_claim`: absorb the prover's revealed `B(r)` and
/// derive the two claims identically.
pub fn verify_split_sum_claim(
    sum_claim: &EvalClaim<E>,
    b_at: E,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>) {
    let _g = crate::profile::scope("vfy.split");
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&b_at));
    (
        EvalClaim { point: sum_claim.point.clone(), value: sum_claim.value - b_at },
        EvalClaim { point: sum_claim.point.clone(), value: b_at },
    )
}

/// Verifier for `split_sum_n`: absorb identically, then REJECT unless the
/// revealed term values sum to the incoming claim.
pub fn verify_split_sum_n(
    sum_claim: &EvalClaim<E>,
    ats: &[E],
    t: &mut Transcript,
) -> Option<Vec<EvalClaim<E>>> {
    let _g = crate::profile::scope("vfy.split");
    t.absorb_ext_slice(ats);
    if ats.iter().fold(E::zero(), |a, &v| a + v) != sum_claim.value {
        return None;
    }
    Some(ats.iter().map(|&v| EvalClaim { point: sum_claim.point.clone(), value: v }).collect())
}

// ---------------------------------------------------------------------------
// hadamard
// ---------------------------------------------------------------------------

pub struct HadamardReduceProof {
    pub sumcheck: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub a_final: E,
    pub b_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

/// Verifier for `hadamard_reduce`: the eq-weight's final evaluation is checked
/// with the eq kernel (no O(2ⁿ) work), which is what binds the claim point.
pub fn verify_hadamard_reduce(
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HadamardReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_hadamard_reduce_at("hadamard", n_vars, h_claim, t, proof)
}

/// `verify_hadamard_reduce` at a named call site (C1a class A: swiglu).
pub fn verify_hadamard_reduce_at(
    site: &str,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HadamardReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.hadamard");
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report(site, masked_port::hadamard_at(site, n_vars, h_claim, t, proof));
    }
    if h_claim.point.len() != n_vars {
        return None;
    }
    let (point, expected) =
        crate::sumcheck_ext::verify3_ext(h_claim.value, n_vars, &proof.sumcheck, t)?;
    if expected != eq_at(&h_claim.point, &point) * proof.a_final * proof.b_final {
        return None;
    }
    Some((
        EvalClaim { point: point.clone(), value: proof.a_final },
        EvalClaim { point, value: proof.b_final },
    ))
}

// ---------------------------------------------------------------------------
// batch — the ABSORB only. `verify_batch_claims` delegates into
// `stark::attn::ext::verify_batch_n_core_ext` and stays in `zkml-proto` until that
// module splits.
// ---------------------------------------------------------------------------

/// Absorb the claims a batch is about BEFORE the RLC challenge is squeezed.
///
/// This is what makes the RLC binding, and it is easy to get wrong: the batch
/// sum-check accepts iff `Σ αᵗ·(vₜ − f(pₜ)) = 0`. If `α` is drawn FIRST, that is
/// one linear equation in the claimed values and a prover simply solves it for
/// one `vₜ` — an arbitrary lie in one claim, paid for by the others. Fixing the
/// values first makes it a nonzero polynomial in `α`, so Schwartz–Zippel binds
/// every claim.
///
/// Claim values reach here as the `*_final` fields of upstream sum-check proofs,
/// and `sumcheck_ext::verify_ext` absorbs only ROUND POLYNOMIALS — the finals
/// never enter the transcript on their own. So nothing else pins them.
pub fn absorb_claims(t: &mut Transcript, claims: &[EvalClaim<E>]) {
    for c in claims {
        t.absorb_ext_slice(&c.point);
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&c.value));
    }
}

/// The largest frac `verify_cast_reduce_scaled` will entertain. Chosen as
/// `wide::pow2`'s cached half-range minus one so that (a) every legitimate frac
/// in the tree is far inside it, (b) `frac as i32` is exact, (c) the difference
/// of two admissible fracs cannot overflow `i32`, and (d) `pow2` can never assert
/// on a value derived from proof metadata.
pub const FRAC_DOMAIN_MAX: u32 = 1023;

// ---------------------------------------------------------------------------
// STEP 6 — the RESIDENT prover's verifiers (TCB_SPLIT_MAP.md §5.2).
//
// §5.2 (a) got the shape exactly right: eleven of these twelve are THREE-LINE
// DELEGATIONS into `cast`, `lookup`, `stark::attn::ext` and `stark::train::ext`,
// because the resident prover shares ONE verifier with the host prover on
// purpose — that is the invariant stopping the four parallel argument families
// drifting ("fix one, grep for siblings"). So they could not move until their
// targets did, and now that those have, they follow with no edits at all.
//
// `CastReduceProof` and `LookupReduceProof` EMBED `cast::CastProof` and
// `lookup::ChainedLookupProof`, which is the other half of why they waited.
//
// The TWELFTH, `verify_drmsnorm_reduce`, is still in `zkml-proto`: it delegates
// to `stark::train::ext::verify_drmsnorm_matrix_chained_ext`, the one member of
// that hub that stayed behind because it names `stark::norm::RmsNormParams` and
// calls `reduce::check_rsqrt_approx` (the rsqrt accuracy-band workstream's
// files). It follows them.
// ---------------------------------------------------------------------------

pub struct MatmulReduceProof {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
    pub b_final: E,
    /// Masked DS (private profile, version 4): `mu_t` first on the wire, no weight-side final.
    pub mu_t: Option<E>,
    /// Masked port block (Part F, activation matmuls av_mm and scores_mm); None in the clear form.
    pub masked: Option<crate::resident::reduce::masked_port::MaskedPort>,
}

/// Verifier for [`matmul_reduce`] — the HOST body
/// ([`crate::stark::attn::ext::verify_matmul_virtual_core_ext`]), verbatim.
///
/// This used to be a second, independent copy of that body: same point-layout
/// split, same `verify_ext`, same product check, same reassembly. Step 3a's
/// inventory listed the pair as UNPINNED, and the answer to an unpinned
/// duplicate is to stop having one. `MatmulReduceProof` and the host's
/// `MatmulVirtualProofExt` are field-identical, which is why the core takes the
/// FIELDS: the delegation costs no conversion and no clone.
pub fn verify_matmul_reduce(
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.matmul");
    crate::stark::attn::ext::verify_matmul_virtual_core_ext(
        n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, &proof.sumcheck, proof.a_final,
        proof.b_final, t,
    )
}

/// [`verify_matmul_reduce`] at a WEIGHT operand of the port (`site`; `head` =
/// `(h, n)` for the per-head and per-group instances). Under a private-weights
/// statement (version 4) this is the masked arm: `mu_t`, the form (b) rounds
/// and the activation final, the closing claim a linear claim for `O_end`, and
/// the weight claim a placeholder no caller may open (spec 11.6 (d), (h);
/// v1.4.7 E-17). In every other statement it is the open arm, byte for byte,
/// and a proof that carries `mu_t` is refused.
#[allow(clippy::too_many_arguments)]
pub fn verify_matmul_reduce_w(
    site: crate::skel::v4port::Site,
    head: Option<(usize, usize)>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if crate::skel::v4v::msc_ds::active() {
        return crate::skel::v4v::msc_ds::verify_weight_ds(
            site, head, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof,
        );
    }
    if proof.mu_t.is_some() {
        eprintln!("[V4] REFUSED {} ({site:?})", crate::skel::v4v::msc_ds::NAME_OPEN_STMT);
        return None;
    }
    verify_matmul_reduce(n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, proof)
}

pub struct MatmulBtReduceProof {
    pub sumcheck: SumcheckExtProof,
    pub grad_out_final: E,
    pub w_final: E,
    /// Masked gather DS (11.6 (h), E-17): `mu_t`; then no `w_final` on the wire.
    pub mu_t: Option<E>,
}

/// Verifier for [`matmul_reduce_bt`] — the HOST body
/// ([`crate::stark::train::ext::verify_backward_input_matmul_core_ext`]), verbatim.
///
/// It is `verify_backward_input_matmul_ext` minus the PCS check, because here `W`
/// stays virtual and its claim is discharged upstream (by the master tie) rather
/// than by an opening — and that difference is now the ONLY difference, because
/// the shared core is where both bodies live. Kept beside
/// [`verify_matmul_reduce`]: same shape, opposite contraction axis, and the point
/// splits are where these two get confused.
pub fn verify_matmul_reduce_bt(
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &MatmulBtReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.matmul");
    crate::stark::train::ext::verify_backward_input_matmul_core_ext(
        n_s_vars, n_v_vars, n_w_row_vars, grad_in_claim, &proof.sumcheck, proof.grad_out_final,
        proof.w_final, t,
    )
}

/// Verifier for [`outer_reduce`] — a thin alias for the HOST verifier (argument
/// order matched to `outer_reduce`'s), so the resident and host provers share one
/// verifier. Rejects a bumped `grad_W` claim at the sum-check.
pub fn verify_outer_reduce(
    n_s_vars: usize,
    n_a_col_vars: usize,
    n_g_col_vars: usize,
    grad_w_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::BackwardMatmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.outer");
    crate::stark::train::ext::verify_backward_matmul_ext(
        n_a_col_vars,
        n_s_vars,
        n_g_col_vars,
        grad_w_claim,
        t,
        proof,
    )
}

pub struct CastReduceProof<T: crate::dyadic::Dyadic> {
    pub cast: crate::cast::CastProof<B, T>,
    /// Bytes the reveal moves D→H (`(sign, magnitude, target)` per element).
    pub reveal_bytes: usize,
    /// The committed (LogUp) discharge, when this site took one.
    /// `COMMITTED_CAST_BUILD.md` §9.1.
    ///
    /// **This doc used to say "Always `None` today — nothing constructs a
    /// `Some`, and every `verify_cast_reduce*` below refuses one". BOTH HALVES
    /// ARE FALSE**, and were by the time it was written:
    ///
    /// * `zkml_proto::resident::reduce::committed_cast_discharge_prove` (its
    ///   `src/resident/reduce.rs:709`) constructs a `Some`, and
    ///   `cast_reduce_scaled` routes to it on exactly
    ///   [`committed_cast_discharge`];
    /// * [`verify_cast_reduce_scaled`]'s dispatch below ACCEPTS one on the
    ///   `(Some, true)` arm. [`verify_cast_reduce_blocked`] is the only
    ///   `verify_cast_reduce*` that refuses unconditionally, via
    ///   [`refuse_committed`], and it refuses for a reason of its own (per-block
    ///   fracs, see that function).
    ///
    /// It is a doc asserting a negative the code falsifies — the class that
    /// misled the reveal-elimination roadmap into costing the committed cast as
    /// unbuilt. Cite the dispatch, not this comment.
    ///
    /// **IT IS ON THE WIRE.** `proof_wire.rs:920-938` — `put` writes
    /// `put_opt_pw(w, &self.committed)` and `get` reads it back, in the same
    /// version bump as the row-scale certificate. What still does not travel is
    /// `reveal_bytes`, which `get` reconstructs as 0.
    pub committed: Option<crate::cast::CommittedCastProof>,
}

impl<T: crate::dyadic::Dyadic> CastReduceProof<T> {
    /// The record of a cast that was NOT RUN — `mlp.xc` on the bf16 committed
    /// arm (`resident::mlp::sound::xc_cast_skipped`): no reveal, no commitment.
    /// A reveal is TOTAL (`2^n_vars >= 1` records), so an empty one with no
    /// commitment is unambiguous, and the codec carries it as it carries any
    /// other `CastReduceProof`.
    pub fn skipped() -> Self {
        CastReduceProof {
            cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
            reveal_bytes: 0,
            committed: None,
        }
    }
    /// The shape [`Self::skipped`] produces, and the shape the verifier demands
    /// at a skipped site.
    pub fn is_skipped(&self) -> bool {
        self.cast.revealed.is_empty() && self.committed.is_none()
    }
}

/// **THE DISCHARGE PREDICATE — one body, both parties, no proof input.**
/// `COMMITTED_CAST_BUILD.md` §2.3, §2.4.
///
/// Three clauses, and each is derived rather than handed over:
///
/// * `T::COMMITTED_CAST_CAPABLE` — a compile-time property of a type that
///   appears in both signatures (§1.1's `Fp8` filter);
/// * `committed_cast_version()` — the process's protocol VERSION, read from the
///   environment once. Not a per-site choice; a prover and a verifier on
///   different versions produce different proof SHAPES and the dispatch's
///   mismatch arms refuse them;
/// * `committed_cast_site(n_vars, target_frac)` — the size/frac gate, over
///   `n_vars` from the statement's shape and a `target_frac` that
///   `absorb_cast_frac` binds before any challenge.
///
/// The prover calls this same function. That is deliberate: the alternative —
/// a flag in the proof — is a value reaching the verifier without reaching the
/// statement, i.e. the round-10 defect shape.
pub fn committed_cast_discharge<T: crate::dyadic::Dyadic>(
    site: CastSite,
    n_vars: usize,
    target_frac: u32,
) -> bool {
    site == CastSite::CommittedEligible
        && T::COMMITTED_CAST_CAPABLE
        && crate::cast::committed_cast_version() >= 1
        // The bf16 alphabet is its own knob (`ZKML_COMMITTED_BF16`), read here
        // and nowhere else, so both parties derive it on the same predicate.
        && (T::LEAN_ALPHABET != Some(crate::committed_cast_lean::Alphabet::Bf16)
            || crate::cast::committed_bf16_on())
        && crate::cast::committed_cast_site::<T>(n_vars, target_frac)
}

/// **ISSUE #123: UNDER THE PRIVATE CAST VERSION, NO ELIGIBLE SITE REVEALS.**
/// `Some(msg)` exactly when the process speaks version 2 (every private
/// bundle), the site is [`CastSite::CommittedEligible`] and its type and knobs
/// would commit it, and [`committed_cast_discharge`] still says no. Under v2 the
/// size gate is gone, so the only way left is the FRAC hatch: a target frac
/// outside Design L's window. Its fallback is the reveal, which publishes every
/// element of an activation tensor (`mlp.gate` at the synthetic fixtures,
/// `v_pre` whenever `n1_frac + frac(Wv) < 10`). The prover refuses instead, the
/// way `mlp::sound::committed_h_refusal` always has. Prover-side only: the
/// reveal is the prover's own data, and the verifier's derivation is unchanged.
pub fn private_cast_reveal_refusal<T: crate::dyadic::Dyadic>(
    site: CastSite,
    n_vars: usize,
    target_frac: u32,
) -> Option<String> {
    let would_commit = site == CastSite::CommittedEligible
        && T::COMMITTED_CAST_CAPABLE
        && crate::cast::committed_cast_version() >= 2
        && (T::LEAN_ALPHABET != Some(crate::committed_cast_lean::Alphabet::Bf16)
            || crate::cast::committed_bf16_on());
    (would_commit && !committed_cast_discharge::<T>(site, n_vars, target_frac)).then(|| {
        format!(
            "ZKML_COMMITTED_CAST=2 (the private bundles' cast version): a committed-eligible \
             cast site of 2^{n_vars} elements has target frac {target_frac}, outside Design L's \
             window [{}, {}], and the only other arm is the REVEAL — every element of an \
             activation tensor in the clear under a private profile. Refused (issue #123). \
             Move the frac into the window (the production row scale is ZKML_R_FRAC=6), or \
             run `open`.",
            crate::cast::COMMITTED_CAST_FRAC_MIN,
            crate::cast::COMMITTED_CAST_FRAC_MAX,
        )
    })
}

/// **ISSUE #123: THE NARROWEST ACTIVATION TENSOR MUST BE WIDE ENOUGH TO HIDE.**
/// `Some(msg)` when the activation class is asked for and the per-head tensors
/// (`attn.q_roped`/`k_roped`/`v_pre` and the head-domain requant columns, all
/// `seq × d_head`) are below the first width whose hiding pad can cover
/// `K·T` at the shipped `T` ([`crate::hash_pcs::hiding_is_a_promise_here`],
/// `n_vars` 13). Below it no committed arm can hide them, so a private profile
/// cannot keep its promise; the prover refuses at startup, naming the minimum
/// seq. Every wider activation tensor is `seq × d_model` or `seq × d_ff`.
pub fn activation_width_refusal(n_s_vars: usize, n_dim_vars: usize) -> Option<String> {
    #[cfg(any(test, feature = "test-support"))]
    if BELOW_FLOOR.with(|c| c.get()) {
        return None;
    }
    let t = zkml_verifier::sound_inference::MIN_PCS_QUERIES;
    let hides = |ns: usize| crate::hash_pcs::hiding_is_a_promise_here(ns + n_dim_vars, t, true);
    if hides(n_s_vars) {
        return None;
    }
    let min_s = (n_s_vars..63).find(|&s| hides(s)).unwrap_or(63);
    Some(format!(
        "ZKML_PRIVACY_PROFILE (ZKML_HIDE=...,activations): the per-head activation tensors \
         `attn.q_roped`/`attn.k_roped`/`attn.v_pre` and the requant columns are seq x d_head = \
         2^{n_s_vars} x 2^{n_dim_vars} = 2^{} elements, below the narrowest width a hiding pad \
         can cover at T = {t}. A private profile cannot hide them at this shape. Minimum seq at \
         d_head 2^{n_dim_vars}: 2^{min_s} = {} tokens (ZKML_SEQ_VARS >= {min_s}). Refused at \
         startup (issue #123).",
        n_s_vars + n_dim_vars,
        1u64 << min_s,
    ))
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static BELOW_FLOOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// **TEST-ONLY, THREAD-LOCAL, RAII**: lift [`activation_width_refusal`] for
/// this thread. For the red team ONLY — its gates prove the activation class
/// at `seq × d_head = 2^12` on purpose, to measure what a below-floor width
/// leaks (`redteam_acthide`). A product run cannot reach it.
#[cfg(any(test, feature = "test-support"))]
pub struct BelowFloorForRedTeam(bool);

#[cfg(any(test, feature = "test-support"))]
impl BelowFloorForRedTeam {
    pub fn on() -> Self {
        BelowFloorForRedTeam(BELOW_FLOOR.with(|c| c.replace(true)))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for BelowFloorForRedTeam {
    fn drop(&mut self) {
        BELOW_FLOOR.with(|c| c.set(self.0));
    }
}

/// **WHICH CAST SITE this is** — the clause `committed_cast_discharge` was
/// missing, and the reason `COMMITTED_CAST_BUILD.md` §11.2's "two sites" was
/// not what the code did.
///
/// The other three clauses of the discharge predicate are a property of the
/// TYPE, of the process, and of the shape. None of them can tell `attn.n1_wide`
/// from `attn.q_roped`: both are `Fp8`, both clear the size gate at real dims,
/// and both carry a representable frac. So at version 1 EVERY `Fp8` cast routed
/// through [`crate::resident::reduce::verify_cast_reduce_scaled`] flipped, not
/// the two §11.2 names — and the sites that flipped uninvited are exactly the
/// ones the exponent ledger reads in ways the committed arm cannot serve
/// (`check_tightened` on `mlp.h`, `revealed_realized_frac` on `layer.x3`, which
/// carries the INTER-LAYER chain).
///
/// It is a CALL-SITE constant on both sides, not a proof field: the statement's
/// dataflow says which cast this is, and prover and verifier read it from the
/// same place they read `n_vars` — the code that spells the model out.
///
/// # THE SITE CENSUS (issue #14), reference shape
///
/// L = 16, seq 4096, `d_model` 2048, `d_ff` 8192, `d_head` 64, 32 q / 8 kv.
/// `n_vars` is per CALL, so a per-head site is counted at `d_head` width and
/// its layer total is the per-call width times the head count.
///
/// | site | prover call | `T` | `n_vars` | arm | refused by |
/// |---|---|---|---|---|---|
/// | `attn.x2` | `resident/attn/sound.rs:396` | Bf16 | 23 | **committed** (bf16 knob) | — since 2026-09-15; TYPE without `ZKML_COMMITTED_BF16` |
/// | `attn.q_roped` ×32 | `resident/attn/sound.rs:608` | Fp8 | 18 | **committed** | — (#37) |
/// | `attn.k_roped` ×8 | `resident/attn/sound.rs:641` | Fp8 | 18 | **committed** | — (#37) |
/// | `attn.v_pre` ×8 | `resident/attn/sound.rs:656` | Fp8 | 18 | **committed** | — (#37) |
/// | **`attn.n1_wide`** | `resident/attn/sound.rs:689` | Fp8 | 23 | **committed** | — |
/// | `mlp.h` | `resident/mlp/sound.rs:1744` | Fp8 | 25 | reveal | VARIANT |
/// | `mlp.normed` | `resident/mlp/sound.rs:1822` | Fp8 | 23 | reveal | LEDGER |
/// | `mlp.xc` | `resident/mlp/sound.rs:1857` | Bf16 | 23 | **skipped** (bf16 knob) | — since 2026-09-15; TYPE without `ZKML_COMMITTED_BF16` |
/// | `layer.x3` | `resident/layer_sound.rs:128` | Bf16 | 23 | **committed** (bf16 knob) | — since 2026-09-15; TYPE without `ZKML_COMMITTED_BF16` |
/// | `mlp.out` | `resident/layer_sound.rs:141` | Bf16 | 23 | **committed** (bf16 knob) | — since 2026-09-15; TYPE without `ZKML_COMMITTED_BF16` |
///
/// Every line is an INFERENCE-path site; the training spine runs the same
/// forward with the input operand edge OFF, so it has the same list minus
/// `mlp.normed`. Nothing on this list is training-only.
///
/// The four refusal mechanisms are DISTINCT and only one of them is the one the
/// roadmap named:
///
/// * **TYPE — REFUTED 2026-09-15.** `T::COMMITTED_CAST_CAPABLE` is now
///   `T::LEAN_ALPHABET.is_some()`, and `Bf16` has one:
///   `committed_cast_lean::Alphabet::Bf16`, Design L over the FTZ'd bf16 grid at
///   the site's frac with a per-row half-ulp column. `mlp-residual.md` §5's
///   "arithmetically impossible" priced the format's saturation row, which no
///   wide integer reaches. The four sites are served under a SECOND knob,
///   `ZKML_COMMITTED_BF16` (`cast::committed_bf16_on`, a clause of
///   [`committed_cast_discharge`]), so version 1 alone is unchanged; `mlp.xc`,
///   the identity cast, is SKIPPED rather than committed
///   (`resident::mlp::sound::xc_cast_skipped`). The exponent ledger's six
///   bf16-sourced rows become format BOUNDS (`bf16_alphabet_frac`), and the
///   whole-model gate measures the logits bit-identical across the knob. The
///   paragraph below is the pre-refutation state, kept because the census's
///   MiB figures and the §8.11 measurements were taken in it.
///
/// * **TYPE (as it was)** — `T::COMMITTED_CAST_CAPABLE`. Design L's witness is `as_fp8` and
///   its alphabet is the 256-row fp8 grid, so `Bf16` cannot enter
///   (`crate::fp8::Fp8`'s impl is the only `true`). Four sites, structural, and
///   between them the LARGEST bf16 group in the layer.
/// * **SIZE** — [`crate::cast::committed_cast_site`]'s
///   `n_vars >= COMMITTED_CAST_MIN_VARS`. **ISSUE #37 SETTLED THIS ROW.** The
///   constant was 23 and the three RoPE/V sites are `2^18` per call, so they
///   were refused — but the constant is a PROVE-TIME crossover chosen in the
///   wrapper's currency, not a soundness gate, and the three sites carry no
///   TYPE, VARIANT or LEDGER blocker. It is now **18**, and the three sites are
///   tagged [`CastSite::CommittedEligible`] at their call sites.
///
///   **Lowering the constant alone would have been a NO-OP**, and that is the
///   part the census's "refused by SIZE" column obscured: all three called
///   `cast_reduce`, which hard-codes [`CastSite::RevealOnly`], so
///   [`committed_cast_discharge`]'s FIRST clause refused them before the size
///   gate was ever consulted. Six call sites had to move — three prover, three
///   verifier.
///
///   **A FOURTH mechanism shows up here that the census does not list: FRAC.**
///   `committed_cast_site` also requires
///   `committed_cast_lean::site_params(target_frac).supported()`, i.e.
///   `target_frac ∈ [10, 53]`. `rope_out_frac` is the structural constant
///   `9 + rope_cfg.table_frac_bits()` (`src/stark/forward.rs:175`) and is in
///   band at every shape, so `q_roped`/`k_roped` always qualify. `v_pre_frac`
///   is `scale::operand_frac` OF THE DATA and is therefore shape-dependent: it
///   is 7 on the `sound_fx_inputs` fixture (below the band, site declines) and
///   in band on the realistic whole-model fixture
///   (`resident::model::sound`'s `exposure_3_…`, which measures all three
///   committed and the proof verifying). A deployment cannot assume `v_pre`
///   is served.
/// * **VARIANT** — [`verify_cast_reduce_blocked`] / [`refuse_committed`].
///   `cast_reduce_blocked` carries a per-BLOCK `tensor_frac` where `LeanParams`
///   holds one scalar, so one Design L call cannot span its blocks. This is the
///   BIGGEST single site in the layer (`2^25`).
/// * **LEDGER** — `mlp.normed` alone. See [`CastSite::CommittedEligible`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastSite {
    /// Every cast the committed discharge may not serve. Always the reveal.
    RevealOnly,
    /// **`attn.n1_wide` (B11), plus `q_roped`, `k_roped` and `v_pre` since issue
    /// #37** — see the census on the enum above for why each of the remaining
    /// six is refused, and by WHICH mechanism.
    ///
    /// This doc said "and after issue #14 still only that" while three call
    /// sites in `resident/attn/sound.rs` already passed it. Corrected
    /// 2026-09-04. #37 also found a FIFTH mechanism the census does not list —
    /// FRAC, `target_frac ∈ [10, 53]` — which makes `v_pre` unservable at
    /// shapes where `operand_frac` of the data falls below the band.
    ///
    /// The reason B11 is the one that works is narrow and worth keeping in
    /// view: its ONLY exponent-ledger read is the target ALPHABET
    /// (`LayerExpProbe::n1_s`), and
    /// [`crate::resident::model::sound::committed_alphabet_frac`] serves that
    /// with a public format constant that is an UPPER BOUND on the honest
    /// value. Every other fp8 site above the size gate reads something the
    /// format does not bound.
    ///
    /// # `mlp.normed` (B3), ADJUDICATED — structurally ineligible
    ///
    /// The blocker was named as a comment; this is what reading the code says,
    /// and it is worse than the comment implied because it is TWO-SIDED.
    ///
    /// `crate::resident::model::sound::layer_exp_probe` builds the probe's
    /// `normed_edge` as `nc.cast.revealed.iter().map(|(_, mg, _)| *mg).max()`
    /// and [`crate::resident::model::sound::validate_exponent_rows`] then refuses
    /// unless `normed_op_frac == scale::operand_frac::<Fp8>(that max)`. On the
    /// committed arm `revealed` is empty, the `max` is `unwrap_or(0)`,
    /// `operand_frac(0)` is 0, and an HONEST run is refused. So the committed
    /// path must supply the buffer's EXACT widest integer magnitude, or
    /// something equivalent to it.
    ///
    /// **Half of that is already free, and it is the wrong half.** Design L's
    /// public sparse exception list IS the saturation set (see
    /// `committed_cast_lean`'s module doc, item 4: a listed element is checked
    /// against `|w| >= T` with `T = MANT_MAX·2^(f+K_MAX)`, and an unlisted
    /// saturating element leaves `U`'s range and the argument refuses). For
    /// `Fp8`, `MANT_MAX·2^K_MAX = 15·2^5 = 480`, which is exactly
    /// `scale::operand_frac`'s own `sat`. So `exceptions.is_empty()` certifies
    /// `max_mag <= sat·2^target_frac`, i.e. `operand_frac(max_mag) <=
    /// normed_op_frac` — the NO-SATURATION side — for free and with no new
    /// protocol, up to the boundary convention at `|w| = T`.
    ///
    /// What is missing is MAXIMALITY: that one binade less would saturate. And
    /// that is the side that matters, because over-declaring `normed_op_frac`
    /// shrinks `σ = normed_frac − normed_op_frac`, which scales the operand DOWN
    /// onto fp8's grid and flushes it toward zero. At
    /// `crate::cast::COMMITTED_CAST_FRAC_MAX = 53` (38, then 40, then 53 over 2026-09-22) against a measured honest 18
    /// that is twenty binades of flush — the MLP half deleted, and proven
    /// correctly. Same shape as an unscreened `mlp_rf = 0`. A one-sided row does
    /// not close it, so the EQUALITY is load-bearing.
    ///
    /// **What a committed B3 would have to supply**, in increasing order of new
    /// material:
    ///
    /// 1. A DERIVATION, not a declaration. `normed = xc · rf` exactly
    ///    (`rowscale_reduce` contracts precisely that product), `rf` is a public
    ///    verifier-held row scale, and `mlp.xc`'s reveal is `Bf16` and therefore
    ///    can never be committed. So the verifier CAN recompute `max_mag`
    ///    without B3's reveal — but only from B-`xc`'s. Two consequences: the
    ///    derivation has to run where both the `xc` reveal and `rf` are in hand,
    ///    which `layer_exp_probe` deliberately is not (it takes a `LayerProof`
    ///    and no row scales, and it exists so the streaming auditor never holds
    ///    a layer); and it makes B3's privacy CONDITIONAL on a reveal surviving
    ///    elsewhere, which is not privacy.
    /// 2. A MAX argument over the committed columns, or one opened element
    ///    exhibiting the argmax at a Boolean point. `O(1)` on the wire, but it
    ///    is protocol Design L does not have.
    ///
    /// **BUILT, option 2 (issue #123, wire v35)**: under cast version 2 B3 is
    /// committed and `MlpHalfProof::normed_exhibit` carries the argmax, tied to
    /// `normed` at its own binary point; the verifier demands an empty exception
    /// list for the upper side (`resident::mlp::sound::committed_normed_arm`).
    /// Versions 0/1 keep the reveal.
    ///
    /// Executed by `resident::reduce::ccast_tests`'s
    /// `the_committed_arm_carries_nothing_the_normed_op_ledger_row_can_read`.
    CommittedEligible,
}

/// The fail-closed arm for the cast entries the committed discharge does NOT
/// serve — today that is [`verify_cast_reduce_blocked`] alone.
///
/// `cast_reduce_blocked` carries a per-BLOCK `tensor_frac` while `LeanParams`
/// holds one scalar `frac_bits`, so one Design L call cannot span its blocks
/// (`COMMITTED_CAST_BUILD.md` §1.1, third filter; §5 step 3 is where that
/// changes). Until it does, a committed payload arriving here is refused
/// outright rather than re-verified as a reveal.
fn refuse_committed<T: crate::dyadic::Dyadic>(proof: &CastReduceProof<T>) -> bool {
    proof.committed.is_some()
}

/// Verifier for [`cast_reduce`] — the HOST cast verifier verbatim
/// (`cast::verify_chained_ext`): it re-checks every revealed rounding in the
/// integer domain, absorbs identically, checks the out-claim against the
/// revealed output MLE, and returns the wide claim.
pub fn verify_cast_reduce<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    frac_bits: u32,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    // NO `vfy.cast` SCOPE HERE, DELIBERATELY. This is a thin wrapper over
    // `verify_cast_reduce_scaled`, which opens `vfy.cast` itself — so scoping
    // both nested the leaf INSIDE ITSELF, and `profile::print_phase_leaves` adds
    // a leaf's seconds to `LEAF Σ` once per registered scope. The same wall was
    // therefore counted twice: the keyed share inflates and the residue SHRINKS,
    // which is the one direction an apportionment must never be wrong in — it
    // makes unexplained time disappear. Measured at the scale model of
    // `docs/analysis/verify-leaves.md` §3: `region_report` (which counts by
    // `depth > 0`, so re-entry is free) saw 0.628 s of residue where `LEAF Σ` saw
    // 0.531 s — an 18 % under-report. `vfy.split` and `vfy.matmul` have the same
    // two-site shape but are SIBLINGS (neither calls the other), so they are
    // correct as they stand. Gated by `the_cast_leaf_is_not_nested_in_itself`.
    verify_cast_reduce_scaled::<T>(
        CastSite::RevealOnly,
        out_claim,
        n_vars,
        frac_bits,
        frac_bits,
        t,
        proof,
    )
}

/// Verifier for [`cast_reduce_scaled`]. The host cast verifier runs VERBATIM at
/// `target_frac` — so it reconstructs `2^s · wide`, `s = wide_frac − target_frac`
/// — and the induced claim is divided by that public power of two to land on
/// `wide`. Both fracs are public and transcript-bound (see
/// [`cast_reduce_scaled`]), so this is a bookkeeping step, not a trusted one:
/// a verifier told the wrong `wide_frac` computes a different claim and the
/// hadamard reduction above the cast refuses it.
///
/// # The frac DOMAIN is checked FIRST, and that is not decoration
///
/// Both fracs are `u32` and the scale exponent is an `i32`. Computing it as
/// `target_frac as i32 - wide_frac as i32` is WRONG for fracs at or above `2^31`:
/// each cast is itself a wrap, and their difference wraps a second time, so
/// `(wide_frac, target_frac) = (0, u32::MAX)` — a difference of `2^32 − 1` —
/// silently yields `s = −1` and an `unscale` of `2^-1`. That is a public
/// parameter turning into a value the verifier computes from *by wrapping*, i.e.
/// the exact "a new public parameter is a new place to be UNBOUND" defect class.
///
/// [`FRAC_DOMAIN_MAX`] closes it AHEAD of the cast, so the wrap is unreachable
/// rather than merely unlikely — this must not depend on some caller's exponent
/// validator having a row for this site. The cap is far above every legitimate
/// frac in the tree ([`crate::scale::MANTISSA_BITS`] is 62, and the widest a
/// lifted `out_cast_fracs` can produce is bounded by the same budget), and it is
/// tied to `wide::pow2`'s own cached domain — so this ALSO converts what used to
/// be a verifier-side PANIC (`pow2`'s `assert!(e.abs() < HALF)`, reachable from
/// untrusted proof metadata) into a clean fail-closed `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_cast_reduce_scaled<T: crate::dyadic::Dyadic>(
    site: CastSite,
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    wide_frac: u32,
    target_frac: u32,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.cast");
    // FAIL-CLOSED on the domain, BEFORE the cast verifier and before any i32
    // narrowing. See the doc comment: this is what makes the narrowing exact.
    if wide_frac > FRAC_DOMAIN_MAX || target_frac > FRAC_DOMAIN_MAX {
        return None;
    }
    // THE DISCHARGE DISPATCH — `COMMITTED_CAST_BUILD.md` §2.4's table, and the
    // whole of §2.3's "both sides DERIVE the gate".
    //
    // `committed_cast_discharge` is a pure function of `T`, the environment's
    // protocol VERSION, and two public scalars the verifier already holds. The
    // proof carries NO flag. The two mismatch arms are what make that true: a
    // proof whose shape disagrees with the derived discharge is refused in BOTH
    // directions, so a `Some(committed)` can never be re-verified as a reveal
    // (the "wrong output still VERIFIES" shape) and a reveal can never be
    // silently accepted where the statement's shape demanded a commitment.
    let c = match (&proof.committed, committed_cast_discharge::<T>(site, n_vars, target_frac)) {
        (Some(cc), true) => {
            // `absorb_cast_frac` leads on BOTH arms: on the reveal side it is
            // inside `verify_chained_multi_ext`, here it is explicit, and the
            // prover open-codes the same call before branching. `target_frac`
            // is therefore bound before Design L squeezes anything.
            crate::cast::absorb_cast_frac(t, target_frac);
            let mut v =
                crate::cast::verify_committed_cast::<T>(std::slice::from_ref(out_claim), n_vars, target_frac, t, cc)
                    .ok()?;
            v.pop()?
        }
        (None, false) => {
            crate::cast::verify_chained_ext::<T>(out_claim, n_vars, target_frac, t, &proof.cast).ok()?
        }
        _ => return None,
    };
    if wide_frac == target_frac {
        return Some(c);
    }
    // Both fracs are now `<= FRAC_DOMAIN_MAX < 2^31`, so each `as i32` is exact
    // and their difference cannot overflow — and it lands inside `pow2`'s domain.
    // The power of two is a BASE-field constant lifted into the extension, not an
    // extension exponentiation: `wide::pow2` is `PrimeField`-only and `E` is a
    // quadratic extension.
    let unscale = <E as ark_ff::Field>::from_base_prime_field(crate::wide::pow2::<B>(
        target_frac as i32 - wide_frac as i32,
    ));
    Some(EvalClaim { point: c.point, value: c.value * unscale })
}

/// Verifier for [`cast_reduce_blocked`] — the host
/// [`crate::cast::verify_chained_blocked_ext`] verbatim, with the same
/// fail-closed frac-domain guard [`verify_cast_reduce_scaled`] documents.
pub fn verify_cast_reduce_blocked<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    wide_frac: u32,
    tensor_frac: u32,
    block: usize,
    t: &mut Transcript,
    proof: &CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    // NOT KEYED, deliberately: `cast_reduce_blocked` and its verifier are the
    // wall-#7 agent's hot zone (`TRAIN_PORT_PLAN.md` §3 sequencing constraint,
    // RED list). Lever #3 (sharding the down-GEMM) moves this function, so I2
    // leaves it alone and `vfy.cast` under-reports the per-block operand cast by
    // exactly this call. Close it with wave 4.
    if wide_frac > FRAC_DOMAIN_MAX || tensor_frac > FRAC_DOMAIN_MAX {
        return None;
    }
    if refuse_committed(proof) {
        return None;
    }
    crate::cast::verify_chained_blocked_ext::<T>(
        out_claim, n_vars, wide_frac, tensor_frac, block, t, &proof.cast,
    )
    .ok()
}

pub struct LookupReduceProof {
    pub lookup: crate::lookup::ChainedLookupProof,
    /// Bytes the perm reveal moves D→H (one index per element).
    pub reveal_bytes: usize,
}

impl LookupReduceProof {
    /// The record a protocol version that has NO gather permutation leaves
    /// behind — `resident::mlp::sound`'s committed lookup (version 2). The
    /// verifier REFUSES a non-empty perm there, so this is not an "unused
    /// field" convention but the value that arm's shape check demands.
    pub fn empty() -> Self {
        LookupReduceProof {
            lookup: crate::lookup::ChainedLookupProof { perm: Vec::new() },
            reveal_bytes: 0,
        }
    }
}

/// Verifier for [`lookup_reduce`] — the HOST lookup verifier verbatim
/// (`stark::attn::ext::verify_lookup_chained_spec_ext`): binds the table to its
/// public pointwise `spec`, range-checks the perm, recomputes both vectors from
/// the table, checks the out-claim, and returns the values claim.
///
/// **`spec` IS MANDATORY** (`VERIFIER_BOUNDARY.md` finding #6, closed
/// 2026-08-04). This was a bare passthrough to `verify_lookup_chained_ext`, the
/// delegate marked "UNSOUND FOR A PROVER-SUPPLIED TABLE" — the unbound twin of
/// the very function whose spec check closed the A5 constant-42-SiLU forgery
/// (`resident::mlp::sound::tests::a5_forged_lookup_tables_reject`). It was also
/// PRODUCTION-DEAD, which is why nothing had noticed: the only non-test callers
/// of `lookup_reduce` are `resident/mlp/sound.rs:2102` (forward SiLU) and
/// `:2717` (backward SiLU'), and their verifiers called
/// `verify_lookup_chained_spec_ext` / `verify_dsilu_ext` directly, bypassing
/// this wrapper entirely.
///
/// Rather than delete it, the forward path now ROUTES THROUGH IT
/// (`verify_mlp_half_sound_general`), so the twin is live, safe, and there is one
/// call path instead of a shelf and a gun. Transcript-identical either way — the
/// spec check draws and absorbs nothing.
pub fn verify_lookup_reduce(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &crate::lookup::Table<B>,
    spec: crate::stark::attn::ext::TableSpec<'_>,
    t: &mut Transcript,
    proof: &LookupReduceProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.lookup");
    crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        out_claim, n_vars, table, spec, t, &proof.lookup,
    )
}

/// Verifier for [`dmul_reduce`] — a thin alias for the HOST verifier, so the
/// resident and host provers share one verifier. Returns
/// `(grad_h-claim, a-claim, b-claim)`; rejects a bumped incoming claim at the
/// corresponding hadamard sum-check.
pub fn verify_dmul_reduce(
    n_vars: usize,
    grad_a_claim: &EvalClaim<E>,
    grad_b_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::DmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.dmul");
    crate::stark::train::ext::verify_dmul_ext(n_vars, grad_a_claim, grad_b_claim, t, proof)
}

/// Verifier for [`dsoftmax_reduce`] — a thin alias for the HOST verifier
/// (argument order matched to `dsoftmax_reduce`'s), so the resident and host
/// provers share one verifier. Returns `(grad_P-claim, P-claim)`; rejects a
/// bumped `grad_z` claim at the Term2 sum-check and a wrong revealed `dot` at
/// the (d) RLC.
pub fn verify_dsoftmax_reduce(
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::DsoftmaxProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let _g = crate::profile::scope("vfy.dsoftmax");
    crate::stark::train::ext::verify_dsoftmax_matrix_ext(n_row_vars, n_col_vars, grad_z_claim, t, proof)
}

pub struct BatchClaimsProof {
    pub sumcheck: SumcheckExtProof,
    pub f_final: E,
    /// Masked port unit (MV2a, DEV): None unless the masked-port arm is on.
    pub masked: Option<masked_port::MaskedPort>,
}

impl BatchClaimsProof {
    /// The HOST [`crate::stark::attn::ext::BatchTwoProofExt`] this proof IS.
    /// [`batch_claims`] is `prove_batch_n_ext`'s protocol (and, at two claims,
    /// `prove_batch_two_ext`'s) with the same `absorb_claims`-then-squeeze order,
    /// so `verify_batch_n_ext` / `verify_batch_two_ext` accept it unchanged. The
    /// host struct is what the composed proof structs (`DmulProofExt`,
    /// `DrmsNormMatrixProofExt`, …) carry.
    pub fn into_host(self) -> crate::stark::attn::ext::BatchTwoProofExt {
        crate::stark::attn::ext::BatchTwoProofExt { sumcheck: self.sumcheck, f_final: self.f_final }
    }
}

/// Verifier for [`batch_claims`] — the HOST body
/// ([`crate::stark::attn::ext::verify_batch_n_core_ext`]), verbatim: rebuild the
/// RLC target and check the fused weight's evaluation at the sum-check point via
/// the eq kernel (no O(2ⁿ) work).
///
/// This was `verify_batch_n_ext`'s near-verbatim twin, and the pair
/// `verifier_twin_pins` PIN 1 gates. The two guards this copy had and the host
/// did not — `claims.is_empty()` and the per-claim arity check — MOVED UP into
/// the shared core rather than being dropped: step 3a measured them as defence
/// in depth, and a consolidation should lose the duplication, not the defence.
/// See the core's doc for why the host's later rejection route is not a
/// substitute for them.
pub fn verify_batch_claims(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &BatchClaimsProof,
) -> Option<EvalClaim<E>> {
    verify_batch_claims_at("batch", n_vars, claims, t, proof)
}

/// `verify_batch_claims` with the site; a clear batch under Part F passes only at CLEAR_AT_C1A.
pub fn verify_batch_claims_at(
    site: &str,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &BatchClaimsProof,
) -> Option<EvalClaim<E>> {
    let _g = crate::profile::scope("vfy.batch");
    // Z2-B: at 0xF5 a head batch of a part off CLEAR_AT_C1B is a masked head port unit. A clear
    // form of it is refused by the part's own name; the masked form runs in the head port space
    // (its closing takes the head layer key and is bound at O_end, never in a layer T2).
    if masked_port::statement() && masked_port::head_masked(site) {
        if proof.masked.is_none() {
            if let Some(p) = masked_port::part_of_clear_site(site) {
                if let Err(name) = masked_port::c1b_gate(p) {
                    eprintln!("[V4] REFUSED {name} ({site})");
                    return None;
                }
            }
            return None;
        }
        let Some(tag) = masked_port::head_site_static(site) else { return None };
        let saved = crate::skel::v4port::take_layer();
        crate::skel::v4port::restore_layer(Some(crate::skel::mask_slot::HEAD_PORT_LAYER));
        let r = masked_port::report(site, masked_port::batch_at(site, n_vars, claims, t, proof));
        crate::skel::v4port::restore_layer(saved);
        if r.is_some() && !masked_port::tag_last_closing(tag) {
            eprintln!("[V4] REFUSED head unit closing not recorded ({site})");
            return None;
        }
        return r;
    }
    if (masked_port::statement() || masked_port::bytes_5_6()) && masked_port::CLEAR_AT_C1A.contains(&site) {
        if proof.masked.is_some() {
            eprintln!("[V4] REFUSED {} ({site})", masked_port::NAME_MASKED_AT_CLEAR_SITE);
            return None;
        }
        if let Err(name) = masked_port::clear_site_ok(site) {
            eprintln!("[V4] REFUSED {name} ({site})");
            return None;
        }
        return crate::stark::attn::ext::verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, t);
    }
    if masked_port::arm_runs(&proof.masked) {
        return masked_port::report(site, masked_port::batch_at(site, n_vars, claims, t, proof));
    }
    crate::stark::attn::ext::verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, t)
}

/// Verifier for [`sgd_reduce`] — a thin alias for the HOST verifier, so the two
/// provers share one verifier. See the note above on why it is total.
pub fn verify_sgd_reduce(
    lr: B,
    wprime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &crate::stark::train::ext::SgdUpdateProofExt,
) -> (EvalClaim<E>, EvalClaim<E>) {
    let _g = crate::profile::scope("vfy.sgd");
    crate::stark::train::ext::verify_sgd_update_ext(lr, wprime_claim, t, proof)
}

#[cfg(test)]
mod leaf_nesting_tests {
    /// GATE — `vfy.cast` must be opened at exactly ONE site in this file.
    ///
    /// `verify_cast_reduce` is a thin wrapper over `verify_cast_reduce_scaled`.
    /// While BOTH opened a `vfy.cast` scope the leaf nested inside itself and
    /// `profile::print_phase_leaves` added the same wall to `LEAF Σ` twice, which
    /// under-reports the residue — see the comment at the deletion site.
    ///
    /// A source scan and not a timing test on purpose: `profile::enabled()` is a
    /// `OnceLock` over the environment, so a test cannot turn profiling on, and
    /// the registry is process-global so a test that could would not be
    /// parallel-safe. This gate is a pure string count over one file: it runs in
    /// the suite, needs no `#[ignore]`, and fails the moment the scope comes back.
    #[test]
    fn the_cast_leaf_is_not_nested_in_itself() {
        let src = include_str!("reduce.rs");
        // Assembled rather than written out, or the pattern would match ITSELF in
        // the scanned source and the gate would count 2 while green.
        let pat = format!("{}(\"vfy.{}\")", "scope", "cast");
        let n = src.matches(&pat).count();
        assert_eq!(
            n, 1,
            "`vfy.cast` is opened at {n} sites in resident/reduce.rs; \
             `verify_cast_reduce` delegates to `verify_cast_reduce_scaled`, so a second \
             scope nests the leaf inside itself and double-books it into `LEAF Σ`"
        );
    }
}
