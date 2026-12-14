//! **THE WIRED COMMITTED CAST — the gates that run at the CALL SITE.**
//!
//! `COMMITTED_CAST_BUILD.md` §5.1. Design L's own unit gates
//! (`committed_cast_lean::tests`) drive `prove_lean_cast` / `verify_lean_cast`
//! directly; none of them can see the DISPATCH, the parameter derivation, the
//! claim plumbing or the reveal/committed mismatch arms. `MEMORY:
//! cuda-gated-test-is-not-a-test` is the standing rule: a module-level gate
//! does not transfer to a call site, so every gate here goes through
//! [`crate::resident::reduce::cast_reduce`] /
//! [`crate::resident::reduce::cast_reduce_scaled`] and the PRODUCTION verifier
//! `zkml_reduction::resident::reduce::verify_cast_reduce{,_scaled}`.
//!
//! # The size the gates run at, and why it is not 23
//!
//! `COMMITTED_CAST_MIN_VARS = 23` and §10.2 measures the committed prover at
//! 373–461× the reveal in the limbed regime, so an honest 2^23 site is ~1290 s.
//! [`CommittedCastOverride`] lowers the gate for THIS THREAD only; everything
//! else — the predicate, the parameters, the transcript, the verifier — is the
//! production one. See its doc for why that is not a hole.
//!
//! # The two shapes
//!
//! Both phase-1 shapes route through `cast_reduce_scaled`, so both are covered
//! here by what distinguishes them:
//!
//! | site | shape |
//! |---|---|
//! | **B11** `attn.n1_wide` (`resident/attn/sound.rs`) | `wide_frac == target_frac` |
//! | **B3** `mlp.normed` (`resident/mlp/sound.rs`) | `wide_frac > target_frac`, the operand edge |
//!
//! B11 is `CastSite::CommittedEligible` in the model; B3 is not yet (see
//! `resident::reduce::CastSite`). Its SHAPE is still gated here, because the
//! shape is what Design L has to survive and the site identity is a separate
//! question with its own model-level gate.

use crate::committed_cast_lean::{build_witness, prove_from_witness};
use zkml_reduction::committed_cast_lean::{layout, pair_of, site_params, LeanParams, L_A, L_Q, L_W};
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks as B, Ext as E};
use crate::gpu_pipeline::GpuPipeline;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use ark_ff::{UniformRand, Zero};
use ark_std::test_rng;
use zkml_reduction::cast::CommittedCastOverride;
use zkml_reduction::resident::reduce::CastSite;

// The four production entries, spelled with the PHASE-1 SITE IDENTITY. Every
// gate in this file is about a site the dispatch is ALLOWED to route to Design
// L, so `CastSite::CommittedEligible` is part of the fixture rather than part of
// the thing under test; `resident::model::sound`'s
// `only_the_two_phase_1_sites_take_the_committed_arm` is what gates the other
// value. Shims, rather than one more argument at twenty call sites.
#[allow(clippy::too_many_arguments)]
fn cast_reduce<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    wide: &crate::gpu_pipeline::DeviceResident<B>,
    out: &[T],
    nr: usize,
    nc: usize,
    frac: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, zkml_reduction::resident::reduce::CastReduceProof<T>) {
    cast_reduce_scaled::<T>(p, wide, out, nr, nc, frac, frac, out_claim, t)
}

#[allow(clippy::too_many_arguments)]
fn cast_reduce_scaled<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    wide: &crate::gpu_pipeline::DeviceResident<B>,
    out: &[T],
    nr: usize,
    nc: usize,
    wide_frac: u32,
    target_frac: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, zkml_reduction::resident::reduce::CastReduceProof<T>) {
    crate::resident::reduce::cast_reduce_scaled::<T>(
        CastSite::CommittedEligible,
        p,
        wide,
        out,
        nr,
        nc,
        wide_frac,
        target_frac,
        out_claim,
        t,
    )
}

fn verify_cast_reduce<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    frac: u32,
    t: &mut Transcript,
    proof: &zkml_reduction::resident::reduce::CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    verify_cast_reduce_scaled::<T>(out_claim, n_vars, frac, frac, t, proof)
}

fn verify_cast_reduce_scaled<T: crate::dyadic::Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    wide_frac: u32,
    target_frac: u32,
    t: &mut Transcript,
    proof: &zkml_reduction::resident::reduce::CastReduceProof<T>,
) -> Option<EvalClaim<E>> {
    zkml_reduction::resident::reduce::verify_cast_reduce_scaled::<T>(
        CastSite::CommittedEligible,
        out_claim,
        n_vars,
        wide_frac,
        target_frac,
        t,
        proof,
    )
}

/// A frac the real `mlp.normed` operand edge was MEASURED at
/// (`COMMITTED_CAST_BUILD.md` §8: `layer 0 normed: frac 22 -> op_frac 18`), and
/// one that is LIMBED at `SITE_RANGE_BITS` — the regime every production site
/// runs in and the only one §10 measured.
const TARGET_FRAC: u32 = 18;
/// The `attn.n1_wide` / `mlp.normed` WIDE frac from the same log line.
const WIDE_FRAC: u32 = 22;
const NR: usize = 2;
const NC: usize = 3;
const N: usize = 1 << (NR + NC);

/// Wide values that are exact dyadics at [`TARGET_FRAC`] and span the fp8 range
/// from the subnormal shelf (`2·2^-9`) up to ~1, so the corpus exercises
/// `pair_of`'s `k = −9` rows as well as the normal ones.
fn wide_at_target() -> Vec<B> {
    (0..N)
        .map(|i| {
            let mag = (1u64 << 10) + (i as u64) * 8191;
            crate::wide::fixed_point_to_field::<B>(i % 3 == 0, mag, TARGET_FRAC)
        })
        .collect()
}

fn honest_out(wide_at_target: &[B]) -> Vec<Fp8> {
    crate::cast::cast_values::<B, Fp8>(wide_at_target, TARGET_FRAC)
}

fn out_field_claim(out: &[Fp8], point: Vec<E>) -> EvalClaim<E> {
    use crate::dyadic::Dyadic;
    let f: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    EvalClaim { value: eval_base_at_ext(&f, &point), point }
}

fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}

// ---------------------------------------------------------------------------
// SITE 1 — B11 `attn.n1_wide`, `cast_reduce`, `wide_frac == target_frac`.
// ---------------------------------------------------------------------------

/// CONTROL + the whole of the wiring, in one gate: at a site the gate admits,
/// `cast_reduce` emits a COMMITTED discharge and no reveal at all, the
/// production verifier accepts it, and the claim it lands on is the TRUE wide
/// MLE at a point squeezed AFTER the commitments.
#[test]
fn site_1_the_committed_discharge_verifies_and_carries_no_reveal() {
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));

    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"ccast-site1");
    let (in_claim, proof) =
        cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt);

    // §3.2: `absorb_revealed` is GONE, and with it the per-element record.
    assert!(proof.committed.is_some(), "the gate admitted this site; the discharge must be committed");
    assert!(proof.cast.revealed.is_empty(), "a committed site reveals nothing");
    assert_eq!(proof.reveal_bytes, 0, "and therefore hashes no reveal record");

    assert_eq!(in_claim.value, eval_base_at_ext(&wide, &in_claim.point), "in-claim is the true wide MLE");
    // The binding step survives the swap of arguments: ρ is squeezed after the
    // column commitments and the incoming claim, never handed over.
    assert_ne!(in_claim.point, out_claim.point, "ρ must be post-commitment");

    let mut vt = Transcript::new(b"ccast-site1");
    let v = verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &proof)
        .expect("the honest committed discharge must verify");
    assert_eq!((v.point, v.value), (in_claim.point, in_claim.value));
}

/// **THE FORGERY GATE, RE-RUN AT THE SITE** — §5.1 item 1.
///
/// Three corruptions of the CAST WITNESS, each proved honestly from the forged
/// columns (so the attack reaches the verifier as a well-formed proof, not as a
/// malformed one) and each refused by the production verifier:
///
/// 1. **`w` bumped at one element** — the wide value the cast claims to have
///    rounded is not the one the chain carries. Dies at Z1.
/// 2. **THE ULP FORGERY** — the output code at one element is swapped for its
///    neighbour and `U` is RE-SOLVED so that Z1 still holds exactly. Z1 cannot
///    see this one; `U` leaves `[0, 2^W)` and only the RANGE half of the merged
///    lookup can refuse it. This is the attack the reveal path's `rounding_ok`
///    catches per record, and it is the one that says Design L is a cast
///    argument rather than an arithmetic identity.
/// 3. **the out-claim bumped** — the claim tie (`a(pt) = out(pt)·2^f`).
///
/// Every arm asserts the CONTROL too: the same machinery on the honest witness
/// verifies. A refusal that also refuses the honest run is not a gate.
#[test]
fn site_1_a_corrupted_cast_witness_is_refused_by_the_production_verifier() {
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let params = site_params(TARGET_FRAC);
    let mut rng = test_rng();
    let point = rand_point(NR + NC, &mut rng);

    // CONTROL: the honest witness, proved through the same private entry the
    // dispatch uses, verifies through the production verifier.
    let honest_claim = out_field_claim(&out, point.clone());
    assert_eq!(
        prove_and_verify_witness(&build_witness(&wide, &out, &params).expect("honest"), &honest_claim),
        Outcome::Verified,
        "CONTROL: the honest witness must verify, or the refusals below prove nothing"
    );

    // (1) `w` bumped: the committed wide value is not the chain's.
    let mut w_bumped = build_witness(&wide, &out, &params).expect("honest");
    w_bumped.cols[L_W][3] += B::from(1u64);
    assert_eq!(
        prove_and_verify_witness(&w_bumped, &honest_claim),
        Outcome::VerifierRefused,
        "a bumped `w` must reach the VERIFIER and be refused there: the cast would \
         otherwise be about a different input than the chain carries"
    );

    // (2) THE ULP FORGERY. Swap the output code and re-solve `U` from Z1
    // (`U = HB − q·(w − a)`), so the zero-check is satisfied EXACTLY and the
    // only gate left is the range half of the lookup.
    let k = 5usize;
    let mut forged_out = out.clone();
    forged_out[k] = neighbouring_code(out[k]);
    assert_ne!(forged_out[k], out[k], "the forgery must actually move the output");
    let forged_claim = out_field_claim(&forged_out, point.clone());
    let ulp = ulp_forged_witness(&wide, &out, &forged_out, k, &params);
    assert_eq!(
        prove_and_verify_witness(&ulp, &forged_claim),
        Outcome::VerifierRefused,
        "an off-by-one-ulp output with a re-solved U must PROVE (Z1 is satisfied by \
         construction) and then be refused by the RANGE half of the lookup — if this \
         reads ProverRefused the harness, not the argument, rejected the attack"
    );

    // (3) the claim tie: the same honest proof, a bumped out-claim.
    let bumped = EvalClaim { point, value: honest_claim.value + E::from(1u64) };
    assert_eq!(
        prove_and_verify_witness(&build_witness(&wide, &out, &params).expect("honest"), &bumped),
        Outcome::VerifierRefused,
        "a bumped out-claim must fail the `a(pt) = out(pt)·2^f` tie at the VERIFIER"
    );
}

/// The ulp-forged witness: honest everywhere, except that element `k` commits
/// the FORGED code's `(a, q)` and the `U` that makes Z1 hold for it.
fn ulp_forged_witness(
    wide: &[B],
    out: &[Fp8],
    forged_out: &[Fp8],
    k: usize,
    p: &LeanParams,
) -> crate::committed_cast_lean::LeanWitness {
    use zkml_reduction::committed_cast_lean::{centered_for_test, embed_i128};
    let mut wit = build_witness(wide, out, p).expect("honest base witness");
    let lay = layout(p);
    let (a_int, q_int) = pair_of(forged_out[k], p).expect("the neighbour is a legal code");
    let w_int = centered_for_test(wit.cols[L_W][k]);
    let u_int = p.hb() - q_int * (w_int - a_int);
    wit.cols[L_A][k] = embed_i128(a_int);
    wit.cols[L_Q][k] = embed_i128(q_int);
    // `U` and `V` carry the re-solved residual. Written MOD p through the limb
    // split, which is the forger's best shot: recomposition holds by
    // construction and only the range TABLE can reject.
    let v_int = 2 * p.hb() - u_int;
    if let Some(c) = lay.u_col {
        wit.cols[c][k] = embed_i128(u_int);
    }
    if let Some(c) = lay.v_col {
        wit.cols[c][k] = embed_i128(v_int);
    }
    for (grp, val) in [(lay.u_limb.clone(), u_int), (lay.v_limb.clone(), v_int)] {
        if let Some((base, ws)) = grp {
            let mut rest = val as u128;
            for (j, &w) in ws.iter().enumerate() {
                wit.cols[base + j][k] = B::from((rest & ((1u128 << w) - 1)) as u64);
                rest >>= w;
            }
        }
    }
    wit
}

/// A different, legal fp8 code — the ulp neighbour when there is one.
fn neighbouring_code(q: Fp8) -> Fp8 {
    use crate::dyadic::Dyadic;
    let bits = <Fp8 as Dyadic>::to_bits(q);
    let cand = <Fp8 as Dyadic>::from_bits(bits + 1);
    if <Fp8 as Dyadic>::to_bits(cand) == bits { <Fp8 as Dyadic>::from_bits(bits - 1) } else { cand }
}

/// What happened to a (possibly forged) witness. The three outcomes are kept
/// APART on purpose: "the prover could not build it" and "the verifier refused
/// it" are different properties, and a forgery gate that scores them the same
/// passes when the attack was merely unrepresentable by this harness rather
/// than by the argument.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    ProverRefused,
    VerifierRefused,
    Verified,
}

/// Prove a (possibly forged) witness at the site's parameters and run it
/// through the PRODUCTION verifier, mirroring `cast_reduce`'s transcript ops.
fn prove_and_verify_witness(
    wit: &crate::committed_cast_lean::LeanWitness,
    out_claim: &EvalClaim<E>,
) -> Outcome {
    let params = site_params(TARGET_FRAC);
    let mut pt = Transcript::new(b"ccast-forge");
    crate::cast::absorb_cast_frac(&mut pt, TARGET_FRAC);
    let Some((_claims, lean)) = prove_from_witness(
        wit,
        NR + NC,
        &params,
        std::slice::from_ref(out_claim),
        &mut pt,
    ) else {
        return Outcome::ProverRefused;
    };
    let proof = zkml_reduction::resident::reduce::CastReduceProof::<Fp8> {
        cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
        reveal_bytes: 0,
        committed: Some(zkml_reduction::cast::CommittedCastProof::new(lean)),
    };
    let mut vt = Transcript::new(b"ccast-forge");
    match verify_cast_reduce::<Fp8>(out_claim, NR + NC, TARGET_FRAC, &mut vt, &proof) {
        Some(_) => Outcome::Verified,
        None => Outcome::VerifierRefused,
    }
}

// ---------------------------------------------------------------------------
// SITE 2 — B3 `mlp.normed`, `cast_reduce_scaled`, the OPERAND EDGE.
// ---------------------------------------------------------------------------

/// §5 step 2. The operand edge decodes the wide buffer at `wide_frac` and states
/// the targets at `target_frac`, so Design L — which has ONE scalar `frac_bits`
/// — must be given the buffer PRE-MULTIPLIED by `2^s`. This gate is what says
/// that arithmetic is right: the claim the verifier lands on must be the TRUE
/// wide MLE at `wide_frac`, unscaled, exactly as the reveal arm's is.
///
/// It is a separate gate from site 1 and not a parameter of it, because the two
/// sites differ in the ONE thing that could be got wrong.
#[test]
fn site_2_the_operand_edge_scale_composes_outside_design_l() {
    assert!(WIDE_FRAC > TARGET_FRAC, "the operand edge is a DOWN-scale; s = wide - target");
    let _o = CommittedCastOverride::on(NR + NC);
    // The buffer the chain carries is at `wide_frac`; the same integers, read
    // `s` bits further down.
    let at_target = wide_at_target();
    let s = WIDE_FRAC - TARGET_FRAC;
    let down = crate::wide::pow2::<B>(-(s as i32));
    let wide: Vec<B> = at_target.iter().map(|v| *v * down).collect();
    let out = honest_out(&at_target);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));

    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"ccast-site2");
    let (in_claim, proof) = cast_reduce_scaled::<Fp8>(
        &mut p, &dev, &out, NR, NC, WIDE_FRAC, TARGET_FRAC, &out_claim, &mut pt,
    );
    assert!(proof.committed.is_some());
    assert_eq!(proof.reveal_bytes, 0);
    assert_eq!(
        in_claim.value,
        eval_base_at_ext(&wide, &in_claim.point),
        "the emitted claim is about the WIDE buffer at wide_frac, not the scaled one"
    );

    let mut vt = Transcript::new(b"ccast-site2");
    let v = verify_cast_reduce_scaled::<Fp8>(
        &out_claim, NR + NC, WIDE_FRAC, TARGET_FRAC, &mut vt, &proof,
    )
    .expect("the honest operand-edge committed discharge must verify");
    assert_eq!((v.point, v.value), (in_claim.point, in_claim.value));

    // And the scale is not decorative: a verifier told the wrong `wide_frac`
    // lands somewhere else, which is what the hadamard above the cast refuses.
    let mut vt2 = Transcript::new(b"ccast-site2");
    let w = verify_cast_reduce_scaled::<Fp8>(
        &out_claim, NR + NC, WIDE_FRAC + 1, TARGET_FRAC, &mut vt2, &proof,
    )
    .expect("a wrong wide_frac is a bookkeeping error, not a refusal");
    assert_ne!(w.value, in_claim.value, "the unscale must actually depend on wide_frac");
}

// ---------------------------------------------------------------------------
// SITE 3 — the SwiGLU OUTLIER, ABOVE THE OLD FRAC-40 CEILING.
// ---------------------------------------------------------------------------

/// **THE FIXTURE THE CEILING REFUSED.** A `mlp.h`-shaped buffer whose widest
/// element is `2^16` — `2^7` further over fp8's max than the layer-1 outlier
/// that measured `h_op_frac` 40 on the real checkpoint
/// (`docs/findings/private-weights-l16-ceiling.md` §1). It proves and verifies
/// on the committed arm; before `committed_cast_lean::fp8_row_halfulp` it was
/// not a provable site at all, because `COMMITTED_CAST_FRAC_MAX` was 40 and this
/// buffer's operand frac is 43.
///
/// Three things are deliberately NOT hand-picked, because a fixture whose
/// exponent chain is reverse-engineered from the answer proves nothing:
///
/// * `h_frac` is `scale::guard_budget`'s answer, read off `cast_h_operand`;
/// * `h_op_frac` is `scale::operand_frac` of the buffer's OWN widest mantissa,
///   also read off the edge — the same number `validate_exponents` recomputes;
/// * the decision is `committed_h_refusal`, the one predicate the prover, its
///   post-forward backstop and `examples/hfrac_preflight.rs` all share.
///
/// What IS chosen is the outlier's size, and it is chosen to land strictly above
/// 40 — the assertion says so rather than the comment.
#[test]
fn site_3_a_swiglu_outlier_above_the_old_ceiling_proves_and_verifies() {
    use zkml_reduction::cast::COMMITTED_CAST_FRAC_MAX;
    use zkml_reduction::resident::mlp::sound::{
        committed_h_arm, committed_h_refusal, CommittedMlpHOverride,
    };
    /// The frac the real checkpoint's layer 1 declares for `h` (§1's table).
    const H_FRAC: u32 = 35;
    /// The ceiling this branch replaced, named so the gate reads as a
    /// DIFFERENTIAL against it rather than as a constant.
    const OLD_CEILING: u32 = 40;

    let _m = CommittedMlpHOverride::on(true);
    let _o = CommittedCastOverride::on(NR + NC);

    let mut h: Vec<B> = (0..N)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, 1 + (i as u64) * 8191, H_FRAC))
        .collect();
    // THE OUTLIER: |h| = 2^16, i.e. mantissa 2^51 at `h_frac` 35.
    h[5] = crate::wide::fixed_point_to_field::<B>(false, 1u64 << (16 + H_FRAC), H_FRAC);

    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&h);
    let edge = crate::resident::mlp::sound::cast_h_operand(
        &mut p,
        &dev,
        zkml_reduction::scale::Frac(H_FRAC),
    );
    assert_eq!(edge.h_frac, H_FRAC, "an odd mantissa is present, so `guard_budget` tightens nothing");
    assert!(
        edge.h_op_frac > OLD_CEILING,
        "the fixture must sit ABOVE the old ceiling (h_op_frac {})",
        edge.h_op_frac
    );
    assert!(edge.h_op_frac <= COMMITTED_CAST_FRAC_MAX, "…and inside the new window");
    // MEASURED, and pinned so the fixture cannot drift off the point it makes:
    // `operand_frac(2^51) = 43` — three fracs above the ceiling this replaced.
    assert_eq!(edge.h_op_frac, 43, "the outlier's own operand frac");

    // THE DECISION. `committed_h_refusal` returned `Some(..)` here until the
    // per-row regime landed — that refusal IS `chat-demo.md`'s blocker, one
    // binade further out.
    assert!(committed_h_arm(NR + NC, edge.h_op_frac), "frac {}", edge.h_op_frac);
    assert!(
        committed_h_refusal(Some(1), NR + NC, edge.h_op_frac).is_none(),
        "the arm must fire at frac {}",
        edge.h_op_frac
    );

    // …AND IT PROVES. The per-tensor operand edge — `prove_committed_h`'s step
    // (2) with the block residual left out, which is the call the frac cap gates.
    let out = crate::cast::cast_values_scaled_checked::<B, Fp8>(&h, H_FRAC, edge.h_op_frac)
        .expect("the operand frac is saturation-free by construction");
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));
    let mut pt = Transcript::new(b"ccast-site3");
    let (in_claim, proof) = cast_reduce_scaled::<Fp8>(
        &mut p, &dev, &out, NR, NC, H_FRAC, edge.h_op_frac, &out_claim, &mut pt,
    );
    assert!(proof.committed.is_some(), "the gate admitted this site; it must be committed");
    assert!(proof.cast.revealed.is_empty(), "…and a committed site reveals no `h`");

    let mut vt = Transcript::new(b"ccast-site3");
    let v = verify_cast_reduce_scaled::<Fp8>(
        &out_claim, NR + NC, H_FRAC, edge.h_op_frac, &mut vt, &proof,
    )
    .expect("the honest outlier discharge must VERIFY");
    assert_eq!((v.point.clone(), v.value), (in_claim.point.clone(), in_claim.value));
    assert_eq!(
        in_claim.value,
        eval_base_at_ext(&h, &in_claim.point),
        "the emitted claim is the TRUE wide MLE, outlier and all"
    );
}

// ---------------------------------------------------------------------------
// THE HYBRID BOUNDARY — §5.1 item 2, and the mismatch arms.
// ---------------------------------------------------------------------------

/// §5.1 item 2 + item 3. The boundary is where a hybrid rots, so both sides of
/// it are asserted from ONE body:
///
/// * at `min_vars` the site takes the COMMITTED arm;
/// * at `min_vars − 1` it takes the REVEAL arm, and the proof it emits is
///   **identical to the one the knob-off build emits** — same reveal record,
///   same claim, same everything. That is the §9.3 fingerprint claim, localised
///   to the one function that could break it.
///
/// The `>=`/`>` mutant dies on the pair: a `>` gate makes the first assert fail,
/// and a gate that ignored `n_vars` makes the second.
#[test]
fn the_gate_switches_at_exactly_min_vars_and_the_reveal_side_does_not_move() {
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let point = rand_point(NR + NC, &mut rng);
    let out_claim = out_field_claim(&out, point);

    let run = |min_vars: Option<usize>| {
        let _o = min_vars.map(CommittedCastOverride::on);
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);
        let mut pt = Transcript::new(b"ccast-boundary");
        let (claim, proof) =
            cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt);
        (claim, proof, pt.challenge_field_element::<B>())
    };

    let (_c_on, p_on, _) = run(Some(NR + NC));
    assert!(p_on.committed.is_some(), "at min_vars the site must take the committed arm");

    let (c_at, p_at, fs_at) = run(Some(NR + NC + 1));
    assert!(p_at.committed.is_none(), "one var BELOW the gate must keep the reveal");

    let (c_off, p_off, fs_off) = run(None);
    assert!(p_off.committed.is_none(), "knob off is the reveal everywhere");

    // §9.3, at the granularity that matters: the reveal arm is byte-identical
    // across the knob. Comparing the transcript STATE (not just the claim)
    // catches an absorb that moved without changing the answer.
    assert_eq!(fs_at, fs_off, "the reveal arm's Fiat-Shamir image must not move with the knob");
    assert_eq!((c_at.point, c_at.value), (c_off.point, c_off.value));
    assert_eq!(p_at.reveal_bytes, p_off.reveal_bytes);
    assert_eq!(p_at.cast.revealed, p_off.cast.revealed);
}

/// **THE MISMATCH ARMS.** Nothing in the wire carries the discharge choice
/// (§2.3), so the verifier derives it — and a proof whose SHAPE disagrees with
/// what it derived is refused in both directions. Without these two arms a
/// committed proof could be re-verified as a reveal, which is the
/// "wrong output still VERIFIES" shape the red-team rule targets.
///
/// # MUTATION (issue #14): the arm is live, in ONE of its two directions
///
/// Replacing `_ => return None` in `verify_cast_reduce_scaled`'s dispatch with
/// a fall-through to `cast::verify_chained_ext` — i.e. deleting the mismatch
/// arm — kills this test at **arm B only**. Arm A survives it: a COMMITTED
/// payload re-read as a reveal is refused anyway, because `verify_chained_ext`
/// requires `revealed.len() == 1 << n_vars` and the committed arm's reveal is
/// EMPTY. So the guard's load-bearing direction is "a reveal where the
/// statement demands a commitment"; the other is defence in depth over the
/// reveal verifier's own totality check. Both arms stay — this records which
/// one is doing the work.
#[test]
fn a_proof_whose_shape_disagrees_with_the_derived_discharge_is_refused() {
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));

    // A: an honest COMMITTED proof, read by a verifier whose gate says REVEAL.
    let committed = {
        let _o = CommittedCastOverride::on(NR + NC);
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);
        let mut pt = Transcript::new(b"ccast-mismatch");
        cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt).1
    };
    let mut vt = Transcript::new(b"ccast-mismatch");
    assert!(
        verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &committed).is_none(),
        "a committed discharge must NEVER be re-verified as a reveal"
    );

    // B: an honest REVEAL proof, read by a verifier whose gate says COMMITTED.
    let revealed = {
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);
        let mut pt = Transcript::new(b"ccast-mismatch");
        cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt).1
    };
    let _o = CommittedCastOverride::on(NR + NC);
    let mut vt2 = Transcript::new(b"ccast-mismatch");
    assert!(
        verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt2, &revealed).is_none(),
        "a reveal must not be accepted where the statement's shape demands a commitment"
    );
}

/// The `Bf16` filter (§1.1) is a property of the TYPE, and it must survive the
/// gate being wide open: a `Bf16` site at any size keeps the reveal, because
/// Design L's alphabet is the 256-row fp8 grid and nothing at the call site
/// would notice if it did not.
#[test]
fn a_bf16_site_keeps_the_reveal_at_every_size() {
    use crate::bf16::Bf16;
    let _o = CommittedCastOverride::on(0);
    assert!(
        !zkml_reduction::resident::reduce::committed_cast_discharge::<Bf16>(
            CastSite::CommittedEligible,
            30,
            TARGET_FRAC
        ),
        "Bf16 has no 2^16-row alphabet in Design L (§5 step 4)"
    );
    assert!(zkml_reduction::resident::reduce::committed_cast_discharge::<Fp8>(
        CastSite::CommittedEligible,
        30,
        TARGET_FRAC
    ));
    // …and the SITE clause is the one this fix added: same type, same size, same
    // frac, reveal arm.
    assert!(!zkml_reduction::resident::reduce::committed_cast_discharge::<Fp8>(
        CastSite::RevealOnly,
        30,
        TARGET_FRAC
    ));

    let frac = 12u32;
    let wide: Vec<B> = (0..N)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, (i * 37 + 5) as u64, frac))
        .collect();
    let out: Vec<Bf16> = crate::cast::cast_values::<B, Bf16>(&wide, frac);
    use crate::dyadic::Dyadic;
    let of: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    let mut rng = test_rng();
    let pt_ = rand_point(NR + NC, &mut rng);
    let out_claim = EvalClaim { value: eval_base_at_ext(&of, &pt_), point: pt_ };
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"ccast-bf16");
    let (_c, proof) = cast_reduce::<Bf16>(&mut p, &dev, &out, NR, NC, frac, &out_claim, &mut pt);
    assert!(proof.committed.is_none(), "a Bf16 site must stay on the reveal");
    assert!(proof.reveal_bytes > 0);
    let mut vt = Transcript::new(b"ccast-bf16");
    assert!(verify_cast_reduce::<Bf16>(&out_claim, NR + NC, frac, &mut vt, &proof).is_some());
}

/// The BLOCKED entry is not phase 1 (§1.1's third filter: one `LeanParams`
/// cannot span per-block fracs), and it must REFUSE a committed payload rather
/// than quietly verify the empty reveal inside it. `MEMORY:
/// fix-one-grep-for-siblings` — the sibling that is not wired needs a gate
/// saying so, or the next person wires it by accident.
///
/// # MUTATION (issue #14): `refuse_committed` SURVIVES ITS DELETION
///
/// Deleting `if refuse_committed(proof) { return None; }` from
/// `resident::reduce::verify_cast_reduce_blocked` leaves this test — and the
/// rest of the module — green. The refusal is already made one call deeper:
/// this fixture hands in `revealed: Vec::new()`, and
/// `cast::verify_chained_blocked_ext` returns `CastError::LengthMismatch` on
/// `proof.revealed.len() != 1 << n_vars` (`zkml-reduction/src/cast.rs:874`)
/// before the boolean is ever consulted.
///
/// That is issue #11's shape verbatim — a guard whose mutant lives because
/// something structural refuses first — and it is worth knowing for the census:
/// the VARIANT mechanism that keeps `mlp.h`, the BIGGEST cast site in the
/// layer, on the reveal is enforced by the reveal verifier's TOTALITY check,
/// not by the named predicate. Keep the predicate (it is the one that carries
/// the reason), but do not cite it as the thing that binds.
#[test]
fn the_blocked_cast_entry_refuses_a_committed_payload() {
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let params = site_params(TARGET_FRAC);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));
    let wit = build_witness(&wide, &out, &params).expect("honest");
    let mut pt = Transcript::new(b"ccast-blocked");
    let (_c, lean) =
        prove_from_witness(&wit, NR + NC, &params, std::slice::from_ref(&out_claim), &mut pt)
            .expect("honest");
    let proof = zkml_reduction::resident::reduce::CastReduceProof::<Fp8> {
        cast: crate::cast::CastProof { revealed: Vec::new(), _marker: std::marker::PhantomData },
        reveal_bytes: 0,
        committed: Some(zkml_reduction::cast::CommittedCastProof::new(lean)),
    };
    let mut vt = Transcript::new(b"ccast-blocked");
    assert!(
        zkml_reduction::resident::reduce::verify_cast_reduce_blocked::<Fp8>(
            &out_claim, NR + NC, WIDE_FRAC, TARGET_FRAC, 8, &mut vt, &proof,
        )
        .is_none(),
        "cast_reduce_blocked has no committed arm; a payload here must be refused outright"
    );
}

/// **THE WIRE, ROUND-TRIPPED** — retargeted from
/// `a_committed_discharge_cannot_be_written_to_the_wire_yet`, whose subject (a
/// prover-side panic standing in for a missing codec) stopped existing when the
/// codec landed. The repo rule is that a gate whose attack becomes
/// unrepresentable is retargeted at the structural fact, never dropped
/// (`REQUANT_REVEAL_REDUCTION.md` §8.4 item 3).
///
/// The structural fact is now stronger than the panic was: a committed
/// discharge SURVIVES the wire and still verifies, and a flipped byte in it does
/// not. `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify` is
/// the whole-proof sweep; this is the one that reaches THIS payload, because no
/// fixture in that sweep runs with the knob on.
#[test]
fn a_committed_discharge_round_trips_the_wire_and_no_byte_of_it_is_free() {
    use zkml_reduction::proof_wire::ProofWire;
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));

    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"ccast-wire");
    let (in_claim, proof) =
        cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt);
    assert!(proof.committed.is_some());

    let mut bytes = Vec::new();
    proof.put(&mut bytes);
    let decode = |b: &[u8]| {
        let mut r = zkml_verifier::wire::Reader::new(b);
        zkml_reduction::resident::reduce::CastReduceProof::<Fp8>::get(&mut r)
    };

    // CONTROL: the decoded proof verifies, and to the SAME claim. A codec that
    // dropped the payload would give `committed: None`, and the dispatch's
    // mismatch arm would then refuse a proof that was honest when it was written
    // — which is exactly the failure the retired panic was standing in for.
    let back = decode(&bytes).expect("an honest committed discharge must decode");
    assert!(back.committed.is_some(), "the payload must survive the wire");
    let mut vt = Transcript::new(b"ccast-wire");
    let v = verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &back)
        .expect("the round-tripped committed discharge must verify");
    assert_eq!((v.point, v.value), (in_claim.point, in_claim.value));

    // And no byte of it is free. Sampled rather than exhaustive — the payload is
    // tens of KiB and this runs in the debug suite too — but sampled ACROSS the
    // whole buffer, because a codec bug is usually in one field.
    let n = bytes.len();
    assert!(n > 1024, "the committed payload should be substantial, got {n} B");
    let mut refused = 0usize;
    for k in 0..64 {
        let i = k * n / 64;
        let mut b = bytes.clone();
        b[i] ^= 1;
        let ok = match decode(&b) {
            Err(_) => false,
            Ok(pf) => {
                let mut vt = Transcript::new(b"ccast-wire");
                verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &pf).is_some()
            }
        };
        assert!(!ok, "flipping bit 0 of byte {i} left the committed discharge VERIFYING");
        refused += 1;
    }
    assert_eq!(refused, 64);
}

/// `E::zero()` keeps the unused-import lint honest about `Zero` while pinning
/// the one thing `site_params` must never do: silently produce an
/// unrepresentable parameter set at a frac the gate admitted.
#[test]
fn the_site_parameters_are_representable_at_every_frac_the_gate_admits() {
    assert!(E::zero().is_zero());
    for f in 0u32..64 {
        if zkml_reduction::cast::committed_cast_site::<Fp8>(30, f) {
            assert!(site_params(f).supported(), "the gate admitted frac {f}");
        }
    }
}

// ===========================================================================
// RED TEAM, ROUND 14 (share-v4) — ATTACKS ON THE COMMITTED DISCHARGE.
//
// Everything below this line was written to BREAK the increment, not to
// document it. Two kinds, kept apart:
//
//   `exposure_*`  a runnable forgery or a reachable panic. The assertion states
//                 what the code DOES today, so the suite stays green and the
//                 gate flips the day the hole is closed.
//   everything else  a DEFENCE that was attacked and held.
// ===========================================================================

/// **EXPOSURE 1, CLOSED — the wrapped product is REFUSED.** Kept as the gate on
/// [`zkml_reduction::committed_cast_lean::W_BITS`]: widen that constant back
/// towards `MANTISSA_BITS + 1` and this forgery verifies again.
///
/// The text below is the attack as the red team stated it; the fix was
/// `W_BITS = 64 − Q_MAX_BITS = 50` in place of `MANTISSA_BITS + 1 = 63`, the
/// largest width for which `|q·(w−a)| + |U−HB| < p` for every admissible `q`.
/// `W_BITS` is now 48 — strictly INSIDE that ceiling, chosen for the LogUp slot
/// count — so this exposure stays closed with 4x the margin it was closed with.
/// The forger's best remaining shot is taken here: the overflowing limb
/// recomposition is ABSORBED INTO THE TOP LIMB, so the recomposition tie holds
/// by construction and only the merged range lookup can reject.
///
/// The module doc's AC-7 is the whole soundness story for an element the prover
/// declines to put on the exception list:
///
/// > "An element the prover *fails* to list stays under the main constraint, and
/// >  a saturating `|w|` has no alphabet row within a half-ulp, so `U` leaves
/// >  its range and the argument refuses (AC-7)."
///
/// That is an INTEGER argument, and Z1 is checked over Goldilocks. `bound_w`
/// bounds `w` at `2^MANTISSA_BITS = 2^62` (`LeanParams::woff`), but Z1 is
/// `q·(w − a) + U − HB = 0` and `q` reaches `2^(K_MAX+9) = 2^14` on the
/// subnormal rows. So the product needs `|q|·(|w| + |a|) < p/2 ≈ 2^63`, i.e.
/// `|w| < 2^49` — thirteen bits tighter than the bound that is actually
/// imposed. Between `2^49` and `2^62` the constraint is satisfiable by a
/// WRAPPED product with a perfectly in-range `U`.
///
/// The witness below is that, solved exactly rather than searched:
///
/// ```text
///   q = 2^14  (the k = −9 subnormal row),  a = 0,  U = 1,  V = 2·HB − 1
///   w = (p + HB − 1) / 2^14 = 2^50 − 2^18 + 2^8
///   q·w = 2^64 − 2^32 + 2^22 = p + (HB − 1)   ⇒   q·(w−a) + U − HB ≡ 0 (mod p)
/// ```
///
/// Every other gate is satisfied BY CONSTRUCTION, not by luck: `(0, 2^14)` is a
/// row of `alphabet_pairs`, `U = 1` and `V = 2^23 − 1` are inside the range
/// table, `w + 2^62 < 2^63` fits the `bound_w` limbs, and the element is NOT on
/// the exception list so `w_int.abs() >= T` is never consulted.
///
/// **The reveal arm refuses the same cast.** `cast::rounding_ok` evaluates
/// `|q·(w − a)| <= HB` over `i128`, where the product is `2^64`-sized and
/// nothing wraps. So §11.4's "the two arms are interchangeable at the claim
/// boundary" is false in exactly this band, and the committed arm is the weaker
/// of the two.
///
/// Not reachable at the two phase-1 sites as they stand — `attn.n1_wide` and
/// `mlp.normed` carry post-RMSNorm activations, whose integers at frac 18 are
/// nowhere near `2^49`. It is a hole in the ARGUMENT, waiting for the first
/// site whose wide buffer is an accumulator. The fix is a tighter `bound_w`:
/// `w` limbs sized to `64 − (K_MAX − K_MIN)` rather than to `MANTISSA_BITS + 1`.
#[test]
fn exposure_1_a_wrapped_product_casts_2_pow_32_to_zero_and_verifies() {
    use zkml_reduction::committed_cast_lean::embed_i128;
    let _o = CommittedCastOverride::on(NR + NC);
    let params = site_params(TARGET_FRAC);
    let lay = layout(&params);
    let k = 7usize;

    // The wrap, solved. `p = 2^64 - 2^32 + 1`; `p ≡ 1 (mod 2^14)` is what makes
    // `U ≡ m (mod 2^14)` solvable at `m = 1`.
    let q_int: i128 = 1 << 14;
    let a_int: i128 = 0;
    let u_int: i128 = 1;
    let hb = params.hb();
    let p_int: i128 = 0xFFFF_FFFF_0000_0001;
    let w_int: i128 = (p_int + hb - u_int) / q_int;
    assert_eq!(w_int * q_int, p_int + hb - u_int, "the wrap must be EXACT, not approximate");
    assert!(w_int < (1i128 << 62), "…and inside the bound `bound_w` USED to impose");
    assert!(w_int.unsigned_abs() >= params.t() as u128, "…while the value SATURATES the format");

    // A benign base witness, then element `k` replaced by the wrap. `w + WOFF`
    // no longer fits the limbs, and the forger has exactly two ways to present
    // that — BOTH are driven, because each is stopped by a different gate:
    //
    //   ABSORB into the top limb  the recomposition tie holds by construction,
    //                             the limb leaves the RANGE table
    //   MASK the overflow away    every limb is in range, the RECOMPOSITION TIE
    //                             is what notices
    let base_wide = wide_at_target();
    let base_out = honest_out(&base_wide);
    let forge = |absorb: bool| {
        let mut wit = build_witness(&base_wide, &base_out, &params).expect("honest base");
        assert!(wit.exceptions.is_empty(), "the base corpus must not saturate");
        wit.cols[L_W][k] = embed_i128(w_int);
        wit.cols[L_A][k] = embed_i128(a_int);
        wit.cols[L_Q][k] = embed_i128(q_int);
        let v_int = 2 * hb - u_int;
        for (grp, val) in [
            (lay.u_limb.clone(), u_int),
            (lay.v_limb.clone(), v_int),
            (lay.w_limb.clone(), w_int + params.woff()),
        ] {
            if let Some((base, ws)) = grp {
                let mut rest = val as u128;
                for (j, &w) in ws.iter().enumerate() {
                    let last = j + 1 == ws.len();
                    let l = if last && absorb { rest } else { rest & ((1u128 << w) - 1) };
                    wit.cols[base + j][k] = B::from(l as u64);
                    rest >>= w;
                }
            }
        }
        if let Some(c) = lay.u_col {
            wit.cols[c][k] = embed_i128(u_int);
        }
        if let Some(c) = lay.v_col {
            wit.cols[c][k] = embed_i128(2 * hb - u_int);
        }
        wit
    };

    // The claimed OUTPUT at `k` is fp8 ZERO. The honest cast of `w` — a real
    // value of about 2^32 — is `±T`, the format's largest magnitude.
    let mut forged_out = base_out.clone();
    forged_out[k] = <Fp8 as crate::dyadic::Dyadic>::from_bits(0);
    assert_eq!(
        zkml_reduction::committed_cast_lean::pair_of(forged_out[k], &params),
        Some((a_int, q_int)),
        "the forged code must be the (a, q) the wrap was solved for"
    );
    let mut rng = test_rng();
    let claim = out_field_claim(&forged_out, rand_point(NR + NC, &mut rng));

    // The reveal arm's own test of the same (w, out) pair, for the contrast.
    let (sgn, mag) = (false, w_int as u64);
    assert!(
        !crate::cast::rounding_ok::<Fp8>(sgn, mag, TARGET_FRAC, forged_out[k]),
        "CONTRAST: the REVEAL arm refuses this cast — the check is over i128"
    );

    // ABSORB: the out-of-range limb makes the merged LogUp instance
    // UNSATISFIABLE, so the refusal lands at the prover — the strongest form
    // there is, since no prover can present the multiset.
    assert_eq!(
        prove_and_verify_witness(&forge(true), &claim),
        Outcome::ProverRefused,
        "top-limb absorb: the limb leaves the range table, so no LogUp instance exists"
    );
    // MASK: every limb is legal and the RECOMPOSITION TIE refuses, in the
    // production verifier.
    assert_eq!(
        prove_and_verify_witness(&forge(false), &claim),
        Outcome::VerifierRefused,
        "masked overflow: `Σ limb·2^shift != w + WOFF`, refused by `verify_lean_cast`"
    );
    // …and the invariant both arms are really about. If this reads Verified the
    // `w` bound has been widened past the point where `q·(w−a)` fits under `p`
    // — see `committed_cast_lean::W_BITS`.
    for absorb in [true, false] {
        assert_ne!(prove_and_verify_witness(&forge(absorb), &claim), Outcome::Verified);
    }
}

/// **EXPOSURE 2, CLOSED — a short opening list is a REFUSAL, not a panic.**
/// Kept as the totality gate on the three pairs; the text below is the attack as
/// the red team stated it.
///
/// `verify_lean_cast` checks `open_lk.len()`, `open_zc.len()` and `a_at.len()`
/// and then indexes `open_lk_proof[c]`, `open_zc_proof[c]` and `a_at_proof[i]`
/// with the SAME index. The codec writes each of the six with its own length
/// prefix, so the two halves of a pair are independent on the wire — and the
/// codec's own doc says validation is `verify_lean_cast`'s job.
///
/// `rowscale_certify::verify_rowscale_certificate` states the standard this
/// misses: *"Total: every malformed or hostile input is a `None`, never a
/// panic."* Severity is availability, not soundness: the auditor's binary
/// aborts on a hostile file instead of printing a refusal.
#[test]
fn exposure_2_a_short_opening_list_panics_the_committed_verifier() {
    use zkml_reduction::proof_wire::ProofWire;
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));

    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut pt = Transcript::new(b"ccast-short");
    let (_in_claim, proof) =
        cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt);

    // Three truncations, each of the PROOF half of a checked/unchecked pair.
    // `LeanCastProof` has no `Clone` (deliberately), so each arm re-proves.
    drop(proof);
    for which in 0..3 {
        let mut pt = Transcript::new(b"ccast-short");
        let (_c, mut pf) =
            cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut pt);
        {
            let lean = &mut pf.committed.as_mut().expect("committed").lean;
            match which {
                0 => lean.open_lk_proof.pop(),
                1 => lean.open_zc_proof.pop(),
                _ => lean.a_at_proof.pop(),
            };
        }
        // REACHABLE FROM A FILE: the truncated proof round-trips the codec, so
        // this is a byte sequence an auditor can be handed, not an in-process
        // construction.
        let mut bytes = Vec::new();
        pf.put(&mut bytes);
        let mut r = zkml_verifier::wire::Reader::new(&bytes);
        let back = zkml_reduction::resident::reduce::CastReduceProof::<Fp8>::get(&mut r)
            .expect("the truncated payload is a legal encoding");

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _o = CommittedCastOverride::on(NR + NC);
            let mut vt = Transcript::new(b"ccast-short");
            verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &back)
        }));
        match caught {
            Err(_) => panic!("list {which}: a short opening list PANICKED the verifier"),
            Ok(v) => assert!(v.is_none(), "list {which}: …and it must be refused, not accepted"),
        }
    }
}

/// **DEFENCE — the exception list is not a free escape from Z1.**
///
/// The task the list does is to take an element OUT of the main constraint, so
/// the two questions are (a) can a prover list an element that does not
/// saturate, and (b) having listed one, can it name any output it likes. Both
/// are refused, and both arms are executed here because the ρ harness saw
/// `CLAMPED = 0` on synthetic data — i.e. no fixture in the tree had ever built
/// a witness that USES the list.
#[test]
fn the_exception_list_is_constrained_at_both_ends() {
    use zkml_reduction::committed_cast_lean::embed_i128;
    let _o = CommittedCastOverride::on(NR + NC);
    let params = site_params(TARGET_FRAC);
    let k = 5usize;
    let t = params.t();

    // A corpus that ACTUALLY NEEDS the list: element `k` saturates.
    let mut wide = wide_at_target();
    wide[k] = crate::wide::fixed_point_to_field::<B>(false, (t as u64) * 3, TARGET_FRAC);
    let out = honest_out(&wide);
    let honest = build_witness(&wide, &out, &params).expect("a saturating element is honest");
    assert_eq!(honest.exceptions, vec![k], "the corpus must exercise the exception list");
    let mut rng = test_rng();
    let point = rand_point(NR + NC, &mut rng);
    let honest_claim = out_field_claim(&out, point.clone());
    assert_eq!(
        prove_and_verify_witness(&honest, &honest_claim),
        Outcome::Verified,
        "CONTROL: a witness that USES the exception list must verify"
    );

    // (a) LIST A NON-SATURATING ELEMENT. Index `j` is ordinary; listing it would
    // buy a free exemption from Z1 at `j`. Refused by `|w| >= T` (AC-8).
    let j = 1usize;
    let mut free_out = out.clone();
    free_out[j] = <Fp8 as crate::dyadic::Dyadic>::from_bits(0);
    let mut free_pass = build_witness(&wide, &out, &params).expect("honest");
    free_pass.exceptions = vec![j, k];
    free_pass.cols[L_A][j] = embed_i128(t);
    free_pass.cols[L_Q][j] = embed_i128(1);
    assert_ne!(
        prove_and_verify_witness(&free_pass, &out_field_claim(&free_out, point.clone())),
        Outcome::Verified,
        "listing a NON-saturating index must not verify: it is an exemption from Z1"
    );

    // (b) A LISTED ELEMENT MAY NOT NAME ITS OWN OUTPUT. `a` must be `±T` with the
    // sign of `w` and `q` must be 1 (AC-6); anything else is refused.
    for (label, mutate) in [("a is not ±T", 0usize), ("a has the wrong sign", 1), ("q is not 1", 2)]
    {
        let mut bad = build_witness(&wide, &out, &params).expect("honest");
        match mutate {
            0 => bad.cols[L_A][k] = embed_i128(t / 2),
            1 => bad.cols[L_A][k] = embed_i128(-t),
            _ => bad.cols[L_Q][k] = embed_i128(2),
        }
        assert_ne!(
            prove_and_verify_witness(&bad, &honest_claim),
            Outcome::Verified,
            "a listed element with {label} must not verify"
        );
    }
}

/// **DEFENCE — the reveal/committed presence byte, attacked at the BYTE level.**
///
/// `put_opt_pw` writes ONE tag byte and the dispatch's mismatch arms are typed,
/// not framed. So the question the type system cannot answer is what a decoder
/// does when that byte is flipped in the file: a committed payload re-framed as
/// a reveal, and a reveal re-framed as a committed one. Both directions, at the
/// exact offset, rather than by sampling.
#[test]
fn the_committed_presence_byte_cannot_be_flipped_in_the_file() {
    use zkml_reduction::proof_wire::ProofWire;
    let wide = wide_at_target();
    let out = honest_out(&wide);
    let mut rng = test_rng();
    let out_claim = out_field_claim(&out, rand_point(NR + NC, &mut rng));
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);

    // The tag's offset is exactly the length of the `cast` field's encoding,
    // computed rather than guessed.
    let mk = |p: &mut GpuPipeline, on: bool| {
        let _o = on.then(|| CommittedCastOverride::on(NR + NC));
        let mut t = Transcript::new(b"ccast-tagflip");
        let (_c, pf) = cast_reduce::<Fp8>(p, &dev, &out, NR, NC, TARGET_FRAC, &out_claim, &mut t);
        let mut head = Vec::new();
        pf.cast.put(&mut head);
        let mut all = Vec::new();
        pf.put(&mut all);
        (head.len(), all)
    };
    let (off_c, mut committed) = mk(&mut p, true);
    let (off_r, mut reveal) = mk(&mut p, false);
    assert_eq!(committed[off_c], 1, "the committed proof's tag");
    assert_eq!(reveal[off_r], 0, "the reveal proof's tag");

    let check = |b: &[u8], on: bool| {
        let _o = on.then(|| CommittedCastOverride::on(NR + NC));
        let mut r = zkml_verifier::wire::Reader::new(b);
        match zkml_reduction::resident::reduce::CastReduceProof::<Fp8>::get(&mut r) {
            Err(_) => false,
            Ok(pf) => {
                let mut vt = Transcript::new(b"ccast-tagflip");
                verify_cast_reduce::<Fp8>(&out_claim, NR + NC, TARGET_FRAC, &mut vt, &pf).is_some()
            }
        }
    };
    // CONTROL, both arms, so the refusals below are not vacuous.
    assert!(check(&committed, true), "the honest committed file verifies");
    assert!(check(&reveal, false), "the honest reveal file verifies");

    // A COMMITTED payload re-framed as a reveal: the decoder now sees
    // `committed: None` and the derived discharge still says `true`.
    committed[off_c] = 0;
    assert!(!check(&committed, true), "a committed payload read as a reveal must be refused");
    assert!(!check(&committed, false), "…and at version 0 too");

    // A REVEAL re-framed as committed: the decoder tries to parse a
    // `LeanCastProof` out of whatever follows.
    reveal[off_r] = 1;
    assert!(!check(&reveal, false), "a reveal re-framed as committed must be refused");
    assert!(!check(&reveal, true), "…and where the version demands a commitment");
}

// ---------------------------------------------------------------------------
// ISSUE #14 — THE SITE CENSUS, AND WHY IT DOES NOT GROW.
// ---------------------------------------------------------------------------

/// **THE CENSUS, EXECUTED.** `resident::reduce::CastSite`'s table lists ten cast
/// sites on the inference forward and four distinct mechanisms that refuse nine
/// of them. A table in a doc comment is the artefact this issue exists to
/// distrust, so each mechanism is asserted here against the PRODUCTION
/// constants at the reference shape's widths.
///
/// The override is installed at `COMMITTED_CAST_MIN_VARS` itself, so it moves
/// the protocol VERSION to 1 and leaves the size gate exactly where production
/// has it — otherwise the SIZE row would be measuring the override.
///
/// The fourth mechanism, VARIANT, is
/// [`the_blocked_cast_entry_refuses_a_committed_payload`] and is not repeated.
#[test]
fn the_cast_site_census_holds_at_the_reference_shape() {
    use crate::bf16::Bf16;
    use zkml_reduction::cast::COMMITTED_CAST_MIN_VARS;
    use zkml_reduction::resident::reduce::committed_cast_discharge;

    // The reference shape (L=16, seq 4096, d_model 2048, d_ff 8192, d_head 64):
    // `n_vars` per CALL at each site's width.
    const QKV: usize = 18; // seq 4096 x d_head 64 — attn.q_roped, k_roped, v_pre
    const DM: usize = 23; // seq 4096 x d_model 2048 — attn.n1_wide, mlp.normed, the bf16 four
    const DFF: usize = 25; // seq 4096 x d_ff 8192 — mlp.h

    assert_eq!(COMMITTED_CAST_MIN_VARS, 18, "issue #37 lowered this to admit the RoPE/V sites");
    let _o = CommittedCastOverride::on(COMMITTED_CAST_MIN_VARS);

    // CONTROL — the one site that is served. Without it every refusal below
    // could be the version knob rather than the mechanism it names.
    assert!(
        committed_cast_discharge::<Fp8>(CastSite::CommittedEligible, DM, TARGET_FRAC),
        "attn.n1_wide at 2^23 is the one site the discharge serves"
    );

    // SITE — the call-site constant, the clause that stops every fp8 cast
    // flipping at version 1 (red team round 14, exposure 3).
    assert!(!committed_cast_discharge::<Fp8>(CastSite::RevealOnly, DM, TARGET_FRAC));

    // TYPE — `mlp.xc`, `attn.x2`, `mlp.out`, `layer.x3`. Until 2026-09-15
    // Design L's alphabet was the 256-row fp8 grid and no width and no frac
    // rescued a bf16 site. `committed_cast_lean::Alphabet::Bf16` serves them
    // now, behind a SECOND knob (`ZKML_COMMITTED_BF16`) so version 1 alone is
    // exactly what every measurement in `DISCHARGE_FLOOR.md` §8.11 ran under.
    for nv in [QKV, DM, DFF, 30] {
        assert!(
            !committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, nv, TARGET_FRAC),
            "version 1 alone: a bf16 site keeps the reveal at n_vars={nv}"
        );
    }
    {
        let _b = zkml_reduction::cast::CommittedBf16Override::on(true);
        // The four sites are `S x d_model = 2^23` at the reference shape: served.
        assert!(
            committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, DM, TARGET_FRAC),
            "with ZKML_COMMITTED_BF16=1 the four bf16 sites at 2^23 are served"
        );
        // …at any frac the residual stream carries (the bf16 alphabet is stated
        // AT the site's frac, so there is no [10, 40] band)…
        for f in [5u32, 21, 40, 54] {
            assert!(committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, DM, f), "frac {f}");
        }
        // …and the SIZE and SITE gates still apply.
        assert!(!committed_cast_discharge::<Bf16>(CastSite::CommittedEligible, QKV - 1, TARGET_FRAC));
        assert!(!committed_cast_discharge::<Bf16>(CastSite::RevealOnly, DM, TARGET_FRAC));
    }

    // SIZE — `attn.q_roped` (x32), `attn.k_roped` (x8), `attn.v_pre` (x8). These
    // are fp8 and carry NO exponent-ledger blocker; they were refused only
    // because a per-head call is 2^18 against a crossover measured at 2^23. That
    // constant is prove-time economics, not soundness, and issue #37 revisited
    // it: the row is now SERVED, and it is served at a KNOWN prove-time loss.
    assert!(
        committed_cast_discharge::<Fp8>(CastSite::CommittedEligible, QKV, TARGET_FRAC),
        "issue #37: the RoPE/V sites are admitted at 2^18"
    );
    // The gate is still a gate — one bit narrower and it refuses.
    assert!(
        !committed_cast_discharge::<Fp8>(CastSite::CommittedEligible, QKV - 1, TARGET_FRAC),
        "2^17 is still below the threshold"
    );

    // …and the size gate is a floor, not a band: `mlp.h`'s 2^25 clears it, so
    // VARIANT — not SIZE — is what refuses the biggest site in the layer.
    assert!(
        committed_cast_discharge::<Fp8>(CastSite::CommittedEligible, DFF, TARGET_FRAC),
        "2^25 clears the size gate; mlp.h is refused by cast_reduce_blocked, not by width"
    );
}

/// The `mlp.normed` fixture: magnitudes at [`WIDE_FRAC`] chosen so that the
/// honest per-tensor operand scale IS [`TARGET_FRAC`] — i.e.
/// `scale::operand_frac::<Fp8>(max_mag) == 18`, which is what
/// `resident::mlp::sound::cast_normed_operand` would have picked for this buffer
/// and what `validate_exponent_rows`'s `mlp.normed_op` row recomputes.
///
/// Element 0 sets the maximum inside the binade that pins `operand_frac` to 18;
/// the rest are small enough that four binades of extra down-scale flushes them
/// to zero, which is how the over-declaration below is made visible rather than
/// merely asserted.
fn normed_fixture() -> Vec<B> {
    // 480·2^17 = 62 914 560  <  mags[0]  <=  480·2^18 = 125 829 120.
    let mut mags: Vec<u64> = (0..N as u64).map(|i| 300 + i * 97).collect();
    mags[0] = 123_829_561;
    mags.iter()
        .enumerate()
        .map(|(i, &m)| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, m, WIDE_FRAC))
        .collect()
}

/// **THE B3 BLOCKER, EXECUTED — the committed arm carries nothing the
/// `mlp.normed_op` ledger row can read, and the row is two-sided.**
///
/// `resident::model::sound::layer_exp_probe` builds the `normed_edge` probe as
/// `nc.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0)` and
/// `validate_exponent_rows` refuses unless `normed_op_frac` EQUALS
/// `scale::operand_frac::<Fp8>` of it. Three facts, in order:
///
/// 1. on the REVEAL arm that expression reproduces the buffer's widest integer
///    magnitude exactly, so the row is a real equality;
/// 2. on the COMMITTED arm `revealed` is empty and the same expression returns
///    0, so an HONEST run is refused — that is the blocker, and it is not a
///    comment;
/// 3. and the row cannot be relaxed to one side. The committed arm accepts the
///    honest scale AND a scale four binades coarser, with an empty exception
///    list in both cases, and the coarser one flushes 31 of 32 elements to
///    zero. Design L's exception list bounds `max_mag` from ABOVE for free
///    (`|w| >= T = 480·2^target_frac` is what a listed element is checked
///    against, and 480 is `operand_frac`'s own `sat`); what no committed column
///    witnesses is MAXIMALITY, and maximality is the side that stops a prover
///    deleting the MLP half by over-declaring its input scale.
#[test]
fn the_committed_arm_carries_nothing_the_normed_op_ledger_row_can_read() {
    use crate::dyadic::Dyadic;
    let _o = CommittedCastOverride::on(NR + NC);
    let wide = normed_fixture();

    // The honest per-tensor scale, by the same two calls `cast_normed_operand`
    // makes. This is the value the ledger row demands.
    let max_mag = crate::scale::max_magnitude_at(&wide, crate::scale::Frac(WIDE_FRAC));
    let honest_op_frac = crate::scale::operand_frac::<Fp8>(max_mag);
    assert_eq!(honest_op_frac, TARGET_FRAC, "the fixture's honest operand scale");

    // `layer_exp_probe`'s reader, verbatim.
    let probe_max = |pf: &zkml_reduction::resident::reduce::CastReduceProof<Fp8>| {
        pf.cast.revealed.iter().map(|(_, mg, _)| *mg).max().unwrap_or(0)
    };

    // Prove BOTH arms at a given target frac, from the same wide buffer, with
    // honestly re-quantized targets — the prover's own pre-multiply, mirrored.
    let mut rng = test_rng();
    let run = |frac: u32, rng: &mut dyn FnMut() -> Vec<E>| {
        let s = WIDE_FRAC as i32 - frac as i32;
        let m = crate::wide::pow2::<B>(s);
        let at_target: Vec<B> = wide.iter().map(|v| *v * m).collect();
        let out = crate::cast::cast_values::<B, Fp8>(&at_target, frac);
        let out_claim = out_field_claim(&out, rng());
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);

        let mut pt = Transcript::new(b"ccast-b3");
        let (_c, committed) = cast_reduce_scaled::<Fp8>(
            &mut p, &dev, &out, NR, NC, WIDE_FRAC, frac, &out_claim, &mut pt,
        );
        let mut vt = Transcript::new(b"ccast-b3");
        let ok = verify_cast_reduce_scaled::<Fp8>(
            &out_claim, NR + NC, WIDE_FRAC, frac, &mut vt, &committed,
        )
        .is_some();

        let revealed = {
            let _off = CommittedCastOverride::on(NR + NC + 1);
            let mut pt = Transcript::new(b"ccast-b3-reveal");
            cast_reduce_scaled::<Fp8>(
                &mut p, &dev, &out, NR, NC, WIDE_FRAC, frac, &out_claim, &mut pt,
            )
            .1
        };
        (out, committed, revealed, ok)
    };

    let mut pt_src = || rand_point(NR + NC, &mut rng);
    let (honest_out, honest_cc, honest_rev, honest_ok) = run(TARGET_FRAC, &mut pt_src);

    // (1) THE REVEAL ARM SERVES THE ROW.
    assert!(honest_rev.committed.is_none(), "the reveal arm must be the reveal");
    assert_eq!(probe_max(&honest_rev), max_mag, "the reveal reproduces the widest magnitude");
    assert_eq!(
        crate::scale::operand_frac::<Fp8>(probe_max(&honest_rev)),
        TARGET_FRAC,
        "so `mlp.normed_op` is a real EQUALITY on the reveal arm"
    );

    // (2) THE COMMITTED ARM DOES NOT — and an honest run is what it refuses.
    assert!(honest_ok, "CONTROL: the honest committed discharge must verify");
    let cc = honest_cc.committed.as_ref().expect("the committed arm");
    assert!(honest_cc.cast.revealed.is_empty());
    assert_eq!(probe_max(&honest_cc), 0, "the probe's reader has no input on this arm");
    assert_ne!(
        crate::scale::operand_frac::<Fp8>(probe_max(&honest_cc)),
        TARGET_FRAC,
        "…so validate_exponent_rows refuses an HONEST committed B3. THIS is the blocker"
    );
    assert!(cc.lean.exceptions.is_empty(), "the honest scale saturates nothing");

    // (3) AND ONE SIDE IS NOT ENOUGH. Four binades coarser: `w` is unchanged
    // (Design L commits the same integers whatever the target frac), the
    // exception list stays empty because raising the frac only raises `T`, and
    // the argument accepts — while the operand it attests is almost entirely
    // zero.
    let over = WIDE_FRAC; // sigma = 0 where the honest sigma is 4
    assert!(over > TARGET_FRAC);
    let (over_out, over_cc, _over_rev, over_ok) = run(over, &mut pt_src);
    assert!(over_ok, "an over-declared per-tensor scale VERIFIES on the committed arm");
    assert!(
        over_cc.committed.as_ref().expect("committed").lean.exceptions.is_empty(),
        "so the exception list does not tell the two scales apart either"
    );
    let zeros = |v: &[Fp8]| v.iter().filter(|q| q.to_field::<B>().is_zero()).count();
    assert_eq!(zeros(&honest_out), 0, "the honest scale flushes nothing");
    assert_eq!(
        zeros(&over_out),
        N - 1,
        "…and the over-declared one flushes all but the maximum: the MLP half, deleted"
    );
}

// ---------------------------------------------------------------------------
// ISSUE #37 — WHAT THE THRESHOLD WAS PROTECTING.
// ---------------------------------------------------------------------------

/// **THE PRICE OF THE PRIVACY GAIN, both arms, back to back, one binary.**
///
/// `COMMITTED_CAST_MIN_VARS` went 23 -> 18 so that `attn.q_roped`,
/// `attn.k_roped` and `attn.v_pre` can take the committed discharge, and
/// `activation_leak::committing_the_rope_cast_sites_stops_wq_and_wk` measures
/// what that buys (180/192 extracted -> 132/192). This measures what it COSTS,
/// at the reference shape's own per-call width `2^18 = seq 4096 x d_head 64`.
///
/// # Why the shape of the curve is the real question
///
/// Issue #13 found the committed WIDE-EXP proof is 2 731x the reveal's, because
/// its multiplicity vector is table-sized and FLAT in `S`: the cost does not
/// amortise, so a small site pays the whole table. A privacy win that multiplies
/// the proof by a thousand is not shippable, so this sweeps THREE widths rather
/// than measuring one — a flat term shows up as a ratio that falls as the site
/// grows, a linear one as a ratio that does not move.
///
/// Prints, never asserts a wall-clock number: a timing threshold in a suite that
/// shares a laptop three ways is a flake. The ASSERTIONS are on the byte counts
/// and on the shape, which are deterministic.
#[test]
fn issue_37_the_cost_of_admitting_the_rope_cast_sites() {
    use std::time::Instant;
    use zkml_reduction::proof_wire::ProofWire;
    let mut rng = test_rng();
    println!(
        "[C] n_vars | reveal B | committed B | size x | reveal ms | committed ms | prove x"
    );
    let mut ratios: Vec<(usize, f64, f64, usize, usize)> = Vec::new();
    for nv in [12usize, 15, 18] {
        let (nr, nc) = (2usize, nv - 2);
        let n = 1usize << nv;
        let wide: Vec<B> = (0..n)
            .map(|i| {
                let mag = (1u64 << 10) + (i as u64 % 8191) * 8191;
                crate::wide::fixed_point_to_field::<B>(i % 3 == 0, mag, TARGET_FRAC)
            })
            .collect();
        let out = crate::cast::cast_values::<B, Fp8>(&wide, TARGET_FRAC);
        let out_claim = out_field_claim(&out, rand_point(nv, &mut rng));
        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&wide);

        // THE REVEAL ARM — the override OFF, i.e. exactly what ships.
        let (rev_b, rev_ms) = {
            let mut t = Transcript::new(b"ccast-cost");
            let t0 = Instant::now();
            let (_, pf) =
                cast_reduce_scaled::<Fp8>(&mut p, &dev, &out, nr, nc, TARGET_FRAC, TARGET_FRAC, &out_claim, &mut t);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert!(pf.committed.is_none(), "the control arm must be the reveal");
            let mut b = Vec::new();
            pf.put(&mut b);
            (b.len(), ms)
        };

        // THE COMMITTED ARM, same buffer, same claim, same process.
        let (com_b, com_ms) = {
            let _o = CommittedCastOverride::on(nv);
            let mut t = Transcript::new(b"ccast-cost");
            let t0 = Instant::now();
            let (_, pf) =
                cast_reduce_scaled::<Fp8>(&mut p, &dev, &out, nr, nc, TARGET_FRAC, TARGET_FRAC, &out_claim, &mut t);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert!(pf.committed.is_some(), "the treatment arm must be committed");
            assert!(pf.cast.revealed.is_empty(), "…and it must reveal nothing — that is the point");
            let mut b = Vec::new();
            pf.put(&mut b);
            (b.len(), ms)
        };

        let sx = com_b as f64 / rev_b as f64;
        println!(
            "[C] {nv:>6} | {rev_b:>8} | {com_b:>11} | {sx:>6.2} | {rev_ms:>9.1} | {com_ms:>12.1} | {:>7.1}",
            com_ms / rev_ms.max(1e-9)
        );
        ratios.push((nv, sx, com_b as f64 / n as f64, com_b, rev_b));
    }

    // THE SHAPE, and the answer is: **the flat term is REAL, and it amortises.**
    //
    // MEASURED at 40 queries, k = 2 (release, RAYON_NUM_THREADS=4, `TARGET_FRAC = 18`):
    //
    //   n_vars | reveal B  | committed B | size x | prove x
    //       12 |    28 935 |   1 035 867 |  35.80 |    82.1
    //       15 |   232 443 |   1 674 249 |   7.20 |   186.8
    //       18 | 1 859 495 |   3 304 973 |   1.78 |   144.6
    //
    // Committed bytes/element falls 252.90 -> 12.61 across the sweep, so this
    // arm carries the same KIND of fixed cost issue #13 found in the committed
    // wide-exp arm — Design L's range table and per-column commitments do not
    // shrink with the site. The difference is that it AMORTISES: by `2^18`, the
    // production width, the size ratio was 1.78x (5.86x at 241 queries, field_k3),
    // not 2 731x. So #13's objection
    // does not transfer, and it does not transfer for a reason that must be
    // re-checked at any NARROWER site.
    //
    // Two things this measurement settles, both of them against the optimistic
    // reading:
    //
    //  1. **This is not "reveal elimination", it is reveal REPLACEMENT.** The
    //     committed proof is BIGGER than the reveal it removes (3.30 MB vs
    //     1.86 MB). What it buys is that the bytes are not the activation.
    //  2. **Prove time is the blocker, and it is ~145x** for the site. That is
    //     the crossover the threshold was protecting, and lowering the constant
    //     does not make it go away — it makes it the caller's to pay.
    let (lo, hi) = (ratios[0].2, ratios[ratios.len() - 1].2);
    let (_, big, _, com18, rev18) = ratios[ratios.len() - 1];
    println!("[C] committed bytes/element: {lo:.2} at 2^12 -> {hi:.2} at 2^18");
    assert!(
        hi < lo / 4.0,
        "committed bytes/element {lo:.2} -> {hi:.2}: the flat term is supposed to \
         be real and to amortise; if it stopped doing either, the trade changed"
    );
    // Fit at 2^18, field_k3, from 40- and 241-query sizes: fixed + q x per_q.
    const CCAST_FIXED_B: f64 = 3_246_042.0;
    const CCAST_PER_QUERY_B: f64 = 31_778.0;
    // 1 percent over the fit; a cost of the 2 731x class is far outside it.
    const CCAST_SLACK: f64 = 1.01;
    let q = zkml_reduction::committed_cast_lean::QUERIES as f64;
    let bound = (CCAST_FIXED_B + CCAST_PER_QUERY_B * q) * CCAST_SLACK;
    let within = |com: f64| com <= bound;
    println!("[C] 2^18: committed {com18} B, bound {bound:.0} B at {q} queries, {big:.2}x the reveal");
    assert!(
        within(com18 as f64),
        "the committed cast proof is {com18} B at the production width 2^18, over the cost bound \
         {bound:.0} B (fixed + per-query term at {q} queries): a new flat or per-element term; \
         issue #13's committed wide-exp arm was 2 731x, and a privacy win that multiplies the \
         proof by a thousand is not shippable"
    );
    // CONTROL: a committed proof of the 2 731x class must fail the bound.
    assert!(!within(2731.0 * rev18 as f64), "control: a 2 731x committed proof passed the cost bound");
    assert_eq!(ratios[ratios.len() - 1].0, 18, "…and 2^18 is the width that matters");
}

/// **ISSUE #123, THE FRAC HATCH: under a private profile a committed-eligible
/// site whose target frac Design L cannot represent is REFUSED, not revealed.**
/// With cast VERSION 2 the size gate is gone, so `cast::committed_cast_site`'s
/// frac window is the last road to the reveal arm, which ships every element of
/// an activation tensor (`mlp.gate` at an unscaled fixture: fp8's own frac 9,
/// one below [`zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN`]). The version
/// comes from the PROFILE's bundle, not from an override, so this gates what a
/// `private-weights` process does. Red under revert: without the refusal the
/// call returns a proof whose `cast.revealed` is all `N` elements.
#[test]
#[should_panic(expected = "outside Design L's window")]
fn a_private_profile_refuses_a_cast_outside_design_ls_frac_window_rather_than_revealing_it() {
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::profile::Profile;
    let _p = ProfileOverride::on(Profile::PrivateWeights);
    let frac = zkml_reduction::cast::COMMITTED_CAST_FRAC_MIN - 1;
    let wide: Vec<B> = (0..N)
        .map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, 1 + i as u64, frac))
        .collect();
    let out = crate::cast::cast_values::<B, Fp8>(&wide, frac);
    let point = rand_point(NR + NC, &mut test_rng());
    let out_claim = out_field_claim(&out, point);
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&wide);
    let mut t = Transcript::new(b"ccast-frac-hatch");
    let (_, proof) = cast_reduce::<Fp8>(&mut p, &dev, &out, NR, NC, frac, &out_claim, &mut t);
    panic!("NOT REFUSED: {} of {N} elements revealed", proof.cast.revealed.len());
}
