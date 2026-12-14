//! TRANCHE-2 PORTED TAMPER GATES.
//!
//! `src/stark_model_ext.rs` is a production-dead SYNTHETIC spine (its own doc
//! concedes the residual "is not yet numerically faithful to x3 = bf16(x2+M)";
//! `stark/forward.rs:15` calls its `build_layer` "synthetic … invents K/V, skips
//! RoPE, rank-based fake exp"). It nonetheless carries 28 `#[test]`s, several of
//! which are the ONLY rejection gate anywhere for a MODEL-COMPOSITION binding —
//! bindings that live equally in `stark::model::faithful_ext`, the spine the
//! HF-argmax gate runs on.
//!
//! Every test here is a port of one of those gates onto the LIVE faithful spine.
//! Nothing in `src/` is modified. See `TRANCHE2_TAMPER_DIFF.md` for the
//! test-by-test provenance and the mutation log.

use ark_ff::{One, UniformRand};
use ark_std::test_rng;

use zkml_proto::bf16::Bf16;
use zkml_proto::cast::{self, CastError, CastProof};
use zkml_proto::goldilocks::{ext_from_coords, Ext, Goldilocks};
use zkml_proto::hash_pcs::{MultilinearPcsProve, LigeroPcs, MultilinearPcs, MultilinearPcsExt};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::model::faithful_ext as fm;
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;

type B = Goldilocks;
type E = Ext;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// Single-head, single-layer — the `faithful_model_single_head_verifies_and_rejects`
/// fixture.
fn dims_sh() -> fm::FaithfulDims {
    fm::FaithfulDims {
        n_s_vars: 1,
        n_model_vars: 2,
        n_dim_vars: 2,
        n_ff_vars: 3,
        n_q_heads: 1,
        n_kv_heads: 1,
        n_vocab_vars: 3,
    }
}

/// GQA 4q/2kv — the `faithful_model_gqa_multilayer_verifies_and_rejects` fixture.
fn dims_gqa() -> fm::FaithfulDims {
    fm::FaithfulDims {
        n_s_vars: 1,
        n_model_vars: 2,
        n_dim_vars: 2,
        n_ff_vars: 3,
        n_q_heads: 4,
        n_kv_heads: 2,
        n_vocab_vars: 3,
    }
}

struct H {
    pcs: LigeroPcs,
    m: fm::FaithfulModel,
    logits_claim: EvalClaim<E>,
    proof: fm::FaithfulModelProofExt,
}

fn logits_claim_of(m: &fm::FaithfulModel, rng: &mut impl ark_std::rand::Rng) -> EvalClaim<E> {
    let nv = m.dims.n_s_vars + m.dims.n_vocab_vars;
    let evals: Vec<B> = m.logits_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> = (0..nv).map(|_| ext_from_coords(core::array::from_fn(|_| B::rand(rng)))).collect();
    EvalClaim { value: eval_base_at_ext(&evals, &point), point }
}

/// The deterministic fixture (`test_rng`) BEFORE any prove — fresh commitments,
/// opened zero times. A lying prover that wants to re-prove on a model must
/// start here and not from [`honest`], whose commitments have already served
/// one prove: the fused attention operand is opened 4 times per prove, and a
/// second prove on the same commitments is the 7th opening `K_MAX_OPENINGS`
/// refuses (box round 2, 2026-09-22 — the meter was armed on open commitments
/// after this file was written).
fn fresh(dims: fm::FaithfulDims, n_layers: usize) -> (LigeroPcs, fm::FaithfulModel, EvalClaim<E>) {
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let m = fm::build_synthetic(&pcs, dims, n_layers, &mut rng);
    let logits_claim = logits_claim_of(&m, &mut rng);
    (pcs, m, logits_claim)
}

/// Deterministic honest run (`test_rng`), so each tamper rebuilds identically.
fn honest(dims: fm::FaithfulDims, n_layers: usize) -> H {
    let (pcs, m, logits_claim) = fresh(dims, n_layers);
    let mut pt = Transcript::new(b"faithful-model");
    let (_x0, proof) = fm::prove_faithful_model_ext(&pcs, &m, &logits_claim, &mut pt);
    H { pcs, m, logits_claim, proof }
}

fn verify_fresh(h: &H, lc: &EvalClaim<E>, p: &fm::FaithfulModelProofExt) -> Option<EvalClaim<E>> {
    let mut vt = Transcript::new(b"faithful-model");
    fm::verify_faithful_model_ext(&h.pcs, &h.m, lc, &mut vt, p)
}

/// Ask the CAST LAYER'S OWN checks about a reveal, in isolation, on a fresh
/// transcript and a self-consistent out-claim (the revealed targets' own MLE).
/// `Ok(())` = the cast layer has no complaint; `Err(RoundingViolation{index})`
/// names the entry it refuses. Port of `stark_model_ext::tests::cast_reveal_verdict`.
fn cast_reveal_verdict(c: &CastProof<B, Bf16>, n_vars: usize, frac_bits: u32) -> Result<(), CastError> {
    let out_field: Vec<B> = c.revealed.iter().map(|(_, _, t)| t.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_vars).map(|j| ext_from_coords(core::array::from_fn(|c| [B::from(7 * j as u64 + 3), B::from(5 * j as u64 + 11), B::from(91u64)][c]))).collect();
    let claim = EvalClaim { value: eval_base_at_ext(&out_field, &point), point };
    let mut t = Transcript::new(b"cast-reveal-verdict");
    cast::verify_chained_ext::<Bf16>(&claim, n_vars, frac_bits, &mut t, c).map(|_| ())
}

/// Perturb one entry of a wide fixed-point vector by ±1 ulp of the `2^-frac`
/// grid such that the bf16 rounding is UNCHANGED. Port of
/// `stark_model_ext::tests::forge_residual_wide`.
fn forge_wide(wide_v: &[B], out: &[Bf16], frac_bits: u32) -> (Vec<B>, usize) {
    let ulp = wide::pow2::<B>(-(frac_bits as i32));
    for i in 0..wide_v.len() {
        for delta in [ulp, -ulp] {
            let mut forged = wide_v.to_vec();
            forged[i] += delta;
            if forged[i] == wide_v[i] {
                continue;
            }
            if cast::cast_values::<B, Bf16>(&forged, frac_bits) == out {
                return (forged, i);
            }
        }
    }
    panic!("no rounding-preserving perturbation exists");
}

fn attn_of(p: &fm::LayerProofExt) -> &zkml_proto::stark::attn::faithful_ext::AttnFaithfulProofExt {
    match &p.attn {
        fm::AttnProofExt::Serial(a) => a,
        fm::AttnProofExt::Batched(_) => panic!("this port runs the serial attention oracle"),
    }
}
fn attn_of_mut(p: &mut fm::LayerProofExt) -> &mut zkml_proto::stark::attn::faithful_ext::AttnFaithfulProofExt {
    match &mut p.attn {
        fm::AttnProofExt::Serial(a) => a,
        fm::AttnProofExt::Batched(_) => panic!("this port runs the serial attention oracle"),
    }
}

// ---------------------------------------------------------------------------
// CONTROL
// ---------------------------------------------------------------------------

/// Every gate below asserts a REJECTION; this pins that the same harness accepts
/// the honest proof, so a rejection is never the harness itself being broken.
#[test]
fn ported_control_honest_faithful_model_verifies() {
    for (d, n) in [(dims_sh(), 1usize), (dims_gqa(), 2usize)] {
        let h = honest(d, n);
        let out = verify_fresh(&h, &h.logits_claim, &h.proof).expect("honest faithful model verifies");
        assert_eq!(out.value, eval_base_at_ext(&h.m.x0_evals, &out.point), "reduces to the true x0 MLE");
    }
}

// ---------------------------------------------------------------------------
// (1) LAYER-CHAIN COMPOSITION — model_rejects_reordered_layers / _truncated_proof
// ---------------------------------------------------------------------------

/// Port of `model_rejects_reordered_layers`. Swapping two layers' proofs breaks
/// the commit-nothing residual chain: layer L's returned x-claim IS layer L-1's
/// x3 claim, so an interior permutation must not pass.
#[test]
fn ported_faithful_rejects_reordered_layers() {
    let mut h = honest(dims_gqa(), 2);
    h.proof.layers.swap(0, 1);
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "reordered layer proofs must reject");
}

/// Port of `model_rejects_truncated_proof`. Dropping a layer proof must reject
/// (`verify_faithful_model_ext`'s explicit `proof.layers.len() != m.layers.len()`
/// length check — the ONLY thing standing between a 2-layer statement and a
/// 1-layer proof).
#[test]
fn ported_faithful_rejects_truncated_proof() {
    let mut h = honest(dims_gqa(), 2);
    h.proof.layers.pop();
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "truncated proof must reject");
}

// ---------------------------------------------------------------------------
// (2) THE RESIDUAL SPLIT — model_rejects_corrupted_m_at
// ---------------------------------------------------------------------------

/// Port of `model_rejects_corrupted_m_at`. `m_at` is the revealed value that
/// SPLITS the residual `x3(ρ) = x2(ρ) + M(ρ)` into the x2 anchor and the MLP
/// claim. Corrupting it moves both halves in opposite directions; the x2_batch
/// (which ties the anchor to the RMSNorm leg) is what refuses.
#[test]
fn ported_faithful_rejects_corrupted_m_at() {
    for (d, n) in [(dims_sh(), 1usize), (dims_gqa(), 2usize)] {
        for k in 0..n {
            let mut h = honest(d, n);
            h.proof.layers[k].mlp.m_at += E::one();
            let lc = h.logits_claim.clone();
            assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "layer {k}: corrupted m_at must reject");
        }
    }
}

// ---------------------------------------------------------------------------
// (3) RESIDUAL CASTS — model_rejects_corrupted_{mlp,attn}_residual_cast
// ---------------------------------------------------------------------------

/// Port of `model_rejects_corrupted_mlp_residual_cast`, WITH the same pinning:
/// the rejection must come from the cast's own `rounding_ok`, not from an
/// incidental Fiat-Shamir desync.
#[test]
fn ported_faithful_rejects_corrupted_mlp_residual_cast() {
    let (d, n) = (dims_gqa(), 2usize);
    let nv = d.n_s_vars + d.n_model_vars;
    for k in 0..n {
        let mut h = honest(d, n);
        // proofs are pushed output→input; layer index k of `m.layers` is proof n-1-k.
        let pk = n - 1 - k;
        let frac = h.m.layers[k].mlp_wit.x3_frac;
        let bad = Bf16::quantize(h.proof.layers[pk].mlp.x3_cast.revealed[0].2.dequantize() + 1.0);
        h.proof.layers[pk].mlp.x3_cast.revealed[0].2 = bad;
        assert_eq!(
            cast_reveal_verdict(&h.proof.layers[pk].mlp.x3_cast, nv, frac),
            Err(CastError::RoundingViolation { index: 0 }),
            "layer {k}: a bumped x3 bf16 target must violate the cast's rounding check"
        );
        let lc = h.logits_claim.clone();
        assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "layer {k}: corrupted x3 residual cast must reject");
    }
}

/// Port of `model_rejects_corrupted_attn_residual_cast` (the x2 = bf16(x+attn) twin).
#[test]
fn ported_faithful_rejects_corrupted_attn_residual_cast() {
    let (d, n) = (dims_gqa(), 2usize);
    let nv = d.n_s_vars + d.n_model_vars;
    for k in 0..n {
        let mut h = honest(d, n);
        let pk = n - 1 - k;
        let frac = h.m.layers[k].attn_wit.x2_frac;
        let cur = attn_of(&h.proof.layers[pk]).x2_cast.revealed[0].2.dequantize();
        attn_of_mut(&mut h.proof.layers[pk]).x2_cast.revealed[0].2 = Bf16::quantize(cur + 1.0);
        assert_eq!(
            cast_reveal_verdict(&attn_of(&h.proof.layers[pk]).x2_cast, nv, frac),
            Err(CastError::RoundingViolation { index: 0 }),
            "layer {k}: a bumped x2 bf16 target must violate the cast's rounding check"
        );
        let lc = h.logits_claim.clone();
        assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "layer {k}: corrupted x2 residual cast must reject");
    }
}

// ---------------------------------------------------------------------------
// (4) FIAT-SHAMIR ORDERING — the honest-labelled desync gates
// ---------------------------------------------------------------------------

/// Port of `model_rejects_edited_residual_wide_magnitude_by_desync`. This is NOT
/// a binding gate and the port keeps it honestly labelled: one LSB of the
/// `2^-frac` grid is inside `rounding_ok`'s half-ulp and leaves the bf16 target
/// alone, so the cast layer has no complaint (first assertion). It rejects
/// because the magnitude is absorbed BEFORE ρ is squeezed. Kept as a regression
/// on that absorb-before-squeeze ordering.
#[test]
fn ported_faithful_rejects_edited_residual_wide_magnitude_by_desync() {
    let (d, n) = (dims_gqa(), 2usize);
    let nv = d.n_s_vars + d.n_model_vars;
    let mut h = honest(d, n);
    let frac = h.m.layers[n - 1].mlp_wit.x3_frac;
    h.proof.layers[0].mlp.x3_cast.revealed[0].1 ^= 1;
    assert_eq!(
        cast_reveal_verdict(&h.proof.layers[0].mlp.x3_cast, nv, frac),
        Ok(()),
        "an LSB-flipped wide magnitude is STILL a legal rounding — this tamper only desyncs Fiat-Shamir"
    );
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "an edited residual reveal must reject");
}

/// Port of `full_model_rejects_edited_logits_cast_by_desync`. Same class, at the
/// LM-head cast.
#[test]
fn ported_faithful_rejects_edited_logits_cast_by_desync() {
    let (d, n) = (dims_sh(), 1usize);
    let nv = d.n_s_vars + d.n_vocab_vars;
    let mut h = honest(d, n);
    let frac = h.m.logits_frac;
    let (s, mg, t) = h.proof.logits_cast.revealed[0];
    h.proof.logits_cast.revealed[0] = (s, mg.wrapping_add(1), t);
    assert_eq!(
        cast_reveal_verdict(&h.proof.logits_cast, nv, frac),
        Ok(()),
        "a one-unit logits wide magnitude edit is still a legal rounding — only Fiat-Shamir desync"
    );
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "an edited logits cast reveal must reject");
}

// ---------------------------------------------------------------------------
// (5) THE LYING-PROVER FORGERIES (release-only: a debug build trips the prover's
//     own debug_assert while BUILDING the forged proof, which is the check under
//     test).
// ---------------------------------------------------------------------------

/// Port of `model_rejects_forged_residual_wide_value` — the binding gate on the
/// residual WIDE value, not merely on its bf16 rounding.
///
/// Construction: forge `x3_wide' != x2 + M` that rounds to the SAME bf16 targets,
/// then RE-RUN THE WHOLE PROVER against it, so ρ is squeezed from the forged
/// reveal and there is no re-randomization channel left. The cast layer accepts
/// the forged reveal in isolation (step 3). What refuses is the layer's residual
/// split: `x2(ρ) = wide(ρ) − m_at` with `m_at` proven honestly against the
/// untouched MLP spine, so the whole δ lands on the x2 anchor and the x2_batch
/// (`verify_batch_n_ext` over the anchor and the RMSNorm leg) rejects.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the lying prover trips the batch prover's own debug_assert while building the \
              forged proof — which is precisely the check under test"
)]
fn ported_faithful_rejects_forged_residual_wide_value() {
    let (d, n) = (dims_gqa(), 2usize);
    let nv = d.n_s_vars + d.n_model_vars;
    for k in 0..n {
        let h = honest(d, n);
        let pk = n - 1 - k;
        let frac = h.m.layers[k].mlp_wit.x3_frac;

        // (0) NEGATIVE CONTROL: the LSB-flip tamper does not reach the cast layer.
        let mut flipped = h.proof.layers[pk].mlp.x3_cast.clone();
        flipped.revealed[0].1 ^= 1;
        assert_eq!(
            cast_reveal_verdict(&flipped, nv, frac),
            Ok(()),
            "layer {k}: an LSB-flipped wide magnitude is STILL a legal rounding"
        );

        // (1) control: the honest run through this code path verifies.
        let lc = h.logits_claim.clone();
        assert!(verify_fresh(&h, &lc, &h.proof).is_some(), "layer {k}: control — honest verifies");

        // (2) forge the wide residual and RE-PROVE the whole model — on a FRESH
        // build of the same deterministic fixture (see `fresh`): re-proving on
        // `h.m`'s own commitments was their 7th opening and tripped the
        // `K_MAX_OPENINGS` meter (box round 2, 2026-09-22). The lying prover here
        // is a TEST harness; a shipped prover commits once per proof.
        let (fpcs, mut fm_, flc) = fresh(d, n);
        let (forged, idx) =
            forge_wide(&fm_.layers[k].mlp_wit.x3_wide, &fm_.layers[k].mlp_wit.x3_out, frac);
        assert_ne!(forged, fm_.layers[k].mlp_wit.x3_wide, "the forgery must change the wide vector");
        fm_.layers[k].mlp_wit.x3_wide = forged;
        let mut pt = Transcript::new(b"faithful-model");
        let (_x0, forged_proof) = fm::prove_faithful_model_ext(&fpcs, &fm_, &flc, &mut pt);

        // (3) the forged reveal is a LEGAL rounding — the cast layer cannot see it.
        let fc = &forged_proof.layers[pk].mlp.x3_cast;
        let hc = &h.proof.layers[pk].mlp.x3_cast;
        assert_eq!(
            fc.revealed.iter().map(|r| r.2).collect::<Vec<_>>(),
            hc.revealed.iter().map(|r| r.2).collect::<Vec<_>>(),
            "layer {k}: the forgery must leave every bf16 target alone"
        );
        assert_ne!(
            fc.revealed[idx].1, hc.revealed[idx].1,
            "layer {k}: the forged wide magnitude must actually reach the reveal"
        );
        assert_eq!(
            cast_reveal_verdict(fc, nv, frac),
            Ok(()),
            "layer {k}: the forged reveal is a legal rounding — the cast layer cannot see it"
        );

        // (4) …and the model rejects it anyway.
        assert!(
            verify_fresh(&h, &lc, &forged_proof).is_none(),
            "layer {k}: a forged residual wide value must reject at the x2 residual anchor"
        );
    }
}

/// Port of `full_model_rejects_forged_logits_wide_value` — THE ARGMAX GATE, and
/// the highest-value port in this file: the census protects
/// `stark::model::faithful_ext` precisely because it carries the HF-argmax claim,
/// and until now nothing anywhere asked whether that argmax is BOUND to
/// `nf_op·W_unemb` or merely to a self-consistent rounding.
///
/// PHASE 1: `logits_wide' != nf_op·W_unemb·2^-s` by one ulp of the `2^-logits_frac`
/// grid, chosen to round to the very same bf16 logits. The statement is
/// bit-identical (same committed x0, same committed W_unemb, same public scales,
/// same logits claim) and the cast layer accepts the reveal in isolation.
/// PHASE 2: swap the argmax entry's wide value with another, re-round, and attest
/// a DIFFERENT next token. Again a legal rounding of its own wide vector.
/// Both must reject, and only the unembed matmul's tie to the committed W_unemb
/// can say so.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the lying prover trips prove_chained_matmul_ext's own `sumcheck must discharge the \
              C claim` debug_assert — which is precisely the check under test"
)]
fn ported_faithful_rejects_forged_logits_wide_value() {
    let (d, n) = (dims_sh(), 1usize);
    let nv = d.n_s_vars + d.n_vocab_vars;
    let honest_h = honest(d, n);
    let frac = honest_h.m.logits_frac;
    assert!(
        verify_fresh(&honest_h, &honest_h.logits_claim, &honest_h.proof).is_some(),
        "control — the honest LM head verifies through this very code path"
    );

    // -- PHASE 1 -------------------------------------------------------------
    {
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let mut m = fm::build_synthetic(&pcs, d, n, &mut rng);
        let (forged, idx) = forge_wide(&m.logits_wide, &m.logits_bf16, frac);
        assert_ne!(forged, m.logits_wide, "the forgery must change the wide vector");
        m.logits_wide = forged;
        // the attested logits are UNCHANGED by construction.
        let logits_claim = logits_claim_of(&m, &mut rng);
        let mut pt = Transcript::new(b"faithful-model");
        let (_x0, proof) = fm::prove_faithful_model_ext(&pcs, &m, &logits_claim, &mut pt);
        let h = H { pcs, m, logits_claim, proof };

        assert_eq!(h.m.logits_bf16, honest_h.m.logits_bf16, "the forgery leaves every attested logit alone");
        assert_eq!(
            (h.logits_claim.point.clone(), h.logits_claim.value),
            (honest_h.logits_claim.point.clone(), honest_h.logits_claim.value),
            "the forged proof answers the very same logits claim"
        );
        assert_eq!(
            h.proof.logits_cast.revealed.iter().map(|r| r.2).collect::<Vec<_>>(),
            honest_h.proof.logits_cast.revealed.iter().map(|r| r.2).collect::<Vec<_>>(),
            "every revealed bf16 target is untouched"
        );
        assert_ne!(
            h.proof.logits_cast.revealed[idx].1, honest_h.proof.logits_cast.revealed[idx].1,
            "the forged wide magnitude must reach the reveal"
        );
        assert_eq!(
            cast_reveal_verdict(&h.proof.logits_cast, nv, frac),
            Ok(()),
            "the forged reveal is a legal rounding — the cast layer has no complaint"
        );
        let lc = h.logits_claim.clone();
        assert!(
            verify_fresh(&h, &lc, &h.proof).is_none(),
            "a forged LM-head wide vector must reject at the unembed matmul"
        );
    }

    // -- PHASE 2: the argmax attack -----------------------------------------
    {
        let argmax = |v: &[Bf16]| -> usize {
            (0..v.len()).max_by(|&a, &b| v[a].dequantize().partial_cmp(&v[b].dequantize()).unwrap()).unwrap()
        };
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let mut m = fm::build_synthetic(&pcs, d, n, &mut rng);
        let a = argmax(&m.logits_bf16);
        let b = (0..m.logits_bf16.len())
            .min_by(|&x, &y| m.logits_bf16[x].dequantize().partial_cmp(&m.logits_bf16[y].dequantize()).unwrap())
            .unwrap();
        assert_ne!(a, b, "the fixture must have a non-constant logit vector");
        m.logits_wide.swap(a, b); // still exact dyadics at logits_frac
        m.logits_bf16 = cast::cast_values(&m.logits_wide, m.logits_frac);
        assert_eq!(argmax(&m.logits_bf16), b, "the forgery moves the argmax");
        assert_ne!(m.logits_bf16, honest_h.m.logits_bf16, "the attacker attests a DIFFERENT output for the same x0");

        let logits_claim = logits_claim_of(&m, &mut rng);
        let mut pt = Transcript::new(b"faithful-model");
        let (_x0, proof) = fm::prove_faithful_model_ext(&pcs, &m, &logits_claim, &mut pt);
        let h = H { pcs, m, logits_claim, proof };
        assert_eq!(
            cast_reveal_verdict(&h.proof.logits_cast, nv, frac),
            Ok(()),
            "the argmax-moved reveal is a legal rounding of its own wide vector"
        );
        assert_eq!(
            argmax(&h.proof.logits_cast.revealed.iter().map(|r| r.2).collect::<Vec<_>>()),
            b,
            "the forged proof really carries the moved argmax"
        );
        let lc = h.logits_claim.clone();
        assert!(
            verify_fresh(&h, &lc, &h.proof).is_none(),
            "a forged LM head that MOVES THE ARGMAX must reject — the argmax claim is BOUND to \
             nf_op·W_unemb, not merely to a self-consistent rounding"
        );
    }
}

// ---------------------------------------------------------------------------
// (6) BOUNDARY / PRIMITIVE SITES exercised THROUGH the model composition
// ---------------------------------------------------------------------------

/// Port of `model_rejects_corrupted_rmsnorm_r` (per-layer RMSNorm2 rsqrt) and
/// `full_model_rejects_corrupted_final_norm` (the boundary final norm),
/// HONESTLY RELABELLED.
///
/// The originals advertise "the norm reduction binding". MUTATION-CHECKED
/// (executed 2026-08-04): neutering EVERY value check in
/// `stark::norm::verify_rmsnorm_matrix_chained_ext` at once — the per-row rsqrt
/// certificate `check_rsqrt_approx` (line 434), the sum-of-squares relation
/// (line 450) and the `y = x*r` relation (line 460) — leaves this tamper STILL
/// REJECTED. The rejection is Fiat-Shamir: `r_field` is absorbed (line 440)
/// before `tau` is squeezed, so a flipped magnitude only re-randomizes every
/// challenge after it. Kept as an absorb-before-squeeze regression, NOT as the
/// rsqrt binding — that lives in `reduce::rsqrt_normalized_rejects_tampering`
/// and `reduce::rsqrt_certificate_is_not_forgeable_over_goldilocks`.
#[test]
fn ported_faithful_rejects_corrupted_rmsnorm_r() {
    let (d, n) = (dims_gqa(), 2usize);
    for k in 0..n {
        let mut h = honest(d, n);
        h.proof.layers[k].mlp.rmsnorm.r_magnitude[0] ^= 1;
        let lc = h.logits_claim.clone();
        assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "layer {k}: corrupted mlp rmsnorm rsqrt must reject");

        let mut h2 = honest(d, n);
        attn_of_mut(&mut h2.proof.layers[k]).rmsnorm.r_magnitude[0] ^= 1;
        let lc2 = h2.logits_claim.clone();
        assert!(verify_fresh(&h2, &lc2, &h2.proof).is_none(), "layer {k}: corrupted attn rmsnorm rsqrt must reject");
    }
    let mut h3 = honest(d, n);
    h3.proof.final_norm.r_magnitude[0] ^= 1;
    let lc3 = h3.logits_claim.clone();
    assert!(verify_fresh(&h3, &lc3, &h3.proof).is_none(), "corrupted final-norm rsqrt must reject");
}

/// Port of `model_rejects_corrupted_matmul_sumcheck`, HONESTLY RELABELLED: a
/// corrupted round-0 polynomial of the Wq projection sum-check inside a layer.
///
/// The original claims "the weight-matmul reduction binding". MUTATION-CHECKED
/// (executed): with `sumcheck_ext::verify_ext`'s round target check
/// (`if rp[0] + rp[1] != expected`, line 824) neutered, this tamper STILL
/// rejects — round polynomials are absorbed, so an after-the-fact edit only
/// desyncs Fiat-Shamir. Kept as an ordering regression. The target check itself
/// is gated by `sumcheck_ext::ext_sumcheck_rejects_wrong_sum`, and at MODEL
/// level by the two lying-prover forgeries above (which DO go red under that
/// same mutation).
#[test]
fn ported_faithful_rejects_corrupted_matmul_sumcheck() {
    let (d, n) = (dims_gqa(), 2usize);
    let mut h = honest(d, n);
    attn_of_mut(&mut h.proof.layers[0]).heads[0].wq_matmul.sumcheck.round_polys[0][0] += E::one();
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "corrupted Wq matmul sum-check must reject");
}

/// Port of `model_rejects_corrupted_rope`: the faithful spine proves RoPE with
/// `stark::attn::ext::{prove,verify}_gen_rope_chained_ext` on both the Q and the K
/// leg. Corrupt the reduction's final restricted evaluation on each.
#[test]
fn ported_faithful_rejects_corrupted_rope() {
    let (d, n) = (dims_gqa(), 2usize);
    let mut hq = honest(d, n);
    attn_of_mut(&mut hq.proof.layers[1]).heads[0].q_rope.x_final += E::one();
    let lcq = hq.logits_claim.clone();
    assert!(verify_fresh(&hq, &lcq, &hq.proof).is_none(), "corrupted Q-RoPE reduction must reject");

    let mut hk = honest(d, n);
    attn_of_mut(&mut hk.proof.layers[1]).groups[0].k_rope.x_final += E::one();
    let lck = hk.logits_claim.clone();
    assert!(verify_fresh(&hk, &lck, &hk.proof).is_none(), "corrupted K-RoPE reduction must reject");
}

/// Port of `full_model_rejects_corrupted_unembed`: the LM-head matmul's revealed
/// `W_unemb(ρ)` evaluation.
#[test]
fn ported_faithful_rejects_corrupted_unembed() {
    let mut h = honest(dims_sh(), 1);
    h.proof.unembed.b_final += E::one();
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "corrupted unembed weight eval must reject");
}

/// Port of `full_model_rejects_corrupted_unembed_operand_scale`: the declared
/// exponent inside the LM-head operand rescale proof, bumped by one. The A2
/// binding (`verify_rescale_chained_ext_at_scale` against the PUBLIC `m.s_a_nf`)
/// is what compares them.
#[test]
fn ported_faithful_rejects_corrupted_unembed_operand_scale() {
    let mut h = honest(dims_sh(), 1);
    h.proof.nf_rescale.scale_log2 += 1;
    let lc = h.logits_claim.clone();
    assert!(verify_fresh(&h, &lc, &h.proof).is_none(), "corrupted unembed operand scale must reject");
}

/// Port of `model_rejects_forged_x0_open`: the commit-nothing anchor. A wrong
/// claimed value, or the same opening replayed against a DIFFERENT commitment,
/// must fail `verify_ext`.
#[test]
fn ported_faithful_rejects_forged_x0_open() {
    let h = honest(dims_sh(), 1);
    let nv = h.m.dims.n_s_vars + h.m.dims.n_model_vars;
    let x0 = verify_fresh(&h, &h.logits_claim, &h.proof).expect("honest verifies");
    let mut ot = Transcript::new(b"faithful-x0");
    let (val, op) = h.pcs.open_ext(&h.m.x0_prover, &x0.point, &mut ot);
    assert_eq!(val, x0.value, "control — the honest open matches the chained claim");
    let mut avt0 = Transcript::new(b"faithful-x0");
    assert!(
        h.pcs.verify_ext(&h.m.x0_c, &x0.point, x0.value, &op, nv, &mut avt0),
        "control — the honest x0 open verifies"
    );
    let mut avt = Transcript::new(b"faithful-x0");
    assert!(
        !h.pcs.verify_ext(&h.m.x0_c, &x0.point, x0.value + E::one(), &op, nv, &mut avt),
        "forged x0 value must reject"
    );
    // open against a DIFFERENT committed vector.
    let other: Vec<B> = h.m.x_final_evals.clone();
    let (_p2, c2) = MultilinearPcs::<B>::commit(&h.pcs, &other, nv);
    let mut avt2 = Transcript::new(b"faithful-x0");
    assert!(
        !h.pcs.verify_ext(&c2, &x0.point, x0.value, &op, nv, &mut avt2),
        "x0 open against the wrong commitment must reject"
    );
}

// ---------------------------------------------------------------------------
// (7) FIDELITY — model_fidelity_residuals_are_exact_bf16
// ---------------------------------------------------------------------------

/// Port of `model_fidelity_residuals_are_exact_bf16`. The forward really is the
/// bf16 residual `x2 = bf16(x + attn)`, `x3 = bf16(x2 + M)` — recomputed
/// independently from the stored witnesses and required to be bit-equal. This is
/// the check that catches a fixed-point-grid ("option A") divergence from the
/// real model. Unlike the synthetic spine's version, this runs on the FAITHFUL
/// witnesses (real GQA attention + SwiGLU MLP, multi-row).
#[test]
fn ported_faithful_fidelity_residuals_are_exact_bf16() {
    let (d, n) = (dims_gqa(), 2usize);
    let h = honest(d, n);
    for (i, l) in h.m.layers.iter().enumerate() {
        let a = &l.attn_wit;
        let x2_expected: Vec<Bf16> = {
            let w: Vec<B> = a.x_evals.iter().zip(&a.attn).map(|(&p, &q)| p + q).collect();
            cast::cast_values(&w, a.x2_frac)
        };
        assert_eq!(a.x2_out, x2_expected, "layer {i}: x2 must be bf16(x + attn)");
        assert_eq!(a.x2_wide, a.x_evals.iter().zip(&a.attn).map(|(&p, &q)| p + q).collect::<Vec<B>>());

        let m = &l.mlp_wit;
        let x3_expected: Vec<Bf16> = {
            let w: Vec<B> = m.x2_evals.iter().zip(&m.m_field).map(|(&p, &q)| p + q).collect();
            cast::cast_values(&w, m.x3_frac)
        };
        assert_eq!(m.x3_out, x3_expected, "layer {i}: x3 must be bf16(x2 + M)");
        assert_eq!(m.x3_wide, m.x2_evals.iter().zip(&m.m_field).map(|(&p, &q)| p + q).collect::<Vec<B>>());
        // the MLP half's x2 input IS the attention half's x2 output (the chain).
        let a_x2: Vec<B> = a.x2_out.iter().map(|q| q.to_field::<B>()).collect();
        assert_eq!(m.x2_evals, a_x2, "layer {i}: the halves chain on the same x2");
    }
}
