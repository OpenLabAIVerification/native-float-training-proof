//! Convergence increment 4 — the LAYER reduction, driven by the REAL forward.
//!
//! Increment 3 proved an MLP half against a purpose-built forward. This module
//! reduces a layer of the SHIPPED resident inference forward
//! ([`crate::resident::model::faithful_inference::run_forward_layers`]) using the
//! intermediates that forward now captures — so what is proven is the program
//! that actually runs, not a re-implementation of it.
//!
//! The MLP part of a layer, in reverse dataflow:
//!
//! ```text
//!   x3 = bf16(x2 + M)          (M = the MLP block output)
//!
//!   x3-claim      --cast_reduce-->        (x2+M)-claim
//!   (x2+M)-claim  --split_sum_claim-->    x2-claim(A) + M-claim
//!   M-claim       --MLP half reduction--> x2-claim(B)
//!   {A, B}        --batch_claims-->       x2-claim  ✅
//! ```
//!
//! The two `x2` claims arise because `x2` is reached by two dataflow paths (the
//! residual and the MLP's own norm chain) — the diamond every layer has. Fusing
//! them with a Fiat–Shamir RLC is what lets the chain continue with one claim.
//!
//! **The public lookup table is derived from the witness** by
//! [`crate::resident::mlp::sound::table_from_witness`], which pairs sorted-unique
//! `gate` values with the `silu` values the forward produced. This is the host
//! faithful MLP's own construction, so the shipped gather needs NO change to be
//! bindable: whatever deterministic function of `gate` it realizes becomes a
//! public table the verifier checks and the lookup argument binds.
//!
//! "the verifier checks" is the `silu_out` parameter these verifiers now carry
//! and pass down to [`crate::resident::mlp::sound::verify_mlp_half_sound`]: the
//! PUBLIC pointwise map, supplied by the CALLER from public block constants
//! (build it with [`crate::resident::mlp::sound::silu_spec_of`]) — never read out
//! of the capture, which is prover-supplied. Until it existed the sentence above
//! was false, and a prover shipped a constant-42 "SiLU" table that verified
//! (`resident::mlp::sound::tests::a5_forged_lookup_tables_reject`).

use crate::bf16::Bf16;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::LigeroPcs;
use crate::matmul::EvalClaim;
use crate::resident::model::faithful_inference::LayerCapture;
use crate::resident::mlp::sound::{self as mlp, MlpHalfWeights};
use crate::resident::reduce as reduce;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **MOVED to `zkml_reduction::resident::layer_sound`** — `LayerDims` with its
// inherent impl, `LayerMlpProof`, `LayerProof`, `LayerFwdExtras`,
// `LayerFwdClaims` and all FOUR `verify_*` (TCB_SPLIT_MAP.md §9.7's step-8
// critical path, hop 3).
//
// Impl tax: this is the first file in the split whose inherent impls sit on
// types that MOVE — both of them. It cost exactly one method's visibility
// (`LayerDims::mlp`, private -> `pub`, because the prover below still calls it)
// and no trait at all, so §9.3's predictor holds in its refined form: the tax is
// non-zero for types-with-methods, but only a TRAIT is expensive, and a trait is
// needed only when the impl mixes `P` with `S`/`V`. Neither of these does.
pub use zkml_reduction::resident::layer_sound::{
    verify_layer_mlp_part, verify_layer_mlp_part_general, verify_layer_sound,
    verify_layer_sound_general, LayerDims, LayerFwdClaims, LayerFwdExtras, LayerMlpProof,
    LayerProof,
};

/// The operand-edge per-tensor scale `s = h_frac − h_op_frac`
/// (`CODESIGN_ARCHITECTURE.md` §2.2) that the escape-hatch cast pays back. Both
/// exponents are validated by `resident::model::sound::validate_exponents` (the
/// `mlp.h` bound-plus-tightening row and the `mlp.h_op` EQUALITY row), so this is
/// a derivation, not a trusted parameter.
fn operand_shift(w: &mlp::MlpHalfWitness) -> i64 {
    // BOTH edges, since wall #5b: `h`'s own scale and the INPUT edge's `σ`, which
    // the `up` branch carries through the hadamard into `h`. One definition
    // (`MlpHalfWitness::operand_shift`) shared with the verifier's recomputation
    // below, so the two cannot drift.
    w.operand_shift()
}

/// Reduce a claim on a layer's OUTPUT `x3` to a claim on its attention-half
/// output `x2`, using the captured resident witness of the real forward.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_mlp_part(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &LayerCapture,
    w: &MlpHalfWeights<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, LayerMlpProof) {
    let (c, pr) = prove_layer_mlp_part_general(
        p,
        pcs,
        cap,
        &mlp::MlpWeightSide::Committed(w),
        mlp_rf,
        dims,
        x3_claim,
        &mlp::MlpFwdExtras::default(),
        t,
    );
    (c.0, pr)
}

/// [`prove_layer_mlp_part`] with the weight side and the caller's extra
/// activation claims as parameters. Returns the `x2` claim and the half's three
/// fp8 weight views.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_mlp_part_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &LayerCapture,
    w: &mlp::MlpWeightSide<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &mlp::MlpFwdExtras<'_>,
    t: &mut Transcript,
) -> ((EvalClaim<E>, mlp::MlpHalfFwdClaims), LayerMlpProof) {
    let (ns, nm) = (dims.n_s_vars, dims.n_model_vars);

    // x3 = bf16(x2 + M_c): reduce through the cast, then split the sum.
    // `CommittedEligible` since 2026-09-15 (`ZKML_COMMITTED_BF16`).
    let r_x3 = crate::nvtx::range("prv.mlp.x3cast");
    // Version 4: the layer's exact cast unit; the port's field is a placeholder.
    let v4 = zkml_reduction::skel::silu_swap_on();
    let (wide_claim, x3_cast) = if v4 {
        let c = mlp::fullp::p_cast(zkml_verifier::fasr_next::cast_kind::X3, 0, x3_claim, t);
        (c, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            p, &cap.x3_wide, &cap.x3_q, ns, nm, cap.x3_frac, cap.x3_frac, x3_claim, t,
        )
    };
    let (x2_a, m_c_claim) = reduce::split_sum_claim(p, &cap.out_c, ns, nm, &wide_claim, t);
    drop(r_x3);

    // M_c = bf16(M): the §2.2 escape hatch. One extra proven cast, so the claim
    // the MLP half receives is on the WIDE `M` exactly as before — the half's
    // argument is untouched, this is a new CALL SITE of an existing primitive.
    //
    // It is also THE DESCALE (`CODESIGN_ARCHITECTURE.md` §2.2): the fp8 operand
    // edge carries a per-tensor scale, so the wide `M` denotes `M_real · 2^s`
    // and this cast states its bf16 targets `s` fracs finer — the dequantize
    // step of an fp8 GEMM. `cast_reduce_scaled` hands back the claim on the WIDE
    // `M` either way, so the MLP half below is untouched by the scale.
    let r_oc = crate::nvtx::range("prv.mlp.outcast");
    let (out_wide_f, out_target) = mlp::out_cast_fracs(cap.out_frac, operand_shift(&cap.mlp));
    let (m_claim, out_cast) = if v4 {
        let c = mlp::fullp::p_cast(zkml_verifier::fasr_next::cast_kind::MLP_OUT, 0, &m_c_claim, t);
        (c, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce_scaled::<Bf16>(
            reduce::CastSite::CommittedEligible,
            p, &cap.mlp.out, &cap.out_c_q, ns, nm, out_wide_f, out_target, &m_c_claim, t,
        )
    };

    drop(r_oc);
    // M = MLP(x2): the whole half reduction.
    let r_half = crate::nvtx::range("prv.mlp.half");
    let (mlp_claims, mlp_p) = mlp::prove_mlp_half_sound_general(
        p, pcs, &cap.mlp, w, mlp_rf, cap.mlp.xc_frac, dims.mlp(), &m_claim, &cap.attn_cap.x2,
        extras, t,
    );

    drop(r_half);
    // Fuse the two x2 claims (the layer's diamond).
    let r_fuse = crate::nvtx::range("prv.mlp.fuse");
    let (x2_claim, x2_batch) =
        reduce::batch_claims_at(p, &cap.attn_cap.x2, ns + nm, &[x2_a, mlp_claims.x2.clone()], t, "x2_batch");
    drop(r_fuse);
    let reveal_bytes = x3_cast.reveal_bytes + out_cast.reveal_bytes + mlp_p.reveal_bytes;
    (
        (x2_claim, mlp_claims),
        LayerMlpProof {
            x3_cast,
            m_at: m_c_claim.value,
            out_cast,
            out_frac: cap.out_frac,
            mlp: mlp_p,
            x2_batch,
            reveal_bytes,
        },
    )
}

// ---------------------------------------------------------------------------
// The WHOLE layer: x3-claim → x-claim (MLP part, then attention half).
// ---------------------------------------------------------------------------

/// Reduce a claim on a layer's output `x3` all the way to a claim on the layer
/// INPUT `x` — both halves of the layer, over the captured resident witness.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &crate::resident::model::faithful_inference::LayerCapture,
    mlp_w: &MlpHalfWeights<'_>,
    attn_w: &crate::resident::attn::sound::AttnWeights<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, LayerProof) {
    // THE MLP HALF'S ROW-SCALE LINK, DERIVED from the attention one — twin of
    // `zkml_reduction::resident::layer_sound::verify_layer_sound`'s, and for the
    // same reason: `slot_mlp(l) == slot_attn(l) + 1`, so no layer index has to
    // cross this boundary and no caller of this function moves.
    let extras = LayerFwdExtras {
        mlp: mlp::MlpFwdExtras {
            rowscale: attn_pub.rowscale.map(|rs| rs.at(rs.slot + 1)),
            // Issue #99 D2: the MLP gate LogUp's hiding class, derived the same way.
            hide_activations: mlp::mlp_gate_hides(attn_pub.private_run, attn_pub.hide_activations),
            ..Default::default()
        },
        ..Default::default()
    };
    let (c, pr) = prove_layer_sound_general(
        p,
        pcs,
        cap,
        &mlp::MlpWeightSide::Committed(mlp_w),
        &crate::resident::attn::sound::AttnWeightSide::Committed(attn_w),
        attn_pub,
        mlp_rf,
        dims,
        x3_claim,
        &extras,
        t,
    );
    (c.x, pr)
}

/// [`prove_layer_sound`] with the weight side and the caller's extra activation
/// claims as parameters. With `Committed` weights and empty extras it IS
/// [`prove_layer_sound`], transcript-identical.
#[allow(clippy::too_many_arguments)]
pub fn prove_layer_sound_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    cap: &crate::resident::model::faithful_inference::LayerCapture,
    mlp_w: &mlp::MlpWeightSide<'_>,
    attn_w: &crate::resident::attn::sound::AttnWeightSide<'_>,
    attn_pub: &crate::resident::attn::sound::AttnPublic<'_>,
    mlp_rf: &[B],
    dims: LayerDims,
    x3_claim: &EvalClaim<E>,
    extras: &LayerFwdExtras<'_>,
    t: &mut Transcript,
) -> (LayerFwdClaims, LayerProof) {
    // The two halves, named for the residue report — the mirror of the
    // verifier's `vrf.mlp.*` / `vrf.attn.*`, which have had regions since the
    // verify census while the prover had none.
    let ((x2_claim, mlp_claims), mlp_p) = {
        let _rg = crate::profile::region("prv.mlp");
        #[cfg(feature = "cuda_kernels")]
        let _ms = crate::gpu1to1::mirror::scope("prv.mlp");
        crate::gpu1to1::trace::mark("prv.mlp", t);
        prove_layer_mlp_part_general(p, pcs, cap, mlp_w, mlp_rf, dims, x3_claim, &extras.mlp, t)
    };
    // MEM-P cut (a): the MLP half's witness has no reader left (flag off: no-op).
    #[cfg(feature = "cuda_kernels")]
    if crate::resident::early_free::on() && zkml_reduction::skel::stages().full {
        crate::resident::early_free::after_mlp_half(cap);
    }
    let (attn_claims, attn) = {
        let _rg = crate::profile::region("prv.attn");
        #[cfg(feature = "cuda_kernels")]
        let _ms = crate::gpu1to1::mirror::scope("prv.attn");
        crate::gpu1to1::trace::mark("prv.attn", t);
        crate::resident::attn::sound::prove_attn_half_sound_general(
            p, pcs, &cap.attn_cap, &cap.x, attn_w, attn_pub, &x2_claim, &extras.attn, t,
        )
    };
    (
        LayerFwdClaims { x: attn_claims.x.clone(), mlp: mlp_claims, attn: attn_claims },
        LayerProof { mlp: mlp_p, attn },
    )
}

#[cfg(test)]
mod tests;
