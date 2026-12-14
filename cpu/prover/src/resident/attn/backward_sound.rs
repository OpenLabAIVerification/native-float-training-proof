//! T11 (`TRAINING_SOUNDNESS_PLAN.md` §5) — the sound resident ATTENTION-BACKWARD
//! half: a whole GQA attention block's proven optimizer step, commit-nothing on
//! the weight side, on [`DeviceResident`] buffers and ONE Fiat–Shamir transcript.
//!
//! The training twin of [`crate::resident::attn::sound`] (the forward half) and the
//! attention twin of [`crate::resident::mlp::sound`]'s T7/T8 pair. Structure copied
//! from those two on purpose, so the four units read together.
//!
//! # Direction (the plan's prose is inverted; its own diagram is right)
//!
//! A reduction runs from what an op PRODUCED to what it CONSUMED. The attention
//! backward consumes `grad_attn` (the gradient at the block's attention output)
//! and produces `grad_x` (the gradient at the block input), so this unit takes an
//! incoming **`grad_x`** claim and emits a claim on **`grad_attn`** — exactly as
//! T7 takes `grad_xc` and emits `grad_out`, and exactly what the host unit
//! `stark::attn::faithful_ext::prove_attn_faithful_gqa_bwd_chain_ext` does
//! (`grad_x_claim` in, `grad_out` claim out). §T11's chain listing reads the
//! other way round, and so does §3.1's layer diamond. The whole-model chain runs
//! BOTTOM-UP (`grad_x0` from the embedding scatter meets layer 0's incoming
//! claim, §3.2), which is what fixes the direction.
//!
//! # The chain (reverse dataflow of `resident_attn_block_backward_faithful`)
//!
//! ```text
//!   grad_x            --drmsnorm_reduce-->  grad_normed + x(fwd)
//!   grad_normed       --split_sum_n-->      nq Q legs + nkv K legs + nkv V legs
//!   leg_q[h]·2^s_wq   --matmul_reduce_bt--> grad_q_pre#proj + Wq_fp8[h]   ⎫ fp8-cast
//!   leg_k[g]·2^s_wk   --matmul_reduce_bt--> grad_k_pre#proj + Wk_fp8[g]   ⎬ VJP is
//!   leg_v[g]·2^s_wv   --matmul_reduce_bt--> grad_v#proj     + Wv_fp8[g]   ⎭ the pow2
//!   grad_Wo[h]        --outer_reduce-->     av_norm[h]  + grad_attn#wo[h] ⎫ the four
//!   grad_Wq[h]        --outer_reduce-->     n1#q[h]     + grad_q_pre#wg   ⎬ SGD
//!   grad_Wk[g]        --outer_reduce-->     n1#k[g]     + grad_k_pre#wg   ⎬ gradient
//!   grad_Wv[g]        --outer_reduce-->     n1#v[g]     + grad_v#wg       ⎭ claims
//!   {#wg,#proj}       --batch-->            grad_q_pre / grad_k_pre / grad_v
//!   grad_q_pre[h]     --RoPE VJP-->         grad_q_roped[h]
//!   grad_k_pre[g]     --RoPE VJP-->         grad_k_roped[g]
//!   grad_q_roped[h]   --matmul_reduce(K)--> grad_scores#1[h] + K[g]#h
//!   grad_k_roped[g]   --split_sum_n-->      per-head grad_k_contribution
//!   grad_k_contrib[h] --outer_reduce(Q)-->  grad_scores#2[h] + Q[h]
//!   {#1,#2}·2^half    --dsoftmax_reduce-->  grad_P[h] + P#1[h]
//!   grad_P[h]         --matmul_reduce_bt--> grad_av#1[h] + V[g]#h
//!   grad_v[g]         --split_sum_n-->      per-head grad_v_contribution
//!   grad_v_contrib[h] --outer_reduce-->     P#2[h] + grad_av#2[h]
//!   {#1,#2}·2^s_wo    --matmul_reduce_bt--> grad_attn#av[h] + Wo_fp8[h]
//!   av_norm[h]        --matmul_reduce-->    P#3[h] + V[g]#h2
//!   {P#1,#2,#3}       --batch-->            P[h]  (the committed activation anchor)
//!   {K,V per group}   --batch-->            K[g] / V[g]        (the GQA join)
//!   {n1 claims}       --batch-->            n1(fwd)
//!   {grad_attn#wo,#av}--batch-->            grad_attn  ✅
//! ```
//!
//! Then the weight side, exactly as T8: per weight
//! `W' --sgd_reduce--> master#sgd + grad_W`, the `grad_W` claim discharged by the
//! `outer_reduce` above, and `{W_fp8#bwd, …forward views}` fused into master
//! claims by ONE point-independent cast reveal
//! ([`crate::cast::prove_chained_multi_ext_maybe_logup`]).
//!
//! # GQA batching — mirrored from the forward half
//!
//! [`crate::resident::attn::sound`] collects each query head's claim about the
//! SHARED `K`/`V` buffers and joins them per kv group with `batch_claims`, so the
//! cast → RoPE → projection chain runs once per GROUP; a single-claim group is
//! passed through unbatched (batching one claim costs a sum-check and saves
//! nothing) and the verifier branches identically on the PUBLIC group size. This
//! half does the same, with the same [`join_claims`] helper shape: `K[g]` collects
//! one claim per q-head of the group (the `grad_Q_roped = grad_scores·K` matmul)
//! and `V[g]` collects TWO per q-head (the `grad_P = grad_av·Vᵀ` backward matmul
//! and the `av = P·V` forward-close matmul). Everything else that is per GROUP in
//! the forward is per group here too: the K/V projection legs, the RoPE VJP on
//! `grad_k_pre`, the Wk/Wv weight side (SGD split + master tie + openings). At
//! Llama-3.2-1B's 32q/8kv that is a 4× cut on those sub-arguments.
//!
//! The GQA fan-IN is the mirror of the forward's fan-OUT and is the piece a
//! single-kv-group test cannot see: `grad_K_roped[g] = Σ_{h∈g} contribution[h]`
//! over EXACTLY that group's heads. It is a `split_sum_n` here, driven by the
//! same `h / group == g` partition T9's witness uses.
//!
//! # What is host-verbatim (no new soundness surface)
//!
//! Every step whose host proof struct exists is checked by the HOST verifier:
//! `verify_drmsnorm_matrix_chained_ext`, `verify_backward_matmul_ext` (all four
//! weight kinds and both core outer products), `verify_dsoftmax_matrix_ext`,
//! `verify_attn_rope_backward_ext`, `verify_sgd_update_ext`,
//! `cast::verify_chained_multi_ext_maybe_logup`. Only `verify_matmul_reduce`,
//! `verify_matmul_reduce_bt` and `verify_batch_claims` are resident-local, and
//! all three are shared with the forward half.
//!
//! # Costs inherited, stated
//!
//! * **The RoPE VJP forces its operand host-side.** `prove_attn_rope_backward_ext`
//!   is `prove_gen_rope_chained_ext` with a swapped sin table
//!   (`(Rᵀg)[j] = cos[j]·g[j] + sin[j^1]·g[j^1]`, `stark::attn::backward_ext:389-421`)
//!   and it takes a host `Matrix`. Unlike the reveal-based sub-arguments the
//!   forward half calls verbatim, nothing else forces this tensor across the bus,
//!   so it is a REAL O(2ⁿ) D→H — `nq + nkv` of them per block, counted separately
//!   in [`AttnBwdAdjointProof::rope_host_bytes`] because it is NOT a reveal (no
//!   part of it enters the proof). The forward half pays the same for its own
//!   RoPE (`p.materialize(&hc.q_pre)`). A resident twin is possible — the weight
//!   `eq[i]·c[i] + eq[i^1]·s[i^1]` is public and device-expandable — but it is a
//!   `resident::reduce` change, not this file's.
//! * **The d-softmax row-dots are folded twice.** T10 deliberately keeps
//!   `dsoftmax_reduce_with_dot` private, so this unit calls the public wrapper and
//!   pays a second `p.rowdot` even though T9's witness already computed the same
//!   vector. That is the documented trade (`src/resident/reduce.rs`, T10's doc): the
//!   alternative hands every caller a seam for revealing an unrelated `dot`.
//! * **The master ties are O(#params).** T2 measured them at 20.81 GiB/step at 1B
//!   — 14× every other training reveal combined.
//!   [`AttnBwdSgdProof::master_tie_bytes`] counts them off the EMITTED reveals.
//!
//! # What this unit does NOT bind
//!
//! * That the forward activations it raises claims on (`x`, `n1`, `Q`, `K`, `V`,
//!   `P`) are the ones the forward produced. Each is RETURNED for the caller to
//!   batch against the forward chain's claim on the same buffer — the T7 contract.
//! * `P` in particular has NO forward counterpart in the resident forward yet:
//!   the shipped forward carries the raw `exp` and defers the ÷Σexp into the
//!   output requant, while the faithful backward is parameterized in the
//!   NORMALIZED `P` (T9's finding #1, `resident/attn/block.rs:709-720`). Until the
//!   forward emits normalized `P`, the per-head `P` claim must be discharged by a
//!   COMMITTED activation anchor (§3.2) or by the host's softmax forward-close
//!   (`prove_attn_softmax_forward_close_ext`), exactly as the host unit does.
//! * The public parameters (`rms`, the rope tables, the four pow2 weight scales,
//!   `half`, `lr`, `master_frac`) — inherited trust, as everywhere in this stack.

use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, BASE_ELEM_BYTES};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, 
    LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs,
};
use crate::matmul::{EvalClaim, Matrix};
use crate::resident::attn::block::{AttnBwdCapture, AttnDims};
use crate::resident::mlp::sound::{cast_proof_bytes_per_elem, EXT_ELEM_BYTES};
use crate::resident::reduce as reduce;
use crate::stark::attn::backward_ext::{prove_attn_rope_backward_ext, verify_attn_rope_backward_ext};
use crate::stark::attn::ext::GenRopeProofExt;
use crate::stark::train::ext::{
    BackwardMatmulProofExt, DrmsNormMatrixProofExt, DsoftmaxProofExt, SgdUpdateProofExt,
};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = Goldilocks2;

use crate::goldilocks::lift;

// ---------------------------------------------------------------------------
// Inputs: the resident witness, the virtual weights, the public parameters.
// ---------------------------------------------------------------------------

/// Per q-head resident BACKWARD intermediates the reduction reads — a
/// field-for-field subset of [`crate::resident::attn::block::HeadBwdCapture`]
/// (T9's faithful witness), re-homed into the caller's pipeline by
/// [`adopt_bwd_capture`].
pub struct HeadBwdResident {
    pub grad_av: DeviceResident<B>,
    pub grad_p: DeviceResident<B>,
    pub grad_scores: DeviceResident<B>,
    pub grad_k_contribution: DeviceResident<B>,
    pub grad_v_contribution: DeviceResident<B>,
    pub grad_q_roped: DeviceResident<B>,
    pub grad_q_pre: DeviceResident<B>,
    pub av_norm: DeviceResident<B>,
    pub grad_wq: DeviceResident<B>,
    pub grad_wo: DeviceResident<B>,
    pub grad_normed_q: DeviceResident<B>,
}

/// Per kv-group resident backward intermediates (the GQA-shared half).
pub struct KvBwdResident {
    pub grad_k_roped: DeviceResident<B>,
    pub grad_v: DeviceResident<B>,
    pub grad_k_pre: DeviceResident<B>,
    pub grad_wk: DeviceResident<B>,
    pub grad_wv: DeviceResident<B>,
    pub grad_normed_k: DeviceResident<B>,
    pub grad_normed_v: DeviceResident<B>,
}

/// The whole resident backward witness this unit proves.
pub struct AttnBwdResident {
    pub heads: Vec<HeadBwdResident>,
    pub groups: Vec<KvBwdResident>,
    pub grad_normed: DeviceResident<B>,
    pub grad_x: DeviceResident<B>,
}

/// Re-home T9's faithful backward capture into the CALLER's pipeline.
///
/// SHARED-CODE REQUEST (not this file's to make):
/// [`crate::resident::attn::block::resident_attn_block_backward_faithful`] builds
/// its OWN [`GpuPipeline`], so its handles are foreign to the pipeline this
/// unit's reductions run in — mixing them would cross ledgers and, under
/// `cuda_kernels`, could collide in the download cache (keyed on a per-pipeline
/// buffer id). Until T9 grows a `..._in(p: &mut GpuPipeline)` variant — the shape
/// `resident::mlp::sound::mlp_half_backward_sound` already has — the honest thing
/// is to re-upload and to SAY SO: this costs one H→D of every backward
/// intermediate, and it is a PLUMBING cost, not a property of the argument.
pub fn adopt_bwd_capture(p: &mut GpuPipeline, cap: &AttnBwdCapture) -> AttnBwdResident {
    let re = |p: &mut GpuPipeline, d: &DeviceResident<B>| -> DeviceResident<B> {
        let h = d.host_view().to_vec();
        p.upload_base(&h)
    };
    let mut heads = Vec::with_capacity(cap.heads.len());
    for h in &cap.heads {
        heads.push(HeadBwdResident {
            grad_av: re(p, &h.grad_av),
            grad_p: re(p, &h.grad_p),
            grad_scores: re(p, &h.grad_scores),
            grad_k_contribution: re(p, &h.grad_k_contribution),
            grad_v_contribution: re(p, &h.grad_v_contribution),
            grad_q_roped: re(p, &h.grad_q_roped),
            grad_q_pre: re(p, &h.grad_q_pre),
            av_norm: re(p, &h.av_norm),
            grad_wq: re(p, &h.grad_wq),
            grad_wo: re(p, &h.grad_wo),
            grad_normed_q: re(p, &h.grad_normed_q),
        });
    }
    let mut groups = Vec::with_capacity(cap.groups.len());
    for g in &cap.groups {
        groups.push(KvBwdResident {
            grad_k_roped: re(p, &g.grad_k_roped),
            grad_v: re(p, &g.grad_v),
            grad_k_pre: re(p, &g.grad_k_pre),
            grad_wk: re(p, &g.grad_wk),
            grad_wv: re(p, &g.grad_wv),
            grad_normed_k: re(p, &g.grad_normed_k),
            grad_normed_v: re(p, &g.grad_normed_v),
        });
    }
    let grad_normed = re(p, &cap.grad_normed);
    let grad_x = re(p, &cap.grad_x);
    AttnBwdResident { heads, groups, grad_normed, grad_x }
}

/// The FORWARD activations the backward contracts against (resident handles in
/// the caller's pipeline). Every one of them leaves this unit as a CLAIM the
/// caller must batch against the forward chain.
pub struct AttnBwdFwdActs<'a> {
    /// Block input `x` (s × dm).
    pub x: &'a DeviceResident<B>,
    /// The shared fp8 projection operand `n1` (s × dm), as field.
    pub n1: &'a DeviceResident<B>,
    /// Per q-head `Q` (s × dh), post-RoPE post-cast.
    pub q: &'a [DeviceResident<B>],
    /// Per q-head NORMALIZED softmax weights `P` (s × s).
    pub p: &'a [DeviceResident<B>],
    /// Per kv-group `K`, `V` (s × dh).
    pub k: &'a [DeviceResident<B>],
    pub v: &'a [DeviceResident<B>],
}

/// The fp8 weight SHADOWS the matmuls multiply by — VIRTUAL (never committed,
/// never opened; every view is discharged by the master tie).
pub struct AttnWeightsVirtual<'a> {
    /// Per q-head `Wq` (dm × dh) and `Wo` (dh × dm).
    ///
    /// `Arc` because these come from `GpuPipeline`'s weight registry and are the
    /// SAME resident buffers the forward used — `DeviceResident::clone` deep-
    /// copies the host mirror, so passing them by value would undo the saving.
    pub wq: &'a [std::sync::Arc<DeviceResident<B>>],
    pub wo: &'a [std::sync::Arc<DeviceResident<B>>],
    /// Per kv-group `Wk`, `Wv` (dm × dh).
    pub wk: &'a [std::sync::Arc<DeviceResident<B>>],
    pub wv: &'a [std::sync::Arc<DeviceResident<B>>],
}

/// Public parameters of the attention backward (all already public proof
/// parameters of the host unit).
pub struct AttnBwdPublic<'a> {
    pub dims: AttnDims,
    /// RMSNorm parameters of the block's input norm. The d-RMSNorm binds `r` to
    /// `x` from its own `sum_sq` reveal, so no row-scale vector is an input here
    /// — that is the gap `p.drmsnorm_resident`'s trusted `rf` leaves open and
    /// this argument closes.
    pub rms: &'a crate::stark::norm::RmsNormParams,
    /// The public RoPE tables (the VJP swaps the sin table itself).
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
    /// `half = n_dim_vars/2`: the √d affine's scale is `2^-half`, so its adjoint
    /// multiplies the claim by `2^half`. The mask is additive and public, so it
    /// contributes nothing to the gradient.
    pub half: u32,
    /// The four fp8 weight-rescale exponents — the fp8-cast VJP (T9's finding #2:
    /// a pow2 rescale is linear, so its adjoint is the same pow2; the
    /// round-to-fp8 is straight-through because the chain runs through the fp8
    /// operand itself, which is what the master tie then discharges).
    pub s_wq: i32,
    pub s_wo: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    /// The ACTIVATION operand's own fp8-rescale exponent (`n1_op = n1·2^s_a_n1`) —
    /// the mirror of the four `s_w` above on the other side of every projection
    /// product. T9's finding #2 applied to the weight legs: `grad_Wq/Wk/Wv`
    /// contract `n1_op`, whose real value is `n1_op·2^-s_a_n1`, so the witness
    /// carries that factor and the `outer_reduce` claim is scaled back up by
    /// `2^s_a_n1` before the argument, which proves the CODE product. `grad_Wo`
    /// contracts the already-real `av_norm = P·V` and takes none. 0 on the
    /// code-space paths whose forward never divided (see
    /// `resident::model::train_sound`'s `AttnBwdSaved`). This is T12.
    pub s_a_n1: i32,
}

impl AttnBwdPublic<'_> {
    /// A2 HAZARD MARKER (RT7 2026-08-03; flagged, not executed).
    ///
    /// `s_wq/s_wo/s_wk/s_wv` are `i32` PUBLIC parameters spent by `unscale(..)`
    /// on the leg claims (`:528/546/556/793` and the SGD twins). Nothing
    /// compares them to the exponent any weight cast actually used — the exact
    /// shape of the A2 defect executed on the MLP down-operand (see
    /// `cast::verify_rescale_chained_at_scale`): the claim arithmetic is a
    /// function of the SUM, so a relabel self-cancels, while the fp8
    /// QUANTIZATION of the weight operand does not.
    ///
    /// # MEASURED STATUS — the hazard is already LIVE at this module's own
    /// contract, and only the whole-model COMPOSITION pins it
    ///
    /// The 2026-08-03 sweep reported these as "hardcoded 0 on BOTH sides, so not
    /// a live free parameter". That is true of the whole-model wiring ONLY
    /// (`resident/model/train_sound.rs:1294-1297` prover, `:2629`, `:3326`
    /// verifier — all literal `0`). Adding a `debug_assert` for it here
    /// immediately reddened this module's own gate
    /// `attn_bwd_chains_to_grad_x_and_verifies`, whose fixture threads the REAL
    /// fp8 weight scales (`:1944`, `:1977`: `s_wq: wq.s, s_wo: wo.s, ...`).
    ///
    /// So the correct statement is: the four exponents ARE exercised nonzero,
    /// they are spent by `unscale` on both sides of a self-cancelling sum, and
    /// nothing compares them to the exponent the weight cast used. The
    /// whole-model composition happens to pass zeros; the unit does not. A
    /// binding — to the weight cast's own declared exponent, the way `s_a_prod`
    /// is now bound by `cast::verify_rescale_chained_at_scale` — is still owed,
    /// and cannot be discharged by an assert-zero.
    ///
    /// Kept as a named predicate so the composition can state which regime it is
    /// in, and so `grep weight_scales_are_the_argued_zero` finds this note.
    pub fn weight_scales_are_the_argued_zero(&self) -> bool {
        self.s_wq == 0 && self.s_wo == 0 && self.s_wk == 0 && self.s_wv == 0
    }
}

/// The weight-gradient claims the spine must DISCHARGE. In the SGD entry point
/// they arrive from [`crate::resident::reduce::sgd_reduce`], one per
/// `W' = W − lr·grad_W`; a spine that did not discharge them would leave the SGD
/// split vacuous (`sgd_reduce`'s doc records the executed forgery).
#[derive(Clone)]
pub struct AttnGradWClaims {
    /// Per q-head.
    pub wq: Vec<EvalClaim<E>>,
    pub wo: Vec<EvalClaim<E>>,
    /// Per kv-group.
    pub wk: Vec<EvalClaim<E>>,
    pub wv: Vec<EvalClaim<E>>,
}

// ---------------------------------------------------------------------------
// Outputs.
// ---------------------------------------------------------------------------

/// Everything [`prove_attn_bwd_adjoint_sound`] emits. Nothing is bound to `_`:
/// every claim a step raised is either discharged inside the spine or returned
/// here for the caller to close.
pub struct AttnBwdAdjointClaims {
    /// The chain's OUTPUT: the gradient the attention half CONSUMED.
    pub grad_attn: EvalClaim<E>,
    /// FORWARD-activation claims — each the TRUE MLE of the forward witness at
    /// its point, each to be batched with the forward chain's claim on the same
    /// buffer by the caller.
    pub x: EvalClaim<E>,
    pub n1: EvalClaim<E>,
    pub q: Vec<EvalClaim<E>>,
    /// Per-head `P` — the committed activation anchor (see the module doc).
    pub p: Vec<EvalClaim<E>>,
    pub k: Vec<EvalClaim<E>>,
    pub v: Vec<EvalClaim<E>>,
    /// VIRTUAL fp8 weight views for the fused master ties: `Wq/Wk/Wv` from their
    /// projection legs, `Wo` from the `grad_av` backward matmul.
    pub wq: Vec<EvalClaim<E>>,
    pub wo: Vec<EvalClaim<E>>,
    pub wk: Vec<EvalClaim<E>>,
    pub wv: Vec<EvalClaim<E>>,
}

/// One q-head's reduction proof.
pub struct AttnBwdHeadProof {
    /// `grad_normed_q` leg → `grad_q_pre#proj` + `Wq_fp8`.
    pub bt_wq: reduce::MatmulBtReduceProof,
    /// The `grad_Wo` / `grad_Wq` discharges.
    pub wg_wo: BackwardMatmulProofExt,
    pub wg_wq: BackwardMatmulProofExt,
    /// `grad_q_pre` = batch{weight-grad, projection}.
    pub gqp_batch: reduce::BatchClaimsProof,
    /// The RoPE VJP (host prover, swapped sin table).
    pub q_rope_bwd: GenRopeProofExt,
    /// `grad_q_roped = grad_scores·K_g`.
    pub qk_mm: reduce::MatmulReduceProof,
    /// `grad_k_contribution = grad_scoresᵀ·Q_h`.
    pub kd_outer: BackwardMatmulProofExt,
    pub gs_batch: reduce::BatchClaimsProof,
    pub dsoftmax: DsoftmaxProofExt,
    /// `grad_P = grad_av·V_gᵀ`.
    pub bt_v: reduce::MatmulBtReduceProof,
    /// `grad_v_contribution = P_hᵀ·grad_av`.
    pub vd_outer: BackwardMatmulProofExt,
    pub gav_batch: reduce::BatchClaimsProof,
    /// `grad_av·2^s_wo = grad_attn·Wo_hᵀ`.
    pub bt_wo: reduce::MatmulBtReduceProof,
    /// `av_norm = P_h·V_g` (the forward close of the `grad_Wo` contraction).
    pub av_mm: reduce::MatmulReduceProof,
    pub p_batch: reduce::BatchClaimsProof,
}

/// One kv-group's reduction proof (the GQA-shared half).
pub struct AttnBwdGroupProof {
    pub bt_wk: reduce::MatmulBtReduceProof,
    pub bt_wv: reduce::MatmulBtReduceProof,
    pub wg_wk: BackwardMatmulProofExt,
    pub wg_wv: BackwardMatmulProofExt,
    pub gkp_batch: reduce::BatchClaimsProof,
    pub gv_batch: reduce::BatchClaimsProof,
    pub k_rope_bwd: GenRopeProofExt,
    /// The group's per-head `grad_k_contribution(ρ)` / `grad_v_contribution(ρ)`
    /// reveals: the GQA fan-IN, one value per q-head OF THIS GROUP.
    pub kd_ats: Vec<E>,
    pub vd_ats: Vec<E>,
    /// The GQA joins — `None` for a single-head group (see [`join_claims`]).
    pub k_batch: Option<reduce::BatchClaimsProof>,
    pub v_batch: Option<reduce::BatchClaimsProof>,
}

pub struct AttnBwdAdjointProof {
    pub drms: DrmsNormMatrixProofExt,
    /// The `nq + 2·nkv` projection-leg reveals splitting `grad_normed`.
    pub leg_ats: Vec<E>,
    pub heads: Vec<AttnBwdHeadProof>,
    pub groups: Vec<AttnBwdGroupProof>,
    pub n1_batch: reduce::BatchClaimsProof,
    pub grad_attn_batch: reduce::BatchClaimsProof,
    /// Bytes the REVEAL-based steps of this spine move D→H (d-RMSNorm rows,
    /// d-softmax rows, every `split_sum_n` scalar), MEASURED off the emitted proof.
    pub reveal_bytes: usize,
    /// Bytes the RoPE VJP host provers force across the bus — NOT reveals
    /// (nothing of them enters the proof); a residency cost. See the module doc.
    pub rope_host_bytes: usize,
}

// ---------------------------------------------------------------------------
// The GQA join (mirrors `resident::attn::sound::join_claims` exactly).
// ---------------------------------------------------------------------------

/// Join several claims about the SAME buffer into one. A single claim needs no
/// join (batching it would cost a sum-check and save nothing), so it is passed
/// through — the verifier branches identically on the PUBLIC group size, so the
/// transcript matches.
fn join_claims(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    if claims.len() == 1 {
        return (claims[0].clone(), None);
    }
    let (c, pr) = reduce::batch_claims(p, buf, n_vars, claims, t);
    (c, Some(pr))
}

/// Verifier side of [`join_claims`].
fn verify_join_claims(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: Option<&reduce::BatchClaimsProof>,
) -> Option<EvalClaim<E>> {
    match (claims.len(), proof) {
        (1, None) => Some(claims[0].clone()),
        (n, Some(pr)) if n > 1 => reduce::verify_batch_claims(n_vars, claims, t, pr),
        _ => None,
    }
}

/// Multiply a claim VALUE by `2^k` — the adjoint of a public pow2 rescale (the
/// fp8-cast VJP and the √d affine). Pure claim arithmetic: the point is
/// untouched, both sides compute it from PUBLIC data, and nothing is revealed.
fn unscale(c: &EvalClaim<E>, k: i32) -> EvalClaim<E> {
    EvalClaim { point: c.point.clone(), value: c.value * lift(pow2::<B>(k)) }
}

// ---------------------------------------------------------------------------
// The adjoint spine.
// ---------------------------------------------------------------------------

/// Prove the attention half's BACKWARD adjoint: reduce a `grad_x` claim (plus the
/// four kinds of weight-gradient claim) to a claim on `grad_attn`.
///
/// `grad_attn` is the gradient the half CONSUMED (s × dm) — the buffer this chain
/// lands on. See the module doc for the chain, the direction and the GQA shape.
///
/// **Transcript discipline.** Every RLC goes through
/// [`crate::resident::reduce::batch_claims`], which absorbs all claim points and
/// values BEFORE squeezing the challenge; every `split_sum_n` absorbs its reveals
/// before anything downstream is drawn.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_bwd_adjoint_sound(
    p: &mut GpuPipeline,
    fwd: &AttnBwdFwdActs<'_>,
    bwd: &AttnBwdResident,
    w: &AttnWeightsVirtual<'_>,
    grad_attn: &DeviceResident<B>,
    pubp: &AttnBwdPublic<'_>,
    grad_x_claim: &EvalClaim<E>,
    grad_w: &AttnGradWClaims,
    t: &mut Transcript,
) -> (AttnBwdAdjointClaims, AttnBwdAdjointProof) {
    prove_attn_bwd_adjoint_core(p, fwd, bwd, w, grad_attn, pubp, grad_x_claim, grad_w, false, t)
}

/// [`prove_attn_bwd_adjoint_sound`] with the GQA fan-IN order as a knob.
///
/// PRIVATE ON PURPOSE, and the only reason it exists is the tamper gate. With
/// `fanin_reversed`, the prover reveals each kv group's per-head
/// `grad_k_contribution(ρ)` / `grad_v_contribution(ρ)` in REVERSED head order and
/// proves each head's outer product against the value it itself assigned — a
/// fully self-consistent LYING PROVER whose reveals still sum to the group's
/// gradient, so `split_sum_n`'s sum check passes. The only thing wrong is WHICH
/// head each revealed contribution belongs to, which is exactly the GQA fan-in
/// binding, and it is invisible at `group == 1`. A post-hoc edit of `kd_ats`
/// could NOT test this: those values are absorbed before every later challenge,
/// so editing them merely re-randomises the rest of the proof and it fails for an
/// incidental reason.
#[allow(clippy::too_many_arguments)]
fn prove_attn_bwd_adjoint_core(
    p: &mut GpuPipeline,
    fwd: &AttnBwdFwdActs<'_>,
    bwd: &AttnBwdResident,
    w: &AttnWeightsVirtual<'_>,
    grad_attn: &DeviceResident<B>,
    pubp: &AttnBwdPublic<'_>,
    grad_x_claim: &EvalClaim<E>,
    grad_w: &AttnGradWClaims,
    fanin_reversed: bool,
    t: &mut Transcript,
) -> (AttnBwdAdjointClaims, AttnBwdAdjointProof) {
    let d = pubp.dims;
    let (ns, nm, nd) = (d.n_s_vars, d.n_model_vars, d.n_dim_vars);
    let (nq, nkv, group) = (d.n_q_heads, d.n_kv_heads, d.group());
    assert_eq!(nq % nkv, 0, "GQA: q-heads must be a multiple of kv-groups");
    assert_eq!(pubp.rms.n_col, nm, "the d-RMSNorm row width must be d_model");
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // ---- I5: the `[GRAD-CAP]` reading, BEFORE the first reduction ------------
    //
    // OFF unless `ZKML_GRAD_CAP=1`, reads only, squeezes nothing, absorbs nothing
    // — `grad_cap_does_not_change_the_proof` asserts the transcript is
    // byte-identical across the two arms. Placed here rather than at the call
    // site because these are the buffers the reductions are ABOUT, and a reading
    // taken after they have been folded is a reading of something else.
    //
    // R2: this is the whole of the backward's dynamic-range instrumentation. It
    // matters more here than on the forward, not less — the training forward runs
    // `cast_h_operand` UNGUARDED with `normed_edge: None`, so at real dims the
    // wall arrives as a bare `.expect` three frames down unless something has
    // reported the margin first.
    if crate::grad_trace::enabled() {
        crate::grad_trace::report_dev(p, "attn.bwd", "grad_x", &bwd.grad_x);
        crate::grad_trace::report_dev(p, "attn.bwd", "grad_normed", &bwd.grad_normed);
        crate::grad_trace::report_dev(p, "attn.bwd", "grad_attn", grad_attn);
        for h in 0..nq {
            let hb = &bwd.heads[h];
            let tag = |n: &str| format!("h{h}.{n}");
            for (n, d) in [
                ("grad_av", &hb.grad_av),
                ("grad_p", &hb.grad_p),
                ("grad_scores", &hb.grad_scores),
                ("grad_q_roped", &hb.grad_q_roped),
                ("grad_q_pre", &hb.grad_q_pre),
                ("grad_normed_q", &hb.grad_normed_q),
                ("grad_wq", &hb.grad_wq),
                ("grad_wo", &hb.grad_wo),
                ("grad_k_contribution", &hb.grad_k_contribution),
                ("grad_v_contribution", &hb.grad_v_contribution),
            ] {
                crate::grad_trace::report_dev(p, "attn.bwd", &tag(n), d);
            }
        }
        for g in 0..nkv {
            let kv = &bwd.groups[g];
            let tag = |n: &str| format!("g{g}.{n}");
            for (n, d) in [
                ("grad_k_roped", &kv.grad_k_roped),
                ("grad_k_pre", &kv.grad_k_pre),
                ("grad_v", &kv.grad_v),
                ("grad_wk", &kv.grad_wk),
                ("grad_wv", &kv.grad_wv),
                ("grad_normed_k", &kv.grad_normed_k),
                ("grad_normed_v", &kv.grad_normed_v),
            ] {
                crate::grad_trace::report_dev(p, "attn.bwd", &tag(n), d);
            }
        }
    }

    // ---- 0. grad_x = d-RMSNorm(grad_normed, x) → grad_normed + x -------------
    let (grad_normed_claim, x_claim, drms) =
        reduce::drmsnorm_reduce(p, &bwd.grad_normed, fwd.x, pubp.rms, ns, grad_x_claim, t);

    // ---- 1. grad_normed = Σ legs (nq Q + nkv K + nkv V) ----------------------
    let legs: Vec<&DeviceResident<B>> = (0..nq)
        .map(|h| &bwd.heads[h].grad_normed_q)
        .chain((0..nkv).map(|g| &bwd.groups[g].grad_normed_k))
        .chain((0..nkv).map(|g| &bwd.groups[g].grad_normed_v))
        .collect();
    let (leg_claims, leg_ats) = reduce::split_sum_n(p, &legs, ns, nm, &grad_normed_claim, t);

    // ---- 2. per-leg VIRTUAL projection backward (fp8-cast VJP = the pow2) ----
    let mut bt_wq = Vec::with_capacity(nq);
    let mut gqp_proj = Vec::with_capacity(nq);
    let mut wq_views = Vec::with_capacity(nq);
    for h in 0..nq {
        let (gqp, wq_c, pr) = reduce::matmul_reduce_bt(
            p,
            &bwd.heads[h].grad_q_pre,
            &w.wq[h],
            ns,
            nd,
            nm,
            &unscale(&leg_claims[h], pubp.s_wq),
            t,
        );
        gqp_proj.push(gqp);
        wq_views.push(wq_c);
        bt_wq.push(pr);
    }
    let (mut bt_wk, mut bt_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_proj, mut gv_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut wk_views, mut wv_views) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (gkp, wk_c, prk) = reduce::matmul_reduce_bt(
            p,
            &bwd.groups[g].grad_k_pre,
            &w.wk[g],
            ns,
            nd,
            nm,
            &unscale(&leg_claims[nq + g], pubp.s_wk),
            t,
        );
        let (gv, wv_c, prv) = reduce::matmul_reduce_bt(
            p,
            &bwd.groups[g].grad_v,
            &w.wv[g],
            ns,
            nd,
            nm,
            &unscale(&leg_claims[nq + nkv + g], pubp.s_wv),
            t,
        );
        gkp_proj.push(gkp);
        gv_proj.push(gv);
        wk_views.push(wk_c);
        wv_views.push(wv_c);
        bt_wk.push(prk);
        bt_wv.push(prv);
    }

    // ---- 3. DISCHARGE the four kinds of weight-gradient claim ---------------
    // T12: the three `n1_op` legs carry the operand's `2^-s_a_n1` in the WITNESS
    // (`resident_attn_block_backward_faithful`), so their claims are scaled back
    // up before `outer_reduce`, which argues the CODE product. `grad_Wo` is not.
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, pubp.s_a_n1);
    let mut n1_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq + 2 * nkv);
    let mut grad_attn_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nq);
    let (mut wg_wo, mut wg_wq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut av_claims, mut gqp_wg) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (av_c, ga_wo, pr_o) =
            reduce::outer_reduce(p, &bwd.heads[h].av_norm, grad_attn, ns, nd, nm, &grad_w.wo[h], t);
        let (n1_c, gqp, pr_q) =
            reduce::outer_reduce(p, fwd.n1, &bwd.heads[h].grad_q_pre, ns, nm, nd, &un(&grad_w.wq[h]), t);
        av_claims.push(av_c);
        grad_attn_claims.push(ga_wo);
        n1_claims.push(n1_c);
        gqp_wg.push(gqp);
        wg_wo.push(pr_o);
        wg_wq.push(pr_q);
    }
    let (mut wg_wk, mut wg_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_wg, mut gv_wg) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (n1_k, gkp, pr_k) =
            reduce::outer_reduce(p, fwd.n1, &bwd.groups[g].grad_k_pre, ns, nm, nd, &un(&grad_w.wk[g]), t);
        let (n1_v, gv, pr_v) =
            reduce::outer_reduce(p, fwd.n1, &bwd.groups[g].grad_v, ns, nm, nd, &un(&grad_w.wv[g]), t);
        n1_claims.push(n1_k);
        n1_claims.push(n1_v);
        gkp_wg.push(gkp);
        gv_wg.push(gv);
        wg_wk.push(pr_k);
        wg_wv.push(pr_v);
    }

    // ---- 4. reconcile: each projection adjoint now carries two claims --------
    let mut gqp_batch = Vec::with_capacity(nq);
    let mut gqp_claim = Vec::with_capacity(nq);
    for h in 0..nq {
        let (c, pr) = reduce::batch_claims(
            p,
            &bwd.heads[h].grad_q_pre,
            ns + nd,
            &[gqp_wg[h].clone(), gqp_proj[h].clone()],
            t,
        );
        gqp_claim.push(c);
        gqp_batch.push(pr);
    }
    let (mut gkp_batch, mut gv_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_claim, mut gv_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (ck, prk) = reduce::batch_claims(
            p,
            &bwd.groups[g].grad_k_pre,
            ns + nd,
            &[gkp_wg[g].clone(), gkp_proj[g].clone()],
            t,
        );
        let (cv, prv) = reduce::batch_claims(
            p,
            &bwd.groups[g].grad_v,
            ns + nd,
            &[gv_wg[g].clone(), gv_proj[g].clone()],
            t,
        );
        gkp_claim.push(ck);
        gv_claim.push(cv);
        gkp_batch.push(prk);
        gv_batch.push(prv);
    }

    // ---- 5. the RoPE VJP (host prover; see the cost note) -------------------
    let mut rope_host_bytes = 0usize;
    let mut q_rope_bwd = Vec::with_capacity(nq);
    let mut gqr_claim = Vec::with_capacity(nq);
    for h in 0..nq {
        let m = Matrix::new(p.materialize(&bwd.heads[h].grad_q_roped), ns, nd);
        rope_host_bytes += m.evals.len() * BASE_ELEM_BYTES;
        let (c, pr) = prove_attn_rope_backward_ext(&m, pubp.rope_c, pubp.rope_s, &gqp_claim[h], t);
        gqr_claim.push(c);
        q_rope_bwd.push(pr);
    }
    let mut k_rope_bwd = Vec::with_capacity(nkv);
    let mut gkr_claim = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let m = Matrix::new(p.materialize(&bwd.groups[g].grad_k_roped), ns, nd);
        rope_host_bytes += m.evals.len() * BASE_ELEM_BYTES;
        let (c, pr) = prove_attn_rope_backward_ext(&m, pubp.rope_c, pubp.rope_s, &gkp_claim[g], t);
        gkr_claim.push(c);
        k_rope_bwd.push(pr);
    }

    // ---- 6. grad_Q_roped_h = grad_scores_h·K_g -------------------------------
    let mut k_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut v_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut qk_mm = Vec::with_capacity(nq);
    let mut gs1 = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (gs, k_c, pr) =
            reduce::matmul_reduce(p, &bwd.heads[h].grad_scores, &fwd.k[g], ns, ns, nd, &gqr_claim[h], t);
        gs1.push(gs);
        k_from_h[g].push(k_c);
        qk_mm.push(pr);
    }

    // ---- 7. the GQA fan-IN: grad_K_roped_g = Σ_{h∈g} grad_k_contribution_h ---
    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut kd_ats_per_g: Vec<Vec<E>> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let mut hs: Vec<usize> = heads_of(g).collect();
        if fanin_reversed {
            hs.reverse(); // TAMPER SEAM — see `prove_attn_bwd_adjoint_core`.
        }
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| &bwd.heads[h].grad_k_contribution).collect();
        let (cs, ats) = reduce::split_sum_n(p, &terms, ns, nd, &gkr_claim[g], t);
        for (i, &h) in hs.iter().enumerate() {
            kd_contrib[h] = Some(cs[i].clone());
        }
        kd_ats_per_g.push(ats);
    }

    // ---- 8. grad_k_contribution_h = grad_scores_hᵀ·Q_h -----------------------
    let mut kd_outer = Vec::with_capacity(nq);
    let mut gs2 = Vec::with_capacity(nq);
    let mut q_claims = Vec::with_capacity(nq);
    for h in 0..nq {
        let (gs, q_c, pr) = reduce::outer_reduce(
            p,
            &bwd.heads[h].grad_scores,
            &fwd.q[h],
            ns,
            ns,
            nd,
            kd_contrib[h].as_ref().expect("every q-head is in exactly one kv group"),
            t,
        );
        gs2.push(gs);
        q_claims.push(q_c);
        kd_outer.push(pr);
    }

    // ---- 9. batch grad_scores, undo the √d affine, d-softmax ----------------
    let (mut gs_batch, mut dsoftmax_pr) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut gp_claim, mut p1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (gs, pr) = reduce::batch_claims(
            p,
            &bwd.heads[h].grad_scores,
            2 * ns,
            &[gs1[h].clone(), gs2[h].clone()],
            t,
        );
        let (gp, p_c, ds) = reduce::dsoftmax_reduce(
            p,
            &fwd.p[h],
            &bwd.heads[h].grad_p,
            ns,
            ns,
            &unscale(&gs, pubp.half as i32),
            t,
        );
        gs_batch.push(pr);
        dsoftmax_pr.push(ds);
        gp_claim.push(gp);
        p1.push(p_c);
    }

    // ---- 10. grad_P_h = grad_av_h·V_gᵀ --------------------------------------
    let (mut bt_v, mut gav1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let g = h / group;
        let (gav, v_c, pr) =
            reduce::matmul_reduce_bt(p, &bwd.heads[h].grad_av, &fwd.v[g], ns, nd, ns, &gp_claim[h], t);
        gav1.push(gav);
        v_from_h[g].push(v_c);
        bt_v.push(pr);
    }

    // ---- 11. the GQA fan-IN for V: grad_V_g = Σ_{h∈g} grad_v_contribution_h --
    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut vd_ats_per_g: Vec<Vec<E>> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let mut hs: Vec<usize> = heads_of(g).collect();
        if fanin_reversed {
            hs.reverse(); // TAMPER SEAM — see `prove_attn_bwd_adjoint_core`.
        }
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| &bwd.heads[h].grad_v_contribution).collect();
        let (cs, ats) = reduce::split_sum_n(p, &terms, ns, nd, &gv_claim[g], t);
        for (i, &h) in hs.iter().enumerate() {
            vd_contrib[h] = Some(cs[i].clone());
        }
        vd_ats_per_g.push(ats);
    }

    // ---- 12. grad_v_contribution_h = P_hᵀ·grad_av_h -------------------------
    let (mut vd_outer, mut gav2, mut p2) =
        (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (p_c, gav, pr) = reduce::outer_reduce(
            p,
            &fwd.p[h],
            &bwd.heads[h].grad_av,
            ns,
            ns,
            nd,
            vd_contrib[h].as_ref().expect("every q-head is in exactly one kv group"),
            t,
        );
        p2.push(p_c);
        gav2.push(gav);
        vd_outer.push(pr);
    }

    // ---- 13. batch grad_av, undo the Wo fp8 rescale, O-projection backward ---
    let (mut gav_batch, mut bt_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let mut wo_views = Vec::with_capacity(nq);
    for h in 0..nq {
        let (gav, pr) = reduce::batch_claims(
            p,
            &bwd.heads[h].grad_av,
            ns + nd,
            &[gav1[h].clone(), gav2[h].clone()],
            t,
        );
        let (ga_av, wo_c, pr_o) =
            reduce::matmul_reduce_bt(p, grad_attn, &w.wo[h], ns, nm, nd, &unscale(&gav, pubp.s_wo), t);
        gav_batch.push(pr);
        grad_attn_claims.push(ga_av);
        wo_views.push(wo_c);
        bt_wo.push(pr_o);
    }

    // ---- 14. close the diamond: av_norm = P_h·V_g ---------------------------
    let mut av_mm = Vec::with_capacity(nq);
    let mut p3 = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (p_c, v_c, pr) =
            reduce::matmul_reduce(p, &fwd.p[h], &fwd.v[g], ns, ns, nd, &av_claims[h], t);
        p3.push(p_c);
        v_from_h[g].push(v_c);
        av_mm.push(pr);
    }

    // ---- 15. batch the three P claims per head ------------------------------
    let (mut p_batch, mut p_anchor) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = reduce::batch_claims(
            p,
            &fwd.p[h],
            2 * ns,
            &[p1[h].clone(), p2[h].clone(), p3[h].clone()],
            t,
        );
        p_anchor.push(c);
        p_batch.push(pr);
    }

    // ---- 16. the GQA joins on K and V (mirrors the forward half) ------------
    let (mut k_batch, mut v_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut k_claims, mut v_claims) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (kc, kb) = join_claims(p, &fwd.k[g], ns + nd, &k_from_h[g], t);
        let (vc, vb) = join_claims(p, &fwd.v[g], ns + nd, &v_from_h[g], t);
        k_claims.push(kc);
        v_claims.push(vc);
        k_batch.push(kb);
        v_batch.push(vb);
    }

    // ---- 17/18. the two shared anchors --------------------------------------
    let (n1_claim, n1_batch) = reduce::batch_claims(p, fwd.n1, ns + nm, &n1_claims, t);
    let (grad_attn_claim, grad_attn_batch) =
        reduce::batch_claims(p, grad_attn, ns + nm, &grad_attn_claims, t);

    // MEASURED off the emitted proof, never copied from a projection.
    let mut reveal_bytes = drms_reveal_bytes(&drms) + leg_ats.len() * EXT_ELEM_BYTES;
    for ds in &dsoftmax_pr {
        reveal_bytes += ds.dot.len() * BASE_ELEM_BYTES + EXT_ELEM_BYTES; // rows + t1
    }
    for g in 0..nkv {
        reveal_bytes += (kd_ats_per_g[g].len() + vd_ats_per_g[g].len()) * EXT_ELEM_BYTES;
    }

    // Assemble the per-head / per-group proofs by DRAINING the staging vectors,
    // so every piece is moved exactly once and a missing one is a compile error.
    let (mut i_bt_wq, mut i_wg_wo, mut i_wg_wq) =
        (bt_wq.into_iter(), wg_wo.into_iter(), wg_wq.into_iter());
    let (mut i_gqp_b, mut i_qrope, mut i_qk) =
        (gqp_batch.into_iter(), q_rope_bwd.into_iter(), qk_mm.into_iter());
    let (mut i_kd, mut i_gs_b, mut i_ds) =
        (kd_outer.into_iter(), gs_batch.into_iter(), dsoftmax_pr.into_iter());
    let (mut i_bt_v, mut i_vd, mut i_gav_b) =
        (bt_v.into_iter(), vd_outer.into_iter(), gav_batch.into_iter());
    let (mut i_bt_wo, mut i_av_mm, mut i_p_b) =
        (bt_wo.into_iter(), av_mm.into_iter(), p_batch.into_iter());
    let mut heads = Vec::with_capacity(nq);
    for _ in 0..nq {
        heads.push(AttnBwdHeadProof {
            bt_wq: i_bt_wq.next().expect("one per q-head"),
            wg_wo: i_wg_wo.next().expect("one per q-head"),
            wg_wq: i_wg_wq.next().expect("one per q-head"),
            gqp_batch: i_gqp_b.next().expect("one per q-head"),
            q_rope_bwd: i_qrope.next().expect("one per q-head"),
            qk_mm: i_qk.next().expect("one per q-head"),
            kd_outer: i_kd.next().expect("one per q-head"),
            gs_batch: i_gs_b.next().expect("one per q-head"),
            dsoftmax: i_ds.next().expect("one per q-head"),
            bt_v: i_bt_v.next().expect("one per q-head"),
            vd_outer: i_vd.next().expect("one per q-head"),
            gav_batch: i_gav_b.next().expect("one per q-head"),
            bt_wo: i_bt_wo.next().expect("one per q-head"),
            av_mm: i_av_mm.next().expect("one per q-head"),
            p_batch: i_p_b.next().expect("one per q-head"),
        });
    }
    let (mut i_bt_wk, mut i_bt_wv, mut i_wg_wk, mut i_wg_wv) =
        (bt_wk.into_iter(), bt_wv.into_iter(), wg_wk.into_iter(), wg_wv.into_iter());
    let (mut i_gkp_b, mut i_gv_b, mut i_krope) =
        (gkp_batch.into_iter(), gv_batch.into_iter(), k_rope_bwd.into_iter());
    let (mut i_kd_ats, mut i_vd_ats) = (kd_ats_per_g.into_iter(), vd_ats_per_g.into_iter());
    let (mut i_kb, mut i_vb) = (k_batch.into_iter(), v_batch.into_iter());
    let mut groups = Vec::with_capacity(nkv);
    for _ in 0..nkv {
        groups.push(AttnBwdGroupProof {
            bt_wk: i_bt_wk.next().expect("one per kv group"),
            bt_wv: i_bt_wv.next().expect("one per kv group"),
            wg_wk: i_wg_wk.next().expect("one per kv group"),
            wg_wv: i_wg_wv.next().expect("one per kv group"),
            gkp_batch: i_gkp_b.next().expect("one per kv group"),
            gv_batch: i_gv_b.next().expect("one per kv group"),
            k_rope_bwd: i_krope.next().expect("one per kv group"),
            kd_ats: i_kd_ats.next().expect("one per kv group"),
            vd_ats: i_vd_ats.next().expect("one per kv group"),
            k_batch: i_kb.next().expect("one per kv group"),
            v_batch: i_vb.next().expect("one per kv group"),
        });
    }

    (
        AttnBwdAdjointClaims {
            grad_attn: grad_attn_claim,
            x: x_claim,
            n1: n1_claim,
            q: q_claims,
            p: p_anchor,
            k: k_claims,
            v: v_claims,
            wq: wq_views,
            wo: wo_views,
            wk: wk_views,
            wv: wv_views,
        },
        AttnBwdAdjointProof {
            drms,
            leg_ats,
            heads,
            groups,
            n1_batch,
            grad_attn_batch,
            reveal_bytes,
            rope_host_bytes,
        },
    )
}

/// The d-RMSNorm's reveal volume, read off the emitted host proof struct.
fn drms_reveal_bytes(d: &DrmsNormMatrixProofExt) -> usize {
    d.sum_sq.len() * 8
        + d.r_magnitude.len() * 8
        + d.dot.len() * 8
        + EXT_ELEM_BYTES // t1
}

/// Verifier for [`prove_attn_bwd_adjoint_sound`]. Every step whose host proof
/// struct exists is checked by the HOST verifier verbatim; the composition adds
/// no new soundness surface.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_bwd_adjoint_sound(
    pubp: &AttnBwdPublic<'_>,
    grad_x_claim: &EvalClaim<E>,
    grad_w: &AttnGradWClaims,
    t: &mut Transcript,
    proof: &AttnBwdAdjointProof,
) -> Option<AttnBwdAdjointClaims> {
    let d = pubp.dims;
    let (ns, nm, nd) = (d.n_s_vars, d.n_model_vars, d.n_dim_vars);
    let (nq, nkv) = (d.n_q_heads, d.n_kv_heads);
    // The verifier must not PANIC on any input, including hostile public params.
    if nkv == 0 || nq == 0 || nq % nkv != 0 || pubp.rms.n_col != nm {
        return None;
    }
    let group = nq / nkv;
    if proof.heads.len() != nq
        || proof.groups.len() != nkv
        || proof.leg_ats.len() != nq + 2 * nkv
        || grad_w.wq.len() != nq
        || grad_w.wo.len() != nq
        || grad_w.wk.len() != nkv
        || grad_w.wv.len() != nkv
        || pubp.rope_c.len() != (1usize << (ns + nd))
        || pubp.rope_s.len() != (1usize << (ns + nd))
    {
        return None;
    }
    for gp in &proof.groups {
        if gp.kd_ats.len() != group || gp.vd_ats.len() != group {
            return None;
        }
    }
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    let (grad_normed_claim, x_claim) =
        reduce::verify_drmsnorm_reduce(pubp.rms, ns, grad_x_claim, t, &proof.drms)?;
    let leg_claims = reduce::verify_split_sum_n(&grad_normed_claim, &proof.leg_ats, t)?;

    let mut gqp_proj = Vec::with_capacity(nq);
    let mut wq_views = Vec::with_capacity(nq);
    for h in 0..nq {
        let (gqp, wq_c) = reduce::verify_matmul_reduce_bt(
            ns,
            nd,
            nm,
            &unscale(&leg_claims[h], pubp.s_wq),
            t,
            &proof.heads[h].bt_wq,
        )?;
        gqp_proj.push(gqp);
        wq_views.push(wq_c);
    }
    let (mut gkp_proj, mut gv_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut wk_views, mut wv_views) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (gkp, wk_c) = reduce::verify_matmul_reduce_bt(
            ns,
            nd,
            nm,
            &unscale(&leg_claims[nq + g], pubp.s_wk),
            t,
            &proof.groups[g].bt_wk,
        )?;
        let (gv, wv_c) = reduce::verify_matmul_reduce_bt(
            ns,
            nd,
            nm,
            &unscale(&leg_claims[nq + nkv + g], pubp.s_wv),
            t,
            &proof.groups[g].bt_wv,
        )?;
        gkp_proj.push(gkp);
        gv_proj.push(gv);
        wk_views.push(wk_c);
        wv_views.push(wv_c);
    }

    let mut n1_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq + 2 * nkv);
    let mut grad_attn_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nq);
    // T12, verifier side (mirrors the prover's `un` exactly).
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, pubp.s_a_n1);
    let (mut av_claims, mut gqp_wg) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (av_c, ga_wo) =
            reduce::verify_outer_reduce(ns, nd, nm, &grad_w.wo[h], t, &proof.heads[h].wg_wo)?;
        let (n1_c, gqp) =
            reduce::verify_outer_reduce(ns, nm, nd, &un(&grad_w.wq[h]), t, &proof.heads[h].wg_wq)?;
        av_claims.push(av_c);
        grad_attn_claims.push(ga_wo);
        n1_claims.push(n1_c);
        gqp_wg.push(gqp);
    }
    let (mut gkp_wg, mut gv_wg) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (n1_k, gkp) =
            reduce::verify_outer_reduce(ns, nm, nd, &un(&grad_w.wk[g]), t, &proof.groups[g].wg_wk)?;
        let (n1_v, gv) =
            reduce::verify_outer_reduce(ns, nm, nd, &un(&grad_w.wv[g]), t, &proof.groups[g].wg_wv)?;
        n1_claims.push(n1_k);
        n1_claims.push(n1_v);
        gkp_wg.push(gkp);
        gv_wg.push(gv);
    }

    let mut gqp_claim = Vec::with_capacity(nq);
    for h in 0..nq {
        gqp_claim.push(reduce::verify_batch_claims(
            ns + nd,
            &[gqp_wg[h].clone(), gqp_proj[h].clone()],
            t,
            &proof.heads[h].gqp_batch,
        )?);
    }
    let (mut gkp_claim, mut gv_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        gkp_claim.push(reduce::verify_batch_claims(
            ns + nd,
            &[gkp_wg[g].clone(), gkp_proj[g].clone()],
            t,
            &proof.groups[g].gkp_batch,
        )?);
        gv_claim.push(reduce::verify_batch_claims(
            ns + nd,
            &[gv_wg[g].clone(), gv_proj[g].clone()],
            t,
            &proof.groups[g].gv_batch,
        )?);
    }

    let mut gqr_claim = Vec::with_capacity(nq);
    for h in 0..nq {
        gqr_claim.push(verify_attn_rope_backward_ext(
            ns + nd,
            pubp.rope_c,
            pubp.rope_s,
            &gqp_claim[h],
            t,
            &proof.heads[h].q_rope_bwd,
        )?);
    }
    let mut gkr_claim = Vec::with_capacity(nkv);
    for g in 0..nkv {
        gkr_claim.push(verify_attn_rope_backward_ext(
            ns + nd,
            pubp.rope_c,
            pubp.rope_s,
            &gkp_claim[g],
            t,
            &proof.groups[g].k_rope_bwd,
        )?);
    }

    let mut k_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut v_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut gs1 = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (gs, k_c) =
            reduce::verify_matmul_reduce(ns, ns, nd, &gqr_claim[h], t, &proof.heads[h].qk_mm)?;
        gs1.push(gs);
        k_from_h[g].push(k_c);
    }

    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let cs = reduce::verify_split_sum_n(&gkr_claim[g], &proof.groups[g].kd_ats, t)?;
        for (i, h) in heads_of(g).enumerate() {
            kd_contrib[h] = Some(cs[i].clone());
        }
    }

    let (mut gs2, mut q_claims) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (gs, q_c) = reduce::verify_outer_reduce(
            ns,
            ns,
            nd,
            kd_contrib[h].as_ref()?,
            t,
            &proof.heads[h].kd_outer,
        )?;
        gs2.push(gs);
        q_claims.push(q_c);
    }

    let (mut gp_claim, mut p1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let gs = reduce::verify_batch_claims(
            2 * ns,
            &[gs1[h].clone(), gs2[h].clone()],
            t,
            &proof.heads[h].gs_batch,
        )?;
        let (gp, p_c) = reduce::verify_dsoftmax_reduce(
            ns,
            ns,
            &unscale(&gs, pubp.half as i32),
            t,
            &proof.heads[h].dsoftmax,
        )?;
        gp_claim.push(gp);
        p1.push(p_c);
    }

    let mut gav1 = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (gav, v_c) =
            reduce::verify_matmul_reduce_bt(ns, nd, ns, &gp_claim[h], t, &proof.heads[h].bt_v)?;
        gav1.push(gav);
        v_from_h[g].push(v_c);
    }

    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let cs = reduce::verify_split_sum_n(&gv_claim[g], &proof.groups[g].vd_ats, t)?;
        for (i, h) in heads_of(g).enumerate() {
            vd_contrib[h] = Some(cs[i].clone());
        }
    }

    let (mut gav2, mut p2) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (p_c, gav) = reduce::verify_outer_reduce(
            ns,
            ns,
            nd,
            vd_contrib[h].as_ref()?,
            t,
            &proof.heads[h].vd_outer,
        )?;
        p2.push(p_c);
        gav2.push(gav);
    }

    let mut wo_views = Vec::with_capacity(nq);
    for h in 0..nq {
        let gav = reduce::verify_batch_claims(
            ns + nd,
            &[gav1[h].clone(), gav2[h].clone()],
            t,
            &proof.heads[h].gav_batch,
        )?;
        let (ga_av, wo_c) = reduce::verify_matmul_reduce_bt(
            ns,
            nm,
            nd,
            &unscale(&gav, pubp.s_wo),
            t,
            &proof.heads[h].bt_wo,
        )?;
        grad_attn_claims.push(ga_av);
        wo_views.push(wo_c);
    }

    let mut p3 = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (p_c, v_c) =
            reduce::verify_matmul_reduce(ns, ns, nd, &av_claims[h], t, &proof.heads[h].av_mm)?;
        p3.push(p_c);
        v_from_h[g].push(v_c);
    }

    let mut p_anchor = Vec::with_capacity(nq);
    for h in 0..nq {
        p_anchor.push(reduce::verify_batch_claims(
            2 * ns,
            &[p1[h].clone(), p2[h].clone(), p3[h].clone()],
            t,
            &proof.heads[h].p_batch,
        )?);
    }

    let (mut k_claims, mut v_claims) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        k_claims
            .push(verify_join_claims(ns + nd, &k_from_h[g], t, proof.groups[g].k_batch.as_ref())?);
        v_claims
            .push(verify_join_claims(ns + nd, &v_from_h[g], t, proof.groups[g].v_batch.as_ref())?);
    }

    let n1_claim = reduce::verify_batch_claims(ns + nm, &n1_claims, t, &proof.n1_batch)?;
    let grad_attn_claim =
        reduce::verify_batch_claims(ns + nm, &grad_attn_claims, t, &proof.grad_attn_batch)?;

    Some(AttnBwdAdjointClaims {
        grad_attn: grad_attn_claim,
        x: x_claim,
        n1: n1_claim,
        q: q_claims,
        p: p_anchor,
        k: k_claims,
        v: v_claims,
        wq: wq_views,
        wo: wo_views,
        wk: wk_views,
        wv: wv_views,
    })
}

// ---------------------------------------------------------------------------
// The WEIGHT side — 2·nq + 2·nkv masters closed commit-nothing (T8's shape).
//
// COMMIT-NOTHING (§4.1): only the fp32 masters are committed. The fp8 shadows
// the matmuls multiply by are never committed and never opened; every view of
// them is discharged by ONE point-independent cast reveal per master per step
// (#19). Copying the inference port here (a commitment per fp8 weight) would
// re-pay ~89 % of an inference-sized cost on EVERY optimizer step.
//
// WHY `sgd_reduce` ONLY BINDS ONCE BOTH HALVES ARE PRESENT. `verify_sgd_update_ext`
// is a total affine rearrangement of one free scalar. It is this unit that makes
// it mean something, in two independent ways: the revealed `grad_W(ρ)` is
// discharged by the spine's `outer_reduce` against the real activations, AND the
// master claim it induces is checked against a COMMITMENT.
// ---------------------------------------------------------------------------

/// One attention weight on the TRAINING path (the twin of
/// [`crate::resident::mlp::sound::MlpMasterWeight`]).
pub struct AttnMasterWeight<'a> {
    /// The fp32 MASTER: wide field values, exact dyadics at [`AttnMasters::frac`].
    /// The only committed weight object of a step. Host-side by necessity, not by
    /// omission: the tie REVEALS every element, so the master crosses the bus
    /// whatever the prover does.
    pub wide: &'a [B],
    /// The fp8 SHADOW (`wide` rounded) — the matrix the matmuls multiply by.
    pub fp8: &'a [Fp8],
    /// Ligero prover state of `wide`.
    pub prover: &'a LigeroProverState<B>,
    /// fp8-view claims raised OUTSIDE this unit on the SAME transcript before it
    /// was entered — the FORWARD chain's projection matmuls. They join the fused
    /// tie, so ONE reveal discharges every view of the shadow.
    pub fwd_views: &'a [EvalClaim<E>],
}

/// Every attention master of a layer plus the public optimizer parameters.
pub struct AttnMasters<'a> {
    /// Per q-head.
    pub wq: &'a [AttnMasterWeight<'a>],
    pub wo: &'a [AttnMasterWeight<'a>],
    /// Per kv-group.
    pub wk: &'a [AttnMasterWeight<'a>],
    pub wv: &'a [AttnMasterWeight<'a>],
    /// Shared frac of the `wide` masters (a public proof parameter).
    pub frac: u32,
    /// The public learning rate.
    pub lr: B,
}

/// Commitments only — the verifier's view of [`AttnMasters`].
pub struct AttnMasterCommitments<'a> {
    pub wq: &'a [LigeroCommitment],
    pub wo: &'a [LigeroCommitment],
    pub wk: &'a [LigeroCommitment],
    pub wv: &'a [LigeroCommitment],
}

/// The verifier's view of the FORWARD chain's fp8 weight views, per weight. The
/// verifier re-derives these from its own replay of the forward chain, NEVER from
/// the proof.
pub struct AttnFwdViews<'a> {
    pub wq: &'a [&'a [EvalClaim<E>]],
    pub wo: &'a [&'a [EvalClaim<E>]],
    pub wk: &'a [&'a [EvalClaim<E>]],
    pub wv: &'a [&'a [EvalClaim<E>]],
}

/// The POST-UPDATE weight claims that drive a proven optimizer step. In T14 their
/// points are squeezed from the step's transcript (the D1 fix); here, as in the
/// host unit tests, the caller supplies them.
#[derive(Clone)]
pub struct AttnWPrimeClaims {
    pub wq: Vec<EvalClaim<E>>,
    pub wo: Vec<EvalClaim<E>>,
    pub wk: Vec<EvalClaim<E>>,
    pub wv: Vec<EvalClaim<E>>,
}

/// Everything [`prove_attn_bwd_sgd_sound`] emits.
pub struct AttnBwdSgdClaims {
    pub adjoint: AttnBwdAdjointClaims,
    /// Per weight, the master claims the caller's ONE commitment must open at:
    /// the fused tie's post-reveal point ρ, then the SGD split's point.
    pub master_wq: Vec<Vec<EvalClaim<E>>>,
    pub master_wo: Vec<Vec<EvalClaim<E>>>,
    pub master_wk: Vec<Vec<EvalClaim<E>>>,
    pub master_wv: Vec<Vec<EvalClaim<E>>>,
}

pub struct AttnBwdSgdProof {
    /// SGD splits (prover order: per head Wo then Wq, then per group Wk then Wv).
    pub sgd_wq: Vec<SgdUpdateProofExt>,
    pub sgd_wo: Vec<SgdUpdateProofExt>,
    pub sgd_wk: Vec<SgdUpdateProofExt>,
    pub sgd_wv: Vec<SgdUpdateProofExt>,
    pub adjoint: AttnBwdAdjointProof,
    pub cast_wq: Vec<crate::cast::ChainedMultiDischarge<Fp8>>,
    pub cast_wo: Vec<crate::cast::ChainedMultiDischarge<Fp8>>,
    pub cast_wk: Vec<crate::cast::ChainedMultiDischarge<Fp8>>,
    pub cast_wv: Vec<crate::cast::ChainedMultiDischarge<Fp8>>,
    /// One Ligero opening per master claim, in list order.
    pub open_wq: Vec<Vec<LigeroProofExt>>,
    pub open_wo: Vec<Vec<LigeroProofExt>>,
    pub open_wk: Vec<Vec<LigeroProofExt>>,
    pub open_wv: Vec<Vec<LigeroProofExt>>,
    /// The fused ties' reveal volume, MEASURED off the emitted reveals.
    pub master_tie_bytes: usize,
    /// Every byte this unit's reveal-based steps move D→H.
    pub reveal_bytes: usize,
}

/// Reveal bytes of one cast discharge, read off what was actually emitted.
fn tie_reveal_bytes(d: &crate::cast::ChainedMultiDischarge<Fp8>) -> usize {
    match d {
        crate::cast::ChainedMultiDischarge::Reveal(p) => {
            p.revealed.len() * cast_proof_bytes_per_elem()
        }
        // A committed LogUp reveals nothing (its cost is columns, not bytes) —
        // see T2's DECISION: it would ADD ~12 s/step of commitment at 1B.
        crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
    }
}

/// The multi-claim cast returns ONE in-claim replicated to the out-claim arity
/// (every view is discharged at the same post-reveal ρ), so the master list would
/// otherwise carry the same point once per view and open it once per view.
/// Collapse claims bit-identical to one already in the list — prover and verifier
/// apply this identically, and it can only ever drop a duplicate.
fn dedupe_claims(v: &mut Vec<EvalClaim<E>>) {
    let mut out: Vec<EvalClaim<E>> = Vec::with_capacity(v.len());
    for c in v.drain(..) {
        if !out.iter().any(|o| o.point == c.point && o.value == c.value) {
            out.push(c);
        }
    }
    *v = out;
}

/// Prove one attention half's BACKWARD + SGD step: `2·nq + 2·nkv` `W'` claims in,
/// the same number of master claim LISTS out, with the adjoint spine in between.
///
/// Order (the host's, `prove_attn_faithful_gqa_bwd_sgd_ext`): the SGD splits
/// first, then the adjoint chain that discharges their gradient claims, then the
/// fused master ties, then the openings.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_bwd_sgd_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    fwd: &AttnBwdFwdActs<'_>,
    bwd: &AttnBwdResident,
    w: &AttnWeightsVirtual<'_>,
    grad_attn: &DeviceResident<B>,
    pubp: &AttnBwdPublic<'_>,
    masters: &AttnMasters<'_>,
    grad_x_claim: &EvalClaim<E>,
    wprime: &AttnWPrimeClaims,
    t: &mut Transcript,
) -> (AttnBwdSgdClaims, AttnBwdSgdProof) {
    let d = pubp.dims;
    let (nm, nd) = (d.n_model_vars, d.n_dim_vars);
    let (nq, nkv) = (d.n_q_heads, d.n_kv_heads);

    // 1. The SGD splits. Each yields a master claim at the W' point and a
    //    gradient claim that is VACUOUS until the spine discharges it.
    let (mut sgd_wq, mut sgd_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut m_wq_sgd, mut m_wo_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut gw_q, mut gw_o) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (m_o, g_o, pr_o) =
            reduce::sgd_reduce(p, &bwd.heads[h].grad_wo, masters.lr, nd, nm, &wprime.wo[h], t);
        let (m_q, g_q, pr_q) =
            reduce::sgd_reduce(p, &bwd.heads[h].grad_wq, masters.lr, nm, nd, &wprime.wq[h], t);
        m_wo_sgd.push(m_o);
        gw_o.push(g_o);
        sgd_wo.push(pr_o);
        m_wq_sgd.push(m_q);
        gw_q.push(g_q);
        sgd_wq.push(pr_q);
    }
    let (mut sgd_wk, mut sgd_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (m_k, g_k, pr_k) =
            reduce::sgd_reduce(p, &bwd.groups[g].grad_wk, masters.lr, nm, nd, &wprime.wk[g], t);
        let (m_v, g_v, pr_v) =
            reduce::sgd_reduce(p, &bwd.groups[g].grad_wv, masters.lr, nm, nd, &wprime.wv[g], t);
        m_wk_sgd.push(m_k);
        gw_k.push(g_k);
        sgd_wk.push(pr_k);
        m_wv_sgd.push(m_v);
        gw_v.push(g_v);
        sgd_wv.push(pr_v);
    }

    // 2. The adjoint spine, driven by those gradient claims.
    let grad_w = AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
    let (adjoint, adj_proof) =
        prove_attn_bwd_adjoint_sound(p, fwd, bwd, w, grad_attn, pubp, grad_x_claim, &grad_w, t);

    // 3. The FUSED master ties (#19), routed through the `maybe_logup` seam —
    //    which DECLINES every real master cast (floating output exponents; T2's
    //    DECISION). The returned claims are bit-identical either way.
    let tie = |m: &AttnMasterWeight<'_>, bwd_view: &EvalClaim<E>, t_: &mut Transcript| {
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + m.fwd_views.len());
        views.push(bwd_view.clone());
        views.extend(m.fwd_views.iter().cloned());
        crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
            m.wide,
            m.fp8,
            nm + nd,
            masters.frac,
            &views,
            t_,
        )
    };
    let (mut master_wq, mut master_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut cast_wq, mut cast_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (mut lq, cq) = tie(&masters.wq[h], &adjoint.wq[h], t);
        let (mut lo, co) = tie(&masters.wo[h], &adjoint.wo[h], t);
        dedupe_claims(&mut lq);
        dedupe_claims(&mut lo);
        lq.push(m_wq_sgd[h].clone());
        lo.push(m_wo_sgd[h].clone());
        master_wq.push(lq);
        master_wo.push(lo);
        cast_wq.push(cq);
        cast_wo.push(co);
    }
    let (mut master_wk, mut master_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut cast_wk, mut cast_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (mut lk, ck) = tie(&masters.wk[g], &adjoint.wk[g], t);
        let (mut lv, cv) = tie(&masters.wv[g], &adjoint.wv[g], t);
        dedupe_claims(&mut lk);
        dedupe_claims(&mut lv);
        lk.push(m_wk_sgd[g].clone());
        lv.push(m_wv_sgd[g].clone());
        master_wk.push(lk);
        master_wv.push(lv);
        cast_wk.push(ck);
        cast_wv.push(cv);
    }

    // 4. Open the ONE committed master at every point of its list.
    let open_all = |prover: &LigeroProverState<B>, list: &[EvalClaim<E>], t_: &mut Transcript| {
        list.iter()
            .map(|c| {
                let (v, o) = pcs.open_ext(prover, &c.point, t_);
                debug_assert_eq!(v, c.value, "master opening must reproduce the claimed value");
                o
            })
            .collect::<Vec<_>>()
    };
    let (mut open_wq, mut open_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        open_wq.push(open_all(masters.wq[h].prover, &master_wq[h], t));
        open_wo.push(open_all(masters.wo[h].prover, &master_wo[h], t));
    }
    let (mut open_wk, mut open_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        open_wk.push(open_all(masters.wk[g].prover, &master_wk[g], t));
        open_wv.push(open_all(masters.wv[g].prover, &master_wv[g], t));
    }

    let master_tie_bytes: usize = cast_wq
        .iter()
        .chain(&cast_wo)
        .chain(&cast_wk)
        .chain(&cast_wv)
        .map(tie_reveal_bytes)
        .sum();
    let n_masters = 2 * nq + 2 * nkv;
    let reveal_bytes =
        adj_proof.reveal_bytes + master_tie_bytes + n_masters * EXT_ELEM_BYTES; // grad_W(ρ)
    (
        AttnBwdSgdClaims { adjoint, master_wq, master_wo, master_wk, master_wv },
        AttnBwdSgdProof {
            sgd_wq,
            sgd_wo,
            sgd_wk,
            sgd_wv,
            adjoint: adj_proof,
            cast_wq,
            cast_wo,
            cast_wk,
            cast_wv,
            open_wq,
            open_wo,
            open_wk,
            open_wv,
            master_tie_bytes,
            reveal_bytes,
        },
    )
}

/// Verifier for [`prove_attn_bwd_sgd_sound`].
///
/// The tamper this unit is responsible for catching is a lie about `W'`, and it is
/// caught at the master OPENING: `verify_sgd_update_ext` is TOTAL by design (it
/// rearranges any `W'` into a master claim), so a wrong `W'` value induces a
/// master claim that misses the committed master's MLE at that point.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_bwd_sgd_sound(
    pcs: &LigeroPcs,
    mc: &AttnMasterCommitments<'_>,
    fwd_views: &AttnFwdViews<'_>,
    pubp: &AttnBwdPublic<'_>,
    lr: B,
    master_frac: u32,
    grad_x_claim: &EvalClaim<E>,
    wprime: &AttnWPrimeClaims,
    t: &mut Transcript,
    proof: &AttnBwdSgdProof,
) -> Option<AttnBwdSgdClaims> {
    let d = pubp.dims;
    let (nm, nd) = (d.n_model_vars, d.n_dim_vars);
    let (nq, nkv) = (d.n_q_heads, d.n_kv_heads);
    if nkv == 0 || nq == 0 || nq % nkv != 0 {
        return None;
    }
    if wprime.wq.len() != nq
        || wprime.wo.len() != nq
        || wprime.wk.len() != nkv
        || wprime.wv.len() != nkv
        || mc.wq.len() != nq
        || mc.wo.len() != nq
        || mc.wk.len() != nkv
        || mc.wv.len() != nkv
        || fwd_views.wq.len() != nq
        || fwd_views.wo.len() != nq
        || fwd_views.wk.len() != nkv
        || fwd_views.wv.len() != nkv
        || proof.sgd_wq.len() != nq
        || proof.sgd_wo.len() != nq
        || proof.sgd_wk.len() != nkv
        || proof.sgd_wv.len() != nkv
        || proof.cast_wq.len() != nq
        || proof.cast_wo.len() != nq
        || proof.cast_wk.len() != nkv
        || proof.cast_wv.len() != nkv
        || proof.open_wq.len() != nq
        || proof.open_wo.len() != nq
        || proof.open_wk.len() != nkv
        || proof.open_wv.len() != nkv
    {
        return None;
    }

    let (mut m_wq_sgd, mut m_wo_sgd) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut gw_q, mut gw_o) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (m_o, g_o) = reduce::verify_sgd_reduce(lr, &wprime.wo[h], t, &proof.sgd_wo[h]);
        let (m_q, g_q) = reduce::verify_sgd_reduce(lr, &wprime.wq[h], t, &proof.sgd_wq[h]);
        m_wo_sgd.push(m_o);
        gw_o.push(g_o);
        m_wq_sgd.push(m_q);
        gw_q.push(g_q);
    }
    let (mut m_wk_sgd, mut m_wv_sgd) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gw_k, mut gw_v) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (m_k, g_k) = reduce::verify_sgd_reduce(lr, &wprime.wk[g], t, &proof.sgd_wk[g]);
        let (m_v, g_v) = reduce::verify_sgd_reduce(lr, &wprime.wv[g], t, &proof.sgd_wv[g]);
        m_wk_sgd.push(m_k);
        gw_k.push(g_k);
        m_wv_sgd.push(m_v);
        gw_v.push(g_v);
    }

    let grad_w = AttnGradWClaims { wq: gw_q, wo: gw_o, wk: gw_k, wv: gw_v };
    let adjoint = verify_attn_bwd_adjoint_sound(pubp, grad_x_claim, &grad_w, t, &proof.adjoint)?;

    let tie = |bwd_view: &EvalClaim<E>,
               extra: &[EvalClaim<E>],
               discharge: &crate::cast::ChainedMultiDischarge<Fp8>,
               t_: &mut Transcript| {
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extra.len());
        views.push(bwd_view.clone());
        views.extend(extra.iter().cloned());
        crate::cast::verify_chained_multi_ext_maybe_logup::<Fp8>(
            &views,
            nm + nd,
            master_frac,
            t_,
            discharge,
        )
        .ok()
    };
    let (mut master_wq, mut master_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let mut lq = tie(&adjoint.wq[h], fwd_views.wq[h], &proof.cast_wq[h], t)?;
        let mut lo = tie(&adjoint.wo[h], fwd_views.wo[h], &proof.cast_wo[h], t)?;
        dedupe_claims(&mut lq);
        dedupe_claims(&mut lo);
        lq.push(m_wq_sgd[h].clone());
        lo.push(m_wo_sgd[h].clone());
        master_wq.push(lq);
        master_wo.push(lo);
    }
    let (mut master_wk, mut master_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let mut lk = tie(&adjoint.wk[g], fwd_views.wk[g], &proof.cast_wk[g], t)?;
        let mut lv = tie(&adjoint.wv[g], fwd_views.wv[g], &proof.cast_wv[g], t)?;
        dedupe_claims(&mut lk);
        dedupe_claims(&mut lv);
        lk.push(m_wk_sgd[g].clone());
        lv.push(m_wv_sgd[g].clone());
        master_wk.push(lk);
        master_wv.push(lv);
    }

    // The master anchor: ONE commitment per weight, opened at every claim point.
    let opens_ok = |c: &LigeroCommitment,
                    list: &[EvalClaim<E>],
                    os: &[LigeroProofExt],
                    t_: &mut Transcript| {
        if list.len() != os.len() {
            return false;
        }
        let r: Vec<bool> = list
            .iter()
            .zip(os)
            .map(|(cl, o)| pcs.verify_ext(c, &cl.point, cl.value, o, nm + nd, t_))
            .collect();
        r.into_iter().all(|x| x)
    };
    for h in 0..nq {
        if !opens_ok(&mc.wq[h], &master_wq[h], &proof.open_wq[h], t) {
            return None;
        }
        if !opens_ok(&mc.wo[h], &master_wo[h], &proof.open_wo[h], t) {
            return None;
        }
    }
    for g in 0..nkv {
        if !opens_ok(&mc.wk[g], &master_wk[g], &proof.open_wk[g], t) {
            return None;
        }
        if !opens_ok(&mc.wv[g], &master_wv[g], &proof.open_wv[g], t) {
            return None;
        }
    }

    Some(AttnBwdSgdClaims { adjoint, master_wq, master_wo, master_wk, master_wv })
}

/// Reveal volume of one attention backward-SGD step from the SHAPE alone — the
/// projection the MEASURED `reveal_bytes` is checked against.
pub fn attn_bwd_sgd_reveal_bytes(dims: AttnDims, drms_row_bytes: usize) -> usize {
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let n_masters = 2 * nq + 2 * nkv;
    // d-RMSNorm per-row reveals + t1
    s * drms_row_bytes + EXT_ELEM_BYTES
        // the nq + 2·nkv projection-leg splits
        + (nq + 2 * nkv) * EXT_ELEM_BYTES
        // per head: the d-softmax row dots + t1
        + nq * (s * BASE_ELEM_BYTES + EXT_ELEM_BYTES)
        // the GQA fan-in splits: one scalar per q-head, for K and for V
        + 2 * nq * EXT_ELEM_BYTES
        // the fused master ties — O(#params), the dominant term
        + n_masters * dm * dh * cast_proof_bytes_per_elem()
        // one revealed grad_W(ρ) scalar per master
        + n_masters * EXT_ELEM_BYTES
}

/// Commit one fp32 master (a thin helper so callers and tests agree on arity).
pub fn commit_master(
    pcs: &LigeroPcs,
    wide: &[B],
    n_vars: usize,
) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, wide, n_vars)
}

#[cfg(test)]
mod tests;
