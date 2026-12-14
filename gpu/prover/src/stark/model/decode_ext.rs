//! STARK bet, chatbot perf — the FAITHFUL **decode model spine**: a full
//! per-token decode step proven commit-nothing. This is the infer-while-proving
//! unit — one new token attends each layer's committed KV cache.
//!
//!   x0 = embed(new token)                                     [committed, 1×dm]
//!   for each layer: x2 = x + attn(x, cache_L);  x3 = x2 + MLP(x2)   [x virtual]
//!   nf = RMSNorm(x_final);  logits = bf16(fp8(nf)·W_unemb·2^-scale)  [1×vocab]
//! A logit-row claim reduces backward through the fp8 unembed + final RMSNorm to
//! the last layer's x3 claim, then down the layer chain (MLP half → decode
//! attention half per layer) — each layer's returned x-claim IS the previous
//! layer's x3 claim — to x0, opened against the committed embedding row. Only x0 +
//! all weights + the per-layer KV caches are committed; the fresh cache row is
//! bound to this token's Wk/Wv projection inside the decode attention half.
//! Single-head (GQA decode is a follow-up); synthetic CPU builder, a
//! prefill-derived builder ([`build_from_prefill`]), tests, and one out-of-module
//! importer: `examples/decode_step.rs`.
//!
//! **THE MISSING GATE IS BUILT AND IT PASSES: DECODE IS BIT-EQUAL TO PREFILL.**
//! This header used to record that the decode spine had never been asserted to
//! agree with `stark::model::faithful_ext`, and that the two BN254-era tests with
//! that shape
//! (`llama_mixed_model::decode_steps_match_full_forward_logits_exactly`,
//! `llama_mixed::decode_chain_matches_full_path_rows_exactly`) died on
//! 2026-08-06 without being ported. That gap is why this file had no importer,
//! and why it was DELETED on 2026-08-12. It was restored the same day WITH the
//! gate, which then FAILED; the failure is now closed:
//!
//!   * [`build_from_prefill`] is the shared fixture — one set of weights and one
//!     set of K/V driving both spines.
//!   * `tests::decode_step_is_bit_equal_to_the_prefill_row` is the assertion,
//!     un-weakened, GREEN over four shapes: it proves and verifies the decode
//!     step and every stage of it matches the prefill's row `pos` bit-for-bit,
//!     out to the logits.
//!   * `tests::decode_without_the_inherited_scales_disagrees_with_prefill` is
//!     the negative control: drop the inheritance and the old census comes back.
//!
//! **WHAT THE FAILURE WAS.** Every dynamic scale in the forward is a max over
//! the WHOLE tensor — `bf16_vec_frac`'s `in_frac` and `cast::rescale_values`'
//! fp8 exponent — and that tensor is the `S × d_model` window in the prefill and
//! the `1 × d_model` token here. The two disagreed from layer 0's RMSNorm
//! `in_frac` onward (`in_frac` → `frac_wide` → `attn_frac = max(inf, num_frac)`,
//! the exponent the per-head requant divides at, so the residual `x2` moved),
//! and at wider shapes the divergence reached the fp8 operand row, the fresh
//! cache row, the scores, the exp and the softmax denominator. The `S = 1`
//! control was EMPTY throughout, which is what said the per-row ARITHMETIC
//! already agreed and the gap was scale plumbing — the
//! `scale-carried-out-of-band` defect class.
//!
//! **THE FIX.** The scales are now an INPUT rather than a reduction:
//! [`dec::AttnScales`], [`mlp::MlpScales`] and [`FinalScales`] are threaded
//! through `forward_with_scales`, and [`build_from_prefill`] supplies the
//! prefill's own. `None` at every one of those parameters is the old reduction
//! verbatim, so the prefill path is bit-identical and the whole-model
//! fingerprints did not move.
//!
//! **THE STEP IS A LINK IN A CHAIN, AND THE CHAIN IS BOUND.**
//! [`DecodeStepStatement`] is what a verifier gets — dims, roots, declared
//! fracs, and NOT the prover's struct. Its cache roots come in two halves: the
//! context this step INHERITED and the context it PRODUCED. Two things tie them:
//!
//!   * in the ARGUMENT, `dec::prove_splice_ext` — the out-cache is the in-cache
//!     with slot `pos` overwritten and nothing else touched, decided at a
//!     Fiat–Shamir point squeezed from a seed that absorbed both roots;
//!   * caller-side, [`continues`] — step `t`'s cache OUT is step `t+1`'s cache
//!     IN, root for root, with `pos + 1` and the same model.
//!
//! Neither half means anything alone, and the design is
//! `resident::model::train_sound`'s (`TrainStepCommitments::next` +
//! `seed_transcript`'s absorb-before-the-first-challenge + `chains` as a memcmp
//! AFTER the opening half), deliberately and not by coincidence.
//!
//! Before them, slots `0..pos` of every cache were a tensor THIS STEP'S PROVER
//! FRESHLY COMMITTED inside `assemble_decode`: pick any past K/V, splice an
//! honest fresh row over slot `pos`, and the whole step proved and verified
//! against a context that never happened, with different logits. Gated by
//! [`tests::a_step_whose_operand_cache_is_not_the_context_it_declared_is_refused`]
//! and
//! [`tests::an_honest_decode_chain_verifies_and_every_broken_link_is_refused_at_the_link`].
//!
//! **WHAT IS STILL NOT BOUND.** The SEED: what links step 0 to a prefill is
//! [`DecodeModel::continues`], a check between two models a caller HOLDS rather
//! than between two statements, and it says nothing about that prefill being
//! honest (see `CONTINUES_BINDING.md`). The TOKEN: nothing says `x0_root` is the
//! embedding of any particular id, nor that the logits row argmaxes to any
//! particular completion — both primitives exist on the prefill path and neither
//! is wired here. And the prover-supplied SiLU table (`REDTEAM_ROUND9.md` §7c).
//!
use crate::bf16::Bf16;
use crate::cast::{
    self, prove_chained_ext, prove_rescale_chained_ext, verify_chained_ext, verify_rescale_chained_ext_at_scale, CastProof,
    RescaleProof,
};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState, MultilinearPcs};
#[cfg(any(test, feature = "cuda", feature = "cuda_kernels"))]
use crate::hash_pcs::MultilinearPcsProve;
use crate::matmul::{EvalClaim, Matrix};
use crate::mixed::RESCALE_TARGET;
use crate::stark::attn::decode_ext as dec;
use crate::stark::layer_ext::bf16_vec_frac;
use crate::stark::mlp::ext::{prove_chained_matmul_ext, verify_chained_matmul_ext, ChainedMatmulExtProof};
use crate::stark::mlp::faithful_ext as mlp;
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::wide::pow2;
use crate::attention::FP8_PRODUCT_FRAC_BITS;
use crate::transcript::Transcript;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

use crate::goldilocks::lift;
fn unscale_ext(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(pow2::<B>(s)), point: c.point }
}

#[derive(Clone, Copy)]
pub struct DecodeDims {
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_cache_vars: usize,
    pub n_ff_vars: usize,
    pub n_vocab_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub pos: usize,
}

/// An owned committed weight/cache (single matrix): fp8 vals + field Matrix +
/// Ligero state + scale.
pub struct OwnedW {
    pub fp8: Vec<Fp8>,
    pub mat: Matrix<B>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
    pub s: i32,
}

/// A fused attention weight-type: per-head Matrices + one commitment + shared scale.
pub struct FusedOwnedW {
    pub mats: Vec<Matrix<B>>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}
impl FusedOwnedW {
    fn fw(&self) -> dec::FusedW<'_> {
        dec::FusedW { heads: &self.mats, prover: &self.prover, c: &self.c, s: self.s, n_head_vars: self.n_head_vars }
    }
}
// NO `fwv` here any more. The verifier's view of a fused weight is built from
// `CommittedW` inside `verify_decode_model_ext_with_policy`, off the STATEMENT —
// a projection from the prover's struct is exactly the seam this change removed.

pub struct DecodeLayer {
    pub wq: FusedOwnedW,
    pub wo: FusedOwnedW,
    pub wk: FusedOwnedW,
    pub wv: FusedOwnedW,
    pub kt_c: Vec<OwnedW>, // per kv-head (committed spliced cache — the step's OUTPUT)
    pub v_c: Vec<OwnedW>,  // per kv-head
    /// Per kv-head, the caches this step was HANDED — `kt_c`/`v_c` before slot
    /// `pos` was overwritten. `dec::prove_splice_ext` binds each pair; the
    /// step-to-step link is [`continues`]. Emptying these runs the UNCHAINED
    /// protocol (the pre-binding one) on both sides — see
    /// [`DecodePolicy::WEAKER_UNCHECKED`].
    pub kt_in: Vec<OwnedW>,
    pub v_in: Vec<OwnedW>,
    pub gate: OwnedW,
    pub up: OwnedW,
    pub down: OwnedW,
    pub attn_wit: dec::DecodeWitness,
    pub mlp_wit: mlp::MlpFaithfulWitness,
}

pub struct DecodeModel {
    pub dims: DecodeDims,
    pub x0_evals: Vec<B>,
    pub x0_prover: LigeroProverState<B>,
    pub x0_c: LigeroCommitment,
    pub layers: Vec<DecodeLayer>,
    pub rms_final: RmsNormParams,
    pub x_final_evals: Vec<B>,
    pub x_final_real: Vec<f64>,
    pub nf_wide: Vec<B>,
    pub nf_bf16: Vec<Bf16>,
    pub frac_wide_final: u32,
    pub s_a_nf: i32,
    pub nf_op_fp8: Vec<Fp8>,
    pub nf_op_mat: Matrix<B>,
    pub w_unemb: OwnedW,
    pub logits_wide: Vec<B>,
    pub logits_bf16: Vec<Bf16>,
    pub logits_frac: u32,
}

pub struct DecodeLayerProofExt {
    pub mlp: mlp::MlpFaithfulProofExt,
    pub attn: dec::DecodeAttnProofExt,
}

pub struct DecodeModelProofExt {
    pub logits_cast: CastProof<B, Bf16>,
    pub unembed: ChainedMatmulExtProof,
    pub nf_rescale: RescaleProof<B, Bf16, Fp8>,
    pub nf_cast: CastProof<B, Bf16>,
    pub final_norm: RmsNormMatrixProofExt,
    pub layers: Vec<DecodeLayerProofExt>,
}

fn cw<'a>(o: &'a OwnedW) -> dec::Cw<'a> {
    dec::Cw { mat: &o.mat, prover: &o.prover, c: &o.c, s: o.s }
}

/// How many times ONE kv-group cache commitment is opened by ONE decode step,
/// from PUBLIC SHAPE alone: `n_q/n_kv + 3` — two openings for the splice
/// (`dec::prove_splice_ext`, at `p_r` and at `p_p`), one for every query head
/// that reads the group (`dec::prove_head_ext` → `prove_chained_matmul_ext`),
/// and one for the fresh-row bind (`dec::prove_bind_ext`).
///
/// `K_MAX_OPENINGS` is 6, so the gate fixture (2q/1kv) spends 5 and fits, while
/// Llama-3.2-1B width (32q/8kv) spends 7 and does not: an HONEST step at real
/// width is refused by the prover's own opening meter. **Issue #56.** The real
/// fix is to collect the step's claims on that commitment and discharge them in
/// ONE batched opening — the seam `resident::attn::sound::fused_head_open` already
/// uses — which restructures `DecodeAttnProofExt` and moves the wire. Until that
/// lands, [`prove_decode_model_ext`] refuses by name off this number instead of
/// panicking mid-proof inside `LigeroProverState::charge_open`.
///
/// **There is no verifier twin and none is owed.** The opening budget is a
/// COMPLETENESS property of the prover — how many openings its pad was sized to
/// mask — not a soundness check on the proof. A verifier that never counts
/// openings accepts nothing it should have refused; the party that leaks by
/// over-opening is the prover, and the prover is what this stops.
pub fn decode_cache_openings_per_step(n_q_heads: usize, n_kv_heads: usize) -> usize {
    assert_eq!(n_q_heads % n_kv_heads, 0, "GQA: {n_q_heads} query heads do not divide into {n_kv_heads} kv groups");
    n_q_heads / n_kv_heads + 3
}

/// Prover: reduce a logit-row claim down to the committed x0 embedding-row claim.
pub fn prove_decode_model_ext(
    pcs: &LigeroPcs,
    m: &DecodeModel,
    logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, DecodeModelProofExt) {
    let d = m.dims;
    let nm = d.n_model_vars;
    // THE SHAPE REFUSAL, before a single opening is spent. See
    // [`decode_cache_openings_per_step`] and issue #56.
    let opens = decode_cache_openings_per_step(d.n_q_heads, d.n_kv_heads);
    assert!(
        opens <= zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        "DECODE STEP REFUSED BEFORE PROVING — issue #56. At {}q/{}kv one kv-group cache \
         commitment is opened `n_q/n_kv + 3` = {} times per step \
         (`decode_cache_openings_per_step`), past the {} `K_MAX_OPENINGS` allows: 2 splice \
         openings, 1 per query head in the group, 1 bind. This is a COMPLETENESS limit of \
         this prover, not a forgery — an honest step at this width cannot be produced. The \
         fix is to batch the step's claims on that commitment into ONE opening; the fixture \
         width 2q/1kv spends 5 and proves. Refusing here rather than inside \
         `LigeroProverState::charge_open` is so the failure names the shape instead of \
         arriving half a proof in.",
        d.n_q_heads,
        d.n_kv_heads,
        opens,
        zkml_reduction::hash_pcs::K_MAX_OPENINGS
    );
    // Absorb the STATEMENT THIS STEP PUBLISHES, not a second rendering of it:
    // prover and verifier must spend the same bytes, and `statement()` is the
    // one definition of what the step declares.
    let st = m.statement();
    absorb_decode_statement(transcript, d, &st.scales());

    // logits = bf16(wide), wide = nf_op·W_unemb·2^-(s_a_nf+s_unemb).  (1 row)
    let (wide_claim, logits_cast) =
        prove_chained_ext::<Bf16>(&m.logits_wide, &m.logits_bf16, d.n_vocab_vars, m.logits_frac, logits_claim, transcript);
    let product_claim = unscale_ext(wide_claim, m.s_a_nf + m.w_unemb.s);
    let (nf_op_claim, unembed) =
        prove_chained_matmul_ext(pcs, &m.nf_op_mat, &m.w_unemb.mat, &m.w_unemb.prover, &product_claim, transcript);
    let (nf_claim, nf_rescale) =
        prove_rescale_chained_ext::<Bf16, Fp8>(&m.nf_bf16, m.s_a_nf, &m.nf_op_fp8, nm, &nf_op_claim, transcript);
    let (wide_nf_claim, nf_cast) =
        prove_chained_ext::<Bf16>(&m.nf_wide, &m.nf_bf16, nm, m.frac_wide_final, &nf_claim, transcript);
    let (mut claim, final_norm) =
        prove_rmsnorm_matrix_chained_ext(&m.x_final_evals, &m.x_final_real, &m.rms_final, 0, &wide_nf_claim, transcript);

    let mut layer_proofs = Vec::with_capacity(m.layers.len());
    for layer in m.layers.iter().rev() {
        let mlp_w = mlp::MlpWeights { gate: &layer.gate.mlp_cw(), up: &layer.up.mlp_cw(), down: &layer.down.mlp_cw() };
        let (x2_claim, mlp_p) = mlp::prove_mlp_faithful_ext(pcs, &layer.mlp_wit, &mlp_w, &claim, transcript);
        let kt: Vec<dec::Cw> = layer.kt_c.iter().map(cw).collect();
        let vc: Vec<dec::Cw> = layer.v_c.iter().map(cw).collect();
        let kt_i: Vec<dec::Cw> = layer.kt_in.iter().map(cw).collect();
        let v_i: Vec<dec::Cw> = layer.v_in.iter().map(cw).collect();
        let attn_w = dec::DecodeAttn {
            wq: layer.wq.fw(), wo: layer.wo.fw(), wk: layer.wk.fw(), wv: layer.wv.fw(), kt_c: &kt, v_c: &vc,
            kt_in: &kt_i, v_in: &v_i,
        };
        let (x_claim, attn_p) = dec::prove_decode_attn_ext(pcs, &layer.attn_wit, &attn_w, &x2_claim, transcript);
        claim = x_claim;
        layer_proofs.push(DecodeLayerProofExt { mlp: mlp_p, attn: attn_p });
    }
    (claim, DecodeModelProofExt { logits_cast, unembed, nf_rescale, nf_cast, final_norm, layers: layer_proofs })
}

impl OwnedW {
    fn mlp_cw(&self) -> crate::stark::mlp::faithful_ext::Cw<'_> {
        crate::stark::mlp::faithful_ext::Cw { mat: &self.mat, prover: &self.prover, c: &self.c, s: self.s }
    }
}

/// `log2(n)` for a power-of-two head count. DERIVED rather than declared: the
/// fused commitments' `n_head_vars` used to be read off the prover's struct.
fn head_vars(n: usize) -> usize {
    (usize::BITS - 1 - n.leading_zeros()) as usize
}

/// Verifier: mirror the reduction, returning the x0 claim.
///
/// **THE SIGNATURE IS THE FIX.** This used to take `&DecodeModel`, i.e. the
/// prover's own struct — see [`DecodeStepStatement`] for what that cost, and for
/// what a verified step still does not say. It runs
/// [`DecodePolicy::PROTOCOL`]; a step that declares no inherited cache is
/// REFUSED here, because such a step proves nothing about the context it read.
///
/// Reducing to the x0 claim is not the same as verifying x0: this RETURNS the
/// claim and opening it against [`DecodeStepStatement::x0_root`] is the caller's
/// half.
pub fn verify_decode_model_ext(
    pcs: &LigeroPcs,
    st: &DecodeStepStatement,
    logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DecodeModelProofExt,
) -> Option<EvalClaim<E>> {
    verify_decode_model_ext_with_policy(pcs, st, logits_claim, transcript, proof, DecodePolicy::PROTOCOL)
}

/// [`verify_decode_model_ext`] under an explicit policy. Passing anything but
/// [`DecodePolicy::PROTOCOL`] runs a WEAKER protocol.
pub fn verify_decode_model_ext_with_policy(
    pcs: &LigeroPcs,
    st: &DecodeStepStatement,
    logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DecodeModelProofExt,
    policy: DecodePolicy,
) -> Option<EvalClaim<E>> {
    let d = st.dims;
    let nm = d.n_model_vars;
    if proof.layers.len() != st.layers.len() || st.layers.is_empty() {
        return None;
    }
    // RT9's pin — "the STATEMENT'S shape must be the shape the witness ran at" —
    // is now STRUCTURAL rather than checked. There is one `pos` and one set of
    // dimensions, on `st.dims`, and the attention verifier below is handed them;
    // the witness's own copies are not in scope here, so a step that ran the
    // whole forward at position 2 and declared 1 cannot even be expressed as two
    // disagreeing values. It is refused because the prover opened the caches at
    // row 2 while this verifier squeezes at row 1.
    absorb_decode_statement(transcript, d, &st.scales());
    let wide_claim =
        verify_chained_ext::<Bf16>(logits_claim, d.n_vocab_vars, st.logits_frac, transcript, &proof.logits_cast).ok()?;
    let product_claim = unscale_ext(wide_claim, st.s_a_nf + st.w_unemb.s);
    let nf_op_claim = verify_chained_matmul_ext(
        pcs, 0, nm, d.n_vocab_vars, &st.w_unemb.c, &product_claim, transcript, &proof.unembed,
    )?;
    // A2 (soundness): pin the final-norm operand cast to the PUBLIC `s_a_nf`,
    // the same scale this verifier just spent in `unscale_ext(.., s_a_nf +
    // w_unemb.s)`. Taken from the proof it is free, and a shift absorbed by
    // `w_unemb.s` leaves the claim arithmetic identical.
    let nf_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&nf_op_claim, nm, st.s_a_nf, transcript, &proof.nf_rescale)
            .ok()?;
    let wide_nf_claim = verify_chained_ext::<Bf16>(&nf_claim, nm, st.frac_wide_final, transcript, &proof.nf_cast).ok()?;
    let mut claim = verify_rmsnorm_matrix_chained_ext(&st.rms_final, 0, &wide_nf_claim, transcript, &proof.final_norm)?;

    let (nq_vars, nkv_vars) = (head_vars(d.n_q_heads), head_vars(d.n_kv_heads));
    for (idx, layer) in st.layers.iter().enumerate().rev() {
        let lp = &proof.layers[st.layers.len() - 1 - idx];
        let mlp_vw = crate::stark::mlp::ext::MlpSpineVerifyWeightsExt {
            wgate_c: &layer.gate.c, s_gate: layer.gate.s, wup_c: &layer.up.c, s_up: layer.up.s,
            wdown_c: &layer.down.c, s_down: layer.down.s, s_a_n2: layer.mlp.s_a_n2,
        };
        let mlp_vp = mlp::MlpFaithfulVerify {
            mlp_vw: &mlp_vw, table: &layer.mlp.table, n_s_vars: 0, n_model_vars: nm, n_ff_vars: d.n_ff_vars,
            prod_frac: layer.mlp.prod_frac, s_a_prod: layer.mlp.s_a_prod, frac_wide: layer.mlp.frac_wide,
            x3_frac: layer.mlp.x3_frac, rms2: layer.mlp.rms2,
        };
        let x2_claim = mlp::verify_mlp_faithful_ext(pcs, &mlp_vp, &claim, transcript, &lp.mlp)?;

        let a = &layer.attn;
        fn refs(v: &[LigeroCommitment]) -> Vec<&LigeroCommitment> {
            v.iter().collect()
        }
        fn fwv(w: &CommittedW, nhv: usize) -> dec::FusedWV<'_> {
            dec::FusedWV { c: &w.c, s: w.s, n_head_vars: nhv }
        }
        let (kt_cc, v_cc) = (refs(&layer.kt_out), refs(&layer.v_out));
        let (kt_ic, v_ic) = (refs(&layer.kt_in), refs(&layer.v_in));
        let avp = dec::DecodeAttnVerify {
            wq: fwv(&layer.wq, nq_vars), wo: fwv(&layer.wo, nq_vars),
            wk: fwv(&layer.wk, nkv_vars), wv: fwv(&layer.wv, nkv_vars),
            kt_c: &kt_cc, v_c: &v_cc, kt_in: &kt_ic, v_in: &v_ic,
            require_cache_splice: policy.require_cache_splice,
            s_a_n1: a.s_a_n1, rms: a.rms, pos: d.pos, n_model_vars: d.n_model_vars,
            n_dim_vars: d.n_dim_vars, n_cache_vars: d.n_cache_vars, n_q_heads: d.n_q_heads,
            n_kv_heads: d.n_kv_heads,
            x2_frac: a.x2_frac, frac_wide: a.frac_wide, qk_proj_frac_q: &a.qk_proj_frac_q,
            v_proj_frac: &a.v_proj_frac, k_proj_frac: &a.k_proj_frac,
            sum_exp_int: &a.sum_exp_int, sum_exp_field: &a.sum_exp_field,
            attn_frac: a.attn_frac,
        };
        claim = dec::verify_decode_attn_ext(pcs, &avp, &x2_claim, transcript, &lp.attn)?;
    }
    Some(claim)
}

// ---------------------------------------------------------------------------
// Synthetic builder (CPU test).
// ---------------------------------------------------------------------------

fn commit_evals(pcs: &LigeroPcs, evals: &[B], nv: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    crate::profile::timed("setup.commit", || {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            // `false` is the host arm's `commit`, which takes no pad.
            pcs.commit_gpu(evals, nv, false)
        }
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        {
            MultilinearPcs::<B>::commit(pcs, evals, nv)
        }
    })
}
fn owned(pcs: &LigeroPcs, fp8: Vec<Fp8>, n_r: usize, n_c: usize, s: i32) -> OwnedW {
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    let (prover, c) = commit_evals(pcs, &mat.evals, n_r + n_c);
    OwnedW { fp8, mat, prover, c, s }
}
fn rand_fp8<R: ark_std::rand::Rng>(n: usize, mag: f64, rng: &mut R) -> (i32, Vec<Fp8>) {
    use ark_ff::UniformRand;
    let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * mag).collect();
    let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    (s, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect())
}
/// A fused committed attention weight-type from per-head fp8 (shared scale).
fn fused_owned(pcs: &LigeroPcs, fp8: Vec<Vec<Fp8>>, n_r: usize, n_c: usize, s: i32) -> FusedOwnedW {
    let mats: Vec<Matrix<B>> =
        fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - fp8.len().leading_zeros()) as usize;
    let (prover, c) = commit_evals(pcs, &fused, n_head_vars + n_r + n_c);
    FusedOwnedW { mats, prover, c, s, n_head_vars }
}
/// `n_heads` random matrices sharing ONE pow2 scale (per-head fp8 + shared s).
fn rand_fused<R: ark_std::rand::Rng>(n_heads: usize, n: usize, mag: f64, rng: &mut R) -> (i32, Vec<Vec<Fp8>>) {
    use ark_ff::UniformRand;
    let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..n).map(|_| (f64::rand(rng) - 0.5) * mag).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8 = reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    (s, fp8)
}

/// One layer's fp8 weights + the PAST KV cache the new token attends. The
/// builder input, so a decode step can be assembled from random weights
/// ([`build_synthetic`]) or from a prefill run's own weights and caches
/// ([`build_from_prefill`]) with one assembly body.
pub struct DecodeLayerFp8 {
    pub wq: Vec<Vec<Fp8>>,
    pub s_wq: i32,
    pub wo: Vec<Vec<Fp8>>,
    pub s_wo: i32,
    pub wk: Vec<Vec<Fp8>>,
    pub s_wk: i32,
    pub wv: Vec<Vec<Fp8>>,
    pub s_wv: i32,
    pub gate: Vec<Fp8>,
    pub s_gate: i32,
    pub up: Vec<Fp8>,
    pub s_up: i32,
    pub down: Vec<Fp8>,
    pub s_down: i32,
    /// per kv-head, `d_head × 2^n_cache_vars` (column `pos` is overwritten).
    pub past_kt: Vec<Vec<Fp8>>,
    /// per kv-head, `2^n_cache_vars × d_head` (row `pos` is overwritten).
    pub past_v: Vec<Vec<Fp8>>,
    /// The sequence-wide dynamic scales this layer INHERITS from the prefill
    /// being continued. `None` re-reduces them over the single token, which
    /// makes the step a statement about a one-row window and NOT a continuation
    /// — the whole content of the decode-vs-prefill gate below.
    pub attn_scales: Option<dec::AttnScales>,
    pub mlp_scales: Option<mlp::MlpScales>,
}

/// The last two sequence-wide reductions in the spine: the final RMSNorm's input
/// frac and the unembed operand's fp8 exponent. Same inheritance rule as
/// [`DecodeLayerFp8::attn_scales`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalScales {
    pub in_frac: u32,
    pub s_a_nf: i32,
}

/// **THE COMPLETE SET OF SEQUENCE-WIDE SCALES A DECODE STEP DECLARES.**
///
/// Every one of these is a reduction over a whole activation tensor — a max, a
/// finest-frac — so a one-row forward reduces a *different* value than the
/// prefill did. A decode step that continues a prefill must therefore inherit
/// them rather than recompute them, which is what
/// [`DecodeLayerFp8::attn_scales`] and friends exist for.
///
/// Round 8 established, by executing it, that nothing OBLIGED a decode prover to
/// inherit: two steps built over the same prefill, the same committed weights and
/// the same K/V, one inheriting and one re-reducing, **both verified and
/// disagreed at the logits**. The scales reached the verifier as parameters the
/// decode prover declared, and no commitment, transcript or claim tied them to
/// the prefill.
///
/// This type is the missing half. [`DecodeModel::declared_scales`] says what a
/// step declares; [`inherited_scales`] says what a continuation of a given
/// prefill MUST declare; a verifier that wants a continuation compares them.
/// `build_from_prefill` is written in terms of `inherited_scales`, so the two
/// cannot drift apart — there is one definition of what inheritance means.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeScales {
    /// `(attention half, MLP half)` per layer, in layer order.
    pub layers: Vec<(dec::AttnScales, mlp::MlpScales)>,
    pub final_norm: FinalScales,
    pub frac_wide_final: u32,
    pub logits_frac: u32,
}

// ---------------------------------------------------------------------------
// THE PUBLIC STATEMENT.
// ---------------------------------------------------------------------------

/// One committed tensor as the VERIFIER sees it: a root and its pow2 exponent.
/// No `LigeroProverState`, no field `Matrix`, no fp8 values.
#[derive(Clone)]
pub struct CommittedW {
    pub c: LigeroCommitment,
    pub s: i32,
}

/// The attention half's declared public parameters.
///
/// Everything the decode attention verifier reads that is not a commitment, a
/// dimension, or DERIVED from those. `rope_c`/`rope_s`/`rope_out_frac`, the
/// causal mask, `half` and the wide-exp digit tables are absent on purpose —
/// `verify_decode_attn_ext` builds them from `pos` and `n_dim_vars` (red team
/// rounds 9 and 10 made each of those unrepresentable rather than checked).
///
/// `sum_exp_int` / `sum_exp_field` are DECLARED and not derived: they are the
/// softmax denominators, prover-chosen data the argument then holds itself to
/// (`verify_head_ext` refuses one that is not `Σⱼ exp·2^s_wo`). Being a field of
/// a type called "statement" does not make a value public — the same warning
/// `zkml_verifier::sound_inference` carries.
#[derive(Clone)]
pub struct DecodeAttnStatement {
    pub s_a_n1: i32,
    pub rms: RmsNormParams,
    pub x2_frac: u32,
    pub frac_wide: u32,
    pub attn_frac: u32,
    pub qk_proj_frac_q: Vec<u32>,
    pub k_proj_frac: Vec<u32>,
    pub v_proj_frac: Vec<u32>,
    pub sum_exp_int: Vec<Vec<u128>>,
    pub sum_exp_field: Vec<Vec<B>>,
}

/// The MLP half's declared public parameters. `table` is the SiLU lookup —
/// prover-supplied and sparse (it holds only the pairs actually looked up), and
/// NOT validated against a spec at this protocol version; see
/// `REDTEAM_ROUND9.md` §7c, it is the same family as the mask used to be.
#[derive(Clone)]
pub struct DecodeMlpStatement {
    pub s_a_n2: i32,
    pub prod_frac: u32,
    pub s_a_prod: i32,
    pub frac_wide: u32,
    pub x3_frac: u32,
    pub rms2: RmsNormParams,
    pub table: crate::lookup::Table<B>,
}

/// One layer of a [`DecodeStepStatement`].
#[derive(Clone)]
pub struct DecodeLayerStatement {
    pub wq: CommittedW,
    pub wo: CommittedW,
    pub wk: CommittedW,
    pub wv: CommittedW,
    pub gate: CommittedW,
    pub up: CommittedW,
    pub down: CommittedW,
    /// **THE CACHE, IN.** Per kv-group, the context this step claims to continue.
    /// EMPTY runs the unchained protocol — see [`DecodePolicy`].
    pub kt_in: Vec<LigeroCommitment>,
    pub v_in: Vec<LigeroCommitment>,
    /// **THE CACHE, OUT.** Per kv-group, the same caches with slot `pos`
    /// overwritten by this token's K/V. These are what the sum-checks run over,
    /// and what the NEXT step must declare as its `kt_in`/`v_in`.
    pub kt_out: Vec<LigeroCommitment>,
    pub v_out: Vec<LigeroCommitment>,
    pub attn: DecodeAttnStatement,
    pub mlp: DecodeMlpStatement,
}

/// **THE PUBLIC STATEMENT OF ONE DECODE STEP.**
///
/// # What this replaces
///
/// `verify_decode_model_ext` used to take `&DecodeModel` — the PROVER'S struct,
/// carrying every `LigeroProverState`, every fp8 buffer and every witness. Its
/// only caller was the prover's own process passing its own live objects, so
/// "the verifier reads a new field out of the witness" was a one-line change
/// away at all times, and twice it already had been (`attn_wit.pos`,
/// `attn_wit.rope_c`). This type is the same information with the handles
/// removed: what a verifier on another machine would be sent.
///
/// # Derived, not declared
///
/// | value | derived from |
/// |---|---|
/// | causal mask | `pos`, `n_cache_vars` (`dec::causal_mask`) |
/// | RoPE `c`/`s`/`out_frac` | `pos`, `n_dim_vars` (`dec::decode_rope_cfg`) |
/// | `half`, wide-exp digit tables | `n_dim_vars` |
/// | every `n_head_vars` | `log2(n_q_heads)` / `log2(n_kv_heads)` |
/// | [`DecodeScales`] | the per-layer statements ([`Self::scales`]) |
///
/// # What this does NOT bind — read before trusting it
///
/// * **The token.** Nothing here says `x0_root` commits the embedding row of any
///   particular id, and nothing says the logits row argmaxes to any particular
///   completion. Both primitives exist in-tree on the PREFILL path
///   (`SoundInferenceStatement::{w_embed_root, token_ids, out_pos, out_token}`
///   with `verify_embed_gather` and the head's revealed-row comparison) and
///   neither is wired here. A verified decode step is a step over SOME token.
/// * **The seed.** [`continues`] links step `t` to step `t+1`. What links step 0
///   to a prefill is [`DecodeModel::continues`], which is a check between two
///   models a caller HOLDS, not between two statements.
/// * **The prover-supplied SiLU table** ([`DecodeMlpStatement::table`]) and the
///   softmax denominators ([`DecodeAttnStatement::sum_exp_int`]).
///
/// There is deliberately NO wire format and no `to_bytes`: in-process statement
/// discipline is what this type is for. Serializing it is later work.
#[derive(Clone)]
pub struct DecodeStepStatement {
    pub dims: DecodeDims,
    /// The committed embedding row the reduction must land on. Not consumed by
    /// [`verify_decode_model_ext`], which RETURNS the x0 claim — opening it
    /// against this root is the caller's half (`prove_and_verify_closing_x0`).
    pub x0_root: LigeroCommitment,
    pub w_unemb: CommittedW,
    pub s_a_nf: i32,
    pub rms_final: RmsNormParams,
    pub frac_wide_final: u32,
    pub logits_frac: u32,
    pub layers: Vec<DecodeLayerStatement>,
}

impl DecodeStepStatement {
    /// The sequence-wide scale declaration, DERIVED from the per-layer
    /// statements so the two cannot disagree.
    pub fn scales(&self) -> DecodeScales {
        DecodeScales {
            layers: self
                .layers
                .iter()
                .map(|l| {
                    (
                        dec::AttnScales { in_frac: l.attn.rms.in_frac, s_a_n1: l.attn.s_a_n1 },
                        mlp::MlpScales {
                            in_frac: l.mlp.rms2.in_frac,
                            s_a_n2: l.mlp.s_a_n2,
                            prod_frac: l.mlp.prod_frac,
                            s_a_prod: l.mlp.s_a_prod,
                            x3_frac: l.mlp.x3_frac,
                        },
                    )
                })
                .collect(),
            final_norm: FinalScales { in_frac: self.rms_final.in_frac, s_a_nf: self.s_a_nf },
            frac_wide_final: self.frac_wide_final,
            logits_frac: self.logits_frac,
        }
    }
}

/// **THE DECODE→DECODE CHAIN LINK.** Is `next` the step that follows `prev`?
///
/// Root-for-root equality between `prev`'s cache OUT and `next`'s cache IN, plus
/// `pos + 1`, plus the same model. Nothing else: this is a caller-side comparison
/// of two statements, it touches no transcript, and it costs one 32-byte memcmp
/// per cache tensor. The exact shape of `resident::model::train_sound::chains`,
/// deliberately — that is the design this mirrors, down to the `Option`-flavoured
/// empty `kt_in` meaning "unchained".
///
/// **What makes it mean anything is the OTHER half, which is in the argument:**
/// `verify_decode_attn_ext` opens both roots at Fiat–Shamir points squeezed from
/// a seed that absorbed them, and checks the out-cache is the in-cache with slot
/// `pos` overwritten (`dec::prove_splice_ext`). Repeating that crate's warning
/// verbatim, because it was written about THIS function's predecessor: *without
/// the opening half this predicate compares two prover-chosen roots and says
/// nothing.* With it, `false` here means the two steps are not consecutive.
///
/// Returns `false` — never panics — on a shape mismatch or an unchained `next`.
///
/// # What it does NOT compare, and why
///
/// The scale declaration. Two consecutive steps of one generation do declare the
/// same sequence-wide scales (they inherit the prefill's — [`inherited_scales`]),
/// but that is a property of the PREFILL link, not of consecutiveness, and
/// `absorb_decode_statement` already makes a proof unreplayable across scale
/// regimes. Requiring equality here would bake today's inheritance rule into the
/// chain predicate.
pub fn continues(prev: &DecodeStepStatement, next: &DecodeStepStatement) -> bool {
    let (p, n) = (&prev.dims, &next.dims);
    // Same model geometry — which is also the same RoPE and the same causal mask,
    // both being pure functions of `(pos, n_dim_vars, n_cache_vars)`.
    if (p.n_model_vars, p.n_dim_vars, p.n_cache_vars, p.n_ff_vars, p.n_vocab_vars, p.n_q_heads, p.n_kv_heads)
        != (n.n_model_vars, n.n_dim_vars, n.n_cache_vars, n.n_ff_vars, n.n_vocab_vars, n.n_q_heads, n.n_kv_heads)
    {
        return false;
    }
    // The position advances by exactly one, and stays inside the window.
    if n.pos != p.pos + 1 || n.pos >= 1usize << n.n_cache_vars {
        return false;
    }
    if prev.layers.len() != next.layers.len()
        || prev.w_unemb.s != next.w_unemb.s
        || prev.w_unemb.c.root != next.w_unemb.c.root
    {
        return false;
    }
    let same = |a: &CommittedW, b: &CommittedW| a.s == b.s && a.c.root == b.c.root;
    let roots = |a: &[LigeroCommitment], b: &[LigeroCommitment]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.root == y.root)
    };
    for (pl, nl) in prev.layers.iter().zip(&next.layers) {
        if !same(&pl.wq, &nl.wq)
            || !same(&pl.wo, &nl.wo)
            || !same(&pl.wk, &nl.wk)
            || !same(&pl.wv, &nl.wv)
            || !same(&pl.gate, &nl.gate)
            || !same(&pl.up, &nl.up)
            || !same(&pl.down, &nl.down)
        {
            return false;
        }
        // THE LINK. An unchained `next` declares no input cache at all, and an
        // empty list must not zip-vacuously past this.
        if nl.kt_in.is_empty() || nl.v_in.is_empty() {
            return false;
        }
        if !roots(&pl.kt_out, &nl.kt_in) || !roots(&pl.v_out, &nl.v_in) {
            return false;
        }
    }
    true
}

/// Which protocol [`verify_decode_model_ext_with_policy`] runs.
///
/// Mirrors `resident::model::train_sound::VerifyPolicy`, and exists for the same
/// reason: the gates need an arm with the binding OFF, and a constant named
/// `WEAKER_UNCHECKED` is a less deletable way to say so than a comment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodePolicy {
    /// Refuse a statement that declares no inherited cache. `false` accepts the
    /// UNCHAINED protocol, under which slots `0..pos` of every cache are the
    /// prover's to choose and a step proves against a context that never
    /// happened.
    pub require_cache_splice: bool,
}

impl DecodePolicy {
    pub const PROTOCOL: DecodePolicy = DecodePolicy { require_cache_splice: true };
    /// **NOT THE PROTOCOL.** The pre-binding decode path, kept runnable so the
    /// gates can execute the forgery it admitted.
    pub const WEAKER_UNCHECKED: DecodePolicy = DecodePolicy { require_cache_splice: false };
}

/// Fiat–Shamir domain tag for the decode statement absorb.
pub const DECODE_STATEMENT_TAG: &[u8] = b"zkml.decode.statement.v1";

/// **Absorb the decode's own PUBLIC STATEMENT, before anything else.**
///
/// Round 8's second finding: neither the decode prover nor the decode verifier
/// ever absorbed the statement they were arguing about. There was no domain tag
/// separating a decode transcript from any other, and neither the dimensions nor
/// the declared scales entered the transcript at all — so a proof was bound to
/// the claims it reduced, and to nothing about the shape or the scale regime it
/// reduced them under.
///
/// This does not, by itself, force a decode step to continue any particular
/// prefill — a prover free to choose the statement is free to choose a statement
/// its proof matches. What it does is make the declaration part of the argument
/// rather than ambient: a proof produced under one scale regime cannot be
/// replayed under another, and the caller-side check against
/// [`inherited_scales`] is what turns "a well-formed decode step" into "the
/// continuation of THAT prefill".
pub fn absorb_decode_statement(t: &mut Transcript, dims: DecodeDims, scales: &DecodeScales) {
    t.absorb_bytes(DECODE_STATEMENT_TAG);
    for v in [
        dims.n_model_vars, dims.n_dim_vars, dims.n_cache_vars, dims.n_ff_vars,
        dims.n_vocab_vars, dims.n_q_heads, dims.n_kv_heads, dims.pos,
        scales.layers.len(),
    ] {
        t.absorb_bytes(&(v as u64).to_le_bytes());
    }
    for (a, m) in &scales.layers {
        for v in [a.in_frac as i64, a.s_a_n1 as i64, m.in_frac as i64, m.s_a_n2 as i64,
                  m.prod_frac as i64, m.s_a_prod as i64, m.x3_frac as i64] {
            t.absorb_bytes(&v.to_le_bytes());
        }
    }
    for v in [scales.final_norm.in_frac as i64, scales.final_norm.s_a_nf as i64,
              scales.frac_wide_final as i64, scales.logits_frac as i64] {
        t.absorb_bytes(&v.to_le_bytes());
    }
}

/// What a continuation of `m` at row `pos` MUST declare. The single definition of
/// scale inheritance — `build_from_prefill` is written in terms of it.
pub fn inherited_scales(m: &crate::stark::model::faithful_ext::FaithfulModel, pos: usize) -> DecodeScales {
    DecodeScales {
        layers: m
            .layers
            .iter()
            .map(|l| {
                (dec::AttnScales { in_frac: l.attn_wit.rms.in_frac, s_a_n1: l.attn_wit.s_a_n1 }, l.mlp_wit.scales())
            })
            .collect(),
        final_norm: FinalScales { in_frac: m.rms_final.in_frac, s_a_nf: m.s_a_nf },
        // The prefill's own row-`pos` values for the last two casts. These are
        // per-row rather than sequence-wide, so an honest decode reproduces them
        // by construction; they are included so the comparison covers the whole
        // declaration and not a chosen subset.
        frac_wide_final: m.frac_wide_final,
        logits_frac: m.logits_frac,
    }
}

impl DecodeModel {
    /// **The public statement this step publishes.** Everything
    /// [`verify_decode_model_ext`] is allowed to read, and nothing else — no
    /// prover state, no witness, no fp8 buffer.
    ///
    /// Building it here rather than in the verifier is the point: the fields are
    /// enumerated ONCE, so "the verifier started reading a new value out of the
    /// capture" now requires a visible edit to a type whose docs say what each
    /// field costs.
    pub fn statement(&self) -> DecodeStepStatement {
        let cw = |o: &OwnedW| CommittedW { c: o.c.clone(), s: o.s };
        let fcw = |f: &FusedOwnedW| CommittedW { c: f.c.clone(), s: f.s };
        let roots = |v: &[OwnedW]| v.iter().map(|o| o.c.clone()).collect::<Vec<_>>();
        DecodeStepStatement {
            dims: self.dims,
            x0_root: self.x0_c.clone(),
            w_unemb: cw(&self.w_unemb),
            s_a_nf: self.s_a_nf,
            rms_final: self.rms_final,
            frac_wide_final: self.frac_wide_final,
            logits_frac: self.logits_frac,
            layers: self
                .layers
                .iter()
                .map(|l| {
                    let a = &l.attn_wit;
                    let m = &l.mlp_wit;
                    DecodeLayerStatement {
                        wq: fcw(&l.wq), wo: fcw(&l.wo), wk: fcw(&l.wk), wv: fcw(&l.wv),
                        gate: cw(&l.gate), up: cw(&l.up), down: cw(&l.down),
                        kt_in: roots(&l.kt_in), v_in: roots(&l.v_in),
                        kt_out: roots(&l.kt_c), v_out: roots(&l.v_c),
                        attn: DecodeAttnStatement {
                            s_a_n1: a.s_a_n1,
                            rms: a.rms,
                            x2_frac: a.x2_frac,
                            frac_wide: a.frac_wide,
                            attn_frac: a.attn_frac,
                            qk_proj_frac_q: a.heads.iter().map(|h| h.qk_proj_frac_q).collect(),
                            k_proj_frac: a.kv.iter().map(|k| k.k_proj_frac).collect(),
                            v_proj_frac: a.kv.iter().map(|k| k.v_proj_frac).collect(),
                            sum_exp_int: a.heads.iter().map(|h| h.sum_exp_int.clone()).collect(),
                            sum_exp_field: a.heads.iter().map(|h| h.sum_exp_field.clone()).collect(),
                        },
                        mlp: DecodeMlpStatement {
                            s_a_n2: m.s_a_n2,
                            prod_frac: m.prod_frac,
                            s_a_prod: m.s_a_prod,
                            frac_wide: m.frac_wide,
                            x3_frac: m.x3_frac,
                            rms2: m.rms2,
                            table: m.table.clone(),
                        },
                    }
                })
                .collect(),
        }
    }

    /// The scales this step DECLARES — what a verifier is being asked to accept.
    pub fn declared_scales(&self) -> DecodeScales {
        DecodeScales {
            layers: self.layers.iter().map(|l| (l.attn_wit.scales(), l.mlp_wit.scales())).collect(),
            final_norm: FinalScales { in_frac: self.rms_final.in_frac, s_a_nf: self.s_a_nf },
            frac_wide_final: self.frac_wide_final,
            logits_frac: self.logits_frac,
        }
    }

    /// **Whether this step is a continuation of `prefill` at row `pos`** — i.e.
    /// whether it ran the prefill's own weights over the prefill's own K/V
    /// cache, off the prefill's own embedding row, under the scale regime the
    /// prefill established.
    ///
    /// **A verifier that wants a continuation must call this.** Verifying the
    /// decode proof alone establishes only that the step is internally
    /// well-formed; round 8 built two internally well-formed steps over one
    /// prefill that disagreed at the logits, and round 9 built two more.
    ///
    /// # What this compares — and what CHANGED
    ///
    /// Until round 9's fix this predicate was one line,
    /// `self.declared_scales() == inherited_scales(prefill, pos)`. It compared
    /// the scale DECLARATION and nothing else, which is not what its name says:
    /// round 9 edited one live row of the V cache, inherited the same scales,
    /// and got `continues == true` over a cache the prefill never produced, a
    /// step that proved, verified and closed the x0 chain — with different
    /// logits. See `REDTEAM_ROUND9.md` §5b and
    /// [`tests::a_cache_row_the_prefill_never_produced_is_refused_live_or_masked`].
    ///
    /// It now compares, in increasing order of cost so a mismatch bails early:
    ///
    /// 1. **the shape**, including that `pos` is a row of the prefill's window
    ///    and that `self.dims.pos` is that same `pos` (round 9 §7a: a declared
    ///    position and an acting position are two different values);
    /// 2. **the scale declaration**, as before;
    /// 3. **`attn_frac` and `x2_frac` per layer** — the two scales
    ///    `DecodeScales` does not carry, because they are reductions the decode
    ///    forward performs rather than inputs it accepts (§5a);
    /// 4. **every committed weight ROOT and scale**: Wq/Wo/Wk/Wv, gate/up/down
    ///    per layer, and W_unemb;
    /// 5. **the committed embedding row**, against the prefill's committed x0
    ///    row `pos`;
    /// 6. **every committed K/V cache ROOT**, per layer per kv-group.
    ///
    /// (5) and (6) are DERIVED, not read: the prefill commits neither its x0 row
    /// alone (it commits the whole `S × d_model` block) nor its K/V at all (K/V
    /// are commit-nothing activations there, proven by chained casts off the
    /// projections). So this re-commits the prefill's own values in the decode's
    /// layout — the prefill stores K row-major `S × dh` and the cache is
    /// `dh × S`, so the K comparison goes through [`prefill_kt`] — and compares
    /// Merkle roots. That is why the signature carries a `&LigeroPcs`: round 9's
    /// writeup assumed the roots were already in hand on both sides, and for the
    /// caches they are not.
    ///
    /// Cost is therefore one commit per cache tensor per layer plus one over a
    /// single embedding row — i.e. of the same order as the decode's own cache
    /// commits, paid once per step by whoever is checking, and nothing on the
    /// prover's critical path. Nothing here touches the Fiat–Shamir transcript:
    /// this is a caller-side predicate, not part of the argument.
    ///
    /// # A masked-cache-tail edit is REFUSED
    ///
    /// Rows of the cache strictly above `pos` are zeroed by the causal mask, so
    /// an edit to them provably cannot change this step's answer (round 9
    /// measured exactly that, twice over: `vf` is saturated at fp8 E4M3's finest
    /// `2^-9` so the tail cannot move `attn_frac`, and the requant fold is
    /// scale-invariant in `attn_frac` anyway). Refusing them is therefore
    /// STRICTER than answer-equality, deliberately:
    ///
    ///   * the predicate's subject is the DATA — a cache the prefill never
    ///     produced is not the prefill's cache, whatever today's mask does with
    ///     it — and a root comparison has no notion of a live row, which is the
    ///     point: no per-row liveness logic to get wrong when the mask changes;
    ///   * the two reasons the tail is inert are arguments about the current
    ///     softmax fold and the current fp8 format, not gates. A predicate that
    ///     depends on them would overclaim in exactly the way this fix exists to
    ///     remove.
    ///
    /// The price is a false negative for an honest caller who pads the unused
    /// tail differently from the prefill (zeros rather than the prefill's own
    /// projections, say). Such a caller must pass the prefill's cache through
    /// unedited — which [`build_from_prefill`] does. Gated by
    /// [`tests::a_cache_row_the_prefill_never_produced_is_refused_live_or_masked`],
    /// whose masked-tail half exists so that a future reader cannot assume the
    /// other answer.
    ///
    /// # What it still does NOT catch
    ///
    /// See `CONTINUES_BINDING.md`. In short: it compares this struct's roots,
    /// so it inherits whatever the struct's fields say — it is a check between
    /// two models a caller HOLDS, not a check on a serialized proof; and it says
    /// nothing about the prefill itself being honest, nor about the
    /// prover-supplied RoPE/SiLU tables and the derived-mask family (§7c), which
    /// are the decode ARGUMENT's business and not this predicate's.
    pub fn continues(
        &self,
        pcs: &LigeroPcs,
        prefill: &crate::stark::model::faithful_ext::FaithfulModel,
        pos: usize,
    ) -> bool {
        let (d, fd) = (self.dims, prefill.dims);
        let (nm, nd, ns) = (fd.n_model_vars, fd.n_dim_vars, fd.n_s_vars);
        let (dm, dh, s) = (1usize << nm, 1usize << nd, 1usize << ns);
        if pos >= s || self.layers.len() != prefill.layers.len() {
            return false;
        }
        // The decode's cache spans the prefill's window, and the row it claims
        // to be is the row it was asked about.
        if (d.n_model_vars, d.n_dim_vars, d.n_cache_vars, d.n_ff_vars, d.n_vocab_vars, d.n_q_heads, d.n_kv_heads, d.pos)
            != (nm, nd, ns, fd.n_ff_vars, fd.n_vocab_vars, fd.n_q_heads, fd.n_kv_heads, pos)
        {
            return false;
        }
        if self.declared_scales() != inherited_scales(prefill, pos) {
            return false;
        }
        if self.w_unemb.s != prefill.w_unemb.s || self.w_unemb.c.root != prefill.w_unemb.c.root {
            return false;
        }
        for (dl, pl) in self.layers.iter().zip(prefill.layers.iter()) {
            // The two declared fracs `DecodeScales` does not carry. Both are
            // reductions over the cache and Wo, so an honest continuation over
            // an identical cache reproduces them — asserted independently by
            // `the_honest_continuation_reproduces_every_parameter_the_decode_verifier_reads`.
            if (dl.attn_wit.attn_frac, dl.attn_wit.x2_frac) != (pl.attn_wit.attn_frac, pl.attn_wit.x2_frac) {
                return false;
            }
            let fused = [
                (&dl.wq, &pl.wq), (&dl.wo, &pl.wo), (&dl.wk, &pl.wk), (&dl.wv, &pl.wv),
            ];
            if fused.iter().any(|(a, b)| a.s != b.s || a.c.root != b.c.root) {
                return false;
            }
            let plain = [(&dl.gate, &pl.gate), (&dl.up, &pl.up), (&dl.down, &pl.down)];
            if plain.iter().any(|(a, b)| a.s != b.s || a.c.root != b.c.root) {
                return false;
            }
        }
        // The embedding row: the prefill commits the whole S×dm block, so the
        // comparable commitment is the one over its row `pos`.
        if commit_evals(pcs, &prefill.x0_evals[pos * dm..(pos + 1) * dm], nm).1.root != self.x0_c.root {
            return false;
        }
        // The caches. Committed by the decode, commit-nothing in the prefill.
        for (dl, pl) in self.layers.iter().zip(prefill.layers.iter()) {
            if dl.kt_c.len() != pl.attn_wit.kv.len() || dl.v_c.len() != pl.attn_wit.kv.len() {
                return false;
            }
            for (g, k) in pl.attn_wit.kv.iter().enumerate() {
                let want = |fp8: &[Fp8]| {
                    commit_evals(pcs, &fp8.iter().map(|q| q.to_field::<B>()).collect::<Vec<B>>(), nd + ns).1.root
                };
                // BOTH SIDES of the step. An honest continuation at row `pos`
                // rewrites slot `pos` with the value the prefill already has
                // there (`decode_step_is_bit_equal_to_the_prefill_row`), so the
                // inherited cache and the spliced one are the same tensor and
                // both must be the prefill's.
                let want_kt = want(&prefill_kt(&k.k_fp8, dh, s));
                let want_v = want(&k.v_fp8);
                if dl.kt_c[g].s != 0 || dl.kt_c[g].c.root != want_kt {
                    return false;
                }
                if dl.v_c[g].s != 0 || dl.v_c[g].c.root != want_v {
                    return false;
                }
                if dl.kt_in.len() != pl.attn_wit.kv.len() || dl.v_in.len() != pl.attn_wit.kv.len() {
                    return false;
                }
                if dl.kt_in[g].c.root != want_kt || dl.v_in[g].c.root != want_v {
                    return false;
                }
            }
        }
        true
    }
}

/// The prefill's K for one kv-group, in the DECODE CACHE's layout: the prefill
/// stores K row-major `S × dh`, the cache is `dh × S`.
///
/// One definition, shared by [`build_from_prefill`] (which feeds it to the
/// decode forward) and [`DecodeModel::continues`] (which commits it to compare
/// roots). They must agree — a transposition convention that drifted between
/// the builder and the checker would make every honest step fail to continue.
pub fn prefill_kt(k_fp8: &[Fp8], dh: usize, s: usize) -> Vec<Fp8> {
    (0..dh).flat_map(|d| (0..s).map(move |p| k_fp8[p * dh + d])).collect()
}

/// Build a synthetic single-head decode model: random new-token embedding + random
/// weights + random past KV caches (per layer), run the faithful decode forward.
pub fn build_synthetic<R: ark_std::rand::Rng>(
    pcs: &LigeroPcs,
    dims: DecodeDims,
    n_layers: usize,
    rng: &mut R,
) -> DecodeModel {
    use ark_ff::UniformRand;
    let (nm, nd, nc, nf) = (dims.n_model_vars, dims.n_dim_vars, dims.n_cache_vars, dims.n_ff_vars);
    let (dm, dh, sc, dff) = (1usize << nm, 1usize << nd, 1usize << nc, 1usize << nf);
    let vocab = 1usize << dims.n_vocab_vars;
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);

    let x0_bf16: Vec<Bf16> = (0..dm).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
    let layer_fp8: Vec<DecodeLayerFp8> = (0..n_layers)
        .map(|_| {
            let (s_wq, wq) = rand_fused(nq, dm * dh, 0.2, rng);
            let (s_wo, wo) = rand_fused(nq, dh * dm, 0.2, rng);
            let (s_wk, wk) = rand_fused(nkv, dm * dh, 0.2, rng);
            let (s_wv, wv) = rand_fused(nkv, dm * dh, 0.2, rng);
            let (s_gate, gate) = rand_fp8(dm * dff, 0.1, rng);
            let (s_up, up) = rand_fp8(dm * dff, 0.1, rng);
            let (s_down, down) = rand_fp8(dff * dm, 0.1, rng);
            let past_kt = (0..nkv)
                .map(|_| (0..dh * sc).map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 0.5)).collect())
                .collect();
            let past_v = (0..nkv)
                .map(|_| (0..sc * dh).map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 0.5)).collect())
                .collect();
            DecodeLayerFp8 {
                wq, s_wq, wo, s_wo, wk, s_wk, wv, s_wv, gate, s_gate, up, s_up, down, s_down, past_kt, past_v,
                attn_scales: None, mlp_scales: None,
            }
        })
        .collect();
    let (s_unemb, unemb_fp8) = rand_fp8(dm * vocab, 0.2, rng);
    assemble_decode(pcs, dims, &x0_bf16, layer_fp8, unemb_fp8, s_unemb, None)
}

/// Build the decode step for position `pos` of an already-run PREFILL model,
/// off that model's own weights and its own per-layer K/V.
///
/// This is the fixture the module header asked for: one set of weights driving
/// both spines. The caches handed to the decode forward are the prefill's
/// `k_fp8` (transposed to `dh × S`) and `v_fp8` — so the only thing decode
/// recomputes is row `pos` itself, which it splices back over the prefill's own
/// value. At `pos = S-1` the cache is exactly full, so no padding convention
/// enters. See [`tests::decode_step_is_bit_equal_to_the_prefill_row`] for what
/// this fixture is FOR, and for what it found.
pub fn build_from_prefill(
    pcs: &LigeroPcs,
    m: &crate::stark::model::faithful_ext::FaithfulModel,
    pos: usize,
) -> DecodeModel {
    build_from_prefill_inner(pcs, m, pos, true)
}

/// [`build_from_prefill`] WITHOUT the scale inheritance — the decode step this
/// module built before the scales were threaded. Kept as the negative control
/// for [`tests::decode_without_the_inherited_scales_disagrees_with_prefill`]:
/// it is what proves the inheritance is load-bearing rather than decorative.
#[cfg(test)]
fn build_from_prefill_uninherited(
    pcs: &LigeroPcs,
    m: &crate::stark::model::faithful_ext::FaithfulModel,
    pos: usize,
) -> DecodeModel {
    build_from_prefill_inner(pcs, m, pos, false)
}

fn build_from_prefill_inner(
    pcs: &LigeroPcs,
    m: &crate::stark::model::faithful_ext::FaithfulModel,
    pos: usize,
    inherit: bool,
) -> DecodeModel {
    let fd = m.dims;
    assert!(!m.layers.is_empty(), "build_from_prefill needs at least one layer to read x0 from");
    let (nm, nd, ns) = (fd.n_model_vars, fd.n_dim_vars, fd.n_s_vars);
    let (dm, dh, s) = (1usize << nm, 1usize << nd, 1usize << ns);
    assert!(pos < s, "pos {pos} outside the prefill window 2^{ns}");
    let dims = DecodeDims {
        n_model_vars: nm,
        n_dim_vars: nd,
        n_cache_vars: ns,
        n_ff_vars: fd.n_ff_vars,
        n_vocab_vars: fd.n_vocab_vars,
        n_q_heads: fd.n_q_heads,
        n_kv_heads: fd.n_kv_heads,
        pos,
    };

    // x0 = the prefill's embedding row `pos`. Layer 0's `x_real` IS
    // `x0_bf16.dequantize()`, and bf16 → f64 → bf16 is the identity; the assert
    // below is what makes that a checked fact rather than a comment.
    let x0_bf16: Vec<Bf16> =
        m.layers[0].attn_wit.x_real[pos * dm..(pos + 1) * dm].iter().map(|&v| Bf16::quantize(v)).collect();
    for (i, q) in x0_bf16.iter().enumerate() {
        assert_eq!(q.to_field::<B>(), m.x0_evals[pos * dm + i], "x0 round-trip at column {i}");
    }

    // ONE definition of what inheritance means, shared with `continues`.
    let want = inherited_scales(m, pos);
    let layer_fp8: Vec<DecodeLayerFp8> = m
        .layers
        .iter()
        .zip(want.layers.iter())
        .map(|(l, &(a_sc, m_sc))| DecodeLayerFp8 {
            wq: l.wq.fp8.clone(), s_wq: l.wq.s,
            wo: l.wo.fp8.clone(), s_wo: l.wo.s,
            wk: l.wk.fp8.clone(), s_wk: l.wk.s,
            wv: l.wv.fp8.clone(), s_wv: l.wv.s,
            gate: l.gate.fp8.clone(), s_gate: l.gate.s,
            up: l.up.fp8.clone(), s_up: l.up.s,
            down: l.down.fp8.clone(), s_down: l.down.s,
            // Kᵀ: the prefill stores K row-major S×dh; the cache is dh×S.
            past_kt: l.attn_wit.kv.iter().map(|k| prefill_kt(&k.k_fp8, dh, s)).collect(),
            past_v: l.attn_wit.kv.iter().map(|k| k.v_fp8.clone()).collect(),
            // THE CONTINUATION: every dynamic scale is a max over the whole
            // activation tensor, so a one-row forward reduces a different one.
            // Inherit the prefill's instead of re-reducing.
            attn_scales: inherit.then_some(a_sc),
            mlp_scales: inherit.then_some(m_sc),
        })
        .collect();

    let fs = inherit.then_some(want.final_norm);
    assemble_decode(pcs, dims, &x0_bf16, layer_fp8, m.w_unemb.fp8.clone(), m.w_unemb.s, fs)
}

/// Assemble a decode step: commit `x0`, run the faithful decode forward layer by
/// layer (attention half over the spliced cache → MLP half), then the final
/// RMSNorm + fp8 unembed.
pub fn assemble_decode(
    pcs: &LigeroPcs,
    dims: DecodeDims,
    x0_bf16: &[Bf16],
    layer_fp8: Vec<DecodeLayerFp8>,
    unemb_fp8: Vec<Fp8>,
    s_unemb: i32,
    final_scales: Option<FinalScales>,
) -> DecodeModel {
    let (nm, nd, nc, nf) = (dims.n_model_vars, dims.n_dim_vars, dims.n_cache_vars, dims.n_ff_vars);
    let dm = 1usize << nm;
    let x0_mat = Matrix::new(x0_bf16.iter().map(|q| q.to_field::<B>()).collect(), 0, nm);
    let (x0_prover, x0_c) = commit_evals(pcs, &x0_mat.evals, nm);

    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    let mut layers = Vec::with_capacity(layer_fp8.len());
    let mut x_bf16 = x0_bf16.to_vec();
    for lf in layer_fp8 {
        let DecodeLayerFp8 {
            wq: wq_fp8, s_wq, wo: wo_fp8, s_wo, wk: wk_fp8, s_wk, wv: wv_fp8, s_wv,
            gate: gate_fp8, s_gate, up: up_fp8, s_up, down: down_fp8, s_down, past_kt, past_v,
            attn_scales, mlp_scales,
        } = lf;

        // attention half forward (x → x2), splicing the fresh cache rows.
        let heads_fp8: Vec<dec::HeadFp8> = (0..nq).map(|h| dec::HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
        let kv_fp8: Vec<dec::KvFp8> = (0..nkv).map(|g| dec::KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv, past_kt: &past_kt[g], past_v: &past_v[g] }).collect();
        let w_fp8 = dec::DecodeFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let attn_wit = dec::forward_with_scales(&x_bf16, &w_fp8, dims.pos, nm, nd, nc, nq, nkv, attn_scales);
        let x2_bf16 = attn_wit.x2_out.clone();
        drop(heads_fp8);
        drop(kv_fp8);

        // MLP half forward (x2 → x3).
        let mlp_fp8 = mlp::MlpFp8Weights { gate: &gate_fp8, s_gate, up: &up_fp8, s_up, down: &down_fp8, s_down };
        let mlp_wit = mlp::forward_with_scales(&x2_bf16, &mlp_fp8, 0, nm, nf, mlp_scales);
        x_bf16 = mlp_wit.x3_out.clone();

        let kt_o: Vec<OwnedW> = (0..nkv).map(|g| owned(pcs, attn_wit.kv[g].kt_c_fp8.clone(), nd, nc, 0)).collect();
        let v_o: Vec<OwnedW> = (0..nkv).map(|g| owned(pcs, attn_wit.kv[g].v_c_fp8.clone(), nc, nd, 0)).collect();
        // The INHERITED caches, committed as their own tensors. `ponytail:` this
        // re-commits data the previous step already committed — Ligero's
        // commitment is deterministic, so the roots coincide and [`continues`]
        // can memcmp them. Carrying the previous step's `LigeroProverState`
        // forward instead would halve the cache commits; do that when a decode
        // chain is on a measured path (it is example/test-only today).
        let kt_i: Vec<OwnedW> = (0..nkv).map(|g| owned(pcs, past_kt[g].clone(), nd, nc, 0)).collect();
        let v_i: Vec<OwnedW> = (0..nkv).map(|g| owned(pcs, past_v[g].clone(), nc, nd, 0)).collect();
        layers.push(DecodeLayer {
            wq: fused_owned(pcs, wq_fp8, nm, nd, s_wq),
            wo: fused_owned(pcs, wo_fp8, nd, nm, s_wo),
            wk: fused_owned(pcs, wk_fp8, nm, nd, s_wk),
            wv: fused_owned(pcs, wv_fp8, nm, nd, s_wv),
            kt_c: kt_o, v_c: v_o, kt_in: kt_i, v_in: v_i,
            gate: owned(pcs, gate_fp8, nm, nf, s_gate),
            up: owned(pcs, up_fp8, nm, nf, s_up),
            down: owned(pcs, down_fp8, nf, nm, s_down),
            attn_wit,
            mlp_wit,
        });
    }

    // Final RMSNorm + fp8 unembed (1 row).
    let x_final_bf16 = x_bf16;
    let x_final_evals: Vec<B> = x_final_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = x_final_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = final_scales.map_or_else(|| bf16_vec_frac(&x_final_bf16).max(1), |f| f.in_frac);
    let rms_final = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let ss: B = x_final_evals.iter().map(|&v| v * v).sum();
    let s_field = ss * pow2::<B>(-(nm as i32)) + eps_field;
    let s_real = x_final_real.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
    let rmv = rms_final.prove_rsqrt_at(s_field, s_real, ms_frac);
    let rf: B = crate::wide::fixed_point_to_field(false, rmv, rms_final.r_frac);
    let nf_wide: Vec<B> = x_final_evals.iter().map(|&v| v * rf).collect();
    let frac_wide_final = inf + rms_final.r_frac;
    let nf_bf16: Vec<Bf16> = cast::cast_values(&nf_wide, frac_wide_final);
    let (s_a_nf, nf_op_fp8): (i32, Vec<Fp8>) = match final_scales {
        Some(f) => (f.s_a_nf, cast::rescale_values_at(&nf_bf16, f.s_a_nf)),
        None => cast::rescale_values(&nf_bf16, RESCALE_TARGET),
    };
    let nf_op_mat = Matrix::new(nf_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), 0, nm);

    let w_unemb = owned(pcs, unemb_fp8, nm, dims.n_vocab_vars, s_unemb);
    let product = crate::matmul::matmul(&nf_op_mat, &w_unemb.mat);
    let logits_frac = (FP8_PRODUCT_FRAC_BITS as i32 + s_a_nf + s_unemb) as u32;
    let inv = pow2::<B>(-(s_a_nf + s_unemb));
    let logits_wide: Vec<B> = product.evals.iter().map(|&p| p * inv).collect();
    let logits_bf16: Vec<Bf16> = cast::cast_values(&logits_wide, logits_frac);

    DecodeModel {
        dims, x0_evals: x0_mat.evals, x0_prover, x0_c, layers, rms_final, x_final_evals, x_final_real, nf_wide,
        nf_bf16, frac_wide_final, s_a_nf, nf_op_fp8, nf_op_mat, w_unemb, logits_wide, logits_bf16, logits_frac,
    }
}

#[cfg(test)]
mod tests;
