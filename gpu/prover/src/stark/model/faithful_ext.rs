//! STARK bet, chatbot increment 4 — the FAITHFUL model spine (#34b): assemble the
//! faithful GQA attention half and the faithful multi-row MLP half into a full
//! prompt decode forward and prove logits → committed embedding, commit-nothing.
//!
//! Forward (all S causal positions, real `stark::forward` numerics):
//!   x0 = embed(tokens)                                   [committed]
//!   for each layer: x2 = x + attn(x);  x3 = x2 + MLP(x2) [x virtual]
//!   nf = RMSNorm(x_final);  logits = bf16(fp8(nf)·W_unemb·2^-scale)
//! Backward reduction: a logits claim reduces through the fp8 unembed + final
//! RMSNorm to the last layer's x3 claim, then down the layer chain — each layer's
//! returned x-claim IS the previous layer's x3 claim, the residual stream chaining
//! backward while inference ran forward (no gluing argument needed) — to x0, which
//! is opened against the committed embedding. Only x0 + every weight are committed;
//! every interior residual/activation is virtual.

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
use crate::stark::attn::faithful_ext as attn;
use crate::stark::mlp::faithful_ext as mlp;
use crate::stark::layer_ext::bf16_vec_frac;
use crate::stark::mlp::ext::{prove_chained_matmul_ext, verify_chained_matmul_ext, ChainedMatmulExtProof};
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

/// Divide a public pow2 unscale back out of an extension claim.
fn unscale_ext(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(pow2::<B>(s)), point: c.point }
}

#[derive(Clone, Copy)]
pub struct FaithfulDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_ff_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

/// An owned committed fp8 weight (field Matrix + Ligero state + scale + fp8 vals).
pub struct OwnedW {
    pub fp8: Vec<Fp8>,
    pub mat: Matrix<B>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
    pub s: i32,
}

impl OwnedW {
    fn mlp_cw(&self) -> mlp::Cw<'_> {
        mlp::Cw { mat: &self.mat, prover: &self.prover, c: &self.c, s: self.s }
    }
}

/// A FUSED committed attention weight-type: per-head fp8 (for the forward) +
/// per-head field Matrices (for the sumcheck) + ONE Ligero commitment over all
/// heads stacked + the shared per-tensor scale + head-index var count.
pub struct FusedOwnedW {
    pub fp8: Vec<Vec<Fp8>>,
    pub mats: Vec<Matrix<B>>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}
impl FusedOwnedW {
    fn fused_w(&self) -> attn::FusedW<'_> {
        attn::FusedW { heads: &self.mats, prover: &self.prover, c: &self.c, s: self.s, n_head_vars: self.n_head_vars }
    }
    fn cwv(&self) -> attn::CwV<'_> {
        attn::CwV { c: &self.c, s: self.s, n_head_vars: self.n_head_vars }
    }
}

/// One layer's owned weights + built forward witnesses. Attention weights are
/// fused (all heads of a type committed once); MLP weights are single matrices.
pub struct LayerStore {
    pub wq: FusedOwnedW,
    pub wo: FusedOwnedW,
    pub wk: FusedOwnedW,
    pub wv: FusedOwnedW,
    pub gate: OwnedW,
    pub up: OwnedW,
    pub down: OwnedW,
    pub attn_wit: attn::AttnFaithfulWitness,
    pub mlp_wit: mlp::MlpFaithfulWitness,
}

/// The full faithful model: committed embedding, per-layer stores, final-norm +
/// fp8-unembed witness.
pub struct FaithfulModel {
    pub dims: FaithfulDims,
    /// **The declared RoPE config — a PUBLIC statement field, not a witness.**
    ///
    /// The verifier derives the cos/sin tables from this. It used to read the
    /// tables themselves out of `layer.attn_wit`, which red team round 10 broke
    /// by proving a prefill under the identity rotation (RoPE switched off).
    /// `theta_base` and the Llama-3 frequency remap genuinely vary per
    /// checkpoint, so unlike the causal mask this cannot be a pure function of
    /// the dims — it is a declaration an auditor reads off the model card, in
    /// exactly the sense `zkml_verifier::sound_inference`'s `RopeStatement`
    /// already is.
    pub rope_cfg: crate::rope::RopeConfig,
    /// **The committed embedding's own frac — a PUBLIC statement field.**
    ///
    /// The anchor of [`validate_exponent_chain`], and the exact analogue of the
    /// `x0_frac` argument `resident::model::sound::validate_exponent_rows` has
    /// always taken. Every later link in the chain is DERIVED from a reveal the
    /// proof carries; this first one cannot be, because `x0` is committed and
    /// never revealed, so it is a declaration — the same trust class as `dims`
    /// and the commitments themselves, and an auditor reads it off the model
    /// card beside them. Lying about it does not buy the wraparound alias on its
    /// own: it forces layer 0's RMSNorm to run at the declared frac against the
    /// buffer the x0 opening pins, which is exactly the statement it makes.
    pub x0_frac: u32,
    // committed embedding x0 (S×dm).
    pub x0_evals: Vec<B>,
    pub x0_prover: LigeroProverState<B>,
    pub x0_c: LigeroCommitment,
    pub layers: Vec<LayerStore>,
    // final RMSNorm + fp8 unembed.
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

/// The attention-half proof for a layer: the serial oracle or the RLC-batched
/// variant (selected by [`attn::attn_batch_enabled`]). Both reduce x2 → x
/// identically; only the transcript order differs.
pub enum AttnProofExt {
    Serial(attn::AttnFaithfulProofExt),
    Batched(attn::AttnFaithfulBatchedProofExt),
}

pub struct LayerProofExt {
    pub mlp: mlp::MlpFaithfulProofExt,
    pub attn: AttnProofExt,
}

pub struct FaithfulModelProofExt {
    pub logits_cast: CastProof<B, Bf16>,
    pub unembed: ChainedMatmulExtProof,
    pub nf_rescale: RescaleProof<B, Bf16, Fp8>,
    pub nf_cast: CastProof<B, Bf16>,
    pub final_norm: RmsNormMatrixProofExt,
    pub layers: Vec<LayerProofExt>,
}

/// Prover: reduce a logits claim down to the committed x0 embedding claim.
pub fn prove_faithful_model_ext(
    pcs: &LigeroPcs,
    m: &FaithfulModel,
    logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, FaithfulModelProofExt) {
    let d = m.dims;
    let (ns, nm) = (d.n_s_vars, d.n_model_vars);

    // logits = bf16(wide), wide = nf_op·W_unemb·2^-(s_a_nf+s_unemb).
    let (wide_claim, logits_cast) = prove_chained_ext::<Bf16>(
        &m.logits_wide, &m.logits_bf16, ns + d.n_vocab_vars, m.logits_frac, logits_claim, transcript,
    );
    let product_claim = unscale_ext(wide_claim, m.s_a_nf + m.w_unemb.s);
    let (nf_op_claim, unembed) =
        prove_chained_matmul_ext(pcs, &m.nf_op_mat, &m.w_unemb.mat, &m.w_unemb.prover, &product_claim, transcript);
    // nf_op = fp8(nf·2^s_a) → nf; nf = bf16(x_final·r) → wide; rmsnorm → x_final.
    let (nf_claim, nf_rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(
        &m.nf_bf16, m.s_a_nf, &m.nf_op_fp8, ns + nm, &nf_op_claim, transcript,
    );
    let (wide_nf_claim, nf_cast) =
        prove_chained_ext::<Bf16>(&m.nf_wide, &m.nf_bf16, ns + nm, m.frac_wide_final, &nf_claim, transcript);
    let (mut claim, final_norm) =
        prove_rmsnorm_matrix_chained_ext(&m.x_final_evals, &m.x_final_real, &m.rms_final, ns, &wide_nf_claim, transcript);

    // Chain down the layers: each returns the previous layer's x3 claim (= its x).
    let mut layer_proofs = Vec::with_capacity(m.layers.len());
    for layer in m.layers.iter().rev() {
        let mlp_w = mlp::MlpWeights {
            gate: &layer.gate.mlp_cw(),
            up: &layer.up.mlp_cw(),
            down: &layer.down.mlp_cw(),
        };
        let attn_w = attn::AttnWeights {
            wq: layer.wq.fused_w(), wo: layer.wo.fused_w(), wk: layer.wk.fused_w(), wv: layer.wv.fused_w(),
        };

        // x3 → x2 (MLP half), x2 → x (attention half). The attention half runs the
        // RLC-batched prover when ZKML_ATTN_BATCH is set (else the serial oracle).
        let (x2_claim, mlp_p) = mlp::prove_mlp_faithful_ext(pcs, &layer.mlp_wit, &mlp_w, &claim, transcript);
        let (x_claim, attn_p) = if attn::attn_batch_enabled() {
            let (c, p) = attn::prove_attn_faithful_batched_ext(pcs, &layer.attn_wit, &attn_w, &x2_claim, transcript);
            (c, AttnProofExt::Batched(p))
        } else {
            let (c, p) = attn::prove_attn_faithful_ext(pcs, &layer.attn_wit, &attn_w, &x2_claim, transcript);
            (c, AttnProofExt::Serial(p))
        };
        claim = x_claim;
        layer_proofs.push(LayerProofExt { mlp: mlp_p, attn: attn_p });
    }

    (claim, FaithfulModelProofExt { logits_cast, unembed, nf_rescale, nf_cast, final_norm, layers: layer_proofs })
}

/// THE CHAIN ROW of the validation preamble — the host `_ext` family's
/// `resident::model::sound::validate_exponent_rows`, reduced to the one row the
/// half verifiers cannot pay for themselves.
///
/// Every RMSNorm in this model declares the frac of the buffer it normalizes,
/// and until now nothing related that declaration to the buffer. The resident
/// family has walked this chain since VERIFIER-BOUNDARY #2 and states why in
/// one line: with `in_frac` free a prover picks one at which the TRUE,
/// sum-check-bound `sum_sq` decodes to a field-wraparound ALIAS, and
/// `check_rsqrt_approx` then certifies an `r` for the alias. MEASURED at 16
/// rows on the resident path: every row accepted, row 0's scale moved 3046x.
/// The forgery is not a witness patch — the whole forward is BUILT at the
/// declared frac, every sum-check is true, and only a check on the parameter
/// can refuse it.
///
/// The walk, in FORWARD layer order (the proof list is in reduction order):
///
/// ```text
///   x0_frac  ->  layer 0 attn.rms.in_frac
///                    |  x2 = the attention half's bf16 cast reveal
///                    v
///                layer 0 mlp.rms2.in_frac
///                    |  x3 = the MLP half's bf16 cast reveal
///                    v
///                layer 1 attn.rms.in_frac  ->  ...  ->  rms_final.in_frac
/// ```
///
/// Each arrow is [`crate::stark::layer_ext::revealed_in_frac`] — the ALPHABET
/// frac of the producing cast's revealed TARGETS, which is a FORMAT read of a
/// TOTAL reveal and so cannot be aliased. `x0_frac` is the statement's own
/// declaration; see [`FaithfulModel::x0_frac`].
///
/// It absorbs nothing, so the Fiat–Shamir image is byte-identical.
fn validate_exponent_chain(m: &FaithfulModel, proof: &FaithfulModelProofExt) -> bool {
    use crate::stark::layer_ext::revealed_in_frac;
    let nl = m.layers.len();
    let mut x_frac = m.x0_frac;
    for (l, layer) in m.layers.iter().enumerate() {
        let lp = &proof.layers[nl - 1 - l]; // reduction order -> layer order
        if layer.attn_wit.rms.in_frac != x_frac {
            return false;
        }
        let x2_cast = match &lp.attn {
            AttnProofExt::Serial(p) => &p.x2_cast,
            AttnProofExt::Batched(p) => &p.x2_cast,
        };
        if layer.mlp_wit.rms2.in_frac != revealed_in_frac(x2_cast) {
            return false;
        }
        x_frac = revealed_in_frac(&lp.mlp.x3_cast);
    }
    m.rms_final.in_frac == x_frac
}

/// Verifier: mirror the reduction, returning the x0 claim (opened by the caller
/// against the committed embedding). Public per-layer parameters are read from
/// the model's stored witnesses (all public: commitments, scales, fracs, tables,
/// per-row denominators, mask, rope) — the standard commit-nothing proof params.
pub fn verify_faithful_model_ext(
    pcs: &LigeroPcs,
    m: &FaithfulModel,
    logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &FaithfulModelProofExt,
) -> Option<EvalClaim<E>> {
    let d = m.dims;
    let (ns, nm) = (d.n_s_vars, d.n_model_vars);
    if proof.layers.len() != m.layers.len() {
        return None;
    }
    // THE VALIDATION PREAMBLE, before any sub-proof replays — which is the shape
    // the resident family has and this one did not.
    if !validate_exponent_chain(m, proof) {
        return None;
    }
    macro_rules! ftr {
        ($e:expr, $($m:tt)*) => {
            match $e {
                Some(v) => v,
                None => {
                    if crate::runtime::flag("ZKML_FAITHFUL_TRACE") {
                        eprintln!("[FAITHFUL_TRACE] None at {}", format_args!($($m)*));
                    }
                    return None;
                }
            }
        };
    }

    let wide_claim =
        ftr!(verify_chained_ext::<Bf16>(logits_claim, ns + d.n_vocab_vars, m.logits_frac, transcript, &proof.logits_cast).ok(), "logits_cast");
    let product_claim = unscale_ext(wide_claim, m.s_a_nf + m.w_unemb.s);
    let nf_op_claim = ftr!(verify_chained_matmul_ext(
        pcs, ns, nm, d.n_vocab_vars, &m.w_unemb.c, &product_claim, transcript, &proof.unembed,
    ), "unembed matmul");
    // A2 (soundness): pin the final-norm operand cast to the PUBLIC `m.s_a_nf`,
    // the same scale this verifier just spent in `unscale_ext(.., m.s_a_nf +
    // m.w_unemb.s)`. Taken from the proof it is free, and a shift absorbed by
    // `w_unemb.s` leaves the claim arithmetic identical.
    let nf_claim = ftr!(verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &nf_op_claim, ns + nm, m.s_a_nf, transcript, &proof.nf_rescale,
    )
    .ok(), "nf_rescale");
    let wide_nf_claim = ftr!(verify_chained_ext::<Bf16>(&nf_claim, ns + nm, m.frac_wide_final, transcript, &proof.nf_cast).ok(), "nf_cast");
    let mut claim = ftr!(verify_rmsnorm_matrix_chained_ext(&m.rms_final, ns, &wide_nf_claim, transcript, &proof.final_norm), "final_norm");

    for (idx, layer) in m.layers.iter().enumerate().rev() {
        let lp = &proof.layers[m.layers.len() - 1 - idx];
        let mlp_vw = crate::stark::mlp::ext::MlpSpineVerifyWeightsExt {
            wgate_c: &layer.gate.c, s_gate: layer.gate.s, wup_c: &layer.up.c, s_up: layer.up.s,
            wdown_c: &layer.down.c, s_down: layer.down.s, s_a_n2: layer.mlp_wit.s_a_n2,
        };
        let mlp_vp = mlp::MlpFaithfulVerify {
            mlp_vw: &mlp_vw, table: &layer.mlp_wit.table, n_s_vars: ns, n_model_vars: nm, n_ff_vars: d.n_ff_vars,
            prod_frac: layer.mlp_wit.prod_frac, s_a_prod: layer.mlp_wit.s_a_prod, frac_wide: layer.mlp_wit.frac_wide,
            x3_frac: layer.mlp_wit.x3_frac, rms2: layer.mlp_wit.rms2,
        };
        let x2_claim = ftr!(mlp::verify_mlp_faithful_ext(pcs, &mlp_vp, &claim, transcript, &lp.mlp), "mlp layer {idx}");

        // Build the (public) attention verify params — commitments/scales, the
        // per-head/group cast fracs, and the per-row softmax denominators are all
        // public proof parameters, read here from the stored witness.
        let w = &layer.attn_wit;
        let qk_proj_frac_q: Vec<u32> = w.heads.iter().map(|h| h.qk_proj_frac_q).collect();
        let qk_proj_frac_k: Vec<u32> = w.kv.iter().map(|k| k.qk_proj_frac_k).collect();
        let v_proj_frac: Vec<u32> = w.kv.iter().map(|k| k.v_proj_frac).collect();
        let sum_exp_int: Vec<Vec<u128>> = w.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
        let sum_exp_field: Vec<Vec<B>> = w.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
        let attn_vp = attn::AttnFaithfulVerify {
            wq: layer.wq.cwv(), wo: layer.wo.cwv(), wk: layer.wk.cwv(), wv: layer.wv.cwv(),
            s_a_n1: w.s_a_n1, rms: w.rms, n_s_vars: w.n_s_vars,
            n_model_vars: w.n_model_vars, n_dim_vars: w.n_dim_vars, n_q_heads: w.n_q_heads, n_kv_heads: w.n_kv_heads,
            x2_frac: w.x2_frac, frac_wide: w.frac_wide, qk_proj_frac_q: &qk_proj_frac_q,
            qk_proj_frac_k: &qk_proj_frac_k, v_proj_frac: &v_proj_frac,
            rope_cfg: &m.rope_cfg,
            sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, attn_frac: w.attn_frac,
        };
        claim = match &lp.attn {
            AttnProofExt::Serial(pr) => ftr!(attn::verify_attn_faithful_ext(pcs, &attn_vp, &x2_claim, transcript, pr), "attn serial layer {idx}"),
            AttnProofExt::Batched(pr) => {
                ftr!(attn::verify_attn_faithful_batched_ext(pcs, &attn_vp, &x2_claim, transcript, pr), "attn batched layer {idx}")
            }
        };
    }
    Some(claim)
}

// ---------------------------------------------------------------------------
// Assembly (shared by the synthetic and real-weight builders): run the faithful
// forward layer by layer from committed weights + a committed embedding, then the
// final RMSNorm + fp8 unembed, producing the full `FaithfulModel`.
// ---------------------------------------------------------------------------

/// Commit a matrix. GPU-resident (`commit_gpu`) under a cuda feature so the
/// resident-handle restrict/open paths engage AND the commit runs on the GPU
/// (bit-exact with the CPU commit); plain CPU commit otherwise. Timed under the
/// amortized weight-commit stage.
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
fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    commit_evals(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}

/// A committed fp8 weight from raw fp8 values + scale (single matrix, e.g. MLP).
fn owned(pcs: &LigeroPcs, fp8: Vec<Fp8>, n_r: usize, n_c: usize, s: i32) -> OwnedW {
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    let (prover, c) = commit(pcs, &mat);
    OwnedW { fp8, mat, prover, c, s }
}

/// A FUSED committed attention weight-type from per-head fp8 (shared scale `s`):
/// stack the heads (`fused[h*wl+i]=head_h[i]`) and commit ONCE.
fn fused_owned(pcs: &LigeroPcs, fp8: Vec<Vec<Fp8>>, n_r: usize, n_c: usize, s: i32) -> FusedOwnedW {
    let mats: Vec<Matrix<B>> =
        fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused_evals: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - fp8.len().leading_zeros()) as usize;
    let (prover, c) = commit_evals(pcs, &fused_evals, n_head_vars + n_r + n_c);
    FusedOwnedW { fp8, mats, prover, c, s, n_head_vars }
}

/// Per-layer committed weights (before the forward is run).
pub struct LayerWeights {
    pub wq: FusedOwnedW,
    pub wo: FusedOwnedW,
    pub wk: FusedOwnedW,
    pub wv: FusedOwnedW,
    pub gate: OwnedW,
    pub up: OwnedW,
    pub down: OwnedW,
}

/// Assemble a `FaithfulModel` from a committed embedding `x0`, committed per-layer
/// weights, a committed fp8 unembed, and the RoPE config. Runs the faithful
/// forward (attention half → MLP half) chaining bf16 residuals, then the final
/// RMSNorm + fp8 unembed.
fn assemble(
    pcs: &LigeroPcs,
    dims: FaithfulDims,
    x0_bf16: &[Bf16],
    x0: (LigeroProverState<B>, LigeroCommitment),
    layer_ws: Vec<LayerWeights>,
    w_unemb: OwnedW,
    rope_cfg: &crate::rope::RopeConfig,
) -> FaithfulModel {
    let (ns, nm, nd, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars);
    let (s, dm) = (1usize << ns, 1usize << nm);
    let x0_evals: Vec<B> = x0_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let (x0_prover, x0_c) = x0;

    let mut layers = Vec::with_capacity(layer_ws.len());
    let mut x_bf16 = x0_bf16.to_vec();
    for lw in layer_ws {
        let LayerWeights { wq, wo, wk, wv, gate, up, down } = lw;
        // attention half forward (x → x2). Per-head fp8 from the fused stores; the
        // scale is shared across a type's heads.
        let heads_fp8: Vec<attn::HeadFp8> = (0..dims.n_q_heads)
            .map(|h| attn::HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s })
            .collect();
        let kv_fp8: Vec<attn::KvFp8> = (0..dims.n_kv_heads)
            .map(|g| attn::KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s })
            .collect();
        let attn_fp8 = attn::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let attn_wit = attn::forward(&x_bf16, &attn_fp8, rope_cfg, ns, nm, nd, dims.n_q_heads, dims.n_kv_heads);
        let x2_bf16: Vec<Bf16> = attn_wit.x2_out.clone();
        drop(heads_fp8);
        drop(kv_fp8);

        // MLP half forward (x2 → x3).
        let mlp_fp8 = mlp::MlpFp8Weights {
            gate: &gate.fp8, s_gate: gate.s, up: &up.fp8, s_up: up.s, down: &down.fp8, s_down: down.s,
        };
        let mlp_wit = mlp::forward(&x2_bf16, &mlp_fp8, ns, nm, nf);
        x_bf16 = mlp_wit.x3_out.clone();
        drop(mlp_fp8);

        layers.push(LayerStore { wq, wo, wk, wv, gate, up, down, attn_wit, mlp_wit });
    }

    // x_final = last x3.
    let x_final_bf16 = x_bf16;
    let x_final_evals: Vec<B> = x_final_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = x_final_bf16.iter().map(|q| q.dequantize()).collect();

    // Final RMSNorm (nf = bf16(x_final·r)), matching the halves' per-row rsqrt.
    let inf = bf16_vec_frac(&x_final_bf16).max(1);
    let rms_final = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let mut nf_wide = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x_final_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * pow2::<B>(-(nm as i32)) + eps_field;
        let rr = &x_final_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rm = rms_final.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, rms_final.r_frac);
        for c in 0..dm {
            nf_wide[r * dm + c] = x_final_evals[r * dm + c] * rf;
        }
    }
    let frac_wide_final = inf + rms_final.r_frac;
    let nf_bf16: Vec<Bf16> = cast::cast_values(&nf_wide, frac_wide_final);
    let (s_a_nf, nf_op_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&nf_bf16, RESCALE_TARGET);
    let nf_op_mat = Matrix::new(nf_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // fp8 unembed: logits = bf16(nf_op·W_unemb·2^-(s_a_nf+s_unemb)).
    let product = crate::matmul::matmul(&nf_op_mat, &w_unemb.mat);
    let logits_frac = (FP8_PRODUCT_FRAC_BITS as i32 + s_a_nf + w_unemb.s) as u32;
    let inv = pow2::<B>(-(s_a_nf + w_unemb.s));
    let logits_wide: Vec<B> = product.evals.iter().map(|&p| p * inv).collect();
    let logits_bf16: Vec<Bf16> = cast::cast_values(&logits_wide, logits_frac);

    FaithfulModel {
        dims, rope_cfg: *rope_cfg, x0_frac: bf16_vec_frac(x0_bf16).max(1),
        x0_evals, x0_prover, x0_c, layers, rms_final, x_final_evals, x_final_real, nf_wide, nf_bf16,
        frac_wide_final, s_a_nf, nf_op_fp8, nf_op_mat, w_unemb, logits_wide, logits_bf16, logits_frac,
    }
}

/// A random committed fp8 weight (rows×cols) at a per-tensor pow2 scale.
fn rand_owned<R: ark_std::rand::Rng>(
    pcs: &LigeroPcs,
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    mag: f64,
    rng: &mut R,
) -> OwnedW {
    use ark_ff::UniformRand;
    let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * mag).collect();
    let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Fp8> = real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect();
    owned(pcs, fp8, n_r, n_c, s)
}

/// A random FUSED attention weight-type: `n_heads` matrices sharing ONE pow2 scale.
#[allow(clippy::too_many_arguments)]
fn rand_fused<R: ark_std::rand::Rng>(
    pcs: &LigeroPcs,
    n_heads: usize,
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    mag: f64,
    rng: &mut R,
) -> FusedOwnedW {
    use ark_ff::UniformRand;
    let reals: Vec<Vec<f64>> =
        (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * mag).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> =
        reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    fused_owned(pcs, fp8, n_r, n_c, s)
}

/// Build a synthetic faithful model (random x0 embedding + random weights).
pub fn build_synthetic<R: ark_std::rand::Rng>(
    pcs: &LigeroPcs,
    dims: FaithfulDims,
    n_layers: usize,
    rng: &mut R,
) -> FaithfulModel {
    use ark_ff::UniformRand;
    let (ns, nm, nd, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars, dims.n_ff_vars);
    let (s, dm, dh, dff) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf);
    let vocab = 1usize << dims.n_vocab_vars;

    let x0_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
    let x0_mat = Matrix::new(x0_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);
    let x0 = commit(pcs, &x0_mat);

    let layer_ws: Vec<LayerWeights> = (0..n_layers)
        .map(|_| LayerWeights {
            wq: rand_fused(pcs, dims.n_q_heads, dm, dh, nm, nd, 0.2, rng),
            wo: rand_fused(pcs, dims.n_q_heads, dh, dm, nd, nm, 0.2, rng),
            wk: rand_fused(pcs, dims.n_kv_heads, dm, dh, nm, nd, 0.2, rng),
            wv: rand_fused(pcs, dims.n_kv_heads, dm, dh, nm, nd, 0.2, rng),
            gate: rand_owned(pcs, dm, dff, nm, nf, 0.1, rng),
            up: rand_owned(pcs, dm, dff, nm, nf, 0.1, rng),
            down: rand_owned(pcs, dff, dm, nf, nm, 0.1, rng),
        })
        .collect();
    let w_unemb = rand_owned(pcs, dm, vocab, nm, dims.n_vocab_vars, 0.2, rng);

    let rope_cfg = crate::rope::RopeConfig::llama_bf16(ns, nd, 0);
    assemble(pcs, dims, &x0_bf16, x0, layer_ws, w_unemb, &rope_cfg)
}

/// Build the REAL faithful model from a loaded `StarkLlama` checkpoint. The prompt
/// occupies the first `real_len` positions of a capacity-`2^n_s_vars` window (≥
/// real_len); padding positions hold token 0 (the causal mask keeps them from
/// affecting the last real position). Commits x0 (embedding rows) + every weight,
/// runs the faithful proof-matching forward, and returns the model whose
/// `logits_bf16` row `real_len-1` should argmax to `ref_argmax`.
pub fn build_real(pcs: &LigeroPcs, m: &crate::stark::weights::StarkLlama, n_s_vars: usize) -> FaithfulModel {
    let dims = FaithfulDims {
        n_s_vars,
        n_model_vars: m.n_model_vars,
        n_dim_vars: m.n_head_vars,
        n_ff_vars: m.n_ff_vars,
        n_q_heads: m.n_q_heads,
        n_kv_heads: m.n_kv_heads,
        n_vocab_vars: m.n_vocab_vars,
    };
    let (nm, nd, nf) = (m.n_model_vars, m.n_head_vars, m.n_ff_vars);
    let (dm, seq) = (1usize << nm, 1usize << n_s_vars);
    assert!(m.real_len <= seq, "capacity 2^{n_s_vars} < real_len {}", m.real_len);
    let vocab = 1usize << m.n_vocab_vars;

    // x0 = embedding rows for the prompt tokens (padding positions → token 0).
    let mut x0_bf16: Vec<Bf16> = Vec::with_capacity(seq * dm);
    for p in 0..seq {
        let t = m.tokens.get(p).copied().unwrap_or(0);
        x0_bf16.extend_from_slice(&m.tok_emb[t * dm..(t + 1) * dm]);
    }
    let x0_mat = Matrix::new(x0_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, nm);
    let x0 = commit(pcs, &x0_mat);

    let layer_ws: Vec<LayerWeights> = m
        .layers
        .iter()
        .map(|l| LayerWeights {
            wq: fused_owned(pcs, l.wq.clone(), nm, nd, l.s_wq),
            wo: fused_owned(pcs, l.wo.clone(), nd, nm, l.s_wo),
            wk: fused_owned(pcs, l.wk.clone(), nm, nd, l.s_wk),
            wv: fused_owned(pcs, l.wv.clone(), nm, nd, l.s_wv),
            gate: owned(pcs, l.w_gate.clone(), nm, nf, l.s_gate),
            up: owned(pcs, l.w_up.clone(), nm, nf, l.s_up),
            down: owned(pcs, l.w_down.clone(), nf, nm, l.s_down),
        })
        .collect();
    let w_unemb = owned(pcs, m.w_unemb.clone(), nm, m.n_vocab_vars, m.s_unemb);
    let _ = vocab;

    // Real RoPE (theta + llama3 scaling), positions 0..seq.
    let rope_cfg = crate::rope::RopeConfig {
        theta_base: m.rope_theta,
        llama3_scaling: m.rope_scaling,
        ..crate::rope::RopeConfig::llama_bf16(n_s_vars, nd, 0)
    };
    assemble(pcs, dims, &x0_bf16, x0, layer_ws, w_unemb, &rope_cfg)
}

impl FaithfulModel {
    /// The active-vocab logits at the last real position (`row`) — the row whose
    /// argmax is the predicted next token.
    pub fn logit_row(&self, row: usize, active_vocab: usize) -> Vec<f64> {
        let vocab = 1usize << self.dims.n_vocab_vars;
        self.logits_bf16[row * vocab..row * vocab + active_vocab].iter().map(|b| b.dequantize()).collect()
    }
}

#[cfg(test)]
mod tests;
