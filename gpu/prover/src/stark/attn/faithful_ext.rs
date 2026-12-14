//! STARK bet, chatbot increment 4 — the FAITHFUL **GQA** attention half
//! (S-query prompt shape), assembling the ext primitives so the proof reproduces
//! the real `stark::forward` numerics with NO shadow:
//!   n1 = RMSNorm(x);  n1_op = fp8(n1)                       [shared over heads]
//!   per q-head h (reading kv-group g = h/group):
//!     Q_h = fp8(rope(fp8(n1_op·Wq_h)));  K_g = fp8(rope(fp8(n1_op·Wk_g)))
//!     V_g = fp8(n1_op·Wv_g)
//!     scaled_h = (Q_h·K_gᵀ)·2^-½ + causal_mask;  exp_h = wideexp(scaled_h)
//!     attn_h[i] = Σⱼ exp_{h,i,j}·V_{g,j}·Wo_h / Σⱼ exp_{h,i,j}   [per-row requant]
//!   attn = Σ_h attn_h;   x2 = bf16(x + attn)
//! Every weight (Wq/Wk/Wv/Wo) is committed fp8; K/V are PROJECTED (not committed
//! raw). The backward reduction reveals attn(ρ), splits it into per-head attn_h(ρ)
//! (whose sum the verifier checks), reduces each head's chain to the shared
//! `n1_op` operand + its opened weights, batches every n1_op claim into one, then
//! chains rescale→bf16→RMSNorm back to the `x` residual anchor.
//! Composes: multi-row RMSNorm/wide-exp/requant, general per-row RoPE, virtual
//! matmuls (QKᵀ, expV), weight matmuls (Wq/Wk/Wv/Wo), fp8 casts/operand rescales,
//! transpose-as-point-reorder, batch. GQA groups share Wk/Wv but open them once
//! per q-head (claims at distinct points); single-head is the 1q/1kv case.

use crate::attention::{AttentionConfig, FP8_PRODUCT_FRAC_BITS};
use crate::bf16::Bf16;
use crate::cast::{
    self, prove_chained_ext, prove_rescale_chained_ext, prove_rescale_chained_ext_maybe_logup, verify_chained_ext,
    verify_rescale_chained_ext_at_scale, verify_rescale_chained_ext_maybe_logup, CastProof, RescaleChainedDischarge, RescaleProof,
};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroProverState};
use crate::matmul::{matmul, EvalClaim, Matrix};
use crate::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};
use crate::rope::{self, RopeConfig};
use crate::stark::attn::ext::{
    prove_batch_n_ext, prove_batch_n_multi_ext, prove_batch_two_ext, prove_batch_two_multi_ext,
    prove_gen_rope_chained_ext, prove_matmul_virtual_batch_ext, prove_matmul_virtual_ext,
    verify_batch_n_ext, verify_batch_n_multi_ext, verify_batch_two_ext, verify_batch_two_multi_ext,
    verify_gen_rope_chained_ext, verify_matmul_virtual_batch_ext, verify_matmul_virtual_ext,
    BatchNMultiProofExt, BatchTwoMultiProofExt, BatchTwoProofExt, GenRopeProofExt,
    MatmulVirtualBatchProofExt, MatmulVirtualProofExt,
};
use crate::stark::attn::backward_ext::{
    prove_attn_core_backward_ext, prove_attn_proj_backward_rope_ext, prove_attn_softmax_forward_close_ext,
    prove_attn_rope_backward_ext, prove_attn_wo_backward_ext, verify_attn_core_backward_ext,
    verify_attn_proj_backward_rope_ext, verify_attn_rope_backward_ext, verify_attn_softmax_forward_close_ext,
    verify_attn_wo_backward_ext, AttnCoreBwdProofExt, AttnCoreBwdWitness, AttnProjBwdRopeProofExt,
    AttnProjBwdRopeWitness, AttnProjBwdVerifyWeights, AttnProjBwdWeights, AttnSoftmaxFwdCloseProofExt,
    AttnSoftmaxFwdCloseWitness, AttnWoBwdProofExt, ProjWeightScales,
};
use crate::stark::train::ext::{
    prove_backward_input_matmul_fused_ext, prove_backward_matmul_ext, prove_drmsnorm_matrix_chained_ext,
    prove_dsoftmax_matrix_ext, prove_sgd_update_batched_ext, prove_sgd_update_ext,
    verify_backward_input_matmul_fused_ext, verify_backward_matmul_ext,
    verify_drmsnorm_matrix_chained_ext, verify_dsoftmax_matrix_ext, verify_sgd_update_batched_ext,
    verify_sgd_update_ext, BackwardMatmulProofExt, DrmsNormMatrixProofExt, DsoftmaxProofExt,
    SgdUpdateBatchedProofExt, SgdUpdateProofExt,
};
use crate::stark::mlp::ext::{
    prove_chained_matmul_fused_ext, verify_chained_matmul_fused_ext, ChainedMatmulExtProof,
};
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::stark::requant_ext::{
    prove_softmax_requant_matrix_ext, verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt,
};
use crate::stark::wide_exp_ext::{
    denominator_ceiling_scaled, prove_wide_exp_matrix_ext, verify_wide_exp_matrix_ext,
    WideExpMatrixProofExt,
};
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

use crate::goldilocks::lift;

fn unscale(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(pow2::<B>(s)), point: c.point }
}

/// Transpose a matrix-claim by reordering the point: a claim on Mᵀ (n_a×n_b, point
/// [b_vars ++ a_vars]) is the SAME value as a claim on M (n_b×n_a, point
/// [a_vars ++ b_vars]) — MLE_{Mᵀ}(r_b,r_a)=MLE_M(r_a,r_b). `n_lo` = # low (col)
/// vars of the transposed claim's point.
fn transpose_claim(c: &EvalClaim<E>, n_lo: usize) -> EvalClaim<E> {
    let (lo, hi) = c.point.split_at(n_lo);
    EvalClaim { point: hi.iter().chain(lo).copied().collect(), value: c.value }
}

/// Finest fractional bits over an fp8 slice: the smallest `frac` at which every
/// value `m·2^k` is an exact integer `m·2^(k+frac)` (`max` of `-k` over `k<0`).
///
/// The hand-copied serial twin is GONE — `scale::quantized_frac` is the same
/// function, and is where the early exit and the chunked reduction of
/// `docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §5.2 live. Bit-identical
/// (`zkml-reduction/tests/quantized_frac_differential.rs`); an UNKEYED copy also
/// spent its seconds in the profile residue, where nothing could read them.
fn fp8_finest_frac(v: &[Fp8]) -> u32 {
    crate::scale::quantized_frac(v).get()
}

/// The exact signed integer of a field value known to be a dyadic at `frac`
/// (i.e. `field = int·2^-frac`, `|int| < 2^63`). Used to recover fp8 mantissa
/// integers for the exact integer numerator — `field_to_i128` would be wrong for
/// fractional fp8 (whose `to_field` embeds `m·2^k`, a huge field element).
fn dyadic_int(field: B, frac: u32) -> i128 {
    let (sign, mag) =
        crate::wide::decompose_exact_dyadic::<B>(field, frac, 63).expect("value is an exact dyadic at frac");
    if sign {
        -(mag as i128)
    } else {
        mag as i128
    }
}

/// `h` as `n` little-endian GF(p²) bits (0/1) — the head-index prefix for a fused
/// column-slice open.
fn head_bits(h: usize, n: usize) -> Vec<E> {
    (0..n)
        .map(|i| if (h >> i) & 1 == 1 { crate::goldilocks::lift(B::from(1u64)) } else { crate::goldilocks::lift(B::from(0u64)) })
        .collect()
}

/// A FUSED committed weight (prover side): the per-head field Matrices (for the
/// sumcheck) + ONE Ligero commitment over all heads stacked
/// (`fused[h*weight_len + i] = heads[h][i]`, head index in the HIGH bits) + the
/// shared per-tensor scale + `n_head_vars = log2(#heads)`. All heads of a
/// weight-type commit ONCE per layer; each head's matmul opens its slice via the
/// head-index prefix (`prove_chained_matmul_fused_ext`).
pub struct FusedW<'a> {
    pub heads: &'a [Matrix<B>],
    pub prover: &'a LigeroProverState<B>,
    pub c: &'a LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}

/// The committed attention weights (fused per type): Wq/Wo over q-heads, Wk/Wv
/// over kv-heads.
pub struct AttnWeights<'a> {
    pub wq: FusedW<'a>,
    pub wo: FusedW<'a>,
    pub wk: FusedW<'a>,
    pub wv: FusedW<'a>,
}

/// fp8 weight values (for `forward`): Wq/Wo per q-head, Wk/Wv per kv-head.
pub struct HeadFp8<'a> {
    pub wq: &'a [Fp8],
    pub s_wq: i32,
    pub wo: &'a [Fp8],
    pub s_wo: i32,
}
pub struct KvFp8<'a> {
    pub wk: &'a [Fp8],
    pub s_wk: i32,
    pub wv: &'a [Fp8],
    pub s_wv: i32,
}
pub struct AttnFp8Weights<'a> {
    pub heads: &'a [HeadFp8<'a>],
    pub kv: &'a [KvFp8<'a>],
}

/// Per-kv-group projected K/V witness (shared by the q-heads of the group).
pub struct KvWitness {
    // K path
    pub k_pre: Matrix<B>,
    pub k_pre_fp8: Vec<Fp8>,
    pub k_pre_wide: Vec<B>,
    pub qk_proj_frac_k: u32,
    pub k_roped: Vec<B>,
    pub k: Matrix<B>,
    pub k_fp8: Vec<Fp8>,
    pub kt: Matrix<B>,
    // V path
    pub v_wide: Vec<B>,
    pub v_proj_frac: u32,
    pub v: Matrix<B>,
    pub v_fp8: Vec<Fp8>,
    /// finest fractional bits of V's fp8 values; `v_int = V·2^vf` (exact integer).
    pub vf: u32,
    pub v_int: Vec<i128>,
}

/// Per-q-head witness (Q projection + scores/softmax + this head's attn output).
pub struct HeadWitness {
    pub g: usize, // kv-group index
    // Q path
    pub q_pre: Matrix<B>,
    pub q_pre_fp8: Vec<Fp8>,
    pub q_pre_wide: Vec<B>,
    pub qk_proj_frac_q: u32,
    pub q_roped: Vec<B>,
    pub q: Matrix<B>,
    pub q_fp8: Vec<Fp8>,
    // scores / softmax
    pub scaled: Vec<B>,    // (Q·Kᵀ)·2^-½ + mask  (S×S)
    pub exp_mat: Matrix<B>, // unnormalized exp (S×S)
    pub av: Matrix<B>,     // exp·V (S×dim)
    pub u_int: Vec<i128>,  // EXACT integer numerator (av·Wo)·2^num_frac (S×dim)
    pub num_frac: u32,     // numerator frac G = vf + wf (Wo's finest fp8 frac)
    pub sum_exp_int: Vec<u128>, // per query row, folded with Wo's 2^s_wo
    pub sum_exp_field: Vec<B>,
    pub attn_fixed: Vec<B>, // this head's requantized attn (S×dim), at attn_frac
}

/// The full witness of the faithful GQA attention forward.
pub struct AttnFaithfulWitness {
    // dims
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub rms: RmsNormParams,
    pub s_a_n1: i32,
    // rmsnorm + operand (shared)
    pub x_evals: Vec<B>,
    pub x_real: Vec<f64>,
    pub n1_wide: Vec<B>, // x·r (per row)
    pub n1_bf16: Vec<Bf16>,
    pub frac_wide: u32,
    pub n1_op_fp8: Vec<Fp8>,
    // rope (shared) / softmax params
    pub rope_out_frac: u32,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub half: u32,
    pub tables: WideExpTables<B>,
    pub mask: Vec<B>, // public causal mask (S×S)
    pub attn_frac: u32,
    // per-group / per-head
    pub kv: Vec<KvWitness>,
    pub heads: Vec<HeadWitness>,
    // summed attn + residual
    pub attn: Vec<B>, // Σ_h attn_h  (S×dm)
    pub x2_wide: Vec<B>,
    pub x2_out: Vec<Bf16>,
    pub x2_frac: u32,
}

/// Per-q-head proof: reduces attn_h(ρ) through requant → Wo → av → exp → scores →
/// (Q claim, Kᵀ_g claim), then the Q path to an n1_op claim (opens Wq_h). The V_g
/// and Kᵀ_g claims it produces are NOT reduced here — they are collected per
/// kv-group and reduced ONCE by `KvGroupProofExt` (so shared Wk_g/Wv_g open once
/// per group, not once per q-head).
pub struct HeadProofExt {
    pub attn_h_at: E,
    pub requant: SoftmaxRequantProofExt,
    pub wo_matmul: ChainedMatmulExtProof,
    pub av_matmul: MatmulVirtualProofExt,
    pub wide_exp: WideExpMatrixProofExt,
    pub qk_matmul: MatmulVirtualProofExt,
    // Q path
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: ChainedMatmulExtProof,
}

/// Per-kv-group proof: batch the group's V_g claims (one per q-head) into one, then
/// the V path opens Wv_g ONCE; likewise batch the Kᵀ_g claims, then the K path
/// (transpose → casts → rope) opens Wk_g ONCE. Yields the group's two n1_op claims.
pub struct KvGroupProofExt {
    // V path
    pub v_batch: BatchTwoProofExt,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: ChainedMatmulExtProof,
    // K path
    pub kt_batch: BatchTwoProofExt,
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: ChainedMatmulExtProof,
}

pub struct AttnFaithfulProofExt {
    pub x2_cast: CastProof<B, Bf16>,
    pub attn_at: E,
    pub heads: Vec<HeadProofExt>,
    pub groups: Vec<KvGroupProofExt>,
    // shared tail: fuse all n1_op claims, then rescale + rmsnorm.
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// Build the faithful GQA attention forward + full witness from the bf16 residual
/// `x_bf16` (S×d_model) and the committed fp8 weights.
pub fn forward(
    x_bf16: &[Bf16],
    w: &AttnFp8Weights<'_>,
    rope_cfg: &RopeConfig,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
) -> AttnFaithfulWitness {
    let (c, s) = rope_cfg.tables::<B>();
    forward_with_rope_tables(
        x_bf16, w, &c, &s, 9 + rope_cfg.table_frac_bits(), n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads,
        None,
    )
}

/// [`forward`] with the rotation handed in instead of derived from a config.
///
/// A malicious prover's forward differs from the honest one in exactly this
/// parameter — the ROTATION IS THE TABLES, and nothing downstream can tell a
/// (C, S) pair that came from a `RopeConfig` from one that did not. The
/// red-team gate that runs this half under the identity rotation drives this
/// seam; nothing else calls it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_with_rope_tables(
    x_bf16: &[Bf16],
    w: &AttnFp8Weights<'_>,
    rope_c_mat: &Matrix<B>,
    rope_s_mat: &Matrix<B>,
    rope_out_frac: u32,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    softmax_forge: Option<(u32, crate::wide_exp::WideExpConfig)>,
) -> AttnFaithfulWitness {
    use crate::stark::layer_ext::bf16_vec_frac;
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    assert_eq!(w.heads.len(), n_q_heads);
    assert_eq!(w.kv.len(), n_kv_heads);
    assert!(n_q_heads % n_kv_heads == 0, "GQA: q heads must be a multiple of kv heads");
    let group = n_q_heads / n_kv_heads;
    let half = softmax_forge.map_or((n_dim_vars as u32) / 2, |f| f.0);
    let x_evals: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();

    // n1 = RMSNorm(x) per row (dynamic bf16 in_frac), then bf16 + fp8 operand.
    let inf = bf16_vec_frac(x_bf16).max(1);
    let rms = RmsNormParams { n_col: n_model_vars, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + n_model_vars as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let mut n1_wide = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * pow2::<B>(-(n_model_vars as i32)) + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, rms.r_frac);
        for c in 0..dm {
            n1_wide[r * dm + c] = x_evals[r * dm + c] * rf;
        }
    }
    let frac_wide = inf + rms.r_frac;
    let n1_bf16: Vec<Bf16> = cast::cast_values(&n1_wide, frac_wide);
    let (s_a_n1, n1_op_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&n1_bf16, RESCALE_TARGET);
    let n1_op = CastOperand {
        s_a: s_a_n1,
        fp8: n1_op_fp8.clone(),
        mat: Matrix::new(n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_model_vars),
    };

    let (rope_c, rope_s) = (rope_c_mat.evals.clone(), rope_s_mat.evals.clone());
    let qkv = |s_w: i32| ProjectionConfig { n_row_vars: n_s_vars, n_k_vars: n_model_vars, n_out_vars: n_dim_vars, s_w };

    // Per kv-group: K = fp8(rope(fp8(n1_op·Wk))), V = fp8(n1_op·Wv).
    let mut kv = Vec::with_capacity(n_kv_heads);
    for g in 0..n_kv_heads {
        let k_proj = mixed::projection_witness::<B, Fp8>(&qkv(w.kv[g].s_wk), &n1_op, w.kv[g].wk, None);
        let k_pre = Matrix::new(k_proj.out.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_dim_vars);
        let k_roped = rope::rope_apply_tables(rope_c_mat, rope_s_mat, &k_pre).evals;
        let k_fp8: Vec<Fp8> = cast::cast_values(&k_roped, rope_out_frac);
        let k = Matrix::new(k_fp8.iter().map(|x| x.to_field::<B>()).collect(), n_s_vars, n_dim_vars);
        let kt = Matrix::new(crate::transpose::transpose_evals(&k.evals, n_s_vars, n_dim_vars), n_dim_vars, n_s_vars);
        let v_proj = mixed::projection_witness::<B, Fp8>(&qkv(w.kv[g].s_wv), &n1_op, w.kv[g].wv, None);
        let v = Matrix::new(v_proj.out.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_dim_vars);
        // V's exact integer mantissa at frac vf (v_int = V·2^vf).
        let vf = fp8_finest_frac(&v_proj.out);
        let v_int: Vec<i128> = v.evals.iter().map(|&f| dyadic_int(f, vf)).collect();
        kv.push(KvWitness {
            k_pre,
            k_pre_fp8: k_proj.out,
            k_pre_wide: k_proj.wide_evals,
            qk_proj_frac_k: k_proj.frac,
            k_roped,
            k,
            k_fp8,
            kt,
            v_wide: v_proj.wide_evals,
            v_proj_frac: v_proj.frac,
            v,
            v_fp8: v_proj.out,
            vf,
            v_int,
        });
    }

    let mut attn_cfg = AttentionConfig::with_causal(n_s_vars, n_dim_vars, true);
    if let Some((_, cfg)) = softmax_forge {
        attn_cfg.exp_cfg = cfg;
    }
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let mask = causal_mask_ss(n_s_vars);
    // Per q-head pass 1: Q projection, scores, unnormalized exp, EXACT integer
    // numerator U = (av·Wo)·2^num_frac (num_frac = vf + wf), per-row denominator.
    // The output frac is deferred: attn_frac = max(inf, max_h num_frac) so every
    // head requants at the same frac (out_frac ≥ num_frac) and the per-head attn_h
    // share a grid for Σ_h and the residual cast.
    struct HeadTmp {
        g: usize,
        q_proj: crate::mixed::ProjectionWitness<B, Fp8>,
        q_pre: Matrix<B>,
        q_roped: Vec<B>,
        q_fp8: Vec<Fp8>,
        q: Matrix<B>,
        scaled: Vec<B>,
        exp_mat: Matrix<B>,
        av: Matrix<B>,
        u_int: Vec<i128>,
        num_frac: u32,
        sum_exp_int: Vec<u128>,
        sum_exp_field: Vec<B>,
    }
    let mut tmp = Vec::with_capacity(n_q_heads);
    let mut attn_frac = inf;
    for h in 0..n_q_heads {
        let g = h / group;
        let s_wq = w.heads[h].s_wq;
        let s_wo = w.heads[h].s_wo;
        assert!(s_wo >= 0, "Wo scale must be non-negative for the requant fold");
        let q_proj = mixed::projection_witness::<B, Fp8>(&qkv(s_wq), &n1_op, w.heads[h].wq, None);
        let q_pre = Matrix::new(q_proj.out.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_dim_vars);
        let q_roped = rope::rope_apply_tables(rope_c_mat, rope_s_mat, &q_pre).evals;
        let q_fp8: Vec<Fp8> = cast::cast_values(&q_roped, rope_out_frac);
        let q = Matrix::new(q_fp8.iter().map(|x| x.to_field::<B>()).collect(), n_s_vars, n_dim_vars);

        // scores = Q·Kᵀ; scaled = scores·2^-½ + causal_mask.
        let scores = matmul(&q, &kv[g].kt); // S×S
        let mut scaled = vec![B::from(0u64); s * s];
        for i in 0..s {
            for j in 0..s {
                scaled[i * s + j] = scores.evals[i * s + j] * pow2::<B>(-(half as i32)) + mask[i * s + j];
            }
        }
        // Unnormalized exp per query row (Goldilocks-safe rescale chain).
        let mut exp_int = vec![0u64; s * s];
        let mut sum_exp_raw = vec![0u128; s];
        for i in 0..s {
            let (_m, digits) = crate::wide_exp::score_digits(&scaled[i * s..(i + 1) * s], &attn_cfg.exp_cfg);
            for j in 0..s {
                let e = tables.exp_fixed_from_digits(&digits[j]);
                exp_int[i * s + j] = e;
                sum_exp_raw[i] += e as u128;
            }
        }
        let exp_mat = Matrix::new(exp_int.iter().map(|&e| B::from(e)).collect(), n_s_vars, n_s_vars);
        // Fold Wo's fp8 unscale 2^-s_wo into the requant denominator: attn =
        // (av·Wo real)·2^-s_wo / Σexp = U·2^-num_frac / (Σexp·2^s_wo).
        let sum_exp_int: Vec<u128> = sum_exp_raw.iter().map(|&d| d << (s_wo as u32)).collect();
        let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
        let av = matmul(&exp_mat, &kv[g].v); // S×dim (field; may exceed p at real dims)
        // EXACT integer numerator: av_int = Σⱼ expᵢⱼ·v_int (i128), then
        // U = Σ_d av_int·wo_int with num_frac = vf + wf. Computed from integer
        // mantissas so it stays exact even when the field product wraps mod p.
        let wf = fp8_finest_frac(w.heads[h].wo);
        let num_frac = kv[g].vf + wf;
        let wo_int: Vec<i128> = w.heads[h].wo.iter().map(|q| dyadic_int(q.to_field::<B>(), wf)).collect();
        let v_int = &kv[g].v_int;
        let mut u_int = vec![0i128; s * dm];
        for i in 0..s {
            let mut av_int = vec![0i128; dh];
            for d in 0..dh {
                av_int[d] = (0..s).map(|j| (exp_int[i * s + j] as i128) * v_int[j * dh + d]).sum();
            }
            for c in 0..dm {
                u_int[i * dm + c] = (0..dh).map(|d| av_int[d] * wo_int[d * dm + c]).sum();
            }
        }
        attn_frac = attn_frac.max(num_frac);
        tmp.push(HeadTmp {
            g, q_proj, q_pre, q_roped, q_fp8, q, scaled, exp_mat, av, u_int, num_frac, sum_exp_int, sum_exp_field,
        });
    }

    // Pass 2: requantize every head at the shared attn_frac and sum into attn.
    let mut heads = Vec::with_capacity(n_q_heads);
    let mut attn = vec![B::from(0u64); s * dm];
    let inv2 = pow2::<B>(-(attn_frac as i32));
    for t in tmp {
        let up = attn_frac - t.num_frac; // ≥ 0
        let mut attn_fixed = vec![B::from(0u64); s * dm];
        for i in 0..s {
            let d = t.sum_exp_int[i] as i128;
            for c in 0..dm {
                let n_scaled = t.u_int[i * dm + c] << up;
                let qv = crate::stark::requant_ext::round_div_i128(n_scaled, d);
                let val = if qv >= 0 { B::from(qv as u64) * inv2 } else { -B::from((-qv) as u64) * inv2 };
                attn_fixed[i * dm + c] = val;
                attn[i * dm + c] += val;
            }
        }
        heads.push(HeadWitness {
            g: t.g,
            q_pre: t.q_pre,
            q_pre_fp8: t.q_proj.out,
            q_pre_wide: t.q_proj.wide_evals,
            qk_proj_frac_q: t.q_proj.frac,
            q_roped: t.q_roped,
            q: t.q,
            q_fp8: t.q_fp8,
            scaled: t.scaled,
            exp_mat: t.exp_mat,
            av: t.av,
            u_int: t.u_int,
            num_frac: t.num_frac,
            sum_exp_int: t.sum_exp_int,
            sum_exp_field: t.sum_exp_field,
            attn_fixed,
        });
    }

    // x2 = bf16(x + attn). x is at frac inf, attn at attn_frac ≥ inf, so the exact
    // sum is representable at attn_frac.
    let x2_frac = attn_frac;
    let x2_wide: Vec<B> = (0..s * dm).map(|i| x_evals[i] + attn[i]).collect();
    let x2_out: Vec<Bf16> = cast::cast_values(&x2_wide, x2_frac);

    AttnFaithfulWitness {
        n_s_vars,
        n_model_vars,
        n_dim_vars,
        n_q_heads,
        n_kv_heads,
        rms,
        s_a_n1,
        x_evals,
        x_real,
        n1_wide,
        n1_bf16,
        frac_wide,
        n1_op_fp8,
        rope_out_frac,
        rope_c,
        rope_s,
        half,
        tables,
        mask,
        attn_frac,
        kv,
        heads,
        attn,
        x2_wide,
        x2_out,
        x2_frac,
    }
}

/// Reduce one q-head's `attn_h(ρ)` claim through requant → Wo → av → exp → scores
/// → (Q claim, Kᵀ_g claim), then the Q path to its `n1_op` claim (opens Wq_h/Wo_h).
/// The V_g and Kᵀ_g claims are RETURNED (not reduced here) to be batched per group.
#[allow(clippy::too_many_arguments)]
fn prove_head_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    h: usize,
    n1_op_mat: &Matrix<B>,
    attn_h_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, HeadProofExt) {
    let (nm, ns) = (wit.n_model_vars, wit.n_s_vars);
    let hw = &wit.heads[h];

    // attn_h = round(U·2^-num_frac / Σexp) per query row → U_field claim (= av·Wo).
    let (u_claim, requant) = prove_softmax_requant_matrix_ext(
        &hw.u_int, &hw.sum_exp_int, &hw.sum_exp_field, wit.attn_frac, hw.num_frac, ns, nm, attn_h_claim, transcript,
    );
    // U = av·Wo → av claim (opens Wo_h's slice of the fused Wo).
    let (av_claim, wo_matmul) = prove_chained_matmul_fused_ext(
        pcs, &hw.av, &w.wo.heads[h], w.wo.prover, &head_bits(h, w.wo.n_head_vars), &u_claim, transcript,
    );
    // av = exp·V → exp claim + V_g claim (both virtual; V_g claim collected per group).
    let (exp_claim, v_claim, av_matmul) = prove_matmul_virtual_ext(&hw.exp_mat, &wit.kv[hw.g].v, &av_claim, transcript);
    // exp = wideexp(scaled) → scaled claim.
    let (scaled_claim, wide_exp) =
        prove_wide_exp_matrix_ext(&hw.scaled, ns, ns, &wit.tables, &exp_claim, transcript);
    // scores = (scaled - mask)·2^½.
    let mask_at = eval_base_at_ext(&wit.mask, &scaled_claim.point);
    let scores_claim = EvalClaim {
        point: scaled_claim.point.clone(),
        value: (scaled_claim.value - mask_at) * lift(pow2::<B>(wit.half as i32)),
    };
    // scores = Q·Kᵀ → Q claim + Kᵀ_g claim (Kᵀ_g claim collected per group).
    let (q_claim, kt_claim, qk_matmul) = prove_matmul_virtual_ext(&hw.q, &wit.kv[hw.g].kt, &scores_claim, transcript);

    // Q path: Q = fp8(rope(fp8(n1_op·Wq))) → n1_op claim (opens Wq_h).
    let (q_roped_claim, q_cast) =
        prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + wit.n_dim_vars, wit.rope_out_frac, &q_claim, transcript);
    let (q_pre_claim, q_rope) =
        prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
    let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(
        &hw.q_pre_wide, &hw.q_pre_fp8, ns + wit.n_dim_vars, hw.qk_proj_frac_q, &q_pre_claim, transcript,
    );
    let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + w.wq.s);
    let (n1_op_q, wq_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wq.heads[h], w.wq.prover, &head_bits(h, w.wq.n_head_vars), &q_prod, transcript,
    );

    (
        n1_op_q,
        v_claim,
        kt_claim,
        HeadProofExt { attn_h_at: attn_h_claim.value, requant, wo_matmul, av_matmul, wide_exp, qk_matmul, q_cast, q_rope, q_pre_cast, wq_matmul },
    )
}

/// Reduce one kv-group: batch the group's V_g / Kᵀ_g claims (one per q-head in the
/// group) into single claims, then open Wv_g / Wk_g ONCE. Returns (n1_op_V, n1_op_K).
#[allow(clippy::too_many_arguments)]
fn prove_group_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    g: usize,
    n1_op_mat: &Matrix<B>,
    v_claims: &[EvalClaim<E>],
    kt_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, KvGroupProofExt) {
    let (ns, nd) = (wit.n_s_vars, wit.n_dim_vars);
    let kvw = &wit.kv[g];

    // V path: batch the group's V_g claims → one V_g claim, then Wv_g open (once).
    let (v_claim, v_batch) = prove_batch_n_ext(&kvw.v.evals, ns + nd, v_claims, transcript);
    let (v_wide_claim, v_cast) =
        prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, &v_claim, transcript);
    let v_prod = unscale(v_wide_claim, wit.s_a_n1 + w.wv.s);
    let (n1_op_v, wv_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wv.heads[g], w.wv.prover, &head_bits(g, w.wv.n_head_vars), &v_prod, transcript,
    );

    // K path: batch the group's Kᵀ_g claims → one Kᵀ_g claim, transpose → K_g,
    // then casts/rope, and Wk_g open (once).
    let (kt_claim, kt_batch) = prove_batch_n_ext(&kvw.kt.evals, ns + nd, kt_claims, transcript);
    let k_claim = transpose_claim(&kt_claim, ns);
    let (k_roped_claim, k_cast) =
        prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, wit.rope_out_frac, &k_claim, transcript);
    let (k_pre_claim, k_rope) =
        prove_gen_rope_chained_ext(&kvw.k_pre, &wit.rope_c, &wit.rope_s, &k_roped_claim, transcript);
    let (k_pre_wide_claim, k_pre_cast) =
        prove_chained_ext::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript);
    let k_prod = unscale(k_pre_wide_claim, wit.s_a_n1 + w.wk.s);
    let (n1_op_k, wk_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wk.heads[g], w.wk.prover, &head_bits(g, w.wk.n_head_vars), &k_prod, transcript,
    );

    (n1_op_v, n1_op_k, KvGroupProofExt { v_batch, v_cast, wv_matmul, kt_batch, k_cast, k_rope, k_pre_cast, wk_matmul })
}

/// Prover: reduce a claim on the sub-block output `x2 = x + attn` to a claim on
/// the `x` residual anchor, opening all attention weights. Shared Wk_g/Wv_g are
/// opened ONCE per kv-group (the group's per-q-head V/Kᵀ claims are batched first).
pub fn prove_attn_faithful_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, AttnFaithfulProofExt) {
    use crate::hash_pcs::MultilinearPcs;
    let (nm, ns) = (wit.n_model_vars, wit.n_s_vars);
    for c in [w.wq.c, w.wk.c, w.wv.c, w.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // x2 = bf16(x + attn) -> wide sum, split into x_a + attn.
    let (wide2, x2_cast) =
        prove_chained_ext::<Bf16>(&wit.x2_wide, &wit.x2_out, ns + nm, wit.x2_frac, x2_claim, transcript);
    let attn_at = eval_base_at_ext(&wit.attn, &wide2.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - attn_at };

    // attn = Σ_h attn_h: reveal each attn_h(ρ) (the verifier checks Σ == attn_at),
    // reduce each head's Q path, and collect its V_g / Kᵀ_g claims per group.
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(wit.n_q_heads);
    let mut v_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); wit.n_kv_heads];
    let mut kt_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); wit.n_kv_heads];
    let mut head_proofs = Vec::with_capacity(wit.n_q_heads);
    for h in 0..wit.n_q_heads {
        let g = wit.heads[h].g;
        let attn_h_at = eval_base_at_ext(&wit.heads[h].attn_fixed, &wide2.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_h_at));
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: attn_h_at };
        let (n1_op_q, v_claim, kt_claim, hp) = prove_head_ext(pcs, wit, w, h, &n1_op_mat, &attn_h_claim, transcript);
        n1_op_q_claims.push(n1_op_q);
        v_by_group[g].push(v_claim);
        kt_by_group[g].push(kt_claim);
        head_proofs.push(hp);
    }

    // Per kv-group: batch its V/Kᵀ claims and open Wv_g/Wk_g once each.
    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * wit.n_kv_heads);
    let mut group_proofs = Vec::with_capacity(wit.n_kv_heads);
    for g in 0..wit.n_kv_heads {
        let (n1_op_v, n1_op_k, gp) =
            prove_group_ext(pcs, wit, w, g, &n1_op_mat, &v_by_group[g], &kt_by_group[g], transcript);
        n1_op_kv_claims.push(n1_op_v);
        n1_op_kv_claims.push(n1_op_k);
        group_proofs.push(gp);
    }

    // Fuse every n1_op claim (all q-head Q claims + per-group V/K claims), then
    // rescale -> bf16 -> rmsnorm -> x.
    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &all_n1_op, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(
        &wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, ns + nm, &n1_op_claim, transcript,
    );
    let (wide_claim, n1_cast) =
        prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, ns + nm, wit.frac_wide, &n1_claim, transcript);
    let (x_b, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, ns, &wide_claim, transcript);
    let (x_claim, x_batch) = prove_batch_n_ext(&wit.x_evals, ns + nm, &[x_a, x_b], transcript);

    (
        x_claim,
        AttnFaithfulProofExt {
            x2_cast, attn_at, heads: head_proofs, groups: group_proofs, n1_op_batch, rescale, n1_cast, rmsnorm,
            x_batch,
        },
    )
}

/// A fused committed weight (verifier side): the fused commitment + shared scale +
/// head-index var count.
pub struct CwV<'a> {
    pub c: &'a LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}

/// Public verifier inputs (commitments/scales/tables/dims — no witness).
/// **The S x S causal mask, DERIVED from the sequence width.** One definition,
/// used by the forward to build it and by the verifier to re-derive it.
///
/// It used to be an `&[B]` on [`AttnFaithfulVerify`], filled by
/// `verify_faithful_model_ext` from `layer.attn_wit.mask` — the PROVER'S OWN
/// WITNESS. `acf14dc` removed the same field from the decode twin
/// (`stark::attn::decode_ext::causal_mask`) and said why: a malicious prover never
/// has to swap a mask under a finished proof, it simply hands over the mask it
/// ran its own forward with, and the magnitude is its to choose per entry. Below
/// `2^3` a masked weight stops being exactly zero
/// (`attention::the_causal_mask_magnitude_keeps_real_margin_over_the_zeroing_threshold`
/// measured the boundary), so a prover could leak exactly the future positions
/// it wanted. Red team round 9 executed that against this family and it
/// verified; the prefill was the sibling the decode fix did not grep for.
///
/// Re-exported, not reimplemented: this IS
/// `resident::attn::sound::causal_mask_spec`'s body, which now delegates to it, so
/// the three copies that used to exist in this tree are one function.
pub use zkml_reduction::resident::attn::sound::causal_mask_ss;

/// **The RoPE rotation, DERIVED from the declared public config.**
///
/// Every faithful verify-parameter struct used to carry `rope_c`, `rope_s` and
/// `rope_out_frac` as `&[B]` tables filled from the prover's own witness, with
/// nothing anywhere comparing them to anything — the same shape the causal mask
/// had before `acf14dc`, at the OTHER carrier of the position. Red team round 10
/// ran a whole prefill half under the IDENTITY rotation (`C ≡ 1`, `S ≡ 0`, i.e.
/// RoPE switched off, which is not the table of any `RopeConfig` at
/// `n_s_vars ≥ 1`) and the verifier ACCEPTED it, proving a POSITION-BLIND
/// transformer as the positional one.
///
/// It works because THE ROTATION IS THE TABLES: the rope sum-check, the casts
/// and everything downstream are satisfied by whatever pair the forward ran
/// with, since both sides compute from the same pair. No downstream check could
/// catch it. So the tables stop crossing: what crosses is WHICH rotation it is,
/// and the verifier rebuilds the entries — the treatment `verifier_boundary`'s
/// `silu_format` already gives the nonlinearity, and `resident::model::sound::
/// validate_exponent_rows` already gives the resident family's rope.
///
/// The shape is pinned here; `theta_base`, the Llama-3 frequency remap and
/// `q_base` remain declared statement fields an auditor reads off the model card
/// (see REDTEAM_ROUND10.md for what that does and does not buy).
pub(crate) struct DerivedRope {
    pub c: Vec<B>,
    pub s: Vec<B>,
    pub out_frac: u32,
}

/// **The score scale `2^-⌊d_head_log2/2⌋`, DERIVED.** The `1/sqrt(d)` of scaled
/// dot-product attention, i.e. the softmax TEMPERATURE.
///
/// It used to be a `half: u32` field read out of the prover's witness. The
/// verifier recovers `scores = (scaled − mask)·2^half` from the same `half` the
/// forward divided by, so the pair is self-consistent at ANY value and only the
/// temperature moves. `resident::attn::sound::c_scale_spec` pins the twin and says
/// why in one line — "a prover choosing it scales every score" — and this family
/// did not. Executed round 10
/// (`the_prefill_verifier_refuses_a_score_scale_that_is_not_half_the_head_dim`):
/// a prefill run at `half − 1` VERIFIED.
pub(crate) fn half_spec(n_dim_vars: usize) -> u32 {
    (n_dim_vars as u32) / 2
}

/// **The wide-exp digit tables, DERIVED.** `wide_exp_tables_spec` for a bare
/// head dim — the same single definition `AttentionConfig::with_causal` builds
/// its `exp_cfg` from.
///
/// `WideExpTables::matches_spec` (RT7) ties the table CONTENTS to their own
/// `cfg`, and every wide-exp verifier calls it. It does not tie the `cfg`, which
/// on this family came out of the prover's witness. Executed round 10
/// (`the_wide_exp_config_is_pinned_by_exactness_not_by_a_check`): a prefill run
/// at `frac_bits − 1` — a coarser exp grid, i.e. a softmax quantized to a
/// different resolution than the model's — VERIFIED. That REFUTES the exactness
/// argument that had this re-ranked down, and it is the third instance of the
/// class in one attention half.
pub(crate) fn wide_exp_tables_for(n_dim_vars: usize) -> WideExpTables<B> {
    WideExpTables::<B>::new(zkml_reduction::stark::layer_ext::attn_exp_cfg(n_dim_vars))
}

/// Build [`DerivedRope`] for a half of the declared shape, refusing a config
/// whose own dims are not the ones the rest of the statement declares — and
/// whose `q_base` is not zero.
///
/// # ROUND 11: the POSITION is now derived on both families
///
/// Round 10 §8 named `q_base` as the cheap partial worth taking, and the
/// enumeration backs it: `q_base` is nonzero at exactly ONE production site in
/// the tree, `stark::attn::decode_ext::decode_rope_cfg(pos, nd)`, where it IS the
/// pinned acting `pos`. Every prefill and training-faithful construction passes
/// `0` — 17 in this file alone. So the position is derived from a pinned
/// quantity on decode, and is 0 by construction on prefill.
///
/// Worth the equality even though the attack value is ~0 — RoPE scores depend on
/// RELATIVE position, so a uniform shift is nearly a no-op, and since round 10
/// the verifier DERIVES `(C, S)` from the declared config, so a shifted base
/// forces the prover to actually run that rotation. Two reasons anyway: the
/// prefill window starts at 0 and attends no cache, so a nonzero base is a
/// position this statement's own causal mask (`causal_mask_ss`, which never
/// reads `q_base`) does not describe and nothing else can corroborate; and
/// `q_base` moves `out_frac` below, because `table_frac_bits` is angle-dependent
/// — a declared-and-derived exponent that then feeds a cast reduction. A knob
/// with no legitimate setting is worth deleting whether or not today's attacker
/// wants it.
///
/// `theta_base` and `llama3_scaling` stay declared: they vary per checkpoint
/// (`build_real` reads them off the model), and closing them means deciding what
/// a model card is. That residual is round 10 §8's and is still open.
pub(crate) fn derive_rope(cfg: &RopeConfig, n_s_vars: usize, n_dim_vars: usize) -> Option<DerivedRope> {
    if cfg.n_seq_vars != n_s_vars || cfg.n_dim_vars != n_dim_vars || cfg.q_base != 0 {
        return None;
    }
    let (c, s) = cfg.tables::<B>();
    Some(DerivedRope { c: c.evals, s: s.evals, out_frac: 9 + cfg.table_frac_bits() })
}

pub struct AttnFaithfulVerify<'a> {
    pub wq: CwV<'a>,
    pub wo: CwV<'a>,
    pub wk: CwV<'a>,
    pub wv: CwV<'a>,
    pub s_a_n1: i32,
    pub rms: RmsNormParams,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub x2_frac: u32,
    pub frac_wide: u32,
    /// per q-head Q-projection cast frac.
    pub qk_proj_frac_q: &'a [u32],
    /// per kv-group K-projection cast frac.
    pub qk_proj_frac_k: &'a [u32],
    /// per kv-group V-projection cast frac.
    pub v_proj_frac: &'a [u32],
    /// **The rotation, DECLARED not SUPPLIED.** The verifier derives `(C, S)`
    /// and `rope_out_frac` from this config; it used to be handed the tables
    /// themselves, out of the prover's own witness. See [`derive_rope`].
    pub rope_cfg: &'a RopeConfig,
    /// per q-head, per query-row folded denominator.
    pub sum_exp_int: &'a [Vec<u128>],
    pub sum_exp_field: &'a [Vec<B>],
    pub attn_frac: u32,
}

/// Verify one q-head's Q-path chain, returning (n1_op_Q claim, V_g claim, Kᵀ_g
/// claim). The V_g / Kᵀ_g claims are batched + reduced per group by the caller.
fn verify_head_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnFaithfulVerify<'_>,
    rope: &DerivedRope,
    h: usize,
    attn_h_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &HeadProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let (nm, nd, ns) = (p.n_model_vars, p.n_dim_vars, p.n_s_vars);
    let tables = wide_exp_tables_for(nd);

    // The shape-derived denominator ceiling, carrying `Wo`'s fp8 unscale: the
    // faithful path folds `2^s_wo` into `D` (`sum_exp_int` is built as
    // `d << s_wo`), so the bound is `s·2^out_frac_bits·2^s_wo`. Refuses a `D`
    // no softmax over this shape can produce, independently of the
    // `exp_row_sums[i] * s_wo_pow == sum_exp_field[h][i]` tie below.
    let max_d = denominator_ceiling_scaled(1usize << ns, &tables.cfg, p.wo.s)?;
    let u_claim = verify_softmax_requant_matrix_ext(
        &p.sum_exp_int[h], &p.sum_exp_field[h], max_d, p.attn_frac, ns, nm, attn_h_claim, transcript, &proof.requant,
    )?;
    let av_claim = verify_chained_matmul_fused_ext(
        pcs, ns, nd, nm, p.wo.c, &head_bits(h, p.wo.n_head_vars), &u_claim, transcript, &proof.wo_matmul,
    )?;
    let (exp_claim, v_claim) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim, transcript, &proof.av_matmul)?;
    let (scaled_claim, exp_row_sums) = verify_wide_exp_matrix_ext(ns, ns, &tables, &exp_claim, transcript, &proof.wide_exp)?;
    // Bind the requant's public denominator D to Σⱼexp (folded by Wo's 2^s_wo), so
    // the softmax normalizer is the true sum of the wide-exp-bound exp values.
    let s_wo_pow = pow2::<B>(p.wo.s);
    for i in 0..(1usize << ns) {
        if exp_row_sums[i] * s_wo_pow != p.sum_exp_field[h][i] {
            return None;
        }
    }
    // DERIVED, not supplied: the sequence width already determines the mask.
    let mask_at = eval_base_at_ext(&causal_mask_ss(p.n_s_vars), &scaled_claim.point);
    let scores_claim = EvalClaim {
        point: scaled_claim.point.clone(),
        value: (scaled_claim.value - mask_at) * lift(pow2::<B>(half_spec(nd) as i32)),
    };
    let (q_claim, kt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &scores_claim, transcript, &proof.qk_matmul)?;

    // Q path.
    let q_roped_claim = verify_chained_ext::<Fp8>(&q_claim, ns + nd, rope.out_frac, transcript, &proof.q_cast).ok()?;
    let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &proof.q_rope)?;
    let q_pre_wide_claim =
        verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, p.qk_proj_frac_q[h], transcript, &proof.q_pre_cast).ok()?;
    let q_prod = unscale(q_pre_wide_claim, p.s_a_n1 + p.wq.s);
    let n1_op_q = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, p.wq.c, &head_bits(h, p.wq.n_head_vars), &q_prod, transcript, &proof.wq_matmul,
    )?;

    Some((n1_op_q, v_claim, kt_claim))
}

/// Verify one kv-group: batch its V/Kᵀ claims, then the V and K paths (Wv_g/Wk_g
/// opened once). Returns (n1_op_V, n1_op_K).
fn verify_group_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnFaithfulVerify<'_>,
    rope: &DerivedRope,
    g: usize,
    v_claims: &[EvalClaim<E>],
    kt_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &KvGroupProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (nm, nd, ns) = (p.n_model_vars, p.n_dim_vars, p.n_s_vars);

    // V path.
    let v_claim = verify_batch_n_ext(ns + nd, v_claims, transcript, &proof.v_batch)?;
    let v_wide_claim = verify_chained_ext::<Fp8>(&v_claim, ns + nd, p.v_proj_frac[g], transcript, &proof.v_cast).ok()?;
    let v_prod = unscale(v_wide_claim, p.s_a_n1 + p.wv.s);
    let n1_op_v = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, p.wv.c, &head_bits(g, p.wv.n_head_vars), &v_prod, transcript, &proof.wv_matmul,
    )?;

    // K path.
    let kt_claim = verify_batch_n_ext(ns + nd, kt_claims, transcript, &proof.kt_batch)?;
    let k_claim = transpose_claim(&kt_claim, ns);
    let k_roped_claim = verify_chained_ext::<Fp8>(&k_claim, ns + nd, rope.out_frac, transcript, &proof.k_cast).ok()?;
    let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &proof.k_rope)?;
    let k_pre_wide_claim =
        verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, p.qk_proj_frac_k[g], transcript, &proof.k_pre_cast).ok()?;
    let k_prod = unscale(k_pre_wide_claim, p.s_a_n1 + p.wk.s);
    let n1_op_k = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, p.wk.c, &head_bits(g, p.wk.n_head_vars), &k_prod, transcript, &proof.wk_matmul,
    )?;

    Some((n1_op_v, n1_op_k))
}

/// THE VALIDATION PREAMBLE for [`AttnFaithfulVerify`], run by BOTH the serial
/// and the RLC-batched verifier before either touches a sub-proof.
///
/// Every row is an equality against a value this struct already carries; see
/// `stark::layer_ext`'s preamble note for why the host `_ext` family had none of
/// them and the resident family has had all of them since VERIFIER-BOUNDARY #2.
/// The one row that needs a value from OUTSIDE the struct — `rms.in_frac`
/// against the producing buffer's reveal — is paid by
/// `stark::model::faithful_ext::validate_exponent_chain`, which is the only place
/// that holds both ends.
fn attn_faithful_rows_ok(p: &AttnFaithfulVerify<'_>) -> bool {
    use crate::stark::layer_ext::{norm_rows_ok, projection_fracs_ok};
    // Arity first: every per-head row below indexes these, and a short slice
    // must be a refusal rather than a panic (round 11 §4/§5, totality).
    if p.n_kv_heads == 0 || p.n_q_heads % p.n_kv_heads != 0 {
        return false;
    }
    if p.qk_proj_frac_q.len() != p.n_q_heads
        || p.sum_exp_int.len() != p.n_q_heads
        || p.sum_exp_field.len() != p.n_q_heads
        || p.qk_proj_frac_k.len() != p.n_kv_heads
        || p.v_proj_frac.len() != p.n_kv_heads
    {
        return false;
    }
    // The residual cast rides the attention output's grid: the forward sets
    // `x2_frac = attn_frac` and the two are then spent at different sites, so
    // nothing but this row relates them.
    if p.x2_frac != p.attn_frac {
        return false;
    }
    // `attn_frac = max(in_frac, max_h num_frac)` — a FLOOR the requant verifier
    // does not have. `verify_softmax_requant_matrix_ext` bounds `out_frac` from
    // ABOVE (`MAX_OUT_FRAC`) and not from below, so a coarse `attn_frac` proves
    // near-hard attention as the real model (round 11's hand-over to round 12).
    // This is the part of that floor the verifier can derive: `num_frac` is
    // `vf_g + wf_h` and `wf_h` is a property of a COMMITTED weight the verifier
    // does not hold, so the `max_h` half of it stays open — see PREAMBLE_PORT.md.
    if p.attn_frac < p.rms.in_frac {
        return false;
    }
    norm_rows_ok(&p.rms, p.frac_wide, p.n_model_vars, None)
        && projection_fracs_ok(p.qk_proj_frac_q, p.s_a_n1, |_| p.wq.s)
        && projection_fracs_ok(p.qk_proj_frac_k, p.s_a_n1, |_| p.wk.s)
        && projection_fracs_ok(p.v_proj_frac, p.s_a_n1, |_| p.wv.s)
}

/// Verifier for `prove_attn_faithful_ext`.
pub fn verify_attn_faithful_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnFaithfulVerify<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnFaithfulProofExt,
) -> Option<EvalClaim<E>> {
    use crate::hash_pcs::MultilinearPcs;
    let (nm, ns) = (p.n_model_vars, p.n_s_vars);
    if !attn_faithful_rows_ok(p) {
        return None;
    }
    if proof.heads.len() != p.n_q_heads || proof.groups.len() != p.n_kv_heads {
        return None;
    }
    let group = p.n_q_heads / p.n_kv_heads;
    let tables = wide_exp_tables_for(p.n_dim_vars);
    let rope = derive_rope(p.rope_cfg, p.n_s_vars, p.n_dim_vars)?;
    for c in [p.wq.c, p.wk.c, p.wv.c, p.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    let wide2 = verify_chained_ext::<Bf16>(x2_claim, ns + nm, p.x2_frac, transcript, &proof.x2_cast).ok()?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - proof.attn_at };

    // Reduce each head's Q path, checking Σ_h attn_h(ρ) == attn(ρ), and collect the
    // V_g / Kᵀ_g claims per group.
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(p.n_q_heads);
    let mut v_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); p.n_kv_heads];
    let mut kt_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); p.n_kv_heads];
    let mut attn_sum = crate::goldilocks::lift(B::from(0u64));
    for h in 0..p.n_q_heads {
        let hp = &proof.heads[h];
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&hp.attn_h_at));
        attn_sum += hp.attn_h_at;
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: hp.attn_h_at };
        let (n1_op_q, v_claim, kt_claim) = verify_head_ext(pcs, p, &rope, h, &attn_h_claim, transcript, hp)?;
        n1_op_q_claims.push(n1_op_q);
        v_by_group[h / group].push(v_claim);
        kt_by_group[h / group].push(kt_claim);
    }
    if attn_sum != proof.attn_at {
        return None; // the per-head reveals must sum to the revealed attn(ρ).
    }

    // Per kv-group: batch its V/Kᵀ claims and reduce (Wv_g/Wk_g opened once).
    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * p.n_kv_heads);
    for g in 0..p.n_kv_heads {
        let (n1_op_v, n1_op_k) =
            verify_group_ext(pcs, p, &rope, g, &v_by_group[g], &kt_by_group[g], transcript, &proof.groups[g])?;
        n1_op_kv_claims.push(n1_op_v);
        n1_op_kv_claims.push(n1_op_k);
    }

    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let n1_op_claim = verify_batch_n_ext(ns + nm, &all_n1_op, transcript, &proof.n1_op_batch)?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, p.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, p.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_b = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    verify_batch_n_ext(ns + nm, &[x_a, x_b], transcript, &proof.x_batch)
}

// ===========================================================================
// RLC-BATCHED forward faithful attention (#5b lever). Identical arithmetic to
// `prove_attn_faithful_ext`, but the per-q-head `av = exp·V` and `scores = Q·Kᵀ`
// virtual-matmul sum-checks — 2 per head, un-batched in the original serial
// `for h` loop — are collapsed into ONE RLC batched sum-check each (via
// `prove_matmul_virtual_batch_ext`). The head chain is split into three phases so
// every head reaches the batched stage together:
//   Phase 1 (per head): requant → Wo matmul → av_claim.
//   BATCH: av = exp·V over all heads → (exp_h, V_g) claims.
//   Phase 2 (per head): wide-exp → masked-scale → scores_claim.
//   BATCH: scores = Q·Kᵀ over all heads → (Q_h, Kᵀ_g) claims.
//   Phase 3 (per head): Q path (casts/rope/Wq) → n1_op_q.
// The transcript order differs from the oracle (so the proof is NOT byte-identical)
// but the witness — hence logits/argmax — is untouched. The un-batched
// `prove_attn_faithful_ext` remains the bit-exact oracle.
// ===========================================================================

thread_local! {
    /// Per-thread override for [`attn_batch_enabled`] (takes precedence over the
    /// env var), so tests can force the batched forward path deterministically
    /// without a process-global env race. Mirrors `cast::FORCE_LOGUP_CAST`.
    static FORCE_ATTN_BATCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `ZKML_ATTN_BATCH` opt-in (default OFF): when set, whole-model forward provers
/// route the attention half through [`prove_attn_faithful_batched_ext`] (the
/// per-q-head `av`/`scores` virtual matmuls RLC-batched) instead of the serial
/// [`prove_attn_faithful_ext`]. Value-sensitive (`0`/`false`/`off`/`no`/empty =
/// OFF) so an A/B loop toggling `0` vs `1` works. A per-thread override
/// ([`set_attn_batch_for_thread`]) wins over the env var.
pub fn attn_batch_enabled() -> bool {
    FORCE_ATTN_BATCH.with(|f| f.get()).unwrap_or_else(|| match std::env::var("ZKML_ATTN_BATCH") {
        Ok(v) => !matches!(v.trim(), "" | "0" | "false" | "off" | "no"),
        Err(_) => false,
    })
}

/// Force [`attn_batch_enabled`] on/off for the current thread (test hook).
pub fn set_attn_batch_for_thread(on: bool) {
    FORCE_ATTN_BATCH.with(|f| f.set(Some(on)));
}

/// Clear the per-thread [`attn_batch_enabled`] override (fall back to the env).
pub fn clear_attn_batch_for_thread() {
    FORCE_ATTN_BATCH.with(|f| f.set(None));
}

/// Per-q-head proof for the batched forward path — `HeadProofExt` minus the two
/// virtual matmuls (`av_matmul`/`qk_matmul`), which move to the shared batches.
pub struct HeadBatchedProofExt {
    pub attn_h_at: E,
    pub requant: SoftmaxRequantProofExt,
    pub wo_matmul: ChainedMatmulExtProof,
    pub wide_exp: WideExpMatrixProofExt,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: ChainedMatmulExtProof,
}

pub struct AttnFaithfulBatchedProofExt {
    pub x2_cast: CastProof<B, Bf16>,
    pub attn_at: E,
    pub heads: Vec<HeadBatchedProofExt>,
    /// `av = exp·V` batched over all q-heads (instance order = head order).
    pub av_batch: MatmulVirtualBatchProofExt,
    /// `scores = Q·Kᵀ` batched over all q-heads.
    pub qk_batch: MatmulVirtualBatchProofExt,
    pub groups: Vec<KvGroupProofExt>,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// Prover for the RLC-batched forward faithful attention half. See module note.
pub fn prove_attn_faithful_batched_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, AttnFaithfulBatchedProofExt) {
    use crate::hash_pcs::MultilinearPcs;
    let (nm, ns, nd) = (wit.n_model_vars, wit.n_s_vars, wit.n_dim_vars);
    for c in [w.wq.c, w.wk.c, w.wv.c, w.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // x2 = bf16(x + attn) -> wide sum, split into x_a + attn.
    let (wide2, x2_cast) =
        prove_chained_ext::<Bf16>(&wit.x2_wide, &wit.x2_out, ns + nm, wit.x2_frac, x2_claim, transcript);
    let attn_at = eval_base_at_ext(&wit.attn, &wide2.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - attn_at };

    // ---- Phase 1 (per head): attn_h reveal → requant → Wo matmul → av_claim. ----
    let mut av_claims: Vec<EvalClaim<E>> = Vec::with_capacity(wit.n_q_heads);
    let mut attn_h_ats: Vec<E> = Vec::with_capacity(wit.n_q_heads);
    let mut requants: Vec<SoftmaxRequantProofExt> = Vec::with_capacity(wit.n_q_heads);
    let mut wo_matmuls: Vec<ChainedMatmulExtProof> = Vec::with_capacity(wit.n_q_heads);
    for h in 0..wit.n_q_heads {
        let hw = &wit.heads[h];
        let attn_h_at = eval_base_at_ext(&hw.attn_fixed, &wide2.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_h_at));
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: attn_h_at };
        let (u_claim, requant) = prove_softmax_requant_matrix_ext(
            &hw.u_int, &hw.sum_exp_int, &hw.sum_exp_field, wit.attn_frac, hw.num_frac, ns, nm, &attn_h_claim, transcript,
        );
        let (av_claim, wo_matmul) = prove_chained_matmul_fused_ext(
            pcs, &hw.av, &w.wo.heads[h], w.wo.prover, &head_bits(h, w.wo.n_head_vars), &u_claim, transcript,
        );
        av_claims.push(av_claim);
        attn_h_ats.push(attn_h_at);
        requants.push(requant);
        wo_matmuls.push(wo_matmul);
    }

    // ---- BATCH: av = exp·V over all q-heads (shared contraction ns). ----
    let av_instances: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> = (0..wit.n_q_heads)
        .map(|h| (&wit.heads[h].exp_mat, &wit.kv[wit.heads[h].g].v, &av_claims[h]))
        .collect();
    let (av_out, av_batch) = prove_matmul_virtual_batch_ext(&av_instances, transcript);

    // ---- Phase 2 (per head): wide-exp → masked-scale → scores_claim; collect V_g. ----
    let mut scores_claims: Vec<EvalClaim<E>> = Vec::with_capacity(wit.n_q_heads);
    let mut wide_exps: Vec<WideExpMatrixProofExt> = Vec::with_capacity(wit.n_q_heads);
    let mut v_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); wit.n_kv_heads];
    for (h, (exp_claim, v_claim)) in av_out.into_iter().enumerate() {
        let hw = &wit.heads[h];
        v_by_group[hw.g].push(v_claim);
        let (scaled_claim, wide_exp) =
            prove_wide_exp_matrix_ext(&hw.scaled, ns, ns, &wit.tables, &exp_claim, transcript);
        let mask_at = eval_base_at_ext(&wit.mask, &scaled_claim.point);
        let scores_claim = EvalClaim {
            point: scaled_claim.point.clone(),
            value: (scaled_claim.value - mask_at) * lift(pow2::<B>(wit.half as i32)),
        };
        scores_claims.push(scores_claim);
        wide_exps.push(wide_exp);
    }

    // ---- BATCH: scores = Q·Kᵀ over all q-heads (shared contraction nd). ----
    let qk_instances: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> = (0..wit.n_q_heads)
        .map(|h| (&wit.heads[h].q, &wit.kv[wit.heads[h].g].kt, &scores_claims[h]))
        .collect();
    let (qk_out, qk_batch) = prove_matmul_virtual_batch_ext(&qk_instances, transcript);

    // ---- Phase 3 (per head): Q path → n1_op_q; collect Kᵀ_g. ----
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(wit.n_q_heads);
    let mut kt_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); wit.n_kv_heads];
    let mut q_casts: Vec<CastProof<B, Fp8>> = Vec::with_capacity(wit.n_q_heads);
    let mut q_ropes: Vec<GenRopeProofExt> = Vec::with_capacity(wit.n_q_heads);
    let mut q_pre_casts: Vec<CastProof<B, Fp8>> = Vec::with_capacity(wit.n_q_heads);
    let mut wq_matmuls: Vec<ChainedMatmulExtProof> = Vec::with_capacity(wit.n_q_heads);
    for (h, (q_claim, kt_claim)) in qk_out.into_iter().enumerate() {
        let hw = &wit.heads[h];
        kt_by_group[hw.g].push(kt_claim);
        let (q_roped_claim, q_cast) =
            prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, wit.rope_out_frac, &q_claim, transcript);
        let (q_pre_claim, q_rope) =
            prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
        let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(
            &hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript,
        );
        let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + w.wq.s);
        let (n1_op_q, wq_matmul) = prove_chained_matmul_fused_ext(
            pcs, &n1_op_mat, &w.wq.heads[h], w.wq.prover, &head_bits(h, w.wq.n_head_vars), &q_prod, transcript,
        );
        n1_op_q_claims.push(n1_op_q);
        q_casts.push(q_cast);
        q_ropes.push(q_rope);
        q_pre_casts.push(q_pre_cast);
        wq_matmuls.push(wq_matmul);
    }

    // Per kv-group: batch its V/Kᵀ claims and open Wv_g/Wk_g once each.
    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * wit.n_kv_heads);
    let mut group_proofs = Vec::with_capacity(wit.n_kv_heads);
    for g in 0..wit.n_kv_heads {
        let (n1_op_v, n1_op_k, gp) =
            prove_group_ext(pcs, wit, w, g, &n1_op_mat, &v_by_group[g], &kt_by_group[g], transcript);
        n1_op_kv_claims.push(n1_op_v);
        n1_op_kv_claims.push(n1_op_k);
        group_proofs.push(gp);
    }

    // Fuse every n1_op claim, then rescale -> bf16 -> rmsnorm -> x (identical tail).
    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &all_n1_op, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(
        &wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, ns + nm, &n1_op_claim, transcript,
    );
    let (wide_claim, n1_cast) =
        prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, ns + nm, wit.frac_wide, &n1_claim, transcript);
    let (x_b, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, ns, &wide_claim, transcript);
    let (x_claim, x_batch) = prove_batch_n_ext(&wit.x_evals, ns + nm, &[x_a, x_b], transcript);

    // Assemble the per-head proofs (all pieces produced in head order).
    let heads: Vec<HeadBatchedProofExt> = attn_h_ats
        .into_iter()
        .zip(requants)
        .zip(wo_matmuls)
        .zip(wide_exps)
        .zip(q_casts)
        .zip(q_ropes)
        .zip(q_pre_casts)
        .zip(wq_matmuls)
        .map(|(((((((attn_h_at, requant), wo_matmul), wide_exp), q_cast), q_rope), q_pre_cast), wq_matmul)| {
            HeadBatchedProofExt { attn_h_at, requant, wo_matmul, wide_exp, q_cast, q_rope, q_pre_cast, wq_matmul }
        })
        .collect();

    (
        x_claim,
        AttnFaithfulBatchedProofExt {
            x2_cast, attn_at, heads, av_batch, qk_batch, groups: group_proofs, n1_op_batch, rescale, n1_cast, rmsnorm,
            x_batch,
        },
    )
}

/// Verifier for [`prove_attn_faithful_batched_ext`]. Mirrors the three-phase
/// structure; the two virtual-matmul batches reduce every head at once.
pub fn verify_attn_faithful_batched_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnFaithfulVerify<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnFaithfulBatchedProofExt,
) -> Option<EvalClaim<E>> {
    use crate::hash_pcs::MultilinearPcs;
    let (nm, ns, nd) = (p.n_model_vars, p.n_s_vars, p.n_dim_vars);
    if !attn_faithful_rows_ok(p) {
        return None;
    }
    if proof.heads.len() != p.n_q_heads || proof.groups.len() != p.n_kv_heads {
        return None;
    }
    let group = p.n_q_heads / p.n_kv_heads;
    let tables = wide_exp_tables_for(p.n_dim_vars);
    let rope = derive_rope(p.rope_cfg, p.n_s_vars, p.n_dim_vars)?;
    for c in [p.wq.c, p.wk.c, p.wv.c, p.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    let wide2 = verify_chained_ext::<Bf16>(x2_claim, ns + nm, p.x2_frac, transcript, &proof.x2_cast).ok()?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - proof.attn_at };

    // ---- Phase 1: per head requant → Wo matmul → av_claim; check Σ attn_h == attn. ----
    let mut av_claims: Vec<EvalClaim<E>> = Vec::with_capacity(p.n_q_heads);
    let mut attn_sum = crate::goldilocks::lift(B::from(0u64));
    for h in 0..p.n_q_heads {
        let hp = &proof.heads[h];
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&hp.attn_h_at));
        attn_sum += hp.attn_h_at;
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: hp.attn_h_at };
        // Same `2^s_wo`-folded ceiling as `verify_head_ext`; see there.
        let max_d = denominator_ceiling_scaled(1usize << ns, &wide_exp_tables_for(nd).cfg, p.wo.s)?;
        let u_claim = verify_softmax_requant_matrix_ext(
            &p.sum_exp_int[h], &p.sum_exp_field[h], max_d, p.attn_frac, ns, nm, &attn_h_claim, transcript, &hp.requant,
        )?;
        let av_claim = verify_chained_matmul_fused_ext(
            pcs, ns, nd, nm, p.wo.c, &head_bits(h, p.wo.n_head_vars), &u_claim, transcript, &hp.wo_matmul,
        )?;
        av_claims.push(av_claim);
    }
    if attn_sum != proof.attn_at {
        return None; // the per-head reveals must sum to the revealed attn(ρ).
    }

    // ---- BATCH: av = exp·V. Shapes (a_nr=ns, b_nr=ns, b_nc=nd). ----
    let av_shapes: Vec<(usize, usize, usize)> = vec![(ns, ns, nd); p.n_q_heads];
    let av_out = verify_matmul_virtual_batch_ext(&av_shapes, &av_claims, transcript, &proof.av_batch)?;

    // ---- Phase 2: per head wide-exp → masked-scale → scores_claim; collect V_g. ----
    let mut scores_claims: Vec<EvalClaim<E>> = Vec::with_capacity(p.n_q_heads);
    let mut v_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); p.n_kv_heads];
    let s_wo_pow = pow2::<B>(p.wo.s);
    for (h, (exp_claim, v_claim)) in av_out.into_iter().enumerate() {
        v_by_group[h / group].push(v_claim);
        let (scaled_claim, exp_row_sums) =
            verify_wide_exp_matrix_ext(ns, ns, &tables, &exp_claim, transcript, &proof.heads[h].wide_exp)?;
        // Bind the requant's public denominator D to Σⱼexp (folded by Wo's 2^s_wo).
        for i in 0..(1usize << ns) {
            if exp_row_sums[i] * s_wo_pow != p.sum_exp_field[h][i] {
                return None;
            }
        }
        // DERIVED, not supplied: the sequence width already determines the mask.
    let mask_at = eval_base_at_ext(&causal_mask_ss(p.n_s_vars), &scaled_claim.point);
        let scores_claim = EvalClaim {
            point: scaled_claim.point.clone(),
            value: (scaled_claim.value - mask_at) * lift(pow2::<B>(half_spec(nd) as i32)),
        };
        scores_claims.push(scores_claim);
    }

    // ---- BATCH: scores = Q·Kᵀ. Shapes (a_nr=ns, b_nr=nd, b_nc=ns). ----
    let qk_shapes: Vec<(usize, usize, usize)> = vec![(ns, nd, ns); p.n_q_heads];
    let qk_out = verify_matmul_virtual_batch_ext(&qk_shapes, &scores_claims, transcript, &proof.qk_batch)?;

    // ---- Phase 3: per head Q path → n1_op_q; collect Kᵀ_g. ----
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(p.n_q_heads);
    let mut kt_by_group: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); p.n_kv_heads];
    for (h, (q_claim, kt_claim)) in qk_out.into_iter().enumerate() {
        kt_by_group[h / group].push(kt_claim);
        let hp = &proof.heads[h];
        let q_roped_claim = verify_chained_ext::<Fp8>(&q_claim, ns + nd, rope.out_frac, transcript, &hp.q_cast).ok()?;
        let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &hp.q_rope)?;
        let q_pre_wide_claim =
            verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, p.qk_proj_frac_q[h], transcript, &hp.q_pre_cast).ok()?;
        let q_prod = unscale(q_pre_wide_claim, p.s_a_n1 + p.wq.s);
        let n1_op_q = verify_chained_matmul_fused_ext(
            pcs, ns, nm, nd, p.wq.c, &head_bits(h, p.wq.n_head_vars), &q_prod, transcript, &hp.wq_matmul,
        )?;
        n1_op_q_claims.push(n1_op_q);
    }

    // Per kv-group: batch its V/Kᵀ claims and reduce (Wv_g/Wk_g opened once).
    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * p.n_kv_heads);
    for g in 0..p.n_kv_heads {
        let (n1_op_v, n1_op_k) =
            verify_group_ext(pcs, p, &rope, g, &v_by_group[g], &kt_by_group[g], transcript, &proof.groups[g])?;
        n1_op_kv_claims.push(n1_op_v);
        n1_op_kv_claims.push(n1_op_k);
    }

    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let n1_op_claim = verify_batch_n_ext(ns + nm, &all_n1_op, transcript, &proof.n1_op_batch)?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, p.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, p.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_b = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    verify_batch_n_ext(ns + nm, &[x_a, x_b], transcript, &proof.x_batch)
}

// ===========================================================================
// ACTIVATION FORWARD-CLOSURE (single head/kv) — the piece that makes the
// attention BLOCK BACKWARD fully commit-nothing.
//
// The block backward's gradient side (grad_x → grad_Q/K/V → grad_av → grad_out)
// leaves the forward activations Q/K/V/P committed. This closure reduces those
// four anchor claims — exactly as the FAITHFUL forward computed them — down to
// the shared `x` residual anchor, opening Wq/Wk/Wv (a SECOND time; the gradient
// side opened them too). It reuses the forward's own path reductions:
//   P (S×S) --[softmax forward-close]--> Q_p claim + Kᵀ_p claim
//   batch Q_core+Q_p → Q ;  batch K_core+K_p(=transpose Kᵀ_p) → K
//   Q --[fp8·rope·fp8·unscale·Wq]--> n1_op ;  K --[…·Wk]--> n1_op ;  V --[fp8·unscale·Wv]--> n1_op
//   batch n1_op(q,k,v) --[rescale·bf16·rmsnorm]--> x
// Single head/kv; the GQA head/group loop layers on next. The V/Kᵀ operands the
// forward committed are here reduced through the SAME projection paths as the
// forward's `prove_group_ext`.
// ===========================================================================

/// P's fractional bits for the materialized-softmax closure (see
/// `prove_attn_softmax_forward_close_ext`): a fixed public protocol parameter.
pub const ATTN_P_FRAC: u32 = 16;

/// Recompute the unnormalized exp integers + per-row Σexp from the masked scaled
/// scores (the same Goldilocks-safe rescale chain the forward uses), for the P
/// forward-closure numerator/denominator.
fn recompute_exp(scaled: &[B], n_s_vars: usize, tables: &WideExpTables<B>) -> (Vec<i128>, Vec<u128>, Vec<B>) {
    let s = 1usize << n_s_vars;
    let mut exp_int = vec![0i128; s * s];
    let mut sum = vec![0u128; s];
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&scaled[i * s..(i + 1) * s], &tables.cfg);
        for j in 0..s {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * s + j] = e as i128;
            sum[i] += e as u128;
        }
    }
    let sum_f: Vec<B> = sum.iter().map(|&d| B::from(d as u64)).collect();
    (exp_int, sum, sum_f)
}

pub struct AttnActivationCloseProofExt {
    pub sm_close: AttnSoftmaxFwdCloseProofExt,
    pub q_batch: BatchTwoProofExt,
    pub k_batch: BatchTwoProofExt,
    // Q path
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: ChainedMatmulExtProof,
    // K path
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: ChainedMatmulExtProof,
    // V path
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: ChainedMatmulExtProof,
    // shared tail
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
}

/// Prover: reduce the Q/K/V/P activation-anchor claims to the `x` residual claim,
/// opening Wq/Wk/Wv. Single head/kv.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_activation_close_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    q_claim: &EvalClaim<E>,
    k_claim: &EvalClaim<E>,
    v_claim: &EvalClaim<E>,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, AttnActivationCloseProofExt) {
    let (nm, ns, nd) = (wit.n_model_vars, wit.n_s_vars, wit.n_dim_vars);
    let hw = &wit.heads[0];
    let kvw = &wit.kv[0];
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // P forward-close → Q_p + Kᵀ_p (materialized softmax, mirrors the forward).
    let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &wit.tables);
    let sm_wit = AttnSoftmaxFwdCloseWitness {
        n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        p_frac: ATTN_P_FRAC, scaled: &hw.scaled, q: &hw.q, kt: &kvw.kt,
    };
    let (q_p, kt_p, sm_close) =
        prove_attn_softmax_forward_close_ext(&sm_wit, &wit.tables, &wit.mask, wit.half, p_claim, transcript);

    // Batch the core-side Q/K claims with the P-closure's Q/K claims.
    let (q_all, q_batch) =
        prove_batch_two_ext(&hw.q.evals, ns + nd, &q_claim.point, q_claim.value, &q_p.point, q_p.value, transcript);
    let k_p = transpose_claim(&kt_p, ns);
    let (k_all, k_batch) =
        prove_batch_two_ext(&kvw.k.evals, ns + nd, &k_claim.point, k_claim.value, &k_p.point, k_p.value, transcript);

    // Q path: Q = fp8(rope(fp8(n1_op·Wq))) → n1_op (opens Wq).
    let (q_roped_claim, q_cast) =
        prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, wit.rope_out_frac, &q_all, transcript);
    let (q_pre_claim, q_rope) =
        prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
    let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(
        &hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript,
    );
    let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + w.wq.s);
    let (n1_op_q, wq_matmul) = prove_chained_matmul_fused_ext(
        pcs, &n1_op_mat, &w.wq.heads[0], w.wq.prover, &head_bits(0, w.wq.n_head_vars), &q_prod, transcript,
    );

    // K path: K = fp8(rope(fp8(n1_op·Wk))) → n1_op (opens Wk).
    let (k_roped_claim, k_cast) =
        prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, wit.rope_out_frac, &k_all, transcript);
    let (k_pre_claim, k_rope) =
        prove_gen_rope_chained_ext(&kvw.k_pre, &wit.rope_c, &wit.rope_s, &k_roped_claim, transcript);
    let (k_pre_wide_claim, k_pre_cast) = prove_chained_ext::<Fp8>(
        &kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript,
    );
    let k_prod = unscale(k_pre_wide_claim, wit.s_a_n1 + w.wk.s);
    let (n1_op_k, wk_matmul) = prove_chained_matmul_fused_ext(
        pcs, &n1_op_mat, &w.wk.heads[0], w.wk.prover, &head_bits(0, w.wk.n_head_vars), &k_prod, transcript,
    );

    // V path: V = fp8(n1_op·Wv) → n1_op (opens Wv).
    let (v_wide_claim, v_cast) =
        prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, v_claim, transcript);
    let v_prod = unscale(v_wide_claim, wit.s_a_n1 + w.wv.s);
    let (n1_op_v, wv_matmul) = prove_chained_matmul_fused_ext(
        pcs, &n1_op_mat, &w.wv.heads[0], w.wv.prover, &head_bits(0, w.wv.n_head_vars), &v_prod, transcript,
    );

    // Shared tail: batch n1_op(q,k,v) → rescale → bf16 → rmsnorm → x.
    let (n1_op_claim, n1_op_batch) =
        prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &[n1_op_q, n1_op_k, n1_op_v], transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(
        &wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, ns + nm, &n1_op_claim, transcript,
    );
    let (wide_claim, n1_cast) =
        prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, ns + nm, wit.frac_wide, &n1_claim, transcript);
    let (x_claim, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, ns, &wide_claim, transcript);

    (
        x_claim,
        AttnActivationCloseProofExt {
            sm_close, q_batch, k_batch, q_cast, q_rope, q_pre_cast, wq_matmul, k_cast, k_rope, k_pre_cast, wk_matmul,
            v_cast, wv_matmul, n1_op_batch, rescale, n1_cast, rmsnorm,
        },
    )
}

/// Public verifier inputs for `prove_attn_activation_close_ext` (single head/kv).
pub struct AttnActivationCloseVerify<'a> {
    pub wq: CwV<'a>,
    pub wk: CwV<'a>,
    pub wv: CwV<'a>,
    pub s_a_n1: i32,
    pub rms: RmsNormParams,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub frac_wide: u32,
    pub qk_proj_frac_q: u32,
    pub qk_proj_frac_k: u32,
    pub v_proj_frac: u32,
    /// **The rotation, DECLARED not SUPPLIED.** The verifier derives `(C, S)`
    /// and `rope_out_frac` from this config; it used to be handed the tables
    /// themselves, out of the prover's own witness. See [`derive_rope`].
    pub rope_cfg: &'a RopeConfig,
    pub p_frac: u32,
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
}

/// Verifier for `prove_attn_activation_close_ext`. Returns the `x` residual claim.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_activation_close_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    vp: &AttnActivationCloseVerify<'_>,
    q_claim: &EvalClaim<E>,
    k_claim: &EvalClaim<E>,
    v_claim: &EvalClaim<E>,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnActivationCloseProofExt,
) -> Option<EvalClaim<E>> {
    let (nm, ns, nd) = (vp.n_model_vars, vp.n_s_vars, vp.n_dim_vars);
    // THE PREAMBLE (see `stark::layer_ext`). Single-head twin of
    // `attn_faithful_rows_ok`; this struct has no `attn_frac`/`x2_frac` (the
    // activation closure is entered at the softmax, not at the residual).
    {
        use crate::stark::layer_ext::{norm_rows_ok, projection_frac_ok};
        if !norm_rows_ok(&vp.rms, vp.frac_wide, vp.n_model_vars, None)
            || !projection_frac_ok(vp.qk_proj_frac_q, vp.s_a_n1, vp.wq.s)
            || !projection_frac_ok(vp.qk_proj_frac_k, vp.s_a_n1, vp.wk.s)
            || !projection_frac_ok(vp.v_proj_frac, vp.s_a_n1, vp.wv.s)
        {
            return None;
        }
    }
    let tables = wide_exp_tables_for(vp.n_dim_vars);
    let rope = derive_rope(vp.rope_cfg, vp.n_s_vars, vp.n_dim_vars)?;

    let (q_p, kt_p) = verify_attn_softmax_forward_close_ext(
        ns, nd, &tables, half_spec(nd), vp.p_frac, p_claim, transcript,
        &proof.sm_close,
    )?;
    let q_all = verify_batch_two_ext(
        ns + nd, &q_claim.point, q_claim.value, &q_p.point, q_p.value, transcript, &proof.q_batch,
    )?;
    let k_p = transpose_claim(&kt_p, ns);
    let k_all = verify_batch_two_ext(
        ns + nd, &k_claim.point, k_claim.value, &k_p.point, k_p.value, transcript, &proof.k_batch,
    )?;

    // Q path.
    let q_roped_claim = verify_chained_ext::<Fp8>(&q_all, ns + nd, rope.out_frac, transcript, &proof.q_cast).ok()?;
    let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &proof.q_rope)?;
    let q_pre_wide_claim =
        verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, vp.qk_proj_frac_q, transcript, &proof.q_pre_cast).ok()?;
    let q_prod = unscale(q_pre_wide_claim, vp.s_a_n1 + vp.wq.s);
    let n1_op_q = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, vp.wq.c, &head_bits(0, vp.wq.n_head_vars), &q_prod, transcript, &proof.wq_matmul,
    )?;

    // K path.
    let k_roped_claim = verify_chained_ext::<Fp8>(&k_all, ns + nd, rope.out_frac, transcript, &proof.k_cast).ok()?;
    let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &proof.k_rope)?;
    let k_pre_wide_claim =
        verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, vp.qk_proj_frac_k, transcript, &proof.k_pre_cast).ok()?;
    let k_prod = unscale(k_pre_wide_claim, vp.s_a_n1 + vp.wk.s);
    let n1_op_k = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, vp.wk.c, &head_bits(0, vp.wk.n_head_vars), &k_prod, transcript, &proof.wk_matmul,
    )?;

    // V path.
    let v_wide_claim = verify_chained_ext::<Fp8>(v_claim, ns + nd, vp.v_proj_frac, transcript, &proof.v_cast).ok()?;
    let v_prod = unscale(v_wide_claim, vp.s_a_n1 + vp.wv.s);
    let n1_op_v = verify_chained_matmul_fused_ext(
        pcs, ns, nm, nd, vp.wv.c, &head_bits(0, vp.wv.n_head_vars), &v_prod, transcript, &proof.wv_matmul,
    )?;

    // Shared tail.
    let n1_op_claim = verify_batch_n_ext(ns + nm, &[n1_op_q, n1_op_k, n1_op_v], transcript, &proof.n1_op_batch)?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, vp.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, vp.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    Some(x_claim)
}

// ===========================================================================
// FULL FAITHFUL ATTENTION BLOCK BACKWARD (single head/kv) — the #17 milestone.
//
// Composes every faithful piece into ONE commit-nothing reduction: a block
// input-gradient claim `grad_x` (S×dm) discharges to the block output-gradient
// `grad_out` (S×dm) + the `x` residual, opening ONLY Wq/Wk/Wv (twice: gradient
// side + forward closure) and Wo. Q/K/V/P are NOT committed — the gradient side
// leaves them as anchors, the forward closure discharges them to x + weights.
//   grad_x --[proj bwd + RoPE, fp8 weight scales]--> grad_Q/grad_K/grad_V + x_bwd
//          --[core: AV+softmax+QK, half scale]--> grad_av + Q/K/V/P
//          --[Wo bwd, ·2^s_wo]--> grad_out
//   Q/K/V/P --[activation forward-close]--> x_fwd
//   batch x_bwd + x_fwd --> x
// All the fixed-point scales are threaded exactly (half on the softmax input,
// 2^-s_w on each projection leg, 2^s_wo on the Wo leg; the operand rescale
// cancels). Single head/kv (n_head_vars=0 → the fused weight commitment is the
// plain single-matrix commitment, so the gradient-side backward_input_matmul and
// the forward-side fused matmul open the SAME commitment). GQA layers on next.
// ===========================================================================

/// The gradient-side witness of the faithful block backward, computed exactly in
/// the field from the forward witness + the upstream `grad_out`.
pub struct AttnBlockBwdFaithfulWitness {
    pub p: Vec<B>,          // S×S materialized softmax weights
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<B>,
    pub exp_int: Vec<i128>,
    grad_av: Matrix<B>,     // S×d (= grad_av_norm)
    grad_p: Vec<B>,         // S×S
    grad_scores: Matrix<B>, // S×S (raw-scores gradient)
    grad_scores_t: Matrix<B>,
    p_mat: Matrix<B>,
    p_t: Matrix<B>,
    v_t: Matrix<B>,
    grad_q_pre: Matrix<B>,
    grad_k_pre: Matrix<B>,
    grad_v: Matrix<B>,
    grad_q_roped: Matrix<B>,
    grad_k_roped: Matrix<B>,
    grad_normed: Vec<B>,
    grad_normed_q: Vec<B>,
    grad_normed_k: Vec<B>,
    pub grad_x: Vec<B>,
}

impl AttnBlockBwdFaithfulWitness {
    /// Compute the full backward pass (single head/kv) from the forward witness,
    /// the committed weights, and the upstream block output-gradient `grad_out`.
    pub fn new(wit: &AttnFaithfulWitness, w: &AttnWeights<'_>, grad_out: &[B]) -> Self {
        let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
        let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
        let hw = &wit.heads[0];
        let kvw = &wit.kv[0];
        let (wo_f, wq_f, wk_f, wv_f) =
            (&w.wo.heads[0].evals, &w.wq.heads[0].evals, &w.wk.heads[0].evals, &w.wv.heads[0].evals);
        let (s_wo, s_wq, s_wk, s_wv) = (w.wo.s, w.wq.s, w.wk.s, w.wv.s);
        let q_f = &hw.q.evals;
        let k_f = &kvw.k.evals;
        let v_f = &kvw.v.evals;

        // Materialized softmax weights P = round(exp·2^pf/Σexp)·2^-pf.
        let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &wit.tables);
        let inv_pf = pow2::<B>(-(ATTN_P_FRAC as i32));
        let mut p = vec![B::from(0u64); s * s];
        for i in 0..s {
            let dd = sum_exp_int[i] as i128;
            for j in 0..s {
                let qv = crate::stark::requant_ext::round_div_i128(exp_int[i * s + j] << ATTN_P_FRAC, dd);
                p[i * s + j] = if qv >= 0 { B::from(qv as u64) * inv_pf } else { -B::from((-qv) as u64) * inv_pf };
            }
        }

        // grad_av_norm = grad_out·Wo_trueᵀ = (grad_out·Wo_fieldᵀ)·2^-s_wo  (Wo: d×dm).
        let inv_wo = pow2::<B>(-s_wo);
        let mut grad_av = vec![B::from(0u64); s * d];
        for i in 0..s {
            for c in 0..d {
                grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wo_f[c * dm + j]).sum::<B>() * inv_wo;
            }
        }
        // grad_P = grad_av·Vᵀ  (V: S×d).
        let mut grad_p = vec![B::from(0u64); s * s];
        for i in 0..s {
            for kk in 0..s {
                grad_p[i * s + kk] = (0..d).map(|c| grad_av[i * d + c] * v_f[kk * d + c]).sum();
            }
        }
        // grad_V = Pᵀ·grad_av.
        let mut grad_v = vec![B::from(0u64); s * d];
        for kk in 0..s {
            for c in 0..d {
                grad_v[kk * d + c] = (0..s).map(|i| p[i * s + kk] * grad_av[i * d + c]).sum();
            }
        }
        // grad_scaled = softmax VJP; grad_scores_raw = grad_scaled·2^-half.
        let inv_half = pow2::<B>(-(wit.half as i32));
        let mut grad_scores = vec![B::from(0u64); s * s];
        for i in 0..s {
            let dot: B = (0..s).map(|m| p[i * s + m] * grad_p[i * s + m]).sum();
            for kk in 0..s {
                let grad_scaled = p[i * s + kk] * grad_p[i * s + kk] - p[i * s + kk] * dot;
                grad_scores[i * s + kk] = grad_scaled * inv_half;
            }
        }
        // grad_Q_roped = grad_scores·K; grad_K_roped = grad_scoresᵀ·Q.
        let mut grad_q_roped = vec![B::from(0u64); s * d];
        for i in 0..s {
            for c in 0..d {
                grad_q_roped[i * d + c] = (0..s).map(|kk| grad_scores[i * s + kk] * k_f[kk * d + c]).sum();
            }
        }
        let mut grad_k_roped = vec![B::from(0u64); s * d];
        for kk in 0..s {
            for c in 0..d {
                grad_k_roped[kk * d + c] = (0..s).map(|i| grad_scores[i * s + kk] * q_f[i * d + c]).sum();
            }
        }
        // grad_pre = Rᵀ·grad_roped  (rope backward: grad_pre[j] = c[j]g[j] + s[j^1]g[j^1]).
        let rope_bwd = |g: &[B]| -> Vec<B> {
            (0..s * d).map(|j| wit.rope_c[j] * g[j] + wit.rope_s[j ^ 1] * g[j ^ 1]).collect()
        };
        let grad_q_pre = rope_bwd(&grad_q_roped);
        let grad_k_pre = rope_bwd(&grad_k_roped);
        // grad_normed leg = grad_pre·W_fieldᵀ·2^-s_w  (W: dm×d).
        let leg = |grad: &[B], wf: &[B], s_w: i32| -> Vec<B> {
            let inv = pow2::<B>(-s_w);
            let mut out = vec![B::from(0u64); s * dm];
            for i in 0..s {
                for c in 0..dm {
                    out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * wf[c * d + j]).sum::<B>() * inv;
                }
            }
            out
        };
        let grad_normed_q = leg(&grad_q_pre, wq_f, s_wq);
        let grad_normed_k = leg(&grad_k_pre, wk_f, s_wk);
        let grad_normed_v = leg(&grad_v, wv_f, s_wv);
        let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();
        // grad_x = d-RMSNorm VJP(grad_normed, x).
        let ms_frac = 2 * wit.rms.in_frac + nm as u32;
        let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
        let inv_n = pow2::<B>(-(nm as i32));
        let mut grad_x = vec![B::from(0u64); s * dm];
        for r in 0..s {
            let row = &wit.x_evals[r * dm..(r + 1) * dm];
            let ss: B = row.iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps_field;
            let rr = &wit.x_real[r * dm..(r + 1) * dm];
            let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
            let rmv = wit.rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            let rf: B = crate::wide::fixed_point_to_field(false, rmv, wit.rms.r_frac);
            let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * wit.x_evals[r * dm + c]).sum();
            let cr = rf * rf * rf * inv_n * dot;
            for c in 0..dm {
                grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * wit.x_evals[r * dm + c];
            }
        }

        let tr = |v: &[B], nr: usize, nc: usize| Matrix::new(crate::transpose::transpose_evals(v, nr, nc), nc, nr);
        AttnBlockBwdFaithfulWitness {
            p_mat: Matrix::new(p.clone(), ns, ns),
            p_t: tr(&p, ns, ns),
            v_t: tr(v_f, ns, nd),
            grad_scores_t: tr(&grad_scores, ns, ns),
            grad_av: Matrix::new(grad_av, ns, nd),
            grad_scores: Matrix::new(grad_scores, ns, ns),
            grad_p,
            grad_q_pre: Matrix::new(grad_q_pre, ns, nd),
            grad_k_pre: Matrix::new(grad_k_pre, ns, nd),
            grad_v: Matrix::new(grad_v, ns, nd),
            grad_q_roped: Matrix::new(grad_q_roped, ns, nd),
            grad_k_roped: Matrix::new(grad_k_roped, ns, nd),
            grad_normed,
            grad_normed_q,
            grad_normed_k,
            grad_x,
            p,
            sum_exp_int,
            sum_exp_field,
            exp_int,
        }
    }
}

pub struct AttnBlockBwdFaithfulProofExt {
    pub proj: AttnProjBwdRopeProofExt,
    pub core: AttnCoreBwdProofExt,
    pub wo: AttnWoBwdProofExt,
    pub act: AttnActivationCloseProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// Prover: reduce a `grad_x` claim to `grad_out` + `x`, opening Wq/Wk/Wv/Wo, with
/// Q/K/V/P forward-closed (fully commit-nothing). Single head/kv.
pub fn prove_attn_block_backward_faithful_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    bw: &AttnBlockBwdFaithfulWitness,
    w: &AttnWeights<'_>,
    grad_out: &Matrix<B>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, AttnBlockBwdFaithfulProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);

    // 1. projections + RoPE: grad_x → grad_Q/grad_K/grad_V + x_bwd (opens Wq/Wk/Wv).
    let proj_wit = AttnProjBwdRopeWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms: wit.rms, x: &wit.x_evals, x_real: &wit.x_real,
        grad_normed: &bw.grad_normed, grad_normed_q: &bw.grad_normed_q, grad_normed_k: &bw.grad_normed_k,
        grad_q_pre: &bw.grad_q_pre, grad_k_pre: &bw.grad_k_pre, grad_v: &bw.grad_v, grad_q_roped: &bw.grad_q_roped,
        grad_k_roped: &bw.grad_k_roped, rope_c: &wit.rope_c, rope_s: &wit.rope_s,
    };
    let proj_w = AttnProjBwdWeights {
        wq: &w.wq.heads[0], wq_prover: w.wq.prover, wk: &w.wk.heads[0], wk_prover: w.wk.prover, wv: &w.wv.heads[0],
        wv_prover: w.wv.prover,
    };
    let scales = ProjWeightScales { s_wq: w.wq.s, s_wk: w.wk.s, s_wv: w.wv.s };
    let (proj_claims, proj) = prove_attn_proj_backward_rope_ext(pcs, &proj_wit, &proj_w, scales, grad_x_claim, transcript);

    // 2. core (half-scaled softmax input): grad_Q/K/V → grad_av + Q/K/V/P.
    let core_wit = AttnCoreBwdWitness {
        n_s_vars: ns, n_dim_vars: nd, q: &wit.heads[0].q, k: &wit.kv[0].k, v_t: &bw.v_t, p: &bw.p_mat, p_t: &bw.p_t,
        grad_p: &bw.grad_p, grad_scores: &bw.grad_scores, grad_scores_t: &bw.grad_scores_t, grad_av: &bw.grad_av,
    };
    let (core_claims, core) = prove_attn_core_backward_ext(
        &core_wit, wit.half, &proj_claims.grad_q, &proj_claims.grad_k, &proj_claims.grad_v, transcript,
    );

    // 3. Wo: grad_av·2^s_wo → grad_out (opens Wo).
    let grad_av_scaled = unscale(EvalClaim { point: core_claims.grad_av.point.clone(), value: core_claims.grad_av.value }, w.wo.s);
    let (grad_out_claim, wo) =
        prove_attn_wo_backward_ext(pcs, grad_out, &w.wo.heads[0], w.wo.prover, &grad_av_scaled, transcript);

    // 4. forward-close Q/K/V/P → x_fwd (opens Wq/Wk/Wv again).
    let (x_fwd, act) = prove_attn_activation_close_ext(
        pcs, wit, w, &core_claims.q, &core_claims.k, &core_claims.v, &core_claims.p, transcript,
    );

    // 5. batch x_bwd + x_fwd → x.
    let (x_claim, x_batch) = prove_batch_two_ext(
        &wit.x_evals, ns + nm, &proj_claims.x.point, proj_claims.x.value, &x_fwd.point, x_fwd.value, transcript,
    );

    (grad_out_claim, x_claim, AttnBlockBwdFaithfulProofExt { proj, core, wo, act, x_batch })
}

/// Verifier for `prove_attn_block_backward_faithful_ext`. Returns (grad_out, x).
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_block_backward_faithful_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnActivationCloseVerify<'_>,
    wo_c: &LigeroCommitment,
    s_wo: i32,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBlockBwdFaithfulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nd) = (p.n_s_vars, p.n_model_vars, p.n_dim_vars);
    let tables = wide_exp_tables_for(p.n_dim_vars);
    let rope = derive_rope(p.rope_cfg, p.n_s_vars, p.n_dim_vars)?;

    let proj_vw = AttnProjBwdVerifyWeights { wq_c: p.wq.c, wk_c: p.wk.c, wv_c: p.wv.c };
    let scales = ProjWeightScales { s_wq: p.wq.s, s_wk: p.wk.s, s_wv: p.wv.s };
    let proj_claims = verify_attn_proj_backward_rope_ext(
        pcs, ns, nm, nd, &p.rms, &proj_vw, scales, &rope.c, &rope.s, grad_x_claim, transcript, &proof.proj,
    )?;

    let core_claims = verify_attn_core_backward_ext(
        ns, nd, half_spec(nd), &proj_claims.grad_q, &proj_claims.grad_k, &proj_claims.grad_v, transcript, &proof.core,
    )?;

    let grad_av_scaled = unscale(EvalClaim { point: core_claims.grad_av.point.clone(), value: core_claims.grad_av.value }, s_wo);
    let grad_out_claim = verify_attn_wo_backward_ext(pcs, ns, nm, nd, wo_c, &grad_av_scaled, transcript, &proof.wo)?;

    let x_fwd = verify_attn_activation_close_ext(
        pcs, p, &core_claims.q, &core_claims.k, &core_claims.v, &core_claims.p, transcript, &proof.act,
    )?;

    let x_claim = verify_batch_two_ext(
        ns + nm, &proj_claims.x.point, proj_claims.x.value, &x_fwd.point, x_fwd.value, transcript, &proof.x_batch,
    )?;
    Some((grad_out_claim, x_claim))
}

// ===========================================================================
// GQA MULTI-HEAD PROJECTIONS BACKWARD (the faithful top half, all heads).
//
// The single-head proj backward has a fixed 3-way split (Q/K/V). GQA shares the
// input n1 across ALL heads (n1_op is the shared fp8 operand), so grad_normed is
// a sum over EVERY q-head's Q leg + every kv-group's K and V legs:
//   grad_normed = Σ_h grad_Qₕ_pre·Wq_hᵀ·2^-s_wq
//               + Σ_g (grad_Kg_pre·Wk_gᵀ·2^-s_wk + grad_Vg·Wv_gᵀ·2^-s_wv)
// A (n_q + 2·n_kv)-way residual split: reveal every leg's grad_normed(ρ) except
// the last (determined by grad_normed − Σ), then each leg's HEAD-SLICED matmul
// (prove_backward_input_matmul_fused_ext, opening the fused Wq/Wk/Wv slice) → RoPE
// bwd (Q/K legs). Yields grad_Qₕ (per q-head) + grad_Kg/grad_Vg (per kv-group),
// the drivers of the per-head cores.
// ===========================================================================

pub struct AttnProjBwdGqaWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub rms: RmsNormParams,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub grad_normed: &'a [B],
    pub grad_normed_q: &'a [Vec<B>], // n_q_heads, REAL scaled-down leg (·2^-s_wq)
    pub grad_normed_k: &'a [Vec<B>], // n_kv_heads
    pub grad_normed_v: &'a [Vec<B>], // n_kv_heads
    pub grad_q_pre: &'a [Matrix<B>],
    pub grad_k_pre: &'a [Matrix<B>],
    pub grad_v: &'a [Matrix<B>],
    pub grad_q_roped: &'a [Matrix<B>],
    pub grad_k_roped: &'a [Matrix<B>],
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
}

pub struct AttnProjBwdGqaProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gn_q_at: Vec<E>,
    pub gn_k_at: Vec<E>,
    pub gn_v_at: Vec<E>, // n_kv_heads − 1 (last determined by subtraction)
    pub mm_q: Vec<ChainedMatmulExtProof>,
    pub q_rope: Vec<GenRopeProofExt>,
    pub mm_k: Vec<ChainedMatmulExtProof>,
    pub k_rope: Vec<GenRopeProofExt>,
    pub mm_v: Vec<ChainedMatmulExtProof>,
}

pub struct AttnProjBwdGqaClaims {
    pub grad_q: Vec<EvalClaim<E>>, // per q-head (roped)
    pub grad_k: Vec<EvalClaim<E>>, // per kv-group (roped)
    pub grad_v: Vec<EvalClaim<E>>, // per kv-group
    pub x: EvalClaim<E>,
}

/// Prover: reduce a `grad_x` claim to per-q-head grad_Q + per-kv-group grad_K/grad_V
/// + x, opening the fused Wq/Wk/Wv (head-sliced), inserting RoPE on Q/K legs.
pub fn prove_attn_proj_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnProjBwdGqaWitness<'_>,
    w: &AttnWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnProjBwdGqaClaims, AttnProjBwdGqaProofExt) {
    let (ns, nq, nkv) = (wit.n_s_vars, wit.n_q_heads, wit.n_kv_heads);
    let (grad_normed_claim, x_claim, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, ns, grad_x_claim, transcript);
    let rho = grad_normed_claim.point.clone();
    let up = |at: E, s: i32| EvalClaim { point: rho.clone(), value: at * lift(pow2::<B>(s)) };

    // Reveal every leg's grad_normed(ρ) except the LAST V group (grad_normed − Σ).
    let mut sum = crate::goldilocks::lift(B::from(0u64));
    let mut reveal = |v: &[B], t: &mut Transcript| -> E {
        let at = eval_base_at_ext(v, &rho);
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&at));
        at
    };
    let gn_q_at: Vec<E> = (0..nq).map(|h| { let a = reveal(&wit.grad_normed_q[h], transcript); sum += a; a }).collect();
    let gn_k_at: Vec<E> = (0..nkv).map(|g| { let a = reveal(&wit.grad_normed_k[g], transcript); sum += a; a }).collect();
    let gn_v_at: Vec<E> = (0..nkv - 1).map(|g| { let a = reveal(&wit.grad_normed_v[g], transcript); sum += a; a }).collect();
    let last_v_at = grad_normed_claim.value - sum;

    // Q legs: head-sliced Wq matmul → RoPE bwd → grad_Q_h.
    let mut grad_q = Vec::with_capacity(nq);
    let (mut mm_q, mut q_rope) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (gqp, mm) = prove_backward_input_matmul_fused_ext(
            pcs, &wit.grad_q_pre[h], &w.wq.heads[h], w.wq.prover, &head_bits(h, w.wq.n_head_vars), &up(gn_q_at[h], w.wq.s),
            transcript,
        );
        let (gq, rope) = prove_attn_rope_backward_ext(&wit.grad_q_roped[h], wit.rope_c, wit.rope_s, &gqp, transcript);
        grad_q.push(gq); mm_q.push(mm); q_rope.push(rope);
    }
    // K legs: head-sliced Wk matmul → RoPE bwd → grad_K_g.
    let mut grad_k = Vec::with_capacity(nkv);
    let (mut mm_k, mut k_rope) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (gkp, mm) = prove_backward_input_matmul_fused_ext(
            pcs, &wit.grad_k_pre[g], &w.wk.heads[g], w.wk.prover, &head_bits(g, w.wk.n_head_vars), &up(gn_k_at[g], w.wk.s),
            transcript,
        );
        let (gk, rope) = prove_attn_rope_backward_ext(&wit.grad_k_roped[g], wit.rope_c, wit.rope_s, &gkp, transcript);
        grad_k.push(gk); mm_k.push(mm); k_rope.push(rope);
    }
    // V legs (no RoPE): head-sliced Wv matmul → grad_V_g.
    let mut grad_v = Vec::with_capacity(nkv);
    let mut mm_v = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let leg_at = if g < nkv - 1 { gn_v_at[g] } else { last_v_at };
        let (gv, mm) = prove_backward_input_matmul_fused_ext(
            pcs, &wit.grad_v[g], &w.wv.heads[g], w.wv.prover, &head_bits(g, w.wv.n_head_vars), &up(leg_at, w.wv.s),
            transcript,
        );
        grad_v.push(gv); mm_v.push(mm);
    }

    (
        AttnProjBwdGqaClaims { grad_q, grad_k, grad_v, x: x_claim },
        AttnProjBwdGqaProofExt { drms, gn_q_at, gn_k_at, gn_v_at, mm_q, q_rope, mm_k, k_rope, mm_v },
    )
}

/// Verifier for `prove_attn_proj_backward_gqa_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_proj_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnActivationCloseVerify<'_>,
    n_q_heads: usize,
    n_kv_heads: usize,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnProjBwdGqaProofExt,
) -> Option<AttnProjBwdGqaClaims> {
    let (ns, nm, nd) = (p.n_s_vars, p.n_model_vars, p.n_dim_vars);
    let tables = wide_exp_tables_for(p.n_dim_vars);
    let rope = derive_rope(p.rope_cfg, p.n_s_vars, p.n_dim_vars)?;
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    // RT8: the three `gn_*_at` vectors were arity checked here and the FIVE
    // per-head/per-group vectors indexed below were not, so a proof with an
    // empty `mm_q` index-PANICKED the verifier instead of being refused
    // (`index out of bounds: the len is 0 but the index is 0`, measured). Every
    // vector this function indexes is now checked against its public count.
    if proof.gn_q_at.len() != nq || proof.gn_k_at.len() != nkv || proof.gn_v_at.len() != nkv - 1 {
        return None;
    }
    if proof.mm_q.len() != nq || proof.q_rope.len() != nq {
        return None;
    }
    if proof.mm_k.len() != nkv || proof.k_rope.len() != nkv || proof.mm_v.len() != nkv {
        return None;
    }
    let (grad_normed_claim, x_claim) =
        verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_claim, transcript, &proof.drms)?;
    let rho = grad_normed_claim.point.clone();
    let up = |at: E, s: i32| EvalClaim { point: rho.clone(), value: at * lift(pow2::<B>(s)) };

    let mut sum = crate::goldilocks::lift(B::from(0u64));
    for &a in &proof.gn_q_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    for &a in &proof.gn_k_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    for &a in &proof.gn_v_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    let last_v_at = grad_normed_claim.value - sum;

    let mut grad_q = Vec::with_capacity(nq);
    for h in 0..nq {
        let gqp = verify_backward_input_matmul_fused_ext(
            pcs, ns, nd, nm, p.wq.c, &head_bits(h, p.wq.n_head_vars), &up(proof.gn_q_at[h], p.wq.s), transcript, &proof.mm_q[h],
        )?;
        grad_q.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &gqp, transcript, &proof.q_rope[h])?);
    }
    let mut grad_k = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let gkp = verify_backward_input_matmul_fused_ext(
            pcs, ns, nd, nm, p.wk.c, &head_bits(g, p.wk.n_head_vars), &up(proof.gn_k_at[g], p.wk.s), transcript, &proof.mm_k[g],
        )?;
        grad_k.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &gkp, transcript, &proof.k_rope[g])?);
    }
    let mut grad_v = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let leg_at = if g < nkv - 1 { proof.gn_v_at[g] } else { last_v_at };
        grad_v.push(verify_backward_input_matmul_fused_ext(
            pcs, ns, nd, nm, p.wv.c, &head_bits(g, p.wv.n_head_vars), &up(leg_at, p.wv.s), transcript, &proof.mm_v[g],
        )?);
    }

    Some(AttnProjBwdGqaClaims { grad_q, grad_k, grad_v, x: x_claim })
}

// ===========================================================================
// GQA ATTENTION CORE BACKWARD (the entangled AV+softmax+QK diamond, all heads).
//
// GQA shares K_g/V_g across the q-heads of a kv-group, so the K/V gradients are
// SUMMED over the group: grad_K_g = Σ_{h∈g} grad_scores_hᵀ·Q_h and grad_V_g =
// Σ_{h∈g} P_hᵀ·grad_av_h. A single-head core loop can't produce these — the
// shared gradient couples the group's heads. We break the coupling with
// DECOMPOSITION REVEALS (the residual-split pattern): reveal each head's
// contribution to grad_K_g / grad_V_g at the driver claim's point, the verifier
// checks Σ = grad_K_g / grad_V_g, then each contribution reduces through its own
// virtual matmul. grad_out (= grad at the summed attn) is SHARED across heads —
// every head's Wo_h backward produces a grad_out claim, all batched into one.
//   per q-head h (group g):
//     grad_Q_h = grad_scores_h·K_g            → grad_scores_h#1 + K_g[collect]
//     [grad_K_g decomp] grad_K_contrib_h = grad_scores_hᵀ·Q_h → grad_scores_h#2 + Q_h
//     batch grad_scores_h; ·2^half; d-softmax → grad_P_h + P_h#1
//     grad_P_h = grad_av_h·V_gᵀ               → grad_av_h#1 + V_g[collect]
//     [grad_V_g decomp] grad_V_contrib_h = P_hᵀ·grad_av_h → P_h#2 + grad_av_h#2
//     batch grad_av_h; batch P_h; Wo_h bwd (·2^s_wo, head-sliced) → grad_out_h
//   per kv-group: batch K_g / V_g claims (one per head in group)
//   batch every grad_out_h → grad_out
// ===========================================================================

pub struct AttnCoreBwdGqaWitness<'a> {
    pub n_s_vars: usize,
    pub n_dim_vars: usize,
    pub n_model_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub half: u32,
    // per q-head
    pub q: &'a [Matrix<B>],             // n_q, S×d
    pub p: &'a [Matrix<B>],             // n_q, S×S (softmax weights, materialized)
    pub p_t: &'a [Matrix<B>],           // n_q, S×S
    pub grad_p: &'a [Vec<B>],           // n_q, S×S
    pub grad_scores: &'a [Matrix<B>],   // n_q, S×S (raw-scores gradient)
    pub grad_scores_t: &'a [Matrix<B>], // n_q, S×S
    pub grad_av: &'a [Matrix<B>],       // n_q, S×d
    pub grad_k_contribution: &'a [Vec<B>], // n_q, S×d (= grad_scores_hᵀ·Q_h)
    pub grad_v_contribution: &'a [Vec<B>], // n_q, S×d (= P_hᵀ·grad_av_h)
    // per kv-group
    pub k: &'a [Matrix<B>],   // n_kv, S×d
    pub v_t: &'a [Matrix<B>], // n_kv, d×S
    // shared block output gradient (S×dm)
    pub grad_out: &'a Matrix<B>,
}

/// Per-q-head core proof.
pub struct HeadCoreBwdProofExt {
    pub qk_q: MatmulVirtualProofExt,   // grad_Q_h = grad_scores_h·K_g
    pub kdecomp_at: Option<E>,         // grad_K_contrib_h(ρ_kg) (None ⇒ last-in-group by subtraction)
    pub kdecomp_mm: MatmulVirtualProofExt, // grad_K_contrib_h = grad_scores_hᵀ·Q_h
    pub gs_batch: BatchTwoProofExt,
    pub dsoftmax: DsoftmaxProofExt,
    pub av_p: MatmulVirtualProofExt,   // grad_P_h = grad_av_h·V_gᵀ
    pub vdecomp_at: Option<E>,         // grad_V_contrib_h(ρ_vg)
    pub vdecomp_mm: MatmulVirtualProofExt, // grad_V_contrib_h = P_hᵀ·grad_av_h
    pub gav_batch: BatchTwoProofExt,
    pub p_batch: BatchTwoProofExt,
    pub wo_mm: ChainedMatmulExtProof,  // Wo_h backward → grad_out_h
}

pub struct AttnCoreBwdGqaProofExt {
    pub heads: Vec<HeadCoreBwdProofExt>,
    pub k_batch: Vec<BatchTwoProofExt>, // per kv-group
    pub v_batch: Vec<BatchTwoProofExt>, // per kv-group
    pub grad_out_batch: BatchTwoProofExt,
}

pub struct AttnCoreBwdGqaClaims {
    pub grad_out: EvalClaim<E>,
    pub q: Vec<EvalClaim<E>>, // per q-head
    pub k: Vec<EvalClaim<E>>, // per kv-group
    pub v: Vec<EvalClaim<E>>, // per kv-group
    pub p: Vec<EvalClaim<E>>, // per q-head
}

/// Prover for the GQA attention core backward. Driven by per-q-head grad_Q +
/// per-kv-group grad_K/grad_V, produces grad_out + Q_h/K_g/V_g/P_h. `wo` is the
/// fused Wo (per q-head slice), `s_wo` its scale.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_core_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnCoreBwdGqaWitness<'_>,
    wo: &FusedW<'_>,
    s_wo: i32,
    grad_q_claims: &[EvalClaim<E>],
    grad_k_claims: &[EvalClaim<E>],
    grad_v_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (AttnCoreBwdGqaClaims, AttnCoreBwdGqaProofExt) {
    let (ns, nd) = (wit.n_s_vars, wit.n_dim_vars);
    let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);
    let group = nq / nkv;
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // Phase 1: grad_Q_h = grad_scores_h·K_g → grad_scores_h#1 + K_g[collect].
    let mut gs1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut qk_q: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let (gs1_h, kg_h, mm) = prove_matmul_virtual_ext(&wit.grad_scores[h], &wit.k[g], &grad_q_claims[h], transcript);
        gs1.push(gs1_h);
        kg_from_h[g].push(kg_h);
        qk_q.push(mm);
    }

    // Phase 2: decompose grad_K_g = Σ_{h∈g} grad_scores_hᵀ·Q_h.
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut kdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut kdecomp_mm: Vec<Option<MatmulVirtualProofExt>> = (0..nq).map(|_| None).collect();
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_claims[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&wit.grad_k_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                kdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_k_claims[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (gst_h, q_h, mm) = prove_matmul_virtual_ext(&wit.grad_scores_t[h], &wit.q[h], &contrib, transcript);
            gs2[h] = Some(transpose_claim(&gst_h, ns));
            q_anchor[h] = Some(q_h);
            kdecomp_mm[h] = Some(mm);
        }
    }

    // Phase 3: batch grad_scores_h; ·2^half; d-softmax; grad_P_h = grad_av_h·V_gᵀ.
    let mut gs_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut dsoftmax: Vec<DsoftmaxProofExt> = Vec::with_capacity(nq);
    let mut av_p: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut gav1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let (gs_h, batch) = prove_batch_two_ext(
            &wit.grad_scores[h].evals, 2 * ns, &gs1[h].point, gs1[h].value, &gs2[h].as_ref().unwrap().point,
            gs2[h].as_ref().unwrap().value, transcript,
        );
        let gs_scaled = EvalClaim { point: gs_h.point.clone(), value: gs_h.value * lift(pow2::<B>(wit.half as i32)) };
        let (grad_p_h, p1_h, dsoft) =
            prove_dsoftmax_matrix_ext(&wit.p[h].evals, &wit.grad_p[h], ns, ns, &gs_scaled, transcript);
        let (gav1_h, vgt_h, mm) = prove_matmul_virtual_ext(&wit.grad_av[h], &wit.v_t[g], &grad_p_h, transcript);
        vg_from_h[g].push(transpose_claim(&vgt_h, ns));
        gs_batch.push(batch);
        dsoftmax.push(dsoft);
        av_p.push(mm);
        gav1.push(gav1_h);
        p1.push(p1_h);
    }

    // Phase 4: decompose grad_V_g = Σ_{h∈g} P_hᵀ·grad_av_h.
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut vdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut vdecomp_mm: Vec<Option<MatmulVirtualProofExt>> = (0..nq).map(|_| None).collect();
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claims[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&wit.grad_v_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                vdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_v_claims[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (pt_h, gav2_h, mm) = prove_matmul_virtual_ext(&wit.p_t[h], &wit.grad_av[h], &contrib, transcript);
            p2[h] = Some(transpose_claim(&pt_h, ns));
            gav2[h] = Some(gav2_h);
            vdecomp_mm[h] = Some(mm);
        }
    }

    // Phase 5: batch grad_av_h; batch P_h; Wo_h backward → grad_out_h.
    let mut gav_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut p_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut wo_mm: Vec<ChainedMatmulExtProof> = Vec::with_capacity(nq);
    let mut p_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut go_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let (gav_h, gbatch) = prove_batch_two_ext(
            &wit.grad_av[h].evals, ns + nd, &gav1[h].point, gav1[h].value, &gav2[h].as_ref().unwrap().point,
            gav2[h].as_ref().unwrap().value, transcript,
        );
        let (p_h, pbatch) = prove_batch_two_ext(
            &wit.p[h].evals, 2 * ns, &p1[h].point, p1[h].value, &p2[h].as_ref().unwrap().point,
            p2[h].as_ref().unwrap().value, transcript,
        );
        let gav_scaled = EvalClaim { point: gav_h.point.clone(), value: gav_h.value * lift(pow2::<B>(s_wo)) };
        let (go_h, mm) = prove_backward_input_matmul_fused_ext(
            pcs, wit.grad_out, &wo.heads[h], wo.prover, &head_bits(h, wo.n_head_vars), &gav_scaled, transcript,
        );
        gav_batch.push(gbatch);
        p_batch.push(pbatch);
        wo_mm.push(mm);
        p_anchor.push(p_h);
        go_claims.push(go_h);
    }

    // Phase 6: per kv-group, batch K_g / V_g claims.
    let mut k_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut v_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut k_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nkv);
    let mut v_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (kc, kb) = prove_batch_n_ext(&wit.k[g].evals, ns + nd, &kg_from_h[g], transcript);
        let vt_evals = &wit.v_t[g].evals;
        // v anchor: batch on the (non-transposed) V; the vg_from_h claims are on V (S×d).
        let v_evals: Vec<B> = crate::transpose::transpose_evals(vt_evals, nd, ns);
        let (vc, vb) = prove_batch_n_ext(&v_evals, ns + nd, &vg_from_h[g], transcript);
        k_anchor.push(kc);
        v_anchor.push(vc);
        k_batch.push(kb);
        v_batch.push(vb);
    }

    // Phase 7: batch every grad_out_h → grad_out.
    let (grad_out_claim, grad_out_batch) = prove_batch_n_ext(&wit.grad_out.evals, ns + wit.n_model_vars, &go_claims, transcript);

    // Assemble per-head proofs (wo_mm is not Clone → drain it in h-order).
    let mut wo_it = wo_mm.into_iter();
    let heads: Vec<HeadCoreBwdProofExt> = (0..nq)
        .map(|h| HeadCoreBwdProofExt {
            qk_q: qk_q[h].clone(), kdecomp_at: kdecomp_at[h], kdecomp_mm: kdecomp_mm[h].clone().unwrap(),
            gs_batch: gs_batch[h].clone(), dsoftmax: dsoftmax[h].clone(), av_p: av_p[h].clone(), vdecomp_at: vdecomp_at[h],
            vdecomp_mm: vdecomp_mm[h].clone().unwrap(), gav_batch: gav_batch[h].clone(), p_batch: p_batch[h].clone(),
            wo_mm: wo_it.next().unwrap(),
        })
        .collect();

    (
        AttnCoreBwdGqaClaims {
            grad_out: grad_out_claim,
            q: q_anchor.into_iter().map(|c| c.unwrap()).collect(),
            k: k_anchor,
            v: v_anchor,
            p: p_anchor,
        },
        AttnCoreBwdGqaProofExt { heads, k_batch, v_batch, grad_out_batch },
    )
}

// ===========================================================================
// GQA ACTIVATION FORWARD-CLOSURE — forward-close the core's Q_h/K_g/V_g/P_h
// anchors (all heads/groups) to the shared `x` residual, opening the fused
// Wq/Wk/Wv (head-sliced). The GQA generalization of prove_attn_activation_close
// _ext, mirroring prove_attn_faithful_ext's head/group loops but driven by the
// backward anchors instead of attn_h. Per q-head: P_h closure → Q_h_p + Kᵀ_g_p;
// batch core-Q_h + Q_h_p → Q_h → Q path → n1_op. Per kv-group: batch the core K_g
// anchor with every head-in-group's Kᵀ_g_p contribution → K_g → K path; core V_g
// → V path. Fuse all n1_op → rescale·bf16·rmsnorm → x.
// ===========================================================================

pub struct HeadActCloseProofExt {
    pub sm_close: AttnSoftmaxFwdCloseProofExt,
    pub q_batch: BatchTwoProofExt,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: ChainedMatmulExtProof,
}

pub struct GroupActCloseProofExt {
    pub k_batch: BatchTwoProofExt,
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: ChainedMatmulExtProof,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: ChainedMatmulExtProof,
}

pub struct AttnActivationCloseGqaProofExt {
    pub heads: Vec<HeadActCloseProofExt>,
    pub groups: Vec<GroupActCloseProofExt>,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
}

/// Prover: reduce the GQA core's Q_h/K_g/V_g/P_h anchors to the `x` residual.
pub fn prove_attn_activation_close_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    w: &AttnWeights<'_>,
    q_claims: &[EvalClaim<E>],
    k_claims: &[EvalClaim<E>],
    v_claims: &[EvalClaim<E>],
    p_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (EvalClaim<E>, AttnActivationCloseGqaProofExt) {
    let (nm, ns, nd) = (wit.n_model_vars, wit.n_s_vars, wit.n_dim_vars);
    let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);
    let group = nq / nkv;
    // Each fused weight below is opened ONCE PER HEAD (`nq` for Wq, `nkv` for
    // Wk/Wv) — `stark::train::ext::EXEMPT_FROM_K_RULE`, row 2. This is the parked
    // backward composition; the inference path batches the same per-head claims
    // in `resident::attn::sound::fused_head_open` and stays at k = 1 per proof.
    for pr in [w.wq.prover, w.wk.prover, w.wv.prover, w.wo.prover] {
        crate::stark::train::ext::exempt_the_parked_training_family(pr);
    }
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // Seed each group's K_g contributions with the core K_g anchor.
    let mut kg_contribs: Vec<Vec<EvalClaim<E>>> = (0..nkv).map(|g| vec![k_claims[g].clone()]).collect();
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut head_proofs: Vec<HeadActCloseProofExt> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hw = &wit.heads[h];
        let kvw = &wit.kv[g];
        let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &wit.tables);
        let sm_wit = AttnSoftmaxFwdCloseWitness {
            n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
            p_frac: ATTN_P_FRAC, scaled: &hw.scaled, q: &hw.q, kt: &kvw.kt,
        };
        let (q_p, kt_p, sm_close) =
            prove_attn_softmax_forward_close_ext(&sm_wit, &wit.tables, &wit.mask, wit.half, &p_claims[h], transcript);
        let (q_all, q_batch) =
            prove_batch_two_ext(&hw.q.evals, ns + nd, &q_claims[h].point, q_claims[h].value, &q_p.point, q_p.value, transcript);
        let (q_roped_claim, q_cast) =
            prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, wit.rope_out_frac, &q_all, transcript);
        let (q_pre_claim, q_rope) =
            prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
        let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(
            &hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript,
        );
        let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + w.wq.s);
        let (n1_op_q, wq_matmul) = prove_chained_matmul_fused_ext(
            pcs, &n1_op_mat, &w.wq.heads[h], w.wq.prover, &head_bits(h, w.wq.n_head_vars), &q_prod, transcript,
        );
        n1_op_q_claims.push(n1_op_q);
        kg_contribs[g].push(transpose_claim(&kt_p, ns));
        head_proofs.push(HeadActCloseProofExt { sm_close, q_batch, q_cast, q_rope, q_pre_cast, wq_matmul });
    }

    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nkv);
    let mut group_proofs: Vec<GroupActCloseProofExt> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let kvw = &wit.kv[g];
        let (k_all, k_batch) = prove_batch_n_ext(&kvw.k.evals, ns + nd, &kg_contribs[g], transcript);
        let (k_roped_claim, k_cast) =
            prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, wit.rope_out_frac, &k_all, transcript);
        let (k_pre_claim, k_rope) =
            prove_gen_rope_chained_ext(&kvw.k_pre, &wit.rope_c, &wit.rope_s, &k_roped_claim, transcript);
        let (k_pre_wide_claim, k_pre_cast) = prove_chained_ext::<Fp8>(
            &kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript,
        );
        let k_prod = unscale(k_pre_wide_claim, wit.s_a_n1 + w.wk.s);
        let (n1_op_k, wk_matmul) = prove_chained_matmul_fused_ext(
            pcs, &n1_op_mat, &w.wk.heads[g], w.wk.prover, &head_bits(g, w.wk.n_head_vars), &k_prod, transcript,
        );
        let (v_wide_claim, v_cast) =
            prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, &v_claims[g], transcript);
        let v_prod = unscale(v_wide_claim, wit.s_a_n1 + w.wv.s);
        let (n1_op_v, wv_matmul) = prove_chained_matmul_fused_ext(
            pcs, &n1_op_mat, &w.wv.heads[g], w.wv.prover, &head_bits(g, w.wv.n_head_vars), &v_prod, transcript,
        );
        n1_op_kv_claims.push(n1_op_k);
        n1_op_kv_claims.push(n1_op_v);
        group_proofs.push(GroupActCloseProofExt { k_batch, k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul });
    }

    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &all_n1_op, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(
        &wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, ns + nm, &n1_op_claim, transcript,
    );
    let (wide_claim, n1_cast) =
        prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, ns + nm, wit.frac_wide, &n1_claim, transcript);
    let (x_claim, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, ns, &wide_claim, transcript);

    (x_claim, AttnActivationCloseGqaProofExt { heads: head_proofs, groups: group_proofs, n1_op_batch, rescale, n1_cast, rmsnorm })
}

/// Public verifier inputs for the GQA activation closure.
pub struct AttnActivationCloseGqaVerify<'a> {
    pub wq: CwV<'a>,
    pub wk: CwV<'a>,
    pub wv: CwV<'a>,
    pub s_a_n1: i32,
    pub rms: RmsNormParams,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub frac_wide: u32,
    pub qk_proj_frac_q: &'a [u32],
    pub qk_proj_frac_k: &'a [u32],
    pub v_proj_frac: &'a [u32],
    /// **The rotation, DECLARED not SUPPLIED.** The verifier derives `(C, S)`
    /// and `rope_out_frac` from this config; it used to be handed the tables
    /// themselves, out of the prover's own witness. See [`derive_rope`].
    pub rope_cfg: &'a RopeConfig,
    pub p_frac: u32,
    pub sum_exp_int: &'a [Vec<u128>],
    pub sum_exp_field: &'a [Vec<B>],
}

/// Verifier for `prove_attn_activation_close_gqa_ext`.
pub fn verify_attn_activation_close_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    p: &AttnActivationCloseGqaVerify<'_>,
    q_claims: &[EvalClaim<E>],
    k_claims: &[EvalClaim<E>],
    v_claims: &[EvalClaim<E>],
    p_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnActivationCloseGqaProofExt,
) -> Option<EvalClaim<E>> {
    let (nm, ns, nd) = (p.n_model_vars, p.n_s_vars, p.n_dim_vars);
    let (nq, nkv) = (p.n_q_heads, p.n_kv_heads);
    // THE PREAMBLE (see `stark::layer_ext`). GQA twin of the rows
    // `attn_faithful_rows_ok` pays, minus the residual grid this struct does not
    // carry.
    {
        use crate::stark::layer_ext::{norm_rows_ok, projection_fracs_ok};
        if nkv == 0
            || nq % nkv != 0
            || p.qk_proj_frac_q.len() != nq
            || p.sum_exp_int.len() != nq
            || p.sum_exp_field.len() != nq
            || p.qk_proj_frac_k.len() != nkv
            || p.v_proj_frac.len() != nkv
            || !norm_rows_ok(&p.rms, p.frac_wide, p.n_model_vars, None)
            || !projection_fracs_ok(p.qk_proj_frac_q, p.s_a_n1, |_| p.wq.s)
            || !projection_fracs_ok(p.qk_proj_frac_k, p.s_a_n1, |_| p.wk.s)
            || !projection_fracs_ok(p.v_proj_frac, p.s_a_n1, |_| p.wv.s)
        {
            return None;
        }
    }
    let tables = wide_exp_tables_for(p.n_dim_vars);
    let rope = derive_rope(p.rope_cfg, p.n_s_vars, p.n_dim_vars)?;
    if proof.heads.len() != nq || proof.groups.len() != nkv {
        return None;
    }
    let group = nq / nkv;

    let mut kg_contribs: Vec<Vec<EvalClaim<E>>> = (0..nkv).map(|g| vec![k_claims[g].clone()]).collect();
    let mut n1_op_q_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hp = &proof.heads[h];
        let (q_p, kt_p) = verify_attn_softmax_forward_close_ext(
            ns, nd, &tables, half_spec(nd), p.p_frac, &p_claims[h], transcript,
            &hp.sm_close,
        )?;
        let q_all = verify_batch_two_ext(
            ns + nd, &q_claims[h].point, q_claims[h].value, &q_p.point, q_p.value, transcript, &hp.q_batch,
        )?;
        let q_roped_claim = verify_chained_ext::<Fp8>(&q_all, ns + nd, rope.out_frac, transcript, &hp.q_cast).ok()?;
        let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &hp.q_rope)?;
        let q_pre_wide_claim =
            verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, p.qk_proj_frac_q[h], transcript, &hp.q_pre_cast).ok()?;
        let q_prod = unscale(q_pre_wide_claim, p.s_a_n1 + p.wq.s);
        let n1_op_q = verify_chained_matmul_fused_ext(
            pcs, ns, nm, nd, p.wq.c, &head_bits(h, p.wq.n_head_vars), &q_prod, transcript, &hp.wq_matmul,
        )?;
        n1_op_q_claims.push(n1_op_q);
        kg_contribs[g].push(transpose_claim(&kt_p, ns));
    }

    let mut n1_op_kv_claims: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nkv);
    for g in 0..nkv {
        let gp = &proof.groups[g];
        let k_all = verify_batch_n_ext(ns + nd, &kg_contribs[g], transcript, &gp.k_batch)?;
        let k_roped_claim = verify_chained_ext::<Fp8>(&k_all, ns + nd, rope.out_frac, transcript, &gp.k_cast).ok()?;
        let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &gp.k_rope)?;
        let k_pre_wide_claim =
            verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, p.qk_proj_frac_k[g], transcript, &gp.k_pre_cast).ok()?;
        let k_prod = unscale(k_pre_wide_claim, p.s_a_n1 + p.wk.s);
        let n1_op_k = verify_chained_matmul_fused_ext(
            pcs, ns, nm, nd, p.wk.c, &head_bits(g, p.wk.n_head_vars), &k_prod, transcript, &gp.wk_matmul,
        )?;
        let v_wide_claim = verify_chained_ext::<Fp8>(&v_claims[g], ns + nd, p.v_proj_frac[g], transcript, &gp.v_cast).ok()?;
        let v_prod = unscale(v_wide_claim, p.s_a_n1 + p.wv.s);
        let n1_op_v = verify_chained_matmul_fused_ext(
            pcs, ns, nm, nd, p.wv.c, &head_bits(g, p.wv.n_head_vars), &v_prod, transcript, &gp.wv_matmul,
        )?;
        n1_op_kv_claims.push(n1_op_k);
        n1_op_kv_claims.push(n1_op_v);
    }

    let all_n1_op: Vec<EvalClaim<E>> = n1_op_q_claims.into_iter().chain(n1_op_kv_claims).collect();
    let n1_op_claim = verify_batch_n_ext(ns + nm, &all_n1_op, transcript, &proof.n1_op_batch)?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, p.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, p.frac_wide, transcript, &proof.n1_cast).ok()?;
    verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &wide_claim, transcript, &proof.rmsnorm)
}

/// Verifier for `prove_attn_core_backward_gqa_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_core_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    n_s_vars: usize,
    n_dim_vars: usize,
    n_model_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    half: u32,
    wo_c: &LigeroCommitment,
    wo_n_head_vars: usize,
    s_wo: i32,
    grad_q_claims: &[EvalClaim<E>],
    grad_k_claims: &[EvalClaim<E>],
    grad_v_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnCoreBwdGqaProofExt,
) -> Option<AttnCoreBwdGqaClaims> {
    let (ns, nd, nm) = (n_s_vars, n_dim_vars, n_model_vars);
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    if proof.heads.len() != nq || proof.k_batch.len() != nkv || proof.v_batch.len() != nkv {
        return None;
    }
    let group = nq / nkv;
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // Phase 1.
    let mut gs1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let (gs1_h, kg_h) = verify_matmul_virtual_ext(ns, ns, nd, &grad_q_claims[h], transcript, &proof.heads[h].qk_q)?;
        gs1.push(gs1_h);
        kg_from_h[h / group].push(kg_h);
    }

    // Phase 2: grad_K_g decomposition.
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_claims[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].kdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                if proof.heads[h].kdecomp_at.is_some() {
                    return None; // last-in-group must be determined by subtraction
                }
                grad_k_claims[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (gst_h, q_h) = verify_matmul_virtual_ext(ns, ns, nd, &contrib, transcript, &proof.heads[h].kdecomp_mm)?;
            gs2[h] = Some(transpose_claim(&gst_h, ns));
            q_anchor[h] = Some(q_h);
        }
    }

    // Phase 3.
    let mut gav1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let hp = &proof.heads[h];
        let gs_h = verify_batch_two_ext(
            2 * ns, &gs1[h].point, gs1[h].value, &gs2[h].as_ref().unwrap().point, gs2[h].as_ref().unwrap().value,
            transcript, &hp.gs_batch,
        )?;
        let gs_scaled = EvalClaim { point: gs_h.point.clone(), value: gs_h.value * lift(pow2::<B>(half as i32)) };
        let (grad_p_h, p1_h) = verify_dsoftmax_matrix_ext(ns, ns, &gs_scaled, transcript, &hp.dsoftmax)?;
        let (gav1_h, vgt_h) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_h, transcript, &hp.av_p)?;
        vg_from_h[h / group].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h);
        p1.push(p1_h);
    }

    // Phase 4: grad_V_g decomposition.
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claims[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].vdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                if proof.heads[h].vdecomp_at.is_some() {
                    return None;
                }
                grad_v_claims[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (pt_h, gav2_h) = verify_matmul_virtual_ext(ns, ns, nd, &contrib, transcript, &proof.heads[h].vdecomp_mm)?;
            p2[h] = Some(transpose_claim(&pt_h, ns));
            gav2[h] = Some(gav2_h);
        }
    }

    // Phase 5.
    let mut p_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut go_claims: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let hp = &proof.heads[h];
        let gav_h = verify_batch_two_ext(
            ns + nd, &gav1[h].point, gav1[h].value, &gav2[h].as_ref().unwrap().point, gav2[h].as_ref().unwrap().value,
            transcript, &hp.gav_batch,
        )?;
        let p_h = verify_batch_two_ext(
            2 * ns, &p1[h].point, p1[h].value, &p2[h].as_ref().unwrap().point, p2[h].as_ref().unwrap().value, transcript,
            &hp.p_batch,
        )?;
        let gav_scaled = EvalClaim { point: gav_h.point.clone(), value: gav_h.value * lift(pow2::<B>(s_wo)) };
        let go_h = verify_backward_input_matmul_fused_ext(
            pcs, ns, nm, nd, wo_c, &head_bits(h, wo_n_head_vars), &gav_scaled, transcript, &hp.wo_mm,
        )?;
        p_anchor.push(p_h);
        go_claims.push(go_h);
    }

    // Phase 6.
    let mut k_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut v_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        k_anchor.push(verify_batch_n_ext(ns + nd, &kg_from_h[g], transcript, &proof.k_batch[g])?);
        v_anchor.push(verify_batch_n_ext(ns + nd, &vg_from_h[g], transcript, &proof.v_batch[g])?);
    }

    // Phase 7.
    let grad_out = verify_batch_n_ext(ns + nm, &go_claims, transcript, &proof.grad_out_batch)?;

    Some(AttnCoreBwdGqaClaims {
        grad_out,
        q: q_anchor.into_iter().map(|c| c.unwrap()).collect(),
        k: k_anchor,
        v: v_anchor,
        p: p_anchor,
    })
}

// ===========================================================================
// FULL GQA ATTENTION BLOCK BACKWARD — the completed #17 milestone.
// Composes GQA proj-bwd → GQA core → GQA activation-closure → batch x, mirroring
// the single-head faithful block backward but multi-head. grad_x → grad_out + x,
// opening the fused Wq/Wk/Wv/Wo (head-sliced); Q/K/V/P uncommitted.
// ===========================================================================

/// The gradient-side witness of the GQA block backward, computed exactly in the
/// field from the forward witness + the shared upstream `grad_out`.
pub struct AttnBlockBwdGqaWitness {
    // proj legs (real scaled-down grad_normed contributions)
    grad_normed: Vec<B>,
    grad_normed_q: Vec<Vec<B>>,
    grad_normed_k: Vec<Vec<B>>,
    grad_normed_v: Vec<Vec<B>>,
    // pub so a caller in another module can build the SGD-witness support (av_norm,
    // per-leg weight grads) from these intermediate gradients.
    pub grad_q_pre: Vec<Matrix<B>>,
    pub grad_k_pre: Vec<Matrix<B>>,
    pub grad_v: Vec<Matrix<B>>,
    grad_q_roped: Vec<Matrix<B>>,
    grad_k_roped: Vec<Matrix<B>>,
    // core
    q: Vec<Matrix<B>>,
    pub p: Vec<Matrix<B>>,
    p_t: Vec<Matrix<B>>,
    grad_p: Vec<Vec<B>>,
    grad_scores: Vec<Matrix<B>>,
    grad_scores_t: Vec<Matrix<B>>,
    grad_av: Vec<Matrix<B>>,
    grad_k_contribution: Vec<Vec<B>>,
    grad_v_contribution: Vec<Vec<B>>,
    k: Vec<Matrix<B>>,
    v_t: Vec<Matrix<B>>,
    grad_out: Matrix<B>, // shared block output gradient (S×dm)
    pub grad_x: Vec<B>,
    // public (for the closure verify): per-head Σexp
    pub sum_exp_int: Vec<Vec<u128>>,
    pub sum_exp_field: Vec<Vec<B>>,
}

impl AttnBlockBwdGqaWitness {
    pub fn new(wit: &AttnFaithfulWitness, w: &AttnWeights<'_>, grad_out: &[B]) -> Self {
        use crate::transpose::transpose_evals;
        let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
        let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
        let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);
        let group = nq / nkv;
        let inv_wo = pow2::<B>(-w.wo.s);
        let inv_half = pow2::<B>(-(wit.half as i32));

        // Materialize P + Σexp per head (independent across heads → parallel).
        use rayon::prelude::*;
        let pmat: Vec<(Vec<B>, Vec<u128>, Vec<B>)> = (0..nq).into_par_iter().map(|h| {
            let (exp_int, se_int, se_field) = recompute_exp(&wit.heads[h].scaled, ns, &wit.tables);
            let inv_pf = pow2::<B>(-(ATTN_P_FRAC as i32));
            let mut ph = vec![B::from(0u64); s * s];
            for i in 0..s {
                let dd = se_int[i] as i128;
                for j in 0..s {
                    let qv = crate::stark::requant_ext::round_div_i128(exp_int[i * s + j] << ATTN_P_FRAC, dd);
                    ph[i * s + j] = if qv >= 0 { B::from(qv as u64) * inv_pf } else { -B::from((-qv) as u64) * inv_pf };
                }
            }
            (ph, se_int, se_field)
        }).collect();
        let (mut p, mut sum_exp_int, mut sum_exp_field) = (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
        for (ph, se_int, se_field) in pmat { p.push(ph); sum_exp_int.push(se_int); sum_exp_field.push(se_field); }

        // Per-head core gradients — independent across the nq q-heads, computed in
        // parallel (the grad_av / grad_scores matmuls at 1B dims are the attn
        // witness-gen hot path).
        // The two big per-head contractions (grad·Woᵀ and its V-side) run on the
        // integer engine (#17, matmul_t: contiguous-row A·Bᵀ in i128); the s×s
        // diamond pieces stay as field loops (trivially small).
        let go_mat = Matrix::new(grad_out.to_vec(), ns, nm);
        type HeadGrads = (Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>);
        let core: Vec<HeadGrads> = (0..nq).into_par_iter().map(|h| {
            let g = h / group;
            let vg = &wit.kv[g].v.evals;
            let qh = &wit.heads[h].q.evals;
            let kg = &wit.kv[g].k.evals;
            let ph = &p[h];
            let mut grad_av_h = crate::matmul::matmul_t(&go_mat, &w.wo.heads[h]).evals; // s×d
            grad_av_h.iter_mut().for_each(|v| *v *= inv_wo);
            let grad_av_mat = Matrix::new(grad_av_h, ns, nd);
            let grad_p_h = crate::matmul::matmul_t(&grad_av_mat, &wit.kv[g].v).evals; // s×s
            let grad_av_h = grad_av_mat.evals;
            let mut grad_v_contrib_h = vec![B::from(0u64); s * d];
            for kk in 0..s {
                for c in 0..d {
                    grad_v_contrib_h[kk * d + c] = (0..s).map(|i| ph[i * s + kk] * grad_av_h[i * d + c]).sum();
                }
            }
            let mut grad_scores_h = vec![B::from(0u64); s * s];
            for i in 0..s {
                let dot: B = (0..s).map(|m| ph[i * s + m] * grad_p_h[i * s + m]).sum();
                for kk in 0..s {
                    grad_scores_h[i * s + kk] = (ph[i * s + kk] * grad_p_h[i * s + kk] - ph[i * s + kk] * dot) * inv_half;
                }
            }
            let mut grad_k_contrib_h = vec![B::from(0u64); s * d];
            for kk in 0..s {
                for c in 0..d {
                    grad_k_contrib_h[kk * d + c] = (0..s).map(|i| grad_scores_h[i * s + kk] * qh[i * d + c]).sum();
                }
            }
            let mut grad_q_roped_h = vec![B::from(0u64); s * d];
            for i in 0..s {
                for c in 0..d {
                    grad_q_roped_h[i * d + c] = (0..s).map(|kk| grad_scores_h[i * s + kk] * kg[kk * d + c]).sum();
                }
            }
            (grad_av_h, grad_p_h, grad_v_contrib_h, grad_scores_h, grad_k_contrib_h, grad_q_roped_h)
        }).collect();
        let (mut grad_av, mut grad_p, mut grad_v_contribution, mut grad_scores, mut grad_k_contribution, mut grad_q_roped) =
            (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
        for (av, gp, gvc, gs, gkc, gqr) in core {
            grad_av.push(av); grad_p.push(gp); grad_v_contribution.push(gvc);
            grad_scores.push(gs); grad_k_contribution.push(gkc); grad_q_roped.push(gqr);
        }
        // Per-group summed roped K / V gradients.
        let mut grad_k_roped = vec![vec![B::from(0u64); s * d]; nkv];
        let mut grad_v = vec![vec![B::from(0u64); s * d]; nkv];
        for g in 0..nkv {
            for h in (0..nq).filter(|h| h / group == g) {
                for i in 0..s * d {
                    grad_k_roped[g][i] += grad_k_contribution[h][i];
                    grad_v[g][i] += grad_v_contribution[h][i];
                }
            }
        }

        // Proj legs: grad_pre = Rᵀ·grad_roped; grad_normed leg = grad_pre·Wᵀ·2^-s_w.
        let rope_bwd = |g: &[B]| -> Vec<B> {
            (0..s * d).map(|j| wit.rope_c[j] * g[j] + wit.rope_s[j ^ 1] * g[j ^ 1]).collect()
        };
        let leg = |grad: &[B], wm: &Matrix<B>, s_w: i32| -> Vec<B> {
            // grad_pre·Wᵀ·2^-s_w: W is (dm×d) row-major -- integer engine A·Bᵀ.
            let inv = pow2::<B>(-s_w);
            let gm = Matrix::new(grad.to_vec(), ns, nd);
            let mut out = crate::matmul::matmul_t(&gm, wm).evals; // s×dm
            out.iter_mut().for_each(|v| *v *= inv);
            out
        };
        let grad_q_pre: Vec<Vec<B>> = (0..nq).map(|h| rope_bwd(&grad_q_roped[h])).collect();
        let grad_k_pre: Vec<Vec<B>> = (0..nkv).map(|g| rope_bwd(&grad_k_roped[g])).collect();
        // grad_normed legs (grad_pre·Wᵀ·2^-s_w, s×dm×d per head) — parallel over heads.
        let grad_normed_q: Vec<Vec<B>> = (0..nq).into_par_iter().map(|h| leg(&grad_q_pre[h], &w.wq.heads[h], w.wq.s)).collect();
        let grad_normed_k: Vec<Vec<B>> = (0..nkv).into_par_iter().map(|g| leg(&grad_k_pre[g], &w.wk.heads[g], w.wk.s)).collect();
        let grad_normed_v: Vec<Vec<B>> = (0..nkv).into_par_iter().map(|g| leg(&grad_v[g], &w.wv.heads[g], w.wv.s)).collect();
        let mut grad_normed = vec![B::from(0u64); s * dm];
        for l in grad_normed_q.iter().chain(&grad_normed_k).chain(&grad_normed_v) {
            for i in 0..s * dm { grad_normed[i] += l[i]; }
        }
        // grad_x = d-RMSNorm VJP.
        let ms_frac = 2 * wit.rms.in_frac + nm as u32;
        let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
        let inv_n = pow2::<B>(-(nm as i32));
        let mut grad_x = vec![B::from(0u64); s * dm];
        for r in 0..s {
            let row = &wit.x_evals[r * dm..(r + 1) * dm];
            let ss: B = row.iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps_field;
            let rr = &wit.x_real[r * dm..(r + 1) * dm];
            let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
            let rmv = wit.rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            let rf: B = crate::wide::fixed_point_to_field(false, rmv, wit.rms.r_frac);
            let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * wit.x_evals[r * dm + c]).sum();
            let cr = rf * rf * rf * inv_n * dot;
            for c in 0..dm { grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * wit.x_evals[r * dm + c]; }
        }

        let mkm = |v: &[Vec<B>], nr: usize, nc: usize| -> Vec<Matrix<B>> {
            v.iter().map(|x| Matrix::new(x.clone(), nr, nc)).collect()
        };
        let tr = |v: &[Vec<B>], nr: usize, nc: usize| -> Vec<Matrix<B>> {
            v.iter().map(|x| Matrix::new(transpose_evals(x, nr, nc), nc, nr)).collect()
        };
        AttnBlockBwdGqaWitness {
            grad_normed,
            grad_normed_q, grad_normed_k, grad_normed_v,
            grad_q_pre: mkm(&grad_q_pre, ns, nd),
            grad_k_pre: mkm(&grad_k_pre, ns, nd),
            grad_v: mkm(&grad_v, ns, nd),
            grad_q_roped: mkm(&grad_q_roped, ns, nd),
            grad_k_roped: mkm(&grad_k_roped, ns, nd),
            q: (0..nq).map(|h| wit.heads[h].q.clone()).collect(),
            p_t: tr(&p, ns, ns),
            p: mkm(&p, ns, ns),
            grad_p,
            grad_scores_t: tr(&grad_scores, ns, ns),
            grad_scores: mkm(&grad_scores, ns, ns),
            grad_av: mkm(&grad_av, ns, nd),
            grad_k_contribution,
            grad_v_contribution,
            k: (0..nkv).map(|g| wit.kv[g].k.clone()).collect(),
            v_t: (0..nkv).map(|g| Matrix::new(transpose_evals(&wit.kv[g].v.evals, ns, nd), nd, ns)).collect(),
            grad_out: go_mat,
            grad_x,
            sum_exp_int,
            sum_exp_field,
        }
    }
}

pub struct AttnBlockBwdGqaProofExt {
    pub proj: AttnProjBwdGqaProofExt,
    pub core: AttnCoreBwdGqaProofExt,
    pub act: AttnActivationCloseGqaProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// Prover: the full GQA attention block backward. grad_x → grad_out + x, opening
/// the fused Wq/Wk/Wv/Wo (head-sliced); Q/K/V/P forward-closed.
pub fn prove_attn_block_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    wit: &AttnFaithfulWitness,
    bw: &AttnBlockBwdGqaWitness,
    w: &AttnWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, AttnBlockBwdGqaProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
    let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);

    let proj_wit = AttnProjBwdGqaWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, rms: wit.rms, x: &wit.x_evals,
        x_real: &wit.x_real, grad_normed: &bw.grad_normed, grad_normed_q: &bw.grad_normed_q,
        grad_normed_k: &bw.grad_normed_k, grad_normed_v: &bw.grad_normed_v, grad_q_pre: &bw.grad_q_pre,
        grad_k_pre: &bw.grad_k_pre, grad_v: &bw.grad_v, grad_q_roped: &bw.grad_q_roped, grad_k_roped: &bw.grad_k_roped,
        rope_c: &wit.rope_c, rope_s: &wit.rope_s,
    };
    let (proj_claims, proj) = prove_attn_proj_backward_gqa_ext(pcs, &proj_wit, w, grad_x_claim, transcript);

    let core_wit = AttnCoreBwdGqaWitness {
        n_s_vars: ns, n_dim_vars: nd, n_model_vars: nm, n_q_heads: nq, n_kv_heads: nkv, q: &bw.q,
        p: &bw.p, p_t: &bw.p_t, grad_p: &bw.grad_p, grad_scores: &bw.grad_scores, grad_scores_t: &bw.grad_scores_t,
        grad_av: &bw.grad_av, grad_k_contribution: &bw.grad_k_contribution, grad_v_contribution: &bw.grad_v_contribution,
        k: &bw.k, v_t: &bw.v_t, grad_out: &bw.grad_out, half: wit.half,
    };
    let (core_claims, core) = prove_attn_core_backward_gqa_ext(
        pcs, &core_wit, &w.wo, w.wo.s, &proj_claims.grad_q, &proj_claims.grad_k, &proj_claims.grad_v, transcript,
    );

    let (x_fwd, act) = prove_attn_activation_close_gqa_ext(
        pcs, wit, w, &core_claims.q, &core_claims.k, &core_claims.v, &core_claims.p, transcript,
    );

    let (x_claim, x_batch) = prove_batch_two_ext(
        &wit.x_evals, ns + nm, &proj_claims.x.point, proj_claims.x.value, &x_fwd.point, x_fwd.value, transcript,
    );
    (core_claims.grad_out, x_claim, AttnBlockBwdGqaProofExt { proj, core, act, x_batch })
}

/// Verifier for `prove_attn_block_backward_gqa_ext`. Returns (grad_out, x).
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_block_backward_gqa_ext(
    pcs: &crate::hash_pcs::LigeroPcs,
    proj_vp: &AttnActivationCloseVerify<'_>,
    act_vp: &AttnActivationCloseGqaVerify<'_>,
    n_q_heads: usize,
    n_kv_heads: usize,
    wo_c: &LigeroCommitment,
    wo_n_head_vars: usize,
    s_wo: i32,
    half: u32,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBlockBwdGqaProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nd) = (proj_vp.n_s_vars, proj_vp.n_model_vars, proj_vp.n_dim_vars);
    let proj_claims =
        verify_attn_proj_backward_gqa_ext(pcs, proj_vp, n_q_heads, n_kv_heads, grad_x_claim, transcript, &proof.proj)?;
    let core_claims = verify_attn_core_backward_gqa_ext(
        pcs, ns, nd, nm, n_q_heads, n_kv_heads, half, wo_c, wo_n_head_vars, s_wo, &proj_claims.grad_q,
        &proj_claims.grad_k, &proj_claims.grad_v, transcript, &proof.core,
    )?;
    let x_fwd = verify_attn_activation_close_gqa_ext(
        pcs, act_vp, &core_claims.q, &core_claims.k, &core_claims.v, &core_claims.p, transcript, &proof.act,
    )?;
    let x_claim = verify_batch_two_ext(
        ns + nm, &proj_claims.x.point, proj_claims.x.value, &x_fwd.point, x_fwd.value, transcript, &proof.x_batch,
    )?;
    Some((core_claims.grad_out, x_claim))
}

// ===========================================================================
// FAITHFUL master-weight attention-block SGD step (task 3, single head/kv). The
// full-fidelity analogue of the CLEAN `prove_attn_block_master_sgd_step_ext`: the
// diamond now carries the faithful fp8-operand (n1_op) projections, RoPE on the
// Q/K legs, the √d `half` softmax scale, and the `s_wo` Wo fold — exactly the
// forward `prove_attn_faithful_ext` reproduces. Weight-only quant with fp32
// masters: each weight is a committed fine-grid master, the forward uses
// fp8(master) as VIRTUAL operands, the update W_m' = W_m − lr·grad_W is exact.
//
// Reduced form (drive from the four W_m' claims + committed grad_out):
//   1. SGD splits → grad_W + master#2 (per weight).
//   2. weight-grad matmuls (both virtual):
//        grad_Wo = av_normᵀ·grad_out        → av_norm#1 + grad_out#1
//        grad_Wq = n1_opᵀ·grad_Q_pre        → n1_op#1   + grad_Q_pre
//        grad_Wk = n1_opᵀ·grad_K_pre        → n1_op#2   + grad_K_pre
//        grad_Wv = n1_opᵀ·grad_V            → n1_op#3   + grad_V
//   3. RoPE backward: grad_Q_pre → grad_Q_roped ; grad_K_pre → grad_K_roped.
//   4. core (with `half`): grad_Q/K/V_roped → grad_av + Q/K/V/P.
//   5. Wo backward (virtual, ·2^s_wo): grad_av → grad_out#2 + Wo_fp8 ; batch grad_out.
//   6. forward closure (virtual weights): av_norm = P·V (→ P#3 + V#2); softmax-close
//      P → Q_p/Kᵀ_p; batch core Q/K with the closure Q/K; the faithful Q/K/V paths
//      (fp8·rope·fp8·unscale·VIRTUAL matmul) → n1_op#{q,k,v}; batch all n1_op →
//      rescale·bf16·rmsnorm → x.
//   7. master ties: cast W_fp8 = fp8(master) → master#1 ; batch with master#2.
// Opens ONLY x + grad_out + P + the four masters (fully commit-nothing weight
// side). The self-consistency of every fp8/rope/half/s_wo scale is inherited from
// the shared forward/backward witnesses — the claim chaining carries the scales.
// ===========================================================================

/// Per-weight committed fine-grid masters + fp8 (= fp8(master)) forward operands.
pub struct AttnFaithfulMasterWeights<'a> {
    pub wq_fp8_mat: &'a Matrix<B>, // dm×d (fp8 field values)
    pub wq_fp8: &'a [Fp8],
    pub master_q: &'a [B],
    pub s_wq: i32,
    pub wk_fp8_mat: &'a Matrix<B>,
    pub wk_fp8: &'a [Fp8],
    pub master_k: &'a [B],
    pub s_wk: i32,
    pub wv_fp8_mat: &'a Matrix<B>,
    pub wv_fp8: &'a [Fp8],
    pub master_v: &'a [B],
    pub s_wv: i32,
    pub wo_fp8: &'a [Fp8], // d×dm
    pub master_o: &'a [B],
    pub wo_t_mat: &'a Matrix<B>, // Woᵀ (dm×d) for the virtual Wo backward
    pub s_wo: i32,
    pub master_frac: u32,
}

pub struct AttnFaithfulMasterSgdProofExt {
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub q_rope_bwd: GenRopeProofExt,
    pub k_rope_bwd: GenRopeProofExt,
    pub core: AttnCoreBwdProofExt,
    pub wo_bwd: MatmulVirtualProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub av_had: MatmulVirtualProofExt,
    pub p_batch: BatchTwoProofExt,
    pub v_batch: BatchTwoProofExt,
    // forward closure (virtual weights)
    pub sm_close: AttnSoftmaxFwdCloseProofExt,
    pub q_batch: BatchTwoProofExt,
    pub k_batch: BatchTwoProofExt,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: MatmulVirtualProofExt,
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: MatmulVirtualProofExt,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: MatmulVirtualProofExt,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    // master ties
    pub cast_q: CastProof<B, Fp8>,
    pub cast_k: CastProof<B, Fp8>,
    pub cast_v: CastProof<B, Fp8>,
    pub cast_o: CastProof<B, Fp8>,
    pub master_batch_q: BatchTwoProofExt,
    pub master_batch_k: BatchTwoProofExt,
    pub master_batch_v: BatchTwoProofExt,
    pub master_batch_o: BatchTwoProofExt,
}

pub struct AttnFaithfulMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: EvalClaim<E>,
    pub master_q: EvalClaim<E>,
    pub master_k: EvalClaim<E>,
    pub master_v: EvalClaim<E>,
    pub master_o: EvalClaim<E>,
}

/// Prover for the faithful single-head master-weight attention SGD step.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_faithful_master_sgd_step_ext(
    wit: &AttnFaithfulWitness,
    bw: &AttnBlockBwdFaithfulWitness,
    mw: &AttnFaithfulMasterWeights<'_>,
    grad_out: &Matrix<B>,
    av_norm: &Matrix<B>,   // S×d = P·V (materialized)
    av_norm_t: &Matrix<B>, // d×S
    n1_op_t: &Matrix<B>,   // dm×S (n1_op transposed)
    grad_w_q: &[B],
    grad_w_k: &[B],
    grad_w_v: &[B],
    grad_w_o: &[B],
    lr: B,
    wq_prime: &EvalClaim<E>,
    wk_prime: &EvalClaim<E>,
    wv_prime: &EvalClaim<E>,
    wo_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnFaithfulMasterSgdClaims, AttnFaithfulMasterSgdProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
    let mf = mw.master_frac;
    let hw = &wit.heads[0];
    let kvw = &wit.kv[0];
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);

    // 1. SGD splits (masters).
    let (master_o_2, gwo, sgd_o) = prove_sgd_update_ext(grad_w_o, lr, wo_prime, transcript);
    let (master_q_2, gwq, sgd_q) = prove_sgd_update_ext(grad_w_q, lr, wq_prime, transcript);
    let (master_k_2, gwk, sgd_k) = prove_sgd_update_ext(grad_w_k, lr, wk_prime, transcript);
    let (master_v_2, gwv, sgd_v) = prove_sgd_update_ext(grad_w_v, lr, wv_prime, transcript);

    // 2. weight-gradient matmuls (both virtual).
    let (av_claim, grad_out_1, bwd_o) = prove_backward_matmul_ext(av_norm_t, grad_out, ns, &gwo, transcript);
    // T12: the Q/K/V witnesses carry the operand's `2^-s_a_n1`; the matmul argument
    // proves the CODE product, so the claim is scaled back up here.
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, wit.s_a_n1);
    let (n1_op_1, grad_q_pre_claim, bwd_q) = prove_backward_matmul_ext(n1_op_t, &bw.grad_q_pre, ns, &un(&gwq), transcript);
    let (n1_op_2, grad_k_pre_claim, bwd_k) = prove_backward_matmul_ext(n1_op_t, &bw.grad_k_pre, ns, &un(&gwk), transcript);
    let (n1_op_3, grad_v_claim, bwd_v) = prove_backward_matmul_ext(n1_op_t, &bw.grad_v, ns, &un(&gwv), transcript);

    // 3. RoPE backward: grad_{Q,K}_pre → grad_{Q,K}_roped.
    let (grad_q_roped, q_rope_bwd) =
        prove_attn_rope_backward_ext(&bw.grad_q_roped, &wit.rope_c, &wit.rope_s, &grad_q_pre_claim, transcript);
    let (grad_k_roped, k_rope_bwd) =
        prove_attn_rope_backward_ext(&bw.grad_k_roped, &wit.rope_c, &wit.rope_s, &grad_k_pre_claim, transcript);

    // 4. core (AV+softmax+QK diamond, with the √d `half` scale).
    let core_wit = AttnCoreBwdWitness {
        n_s_vars: ns, n_dim_vars: nd, q: &hw.q, k: &kvw.k, v_t: &bw.v_t, p: &bw.p_mat, p_t: &bw.p_t,
        grad_p: &bw.grad_p, grad_scores: &bw.grad_scores, grad_scores_t: &bw.grad_scores_t,
        grad_av: &bw.grad_av,
    };
    let (core_claims, core) =
        prove_attn_core_backward_ext(&core_wit, wit.half, &grad_q_roped, &grad_k_roped, &grad_v_claim, transcript);

    // 5. Wo backward (virtual, ·2^s_wo).
    let grad_av_scaled = unscale(EvalClaim { point: core_claims.grad_av.point.clone(), value: core_claims.grad_av.value }, mw.s_wo);
    let (grad_out_2, wo_t_claim, wo_bwd) = prove_matmul_virtual_ext(grad_out, mw.wo_t_mat, &grad_av_scaled, transcript);
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &grad_out.evals, ns + nm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript,
    );

    // 6. forward closure (virtual weights).
    // av_norm = P·V → P#3 + V#2.
    let (p3, v2, av_had) = prove_matmul_virtual_ext(&bw.p_mat, &kvw.v, &av_claim, transcript);
    let (p_claim, p_batch) = prove_batch_two_ext(
        &bw.p, 2 * ns, &core_claims.p.point, core_claims.p.value, &p3.point, p3.value, transcript,
    );
    let (v_all, v_batch) = prove_batch_two_ext(
        &kvw.v.evals, ns + nd, &core_claims.v.point, core_claims.v.value, &v2.point, v2.value, transcript,
    );
    // softmax-close P → Q_p + Kᵀ_p.
    let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &wit.tables);
    let sm_wit = AttnSoftmaxFwdCloseWitness {
        n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        p_frac: ATTN_P_FRAC, scaled: &hw.scaled, q: &hw.q, kt: &kvw.kt,
    };
    let (q_p, kt_p, sm_close) =
        prove_attn_softmax_forward_close_ext(&sm_wit, &wit.tables, &wit.mask, wit.half, &p_claim, transcript);
    let (q_all, q_batch) =
        prove_batch_two_ext(&hw.q.evals, ns + nd, &core_claims.q.point, core_claims.q.value, &q_p.point, q_p.value, transcript);
    let k_p = transpose_claim(&kt_p, ns);
    let (k_all, k_batch) =
        prove_batch_two_ext(&kvw.k.evals, ns + nd, &core_claims.k.point, core_claims.k.value, &k_p.point, k_p.value, transcript);

    // Q path: Q = fp8(rope(fp8(n1_op·Wq))) → n1_op (VIRTUAL Wq).
    let (q_roped_claim, q_cast) =
        prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, wit.rope_out_frac, &q_all, transcript);
    let (q_pre_claim, q_rope) = prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
    let (q_pre_wide_claim, q_pre_cast) =
        prove_chained_ext::<Fp8>(&hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript);
    let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + mw.s_wq);
    let (n1_op_q, wq_fp8_claim, wq_matmul) = prove_matmul_virtual_ext(&n1_op_mat, mw.wq_fp8_mat, &q_prod, transcript);

    // K path.
    let (k_roped_claim, k_cast) =
        prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, wit.rope_out_frac, &k_all, transcript);
    let (k_pre_claim, k_rope) = prove_gen_rope_chained_ext(&kvw.k_pre, &wit.rope_c, &wit.rope_s, &k_roped_claim, transcript);
    let (k_pre_wide_claim, k_pre_cast) =
        prove_chained_ext::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript);
    let k_prod = unscale(k_pre_wide_claim, wit.s_a_n1 + mw.s_wk);
    let (n1_op_k, wk_fp8_claim, wk_matmul) = prove_matmul_virtual_ext(&n1_op_mat, mw.wk_fp8_mat, &k_prod, transcript);

    // V path: V = fp8(n1_op·Wv) → n1_op.
    let (v_wide_claim, v_cast) =
        prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, &v_all, transcript);
    let v_prod = unscale(v_wide_claim, wit.s_a_n1 + mw.s_wv);
    let (n1_op_v, wv_fp8_claim, wv_matmul) = prove_matmul_virtual_ext(&n1_op_mat, mw.wv_fp8_mat, &v_prod, transcript);

    // Shared tail: batch all six n1_op claims → rescale → bf16 → rmsnorm → x.
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(
        &n1_op_mat.evals, ns + nm, &[n1_op_1, n1_op_2, n1_op_3, n1_op_q, n1_op_k, n1_op_v], transcript,
    );
    let (n1_claim, rescale) =
        prove_rescale_chained_ext::<Bf16, Fp8>(&wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, ns + nm, &n1_op_claim, transcript);
    let (wide_claim, n1_cast) =
        prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, ns + nm, wit.frac_wide, &n1_claim, transcript);
    let (x_claim, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, ns, &wide_claim, transcript);

    // 7. master ties.
    let (mq1, cast_q) = prove_chained_ext::<Fp8>(mw.master_q, mw.wq_fp8, nm + nd, mf, &wq_fp8_claim, transcript);
    let (master_q, master_batch_q) = prove_batch_two_ext(mw.master_q, nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript);
    let (mk1, cast_k) = prove_chained_ext::<Fp8>(mw.master_k, mw.wk_fp8, nm + nd, mf, &wk_fp8_claim, transcript);
    let (master_k, master_batch_k) = prove_batch_two_ext(mw.master_k, nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript);
    let (mv1, cast_v) = prove_chained_ext::<Fp8>(mw.master_v, mw.wv_fp8, nm + nd, mf, &wv_fp8_claim, transcript);
    let (master_v, master_batch_v) = prove_batch_two_ext(mw.master_v, nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript);
    let (mo1, cast_o) = prove_chained_ext::<Fp8>(mw.master_o, mw.wo_fp8, nd + nm, mf, &wo_fp8_claim, transcript);
    let (master_o, master_batch_o) = prove_batch_two_ext(mw.master_o, nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript);

    let _ = av_norm; // used only to build av_norm_t by the caller
    (
        AttnFaithfulMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, master_q, master_k, master_v, master_o },
        AttnFaithfulMasterSgdProofExt {
            sgd_o, sgd_q, sgd_k, sgd_v, bwd_o, bwd_q, bwd_k, bwd_v, q_rope_bwd, k_rope_bwd, core, wo_bwd, grad_out_batch,
            av_had, p_batch, v_batch, sm_close, q_batch, k_batch, q_cast, q_rope, q_pre_cast, wq_matmul, k_cast, k_rope,
            k_pre_cast, wk_matmul, v_cast, wv_matmul, n1_op_batch, rescale, n1_cast, rmsnorm, cast_q, cast_k, cast_v,
            cast_o, master_batch_q, master_batch_k, master_batch_v, master_batch_o,
        },
    )
}

/// Verifier public inputs for the faithful master attention SGD step.
pub struct AttnFaithfulMasterSgdVerify<'a> {
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub s_a_n1: i32,
    pub s_wq: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    pub s_wo: i32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub frac_wide: u32,
    pub qk_proj_frac_q: u32,
    pub qk_proj_frac_k: u32,
    pub v_proj_frac: u32,
    /// **The rotation, DECLARED not SUPPLIED.** The verifier derives `(C, S)`
    /// and `rope_out_frac` from this config; it used to be handed the tables
    /// themselves, out of the prover's own witness. See [`derive_rope`].
    pub rope_cfg: &'a RopeConfig,
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
}

/// Verifier for `prove_attn_faithful_master_sgd_step_ext`.
pub fn verify_attn_faithful_master_sgd_step_ext(
    vp: &AttnFaithfulMasterSgdVerify<'_>,
    wq_prime: &EvalClaim<E>,
    wk_prime: &EvalClaim<E>,
    wv_prime: &EvalClaim<E>,
    wo_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnFaithfulMasterSgdProofExt,
) -> Option<AttnFaithfulMasterSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    // THE PREAMBLE (see `stark::layer_ext`), on the TRAINING twin of the single-head
    // forward. The rows are the forward's, because the SGD step replays it.
    {
        use crate::stark::layer_ext::{norm_rows_ok, projection_frac_ok};
        if !norm_rows_ok(&vp.rms, vp.frac_wide, vp.n_model_vars, None)
            || !projection_frac_ok(vp.qk_proj_frac_q, vp.s_a_n1, vp.s_wq)
            || !projection_frac_ok(vp.qk_proj_frac_k, vp.s_a_n1, vp.s_wk)
            || !projection_frac_ok(vp.v_proj_frac, vp.s_a_n1, vp.s_wv)
        {
            return None;
        }
    }
    let tables = wide_exp_tables_for(vp.n_dim_vars);
    let rope = derive_rope(vp.rope_cfg, vp.n_s_vars, vp.n_dim_vars)?;
    let mf = vp.master_frac;

    let (master_o_2, gwo) = verify_sgd_update_ext(vp.lr, wo_prime, transcript, &proof.sgd_o);
    let (master_q_2, gwq) = verify_sgd_update_ext(vp.lr, wq_prime, transcript, &proof.sgd_q);
    let (master_k_2, gwk) = verify_sgd_update_ext(vp.lr, wk_prime, transcript, &proof.sgd_k);
    let (master_v_2, gwv) = verify_sgd_update_ext(vp.lr, wv_prime, transcript, &proof.sgd_v);

    let (av_claim, grad_out_1) = verify_backward_matmul_ext(nd, ns, nm, &gwo, transcript, &proof.bwd_o)?;
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, vp.s_a_n1);
    let (n1_op_1, grad_q_pre_claim) = verify_backward_matmul_ext(nm, ns, nd, &un(&gwq), transcript, &proof.bwd_q)?;
    let (n1_op_2, grad_k_pre_claim) = verify_backward_matmul_ext(nm, ns, nd, &un(&gwk), transcript, &proof.bwd_k)?;
    let (n1_op_3, grad_v_claim) = verify_backward_matmul_ext(nm, ns, nd, &un(&gwv), transcript, &proof.bwd_v)?;

    let grad_q_roped = verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_q_pre_claim, transcript, &proof.q_rope_bwd)?;
    let grad_k_roped = verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_k_pre_claim, transcript, &proof.k_rope_bwd)?;

    let core_claims =
        verify_attn_core_backward_ext(ns, nd, half_spec(nd), &grad_q_roped, &grad_k_roped, &grad_v_claim, transcript, &proof.core)?;

    let grad_av_scaled = unscale(EvalClaim { point: core_claims.grad_av.point.clone(), value: core_claims.grad_av.value }, vp.s_wo);
    let (grad_out_2, wo_t_claim) = verify_matmul_virtual_ext(ns, nm, nd, &grad_av_scaled, transcript, &proof.wo_bwd)?;
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let grad_out_claim = verify_batch_two_ext(
        ns + nm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript, &proof.grad_out_batch,
    )?;

    let (p3, v2) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim, transcript, &proof.av_had)?;
    let p_claim = verify_batch_two_ext(2 * ns, &core_claims.p.point, core_claims.p.value, &p3.point, p3.value, transcript, &proof.p_batch)?;
    let v_all = verify_batch_two_ext(ns + nd, &core_claims.v.point, core_claims.v.value, &v2.point, v2.value, transcript, &proof.v_batch)?;

    let (q_p, kt_p) = verify_attn_softmax_forward_close_ext(
        ns, nd, &tables, half_spec(nd), ATTN_P_FRAC, &p_claim, transcript, &proof.sm_close,
    )?;
    let q_all = verify_batch_two_ext(ns + nd, &core_claims.q.point, core_claims.q.value, &q_p.point, q_p.value, transcript, &proof.q_batch)?;
    let k_p = transpose_claim(&kt_p, ns);
    let k_all = verify_batch_two_ext(ns + nd, &core_claims.k.point, core_claims.k.value, &k_p.point, k_p.value, transcript, &proof.k_batch)?;

    let q_roped_claim = verify_chained_ext::<Fp8>(&q_all, ns + nd, rope.out_frac, transcript, &proof.q_cast).ok()?;
    let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &proof.q_rope)?;
    let q_pre_wide_claim = verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, vp.qk_proj_frac_q, transcript, &proof.q_pre_cast).ok()?;
    let q_prod = unscale(q_pre_wide_claim, vp.s_a_n1 + vp.s_wq);
    let (n1_op_q, wq_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &q_prod, transcript, &proof.wq_matmul)?;

    let k_roped_claim = verify_chained_ext::<Fp8>(&k_all, ns + nd, rope.out_frac, transcript, &proof.k_cast).ok()?;
    let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &proof.k_rope)?;
    let k_pre_wide_claim = verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, vp.qk_proj_frac_k, transcript, &proof.k_pre_cast).ok()?;
    let k_prod = unscale(k_pre_wide_claim, vp.s_a_n1 + vp.s_wk);
    let (n1_op_k, wk_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &k_prod, transcript, &proof.wk_matmul)?;

    let v_wide_claim = verify_chained_ext::<Fp8>(&v_all, ns + nd, vp.v_proj_frac, transcript, &proof.v_cast).ok()?;
    let v_prod = unscale(v_wide_claim, vp.s_a_n1 + vp.s_wv);
    let (n1_op_v, wv_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &v_prod, transcript, &proof.wv_matmul)?;

    let n1_op_claim = verify_batch_n_ext(
        ns + nm, &[n1_op_1, n1_op_2, n1_op_3, n1_op_q, n1_op_k, n1_op_v], transcript, &proof.n1_op_batch,
    )?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, vp.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, vp.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;

    let mq1 = verify_chained_ext::<Fp8>(&wq_fp8_claim, nm + nd, mf, transcript, &proof.cast_q).ok()?;
    let master_q = verify_batch_two_ext(nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript, &proof.master_batch_q)?;
    let mk1 = verify_chained_ext::<Fp8>(&wk_fp8_claim, nm + nd, mf, transcript, &proof.cast_k).ok()?;
    let master_k = verify_batch_two_ext(nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript, &proof.master_batch_k)?;
    let mv1 = verify_chained_ext::<Fp8>(&wv_fp8_claim, nm + nd, mf, transcript, &proof.cast_v).ok()?;
    let master_v = verify_batch_two_ext(nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript, &proof.master_batch_v)?;
    let mo1 = verify_chained_ext::<Fp8>(&wo_fp8_claim, nd + nm, mf, transcript, &proof.cast_o).ok()?;
    let master_o = verify_batch_two_ext(nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript, &proof.master_batch_o)?;

    Some(AttnFaithfulMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, master_q, master_k, master_v, master_o })
}

// ===========================================================================
// FAITHFUL **GQA** master-weight attention-block SGD step (CPU task #2). The GQA
// generalization of `prove_attn_faithful_master_sgd_step_ext`: n_q q-heads over
// n_kv shared kv-groups, FULL faithful fidelity (fp8-operand n1_op, RoPE, √d half,
// s_wo), weight-only quant + fp32 masters committed per head/group. Drives from the
// per-head/group W_m' claims + committed grad_out; reduces to x + grad_out +
// per-head P + every per-head/group master (commit-nothing weight side).
//
// Merges the clean-GQA structure (SGD splits, weight-grads, the shared-K/V
// DECOMPOSITION diamond) with the faithful diamond (RoPE-bwd per leg, ·2^half,
// softmax forward-close of P, faithful fp8·rope·fp8 closure paths with VIRTUAL
// matmuls, n1_op → rescale·bf16·rmsnorm tail). Every fp8/rope/half/s_wo scale
// threads self-consistently via the shared forward/backward witnesses.
// ===========================================================================

pub struct AttnFaithfulGqaMasterWeights<'a> {
    // per q-head
    pub wq_fp8_mat: &'a [Matrix<B>],
    pub wq_fp8: &'a [Vec<Fp8>],
    pub master_q: &'a [Vec<B>],
    pub s_wq: &'a [i32],
    pub wo_fp8: &'a [Vec<Fp8>],
    pub master_o: &'a [Vec<B>],
    pub wo_t_mat: &'a [Matrix<B>], // Wo_hᵀ (dm×d)
    pub s_wo: &'a [i32],
    // per kv-group
    pub wk_fp8_mat: &'a [Matrix<B>],
    pub wk_fp8: &'a [Vec<Fp8>],
    pub master_k: &'a [Vec<B>],
    pub s_wk: &'a [i32],
    pub wv_fp8_mat: &'a [Matrix<B>],
    pub wv_fp8: &'a [Vec<Fp8>],
    pub master_v: &'a [Vec<B>],
    pub s_wv: &'a [i32],
    pub master_frac: u32,
}

pub struct AttnFaithfulGqaMasterSgdWitness<'a> {
    pub wit: &'a AttnFaithfulWitness,
    pub bw: &'a AttnBlockBwdGqaWitness,
    pub grad_out: &'a Matrix<B>,
    pub av_norm: &'a [Matrix<B>],   // per q-head, S×d (= P_h·V_g)
    pub av_norm_t: &'a [Matrix<B>], // per q-head, d×S
    pub n1_op_t: &'a Matrix<B>,     // dm×S
    pub grad_w_q: &'a [Vec<B>],
    pub grad_w_o: &'a [Vec<B>],
    pub grad_w_k: &'a [Vec<B>],
    pub grad_w_v: &'a [Vec<B>],
    pub lr: B,
}

/// Owned faithful GQA attention-block backward SUPPORT: the block backward (`bw`)
/// plus the SGD-witness support (av_norm = P·V per head, n1_op transpose, per-leg
/// weight grads) computed from the forward witness + committed weights + incoming
/// output gradient. The attention analogue of [`MlpFaithfulBwd`]; the reusable
/// building block of the whole-model backward generator. Pairs with
/// `AttnFaithfulGqaMasterSgdWitness` via [`AttnFaithfulGqaBwd::witness`].
pub struct AttnFaithfulGqaBwd {
    pub bw: AttnBlockBwdGqaWitness,
    pub av_norm: Vec<Matrix<B>>,
    pub av_norm_t: Vec<Matrix<B>>,
    pub n1_op_t: Matrix<B>,
    pub grad_w_q: Vec<Vec<B>>,
    pub grad_w_o: Vec<Vec<B>>,
    pub grad_w_k: Vec<Vec<B>>,
    pub grad_w_v: Vec<Vec<B>>,
    pub grad_out: Matrix<B>,
}

impl AttnFaithfulGqaBwd {
    /// Compute the faithful GQA attention-block backward + SGD support from the
    /// forward witness + committed weights + incoming output gradient `grad_out`.
    pub fn new(wit: &AttnFaithfulWitness, w: &AttnWeights<'_>, grad_out: &[B]) -> Self {
        use crate::transpose::transpose_evals;
        let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
        let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);
        let group = nq / nkv;
        let (s, dh) = (1usize << ns, 1usize << nd);
        let dm = 1usize << nm;
        let bw = AttnBlockBwdGqaWitness::new(wit, w, grad_out);
        let n1_op: Vec<B> = wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
        let n1_op_t = Matrix::new(transpose_evals(&n1_op, ns, nm), nm, ns);
        use rayon::prelude::*;
        let av_pairs: Vec<(Matrix<B>, Matrix<B>)> = (0..nq).into_par_iter().map(|h| {
            let g = h / group;
            let an = crate::matmul::matmul(&bw.p[h], &wit.kv[g].v).evals; // P·V, s×d (integer engine)
            let ant = Matrix::new(transpose_evals(&an, ns, nd), nd, ns);
            (Matrix::new(an, ns, nd), ant)
        }).collect();
        let (mut av_norm, mut av_norm_t) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        for (a, at) in av_pairs { av_norm.push(a); av_norm_t.push(at); }
        // Weight grads Aᵀ·G (dm/d × S times S × d/dm) on the integer engine.
        let wg = |a_t: &Matrix<B>, grad: &Matrix<B>| -> Vec<B> { crate::matmul::matmul(a_t, grad).evals };
        // T12 FIX — THE OPERAND SCALE, PAID.
        //
        // `grad_Wo` contracts `av_norm = P·V`, which is ALREADY a real activation,
        // so it takes no operand scale. `grad_Wq/Wk/Wv` contract `n1_op`, the fp8
        // operand CODE, whose real value is `n1_op·2^-s_a_n1` — `projection_witness`
        // divides the forward product by `2^(s_a_n1 + s_w)`. Omitting the `2^-s_a_n1`
        // made these three EXACTLY `2^s_a_n1` too large (measured 128x at s_a_n1 = 7),
        // which with one shared `lr` is a 128x-too-large SGD step on Q/K/V relative
        // to O. See `operand_unscaled_claim` for the matching claim-side move, and
        // `attn_wgrad_qkv_match_an_exact_finite_difference_of_the_projection` for the
        // finite-difference gate that adjudicates it against the forward itself.
        let wg_op = |a_t: &Matrix<B>, grad: &Matrix<B>| -> Vec<B> {
            let mut e = wg(a_t, grad);
            crate::stark::train::ext::operand_scale_wgrad(&mut e, wit.s_a_n1);
            e
        };
        let go_mat = Matrix::new(grad_out.to_vec(), ns, nm);
        let grad_w_o: Vec<Vec<B>> = (0..nq).into_par_iter().map(|h| wg(&av_norm_t[h], &go_mat)).collect();
        let grad_w_q: Vec<Vec<B>> = (0..nq).into_par_iter().map(|h| wg_op(&n1_op_t, &bw.grad_q_pre[h])).collect();
        let grad_w_k: Vec<Vec<B>> = (0..nkv).into_par_iter().map(|g| wg_op(&n1_op_t, &bw.grad_k_pre[g])).collect();
        let grad_w_v: Vec<Vec<B>> = (0..nkv).into_par_iter().map(|g| wg_op(&n1_op_t, &bw.grad_v[g])).collect();
        AttnFaithfulGqaBwd {
            bw, av_norm, av_norm_t, n1_op_t, grad_w_q, grad_w_o, grad_w_k, grad_w_v,
            grad_out: go_mat,
        }
    }

    /// Assemble the borrowed `AttnFaithfulGqaMasterSgdWitness` for the prover.
    pub fn witness<'a>(&'a self, wit: &'a AttnFaithfulWitness, lr: B) -> AttnFaithfulGqaMasterSgdWitness<'a> {
        AttnFaithfulGqaMasterSgdWitness {
            wit, bw: &self.bw, grad_out: &self.grad_out, av_norm: &self.av_norm, av_norm_t: &self.av_norm_t,
            n1_op_t: &self.n1_op_t, grad_w_q: &self.grad_w_q, grad_w_o: &self.grad_w_o, grad_w_k: &self.grad_w_k,
            grad_w_v: &self.grad_w_v, lr,
        }
    }
}

pub struct FaithfulGqaHeadProof {
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub q_rope_bwd: GenRopeProofExt,
    pub kdecomp_at: Option<E>,
    pub dsoftmax: DsoftmaxProofExt,
    pub vdecomp_at: Option<E>,
    // CLAIM-PLUMBING FUSION: `gs_batch`, `gav_batch`, `p_batch` and `q_batch`
    // were per-head walks and now live on the container as ONE batched walk each.
    pub sm_close: AttnSoftmaxFwdCloseProofExt,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: MatmulVirtualProofExt,
    pub cast_q: CastProof<B, Fp8>,
    pub cast_o: CastProof<B, Fp8>,
}

pub struct FaithfulGqaGroupProof {
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub k_rope_bwd: GenRopeProofExt,
    // CLAIM-PLUMBING FUSION: `k_batch`/`v_batch` were per-group walks and now
    // share ONE container-level `kv_batch` across all 2·nkv claim lists.
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: MatmulVirtualProofExt,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: MatmulVirtualProofExt,
    pub cast_k: CastProof<B, Fp8>,
    pub cast_v: CastProof<B, Fp8>,
}

pub struct AttnFaithfulGqaMasterSgdProofExt {
    pub heads: Vec<FaithfulGqaHeadProof>,
    pub groups: Vec<FaithfulGqaGroupProof>,
    pub qk_q_batch: MatmulVirtualBatchProofExt,      // Phase-1 diamond, nq batched (#2)
    pub kdecomp_mm_batch: MatmulVirtualBatchProofExt, // Phase-2 diamond, nq batched (#2)
    pub av_p_batch: MatmulVirtualBatchProofExt,      // Phase-3 diamond, nq batched (#2)
    pub vdecomp_mm_batch: MatmulVirtualBatchProofExt, // Phase-4 diamond, nq batched (#2)
    pub wo_bwd_batch: MatmulVirtualBatchProofExt,    // Phase-5 diamond, nq batched (#2)
    pub av_had_batch: MatmulVirtualBatchProofExt,    // Phase-5 diamond, nq batched (#2)
    /// CLAIM-PLUMBING FUSION — three formerly PER-HEAD claim-batch walks, now
    /// one batched-instances walk each over all nq heads. At the L=16 / nq=32
    /// headline these three lines alone remove ~1.5 k of the 3670 walks
    /// COST_MODEL.md §9.2 charges to `bkt.claimbatch`.
    pub gs_batch: BatchNMultiProofExt,  // Phase 3a: grad_scores, 2 claims/head
    pub gav_batch: BatchNMultiProofExt, // Phase 5a: grad_av,     2 claims/head
    pub p_batch: BatchNMultiProofExt,   // Phase 5d: P,           3 claims/head
    pub q_batch: BatchNMultiProofExt,   // closure: Q, 2 claims/head (nq instances)
    /// Forward closure K/V: all 2·nkv per-group claim lists in one ragged walk,
    /// ordered [k-groups 0..nkv][v-groups 0..nkv].
    pub kv_batch: BatchNMultiProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
}

pub struct AttnFaithfulGqaMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: Vec<EvalClaim<E>>,
    /// #19 fused: per head/group, a claim LIST (fp8-view points + the SGD
    /// point); the committed master opens at every point.
    pub master_q: Vec<Vec<EvalClaim<E>>>,
    pub master_o: Vec<Vec<EvalClaim<E>>>,
    pub master_k: Vec<Vec<EvalClaim<E>>>,
    pub master_v: Vec<Vec<EvalClaim<E>>>,
}

/// Prover for the faithful GQA master-weight attention SGD step.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_faithful_gqa_master_sgd_step_ext(
    wit: &AttnFaithfulGqaMasterSgdWitness<'_>,
    mw: &AttnFaithfulGqaMasterWeights<'_>,
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (AttnFaithfulGqaMasterSgdClaims, AttnFaithfulGqaMasterSgdProofExt) {
    let f = wit.wit;
    let bw = wit.bw;
    let (ns, nm, nd) = (f.n_s_vars, f.n_model_vars, f.n_dim_vars);
    let (nq, nkv) = (f.n_q_heads, f.n_kv_heads);
    let group = nq / nkv;
    let mf = mw.master_frac;
    let n1_op_mat = Matrix::new(f.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // 1. SGD splits.
    let (mut sgd_o, mut sgd_q, mut master_o_2, mut master_q_2, mut grad_wo, mut grad_wq) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (mo2, gwo, so) = prove_sgd_update_ext(&wit.grad_w_o[h], wit.lr, &wo_prime[h], transcript);
        let (mq2, gwq, sq) = prove_sgd_update_ext(&wit.grad_w_q[h], wit.lr, &wq_prime[h], transcript);
        sgd_o.push(so); sgd_q.push(sq); master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let (mut sgd_k, mut sgd_v, mut master_k_2, mut master_v_2, mut grad_wk, mut grad_wv) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (mk2, gwk, sk) = prove_sgd_update_ext(&wit.grad_w_k[g], wit.lr, &wk_prime[g], transcript);
        let (mv2, gwv, sv) = prove_sgd_update_ext(&wit.grad_w_v[g], wit.lr, &wv_prime[g], transcript);
        sgd_k.push(sk); sgd_v.push(sv); master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // 2. weight-grad matmuls (virtual). Operands: av_norm (Wo), n1_op (Wq/Wk/Wv).
    // `un` pays back the operand's `2^-s_a_n1` that the Q/K/V grad_W witnesses now
    // carry (T12): the matmul argument below proves the CODE contraction.
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, f.s_a_n1);
    let (mut av_claim, mut grad_out_1, mut n1op_wg_q, mut grad_q_pre_claim, mut bwd_o, mut bwd_q) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (avc, go1, bo) = prove_backward_matmul_ext(&wit.av_norm_t[h], wit.grad_out, ns, &grad_wo[h], transcript);
        let (n1c, gqp, bq) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_q_pre[h], ns, &un(&grad_wq[h]), transcript);
        av_claim.push(avc); grad_out_1.push(go1); n1op_wg_q.push(n1c); grad_q_pre_claim.push(gqp); bwd_o.push(bo); bwd_q.push(bq);
    }
    let (mut n1op_wg_k, mut grad_k_pre_claim, mut n1op_wg_v, mut grad_v_claim, mut bwd_k, mut bwd_v) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (n1kc, gkp, bk) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_k_pre[g], ns, &un(&grad_wk[g]), transcript);
        let (n1vc, gv, bv) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_v[g], ns, &un(&grad_wv[g]), transcript);
        n1op_wg_k.push(n1kc); grad_k_pre_claim.push(gkp); n1op_wg_v.push(n1vc); grad_v_claim.push(gv); bwd_k.push(bk); bwd_v.push(bv);
    }

    // 3. RoPE backward: grad_{Q,K}_pre → grad_{Q,K}_roped.
    let (mut grad_q_roped, mut q_rope_bwd) = (vec![], vec![]);
    for h in 0..nq {
        let (gqr, rp) = prove_attn_rope_backward_ext(&bw.grad_q_roped[h], &f.rope_c, &f.rope_s, &grad_q_pre_claim[h], transcript);
        grad_q_roped.push(gqr); q_rope_bwd.push(rp);
    }
    let (mut grad_k_roped, mut k_rope_bwd) = (vec![], vec![]);
    for g in 0..nkv {
        let (gkr, rp) = prove_attn_rope_backward_ext(&bw.grad_k_roped[g], &f.rope_c, &f.rope_s, &grad_k_pre_claim[g], transcript);
        grad_k_roped.push(gkr); k_rope_bwd.push(rp);
    }

    // 4. Diamond. Phase 1 (batched, #2): grad_Q_roped_h = grad_scores_h·K_g.
    let qk_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_scores[h], &bw.k[h / group], &grad_q_roped[h])).collect();
    let (qk_out, qk_q_batch) = prove_matmul_virtual_batch_ext(&qk_inst, transcript);
    let mut gs1 = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for (h, (gs1_h, kg_h)) in qk_out.into_iter().enumerate() {
        gs1.push(gs1_h);
        kg_from_h[h / group].push(kg_h);
    }
    // Phase 2a: grad_K_roped_g decomposition reveals → per-head contrib claims.
    // Reveals depend only on the witness (not on matmul output), so absorb them
    // all first (group order) then batch all the matmuls (#2).
    let mut kdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_roped[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&bw.grad_k_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                kdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_k_roped[g].value - sum
            };
            kd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 2b (batched, #2): grad_K_contrib_h = grad_scores_hᵀ·Q_h.
    let kd_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_scores_t[h], &bw.q[h], kd_contrib[h].as_ref().unwrap())).collect();
    let (kd_out, kdecomp_mm_batch) = prove_matmul_virtual_batch_ext(&kd_inst, transcript);
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (gst_h, q_h)) in kd_out.into_iter().enumerate() {
        gs2[h] = Some(transpose_claim(&gst_h, ns));
        q_anchor[h] = Some(q_h);
    }
    // Phase 3a: batch grad_scores; ·2^half; d-softmax → grad_P_h (per head).
    //
    // CLAIM-PLUMBING FUSION. The grad_scores batch used to sit INSIDE the
    // per-head loop, so it paid nq separate walks over a 2·ns-variable payload.
    // Both of its inputs — gs1 (Phase 1) and gs2 (Phase 2b) — are complete
    // before the loop starts, and the d-softmax that consumes the result feeds
    // nothing back into it, so the loop splits cleanly: ONE batched walk for all
    // nq heads, then the per-head d-softmax pass. Head h's claim pair is still
    // absorbed before ITS OWN α (one α per instance), so no claim is combined
    // under a challenge that preceded it.
    let mut dsoftmax = Vec::with_capacity(nq);
    let mut p1 = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut grad_p_all = Vec::with_capacity(nq);
    let gs_fs: Vec<&[B]> = (0..nq).map(|h| bw.grad_scores[h].evals.as_slice()).collect();
    let gs_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gs1[h].clone(), gs2[h].as_ref().unwrap().clone()]).collect();
    let gs_claims: Vec<&[EvalClaim<E>]> = gs_pairs.iter().map(|c| c.as_slice()).collect();
    let (gs_out, gs_batch) = prove_batch_n_multi_ext(&gs_fs, 2 * ns, &gs_claims, transcript);
    for h in 0..nq {
        let gs_scaled = EvalClaim {
            point: gs_out[h].point.clone(),
            value: gs_out[h].value * lift(pow2::<B>(f.half as i32)),
        };
        let (grad_p_h, p1_h, dsoft) = prove_dsoftmax_matrix_ext(&bw.p[h].evals, &bw.grad_p[h], ns, ns, &gs_scaled, transcript);
        dsoftmax.push(dsoft); p1.push(p1_h); grad_p_all.push(grad_p_h);
    }
    // Phase 3b (batched, #2): grad_P_h = grad_av_h·V_gᵀ.
    let av_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_av[h], &bw.v_t[h / group], &grad_p_all[h])).collect();
    let (av_out, av_p_batch) = prove_matmul_virtual_batch_ext(&av_inst, transcript);
    let mut gav1 = Vec::with_capacity(nq);
    for (h, (gav1_h, vgt_h)) in av_out.into_iter().enumerate() {
        vg_from_h[h / group].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h);
    }
    // Phase 4a: grad_V_g decomposition reveals → per-head contrib claims (#2).
    let mut vdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&bw.grad_v_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                vdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            vd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 4b (batched, #2): grad_V_contrib_h = P_hᵀ·grad_av_h.
    let vd_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.p_t[h], &bw.grad_av[h], vd_contrib[h].as_ref().unwrap())).collect();
    let (vd_out, vdecomp_mm_batch) = prove_matmul_virtual_batch_ext(&vd_inst, transcript);
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (pt_h, gav2_h)) in vd_out.into_iter().enumerate() {
        p2[h] = Some(transpose_claim(&pt_h, ns));
        gav2[h] = Some(gav2_h);
    }
    // Phase 5a: batch grad_av → gav_scaled (per head).
    //
    // CLAIM-PLUMBING FUSION: gav1 (Phase 3b) and gav2 (Phase 4b) are both
    // complete, and the loop body only rescales the result, so all nq heads
    // share ONE walk instead of nq.
    let mut gav_scaled_all = Vec::with_capacity(nq);
    let gav_fs: Vec<&[B]> = (0..nq).map(|h| bw.grad_av[h].evals.as_slice()).collect();
    let gav_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gav1[h].clone(), gav2[h].as_ref().unwrap().clone()]).collect();
    let gav_claims: Vec<&[EvalClaim<E>]> = gav_pairs.iter().map(|c| c.as_slice()).collect();
    let (gav_out, gav_batch) = prove_batch_n_multi_ext(&gav_fs, ns + nd, &gav_claims, transcript);
    for h in 0..nq {
        gav_scaled_all.push(EvalClaim {
            point: gav_out[h].point.clone(),
            value: gav_out[h].value * lift(pow2::<B>(mw.s_wo[h])),
        });
    }
    // Phase 5b (batched, #2): Wo_h backward (virtual, ·2^s_wo) → grad_out_h.
    let wo_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (wit.grad_out, &mw.wo_t_mat[h], &gav_scaled_all[h])).collect();
    let (wo_out, wo_bwd_batch) = prove_matmul_virtual_batch_ext(&wo_inst, transcript);
    let mut go_2 = Vec::with_capacity(nq);
    let mut wo_fp8_claim = Vec::with_capacity(nq);
    for (go2_h, wo_t_h) in wo_out {
        go_2.push(go2_h);
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
    }
    // Phase 5c (batched, #2): av_had (P·V) → grad_P3_h + V-grad contribution.
    let ah_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.p[h], &f.kv[h / group].v, &av_claim[h])).collect();
    let (ah_out, av_had_batch) = prove_matmul_virtual_batch_ext(&ah_inst, transcript);
    // Phase 5d: batch P_h (needs grad_P3_h from av_had).
    //
    // CLAIM-PLUMBING FUSION: THREE claims per head (p1 from d-softmax, p2 from
    // Phase 4b, p3 from av_had) over nq heads — nq `batch_n` walks collapse to
    // one RAGGED-capable batched-instances walk. Splitting the loop first
    // collects every head's p3 (and routes vg_from_h, which the batch does not
    // touch), then fuses.
    let mut p3_all = Vec::with_capacity(nq);
    for (h, (p3_h, vg_c)) in ah_out.into_iter().enumerate() {
        vg_from_h[h / group].push(vg_c);
        p3_all.push(p3_h);
    }
    let p_fs: Vec<&[B]> = (0..nq).map(|h| bw.p[h].evals.as_slice()).collect();
    let p_triples: Vec<[EvalClaim<E>; 3]> = (0..nq)
        .map(|h| [p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_all[h].clone()])
        .collect();
    let p_claims: Vec<&[EvalClaim<E>]> = p_triples.iter().map(|c| c.as_slice()).collect();
    let (p_anchor, p_batch) = prove_batch_n_multi_ext(&p_fs, 2 * ns, &p_claims, transcript);

    // 6. faithful forward closure (virtual weights). Per q-head: softmax-close P →
    // Q_p + Kᵀ_p; batch core-Q + Q_p; faithful Q path → n1_op#q.
    let mut all_n1op: Vec<EvalClaim<E>> = Vec::new();
    for c in n1op_wg_q.iter().chain(n1op_wg_k.iter()).chain(n1op_wg_v.iter()) { all_n1op.push(c.clone()); }
    let mut head_close: Vec<(AttnSoftmaxFwdCloseProofExt, CastProof<B, Fp8>, GenRopeProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt)> = Vec::with_capacity(nq);
    let mut wq_fp8_claim = Vec::with_capacity(nq);
    // CLAIM-PLUMBING FUSION (forward closure), pass 1: every head's softmax
    // close. It consumes only p_anchor[h] and emits (Q_p, Kᵀ_p); nothing here
    // depends on the Q batch, so the batch lifts out of the loop.
    let mut sm_closes = Vec::with_capacity(nq);
    let mut q_ps = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hw = &f.heads[h];
        let kvw = &f.kv[g];
        let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &f.tables);
        let sm_wit = AttnSoftmaxFwdCloseWitness {
            n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
            p_frac: ATTN_P_FRAC, scaled: &hw.scaled, q: &hw.q, kt: &kvw.kt,
        };
        let (q_p, kt_p, sm_close) = prove_attn_softmax_forward_close_ext(&sm_wit, &f.tables, &f.mask, f.half, &p_anchor[h], transcript);
        // Kᵀ_p joins this group's K claim list in the SAME head order as before.
        kg_from_h[g].push(transpose_claim(&kt_p, ns));
        q_ps.push(q_p);
        sm_closes.push(sm_close);
    }
    // Pass 2: ONE fused walk over all nq heads' (core-Q anchor, softmax-close Q_p).
    let q_fs: Vec<&[B]> = (0..nq).map(|h| f.heads[h].q.evals.as_slice()).collect();
    let q_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [q_anchor[h].as_ref().unwrap().clone(), q_ps[h].clone()]).collect();
    let q_claims: Vec<&[EvalClaim<E>]> = q_pairs.iter().map(|c| c.as_slice()).collect();
    let (q_all_v, q_batch) = prove_batch_n_multi_ext(&q_fs, ns + nd, &q_claims, transcript);
    // Pass 3: the per-head faithful Q path, on the fused claims.
    let mut sm_it = sm_closes.into_iter();
    for h in 0..nq {
        let hw = &f.heads[h];
        let sm_close = sm_it.next().unwrap();
        // Q path: Q = fp8(rope(fp8(n1_op·Wq))) → n1_op (virtual Wq).
        let (q_roped_claim, q_cast) = prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, f.rope_out_frac, &q_all_v[h], transcript);
        let (q_pre_claim, q_rope) = prove_gen_rope_chained_ext(&hw.q_pre, &f.rope_c, &f.rope_s, &q_roped_claim, transcript);
        let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(&hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript);
        let q_prod = unscale(q_pre_wide_claim, f.s_a_n1 + mw.s_wq[h]);
        let (n1_op_q, wqfp8, wq_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wq_fp8_mat[h], &q_prod, transcript);
        all_n1op.push(n1_op_q);
        wq_fp8_claim.push(wqfp8);
        head_close.push((sm_close, q_cast, q_rope, q_pre_cast, wq_matmul));
    }
    // Per kv-group: batch K_g contributions; faithful K path; faithful V path.
    //
    // CLAIM-PLUMBING FUSION: the K and V claim lists of EVERY group share the
    // arity ns+nd, so all 2·nkv of them fuse into one ragged batched walk
    // (order: [k-groups 0..nkv][v-groups 0..nkv]) instead of 2·nkv serial ones.
    let mut group_close: Vec<(CastProof<B, Fp8>, GenRopeProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt)> = Vec::with_capacity(nkv);
    let mut wk_fp8_claim = Vec::with_capacity(nkv);
    let mut wv_fp8_claim = Vec::with_capacity(nkv);
    let kv_fs: Vec<&[B]> = (0..nkv)
        .map(|g| f.kv[g].k.evals.as_slice())
        .chain((0..nkv).map(|g| f.kv[g].v.evals.as_slice()))
        .collect();
    let kv_claims: Vec<&[EvalClaim<E>]> = (0..nkv)
        .map(|g| kg_from_h[g].as_slice())
        .chain((0..nkv).map(|g| vg_from_h[g].as_slice()))
        .collect();
    let (kv_out, kv_batch) = prove_batch_n_multi_ext(&kv_fs, ns + nd, &kv_claims, transcript);
    for g in 0..nkv {
        let kvw = &f.kv[g];
        let (k_all, v_all) = (&kv_out[g], &kv_out[nkv + g]);
        // K path: K = fp8(rope(fp8(n1_op·Wk))) → n1_op (virtual Wk).
        let (k_roped_claim, k_cast) = prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, f.rope_out_frac, k_all, transcript);
        let (k_pre_claim, k_rope) = prove_gen_rope_chained_ext(&kvw.k_pre, &f.rope_c, &f.rope_s, &k_roped_claim, transcript);
        let (k_pre_wide_claim, k_pre_cast) = prove_chained_ext::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript);
        let k_prod = unscale(k_pre_wide_claim, f.s_a_n1 + mw.s_wk[g]);
        let (n1_op_k, wkfp8, wk_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wk_fp8_mat[g], &k_prod, transcript);
        // V path: V = fp8(n1_op·Wv) → n1_op (virtual Wv).
        let (v_wide_claim, v_cast) = prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, v_all, transcript);
        let v_prod = unscale(v_wide_claim, f.s_a_n1 + mw.s_wv[g]);
        let (n1_op_v, wvfp8, wv_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wv_fp8_mat[g], &v_prod, transcript);
        all_n1op.push(n1_op_k);
        all_n1op.push(n1_op_v);
        wk_fp8_claim.push(wkfp8);
        wv_fp8_claim.push(wvfp8);
        group_close.push((k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul));
    }
    // n1_op tail: batch → rescale → bf16 → rmsnorm → x.
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &all_n1op, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(&f.n1_bf16, f.s_a_n1, &f.n1_op_fp8, ns + nm, &n1_op_claim, transcript);
    let (wide_claim, n1_cast) = prove_chained_ext::<Bf16>(&f.n1_wide, &f.n1_bf16, ns + nm, f.frac_wide, &n1_claim, transcript);
    let (x_claim, rmsnorm) = prove_rmsnorm_matrix_chained_ext(&f.x_evals, &f.x_real, &f.rms, ns, &wide_claim, transcript);

    // grad_out anchor: batch weight-grad #1 + Wo-bwd #2.
    let mut go_all: Vec<EvalClaim<E>> = Vec::new();
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let (grad_out_claim, grad_out_batch) = prove_batch_n_ext(&wit.grad_out.evals, ns + nm, &go_all, transcript);

    // 7. FUSED master ties (#19): one reveal per weight; the fp8-view claim
    // converts by wide-MLE evaluation and the SGD-split claim joins — no
    // master batch sumchecks. Masters open at every claim point.
    let (mut master_q, mut master_o, mut cast_q_v, mut cast_o_v) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (mut mq, cq) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_q[h], &mw.wq_fp8[h], nm + nd, mf, &[wq_fp8_claim[h].clone()], transcript,
        );
        mq.push(master_q_2[h].clone());
        let (mut mo, co) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_o[h], &mw.wo_fp8[h], nd + nm, mf, &[wo_fp8_claim[h].clone()], transcript,
        );
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo); cast_q_v.push(cq); cast_o_v.push(co);
    }
    let (mut master_k, mut master_v, mut cast_k_v, mut cast_v_v) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (mut mk, ck) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_k[g], &mw.wk_fp8[g], nm + nd, mf, &[wk_fp8_claim[g].clone()], transcript,
        );
        mk.push(master_k_2[g].clone());
        let (mut mv, cv) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_v[g], &mw.wv_fp8[g], nm + nd, mf, &[wv_fp8_claim[g].clone()], transcript,
        );
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv); cast_k_v.push(ck); cast_v_v.push(cv);
    }

    // Assemble.
    let mut hc_it = head_close.into_iter();
    let heads: Vec<FaithfulGqaHeadProof> = (0..nq).map(|h| {
        let (sm_close, q_cast, q_rope, q_pre_cast, wq_matmul) = hc_it.next().unwrap();
        FaithfulGqaHeadProof {
            sgd_o: sgd_o[h].clone(), sgd_q: sgd_q[h].clone(), bwd_o: bwd_o[h].clone(), bwd_q: bwd_q[h].clone(),
            q_rope_bwd: q_rope_bwd[h].clone(), kdecomp_at: kdecomp_at[h],
            dsoftmax: dsoftmax[h].clone(),
            vdecomp_at: vdecomp_at[h],
            sm_close, q_cast, q_rope, q_pre_cast, wq_matmul, cast_q: cast_q_v[h].clone(), cast_o: cast_o_v[h].clone(),
        }
    }).collect();
    let mut gc_it = group_close.into_iter();
    let groups: Vec<FaithfulGqaGroupProof> = (0..nkv).map(|g| {
        let (k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul) = gc_it.next().unwrap();
        FaithfulGqaGroupProof {
            sgd_k: sgd_k[g].clone(), sgd_v: sgd_v[g].clone(), bwd_k: bwd_k[g].clone(), bwd_v: bwd_v[g].clone(),
            k_rope_bwd: k_rope_bwd[g].clone(), k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul,
            cast_k: cast_k_v[g].clone(), cast_v: cast_v_v[g].clone(),
        }
    }).collect();

    (
        AttnFaithfulGqaMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, master_q, master_o, master_k, master_v },
        AttnFaithfulGqaMasterSgdProofExt {
            heads, groups, qk_q_batch, kdecomp_mm_batch, av_p_batch, vdecomp_mm_batch, wo_bwd_batch, av_had_batch,
            gs_batch, gav_batch, p_batch, q_batch, kv_batch,
            grad_out_batch, n1_op_batch, rescale, n1_cast, rmsnorm,
        },
    )
}

pub struct AttnFaithfulGqaMasterSgdVerify<'a> {
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub s_a_n1: i32,
    pub s_wq: &'a [i32],
    pub s_wo: &'a [i32],
    pub s_wk: &'a [i32],
    pub s_wv: &'a [i32],
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub frac_wide: u32,
    pub qk_proj_frac_q: &'a [u32],
    pub qk_proj_frac_k: &'a [u32],
    pub v_proj_frac: &'a [u32],
    /// **The rotation, DECLARED not SUPPLIED.** See [`derive_rope`].
    pub rope_cfg: &'a RopeConfig,
    pub sum_exp_int: &'a [Vec<u128>], // per q-head
    pub sum_exp_field: &'a [Vec<B>],
}

/// Verifier for `prove_attn_faithful_gqa_master_sgd_step_ext`.
pub fn verify_attn_faithful_gqa_master_sgd_step_ext(
    vp: &AttnFaithfulGqaMasterSgdVerify<'_>,
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnFaithfulGqaMasterSgdProofExt,
) -> Option<AttnFaithfulGqaMasterSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    let (nq, nkv) = (vp.n_q_heads, vp.n_kv_heads);
    // THE PREAMBLE (see `stark::layer_ext`), on the GQA TRAINING twin. This struct
    // carries a weight scale PER HEAD, which is what `projection_fracs_ok`'s
    // indexed `s_w` is for.
    {
        use crate::stark::layer_ext::{norm_rows_ok, projection_fracs_ok};
        if nkv == 0
            || nq % nkv != 0
            || vp.qk_proj_frac_q.len() != nq
            || vp.s_wq.len() != nq
            || vp.s_wo.len() != nq
            || vp.sum_exp_int.len() != nq
            || vp.sum_exp_field.len() != nq
            || vp.qk_proj_frac_k.len() != nkv
            || vp.v_proj_frac.len() != nkv
            || vp.s_wk.len() != nkv
            || vp.s_wv.len() != nkv
            || !norm_rows_ok(&vp.rms, vp.frac_wide, vp.n_model_vars, None)
            || !projection_fracs_ok(vp.qk_proj_frac_q, vp.s_a_n1, |h| vp.s_wq[h])
            || !projection_fracs_ok(vp.qk_proj_frac_k, vp.s_a_n1, |g| vp.s_wk[g])
            || !projection_fracs_ok(vp.v_proj_frac, vp.s_a_n1, |g| vp.s_wv[g])
        {
            return None;
        }
    }
    let tables = wide_exp_tables_for(vp.n_dim_vars);
    let rope = derive_rope(vp.rope_cfg, vp.n_s_vars, vp.n_dim_vars)?;
    let group = nq / nkv;
    let mf = vp.master_frac;
    if proof.heads.len() != nq || proof.groups.len() != nkv {
        return None;
    }
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // 1. SGD splits.
    let (mut master_o_2, mut master_q_2, mut grad_wo, mut grad_wq) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (mo2, gwo) = verify_sgd_update_ext(vp.lr, &wo_prime[h], transcript, &proof.heads[h].sgd_o);
        let (mq2, gwq) = verify_sgd_update_ext(vp.lr, &wq_prime[h], transcript, &proof.heads[h].sgd_q);
        master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let (mut master_k_2, mut master_v_2, mut grad_wk, mut grad_wv) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (mk2, gwk) = verify_sgd_update_ext(vp.lr, &wk_prime[g], transcript, &proof.groups[g].sgd_k);
        let (mv2, gwv) = verify_sgd_update_ext(vp.lr, &wv_prime[g], transcript, &proof.groups[g].sgd_v);
        master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // 2. weight-grad matmuls.
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, vp.s_a_n1);
    let (mut av_claim, mut grad_out_1, mut n1op_wg_q, mut grad_q_pre_claim) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (avc, go1) = verify_backward_matmul_ext(nd, ns, nm, &grad_wo[h], transcript, &proof.heads[h].bwd_o)?;
        let (n1c, gqp) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wq[h]), transcript, &proof.heads[h].bwd_q)?;
        av_claim.push(avc); grad_out_1.push(go1); n1op_wg_q.push(n1c); grad_q_pre_claim.push(gqp);
    }
    let (mut n1op_wg_k, mut grad_k_pre_claim, mut n1op_wg_v, mut grad_v_claim) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (n1kc, gkp) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wk[g]), transcript, &proof.groups[g].bwd_k)?;
        let (n1vc, gv) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wv[g]), transcript, &proof.groups[g].bwd_v)?;
        n1op_wg_k.push(n1kc); grad_k_pre_claim.push(gkp); n1op_wg_v.push(n1vc); grad_v_claim.push(gv);
    }

    // 3. RoPE backward.
    let mut grad_q_roped = vec![];
    for h in 0..nq { grad_q_roped.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_q_pre_claim[h], transcript, &proof.heads[h].q_rope_bwd)?); }
    let mut grad_k_roped = vec![];
    for g in 0..nkv { grad_k_roped.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_k_pre_claim[g], transcript, &proof.groups[g].k_rope_bwd)?); }

    // 4. Diamond phase 1 (batched, #2).
    let qk_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &grad_q_roped, transcript, &proof.qk_q_batch)?;
    let mut gs1 = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for (h, (gs1_h, kg_h)) in qk_out.into_iter().enumerate() {
        gs1.push(gs1_h);
        kg_from_h[h / group].push(kg_h);
    }
    // Phase 2a: decomposition reveals → per-head contrib claims (#2).
    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_roped[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].kdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_k_roped[g].value - sum
            };
            kd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 2b (batched, #2).
    let kd_cin: Vec<EvalClaim<E>> = (0..nq).map(|h| kd_contrib[h].clone().unwrap()).collect();
    let kd_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &kd_cin, transcript, &proof.kdecomp_mm_batch)?;
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (gst_h, q_h)) in kd_out.into_iter().enumerate() {
        gs2[h] = Some(transpose_claim(&gst_h, ns));
        q_anchor[h] = Some(q_h);
    }
    // Phase 3a — mirrors the prover's FUSED claim plumbing: ONE batched walk
    // over all nq heads' (gs1, gs2) pairs, THEN the per-head d-softmax pass.
    let mut p1 = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut grad_p_all = Vec::with_capacity(nq);
    let gs_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gs1[h].clone(), gs2[h].as_ref().unwrap().clone()]).collect();
    let gs_claims: Vec<&[EvalClaim<E>]> = gs_pairs.iter().map(|c| c.as_slice()).collect();
    let gs_out = verify_batch_n_multi_ext(2 * ns, &gs_claims, transcript, &proof.gs_batch)?;
    for h in 0..nq {
        let gs_scaled = EvalClaim {
            point: gs_out[h].point.clone(),
            value: gs_out[h].value * lift(pow2::<B>(half_spec(nd) as i32)),
        };
        let (grad_p_h, p1_h) = verify_dsoftmax_matrix_ext(ns, ns, &gs_scaled, transcript, &proof.heads[h].dsoftmax)?;
        p1.push(p1_h); grad_p_all.push(grad_p_h);
    }
    // Phase 3b (batched, #2).
    let av_out = verify_matmul_virtual_batch_ext(&vec![(ns, nd, ns); nq], &grad_p_all, transcript, &proof.av_p_batch)?;
    let mut gav1 = Vec::with_capacity(nq);
    for (h, (gav1_h, vgt_h)) in av_out.into_iter().enumerate() {
        vg_from_h[h / group].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h);
    }
    // Phase 4.
    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].vdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            vd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 4b (batched, #2).
    let vd_cin: Vec<EvalClaim<E>> = (0..nq).map(|h| vd_contrib[h].clone().unwrap()).collect();
    let vd_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &vd_cin, transcript, &proof.vdecomp_mm_batch)?;
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (pt_h, gav2_h)) in vd_out.into_iter().enumerate() {
        p2[h] = Some(transpose_claim(&pt_h, ns));
        gav2[h] = Some(gav2_h);
    }
    // Phase 5a — mirrors the prover's FUSED claim plumbing: ONE batched walk.
    let mut gav_scaled_all = Vec::with_capacity(nq);
    let gav_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gav1[h].clone(), gav2[h].as_ref().unwrap().clone()]).collect();
    let gav_claims: Vec<&[EvalClaim<E>]> = gav_pairs.iter().map(|c| c.as_slice()).collect();
    let gav_out = verify_batch_n_multi_ext(ns + nd, &gav_claims, transcript, &proof.gav_batch)?;
    for h in 0..nq {
        gav_scaled_all.push(EvalClaim {
            point: gav_out[h].point.clone(),
            value: gav_out[h].value * lift(pow2::<B>(vp.s_wo[h])),
        });
    }
    // Phase 5b (batched, #2): Wo_h backward.
    let wo_out = verify_matmul_virtual_batch_ext(&vec![(ns, nm, nd); nq], &gav_scaled_all, transcript, &proof.wo_bwd_batch)?;
    let mut go_2 = Vec::with_capacity(nq);
    let mut wo_fp8_claim = Vec::with_capacity(nq);
    for (go2_h, wo_t_h) in wo_out {
        go_2.push(go2_h);
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
    }
    // Phase 5c (batched, #2): av_had (P·V).
    let ah_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &av_claim, transcript, &proof.av_had_batch)?;
    // Phase 5d — mirrors the prover's FUSED claim plumbing: collect every head's
    // p3 (routing vg_from_h, which the batch does not touch), then ONE walk.
    let mut p3_all = Vec::with_capacity(nq);
    for (h, (p3_h, vg_c)) in ah_out.into_iter().enumerate() {
        vg_from_h[h / group].push(vg_c);
        p3_all.push(p3_h);
    }
    let p_triples: Vec<[EvalClaim<E>; 3]> = (0..nq)
        .map(|h| [p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_all[h].clone()])
        .collect();
    let p_claims: Vec<&[EvalClaim<E>]> = p_triples.iter().map(|c| c.as_slice()).collect();
    let p_anchor = verify_batch_n_multi_ext(2 * ns, &p_claims, transcript, &proof.p_batch)?;

    // 6. faithful closure.
    let mut all_n1op: Vec<EvalClaim<E>> = Vec::new();
    for c in n1op_wg_q.iter().chain(n1op_wg_k.iter()).chain(n1op_wg_v.iter()) { all_n1op.push(c.clone()); }
    let mut wq_fp8_claim = Vec::with_capacity(nq);
    // Mirrors the prover's THREE-pass closure: every head's softmax close, then
    // ONE fused Q walk, then the per-head Q path.
    let mut q_ps = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hp = &proof.heads[h];
        let (q_p, kt_p) = verify_attn_softmax_forward_close_ext(
            ns, nd, &tables, half_spec(nd), ATTN_P_FRAC, &p_anchor[h], transcript, &hp.sm_close,
        )?;
        kg_from_h[g].push(transpose_claim(&kt_p, ns));
        q_ps.push(q_p);
    }
    let q_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [q_anchor[h].as_ref().unwrap().clone(), q_ps[h].clone()]).collect();
    let q_claims: Vec<&[EvalClaim<E>]> = q_pairs.iter().map(|c| c.as_slice()).collect();
    let q_all_v = verify_batch_n_multi_ext(ns + nd, &q_claims, transcript, &proof.q_batch)?;
    for h in 0..nq {
        let hp = &proof.heads[h];
        let q_roped_claim = verify_chained_ext::<Fp8>(&q_all_v[h], ns + nd, rope.out_frac, transcript, &hp.q_cast).ok()?;
        let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &hp.q_rope)?;
        let q_pre_wide_claim = verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, vp.qk_proj_frac_q[h], transcript, &hp.q_pre_cast).ok()?;
        let q_prod = unscale(q_pre_wide_claim, vp.s_a_n1 + vp.s_wq[h]);
        let (n1_op_q, wqfp8) = verify_matmul_virtual_ext(ns, nm, nd, &q_prod, transcript, &hp.wq_matmul)?;
        all_n1op.push(n1_op_q);
        wq_fp8_claim.push(wqfp8);
    }
    let mut wk_fp8_claim = Vec::with_capacity(nkv);
    let mut wv_fp8_claim = Vec::with_capacity(nkv);
    // Mirrors the prover's fused K/V plumbing: all 2·nkv claim lists in ONE
    // ragged walk, ordered [k-groups][v-groups].
    let kv_claims: Vec<&[EvalClaim<E>]> = (0..nkv)
        .map(|g| kg_from_h[g].as_slice())
        .chain((0..nkv).map(|g| vg_from_h[g].as_slice()))
        .collect();
    let kv_out = verify_batch_n_multi_ext(ns + nd, &kv_claims, transcript, &proof.kv_batch)?;
    for g in 0..nkv {
        let gp = &proof.groups[g];
        let (k_all, v_all) = (&kv_out[g], &kv_out[nkv + g]);
        let k_roped_claim = verify_chained_ext::<Fp8>(k_all, ns + nd, rope.out_frac, transcript, &gp.k_cast).ok()?;
        let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &gp.k_rope)?;
        let k_pre_wide_claim = verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, vp.qk_proj_frac_k[g], transcript, &gp.k_pre_cast).ok()?;
        let k_prod = unscale(k_pre_wide_claim, vp.s_a_n1 + vp.s_wk[g]);
        let (n1_op_k, wkfp8) = verify_matmul_virtual_ext(ns, nm, nd, &k_prod, transcript, &gp.wk_matmul)?;
        let v_wide_claim = verify_chained_ext::<Fp8>(&v_all, ns + nd, vp.v_proj_frac[g], transcript, &gp.v_cast).ok()?;
        let v_prod = unscale(v_wide_claim, vp.s_a_n1 + vp.s_wv[g]);
        let (n1_op_v, wvfp8) = verify_matmul_virtual_ext(ns, nm, nd, &v_prod, transcript, &gp.wv_matmul)?;
        all_n1op.push(n1_op_k);
        all_n1op.push(n1_op_v);
        wk_fp8_claim.push(wkfp8);
        wv_fp8_claim.push(wvfp8);
    }
    let n1_op_claim = verify_batch_n_ext(ns + nm, &all_n1op, transcript, &proof.n1_op_batch)?;
    // A2 (soundness): the operand cast's exponent must be the PUBLIC `s_a_n1`
    // this verifier already spends in the `s_a_n1 + w.s` unscale sums. Taken
    // from the proof it is free, and a prover shifting it by `k` (with the
    // weight scales — fixed public model data in deployment — absorbing `-k`)
    // produces identical claim arithmetic, i.e. a free `2^(s'-s)` factor on the
    // activation entering Q/K/V. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n1_op_claim, ns + nm, vp.s_a_n1, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, vp.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;

    let mut go_all: Vec<EvalClaim<E>> = Vec::new();
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let grad_out_claim = verify_batch_n_ext(ns + nm, &go_all, transcript, &proof.grad_out_batch)?;

    // 7. FUSED master ties (#19): mirror the prover — verify the reveal once
    // per weight, convert each fp8-view claim, join the SGD-split claim.
    let (mut master_q, mut master_o) = (vec![], vec![]);
    for h in 0..nq {
        let hp = &proof.heads[h];
        let mut mq = crate::cast::verify_chained_multi_ext::<Fp8>(&[wq_fp8_claim[h].clone()], nm + nd, mf, transcript, &hp.cast_q).ok()?;
        mq.push(master_q_2[h].clone());
        let mut mo = crate::cast::verify_chained_multi_ext::<Fp8>(&[wo_fp8_claim[h].clone()], nd + nm, mf, transcript, &hp.cast_o).ok()?;
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo);
    }
    let (mut master_k, mut master_v) = (vec![], vec![]);
    for g in 0..nkv {
        let gp = &proof.groups[g];
        let mut mk = crate::cast::verify_chained_multi_ext::<Fp8>(&[wk_fp8_claim[g].clone()], nm + nd, mf, transcript, &gp.cast_k).ok()?;
        mk.push(master_k_2[g].clone());
        let mut mv = crate::cast::verify_chained_multi_ext::<Fp8>(&[wv_fp8_claim[g].clone()], nm + nd, mf, transcript, &gp.cast_v).ok()?;
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv);
    }

    Some(AttnFaithfulGqaMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, master_q, master_o, master_k, master_v })
}

// ===========================================================================
// FAITHFUL **GQA** attention BLOCK-BACKWARD-SGD unit (task #11). The grad_x-DRIVEN
// analog of `prove_attn_faithful_gqa_master_sgd_step_ext`: it takes the incoming
// grad_x claim (the block's output-side gradient, post-residual), runs the drms
// TOP to split it across the projection legs, and — like the clean single-head
// `prove_attn_bwd_sgd_ext` — RECONCILES each leg's projection-backward claim with
// its weight-grad claim, so grad_Q_pre / grad_K_pre / grad_V are each pinned by
// BOTH the incoming grad_x (proj) and the emitted weight gradient. It PRODUCES
// grad_out (chains up the residual to the next block) + x + per-head P + every
// per-head/group master (commit-nothing weight side). This is the drop-in spine
// unit: the full-model backward chains grad_x through it while it emits masters.
//
// = faithful GQA master SGD skeleton + grad_x TOP (mirrors
// `prove_attn_proj_backward_gqa_ext` but with per-head/group VIRTUAL matmuls,
// since the masters are committed per head/group and the fp8 operands open through
// the forward closure) + reconciliation batches on grad_q_pre / grad_k_pre / grad_v
// and on the w*_fp8 opens (proj + fwd) + x (drms + fwd). Wo has no proj leg (the
// output projection's backward lives in the diamond), so its master tie is
// unchanged. group=1 (MHA) is the degenerate no-reveal case.
// ===========================================================================

/// Per q-head fp8-VIEW weight claims one sequence's backward chain produces: the
/// forward-closure Wq view + the projection-backward Wq view (both tie to the Wq
/// master), and the diamond Wo view (Wo has no projection leg). In a BATCH these
/// accumulate across sequences into the shared per-head master cast.
#[derive(Clone)]
pub struct FaithfulGqaHeadViews {
    pub wq_fwd: EvalClaim<E>,
    pub wq_proj: EvalClaim<E>,
    pub wo: EvalClaim<E>,
}

/// Per kv-group fp8-view weight claims (fwd + proj for both Wk and Wv).
#[derive(Clone)]
pub struct FaithfulGqaGroupViews {
    pub wk_fwd: EvalClaim<E>,
    pub wk_proj: EvalClaim<E>,
    pub wv_fwd: EvalClaim<E>,
    pub wv_proj: EvalClaim<E>,
}

/// Per q-head (activation-side) proof pieces of the GQA backward chain —
/// [`FaithfulGqaHeadProof`] MINUS the shared SGD update (`sgd_o`/`sgd_q`) and
/// master casts (`cast_q`/`cast_o`), which are lifted to the block/batch level.
pub struct FaithfulGqaHeadChainProof {
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub q_rope_bwd: GenRopeProofExt,
    pub kdecomp_at: Option<E>,
    pub dsoftmax: DsoftmaxProofExt,
    pub vdecomp_at: Option<E>,
    // CLAIM-PLUMBING FUSION: `gs_batch`, `gav_batch`, `p_batch` and `q_batch`
    // were per-head walks and now live on the container as ONE batched walk each.
    pub sm_close: AttnSoftmaxFwdCloseProofExt,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: MatmulVirtualProofExt,
}

/// Per kv-group (activation-side) chain pieces — [`FaithfulGqaGroupProof`] MINUS
/// the shared SGD update (`sgd_k`/`sgd_v`) and master casts (`cast_k`/`cast_v`).
pub struct FaithfulGqaGroupChainProof {
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub k_rope_bwd: GenRopeProofExt,
    // CLAIM-PLUMBING FUSION: `k_batch`/`v_batch` were per-group walks and now
    // share ONE container-level `kv_batch` across all 2·nkv claim lists.
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: MatmulVirtualProofExt,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: MatmulVirtualProofExt,
}

/// Claims returned by one sequence's GQA backward chain: (x, grad_out) + per-head
/// P anchors + the per-head/group fp8-VIEW claims (which the caller ties to the
/// committed masters via ONE cast per weight). This is the per-sequence body that
/// REPEATS B times in a data-parallel batch.
pub struct AttnFaithfulGqaChainClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: Vec<EvalClaim<E>>,
    pub head_views: Vec<FaithfulGqaHeadViews>,
    pub group_views: Vec<FaithfulGqaGroupViews>,
}

/// The per-sequence (activation-side) GQA backward chain proof — everything EXCEPT
/// the shared SGD updates and master casts, which are lifted to the block/batch
/// level. In a data-parallel batch this repeats B times.
pub struct AttnFaithfulGqaBwdChainProofExt {
    pub heads: Vec<FaithfulGqaHeadChainProof>,
    pub groups: Vec<FaithfulGqaGroupChainProof>,
    pub qk_q_batch: MatmulVirtualBatchProofExt,      // Phase-1 diamond, nq batched (#2)
    pub kdecomp_mm_batch: MatmulVirtualBatchProofExt, // Phase-2 diamond, nq batched (#2)
    pub av_p_batch: MatmulVirtualBatchProofExt,      // Phase-3 diamond, nq batched (#2)
    pub vdecomp_mm_batch: MatmulVirtualBatchProofExt, // Phase-4 diamond, nq batched (#2)
    pub wo_bwd_batch: MatmulVirtualBatchProofExt,    // Phase-5 diamond, nq batched (#2)
    pub av_had_batch: MatmulVirtualBatchProofExt,    // Phase-5 diamond, nq batched (#2)
    /// CLAIM-PLUMBING FUSION — three formerly PER-HEAD claim-batch walks, now
    /// one batched-instances walk each over all nq heads. At the L=16 / nq=32
    /// headline these three lines alone remove ~1.5 k of the 3670 walks
    /// COST_MODEL.md §9.2 charges to `bkt.claimbatch`.
    pub gs_batch: BatchNMultiProofExt,  // Phase 3a: grad_scores, 2 claims/head
    pub gav_batch: BatchNMultiProofExt, // Phase 5a: grad_av,     2 claims/head
    pub p_batch: BatchNMultiProofExt,   // Phase 5d: P,           3 claims/head
    pub q_batch: BatchNMultiProofExt,   // closure: Q, 2 claims/head (nq instances)
    /// Forward closure K/V: all 2·nkv per-group claim lists in one ragged walk,
    /// ordered [k-groups 0..nkv][v-groups 0..nkv].
    pub kv_batch: BatchNMultiProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleChainedDischarge<Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    // grad_x TOP + reconciliation
    pub drms: DrmsNormMatrixProofExt,
    pub gn_q_at: Vec<E>,
    pub gn_k_at: Vec<E>,
    pub gn_v_at: Vec<E>, // nkv - 1 (last V leg inferred as grad_normed − Σ)
    pub mm_q_proj: MatmulVirtualBatchProofExt, // nq instances, one batched sum-check (#2)
    pub mm_k_proj: MatmulVirtualBatchProofExt, // nkv
    pub mm_v_proj: MatmulVirtualBatchProofExt, // nkv
    /// grad_{q_pre,k_pre,v} reconcile — all nq+2·nkv heads/groups fused into ONE
    /// batched-two sum-check walk (#5) instead of nq+2·nkv serial ones. Order:
    /// [q-heads 0..nq][k-groups 0..nkv][v-groups 0..nkv].
    pub recon_batch: BatchTwoMultiProofExt,
    pub x_batch: BatchTwoProofExt,             // x open: drms + fwd
}

pub struct AttnFaithfulGqaBwdSgdProofExt {
    // Shared (weight-side) — paid once per block regardless of batch size.
    pub sgd_o: Vec<SgdUpdateProofExt>, // per q-head
    pub sgd_q: Vec<SgdUpdateProofExt>, // per q-head
    pub sgd_k: Vec<SgdUpdateProofExt>, // per kv-group
    pub sgd_v: Vec<SgdUpdateProofExt>, // per kv-group
    pub cast_q: Vec<CastProof<B, Fp8>>, // per q-head
    pub cast_o: Vec<CastProof<B, Fp8>>, // per q-head
    pub cast_k: Vec<CastProof<B, Fp8>>, // per kv-group
    pub cast_v: Vec<CastProof<B, Fp8>>, // per kv-group
    // Per-sequence (activation-side) chain.
    pub chain: AttnFaithfulGqaBwdChainProofExt,
}

/// The per-sequence (activation-side) GQA backward chain: consumes this
/// sequence's incoming grad_x claim + the per-head/group grad_W claims (from the
/// shared SGD split), and returns (x, grad_out) + per-head P anchors + the
/// per-head/group fp8-VIEW weight claims (which the caller ties to the committed
/// masters via ONE cast per weight) + the per-sequence proof pieces. This is the
/// body that REPEATS per sequence in a data-parallel batch; the SGD updates and
/// master casts are lifted OUT (shared once across the batch).
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_faithful_gqa_bwd_chain_ext(
    wit: &AttnFaithfulGqaMasterSgdWitness<'_>,
    mw: &AttnFaithfulGqaMasterWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    grad_wo: &[EvalClaim<E>], // per q-head (from the SGD split)
    grad_wq: &[EvalClaim<E>], // per q-head
    grad_wk: &[EvalClaim<E>], // per kv-group
    grad_wv: &[EvalClaim<E>], // per kv-group
    transcript: &mut Transcript,
) -> (AttnFaithfulGqaChainClaims, AttnFaithfulGqaBwdChainProofExt) {
    let f = wit.wit;
    let bw = wit.bw;
    let (ns, nm, nd) = (f.n_s_vars, f.n_model_vars, f.n_dim_vars);
    let (nq, nkv) = (f.n_q_heads, f.n_kv_heads);
    let group = nq / nkv;
    let n1_op_mat = Matrix::new(f.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), ns, nm);
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);
    // Transposed fp8 weight matrices (d×dm) for the VIRTUAL projection backward.
    let wqt: Vec<Matrix<B>> =
        (0..nq).map(|h| Matrix::new(crate::transpose::transpose_evals(&mw.wq_fp8_mat[h].evals, nm, nd), nd, nm)).collect();
    let wkt: Vec<Matrix<B>> =
        (0..nkv).map(|g| Matrix::new(crate::transpose::transpose_evals(&mw.wk_fp8_mat[g].evals, nm, nd), nd, nm)).collect();
    let wvt: Vec<Matrix<B>> =
        (0..nkv).map(|g| Matrix::new(crate::transpose::transpose_evals(&mw.wv_fp8_mat[g].evals, nm, nd), nd, nm)).collect();

    // TOP: grad_x → drms → grad_normed + x#drms; reveal each leg's grad_normed(ρ)
    // (Q/K per head/group, V for nkv−1 groups, last V = grad_normed − Σ); per-leg
    // VIRTUAL projection backward → grad_{q_pre,k_pre,v}#proj + w*_fp8#proj.
    let (grad_normed_claim, x_drms, drms) =
        prove_drmsnorm_matrix_chained_ext(&bw.grad_normed, &f.x_evals, &f.x_real, &f.rms, ns, grad_x_claim, transcript);
    let rho = grad_normed_claim.point.clone();
    let up = |at: E, s: i32| EvalClaim { point: rho.clone(), value: at * lift(pow2::<B>(s)) };
    let mut sum = crate::goldilocks::lift(B::from(0u64));
    let mut reveal = |v: &[B], t: &mut Transcript| -> E {
        let at = eval_base_at_ext(v, &rho);
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&at));
        at
    };
    let gn_q_at: Vec<E> = (0..nq).map(|h| { let a = reveal(&bw.grad_normed_q[h], transcript); sum += a; a }).collect();
    let gn_k_at: Vec<E> = (0..nkv).map(|g| { let a = reveal(&bw.grad_normed_k[g], transcript); sum += a; a }).collect();
    let gn_v_at: Vec<E> = (0..nkv - 1).map(|g| { let a = reveal(&bw.grad_normed_v[g], transcript); sum += a; a }).collect();
    let last_v_at = grad_normed_claim.value - sum;
    // Per-leg virtual projection backward, RLC-batched over the group (#2): the
    // nq Q legs (resp. nkv K, nkv V) share the contraction arity nd, so their
    // per-head sum-checks fold into ONE batched sum-check per group instead of
    // nq/nkv serial transcript walks.
    let up_q: Vec<EvalClaim<E>> = (0..nq).map(|h| up(gn_q_at[h], mw.s_wq[h])).collect();
    let q_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> = (0..nq).map(|h| (&bw.grad_q_pre[h], &wqt[h], &up_q[h])).collect();
    let (q_claims, mm_q_proj) = prove_matmul_virtual_batch_ext(&q_inst, transcript);
    let (mut gqp_proj, mut wq_fp8_proj) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for (gqp, wqt_c) in &q_claims {
        gqp_proj.push(gqp.clone());
        wq_fp8_proj.push(transpose_claim(wqt_c, nm));
    }
    let up_k: Vec<EvalClaim<E>> = (0..nkv).map(|g| up(gn_k_at[g], mw.s_wk[g])).collect();
    let k_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> = (0..nkv).map(|g| (&bw.grad_k_pre[g], &wkt[g], &up_k[g])).collect();
    let (k_claims, mm_k_proj) = prove_matmul_virtual_batch_ext(&k_inst, transcript);
    let (mut gkp_proj, mut wk_fp8_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for (gkp, wkt_c) in &k_claims {
        gkp_proj.push(gkp.clone());
        wk_fp8_proj.push(transpose_claim(wkt_c, nm));
    }
    let up_v: Vec<EvalClaim<E>> =
        (0..nkv).map(|g| { let leg = if g < nkv - 1 { gn_v_at[g] } else { last_v_at }; up(leg, mw.s_wv[g]) }).collect();
    let v_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> = (0..nkv).map(|g| (&bw.grad_v[g], &wvt[g], &up_v[g])).collect();
    let (v_claims, mm_v_proj) = prove_matmul_virtual_batch_ext(&v_inst, transcript);
    let (mut gv_proj, mut wv_fp8_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for (gv, wvt_c) in &v_claims {
        gv_proj.push(gv.clone());
        wv_fp8_proj.push(transpose_claim(wvt_c, nm));
    }

    // 2. weight-grad matmuls (virtual). Operands: av_norm (Wo), n1_op (Wq/Wk/Wv).
    // Consumes the per-head/group grad_W claims from the SHARED SGD split (passed in).
    // `un` pays back the operand's `2^-s_a_n1` that the Q/K/V grad_W witnesses now
    // carry (T12): the matmul argument below proves the CODE contraction.
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, f.s_a_n1);
    let (mut av_claim, mut grad_out_1, mut n1op_wg_q, mut grad_q_pre_claim, mut bwd_o, mut bwd_q) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (avc, go1, bo) = prove_backward_matmul_ext(&wit.av_norm_t[h], wit.grad_out, ns, &grad_wo[h], transcript);
        let (n1c, gqp, bq) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_q_pre[h], ns, &un(&grad_wq[h]), transcript);
        av_claim.push(avc); grad_out_1.push(go1); n1op_wg_q.push(n1c); grad_q_pre_claim.push(gqp); bwd_o.push(bo); bwd_q.push(bq);
    }
    let (mut n1op_wg_k, mut grad_k_pre_claim, mut n1op_wg_v, mut grad_v_claim, mut bwd_k, mut bwd_v) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (n1kc, gkp, bk) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_k_pre[g], ns, &un(&grad_wk[g]), transcript);
        let (n1vc, gv, bv) = prove_backward_matmul_ext(wit.n1_op_t, &bw.grad_v[g], ns, &un(&grad_wv[g]), transcript);
        n1op_wg_k.push(n1kc); grad_k_pre_claim.push(gkp); n1op_wg_v.push(n1vc); grad_v_claim.push(gv); bwd_k.push(bk); bwd_v.push(bv);
    }

    // 2b. RECONCILE: grad_{q_pre,k_pre,v} = batch(weight-grad #1, proj #2). All
    // nq+2·nkv heads/groups fused into ONE batched-two sum-check walk (#5): they
    // share the contraction arity ns+nd, so instead of nq+2·nkv serial transcript
    // walks (the per-walk overhead that dominates batch_two at short seq) they
    // collapse to one. Order: [q-heads][k-groups][v-groups].
    let recon_fs: Vec<&[B]> = (0..nq)
        .map(|h| bw.grad_q_pre[h].evals.as_slice())
        .chain((0..nkv).map(|g| bw.grad_k_pre[g].evals.as_slice()))
        .chain((0..nkv).map(|g| bw.grad_v[g].evals.as_slice()))
        .collect();
    let recon_claims: Vec<((&[E], E), (&[E], E))> = (0..nq)
        .map(|h| ((grad_q_pre_claim[h].point.as_slice(), grad_q_pre_claim[h].value), (gqp_proj[h].point.as_slice(), gqp_proj[h].value)))
        .chain((0..nkv).map(|g| ((grad_k_pre_claim[g].point.as_slice(), grad_k_pre_claim[g].value), (gkp_proj[g].point.as_slice(), gkp_proj[g].value))))
        .chain((0..nkv).map(|g| ((grad_v_claim[g].point.as_slice(), grad_v_claim[g].value), (gv_proj[g].point.as_slice(), gv_proj[g].value))))
        .collect();
    let (recon_out, recon_batch) = prove_batch_two_multi_ext(&recon_fs, ns + nd, &recon_claims, transcript);
    drop(recon_claims);
    for h in 0..nq {
        grad_q_pre_claim[h] = recon_out[h].clone();
    }
    for g in 0..nkv {
        grad_k_pre_claim[g] = recon_out[nq + g].clone();
        grad_v_claim[g] = recon_out[nq + nkv + g].clone();
    }

    // 3. RoPE backward on the RECONCILED grad_{Q,K}_pre → grad_{Q,K}_roped.
    let (mut grad_q_roped, mut q_rope_bwd) = (vec![], vec![]);
    for h in 0..nq {
        let (gqr, rp) = prove_attn_rope_backward_ext(&bw.grad_q_roped[h], &f.rope_c, &f.rope_s, &grad_q_pre_claim[h], transcript);
        grad_q_roped.push(gqr); q_rope_bwd.push(rp);
    }
    let (mut grad_k_roped, mut k_rope_bwd) = (vec![], vec![]);
    for g in 0..nkv {
        let (gkr, rp) = prove_attn_rope_backward_ext(&bw.grad_k_roped[g], &f.rope_c, &f.rope_s, &grad_k_pre_claim[g], transcript);
        grad_k_roped.push(gkr); k_rope_bwd.push(rp);
    }

    // 4. Diamond. Phase 1 (batched, #2): grad_Q_roped_h = grad_scores_h·K_g.
    let qk_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_scores[h], &bw.k[h / group], &grad_q_roped[h])).collect();
    let (qk_out, qk_q_batch) = prove_matmul_virtual_batch_ext(&qk_inst, transcript);
    let mut gs1 = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for (h, (gs1_h, kg_h)) in qk_out.into_iter().enumerate() {
        gs1.push(gs1_h);
        kg_from_h[h / group].push(kg_h);
    }
    // Phase 2a: grad_K_roped_g decomposition reveals → per-head contrib claims.
    // Reveals depend only on the witness (not on matmul output), so absorb them
    // all first (group order) then batch all the matmuls (#2).
    let mut kdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_roped[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&bw.grad_k_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                kdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_k_roped[g].value - sum
            };
            kd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 2b (batched, #2): grad_K_contrib_h = grad_scores_hᵀ·Q_h.
    let kd_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_scores_t[h], &bw.q[h], kd_contrib[h].as_ref().unwrap())).collect();
    let (kd_out, kdecomp_mm_batch) = prove_matmul_virtual_batch_ext(&kd_inst, transcript);
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (gst_h, q_h)) in kd_out.into_iter().enumerate() {
        gs2[h] = Some(transpose_claim(&gst_h, ns));
        q_anchor[h] = Some(q_h);
    }
    // Phase 3a: batch grad_scores; ·2^half; d-softmax → grad_P_h (per head).
    //
    // CLAIM-PLUMBING FUSION. The grad_scores batch used to sit INSIDE the
    // per-head loop, so it paid nq separate walks over a 2·ns-variable payload.
    // Both of its inputs — gs1 (Phase 1) and gs2 (Phase 2b) — are complete
    // before the loop starts, and the d-softmax that consumes the result feeds
    // nothing back into it, so the loop splits cleanly: ONE batched walk for all
    // nq heads, then the per-head d-softmax pass. Head h's claim pair is still
    // absorbed before ITS OWN α (one α per instance), so no claim is combined
    // under a challenge that preceded it.
    let mut dsoftmax = Vec::with_capacity(nq);
    let mut p1 = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut grad_p_all = Vec::with_capacity(nq);
    let gs_fs: Vec<&[B]> = (0..nq).map(|h| bw.grad_scores[h].evals.as_slice()).collect();
    let gs_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gs1[h].clone(), gs2[h].as_ref().unwrap().clone()]).collect();
    let gs_claims: Vec<&[EvalClaim<E>]> = gs_pairs.iter().map(|c| c.as_slice()).collect();
    let (gs_out, gs_batch) = prove_batch_n_multi_ext(&gs_fs, 2 * ns, &gs_claims, transcript);
    for h in 0..nq {
        let gs_scaled = EvalClaim {
            point: gs_out[h].point.clone(),
            value: gs_out[h].value * lift(pow2::<B>(f.half as i32)),
        };
        let (grad_p_h, p1_h, dsoft) = prove_dsoftmax_matrix_ext(&bw.p[h].evals, &bw.grad_p[h], ns, ns, &gs_scaled, transcript);
        dsoftmax.push(dsoft); p1.push(p1_h); grad_p_all.push(grad_p_h);
    }
    // Phase 3b (batched, #2): grad_P_h = grad_av_h·V_gᵀ.
    let av_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.grad_av[h], &bw.v_t[h / group], &grad_p_all[h])).collect();
    let (av_out, av_p_batch) = prove_matmul_virtual_batch_ext(&av_inst, transcript);
    let mut gav1 = Vec::with_capacity(nq);
    for (h, (gav1_h, vgt_h)) in av_out.into_iter().enumerate() {
        vg_from_h[h / group].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h);
    }
    // Phase 4a: grad_V_g decomposition reveals → per-head contrib claims (#2).
    let mut vdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&bw.grad_v_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                vdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            vd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 4b (batched, #2): grad_V_contrib_h = P_hᵀ·grad_av_h.
    let vd_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.p_t[h], &bw.grad_av[h], vd_contrib[h].as_ref().unwrap())).collect();
    let (vd_out, vdecomp_mm_batch) = prove_matmul_virtual_batch_ext(&vd_inst, transcript);
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (pt_h, gav2_h)) in vd_out.into_iter().enumerate() {
        p2[h] = Some(transpose_claim(&pt_h, ns));
        gav2[h] = Some(gav2_h);
    }
    // Phase 5a: batch grad_av → gav_scaled (per head).
    //
    // CLAIM-PLUMBING FUSION: gav1 (Phase 3b) and gav2 (Phase 4b) are both
    // complete, and the loop body only rescales the result, so all nq heads
    // share ONE walk instead of nq.
    let mut gav_scaled_all = Vec::with_capacity(nq);
    let gav_fs: Vec<&[B]> = (0..nq).map(|h| bw.grad_av[h].evals.as_slice()).collect();
    let gav_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gav1[h].clone(), gav2[h].as_ref().unwrap().clone()]).collect();
    let gav_claims: Vec<&[EvalClaim<E>]> = gav_pairs.iter().map(|c| c.as_slice()).collect();
    let (gav_out, gav_batch) = prove_batch_n_multi_ext(&gav_fs, ns + nd, &gav_claims, transcript);
    for h in 0..nq {
        gav_scaled_all.push(EvalClaim {
            point: gav_out[h].point.clone(),
            value: gav_out[h].value * lift(pow2::<B>(mw.s_wo[h])),
        });
    }
    // Phase 5b (batched, #2): Wo_h backward (virtual, ·2^s_wo) → grad_out_h.
    let wo_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (wit.grad_out, &mw.wo_t_mat[h], &gav_scaled_all[h])).collect();
    let (wo_out, wo_bwd_batch) = prove_matmul_virtual_batch_ext(&wo_inst, transcript);
    let mut go_2 = Vec::with_capacity(nq);
    let mut wo_fp8_claim = Vec::with_capacity(nq);
    for (go2_h, wo_t_h) in wo_out {
        go_2.push(go2_h);
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
    }
    // Phase 5c (batched, #2): av_had (P·V) → grad_P3_h + V-grad contribution.
    let ah_inst: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..nq).map(|h| (&bw.p[h], &f.kv[h / group].v, &av_claim[h])).collect();
    let (ah_out, av_had_batch) = prove_matmul_virtual_batch_ext(&ah_inst, transcript);
    // Phase 5d: batch P_h (needs grad_P3_h from av_had).
    //
    // CLAIM-PLUMBING FUSION: THREE claims per head (p1 from d-softmax, p2 from
    // Phase 4b, p3 from av_had) over nq heads — nq `batch_n` walks collapse to
    // one RAGGED-capable batched-instances walk. Splitting the loop first
    // collects every head's p3 (and routes vg_from_h, which the batch does not
    // touch), then fuses.
    let mut p3_all = Vec::with_capacity(nq);
    for (h, (p3_h, vg_c)) in ah_out.into_iter().enumerate() {
        vg_from_h[h / group].push(vg_c);
        p3_all.push(p3_h);
    }
    let p_fs: Vec<&[B]> = (0..nq).map(|h| bw.p[h].evals.as_slice()).collect();
    let p_triples: Vec<[EvalClaim<E>; 3]> = (0..nq)
        .map(|h| [p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_all[h].clone()])
        .collect();
    let p_claims: Vec<&[EvalClaim<E>]> = p_triples.iter().map(|c| c.as_slice()).collect();
    let (p_anchor, p_batch) = prove_batch_n_multi_ext(&p_fs, 2 * ns, &p_claims, transcript);

    // 6. faithful forward closure (virtual weights). Per q-head: softmax-close P →
    // Q_p + Kᵀ_p; batch core-Q + Q_p; faithful Q path → n1_op#q.
    let mut all_n1op: Vec<EvalClaim<E>> = Vec::new();
    for c in n1op_wg_q.iter().chain(n1op_wg_k.iter()).chain(n1op_wg_v.iter()) { all_n1op.push(c.clone()); }
    let mut head_close: Vec<(AttnSoftmaxFwdCloseProofExt, CastProof<B, Fp8>, GenRopeProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt)> = Vec::with_capacity(nq);
    let mut wq_fp8_fwd = Vec::with_capacity(nq);
    // CLAIM-PLUMBING FUSION (forward closure), pass 1: every head's softmax
    // close. It consumes only p_anchor[h] and emits (Q_p, Kᵀ_p); nothing here
    // depends on the Q batch, so the batch lifts out of the loop.
    let mut sm_closes = Vec::with_capacity(nq);
    let mut q_ps = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hw = &f.heads[h];
        let kvw = &f.kv[g];
        let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, ns, &f.tables);
        let sm_wit = AttnSoftmaxFwdCloseWitness {
            n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
            p_frac: ATTN_P_FRAC, scaled: &hw.scaled, q: &hw.q, kt: &kvw.kt,
        };
        let (q_p, kt_p, sm_close) = prove_attn_softmax_forward_close_ext(&sm_wit, &f.tables, &f.mask, f.half, &p_anchor[h], transcript);
        // Kᵀ_p joins this group's K claim list in the SAME head order as before.
        kg_from_h[g].push(transpose_claim(&kt_p, ns));
        q_ps.push(q_p);
        sm_closes.push(sm_close);
    }
    // Pass 2: ONE fused walk over all nq heads' (core-Q anchor, softmax-close Q_p).
    let q_fs: Vec<&[B]> = (0..nq).map(|h| f.heads[h].q.evals.as_slice()).collect();
    let q_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [q_anchor[h].as_ref().unwrap().clone(), q_ps[h].clone()]).collect();
    let q_claims: Vec<&[EvalClaim<E>]> = q_pairs.iter().map(|c| c.as_slice()).collect();
    let (q_all_v, q_batch) = prove_batch_n_multi_ext(&q_fs, ns + nd, &q_claims, transcript);
    // Pass 3: the per-head faithful Q path, on the fused claims.
    let mut sm_it = sm_closes.into_iter();
    for h in 0..nq {
        let hw = &f.heads[h];
        let sm_close = sm_it.next().unwrap();
        // Q path: Q = fp8(rope(fp8(n1_op·Wq))) → n1_op (virtual Wq).
        let (q_roped_claim, q_cast) = prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, ns + nd, f.rope_out_frac, &q_all_v[h], transcript);
        let (q_pre_claim, q_rope) = prove_gen_rope_chained_ext(&hw.q_pre, &f.rope_c, &f.rope_s, &q_roped_claim, transcript);
        let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(&hw.q_pre_wide, &hw.q_pre_fp8, ns + nd, hw.qk_proj_frac_q, &q_pre_claim, transcript);
        let q_prod = unscale(q_pre_wide_claim, f.s_a_n1 + mw.s_wq[h]);
        let (n1_op_q, wqfp8, wq_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wq_fp8_mat[h], &q_prod, transcript);
        all_n1op.push(n1_op_q);
        wq_fp8_fwd.push(wqfp8);
        head_close.push((sm_close, q_cast, q_rope, q_pre_cast, wq_matmul));
    }
    // Per kv-group: batch K_g contributions; faithful K path; faithful V path.
    //
    // CLAIM-PLUMBING FUSION: the K and V claim lists of EVERY group share the
    // arity ns+nd, so all 2·nkv of them fuse into one ragged batched walk
    // (order: [k-groups 0..nkv][v-groups 0..nkv]) instead of 2·nkv serial ones.
    let mut group_close: Vec<(CastProof<B, Fp8>, GenRopeProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt, CastProof<B, Fp8>, MatmulVirtualProofExt)> = Vec::with_capacity(nkv);
    let mut wk_fp8_fwd = Vec::with_capacity(nkv);
    let mut wv_fp8_fwd = Vec::with_capacity(nkv);
    let kv_fs: Vec<&[B]> = (0..nkv)
        .map(|g| f.kv[g].k.evals.as_slice())
        .chain((0..nkv).map(|g| f.kv[g].v.evals.as_slice()))
        .collect();
    let kv_claims: Vec<&[EvalClaim<E>]> = (0..nkv)
        .map(|g| kg_from_h[g].as_slice())
        .chain((0..nkv).map(|g| vg_from_h[g].as_slice()))
        .collect();
    let (kv_out, kv_batch) = prove_batch_n_multi_ext(&kv_fs, ns + nd, &kv_claims, transcript);
    for g in 0..nkv {
        let kvw = &f.kv[g];
        let (k_all, v_all) = (&kv_out[g], &kv_out[nkv + g]);
        // K path: K = fp8(rope(fp8(n1_op·Wk))) → n1_op (virtual Wk).
        let (k_roped_claim, k_cast) = prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_fp8, ns + nd, f.rope_out_frac, k_all, transcript);
        let (k_pre_claim, k_rope) = prove_gen_rope_chained_ext(&kvw.k_pre, &f.rope_c, &f.rope_s, &k_roped_claim, transcript);
        let (k_pre_wide_claim, k_pre_cast) = prove_chained_ext::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, ns + nd, kvw.qk_proj_frac_k, &k_pre_claim, transcript);
        let k_prod = unscale(k_pre_wide_claim, f.s_a_n1 + mw.s_wk[g]);
        let (n1_op_k, wkfp8, wk_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wk_fp8_mat[g], &k_prod, transcript);
        // V path: V = fp8(n1_op·Wv) → n1_op (virtual Wv).
        let (v_wide_claim, v_cast) = prove_chained_ext::<Fp8>(&kvw.v_wide, &kvw.v_fp8, ns + nd, kvw.v_proj_frac, v_all, transcript);
        let v_prod = unscale(v_wide_claim, f.s_a_n1 + mw.s_wv[g]);
        let (n1_op_v, wvfp8, wv_matmul) = prove_matmul_virtual_ext(&n1_op_mat, &mw.wv_fp8_mat[g], &v_prod, transcript);
        all_n1op.push(n1_op_k);
        all_n1op.push(n1_op_v);
        wk_fp8_fwd.push(wkfp8);
        wv_fp8_fwd.push(wvfp8);
        group_close.push((k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul));
    }
    // n1_op tail: batch → rescale → bf16 → rmsnorm → x_fwd.
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, ns + nm, &all_n1op, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&f.n1_bf16, f.s_a_n1, &f.n1_op_fp8, ns + nm, &n1_op_claim, transcript);
    let (wide_claim, n1_cast) = prove_chained_ext::<Bf16>(&f.n1_wide, &f.n1_bf16, ns + nm, f.frac_wide, &n1_claim, transcript);
    let (x_fwd, rmsnorm) = prove_rmsnorm_matrix_chained_ext(&f.x_evals, &f.x_real, &f.rms, ns, &wide_claim, transcript);
    // x = batch(drms #1, fwd #2).
    let (x_claim, x_batch) =
        prove_batch_two_ext(&f.x_evals, ns + nm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript);

    // grad_out anchor: batch weight-grad #1 + Wo-bwd #2.
    let mut go_all: Vec<EvalClaim<E>> = Vec::new();
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let (grad_out_claim, grad_out_batch) = prove_batch_n_ext(&wit.grad_out.evals, ns + nm, &go_all, transcript);

    // Assemble the per-head/group chain proofs (SGD updates + master casts are
    // lifted OUT — the caller ties the fp8-view claims to the committed masters).
    let mut hc_it = head_close.into_iter();
    let heads: Vec<FaithfulGqaHeadChainProof> = (0..nq).map(|h| {
        let (sm_close, q_cast, q_rope, q_pre_cast, wq_matmul) = hc_it.next().unwrap();
        FaithfulGqaHeadChainProof {
            bwd_o: bwd_o[h].clone(), bwd_q: bwd_q[h].clone(),
            q_rope_bwd: q_rope_bwd[h].clone(), kdecomp_at: kdecomp_at[h],
            dsoftmax: dsoftmax[h].clone(),
            vdecomp_at: vdecomp_at[h],
            sm_close, q_cast, q_rope, q_pre_cast, wq_matmul,
        }
    }).collect();
    let mut gc_it = group_close.into_iter();
    let groups: Vec<FaithfulGqaGroupChainProof> = (0..nkv).map(|g| {
        let (k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul) = gc_it.next().unwrap();
        FaithfulGqaGroupChainProof {
            bwd_k: bwd_k[g].clone(), bwd_v: bwd_v[g].clone(),
            k_rope_bwd: k_rope_bwd[g].clone(), k_cast, k_rope, k_pre_cast, wk_matmul, v_cast, wv_matmul,
        }
    }).collect();

    let head_views: Vec<FaithfulGqaHeadViews> = (0..nq).map(|h| FaithfulGqaHeadViews {
        wq_fwd: wq_fp8_fwd[h].clone(), wq_proj: wq_fp8_proj[h].clone(), wo: wo_fp8_claim[h].clone(),
    }).collect();
    let group_views: Vec<FaithfulGqaGroupViews> = (0..nkv).map(|g| FaithfulGqaGroupViews {
        wk_fwd: wk_fp8_fwd[g].clone(), wk_proj: wk_fp8_proj[g].clone(),
        wv_fwd: wv_fp8_fwd[g].clone(), wv_proj: wv_fp8_proj[g].clone(),
    }).collect();

    (
        AttnFaithfulGqaChainClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, head_views, group_views },
        AttnFaithfulGqaBwdChainProofExt {
            heads, groups, qk_q_batch, kdecomp_mm_batch, av_p_batch, vdecomp_mm_batch, wo_bwd_batch, av_had_batch,
            gs_batch, gav_batch, p_batch, q_batch, kv_batch,
            grad_out_batch, n1_op_batch, rescale, n1_cast, rmsnorm, drms, gn_q_at, gn_k_at, gn_v_at,
            mm_q_proj, mm_k_proj, mm_v_proj, recon_batch, x_batch,
        },
    )
}

/// Prover for the faithful GQA attention block-backward-SGD unit. Assembled from
/// the shared SGD splits + the per-sequence chain ([`prove_attn_faithful_gqa_bwd_chain_ext`])
/// + the shared master casts — the single-sequence case of the batched prover.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_faithful_gqa_bwd_sgd_ext(
    wit: &AttnFaithfulGqaMasterSgdWitness<'_>,
    mw: &AttnFaithfulGqaMasterWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (AttnFaithfulGqaMasterSgdClaims, AttnFaithfulGqaBwdSgdProofExt) {
    let f = wit.wit;
    let (nm, nd) = (f.n_model_vars, f.n_dim_vars);
    let (nq, nkv) = (f.n_q_heads, f.n_kv_heads);
    let mf = mw.master_frac;

    // SGD splits (shared / weight-side), FIRST — so a batched-of-1 reproduces this
    // bit-for-bit. Order: per head (o, q), then per group (k, v).
    let (mut sgd_o, mut sgd_q, mut master_o_2, mut master_q_2, mut grad_wo, mut grad_wq) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (mo2, gwo, so) = prove_sgd_update_ext(&wit.grad_w_o[h], wit.lr, &wo_prime[h], transcript);
        let (mq2, gwq, sq) = prove_sgd_update_ext(&wit.grad_w_q[h], wit.lr, &wq_prime[h], transcript);
        sgd_o.push(so); sgd_q.push(sq); master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let (mut sgd_k, mut sgd_v, mut master_k_2, mut master_v_2, mut grad_wk, mut grad_wv) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (mk2, gwk, sk) = prove_sgd_update_ext(&wit.grad_w_k[g], wit.lr, &wk_prime[g], transcript);
        let (mv2, gwv, sv) = prove_sgd_update_ext(&wit.grad_w_v[g], wit.lr, &wv_prime[g], transcript);
        sgd_k.push(sk); sgd_v.push(sv); master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // Per-sequence chain.
    let (cc, chain) =
        prove_attn_faithful_gqa_bwd_chain_ext(wit, mw, grad_x_claim, &grad_wo, &grad_wq, &grad_wk, &grad_wv, transcript);

    // FUSED master ties (#19): ONE cast reveal per weight ties its fp8-view claims
    // (fwd + proj; Wo has only the diamond leg) to the committed master; the
    // SGD-split claim joins the list. Shared once across a batch.
    let (mut master_q, mut master_o, mut cast_q, mut cast_o) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let v = &cc.head_views[h];
        let (mut mq, cq) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_q[h], &mw.wq_fp8[h], nm + nd, mf, &[v.wq_fwd.clone(), v.wq_proj.clone()], transcript,
        );
        mq.push(master_q_2[h].clone());
        let (mut mo, co) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_o[h], &mw.wo_fp8[h], nd + nm, mf, &[v.wo.clone()], transcript,
        );
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo); cast_q.push(cq); cast_o.push(co);
    }
    let (mut master_k, mut master_v, mut cast_k, mut cast_v) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let v = &cc.group_views[g];
        let (mut mk, ck) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_k[g], &mw.wk_fp8[g], nm + nd, mf, &[v.wk_fwd.clone(), v.wk_proj.clone()], transcript,
        );
        mk.push(master_k_2[g].clone());
        let (mut mv, cv) = crate::cast::prove_chained_multi_ext::<Fp8>(
            &mw.master_v[g], &mw.wv_fp8[g], nm + nd, mf, &[v.wv_fwd.clone(), v.wv_proj.clone()], transcript,
        );
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv); cast_k.push(ck); cast_v.push(cv);
    }

    (
        AttnFaithfulGqaMasterSgdClaims { x: cc.x, grad_out: cc.grad_out, p: cc.p, master_q, master_o, master_k, master_v },
        AttnFaithfulGqaBwdSgdProofExt { sgd_o, sgd_q, sgd_k, sgd_v, cast_q, cast_o, cast_k, cast_v, chain },
    )
}

/// Verify mirror of `prove_attn_faithful_gqa_bwd_chain_ext`: the per-sequence
/// chain, given the per-head/group grad_W claims (from the shared SGD split).
/// Returns (x, grad_out) + per-head P anchors + the fp8-view weight claims.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_faithful_gqa_bwd_chain_ext(
    vp: &AttnFaithfulGqaMasterSgdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    grad_wo: &[EvalClaim<E>],
    grad_wq: &[EvalClaim<E>],
    grad_wk: &[EvalClaim<E>],
    grad_wv: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnFaithfulGqaBwdChainProofExt,
) -> Option<AttnFaithfulGqaChainClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    let tables = wide_exp_tables_for(vp.n_dim_vars);
    let rope = derive_rope(vp.rope_cfg, vp.n_s_vars, vp.n_dim_vars)?;
    let (nq, nkv) = (vp.n_q_heads, vp.n_kv_heads);
    let group = nq / nkv;
    if proof.heads.len() != nq || proof.groups.len() != nkv { return None; }
    if proof.gn_q_at.len() != nq || proof.gn_k_at.len() != nkv || proof.gn_v_at.len() != nkv - 1 { return None; }
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // TOP: drms → grad_normed + x#drms; reveals; per-leg virtual proj backward.
    let (grad_normed_claim, x_drms) = verify_drmsnorm_matrix_chained_ext(&vp.rms, ns, grad_x_claim, transcript, &proof.drms)?;
    let rho = grad_normed_claim.point.clone();
    let up = |at: E, s: i32| EvalClaim { point: rho.clone(), value: at * lift(pow2::<B>(s)) };
    let mut sum = crate::goldilocks::lift(B::from(0u64));
    for &a in &proof.gn_q_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    for &a in &proof.gn_k_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    for &a in &proof.gn_v_at { transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a)); sum += a; }
    let last_v_at = grad_normed_claim.value - sum;
    // RLC-batched per-leg projection backward (#2), mirroring the prover's
    // Q-then-K-then-V batch order.
    let shape = (ns, nd, nm);
    let up_q: Vec<EvalClaim<E>> = (0..nq).map(|h| up(proof.gn_q_at[h], vp.s_wq[h])).collect();
    let q_claims = verify_matmul_virtual_batch_ext(&vec![shape; nq], &up_q, transcript, &proof.mm_q_proj)?;
    let (mut gqp_proj, mut wq_fp8_proj) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for (gqp, wqt_c) in &q_claims {
        gqp_proj.push(gqp.clone());
        wq_fp8_proj.push(transpose_claim(wqt_c, nm));
    }
    let up_k: Vec<EvalClaim<E>> = (0..nkv).map(|g| up(proof.gn_k_at[g], vp.s_wk[g])).collect();
    let k_claims = verify_matmul_virtual_batch_ext(&vec![shape; nkv], &up_k, transcript, &proof.mm_k_proj)?;
    let (mut gkp_proj, mut wk_fp8_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for (gkp, wkt_c) in &k_claims {
        gkp_proj.push(gkp.clone());
        wk_fp8_proj.push(transpose_claim(wkt_c, nm));
    }
    let up_v: Vec<EvalClaim<E>> =
        (0..nkv).map(|g| { let leg = if g < nkv - 1 { proof.gn_v_at[g] } else { last_v_at }; up(leg, vp.s_wv[g]) }).collect();
    let v_claims = verify_matmul_virtual_batch_ext(&vec![shape; nkv], &up_v, transcript, &proof.mm_v_proj)?;
    let (mut gv_proj, mut wv_fp8_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for (gv, wvt_c) in &v_claims {
        gv_proj.push(gv.clone());
        wv_fp8_proj.push(transpose_claim(wvt_c, nm));
    }

    // 2. weight-grad matmuls (consume the per-head/group grad_W claims from the
    // SHARED SGD split, passed in).
    let un = |c: &EvalClaim<E>| crate::stark::train::ext::operand_unscaled_claim(c, vp.s_a_n1);
    let (mut av_claim, mut grad_out_1, mut n1op_wg_q, mut grad_q_pre_claim) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (avc, go1) = verify_backward_matmul_ext(nd, ns, nm, &grad_wo[h], transcript, &proof.heads[h].bwd_o)?;
        let (n1c, gqp) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wq[h]), transcript, &proof.heads[h].bwd_q)?;
        av_claim.push(avc); grad_out_1.push(go1); n1op_wg_q.push(n1c); grad_q_pre_claim.push(gqp);
    }
    let (mut n1op_wg_k, mut grad_k_pre_claim, mut n1op_wg_v, mut grad_v_claim) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (n1kc, gkp) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wk[g]), transcript, &proof.groups[g].bwd_k)?;
        let (n1vc, gv) = verify_backward_matmul_ext(nm, ns, nd, &un(&grad_wv[g]), transcript, &proof.groups[g].bwd_v)?;
        n1op_wg_k.push(n1kc); grad_k_pre_claim.push(gkp); n1op_wg_v.push(n1vc); grad_v_claim.push(gv);
    }

    // 2b. RECONCILE (fused, #5) — mirror the prover's [q-heads][k-groups][v-groups] order.
    let recon_claims: Vec<((&[E], E), (&[E], E))> = (0..nq)
        .map(|h| ((grad_q_pre_claim[h].point.as_slice(), grad_q_pre_claim[h].value), (gqp_proj[h].point.as_slice(), gqp_proj[h].value)))
        .chain((0..nkv).map(|g| ((grad_k_pre_claim[g].point.as_slice(), grad_k_pre_claim[g].value), (gkp_proj[g].point.as_slice(), gkp_proj[g].value))))
        .chain((0..nkv).map(|g| ((grad_v_claim[g].point.as_slice(), grad_v_claim[g].value), (gv_proj[g].point.as_slice(), gv_proj[g].value))))
        .collect();
    let recon_out = verify_batch_two_multi_ext(ns + nd, &recon_claims, transcript, &proof.recon_batch)?;
    drop(recon_claims);
    for h in 0..nq {
        grad_q_pre_claim[h] = recon_out[h].clone();
    }
    for g in 0..nkv {
        grad_k_pre_claim[g] = recon_out[nq + g].clone();
        grad_v_claim[g] = recon_out[nq + nkv + g].clone();
    }

    // 3. RoPE backward on RECONCILED grad_{Q,K}_pre.
    let mut grad_q_roped = vec![];
    for h in 0..nq { grad_q_roped.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_q_pre_claim[h], transcript, &proof.heads[h].q_rope_bwd)?); }
    let mut grad_k_roped = vec![];
    for g in 0..nkv { grad_k_roped.push(verify_attn_rope_backward_ext(ns + nd, &rope.c, &rope.s, &grad_k_pre_claim[g], transcript, &proof.groups[g].k_rope_bwd)?); }

    // 4. Diamond phase 1 (batched, #2).
    let qk_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &grad_q_roped, transcript, &proof.qk_q_batch)?;
    let mut gs1 = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for (h, (gs1_h, kg_h)) in qk_out.into_iter().enumerate() {
        gs1.push(gs1_h);
        kg_from_h[h / group].push(kg_h);
    }
    // Phase 2a: decomposition reveals → per-head contrib claims (#2).
    let mut kd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_roped[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].kdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_k_roped[g].value - sum
            };
            kd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 2b (batched, #2).
    let kd_cin: Vec<EvalClaim<E>> = (0..nq).map(|h| kd_contrib[h].clone().unwrap()).collect();
    let kd_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &kd_cin, transcript, &proof.kdecomp_mm_batch)?;
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (gst_h, q_h)) in kd_out.into_iter().enumerate() {
        gs2[h] = Some(transpose_claim(&gst_h, ns));
        q_anchor[h] = Some(q_h);
    }
    // Phase 3a — mirrors the prover's FUSED claim plumbing: ONE batched walk
    // over all nq heads' (gs1, gs2) pairs, THEN the per-head d-softmax pass.
    let mut p1 = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    let mut grad_p_all = Vec::with_capacity(nq);
    let gs_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gs1[h].clone(), gs2[h].as_ref().unwrap().clone()]).collect();
    let gs_claims: Vec<&[EvalClaim<E>]> = gs_pairs.iter().map(|c| c.as_slice()).collect();
    let gs_out = verify_batch_n_multi_ext(2 * ns, &gs_claims, transcript, &proof.gs_batch)?;
    for h in 0..nq {
        let gs_scaled = EvalClaim {
            point: gs_out[h].point.clone(),
            value: gs_out[h].value * lift(pow2::<B>(half_spec(nd) as i32)),
        };
        let (grad_p_h, p1_h) = verify_dsoftmax_matrix_ext(ns, ns, &gs_scaled, transcript, &proof.heads[h].dsoftmax)?;
        p1.push(p1_h); grad_p_all.push(grad_p_h);
    }
    // Phase 3b (batched, #2).
    let av_out = verify_matmul_virtual_batch_ext(&vec![(ns, nd, ns); nq], &grad_p_all, transcript, &proof.av_p_batch)?;
    let mut gav1 = Vec::with_capacity(nq);
    for (h, (gav1_h, vgt_h)) in av_out.into_iter().enumerate() {
        vg_from_h[h / group].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h);
    }
    // Phase 4.
    let mut vd_contrib: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].vdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            vd_contrib[h] = Some(EvalClaim { point: rho.clone(), value: at });
        }
    }
    // Phase 4b (batched, #2).
    let vd_cin: Vec<EvalClaim<E>> = (0..nq).map(|h| vd_contrib[h].clone().unwrap()).collect();
    let vd_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &vd_cin, transcript, &proof.vdecomp_mm_batch)?;
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for (h, (pt_h, gav2_h)) in vd_out.into_iter().enumerate() {
        p2[h] = Some(transpose_claim(&pt_h, ns));
        gav2[h] = Some(gav2_h);
    }
    // Phase 5a — mirrors the prover's FUSED claim plumbing: ONE batched walk.
    let mut gav_scaled_all = Vec::with_capacity(nq);
    let gav_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [gav1[h].clone(), gav2[h].as_ref().unwrap().clone()]).collect();
    let gav_claims: Vec<&[EvalClaim<E>]> = gav_pairs.iter().map(|c| c.as_slice()).collect();
    let gav_out = verify_batch_n_multi_ext(ns + nd, &gav_claims, transcript, &proof.gav_batch)?;
    for h in 0..nq {
        gav_scaled_all.push(EvalClaim {
            point: gav_out[h].point.clone(),
            value: gav_out[h].value * lift(pow2::<B>(vp.s_wo[h])),
        });
    }
    // Phase 5b (batched, #2): Wo_h backward.
    let wo_out = verify_matmul_virtual_batch_ext(&vec![(ns, nm, nd); nq], &gav_scaled_all, transcript, &proof.wo_bwd_batch)?;
    let mut go_2 = Vec::with_capacity(nq);
    let mut wo_fp8_claim = Vec::with_capacity(nq);
    for (go2_h, wo_t_h) in wo_out {
        go_2.push(go2_h);
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
    }
    // Phase 5c (batched, #2): av_had (P·V).
    let ah_out = verify_matmul_virtual_batch_ext(&vec![(ns, ns, nd); nq], &av_claim, transcript, &proof.av_had_batch)?;
    // Phase 5d — mirrors the prover's FUSED claim plumbing: collect every head's
    // p3 (routing vg_from_h, which the batch does not touch), then ONE walk.
    let mut p3_all = Vec::with_capacity(nq);
    for (h, (p3_h, vg_c)) in ah_out.into_iter().enumerate() {
        vg_from_h[h / group].push(vg_c);
        p3_all.push(p3_h);
    }
    let p_triples: Vec<[EvalClaim<E>; 3]> = (0..nq)
        .map(|h| [p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_all[h].clone()])
        .collect();
    let p_claims: Vec<&[EvalClaim<E>]> = p_triples.iter().map(|c| c.as_slice()).collect();
    let p_anchor = verify_batch_n_multi_ext(2 * ns, &p_claims, transcript, &proof.p_batch)?;

    // 6. faithful closure.
    let mut all_n1op: Vec<EvalClaim<E>> = Vec::new();
    for c in n1op_wg_q.iter().chain(n1op_wg_k.iter()).chain(n1op_wg_v.iter()) { all_n1op.push(c.clone()); }
    let mut wq_fp8_fwd = Vec::with_capacity(nq);
    // Mirrors the prover's THREE-pass closure: every head's softmax close, then
    // ONE fused Q walk, then the per-head Q path.
    let mut q_ps = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let hp = &proof.heads[h];
        let (q_p, kt_p) = verify_attn_softmax_forward_close_ext(
            ns, nd, &tables, half_spec(nd), ATTN_P_FRAC, &p_anchor[h], transcript, &hp.sm_close,
        )?;
        kg_from_h[g].push(transpose_claim(&kt_p, ns));
        q_ps.push(q_p);
    }
    let q_pairs: Vec<[EvalClaim<E>; 2]> =
        (0..nq).map(|h| [q_anchor[h].as_ref().unwrap().clone(), q_ps[h].clone()]).collect();
    let q_claims: Vec<&[EvalClaim<E>]> = q_pairs.iter().map(|c| c.as_slice()).collect();
    let q_all_v = verify_batch_n_multi_ext(ns + nd, &q_claims, transcript, &proof.q_batch)?;
    for h in 0..nq {
        let hp = &proof.heads[h];
        let q_roped_claim = verify_chained_ext::<Fp8>(&q_all_v[h], ns + nd, rope.out_frac, transcript, &hp.q_cast).ok()?;
        let q_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &q_roped_claim, transcript, &hp.q_rope)?;
        let q_pre_wide_claim = verify_chained_ext::<Fp8>(&q_pre_claim, ns + nd, vp.qk_proj_frac_q[h], transcript, &hp.q_pre_cast).ok()?;
        let q_prod = unscale(q_pre_wide_claim, vp.s_a_n1 + vp.s_wq[h]);
        let (n1_op_q, wqfp8) = verify_matmul_virtual_ext(ns, nm, nd, &q_prod, transcript, &hp.wq_matmul)?;
        all_n1op.push(n1_op_q);
        wq_fp8_fwd.push(wqfp8);
    }
    let mut wk_fp8_fwd = Vec::with_capacity(nkv);
    let mut wv_fp8_fwd = Vec::with_capacity(nkv);
    // Mirrors the prover's fused K/V plumbing: all 2·nkv claim lists in ONE
    // ragged walk, ordered [k-groups][v-groups].
    let kv_claims: Vec<&[EvalClaim<E>]> = (0..nkv)
        .map(|g| kg_from_h[g].as_slice())
        .chain((0..nkv).map(|g| vg_from_h[g].as_slice()))
        .collect();
    let kv_out = verify_batch_n_multi_ext(ns + nd, &kv_claims, transcript, &proof.kv_batch)?;
    for g in 0..nkv {
        let gp = &proof.groups[g];
        let (k_all, v_all) = (&kv_out[g], &kv_out[nkv + g]);
        let k_roped_claim = verify_chained_ext::<Fp8>(k_all, ns + nd, rope.out_frac, transcript, &gp.k_cast).ok()?;
        let k_pre_claim = verify_gen_rope_chained_ext(ns + nd, &rope.c, &rope.s, &k_roped_claim, transcript, &gp.k_rope)?;
        let k_pre_wide_claim = verify_chained_ext::<Fp8>(&k_pre_claim, ns + nd, vp.qk_proj_frac_k[g], transcript, &gp.k_pre_cast).ok()?;
        let k_prod = unscale(k_pre_wide_claim, vp.s_a_n1 + vp.s_wk[g]);
        let (n1_op_k, wkfp8) = verify_matmul_virtual_ext(ns, nm, nd, &k_prod, transcript, &gp.wk_matmul)?;
        let v_wide_claim = verify_chained_ext::<Fp8>(&v_all, ns + nd, vp.v_proj_frac[g], transcript, &gp.v_cast).ok()?;
        let v_prod = unscale(v_wide_claim, vp.s_a_n1 + vp.s_wv[g]);
        let (n1_op_v, wvfp8) = verify_matmul_virtual_ext(ns, nm, nd, &v_prod, transcript, &gp.wv_matmul)?;
        all_n1op.push(n1_op_k);
        all_n1op.push(n1_op_v);
        wk_fp8_fwd.push(wkfp8);
        wv_fp8_fwd.push(wvfp8);
    }
    let n1_op_claim = verify_batch_n_ext(ns + nm, &all_n1op, transcript, &proof.n1_op_batch)?;
    let n1_claim = verify_rescale_chained_ext_maybe_logup::<Bf16, Fp8>(&n1_op_claim, ns + nm, vp.s_a_n1, transcript, &proof.rescale).ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, ns + nm, vp.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_fwd = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    let x_claim = verify_batch_two_ext(ns + nm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript, &proof.x_batch)?;

    let mut go_all: Vec<EvalClaim<E>> = Vec::new();
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let grad_out_claim = verify_batch_n_ext(ns + nm, &go_all, transcript, &proof.grad_out_batch)?;

    let head_views: Vec<FaithfulGqaHeadViews> = (0..nq).map(|h| FaithfulGqaHeadViews {
        wq_fwd: wq_fp8_fwd[h].clone(), wq_proj: wq_fp8_proj[h].clone(), wo: wo_fp8_claim[h].clone(),
    }).collect();
    let group_views: Vec<FaithfulGqaGroupViews> = (0..nkv).map(|g| FaithfulGqaGroupViews {
        wk_fwd: wk_fp8_fwd[g].clone(), wk_proj: wk_fp8_proj[g].clone(),
        wv_fwd: wv_fp8_fwd[g].clone(), wv_proj: wv_fp8_proj[g].clone(),
    }).collect();
    Some(AttnFaithfulGqaChainClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, head_views, group_views })
}

/// Verifier for `prove_attn_faithful_gqa_bwd_sgd_ext` (shared SGD + chain + casts).
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_faithful_gqa_bwd_sgd_ext(
    vp: &AttnFaithfulGqaMasterSgdVerify<'_>,
    grad_x_claim: &EvalClaim<E>,
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnFaithfulGqaBwdSgdProofExt,
) -> Option<AttnFaithfulGqaMasterSgdClaims> {
    let (nm, nd) = (vp.n_model_vars, vp.n_dim_vars);
    let (nq, nkv) = (vp.n_q_heads, vp.n_kv_heads);
    let mf = vp.master_frac;
    if proof.sgd_o.len() != nq || proof.sgd_q.len() != nq || proof.sgd_k.len() != nkv || proof.sgd_v.len() != nkv {
        return None;
    }

    // SGD splits (shared / weight-side), FIRST. Order: per head (o, q), per group (k, v).
    let (mut master_o_2, mut master_q_2, mut grad_wo, mut grad_wq) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let (mo2, gwo) = verify_sgd_update_ext(vp.lr, &wo_prime[h], transcript, &proof.sgd_o[h]);
        let (mq2, gwq) = verify_sgd_update_ext(vp.lr, &wq_prime[h], transcript, &proof.sgd_q[h]);
        master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let (mut master_k_2, mut master_v_2, mut grad_wk, mut grad_wv) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let (mk2, gwk) = verify_sgd_update_ext(vp.lr, &wk_prime[g], transcript, &proof.sgd_k[g]);
        let (mv2, gwv) = verify_sgd_update_ext(vp.lr, &wv_prime[g], transcript, &proof.sgd_v[g]);
        master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // Per-sequence chain.
    let cc = verify_attn_faithful_gqa_bwd_chain_ext(
        vp, grad_x_claim, &grad_wo, &grad_wq, &grad_wk, &grad_wv, transcript, &proof.chain,
    )?;

    // FUSED master ties (#19): mirror the prover — one reveal per weight verifies
    // its fp8-view claims (fwd + proj; Wo has one), the SGD-split claim joins.
    if proof.cast_q.len() != nq || proof.cast_o.len() != nq || proof.cast_k.len() != nkv || proof.cast_v.len() != nkv {
        return None;
    }
    let (mut master_q, mut master_o) = (vec![], vec![]);
    for h in 0..nq {
        let v = &cc.head_views[h];
        let mut mq = crate::cast::verify_chained_multi_ext::<Fp8>(
            &[v.wq_fwd.clone(), v.wq_proj.clone()], nm + nd, mf, transcript, &proof.cast_q[h],
        ).ok()?;
        mq.push(master_q_2[h].clone());
        let mut mo = crate::cast::verify_chained_multi_ext::<Fp8>(&[v.wo.clone()], nd + nm, mf, transcript, &proof.cast_o[h]).ok()?;
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo);
    }
    let (mut master_k, mut master_v) = (vec![], vec![]);
    for g in 0..nkv {
        let v = &cc.group_views[g];
        let mut mk = crate::cast::verify_chained_multi_ext::<Fp8>(
            &[v.wk_fwd.clone(), v.wk_proj.clone()], nm + nd, mf, transcript, &proof.cast_k[g],
        ).ok()?;
        mk.push(master_k_2[g].clone());
        let mut mv = crate::cast::verify_chained_multi_ext::<Fp8>(
            &[v.wv_fwd.clone(), v.wv_proj.clone()], nm + nd, mf, transcript, &proof.cast_v[g],
        ).ok()?;
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv);
    }

    Some(AttnFaithfulGqaMasterSgdClaims { x: cc.x, grad_out: cc.grad_out, p: cc.p, master_q, master_o, master_k, master_v })
}

// ===========================================================================
// BATCHED (data-parallel) faithful GQA attention block SGD step. The exact
// analog of a real training step over B sequences: the fp32 masters are cast to
// fp8 ONCE, all B sequences run backward against the SAME fp8 weights, the
// per-sequence weight-gradients SUM into ONE weight update per head/group
// (master' = master − lr·Σ_b grad_b), and each master opens once at the union of
// the B sequences' fp8-view points + the single shared SGD point. So the
// weight-side work (SGD splits + master casts per head/group) is paid ONCE
// regardless of B, while the activation-side chain repeats B times — exactly the
// batch economy a real prover sees. B=1 reproduces
// `prove_attn_faithful_gqa_bwd_sgd_ext` bit-for-bit (same transcript).
// ===========================================================================

pub struct AttnFaithfulGqaBwdSgdBatchedClaims {
    pub x: Vec<EvalClaim<E>>,        // per-sequence block-input activation
    pub grad_out: Vec<EvalClaim<E>>, // per-sequence (chains up to the next block)
    pub p: Vec<Vec<EvalClaim<E>>>,   // per-sequence, then per q-head
    /// #19-fused master claim LISTS, now over the whole batch: per q-head, master_q
    /// holds 2·B fp8-view points (per seq: fwd, proj) + the shared SGD point; master_o
    /// holds B diamond-leg points + the SGD point. Per kv-group, master_k/master_v
    /// each hold 2·B + the SGD point.
    pub master_q: Vec<Vec<EvalClaim<E>>>, // per q-head
    pub master_o: Vec<Vec<EvalClaim<E>>>, // per q-head
    pub master_k: Vec<Vec<EvalClaim<E>>>, // per kv-group
    pub master_v: Vec<Vec<EvalClaim<E>>>, // per kv-group
}

pub struct AttnFaithfulGqaBwdSgdBatchedProofExt {
    // Shared (weight-side) — paid ONCE for the whole batch.
    pub sgd_o: Vec<SgdUpdateBatchedProofExt>, // per q-head
    pub sgd_q: Vec<SgdUpdateBatchedProofExt>, // per q-head
    pub sgd_k: Vec<SgdUpdateBatchedProofExt>, // per kv-group
    pub sgd_v: Vec<SgdUpdateBatchedProofExt>, // per kv-group
    pub cast_q: Vec<CastProof<B, Fp8>>, // per q-head (over all B)
    pub cast_o: Vec<CastProof<B, Fp8>>, // per q-head
    pub cast_k: Vec<CastProof<B, Fp8>>, // per kv-group
    pub cast_v: Vec<CastProof<B, Fp8>>, // per kv-group
    // Per-sequence (activation-side) chains — one per sequence in the batch.
    pub chains: Vec<AttnFaithfulGqaBwdChainProofExt>,
}

/// Prover for the data-parallel batched faithful GQA attention block SGD step.
/// `wits[b]` is sequence b's master-SGD witness (its own grad_W_b in `grad_w_*`);
/// `mw` holds the SHARED masters/fp8 weights; `grad_x_claims[b]` is sequence b's
/// incoming grad. `w*_prime` are the shared post-update master claims (about
/// master' = master − lr·Σ_b grad_b), per q-head (q/o) resp. per kv-group (k/v).
/// Returns per-sequence (x, grad_out, p) claims + the shared master claim lists.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_faithful_gqa_bwd_sgd_batched_ext(
    wits: &[AttnFaithfulGqaMasterSgdWitness<'_>],
    mw: &AttnFaithfulGqaMasterWeights<'_>,
    grad_x_claims: &[EvalClaim<E>],
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (AttnFaithfulGqaBwdSgdBatchedClaims, AttnFaithfulGqaBwdSgdBatchedProofExt) {
    let bsz = wits.len();
    assert!(bsz > 0, "batch must be non-empty");
    assert_eq!(grad_x_claims.len(), bsz, "one grad_x claim per sequence");
    let f0 = wits[0].wit;
    let (nm, nd) = (f0.n_model_vars, f0.n_dim_vars);
    let (nq, nkv) = (f0.n_q_heads, f0.n_kv_heads);
    let mf = mw.master_frac;
    let lr = wits[0].lr;

    // Batched SGD splits (shared): master' = master − lr·Σ_b grad_b. Order: per
    // head (o, q), then per group (k, v) — matches the single-seq prover so that
    // a batched-of-1 absorbs the same transcript bytes. `gw*_seq[·][b]` is seq b's
    // grad_W claim for that head/group.
    let (mut sgd_o, mut sgd_q, mut master_o_2, mut master_q_2) = (vec![], vec![], vec![], vec![]);
    let (mut gwo_seq, mut gwq_seq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let grads_o: Vec<&[B]> = wits.iter().map(|w| w.grad_w_o[h].as_slice()).collect();
        let grads_q: Vec<&[B]> = wits.iter().map(|w| w.grad_w_q[h].as_slice()).collect();
        let (mo2, go, so) = prove_sgd_update_batched_ext(&grads_o, lr, &wo_prime[h], transcript);
        let (mq2, gq, sq) = prove_sgd_update_batched_ext(&grads_q, lr, &wq_prime[h], transcript);
        sgd_o.push(so); sgd_q.push(sq); master_o_2.push(mo2); master_q_2.push(mq2);
        gwo_seq.push(go); gwq_seq.push(gq);
    }
    let (mut sgd_k, mut sgd_v, mut master_k_2, mut master_v_2) = (vec![], vec![], vec![], vec![]);
    let (mut gwk_seq, mut gwv_seq) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let grads_k: Vec<&[B]> = wits.iter().map(|w| w.grad_w_k[g].as_slice()).collect();
        let grads_v: Vec<&[B]> = wits.iter().map(|w| w.grad_w_v[g].as_slice()).collect();
        let (mk2, gk, sk) = prove_sgd_update_batched_ext(&grads_k, lr, &wk_prime[g], transcript);
        let (mv2, gv, sv) = prove_sgd_update_batched_ext(&grads_v, lr, &wv_prime[g], transcript);
        sgd_k.push(sk); sgd_v.push(sv); master_k_2.push(mk2); master_v_2.push(mv2);
        gwk_seq.push(gk); gwv_seq.push(gv);
    }

    // Per-sequence chains — each consumes ITS grad_W claims from the batched split.
    let mut xs = Vec::with_capacity(bsz);
    let mut grad_outs = Vec::with_capacity(bsz);
    let mut ps = Vec::with_capacity(bsz);
    let mut head_views_all: Vec<Vec<FaithfulGqaHeadViews>> = Vec::with_capacity(bsz);
    let mut group_views_all: Vec<Vec<FaithfulGqaGroupViews>> = Vec::with_capacity(bsz);
    let mut chains = Vec::with_capacity(bsz);
    for b in 0..bsz {
        let grad_wo_b: Vec<EvalClaim<E>> = (0..nq).map(|h| gwo_seq[h][b].clone()).collect();
        let grad_wq_b: Vec<EvalClaim<E>> = (0..nq).map(|h| gwq_seq[h][b].clone()).collect();
        let grad_wk_b: Vec<EvalClaim<E>> = (0..nkv).map(|g| gwk_seq[g][b].clone()).collect();
        let grad_wv_b: Vec<EvalClaim<E>> = (0..nkv).map(|g| gwv_seq[g][b].clone()).collect();
        let (cc, chain) = prove_attn_faithful_gqa_bwd_chain_ext(
            &wits[b], mw, &grad_x_claims[b], &grad_wo_b, &grad_wq_b, &grad_wk_b, &grad_wv_b, transcript,
        );
        xs.push(cc.x); grad_outs.push(cc.grad_out); ps.push(cc.p);
        head_views_all.push(cc.head_views); group_views_all.push(cc.group_views);
        chains.push(chain);
    }

    // Master casts (shared): ONE reveal per weight ties ALL B sequences' fp8-view
    // claims to the committed master; the shared SGD claim joins the list. Order:
    // per head (Wq over 2·B fwd/proj views, Wo over B diamond views), then per group.
    let (mut master_q, mut master_o, mut cast_q, mut cast_o) = (vec![], vec![], vec![], vec![]);
    for h in 0..nq {
        let mut q_views = Vec::with_capacity(2 * bsz);
        let mut o_views = Vec::with_capacity(bsz);
        for b in 0..bsz {
            q_views.push(head_views_all[b][h].wq_fwd.clone());
            q_views.push(head_views_all[b][h].wq_proj.clone());
            o_views.push(head_views_all[b][h].wo.clone());
        }
        let (mut mq, cq) = crate::cast::prove_chained_multi_ext::<Fp8>(&mw.master_q[h], &mw.wq_fp8[h], nm + nd, mf, &q_views, transcript);
        mq.push(master_q_2[h].clone());
        let (mut mo, co) = crate::cast::prove_chained_multi_ext::<Fp8>(&mw.master_o[h], &mw.wo_fp8[h], nd + nm, mf, &o_views, transcript);
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo); cast_q.push(cq); cast_o.push(co);
    }
    let (mut master_k, mut master_v, mut cast_k, mut cast_v) = (vec![], vec![], vec![], vec![]);
    for g in 0..nkv {
        let mut k_views = Vec::with_capacity(2 * bsz);
        let mut v_views = Vec::with_capacity(2 * bsz);
        for b in 0..bsz {
            k_views.push(group_views_all[b][g].wk_fwd.clone());
            k_views.push(group_views_all[b][g].wk_proj.clone());
            v_views.push(group_views_all[b][g].wv_fwd.clone());
            v_views.push(group_views_all[b][g].wv_proj.clone());
        }
        let (mut mk, ck) = crate::cast::prove_chained_multi_ext::<Fp8>(&mw.master_k[g], &mw.wk_fp8[g], nm + nd, mf, &k_views, transcript);
        mk.push(master_k_2[g].clone());
        let (mut mv, cv) = crate::cast::prove_chained_multi_ext::<Fp8>(&mw.master_v[g], &mw.wv_fp8[g], nm + nd, mf, &v_views, transcript);
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv); cast_k.push(ck); cast_v.push(cv);
    }

    (
        AttnFaithfulGqaBwdSgdBatchedClaims { x: xs, grad_out: grad_outs, p: ps, master_q, master_o, master_k, master_v },
        AttnFaithfulGqaBwdSgdBatchedProofExt { sgd_o, sgd_q, sgd_k, sgd_v, cast_q, cast_o, cast_k, cast_v, chains },
    )
}

/// Task #6 batched-reveal HARVEST: emit this attention block's cast reveals in
/// EXACT prove-order (mirrors `prove_attn_faithful_gqa_bwd_sgd_batched_ext`),
/// WITHOUT running the prove — the per-seq activation casts (per head q/q_pre,
/// per group k/k_pre/v, then n1) for every sequence, THEN the shared master casts
/// (per head Wq/Wo, per group Wk/Wv). Byte-identical to what the prover absorbs
/// (gated by the whole-proof equivalence test), so a precomputed batch drives the
/// batched prove. Appends `(flat, n_records)` per cast to `out`.
pub(crate) fn harvest_attn_faithful_gqa_bwd_sgd_batched(
    wits: &[AttnFaithfulGqaMasterSgdWitness<'_>],
    mw: &AttnFaithfulGqaMasterWeights<'_>,
    out: &mut Vec<(Vec<u8>, usize)>,
) {
    use crate::cast::harvest_chained_reveal;
    let f0 = wits[0].wit;
    let (nq, nkv) = (f0.n_q_heads, f0.n_kv_heads);
    let mf = mw.master_frac;
    // Per-sequence activation casts (one chain per sequence), same intra-chain order.
    for w in wits {
        let f = w.wit;
        for h in 0..nq {
            let hw = &f.heads[h];
            out.push(harvest_chained_reveal::<Fp8>(&hw.q_roped, &hw.q_fp8, f.rope_out_frac));
            out.push(harvest_chained_reveal::<Fp8>(&hw.q_pre_wide, &hw.q_pre_fp8, hw.qk_proj_frac_q));
        }
        for g in 0..nkv {
            let kvw = &f.kv[g];
            out.push(harvest_chained_reveal::<Fp8>(&kvw.k_roped, &kvw.k_fp8, f.rope_out_frac));
            out.push(harvest_chained_reveal::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, kvw.qk_proj_frac_k));
            out.push(harvest_chained_reveal::<Fp8>(&kvw.v_wide, &kvw.v_fp8, kvw.v_proj_frac));
        }
        out.push(harvest_chained_reveal::<Bf16>(&f.n1_wide, &f.n1_bf16, f.frac_wide));
    }
    // Shared master casts (once), per head (Wq, Wo) then per group (Wk, Wv).
    for h in 0..nq {
        out.push(harvest_chained_reveal::<Fp8>(&mw.master_q[h], &mw.wq_fp8[h], mf));
        out.push(harvest_chained_reveal::<Fp8>(&mw.master_o[h], &mw.wo_fp8[h], mf));
    }
    for g in 0..nkv {
        out.push(harvest_chained_reveal::<Fp8>(&mw.master_k[g], &mw.wk_fp8[g], mf));
        out.push(harvest_chained_reveal::<Fp8>(&mw.master_v[g], &mw.wv_fp8[g], mf));
    }
}

/// Verifier for the batched faithful GQA attention block SGD step. `ps[b]` is
/// sequence b's verify params — the fp8-activation scales (`s_a_n1`, `sum_exp_*`,
/// per-seq `rms`, `frac_wide`, …) are data-dependent per sequence, so one struct
/// per sequence; the shared parts (`lr`, `master_frac`, dims, weight scales) are
/// taken from `ps[0]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_faithful_gqa_bwd_sgd_batched_ext(
    ps: &[AttnFaithfulGqaMasterSgdVerify<'_>],
    grad_x_claims: &[EvalClaim<E>],
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnFaithfulGqaBwdSgdBatchedProofExt,
) -> Option<AttnFaithfulGqaBwdSgdBatchedClaims> {
    let bsz = ps.len();
    if bsz == 0 || grad_x_claims.len() != bsz || proof.chains.len() != bsz {
        return None;
    }
    let (nm, nd) = (ps[0].n_model_vars, ps[0].n_dim_vars);
    let (nq, nkv) = (ps[0].n_q_heads, ps[0].n_kv_heads);
    let (mf, lr) = (ps[0].master_frac, ps[0].lr);
    if proof.sgd_o.len() != nq || proof.sgd_q.len() != nq || proof.sgd_k.len() != nkv || proof.sgd_v.len() != nkv {
        return None;
    }
    if proof.cast_q.len() != nq || proof.cast_o.len() != nq || proof.cast_k.len() != nkv || proof.cast_v.len() != nkv {
        return None;
    }

    // Batched SGD splits (shared) — mirror the prover: per head (o, q), per group (k, v).
    let (mut master_o_2, mut master_q_2) = (vec![], vec![]);
    let (mut gwo_seq, mut gwq_seq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (mo2, go) = verify_sgd_update_batched_ext(bsz, lr, &wo_prime[h], transcript, &proof.sgd_o[h])?;
        let (mq2, gq) = verify_sgd_update_batched_ext(bsz, lr, &wq_prime[h], transcript, &proof.sgd_q[h])?;
        master_o_2.push(mo2); master_q_2.push(mq2); gwo_seq.push(go); gwq_seq.push(gq);
    }
    let (mut master_k_2, mut master_v_2) = (vec![], vec![]);
    let (mut gwk_seq, mut gwv_seq) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (mk2, gk) = verify_sgd_update_batched_ext(bsz, lr, &wk_prime[g], transcript, &proof.sgd_k[g])?;
        let (mv2, gv) = verify_sgd_update_batched_ext(bsz, lr, &wv_prime[g], transcript, &proof.sgd_v[g])?;
        master_k_2.push(mk2); master_v_2.push(mv2); gwk_seq.push(gk); gwv_seq.push(gv);
    }

    // Per-sequence chains.
    let mut xs = Vec::with_capacity(bsz);
    let mut grad_outs = Vec::with_capacity(bsz);
    let mut ps_claims = Vec::with_capacity(bsz);
    let mut head_views_all: Vec<Vec<FaithfulGqaHeadViews>> = Vec::with_capacity(bsz);
    let mut group_views_all: Vec<Vec<FaithfulGqaGroupViews>> = Vec::with_capacity(bsz);
    for b in 0..bsz {
        let grad_wo_b: Vec<EvalClaim<E>> = (0..nq).map(|h| gwo_seq[h][b].clone()).collect();
        let grad_wq_b: Vec<EvalClaim<E>> = (0..nq).map(|h| gwq_seq[h][b].clone()).collect();
        let grad_wk_b: Vec<EvalClaim<E>> = (0..nkv).map(|g| gwk_seq[g][b].clone()).collect();
        let grad_wv_b: Vec<EvalClaim<E>> = (0..nkv).map(|g| gwv_seq[g][b].clone()).collect();
        let cc = verify_attn_faithful_gqa_bwd_chain_ext(
            &ps[b], &grad_x_claims[b], &grad_wo_b, &grad_wq_b, &grad_wk_b, &grad_wv_b, transcript, &proof.chains[b],
        )?;
        xs.push(cc.x); grad_outs.push(cc.grad_out); ps_claims.push(cc.p);
        head_views_all.push(cc.head_views); group_views_all.push(cc.group_views);
    }

    // Master casts (shared).
    let (mut master_q, mut master_o) = (vec![], vec![]);
    for h in 0..nq {
        let mut q_views = Vec::with_capacity(2 * bsz);
        let mut o_views = Vec::with_capacity(bsz);
        for b in 0..bsz {
            q_views.push(head_views_all[b][h].wq_fwd.clone());
            q_views.push(head_views_all[b][h].wq_proj.clone());
            o_views.push(head_views_all[b][h].wo.clone());
        }
        let mut mq = crate::cast::verify_chained_multi_ext::<Fp8>(&q_views, nm + nd, mf, transcript, &proof.cast_q[h]).ok()?;
        mq.push(master_q_2[h].clone());
        let mut mo = crate::cast::verify_chained_multi_ext::<Fp8>(&o_views, nd + nm, mf, transcript, &proof.cast_o[h]).ok()?;
        mo.push(master_o_2[h].clone());
        master_q.push(mq); master_o.push(mo);
    }
    let (mut master_k, mut master_v) = (vec![], vec![]);
    for g in 0..nkv {
        let mut k_views = Vec::with_capacity(2 * bsz);
        let mut v_views = Vec::with_capacity(2 * bsz);
        for b in 0..bsz {
            k_views.push(group_views_all[b][g].wk_fwd.clone());
            k_views.push(group_views_all[b][g].wk_proj.clone());
            v_views.push(group_views_all[b][g].wv_fwd.clone());
            v_views.push(group_views_all[b][g].wv_proj.clone());
        }
        let mut mk = crate::cast::verify_chained_multi_ext::<Fp8>(&k_views, nm + nd, mf, transcript, &proof.cast_k[g]).ok()?;
        mk.push(master_k_2[g].clone());
        let mut mv = crate::cast::verify_chained_multi_ext::<Fp8>(&v_views, nm + nd, mf, transcript, &proof.cast_v[g]).ok()?;
        mv.push(master_v_2[g].clone());
        master_k.push(mk); master_v.push(mv);
    }

    Some(AttnFaithfulGqaBwdSgdBatchedClaims { x: xs, grad_out: grad_outs, p: ps_claims, master_q, master_o, master_k, master_v })
}

#[cfg(test)]
mod tests;