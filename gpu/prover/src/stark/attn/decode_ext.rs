//! STARK bet, chatbot perf — the FAITHFUL **GQA decode** attention half: the new
//! token (one query row per q-head) attends per-kv-group committed KV caches. The
//! per-token infer-while-proving unit at real GQA head counts.
//!
//!   n1 = RMSNorm(x);  n1_op = fp8(n1)                              [shared]
//!   per kv-group g: fresh row  V_c_g[pos]=fp8(n1·Wv_g),
//!                              Kᵀ_c_g[:,pos]=fp8(rope_pos(fp8(n1·Wk_g)))
//!   per q-head h (group g=h/group):
//!     Q_h = fp8(rope_pos(fp8(n1·Wq_h)));  scaled = (Q_h·Ktᵀ_c_g)·2^-½ + mask(≤pos)
//!     exp_h = wideexp(scaled);  attn_h = Σⱼ expⱼ·V_c_gⱼ·Wo_h / Σexp
//!   attn = Σ_h attn_h;  x2 = bf16(x + attn)
//! K/V live in COMMITTED fp8 caches (per kv-group); qk/av open them. The fresh row
//! `pos` of each group's cache is BOUND to this token's Wk_g/Wv_g projection (once
//! per group). Only x + Wq/Wk/Wv/Wo + the caches are committed. Single-head is the
//! 1q/1kv case. Faithful primitives (wide-exp, exact requant, RoPE, fp8) shared
//! with the prompt/decode halves at 1 query row.

use crate::attention::{AttentionConfig, FP8_PRODUCT_FRAC_BITS};
use crate::bf16::Bf16;
use crate::cast::{
    self, prove_chained_ext, prove_rescale_chained_ext, verify_chained_ext, verify_rescale_chained_ext_at_scale, CastProof,
    RescaleProof,
};
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs};
use crate::matmul::{matmul, EvalClaim, Matrix};
use crate::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};
use crate::rope::{self, RopeConfig};
use crate::stark::attn::ext::{prove_batch_n_ext, prove_gen_rope_chained_ext, verify_batch_n_ext, verify_gen_rope_chained_ext, BatchTwoProofExt, GenRopeProofExt};
use crate::stark::mlp::ext::{
    prove_chained_matmul_ext, prove_chained_matmul_fused_ext, verify_chained_matmul_ext,
    verify_chained_matmul_fused_ext, ChainedMatmulExtProof,
};
use crate::stark::norm::{prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams};
use crate::stark::requant_ext::{prove_softmax_requant_matrix_ext, verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt};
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
/// The hand-copied serial twin is GONE — `scale::quantized_frac` is the same
/// function, and is where the early exit and the chunked reduction of
/// `docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §5.2 live. Bit-identical
/// (`zkml-reduction/tests/quantized_frac_differential.rs`); an UNKEYED copy also
/// spent its seconds in the profile residue, where nothing could read them.
fn fp8_finest_frac(v: &[Fp8]) -> u32 {
    crate::scale::quantized_frac(v).get()
}
fn dyadic_int(field: B, frac: u32) -> i128 {
    let (sign, mag) = crate::wide::decompose_exact_dyadic::<B>(field, frac, 63).expect("exact dyadic at frac");
    if sign { -(mag as i128) } else { mag as i128 }
}
/// `x` as `n` little-endian GF(p²) bits (0/1).
fn bits(x: usize, n: usize) -> Vec<E> {
    (0..n).map(|i| if (x >> i) & 1 == 1 { crate::goldilocks::lift(B::from(1u64)) } else { crate::goldilocks::lift(B::from(0u64)) }).collect()
}

/// A committed fp8 weight / cache tensor (prover side).
pub struct Cw<'a> {
    pub mat: &'a Matrix<B>,
    pub prover: &'a LigeroProverState<B>,
    pub c: &'a LigeroCommitment,
    pub s: i32,
}

/// A FUSED committed weight-type: per-head field Matrices (for the sumcheck) + ONE
/// commitment over all heads stacked + shared scale + `n_head_vars`. Each head's
/// matmul opens its slice via the head-index prefix.
pub struct FusedW<'a> {
    pub heads: &'a [Matrix<B>],
    pub prover: &'a LigeroProverState<B>,
    pub c: &'a LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}

/// Decode attention inputs: FUSED Wq/Wo (q-heads) + Wk/Wv (kv-heads), and the
/// committed KV caches per kv-head (Ktᵀ_c: dh×S, V_c: S×dh; col/row `pos` = this token).
///
/// `kt_in` / `v_in` are the **INHERITED** caches — the ones this step was handed,
/// before row/column `pos` was overwritten. `kt_c` / `v_c` are the spliced caches
/// the argument actually runs over, i.e. the step's OUTPUT. [`prove_splice_ext`]
/// ties the two; see [`DecodeAttnVerify::kt_in`].
pub struct DecodeAttn<'a> {
    pub wq: FusedW<'a>,
    pub wo: FusedW<'a>,
    pub wk: FusedW<'a>,
    pub wv: FusedW<'a>,
    pub kt_c: &'a [Cw<'a>],
    pub v_c: &'a [Cw<'a>],
    pub kt_in: &'a [Cw<'a>],
    pub v_in: &'a [Cw<'a>],
}

/// fp8 weights + past caches for `forward`.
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
    pub past_kt: &'a [Fp8],
    pub past_v: &'a [Fp8],
}
pub struct DecodeFp8Weights<'a> {
    pub heads: &'a [HeadFp8<'a>],
    pub kv: &'a [KvFp8<'a>],
}

/// Per-kv-group: the spliced committed cache values + the fresh-row projection
/// witness (bound to Wk_g/Wv_g).
pub struct KvWitness {
    pub kt_c_fp8: Vec<Fp8>,
    pub v_c_fp8: Vec<Fp8>,
    pub v_proj_frac: u32,
    pub v_new_wide: Vec<B>,
    pub v_new_fp8: Vec<Fp8>,
    pub k_proj_frac: u32,
    pub k_pre_wide: Vec<B>,
    pub k_pre_fp8: Vec<Fp8>,
    pub k_roped: Vec<B>,
    pub k_new_fp8: Vec<Fp8>,
    pub vf: u32, // finest frac of V_c_g (for the numerator)
}

/// Per-q-head Q projection + scores/softmax + this head's attn output.
pub struct HeadWitness {
    pub g: usize,
    pub q_pre: Matrix<B>,
    pub q_pre_fp8: Vec<Fp8>,
    pub q_pre_wide: Vec<B>,
    pub qk_proj_frac_q: u32,
    pub q_roped: Vec<B>,
    pub q: Matrix<B>,
    pub q_fp8: Vec<Fp8>,
    pub scaled: Vec<B>,
    pub exp_mat: Matrix<B>,
    pub av: Matrix<B>,
    pub u_int: Vec<i128>,
    pub num_frac: u32,
    pub sum_exp_int: Vec<u128>,
    pub sum_exp_field: Vec<B>,
    pub attn_fixed: Vec<B>,
}

pub struct DecodeWitness {
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_cache_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub pos: usize,
    pub rms: RmsNormParams,
    pub s_a_n1: i32,
    pub x_evals: Vec<B>,
    pub x_real: Vec<f64>,
    pub n1_wide: Vec<B>,
    pub n1_bf16: Vec<Bf16>,
    pub frac_wide: u32,
    pub n1_op_fp8: Vec<Fp8>,
    pub rope_out_frac: u32,
    pub rope_c: Vec<B>,
    pub rope_s: Vec<B>,
    pub half: u32,
    pub tables: WideExpTables<B>,
    pub mask: Vec<B>,
    pub attn_frac: u32,
    pub kv: Vec<KvWitness>,
    pub heads: Vec<HeadWitness>,
    pub attn: Vec<B>,
    pub x2_wide: Vec<B>,
    pub x2_out: Vec<Bf16>,
    pub x2_frac: u32,
}

/// Per-q-head proof: attn_h(ρ) → requant → Wo → av (opens V_c_g) → exp → scores →
/// (opens Ktᵀ_c_g) → Q → n1_op (opens Wq_h).
pub struct HeadProofExt {
    pub attn_h_at: E,
    pub requant: SoftmaxRequantProofExt,
    pub wo_matmul: ChainedMatmulExtProof,
    pub av_matmul: ChainedMatmulExtProof,
    pub wide_exp: WideExpMatrixProofExt,
    pub qk_matmul: ChainedMatmulExtProof,
    pub q_cast: CastProof<B, Fp8>,
    pub q_rope: GenRopeProofExt,
    pub q_pre_cast: CastProof<B, Fp8>,
    pub wq_matmul: ChainedMatmulExtProof,
}

/// Per-kv-group fresh-row binding proof: open the cache at row/col `pos` and
/// reduce through the Wv_g/Wk_g projection to n1_op.
pub struct KvBindProofExt {
    pub v_cache_at: E,
    pub v_cache_open: LigeroProofExt,
    pub v_cast: CastProof<B, Fp8>,
    pub wv_matmul: ChainedMatmulExtProof,
    pub k_cache_at: E,
    pub k_cache_open: LigeroProofExt,
    pub k_cast: CastProof<B, Fp8>,
    pub k_rope: GenRopeProofExt,
    pub k_pre_cast: CastProof<B, Fp8>,
    pub wk_matmul: ChainedMatmulExtProof,
}

/// One tensor's SPLICE argument: the four openings of [`prove_splice_ext`].
pub struct SpliceProofExt {
    pub in_r: E,
    pub in_r_open: LigeroProofExt,
    pub out_r: E,
    pub out_r_open: LigeroProofExt,
    pub in_p: E,
    pub in_p_open: LigeroProofExt,
    pub out_p: E,
    pub out_p_open: LigeroProofExt,
}

/// One kv-group's pair of splice arguments (Kᵀ cache, V cache).
pub struct KvSpliceProofExt {
    pub kt: SpliceProofExt,
    pub v: SpliceProofExt,
}

pub struct DecodeAttnProofExt {
    pub x2_cast: CastProof<B, Bf16>,
    pub attn_at: E,
    pub heads: Vec<HeadProofExt>,
    pub binds: Vec<KvBindProofExt>,
    /// Per kv-group, in group order. Empty when the caller ran the UNBOUND
    /// protocol (see [`DecodeAttnVerify::require_cache_splice`]).
    pub splices: Vec<KvSpliceProofExt>,
    pub n1_op_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n1_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// The SEQUENCE-WIDE dynamic scales of the attention half: both are maxima over
/// the whole activation tensor, which is `S × d_model` in a prefill and one row
/// here. A decode step that genuinely continues a prefill must INHERIT the
/// prefill's, not re-reduce over the one row it can see — see
/// [`forward_with_scales`] and `stark::model::decode_ext`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnScales {
    /// `bf16_vec_frac(x).max(1)` — the RMSNorm input frac.
    pub in_frac: u32,
    /// the fp8 operand exponent `cast::rescale_values` picks for `n1`.
    pub s_a_n1: i32,
}

impl DecodeWitness {
    /// The scales this forward ran at (so a next decode step can inherit them).
    pub fn scales(&self) -> AttnScales {
        AttnScales { in_frac: self.rms.in_frac, s_a_n1: self.s_a_n1 }
    }
}

/// [`forward_with_scales`] reducing its own scales, i.e. a decode step that
/// continues nothing.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    x_bf16: &[Bf16],
    w: &DecodeFp8Weights<'_>,
    pos: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_cache_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
) -> DecodeWitness {
    forward_with_scales(x_bf16, w, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads, n_kv_heads, None)
}

/// Build the faithful GQA decode forward + witness. `x_bf16` (1×d_model) is the
/// token residual; per q-head Wq/Wo + per kv-head Wk/Wv (fp8 + scales) + per
/// kv-head past caches. `pos` is the causal decode position.
///
/// `inherit` supplies the sequence-wide dynamic scales instead of reducing them
/// over `x_bf16` / `n1`. `None` reduces, which is what every non-continuing
/// caller wants and is the pre-existing code path verbatim.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_scales(
    x_bf16: &[Bf16],
    w: &DecodeFp8Weights<'_>,
    pos: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_cache_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    inherit: Option<AttnScales>,
) -> DecodeWitness {
    let cfg = decode_rope_cfg(pos, n_dim_vars);
    let (c, s) = cfg.tables::<B>();
    forward_with_rope_tables(
        x_bf16, w, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads, n_kv_heads, inherit, &c, &s,
        9 + cfg.table_frac_bits(),
    )
}

/// **The decode step's RoPE config — THE single definition.** A pure function of
/// the PUBLIC position and head dim: the forward builds its tables from it and
/// [`verify_decode_attn_ext`] DERIVES the same tables rather than reading the
/// prover's, exactly as it derives the causal mask from `pos`.
///
/// Both encode the position. Round 9 derived the mask and left the RoPE tables
/// supplied; see `verify_decode_attn_ext`'s note for the forgery that left open.
pub fn decode_rope_cfg(pos: usize, n_dim_vars: usize) -> RopeConfig {
    RopeConfig::llama_bf16(0, n_dim_vars, pos)
}

/// [`forward_with_scales`] with the rotation handed in instead of derived.
///
/// A malicious prover's forward differs from the honest one in exactly this
/// parameter, so the red-team gates that exercise a forged rotation drive this
/// seam. Nothing else calls it: `forward_with_scales` is this function applied
/// to [`decode_rope_cfg`]`(pos, n_dim_vars)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_with_rope_tables(
    x_bf16: &[Bf16],
    w: &DecodeFp8Weights<'_>,
    pos: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_cache_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    inherit: Option<AttnScales>,
    rope_c_mat: &Matrix<B>,
    rope_s_mat: &Matrix<B>,
    rope_out_frac: u32,
) -> DecodeWitness {
    use crate::stark::layer_ext::bf16_vec_frac;
    let (dm, dh, sc) = (1usize << n_model_vars, 1usize << n_dim_vars, 1usize << n_cache_vars);
    assert_eq!(w.heads.len(), n_q_heads);
    assert_eq!(w.kv.len(), n_kv_heads);
    assert!(n_q_heads % n_kv_heads == 0, "GQA: q heads must be a multiple of kv heads");
    let group = n_q_heads / n_kv_heads;
    let half = (n_dim_vars as u32) / 2;
    let x_evals: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();

    // n1 = RMSNorm(x) (1 row), bf16 + fp8 operand.
    let inf = inherit.map_or_else(|| bf16_vec_frac(x_bf16).max(1), |s| s.in_frac);
    let rms = RmsNormParams { n_col: n_model_vars, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + n_model_vars as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let ss: B = x_evals.iter().map(|&v| v * v).sum();
    let s_field = ss * pow2::<B>(-(n_model_vars as i32)) + eps_field;
    let s_real = x_real.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
    let rm = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
    let rf: B = crate::wide::fixed_point_to_field(false, rm, rms.r_frac);
    let n1_wide: Vec<B> = x_evals.iter().map(|&v| v * rf).collect();
    let frac_wide = inf + rms.r_frac;
    let n1_bf16: Vec<Bf16> = cast::cast_values(&n1_wide, frac_wide);
    let (s_a_n1, n1_op_fp8): (i32, Vec<Fp8>) = match inherit {
        Some(s) => (s.s_a_n1, cast::rescale_values_at(&n1_bf16, s.s_a_n1)),
        None => cast::rescale_values(&n1_bf16, RESCALE_TARGET),
    };
    let n1_op = CastOperand { s_a: s_a_n1, fp8: n1_op_fp8.clone(), mat: Matrix::new(n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), 0, n_model_vars) };

    let (rope_c, rope_s) = (rope_c_mat.evals.clone(), rope_s_mat.evals.clone());
    let proj =|s_w: i32| ProjectionConfig { n_row_vars: 0, n_k_vars: n_model_vars, n_out_vars: n_dim_vars, s_w };

    // Per kv-group: fresh row projection + splice into the past cache.
    let mut kv = Vec::with_capacity(n_kv_heads);
    let mut kt_mats = Vec::with_capacity(n_kv_heads);
    let mut v_mats = Vec::with_capacity(n_kv_heads);
    for g in 0..n_kv_heads {
        let v_proj = mixed::projection_witness::<B, Fp8>(&proj(w.kv[g].s_wv), &n1_op, w.kv[g].wv, None);
        let v_new_fp8 = v_proj.out.clone();
        let k_pre = mixed::projection_witness::<B, Fp8>(&proj(w.kv[g].s_wk), &n1_op, w.kv[g].wk, None);
        let k_pre_mat = Matrix::new(k_pre.out.iter().map(|q| q.to_field::<B>()).collect(), 0, n_dim_vars);
        let k_roped = rope::rope_apply_tables(rope_c_mat, rope_s_mat, &k_pre_mat).evals;
        let k_new_fp8: Vec<Fp8> = cast::cast_values(&k_roped, rope_out_frac);
        let mut v_c_fp8 = w.kv[g].past_v.to_vec();
        for d in 0..dh {
            v_c_fp8[pos * dh + d] = v_new_fp8[d];
        }
        let mut kt_c_fp8 = w.kv[g].past_kt.to_vec();
        for d in 0..dh {
            kt_c_fp8[d * sc + pos] = k_new_fp8[d];
        }
        let vf = fp8_finest_frac(&v_c_fp8);
        kt_mats.push(Matrix::new(kt_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_dim_vars, n_cache_vars));
        v_mats.push(Matrix::new(v_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_cache_vars, n_dim_vars));
        kv.push(KvWitness {
            kt_c_fp8, v_c_fp8, v_proj_frac: v_proj.frac, v_new_wide: v_proj.wide_evals, v_new_fp8,
            k_proj_frac: k_pre.frac, k_pre_wide: k_pre.wide_evals, k_pre_fp8: k_pre.out, k_roped, k_new_fp8, vf,
        });
    }

    let attn_cfg = AttentionConfig::with_causal(n_cache_vars, n_dim_vars, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let mask = causal_mask(pos, sc);

    // Per q-head pass 1: Q, scores, exp, exact integer numerator + per-head num_frac.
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
        let s_wo = w.heads[h].s_wo;
        assert!(s_wo >= 0, "Wo scale must be non-negative for the requant fold");
        let q_proj = mixed::projection_witness::<B, Fp8>(&proj(w.heads[h].s_wq), &n1_op, w.heads[h].wq, None);
        let q_pre = Matrix::new(q_proj.out.iter().map(|q| q.to_field::<B>()).collect(), 0, n_dim_vars);
        let q_roped = rope::rope_apply_tables(rope_c_mat, rope_s_mat, &q_pre).evals;
        let q_fp8: Vec<Fp8> = cast::cast_values(&q_roped, rope_out_frac);
        let q = Matrix::new(q_fp8.iter().map(|x| x.to_field::<B>()).collect(), 0, n_dim_vars);

        let scores = matmul(&q, &kt_mats[g]); // 1×S
        let mut scaled = vec![B::from(0u64); sc];
        for j in 0..sc {
            scaled[j] = scores.evals[j] * pow2::<B>(-(half as i32)) + mask[j];
        }
        let (_m, digits) = crate::wide_exp::score_digits(&scaled, &attn_cfg.exp_cfg);
        let mut exp_int = vec![0u64; sc];
        let mut sum_exp_raw: u128 = 0;
        for j in 0..sc {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[j] = e;
            sum_exp_raw += e as u128;
        }
        let exp_mat = Matrix::new(exp_int.iter().map(|&e| B::from(e)).collect(), 0, n_cache_vars);
        let sum_exp_int = vec![sum_exp_raw << (s_wo as u32)];
        let sum_exp_field = vec![B::from(sum_exp_int[0] as u64)];
        let av = matmul(&exp_mat, &v_mats[g]); // 1×dh

        let wf = fp8_finest_frac(w.heads[h].wo);
        let num_frac = kv[g].vf + wf;
        let v_int: Vec<i128> = v_mats[g].evals.iter().map(|&f| dyadic_int(f, kv[g].vf)).collect();
        let wo_int: Vec<i128> = w.heads[h].wo.iter().map(|q| dyadic_int(q.to_field::<B>(), wf)).collect();
        let mut av_int = vec![0i128; dh];
        for d in 0..dh {
            av_int[d] = (0..sc).map(|j| (exp_int[j] as i128) * v_int[j * dh + d]).sum();
        }
        let mut u_int = vec![0i128; dm];
        for c in 0..dm {
            u_int[c] = (0..dh).map(|d| av_int[d] * wo_int[d * dm + c]).sum();
        }
        attn_frac = attn_frac.max(num_frac);
        tmp.push(HeadTmp { g, q_proj, q_pre, q_roped, q_fp8, q, scaled, exp_mat, av, u_int, num_frac, sum_exp_int, sum_exp_field });
    }

    // Pass 2: requant each head at the shared attn_frac; sum into attn.
    let mut heads = Vec::with_capacity(n_q_heads);
    let mut attn = vec![B::from(0u64); dm];
    let inv2 = pow2::<B>(-(attn_frac as i32));
    for t in tmp {
        let up = attn_frac - t.num_frac;
        let d = t.sum_exp_int[0] as i128;
        let mut attn_fixed = vec![B::from(0u64); dm];
        for c in 0..dm {
            let qv = crate::stark::requant_ext::round_div_i128(t.u_int[c] << up, d);
            let val = if qv >= 0 { B::from(qv as u64) * inv2 } else { -B::from((-qv) as u64) * inv2 };
            attn_fixed[c] = val;
            attn[c] += val;
        }
        heads.push(HeadWitness {
            g: t.g, q_pre: t.q_pre, q_pre_fp8: t.q_proj.out, q_pre_wide: t.q_proj.wide_evals,
            qk_proj_frac_q: t.q_proj.frac, q_roped: t.q_roped, q: t.q, q_fp8: t.q_fp8, scaled: t.scaled,
            exp_mat: t.exp_mat, av: t.av, u_int: t.u_int, num_frac: t.num_frac, sum_exp_int: t.sum_exp_int,
            sum_exp_field: t.sum_exp_field, attn_fixed,
        });
    }

    let x2_frac = attn_frac;
    let x2_wide: Vec<B> = (0..dm).map(|i| x_evals[i] + attn[i]).collect();
    let x2_out: Vec<Bf16> = cast::cast_values(&x2_wide, x2_frac);

    DecodeWitness {
        n_model_vars, n_dim_vars, n_cache_vars, n_q_heads, n_kv_heads, pos, rms, s_a_n1, x_evals, x_real, n1_wide,
        n1_bf16, frac_wide, n1_op_fp8, rope_out_frac, rope_c, rope_s, half, tables, mask, attn_frac, kv, heads, attn,
        x2_wide, x2_out, x2_frac,
    }
}

/// Reduce one q-head's attn_h(ρ) claim to its n1_op_Q claim (opens Wq_h/Wo_h and
/// the committed group caches Ktᵀ_c_g/V_c_g).
#[allow(clippy::too_many_arguments)]
fn prove_head_ext(
    pcs: &LigeroPcs,
    wit: &DecodeWitness,
    w: &DecodeAttn<'_>,
    h: usize,
    n1_op_mat: &Matrix<B>,
    attn_h_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, HeadProofExt) {
    let (nm, nd, nc) = (wit.n_model_vars, wit.n_dim_vars, wit.n_cache_vars);
    let hw = &wit.heads[h];
    let g = hw.g;

    let (u_claim, requant) = prove_softmax_requant_matrix_ext(
        &hw.u_int, &hw.sum_exp_int, &hw.sum_exp_field, wit.attn_frac, hw.num_frac, 0, nm, attn_h_claim, transcript,
    );
    let (av_claim, wo_matmul) = prove_chained_matmul_fused_ext(
        pcs, &hw.av, &w.wo.heads[h], w.wo.prover, &bits(h, w.wo.n_head_vars), &u_claim, transcript,
    );
    let (exp_claim, av_matmul) = prove_chained_matmul_ext(pcs, &hw.exp_mat, w.v_c[g].mat, w.v_c[g].prover, &av_claim, transcript);
    let (scaled_claim, wide_exp) = prove_wide_exp_matrix_ext(&hw.scaled, 0, nc, &wit.tables, &exp_claim, transcript);
    let mask_at = eval_base_at_ext(&wit.mask, &scaled_claim.point);
    let scores_claim = EvalClaim { point: scaled_claim.point.clone(), value: (scaled_claim.value - mask_at) * lift(pow2::<B>(wit.half as i32)) };
    let (q_claim, qk_matmul) = prove_chained_matmul_ext(pcs, &hw.q, w.kt_c[g].mat, w.kt_c[g].prover, &scores_claim, transcript);

    let (q_roped_claim, q_cast) = prove_chained_ext::<Fp8>(&hw.q_roped, &hw.q_fp8, nd, wit.rope_out_frac, &q_claim, transcript);
    let (q_pre_claim, q_rope) = prove_gen_rope_chained_ext(&hw.q_pre, &wit.rope_c, &wit.rope_s, &q_roped_claim, transcript);
    let (q_pre_wide_claim, q_pre_cast) = prove_chained_ext::<Fp8>(&hw.q_pre_wide, &hw.q_pre_fp8, nd, hw.qk_proj_frac_q, &q_pre_claim, transcript);
    let q_prod = unscale(q_pre_wide_claim, wit.s_a_n1 + w.wq.s);
    let (n1_op_q, wq_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wq.heads[h], w.wq.prover, &bits(h, w.wq.n_head_vars), &q_prod, transcript,
    );

    (n1_op_q, HeadProofExt { attn_h_at: attn_h_claim.value, requant, wo_matmul, av_matmul, wide_exp, qk_matmul, q_cast, q_rope, q_pre_cast, wq_matmul })
}

// ---------------------------------------------------------------------------
// THE CACHE SPLICE ARGUMENT — the decode step's INPUT→OUTPUT link.
// ---------------------------------------------------------------------------

/// `eq(r, bin(x))` — the multilinear indicator of the boolean point `x`.
fn eq_at_bits(r: &[E], x: usize) -> E {
    let one = crate::goldilocks::lift(B::from(1u64));
    r.iter().enumerate().fold(one, |acc, (i, ri)| acc * if (x >> i) & 1 == 1 { *ri } else { one - *ri })
}

/// The two Fiat–Shamir points a splice check is tested at, plus `eq(r_c; pos)`.
///
/// `cache_first` says which half of the MLE point the cache axis occupies: the
/// convention in this file is `point = [column-vars ‖ row-vars]`, so the `dh × S`
/// `Kᵀ` cache takes `true` and the `S × dh` `V` cache takes `false` — the same
/// split [`prove_bind_ext`] already uses for its fresh-row openings.
fn splice_points(pos: usize, nc: usize, nd: usize, cache_first: bool, t: &mut Transcript) -> (Vec<E>, Vec<E>, E) {
    let r_d: Vec<E> = (0..nd).map(|_| challenge_goldilocks2(t)).collect();
    let r_c: Vec<E> = (0..nc).map(|_| challenge_goldilocks2(t)).collect();
    let join = |c: &[E], d: &[E]| -> Vec<E> {
        if cache_first {
            c.iter().chain(d).copied().collect()
        } else {
            d.iter().chain(c).copied().collect()
        }
    };
    (join(&r_c, &r_d), join(&bits(pos, nc), &r_d), eq_at_bits(&r_c, pos))
}

/// **THE SPLICE: the OUT cache is the IN cache with row `pos` overwritten, and
/// NOTHING else touched.**
///
/// This is the half of the decode chain that lives in the ARGUMENT. Without it
/// the cache the sum-checks run over is a tensor this step's prover freshly
/// commits, so slots `0..pos` — every token of the context — are free variables:
/// pick any past K/V, splice an honest fresh row over slot `pos`, and the whole
/// step proves and verifies against a context that never happened. That was the
/// decode path's killer defect (`REDTEAM_ROUND9.md` §5b, and the live-row half of
/// `stark::model::decode_ext::tests::a_cache_row_the_prefill_never_produced_is_refused_live_or_masked`,
/// which used to ASSERT the forgery verified).
///
/// # The identity, and why four openings settle it
///
/// Write `D = OUT − IN`. "They agree off row `pos`" is exactly
///
/// ```text
///   D(x_c, x_d) == eq(x_c; pos) · D(pos, x_d)      as polynomials
/// ```
///
/// — at `x_c = pos` both sides are `D(pos, x_d)`; at any other boolean `x_c` the
/// right side is 0, so the identity forces `D` to vanish there. Both sides are
/// multilinear, so one Fiat–Shamir point decides it by Schwartz–Zippel. The four
/// openings are `IN`/`OUT` at the random point and `IN`/`OUT` at the same point
/// with the cache half pinned to `bin(pos)`.
///
/// Row `pos` itself is deliberately UNCONSTRAINED here — [`prove_bind_ext`] is
/// what ties it to this token's `Wk`/`Wv` projection, and duplicating that would
/// be a second, weaker copy of a check that already exists.
///
/// # What this does NOT do
///
/// It says nothing about WHOSE cache `IN` is: it binds a step to *its own*
/// declared input. The other half is root equality against the previous step's
/// declared output, which is caller-side —
/// `stark::model::decode_ext::continues`, mirroring
/// `resident::model::train_sound::chains`. Neither half means anything alone.
///
/// `ponytail:` four PCS openings per tensor per kv-group per layer, i.e. eight
/// per group — the decode path is example/test-only, so this is not on a
/// measured critical path. If it ever is, the cheap upgrade is to batch all
/// `2·G·L` of them into one opening at a single squeezed point (the points are
/// independent of each other, only of the roots).
fn prove_splice_ext(
    pcs: &LigeroPcs,
    c_in: &Cw<'_>,
    c_out: &Cw<'_>,
    pos: usize,
    nc: usize,
    nd: usize,
    cache_first: bool,
    t: &mut Transcript,
) -> SpliceProofExt {
    let (p_r, p_p, _) = splice_points(pos, nc, nd, cache_first, t);
    let (in_r, in_r_open) = pcs.open_ext(c_in.prover, &p_r, t);
    let (out_r, out_r_open) = pcs.open_ext(c_out.prover, &p_r, t);
    let (in_p, in_p_open) = pcs.open_ext(c_in.prover, &p_p, t);
    let (out_p, out_p_open) = pcs.open_ext(c_out.prover, &p_p, t);
    SpliceProofExt { in_r, in_r_open, out_r, out_r_open, in_p, in_p_open, out_p, out_p_open }
}

/// Verifier for [`prove_splice_ext`].
#[allow(clippy::too_many_arguments)]
fn verify_splice_ext(
    pcs: &LigeroPcs,
    c_in: &LigeroCommitment,
    c_out: &LigeroCommitment,
    pos: usize,
    nc: usize,
    nd: usize,
    cache_first: bool,
    t: &mut Transcript,
    pr: &SpliceProofExt,
) -> bool {
    let (p_r, p_p, eq) = splice_points(pos, nc, nd, cache_first, t);
    let n = nc + nd;
    pcs.verify_ext(c_in, &p_r, pr.in_r, &pr.in_r_open, n, t)
        && pcs.verify_ext(c_out, &p_r, pr.out_r, &pr.out_r_open, n, t)
        && pcs.verify_ext(c_in, &p_p, pr.in_p, &pr.in_p_open, n, t)
        && pcs.verify_ext(c_out, &p_p, pr.out_p, &pr.out_p_open, n, t)
        && pr.out_r - pr.in_r == eq * (pr.out_p - pr.in_p)
}

/// Fresh-row binding for one kv-group: open the committed cache at row/col `pos`
/// (challenge point) and reduce through Wv_g/Wk_g to n1_op. Returns (n1_op_V, n1_op_K).
#[allow(clippy::too_many_arguments)]
fn prove_bind_ext(
    pcs: &LigeroPcs,
    wit: &DecodeWitness,
    w: &DecodeAttn<'_>,
    g: usize,
    n1_op_mat: &Matrix<B>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, KvBindProofExt) {
    let (nm, nd, nc) = (wit.n_model_vars, wit.n_dim_vars, wit.n_cache_vars);
    let kvw = &wit.kv[g];

    // V-bind: open V_c_g at row pos, reduce to n1_op_V (opens Wv_g).
    let q_v: Vec<E> = (0..nd).map(|_| challenge_goldilocks2(transcript)).collect();
    let v_point: Vec<E> = q_v.iter().copied().chain(bits(wit.pos, nc)).collect();
    let (v_cache_at, v_cache_open) = pcs.open_ext(w.v_c[g].prover, &v_point, transcript);
    let v_new_claim = EvalClaim { point: q_v, value: v_cache_at };
    let (v_wide_claim, v_cast) = prove_chained_ext::<Fp8>(&kvw.v_new_wide, &kvw.v_new_fp8, nd, kvw.v_proj_frac, &v_new_claim, transcript);
    let v_prod = unscale(v_wide_claim, wit.s_a_n1 + w.wv.s);
    let (n1_op_v, wv_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wv.heads[g], w.wv.prover, &bits(g, w.wv.n_head_vars), &v_prod, transcript,
    );

    // K-bind: open Ktᵀ_c_g at col pos, reduce (rope) to n1_op_K (opens Wk_g).
    let q_k: Vec<E> = (0..nd).map(|_| challenge_goldilocks2(transcript)).collect();
    let k_point: Vec<E> = bits(wit.pos, nc).into_iter().chain(q_k.iter().copied()).collect();
    let (k_cache_at, k_cache_open) = pcs.open_ext(w.kt_c[g].prover, &k_point, transcript);
    let k_new_claim = EvalClaim { point: q_k, value: k_cache_at };
    let (k_roped_claim, k_cast) = prove_chained_ext::<Fp8>(&kvw.k_roped, &kvw.k_new_fp8, nd, wit.rope_out_frac, &k_new_claim, transcript);
    let (k_pre_claim, k_rope) = prove_gen_rope_chained_ext(&Matrix::new(kvw.k_pre_fp8.iter().map(|q| q.to_field::<B>()).collect(), 0, nd), &wit.rope_c, &wit.rope_s, &k_roped_claim, transcript);
    let (k_pre_wide_claim, k_pre_cast) = prove_chained_ext::<Fp8>(&kvw.k_pre_wide, &kvw.k_pre_fp8, nd, kvw.k_proj_frac, &k_pre_claim, transcript);
    let k_prod = unscale(k_pre_wide_claim, wit.s_a_n1 + w.wk.s);
    let (n1_op_k, wk_matmul) = prove_chained_matmul_fused_ext(
        pcs, n1_op_mat, &w.wk.heads[g], w.wk.prover, &bits(g, w.wk.n_head_vars), &k_prod, transcript,
    );

    (n1_op_v, n1_op_k, KvBindProofExt { v_cache_at, v_cache_open, v_cast, wv_matmul, k_cache_at, k_cache_open, k_cast, k_rope, k_pre_cast, wk_matmul })
}

/// Prover: reduce a claim on `x2 = x + attn` to a claim on the `x` residual anchor.
pub fn prove_decode_attn_ext(
    pcs: &LigeroPcs,
    wit: &DecodeWitness,
    w: &DecodeAttn<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, DecodeAttnProofExt) {
    let (nm, nd, nc) = (wit.n_model_vars, wit.n_dim_vars, wit.n_cache_vars);
    for c in [w.wq.c, w.wk.c, w.wv.c, w.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    for c in w.kt_c.iter().chain(w.v_c) {
        MultilinearPcs::<B>::absorb_commitment(pcs, c.c, transcript);
    }
    // THE CHAINED PROTOCOL. Empty `kt_in`/`v_in` runs the UNCHAINED one — the
    // protocol that existed before the splice argument, transcript-byte-identical
    // to it, under which the context is the prover's to choose. Same shape as
    // `TrainStepCommitments::next` being an `Option`, and for the same reason: a
    // fingerprint does not move until a caller opts in.
    //
    // The INHERITED roots absorb LAST and BEFORE the first challenge, exactly as
    // `resident::model::train_sound::seed_transcript` absorbs `next`: the splice
    // points are squeezed from this seed, so a prover who committed after seeing
    // them could commit any tensor that merely AGREES at those points.
    let splices: Vec<KvSpliceProofExt> = if w.kt_in.is_empty() {
        Vec::new()
    } else {
        for c in w.kt_in.iter().chain(w.v_in) {
            MultilinearPcs::<B>::absorb_commitment(pcs, c.c, transcript);
        }
        (0..wit.n_kv_heads)
            .map(|g| KvSpliceProofExt {
                kt: prove_splice_ext(pcs, &w.kt_in[g], &w.kt_c[g], wit.pos, nc, nd, true, transcript),
                v: prove_splice_ext(pcs, &w.v_in[g], &w.v_c[g], wit.pos, nc, nd, false, transcript),
            })
            .collect()
    };
    let n1_op_mat = Matrix::new(wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), 0, nm);

    let (wide2, x2_cast) = prove_chained_ext::<Bf16>(&wit.x2_wide, &wit.x2_out, nm, wit.x2_frac, x2_claim, transcript);
    let attn_at = eval_base_at_ext(&wit.attn, &wide2.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - attn_at };

    // attn = Σ_h attn_h: reveal each attn_h(ρ), reduce each head's Q path.
    let mut n1_op_q: Vec<EvalClaim<E>> = Vec::with_capacity(wit.n_q_heads);
    let mut head_proofs = Vec::with_capacity(wit.n_q_heads);
    for h in 0..wit.n_q_heads {
        let attn_h_at = eval_base_at_ext(&wit.heads[h].attn_fixed, &wide2.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_h_at));
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: attn_h_at };
        let (claim, hp) = prove_head_ext(pcs, wit, w, h, &n1_op_mat, &attn_h_claim, transcript);
        n1_op_q.push(claim);
        head_proofs.push(hp);
    }

    // Per kv-group: fresh-row binding → n1_op_V / n1_op_K.
    let mut n1_op_kv: Vec<EvalClaim<E>> = Vec::with_capacity(2 * wit.n_kv_heads);
    let mut binds = Vec::with_capacity(wit.n_kv_heads);
    for g in 0..wit.n_kv_heads {
        let (n1_op_v, n1_op_k, bp) = prove_bind_ext(pcs, wit, w, g, &n1_op_mat, transcript);
        n1_op_kv.push(n1_op_v);
        n1_op_kv.push(n1_op_k);
        binds.push(bp);
    }

    let all: Vec<EvalClaim<E>> = n1_op_q.into_iter().chain(n1_op_kv).collect();
    let (n1_op_claim, n1_op_batch) = prove_batch_n_ext(&n1_op_mat.evals, nm, &all, transcript);
    let (n1_claim, rescale) = prove_rescale_chained_ext::<Bf16, Fp8>(&wit.n1_bf16, wit.s_a_n1, &wit.n1_op_fp8, nm, &n1_op_claim, transcript);
    let (wide_claim, n1_cast) = prove_chained_ext::<Bf16>(&wit.n1_wide, &wit.n1_bf16, nm, wit.frac_wide, &n1_claim, transcript);
    let (x_b, rmsnorm) = prove_rmsnorm_matrix_chained_ext(&wit.x_evals, &wit.x_real, &wit.rms, 0, &wide_claim, transcript);
    let (x_claim, x_batch) = prove_batch_n_ext(&wit.x_evals, nm, &[x_a, x_b], transcript);

    (x_claim, DecodeAttnProofExt { x2_cast, attn_at, heads: head_proofs, binds, splices, n1_op_batch, rescale, n1_cast, rmsnorm, x_batch })
}

/// A fused committed weight-type (verifier side): commitment + shared scale +
/// head-index var count.
pub struct FusedWV<'a> {
    pub c: &'a LigeroCommitment,
    pub s: i32,
    pub n_head_vars: usize,
}

/// Public verifier inputs.
pub struct DecodeAttnVerify<'a> {
    pub wq: FusedWV<'a>,
    pub wo: FusedWV<'a>,
    pub wk: FusedWV<'a>,
    pub wv: FusedWV<'a>,
    pub kt_c: &'a [&'a LigeroCommitment],
    pub v_c: &'a [&'a LigeroCommitment],
    /// **THE INPUT SIDE OF THE STEP.** The caches this step INHERITED, which the
    /// verifier is HANDED rather than told about by the witness: `kt_c` / `v_c`
    /// above are the step's OUTPUT, and [`prove_splice_ext`] is what says the two
    /// differ in row `pos` alone. A verifier that reads only the output roots is
    /// verifying a step over whatever context the prover felt like committing.
    pub kt_in: &'a [&'a LigeroCommitment],
    pub v_in: &'a [&'a LigeroCommitment],
    /// `false` runs the UNBOUND protocol — the one that existed before the splice
    /// argument, under which slots `0..pos` of the cache are the prover's to
    /// choose. Only [`crate::stark::model::decode_ext::DecodePolicy::WEAKER_UNCHECKED`]
    /// sets it, and only so the gates can show what the binding buys.
    pub require_cache_splice: bool,
    pub s_a_n1: i32,
    pub rms: RmsNormParams,
    pub pos: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_cache_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub x2_frac: u32,
    pub frac_wide: u32,
    pub qk_proj_frac_q: &'a [u32],
    pub v_proj_frac: &'a [u32],
    pub k_proj_frac: &'a [u32],
    pub sum_exp_int: &'a [Vec<u128>],
    pub sum_exp_field: &'a [Vec<B>],
    pub attn_frac: u32,
}

/// **The causal mask, DERIVED from `pos`.** One definition, used by the prover to
/// build it and by the verifier to re-derive it.
///
/// It used to be a `&[B]` field on `DecodeAttnVerify`, i.e. prover-supplied
/// public data. Every existing gate on it checked that swapping the mask under a
/// finished proof was refused, which is true and beside the point: a malicious
/// PROVER never has to swap anything, because it hands the verifier the mask it
/// ran the forward with. A mask that admits `j > pos` lets a decode step attend
/// to cache rows the sequence has not reached.
///
/// The verifier does not need the mask supplied, because `pos` and the cache
/// width already determine it. Deriving it makes the attack unrepresentable
/// rather than detected.
pub fn causal_mask(pos: usize, sc: usize) -> Vec<B> {
    let off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    (0..sc).map(|j| if j > pos { -off } else { B::from(0u64) }).collect()
}

/// **The RoPE rotation, DERIVED from `pos`.** The verifier's own copy of the
/// tables the forward rotated Q and the fresh K row with, built once per
/// attention half from [`decode_rope_cfg`].
///
/// These used to be `rope_c` / `rope_s` / `rope_out_frac` on
/// [`DecodeAttnVerify`], read straight out of the prover's witness — the same
/// shape the causal mask had before `acf14dc`, and the same defect. Red team
/// round 10 ran a whole decode step under the IDENTITY rotation (`C ≡ 1`,
/// `S ≡ 0`, i.e. RoPE switched off) and this verifier ACCEPTED it: the fresh K
/// row written into the cache at slot `pos` carried no position at all, while
/// the cache it was scored against held rows rotated for theirs. `pos` and the
/// head dim already determine the rotation, so the verifier builds it.
struct DerivedRope {
    c: Vec<B>,
    s: Vec<B>,
    out_frac: u32,
}

fn verify_head_ext(
    pcs: &LigeroPcs,
    p: &DecodeAttnVerify<'_>,
    mask: &[B],
    rope: &DerivedRope,
    tables: &WideExpTables<B>,
    h: usize,
    attn_h_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &HeadProofExt,
) -> Option<EvalClaim<E>> {
    let (nm, nd, nc) = (p.n_model_vars, p.n_dim_vars, p.n_cache_vars);
    let group = p.n_q_heads / p.n_kv_heads;
    let g = h / group;
    // The decode denominator is `Σⱼexp · 2^s_wo` over the CACHE width (see the
    // tie below), so the ceiling is `2^n_cache_vars · 2^out_frac_bits · 2^s_wo`.
    let max_d = denominator_ceiling_scaled(1usize << nc, &tables.cfg, p.wo.s)?;
    let u_claim = verify_softmax_requant_matrix_ext(&p.sum_exp_int[h], &p.sum_exp_field[h], max_d, p.attn_frac, 0, nm, attn_h_claim, transcript, &proof.requant)?;
    let av_claim = verify_chained_matmul_fused_ext(
        pcs, 0, nd, nm, p.wo.c, &bits(h, p.wo.n_head_vars), &u_claim, transcript, &proof.wo_matmul,
    )?;
    let exp_claim = verify_chained_matmul_ext(pcs, 0, nc, nd, p.v_c[g], &av_claim, transcript, &proof.av_matmul)?;
    let (scaled_claim, exp_row_sums) = verify_wide_exp_matrix_ext(0, nc, tables, &exp_claim, transcript, &proof.wide_exp)?;
    // Bind D = Σⱼexp·2^s_wo (the softmax normalizer is the true exp sum).
    if exp_row_sums[0] * pow2::<B>(p.wo.s) != p.sum_exp_field[h][0] {
        return None;
    }
    let mask_at = eval_base_at_ext(mask, &scaled_claim.point);
    let scores_claim = EvalClaim { point: scaled_claim.point.clone(), value: (scaled_claim.value - mask_at) * lift(pow2::<B>(crate::stark::attn::faithful_ext::half_spec(nd) as i32)) };
    let q_claim = verify_chained_matmul_ext(pcs, 0, nd, nc, p.kt_c[g], &scores_claim, transcript, &proof.qk_matmul)?;
    let q_roped_claim = verify_chained_ext::<Fp8>(&q_claim, nd, rope.out_frac, transcript, &proof.q_cast).ok()?;
    let q_pre_claim = verify_gen_rope_chained_ext(nd, &rope.c, &rope.s, &q_roped_claim, transcript, &proof.q_rope)?;
    let q_pre_wide_claim = verify_chained_ext::<Fp8>(&q_pre_claim, nd, p.qk_proj_frac_q[h], transcript, &proof.q_pre_cast).ok()?;
    let q_prod = unscale(q_pre_wide_claim, p.s_a_n1 + p.wq.s);
    verify_chained_matmul_fused_ext(pcs, 0, nm, nd, p.wq.c, &bits(h, p.wq.n_head_vars), &q_prod, transcript, &proof.wq_matmul)
}

fn verify_bind_ext(
    pcs: &LigeroPcs,
    p: &DecodeAttnVerify<'_>,
    rope: &DerivedRope,
    g: usize,
    transcript: &mut Transcript,
    proof: &KvBindProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (nm, nd, nc) = (p.n_model_vars, p.n_dim_vars, p.n_cache_vars);
    // V-bind.
    let q_v: Vec<E> = (0..nd).map(|_| challenge_goldilocks2(transcript)).collect();
    let v_point: Vec<E> = q_v.iter().copied().chain(bits(p.pos, nc)).collect();
    if !pcs.verify_ext(p.v_c[g], &v_point, proof.v_cache_at, &proof.v_cache_open, nd + nc, transcript) {
        return None;
    }
    let v_new_claim = EvalClaim { point: q_v, value: proof.v_cache_at };
    let v_wide_claim = verify_chained_ext::<Fp8>(&v_new_claim, nd, p.v_proj_frac[g], transcript, &proof.v_cast).ok()?;
    let v_prod = unscale(v_wide_claim, p.s_a_n1 + p.wv.s);
    let n1_op_v = verify_chained_matmul_fused_ext(
        pcs, 0, nm, nd, p.wv.c, &bits(g, p.wv.n_head_vars), &v_prod, transcript, &proof.wv_matmul,
    )?;
    // K-bind.
    let q_k: Vec<E> = (0..nd).map(|_| challenge_goldilocks2(transcript)).collect();
    let k_point: Vec<E> = bits(p.pos, nc).into_iter().chain(q_k.iter().copied()).collect();
    if !pcs.verify_ext(p.kt_c[g], &k_point, proof.k_cache_at, &proof.k_cache_open, nc + nd, transcript) {
        return None;
    }
    let k_new_claim = EvalClaim { point: q_k, value: proof.k_cache_at };
    let k_roped_claim = verify_chained_ext::<Fp8>(&k_new_claim, nd, rope.out_frac, transcript, &proof.k_cast).ok()?;
    let k_pre_claim = verify_gen_rope_chained_ext(nd, &rope.c, &rope.s, &k_roped_claim, transcript, &proof.k_rope)?;
    let k_pre_wide_claim = verify_chained_ext::<Fp8>(&k_pre_claim, nd, p.k_proj_frac[g], transcript, &proof.k_pre_cast).ok()?;
    let k_prod = unscale(k_pre_wide_claim, p.s_a_n1 + p.wk.s);
    let n1_op_k = verify_chained_matmul_fused_ext(
        pcs, 0, nm, nd, p.wk.c, &bits(g, p.wk.n_head_vars), &k_prod, transcript, &proof.wk_matmul,
    )?;
    Some((n1_op_v, n1_op_k))
}

/// Verifier for `prove_decode_attn_ext`.
pub fn verify_decode_attn_ext(
    pcs: &LigeroPcs,
    p: &DecodeAttnVerify<'_>,
    x2_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DecodeAttnProofExt,
) -> Option<EvalClaim<E>> {
    let nm = p.n_model_vars;
    // THE VALIDATION PREAMBLE (see `stark::layer_ext`'s note). The decode twin of
    // `stark::attn::faithful_ext::attn_faithful_rows_ok`, minus its chain row: a
    // decode step INHERITS the prefill's sequence-wide scales
    // (`forward_with_scales`), so `rms.in_frac` is deliberately NOT the alphabet
    // frac of this row's own `x` — it is the prefill window's, and what ties it
    // to the prefill is `DecodeModel::continues` plus the committed roots, not a
    // reveal in this proof. See PREAMBLE_PORT.md §residue.
    {
        use crate::stark::layer_ext::{norm_rows_ok, projection_fracs_ok};
        if p.n_kv_heads == 0
            || p.n_q_heads % p.n_kv_heads != 0
            || p.qk_proj_frac_q.len() != p.n_q_heads
            || p.sum_exp_int.len() != p.n_q_heads
            || p.sum_exp_field.len() != p.n_q_heads
            || p.k_proj_frac.len() != p.n_kv_heads
            || p.v_proj_frac.len() != p.n_kv_heads
            || p.kt_c.len() != p.n_kv_heads
            || p.v_c.len() != p.n_kv_heads
            // Empty is the UNCHAINED protocol; anything else must be one per group.
            || (!p.kt_in.is_empty() && p.kt_in.len() != p.n_kv_heads)
            || p.v_in.len() != p.kt_in.len()
            // `bits(pos, nc)` TRUNCATES and `causal_mask(pos, sc)` masks nothing
            // when `pos >= sc`, so an out-of-window position is a step with the
            // causal mask switched off. Same family as the two derivations below:
            // a number the verifier acts on must be in range before it acts.
            || p.pos >= 1usize << p.n_cache_vars
            || p.x2_frac != p.attn_frac
            || p.attn_frac < p.rms.in_frac
            || !norm_rows_ok(&p.rms, p.frac_wide, p.n_model_vars, None)
            || !projection_fracs_ok(p.qk_proj_frac_q, p.s_a_n1, |_| p.wq.s)
            || !projection_fracs_ok(p.k_proj_frac, p.s_a_n1, |_| p.wk.s)
            || !projection_fracs_ok(p.v_proj_frac, p.s_a_n1, |_| p.wv.s)
        {
            return None;
        }
    }
    if proof.heads.len() != p.n_q_heads || proof.binds.len() != p.n_kv_heads {
        return None;
    }
    for c in [p.wq.c, p.wk.c, p.wv.c, p.wo.c] {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    for c in p.kt_c.iter().chain(p.v_c) {
        MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
    }
    // THE SPLICE, before anything else spends the transcript: the caches the
    // sum-checks below run over must be the INHERITED ones with row `pos`
    // overwritten. See `prove_splice_ext`.
    let chained = !p.kt_in.is_empty();
    if p.require_cache_splice && !chained {
        return None;
    }
    if chained {
        if proof.splices.len() != p.n_kv_heads {
            return None;
        }
        for c in p.kt_in.iter().chain(p.v_in) {
            MultilinearPcs::<B>::absorb_commitment(pcs, c, transcript);
        }
        let (nd, nc) = (p.n_dim_vars, p.n_cache_vars);
        for (g, sp) in proof.splices.iter().enumerate() {
            if !verify_splice_ext(pcs, p.kt_in[g], p.kt_c[g], p.pos, nc, nd, true, transcript, &sp.kt)
                || !verify_splice_ext(pcs, p.v_in[g], p.v_c[g], p.pos, nc, nd, false, transcript, &sp.v)
            {
                return None;
            }
        }
    } else if !proof.splices.is_empty() {
        return None;
    }
    let wide2 = verify_chained_ext::<Bf16>(x2_claim, nm, p.x2_frac, transcript, &proof.x2_cast).ok()?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.attn_at));
    let x_a = EvalClaim { point: wide2.point.clone(), value: wide2.value - proof.attn_at };

    // DERIVED, not supplied: `pos` and the cache width already determine the
    // causal mask, so the verifier builds it rather than reading the prover's.
    let mask = causal_mask(p.pos, 1usize << p.n_cache_vars);
    // DERIVED, not supplied: so does it determine the ROTATION. See `DerivedRope`.
    let rope_cfg = decode_rope_cfg(p.pos, p.n_dim_vars);
    let (rc, rs) = rope_cfg.tables::<B>();
    let rope = DerivedRope { c: rc.evals, s: rs.evals, out_frac: 9 + rope_cfg.table_frac_bits() };
    // DERIVED too: the score scale and the wide-exp digit tables are pure
    // functions of the head dim, and were `half` / `tables` on the struct above.
    let tables = crate::stark::attn::faithful_ext::wide_exp_tables_for(p.n_dim_vars);
    let mut n1_op_q: Vec<EvalClaim<E>> = Vec::with_capacity(p.n_q_heads);
    let mut attn_sum = crate::goldilocks::lift(B::from(0u64));
    for h in 0..p.n_q_heads {
        let hp = &proof.heads[h];
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&hp.attn_h_at));
        attn_sum += hp.attn_h_at;
        let attn_h_claim = EvalClaim { point: wide2.point.clone(), value: hp.attn_h_at };
        n1_op_q.push(verify_head_ext(pcs, p, &mask, &rope, &tables, h, &attn_h_claim, transcript, hp)?);
    }
    if attn_sum != proof.attn_at {
        return None;
    }
    let mut n1_op_kv: Vec<EvalClaim<E>> = Vec::with_capacity(2 * p.n_kv_heads);
    for g in 0..p.n_kv_heads {
        let (n1_op_v, n1_op_k) = verify_bind_ext(pcs, p, &rope, g, transcript, &proof.binds[g])?;
        n1_op_kv.push(n1_op_v);
        n1_op_kv.push(n1_op_k);
    }

    let all: Vec<EvalClaim<E>> = n1_op_q.into_iter().chain(n1_op_kv).collect();
    let n1_op_claim = verify_batch_n_ext(nm, &all, transcript, &proof.n1_op_batch)?;
    // A2: bind the operand cast's exponent to the PUBLIC `s_a_n1` this verifier
    // already spends in the `s_a_n1 + w.s` unscale sums — otherwise the prover
    // picks the cast scale out of the proof and collects a free `2^(s'−s)` on
    // the Q/K/V operand. See `cast::verify_rescale_chained_ext_at_scale`.
    let n1_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&n1_op_claim, nm, p.s_a_n1, transcript, &proof.rescale).ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n1_claim, nm, p.frac_wide, transcript, &proof.n1_cast).ok()?;
    let x_b = verify_rmsnorm_matrix_chained_ext(&p.rms, 0, &wide_claim, transcript, &proof.rmsnorm)?;
    verify_batch_n_ext(nm, &[x_a, x_b], transcript, &proof.x_batch)
}

#[cfg(test)]
mod tests;
