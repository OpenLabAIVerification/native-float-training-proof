//! STARK bet, chatbot increment 4 — the FAITHFUL **multi-row (S-query)** MLP half,
//! the SwiGLU counterpart of `stark::attn::faithful_ext`. It reproduces the real
//! `stark::forward` MLP numerics with NO shadow, over S query rows:
//!   n2 = RMSNorm(x2);  n2_op = fp8(n2)
//!   g = bf16(n2_op·Wgate);  u = bf16(n2_op·Wup);  s = SiLU(g)
//!   prod = s⊙u;  prod_op = fp8(bf16(prod));  M = bf16(prod_op·Wdown)
//!   x3 = bf16(x2 + M)
//! Backward reduction (x3 claim → x2 anchor): residual split reveals M, the
//! multi-row MLP spine (`stark::mlp::ext::prove_mlp_spine_mixed_ext` with n_s_vars>0)
//! reduces M to the two n2_op operand claims (gate + up paths, opening
//! Wgate/Wup/Wdown), which fuse and chain back through the fp8 operand rescale,
//! the bf16 cast, and the multi-row RMSNorm to x2. Only x2 (residual) + the three
//! MLP weights are committed; every interior activation is virtual.

use crate::bf16::Bf16;
use crate::cast::{
    self, prove_chained_ext, prove_rescale_chained_ext, verify_chained_ext, verify_rescale_chained_ext_at_scale, CastProof,
    RescaleProof,
};
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hadamard::hadamard;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState};
use crate::stark::mlp::base::silu_ref;
use crate::lookup::Table;
use crate::matmul::{EvalClaim, Matrix};
use crate::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};
use crate::stark::attn::ext::{prove_batch_n_ext, verify_batch_n_ext, BatchTwoProofExt};
use crate::stark::layer_ext::bf16_vec_frac;
use crate::stark::mlp::ext::{
    prove_mlp_spine_mixed_ext, verify_mlp_spine_mixed_ext, MlpSpineProofExt, MlpSpineVerifyWeightsExt,
    MlpSpineWeightsExt,
};
use crate::stark::mlp::base::MlpSpineWitness;
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Finest fractional bits over a bf16 slice (max `-k`), the frac at which every
/// element is an exact dyadic.
fn bf16_finest_frac(v: &[Bf16]) -> u32 {
    v.iter()
        .map(|b| {
            let (_, m, k) = b.dyadic();
            if m != 0 && k < 0 {
                (-k) as u32
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0)
}

/// A committed fp8 MLP weight (prover side).
pub struct Cw<'a> {
    pub mat: &'a Matrix<B>,
    pub prover: &'a LigeroProverState<B>,
    pub c: &'a LigeroCommitment,
    pub s: i32,
}

/// The committed MLP weights (prover side).
pub struct MlpWeights<'a> {
    pub gate: &'a Cw<'a>,
    pub up: &'a Cw<'a>,
    pub down: &'a Cw<'a>,
}

/// fp8 weight values (for `forward`).
pub struct MlpFp8Weights<'a> {
    pub gate: &'a [Fp8],
    pub s_gate: i32,
    pub up: &'a [Fp8],
    pub s_up: i32,
    pub down: &'a [Fp8],
    pub s_down: i32,
}

/// The full witness of the faithful multi-row MLP forward.
pub struct MlpFaithfulWitness {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub rms2: RmsNormParams,
    // RMSNorm2 + operand
    pub x2_evals: Vec<B>,
    pub x2_real: Vec<f64>,
    pub n2_wide: Vec<B>, // x2·r
    pub n2_bf16: Vec<Bf16>,
    pub frac_wide: u32,
    pub n2_op_fp8: Vec<Fp8>,
    pub n2_op_mat: Matrix<B>,
    pub s_a_n2: i32,
    // gate / up
    pub gate_wide: Vec<B>,
    pub g_bf16: Vec<Bf16>,
    pub up_wide: Vec<B>,
    pub u_bf16: Vec<Bf16>,
    pub g_field: Vec<B>,
    pub table: Table<B>,
    pub silu_mat: Matrix<B>,
    pub up_mat: Matrix<B>,
    // prod / down
    pub prod: Matrix<B>,
    pub prod_frac: u32,
    pub p_bf16: Vec<Bf16>,
    pub prod_op_fp8: Vec<Fp8>,
    pub prod_op_mat: Matrix<B>,
    pub s_a_prod: i32,
    pub down_wide: Vec<B>,
    pub m_bf16: Vec<Bf16>,
    pub m_field: Vec<B>,
    // residual
    pub x3_wide: Vec<B>,
    pub x3_out: Vec<Bf16>,
    pub x3_frac: u32,
}

pub struct MlpFaithfulProofExt {
    pub x3_cast: CastProof<B, Bf16>,
    pub m_at: E,
    pub mlp: MlpSpineProofExt,
    pub n2_batch: BatchTwoProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub n2_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
    pub x2_batch: BatchTwoProofExt,
}

/// The SEQUENCE-WIDE dynamic scales of the MLP half. Every one is a maximum over
/// a whole activation tensor, so each is a property of the row WINDOW the
/// forward spans — `S` rows in a prefill, one row in a decode step. A decode
/// step continuing a prefill must inherit them; see [`forward_with_scales`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlpScales {
    /// `bf16_vec_frac(x2).max(1)` — the RMSNorm2 input frac.
    pub in_frac: u32,
    /// the fp8 operand exponent for `n2`.
    pub s_a_n2: i32,
    /// `finest_frac(silu) + finest_frac(up)` — the frac `prod` decodes at.
    pub prod_frac: u32,
    /// the fp8 operand exponent for `prod`.
    pub s_a_prod: i32,
    /// `in_frac.max(finest_frac(M))` — the frac the `x3` residual casts at.
    pub x3_frac: u32,
}

impl MlpFaithfulWitness {
    /// The scales this forward ran at (so a decode step can inherit them).
    pub fn scales(&self) -> MlpScales {
        MlpScales {
            in_frac: self.rms2.in_frac,
            s_a_n2: self.s_a_n2,
            prod_frac: self.prod_frac,
            s_a_prod: self.s_a_prod,
            x3_frac: self.x3_frac,
        }
    }
}

/// [`forward_with_scales`] reducing its own scales.
pub fn forward(
    x2_bf16: &[Bf16],
    w: &MlpFp8Weights<'_>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_ff_vars: usize,
) -> MlpFaithfulWitness {
    forward_with_scales(x2_bf16, w, n_s_vars, n_model_vars, n_ff_vars, None)
}

/// Build the faithful multi-row MLP forward + witness from the bf16 residual `x2`
/// (S×d_model) and the committed fp8 MLP weights.
///
/// `inherit` supplies the sequence-wide dynamic scales instead of reducing them
/// over this forward's own activations. `None` reduces — the pre-existing path,
/// verbatim.
pub fn forward_with_scales(
    x2_bf16: &[Bf16],
    w: &MlpFp8Weights<'_>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_ff_vars: usize,
    inherit: Option<MlpScales>,
) -> MlpFaithfulWitness {
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_ff_vars);
    let x2_evals: Vec<B> = x2_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x2_real: Vec<f64> = x2_bf16.iter().map(|q| q.dequantize()).collect();

    // n2 = RMSNorm(x2) per row (dynamic bf16 in_frac), then bf16 + fp8 operand.
    let inf = inherit.map_or_else(|| bf16_vec_frac(x2_bf16).max(1), |s| s.in_frac);
    let rms2 = RmsNormParams { n_col: n_model_vars, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + n_model_vars as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let mut n2_wide = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x2_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * crate::wide::pow2::<B>(-(n_model_vars as i32)) + eps_field;
        let rr = &x2_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rm = rms2.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rm, rms2.r_frac);
        for c in 0..dm {
            n2_wide[r * dm + c] = x2_evals[r * dm + c] * rf;
        }
    }
    let frac_wide = inf + rms2.r_frac;
    let n2_bf16: Vec<Bf16> = cast::cast_values(&n2_wide, frac_wide);
    let (s_a_n2, n2_op_fp8): (i32, Vec<Fp8>) = match inherit {
        Some(sc) => (sc.s_a_n2, cast::rescale_values_at(&n2_bf16, sc.s_a_n2)),
        None => cast::rescale_values(&n2_bf16, RESCALE_TARGET),
    };
    let n2_op_mat = Matrix::new(n2_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_model_vars);
    let n2_op = CastOperand { s_a: s_a_n2, fp8: n2_op_fp8.clone(), mat: n2_op_mat.clone() };

    // gate / up projections (bf16), contracting over d_model → d_ff.
    let proj = |s_w: i32, nk: usize, nout: usize| ProjectionConfig { n_row_vars: n_s_vars, n_k_vars: nk, n_out_vars: nout, s_w };
    let gate_wit = mixed::projection_witness::<B, Bf16>(&proj(w.s_gate, n_model_vars, n_ff_vars), &n2_op, w.gate, None);
    let up_wit = mixed::projection_witness::<B, Bf16>(&proj(w.s_up, n_model_vars, n_ff_vars), &n2_op, w.up, None);
    let g_bf16 = gate_wit.out.clone();
    let u_bf16 = up_wit.out.clone();
    let g_field: Vec<B> = g_bf16.iter().map(|q| q.to_field()).collect();

    // SiLU lookup table (sorted-unique gate values → silu outputs), and silu.
    let s_bf16: Vec<Bf16> = g_bf16.iter().map(|gv| Bf16::quantize(silu_ref(gv.dequantize()))).collect();
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| g_field[a].into_bigint().cmp(&g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| g_field[a] == g_field[b]);
    let table = Table {
        inputs: idx.iter().map(|&i| g_field[i]).collect(),
        outputs: idx.iter().map(|&i| s_bf16[i].to_field()).collect(),
    };
    let silu_mat = Matrix::new(s_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_ff_vars);
    let up_mat = Matrix::new(u_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_ff_vars);

    // prod = silu⊙up; prod8 = bf16(prod); prod_op = fp8(prod8).
    let prod = hadamard(&silu_mat, &up_mat);
    let prod_frac = inherit.map_or_else(|| bf16_finest_frac(&s_bf16) + bf16_finest_frac(&u_bf16), |sc| sc.prod_frac);
    let p_bf16: Vec<Bf16> = cast::cast_values(&prod.evals, prod_frac);
    let (s_a_prod, prod_op_fp8): (i32, Vec<Fp8>) = match inherit {
        Some(sc) => (sc.s_a_prod, cast::rescale_values_at(&p_bf16, sc.s_a_prod)),
        None => cast::rescale_values(&p_bf16, RESCALE_TARGET),
    };
    let prod_op_mat = Matrix::new(prod_op_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_ff_vars);
    let prod_op = CastOperand { s_a: s_a_prod, fp8: prod_op_fp8.clone(), mat: prod_op_mat.clone() };

    // down projection (bf16), contracting over d_ff → d_model → M.
    let down_wit = mixed::projection_witness::<B, Bf16>(&proj(w.s_down, n_ff_vars, n_model_vars), &prod_op, w.down, None);
    let m_bf16 = down_wit.out.clone();
    let m_field: Vec<B> = m_bf16.iter().map(|q| q.to_field::<B>()).collect();

    // x3 = bf16(x2 + M).
    let x3_frac = inherit.map_or_else(|| inf.max(bf16_finest_frac(&m_bf16)), |sc| sc.x3_frac);
    let x3_wide: Vec<B> = (0..s * dm).map(|i| x2_evals[i] + m_field[i]).collect();
    let x3_out: Vec<Bf16> = cast::cast_values(&x3_wide, x3_frac);

    MlpFaithfulWitness {
        n_s_vars,
        n_model_vars,
        n_ff_vars,
        rms2,
        x2_evals,
        x2_real,
        n2_wide,
        n2_bf16,
        frac_wide,
        n2_op_fp8,
        n2_op_mat,
        s_a_n2,
        gate_wide: gate_wit.wide_evals,
        g_bf16,
        up_wide: up_wit.wide_evals,
        u_bf16,
        g_field,
        table,
        silu_mat,
        up_mat,
        prod,
        prod_frac,
        p_bf16,
        prod_op_fp8,
        prod_op_mat,
        s_a_prod,
        down_wide: down_wit.wide_evals,
        m_bf16,
        m_field,
        x3_wide,
        x3_out,
        x3_frac,
    }
}

/// Prover: reduce a claim on the MLP sub-block output `x3 = x2 + M` to a claim on
/// the `x2` residual anchor, opening Wgate/Wup/Wdown.
pub fn prove_mlp_faithful_ext(
    pcs: &LigeroPcs,
    wit: &MlpFaithfulWitness,
    w: &MlpWeights<'_>,
    x3_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, MlpFaithfulProofExt) {
    let (ns, nm, nf) = (wit.n_s_vars, wit.n_model_vars, wit.n_ff_vars);
    let mlp_w = MlpSpineWeightsExt {
        w_gate: w.gate.mat, wgate_prover: w.gate.prover, wgate_c: w.gate.c, s_gate: w.gate.s,
        w_up: w.up.mat, wup_prover: w.up.prover, wup_c: w.up.c, s_up: w.up.s,
        w_down: w.down.mat, wdown_prover: w.down.prover, wdown_c: w.down.c, s_down: w.down.s,
    };
    let mlp_wit = MlpSpineWitness {
        n2_op: &wit.n2_op_mat, s_a_n2: wit.s_a_n2, gate_wide: &wit.gate_wide, gate_out: &wit.g_bf16,
        up_wide: &wit.up_wide, up_out: &wit.u_bf16, gate_field: &wit.g_field, silu: &wit.silu_mat,
        up_mat: &wit.up_mat, prod: &wit.prod, prod_frac: wit.prod_frac, prod8: &wit.p_bf16,
        prod_op: &wit.prod_op_mat, prod_op_fp8: &wit.prod_op_fp8, s_a_prod: wit.s_a_prod,
        down_wide: &wit.down_wide, down_out: &wit.m_bf16,
    };

    // x3 = bf16(x2 + M): cast-reduce to the wide sum, then split (linearly).
    let (wide_claim, x3_cast) =
        prove_chained_ext::<Bf16>(&wit.x3_wide, &wit.x3_out, ns + nm, wit.x3_frac, x3_claim, transcript);
    let m_at = eval_base_at_ext(&wit.m_field, &wide_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&m_at));
    let x2_a = EvalClaim { point: wide_claim.point.clone(), value: wide_claim.value - m_at };
    let m_claim = EvalClaim { point: wide_claim.point.clone(), value: m_at };

    // M = MLP(n2_op): reduce to the two n2_op operand claims, then fuse.
    let ((n2_a, n2_b), mlp) =
        prove_mlp_spine_mixed_ext(pcs, &mlp_wit, &mlp_w, &wit.table, ns, nm, nf, &m_claim, transcript);
    let (n2_op_claim, n2_batch) = prove_batch_n_ext(&wit.n2_op_mat.evals, ns + nm, &[n2_a, n2_b], transcript);

    // n2_op = fp8(n2·2^s_a) → n2; n2 = bf16(wide) → wide=x2·r; wide → rmsnorm → x2.
    let (n2_claim, rescale) =
        prove_rescale_chained_ext::<Bf16, Fp8>(&wit.n2_bf16, wit.s_a_n2, &wit.n2_op_fp8, ns + nm, &n2_op_claim, transcript);
    let (wide_claim, n2_cast) =
        prove_chained_ext::<Bf16>(&wit.n2_wide, &wit.n2_bf16, ns + nm, wit.frac_wide, &n2_claim, transcript);
    let (x2_b, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(&wit.x2_evals, &wit.x2_real, &wit.rms2, ns, &wide_claim, transcript);
    let (x2_claim, x2_batch) = prove_batch_n_ext(&wit.x2_evals, ns + nm, &[x2_a, x2_b], transcript);

    (x2_claim, MlpFaithfulProofExt { x3_cast, m_at, mlp, n2_batch, rescale, n2_cast, rmsnorm, x2_batch })
}

/// Public verifier inputs.
pub struct MlpFaithfulVerify<'a> {
    pub mlp_vw: &'a MlpSpineVerifyWeightsExt<'a>,
    pub table: &'a Table<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub prod_frac: u32,
    pub s_a_prod: i32,
    pub frac_wide: u32,
    pub x3_frac: u32,
    pub rms2: RmsNormParams,
}

/// Verifier for `prove_mlp_faithful_ext`.
pub fn verify_mlp_faithful_ext(
    pcs: &LigeroPcs,
    p: &MlpFaithfulVerify<'_>,
    x3_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MlpFaithfulProofExt,
) -> Option<EvalClaim<E>> {
    let (ns, nm, nf) = (p.n_s_vars, p.n_model_vars, p.n_ff_vars);
    // THE VALIDATION PREAMBLE (see `stark::layer_ext`'s note). Two rows here; the
    // MLP's three projection fracs are ALREADY derived, one function over, by
    // `verify_mlp_spine_mixed_ext`'s `wide_frac(s_a, s_w)` — which is the same
    // derivation `projection_fracs_ok` states for the attention half, and is why
    // the attention half's absence of it was a gap rather than a design.
    //
    // `x3 = bf16(x2 + M)` at `max(in_frac, finest(M))`, so the residual's own
    // frac floors the sum's. `finest(M)` is off the down-projection's output and
    // is not an equality the verifier can close here; `prod_frac` likewise stays
    // pinned only per-element by its own reveal (round 11 class (c)).
    if !crate::stark::layer_ext::norm_rows_ok(&p.rms2, p.frac_wide, nm, None) || p.x3_frac < p.rms2.in_frac {
        return None;
    }
    let wide_claim = verify_chained_ext::<Bf16>(x3_claim, ns + nm, p.x3_frac, transcript, &proof.x3_cast).ok()?;
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.m_at));
    let x2_a = EvalClaim { point: wide_claim.point.clone(), value: wide_claim.value - proof.m_at };
    let m_claim = EvalClaim { point: wide_claim.point.clone(), value: proof.m_at };

    // A5: `faithful_silu_spec` is the PUBLIC pointwise map the proof-supplied
    // SiLU table must implement (a compile-time constant, never proof data) —
    // see `stark::mlp::ext::faithful_silu_spec` for the forgery it closes.
    let (n2_a, n2_b) = verify_mlp_spine_mixed_ext(
        pcs, p.mlp_vw, p.table, ns, nm, nf, p.prod_frac, p.s_a_prod, &m_claim, transcript, &proof.mlp,
        &crate::stark::mlp::ext::faithful_silu_spec,
    )?;
    let n2_op_claim = verify_batch_n_ext(ns + nm, &[n2_a, n2_b], transcript, &proof.n2_batch)?;

    // A2 (soundness): pin the MLP operand cast to the PUBLIC `s_a_n2` carried by
    // the weight params — the SAME scale `verify_mlp_spine_mixed_ext` just spent
    // in its `s_a_n2 + w.s` unscales. Read out of the proof it is free, and a
    // shift absorbed by the (public, fixed) gate/up weight scales leaves the
    // claim arithmetic identical: a free `2^(s'-s)` on the n2 activation.
    let n2_claim = verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(
        &n2_op_claim, ns + nm, p.mlp_vw.s_a_n2, transcript, &proof.rescale,
    )
    .ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&n2_claim, ns + nm, p.frac_wide, transcript, &proof.n2_cast).ok()?;
    let x2_b = verify_rmsnorm_matrix_chained_ext(&p.rms2, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    verify_batch_n_ext(ns + nm, &[x2_a, x2_b], transcript, &proof.x2_batch)
}

#[cfg(test)]
mod tests;
