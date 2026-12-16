//! Training verification (Lane 3): masked T11 GQA attention backward (`4q/1kv` at Nano).
//! Author: Deepak Buddha
//!
//! Private-safe from line 1:
//! - Reuses the clear T11 backward graph (`src/resident/attn/backward_sound.rs`)
//!   with every clear reveal eliminated:
//!   - zero `g` residual split or GQA fan-in leg reveal (`split_port`)
//!   - zero `sum_sq`, `r_magnitude`, `dot`, or `t1` reveal (`drms_port`)
//!   - zero softmax `dot` or `t1` reveal (`dsoftmax_port`, per causal block x4)
//!   - zero host copy on RoPE VJP (`rope_vjp_port`, resident on device)
//!   - zero `g_W(rho)` reveal (`outer_reduce_ds`, MSC form D-s on oracle 6)
//!   - zero weight-final reveal (`matmul_reduce_bt_w`, oracle 5)
//! - Follows the frozen Section 2.5 backward weight-DS order:
//!   1. `wq^T(h)` (`k = nd = 6`, `h = 0..nq`, x4 at Nano)
//!   2. `wk^T(g)` (`k = nd = 6`), `wv^T(g)` (`k = nd = 6`) (`g = 0..nkv`)
//!   3. `wo^T(h)` (`k = nm = 8`, `h = 0..nq`, x4 at Nano)
//! - Device-first: no host fallback on any masked device path.

pub use super::mlp_masked::draw_unit_rho;
#[cfg(feature = "field_k3")]
pub use super::mlp_masked::MlpBwdLayerChainProof;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::resident::attn::block::AttnDims;
#[cfg(feature = "field_k3")]
use crate::resident::reduce::bwd_masked::{wire_raised_wds, wire_unit_from_masked_port};
use crate::resident::reduce::bwd_masked::{
    BwdMmProof, CausalBlockBwd, DrmsAuxResident,
    DrmsPortProof, DsoftmaxPerBlockProof, DsoftmaxPortProof, LayerBwdChainSink, MaskedClaim,
    MatmulBtMaskedProof, OuterDsProof, SlotDesc, SplitPortProof,
};
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::fasr_next::msc::MscRaisedProof;
use zkml_reduction::resident::reduce::masked_port::MaskedPort;
#[cfg(feature = "field_k3")]
use zkml_reduction::tv::m1_bwd_section::{WireLayerBwd, WireMaskedUnit, WireRaisedWds};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Forward GQA attention activations kept resident on device for backward.
pub struct AttnMaskedFwdActs<'a> {
    /// Pre-RMSNorm input `x` (`S x dm`).
    pub x: &'a DeviceResident<B>,
    /// Post-RMSNorm input `n1` (`S x dm`), contracted by `g_wq`, `g_wk`, `g_wv`.
    pub n1: &'a DeviceResident<B>,
    /// Roped Q per query head (`nq` buffers of `S x dh`).
    pub q: &'a [&'a DeviceResident<B>],
    /// Roped K per KV group (`nkv` buffers of `S x dh`).
    pub k: &'a [&'a DeviceResident<B>],
    /// V per KV group (`nkv` buffers of `S x dh`).
    pub v: &'a [&'a DeviceResident<B>],
    /// Softmax weights `P` per query head (`nq` buffers of `S x S`).
    pub p: &'a [&'a DeviceResident<B>],
}

/// Per-query-head device-resident backward buffers.
pub struct AttnMaskedHeadBwd<'a> {
    pub grad_normed_q: &'a DeviceResident<B>,
    pub grad_q_pre: &'a DeviceResident<B>,
    pub grad_q_roped: &'a DeviceResident<B>,
    pub grad_scores: &'a DeviceResident<B>,
    pub grad_p: &'a DeviceResident<B>,
    pub grad_av: &'a DeviceResident<B>,
    pub av_norm: &'a DeviceResident<B>,
    pub grad_k_contribution: &'a DeviceResident<B>,
    pub grad_v_contribution: &'a DeviceResident<B>,
    /// Causal-block slices (`causal_blocks(ns, nd)`, 4 blocks at Nano) for `dsoftmax_port`.
    pub causal_blocks: Vec<CausalBlockBwd<'a>>,
}

/// Per-KV-group device-resident backward buffers.
pub struct AttnMaskedKvBwd<'a> {
    pub grad_normed_k: &'a DeviceResident<B>,
    pub grad_normed_v: &'a DeviceResident<B>,
    pub grad_k_pre: &'a DeviceResident<B>,
    pub grad_k_roped: &'a DeviceResident<B>,
    pub grad_v: &'a DeviceResident<B>,
}

/// Device-resident GQA attention backward witness buffers (zero host extraction).
pub struct AttnMaskedBwdWit<'a> {
    pub grad_normed: &'a DeviceResident<B>,
    pub heads: Vec<AttnMaskedHeadBwd<'a>>,
    pub groups: Vec<AttnMaskedKvBwd<'a>>,
    pub drms_aux: DrmsAuxResident<'a>,
}

/// Device-resident attention weights committed in oracle 5 (`Wq`, `Wk`, `Wv`, `Wo`).
pub struct AttnMaskedWeights<'a> {
    /// Per query head `wq[h]` (`dm x dh`).
    pub wq: &'a [&'a DeviceResident<B>],
    /// Per KV group `wk[g]` (`dm x dh`).
    pub wk: &'a [&'a DeviceResident<B>],
    /// Per KV group `wv[g]` (`dm x dh`).
    pub wv: &'a [&'a DeviceResident<B>],
    /// Per query head `wo[h]` (`dh x dm`).
    pub wo: &'a [&'a DeviceResident<B>],
}

/// Oracle-5 weight slots and oracle-6 gradient slots for one attention layer.
#[derive(Clone, Debug)]
pub struct AttnBwdSlots {
    pub w_wq: Vec<SlotDesc>,
    pub w_wk: Vec<SlotDesc>,
    pub w_wv: Vec<SlotDesc>,
    pub w_wo: Vec<SlotDesc>,
    pub g_wq: Vec<SlotDesc>,
    pub g_wk: Vec<SlotDesc>,
    pub g_wv: Vec<SlotDesc>,
    pub g_wo: Vec<SlotDesc>,
}

/// Public attention backward parameters (RoPE cos/sin tables, fp8 pow2 shifts, `sqrt(d)` half).
pub struct AttnBwdPublicParams<'a> {
    /// Public RoPE cosine table (len `S * dh`).
    pub rope_c: &'a [B],
    /// Public RoPE sine table (len `S * dh`).
    pub rope_s: &'a [B],
    /// `n_dim_vars / 2` (the `1 / sqrt(d_h)` affine shift).
    pub half: usize,
    /// Operand scale shift on `n1` in `g_wq`, `g_wk`, `g_wv` (`T12`).
    pub s_a_n1: i32,
    pub s_wq: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    pub s_wo: i32,
}

/// Random evaluation points `rho` for the oracle-6 attention gradient slots,
/// drawn after `O_end` commits (BR14).
///
/// Legacy upfront container kept for smoke callers; composed `DsRun` verification
/// uses [`prove_attn_bwd_masked_on_demand`] and [`draw_unit_rho`] (`tv/ds_rho`).
#[derive(Clone, Debug)]
pub struct AttnBwdRhos {
    /// Per query head `wo[h]` (`dh x dm`), arity `nm + nd`.
    pub wo: Vec<Vec<E>>,
    /// Per query head `wq[h]` (`dm x dh`), arity `nd + nm`.
    pub wq: Vec<Vec<E>>,
    /// Per KV group `wk[g]` (`dm x dh`), arity `nd + nm`.
    pub wk: Vec<Vec<E>>,
    /// Per KV group `wv[g]` (`dm x dh`), arity `nd + nm`.
    pub wv: Vec<Vec<E>>,
}

impl AttnBwdRhos {
    /// Legacy smoke helper drawing upfront points with `challenge_goldilocks2`.
    /// Composed proofs must use [`prove_attn_bwd_masked_on_demand`] (`tv/ds_rho`).
    pub fn draw(dims: AttnDims, t: &mut Transcript) -> Self {
        let n = dims.n_model_vars + dims.n_dim_vars;
        let mut draw_vec = |count: usize| -> Vec<Vec<E>> {
            (0..count).map(|_| (0..n).map(|_| challenge_goldilocks2(t)).collect()).collect()
        };
        let wo = draw_vec(dims.n_q_heads);
        let wq = draw_vec(dims.n_q_heads);
        let wk = draw_vec(dims.n_kv_heads);
        let wv = draw_vec(dims.n_kv_heads);
        Self { wo, wq, wk, wv }
    }
}

/// Masked activation and gradient claims emitted by the T11 attention backward spine.
#[derive(Clone, Debug)]
pub struct AttnBwdMaskedClaims {
    pub grad_attn: MaskedClaim,
    pub x: MaskedClaim,
    pub n1: MaskedClaim,
    pub q: Vec<MaskedClaim>,
    pub k: Vec<MaskedClaim>,
    pub v: Vec<MaskedClaim>,
    pub p: Vec<MaskedClaim>,
}

/// Per-query-head proof record (zero reveal fields).
#[derive(Clone, Debug)]
pub struct AttnBwdHeadMaskedProof {
    pub bt_wq: MatmulBtMaskedProof,
    pub wg_wo: OuterDsProof,
    pub wg_wq: OuterDsProof,
    pub gqp_batch: MaskedPort,
    pub q_rope_vjp: MaskedPort,
    pub qk_mm: BwdMmProof,
    pub kd_outer: BwdMmProof,
    pub gs_batch: MaskedPort,
    pub dsoftmax: DsoftmaxPortProof,
    pub bt_v: BwdMmProof,
    pub vd_outer: BwdMmProof,
    pub gav_batch: MaskedPort,
    pub bt_wo: MatmulBtMaskedProof,
    pub av_mm: BwdMmProof,
    pub p_batch: MaskedPort,
}

/// Per-KV-group proof record (zero reveal fields).
#[derive(Clone, Debug)]
pub struct AttnBwdGroupMaskedProof {
    pub bt_wk: MatmulBtMaskedProof,
    pub bt_wv: MatmulBtMaskedProof,
    pub wg_wk: OuterDsProof,
    pub wg_wv: OuterDsProof,
    pub gkp_batch: MaskedPort,
    pub gv_batch: MaskedPort,
    pub k_rope_vjp: MaskedPort,
    pub kd_fanin: SplitPortProof,
    pub vd_fanin: SplitPortProof,
    pub k_batch: Option<MaskedPort>,
    pub v_batch: Option<MaskedPort>,
}

/// Proof record for the masked T11 GQA attention backward spine (zero reveal fields).
#[derive(Clone, Debug)]
pub struct AttnBwdMaskedProof {
    pub drms: DrmsPortProof,
    pub grad_normed_split: SplitPortProof,
    pub heads: Vec<AttnBwdHeadMaskedProof>,
    pub groups: Vec<AttnBwdGroupMaskedProof>,
    pub n1_batch: MaskedPort,
    pub grad_attn_batch: MaskedPort,
}

/// Prove the masked T11 GQA attention backward spine on device-resident buffers,
/// drawing each fresh D-s evaluation point `rho` on demand under `tv/ds_rho`
/// via [`draw_unit_rho`] right before its unit's `mu_t` in frozen `ds_schedule`
/// order (`wo[h]`, `wq[h]` for `h = 0..nq`, then `wk[g]`, `wv[g]` for `g = 0..nkv`).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_bwd_masked_on_demand(
    p: &mut GpuPipeline,
    fwd: &AttnMaskedFwdActs<'_>,
    bwd: &AttnMaskedBwdWit<'_>,
    w: &AttnMaskedWeights<'_>,
    grad_attn: &DeviceResident<B>,
    dims: AttnDims,
    pubp: &AttnBwdPublicParams<'_>,
    slots: &AttnBwdSlots,
    grad_x_claim: &MaskedClaim,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(AttnBwdMaskedClaims, AttnBwdMaskedProof), String> {
    prove_attn_bwd_masked_impl(p, fwd, bwd, w, grad_attn, dims, pubp, slots, grad_x_claim, None, sink, t)
}

/// Prove the masked T11 GQA attention backward spine on device-resident buffers
/// with caller-supplied `rhos` (legacy upfront path; composed `DsRun` verification
/// uses [`prove_attn_bwd_masked_on_demand`]).
///
/// Emits weight-DS instances strictly in Section 2.5 order:
/// 1. `wq^T(h)` (`k = nd = 6`, `h = 0..nq`)
/// 2. `wk^T(g)` (`k = nd = 6`), `wv^T(g)` (`k = nd = 6`) (`g = 0..nkv`)
/// 3. `wo^T(h)` (`k = nm = 8`, `h = 0..nq`)
/// Every closing `LinClaim<E>` is single-oracle homogeneous (layer oracle 1 or
/// `O_end` oracles 5/6) and pushed into `sink`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_bwd_masked(
    p: &mut GpuPipeline,
    fwd: &AttnMaskedFwdActs<'_>,
    bwd: &AttnMaskedBwdWit<'_>,
    w: &AttnMaskedWeights<'_>,
    grad_attn: &DeviceResident<B>,
    dims: AttnDims,
    pubp: &AttnBwdPublicParams<'_>,
    slots: &AttnBwdSlots,
    grad_x_claim: &MaskedClaim,
    rhos: &AttnBwdRhos,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(AttnBwdMaskedClaims, AttnBwdMaskedProof), String> {
    prove_attn_bwd_masked_impl(p, fwd, bwd, w, grad_attn, dims, pubp, slots, grad_x_claim, Some(rhos), sink, t)
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn prove_attn_bwd_masked_impl(
    p: &mut GpuPipeline,
    fwd: &AttnMaskedFwdActs<'_>,
    bwd: &AttnMaskedBwdWit<'_>,
    w: &AttnMaskedWeights<'_>,
    grad_attn: &DeviceResident<B>,
    dims: AttnDims,
    pubp: &AttnBwdPublicParams<'_>,
    slots: &AttnBwdSlots,
    grad_x_claim: &MaskedClaim,
    rhos: Option<&AttnBwdRhos>,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(AttnBwdMaskedClaims, AttnBwdMaskedProof), String> {
    use crate::resident::reduce::bwd_masked::{
        batch_bwd_port, batch_bwd_port_oracles, bwd_mm_port, drms_port, dsoftmax_port,
        matmul_reduce_bt_w, outer_reduce_ds, rope_vjp_port, split_port, BwdMmOrient,
    };
    use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
    use zkml_reduction::resident::reduce::masked_port::ORACLE_LAYER_MAIN;

    let (ns, nm, nd) = (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    if nkv == 0 || nq % nkv != 0 {
        return Err(format!("attn_masked: invalid GQA ratio nq={nq}, nkv={nkv}"));
    }
    let group = nq / nkv;
    if bwd.heads.len() != nq
        || bwd.groups.len() != nkv
        || fwd.q.len() != nq
        || fwd.p.len() != nq
        || fwd.k.len() != nkv
        || fwd.v.len() != nkv
        || w.wq.len() != nq
        || w.wo.len() != nq
        || w.wk.len() != nkv
        || w.wv.len() != nkv
        || slots.w_wq.len() != nq
        || slots.w_wo.len() != nq
        || slots.w_wk.len() != nkv
        || slots.w_wv.len() != nkv
        || slots.g_wq.len() != nq
        || slots.g_wo.len() != nq
        || slots.g_wk.len() != nkv
        || slots.g_wv.len() != nkv
        || rhos.is_some_and(|r| {
            r.wo.len() != nq || r.wq.len() != nq || r.wk.len() != nkv || r.wv.len() != nkv
        })
    {
        return Err("attn_masked: head/group vector length mismatch".into());
    }

    let layer_o = ORACLE_LAYER_MAIN;

    // ---- 0. grad_x = d-RMSNorm(grad_normed, x) -> grad_normed (oracle 6) + x (oracle 1) ----
    let (grad_normed_claim, x_claim, drms) = drms_port(
        p,
        bwd.grad_normed,
        fwd.x,
        &bwd.drms_aux,
        ns,
        nm,
        grad_x_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // ---- 1. grad_normed = sum(nq Q legs + nkv K legs + nkv V legs) in oracle 6 -------------
    let legs: Vec<&DeviceResident<B>> = (0..nq)
        .map(|h| bwd.heads[h].grad_normed_q)
        .chain((0..nkv).map(|g| bwd.groups[g].grad_normed_k))
        .chain((0..nkv).map(|g| bwd.groups[g].grad_normed_v))
        .collect();
    let (leg_claims, grad_normed_split) = split_port(
        p,
        &legs,
        &grad_normed_claim,
        "bwd_attn_gn_split",
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // ---- 2. Section 2.5 weight-DS #1 & #2: wq^T(h) x nq, then wk^T(g) & wv^T(g) x nkv -----
    let mut bt_wq = Vec::with_capacity(nq);
    let mut gqp_proj = Vec::with_capacity(nq);
    for h in 0..nq {
        let leg_h = leg_claims[h].unscale_pow2(pubp.s_wq);
        let (gqp, pr) = matmul_reduce_bt_w(
            p,
            bwd.heads[h].grad_q_pre,
            w.wq[h],
            ns,
            nd,
            nm,
            &leg_h,
            slots.w_wq[h],
            "bwd_attn_wq_t",
            sink,
            t,
        )?;
        gqp_proj.push(gqp);
        bt_wq.push(pr);
    }

    let (mut bt_wk, mut bt_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_proj, mut gv_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let leg_k = leg_claims[nq + g].unscale_pow2(pubp.s_wk);
        let (gkp, prk) = matmul_reduce_bt_w(
            p,
            bwd.groups[g].grad_k_pre,
            w.wk[g],
            ns,
            nd,
            nm,
            &leg_k,
            slots.w_wk[g],
            "bwd_attn_wk_t",
            sink,
            t,
        )?;
        let leg_v = leg_claims[nq + nkv + g].unscale_pow2(pubp.s_wv);
        let (gv, prv) = matmul_reduce_bt_w(
            p,
            bwd.groups[g].grad_v,
            w.wv[g],
            ns,
            nd,
            nm,
            &leg_v,
            slots.w_wv[g],
            "bwd_attn_wv_t",
            sink,
            t,
        )?;
        gkp_proj.push(gkp);
        gv_proj.push(gv);
        bt_wk.push(prk);
        bt_wv.push(prv);
    }

    // ---- 3. MSC form D-s wgrad discharges on oracle 6 (zero g_W(rho) reveal) ---------------
    // On-demand mode squeezes each rho under tv/ds_rho right before its unit.
    let mut n1_claims: Vec<MaskedClaim> = Vec::with_capacity(nq + 2 * nkv);
    let mut grad_attn_claims: Vec<MaskedClaim> = Vec::with_capacity(2 * nq);
    let (mut wg_wo, mut wg_wq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut av_claims, mut gqp_wg) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let rho_wo = match rhos {
            Some(r) => r.wo[h].clone(),
            None => draw_unit_rho(t, nm + nd),
        };
        let (av_c, ga_wo, pr_o) = outer_reduce_ds(
            p,
            bwd.heads[h].av_norm,
            grad_attn,
            ns,
            nd,
            nm,
            &rho_wo,
            0,
            slots.g_wo[h],
            "bwd_attn_wg_wo",
            layer_o,
            sink,
            t,
        )?;
        let rho_wq = match rhos {
            Some(r) => r.wq[h].clone(),
            None => draw_unit_rho(t, nd + nm),
        };
        let (n1_c, gqp, pr_q) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.heads[h].grad_q_pre,
            ns,
            nm,
            nd,
            &rho_wq,
            pubp.s_a_n1,
            slots.g_wq[h],
            "bwd_attn_wg_wq",
            layer_o,
            sink,
            t,
        )?;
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
        let rho_wk = match rhos {
            Some(r) => r.wk[g].clone(),
            None => draw_unit_rho(t, nd + nm),
        };
        let (n1_k, gkp, pr_k) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.groups[g].grad_k_pre,
            ns,
            nm,
            nd,
            &rho_wk,
            pubp.s_a_n1,
            slots.g_wk[g],
            "bwd_attn_wg_wk",
            layer_o,
            sink,
            t,
        )?;
        let rho_wv = match rhos {
            Some(r) => r.wv[g].clone(),
            None => draw_unit_rho(t, nd + nm),
        };
        let (n1_v, gv, pr_v) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.groups[g].grad_v,
            ns,
            nm,
            nd,
            &rho_wv,
            pubp.s_a_n1,
            slots.g_wv[g],
            "bwd_attn_wg_wv",
            layer_o,
            sink,
            t,
        )?;
        n1_claims.push(n1_k);
        n1_claims.push(n1_v);
        gkp_wg.push(gkp);
        gv_wg.push(gv);
        wg_wk.push(pr_k);
        wg_wv.push(pr_v);
    }

    // ---- 4. Reconcile proj + wgrad claims on grad_q_pre, grad_k_pre, grad_v ----------------
    let (mut gqp_batch, mut gqp_claim) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = batch_bwd_port(
            p,
            bwd.heads[h].grad_q_pre,
            ns + nd,
            &[gqp_wg[h].clone(), gqp_proj[h].clone()],
            "bwd_attn_gqp_batch",
            layer_o,
            sink,
            t,
        )?;
        gqp_claim.push(c);
        gqp_batch.push(pr.ok_or("attn_masked: expected grad_q_pre batch")?);
    }
    let (mut gkp_batch, mut gv_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_claim, mut gv_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (ck, prk) = batch_bwd_port(
            p,
            bwd.groups[g].grad_k_pre,
            ns + nd,
            &[gkp_wg[g].clone(), gkp_proj[g].clone()],
            "bwd_attn_gkp_batch",
            layer_o,
            sink,
            t,
        )?;
        let (cv, prv) = batch_bwd_port(
            p,
            bwd.groups[g].grad_v,
            ns + nd,
            &[gv_wg[g].clone(), gv_proj[g].clone()],
            "bwd_attn_gv_batch",
            layer_o,
            sink,
            t,
        )?;
        gkp_claim.push(ck);
        gv_claim.push(cv);
        gkp_batch.push(prk.ok_or("attn_masked: expected grad_k_pre batch")?);
        gv_batch.push(prv.ok_or("attn_masked: expected grad_v batch")?);
    }

    // ---- 5. Resident RoPE VJP (zero host copy, reuses rope_masked with swap_lsb(s)) --------
    let (mut q_rope_vjp, mut gqr_claim) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = rope_vjp_port(
            p,
            bwd.heads[h].grad_q_roped,
            pubp.rope_c,
            pubp.rope_s,
            ns + nd,
            &gqp_claim[h],
            "bwd_attn_q_rope_vjp",
            layer_o,
            sink,
            t,
        )?;
        gqr_claim.push(c);
        q_rope_vjp.push(pr);
    }
    let (mut k_rope_vjp, mut gkr_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (c, pr) = rope_vjp_port(
            p,
            bwd.groups[g].grad_k_roped,
            pubp.rope_c,
            pubp.rope_s,
            ns + nd,
            &gkp_claim[g],
            "bwd_attn_k_rope_vjp",
            layer_o,
            sink,
            t,
        )?;
        gkr_claim.push(c);
        k_rope_vjp.push(pr);
    }

    // ---- 6. grad_Q_roped[h] = grad_scores[h] * K[g] (Normal) -------------------------------
    let mut k_from_h: Vec<Vec<MaskedClaim>> = vec![Vec::new(); nkv];
    let mut v_from_h: Vec<Vec<MaskedClaim>> = vec![Vec::new(); nkv];
    let (mut qk_mm, mut gs1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let g = h / group;
        let (gs, k_c, pr) = bwd_mm_port(
            p,
            bwd.heads[h].grad_scores,
            fwd.k[g],
            BwdMmOrient::Normal,
            ns,
            ns,
            nd,
            &gqr_claim[h],
            "bwd_attn_qk_mm",
            layer_o,
            sink,
            t,
        )?;
        gs1.push(gs);
        k_from_h[g].push(k_c);
        qk_mm.push(pr);
    }

    // ---- 7. Masked GQA fan-in: grad_K_roped[g] = sum_{h in g} grad_k_contrib[h] ------------
    let mut kd_contrib: Vec<Option<MaskedClaim>> = vec![None; nq];
    let mut kd_fanin = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let hs: Vec<usize> = (g * group..(g + 1) * group).collect();
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| bwd.heads[h].grad_k_contribution).collect();
        let (cs, pr) = split_port(
            p,
            &terms,
            &gkr_claim[g],
            "bwd_attn_kd_fanin",
            layer_o,
            sink,
            t,
        )?;
        for (i, &h) in hs.iter().enumerate() {
            kd_contrib[h] = Some(cs[i].clone());
        }
        kd_fanin.push(pr);
    }

    // ---- 8. grad_k_contrib[h] = grad_scores[h]^T * Q[h] (TransposeLeft) --------------------
    let (mut kd_outer, mut gs2, mut q_claims) =
        (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let c_in = kd_contrib[h].as_ref().ok_or("attn_masked: missing kd_contrib")?;
        let (gs, q_c, pr) = bwd_mm_port(
            p,
            bwd.heads[h].grad_scores,
            fwd.q[h],
            BwdMmOrient::TransposeLeft,
            ns,
            ns,
            nd,
            c_in,
            "bwd_attn_kd_outer",
            layer_o,
            sink,
            t,
        )?;
        gs2.push(gs);
        q_claims.push(q_c);
        kd_outer.push(pr);
    }

    // ---- 9. Batch grad_scores, undo 1/sqrt(d) affine, causal-block d-softmax ---------------
    let (mut gs_batch, mut dsoftmax_pr) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut gp_claim, mut p1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (gs, pr) = batch_bwd_port(
            p,
            bwd.heads[h].grad_scores,
            2 * ns,
            &[gs1[h].clone(), gs2[h].clone()],
            "bwd_attn_gs_batch",
            layer_o,
            sink,
            t,
        )?;
        let gs_scaled = gs.unscale_pow2(pubp.half as i32);
        let (gp, p_c, ds) = dsoftmax_port(
            p,
            fwd.p[h],
            bwd.heads[h].grad_p,
            &bwd.heads[h].causal_blocks,
            ns,
            nd,
            &gs_scaled,
            layer_o,
            sink,
            t,
        )?;
        gs_batch.push(pr.ok_or("attn_masked: expected grad_scores batch")?);
        dsoftmax_pr.push(ds);
        gp_claim.push(gp);
        p1.push(p_c);
    }

    // ---- 10. grad_P[h] = grad_av[h] * V[g]^T (TransposeRight) ------------------------------
    let (mut bt_v, mut gav1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let g = h / group;
        let (gav, v_c, pr) = bwd_mm_port(
            p,
            bwd.heads[h].grad_av,
            fwd.v[g],
            BwdMmOrient::TransposeRight,
            ns,
            nd,
            ns,
            &gp_claim[h],
            "bwd_attn_bt_v",
            layer_o,
            sink,
            t,
        )?;
        gav1.push(gav);
        v_from_h[g].push(v_c);
        bt_v.push(pr);
    }

    // ---- 11. Masked GQA fan-in: grad_V[g] = sum_{h in g} grad_v_contrib[h] -----------------
    let mut vd_contrib: Vec<Option<MaskedClaim>> = vec![None; nq];
    let mut vd_fanin = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let hs: Vec<usize> = (g * group..(g + 1) * group).collect();
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| bwd.heads[h].grad_v_contribution).collect();
        let (cs, pr) = split_port(
            p,
            &terms,
            &gv_claim[g],
            "bwd_attn_vd_fanin",
            layer_o,
            sink,
            t,
        )?;
        for (i, &h) in hs.iter().enumerate() {
            vd_contrib[h] = Some(cs[i].clone());
        }
        vd_fanin.push(pr);
    }

    // ---- 12. grad_v_contrib[h] = P[h]^T * grad_av[h] (TransposeLeft) -----------------------
    let (mut vd_outer, mut gav2, mut p2) =
        (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let c_in = vd_contrib[h].as_ref().ok_or("attn_masked: missing vd_contrib")?;
        let (p_c, gav, pr) = bwd_mm_port(
            p,
            fwd.p[h],
            bwd.heads[h].grad_av,
            BwdMmOrient::TransposeLeft,
            ns,
            ns,
            nd,
            c_in,
            "bwd_attn_vd_outer",
            layer_o,
            sink,
            t,
        )?;
        p2.push(p_c);
        gav2.push(gav);
        vd_outer.push(pr);
    }

    // ---- 13. Batch grad_av -> oracle 6, Section 2.5 weight-DS #3: wo^T(h) (k = nm = 8) -----
    let (mut gav_batch, mut bt_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (gav, pr) = batch_bwd_port_oracles(
            p,
            bwd.heads[h].grad_av,
            ns + nd,
            &[gav1[h].clone(), gav2[h].clone()],
            "bwd_attn_gav_batch",
            layer_o,
            ORACLE_BOUNDARY,
            sink,
            t,
        )?;
        let gav_in = gav.unscale_pow2(pubp.s_wo);
        let (ga_av, pr_o) = matmul_reduce_bt_w(
            p,
            grad_attn,
            w.wo[h],
            ns,
            nm,
            nd,
            &gav_in,
            slots.w_wo[h],
            "bwd_attn_wo_t",
            sink,
            t,
        )?;
        gav_batch.push(pr.ok_or("attn_masked: expected grad_av batch")?);
        grad_attn_claims.push(ga_av);
        bt_wo.push(pr_o);
    }

    // ---- 14. Close the diamond: av_norm[h] = P[h] * V[g] (Normal) --------------------------
    let (mut av_mm, mut p3) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let g = h / group;
        let (p_c, v_c, pr) = bwd_mm_port(
            p,
            fwd.p[h],
            fwd.v[g],
            BwdMmOrient::Normal,
            ns,
            ns,
            nd,
            &av_claims[h],
            "bwd_attn_av_mm",
            layer_o,
            sink,
            t,
        )?;
        p3.push(p_c);
        v_from_h[g].push(v_c);
        av_mm.push(pr);
    }

    // ---- 15. Batch {P#1, P#2, P#3} per query head ------------------------------------------
    let (mut p_batch, mut p_anchor) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = batch_bwd_port(
            p,
            fwd.p[h],
            2 * ns,
            &[p1[h].clone(), p2[h].clone(), p3[h].clone()],
            "bwd_attn_p_batch",
            layer_o,
            sink,
            t,
        )?;
        p_anchor.push(c);
        p_batch.push(pr.ok_or("attn_masked: expected P batch")?);
    }

    // ---- 16. GQA joins on K[g] and V[g] ----------------------------------------------------
    let (mut k_batch, mut v_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut k_claims, mut v_claims) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (kc, kb) = batch_bwd_port(
            p,
            fwd.k[g],
            ns + nd,
            &k_from_h[g],
            "bwd_attn_k_join",
            layer_o,
            sink,
            t,
        )?;
        let (vc, vb) = batch_bwd_port(
            p,
            fwd.v[g],
            ns + nd,
            &v_from_h[g],
            "bwd_attn_v_join",
            layer_o,
            sink,
            t,
        )?;
        k_claims.push(kc);
        v_claims.push(vc);
        k_batch.push(kb);
        v_batch.push(vb);
    }

    // ---- 17/18. Shared anchors n1 and grad_attn (pure layer oracle) ------------------------
    let (n1_claim, n1_batch_opt) = batch_bwd_port(
        p,
        fwd.n1,
        ns + nm,
        &n1_claims,
        "bwd_attn_n1_batch",
        layer_o,
        sink,
        t,
    )?;
    let (grad_attn_claim, grad_attn_batch_opt) = batch_bwd_port(
        p,
        grad_attn,
        ns + nm,
        &grad_attn_claims,
        "bwd_attn_ga_batch",
        layer_o,
        sink,
        t,
    )?;

    // Assemble per-head and per-group proof records.
    let mut head_proofs = Vec::with_capacity(nq);
    for _ in 0..nq {
        head_proofs.push(AttnBwdHeadMaskedProof {
            bt_wq: bt_wq.remove(0),
            wg_wo: wg_wo.remove(0),
            wg_wq: wg_wq.remove(0),
            gqp_batch: gqp_batch.remove(0),
            q_rope_vjp: q_rope_vjp.remove(0),
            qk_mm: qk_mm.remove(0),
            kd_outer: kd_outer.remove(0),
            gs_batch: gs_batch.remove(0),
            dsoftmax: dsoftmax_pr.remove(0),
            bt_v: bt_v.remove(0),
            vd_outer: vd_outer.remove(0),
            gav_batch: gav_batch.remove(0),
            bt_wo: bt_wo.remove(0),
            av_mm: av_mm.remove(0),
            p_batch: p_batch.remove(0),
        });
    }
    let mut group_proofs = Vec::with_capacity(nkv);
    for _ in 0..nkv {
        group_proofs.push(AttnBwdGroupMaskedProof {
            bt_wk: bt_wk.remove(0),
            bt_wv: bt_wv.remove(0),
            wg_wk: wg_wk.remove(0),
            wg_wv: wg_wv.remove(0),
            gkp_batch: gkp_batch.remove(0),
            gv_batch: gv_batch.remove(0),
            k_rope_vjp: k_rope_vjp.remove(0),
            kd_fanin: kd_fanin.remove(0),
            vd_fanin: vd_fanin.remove(0),
            k_batch: k_batch.remove(0),
            v_batch: v_batch.remove(0),
        });
    }

    Ok((
        AttnBwdMaskedClaims {
            grad_attn: grad_attn_claim,
            x: x_claim,
            n1: n1_claim,
            q: q_claims,
            k: k_claims,
            v: v_claims,
            p: p_anchor,
        },
        AttnBwdMaskedProof {
            drms,
            grad_normed_split,
            heads: head_proofs,
            groups: group_proofs,
            n1_batch: n1_batch_opt.ok_or("attn_masked: expected n1 batch")?,
            grad_attn_batch: grad_attn_batch_opt.ok_or("attn_masked: expected grad_attn batch")?,
        },
    ))
}

// ---------------------------------------------------------------------------
// Stage B.2: Per-Layer Chained Attention Backward (Raised W-DS + 95 Port Units)
// ---------------------------------------------------------------------------

/// Per-causal-block device-resident slices for one query head in chained mode
/// (`causal_blocks(ns, nd)`, `4` blocks at Nano), matching `grad_scores_1`,
/// `grad_scores_2`, `dsoftmax`, and `grad_av_1` (`16` units each at Nano).
pub struct AttnChainCausalBlockBwd<'a> {
    pub dsm: CausalBlockBwd<'a>,
    /// Block slice of `grad_scores[h]` (`2^nrv x 2^ncv`).
    pub grad_scores_blk: &'a DeviceResident<B>,
    /// Row-block slice of forward `Q[h]` (`2^nrv x dh`).
    pub q_blk: &'a DeviceResident<B>,
    /// Row-block slice of `grad_q_roped[h]` (`2^nrv x dh`).
    pub grad_q_roped_blk: &'a DeviceResident<B>,
    /// Row-block slice of `grad_av[h]` (`2^nrv x dh`).
    pub grad_av_blk: &'a DeviceResident<B>,
    /// Prefix slice of this block's contribution to `grad_k_contribution[h]` (`2^ncv x dh`).
    pub grad_k_contrib_blk: &'a DeviceResident<B>,
}

/// Per-query-head device-resident backward buffers for [`prove_attn_bwd_layer_chain`].
pub struct AttnChainHeadBwd<'a> {
    pub grad_normed_q: &'a DeviceResident<B>,
    pub grad_q_pre: &'a DeviceResident<B>,
    pub grad_q_roped: &'a DeviceResident<B>,
    pub grad_scores: &'a DeviceResident<B>,
    pub grad_p: &'a DeviceResident<B>,
    pub grad_av: &'a DeviceResident<B>,
    pub av_norm: &'a DeviceResident<B>,
    pub grad_k_contribution: &'a DeviceResident<B>,
    pub grad_v_contribution: &'a DeviceResident<B>,
    pub causal_blocks: Vec<AttnChainCausalBlockBwd<'a>>,
}

/// Per-KV-group device-resident backward buffers for [`prove_attn_bwd_layer_chain`].
pub struct AttnChainKvBwd<'a> {
    pub grad_normed_k: &'a DeviceResident<B>,
    pub grad_normed_v: &'a DeviceResident<B>,
    pub grad_k_pre: &'a DeviceResident<B>,
    pub grad_k_roped: &'a DeviceResident<B>,
    pub grad_v: &'a DeviceResident<B>,
    /// Prefix slices `K[g][0..2^ncv]` (one per causal block) for per-block `grad_scores_1`.
    pub k_prefix_blks: Vec<&'a DeviceResident<B>>,
    /// Prefix slices `V[g][0..2^ncv]` (one per causal block) for per-block `grad_av_1`.
    pub v_prefix_blks: Vec<&'a DeviceResident<B>>,
}

/// Device-resident GQA attention backward witness buffers for [`prove_attn_bwd_layer_chain`].
pub struct AttnChainBwdWit<'a> {
    pub grad_normed: &'a DeviceResident<B>,
    pub heads: Vec<AttnChainHeadBwd<'a>>,
    pub groups: Vec<AttnChainKvBwd<'a>>,
    pub drms_aux: DrmsAuxResident<'a>,
}

/// Per-query-head chained proof record (`MscRaisedProof` for `wq_t` and `wo_t`,
/// per-causal-block `grad_scores_1`, `grad_scores_2`, `dsoftmax`, `grad_av_1`).
#[derive(Clone, Debug)]
pub struct AttnBwdHeadLayerChainProof {
    pub bt_wq: MscRaisedProof<E>,
    pub wg_wo: OuterDsProof,
    pub wg_wq: OuterDsProof,
    pub gqp_batch: MaskedPort,
    pub q_rope_vjp: MaskedPort,
    pub gqr_block_split: SplitPortProof,
    pub qk_mm_blocks: Vec<BwdMmProof>,
    pub kdc_block_split: SplitPortProof,
    pub kd_outer_blocks: Vec<BwdMmProof>,
    pub q_blk_batch: Option<MaskedPort>,
    pub gs_batch: MaskedPort,
    pub dsoftmax: DsoftmaxPerBlockProof,
    pub bt_v_blocks: Vec<BwdMmProof>,
    pub vd_outer: BwdMmProof,
    pub gav_batch: MaskedPort,
    pub bt_wo: MscRaisedProof<E>,
    pub av_mm: BwdMmProof,
    pub p_batch: MaskedPort,
}

/// Per-KV-group chained proof record (`MscRaisedProof` for `wk_t` and `wv_t`).
#[derive(Clone, Debug)]
pub struct AttnBwdGroupLayerChainProof {
    pub bt_wk: MscRaisedProof<E>,
    pub bt_wv: MscRaisedProof<E>,
    pub wg_wk: OuterDsProof,
    pub wg_wv: OuterDsProof,
    pub gkp_batch: MaskedPort,
    pub gv_batch: MaskedPort,
    pub k_rope_vjp: MaskedPort,
    pub kd_fanin: SplitPortProof,
    pub vd_fanin: SplitPortProof,
    pub k_batch: Option<MaskedPort>,
    pub v_batch: Option<MaskedPort>,
}

#[cfg(feature = "field_k3")]
/// Stage B.2 chained proof record for one layer's GQA attention backward half:
/// - `10` raised degree-3 backward W-DS proofs at Nano (`4 wq_t + 1 wk_t + 1 wv_t + 4 wo_t`)
/// - `95` wire `WireMaskedUnit` entries (`179` finals) matching `bwd_port_units[PORT_MLP_KINDS..]`
/// - `10` D-s wgrad proofs in exact `for h { wg_wo; wg_wq; }`, `for g { wg_wk; wg_wv; }` order
#[derive(Clone, Debug)]
pub struct AttnBwdLayerChainProof {
    pub layer: u32,
    pub drms: DrmsPortProof,
    pub grad_normed_split: SplitPortProof,
    pub heads: Vec<AttnBwdHeadLayerChainProof>,
    pub groups: Vec<AttnBwdGroupLayerChainProof>,
    pub n1_batch: MaskedPort,
    pub grad_attn_batch: MaskedPort,
    /// Exact `95` Attn wire units (`179` finals at Nano) in `bwd_layer::bwd_port_units` order.
    pub port_units: Vec<WireMaskedUnit>,
    /// Exact `10` raised backward W-DS wire entries at Nano (`wq_t(h)`, `wk_t(g)/wv_t(g)`, `wo_t(h)`).
    pub wds_raised: Vec<WireRaisedWds>,
}

#[cfg(feature = "field_k3")]
/// Pack one layer's attention backward sub-proofs into the exact `95` [`WireMaskedUnit`]s
/// (`179` finals at Nano `4q/1kv/4 blocks`) matching `bwd_layer::bwd_port_units[PORT_MLP_KINDS..]`.
pub fn build_attn_port_units(
    drms: &DrmsPortProof,
    grad_normed_split: &SplitPortProof,
    heads: &[AttnBwdHeadLayerChainProof],
    groups: &[AttnBwdGroupLayerChainProof],
    n1_batch: &MaskedPort,
    grad_attn_batch: &MaskedPort,
    grad_normed_val: E,
    x_val: E,
) -> Result<Vec<WireMaskedUnit>, String> {
    let mut u = Vec::new();
    // 0: drms_attn (1 x 2 finals)
    u.push(WireMaskedUnit {
        mu_t: drms.term1.mu_t,
        round_polys: drms.term1.rounds.clone(),
        finals: vec![grad_normed_val, x_val],
    });
    // 1: split_qkv (1 x (nq + 2*nkv) finals)
    u.push(WireMaskedUnit {
        mu_t: E::zero(),
        round_polys: Vec::new(),
        finals: grad_normed_split.masked_legs.clone(),
    });
    // 2: batch_q_pre (nq x 1)
    for h in heads {
        u.push(wire_unit_from_masked_port(&h.gqp_batch));
    }
    // 3: batch_k_pre (nkv x 1)
    for g in groups {
        u.push(wire_unit_from_masked_port(&g.gkp_batch));
    }
    // 4: batch_v (nkv x 1)
    for g in groups {
        u.push(wire_unit_from_masked_port(&g.gv_batch));
    }
    // 5: rope_vjp_q (nq x 1)
    for h in heads {
        u.push(wire_unit_from_masked_port(&h.q_rope_vjp));
    }
    // 6: rope_vjp_k (nkv x 1)
    for g in groups {
        u.push(wire_unit_from_masked_port(&g.k_rope_vjp));
    }
    // 7: grad_scores_1 (nq * blocks x 2, head-major then block)
    for h in heads {
        for mm in &h.qk_mm_blocks {
            u.push(wire_unit_from_masked_port(&mm.masked));
        }
    }
    // 8: split_k_contrib (nkv x (nq / nkv))
    for g in groups {
        u.push(WireMaskedUnit {
            mu_t: E::zero(),
            round_polys: Vec::new(),
            finals: g.kd_fanin.masked_legs.clone(),
        });
    }
    // 9: grad_scores_2 (nq * blocks x 2, head-major then block)
    for h in heads {
        for mm in &h.kd_outer_blocks {
            u.push(wire_unit_from_masked_port(&mm.masked));
        }
    }
    // 10: dsoftmax (nq * blocks x 2, head-major then block)
    for h in heads {
        for blk in &h.dsoftmax.blocks {
            u.push(wire_unit_from_masked_port(&blk.term1));
        }
    }
    // 11: grad_av_1 (nq * blocks x 2, head-major then block)
    for h in heads {
        for mm in &h.bt_v_blocks {
            u.push(wire_unit_from_masked_port(&mm.masked));
        }
    }
    // 12: split_v_contrib (nkv x (nq / nkv))
    for g in groups {
        u.push(WireMaskedUnit {
            mu_t: E::zero(),
            round_polys: Vec::new(),
            finals: g.vd_fanin.masked_legs.clone(),
        });
    }
    // 13: grad_av_2 (nq x 2)
    for h in heads {
        u.push(wire_unit_from_masked_port(&h.vd_outer.masked));
    }
    // 14: p_3 (nq x 2: av_mm diamond closer)
    for h in heads {
        u.push(wire_unit_from_masked_port(&h.av_mm.masked));
    }
    // 15: batch_p (nq x 1)
    for h in heads {
        u.push(wire_unit_from_masked_port(&h.p_batch));
    }
    // 16: batch_k_join (nkv x 1)
    for (gi, g) in groups.iter().enumerate() {
        let kb = g.k_batch.as_ref().ok_or_else(|| format!("attn_chain: missing k_batch[{gi}]"))?;
        u.push(wire_unit_from_masked_port(kb));
    }
    // 17: batch_v_join (nkv x 1)
    for (gi, g) in groups.iter().enumerate() {
        let vb = g.v_batch.as_ref().ok_or_else(|| format!("attn_chain: missing v_batch[{gi}]"))?;
        u.push(wire_unit_from_masked_port(vb));
    }
    // 18: batch_n1 (1 x 1)
    u.push(wire_unit_from_masked_port(n1_batch));
    // 19: batch_grad_attn (1 x 1)
    u.push(wire_unit_from_masked_port(grad_attn_batch));
    Ok(u)
}

#[cfg(feature = "field_k3")]
/// Assemble one layer's complete `WireLayerBwd` (`103` units / `192` finals at Nano)
/// for `M1BwdChainPayload::layers` from its MLP (`8` units / `13` finals) and
/// Attention (`95` units / `179` finals) chained proofs.
pub fn assemble_wire_layer_bwd(
    layer: u32,
    mlp: &MlpBwdLayerChainProof,
    attn: &AttnBwdLayerChainProof,
) -> Result<WireLayerBwd, String> {
    if mlp.layer != layer || attn.layer != layer {
        return Err(format!(
            "assemble_wire_layer_bwd: layer mismatch (want {layer}, mlp {}, attn {})",
            mlp.layer, attn.layer
        ));
    }
    let mut units = Vec::with_capacity(mlp.port_units.len() + attn.port_units.len());
    units.extend(mlp.port_units.iter().cloned());
    units.extend(attn.port_units.iter().cloned());
    Ok(WireLayerBwd { layer, units })
}

#[cfg(feature = "field_k3")]
/// Assemble one layer's `13` raised backward W-DS wire entries in exact
/// `schedule_ks_m1_exec_dims` per-layer order:
/// `wq_t(0..nq)`, `wk_t(g), wv_t(g)` (`0..nkv`), `wo_t(0..nq)`, `gate_t`, `up_t`, `down_t`.
pub fn assemble_layer_wds_bwd(
    attn: &AttnBwdLayerChainProof,
    mlp: &MlpBwdLayerChainProof,
) -> Vec<WireRaisedWds> {
    let mut out = Vec::with_capacity(attn.wds_raised.len() + mlp.wds_raised.len());
    out.extend(attn.wds_raised.iter().cloned());
    out.extend(mlp.wds_raised.iter().cloned());
    out
}

/// Stage B.2 chained entry point for Layer `layer`'s GQA attention backward half:
/// - Places all Layer `layer` backward round blocks at `BWD_RB_BASE = 12_672` in
///   `bwd_space(BwdSpaceKind::LayerBlocks(layer))` (`1024 + layer`) and all backward scalars
///   at `BWD_RS_BASE_GROUP = 60` in `bwd_space(BwdSpaceKind::LayerScalars(layer))` (`1536 + layer`)
///   via [`LayerBwdChainSink`].
/// - Preserves the exact `for h { wg_wo; wg_wq; }`, `for g { wg_wk; wg_wv; }` D-s loop order
///   with on-demand `draw_unit_rho` matching `ds_schedule`.
/// - Runs raised degree-3 backward weight-DS (`matmul_reduce_bt_w_raised`, zero `MaskedClaim::clear`)
///   for `wq_t(0..nq)`, `wk_t(g)/wv_t(g)`, `wo_t(0..nq)` in `schedule_ks_m1_exec_dims` order.
/// - Emits the exact `95` Attn `WireMaskedUnit`s (`179` finals at Nano) + `10` `WireRaisedWds`.
#[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_bwd_layer_chain(
    p: &mut GpuPipeline,
    layer: u32,
    fwd: &AttnMaskedFwdActs<'_>,
    bwd: &AttnChainBwdWit<'_>,
    w: &AttnMaskedWeights<'_>,
    grad_attn: &DeviceResident<B>,
    dims: AttnDims,
    pubp: &AttnBwdPublicParams<'_>,
    slots: &AttnBwdSlots,
    grad_x_claim: &MaskedClaim,
    sink: &mut LayerBwdChainSink,
    t: &mut Transcript,
) -> Result<(AttnBwdMaskedClaims, AttnBwdLayerChainProof), String> {
    use crate::resident::reduce::bwd_masked::{
        batch_bwd_port, batch_bwd_port_oracles, bwd_mm_port, drms_port, dsoftmax_port_per_block,
        lift_col_prefix_point, lift_row_block_point, matmul_reduce_bt_w_raised, outer_reduce_ds,
        rope_vjp_port, split_col_prefix_blocks_port, split_port, split_row_blocks_port,
        BwdMmOrient,
    };
    use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
    use zkml_reduction::resident::attn::sound::{block_point, causal_blocks};
    use zkml_reduction::resident::reduce::masked_port::ORACLE_LAYER_MAIN;

    if sink.layer != layer {
        return Err(format!("prove_attn_bwd_layer_chain: sink layer {} != {layer}", sink.layer));
    }
    let (ns, nm, nd) = (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
    let (nq, nkv) = (dims.n_q_heads, dims.n_kv_heads);
    if nkv == 0 || nq % nkv != 0 {
        return Err(format!("attn_chain: invalid GQA ratio nq={nq}, nkv={nkv}"));
    }
    let group = nq / nkv;
    let exp_blks = causal_blocks(ns, nd);
    let n_blks = exp_blks.len();
    if bwd.heads.len() != nq
        || bwd.groups.len() != nkv
        || fwd.q.len() != nq
        || fwd.p.len() != nq
        || fwd.k.len() != nkv
        || fwd.v.len() != nkv
        || w.wq.len() != nq
        || w.wo.len() != nq
        || w.wk.len() != nkv
        || w.wv.len() != nkv
        || slots.w_wq.len() != nq
        || slots.w_wo.len() != nq
        || slots.w_wk.len() != nkv
        || slots.w_wv.len() != nkv
        || slots.g_wq.len() != nq
        || slots.g_wo.len() != nq
        || slots.g_wk.len() != nkv
        || slots.g_wv.len() != nkv
        || bwd.heads.iter().any(|h| h.causal_blocks.len() != n_blks)
        || bwd.groups.iter().any(|g| g.k_prefix_blks.len() != n_blks || g.v_prefix_blks.len() != n_blks)
    {
        return Err("attn_chain: head/group/block vector length mismatch".into());
    }

    let layer_o = ORACLE_LAYER_MAIN;

    // ---- 0. grad_x = d-RMSNorm(grad_normed, x) ---------------------------------------------
    let (grad_normed_claim, x_claim, drms) = drms_port(
        p,
        bwd.grad_normed,
        fwd.x,
        &bwd.drms_aux,
        ns,
        nm,
        grad_x_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // ---- 1. grad_normed = sum(nq Q legs + nkv K legs + nkv V legs) in oracle 6 -------------
    let legs: Vec<&DeviceResident<B>> = (0..nq)
        .map(|h| bwd.heads[h].grad_normed_q)
        .chain((0..nkv).map(|g| bwd.groups[g].grad_normed_k))
        .chain((0..nkv).map(|g| bwd.groups[g].grad_normed_v))
        .collect();
    let (leg_claims, grad_normed_split) = split_port(
        p,
        &legs,
        &grad_normed_claim,
        "bwd_attn_gn_split",
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // ---- 2. Raised degree-3 W-DS #1 & #2: wq_t(h) x nq, then wk_t(g) & wv_t(g) x nkv ------
    let mut bt_wq = Vec::with_capacity(nq);
    let mut gqp_proj = Vec::with_capacity(nq);
    for h in 0..nq {
        let leg_h = leg_claims[h].unscale_pow2(pubp.s_wq);
        let (gqp, pr) = matmul_reduce_bt_w_raised(
            p,
            bwd.heads[h].grad_q_pre,
            w.wq[h],
            ns,
            nd,
            nm,
            &leg_h,
            slots.w_wq[h],
            "wq_t",
            Some(layer),
            h as u32,
            layer_o,
            sink,
            t,
        )?;
        gqp_proj.push(gqp);
        bt_wq.push(pr);
    }

    let (mut bt_wk, mut bt_wv) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_proj, mut gv_proj) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let leg_k = leg_claims[nq + g].unscale_pow2(pubp.s_wk);
        let (gkp, prk) = matmul_reduce_bt_w_raised(
            p,
            bwd.groups[g].grad_k_pre,
            w.wk[g],
            ns,
            nd,
            nm,
            &leg_k,
            slots.w_wk[g],
            "wk_t",
            Some(layer),
            g as u32,
            layer_o,
            sink,
            t,
        )?;
        let leg_v = leg_claims[nq + nkv + g].unscale_pow2(pubp.s_wv);
        let (gv, prv) = matmul_reduce_bt_w_raised(
            p,
            bwd.groups[g].grad_v,
            w.wv[g],
            ns,
            nd,
            nm,
            &leg_v,
            slots.w_wv[g],
            "wv_t",
            Some(layer),
            g as u32,
            layer_o,
            sink,
            t,
        )?;
        gkp_proj.push(gkp);
        gv_proj.push(gv);
        bt_wk.push(prk);
        bt_wv.push(prv);
    }

    // ---- 3. MSC form D-s wgrad discharges (EXACT ds_schedule order: for h { wo; wq; }) -----
    let mut n1_claims: Vec<MaskedClaim> = Vec::with_capacity(nq + 2 * nkv);
    let mut grad_attn_claims: Vec<MaskedClaim> = Vec::with_capacity(2 * nq);
    let (mut wg_wo, mut wg_wq) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut av_claims, mut gqp_wg) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let rho_wo = draw_unit_rho(t, nm + nd);
        let (av_c, ga_wo, pr_o) = outer_reduce_ds(
            p,
            bwd.heads[h].av_norm,
            grad_attn,
            ns,
            nd,
            nm,
            &rho_wo,
            0,
            slots.g_wo[h],
            "bwd_attn_wg_wo",
            layer_o,
            sink,
            t,
        )?;
        let rho_wq = draw_unit_rho(t, nd + nm);
        let (n1_c, gqp, pr_q) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.heads[h].grad_q_pre,
            ns,
            nm,
            nd,
            &rho_wq,
            pubp.s_a_n1,
            slots.g_wq[h],
            "bwd_attn_wg_wq",
            layer_o,
            sink,
            t,
        )?;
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
        let rho_wk = draw_unit_rho(t, nd + nm);
        let (n1_k, gkp, pr_k) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.groups[g].grad_k_pre,
            ns,
            nm,
            nd,
            &rho_wk,
            pubp.s_a_n1,
            slots.g_wk[g],
            "bwd_attn_wg_wk",
            layer_o,
            sink,
            t,
        )?;
        let rho_wv = draw_unit_rho(t, nd + nm);
        let (n1_v, gv, pr_v) = outer_reduce_ds(
            p,
            fwd.n1,
            bwd.groups[g].grad_v,
            ns,
            nm,
            nd,
            &rho_wv,
            pubp.s_a_n1,
            slots.g_wv[g],
            "bwd_attn_wg_wv",
            layer_o,
            sink,
            t,
        )?;
        n1_claims.push(n1_k);
        n1_claims.push(n1_v);
        gkp_wg.push(gkp);
        gv_wg.push(gv);
        wg_wk.push(pr_k);
        wg_wv.push(pr_v);
    }

    // ---- 4. Reconcile proj + wgrad claims on grad_q_pre, grad_k_pre, grad_v ----------------
    let (mut gqp_batch, mut gqp_claim) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = batch_bwd_port(
            p,
            bwd.heads[h].grad_q_pre,
            ns + nd,
            &[gqp_wg[h].clone(), gqp_proj[h].clone()],
            "bwd_attn_gqp_batch",
            layer_o,
            sink,
            t,
        )?;
        gqp_claim.push(c);
        gqp_batch.push(pr.ok_or("attn_chain: expected grad_q_pre batch")?);
    }
    let (mut gkp_batch, mut gv_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut gkp_claim, mut gv_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (ck, prk) = batch_bwd_port(
            p,
            bwd.groups[g].grad_k_pre,
            ns + nd,
            &[gkp_wg[g].clone(), gkp_proj[g].clone()],
            "bwd_attn_gkp_batch",
            layer_o,
            sink,
            t,
        )?;
        let (cv, prv) = batch_bwd_port(
            p,
            bwd.groups[g].grad_v,
            ns + nd,
            &[gv_wg[g].clone(), gv_proj[g].clone()],
            "bwd_attn_gv_batch",
            layer_o,
            sink,
            t,
        )?;
        gkp_claim.push(ck);
        gv_claim.push(cv);
        gkp_batch.push(prk.ok_or("attn_chain: expected grad_k_pre batch")?);
        gv_batch.push(prv.ok_or("attn_chain: expected grad_v batch")?);
    }

    // ---- 5. Resident RoPE VJP --------------------------------------------------------------
    let (mut q_rope_vjp, mut gqr_claim) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = rope_vjp_port(
            p,
            bwd.heads[h].grad_q_roped,
            pubp.rope_c,
            pubp.rope_s,
            ns + nd,
            &gqp_claim[h],
            "bwd_attn_q_rope_vjp",
            layer_o,
            sink,
            t,
        )?;
        gqr_claim.push(c);
        q_rope_vjp.push(pr);
    }
    let (mut k_rope_vjp, mut gkr_claim) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (c, pr) = rope_vjp_port(
            p,
            bwd.groups[g].grad_k_roped,
            pubp.rope_c,
            pubp.rope_s,
            ns + nd,
            &gkp_claim[g],
            "bwd_attn_k_rope_vjp",
            layer_o,
            sink,
            t,
        )?;
        gkr_claim.push(c);
        k_rope_vjp.push(pr);
    }

    // ---- 6. Per-causal-block grad_scores_1: grad_q_roped[h, b] = grad_scores[h, b] * K[g, 0..2^ncv]
    let mut k_from_h: Vec<Vec<MaskedClaim>> = vec![Vec::new(); nkv];
    let mut v_from_h: Vec<Vec<MaskedClaim>> = vec![Vec::new(); nkv];
    let mut gqr_block_split = Vec::with_capacity(nq);
    let mut qk_mm_blocks = Vec::with_capacity(nq);
    let mut gs1_lifted: Vec<Vec<MaskedClaim>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let row_blks: Vec<(&DeviceResident<B>, (usize, usize, usize))> = bwd.heads[h]
            .causal_blocks
            .iter()
            .zip(&exp_blks)
            .map(|(cb, &blk)| (cb.grad_q_roped_blk, blk))
            .collect();
        let (gqr_blks, sp_pr) = split_row_blocks_port(
            p,
            &row_blks,
            ns,
            nd,
            &gqr_claim[h],
            "bwd_attn_gqr_blk_split",
            layer_o,
            sink,
            t,
        )?;
        gqr_block_split.push(sp_pr);

        let mut h_mm = Vec::with_capacity(n_blks);
        let mut h_gs1 = Vec::with_capacity(n_blks);
        for (bi, &blk) in exp_blks.iter().enumerate() {
            let (nrv, ncv, _row_lo) = blk;
            let (mut gs_b, mut k_b, pr) = bwd_mm_port(
                p,
                bwd.heads[h].causal_blocks[bi].grad_scores_blk,
                bwd.groups[g].k_prefix_blks[bi],
                BwdMmOrient::Normal,
                nrv,
                ncv,
                nd,
                &gqr_blks[bi],
                "bwd_attn_grad_scores_1",
                layer_o,
                sink,
                t,
            )?;
            gs_b.claim.point = block_point(ns, blk, &gs_b.claim.point);
            k_b.claim.point = lift_col_prefix_point(ns, nd, ncv, &k_b.claim.point);
            h_gs1.push(gs_b);
            k_from_h[g].push(k_b);
            h_mm.push(pr);
        }
        qk_mm_blocks.push(h_mm);
        gs1_lifted.push(h_gs1);
    }

    // ---- 7. Masked GQA fan-in: grad_K_roped[g] = sum_{h in g} grad_k_contrib[h] ------------
    let mut kd_contrib: Vec<Option<MaskedClaim>> = vec![None; nq];
    let mut kd_fanin = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let hs: Vec<usize> = (g * group..(g + 1) * group).collect();
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| bwd.heads[h].grad_k_contribution).collect();
        let (cs, pr) = split_port(
            p,
            &terms,
            &gkr_claim[g],
            "bwd_attn_kd_fanin",
            layer_o,
            sink,
            t,
        )?;
        for (i, &h) in hs.iter().enumerate() {
            kd_contrib[h] = Some(cs[i].clone());
        }
        kd_fanin.push(pr);
    }

    // ---- 8. Per-causal-block grad_scores_2: grad_k_contrib[h, b] = grad_scores[h, b]^T * Q[h, b]
    let mut kdc_block_split = Vec::with_capacity(nq);
    let mut kd_outer_blocks = Vec::with_capacity(nq);
    let mut gs2_lifted: Vec<Vec<MaskedClaim>> = Vec::with_capacity(nq);
    let mut q_blk_batch = Vec::with_capacity(nq);
    let mut q_claims = Vec::with_capacity(nq);
    for h in 0..nq {
        let c_in = kd_contrib[h].as_ref().ok_or("attn_chain: missing kd_contrib")?;
        let pfx_blks: Vec<(&DeviceResident<B>, (usize, usize, usize))> = bwd.heads[h]
            .causal_blocks
            .iter()
            .zip(&exp_blks)
            .map(|(cb, &blk)| (cb.grad_k_contrib_blk, blk))
            .collect();
        let (kdc_blks, sp_pr) = split_col_prefix_blocks_port(
            p,
            &pfx_blks,
            ns,
            nd,
            c_in,
            "bwd_attn_kdc_blk_split",
            layer_o,
            sink,
            t,
        )?;
        kdc_block_split.push(sp_pr);

        let mut h_mm = Vec::with_capacity(n_blks);
        let mut h_gs2 = Vec::with_capacity(n_blks);
        let mut h_q = Vec::with_capacity(n_blks);
        for (bi, &blk) in exp_blks.iter().enumerate() {
            let (nrv, ncv, _row_lo) = blk;
            let (mut gs_b, mut q_b, pr) = bwd_mm_port(
                p,
                bwd.heads[h].causal_blocks[bi].grad_scores_blk,
                bwd.heads[h].causal_blocks[bi].q_blk,
                BwdMmOrient::TransposeLeft,
                nrv,
                ncv,
                nd,
                &kdc_blks[bi],
                "bwd_attn_grad_scores_2",
                layer_o,
                sink,
                t,
            )?;
            gs_b.claim.point = block_point(ns, blk, &gs_b.claim.point);
            q_b.claim.point = lift_row_block_point(ns, nd, blk, &q_b.claim.point);
            h_gs2.push(gs_b);
            h_q.push(q_b);
            h_mm.push(pr);
        }
        let (q_c, qb_pr) = batch_bwd_port(
            p,
            fwd.q[h],
            ns + nd,
            &h_q,
            "bwd_attn_q_blk_batch",
            layer_o,
            sink,
            t,
        )?;
        q_claims.push(q_c);
        q_blk_batch.push(qb_pr);
        kd_outer_blocks.push(h_mm);
        gs2_lifted.push(h_gs2);
    }

    // ---- 9. Batch grad_scores, undo 1/sqrt(d) affine, per-block dsoftmax -------------------
    let (mut gs_batch, mut dsoftmax_pr) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let (mut gp_blk_claims, mut p1) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let mut all_gs = Vec::with_capacity(2 * n_blks);
        all_gs.extend(gs1_lifted[h].iter().cloned());
        all_gs.extend(gs2_lifted[h].iter().cloned());
        let (gs, pr) = batch_bwd_port(
            p,
            bwd.heads[h].grad_scores,
            2 * ns,
            &all_gs,
            "bwd_attn_gs_batch",
            layer_o,
            sink,
            t,
        )?;
        let gs_scaled = gs.unscale_pow2(pubp.half as i32);
        let dsm_blks: Vec<CausalBlockBwd<'_>> = bwd.heads[h]
            .causal_blocks
            .iter()
            .map(|cb| CausalBlockBwd {
                blk: cb.dsm.blk,
                p_blk: cb.dsm.p_blk,
                grad_p_blk: cb.dsm.grad_p_blk,
                dot_blk: cb.dsm.dot_blk,
            })
            .collect();
        let (gp_blks, p_c, ds) = dsoftmax_port_per_block(
            p,
            fwd.p[h],
            &dsm_blks,
            ns,
            nd,
            &gs_scaled,
            layer_o,
            sink,
            t,
        )?;
        gs_batch.push(pr.ok_or("attn_chain: expected grad_scores batch")?);
        dsoftmax_pr.push(ds);
        gp_blk_claims.push(gp_blks);
        p1.push(p_c);
    }

    // ---- 10. Per-causal-block grad_av_1: grad_P[h, b] = grad_av[h, b] * V[g, 0..2^ncv]^T ---
    let mut bt_v_blocks = Vec::with_capacity(nq);
    let mut gav1_lifted: Vec<Vec<MaskedClaim>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let mut h_mm = Vec::with_capacity(n_blks);
        let mut h_gav1 = Vec::with_capacity(n_blks);
        for (bi, &blk) in exp_blks.iter().enumerate() {
            let (nrv, ncv, _row_lo) = blk;
            let (mut gav_b, mut v_b, pr) = bwd_mm_port(
                p,
                bwd.heads[h].causal_blocks[bi].grad_av_blk,
                bwd.groups[g].v_prefix_blks[bi],
                BwdMmOrient::TransposeRight,
                nrv,
                nd,
                ncv,
                &gp_blk_claims[h][bi],
                "bwd_attn_grad_av_1",
                layer_o,
                sink,
                t,
            )?;
            gav_b.claim.point = lift_row_block_point(ns, nd, blk, &gav_b.claim.point);
            v_b.claim.point = lift_col_prefix_point(ns, nd, ncv, &v_b.claim.point);
            h_gav1.push(gav_b);
            v_from_h[g].push(v_b);
            h_mm.push(pr);
        }
        bt_v_blocks.push(h_mm);
        gav1_lifted.push(h_gav1);
    }

    // ---- 11. Masked GQA fan-in: grad_V[g] = sum_{h in g} grad_v_contrib[h] -----------------
    let mut vd_contrib: Vec<Option<MaskedClaim>> = vec![None; nq];
    let mut vd_fanin = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let hs: Vec<usize> = (g * group..(g + 1) * group).collect();
        let terms: Vec<&DeviceResident<B>> =
            hs.iter().map(|&h| bwd.heads[h].grad_v_contribution).collect();
        let (cs, pr) = split_port(
            p,
            &terms,
            &gv_claim[g],
            "bwd_attn_vd_fanin",
            layer_o,
            sink,
            t,
        )?;
        for (i, &h) in hs.iter().enumerate() {
            vd_contrib[h] = Some(cs[i].clone());
        }
        vd_fanin.push(pr);
    }

    // ---- 12. grad_av_2: grad_v_contrib[h] = P[h]^T * grad_av[h] (TransposeLeft) ------------
    let (mut vd_outer, mut gav2, mut p2) =
        (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let c_in = vd_contrib[h].as_ref().ok_or("attn_chain: missing vd_contrib")?;
        let (p_c, gav, pr) = bwd_mm_port(
            p,
            fwd.p[h],
            bwd.heads[h].grad_av,
            BwdMmOrient::TransposeLeft,
            ns,
            ns,
            nd,
            c_in,
            "bwd_attn_grad_av_2",
            layer_o,
            sink,
            t,
        )?;
        p2.push(p_c);
        gav2.push(gav);
        vd_outer.push(pr);
    }

    // ---- 13. Batch grad_av -> oracle 6, Raised degree-3 W-DS #3: wo_t(h) (k = nm) ----------
    let (mut gav_batch, mut bt_wo) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let mut all_gav = Vec::with_capacity(n_blks + 1);
        all_gav.extend(gav1_lifted[h].iter().cloned());
        all_gav.push(gav2[h].clone());
        let (gav, pr) = batch_bwd_port_oracles(
            p,
            bwd.heads[h].grad_av,
            ns + nd,
            &all_gav,
            "bwd_attn_gav_batch",
            layer_o,
            ORACLE_BOUNDARY,
            sink,
            t,
        )?;
        let gav_in = gav.unscale_pow2(pubp.s_wo);
        let (ga_av, pr_o) = matmul_reduce_bt_w_raised(
            p,
            grad_attn,
            w.wo[h],
            ns,
            nm,
            nd,
            &gav_in,
            slots.w_wo[h],
            "wo_t",
            Some(layer),
            h as u32,
            layer_o,
            sink,
            t,
        )?;
        gav_batch.push(pr.ok_or("attn_chain: expected grad_av batch")?);
        grad_attn_claims.push(ga_av);
        bt_wo.push(pr_o);
    }

    // ---- 14. p_3: Close the diamond av_norm[h] = P[h] * V[g] (Normal) ----------------------
    let (mut av_mm, mut p3) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let g = h / group;
        let (p_c, v_c, pr) = bwd_mm_port(
            p,
            fwd.p[h],
            fwd.v[g],
            BwdMmOrient::Normal,
            ns,
            ns,
            nd,
            &av_claims[h],
            "bwd_attn_p_3",
            layer_o,
            sink,
            t,
        )?;
        p3.push(p_c);
        v_from_h[g].push(v_c);
        av_mm.push(pr);
    }

    // ---- 15. batch_p: Batch {P#1, P#2, P#3} per query head ---------------------------------
    let (mut p_batch, mut p_anchor) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for h in 0..nq {
        let (c, pr) = batch_bwd_port(
            p,
            fwd.p[h],
            2 * ns,
            &[p1[h].clone(), p2[h].clone(), p3[h].clone()],
            "bwd_attn_p_batch",
            layer_o,
            sink,
            t,
        )?;
        p_anchor.push(c);
        p_batch.push(pr.ok_or("attn_chain: expected P batch")?);
    }

    // ---- 16. batch_k_join / batch_v_join: GQA joins on K[g] and V[g] -----------------------
    let (mut k_batch, mut v_batch) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    let (mut k_claims, mut v_claims) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
    for g in 0..nkv {
        let (kc, kb) = batch_bwd_port(
            p,
            fwd.k[g],
            ns + nd,
            &k_from_h[g],
            "bwd_attn_k_join",
            layer_o,
            sink,
            t,
        )?;
        let (vc, vb) = batch_bwd_port(
            p,
            fwd.v[g],
            ns + nd,
            &v_from_h[g],
            "bwd_attn_v_join",
            layer_o,
            sink,
            t,
        )?;
        k_claims.push(kc);
        v_claims.push(vc);
        k_batch.push(kb);
        v_batch.push(vb);
    }

    // ---- 17/18. batch_n1 / batch_grad_attn -------------------------------------------------
    let (n1_claim, n1_batch_opt) = batch_bwd_port(
        p,
        fwd.n1,
        ns + nm,
        &n1_claims,
        "bwd_attn_n1_batch",
        layer_o,
        sink,
        t,
    )?;
    let (grad_attn_claim, grad_attn_batch_opt) = batch_bwd_port(
        p,
        grad_attn,
        ns + nm,
        &grad_attn_claims,
        "bwd_attn_ga_batch",
        layer_o,
        sink,
        t,
    )?;

    let n1_batch = n1_batch_opt.ok_or("attn_chain: expected n1 batch")?;
    let grad_attn_batch = grad_attn_batch_opt.ok_or("attn_chain: expected grad_attn batch")?;

    // Collect raised W-DS wire entries in schedule_ks_m1_exec_dims order:
    // wq_t(0..nq), wk_t(g)/wv_t(g) (0..nkv), wo_t(0..nq).
    let mut wds_raised = Vec::with_capacity(2 * nq + 2 * nkv);
    for pr in &bt_wq {
        wds_raised.push(wire_raised_wds(pr));
    }
    for g in 0..nkv {
        wds_raised.push(wire_raised_wds(&bt_wk[g]));
        wds_raised.push(wire_raised_wds(&bt_wv[g]));
    }
    for pr in &bt_wo {
        wds_raised.push(wire_raised_wds(pr));
    }

    let mut head_proofs = Vec::with_capacity(nq);
    for _ in 0..nq {
        head_proofs.push(AttnBwdHeadLayerChainProof {
            bt_wq: bt_wq.remove(0),
            wg_wo: wg_wo.remove(0),
            wg_wq: wg_wq.remove(0),
            gqp_batch: gqp_batch.remove(0),
            q_rope_vjp: q_rope_vjp.remove(0),
            gqr_block_split: gqr_block_split.remove(0),
            qk_mm_blocks: qk_mm_blocks.remove(0),
            kdc_block_split: kdc_block_split.remove(0),
            kd_outer_blocks: kd_outer_blocks.remove(0),
            q_blk_batch: q_blk_batch.remove(0),
            gs_batch: gs_batch.remove(0),
            dsoftmax: dsoftmax_pr.remove(0),
            bt_v_blocks: bt_v_blocks.remove(0),
            vd_outer: vd_outer.remove(0),
            gav_batch: gav_batch.remove(0),
            bt_wo: bt_wo.remove(0),
            av_mm: av_mm.remove(0),
            p_batch: p_batch.remove(0),
        });
    }
    let mut group_proofs = Vec::with_capacity(nkv);
    for _ in 0..nkv {
        group_proofs.push(AttnBwdGroupLayerChainProof {
            bt_wk: bt_wk.remove(0),
            bt_wv: bt_wv.remove(0),
            wg_wk: wg_wk.remove(0),
            wg_wv: wg_wv.remove(0),
            gkp_batch: gkp_batch.remove(0),
            gv_batch: gv_batch.remove(0),
            k_rope_vjp: k_rope_vjp.remove(0),
            kd_fanin: kd_fanin.remove(0),
            vd_fanin: vd_fanin.remove(0),
            k_batch: k_batch.remove(0),
            v_batch: v_batch.remove(0),
        });
    }

    let port_units = build_attn_port_units(
        &drms,
        &grad_normed_split,
        &head_proofs,
        &group_proofs,
        &n1_batch,
        &grad_attn_batch,
        grad_normed_claim.claim.value,
        x_claim.claim.value,
    )?;

    Ok((
        AttnBwdMaskedClaims {
            grad_attn: grad_attn_claim,
            x: x_claim,
            n1: n1_claim,
            q: q_claims,
            k: k_claims,
            v: v_claims,
            p: p_anchor,
        },
        AttnBwdLayerChainProof {
            layer,
            drms,
            grad_normed_split,
            heads: head_proofs,
            groups: group_proofs,
            n1_batch,
            grad_attn_batch,
            port_units,
            wds_raised,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::fasr_next::fs::{absorb_ext, challenges};
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::bwd::DS_RHO;

    #[cfg(feature = "field_k3")]
    #[test]
    #[ignore = "retired: legacy 103-unit assembler; the chain emits the 67-unit bwd_port_units schedule"]
    fn layer_bwd_chain_wire_assembly_matches_bwd_port_units_and_screens_payload() {
        use super::super::mlp_masked::build_mlp_port_units;
        use crate::resident::reduce::bwd_masked::{
            BwdMmOrient, DmulPortProof, DsiluPortProof, DsoftmaxBlockProof, OuterDsProof,
        };
        use zkml_reduction::fasr_next::c2p_verify::v4::PeGeo;
        use zkml_reduction::fasr_next::msc::{LinClaim, NAME_DROP_RAISE};
        use zkml_reduction::skel::msc_prove::schedule_ks_m1_exec_dims;
        use zkml_reduction::skel::v4v::bwd::{ds_degs, ds_schedule, sched_dims_of, DsScales};
        use zkml_reduction::skel::v4v::bwd_head::{ce_scale, LossMask};
        use zkml_reduction::skel::v4v::bwd_layer::{aux_schedule, bwd_port_units, head_direct};
        use zkml_reduction::tv::m1_bwd_section::{
            screen_chain_payload, M1BwdChainPayload, WireMaskedUnit, WireRaisedWds,
        };

        let dummy_port = |n_finals: usize| MaskedPort {
            mu_t: E::from(1u64),
            rounds: vec![vec![E::from(2u64), E::from(3u64)]],
            finals: vec![E::from(4u64); n_finals],
        };
        let dummy_mm = |orient: BwdMmOrient| BwdMmProof { orient, masked: dummy_port(2) };
        let dummy_outer = || OuterDsProof {
            masked: dummy_port(2),
            closing: LinClaim { terms: Vec::new(), value: E::zero() },
        };
        let dummy_raised = |k: usize| {
            let mut rounds: Vec<Vec<E>> = (0..k.saturating_sub(1))
                .map(|_| vec![E::from(2u64), E::from(3u64)])
                .collect();
            rounds.push(vec![E::from(2u64), E::from(3u64), E::from(4u64)]);
            MscRaisedProof { mu_t: E::from(1u64), rounds, a: E::from(5u64) }
        };
        let dummy_drms = || DrmsPortProof {
            term1: dummy_port(2),
            term2: dummy_port(2),
            coef_had: dummy_port(2),
            r_cube_had: dummy_port(2),
            r_sq_had: dummy_port(2),
            rowscale_batch: dummy_port(1),
            dot_check: dummy_port(2),
            grad_n_batch: dummy_port(1),
            x_batch: dummy_port(1),
            oend_closings: Vec::new(),
        };

        let shape = (1u32, 256u32, 8u32);
        let g = PeGeo::of_shape(shape).unwrap();
        let exec = schedule_ks_m1_exec_dims(&sched_dims_of(&g)).unwrap();
        let bwd_exec: Vec<_> = exec.iter().filter(|e| e.is_bwd).copied().collect();
        assert_eq!(bwd_exec.len(), 105);

        let port_spec = bwd_port_units(4, 1, 4).unwrap();
        assert_eq!(port_spec.len(), 67);

        // Assemble all 8 Nano layers in reverse order (l = 7..0).
        let mut layers = Vec::with_capacity(8);
        let mut wds_bwd = Vec::with_capacity(105);
        // Head unembed_t (k = n_vocab = 12 at Nano) comes first in schedule_ks_m1_exec_dims.
        wds_bwd.push(wire_raised_wds(&dummy_raised(g.n_vocab as usize)));

        for l in (0..8u32).rev() {
            let mlp_drms = dummy_drms();
            let mlp_split = SplitPortProof { masked_legs: vec![E::from(1u64); 2], closing: None };
            let dsilu = DsiluPortProof {
                grad_gate_had: dummy_port(2),
                lookup_lambda: E::from(2u64),
                masked_gate_at_sp: E::from(3u64),
                lookup_fold: dummy_port(1),
            };
            let dmul = DmulPortProof {
                grad_silu_had: dummy_port(2),
                grad_up_had: dummy_port(2),
                grad_h_batch: dummy_port(1),
            };
            let (gb, ub, gob, nb) = (dummy_port(1), dummy_port(1), dummy_port(1), dummy_port(1));
            let mlp_ports = build_mlp_port_units(
                &mlp_drms, &mlp_split, &gb, &ub, &dsilu, &dmul, &gob, &nb,
                E::from(1u64), E::from(2u64), E::from(3u64), E::from(4u64),
                E::from(5u64), E::from(6u64), E::from(7u64),
            );
            let (bt_gate, bt_up, bt_down) = (dummy_raised(10), dummy_raised(10), dummy_raised(8));
            let mlp_pf = MlpBwdLayerChainProof {
                layer: l,
                drms: mlp_drms,
                grad_normed_split: mlp_split,
                wds_raised: vec![wire_raised_wds(&bt_gate), wire_raised_wds(&bt_up), wire_raised_wds(&bt_down)],
                bt_gate,
                bt_up,
                wg_down: dummy_outer(),
                wg_gate: dummy_outer(),
                wg_up: dummy_outer(),
                gate_batch: gb,
                up_batch: ub,
                dsilu,
                dmul,
                bt_down,
                grad_out_batch: gob,
                normed_batch: nb,
                port_units: mlp_ports,
            };

            let attn_drms = dummy_drms();
            let attn_split = SplitPortProof { masked_legs: vec![E::from(1u64); 6], closing: None };
            let heads: Vec<_> = (0..4)
                .map(|_| AttnBwdHeadLayerChainProof {
                    bt_wq: dummy_raised(6),
                    wg_wo: dummy_outer(),
                    wg_wq: dummy_outer(),
                    gqp_batch: dummy_port(1),
                    q_rope_vjp: dummy_port(1),
                    gqr_block_split: SplitPortProof { masked_legs: vec![E::from(1u64); 4], closing: None },
                    qk_mm_blocks: (0..4).map(|_| dummy_mm(BwdMmOrient::Normal)).collect(),
                    kdc_block_split: SplitPortProof { masked_legs: vec![E::from(1u64); 4], closing: None },
                    kd_outer_blocks: (0..4).map(|_| dummy_mm(BwdMmOrient::TransposeLeft)).collect(),
                    q_blk_batch: Some(dummy_port(1)),
                    gs_batch: dummy_port(1),
                    dsoftmax: DsoftmaxPerBlockProof {
                        blocks: (0..4)
                            .map(|b| DsoftmaxBlockProof {
                                blk: (5, 5, b * 32),
                                term1: dummy_port(2),
                                term2: dummy_port(2),
                                dot_check: dummy_port(2),
                            })
                            .collect(),
                        p_batch: dummy_port(1),
                        gp_block_batches: (0..4).map(|_| dummy_port(1)).collect(),
                    },
                    bt_v_blocks: (0..4).map(|_| dummy_mm(BwdMmOrient::TransposeRight)).collect(),
                    vd_outer: dummy_mm(BwdMmOrient::TransposeLeft),
                    gav_batch: dummy_port(1),
                    bt_wo: dummy_raised(8),
                    av_mm: dummy_mm(BwdMmOrient::Normal),
                    p_batch: dummy_port(1),
                })
                .collect();
            let groups = vec![AttnBwdGroupLayerChainProof {
                bt_wk: dummy_raised(6),
                bt_wv: dummy_raised(6),
                wg_wk: dummy_outer(),
                wg_wv: dummy_outer(),
                gkp_batch: dummy_port(1),
                gv_batch: dummy_port(1),
                k_rope_vjp: dummy_port(1),
                kd_fanin: SplitPortProof { masked_legs: vec![E::from(1u64); 4], closing: None },
                vd_fanin: SplitPortProof { masked_legs: vec![E::from(1u64); 4], closing: None },
                k_batch: Some(dummy_port(1)),
                v_batch: Some(dummy_port(1)),
            }];
            let (n1b, gab) = (dummy_port(1), dummy_port(1));
            let attn_ports = build_attn_port_units(
                &attn_drms, &attn_split, &heads, &groups, &n1b, &gab, E::from(1u64), E::from(2u64),
            )
            .unwrap();
            let mut attn_wds: Vec<WireRaisedWds> = Vec::with_capacity(10);
            for h in &heads {
                attn_wds.push(wire_raised_wds(&h.bt_wq));
            }
            for gr in &groups {
                attn_wds.push(wire_raised_wds(&gr.bt_wk));
                attn_wds.push(wire_raised_wds(&gr.bt_wv));
            }
            for h in &heads {
                attn_wds.push(wire_raised_wds(&h.bt_wo));
            }
            let attn_pf = AttnBwdLayerChainProof {
                layer: l,
                drms: attn_drms,
                grad_normed_split: attn_split,
                heads,
                groups,
                n1_batch: n1b,
                grad_attn_batch: gab,
                port_units: attn_ports,
                wds_raised: attn_wds,
            };

            let wire_layer = assemble_wire_layer_bwd(l, &mlp_pf, &attn_pf).unwrap();
            assert_eq!(wire_layer.units.len(), 103);
            let finals_sum: usize = wire_layer.units.iter().map(|u| u.finals.len()).sum();
            assert_eq!(finals_sum, 192);
            layers.push(wire_layer);

            let layer_wds = assemble_layer_wds_bwd(&attn_pf, &mlp_pf);
            assert_eq!(layer_wds.len(), 13);
            wds_bwd.extend(layer_wds);
        }

        // Verify the complete payload passes Phase 0's frozen screen_chain_payload!
        let ds_specs = ds_schedule(&g, true);
        let ds_units: Vec<WireMaskedUnit> = ds_specs
            .iter()
            .map(|s| {
                let (k, base, nf) = s.kind.rounds(&g);
                let (degs, _) = ds_degs(k, base, nf);
                WireMaskedUnit {
                    mu_t: E::from(1u64),
                    round_polys: degs.iter().map(|&d| vec![E::from(2u64); d]).collect(),
                    finals: vec![E::from(3u64); nf],
                }
            })
            .collect();
        let aux_specs = aux_schedule(&g, true);
        let aux_units: Vec<WireMaskedUnit> = aux_specs
            .iter()
            .map(|s| WireMaskedUnit {
                mu_t: E::from(1u64),
                round_polys: s.degs.iter().map(|&d| vec![E::from(2u64); d]).collect(),
                finals: vec![E::from(3u64); s.finals],
            })
            .collect();
        let loss_mask = LossMask::Full;
        let payload = M1BwdChainPayload {
            shape,
            gains: true,
            loss_mask: loss_mask.clone(),
            ce_scale: ce_scale(&loss_mask, 256).unwrap(),
            ds_scales: DsScales::default(),
            final_rf_frac: 0,
            layer_rf_fracs: vec![0; 2 * shape.2 as usize],
            adamw_mr_next: None,
            ds_units,
            a_scat: E::from(9u64),
            aux_units,
            head_direct: vec![E::from(11u64); head_direct(true).len()],
            wds_bwd,
            layers,
            head_tie: None,
        };
        screen_chain_payload(shape, true, &payload, false).unwrap();

        // Positive control 1: dropping raise on any layer W-DS fails with NAME_DROP_RAISE.
        let mut dropped = payload.clone();
        dropped.wds_bwd[5].rounds.last_mut().unwrap().truncate(2);
        let err = screen_chain_payload(shape, true, &dropped, false).unwrap_err();
        assert!(err.why.contains(NAME_DROP_RAISE), "drop-raise must fail with NAME_DROP_RAISE: {}", err.why);

        // Positive control 2: dropping 1 layer port unit fails screen_chain_payload.
        let mut short_layer = payload;
        short_layer.layers[0].units.pop();
        assert!(screen_chain_payload(shape, true, &short_layer, false).is_err());
    }

    #[test]
    fn r13_attn_on_demand_rho_sequence_matches_ds_schedule_order() {
        let (nq, nkv, len) = (4usize, 1usize, 14usize); // Nano attention: 4q/1kv, nm(8)+nd(6)=14
        let mut t_prover = Transcript::new(b"test.r13.attn");
        let mut t_verifier = Transcript::new(b"test.r13.attn");
        let mut t_upfront = Transcript::new(b"test.r13.attn");

        let upfront = AttnBwdRhos::draw(
            AttnDims { n_s_vars: 8, n_model_vars: 8, n_dim_vars: 6, n_q_heads: nq, n_kv_heads: nkv },
            &mut t_upfront,
        );

        let mut on_demand_wo = Vec::with_capacity(nq);
        for h in 0..nq {
            let rho_wo_p = draw_unit_rho(&mut t_prover, len);
            let rho_wo_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
            assert_eq!(rho_wo_p, rho_wo_v, "wo head {h} must match DsRun::unit");
            absorb_ext(&mut TView::new(&mut t_prover), SC_FINALS, &[rho_wo_p[0]]);
            absorb_ext(&mut TView::new(&mut t_verifier), SC_FINALS, &[rho_wo_v[0]]);
            on_demand_wo.push(rho_wo_p);

            let rho_wq_p = draw_unit_rho(&mut t_prover, len);
            let rho_wq_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
            assert_eq!(rho_wq_p, rho_wq_v, "wq head {h} must match DsRun::unit");
            absorb_ext(&mut TView::new(&mut t_prover), SC_FINALS, &[rho_wq_p[0]]);
            absorb_ext(&mut TView::new(&mut t_verifier), SC_FINALS, &[rho_wq_v[0]]);
        }
        for g in 0..nkv {
            let rho_wk_p = draw_unit_rho(&mut t_prover, len);
            let rho_wk_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
            assert_eq!(rho_wk_p, rho_wk_v, "wk group {g} must match DsRun::unit");
            absorb_ext(&mut TView::new(&mut t_prover), SC_FINALS, &[rho_wk_p[0]]);
            absorb_ext(&mut TView::new(&mut t_verifier), SC_FINALS, &[rho_wk_v[0]]);

            let rho_wv_p = draw_unit_rho(&mut t_prover, len);
            let rho_wv_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
            assert_eq!(rho_wv_p, rho_wv_v, "wv group {g} must match DsRun::unit");
        }
        assert_eq!(t_prover.digest(), t_verifier.digest());
        assert_ne!(on_demand_wo[0], upfront.wo[0], "on-demand tv/ds_rho must differ from upfront draw");
    }
}
