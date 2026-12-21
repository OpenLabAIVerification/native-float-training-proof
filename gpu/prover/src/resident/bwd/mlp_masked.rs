//! Training verification (Lane 3): masked T7 MLP backward (SwiGLU `gate`/`up`/`down`).
//! Author: Deepak Buddha
//!
//! Private-safe from line 1:
//! - Reuses the clear T7 backward graph (`src/resident/mlp/sound.rs`) with every
//!   clear reveal eliminated:
//!   - zero `g` residual split reveal (`split_port`)
//!   - zero `sum_sq`, `r_magnitude`, `dot`, or `t1` reveal (`drms_port`, committed
//!     `drms_dot_i` + `rowscale_vec_i` in oracle 6)
//!   - zero `perm` reveal (`dsilu_port`, masked home-scalar fold)
//!   - zero `g_W(rho)` reveal (`outer_reduce_ds`, MSC form D-s on oracle 6)
//!   - zero weight-final reveal (`matmul_reduce_bt_w`, oracle 5)
//! - Follows the frozen Section 2.5 backward weight-DS order:
//!   1. `gate^T` (`k = nf = 10` at Nano)
//!   2. `up^T`   (`k = nf = 10` at Nano)
//!   3. `down^T` (`k = nm = 8`  at Nano)
//! - Preserves the T7 `h_op` operand edge (`grad_Wdown = h_op^T * grad_out`)
//!   and exports `h_op` to the caller so forward's `h_op` cast links tightly.
//! - Device-first: no host fallback on any masked device path.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
#[cfg(feature = "field_k3")]
use crate::resident::reduce::bwd_masked::{wire_raised_wds, wire_unit_from_masked_port};
use crate::resident::reduce::bwd_masked::{
    DmulPortProof, DrmsAuxResident, DrmsPortProof,
    DsiluPortProof, LayerBwdChainSink, MaskedClaim, MatmulBtMaskedProof, OuterDsProof, SlotDesc,
    SplitPortProof,
};
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::fasr_next::msc::MscRaisedProof;
use zkml_reduction::resident::mlp::sound::MlpHalfDims;
use zkml_reduction::resident::reduce::masked_port::MaskedPort;
#[cfg(feature = "field_k3")]
use zkml_reduction::tv::m1_bwd_section::{WireMaskedUnit, WireRaisedWds};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Forward MLP activations kept resident on device for the backward spine.
pub struct MlpMaskedFwdActs<'a> {
    /// Pre-RMSNorm MLP input `xc` (`S x dm`).
    pub xc: &'a DeviceResident<B>,
    /// Post-RMSNorm input `normed` (`S x dm`), contracted by `g_gate` and `g_up`.
    pub normed: &'a DeviceResident<B>,
    /// Pre-SiLU `gate` (`S x ff`).
    pub gate: &'a DeviceResident<B>,
    /// `silu(gate)` (`S x ff`).
    pub silu: &'a DeviceResident<B>,
    /// Up-projection output `up` (`S x ff`).
    pub up: &'a DeviceResident<B>,
    /// Quantized operand `h_op` (`S x ff`) contracted by `g_down = h_op^T * grad_out`.
    pub h_op: &'a DeviceResident<B>,
}

/// Device-resident MLP backward witness tensors (zero host extraction).
pub struct MlpMaskedBwdWit<'a> {
    pub grad_normed: &'a DeviceResident<B>,
    pub grad_normed_g: &'a DeviceResident<B>,
    pub grad_normed_u: &'a DeviceResident<B>,
    pub grad_gate: &'a DeviceResident<B>,
    pub grad_up: &'a DeviceResident<B>,
    pub grad_silu: &'a DeviceResident<B>,
    pub silu_prime: &'a DeviceResident<B>,
    pub grad_h: &'a DeviceResident<B>,
    pub drms_aux: DrmsAuxResident<'a>,
}

/// Device-resident MLP weights committed in oracle 5 (`W_gate`, `W_up`, `W_down`).
pub struct MlpMaskedWeights<'a> {
    pub gate: &'a DeviceResident<B>,
    pub up: &'a DeviceResident<B>,
    pub down: &'a DeviceResident<B>,
}

/// Oracle-5 weight slots and oracle-6 gradient slots for one MLP layer.
#[derive(Clone, Copy, Debug)]
pub struct MlpBwdSlots {
    /// Oracle-5 weight slots (`dm x ff`, `dm x ff`, `ff x dm`).
    pub w_gate: SlotDesc,
    pub w_up: SlotDesc,
    pub w_down: SlotDesc,
    /// Oracle-6 gradient slots (`g_gate_l`, `g_up_l`, `g_down_l`).
    pub g_gate: SlotDesc,
    pub g_up: SlotDesc,
    pub g_down: SlotDesc,
}

/// Public power-of-two rescaling shifts for MLP fp8 projections (0 when unscaled).
#[derive(Clone, Copy, Debug, Default)]
pub struct MlpBwdPublicParams {
    pub s_wgate: i32,
    pub s_wup: i32,
    pub s_wdown: i32,
    /// Operand scale shift on `fwd.normed` in `g_gate` and `g_up` (0 if code product).
    pub s_a_normed: i32,
    /// Operand scale shift on `fwd.h_op` in `g_down` (0 if code product).
    pub s_a_h_op: i32,
}

/// Squeeze one fresh D-s evaluation point `rho` of arity `len` directly from
/// `TView::new(t)` under [`zkml_reduction::skel::v4v::bwd::DS_RHO`] (`tv/ds_rho`)
/// right before the unit's `mu_t`, matching `DsRun::unit` byte-for-byte (R-13).
pub fn draw_unit_rho(t: &mut Transcript, len: usize) -> Vec<E> {
    use zkml_reduction::fasr_next::fs::challenges;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::bwd::DS_RHO;

    let mut view = TView::new(t);
    challenges::<E, _>(&mut view, DS_RHO, len)
}

/// Random evaluation points `rho` for the three oracle-6 gradient slots
/// (`g_down`, `g_gate`, `g_up`), drawn from the transcript AFTER `O_end` commits
/// (BR14 binding discipline).
///
/// Legacy upfront container kept for smoke callers; composed `DsRun` verification
/// uses [`prove_mlp_bwd_masked_on_demand`] and [`draw_unit_rho`] (`tv/ds_rho`).
#[derive(Clone, Debug)]
pub struct MlpBwdRhos {
    /// Point on `g_down` (`ff x dm`), arity `nm + nf` (`[col || row]`).
    pub down: Vec<E>,
    /// Point on `g_gate` (`dm x ff`), arity `nf + nm` (`[col || row]`).
    pub gate: Vec<E>,
    /// Point on `g_up` (`dm x ff`), arity `nf + nm` (`[col || row]`).
    pub up: Vec<E>,
}

impl MlpBwdRhos {
    /// Legacy smoke helper drawing upfront points with `challenge_goldilocks2`.
    /// Composed proofs must use [`prove_mlp_bwd_masked_on_demand`] (`tv/ds_rho`).
    pub fn draw(dims: MlpHalfDims, t: &mut Transcript) -> Self {
        let n = dims.n_model_vars + dims.n_ff_vars;
        let down = (0..n).map(|_| challenge_goldilocks2(t)).collect();
        let gate = (0..n).map(|_| challenge_goldilocks2(t)).collect();
        let up = (0..n).map(|_| challenge_goldilocks2(t)).collect();
        Self { down, gate, up }
    }
}

/// Masked activation and gradient claims emitted by the T7 MLP backward spine.
/// All weight (`W_gate`, `W_up`, `W_down`) and gradient (`g_gate`, `g_up`, `g_down`)
/// openings are discharged directly into `O_end` (oracles 5 and 6) with zero reveals.
#[derive(Clone, Debug)]
pub struct MlpBwdMaskedClaims {
    pub grad_out: MaskedClaim,
    pub xc: MaskedClaim,
    pub normed: MaskedClaim,
    pub gate: MaskedClaim,
    pub silu: MaskedClaim,
    pub up: MaskedClaim,
    /// Exported `h_op` claim for caller linkage to forward's `h -> h_op` cast.
    pub h_op: MaskedClaim,
}

/// Proof record for the masked T7 MLP backward spine (zero reveal fields).
#[derive(Clone, Debug)]
pub struct MlpBwdMaskedProof {
    pub drms: DrmsPortProof,
    pub grad_normed_split: SplitPortProof,
    pub bt_gate: MatmulBtMaskedProof,
    pub bt_up: MatmulBtMaskedProof,
    pub wg_down: OuterDsProof,
    pub wg_gate: OuterDsProof,
    pub wg_up: OuterDsProof,
    pub gate_batch: MaskedPort,
    pub up_batch: MaskedPort,
    pub dsilu: DsiluPortProof,
    pub dmul: DmulPortProof,
    pub bt_down: MatmulBtMaskedProof,
    pub grad_out_batch: MaskedPort,
    pub normed_batch: MaskedPort,
}

/// Prove the masked T7 MLP backward spine on device-resident buffers, drawing
/// each fresh D-s evaluation point `rho` on demand under `tv/ds_rho` via
/// [`draw_unit_rho`] right before its unit's `mu_t` in frozen `ds_schedule`
/// order (`g_down`, `g_gate`, `g_up`).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_masked_on_demand(
    p: &mut GpuPipeline,
    fwd: &MlpMaskedFwdActs<'_>,
    bwd: &MlpMaskedBwdWit<'_>,
    w: &MlpMaskedWeights<'_>,
    grad_out: &DeviceResident<B>,
    dims: MlpHalfDims,
    pubp: &MlpBwdPublicParams,
    slots: &MlpBwdSlots,
    grad_xc_claim: &MaskedClaim,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MlpBwdMaskedClaims, MlpBwdMaskedProof), String> {
    prove_mlp_bwd_masked_impl(p, fwd, bwd, w, grad_out, dims, pubp, slots, grad_xc_claim, None, sink, t)
}

/// Prove the masked T7 MLP backward spine on device-resident buffers with
/// caller-supplied `rhos` (legacy upfront path; composed `DsRun` verification
/// uses [`prove_mlp_bwd_masked_on_demand`]).
///
/// Emits weight-DS instances strictly in Section 2.5 order:
/// `gate^T` (`k = nf`), `up^T` (`k = nf`), `down^T` (`k = nm`).
/// Every closing `LinClaim<E>` is single-oracle homogeneous (layer oracle 1 or
/// `O_end` oracles 5/6) and pushed into `sink`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_masked(
    p: &mut GpuPipeline,
    fwd: &MlpMaskedFwdActs<'_>,
    bwd: &MlpMaskedBwdWit<'_>,
    w: &MlpMaskedWeights<'_>,
    grad_out: &DeviceResident<B>,
    dims: MlpHalfDims,
    pubp: &MlpBwdPublicParams,
    slots: &MlpBwdSlots,
    grad_xc_claim: &MaskedClaim,
    rhos: &MlpBwdRhos,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MlpBwdMaskedClaims, MlpBwdMaskedProof), String> {
    prove_mlp_bwd_masked_impl(p, fwd, bwd, w, grad_out, dims, pubp, slots, grad_xc_claim, Some(rhos), sink, t)
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
fn prove_mlp_bwd_masked_impl(
    p: &mut GpuPipeline,
    fwd: &MlpMaskedFwdActs<'_>,
    bwd: &MlpMaskedBwdWit<'_>,
    w: &MlpMaskedWeights<'_>,
    grad_out: &DeviceResident<B>,
    dims: MlpHalfDims,
    pubp: &MlpBwdPublicParams,
    slots: &MlpBwdSlots,
    grad_xc_claim: &MaskedClaim,
    rhos: Option<&MlpBwdRhos>,
    sink: &mut dyn crate::resident::reduce::bwd_masked::BwdMaskSink,
    t: &mut Transcript,
) -> Result<(MlpBwdMaskedClaims, MlpBwdMaskedProof), String> {
    use crate::resident::reduce::bwd_masked::{
        batch_bwd_port, dmul_port, drms_port, dsilu_port, matmul_reduce_bt_w, outer_reduce_ds,
        split_port,
    };
    use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
    use zkml_reduction::resident::reduce::masked_port::ORACLE_LAYER_MAIN;

    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let layer_o = ORACLE_LAYER_MAIN;

    // 0. grad_xc = d-RMSNorm(grad_normed, xc) -> grad_normed (oracle 6) + xc (oracle 1).
    let (grad_normed_claim, xc_claim, drms) = drms_port(
        p,
        bwd.grad_normed,
        fwd.xc,
        &bwd.drms_aux,
        ns,
        nm,
        grad_xc_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // 1. Masked residual split: grad_normed = grad_normed_g + grad_normed_u (oracle 6, zero reveal).
    let (leg_claims, grad_normed_split) = split_port(
        p,
        &[bwd.grad_normed_g, bwd.grad_normed_u],
        &grad_normed_claim,
        "bwd_mlp_gn_split",
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;
    let gng_claim = leg_claims[0].unscale_pow2(pubp.s_wgate);
    let gnu_claim = leg_claims[1].unscale_pow2(pubp.s_wup);

    // 2. Section 2.5 weight-DS #1 & #2: gate^T (k = nf = 10) then up^T (k = nf = 10).
    let (grad_gate_proj, bt_gate) = matmul_reduce_bt_w(
        p,
        bwd.grad_gate,
        w.gate,
        ns,
        nf,
        nm,
        &gng_claim,
        slots.w_gate,
        "bwd_mlp_gate_t",
        sink,
        t,
    )?;
    let (grad_up_proj, bt_up) = matmul_reduce_bt_w(
        p,
        bwd.grad_up,
        w.up,
        ns,
        nf,
        nm,
        &gnu_claim,
        slots.w_up,
        "bwd_mlp_up_t",
        sink,
        t,
    )?;

    // 3. MSC form D-s wgrad discharges on oracle 6 (zero g_W(rho) reveal).
    // Preserves the h_op operand edge: grad_Wdown = h_op^T * grad_out.
    // On-demand mode squeezes each rho under tv/ds_rho right before its unit.
    let rho_down = match rhos {
        Some(r) => r.down.clone(),
        None => draw_unit_rho(t, nm + nf),
    };
    let (h_op_claim, grad_out_wg, wg_down) = outer_reduce_ds(
        p,
        fwd.h_op,
        grad_out,
        ns,
        nf,
        nm,
        &rho_down,
        pubp.s_a_h_op,
        slots.g_down,
        "bwd_mlp_wg_down",
        layer_o,
        sink,
        t,
    )?;
    let rho_gate = match rhos {
        Some(r) => r.gate.clone(),
        None => draw_unit_rho(t, nf + nm),
    };
    let (normed_g, grad_gate_wg, wg_gate) = outer_reduce_ds(
        p,
        fwd.normed,
        bwd.grad_gate,
        ns,
        nm,
        nf,
        &rho_gate,
        pubp.s_a_normed,
        slots.g_gate,
        "bwd_mlp_wg_gate",
        layer_o,
        sink,
        t,
    )?;
    let rho_up = match rhos {
        Some(r) => r.up.clone(),
        None => draw_unit_rho(t, nf + nm),
    };
    let (normed_u, grad_up_wg, wg_up) = outer_reduce_ds(
        p,
        fwd.normed,
        bwd.grad_up,
        ns,
        nm,
        nf,
        &rho_up,
        pubp.s_a_normed,
        slots.g_up,
        "bwd_mlp_wg_up",
        layer_o,
        sink,
        t,
    )?;

    // 4. Reconcile proj + wgrad claims on grad_gate and grad_up (pure layer oracle).
    let (grad_gate_claim, gate_batch_opt) = batch_bwd_port(
        p,
        bwd.grad_gate,
        ns + nf,
        &[grad_gate_proj, grad_gate_wg],
        "bwd_mlp_gg_batch",
        layer_o,
        sink,
        t,
    )?;
    let (grad_up_claim, up_batch_opt) = batch_bwd_port(
        p,
        bwd.grad_up,
        ns + nf,
        &[grad_up_proj, grad_up_wg],
        "bwd_mlp_gu_batch",
        layer_o,
        sink,
        t,
    )?;

    // 5. Masked d-SiLU: grad_gate = grad_silu * silu'(gate) (zero perm reveal).
    let (grad_silu_claim, gate_claim, dsilu) = dsilu_port(
        p,
        bwd.grad_silu,
        bwd.silu_prime,
        fwd.gate,
        ns + nf,
        &grad_gate_claim,
        layer_o,
        sink,
        t,
    )?;

    // 6. Masked d-mul: h = silu * up -> grad_h (oracle 6 for down^T), silu, up (oracle 1).
    let (grad_h_claim, silu_claim, up_claim, dmul) = dmul_port(
        p,
        bwd.grad_h,
        fwd.silu,
        fwd.up,
        ns + nf,
        &grad_silu_claim,
        &grad_up_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // 7. Section 2.5 weight-DS #3: down^T (k = nm = 8).
    let gh_in = grad_h_claim.unscale_pow2(pubp.s_wdown);
    let (grad_out_bwd, bt_down) = matmul_reduce_bt_w(
        p,
        grad_out,
        w.down,
        ns,
        nm,
        nf,
        &gh_in,
        slots.w_down,
        "bwd_mlp_down_t",
        sink,
        t,
    )?;

    // 8. Final activation batches on grad_out and normed (pure layer oracle).
    let (grad_out_claim, grad_out_batch_opt) = batch_bwd_port(
        p,
        grad_out,
        ns + nm,
        &[grad_out_wg, grad_out_bwd],
        "bwd_mlp_go_batch",
        layer_o,
        sink,
        t,
    )?;
    let (normed_claim, normed_batch_opt) = batch_bwd_port(
        p,
        fwd.normed,
        ns + nm,
        &[normed_g, normed_u],
        "bwd_mlp_normed_batch",
        layer_o,
        sink,
        t,
    )?;

    Ok((
        MlpBwdMaskedClaims {
            grad_out: grad_out_claim,
            xc: xc_claim,
            normed: normed_claim,
            gate: gate_claim,
            silu: silu_claim,
            up: up_claim,
            h_op: h_op_claim,
        },
        MlpBwdMaskedProof {
            drms,
            grad_normed_split,
            bt_gate,
            bt_up,
            wg_down,
            wg_gate,
            wg_up,
            gate_batch: gate_batch_opt.ok_or("mlp_masked: expected grad_gate batch")?,
            up_batch: up_batch_opt.ok_or("mlp_masked: expected grad_up batch")?,
            dsilu,
            dmul,
            bt_down,
            grad_out_batch: grad_out_batch_opt.ok_or("mlp_masked: expected grad_out batch")?,
            normed_batch: normed_batch_opt.ok_or("mlp_masked: expected normed batch")?,
        },
    ))
}

#[cfg(feature = "field_k3")]
/// Legacy Stage B.2 record for one layer's MLP backward half. The live
/// `tv::bwd_engine` follows the ten-unit schedule in `bwd_graph::Graph`.
/// - `3` raised degree-3 backward W-DS proofs (`gate_t`, `up_t`, `down_t`, zero clear finals)
/// - `8` wire `WireMaskedUnit` entries (`13` finals) in the original format
/// - `3` D-s wgrad proofs (`wg_down`, `wg_gate`, `wg_up`) on Oracle 6 `DsFrames`
#[derive(Clone, Debug)]
pub struct MlpBwdLayerChainProof {
    pub layer: u32,
    pub drms: DrmsPortProof,
    pub grad_normed_split: SplitPortProof,
    pub bt_gate: MscRaisedProof<E>,
    pub bt_up: MscRaisedProof<E>,
    pub wg_down: OuterDsProof,
    pub wg_gate: OuterDsProof,
    pub wg_up: OuterDsProof,
    pub gate_batch: MaskedPort,
    pub up_batch: MaskedPort,
    pub dsilu: DsiluPortProof,
    pub dmul: DmulPortProof,
    pub bt_down: MscRaisedProof<E>,
    pub grad_out_batch: MaskedPort,
    pub normed_batch: MaskedPort,
    /// Eight legacy MLP wire units (13 finals).
    pub port_units: Vec<WireMaskedUnit>,
    /// Exact `3` raised backward W-DS wire entries (`gate_t`, `up_t`, `down_t`).
    pub wds_raised: Vec<WireRaisedWds>,
}

#[cfg(feature = "field_k3")]
/// Pack one layer's MLP backward masked sub-proofs into the exact `8` [`WireMaskedUnit`]s
/// (13 finals) of the original resident helper:
/// `drms_mlp`(2), `split_gate_up`(2), `batch_grad_gate`(1), `batch_grad_up`(1),
/// `dsilu`(2), `dmul`(3), `batch_grad_out`(1), `batch_normed`(1).
#[allow(clippy::too_many_arguments)]
pub fn build_mlp_port_units(
    drms: &DrmsPortProof,
    grad_normed_split: &SplitPortProof,
    gate_batch: &MaskedPort,
    up_batch: &MaskedPort,
    dsilu: &DsiluPortProof,
    dmul: &DmulPortProof,
    grad_out_batch: &MaskedPort,
    normed_batch: &MaskedPort,
    grad_normed_val: E,
    xc_val: E,
    grad_silu_val: E,
    gate_val: E,
    grad_h_val: E,
    silu_val: E,
    up_val: E,
) -> Vec<WireMaskedUnit> {
    vec![
        // 0: drms_mlp (2 finals: grad_normed, xc)
        WireMaskedUnit {
            mu_t: drms.term1.mu_t,
            round_polys: drms.term1.rounds.clone(),
            finals: vec![grad_normed_val, xc_val],
        },
        // 1: split_gate_up (2 finals: gng, gnu)
        WireMaskedUnit {
            mu_t: E::zero(),
            round_polys: Vec::new(),
            finals: grad_normed_split.masked_legs.clone(),
        },
        // 2: batch_grad_gate (1 final)
        wire_unit_from_masked_port(gate_batch),
        // 3: batch_grad_up (1 final)
        wire_unit_from_masked_port(up_batch),
        // 4: dsilu (2 finals: grad_silu, gate)
        WireMaskedUnit {
            mu_t: dsilu.grad_gate_had.mu_t,
            round_polys: dsilu.grad_gate_had.rounds.clone(),
            finals: vec![grad_silu_val, gate_val],
        },
        // 5: dmul (3 finals: grad_h, silu, up)
        WireMaskedUnit {
            mu_t: dmul.grad_silu_had.mu_t,
            round_polys: dmul.grad_silu_had.rounds.clone(),
            finals: vec![grad_h_val, silu_val, up_val],
        },
        // 6: batch_grad_out (1 final)
        wire_unit_from_masked_port(grad_out_batch),
        // 7: batch_normed (1 final)
        wire_unit_from_masked_port(normed_batch),
    ]
}

/// Stage B.2 chained entry point for Layer `layer`'s MLP backward half:
/// - Places all Layer `layer` backward round blocks at `BWD_RB_BASE = 12_672` in
///   `bwd_space(BwdSpaceKind::LayerBlocks(layer))` (`1024 + layer`) and all backward scalars
///   at `BWD_RS_BASE_GROUP = 60` in `bwd_space(BwdSpaceKind::LayerScalars(layer))` (`1536 + layer`)
///   via [`LayerBwdChainSink`].
/// - Runs raised degree-3 backward weight-DS (`matmul_reduce_bt_w_raised`) for `gate_t`,
///   `up_t`, `down_t` in `schedule_ks_m1_exec_dims` order (zero `MaskedClaim::clear`).
/// - Draws D-s `rho` on demand under `tv/ds_rho` (`g_down`, `g_gate`, `g_up`).
/// - Emits the exact `8` MLP `WireMaskedUnit`s (`13` finals) + `3` `WireRaisedWds`.
#[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_layer_chain(
    p: &mut GpuPipeline,
    layer: u32,
    fwd: &MlpMaskedFwdActs<'_>,
    bwd: &MlpMaskedBwdWit<'_>,
    w: &MlpMaskedWeights<'_>,
    grad_out: &DeviceResident<B>,
    dims: MlpHalfDims,
    pubp: &MlpBwdPublicParams,
    slots: &MlpBwdSlots,
    grad_xc_claim: &MaskedClaim,
    sink: &mut LayerBwdChainSink,
    t: &mut Transcript,
) -> Result<(MlpBwdMaskedClaims, MlpBwdLayerChainProof), String> {
    use crate::resident::reduce::bwd_masked::{
        batch_bwd_port, dmul_port, drms_port, dsilu_port, matmul_reduce_bt_w_raised,
        outer_reduce_ds, split_port,
    };
    use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
    use zkml_reduction::resident::reduce::masked_port::ORACLE_LAYER_MAIN;

    if sink.layer != layer {
        return Err(format!("prove_mlp_bwd_layer_chain: sink layer {} != {layer}", sink.layer));
    }
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let layer_o = ORACLE_LAYER_MAIN;

    // 0. grad_xc = d-RMSNorm(grad_normed, xc).
    let (grad_normed_claim, xc_claim, drms) = drms_port(
        p,
        bwd.grad_normed,
        fwd.xc,
        &bwd.drms_aux,
        ns,
        nm,
        grad_xc_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // 1. Masked residual split: grad_normed = grad_normed_g + grad_normed_u (oracle 6).
    let (leg_claims, grad_normed_split) = split_port(
        p,
        &[bwd.grad_normed_g, bwd.grad_normed_u],
        &grad_normed_claim,
        "bwd_mlp_gn_split",
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;
    let gng_claim = leg_claims[0].unscale_pow2(pubp.s_wgate);
    let gnu_claim = leg_claims[1].unscale_pow2(pubp.s_wup);

    // 2. Raised degree-3 W-DS #1 & #2: gate_t (k = nf) then up_t (k = nf), masked output in Layer O1.
    let (grad_gate_proj, bt_gate) = matmul_reduce_bt_w_raised(
        p,
        bwd.grad_gate,
        w.gate,
        ns,
        nf,
        nm,
        &gng_claim,
        slots.w_gate,
        "gate_t",
        Some(layer),
        0,
        layer_o,
        sink,
        t,
    )?;
    let (grad_up_proj, bt_up) = matmul_reduce_bt_w_raised(
        p,
        bwd.grad_up,
        w.up,
        ns,
        nf,
        nm,
        &gnu_claim,
        slots.w_up,
        "up_t",
        Some(layer),
        0,
        layer_o,
        sink,
        t,
    )?;

    // 3. MSC form D-s wgrad discharges on Oracle 6 (on-demand tv/ds_rho: g_down, g_gate, g_up).
    let rho_down = draw_unit_rho(t, nm + nf);
    let (h_op_claim, grad_out_wg, wg_down) = outer_reduce_ds(
        p,
        fwd.h_op,
        grad_out,
        ns,
        nf,
        nm,
        &rho_down,
        pubp.s_a_h_op,
        slots.g_down,
        "bwd_mlp_wg_down",
        layer_o,
        sink,
        t,
    )?;
    let rho_gate = draw_unit_rho(t, nf + nm);
    let (normed_g, grad_gate_wg, wg_gate) = outer_reduce_ds(
        p,
        fwd.normed,
        bwd.grad_gate,
        ns,
        nm,
        nf,
        &rho_gate,
        pubp.s_a_normed,
        slots.g_gate,
        "bwd_mlp_wg_gate",
        layer_o,
        sink,
        t,
    )?;
    let rho_up = draw_unit_rho(t, nf + nm);
    let (normed_u, grad_up_wg, wg_up) = outer_reduce_ds(
        p,
        fwd.normed,
        bwd.grad_up,
        ns,
        nm,
        nf,
        &rho_up,
        pubp.s_a_normed,
        slots.g_up,
        "bwd_mlp_wg_up",
        layer_o,
        sink,
        t,
    )?;

    // 4. Reconcile proj + wgrad claims on grad_gate and grad_up (pure layer oracle).
    let (grad_gate_claim, gate_batch_opt) = batch_bwd_port(
        p,
        bwd.grad_gate,
        ns + nf,
        &[grad_gate_proj, grad_gate_wg],
        "bwd_mlp_gg_batch",
        layer_o,
        sink,
        t,
    )?;
    let (grad_up_claim, up_batch_opt) = batch_bwd_port(
        p,
        bwd.grad_up,
        ns + nf,
        &[grad_up_proj, grad_up_wg],
        "bwd_mlp_gu_batch",
        layer_o,
        sink,
        t,
    )?;

    // 5. Masked d-SiLU: grad_gate = grad_silu * silu'(gate).
    let (grad_silu_claim, gate_claim, dsilu) = dsilu_port(
        p,
        bwd.grad_silu,
        bwd.silu_prime,
        fwd.gate,
        ns + nf,
        &grad_gate_claim,
        layer_o,
        sink,
        t,
    )?;

    // 6. Masked d-mul: h = silu * up -> grad_h (oracle 6 for down_t), silu, up (oracle 1).
    let (grad_h_claim, silu_claim, up_claim, dmul) = dmul_port(
        p,
        bwd.grad_h,
        fwd.silu,
        fwd.up,
        ns + nf,
        &grad_silu_claim,
        &grad_up_claim,
        layer_o,
        ORACLE_BOUNDARY,
        sink,
        t,
    )?;

    // 7. Raised degree-3 W-DS #3: down_t (k = nm), masked output in Layer O1.
    let gh_in = grad_h_claim.unscale_pow2(pubp.s_wdown);
    let (grad_out_bwd, bt_down) = matmul_reduce_bt_w_raised(
        p,
        grad_out,
        w.down,
        ns,
        nm,
        nf,
        &gh_in,
        slots.w_down,
        "down_t",
        Some(layer),
        0,
        layer_o,
        sink,
        t,
    )?;

    // 8. Final activation batches on grad_out and normed (pure layer oracle).
    let (grad_out_claim, grad_out_batch_opt) = batch_bwd_port(
        p,
        grad_out,
        ns + nm,
        &[grad_out_wg, grad_out_bwd],
        "bwd_mlp_go_batch",
        layer_o,
        sink,
        t,
    )?;
    let (normed_claim, normed_batch_opt) = batch_bwd_port(
        p,
        fwd.normed,
        ns + nm,
        &[normed_g, normed_u],
        "bwd_mlp_normed_batch",
        layer_o,
        sink,
        t,
    )?;

    let gate_batch = gate_batch_opt.ok_or("mlp_masked_chain: expected grad_gate batch")?;
    let up_batch = up_batch_opt.ok_or("mlp_masked_chain: expected grad_up batch")?;
    let grad_out_batch = grad_out_batch_opt.ok_or("mlp_masked_chain: expected grad_out batch")?;
    let normed_batch = normed_batch_opt.ok_or("mlp_masked_chain: expected normed batch")?;

    let port_units = build_mlp_port_units(
        &drms,
        &grad_normed_split,
        &gate_batch,
        &up_batch,
        &dsilu,
        &dmul,
        &grad_out_batch,
        &normed_batch,
        grad_normed_claim.claim.value,
        xc_claim.claim.value,
        grad_silu_claim.claim.value,
        gate_claim.claim.value,
        grad_h_claim.claim.value,
        silu_claim.claim.value,
        up_claim.claim.value,
    );
    let wds_raised = vec![
        wire_raised_wds(&bt_gate),
        wire_raised_wds(&bt_up),
        wire_raised_wds(&bt_down),
    ];

    Ok((
        MlpBwdMaskedClaims {
            grad_out: grad_out_claim,
            xc: xc_claim,
            normed: normed_claim,
            gate: gate_claim,
            silu: silu_claim,
            up: up_claim,
            h_op: h_op_claim,
        },
        MlpBwdLayerChainProof {
            layer,
            drms,
            grad_normed_split,
            bt_gate,
            bt_up,
            wg_down,
            wg_gate,
            wg_up,
            gate_batch,
            up_batch,
            dsilu,
            dmul,
            bt_down,
            grad_out_batch,
            normed_batch,
            port_units,
            wds_raised,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::fasr_next::fs::{absorb_ext, challenges, Tag};
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::v4v::bwd::DS_RHO;
    #[cfg(feature = "field_k3")]
    use zkml_reduction::skel::v4v::bwd_layer::{bwd_port_units, PORT_MLP_KINDS};

    #[cfg(feature = "field_k3")]
    #[test]
    fn legacy_mlp_port_units_retain_their_eight_unit_layout() {
        let dummy_port = |n_finals: usize| MaskedPort {
            mu_t: E::from(1u64),
            rounds: vec![vec![E::from(2u64), E::from(3u64)]],
            finals: vec![E::from(4u64); n_finals],
        };
        let drms = DrmsPortProof {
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
        let split = SplitPortProof { masked_legs: vec![E::from(5u64), E::from(6u64)], closing: None };
        let dsilu = DsiluPortProof {
            grad_gate_had: dummy_port(2),
            lookup_lambda: E::from(7u64),
            masked_gate_at_sp: E::from(8u64),
            lookup_fold: dummy_port(1),
        };
        let dmul = DmulPortProof {
            grad_silu_had: dummy_port(2),
            grad_up_had: dummy_port(2),
            grad_h_batch: dummy_port(1),
        };
        let units = build_mlp_port_units(
            &drms,
            &split,
            &dummy_port(1),
            &dummy_port(1),
            &dsilu,
            &dmul,
            &dummy_port(1),
            &dummy_port(1),
            E::from(10u64),
            E::from(11u64),
            E::from(12u64),
            E::from(13u64),
            E::from(14u64),
            E::from(15u64),
            E::from(16u64),
        );
        // This retired helper predates the current three-part RMSNorm proof.
        // Pin the actual values and ordering, including the two split legs.
        let expected: &[&[u64]] = &[&[10, 11], &[5, 6], &[4], &[4], &[12, 13], &[14, 15, 16], &[4], &[4]];
        assert_eq!(units.len(), expected.len());
        for (unit, &values) in units.iter().zip(expected) {
            assert_eq!(unit.finals, values.iter().copied().map(E::from).collect::<Vec<_>>());
        }
    }

    #[cfg(feature = "field_k3")]
    #[test]
    fn mlp_bwd_layer_chain_port_units_match_bwd_port_units() {
        use zkml_reduction::fasr_next::c2p_verify::v4::PeGeo;
        use zkml_reduction::skel::v4v::bwd_graph::Graph;

        // The current prover follows Graph. Compare its unit names and finals
        // at every layer with the schedule screened by the standalone verifier.
        let shape = PeGeo::of_shape((1, 256, 8)).unwrap();
        let graph = Graph::new(&shape, true).unwrap();
        graph.check(&shape).unwrap();
        let schedule = bwd_port_units(4, 1, 4).unwrap();
        let mlp = &schedule[..PORT_MLP_KINDS];
        assert_eq!(mlp.len(), 10);
        assert_eq!(&mlp[..3], &[("drms_mlp", 0, 4), ("c3_mlp", 0, 4), ("batch_gn_mlp", 0, 1)]);
        for layer in 0..shape.layers {
            let mut finals = 0;
            for &(name, index, count) in mlp {
                let key = format!("{name}.{index}");
                let spec = graph.port(layer, &key).unwrap();
                assert_eq!(spec.nf, count as usize, "layer {layer}, unit {key}");
                finals += spec.nf;
            }
            assert_eq!(finals, 20);
        }
    }

    #[test]
    fn r13_draw_unit_rho_matches_verifier_ds_rho_and_binds_intervening_units() {
        let mut t_prover = Transcript::new(b"test.r13.mlp");
        let mut t_verifier = Transcript::new(b"test.r13.mlp");
        let mut t_legacy = Transcript::new(b"test.r13.mlp");
        let mut t_wrong_tag = Transcript::new(b"test.r13.mlp");

        let len = 18; // Nano MLP: nm(8) + nf(10)
        let rho_down_p = draw_unit_rho(&mut t_prover, len);
        let rho_down_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
        assert_eq!(rho_down_p, rho_down_v, "draw_unit_rho must match DsRun::unit tv/ds_rho");
        assert_eq!(t_prover.digest(), t_verifier.digest());

        // Positive control: legacy challenge_goldilocks2 and wrong tag diverge from DS_RHO.
        let rho_legacy: Vec<E> = (0..len).map(|_| challenge_goldilocks2(&mut t_legacy)).collect();
        assert_ne!(rho_down_p, rho_legacy, "tv/ds_rho must differ from untagged challenge_goldilocks2");
        let rho_wrong: Vec<E> = challenges(&mut TView::new(&mut t_wrong_tag), Tag::new(b"tv/wrong"), len);
        assert_ne!(rho_down_p, rho_wrong, "tag separation must move rho");

        // Positive control: per-unit draw after unit 1 finals differs from upfront draw.
        let mut t_upfront = Transcript::new(b"tv/r13-test");
        let _ = draw_unit_rho(&mut t_upfront, len);
        let rho_gate_upfront = draw_unit_rho(&mut t_upfront, len);
        absorb_ext(&mut TView::new(&mut t_prover), SC_FINALS, &[rho_down_p[0], rho_down_p[1]]);
        absorb_ext(&mut TView::new(&mut t_verifier), SC_FINALS, &[rho_down_v[0], rho_down_v[1]]);
        let rho_gate_on_demand = draw_unit_rho(&mut t_prover, len);
        let rho_gate_v: Vec<E> = challenges(&mut TView::new(&mut t_verifier), DS_RHO, len);
        assert_eq!(rho_gate_on_demand, rho_gate_v);
        assert_ne!(rho_gate_on_demand, rho_gate_upfront, "on-demand rho must bind prior unit transcript");
    }
}
