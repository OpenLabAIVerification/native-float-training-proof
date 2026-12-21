//! The M1 backward engine of the composed step proof (D25; author: Deepak
//! Buddha). Spec: `TV_M1_SPRINT_SPEC.md` 2.5.
//!
//! [`witness`] runs the exact Goldilocks backward of 1 Llama Nano 8M step from
//! the forward captures and returns the oracle-6 gradient slots for
//! `commit_boundary` (93 in Stage A; 104 in Stage B.2 `M1_BWD_CHAIN`, which
//! adds `dlogits`, `normed_final`, `ce_probs` and the row dots).
//!
//! Stage A: [`fill_mask_cells`] writes the D-s mask book into the O_end MSC
//! slot and [`prove_section`] runs the 142 D-s units in `ds_schedule` order;
//! the Stage A verifier waives each final by name. Stage B.2:
//! [`fill_chain_mask_cells`] and [`prove_chain_section`] run the chained
//! section (`TVBWDCH2`) on the receiver graph of `bwd_graph`: every final is
//! taken by its 1 receiver, the layer backward claims open on each layer's
//! C2', and [`prove_head_normed_tie`] ties `normed_final` to the forward.
//!
//! What the backward is: the field chain rule over the captured operands. The
//! fp8 cast VJPs of the operand edges are not applied, and the cross-entropy
//! scale is the statement's mantissa (`ce_scale`). The head softmax is
//! computed on the host by the exact table recipe of [`CE_EXP_CFG`] on the
//! logits at `logit_frac + final_rf_frac`; no proof argument binds its
//! numerators to the forward logits yet (Patch 2C).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

use crate::goldilocks::{lift, Ext as E, Goldilocks as B};
use crate::gpu_ntt::{clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MaskEffs, MscAtom, Sc3Open};
use crate::gpu_pipeline::{scrub_plain, DeviceResident, GpuPipeline};
use crate::resident::bwd::embed_masked::{build_ds_closing_lin_claim, check_secret_mask_nontrivial, scalar_group_term, ScalarGroupRef};
use crate::resident::model::faithful_inference::{InferenceDims, LayerCapture};
use crate::resident::model::sound::LayerFieldWeights;
use crate::skel::msc_route::HostSecret;
use crate::skel::v4::end::{boundary_extra, SlotData};
use crate::skel::v4::EndLayout;
use crate::transcript::Transcript;
use crate::tv_gpu::{bwd_dsilu_dev, bwd_dsilu_fused_dev, rope_vjp_dev};
use crate::tv_gpu_head::{ce_grad_resident, scatter_add_resident, tgt_shift_resident};
use zkml_reduction::tv::b3_ce_numerators::exp_entry as ce_exp_entry;
use zkml_reduction::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, PeGeo, PeOpts, PeOptsEx};
use zkml_reduction::fasr_next::field::{canon, ChallengeField};
use zkml_reduction::fasr_next::fs::{absorb_ext, challenges, FsChain};
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, ORACLE_BOUNDARY, ORACLE_MODEL};
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use zkml_reduction::fasr_next::tview::TView;
use zkml_reduction::resident::reduce::masked_arm::kappa;
use zkml_reduction::resident::reduce::masked_port::{self as mp, ORACLE_LAYER_MAIN};
use zkml_reduction::skel::mask_slot::{
    bwd_space, slot_base, BwdSpaceKind, HeadGeo, MaskAudit, MaskDomain, BWD_RS_BASE_GROUP,
    NANO_BWD_SCAL_GROUPS, NANO_HEAD_ROUNDS,
};
use zkml_reduction::skel::msc_prove::{
    cell_in_block, mask_counter, scalar_from_words, schedule_ks_dims, schedule_ks_m1_exec_dims,
    SchedDims,
};
use zkml_reduction::skel::v4v::bwd::{
    ds_degs, ds_schedule, ds_slot_log, ds_weight, sub_slot, DsFrames, DsKind, DsScales, DsSpec, PointSource, ScaleOf, DS_RHO,
};
use zkml_reduction::skel::v4v::bwd_graph::{
    fk, Fam, Fk, Graph, HeadClaim, Kern, Orc, Pad, Span, Start, Step, Target, USpec, UnitScale, View, WIn, WSpec, HEAD_FREE,
};
use zkml_reduction::skel::v4v::bwd_head::{self, LossMask};
use zkml_reduction::skel::v4v::bwd_layer::{
    aux_schedule, bwd_col_slot, bwd_col_slots, bwd_cols, wds_key, BwdCol, FinalKey, LayerBwdFrames,
    LAYER_FWD_DATA_NANO,
};
use zkml_reduction::tv::m1_bwd_chain::{head_direct_values, head_tie_degs, onehot_mle, BWD_BATCH_ALPHA, HEAD_TIE_SLOT};
use zkml_reduction::tv::m1_bwd_section::{
    absorb_bwd_statement, bwd_given_point, screen_chain_payload, M1BwdChainPayload, M1BwdPayload,
    WireLayerBwd, WireMaskedUnit, WireRaisedWds, BWD_STMT,
};
use zkml_reduction::tv::m1_wire::WireDsUnit;
use zkml_reduction::tv::b3_trace::B3Trace;
use zkml_reduction::tv::bwd_e4m3_ref::{run_b3_backward_traced, FwdWitness, RunOpts as B3RunOpts};
use zkml_reduction::wipe::SecretVec;
use crate::tv::b3_fwd_extract::fwd_witness_from_0xb8_by;
use crate::tv::b3_attention_numerator_run;
use crate::tv::b3_gemm_gpu::{B3HostGrads, B3Wgrads};
use crate::tv::b3_layers_gpu::LayerGradientHomes;
use crate::tv::b3_mlp_up_run;
use crate::tv::b3_scatter_bridge::prove_scatter;
use crate::tv::b3_wgrad_run::{NanoGradientBridgeRun, NanoWgradRun};
use crate::tv::head_bwd_gpu::HeadGradientHomes;
use crate::tv::head_bwd_gpu::ce::CeRun;
use zkml_reduction::tv::b3_floor_bridge::{head_floor_source_claim, layer_floor_source_claim};
use zkml_reduction::tv::b3_forward_operands as fwd_operands;
use zkml_reduction::tv::b3_normed_operands as normed_operands;
use zkml_reduction::tv::b3_attention_numerator::{HEADS_PER_LAYER, NUMERATOR_HEADS, head_index};
use zkml_reduction::tv::b3_hn1_bridge::Hn1Context;
use zkml_reduction::tv::b3_gradient_bridge::{GradientBridgePayload, HeadNormMessages, JoinedBackwardMessages, FLOOR_BLOCKS, FLOOR_HEAD, floor_block};
use zkml_reduction::tv::b3_head_tail::{HEAD_TAIL_LAYER, HeadTailContext};
use zkml_reduction::tv::b3_ce_denom::CeDenomContext;
use zkml_reduction::tv::b3_ce_numerators::{CeJoin, CeJoinContext, scope::SOURCE_HOMES};
use zkml_reduction::tv::b3_layer_row_scale::{ROW_SCALE_VALUES, row_scale_claims, row_scale_factor, row_scale_point};
use zkml_reduction::tv::b3_mlp_up::UP_VALUES;
use zkml_reduction::tv::b3_interlayer_handoff::INTERLAYER_VALUES;
use zkml_reduction::tv::b3_gemm_ver::B3GemmOut;
use zkml_reduction::tv::b3_wgrad_schedule::{nano_head_wgrad_layout, nano_layer_wgrad_layouts};
use zkml_reduction::tv::b3_wgrad_wire::B3WgradPayload;

/// Layer oracle-1 log size at Llama Nano 8M (`(26, 6)`).
const LAYER_LOG_N: u32 = 26;
/// Exact layer mask slot window size (`2^19` cells, matching `mask_slot::LAYER_SLOT_CELLS`).
const LAYER_SLOT_WINDOW: usize = zkml_reduction::skel::mask_slot::LAYER_SLOT_CELLS as usize;

type Dr = DeviceResident<B>;
type De = DeviceResident<E>;

/// Refusal prefix of the engine.
pub const NAME_BWD_ENGINE: &str = "M1 backward engine";
/// Seed space of the D-s round blocks (instance = unit index).
pub const SPACE_DS_BLOCKS: u32 = 0x7476_0001;
/// Seed space of the backward home scalars (instance = scalar group).
pub const SPACE_DS_SCALARS: u32 = 0x7476_0002;
const SITE_DS: &str = "tv.bwd_ds";

/// The forward the backward reads (held by the prover; never copied here).
pub struct FwdView<'a> {
    pub caps: &'a [LayerCapture],
    pub x_final: &'a Dr,
    pub normed: &'a Dr,
    pub ids: &'a [usize],
    pub dims: InferenceDims,
}

/// The head inputs of the backward.
pub struct HeadIn<'a> {
    pub logits: &'a [B],
    pub w_unemb: &'a Dr,
    pub final_rf: &'a [B],
    pub final_rf_frac: u32,
    pub attn_r: &'a [Vec<B>],
    pub mlp_rf: &'a [Vec<B>],
    /// `x_final_frac + leaf(W_unemb)`; the logits are dyadics at `logit_frac + final_rf_frac`.
    pub logit_frac: u32,
    /// `normed_final` is dyadic at `x_final_frac + final_rf_frac`.
    pub x_final_frac: u32,
}

#[cfg(test)]
thread_local! {
    static SCRUB_READBACK: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
}

/// Plain-word secret vector volatile-zeroed (with spare capacity) on drop.
struct ScrubVec<T: Copy>(Vec<T>);

impl<T: Copy> ScrubVec<T> {
    fn new(v: Vec<T>) -> Self {
        Self(v)
    }

    fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }

    fn push(&mut self, x: T) {
        self.0.push(x);
    }

    fn extend_from_slice(&mut self, s: &[T]) {
        self.0.extend_from_slice(s);
    }
}

impl<T: Copy> std::ops::Deref for ScrubVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Copy> std::ops::DerefMut for ScrubVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Copy> Drop for ScrubVec<T> {
    fn drop(&mut self) {
        scrub_plain(&mut self.0);
        let extra = self.0.capacity().saturating_sub(self.0.len()) * std::mem::size_of::<T>();
        if extra > 0 {
            // SAFETY: spare bytes lie inside `self.0`'s owned allocation.
            let p = unsafe { self.0.as_mut_ptr().add(self.0.len()) as *mut u8 };
            for i in 0..extra {
                // SAFETY: `i < extra` stays within the allocation.
                unsafe { std::ptr::write_volatile(p.add(i), 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
        #[cfg(test)]
        if self.0.capacity() > 0 {
            let total = self.0.capacity() * std::mem::size_of::<T>();
            let p = self.0.as_ptr() as *const u8;
            // SAFETY: every byte in `0..total` was just written 0.
            let ok = (0..total).all(|i| unsafe { std::ptr::read_volatile(p.add(i)) } == 0);
            SCRUB_READBACK.with(|r| r.borrow_mut().push(ok));
        }
    }
}

/// Stack-local secret value volatile-zeroed on drop (normal exit or unwind).
struct ScrubVal<T: Copy>(T);

impl<T: Copy> ScrubVal<T> {
    fn new(v: T) -> Self {
        Self(v)
    }

    fn get(&self) -> T {
        self.0
    }
}

impl<T: Copy> std::ops::Deref for ScrubVal<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Copy> Drop for ScrubVal<T> {
    fn drop(&mut self) {
        let n = std::mem::size_of::<T>();
        let p = (&mut self.0 as *mut T) as *mut u8;
        for i in 0..n {
            // SAFETY: `p.add(i)` lies within `&mut self.0` and `T: Copy`.
            unsafe { std::ptr::write_volatile(p.add(i), 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        #[cfg(test)]
        {
            // SAFETY: every byte in `0..n` was just written 0.
            let ok = (0..n).all(|i| unsafe { std::ptr::read_volatile(p.add(i)) } == 0);
            SCRUB_READBACK.with(|r| r.borrow_mut().push(ok));
        }
    }
}

/// DeviceResident guard that always scrubs its host mirror on drop.
struct ScrubDr(Dr);

impl std::ops::Deref for ScrubDr {
    type Target = Dr;
    fn deref(&self) -> &Dr {
        &self.0
    }
}

impl Drop for ScrubDr {
    fn drop(&mut self) {
        self.0.scrub_host();
    }
}

/// RAII guard clearing the MSC input claim and atoms TLS on drop or panic.
struct MscTlsGuard;

impl Drop for MscTlsGuard {
    fn drop(&mut self) {
        clear_msc_input_claim();
        clear_msc_atoms();
    }
}

struct LayerChainGrads {
    gh: Dr,
    gs: Dr,
    sp: Dr,
    gn_a: Dr,
    gn_b: Dr,
    gavn: Vec<Dr>,
    leg_q: Vec<Dr>,
    leg_k: Vec<Dr>,
    leg_v: Vec<Dr>,
    gv_h: Vec<ScrubVec<B>>,
    gk_h: Vec<ScrubVec<B>>,
    /// Per query head: `gp`, `gsc` (`[k | q]`), `gqr` (`[d | q]`) and the row dot `dsm` (`S`).
    gp_h: Vec<ScrubVec<B>>,
    gsc_h: Vec<ScrubVec<B>>,
    gqr_h: Vec<ScrubVec<B>>,
    dsm_h: Vec<ScrubVec<B>>,
    /// Per kv head: the post-RoPE key gradient `sum_h gk_h` (`[d | k]`).
    gk_r: Vec<ScrubVec<B>>,
}

impl Drop for LayerChainGrads {
    fn drop(&mut self) {
        for b in [&mut self.gh, &mut self.gs, &mut self.sp, &mut self.gn_a, &mut self.gn_b] {
            b.scrub_host();
        }
        for b in self
            .gavn
            .iter_mut()
            .chain(self.leg_q.iter_mut())
            .chain(self.leg_k.iter_mut())
            .chain(self.leg_v.iter_mut())
        {
            b.scrub_host();
        }
    }
}

struct LayerGrads {
    gout: Dr,
    ga: Dr,
    gb: Dr,
    gn: Dr,
    gattn: Dr,
    gq_pre: Vec<Dr>,
    avn: Vec<Option<Dr>>,
    gk_pre: Vec<Dr>,
    gv: Vec<Dr>,
    gn1: Dr,
    #[allow(dead_code)]
    chain: Option<LayerChainGrads>,
}

impl LayerGrads {
    fn bufs(&mut self) -> Vec<&mut Dr> {
        let mut v = vec![&mut self.gout, &mut self.ga, &mut self.gb, &mut self.gn, &mut self.gattn, &mut self.gn1];
        v.extend(self.gq_pre.iter_mut());
        v.extend(self.avn.iter_mut().flatten());
        v.extend(self.gk_pre.iter_mut());
        v.extend(self.gv.iter_mut());
        v
    }
}

impl Drop for LayerGrads {
    fn drop(&mut self) {
        for b in self.bufs() {
            b.scrub_host();
        }
    }
}

/// Stage B.2 head-side secret witness tensors (scrubbed on drop).
struct ChainHeadState {
    ce_probs: Dr,
    tgt: Dr,
    denom: ScrubVec<B>,
    final_rf: ScrubVec<B>,
    final_rf_frac: u32,
    drms_dot_top: ScrubVec<B>,
    /// `grad_x[l]` holds `grad_x_{l + 1}` (`l = 0..L`).
    grad_x: Vec<Dr>,
    /// Per norm `v < 2L`: the committed mantissa `u = rf 2^k` of `rowscale_vec_v`,
    /// its `drms_dot_v` and its frac `k`.
    layer_u: Vec<ScrubVec<B>>,
    layer_dot: Vec<ScrubVec<B>>,
    layer_k: Vec<u32>,
}

impl Drop for ChainHeadState {
    fn drop(&mut self) {
        self.ce_probs.scrub_host();
        self.tgt.scrub_host();
        for b in &mut self.grad_x {
            b.scrub_host();
        }
    }
}

/// The secret state between [`witness`] and [`prove_section`]/[`prove_chain_section`]; scrubbed on drop.
struct BwdState {
    layers: Vec<LayerGrads>,
    gnf: Dr,
    dlogits: Dr,
    e: Dr,
    gx0: Dr,
    ids: Vec<usize>,
    /// `ZKML_BWD_SELFCHECK` only: host copies of the slots.
    slots: Option<Vec<(String, ScrubVec<B>)>>,
    /// Stage B.2 (`PeOpts::M1_BWD_CHAIN`) extra tensors; `None` in Stage A.
    chain: Option<ChainHeadState>,
}

impl Drop for BwdState {
    fn drop(&mut self) {
        for b in [&mut self.gnf, &mut self.dlogits, &mut self.e, &mut self.gx0] {
            b.scrub_host();
        }
        scrub_plain(&mut self.ids);
    }
}

/// Staged per-layer `BwdCol` columns for Layer Oracle-1 packing in `skel::full`.
struct ChainColsState {
    g: PeGeo,
    #[allow(dead_code)]
    msc_base: u64,
    cols: BTreeMap<u32, Vec<(BwdCol, ScrubVec<B>)>>,
    forward_operands: Option<ForwardOperandMasks>,
    gate_codes: BTreeMap<u32, (u64, SecretVec<u8>)>,
    normed_mirrors: Option<Vec<[SecretVec<B>; normed_operands::PER_LAYER]>>,
}

struct ForwardOperandMasks {
    frac: [u8; fwd_operands::GRID_COUNT],
    homes: SecretVec<[[B; 4]; fwd_operands::HOMES_PER_LAYER]>,
}

impl ForwardOperandMasks {
    fn new(witness: &FwdWitness, seed: &crate::c2p_gpu::GpuSeed) -> Result<Self, String> {
        let grid = &witness.grids;
        let mut frac = [0; fwd_operands::GRID_COUNT];
        for (out, exp) in frac.iter_mut().zip([grid.h, grid.av, grid.q, grid.k, grid.v]) {
            *out = u8::try_from(-exp).ok().filter(|&f| f <= 62)
                .ok_or_else(|| err("forward operand exponent outside the B3 wire domain"))?;
        }
        let mut homes = SecretVec::with_capacity(witness.dims.layers);
        for layer in 0..witness.dims.layers {
            let n = 4 * fwd_operands::HOMES_PER_LAYER;
            let raw = seed.msc_masks_in(0x4233_464F, layer as u32, 0, n)
                .map(SecretVec::new).map_err(|e| err(format!("forward operand masks: {e:?}")))?;
            if raw.len() != n {
                return Err(err("forward operand mask count"));
            }
            homes.push(std::array::from_fn(|group| std::array::from_fn(|j| B::from(raw[4 * group + j]))));
        }
        Ok(Self { frac, homes })
    }
}

pub fn forward_operand_pad(layer: u32, index: usize) -> Result<[B; 4], String> {
    CHAIN_LAYER_COLS.with(|state| {
        state.borrow().as_ref().and_then(|s| s.forward_operands.as_ref())
            .and_then(|run| run.homes.get(layer as usize))
            .and_then(|homes| homes.get(index)).copied()
            .ok_or_else(|| err("missing forward operand mask home"))
    })
}

pub fn normed_operands_ready() -> bool {
    CHAIN_LAYER_COLS.with(|state| state.borrow().as_ref().is_some_and(|s| s.normed_mirrors.is_some()))
}

fn normalized_mirrors(trace: &B3Trace) -> Result<Vec<[SecretVec<B>; normed_operands::PER_LAYER]>, String> {
    trace.layers.iter().enumerate().map(|(layer, trace)| {
        if trace.layer != layer {
            return Err(err("normalized operand trace layers are out of order"));
        }
        let capture = |operand: normed_operands::Operand| {
            let name = format!("{:?}", operand.cast_site());
            let cast = trace.casts.iter().find(|cast| cast.site == name)
                .ok_or_else(|| err(format!("layer {layer}: missing normalized operand {name}")))?;
            if cast.rows != 1 << normed_operands::AXIS_LOG || cast.k != 1 << normed_operands::AXIS_LOG {
                return Err(err(format!("layer {layer}: incorrect normalized operand shape at {name}")));
            }
            normed_operands::mirror(&cast.w).map_err(|e| err(e.why))
        };
        Ok([capture(normed_operands::Operand::Normed)?, capture(normed_operands::Operand::N1)?])
    }).collect()
}

pub fn normed_operand_value(
    layer: u32, operand: normed_operands::Operand, point: &[E], mask: E,
) -> Result<E, zkml_reduction::skel::v4v::Refused> {
    CHAIN_LAYER_COLS.with(|state| {
        let state = state.borrow();
        let data = state.as_ref().and_then(|s| s.normed_mirrors.as_ref()?.get(layer as usize))
            .ok_or_else(|| normed_operands::refuse("missing staged forward mirror"))?;
        let homes = state.as_ref().and_then(|s| s.forward_operands.as_ref()?.homes.get(layer as usize))
            .ok_or_else(|| normed_operands::refuse("missing staged mirror pad"))?;
        normed_operands::masked_value(&data[operand.index()], &homes[operand.pad_index()], point, mask)
    })
}

fn normed_mirror_words(state: &ChainColsState, layer: u32) -> Option<HostSecret> {
    let data = state.normed_mirrors.as_ref()?.get(layer as usize)?;
    Some(HostSecret::new(data.iter().flat_map(|col| col.iter().copied().map(canon)).collect()))
}

pub(crate) fn capture_swiglu_gate_codes(layer: u32, offset: u64, words: &[u64]) -> Result<(), String> {
    if words.len() != (1 << zkml_reduction::tv::b3_swiglu_products::GATE_CODE.log_size)
        || words.iter().any(|&word| word > u8::MAX.into())
    {
        return Err(err("unexpected forward gate code column"));
    }
    let codes = SecretVec::new(words.iter().map(|&word| word as u8).collect());
    CHAIN_LAYER_COLS.with(|state| {
        let mut state = state.borrow_mut();
        let state = state.as_mut().ok_or_else(|| err("missing forward code capture state"))?;
        if state.gate_codes.contains_key(&layer) {
            return Err(err("forward gate codes captured twice"));
        }
        state.gate_codes.insert(layer, (offset, codes));
        Ok(())
    })
}

pub(crate) fn swiglu_gate_codes(layer: u32) -> Result<SecretVec<u8>, String> {
    CHAIN_LAYER_COLS.with(|state| {
        state.borrow().as_ref().and_then(|state| state.gate_codes.get(&layer))
            .map(|(_, codes)| SecretVec::new(codes.to_vec()))
            .ok_or_else(|| err(format!("missing committed forward gate codes for layer {layer}")))
    })
}

fn forward_operand_mask_words(state: &ChainColsState, layer: u32) -> Option<HostSecret> {
    state.forward_operands.as_ref()?.homes.get(layer as usize).map(|homes| {
        HostSecret::new(homes.iter().flatten().copied().map(canon).collect())
    })
}

/// What `head_normed_fwd_tie` takes from the chained section (scrubbed on drop).
struct HeadTieState {
    blocks: O6BlockPlan,
    home_cell: u64,
    home_m: ScrubVal<E>,
    slot: (u64, u32),
    normed: ScrubVec<B>,
    payload: M1BwdChainPayload,
}

struct NanoGradientEnd {
    wgrads: B3WgradPayload,
    bridge: GradientBridgePayload,
    claims: Vec<LinClaim<E>>,
}

thread_local! {
    static NANO_WGRAD_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static NANO_WGRAD_RUN: RefCell<Option<NanoWgradRun>> = const { RefCell::new(None) };
    static NANO_GRADIENT_RUN: RefCell<Option<NanoGradientBridgeRun>> = const { RefCell::new(None) };
    static NANO_WGRAD_HEAD: RefCell<Option<(B3GemmOut, Vec<LinClaim<E>>)>> = const { RefCell::new(None) };
    static NANO_WGRAD_END: RefCell<Option<NanoGradientEnd>> = const { RefCell::new(None) };
    static NANO_WGRAD_WIRE: RefCell<Option<(B3WgradPayload, GradientBridgePayload)>> = const { RefCell::new(None) };
    static PENDING_CE: RefCell<Option<(CeJoinContext, [E; 3])>> = const { RefCell::new(None) };
    static B3_MASTERS: RefCell<Option<(SecretVec<u32>, [i32; 57])>> = const { RefCell::new(None) };
    static B3_WGRADS: RefCell<Option<B3Wgrads>> = const { RefCell::new(None) };
    static B3_HOST: RefCell<Option<B3HostGrads>> = const { RefCell::new(None) };
    static STATE: RefCell<Option<BwdState>> = const { RefCell::new(None) };
    static CHAIN_LAYER_COLS: RefCell<Option<ChainColsState>> = const { RefCell::new(None) };
    static HEAD_TIE: RefCell<Option<HeadTieState>> = const { RefCell::new(None) };
}

/// True when the active proof is running Stage B.2 chained mode (`PeOpts::M1_BWD_CHAIN`).
pub fn chain_active() -> bool {
    crate::skel::v4::end::layout().is_some_and(|l| l.is_chain())
        || CHAIN_LAYER_COLS.with(|c| c.borrow().is_some())
}

/// Drop and scrub staged per-layer `BwdCol` columns.
pub fn clear_chain_layer_cols() {
    CHAIN_LAYER_COLS.with(|c| *c.borrow_mut() = None);
}

/// Drop and scrub any staged backward witness state and reset self-check count.
pub fn clear_state() {
    clear_nano_wgrads();
    STATE.with(|c| *c.borrow_mut() = None);
    HEAD_TIE.with(|c| *c.borrow_mut() = None);
    crate::tv::head_bwd_gpu::clear_run();
    crate::tv::b3_layers_gpu::clear_staged();
    clear_chain_layer_cols();
    SELF_FAILS.with(|x| *x.borrow_mut() = 0);
}

fn clear_nano_wgrads() {
    NANO_WGRAD_RUN.with(|s| s.borrow_mut().take());
    NANO_GRADIENT_RUN.with(|s| s.borrow_mut().take());
    NANO_WGRAD_HEAD.with(|s| s.borrow_mut().take());
    NANO_WGRAD_END.with(|s| s.borrow_mut().take());
    PENDING_CE.with(|s| s.borrow_mut().take());
    b3_attention_numerator_run::clear_forward();
    b3_mlp_up_run::clear_forward();
}

pub(super) fn enable_nano_wgrads(enabled: bool) {
    clear_nano_wgrads();
    // A completed public payload survives the inner proof guard so the
    // archive writer can take it. The outer run guard clears it on exit.
    NANO_WGRAD_WIRE.with(|s| s.borrow_mut().take());
    NANO_WGRAD_ENABLED.with(|s| s.set(enabled));
}

/// Commit the BR14 gradient-mask span with the rest of the boundary.
pub fn nano_wgrads_enabled() -> bool {
    NANO_WGRAD_ENABLED.with(|s| s.get())
}

pub fn commit_nano_boundary(extra: SlotData, ce: Option<&CeRun<'_>>) -> Result<(), String> {
    if !NANO_WGRAD_ENABLED.with(|s| s.get()) {
        return crate::skel::v4::end::commit_boundary(extra);
    }
    NANO_WGRAD_RUN.with(|stage| {
        let run = stage.borrow();
        let run = run.as_ref().ok_or_else(|| err("missing Nano wgrad masks before the BR14 commitment"))?;
        let (mut bridge, up) = NANO_GRADIENT_RUN.with(|bridge| {
            let bridge = bridge.borrow();
            let bridge = bridge.as_ref().ok_or_else(|| err("missing Nano bridge before the BR14 commitment"))?;
            Ok::<_, String>((bridge.pack_br14()?, bridge.up.pack_br14()?))
        })?;
        use zkml_reduction::tv::b3_gradient_bridge::FLOOR_BR14_BASE;
        if let Some(ce) = ce {
            for kind in [CeJoin::FieldProbability, CeJoin::Denominator] {
                let off = (SOURCE_HOMES[kind.index()] - FLOOR_BR14_BASE) as usize;
                bridge[off..off + 4].copy_from_slice(ce.source_home(kind));
            }
        }
        crate::skel::v4::end::commit_boundary_with_wgrad_masks(extra, &run.masks, Some(bridge), up)
    })
}

pub(crate) fn take_pending_ce() -> Option<(CeJoinContext, [E; 3])> {
    PENDING_CE.with(|state| state.borrow_mut().take())
}

pub(crate) fn finish_loss_numerators(bytes: Vec<u8>) -> Result<(), String> {
    NANO_WGRAD_END.with(|state| {
        let mut state = state.borrow_mut();
        let joined = state.as_mut().and_then(|end| end.bridge.head_norms.as_mut())
            .and_then(|head| head.joined.as_mut())
            .ok_or_else(|| err("missing Nano gradient end for loss numerators"))?;
        if joined.loss_numerators.is_some() {
            return Err(err("duplicate Nano loss numerator proof"));
        }
        joined.loss_numerators = Some(bytes);
        Ok(())
    })
}

pub(crate) fn take_nano_wgrad_end() -> Result<Vec<LinClaim<E>>, String> {
    if !NANO_WGRAD_ENABLED.with(|s| s.get()) {
        return Ok(Vec::new());
    }
    if NANO_WGRAD_HEAD.with(|s| s.borrow().is_some()) {
        return Err(err("Nano head opening did not consume its wgrad claims"));
    }
    let end = NANO_WGRAD_END.with(|s| s.borrow_mut().take())
        .ok_or_else(|| err("Nano gradient claims missing before the BR14 opening"))?;
    NANO_WGRAD_WIRE.with(|s| *s.borrow_mut() = Some((end.wgrads, end.bridge)));
    Ok(end.claims)
}

pub(super) fn take_nano_wgrad_wire() -> Option<(B3WgradPayload, GradientBridgePayload)> {
    NANO_WGRAD_WIRE.with(|s| s.borrow_mut().take())
}

/// Stage the `OR14_in` masters (`[out, in]` FP32 words, B3 order) and the
/// 57 `s_T` (f8 `st_index` order) of the next chained step; the B3 head and
/// layer sections refuse a step without them. Taken by [`witness`].
pub fn stage_b3_masters(masters_w: &[u32], s_t: &[i32; 57]) {
    B3_MASTERS.with(|c| *c.borrow_mut() = Some((SecretVec::new(masters_w.to_vec()), *s_t)));
}

/// Drop staged masters and wgrads (before a seed wipe).
pub fn clear_b3_inputs() {
    B3_MASTERS.with(|c| *c.borrow_mut() = None);
    B3_WGRADS.with(|c| *c.borrow_mut() = None);
    B3_HOST.with(|c| *c.borrow_mut() = None);
}

/// The 57 BR14 wgrads of the last chained [`witness`] with a B3 section on
/// (taken once): write them with `b3_gemm_gpu::write_br14_wgrads`.
pub fn take_b3_wgrads() -> Option<B3Wgrads> {
    B3_WGRADS.with(|c| c.borrow_mut().take())
}

/// The B3 trace and BR14 wgrads of `w`. The row of record takes the
/// wgrads from the device twin `B3TraceDev` here, and only here.
pub fn b3_step_trace(w: &FwdWitness) -> Result<(B3Trace, B3Wgrads), String> {
    let (_, tr) = run_b3_backward_traced(w, B3RunOpts::default()).map_err(|e| err(format!("B3 trace: {e:?}")))?;
    let mut dv = crate::tv::b3_bwd_gpu::B3TraceDev::build(w, &tr)?;
    let (n_bad, why) = dv.verdict()?;
    if n_bad != 0 {
        return Err(err(format!("B3 device twin refused {n_bad} units (why {why:#x})")));
    }
    if super::nano_m1_capture::enabled() {
        super::nano_m1_capture::backward(&dv)?;
    }
    let g = B3Wgrads::from_device(|name| dv.take_i64(name))?.with_scatter_dev(dv.take_i64("emb.scatter")?)?;
    drop(dv);
    Ok((tr, g))
}

/// The host B3 gradients of the last chained [`witness`] with a B3 section
/// on (taken once): the cells of its `BR14` B3 region, with `e_G` and floors.
pub fn take_b3_host_grads() -> Option<B3HostGrads> {
    B3_HOST.with(|c| c.borrow_mut().take())
}

/// The v2.6 B3 witness of the step's 0xB8 forward and staged masters; a
/// capture without a host mirror is downloaded.
fn b3_witness(p: &mut GpuPipeline, fv: &FwdView<'_>, hi: &HeadIn<'_>) -> Result<FwdWitness, String> {
    let (mw, s_t) = B3_MASTERS.with(|c| c.borrow_mut().take()).ok_or_else(|| err("a B3 section without staged OR14_in masters"))?;
    let tokens: Vec<u32> = fv.ids.iter().map(|&t| u32::try_from(t).map_err(|_| err(format!("token {t}")))).collect::<Result<_, _>>()?;
    let targets = zkml_reduction::tv::m1_bwd_chain::head_b3::head_b3_targets(&tokens)?;
    if super::nano_m1_capture::enabled() {
        super::nano_m1_capture::forward(p, fv, hi)?;
        let mask: Vec<u8> = (0..tokens.len()).map(|row| u8::from(row + 1 < tokens.len())).collect();
        super::nano_m1_capture::u32s("inputs.targets", &[tokens.len()], &targets)?;
        super::nano_m1_capture::u8s("inputs.mask", &[tokens.len()], &mask)?;
    }
    let mut get = |x: &DeviceResident<B>, _n: usize, _w: &str| -> Result<SecretVec<B>, String> {
        Ok(SecretVec::new(if x.is_absent() { p.download_base(x) } else { x.host_view().to_vec() }))
    };
    let w = fwd_witness_from_0xb8_by(&mut get, fv, hi, &mw, &s_t, &tokens, &targets)?;
    if super::nano_m1_capture::enabled() {
        let sf = [w.dims.s, w.dims.f];
        let fp8_unit = zkml_reduction::wide::pow2::<B>(-9);
        for (layer, data) in w.layers.iter().enumerate() {
            let mlp = &fv.caps[layer].mlp;
            let gate = SecretVec::new(p.download_base(&mlp.gate));
            let mut codes = SecretVec::with_capacity(gate.len());
            for &word in gate.iter() {
                let slot = crate::resident::mlp::sound::silu_index(word, mlp.gate_frac, mlp.gate_shift());
                codes.push(u8::try_from(slot).map_err(|_| err("Nano capture SiLU code outside the alphabet"))?);
            }
            super::nano_m1_capture::u8s(&format!("forward.l{layer}.mlp.gate_codes"), &sf, &codes)?;
            let prime = SecretVec::new(data.silu_p.iter().map(|&n| {
                let word = B::from(n.unsigned_abs()) * fp8_unit;
                if n < 0 { -word } else { word }
            }).collect());
            super::nano_m1_capture::field(&format!("forward.l{layer}.mlp.silu_derivative"), &sf, Some(9), &prime)?;
        }
    }
    Ok(w)
}

/// The Nano geometry of the staged chained layers (`None`: no chained proof).
pub fn chain_geo() -> Option<PeGeo> {
    CHAIN_LAYER_COLS.with(|c| c.borrow().as_ref().map(|s| s.g))
}

/// True until `head_normed_fwd_tie` runs in a chained proof.
pub fn head_tie_owed() -> bool {
    HEAD_TIE.with(|c| c.borrow().is_some())
}

/// `head_normed_fwd_tie` at the forward unembed's activation claim
/// `(point, c)`: the masked `Lin` unit `sum_x eq(point, x) N(x) = c` over
/// the committed `normed_final` (`m1_bwd_chain::verify_head_normed_tie`).
/// Its closing and final open go to `Lambda`; the section tail is rewritten
/// with the unit. Refused if the sum is off (a mutant row proves anyway).
pub fn prove_head_normed_tie(t: &mut Transcript, point: &[E], c: E) -> Result<(), String> {
    let st = HEAD_TIE.with(|h| h.borrow_mut().take()).ok_or_else(|| err("head_normed_fwd_tie: no chained section state"))?;
    let k = st.blocks.degs.len();
    let (degs, ts) = ds_degs(k, Kern::Lin.base(), 1);
    if degs != st.blocks.degs || point.len() != k || st.normed.len() != 1usize << k || st.slot.1 as usize != k {
        return Err(err(format!("head_normed_fwd_tie: point {} normed {} slot 2^{} for k={k}", point.len(), st.normed.len(), st.slot.1)));
    }
    let seed = crate::skel::attempt::seed()?;
    let mw = HostSecret::new(
        seed.msc_masks_in(st.blocks.space, st.blocks.inst, 0, mask_words(&degs))
            .map_err(|e| err(format!("head_normed_fwd_tie masks: {e:?}")))?,
    );
    let anc = anc_table(&[(E::one(), point.to_vec())], E::one(), k);
    let tables = vec![lift_vec(&st.normed)];
    check_exact_sum("head_normed_fwd_tie", Kern::Lin, &anc, None, &tables, c)?;
    let (wire_u, eps, r, sigma, kappas) =
        prove_uspec_masked_anc(t, Kern::Lin, k, &degs, &ts, &mw, &[st.home_m.get()], c, E::zero(), E::zero(), anc, None, tables)?;
    ds_weight(eps, 0, k).filter(|x| !x.is_zero()).ok_or_else(|| err("head_normed_fwd_tie weight"))?;
    let mut terms = Vec::new();
    let mut kc = None;
    for (j, x) in r.iter().enumerate() {
        let mut b = mp::round_block_with(&mut kc, *x, degs[j], st.blocks.cells[j])?;
        for y in b.iter_mut() {
            y.oracle = ORACLE_BOUNDARY;
        }
        terms.extend(b);
    }
    let close = LinClaim { terms, value: sigma };
    let slot = LinTerm { oracle: ORACLE_BOUNDARY, offset: st.slot.0, log_size: st.slot.1, point: r.clone(), coef: E::one() };
    let open = LinClaim { terms: vec![slot, chain_home_term(ORACLE_BOUNDARY, st.home_cell, kappas[0])?], value: wire_u.finals[0] };
    crate::skel::msc_route::push_bwd_lin(vec![close, open]);
    let mut payload = st.payload.clone();
    let drop_tie = crate::skel::full::fwd_tie_mutant_kind().as_deref() == Some("no_head_tie");
    let fin = wire_u.finals[0];
    payload.head_tie = if drop_tie { None } else { Some(wire_u) };
    crate::skel::full::set_bwd_tail(Some(payload.encode()));
    if crate::tv::head_bwd_gpu::enabled() {
        let wgrad = NANO_WGRAD_HEAD.with(|s| s.borrow_mut().take());
        let (gemm, bridge) = wgrad.as_ref().map_or((None, &[][..]), |(gemm, bridge)| (Some(gemm), bridge.as_slice()));
        crate::tv::head_bwd_gpu::prove_with_wgrad(t, &r, kappas[0], fin, gemm, bridge)?;
    }
    Ok(())
}

/// End of layer `layer`'s data columns including `BwdCol` when Stage B.2 is active.
pub fn layer_bwd_cols_end(layer: u32, fwd_data_end: u64) -> u64 {
    CHAIN_LAYER_COLS.with(|c| {
        let g = c.borrow();
        let Some(st) = g.as_ref() else { return fwd_data_end };
        if st.forward_operands.is_some() {
            return fwd_data_end.max(fwd_operands::B2_FORWARD_END);
        }
        match bwd_col_slots(&st.g, layer, LAYER_FWD_DATA_NANO) {
            Ok(slots) => slots
                .iter()
                .map(|s| s.offset + (1u64 << s.log_size))
                .max()
                .unwrap_or(fwd_data_end)
                .max(fwd_data_end),
            Err(_) => fwd_data_end,
        }
    })
}

/// Pack layer `layer`'s staged `BwdCol` columns into device Oracle-1 cells `d`.
pub fn write_layer_bwd_cols_dev(
    layer: u32,
    eng: &crate::gpu1to1::ak3::Eng,
    d: &mut crate::gpu1to1::ak3::ScrubBuf,
    log_n: u32,
    fwd_data_end: u64,
) -> Result<(), String> {
    CHAIN_LAYER_COLS.with(|c| {
        let g = c.borrow();
        let Some(st) = g.as_ref() else { return Ok(()) };
        let Some(cols) = st.cols.get(&layer) else {
            return Err(err(format!("no staged BwdCol columns for layer {layer}")));
        };
        let slots = bwd_col_slots(&st.g, layer, LAYER_FWD_DATA_NANO).map_err(err)?;
        let first_off = slots.first().map_or(u64::MAX, |s| s.offset);
        if fwd_data_end > first_off {
            return Err(err(format!(
                "layer {layer} forward data end {fwd_data_end} overlaps BwdCol base {first_off}"
            )));
        }
        let s_base = slot_base(log_n);
        let stream = eng.stream();
        let mut staged: Vec<HostSecret> = Vec::with_capacity(slots.len());
        for sl in &slots {
            let n = 1usize << sl.log_size;
            let end = sl.offset + n as u64;
            if end > s_base || end as usize > d.len() {
                return Err(err(format!(
                    "layer {layer} BwdCol slot {:?} ends at {end} (slot_base {s_base}, dev len {})",
                    sl.id,
                    d.len()
                )));
            }
            let Some((_, data)) = cols.iter().find(|(bc, _)| bc.commit_id() == sl.id) else {
                return Err(err(format!("layer {layer} missing BwdCol data for {:?}", sl.id)));
            };
            if data.len() != n {
                return Err(err(format!("layer {layer} BwdCol {:?}: {} elems != {n}", sl.id, data.len())));
            }
            let words = HostSecret::new(data.iter().map(|&x| canon(x)).collect());
            // SAFETY: `[sl.offset .. sl.offset + n]` is checked `<= d.len()`, and `words` stays alive until device sync.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                    d.ptr_mut().add(sl.offset as usize) as *mut std::ffi::c_void,
                    words.as_ptr() as *const std::ffi::c_void,
                    8 * n,
                    stream.raw(),
                    0,
                )
            };
            staged.push(words);
            if rc != 0 {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                drop(staged);
                return Err(err(format!("layer {layer} BwdCol {:?} H2D failed rc {rc}", sl.id)));
            }
        }
        if let Some(words) = normed_mirror_words(st, layer) {
            let offset = normed_operands::B2_COPY_BASE as usize;
            if normed_operands::B2_COPY_END > s_base || offset + words.len() > d.len()
                || slots.iter().any(|sl| sl.offset + (1u64 << sl.log_size) > offset as u64)
            {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                return Err(err("normalized operand mirrors overlap B2 data or masks"));
            }
            // The checked span and host storage stay live through synchronization.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                    d.ptr_mut().add(offset) as *mut std::ffi::c_void,
                    words.as_ptr() as *const std::ffi::c_void,
                    8 * words.len(), stream.raw(), 0,
                )
            };
            staged.push(words);
            if rc != 0 {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                return Err(err("normalized operand mirror upload failed"));
            }
        }
        if let Some(words) = forward_operand_mask_words(st, layer) {
            let offset = fwd_operands::B2_FORWARD_BASE as usize;
            if fwd_operands::B2_FORWARD_END > s_base || offset + words.len() > d.len() {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                return Err(err("forward operand homes outside the B2 oracle"));
            }
            // The checked span and host storage stay live through device synchronization.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                    d.ptr_mut().add(offset) as *mut std::ffi::c_void,
                    words.as_ptr() as *const std::ffi::c_void,
                    8 * words.len(), stream.raw(), 0,
                )
            };
            staged.push(words);
            if rc != 0 {
                let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
                return Err(err("forward operand mask upload failed"));
            }
        }
        let sync_rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
        drop(staged);
        if sync_rc != 0 {
            return Err(err(format!("layer {layer} BwdCol H2D device sync failed rc {sync_rc}")));
        }
        Ok(())
    })
}

/// Host twin of [`write_layer_bwd_cols_dev`]: packs staged `BwdCol` columns into host cells.
pub fn write_layer_bwd_cols_host(
    layer: u32,
    cells: &mut [u64],
    log_n: u32,
    fwd_data_end: u64,
) -> Result<(), String> {
    CHAIN_LAYER_COLS.with(|c| {
        let g = c.borrow();
        let Some(st) = g.as_ref() else { return Ok(()) };
        let Some(cols) = st.cols.get(&layer) else {
            return Err(err(format!("no staged BwdCol columns for layer {layer}")));
        };
        let slots = bwd_col_slots(&st.g, layer, LAYER_FWD_DATA_NANO).map_err(err)?;
        let first_off = slots.first().map_or(u64::MAX, |s| s.offset);
        if fwd_data_end > first_off {
            return Err(err(format!(
                "layer {layer} forward data end {fwd_data_end} overlaps BwdCol base {first_off}"
            )));
        }
        let s_base = slot_base(log_n);
        for sl in &slots {
            let n = 1usize << sl.log_size;
            let end = sl.offset + n as u64;
            if end > s_base || end as usize > cells.len() {
                return Err(err(format!("layer {layer} BwdCol slot {:?} out of range", sl.id)));
            }
            let Some((_, data)) = cols.iter().find(|(bc, _)| bc.commit_id() == sl.id) else {
                return Err(err(format!("layer {layer} missing BwdCol data for {:?}", sl.id)));
            };
            if data.len() != n {
                return Err(err(format!("layer {layer} BwdCol {:?}: {} elems != {n}", sl.id, data.len())));
            }
            for (dst, &v) in cells[sl.offset as usize..sl.offset as usize + n].iter_mut().zip(data.iter()) {
                *dst = canon(v);
            }
        }
        if let Some(words) = normed_mirror_words(st, layer) {
            let offset = normed_operands::B2_COPY_BASE as usize;
            if normed_operands::B2_COPY_END > s_base
                || slots.iter().any(|sl| sl.offset + (1u64 << sl.log_size) > offset as u64)
            {
                return Err(err("normalized operand mirrors overlap B2 data or masks"));
            }
            cells.get_mut(offset..offset + words.len())
                .ok_or_else(|| err("normalized operand mirrors outside the host B2 oracle"))?
                .copy_from_slice(&words);
        }
        if let Some(words) = forward_operand_mask_words(st, layer) {
            let offset = fwd_operands::B2_FORWARD_BASE as usize;
            cells.get_mut(offset..offset + words.len())
                .ok_or_else(|| err("forward operand homes outside the host B2 oracle"))?
                .copy_from_slice(&words);
        }
        Ok(())
    })
}

/// RAII guard that drops and scrubs [`STATE`] on normal exit or panic unwind.
pub struct StateGuard;

impl StateGuard {
    pub fn new() -> Self {
        Self
    }
}

impl Default for StateGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for StateGuard {
    fn drop(&mut self) {
        clear_state();
    }
}

fn selfcheck_on() -> bool {
    std::env::var("ZKML_BWD_SELFCHECK").ok().as_deref() == Some("1")
}

fn err(why: impl std::fmt::Display) -> String {
    format!("{NAME_BWD_ENGINE}: {why}")
}

fn nano_geo(seq: u32, layers: u32) -> Result<PeGeo, String> {
    PeGeo::of_shape((1, seq, layers)).filter(|g| g.nano).ok_or_else(|| err(format!("PE(1, {seq}, {layers}) is not a Nano layout")))
}

fn check_dims(g: &PeGeo, d: &InferenceDims) -> Result<(), String> {
    let want = (
        g.layers as usize,
        g.log_seq() as usize,
        g.n_model as usize,
        g.n_ff as usize,
        g.n_head_dim as usize,
        1usize << g.q_heads_log,
        1usize << g.kv_heads_log,
        g.n_vocab as usize,
    );
    let got = (d.n_layers, d.n_s_vars, d.n_model_vars, d.n_ff_vars, d.n_dim_vars, d.n_q_heads, d.n_kv_heads, d.n_vocab_vars);
    if want != got {
        return Err(err(format!("model dims {got:?} differ from the layout's {want:?}")));
    }
    Ok(())
}

fn inv_pow2(k: usize) -> Result<B, String> {
    B::from(1u64 << k).inverse().ok_or_else(|| err("2^k has no inverse"))
}

/// The committed mantissa `u = rf 2^k` of a row-scale vector and its frac `k`,
/// as `committed_rowscale::concat_message` builds them.
fn rowscale_mantissa(rf: &[B]) -> Result<(ScrubVec<B>, u32), String> {
    let k = zkml_reduction::scale::leaf_frac(rf).ok_or_else(|| err("a row scale is not a bounded dyadic leaf"))?.get();
    let two_k = zkml_reduction::wide::pow2::<B>(k as i32);
    Ok((ScrubVec::new(rf.iter().map(|&r| r * two_k).collect()), k))
}

/// Host loops at or above this many elements (or pairs) run on the rayon pool.
const PAR_MIN: usize = 1 << 12;
/// Elements per rayon task of the host loops.
const PAR_CH: usize = 1 << 10;
/// Largest round degree the masked unit prover takes (`ds_degs` gives at most 6).
const SC_MAXD: usize = 8;
/// Pairs (or folded outputs) at or above this many split a masked round over the rayon pool.
const SC_PAR_MIN: usize = 1 << 10;
/// Pairs per rayon task of a masked round.
const SC_TASK: usize = 1 << 8;

/// `eq(point, i)` for every `i`, bit `j` of `i` at `point[j]` (LSB first).
fn eq_tab(point: &[E]) -> Vec<E> {
    eq_tab_scaled(point, E::one())
}

/// `s * eq(point, i)` for every `i`, bit `j` of `i` at `point[j]` (LSB first).
fn eq_tab_scaled(point: &[E], s: E) -> Vec<E> {
    if point.len() <= EQ_SPLIT {
        return eq_double(point, s);
    }
    eq_sum_tab(&[(s, point)], point.len())
}

/// Low variables of a long `eq` table, built by doubling; the rest come from 1 product pass.
const EQ_SPLIT: usize = 12;

/// `s * eq(point, i)` for every `i`, by serial doubling.
fn eq_double(point: &[E], s: E) -> Vec<E> {
    let mut t = vec![E::zero(); 1usize << point.len()];
    t[0] = s;
    let mut n = 1usize;
    for &r in point {
        let (lo, hi) = t[..2 * n].split_at_mut(n);
        eq_split(lo, hi, r);
        n *= 2;
    }
    t
}

/// `sum_j s_j * eq(a_j, i)` for every `i < 2^k`; each point `a_j` has `k` coordinates.
fn eq_sum_tab(terms: &[(E, &[E])], k: usize) -> Vec<E> {
    let m = k.min(EQ_SPLIT);
    let mask = (1usize << m) - 1;
    let parts: Vec<(Vec<E>, Vec<E>)> = terms.iter().map(|&(s, a)| (eq_double(&a[..m], E::one()), eq_double(&a[m..], s))).collect();
    par_vec(1usize << k, |i| parts.iter().fold(E::zero(), |acc, (lo, hi)| acc + lo[i & mask] * hi[i >> m]))
}

/// `(v, _) -> (v (1 - r), v r)` over the 2 halves of 1 `eq` level.
fn eq_split(lo: &mut [E], hi: &mut [E], r: E) {
    for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
        *h = *l * r;
        *l -= *h;
    }
}

/// `sum_{i < n} f(i)`, on the rayon pool for long sums.
fn par_sum(n: usize, f: impl Fn(usize) -> E + Sync) -> E {
    if n >= PAR_MIN {
        (0..n.div_ceil(PAR_CH))
            .into_par_iter()
            .map(|c| (c * PAR_CH..((c + 1) * PAR_CH).min(n)).fold(E::zero(), |s, i| s + f(i)))
            .reduce(E::zero, |a, b| a + b)
    } else {
        (0..n).fold(E::zero(), |s, i| s + f(i))
    }
}

/// `[f(0), .., f(n - 1)]`, built on the rayon pool for long outputs.
fn par_vec<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if n >= PAR_MIN {
        (0..n).into_par_iter().with_min_len(PAR_CH).map(f).collect()
    } else {
        (0..n).map(f).collect()
    }
}

/// `n` zeros of the extension.
fn zeros(n: usize) -> Vec<E> {
    par_vec(n, |_| E::zero())
}

/// The base table `data` lifted to the extension.
fn lift_vec(data: &[B]) -> ScrubVec<E> {
    ScrubVec::new(par_vec(data.len(), |i| lift(data[i])))
}

fn bits(y: usize, n: usize) -> Vec<E> {
    (0..n).map(|j| if (y >> j) & 1 == 1 { E::one() } else { E::zero() }).collect()
}

fn col_dot(p: &mut GpuPipeline, a: &Dr, b: &Dr, rows: usize, cols: usize) -> Vec<B> {
    let at = p.transpose_resident(a, rows, cols);
    let bt = p.transpose_resident(b, rows, cols);
    p.rowdot(&at, &bt, cols, rows)
}

fn acc(p: &mut GpuPipeline, a: Option<Dr>, b: Dr) -> Dr {
    match a {
        None => b,
        Some(a) => p.add_resident(&a, &b),
    }
}

/// Host softmax of the committed logits: `e = round(2^16 exp((z - zmax) 2^-f))`
/// per row, `denom = sum e`, `probs = round(e 2^24 / denom)`.
/// The CE exp config: digits 8 x 2, input frac 12, output frac 16 (`LB = 16`).
pub use zkml_reduction::tv::b3_ce_numerators::CE_EXP_CFG;

/// Exact CE softmax rows: `z = logits 2^frac` (`frac = logit_frac + final_rf_frac`,
/// every logit a dyadic there), `E = TabExp(lo) Z0(hi)` of `smax - z` on [`CE_EXP_CFG`],
/// `denom = sum_v E`, `probs = round(2^24 E / denom)`.
fn softmax(logits: &[B], s: usize, v: usize, frac: u32) -> Result<(ScrubVec<B>, ScrubVec<B>, ScrubVec<B>), String> {
    if logits.len() != s * v {
        return Err(err(format!("{} logits, the head owes {s} x {v}", logits.len())));
    }
    let tab = zkml_reduction::skel::tab_exp(CE_EXP_CFG).ok_or_else(|| err("the CE exp table did not build"))?;
    let p2 = zkml_reduction::wide::pow2::<B>(frac as i32);
    let (mut e, mut probs, mut denom) =
        (ScrubVec::new(vec![B::zero(); s * v]), ScrubVec::new(vec![B::zero(); s * v]), ScrubVec::new(vec![B::zero(); s]));
    let (mut z, mut ev) = (ScrubVec::new(vec![0i64; v]), ScrubVec::new(vec![0u64; v]));
    let mut cap = super::nano_m1_capture::enabled().then(|| (ScrubVec::with_capacity(s), ScrubVec::with_capacity(s * v)));
    for r in 0..s {
        for c in 0..v {
            let (neg, m) = zkml_reduction::wide::decompose_exact_dyadic_at::<B>(logits[r * v + c], p2, 62)
                .ok_or_else(|| err(format!("row {r}: a logit is not a dyadic at frac {frac}")))?;
            z[c] = if neg { -(m as i64) } else { m as i64 };
        }
        let zmax = z.iter().copied().max().unwrap_or(0);
        if let Some((rows, centered)) = &mut cap {
            rows.push(zmax);
            for &word in z.iter() { centered.push(word - zmax); }
        }
        let mut d = 0u64;
        for c in 0..v {
            ev[c] = ce_exp_entry(&tab, (zmax - z[c]) as u64, frac);
            d += ev[c];
        }
        if d == 0 {
            return Err(err(format!("row {r}: softmax denominator 0")));
        }
        for c in 0..v {
            e[r * v + c] = B::from(ev[c]);
            probs[r * v + c] = B::from(((ev[c] << 24) + d / 2) / d);
        }
        denom[r] = B::from(d);
    }
    if let Some((rows, centered)) = cap {
        super::nano_m1_capture::scaled_i64s("loss.row_max", &[s], frac as i32, &rows)?;
        super::nano_m1_capture::scaled_i64s("loss.centered", &[s, v], frac as i32, &centered)?;
    }
    Ok((e, probs, denom))
}

/// Convert centered Goldilocks values to finite IEEE-754 FP32 bits for K1-7 scale checking.
fn centered_fp32_bits(vals: &[B]) -> ScrubVec<u32> {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    let mut out = ScrubVec::with_capacity(vals.len());
    for &x in vals {
        let u = canon(x);
        let s = if u > P / 2 { -((P - u) as i64) } else { u as i64 };
        out.push((s as f32).to_bits());
    }
    out
}

/// The backward of the step (secret state kept for [`prove_section`] or
/// [`prove_chain_section`]) and its oracle-6 gradient slots (93 in Stage A,
/// 104 in Stage B.2 `M1_BWD_CHAIN`) as sparse slot data.
pub fn witness(p: &mut GpuPipeline, lay: &EndLayout, fv: &FwdView<'_>, hi: &HeadIn<'_>, fw: &[LayerFieldWeights]) -> Result<SlotData, String> {
    let t0 = Instant::now();
    clear_state();
    B3_WGRADS.with(|c| *c.borrow_mut() = None);
    B3_HOST.with(|c| *c.borrow_mut() = None);
    if !lay.bwd || !lay.gains {
        return Err(err("the layout has no backward or gain slots"));
    }
    let chain = lay.is_chain();
    let g = nano_geo(lay.seq, lay.layers)?;
    let d = fv.dims;
    check_dims(&g, &d)?;
    let (ns, nm, nf, nd, nv) = (d.n_s_vars, d.n_model_vars, d.n_ff_vars, d.n_dim_vars, d.n_vocab_vars);
    let (s, dm, df, dh, v) = (1usize << ns, 1usize << nm, 1usize << nf, 1usize << nd, 1usize << nv);
    let (nl, nq, nkv) = (d.n_layers, d.n_q_heads, d.n_kv_heads);
    let group = nq / nkv;
    if fv.caps.len() != nl {
        return Err(err(format!("{} layer captures for {nl} layers (ZKML_CKPT drops them)", fv.caps.len())));
    }
    if fw.len() != nl || hi.attn_r.len() != nl || hi.mlp_rf.len() != nl || hi.final_rf.len() != s || fv.ids.len() != s {
        return Err(err("weights, row scales or token ids off the dims"));
    }
    if fv.ids.iter().any(|&t| t >= v) {
        return Err(err("a token id is outside the vocabulary"));
    }
    let inv_d = inv_pow2(nm)?;
    let coef = |rf: &[B]| -> ScrubVec<B> { ScrubVec::new(rf.iter().map(|&r| r * r * r * inv_d).collect()) };
    let mut named: Vec<(String, ScrubVec<B>)> = Vec::with_capacity(4 + 12 * nl + 4);

    // Head: CE gradient, final norm, dU.
    let (mut e_host, mut probs_host, mut denom) = softmax(hi.logits, s, v, hi.logit_frac + hi.final_rf_frac)?;
    if chain && crate::skel::full::fwd_tie_mutant_kind().as_deref() == Some("ce_probs") {
        // Off-recipe numerator kept consistent with `ce_denom` and the backward.
        e_host[0] += B::one();
        denom[0] += B::one();
        eprintln!("[BWD-CHAIN] OPEN-GAP CONTROL ce_probs: E[0, 0] off the table recipe; Patch 2C is open, so the verifier is expected to accept it");
    }
    if chain {
        // Exact field division `ce_probs[s, c] = e[s, c] * denom[s]^{-1}` matching `ce_softmax_div`.
        for r in 0..s {
            let inv = denom[r].inverse().ok_or_else(|| err(format!("row {r}: softmax denominator 0")))?;
            for c in 0..v {
                probs_host[r * v + c] = e_host[r * v + c] * inv;
            }
        }
    }
    if super::nano_m1_capture::enabled() {
        super::nano_m1_capture::u64s("loss.b2.numerator", &[s, v], e_host.iter().copied().map(canon))?;
        super::nano_m1_capture::u64s("loss.b2.denominator", &[s], denom.iter().copied().map(canon))?;
        super::nano_m1_capture::field("loss.b2.probability", &[s, v], None, &probs_host)?;
    }
    let mut b3_region = None;
    let mut forward_operands = None;
    let mut normed_mirrors = None;
    if chain && (crate::tv::head_bwd_gpu::enabled() || crate::tv::b3_layers_gpu::enabled()) {
        let w = b3_witness(p, fv, hi)?;
        let (mut tr, wg) = b3_step_trace(&w)?;
        if NANO_WGRAD_ENABLED.with(|s| s.get()) {
            let seed = crate::skel::attempt::seed()?;
            let run = NanoWgradRun::from_trace(&tr, seed)?;
            let w_unemb_frac = hi.logit_frac.checked_sub(hi.x_final_frac)
                .ok_or_else(|| err("missing declared unembedding fraction"))?;
            let bridge = NanoGradientBridgeRun::from_trace(&tr, seed, w_unemb_frac)?;
            forward_operands = Some(ForwardOperandMasks::new(&w, seed)?);
            normed_mirrors = Some(normalized_mirrors(&tr)?);
            NANO_WGRAD_RUN.with(|s| *s.borrow_mut() = Some(run));
            NANO_GRADIENT_RUN.with(|s| *s.borrow_mut() = Some(bridge));
        }
        let rope_tables = if crate::tv::b3_layers_gpu::enabled() {
            use zkml_reduction::tv::b3_rope_vjp::RopeTables;
            Some(RopeTables::from_integers(&w.rope_cos, &w.rope_sin, -w.grids.rope).map_err(|r| err(r.why))?)
        } else {
            None
        };
        drop(w);
        let hg = B3HostGrads::from_trace(&tr)?;
        let (base, cells) = lay.b3_region().ok_or_else(|| err("a chained layout without the BR14 B3 region"))?;
        let run = |r: &zkml_reduction::tv::b3_gemm_ver::Br14WgradRow| r.offset >= base && r.offset + (1u64 << r.log_size) <= base + cells;
        if !hg.rows.iter().all(run) || hg.rows.iter().map(|r| 1u64 << r.log_size).sum::<u64>() != cells {
            return Err(err("the B3 gradients do not tile the BR14 B3 region"));
        }
        b3_region = Some(hg.region());
        B3_HOST.with(|c| *c.borrow_mut() = Some(hg));
        if crate::tv::head_bwd_gpu::enabled() {
            crate::tv::head_bwd_gpu::stage_inputs(&e_host, &denom, hi.x_final_frac, &tr.head)?;
        }
        if crate::tv::b3_layers_gpu::enabled() {
            crate::tv::b3_layers_gpu::stage_layers(std::mem::take(&mut tr.layers), rope_tables)?;
        }
        B3_WGRADS.with(|c| *c.borrow_mut() = Some(wg));
    }
    let e_dev = p.upload_base(&e_host);
    let mut probs_opt = Some(p.upload_base(&probs_host));
    drop(e_host);
    let ids_b = ScrubVec::new(fv.ids.iter().map(|&t| B::from(t as u64)).collect());
    let ids_dev = p.upload_base(&ids_b);
    drop(ids_b);
    let ones = p.upload_base(&vec![B::one(); s]);
    let (tgt, em) = tgt_shift_resident(p, &ids_dev, &ones, s, v);
    let ce = bwd_head::ce_scale(&LossMask::Full, lay.seq).map_err(|r| err(r.why))?;
    let dlogits = {
        let pr = probs_opt.as_ref().expect("probs");
        if chain {
            // `dlogits = mant * em * (probs - tgt)`: row S-1 is 0, as in `ce_grad`.
            let forge = crate::skel::full::fwd_tie_mutant_kind().as_deref() == Some("dlogits255");
            ce_grad_resident(p, pr, &tgt, if forge { &ones } else { &em }, B::from(u64::from(ce.mant)), B::one(), s, v)
        } else {
            ce_grad_resident(p, pr, &tgt, &em, B::from(u64::from(ce.mant)), B::from(1u64 << 24), s, v)
        }
    };
    let ut = p.transpose_resident(hi.w_unemb, dm, v);
    let gnf = p.witness_gemm(&dlogits, &ut, ns, nv, nm);
    drop(ut);
    let drms_dot_top_host = ScrubVec::new(if chain {
        p.rowdot(&gnf, fv.normed, s, dm)
    } else {
        p.rowdot(&gnf, fv.x_final, s, dm)
    });
    let mut denom_chain = if chain {
        Some(ScrubVec::new(denom.to_vec()))
    } else {
        None
    };
    let drms_dot_top_chain = if chain {
        Some(ScrubVec::new(drms_dot_top_host.to_vec()))
    } else {
        None
    };
    named.push(("tgt".into(), ScrubVec::new(p.download_base(&tgt))));
    named.push(("ce_denom".into(), denom));
    named.push((format!("drms_dot_{}", 2 * nl), drms_dot_top_host));
    named.push(("g_final_norm".into(), ScrubVec::new(col_dot(p, fv.normed, &gnf, s, dm))));
    let mut gx = if chain {
        // Exact Head RMSNorm VJP (Patch 1B): `grad_x_L = 2^{-k_final} u gnf - 2^{-k_final} 2^{-nm} (u dot) normed_final`.
        let inv_2k_final = inv_pow2(hi.final_rf_frac as usize)?;
        let inv_dm = inv_pow2(nm)?;
        let neg_inv_d_2k = -(inv_2k_final * inv_dm);
        let gnf_h = ScrubVec::new(p.download_base(&gnf));
        let nf_h = ScrubVec::new(p.download_base(fv.normed));
        let dot_h = drms_dot_top_chain.as_ref().expect("chain dot");
        let mut gx_h = ScrubVec::with_capacity(s * dm);
        for r in 0..s {
            let u = hi.final_rf[r];
            let u_dot = u * dot_h[r];
            for c in 0..dm {
                gx_h.push(inv_2k_final * u * gnf_h[r * dm + c] + neg_inv_d_2k * u_dot * nf_h[r * dm + c]);
            }
        }
        let dev = p.upload_base(&gx_h);
        drop((gnf_h, nf_h, gx_h));
        dev
    } else {
        p.drmsnorm_resident(&gnf, fv.x_final, hi.final_rf, &coef(hi.final_rf), s, dm)
    };
    if chain {
        // Prover-side A17 (K1-7) scale assertion on gradient tensors: `max_spread <= 12`, zero clear `amax` or spread leak.
        let dl_h = ScrubVec::new(p.download_base(&dlogits));
        let dl_bits = centered_fp32_bits(&dl_h);
        crate::tv::scale_a17_gpu::enforce_k1_7_guard_only(&dl_bits, s, v, 1)?;
        drop(dl_bits);
        let gnf_h = ScrubVec::new(p.download_base(&gnf));
        let gnf_bits = centered_fp32_bits(&gnf_h);
        crate::tv::scale_a17_gpu::enforce_k1_7_guard_only(&gnf_bits, s, dm, 1)?;
        if nano_wgrads_enabled() {
            NANO_GRADIENT_RUN.with(|stage| {
                stage.borrow_mut().as_mut()
                    .ok_or_else(|| err("missing Nano GNF A17 capture state"))?
                    .gnf_a17.capture(&gnf_h)
            })?;
        }
        drop((gnf_bits, gnf_h));
        eprintln!("[BWD-CHAIN] A17 K1-7 prover guard OK (<= 12)");
        named.push(("dlogits".into(), dl_h));
        named.push(("normed_final".into(), ScrubVec::new(p.download_base(fv.normed))));
        named.push(("ce_probs".into(), probs_host));
    } else {
        drop(probs_host);
        probs_opt.take();
    }
    let dlt = p.transpose_resident(&dlogits, s, v);
    let du = p.witness_gemm(&dlt, fv.normed, nv, ns, nm);
    drop(dlt);

    // Public tables of the layers.
    let ac0 = &fv.caps[0].attn_cap;
    if ac0.rope_c.len() != s * dh || ac0.rope_s.len() != s * dh {
        return Err(err(format!("RoPE tables of {} cells, S x d_h is {}", ac0.rope_c.len(), s * dh)));
    }
    let rope_c = p.upload_base(&ac0.rope_c);
    let rope_s = p.upload_base(&ac0.rope_s);
    let dsilu = p.upload_base(&crate::resident::mlp::sound::silu_prime_public_table::<crate::fp8::Fp8>());
    let dsilu_idx_tab = chain.then(|| {
        let id_tab: Vec<B> = (0u64..256).map(B::from).collect();
        p.upload_base(&id_tab)
    });
    let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
    let zeros_ss = vec![B::zero(); s * s];

    let mut layers: Vec<Option<LayerGrads>> = (0..nl).map(|_| None).collect();
    let mut grad_x_devs: Vec<Option<Dr>> = (0..nl).map(|_| None).collect();
    let mut layer_rs: Vec<Option<(ScrubVec<B>, ScrubVec<B>, u32)>> = (0..2 * nl).map(|_| None).collect();
    let c_want = inv_pow2(nd / 2)?;
    if chain && fv.caps.iter().any(|c| c.attn_cap.c_scale != c_want) {
        return Err(err(format!("score scale off 2^-{}", nd / 2)));
    }
    let mut layer_bwd_cols: BTreeMap<u32, Vec<(BwdCol, ScrubVec<B>)>> = BTreeMap::new();
    for l in (0..nl).rev() {
        let cap = &fv.caps[l];
        let (mw, ac, w) = (&cap.mlp, &cap.attn_cap, &fw[l]);
        if ac.heads.len() != nq || ac.kv.len() != nkv || w.wq.len() != nq || w.wk.len() != nkv {
            return Err(err(format!("layer {l}: head count off the dims")));
        }
        // MLP module.
        let gout = gx;
        if chain {
            let gout_h = ScrubVec::new(p.download_base(&gout));
            grad_x_devs[l] = Some(p.upload_base(&gout_h));
            named.push((format!("grad_x_{}", l + 1), gout_h));
        }
        let wd = p.upload_base(&w.down);
        let wdt = p.transpose_resident(&wd, df, dm);
        let gh = p.witness_gemm(&gout, &wdt, ns, nm, nf);
        drop((wdt, wd));
        let up_f = forged_at(p, "up", l, &mw.up);
        let up_in = up_f.as_ref().unwrap_or(&mw.up);
        let (gs, gb) = p.dmul_resident(&gh, up_in, &mw.silu);
        let (sp, ga) = bwd_dsilu_fused_dev(p, &mw.gate, &gs, &dsilu, mw.gate_frac, mw.gate_shift(), ocp);
        let hop_f = forged_at(p, "hop", l, &mw.h_op);
        let nrm_f = forged_at(p, "normed_pre", l, &mw.normed);
        let hopt = p.transpose_resident(hop_f.as_ref().unwrap_or(&mw.h_op), s, df);
        let g_down = p.witness_gemm(&hopt, &gout, nf, ns, nm);
        drop(hopt);
        let mlp_in = if chain { nrm_f.as_ref().unwrap_or(&mw.normed) } else { mw.gemm_operand() };
        let opt = p.transpose_resident(mlp_in, s, dm);
        let g_gate = p.witness_gemm(&opt, &ga, nm, ns, nf);
        let g_up = p.witness_gemm(&opt, &gb, nm, ns, nf);
        drop(opt);
        let wg = p.upload_base(&w.gate);
        let wu = p.upload_base(&w.up);
        let wgt = p.transpose_resident(&wg, dm, df);
        let wut = p.transpose_resident(&wu, dm, df);
        let (gn_a, gn_b) = (p.witness_gemm(&ga, &wgt, ns, nf, nm), p.witness_gemm(&gb, &wut, ns, nf, nm));
        drop((wgt, wut, wg, wu));
        let gn = p.add_resident(&gn_a, &gn_b);
        named.push((format!("g_down_{l}"), ScrubVec::new(p.download_base(&g_down))));
        named.push((format!("g_gate_{l}"), ScrubVec::new(p.download_base(&g_gate))));
        named.push((format!("g_up_{l}"), ScrubVec::new(p.download_base(&g_up))));
        drop((g_down, g_gate, g_up));
        let dot_mlp = ScrubVec::new(p.rowdot(&gn, &mw.xc, s, dm));
        if chain {
            let (u, k) = rowscale_mantissa(&hi.mlp_rf[l])?;
            layer_rs[2 * l + 1] = Some((u, ScrubVec::new(dot_mlp.to_vec()), k));
        }
        named.push((format!("drms_dot_{}", 2 * l + 1), dot_mlp));
        named.push((format!("g_mlp_norm_{l}"), ScrubVec::new(col_dot(p, nrm_f.as_ref().unwrap_or(&mw.normed), &gn, s, dm))));
        let gxc = p.drmsnorm_resident(&gn, &mw.xc, &hi.mlp_rf[l], &coef(&hi.mlp_rf[l]), s, dm);
        let gattn = p.add_resident(&gout, &gxc);
        drop(gxc);

        // Attention module.
        let attn_in = if chain { &ac.n1_wide } else { &ac.n1_op };
        let n1t = p.transpose_resident(attn_in, s, dm);
        let mut gn1: Option<Dr> = None;
        let mut gk_acc: Vec<Option<Dr>> = (0..nkv).map(|_| None).collect();
        let mut gv_acc: Vec<Option<Dr>> = (0..nkv).map(|_| None).collect();
        let (mut g_wo, mut g_wq) = (ScrubVec::with_capacity(nq * dh * dm), ScrubVec::with_capacity(nq * dm * dh));
        let (mut gq_pre, mut avn_v) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
        let mut gavn_chain: Vec<Dr> = Vec::with_capacity(if chain { nq } else { 0 });
        let mut leg_q_chain: Vec<Dr> = Vec::with_capacity(if chain { nq } else { 0 });
        let mut leg_k_chain: Vec<Dr> = Vec::with_capacity(if chain { nkv } else { 0 });
        let mut leg_v_chain: Vec<Dr> = Vec::with_capacity(if chain { nkv } else { 0 });
        let mut ph_chain: Vec<Dr> = Vec::with_capacity(if chain { nq } else { 0 });
        let mut gv_h_chain: Vec<ScrubVec<B>> = Vec::with_capacity(if chain { nq } else { 0 });
        let mut gk_h_chain: Vec<ScrubVec<B>> = Vec::with_capacity(if chain { nq } else { 0 });
        let (mut gp_chain, mut gsc_chain, mut gqr_chain, mut dsm_chain) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut gk_r_chain: Vec<ScrubVec<B>> = Vec::new();
        for h in 0..nq {
            let (hc, kv) = (&ac.heads[h], &ac.kv[h / group]);
            if hc.exp.len() != s * s || hc.denom_field.len() != s {
                return Err(err(format!("layer {l} head {h}: attention exp or denominators not captured")));
            }
            let inv_den = ScrubVec::new(
                hc.denom_field
                    .iter()
                    .map(|x| x.inverse().ok_or_else(|| err(format!("layer {l} head {h}: denominator 0"))))
                    .collect::<Result<Vec<B>, _>>()?,
            );
            let ph = p.rmsnorm_resident(&hc.exp, &inv_den, s, s);
            drop(inv_den);
            let ph = match h {
                0 => forged_at(p, "p0", l, &ph).unwrap_or(ph),
                _ => ph,
            };
            let avn = (hc.av_norm.len() != s * dh).then(|| p.witness_gemm(&ph, &kv.v, ns, ns, nd));
            let avn_ref = avn.as_ref().unwrap_or(&hc.av_norm);
            let wo = p.upload_base(&w.wo[h]);
            let wot = p.transpose_resident(&wo, dh, dm);
            let gavn = p.witness_gemm(&gattn, &wot, ns, nm, nd);
            drop((wot, wo));
            let avnt = p.transpose_resident(avn_ref, s, dh);
            let gwo = p.witness_gemm(&avnt, &gattn, nd, ns, nm);
            drop(avnt);
            let gwo_h = ScrubVec::new(p.download_base(&gwo));
            g_wo.extend_from_slice(&gwo_h);
            drop((gwo_h, gwo));
            let vt = p.transpose_resident(&kv.v, s, dh);
            let gp = p.witness_gemm(&gavn, &vt, ns, nd, ns);
            drop(vt);
            let pt = p.transpose_resident(&ph, s, s);
            let gv_h = p.witness_gemm(&pt, &gavn, ns, ns, nd);
            drop(pt);
            if chain {
                gavn_chain.push(gavn);
                gv_h_chain.push(ScrubVec::new(p.download_base(&gv_h)));
            } else {
                drop(gavn);
            }
            let gvi = gv_acc[h / group].take();
            gv_acc[h / group] = Some(acc(p, gvi, gv_h));
            let dot = ScrubVec::new(p.rowdot(&ph, &gp, s, s));
            let negb = ScrubVec::new(dot.iter().flat_map(|&x| std::iter::repeat_n(-x, s)).collect());
            if chain {
                gp_chain.push(ScrubVec::new(p.download_base(&gp)));
                dsm_chain.push(dot);
            } else {
                drop(dot);
            }
            let negd = ScrubDr(p.upload_base(&negb));
            drop(negb);
            let shifted = p.add_resident(&gp, &negd);
            drop((gp, negd));
            let gsr = p.hadamard_resident(&ph, &shifted);
            drop(shifted);
            if chain {
                ph_chain.push(ph);
            } else {
                drop(ph);
            }
            let gsc = p.affine_resident(&gsr, ac.c_scale, &zeros_ss);
            drop(gsr);
            let gqr = p.witness_gemm(&gsc, &kv.k, ns, ns, nd);
            if chain {
                gsc_chain.push(ScrubVec::new(p.download_base(&gsc)));
                gqr_chain.push(ScrubVec::new(p.download_base(&gqr)));
            }
            let gsct = p.transpose_resident(&gsc, s, s);
            let gk_h = p.witness_gemm(&gsct, &hc.q, ns, ns, nd);
            drop((gsc, gsct));
            if chain {
                gk_h_chain.push(ScrubVec::new(p.download_base(&gk_h)));
            }
            let gki = gk_acc[h / group].take();
            gk_acc[h / group] = Some(acc(p, gki, gk_h));
            let gqp = rope_vjp_dev(p, &rope_c, &rope_s, &gqr, s, dh);
            drop(gqr);
            let gwq = p.witness_gemm(&n1t, &gqp, nm, ns, nd);
            let gwq_h = ScrubVec::new(p.download_base(&gwq));
            g_wq.extend_from_slice(&gwq_h);
            drop((gwq_h, gwq));
            let wq = p.upload_base(&w.wq[h]);
            let wqt = p.transpose_resident(&wq, dm, dh);
            let leg = p.witness_gemm(&gqp, &wqt, ns, nd, nm);
            drop((wqt, wq));
            if chain {
                let lg_h = ScrubVec::new(p.download_base(&leg));
                leg_q_chain.push(p.upload_base(&lg_h));
                drop(lg_h);
            }
            gn1 = Some(acc(p, gn1.take(), leg));
            gq_pre.push(gqp);
            avn_v.push(avn);
        }
        let (mut g_wk, mut g_wv) = (ScrubVec::with_capacity(nkv * dm * dh), ScrubVec::with_capacity(nkv * dm * dh));
        let (mut gk_pre, mut gv_l) = (Vec::with_capacity(nkv), Vec::with_capacity(nkv));
        for j in 0..nkv {
            let gk_r = gk_acc[j].take().ok_or_else(|| err(format!("layer {l}: kv group {j} has no query head")))?;
            let gv = gv_acc[j].take().ok_or_else(|| err(format!("layer {l}: kv group {j} has no query head")))?;
            if chain {
                gk_r_chain.push(ScrubVec::new(p.download_base(&gk_r)));
            }
            let gkp = rope_vjp_dev(p, &rope_c, &rope_s, &gk_r, s, dh);
            drop(gk_r);
            let gwk = p.witness_gemm(&n1t, &gkp, nm, ns, nd);
            let gwv = p.witness_gemm(&n1t, &gv, nm, ns, nd);
            let gwk_h = ScrubVec::new(p.download_base(&gwk));
            let gwv_h = ScrubVec::new(p.download_base(&gwv));
            g_wk.extend_from_slice(&gwk_h);
            g_wv.extend_from_slice(&gwv_h);
            drop((gwk_h, gwv_h, gwk, gwv));
            for (is_k, src, buf) in [(true, &w.wk[j], &gkp), (false, &w.wv[j], &gv)] {
                let wt = p.upload_base(src);
                let wtt = p.transpose_resident(&wt, dm, dh);
                let leg = p.witness_gemm(buf, &wtt, ns, nd, nm);
                drop((wtt, wt));
                if chain {
                    let lg_h = ScrubVec::new(p.download_base(&leg));
                    if is_k {
                        leg_k_chain.push(p.upload_base(&lg_h));
                    } else {
                        leg_v_chain.push(p.upload_base(&lg_h));
                    }
                    drop(lg_h);
                }
                gn1 = Some(acc(p, gn1.take(), leg));
            }
            gk_pre.push(gkp);
            gv_l.push(gv);
        }
        drop(n1t);
        let gn1 = gn1.ok_or_else(|| err(format!("layer {l}: no attention leg")))?;
        named.push((format!("g_wo_{l}"), g_wo));
        named.push((format!("g_wq_{l}"), g_wq));
        named.push((format!("g_wk_{l}"), g_wk));
        named.push((format!("g_wv_{l}"), g_wv));
        let x_f = forged_at(p, "x", l, &cap.x);
        let x_in = x_f.as_ref().unwrap_or(&cap.x);
        let dot_attn = ScrubVec::new(p.rowdot(&gn1, x_in, s, dm));
        if chain {
            let (u, k) = rowscale_mantissa(&hi.attn_r[l])?;
            layer_rs[2 * l] = Some((u, ScrubVec::new(dot_attn.to_vec()), k));
        }
        named.push((format!("drms_dot_{}", 2 * l), dot_attn));
        named.push((format!("g_attn_norm_{l}"), ScrubVec::new(col_dot(p, &ac.n1_wide, &gn1, s, dm))));
        let gxa = p.drmsnorm_resident(&gn1, x_in, &hi.attn_r[l], &coef(&hi.attn_r[l]), s, dm);
        gx = p.add_resident(&gattn, &gxa);
        drop(gxa);

        if chain {
            // Stage layer `l`'s `BwdCol` columns for Layer Oracle-1 packing in `skel::full`.
            let idx_dev = bwd_dsilu_dev(
                p,
                &mw.gate,
                dsilu_idx_tab.as_ref().expect("idx tab"),
                mw.gate_frac,
                mw.gate_shift(),
                ocp,
            );
            let idx_h = ScrubVec::new(p.download_base(&idx_dev));
            drop(idx_dev);
            let mut mult = ScrubVec::new(vec![B::zero(); 256]);
            for &ix in idx_h.iter() {
                let bi = (canon(ix) as usize) & 0xFF;
                mult[bi] += B::one();
            }
            let mut cols: Vec<(BwdCol, ScrubVec<B>)> = vec![
                (BwdCol::BwdGradAttn, ScrubVec::new(p.download_base(&gattn))),
                (BwdCol::BwdSilu, ScrubVec::new(p.download_base(&mw.silu))),
                (BwdCol::BwdDsiluPrime, ScrubVec::new(p.download_base(&sp))),
                (BwdCol::BwdDsiluIdx, idx_h),
                (BwdCol::BwdDsiluMult, mult),
                (BwdCol::BwdNormedPre, ScrubVec::new(p.download_base(nrm_f.as_ref().unwrap_or(&mw.normed)))),
                (BwdCol::BwdN1Pre, ScrubVec::new(p.download_base(&ac.n1_wide))),
                (BwdCol::BwdGradOut, ScrubVec::new(p.download_base(&gout))),
                (BwdCol::View(View::X), ScrubVec::new(p.download_base(x_in))),
                (BwdCol::View(View::XMid), ScrubVec::new(p.download_base(&mw.xc))),
                (BwdCol::View(View::HOp), ScrubVec::new(p.download_base(hop_f.as_ref().unwrap_or(&mw.h_op)))),
                (BwdCol::View(View::Up), ScrubVec::new(p.download_base(up_in))),
            ];
            for h in 0..nq {
                cols.push((BwdCol::View(View::P(h as u32)), ScrubVec::new(p.download_base(&ph_chain[h]))));
            }
            for h in 0..nq {
                let oh_ref = avn_v[h].as_ref().unwrap_or(&ac.heads[h].av_norm);
                cols.push((BwdCol::View(View::Oh(h as u32)), ScrubVec::new(p.download_base(oh_ref))));
            }
            for h in 0..nq {
                cols.push((BwdCol::View(View::Q(h as u32)), ScrubVec::new(p.download_base(&ac.heads[h].q))));
            }
            for j in 0..nkv {
                cols.push((BwdCol::View(View::K(j as u32)), ScrubVec::new(p.download_base(&ac.kv[j].k))));
                cols.push((BwdCol::View(View::V(j as u32)), ScrubVec::new(p.download_base(&ac.kv[j].v))));
            }
            for (h, dsm) in dsm_chain.iter().enumerate() {
                cols.push((BwdCol::Dsm(h as u32), ScrubVec::new(dsm.to_vec())));
            }
            drop(ph_chain);
            if l == 0 {
                cols.push((BwdCol::BwdGradX0, ScrubVec::new(p.download_base(&gx))));
            }
            let expected_cols = bwd_cols(l as u32);
            if cols.len() != expected_cols.len() {
                return Err(err(format!("layer {l}: staged {} BwdCol cols, expected {}", cols.len(), expected_cols.len())));
            }
            layer_bwd_cols.insert(l as u32, cols);
        }

        let chain_g = if chain {
            Some(LayerChainGrads {
                gh,
                gs,
                sp,
                gn_a,
                gn_b,
                gavn: gavn_chain,
                leg_q: leg_q_chain,
                leg_k: leg_k_chain,
                leg_v: leg_v_chain,
                gv_h: gv_h_chain,
                gk_h: gk_h_chain,
                gp_h: gp_chain,
                gsc_h: gsc_chain,
                gqr_h: gqr_chain,
                dsm_h: dsm_chain,
                gk_r: gk_r_chain,
            })
        } else {
            drop((gh, gs, sp, gn_a, gn_b));
            None
        };
        layers[l] = Some(LayerGrads { gout, ga, gb, gn, gattn, gq_pre, avn: avn_v, gk_pre, gv: gv_l, gn1, chain: chain_g });
    }
    drop(dsilu_idx_tab);

    // Tied embedding: scatter of grad_x0 plus dU.
    let scat = scatter_add_resident(p, &ids_dev, &gx, s, v, dm);
    let gemb = p.add_resident(&scat, &du);
    drop((scat, du));
    named.push(("g_embedding".into(), ScrubVec::new(p.download_base(&gemb))));
    drop(gemb);

    for (n, x) in &named {
        let want = if chain {
            lay.slot(n, ORACLE_BOUNDARY).map(|sl| 1usize << sl.log_size)
        } else {
            ds_slot_log(&g, n).map(|lg| 1usize << lg)
        };
        if want != Some(x.len()) {
            return Err(err(format!("slot {n}: {} cells, the layout owes {want:?}", x.len())));
        }
    }
    let layers: Vec<LayerGrads> = layers.into_iter().map(|x| x.ok_or_else(|| err("a layer has no gradients"))).collect::<Result<_, _>>()?;
    let refs: Vec<(&str, &[B])> = named.iter().map(|(n, x)| (n.as_str(), &x[..])).collect();
    let mut out = boundary_extra(lay, &refs)?;
    drop(refs);
    if let Some(r) = b3_region {
        out.extend(r);
        out.sort_by_key(|x| x.0);
    }
    let n_slots = named.len();
    let slots = if selfcheck_on() {
        Some(named)
    } else {
        drop(named);
        None
    };
    let chain_head = if chain {
        CHAIN_LAYER_COLS.with(|c| {
            *c.borrow_mut() = Some(ChainColsState {
                g, msc_base: lay.msc_base(), cols: layer_bwd_cols, forward_operands, normed_mirrors, gate_codes: BTreeMap::new(),
            });
        });
        let grad_x: Vec<Dr> = grad_x_devs.into_iter().map(|x| x.ok_or_else(|| err("missing grad_x"))).collect::<Result<_, _>>()?;
        let (mut layer_u, mut layer_dot, mut layer_k) = (Vec::with_capacity(2 * nl), Vec::with_capacity(2 * nl), Vec::with_capacity(2 * nl));
        for (v, x) in layer_rs.into_iter().enumerate() {
            let (u, dot, k) = x.ok_or_else(|| err(format!("no row scale of norm {v}")))?;
            layer_u.push(u);
            layer_dot.push(dot);
            layer_k.push(k);
        }
        Some(ChainHeadState {
            ce_probs: probs_opt.take().expect("ce_probs"),
            tgt,
            denom: denom_chain.take().expect("denom"),
            final_rf: ScrubVec::new(hi.final_rf.to_vec()),
            final_rf_frac: hi.final_rf_frac,
            drms_dot_top: drms_dot_top_chain.expect("dot"),
            grad_x,
            layer_u,
            layer_dot,
            layer_k,
        })
    } else {
        None
    };
    let st = BwdState { layers, gnf, dlogits, e: e_dev, gx0: gx, ids: fv.ids.to_vec(), slots, chain: chain_head };
    STATE.with(|c| *c.borrow_mut() = Some(st));
    eprintln!("[BWD] witness: {n_slots} oracle-6 slots (chain={chain}) in {:.3} s", t0.elapsed().as_secs_f64());
    Ok(out)
}

/// Zero the host copies of the field weights the backward read.
pub fn scrub_field_weights(fw: &mut [LayerFieldWeights]) {
    for w in fw.iter_mut() {
        for h in w.wq.iter_mut().chain(w.wo.iter_mut()).chain(w.wk.iter_mut()).chain(w.wv.iter_mut()) {
            scrub_plain(h);
        }
        for m in [&mut w.gate, &mut w.up, &mut w.down] {
            scrub_plain(m);
        }
    }
}

/// The public plan of 1 D-s unit: its round blocks (absolute oracle-6 cells),
/// the split pad (scatter and `dU`) and 1 home scalar group per masked final.
struct UnitPlan {
    spec: DsSpec,
    k: usize,
    degs: Vec<usize>,
    ts: Vec<usize>,
    cells: Vec<u64>,
    split: Option<u64>,
    atoms: Vec<u64>,
}

fn sched_dims(g: &PeGeo) -> SchedDims {
    SchedDims {
        layers: g.layers,
        n_q_heads: 1 << g.q_heads_log,
        n_kv_heads: 1 << g.kv_heads_log,
        nm: g.n_model,
        nd: g.n_head_dim,
        nf: g.n_ff,
        nvocab: g.n_vocab,
    }
}

/// Shape-aware O_end MSC geometry matching `V4Verifier::ds_geo()` for any Nano `L` and `PeOptsEx`.
fn head_geo_for_opts(g: &PeGeo, msc_base: u64, opts: impl Into<PeOptsEx>) -> Result<HeadGeo, String> {
    let ks = schedule_ks_dims(&sched_dims(g), true).map_err(err)?;
    let round0: u64 = ks.iter().map(|&k| k as u64).sum();
    let cells = boundary_slot_table_opts(g.seq, g.layers, opts)
        .and_then(|t| t.into_iter().find(|x| x.name == "msc"))
        .map(|m| 1u64 << m.log_size)
        .ok_or_else(|| err(format!("no msc slot for PE(1, {}, {})", g.seq, g.layers)))?;
    Ok(HeadGeo { base: msc_base, cells, round0 })
}

/// Shape-aware O_end MSC geometry matching `V4Verifier::ds_geo()` for Stage A `M1_BWD`.
fn head_geo_for(g: &PeGeo, msc_base: u64) -> Result<HeadGeo, String> {
    head_geo_for_opts(g, msc_base, PeOpts::M1_BWD)
}

/// Scalar group 0 is the split pad (the verifier's first `alloc_scalar`); the
/// atoms of the masked finals take groups 1, 2, .. in schedule order.
fn plan(g: &PeGeo, msc_base: u64) -> Result<(HeadGeo, Vec<UnitPlan>, u64), String> {
    let geo = head_geo_for(g, msc_base)?;
    let mut fr = DsFrames::new(&geo, NANO_HEAD_ROUNDS).map_err(err)?;
    let mut q = 1u64;
    let mut pad = None;
    let mut out = Vec::new();
    for spec in ds_schedule(g, true) {
        let (k, base, nf) = spec.kind.rounds(g);
        let (degs, ts) = ds_degs(k, base, nf);
        let cells = fr.alloc_blocks(&degs).map_err(err)?;
        let split = match spec.kind {
            DsKind::Scatter => {
                let c = fr.alloc_scalar(2).map_err(err)?;
                pad = Some(c);
                pad
            }
            DsKind::HeadDu => Some(pad.ok_or_else(|| err("dU before the scatter leg"))?),
            _ => None,
        };
        let atoms = (q..q + nf as u64).collect();
        q += nf as u64;
        out.push(UnitPlan { spec, k, degs, ts, cells, split, atoms });
    }
    if q > NANO_BWD_SCAL_GROUPS {
        return Err(err(format!("{q} scalar groups, the region holds {NANO_BWD_SCAL_GROUPS}")));
    }
    if pad != Some(geo.bwd_scal_cell(NANO_HEAD_ROUNDS, 0, 0).map_err(err)?) {
        return Err(err("the split pad is not scalar group 0"));
    }
    Ok((geo, out, q))
}

fn mask_words(degs: &[usize]) -> usize {
    3 * degs.iter().map(|d| d + 1).sum::<usize>()
}

/// The home scalar of backward group `q` (3 words; never 0 or 1).
fn scalar_m(seed: &crate::c2p_gpu::GpuSeed, q: u64) -> Result<(ScrubVal<E>, HostSecret), String> {
    let w = HostSecret::new(seed.msc_masks_in(SPACE_DS_SCALARS, q as u32, 0, 3).map_err(|e| err(format!("scalar masks: {e:?}")))?);
    if w.len() != 3 {
        return Err(err("scalar masks: 3 words wanted"));
    }
    let m = ScrubVal::new(scalar_from_words::<E>(&[w[0], w[1], w[2]]));
    check_secret_mask_nontrivial(m.get(), "bwd_ds.scalar")?;
    Ok((m, w))
}

/// The D-s mask book in the O_end MSC slot `cells` (the whole slot, from cell
/// `msc_base`). Refused by name: a slot of another size, a cell already set.
pub fn fill_mask_cells(cells: &mut [u64], seq: u32, layers: u32, msc_base: u64) -> Result<(), String> {
    let g = nano_geo(seq, layers)?;
    let (geo, units, n_groups) = plan(&g, msc_base)?;
    if cells.len() as u64 != geo.cells {
        return Err(err(format!("the MSC slot buffer has {} cells, the geometry {}", cells.len(), geo.cells)));
    }
    let put = |cells: &mut [u64], at: u64, w: u64| -> Result<(), String> {
        let c = at.checked_sub(msc_base).and_then(|i| cells.get_mut(i as usize)).ok_or_else(|| err(format!("cell {at} outside the MSC slot")))?;
        if *c != 0 {
            return Err(err(format!("mask cell {at} is already set")));
        }
        *c = w;
        Ok(())
    };
    let seed = crate::skel::attempt::seed()?;
    for (u, up) in units.iter().enumerate() {
        let nw = mask_words(&up.degs);
        let words = HostSecret::new(seed.msc_masks_in(SPACE_DS_BLOCKS, u as u32, 0, nw).map_err(|e| err(format!("block masks: {e:?}")))?);
        if words.len() != nw {
            return Err(err(format!("unit {u}: {} mask words, {nw} wanted", words.len())));
        }
        for (j, (&at, &d)) in up.cells.iter().zip(&up.degs).enumerate() {
            for e in 0..=d {
                for t in 0..3 {
                    put(cells, at + cell_in_block(d, e, t)? as u64, words[mask_counter(&up.degs, j, e, t)? as usize])?;
                }
            }
        }
    }
    crate::skel::mask_audit::scalar_groups_expected(n_groups);
    for q in 0..n_groups {
        let (_m, w) = scalar_m(seed, q)?;
        let at = geo.bwd_scal_cell(NANO_HEAD_ROUNDS, q, 0).map_err(err)?;
        for t in 0..3 {
            put(cells, at + t as u64, w[t])?;
        }
    }
    crate::skel::mask_audit::scalar_groups_written(n_groups);
    Ok(())
}

enum Ops {
    Two { f: De, g: De, open: bool },
    Three { eq: De, a: De, b: De },
}

fn layer_refs<'a>(fv: &'a FwdView<'_>, st: &'a BwdState, l: usize) -> Result<(&'a LayerCapture, &'a LayerGrads), String> {
    let cap = fv.caps.get(l).ok_or_else(|| err(format!("no capture of layer {l}")))?;
    let gr = st.layers.get(l).ok_or_else(|| err(format!("no gradients of layer {l}")))?;
    Ok((cap, gr))
}

fn operands(p: &mut GpuPipeline, st: &BwdState, fv: &FwdView<'_>, spec: &DsSpec, rho: &[E]) -> Result<Ops, String> {
    operands_ex(p, st, fv, spec, rho, false)
}

fn operands_ex(p: &mut GpuPipeline, st: &BwdState, fv: &FwdView<'_>, spec: &DsSpec, rho: &[E], chain: bool) -> Result<Ops, String> {
    let d = fv.dims;
    let (ns, nm, nf, nd, nv) = (d.n_s_vars, d.n_model_vars, d.n_ff_vars, d.n_dim_vars, d.n_vocab_vars);
    let (s, dm, df, dh, v) = (1usize << ns, 1usize << nm, 1usize << nf, 1usize << nd, 1usize << nv);
    Ok(match spec.kind {
        DsKind::Wgrad(_) => {
            let l = spec.layer.ok_or_else(|| err(format!("{}: no layer", spec.name())))? as usize;
            let (cap, gr) = layer_refs(fv, st, l)?;
            let h = spec.head.0 as usize;
            let name = spec.slot.strip_prefix("g_").and_then(|x| x.rsplit_once('_')).map(|x| x.0).unwrap_or("");
            let ac = &cap.attn_cap;
            let hop_f = if name == "down" { forged_at(p, "hop", l, &cap.mlp.h_op) } else { None };
            let nrm_f = if chain && matches!(name, "gate" | "up") { forged_at(p, "normed_pre", l, &cap.mlp.normed) } else { None };
            let (a, a_cols, gm, g_cols): (&Dr, usize, &Dr, usize) = match name {
                "down" => (hop_f.as_ref().unwrap_or(&cap.mlp.h_op), df, &gr.gout, dm),
                "gate" => (if chain { nrm_f.as_ref().unwrap_or(&cap.mlp.normed) } else { cap.mlp.gemm_operand() }, dm, &gr.ga, df),
                "up" => (if chain { nrm_f.as_ref().unwrap_or(&cap.mlp.normed) } else { cap.mlp.gemm_operand() }, dm, &gr.gb, df),
                "wo" => (gr.avn.get(h).and_then(|x| x.as_ref()).unwrap_or(&ac.heads[h].av_norm), dh, &gr.gattn, dm),
                "wq" => (if chain { &ac.n1_wide } else { &ac.n1_op }, dm, &gr.gq_pre[h], dh),
                "wk" => (if chain { &ac.n1_wide } else { &ac.n1_op }, dm, &gr.gk_pre[h], dh),
                "wv" => (if chain { &ac.n1_wide } else { &ac.n1_op }, dm, &gr.gv[h], dh),
                _ => return Err(err(format!("{}: no wgrad operands", spec.name()))),
            };
            let lo = g_cols.trailing_zeros() as usize;
            if rho.len() != lo + a_cols.trailing_zeros() as usize || a.len() != s * a_cols || gm.len() != s * g_cols {
                return Err(err(format!("{}: operand shape off the sub-slot", spec.name())));
            }
            let f = p.restrict_dev_point(a, &rho[lo..], s, a_cols, false);
            let g = p.restrict_dev_point(gm, &rho[..lo], s, g_cols, false);
            Ops::Two { f, g, open: true }
        }
        DsKind::Gain => {
            let nrm_f = match spec.layer {
                Some(l) if chain && spec.slot.starts_with("g_mlp_norm_") => {
                    forged_at(p, "normed_pre", l as usize, &layer_refs(fv, st, l as usize)?.0.mlp.normed)
                }
                _ => None,
            };
            let (n, gy): (&Dr, &Dr) = match spec.layer {
                None => (fv.normed, &st.gnf),
                Some(l) => {
                    let (cap, gr) = layer_refs(fv, st, l as usize)?;
                    if spec.slot.starts_with("g_mlp_norm_") {
                        (nrm_f.as_ref().unwrap_or(&cap.mlp.normed), &gr.gn)
                    } else {
                        (&cap.attn_cap.n1_wide, &gr.gn1)
                    }
                }
            };
            let eqc = eq_tab(rho);
            let eq3: Vec<E> = (0..s * dm).map(|i| eqc[i % dm]).collect();
            let eq = p.upload_ext(&eq3);
            if chain {
                // Stage B.2 `bwd_graph`: atom 0 = grad_normed, atom 1 = normed_pre / normed_final.
                Ops::Three { eq, a: p.lift_ext_resident(gy), b: p.lift_ext_resident(n) }
            } else {
                Ops::Three { eq, a: p.lift_ext_resident(n), b: p.lift_ext_resident(gy) }
            }
        }
        DsKind::Dot { avg } => {
            let i: usize = spec.slot.strip_prefix("drms_dot_").and_then(|x| x.parse().ok()).ok_or_else(|| err(format!("{}: no index", spec.name())))?;
            let x_f: Option<Dr>;
            let (gn, x): (&Dr, &Dr) = if i == 2 * d.n_layers {
                (&st.gnf, if chain { fv.normed } else { fv.x_final })
            } else if i % 2 == 1 {
                let (cap, gr) = layer_refs(fv, st, (i - 1) / 2)?;
                (&gr.gn, &cap.mlp.xc)
            } else {
                let (cap, gr) = layer_refs(fv, st, i / 2)?;
                x_f = if chain { forged_at(p, "x", i / 2, &cap.x) } else { None };
                (&gr.gn1, x_f.as_ref().unwrap_or(&cap.x))
            };
            let sc = if avg { lift(inv_pow2(nm)?) } else { E::one() };
            let eqs = eq_tab(rho);
            let eq3: Vec<E> = (0..s * dm).map(|i| sc * eqs[i / dm]).collect();
            let eq = p.upload_ext(&eq3);
            Ops::Three { eq, a: p.lift_ext_resident(gn), b: p.lift_ext_resident(x) }
        }
        DsKind::CeDenom => {
            let f = p.restrict_dev_point(&st.e, rho, s, v, true);
            let g = p.upload_ext(&vec![E::one(); v]);
            Ops::Two { f, g, open: false }
        }
        DsKind::Tgt => {
            let (rv, rs) = rho.split_at(nv);
            let eqv = eq_tab(rv);
            let f = ScrubVec::new(st.ids.iter().map(|&t| eqv[t]).collect());
            let g: Vec<E> = (0..s)
                .map(|y| bwd_head::tgt_kernel(&LossMask::Full, rs, &bits(y, ns)).ok_or_else(|| err("target kernel arity")))
                .collect::<Result<_, _>>()?;
            Ops::Two { f: p.upload_ext(&f), g: p.upload_ext(&g), open: false }
        }
        DsKind::Scatter => {
            let (rd, rv) = rho.split_at(nm);
            let eqv = eq_tab(rv);
            let f_host = ScrubVec::new(st.ids.iter().map(|&t| eqv[t]).collect());
            let f = p.upload_ext(&f_host);
            drop(f_host);
            let g = p.restrict_dev_point(&st.gx0, rd, s, dm, false);
            Ops::Two { f, g, open: true }
        }
        DsKind::HeadDu => {
            if chain {
                // Stage B.2 `bwd_graph`: atom 0 = dlogits ([r_v || r_s]), atom 1 = normed_final ([r_d || r_s]).
                let f = p.restrict_dev_point(&st.dlogits, &rho[nm..], s, v, false);
                let g = p.restrict_dev_point(fv.normed, &rho[..nm], s, dm, false);
                Ops::Two { f, g, open: true }
            } else {
                let f = p.restrict_dev_point(fv.normed, &rho[..nm], s, dm, false);
                let g = p.restrict_dev_point(&st.dlogits, &rho[nm..], s, v, false);
                Ops::Two { f, g, open: true }
            }
        }
    })
}

/// `phi(point, finals)` of the verifier's D-s closing.
fn phi_of(kind: DsKind, rho: &[E], nm: usize, nv: usize, p: &[E], f: &[E]) -> Result<E, String> {
    let eq = bwd_head::eq_mle;
    Ok(match kind {
        DsKind::Wgrad(_) | DsKind::Scatter | DsKind::HeadDu => f[0] * f[1],
        DsKind::Gain => eq(rho, &p[..nm]) * f[0] * f[1],
        DsKind::Dot { avg: true } => {
            let half = lift(B::from(2u64).inverse().ok_or_else(|| err("1/2"))?);
            let at: Vec<E> = std::iter::repeat_n(half, nm).chain(rho.iter().copied()).collect();
            eq(&at, p) * f[0] * f[1]
        }
        DsKind::Dot { avg: false } => eq(rho, &p[nm..]) * f[0] * f[1],
        DsKind::CeDenom => f[0],
        DsKind::Tgt => bwd_head::tgt_kernel(&LossMask::Full, &rho[nv..], p).ok_or_else(|| err("target kernel arity"))? * f[0],
    })
}

/// Host sum of the operands (self-check only): `sum f g` or `sum eq a b`.
fn host_sum(p: &mut GpuPipeline, ops: &Ops) -> E {
    match ops {
        Ops::Two { f, g, .. } => p.product_sum(f, g),
        Ops::Three { eq, a, b } => {
            let (x, y, z) = (p.download_ext(eq), ScrubVec::new(p.download_ext(a)), ScrubVec::new(p.download_ext(b)));
            x.iter().zip(y.iter()).zip(z.iter()).fold(E::zero(), |s, ((&x, &y), &z)| s + x * y * z)
        }
    }
}

fn slot_mle(slots: &[(String, ScrubVec<B>)], name: &str, head: (u32, u32), rho: &[E]) -> Option<E> {
    let data = &slots.iter().find(|x| x.0 == name)?.1;
    let n = 1usize << rho.len();
    let at = head.0 as usize * n;
    let part = data.get(at..at + n)?;
    Some(eq_tab(rho).iter().zip(part).fold(E::zero(), |s, (&e, &x)| s + e * lift(x)))
}

thread_local! {
    static SELF_FAILS: RefCell<usize> = const { RefCell::new(0) };
}

/// Self-check only: a closing claim against the committed oracle-6 cells.
/// `slot`, `pad`: the expected slot-term and split-pad parts of the sum.
fn lin_residual(u: usize, name: &str, lc: &LinClaim<E>, slot: (u64, E), pad: Option<(u64, E)>) {
    let (mut blocks, mut s_got, mut p_got) = (E::zero(), E::zero(), E::zero());
    for t in &lc.terms {
        let n = 1usize << t.log_size;
        let Some(c) = crate::skel::v4::end::boundary_cells(t.offset, n).map(ScrubVec::new) else {
            eprintln!("[BWD] LINCHECK unit {u} {name}: no committed oracle 6");
            return;
        };
        let y = t.coef * eq_tab(&t.point).iter().zip(c.iter()).fold(E::zero(), |s, (&e, &x)| s + e * lift(x));
        if t.offset == slot.0 && t.log_size > 2 {
            s_got += y;
        } else if pad.is_some_and(|p| p.0 == t.offset && t.log_size == 2) {
            p_got += y;
        } else {
            blocks += y;
        }
    }
    if blocks + s_got + p_got != lc.value {
        SELF_FAILS.with(|x| *x.borrow_mut() += 1);
        let p_want = pad.map_or(E::zero(), |p| p.1);
        eprintln!(
            "[BWD] LINCHECK FAIL unit {u} {name}: slot ok {}, pad ok {}, blocks = value - slot - pad {}",
            s_got == slot.1,
            p_got == p_want,
            blocks == lc.value - slot.1 - p_want
        );
    }
}

/// The 142 masked D-s units on `t` after the last P2 (statement absorbed
/// first); sets the backward section bytes and hands the closings to `O_end`.
pub fn prove_section(p: &mut GpuPipeline, t: &mut Transcript, fv: &FwdView<'_>) -> Result<(), String> {
    let t0 = Instant::now();
    SELF_FAILS.with(|x| *x.borrow_mut() = 0);
    let lay = crate::skel::v4::end::layout().ok_or_else(|| err("no proof-end layout"))?;
    if !lay.bwd || !lay.gains {
        return Err(err("the layout has no backward or gain slots"));
    }
    let g = nano_geo(lay.seq, lay.layers)?;
    check_dims(&g, &fv.dims)?;
    let st = STATE.with(|c| c.borrow_mut().take()).ok_or_else(|| err("no backward witness (the commit block did not run it)"))?;
    let (_, units, _) = plan(&g, lay.msc_base())?;
    let (nm, nv) = (fv.dims.n_model_vars, fv.dims.n_vocab_vars);
    let ce_scale = bwd_head::ce_scale(&LossMask::Full, lay.seq).map_err(|r| err(r.why))?;
    let mut payload = M1BwdPayload { loss_mask: LossMask::Full, ce_scale, ds_scales: DsScales::default(), units: Vec::new(), adamw_mr_next: None };
    absorb_bwd_statement(t, &payload);
    let digest = payload.statement_digest();
    let seed = crate::skel::attempt::seed()?;
    let check = st.slots.is_some();
    let mut wire = Vec::with_capacity(units.len());
    let mut lins: Vec<LinClaim<E>> = Vec::with_capacity(units.len());
    let mut split: Option<(Vec<E>, E, ScrubVal<E>)> = None;
    for (u, up) in units.iter().enumerate() {
        let spec = &up.spec;
        let slot = lay.slot(&spec.slot, ORACLE_BOUNDARY).ok_or_else(|| err(format!("no slot {}", spec.slot)))?;
        let (offset, log) = sub_slot(slot.offset, slot.log_size, spec.head).ok_or_else(|| err(format!("{}: head {:?}", spec.name(), spec.head)))?;
        let lg = log as usize;
        if spec.kind.point_log(&g).is_some_and(|pl| pl != log) {
            return Err(err(format!("{}: point arity off the slot", spec.name())));
        }
        let (rho, given) = match spec.kind.source() {
            PointSource::Fresh => (challenges::<E, _>(&mut TView::new(t), DS_RHO, lg), None),
            PointSource::Given => {
                let r = bwd_given_point(t, lg);
                (r.clone(), Some(r))
            }
            PointSource::Split => (split.as_ref().ok_or_else(|| err("dU before the scatter leg"))?.0.clone(), None),
        };
        let ops = operands(p, &st, fv, spec, &rho)?;
        let truth = if check || spec.kind == DsKind::Scatter { Some(ScrubVal::new(host_sum(p, &ops))) } else { None };
        let scal = spec.kind.scale_pow2(&DsScales::default(), &g);
        let mut a_scat = None;
        let claim_in = match spec.kind {
            DsKind::Scatter => {
                if up.split.is_none() {
                    return Err(err("scatter without a pad"));
                }
                let (m, _w) = scalar_m(seed, 0)?;
                let v_scat = ScrubVal::new(truth.as_ref().ok_or_else(|| err("scatter sum"))?.get());
                let a = v_scat.get() + m.get();
                absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);
                split = Some((rho.clone(), a, v_scat));
                a_scat = Some(a);
                a
            }
            DsKind::HeadDu => -split.as_ref().ok_or_else(|| err("dU before the scatter leg"))?.1,
            _ => E::zero(),
        };
        if let (Some(c), Some(slots)) = (truth.as_ref(), st.slots.as_ref()) {
            let ok = match spec.kind {
                DsKind::Scatter => true,
                DsKind::HeadDu => {
                    let vs = split.as_ref().map(|x| x.2.get()).unwrap_or_else(E::zero);
                    slot_mle(slots, &spec.slot, spec.head, &rho).is_some_and(|y| y == vs + c.get())
                }
                _ => {
                    let s2 = if scal == 0 { E::one() } else { lift(zkml_reduction::wide::pow2::<B>(scal)) };
                    slot_mle(slots, &spec.slot, spec.head, &rho).is_some_and(|y| s2 * y == c.get())
                }
            };
            if !ok {
                SELF_FAILS.with(|x| *x.borrow_mut() += 1);
                eprintln!("[BWD] SELFCHECK FAIL unit {u} {}", spec.name());
            }
        }
        let nf = up.atoms.len();
        let mut ms = ScrubVec::with_capacity(nf);
        for &q in &up.atoms {
            ms.push(scalar_m(seed, q)?.0.get());
        }
        let base_op = if matches!(ops, Ops::Three { .. }) { 1 } else { 0 };
        let nw = mask_words(&up.degs);
        let buf = seed.msc_masks_dev(SPACE_DS_BLOCKS, u as u32, 0, nw).map_err(|e| err(format!("block masks: {e:?}")))?;
        let effs = MaskEffs::Dev { buf, degs: up.degs.clone() };
        let atoms: Vec<MscAtom> = (0..nf).map(|i| MscAtom { t: up.ts[i] as u32, op: base_op + i as u32, m: ms[i] }).collect();
        drop(ms);
        let _msc_tls = MscTlsGuard;
        set_msc_input_claim(claim_in);
        set_msc_atoms_at(SITE_DS, atoms);
        let mut pre = |t: &mut Transcript, mu_t: E| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t);
        let run = match &ops {
            Ops::Two { f, g, open: false } => p.sumcheck_resident_masked_d(f, g, t, effs, &mut pre),
            Ops::Two { f, g, open: true } => p.sumcheck_resident_masked_open_d(f, g, t, effs, &mut pre),
            Ops::Three { eq, a, b } => p.sumcheck3_resident_masked_d(eq, a, b, t, effs, Sc3Open { a: true, b: true }, &mut pre),
        };
        drop(_msc_tls);
        let run = run.map_err(|e| err(format!("unit {u} {}: {e}", spec.name())))?;
        drop(ops);
        let finals = match (spec.kind.rounds(&g).2, run.a_final, run.b_final) {
            (1, None, _) => vec![run.f_final],
            (2, Some(a), Some(b)) => vec![a, b],
            (2, None, Some(b)) => vec![run.f_final, b],
            _ => return Err(err(format!("unit {u} {}: closing values not opened", spec.name()))),
        };
        if run.point.len() != up.k || run.rounds.len() != up.k {
            return Err(err(format!("unit {u} {}: {} rounds, {} owed", spec.name(), run.rounds.len(), up.k)));
        }
        absorb_ext(&mut TView::new(t), SC_FINALS, &finals);
        let phi = phi_of(spec.kind, &rho, nm, nv, &run.point, &finals)?;
        let w = ds_weight(run.eps, scal, up.k).ok_or_else(|| err(format!("{}: scale off the cached range", spec.name())))?;
        let mut extra = Vec::with_capacity(2);
        if spec.kind != DsKind::Scatter {
            extra.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size: log, point: rho.clone(), coef: -w });
        }
        if let Some(cell) = up.split {
            let wt = if spec.kind == DsKind::Scatter { w } else { -w };
            extra.push(scalar_group_term(ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell, kappa: E::one() }, wt)?);
        }
        let lc = build_ds_closing_lin_claim(ORACLE_BOUNDARY, &up.cells, &up.degs, &run.point, run.v, run.eps, phi, extra)?;
        if let Some(slots) = st.slots.as_ref() {
            let s_want = match spec.kind {
                DsKind::Scatter => (u64::MAX, E::zero()),
                _ => (offset, -w * slot_mle(slots, &spec.slot, spec.head, &rho).unwrap_or_else(E::zero)),
            };
            let (m0, _w0) = scalar_m(seed, 0)?;
            let pad = up.split.map(|c| (c, if spec.kind == DsKind::Scatter { w * m0.get() } else { -w * m0.get() }));
            lin_residual(u, &spec.name(), &lc, s_want, pad);
        }
        lins.push(lc);
        wire.push(WireDsUnit { given_point: given, a_scat, mu_t: run.mu_t, round_polys: run.rounds, finals });
    }
    drop(split);
    let fails = SELF_FAILS.with(|x| std::mem::take(&mut *x.borrow_mut()));
    if check {
        eprintln!("[BWD] SELFCHECK {} units, {fails} failed", units.len());
        if fails > 0 {
            return Err(err(format!("self-check: {fails} of {} units off their slots", units.len())));
        }
    }
    payload.units = wire;
    let bytes = payload.encode();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    eprintln!("[BWD] statement digest {hex}");
    eprintln!("[BWD] {} D-s units in {:.3} s, section {} B", payload.units.len(), t0.elapsed().as_secs_f64(), bytes.len());
    crate::skel::full::set_bwd_tail(Some(bytes));
    crate::skel::msc_route::push_bwd_lin(lins);
    drop(st);
    Ok(())
}

// =========================================================================
// Stage B.2: Chained Backward Engine (`TVBWDCH2`, `ZKML_M1_CHAIN=1`)
// =========================================================================

/// Exact 2-cell scalar home encoding (`bwd.rs::home_halves`) for a single 4-cell group.
fn home_halves_terms(oracle: u32, cell: u64, weight: E) -> Result<[LinTerm<E>; 2], String> {
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or_else(|| err("home_halves z1"))?;
    let z2 = x2 * (one + x2).inverse().ok_or_else(|| err("home_halves z2"))?;
    let w = weight * (one + x) * (one + x2);
    Ok([
        LinTerm { oracle, offset: cell, log_size: 1, point: vec![z1], coef: w * (one - z2) },
        LinTerm { oracle, offset: cell + 2, log_size: 1, point: vec![z1], coef: w * z2 },
    ])
}

/// Exact single-term scalar home read (`bwd.rs::home_term`) at `point = [z1, z2]`.
fn chain_home_term(oracle: u32, cell: u64, coef: E) -> Result<LinTerm<E>, String> {
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or_else(|| err("home_term z1"))?;
    let z2 = x2 * (one + x2).inverse().ok_or_else(|| err("home_term z2"))?;
    Ok(LinTerm {
        oracle,
        offset: cell,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * (one + x) * (one + x2),
    })
}

/// Fit `x` to length `n`: high `n` coords if longer, zeros below if shorter (exact `m1_bwd_chain::fit`).
fn chain_fit(x: &[E], n: usize) -> Vec<E> {
    if x.len() >= n {
        x[x.len() - n..].to_vec()
    } else {
        let mut v = vec![E::zero(); n - x.len()];
        v.extend_from_slice(x);
        v
    }
}

/// Evaluate a multilinear base table (`2^k` elements, LSB-first) at `point`.
fn eval_mle_base(data: &[B], point: &[E]) -> E {
    let n = 1usize << point.len();
    debug_assert_eq!(data.len(), n);
    let eq = eq_tab(point);
    par_sum(data.len().min(eq.len()), |i| eq[i].mul_by_base_prime_field(&data[i]))
}

/// Evaluate a multilinear extension table (`2^k` elements, LSB-first) at `point`.
fn eval_mle_ext(data: &[E], point: &[E]) -> E {
    let n = 1usize << point.len();
    debug_assert_eq!(data.len(), n);
    let eq = eq_tab(point);
    par_sum(data.len().min(eq.len()), |i| data[i] * eq[i])
}

/// Restrict the LOW `r_low.len()` coordinates of a `2^{nb + k}` base table to produce `2^k` ext values.
fn restrict_low_base(data: &[B], r_low: &[E]) -> ScrubVec<E> {
    let lo_n = 1usize << r_low.len();
    let hi_n = data.len() / lo_n;
    debug_assert_eq!(lo_n * hi_n, data.len());
    let eq = eq_tab(r_low);
    let row_dot = |hi: usize| -> E {
        let row = &data[hi * lo_n..(hi + 1) * lo_n];
        eq.iter().zip(row).fold(E::zero(), |s, (e, x)| s + e.mul_by_base_prime_field(x))
    };
    let mut out = ScrubVec::new(zeros(hi_n));
    if data.len() >= PAR_MIN {
        out.par_iter_mut().enumerate().with_min_len((PAR_CH / lo_n).max(1)).for_each(|(hi, o)| *o = row_dot(hi));
    } else {
        for (hi, o) in out.iter_mut().enumerate() {
            *o = row_dot(hi);
        }
    }
    out
}

/// Restrict the HIGH `r_high.len()` coordinates of a `2^{lo + hi}` base table to produce `2^{lo}` ext values.
fn restrict_high_base(data: &[B], r_high: &[E]) -> ScrubVec<E> {
    let hi_n = 1usize << r_high.len();
    let lo_n = data.len() / hi_n;
    debug_assert_eq!(lo_n * hi_n, data.len());
    let eq = eq_tab(r_high);
    // Adds rows `h0 .. h1`, columns `lo0 .. lo0 + out.len()`, into `out`.
    let add_rows = |out: &mut [E], lo0: usize, h0: usize, h1: usize| {
        for (hi, e) in eq.iter().enumerate().take(h1).skip(h0) {
            let row = &data[hi * lo_n + lo0..hi * lo_n + lo0 + out.len()];
            for (o, x) in out.iter_mut().zip(row) {
                *o += e.mul_by_base_prime_field(x);
            }
        }
    };
    if data.len() < PAR_MIN {
        let mut out = ScrubVec::new(zeros(lo_n));
        add_rows(&mut out, 0, 0, hi_n);
        return out;
    }
    if lo_n >= 4 * PAR_CH {
        let mut out = ScrubVec::new(zeros(lo_n));
        out.par_chunks_mut(PAR_CH).enumerate().for_each(|(c, o)| add_rows(o, c * PAR_CH, 0, hi_n));
        return out;
    }
    let rows = (PAR_CH / lo_n).max(1);
    (0..hi_n.div_ceil(rows))
        .into_par_iter()
        .map(|c| {
            let mut part = ScrubVec::new(zeros(lo_n));
            add_rows(&mut part, 0, c * rows, ((c + 1) * rows).min(hi_n));
            part
        })
        .reduce(
            || ScrubVec::new(zeros(lo_n)),
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        )
}

/// Home allocation record in [`ChainPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainHome {
    /// Oracle-6 scalar group: `(absolute cell, group index in DsScalars)`.
    O6 { cell: u64, group: u32 },
    /// Layer `l` Oracle-1 scalar group: `(layer, relative cell, group index in LayerScalars(l))`.
    Layer { layer: u32, rel_cell: u64, group: u32 },
}

/// Round-block allocation record for an O6 unit (D-s or Aux) in [`ChainPlan`].
#[derive(Clone, Debug)]
pub struct O6BlockPlan {
    pub space: u32,
    pub inst: u32,
    pub degs: Vec<usize>,
    pub cells: Vec<u64>,
}

/// Round-block allocation record for a Layer `l` `Port` unit in [`ChainPlan`].
#[derive(Clone, Debug)]
pub struct LayerBlockPlan {
    pub layer: u32,
    pub space: u32,
    pub inst: u32,
    pub degs: Vec<usize>,
    pub rel_cells: Vec<u64>,
}

/// Deterministic Stage B.2 mask-book plan built strictly from `(PeGeo, msc_base)`.
///
/// Mirrors `m1_bwd_chain::verify_chain`'s exact allocation order across:
/// - `142` D-s units (`DsBlocks`),
/// - `55` Aux units (`Head`, `Bridge`, `Gain`),
/// - `105` raised W-DS entries (`WdsBwd`),
/// - `8 x 67` Layer `Port` units (`LayerBlocks(l)`),
/// - O6 home scalars + split pads (`DsScalars`),
/// - Layer `l` backward home scalars (`LayerScalars(l)`, starting at `BWD_RS_BASE_GROUP`).
///
/// Every `(space, instance)` draw is checked through [`MaskAudit`] for zero collisions.
pub struct ChainPlan {
    pub g: PeGeo,
    pub msc_base: u64,
    pub o6_scal_lo: u64,
    pub o6_scal_count: u32,
    pub o6_blocks: Vec<O6BlockPlan>,
    pub ds_blocks: Vec<O6BlockPlan>,
    pub aux_blocks: BTreeMap<(String, Option<u32>), O6BlockPlan>,
    pub layer_blocks: BTreeMap<u32, Vec<LayerBlockPlan>>,
    pub layer_port_blocks: BTreeMap<(u32, String), LayerBlockPlan>,
    pub layer_scal_counts: BTreeMap<u32, u32>,
    pub scatter_pad: Option<(u64, u32)>,
    pub pads: BTreeMap<Pad, (u64, u32)>,
    pub homes: BTreeMap<Fk, ChainHome>,
    pub audit_draws: usize,
    /// `head_normed_fwd_tie`: its round blocks and its home `(cell, group)`.
    pub head_tie: (O6BlockPlan, (u64, u32)),
}

impl ChainPlan {
    /// Every scalar group of the plan: O6 homes and pads plus every layer's R-S homes.
    pub fn scalar_groups(&self) -> u64 {
        u64::from(self.o6_scal_count) + self.layer_scal_counts.values().map(|&n| u64::from(n)).sum::<u64>()
    }

    /// Build and audit the complete Stage B.2 mask-book plan for `(g, msc_base)`.
    pub fn build(g: &PeGeo, msc_base: u64) -> Result<Self, String> {
        let gr = Graph::new(g, true).map_err(|e| err(format!("chain graph: {e}")))?;
        let geo = head_geo_for_opts(g, msc_base, PeOpts::M1_BWD_CHAIN)?;
        let (o6_scal_lo, _) = geo.bwd_scal_region(NANO_HEAD_ROUNDS)?;
        let sp_ds_blk = bwd_space(BwdSpaceKind::DsBlocks)?;
        let sp_ds_scl = bwd_space(BwdSpaceKind::DsScalars)?;
        let sp_head = bwd_space(BwdSpaceKind::Head)?;
        let sp_bridge = bwd_space(BwdSpaceKind::Bridge)?;
        let sp_gain = bwd_space(BwdSpaceKind::Gain)?;
        let sp_wds = bwd_space(BwdSpaceKind::WdsBwd)?;

        struct Builder<'a> {
            gr: &'a Graph,
            o6_scal_lo: u64,
            sp_ds_scl: u32,
            sp_head: u32,
            sp_bridge: u32,
            sp_gain: u32,
            sp_wds: u32,
            o6_frames: DsFrames,
            l_frames: BTreeMap<u32, LayerBwdFrames>,
            audit: MaskAudit,
            o6_scal_next: u32,
            l_scal_next: BTreeMap<u32, u32>,
            head_inst: u32,
            bridge_inst: u32,
            gain_inst: u32,
            port_inst: BTreeMap<u32, u32>,
            o6_blocks: Vec<O6BlockPlan>,
            ds_blocks: Vec<O6BlockPlan>,
            aux_blocks: BTreeMap<(String, Option<u32>), O6BlockPlan>,
            layer_blocks: BTreeMap<u32, Vec<LayerBlockPlan>>,
            layer_port_blocks: BTreeMap<(u32, String), LayerBlockPlan>,
            scatter_pad: Option<(u64, u32)>,
            pads: BTreeMap<Pad, (u64, u32)>,
            homes: BTreeMap<Fk, ChainHome>,
        }
        impl Builder<'_> {
            fn alloc_o6_scal(&mut self, reads: u32) -> Result<(u64, u32), String> {
                let cell = self.o6_frames.alloc_scalar(reads)?;
                let grp = self.o6_scal_next;
                self.o6_scal_next += 1;
                let want_cell = self.o6_scal_lo + 4 * u64::from(grp);
                if cell != want_cell {
                    return Err(err(format!("O6 scalar group {grp}: cell {cell} != {want_cell}")));
                }
                self.audit.draw(MaskDomain::Scal, self.sp_ds_scl, grp)?;
                Ok((cell, grp))
            }
            fn alloc_pad(&mut self, pad: Pad) -> Result<(u64, u32), String> {
                if let Some(&v) = self.pads.get(&pad) {
                    return Ok(v);
                }
                let v = self.alloc_o6_scal(2)?;
                self.pads.insert(pad, v);
                Ok(v)
            }
            fn alloc_home(&mut self, f: &Fk) -> Result<(), String> {
                let rx = self.gr.rx(f).ok_or_else(|| err(format!("chain plan: {f:?} has no receiver")))?;
                let h = match rx.oracle() {
                    Orc::O6 => {
                        let (cell, group) = self.alloc_o6_scal(1)?;
                        ChainHome::O6 { cell, group }
                    }
                    Orc::Layer(l) => {
                        let rel_cell = self
                            .l_frames
                            .get_mut(&l)
                            .ok_or_else(|| err(format!("no layer {l} frames")))?
                            .alloc_scalar(1)?;
                        let idx = self.l_scal_next.get_mut(&l).ok_or_else(|| err(format!("no layer {l} scal")))?;
                        let grp = BWD_RS_BASE_GROUP + *idx;
                        *idx += 1;
                        let sp_l = bwd_space(BwdSpaceKind::LayerScalars(l))?;
                        self.audit.draw(MaskDomain::Scal, sp_l, grp)?;
                        ChainHome::Layer { layer: l, rel_cell, group: grp }
                    }
                };
                self.homes.insert(f.clone(), h);
                Ok(())
            }
            fn plan_step(&mut self, step: &Step) -> Result<(), String> {
                match step {
                    Step::Unit(u) => {
                        let degs = u.degs();
                        if u.fam == Fam::Port {
                            let l = u.layer.ok_or_else(|| err(format!("port unit {} has no layer", u.name)))?;
                            let rel_cells = self
                                .l_frames
                                .get_mut(&l)
                                .ok_or_else(|| err(format!("no layer {l} frames")))?
                                .alloc_rounds(u.k)?;
                            let sp = bwd_space(BwdSpaceKind::LayerBlocks(l))?;
                            let pi = self.port_inst.get_mut(&l).ok_or_else(|| err(format!("no layer {l} port inst")))?;
                            let inst = *pi;
                            *pi += 1;
                            self.audit.draw(MaskDomain::Sc, sp, inst)?;
                            let bp = LayerBlockPlan { layer: l, space: sp, inst, degs, rel_cells };
                            self.layer_blocks.entry(l).or_default().push(bp.clone());
                            self.layer_port_blocks.insert((l, u.name.clone()), bp);
                        } else {
                            let cells = self.o6_frames.alloc_blocks(&degs)?;
                            let (sp, inst) = if u.gamma.is_some() {
                                let id = self.gain_inst;
                                self.gain_inst += 1;
                                (self.sp_gain, id)
                            } else if u.name.starts_with("eval_bridge_") {
                                let id = self.bridge_inst;
                                self.bridge_inst += 1;
                                (self.sp_bridge, id)
                            } else {
                                let id = self.head_inst;
                                self.head_inst += 1;
                                (self.sp_head, id)
                            };
                            self.audit.draw(MaskDomain::Sc, sp, inst)?;
                            let bp = O6BlockPlan { space: sp, inst, degs, cells };
                            self.o6_blocks.push(bp.clone());
                            self.aux_blocks.insert((u.name.clone(), u.layer), bp);
                        }
                        match &u.start {
                            Start::SplitIn { pad, .. } | Start::SplitFresh { pad, .. } | Start::SplitTwin { pad, .. } => {
                                let _ = self.alloc_pad(*pad)?;
                            }
                            _ => {}
                        }
                        for atom in 0..u.nf {
                            self.alloc_home(&u.key(atom))?;
                        }
                    }
                    Step::Wds(w) => {
                        if let WIn::Pad(_, pad) = &w.input {
                            let _ = self.alloc_pad(*pad)?;
                        }
                        self.audit.draw(MaskDomain::Sc, self.sp_wds, w.entry.prf_inst)?;
                        self.alloc_home(&w.key())?;
                    }
                }
                Ok(())
            }
        }

        let mut b = Builder {
            gr: &gr,
            o6_scal_lo,
            sp_ds_scl,
            sp_head,
            sp_bridge,
            sp_gain,
            sp_wds,
            o6_frames: DsFrames::new(&geo, NANO_HEAD_ROUNDS)?,
            l_frames: (0..g.layers).map(|l| (l, LayerBwdFrames::default())).collect(),
            audit: MaskAudit::default(),
            o6_scal_next: 0,
            l_scal_next: (0..g.layers).map(|l| (l, 0u32)).collect(),
            head_inst: 0,
            bridge_inst: 0,
            gain_inst: 0,
            port_inst: (0..g.layers).map(|l| (l, 0u32)).collect(),
            o6_blocks: Vec::new(),
            ds_blocks: Vec::new(),
            aux_blocks: BTreeMap::new(),
            layer_blocks: (0..g.layers).map(|l| (l, Vec::new())).collect(),
            layer_port_blocks: BTreeMap::new(),
            scatter_pad: None,
            pads: BTreeMap::new(),
            homes: BTreeMap::new(),
        };

        // 1. 142 D-s units (`ds_schedule` order, matching `m1_bwd_chain::Eng::ds_units`).
        for (i, spec) in ds_schedule(g, true).iter().enumerate() {
            let (k, base, nf) = spec.kind.rounds(g);
            let (degs, _) = ds_degs(k, base, nf);
            let cells = b.o6_frames.alloc_blocks(&degs)?;
            let inst = i as u32;
            b.audit.draw(MaskDomain::Sc, sp_ds_blk, inst)?;
            let bp = O6BlockPlan { space: sp_ds_blk, inst, degs, cells };
            b.o6_blocks.push(bp.clone());
            b.ds_blocks.push(bp);
            if spec.kind == DsKind::Scatter {
                b.scatter_pad = Some(b.alloc_o6_scal(2)?);
            }
            let name = spec.name();
            for (atom, layer) in spec.final_layers().into_iter().enumerate() {
                b.alloc_home(&fk(Fam::Ds, name.clone(), atom, layer))?;
            }
        }
        // 2. Head steps (`9` Aux + `unembed_t` raised W-DS).
        for step in &gr.head {
            b.plan_step(step)?;
        }
        // 3. Head direct claims (`Pad::Diff` allocated on `HeadClaim::DiffSplit`).
        for hc in &gr.head_claims {
            match hc {
                HeadClaim::Bind { pad, .. } | HeadClaim::DiffSplit { pad, .. } | HeadClaim::ProbsSplit { pad, .. } => {
                    let _ = b.alloc_pad(*pad)?;
                }
                HeadClaim::Open { .. } => {}
            }
        }
        // 4. Bridges (`15` EvalBridge Aux units).
        for step in &gr.bridges {
            b.plan_step(step)?;
        }
        // 5. Layers `L-1 .. 0` (`67` Port + `4` Gain Aux + `13` raised W-DS per layer).
        for (_, steps, _) in &gr.layers {
            for step in steps {
                b.plan_step(step)?;
            }
        }
        // 6. `head_normed_fwd_tie`, after the section's cells (`V4Verifier::bwd_o6_alloc`).
        let degs = head_tie_degs(g).0;
        let cells = b.o6_frames.alloc_blocks(&degs)?;
        let inst = b.head_inst;
        b.head_inst += 1;
        b.audit.draw(MaskDomain::Sc, sp_head, inst)?;
        let tie_blocks = O6BlockPlan { space: sp_head, inst, degs, cells };
        b.o6_blocks.push(tie_blocks.clone());
        let head_tie = (tie_blocks, b.alloc_o6_scal(1)?);

        let audit_draws = b.audit.draws();
        Ok(ChainPlan {
            g: *g,
            msc_base,
            o6_scal_lo,
            o6_scal_count: b.o6_scal_next,
            o6_blocks: b.o6_blocks,
            ds_blocks: b.ds_blocks,
            aux_blocks: b.aux_blocks,
            layer_blocks: b.layer_blocks,
            layer_port_blocks: b.layer_port_blocks,
            layer_scal_counts: b.l_scal_next,
            scatter_pad: b.scatter_pad,
            pads: b.pads,
            homes: b.homes,
            audit_draws,
            head_tie,
        })
    }
}

/// Write a unit's round-mask blocks into `cells` (MSC slot slice starting at `msc_base`)
/// from PRF `(space, inst)` and check non-triviality.
fn write_o6_unit_blocks(
    cells: &mut [u64],
    msc_base: u64,
    seed: &crate::c2p_gpu::GpuSeed,
    bp: &O6BlockPlan,
) -> Result<(), String> {
    let nw = mask_words(&bp.degs);
    let w = HostSecret::new(
        seed.msc_masks_in(bp.space, bp.inst, 0, nw)
            .map_err(|e| err(format!("O6 block masks: {e:?}")))?,
    );
    if w.len() != nw {
        return Err(err(format!("O6 unit space={} inst={}: got {} words, want {nw}", bp.space, bp.inst, w.len())));
    }
    for (j, (&at, &d)) in bp.cells.iter().zip(&bp.degs).enumerate() {
        for e in 0..=d {
            let mut triple = [0u64; 3];
            for t in 0..3 {
                let word = w[mask_counter(&bp.degs, j, e, t)? as usize];
                triple[t] = word;
                let abs = at + cell_in_block(d, e, t)? as u64;
                let dst = abs
                    .checked_sub(msc_base)
                    .and_then(|i| cells.get_mut(i as usize))
                    .ok_or_else(|| err(format!("O6 block cell {abs} outside MSC slot")))?;
                if *dst != 0 {
                    return Err(err(format!("O6 block cell {abs} already written")));
                }
                *dst = word;
            }
            if j == 0 && e == 0 {
                check_secret_mask_nontrivial(
                    scalar_from_words::<E>(&triple),
                    &format!("O6 unit space={} inst={}", bp.space, bp.inst),
                )?;
            }
        }
    }
    Ok(())
}

/// Stage B.2 Oracle-6 mask-book fill (called by `v4::end::fill_bwd_cells` when `ZKML_M1_CHAIN=1`).
///
/// Packs all `142` D-s units (`DsBlocks`), all `55` Aux units (`Head`, `Bridge`, `Gain`),
/// and all O6 home/pad scalar groups (`DsScalars`) into `cells` (MSC slot buffer from `msc_base`).
pub fn fill_chain_mask_cells(cells: &mut [u64], seq: u32, layers: u32, msc_base: u64) -> Result<(), String> {
    fill_chain_cells_at(cells, seq, layers, msc_base, true)
}

/// [`fill_chain_mask_cells`]; `audit = false` (the self-check's replay) counts no group.
fn fill_chain_cells_at(cells: &mut [u64], seq: u32, layers: u32, msc_base: u64, audit: bool) -> Result<(), String> {
    let g = nano_geo(seq, layers)?;
    let geo = head_geo_for_opts(&g, msc_base, PeOpts::M1_BWD_CHAIN)?;
    if cells.len() as u64 != geo.cells {
        return Err(err(format!(
            "Stage B.2 MSC slot buffer has {} cells, layout owes {}",
            cells.len(),
            geo.cells
        )));
    }
    let plan = ChainPlan::build(&g, msc_base)?;
    let seed = crate::skel::attempt::seed()?;
    let sp_ds_scl = bwd_space(BwdSpaceKind::DsScalars)?;
    for bp in &plan.o6_blocks {
        write_o6_unit_blocks(cells, msc_base, seed, bp)?;
    }
    if audit {
        crate::skel::mask_audit::bwd_groups_expected(plan.scalar_groups());
    }
    let sw = HostSecret::new(
        seed.scal_words(sp_ds_scl, 0, plan.o6_scal_count)
            .map_err(|e| err(format!("O6 scalar masks: {e:?}")))?,
    );
    let want_sw = 4usize * plan.o6_scal_count as usize;
    if sw.len() != want_sw {
        return Err(err(format!("O6 scalar masks len {} != {want_sw}", sw.len())));
    }
    for grp in 0..plan.o6_scal_count as usize {
        let m = scalar_from_words::<E>(&[sw[4 * grp], sw[4 * grp + 1], sw[4 * grp + 2]]);
        check_secret_mask_nontrivial(m, "Stage B.2 O6 scalar")?;
        let base_abs = plan.o6_scal_lo + 4 * grp as u64;
        for t in 0..3 {
            let abs = base_abs + t as u64;
            let dst = abs
                .checked_sub(msc_base)
                .and_then(|i| cells.get_mut(i as usize))
                .ok_or_else(|| err(format!("O6 scalar cell {abs} outside MSC slot")))?;
            if *dst != 0 {
                return Err(err(format!("O6 scalar cell {abs} already written")));
            }
            *dst = sw[4 * grp + t];
        }
    }
    if !audit {
        return Ok(());
    }
    crate::skel::mask_audit::bwd_groups_written(crate::skel::mask_audit::BwdKey::O6, u64::from(plan.o6_scal_count));
    eprintln!(
        "[BWD-CHAIN] O6 mask book: {} block units, {} scalar groups, {} audited PRF draws",
        plan.o6_blocks.len(),
        plan.o6_scal_count,
        plan.audit_draws
    );
    Ok(())
}

/// Scatter Layer `layer`'s Stage B.2 backward round blocks (`BWD_RB_BASE`, space `1024 + layer`)
/// and backward home scalars (`BWD_RS_BASE_GROUP = 60`, space `1536 + layer`) into `slot` on device.
pub fn scatter_layer_bwd_masks(
    layer: u32,
    slot: &crate::c2p_gpu::MaskSlot,
) -> Result<(), String> {
    let lay = crate::skel::v4::end::layout().ok_or_else(|| err("scatter_layer_bwd_masks: no EndLayout"))?;
    if !lay.is_chain() {
        return Ok(());
    }
    let g = nano_geo(lay.seq, lay.layers)?;
    let plan = ChainPlan::build(&g, lay.msc_base())?;
    let seed = crate::skel::attempt::seed()?;
    let blocks = plan
        .layer_blocks
        .get(&layer)
        .ok_or_else(|| err(format!("no layer {layer} backward blocks")))?;
    for bp in blocks {
        let degs_u32: Vec<u32> = bp.degs.iter().map(|&d| d as u32).collect();
        let bases_u32: Vec<u32> = bp.rel_cells.iter().map(|&c| c as u32).collect();
        seed.msc_scatter(slot, bp.space, bp.inst, &degs_u32, &bases_u32)
            .map_err(|e| err(format!("layer {layer} msc_scatter: {e:?}")))?;
    }
    let n_scal = *plan.layer_scal_counts.get(&layer).unwrap_or(&0);
    if n_scal > 0 {
        let sp_scl = bwd_space(BwdSpaceKind::LayerScalars(layer))?;
        seed.scal_scatter(slot, sp_scl, BWD_RS_BASE_GROUP, n_scal)
            .map_err(|e| err(format!("layer {layer} scal_scatter: {e:?}")))?;
        crate::skel::mask_audit::bwd_groups_written(crate::skel::mask_audit::BwdKey::Layer(layer), u64::from(n_scal));
    }
    Ok(())
}

/// Raw-pointer wrapper used by `skel::full` during layer P2 commit / restore / redo.
///
/// # Safety
/// `d_cells` must point to an allocated device buffer of `1 << log_n` `u64` words.
pub unsafe fn scatter_layer_bwd_masks_raw(
    layer: u32,
    d_cells: *mut u64,
    log_n: u32,
    data_end: u64,
) -> Result<(), String> {
    let slot_off = slot_base(log_n);
    if data_end > slot_off {
        return Err(err(format!(
            "layer {layer}: backward columns end {data_end} overlaps mask slot base {slot_off}"
        )));
    }
    // SAFETY: `d_cells` holds `1 << log_n` words and `slot_off + LAYER_SLOT_WINDOW <= 1 << log_n`.
    let slot = unsafe { crate::c2p_gpu::MaskSlot::borrowed(d_cells.add(slot_off as usize), LAYER_SLOT_WINDOW as u64) }
        .map_err(|e| err(format!("layer {layer} MaskSlot::borrowed: {e:?}")))?;
    scatter_layer_bwd_masks(layer, &slot)
}

/// Every backward home and pad scalar group of a [`ChainPlan`], read from `GpuSeed` in 1 batch
/// per space (4 words per group, scrubbed on drop).
struct ScalarBook {
    o6: HostSecret,
    o6_count: u32,
    layers: BTreeMap<u32, (u32, HostSecret)>,
}

impl ScalarBook {
    fn fetch(seed: &crate::c2p_gpu::GpuSeed, plan: &ChainPlan) -> Result<Self, String> {
        let words = |sp: u32, q0: u32, nq: u32| -> Result<HostSecret, String> {
            let w = HostSecret::new(seed.scal_words(sp, q0, nq).map_err(|e| err(format!("scalar book: {e:?}")))?);
            if w.len() != 4 * nq as usize {
                return Err(err(format!("scalar book space {sp}: {} words, want {}", w.len(), 4 * nq as usize)));
            }
            Ok(w)
        };
        let o6 = words(bwd_space(BwdSpaceKind::DsScalars)?, 0, plan.o6_scal_count)?;
        let mut layers = BTreeMap::new();
        for (&l, &n) in &plan.layer_scal_counts {
            if n > 0 {
                layers.insert(l, (n, words(bwd_space(BwdSpaceKind::LayerScalars(l))?, BWD_RS_BASE_GROUP, n)?));
            }
        }
        Ok(Self { o6, o6_count: plan.o6_scal_count, layers })
    }

    /// The `DsScalars` group `grp` (homes and pads).
    fn o6(&self, grp: u32) -> Result<E, String> {
        if grp >= self.o6_count {
            return Err(err(format!("O6 scalar group {grp} >= {}", self.o6_count)));
        }
        let i = 4 * grp as usize;
        Ok(scalar_from_words(&[self.o6[i], self.o6[i + 1], self.o6[i + 2]]))
    }

    /// The 4 committed words of `DsScalars` group `grp`.
    fn o6_words(&self, grp: u32) -> Result<[u64; 4], String> {
        if grp >= self.o6_count {
            return Err(err(format!("O6 scalar group {grp} >= {}", self.o6_count)));
        }
        let i = 4 * grp as usize;
        Ok([self.o6[i], self.o6[i + 1], self.o6[i + 2], self.o6[i + 3]])
    }

    /// The home scalar of `home`.
    fn home(&self, home: ChainHome) -> Result<E, String> {
        match home {
            ChainHome::O6 { group, .. } => self.o6(group),
            ChainHome::Layer { layer, group, .. } => {
                let (n, w) = self.layers.get(&layer).ok_or_else(|| err(format!("no layer {layer} scalar groups")))?;
                let idx = group
                    .checked_sub(BWD_RS_BASE_GROUP)
                    .filter(|i| i < n)
                    .ok_or_else(|| err(format!("layer {layer} scalar group {group} off the plan")))?;
                let i = 4 * idx as usize;
                Ok(scalar_from_words(&[w[i], w[i + 1], w[i + 2]]))
            }
        }
    }
}

/// Host copies of device tensors, each downloaded once per section (scrubbed on drop).
#[derive(Default)]
struct DlCache(RefCell<BTreeMap<usize, Rc<ScrubVec<B>>>>);

impl DlCache {
    /// The host copy of `d`; `d` must not change while the cache lives.
    fn get(&self, p: &mut GpuPipeline, d: &Dr) -> Rc<ScrubVec<B>> {
        let key = d as *const Dr as usize;
        if let Some(h) = self.0.borrow().get(&key) {
            return Rc::clone(h);
        }
        let h = Rc::new(ScrubVec::new(p.download_base(d)));
        self.0.borrow_mut().insert(key, Rc::clone(&h));
        h
    }
}

/// Evaluate polynomial `c_0 + c_1 x + ... + c_d x^d` at `x`.
fn eval_poly_e(coeffs: &[E], x: E) -> E {
    let mut acc = E::zero();
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Round mask polynomials `M_j` and their sums `M_j(0) + M_j(1)` from `words` in the
/// `mask_counter` layout (both scrubbed on drop).
fn round_masks(degs: &[usize], words: &[u64]) -> Result<(Vec<ScrubVec<E>>, ScrubVec<E>), String> {
    let mut m_polys = Vec::with_capacity(degs.len());
    let mut b_sums = ScrubVec::with_capacity(degs.len());
    for (j, &d) in degs.iter().enumerate() {
        let mut coeffs = ScrubVec::with_capacity(d + 1);
        for e in 0..=d {
            let w = |t: usize| -> Result<u64, String> {
                let c = mask_counter(degs, j, e, t)? as usize;
                words.get(c).copied().ok_or_else(|| err(format!("mask word {c} of {}", words.len())))
            };
            coeffs.push(scalar_from_words::<E>(&[w(0)?, w(1)?, w(2)?]));
        }
        b_sums.push(coeffs[0] + eval_poly_e(&coeffs, E::one()));
        m_polys.push(coeffs);
    }
    Ok((m_polys, b_sums))
}

/// [`prove_uspec_masked_anc`] with its anchor table built from `anchors` and `mult`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prove_uspec_masked(
    t: &mut Transcript,
    kern: Kern,
    k: usize,
    degs: &[usize],
    ts: &[usize],
    mask_words: &[u64],
    home_ms: &[E],
    claim: E,
    e_in: E,
    s_shift: E,
    anchors: &[(E, Vec<E>)],
    mult: E,
    tables: Vec<ScrubVec<E>>,
) -> Result<(WireMaskedUnit, E, Vec<E>, E, Vec<E>), String> {
    let anc = anc_table(anchors, mult, k);
    prove_uspec_masked_anc(t, kern, k, degs, ts, mask_words, home_ms, claim, e_in, s_shift, anc, None, tables)
}

/// Anchor table `anc[x] = mult * sum_j w_j * eq(a_j, x)` over `x in {0, 1}^k`.
fn anc_table(anchors: &[(E, Vec<E>)], mult: E, k: usize) -> Vec<E> {
    if !anchors.is_empty() && anchors.iter().all(|(_, a)| a.len() == k) {
        let terms: Vec<(E, &[E])> = anchors.iter().map(|(w, a)| (mult * *w, a.as_slice())).collect();
        return eq_sum_tab(&terms, k);
    }
    let n = 1usize << k;
    let mut anc: Vec<E> = Vec::new();
    for (w, a) in anchors {
        let eq = eq_tab_scaled(a, mult * *w);
        if anc.is_empty() {
            if eq.len() == n {
                anc = eq;
                continue;
            }
            anc = zeros(n);
        }
        let m = n.min(eq.len());
        if m >= PAR_MIN {
            anc[..m].par_chunks_mut(PAR_CH).zip(eq[..m].par_chunks(PAR_CH)).for_each(|(d, s)| {
                for (d, s) in d.iter_mut().zip(s) {
                    *d += *s;
                }
            });
        } else {
            for (d, s) in anc.iter_mut().zip(&eq) {
                *d += *s;
            }
        }
    }
    if anc.is_empty() {
        anc = zeros(n);
    }
    anc
}

/// Values of the multilinear pair `(v0, v1)` at the round nodes `[0, 2, .., d]`.
#[inline(always)]
fn pair_nodes(v0: E, v1: E, d: usize, out: &mut [E; SC_MAXD]) {
    out[0] = v0;
    let dv = v1 - v0;
    let mut v = v1;
    for o in out.iter_mut().take(d).skip(1) {
        v += dv;
        *o = v;
    }
}

/// Round sums `sum_i anc(x) body(F_*(x) + mk(x))` at the nodes `[0, 2, .., d]` over pairs `lo .. hi`.
#[allow(clippy::too_many_arguments)]
fn uspec_round_part(
    kern: Kern,
    d: usize,
    anc: &[E],
    anc1: Option<&[E]>,
    tabs: &[&[E]],
    mk: &[[E; SC_MAXD]],
    lo: usize,
    hi: usize,
) -> [E; SC_MAXD] {
    let mut acc = [E::zero(); SC_MAXD];
    let mut ax = [E::zero(); SC_MAXD];
    let mut ax1 = [E::zero(); SC_MAXD];
    let mut f = [[E::zero(); SC_MAXD]; 4];
    match kern {
        Kern::Lin | Kern::Gain | Kern::Rope => {
            let t0 = tabs[0];
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                pair_nodes(t0[2 * i], t0[2 * i + 1], d, &mut f[0]);
                for xi in 0..d {
                    acc[xi] += ax[xi] * (f[0][xi] + mk[0][xi]);
                }
            }
        }
        Kern::Prod | Kern::Matmul => {
            let (t0, t1) = (tabs[0], tabs[1]);
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                pair_nodes(t0[2 * i], t0[2 * i + 1], d, &mut f[0]);
                pair_nodes(t1[2 * i], t1[2 * i + 1], d, &mut f[1]);
                for xi in 0..d {
                    acc[xi] += ax[xi] * ((f[0][xi] + mk[0][xi]) * (f[1][xi] + mk[1][xi]));
                }
            }
        }
        Kern::Dmul => {
            let (t0, t1, t2) = (tabs[0], tabs[1], tabs[2]);
            if let Some(a1) = anc1 {
                for i in lo..hi {
                    pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                    pair_nodes(a1[2 * i], a1[2 * i + 1], d, &mut ax1);
                    pair_nodes(t0[2 * i], t0[2 * i + 1], d, &mut f[0]);
                    pair_nodes(t1[2 * i], t1[2 * i + 1], d, &mut f[1]);
                    pair_nodes(t2[2 * i], t2[2 * i + 1], d, &mut f[2]);
                    for xi in 0..d {
                        let f0 = f[0][xi] + mk[0][xi];
                        let f1 = f[1][xi] + mk[1][xi];
                        let f2 = f[2][xi] + mk[2][xi];
                        acc[xi] += f0 * (ax[xi] * f2 + ax1[xi] * f1);
                    }
                }
            } else {
                for i in lo..hi {
                    pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                    pair_nodes(t0[2 * i], t0[2 * i + 1], d, &mut f[0]);
                    pair_nodes(t1[2 * i], t1[2 * i + 1], d, &mut f[1]);
                    pair_nodes(t2[2 * i], t2[2 * i + 1], d, &mut f[2]);
                    for xi in 0..d {
                        let g = (f[1][xi] + mk[1][xi]) + (f[2][xi] + mk[2][xi]);
                        acc[xi] += ax[xi] * ((f[0][xi] + mk[0][xi]) * g);
                    }
                }
            }
        }
        Kern::Rms => {
            let a1 = anc1.unwrap_or(anc);
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                pair_nodes(a1[2 * i], a1[2 * i + 1], d, &mut ax1);
                for (m, fm) in f.iter_mut().enumerate() {
                    pair_nodes(tabs[m][2 * i], tabs[m][2 * i + 1], d, fm);
                }
                for xi in 0..d {
                    let g = |m: usize| f[m][xi] + mk[m][xi];
                    acc[xi] += ax[xi] * (g(0) * g(1)) + ax1[xi] * (g(2) * g(3));
                }
            }
        }
        Kern::Cube => {
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                for (m, fm) in f.iter_mut().enumerate() {
                    pair_nodes(tabs[m][2 * i], tabs[m][2 * i + 1], d, fm);
                }
                for xi in 0..d {
                    let g = |m: usize| f[m][xi] + mk[m][xi];
                    acc[xi] += ax[xi] * (g(0) * g(1) * g(2) * g(3));
                }
            }
        }
        Kern::PDiff => {
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                for (m, fm) in f.iter_mut().take(3).enumerate() {
                    pair_nodes(tabs[m][2 * i], tabs[m][2 * i + 1], d, fm);
                }
                for xi in 0..d {
                    let g = |m: usize| f[m][xi] + mk[m][xi];
                    acc[xi] += ax[xi] * (g(0) * (g(1) - g(2)));
                }
            }
        }
        Kern::Legs => {
            let mut s = [E::zero(); SC_MAXD];
            for i in lo..hi {
                pair_nodes(anc[2 * i], anc[2 * i + 1], d, &mut ax);
                s.iter_mut().take(d).for_each(|x| *x = E::zero());
                for (tb, mkm) in tabs.iter().zip(mk) {
                    pair_nodes(tb[2 * i], tb[2 * i + 1], d, &mut f[0]);
                    for xi in 0..d {
                        s[xi] += f[0][xi] + mkm[xi];
                    }
                }
                for xi in 0..d {
                    acc[xi] += ax[xi] * s[xi];
                }
            }
        }
    }
    acc
}

/// [`uspec_round_part`] over all `half` pairs, split over the rayon pool for long rounds.
fn uspec_round(kern: Kern, d: usize, anc: &[E], anc1: Option<&[E]>, tabs: &[&[E]], mk: &[[E; SC_MAXD]], half: usize) -> [E; SC_MAXD] {
    if half < SC_PAR_MIN {
        return uspec_round_part(kern, d, anc, anc1, tabs, mk, 0, half);
    }
    (0..half.div_ceil(SC_TASK))
        .into_par_iter()
        .map(|c| uspec_round_part(kern, d, anc, anc1, tabs, mk, c * SC_TASK, ((c + 1) * SC_TASK).min(half)))
        .reduce(|| [E::zero(); SC_MAXD], add_nodes)
}

fn add_nodes(mut a: [E; SC_MAXD], b: [E; SC_MAXD]) -> [E; SC_MAXD] {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

/// Folds `src_anc` (plus optional `src_anc1`) and `src_tabs` at `r` (LSB-first pairs, `adds[m]`
/// added to table `m`) into the `dst` buffers, then returns the next round's [`uspec_round_part`] sums.
#[allow(clippy::too_many_arguments)]
fn fold_round_part(
    kern: Kern,
    d: usize,
    r: E,
    adds: &[E],
    src_anc: &[E],
    src_anc1: Option<&[E]>,
    src_tabs: &[&[E]],
    dst_anc: &mut [E],
    mut dst_anc1: Option<&mut [E]>,
    dst_tabs: &mut [&mut [E]],
    mk: &[[E; SC_MAXD]],
) -> [E; SC_MAXD] {
    for (i, o) in dst_anc.iter_mut().enumerate() {
        *o = src_anc[2 * i] + r * (src_anc[2 * i + 1] - src_anc[2 * i]);
    }
    if let (Some(s1), Some(d1)) = (src_anc1, dst_anc1.as_deref_mut()) {
        for (i, o) in d1.iter_mut().enumerate() {
            *o = s1[2 * i] + r * (s1[2 * i + 1] - s1[2 * i]);
        }
    }
    for ((dst, src), &add) in dst_tabs.iter_mut().zip(src_tabs).zip(adds) {
        for (i, o) in dst.iter_mut().enumerate() {
            *o = src[2 * i] + r * (src[2 * i + 1] - src[2 * i]) + add;
        }
    }
    let tabs: Vec<&[E]> = dst_tabs.iter().map(|t| &**t).collect();
    uspec_round_part(kern, d, dst_anc, dst_anc1.as_deref(), &tabs, mk, 0, dst_anc.len() / 2)
}

/// [`fold_round_part`] over a whole round, in chunks on the rayon pool for long rounds.
#[allow(clippy::too_many_arguments)]
fn fold_round(
    kern: Kern,
    d: usize,
    r: E,
    adds: &[E],
    src_anc: &[E],
    src_anc1: Option<&[E]>,
    src_tabs: &[&[E]],
    dst_anc: &mut [E],
    mut dst_anc1: Option<&mut [E]>,
    mut dst_tabs: Vec<&mut [E]>,
    mk: &[[E; SC_MAXD]],
) -> [E; SC_MAXD] {
    // Even, so no pair straddles 2 chunks.
    let ch = 2 * SC_TASK;
    if dst_anc.len() < SC_PAR_MIN.max(2 * ch) {
        return fold_round_part(kern, d, r, adds, src_anc, src_anc1, src_tabs, dst_anc, dst_anc1, &mut dst_tabs, mk);
    }
    let mut tab_ch: Vec<_> = dst_tabs.into_iter().map(|t| t.chunks_mut(ch)).collect();
    let mut a1_ch = dst_anc1.as_deref_mut().map(|a1| a1.chunks_mut(ch));
    let jobs: Vec<(usize, &mut [E], Option<&mut [E]>, Vec<&mut [E]>)> = dst_anc
        .chunks_mut(ch)
        .enumerate()
        .map(|(c, a)| (c, a, a1_ch.as_mut().and_then(|it| it.next()), tab_ch.iter_mut().filter_map(|it| it.next()).collect()))
        .collect();
    jobs.into_par_iter()
        .map(|(c, a, a1, mut ts)| {
            let (s0, s1) = (2 * c * ch, 2 * (c * ch + a.len()));
            let src: Vec<&[E]> = src_tabs.iter().map(|t| &t[s0..s1]).collect();
            let s_a1 = src_anc1.map(|x| &x[s0..s1]);
            fold_round_part(kern, d, r, adds, &src_anc[s0..s1], s_a1, &src, a, a1, &mut ts, mk)
        })
        .reduce(|| [E::zero(); SC_MAXD], add_nodes)
}

/// Exact telescoping masked sumcheck prover for any `USpec` (Aux or Port) matching `ds_core` 1-to-1.
///
/// Sums `anc(x) * body(F_*(x))` over `x in {0, 1}^k`, where `anc` (`2^k` entries) is the
/// [`anc_table`] `mult * sum_j w_j * eq(a_j, x)` (plus optional `anc1` for exact SwiGLU `Dmul`), with:
/// - LSB-first variable folding `(2*i, 2*i+1)` matching `eq_mle` / `bits`,
/// - `kappa(X) = X * (1 - X)` masking on final `m` at round `ts[m]`,
/// - constant shift `k_shift = 2^{-k} * (e_in - s_shift)`,
/// - exact `MaskFs` transcript order (`absorb_mu_t`, `squeeze_eps`, `absorb_round`, `squeeze_round`, `SC_FINALS`).
#[allow(clippy::too_many_arguments)]
fn prove_uspec_masked_anc(
    t: &mut Transcript,
    kern: Kern,
    k: usize,
    degs: &[usize],
    ts: &[usize],
    mask_words: &[u64],
    home_ms: &[E],
    claim: E,
    e_in: E,
    s_shift: E,
    anc: Vec<E>,
    anc1: Option<Vec<E>>,
    tables: Vec<ScrubVec<E>>,
) -> Result<(WireMaskedUnit, E, Vec<E>, E, Vec<E>), String> {
    // On a pool worker the round passes split by work stealing, not a cold inject each.
    rayon::scope(|_| uspec_masked_on_pool(t, kern, k, degs, ts, mask_words, home_ms, claim, e_in, s_shift, anc, anc1, tables))
}

/// The body of [`prove_uspec_masked_anc`].
#[allow(clippy::too_many_arguments)]
fn uspec_masked_on_pool(
    t: &mut Transcript,
    kern: Kern,
    k: usize,
    degs: &[usize],
    ts: &[usize],
    mask_words: &[u64],
    home_ms: &[E],
    claim: E,
    e_in: E,
    s_shift: E,
    mut anc: Vec<E>,
    mut anc1: Option<Vec<E>>,
    mut tables: Vec<ScrubVec<E>>,
) -> Result<(WireMaskedUnit, E, Vec<E>, E, Vec<E>), String> {
    let nf = home_ms.len();
    if tables.len() != nf || degs.len() != k || ts.len() != nf {
        return Err(err(format!("prove_uspec_masked: arity mismatch nf={nf} k={k}")));
    }
    let n = 1usize << k;
    for tb in &tables {
        if tb.len() != n {
            return Err(err(format!("prove_uspec_masked: table len {} != 2^{k}", tb.len())));
        }
    }
    if anc.len() != n || anc1.as_ref().is_some_and(|a1| a1.len() != n) {
        return Err(err(format!("prove_uspec_masked: anchor table len {} != 2^{k}", anc.len())));
    }
    let need = match kern {
        Kern::Legs => 0,
        Kern::Lin | Kern::Gain | Kern::Rope => 1,
        Kern::Prod | Kern::Matmul => 2,
        Kern::Dmul | Kern::PDiff => 3,
        Kern::Rms | Kern::Cube => 4,
    };
    if nf < need {
        return Err(err(format!("prove_uspec_masked: {kern:?} needs {need} atoms, got {nf}")));
    }
    if kern == Kern::Rms && anc1.is_none() {
        return Err(err("prove_uspec_masked: Rms needs its second anchor table"));
    }
    if let Some(&d) = degs.iter().find(|&&d| d == 0 || d > SC_MAXD) {
        return Err(err(format!("prove_uspec_masked: round degree {d} off 1..={SC_MAXD}")));
    }
    let (m_polys, b_sums) = round_masks(degs, mask_words)?;
    let pow2 = |p: usize| -> E { lift(B::from(2u64)).pow([p as u64]) };
    let mu_t = pow2(k - 1) * b_sums.iter().copied().fold(E::zero(), |a, b| a + b);
    let inv_2k = lift(inv_pow2(k)?);
    let k_shift = (e_in - s_shift) * inv_2k;

    absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_t]);
    let eps = <E as ChallengeField>::challenge(&mut TView::new(t), MSC_EPS);

    let mut point = Vec::with_capacity(k);
    let mut kappas = vec![E::zero(); nf];
    let mut round_polys = Vec::with_capacity(k);
    let mut m_acc = E::zero();
    let mut cur_len = n;
    // Fold targets, swapped with `anc` / `anc1` / `tables` after every round.
    let mut anc_nx = zeros(n / 2);
    let mut anc1_nx = anc1.as_ref().map(|_| zeros(n / 2));
    let mut tab_nx: Vec<ScrubVec<E>> = (0..nf).map(|_| ScrubVec::new(zeros(n / 2))).collect();
    // Round nodes `[0, 2, .., d]`.
    let xs_of = |d: usize| -> Vec<E> {
        let mut xs = Vec::with_capacity(d);
        xs.push(E::zero());
        for u in 2..=d {
            xs.push(lift(B::from(u as u64)));
        }
        xs
    };
    // `home_ms[m] * kappa(x)` at the round-`j` nodes for every final masked in round `j`.
    let masks_at = |j: usize| -> ScrubVec<[E; SC_MAXD]> {
        let mut mk = ScrubVec::new(vec![[E::zero(); SC_MAXD]; nf]);
        for (m, mkm) in mk.iter_mut().enumerate() {
            if j == ts[m] {
                for (xi, &x) in xs_of(degs[j]).iter().enumerate() {
                    mkm[xi] = home_ms[m] * kappa(x);
                }
            }
        }
        mk
    };
    let mut p_evals = {
        let tabs: Vec<&[E]> = tables.iter().map(|tb| &tb[..]).collect();
        ScrubVal::new(uspec_round(kern, degs[0], &anc, anc1.as_deref(), &tabs, &masks_at(0), n >> 1))
    };

    for j in 0..k {
        let half = cur_len >> 1;
        let d = degs[j];
        let xs = xs_of(d);
        let w_cur = pow2(k - 1 - j);
        let tail_b = if j + 1 < k {
            pow2(k - 2 - j) * b_sums[j + 1..].iter().copied().fold(E::zero(), |a, b| a + b)
        } else {
            E::zero()
        };
        let mut msg = Vec::with_capacity(d);
        for (xi, &x) in xs.iter().enumerate() {
            let mj_x = eval_poly_e(&m_polys[j], x);
            let q_x = w_cur * (mj_x + m_acc) + tail_b;
            let r_x = eps * (p_evals[xi] + w_cur * k_shift) + q_x;
            msg.push(r_x);
        }
        absorb_ext(&mut TView::new(t), SC_ROUND, &msg);
        let r_j = <E as ChallengeField>::challenge(&mut TView::new(t), SC_CH);
        point.push(r_j);
        round_polys.push(msg);

        let kr = kappa(r_j);
        for m in 0..nf {
            if j == ts[m] {
                kappas[m] = kr;
            }
        }
        // Fold `anc`, optional `anc1`, and `tables` at `r_j` (LSB-first pairs) and sum round `j + 1`.
        let adds = ScrubVec::new((0..nf).map(|m| if j == ts[m] { home_ms[m] * kr } else { E::zero() }).collect());
        let (d1, mk1) = if j + 1 < k { (degs[j + 1], masks_at(j + 1)) } else { (1, ScrubVec::new(vec![[E::zero(); SC_MAXD]; nf])) };
        {
            let src: Vec<&[E]> = tables.iter().map(|tb| &tb[..cur_len]).collect();
            let dst: Vec<&mut [E]> = tab_nx.iter_mut().map(|tb| &mut tb[..half]).collect();
            let s_a1 = anc1.as_deref().map(|a| &a[..cur_len]);
            let d_a1 = anc1_nx.as_deref_mut().map(|a| &mut a[..half]);
            p_evals = ScrubVal::new(fold_round(kern, d1, r_j, &adds, &anc[..cur_len], s_a1, &src, &mut anc_nx[..half], d_a1, dst, &mk1));
        }
        std::mem::swap(&mut anc, &mut anc_nx);
        if let (Some(a1), Some(a1n)) = (&mut anc1, &mut anc1_nx) {
            std::mem::swap(a1, a1n);
        }
        for m in 0..nf {
            std::mem::swap(&mut tables[m], &mut tab_nx[m]);
        }
        m_acc += eval_poly_e(&m_polys[j], r_j);
        cur_len = half;
    }
    drop(tab_nx);

    let finals: Vec<E> = tables.iter().map(|tb| tb[0]).collect();
    absorb_ext(&mut TView::new(t), SC_FINALS, &finals);

    // Exact closing check value `sigma` (note: for `Kern::Gain`, `ds_core` subtracts 0 since gamma is a LinTerm).
    let phi_r = match kern {
        Kern::Lin | Kern::Gain | Kern::Rope => anc[0] * finals[0],
        Kern::Prod | Kern::Matmul => anc[0] * (finals[0] * finals[1]),
        Kern::Dmul => {
            if let Some(a1) = &anc1 {
                finals[0] * (anc[0] * finals[2] + a1[0] * finals[1])
            } else {
                anc[0] * (finals[0] * (finals[1] + finals[2]))
            }
        }
        Kern::Rms => {
            let a1 = anc1.as_ref().map_or(E::zero(), |a| a[0]);
            anc[0] * (finals[0] * finals[1]) + a1 * (finals[2] * finals[3])
        }
        Kern::Cube => anc[0] * (finals[0] * finals[1] * finals[2] * finals[3]),
        Kern::PDiff => anc[0] * (finals[0] * (finals[1] - finals[2])),
        Kern::Legs => anc[0] * finals.iter().copied().fold(E::zero(), |a, b| a + b),
    };
    let v_end = eps * (phi_r + k_shift) + m_acc;
    let sigma = if kern == Kern::Gain { v_end } else { v_end - eps * phi_r };
    let _ = claim;
    Ok((WireMaskedUnit { mu_t, round_polys, finals }, eps, point, sigma, kappas))
}

/// Exact raised degree-3 masked weight-DS prover matching `msc_ds::verify_raised_ds_on` 1-to-1.
#[allow(clippy::too_many_arguments)]
fn prove_wds_raised_masked(
    t: &mut Transcript,
    site: &'static str,
    layer: Option<u32>,
    head: u32,
    prf_inst: u32,
    k: usize,
    woff: u64,
    wlog: u32,
    rj: &[E],
    mu: E,
    e_in: E,
    input_terms: &[LinTerm<E>],
    m_out: E,
    mut f_vec: ScrubVec<E>,
    mut w_vec: ScrubVec<E>,
    seed: &crate::c2p_gpu::GpuSeed,
) -> Result<(WireRaisedWds, Vec<E>, E, E, bool), String> {
    let n = 1usize << k;
    if f_vec.len() != n || w_vec.len() != n || k < 2 {
        return Err(err(format!("prove_wds_raised_masked {site}: shape k={k}")));
    }
    let it = crate::skel::msc_route::next_raised_for(site, layer, head, k)?;
    let mut degs = vec![2usize; k];
    degs[k - 1] = 3;
    let nw = mask_words(&degs);
    let sp_wds = bwd_space(BwdSpaceKind::WdsBwd)?;
    let mask_words_buf = HostSecret::new(
        seed.msc_masks_in(sp_wds, prf_inst, 0, nw)
            .map_err(|e| err(format!("raised W-DS masks: {e:?}")))?,
    );
    check_secret_mask_nontrivial(
        scalar_from_words::<E>(&[mask_words_buf[0], mask_words_buf[1], mask_words_buf[2]]),
        &format!("raised W-DS {site} {layer:?} h={head}"),
    )?;

    let cur_sum = f_vec.iter().zip(w_vec.iter()).fold(E::zero(), |s, (&f, &w)| s + f * w);
    let delta_nonzero = cur_sum != mu - e_in;
    if delta_nonzero {
        return Err(err(format!("raised W-DS {site} {layer:?} h={head}: exact target violated (delta != 0)")));
    }

    let (m_polys, b_sums) = round_masks(&degs, &mask_words_buf)?;
    let pow2 = |p: usize| -> E { lift(B::from(2u64)).pow([p as u64]) };
    let mu_t = pow2(k - 1) * b_sums.iter().copied().fold(E::zero(), |a, b| a + b);
    let inv_2k = lift(inv_pow2(k)?);
    let k_shift = e_in * inv_2k;

    absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_t]);
    let eps = <E as ChallengeField>::challenge(&mut TView::new(t), MSC_EPS);

    let mut g = Vec::with_capacity(k);
    let mut rounds = Vec::with_capacity(k);
    let mut m_acc = E::zero();
    let mut cur_len = n;

    for j in 0..k {
        let half = cur_len >> 1;
        let d = degs[j];
        let is_last = j + 1 == k;
        let mut xs = Vec::with_capacity(d);
        xs.push(E::zero());
        for u in 2..=d {
            xs.push(lift(B::from(u as u64)));
        }
        let mut p_evals = ScrubVec::new(vec![E::zero(); d]);
        for i in 0..half {
            let f0 = f_vec[2 * i];
            let df = f_vec[2 * i + 1] - f0;
            let w0 = w_vec[2 * i];
            let dw = w_vec[2 * i + 1] - w0;
            for (xi, &x) in xs.iter().enumerate() {
                let fx = f0 + x * df + if is_last { m_out * kappa(x) } else { E::zero() };
                let wx = w0 + x * dw;
                p_evals[xi] += fx * wx;
            }
        }
        let w_cur = pow2(k - 1 - j);
        let tail_b = if j + 1 < k {
            pow2(k - 2 - j) * b_sums[j + 1..].iter().copied().fold(E::zero(), |a, b| a + b)
        } else {
            E::zero()
        };
        let mut msg = Vec::with_capacity(d);
        for (xi, &x) in xs.iter().enumerate() {
            let mj_x = eval_poly_e(&m_polys[j], x);
            let q_x = w_cur * (mj_x + m_acc) + tail_b;
            msg.push(eps * (p_evals[xi] + w_cur * k_shift) + q_x);
        }
        absorb_ext(&mut TView::new(t), SC_ROUND, &msg);
        let r_j = <E as ChallengeField>::challenge(&mut TView::new(t), SC_CH);
        g.push(r_j);
        rounds.push(msg);

        let add_m = if is_last { m_out * kappa(r_j) } else { E::zero() };
        for i in 0..half {
            f_vec[i] = f_vec[2 * i] + r_j * (f_vec[2 * i + 1] - f_vec[2 * i]) + add_m;
            w_vec[i] = w_vec[2 * i] + r_j * (w_vec[2 * i + 1] - w_vec[2 * i]);
        }
        m_acc += eval_poly_e(&m_polys[j], r_j);
        cur_len = half;
    }

    let a = f_vec[0];
    let k_out = kappa(g[k - 1]);
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);
    let v_end = eps * (a * w_vec[0] + k_shift) + m_acc;
    let w_point: Vec<E> = g.iter().chain(rj).copied().collect();
    crate::skel::msc_route::finish_raised(&it, eps, mu_t, &rounds, &g, a, v_end, woff, wlog, w_point, input_terms)?;
    Ok((WireRaisedWds { mu_t, rounds, a }, g, a, k_out, delta_nonzero))
}

/// Evaluate a committed Oracle-6 slot (from `BwdState` / `FwdView` / `HeadIn`) at `point` (LSB-first).
fn eval_o6_slot_chain(
    p: &mut GpuPipeline,
    dl: &DlCache,
    st: &BwdState,
    fv: &FwdView<'_>,
    name: &str,
    point: &[E],
) -> Result<E, String> {
    let ch = st.chain.as_ref().ok_or_else(|| err("eval_o6_slot_chain: no chain state"))?;
    let mut eval_dev = |d: &Dr| -> E {
        let h = dl.get(p, d);
        eval_mle_base(&h, point)
    };
    match name {
        "dlogits" => Ok(eval_dev(&st.dlogits)),
        "normed_final" => Ok(eval_dev(fv.normed)),
        "ce_probs" => Ok(eval_dev(&ch.ce_probs)),
        "tgt" => Ok(eval_dev(&ch.tgt)),
        "ce_denom" => Ok(eval_mle_base(&ch.denom, point)),
        n if n.starts_with("grad_x_") => {
            let l: usize = n
                .strip_prefix("grad_x_")
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| err(format!("bad grad_x slot {n}")))?;
            let idx = l.checked_sub(1).ok_or_else(|| err(format!("grad_x_{l} out of 1..=L")))?;
            let gx = ch.grad_x.get(idx).ok_or_else(|| err(format!("no grad_x_{l} staged")))?;
            Ok(eval_dev(gx))
        }
        n if n.starts_with("rowscale_vec_") => {
            let idx: usize = n
                .strip_prefix("rowscale_vec_")
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| err(format!("bad rowscale_vec {n}")))?;
            if idx == 2 * fv.dims.n_layers {
                Ok(eval_mle_base(&ch.final_rf, point))
            } else {
                let u = ch.layer_u.get(idx).ok_or_else(|| err(format!("no rowscale_vec_{idx}")))?;
                Ok(eval_mle_base(u, point))
            }
        }
        n if n.starts_with("drms_dot_") => {
            let idx: usize = n
                .strip_prefix("drms_dot_")
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| err(format!("bad drms_dot {n}")))?;
            if idx == 2 * fv.dims.n_layers {
                Ok(eval_mle_base(&ch.drms_dot_top, point))
            } else {
                let d = ch.layer_dot.get(idx).ok_or_else(|| err(format!("no drms_dot_{idx}")))?;
                Ok(eval_mle_base(d, point))
            }
        }
        other => Err(err(format!("eval_o6_slot_chain: unsupported slot {other}"))),
    }
}

/// Dev check (`ZKML_FWD_TIE_CHECK=1`): each forward-point single of layer
/// `layer` `(offset, log, point, value)` equals its staged column there.
pub fn check_fwd_tie_singles(layer: u32, singles: &[(u64, u32, Vec<E>, E)]) -> Result<(), String> {
    let g = chain_geo().ok_or_else(|| err("forward-point tie check: no chained layers"))?;
    let cols: Vec<BwdCol> = CHAIN_LAYER_COLS.with(|c| {
        c.borrow().as_ref().and_then(|s| s.cols.get(&layer)).map(|v| v.iter().map(|x| x.0).collect()).unwrap_or_default()
    });
    for (off, log, point, value) in singles {
        if normed_operands_ready() {
            if let Some(operand) = normed_operands::OPERANDS.into_iter()
                .find(|&operand| normed_operands::b2_slot(operand) == (*off, *log))
            {
                let got = normed_operand_value(layer, operand, point, E::zero()).map_err(|e| err(e.why))?;
                if got != *value {
                    return Err(err(format!("layer {layer}: {operand:?} differs from its forward cast output")));
                }
                continue;
            }
        }
        let col = cols
            .iter()
            .copied()
            .find(|&c| bwd_col_slot(&g, layer, c).is_ok_and(|s| s.offset == *off && s.log_size == *log))
            .ok_or_else(|| err(format!("forward-point tie check: layer {layer} offset {off} has no staged column")))?;
        if eval_bwd_col_chain(layer, col, point)? != *value {
            return Err(err(format!("forward-point tie check: layer {layer} {col:?} differs from its forward claim")));
        }
    }
    eprintln!("[FWD-TIE] layer {layer}: {} forward-point singles equal their staged columns", singles.len());
    Ok(())
}

/// Dev check (`ZKML_FWD_TIE_CHECK=1`): each tie claim of layer `layer` with
/// every term in a staged column (the exp ties) against those columns.
pub fn check_fwd_tie_lin(layer: u32, lins: &[LinClaim<E>]) -> Result<(), String> {
    let g = chain_geo().ok_or_else(|| err("forward-point tie check: no chained layers"))?;
    let cols: Vec<BwdCol> = CHAIN_LAYER_COLS.with(|c| {
        c.borrow().as_ref().and_then(|s| s.cols.get(&layer)).map(|v| v.iter().map(|x| x.0).collect()).unwrap_or_default()
    });
    let slots: Vec<(BwdCol, u64, u32)> =
        cols.iter().filter_map(|&c| bwd_col_slot(&g, layer, c).ok().map(|s| (c, s.offset, s.log_size))).collect();
    let mut n = 0usize;
    'claims: for lc in lins {
        let mut sum = E::zero();
        for t in &lc.terms {
            let end = t.offset + (1u64 << t.log_size);
            let Some(&(c, off, _)) = slots.iter().find(|s| t.offset >= s.1 && end <= s.1 + (1u64 << s.2)) else {
                continue 'claims;
            };
            let lo = (t.offset - off) as usize;
            sum += t.coef * with_bwd_col(layer, c, |d| eval_mle_base(&d[lo..lo + (1usize << t.log_size)], &t.point))?;
        }
        n += 1;
        if sum != lc.value {
            let k = (0..=62u32).find(|&k| {
                let f = lift(B::from(1u64 << k));
                sum * f == lc.value || sum == lc.value * f
            });
            return Err(err(format!("forward-point tie check: layer {layer} exp tie off its staged column (2^{k:?} apart)")));
        }
    }
    eprintln!("[FWD-TIE] layer {layer}: {n} exp ties equal their staged columns");
    Ok(())
}

/// Dev check (`ZKML_FWD_TIE_CHECK=1`): the staged `col` of layer `layer` at
/// the C6 point against the committed wide value `w` (coefficient 1 or 2^f).
pub fn check_fwd_tie_copy(layer: u32, col: BwdCol, point: &[E], w: E, wide_frac: u32) -> Result<(), String> {
    let v = eval_bwd_col_chain(layer, col, point)?;
    let f = lift(B::from(1u64 << wide_frac));
    let form = if v == w { "w = col" } else if v * f == w { "w = 2^f col" } else { "neither" };
    eprintln!("[FWD-TIE] layer {layer} {col:?}: {form} (f = {wide_frac})");
    if form == "neither" {
        return Err(err(format!("forward-point tie check: layer {layer} {col:?} off its committed wide column")));
    }
    Ok(())
}

/// Evaluate a staged Layer `l` `BwdCol` at `point` (LSB-first).
fn eval_bwd_col_chain(layer: u32, col: BwdCol, point: &[E]) -> Result<E, String> {
    with_bwd_col(layer, col, |data| eval_mle_base(data, point))
}

/// Run `f` on the staged Layer `l` `BwdCol` (borrowed in place, never copied).
fn with_bwd_col<R>(layer: u32, col: BwdCol, f: impl FnOnce(&[B]) -> R) -> Result<R, String> {
    CHAIN_LAYER_COLS.with(|c| {
        let borrow = c.borrow();
        let st = borrow.as_ref().ok_or_else(|| err("no CHAIN_LAYER_COLS staged"))?;
        let cols = st.cols.get(&layer).ok_or_else(|| err(format!("no layer {layer} BwdCol staged")))?;
        let (_, data) = cols
            .iter()
            .find(|(k, _)| *k == col)
            .ok_or_else(|| err(format!("layer {layer}: no BwdCol {col:?} staged")))?;
        Ok(f(data))
    })
}

/// A weight slice of a raised `WSpec`: borrowed from `fw` or a cached download.
enum WSlice<'a> {
    Host(&'a [B]),
    Dl(Rc<ScrubVec<B>>),
}

impl std::ops::Deref for WSlice<'_> {
    type Target = [B];
    fn deref(&self) -> &[B] {
        match self {
            WSlice::Host(s) => s,
            WSlice::Dl(v) => v,
        }
    }
}

/// Look up the base-field weight matrix slice for a raised `WSpec` (`w_slot`, `sub`).
fn wds_weight_slice<'a>(
    p: &mut GpuPipeline,
    dl: &DlCache,
    w_unemb: &Dr,
    fw: &'a [LayerFieldWeights],
    w: &WSpec,
) -> Result<WSlice<'a>, String> {
    if w.w_slot == "unembedding" {
        return Ok(WSlice::Dl(dl.get(p, w_unemb)));
    }
    let (prefix, l_str) = w
        .w_slot
        .rsplit_once('_')
        .ok_or_else(|| err(format!("bad w_slot {}", w.w_slot)))?;
    let l: usize = l_str.parse().map_err(|_| err(format!("bad layer in {}", w.w_slot)))?;
    let lw = fw.get(l).ok_or_else(|| err(format!("layer {l} out of fw range")))?;
    let h = w.sub.0 as usize;
    let slice: &[B] = match prefix {
        "gate" => &lw.gate,
        "up" => &lw.up,
        "down" => &lw.down,
        "wq" => lw.wq.get(h).ok_or_else(|| err(format!("wq_{l} head {h}")))?,
        "wo" => lw.wo.get(h).ok_or_else(|| err(format!("wo_{l} head {h}")))?,
        "wk" => lw.wk.get(h).ok_or_else(|| err(format!("wk_{l} head {h}")))?,
        "wv" => lw.wv.get(h).ok_or_else(|| err(format!("wv_{l} head {h}")))?,
        _ => return Err(err(format!("unknown w_slot {}", w.w_slot))),
    };
    Ok(WSlice::Host(slice))
}

/// The RoPE VJP anchor `mult sum_w w (eq(a_w, y) C[y] + eq(a_w, y ^ 1) S[y])` over the
/// `[d || s]` cells of 1 head, `C` and `S` the public cos and sin tables.
fn rope_anc_table(name: &str, anchors: &[(E, Vec<E>)], mult: E, k: usize, rope_c: &[E], rope_s: &[E]) -> Result<Vec<E>, String> {
    let n = 1usize << k;
    if rope_c.len() != n || rope_s.len() != n {
        return Err(err(format!("{name}: RoPE tables of {} cells, the unit owes 2^{k}", rope_c.len())));
    }
    let a = anc_table(anchors, E::one(), k);
    Ok(par_vec(n, |y| mult * (a[y] * rope_c[y] + a[y ^ 1] * rope_s[y])))
}

/// `sum_x anc[x] body(F(x))` of a unit's unmasked tables (`anc1`: the second anchor of
/// `Dmul` and `Rms`).
fn unit_sum(kern: Kern, anc: &[E], anc1: Option<&[E]>, tb: &[ScrubVec<E>]) -> E {
    let n = anc.len();
    let a1 = anc1.unwrap_or(anc);
    match kern {
        Kern::Lin | Kern::Gain | Kern::Rope => par_sum(n, |i| anc[i] * tb[0][i]),
        Kern::Prod | Kern::Matmul => par_sum(n, |i| anc[i] * (tb[0][i] * tb[1][i])),
        Kern::Dmul if anc1.is_some() => par_sum(n, |i| tb[0][i] * (anc[i] * tb[2][i] + a1[i] * tb[1][i])),
        Kern::Dmul => par_sum(n, |i| anc[i] * (tb[0][i] * (tb[1][i] + tb[2][i]))),
        Kern::Rms => par_sum(n, |i| anc[i] * (tb[0][i] * tb[1][i]) + a1[i] * (tb[2][i] * tb[3][i])),
        Kern::Cube => par_sum(n, |i| anc[i] * (tb[0][i] * tb[1][i] * tb[2][i] * tb[3][i])),
        Kern::PDiff => par_sum(n, |i| anc[i] * (tb[0][i] * (tb[1][i] - tb[2][i]))),
        Kern::Legs => par_sum(n, |i| anc[i] * tb.iter().fold(E::zero(), |a, t| a + t[i])),
    }
}

/// Refuse by name a unit whose honest tables miss its claimed sum: every unit is an
/// exact equation, so no table is ever adjusted.
fn check_exact_sum(unit_name: &str, kern: Kern, anc: &[E], anc1: Option<&[E]>, tables: &[ScrubVec<E>], target_sum: E) -> Result<(), String> {
    if unit_sum(kern, anc, anc1, tables) != target_sum {
        if crate::skel::full::fwd_tie_mutant() {
            eprintln!("[FWD-TIE] POSITIVE CONTROL: unit {unit_name} sum off, proved anyway");
            return Ok(());
        }
        return Err(err(format!("unit {unit_name}: exact sum violated (delta != 0)")));
    }
    Ok(())
}

/// The layer a positive control forges (`ZKML_FWD_TIE_MUTANT`).
const FORGE_LAYER: usize = 0;

/// Positive control `kind` at layer `l`: a copy of `d` with cell 0 moved by 1.
fn forged_at(p: &mut GpuPipeline, kind: &str, l: usize, d: &Dr) -> Option<Dr> {
    if l != FORGE_LAYER || crate::skel::full::fwd_tie_mutant_kind().as_deref() != Some(kind) {
        return None;
    }
    let mut v = p.download_base(d);
    v[0] += B::one();
    Some(p.upload_base_owned(v))
}

/// Positive control `normed_final`: the backward's forged copy of the head
/// `normed` (the forward head keeps the true one).
pub fn forged_normed(p: &mut GpuPipeline, normed: &Dr) -> Option<Dr> {
    forged_at(p, "normed_final", FORGE_LAYER, normed)
}

/// Run the Stage B.2 chained backward section (`TVBWDCH2`) on `t` after the last P2.
///
/// Emits a serialized [`M1BwdChainPayload`] in exact [`m1_bwd_chain::verify_chain`] transcript order,
/// verifies `head_direct_values` + `screen_chain_payload`, pushes every non-W-DS O6 linear claim
/// (the layer row-scale and row-dot opens included) via `msc_route::push_bwd_lin` (the `105`
/// raised W-DS claims flow via `msc_route::finish_raised`), stashes each layer's Oracle-1
/// backward `LinClaim`s via `full::set_layer_bwd_lin`, and scrubs all secret host buffers.
/// Every unit is an exact equation: a table that misses its claimed sum is refused by name.
pub fn prove_chain_section(
    p: &mut GpuPipeline,
    t: &mut Transcript,
    fv: &FwdView<'_>,
    w_unemb: &Dr,
    fw: &[LayerFieldWeights],
    ce_run: Option<&CeRun<'_>>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let st = STATE.with(|s| s.borrow_mut().take()).ok_or_else(|| err("prove_chain_section before witness"))?;
    let lay = crate::skel::v4::end::layout().ok_or_else(|| err("prove_chain_section before commit_boundary"))?;
    if !lay.is_chain() {
        return Err(err("prove_chain_section called on non-chain EndLayout"));
    }
    let seed = crate::skel::attempt::seed()?;
    let g = nano_geo(lay.seq, lay.layers)?;
    let gr = Graph::new(&g, true).map_err(|e| err(format!("chain graph: {e}")))?;
    let plan = ChainPlan::build(&g, lay.msc_base())?;
    let book = ScalarBook::fetch(seed, &plan)?;
    let dl = DlCache::default();
    let ce = bwd_head::ce_scale(&LossMask::Full, lay.seq).map_err(|r| err(r.why))?;
    let ce_mult = lift(B::from(u64::from(ce.mant)));
    let ch0 = st.chain.as_ref().ok_or_else(|| err("no chain head state"))?;
    let final_rf_frac = ch0.final_rf_frac;
    let layer_rf_fracs = ch0.layer_k.clone();
    let pe_opts = lay.pe_opts_ex();
    let inv_2 = lift(inv_pow2(1)?);
    let inv_2k_final = lift(inv_pow2(final_rf_frac as usize)?);
    let inv_d_model = lift(inv_pow2(g.n_model as usize)?);
    let inv_2k_layer: Vec<E> = layer_rf_fracs.iter().map(|&k| inv_pow2(k as usize).map(lift)).collect::<Result<_, _>>()?;
    let c_scale = lift(inv_pow2(g.n_head_dim as usize / 2)?);
    let pow2_ls = lift(B::from(1u64 << g.log_seq()));
    let rope_c = lift_vec(&fv.caps[0].attn_cap.rope_c);
    let rope_s = lift_vec(&fv.caps[0].attn_cap.rope_s);
    let header_scales = DsScales::default();

    let sched = ds_schedule(&g, true);
    let aux_sched = aux_schedule(&g, true);
    let exec = schedule_ks_m1_exec_dims(&sched_dims(&g))?;
    let wds_keys: Vec<FinalKey> = exec.iter().filter(|e| e.is_bwd).map(wds_key).collect();

    let slot5 = |name: &str| -> Result<(u64, u32), String> {
        lay.slot(name, ORACLE_MODEL)
            .map(|x| (x.offset, x.log_size))
            .ok_or_else(|| err(format!("no O5 slot {name}")))
    };
    let slot6 = |name: &str| -> Result<(u64, u32), String> {
        lay.slot(name, ORACLE_BOUNDARY)
            .map(|x| (x.offset, x.log_size))
            .ok_or_else(|| err(format!("no O6 slot {name}")))
    };

    // Absorb `BWD_STMT` identically to `m1_bwd_section::absorb_bwd_statement`.
    let mut payload = M1BwdChainPayload {
        shape: (1, lay.seq, lay.layers),
        gains: true,
        loss_mask: LossMask::Full,
        ce_scale: ce,
        ds_scales: header_scales,
        final_rf_frac,
        layer_rf_fracs,
        adamw_mr_next: None,
        ds_units: Vec::with_capacity(sched.len()),
        a_scat: E::zero(),
        aux_units: vec![WireMaskedUnit { mu_t: E::zero(), round_polys: Vec::new(), finals: Vec::new() }; aux_sched.len()],
        head_direct: vec![E::zero(); gr.head_claims.len()],
        wds_bwd: vec![WireRaisedWds { mu_t: E::zero(), rounds: Vec::new(), a: E::zero() }; wds_keys.len()],
        layers: Vec::with_capacity(g.layers as usize),
        head_tie: None,
    };
    let digest = payload.statement_digest();
    TView::new(t).absorb(BWD_STMT, &payload.statement_bytes());

    let (nm, nv, ls, nd) = (g.n_model as usize, g.n_vocab as usize, g.log_seq() as usize, g.n_head_dim as usize);
    let tokens_u32: Vec<u32> = fv.ids.iter().map(|&x| x as u32).collect();
    let mut forward_end = BTreeMap::<u32, Vec<LinClaim<E>>>::new();
    if NANO_WGRAD_ENABLED.with(|s| s.get()) {
        let mut run = NANO_WGRAD_RUN.with(|s| s.borrow_mut().take())
            .ok_or_else(|| err("Nano gradient captures missing before the backward proof"))?;
        let mut bridge = NANO_GRADIENT_RUN.with(|s| s.borrow_mut().take())
            .ok_or_else(|| err("Nano gradient bridge capture missing before the backward proof"))?;
        let context = t.digest();
        let br14 = crate::skel::v4::end::boundary_root()
            .ok_or_else(|| err("missing committed BR14 before Nano wgrad proofs"))?;
        let (x0_proof, x0_claim) = {
            let layer0 = fv.caps.first().ok_or_else(|| err("missing Nano layer-0 input capture"))?;
            let x0 = ScrubVec::new(p.download_base(&layer0.x));
            let binding = zkml_reduction::tv::x0_fraction::Context {
                step: context, br14, frac: layer0.x_frac, embedding_frac: bridge.w_unemb_frac,
            };
            bridge.x0_fraction.prove(&binding, &x0)?
        };
        let home6 = ScrubVal::new(book.o6_words(plan.head_tie.1 .1)?);
        let normed = ScrubVec::new(p.download_base(fv.normed));
        let hn1_masks = bridge.hn1.head_mask_cells()?;
        let head = crate::tv::head_bwd_gpu::commit_with_wgrad(
            t, &normed, final_rf_frac, &home6, &tokens_u32, ce.mant, run.head_homes()?,
            HeadGradientHomes {
                floor: &bridge.floor_homes[FLOOR_HEAD],
                scatter: bridge.scatter_masks.head_homes(),
                h6: bridge.h6_homes()?,
                hn1: &hn1_masks,
                hn2_home: bridge.hn2_home()?,
                head_tail: Some(bridge.head_tail.homes()?),
                ce_denom: Some(bridge.ce_denom_home()?),
                ce_numerator: ce_run.map(|run| run.source_home(CeJoin::HeadNumerator)),
                step_context: &context,
                br14: &br14,
            },
        )?;
        let layout = nano_head_wgrad_layout(&head.layout).map_err(|r| err(r.why))?;
        let mut outputs = run.prove_scope(&context, &br14, None, &head.roots, &[layout], None)?;
        let head_wgrad = outputs.pop().ok_or_else(|| err("missing head wgrad reduction"))?;
        let (point, lambda, head_floor) = bridge.prove_floor(&context, &br14, FLOOR_HEAD, &head.roots)?;
        let head_source = head_floor_source_claim(&head.layout, &point, lambda, head_floor.value).map_err(|r| err(r.why))?;
        let (scatter, scatter_claims) = prove_scatter(
            &context, &br14, &head.roots, &tokens_u32, &head.layout, &bridge.scatter_operand, &bridge.scatter_masks,
        )?;
        let mut head_bridge = vec![head_source];
        head_bridge.extend(scatter_claims.head);
        let ce_context = CeDenomContext { step: context, br14, head_roots: head.roots };
        let ce_denom = ce_context.masked_value(&ch0.denom, bridge.ce_denom_home()?).map_err(|r| err(r.why))?;
        let ce_claims = ce_context.claims(&head.layout, ce_denom).map_err(|r| err(r.why))?;
        let ce_head: [_; crate::tv::head_bwd_gpu::CE_HEAD_CLAIMS] = [
            ce_claims.head,
            ce_context.masked_row(&head.layout).map_err(|r| err(r.why))?,
        ];
        head_bridge.extend(ce_head);
        let mut loss_end = Vec::new();
        if let Some(ce_run) = ce_run {
            let ce_context = CeJoinContext { step: context, br14, head_roots: head.roots, ce_roots: ce_run.roots() };
            let (values, [prob, denom, num]) = ce_run.joins(&ce_context, SOURCE_HOMES)?;
            head_bridge.push(num);
            loss_end.extend([prob, denom]);
            PENDING_CE.with(|pending| *pending.borrow_mut() = Some((ce_context, values)));
        }

        let mut floors = [E::zero(); FLOOR_BLOCKS];
        floors[FLOOR_HEAD] = head_floor.value;
        let mut layer_floors = Vec::with_capacity(FLOOR_HEAD);
        let mut dgrad_run = bridge.dgrad.take().ok_or_else(|| err("missing Nano backward GEMM run"))?;
        let floor_homes = bridge.floor_homes[..FLOOR_HEAD].try_into().map_err(|_| err("Nano layer floor homes"))?;
        let homes = LayerGradientHomes {
            floors: floor_homes, h6: bridge.h6_homes()?, head_tail: Some(bridge.head_tail.homes()?),
            interlayer: Some(&bridge.interlayer),
            attention: Some(&bridge.attention),
            row_scales: Some(bridge.row_scale_homes()?),
            mlp_up: Some(&bridge.up),
            forward_operands: true,
        };
        let mut h6_values = None;
        let mut head_tail = None;
        let mut interlayer_end = Vec::with_capacity(INTERLAYER_VALUES);
        let mut interlayer = [None; INTERLAYER_VALUES];
        let mut attention_end = Vec::with_capacity(NUMERATOR_HEADS);
        let mut attention_numerators = [E::zero(); NUMERATOR_HEADS];
        let mut row_scales = [E::zero(); ROW_SCALE_VALUES];
        let mut row_scale_end = Vec::with_capacity(ROW_SCALE_VALUES);
        let mut up_values = [E::zero(); UP_VALUES];
        let mut up_end = Vec::with_capacity(UP_VALUES);
        let frac = CHAIN_LAYER_COLS.with(|state| {
            state.borrow().as_ref().and_then(|s| s.forward_operands.as_ref()).map(|s| s.frac)
        }).ok_or_else(|| err("missing forward operand fractions"))?;
        let mut forward_values = [[E::zero(); fwd_operands::PER_LAYER]; zkml_reduction::tv::f8_contract::N_LAYERS];
        let mut normed_values = [[E::zero(); zkml_reduction::tv::b3_normed_operands::PER_LAYER]; zkml_reduction::tv::f8_contract::N_LAYERS];
        let mut gate_values = [E::zero(); zkml_reduction::tv::f8_contract::N_LAYERS];
        let mut b2_silu_prime = [E::zero(); zkml_reduction::tv::f8_contract::N_LAYERS];
        let mr14 = crate::skel::v4::end::model_root().ok_or_else(|| err("missing committed MR14 for backward GEMM weights"))?;
        let dgrad = crate::tv::b3_dgrad_run::DgradProver { run: &mut dgrad_run, mr14, br14, step: context, weights: fw };
        crate::tv::b3_layers_gpu::prove_with_gradient_bridges(t, homes, &mut |lay, roots, homes| {
            let scope = Some(lay.map.layer);
            let layouts = nano_layer_wgrad_layouts(lay).map_err(|r| err(r.why))?;
            let outputs = run.prove_scope(&context, &br14, scope, roots, &layouts, Some(homes))?;
            let block = floor_block(scope).map_err(|r| err(r.why))?;
            let (point, lambda, end) = bridge.prove_floor(&context, &br14, block, roots)?;
            let source = layer_floor_source_claim(lay, &point, lambda, end.value).map_err(|r| err(r.why))?;
            floors[block] = end.value;
            layer_floors.push(end);
            let mut source_claims = vec![source];
            if lay.map.layer == 0 {
                let h6 = bridge.prove_h6(&context, &br14, &head.layout, &head.roots, lay, roots)?;
                source_claims.extend(h6.layer);
                head_bridge.extend(h6.head);
                h6_values = Some(h6.values);
            }
            if lay.map.layer == HEAD_TAIL_LAYER {
                let tail = HeadTailContext { step: context, br14, head_roots: head.roots, layer_roots: *roots };
                let (values, claims) = bridge.head_tail.prove(&head.layout, lay, &tail)?;
                source_claims.extend(claims.layer);
                head_bridge.extend(claims.head);
                head_tail = Some(values);
            }
            let joined = bridge.interlayer.prove_layer(&context, &br14, lay, roots)?;
            source_claims.extend(joined.layer);
            interlayer_end.extend(joined.end);
            for (index, value) in joined.values {
                if interlayer[index].replace(value).is_some() {
                    return Err(err("duplicate Nano inter-layer claim"));
                }
            }
            let attention = bridge.attention.prove_layer(&context, &br14, lay, roots)?;
            let start = head_index(lay.map.layer, 0).map_err(|r| err(r.why))?;
            attention_numerators[start..start + HEADS_PER_LAYER].copy_from_slice(&attention.values);
            source_claims.extend(attention.layer);
            attention_end.extend(attention.end);
            for norm in 0..2 {
                let index = 2 * lay.map.layer as usize + norm;
                let (point, mask) = row_scale_point(&context, &br14, roots, index).map_err(|r| err(r.why))?;
                let frac = ch0.layer_k[index];
                let factor = row_scale_factor(frac).map_err(|r| err(r.why))?;
                let value = factor * eval_mle_base(&ch0.layer_u[index], &point)
                    + mask * zkml_reduction::tv::b3_gemm_ver::home_value(bridge.row_scale_home(index)?);
                let [source, end] = row_scale_claims(lay, pe_opts, norm, frac, &point, mask, value).map_err(|r| err(r.why))?;
                row_scales[index] = value;
                source_claims.push(source);
                row_scale_end.push(end);
            }
            let (source, end) = bridge.up.prove_layer(&context, &br14, lay, roots)?;
            up_values[lay.map.layer as usize] = end.value;
            source_claims.push(source);
            up_end.push(end);
            let layer = lay.map.layer;
            let h_shift = i32::try_from(fv.caps[layer as usize].mlp.operand_shift())
                .map_err(|_| err("invalid forward MLP operand shift"))?;
            let ctx = fwd_operands::Context { step: &context, br14: &br14, roots, geo: &g, h_shift, common: &frac };
            let forward = forward_end.entry(layer).or_default();
            for (index, operand) in fwd_operands::OPERANDS.iter().enumerate() {
                let home = zkml_reduction::tv::b3_gemm_ver::home_value(&forward_operand_pad(layer, index)?);
                let join = fwd_operands::join(&ctx, lay, index, |point, mask| {
                    eval_bwd_col_chain(layer, BwdCol::View(operand.view), point)
                        .map(|value| value + mask * home)
                        .map_err(|why| zkml_reduction::skel::v4v::Refused {
                            site: zkml_reduction::skel::v4v::V4Site::Input, why,
                        })
                }).map_err(|r| err(r.why))?;
                source_claims.push(join.backward);
                forward.push(join.forward);
                forward_values[layer as usize][index] = join.value;
            }
            let ctx = normed_operands::Context { step: &context, br14: &br14, roots };
            let normalized = normed_operands::layer_joins(&ctx, lay, |operand, point, mask| {
                normed_operand_value(layer, operand, point, mask)
            }).map_err(|e| err(e.why))?;
            for (index, join) in normalized.into_iter().enumerate() {
                source_claims.push(join.backward);
                forward.push(join.forward);
                normed_values[layer as usize][index] = join.value;
            }
            use zkml_reduction::tv::b3_swiglu_products::{CODE_HOME, GATE_CODE, code_join};
            let code_pad = forward_operand_pad(layer, CODE_HOME)?;
            let swiglu = CHAIN_LAYER_COLS.with(|state| {
                let state = state.borrow();
                let (offset, codes) = state.as_ref().and_then(|s| s.gate_codes.get(&layer))
                    .ok_or_else(|| err("forward gate codes were not committed"))?;
                let source = zkml_reduction::tv::deg5_zc::AtomSpec { offset: *offset, ..GATE_CODE };
                let words = SecretVec::new(codes.iter().map(|&code| B::from(u64::from(code))).collect());
                code_join(&context, &br14, roots, source, lay, |z, mask| {
                    Ok(eval_mle_base(&words, z) + mask * zkml_reduction::tv::b3_gemm_ver::home_value(&code_pad))
                }).map_err(|r| err(r.why))
            })?;
            gate_values[layer as usize] = swiglu.forward.value;
            source_claims.push(swiglu.backward);
            forward.push(swiglu.forward);
            use zkml_reduction::tv::b2_silu_prime::{DERIVATIVE_HOME, derivative_join};
            let pad = forward_operand_pad(layer, DERIVATIVE_HOME)?;
            let home = zkml_reduction::tv::b3_gemm_ver::home_value(&pad);
            let derivative = derivative_join(&context, &br14, roots, &g, lay, |point, mask| {
                eval_bwd_col_chain(layer, BwdCol::BwdDsiluPrime, point)
                    .map(|value| value + mask * home)
                    .map_err(|why| zkml_reduction::skel::v4v::Refused {
                        site: zkml_reduction::skel::v4v::V4Site::Input, why,
                    })
            }).map_err(|r| err(r.why))?;
            b2_silu_prime[layer as usize] = derivative.b2.value;
            forward.push(derivative.b2);
            source_claims.push(derivative.b3);
            Ok((outputs, source_claims))
        }, Some(dgrad))?;
        let h6_values = h6_values.ok_or_else(|| err("missing Nano layer-0 to H6 openings"))?;
        let hn1_context = Hn1Context { step: context, br14, mr14, head_roots: head.roots, w_unemb_frac: bridge.w_unemb_frac };
        let weights = ScrubVec::new(p.download_base(w_unemb));
        let (hn1, hn1_claims) = bridge.hn1.prove(&head.layout, &hn1_context, &weights)?;
        drop(weights);
        head_bridge.extend(hn1_claims.head);
        let (hn2, hn2_claims) = head.hn2.ok_or_else(|| err("missing committed Nano HN2 proof"))?;
        head_bridge.extend(hn2_claims.head);
        NANO_WGRAD_HEAD.with(|s| *s.borrow_mut() = Some((head_wgrad, head_bridge)));
        let (wgrads, mut claims) = run.finish()?;
        claims.extend(layer_floors);
        claims.push(head_floor);
        claims.extend(scatter_claims.end);
        claims.push(hn1_claims.model);
        claims.push(hn2_claims.end);
        claims.push(ce_claims.end);
        claims.extend(interlayer_end);
        let a17_source = ScrubVec::new(p.download_base(&st.dlogits));
        let (a17, a17_claims) = bridge.a17.prove((1, lay.seq, lay.layers), &context, &br14, &a17_source)?;
        drop(a17_source);
        let (gnf_a17, gnf_a17_claim) = bridge.gnf_a17.prove((1, lay.seq, lay.layers), &context, &br14)?;
        if attention_end.len() != NUMERATOR_HEADS {
            return Err(err("missing Nano attention numerator source openings"));
        }
        claims.extend(attention_end);
        claims.extend(a17_claims);
        claims.push(gnf_a17_claim);
        claims.push(x0_claim);
        claims.extend(row_scale_end);
        claims.extend(loss_end);
        let interlayer: Option<Vec<_>> = interlayer.into_iter().collect();
        let interlayer = interlayer.and_then(|xs| xs.try_into().ok())
            .ok_or_else(|| err("missing Nano inter-layer claims"))?;
        let head_tail = head_tail.ok_or_else(|| err("missing Nano HN2 to layer-7 claims"))?;
        if up_end.len() != UP_VALUES {
            return Err(err("missing Nano MLP Up source openings"));
        }
        claims.extend(up_end);
        bridge.up.start_forward()?;
        let (dgrad, dgrad_end) = dgrad_run.finish()?;
        claims.extend(dgrad_end);
        let bridge = GradientBridgePayload {
            floors, h6_values,
            scatter: scatter.encode().map_err(|e| err(format!("Nano scatter proof: {e}")))?,
            head_norms: Some(HeadNormMessages {
                hn1: hn1.encode().map_err(|e| err(format!("Nano HN1 proof: {e:?}")))?,
                hn2: hn2.encode(),
                joined: Some(JoinedBackwardMessages {
                    head_tail,
                    ce_denom,
                    interlayer,
                    attention_numerators: Some(attention_numerators),
                    a17_scales: Some(a17.encode()?),
                    row_scales: Some(row_scales),
                    loss_numerators: None,
                    up_values: Some(up_values),
                    dgrad: Some(dgrad),
                    forward_operands: Some(fwd_operands::ForwardOperandPayload { legacy_frac: None, values: forward_values, gate_codes: gate_values }),
                    normed_operands: Some(normed_values),
                    b2_silu_prime: Some(b2_silu_prime),
                    gnf_a17: Some(gnf_a17.encode()?),
                    x0_frac: Some(x0_proof.encode()?),
                }),
            }),
        };
        NANO_WGRAD_END.with(|s| *s.borrow_mut() = Some(NanoGradientEnd { wgrads, bridge, claims }));
        b3_attention_numerator_run::start_forward()?;
    } else if crate::tv::head_bwd_gpu::enabled() {
        let home6 = ScrubVal::new(book.o6_words(plan.head_tie.1 .1)?);
        let normed = ScrubVec::new(p.download_base(fv.normed));
        crate::tv::head_bwd_gpu::commit(t, &normed, final_rf_frac, &home6, &tokens_u32, ce.mant)?;
    }
    if !NANO_WGRAD_ENABLED.with(|s| s.get()) && crate::tv::b3_layers_gpu::enabled() {
        crate::tv::b3_layers_gpu::prove(t)?;
    }

    // Runtime state of masked finals (`a, kappa, point`) and split pads / wire scalars.
    let mut vals: BTreeMap<Fk, (E, E)> = BTreeMap::new();
    let mut pts: BTreeMap<Fk, Vec<E>> = BTreeMap::new();
    let rhos: BTreeMap<String, Vec<E>> = BTreeMap::new();
    let mut o6_lins: Vec<LinClaim<E>> = Vec::with_capacity(sched.len() + aux_sched.len() + gr.head_claims.len());
    let l_lins: BTreeMap<u32, Vec<LinClaim<E>>> = (0..g.layers).map(|l| (l, Vec::new())).collect();

    let read_o6_pad = |grp: u32| -> Result<E, String> { book.o6(grp) };
    let t_ds = Instant::now();

    // ---- 1. 142 D-s units (`ds_schedule` order, matching `m1_bwd_chain::Eng::ds_units`) ----
    let mut split: Option<(Vec<E>, E, u64, E)> = None;
    let mut a_scat_val = E::zero();
    for (i, spec) in sched.iter().enumerate() {
        let (k, base, nf) = spec.kind.rounds(&g);
        let (degs, ts) = ds_degs(k, base, nf);
        let (slot_at, slot_log) = slot6(&spec.slot)?;
        let (offset, log_size) = sub_slot(slot_at, slot_log, spec.head)
            .ok_or_else(|| err(format!("D-s {} head {:?}", spec.name(), spec.head)))?;
        let lg = log_size as usize;

        // Exact `m1_bwd_chain::ds_units` + `DsRun::unit` challenge order:
        let rho = match spec.kind.source() {
            PointSource::Given => bwd_given_point(t, lg),
            PointSource::Fresh => challenges(&mut TView::new(t), DS_RHO, lg),
            PointSource::Split => split.as_ref().ok_or_else(|| err("HeadDu before Scatter"))?.0.clone(),
        };

        let ops = operands_ex(p, &st, fv, spec, &rho, true)?;
        let scal = spec.kind.scale_pow2(&header_scales, &g);
        let (claim_in, s_cell) = match spec.kind {
            DsKind::Scatter => {
                let (cell, grp) = plan.scatter_pad.ok_or_else(|| err("no scatter_pad"))?;
                let m0 = read_o6_pad(grp)?;
                let sum = ScrubVal::new(host_sum(p, &ops));
                let a = sum.get() + m0;
                absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);
                a_scat_val = a;
                split = Some((rho.clone(), a, cell, m0));
                (a, Some(cell))
            }
            DsKind::HeadDu => {
                let (_, a, cell, _) = split.as_ref().ok_or_else(|| err("HeadDu before Scatter"))?;
                (-*a, Some(*cell))
            }
            _ => (E::zero(), None),
        };

        let name = spec.name();
        let home_ms = ScrubVec::new(
            spec.final_layers()
                .into_iter()
                .enumerate()
                .map(|(atom, layer)| {
                    let f = fk(Fam::Ds, name.clone(), atom, layer);
                    let h = *plan.homes.get(&f).ok_or_else(|| err(format!("no home for {f:?}")))?;
                    book.home(h)
                })
                .collect::<Result<Vec<E>, String>>()?,
        );
        let bp = &plan.ds_blocks[i];
        let base_op = if matches!(ops, Ops::Three { .. }) { 1 } else { 0 };
        let nw = mask_words(&degs);
        let buf = seed
            .msc_masks_dev(bp.space, bp.inst, 0, nw)
            .map_err(|e| err(format!("D-s {name} masks: {e:?}")))?;
        let effs = MaskEffs::Dev { buf, degs: degs.clone() };
        let atoms: Vec<MscAtom> = (0..nf)
            .map(|m| MscAtom { t: ts[m] as u32, op: base_op + m as u32, m: home_ms[m] })
            .collect();
        let _msc_tls = MscTlsGuard;
        set_msc_input_claim(claim_in);
        set_msc_atoms_at(SITE_DS, atoms);
        let mut pre = |t: &mut Transcript, mu_t: E| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t);
        let run = match &ops {
            Ops::Two { f, g: gop, open: false } => p.sumcheck_resident_masked_d(f, gop, t, effs, &mut pre),
            Ops::Two { f, g: gop, open: true } => p.sumcheck_resident_masked_open_d(f, gop, t, effs, &mut pre),
            Ops::Three { eq, a, b } => p.sumcheck3_resident_masked_d(eq, a, b, t, effs, Sc3Open { a: true, b: true }, &mut pre),
        };
        drop(_msc_tls);
        let mut run = run.map_err(|e| err(format!("D-s {i} {name}: {e}")))?;
        drop(ops);

        let finals = match (nf, run.a_final, run.b_final) {
            (1, None, _) => vec![run.f_final],
            (2, Some(a), Some(b)) => vec![a, b],
            (2, None, Some(b)) => vec![run.f_final, b],
            _ => return Err(err(format!("D-s {name}: closing values not opened"))),
        };
        absorb_ext(&mut TView::new(t), SC_FINALS, &finals);

        let phi = phi_of(spec.kind, &rho, nm, nv, &run.point, &finals)?;
        let wgt = ds_weight(run.eps, scal, k).ok_or_else(|| err(format!("D-s {name}: weight")))?;
        let mut extra = Vec::with_capacity(2);
        if spec.kind != DsKind::Scatter {
            extra.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: rho.clone(), coef: -wgt });
        }
        if let Some(cell) = s_cell {
            let wt = if spec.kind == DsKind::Scatter { wgt } else { -wgt };
            extra.push(scalar_group_term(ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell, kappa: E::one() }, wt)?);
        }
        let lc = build_ds_closing_lin_claim(ORACLE_BOUNDARY, &bp.cells, &degs, &run.point, run.v, run.eps, phi, extra)?;
        o6_lins.push(lc);

        let kappas: Vec<E> = ts.iter().map(|&tr| kappa(run.point[tr])).collect();
        for (atom, layer) in spec.final_layers().into_iter().enumerate() {
            let f = fk(Fam::Ds, name.clone(), atom, layer);
            let point = match (spec.kind, atom) {
                (DsKind::CeDenom, _) => [run.point.as_slice(), &rho].concat(),
                (DsKind::Wgrad(sc), _) => {
                    let lo = match sc {
                        ScaleOf::HiddenOp | ScaleOf::One => nm,
                        ScaleOf::MlpNorm => g.n_ff as usize,
                        ScaleOf::AttnNorm => g.n_head_dim as usize,
                    };
                    if atom == 0 {
                        [&rho[lo.min(rho.len())..], run.point.as_slice()].concat()
                    } else {
                        [&rho[..lo.min(rho.len())], run.point.as_slice()].concat()
                    }
                }
                (DsKind::Tgt, _) => [&rho[..nv.min(rho.len())], run.point.as_slice()].concat(),
                (DsKind::Dot { .. } | DsKind::Gain, _) => run.point.clone(),
                (DsKind::Scatter | DsKind::HeadDu, 0) => [&rho[nm.min(rho.len())..], run.point.as_slice()].concat(),
                (DsKind::Scatter | DsKind::HeadDu, _) => [&rho[..nm.min(rho.len())], run.point.as_slice()].concat(),
            };
            vals.insert(f.clone(), (finals[atom], kappas[atom]));
            pts.insert(f, point);
        }
        payload.ds_units.push(WireMaskedUnit {
            mu_t: run.mu_t,
            round_polys: std::mem::take(&mut run.rounds),
            finals,
        });
    }
    payload.a_scat = a_scat_val;
    let d_ds = t_ds.elapsed();

    // Helper: evaluate a target term (for `u.shifts` and direct opens).
    let eval_target = |p: &mut GpuPipeline, tg: &Target, point: &[E], l: Option<u32>| -> Result<E, String> {
        match (tg, l) {
            (Target::O6(name), _) => {
                let (_, log) = slot6(name)?;
                eval_o6_slot_chain(p, &dl, &st, fv, name, &chain_fit(point, log as usize))
            }
            (Target::Col(c), Some(layer)) => {
                let sl = bwd_col_slot(&g, layer, *c)?;
                eval_bwd_col_chain(layer, *c, &chain_fit(point, sl.log_size as usize))
            }
            (Target::View(v), Some(layer)) => {
                let sl = bwd_col_slot(&g, layer, BwdCol::View(*v))?;
                eval_bwd_col_chain(layer, BwdCol::View(*v), &chain_fit(point, sl.log_size as usize))
            }
            (Target::OneHot, _) => {
                let pt = chain_fit(point, nv + ls);
                Ok(onehot_mle(&tokens_u32, nv, &pt))
            }
            _ => Err(err(format!("eval_target: unsupported {tg:?} at {l:?}"))),
        }
    };

    let target_term = |tg: &Target, point: &[E], coef: E, l: Option<u32>| -> Result<LinTerm<E>, String> {
        match (tg, l) {
            (Target::O6(name), _) => {
                let (offset, log) = slot6(name)?;
                Ok(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size: log, point: chain_fit(point, log as usize), coef })
            }
            (Target::Col(c), Some(layer)) => {
                let sl = bwd_col_slot(&g, layer, *c)?;
                Ok(LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: sl.offset,
                    log_size: sl.log_size,
                    point: chain_fit(point, sl.log_size as usize),
                    coef,
                })
            }
            (Target::View(v), Some(layer)) => {
                let sl = bwd_col_slot(&g, layer, BwdCol::View(*v))?;
                Ok(LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: sl.offset,
                    log_size: sl.log_size,
                    point: chain_fit(point, sl.log_size as usize),
                    coef,
                })
            }
            _ => Err(err(format!("target_term: unsupported {tg:?} at {l:?}"))),
        }
    };

    let home_lin_term = |h: ChainHome, coef: E, want_oracle: u32| -> Result<LinTerm<E>, String> {
        match h {
            ChainHome::O6 { cell, .. } if want_oracle == ORACLE_BOUNDARY => {
                chain_home_term(ORACLE_BOUNDARY, cell, coef)
            }
            ChainHome::Layer { rel_cell, .. } if want_oracle == ORACLE_LAYER_MAIN => {
                chain_home_term(ORACLE_LAYER_MAIN, slot_base(LAYER_LOG_N) + rel_cell, coef)
            }
            _ => Err(err(format!("home {h:?} off oracle {want_oracle}"))),
        }
    };

    // Track `head_direct` absorption (matching `Eng::wire`).
    let wire_absorbed = std::collections::BTreeSet::<usize>::new();
    let head_direct = vec![E::zero(); gr.head_claims.len()];

    // Pre-populate free `head_direct` scalars from their exact algebraic definitions as soon as
    // their upstream finals exist:
    // - `0` (`ce_exp_logits_bind`, Pad::Denom): `a_ce_denom - kappa_ce_denom * m_ce_denom + m_Denom`
    // - `9` (`bwd_gain_final_dout_close`, Pad::Gain): `a_bgf - kappa_bgf * m_bgf + m_Gain`
    // - `11` (`ce_probs_open_ce_grad`, Pad::Diff): `ce_probs(p_diff) + m_Diff` (filled in `head_claims`)
    // - `14` (`final_drms_t1_rf_close`, Pad::Term): absorbed at `final_drms_term1` (`SplitFresh`)

    // The honest witness tables of a `USpec`, each the exact operand of its equation.
    let build_unit_tables = |p: &mut GpuPipeline, u: &USpec, base: &[E]| -> Result<Vec<ScrubVec<E>>, String> {
        let ch = st.chain.as_ref().ok_or_else(|| err("no chain head state"))?;
        let n_tbl = 1usize << u.k;
        let n_span = match u.span {
            Span::Full => u.k,
            Span::Low(n) | Span::High(n) => n as usize,
        };
        let bfit = chain_fit(base, n_span);
        let idx_of = |pre: &str| -> Result<usize, String> {
            u.name.strip_prefix(pre).and_then(|s| s.parse().ok()).ok_or_else(|| err(format!("bad unit name {}", u.name)))
        };
        let layer = || u.layer.ok_or_else(|| err(format!("{} has no layer", u.name)));
        let chain_of = |l: u32| st.layers[l as usize].chain.as_ref().ok_or_else(|| err(format!("layer {l}: no LayerChainGrads")));
        // A row vector of `S` broadcast over the low `cols` coordinates.
        let bcast = |v: &[B], cols: usize| ScrubVec::new(par_vec(n_tbl, |i| lift(v[i >> cols])));
        // `u` and `u^3 dot` of norm `v`, broadcast over the model columns.
        let norm_tabs = |v: usize| -> (ScrubVec<E>, ScrubVec<E>) {
            let (uu, dd) = (&ch.layer_u[v], &ch.layer_dot[v]);
            let c3 = ScrubVec::new(uu.iter().zip(dd.iter()).map(|(&a, &b)| a * a * a * b).collect());
            (bcast(uu, nm), bcast(&c3, nm))
        };

        match u.name.as_str() {
            "ce_grad" => {
                // `dlogits([r_v || s]) = ce_mult * em(s) * (ce_probs - tgt)([r_v || s])`; `em` is in `anc`.
                let rv = &bfit[..nv];
                let pr_h = dl.get(p, &ch.ce_probs);
                let tg_h = dl.get(p, &ch.tgt);
                let mut pr_r = restrict_low_base(&pr_h, rv);
                let tg_r = restrict_low_base(&tg_h, rv);
                for (a, &b) in pr_r.iter_mut().zip(tg_r.iter()) {
                    *a -= b;
                }
                Ok(vec![pr_r])
            }
            "ce_softmax_div" => {
                // Atom 0 -> O6("ce_probs"), Atom 1 -> O6("ce_denom") (high `ls` vars = row index `i >> nv`).
                let pr_h = dl.get(p, &ch.ce_probs);
                let f0 = lift_vec(&pr_h);
                let den: &[B] = &ch.denom;
                let f1 = ScrubVec::new(par_vec(n_tbl, |i| lift(den[i >> nv])));
                Ok(vec![f0, f1])
            }
            "final_drms_term1" => {
                // Exact Patch 1B: `2^{-k_final} * sum_s eq(rs, s) * u[s] * gnf([rc || s])`.
                let f0 = lift_vec(&ch.final_rf);
                let gnf_h = dl.get(p, &st.gnf);
                let f1 = restrict_low_base(&gnf_h, &bfit[..nm]);
                Ok(vec![f0, f1])
            }
            "final_drms_term2" => {
                // Exact Patch 1B: `-2^{-k_final} 2^{-nm} * sum_s eq(rs, s) * (u[s] * dot[s]) * normed([rc || s])`.
                let nf_h = dl.get(p, fv.normed);
                let f1 = restrict_low_base(&nf_h, &bfit[..nm]);
                let f0 = ScrubVec::new(
                    ch.final_rf
                        .iter()
                        .zip(ch.drms_dot_top.iter())
                        .map(|(&u, &d)| lift(u * d))
                        .collect(),
                );
                Ok(vec![f0, f1])
            }
            "final_drms_c3_dot" => {
                // Exact Patch 1B: Atom 0 -> O6("rowscale_vec_2L") (`u`), Atom 1 -> O6("drms_dot_2L") (`dot`).
                let f0 = lift_vec(&ch.final_rf);
                let f1 = lift_vec(&ch.drms_dot_top);
                Ok(vec![f0, f1])
            }
            "head_batch_dnorm_final" => {
                let gnf_h = dl.get(p, &st.gnf);
                Ok(vec![lift_vec(&gnf_h)])
            }
            "fwd_gain_final" => {
                let nf_h = dl.get(p, fv.normed);
                Ok(vec![restrict_high_base(&nf_h, &bfit[nm..])])
            }
            "bwd_gain_final" => {
                let gnf_h = dl.get(p, &st.gnf);
                Ok(vec![restrict_high_base(&gnf_h, &bfit[nm..])])
            }
            n if n.starts_with("eval_bridge_read_") => {
                let l = u.layer.ok_or_else(|| err("bridge_read no layer"))?;
                Ok(vec![with_bwd_col(l, BwdCol::BwdGradOut, lift_vec)?])
            }
            n if n.starts_with("eval_bridge_write_") => {
                let l = u.layer.ok_or_else(|| err("bridge_write no layer"))? as usize;
                let idx = l.checked_sub(1).ok_or_else(|| err(format!("grad_x_{l} out of 1..=L")))?;
                let gx = ch.grad_x.get(idx).ok_or_else(|| err(format!("no grad_x_{l}")))?;
                let gx_h = dl.get(p, gx);
                Ok(vec![lift_vec(&gx_h)])
            }
            n if n.starts_with("fwd_gain_mlp_") => {
                let l = u.layer.ok_or_else(|| err("fwd_gain_mlp no layer"))?;
                let r = &bfit[nm..];
                Ok(vec![with_bwd_col(l, BwdCol::BwdNormedPre, |c| restrict_high_base(c, r))?])
            }
            n if n.starts_with("fwd_gain_attn_") => {
                let l = u.layer.ok_or_else(|| err("fwd_gain_attn no layer"))?;
                let r = &bfit[nm..];
                Ok(vec![with_bwd_col(l, BwdCol::BwdN1Pre, |c| restrict_high_base(c, r))?])
            }
            n if n.starts_with("bwd_gain_mlp_") => {
                let l = u.layer.ok_or_else(|| err("bwd_gain_mlp no layer"))? as usize;
                let gn_h = dl.get(p, &st.layers[l].gn);
                Ok(vec![restrict_high_base(&gn_h, &bfit[nm..])])
            }
            n if n.starts_with("bwd_gain_attn_") => {
                let l = u.layer.ok_or_else(|| err("bwd_gain_attn no layer"))? as usize;
                let gn1_h = dl.get(p, &st.layers[l].gn1);
                Ok(vec![restrict_high_base(&gn1_h, &bfit[nm..])])
            }
            "drms_mlp.0" | "drms_attn.0" => {
                let l = layer()?;
                let mlp = u.name == "drms_mlp.0";
                let (ub, c3b) = norm_tabs(2 * l as usize + usize::from(mlp));
                let lg = &st.layers[l as usize];
                let gn = lift_vec(&dl.get(p, if mlp { &lg.gn } else { &lg.gn1 }));
                let x = with_bwd_col(l, BwdCol::View(if mlp { View::XMid } else { View::X }), lift_vec)?;
                Ok(vec![ub, gn, c3b, x])
            }
            "c3_mlp.0" | "c3_attn.0" => {
                let v = 2 * layer()? as usize + usize::from(u.name == "c3_mlp.0");
                let uu = lift_vec(&ch.layer_u[v]);
                Ok(vec![ScrubVec::new(uu.to_vec()), ScrubVec::new(uu.to_vec()), uu, lift_vec(&ch.layer_dot[v])])
            }
            "batch_gn_mlp.0" => Ok(vec![lift_vec(&dl.get(p, &st.layers[layer()? as usize].gn))]),
            "batch_gn_attn.0" => Ok(vec![lift_vec(&dl.get(p, &st.layers[layer()? as usize].gn1))]),
            "split_gate_up.0" => {
                let l = u.layer.ok_or_else(|| err("split_gate_up no layer"))? as usize;
                let lc = st.layers[l].chain.as_ref().ok_or_else(|| err("no LayerChainGrads"))?;
                let f0 = lift_vec(&dl.get(p, &lc.gn_a));
                let f1 = lift_vec(&dl.get(p, &lc.gn_b));
                Ok(vec![f0, f1])
            }
            "split_qkv.0" => {
                let l = u.layer.ok_or_else(|| err("split_qkv no layer"))? as usize;
                let lc = st.layers[l].chain.as_ref().ok_or_else(|| err("no LayerChainGrads"))?;
                let mut ts = Vec::with_capacity(lc.leg_q.len() + lc.leg_k.len() + lc.leg_v.len());
                for d in &lc.leg_q {
                    ts.push(lift_vec(&dl.get(p, d)));
                }
                for d in &lc.leg_k {
                    ts.push(lift_vec(&dl.get(p, d)));
                }
                for d in &lc.leg_v {
                    ts.push(lift_vec(&dl.get(p, d)));
                }
                Ok(ts)
            }
            "batch_grad_gate.0" => {
                let l = u.layer.ok_or_else(|| err("batch_grad_gate no layer"))? as usize;
                let ga_h = dl.get(p, &st.layers[l].ga);
                Ok(vec![lift_vec(&ga_h)])
            }
            "batch_grad_up.0" => {
                let l = u.layer.ok_or_else(|| err("batch_grad_up no layer"))? as usize;
                let gb_h = dl.get(p, &st.layers[l].gb);
                Ok(vec![lift_vec(&gb_h)])
            }
            "dsilu.0" => {
                let l = u.layer.ok_or_else(|| err("dsilu no layer"))?;
                let lc = st.layers[l as usize].chain.as_ref().ok_or_else(|| err("no LayerChainGrads"))?;
                let f0 = lift_vec(&dl.get(p, &lc.gs));
                let f1 = with_bwd_col(l, BwdCol::BwdDsiluPrime, lift_vec)?;
                Ok(vec![f0, f1])
            }
            "dmul.0" => {
                let l = u.layer.ok_or_else(|| err("dmul no layer"))?;
                let lc = st.layers[l as usize]
                    .chain
                    .as_ref()
                    .ok_or_else(|| err(format!("layer {l}: no LayerChainGrads")))?;
                let f0 = lift_vec(&dl.get(p, &lc.gh));
                let f1 = with_bwd_col(l, BwdCol::BwdSilu, lift_vec)?;
                let f2 = with_bwd_col(l, BwdCol::View(View::Up), lift_vec)?;
                Ok(vec![f0, f1, f2])
            }
            "batch_grad_out.0" => {
                let l = u.layer.ok_or_else(|| err("batch_grad_out no layer"))?;
                Ok(vec![with_bwd_col(l, BwdCol::BwdGradOut, lift_vec)?])
            }
            "batch_normed.0" => {
                let l = u.layer.ok_or_else(|| err("batch_normed no layer"))?;
                Ok(vec![with_bwd_col(l, BwdCol::BwdNormedPre, lift_vec)?])
            }
            "batch_n1.0" => {
                let l = u.layer.ok_or_else(|| err("batch_n1 no layer"))?;
                Ok(vec![with_bwd_col(l, BwdCol::BwdN1Pre, lift_vec)?])
            }
            n if n.starts_with("batch_q_pre.") => {
                let l = u.layer.ok_or_else(|| err("batch_q_pre no layer"))? as usize;
                let h: usize = n
                    .strip_prefix("batch_q_pre.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad batch_q_pre {n}")))?;
                let gq_h = dl.get(p, &st.layers[l].gq_pre[h]);
                Ok(vec![lift_vec(&gq_h)])
            }
            n if n.starts_with("batch_k_pre.") => {
                let l = u.layer.ok_or_else(|| err("batch_k_pre no layer"))? as usize;
                let j: usize = n
                    .strip_prefix("batch_k_pre.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad batch_k_pre {n}")))?;
                let gk_h = dl.get(p, &st.layers[l].gk_pre[j]);
                Ok(vec![lift_vec(&gk_h)])
            }
            n if n.starts_with("batch_v.") => {
                let l = u.layer.ok_or_else(|| err("batch_v no layer"))? as usize;
                let j: usize = n
                    .strip_prefix("batch_v.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad batch_v {n}")))?;
                let gv_h = dl.get(p, &st.layers[l].gv[j]);
                Ok(vec![lift_vec(&gv_h)])
            }
            n if n.starts_with("split_k_contrib.") => {
                let l = u.layer.ok_or_else(|| err("split_k_contrib no layer"))? as usize;
                let lc = st.layers[l].chain.as_ref().ok_or_else(|| err("no LayerChainGrads"))?;
                let ts = lc.gk_h.iter().map(|v| lift_vec(v)).collect();
                Ok(ts)
            }
            n if n.starts_with("split_v_contrib.") => {
                let l = u.layer.ok_or_else(|| err("split_v_contrib no layer"))? as usize;
                let lc = st.layers[l].chain.as_ref().ok_or_else(|| err("no LayerChainGrads"))?;
                let ts = lc.gv_h.iter().map(|v| lift_vec(v)).collect();
                Ok(ts)
            }
            n if n.starts_with("grad_av_2.") => {
                // Exact Patch 1C Matmul (`Span::High(14)`): `gv_h(rd, rk) = sum_q P_h(rk, q) * gavn_h(rd, q)`.
                let l = u.layer.ok_or_else(|| err("grad_av_2 no layer"))?;
                let h: usize = n
                    .strip_prefix("grad_av_2.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad grad_av_2 head {n}")))?;
                let lc = st.layers[l as usize]
                    .chain
                    .as_ref()
                    .ok_or_else(|| err(format!("layer {l}: no LayerChainGrads")))?;
                let (rd, rk) = bfit.split_at(nd);
                let f0 = with_bwd_col(l, BwdCol::View(View::P(h as u32)), |ph| restrict_low_base(ph, rk))?;
                let gavn_h = dl.get(p, &lc.gavn[h]);
                let f1 = restrict_low_base(&gavn_h, rd);
                Ok(vec![f0, f1])
            }
            n if n.starts_with("rope_vjp_q.") => Ok(vec![lift_vec(&chain_of(layer()?)?.gqr_h[idx_of("rope_vjp_q.")?])]),
            n if n.starts_with("rope_vjp_k.") => Ok(vec![lift_vec(&chain_of(layer()?)?.gk_r[idx_of("rope_vjp_k.")?])]),
            n if n.starts_with("grad_scores_1.") => {
                // gqr(d, q) = sum_k gsc(k, q) K(d, k): base [d | q]
                let (l, h) = (layer()?, idx_of("grad_scores_1.")?);
                let j = h >> (g.q_heads_log - g.kv_heads_log);
                let f0 = restrict_high_base(&chain_of(l)?.gsc_h[h], &bfit[nd..]);
                let f1 = with_bwd_col(l, BwdCol::View(View::K(j as u32)), |kd| restrict_low_base(kd, &bfit[..nd]))?;
                Ok(vec![f0, f1])
            }
            n if n.starts_with("grad_scores_2.") => {
                // gk_h(d, k) = sum_q gsc(k, q) Q_h(d, q): base [d | k]
                let (l, h) = (layer()?, idx_of("grad_scores_2.")?);
                let f0 = restrict_low_base(&chain_of(l)?.gsc_h[h], &bfit[nd..]);
                let f1 = with_bwd_col(l, BwdCol::View(View::Q(h as u32)), |qd| restrict_low_base(qd, &bfit[..nd]))?;
                Ok(vec![f0, f1])
            }
            n if n.starts_with("batch_gsc.") => Ok(vec![lift_vec(&chain_of(layer()?)?.gsc_h[idx_of("batch_gsc.")?])]),
            n if n.starts_with("dsoftmax.") => {
                let (l, h) = (layer()?, idx_of("dsoftmax.")?);
                let lc = chain_of(l)?;
                let ph = with_bwd_col(l, BwdCol::View(View::P(h as u32)), lift_vec)?;
                Ok(vec![ph, lift_vec(&lc.gp_h[h]), bcast(&lc.dsm_h[h], ls)])
            }
            n if n.starts_with("dsm_dot.") => {
                let (l, h) = (layer()?, idx_of("dsm_dot.")?);
                let ph = with_bwd_col(l, BwdCol::View(View::P(h as u32)), lift_vec)?;
                Ok(vec![ph, lift_vec(&chain_of(l)?.gp_h[h])])
            }
            n if n.starts_with("batch_gp.") => Ok(vec![lift_vec(&chain_of(layer()?)?.gp_h[idx_of("batch_gp.")?])]),
            n if n.starts_with("grad_av_1.") => {
                // gp(k, q) = sum_d gavn(d, q) V(d, k): base [k | q]
                let (l, h) = (layer()?, idx_of("grad_av_1.")?);
                let j = h >> (g.q_heads_log - g.kv_heads_log);
                let f0 = restrict_high_base(&dl.get(p, &chain_of(l)?.gavn[h]), &bfit[ls..]);
                let f1 = with_bwd_col(l, BwdCol::View(View::V(j as u32)), |vd| restrict_high_base(vd, &bfit[..ls]))?;
                Ok(vec![f0, f1])
            }
            n if n.starts_with("batch_gavn.") => {
                let (l, h) = (layer()?, idx_of("batch_gavn.")?);
                Ok(vec![lift_vec(&dl.get(p, &chain_of(l)?.gavn[h]))])
            }
            n if n.starts_with("batch_k_join.") => {
                let l = u.layer.ok_or_else(|| err("batch_k_join no layer"))?;
                let j: usize = n
                    .strip_prefix("batch_k_join.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad batch_k_join {n}")))?;
                Ok(vec![with_bwd_col(l, BwdCol::View(View::K(j as u32)), lift_vec)?])
            }
            n if n.starts_with("batch_v_join.") => {
                let l = u.layer.ok_or_else(|| err("batch_v_join no layer"))?;
                let j: usize = n
                    .strip_prefix("batch_v_join.")
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| err(format!("bad batch_v_join {n}")))?;
                Ok(vec![with_bwd_col(l, BwdCol::View(View::V(j as u32)), lift_vec)?])
            }
            "batch_grad_attn.0" => {
                let l = u.layer.ok_or_else(|| err("batch_grad_attn no layer"))?;
                Ok(vec![with_bwd_col(l, BwdCol::BwdGradAttn, lift_vec)?])
            }
            other => Err(err(format!("unit {other}: no witness tables"))),
        }
    };

    struct ExecState {
        vals: BTreeMap<Fk, (E, E)>,
        pts: BTreeMap<Fk, Vec<E>>,
        rhos: BTreeMap<String, Vec<E>>,
        o6_lins: Vec<LinClaim<E>>,
        l_lins: BTreeMap<u32, Vec<LinClaim<E>>>,
        wire_absorbed: std::collections::BTreeSet<usize>,
        head_direct: Vec<E>,
        payload: M1BwdChainPayload,
        /// Units and raised W-DS whose honest tables met their claimed sum exactly.
        exact_units: usize,
        exact_wds: usize,
        /// Wall time of unit tables, the exact sum check, masked sumcheck, mask reads, shifts, and W-DS steps.
        tm: [Duration; 6],
        /// Masked units proved and their table cells (`2^k` per table plus the anchor table).
        cells: [u64; 2],
    }
    let mut es = ExecState {
        vals,
        pts,
        rhos,
        o6_lins,
        l_lins,
        wire_absorbed,
        head_direct,
        payload,
        exact_units: 0,
        exact_wds: 0,
        tm: [Duration::ZERO; 6],
        cells: [0; 2],
    };

    // Execute 1 `Step` (Aux unit, Port unit, or raised W-DS) identically to `m1_bwd_chain::Eng::step`.
    let run_step = |es: &mut ExecState,
                    p: &mut GpuPipeline,
                    t: &mut Transcript,
                    step: &Step,
                    layer_wire_units: Option<&mut Vec<WireMaskedUnit>>|
     -> Result<(), String> {
        match step {
            Step::Unit(u) => {
                let degs = u.degs();
                let (degs_chk, ts) = ds_degs(u.k, u.kern.base(), u.nf);
                debug_assert_eq!(degs, degs_chk);
                let n_span = match u.span {
                    Span::Full => u.k,
                    Span::Low(n) | Span::High(n) => n as usize,
                };
                let part = |x: &[E]| -> Vec<E> {
                    let b = chain_fit(x, n_span);
                    match u.span {
                        Span::High(_) => b[n_span - u.k..].to_vec(),
                        _ => b[..u.k].to_vec(),
                    }
                };
                let port = u.fam == Fam::Port;
                let oracle = if port { ORACLE_LAYER_MAIN } else { ORACLE_BOUNDARY };
                let mut claim = E::zero();
                let mut e_in = E::zero();
                let mut anchors: Vec<(E, Vec<E>)> = Vec::new();
                let mut base: Vec<E> = Vec::new();
                let mut edges: Vec<(ChainHome, E)> = Vec::new();
                let mut pad_used: Option<(Pad, E)> = None;

                match &u.start {
                    Start::Inputs(ins) => {
                        let alpha = if ins.len() > 1 {
                            challenges(&mut TView::new(t), BWD_BATCH_ALPHA, 1)[0]
                        } else {
                            E::one()
                        };
                        let mut w = E::one();
                        for f in ins {
                            let (a, kap) = *es.vals.get(f).ok_or_else(|| err(format!("{} missing input {f:?}", u.name)))?;
                            let pt = es.pts.get(f).cloned().unwrap_or_default();
                            let h = *plan.homes.get(f).ok_or_else(|| err(format!("{} missing home {f:?}", u.name)))?;
                            let m_h = book.home(h)?;
                            claim += w * a;
                            e_in += w * kap * m_h;
                            if base.is_empty() {
                                base = chain_fit(&pt, n_span);
                            }
                            anchors.push((w, part(&pt)));
                            edges.push((h, w * kap));
                            w *= alpha;
                        }
                    }
                    Start::Fresh(log) => {
                        base = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                        anchors.push((E::one(), part(&base)));
                    }
                    Start::FreshAvg { half, log } => {
                        let rho: Vec<E> = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                        base = vec![inv_2; *half as usize];
                        base.extend(rho);
                        anchors.push((E::one(), part(&base)));
                    }
                    Start::SplitIn { wire, pad: q, at: f } => {
                        let (_, grp) = *plan.pads.get(q).ok_or_else(|| err(format!("no pad {q:?}")))?;
                        let m_pad = read_o6_pad(grp)?;
                        if es.wire_absorbed.insert(*wire) {
                            // `head_direct[0]` = true `ce_denom` value + `m_Denom`.
                            let (a_in, kap_in) = *es.vals.get(f).ok_or_else(|| err(format!("SplitIn missing {f:?}")))?;
                            let h_in = *plan.homes.get(f).ok_or_else(|| err(format!("SplitIn home {f:?}")))?;
                            let m_in = book.home(h_in)?;
                            es.head_direct[*wire] = a_in - kap_in * m_in + m_pad;
                            absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[*wire]]);
                        }
                        claim = es.head_direct[*wire];
                        e_in = m_pad;
                        let pt = es.pts.get(f).ok_or_else(|| err(format!("SplitIn point {f:?}")))?;
                        base = chain_fit(pt, n_span);
                        anchors.push((E::one(), part(&base)));
                        pad_used = Some((*q, E::one()));
                    }
                    Start::SplitFresh { wire, pad: q, log } => {
                        let (_, grp) = *plan.pads.get(q).ok_or_else(|| err(format!("no pad {q:?}")))?;
                        let m_pad = read_o6_pad(grp)?;
                        base = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                        anchors.push((E::one(), part(&base)));
                        es.rhos.insert(u.name.clone(), base.clone());
                        if es.wire_absorbed.insert(*wire) {
                            // `final_drms_term1` (Patch 1B): exact `2^{-k_final} * sum_s eq(base[nm..], s) * u[s] * gnf([base[..nm] || s]) + m_pad`.
                            let ch = st.chain.as_ref().ok_or_else(|| err("SplitFresh no chain state"))?;
                            let gnf_h = dl.get(p, &st.gnf);
                            let gnf_r = restrict_low_base(&gnf_h, &base[..nm]);
                            let eq_s = eq_tab(&base[nm..]);
                            let true_t1 = inv_2k_final
                                * eq_s
                                    .iter()
                                    .zip(ch.final_rf.iter())
                                    .zip(gnf_r.iter())
                                    .fold(E::zero(), |acc, ((&eq, &rf), &g)| acc + eq * lift(rf) * g);
                            es.head_direct[*wire] = true_t1 + m_pad;
                            absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[*wire]]);
                        }
                        claim = es.head_direct[*wire];
                        e_in = m_pad;
                        pad_used = Some((*q, E::one()));
                    }
                    Start::SplitTwin { wire, pad: q, of } => {
                        let (_, grp) = *plan.pads.get(q).ok_or_else(|| err(format!("no pad {q:?}")))?;
                        let m_pad = read_o6_pad(grp)?;
                        if es.wire_absorbed.insert(*wire) {
                            absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[*wire]]);
                        }
                        claim = -es.head_direct[*wire];
                        e_in = -m_pad;
                        base = es.rhos.get(of).cloned().ok_or_else(|| err(format!("SplitTwin {of} missing")))?;
                        anchors.push((E::one(), part(&base)));
                        pad_used = Some((*q, -E::one()));
                    }
                }

                let (mult, m2) = match u.scale {
                    UnitScale::One => (E::one(), E::zero()),
                    UnitScale::Ce => (ce_mult, E::zero()),
                    UnitScale::Pow2NegFinalRf => (inv_2k_final, E::zero()),
                    UnitScale::NegInvDPow2NegFinalRf => (-(inv_2k_final * inv_d_model), E::zero()),
                    UnitScale::RfLayer(v) => {
                        let m1 = *inv_2k_layer.get(v as usize).ok_or_else(|| err(format!("{}: no row-scale frac {v}", u.name)))?;
                        (m1, m1 * m1 * m1 * inv_d_model)
                    }
                    UnitScale::CScale => (c_scale, E::zero()),
                    UnitScale::Pow2Ls => (pow2_ls, E::zero()),
                };
                let t_sh = Instant::now();
                let mut s_shift = E::zero();
                for tg in &u.shifts {
                    s_shift += eval_target(p, tg, &base, u.layer)?;
                }
                for tg in &u.neg {
                    s_shift -= eval_target(p, tg, &base, u.layer)?;
                }
                es.tm[4] += t_sh.elapsed();

                let home_ms = ScrubVec::new(
                    (0..u.nf)
                        .map(|atom| {
                            let f = u.key(atom);
                            let h = *plan.homes.get(&f).ok_or_else(|| err(format!("no home {f:?}")))?;
                            book.home(h)
                        })
                        .collect::<Result<Vec<E>, String>>()?,
                );

                let t_tb = Instant::now();
                let tables = build_unit_tables(p, u, &base)?;
                let n_tbl = 1usize << u.k;
                let (mut anc, anc1) = match u.kern {
                    Kern::Matmul => (vec![mult; n_tbl], None),
                    Kern::Dmul if anchors.len() == 2 => (
                        eq_tab_scaled(&anchors[0].1, mult * anchors[0].0),
                        Some(eq_tab_scaled(&anchors[1].1, mult * anchors[1].0)),
                    ),
                    Kern::Rms => {
                        let a = anc_table(&anchors, E::one(), u.k);
                        (par_vec(n_tbl, |i| mult * a[i]), Some(par_vec(n_tbl, |i| -m2 * a[i])))
                    }
                    Kern::Rope => (rope_anc_table(&u.name, &anchors, mult, u.k, &rope_c, &rope_s)?, None),
                    _ => (anc_table(&anchors, mult, u.k), None),
                };
                if u.row_mask {
                    if u.kern != Kern::Lin || anc.len() != n_tbl {
                        return Err(err(format!("{} row mask on {:?}", u.name, u.kern)));
                    }
                    anc[n_tbl - 1] = E::zero();
                }
                es.tm[0] += t_tb.elapsed();
                let t_al = Instant::now();
                check_exact_sum(&u.name, u.kern, &anc, anc1.as_deref(), &tables, claim - e_in + s_shift)?;
                es.exact_units += 1;
                es.tm[1] += t_al.elapsed();

                let t_mw = Instant::now();
                let (mask_words, cells) = if port {
                    let l = u.layer.ok_or_else(|| err(format!("port {} no layer", u.name)))?;
                    let bp = plan
                        .layer_port_blocks
                        .get(&(l, u.name.clone()))
                        .ok_or_else(|| err(format!("no layer {l} port block {}", u.name)))?;
                    let nw = mask_words(&degs);
                    let mw = HostSecret::new(
                        seed.msc_masks_in(bp.space, bp.inst, 0, nw)
                            .map_err(|e| err(format!("port {} masks: {e:?}", u.name)))?,
                    );
                    let b1 = slot_base(LAYER_LOG_N);
                    let cs: Vec<u64> = bp.rel_cells.iter().map(|&c| b1 + c).collect();
                    (mw, cs)
                } else {
                    let bp = plan
                        .aux_blocks
                        .get(&(u.name.clone(), u.layer))
                        .ok_or_else(|| err(format!("no aux block {} {:?}", u.name, u.layer)))?;
                    let nw = mask_words(&degs);
                    let mw = HostSecret::new(
                        seed.msc_masks_in(bp.space, bp.inst, 0, nw)
                            .map_err(|e| err(format!("aux {} masks: {e:?}", u.name)))?,
                    );
                    (mw, bp.cells.clone())
                };
                es.tm[3] += t_mw.elapsed();

                es.cells[0] += 1;
                es.cells[1] += ((tables.len() + 1 + usize::from(anc1.is_some())) as u64) << u.k;
                let t_sc = Instant::now();
                let (wire_u, eps, point, sigma, kappas) = prove_uspec_masked_anc(
                    t, u.kern, u.k, &degs, &ts, &mask_words, &home_ms, claim, e_in, s_shift, anc, anc1, tables,
                )?;
                es.tm[2] += t_sc.elapsed();

                let wgt = ds_weight(eps, 0, u.k).ok_or_else(|| err(format!("{} weight", u.name)))?;
                let mut terms = Vec::new();
                let mut kc = None;
                for (j, r) in point.iter().enumerate() {
                    let mut b = mp::round_block_with(&mut kc, *r, degs[j], cells[j])?;
                    for x in b.iter_mut() {
                        x.oracle = oracle;
                    }
                    terms.extend(b);
                }
                for (h, kap) in edges {
                    terms.push(home_lin_term(h, wgt * kap, oracle)?);
                }
                if let Some((q, sign)) = pad_used {
                    let (cell, _) = *plan.pads.get(&q).ok_or_else(|| err(format!("no pad {q:?}")))?;
                    terms.push(chain_home_term(ORACLE_BOUNDARY, cell, wgt * sign)?);
                }
                for tg in &u.shifts {
                    terms.push(target_term(tg, &base, -wgt, u.layer)?);
                }
                for tg in &u.neg {
                    terms.push(target_term(tg, &base, wgt, u.layer)?);
                }
                if let Some(gs) = &u.gamma {
                    let (offset, log) = slot5(gs)?;
                    let anc_r = anchors.iter().fold(E::zero(), |s, (w, a)| s + *w * eval_mle_ext(&eq_tab(a), &point));
                    let coef = eps * anc_r * wire_u.finals[0];
                    terms.push(LinTerm { oracle: ORACLE_MODEL, offset, log_size: log, point: chain_fit(&point, log as usize), coef });
                }
                let lc = LinClaim { terms, value: sigma };
                if port {
                    es.l_lins.entry(u.layer.unwrap_or(0)).or_default().push(lc);
                } else {
                    es.o6_lins.push(lc);
                }

                for (atom, (&a, &kap)) in wire_u.finals.iter().zip(&kappas).enumerate() {
                    let f = u.key(atom);
                    es.vals.insert(f.clone(), (a, kap));
                    es.pts.insert(f, u.fpoint(atom, &base, &point));
                }

                if port {
                    layer_wire_units
                        .ok_or_else(|| err("port unit outside layer"))?
                        .push(wire_u);
                } else {
                    let idx = aux_sched
                        .iter()
                        .position(|a| a.name == u.name && a.layer == u.layer)
                        .ok_or_else(|| err(format!("aux {} {:?} off schedule", u.name, u.layer)))?;
                    es.payload.aux_units[idx] = wire_u;
                }
            }
            Step::Wds(w) => {
                let t_w = Instant::now();
                let e = w.entry;
                let k = e.k;
                let (off, log) = slot5(&w.w_slot)?;
                let (woff, wlog) = sub_slot(off, log, w.sub)
                    .ok_or_else(|| err(format!("raised {} head {:?}", w.w_slot, w.sub)))?;
                let nb = (wlog as usize)
                    .checked_sub(k)
                    .ok_or_else(|| err(format!("raised {} k={k} > wlog={wlog}", e.site)))?;

                let (mu, e_in, input_terms, point) = match &w.input {
                    WIn::Final(f) => {
                        let (a, kap) = *es.vals.get(f).ok_or_else(|| err(format!("wds {} missing {f:?}", e.site)))?;
                        let pt = es.pts.get(f).cloned().unwrap_or_default();
                        let h = *plan.homes.get(f).ok_or_else(|| err(format!("wds {} missing home {f:?}", e.site)))?;
                        let m_h = book.home(h)?;
                        let term = home_lin_term(h, kap, ORACLE_BOUNDARY)?;
                        (a, kap * m_h, vec![term], pt)
                    }
                    WIn::Pad(wire_i, q) => {
                        let (cell, grp) = *plan.pads.get(q).ok_or_else(|| err(format!("no pad {q:?}")))?;
                        let m_pad = read_o6_pad(grp)?;
                        let src = gr.head_claims.iter().find_map(|c| match c {
                            HeadClaim::Bind { fin, pad } if pad == q => Some(fin.clone()),
                            _ => None,
                        });
                        if es.wire_absorbed.insert(*wire_i) {
                            let f_src = src.as_ref().ok_or_else(|| err(format!("WIn::Pad wire {wire_i} has no bound source")))?;
                            let (a_s, kap_s) = *es.vals.get(f_src).ok_or_else(|| err("WIn::Pad missing src"))?;
                            let h_s = *plan.homes.get(f_src).ok_or_else(|| err("WIn::Pad src home"))?;
                            let m_s = book.home(h_s)?;
                            es.head_direct[*wire_i] = a_s - kap_s * m_s + m_pad;
                            absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[*wire_i]]);
                        }
                        let pt = src.and_then(|f| es.pts.get(&f).cloned()).unwrap_or_default();
                        let term = chain_home_term(ORACLE_BOUNDARY, cell, E::one())?;
                        (es.head_direct[*wire_i], m_pad, vec![term], pt)
                    }
                };

                let pfit = chain_fit(&point, nb + ls);
                let (rj, ri) = pfit.split_at(nb);
                let w_base = wds_weight_slice(p, &dl, w_unemb, fw, w)?;
                let w_vec = restrict_high_base(&w_base, rj);
                drop(w_base);
                let f_vec = match e.site {
                    "unembed_t" => {
                        let dlg = dl.get(p, &st.dlogits);
                        restrict_high_base(&dlg, ri)
                    }
                    "down_t" => {
                        let l = e.layer.ok_or_else(|| err("down_t no layer"))?;
                        with_bwd_col(l, BwdCol::BwdGradOut, |c| restrict_high_base(c, ri))?
                    }
                    "wo_t" => {
                        let l = e.layer.ok_or_else(|| err("wo_t no layer"))?;
                        with_bwd_col(l, BwdCol::BwdGradAttn, |c| restrict_high_base(c, ri))?
                    }
                    "gate_t" => {
                        let l = e.layer.ok_or_else(|| err("gate_t no layer"))? as usize;
                        restrict_high_base(&dl.get(p, &st.layers[l].ga), ri)
                    }
                    "up_t" => {
                        let l = e.layer.ok_or_else(|| err("up_t no layer"))? as usize;
                        restrict_high_base(&dl.get(p, &st.layers[l].gb), ri)
                    }
                    "wq_t" => {
                        let l = e.layer.ok_or_else(|| err("wq_t no layer"))? as usize;
                        restrict_high_base(&dl.get(p, &st.layers[l].gq_pre[e.head as usize]), ri)
                    }
                    "wk_t" => {
                        let l = e.layer.ok_or_else(|| err("wk_t no layer"))? as usize;
                        restrict_high_base(&dl.get(p, &st.layers[l].gk_pre[e.head as usize]), ri)
                    }
                    "wv_t" => {
                        let l = e.layer.ok_or_else(|| err("wv_t no layer"))? as usize;
                        restrict_high_base(&dl.get(p, &st.layers[l].gv[e.head as usize]), ri)
                    }
                    other => return Err(err(format!("unexpected raised W-DS site {other}"))),
                };

                let f_key = w.key();
                let h_out = *plan.homes.get(&f_key).ok_or_else(|| err(format!("no home for {f_key:?}")))?;
                let m_out = book.home(h_out)?;

                let (wire_w, g_pt, a_out, k_out, delta_nz) = prove_wds_raised_masked(
                    t, e.site, e.layer, e.head, e.prf_inst, k, woff, wlog, rj, mu, e_in, &input_terms, m_out, f_vec, w_vec, seed,
                )?;
                if !delta_nz {
                    es.exact_wds += 1;
                }
                es.vals.insert(f_key.clone(), (a_out, k_out));
                es.pts.insert(f_key.clone(), [g_pt.as_slice(), ri].concat());

                let idx = wds_keys
                    .iter()
                    .position(|k0| *k0 == f_key.1)
                    .ok_or_else(|| err(format!("raised {:?} off wire list", f_key.1)))?;
                es.payload.wds_bwd[idx] = wire_w;
                es.tm[5] += t_w.elapsed();
            }
        }
        Ok(())
    };

    // ---- 2. Head steps (`gr.head`) ----
    let t_ph = Instant::now();
    for step in &gr.head {
        run_step(&mut es, p, t, step, None)?;
    }
    if nano_wgrads_enabled() {
        use zkml_reduction::tv::b3_dlogits_a17::exact::{GNF_B2_UNIT, gnf_source_claim};
        let key = fk(Fam::Aux, GNF_B2_UNIT, 0, None);
        let &(value, kappa) = es.vals.get(&key).ok_or_else(|| err("missing B.2 GNF final"))?;
        let point = es.pts.get(&key).ok_or_else(|| err("missing B.2 GNF final point"))?;
        let Some(&ChainHome::O6 { cell, .. }) = plan.homes.get(&key) else {
            return Err(err("B.2 GNF final has no BR14 mask"));
        };
        let claim = gnf_source_claim(point, kappa, value, cell).map_err(|r| err(r.why))?;
        NANO_WGRAD_END.with(|state| {
            state.borrow_mut().as_mut()
                .ok_or_else(|| err("missing Nano GNF A17 proof-end state"))?
                .claims.push(claim);
            Ok::<_, String>(())
        })?;
    }
    let d_head = t_ph.elapsed();

    // ---- 3. 19 Head direct closings (`gr.head_claims`) ----
    let t_ph = Instant::now();
    for (i, hc) in gr.head_claims.iter().enumerate() {
        match hc {
            HeadClaim::Bind { fin, pad } => {
                let (a, kap) = *es.vals.get(fin).ok_or_else(|| err(format!("head_claim {i} missing {fin:?}")))?;
                let h = *plan.homes.get(fin).ok_or_else(|| err(format!("head_claim {i} home {fin:?}")))?;
                let (pcell, pgrp) = *plan.pads.get(pad).ok_or_else(|| err(format!("head_claim {i} pad {pad:?}")))?;
                let m_h = book.home(h)?;
                let m_p = read_o6_pad(pgrp)?;
                if !es.wire_absorbed.contains(&i) {
                    es.head_direct[i] = a - kap * m_h + m_p;
                    es.wire_absorbed.insert(i);
                    absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[i]]);
                }
                let terms = vec![
                    home_lin_term(h, kap, ORACLE_BOUNDARY)?,
                    chain_home_term(ORACLE_BOUNDARY, pcell, -E::one())?,
                ];
                es.o6_lins.push(LinClaim { terms, value: a - es.head_direct[i] });
            }
            HeadClaim::Open { fin, target } => {
                let (a, kap) = *es.vals.get(fin).ok_or_else(|| err(format!("head_claim {i} missing {fin:?}")))?;
                let pt = es.pts.get(fin).cloned().unwrap_or_default();
                let h = *plan.homes.get(fin).ok_or_else(|| err(format!("head_claim {i} home {fin:?}")))?;
                if !HEAD_FREE.contains(&i) {
                    es.head_direct[i] = a;
                }
                let lc = match target {
                    Target::OneHot => {
                        let pfit = chain_fit(&pt, nv + ls);
                        let oh = onehot_mle(&tokens_u32, nv, &pfit);
                        let cell = match h {
                            ChainHome::O6 { cell, .. } => cell,
                            _ => return Err(err("OneHot home off O6")),
                        };
                        LinClaim {
                            terms: home_halves_terms(ORACLE_BOUNDARY, cell, kap)?.to_vec(),
                            value: a - oh,
                        }
                    }
                    tg => {
                        let slot = target_term(tg, &pt, E::one(), None)?;
                        LinClaim { terms: vec![slot, home_lin_term(h, kap, ORACLE_BOUNDARY)?], value: a }
                    }
                };
                es.o6_lins.push(lc);
            }
            HeadClaim::DiffSplit { fin, pad } => {
                let (a, kap) = *es.vals.get(fin).ok_or_else(|| err(format!("head_claim {i} missing {fin:?}")))?;
                let pt = es.pts.get(fin).cloned().unwrap_or_default();
                let h = *plan.homes.get(fin).ok_or_else(|| err(format!("head_claim {i} home {fin:?}")))?;
                let (pcell, pgrp) = *plan.pads.get(pad).ok_or_else(|| err(format!("head_claim {i} pad {pad:?}")))?;
                let m_p = read_o6_pad(pgrp)?;
                if !HEAD_FREE.contains(&i) {
                    es.head_direct[i] = a;
                }
                let next_i = i + 1;
                if es.wire_absorbed.insert(next_i) {
                    let probs_v = eval_target(p, &Target::O6("ce_probs".into()), &pt, None)?;
                    es.head_direct[next_i] = probs_v + m_p;
                    absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[next_i]]);
                }
                let slot = target_term(&Target::O6("tgt".into()), &pt, E::one(), None)?;
                let terms = vec![
                    slot,
                    home_lin_term(h, -kap, ORACLE_BOUNDARY)?,
                    chain_home_term(ORACLE_BOUNDARY, pcell, E::one())?,
                ];
                es.o6_lins.push(LinClaim { terms, value: es.head_direct[next_i] - a });
            }
            HeadClaim::ProbsSplit { pad, at } => {
                let pt = es.pts.get(at).cloned().unwrap_or_default();
                let (pcell, _) = *plan.pads.get(pad).ok_or_else(|| err(format!("head_claim {i} pad {pad:?}")))?;
                if es.wire_absorbed.insert(i) {
                    absorb_ext(&mut TView::new(t), SC_FINALS, &[es.head_direct[i]]);
                }
                let slot = target_term(&Target::O6("ce_probs".into()), &pt, E::one(), None)?;
                let terms = vec![slot, chain_home_term(ORACLE_BOUNDARY, pcell, E::one())?];
                es.o6_lins.push(LinClaim { terms, value: es.head_direct[i] });
            }
        }
    }

    let d_claims = t_ph.elapsed();

    // ---- 4. 15 Bridges (`gr.bridges`) ----
    let t_ph = Instant::now();
    for step in &gr.bridges {
        run_step(&mut es, p, t, step, None)?;
    }
    let d_bridges = t_ph.elapsed();

    // ---- 5. Layers `L-1 .. 0` (`gr.layers`) ----
    let t_ph = Instant::now();
    for (l, steps, opens) in &gr.layers {
        let mut units = Vec::new();
        for step in steps {
            run_step(&mut es, p, t, step, Some(&mut units))?;
        }
        for (f, tg) in opens {
            let (a, kap) = *es.vals.get(f).ok_or_else(|| err(format!("layer {l} open missing {f:?}")))?;
            let pt = es.pts.get(f).cloned().unwrap_or_default();
            let h = *plan.homes.get(f).ok_or_else(|| err(format!("layer {l} open home {f:?}")))?;
            let slot = target_term(tg, &pt, E::one(), Some(*l))?;
            if matches!(tg, Target::O6(_)) {
                let terms = vec![slot, home_lin_term(h, kap, ORACLE_BOUNDARY)?];
                es.o6_lins.push(LinClaim { terms, value: a });
            } else {
                let terms = vec![slot, home_lin_term(h, kap, ORACLE_LAYER_MAIN)?];
                es.l_lins.entry(*l).or_default().push(LinClaim { terms, value: a });
            }
        }
        es.payload.layers.push(WireLayerBwd { layer: *l, units });
    }
    let d_layers = t_ph.elapsed();

    // Fill exact `head_direct` (`HEAD_FREE` from prover, remaining 15 from `head_direct_values`).
    es.payload.head_direct = es.head_direct;
    if let Some(canon_hd) = head_direct_values(&es.payload) {
        for i in 0..canon_hd.len() {
            if !HEAD_FREE.contains(&i) {
                es.payload.head_direct[i] = canon_hd[i];
            }
        }
    }
    screen_chain_payload((1, lay.seq, lay.layers), true, &es.payload, false)
        .map_err(|r| err(format!("screen_chain_payload refused emitted payload: {}", r.why)))?;

    let bytes = es.payload.encode();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let n_l_claims: usize = es.l_lins.values().map(Vec::len).sum();
    eprintln!(
        "[BWD-CHAIN] TVBWDCH2 digest {hex}: {} ds + {} aux + {} wds + {} layers ({n_l_claims} layer lin, {} O6 lin, exact units {}/{}, exact W-DS {}/{}, dev_adjusted_units={}, dev_wds_delta_nz={}), {} B in {:.3} s",
        es.payload.ds_units.len(),
        es.payload.aux_units.len(),
        es.payload.wds_bwd.len(),
        es.payload.layers.len(),
        es.o6_lins.len(),
        es.exact_units,
        es.cells[0],
        es.exact_wds,
        es.payload.wds_bwd.len(),
        es.cells[0] as usize - es.exact_units,
        es.payload.wds_bwd.len() - es.exact_wds,
        bytes.len(),
        t0.elapsed().as_secs_f64()
    );
    let s = |d: Duration| d.as_secs_f64();
    eprintln!(
        "[BWD-CHAIN] TVBWDCH2 phases: ds {:.3} s, head {:.3} s, claims {:.3} s, bridges {:.3} s, layers {:.3} s; steps: tables {:.3} s, exact check {:.3} s, sumcheck {:.3} s, masks {:.3} s, shifts {:.3} s, wds {:.3} s; {} masked units, {} cells; {} rayon threads",
        s(d_ds),
        s(d_head),
        s(d_claims),
        s(d_bridges),
        s(d_layers),
        s(es.tm[0]),
        s(es.tm[1]),
        s(es.tm[2]),
        s(es.tm[3]),
        s(es.tm[4]),
        s(es.tm[5]),
        es.cells[0],
        es.cells[1],
        rayon::current_num_threads()
    );

    if selfcheck_on() {
        use zkml_reduction::skel::mask_slot::R_S_START;
        let b1 = slot_base(LAYER_LOG_N);
        for (&l, claims) in &es.l_lins {
            // Reconstruct exact Layer `l` backward Oracle-1 regions in scrubbed buffers: BwdCol + R_B + R_S.
            let mut slot_words = HostSecret::new(vec![0u64; LAYER_SLOT_WINDOW]);
            if let Some(blocks) = plan.layer_blocks.get(&l) {
                for bp in blocks {
                    let nw = mask_words(&bp.degs);
                    let w = HostSecret::new(
                        seed.msc_masks_in(bp.space, bp.inst, 0, nw)
                            .map_err(|e| err(format!("selfcheck L{l} masks: {e:?}")))?,
                    );
                    for (j, (&rel, &d)) in bp.rel_cells.iter().zip(&bp.degs).enumerate() {
                        for e in 0..=d {
                            for tt in 0..3 {
                                let word = w[mask_counter(&bp.degs, j, e, tt)? as usize];
                                let idx = rel as usize + cell_in_block(d, e, tt)?;
                                slot_words[idx] = word;
                            }
                        }
                    }
                }
            }
            let n_scal = *plan.layer_scal_counts.get(&l).unwrap_or(&0);
            if n_scal > 0 {
                let sp_scl = bwd_space(BwdSpaceKind::LayerScalars(l))?;
                let sw = HostSecret::new(
                    seed.scal_words(sp_scl, BWD_RS_BASE_GROUP, n_scal)
                        .map_err(|e| err(format!("selfcheck L{l} scal: {e:?}")))?,
                );
                for i in 0..n_scal as usize {
                    let grp = BWD_RS_BASE_GROUP as usize + i;
                    let base = R_S_START as usize + 4 * grp;
                    for tt in 0..3 {
                        slot_words[base + tt] = sw[4 * i + tt];
                    }
                }
            }
            let col_slots = bwd_col_slots(&g, l, LAYER_FWD_DATA_NANO)?;
            let mut bad = 0usize;
            for (ci, lc) in claims.iter().enumerate() {
                let mut acc = E::zero();
                let mut unknown = false;
                for term in &lc.terms {
                    if term.oracle != ORACLE_LAYER_MAIN {
                        unknown = true;
                        break;
                    }
                    let n = 1usize << term.log_size;
                    let val = if term.offset >= b1 {
                        let off = (term.offset - b1) as usize;
                        let slice = ScrubVec::new(slot_words[off..off + n].iter().map(|&w| B::from(w)).collect());
                        eval_mle_base(&slice, &term.point)
                    } else if let Some(cs) = col_slots.iter().find(|s| s.offset == term.offset && s.log_size == term.log_size) {
                        let bc = BwdCol::ALL
                            .iter()
                            .copied()
                            .find(|c| c.commit_id() == cs.id)
                            .ok_or_else(|| err(format!("selfcheck unknown col {:?}", cs.id)))?;
                        eval_bwd_col_chain(l, bc, &term.point)?
                    } else {
                        unknown = true;
                        break;
                    };
                    acc += term.coef * val;
                }
                if unknown || acc != lc.value {
                    bad += 1;
                    if bad <= 12 {
                        let summary: Vec<String> = lc
                            .terms
                            .iter()
                            .take(4)
                            .map(|tm| format!("o{}@{}({})", tm.oracle, tm.offset, tm.log_size))
                            .collect();
                        eprintln!(
                            "[BWD-SELFCHECK] L{l} claim#{ci} MISMATCH (unknown={unknown} n_terms={} terms={summary:?})",
                            lc.terms.len()
                        );
                    }
                }
            }
            eprintln!("[BWD-SELFCHECK] Layer {l}: {}/{} claims OK ({bad} mismatches)", claims.len() - bad, claims.len());
        }
        // Also verify every `es.o6_lins` claim against committed O6 slots + scrubbed O6 MSC cells + O5 norm ones.
        let geo = head_geo_for_opts(&g, lay.msc_base(), PeOpts::M1_BWD_CHAIN)?;
        let mut msc_cells = HostSecret::new(vec![0u64; geo.cells as usize]);
        fill_chain_cells_at(&mut msc_cells, lay.seq, lay.layers, lay.msc_base(), false)?;
        let mut o6_bad = 0usize;
        let mut o6_unk = 0usize;
        for (ci, lc) in es.o6_lins.iter().enumerate() {
            let mut acc = E::zero();
            let mut unknown = false;
            for term in &lc.terms {
                let n = 1usize << term.log_size;
                let val = if term.oracle == ORACLE_MODEL {
                    let ones = vec![B::from(1u64); n];
                    eval_mle_base(&ones, &term.point)
                } else if term.oracle == ORACLE_BOUNDARY && term.offset >= lay.msc_base() && term.offset + n as u64 <= lay.msc_base() + geo.cells {
                    let off = (term.offset - lay.msc_base()) as usize;
                    let slice = ScrubVec::new(msc_cells[off..off + n].iter().map(|&w| B::from(w)).collect());
                    eval_mle_base(&slice, &term.point)
                } else if term.oracle == ORACLE_BOUNDARY {
                    if let Some(sl) = lay.slots.iter().find(|s| s.oracle == ORACLE_BOUNDARY && s.offset == term.offset && s.log_size == term.log_size) {
                        if let Some(named_slots) = st.slots.as_ref() {
                            if let Some((_, data)) = named_slots.iter().find(|(nm, _)| nm == &sl.name) {
                                eval_mle_base(data, &term.point)
                            } else if let Ok(v) = eval_o6_slot_chain(p, &dl, &st, fv, &sl.name, &term.point) {
                                v
                            } else {
                                unknown = true;
                                break;
                            }
                        } else {
                            unknown = true;
                            break;
                        }
                    } else {
                        unknown = true;
                        break;
                    }
                } else {
                    unknown = true;
                    break;
                };
                acc += term.coef * val;
            }
            if unknown {
                o6_unk += 1;
            } else if acc != lc.value {
                o6_bad += 1;
                if o6_bad <= 15 {
                    let sm: Vec<String> = lc.terms.iter().take(4).map(|tm| format!("o{}@{}({})", tm.oracle, tm.offset, tm.log_size)).collect();
                    eprintln!("[BWD-SELFCHECK-O6] claim#{ci} MISMATCH nt={} terms={sm:?}", lc.terms.len());
                }
            }
        }
        eprintln!("[BWD-SELFCHECK-O6] {}/{} OK ({o6_bad} mismatches, {o6_unk} unknown)", es.o6_lins.len() - o6_bad - o6_unk, es.o6_lins.len());
    }

    let (blocks, (home_cell, home_grp)) = plan.head_tie.clone();
    let tie = HeadTieState {
        blocks,
        home_cell,
        home_m: ScrubVal::new(book.o6(home_grp)?),
        slot: slot6(HEAD_TIE_SLOT)?,
        normed: ScrubVec::new(p.download_base(fv.normed)),
        payload: es.payload.clone(),
    };
    HEAD_TIE.with(|h| *h.borrow_mut() = Some(tie));
    crate::skel::full::set_bwd_tail(Some(bytes));
    crate::skel::msc_route::push_bwd_lin(es.o6_lins);
    for (l, mut claims) in es.l_lins {
        claims.extend(forward_end.remove(&l).unwrap_or_default());
        crate::skel::full::set_layer_bwd_lin(l, claims);
    }
    drop(st);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    use zkml_reduction::fasr_next::cast_exact::LayerProof;
    use zkml_reduction::skel::full::{C2pPart, FullSection};
    use zkml_reduction::skel::mask_slot::NANO_HEAD_ROUND0_BWD;
    use zkml_reduction::skel::msc_prove::block_cells;
    use zkml_reduction::skel::v4v::{put_f6_refs, Doors, V4Stmt, V4Verifier};
    use zkml_verifier::fasr_next::STMT_DEV_C1B;
    use zkml_verifier::sound_inference::HidingPolicy;
    use zkml_verifier::statement_v13::{
        LayerDesign, StatementBlock13, StatementVersion, FIELD_GL3, GRID_OCP448, LD_C2P, LD_FULL, TIE_EVEN,
    };

    fn nano_dims(layers: usize) -> InferenceDims {
        InferenceDims {
            n_layers: layers,
            n_s_vars: 8,
            n_model_vars: 8,
            n_ff_vars: 10,
            n_dim_vars: 6,
            n_q_heads: 4,
            n_kv_heads: 1,
            n_vocab_vars: 12,
        }
    }

    fn dummy_section() -> FullSection {
        FullSection {
            roots: Vec::new(),
            denoms: vec![vec![vec![1, 2, 3]]],
            hfracs: Vec::new(),
            proof: LayerProof {
                prologue: Vec::new(),
                casts: Vec::new(),
                reqs: Vec::new(),
                y_roots: Vec::new(),
                epilogue: Vec::new(),
                y_vals_zeta: Vec::new(),
                ip: Vec::new(),
                exp: None,
                stacks: Vec::new(),
            },
            opens: Vec::new(),
            c2p: Some(C2pPart { main_root: [0; 32], mask_root: Some([4; 32]), vals: Vec::new(), opening: Vec::new() }),
        }
    }

    fn bwd_verifier(layers: u32) -> V4Verifier {
        let shape = (1, 256, layers);
        let design = Some(LayerDesign(LD_FULL | LD_C2P | zkml_reduction::skel::LD_BWD));
        let sb13 = StatementBlock13 {
            fp8_grid: GRID_OCP448,
            fp8_tie: TIE_EVEN,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [0; 32],
            tokenizer_sha256: [2; 32],
            chat_template_sha256: [3; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: [4; 32],
            silu_table_digest: [5; 32],
        };
        let st = V4Stmt {
            sv: StatementVersion {
                stmt_version: STMT_DEV_C1B,
                field_id: FIELD_GL3,
                sb13: Some(sb13),
                n_g: Some(1),
            },
            design,
            shape,
            mode: MODE_H1K3E,
            hiding: HidingPolicy(0x07),
            token_ids: true,
            model_root: None,
            boundary_root: None,
            pins: None,
        };
        let empty: Vec<FullSection> = (0..layers).map(|_| dummy_section()).collect();
        let refs: Vec<&FullSection> = empty.iter().collect();
        let mut sec = put_f6_refs(1, &refs, &[0u8; 32], &[8u8; 32], Some(&[6u8; 32]), &[]);
        let g = nano_geo(256, layers).expect("nano_geo");
        let n_units = ds_schedule(&g, true).len();
        let units = (0..n_units)
            .map(|_| WireDsUnit { given_point: None, a_scat: None, mu_t: E::zero(), round_polys: Vec::new(), finals: Vec::new() })
            .collect();
        let tail = M1BwdPayload {
            loss_mask: LossMask::Full,
            ce_scale: bwd_head::ce_scale(&LossMask::Full, 256).expect("ce_scale"),
            ds_scales: DsScales::default(),
            units,
            adamw_mr_next: None,
        }
        .encode();
        sec.extend_from_slice(&(tail.len() as u64).to_le_bytes());
        sec.extend_from_slice(&tail);
        V4Verifier::new(st, &sec, Doors::TestShapes).expect("screen bwd verifier")
    }

    /// P1-3 (author: Deepak Buddha): `plan` matches `V4Verifier::ds_geo()` at
    /// both `L = 2` and `L = 8` (and does not hardcode `L = 8`'s `round0`).
    #[test]
    fn plan_matches_verifier_ds_geo_at_l2_and_l8() {
        for (layers, want_round0, want_units, want_groups) in [
            (2u32, 420u64, 40usize, 79u64),
            (8u32, NANO_HEAD_ROUND0_BWD, 142usize, 283u64),
        ] {
            let v = bwd_verifier(layers);
            let v_geo = v.ds_geo().expect("verifier ds_geo");
            let lay = EndLayout::pe_dims_registered(&nano_dims(layers as usize), true).expect("registered layout");
            assert_eq!(lay.msc_base(), v_geo.base, "L={layers}: layout msc_base == verifier base");

            let g = nano_geo(256, layers).expect("nano_geo");
            let (p_geo, units, n_groups) = plan(&g, lay.msc_base()).expect("plan");
            assert_eq!(p_geo, v_geo, "L={layers}: plan HeadGeo must match V4Verifier::ds_geo()");
            assert_eq!(p_geo.round0, want_round0, "L={layers}: round0");
            assert_eq!(units.len(), want_units, "L={layers}: D-s unit count");
            assert_eq!(n_groups, want_groups, "L={layers}: backward scalar group count");

            let mut v_fr = DsFrames::new(&v_geo, NANO_HEAD_ROUNDS).expect("verifier DsFrames");
            let mut spans = Vec::new();
            for up in &units {
                let v_cells = v_fr.alloc_blocks(&up.degs).expect("verifier alloc_blocks");
                assert_eq!(up.cells, v_cells, "L={layers}: unit {} block offsets match verifier", up.spec.name());
                for (&at, &d) in up.cells.iter().zip(&up.degs) {
                    let n = block_cells(d).expect("block_cells") as u64;
                    assert_eq!(at % n, 0, "L={layers}: aligned block");
                    spans.push((at, at + n));
                }
            }
            spans.sort();
            assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "L={layers}: blocks disjoint");
            let (scal_lo, _) = v_geo.bwd_scal_region(NANO_HEAD_ROUNDS).expect("bwd_scal_region");
            assert!(spans.last().unwrap().1 <= scal_lo, "L={layers}: blocks below backward scalar region");
        }
        // Negative control: L = 2 must diverge from the old hardcoded L = 8 HeadGeo::nano.
        let v2 = bwd_verifier(2);
        let g2 = nano_geo(256, 2).unwrap();
        let (p2, _, _) = plan(&g2, v2.ds_geo().unwrap().base).unwrap();
        assert_ne!(p2.round0, HeadGeo::nano(p2.base, true).round0, "control: L=2 differs from hardcoded L=8");
    }

    /// P1-2 (author: Deepak Buddha): `ScrubVec` (including spare capacity) and
    /// `ScrubVal` zero their memory on both normal drop and panic unwind.
    #[test]
    fn scrub_guards_zero_on_normal_drop_and_panic_unwind() {
        SCRUB_READBACK.with(|r| r.borrow_mut().clear());
        let secret_e = lift(B::from(0xDEAD_BEEF_CAFE_u64)) + E::one();
        assert!(!secret_e.is_zero(), "control: non-zero secret");

        // Normal drop: vector with spare capacity + stack scalar.
        {
            let mut v = ScrubVec::with_capacity(16);
            for _ in 0..16 {
                v.push(secret_e);
            }
            v.0.truncate(4);
            let s = ScrubVal::new(secret_e);
            assert_eq!(s.get(), secret_e);
        }
        SCRUB_READBACK.with(|r| {
            let log = r.borrow();
            assert_eq!(log.as_slice(), &[true, true], "normal drop must zero ScrubVal and ScrubVec+spare");
        });

        // Panic unwind drop: vector + stack scalar must still be scrubbed.
        SCRUB_READBACK.with(|r| r.borrow_mut().clear());
        let res = std::panic::catch_unwind(|| {
            let mut v = ScrubVec::with_capacity(8);
            v.push(secret_e);
            let _s = ScrubVal::new(secret_e);
            panic!("forced unwind");
        });
        assert!(res.is_err());
        SCRUB_READBACK.with(|r| {
            let log = r.borrow();
            assert_eq!(log.as_slice(), &[true, true], "panic unwind must zero ScrubVal and ScrubVec");
        });
    }

    /// Author: Deepak Buddha. `round_masks` holds `M_j` and `b_j` in scrubbed
    /// buffers (k + 1 readbacks on drop) and refuses a short word buffer.
    #[test]
    fn round_masks_scrub_on_drop_and_refuse_short_words() {
        let degs = [2usize, 2, 3];
        let words: Vec<u64> = (1..=mask_words(&degs) as u64).collect();
        SCRUB_READBACK.with(|r| r.borrow_mut().clear());
        {
            let (m, b) = round_masks(&degs, &words).unwrap();
            assert_eq!((m.len(), b.len(), m[2].len()), (3, 3, 4));
            assert_eq!(b[0], m[0][0] + eval_poly_e(&m[0], E::one()));
            assert!(!b[1].is_zero());
        }
        SCRUB_READBACK.with(|r| {
            let log = r.borrow();
            assert_eq!(log.len(), degs.len() + 1, "M_0..M_2 and b");
            assert!(log.iter().all(|&ok| ok), "every round mask buffer reads back 0");
        });
        assert!(round_masks(&degs, &words[..words.len() - 1]).err().is_some_and(|e| e.contains("mask word")));
    }

    /// P2-2 (author: Deepak Buddha): `StateGuard` clears `STATE` and `SELF_FAILS`
    /// on both normal drop and panic unwind; `MscTlsGuard` clears MSC TLS on panic.
    #[test]
    fn state_and_msc_tls_guards_clear_on_drop_and_panic() {
        let install_dummy = || {
            let mut p = GpuPipeline::new();
            let mut empty_dr = || p.upload_base(&[B::from(9u64); 4]);
            let st = BwdState {
                layers: Vec::new(),
                gnf: empty_dr(),
                dlogits: empty_dr(),
                e: empty_dr(),
                gx0: empty_dr(),
                ids: vec![1, 2, 3, 4],
                slots: Some(vec![("dummy".into(), ScrubVec::new(vec![B::from(7u64); 4]))]),
                chain: None,
            };
            STATE.with(|c| *c.borrow_mut() = Some(st));
            SELF_FAILS.with(|x| *x.borrow_mut() = 3);
        };

        // Normal drop.
        {
            let _g = StateGuard::new();
            install_dummy();
            assert!(STATE.with(|c| c.borrow().is_some()), "control: state present before drop");
        }
        assert!(STATE.with(|c| c.borrow().is_none()), "StateGuard normal drop clears STATE");
        assert_eq!(SELF_FAILS.with(|x| *x.borrow()), 0, "StateGuard normal drop resets SELF_FAILS");

        // Panic unwind.
        let r = std::panic::catch_unwind(|| {
            let _g = StateGuard::new();
            install_dummy();
            panic!("state guard unwind");
        });
        assert!(r.is_err());
        assert!(STATE.with(|c| c.borrow().is_none()), "StateGuard panic unwind clears STATE");
        assert_eq!(SELF_FAILS.with(|x| *x.borrow()), 0, "StateGuard panic unwind resets SELF_FAILS");

        // MscTlsGuard clears MSC TLS on panic unwind.
        let r2 = std::panic::catch_unwind(|| {
            let _tls = MscTlsGuard;
            set_msc_input_claim(E::one());
            set_msc_atoms_at(SITE_DS, vec![MscAtom { t: 0, op: 0, m: E::one() + E::one() }]);
            panic!("msc tls unwind");
        });
        assert!(r2.is_err());
    }

    /// P2-3 (author: Deepak Buddha): backward scalar groups match `plan` and
    /// register cleanly with `mask_audit::scalar_groups_*` (plus fail control).
    #[test]
    fn mask_audit_counts_backward_scalar_groups_for_l2_and_l8() {
        let _hold = crate::skel::mask_audit::audit_iso::hold();
        for (layers, want_groups) in [(2u32, 79u64), (8u32, 283u64)] {
            crate::skel::mask_audit::reset();
            let g = nano_geo(256, layers).unwrap();
            let v = bwd_verifier(layers);
            let (_, _, n_groups) = plan(&g, v.ds_geo().unwrap().base).unwrap();
            assert_eq!(n_groups, want_groups);
            crate::skel::mask_audit::scalar_groups_expected(n_groups);
            assert!(
                crate::skel::mask_audit::scalar_groups_check(n_groups, crate::skel::mask_audit::scalar_groups_written_total()).is_err(),
                "control: before writes finish, check must refuse"
            );
            crate::skel::mask_audit::scalar_groups_written(n_groups);
            assert_eq!(crate::skel::mask_audit::scalar_groups_written_total(), want_groups);
            assert!(crate::skel::mask_audit::scalar_groups_check(n_groups, want_groups).is_ok());
        }
    }

    /// Stage B.2 (author: Deepak Buddha): `ChainPlan::build` matches the frozen
    /// Llama Nano 8M counts (`142` D-s, `55` Aux, the head tie, `8 x 67` Port,
    /// `0` MaskAudit collisions); the head tie takes the last O6 cells.
    #[test]
    fn chain_plan_audits_zero_collisions_and_exact_counts() {
        let g = nano_geo(256, 8).unwrap();
        let plan = ChainPlan::build(&g, 4_718_592).expect("ChainPlan Nano L=8");
        assert_eq!(plan.ds_blocks.len(), 142);
        assert_eq!(plan.aux_blocks.len(), aux_schedule(&g, true).len());
        assert_eq!(plan.aux_blocks.len(), 55);
        assert_eq!(plan.o6_blocks.len(), 142 + 55 + 1);
        let (tie, (cell, grp)) = &plan.head_tie;
        assert_eq!(tie.degs, head_tie_degs(&g).0);
        assert_eq!(*grp + 1, plan.o6_scal_count, "the tie's home is the last scalar group");
        assert_eq!(*cell, plan.o6_scal_lo + 4 * u64::from(*grp));
        let top = plan.o6_blocks[..plan.o6_blocks.len() - 1].iter().flat_map(|b| b.cells.iter().copied()).max().unwrap();
        assert!(tie.cells.iter().all(|&c| c > top), "the tie's blocks follow the section's");
        assert!(plan.scatter_pad.is_some());
        assert_eq!(plan.pads.len(), 4, "Denom, Term, Gain, Diff");
        for l in 0..8u32 {
            assert_eq!(plan.layer_blocks[&l].len(), 67, "layer {l} port units");
            assert!(plan.layer_scal_counts[&l] > 0, "layer {l} backward scalars");
        }
        let layer_groups: u32 = plan.layer_scal_counts.values().sum();
        assert!(plan.layer_scal_counts.values().all(|&n| n == 148), "{:?}", plan.layer_scal_counts);
        assert_eq!((plan.o6_scal_count, layer_groups, plan.scalar_groups()), (244, 1_184, 1_428), "the audited scalar groups");
        assert_eq!(plan.scalar_groups(), 1_422 + plan.pads.len() as u64 + 1 + 1, "1 per final, 5 pads, the head tie");
        assert!(plan.audit_draws > 2_000, "audited PRF draws: {}", plan.audit_draws);
    }

    /// Author: Deepak Buddha. The CE softmax reads each logit as the dyadic
    /// `z 2^-frac` (not its canonical word) and takes `E = TabExp(lo) Z0(hi)` of
    /// `floor((smax - z) 2^(12 - frac))`, against a per-entry reference on
    /// `ExpTables::chain`; the old canonical-word reading is a positive control.
    #[test]
    fn ce_softmax_is_the_table_recipe_on_dyadic_logits() {
        use zkml_reduction::cast_exact_ref::exp::ExpTables;
        let tables = ExpTables::build(CE_EXP_CFG).unwrap();
        let tab = zkml_reduction::skel::tab_exp(CE_EXP_CFG).unwrap();
        assert_eq!((tab.lb, tab.t.len(), tab.t[0], tab.t[(1 << 16) - 1]), (16, 1 << 16, 1 << 16, 0));
        let dy = |m: i64, f: u32| {
            let x = B::from(m.unsigned_abs()) * zkml_reduction::wide::pow2::<B>(-(f as i32));
            if m < 0 { -x } else { x }
        };
        let reference = |zs: &[i64], f: u32| -> (Vec<u64>, u64) {
            let zm = *zs.iter().max().unwrap();
            let e: Vec<u64> = zs
                .iter()
                .map(|&z| {
                    let d = (zm - z) as u128;
                    let t = if f >= 12 { d >> (f - 12) } else { d << (12 - f) };
                    if t < 1 << 16 { tables.chain(t as u64) } else { 0 }
                })
                .collect();
            let d = e.iter().sum();
            (e, d)
        };
        // Real logits: a live head, entries past the live table (14 below the max)
        // and past `2^16` (16.5 and 34 below the max).
        let real: [[f64; 8]; 2] = [
            [0.0, 0.25, -0.75, 1.0 / 3.0, -1.0, -12.0, -32.0, 2.0],
            [-5e-9, -5e-9, -16.0, 1e-6, -11.0, 0.5, 2e-11, -5e-8],
        ];
        for f in [37u32, 8] {
            let rows: Vec<Vec<i64>> = real.iter().map(|r| r.iter().map(|&x| (x * (f as f64).exp2()).round() as i64).collect()).collect();
            let logits: Vec<B> = rows.iter().flatten().map(|&m| dy(m, f)).collect();
            let (e, probs, denom) = softmax(&logits, 2, 8, f).expect("dyadic logits");
            let mut live = 0;
            for (r, zs) in rows.iter().enumerate() {
                let (want, d) = reference(zs, f);
                assert_eq!(denom[r], B::from(d), "frac {f} row {r} denom");
                for c in 0..8 {
                    assert_eq!(e[r * 8 + c], B::from(want[c]), "frac {f} row {r} col {c}");
                    assert_eq!(probs[r * 8 + c], B::from(((want[c] << 24) + d / 2) / d));
                    live += usize::from(want[c] != 0);
                }
                assert!(want.contains(&(1 << 16)), "the row max takes TabExp[0]");
            }
            assert!(live > 4 && live < 16, "frac {f}: saturated and live entries: {live}");
            let mut bad = logits.clone();
            bad[3] = B::from(1u64) * B::from(3u64).inverse().unwrap();
            assert!(softmax(&bad, 2, 8, f).is_err(), "a non-dyadic logit is refused");
        }
        let logits: Vec<B> = [3i64, 1, 0, -2].iter().map(|&m| dy(m, 37)).collect();
        let (e, _, _) = softmax(&logits, 1, 4, 37).unwrap();
        let (want, _) = reference(&[3, 1, 0, -2], 37);
        assert!(want.iter().all(|&x| x == 1 << 16), "4 logits within 2^-12 of the max");
        assert_ne!(canon(logits[0]), 3, "positive control: the canonical word is not the integer");
        assert!(e.iter().all(|&x| x == B::from(1u64 << 16)));
    }

    /// `(body, second body)` of a unit at one cell: the second body takes the
    /// `Rms` second anchor and is zero for every other kernel.
    fn kern_bodies(kern: Kern, f: &[E]) -> (E, E) {
        match kern {
            Kern::Lin | Kern::Gain | Kern::Rope => (f[0], E::zero()),
            Kern::Prod | Kern::Matmul => (f[0] * f[1], E::zero()),
            Kern::Dmul => (f[0] * (f[1] + f[2]), E::zero()),
            Kern::Legs => (f.iter().copied().fold(E::zero(), |a, b| a + b), E::zero()),
            Kern::Rms => (f[0] * f[1], f[2] * f[3]),
            Kern::Cube => (f[0] * f[1] * f[2] * f[3], E::zero()),
            Kern::PDiff => (f[0] * (f[1] - f[2]), E::zero()),
        }
    }

    /// Every anchored kernel (all but the constant-anchor `Matmul`) with its atom count.
    const ANCHORED_KERNS: [(Kern, usize); 9] = [
        (Kern::Lin, 1),
        (Kern::Prod, 2),
        (Kern::Dmul, 3),
        (Kern::Legs, 3),
        (Kern::Gain, 1),
        (Kern::Rope, 1),
        (Kern::Rms, 4),
        (Kern::Cube, 4),
        (Kern::PDiff, 3),
    ];

    /// Stage B.2 (author: Deepak Buddha): `prove_uspec_masked` verifies bit-for-bit
    /// against `zkml_reduction::skel::v4v::bwd::ds_core` for every anchored `Kern`,
    /// including exact `sigma` closing identity and a tampered round-poly negative control.
    #[test]
    fn prove_uspec_masked_roundtrips_against_ds_core() {
        use zkml_reduction::resident::reduce::masked_arm::MaskedUnit;
        use zkml_reduction::skel::v4v::bwd::ds_core;

        let k = 4usize;
        let n = 1usize << k;
        let anchor = vec![
            scalar_from_words::<E>(&[3, 5, 7]),
            scalar_from_words::<E>(&[11, 13, 17]),
            scalar_from_words::<E>(&[19, 23, 29]),
            scalar_from_words::<E>(&[31, 37, 41]),
        ];
        let mult = lift(B::from(9u64));
        let c2 = -lift(B::from(5u64));
        for &(kern, nf) in &ANCHORED_KERNS {
            let (degs, ts) = ds_degs(k, kern.base(), nf);
            let nw = mask_words(&degs);
            let mask_words_buf: Vec<u64> = (0..nw).map(|i| 100 + (i as u64) * 17 + 3).collect();
            let home_ms: Vec<E> = (0..nf)
                .map(|m| scalar_from_words::<E>(&[50 + m as u64, 70 + m as u64, 90 + m as u64]))
                .collect();
            let mut tables: Vec<ScrubVec<E>> = (0..nf)
                .map(|m| {
                    ScrubVec::new(
                        (0..n)
                            .map(|i| lift(B::from(((m + 1) * 13 + i * 7 + 1) as u64)))
                            .collect(),
                    )
                })
                .collect();
            let e_in = scalar_from_words::<E>(&[42, 43, 44]);
            let s_shift = scalar_from_words::<E>(&[5, 6, 7]);
            let eq = eq_tab(&anchor);
            let mut body_sum = E::zero();
            for i in 0..n {
                let f: Vec<E> = tables.iter().map(|tb| tb[i]).collect();
                let (b1, b2) = kern_bodies(kern, &f);
                body_sum += eq[i] * (mult * b1 + c2 * b2);
            }
            let claim = body_sum + e_in - s_shift;

            let mut tp = Transcript::new(b"test.prove_uspec_masked");
            let tabs = std::mem::take(&mut tables);
            let (wire, eps, pt, sigma, kappas) = if kern == Kern::Rms {
                let anc = anc_table(&[(E::one(), anchor.clone())], mult, k);
                let anc1 = anc_table(&[(E::one(), anchor.clone())], c2, k);
                prove_uspec_masked_anc(&mut tp, kern, k, &degs, &ts, &mask_words_buf, &home_ms, claim, e_in, s_shift, anc, Some(anc1), tabs)
            } else {
                prove_uspec_masked(&mut tp, kern, k, &degs, &ts, &mask_words_buf, &home_ms, claim, e_in, s_shift, &[(E::one(), anchor.clone())], mult, tabs)
            }
            .expect("prove_uspec_masked");

            let mut tv = Transcript::new(b"test.prove_uspec_masked");
            let mu = MaskedUnit { mu_t: Some(wire.mu_t), rounds: &wire.round_polys, finals: &wire.finals };
            let phi = |r: &[E], f: &[E]| -> E {
                if kern == Kern::Gain {
                    return E::zero();
                }
                let anc_r = anchor.iter().zip(r).fold(E::one(), |p, (&a, &x)| p * (a * x + (E::one() - a) * (E::one() - x)));
                let (b1, b2) = kern_bodies(kern, f);
                anc_r * (mult * b1 + c2 * b2)
            };
            let out = ds_core(&mut TView::new(&mut tv), claim, &degs, &ts, &mu, phi).expect("ds_core verify");
            assert_eq!(out.eps, eps, "kern={kern:?} eps");
            assert_eq!(out.point, pt, "kern={kern:?} point");
            assert_eq!(out.sigma, sigma, "kern={kern:?} sigma");
            assert_eq!(out.kappas, kappas, "kern={kern:?} kappas");

            // Check exact closing mask identity: `sigma == sum_j M_j(r_j) + eps * 2^{-k} * (e_in - s_shift) + [Gain: eps * mult * anc(r) * finals[0]]`.
            let mut m_sum = E::zero();
            for j in 0..k {
                let d = degs[j];
                let mut coeffs = Vec::with_capacity(d + 1);
                for e in 0..=d {
                    let c0 = mask_counter(&degs, j, e, 0).unwrap() as usize;
                    let c1 = mask_counter(&degs, j, e, 1).unwrap() as usize;
                    let c2 = mask_counter(&degs, j, e, 2).unwrap() as usize;
                    coeffs.push(scalar_from_words(&[mask_words_buf[c0], mask_words_buf[c1], mask_words_buf[c2]]));
                }
                m_sum += eval_poly_e(&coeffs, pt[j]);
            }
            let wgt = ds_weight(eps, 0, k).unwrap();
            let mut want_sigma = m_sum + wgt * (e_in - s_shift);
            if kern == Kern::Gain {
                let anc_r = anchor.iter().zip(&pt).fold(E::one(), |p, (&a, &x)| p * (a * x + (E::one() - a) * (E::one() - x)));
                want_sigma += eps * mult * anc_r * wire.finals[0];
            }
            assert_eq!(sigma, want_sigma, "kern={kern:?} closing identity");

            // Negative control: flipping 1 round-poly coefficient changes `sigma` (breaks closing identity).
            let mut bad_rounds = wire.round_polys.clone();
            bad_rounds[0][0] += E::one();
            let mut tb = Transcript::new(b"test.prove_uspec_masked");
            let mu_bad = MaskedUnit { mu_t: Some(wire.mu_t), rounds: &bad_rounds, finals: &wire.finals };
            let out_bad = ds_core(&mut TView::new(&mut tb), claim, &degs, &ts, &mu_bad, phi).expect("ds_core runs");
            assert_ne!(out_bad.sigma, want_sigma, "tampered round poly must break closing equation");
        }
    }

    /// The serial `eq` tensor the parallel [`eq_tab`] replaces.
    fn ref_eq_tab(point: &[E]) -> Vec<E> {
        let mut t = vec![E::one()];
        for &r in point {
            let n = t.len();
            let mut next = vec![E::zero(); 2 * n];
            for (i, &v) in t.iter().enumerate() {
                next[i] = v * (E::one() - r);
                next[i + n] = v * r;
            }
            t = next;
        }
        t
    }

    /// The serial masked unit prover that [`prove_uspec_masked`] replaces (same per-element formulas).
    #[allow(clippy::too_many_arguments)]
    fn ref_prove_uspec_masked(
        t: &mut Transcript,
        kern: Kern,
        k: usize,
        degs: &[usize],
        ts: &[usize],
        mask_words: &[u64],
        home_ms: &[E],
        e_in: E,
        s_shift: E,
        anchors: &[(E, Vec<E>)],
        mult: E,
        c2: E,
        mut tables: Vec<Vec<E>>,
    ) -> (WireMaskedUnit, E, Vec<E>, E, Vec<E>) {
        let nf = home_ms.len();
        let n = 1usize << k;
        let mut anc = vec![E::zero(); n];
        let mut anc1 = vec![E::zero(); n];
        for (w, a) in anchors {
            let eq = ref_eq_tab(a);
            for i in 0..n {
                anc[i] += mult * *w * eq[i];
                anc1[i] += c2 * *w * eq[i];
            }
        }
        let mut m_polys: Vec<Vec<E>> = Vec::with_capacity(k);
        let mut b_sums: Vec<E> = Vec::with_capacity(k);
        for j in 0..k {
            let d = degs[j];
            let mut coeffs = Vec::with_capacity(d + 1);
            for e in 0..=d {
                let c0 = mask_counter(degs, j, e, 0).unwrap() as usize;
                let c1 = mask_counter(degs, j, e, 1).unwrap() as usize;
                let c2 = mask_counter(degs, j, e, 2).unwrap() as usize;
                coeffs.push(scalar_from_words(&[mask_words[c0], mask_words[c1], mask_words[c2]]));
            }
            b_sums.push(coeffs[0] + eval_poly_e(&coeffs, E::one()));
            m_polys.push(coeffs);
        }
        let pow2 = |p: usize| -> E { lift(B::from(2u64)).pow([p as u64]) };
        let mu_t = pow2(k - 1) * b_sums.iter().copied().fold(E::zero(), |a, b| a + b);
        let k_shift = (e_in - s_shift) * lift(inv_pow2(k).unwrap());
        absorb_ext(&mut TView::new(t), MSC_MU_T, &[mu_t]);
        let eps = <E as ChallengeField>::challenge(&mut TView::new(t), MSC_EPS);
        let mut point = Vec::with_capacity(k);
        let mut kappas = vec![E::zero(); nf];
        let mut round_polys = Vec::with_capacity(k);
        let mut m_acc = E::zero();
        let mut cur_len = n;
        for j in 0..k {
            let half = cur_len >> 1;
            let d = degs[j];
            let mut xs = vec![E::zero()];
            for u in 2..=d {
                xs.push(lift(B::from(u as u64)));
            }
            let mut p_evals = vec![E::zero(); d];
            for i in 0..half {
                let a0 = anc[2 * i];
                let da = anc[2 * i + 1] - a0;
                let b0 = anc1[2 * i];
                let db = anc1[2 * i + 1] - b0;
                for (xi, &x) in xs.iter().enumerate() {
                    let ax = a0 + x * da;
                    let bx = b0 + x * db;
                    let kx = kappa(x);
                    let fm = |m: usize| {
                        let f0 = tables[m][2 * i];
                        f0 + x * (tables[m][2 * i + 1] - f0) + if j == ts[m] { home_ms[m] * kx } else { E::zero() }
                    };
                    let f: Vec<E> = (0..nf).map(fm).collect();
                    let (b1, b2) = kern_bodies(kern, &f);
                    p_evals[xi] += ax * b1 + bx * b2;
                }
            }
            let w_cur = pow2(k - 1 - j);
            let tail_b = if j + 1 < k { pow2(k - 2 - j) * b_sums[j + 1..].iter().copied().fold(E::zero(), |a, b| a + b) } else { E::zero() };
            let msg: Vec<E> = xs
                .iter()
                .enumerate()
                .map(|(xi, &x)| eps * (p_evals[xi] + w_cur * k_shift) + w_cur * (eval_poly_e(&m_polys[j], x) + m_acc) + tail_b)
                .collect();
            absorb_ext(&mut TView::new(t), SC_ROUND, &msg);
            let r_j = <E as ChallengeField>::challenge(&mut TView::new(t), SC_CH);
            point.push(r_j);
            round_polys.push(msg);
            let kr = kappa(r_j);
            for m in 0..nf {
                if j == ts[m] {
                    kappas[m] = kr;
                }
            }
            for i in 0..half {
                anc[i] = anc[2 * i] + r_j * (anc[2 * i + 1] - anc[2 * i]);
                anc1[i] = anc1[2 * i] + r_j * (anc1[2 * i + 1] - anc1[2 * i]);
            }
            for m in 0..nf {
                let add_m = if j == ts[m] { home_ms[m] * kr } else { E::zero() };
                let tb = &mut tables[m];
                for i in 0..half {
                    tb[i] = tb[2 * i] + r_j * (tb[2 * i + 1] - tb[2 * i]) + add_m;
                }
            }
            m_acc += eval_poly_e(&m_polys[j], r_j);
            cur_len = half;
        }
        let finals: Vec<E> = tables.iter().map(|tb| tb[0]).collect();
        absorb_ext(&mut TView::new(t), SC_FINALS, &finals);
        let (b1, b2) = kern_bodies(kern, &finals);
        let phi_r = anc[0] * b1 + anc1[0] * b2;
        let v_end = eps * (phi_r + k_shift) + m_acc;
        let sigma = if kern == Kern::Gain { v_end } else { v_end - eps * phi_r };
        (WireMaskedUnit { mu_t, round_polys, finals }, eps, point, sigma, kappas)
    }

    /// Stage B.2 (author: Deepak Buddha): the rayon host paths (`eq_tab`, restrictions, MLE
    /// evaluation, `unit_sum`, `prove_uspec_masked`) are byte-equal to the serial code at
    /// sizes that take both the parallel and the serial branch, with a changed-input control.
    #[test]
    fn parallel_host_paths_match_serial_reference() {
        let el = |a: u64, b: u64, c: u64| scalar_from_words::<E>(&[a, b, c]);
        let pt = |k: usize, s: u64| -> Vec<E> { (0..k as u64).map(|j| el(3 + 7 * j + s, 11 + 5 * j + s, 17 + 3 * j + s)).collect() };
        let base = |n: usize, s: u64| -> Vec<B> { (0..n as u64).map(|i| B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s)).collect() };
        let mut checked = 0usize;

        for k in [0usize, 3, 12, 14] {
            assert_eq!(eq_tab(&pt(k, 1)), ref_eq_tab(&pt(k, 1)), "eq_tab k={k}");
            checked += 1;
        }
        let data = base(1 << 16, 5);
        let small = base(1 << 8, 6);
        for (d, rl) in [(&data, 12usize), (&data, 4), (&small, 4)] {
            let eq = ref_eq_tab(&pt(rl, 2));
            let lo_n = 1usize << rl;
            let want: Vec<E> = (0..d.len() / lo_n).map(|h| (0..lo_n).fold(E::zero(), |s, l| s + eq[l] * lift(d[h * lo_n + l]))).collect();
            assert_eq!(&*restrict_low_base(d, &pt(rl, 2)), want.as_slice(), "restrict_low n={} r={rl}", d.len());
            checked += 1;
        }
        for (d, rh) in [(&data, 4usize), (&data, 12), (&small, 4)] {
            let eq = ref_eq_tab(&pt(rh, 3));
            let lo_n = d.len() >> rh;
            let mut want = vec![E::zero(); lo_n];
            for (h, &e) in eq.iter().enumerate() {
                for l in 0..lo_n {
                    want[l] += e * lift(d[h * lo_n + l]);
                }
            }
            assert_eq!(&*restrict_high_base(d, &pt(rh, 3)), want.as_slice(), "restrict_high n={} r={rh}", d.len());
            checked += 1;
        }
        for k in [5usize, 14] {
            let anchors = vec![(el(2, 0, 1), pt(k - 1, 8)), (el(4, 1, 0), pt(k, 10))];
            let mut want = vec![E::zero(); 1 << k];
            for (wgt, a) in &anchors {
                for (dst, &ev) in want.iter_mut().zip(&ref_eq_tab(a)) {
                    *dst += el(3, 0, 0) * *wgt * ev;
                }
            }
            assert_eq!(anc_table(&anchors, el(3, 0, 0), k), want, "anchor table, short anchor, k={k}");
            checked += 1;
        }
        let eq16 = ref_eq_tab(&pt(16, 4));
        let want_mle = data.iter().zip(&eq16).fold(E::zero(), |s, (&x, &e)| s + lift(x) * e);
        assert_eq!(eval_mle_base(&data, &pt(16, 4)), want_mle, "eval_mle_base");
        checked += 1;

        for k in [5usize, 14] {
            let n = 1usize << k;
            let anchors = vec![(el(1, 0, 0), pt(k, 9)), (el(5, 6, 7), pt(k, 21))];
            let mult = lift(B::from(9u64));
            for &(kern, nf) in &ANCHORED_KERNS {
                let c2 = if kern == Kern::Rms { el(8, 1, 2) } else { E::zero() };
                let (degs, ts) = ds_degs(k, kern.base(), nf);
                let mask_words_buf: Vec<u64> = (0..mask_words(&degs)).map(|i| 100 + (i as u64) * 17 + 3).collect();
                let home_ms: Vec<E> = (0..nf as u64).map(|m| el(50 + m, 70 + m, 90 + m)).collect();
                let tabs: Vec<Vec<E>> = (0..nf)
                    .map(|m| (0..n).map(|i| lift(B::from(((m + 1) * 13 + i * 7 + 1) as u64)) + el(0, i as u64, m as u64)).collect())
                    .collect();
                let (e_in, s_shift) = (el(42, 43, 44), el(5, 6, 7));
                let a1 = (kern == Kern::Rms).then(|| anc_table(&anchors, c2, k));
                let run_new = |tabs: &[Vec<E>]| {
                    let mut tp = Transcript::new(b"test.parallel_uspec");
                    let tables = tabs.iter().map(|v| ScrubVec::new(v.clone())).collect();
                    let out = if let Some(a1) = &a1 {
                        let anc = anc_table(&anchors, mult, k);
                        prove_uspec_masked_anc(&mut tp, kern, k, &degs, &ts, &mask_words_buf, &home_ms, E::zero(), e_in, s_shift, anc, Some(a1.clone()), tables)
                    } else {
                        prove_uspec_masked(&mut tp, kern, k, &degs, &ts, &mask_words_buf, &home_ms, E::zero(), e_in, s_shift, &anchors, mult, tables)
                    }
                    .expect("prove_uspec_masked");
                    (out, <E as ChallengeField>::challenge(&mut TView::new(&mut tp), SC_CH))
                };
                let ((w, eps, point, sigma, kappas), next) = run_new(&tabs);
                let mut tr = Transcript::new(b"test.parallel_uspec");
                let (rw, reps, rpoint, rsigma, rkappas) =
                    ref_prove_uspec_masked(&mut tr, kern, k, &degs, &ts, &mask_words_buf, &home_ms, e_in, s_shift, &anchors, mult, c2, tabs.clone());
                let rnext = <E as ChallengeField>::challenge(&mut TView::new(&mut tr), SC_CH);
                assert_eq!((w.mu_t, &w.round_polys, &w.finals), (rw.mu_t, &rw.round_polys, &rw.finals), "k={k} {kern:?} wire");
                assert_eq!((eps, &point, sigma, &kappas), (reps, &rpoint, rsigma, &rkappas), "k={k} {kern:?} outputs");
                assert_eq!(next, rnext, "k={k} {kern:?} transcript state");
                checked += 1;

                let mut bad = tabs.clone();
                bad[nf - 1][n - 1] += E::one();
                let ((wb, ..), _) = run_new(&bad);
                assert_ne!(wb.round_polys, rw.round_polys, "control k={k} {kern:?}: a changed table entry changes the rounds");

                let anc = anc_table(&anchors, mult, k);
                let mut ref_anc = vec![E::zero(); n];
                let mut ref_anc1 = vec![E::zero(); n];
                for (wgt, a) in &anchors {
                    for (i, &ev) in ref_eq_tab(a).iter().enumerate() {
                        ref_anc[i] += mult * *wgt * ev;
                        ref_anc1[i] += c2 * *wgt * ev;
                    }
                }
                assert_eq!(anc, ref_anc, "k={k} anchor table");
                let cur = (0..n).fold(E::zero(), |s, i| {
                    let f: Vec<E> = tabs.iter().map(|tb| tb[i]).collect();
                    let (b1, b2) = kern_bodies(kern, &f);
                    s + ref_anc[i] * b1 + ref_anc1[i] * b2
                });
                let tb: Vec<ScrubVec<E>> = tabs.iter().map(|v| ScrubVec::new(v.clone())).collect();
                assert_eq!(unit_sum(kern, &anc, a1.as_deref(), &tb), cur, "k={k} {kern:?} unit sum");
                assert!(check_exact_sum("t", kern, &anc, a1.as_deref(), &tb, cur).is_ok(), "k={k} {kern:?} exact sum");
                assert!(check_exact_sum("t", kern, &anc, a1.as_deref(), &tb, cur + E::one()).is_err(), "control k={k} {kern:?}: off sum refused");
                checked += 1;
            }
        }
        assert_eq!(checked, 4 + 3 + 3 + 2 + 1 + 2 * ANCHORED_KERNS.len() * 2, "every comparison ran");
    }

    /// Author: Deepak Buddha. The RoPE VJP anchor table folds to the verifier's
    /// `rope_anchor` at a point, and a changed sin cell moves it.
    #[test]
    fn rope_anchor_table_matches_the_verifier_form() {
        let el = |a: u64, b: u64, c: u64| scalar_from_words::<E>(&[a, b, c]);
        let k = 6usize;
        let n = 1usize << k;
        let pt = |s: u64| -> Vec<E> { (0..k as u64).map(|j| el(3 + 7 * j + s, 11 + 5 * j + s, 17 + 3 * j + s)).collect() };
        let anchors = vec![(el(1, 0, 0), pt(1)), (el(4, 5, 6), pt(9))];
        let mult = el(7, 0, 0);
        let c: Vec<E> = (0..n as u64).map(|i| el(100 + i, 0, 0)).collect();
        let mut s: Vec<E> = (0..n as u64).map(|i| el(300 + 2 * i, 0, 0)).collect();
        let r = pt(23);
        let verifier = |s: &[E]| -> E {
            let er = ref_eq_tab(&r);
            mult * anchors.iter().fold(E::zero(), |acc, (w, a)| {
                let ea = ref_eq_tab(a);
                acc + *w * (0..n).fold(E::zero(), |x, y| x + er[y] * (ea[y] * c[y] + ea[y ^ 1] * s[y]))
            })
        };
        let anc = rope_anc_table("t", &anchors, mult, k, &c, &s).unwrap();
        assert_eq!(eval_mle_ext(&anc, &r), verifier(&s));
        assert!(rope_anc_table("t", &anchors, mult, k, &c[..n / 2], &s).is_err(), "short tables refused");
        s[5] += E::one();
        assert_ne!(eval_mle_ext(&anc, &r), verifier(&s), "control: a changed sin cell moves the anchor");
        let anc2 = rope_anc_table("t", &anchors, mult, k, &c, &s).unwrap();
        assert_eq!(eval_mle_ext(&anc2, &r), verifier(&s));
    }

    /// Author: Deepak Buddha. Positive controls of the exact units: the honest
    /// softmax VJP (`P (gp - dsm)`, `dsm` the committed row dots) and RMSNorm VJP
    /// tables meet their sums, and 1 forged row dot or 1 forged gradient cell is
    /// refused by name; no table is adjusted to fit.
    #[test]
    fn exact_units_refuse_a_forged_row_dot_or_gradient_cell() {
        let el = |a: u64, b: u64, c: u64| scalar_from_words::<E>(&[a, b, c]);
        let (lq, lk) = (3usize, 3usize);
        let (k, n) = (lq + lk, 1usize << (lq + lk));
        let anchors = vec![(E::one(), (0..k as u64).map(|j| el(5 + j, 9 + 2 * j, 1 + 3 * j)).collect::<Vec<E>>())];
        let anc = anc_table(&anchors, E::one(), k);
        let p: Vec<E> = (0..n as u64).map(|i| lift(B::from(1 + (i * 37) % 11))).collect();
        let gp: Vec<E> = (0..n as u64).map(|i| lift(B::from(3 + (i * 53) % 17))).collect();
        let dsm: Vec<E> = (0..1usize << lq).map(|q| (0..1usize << lk).fold(E::zero(), |s, kk| s + p[(q << lk) | kk] * gp[(q << lk) | kk])).collect();
        let bcast = |d: &[E]| ScrubVec::new((0..n).map(|y| d[y >> lk]).collect::<Vec<E>>());
        let gsc: Vec<E> = (0..n).map(|y| p[y] * (gp[y] - dsm[y >> lk])).collect();
        let target = (0..n).fold(E::zero(), |s, y| s + anc[y] * gsc[y]);
        let tabs = |d: &[E]| vec![ScrubVec::new(p.clone()), ScrubVec::new(gp.clone()), bcast(d)];
        assert!(check_exact_sum("dsoftmax", Kern::PDiff, &anc, None, &tabs(&dsm), target).is_ok(), "honest softmax VJP");
        let mut tested = 0;
        for q in 0..dsm.len() {
            let mut forged = dsm.clone();
            forged[q] += E::one();
            let e = check_exact_sum("dsoftmax", Kern::PDiff, &anc, None, &tabs(&forged), target).unwrap_err();
            assert!(e.contains("dsoftmax") && e.contains("exact sum violated"), "{e}");
            tested += 1;
        }

        let (m1, m2) = (el(1, 0, 0) * lift(inv_pow2(4).unwrap()), el(3, 0, 0));
        let u: Vec<E> = (0..n as u64).map(|i| lift(B::from(16 + i % 7))).collect();
        let gn: Vec<E> = (0..n as u64).map(|i| lift(B::from(2 + (i * 29) % 13))).collect();
        let c3: Vec<E> = (0..n as u64).map(|i| lift(B::from(5 + (i * 7) % 19))).collect();
        let x: Vec<E> = (0..n as u64).map(|i| lift(B::from(1 + (i * 61) % 23))).collect();
        let a_m1: Vec<E> = anc.iter().map(|&a| m1 * a).collect();
        let a_m2: Vec<E> = anc.iter().map(|&a| -m2 * a).collect();
        let dx = (0..n).fold(E::zero(), |s, y| s + anc[y] * (m1 * u[y] * gn[y] - m2 * c3[y] * x[y]));
        let rms = |gn: &[E]| vec![ScrubVec::new(u.clone()), ScrubVec::new(gn.to_vec()), ScrubVec::new(c3.clone()), ScrubVec::new(x.clone())];
        assert!(check_exact_sum("drms_mlp.0", Kern::Rms, &a_m1, Some(&a_m2), &rms(&gn), dx).is_ok(), "honest RMSNorm VJP");
        for y in [0, n / 3, n - 1] {
            let mut forged = gn.clone();
            forged[y] += E::one();
            assert!(check_exact_sum("drms_mlp.0", Kern::Rms, &a_m1, Some(&a_m2), &rms(&forged), dx).is_err(), "forged gn cell {y} passed");
            tested += 1;
        }
        assert_eq!(tested, (1 << lq) + 3);
    }
}
