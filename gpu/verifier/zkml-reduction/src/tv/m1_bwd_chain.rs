//! Stage B.2 (DEV, not of record; author: Deepak Buddha): the verifier of the
//! chained backward section (`TVBWDCH2`) on the receiver contract of
//! [`crate::skel::v4v::bwd_graph`]: 0 waivers on routed finals, with the
//! open conditions named by `ChainSummary::open_line`.
//!
//! Order on `t`, after `tv/bwd_stmt` (the prover writes the same events):
//! 1. The 142 D-s units (`DsRun`); a Given unit first draws its point.
//! 2. The head aux units, then `unembed_t` (raised); the 18 head direct
//!    closings; the 15 bridges `L-1 .. 0`.
//! 3. Per layer `L-1 .. 0`: its port units in `bwd_port_units` order, its gain
//!    units and raised weight DS between them, then its direct opens (an
//!    open on an oracle-6 row scale or row dot goes into `Lambda`).
//! 4. Later, outside the section: the layer forward-point ties on each
//!    layer's C2' opening and `head_normed_fwd_tie` at the forward unembed
//!    claim ([`verify_head_normed_tie`]).
//!
//! A masked unit starts at the sum of its masked inputs (or a fresh point at
//! 0, or a free split scalar absorbed under `sc/finals`), runs the masked
//! core, and closes with 1 linear claim: its round blocks plus
//! `eps 2^-k (v - V_true)` in committed values equal `sigma`. Each final is
//! taken once by its 1 receiver, which reads the final's home scalar once:
//! on oracle 6 into `Lambda`, on oracle 1 into the layer list. The closure:
//! every ledger empty, CopyTie of the oracle-6 frame (with the raised
//! claims) and of every layer's backward frames, no clear gradient, and the
//! claim counts. Each layer's list (its port closings and its direct opens
//! on a backward column) goes to that layer's C2' opening, merged with the
//! forward list; a finish with no list refuses by name
//! (`NAME_CHAIN_LAYER_OPEN`). Every forward operand (`View`) and softmax row
//! dot is a committed column of the layer, so no claim is left unopened.

use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}};

use super::b3_gemm_ver::{
    B3GemmLayout, B3OutMask, Br14TieUnit, NANO_BR14_WGRAD_CLAIMS, NANO_BR14_WGRADS, NanoBr14WgradSubset,
    br14_wgrad_end_from_outputs, nano_br14_wgrad_mask_slots, nano_wgrad_scope_rows, verify_nano_br14_wgrad_subset,
};
use super::b3_gradient_bridge::{BR14_BRIDGE_CLAIMS, FLOOR_BLOCKS, GradientBridgePayload, floor_block, floor_end_claim, floor_point};
use super::b3_h6_exponent::exponent_claims;
use super::b3_h6_handoff::{H6Part, H6_TIES, h6_opening};
use super::b3_h6_integer::integer_claims;
use super::b3_wgrad_schedule::nano_wgrad_chain;
use super::b3_wgrad_wire::B3WgradPayload;
use super::head_bwd_oracle::OHeadBwdLayout;
use super::layer_bwd_oracle::LayerBwdLayout;
use super::m1_bwd_section::{bwd_given_point, mutant, BwdMutant, M1BwdChainPayload, WireMaskedUnit, WireRaisedWds, BWD_STMT};
use crate::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, BoundarySlot, PeGeo};
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain};
use crate::fasr_next::msc::{self, LinClaim, LinTerm, MscRaisedProof, TieGroup, TieItem, TieKind, TieReads, ORACLE_BOUNDARY, ORACLE_MODEL};
use crate::fasr_next::tags::SC_FINALS;
use crate::fasr_next::tview::TView;
use crate::goldilocks::{lift, Ext as E};
use crate::resident::reduce::masked_port::{self as mp, ORACLE_LAYER_MAIN};
use crate::skel::mask_slot::{slot_base, ROUND_FRAME};
use crate::skel::msc_prove::schedule_ks_m1_exec_dims;
use crate::skel::v4v::bwd::{
    absorb_root6, ds_core, ds_degs, ds_schedule, ds_weight, home_halves, home_term, layer_lin, push_lin, sched_dims_of, sub_slot, DsKind, DsRun,
    PointSource, Root6, ScaleOf, DS_RHO,
};
use crate::skel::v4v::bwd_graph::{fk, Fam, Fk, Graph, HeadClaim, Kern, Orc, Pad, Span, Start, Step, Target, USpec, UnitScale, View, WIn, WSpec, HEAD_FREE};
use crate::skel::v4v::bwd_head::{bits, eq_mle, eq_row_masked};
use crate::skel::v4v::bwd_layer::{aux_schedule, bwd_col_slot, port_keys, wds_key, BwdCol, FinalKey, LayerBwdFrames, TakeLedger, LAYER_DATA_CEIL_NANO};
use crate::skel::v4v::masked_arm::MaskedUnit;
use crate::skel::v4v::{model_slots_opts, msc_ds, Doors, Refused, Slot, V4Site, V4Stmt, V4Verifier};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};

pub const NAME_CHAIN_SHAPE: &str = "chained unit off the dev receiver contract";
pub const NAME_HEAD_DIRECT: &str = "head direct value off its final";
pub const NAME_LAYER_TIE: &str = "layer backward mask group not read exactly its count";
pub const NAME_CHAIN_CLAIMS: &str = "chained section: claim count off the contract";
pub const NAME_AUX_LEDGER: &str = "aux finals ledger";
pub const NAME_PORT_LEDGER: &str = "port finals ledger";
pub const NAME_CHAIN_ROPE: &str = "chained RoPE VJP: no table of the SB13 digest";
const NAME_NANO_WGRADS: &str = "Nano B3 weight-gradient openings";

/// The layer oracle of Llama Nano 8M: `2^26` cells, its mask slot at the top.
const LAYER_LOG_N: u32 = 26;

struct NanoWgradStage {
    payload: B3WgradPayload,
    root: [u8; 32],
    step_context: [u8; 32],
    head_model: Option<([u8; 32], u32)>,
    dgrad_context: Option<crate::tv::b3_dgrad::DgradContext>,
    h_shifts: Option<[i32; crate::tv::f8_contract::N_LAYERS]>,
    operand_fracs: Option<[u8; crate::tv::b3_forward_operands::GRID_COUNT]>,
    hn2_source: Option<(u32, u32, crate::tv::deg5_zc::AtomSpec)>,
    gradient_bridge: Option<StagedGradientBridge>,
}

struct StagedGradientBridge {
    payload: GradientBridgePayload,
    tokens: Vec<u32>,
}

struct H6HeadProducer {
    layout: OHeadBwdLayout,
    roots: [[u8; 32]; 2],
}

struct PendingHeadH6 {
    claims: [LinClaim<E>; H6_TIES],
    roots: [[u8; 32]; 2],
}

struct LayerSourceOpenings {
    subsets: Vec<NanoBr14WgradSubset>,
    gradient_end: Vec<LinClaim<E>>,
    head_h6: Option<PendingHeadH6>,
    head_tail: Option<PendingHeadH6>,
    interlayer_end: Vec<LinClaim<E>>,
    attention_numerator_end: Vec<LinClaim<E>>,
    layer_row_scale_end: Vec<LinClaim<E>>,
    mlp_up_end: Vec<LinClaim<E>>,
    dgrad_end: Vec<LinClaim<E>>,
    forward_operands: Vec<(u32, Vec<LinClaim<E>>)>,
}

struct FloorOpening {
    block: usize,
    point: Vec<E>,
    lambda: E,
    value: E,
}

impl FloorOpening {
    fn end_claim(&self) -> Result<LinClaim<E>, Refused> {
        floor_end_claim(self.block, &self.point, self.lambda, self.value)
    }
}

impl NanoWgradStage {
    fn verify_scope(
        &self, layer: Option<u32>, roots: &[[u8; 32]], layouts: Vec<B3GemmLayout>,
    ) -> Result<NanoBr14WgradSubset, Refused> {
        let scope = nano_wgrad_scope_rows(layer)?;
        if layouts.len() != scope.len() {
            return no(V4Site::Shape, format!("{NAME_NANO_WGRADS}: incorrect layout count for {layer:?}"));
        }
        let masks = nano_br14_wgrad_mask_slots()?;
        let messages = &self.payload.units[scope.clone()];
        let units: Vec<_> = messages.iter().zip(layouts).zip(&masks[scope])
            .map(|((message, layout), mask)| Br14TieUnit {
                layout,
                value: message.value,
                proof: message.proof.clone(),
                mask_home: Some(B3OutMask::same_oracle(ORACLE_BOUNDARY, mask.out_home, E::one())),
            }).collect();
        let mut chain = nano_wgrad_chain(&self.step_context, layer, roots);
        verify_nano_br14_wgrad_subset(&mut chain, &self.root, layer, &units)
    }

    fn floor_opening(&self, layer: Option<u32>, roots: &[[u8; 32]]) -> Result<Option<FloorOpening>, Refused> {
        let Some(bridge) = &self.gradient_bridge else { return Ok(None) };
        let block = floor_block(layer)?;
        let (point, lambda) = floor_point(&self.step_context, &self.root, block, roots)?;
        Ok(Some(FloorOpening { block, point, lambda, value: bridge.payload.floors[block] }))
    }

    fn h6_claims(
        &self, layer: &LayerBwdLayout, layer_roots: &[[u8; 32]; 3], head: &H6HeadProducer,
    ) -> Result<([LinClaim<E>; H6_TIES], PendingHeadH6), Refused> {
        let Some(bridge) = &self.gradient_bridge else {
            return no(V4Site::Statement, "layer 0 to H6 requires the gradient bridge");
        };
        let opening = |part: H6Part| h6_opening(
            part, &self.step_context, &self.root, &head.roots, layer_roots,
            bridge.payload.h6_values[part.index()],
        );
        let (layer_integer, head_integer) = integer_claims(layer, &head.layout, &opening(H6Part::Integer)?)?;
        let (layer_exponent, head_exponent) = exponent_claims(layer, &head.layout, &opening(H6Part::Exponent)?)?;
        Ok((
            [layer_integer, layer_exponent],
            PendingHeadH6 { claims: [head_integer, head_exponent], roots: head.roots },
        ))
    }
}

enum NanoWgradPhase {
    Staged {
        payload: B3WgradPayload,
        root: [u8; 32],
        gradient_bridge: Option<GradientBridgePayload>,
        w_unemb_frac: Option<u32>,
    },
    LayersOpened { stage: NanoWgradStage, openings: LayerSourceOpenings },
    SourcesOpened { root: [u8; 32], gradient_bridge: bool },
}

thread_local! {
    static NANO_WGRADS: RefCell<Option<NanoWgradPhase>> = const { RefCell::new(None) };
}

/// Stage the versioned messages against the caller's expected boundary root.
pub fn stage_nano_wgrads(payload: B3WgradPayload, root: [u8; 32]) -> Result<(), Refused> {
    stage_nano_wgrads_with_bridge(payload, root, None, None)
}

/// Stage the versioned gradient messages and optional BR14 floor/scatter proof.
pub fn stage_nano_wgrads_with_bridge(
    payload: B3WgradPayload, root: [u8; 32], gradient_bridge: Option<GradientBridgePayload>, w_unemb_frac: Option<u32>,
) -> Result<(), Refused> {
    if payload.units.len() != NANO_BR14_WGRADS {
        return no(V4Site::Shape, format!("{NAME_NANO_WGRADS}: incomplete message inventory"));
    }
    if gradient_bridge.as_ref().is_some_and(|bridge| bridge.head_norms.is_some()) != w_unemb_frac.is_some() {
        return no(V4Site::Statement, "the HN1 bridge requires the verified unembedding fraction");
    }
    NANO_WGRADS.with(|s| {
        let mut s = s.borrow_mut();
        if s.is_some() {
            return no(V4Site::TranscriptOrder, format!("{NAME_NANO_WGRADS}: a proof is already staged"));
        }
        *s = Some(NanoWgradPhase::Staged { payload, root, gradient_bridge, w_unemb_frac });
        Ok(())
    })
}

/// Drop staged messages and completion state at the standalone proof boundary.
pub fn clear_nano_wgrads() {
    NANO_WGRADS.with(|s| *s.borrow_mut() = None);
}

/// Number of GEMM closings opened by the active, completed V4 proof.
pub fn nano_wgrads_checked() -> usize {
    let active_root = NANO_WGRADS.with(|s| match *s.borrow() {
        Some(NanoWgradPhase::SourcesOpened { root, .. }) => Some(root),
        _ => None,
    });
    if let Some(root) = active_root {
        let verified = crate::skel::v4drv::with(|v| {
            Ok(v.boundary_record().root == root && v.br14_wgrad_end_opened() == 2 * NANO_BR14_WGRADS)
        });
        if verified == Some(true) {
            return NANO_BR14_WGRAD_CLAIMS;
        }
    }
    0
}

/// Counts the floor blocks and the scatter relation after the layer-0 to H6,
/// source and proof-end openings pass for the current boundary root.
pub fn nano_gradient_bridge_checked() -> (usize, bool) {
    let root = NANO_WGRADS.with(|s| match *s.borrow() {
        Some(NanoWgradPhase::SourcesOpened { root, gradient_bridge: true }) => Some(root),
        _ => None,
    });
    if let Some(root) = root {
        let verified = crate::skel::v4drv::with(|v| {
            Ok(v.boundary_record().root == root && v.br14_gradient_bridge_opened() == BR14_BRIDGE_CLAIMS)
        });
        if verified == Some(true) {
            return (FLOOR_BLOCKS, true);
        }
    }
    (0, false)
}

/// Receiver plants of the tests: each drops 1 receiver edge, so its final is
/// left for the ledger (or waived by the matching mutant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    DropDsReceiver,
    DropAuxReceiver,
    DropWdsReceiver,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static PLANT: std::cell::Cell<Option<Plant>> = const { std::cell::Cell::new(None) };
    static LAYER_CLAIMS: std::cell::RefCell<Vec<LayerClaim>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Set the receiver plant of this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_plant(p: Option<Plant>) {
    PLANT.with(|c| c.set(p));
}

fn plant() -> Option<Plant> {
    #[cfg(any(test, feature = "test-support"))]
    return PLANT.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    None
}

/// The layer claims of the last chained run on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn take_layer_claims() -> Vec<LayerClaim> {
    LAYER_CLAIMS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// 1 oracle-1 claim of a layer: a port closing or a direct open. `pending`:
/// a forward operand its open would owe; `None` on every claim of the contract.
#[derive(Clone, Debug)]
pub struct LayerClaim {
    pub layer: u32,
    pub claim: LinClaim<E>,
    pub pending: Option<View>,
}

/// Layer `l`'s backward list for its C2' opening: the claims (canonical,
/// oracle 1, no pending view) and the slot items they read (cells above the
/// layer slot base); `views` the pending views left out.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BwdLayerLin {
    pub claims: Vec<LinClaim<E>>,
    pub items: Vec<TieItem>,
    pub views: usize,
}

/// What the chained run leaves for the summary.
/// Domain tag for the Fiat-Shamir random batching challenge on multi-input `Start::Inputs`.
pub const BWD_BATCH_ALPHA: crate::fasr_next::fs::Tag = crate::fasr_next::fs::Tag::new(b"tv/bwd_alpha");

#[derive(Clone, Debug, Default)]
pub struct ChainOut {
    pub finals_bound: usize,
    pub finals_want: usize,
    pub waivers: usize,
    pub layer_claims: usize,
    pub pending_views: usize,
    pub lin: usize,
    pub raised: usize,
    /// Each layer's list for its C2' opening.
    pub lists: BTreeMap<u32, BwdLayerLin>,
    /// O_end backward mask frames for final CopyTie verification across complete `Lambda`.
    pub o6_frame: Option<crate::skel::v4v::bwd::DsFrames>,
    /// Extra O6 reads from test plants (empty in honest runs).
    pub o6_extra: Vec<TieReads>,
}

#[derive(Clone, Copy, Debug)]
enum Home {
    O6(u64),
    /// Layer, cell relative to the layer slot base.
    L(u32, u64),
}

struct Got {
    a: E,
    kappa: E,
    point: Vec<E>,
    home: Home,
}

/// The `eq` table of `x` (LSB first: bit `j` of the index is `x[j]`).
fn eq_table(x: &[E]) -> Vec<E> {
    let mut t = vec![E::one()];
    for &xj in x {
        let lo: Vec<E> = t.iter().map(|&a| a * (E::one() - xj)).collect();
        let hi: Vec<E> = t.iter().map(|&a| a * xj).collect();
        t = [lo, hi].concat();
    }
    t
}

/// The public RoPE tables of the statement: the correctly rounded table whose
/// digest is SB13's, at the layer's `S x d_h` from position 0.
fn rope_tables(v: &V4Verifier, g: &PeGeo) -> Result<(Vec<E>, Vec<E>), Refused> {
    use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
    let Some(sb) = v.st.sv.sb13.as_ref() else {
        return no(V4Site::Statement, NAME_CHAIN_ROPE);
    };
    let llama3_scaling = sb.llama3.map(|(factor, low_freq_factor, high_freq_factor, omp)| Llama3RopeScaling {
        factor,
        low_freq_factor,
        high_freq_factor,
        original_max_position: omp as usize,
    });
    for table_format in [RopeTableFormat::Fp8Cr, RopeTableFormat::Bf16Cr] {
        let cfg = RopeConfig {
            n_seq_vars: g.log_seq() as usize,
            n_dim_vars: g.n_head_dim as usize,
            q_base: 0,
            theta_base: sb.rope_theta,
            llama3_scaling,
            table_format,
        };
        let spec = cfg.spec();
        if spec.cr_unproven == 0 && crate::stmt_v13::rope_digest(&spec) == sb.rope_table_digest {
            return Ok((spec.cos.iter().map(|&c| lift(c)).collect(), spec.sin.iter().map(|&c| lift(c)).collect()));
        }
    }
    no(V4Site::Statement, NAME_CHAIN_ROPE)
}

/// `x` fitted to `n` coordinates: its high `n` (longer) or zeros below it.
fn fit(x: &[E], n: usize) -> Vec<E> {
    if x.len() >= n {
        x[x.len() - n..].to_vec()
    } else {
        let mut v = vec![E::zero(); n - x.len()];
        v.extend_from_slice(x);
        v
    }
}

/// The one-hot MLE of the token ids at `x = [v | s]` (`nv` vocab variables).
pub fn onehot_mle(tokens: &[u32], nv: usize, x: &[E]) -> E {
    let (xv, xs) = x.split_at(nv.min(x.len()));
    tokens.iter().enumerate().fold(E::zero(), |acc, (s, &tok)| acc + eq_mle(xs, &bits(s as u64, xs.len())) * eq_mle(xv, &bits(u64::from(tok), xv.len())))
}

fn no<T>(site: V4Site, why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused { site, why: why.into() })
}

fn err(site: V4Site) -> impl Fn(String) -> Refused {
    move |why| Refused { site: site.clone(), why }
}

struct Eng<'p> {
    g: PeGeo,
    gr: Graph,
    run: DsRun,
    p: &'p M1BwdChainPayload,
    ce_mult: E,
    inv_2: E,
    inv_2k_final: E,
    inv_d_model: E,
    /// `2^{-k_v}` of `rowscale_vec_v`, `v < 2L`.
    inv_2k_layer: Vec<E>,
    c_scale: E,
    pow2_ls: E,
    /// The public RoPE tables `(cos, sin)`, `S x d_h`.
    rope: (Vec<E>, Vec<E>),
    tokens: Vec<u32>,
    o6: Vec<BoundarySlot>,
    o5: Vec<Slot>,
    aux_names: Vec<String>,
    wds_keys: Vec<FinalKey>,
    homes: BTreeMap<Fk, Home>,
    pts: BTreeMap<Fk, Vec<E>>,
    vals: BTreeMap<Fk, (E, E)>,
    ds_taken: BTreeSet<Fk>,
    aux: TakeLedger<()>,
    ports: BTreeMap<u32, TakeLedger<()>>,
    frames: BTreeMap<u32, LayerBwdFrames>,
    groups: BTreeMap<u32, Vec<TieGroup>>,
    lclaims: Vec<LayerClaim>,
    pads: BTreeMap<Pad, u64>,
    absorbed: BTreeSet<usize>,
    rhos: BTreeMap<String, Vec<E>>,
    bound: usize,
    waivers: usize,
    extra6: Vec<TieReads>,
    extra1: BTreeMap<u32, Vec<TieReads>>,
    /// Layer home cells (slot relative) read by no opened claim: a pending
    /// view's or a waived final's.
    unopened: BTreeMap<u32, BTreeSet<u64>>,
    lists: BTreeMap<u32, BwdLayerLin>,
    dropped: Option<Fk>,
}

/// The chained verification after the screen, the pin and `tv/bwd_stmt`.
pub fn verify_chain(v: &mut V4Verifier, t: &mut Transcript, root6: Option<Root6>, p: &M1BwdChainPayload, tokens: Vec<u32>) -> Result<ChainOut, Refused> {
    let staged = NANO_WGRADS.with(|s| s.borrow_mut().take());
    let wgrads = match staged {
        Some(NanoWgradPhase::Staged { payload, root, gradient_bridge, w_unemb_frac }) if root == v.boundary_record().root => {
            let gradient_bridge = gradient_bridge.map(|payload| StagedGradientBridge { payload, tokens: tokens.clone() });
            let head_model = w_unemb_frac.map(|frac| (v.model_record().root, frac));
            let hn2_source = if head_model.is_some() {
                let (_, seq, layers) = v.st.shape;
                let name = format!("rowscale_vec_{}", 2 * layers);
                let source = boundary_slot_table_opts(seq, layers, v.pe_opts_ex())
                    .and_then(|table| table.into_iter().find(|slot| slot.name == name))
                    .ok_or_else(|| err(V4Site::Shape)("missing final forward row scale in BR14".into()))?;
                let f = crate::skel::v4drv::final_normed_frac()
                    .ok_or_else(|| err(V4Site::Statement)("missing certified final-normalizer fraction".into()))?;
                Some((f, p.final_rf_frac, crate::tv::deg5_zc::AtomSpec { oracle: ORACLE_BOUNDARY, offset: source.offset, log_size: source.log_size }))
            } else {
                None
            };
            let step_context = t.digest();
            let (dgrad_context, h_shifts) = if gradient_bridge.as_ref().is_some_and(|bridge| bridge.payload.dgrad().is_some()) {
                use crate::tv::f8_contract::N_LAYERS;
                let mut weight_fracs = [[0; 7]; N_LAYERS];
                let mut shifts = [0; N_LAYERS];
                for layer in 0..N_LAYERS {
                    weight_fracs[layer] = crate::skel::v4drv::layer_dgrad_weights(layer)
                        .ok_or_else(|| err(V4Site::Statement)(format!("missing dgrad weight fractions at layer {layer}")))?;
                    shifts[layer] = crate::skel::v4drv::layer_h_shift(layer)
                        .ok_or_else(|| err(V4Site::Statement)(format!("missing MLP operand shift at layer {layer}")))?;
                }
                (Some(crate::tv::b3_dgrad::DgradContext {
                    step: step_context, mr14: v.model_record().root, br14: root, weight_fracs,
                }), Some(shifts))
            } else {
                (None, None)
            };
            // Capture the checked ledger here, before the parallel layer workers.
            let operand_fracs = if let Some(op) = gradient_bridge.as_ref().and_then(|b| b.payload.forward_operands()) {
                Some(match op.legacy_frac {
                    Some(grids) => grids,
                    None => {
                        let rows = (0..crate::tv::f8_contract::N_LAYERS)
                            .map(crate::skel::v4drv::layer_operand_ledger)
                            .collect::<Option<Vec<_>>>()
                            .ok_or_else(|| err(V4Site::Statement)("missing forward operand ledger".into()))?;
                        crate::tv::b3_forward_operands::nano_operand_fracs(&rows).map_err(err(V4Site::Statement))?
                    }
                })
            } else {
                None
            };
            Some(NanoWgradStage { payload, root, step_context, gradient_bridge, head_model, hn2_source, dgrad_context, h_shifts, operand_fracs })
        }
        Some(_) => return no(V4Site::TranscriptOrder, format!("{NAME_NANO_WGRADS}: unexpected proof phase or boundary root")),
        None => None,
    };
    head_b3::on_chain(t, &tokens, i128::from(p.ce_scale.mant))?;
    if let Some(bytes) = wgrads.as_ref().and_then(|s| s.gradient_bridge.as_ref())
        .and_then(|bridge| bridge.payload.loss_numerators())
    {
        crate::tv::b3_ce_numerators::scope::pin_roots(bytes).map_err(err(V4Site::Input))?;
    }
    let head_h6 = wgrads.as_ref().filter(|stage| stage.gradient_bridge.is_some())
        .map(|_| head_b3::staged_h6_producer()).transpose()?;
    let g = PeGeo::of_shape(v.st.shape).filter(|g| g.nano).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: PE{:?}", v.st.shape) })?;
    if slot_base(LAYER_LOG_N) != LAYER_DATA_CEIL_NANO {
        return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: layer slot base"));
    }
    let gr = Graph::new(&g, v.st.pe_opts().gains).map_err(err(V4Site::Statement))?;
    let finals_want = gr.check(&g).map_err(err(V4Site::Shape))?.iter().sum();
    let (_, s, l) = v.st.shape;
    let o6 = boundary_slot_table_opts(s, l, v.pe_opts_ex()).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no slot table") })?;
    let o5 = model_slots_opts(v.st.shape, v.st.pe_opts());
    let run = DsRun::new(v, root6, p.ds_scales, p.loss_mask.clone())?;
    let aux = TakeLedger::new(NAME_AUX_LEDGER, gr.aux_order()).map_err(err(V4Site::Statement))?;
    let (nq, nkv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
    let mut ports = BTreeMap::new();
    for l in 0..g.layers {
        let keys = port_keys(l, nq, nkv, mp::CAUSAL_BLOCKS as u32).map_err(err(V4Site::Shape))?;
        ports.insert(l, TakeLedger::new(NAME_PORT_LEDGER, keys).map_err(err(V4Site::Statement))?);
    }
    let exec = schedule_ks_m1_exec_dims(&sched_dims_of(&g)).map_err(err(V4Site::Shape))?;
    let dropped = match plant() {
        Some(Plant::DropDsReceiver) => Some(fk(Fam::Ds, format!("drms_dot_{}", 2 * g.layers), 0, None)),
        Some(Plant::DropAuxReceiver) => Some(fk(Fam::Aux, "final_drms_term1", 1, None)),
        Some(Plant::DropWdsReceiver) => Some(fk(Fam::Wds, "gate_t.0", 0, Some(g.layers - 1))),
        None => None,
    };
    let lin0 = v.lambda().lin.len();
    let raised0 = msc_ds::claims().len();
    let inv_2 = E::from(2u64).inverse().ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: inv 2") })?;
    let inv_2k_final = inv_2.pow([u64::from(p.final_rf_frac)]);
    let inv_d_model = inv_2.pow([u64::from(g.n_model)]);
    if p.layer_rf_fracs.len() != 2 * g.layers as usize {
        return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: {} layer row-scale fracs", p.layer_rf_fracs.len()));
    }
    let inv_2k_layer = p.layer_rf_fracs.iter().map(|&k| inv_2.pow([u64::from(k)])).collect();
    let c_scale = inv_2.pow([u64::from(g.n_head_dim / 2)]);
    let pow2_ls = E::from(2u64).pow([u64::from(g.log_seq())]);
    let rope = rope_tables(v, &g)?;
    let openings = layers_b3::on_chain(t, wgrads.as_ref(), head_h6.as_ref(), v.pe_opts_ex(), &p.layer_rf_fracs, &rope)?;
    let mut e = Eng {
        g,
        gr,
        run,
        p,
        ce_mult: p.ce_scale.multiplier(),
        inv_2,
        inv_2k_final,
        inv_d_model,
        inv_2k_layer,
        c_scale,
        pow2_ls,
        rope,
        tokens,
        o6,
        o5,
        aux_names: aux_schedule(&g, true).into_iter().map(|a| a.name).collect(),
        wds_keys: exec.iter().filter(|e| e.is_bwd).map(wds_key).collect(),
        homes: BTreeMap::new(),
        pts: BTreeMap::new(),
        vals: BTreeMap::new(),
        ds_taken: BTreeSet::new(),
        aux,
        ports,
        frames: (0..g.layers).map(|l| (l, LayerBwdFrames::default())).collect(),
        groups: BTreeMap::new(),
        lclaims: Vec::new(),
        pads: BTreeMap::new(),
        absorbed: BTreeSet::new(),
        rhos: BTreeMap::new(),
        bound: 0,
        waivers: 0,
        extra6: Vec::new(),
        extra1: BTreeMap::new(),
        unopened: BTreeMap::new(),
        lists: BTreeMap::new(),
        dropped,
    };
    e.ds_units(v, t)?;
    for s in &e.gr.head.clone() {
        e.step(v, t, s, None)?;
    }
    e.head_claims(t, v)?;
    for s in &e.gr.bridges.clone() {
        e.step(v, t, s, None)?;
    }
    for (i, (l, steps, opens)) in e.gr.layers.clone().iter().enumerate() {
        let wire = &p.layers[i];
        if wire.layer != *l {
            return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: layer entry {i} is layer {}", wire.layer));
        }
        let mut j = 0usize;
        for s in steps {
            let w = match s {
                Step::Unit(u) if u.fam == Fam::Port => {
                    j += 1;
                    wire.units.get(j - 1)
                }
                _ => None,
            };
            e.step(v, t, s, w)?;
        }
        for (f, target) in opens {
            e.open(v, f, target, *l)?;
        }
        let ports = steps.iter().filter(|s| matches!(s, Step::Unit(u) if u.fam == Fam::Port)).count();
        let cols = opens.iter().filter(|(_, tg)| !matches!(tg, Target::O6(_))).count();
        e.finish_layer(*l, ports + cols)?;
    }
    let out = e.closure(v, finals_want, lin0, raised0)?;
    if let Some(stage) = wgrads {
        NANO_WGRADS.with(|s| *s.borrow_mut() = Some(NanoWgradPhase::LayersOpened { stage, openings }));
    }
    Ok(out)
}

impl Eng<'_> {
    fn pad_cell(&mut self, pad: Pad) -> Result<u64, Refused> {
        if let Some(&c) = self.pads.get(&pad) {
            return Ok(c);
        }
        let c = self.run.alloc_scalar(true)?;
        self.pads.insert(pad, c);
        Ok(c)
    }

    /// `head_direct[i]`, absorbed under `sc/finals` at its first use.
    fn wire(&mut self, t: &mut Transcript, i: usize) -> Result<E, Refused> {
        let Some(&a) = self.p.head_direct.get(i) else {
            return no(V4Site::Shape, format!("{NAME_HEAD_DIRECT}: no index {i}"));
        };
        if self.absorbed.insert(i) {
            absorb_ext(&mut TView::new(t), SC_FINALS, &[a]);
        }
        Ok(a)
    }

    fn slot6(&self, name: &str) -> Result<(u64, u32), Refused> {
        self.o6
            .iter()
            .find(|x| x.name == name)
            .map(|x| (x.offset, x.log_size))
            .ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no oracle-6 slot {name}") })
    }

    fn slot5(&self, name: &str) -> Result<(u64, u32), Refused> {
        self.o5
            .iter()
            .find(|x| x.name == name)
            .map(|x| (x.offset, x.log_size))
            .ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no oracle-5 slot {name}") })
    }

    fn frame(&mut self, l: u32) -> Result<&mut LayerBwdFrames, Refused> {
        self.frames.get_mut(&l).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no layer {l}") })
    }

    /// The home of `f` on its receiver's oracle.
    fn alloc_home(&mut self, f: &Fk) -> Result<(), Refused> {
        let Some(rx) = self.gr.rx(f) else {
            return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {f:?} has no receiver"));
        };
        let h = match rx.oracle() {
            Orc::O6 => Home::O6(self.run.alloc_scalar(false)?),
            Orc::Layer(l) => {
                let rel = self.frame(l)?.alloc_scalar(1).map_err(err(V4Site::Input))?;
                self.groups.entry(l).or_default().push(TieGroup { offset: slot_base(LAYER_LOG_N) + rel, len: 4, reads: 1 });
                Home::L(l, rel)
            }
        };
        self.homes.insert(f.clone(), h);
        Ok(())
    }

    /// The home term `c m_F` of a taken final, read once on `want`.
    fn home(&mut self, h: Home, c: E, want: u32) -> Result<LinTerm<E>, Refused> {
        match h {
            Home::O6(cell) if want == ORACLE_BOUNDARY => home_term(ORACLE_BOUNDARY, cell, c),
            Home::L(l, rel) if want == ORACLE_LAYER_MAIN => {
                self.frame(l)?.read(rel).map_err(err(V4Site::Input))?;
                home_term(ORACLE_LAYER_MAIN, slot_base(LAYER_LOG_N) + rel, c)
            }
            _ => no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: home {h:?} read on oracle {want}")),
        }
    }

    fn port_ledger(&mut self, f: &Fk) -> Result<&mut TakeLedger<()>, Refused> {
        let l = f.1.layer.ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: port {f:?} has no layer") })?;
        self.ports.get_mut(&l).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no layer {l}") })
    }

    /// The ledger take of `f`: `(A, kappa)`.
    fn take_one(&mut self, f: &Fk) -> Result<(E, E), Refused> {
        match f.0 {
            Fam::Ds => {
                let d = self.run.ledger().take(&f.1.unit, f.1.atom)?;
                self.ds_taken.insert(f.clone());
                Ok((d.value, d.kappa))
            }
            Fam::Aux => {
                self.aux.take(&f.1).map_err(err(V4Site::Input))?;
                Ok(self.vals[f])
            }
            Fam::Port => {
                self.port_ledger(f)?.take(&f.1).map_err(err(V4Site::Input))?;
                Ok(self.vals[f])
            }
            Fam::Wds => {
                let w = msc_ds::wds_take(&f.1)?;
                Ok((w.value, w.kappa))
            }
        }
    }

    /// The receiver takes `f`, once.
    fn take(&mut self, f: &Fk) -> Result<Got, Refused> {
        let home = *self.homes.get(f).ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_CHAIN_SHAPE}: {f:?} has no home") })?;
        let (a, kappa) = self.take_one(f)?;
        let point = self.pts.get(f).cloned().unwrap_or_default();
        self.bound += 1;
        Ok(Got { a, kappa, point, home })
    }

    /// A final no receiver took, under its matching mutant: taken, its home
    /// read by a synthetic claim, counted as a waiver.
    fn waive(&mut self, f: &Fk) -> Result<(), Refused> {
        let home = *self.homes.get(f).ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_CHAIN_SHAPE}: {f:?} has no home") })?;
        self.take_one(f)?;
        match home {
            Home::O6(cell) => self.extra6.push(vec![(cell, 2)]),
            Home::L(l, rel) => {
                self.frame(l)?.read(rel).map_err(err(V4Site::Input))?;
                self.extra1.entry(l).or_default().push(vec![(slot_base(LAYER_LOG_N) + rel, 2)]);
                self.unopened.entry(l).or_default().insert(rel);
            }
        }
        self.waivers += 1;
        Ok(())
    }

    fn finals(&mut self, w: &WireMaskedUnit, nf: usize, name: &str) -> Result<Vec<E>, Refused> {
        let mut f = w.finals.clone();
        if f.len() < nf && mutant(BwdMutant::SkipFinals) {
            self.waivers += nf - f.len();
            f.resize(nf, E::zero());
        }
        if f.len() != nf {
            return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: {name} sends {} finals, owed {nf}", f.len()));
        }
        Ok(f)
    }

    fn ds_units(&mut self, v: &mut V4Verifier, t: &mut Transcript) -> Result<(), Refused> {
        let g = self.g;
        let (nm, nv) = (g.n_model as usize, g.n_vocab as usize);
        let p = self.p;
        if p.ds_units.len() != self.run.schedule().len() {
            return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: {} D-s units", p.ds_units.len()));
        }
        for (i, u) in p.ds_units.iter().enumerate() {
            let Some(spec) = self.run.next_spec().cloned() else {
                return no(V4Site::Statement, format!("D-s unit {i} past the schedule"));
            };
            let name = spec.name();
            let at = |e: Refused| Refused { site: e.site, why: format!("D-s unit {i} {name}: {}", e.why) };
            let given = match (spec.kind.source(), spec.kind.point_log(&g)) {
                (PointSource::Given, Some(lg)) => {
                    v.challenge_ok().map_err(at)?;
                    Some(bwd_given_point(t, lg as usize))
                }
                _ => None,
            };
            let finals = self.finals(u, spec.finals(), &name).map_err(at)?;
            let unit = MaskedUnit { mu_t: Some(u.mu_t), rounds: &u.round_polys, finals: &finals };
            let a_scat = (spec.kind == DsKind::Scatter).then_some(p.a_scat);
            let c = self.run.unit(v, &mut TView::new(t), &unit, given.as_deref(), a_scat).map_err(at)?;
            for (atom, layer) in spec.final_layers().into_iter().enumerate() {
                let point = match (spec.kind, atom) {
                    (DsKind::CeDenom, _) => [c.point.as_slice(), &c.rho].concat(),
                    (DsKind::Wgrad(sc), _) => {
                        let lo = match sc {
                            ScaleOf::HiddenOp | ScaleOf::One => nm,
                            ScaleOf::MlpNorm => g.n_ff as usize,
                            ScaleOf::AttnNorm => g.n_head_dim as usize,
                        };
                        if atom == 0 {
                            [&c.rho[lo.min(c.rho.len())..], c.point.as_slice()].concat()
                        } else {
                            [&c.rho[..lo.min(c.rho.len())], c.point.as_slice()].concat()
                        }
                    }
                    (DsKind::Tgt, _) => [&c.rho[..nv.min(c.rho.len())], c.point.as_slice()].concat(),
                    (DsKind::Dot { .. } | DsKind::Gain, _) => c.point.clone(),
                    (DsKind::Scatter | DsKind::HeadDu, 0) => [&c.rho[nm.min(c.rho.len())..], c.point.as_slice()].concat(),
                    (DsKind::Scatter | DsKind::HeadDu, _) => [&c.rho[..nm.min(c.rho.len())], c.point.as_slice()].concat(),
                };
                let f = fk(Fam::Ds, name.clone(), atom, layer);
                self.pts.insert(f.clone(), point);
                self.alloc_home(&f)?;
            }
        }
        Ok(())
    }

    fn step(&mut self, v: &mut V4Verifier, t: &mut Transcript, s: &Step, port: Option<&WireMaskedUnit>) -> Result<(), Refused> {
        let p = self.p;
        match s {
            Step::Unit(u) if u.fam == Fam::Port => {
                let w = port.ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: {} has no wire unit", u.name) })?;
                self.unit(v, t, u, w)
            }
            Step::Unit(u) => {
                let i = self.aux_names.iter().position(|n| *n == u.name).filter(|&i| i < p.aux_units.len());
                let i = i.ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: aux unit {} off the wire", u.name) })?;
                self.unit(v, t, u, &p.aux_units[i])
            }
            Step::Wds(w) => {
                let key = w.key().1;
                let i = self.wds_keys.iter().position(|k| *k == key).filter(|&i| i < p.wds_bwd.len());
                let i = i.ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: raised {key:?} off the wire") })?;
                self.wds(v, t, w, &p.wds_bwd[i])
            }
        }
    }

    /// The term `coef T(point)` of a shift or open target (`l`: the layer).
    fn target_term(&self, tg: &Target, point: &[E], coef: E, l: Option<u32>) -> Result<LinTerm<E>, Refused> {
        match (tg, l) {
            (Target::O6(name), _) => {
                let (offset, log) = self.slot6(name)?;
                Ok(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size: log, point: fit(point, log as usize), coef })
            }
            (Target::Col(c), Some(l)) => {
                let s = bwd_col_slot(&self.g, l, *c).map_err(err(V4Site::Shape))?;
                Ok(LinTerm { oracle: ORACLE_LAYER_MAIN, offset: s.offset, log_size: s.log_size, point: fit(point, s.log_size as usize), coef })
            }
            (Target::View(v), Some(l)) => {
                let s = bwd_col_slot(&self.g, l, BwdCol::View(*v)).map_err(err(V4Site::Shape))?;
                Ok(LinTerm { oracle: ORACLE_LAYER_MAIN, offset: s.offset, log_size: s.log_size, point: fit(point, s.log_size as usize), coef })
            }
            _ => no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: target {tg:?} has no term at layer {l:?}")),
        }
    }

    fn unit(&mut self, v: &mut V4Verifier, t: &mut Transcript, u: &USpec, w: &WireMaskedUnit) -> Result<(), Refused> {
        let at = |e: Refused| Refused { site: e.site, why: format!("{} {:?}: {}", u.name, u.layer, e.why) };
        let degs = u.degs();
        if w.round_polys.len() != degs.len() || w.round_polys.iter().zip(&degs).any(|(m, &d)| m.len() != d) {
            return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: {} {:?} round degrees", u.name, u.layer));
        }
        let finals = self.finals(w, u.nf, &u.name)?;
        v.challenge_ok().map_err(at)?;
        let k = u.k;
        let n = u.n();
        let part = |x: &[E]| -> Vec<E> {
            let b = fit(x, n);
            match u.span {
                Span::High(_) => b[n - k..].to_vec(),
                _ => b[..k].to_vec(),
            }
        };
        let port = u.fam == Fam::Port;
        let oracle = if port { ORACLE_LAYER_MAIN } else { ORACLE_BOUNDARY };
        let mut claim = E::zero();
        let mut anchors: Vec<(E, Vec<E>)> = Vec::new();
        let mut base: Vec<E> = Vec::new();
        let mut edges: Vec<(Home, E)> = Vec::new();
        let mut pad: Option<(Pad, E)> = None;
        match &u.start {
            Start::Inputs(ins) => {
                let mut taken: Vec<Got> = Vec::with_capacity(ins.len());
                for f in ins {
                    if self.dropped.as_ref() == Some(f) {
                        continue;
                    }
                    taken.push(self.take(f).map_err(at)?);
                }
                if taken.is_empty() {
                    return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {} has no input", u.name));
                }
                let alpha = if taken.len() > 1 {
                    challenges(&mut TView::new(t), BWD_BATCH_ALPHA, 1)[0]
                } else {
                    E::one()
                };
                let mut w = E::one();
                for got in taken {
                    claim += w * got.a;
                    if base.is_empty() {
                        base = fit(&got.point, n);
                    }
                    anchors.push((w, part(&got.point)));
                    edges.push((got.home, w * got.kappa));
                    w *= alpha;
                }
            }
            Start::Fresh(log) => {
                base = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                anchors.push((E::one(), part(&base)));
            }
            Start::FreshAvg { half, log } => {
                let rho: Vec<E> = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                base = vec![self.inv_2; *half as usize];
                base.extend(rho);
                anchors.push((E::one(), part(&base)));
            }
            Start::SplitIn { wire, pad: q, at: f } => {
                claim = self.wire(t, *wire)?;
                let Some(x) = self.pts.get(f) else {
                    return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {f:?} not verified"));
                };
                base = fit(x, n);
                anchors.push((E::one(), part(&base)));
                pad = Some((*q, E::one()));
            }
            Start::SplitFresh { wire, pad: q, log } => {
                base = challenges(&mut TView::new(t), DS_RHO, *log as usize);
                claim = self.wire(t, *wire)?;
                anchors.push((E::one(), part(&base)));
                self.rhos.insert(u.name.clone(), base.clone());
                pad = Some((*q, E::one()));
            }
            Start::SplitTwin { wire, pad: q, of } => {
                claim = -self.wire(t, *wire)?;
                let Some(x) = self.rhos.get(of) else {
                    return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {of} not verified"));
                };
                base = x.clone();
                anchors.push((E::one(), part(&base)));
                pad = Some((*q, -E::one()));
            }
        }
        if base.len() != n || (u.kern == Kern::Matmul && anchors.len() != 1) || (u.kern == Kern::Rope && self.rope.0.len() != 1 << k) || (u.row_mask && u.kern != Kern::Lin) {
            return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {} base of {} coordinates, {} inputs", u.name, base.len(), anchors.len()));
        }
        let (mult, m2) = match u.scale {
            UnitScale::One => (E::one(), E::zero()),
            UnitScale::Ce => (self.ce_mult, E::zero()),
            UnitScale::Pow2NegFinalRf => (self.inv_2k_final, E::zero()),
            UnitScale::NegInvDPow2NegFinalRf => (-self.inv_2k_final * self.inv_d_model, E::zero()),
            UnitScale::RfLayer(v) => {
                let Some(&m1) = self.inv_2k_layer.get(v as usize) else {
                    return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: no row-scale frac {v}"));
                };
                (m1, m1 * m1 * m1 * self.inv_d_model)
            }
            UnitScale::CScale => (self.c_scale, E::zero()),
            UnitScale::Pow2Ls => (self.pow2_ls, E::zero()),
        };
        let kern = u.kern;
        let row_eq: fn(&[E], &[E]) -> E = if u.row_mask { eq_row_masked } else { eq_mle };
        let anchor = |r: &[E]| anchors.iter().fold(E::zero(), |s, (w, a)| s + *w * row_eq(a, r));
        let rope = &self.rope;
        let rope_anchor = |r: &[E]| -> E {
            let er = eq_table(r);
            if er.len() != rope.0.len() || er.len() != rope.1.len() {
                return E::zero();
            }
            anchors.iter().fold(E::zero(), |s, (w, a)| {
                let ea = eq_table(a);
                let x = (0..er.len()).fold(E::zero(), |acc, y| acc + er[y] * (ea[y] * rope.0[y] + ea[y ^ 1] * rope.1[y]));
                s + *w * x
            })
        };
        let phi = |r: &[E], f: &[E]| -> E {
            match kern {
                Kern::Lin => mult * anchor(r) * f[0],
                Kern::Prod => mult * anchor(r) * (f[0] * f[1]),
                Kern::Matmul => mult * (f[0] * f[1]),
                Kern::Rms => anchor(r) * (mult * f[0] * f[1] - m2 * f[2] * f[3]),
                Kern::Cube => mult * anchor(r) * (f[0] * f[1] * f[2] * f[3]),
                Kern::PDiff => mult * anchor(r) * (f[0] * (f[1] - f[2])),
                Kern::Rope => mult * rope_anchor(r) * f[0],
                Kern::Dmul if anchors.len() == 2 => {
                    let a0 = anchors[0].0 * eq_mle(&anchors[0].1, r);
                    let a1 = anchors[1].0 * eq_mle(&anchors[1].1, r);
                    mult * (a0 * f[0] * f[2] + a1 * f[0] * f[1])
                }
                Kern::Dmul => mult * anchor(r) * (f[0] * (f[1] + f[2])),
                Kern::Legs => mult * anchor(r) * f.iter().fold(E::zero(), |s, x| s + *x),
                Kern::Gain => E::zero(),
            }
        };
        let (degs, ts) = ds_degs(k, kern.base(), u.nf);
        let unit = MaskedUnit { mu_t: Some(w.mu_t), rounds: &w.round_polys, finals: &finals };
        let out = ds_core(&mut TView::new(t), claim, &degs, &ts, &unit, phi).map_err(at)?;
        let Some(wgt) = ds_weight(out.eps, 0, k).filter(|x| !x.is_zero()) else {
            return no(V4Site::Input, format!("{NAME_CHAIN_SHAPE}: {} weight", u.name));
        };
        let cells: Vec<u64> = if port {
            let l = u.layer.ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: {} has no layer", u.name) })?;
            let rel = self.frame(l)?.alloc_rounds(k).map_err(err(V4Site::Input))?;
            let b1 = slot_base(LAYER_LOG_N);
            self.groups.entry(l).or_default().extend(rel.iter().map(|&c| TieGroup { offset: b1 + c, len: ROUND_FRAME, reads: 1 }));
            rel.iter().map(|&c| b1 + c).collect()
        } else {
            self.run.alloc_blocks(&degs)?
        };
        let mut terms = Vec::new();
        let mut kc = None;
        for (j, r) in out.point.iter().enumerate() {
            let mut b = mp::round_block_with(&mut kc, *r, degs[j], cells[j]).map_err(err(V4Site::Input))?;
            for x in b.iter_mut() {
                x.oracle = oracle;
            }
            terms.extend(b);
        }
        for (h, kappa) in edges {
            terms.push(self.home(h, wgt * kappa, oracle)?);
        }
        if let Some((q, sign)) = pad {
            let cell = self.pad_cell(q)?;
            terms.push(home_term(ORACLE_BOUNDARY, cell, wgt * sign)?);
        }
        for tg in &u.shifts {
            terms.push(self.target_term(tg, &base, -wgt, u.layer)?);
        }
        for tg in &u.neg {
            terms.push(self.target_term(tg, &base, wgt, u.layer)?);
        }
        if let Some(gs) = &u.gamma {
            let (offset, log) = self.slot5(gs)?;
            let coef = out.eps * anchor(&out.point) * finals[0];
            terms.push(LinTerm { oracle: ORACLE_MODEL, offset, log_size: log, point: fit(&out.point, log as usize), coef });
        }
        let lc = LinClaim { terms, value: out.sigma };
        if port {
            self.layer_claim(u.layer.unwrap_or(0), &lc, None).map_err(at)?;
        } else {
            push_lin(v, &lc).map_err(at)?;
        }
        for (atom, (&a, &kappa)) in finals.iter().zip(&out.kappas).enumerate() {
            let fpoint = u.fpoint(atom, &base, &out.point);
            let f = u.key(atom);
            if port {
                self.port_ledger(&f)?.owe(&f.1, ()).map_err(err(V4Site::Statement))?;
            } else {
                self.aux.owe(&f.1, ()).map_err(err(V4Site::Statement))?;
            }
            self.vals.insert(f.clone(), (a, kappa));
            self.pts.insert(f.clone(), fpoint);
            self.alloc_home(&f)?;
            if v.expects_gnf_a17() && u.name == crate::tv::b3_dlogits_a17::exact::GNF_B2_UNIT && atom == 0 {
                let Home::O6(home) = self.homes[&f] else {
                    return no(V4Site::Statement, "B.2 GNF final has no BR14 mask");
                };
                let claim = crate::tv::b3_dlogits_a17::exact::gnf_source_claim(&self.pts[&f], kappa, a, home)?;
                v.stage_gnf_a17(v.boundary_record().root, false, claim)?;
            }
        }
        Ok(())
    }

    fn layer_claim(&mut self, l: u32, lc: &LinClaim<E>, pending: Option<View>) -> Result<(), Refused> {
        let claim = layer_lin(lc).map_err(|e| Refused { site: e.site, why: format!("layer {l}: {}", e.why) })?;
        self.lclaims.push(LayerClaim { layer: l, claim, pending });
        Ok(())
    }

    fn wds(&mut self, v: &mut V4Verifier, t: &mut Transcript, w: &WSpec, x: &WireRaisedWds) -> Result<(), Refused> {
        let e = w.entry;
        let k = e.k;
        let ls = self.g.log_seq() as usize;
        let (off, log) = self.slot5(&w.w_slot)?;
        let (woff, wlog) = sub_slot(off, log, w.sub).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: {} head {:?}", w.w_slot, w.sub) })?;
        let Some(nb) = (wlog as usize).checked_sub(k) else {
            return no(V4Site::Shape, format!("{NAME_CHAIN_SHAPE}: {} k {k} > slot 2^{wlog}", e.site));
        };
        let (mu, input, point) = match &w.input {
            WIn::Final(f) if self.dropped.as_ref() == Some(f) => (E::zero(), Vec::new(), Vec::new()),
            WIn::Final(f) => {
                let got = self.take(f)?;
                (got.a, vec![self.home(got.home, got.kappa, ORACLE_BOUNDARY)?], got.point)
            }
            WIn::Pad(i, q) => {
                let a = self.wire(t, *i)?;
                let cell = self.pad_cell(*q)?;
                let src = self.gr.head_claims.iter().find_map(|c| match c {
                    HeadClaim::Bind { fin, pad } if pad == q => Some(fin.clone()),
                    _ => None,
                });
                let point = src.and_then(|f| self.pts.get(&f).cloned()).unwrap_or_default();
                (a, vec![home_term(ORACLE_BOUNDARY, cell, E::one())?], point)
            }
        };
        let p = fit(&point, nb + ls);
        let (rj, ri) = p.split_at(nb);
        let rj = rj.to_vec();
        let w_point = move |g: &[E]| -> Vec<E> { g.iter().chain(&rj).copied().collect() };
        let mut rounds = x.rounds.clone();
        if mutant(BwdMutant::DropWdsRaise) && rounds.last().is_some_and(|r| r.len() == 2) {
            if let Some(r) = rounds.last_mut() {
                r.push(E::zero());
            }
            self.waivers += 1;
        }
        let pf = MscRaisedProof { mu_t: x.mu_t, rounds, a: x.a };
        let out = msc_ds::verify_raised_ds_on(v, e.site, e.layer, e.head, (woff, wlog), &w_point, mu, &input, t, &pf)?;
        let f = w.key();
        self.pts.insert(f.clone(), [out.g.as_slice(), ri].concat());
        self.alloc_home(&f)
    }

    fn head_claims(&mut self, t: &mut Transcript, v: &mut V4Verifier) -> Result<(), Refused> {
        let nv = self.g.n_vocab as usize;
        let ls = self.g.log_seq() as usize;
        if self.p.head_direct.len() != self.gr.head_claims.len() {
            return no(V4Site::Shape, format!("{NAME_HEAD_DIRECT}: {} values", self.p.head_direct.len()));
        }
        for (i, c) in self.gr.head_claims.clone().iter().enumerate() {
            let at = |e: Refused| Refused { site: e.site, why: format!("head direct {i}: {}", e.why) };
            let hd = self.p.head_direct[i];
            let check = |a: E| -> Result<(), Refused> {
                if HEAD_FREE.contains(&i) || hd == a {
                    Ok(())
                } else {
                    no(V4Site::Input, format!("{NAME_HEAD_DIRECT}: index {i}"))
                }
            };
            let lc = match c {
                HeadClaim::Bind { fin, pad } => {
                    let a = self.wire(t, i)?;
                    let got = self.take(fin).map_err(at)?;
                    let cell = self.pad_cell(*pad)?;
                    let terms = vec![self.home(got.home, got.kappa, ORACLE_BOUNDARY)?, home_term(ORACLE_BOUNDARY, cell, -E::one())?];
                    LinClaim { terms, value: got.a - a }
                }
                HeadClaim::Open { fin, target } => {
                    let got = self.take(fin).map_err(at)?;
                    check(got.a)?;
                    match target {
                        Target::OneHot => {
                            let Home::O6(cell) = got.home else {
                                return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: head final {fin:?} off oracle 6"));
                            };
                            let o = onehot_mle(&self.tokens, nv, &fit(&got.point, nv + ls));
                            LinClaim { terms: home_halves(ORACLE_BOUNDARY, cell, got.kappa)?.to_vec(), value: got.a - o }
                        }
                        tg => {
                            let slot = self.target_term(tg, &got.point, E::one(), None)?;
                            LinClaim { terms: vec![slot, self.home(got.home, got.kappa, ORACLE_BOUNDARY)?], value: got.a }
                        }
                    }
                }
                HeadClaim::DiffSplit { fin, pad } => {
                    let got = self.take(fin).map_err(at)?;
                    check(got.a)?;
                    let a = self.wire(t, i + 1)?;
                    let cell = self.pad_cell(*pad)?;
                    let tgt = self.target_term(&Target::O6("tgt".into()), &got.point, E::one(), None)?;
                    let terms = vec![tgt, self.home(got.home, -got.kappa, ORACLE_BOUNDARY)?, home_term(ORACLE_BOUNDARY, cell, E::one())?];
                    LinClaim { terms, value: a - got.a }
                }
                HeadClaim::ProbsSplit { pad, at: f } => {
                    let a = self.wire(t, i)?;
                    let cell = self.pad_cell(*pad)?;
                    let point = self.pts.get(f).cloned().unwrap_or_default();
                    let probs = self.target_term(&Target::O6("ce_probs".into()), &point, E::one(), None)?;
                    LinClaim { terms: vec![probs, home_term(ORACLE_BOUNDARY, cell, E::one())?], value: a }
                }
            };
            push_lin(v, &lc).map_err(at)?;
        }
        Ok(())
    }

    /// The direct open of `f` on a target of layer `l`: on oracle 6 into
    /// `Lambda`, else into the layer's list.
    fn open(&mut self, v: &mut V4Verifier, f: &Fk, tg: &Target, l: u32) -> Result<(), Refused> {
        let got = self.take(f)?;
        match (tg, got.home) {
            (Target::O6(_), Home::O6(_)) => {
                let slot = self.target_term(tg, &got.point, E::one(), Some(l))?;
                let lc = LinClaim { terms: vec![slot, self.home(got.home, got.kappa, ORACLE_BOUNDARY)?], value: got.a };
                push_lin(v, &lc)
            }
            (Target::O6(_), _) => no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {f:?} home off oracle 6")),
            (_, Home::L(hl, _)) if hl == l => {
                let slot = self.target_term(tg, &got.point, E::one(), Some(l))?;
                let terms = vec![slot, self.home(got.home, got.kappa, ORACLE_LAYER_MAIN)?];
                self.layer_claim(l, &LinClaim { terms, value: got.a }, None)
            }
            _ => no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: {f:?} home off layer {l}")),
        }
    }

    fn finish_layer(&mut self, l: u32, want: usize) -> Result<(), Refused> {
        if mutant(BwdMutant::SkipWdsReceiver) {
            for key in msc_ds::wds_left().into_iter().filter(|k| k.layer == Some(l)) {
                self.waive(&(Fam::Wds, key))?;
            }
        }
        let ports = self.ports.get(&l).ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_SHAPE}: no layer {l}") })?;
        ports.finish().map_err(err(V4Site::Statement))?;
        self.run.ledger().finish_layer(Some(l))?;
        self.aux.finish_layer(Some(l)).map_err(err(V4Site::Statement))?;
        msc_ds::wds_finish_layer(Some(l))?;
        self.frame(l)?.check_ties().map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_LAYER_TIE}: {w}") })?;
        let mut reads: Vec<TieReads> = self
            .lclaims
            .iter()
            .filter(|c| c.layer == l)
            .map(|c| c.claim.terms.iter().filter(|x| x.oracle == ORACLE_LAYER_MAIN).map(|x| (x.offset, x.log_size)).collect())
            .collect();
        reads.extend(self.extra1.get(&l).cloned().unwrap_or_default());
        let slot = msc::layer_slot(LAYER_LOG_N).ok_or_else(|| Refused { site: V4Site::Shape, why: NAME_LAYER_TIE.into() })?;
        let groups = self.groups.get(&l).cloned().unwrap_or_default();
        if msc::check_tie_reads(slot, &groups, &reads).is_none() {
            return no(V4Site::Input, format!("{NAME_LAYER_TIE}: layer {l} CopyTie"));
        }
        self.open_list(l, want, slot, &groups)
    }

    /// Layer `l`'s list for its C2' opening: every claim (`want` from the
    /// graph), the groups they read as slot items, and the copy tie of that
    /// list alone.
    fn open_list(&mut self, l: u32, want: usize, slot: (u64, u64), groups: &[TieGroup]) -> Result<(), Refused> {
        let base = slot_base(LAYER_LOG_N);
        let skip = self.unopened.get(&l).cloned().unwrap_or_default();
        let mut items = Vec::with_capacity(groups.len());
        for g in groups {
            let cell = g.offset - base;
            let kind = match g.len {
                ROUND_FRAME => TieKind::Block32,
                4 if skip.contains(&cell) => continue,
                4 => TieKind::Scalar,
                n => return no(V4Site::Shape, format!("{NAME_LAYER_TIE}: layer {l} group of {n} cells")),
            };
            items.push(TieItem { kind, cell });
        }
        let claims: Vec<LinClaim<E>> = self.lclaims.iter().filter(|c| c.layer == l && c.pending.is_none()).map(|c| c.claim.clone()).collect();
        if claims.len() != want {
            return no(V4Site::Input, format!("{NAME_CHAIN_CLAIMS}: layer {l} opens {} claims, graph {want}", claims.len()));
        }
        let tied = msc::groups_from_items(slot, &items).and_then(|gs| msc::check_copy_tie(slot, &gs, &claims));
        if tied.is_none() {
            return no(V4Site::Input, format!("{NAME_LAYER_TIE}: layer {l} opened list"));
        }
        self.lists.insert(l, BwdLayerLin { claims, items, views: skip.len() });
        Ok(())
    }

    fn closure(mut self, v: &mut V4Verifier, finals_want: usize, lin0: usize, raised0: usize) -> Result<ChainOut, Refused> {
        if mutant(BwdMutant::SkipBind) {
            let left: Vec<Fk> = self.homes.keys().filter(|f| f.0 == Fam::Ds && !self.ds_taken.contains(*f)).cloned().collect();
            for f in &left {
                self.waive(f)?;
            }
        }
        if mutant(BwdMutant::SkipAuxReceiver) {
            for key in self.aux.left_keys() {
                self.waive(&(Fam::Aux, key))?;
            }
        }
        if mutant(BwdMutant::SkipWdsReceiver) {
            for key in msc_ds::wds_left() {
                self.waive(&(Fam::Wds, key))?;
            }
        }
        self.aux.finish().map_err(err(V4Site::Statement))?;
        msc_ds::wds_finish_bwd()?;
        let raised = msc_ds::claims();
        let mut extra: Vec<TieReads> =
            raised.iter().map(|c| c.terms.iter().filter(|x| x.oracle == ORACLE_BOUNDARY).map(|x| (x.offset, x.log_size)).collect()).collect();
        extra.extend(self.extra6.iter().cloned());
        self.run.finish_with(v, &extra)?;
        let lin = v.lambda().lin.len() - lin0;
        let o6_opens = self.gr.layers.iter().flat_map(|x| &x.2).filter(|(_, t)| matches!(t, Target::O6(_))).count();
        let want = self.run.schedule().len() + self.p.aux_units.len() + self.p.head_direct.len() + o6_opens;
        let n_raised = raised.len() - raised0;
        if lin != want || n_raised != self.p.wds_bwd.len() {
            return no(V4Site::Input, format!("{NAME_CHAIN_CLAIMS}: {lin} linear, {n_raised} raised; want {want}, {}", self.p.wds_bwd.len()));
        }
        let pending_views = self.lclaims.iter().filter(|c| c.pending.is_some()).count();
        let lists = std::mem::take(&mut self.lists);
        let o6_frame = Some(self.run.frames().clone());
        let o6_extra = std::mem::take(&mut self.extra6);
        let out = ChainOut { finals_bound: self.bound, finals_want, waivers: self.waivers, layer_claims: self.lclaims.len(), pending_views, lin, raised: n_raised, lists, o6_frame, o6_extra };
        #[cfg(any(test, feature = "test-support"))]
        LAYER_CLAIMS.with(|c| *c.borrow_mut() = std::mem::take(&mut self.lclaims));
        Ok(out)
    }
}

/// The `head_direct` a prover sends for `p`: each free index keeps its
/// scalar, every other index takes the value of its final (`None`: off the
/// contract).
pub fn head_direct_values(p: &M1BwdChainPayload) -> Option<Vec<E>> {
    let g = PeGeo::of_shape(p.shape).filter(|g| g.nano)?;
    let gr = Graph::new(&g, p.gains).ok()?;
    let ds: Vec<String> = ds_schedule(&g, p.gains).iter().map(|s| s.name()).collect();
    let aux: Vec<String> = aux_schedule(&g, p.gains).into_iter().map(|a| a.name).collect();
    let exec = schedule_ks_m1_exec_dims(&sched_dims_of(&g)).ok()?;
    let keys: Vec<FinalKey> = exec.iter().filter(|e| e.is_bwd).map(wds_key).collect();
    let value = |f: &Fk| -> Option<E> {
        match f.0 {
            Fam::Ds => p.ds_units.get(ds.iter().position(|n| *n == f.1.unit)?)?.finals.get(f.1.atom).copied(),
            Fam::Aux => p.aux_units.get(aux.iter().position(|n| *n == f.1.unit)?)?.finals.get(f.1.atom).copied(),
            Fam::Wds => p.wds_bwd.get(keys.iter().position(|k| *k == f.1)?).map(|w| w.a),
            Fam::Port => None,
        }
    };
    let mut out = p.head_direct.clone();
    for (i, c) in gr.head_claims.iter().enumerate() {
        if HEAD_FREE.contains(&i) {
            continue;
        }
        *out.get_mut(i)? = value(c.fin()?)?;
    }
    Some(out)
}

pub const NAME_HEAD_TIE: &str = "head_normed_fwd_tie";
/// `Lambda` claims of the head tie: its closing and the open of its final.
pub const HEAD_TIE_LIN: usize = 2;
/// The oracle-6 slot the head tie opens.
pub const HEAD_TIE_SLOT: &str = "normed_final";

/// Round degrees and mask rounds of the head tie: `Kern::Lin` over
/// `n_model + log S` variables, 1 final.
pub fn head_tie_degs(g: &PeGeo) -> (Vec<usize>, Vec<usize>) {
    ds_degs((g.n_model + g.log_seq()) as usize, Kern::Lin.base(), 1)
}

/// `head_normed_fwd_tie`: the masked `Lin` unit `sum_x eq(point, x) N(x) = c`
/// with `N` the oracle-6 `normed_final` slot, `(point, c)` the forward
/// unembed's activation claim. Its cells come after the chained section's on
/// the stashed oracle-6 frame; its closing (round blocks = `sigma`) and the
/// open of its final (`N(r) + kappa m = f`) go to `Lambda`. No clear single.
pub fn verify_head_normed_tie(v: &mut V4Verifier, t: &mut Transcript, w: &WireMaskedUnit, point: &[E], c: E) -> Result<(), Refused> {
    let at = |e: Refused| Refused { site: e.site, why: format!("{NAME_HEAD_TIE}: {}", e.why) };
    let Some(g) = PeGeo::of_shape(v.st.shape).filter(|g| g.nano) else {
        return no(V4Site::Shape, format!("{NAME_HEAD_TIE}: PE{:?}", v.st.shape));
    };
    let (degs, ts) = head_tie_degs(&g);
    let k = degs.len();
    if point.len() != k || w.round_polys.len() != k || w.round_polys.iter().zip(&degs).any(|(m, &d)| m.len() != d) || w.finals.len() != 1 {
        return no(V4Site::Shape, format!("{NAME_HEAD_TIE}: point of {} coordinates, {} rounds, {} finals", point.len(), w.round_polys.len(), w.finals.len()));
    }
    let (_, s, l) = v.st.shape;
    let Some(slot) = boundary_slot_table_opts(s, l, v.pe_opts_ex()).and_then(|tb| tb.into_iter().find(|x| x.name == HEAD_TIE_SLOT)) else {
        return no(V4Site::Shape, format!("{NAME_HEAD_TIE}: no oracle-6 slot {HEAD_TIE_SLOT}"));
    };
    if slot.log_size as usize != k {
        return no(V4Site::Shape, format!("{NAME_HEAD_TIE}: slot 2^{}, {k} variables", slot.log_size));
    }
    v.challenge_ok().map_err(at)?;
    let unit = MaskedUnit { mu_t: Some(w.mu_t), rounds: &w.round_polys, finals: &w.finals };
    let out = ds_core(&mut TView::new(t), c, &degs, &ts, &unit, |r, f| eq_mle(point, r) * f[0]).map_err(at)?;
    if ds_weight(out.eps, 0, k).filter(|x| !x.is_zero()).is_none() {
        return no(V4Site::Input, format!("{NAME_HEAD_TIE}: weight"));
    }
    let (cells, home) = v.bwd_o6_alloc(&degs).map_err(at)?;
    let mut terms = Vec::new();
    let mut kc = None;
    for (j, r) in out.point.iter().enumerate() {
        let mut b = mp::round_block_with(&mut kc, *r, degs[j], cells[j]).map_err(err(V4Site::Input))?;
        for x in b.iter_mut() {
            x.oracle = ORACLE_BOUNDARY;
        }
        terms.extend(b);
    }
    push_lin(v, &LinClaim { terms, value: out.sigma }).map_err(at)?;
    let open = LinTerm { oracle: ORACLE_BOUNDARY, offset: slot.offset, log_size: slot.log_size, point: out.point.clone(), coef: E::one() };
    let home = home_term(ORACLE_BOUNDARY, home, out.kappas[0])?;
    push_lin(v, &LinClaim { terms: vec![open, home], value: w.finals[0] }).map_err(at)?;
    match NANO_WGRADS.with(|s| s.borrow_mut().take()) {
        Some(NanoWgradPhase::LayersOpened { stage, openings }) => {
            let LayerSourceOpenings {
                mut subsets, mut gradient_end, head_h6, head_tail, interlayer_end,
                attention_numerator_end, layer_row_scale_end, mlp_up_end, dgrad_end, forward_operands,
            } = openings;
            let (head, head_end, head_norm_end, loss_end) = head_b3::on_tie(t, &out.point, out.kappas[0], w.finals[0], Some(&stage), head_h6, head_tail)?
                .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_NANO_WGRADS}: the head opening did not run") })?;
            subsets.push(head);
            let (end, _) = br14_wgrad_end_from_outputs(&stage.root, subsets)?;
            v.stage_br14_wgrad_end(end)?;
            let gradient_bridge = stage.gradient_bridge.is_some();
            if gradient_bridge {
                gradient_end.extend(head_end);
                v.stage_br14_gradient_bridge(stage.root, gradient_end)?;
            }
            if let Some(head_norms) = stage.gradient_bridge.as_ref().and_then(|b| b.payload.head_norms.as_ref()) {
                let claims = head_norm_end.into_iter().chain(interlayer_end).collect();
                v.stage_br14_backward_joins(stage.root, head_norms.joined.is_some(), claims)?;
            } else if !head_norm_end.is_empty() || !interlayer_end.is_empty() {
                return no(V4Site::Input, "unexpected Nano backward proof-end joins");
            }
            if stage.gradient_bridge.as_ref().and_then(|bridge| bridge.payload.attention_numerators()).is_some() {
                v.stage_br14_attention_numerators(stage.root, attention_numerator_end)?;
            } else if !attention_numerator_end.is_empty() {
                return no(V4Site::Input, "unexpected Nano attention numerator openings");
            }
            if let Some(bytes) = stage.gradient_bridge.as_ref().and_then(|bridge| bridge.payload.a17_scales()) {
                use crate::tv::b3_dlogits_a17::exact::{A17Proof, verify_exact_scales};
                let proof = A17Proof::decode(bytes)?;
                let claims = verify_exact_scales(v.st.shape, v.pe_opts_ex(), &stage.step_context, &stage.root, &proof)?;
                v.stage_br14_a17_scales(stage.root, claims)?;
                v.stage_br14_layer_row_scales(stage.root, layer_row_scale_end)?;
            } else if !layer_row_scale_end.is_empty() {
                return no(V4Site::Input, "unexpected Nano layer row scale openings");
            }
            if let Some(bytes) = stage.gradient_bridge.as_ref().and_then(|bridge| bridge.payload.gnf_a17()) {
                use crate::tv::b3_dlogits_a17::exact::{GnfA17Proof, verify_exact_gnf_scales};
                let proof = GnfA17Proof::decode(bytes)?;
                let claim = verify_exact_gnf_scales(v.st.shape, v.pe_opts_ex(), &stage.step_context, &stage.root, &proof)?;
                v.stage_gnf_a17(stage.root, true, claim)?;
            }
            let x0_proof = stage.gradient_bridge.as_ref().and_then(|bridge| bridge.payload.x0_frac());
            match (v.x0_frac_context(stage.step_context), x0_proof) {
                (Some(context), Some(bytes)) => {
                    let claim = crate::tv::x0_fraction::verify(&context, bytes)?;
                    v.stage_x0_frac(stage.root, claim)?;
                }
                (None, None) => {}
                _ => return no(V4Site::Input, "embedding fraction context and proof disagree"),
            }
            if stage.gradient_bridge.as_ref().and_then(|bridge| bridge.payload.up_values()).is_some() {
                v.stage_br14_mlp_up(stage.root, mlp_up_end)?;
            } else if !mlp_up_end.is_empty() {
                return no(V4Site::Input, "unexpected Nano MLP Up openings");
            }
            if stage.dgrad_context.is_some() {
                v.stage_b3_forward_operands(forward_operands)?;
            }
            v.stage_extended_backward_end(stage.root, loss_end, dgrad_end)?;
            NANO_WGRADS.with(|s| *s.borrow_mut() = Some(NanoWgradPhase::SourcesOpened { root: stage.root, gradient_bridge }));
        }
        None => {
            head_b3::on_tie(t, &out.point, out.kappas[0], w.finals[0], None, None, None)?;
        }
        Some(_) => return no(V4Site::TranscriptOrder, format!("{NAME_NANO_WGRADS}: the head opening is out of order")),
    }
    Ok(())
}

/// A format-8 section of `st` with empty layer entries, junk roots and
/// `O_end` wire, then the chained `tail`: no event before the backward
/// section reads a layer wire, and [`layer_claims`] reads no root.
pub fn stub_section(st: &V4Stmt, tail: &[u8], open: Option<(u32, &[u8])>) -> Vec<u8> {
    use zkml_verifier::wire;
    let empty = crate::fasr_next::cast_exact::LayerProof::<E> {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    };
    let mode7 = st.mode == crate::fasr_next::c2p_verify::verify::MODE_H1K3E;
    let mut w = Vec::new();
    wire::put_u32(&mut w, crate::skel::v4v::FORMAT_V4);
    wire::put_u64(&mut w, u64::from(st.layers()));
    w.extend_from_slice(&st.n_g().to_le_bytes());
    for l in 0..st.layers() {
        wire::put_u32(&mut w, l);
        wire::put_u32(&mut w, crate::skel::full::FULL_VERSION_C2P);
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, 0);
        crate::skel::put_layer_v4(&mut w, &empty);
        wire::put_len(&mut w, 0);
        w.extend_from_slice(&[0u8; 32]);
        if mode7 {
            w.extend_from_slice(&[0u8; 32]);
        }
        wire::put_len(&mut w, 0);
        let opening = open.filter(|o| o.0 == l).map_or(&[][..], |o| o.1);
        wire::put_len(&mut w, opening.len());
        w.extend_from_slice(opening);
    }
    w.extend_from_slice(&[5; 32]);
    w.extend_from_slice(&[6; 32]);
    if mode7 {
        w.extend_from_slice(&[7; 32]);
    }
    wire::put_u64(&mut w, 4);
    w.extend_from_slice(&[0xA5; 4]);
    wire::put_u64(&mut w, tail.len() as u64);
    w.extend_from_slice(tail);
    w
}

/// Each layer's backward list as the verifier derives it, for the prover's
/// layer openings: the same claims and items (the prover sorts its merged
/// list as `canonical_lin`). `t` is a transcript at the point of the
/// prover's right before the `tv/bwd_stmt` frame; the section is replayed
/// on it. Private weights only; it sets and clears this thread's `msc_ds`
/// arm, so no verifier may run on the thread meanwhile.
pub fn layer_claims(st: V4Stmt, t: &mut Transcript, p: &M1BwdChainPayload, tokens: Vec<u32>) -> Result<BTreeMap<u32, BwdLayerLin>, Refused> {
    let sec = stub_section(&st, &p.encode(), None);
    let mut v = V4Verifier::new(st, &sec, Doors::Record)?;
    if !v.chain() || v.rs_open() {
        return no(V4Site::Statement, format!("{NAME_CHAIN_SHAPE}: the replay needs a chained private-weights statement"));
    }
    let mut scratch = Transcript::new(b"tv.bwd.chain.replay");
    v.absorb_sb14(&mut scratch)?;
    v.absorb_mr14(&mut scratch)?;
    v.absorb_br14(&mut scratch)?;
    let root6 = absorb_root6(&v, &mut TView::new(&mut scratch))?;
    for l in 0..v.st.layers() {
        v.p2(l)?;
    }
    msc_ds::begin_opts(v.st.shape, v.pe_opts_ex())?;
    TView::new(t).absorb(BWD_STMT, &p.statement_bytes());
    let out = verify_chain(&mut v, t, root6, p, tokens);
    msc_ds::clear();
    Ok(out?.lists)
}

/// Stage B.3 `O_head_bwd` in the chained step (`--head-b3`, DEV, author:
/// Deepak Buddha): oracle 11 and its mask 12, roots framed on `t` right after
/// `tv/bwd_stmt`; at the head tie a head chain forked from `t` runs the 8
/// arms, 1 masked FT stack per leaf depth (blinded sums total 0, the `c_u`
/// sum opened at 0), the masked 0-round tie of the `HN0` mirror to oracle-6
/// `normed_final`, and the standalone C2' opening of `{11, 12}`.
pub mod head_b3 {
    use crate::tv::b3_ce_denom::CeDenomContext;
    use crate::tv::b3_hn1_bridge::{Hn1Context, Hn1Message, verify_hn1};
    use crate::tv::b3_hn2_bridge::{Hn2Layout, Hn2Proof, verify_hn2};
    use super::{home_term, H6HeadProducer, NanoBr14WgradSubset, NanoWgradStage, PendingHeadH6, Refused, Transcript, V4Site, E};
    use crate::fasr_next::b1_k17::GridSrc;
    use crate::fasr_next::block_rne_norm::NormCol;
    use crate::fasr_next::c2p_verify::gf::E as GfE;
    use crate::fasr_next::c2p_verify::verify::{
        verify_head_bwd_opening, Claim as VClaim, Commitment, LinClaim as VLin, LinTerm as VTerm, Regime, Statement, FIELD_GF3, HEAD_BWD_SHAPE,
        HEAD_LAYER_FIELD, HEAD_MASK_SHAPE, MODE_H1K3E, SETTLED,
    };
    use crate::fasr_next::field::ChallengeField;
    use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
    use crate::fasr_next::ft::masked::{FtmGeom, FtmLayer, FTM_GROUP_CELLS, FTM_LEVEL_CELLS, FTM_RC_UNIT_CELLS, FTM_ROUND_FRAME};
    use crate::fasr_next::ft_stack::masked::{ftm_c_sum_terms, ftm_frames, ftm_k, verify_ft_stack_masked, FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof};
    use crate::fasr_next::ft_stack::Public;
    use crate::fasr_next::msc::{LinClaim, LinTerm};
    use crate::fasr_next::nonneg_div::leaf::{put_e, Lookup, LuChal, Rd, TableSpec};
    use crate::fasr_next::tview::TView;
    use crate::tv::b3_floor_bridge::head_floor_source_claim;
    use crate::tv::b3_gemm_ver::B3GemmOut;
    use crate::tv::b3_scatter_bridge::{B3ScatterProof, verify_scatter};
    use crate::tv::b3_wgrad_schedule::{nano_head_wgrad_layout, nano_wgrad_operands};
    use crate::tv::head_bwd_oracle::{
        verify_head_bwd, HeadArm, HeadInput, HeadInputs, HeadMap, HeadOut, HeadShapes, HeadSlot, OHeadBwdLayout, OHeadBwdProof, HEAD_RB_FREE_BASE,
        HEAD_RC_BASE, HEAD_RF_BASE, HEAD_RS_BASE, HEAD_SLOT_BASE, NANO_DLOGITS_SCALE, ORACLE_HEAD_BWD,
    };
    use ark_ff::{One, Zero};
    use std::cell::RefCell;
    use std::sync::{Arc, Mutex};

    pub const NAME_HEAD_B3: &str = "b3 head section";
    pub const HEAD_B3_ROOTS: Tag = Tag::new(b"b3/head_roots");
    pub const HEAD_B3_LABEL: &[u8] = b"tv/b3/head";
    pub const HEAD_B3_MAGIC: u64 = u64::from_le_bytes(*b"B3HSECT1");
    /// The 4 cells of the tie's oracle-11 home: `R-S` cell 0.
    pub const HEAD_B3_TIE_HOME: u64 = HEAD_RS_BASE;
    /// The `H2` and `H3` grid exponent of `dlogits`.
    pub const HEAD_B3_G_DL: i64 = -55;
    /// Oracle-11 cells of the mask slot (`R-B`, `R-S`, `R-F`, `R-C`).
    pub const HEAD_B3_SLOT_CELLS: u64 = 1 << 19;
    pub const HEAD_B3_MIRROR: [HeadInput; 11] = [
        HeadInput::CeP,
        HeadInput::CeD,
        HeadInput::NormN(HeadArm::Hn0),
        HeadInput::CastW(HeadArm::H6),
        HeadInput::NormN(HeadArm::Hn1),
        HeadInput::NormN(HeadArm::Hn2),
        HeadInput::CastGrid(HeadArm::H6),
        HeadInput::NormEIn(HeadArm::Hn1),
        HeadInput::NormRnz(HeadArm::Hn1),
        HeadInput::NormEIn(HeadArm::Hn2),
        HeadInput::NormRnz(HeadArm::Hn2),
    ];
    const HEAD_B3_H6_OPEN: &str = "H6 input synthetic: the B3-L grad_x_0 tie to layer 0 O1 is not built";

    /// The legacy conditions this section leaves open, named on the verdict line.
    const HEAD_B3_NORMS_OPEN: &str = "HN1 and HN2 inputs synthetic: their upstream matmuls are not joined";
    pub const HEAD_B3_OPEN: [&str; 6] = [
        HEAD_B3_NORMS_OPEN,
        HEAD_B3_H6_OPEN,
        "ce_e (Patch 2C cell 0, row 255 loss-masked) is not bound to the forward exp table",
        "the H2, H3, H4, H6 cast outputs are not consumed by the B.2 chain",
        "witness and Range24 multiplicities from the host reference planner",
        "the HN0 frac F is on the head wire, not bound to the forward fracs",
    ];
    const MAX_STACKS: usize = 64;
    const MAX_VEC: usize = 1 << 16;

    fn refuse<T>(why: impl std::fmt::Display) -> Result<T, Refused> {
        Err(Refused { site: V4Site::Input, why: format!("{NAME_HEAD_B3}: {why}") })
    }

    /// The head section of 1 step proof (the `.b3h` file).
    #[derive(Clone, Debug, PartialEq)]
    pub struct HeadB3Wire {
        pub f: u32,
        pub roots: [[u8; 32]; 2],
        pub arms: OHeadBwdProof,
        pub stacks: Vec<FtmStackProof>,
        pub opening: Vec<u8>,
    }

    fn put_es(o: &mut Vec<u8>, v: &[E]) {
        o.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for x in v {
            put_e(o, x);
        }
    }

    fn get_es(r: &mut Rd<'_>) -> Option<Vec<E>> {
        let n = r.u32()? as usize;
        if n > MAX_VEC {
            return None;
        }
        r.es(n)
    }

    fn put_rounds(o: &mut Vec<u8>, mu_t: &E, rounds: &[Vec<E>], children: &[E]) {
        put_e(o, mu_t);
        o.extend_from_slice(&(rounds.len() as u32).to_le_bytes());
        for m in rounds {
            put_es(o, m);
        }
        for c in children {
            put_e(o, c);
        }
    }

    fn get_rounds<const N: usize>(r: &mut Rd<'_>) -> Option<(E, Vec<Vec<E>>, [E; N])> {
        let mu_t = r.e()?;
        let n = r.u32()? as usize;
        if n > 64 {
            return None;
        }
        let rounds = (0..n).map(|_| get_es(r)).collect::<Option<Vec<_>>>()?;
        let ch: [E; N] = r.es(N)?.try_into().ok()?;
        Some((mu_t, rounds, ch))
    }

    pub(crate) fn put_stack(o: &mut Vec<u8>, s: &FtmStackProof) {
        o.extend_from_slice(&(s.broots.len() as u32).to_le_bytes());
        for r in &s.broots {
            put_e(o, &r[0]);
            put_e(o, &r[1]);
        }
        put_rounds(o, &s.level_a.mu_t, &s.level_a.rounds, &s.level_a.children);
        put_rounds(o, &s.level_b.mu_t, &s.level_b.rounds, &s.level_b.children);
        o.extend_from_slice(&(s.layers.len() as u32).to_le_bytes());
        for l in &s.layers {
            put_rounds(o, &l.mu_t, &l.rounds, &l.children);
        }
    }

    fn get_level(r: &mut Rd<'_>) -> Option<FtmLevel> {
        get_rounds::<3>(r).map(|(mu_t, rounds, children)| FtmLevel { mu_t, rounds, children })
    }

    pub(crate) fn get_stack(r: &mut Rd<'_>) -> Option<FtmStackProof> {
        let nb = r.u32()? as usize;
        if nb > 1024 {
            return None;
        }
        let broots = (0..nb).map(|_| Some([r.e()?, r.e()?])).collect::<Option<Vec<_>>>()?;
        let level_a = get_level(r)?;
        let level_b = get_level(r)?;
        let nl = r.u32()? as usize;
        if nl > 32 {
            return None;
        }
        let layers = (0..nl)
            .map(|_| get_rounds::<4>(r).map(|(mu_t, rounds, children)| FtmLayer { mu_t, rounds, children }))
            .collect::<Option<Vec<_>>>()?;
        Some(FtmStackProof { broots, level_a, level_b, layers })
    }

    impl HeadB3Wire {
        pub fn encode(&self) -> Vec<u8> {
            let mut o = HEAD_B3_MAGIC.to_le_bytes().to_vec();
            o.extend_from_slice(&self.f.to_le_bytes());
            o.extend_from_slice(&self.roots[0]);
            o.extend_from_slice(&self.roots[1]);
            let a = self.arms.encode();
            o.extend_from_slice(&(a.len() as u64).to_le_bytes());
            o.extend(a);
            o.extend_from_slice(&(self.stacks.len() as u32).to_le_bytes());
            for s in &self.stacks {
                put_stack(&mut o, s);
            }
            o.extend_from_slice(&(self.opening.len() as u64).to_le_bytes());
            o.extend_from_slice(&self.opening);
            o
        }

        pub fn decode(b: &[u8]) -> Result<Self, String> {
            let bad = || format!("{NAME_HEAD_B3}: undecodable section wire");
            let mut r = Rd::new(b);
            if r.u64().ok_or_else(bad)? != HEAD_B3_MAGIC {
                return Err(bad());
            }
            let f = r.u32().ok_or_else(bad)?;
            let mut roots = [[0u8; 32]; 2];
            for x in &mut roots {
                x.copy_from_slice(r.take(32).ok_or_else(bad)?);
            }
            let na = usize::try_from(r.u64().ok_or_else(bad)?).map_err(|_| bad())?;
            let arms = OHeadBwdProof::decode(r.take(na).ok_or_else(bad)?).map_err(|e| e.why)?;
            let ns = r.u32().ok_or_else(bad)? as usize;
            if ns > MAX_STACKS {
                return Err(bad());
            }
            let stacks = (0..ns).map(|_| get_stack(&mut r)).collect::<Option<Vec<_>>>().ok_or_else(bad)?;
            let no = usize::try_from(r.u64().ok_or_else(bad)?).map_err(|_| bad())?;
            let opening = r.take(no).ok_or_else(bad)?.to_vec();
            if !r.done() {
                return Err(bad());
            }
            Ok(HeadB3Wire { f, roots, arms, stacks, opening })
        }
    }

    /// `targets[s] = tokens[s + 1]`, row 255 loss-masked to target 0.
    pub fn head_b3_targets(tokens: &[u32]) -> Result<Vec<u32>, String> {
        if tokens.len() != 256 {
            return Err(format!("{NAME_HEAD_B3}: {} tokens, 256 owed", tokens.len()));
        }
        Ok((0..256).map(|s| if s == 255 { 0 } else { tokens[s + 1] }).collect())
    }

    /// The Llama Nano 8M head layout at `HN0` frac `f` on public `targets`.
    pub fn head_b3_layout(f: u32, targets: Vec<u32>) -> Result<OHeadBwdLayout, String> {
        let map = HeadMap::with_mirror(HeadShapes::nano(f)?, &HEAD_B3_MIRROR)?;
        let m = |i: HeadInput| map.input_spec(i).ok_or_else(|| format!("{NAME_HEAD_B3}: no mirror {i:?}"));
        let ce_p = m(HeadInput::CeP)?;
        let x_op = map.spec(HeadSlot::Norm(HeadArm::Hn0, NormCol::Q)).ok_or_else(|| format!("{NAME_HEAD_B3}: no x_op_final"))?;
        let ce_e = map.input_spec(HeadInput::CeE).or_else(|| map.spec(HeadSlot::Patch2C(0))).ok_or_else(|| format!("{NAME_HEAD_B3}: no ce_e"))?;
        let s = map.shapes;
        let inputs = HeadInputs {
            ce_e,
            ce_p,
            ce_d: m(HeadInput::CeD)?,
            cast_w: [ce_p, ce_p, x_op, m(HeadInput::CastW(HeadArm::H6))?],
            cast_grid: [
                GridSrc::Const(HEAD_B3_G_DL),
                GridSrc::Const(HEAD_B3_G_DL),
                GridSrc::Const(s.h4_grid()),
                GridSrc::Atom(m(HeadInput::CastGrid(HeadArm::H6))?, 0),
            ],
            norm_n: [m(HeadInput::NormN(HeadArm::Hn1))?, m(HeadInput::NormN(HeadArm::Hn2))?, m(HeadInput::NormN(HeadArm::Hn0))?],
            norm_e_in: [Some((m(HeadInput::NormEIn(HeadArm::Hn1))?, -3)), Some((m(HeadInput::NormEIn(HeadArm::Hn2))?, -3)), None],
            norm_rnz: [Some(m(HeadInput::NormRnz(HeadArm::Hn1))?), Some(m(HeadInput::NormRnz(HeadArm::Hn2))?), None],
            targets: Arc::new(targets),
            dlogits_scale: NANO_DLOGITS_SCALE,
        };
        OHeadBwdLayout::new(map, inputs)
    }

    /// 1 masked FT stack: the lookups of `2^depth` rows, then the tables.
    #[derive(Clone, Debug)]
    pub struct HeadStack {
        pub depth: usize,
        pub lookups: Vec<Lookup>,
        pub tables: Vec<TableSpec>,
        pub geom: FtmGeom,
    }

    impl HeadStack {
        pub fn n_trees(&self) -> usize {
            self.lookups.len() + self.tables.len()
        }

        pub fn k(&self) -> usize {
            ftm_k(self.n_trees())
        }

        /// Tree `u` at the leaf point (`None` past the last tree).
        pub fn leaf(&self, lu: &LuChal, u: usize, z: &[E]) -> Result<FtmLeaf, String> {
            match self.lookups.get(u) {
                Some(l) => l.ftm_leaf(lu, z),
                None => self.tables.get(u - self.lookups.len()).ok_or_else(|| format!("tree {u}"))?.ftm_leaf(lu, z),
            }
        }
    }

    /// The stacks of `lay` by ascending depth, their `R-B`, `R-F`, `R-C`
    /// frames packed in order from the free mask cells of oracle 11.
    pub fn head_b3_stacks(lay: &OHeadBwdLayout) -> Result<Vec<HeadStack>, String> {
        let lookups = lay.lookups()?;
        let tables = lay.checked_tables()?;
        let mut depths: Vec<usize> = lookups.iter().map(|l| l.k).chain(tables.iter().map(|t| t.log_rows())).collect();
        depths.sort_unstable();
        depths.dedup();
        let (mut rb, mut rf, mut rc) = (HEAD_RB_FREE_BASE, HEAD_RF_BASE, HEAD_RC_BASE);
        let mut out = Vec::with_capacity(depths.len());
        for depth in depths {
            let ls: Vec<Lookup> = lookups.iter().filter(|l| l.k == depth).cloned().collect();
            let ts: Vec<TableSpec> = tables.iter().filter(|t| t.log_rows() == depth).cloned().collect();
            let k = ftm_k(ls.len() + ts.len());
            let align = (1u64 << k).max(FTM_GROUP_CELLS);
            rc = rc.div_ceil(align) * align;
            let geom = FtmGeom::single(ORACLE_HEAD_BWD, rb, rf, rc);
            let frames = ftm_frames(k, depth);
            geom.check(frames, (0, 2 + depth as u64), Some(k)).map_err(|r| format!("{NAME_HEAD_B3}: {}: {}", r.name, r.why))?;
            rb += FTM_ROUND_FRAME * frames;
            rf += FTM_LEVEL_CELLS * (2 + depth as u64);
            rc += FTM_RC_UNIT_CELLS * (1u64 << k) + 2 * FTM_GROUP_CELLS;
            out.push(HeadStack { depth, lookups: ls, tables: ts, geom });
        }
        if rb > HEAD_RS_BASE || rf > HEAD_RC_BASE || rc > HEAD_SLOT_BASE + HEAD_B3_SLOT_CELLS {
            return Err(format!("{NAME_HEAD_B3}: FT masks past their regions (R-B {rb}, R-F {rf}, R-C {rc})"));
        }
        Ok(out)
    }

    /// `M(r') + 2^F kappa m11 = 2^F f`: the `HN0` mirror `M = 2^F N`
    /// (element `c 256 + s`, so `r'` swaps the halves of `r`) against the
    /// oracle-6 open `N(r) + kappa m6 = f`, with `m11 = m6`.
    pub fn head_b3_tie(lay: &OHeadBwdLayout, f: u32, r6: &[E], kappa: E, fin: E) -> Result<LinClaim<E>, String> {
        let mirror = lay.inputs.norm_n[2];
        if mirror.oracle != ORACLE_HEAD_BWD || mirror.log_size != 16 || r6.len() != 16 || f >= 64 {
            return Err(format!("{NAME_HEAD_B3}: tie of a 2^{} mirror at a {}-point, F {f}", mirror.log_size, r6.len()));
        }
        let rp: Vec<E> = r6[8..].iter().chain(&r6[..8]).copied().collect();
        let s = E::from(1u64 << f);
        let home = home_term(ORACLE_HEAD_BWD, HEAD_B3_TIE_HOME, s * kappa).map_err(|r| r.why)?;
        let open = LinTerm { oracle: ORACLE_HEAD_BWD, offset: mirror.offset, log_size: 16, point: rp, coef: E::one() };
        Ok(LinClaim { terms: vec![open, home], value: s * fin }.canonical())
    }

    /// The opening's linear claims, in order: the arm closings, every
    /// stack's claims, the `c_u` sum at 0, the tie.
    pub fn head_b3_claims(out: &HeadOut, stacks: &[HeadStack], souts: &[FtmStackOut], tie: LinClaim<E>) -> Vec<LinClaim<E>> {
        let mut v: Vec<LinClaim<E>> = out.claims().into_iter().map(|(_, c)| c.canonical()).collect();
        for so in souts {
            v.extend(so.claims.iter().cloned());
        }
        let csum: Vec<LinTerm<E>> = stacks.iter().flat_map(|s| ftm_c_sum_terms(&s.geom, s.n_trees())).collect();
        v.push(LinClaim { terms: csum, value: E::zero() }.canonical());
        v.push(tie);
        v
    }

    /// The four H3/H4 operand claims of the one Nano head wgrad.
    pub fn head_b3_wgrad_claims(lay: &OHeadBwdLayout, output: &B3GemmOut) -> Result<Vec<LinClaim<E>>, Refused> {
        let schedule = nano_wgrad_operands()?;
        let mut claims = Vec::with_capacity(4);
        for read in &schedule[..2] {
            claims.extend(read.check_head_claims(lay, output)?);
        }
        Ok(claims)
    }

    /// The head chain, forked from `t` at the head tie.
    pub fn head_b3_chain(t: &Transcript) -> Blake3Chain {
        Blake3Chain::new(HEAD_B3_LABEL, MODE_H1K3E, FIELD_GF3, &t.digest())
    }

    /// `F` and the roots of `{11, 12}` on `t`, right after `tv/bwd_stmt`.
    pub fn absorb_roots(t: &mut Transcript, f: u32, roots: &[[u8; 32]; 2]) {
        let mut b = f.to_le_bytes().to_vec();
        b.extend_from_slice(&roots[0]);
        b.extend_from_slice(&roots[1]);
        TView::new(t).absorb(HEAD_B3_ROOTS, &b);
    }

    fn gf(x: E) -> Result<GfE, Refused> {
        let mut b = vec![0u8; 8 * E::DEGREE];
        x.write_le(&mut b);
        GfE::from_bytes(&b).map_or_else(|| refuse("a claim value off GF(p^3)"), Ok)
    }

    /// A head claim in the C2' verifier's type.
    pub fn head_b3_gf(c: &LinClaim<E>) -> Result<VLin, Refused> {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(VTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        Ok(VLin { terms, value: gf(c.value)? })
    }

    /// The statement and commitments of the head opening.
    pub fn head_b3_c2p(roots: &[[u8; 32]; 2]) -> (Statement, Vec<Commitment>) {
        let shapes = vec![HEAD_BWD_SHAPE, HEAD_MASK_SHAPE];
        let cs = shapes
            .iter()
            .zip(roots)
            .map(|(s, r)| Commitment { root: *r, log_n: s.log_n, log_m: s.log_m, layer: HEAD_LAYER_FIELD, oracle: s.oracle, mode: MODE_H1K3E })
            .collect();
        (Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer: HEAD_LAYER_FIELD, mode: MODE_H1K3E, shapes }, cs)
    }

    /// What the head section proved, for the verdict line.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct HeadB3Summary {
        pub f: u32,
        pub arms: usize,
        pub stacks: usize,
        pub trees: usize,
        pub claims: usize,
        pub terms: usize,
        pub checked: usize,
        pub opening_bytes: usize,
        pub h6_handoff_checked: bool,
        pub head_norms_checked: bool,
        pub masked_row_checked: bool,
        pub backward_joins_checked: bool,
    }

    impl HeadB3Summary {
        pub fn line(&self) -> String {
            let open: Vec<_> = HEAD_B3_OPEN.iter().copied()
                .filter(|&condition| !self.h6_handoff_checked || condition != HEAD_B3_H6_OPEN)
                .filter(|&condition| !self.head_norms_checked || condition != HEAD_B3_NORMS_OPEN)
                .collect();
            format!(
                "[HEAD-B3] DEV-CONTRACT B3-H: O_head_bwd {}/8 arms (Div H2 H3 H4 H6 HN1 HN2 HN0) verified at F {}, {} masked FT stacks \
                 ({} trees) blinded sums total 0, O6 <-> O11 normed_final tie (0 rounds), C2' opening {{11, 12}} of {} claims \
                 ({} terms, {} B) verified, {} checks; conditions open ({}): {}",
                self.arms,
                self.f,
                self.stacks,
                self.trees,
                self.claims,
                self.terms,
                self.opening_bytes,
                self.checked,
                open.len(),
                open.join("; ")
            )
        }
    }

    struct Staged {
        wire: HeadB3Wire,
        targets: Option<Vec<u32>>,
    }

    static STAGED: Mutex<Option<Staged>> = Mutex::new(None);
    static DONE: Mutex<Option<HeadB3Summary>> = Mutex::new(None);

    fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Verifier: stage the head section of the file under verification.
    pub fn stage(bytes: &[u8]) -> Result<(), String> {
        let wire = HeadB3Wire::decode(bytes)?;
        *lock(&STAGED) = Some(Staged { wire, targets: None });
        *lock(&DONE) = None;
        Ok(())
    }

    pub fn clear() {
        *lock(&STAGED) = None;
        *lock(&DONE) = None;
    }

    /// The summary of the verified head section.
    pub fn summary() -> Option<HeadB3Summary> {
        lock(&DONE).clone()
    }

    /// At the start of the chained section: the staged roots on `t`.
    pub(super) fn on_chain(t: &mut Transcript, tokens: &[u32], mant: i128) -> Result<(), Refused> {
        let mut g = lock(&STAGED);
        let Some(st) = g.as_mut() else { return Ok(()) };
        if st.targets.is_some() {
            return refuse("a second chained section");
        }
        if mant != NANO_DLOGITS_SCALE {
            return refuse(format!("cs.mant {mant}, the head layout owes {NANO_DLOGITS_SCALE}"));
        }
        st.targets = Some(head_b3_targets(tokens).or_else(refuse)?);
        absorb_roots(t, st.wire.f, &st.wire.roots);
        Ok(())
    }

    /// The same canonical layout and commitment pair that the head opening will use.
    pub(super) fn staged_h6_producer() -> Result<H6HeadProducer, Refused> {
        let g = lock(&STAGED);
        let Some(st) = g.as_ref() else { return refuse("layer 0 to H6 requires the head section") };
        let Some(targets) = st.targets.as_ref() else { return refuse("layer 0 to H6 before the head roots") };
        let layout = head_b3_layout(st.wire.f, targets.clone()).or_else(refuse)?;
        Ok(H6HeadProducer { layout, roots: st.wire.roots })
    }

    /// At the head tie `N(r) + kappa m6 = f`: the whole head section.
    pub(super) fn on_tie(
        t: &Transcript, r6: &[E], kappa: E, fin: E, stage: Option<&NanoWgradStage>,
        h6: Option<PendingHeadH6>,
        head_tail: Option<PendingHeadH6>,
    ) -> Result<Option<(NanoBr14WgradSubset, Vec<LinClaim<E>>, Vec<LinClaim<E>>, Vec<LinClaim<E>>)>, Refused> {
        let Some(st) = lock(&STAGED).take() else { return Ok(None) };
        let Some(targets) = st.targets else { return refuse("the head tie before the chained section") };
        let lay = head_b3_layout(st.wire.f, targets).or_else(refuse)?;
        let subset = if let Some(stage) = stage {
            let layout = nano_head_wgrad_layout(&lay)?;
            Some(stage.verify_scope(None, &st.wire.roots, vec![layout])?)
        } else {
            None
        };
        let mut gradient_source = Vec::new();
        let mut gradient_end = Vec::new();
        let mut head_norm_end = Vec::new();
        let mut loss_end = Vec::new();
        let h6_handoff_checked = h6.is_some();
        if h6_handoff_checked != stage.is_some_and(|stage| stage.gradient_bridge.is_some()) {
            return refuse("layer 0 to H6 opening inventory differs from the gradient bridge");
        }
        if let Some(stage) = stage {
            if let Some(bridge) = &stage.gradient_bridge {
                let floor = stage.floor_opening(None, &st.wire.roots)?
                    .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_HEAD_B3}: missing floor opening") })?;
                gradient_source.push(head_floor_source_claim(&lay, &floor.point, floor.lambda, floor.value)?);
                gradient_end.push(floor.end_claim()?);

                let proof = B3ScatterProof::decode(&bridge.payload.scatter)
                    .or_else(|e| refuse(format!("embedding scatter proof format: {e:?}")))?;
                let scatter = verify_scatter(&stage.step_context, &stage.root, &st.wire.roots, &bridge.tokens, &lay, &proof)?;
                gradient_source.extend(scatter.head);
                gradient_end.extend(scatter.end);
            }
        }
        if let Some(h6) = h6 {
            if h6.roots != st.wire.roots {
                return refuse("layer 0 to H6 claims name different head roots");
            }
            gradient_source.extend(h6.claims);
        }
        let mut backward_joins_checked = false;
        let mut masked_row_checked = false;
        if let Some(stage) = stage
            && let Some(bridge) = &stage.gradient_bridge
            && let Some(messages) = &bridge.payload.head_norms
        {
            let Some((mr14, w_unemb_frac)) = stage.head_model else {
                return refuse("missing pinned HN1 model root and unembedding fraction");
            };
            let ctx = Hn1Context {
                step: stage.step_context, br14: stage.root, mr14, head_roots: st.wire.roots, w_unemb_frac,
            };
            let message = Hn1Message::decode(&messages.hn1).or_else(|e| refuse(format!("HN1 message: {e:?}")))?;
            let claims = verify_hn1(&lay, &ctx, &message)?;
            gradient_source.extend(claims.head);
            head_norm_end.push(claims.model);
            let Some((f, rf_frac, rf)) = stage.hn2_source else {
                return refuse("missing certified HN2 forward operands");
            };
            let hn2_layout = Hn2Layout::new(&lay, f, rf_frac, rf)?;
            let hn2 = Hn2Proof::decode(&messages.hn2).ok_or_else(|| {
                Refused { site: V4Site::Shape, why: format!("{NAME_HEAD_B3}: invalid HN2 proof framing") }
            })?;
            let claims = verify_hn2(&hn2_layout, &stage.step_context, &st.wire.roots, &stage.root, &hn2)?;
            gradient_source.extend(claims.head);
            head_norm_end.push(claims.end);
            if let Some(joined) = &messages.joined {
                let tail = head_tail.ok_or_else(|| Refused {
                    site: V4Site::Input, why: format!("{NAME_HEAD_B3}: missing layer-7 consumption openings"),
                })?;
                if tail.roots != st.wire.roots {
                    return refuse("layer-7 consumption uses different head roots");
                }
                gradient_source.extend(tail.claims);
                let ce = CeDenomContext { step: stage.step_context, br14: stage.root, head_roots: st.wire.roots };
                let claims = ce.claims(&lay, joined.ce_denom)?;
                gradient_source.push(claims.head);
                if joined.forward_operands.as_ref().is_some_and(|op| op.legacy_frac.is_none()) {
                    gradient_source.push(ce.masked_row(&lay)?);
                    masked_row_checked = true;
                }
                head_norm_end.push(claims.end);
                if let Some(bytes) = &joined.loss_numerators {
                    use crate::tv::b3_ce_numerators::{CeJoinContext, scope::{CeWire, stage as stage_ce}};
                    let frac = f.checked_add(w_unemb_frac).ok_or_else(|| Refused {
                        site: V4Site::Shape, why: "Nano loss logit fraction overflow".into(),
                    })?;
                    let wire = CeWire::decode(bytes).ok_or_else(|| Refused {
                        site: V4Site::Shape, why: "invalid Nano loss numerator section".into(),
                    })?;
                    let ctx = CeJoinContext { step: stage.step_context, br14: stage.root, head_roots: st.wire.roots, ce_roots: wire.roots };
                    let [prob, denom, num] = stage_ce(wire, ctx, frac, &lay).or_else(refuse)?;
                    gradient_source.push(num);
                    loss_end.extend([prob, denom]);
                }
                backward_joins_checked = true;
            }
        }
        let gemm = subset.as_ref().and_then(|s| s.indexed_outputs().next().map(|(_, g)| g));
        let mut sum = verify_section(t, &st.wire, &lay, r6, kappa, fin, gemm, gradient_source)?;
        sum.h6_handoff_checked = h6_handoff_checked;
        sum.head_norms_checked = head_norm_end.len() >= 2;
        sum.backward_joins_checked = backward_joins_checked;
        sum.masked_row_checked = masked_row_checked;
        *lock(&DONE) = Some(sum);
        Ok(subset.map(|g| (g, gradient_end, head_norm_end, loss_end)))
    }

    fn verify_section(
        t: &Transcript,
        w: &HeadB3Wire,
        lay: &OHeadBwdLayout,
        r6: &[E],
        kappa: E,
        fin: E,
        wgrad: Option<&B3GemmOut>,
        gradient_source: Vec<LinClaim<E>>,
    ) -> Result<HeadB3Summary, Refused> {
        let stacks = head_b3_stacks(lay).or_else(refuse)?;
        if w.stacks.len() != stacks.len() {
            return refuse(format!("{} FT stacks on the wire, the layout owes {}", w.stacks.len(), stacks.len()));
        }
        let mut hc = head_b3_chain(t);
        let out = verify_head_bwd(&mut hc, lay, &w.arms)?;
        let mut souts = Vec::with_capacity(stacks.len());
        let (mut blinded, mut checked) = (E::zero(), out.scoped);
        for (s, pr) in stacks.iter().zip(&w.stacks) {
            let bad: RefCell<Option<String>> = RefCell::new(None);
            let leaf = |u: usize, z: &[E]| {
                s.leaf(&out.lu, u, z).unwrap_or_else(|e| {
                    bad.borrow_mut().get_or_insert(e);
                    FtmLeaf { public: Public::Num(E::zero()), private_const: E::zero(), private_terms: Vec::new() }
                })
            };
            let so = verify_ft_stack_masked(s.n_trees(), s.depth, &s.geom, pr, &leaf, &mut hc)
                .map_err(|r| Refused { site: V4Site::Input, why: format!("{NAME_HEAD_B3}: FT stack depth {}: {}: {}", s.depth, r.name, r.why) })?;
            let leaf_err = bad.borrow_mut().take();
            if let Some(e) = leaf_err {
                return refuse(format!("FT stack depth {} leaf: {e}", s.depth));
            }
            blinded += so.blinded_sum;
            checked += so.checked;
            souts.push(so);
        }
        if !blinded.is_zero() {
            return refuse("LogUp: the blinded sums of the FT stacks do not total 0");
        }
        let tie = head_b3_tie(lay, w.f, r6, kappa, fin).or_else(refuse)?;
        let mut claims = head_b3_claims(&out, &stacks, &souts, tie);
        if let Some(gemm) = wgrad {
            claims.extend(head_b3_wgrad_claims(lay, gemm)?);
        }
        claims.extend(gradient_source);
        let vlin = claims.iter().map(head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        let (st, cs) = head_b3_c2p(&w.roots);
        let none: Vec<Vec<VClaim>> = vec![Vec::new(), Vec::new()];
        verify_head_bwd_opening(&mut hc, &st, &SETTLED, &cs, &none, &vlin, &[(ORACLE_HEAD_BWD, w.roots[0])], &w.opening)
            .map_err(|e| Refused { site: V4Site::Input, why: format!("{NAME_HEAD_B3}: C2' opening {{11, 12}}: {e:?}") })?;
        Ok(HeadB3Summary {
            f: w.f,
            arms: out.args.len(),
            stacks: stacks.len(),
            trees: stacks.iter().map(HeadStack::n_trees).sum(),
            claims: claims.len(),
            terms: claims.iter().map(|c| c.terms.len()).sum(),
            checked: checked + claims.len(),
            opening_bytes: w.opening.len(),
            h6_handoff_checked: false,
            head_norms_checked: false,
            masked_row_checked: false,
            backward_joins_checked: false,
        })
    }
}

/// Stage B.3 Layer backward of the 8 layers in the chained step
/// (`--b3-layers`, DEV, author: Deepak Buddha): per layer `l`, the roots of
/// O1 `(26, 6)`, the FT-mask oracle 3 `(20, 3)` and the mask 4 at layer field
/// `0x0100 + l`, framed on `t` right after the head roots; a layer chain
/// forked there runs the 41 arms, the O2 root and the 26 masked `m_0` reads
/// (`verify_layer_bwd_at` at a drawn `rho2`), 1 masked LogUp FT stack per
/// leaf depth and the LogUp* stacks of `LayerCastYStar` (the blinded sums of
/// each group total 0, the `c_u` sum of each group opened at 0) and the C2'
/// opening of `{1, 2, 3, 4}`.
pub mod layers_b3 {
    use crate::tv::b3_head_tail::{HEAD_TAIL_LAYER, HeadTailContext, head_tail_claims};
    use crate::tv::b3_interlayer_handoff::{
        INTERLAYER_VALUES, LINKS, LinkPart, LinkSide, link_claims, link_opening, link_value_index,
    };
    use super::PendingHeadH6;
    use super::{head_b3, H6HeadProducer, LayerSourceOpenings, NanoBr14WgradSubset, NanoWgradStage, Refused, Transcript, V4Site, E};
    use crate::fasr_next::c2p_verify::verify::{
        run_layer_lin, Claim as VClaim, Commitment, Regime, Shape as VShape, Statement, FIELD_GF3, MODE_H1K3E, ORACLE_MASK, SETTLED,
    };
    use crate::fasr_next::fs::{challenges, Blake3Chain, FsChain, Tag};
    use crate::fasr_next::ft::masked::{FtmGeom, FTM_GROUP_CELLS, FTM_LEVEL_CELLS, FTM_RC_UNIT_CELLS, FTM_ROUND_FRAME};
    use crate::fasr_next::ft_stack::masked::{
        coalesce, ftm_c_sum_terms, ftm_frames, ftm_k, verify_ft_stack_masked, FtmLeaf, FtmStackOut, FtmStackProof,
    };
    use crate::fasr_next::ft_stack::Public;
    use crate::fasr_next::msc::{check_forms_in, LinClaim, LinTerm, OpeningKind, N_BOUND_LAYER};
    use crate::fasr_next::nonneg_div::leaf::{Lookup, Rd, TableSpec, encode_zc, read_zc};
    use crate::fasr_next::tview::TView;
    use crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO;
    use crate::tv::b3_floor_bridge::layer_floor_source_claim;
    use crate::tv::b3_gemm_ver::nano_wgrad_scope_rows;
    use crate::tv::b3_wgrad_schedule::{nano_layer_wgrad_layouts, nano_layer_wgrad_slots, WgradOperandSide};
    use crate::tv::b3_softmax_vjp::SoftmaxVjp;
    use crate::tv::b3_rope_vjp::{RopeTables, RopeVjp};
    use crate::tv::deg5_zc::{AtomSpec, ZcProof};
    use crate::tv::f8_contract::{ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN, PRF_HEAD, PRF_OPT};
    use crate::tv::b3_dgrad::{DgradLayer, NANO_DGRAD_MODEL_CLAIMS, VerifiedDgrads};
    use crate::tv::layer_bwd_oracle::{
        layer_cast_read_slots, verify_layer_bwd_at, verify_layer_bwd_for_schedule, LayerCastReadSchedule, CastIn, DivIn, FixedIn, FixedShape, Grid, LayerBwdLayout,
        LayerBwdMap, LayerBwdProof, LayerCastReadSlot, LayerInputs, LayerOut, LegIn, Skip, LAYER_SCOPE, O1_LOG_N, O2_LOG_N, THREE_LIMB_N9_N11,
    };
    use ark_ff::Zero;
    use rayon::prelude::*;
    use std::cell::RefCell;
    use std::sync::{Arc, Mutex};

    pub const NAME_LAYERS_B3: &str = "b3 layers section";
    pub const LAYERS_B3_ROOTS: Tag = Tag::new(b"b3/layers_roots");
    pub const LAYERS_B3_RHO2: Tag = Tag::new(b"b3/layers_rho2");
    pub const LAYERS_B3_LABEL: &[u8] = b"tv/b3/layers";
    pub const LAYERS_B3_MAGIC: u64 = u64::from_le_bytes(*b"B3LSECT2");
    const LAYERS_B3_SOFTMAX_MAGIC: u64 = u64::from_le_bytes(*b"B3LSECT3");
    /// The layers of Llama Nano 8M, all in every step.
    pub const LAYERS_B3_N: u32 = 8;
    /// C2' layer field of layer `l` is `0x0100 + l`, above the B.2 layers.
    pub const LAYERS_B3_FIELD_BASE: u32 = 0x0100;
    /// A constant grid exponent (tests); the step's casts read grid atoms.
    pub const LAYERS_B3_GRID: i64 = -20;
    /// The offset `g0` of every cast grid atom (`grid = atom + g0`).
    pub const LAYERS_B3_GRID_G0: i64 = 0;
    /// The default op frac of both `VJP` fixed arms ([`layers_b3_layout`]).
    pub const LAYERS_B3_OP_FRAC: u32 = 8;
    /// The 3-limb legs of every layer: `N9`, `N10` and `N11`.
    pub const LAYERS_B3_THREE_LIMB: u8 = THREE_LIMB_N9_N11;
    /// The first input cell of O1; `Mr` is the `2^24` cells from 0.
    pub const LAYERS_B3_INPUT_LO: u64 = 1 << 24;
    pub const LAYERS_B3_MR: u64 = 0;
    /// Oracle 3 of a layer opening holds the FT masks only.
    pub const ORACLE_LAYERS_B3_FT: u32 = 3;
    /// Oracle-3 regions: `R-B` from 0, `R-F`, `R-C`, the end of the slot.
    pub const LAYERS_B3_FT_RF: u64 = 458_752;
    pub const LAYERS_B3_FT_RC: u64 = 491_520;
    pub const LAYERS_B3_FT_SLOT: u64 = 1 << 19;
    /// Shapes of the opening: O1, O2, oracle 3 and the mask `(ell + 1, 1)`.
    pub const LAYERS_B3_SHAPES: [VShape; 4] = [
        VShape { log_n: O1_LOG_N, log_m: 6, oracle: ORACLE_LAYER_MAIN },
        VShape { log_n: O2_LOG_N, log_m: 3, oracle: ORACLE_LAYER_CAST_Y },
        VShape { log_n: 20, log_m: 3, oracle: ORACLE_LAYERS_B3_FT },
        VShape { log_n: 21, log_m: 1, oracle: ORACLE_MASK },
    ];
    /// PRF mask spaces (inclusive): `5400 + 64 l + j`, `j` 0 the division,
    /// 1 to 40 the arms, 41 the `m_0` homes, 42 the FT stacks.
    pub const LAYERS_B3_PRF: (u32, u32) = (5_400, 5_911);
    pub const LAYERS_B3_PRF_STRIDE: u32 = 64;
    pub const LAYERS_B3_PRF_M0: u32 = 41;
    pub const LAYERS_B3_PRF_FT: u32 = 42;
    pub const LAYERS_B3_PRF_SOFTMAX: u32 = 43;
    pub const LAYERS_B3_PRF_ROPE: u32 = 44;
    pub const LAYERS_B3_PRF_RMS: u32 = 46;
    pub const LAYERS_B3_PRF_SWIGLU: u32 = 48;
    const _: () = assert!(LAYERS_B3_PRF.0 > PRF_OPT.1 && LAYERS_B3_PRF.0 > PRF_HEAD.1);
    const _: () = assert!(LAYERS_B3_PRF.0 + LAYERS_B3_PRF_STRIDE * LAYERS_B3_N - 1 == LAYERS_B3_PRF.1);
    const ATTENTION_DENOM_OPEN: &str = "the P_h row sums D of the step are public on the layer wire, not bound upstream";
    const LAYER_JOIN_OPEN: &str = "inter-layer, forward and head consumption ties await B3-JOIN (unified 0xF8)";
    const VJP_FRACS_OPEN: &str = "the VJP op fracs are on the layer wire, not bound to the forward statement";
    /// The conditions this section leaves open, named on the verdict line.
    pub const LAYERS_B3_OPEN: [&str; 8] = [
        "the layer witness is the step's CPU B3 trace (bwd_engine), staged on the host",
        "G-L2-NORM: the 11 norm groups and VJP step B are host-packed",
        VJP_FRACS_OPEN,
        "G-L2-VIRT: Push atoms exact on the 253 valid codes only",
        "G-L2-AUX: arm masks, m_0 homes, int64 fixed inputs and Mr from the host",
        ATTENTION_DENOM_OPEN,
        "rho2 drawn on each layer chain, not the consumer's point",
        LAYER_JOIN_OPEN,
    ];
    const MAX_STACKS: usize = 64;
    const MAX_VEC: usize = 1 << 16;
    const MAX_BYTES: usize = 1 << 28;

    fn refuse<T>(why: impl std::fmt::Display) -> Result<T, Refused> {
        Err(Refused { site: V4Site::Input, why: format!("{NAME_LAYERS_B3}: {why}") })
    }

    /// The section of 1 layer.
    #[derive(Clone, Debug, PartialEq)]
    pub struct LayerB3Wire {
        pub l: u32,
        /// The `op_frac` of `Vjp4` and of `Vjp15` (the layout's shapes).
        pub op_fracs: [u32; 2],
        /// O1, oracle 3, the mask 4 (the O2 root is in `pf`).
        pub roots: [[u8; 32]; 3],
        /// The public `P_h` row sums `D` of the division.
        pub d_rows: Vec<u64>,
        pub pf: LayerBwdProof,
        pub stacks: Vec<FtmStackProof>,
        pub opening: Vec<u8>,
        pub adjoints: Option<LayerAdjointWire>,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct LayerAdjointWire {
        pub softmax: ZcProof,
        pub rope: [ZcProof; 2],
        pub rms: crate::tv::b3_rms_vjp::VjpProof,
        pub swiglu: Option<ZcProof>,
    }

    /// The layers section of 1 step proof (the .b3l file).
    #[derive(Clone, Debug, PartialEq)]
    pub struct LayersB3Wire {
        pub layers: Vec<LayerB3Wire>,
    }

    fn take_len(r: &mut Rd<'_>, max: usize) -> Option<usize> {
        usize::try_from(r.u64()?).ok().filter(|&n| n <= max)
    }

    impl LayersB3Wire {
        pub fn encode(&self) -> Vec<u8> {
            let magic = if self.layers.iter().any(|w| w.adjoints.as_ref().is_some_and(|a| a.swiglu.is_some())) {
                u64::from_le_bytes(*b"B3LSECT4")
            } else if self.layers.iter().any(|w| w.adjoints.is_some()) {
                LAYERS_B3_SOFTMAX_MAGIC
            } else {
                LAYERS_B3_MAGIC
            };
            let mut o = magic.to_le_bytes().to_vec();
            o.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
            for w in &self.layers {
                o.extend_from_slice(&w.l.to_le_bytes());
                for f in &w.op_fracs {
                    o.extend_from_slice(&f.to_le_bytes());
                }
                for r in &w.roots {
                    o.extend_from_slice(r);
                }
                o.extend_from_slice(&(w.d_rows.len() as u32).to_le_bytes());
                for d in &w.d_rows {
                    o.extend_from_slice(&d.to_le_bytes());
                }
                let p = w.pf.encode();
                o.extend_from_slice(&(p.len() as u64).to_le_bytes());
                o.extend(p);
                o.extend_from_slice(&(w.stacks.len() as u32).to_le_bytes());
                for s in &w.stacks {
                    head_b3::put_stack(&mut o, s);
                }
                o.extend_from_slice(&(w.opening.len() as u64).to_le_bytes());
                o.extend_from_slice(&w.opening);
                if magic != LAYERS_B3_MAGIC {
                    let mut proof = Vec::new();
                    if let Some(a) = &w.adjoints {
                        for pf in std::iter::once(&a.softmax).chain(&a.rope).chain(&a.rms.checks) {
                            proof.extend(encode_zc(pf));
                        }
                        if let Some(swiglu) = &a.swiglu {
                            proof.extend(encode_zc(swiglu));
                        }
                    }
                    o.extend_from_slice(&(proof.len() as u64).to_le_bytes());
                    o.extend(proof);
                }
            }
            o
        }

        pub fn decode(b: &[u8]) -> Result<Self, String> {
            let bad = || format!("{NAME_LAYERS_B3}: undecodable section wire");
            let mut r = Rd::new(b);
            let magic = r.u64().ok_or_else(bad)?;
            let swiglu = magic == u64::from_le_bytes(*b"B3LSECT4");
            if !swiglu && magic != LAYERS_B3_MAGIC && magic != LAYERS_B3_SOFTMAX_MAGIC {
                return Err(bad());
            }
            let n = r.u32().ok_or_else(bad)?;
            if n > LAYERS_B3_N {
                return Err(bad());
            }
            let mut layers = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let l = r.u32().ok_or_else(bad)?;
                let op_fracs = [r.u32().ok_or_else(bad)?, r.u32().ok_or_else(bad)?];
                let mut roots = [[0u8; 32]; 3];
                for x in &mut roots {
                    x.copy_from_slice(r.take(32).ok_or_else(bad)?);
                }
                let nd = r.u32().ok_or_else(bad)? as usize;
                if nd > MAX_VEC {
                    return Err(bad());
                }
                let d_rows = (0..nd).map(|_| r.u64()).collect::<Option<Vec<_>>>().ok_or_else(bad)?;
                let np = take_len(&mut r, MAX_BYTES).ok_or_else(bad)?;
                let pf = LayerBwdProof::decode(r.take(np).ok_or_else(bad)?).map_err(|e| e.why)?;
                let ns = r.u32().ok_or_else(bad)? as usize;
                if ns > MAX_STACKS {
                    return Err(bad());
                }
                let stacks = (0..ns).map(|_| head_b3::get_stack(&mut r)).collect::<Option<Vec<_>>>().ok_or_else(bad)?;
                let no = take_len(&mut r, MAX_BYTES).ok_or_else(bad)?;
                let opening = r.take(no).ok_or_else(bad)?.to_vec();
                let adjoints = if magic != LAYERS_B3_MAGIC {
                    let n = take_len(&mut r, 6 * 4096).ok_or_else(bad)?;
                    let mut frame = Rd::new(r.take(n).ok_or_else(bad)?);
                    let softmax = read_zc(&mut frame).ok_or_else(bad)?;
                    let rope = [read_zc(&mut frame).ok_or_else(bad)?, read_zc(&mut frame).ok_or_else(bad)?];
                    let rms = crate::tv::b3_rms_vjp::VjpProof {
                        checks: [read_zc(&mut frame).ok_or_else(bad)?, read_zc(&mut frame).ok_or_else(bad)?],
                    };
                    let swiglu = if swiglu { Some(read_zc(&mut frame).ok_or_else(bad)?) } else { None };
                    if !frame.done() {
                        return Err(bad());
                    }
                    Some(LayerAdjointWire { softmax, rope, rms, swiglu })
                } else {
                    None
                };
                layers.push(LayerB3Wire { l, op_fracs, roots, d_rows, pf, stacks, opening, adjoints });
            }
            if !r.done() {
                return Err(bad());
            }
            Ok(LayersB3Wire { layers })
        }
    }

    /// The Nano layer `l` on the public row sums `d_rows`: the inputs placed
    /// in order from cell `2^24` (each aligned to its size), `Mr` at 0.
    pub fn layers_b3_layout(l: u32, d_rows: &[u64]) -> Result<LayerBwdLayout, String> {
        layers_b3_layout_ops(l, d_rows, [LAYERS_B3_OP_FRAC; 2])
    }

    /// As [`layers_b3_layout`] with the `Vjp4`, `Vjp15` op fracs `ops`; each
    /// cast grid is an atom of 1 word per tile after its input.
    pub fn layers_b3_layout_ops(l: u32, d_rows: &[u64], ops: [u32; 2]) -> Result<LayerBwdLayout, String> {
        if l >= LAYERS_B3_N {
            return Err(format!("{NAME_LAYERS_B3}: layer {l} of {LAYERS_B3_N}"));
        }
        let map = LayerBwdMap::nano_ops(l, LAYERS_B3_THREE_LIMB, ops[0], ops[1])?;
        let sh = map.shapes.clone();
        let mut at = LAYERS_B3_INPUT_LO;
        let mut bump = |log: u32| -> Result<AtomSpec, String> {
            let n = 1u64 << log;
            let a = at.div_ceil(n) * n;
            at = a + n;
            if at > LAYER_FWD_DATA_NANO {
                return Err(format!("{NAME_LAYERS_B3}: layer {l} inputs past cell {LAYER_FWD_DATA_NANO}"));
            }
            Ok(AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: a, log_size: log })
        };
        let div = match sh.div {
            Some(d) => {
                if d_rows.len() != 1usize << d.row_bits {
                    return Err(format!("{NAME_LAYERS_B3}: layer {l}: {} row sums, 2^{} owed", d_rows.len(), d.row_bits));
                }
                let (e, p) = (bump(d.k as u32)?, bump(d.k as u32)?);
                Some(DivIn { e, p, d: Arc::new(d_rows.to_vec()) })
            }
            None if d_rows.is_empty() => None,
            None => return Err(format!("{NAME_LAYERS_B3}: layer {l}: row sums without a division")),
        };
        let mut casts = Vec::with_capacity(sh.casts.len());
        for (_, s, _) in &sh.casts {
            let w = bump(s.k() as u32)?;
            casts.push(CastIn { w, grid: Grid::Atom(bump(s.kb() as u32)?, LAYERS_B3_GRID_G0) });
        }
        let mut norms = Vec::with_capacity(sh.norms.len());
        for (_, g) in &sh.norms {
            let k = g.k() as u32;
            let mut legs = Vec::with_capacity(g.legs.len());
            for (m, ls) in g.legs.iter().enumerate() {
                let a = bump(k)?;
                let up = if ls.up { Some(bump(k)?) } else { None };
                let mut atoms = vec![a];
                atoms.extend(up);
                let mb = g.meta_bits(m);
                let (e_in, rnz) = (bump(mb)?, bump(mb)?);
                let q_out = if ls.own_q { None } else { Some(bump(k)?) };
                legs.push(LegIn { n: vec![(1, atoms)], e_in: (e_in, 0), rnz, up, q_out });
            }
            norms.push(legs);
        }
        let mut fixed = Vec::with_capacity(sh.fixed.len());
        for (_, f) in &sh.fixed {
            let k = f.k() as u32;
            let n = bump(k)?;
            fixed.push(match f {
                FixedShape::N8 { .. } => FixedIn { n, q_in: Some(bump(k)?), u: None },
                FixedShape::Vjp { .. } => FixedIn { n, q_in: None, u: Some(bump(k)?) },
            });
        }
        if at > crate::tv::b3_softmax_vjp::B3_AUX_START {
            return Err(format!("{NAME_LAYERS_B3}: layer {l} input packing overlaps the adjoint columns"));
        }
        let range_mult = AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: LAYERS_B3_MR, log_size: 24 };
        LayerBwdLayout::new(map, &LayerInputs { div, casts, norms, fixed, range_mult })
    }

    /// Every LogUp lookup of the layer in the verifier's order.
    pub fn layers_b3_lookups(lay: &LayerBwdLayout) -> Result<Vec<Lookup>, String> {
        let mut v = match &lay.div {
            Some(d) => d.lookups()?,
            None => Vec::new(),
        };
        for a in lay.arms(&Skip::default())? {
            v.extend(a.lookups);
        }
        Ok(v)
    }

    /// The tuple tables, then the range table `Mr`.
    pub fn layers_b3_tables(lay: &LayerBwdLayout) -> Vec<TableSpec> {
        let mut t = lay.tables();
        t.push(lay.range_table());
        t
    }

    /// The trees of 1 stack: LogUp (lookups, then tables), or the LogUp*
    /// code trees (depth `k`) or `Y` trees (depth 8) of the cast indices.
    #[derive(Clone, Debug, PartialEq)]
    pub enum LayerTrees {
        LogUp { lookups: Vec<Lookup>, tables: Vec<TableSpec> },
        Code(Vec<usize>),
        Y(Vec<usize>),
    }

    #[derive(Clone, Debug)]
    pub struct LayerStack {
        pub depth: usize,
        pub trees: LayerTrees,
        pub geom: FtmGeom,
    }

    impl LayerStack {
        pub fn n_trees(&self) -> usize {
            match &self.trees {
                LayerTrees::LogUp { lookups, tables } => lookups.len() + tables.len(),
                LayerTrees::Code(s) | LayerTrees::Y(s) => s.len(),
            }
        }

        pub fn k(&self) -> usize {
            ftm_k(self.n_trees())
        }

        pub fn star(&self) -> bool {
            !matches!(self.trees, LayerTrees::LogUp { .. })
        }

        /// Tree `u` at the leaf point.
        pub fn leaf(&self, out: &LayerOut, u: usize, z: &[E]) -> Result<FtmLeaf, String> {
            let site = |s: &[usize]| s.get(u).and_then(|&i| out.stars.get(i)).ok_or_else(|| format!("tree {u}"));
            match &self.trees {
                LayerTrees::LogUp { lookups, tables } => match lookups.get(u) {
                    Some(l) => l.ftm_leaf(&out.lu, z),
                    None => tables.get(u - lookups.len()).ok_or_else(|| format!("tree {u}"))?.ftm_leaf(&out.lu, z),
                },
                LayerTrees::Code(s) => site(s)?.code_leaf(out.gamma_star, z),
                LayerTrees::Y(s) => site(s)?.y_leaf(out.gamma_star, z),
            }
        }
    }

    /// The stacks of a layer, their frames packed in order on oracle 3: the
    /// LogUp stacks by ascending depth, the code stacks by ascending `k`
    /// (casts in order), then 1 stack of every cast's `Y` trees.
    pub fn layers_b3_stacks(lay: &LayerBwdLayout) -> Result<Vec<LayerStack>, String> {
        layers_b3_stacks_for_reads(lay, &layer_cast_read_slots(lay, &[])?)
    }

    /// Use the verifier-derived cast read slots in the same order as
    /// `LayerOut::stars`. Repeated reads share a code column and get independent
    /// Code and Y trees for their own consumer points.
    pub fn layers_b3_stacks_for_reads(lay: &LayerBwdLayout, reads: &[LayerCastReadSlot]) -> Result<Vec<LayerStack>, String> {
        layers_b3_stacks_for_reads_ex(lay, reads, false)
    }

    pub fn layers_b3_stacks_for_reads_ex(
        lay: &LayerBwdLayout, reads: &[LayerCastReadSlot], swiglu: bool,
    ) -> Result<Vec<LayerStack>, String> {
        if reads.len() < lay.casts.len() || reads.iter().any(|read| {
            lay.casts.get(read.cast_index).is_none_or(|cast| read.point_width != cast.shape.k())
        }) {
            return Err(format!("{NAME_LAYERS_B3}: invalid FT cast read slots"));
        }
        let mut lookups = layers_b3_lookups(lay)?;
        let mut tables = layers_b3_tables(lay);
        if swiglu {
            let (lookup, table) = crate::tv::b3_swiglu_products::table_lookup();
            lookups.push(lookup);
            tables.push(table);
        }
        let mut depths: Vec<usize> = lookups.iter().map(|l| l.k).chain(tables.iter().map(|t| t.log_rows())).collect();
        depths.sort_unstable();
        depths.dedup();
        let mut groups: Vec<(usize, LayerTrees)> = depths
            .into_iter()
            .map(|d| {
                let ls = lookups.iter().filter(|l| l.k == d).cloned().collect();
                let ts = tables.iter().filter(|t| t.log_rows() == d).cloned().collect();
                (d, LayerTrees::LogUp { lookups: ls, tables: ts })
            })
            .collect();
        let mut ks: Vec<usize> = reads.iter().map(|read| read.point_width).collect();
        ks.sort_unstable();
        ks.dedup();
        for k in ks {
            groups.push((k, LayerTrees::Code((0..reads.len()).filter(|&i| reads[i].point_width == k).collect())));
        }
        if !reads.is_empty() {
            groups.push((8, LayerTrees::Y((0..reads.len()).collect())));
        }
        let (mut rb, mut rf, mut rc) = (0u64, LAYERS_B3_FT_RF, LAYERS_B3_FT_RC);
        let mut out = Vec::with_capacity(groups.len());
        for (depth, trees) in groups {
            let mut s = LayerStack { depth, trees, geom: FtmGeom::single(ORACLE_LAYERS_B3_FT, 0, 0, 0) };
            let k = s.k();
            let align = (1u64 << k).max(FTM_GROUP_CELLS);
            rc = rc.div_ceil(align) * align;
            s.geom = FtmGeom::single(ORACLE_LAYERS_B3_FT, rb, rf, rc);
            let frames = ftm_frames(k, depth);
            s.geom.check(frames, (0, 2 + depth as u64), Some(k)).map_err(|r| format!("{NAME_LAYERS_B3}: {}: {}", r.name, r.why))?;
            rb += FTM_ROUND_FRAME * frames;
            rf += FTM_LEVEL_CELLS * (2 + depth as u64);
            rc += FTM_RC_UNIT_CELLS * (1u64 << k) + 2 * FTM_GROUP_CELLS;
            out.push(s);
        }
        if rb > LAYERS_B3_FT_RF || rf > LAYERS_B3_FT_RC || rc > LAYERS_B3_FT_SLOT {
            return Err(format!("{NAME_LAYERS_B3}: FT masks past their regions (R-B {rb}, R-F {rf}, R-C {rc})"));
        }
        Ok(out)
    }

    /// The opening's linear claims, sorted by encoding: the arm closings and
    /// `m_0` reads, every stack's claims (each coalesced and canonical), the
    /// `c_u` sums of the LogUp and the LogUp* stacks at 0.
    pub fn layers_b3_claims(out: &LayerOut, stacks: &[LayerStack], souts: &[FtmStackOut]) -> Vec<LinClaim<E>> {
        let norm = |c: &LinClaim<E>| LinClaim { terms: coalesce(c.terms.clone()), value: c.value }.canonical();
        let mut v: Vec<LinClaim<E>> = out.claims().into_iter().map(norm).collect();
        v.extend(souts.iter().flat_map(|so| so.claims.iter().map(norm)));
        for star in [false, true] {
            let terms: Vec<LinTerm<E>> =
                stacks.iter().filter(|s| s.star() == star).flat_map(|s| ftm_c_sum_terms(&s.geom, s.n_trees())).collect();
            if !terms.is_empty() {
                v.push(LinClaim { terms, value: E::zero() }.canonical());
            }
        }
        v.sort_by_cached_key(LinClaim::encode);
        v
    }

    /// The cast `rho2` of a layer, drawn first on its chain.
    pub fn layers_b3_rho2<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout) -> Vec<Vec<E>> {
        lay.casts.iter().map(|c| challenges(ch, LAYERS_B3_RHO2, c.shape.k())).collect()
    }

    /// The chain of layer `l`, forked from `t` right after its roots.
    pub fn layers_b3_chain(t: &Transcript) -> Blake3Chain {
        Blake3Chain::new(LAYERS_B3_LABEL, MODE_H1K3E, FIELD_GF3, &t.digest())
    }

    /// `l` and the roots of O1, oracle 3 and the mask on `t`.
    pub fn absorb_layer_roots(t: &mut Transcript, l: u32, roots: &[[u8; 32]; 3]) {
        let mut b = l.to_le_bytes().to_vec();
        for r in roots {
            b.extend_from_slice(r);
        }
        TView::new(t).absorb(LAYERS_B3_ROOTS, &b);
    }

    pub fn layers_b3_field(l: u32) -> u32 {
        LAYERS_B3_FIELD_BASE + l
    }

    /// The statement and commitments of the opening of layer `l` (roots of
    /// O1, O2, oracle 3, the mask).
    pub fn layers_b3_c2p(l: u32, roots: &[[u8; 32]; 4]) -> (Statement, Vec<Commitment>) {
        let layer = layers_b3_field(l);
        let cs = LAYERS_B3_SHAPES
            .iter()
            .zip(roots)
            .map(|(s, r)| Commitment { root: *r, log_n: s.log_n, log_m: s.log_m, layer, oracle: s.oracle, mode: MODE_H1K3E })
            .collect();
        (Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer, mode: MODE_H1K3E, shapes: LAYERS_B3_SHAPES.to_vec() }, cs)
    }

    /// What the layers section proved, for the verdict line.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct LayersB3Summary {
        pub layers: usize,
        pub arms: usize,
        pub m0_reads: usize,
        pub stacks: usize,
        pub trees: usize,
        pub claims: usize,
        pub terms: usize,
        pub checked: usize,
        pub opening_bytes: usize,
        pub backward_joins_checked: bool,
    }

    impl LayersB3Summary {
        pub fn line(&self) -> String {
            let mut conditions = LAYERS_B3_OPEN.to_vec();
            if self.backward_joins_checked {
                conditions.retain(|&c| c != ATTENTION_DENOM_OPEN && c != LAYER_JOIN_OPEN && c != VJP_FRACS_OPEN);
                conditions.push("the composed verifier reports the forward operand connections");
            }
            format!(
                "[LAYERS-B3] DEV-CONTRACT B3-L: {}/{LAYERS_B3_N} layers, {} arms (Div, 26 casts, 11 norm groups, 3 fixed per layer) and {} masked \
                 m_0 reads verified at drawn rho2, {} masked FT stacks ({} trees): LogUp and LayerCastYStar blinded sums total 0 per layer, \
                 C2' openings {{1, 2, 3, 4}} of {} claims ({} terms, {} B) verified, {} checks; conditions open ({}): {}",
                self.layers,
                self.arms,
                self.m0_reads,
                self.stacks,
                self.trees,
                self.claims,
                self.terms,
                self.opening_bytes,
                self.checked,
                conditions.len(),
                conditions.join("; ")
            )
        }
    }

    static STAGED: Mutex<Option<LayersB3Wire>> = Mutex::new(None);
    static DONE: Mutex<Option<LayersB3Summary>> = Mutex::new(None);

    fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Verifier: stage the layers section of the file under verification.
    pub fn stage(bytes: &[u8]) -> Result<(), String> {
        let wire = LayersB3Wire::decode(bytes)?;
        *lock(&STAGED) = Some(wire);
        *lock(&DONE) = None;
        Ok(())
    }

    pub fn clear() {
        *lock(&STAGED) = None;
        *lock(&DONE) = None;
    }

    /// The summary of the verified layers section.
    pub fn summary() -> Option<LayersB3Summary> {
        lock(&DONE).clone()
    }

    /// At the start of the chained section, after the head roots: every
    /// layer's roots on `t`, then every layer on its forked chain.
    pub(super) fn on_chain(
        t: &mut Transcript, stage: Option<&NanoWgradStage>, head_h6: Option<&H6HeadProducer>,
        opts: crate::fasr_next::c2p_verify::v4::PeOptsEx, row_scale_fracs: &[u32],
        rope: &(Vec<E>, Vec<E>),
    ) -> Result<LayerSourceOpenings, Refused> {
        let Some(w) = lock(&STAGED).take() else {
            return if stage.is_some() {
                refuse("the wgrad messages require a layer opening section")
            } else {
                Ok(LayerSourceOpenings {
                    subsets: Vec::new(), gradient_end: Vec::new(), head_h6: None,
                    head_tail: None, interlayer_end: Vec::new(), attention_numerator_end: Vec::new(), layer_row_scale_end: Vec::new(),
                    mlp_up_end: Vec::new(), dgrad_end: Vec::new(), forward_operands: Vec::new(),
                })
            };
        };
        let (sum, openings) = verify_section(t, &w, stage, head_h6, opts, row_scale_fracs, rope)?;
        *lock(&DONE) = Some(sum);
        Ok(openings)
    }

    fn verify_section(
        t: &mut Transcript, w: &LayersB3Wire, stage: Option<&NanoWgradStage>, head_h6: Option<&H6HeadProducer>,
        opts: crate::fasr_next::c2p_verify::v4::PeOptsEx, row_scale_fracs: &[u32],
        rope: &(Vec<E>, Vec<E>),
    ) -> Result<(LayersB3Summary, LayerSourceOpenings), Refused> {
        if w.layers.len() != LAYERS_B3_N as usize {
            return refuse(format!("{} layers on the wire, {LAYERS_B3_N} owed", w.layers.len()));
        }
        let joined = stage.and_then(|s| s.gradient_bridge.as_ref())
            .and_then(|s| s.payload.head_norms.as_ref())
            .and_then(|s| s.joined.as_ref());
        let local_adjoints = stage.and_then(|s| s.gradient_bridge.as_ref())
            .is_some_and(|s| s.payload.forward_operands().is_some());
        let adjoint_rope = local_adjoints.then(|| RopeTables::from_statement(&rope.0, &rope.1)).transpose()?;
        let attention = joined.and_then(|s| s.attention_numerators.as_ref());
        use crate::tv::b3_attention_numerator::{HEADS_PER_LAYER, NUMERATOR_HEADS, head_index, source_opening};
        use crate::tv::b3_layer_row_scale::{ROW_SCALE_VALUES, row_scale_claims, row_scale_point};
        let row_scales = joined.and_then(|s| s.row_scales.as_ref());
        let mlp_up = joined.and_then(|s| s.up_values.as_ref());
        let dgrad_payload = stage.and_then(|s| s.gradient_bridge.as_ref()).and_then(|b| b.payload.dgrad());
        let b2_silu_prime = stage.and_then(|s| s.gradient_bridge.as_ref()).and_then(|b| b.payload.b2_silu_prime());
        let dgrad_context = stage.and_then(|s| s.dgrad_context.as_ref());
        if dgrad_payload.is_some() != dgrad_context.is_some() {
            return refuse("layer dgrad messages and context differ");
        }
        if row_scales.is_some() && row_scale_fracs.len() != ROW_SCALE_VALUES {
            return refuse("forward row-scale fractions are missing");
        }
        let geo = super::PeGeo::of_shape((1, 256, LAYERS_B3_N))
            .ok_or_else(|| Refused { site: V4Site::Shape, why: "invalid Nano operand bridge geometry".into() })?;
        let mut forks = Vec::with_capacity(w.layers.len());
        let mut up_fracs = Vec::with_capacity(w.layers.len());
        let mut gate_codes = Vec::with_capacity(w.layers.len());
        for (i, lw) in w.layers.iter().enumerate() {
            if lw.l as usize != i {
                return refuse(format!("layer {} at position {i}", lw.l));
            }
            if lw.adjoints.is_some() != local_adjoints
                || lw.adjoints.as_ref().and_then(|a| a.swiglu.as_ref()).is_some() != local_adjoints
            {
                return refuse(format!("layer {i}: adjoint proofs and backward statement differ"));
            }
            if joined.is_some() {
                crate::skel::full::verify_nano_attention_denominators(lw.l, &lw.d_rows).or_else(refuse)?;
                let edge = crate::skel::v4drv::layer_normed_edge(i);
                if crate::tv::b3_vjp_fracs::nano_vjp_fracs(edge) != Some(lw.op_fracs) {
                    return refuse(format!("layer {i}: VJP fractions differ from the forward recipe"));
                }
            }
            if row_scales.is_some() {
                let frac = crate::skel::v4drv::layer_up_weight_frac(i)
                    .and_then(|leaf| leaf.checked_add(lw.op_fracs[0]))
                    .ok_or_else(|| Refused { site: V4Site::Input, why: format!("layer {i}: missing forward up fraction") })?;
                up_fracs.push(frac);
            }
            if local_adjoints {
                gate_codes.push(crate::skel::full::nano_gate_code_column(lw.l).or_else(refuse)?);
            }
            absorb_layer_roots(t, lw.l, &lw.roots);
            forks.push(layers_b3_chain(t));
        }
        let outs: Vec<Result<_, Refused>> = w.layers.par_iter().zip(forks.into_par_iter()).map(|(lw, ch)| {
            if let Some(stage) = stage {
                let layout = layers_b3_layout_ops(lw.l, &lw.d_rows, lw.op_fracs).or_else(refuse)?;
                let subset = stage.verify_scope(Some(lw.l), &lw.roots, nano_layer_wgrad_layouts(&layout)?)?;
                let (floor_source, floor_end) = if let Some(floor) = stage.floor_opening(Some(lw.l), &lw.roots)? {
                    let source = layer_floor_source_claim(&layout, &floor.point, floor.lambda, floor.value)?;
                    (Some(source), Some(floor.end_claim()?))
                } else {
                    (None, None)
                };
                let mut sources: Vec<_> = floor_source.into_iter().collect();
                let head_claims = if let Some(head) = head_h6.filter(|_| lw.l == 0) {
                    let (layer_claims, head) = stage.h6_claims(&layout, &lw.roots, head)?;
                    sources.extend(layer_claims);
                    Some(head)
                } else {
                    None
                };
                let head_tail = if let Some(joined) = joined.filter(|_| lw.l == HEAD_TAIL_LAYER) {
                    let Some(head) = head_h6 else { return refuse("layer-7 consumption requires the head roots") };
                    let context = HeadTailContext {
                        step: stage.step_context, br14: stage.root, head_roots: head.roots, layer_roots: lw.roots,
                    };
                    let claims = if dgrad_payload.is_some() {
                        crate::tv::b3_head_tail::head_tail_claims_with_activity(&head.layout, &layout, &context, &joined.head_tail)
                    } else {
                        head_tail_claims(&head.layout, &layout, &context, &joined.head_tail)
                    }?;
                    sources.extend(claims.layer);
                    Some(PendingHeadH6 { claims: claims.head, roots: head.roots })
                } else {
                    None
                };
                let mut interlayer_end = Vec::new();
                if let Some(joined) = joined {
                    for (consumer, side) in [(lw.l.checked_sub(1), LinkSide::Producer), (Some(lw.l), LinkSide::Consumer)] {
                        let Some(consumer) = consumer.filter(|&layer| layer < LINKS) else {
                            continue;
                        };
                        for part in LinkPart::ALL {
                            let value = joined.interlayer[link_value_index(consumer, side, part)];
                            let opening = if dgrad_payload.is_some() {
                                crate::tv::b3_interlayer_handoff::link_opening_with_activity(
                                    &stage.step_context, &stage.root, &lw.roots, consumer, side, part, value,
                                )
                            } else {
                                link_opening(&stage.step_context, &stage.root, &lw.roots, consumer, side, part, value)
                            }?;
                            let (source, end) = link_claims(&layout, &opening)?;
                            sources.push(source);
                            interlayer_end.push(end);
                        }
                    }
                }
                let mut attention_numerator_end = Vec::new();
                if let Some(values) = attention {
                    for head in 0..HEADS_PER_LAYER {
                        let value = values[head_index(lw.l, head)?];
                        let opening = source_opening(&stage.step_context, &stage.root, &lw.roots, lw.l, head, value)?;
                        let (source, end) = opening.claims(&layout)?;
                        sources.push(source);
                        attention_numerator_end.push(end);
                    }
                }
                let mut layer_row_scale_end = Vec::new();
                if let Some(values) = row_scales {
                    sources.push(crate::tv::b3_attention_numerator::probability_transpose_claim(&layout, &ch.digest())?);
                    sources.push(crate::tv::b3_local_backward::n1_to_n1b_claim(&layout, &ch.digest(), up_fracs[lw.l as usize])?);
                    sources.extend(crate::tv::b3_local_backward::cast_transpose_claims(&layout, &ch.digest())?);
                    for norm in 0..2 {
                        let index = 2 * lw.l as usize + norm;
                        let (point, mask) = row_scale_point(&stage.step_context, &stage.root, &lw.roots, index)?;
                        let [source, end] = row_scale_claims(&layout, opts, norm, row_scale_fracs[index], &point, mask, values[index])?;
                        sources.push(source);
                        layer_row_scale_end.push(end);
                    }
                }
                let mlp_up_end = if let Some(values) = mlp_up {
                    let opening = crate::tv::b3_mlp_up::source_opening(
                        &stage.step_context, &stage.root, &lw.roots, lw.l, values[lw.l as usize],
                    )?;
                    let (source, end) = opening.claims(&layout)?;
                    sources.push(source);
                    Some(end)
                } else {
                    None
                };
                if local_adjoints {
                    sources.extend(crate::tv::b3_local_backward::local_adjoint_claims(&layout, &ch.digest())?);
                }
                let mut forward_operands = Vec::new();
                if let Some(payload) = stage.gradient_bridge.as_ref().and_then(|s| s.payload.forward_operands()) {
                    use crate::tv::b3_forward_operands::{self as forward, PER_LAYER};
                    let layer = lw.l as usize;
                    let ctx = forward::Context {
                        step: &stage.step_context, br14: &stage.root, roots: &lw.roots,
                        geo: &geo, h_shift: stage.h_shifts.ok_or_else(|| Refused { site: V4Site::Input, why: "missing H shifts".into() })?[layer],
                        common: stage.operand_fracs.as_ref().ok_or_else(|| Refused { site: V4Site::Input, why: "missing operand grids".into() })?,
                    };
                    for index in 0..PER_LAYER {
                        let join = forward::join(&ctx, &layout, index, |_, _| Ok(payload.values[layer][index]))?;
                        sources.push(join.backward);
                        forward_operands.push(join.forward);
                    }
                    let swiglu = crate::tv::b3_swiglu_products::code_join(
                        &stage.step_context, &stage.root, &lw.roots, gate_codes[layer], &layout,
                        |_, _| Ok(payload.gate_codes[layer]),
                    )?;
                    sources.push(swiglu.backward);
                    forward_operands.push(swiglu.forward);
                }
                if let Some(values) = stage.gradient_bridge.as_ref().and_then(|s| s.payload.normed_operands()) {
                    use crate::tv::b3_normed_operands::{Context, layer_joins};
                    let ctx = Context { step: &stage.step_context, br14: &stage.root, roots: &lw.roots };
                    let normalized = layer_joins(&ctx, &layout, |operand, _, _| {
                        Ok(values[lw.l as usize][operand.index()])
                    })?;
                    for join in normalized {
                        sources.push(join.backward);
                        forward_operands.push(join.forward);
                    }
                }
                if let Some(values) = b2_silu_prime {
                    let derivative = crate::tv::b2_silu_prime::derivative_join(
                        &stage.step_context, &stage.root, &lw.roots, &geo, &layout,
                        |_, _| Ok(values[lw.l as usize]),
                    )?;
                    sources.push(derivative.b3);
                    forward_operands.push(derivative.b2);
                }
                let dgrad = if let Some((context, payload)) = dgrad_context.zip(dgrad_payload) {
                    let plan = DgradLayer::new(&layout, &context.weight_fracs[lw.l as usize])?;
                    let Some(messages) = payload.layers.get(lw.l as usize) else {
                        return refuse("layer dgrad reductions missing");
                    };
                    let checked = plan.verify(&layout, context, &lw.roots, messages)?;
                    Some((plan, checked))
                } else {
                    None
                };
                let summary = verify_layer(ch, lw, Some(&subset), sources, dgrad.as_ref().map(|(p, v)| (p, v)), adjoint_rope.as_ref())?;
                let dgrad_end = dgrad.map_or_else(Vec::new, |(_, verified)| verified.model);
                Ok((summary, Some(subset), floor_end, head_claims, head_tail, interlayer_end, attention_numerator_end, layer_row_scale_end, mlp_up_end, dgrad_end, forward_operands))
            } else {
                Ok((verify_layer(ch, lw, None, Vec::new(), None, None)?, None, None, None, None, Vec::new(), Vec::new(), Vec::new(), None, Vec::new(), Vec::new()))
            }
        }).collect();
        let mut s = LayersB3Summary { backward_joins_checked: joined.is_some(), ..LayersB3Summary::default() };
        let mut subsets = Vec::new();
        let mut gradient_end = Vec::new();
        let mut head_claims = None;
        let mut head_tail = None;
        let mut interlayer_end = Vec::new();
        let mut attention_numerator_end = Vec::new();
        let mut layer_row_scale_end = Vec::new();
        let mut mlp_up_end = Vec::new();
        let mut dgrad_end = Vec::new();
        let mut forward_operands = Vec::new();
        for (layer, o) in outs.into_iter().enumerate() {
            let (x, subset, floor_end, head, tail, interlayer, attention, row_scale, mlp_up, dgrad, forward) = o?;
            if !forward.is_empty() {
                forward_operands.push((layer as u32, forward));
            }
            dgrad_end.extend(dgrad);
            subsets.extend(subset);
            gradient_end.extend(floor_end);
            interlayer_end.extend(interlayer);
            attention_numerator_end.extend(attention);
            layer_row_scale_end.extend(row_scale);
            mlp_up_end.extend(mlp_up);
            if head.is_some() {
                head_claims = head;
            }
            if tail.is_some() {
                head_tail = tail;
            }
            s.layers += 1;
            s.arms += x.arms;
            s.m0_reads += x.m0_reads;
            s.stacks += x.stacks;
            s.trees += x.trees;
            s.claims += x.claims;
            s.terms += x.terms;
            s.checked += x.checked;
            s.opening_bytes += x.opening_bytes;
        }
        if head_claims.is_some() != stage.is_some_and(|stage| stage.gradient_bridge.is_some()) {
            return refuse("layer 0 to H6 source openings did not run");
        }
        if head_tail.is_some() != joined.is_some() {
            return refuse("layer-7 consumption openings did not run");
        }
        if interlayer_end.len() != if joined.is_some() { INTERLAYER_VALUES } else { 0 } {
            return refuse("inter-layer consumption openings did not run");
        }
        if attention_numerator_end.len() != if attention.is_some() { NUMERATOR_HEADS } else { 0 } {
            return refuse("attention numerator openings did not run");
        }
        if layer_row_scale_end.len() != if row_scales.is_some() { ROW_SCALE_VALUES } else { 0 } {
            return refuse("layer row-scale openings did not run");
        }
        if mlp_up_end.len() != if mlp_up.is_some() { crate::tv::b3_mlp_up::UP_VALUES } else { 0 } {
            return refuse("MLP Up openings did not run");
        }
        if dgrad_end.len() != if dgrad_context.is_some() { NANO_DGRAD_MODEL_CLAIMS } else { 0 } {
            return refuse("layer dgrad reductions did not produce every model-weight opening");
        }
        Ok((s, LayerSourceOpenings {
            subsets, gradient_end, head_h6: head_claims, head_tail, interlayer_end, attention_numerator_end, layer_row_scale_end, mlp_up_end,
            dgrad_end, forward_operands,
        }))
    }

    /// 1 layer alone: its roots on `t`, then the layer on the chain forked
    /// there (as [`on_chain`] does for each layer of a section).
    pub fn verify_layer_at(t: &mut Transcript, w: &LayerB3Wire) -> Result<LayersB3Summary, Refused> {
        if w.l >= LAYERS_B3_N {
            return refuse(format!("layer {} of {LAYERS_B3_N}", w.l));
        }
        absorb_layer_roots(t, w.l, &w.roots);
        verify_layer(layers_b3_chain(t), w, None, Vec::new(), None, None)
    }

    /// Verify one layer's complete opening with the exact masked claims of the
    /// already-checked canonical weight-gradient GEMMs.
    pub fn verify_layer_for_wgrads(ch: Blake3Chain, w: &LayerB3Wire, subset: &NanoBr14WgradSubset) -> Result<LayersB3Summary, Refused> {
        verify_layer(ch, w, Some(subset), Vec::new(), None, None)
    }

    fn verify_layer(
        mut ch: Blake3Chain, w: &LayerB3Wire, subset: Option<&NanoBr14WgradSubset>,
        mut bridge_sources: Vec<LinClaim<E>>, dgrad: Option<(&DgradLayer, &VerifiedDgrads)>,
        rope_tables: Option<&RopeTables>,
    ) -> Result<LayersB3Summary, Refused> {
        let l = w.l;
        let at = |why: String| Refused { site: V4Site::Input, why: format!("{NAME_LAYERS_B3}: layer {l}: {why}") };
        let lay = layers_b3_layout_ops(l, &w.d_rows, w.op_fracs).map_err(at)?;
        let scheduled = if let Some(subset) = subset {
            if subset.indexed_outputs().map(|(row, _)| row).ne(nano_wgrad_scope_rows(Some(l))?) {
                return Err(at("weight-gradient outputs belong to a different producer".into()));
            }
            let (requests, default_slots) = nano_layer_wgrad_slots(&lay)?;
            let slots = dgrad.map_or(default_slots, |(plan, _)| plan.slots.clone());
            Some((subset, (requests, slots)))
        } else {
            None
        };
        let stacks = match &scheduled {
            Some((_, (_, slots))) => {
                let swiglu = w.adjoints.as_ref().is_some_and(|a| a.swiglu.is_some());
                layers_b3_stacks_for_reads_ex(&lay, slots, swiglu)
            }
            None => layers_b3_stacks(&lay),
        }.map_err(at)?;
        if w.stacks.len() != stacks.len() {
            return Err(at(format!("{} FT stacks on the wire, the layout owes {}", w.stacks.len(), stacks.len())));
        }
        let mut tile_claims = Vec::new();
        let out = if let Some((subset, (requests, slots))) = scheduled {
            let gemm = |row| subset.indexed_outputs().find_map(|(r, g)| (r == row).then_some(g))
                .ok_or_else(|| at(format!("missing verified weight-gradient row {row}")));
            let mut consumers = requests.iter().map(|request| request.layer_read(gemm(request.row)?)).collect::<Result<Vec<_>, _>>()?;
            if let Some((_, verified)) = dgrad {
                consumers.extend(verified.reads.iter().cloned());
            }
            let schedule = LayerCastReadSchedule::with_compiled_slots(&lay, &consumers, slots.clone()).map_err(at)?;
            let out = verify_layer_bwd_for_schedule(&mut ch, &lay, &w.pf, &schedule)
                .map_err(|r| Refused { site: r.site, ..at(r.why) })?;
            for (slot, star) in slots.iter().zip(&out.stars) {
                if let Some(request) = slot.consumer.and_then(|index| requests.get(index)) {
                    let gemm = gemm(request.row)?;
                    request.check_layer_m0(l, star, request.m0(gemm))?;
                    request.check_layer_tmul(&lay, slot, gemm)?;
                    let claim = match request.side {
                        WgradOperandSide::A => &gemm.tmul_a_claim,
                        WgradOperandSide::B => gemm.tmul_b_claim.as_ref().ok_or_else(|| at("missing tile multiplier claim".into()))?,
                    };
                    tile_claims.push(claim.canonical());
                }
            }
            if tile_claims.len() != requests.len() {
                return Err(at("the opening did not cover every scheduled weight-gradient consumer".into()));
            }
            if let Some((plan, verified)) = dgrad {
                plan.check_stars(&lay, &out.stars, verified)?;
                bridge_sources.extend(verified.claims.iter().cloned());
            }
            out
        } else {
            let rho2 = layers_b3_rho2(&mut ch, &lay);
            verify_layer_bwd_at(&mut ch, &lay, &w.pf, &LAYER_SCOPE, &rho2).map_err(|r| Refused { site: r.site, ..at(r.why) })?
        };
        let want = layers_b3_lookups(&lay).map_err(at)?;
        let got = out.lookups();
        if got.len() != want.len() || got.iter().zip(&want).any(|(a, b)| **a != *b) {
            return Err(at("the verified lookups differ from the layout's".into()));
        }
        let mut tabs = out.tables.clone();
        tabs.push(lay.range_table());
        if tabs != layers_b3_tables(&lay) {
            return Err(at("the verified tables differ from the layout's".into()));
        }
        let mut souts = Vec::with_capacity(stacks.len());
        let (mut lu_sum, mut star_sum, mut checked) = (E::zero(), E::zero(), out.scoped);
        for (s, pr) in stacks.iter().zip(&w.stacks) {
            let bad: RefCell<Option<String>> = RefCell::new(None);
            let leaf = |u: usize, z: &[E]| {
                s.leaf(&out, u, z).unwrap_or_else(|e| {
                    bad.borrow_mut().get_or_insert(e);
                    FtmLeaf { public: Public::Num(E::zero()), private_const: E::zero(), private_terms: Vec::new() }
                })
            };
            let so = verify_ft_stack_masked(s.n_trees(), s.depth, &s.geom, pr, &leaf, &mut ch)
                .map_err(|r| at(format!("FT stack depth {} ({} trees): {}: {}", s.depth, s.n_trees(), r.name, r.why)))?;
            let leaf_err = bad.borrow_mut().take();
            if let Some(e) = leaf_err {
                return Err(at(format!("FT stack depth {} leaf: {e}", s.depth)));
            }
            if s.star() {
                star_sum += so.blinded_sum;
            } else {
                lu_sum += so.blinded_sum;
            }
            checked += so.checked;
            souts.push(so);
        }
        if !lu_sum.is_zero() {
            return Err(at("LogUp: the blinded sums of the FT stacks do not total 0".into()));
        }
        if !star_sum.is_zero() {
            return Err(at("LayerCastYStar: the blinded sums of the LogUp* stacks do not total 0".into()));
        }
        let mut claims = layers_b3_claims(&out, &stacks, &souts);
        if let Some(proofs) = &w.adjoints {
            let tables = rope_tables.ok_or_else(|| at("RoPE table checks were not supplied".into()))?;
            use crate::tv::b3_rms_vjp::VjpPlan;
            bridge_sources.extend(VjpPlan::new(&lay)?.verify(&ch.digest(), &proofs.rms)?);
            bridge_sources.extend(SoftmaxVjp::nano(&lay)?.verify(&mut ch, &proofs.softmax)?);
            for (query, proof) in [true, false].into_iter().zip(&proofs.rope) {
                bridge_sources.extend(RopeVjp::nano(&lay, query)?.verify(tables, &lay, &mut ch, proof)?);
            }
            if let Some(proof) = &proofs.swiglu {
                bridge_sources.extend(crate::tv::b3_swiglu_products::verify_products(&mut ch, &lay, proof)?);
            }
        }
        if !tile_claims.is_empty() || !bridge_sources.is_empty() {
            claims.extend(bridge_sources);
            claims.extend(tile_claims);
            claims.sort_by_cached_key(LinClaim::encode);
        }
        if check_forms_in(OpeningKind::Layer, &claims).is_none() {
            return Err(at("claims off the Layer opening forms".into()));
        }
        if claims.len() as u64 + 3 > N_BOUND_LAYER {
            return Err(at(format!("{} claims past the layer bound", claims.len())));
        }
        let vlin = claims.iter().map(head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        let (st, cs) = layers_b3_c2p(l, &[w.roots[0], w.pf.o2_root, w.roots[1], w.roots[2]]);
        let none: Vec<Vec<VClaim>> = (0..cs.len()).map(|_| Vec::new()).collect();
        run_layer_lin(&mut ch, &st, &SETTLED, &cs, &none, &vlin, &w.opening).map_err(|e| at(format!("C2' opening {{1, 2, 3, 4}}: {e:?}")))?;
        Ok(LayersB3Summary {
            layers: 1,
            arms: out.args.len(),
            m0_reads: out.stars.len(),
            stacks: stacks.len(),
            trees: stacks.iter().map(LayerStack::n_trees).sum(),
            claims: claims.len(),
            terms: claims.iter().map(|c| c.terms.len()).sum(),
            checked: checked + claims.len(),
            opening_bytes: w.opening.len(),
            backward_joins_checked: false,
        })
    }
}
