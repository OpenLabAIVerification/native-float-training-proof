//! TV M1 (DEV, not of record): the composed backward of 1 training step at
//! `O_end` (sprint spec 2.3 (e), 2.4, 2.5; ruling D-S3).
//!
//! D-s: a gradient slot `g_W` of oracle 6 is never sent. After `BR14`, the
//! `msc/root6` frame and the P2 of every layer, the verifier takes the point
//! of the unit (squeezed under `tv/ds_rho`, the point of its own upstream
//! claim, or the point of the tied split), runs the masked unit at the public
//! input claim `c_in` (0, or the tied split scalar `+-a_scat`), absorbs the
//! masked finals under `sc/finals`, and closes the unit with 1 linear claim:
//! the round blocks plus `-w g_W(rho)` (and the split pad) equal `sigma`.
//!
//! Constant-shift form (b): the prover shifts every round message by
//! `eps (c_in - C) / 2^(j+1)`, `C = 2^s g_W(rho)` the true sum, so the claim
//! weight is `w = eps 2^s 2^-k`. It is 0 only at `eps = 0`, `Pr = 1 / p^3`.
//!
//! Every position (slot, head sub-slot, frame cell, point, unit order) comes
//! from the statement and the verified closings, never from the proof.
//! [`DsRun`] takes the units of [`ds_schedule`] in order, each once; the
//! masked finals are owed to their receivers ([`DsLedger`]).
use super::bwd_head::{self, LossMask};
use super::*;
use crate::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, pe_shapes_opts, BoundarySlot, PeGeo, PeOpts};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain, Tag};
use crate::fasr_next::msc;
use crate::fasr_next::site::{self, Site};
use crate::fasr_next::tags::{MSC_ROOT6, SC_FINALS};
use crate::goldilocks::{lift, Ext as E, Goldilocks};
use crate::resident::reduce::masked_arm::MaskedOut;
use crate::resident::reduce::masked_port as mp;
use crate::skel::full::{Phase, Sched};
use crate::skel::mask_slot::{HeadGeo, NANO_HEAD_ROUNDS};
use crate::skel::msc_prove::{block_cells, schedule_ks_dims, SchedDims};
use crate::skel::v4v::masked_arm::{verify_unit, MaskedUnit};
use ark_ff::{Field, One, Zero};

/// Tag of a fresh D-s point on `t`: `log_size` squeezes per unit.
pub const DS_RHO: Tag = Tag::new(b"tv/ds_rho");

pub const NAME_DS_ORDER: &str = "D-s point drawn before msc/root6 and the P2 of every layer";
pub const NAME_DS_ROOT6: &str = "msc/root6 not absorbed in its place";
pub const NAME_DS_ROOT6_BIND: &str = "msc/root6 token not of the statement's root";
pub const NAME_DS_WEIGHT: &str = "D-s slot term has weight 0";
pub const NAME_DS_SLOT: &str = "D-s closing term off its gradient slot or its frame";
pub const NAME_DS_FRAME: &str = "D-s blocks out of their msc frame";
pub const NAME_DS_SHAPE: &str = "D-s unit shape";
pub const NAME_DS_POINT: &str = "D-s point not of the unit's source";
pub const NAME_DS_SCHEDULE: &str = "D-s unit off the frozen schedule";
pub const NAME_DS_TIE: &str = "D-s mask group not read exactly its count";
pub const NAME_DS_UNBOUND: &str = "D-s final not bound into its receiver";
pub const NAME_DS_TWICE: &str = "D-s unit or final taken twice";
pub const NAME_BWD_DESIGN: &str = "backward unit in a statement without the bwd design at 0xF4 or 0xF5";
pub const NAME_BWD_LAYOUT: &str = "backward layout not registered";
pub const NAME_BWD_SLOTS: &str = "the 2 backward-slot builders differ";
pub const NAME_BWD_COUNT: &str = "O_end claim count differs from the backward schedule";
pub const NAME_GRAD_CLEAR: &str = "single claim on a backward slot in a private-weights statement";
pub const NAME_GRAD_UNMASKED: &str = "linear claim reads a backward slot with no mask term";
pub const NAME_LIN_ZERO: &str = "linear term with coefficient 0";
pub const NAME_LAYER_BWD_ORACLE: &str = "chained layer claim off the layer main oracle";
pub const NAME_PE_DIMS: &str = "layout dims differ from the PD dims";
pub const NAME_BWD_ROUTE: &str = "layer design bwd: the composed step runs at 0xF4 or 0xF5 only";
pub const NAME_BWD_MODE: &str = "layer design bwd takes C2' mode 7 (private weights) only";
pub const NAME_BWD_PAYLOAD: &str = "layer design bwd: backward section missing or undecodable";
pub const NAME_BWD_SHAPE: &str = "layer design bwd at a layout other than PE(1, 256, 8) or PE(1, 256, 2)";

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CLAIM_FROM_PROOF: std::cell::Cell<Option<E>> = const { std::cell::Cell::new(None) };
    static SKIP_BIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_FINALS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Verifier mutants of D-s; each lives until the guard drops.
#[cfg(any(test, feature = "test-support"))]
pub struct DsMutant;

#[cfg(any(test, feature = "test-support"))]
impl DsMutant {
    /// F-val (a): the claimed sum `c` comes from the proof; no slot term.
    pub fn claim_from_proof(c: E) -> Self {
        CLAIM_FROM_PROOF.with(|x| x.set(Some(c)));
        DsMutant
    }
    /// F-val (b): the D-s finals are not bound into their receivers.
    pub fn skip_bind() -> Self {
        SKIP_BIND.with(|x| x.set(true));
        DsMutant
    }
    /// CC-46: the masked finals are not absorbed after the unit.
    pub fn skip_finals() -> Self {
        SKIP_FINALS.with(|x| x.set(true));
        DsMutant
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for DsMutant {
    fn drop(&mut self) {
        CLAIM_FROM_PROOF.with(|x| x.set(None));
        SKIP_BIND.with(|x| x.set(false));
        SKIP_FINALS.with(|x| x.set(false));
    }
}

fn claim_from_proof() -> Option<E> {
    #[cfg(any(test, feature = "test-support"))]
    return CLAIM_FROM_PROOF.with(|x| x.get());
    #[cfg(not(any(test, feature = "test-support")))]
    None
}

fn skip_bind() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SKIP_BIND.with(|x| x.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

fn skip_finals() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SKIP_FINALS.with(|x| x.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

// ---- the schedule and the slots

/// The statement scale of a wgrad's activation operand: `g_W = 2^-s A^T G`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleOf {
    One,
    /// `s_a_n1` (`wq`, `wk`, `wv`).
    AttnNorm,
    /// `s_a_normed` (`gate`, `up`).
    MlpNorm,
    /// `s_a_h_op` (`down`).
    HiddenOp,
}

/// The wgrad operand scales; the statement binds them, never the proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsScales {
    pub s_a_n1: i32,
    pub s_a_normed: i32,
    pub s_a_h_op: i32,
}

impl DsScales {
    pub fn of(&self, s: ScaleOf) -> i32 {
        match s {
            ScaleOf::One => 0,
            ScaleOf::AttnNorm => self.s_a_n1,
            ScaleOf::MlpNorm => self.s_a_normed,
            ScaleOf::HiddenOp => self.s_a_h_op,
        }
    }
}

/// What a D-s unit sums (the Lane 3 and 4 units, `f` the masked finals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsKind {
    /// `sum_s A G` over the tokens (`k = ns`, degree 2): `f0 f1`.
    Wgrad(ScaleOf),
    /// `grad_gamma` over `(c, r)` (`k = nm + ns`, degree 3): `eq(rho, c) f0 f1`.
    Gain,
    /// `drms_dot_i` over `(c, r)` (`k = nm + ns`, degree 3): `eq(rho, r) f0 f1`;
    /// `avg`: the columns at 1/2, so `C = 2^-nm drms_dot(rho)`.
    Dot { avg: bool },
    /// `ce_denom` over the vocabulary (`k = nv`, degree 2, 1 final): `f0`.
    CeDenom,
    /// `tgt` over the target rows (`k = ns`, degree 2, 1 final): `K f0`.
    Tgt,
    /// The scatter leg of the tied `g_embedding`, at claim `a_scat`.
    Scatter,
    /// The head `dU` leg of the tied `g_embedding`, at claim `-a_scat`.
    HeadDu,
}

/// Where the point of a unit comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointSource {
    /// Squeezed under [`DS_RHO`] at the unit.
    Fresh,
    /// The point of the verifier's own upstream claim (never a wire value).
    Given,
    /// The point of the tied split (the scatter leg's).
    Split,
}

impl DsKind {
    /// `(rounds, base degree, masked finals)` at the dims.
    pub fn rounds(self, g: &PeGeo) -> (usize, usize, usize) {
        let (nm, ns, nv) = (g.n_model as usize, g.log_seq() as usize, g.n_vocab as usize);
        match self {
            DsKind::Wgrad(_) | DsKind::Scatter | DsKind::HeadDu => (ns, 2, 2),
            DsKind::Gain | DsKind::Dot { .. } => (nm + ns, 3, 2),
            DsKind::CeDenom => (nv, 2, 1),
            DsKind::Tgt => (ns, 2, 1),
        }
    }

    pub fn source(self) -> PointSource {
        match self {
            DsKind::Wgrad(_) | DsKind::Gain | DsKind::Scatter => PointSource::Fresh,
            DsKind::Dot { .. } | DsKind::CeDenom | DsKind::Tgt => PointSource::Given,
            DsKind::HeadDu => PointSource::Split,
        }
    }

    /// `log2` of the point arity; `None`: the (sub-)slot's own log (wgrad).
    pub fn point_log(self, g: &PeGeo) -> Option<u32> {
        match self {
            DsKind::Wgrad(_) => None,
            DsKind::Gain => Some(g.n_model),
            DsKind::Dot { .. } | DsKind::CeDenom => Some(g.log_seq()),
            DsKind::Tgt => Some(g.n_vocab + g.log_seq()),
            DsKind::Scatter | DsKind::HeadDu => Some(g.log_embed()),
        }
    }

    /// `s` of `C = 2^s g_W(rho)`.
    pub fn scale_pow2(self, sc: &DsScales, g: &PeGeo) -> i32 {
        match self {
            DsKind::Wgrad(s) => sc.of(s),
            DsKind::Dot { avg: true } => -(g.n_model as i32),
            _ => 0,
        }
    }
}

/// 1 D-s unit: its slot, head sub-slot, sum, and the layer whose receivers
/// take its finals (`None`: the head space).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsSpec {
    pub slot: String,
    /// `(h, n)`: sub-slot `h` of `n` equal head blocks (`n = 1`: the slot).
    pub head: (u32, u32),
    pub kind: DsKind,
    pub layer: Option<u32>,
}

impl DsSpec {
    /// The unit's name, unique in the schedule.
    pub fn name(&self) -> String {
        match self.kind {
            DsKind::Scatter => format!("{}.scatter", self.slot),
            DsKind::HeadDu => format!("{}.du", self.slot),
            _ if self.head.1 > 1 => format!("{}.h{}", self.slot, self.head.0),
            _ => self.slot.clone(),
        }
    }
    /// Masked finals of the unit, 1 group each.
    pub fn finals(&self) -> usize {
        match self.kind {
            DsKind::CeDenom | DsKind::Tgt => 1,
            _ => 2,
        }
    }
    /// The receiver layer of each final, in atom order: the scatter's
    /// one-hot final is the head's, its `grad_x0` final is layer 0's.
    pub fn final_layers(&self) -> Vec<Option<u32>> {
        match self.kind {
            DsKind::Scatter => vec![None, Some(0)],
            _ => vec![self.layer; self.finals()],
        }
    }
}

/// The D-s units of an M1 step in the frozen order, the verifier's reverse
/// pass (P4 runs `L-1 .. 0`, a layer's units only while it is open): the head
/// (`ce_denom`, `tgt`, `drms_dot_2L`, `g_final_norm`); per layer `l` from
/// `L-1` down, the MLP module (`drms_dot_2l+1`, `down`, `gate`, `up`), then
/// `g_mlp_norm_l`, then the attention module (`drms_dot_2l`, then `wo`, `wq`
/// per query head, then `wk`, `wv` per KV head), then `g_attn_norm_l`; then
/// the tied `g_embedding` split (scatter while layer 0 is open, then `dU`).
/// Nano at `L = 8`: 142 units with the gains, 125 without.
pub fn ds_schedule(g: &PeGeo, gains: bool) -> Vec<DsSpec> {
    let (nq, nkv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
    let u = |slot: String, head: (u32, u32), kind: DsKind, layer: Option<u32>| DsSpec { slot, head, kind, layer };
    let avg = DsKind::Dot { avg: true };
    let mut v = vec![
        u("ce_denom".into(), (0, 1), DsKind::CeDenom, None),
        u("tgt".into(), (0, 1), DsKind::Tgt, None),
        u(format!("drms_dot_{}", 2 * g.layers), (0, 1), DsKind::Dot { avg: false }, None),
    ];
    if gains {
        v.push(u("g_final_norm".into(), (0, 1), DsKind::Gain, None));
    }
    for l in (0..g.layers).rev() {
        let at = Some(l);
        v.push(u(format!("drms_dot_{}", 2 * l + 1), (0, 1), avg, at));
        v.push(u(format!("g_down_{l}"), (0, 1), DsKind::Wgrad(ScaleOf::HiddenOp), at));
        v.push(u(format!("g_gate_{l}"), (0, 1), DsKind::Wgrad(ScaleOf::MlpNorm), at));
        v.push(u(format!("g_up_{l}"), (0, 1), DsKind::Wgrad(ScaleOf::MlpNorm), at));
        if gains {
            v.push(u(format!("g_mlp_norm_{l}"), (0, 1), DsKind::Gain, at));
        }
        v.push(u(format!("drms_dot_{}", 2 * l), (0, 1), avg, at));
        for h in 0..nq {
            v.push(u(format!("g_wo_{l}"), (h, nq), DsKind::Wgrad(ScaleOf::One), at));
            v.push(u(format!("g_wq_{l}"), (h, nq), DsKind::Wgrad(ScaleOf::AttnNorm), at));
        }
        for h in 0..nkv {
            v.push(u(format!("g_wk_{l}"), (h, nkv), DsKind::Wgrad(ScaleOf::AttnNorm), at));
            v.push(u(format!("g_wv_{l}"), (h, nkv), DsKind::Wgrad(ScaleOf::AttnNorm), at));
        }
        if gains {
            v.push(u(format!("g_attn_norm_{l}"), (0, 1), DsKind::Gain, at));
        }
    }
    v.push(u("g_embedding".into(), (0, 1), DsKind::Scatter, None));
    v.push(u("g_embedding".into(), (0, 1), DsKind::HeadDu, None));
    v
}

/// `log2` cells of a backward slot from the dims alone (the 2nd builder).
/// `tgt` cells are `s V + v`: its low `n_vocab` variables are the vocabulary.
pub fn ds_slot_log(g: &PeGeo, slot: &str) -> Option<u32> {
    match slot {
        "g_embedding" => return Some(g.log_embed()),
        "g_final_norm" => return Some(g.n_model),
        "tgt" | "dlogits" | "ce_probs" => return Some(g.log_seq() + g.n_vocab),
        "ce_denom" => return Some(g.log_seq()),
        "normed_final" => return Some(g.log_seq() + g.n_model),
        _ => {}
    }
    if let Some(i) = slot.strip_prefix("grad_x_") {
        return (1..=g.layers).contains(&i.parse::<u32>().ok()?).then(|| g.log_seq() + g.n_model);
    }
    if let Some(i) = slot.strip_prefix("drms_dot_") {
        return (i.parse::<u32>().ok()? <= 2 * g.layers).then(|| g.log_seq());
    }
    let (name, l) = slot.strip_prefix("g_")?.rsplit_once('_')?;
    if l.parse::<u32>().ok()? >= g.layers {
        return None;
    }
    match name {
        "gate" | "up" | "down" => Some(g.log_mlp()),
        "wq" | "wo" => Some(g.log_wqo()),
        "wk" | "wv" => Some(g.log_wkv()),
        "attn_norm" | "mlp_norm" => Some(g.n_model),
        _ => None,
    }
}

/// Head `h` of `n` equal blocks of the slot at `(offset, log_size)`: the top
/// `log2 n` variables of the slot are the head.
pub fn sub_slot(offset: u64, log_size: u32, (h, n): (u32, u32)) -> Option<(u64, u32)> {
    if n == 0 || !n.is_power_of_two() || h >= n {
        return None;
    }
    let sub = log_size.checked_sub(n.trailing_zeros())?;
    Some((offset + (u64::from(h) << sub), sub))
}

/// Is `name` a slot of the backward only (`g_*`, `tgt`, `drms_dot_i`,
/// `ce_denom`, a committed `loss_mask`, and the chained `grad_x_l`,
/// `dlogits`, `normed_final`, `ce_probs`)? The C-6 gate reads the table's
/// `private` flag, which also covers any slot that is not a forward one.
pub fn is_bwd_slot(name: &str) -> bool {
    name.starts_with("g_")
        || name == "tgt"
        || name.starts_with("drms_dot_")
        || name == "ce_denom"
        || name == "loss_mask"
        || name.starts_with("grad_x_")
        || matches!(name, "dlogits" | "normed_final" | "ce_probs")
}

/// The slot options of a design: `bwd` is G-b (gains unfolded); rung C3 has
/// no bit, so no design selects it.
pub fn bwd_opts(design: Option<LayerDesign>) -> PeOpts {
    if design.is_some_and(|d| d.0 & crate::skel::LD_BWD != 0) {
        PeOpts::M1_BWD
    } else {
        PeOpts::FWD
    }
}

/// The registered layout of `(B, S, L)` at the design's slot options, with
/// the chained slots and B3 region at `0xB8`/`0xB9`; for a design without
/// `bwd` it equals [`pe_layout`].
pub fn pe_layout_for(shape: (u32, u32, u32), design: Option<LayerDesign>) -> Option<((u32, u32), (u32, u32))> {
    let chain = design.is_some_and(|d| zkml_verifier::fasr_next::is_m1_chain_design(d.0));
    pe_shapes_opts(shape, crate::fasr_next::c2p_verify::v4::PeOptsEx { pe: bwd_opts(design), chain })
}

/// The file route takes a `bwd` design (`full,c2p,bwd`) at 0xF4 and 0xF5
/// only: the composed step verifier (`v4drv::bwd_section`). Elsewhere it is
/// refused by name, never verified as a forward proof.
pub fn route_ok(stages: crate::skel::Stages, stmt_version: u8) -> Result<(), String> {
    if stages.bwd && !(stages.full && stages.c2p && zkml_verifier::fasr_next::is_part_f(stmt_version)) {
        return Err(NAME_BWD_ROUTE.into());
    }
    Ok(())
}

/// The layouts the composed step verifier takes: Llama Nano 8M at `S = 256`,
/// `L = 8` or `L = 2`.
pub fn bwd_shape_ok(shape: (u32, u32, u32)) -> bool {
    matches!(shape, (1, 256, 8) | (1, 256, 2))
}

/// `NAME_PE_DIMS`: the PD dims `[L, S, d, H, KV, d_h, d_ff]` against the
/// dims the layout of `(B, S, L)` is derived from.
pub fn check_pe_dims(shape: (u32, u32, u32), pd: [u32; 7]) -> Result<(), Refused> {
    let Some(g) = PeGeo::of_shape(shape) else {
        return no(V4Site::Shape, format!("{NAME_LAYOUT}: PE{shape:?}"));
    };
    let p = |n: u32| 1u32.checked_shl(n).unwrap_or(0);
    let want = [g.layers, g.seq, p(g.n_model), p(g.q_heads_log), p(g.kv_heads_log), p(g.n_head_dim), p(g.n_ff)];
    if site::check(Site::PeDims, pd == want).is_none() {
        return no(V4Site::Shape, format!("{NAME_PE_DIMS}: PD {pd:?}, layout {want:?}"));
    }
    Ok(())
}

/// `O_end` claim counts `(model, boundary, linear)` of an M1 step: lane 2's
/// schedule with the backward weight DS list, the head claims, then 1
/// linear claim per D-s unit.
pub fn bwd_lin_want(g: &PeGeo, gains: bool, n_head: usize) -> (usize, usize, usize) {
    let (n_q, n_kv) = (1usize << g.q_heads_log, 1usize << g.kv_heads_log);
    let mut w = crate::skel::v4drv::private_schedule_ex(g.layers, n_q, n_kv, true);
    w.2 += n_head + ds_schedule(g, gains).len();
    w
}

/// The weight-DS schedule dims of a layout.
pub fn sched_dims_of(g: &PeGeo) -> SchedDims {
    sched_dims(g)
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

// ---- the D-s unit

/// Round degrees of a D-s unit of `k` rounds: `base`, and `base + 1` in the
/// last `groups` rounds (1 per masked final, as Lane 3's `degs_with_raise`).
pub fn ds_degs(k: usize, base: usize, groups: usize) -> (Vec<usize>, Vec<usize>) {
    let ts: Vec<usize> = (0..groups.min(k)).map(|g| k - 1 - g).collect();
    let mut degs = vec![base; k];
    for &t in &ts {
        degs[t] = base + 1;
    }
    (degs, ts)
}

/// Constant-shift form (b): `w = eps 2^s 2^-k`. `None` off the cached range.
pub fn ds_weight(eps: E, scale_pow2: i32, k: usize) -> Option<E> {
    if k >= 64 || scale_pow2.unsigned_abs() >= 1024 {
        return None;
    }
    let inv = lift(Goldilocks::from(1u64 << k)).inverse()?;
    let s = if scale_pow2 == 0 { E::one() } else { lift(crate::wide::pow2::<Goldilocks>(scale_pow2)) };
    Some(eps * s * inv)
}

/// `phi(point, finals)` of a unit (the closing relation of Lanes 3 and 4).
fn ds_phi(kind: DsKind, rho: &[E], nm: usize, nv: usize, mask: &LossMask, p: &[E], f: &[E]) -> E {
    let eq = bwd_head::eq_mle;
    match kind {
        DsKind::Wgrad(_) | DsKind::Scatter | DsKind::HeadDu => f[0] * f[1],
        DsKind::Gain => eq(rho, &p[..nm]) * f[0] * f[1],
        DsKind::Dot { avg: true } => {
            let half = lift(Goldilocks::from(2u64)).inverse().unwrap_or_else(E::zero);
            let at: Vec<E> = std::iter::repeat_n(half, nm).chain(rho.iter().copied()).collect();
            eq(&at, p) * f[0] * f[1]
        }
        DsKind::Dot { avg: false } => eq(rho, &p[nm..]) * f[0] * f[1],
        DsKind::CeDenom => f[0],
        DsKind::Tgt => bwd_head::tgt_kernel(mask, &rho[nv..], p).unwrap_or_else(E::zero) * f[0],
    }
}

/// The masked unit on `ch` at `claim`, then its finals under `sc/finals` in
/// atom order (the prover's `absorb_ext(SC_FINALS, finals)` after the unit),
/// so no later challenge is fixed before the finals (CC-46).
pub fn ds_core<F: FsChain>(
    ch: &mut F,
    claim: E,
    degs: &[usize],
    ts: &[usize],
    unit: &MaskedUnit,
    phi: impl Fn(&[E], &[E]) -> E,
) -> Result<MaskedOut, Refused> {
    let out = verify_unit(ch, true, claim, degs, ts, unit, phi)?;
    if !skip_finals() {
        absorb_ext(ch, SC_FINALS, unit.finals);
    }
    Ok(out)
}

/// The split pad term `weight m` on the 4-cell group at `cell` (`kappa = 1`,
/// the point and tail of Lane 4's `scalar_group_term`).
fn split_term(cell: u64, weight: E) -> Result<msc::LinTerm<E>, Refused> {
    home_term(ORACLE_BOUNDARY, cell, weight)
}

/// `(z1, z2, tail)` of a 4-cell scalar group read as 1 extension element.
fn group_point() -> Result<(E, E, E), Refused> {
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let bad = || Refused { site: V4Site::Statement, why: "split pad: 1 + X^i not invertible".into() };
    let z1 = x * (one + x).inverse().ok_or_else(bad)?;
    let z2 = x2 * (one + x2).inverse().ok_or_else(bad)?;
    Ok((z1, z2, (one + x) * (one + x2)))
}

/// The term `weight m` on the 4-cell group at `cell` of `oracle`.
pub(crate) fn home_term(oracle: u32, cell: u64, weight: E) -> Result<msc::LinTerm<E>, Refused> {
    let (z1, z2, tail) = group_point()?;
    Ok(msc::LinTerm { oracle, offset: cell, log_size: 2, point: vec![z1, z2], coef: weight * tail })
}

/// [`home_term`] as its 2 half groups, for a claim with no other term.
pub(crate) fn home_halves(oracle: u32, cell: u64, weight: E) -> Result<[msc::LinTerm<E>; 2], Refused> {
    let (z1, z2, tail) = group_point()?;
    let w = weight * tail;
    let half = |at: u64, c: E| msc::LinTerm { oracle, offset: at, log_size: 1, point: vec![z1], coef: c };
    Ok([half(cell, w * (E::one() - z2)), half(cell + 2, w * z2)])
}

/// A closing of the chained verifier into `Lambda`: the form checks, then
/// the claim in RPCS-V's type, whose bytes must equal the canonical encoding.
pub(crate) fn push_lin(v: &mut V4Verifier, c: &msc::LinClaim<E>) -> Result<(), Refused> {
    let canon = c.canonical();
    clear_site();
    if msc::check_forms(std::slice::from_ref(&canon)).is_none() {
        return no(V4Site::Input, format!("linear claim form: {}", last_site()));
    }
    let mut terms = Vec::with_capacity(canon.terms.len());
    for t in &canon.terms {
        let point = t.point.iter().map(|x| to_gf(*x)).collect::<Result<Vec<_>, _>>()?;
        terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: to_gf(t.coef)? });
    }
    let lc = LinClaim { terms, value: to_gf(canon.value)? };
    if live_e1() && lc.bytes() != canon.encode() {
        return no(V4Site::Input, NAME_LIN_ENC);
    }
    v.lin_claim(lc)
}

/// A chained layer claim (oracle 1) in its canonical form, after the form
/// checks of a layer opening; it waits for the layer C2'.
pub(crate) fn layer_lin(c: &msc::LinClaim<E>) -> Result<msc::LinClaim<E>, Refused> {
    let canon = c.canonical();
    clear_site();
    if msc::check_forms_in(msc::OpeningKind::Layer, std::slice::from_ref(&canon)).is_none() {
        return no(V4Site::Input, format!("layer linear claim form: {}", last_site()));
    }
    Ok(canon)
}

/// A chained layer claim in RPCS-V's type for the layer C2', after
/// [`layer_lin`]; its bytes must equal the canonical encoding.
#[cfg(feature = "field_k3")]
pub(crate) fn layer_gf(c: &msc::LinClaim<E>) -> Result<LinClaim, Refused> {
    let canon = layer_lin(c)?;
    let mut terms = Vec::with_capacity(canon.terms.len());
    for t in &canon.terms {
        let point = t.point.iter().map(|x| to_gf(*x)).collect::<Result<Vec<_>, _>>()?;
        terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: to_gf(t.coef)? });
    }
    let lc = LinClaim { terms, value: to_gf(canon.value)? };
    if lc.bytes() != canon.encode() {
        return no(V4Site::Input, NAME_LIN_ENC);
    }
    Ok(lc)
}

fn to_gf(x: E) -> Result<cv::gf::E, Refused> {
    let mut b = vec![0u8; 8 * E::DEGREE];
    x.write_le(&mut b);
    cv::gf::E::from_bytes(&b).ok_or_else(|| Refused { site: V4Site::Statement, why: "version 4 is GF(p^3)".into() })
}

/// Proof that `msc/root6` is on `t` in its place (O-D1: right after `BR14`,
/// before any P2), with the root it framed. Only [`absorb_root6`] builds it.
#[derive(Debug)]
pub struct Root6 {
    root: [u8; 32],
}

impl Root6 {
    pub fn root(&self) -> &[u8; 32] {
        &self.root
    }
}

/// Private weights: frame `msc/root6` on `ch` right after `BR14`, before any
/// P2 (`None` in the open profile, which has no root to frame).
pub fn absorb_root6<F: FsChain>(v: &V4Verifier, ch: &mut F) -> Result<Option<Root6>, Refused> {
    let Some(root) = v.msc_root6() else {
        return Ok(None);
    };
    let at = v.head == Head::Br14 && (0..v.sched.layers()).all(|l| v.sched.phase(l) == Some(Phase::Installed));
    if site::check(Site::DsRhoOrder, at).is_none() {
        return no(V4Site::TranscriptOrder, format!("{NAME_DS_ROOT6}: at {:?}", v.head));
    }
    ch.absorb(MSC_ROOT6, &root);
    Ok(Some(Root6 { root }))
}

/// D-s order (F-03): private weights need `msc/root6`; every layer ran its P2;
/// each receiver layer of the unit is still open (P2 or begun).
pub fn ds_order(s: &Sched, private: bool, root6: bool, layers: &[u32]) -> Result<(), String> {
    if private && !root6 {
        return Err("msc/root6 not absorbed".into());
    }
    if let Some(l) = (0..s.layers()).find(|&l| s.phase(l) == Some(Phase::Installed)) {
        return Err(format!("layer {l} has no P2"));
    }
    for &l in layers {
        match s.phase(l as usize) {
            Some(Phase::P2 | Phase::Begun) => {}
            p => return Err(format!("receiver layer {l} is {p:?}")),
        }
    }
    Ok(())
}

/// F-11: a head unit at a given point (`ce_denom`, `tgt`, `drms_dot_2L`) runs
/// at the top of the reverse pass, before any layer is deferred or done.
pub fn head_open(s: &Sched) -> Result<(), String> {
    match (0..s.layers()).find(|&l| matches!(s.phase(l), Some(Phase::Deferred | Phase::Done))) {
        Some(l) => Err(format!("head point after layer {l} closed")),
        None => Ok(()),
    }
}

/// The D-s blocks and scalar groups of 1 proof in the O_end mask slot: blocks
/// from the first cell after the head frame, each aligned to its own size
/// (16 or 32 cells), below the backward scalar region; scalar groups from the
/// bottom of that region up ([`HeadGeo::bwd_scal_region`]).
#[derive(Clone, Debug)]
pub struct DsFrames {
    lo: u64,
    cur: u64,
    hi: u64,
    scal_lo: u64,
    scal_cur: u64,
    scal_hi: u64,
    blocks: Vec<msc::TieGroup>,
    scalars: Vec<msc::TieGroup>,
}

impl DsFrames {
    /// `head_end`: the head rounds of the frame (a constant, never the proof's).
    pub fn new(geo: &HeadGeo, head_end: u64) -> Result<Self, String> {
        let lo = geo.round_cell(head_end, 0);
        let (scal_lo, scal_hi) = geo.bwd_scal_region(head_end)?;
        Ok(DsFrames { lo, cur: lo, hi: scal_lo, scal_lo, scal_cur: scal_lo, scal_hi, blocks: Vec::new(), scalars: Vec::new() })
    }

    /// Cell 0 of 1 block per round degree, in order; refused past the region.
    pub fn alloc_blocks(&mut self, degs: &[usize]) -> Result<Vec<u64>, String> {
        let mut out = Vec::with_capacity(degs.len());
        for &d in degs {
            let n = block_cells(d)? as u64;
            let at = self.cur.div_ceil(n) * n;
            if at + n > self.hi {
                return Err(format!("D-s frame overflow: block of {n} cells at {at}, region ends at {}", self.hi));
            }
            self.blocks.push(msc::TieGroup { offset: at, len: n, reads: 1 });
            out.push(at);
            self.cur = at + n;
        }
        Ok(out)
    }

    /// Cell 0 of 1 scalar group read by `reads` claims (1, or 2 for a split pad).
    pub fn alloc_scalar(&mut self, reads: u32) -> Result<u64, String> {
        let at = self.scal_cur;
        if !(1..=2).contains(&reads) || at + 4 > self.scal_hi {
            return Err(format!("D-s scalar overflow: group at {at}, region ends at {}", self.scal_hi));
        }
        self.scalars.push(msc::TieGroup { offset: at, len: 4, reads });
        self.scal_cur = at + 4;
        Ok(at)
    }

    /// CopyTie over both whole regions, allocated or not: every term in a
    /// region lies in 1 of its groups (none if it has no group), and every
    /// group is read by exactly its count of claims.
    pub fn check_ties(&self, list: &[msc::TieReads]) -> Option<()> {
        let end = |at: u64, log: u32| at.saturating_add(1u64.checked_shl(log).unwrap_or(u64::MAX));
        for ((lo, hi), groups) in [((self.lo, self.hi), &self.blocks), ((self.scal_lo, self.scal_hi), &self.scalars)] {
            if groups.is_empty() {
                let hit = list.iter().flatten().any(|&(at, log)| at < hi && lo < end(at, log));
                site::check(Site::CopyTie, !hit)?;
            } else {
                msc::check_tie_reads((lo, hi), groups, list)?;
            }
        }
        Some(())
    }
}

/// 1 verified D-s unit: its closing claim and what its receivers take.
#[derive(Clone, Debug)]
pub struct DsClosing {
    pub spec: DsSpec,
    pub offset: u64,
    pub log_size: u32,
    pub rho: Vec<E>,
    pub w: E,
    pub point: Vec<E>,
    pub finals: Vec<E>,
    pub kappas: Vec<E>,
    pub degs: Vec<usize>,
    /// Cell 0 of each round block.
    pub cells: Vec<u64>,
    /// Cell 0 of the split pad (scatter and `dU` only).
    pub split: Option<u64>,
    pub claim: msc::LinClaim<E>,
}

#[derive(Clone, Debug)]
struct Split {
    rho: Vec<E>,
    a: E,
    cell: u64,
}

/// The D-s units of 1 proof, in the frozen order, each once (F-04).
pub struct DsRun {
    geo: PeGeo,
    sched: Vec<DsSpec>,
    next: usize,
    scales: DsScales,
    mask: LossMask,
    frame: DsFrames,
    split: Option<Split>,
    ledger: DsLedger,
    private: bool,
    root6: bool,
}

impl DsRun {
    /// `root6` from [`absorb_root6`]; `scales` and `mask` from the statement.
    pub fn new(v: &V4Verifier, root6: Option<Root6>, scales: DsScales, mask: LossMask) -> Result<Self, Refused> {
        let opts = v.bwd_on()?;
        let geo = v.bwd_geo()?;
        let private = v.st.hiding.weights();
        if private && root6.is_none() {
            return no(V4Site::TranscriptOrder, format!("{NAME_DS_ROOT6}: private weights, no msc/root6"));
        }
        if root6.as_ref().is_some_and(|r| v.msc_root6() != Some(r.root)) {
            return no(V4Site::TranscriptOrder, NAME_DS_ROOT6_BIND);
        }
        bwd_head::check_tgt_mask(&mask, v.st.shape.1)?;
        let frame = DsFrames::new(&v.ds_geo()?, NANO_HEAD_ROUNDS)
            .map_err(|w| Refused { site: V4Site::Shape, why: format!("{NAME_DS_FRAME}: {w}") })?;
        let sched = ds_schedule(&geo, opts.gains);
        let ledger = DsLedger::new(&sched);
        Ok(DsRun { geo, sched, next: 0, scales, mask, frame, split: None, ledger, private, root6: root6.is_some() })
    }

    pub fn schedule(&self) -> &[DsSpec] {
        &self.sched
    }

    /// The unit the next [`DsRun::unit`] call verifies.
    pub fn next_spec(&self) -> Option<&DsSpec> {
        self.sched.get(self.next)
    }

    /// Blocks of a non-D-s `O_end` unit on the same cursor (no gap, no overlap).
    pub fn alloc_blocks(&mut self, degs: &[usize]) -> Result<Vec<u64>, Refused> {
        self.frame.alloc_blocks(degs).map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_DS_FRAME}: {w}") })
    }

    /// A scalar group (`pad`: a split pad, read twice) on the same cursor.
    pub fn alloc_scalar(&mut self, pad: bool) -> Result<u64, Refused> {
        self.frame.alloc_scalar(if pad { 2 } else { 1 }).map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_DS_FRAME}: {w}") })
    }

    pub fn ledger(&mut self) -> &mut DsLedger {
        &mut self.ledger
    }

    fn order_ok(&self, v: &V4Verifier, spec: &DsSpec) -> Result<(), Refused> {
        let mut layers: Vec<u32> = spec.final_layers().into_iter().flatten().collect();
        layers.dedup();
        let head_given = spec.layer.is_none() && spec.kind.source() == PointSource::Given;
        let r = v
            .challenge_ok()
            .map_err(|e| e.why)
            .and_then(|_| ds_order(&v.sched, self.private, self.root6, &layers))
            .and_then(|_| if head_given { head_open(&v.sched) } else { Ok(()) });
        if site::check(Site::DsRhoOrder, r.is_ok()).is_none() {
            return no(V4Site::TranscriptOrder, format!("{NAME_DS_ORDER}: {}", r.err().unwrap_or_default()));
        }
        Ok(())
    }

    /// The next unit of the schedule on the chain of `t` (`ch`). `given`: the
    /// point of the verifier's own upstream claim (given kinds only);
    /// `a_scat`: the masked scatter leg on the wire (scatter only).
    pub fn unit<F: FsChain>(
        &mut self,
        v: &mut V4Verifier,
        ch: &mut F,
        unit: &MaskedUnit,
        given: Option<&[E]>,
        a_scat: Option<E>,
    ) -> Result<DsClosing, Refused> {
        let Some(spec) = self.sched.get(self.next).cloned() else {
            return no(V4Site::Input, format!("{NAME_DS_SCHEDULE}: unit {} past the {} units", self.next, self.sched.len()));
        };
        self.order_ok(v, &spec)?;
        let (slot_at, slot_log) = v.ds_slot(&spec.slot)?;
        let Some((offset, log_size)) = sub_slot(slot_at, slot_log, spec.head) else {
            return no(V4Site::Shape, format!("{NAME_DS_SHAPE}: {} head {:?}", spec.name(), spec.head));
        };
        let g = self.geo;
        let (nm, ns, nv) = (g.n_model as usize, g.log_seq() as usize, g.n_vocab as usize);
        let (k, base, nf) = spec.kind.rounds(&g);
        let arity = spec.kind.point_log(&g).is_none_or(|p| p == log_size);
        if k < 2 || !arity || unit.finals.len() != nf || unit.rounds.len() != k {
            let (r, f) = (unit.rounds.len(), unit.finals.len());
            return no(V4Site::Shape, format!("{NAME_DS_SHAPE}: {} sends {r} rounds, {f} finals; owed {k}, {nf}", spec.name()));
        }
        let lg = log_size as usize;
        let rho: Vec<E> = match (spec.kind.source(), given, &self.split) {
            (PointSource::Fresh, None, _) => challenges(ch, DS_RHO, lg),
            (PointSource::Given, Some(p), _) if p.len() == lg => p.to_vec(),
            (PointSource::Split, None, Some(s)) if s.rho.len() == lg => s.rho.clone(),
            _ => return no(V4Site::Input, format!("{NAME_DS_POINT}: {}", spec.name())),
        };
        if spec.kind == DsKind::Tgt && bwd_head::tgt_kernel(&self.mask, &rho[nv..], &vec![E::zero(); ns]).is_none() {
            return no(V4Site::Shape, format!("{}: {}", bwd_head::NAME_TGT_ARITY, spec.name()));
        }
        let claim = match (spec.kind, a_scat, &self.split) {
            (DsKind::Scatter, Some(a), None) => {
                absorb_ext(ch, SC_FINALS, &[a]);
                a
            }
            (DsKind::HeadDu, None, Some(s)) => -s.a,
            (DsKind::Scatter | DsKind::HeadDu, _, _) | (_, Some(_), _) => {
                return no(V4Site::Input, format!("{NAME_DS_SHAPE}: {} split scalar", spec.name()));
            }
            _ => E::zero(),
        };
        let (degs, ts) = ds_degs(k, base, nf);
        let mask = &self.mask;
        let out = ds_core(ch, claim, &degs, &ts, unit, |p: &[E], f: &[E]| ds_phi(spec.kind, &rho, nm, nv, mask, p, f))?;
        let Some(w) = ds_weight(out.eps, spec.kind.scale_pow2(&self.scales, &g), k) else {
            return no(V4Site::Shape, format!("{NAME_DS_SHAPE}: {} scale off the cached range", spec.name()));
        };
        if site::check(Site::DsWeight, !w.is_zero()).is_none() {
            return no(V4Site::Input, format!("{NAME_DS_WEIGHT}: {}", spec.name()));
        }
        let cells = self.alloc_blocks(&degs)?;
        let mut kc = None;
        let mut terms = Vec::new();
        for (j, r) in out.point.iter().enumerate() {
            let mut t = mp::round_block_with(&mut kc, *r, degs[j], cells[j]).map_err(|why| Refused { site: V4Site::Input, why })?;
            for x in t.iter_mut() {
                x.oracle = ORACLE_BOUNDARY;
            }
            terms.extend(t);
        }
        let mut value = out.sigma;
        if spec.kind != DsKind::Scatter {
            match claim_from_proof() {
                Some(c) => value += w * c,
                None => terms.push(msc::LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: rho.clone(), coef: -w }),
            }
        }
        let split = match spec.kind {
            DsKind::Scatter => {
                let cell = self.alloc_scalar(true)?;
                terms.push(split_term(cell, w)?);
                self.split = Some(Split { rho: rho.clone(), a: claim, cell });
                Some(cell)
            }
            DsKind::HeadDu => {
                let Some(cell) = self.split.as_ref().map(|s| s.cell) else {
                    return no(V4Site::Input, format!("{NAME_DS_SHAPE}: {} has no split", spec.name()));
                };
                terms.push(split_term(cell, -w)?);
                Some(cell)
            }
            _ => None,
        };
        let c = DsClosing {
            spec,
            offset,
            log_size,
            rho,
            w,
            point: out.point,
            finals: unit.finals.to_vec(),
            kappas: out.kappas,
            degs,
            cells,
            split,
            claim: msc::LinClaim { terms, value },
        };
        push_closing(v, &c)?;
        self.ledger.owe(&c)?;
        self.next += 1;
        Ok(c)
    }

    /// At `O_end`, after the head claims: every unit ran once, every final
    /// was taken, no clear gradient read, and the D-s groups tie (CopyTie).
    pub fn finish(&self, v: &V4Verifier) -> Result<(), Refused> {
        self.finish_with(v, &[])
    }

    /// The O_end backward mask frames allocated so far (for final `O_end` CopyTie re-check).
    pub fn frames(&self) -> &DsFrames {
        &self.frame
    }

    /// [`Self::finish`] with the oracle-6 reads of claims not yet in
    /// `Lambda` (the raised weight DS of the chained section).
    pub fn finish_with(&self, v: &V4Verifier, extra: &[msc::TieReads]) -> Result<(), Refused> {
        if site::check(Site::DsUnbound, self.next == self.sched.len()).is_none() {
            return no(V4Site::Statement, format!("{NAME_DS_SCHEDULE}: {} of {} units ran", self.next, self.sched.len()));
        }
        self.ledger.finish()?;
        v.check_no_clear_grad()?;
        let mut reads: Vec<msc::TieReads> = v
            .lambda
            .lin
            .iter()
            .map(|c| c.terms.iter().filter(|t| t.oracle == ORACLE_BOUNDARY).map(|t| (t.offset, t.log_size)).collect())
            .collect();
        reads.extend_from_slice(extra);
        if self.frame.check_ties(&reads).is_none() {
            return no(V4Site::Input, NAME_DS_TIE);
        }
        Ok(())
    }
}

/// The closing into `Lambda` after its term checks (C-2): the slot term once,
/// the split term once (tied legs), every other term inside 1 of its blocks,
/// and every block read.
fn push_closing(v: &mut V4Verifier, c: &DsClosing) -> Result<(), Refused> {
    let canon = c.claim.canonical();
    let mut blocks = Vec::with_capacity(c.cells.len());
    for (&a, &d) in c.cells.iter().zip(&c.degs) {
        let n = block_cells(d).map_err(|why| Refused { site: V4Site::Shape, why })? as u64;
        blocks.push((a, a + n));
    }
    let on6 = |t: &msc::LinTerm<E>| t.oracle == ORACLE_BOUNDARY;
    let end = |t: &msc::LinTerm<E>| t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
    let slot_term = |t: &msc::LinTerm<E>| on6(t) && t.offset == c.offset && t.log_size == c.log_size && t.point == c.rho && t.coef == -c.w;
    let split_term = |t: &msc::LinTerm<E>| on6(t) && c.split.is_some_and(|s| t.offset == s && t.log_size == 2);
    let in_block = |t: &msc::LinTerm<E>| on6(t) && blocks.iter().any(|&(a, b)| t.offset >= a && end(t) <= b);
    let n_slot = canon.terms.iter().filter(|t| slot_term(t)).count();
    let n_split = canon.terms.iter().filter(|t| split_term(t)).count();
    let stray = canon.terms.iter().any(|t| !slot_term(t) && !split_term(t) && !in_block(t));
    let read = blocks.iter().all(|&(a, b)| canon.terms.iter().any(|t| on6(t) && t.offset >= a && t.offset < b));
    let want_slot = usize::from(c.spec.kind != DsKind::Scatter && claim_from_proof().is_none());
    let ok = !stray && read && n_slot == want_slot && n_split == usize::from(c.split.is_some());
    if site::check(Site::DsSlot, ok).is_none() {
        return no(V4Site::Input, format!("{NAME_DS_SLOT}: {}", c.spec.name()));
    }
    clear_site();
    if msc::check_forms(std::slice::from_ref(&canon)).is_none() {
        return no(V4Site::Input, format!("linear claim form: {}", last_site()));
    }
    let mut terms = Vec::with_capacity(canon.terms.len());
    for t in &canon.terms {
        let point = t.point.iter().map(|x| to_gf(*x)).collect::<Result<Vec<_>, _>>()?;
        terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: to_gf(t.coef)? });
    }
    let lc = LinClaim { terms, value: to_gf(canon.value)? };
    if live_e1() && lc.bytes() != canon.encode() {
        return no(V4Site::Input, NAME_LIN_ENC);
    }
    v.lin_claim(lc)
}

/// F-09 on the linear claims: no term has coefficient 0; under private weights
/// a claim that reads a backward slot also reads the msc slot (a mask term
/// with a nonzero coefficient), so no linear form opens a gradient in clear.
pub fn lin_hygiene(lin: &[LinClaim], bwd: &[(u64, u64)], msc_slot: (u64, u64), private: bool) -> Result<(), String> {
    let end = |t: &cv::LinTerm| t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
    for (i, c) in lin.iter().enumerate() {
        if let Some(t) = c.terms.iter().find(|t| t.coef == cv::gf::E::ZERO) {
            return Err(format!("{NAME_LIN_ZERO}: claim {i}, oracle {} cell {}", t.oracle, t.offset));
        }
        if !private {
            continue;
        }
        let on6 = |t: &&cv::LinTerm| t.oracle == ORACLE_BOUNDARY;
        let hit = c.terms.iter().filter(on6).any(|t| bwd.iter().any(|&(a, b)| t.offset < b && a < end(t)));
        let masked = c.terms.iter().filter(on6).any(|t| t.offset >= msc_slot.0 && end(t) <= msc_slot.1);
        if hit && !masked {
            return Err(format!("{NAME_GRAD_UNMASKED}: claim {i}"));
        }
    }
    Ok(())
}

/// F-09 on a chained layer's backward list: every term on oracle 1 with a
/// nonzero coefficient, and every claim reads the layer mask slot, so no
/// linear form opens a backward column of the layer in clear.
pub fn layer_bwd_hygiene(lin: &[LinClaim], slot: (u64, u64)) -> Result<(), String> {
    let end = |t: &cv::LinTerm| t.offset.saturating_add(1u64.checked_shl(t.log_size).unwrap_or(u64::MAX));
    for (i, c) in lin.iter().enumerate() {
        if let Some(t) = c.terms.iter().find(|t| t.oracle != mp::ORACLE_LAYER_MAIN) {
            return Err(format!("{NAME_LAYER_BWD_ORACLE}: claim {i}, oracle {}", t.oracle));
        }
        if let Some(t) = c.terms.iter().find(|t| t.coef == cv::gf::E::ZERO) {
            return Err(format!("{NAME_LIN_ZERO}: claim {i}, oracle {} cell {}", t.oracle, t.offset));
        }
        if !c.terms.iter().any(|t| t.offset >= slot.0 && end(t) <= slot.1) {
            return Err(format!("{NAME_GRAD_UNMASKED}: layer claim {i}"));
        }
    }
    Ok(())
}

impl V4Verifier {
    fn bwd_on(&self) -> Result<PeOpts, Refused> {
        let o = bwd_opts(self.st.design);
        if o == PeOpts::FWD || !sb14_is_part_f(&self.st.sb14()) {
            return no(V4Site::Statement, NAME_BWD_DESIGN);
        }
        Ok(o)
    }

    fn bwd_geo(&self) -> Result<PeGeo, Refused> {
        PeGeo::of_shape(self.st.shape)
            .filter(|g| g.nano)
            .ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_BWD_LAYOUT}: PE{:?}", self.st.shape) })
    }

    /// `(offset, log_size)` of backward slot `name` in the statement's table,
    /// checked against the dims (2 builders).
    pub fn ds_slot(&self, name: &str) -> Result<(u64, u32), Refused> {
        self.bwd_on()?;
        let o = self.pe_opts_ex();
        let g = self.bwd_geo()?;
        let (_, s, l) = self.st.shape;
        let Some(t) = boundary_slot_table_opts(s, l, o) else {
            return no(V4Site::Shape, format!("{NAME_BWD_LAYOUT}: PE{:?}", self.st.shape));
        };
        let Some(sl) = t.iter().find(|x| x.name == name) else {
            return no(V4Site::Input, format!("{NAME_DS_SLOT}: no slot {name}"));
        };
        if ds_slot_log(&g, name) != Some(sl.log_size) {
            return no(V4Site::Shape, format!("{NAME_BWD_SLOTS}: {name} table 2^{}, dims {:?}", sl.log_size, ds_slot_log(&g, name)));
        }
        Ok((sl.offset, sl.log_size))
    }

    /// The O_end mask slot of the statement: the backward table's msc slot,
    /// `round0` the weight rounds of the forward and backward lists.
    pub fn ds_geo(&self) -> Result<HeadGeo, Refused> {
        self.bwd_on()?;
        let o = self.pe_opts_ex();
        let g = self.bwd_geo()?;
        let (_, s, l) = self.st.shape;
        let slot = boundary_slot_table_opts(s, l, o).and_then(|t| t.into_iter().find(|x| x.name == "msc"));
        let Some(m) = slot else {
            return no(V4Site::Input, format!("{NAME_MSC_LAYOUT}: PE{:?}", self.st.shape));
        };
        let ks = schedule_ks_dims(&sched_dims(&g), true).map_err(|why| Refused { site: V4Site::Shape, why })?;
        let round0 = ks.iter().map(|&k| k as u64).sum::<u64>();
        Ok(HeadGeo { base: m.offset, cells: 1u64 << m.log_size, round0 })
    }

    /// C-6: no single claim reads a backward slot under private weights; no
    /// linear term has coefficient 0; no linear claim reads a backward slot
    /// without a mask term under private weights ([`lin_hygiene`]).
    pub fn check_no_clear_grad(&self) -> Result<(), Refused> {
        self.bwd_on()?;
        let o = self.pe_opts_ex();
        let (_, s, l) = self.st.shape;
        let Some(t) = boundary_slot_table_opts(s, l, o) else {
            return no(V4Site::Shape, format!("{NAME_BWD_LAYOUT}: PE{:?}", self.st.shape));
        };
        let span = |x: &BoundarySlot| (x.offset, x.offset + (1u64 << x.log_size));
        let grad: Vec<(u64, u64)> = t.iter().filter(|x| x.private || is_bwd_slot(&x.name)).map(span).collect();
        let Some(msc_slot) = t.iter().find(|x| x.name == "msc").map(span) else {
            return no(V4Site::Input, format!("{NAME_MSC_LAYOUT}: PE{:?}", self.st.shape));
        };
        let private = self.st.hiding.weights();
        if private {
            for c in &self.lambda.boundary {
                let hi = c.offset.saturating_add(1u64.checked_shl(c.log_size).unwrap_or(u64::MAX));
                let hit = grad.iter().any(|&(a, b)| c.offset < b && a < hi);
                if site::check(Site::GradInClear, !hit).is_none() {
                    return no(V4Site::Input, format!("{NAME_GRAD_CLEAR}: cell {}", c.offset));
                }
            }
        }
        let r = lin_hygiene(&self.lambda.lin, &grad, msc_slot, private);
        if site::check(Site::GradInClear, r.is_ok()).is_none() {
            return no(V4Site::Input, r.err().unwrap_or_default());
        }
        Ok(())
    }

    /// C-7 then C-6 at `O_end`, after the head and D-s claims are in.
    pub fn check_bwd_count(&self, n_head: usize) -> Result<(), Refused> {
        let o = self.bwd_on()?;
        let g = self.bwd_geo()?;
        let want = if self.chain() { super::bwd_layer::chain_lin_want(&g, o.gains, n_head) } else { bwd_lin_want(&g, o.gains, n_head) };
        let l = &self.lambda;
        let got = (l.model.len(), l.boundary.len(), l.lin.len());
        if site::check(Site::BwdCount, got == want).is_none() {
            return no(V4Site::Input, format!("{NAME_BWD_COUNT}: (model, boundary, linear) {got:?}, schedule {want:?}"));
        }
        self.check_no_clear_grad()
    }
}

// ---- the finals owed to receivers (C-5, F-val b)

/// A D-s final as its receiver takes it: the unit's point, its `rho`, the
/// masked value and the `kappa` of its home scalar term (atom = group).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsFinal {
    pub point: Vec<E>,
    pub rho: Vec<E>,
    pub value: E,
    pub kappa: E,
}

#[derive(Clone, Debug)]
struct Owed {
    unit: String,
    atom: usize,
    layer: Option<u32>,
    fin: DsFinal,
    taken: bool,
}

/// The masked D-s finals a proof owes: 1 entry per scheduled unit, each owed
/// once; each final is taken once, by a receiver of its layer (or of the head
/// space), before that layer is done.
#[derive(Clone, Debug, Default)]
pub struct DsLedger {
    want: Vec<String>,
    owed: Vec<Owed>,
}

impl DsLedger {
    pub fn new(sched: &[DsSpec]) -> Self {
        DsLedger { want: sched.iter().map(DsSpec::name).collect(), owed: Vec::new() }
    }

    /// Owe the finals of `c`, 1 per masked group, in atom order.
    pub fn owe(&mut self, c: &DsClosing) -> Result<(), Refused> {
        let name = c.spec.name();
        let layers = c.spec.final_layers();
        if c.kappas.len() != c.finals.len() || c.finals.len() != layers.len() {
            return no(V4Site::Shape, format!("{NAME_DS_SHAPE}: {} kappas, {} finals", c.kappas.len(), c.finals.len()));
        }
        if !self.want.contains(&name) {
            return no(V4Site::Input, format!("{NAME_DS_SCHEDULE}: unit {name}"));
        }
        if self.owed.iter().any(|o| o.unit == name) {
            return no(V4Site::Input, format!("{NAME_DS_TWICE}: unit {name}"));
        }
        for (atom, ((&value, &kappa), layer)) in c.finals.iter().zip(&c.kappas).zip(layers).enumerate() {
            let fin = DsFinal { point: c.point.clone(), rho: c.rho.clone(), value, kappa };
            self.owed.push(Owed { unit: name.clone(), atom, layer, fin, taken: false });
        }
        Ok(())
    }

    /// Receiver side: take final `atom` of `unit` ([`DsSpec::name`]), once.
    pub fn take(&mut self, unit: &str, atom: usize) -> Result<DsFinal, Refused> {
        let Some(o) = self.owed.iter_mut().find(|o| o.unit == unit && o.atom == atom) else {
            return no(V4Site::Input, format!("{NAME_DS_UNBOUND}: no final {atom} of {unit}"));
        };
        if o.taken {
            return no(V4Site::Input, format!("{NAME_DS_TWICE}: final {atom} of {unit}"));
        }
        o.taken = true;
        Ok(o.fin.clone())
    }

    fn left(&self, layer: Option<Option<u32>>) -> usize {
        self.owed.iter().filter(|o| !o.taken && layer.is_none_or(|l| o.layer == l)).count()
    }

    fn done(&self, layer: Option<Option<u32>>) -> Result<(), Refused> {
        let left = self.left(layer);
        if site::check(Site::DsUnbound, left == 0 || skip_bind()).is_none() {
            return no(V4Site::Statement, format!("{NAME_DS_UNBOUND}: {left} left ({layer:?})"));
        }
        Ok(())
    }

    /// After the finish of layer `l` (`None`: the head space, at `O_end`).
    pub fn finish_layer(&self, l: Option<u32>) -> Result<(), Refused> {
        self.done(Some(l))
    }

    /// At `O_end`: every scheduled unit owed (none omitted), no final left.
    pub fn finish(&self) -> Result<(), Refused> {
        let missing: Vec<&String> = self.want.iter().filter(|n| !self.owed.iter().any(|o| &o.unit == *n)).collect();
        if site::check(Site::DsUnbound, missing.is_empty()).is_none() {
            return no(V4Site::Statement, format!("{NAME_DS_SCHEDULE}: {} units omitted, first {:?}", missing.len(), missing.first()));
        }
        self.done(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::fs::Blake3Chain;
    use crate::resident::reduce::masked_arm as core;
    use crate::resident::reduce::masked_arm::MaskFs;
    use crate::skel::mask_slot::{NANO_BWD_SCAL_GROUPS, NANO_BWD_SCAL_REL, NANO_HEAD_ROUND0_BWD};
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    /// The challenges of a seed; absorbs do not move it (claim-free core).
    struct SeedFs(StdRng);

    impl MaskFs for SeedFs {
        fn absorb_mu_t(&mut self, _: E) {}
        fn squeeze_eps(&mut self) -> E {
            E::rand(&mut self.0)
        }
        fn absorb_round(&mut self, _: &[E]) {}
        fn squeeze_round(&mut self) -> E {
            E::rand(&mut self.0)
        }
    }

    fn chain() -> Blake3Chain {
        Blake3Chain::new(b"tv-ds-test", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32])
    }

    fn inv2pow(n: usize) -> E {
        lift(Goldilocks::from(1u64 << n)).inverse().unwrap()
    }

    fn nano() -> PeGeo {
        PeGeo::nano_8m(256, 8)
    }

    fn sum_phi(_: &[E], f: &[E]) -> E {
        f.iter().fold(E::zero(), |a, x| a + *x)
    }

    /// F-02 (author: Deepak Buddha): the shifted rounds at claim 0 close at
    /// `sigma(C) - w g` with `w = eps 2^s 2^-k`, the weight of form (b).
    #[test]
    fn d_s_weight_is_the_constant_shift_eps_2s_over_2k() {
        let mut r = StdRng::seed_from_u64(0xD5_03);
        let mut n = 0;
        for (k, base, groups, s) in [(8usize, 2usize, 2usize, 0i32), (16, 3, 2, -8), (12, 2, 1, 0), (8, 2, 2, 5), (3, 2, 2, -2)] {
            let (degs, ts) = ds_degs(k, base, groups);
            let msgs: Vec<Vec<E>> = degs.iter().map(|&d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
            let finals: Vec<E> = (0..groups).map(|_| E::rand(&mut r)).collect();
            let mu = Some(E::rand(&mut r));
            let g = E::rand(&mut r);
            let c = lift(crate::wide::pow2::<Goldilocks>(s)) * g;
            let seed = 0x5EED + k as u64 + groups as u64;
            let fs = || SeedFs(StdRng::seed_from_u64(seed));
            let eps = fs().squeeze_eps();
            let shifted: Vec<Vec<E>> = msgs
                .iter()
                .enumerate()
                .map(|(j, m)| {
                    let sh = eps * c * inv2pow(j + 1);
                    m.iter().map(|x| *x - sh).collect()
                })
                .collect();
            let at_c =
                core::verify_masked_unit(&mut fs(), c, &degs, &ts, &MaskedUnit { mu_t: mu, rounds: &msgs, finals: &finals }, sum_phi)
                    .unwrap();
            let at_0 = core::verify_masked_unit(
                &mut fs(),
                E::zero(),
                &degs,
                &ts,
                &MaskedUnit { mu_t: mu, rounds: &shifted, finals: &finals },
                sum_phi,
            )
            .unwrap();
            assert_eq!(at_0.point, at_c.point, "the shift moves no challenge");
            assert_eq!(at_0.eps, eps);
            let w = ds_weight(at_0.eps, s, k).unwrap();
            assert_eq!(at_0.sigma, at_c.sigma - w * g, "closing: blocks - w g_W = sigma(0)");
            // control: the form (a) product-L1 weight is not w
            let l1 = degs.iter().zip(&at_0.point).fold(at_0.eps, |a, (&d, &x)| {
                let mut e1 = vec![E::zero(); d + 1];
                e1[1] = E::one();
                a * core::interp_nodes(&e1, x)
            });
            assert_ne!(at_0.sigma, at_c.sigma - l1 * c, "form (a) weight");
            n += 1;
        }
        assert_eq!(n, 5);
    }

    /// F-02: `w = 0` only at `eps = 0` (`Pr = 1 / p^3`), at every scale and `k`.
    #[test]
    fn ds_weight_is_zero_only_at_eps_zero() {
        let mut r = StdRng::seed_from_u64(0x0F_02);
        for k in [1usize, 8, 12, 16, 63] {
            for s in [-1023i32, -8, 0, 5, 1023] {
                assert_eq!(ds_weight(E::zero(), s, k), Some(E::zero()));
                assert!(!ds_weight(E::rand(&mut r), s, k).unwrap().is_zero());
            }
        }
        assert_eq!(ds_weight(E::one(), 0, 64), None);
        assert_eq!(ds_weight(E::one(), 1024, 8), None);
        assert_eq!(ds_weight(E::one(), 0, 3).unwrap() * lift(Goldilocks::from(8u64)), E::one());
    }

    #[test]
    fn ds_degrees_raise_the_last_rounds() {
        assert_eq!(ds_degs(8, 2, 2), (vec![2, 2, 2, 2, 2, 2, 3, 3], vec![7, 6]));
        assert_eq!(ds_degs(12, 2, 1), (vec![2; 11].into_iter().chain([3]).collect(), vec![11]));
        let (d16, _) = ds_degs(16, 3, 2);
        assert_eq!((d16.iter().filter(|&&d| d == 4).count(), d16[13], d16[14], d16[15]), (2, 3, 4, 4));
    }

    /// F-01 (author: Deepak Buddha): `ds_core` is the unit then `sc/finals`
    /// over the finals in atom order, as the prover does.
    #[test]
    fn ds_unit_absorbs_the_finals_after_the_rounds() {
        let mut r = StdRng::seed_from_u64(0xF1);
        let (degs, ts) = ds_degs(8, 2, 2);
        let rounds: Vec<Vec<E>> = degs.iter().map(|&d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
        let finals = [E::rand(&mut r), E::rand(&mut r)];
        let u = MaskedUnit { mu_t: Some(E::rand(&mut r)), rounds: &rounds, finals: &finals };
        let mut a = chain();
        ds_core(&mut a, E::zero(), &degs, &ts, &u, sum_phi).unwrap();
        let mut b = chain();
        verify_unit(&mut b, true, E::zero(), &degs, &ts, &u, sum_phi).unwrap();
        let bare = b.digest();
        absorb_ext(&mut b, SC_FINALS, &finals);
        assert_eq!(a.digest(), b.digest(), "the finals follow the unit");
        assert_ne!(a.digest(), bare, "control: the bare unit leaves the finals out");
        let mut c = chain();
        verify_unit(&mut c, true, E::zero(), &degs, &ts, &u, sum_phi).unwrap();
        absorb_ext(&mut c, SC_FINALS, &[finals[1], finals[0]]);
        assert_ne!(a.digest(), c.digest(), "atom order");
    }

    /// F-01 (author: Deepak Buddha): the CC-46 same-product splice
    /// `(c f1, c^-1 f0)` keeps `sigma` but is refused at the receiver batch;
    /// the mutant without the finals absorb lets it through.
    #[test]
    fn cc46_same_product_splice_is_refused_by_the_finals_absorb() {
        let mut r = StdRng::seed_from_u64(0xCC46);
        let (degs, ts) = ds_degs(8, 2, 2);
        let rounds: Vec<Vec<E>> = degs.iter().map(|&d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
        let mu = Some(E::rand(&mut r));
        let (f0, f1) = (E::rand(&mut r), E::rand(&mut r));
        let recv = Tag::new(b"tv/test_recv");
        let prod = |_: &[E], f: &[E]| f[0] * f[1];
        let run = |finals: &[E]| -> (E, E) {
            let mut ch = chain();
            let u = MaskedUnit { mu_t: mu, rounds: &rounds, finals };
            let out = ds_core(&mut ch, E::zero(), &degs, &ts, &u, prod).unwrap();
            (out.sigma, E::challenge(&mut ch, recv))
        };
        let c_pred = {
            let _m = DsMutant::skip_finals();
            run(&[f0, f1]).1
        };
        let forged = [c_pred * f1, c_pred.inverse().unwrap() * f0];
        let (s_h, c_h) = run(&[f0, f1]);
        let (s_f, c_f) = run(&forged);
        assert_eq!(s_h, s_f, "same product: the O_end closing cannot tell");
        assert_ne!(c_h, c_f, "the finals move the receiver challenge");
        assert_ne!(forged[0] + c_f * forged[1], f0 + c_f * f1, "splice refused at the receiver batch");
        let _m = DsMutant::skip_finals();
        let (s_m, c_m) = run(&forged);
        assert_eq!((s_m, c_m), (s_h, c_pred));
        assert_eq!(forged[0] + c_m * forged[1], f0 + c_m * f1, "control: without the absorb the splice passes");
    }

    /// F-03 (author: Deepak Buddha): a D-s draw before `msc/root6` or before
    /// the P2 of any layer is refused, as is one for a finished layer.
    #[test]
    fn ds_unit_before_root6_or_a_layer_p2_is_refused() {
        let mut s = Sched::new(2);
        assert!(ds_order(&s, true, true, &[]).unwrap_err().contains("layer 0 has no P2"));
        s.p2(0).unwrap();
        assert!(ds_order(&s, true, true, &[0]).unwrap_err().contains("layer 1 has no P2"));
        s.p2(1).unwrap();
        assert!(ds_order(&s, true, false, &[0]).unwrap_err().contains("msc/root6"));
        assert!(ds_order(&s, true, true, &[0, 1]).is_ok(), "control: root6 and every P2");
        assert!(ds_order(&s, false, false, &[1]).is_ok(), "open profile: no root6");
        assert!(head_open(&s).is_ok(), "head point before any P4");
        s.select(1).unwrap();
        s.begin().unwrap();
        assert!(ds_order(&s, true, true, &[1]).is_ok(), "begun layer");
        assert!(head_open(&s).is_ok(), "head point while the top layer is begun");
        s.finish().unwrap();
        assert!(ds_order(&s, true, true, &[1]).unwrap_err().contains("receiver layer 1"));
        assert!(head_open(&s).unwrap_err().contains("after layer 1 closed"), "F-11: head point after a layer closed");
        assert!(ds_order(&s, true, true, &[0]).is_ok());
        assert!(ds_order(&s, true, true, &[2]).is_err(), "no layer 2");
        let mut d = Sched::with_groups(2, 2);
        d.p2(0).unwrap();
        d.p2(1).unwrap();
        d.select(1).unwrap();
        d.begin().unwrap();
        d.finish().unwrap();
        assert_eq!(d.phase(1), Some(Phase::Deferred));
        assert!(head_open(&d).unwrap_err().contains("after layer 1 closed"), "a deferred layer closes the head too");
    }

    /// F-05, F-11 (author: Deepak Buddha): the schedule has the Lane 3 and 4
    /// units, counts, kinds, scales and degrees, in the reverse-pass order.
    #[test]
    fn ds_schedule_matches_lanes_3_and_4() {
        let g = nano();
        let s = ds_schedule(&g, true);
        assert_eq!(s.len(), 142);
        assert_eq!(ds_schedule(&g, false).len(), 125);
        assert_eq!(ds_schedule(&PeGeo::nano_8m(256, 2), true).len(), 4 + 2 * 17 + 2);
        let names: Vec<String> = s.iter().map(DsSpec::name).collect();
        let want = [
            (0, "ce_denom"),
            (1, "tgt"),
            (2, "drms_dot_16"),
            (3, "g_final_norm"),
            (4, "drms_dot_15"),
            (5, "g_down_7"),
            (6, "g_gate_7"),
            (7, "g_up_7"),
            (8, "g_mlp_norm_7"),
            (9, "drms_dot_14"),
            (10, "g_wo_7.h0"),
            (11, "g_wq_7.h0"),
            (16, "g_wo_7.h3"),
            (17, "g_wq_7.h3"),
            (18, "g_wk_7"),
            (19, "g_wv_7"),
            (20, "g_attn_norm_7"),
            (21, "drms_dot_13"),
            (123, "drms_dot_1"),
            (124, "g_down_0"),
            (128, "drms_dot_0"),
            (129, "g_wo_0.h0"),
            (130, "g_wq_0.h0"),
            (137, "g_wk_0"),
            (138, "g_wv_0"),
            (139, "g_attn_norm_0"),
            (140, "g_embedding.scatter"),
            (141, "g_embedding.du"),
        ];
        for (i, n) in want {
            assert_eq!(names[i], n, "unit {i}");
        }
        // layers L-1 .. 0, each in 1 run of 17 units, MLP before attention
        let lay: Vec<Option<u32>> = s.iter().map(|x| x.layer).collect();
        for l in 0..8u32 {
            let first = 4 + 17 * (7 - l as usize);
            assert!(lay[first..first + 17].iter().all(|&x| x == Some(l)), "layer {l}");
        }
        assert!(lay[..4].iter().chain(&lay[140..]).all(|x| x.is_none()), "head and the split");
        let at = |n: &str| names.iter().position(|x| x == n).unwrap();
        let mut uniq = names.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 142, "every name once");
        let count = |p: &dyn Fn(&DsSpec) -> bool| s.iter().filter(|x| p(x)).count();
        assert_eq!(count(&|x| x.slot.starts_with("g_wq_") || x.slot.starts_with("g_wo_")), 64, "per query head");
        assert_eq!(count(&|x| x.slot.starts_with("g_wk_") || x.slot.starts_with("g_wv_")), 16, "per KV head");
        assert_eq!(count(&|x| x.kind == DsKind::Gain), 17);
        assert_eq!(count(&|x| matches!(x.kind, DsKind::Dot { .. })), 17, "drms_dot_0 ..= drms_dot_16");
        assert_eq!(count(&|x| x.kind == DsKind::Dot { avg: false }), 1);
        assert_eq!(s.iter().map(DsSpec::finals).sum::<usize>(), 140 * 2 + 2);
        assert_eq!(s[at("g_wq_0.h0")].kind, DsKind::Wgrad(ScaleOf::AttnNorm));
        assert_eq!(s[at("g_wo_0.h0")].kind, DsKind::Wgrad(ScaleOf::One));
        assert_eq!((s[at("g_down_0")].kind, s[at("g_gate_0")].kind), (DsKind::Wgrad(ScaleOf::HiddenOp), DsKind::Wgrad(ScaleOf::MlpNorm)));
        let sc = DsScales { s_a_n1: -3, s_a_normed: -4, s_a_h_op: -5 };
        let pows: Vec<i32> = ["drms_dot_0", "g_wo_0.h0", "g_wq_0.h0", "g_wk_0", "g_attn_norm_0", "g_down_0", "g_gate_0", "drms_dot_16"]
            .iter()
            .map(|n| s[at(n)].kind.scale_pow2(&sc, &g))
            .collect();
        assert_eq!(pows, vec![-8, 0, -3, -3, 0, -5, -4, 0]);
        for (kind, want) in [
            (DsKind::Wgrad(ScaleOf::One), (8, 2, 2)),
            (DsKind::Gain, (16, 3, 2)),
            (DsKind::Dot { avg: true }, (16, 3, 2)),
            (DsKind::CeDenom, (12, 2, 1)),
            (DsKind::Tgt, (8, 2, 1)),
            (DsKind::Scatter, (8, 2, 2)),
            (DsKind::HeadDu, (8, 2, 2)),
        ] {
            assert_eq!(kind.rounds(&g), want, "{kind:?}");
        }
        assert_eq!(s[140].final_layers(), vec![None, Some(0)], "grad_x0 drives layer 0");
        assert_eq!(
            (s[141].kind.source(), s[140].kind.source(), s[at("drms_dot_0")].kind.source()),
            (PointSource::Split, PointSource::Fresh, PointSource::Given)
        );
        assert_eq!(
            (s[0].kind.source(), s[1].kind.source(), s[at("g_attn_norm_0")].kind.source()),
            (PointSource::Given, PointSource::Given, PointSource::Fresh)
        );
        assert_eq!((s[at("drms_dot_1")].layer, s[2].layer, s[3].layer), (Some(0), None, None));
        let c3: Vec<String> = ds_schedule(&g, false).iter().map(DsSpec::name).collect();
        assert_eq!(c3[..4], ["ce_denom", "tgt", "drms_dot_16", "drms_dot_15"], "C3: no gains");
        assert_eq!(c3[123..], ["g_embedding.scatter", "g_embedding.du"]);
    }

    /// C-3 (author: Deepak Buddha): the 2 slot builders agree at every Nano
    /// row, and every head sub-slot and point arity fits its slot.
    #[test]
    fn the_two_backward_slot_builders_agree() {
        let mut n = 0;
        for (sh, gains) in [((1u32, 256u32, 8u32), true), ((1, 256, 2), true), ((1, 256, 8), false)] {
            let o = PeOpts { bwd: true, gains };
            let g = PeGeo::of_shape(sh).expect("registered");
            let t = boundary_slot_table_opts(sh.1, sh.2, o).expect("table");
            for d in ds_schedule(&g, gains) {
                let sl = t.iter().find(|x| x.name == d.slot).unwrap_or_else(|| panic!("{} not in the table", d.slot));
                assert_eq!(ds_slot_log(&g, &d.slot), Some(sl.log_size), "{}", d.slot);
                let (at, lg) = sub_slot(sl.offset, sl.log_size, d.head).unwrap();
                assert!(at >= sl.offset && at + (1u64 << lg) <= sl.offset + (1u64 << sl.log_size));
                assert!(d.kind.point_log(&g).is_none_or(|p| p == lg), "{}", d.name());
                n += 1;
            }
        }
        assert_eq!(n, 142 + 40 + 125);
        let g = nano();
        assert_eq!(ds_slot_log(&g, "g_wx_0"), None);
        assert_eq!(ds_slot_log(&g, "g_wq_8"), None, "layer past L");
        assert_eq!(ds_slot_log(&g, "drms_dot_17"), None, "norm past 2L");
        assert_eq!(ds_slot_log(&g, "tgt"), Some(20));
        assert_eq!(ds_slot_log(&g, "ce_denom"), Some(8));
        assert_eq!(sub_slot(1 << 20, 16, (3, 4)), Some(((1 << 20) + 3 * (1 << 14), 14)));
        assert_eq!(sub_slot(0, 16, (4, 4)), None);
        assert_eq!(sub_slot(0, 16, (0, 3)), None);
    }

    #[test]
    fn bwd_count_adds_the_backward_lists_and_the_d_s_units() {
        assert_eq!(bwd_lin_want(&nano(), true, 2), (0, 4, 106 + 105 + 2 + 2 + 142));
        assert_eq!(bwd_lin_want(&nano(), false, 2).2, 106 + 105 + 2 + 2 + 125);
    }

    #[test]
    fn the_nano_weight_rounds_are_the_head_frame_round0() {
        let ks = schedule_ks_dims(&sched_dims(&nano()), true).unwrap();
        assert_eq!(ks.iter().map(|&k| k as u64).sum::<u64>(), NANO_HEAD_ROUND0_BWD);
    }

    /// F-04 (author: Deepak Buddha): degree-4 blocks sit on 32-cell bounds and
    /// never overlap; the stride-16 frame would overlap them.
    #[test]
    fn ds_frames_align_degree_4_blocks_and_never_overlap() {
        let geo = HeadGeo::nano(2_621_440, true);
        let mut f = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        assert_eq!(f.lo, geo.round_cell(NANO_HEAD_ROUNDS, 0));
        let mut spans = Vec::new();
        for degs in [ds_degs(8, 2, 2).0, ds_degs(16, 3, 2).0, ds_degs(12, 2, 1).0, ds_degs(16, 3, 2).0] {
            for (&at, &d) in f.alloc_blocks(&degs).unwrap().iter().zip(&degs) {
                let n = block_cells(d).unwrap() as u64;
                assert_eq!(at % n, 0, "degree {d} at {at}");
                spans.push((at, at + n));
            }
        }
        assert_eq!(spans.iter().filter(|s| s.1 - s.0 == 32).count(), 4);
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "disjoint");
        assert!(spans.last().unwrap().1 <= f.hi);
        // control: stride 16 puts round 15 in round 14's 32-cell block
        assert!(geo.round_cell(0, 15) < geo.round_cell(0, 14) + 32);
        // overflow is refused by name: the last 32 cells below the scalar region
        let mut full = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        full.cur = full.hi - 32;
        assert!(full.alloc_blocks(&[4, 4]).unwrap_err().contains("D-s frame overflow"));
        let mut one = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        one.cur = one.hi - 32;
        assert_eq!(one.alloc_blocks(&[4]).unwrap(), vec![one.hi - 32], "control: 1 block fits");
        let small = HeadGeo { cells: NANO_BWD_SCAL_REL, ..geo };
        assert!(DsFrames::new(&small, NANO_HEAD_ROUNDS).is_err(), "no room for the backward scalar region");
    }

    /// F-04 (author: Deepak Buddha): CopyTie over the D-s groups: each block
    /// once, the split pad twice; a double read, an unread block, a read in an
    /// alignment gap and a pad read once are refused.
    #[test]
    fn ds_frames_copy_tie_counts_each_block_once_and_the_split_pad_twice() {
        let geo = HeadGeo::nano(2_621_440, true);
        let mut f = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        assert_eq!(f.lo % 32, 16);
        let b = f.alloc_blocks(&[2, 2, 4]).unwrap();
        assert_eq!(b[2], b[1] + 32, "a 16-cell gap before the 32-cell block");
        let pad = f.alloc_scalar(2).unwrap();
        let r1: msc::TieReads = vec![(b[0], 4), (b[1], 4), (pad, 2)];
        let r2: msc::TieReads = vec![(b[2], 5), (pad, 2)];
        assert!(f.check_ties(&[r1.clone(), r2.clone()]).is_some(), "control");
        site::clear_reject();
        assert!(f.check_ties(&[r1.clone(), r1.clone(), r2.clone()]).is_none(), "a block read twice");
        assert_eq!(site::last_reject(), Some(Site::CopyTie));
        assert!(f.check_ties(&[vec![(b[0], 4), (pad, 2)], r2.clone()]).is_none(), "an unread block");
        assert!(f.check_ties(&[r1.clone(), r2.clone(), vec![(b[1] + 16, 4)]]).is_none(), "a read in the gap");
        assert!(f.check_ties(&[r1.clone(), vec![(b[2], 5)]]).is_none(), "the pad read once");
    }

    /// F-13 (author: Deepak Buddha): CopyTie covers both whole regions, not
    /// only the allocated part: a read past the last block or the last scalar
    /// group is refused, as is any read in a region with no group; reads in
    /// the head frame and the forward scalar region are not D-s reads.
    #[test]
    fn ds_frames_copy_tie_covers_the_whole_block_and_scalar_regions() {
        let geo = HeadGeo::nano(2_621_440, true);
        let mut f = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        let b = f.alloc_blocks(&[2, 4]).unwrap();
        let pad = f.alloc_scalar(2).unwrap();
        let honest: Vec<msc::TieReads> = vec![vec![(b[0], 4), (b[1], 5), (pad, 2)], vec![(pad, 2)]];
        let with = |extra: (u64, u32)| {
            let mut l = honest.clone();
            l.push(vec![extra]);
            l
        };
        assert!(f.check_ties(&honest).is_some(), "control");
        let fwd = geo.scal_cell(NANO_HEAD_ROUNDS, 0, 0).unwrap();
        assert!(f.check_ties(&with((geo.round_cell(0, 0), 4))).is_some(), "a head-frame read is skipped");
        assert!(f.check_ties(&with((fwd, 2))).is_some(), "a forward scalar read is skipped");
        let mut n = 0;
        for (read, what) in [
            ((f.cur, 4), "past the last block"),
            ((f.hi - 16, 4), "at the top of the block region"),
            ((f.scal_cur, 2), "past the last scalar group"),
            ((f.scal_hi - 4, 2), "at the top of the scalar region"),
            ((f.hi - 2, 2), "across the 2 regions"),
        ] {
            site::clear_reject();
            assert!(f.check_ties(&with(read)).is_none(), "{what}");
            assert_eq!(site::last_reject(), Some(Site::CopyTie), "{what}");
            n += 1;
        }
        assert_eq!(n, 5);
        let empty = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
        assert!(empty.check_ties(&[vec![(fwd, 2)]]).is_some(), "control: no D-s read, no group");
        assert!(empty.check_ties(&[vec![(empty.lo, 4)]]).is_none(), "a block read with no block");
        assert!(empty.check_ties(&[vec![(empty.scal_lo, 2)]]).is_none(), "a scalar read with no group");
    }

    fn spec(slot: &str, layer: Option<u32>) -> DsSpec {
        DsSpec { slot: slot.into(), head: (0, 1), kind: DsKind::Wgrad(ScaleOf::One), layer }
    }

    fn closing(s: &DsSpec) -> DsClosing {
        let one = E::one();
        let n = s.finals();
        DsClosing {
            spec: s.clone(),
            offset: 0,
            log_size: 0,
            rho: vec![],
            w: one,
            point: vec![one],
            finals: vec![one; n],
            kappas: vec![one; n],
            degs: vec![2],
            cells: vec![0],
            split: None,
            claim: msc::LinClaim { terms: vec![], value: one },
        }
    }

    /// F-04 (author: Deepak Buddha): the ledger takes each scheduled unit
    /// once; a duplicate, an off-schedule or an omitted unit is refused, and
    /// the bind mutant does not hide an omitted unit.
    #[test]
    fn ledger_refuses_a_duplicate_or_an_omitted_unit() {
        let s = vec![spec("g_wq_0", Some(0)), spec("g_wk_0", Some(0))];
        let mut l = DsLedger::new(&s);
        l.owe(&closing(&s[0])).unwrap();
        assert!(l.owe(&closing(&s[0])).unwrap_err().why.starts_with(NAME_DS_TWICE), "duplicated slot");
        assert!(l.owe(&closing(&spec("g_wv_0", Some(0)))).unwrap_err().why.starts_with(NAME_DS_SCHEDULE), "off the schedule");
        l.take("g_wq_0", 0).unwrap();
        l.take("g_wq_0", 1).unwrap();
        site::clear_reject();
        let e = l.finish().unwrap_err();
        assert!(e.why.starts_with(NAME_DS_SCHEDULE), "omitted unit: {}", e.why);
        assert_eq!(site::last_reject(), Some(Site::DsUnbound));
        {
            let _m = DsMutant::skip_bind();
            assert!(l.finish().is_err(), "the bind mutant does not hide an omitted unit");
        }
        l.owe(&closing(&s[1])).unwrap();
        l.take("g_wk_0", 0).unwrap();
        l.take("g_wk_0", 1).unwrap();
        assert!(l.finish().is_ok(), "control");
    }

    /// F-val (b) (author: Deepak Buddha): unbound finals refuse; the mutant passes.
    #[test]
    fn ledger_refuses_an_unbound_final_and_the_skip_mutant_passes_it() {
        let g = nano();
        let sched = ds_schedule(&g, true);
        let mut l = DsLedger::new(&sched);
        let wq = sched.iter().find(|x| x.name() == "g_wq_0.h0").unwrap().clone();
        let scat = sched.iter().find(|x| x.kind == DsKind::Scatter).unwrap().clone();
        l.owe(&closing(&wq)).unwrap();
        l.owe(&closing(&scat)).unwrap();
        l.take("g_wq_0.h0", 0).unwrap();
        site::clear_reject();
        assert!(l.finish_layer(Some(0)).unwrap_err().why.starts_with(NAME_DS_UNBOUND));
        assert_eq!(site::last_reject(), Some(Site::DsUnbound));
        {
            let _m = DsMutant::skip_bind();
            assert!(l.finish_layer(Some(0)).is_ok(), "mutant: the unbound final passes");
        }
        l.take("g_wq_0.h0", 1).unwrap();
        assert!(l.finish_layer(Some(0)).is_err(), "the scatter's grad_x0 final is layer 0's");
        l.take("g_embedding.scatter", 1).unwrap();
        assert!(l.finish_layer(Some(0)).is_ok());
        assert!(l.take("g_wq_0.h0", 1).unwrap_err().why.starts_with(NAME_DS_TWICE));
        assert!(l.finish_layer(None).is_err(), "the one-hot final is the head's");
        l.take("g_embedding.scatter", 0).unwrap();
        assert!(l.finish_layer(None).is_ok());
    }

    /// F-05 (author: Deepak Buddha): the tied legs read the same pad with
    /// opposite weights `+-w kappa (1 + X)(1 + X^2)` at the same point.
    #[test]
    fn tied_split_pad_is_read_by_both_legs_with_opposite_weights() {
        let w = lift(Goldilocks::from(77u64));
        let (a, b) = (split_term(1_000, w).unwrap(), split_term(1_000, -w).unwrap());
        assert_eq!((a.offset, a.log_size, a.oracle), (1_000, 2, ORACLE_BOUNDARY));
        assert_eq!((a.point.clone(), a.coef), (b.point.clone(), -b.coef));
        let x = <E as ChallengeField>::basis(1);
        let one = E::one();
        assert_eq!(a.coef, w * (one + x) * (one + x * x));
        assert_eq!(a.point[0] * (one + x), x);
    }

    fn gf(x: u64) -> cv::gf::E {
        cv::gf::E::from_base(cv::gf::F::from_canonical(x).unwrap())
    }

    fn term(offset: u64, log_size: u32, coef: cv::gf::E) -> cv::LinTerm {
        cv::LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: vec![gf(3); log_size as usize], coef }
    }

    /// F-09 (author: Deepak Buddha): `g_W + x0`, `ce_denom + x0` and a mask
    /// term of coefficient 0 are refused; a D-s form (gradient plus mask) passes.
    #[test]
    fn lin_hygiene_refuses_clear_and_zero_coefficient_reads() {
        let t = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD).unwrap();
        let find = |n: &str| t.iter().find(|x| x.name == n).map(|x| (x.offset, x.log_size)).unwrap();
        let grad: Vec<(u64, u64)> =
            t.iter().filter(|x| is_bwd_slot(&x.name)).map(|x| (x.offset, x.offset + (1u64 << x.log_size))).collect();
        let m = find("msc");
        let msc_r = (m.0, m.0 + (1u64 << m.1));
        let (gw, x0, ce) = (find("g_wq_0"), find("x0"), find("ce_denom"));
        let one = cv::gf::E::ONE;
        let lc = |terms: Vec<cv::LinTerm>| LinClaim { terms, value: one };
        let mask = term(m.0 + 25_968, 4, one);
        assert!(lin_hygiene(&[lc(vec![term(gw.0, gw.1, one), mask.clone()])], &grad, msc_r, true).is_ok(), "control: D-s form");
        let e = lin_hygiene(&[lc(vec![term(gw.0, gw.1, one), term(x0.0, x0.1, one)])], &grad, msc_r, true).unwrap_err();
        assert!(e.starts_with(NAME_GRAD_UNMASKED), "g_W + x0: {e}");
        assert!(lin_hygiene(&[lc(vec![term(ce.0, ce.1, one), term(x0.0, x0.1, one)])], &grad, msc_r, true).is_err(), "ce_denom + x0");
        let zero = term(m.0 + 25_968, 4, cv::gf::E::ZERO);
        let e = lin_hygiene(&[lc(vec![term(gw.0, gw.1, one), zero.clone()])], &grad, msc_r, true).unwrap_err();
        assert!(e.starts_with(NAME_LIN_ZERO), "1 g_W + 0 mask: {e}");
        assert!(lin_hygiene(&[lc(vec![term(gw.0, gw.1, one), term(x0.0, x0.1, one)])], &grad, msc_r, false).is_ok(), "open profile");
        assert!(lin_hygiene(&[lc(vec![term(x0.0, x0.1, one), zero])], &grad, msc_r, false).is_err(), "coef 0 in any profile");
        assert!(is_bwd_slot("ce_denom") && is_bwd_slot("loss_mask") && is_bwd_slot("drms_dot_16") && !is_bwd_slot("x0"));
        assert!(grad.iter().any(|&(a, _)| a == ce.0), "ce_denom is a backward slot of the table");
    }

    #[test]
    fn pe_dims_refuse_by_name() {
        assert!(check_pe_dims((1, 256, 8), [8, 256, 256, 4, 1, 64, 1024]).is_ok());
        site::clear_reject();
        let e = check_pe_dims((1, 256, 8), [8, 256, 256, 4, 1, 64, 2048]).unwrap_err();
        assert!(e.why.starts_with(NAME_PE_DIMS));
        assert_eq!(site::last_reject(), Some(Site::PeDims));
    }

    #[test]
    fn the_bwd_design_takes_the_backward_layout_and_the_route_takes_it_at_dev_only() {
        use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B};
        use zkml_verifier::statement_v14::STMT_V14;
        let sh = (1, 256, 8);
        let fwd = Some(LayerDesign(0x18));
        let bwd = Some(LayerDesign(0x18 | crate::skel::LD_BWD));
        assert_eq!(pe_layout_for(sh, fwd), pe_shapes(sh));
        assert_eq!(pe_layout_for(sh, bwd).map(|x| x.1), Some((24, 3)));
        for d in [zkml_verifier::statement_v14::DESIGN_M1_CHAIN, zkml_verifier::fasr_next::DESIGN_M1_CHAIN_DECLARED] {
            assert_eq!(pe_layout_for(sh, Some(LayerDesign(d))).map(|x| x.1), Some((25, 3)), "{d:#x}: the B3 region");
        }
        let st = crate::skel::Stages { full: true, c2p: true, bwd: true, ..Default::default() };
        assert_eq!(route_ok(st, STMT_V14).unwrap_err(), NAME_BWD_ROUTE);
        assert_eq!(route_ok(crate::skel::Stages { c2p: false, ..st }, STMT_DEV).unwrap_err(), NAME_BWD_ROUTE);
        for v in [STMT_DEV, STMT_DEV_C1B] {
            assert!(route_ok(st, v).is_ok(), "{v:#x}");
        }
        for v in [STMT_V14, STMT_DEV, STMT_DEV_C1B] {
            assert!(route_ok(crate::skel::Stages { bwd: false, ..st }, v).is_ok(), "forward at {v:#x}");
        }
        assert!(bwd_shape_ok((1, 256, 8)) && bwd_shape_ok((1, 256, 2)));
        assert!(!bwd_shape_ok((1, 8192, 8)) && !bwd_shape_ok((1, 4096, 16)) && !bwd_shape_ok((2, 256, 8)));
    }

    // ---- F-11 to F-14

    fn close_open(s: &mut Sched, led: &DsLedger, i: usize) -> Result<(), (usize, String)> {
        if let Some(j) = s.selected() {
            led.finish_layer(Some(j as u32)).map_err(|e| (i, e.why))?;
            s.finish().map_err(|e| (i, e))?;
        }
        Ok(())
    }

    /// The verifier's P4 walk over `order`, no proof: P2 ascending, then each
    /// unit with its layer open (layers above it finished first, even with no
    /// unit run), its finals taken at once and the head's at `O_end`. `Ok`:
    /// the units and the given points run, each with its own layer begun.
    fn walk(order: &[DsSpec], layers: usize) -> Result<(usize, usize), (usize, String)> {
        let mut s = Sched::new(layers);
        for l in 0..layers {
            s.p2(l).unwrap();
        }
        let mut led = DsLedger::new(order);
        let mut given = 0;
        for (i, spec) in order.iter().enumerate() {
            if let Some(l) = spec.final_layers().into_iter().flatten().max().map(|l| l as usize) {
                if s.selected() != Some(l) {
                    close_open(&mut s, &led, i)?;
                    for j in (l + 1..layers).rev() {
                        if s.phase(j) == Some(Phase::P2) {
                            s.select(j).map_err(|e| (i, e))?;
                            s.begin().map_err(|e| (i, e))?;
                            close_open(&mut s, &led, i)?;
                        }
                    }
                    if s.phase(l) == Some(Phase::P2) {
                        s.select(l).map_err(|e| (i, e))?;
                        s.begin().map_err(|e| (i, e))?;
                    }
                }
            }
            let mut ls: Vec<u32> = spec.final_layers().into_iter().flatten().collect();
            ls.dedup();
            ds_order(&s, true, true, &ls).map_err(|e| (i, e))?;
            if spec.kind.source() == PointSource::Given {
                match spec.layer {
                    Some(l) if s.phase(l as usize) != Some(Phase::Begun) => {
                        return Err((i, format!("given point of {} with layer {l} not begun", spec.name())));
                    }
                    Some(_) => {}
                    None => head_open(&s).map_err(|e| (i, e))?,
                }
                given += 1;
            }
            led.owe(&closing(spec)).map_err(|e| (i, e.why))?;
            for (a, fl) in spec.final_layers().into_iter().enumerate() {
                if fl.is_some() {
                    led.take(&spec.name(), a).map_err(|e| (i, e.why))?;
                }
            }
        }
        let n = order.len();
        close_open(&mut s, &led, n)?;
        for spec in order {
            for (a, fl) in spec.final_layers().into_iter().enumerate() {
                if fl.is_none() {
                    led.take(&spec.name(), a).map_err(|e| (n, e.why))?;
                }
            }
        }
        led.finish_layer(None).map_err(|e| (n, e.why))?;
        led.finish().map_err(|e| (n, e.why))?;
        if !s.done() {
            return Err((n, "a layer never finished".into()));
        }
        Ok((n, given))
    }

    /// F-11 (author: Deepak Buddha): the frozen order is the verifier's
    /// reverse pass: each layer opens once (`L-1 .. 0`), every unit runs with
    /// its receiver layer open and every given point with its own layer begun
    /// (the head's before any layer closes); no deadlock. The ascending order
    /// (split, layers `0 .. L-1`, head) deadlocks at the first layer-1 unit,
    /// even when the walk finishes the layers above layer 0 first.
    #[test]
    fn the_frozen_order_is_the_reverse_pass_and_the_ascending_order_deadlocks() {
        let g = nano();
        let mut n = 0;
        for (gains, units, per) in [(true, 142usize, 17usize), (false, 125, 15)] {
            let s = ds_schedule(&g, gains);
            assert_eq!(walk(&s, 8), Ok((units, 19)), "gains {gains}: 17 drms_dot, ce_denom, tgt");
            let mut asc = s.clone();
            asc.sort_by_key(|x| match (x.kind, x.layer) {
                (DsKind::Scatter | DsKind::HeadDu, _) => -1i64,
                (_, Some(l)) => i64::from(l),
                (_, None) => 8,
            });
            assert_eq!(asc[0].kind, DsKind::Scatter);
            let (i, why) = walk(&asc, 8).unwrap_err();
            assert_eq!(i, 2 + per, "the first layer-1 unit: {why}");
            assert!(why.contains("receiver layer 1 is Some(Done)"), "{why}");
            n += 2;
        }
        assert_eq!(walk(&ds_schedule(&PeGeo::nano_8m(256, 2), true), 2), Ok((40, 7)));
        assert_eq!(n, 4);
    }

    /// F-12 (author: Deepak Buddha): the round blocks of every D-s unit
    /// (23,696 cells at Nano) and all 1,024 backward scalar groups fit the
    /// slot with no overlap among them, with the head frame or with the
    /// forward scalar region; group 1,025 is refused by name.
    #[test]
    fn the_whole_d_s_schedule_and_1024_scalar_groups_fit_with_no_overlap() {
        let g = nano();
        let geo = HeadGeo::nano(2_621_440, true);
        let head_end = geo.round_cell(NANO_HEAD_ROUNDS, 0);
        let fwd_lo = geo.scal_cell(NANO_HEAD_ROUNDS, 0, 0).unwrap();
        for (gains, span) in [(true, 23_696u64), (false, 18_800)] {
            let mut f = DsFrames::new(&geo, NANO_HEAD_ROUNDS).unwrap();
            let mut spans = Vec::new();
            for s in ds_schedule(&g, gains) {
                let (k, base, nf) = s.kind.rounds(&g);
                let degs = ds_degs(k, base, nf).0;
                for (&at, &d) in f.alloc_blocks(&degs).unwrap().iter().zip(&degs) {
                    spans.push((at, at + block_cells(d).unwrap() as u64));
                }
            }
            assert_eq!(f.cur - f.lo, span, "gains {gains}");
            let n_blocks = spans.len();
            for _ in 0..NANO_BWD_SCAL_GROUPS {
                let at = f.alloc_scalar(1).unwrap();
                spans.push((at, at + 4));
            }
            assert!(f.alloc_scalar(1).unwrap_err().contains("D-s scalar overflow"), "group 1,025");
            spans.sort();
            assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "disjoint");
            assert_eq!(spans.len(), n_blocks + NANO_BWD_SCAL_GROUPS as usize);
            assert!(spans[0].0 >= head_end, "above the head frame");
            assert!(spans.last().unwrap().1 <= fwd_lo, "below the forward scalar region");
        }
        assert!(NANO_BWD_SCAL_GROUPS >= 200, "the F-12 floor");
    }

    /// A Nano verifier at mode 7 (private weights), screened at the forward
    /// design, then set to the bwd design and the C1b byte (no backward
    /// tail on its section), with both roots absorbed.
    #[cfg(feature = "field_k3")]
    fn nano_v(boundary: [u8; 32]) -> V4Verifier {
        use super::super::tests::{f6_of, stmt};
        use crate::fasr_next::c2p_verify::verify::MODE_H1K3E;
        let st = stmt((1, 256, 8), 1, MODE_H1K3E, None);
        let sec = put_f6(&f6_of(&st, vec![vec![]; 8], [0; 32], boundary, Some([6; 32]), vec![]));
        let mut v = V4Verifier::new(st, &sec, Doors::TestShapes).expect("screen");
        v.st.design = Some(LayerDesign(zkml_verifier::statement_v13::LD_FULL | zkml_verifier::statement_v13::LD_C2P | crate::skel::LD_BWD));
        v.st.sv.stmt_version = zkml_verifier::fasr_next::STMT_DEV_C1B;
        v.head = Head::Br14;
        v
    }

    #[cfg(feature = "field_k3")]
    type Plant<'a> = &'a dyn Fn(&str, &mut Sched);

    /// Every unit of `run` on `v` in schedule order: P2 ascending, the unit's
    /// layer selected and begun when it is next, `plant` on the unit's name,
    /// then the unit at random wire values; finals taken as in [`walk`].
    #[cfg(feature = "field_k3")]
    fn drive(v: &mut V4Verifier, run: &mut DsRun, ch: &mut Blake3Chain, plant: Plant) -> Result<usize, (usize, Refused)> {
        let g = nano();
        let mut r = StdRng::seed_from_u64(0xF11);
        for l in 0..v.sched.layers() {
            v.sched.p2(l).unwrap();
        }
        let mut i = 0;
        while let Some(spec) = run.next_spec().cloned() {
            let need = spec.final_layers().into_iter().flatten().max().map(|l| l as usize);
            if let Some(l) = need.filter(|&l| v.sched.selected() != Some(l) && v.sched.phase(l) == Some(Phase::P2)) {
                if let Some(j) = v.sched.selected() {
                    run.ledger().finish_layer(Some(j as u32)).map_err(|e| (i, e))?;
                    v.sched.finish().unwrap();
                }
                v.sched.select(l).unwrap();
                v.sched.begin().unwrap();
            }
            plant(&spec.name(), &mut v.sched);
            let (k, base, nf) = spec.kind.rounds(&g);
            let rounds: Vec<Vec<E>> = ds_degs(k, base, nf).0.iter().map(|&d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
            let finals: Vec<E> = (0..nf).map(|_| E::rand(&mut r)).collect();
            let unit = MaskedUnit { mu_t: Some(E::rand(&mut r)), rounds: &rounds, finals: &finals };
            let given: Option<Vec<E>> =
                (spec.kind.source() == PointSource::Given).then(|| (0..spec.kind.point_log(&g).unwrap()).map(|_| E::rand(&mut r)).collect());
            let a = (spec.kind == DsKind::Scatter).then(|| E::rand(&mut r));
            let c = run.unit(v, ch, &unit, given.as_deref(), a).map_err(|e| (i, e))?;
            for (atom, fl) in c.spec.final_layers().into_iter().enumerate() {
                if fl.is_some() {
                    run.ledger().take(&c.spec.name(), atom).map_err(|e| (i, e))?;
                }
            }
            i += 1;
        }
        if let Some(j) = v.sched.selected() {
            run.ledger().finish_layer(Some(j as u32)).map_err(|e| (i, e))?;
            v.sched.finish().unwrap();
        }
        for spec in run.schedule().to_vec() {
            for (atom, fl) in spec.final_layers().into_iter().enumerate() {
                if fl.is_none() {
                    run.ledger().take(&spec.name(), atom).map_err(|e| (i, e))?;
                }
            }
        }
        run.ledger().finish_layer(None).map_err(|e| (i, e))?;
        Ok(i)
    }

    /// F-11 (author: Deepak Buddha): 1 verifier runs every D-s unit of the
    /// schedule in a full reverse pass (head, layers 7 .. 0, the split) with
    /// no deadlock: 142 closings, every final bound, C-6 and CopyTie pass.
    /// A layer closed before its units, a head point after a layer closed and
    /// the scatter after layer 0 closed are refused at the order check.
    #[cfg(feature = "field_k3")]
    #[test]
    fn ds_run_takes_the_full_reverse_pass_with_no_deadlock() {
        let run_with = |plant: Plant| {
            let mut v = nano_v([8; 32]);
            let mut ch = chain();
            let tok = absorb_root6(&v, &mut ch).unwrap();
            assert!(tok.is_some(), "private weights frame msc/root6");
            let mut run = DsRun::new(&v, tok, DsScales::default(), LossMask::Full).map_err(|e| e.why).expect("DsRun");
            let r = drive(&mut v, &mut run, &mut ch, plant);
            (r, run, v)
        };
        let (r, run, v) = run_with(&|_, _| {});
        assert_eq!(r.map_err(|(i, e)| format!("unit {i}: {}", e.why)), Ok(142));
        assert!(v.sched.done(), "every layer closed once");
        assert_eq!(v.lambda.lin.len(), 142, "1 closing per unit");
        assert_eq!(run.finish(&v), Ok(()), "every unit, every final, C-6, CopyTie");
        let shut7 = |u: &str, s: &mut Sched| {
            if u == "drms_dot_15" {
                s.finish().unwrap();
            }
        };
        let head_late = |u: &str, s: &mut Sched| {
            if u == "ce_denom" {
                s.select(7).unwrap();
                s.begin().unwrap();
                s.finish().unwrap();
            }
        };
        let scatter_late = |u: &str, s: &mut Sched| {
            if u == "g_embedding.scatter" {
                s.finish().unwrap();
            }
        };
        let plants: [(usize, &str, Plant); 3] =
            [(4, "receiver layer 7", &shut7), (0, "head point after layer 7 closed", &head_late), (140, "receiver layer 0", &scatter_late)];
        let mut n = 0;
        for (want, why, plant) in plants {
            site::clear_reject();
            let (r, _, v) = run_with(plant);
            let (i, e) = r.expect_err("planted order");
            assert_eq!(site::last_reject(), Some(Site::DsRhoOrder), "{}", e.why);
            assert_eq!((i, e.site), (want, V4Site::TranscriptOrder), "{}", e.why);
            assert!(e.why.starts_with(NAME_DS_ORDER) && e.why.contains(why), "{}", e.why);
            assert_eq!(v.lambda.lin.len(), want, "no closing at or past the refusal");
            n += 1;
        }
        assert_eq!(n, 3);
    }

    /// F-13 (author: Deepak Buddha): the `msc/root6` token holds the root it
    /// framed; a D-s run takes only the token of its own statement's root.
    #[cfg(feature = "field_k3")]
    #[test]
    fn ds_run_takes_only_the_root6_token_of_its_own_root() {
        let new = |v: &V4Verifier, tok: Option<Root6>| DsRun::new(v, tok, DsScales::default(), LossMask::Full).err().map(|e| e.why);
        let (a, b) = (nano_v([8; 32]), nano_v([7; 32]));
        let tok = |v: &V4Verifier| absorb_root6(v, &mut chain()).unwrap();
        assert_eq!(tok(&a).map(|t| *t.root()), Some([8; 32]));
        assert_eq!(new(&a, tok(&a)), None, "control: its own root");
        assert_eq!(new(&b, tok(&a)).as_deref(), Some(NAME_DS_ROOT6_BIND), "a token of another root");
        assert_eq!(new(&a, tok(&b)).as_deref(), Some(NAME_DS_ROOT6_BIND));
        assert!(new(&a, None).unwrap().starts_with(NAME_DS_ROOT6), "no token");
    }

    /// F-13 (author: Deepak Buddha): under the bwd design `O_end` runs C-6
    /// itself, before the opening: a clear single claim on a backward slot is
    /// refused by name; the forward design (no hook) and a clean bwd run go
    /// on past the hook.
    #[cfg(feature = "field_k3")]
    #[test]
    fn o_end_runs_the_clear_gradient_screen_under_the_bwd_design() {
        use crate::fasr_next::c2p_verify::verify::SETTLED;
        use crate::transcript::Transcript;
        let t = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD).unwrap();
        let gw = t.iter().find(|x| x.name == "g_wq_0").unwrap().clone();
        let end = |bwd: bool, clear: bool| -> (String, Option<Site>) {
            let mut v = nano_v([8; 32]);
            if !bwd {
                v.st.design = Some(LayerDesign(zkml_verifier::statement_v13::LD_FULL | zkml_verifier::statement_v13::LD_C2P));
            }
            for l in 0..8 {
                v.sched.p2(l).unwrap();
            }
            for l in (0..8).rev() {
                v.sched.select(l).unwrap();
                v.sched.begin().unwrap();
                v.sched.finish().unwrap();
            }
            if clear {
                let one = cv::gf::E::ONE;
                let c = crate::fasr_next::c2p_verify::Claim { offset: gw.offset, log_size: gw.log_size, point: vec![one; gw.log_size as usize], value: one };
                v.claim(ORACLE_BOUNDARY, c).unwrap();
            }
            site::clear_reject();
            let r = v.o_end_with(&mut Transcript::new(b"tv-ds-oend"), &SETTLED, None, None, None);
            (r.err().map_or_else(|| "ACCEPT".into(), |e| e.why), site::last_reject())
        };
        let (e, s) = end(true, true);
        assert!(e.starts_with(NAME_GRAD_CLEAR), "bwd design, clear g_W claim: {e}");
        assert_eq!(s, Some(Site::GradInClear));
        let (f, _) = end(false, true);
        assert!(!f.starts_with(NAME_GRAD_CLEAR), "control: the forward design has no hook: {f}");
        let (c, _) = end(true, false);
        assert!(!c.starts_with(NAME_GRAD_CLEAR) && !c.starts_with(NAME_BWD_DESIGN), "control: a clean bwd run passes the hook: {c}");
    }

    /// F-14 (author: Deepak Buddha): the `BR14` hook of the driver frames
    /// `msc/root6` through [`absorb_root6`] with the bytes of the inline frame
    /// and keeps the token for 1 take; the open profile frames nothing.
    #[cfg(feature = "field_k3")]
    #[test]
    fn the_br14_hook_frames_root6_through_absorb_root6_and_keeps_the_token() {
        use super::super::tests::{f6_of, stmt};
        use crate::fasr_next::c2p_verify::verify::{MODE_H1K3E, MODE_OPEN};
        use crate::fasr_next::tview::TView;
        use crate::skel::v4drv;
        use crate::transcript::Transcript;
        let mut n = 0;
        for mode in [MODE_H1K3E, MODE_OPEN] {
            let st = stmt((1, 128, 1), 1, mode, None);
            let mask = (mode == MODE_H1K3E).then_some([6; 32]);
            let model = if mode == MODE_H1K3E { [0; 32] } else { [9; 32] };
            let sec = put_f6(&f6_of(&st, vec![vec![]], model, [8; 32], mask, vec![]));
            let v = V4Verifier::new(st.clone(), &sec, Doors::TestShapes).expect("screen");
            let (root, mr, br) = (v.msc_root6(), v.model_record().bytes(), v.boundary_record().bytes());
            v4drv::install(v);
            let mut t = Transcript::new(b"tv-ds-root6");
            v4drv::absorb_sb14_with(&mut t, Some(&st.sb14())).expect("sb14");
            v4drv::absorb_mr14(&mut t).expect("mr14");
            v4drv::absorb_br14(&mut t).expect("br14");
            let (tok, again) = (v4drv::take_root6(), v4drv::take_root6());
            assert!(v4drv::take().is_some());
            let records = || {
                let mut x = Transcript::new(b"tv-ds-root6");
                for b in [st.sb14(), mr.clone(), br.clone()] {
                    x.absorb_bytes(&b);
                }
                x
            };
            let mut inline = records();
            if let Some(r) = root {
                TView::new(&mut inline).absorb(MSC_ROOT6, &r);
                assert_ne!(t.digest(), records().digest(), "control: the frame is on t");
            }
            assert_eq!(t.digest(), inline.digest(), "mode {mode}: the bytes of the inline frame");
            assert_eq!(tok.map(|x| *x.root()), root, "mode {mode}: the token holds the framed root");
            assert!(again.is_none(), "the token is taken once");
            n += 1;
        }
        assert_eq!(n, 2);
    }
}
