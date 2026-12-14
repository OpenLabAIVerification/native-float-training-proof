//! TV M1 (DEV, not of record): the backward section of the composed step
//! proof (ruling D25: 1 proof and 1 verifier per step). Author: Deepak Buddha.
//!
//! A version-4 statement with the design `full,c2p,bwd` (`0x38`, at 0xF4 or
//! 0xF5 only, mode 7, Llama Nano 8M at `PE(1, 256, 8)` or `PE(1, 256, 2)`)
//! proves the forward of `skel::v4v` and the D-s units of
//! [`bwd::ds_schedule`] in 1 file, with 1 `O_end` over oracles 5 and 6 at the
//! M1 layout (`PeOpts::M1_BWD`: gains on oracle 5, the backward slots and
//! the larger `msc` slot on oracle 6).
//!
//! File: the format-8 section of the forward, then after the `O_end` wire
//! `u64 len || M1BwdPayload::encode()`. A forward file has no such bytes.
//!
//! Transcript `t` (the forward's), prover and verifier alike:
//! 1. `SB14` with row 12 = `0x38`, `MR14`, P1, `BR14` and `msc/root6`, the
//!    P2 of every layer: all as the forward, at the M1 shapes.
//! 2. Right after the P2 of the last layer, before the head
//!    (`v4drv::bwd_section`): [`absorb_bwd_statement`], then each unit in
//!    schedule order. A Given unit first draws its point with
//!    [`bwd_given_point`] (the wire copy must equal it); each unit then runs
//!    `DsRun::unit` on `TView(t)`.
//! 3. The head (its frame at `ds_geo`), the layers `L-1 .. 0`, the embed
//!    gather, then `O_end` with the D-s closings in `Lambda`.
//!
//! What a PASS leaves open (the verdict line names each one):
//! * No receiver takes the D-s finals yet (no backward layer proof): they are
//!   taken unbound and counted.
//! * The backward weight DS list (`v4drv::bwd_ds_count`, 105 at `L = 8`) is
//!   not in the proof: the count is the forward schedule, the head units and
//!   the D-s units.
//! * The backward statement (loss mask, CE scale, D-s scales, next model
//!   root) is the file's own unless the auditor pins its digest.

use super::m1_wire::{get_mask, get_unit, given_point, put_mask, put_unit, WireDsUnit, NAME_M1_SCATTER};
use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::fasr_next::fs::{FsChain, Tag};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as E;
use crate::proof_wire::{get_e, get_es, put_e, put_es};
use crate::skel::v4v::bwd::{self, DsKind, DsRun, DsScales, PointSource, Root6, NAME_DS_POINT, NAME_DS_ROOT6, NAME_DS_SCHEDULE};
use crate::skel::v4v::bwd_head::{self, CeScale, LossMask};
use crate::skel::v4v::masked_arm::MaskedUnit;
use crate::skel::v4v::{Refused, V4Site, V4Verifier};
use crate::transcript::Transcript;
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAGIC: [u8; 8] = *b"TVBWDSEC";
pub const VERSION: u32 = 1;
pub const BWD_STMT: Tag = Tag::new(b"tv/bwd_stmt");
const STMT_DIGEST_LABEL: &[u8] = b"tv.bwd.stmt.v1";

pub use crate::skel::v4v::bwd::NAME_BWD_PAYLOAD;
pub const NAME_BWD_STMT_PIN: &str = "backward statement differs from the auditor's pin";
pub const NAME_BWD_UNITS: &str = "backward section: unit count off the D-s schedule";

/// The backward section of 1 composed step proof. [`LossMask::Private`]
/// encodes but never decodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct M1BwdPayload {
    pub loss_mask: LossMask,
    pub ce_scale: CeScale,
    pub ds_scales: DsScales,
    /// 142 at Nano with gains, in [`bwd::ds_schedule`] order.
    pub units: Vec<WireDsUnit>,
    /// Bound on `t`, never verified here.
    pub adamw_mr_next: Option<[u8; 32]>,
}

impl M1BwdPayload {
    fn put_statement(&self, w: &mut Vec<u8>) {
        put_mask(w, &self.loss_mask);
        let c = &self.ce_scale;
        wire::put_u64(w, c.n);
        for x in [c.bits, c.mant, c.shift] {
            wire::put_u32(w, x);
        }
        let d = &self.ds_scales;
        for x in [d.s_a_n1, d.s_a_normed, d.s_a_h_op] {
            wire::put_u32(w, x as u32);
        }
        wire::put_opt(w, &self.adamw_mr_next, |w, m| wire::put_arr32(w, m));
    }

    /// The payload of the `tv/bwd_stmt` frame.
    pub fn statement_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        self.put_statement(&mut w);
        w
    }

    /// The digest an auditor pins (`--expect-bwd-statement`).
    pub fn statement_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(STMT_DIGEST_LABEL);
        h.update(&self.statement_bytes());
        *h.finalize().as_bytes()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = MAGIC.to_vec();
        wire::put_u32(&mut w, VERSION);
        self.put_statement(&mut w);
        wire::put_vec(&mut w, &self.units, put_unit);
        w
    }

    /// Refuses a bad magic or version, truncation, an unknown tag, a field
    /// limb `>= p`, a non-canonical mask, and any byte left over.
    pub fn decode(b: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(b);
        if r.take(8)? != &MAGIC[..] || r.u32()? != VERSION {
            return Err(WireError::BadFraming);
        }
        let loss_mask = get_mask(&mut r)?;
        let ce_scale = CeScale { n: r.u64()?, bits: r.u32()?, mant: r.u32()?, shift: r.u32()? };
        let ds_scales = DsScales { s_a_n1: r.u32()? as i32, s_a_normed: r.u32()? as i32, s_a_h_op: r.u32()? as i32 };
        let adamw_mr_next = r.opt(|r| r.arr32())?;
        let units = r.vec(get_unit)?;
        r.finish()?;
        Ok(M1BwdPayload { loss_mask, ce_scale, ds_scales, units, adamw_mr_next })
    }
}

// ---- the chained section, wire v2 (Stage B.2 spec 5.1)

pub const CHAIN_MAGIC: [u8; 8] = *b"TVBWDCH2";
pub const CHAIN_VERSION: u32 = 4;
const CHAIN_STMT_DIGEST_LABEL: &[u8] = b"tv.bwd.stmt.v3";
pub const NAME_CHAIN_COUNTS: &str = "chained section: count off the schedule";
pub const NAME_CHAIN_TOKENS: &str = "chained section without the statement's public token ids";

/// 1 masked unit on the v2 wire: no given point (P2-4) and no clear amax.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireMaskedUnit {
    pub mu_t: E,
    pub round_polys: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

/// 1 raised backward weight DS: rounds in form (b), the last of degree 3, and `A`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireRaisedWds {
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub a: E,
}

/// The backward port units of 1 layer, in `bwd_layer::bwd_port_units` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireLayerBwd {
    pub layer: u32,
    pub units: Vec<WireMaskedUnit>,
}

/// The chained backward section (`TVBWDCH2`). [`LossMask::Private`] encodes
/// but never decodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct M1BwdChainPayload {
    pub shape: (u32, u32, u32),
    pub gains: bool,
    pub loss_mask: LossMask,
    pub ce_scale: CeScale,
    pub ds_scales: DsScales,
    /// Committed final RMSNorm row-scale fraction exponent (`rowscale_fracs[SLOT_FINAL]`).
    pub final_rf_frac: u32,
    /// `2L` entries: the frac of `rowscale_vec_v`, `rowscale_fracs[v + 1]`.
    pub layer_rf_fracs: Vec<u32>,
    pub adamw_mr_next: Option<[u8; 32]>,
    /// 142 at Nano with gains, in [`bwd::ds_schedule`] order.
    pub ds_units: Vec<WireMaskedUnit>,
    /// The masked tied-embedding scatter leg, absorbed before `emb_scatter`.
    pub a_scat: E,
    /// 55 at Nano with gains, in `bwd_layer::aux_schedule` order.
    pub aux_units: Vec<WireMaskedUnit>,
    /// 18 at Nano with gains (15 without), in `HEAD_DIRECT_LIN` order.
    pub head_direct: Vec<E>,
    /// 105 at Nano: the backward entries of `schedule_ks_m1_exec_dims`, in order.
    pub wds_bwd: Vec<WireRaisedWds>,
    /// `L` entries, layers `L-1 .. 0`.
    pub layers: Vec<WireLayerBwd>,
    /// `head_normed_fwd_tie`, run at the forward head; `None` only in the prover's replay.
    pub head_tie: Option<WireMaskedUnit>,
}

fn put_masked(w: &mut Vec<u8>, u: &WireMaskedUnit) {
    put_e(w, u.mu_t);
    wire::put_vec(w, &u.round_polys, |w, m| put_es(w, m));
    put_es(w, &u.finals);
}

fn get_masked(r: &mut Reader<'_>) -> Result<WireMaskedUnit, WireError> {
    Ok(WireMaskedUnit { mu_t: get_e(r)?, round_polys: r.vec(get_es)?, finals: get_es(r)? })
}

impl M1BwdChainPayload {
    fn put_statement(&self, w: &mut Vec<u8>) {
        let (b, s, l) = self.shape;
        for x in [b, s, l] {
            wire::put_u32(w, x);
        }
        wire::put_bool(w, self.gains);
        put_mask(w, &self.loss_mask);
        let c = &self.ce_scale;
        wire::put_u64(w, c.n);
        for x in [c.bits, c.mant, c.shift] {
            wire::put_u32(w, x);
        }
        let d = &self.ds_scales;
        for x in [d.s_a_n1, d.s_a_normed, d.s_a_h_op] {
            wire::put_u32(w, x as u32);
        }
        wire::put_u32(w, self.final_rf_frac);
        wire::put_vec(w, &self.layer_rf_fracs, |w, x| wire::put_u32(w, *x));
        wire::put_opt(w, &self.adamw_mr_next, |w, m| wire::put_arr32(w, m));
    }

    /// The payload of the `tv/bwd_stmt` frame of a chained section.
    pub fn statement_bytes(&self) -> Vec<u8> {
        let mut w = CHAIN_MAGIC.to_vec();
        self.put_statement(&mut w);
        w
    }

    /// The digest an auditor pins; it binds the chained form (label v2).
    pub fn statement_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(CHAIN_STMT_DIGEST_LABEL);
        h.update(&self.statement_bytes());
        *h.finalize().as_bytes()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = CHAIN_MAGIC.to_vec();
        wire::put_u32(&mut w, CHAIN_VERSION);
        self.put_statement(&mut w);
        wire::put_vec(&mut w, &self.ds_units, put_masked);
        put_e(&mut w, self.a_scat);
        wire::put_vec(&mut w, &self.aux_units, put_masked);
        put_es(&mut w, &self.head_direct);
        wire::put_vec(&mut w, &self.wds_bwd, |w, x| {
            put_e(w, x.mu_t);
            wire::put_vec(w, &x.rounds, |w, m| put_es(w, m));
            put_e(w, x.a);
        });
        wire::put_vec(&mut w, &self.layers, |w, x| {
            wire::put_u32(w, x.layer);
            wire::put_vec(w, &x.units, put_masked);
        });
        wire::put_opt(&mut w, &self.head_tie, put_masked);
        w
    }

    /// Refuses a bad magic or version, truncation, a field limb `>= p`, a
    /// non-canonical mask, and any byte left over.
    pub fn decode(b: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(b);
        if r.take(8)? != &CHAIN_MAGIC[..] || r.u32()? != CHAIN_VERSION {
            return Err(WireError::BadFraming);
        }
        let shape = (r.u32()?, r.u32()?, r.u32()?);
        let gains = r.bool()?;
        let loss_mask = get_mask(&mut r)?;
        let ce_scale = CeScale { n: r.u64()?, bits: r.u32()?, mant: r.u32()?, shift: r.u32()? };
        let ds_scales = DsScales { s_a_n1: r.u32()? as i32, s_a_normed: r.u32()? as i32, s_a_h_op: r.u32()? as i32 };
        let final_rf_frac = r.u32()?;
        let layer_rf_fracs = r.vec(|r| r.u32())?;
        let adamw_mr_next = r.opt(|r| r.arr32())?;
        let ds_units = r.vec(get_masked)?;
        let a_scat = get_e(&mut r)?;
        let aux_units = r.vec(get_masked)?;
        let head_direct = get_es(&mut r)?;
        let wds_bwd = r.vec(|r| Ok(WireRaisedWds { mu_t: get_e(r)?, rounds: r.vec(get_es)?, a: get_e(r)? }))?;
        let layers = r.vec(|r| Ok(WireLayerBwd { layer: r.u32()?, units: r.vec(get_masked)? }))?;
        let head_tie = r.opt(get_masked)?;
        r.finish()?;
        Ok(M1BwdChainPayload {
            shape,
            gains,
            loss_mask,
            ce_scale,
            ds_scales,
            final_rf_frac,
            layer_rf_fracs,
            adamw_mr_next,
            ds_units,
            a_scat,
            aux_units,
            head_direct,
            wds_bwd,
            layers,
            head_tie,
        })
    }
}

/// Test plants of the chained verifier: each turns off 1 check, so a paired
/// forgery must pass under it and be refused without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BwdMutant {
    SkipFinals,
    SkipBind,
    WrongCeScale,
    SkipAuxReceiver,
    SkipWdsReceiver,
    DropWdsRaise,
}

impl BwdMutant {
    pub const ALL: [BwdMutant; 6] = [
        BwdMutant::SkipFinals,
        BwdMutant::SkipBind,
        BwdMutant::WrongCeScale,
        BwdMutant::SkipAuxReceiver,
        BwdMutant::SkipWdsReceiver,
        BwdMutant::DropWdsRaise,
    ];
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static MUTANT: std::cell::Cell<Option<BwdMutant>> = const { std::cell::Cell::new(None) };
}

/// Set the plant of this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_mutant(m: Option<BwdMutant>) {
    MUTANT.with(|c| c.set(m));
}

/// Is the plant `m` on? Always false in a build without test support.
pub fn mutant(m: BwdMutant) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return MUTANT.with(|c| c.get()) == Some(m);
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = m;
        false
    }
}

/// V-M1 for the chained section, before any event: every count of the
/// frozen schedules and every round length of the raised instances. A
/// verifier passes `require_head_tie`; the prover screens before its head tie.
pub fn screen_chain_payload(shape: (u32, u32, u32), gains: bool, p: &M1BwdChainPayload, require_head_tie: bool) -> Result<(), Refused> {
    use crate::skel::msc_prove::schedule_ks_m1_exec_dims;
    use crate::skel::v4v::bwd_layer::{aux_schedule, bwd_port_units, head_direct};
    let Some(g) = PeGeo::of_shape(shape).filter(|g| g.nano) else {
        return no(V4Site::Shape, format!("{}: PE{shape:?}", bwd::NAME_BWD_LAYOUT));
    };
    if p.shape != shape || p.gains != gains {
        return no(V4Site::Statement, format!("{NAME_CHAIN_COUNTS}: section of PE{:?} gains {}, statement PE{shape:?} gains {gains}", p.shape, p.gains));
    }
    let skip = mutant(BwdMutant::SkipFinals);
    let ds = bwd::ds_schedule(&g, gains);
    let aux = aux_schedule(&g, gains);
    let exec = schedule_ks_m1_exec_dims(&bwd::sched_dims_of(&g)).map_err(|why| Refused { site: V4Site::Shape, why })?;
    let bwd_exec: Vec<_> = exec.iter().filter(|e| e.is_bwd).collect();
    let (n_q, n_kv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
    let port = bwd_port_units(n_q, n_kv, crate::resident::reduce::masked_port::CAUSAL_BLOCKS as u32).map_err(|why| Refused { site: V4Site::Shape, why })?;
    let counts = [
        ("D-s units", p.ds_units.len(), ds.len()),
        ("aux units", p.aux_units.len(), aux.len()),
        ("head direct", p.head_direct.len(), head_direct(gains).len()),
        ("raised weight DS", p.wds_bwd.len(), bwd_exec.len()),
        ("layers", p.layers.len(), g.layers as usize),
    ];
    if let Some((what, got, want)) = counts.iter().find(|c| c.1 != c.2) {
        return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: {what} {got}, scheduled {want}"));
    }
    for (u, s) in p.ds_units.iter().zip(&ds) {
        let (k, base, nf) = s.kind.rounds(&g);
        let degs = bwd::ds_degs(k, base, nf).0;
        let shape_ok = u.round_polys.len() == degs.len() && u.round_polys.iter().zip(&degs).all(|(m, &d)| m.len() == d);
        if !shape_ok || (!skip && u.finals.len() != nf) {
            return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: D-s unit {}", s.name()));
        }
    }
    for (u, s) in p.aux_units.iter().zip(&aux) {
        let shape_ok = u.round_polys.len() == s.degs.len() && u.round_polys.iter().zip(&s.degs).all(|(m, &d)| m.len() == d);
        if !shape_ok || (!skip && u.finals.len() != s.finals) {
            return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: aux unit {}", s.name));
        }
    }
    let drop_ok = mutant(BwdMutant::DropWdsRaise);
    for (x, e) in p.wds_bwd.iter().zip(&bwd_exec) {
        let last = x.rounds.last().map_or(0, |m| m.len());
        let lens_ok = x.rounds.len() == e.k && x.rounds[..e.k.saturating_sub(1)].iter().all(|m| m.len() == 2);
        if !lens_ok || (last != 3 && !(drop_ok && last == 2)) {
            return no(V4Site::Shape, format!("{}: {} at layer {:?}", crate::fasr_next::msc::NAME_DROP_RAISE, e.site, e.layer));
        }
    }
    let gr = crate::skel::v4v::bwd_graph::Graph::new(&g, gains)
        .map_err(|why| Refused { site: V4Site::Shape, why })?;
    if p.adamw_mr_next.is_some() {
        return no(V4Site::Statement, format!("{NAME_CHAIN_COUNTS}: adamw_mr_next is unverified in Stage B.2"));
    }
    if p.final_rf_frac > crate::resident::reduce::FRAC_DOMAIN_MAX {
        return no(
            V4Site::Statement,
            format!(
                "{NAME_CHAIN_COUNTS}: final_rf_frac {} > FRAC_DOMAIN_MAX ({})",
                p.final_rf_frac,
                crate::resident::reduce::FRAC_DOMAIN_MAX
            ),
        );
    }
    if p.layer_rf_fracs.len() != 2 * g.layers as usize || p.layer_rf_fracs.iter().any(|&k| k > crate::resident::reduce::FRAC_DOMAIN_MAX) {
        return no(V4Site::Statement, format!("{NAME_CHAIN_COUNTS}: {} layer row-scale fracs off 2L or the domain", p.layer_rf_fracs.len()));
    }
    for (i, lb) in p.layers.iter().enumerate() {
        let want = g.layers - 1 - i as u32;
        if lb.layer != want || lb.units.len() != port.len() {
            return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: layer entry {i} is layer {} with {} units, want {want} with {}", lb.layer, lb.units.len(), port.len()));
        }
        for (j, (u, q)) in lb.units.iter().zip(&port).enumerate() {
            if !skip && u.finals.len() != q.2 as usize {
                return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: layer {} unit {j} finals", lb.layer));
            }
            let key = format!("{}.{}", q.0, q.1);
            let want_degs = gr
                .port(lb.layer, &key)
                .ok_or_else(|| Refused { site: V4Site::Shape, why: format!("{NAME_CHAIN_COUNTS}: layer {} missing port {key}", lb.layer) })?
                .degs();
            if u.round_polys.len() != want_degs.len() || u.round_polys.iter().zip(&want_degs).any(|(m, &d)| m.len() != d) {
                return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: layer {} unit {key} round degrees", lb.layer));
            }
        }
    }
    match &p.head_tie {
        Some(u) => {
            let degs = super::m1_bwd_chain::head_tie_degs(&g).0;
            if u.round_polys.len() != degs.len() || u.round_polys.iter().zip(&degs).any(|(m, &d)| m.len() != d) || u.finals.len() != 1 {
                return no(V4Site::Shape, format!("{NAME_CHAIN_COUNTS}: head_normed_fwd_tie rounds or finals"));
            }
        }
        None if require_head_tie => {
            return no(V4Site::Shape, format!("{}: no head tie unit in the chained section", super::m1_bwd_chain::NAME_HEAD_TIE));
        }
        None => {}
    }
    let stmt = bwd_head::ce_scale(&p.loss_mask, shape.1)?;
    let got = bwd_head::check_ce_scale(stmt, Some((p.ce_scale.n, p.ce_scale.bits)))?;
    if got != p.ce_scale && !mutant(BwdMutant::WrongCeScale) {
        return no(V4Site::Statement, format!("{}: mantissa or shift off the count", bwd_head::NAME_CE_SCALE));
    }
    Ok(())
}

/// What a passed chained step proves, for the verdict line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainSummary {
    pub ds_units: usize,
    pub wds_bwd: usize,
    pub aux_units: usize,
    pub layers: usize,
    pub finals_bound: usize,
    pub finals_want: usize,
    pub waivers: usize,
    /// Oracle-1 claims of the layers (port closings and direct opens).
    pub layer_claims: usize,
    /// Direct opens left off the layer C2' (0 on the contract).
    pub pending_views: usize,
    /// Layer claims the layer C2' openings checked (set at the end).
    pub layer_opened: usize,
    pub statement_pinned: bool,
    pub statement_digest: [u8; 32],
    /// Forward-point ties opened on the layer C2' openings (set at the end).
    pub fwd_ties: usize,
    /// Layers whose C2' opening carried their forward-point ties (set at the end).
    pub fwd_tie_layers: usize,
    /// `head_normed_fwd_tie` ran (set at the end).
    pub head_tied: bool,
}

/// Per layer: views tied to forward P4 points (`X`, `XMid`, `HOp`, `Up`, `Oh`, `Q`, `K`, `V`, `BwdSilu`).
pub const FWD_VIEW_TIES_NANO: usize = 15;
/// Per layer: copy ties `CastStack(i)[0] = 2^wf BwdN1Pre`, `2^wf BwdNormedPre`.
pub const FWD_COPY_TIES: usize = 2;
/// Per layer: exp ties `sum_q eq(r_q, q) D(q) P(h)_q(r_k) = exp(h)(r)`, 1 per head.
pub const FWD_EXP_TIES_NANO: usize = 4;

impl ChainSummary {
    /// Honest DEV summary line for Stage B.2 chained backward: only with every
    /// final routed, no pending view, every layer claim opened, every layer's
    /// forward-point ties and the head tie opened, and no waiver. Names every
    /// condition still open; never a zero-waiver line while one is.
    pub fn open_line(&self) -> Option<String> {
        if self.waivers != 0 || self.finals_bound != self.finals_want || self.finals_want == 0 {
            return None;
        }
        if self.layer_claims == 0 || self.pending_views != 0 || self.layer_opened != self.layer_claims {
            return None;
        }
        let per = FWD_VIEW_TIES_NANO + FWD_COPY_TIES + FWD_EXP_TIES_NANO;
        if !self.head_tied || self.fwd_tie_layers != self.layers || self.fwd_ties != per * self.layers {
            return None;
        }
        let hex: String = self.statement_digest.iter().map(|b| format!("{b:02x}")).collect();
        let pin = if self.statement_pinned { "pinned" } else { "unpinned" };
        Some(format!(
            "DEV M1-bwd ({} D-s + {} bwd W-DS + {} aux + {} layers, {}/{} finals routed, \
             0 pending views, {}/{} layer bwd claims opened on C2', waivers=0); \
             every layer unit an exact field equation (RMSNorm and residual, SwiGLU, RoPE, \
             scores, softmax with committed row dots, values); \
             CE gradient row S-1 weighted 0 (em = 1 - eq(s, S-1)); \
             forward ties closed: head_normed_fwd_tie (masked, O6 normed_final at the forward unembed point), \
             {}/{} layer forward-point ties on C2' (per layer {} views X XMid HOp Up Oh Q K V BwdSilu \
             at forward claim points, {} copy ties BwdN1Pre BwdNormedPre to the committed CastStack wide, \
             {} exp ties P(h) D_pub(h) = exp(h) at the forward exp claims), every layer view column tied; \
             no clip/AdamW, exact field bwd without E4M3 cast VJPs, RMSNorm gains folded (gamma = 1), \
             development training relation; \
             conditions open (7): forward C1b clear at 0xF5, 11/13 parts on CLEAR_AT_C1B (parts 3 to 13, \
             with part 6 AvFinal, part 7 VfinalA (X reads it), part 8 ClassC (Up reads it), \
             part 13 WdsActFinal, the weight-DS activation finals) and D_pub(h) the public FullSection.denoms, \
             so the view ties read forward claim values public there; \
             head ce_probs not tied to the S x V ce_exp LogUp* (Patch 2C); \
             BwdDsiluPrime an exact-field SiLU' witness not yet LogUp-bound; \
             A17 K1-7 scale kernel verified standalone (not active on exact-field DEV bwd); \
             twin-rule author (PLAN D7); auditor pins; step scope M1-bwd only; \
             backward statement {pin} ({hex})",
            self.ds_units,
            self.wds_bwd,
            self.aux_units,
            self.layers,
            self.finals_bound,
            self.finals_want,
            self.layer_opened,
            self.layer_claims,
            self.fwd_ties,
            per * self.layers,
            FWD_VIEW_TIES_NANO,
            FWD_COPY_TIES,
            FWD_EXP_TIES_NANO,
        ))
    }
}

/// The chained section on `t`: screen, public token ids, pin and the
/// `tv/bwd_stmt` frame, then every unit with each final bound into its 1
/// receiver (`tv::m1_bwd_chain`). A pass has no waiver; a test plant that
/// admits a forgery counts it as one, so its summary prints no DEV line.
pub fn verify_bwd_chain(v: &mut V4Verifier, t: &mut Transcript, root6: Option<Root6>, pin: Option<[u8; 32]>) -> Result<ChainSummary, Refused> {
    let Some(p) = v.take_bwd_chain() else {
        return no(V4Site::Input, format!("{NAME_BWD_PAYLOAD}: no chained section left to run"));
    };
    if root6.is_none() {
        return no(V4Site::TranscriptOrder, format!("{NAME_DS_ROOT6}: no msc/root6 token"));
    }
    screen_chain_payload(v.st.shape, v.st.pe_opts().gains, &p, true)?;
    match crate::skel::v4drv::final_rf_frac() {
        Some(expected) if p.final_rf_frac == expected => {}
        Some(expected) => {
            return no(
                V4Site::Statement,
                format!(
                    "{NAME_BWD_PAYLOAD}: final_rf_frac {} != rowscale_fracs[SLOT_FINAL] {expected}",
                    p.final_rf_frac
                ),
            );
        }
        None => {
            return no(
                V4Site::Statement,
                format!("{NAME_BWD_PAYLOAD}: final_rf_frac not set from rowscale_fracs[SLOT_FINAL]"),
            );
        }
    }
    crate::skel::v4drv::set_bwd_rf_fracs(p.layer_rf_fracs.clone());
    crate::skel::v4drv::set_head_tie(p.head_tie.clone());
    let (s, nv) = (v.st.shape.1 as usize, PeGeo::of_shape(v.st.shape).map_or(0, |g| g.n_vocab));
    let tokens = crate::skel::v4drv::tokens().filter(|x| x.len() == s && x.iter().all(|&id| u64::from(id) < 1u64 << nv));
    let Some(tokens) = tokens else {
        return no(V4Site::Statement, NAME_CHAIN_TOKENS);
    };
    let mut waivers = 0usize;
    let stmt = bwd_head::ce_scale(&p.loss_mask, v.st.shape.1)?;
    if bwd_head::check_ce_scale(stmt, Some((p.ce_scale.n, p.ce_scale.bits)))? != p.ce_scale {
        waivers += 1;
    }
    let digest = p.statement_digest();
    if pin.is_some_and(|d| d != digest) {
        if !mutant(BwdMutant::SkipBind) {
            return no(V4Site::Statement, NAME_BWD_STMT_PIN);
        }
        waivers += 1;
    }
    TView::new(t).absorb(BWD_STMT, &p.statement_bytes());
    let out = super::m1_bwd_chain::verify_chain(v, t, root6, &p, tokens)?;
    for (l, b) in &out.lists {
        let claims = b.claims.iter().map(bwd::layer_gf).collect::<Result<Vec<_>, _>>()?;
        v.set_bwd_layer_lin(*l, claims, b.items.clone())?;
    }
    if let Some(frame) = out.o6_frame {
        v.set_bwd_o6_frame(frame, out.o6_extra);
    }
    Ok(ChainSummary {
        ds_units: p.ds_units.len(),
        wds_bwd: p.wds_bwd.len(),
        aux_units: p.aux_units.len(),
        layers: p.layers.len(),
        finals_bound: out.finals_bound,
        finals_want: out.finals_want,
        waivers: waivers + out.waivers,
        layer_claims: out.layer_claims,
        pending_views: out.pending_views,
        layer_opened: 0,
        statement_pinned: pin.is_some(),
        statement_digest: digest,
        fwd_ties: 0,
        fwd_tie_layers: 0,
        head_tied: false,
    })
}

// ---- the transcript helpers (prover and verifier call the same ones)

/// The first event of the section on `t`: 1 `tv/bwd_stmt` frame.
pub fn absorb_bwd_statement(t: &mut Transcript, p: &M1BwdPayload) {
    TView::new(t).absorb(BWD_STMT, &p.statement_bytes());
}

/// The point of a Given unit: `n` squeezes under `tv/m1_given`, drawn right
/// before the unit.
pub fn bwd_given_point(t: &mut Transcript, n: usize) -> Vec<E> {
    given_point(t, n)
}

fn no<T>(site: V4Site, why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused { site, why: why.into() })
}

/// V-M1 for the section, before any event: the unit count of the schedule
/// and the CE scale of the loss mask.
pub fn screen_payload(shape: (u32, u32, u32), gains: bool, p: &M1BwdPayload) -> Result<(), Refused> {
    let Some(g) = PeGeo::of_shape(shape).filter(|g| g.nano) else {
        return no(V4Site::Shape, format!("{}: PE{shape:?}", bwd::NAME_BWD_LAYOUT));
    };
    let n = bwd::ds_schedule(&g, gains).len();
    if p.units.len() != n {
        return no(V4Site::Shape, format!("{NAME_BWD_UNITS}: {} on the wire, {n} scheduled", p.units.len()));
    }
    let stmt = bwd_head::ce_scale(&p.loss_mask, shape.1)?;
    let got = bwd_head::check_ce_scale(stmt, Some((p.ce_scale.n, p.ce_scale.bits)))?;
    if got != p.ce_scale {
        return no(V4Site::Statement, format!("{}: mantissa or shift off the count", bwd_head::NAME_CE_SCALE));
    }
    Ok(())
}

/// The D-s run of a passed section; [`BwdRun::finish`] at `O_end`.
pub struct BwdRun {
    run: DsRun,
    pub n_units: usize,
    pub finals_waived: usize,
    pub statement_digest: [u8; 32],
    pub statement_pinned: bool,
}

/// What a passed bwd step leaves open, for the verdict line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BwdSummary {
    pub n_units: usize,
    pub finals_waived: usize,
    pub bwd_weight_ds_absent: usize,
    pub statement_pinned: bool,
    pub statement_digest: [u8; 32],
}

impl BwdSummary {
    pub fn open_line(&self) -> String {
        let hex: String = self.statement_digest.iter().map(|b| format!("{b:02x}")).collect();
        let pin = if self.statement_pinned { "pinned" } else { "unpinned" };
        format!(
            "PARTIAL M1 step ({} D-s units): conditions open: receivers waived ({} D-s finals unbound); \
             backward weight DS list not in the proof ({} instances); backward statement {pin} ({hex}); \
             forward weight-DS activation finals in clear (C1b part 13); \
             DEV Stage A: masks reused, not private (backward spaces 2..5 are forward layer spaces 1..4)",
            self.n_units, self.finals_waived, self.bwd_weight_ds_absent
        )
    }
}

impl BwdRun {
    /// At `O_end`, after the head and forward claims: every unit ran once,
    /// every final taken, no clear gradient (C-6, `lin_hygiene`), CopyTie.
    pub fn finish(&self, v: &V4Verifier) -> Result<(), Refused> {
        self.run.finish(v)
    }

    pub fn summary(&self, bwd_weight_ds_absent: usize) -> BwdSummary {
        BwdSummary {
            n_units: self.n_units,
            finals_waived: self.finals_waived,
            bwd_weight_ds_absent,
            statement_pinned: self.statement_pinned,
            statement_digest: self.statement_digest,
        }
    }
}

/// The section on `t` (module doc, step 2), with the payload `v` decoded at
/// its screen. `root6`: the token of this proof's `BR14`; `pin`: the
/// auditor's digest of the backward statement.
pub fn verify_bwd_section(
    v: &mut V4Verifier,
    t: &mut Transcript,
    root6: Option<Root6>,
    pin: Option<[u8; 32]>,
) -> Result<BwdRun, Refused> {
    let Some(p) = v.take_bwd_payload() else {
        return no(V4Site::Input, format!("{NAME_BWD_PAYLOAD}: none left to run"));
    };
    if root6.is_none() {
        return no(V4Site::TranscriptOrder, format!("{NAME_DS_ROOT6}: no msc/root6 token"));
    }
    screen_payload(v.st.shape, v.st.pe_opts().gains, &p)?;
    let digest = p.statement_digest();
    if pin.is_some_and(|d| d != digest) {
        return no(V4Site::Statement, NAME_BWD_STMT_PIN);
    }
    let Some(g) = PeGeo::of_shape(v.st.shape).filter(|g| g.nano) else {
        return no(V4Site::Shape, format!("{}: PE{:?}", bwd::NAME_BWD_LAYOUT, v.st.shape));
    };
    absorb_bwd_statement(t, &p);
    let mut run = DsRun::new(v, root6, p.ds_scales, p.loss_mask.clone())?;
    if p.units.len() != run.schedule().len() {
        return no(V4Site::Statement, NAME_DS_SCHEDULE);
    }
    for (i, u) in p.units.iter().enumerate() {
        let Some(spec) = run.next_spec().cloned() else {
            return no(V4Site::Statement, format!("unit {i}: {NAME_DS_SCHEDULE}"));
        };
        let name = spec.name();
        let at = |e: Refused| Refused { site: e.site, why: format!("unit {i} {name}: {}", e.why) };
        let bad = |why: String| at(Refused { site: V4Site::Input, why });
        let given = match (spec.kind.source(), spec.kind.point_log(&g)) {
            (PointSource::Given, Some(lg)) => {
                v.challenge_ok().map_err(at)?;
                let drawn = bwd_given_point(t, lg as usize);
                if u.given_point.as_deref() != Some(drawn.as_slice()) {
                    return Err(bad(format!("{NAME_DS_POINT}: the wire copy is not the verifier's draw")));
                }
                Some(drawn)
            }
            _ if u.given_point.is_some() => return Err(bad(format!("{NAME_DS_POINT}: takes no given point"))),
            _ => None,
        };
        if (spec.kind == DsKind::Scatter) != u.a_scat.is_some() {
            return Err(bad(NAME_M1_SCATTER.into()));
        }
        let unit = MaskedUnit { mu_t: Some(u.mu_t), rounds: &u.round_polys, finals: &u.finals };
        run.unit(v, &mut TView::new(t), &unit, given.as_deref(), u.a_scat).map_err(at)?;
    }
    // no backward layer proof takes the finals yet: each is taken unbound
    let mut finals_waived = 0usize;
    for spec in run.schedule().to_vec() {
        for atom in 0..spec.final_layers().len() {
            run.ledger().take(&spec.name(), atom)?;
            finals_waived += 1;
        }
    }
    Ok(BwdRun { run, n_units: p.units.len(), finals_waived, statement_digest: digest, statement_pinned: pin.is_some() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::v4::PeOpts;
    use crate::fasr_next::msc::MscLayout;
    use crate::skel::v4v::bwd::{ds_degs, ds_schedule};
    use crate::skel::v4v::bwd_head::RowMask;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    const NANO: (u32, u32, u32) = (1, 256, 8);

    /// Random units of the scheduled shapes (no given points yet).
    fn payload(seed: u64) -> M1BwdPayload {
        let g = PeGeo::of_shape(NANO).unwrap();
        let mut r = StdRng::seed_from_u64(seed);
        let mut units = Vec::new();
        for s in ds_schedule(&g, true) {
            let (k, base, nf) = s.kind.rounds(&g);
            let round_polys = ds_degs(k, base, nf).0.into_iter().map(|d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
            let a_scat = (s.kind == DsKind::Scatter).then(|| E::rand(&mut r));
            let finals = (0..nf).map(|_| E::rand(&mut r)).collect();
            units.push(WireDsUnit { given_point: None, a_scat, mu_t: E::rand(&mut r), round_polys, finals });
        }
        M1BwdPayload {
            loss_mask: LossMask::Full,
            ce_scale: bwd_head::ce_scale(&LossMask::Full, NANO.1).unwrap(),
            ds_scales: DsScales::default(),
            units,
            adamw_mr_next: None,
        }
    }

    /// Author: Deepak Buddha. The codec round-trips byte-exact (also with a
    /// public mask and the next model root) and refuses a trailing byte,
    /// every strict prefix, a bad frame and a private mask.
    #[test]
    fn the_section_codec_round_trips_and_fails_closed() {
        let mut p = payload(1);
        let b = p.encode();
        assert_eq!(&b[..8], b"TVBWDSEC");
        assert_eq!(M1BwdPayload::decode(&b).as_ref(), Ok(&p));
        assert_eq!(M1BwdPayload::decode(&b).unwrap().encode(), b);
        let tokens: Vec<bool> = (0..NANO.1).map(|i| i % 3 != 0).collect();
        p.loss_mask = LossMask::Public(RowMask::from_tokens(&tokens));
        p.adamw_mr_next = Some([9; 32]);
        let b = p.encode();
        assert_eq!(M1BwdPayload::decode(&b).as_ref(), Ok(&p));
        assert_ne!(p.statement_digest(), payload(1).statement_digest(), "the digest moves with the statement");

        p.units.truncate(3);
        let b = p.encode();
        let mut extra = b.clone();
        extra.push(0);
        assert_eq!(M1BwdPayload::decode(&extra), Err(WireError::TrailingBytes));
        let mut n = 0usize;
        for cut in 0..b.len() {
            assert!(M1BwdPayload::decode(&b[..cut]).is_err(), "prefix of {cut} bytes");
            n += 1;
        }
        assert!(n == b.len() && n > 500, "{n} prefixes");
        for (i, v) in [(0usize, b'X'), (8, 2)] {
            let mut c = b.clone();
            c[i] = v;
            assert_eq!(M1BwdPayload::decode(&c), Err(WireError::BadFraming), "byte {i}");
        }
        p.loss_mask = LossMask::Private;
        assert_eq!(M1BwdPayload::decode(&p.encode()), Err(WireError::BadTag), "a private mask has no slot");
    }

    /// Author: Deepak Buddha. The M1 layout: the `msc` slot moves to cell
    /// 2,621,440 at `PE(1, 256, 8)`; the forward options keep `pe`.
    #[test]
    fn the_m1_msc_slot_is_the_backward_tables() {
        let f = MscLayout::pe(256, 8).unwrap();
        assert_eq!(MscLayout::pe_opts(256, 8, PeOpts::FWD), Some(f));
        assert_eq!(f.base(), 524_288);
        assert_eq!(MscLayout::pe_opts(256, 8, PeOpts::M1_BWD).unwrap().base(), 2_621_440);
        assert!(MscLayout::pe_opts(256, 2, PeOpts::M1_BWD).is_some());
    }

    fn rv(r: &mut StdRng, n: usize) -> Vec<E> {
        (0..n).map(|_| E::rand(r)).collect()
    }

    fn masked(r: &mut StdRng, degs: &[usize], nf: usize) -> WireMaskedUnit {
        WireMaskedUnit { mu_t: E::rand(r), round_polys: degs.iter().map(|&d| rv(r, d)).collect(), finals: rv(r, nf) }
    }

    /// Random chained units of the frozen shapes at `PE(1, 256, layers)`: the
    /// port units take the contract's degrees, and each checked head direct
    /// index the value of its final.
    fn chain_payload(seed: u64, layers: u32) -> M1BwdChainPayload {
        use crate::skel::msc_prove::schedule_ks_m1_exec_dims;
        use crate::skel::v4v::bwd_graph::Graph;
        use crate::skel::v4v::bwd_layer::{aux_schedule, bwd_port_units, head_direct};
        let shape = (1, 256, layers);
        let g = PeGeo::of_shape(shape).unwrap();
        let gr = Graph::new(&g, true).unwrap();
        let mut r = StdRng::seed_from_u64(seed);
        let ds_units = ds_schedule(&g, true)
            .iter()
            .map(|s| {
                let (k, base, nf) = s.kind.rounds(&g);
                masked(&mut r, &ds_degs(k, base, nf).0, nf)
            })
            .collect();
        let a_scat = E::rand(&mut r);
        let aux_units = aux_schedule(&g, true).iter().map(|s| masked(&mut r, &s.degs, s.finals)).collect();
        let hd = rv(&mut r, head_direct(true).len());
        let exec = schedule_ks_m1_exec_dims(&bwd::sched_dims_of(&g)).unwrap();
        let wds_bwd = exec
            .iter()
            .filter(|e| e.is_bwd)
            .map(|e| WireRaisedWds { mu_t: E::rand(&mut r), rounds: e.degs().iter().map(|&d| rv(&mut r, d)).collect(), a: E::rand(&mut r) })
            .collect();
        let blocks = crate::resident::reduce::masked_port::CAUSAL_BLOCKS as u32;
        let port = bwd_port_units(1u32 << g.q_heads_log, 1u32 << g.kv_heads_log, blocks).unwrap();
        let layers = (0..layers)
            .rev()
            .map(|l| {
                let units = port.iter().map(|q| masked(&mut r, &gr.port(l, &format!("{}.{}", q.0, q.1)).unwrap().degs(), q.2 as usize)).collect();
                WireLayerBwd { layer: l, units }
            })
            .collect();
        let mut p = M1BwdChainPayload {
            shape,
            gains: true,
            loss_mask: LossMask::Full,
            ce_scale: bwd_head::ce_scale(&LossMask::Full, shape.1).unwrap(),
            ds_scales: DsScales::default(),
            final_rf_frac: 14,
            layer_rf_fracs: (0..2 * shape.2).map(|v| 10 + v % 5).collect(),
            adamw_mr_next: None,
            ds_units,
            a_scat,
            aux_units,
            head_direct: hd,
            wds_bwd,
            layers,
            head_tie: Some(masked(&mut r, &crate::tv::m1_bwd_chain::head_tie_degs(&g).0, 1)),
        };
        p.head_direct = crate::tv::m1_bwd_chain::head_direct_values(&p).unwrap();
        p
    }

    fn none_gap(p: &M1BwdChainPayload) -> usize {
        let mut w = Vec::new();
        put_masked(&mut w, p.head_tie.as_ref().unwrap());
        w.len()
    }

    /// Author: Deepak Buddha. The chained codec (`TVBWDCH2`, v4) round-trips
    /// byte-exact and its statement binds the chained form; it refuses a
    /// trailing byte, sampled prefixes, a bad frame, a private mask and the
    /// Stage A bytes, and Stage A refuses the chained bytes.
    #[test]
    fn the_chain_codec_round_trips_and_fails_closed() {
        let mut p = chain_payload(11, NANO.2);
        let b = p.encode();
        assert_eq!(&b[..8], b"TVBWDCH2");
        assert_eq!(M1BwdChainPayload::decode(&b).as_ref(), Ok(&p));
        assert_eq!(M1BwdChainPayload::decode(&b).unwrap().encode(), b);
        assert!(p.statement_bytes().starts_with(&CHAIN_MAGIC));
        let d0 = p.statement_digest();
        p.adamw_mr_next = Some([9; 32]);
        assert_eq!(M1BwdChainPayload::decode(&p.encode()).as_ref(), Ok(&p));
        assert_ne!(p.statement_digest(), d0, "the digest moves with the statement");
        p.adamw_mr_next = None;
        p.gains = false;
        assert_ne!(p.statement_digest(), d0, "the digest binds the gains bit");
        p.gains = true;
        p.final_rf_frac = 15;
        assert_ne!(p.statement_digest(), d0, "the digest binds final_rf_frac");
        p.final_rf_frac = 14;
        p.layer_rf_fracs[3] += 1;
        assert_ne!(p.statement_digest(), d0, "the digest binds the layer row-scale fracs");
        p.layer_rf_fracs[3] -= 1;
        assert_eq!(p.statement_digest(), d0);
        let mut none = p.clone();
        none.head_tie = None;
        assert_eq!(M1BwdChainPayload::decode(&none.encode()).as_ref(), Ok(&none));
        assert_eq!(none.encode().len() + none_gap(&p), b.len(), "the head tie unit rides at the end");
        assert_eq!(none.statement_digest(), d0, "the head tie is proof, not statement");
        let mut extra = b.clone();
        extra.push(0);
        assert_eq!(M1BwdChainPayload::decode(&extra), Err(WireError::TrailingBytes));
        let step = (b.len() / 211).max(1);
        let cuts: Vec<usize> = (0..64).chain((64..b.len()).step_by(step)).collect();
        assert!(cuts.len() > 200, "{} prefixes", cuts.len());
        for &c in &cuts {
            assert!(M1BwdChainPayload::decode(&b[..c]).is_err(), "prefix of {c} bytes");
        }
        for (i, v) in [(0usize, b'X'), (8, 1)] {
            let mut c = b.clone();
            c[i] = v;
            assert_eq!(M1BwdChainPayload::decode(&c), Err(WireError::BadFraming), "byte {i}");
        }
        assert_eq!(M1BwdPayload::decode(&b), Err(WireError::BadFraming), "Stage A refuses the chained bytes");
        assert_eq!(M1BwdChainPayload::decode(&payload(1).encode()), Err(WireError::BadFraming));
        p.loss_mask = LossMask::Private;
        assert_eq!(M1BwdChainPayload::decode(&p.encode()), Err(WireError::BadTag), "a private mask has no slot");
    }

    /// Author: Deepak Buddha. The chained screen, before any event: each count
    /// off its frozen schedule, a layer out of order, a short final list, a
    /// dropped raise and a CE scale off its count are refused by name; each
    /// test plant admits its own forgery and no other.
    #[test]
    fn the_chain_screen_refuses_by_name() {
        use crate::fasr_next::msc::NAME_DROP_RAISE;
        let p = chain_payload(12, NANO.2);
        let scr = |q: &M1BwdChainPayload| screen_chain_payload(NANO, true, q, true).err().map(|e| e.why);
        assert_eq!(scr(&p), None, "control");
        assert_eq!(screen_chain_payload((1, 256, 2), true, &chain_payload(13, 2), true).err().map(|e| e.why), None, "L = 2 admits");
        let counts: [(&str, fn(&mut M1BwdChainPayload)); 5] = [
            ("D-s units", |q| {
                q.ds_units.pop();
            }),
            ("aux units", |q| {
                q.aux_units.pop();
            }),
            ("head direct", |q| {
                q.head_direct.pop();
            }),
            ("raised weight DS", |q| {
                q.wds_bwd.pop();
            }),
            ("layers", |q| {
                q.layers.pop();
            }),
        ];
        for (what, f) in counts {
            let mut q = p.clone();
            f(&mut q);
            let e = scr(&q).unwrap();
            assert!(e.starts_with(NAME_CHAIN_COUNTS) && e.contains(what), "{e}");
        }
        let mut q = p.clone();
        q.layers.swap(0, 1);
        let e = scr(&q).unwrap();
        assert!(e.starts_with(NAME_CHAIN_COUNTS) && e.contains("layer entry 0 is layer 6"), "{e}");
        let mut q = p.clone();
        let j = q.layers[2].units.iter().position(|u| !u.finals.is_empty()).unwrap();
        q.layers[2].units[j].finals.pop();
        assert!(scr(&q).unwrap().contains(&format!("layer 5 unit {j} finals")));
        let mut q = p.clone();
        q.shape = (1, 256, 2);
        assert!(scr(&q).unwrap().starts_with(NAME_CHAIN_COUNTS));
        let mut bad_rf = p.clone();
        bad_rf.final_rf_frac = crate::resident::reduce::FRAC_DOMAIN_MAX + 1;
        assert!(scr(&bad_rf).unwrap().contains("final_rf_frac"));
        let mut bad_lrf = p.clone();
        bad_lrf.layer_rf_fracs.pop();
        assert!(scr(&bad_lrf).unwrap().contains("layer row-scale fracs"));
        let mut bad_lrf = p.clone();
        bad_lrf.layer_rf_fracs[0] = crate::resident::reduce::FRAC_DOMAIN_MAX + 1;
        assert!(scr(&bad_lrf).unwrap().contains("layer row-scale fracs"));
        assert!(screen_chain_payload((1, 8192, 8), true, &p, true).unwrap_err().why.contains("PE(1, 8192, 8)"));
        let tie_cuts: [fn(&mut WireMaskedUnit); 3] = [|u| { u.round_polys.pop(); }, |u| u.round_polys[3].truncate(1), |u| u.finals.push(E::from(1u64))];
        for f in tie_cuts {
            let mut q = p.clone();
            f(q.head_tie.as_mut().unwrap());
            assert!(scr(&q).unwrap().contains("head_normed_fwd_tie rounds or finals"));
        }
        let mut q = p.clone();
        q.head_tie = None;
        let e = scr(&q).expect("a verifier needs the head tie unit");
        assert!(e.starts_with(crate::tv::m1_bwd_chain::NAME_HEAD_TIE), "{e}");
        assert_eq!(screen_chain_payload(NANO, true, &q, false), Ok(()), "the prover screens before the head tie");

        let mut drop = p.clone();
        drop.wds_bwd[7].rounds.last_mut().unwrap().truncate(2);
        let e = scr(&drop).unwrap();
        assert!(e.starts_with(NAME_DROP_RAISE), "{e}");
        let mut short = p.clone();
        let j = short.ds_units.iter().position(|u| !u.finals.is_empty()).unwrap();
        short.ds_units[j].finals.pop();
        assert!(scr(&short).unwrap().starts_with(NAME_CHAIN_COUNTS));
        let mut ce = p.clone();
        ce.ce_scale.mant ^= 1;
        assert!(scr(&ce).unwrap().starts_with(bwd_head::NAME_CE_SCALE));
        for (m, q) in [(BwdMutant::DropWdsRaise, &drop), (BwdMutant::SkipFinals, &short), (BwdMutant::WrongCeScale, &ce)] {
            set_mutant(Some(m));
            let own = scr(q);
            let others: Vec<_> = [&drop, &short, &ce].into_iter().filter(|o| !std::ptr::eq(*o, q)).map(|o| scr(o)).collect();
            set_mutant(None);
            assert_eq!(own, None, "{m:?} admits its own forgery");
            assert!(others.iter().all(|e| e.is_some()), "{m:?} admits no other: {others:?}");
        }
        assert!(!mutant(BwdMutant::SkipBind) && scr(&drop).is_some(), "plants off again");
    }

    /// Author: Deepak Buddha. The DEV line prints only for a summary with
    /// every final bound, no waiver, no pending view and every layer claim
    /// opened on the layer C2'; the chained wire at Nano carries 1,422 finals
    /// (282 D-s, 105 raised, 59 aux, 976 layer). It never claims ZERO-WAIVER,
    /// needs all 168 layer ties, and names every open condition: the C1b
    /// clear parts with `D_pub(h)`, the `ce_exp` tie, the SiLU' witness, and
    /// the folded gains. Stage A keeps its PARTIAL line, with the P1-1
    /// disclosures.
    #[test]
    fn the_dev_line_needs_every_final_bound_and_never_says_zero_waiver() {
        let p = chain_payload(14, NANO.2);
        let fin = |v: &[WireMaskedUnit]| v.iter().map(|u| u.finals.len()).sum::<usize>();
        let layer: usize = p.layers.iter().map(|l| fin(&l.units)).sum();
        let parts = (fin(&p.ds_units), p.wds_bwd.len(), fin(&p.aux_units), layer);
        assert_eq!(parts, (282, 105, 59, 976));
        let total = parts.0 + parts.1 + parts.2 + parts.3;
        assert_eq!(total, 1_422);
        let s = ChainSummary {
            ds_units: p.ds_units.len(),
            wds_bwd: p.wds_bwd.len(),
            aux_units: p.aux_units.len(),
            layers: p.layers.len(),
            finals_bound: total,
            finals_want: total,
            waivers: 0,
            layer_claims: 865,
            pending_views: 0,
            layer_opened: 865,
            statement_pinned: true,
            statement_digest: [0xab; 32],
            fwd_ties: 168,
            fwd_tie_layers: 8,
            head_tied: true,
        };
        let line = s.open_line().expect("every final routed");
        let head = "DEV M1-bwd (142 D-s + 105 bwd W-DS + 55 aux + 8 layers, 1422/1422 finals routed, 0 pending views, 865/865 layer bwd claims opened on C2', waivers=0)";
        assert!(line.starts_with(head), "{line}");
        assert!(!line.contains("ZERO-WAIVER"), "must never claim ZERO-WAIVER: {line}");
        for part in [
            "every layer unit an exact field equation",
            "CE gradient row S-1 weighted 0 (em = 1 - eq(s, S-1))",
            "forward ties closed: head_normed_fwd_tie (masked, O6 normed_final at the forward unembed point)",
            "168/168 layer forward-point ties on C2' (per layer 15 views X XMid HOp Up Oh Q K V BwdSilu",
            "4 exp ties P(h) D_pub(h) = exp(h) at the forward exp claims), every layer view column tied",
            "no clip/AdamW, exact field bwd without E4M3 cast VJPs, RMSNorm gains folded (gamma = 1), development training relation",
            "11/13 parts on CLEAR_AT_C1B (parts 3 to 13",
            "part 6 AvFinal, part 7 VfinalA (X reads it), part 8 ClassC (Up reads it)",
            "part 13 WdsActFinal, the weight-DS activation finals) and D_pub(h) the public FullSection.denoms",
            "head ce_probs not tied to the S x V ce_exp LogUp* (Patch 2C)",
            "BwdDsiluPrime an exact-field SiLU' witness not yet LogUp-bound",
        ] {
            assert!(line.contains(part), "{part}: {line}");
        }
        assert!(!line.contains("not tied to forward P4") && !line.contains("normed_final not tied") && !line.contains("P(0..3) not tied"), "{line}");
        assert!(!line.contains("fail closed") && !line.contains("Wave-2") && !line.contains("dev port kernels"), "{line}");
        assert!(line.contains("conditions open (7)") && line.contains(&format!("backward statement pinned ({})", "ab".repeat(32))), "{line}");
        assert!(!line.contains('\u{2014}'));
        let bad = [
            ChainSummary { waivers: 1, ..s.clone() },
            ChainSummary { finals_bound: total - 1, ..s.clone() },
            ChainSummary { finals_bound: 0, finals_want: 0, ..s.clone() },
            ChainSummary { layer_opened: 0, ..s.clone() },
            ChainSummary { layer_opened: 864, ..s.clone() },
            ChainSummary { pending_views: 1, layer_opened: 864, ..s.clone() },
            ChainSummary { layer_claims: 0, pending_views: 0, layer_opened: 0, ..s.clone() },
            ChainSummary { head_tied: false, ..s.clone() },
            ChainSummary { fwd_tie_layers: 7, ..s.clone() },
            ChainSummary { fwd_ties: 167, ..s.clone() },
            ChainSummary { fwd_ties: 152, ..s.clone() },
        ];
        for b in &bad {
            assert_eq!(b.open_line(), None, "{b:?}");
        }
        let a = BwdSummary { n_units: 142, finals_waived: 282, bwd_weight_ds_absent: 105, statement_pinned: false, statement_digest: [0; 32] }.open_line();
        assert!(a.starts_with("PARTIAL M1 step") && a.contains("C1b part 13") && a.contains("masks reused, not private"), "{a}");
    }

    #[cfg(feature = "stmt_dev")]
    mod composed {
        use super::*;
        use crate::fasr_next::c2p_verify::verify::MODE_H1K3E;
        use crate::fasr_next::field::ChallengeField;
        use crate::fasr_next::fs::{absorb_ext, challenges};
        use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
        use crate::skel::v4v::bwd::{absorb_root6, ds_slot_log, DS_RHO};
        use crate::skel::v4v::{
            model_slots_opts, Doors, V4Stmt, FORMAT_V4, NAME_BWD_DESIGN_TAIL_MISMATCH, NAME_LEFT,
        };
        use ark_ff::One;
        use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B};
        use zkml_verifier::sound_inference::HidingPolicy;
        use zkml_verifier::statement_v13::{LayerDesign, StatementBlock13, StatementVersion, FIELD_GL3, GRID_OCP448, TIE_EVEN};
        use zkml_verifier::statement_v14::{DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_V14, STMT_V14};

        /// The section's events written again from the module doc on `t`;
        /// fills the given points.
        fn twin(t: &mut Transcript, p: &mut M1BwdPayload) {
            let g = PeGeo::of_shape(NANO).unwrap();
            TView::new(t).absorb(BWD_STMT, &p.statement_bytes());
            for (s, u) in ds_schedule(&g, true).iter().zip(p.units.iter_mut()) {
                let sub = || ds_slot_log(&g, &s.slot).unwrap() - s.head.1.trailing_zeros();
                let lg = s.kind.point_log(&g).unwrap_or_else(sub) as usize;
                match s.kind.source() {
                    PointSource::Fresh => {
                        let _: Vec<E> = challenges(&mut TView::new(t), DS_RHO, lg);
                    }
                    PointSource::Given => u.given_point = Some(challenges(&mut TView::new(t), crate::tv::m1_wire::M1_GIVEN, lg)),
                    PointSource::Split => {}
                }
                let mut ch = TView::new(t);
                if let Some(a) = u.a_scat {
                    absorb_ext(&mut ch, SC_FINALS, &[a]);
                }
                absorb_ext(&mut ch, MSC_MU_T, &[u.mu_t]);
                let _: E = E::challenge(&mut ch, MSC_EPS);
                for m in &u.round_polys {
                    absorb_ext(&mut ch, SC_ROUND, m);
                    let _: E = E::challenge(&mut ch, SC_CH);
                }
                absorb_ext(&mut ch, SC_FINALS, &u.finals);
            }
        }

        /// The digest of the Nano RoPE table (`S = 256`, `d_h = 64`, theta 500,000).
        fn nano_rope_digest() -> [u8; 32] {
            use crate::rope::{RopeConfig, RopeTableFormat};
            let cfg = RopeConfig { n_seq_vars: 8, n_dim_vars: 6, q_base: 0, theta_base: 500_000.0, llama3_scaling: None, table_format: RopeTableFormat::Fp8Cr };
            crate::stmt_v13::rope_digest(&cfg.spec())
        }

        fn stmt(ver: u8, design: u8, shape: (u32, u32, u32)) -> V4Stmt {
            let sb13 = StatementBlock13 {
                fp8_grid: GRID_OCP448,
                fp8_tie: TIE_EVEN,
                rope_theta: 500_000.0,
                llama3: None,
                weights_sha256: [0; 32],
                tokenizer_sha256: [0; 32],
                chat_template_sha256: [0; 32],
                date_string: Vec::new(),
                rope_table_digest: nano_rope_digest(),
                silu_table_digest: [0; 32],
            };
            V4Stmt {
                sv: StatementVersion { stmt_version: ver, field_id: FIELD_GL3, sb13: Some(sb13), n_g: Some(1) },
                design: Some(LayerDesign(design)),
                shape,
                mode: MODE_H1K3E,
                hiding: HidingPolicy(0x07),
                token_ids: true,
                model_root: None,
                boundary_root: None,
                pins: None,
            }
        }

        /// A format-8 section of `L` empty mode-7 layers, junk `O_end`, then
        /// the backward tail when given.
        fn section(layers: u32, tail: Option<&[u8]>) -> Vec<u8> {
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
            let mut w = Vec::new();
            wire::put_u32(&mut w, FORMAT_V4);
            wire::put_u64(&mut w, u64::from(layers));
            w.extend_from_slice(&1u16.to_le_bytes());
            for l in 0..layers {
                wire::put_u32(&mut w, l);
                wire::put_u32(&mut w, crate::skel::full::FULL_VERSION_C2P);
                wire::put_len(&mut w, 0);
                wire::put_len(&mut w, 0);
                crate::skel::put_layer_v4(&mut w, &empty);
                wire::put_len(&mut w, 0);
                w.extend_from_slice(&[0u8; 32]);
                w.extend_from_slice(&[0u8; 32]);
                wire::put_len(&mut w, 0);
                wire::put_len(&mut w, 0);
            }
            w.extend_from_slice(&[5; 32]);
            w.extend_from_slice(&[6; 32]);
            w.extend_from_slice(&[7; 32]);
            wire::put_u64(&mut w, 4);
            w.extend_from_slice(&[0xA5; 4]);
            if let Some(b) = tail {
                wire::put_u64(&mut w, b.len() as u64);
                w.extend_from_slice(b);
            }
            w
        }

        /// The verifier on its `t` up to the section: `SB14`, `MR14`, `BR14`
        /// and `msc/root6`, P2 of every layer.
        fn prefix(p: &M1BwdPayload, ver: u8) -> Result<(V4Verifier, Transcript, Option<Root6>), Refused> {
            let mut v = V4Verifier::new(stmt(ver, DESIGN_M1, NANO), &section(NANO.2, Some(&p.encode())), Doors::Record)?;
            let mut t = Transcript::new(b"tv.bwd.section.test");
            v.absorb_sb14(&mut t)?;
            v.absorb_mr14(&mut t)?;
            v.absorb_br14(&mut t)?;
            let tok = absorb_root6(&v, &mut TView::new(&mut t))?;
            for l in 0..NANO.2 {
                v.p2(l)?;
            }
            Ok((v, t, tok))
        }

        fn honest(seed: u64) -> (M1BwdPayload, [u8; 32]) {
            let mut p = payload(seed);
            let (_, mut t, _) = prefix(&p, STMT_DEV_C1B).expect("prefix");
            twin(&mut t, &mut p);
            (p, t.digest())
        }

        fn run(p: &M1BwdPayload, pin: Option<[u8; 32]>) -> Result<(V4Verifier, Transcript, BwdRun), Refused> {
            let (mut v, mut t, tok) = prefix(p, STMT_DEV_C1B)?;
            let r = verify_bwd_section(&mut v, &mut t, tok, pin)?;
            Ok((v, t, r))
        }

        /// Author: Deepak Buddha. At 0xF5 the bwd statement takes the M1
        /// layout: oracle shapes `(26, 6)` and `(24, 3)`, the `msc` slot at
        /// 2,621,440, the head frame at `ds_geo`, 17 gains after the weights.
        #[test]
        fn the_bwd_statement_takes_the_m1_layout() {
            let p = payload(2);
            let (v, _, _) = prefix(&p, STMT_DEV_C1B).expect("prefix");
            assert!(v.st.bwd() && v.st.pe_opts() == PeOpts::M1_BWD);
            let (mr, br) = (v.model_record(), v.boundary_record());
            assert_eq!(((mr.log_n, mr.log_m), (br.log_n, br.log_m)), ((26, 6), (24, 3)));
            assert_eq!(v.st.sb14()[v.st.sb14().len() - 3], DESIGN_M1, "SB14 row 12");
            assert_eq!(v.msc_layout().unwrap().base(), 2_621_440);
            let d = v.ds_geo().unwrap();
            assert_eq!(v.head_geo().unwrap(), d);
            assert_eq!((d.base, d.round0), (2_621_440, 1584));
            let fwd = model_slots_opts(NANO, PeOpts::FWD);
            let m1 = model_slots_opts(NANO, PeOpts::M1_BWD);
            assert_eq!(m1.len(), fwd.len() + 17);
            assert_eq!(&m1[..fwd.len()], &fwd[..], "no weight slot moves");
            let ex = |s: &crate::skel::v4v::Slot| s.offset + (1u64 << s.log_size);
            assert!(m1[fwd.len()..].iter().all(|s| s.offset >= fwd.iter().map(ex).max().unwrap()));
            let fw = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_V14, NANO), &section(NANO.2, None), Doors::Record).expect("forward");
            assert!(!fw.st.bwd());
            assert_eq!(fw.msc_layout().unwrap().base(), 524_288, "the forward layout is unchanged");
        }

        /// Author: Deepak Buddha. An honest-shaped section runs all 142 units
        /// on the twin's `t`, waives 282 finals, and finishes (C-6, CopyTie);
        /// a pin of its digest passes, any other pin is refused.
        #[test]
        fn an_honest_section_runs_every_unit_on_the_twins_t() {
            let (p, want) = honest(3);
            let (v, t, r) = match run(&p, Some(p.statement_digest())) {
                Ok(x) => x,
                Err(e) => panic!("{}", e.why),
            };
            assert_eq!(t.digest(), want, "the twin's t");
            assert_eq!((r.n_units, r.finals_waived, v.lambda().lin.len()), (142, 282, 142));
            r.finish(&v).expect("finish");
            let s = r.summary(105);
            assert!(s.statement_pinned && s.open_line().contains("282 D-s finals unbound") && s.open_line().contains("(105 instances)"));
            let e = run(&p, Some([0; 32])).err().unwrap();
            assert_eq!(e.why, NAME_BWD_STMT_PIN);
        }

        /// Author: Deepak Buddha. A given point off the verifier's draw, a
        /// unit body changed (the next given point moves), no `msc/root6`
        /// token, and a scatter leg on a non-scatter unit are refused.
        #[test]
        fn a_forged_section_is_refused_at_its_unit() {
            let (p, _) = honest(4);
            assert!(run(&p, None).is_ok(), "control");
            let gi = p.units.iter().position(|u| u.given_point.is_some()).unwrap();
            let mut q = p.clone();
            q.units[gi].given_point.as_mut().unwrap()[0] += E::one();
            let e = run(&q, None).err().unwrap();
            assert!(e.why.starts_with(&format!("unit {gi} ")) && e.why.contains(NAME_DS_POINT), "{}", e.why);
            let j = p.units.iter().rposition(|u| u.given_point.is_some()).unwrap();
            assert!(j > 0, "a given unit after the first");
            let mut q = p.clone();
            q.units[j - 1].mu_t += E::one();
            let e = run(&q, None).err().unwrap();
            assert!(e.why.starts_with(&format!("unit {j} ")) && e.why.contains(NAME_DS_POINT), "{}", e.why);
            let (mut v, mut t, _) = prefix(&p, STMT_DEV_C1B).unwrap();
            let e = verify_bwd_section(&mut v, &mut t, None, None).err().unwrap();
            assert!(e.why.starts_with(NAME_DS_ROOT6), "{}", e.why);
            let si = p.units.iter().position(|u| u.a_scat.is_none()).unwrap();
            let mut q = p.clone();
            q.units[si].a_scat = Some(E::one());
            let e = run(&q, None).err().unwrap();
            assert!(e.why.contains(NAME_M1_SCATTER), "{}", e.why);
        }

        /// Author: Deepak Buddha. The screen, before any event: a forward
        /// design with a tail, a bwd design without one or with a short unit
        /// list or a CE count off its mask, 0x38 at version 4, and the bwd
        /// design at a non-Nano shape are refused by name; 0xF4 admits.
        #[test]
        fn the_section_screen_refuses_by_name() {
            let p = payload(5);
            let tail = p.encode();
            let new = |ver: u8, d: u8, shape: (u32, u32, u32), tail: Option<&[u8]>| V4Verifier::new(stmt(ver, d, shape), &section(shape.2, tail), Doors::Record).err().map(|e| e.why);
            assert_eq!(new(STMT_DEV_C1B, DESIGN_M1, NANO, Some(&tail)), None, "control");
            assert_eq!(new(STMT_DEV, DESIGN_M1, NANO, Some(&tail)), None, "0xF4 admits");
            assert_eq!(new(STMT_DEV_C1B, DESIGN_M1, (1, 256, 2), Some(&payload_at(2).encode())), None, "L = 2 admits");
            let e = new(STMT_DEV_C1B, DESIGN_V14, NANO, Some(&tail)).unwrap();
            assert!(e.starts_with(NAME_LEFT), "{e}");
            let e = new(STMT_DEV_C1B, DESIGN_M1, NANO, None).unwrap();
            assert!(e.starts_with(NAME_BWD_PAYLOAD), "{e}");
            let mut q = p.clone();
            q.units.pop();
            let e = new(STMT_DEV_C1B, DESIGN_M1, NANO, Some(&q.encode())).unwrap();
            assert!(e.starts_with(NAME_BWD_UNITS), "{e}");
            let mut q = p.clone();
            q.ce_scale = bwd_head::CeScale::of_count(q.ce_scale.n - 1).unwrap();
            let e = new(STMT_DEV_C1B, DESIGN_M1, NANO, Some(&q.encode())).unwrap();
            assert!(e.starts_with(bwd_head::NAME_CE_SCALE), "{e}");
            let mut b = tail.clone();
            b.push(0);
            let e = new(STMT_DEV_C1B, DESIGN_M1, NANO, Some(&b)).unwrap();
            assert!(e.starts_with(NAME_BWD_PAYLOAD), "{e}");
            assert!(new(STMT_V14, DESIGN_M1, NANO, Some(&tail)).is_some(), "0x38 at version 4");
            let e = new(STMT_DEV_C1B, DESIGN_M1, (1, 8192, 8), Some(&tail)).unwrap();
            assert!(e.contains("PE(1, 8192, 8)"), "{e}");
        }

        fn prefix_chain(p: &M1BwdChainPayload) -> Result<(V4Verifier, Transcript, Option<Root6>), Refused> {
            let mut v = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, p.shape), &section(p.shape.2, Some(&p.encode())), Doors::Record)?;
            let mut t = Transcript::new(b"tv.bwd.section.test");
            v.absorb_sb14(&mut t)?;
            v.absorb_mr14(&mut t)?;
            v.absorb_br14(&mut t)?;
            let tok = absorb_root6(&v, &mut TView::new(&mut t))?;
            for l in 0..p.shape.2 {
                v.p2(l)?;
            }
            Ok((v, t, tok))
        }

        /// The public token ids of the test statement.
        fn tokens(s: u32) -> Vec<u32> {
            (0..s).map(|i| (i * 37 + 5) % 4096).collect()
        }

        /// What 1 chained run leaves.
        struct Ran {
            v: V4Verifier,
            t: Transcript,
            s: ChainSummary,
            lin: usize,
            raised: usize,
            layer: Vec<crate::tv::m1_bwd_chain::LayerClaim>,
        }

        /// The chained run as `v4drv` installs it: the `msc_ds` chain arm,
        /// `final_rf_frac`, and the statement's token ids, then the section; cleared after.
        fn chain_run_with(p: &M1BwdChainPayload, pin: Option<[u8; 32]>, ids: Option<Vec<u32>>) -> Result<Ran, Refused> {
            chain_run_ex(p, pin, ids, Some(p.final_rf_frac))
        }

        fn chain_run_ex(
            p: &M1BwdChainPayload,
            pin: Option<[u8; 32]>,
            ids: Option<Vec<u32>>,
            rf_frac: Option<u32>,
        ) -> Result<Ran, Refused> {
            use crate::skel::v4v::msc_ds;
            let r = (|| -> Result<Ran, Refused> {
                let (mut v, mut t, tok) = prefix_chain(p)?;
                msc_ds::begin_opts(p.shape, v.pe_opts_ex())?;
                crate::skel::v4drv::set_tokens(ids);
                crate::skel::v4drv::set_final_rf_frac(rf_frac);
                let lin0 = v.lambda().lin.len();
                let s = verify_bwd_chain(&mut v, &mut t, tok, pin)?;
                let lin = v.lambda().lin.len() - lin0;
                Ok(Ran { v, t, s, lin, raised: msc_ds::claims().len(), layer: crate::tv::m1_bwd_chain::take_layer_claims() })
            })();
            msc_ds::clear();
            crate::skel::v4drv::set_tokens(None);
            crate::skel::v4drv::set_final_rf_frac(None);
            let _ = crate::tv::m1_bwd_chain::take_layer_claims();
            r
        }

        fn chain_run(p: &M1BwdChainPayload, pin: Option<[u8; 32]>) -> Result<Ran, Refused> {
            chain_run_with(p, pin, Some(tokens(p.shape.1)))
        }

        /// Author: Deepak Buddha. An honest-shaped chained section at `L = 2`
        /// and `L = 8` binds every final into its 1 receiver with no waiver
        /// (372 and 1,422 finals): at Nano 295 linear claims (142 D-s, 55 aux,
        /// 18 head direct, 80 row-scale and row-dot opens), 105 raised claims,
        /// every layer claim on oracle 1 with none pending, and the DEV line. A head direct value off its final, token
        /// ids absent, short or out of range, a wrong pin, no `msc/root6`, a
        /// 2nd run, a short list and a forward design are refused by name; the
        /// SkipBind plant passes a wrong pin only as a waiver.
        #[test]
        fn an_honest_chained_section_binds_every_final_with_no_waiver() {
            use crate::fasr_next::c2p_verify::v4::PeOptsEx;
            use crate::skel::v4v::bwd_layer::{aux_schedule, chain_lin_want, head_direct};
            use crate::tv::m1_bwd_chain::NAME_HEAD_DIRECT;
            let mut tested = 0;
            for layers in [2u32, 8] {
                let p = chain_payload(20 + u64::from(layers), layers);
                let g = PeGeo::of_shape(p.shape).unwrap();
                let r = chain_run(&p, Some(p.statement_digest())).unwrap_or_else(|e| panic!("L = {layers}: {}", e.why));
                assert!(r.v.chain() && r.v.st.bwd() && r.v.st.chain_design());
                assert_eq!(r.v.st.sb14()[r.v.st.sb14().len() - 3], DESIGN_M1_CHAIN, "SB14 row 12 = 0xB8");
                assert_eq!(r.v.pe_opts_ex(), PeOptsEx { pe: PeOpts::M1_BWD, chain: true });
                let want = 22 + 175 * layers as usize;
                assert_eq!((r.s.finals_bound, r.s.finals_want, r.s.waivers), (want, want, 0), "L = {layers}");
                let lin = ds_schedule(&g, true).len() + aux_schedule(&g, true).len() + head_direct(true).len();
                let o6_opens = crate::skel::v4v::bwd_layer::PORT_O6_OPENS * layers as usize;
                assert_eq!((r.lin, r.raised), (lin + o6_opens, 13 * layers as usize + 1), "L = {layers}");
                assert_eq!(r.s.pending_views, 0);
                assert!(r.s.layer_claims > 0 && r.layer.len() == r.s.layer_claims);
                assert!(r.layer.iter().all(|c| c.layer < layers && c.claim.terms.len() >= 2 && c.claim.terms.iter().all(|x| x.oracle == 1)));
                assert_eq!(r.layer.iter().filter(|c| c.pending.is_some()).count(), r.s.pending_views);
                assert!(r.s.open_line().is_none(), "no line before the layer openings");
                let lists: Vec<&crate::skel::v4v::BwdOpen> = (0..layers).map(|l| r.v.bwd_layer_lin(l).expect("a list per layer")).collect();
                let opened: usize = lists.iter().map(|b| b.0.len()).sum();
                assert_eq!(opened + r.s.pending_views, r.s.layer_claims, "L = {layers}");
                assert!(lists.iter().all(|b| b.0.iter().all(|c| c.terms.iter().all(|x| x.oracle == 1))));
                assert!(!r.s.head_tied && r.s.fwd_ties == 0, "the ties run after the section");
                let ties = (FWD_VIEW_TIES_NANO + FWD_COPY_TIES + FWD_EXP_TIES_NANO) * layers as usize;
                let done = ChainSummary { layer_opened: opened, fwd_ties: ties, fwd_tie_layers: layers as usize, head_tied: true, ..r.s.clone() };
                assert!(ChainSummary { head_tied: false, ..done.clone() }.open_line().is_none());
                let line = done.open_line().expect("dev line");
                let head = format!(
                    "DEV M1-bwd ({} D-s + {} bwd W-DS + {} aux + {layers} layers, {want}/{want} finals routed, 0 pending views, {opened}/{} layer bwd claims opened on C2', waivers=0)",
                    p.ds_units.len(),
                    p.wds_bwd.len(),
                    p.aux_units.len(),
                    r.s.layer_claims
                );
                assert!(line.starts_with(&head), "{line}");
                assert!(!line.contains("ZERO-WAIVER"), "{line}");
                assert!(line.contains("no clip/AdamW, exact field bwd without E4M3 cast VJPs, RMSNorm gains folded (gamma = 1)") && !line.contains('\u{2014}'));
                assert!(line.contains("every layer view column tied") && !line.contains("not tied to forward P4"), "{line}");
                assert!(line.contains("S x V ce_exp LogUp*") && line.contains("BwdDsiluPrime") && line.contains("CE gradient row S-1 weighted 0"), "{line}");
                if layers == 8 {
                    assert_eq!((r.s.layer_claims, r.s.pending_views, opened), (865, 0, 865));
                    let per: Vec<usize> = lists.iter().map(|b| b.0.len()).collect();
                    assert_eq!(per, [109, 108, 108, 108, 108, 108, 108, 108], "layer 0 adds its GradX0 open");
                    assert!(line.starts_with("DEV M1-bwd (142 D-s + 105 bwd W-DS + 55 aux + 8 layers, 1422/1422 finals routed, 0 pending views, 865/865 layer bwd claims opened on C2', waivers=0)"), "{line}");
                    assert_eq!(r.v.msc_layout().unwrap().base(), 4_718_592);
                    assert_eq!(lin, 215);
                    let fwd = crate::skel::v4drv::private_schedule_ex(8, 4, 1, true).2;
                    assert_eq!(chain_lin_want(&g, true, 3), (0, 4, fwd + lin + o6_opens + 3));
                    assert_eq!(chain_lin_want(&g, true, 3), (0, 4, 511));
                    eprintln!("[M1-bwd chain] layer claims {}, views pending {}; {line}", r.s.layer_claims, r.s.pending_views);
                }
                tested += 1;
            }
            assert_eq!(tested, 2);

            let p = chain_payload(15, 2);
            let mut q = p.clone();
            q.head_direct[1] += E::one();
            let e = chain_run(&q, None).err().unwrap();
            assert!(e.why.contains(NAME_HEAD_DIRECT) && e.why.contains("index 1"), "{}", e.why);
            let mut bad = tokens(256);
            bad[3] = 4096;
            for ids in [None, Some(bad), Some(tokens(255))] {
                assert_eq!(chain_run_with(&p, None, ids).err().unwrap().why, NAME_CHAIN_TOKENS);
            }
            assert!(chain_run_ex(&p, None, Some(tokens(256)), Some(p.final_rf_frac + 1)).err().unwrap().why.contains("final_rf_frac"));
            assert!(chain_run_ex(&p, None, Some(tokens(256)), None).err().unwrap().why.contains("final_rf_frac"));
            assert_eq!(chain_run(&p, Some([0; 32])).err().unwrap().why, NAME_BWD_STMT_PIN);
            set_mutant(Some(BwdMutant::SkipBind));
            let r = chain_run(&p, Some([0; 32]));
            set_mutant(None);
            let r = r.unwrap_or_else(|e| panic!("{}", e.why));
            assert!(r.s.waivers == 1 && r.s.open_line().is_none(), "the plant's pass is a waiver");
            let (mut v, mut t, _) = prefix_chain(&p).unwrap();
            let e = verify_bwd_chain(&mut v, &mut t, None, None).err().unwrap();
            assert!(e.why.starts_with(NAME_DS_ROOT6), "{}", e.why);
            let mut r = chain_run(&p, None).unwrap();
            let e = verify_bwd_chain(&mut r.v, &mut r.t, None, None).err().unwrap();
            assert!(e.why.contains("no chained section left"), "{}", e.why);

            let p = chain_payload(16, NANO.2);
            let new = |d: u8, b: &[u8]| V4Verifier::new(stmt(STMT_DEV_C1B, d, NANO), &section(NANO.2, Some(b)), Doors::Record).err().map(|e| e.why);
            assert_eq!(new(DESIGN_M1_CHAIN, &p.encode()), None, "control");
            let mut q = p.clone();
            q.head_tie = None;
            let e = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&q.encode())), Doors::Record).err().unwrap();
            assert!(e.site == V4Site::Shape && e.why.starts_with(crate::tv::m1_bwd_chain::NAME_HEAD_TIE), "no head tie, pre-event: {e:?}");
            let mut q = p.clone();
            q.ds_units.pop();
            let e = new(DESIGN_M1_CHAIN, &q.encode()).unwrap();
            assert!(e.starts_with(NAME_CHAIN_COUNTS), "{e}");
            let mut b = p.encode();
            b.push(0);
            let e = new(DESIGN_M1_CHAIN, &b).unwrap();
            assert!(e.starts_with(NAME_BWD_PAYLOAD), "{e}");
            let e = new(DESIGN_V14, &p.encode()).unwrap();
            assert!(e.starts_with(NAME_LEFT), "{e}");
            assert_eq!(new(DESIGN_M1, &payload(5).encode()), None, "Stage A still admits");
        }

        /// Author: Deepak Buddha. After a chained run, `head_normed_fwd_tie`
        /// puts 2 claims on `Lambda` (its closing; `normed_final` at its point
        /// plus 1 home term) on cells after the section's, and the oracle-6
        /// tie check still passes. A point of another length or a unit without
        /// its final is refused before any event; a forward file has no frame.
        #[test]
        fn the_head_tie_adds_its_2_claims_after_the_section_cells() {
            use crate::fasr_next::c2p_verify::v4::boundary_slot_table_opts;
            use crate::tv::m1_bwd_chain::{head_tie_degs, verify_head_normed_tie, HEAD_TIE_LIN, HEAD_TIE_SLOT, NAME_HEAD_TIE};
            let p = chain_payload(61, 2);
            let g = PeGeo::of_shape(p.shape).unwrap();
            let mut r = chain_run(&p, Some(p.statement_digest())).unwrap_or_else(|e| panic!("{}", e.why));
            let u = p.head_tie.clone().expect("the test payload carries the tie");
            let k = head_tie_degs(&g).0.len();
            assert_eq!(k, (g.n_model + g.log_seq()) as usize);
            let point: Vec<E> = (0..k).map(|i| E::from(i as u64 + 3)).collect();
            let c = E::from(5u64);
            let lin0 = r.v.lambda().lin.len();
            let d0 = r.t.digest();
            let mut no_final = u.clone();
            no_final.finals.clear();
            for (w, pt) in [(&no_final, &point[..]), (&u, &point[1..])] {
                let e = verify_head_normed_tie(&mut r.v, &mut r.t, w, pt, c).err().unwrap();
                assert!(e.why.starts_with(NAME_HEAD_TIE), "{}", e.why);
            }
            assert_eq!((r.v.lambda().lin.len(), r.t.digest()), (lin0, d0), "shape refusals touch nothing");
            verify_head_normed_tie(&mut r.v, &mut r.t, &u, &point, c).unwrap_or_else(|e| panic!("{}", e.why));
            assert_eq!(r.v.lambda().lin.len() - lin0, HEAD_TIE_LIN);
            let slot = boundary_slot_table_opts(256, 2, r.v.pe_opts_ex()).unwrap().into_iter().find(|x| x.name == HEAD_TIE_SLOT).unwrap();
            let open = &r.v.lambda().lin[lin0 + 1];
            assert_eq!(open.terms.len(), 2);
            assert!(open.terms.iter().any(|x| x.oracle == 6 && x.offset == slot.offset && x.log_size as usize == k));
            assert!(r.v.lambda().lin[lin0].terms.len() >= k, "1 round block per round");
            let o6 = |c: &crate::fasr_next::c2p_verify::verify::LinClaim| c.terms.iter().filter(|x| x.oracle == 6 && x.offset != slot.offset).map(|x| x.offset).collect::<Vec<_>>();
            let before: std::collections::BTreeSet<u64> = r.v.lambda().lin[..lin0].iter().flat_map(o6).collect();
            let tie: Vec<u64> = r.v.lambda().lin[lin0..].iter().flat_map(o6).collect();
            assert!(!tie.is_empty() && tie.iter().all(|c| !before.contains(c)), "the tie's cells are its own");
            crate::skel::v4drv::set_head_tie(None);

            let mut fw = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_V14, NANO), &section(NANO.2, None), Doors::Record).expect("forward");
            let mut t = Transcript::new(b"tv.head.tie.fwd");
            assert!(verify_head_normed_tie(&mut fw, &mut t, &u, &(0..16).map(|_| E::one()).collect::<Vec<_>>(), c).is_err());
        }

        /// Author: Deepak Buddha. Layer forward-point ties on the verifier: a
        /// chained file takes the exact 15 views, 2 copies and 4 exp ties once
        /// per layer, and the end check refuses a layer left unopened or a
        /// short tie count. Refused: empty singles or copies, a count off by 1,
        /// a single below the backward columns or in the mask slot, a span
        /// across the data ceiling, a 1-term copy, a copy of nonzero value, a
        /// 0 coefficient, an exp tie with a forward term, a 2nd set, and a
        /// forward file.
        #[test]
        fn layer_forward_point_ties_are_set_once_on_a_chained_file() {
            use crate::fasr_next::c2p_verify::gf::E as G;
            use crate::skel::full::rpcsv_claim;
            use crate::skel::v4v::bwd_layer::{fwd_tie_counts, LAYER_DATA_CEIL_NANO, LAYER_FWD_DATA_NANO};
            let p = chain_payload(62, 2);
            let mut r = chain_run(&p, None).unwrap_or_else(|e| panic!("{}", e.why));
            let base = LAYER_FWD_DATA_NANO;
            let (nv, nc, ne) = fwd_tie_counts(&crate::fasr_next::c2p_verify::v4::PeGeo::nano_8m(256, 2));
            assert_eq!((nv, nc, ne), (15, 2, 4), "21 ties per Nano layer");
            assert_eq!(r.v.fwd_ties_per_layer(), Some(21));
            let single = |off: u64| rpcsv_claim(&(off, 4, vec![E::from(2u64); 4], E::from(7u64))).unwrap();
            let singles = |n: usize| (0..n as u64).map(|i| single(base + 16 * i)).collect::<Vec<_>>();
            let term = |off: u64, coef: E| crate::fasr_next::msc::LinTerm { oracle: 1, offset: off, log_size: 4, point: vec![E::from(3u64); 4], coef };
            let lin = |terms: Vec<_>, value: E| {
                crate::skel::v4v::bwd::layer_gf(&crate::fasr_next::msc::LinClaim { terms, value }.canonical()).unwrap()
            };
            let copy_at = |bwd: u64| lin(vec![term(1 << 16, E::one()), term(bwd, -E::from(4u64))], E::from(0u64));
            let copy = || copy_at(base);
            let rows = |first: u64| lin(vec![term(first, E::one()), term(base + 16, E::from(2u64)), term(base + 32, E::from(3u64))], E::from(5u64));
            let honest = || [vec![copy(), copy()], (0..ne).map(|_| rows(base)).collect()].concat();
            let with = |f: &dyn Fn(&mut Vec<crate::fasr_next::c2p_verify::LinClaim>)| {
                let mut c = honest();
                f(&mut c);
                c
            };
            let one_term = with(&|c| c[0].terms.truncate(1));
            let valued = with(&|c| c[0].value = G::ONE);
            let zero_coef = with(&|c| c[0].terms[1].coef = G::ZERO);
            let zero_exp_coef = with(&|c| c[2].terms[0].coef = G::ZERO);
            let fwd_in_exp = with(&|c| c[2] = rows(1 << 16));
            let copy_in_mask = with(&|c| c[1] = copy_at(LAYER_DATA_CEIL_NANO));
            let bad: Vec<(&str, Vec<_>, Vec<_>)> = vec![
                ("empty singles", vec![], honest()),
                ("empty copies", singles(nv), vec![]),
                ("14 singles", singles(nv - 1), honest()),
                ("16 singles", singles(nv + 1), honest()),
                ("3 exp ties", singles(nv), honest()[..nc + ne - 1].to_vec()),
                ("1 copy", singles(nv), honest()[1..].to_vec()),
                ("a single below the columns", [vec![single(base - 16)], singles(nv - 1)].concat(), honest()),
                ("a single in the mask slot", [vec![single(LAYER_DATA_CEIL_NANO)], singles(nv - 1)].concat(), honest()),
                ("a single across the ceiling", [vec![single(LAYER_DATA_CEIL_NANO - 8)], singles(nv - 1)].concat(), honest()),
                ("a copy term in the mask slot", singles(nv), copy_in_mask),
                ("a 1-term copy", singles(nv), one_term),
                ("a copy of nonzero value", singles(nv), valued),
                ("a 0 copy coefficient", singles(nv), zero_coef),
                ("a 0 exp coefficient", singles(nv), zero_exp_coef),
                ("an exp tie with a forward term", singles(nv), fwd_in_exp),
            ];
            for (what, s, c) in bad {
                let e = r.v.set_layer_fwd_ties(0, s, c).err().unwrap_or_else(|| panic!("{what} admitted"));
                assert!(e.why.starts_with(crate::skel::v4v::NAME_CHAIN_FWD_TIE), "{what}: {}", e.why);
            }
            r.v.set_layer_fwd_ties(0, singles(nv), honest()).unwrap();
            assert!(r.v.set_layer_fwd_ties(0, singles(nv), honest()).is_err(), "set twice");
            let e = r.v.check_fwd_ties_done().err().unwrap();
            assert!(e.why.contains("layer 0 left unopened"), "{}", e.why);
            assert_eq!(r.v.fwd_tied(), (0, 0));
            let mut done = chain_run(&p, None).unwrap_or_else(|e| panic!("{}", e.why)).v;
            done.plant_fwd_tied((21 * 2, 2));
            done.check_fwd_ties_done().unwrap();
            done.plant_fwd_tied((21 * 2 - 1, 2));
            let e = done.check_fwd_ties_done().err().unwrap();
            assert!(e.why.contains("41 tie claims opened, want Some(42)"), "{}", e.why);
            let mut fw = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_V14, NANO), &section(NANO.2, None), Doors::Record).expect("forward");
            assert!(fw.set_layer_fwd_ties(0, singles(nv), honest()).is_err(), "a forward file");
            assert!(fw.check_fwd_ties_done().is_err(), "a forward file ties no layer");
        }

        /// Author: Deepak Buddha. 6 forgeries, each refused by name on the
        /// clean verifier and admitted (as a waiver, no ZERO-WAIVER line) only
        /// under its own test plant: a D-s final list cut short, a D-s receiver
        /// dropped, a CE scale off its count, an aux receiver dropped, a raised
        /// receiver dropped, a raised unit without its degree-3 round.
        #[test]
        fn six_forgeries_are_refused_by_name_and_each_passes_only_its_plant() {
            use crate::fasr_next::msc::NAME_DROP_RAISE;
            use crate::skel::v4v::bwd::NAME_DS_UNBOUND;
            use crate::skel::v4v::msc_ds::NAME_WDS_LEDGER;
            use crate::tv::m1_bwd_chain::{head_direct_values, set_plant, Plant, NAME_AUX_LEDGER};
            let base = chain_payload(40, 2);
            let short = (0..base.ds_units.len())
                .filter(|&j| base.ds_units[j].finals.len() > 1)
                .map(|j| {
                    let mut q = base.clone();
                    q.ds_units[j].finals.pop();
                    q
                })
                .find(|q| head_direct_values(q).as_ref() == Some(&q.head_direct))
                .expect("a D-s final that feeds no head direct value");
            let mut ce = base.clone();
            ce.ce_scale.mant ^= 1;
            let mut drop = base.clone();
            drop.wds_bwd[3].rounds.last_mut().unwrap().truncate(2);
            let forged: [(&str, &M1BwdChainPayload, Option<Plant>, BwdMutant, &str); 6] = [
                ("D-s final list cut short", &short, None, BwdMutant::SkipFinals, NAME_CHAIN_COUNTS),
                ("D-s receiver dropped", &base, Some(Plant::DropDsReceiver), BwdMutant::SkipBind, NAME_DS_UNBOUND),
                ("CE scale off its count", &ce, None, BwdMutant::WrongCeScale, bwd_head::NAME_CE_SCALE),
                ("aux receiver dropped", &base, Some(Plant::DropAuxReceiver), BwdMutant::SkipAuxReceiver, NAME_AUX_LEDGER),
                ("raised receiver dropped", &base, Some(Plant::DropWdsReceiver), BwdMutant::SkipWdsReceiver, NAME_WDS_LEDGER),
                ("raised unit without its degree-3 round", &drop, None, BwdMutant::DropWdsRaise, NAME_DROP_RAISE),
            ];
            let (mut refused, mut admitted) = (0, 0);
            for (what, q, plant, own, name) in forged {
                for m in std::iter::once(None).chain(BwdMutant::ALL.map(Some)) {
                    set_plant(plant);
                    set_mutant(m);
                    let r = chain_run(q, Some(q.statement_digest()));
                    set_mutant(None);
                    set_plant(None);
                    match r {
                        Ok(r) if m == Some(own) => {
                            assert!(r.s.waivers >= 1 && r.s.open_line().is_none(), "{what}: {:?}", r.s);
                            admitted += 1;
                        }
                        Err(e) if m != Some(own) => {
                            assert!(e.why.contains(name), "{what} under {m:?}: {}", e.why);
                            refused += 1;
                        }
                        Ok(_) => panic!("{what} passes under {m:?}"),
                        Err(e) => panic!("{what}: its plant {own:?} refuses: {}", e.why),
                    }
                }
            }
            assert_eq!((refused, admitted), (36, 6));
            let r = chain_run(&base, Some(base.statement_digest())).unwrap_or_else(|e| panic!("{}", e.why));
            let ties = (FWD_VIEW_TIES_NANO + FWD_COPY_TIES + FWD_EXP_TIES_NANO) * r.s.layers;
            let done = ChainSummary { layer_opened: r.s.layer_claims - r.s.pending_views, fwd_ties: ties, fwd_tie_layers: r.s.layers, head_tied: true, ..r.s.clone() };
            assert!(r.s.waivers == 0 && done.open_line().is_some(), "control: the base passes clean");
        }

        /// Author: Deepak Buddha. A chained layer finish takes its backward
        /// list before it opens anything, and no unconditional chain refusal
        /// is left in it (source guard).
        #[test]
        fn a_chained_layer_finish_takes_its_backward_list_before_its_opening() {
            let src = include_str!("../skel/v4v.rs");
            let body = src.split("    pub fn finish<'c>(").nth(1).expect("the layer finish");
            let body = body.split("    pub fn group_end(").next().expect("the finish body");
            let take = body.find("self.bwd_layers.remove(&l)").expect("the backward list");
            assert!(take < body.find("self.ledger.open(cs)?").expect("the opening"));
            assert!(!body.contains("return no(V4Site::Statement, NAME_CHAIN_LAYER_OPEN);"));
            assert_eq!(body.matches("with_bwd(").count(), 1, "the Record arm merges");
            let arm = src.split("    fn test_lin_arm<").nth(1).expect("the test arm");
            assert!(arm.split("\n    }\n").next().unwrap().contains("with_bwd("), "the test doors merge");
        }

        // ---- a chained layer's C2' opening at a test oracle

        use crate::fasr_next::c2p_verify::gf::{self, E as GE, F};
        use crate::fasr_next::c2p_verify::prover::{claim_value, layer_lin_on, prove_layer_lin, splitmix, Cheat, ClaimIn, CommitIn, LinTermIn, Order, ProvedEnd};
        use crate::fasr_next::c2p_verify::tests::statement_of;
        use crate::fasr_next::c2p_verify::verify::{canonical_lin, pad_coeffs_of, LinClaim as VLin, FIELD_GF3, SETTLED};
        use crate::fasr_next::fs::Blake3Chain;
        use crate::fasr_next::msc::{self, TieGroup, TieItem, TieKind};
        use crate::skel::mask_slot::{slot_base, BWD_RB_BASE, BWD_RS_BASE_GROUP, R_S_START};
        use crate::skel::v4v::BwdOpen;

        /// The test oracles: `2^22` cells, the layer slot `[3 * 2^20, 7 * 2^19)`,
        /// the 30 backward columns (`2,131,200` cells) below it, and the forward
        /// reads at `T_DATA`.
        const T_LOG_N: u32 = 22;
        const T_LOG_M: u32 = 3;
        /// The first layer of P4 at `L = 2`.
        const T_LAYER: u32 = 1;
        const T_HIGH: u64 = 7 << 19;
        const T_DATA: u64 = T_HIGH + (1 << 16);

        fn t_chain() -> Blake3Chain {
            Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32])
        }

        fn t_pts(seed: u64, n: usize) -> Vec<GE> {
            splitmix(seed, 3 * n).chunks(3).map(|c| GE([c[0], c[1], c[2]])).collect()
        }

        /// Mode 7: the top `512 m` cells are the zero pad area.
        fn t_cells(seed: u64) -> Vec<F> {
            let mut c = splitmix(seed, 1 << T_LOG_N);
            let pad = (1usize << T_LOG_N) - ((pad_coeffs_of(MODE_H1K3E, 1) as usize) << T_LOG_M);
            c[pad..].fill(F::ZERO);
            c
        }

        /// The first backward column cell of layer `T_LAYER` at Nano.
        fn col0() -> u64 {
            let g = PeGeo::of_shape((1, 256, 2)).unwrap();
            let s = crate::skel::v4v::bwd_layer::bwd_col_slots(&g, T_LAYER, crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO).unwrap();
            s.iter().map(|x| x.offset).min().unwrap()
        }

        /// The list moved from the `2^26`-cell Nano oracle to the test oracle:
        /// slot cells keep their offset above the slot base, column cells
        /// their offset above the first column (past `2^20`: from `T_HIGH`);
        /// the items are slot relative.
        fn relocate(b: &mut BwdOpen) {
            let (nb, tb, c0) = (slot_base(26), slot_base(T_LOG_N), col0());
            for c in b.0.iter_mut() {
                for t in c.terms.iter_mut() {
                    t.offset = match t.offset {
                        o if o >= nb => o - nb + tb,
                        o if o - c0 + (1 << t.log_size) <= tb => o - c0,
                        o => {
                            assert!(o - c0 >= tb, "a column across the slot base");
                            T_HIGH + (o - c0 - tb)
                        }
                    };
                }
            }
            b.0 = canonical_lin(&b.0);
        }

        /// The chained verifier of `p` (TestShapes door) after its section,
        /// with `open` as layer `T_LAYER`'s C2' wire; `bwd`: the section runs
        /// (else P4 starts with no backward list), its `T_LAYER` list moved
        /// to the test oracle.
        fn chained(p: &M1BwdChainPayload, open: &[u8], bwd: bool) -> Result<V4Verifier, Refused> {
            use crate::skel::v4v::msc_ds;
            let st = stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, p.shape);
            let sec = crate::tv::m1_bwd_chain::stub_section(&st, &p.encode(), Some((T_LAYER, open)));
            let r = (|| -> Result<V4Verifier, Refused> {
                let mut v = V4Verifier::new(st, &sec, Doors::TestShapes)?;
                let mut t = Transcript::new(b"tv.bwd.section.test");
                v.absorb_sb14(&mut t)?;
                v.absorb_mr14(&mut t)?;
                v.absorb_br14(&mut t)?;
                let tok = absorb_root6(&v, &mut TView::new(&mut t))?;
                for l in 0..p.shape.2 {
                    v.p2(l)?;
                }
                if bwd {
                    msc_ds::begin_opts(p.shape, v.pe_opts_ex())?;
                    crate::skel::v4drv::set_tokens(Some(tokens(p.shape.1)));
                    crate::skel::v4drv::set_final_rf_frac(Some(p.final_rf_frac));
                    let s = verify_bwd_chain(&mut v, &mut t, tok, Some(p.statement_digest()))?;
                    assert!(s.waivers == 0 && s.layer_opened == 0 && s.open_line().is_none());
                }
                Ok(v)
            })();
            msc_ds::clear();
            crate::skel::v4drv::set_tokens(None);
            crate::skel::v4drv::set_final_rf_frac(None);
            let _ = crate::tv::m1_bwd_chain::take_layer_claims();
            let mut v = r?;
            if let Some(b) = v.bwd_layer_lin_mut(T_LAYER) {
                relocate(b);
            }
            Ok(v)
        }

        /// 3 forward-style claims: a 16-cell block, a scalar home and a
        /// 32-cell block of the forward regions, each beside a data read.
        fn fwd_terms() -> (Vec<Vec<LinTermIn>>, Vec<TieItem>) {
            let tb = slot_base(T_LOG_N);
            let term = |s: u64, off: u64, lg: u32| LinTermIn { x: 0, slot: ClaimIn { offset: off, log_size: lg, point: t_pts(s, lg as usize) }, coef: t_pts(s + 100, 1)[0] };
            let lin = vec![
                vec![term(1, tb, 4), term(2, T_DATA, 6)],
                vec![term(3, tb + R_S_START, 2), term(4, T_DATA + 64, 6)],
                vec![term(5, tb + 32, 5), term(6, T_DATA + 128, 6)],
            ];
            let items = vec![TieItem { kind: TieKind::Block, cell: 0 }, TieItem { kind: TieKind::Scalar, cell: R_S_START }, TieItem { kind: TieKind::Block32, cell: 32 }];
            (lin, items)
        }

        fn eval(cells: &[F], c: &VLin) -> GE {
            c.terms.iter().fold(GE::ZERO, |s, t| s + t.coef * claim_value(cells, &ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() }))
        }

        fn det3(m: &dyn Fn(usize, usize) -> F) -> F {
            m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
        }

        /// Moves 3 cells of a slot group `c` reads (read by `c` alone) so
        /// that `c` holds at `want`: the mask a prover commits for that value.
        fn fit(cells: &mut [F], c: &VLin, want: GE, groups: &[TieGroup]) {
            let inside = |g: &TieGroup, x: u64| x >= g.offset && x < g.offset + g.len;
            let eqs: Vec<Vec<GE>> = c.terms.iter().map(|t| gf::eq_table(&t.point)).collect();
            let w = |x: u64| {
                c.terms.iter().zip(&eqs).filter(|(t, _)| x >= t.offset && x < t.offset + (1u64 << t.log_size)).fold(GE::ZERO, |s, (t, e)| s + t.coef * e[(x - t.offset) as usize])
            };
            let r = want - eval(cells, c);
            for g in groups.iter().filter(|g| c.terms.iter().any(|t| inside(g, t.offset))) {
                let xs: Vec<u64> = (g.offset..g.offset + g.len).collect();
                let ws: Vec<GE> = xs.iter().map(|&x| w(x)).collect();
                for a in 0..xs.len() {
                    for b in a + 1..xs.len() {
                        for d in b + 1..xs.len() {
                            let col = [ws[a], ws[b], ws[d]];
                            let det = det3(&|i, j| col[j].0[i]);
                            if det == F::ZERO {
                                continue;
                            }
                            let inv = det.inv();
                            for (j, &x) in [xs[a], xs[b], xs[d]].iter().enumerate() {
                                let dj = det3(&|i, k| if k == j { r.0[i] } else { col[k].0[i] }) * inv;
                                cells[x as usize] = cells[x as usize] + dj;
                            }
                            assert_eq!(eval(cells, c), want, "the fit");
                            return;
                        }
                    }
                }
            }
            panic!("no 3 independent slot cells for a claim of {} terms", c.terms.len());
        }

        /// The test layer opening: oracle-1 cells with each backward claim
        /// fitted to its derived value (`bump`: claim k to value + 1), `edit`
        /// after the fit, then the proof of the forward and backward claims.
        /// Returns the proof and the forward claims with their values.
        fn open_layer(b: &BwdOpen, bump: Option<usize>, edit: &dyn Fn(&mut Vec<F>)) -> (ProvedEnd, Vec<VLin>) {
            let (flin, fitems) = fwd_terms();
            let slot = msc::layer_slot(T_LOG_N).unwrap();
            let items: Vec<TieItem> = fitems.iter().chain(&b.1).copied().collect();
            let groups = msc::groups_from_items(slot, &items).unwrap();
            let mut c1 = t_cells(0x1A);
            for (k, c) in b.0.iter().enumerate() {
                let want = if bump == Some(k) { c.value + GE::ONE } else { c.value };
                fit(&mut c1, c, want, &groups);
            }
            edit(&mut c1);
            let fwd: Vec<VLin> = flin
                .iter()
                .map(|ts| {
                    let terms: Vec<_> = ts.iter().map(|t| cv_term(t)).collect();
                    let mut c = VLin { terms, value: GE::ZERO };
                    c.value = eval(&c1, &c);
                    c
                })
                .collect();
            let mut lin = flin;
            lin.extend(b.0.iter().map(|c| c.terms.iter().map(|t| LinTermIn { x: 0, slot: ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() }, coef: t.coef }).collect()));
            let _g = layer_lin_on();
            let ins: Vec<CommitIn> = (1..=3u32)
                .map(|o| CommitIn { log_n: T_LOG_N, log_m: T_LOG_M, layer: T_LAYER, oracle: o, mode: MODE_H1K3E, cells: if o == 1 { c1.clone() } else { t_cells(0x2B + u64::from(o)) } })
                .collect();
            let single = vec![ClaimIn { offset: T_DATA + 1024, log_size: 6, point: t_pts(11, 6) }];
            let other = |s| vec![ClaimIn { offset: 0, log_size: 6, point: t_pts(s, 6) }];
            let h = prove_layer_lin(&mut t_chain(), &SETTLED, &ins, &[single, other(12), other(13)], &lin, &[9; 32], Order::Whir, Cheat::None);
            (h, canonical_lin(&fwd))
        }

        fn cv_term(t: &LinTermIn) -> crate::fasr_next::c2p_verify::verify::LinTerm {
            crate::fasr_next::c2p_verify::verify::LinTerm { oracle: 1, offset: t.slot.offset, log_size: t.slot.log_size, point: t.slot.point.clone(), coef: t.coef }
        }

        /// Layer `T_LAYER`'s P4 and finish on `v`: the forward list set by the
        /// driver hook, then the opening of the forward and backward lists.
        fn finish_t(v: &mut V4Verifier, o: &(ProvedEnd, Vec<VLin>), fwd: bool) -> Result<(), Refused> {
            v.begin(T_LAYER)?;
            if fwd {
                v.set_layer_lin(T_LAYER, o.1.clone(), fwd_terms().1, o.1.len())?;
            }
            let st = statement_of(&SETTLED, &o.0.cs);
            let mut ch = t_chain();
            let r = v.finish(T_LAYER, &mut ch, &st, &SETTLED, &o.0.cs, &o.0.claims).map(|g| assert!(g.is_none(), "n_g = 1"));
            r
        }

        /// The prover's replay ([`crate::tv::m1_bwd_chain::layer_claims`]) of
        /// `p` from the transcript at the section start.
        fn replay(p: &M1BwdChainPayload) -> std::collections::BTreeMap<u32, crate::tv::m1_bwd_chain::BwdLayerLin> {
            let (_, mut t, _) = prefix_chain(p).expect("prefix");
            let out = crate::tv::m1_bwd_chain::layer_claims(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, p.shape), &mut t, p, tokens(p.shape.1));
            let _ = crate::tv::m1_bwd_chain::take_layer_claims();
            out.unwrap_or_else(|e| panic!("{}", e.why))
        }

        /// Author: Deepak Buddha. A chained layer opens its real backward
        /// claims on the layer C2' with a forward list, through the layer
        /// finish (TestShapes door, `prove_layer_lin`): the `T_LAYER` list of
        /// an `L = 2` chained run (port closings on `BWD_RB_BASE` frames and
        /// `BWD_RS_BASE_GROUP` homes, direct opens on its backward columns),
        /// moved to a `2^21`-cell oracle, its masks fitted to the derived
        /// values. The prover's replay gives the same lists. `O_end` is not
        /// run here (its oracles 5 and 6 are not built in a unit test).
        #[test]
        fn a_chained_layer_opens_its_backward_claims_on_the_layer_c2p() {
            let p = chain_payload(50, 2);
            let dry = chained(&p, &[], true).unwrap_or_else(|e| panic!("dry run: {}", e.why));
            let lists = replay(&p);
            assert_eq!(lists.len(), 2);
            let mut n = 0;
            for (l, x) in &lists {
                let want: Vec<VLin> = x.claims.iter().map(|c| bwd::layer_gf(c).unwrap()).collect();
                let mut got = dry.bwd_layer_lin(*l).unwrap().clone();
                if *l != T_LAYER {
                    assert_eq!(got, (want, x.items.clone()), "layer {l}: the prover's replay");
                } else {
                    let mut w = (want, x.items.clone());
                    relocate(&mut w);
                    got.0 = canonical_lin(&got.0);
                    assert_eq!(got, w, "layer {l}: the prover's replay");
                }
                n += x.claims.len();
            }
            assert!(n > 0);
            let b = dry.bwd_layer_lin(T_LAYER).unwrap().clone();
            let tb = slot_base(T_LOG_N);
            let cols = b.0.iter().filter(|c| c.terms.iter().any(|t| t.offset < tb || t.offset >= T_HIGH)).count();
            let rb = b.1.iter().filter(|i| i.kind == TieKind::Block32 && i.cell >= BWD_RB_BASE).count();
            let rs = b.1.iter().filter(|i| i.kind == TieKind::Scalar && i.cell >= R_S_START + 4 * u64::from(BWD_RS_BASE_GROUP)).count();
            assert!(b.1.contains(&TieItem { kind: TieKind::Block32, cell: BWD_RB_BASE }), "the first frame at BWD_RB_BASE");
            assert_eq!(rb + rs, b.1.len(), "every backward item above the forward regions");
            assert!(cols > 0 && rb > 0 && rs > 0, "{cols} column claims, {rb} frames, {rs} homes");

            let o = open_layer(&b, None, &|_| {});
            let want = canonical_lin(&[o.1.clone(), b.0.clone()].concat());
            assert_eq!(canonical_lin(&o.0.lin), want, "the prover's list is the forward list and the derived backward list");
            let mut v = chained(&p, &o.0.proof, true).unwrap_or_else(|e| panic!("{}", e.why));
            finish_t(&mut v, &o, true).unwrap_or_else(|e| panic!("honest: {}", e.line()));
            assert_eq!(v.bwd_opened(), b.0.len());
            assert!(v.bwd_layer_lin(T_LAYER).is_none() && v.bwd_layer_lin(0).is_some());
            let e = v.check_bwd_layers_opened().unwrap_err();
            assert!(e.why.contains("layer 0 left unopened"), "{}", e.why);
            eprintln!("[B2-4a] layer {T_LAYER}: {} forward + {} backward claims opened ({cols} on columns, {rb} frames, {rs} homes)", o.1.len(), b.0.len());
        }

        /// Author: Deepak Buddha. On the same opening: a backward column cell
        /// moved after the fit, a backward claim proved at a value off the
        /// derived one, and the frame at `BWD_RB_BASE` moved after the fit are
        /// each refused at the layer C2'; the backward items dropped are
        /// refused at the copy tie; a finish with no backward list, and one
        /// with no forward list, are refused by name. Control: the honest
        /// opening passes.
        #[test]
        fn a_forged_backward_cell_or_value_is_refused_at_the_layer_c2p() {
            use crate::skel::v4v::{NAME_CHAIN_FWD_LIN, NAME_CHAIN_LAYER_OPEN};
            let p = chain_payload(51, 2);
            let b = chained(&p, &[], true).unwrap().bwd_layer_lin(T_LAYER).unwrap().clone();
            let tb = slot_base(T_LOG_N);
            let col = b.0.iter().flat_map(|c| &c.terms).find(|t| t.offset < tb && t.log_size >= 8).expect("a column term").offset as usize;
            let rb = (tb + BWD_RB_BASE) as usize;
            type Edit = Box<dyn Fn(&mut Vec<F>) + Send + Sync>;
            let forged: [(&str, Option<usize>, Edit); 3] = [
                ("a backward column cell", None, Box::new(move |c: &mut Vec<F>| c[col + 1] = c[col + 1] + F::ONE)),
                ("a backward claim value", Some(0), Box::new(|_: &mut Vec<F>| {})),
                ("the frame at BWD_RB_BASE", None, Box::new(move |c: &mut Vec<F>| (rb..rb + 32).for_each(|i| c[i] = c[i] + c[i] + F::ONE))),
            ];
            let bb = &b;
            let (o, opened) = std::thread::scope(|s| {
                let h = s.spawn(move || open_layer(bb, None, &|_| {}));
                let fs: Vec<_> = forged.iter().map(|(_, bump, edit)| s.spawn(move || open_layer(bb, *bump, edit.as_ref()))).collect();
                (h.join().unwrap(), fs.into_iter().map(|f| f.join().unwrap()).collect::<Vec<_>>())
            });
            let mut refused = 0;
            for ((what, _, _), f) in forged.iter().zip(&opened) {
                let mut v = chained(&p, &f.0.proof, true).unwrap();
                let e = finish_t(&mut v, f, true).expect_err(what);
                assert!(matches!(e.site, V4Site::C2p(_)) && !e.why.contains(NAME_CHAIN_LAYER_OPEN), "{what}: {}", e.line());
                eprintln!("[B2-4a] {what}: {}", e.line());
                refused += 1;
            }
            let mut v = chained(&p, &o.0.proof, true).unwrap();
            v.bwd_layer_lin_mut(T_LAYER).unwrap().1.clear();
            let e = finish_t(&mut v, &o, true).expect_err("items dropped");
            assert!(e.why.starts_with("copy tie"), "{}", e.line());
            refused += 1;
            let mut v = chained(&p, &o.0.proof, false).unwrap();
            let e = finish_t(&mut v, &o, true).expect_err("no backward list");
            assert!(e.why.starts_with(NAME_CHAIN_LAYER_OPEN) && e.site == V4Site::Statement, "{}", e.line());
            refused += 1;
            let mut v = chained(&p, &o.0.proof, true).unwrap();
            let e = finish_t(&mut v, &o, false).expect_err("no forward list");
            assert!(e.why.starts_with(NAME_CHAIN_FWD_LIN), "{}", e.line());
            refused += 1;
            assert_eq!(refused, 6);
            let mut v = chained(&p, &o.0.proof, true).unwrap();
            finish_t(&mut v, &o, true).unwrap_or_else(|e| panic!("control: {}", e.line()));
            assert_eq!(v.bwd_opened(), b.0.len());
        }

        /// Author: Deepak Buddha. Stage A downgrade refusal (P1-4): a
        /// `DESIGN_M1_CHAIN` (0xB8) statement refuses a Stage A `TVBWDSEC`
        /// tail by name, and a `DESIGN_M1` (0x38) statement refuses a
        /// Stage B.2 `TVBWDCH2` tail by name, before any transcript event.
        #[test]
        fn stage_a_downgrade_refused_under_0xb8_and_chain_refused_under_0x38() {
            let stage_a = payload(21).encode();
            let stage_b2 = chain_payload(22, NANO.2).encode();
            let mut refused = 0usize;

            for ver in [STMT_DEV_C1B, STMT_DEV] {
                // Honest controls: 0x38 accepts TVBWDSEC, 0xB8 accepts TVBWDCH2.
                let va = V4Verifier::new(stmt(ver, DESIGN_M1, NANO), &section(NANO.2, Some(&stage_a)), Doors::Record)
                    .unwrap_or_else(|e| panic!("Stage A control at {ver:#x}: {}", e.why));
                assert!(va.st.bwd() && !va.st.chain_design() && !va.chain());
                assert_eq!(va.st.sb14()[va.st.sb14().len() - 3], DESIGN_M1);

                let vb = V4Verifier::new(stmt(ver, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&stage_b2)), Doors::Record)
                    .unwrap_or_else(|e| panic!("Stage B.2 control at {ver:#x}: {}", e.why));
                assert!(vb.st.bwd() && vb.st.chain_design() && vb.chain());
                assert_eq!(vb.st.sb14()[vb.st.sb14().len() - 3], DESIGN_M1_CHAIN);

                // P1-4 downgrade: 0xB8 refuses Stage A TVBWDSEC tail by name.
                let e_down = V4Verifier::new(stmt(ver, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&stage_a)), Doors::Record)
                    .err()
                    .expect("0xB8 must refuse Stage A TVBWDSEC");
                assert_eq!(e_down.site, V4Site::Statement);
                assert!(e_down.why.starts_with(NAME_BWD_DESIGN_TAIL_MISMATCH), "{}", e_down.why);
                assert!(e_down.why.contains("0xB8"), "{}", e_down.why);
                refused += 1;

                // Reverse mismatch: 0x38 refuses Stage B.2 TVBWDCH2 tail by name.
                let e_up = V4Verifier::new(stmt(ver, DESIGN_M1, NANO), &section(NANO.2, Some(&stage_b2)), Doors::Record)
                    .err()
                    .expect("0x38 must refuse Stage B.2 TVBWDCH2");
                assert_eq!(e_up.site, V4Site::Statement);
                assert!(e_up.why.starts_with(NAME_BWD_DESIGN_TAIL_MISMATCH), "{}", e_up.why);
                assert!(e_up.why.contains("TVBWDCH2"), "{}", e_up.why);
                refused += 1;
            }

            // Missing tail under 0xB8 and non-DEV STMT_V14 under 0xB8 both refuse.
            let e_none = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, NANO), &section(NANO.2, None), Doors::Record)
                .err()
                .expect("0xB8 must refuse missing tail");
            assert!(e_none.why.starts_with(NAME_BWD_PAYLOAD), "{}", e_none.why);
            refused += 1;

            assert!(
                V4Verifier::new(stmt(STMT_V14, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&stage_b2)), Doors::Record).is_err(),
                "0xB8 refused at STMT_V14 (0x04)"
            );
            refused += 1;
            assert_eq!(refused, 6);
        }

        /// Author: Deepak Buddha. Multi-input `Start::Inputs` `+c/-c` forgery
        /// refusal via `BWD_BATCH_ALPHA`: on `batch_normed.0` (inputs
        /// `g_gate_1[0]` and `g_up_1[0]`), setting inputs to `(0, 0)` with an
        /// honest zero sum-check gives `out.sigma = 0` and passes layer C2',
        /// whereas forging `(+c, -c)` (which sums to 0 under unrandomized
        /// `(1, 1)` batching) yields nonzero `out.sigma` under `BWD_BATCH_ALPHA`
        /// and is refused at layer C2'.
        #[test]
        fn bwd_batch_alpha_refuses_plus_c_minus_c_multi_input_forgery() {
            use crate::skel::v4v::bwd_graph::{Fam, Graph, Step};
            use ark_ff::Zero;

            let g = PeGeo::of_shape((1, 256, 2)).unwrap();
            let ds_sched = ds_schedule(&g, true);
            let idx_gate = ds_sched.iter().position(|s| s.name() == "g_gate_1").expect("g_gate_1");
            let idx_up = ds_sched.iter().position(|s| s.name() == "g_up_1").expect("g_up_1");
            let gr = Graph::new(&g, true).unwrap();
            let (l0, steps0, _) = &gr.layers[0];
            assert_eq!(*l0, T_LAYER);
            let bn_idx = steps0
                .iter()
                .filter_map(|s| match s {
                    Step::Unit(u) if u.fam == Fam::Port => Some(u.name.as_str()),
                    _ => None,
                })
                .position(|name| name == "batch_normed.0")
                .expect("batch_normed.0 in layer 1 port steps");

            // Honest payload with zero-masked `batch_normed.0` (`normed = 0`, `a0 = a1 = 0`).
            let mut honest_p = chain_payload(53, 2);
            honest_p.ds_units[idx_gate].finals[0] = E::zero();
            honest_p.ds_units[idx_up].finals[0] = E::zero();
            {
                let u = &mut honest_p.layers[0].units[bn_idx];
                u.mu_t = E::zero();
                for r in &mut u.round_polys {
                    r.fill(E::zero());
                }
                u.finals.fill(E::zero());
            }

            let locate_bn = |p: &M1BwdChainPayload| -> (E, BwdOpen, usize) {
                let r = chain_run(p, None).expect("chain_run");
                let l1_claims: Vec<_> = r.layer.iter().filter(|c| c.layer == T_LAYER).collect();
                let bn_lc = l1_claims[bn_idx];
                assert!(bn_lc.pending.is_none() && bn_lc.claim.terms.len() >= 18, "batch_normed.0 shape (got {} terms)", bn_lc.claim.terms.len());
                let mut bn_one = (vec![bwd::layer_gf(&bn_lc.claim).unwrap()], Vec::new());
                relocate(&mut bn_one);
                let target_terms = &bn_one.0[0].terms;
                let b = chained(p, &[], true).expect("chained dry").bwd_layer_lin(T_LAYER).unwrap().clone();
                let matches: Vec<usize> = b.0.iter().enumerate().filter(|(_, c)| &c.terms == target_terms).map(|(i, _)| i).collect();
                assert_eq!(matches.len(), 1, "unique batch_normed.0 claim in layer C2' list");
                (bn_lc.claim.value, b, matches[0])
            };

            let open_with_zero_bn = |b: &BwdOpen, k_bn: usize| -> (ProvedEnd, Vec<VLin>, GE) {
                let (flin, fitems) = fwd_terms();
                let slot = msc::layer_slot(T_LOG_N).unwrap();
                let items: Vec<TieItem> = fitems.iter().chain(&b.1).copied().collect();
                let groups = msc::groups_from_items(slot, &items).unwrap();
                let mut c1 = t_cells(0x1A);
                for (k, c) in b.0.iter().enumerate() {
                    if k != k_bn {
                        fit(&mut c1, c, c.value, &groups);
                    }
                }
                // Zero every mask block and home cell read by `batch_normed.0` (reads == 1).
                for t in &b.0[k_bn].terms {
                    let lo = t.offset as usize;
                    let hi = lo + (1usize << t.log_size);
                    c1[lo..hi].fill(F::ZERO);
                }
                let bn_eval = eval(&c1, &b.0[k_bn]);
                assert_eq!(bn_eval, GE::ZERO, "zero committed cells evaluate to 0");
                for (k, c) in b.0.iter().enumerate() {
                    if k != k_bn {
                        assert_eq!(eval(&c1, c), c.value, "zeroing batch_normed.0 touched claim {k}");
                    }
                }
                let fwd: Vec<VLin> = flin
                    .iter()
                    .map(|ts| {
                        let terms: Vec<_> = ts.iter().map(|t| cv_term(t)).collect();
                        let mut c = VLin { terms, value: GE::ZERO };
                        c.value = eval(&c1, &c);
                        c
                    })
                    .collect();
                let mut lin = flin;
                lin.extend(b.0.iter().map(|c| c.terms.iter().map(|t| LinTermIn { x: 0, slot: ClaimIn { offset: t.offset, log_size: t.log_size, point: t.point.clone() }, coef: t.coef }).collect()));
                let _g = layer_lin_on();
                let ins: Vec<CommitIn> = (1..=3u32)
                    .map(|o| CommitIn { log_n: T_LOG_N, log_m: T_LOG_M, layer: T_LAYER, oracle: o, mode: MODE_H1K3E, cells: if o == 1 { c1.clone() } else { t_cells(0x2B + u64::from(o)) } })
                    .collect();
                let single = vec![ClaimIn { offset: T_DATA + 1024, log_size: 6, point: t_pts(11, 6) }];
                let other = |s| vec![ClaimIn { offset: 0, log_size: 6, point: t_pts(s, 6) }];
                let h = prove_layer_lin(&mut t_chain(), &SETTLED, &ins, &[single, other(12), other(13)], &lin, &[9; 32], Order::Whir, Cheat::None);
                (h, canonical_lin(&fwd), bn_eval)
            };

            // Positive control (c = 0): exact sigma == 0 and layer C2' accepts.
            let (honest_sigma, b_hon, k_hon) = locate_bn(&honest_p);
            assert_eq!(honest_sigma, E::zero(), "honest c = 0 gives exact sigma = 0");
            assert_eq!(b_hon.0[k_hon].value, GE::ZERO);
            let (h_hon, fwd_hon, _) = open_with_zero_bn(&b_hon, k_hon);
            let mut v_hon = chained(&honest_p, &h_hon.proof, true).unwrap();
            finish_t(&mut v_hon, &(h_hon, fwd_hon), true).unwrap_or_else(|e| panic!("honest c = 0 control: {}", e.line()));

            // Forgeries (+c on g_gate_1[0], -c on g_up_1[0]): sum cancels under (1, 1)
            // but BWD_BATCH_ALPHA breaks cancellation and C2' refuses every forgery.
            let mut refused = 0usize;
            for raw_c in [0x1337u64, 0xDEAD_BEEFu64] {
                let c = E::from(raw_c);
                let mut forged_p = honest_p.clone();
                forged_p.ds_units[idx_gate].finals[0] = c;
                forged_p.ds_units[idx_up].finals[0] = -c;
                assert_eq!(
                    forged_p.ds_units[idx_gate].finals[0] + forged_p.ds_units[idx_up].finals[0],
                    E::zero(),
                    "+c/-c cancels under unrandomized (1, 1)"
                );
                let (forged_sigma, b_f, k_f) = locate_bn(&forged_p);
                assert_ne!(forged_sigma, E::zero(), "BWD_BATCH_ALPHA prevents +c/-c cancellation (c={raw_c:#x})");
                assert_ne!(b_f.0[k_f].value, GE::ZERO);
                let (h_f, fwd_f, bn_eval) = open_with_zero_bn(&b_f, k_f);
                assert_ne!(bn_eval, b_f.0[k_f].value);
                let mut v_f = chained(&forged_p, &h_f.proof, true).unwrap();
                let e = finish_t(&mut v_f, &(h_f, fwd_f), true).expect_err("+c/-c forgery must fail C2'");
                assert!(matches!(e.site, V4Site::C2p(_)), "c={raw_c:#x}: {}", e.line());
                refused += 1;
            }
            assert_eq!(refused, 2);
        }

        /// Author: Deepak Buddha. Pre-transcript `screen_chain_payload` refuses
        /// `adamw_mr_next = Some([1u8; 32])` and malformed layer port round
        /// degrees (short poly, oversized poly, wrong round count) both directly
        /// and inside `V4Verifier::new` before any transcript event.
        #[test]
        fn screen_chain_payload_refuses_adamw_mr_next_and_bad_layer_round_degrees_pre_transcript() {
            let p = chain_payload(25, NANO.2);
            // Positive control: clean payload passes both direct screen and V4Verifier::new.
            assert_eq!(screen_chain_payload(NANO, true, &p, true), Ok(()));
            assert!(
                V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&p.encode())), Doors::Record).is_ok(),
                "control"
            );

            let mut refused = 0usize;

            // 1. adamw_mr_next = Some([1u8; 32]) refused pre-transcript.
            let mut q_mr = p.clone();
            q_mr.adamw_mr_next = Some([1u8; 32]);
            let e_scr = screen_chain_payload(NANO, true, &q_mr, true).expect_err("adamw_mr_next refused");
            assert_eq!(e_scr.site, V4Site::Statement);
            assert!(e_scr.why.starts_with(NAME_CHAIN_COUNTS) && e_scr.why.contains("adamw_mr_next"), "{}", e_scr.why);
            let e_new = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&q_mr.encode())), Doors::Record)
                .err()
                .expect("V4Verifier::new refuses adamw_mr_next pre-transcript");
            assert_eq!(e_new.site, V4Site::Statement);
            assert!(e_new.why.contains("adamw_mr_next"), "{}", e_new.why);
            refused += 1;

            // 2. Malformed layer port round degrees (short poly, oversized poly, wrong round count).
            let mut q_short = p.clone();
            q_short.layers[0].units[0].round_polys[0].pop();
            let mut q_long = p.clone();
            q_long.layers[0].units[0].round_polys[0].push(E::one());
            let mut q_count = p.clone();
            q_count.layers[1].units[0].round_polys.pop();

            for (label, q) in [("short poly", &q_short), ("oversized poly", &q_long), ("wrong round count", &q_count)] {
                let e_scr = screen_chain_payload(NANO, true, q, true).expect_err(label);
                assert_eq!(e_scr.site, V4Site::Shape, "{label}: {}", e_scr.why);
                assert!(e_scr.why.starts_with(NAME_CHAIN_COUNTS) && e_scr.why.contains("round degrees"), "{label}: {}", e_scr.why);
                let e_new = V4Verifier::new(stmt(STMT_DEV_C1B, DESIGN_M1_CHAIN, NANO), &section(NANO.2, Some(&q.encode())), Doors::Record)
                    .err()
                    .expect(label);
                assert_eq!(e_new.site, V4Site::Shape, "{label}: {}", e_new.why);
                assert!(e_new.why.contains("round degrees"), "{label}: {}", e_new.why);
                refused += 1;
            }
            assert_eq!(refused, 4);
        }

        /// Author: Deepak Buddha. Patch 1B exact Head RMSNorm VJP parity on
        /// `k_final = 14`: the chained formula (`2^{-k_final} * u * gnf -
        /// 2^{-k_final} * 2^{-nm} * (u * dot(gnf, normed)) * normed`) equals
        /// Stage A `drmsnorm_resident` bit-for-bit across all `256 x 256`
        /// entries, satisfies the `final_drms_term1 + final_drms_term2` and
        /// `final_drms_c3_dot` random-point MLE equations, and fails when
        /// `k_final` is mutated (`14 -> 13`).
        #[test]
        fn exact_head_rmsnorm_vjp_matches_stage_a_bit_for_bit_on_k14() {
            use crate::goldilocks::Goldilocks as B;
            use crate::skel::v4v::bwd_head::eq_mle;
            use ark_ff::{Field, UniformRand, Zero};

            let (s, dm, nm, k_final) = (256usize, 256usize, 8u32, 14u32);
            let mut rng = StdRng::seed_from_u64(0x1B14);
            let x_final: Vec<B> = (0..s * dm).map(|_| B::rand(&mut rng)).collect();
            let gnf: Vec<B> = (0..s * dm).map(|_| B::rand(&mut rng)).collect();
            let rf: Vec<B> = (0..s).map(|_| B::rand(&mut rng)).collect();

            let pow2_k = B::from(1u64 << k_final);
            let inv_2k = pow2_k.inverse().unwrap();
            let inv_d = B::from(1u64 << nm).inverse().unwrap();
            let neg_inv_d_2k = -(inv_2k * inv_d);

            // Committed `rowscale_vec_16` holds `u[r] = 2^{k_final} * rf[r]`, `normed[r, c] = rf[r] * x_final[r, c]`.
            let u: Vec<B> = rf.iter().map(|&r| pow2_k * r).collect();
            let mut normed = vec![B::from(0u64); s * dm];
            for r in 0..s {
                for c in 0..dm {
                    normed[r * dm + c] = rf[r] * x_final[r * dm + c];
                }
            }

            // Stage A reference: `rf * gnf - (rf^3 / d_m) * (sum_c gnf * x_final) * x_final`.
            let mut gx_stage_a = vec![B::from(0u64); s * dm];
            for r in 0..s {
                let mut dot_a = B::from(0u64);
                for c in 0..dm {
                    dot_a += gnf[r * dm + c] * x_final[r * dm + c];
                }
                let coef = rf[r] * rf[r] * rf[r] * inv_d;
                for c in 0..dm {
                    gx_stage_a[r * dm + c] = rf[r] * gnf[r * dm + c] - coef * dot_a * x_final[r * dm + c];
                }
            }

            // Patch 1B chained formula: `2^{-k} u gnf - 2^{-k} 2^{-nm} (u dot(gnf, normed)) normed`.
            let mut dot_chain = vec![B::from(0u64); s];
            let mut gx_chain = vec![B::from(0u64); s * dm];
            for r in 0..s {
                let mut d = B::from(0u64);
                for c in 0..dm {
                    d += gnf[r * dm + c] * normed[r * dm + c];
                }
                dot_chain[r] = d;
                let u_dot = u[r] * d;
                for c in 0..dm {
                    gx_chain[r * dm + c] = inv_2k * u[r] * gnf[r * dm + c] + neg_inv_d_2k * u_dot * normed[r * dm + c];
                }
            }
            assert_eq!(gx_chain, gx_stage_a, "Patch 1B grad_x_L must match Stage A bit-for-bit on k_final = 14");

            // Random-point MLE sumcheck verification of term1, term2, and c3_dot over GF(p^3).
            let lift = |x: B| E::from_base_prime_field(x);
            let base: Vec<E> = (0..16).map(|_| E::rand(&mut rng)).collect();
            let (rc, rs) = base.split_at(8);
            let eq_c: Vec<E> = (0..dm).map(|c| eq_mle(rc, &crate::skel::v4v::bwd_head::bits(c as u64, 8))).collect();
            let eq_s: Vec<E> = (0..s).map(|r| eq_mle(rs, &crate::skel::v4v::bwd_head::bits(r as u64, 8))).collect();

            let mut t1 = E::zero();
            let mut t2 = E::zero();
            let mut gx_at_base = E::zero();
            for r in 0..s {
                let mut gnf_r = E::zero();
                let mut nf_r = E::zero();
                let mut gx_r = E::zero();
                for c in 0..dm {
                    gnf_r += eq_c[c] * lift(gnf[r * dm + c]);
                    nf_r += eq_c[c] * lift(normed[r * dm + c]);
                    gx_r += eq_c[c] * lift(gx_chain[r * dm + c]);
                }
                t1 += lift(inv_2k) * eq_s[r] * lift(u[r]) * gnf_r;
                t2 += lift(neg_inv_d_2k) * eq_s[r] * lift(u[r] * dot_chain[r]) * nf_r;
                gx_at_base += eq_s[r] * gx_r;
            }
            assert_eq!(t1 + t2, gx_at_base, "final_drms_term1 + final_drms_term2 == grad_x_L(base)");

            // Positive control: wrong exponent k_final = 13 breaks parity and MLE check.
            let bad_inv_2k = B::from(1u64 << (k_final - 1)).inverse().unwrap();
            let bad_mismatches = (0..s * dm)
                .filter(|&idx| {
                    let r = idx / dm;
                    let bad_v = bad_inv_2k * u[r] * gnf[idx] - (bad_inv_2k * inv_d) * (u[r] * dot_chain[r]) * normed[idx];
                    bad_v != gx_stage_a[idx]
                })
                .count();
            assert_eq!(bad_mismatches, s * dm, "positive control: wrong k_final must fail parity");
            assert_ne!(t1 * E::from(2u64) + t2 * E::from(2u64), gx_at_base, "positive control: wrong k_final fails MLE check");
        }

        fn payload_at(layers: u32) -> M1BwdPayload {
            let g = PeGeo::of_shape((1, 256, layers)).unwrap();
            let mut p = payload(6);
            let mut r = StdRng::seed_from_u64(6);
            p.units = ds_schedule(&g, true)
                .into_iter()
                .map(|s| {
                    let (k, base, nf) = s.kind.rounds(&g);
                    let round_polys = ds_degs(k, base, nf).0.into_iter().map(|d| (0..d).map(|_| E::rand(&mut r)).collect()).collect();
                    let a_scat = (s.kind == DsKind::Scatter).then(|| E::rand(&mut r));
                    WireDsUnit { given_point: None, a_scat, mu_t: E::rand(&mut r), round_polys, finals: (0..nf).map(|_| E::rand(&mut r)).collect() }
                })
                .collect();
            p
        }
    }
}
