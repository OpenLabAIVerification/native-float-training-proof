//! Stage B.2 (DEV, not of record; author: Deepak Buddha): the receiver
//! contract of the chained backward section. For every masked final of 1 M1
//! step (282 D-s, 59 aux, 105 raised weight-DS and 122 port finals per layer
//! at Nano) it names exactly 1 receiver: an input of a later unit, the input
//! of a raised weight DS, a direct open on a committed operand, or a head
//! direct closing. A receiver reads the final's home scalar on its own oracle
//! (oracle 6 at `O_end`, oracle 1 of the layer).
//!
//! Every layer unit is an exact equation of the Llama Nano 8M backward: the
//! RMSNorm and residual VJPs, SwiGLU, the RoPE VJP, the score and value
//! matrix products and the softmax VJP with its committed row dot.
//! [`Graph::check`] proves the shape: 1 receiver per final, each after its
//! producer, every unit on its frozen schedule.

use std::collections::{BTreeMap, BTreeSet};

use super::bwd::{ds_degs, ds_schedule, sched_dims_of};
use super::bwd_layer::{aux_schedule, bwd_port_units, head_direct, wds_bwd_verify_order, wds_key, BwdCol, FinalKey, PORT_O6_OPENS};
use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::resident::reduce::masked_port::CAUSAL_BLOCKS;
use crate::skel::msc_prove::{schedule_ks_m1_exec_dims, WdsExecEntry};

pub const NAME_GRAPH: &str = "backward receiver graph";
pub const NAME_GRAPH_GAINS: &str = "chained section without the gains";

/// The family of a final: its ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fam {
    Ds,
    Aux,
    Port,
    Wds,
}

/// A final of the step: its family and its ledger key.
pub type Fk = (Fam, FinalKey);

pub fn fk(fam: Fam, unit: impl Into<String>, atom: usize, layer: Option<u32>) -> Fk {
    (fam, FinalKey::new(unit, atom, layer))
}

/// What a unit sums after its anchor `A(r)`, the finals `f`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kern {
    /// `A f0`.
    Lin,
    /// `A f0 f1`.
    Prod,
    /// `f0 f1` with no `eq` anchor (matrix-multiply contraction, degree 2 base).
    Matmul,
    /// SwiGLU backward: `a0 f0 f2 + a1 f0 f1` (2 inputs) or `A f0 (f1 + f2)`.
    Dmul,
    /// `A sum_i f_i`.
    Legs,
    /// `A f0 gamma(r)`: the oracle-5 gain is a term of the closing.
    Gain,
    /// RMSNorm VJP: `A (m1 f0 f1 - m2 f2 f3)` with `u`, `g`, `u^3 dot`, `x`.
    Rms,
    /// `A f0 f1 f2 f3` with `f0 = f1 = f2 = u`: the row coefficient `u^3 dot`
    /// (each `u` masked alone keeps a masked round at degree 6).
    Cube,
    /// Softmax VJP: `A f0 (f1 - f2)` with `P`, `gp`, the row dot.
    PDiff,
    /// RoPE VJP: `R(r) f0`, `R` the transposed rotation of the public tables.
    Rope,
}

impl Kern {
    pub fn base(self) -> usize {
        match self {
            Kern::Lin | Kern::Legs | Kern::Matmul | Kern::Rope => 2,
            Kern::Prod | Kern::Dmul | Kern::Gain | Kern::Rms | Kern::PDiff => 3,
            Kern::Cube => 5,
        }
    }
}

/// Scalar multiplier applied to a unit's kernel (`phi`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitScale {
    /// `1`.
    One,
    /// Cross-entropy mantissa multiplier (`ce_scale.multiplier()`).
    Ce,
    /// `2^{-final_rf_frac}` (`final_drms_term1`).
    Pow2NegFinalRf,
    /// `-2^{-final_rf_frac} * 2^{-n_model}` (`final_drms_term2`).
    NegInvDPow2NegFinalRf,
    /// `m1 = 2^{-k_v}`, `m2 = 2^{-3 k_v - n_model}` of `rowscale_vec_v`.
    RfLayer(u32),
    /// The score scale `2^{-floor(n_head_dim / 2)}`.
    CScale,
    /// `2^{log_seq}`: the averaged key coordinates of a row dot.
    Pow2Ls,
}

/// Which coordinates of the unit's base point of `n` coordinates the rounds
/// sum: all (`n = k`), the low `k` or the high `k`; the others are held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    Full,
    Low(u32),
    High(u32),
}

/// 1 piece of a final's point: base coordinates `lo..hi` or the round point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seg {
    B(u32, u32),
    R,
}

/// A split pad of the head: 1 oracle-6 group read by 2 claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pad {
    /// `ce_denom` into `ce_softmax_div`.
    Denom,
    /// The 2 terms of the final RMSNorm backward.
    Term,
    /// `bwd_gain_final` into `unembed_t`.
    Gain,
    /// The CE gradient `probs - tgt`.
    Diff,
}

/// How a unit's start claim is formed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Start {
    /// The sum of the masked inputs.
    Inputs(Vec<Fk>),
    /// A fresh point of `log` variables at claim 0.
    Fresh(u32),
    /// `half` coordinates at `1/2`, then a fresh point of `log`, at claim 0.
    FreshAvg { half: u32, log: u32 },
    /// The wire scalar `head_direct[wire]` = true + pad; the point of `at`.
    SplitIn { wire: usize, pad: Pad, at: Fk },
    /// A fresh point of `log` variables at `head_direct[wire]` = true + pad.
    SplitFresh { wire: usize, pad: Pad, log: u32 },
    /// The point of unit `of`, at `-head_direct[wire]` (its twin's pad, read `-1`).
    SplitTwin { wire: usize, pad: Pad, of: String },
}

/// A forward operand of a layer, committed in layer oracle 1 as [`BwdCol::View`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum View {
    X,
    XMid,
    HOp,
    Up,
    P(u32),
    Oh(u32),
    Q(u32),
    K(u32),
    V(u32),
}

impl View {
    /// All 18 forward-operand view columns of 1 Llama Nano 8M layer (`n_q = 4, n_kv = 1`).
    pub const ALL_NANO: [View; 18] = [
        View::X,
        View::XMid,
        View::HOp,
        View::Up,
        View::P(0),
        View::P(1),
        View::P(2),
        View::P(3),
        View::Oh(0),
        View::Oh(1),
        View::Oh(2),
        View::Oh(3),
        View::Q(0),
        View::Q(1),
        View::Q(2),
        View::Q(3),
        View::K(0),
        View::V(0),
    ];

    /// Index `0..18` in [`Self::ALL_NANO`] (`None` for heads past Nano).
    pub fn index(self) -> Option<u8> {
        match self {
            View::X => Some(0),
            View::XMid => Some(1),
            View::HOp => Some(2),
            View::Up => Some(3),
            View::P(h) if h < 4 => Some(4 + h as u8),
            View::Oh(h) if h < 4 => Some(8 + h as u8),
            View::Q(h) if h < 4 => Some(12 + h as u8),
            View::K(0) => Some(16),
            View::V(0) => Some(17),
            _ => None,
        }
    }

    /// Variables of the view column for geometry `g`.
    pub fn log_size(self, g: &PeGeo) -> u32 {
        match self {
            View::X | View::XMid => g.log_seq() + g.n_model,
            View::HOp | View::Up => g.log_seq() + g.n_ff,
            View::P(_) => 2 * g.log_seq(),
            View::Oh(_) | View::Q(_) | View::K(_) | View::V(_) => g.log_seq() + g.n_head_dim,
        }
    }
}

/// A committed operand a final is opened on, or a unit shifted by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// An oracle-6 slot of the chained layout.
    O6(String),
    /// A backward column of the layer's oracle 1.
    Col(BwdCol),
    /// A forward operand of the layer, committed as [`BwdCol::View`].
    View(View),
    /// The one-hot MLE of the public token ids.
    OneHot,
}

/// 1 aux or port unit of the contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct USpec {
    pub fam: Fam,
    /// The aux name, or the port key `site.idx`.
    pub name: String,
    pub layer: Option<u32>,
    pub k: usize,
    pub kern: Kern,
    pub nf: usize,
    pub span: Span,
    pub start: Start,
    /// Each shift `T` adds `T(base point)` to the true sum.
    pub shifts: Vec<Target>,
    /// Each negative shift `T` subtracts `T(base point)` from the true sum.
    pub neg: Vec<Target>,
    /// The oracle-5 gain slot of a [`Kern::Gain`] unit.
    pub gamma: Option<String>,
    /// Scalar multiplier on the unit's kernel (`phi`).
    pub scale: UnitScale,
    /// Per atom: the pieces of its final's point (empty: the span rule).
    pub fpts: Vec<Vec<Seg>>,
    /// The anchor weighs row `S - 1` by 0 (`ce_grad`: that row has no target).
    pub row_mask: bool,
}

impl USpec {
    pub fn degs(&self) -> Vec<usize> {
        ds_degs(self.k, self.kern.base(), self.nf).0
    }

    pub fn key(&self, atom: usize) -> Fk {
        fk(self.fam, self.name.clone(), atom, self.layer)
    }

    /// Coordinates of the base point.
    pub fn n(&self) -> usize {
        match self.span {
            Span::Full => self.k,
            Span::Low(n) | Span::High(n) => n as usize,
        }
    }

    /// The point of final `atom` from the base point and the round point `r`.
    pub fn fpoint<T: Copy>(&self, atom: usize, base: &[T], r: &[T]) -> Vec<T> {
        if let Some(segs) = self.fpts.get(atom).filter(|s| !s.is_empty()) {
            return segs
                .iter()
                .flat_map(|s| match *s {
                    Seg::B(lo, hi) => base[lo as usize..hi as usize].to_vec(),
                    Seg::R => r.to_vec(),
                })
                .collect();
        }
        let (n, k) = (self.n(), self.k);
        match (self.kern, self.span) {
            (Kern::Matmul, Span::High(_)) if atom == 0 => [&base[n - k..], r].concat(),
            (_, Span::Full) => r.to_vec(),
            (_, Span::High(_)) => [&base[..n - k], r].concat(),
            (_, Span::Low(_)) => [r, &base[k..]].concat(),
        }
    }
}

/// The incoming claim of a raised weight DS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WIn {
    Final(Fk),
    /// `head_direct[wire]` = true + pad.
    Pad(usize, Pad),
}

/// 1 raised backward weight DS: its entry, its oracle-5 slot and sub-slot.
#[derive(Clone, Debug)]
pub struct WSpec {
    pub entry: WdsExecEntry,
    pub w_slot: String,
    pub sub: (u32, u32),
    pub input: WIn,
}

impl WSpec {
    pub fn key(&self) -> Fk {
        (Fam::Wds, wds_key(&self.entry))
    }
}

#[derive(Clone, Debug)]
pub enum Step {
    Unit(USpec),
    Wds(WSpec),
}

/// 1 head direct closing at `O_end` (`HEAD_DIRECT_LIN` order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadClaim {
    /// `kappa m_F - pad = A_F - head_direct[i]`.
    Bind { fin: Fk, pad: Pad },
    /// `T(p) + kappa m_F = A_F`.
    Open { fin: Fk, target: Target },
    /// `tgt(p) - kappa m_F + pad = a - A_F`, `a` the next index's scalar.
    DiffSplit { fin: Fk, pad: Pad },
    /// `ce_probs(p) + pad = head_direct[i]`, `p` the point of the diff final.
    ProbsSplit { pad: Pad, at: Fk },
}

impl HeadClaim {
    pub fn fin(&self) -> Option<&Fk> {
        match self {
            HeadClaim::Bind { fin, .. } | HeadClaim::Open { fin, .. } | HeadClaim::DiffSplit { fin, .. } => Some(fin),
            HeadClaim::ProbsSplit { .. } => None,
        }
    }
}

/// The `head_direct` indices that carry a free masked scalar; every other
/// index must equal the value of its final.
pub const HEAD_FREE: [usize; 4] = [0, 9, 11, 14];

/// The oracle a receiver reads its home on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Orc {
    O6,
    Layer(u32),
}

/// The 1 receiver of a final.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rx {
    Unit(Fam, String, Option<u32>),
    Wds(FinalKey),
    Open(Target, Option<u32>),
    Head(usize),
}

impl Rx {
    pub fn oracle(&self) -> Orc {
        match self {
            Rx::Open(Target::O6(_), _) => Orc::O6,
            Rx::Unit(Fam::Port, _, Some(l)) | Rx::Open(_, Some(l)) => Orc::Layer(*l),
            _ => Orc::O6,
        }
    }
}

/// The verification plan of 1 chained section after the D-s units.
#[derive(Clone, Debug)]
pub struct Graph {
    pub head: Vec<Step>,
    pub bridges: Vec<Step>,
    /// Layers `L-1 .. 0`: their steps, then their direct opens.
    pub layers: Vec<(u32, Vec<Step>, Vec<(Fk, Target)>)>,
    pub head_claims: Vec<HeadClaim>,
    rx: BTreeMap<Fk, Rx>,
}

/// The D-s name of `slot` head `h` of `n` (as `DsSpec::name`).
pub fn ds_name(slot: &str, h: u32, n: u32) -> String {
    if n > 1 {
        format!("{slot}.h{h}")
    } else {
        slot.to_string()
    }
}

fn find(wds: &[WdsExecEntry], site: &str, layer: Option<u32>, head: u32) -> Result<WdsExecEntry, String> {
    wds.iter()
        .find(|e| (e.site, e.layer, e.head) == (site, layer, head))
        .copied()
        .ok_or_else(|| format!("{NAME_GRAPH}: no raised entry {site} {layer:?} {head}"))
}

impl Graph {
    pub fn new(g: &PeGeo, gains: bool) -> Result<Graph, String> {
        if !gains || !g.nano {
            return Err(NAME_GRAPH_GAINS.into());
        }
        let (ls, nm, nv) = (g.log_seq(), g.n_model, g.n_vocab);
        let (nq, nkv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
        let grp = nq / nkv;
        let top = 2 * g.layers;
        let exec = schedule_ks_m1_exec_dims(&sched_dims_of(g))?;
        let wds = wds_bwd_verify_order(&exec);
        let o6 = |s: &str| Target::O6(s.to_string());
        let unit = |fam: Fam, name: String, layer: Option<u32>, k: u32, kern: Kern, nf: usize, span: Span, start: Start| USpec {
            fam,
            name,
            layer,
            k: k as usize,
            kern,
            nf,
            span,
            start,
            shifts: Vec::new(),
            neg: Vec::new(),
            gamma: None,
            scale: UnitScale::One,
            fpts: Vec::new(),
            row_mask: false,
        };
        let ds = |name: String, atom: usize, layer: Option<u32>| fk(Fam::Ds, name, atom, layer);
        let ax = |name: &str, atom: usize, layer: Option<u32>| fk(Fam::Aux, name, atom, layer);
        let dd_top = format!("drms_dot_{top}");
        let rowscale = format!("rowscale_vec_{top}");

        let mut ce_grad = unit(Fam::Aux, "ce_grad".into(), None, ls, Kern::Lin, 1, Span::High(ls + nv), Start::Fresh(ls + nv));
        ce_grad.shifts.push(o6("dlogits"));
        ce_grad.scale = UnitScale::Ce;
        ce_grad.row_mask = true;
        let csd = unit(Fam::Aux, "ce_softmax_div".into(), None, ls + nv, Kern::Prod, 2, Span::Full, Start::SplitIn { wire: 0, pad: Pad::Denom, at: ds("ce_denom".into(), 0, None) });
        let mut t1 = unit(Fam::Aux, "final_drms_term1".into(), None, ls, Kern::Prod, 2, Span::High(ls + nm), Start::SplitFresh { wire: 14, pad: Pad::Term, log: ls + nm });
        t1.scale = UnitScale::Pow2NegFinalRf;
        let mut t2 = unit(Fam::Aux, "final_drms_term2".into(), None, ls, Kern::Prod, 2, Span::High(ls + nm), Start::SplitTwin { wire: 14, pad: Pad::Term, of: "final_drms_term1".into() });
        t2.shifts.push(Target::O6(format!("grad_x_{}", g.layers)));
        t2.scale = UnitScale::NegInvDPow2NegFinalRf;
        let c3 = unit(Fam::Aux, "final_drms_c3_dot".into(), None, ls, Kern::Prod, 2, Span::Full, Start::Inputs(vec![ax("final_drms_term2", 0, None)]));
        let hb_in = vec![ds(dd_top.clone(), 0, None), ds("g_final_norm".into(), 0, None), ax("final_drms_term1", 1, None)];
        let hbdf = unit(Fam::Aux, "head_batch_dnorm_final".into(), None, ls + nm, Kern::Lin, 1, Span::Full, Start::Inputs(hb_in));
        let mut fgf = unit(Fam::Aux, "fwd_gain_final".into(), None, nm, Kern::Gain, 1, Span::Low(ls + nm), Start::Fresh(ls + nm));
        fgf.shifts.push(o6("normed_final"));
        fgf.gamma = Some("final_norm".into());
        let mut bgf = unit(Fam::Aux, "bwd_gain_final".into(), None, nm, Kern::Gain, 1, Span::Low(ls + nm), Start::Inputs(vec![ax("head_batch_dnorm_final", 0, None)]));
        bgf.gamma = Some("final_norm".into());
        let unembed_t = WSpec { entry: find(&wds, "unembed_t", None, 0)?, w_slot: "unembedding".into(), sub: (0, 1), input: WIn::Pad(9, Pad::Gain) };
        let head: Vec<Step> = [ce_grad, csd, t1, t2, c3, hbdf, fgf, bgf].into_iter().map(Step::Unit).chain([Step::Wds(unembed_t)]).collect();

        let mut bridges = Vec::new();
        for l in (0..g.layers).rev() {
            let mut r = unit(Fam::Aux, format!("eval_bridge_read_{l}"), Some(l), ls + nm, Kern::Lin, 1, Span::Full, Start::Fresh(ls + nm));
            r.shifts.push(Target::O6(format!("grad_x_{}", l + 1)));
            bridges.push(Step::Unit(r));
            if l >= 1 {
                let mut w = unit(Fam::Aux, format!("eval_bridge_write_{l}"), Some(l), ls + nm, Kern::Lin, 1, Span::Full, Start::Fresh(ls + nm));
                w.shifts.push(Target::O6(format!("grad_x_{l}")));
                bridges.push(Step::Unit(w));
            }
        }

        let mut layers = Vec::new();
        for l in (0..g.layers).rev() {
            let at = Some(l);
            let p = |site: &str, idx: u32, atom: usize| fk(Fam::Port, format!("{site}.{idx}"), atom, at);
            let d = |name: String, atom: usize| fk(Fam::Ds, name, atom, at);
            let a = |name: String, atom: usize| fk(Fam::Aux, name, atom, at);
            let w = |site: &str, head: u32| fk(Fam::Wds, format!("{site}.{head}"), 0, at);
            let pu = |site: &str, idx: u32, k: u32, kern: Kern, nf: u32, start: Start| {
                unit(Fam::Port, format!("{site}.{idx}"), at, k, kern, nf as usize, Span::Full, start)
            };
            let port = |site: &str, idx: u32, k: u32, kern: Kern, nf: u32, ins: Vec<Fk>| Step::Unit(pu(site, idx, k, kern, nf, Start::Inputs(ins)));
            let mat = |site: &str, idx: u32, k: u32, n: u32, input: Fk| {
                unit(Fam::Port, format!("{site}.{idx}"), at, k, Kern::Matmul, 2, Span::High(n), Start::Inputs(vec![input]))
            };
            let gain = |name: String, input: Fk, slot: String| {
                let mut u = unit(Fam::Aux, name, at, nm, Kern::Gain, 1, Span::Low(ls + nm), Start::Inputs(vec![input]));
                u.gamma = Some(slot);
                Step::Unit(u)
            };
            let raised = |site: &str, head: u32, slot: String, sub: (u32, u32), input: Fk| -> Result<Step, String> {
                Ok(Step::Wds(WSpec { entry: find(&wds, site, at, head)?, w_slot: slot, sub, input: WIn::Final(input) }))
            };
            let (vm, va) = (2 * l + 1, 2 * l);
            let (dd_mlp, dd_attn) = (format!("drms_dot_{vm}"), format!("drms_dot_{va}"));
            let (rs_mlp, rs_attn) = (format!("rowscale_vec_{vm}"), format!("rowscale_vec_{va}"));
            let gq = |h: u32| ds_name(&format!("g_wq_{l}"), h, nq);
            let go = |h: u32| ds_name(&format!("g_wo_{l}"), h, nq);
            let gk = |j: u32| ds_name(&format!("g_wk_{l}"), j, nkv);
            let gv = |j: u32| ds_name(&format!("g_wv_{l}"), j, nkv);
            let mut s = Vec::new();
            let mut opens = Vec::new();
            let col = |c: BwdCol| Target::Col(c);
            let view = |x: View| Target::View(x);
            let (nd, lh) = (g.n_head_dim, ls + g.n_head_dim);

            // gattn - gout = 2^-k u gn - 2^-(3k+nm) (u^3 dot) xc
            let mut drms_mlp = pu("drms_mlp", 0, ls + nm, Kern::Rms, 4, Start::Fresh(ls + nm));
            drms_mlp.shifts.push(col(BwdCol::BwdGradAttn));
            drms_mlp.neg.push(col(BwdCol::BwdGradOut));
            drms_mlp.scale = UnitScale::RfLayer(vm);
            s.push(Step::Unit(drms_mlp));
            s.push(port("c3_mlp", 0, ls, Kern::Cube, 4, vec![p("drms_mlp", 0, 2)]));
            s.push(port("batch_gn_mlp", 0, ls + nm, Kern::Lin, 1, vec![d(dd_mlp.clone(), 0), p("drms_mlp", 0, 1)]));
            s.push(gain(format!("bwd_gain_mlp_{l}"), p("batch_gn_mlp", 0, 0), format!("mlp_norm_{l}")));
            s.push(port("split_gate_up", 0, ls + nm, Kern::Legs, 2, vec![a(format!("bwd_gain_mlp_{l}"), 0), d(format!("g_mlp_norm_{l}"), 0)]));
            s.push(raised("gate_t", 0, format!("gate_{l}"), (0, 1), p("split_gate_up", 0, 0))?);
            s.push(raised("up_t", 0, format!("up_{l}"), (0, 1), p("split_gate_up", 0, 1))?);
            s.push(port("batch_grad_gate", 0, ls + g.n_ff, Kern::Lin, 1, vec![w("gate_t", 0), d(format!("g_gate_{l}"), 1)]));
            s.push(port("batch_grad_up", 0, ls + g.n_ff, Kern::Lin, 1, vec![w("up_t", 0), d(format!("g_up_{l}"), 1)]));
            s.push(port("dsilu", 0, ls + g.n_ff, Kern::Prod, 2, vec![p("batch_grad_gate", 0, 0)]));
            s.push(port("dmul", 0, ls + g.n_ff, Kern::Dmul, 3, vec![p("dsilu", 0, 0), p("batch_grad_up", 0, 0)]));
            s.push(raised("down_t", 0, format!("down_{l}"), (0, 1), p("dmul", 0, 0))?);
            s.push(port("batch_grad_out", 0, ls + nm, Kern::Lin, 1, vec![w("down_t", 0), d(format!("g_down_{l}"), 1)]));
            s.push(port("batch_normed", 0, ls + nm, Kern::Lin, 1, vec![d(format!("g_gate_{l}"), 0), d(format!("g_up_{l}"), 0)]));
            s.push(gain(format!("fwd_gain_mlp_{l}"), p("batch_normed", 0, 0), format!("mlp_norm_{l}")));
            opens.extend([
                (p("drms_mlp", 0, 0), Target::O6(rs_mlp.clone())),
                (p("drms_mlp", 0, 3), view(View::XMid)),
                (p("c3_mlp", 0, 0), Target::O6(rs_mlp.clone())),
                (p("c3_mlp", 0, 1), Target::O6(rs_mlp.clone())),
                (p("c3_mlp", 0, 2), Target::O6(rs_mlp)),
                (p("c3_mlp", 0, 3), Target::O6(dd_mlp.clone())),
                (p("dsilu", 0, 1), col(BwdCol::BwdDsiluPrime)),
                (p("dmul", 0, 1), col(BwdCol::BwdSilu)),
                (p("dmul", 0, 2), view(View::Up)),
                (p("batch_grad_out", 0, 0), col(BwdCol::BwdGradOut)),
                (a(format!("fwd_gain_mlp_{l}"), 0), col(BwdCol::BwdNormedPre)),
                (d(format!("g_mlp_norm_{l}"), 1), col(BwdCol::BwdNormedPre)),
                (d(dd_mlp.clone(), 1), view(View::XMid)),
                (d(format!("g_down_{l}"), 0), view(View::HOp)),
                (a(format!("eval_bridge_read_{l}"), 0), col(BwdCol::BwdGradOut)),
            ]);

            // grad_x_l - gattn = 2^-k u gn1 - 2^-(3k+nm) (u^3 dot) x
            let mut drms_attn = if l >= 1 {
                pu("drms_attn", 0, ls + nm, Kern::Rms, 4, Start::Inputs(vec![a(format!("eval_bridge_write_{l}"), 0)]))
            } else {
                let mut u = pu("drms_attn", 0, ls + nm, Kern::Rms, 4, Start::Fresh(ls + nm));
                u.shifts.push(col(BwdCol::BwdGradX0));
                u
            };
            drms_attn.neg.push(col(BwdCol::BwdGradAttn));
            drms_attn.scale = UnitScale::RfLayer(va);
            s.push(Step::Unit(drms_attn));
            s.push(port("c3_attn", 0, ls, Kern::Cube, 4, vec![p("drms_attn", 0, 2)]));
            s.push(port("batch_gn_attn", 0, ls + nm, Kern::Lin, 1, vec![d(dd_attn.clone(), 0), p("drms_attn", 0, 1)]));
            s.push(gain(format!("bwd_gain_attn_{l}"), p("batch_gn_attn", 0, 0), format!("attn_norm_{l}")));
            s.push(port("split_qkv", 0, ls + nm, Kern::Legs, nq + 2 * nkv, vec![a(format!("bwd_gain_attn_{l}"), 0), d(format!("g_attn_norm_{l}"), 0)]));
            for h in 0..nq {
                s.push(raised("wq_t", h, format!("wq_{l}"), (h, nq), p("split_qkv", 0, h as usize))?);
            }
            for j in 0..nkv {
                s.push(raised("wk_t", j, format!("wk_{l}"), (j, nkv), p("split_qkv", 0, (nq + j) as usize))?);
                s.push(raised("wv_t", j, format!("wv_{l}"), (j, nkv), p("split_qkv", 0, (nq + nkv + j) as usize))?);
            }
            for h in 0..nq {
                s.push(port("batch_q_pre", h, lh, Kern::Lin, 1, vec![w("wq_t", h), d(gq(h), 1)]));
            }
            for j in 0..nkv {
                s.push(port("batch_k_pre", j, lh, Kern::Lin, 1, vec![w("wk_t", j), d(gk(j), 1)]));
            }
            for j in 0..nkv {
                s.push(port("batch_v", j, lh, Kern::Lin, 1, vec![w("wv_t", j), d(gv(j), 1)]));
            }
            for h in 0..nq {
                s.push(port("rope_vjp_q", h, lh, Kern::Rope, 1, vec![p("batch_q_pre", h, 0)]));
            }
            for j in 0..nkv {
                s.push(port("rope_vjp_k", j, lh, Kern::Rope, 1, vec![p("batch_k_pre", j, 0)]));
            }
            // gqr = gsc K over the keys: base [d | q], gsc at [k | q], K at [d | k]
            for h in 0..nq {
                let mut u = mat("grad_scores_1", h, ls, lh, p("rope_vjp_q", h, 0));
                u.fpts = vec![vec![Seg::R, Seg::B(nd, lh)], vec![Seg::B(0, nd), Seg::R]];
                s.push(Step::Unit(u));
            }
            for j in 0..nkv {
                s.push(port("split_k_contrib", j, lh, Kern::Legs, grp, vec![p("rope_vjp_k", j, 0)]));
            }
            // gk_h = gsc^T Q over the queries: base [d | k]
            for h in 0..nq {
                s.push(Step::Unit(mat("grad_scores_2", h, ls, lh, p("split_k_contrib", h / grp, (h % grp) as usize))));
            }
            for h in 0..nq {
                s.push(port("batch_gsc", h, 2 * ls, Kern::Lin, 1, vec![p("grad_scores_1", h, 0), p("grad_scores_2", h, 0)]));
            }
            // gsc = c P (gp - dsm)
            for h in 0..nq {
                let mut u = pu("dsoftmax", h, 2 * ls, Kern::PDiff, 3, Start::Inputs(vec![p("batch_gsc", h, 0)]));
                u.scale = UnitScale::CScale;
                s.push(Step::Unit(u));
            }
            // dsm(q) = sum_k P gp at a fresh row point
            for h in 0..nq {
                let mut u = pu("dsm_dot", h, 2 * ls, Kern::Prod, 2, Start::FreshAvg { half: ls, log: ls });
                u.shifts.push(col(BwdCol::Dsm(h)));
                u.scale = UnitScale::Pow2Ls;
                s.push(Step::Unit(u));
            }
            for h in 0..nq {
                s.push(port("batch_gp", h, 2 * ls, Kern::Lin, 1, vec![p("dsoftmax", h, 1), p("dsm_dot", h, 1)]));
            }
            // gp = gavn V^T over the head dims: base [k | q], gavn at [d | q], V at [d | k]
            for h in 0..nq {
                let mut u = mat("grad_av_1", h, nd, 2 * ls, p("batch_gp", h, 0));
                u.fpts = vec![vec![Seg::R, Seg::B(ls, 2 * ls)], vec![Seg::R, Seg::B(0, ls)]];
                s.push(Step::Unit(u));
            }
            for j in 0..nkv {
                s.push(port("split_v_contrib", j, lh, Kern::Legs, grp, vec![p("batch_v", j, 0)]));
            }
            // gv_h = P^T gavn over the queries: base [d | k]
            for h in 0..nq {
                s.push(Step::Unit(mat("grad_av_2", h, ls, lh, p("split_v_contrib", h / grp, (h % grp) as usize))));
            }
            for h in 0..nq {
                s.push(port("batch_gavn", h, lh, Kern::Lin, 1, vec![p("grad_av_1", h, 0), p("grad_av_2", h, 1)]));
            }
            let group = |j: u32| j * grp..(j + 1) * grp;
            for j in 0..nkv {
                s.push(port("batch_k_join", j, lh, Kern::Lin, 1, group(j).map(|h| p("grad_scores_1", h, 1)).collect()));
            }
            for j in 0..nkv {
                s.push(port("batch_v_join", j, lh, Kern::Lin, 1, group(j).map(|h| p("grad_av_1", h, 1)).collect()));
            }
            let mut n1: Vec<Fk> = (0..nq).map(|h| d(gq(h), 0)).collect();
            for j in 0..nkv {
                n1.push(d(gk(j), 0));
                n1.push(d(gv(j), 0));
            }
            s.push(port("batch_n1", 0, ls + nm, Kern::Lin, 1, n1));
            s.push(gain(format!("fwd_gain_attn_{l}"), p("batch_n1", 0, 0), format!("attn_norm_{l}")));
            for h in 0..nq {
                s.push(raised("wo_t", h, format!("wo_{l}"), (h, nq), p("batch_gavn", h, 0))?);
            }
            let mut ga: Vec<Fk> = (0..nq).map(|h| w("wo_t", h)).collect();
            ga.extend((0..nq).map(|h| d(go(h), 1)));
            s.push(port("batch_grad_attn", 0, ls + nm, Kern::Lin, 1, ga));
            opens.push((p("drms_attn", 0, 0), Target::O6(rs_attn.clone())));
            opens.push((p("drms_attn", 0, 3), view(View::X)));
            for a in 0..3 {
                opens.push((p("c3_attn", 0, a), Target::O6(rs_attn.clone())));
            }
            opens.push((p("c3_attn", 0, 3), Target::O6(dd_attn.clone())));
            opens.push((d(dd_attn.clone(), 1), view(View::X)));
            for h in 0..nq {
                opens.push((p("grad_scores_2", h, 1), view(View::Q(h))));
                opens.push((p("dsoftmax", h, 0), view(View::P(h))));
                opens.push((p("dsoftmax", h, 2), col(BwdCol::Dsm(h))));
                opens.push((p("dsm_dot", h, 0), view(View::P(h))));
                opens.push((p("grad_av_2", h, 0), view(View::P(h))));
                opens.push((d(go(h), 0), view(View::Oh(h))));
            }
            for j in 0..nkv {
                opens.push((p("batch_k_join", j, 0), view(View::K(j))));
                opens.push((p("batch_v_join", j, 0), view(View::V(j))));
            }
            opens.push((p("batch_grad_attn", 0, 0), col(BwdCol::BwdGradAttn)));
            opens.push((a(format!("fwd_gain_attn_{l}"), 0), col(BwdCol::BwdN1Pre)));
            opens.push((d(format!("g_attn_norm_{l}"), 1), col(BwdCol::BwdN1Pre)));
            if l == 0 {
                opens.push((ds("g_embedding.scatter".into(), 1, Some(0)), col(BwdCol::BwdGradX0)));
            }
            layers.push((l, s, opens));
        }

        let open = |fin: Fk, t: Target| HeadClaim::Open { fin, target: t };
        let diff = ax("ce_grad", 0, None);
        let head_claims = vec![
            HeadClaim::Bind { fin: ds("ce_denom".into(), 0, None), pad: Pad::Denom },
            open(ds("tgt".into(), 0, None), Target::OneHot),
            open(ds(dd_top.clone(), 1, None), o6("normed_final")),
            open(ds("g_final_norm".into(), 1, None), o6("normed_final")),
            open(ds("g_embedding.scatter".into(), 0, None), Target::OneHot),
            open(ds("g_embedding.du".into(), 0, None), o6("dlogits")),
            open(ds("g_embedding.du".into(), 1, None), o6("normed_final")),
            open(fk(Fam::Wds, "unembed_t.0", 0, None), o6("dlogits")),
            open(ax("fwd_gain_final", 0, None), o6("normed_final")),
            HeadClaim::Bind { fin: ax("bwd_gain_final", 0, None), pad: Pad::Gain },
            HeadClaim::DiffSplit { fin: diff.clone(), pad: Pad::Diff },
            HeadClaim::ProbsSplit { pad: Pad::Diff, at: diff },
            open(ax("ce_softmax_div", 0, None), o6("ce_probs")),
            open(ax("ce_softmax_div", 1, None), o6("ce_denom")),
            open(ax("final_drms_term1", 0, None), Target::O6(rowscale.clone())),
            open(ax("final_drms_term2", 1, None), o6("normed_final")),
            open(ax("final_drms_c3_dot", 1, None), Target::O6(dd_top)),
            open(ax("final_drms_c3_dot", 0, None), Target::O6(rowscale)),
        ];
        let mut gr = Graph { head, bridges, layers, head_claims, rx: BTreeMap::new() };
        gr.rx = gr.receivers()?;
        Ok(gr)
    }

    fn steps(&self) -> impl Iterator<Item = &Step> {
        self.head.iter().chain(&self.bridges).chain(self.layers.iter().flat_map(|x| &x.1))
    }

    fn receivers(&self) -> Result<BTreeMap<Fk, Rx>, String> {
        let mut rx = BTreeMap::new();
        let mut put = |f: &Fk, r: Rx| match rx.insert(f.clone(), r) {
            None => Ok(()),
            Some(_) => Err(format!("{NAME_GRAPH}: {f:?} has 2 receivers")),
        };
        for s in self.steps() {
            match s {
                Step::Unit(u) => {
                    if let Start::Inputs(ins) = &u.start {
                        for f in ins {
                            put(f, Rx::Unit(u.fam, u.name.clone(), u.layer))?;
                        }
                    }
                }
                Step::Wds(w) => {
                    if let WIn::Final(f) = &w.input {
                        put(f, Rx::Wds(wds_key(&w.entry)))?;
                    }
                }
            }
        }
        for (l, _, opens) in &self.layers {
            for (f, t) in opens {
                put(f, Rx::Open(t.clone(), Some(*l)))?;
            }
        }
        for (i, c) in self.head_claims.iter().enumerate() {
            if let Some(f) = c.fin() {
                put(f, Rx::Head(i))?;
            }
        }
        Ok(rx)
    }

    /// The receiver of `f` (`None`: off the contract).
    pub fn rx(&self, f: &Fk) -> Option<&Rx> {
        self.rx.get(f)
    }

    /// The aux keys in verification order (the aux ledger's schedule).
    pub fn aux_order(&self) -> Vec<FinalKey> {
        self.steps()
            .filter_map(|s| match s {
                Step::Unit(u) if u.fam == Fam::Aux => Some((0..u.nf).map(|a| u.key(a).1).collect::<Vec<_>>()),
                _ => None,
            })
            .flatten()
            .collect()
    }

    /// The census of the contract: `(D-s, aux, port, raised)` finals, each
    /// produced once, received once, after its producer, every unit on its
    /// frozen schedule. Refused by name otherwise.
    pub fn check(&self, g: &PeGeo) -> Result<[usize; 4], String> {
        fn bad(w: String) -> Result<[usize; 4], String> {
            Err(format!("{NAME_GRAPH}: {w}"))
        }
        fn add(pos: &mut BTreeMap<Fk, usize>, n: &mut [usize; 4], f: Fk, at: usize) -> bool {
            n[f.0 as usize] += 1;
            pos.insert(f, at).is_none()
        }
        let mut pos: BTreeMap<Fk, usize> = BTreeMap::new();
        let mut n = [0usize; 4];
        for s in ds_schedule(g, true) {
            for (atom, layer) in s.final_layers().into_iter().enumerate() {
                if !add(&mut pos, &mut n, fk(Fam::Ds, s.name(), atom, layer), 0) {
                    return bad(format!("D-s {} twice", s.name()));
                }
            }
        }
        // step i sits at 2 (i + 1); the claims after a phase at the odd slot next
        let mut at = 0usize;
        let mut use_at: Vec<(Fk, usize)> = Vec::new();
        let mut aux_seen = Vec::new();
        for s in self.steps() {
            at += 2;
            match s {
                Step::Unit(u) => {
                    match &u.start {
                        Start::Inputs(v) => use_at.extend(v.iter().map(|f| (f.clone(), at))),
                        Start::SplitIn { at: f, .. } if !pos.contains_key(f) => return bad(format!("{} reads {f:?} before it", u.name)),
                        _ => {}
                    }
                    if u.fam == Fam::Aux {
                        aux_seen.push((u.name.clone(), u.layer, u.degs(), u.nf));
                    }
                    for a in 0..u.nf {
                        if !add(&mut pos, &mut n, u.key(a), at) {
                            return bad(format!("{} twice", u.name));
                        }
                    }
                }
                Step::Wds(w) => {
                    if let WIn::Final(f) = &w.input {
                        use_at.push((f.clone(), at));
                    }
                    if !add(&mut pos, &mut n, w.key(), at) {
                        return bad(format!("raised {:?} twice", w.key()));
                    }
                }
            }
            if let Step::Unit(u) = s {
                if u.k < 2 || u.nf == 0 || u.nf > u.k || u.k > u.n() {
                    return bad(format!("{} shape k {} nf {}", u.name, u.k, u.nf));
                }
                if u.kern == Kern::Matmul && !matches!(&u.start, Start::Inputs(v) if v.len() == 1) {
                    return bad(format!("{}: a matrix product takes 1 input", u.name));
                }
                let fresh = match u.start {
                    Start::Fresh(log) | Start::SplitFresh { log, .. } => Some(log),
                    Start::FreshAvg { half, log } => Some(half + log),
                    _ => None,
                };
                if fresh.is_some_and(|x| x as usize != u.n()) {
                    return bad(format!("{}: fresh point off the base", u.name));
                }
                if !u.fpts.is_empty() {
                    let mut held = vec![0u32; u.n()];
                    let ok = u.fpts.len() == u.nf
                        && u.fpts.iter().all(|segs| {
                            segs.iter().filter(|x| **x == Seg::R).count() == 1
                                && segs.iter().all(|x| match *x {
                                    Seg::B(lo, hi) if lo < hi && hi as usize <= u.n() => {
                                        (lo..hi).for_each(|i| held[i as usize] += 1);
                                        true
                                    }
                                    Seg::B(..) => false,
                                    Seg::R => true,
                                })
                        })
                        && held.iter().all(|&c| c == 1);
                    if !ok {
                        return bad(format!("{}: final points", u.name));
                    }
                }
            }
        }
        let head_at = 2 * self.head.len() + 1;
        for c in &self.head_claims {
            if let Some(f) = c.fin() {
                use_at.push((f.clone(), head_at));
            }
        }
        let mut layer_end = self.head.len() + self.bridges.len();
        for (_, steps, opens) in &self.layers {
            layer_end += steps.len();
            use_at.extend(opens.iter().map(|(f, _)| (f.clone(), 2 * layer_end + 1)));
        }
        let mut seen = BTreeSet::new();
        for (f, u) in &use_at {
            match pos.get(f) {
                None => return bad(format!("{f:?} received, never produced")),
                Some(&p) if p >= *u => return bad(format!("{f:?} received at {u}, produced at {p}")),
                _ => {}
            }
            if !seen.insert(f.clone()) {
                return bad(format!("{f:?} received twice"));
            }
        }
        if let Some(f) = pos.keys().find(|f| !seen.contains(*f)) {
            return bad(format!("{f:?} has no receiver"));
        }
        let want_aux: Vec<_> = aux_schedule(g, true).into_iter().map(|a| (a.name, a.layer, a.degs, a.finals)).collect();
        let mut got = aux_seen.clone();
        got.sort();
        let mut want = want_aux.clone();
        want.sort();
        if got != want {
            return bad("aux units off aux_schedule".into());
        }
        let (nq, nkv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
        let port = bwd_port_units(nq, nkv, CAUSAL_BLOCKS as u32)?;
        for (l, steps, opens) in &self.layers {
            if opens.iter().filter(|(_, t)| matches!(t, Target::O6(_))).count() != PORT_O6_OPENS {
                return bad(format!("layer {l}: oracle-6 opens off {PORT_O6_OPENS}"));
            }
            let mine: Vec<(String, usize)> = steps
                .iter()
                .filter_map(|s| match s {
                    Step::Unit(u) if u.fam == Fam::Port => Some((u.name.clone(), u.nf)),
                    _ => None,
                })
                .collect();
            let want: Vec<(String, usize)> = port.iter().map(|(s, i, f)| (format!("{s}.{i}"), *f as usize)).collect();
            if mine != want {
                return bad(format!("layer {l} port units off bwd_port_units"));
            }
        }
        let exec = schedule_ks_m1_exec_dims(&sched_dims_of(g))?;
        let order: Vec<FinalKey> = wds_bwd_verify_order(&exec).iter().map(wds_key).collect();
        let mine: Vec<FinalKey> = self
            .steps()
            .filter_map(|s| match s {
                Step::Wds(w) => Some(w.key().1),
                _ => None,
            })
            .collect();
        if mine != order {
            return bad("raised steps off wds_bwd_verify_order".into());
        }
        if self.head_claims.len() != head_direct(true).len() {
            return bad("head claims off HEAD_DIRECT_LIN".into());
        }
        Ok(n)
    }

    /// Rounds of the port units of 1 layer.
    pub fn layer_rounds(&self, l: u32) -> usize {
        self.layers
            .iter()
            .filter(|x| x.0 == l)
            .flat_map(|x| &x.1)
            .map(|s| match s {
                Step::Unit(u) if u.fam == Fam::Port => u.k,
                _ => 0,
            })
            .sum()
    }

    /// The port spec of `key` (`site.idx`) at layer `l`.
    pub fn port(&self, l: u32, key: &str) -> Option<&USpec> {
        self.layers.iter().filter(|x| x.0 == l).flat_map(|x| &x.1).find_map(|s| match s {
            Step::Unit(u) if u.fam == Fam::Port && u.name == key => Some(u),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skel::mask_slot::BWD_RB_ROUNDS_NANO;
    use crate::skel::v4v::bwd_layer::{bwd_port_finals, final_partition, layer_rs_budget_nano};

    #[test]
    fn nano_loss_consumers_read_the_committed_ce_slots() {
        let g = PeGeo::of_shape((1, 256, 8)).unwrap();
        let graph = Graph::new(&g, true).unwrap();
        let gradient = fk(Fam::Aux, "ce_grad", 0, None);
        assert!(graph.head_claims.contains(&HeadClaim::DiffSplit { fin: gradient.clone(), pad: Pad::Diff }));
        assert!(graph.head_claims.contains(&HeadClaim::ProbsSplit { at: gradient, pad: Pad::Diff }));
        for (atom, name) in ["ce_probs", "ce_denom"].into_iter().enumerate() {
            assert!(graph.head_claims.contains(&HeadClaim::Open {
                fin: fk(Fam::Aux, "ce_softmax_div", atom, None),
                target: Target::O6(name.into()),
            }));
        }
    }

    /// Author: Deepak Buddha. The contract at `L = 8` and `L = 2`: every
    /// final has 1 receiver after its producer (1,390 at Nano), the units
    /// follow the frozen schedules, a layer's port rounds fit the R-B frames,
    /// and its homes fit R-S; a 2nd receiver, an orphan, a reversed edge, a
    /// 2-input matrix product and a bad final point are refused by name.
    #[test]
    fn every_final_has_one_receiver_after_its_producer() {
        let mut tested = 0;
        for layers in [8u32, 2] {
            let g = PeGeo::of_shape((1, 256, layers)).unwrap();
            let gr = Graph::new(&g, true).unwrap();
            let n = gr.check(&g).unwrap_or_else(|e| panic!("{e}"));
            let port = bwd_port_finals(4, 1, 4).unwrap() as usize;
            assert_eq!(port, 122);
            assert_eq!(n, [282 - 34 * (8 - layers as usize), 59 - 6 * (8 - layers as usize), port * layers as usize, 13 * layers as usize + 1]);
            if layers == 8 {
                assert_eq!(n.iter().sum::<usize>(), 1_422);
            }
            for l in 0..layers {
                assert_eq!(gr.layer_rounds(l), 890);
                assert!(gr.layer_rounds(l) as u64 <= BWD_RB_ROUNDS_NANO, "{}", gr.layer_rounds(l));
                let homes = gr.rx.iter().filter(|(_, r)| r.oracle() == Orc::Layer(l)).count();
                let budget = final_partition(&g, true, l, 4, 1, 4).unwrap().iter().sum::<usize>();
                assert!(homes <= budget && budget as u32 <= layer_rs_budget_nano(), "{homes} of {budget}");
                let o6_opens = gr.layers.iter().filter(|x| x.0 == l).flat_map(|x| &x.2).filter(|(_, t)| matches!(t, Target::O6(_))).count();
                assert_eq!(o6_opens, PORT_O6_OPENS);
            }
            let o6 = gr.rx.values().filter(|r| r.oracle() == Orc::O6).count();
            assert!(o6 + 5 <= crate::skel::mask_slot::NANO_BWD_SCAL_GROUPS as usize, "{o6}");
            tested += 1;
        }
        assert_eq!(tested, 2);
        let g8 = PeGeo::of_shape((1, 256, 8)).unwrap();
        let gr8 = Graph::new(&g8, true).unwrap();
        let all = gr8.head.iter().chain(&gr8.bridges).chain(gr8.layers.iter().flat_map(|x| x.1.iter()));
        let masked: Vec<&USpec> = all
            .filter_map(|s| match s {
                Step::Unit(u) if u.row_mask => Some(u),
                _ => None,
            })
            .collect();
        assert_eq!(masked.len(), 1, "only ce_grad weighs row S - 1 by 0");
        assert!(masked[0].name == "ce_grad" && masked[0].kern == Kern::Lin && masked[0].k == g8.log_seq() as usize);
        assert_eq!(Graph::new(&PeGeo::of_shape((1, 256, 8)).unwrap(), false).unwrap_err(), NAME_GRAPH_GAINS);

        let g = PeGeo::of_shape((1, 256, 2)).unwrap();
        let base = Graph::new(&g, true).unwrap();
        let mut twice = base.clone();
        if let Step::Unit(u) = &mut twice.layers[0].1[0] {
            u.start = Start::Inputs(vec![fk(Fam::Ds, "drms_dot_3", 0, Some(1)), fk(Fam::Ds, "drms_dot_3", 0, Some(1))]);
        }
        assert!(twice.receivers().unwrap_err().contains("2 receivers"));
        let mut orphan = base.clone();
        orphan.layers[0].2.pop();
        orphan.rx = orphan.receivers().unwrap();
        assert!(orphan.check(&g).unwrap_err().contains("no receiver"));
        let mut early = base.clone();
        early.head.swap(3, 4);
        assert!(early.check(&g).unwrap_err().contains("received at"), "term2 after c3_dot");
        let gs1 = base.layers[0].1.iter().position(|s| matches!(s, Step::Unit(u) if u.name == "grad_scores_1.0")).unwrap();
        let mut two = base.clone();
        if let Step::Unit(u) = &mut two.layers[0].1[gs1] {
            if let Start::Inputs(v) = &mut u.start {
                v.push(fk(Fam::Ds, "drms_dot_3", 0, Some(1)));
            }
        }
        two.rx = BTreeMap::new();
        assert!(two.check(&g).unwrap_err().contains("takes 1 input"));
        let mut pts = base.clone();
        if let Step::Unit(u) = &mut pts.layers[0].1[gs1] {
            u.fpts[1] = vec![Seg::B(0, 5), Seg::R];
        }
        assert!(pts.check(&g).unwrap_err().contains("final points"));
        let gs1u = match &base.layers[0].1[gs1] {
            Step::Unit(u) => u.clone(),
            _ => unreachable!(),
        };
        let (b, r): (Vec<u32>, Vec<u32>) = ((100..114).collect(), (0..8).collect());
        assert_eq!(gs1u.fpoint(0, &b, &r), [r.clone(), (106..114).collect()].concat(), "gsc at [k | q]");
        assert_eq!(gs1u.fpoint(1, &b, &r), [(100..106).collect::<Vec<u32>>(), r].concat(), "K at [d | k]");
    }
}
