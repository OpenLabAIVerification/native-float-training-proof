//! Stage B.2 Phase 0 contracts 6 and 7 (author: Deepak Buddha): the take-once
//! finals ledgers, the auxiliary backward run's schedule (`AuxBwdRun`), the
//! head direct closings, the chained `O_end` count, and the per-layer
//! backward contract: the layer oracle-1 backward columns and their census,
//! the verifier's own builder of the backward port list, the layer mask
//! frames at `BWD_RB_BASE` and `BWD_RS_BASE_GROUP`, and the per-layer final
//! partition. Written from the Stage B.2 spec, not from the prover.

use std::collections::BTreeMap;

use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::fasr_next::cast_exact::{c2p_pack, ColSlot, CommitId};
use crate::skel::mask_slot::{bwd_rb_frame, bwd_rs_cell, BWD_RS_GROUPS_NANO, ROUND_FRAME};
use crate::skel::msc_prove::{block_cells, check_degrees, schedule_ks_m1_exec_dims, WdsExecEntry};

pub const NAME_LEDGER_OWE: &str = "finals ledger: owed out of schedule";
pub const NAME_LEDGER_TAKE: &str = "finals ledger: taken twice or never owed";
pub const NAME_LEDGER_LEFT: &str = "finals ledger: a final left untaken";
pub const NAME_LAYER_CENSUS: &str = "layer oracle 1: backward columns over the data ceiling";
pub const NAME_LAYER_FRAMES: &str = "layer mask frames";
pub const NAME_LAYER_PARTITION: &str = "layer final partition";
pub const NAME_PORT_HEADS: &str = "backward port list: head shape";

// ---- the take-once ledger

/// 1 owed final: the unit, its atom and its layer (`None`: the head).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FinalKey {
    pub unit: String,
    pub atom: usize,
    pub layer: Option<u32>,
}

impl FinalKey {
    pub fn new(unit: impl Into<String>, atom: usize, layer: Option<u32>) -> Self {
        FinalKey { unit: unit.into(), atom, layer }
    }
}

/// Finals owed in schedule order, each taken exactly once by its receiver.
#[derive(Clone, Debug)]
pub struct TakeLedger<F> {
    name: &'static str,
    want: Vec<FinalKey>,
    index: BTreeMap<FinalKey, usize>,
    owed: Vec<Option<F>>,
    taken: Vec<bool>,
    next: usize,
}

impl<F: Clone> TakeLedger<F> {
    /// Refused by name: a key listed twice.
    pub fn new(name: &'static str, want: Vec<FinalKey>) -> Result<Self, String> {
        let mut index = BTreeMap::new();
        for (i, k) in want.iter().enumerate() {
            if index.insert(k.clone(), i).is_some() {
                return Err(format!("{name}: {NAME_LEDGER_OWE}: {k:?} listed twice"));
            }
        }
        let n = want.len();
        Ok(TakeLedger { name, want, index, owed: vec![None; n], taken: vec![false; n], next: 0 })
    }

    /// The next scheduled final; any other key is refused.
    pub fn owe(&mut self, key: &FinalKey, f: F) -> Result<(), String> {
        if self.want.get(self.next) != Some(key) {
            return Err(format!("{}: {NAME_LEDGER_OWE}: {key:?} at {}", self.name, self.next));
        }
        self.owed[self.next] = Some(f);
        self.next += 1;
        Ok(())
    }

    /// Once per owed final.
    pub fn take(&mut self, key: &FinalKey) -> Result<F, String> {
        let i = *self.index.get(key).ok_or_else(|| format!("{}: {NAME_LEDGER_TAKE}: {key:?}", self.name))?;
        let f = self.owed[i].clone().ok_or_else(|| format!("{}: {NAME_LEDGER_TAKE}: {key:?} not owed yet", self.name))?;
        if std::mem::replace(&mut self.taken[i], true) {
            return Err(format!("{}: {NAME_LEDGER_TAKE}: {key:?}", self.name));
        }
        Ok(f)
    }

    /// Every final of `layer` was owed and taken.
    pub fn finish_layer(&self, layer: Option<u32>) -> Result<(), String> {
        let left: Vec<&FinalKey> = (0..self.want.len()).filter(|&i| self.want[i].layer == layer && !(self.owed[i].is_some() && self.taken[i])).map(|i| &self.want[i]).collect();
        match left.first() {
            None => Ok(()),
            Some(k) => Err(format!("{}: {NAME_LEDGER_LEFT}: {} at layer {layer:?}, first {k:?}", self.name, left.len())),
        }
    }

    /// Every final of the proof was owed and taken.
    pub fn finish(&self) -> Result<(), String> {
        let left = self.want.len() - self.taken();
        if self.next != self.want.len() || left != 0 {
            return Err(format!("{}: {NAME_LEDGER_LEFT}: owed {}/{}, taken {}", self.name, self.next, self.want.len(), self.taken()));
        }
        Ok(())
    }

    /// The owed finals not taken yet, in schedule order.
    pub fn left_keys(&self) -> Vec<FinalKey> {
        (0..self.want.len()).filter(|&i| self.owed[i].is_some() && !self.taken[i]).map(|i| self.want[i].clone()).collect()
    }

    pub fn want(&self) -> usize {
        self.want.len()
    }

    pub fn taken(&self) -> usize {
        (0..self.want.len()).filter(|&i| self.taken[i] && self.owed[i].is_some()).count()
    }
}

/// The ledger key of a backward weight DS: `site.head`, atom 0.
pub fn wds_key(e: &WdsExecEntry) -> FinalKey {
    FinalKey::new(format!("{}.{}", e.site, e.head), 0, e.layer)
}

/// The keys of the 105 raised finals at Nano, in execution order.
pub fn wds_bwd_keys(exec: &[WdsExecEntry]) -> Vec<FinalKey> {
    exec.iter().filter(|e| e.is_bwd).map(wds_key).collect()
}

/// The backward entries in the chained verifier's order: `unembed_t`, then
/// per layer `L-1 .. 0` the MLP (`gate_t`, `up_t`, `down_t`), then the
/// attention (`wq_t(h)`, `wk_t(g)` and `wv_t(g)`, `wo_t(h)`), as the
/// receivers consume their inputs.
pub fn wds_bwd_verify_order(exec: &[WdsExecEntry]) -> Vec<WdsExecEntry> {
    let rank = |e: &WdsExecEntry| {
        let site = match e.site {
            "gate_t" => 0,
            "up_t" => 1,
            "down_t" => 2,
            "wq_t" => 3,
            "wk_t" | "wv_t" => 4,
            _ => 5,
        };
        let kv = u32::from(e.site == "wv_t");
        (e.layer.map_or(0, |l| u64::from(u32::MAX - l) + 1), site, if site == 4 { 2 * e.head + kv } else { e.head })
    };
    let mut v: Vec<WdsExecEntry> = exec.iter().filter(|e| e.is_bwd).copied().collect();
    v.sort_by_key(rank);
    v
}

// ---- AuxBwdRun (P1-4)

/// The family of an auxiliary backward unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxFamily {
    HeadAux,
    GainMul,
    EvalBridge,
}

/// 1 auxiliary backward unit: its round degrees and its finals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxSpec {
    pub family: AuxFamily,
    pub name: String,
    pub layer: Option<u32>,
    pub degs: Vec<usize>,
    pub finals: usize,
}

fn degs_of(k: usize, base: usize, raised: &[usize]) -> Vec<usize> {
    let mut v = vec![base; k];
    for (i, &d) in raised.iter().enumerate() {
        v[k - raised.len() + i] = d;
    }
    v
}

/// The frozen emission order (spec 5.1, Patch 1B): the 6 head units, the 34
/// gain multiplications (17 forward, 17 backward; none without gains), then
/// the 15 bridges (read `l = L-1 .. 0`, write `l = L-1 .. 1`, as the reverse
/// pass).
pub fn aux_schedule(g: &PeGeo, gains: bool) -> Vec<AuxSpec> {
    let (ls, nm, nv) = (g.log_seq() as usize, g.n_model as usize, g.n_vocab as usize);
    let mut v = Vec::new();
    let mut put = |family, name: String, layer, degs: Vec<usize>, finals| v.push(AuxSpec { family, name, layer, degs, finals });
    use AuxFamily::*;
    put(HeadAux, "ce_grad".into(), None, degs_of(ls, 2, &[3]), 1);
    put(HeadAux, "ce_softmax_div".into(), None, degs_of(ls + nv, 3, &[4, 4]), 2);
    for n in ["final_drms_term1", "final_drms_term2", "final_drms_c3_dot"] {
        put(HeadAux, n.into(), None, degs_of(ls, 3, &[4, 4]), 2);
    }
    put(HeadAux, "head_batch_dnorm_final".into(), None, degs_of(ls + nm, 2, &[3]), 1);
    if gains {
        for dir in ["fwd", "bwd"] {
            put(GainMul, format!("{dir}_gain_final"), None, degs_of(nm, 3, &[4]), 1);
            for l in (0..g.layers).rev() {
                for n in ["mlp", "attn"] {
                    put(GainMul, format!("{dir}_gain_{n}_{l}"), Some(l), degs_of(nm, 3, &[4]), 1);
                }
            }
        }
    }
    for l in (0..g.layers).rev() {
        put(EvalBridge, format!("eval_bridge_read_{l}"), Some(l), degs_of(ls + nm, 2, &[3]), 1);
        if l >= 1 {
            put(EvalBridge, format!("eval_bridge_write_{l}"), Some(l), degs_of(ls + nm, 2, &[3]), 1);
        }
    }
    v
}

/// The keys of the auxiliary finals, in emission order.
pub fn aux_keys(s: &[AuxSpec]) -> Vec<FinalKey> {
    s.iter().flat_map(|u| (0..u.finals).map(move |a| FinalKey::new(u.name.clone(), a, u.layer))).collect()
}

/// Cells of 1 unit's blocks from a 32-aligned start, each block aligned to its size.
pub fn unit_block_cells_worst(degs: &[usize]) -> Result<u64, String> {
    check_degrees(degs)?;
    let mut c = 0u64;
    for &d in degs {
        let n = block_cells(d)? as u64;
        c = c.div_ceil(n) * n + n;
    }
    Ok(c)
}

// ---- the head direct closings (spec 2.7)

/// `(name, needs gains)` of the 18 direct closings at `O_end` (15 without gains).
pub const HEAD_DIRECT_LIN: [(&str, bool); 18] = [
    ("ce_exp_logits_bind", false),
    ("tgt_shift_onehot_close", false),
    ("drms_dot16_normed_close", false),
    ("g_final_norm_normed_close", true),
    ("emb_scatter_onehot_close", false),
    ("head_du_dlogits_close", false),
    ("head_du_normed_close", false),
    ("unembed_t_dlogits_close", false),
    ("fwd_gain_final_normed_close", true),
    ("bwd_gain_final_dout_close", true),
    ("ce_grad_diff_split", false),
    ("ce_probs_open_ce_grad", false),
    ("ce_probs_open_softmax_div", false),
    ("ce_denom_open_softmax_div", false),
    ("final_drms_t1_rf_close", false),
    ("final_drms_t2_xfinal_close", false),
    ("final_drms_c3_dot_close", false),
    ("final_drms_c3_rf_close", false),
];

pub fn head_direct(gains: bool) -> Vec<&'static str> {
    HEAD_DIRECT_LIN.iter().filter(|(_, g)| gains || !g).map(|(n, _)| *n).collect()
}

/// [`chain_lin_want`] with explicit `no_argmax`: drops 2 `LimbMult` singles
/// and 1 `logit_joined` linear claim. Nano: `(0, 2, 507)`, C3 `(0, 2, 453)`.
pub fn chain_lin_want_opt(
    g: &PeGeo,
    gains: bool,
    n_head: usize,
    no_argmax: bool,
) -> (usize, usize, usize) {
    let (n_q, n_kv) = (1usize << g.q_heads_log, 1usize << g.kv_heads_log);
    let mut w = crate::skel::v4drv::private_schedule_ex_opt(g.layers, n_q, n_kv, true, no_argmax);
    w.2 += super::bwd::ds_schedule(g, gains).len() + aux_schedule(g, gains).len() + head_direct(gains).len() + n_head;
    w.2 += g.layers as usize * PORT_O6_OPENS;
    w
}

/// `(model, boundary, linear)` of a chained M1 step at `O_end`: the forward and
/// raised backward weight DS with the 2 joined claims, the D-s units, the
/// auxiliary units, the direct closings, and the forward head's `n_head`
/// sigma claims (as Stage A counts them), and the [`PORT_O6_OPENS`] of each
/// layer. Nano: `(0, 4, 508)`, C3 `(0, 4, 454)` (or `(0, 2, 507)` / `(0, 2, 453)`
/// under training no-argmax).
pub fn chain_lin_want(g: &PeGeo, gains: bool, n_head: usize) -> (usize, usize, usize) {
    chain_lin_want_opt(g, gains, n_head, crate::skel::v4drv::no_argmax())
}

// ---- the layer oracle-1 backward columns (contract 7 + Patch 1A views)

/// 1 backward column of layer oracle 1 (no A17 tile column): 9 native backward
/// columns, 18 forward-operand view columns and 4 softmax row dots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BwdCol {
    BwdGradAttn,
    BwdSilu,
    BwdDsiluPrime,
    BwdDsiluIdx,
    BwdDsiluMult,
    BwdNormedPre,
    BwdN1Pre,
    /// `l = 0` only.
    BwdGradX0,
    /// `grad_out_l` (`S d`): the read bridge of `grad_x_{l+1}` lands here.
    BwdGradOut,
    /// Forward-operand view column (`View::ALL_NANO`).
    View(super::bwd_graph::View),
    /// The softmax row dot `sum_k P gp` of query head `h` (`S`).
    Dsm(u32),
}

impl BwdCol {
    pub const ALL: [BwdCol; 31] = [
        BwdCol::BwdGradAttn,
        BwdCol::BwdSilu,
        BwdCol::BwdDsiluPrime,
        BwdCol::BwdDsiluIdx,
        BwdCol::BwdDsiluMult,
        BwdCol::BwdNormedPre,
        BwdCol::BwdN1Pre,
        BwdCol::BwdGradX0,
        BwdCol::BwdGradOut,
        BwdCol::View(super::bwd_graph::View::X),
        BwdCol::View(super::bwd_graph::View::XMid),
        BwdCol::View(super::bwd_graph::View::HOp),
        BwdCol::View(super::bwd_graph::View::Up),
        BwdCol::View(super::bwd_graph::View::P(0)),
        BwdCol::View(super::bwd_graph::View::P(1)),
        BwdCol::View(super::bwd_graph::View::P(2)),
        BwdCol::View(super::bwd_graph::View::P(3)),
        BwdCol::View(super::bwd_graph::View::Oh(0)),
        BwdCol::View(super::bwd_graph::View::Oh(1)),
        BwdCol::View(super::bwd_graph::View::Oh(2)),
        BwdCol::View(super::bwd_graph::View::Oh(3)),
        BwdCol::View(super::bwd_graph::View::Q(0)),
        BwdCol::View(super::bwd_graph::View::Q(1)),
        BwdCol::View(super::bwd_graph::View::Q(2)),
        BwdCol::View(super::bwd_graph::View::Q(3)),
        BwdCol::View(super::bwd_graph::View::K(0)),
        BwdCol::View(super::bwd_graph::View::V(0)),
        BwdCol::Dsm(0),
        BwdCol::Dsm(1),
        BwdCol::Dsm(2),
        BwdCol::Dsm(3),
    ];

    /// The contract 3 commitment id of the column.
    pub fn commit_id(self) -> CommitId {
        match self {
            BwdCol::BwdGradAttn => CommitId::BwdGradAttn,
            BwdCol::BwdSilu => CommitId::BwdSilu,
            BwdCol::BwdDsiluPrime => CommitId::BwdDsiluPrime,
            BwdCol::BwdDsiluIdx => CommitId::BwdDsiluIdx,
            BwdCol::BwdDsiluMult => CommitId::BwdDsiluMult,
            BwdCol::BwdNormedPre => CommitId::BwdNormedPre,
            BwdCol::BwdN1Pre => CommitId::BwdN1Pre,
            BwdCol::BwdGradX0 => CommitId::BwdGradX0,
            BwdCol::BwdGradOut => CommitId::BwdGradOut,
            BwdCol::View(v) => CommitId::BwdView(v.index().expect("nano view index")),
            BwdCol::Dsm(h) => CommitId::BwdDsm(u8::try_from(h).expect("nano head index")),
        }
    }

    /// The column of a backward commitment id (`None`: a forward one).
    pub fn of_commit(id: CommitId) -> Option<BwdCol> {
        id.bwd_index().map(|i| BwdCol::ALL[i])
    }

    /// Variables of the column: `S d`, `S d_ff`, `S d_h`, `S^2`, or the 256-entry E4M3 table.
    pub fn log_size(self, g: &PeGeo) -> u32 {
        match self {
            BwdCol::BwdSilu | BwdCol::BwdDsiluPrime | BwdCol::BwdDsiluIdx => g.log_seq() + g.n_ff,
            BwdCol::BwdDsiluMult => 8,
            BwdCol::Dsm(_) => g.log_seq(),
            BwdCol::View(v) => v.log_size(g),
            _ => g.log_seq() + g.n_model,
        }
    }
}

/// The backward columns of layer `l` (30, and 31 at `l = 0`).
pub fn bwd_cols(l: u32) -> Vec<BwdCol> {
    BwdCol::ALL.iter().copied().filter(|&c| c != BwdCol::BwdGradX0 || l == 0).collect()
}

pub fn bwd_col_cells(g: &PeGeo, l: u32) -> u64 {
    bwd_cols(l).iter().map(|c| 1u64 << c.log_size(g)).sum()
}

/// Forward data end of 1 Nano layer oracle 1 (layer 7 worst case, 126 cols, [M]).
pub const LAYER_FWD_DATA_NANO: u64 = 38_065_152;
/// Data ceiling of a `(26, 6)` layer oracle under its mask window.
pub const LAYER_DATA_CEIL_NANO: u64 = (1 << 26) - (1 << 20);

/// Forward-point ties of 1 chained layer: `(view singles, copy claims, exp
/// claims)`. The views are `X`, `XMid`, `HOp`, `Up`, `BwdSilu`, `Q`, `Oh`,
/// `K` and `V`; the copies `BwdN1Pre` and `BwdNormedPre`; 1 exp tie per head.
pub fn fwd_tie_counts(g: &PeGeo) -> (usize, usize, usize) {
    let (nq, nkv) = (1usize << g.q_heads_log, 1usize << g.kv_heads_log);
    (5 + 2 * nq + 2 * nkv, 2, nq)
}

/// The layer's data cells with the backward columns, refused over the ceiling.
pub fn layer_census(g: &PeGeo, l: u32, fwd_data: u64) -> Result<u64, String> {
    let n = fwd_data + bwd_col_cells(g, l);
    if n > LAYER_DATA_CEIL_NANO {
        return Err(format!("{NAME_LAYER_CENSUS}: {n} > {LAYER_DATA_CEIL_NANO} at layer {l}"));
    }
    Ok(n)
}

/// The backward columns of layer `l` in oracle 1: after the forward data end
/// `fwd_end`, in decreasing size from an offset aligned to the largest, so
/// every column is aligned to its own size; refused past the data ceiling.
pub fn bwd_col_slots(g: &PeGeo, l: u32, fwd_end: u64) -> Result<Vec<ColSlot>, String> {
    let mut cols: Vec<(CommitId, usize, u32)> = bwd_cols(l).iter().map(|&c| (c.commit_id(), 0, c.log_size(g))).collect();
    cols.sort_by(|a, b| b.2.cmp(&a.2));
    let top = cols.first().map_or(1, |c| 1u64 << c.2);
    let base = fwd_end.div_ceil(top) * top;
    let mut v = c2p_pack(&cols);
    for s in v.iter_mut() {
        s.offset += base;
    }
    let end = v.last().map_or(base, |s| s.offset + (1u64 << s.log_size));
    if end > LAYER_DATA_CEIL_NANO {
        return Err(format!("{NAME_LAYER_CENSUS}: columns end at {end} > {LAYER_DATA_CEIL_NANO} at layer {l}"));
    }
    Ok(v)
}

/// The slot of column `c` of layer `l` at the Nano forward data end.
pub fn bwd_col_slot(g: &PeGeo, l: u32, c: BwdCol) -> Result<ColSlot, String> {
    bwd_col_slots(g, l, LAYER_FWD_DATA_NANO)?
        .into_iter()
        .find(|s| s.id == c.commit_id())
        .ok_or_else(|| format!("{NAME_LAYER_CENSUS}: no column {c:?} at layer {l}"))
}

// ---- the backward port list, the verifier's builder (no wgrad: those are D-s units)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mult {
    One,
    Head,
    Group,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Atoms {
    N(u32),
    Legs,
    GroupSize,
}

const PORT: &[(&str, Mult, Atoms)] = &[
    ("drms_mlp", Mult::One, Atoms::N(4)),
    ("c3_mlp", Mult::One, Atoms::N(4)),
    ("batch_gn_mlp", Mult::One, Atoms::N(1)),
    ("split_gate_up", Mult::One, Atoms::N(2)),
    ("batch_grad_gate", Mult::One, Atoms::N(1)),
    ("batch_grad_up", Mult::One, Atoms::N(1)),
    ("dsilu", Mult::One, Atoms::N(2)),
    ("dmul", Mult::One, Atoms::N(3)),
    ("batch_grad_out", Mult::One, Atoms::N(1)),
    ("batch_normed", Mult::One, Atoms::N(1)),
    ("drms_attn", Mult::One, Atoms::N(4)),
    ("c3_attn", Mult::One, Atoms::N(4)),
    ("batch_gn_attn", Mult::One, Atoms::N(1)),
    ("split_qkv", Mult::One, Atoms::Legs),
    ("batch_q_pre", Mult::Head, Atoms::N(1)),
    ("batch_k_pre", Mult::Group, Atoms::N(1)),
    ("batch_v", Mult::Group, Atoms::N(1)),
    ("rope_vjp_q", Mult::Head, Atoms::N(1)),
    ("rope_vjp_k", Mult::Group, Atoms::N(1)),
    ("grad_scores_1", Mult::Head, Atoms::N(2)),
    ("split_k_contrib", Mult::Group, Atoms::GroupSize),
    ("grad_scores_2", Mult::Head, Atoms::N(2)),
    ("batch_gsc", Mult::Head, Atoms::N(1)),
    ("dsoftmax", Mult::Head, Atoms::N(3)),
    ("dsm_dot", Mult::Head, Atoms::N(2)),
    ("batch_gp", Mult::Head, Atoms::N(1)),
    ("grad_av_1", Mult::Head, Atoms::N(2)),
    ("split_v_contrib", Mult::Group, Atoms::GroupSize),
    ("grad_av_2", Mult::Head, Atoms::N(2)),
    ("batch_gavn", Mult::Head, Atoms::N(1)),
    ("batch_k_join", Mult::Group, Atoms::N(1)),
    ("batch_v_join", Mult::Group, Atoms::N(1)),
    ("batch_n1", Mult::One, Atoms::N(1)),
    ("batch_grad_attn", Mult::One, Atoms::N(1)),
];

/// The first 10 entries are the MLP half.
pub const PORT_MLP_KINDS: usize = 10;

/// Port finals of 1 layer opened on oracle 6: per norm, `u` of the VJP, then
/// the 3 `u` and the row dot of its `u^3 dot` unit.
pub const PORT_O6_OPENS: usize = 10;

/// `(site, index, finals)` of 1 layer's non-wgrad backward port units, in list
/// order, each kind expanded by head or by kv group (`blocks` is screened only).
pub fn bwd_port_units(n_q: u32, n_kv: u32, blocks: u32) -> Result<Vec<(&'static str, u32, u32)>, String> {
    if n_q == 0 || n_kv == 0 || n_q % n_kv != 0 || blocks == 0 {
        return Err(format!("{NAME_PORT_HEADS}: ({n_q}, {n_kv}), {blocks} blocks"));
    }
    let mut v = Vec::new();
    for &(site, m, a) in PORT {
        let atoms = match a {
            Atoms::N(n) => n,
            Atoms::Legs => n_q + 2 * n_kv,
            Atoms::GroupSize => n_q / n_kv,
        };
        let n = match m {
            Mult::One => 1,
            Mult::Head => n_q,
            Mult::Group => n_kv,
        };
        v.extend((0..n).map(|i| (site, i, atoms)));
    }
    Ok(v)
}

/// Nano: 67 units, 122 finals (20 MLP, 102 attention) per layer.
pub fn bwd_port_finals(n_q: u32, n_kv: u32, blocks: u32) -> Result<u32, String> {
    Ok(bwd_port_units(n_q, n_kv, blocks)?.iter().map(|u| u.2).sum())
}

/// The keys of layer `l`'s port finals.
pub fn port_keys(l: u32, n_q: u32, n_kv: u32, blocks: u32) -> Result<Vec<FinalKey>, String> {
    Ok(bwd_port_units(n_q, n_kv, blocks)?
        .into_iter()
        .flat_map(|(s, i, n)| (0..n as usize).map(move |a| FinalKey::new(format!("{s}.{i}"), a, Some(l))))
        .collect())
}

// ---- the layer mask frames (P0-4)

/// The backward cursors of 1 layer's mask slot: round frames from
/// `BWD_RB_BASE`, scalar groups from `BWD_RS_BASE_GROUP`, each group read
/// exactly its declared number of times (the layer CopyTie).
#[derive(Clone, Debug, Default)]
pub struct LayerBwdFrames {
    round: u64,
    groups: Vec<(u64, u32, u32)>,
}

impl LayerBwdFrames {
    /// The frames of `k` rounds: `32` cells each from the next free round.
    pub fn alloc_rounds(&mut self, k: usize) -> Result<Vec<u64>, String> {
        let v = (0..k as u64).map(|j| bwd_rb_frame(self.round + j)).collect::<Result<Vec<_>, _>>()?;
        self.round += k as u64;
        Ok(v)
    }

    /// 1 scalar group (4 cells) read `reads` times; its first cell.
    pub fn alloc_scalar(&mut self, reads: u32) -> Result<u64, String> {
        if reads == 0 {
            return Err(format!("{NAME_LAYER_FRAMES}: a scalar read 0 times"));
        }
        let q = self.groups.len() as u64;
        let c = bwd_rs_cell(q, 0)?;
        self.groups.push((c, reads, 0));
        Ok(c)
    }

    /// 1 read of the group at `cell`.
    pub fn read(&mut self, cell: u64) -> Result<(), String> {
        let g = self.groups.iter_mut().find(|g| g.0 == cell).ok_or_else(|| format!("{NAME_LAYER_FRAMES}: no group at {cell}"))?;
        g.2 += 1;
        Ok(())
    }

    /// Every group read exactly as declared.
    pub fn check_ties(&self) -> Result<(), String> {
        match self.groups.iter().find(|g| g.1 != g.2) {
            None => Ok(()),
            Some(g) => Err(format!("{NAME_LAYER_FRAMES}: group at {} read {} times, {} declared", g.0, g.2, g.1)),
        }
    }

    pub fn rounds(&self) -> u64 {
        self.round
    }

    pub fn groups(&self) -> usize {
        self.groups.len()
    }

    pub fn round_cells(&self) -> u64 {
        self.round * ROUND_FRAME
    }
}

/// The home-scalar groups of layer `l` in its R_S (spec 2.6): `(port, D-s, raised W-DS,
/// bridges, gains, split pads)`; Nano `(122, 34 or 35, 13, 2 or 1, 4, 4)` = 179.
pub fn final_partition(g: &PeGeo, gains: bool, l: u32, n_q: u32, n_kv: u32, blocks: u32) -> Result<[usize; 6], String> {
    if l >= g.layers {
        return Err(format!("{NAME_LAYER_PARTITION}: layer {l} of {}", g.layers));
    }
    let port = bwd_port_finals(n_q, n_kv, blocks)? as usize;
    let ds = super::bwd::ds_schedule(g, gains)
        .iter()
        .flat_map(|s| s.final_layers())
        .filter(|&x| x == Some(l))
        .count();
    let exec = schedule_ks_m1_exec_dims(&super::bwd::sched_dims_of(g)).map_err(|e| format!("{NAME_LAYER_PARTITION}: {e}"))?;
    let wds = exec.iter().filter(|e| e.is_bwd && e.layer == Some(l)).count();
    let aux = aux_schedule(g, gains);
    let bridge = aux.iter().filter(|u| u.family == AuxFamily::EvalBridge && u.layer == Some(l)).map(|u| u.finals).sum();
    let gain = aux.iter().filter(|u| u.family == AuxFamily::GainMul && u.layer == Some(l)).map(|u| u.finals).sum();
    Ok([port, ds, wds, bridge, gain, 4])
}

/// [`final_partition`] summed: the layer's R_S groups.
pub fn layer_rs_groups(p: &[usize; 6]) -> usize {
    p.iter().sum()
}

/// The Nano layout's R_S budget per layer.
pub const fn layer_rs_budget_nano() -> u32 {
    BWD_RS_GROUPS_NANO
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::reduce::masked_port::CAUSAL_BLOCKS;
    use crate::skel::mask_slot::{BWD_RB_BASE, BWD_RB_ROUNDS_NANO, R_S_START};

    fn nano() -> PeGeo {
        PeGeo::of_shape((1, 256, 8)).unwrap()
    }

    #[test]
    fn take_ledger_is_take_once_and_in_order() {
        let k = |u: &str, l| FinalKey::new(u, 0, l);
        let mut led: TakeLedger<u32> = TakeLedger::new("t", vec![k("a", Some(1)), k("b", Some(1)), k("c", None)]).unwrap();
        assert!(led.owe(&k("b", Some(1)), 2).unwrap_err().contains(NAME_LEDGER_OWE), "out of order");
        led.owe(&k("a", Some(1)), 1).unwrap();
        assert!(led.take(&k("b", Some(1))).unwrap_err().contains("not owed yet"));
        assert_eq!(led.take(&k("a", Some(1))).unwrap(), 1);
        assert!(led.take(&k("a", Some(1))).unwrap_err().contains(NAME_LEDGER_TAKE), "taken twice");
        assert!(led.finish_layer(Some(1)).unwrap_err().contains(NAME_LEDGER_LEFT));
        led.owe(&k("b", Some(1)), 2).unwrap();
        led.take(&k("b", Some(1))).unwrap();
        assert!(led.finish_layer(Some(1)).is_ok());
        assert!(led.finish().unwrap_err().contains(NAME_LEDGER_LEFT), "the head final is left");
        led.owe(&k("c", None), 3).unwrap();
        assert!(led.finish().is_err(), "owed is not taken");
        led.take(&k("c", None)).unwrap();
        assert!(led.finish().is_ok());
        assert_eq!((led.want(), led.taken()), (3, 3));
        assert!(TakeLedger::<u32>::new("t", vec![k("a", None), k("a", None)]).is_err());
        assert!(led.take(&k("z", None)).is_err());
    }

    #[test]
    fn the_aux_schedule_is_the_spec_census() {
        let g = nano();
        let a = aux_schedule(&g, true);
        let count = |f| a.iter().filter(|u| u.family == f).count();
        let fin = |f| a.iter().filter(|u| u.family == f).map(|u| u.finals).sum::<usize>();
        assert_eq!((a.len(), count(AuxFamily::HeadAux), count(AuxFamily::GainMul), count(AuxFamily::EvalBridge)), (55, 6, 34, 15));
        assert_eq!((fin(AuxFamily::HeadAux), fin(AuxFamily::GainMul), fin(AuxFamily::EvalBridge)), (10, 34, 15));
        assert_eq!(aux_keys(&a).len(), 59);
        assert_eq!(aux_schedule(&g, false).len(), 21);
        let by = |n: &str| a.iter().find(|u| u.name == n).unwrap().degs.clone();
        assert_eq!(by("eval_bridge_read_0"), [vec![2; 15], vec![3]].concat());
        assert_eq!(by("fwd_gain_mlp_3"), [vec![3; 7], vec![4]].concat());
        assert_eq!(by("ce_grad"), [vec![2; 7], vec![3]].concat());
        assert_eq!(by("ce_softmax_div"), [vec![3; 18], vec![4, 4]].concat());
        assert_eq!(by("final_drms_c3_dot"), [vec![3; 6], vec![4, 4]].concat());
        assert_eq!(by("head_batch_dnorm_final"), [vec![2; 15], vec![3]].concat());
        assert!(a.iter().all(|u| check_degrees(&u.degs).is_ok()));
        assert!(!a.iter().any(|u| u.name == "eval_bridge_write_0"), "no write at l = 0");
        let bridge_cells: u64 = a.iter().filter(|u| u.family == AuxFamily::EvalBridge).map(|u| u.degs.iter().map(|&d| block_cells(d).unwrap() as u64).sum::<u64>()).sum();
        assert_eq!(bridge_cells, 3_840);
        let gain_worst: u64 = a.iter().filter(|u| u.family == AuxFamily::GainMul).map(|u| unit_block_cells_worst(&u.degs).unwrap()).sum();
        assert_eq!(gain_worst, 5_440, "34 x 160 with the 16-cell align before each degree-4 block");
        let names: std::collections::HashSet<&str> = a.iter().map(|u| u.name.as_str()).collect();
        assert_eq!(names.len(), a.len(), "unit names are distinct");
    }

    #[test]
    fn the_chained_count_is_508_and_454() {
        let g = nano();
        assert_eq!(head_direct(true).len(), 18);
        assert_eq!(head_direct(false).len(), 15);
        assert_eq!(chain_lin_want(&g, true, 0), (0, 4, 428 + 8 * PORT_O6_OPENS));
        assert_eq!(chain_lin_want(&g, true, 0), (0, 4, 508));
        assert_eq!(chain_lin_want(&g, false, 0), (0, 4, 454));
        assert_eq!(chain_lin_want(&g, true, 3).2, 511);
        assert_eq!(chain_lin_want_opt(&g, true, 0, true), (0, 2, 507));
        assert_eq!(chain_lin_want_opt(&g, false, 0, true), (0, 2, 453));
        // control: Stage A's count has no aux or direct closings
        assert!(super::super::bwd::bwd_lin_want(&g, true, 0).2 < 428);
    }

    #[test]
    fn the_layer_columns_fit_in_26_6() {
        let g = nano();
        assert_eq!(bwd_cols(0).len(), 31);
        assert!((1..8).all(|l| bwd_cols(l).len() == 30));
        assert_eq!(bwd_col_cells(&g, 1), 2_131_200);
        assert_eq!(bwd_col_cells(&g, 0), 2_196_736);
        assert_eq!(layer_census(&g, 0, LAYER_FWD_DATA_NANO).unwrap(), 40_261_888);
        assert_eq!(LAYER_DATA_CEIL_NANO, 66_060_288);
        assert!(layer_census(&g, 0, LAYER_DATA_CEIL_NANO - 2_196_735).unwrap_err().starts_with(NAME_LAYER_CENSUS), "plant: 1 cell over");
        assert!(layer_census(&g, 0, LAYER_DATA_CEIL_NANO - 2_196_736).is_ok());
        assert_eq!(BwdCol::BwdDsiluMult.log_size(&g), 8);
        assert_eq!(BwdCol::Dsm(3).log_size(&g), 8);
        assert_eq!(BwdCol::BwdGradOut.log_size(&g), 16);
        assert_eq!(BwdCol::View(super::super::bwd_graph::View::HOp).log_size(&g), 18);
        assert_eq!(BwdCol::View(super::super::bwd_graph::View::P(0)).log_size(&g), 16);
        assert_eq!(BwdCol::View(super::super::bwd_graph::View::Q(0)).log_size(&g), 14);
        assert!(!bwd_cols(3).contains(&BwdCol::BwdGradX0));
        assert!((0..8).all(|l| bwd_cols(l).contains(&BwdCol::BwdGradOut)));
    }

    #[test]
    fn the_columns_pack_after_the_forward_data_and_map_to_contract_3_ids() {
        let g = nano();
        let mut tested = 0;
        for l in 0..8 {
            let s = bwd_col_slots(&g, l, LAYER_FWD_DATA_NANO).unwrap();
            assert_eq!(s.len(), bwd_cols(l).len());
            assert!(s.iter().all(|c| c.offset % (1u64 << c.log_size) == 0 && c.offset >= LAYER_FWD_DATA_NANO));
            assert!(s.windows(2).all(|w| w[0].offset + (1u64 << w[0].log_size) == w[1].offset), "no gap after the first");
            let end = s.last().map(|c| c.offset + (1u64 << c.log_size)).unwrap();
            assert!(end <= LAYER_DATA_CEIL_NANO);
            assert_eq!(s.iter().map(|c| 1u64 << c.log_size).sum::<u64>(), bwd_col_cells(&g, l));
            tested += 1;
        }
        assert_eq!(tested, 8);
        let s0 = bwd_col_slots(&g, 0, LAYER_FWD_DATA_NANO).unwrap();
        assert_eq!(s0[0].offset, 38_273_024, "the first 2^18 boundary past 38,065,152");
        assert_eq!(s0.last().map(|c| c.offset + (1u64 << c.log_size)).unwrap(), 40_469_760);
        assert!(bwd_col_slots(&g, 0, LAYER_DATA_CEIL_NANO - 2_000_000).unwrap_err().starts_with(NAME_LAYER_CENSUS), "plant: past the ceiling");
        for c in BwdCol::ALL {
            assert_eq!(BwdCol::of_commit(c.commit_id()), Some(c));
        }
        assert_eq!(BwdCol::of_commit(CommitId::Smax), None);
        let tags: std::collections::BTreeSet<u64> = CommitId::BWD.iter().map(|&c| crate::skel::commit_tag(3, c)).collect();
        assert_eq!(tags.len(), 31, "contract 3 tags are distinct");
        assert!(!tags.contains(&crate::skel::commit_tag(3, CommitId::Smax)));
        assert!(CommitId::BWD.iter().all(|&c| crate::fasr_next::cast_exact::c2p_oracle(c) == crate::fasr_next::cast_exact::C2P_MAIN));
    }

    #[test]
    fn the_raised_verify_order_is_a_permutation_led_by_unembed_t() {
        let exec = schedule_ks_m1_exec_dims(&crate::skel::msc_prove::SchedDims::nano()).unwrap();
        let v = wds_bwd_verify_order(&exec);
        assert_eq!(v.len(), 105);
        assert_eq!((v[0].site, v[0].layer), ("unembed_t", None));
        let names: Vec<&str> = v[1..14].iter().map(|e| e.site).collect();
        assert_eq!(names, ["gate_t", "up_t", "down_t", "wq_t", "wq_t", "wq_t", "wq_t", "wk_t", "wv_t", "wo_t", "wo_t", "wo_t", "wo_t"]);
        assert!(v[1..14].iter().all(|e| e.layer == Some(7)) && v[14].layer == Some(6) && v[104].layer == Some(0));
        let mut a: Vec<u32> = v.iter().map(|e| e.inst_id).collect();
        a.sort_unstable();
        let b: Vec<u32> = exec.iter().filter(|e| e.is_bwd).map(|e| e.inst_id).collect();
        assert_eq!(a, b, "the same 105 entries");
    }

    #[test]
    fn the_port_list_is_67_units_and_122_finals() {
        assert_eq!(CAUSAL_BLOCKS as u32, 4);
        let u = bwd_port_units(4, 1, 4).unwrap();
        assert_eq!(u.len(), 67);
        assert_eq!(bwd_port_finals(4, 1, 4).unwrap(), 122);
        let mlp: u32 = PORT[..PORT_MLP_KINDS].iter().map(|&(_, _, a)| if let Atoms::N(n) = a { n } else { 0 }).sum();
        assert_eq!(mlp, 20);
        assert_eq!(PORT[PORT_MLP_KINDS].0, "drms_attn");
        assert_eq!(port_keys(5, 4, 1, 4).unwrap().len(), 122);
        assert_eq!(bwd_port_units(4, 1, 1).unwrap(), u, "the causal blocks no longer split a unit");
        let wgrads = 3 + 2 * 4 + 2 * 1;
        assert_eq!(u.len() + wgrads, 80, "with the 13 wgrad units");
        assert_eq!(122 + 2 * wgrads as u32, 148);
        assert!(bwd_port_units(4, 3, 4).unwrap_err().starts_with(NAME_PORT_HEADS));
        assert!(bwd_port_units(0, 1, 4).is_err());
    }

    #[test]
    fn layer_frames_start_past_the_forward_frames_and_tie() {
        let mut f = LayerBwdFrames::default();
        let fr = f.alloc_rounds(3).unwrap();
        assert_eq!(fr, vec![BWD_RB_BASE, BWD_RB_BASE + 32, BWD_RB_BASE + 64]);
        let a = f.alloc_scalar(1).unwrap();
        let b = f.alloc_scalar(2).unwrap();
        assert_eq!((a, b), (R_S_START + 240, R_S_START + 244));
        f.read(a).unwrap();
        f.read(b).unwrap();
        assert!(f.check_ties().is_err(), "the split pad needs 2 reads");
        f.read(b).unwrap();
        assert!(f.check_ties().is_ok());
        f.read(a).unwrap();
        assert!(f.check_ties().is_err(), "3 reads of a single");
        assert!(f.alloc_scalar(0).is_err());
        assert!(f.read(7).is_err());
        let mut big = LayerBwdFrames::default();
        assert!(big.alloc_rounds(BWD_RB_ROUNDS_NANO as usize).is_ok());
        assert_eq!(big.round_cells(), 41_216 - BWD_RB_BASE);
    }

    #[test]
    fn every_layer_partition_fits_the_249_groups() {
        let g = nano();
        let mut tested = 0;
        for l in 0..8 {
            let p = final_partition(&g, true, l, 4, 1, 4).unwrap();
            assert!(layer_rs_groups(&p) <= layer_rs_budget_nano() as usize, "layer {l}: {p:?}");
            assert_eq!(layer_rs_groups(&p), 179, "layer {l}: {p:?}");
            assert_eq!((p[0], p[2], p[4], p[5]), (122, 13, 4, 4));
            assert_eq!(p[3], if l == 0 { 1 } else { 2 });
            tested += 1;
        }
        assert_eq!(tested, 8);
        assert!(final_partition(&g, true, 8, 4, 1, 4).is_err());
        let all: usize = (0..8).map(|l| final_partition(&g, true, l, 4, 1, 4).unwrap()[0]).sum();
        assert_eq!(all, 976);
        let exec = schedule_ks_m1_exec_dims(&crate::skel::msc_prove::SchedDims::nano()).unwrap();
        assert_eq!(wds_bwd_keys(&exec).len(), 105);
        assert_eq!(976 + 282 + 105 + 15 + 34 + 10, 1_422);
    }
}
