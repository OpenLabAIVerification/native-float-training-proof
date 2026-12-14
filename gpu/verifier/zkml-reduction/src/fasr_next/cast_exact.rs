//! Exact cast, form-H requant and LogUp* wide-exp, verifier side (spec
//! v1.2.1 1.4-1.8, 2.6, 9).
//!
//! One layer: the prologue (range witness trees of every cast and requant
//! leg), the body of each instance (cast C0-C7, exp E1-E6, requant Q0-Q5),
//! and the epilogue (X0 `smax`, LogUp* on the code `c` and on `lo`, `hi`,
//! the range table, the inner products).
//! `w`, the limbs and `c` are committed (or virtual) as the stacks of 9.1;
//! `L, H, SP, SN, VAL` are LS values. The verifier never opens a commitment
//! itself: it calls [`Pcs::open`].

use super::cast_table::{CodeTable, WB, code_bits_of, derive};
use super::b1;
use super::exp::{self, BlockOut, ExpLayer, ExpProof};
use super::field::{B, ChallengeField, embed, eq_eval, id_mle, table_mle};
use super::mlph::{Col, MlpH, ocp_nonsat};
use super::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use super::ft::{FtBatchProof, FtOut, verify_ft_batch};
use super::ft_stack::{Public, StackProof, verify_ft_stacked};
use super::order::{OrderGuard, OrderRules};
use super::range;
use super::requant::{self, ReqInst, ReqRefusal, pow2, req_legs};
use super::site::{Site, UnitKind, check, dropped, late_x1, late_x3, no_seg, reject, silu_keep_2f, silu_rank_order};
use super::sumcheck::verify_rounds;
use super::tags::*;
use crate::matmul::EvalClaim;
use ark_ff::Field;
use zkml_verifier::fasr_next::{
    CAST_FRAC_MAX, CAST_FRAC_MIN, CastParams, MLPH_TABLE_BITS, STMT_V2, STMT_V3, STMT_V4, TYPE_BF16, TYPE_FP8,
    WMODE_COMMITTED, WMODE_VIRTUAL, cast_kind,
};

pub type Root = [u8; 32];

/// H-2b: every new commitment has at least `NMIN` variables, on every
/// policy.
pub const NMIN: usize = 20;

/// Test builds may run a smaller `RT` and requant widths; production
/// pins `RT = 24`, `qb = 31`, `dmb = 32`.
pub const TEST_BUILD: bool = cfg!(any(test, feature = "test-support"));

/// Is `rt` allowed in this build?
pub fn rt_ok(rt: u32) -> bool {
    rt_ok_in(rt, TEST_BUILD)
}

/// [`rt_ok`] with the build kind as an argument, so tests cover both.
pub fn rt_ok_in(rt: u32, test_build: bool) -> bool {
    if test_build {
        (1..=range::RT).contains(&rt)
    } else {
        rt == range::RT
    }
}

/// The commitments a layer opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommitId {
    /// Cast stack of instance `i` (`w` if committed, then the limbs).
    CastStack(usize),
    /// Form B1 block columns `sig, v, t, P_hi, P_lo` of instance `i` (`n_b`
    /// variables; spec 11.3 (e3)).
    B1Blk(usize),
    /// Form B1 limb columns `l0, l1, l2` of instance `i` (`n_b` variables).
    B1Lmb(usize),
    /// Code stack `C_n` of depth `n`.
    Code(usize),
    /// Range multiplicities `M_R`.
    Mr,
    /// Cast `Y` stack of a type (`TYPE_FP8` or `TYPE_BF16`).
    Y(u8),
    /// Requant stack of head `h`.
    Req(usize),
    /// Exp block stack `(h, b)`: `lo, hi, att, 0`.
    ExpBlock(usize, usize),
    /// The layer's one `smax` column.
    Smax,
    /// The pre-combined pushforwards `Y_lo`, `Y_hi` (`k` coordinate slots).
    YLo,
    YHi,
    /// Stage B.2 contract 3: the backward columns of layer oracle 1, 1 per
    /// `skel::v4v::bwd_layer::BwdCol` in its order (main commitment).
    BwdGradAttn,
    BwdSilu,
    BwdDsiluPrime,
    BwdDsiluIdx,
    BwdDsiluMult,
    BwdNormedPre,
    BwdN1Pre,
    /// Layer 0 only.
    BwdGradX0,
    BwdGradOut,
    /// Stage B.2 Step 1 (Patch 1A): forward-operand view columns packed in layer
    /// oracle 1 (main commitment), indexed `0..18` in `BwdCol::VIEW_ORDER`.
    BwdView(u8),
    /// The softmax row dot `sum_k P gp` of query head `h` (`S` cells).
    BwdDsm(u8),
}

impl CommitId {
    /// The backward columns in `BwdCol` order (9 native, 18 views, 4 row dots).
    pub const BWD: [CommitId; 31] = [
        CommitId::BwdGradAttn,
        CommitId::BwdSilu,
        CommitId::BwdDsiluPrime,
        CommitId::BwdDsiluIdx,
        CommitId::BwdDsiluMult,
        CommitId::BwdNormedPre,
        CommitId::BwdN1Pre,
        CommitId::BwdGradX0,
        CommitId::BwdGradOut,
        CommitId::BwdView(0),
        CommitId::BwdView(1),
        CommitId::BwdView(2),
        CommitId::BwdView(3),
        CommitId::BwdView(4),
        CommitId::BwdView(5),
        CommitId::BwdView(6),
        CommitId::BwdView(7),
        CommitId::BwdView(8),
        CommitId::BwdView(9),
        CommitId::BwdView(10),
        CommitId::BwdView(11),
        CommitId::BwdView(12),
        CommitId::BwdView(13),
        CommitId::BwdView(14),
        CommitId::BwdView(15),
        CommitId::BwdView(16),
        CommitId::BwdView(17),
        CommitId::BwdDsm(0),
        CommitId::BwdDsm(1),
        CommitId::BwdDsm(2),
        CommitId::BwdDsm(3),
    ];

    /// Position in [`Self::BWD`]; `None` for a forward column.
    pub fn bwd_index(self) -> Option<usize> {
        Self::BWD.iter().position(|&c| c == self)
    }
}

/// Hiding class of a commitment (spec 1.4), from the policy byte alone:
/// the requant stack hides on `private && acts`, every other on `private`.
pub fn hides(id: CommitId, policy: u8) -> bool {
    let private = policy & 0b011 != 0;
    let acts = policy & 0b100 != 0;
    match id {
        CommitId::Req(_) => private && acts,
        _ => private,
    }
}

/// The batched opening the layer unit discharges. `point` already holds the
/// slot point and the zero-extension zeros; `hiding` is derived, never read.
pub trait Pcs<C> {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[C], value: C) -> bool;
    /// C2' ([`LayerStmt::c2p`]): 1 claim on commitment `oracle` (spec 10.7
    /// `Claim`): `sum_x cell[col.offset + x] eq(point, x) = value` over
    /// `2^col.log_size` cells. Checked now or recorded for the layer's C2'
    /// opening; a PCS without C2' refuses.
    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[C], value: C) -> bool {
        let _ = (oracle, col, point, value);
        false
    }
}

/// C2' commitment ids (spec 10.7 `oracle`): main, cast `Y`, exp `Y`.
pub const C2P_MAIN: u8 = 1;
pub const C2P_CAST_Y: u8 = 2;
pub const C2P_EXP_Y: u8 = 3;

/// `global/root_trace` id of the C2' main root at P2 (1 frame per layer).
pub const C2P_MAIN_ID: u32 = 0xC200_0001;

/// Spec 2.5 `C2P_MAIN(l) = 0xC2000001 OR (l << 8)`, `l < 256`; layer 0 is
/// [`C2P_MAIN_ID`].
pub fn c2p_main_frame_id(layer: u16) -> Option<u32> {
    (layer < 256).then(|| C2P_MAIN_ID | (u32::from(layer) << 8))
}

/// The C2' commitment of a stack: `Y` stacks 2, `Y_lo` and `Y_hi` 3, the
/// phase-1 stacks main.
pub fn c2p_oracle(id: CommitId) -> u8 {
    match id {
        CommitId::Y(_) => C2P_CAST_Y,
        CommitId::YLo | CommitId::YHi => C2P_EXP_Y,
        _ => C2P_MAIN,
    }
}

/// Column `slot` of stack `id` in a C2' commitment: the aligned sub-cube
/// `offset .. offset + 2^log_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColSlot {
    pub id: CommitId,
    pub slot: usize,
    pub log_size: u32,
    pub offset: u64,
}

/// Per-column slots in decreasing size, stable in `cols` order: every
/// offset is a multiple of its own size and the slots leave no gap.
pub fn c2p_pack(cols: &[(CommitId, usize, u32)]) -> Vec<ColSlot> {
    let mut v = cols.to_vec();
    v.sort_by(|a, b| b.2.cmp(&a.2));
    let mut off = 0u64;
    v.into_iter()
        .map(|(id, slot, log_size)| {
            let s = ColSlot {
                id,
                slot,
                log_size,
                offset: off,
            };
            off += 1u64 << log_size;
            s
        })
        .collect()
}

/// `ceil(log2 s)`, 0 for `s <= 1`.
pub fn ceil_log2(s: usize) -> usize {
    if s <= 1 {
        0
    } else {
        (usize::BITS - (s - 1).leading_zeros()) as usize
    }
}

/// Zero-extension variables of a stack with `nv` variables.
pub fn zero_ext(nv: usize) -> usize {
    NMIN.saturating_sub(nv)
}

/// One cast instance with its derived code table.
#[derive(Clone, Debug)]
pub struct CastInst {
    pub p: CastParams,
    pub table: CodeTable,
    /// Option (c) at `mlp.h` (statement version 3): `table` is then the
    /// `2^16`-row table of the per-frac sub-tables.
    pub mlph: Option<MlpH>,
    /// Form B1 at `mlp.h` (statement version 4, spec 11.3 (e)): `mlph` then
    /// holds the table of `[F_lo, F]` with no `hfracs`.
    pub b1: Option<B1Form>,
    /// The version-4 gate (spec 11.2): the public SiLU table, whose 2nd
    /// lookup is the `v_s` claim at `r_h`.
    pub silu: Option<SiluTab>,
}

/// The statement's SiLU table in RANK order (the digest order, 10.12) and
/// its auditor-held digest (`SB` row 11).
#[derive(Clone, Debug)]
pub struct SiluTab {
    pub rank: Vec<B>,
    pub digest: [u8; 32],
}

impl SiluTab {
    /// From the 256 rank-order entries; the digest is computed from them.
    pub fn new(rank: Vec<B>) -> Self {
        let digest = crate::stmt_v13::silu_digest(&rank);
        SiluTab { rank, digest }
    }

    /// `SILU_code[c] = SILU_rank[rank(c)]`, `rank(c) = c + 128` below 0x80
    /// and `255 - c` from 0x80 (11.2 (c)).
    pub fn code_order(&self) -> Vec<B> {
        (0..256usize)
            .map(|c| self.rank[if silu_rank_order() { c } else { Self::rank_of(c) }])
            .collect()
    }

    /// [`Self::code_order`] with no test mutant (a prover's copy).
    pub fn code_order_honest(&self) -> Vec<B> {
        (0..256usize).map(|c| self.rank[Self::rank_of(c)]).collect()
    }

    fn rank_of(c: usize) -> usize {
        if c < 0x80 { c + 128 } else { 255 - c }
    }
}

/// The public values of form B1 (P1 ledger rows `mlp.h_op` and `mlp.h_lo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B1Form {
    pub f_lo: u32,
    pub f: u32,
}

impl CastInst {
    /// Screen and derive; `None` on a bad statement.
    pub fn new(p: CastParams) -> Option<Self> {
        if !p.shape_ok() {
            return None;
        }
        Some(CastInst {
            p,
            table: derive(&p.q)?,
            mlph: None,
            b1: None,
            silu: None,
        })
    }

    /// [`Self::new`] with the R2' cap on the table (`kcap` from
    /// `requant::v_cap_code`). `None` unless the cast is a non-saturable fp8 V.
    pub fn new_capped(p: CastParams, kcap: u32) -> Option<Self> {
        if !p.shape_ok() || p.kind != cast_kind::V {
            return None;
        }
        Some(CastInst {
            p,
            table: super::cast_table::derive_capped(&p.q, Some(kcap))?,
            mlph: None,
            b1: None,
            silu: None,
        })
    }

    /// `mlp.h` under option (c) (spec v1.3.5 10.18 (c4)): fp8 OCP448 EVEN,
    /// non-saturable, virtual, `f = F` from the `hfracs`, `wide_frac` the
    /// declared `h_frac` (rule L6' holds it to `h_an` in the screen).
    pub fn mlp_h_v3(instance: u16, n_vars: u32, h_frac: u32, m: MlpH) -> Self {
        let p = CastParams {
            kind: cast_kind::H,
            instance,
            q: ocp_nonsat(m.f_max()),
            wide_frac: h_frac,
            w_mode: WMODE_VIRTUAL,
            n_vars,
        };
        CastInst {
            p,
            table: m.table(),
            mlph: Some(m),
            b1: None,
            silu: None,
        }
    }

    /// The version-4 gate with the public SiLU table (spec 11.2).
    pub fn with_silu(mut self, t: SiluTab) -> Self {
        self.silu = Some(t);
        self
    }

    /// `mlp.h` in form B1 (spec 11.3 (e)): `h_frac` the declared `h_an`,
    /// `m` from [`MlpH::for_b1`] with the same `F_lo` and `F`.
    pub fn mlp_h_v4(instance: u16, n_vars: u32, h_frac: u32, f_lo: u32, f: u32, m: MlpH) -> Self {
        let mut c = Self::mlp_h_v3(instance, n_vars, h_frac, m);
        c.b1 = Some(B1Form { f_lo, f });
        c
    }

    /// Block variables of form B1: `n_h - n_c`.
    pub fn n_b(&self) -> Option<usize> {
        let m = self.mlph.as_ref()?;
        self.n().checked_sub(m.n_c as usize)
    }

    /// The `Y` family: the table depth, keyed 8 bits = fp8, 16 bits = bf16.
    /// Option (c) at `mlp.h` is in the depth-16 family (spec 10.18 (c8)).
    pub fn fam(&self) -> u8 {
        if self.mlph.is_some() { TYPE_BF16 } else { self.p.q.ty }
    }
    pub fn n(&self) -> usize {
        self.p.n_vars as usize
    }
    pub fn sat(&self) -> bool {
        self.p.q.saturable == 1
    }
    pub fn committed_w(&self) -> bool {
        self.p.w_mode == WMODE_COMMITTED
    }
    /// Limb widths per leg: `g1`, `g2`, then `g3` at a saturable site.
    pub fn legs(&self, rt: u32) -> Vec<Vec<u32>> {
        let r = self.table.r_bits;
        let mut v = vec![range::limb_widths(r, rt), range::limb_widths(r, rt)];
        if self.sat() {
            v.push(range::limb_widths(WB, rt));
        }
        v
    }
    /// Committed limbs per leg.
    pub fn committed_limbs(&self, rt: u32) -> usize {
        self.legs(rt).iter().map(|l| l.len() - 1).sum()
    }
    /// Cast stack slots: `w` (if committed), then the committed limbs.
    pub fn stack_slots(&self, rt: u32) -> usize {
        self.committed_w() as usize + self.committed_limbs(rt) + self.b1.is_some() as usize
    }
    /// DS atoms: `w, L, H, [SP, SN]`, then the committed limbs.
    pub fn n_atoms(&self, rt: u32) -> usize {
        3 + 2 * self.sat() as usize + self.committed_limbs(rt) + 9 * self.b1.is_some() as usize
    }
}

/// The legs `g1, g2, [g3]` of 1.6.3 from the atom values.
pub fn legs_of<T: Field>(sat: bool, w: T, l: T, h: T, sp: T, sn: T) -> Vec<T> {
    if sat {
        let t = T::one() - sp - sn;
        vec![t * (w - l), t * (h - w), sp * (w - l) + sn * (h - w)]
    } else {
        vec![w - l, h - w]
    }
}

/// Every limb value of a leg `g` from its committed limbs (9.1 layout): the
/// top limb is `2^(-RT (k-1)) (g - sum_i 2^(RT i) l_i)`.
pub fn limbs_of<T: Field>(g: T, committed: &[T], rt: u32) -> Vec<T> {
    let two_rt = T::from(2u64).pow([rt as u64]);
    let mut acc = T::zero();
    let mut sc = T::one();
    for &l in committed {
        acc += sc * l;
        sc *= two_rt;
    }
    let mut v = committed.to_vec();
    v.push((g - acc) * sc.inverse().expect("2^k != 0"));
    v
}

/// A layer slice: cast instances and requant heads.
#[derive(Clone, Debug)]
pub struct LayerStmt {
    pub layer: u16,
    /// `RT` (24 in production; test builds may use a smaller one).
    pub rt: u32,
    /// `HidingPolicy` byte (9.1); it sets the hiding class, never a shape.
    pub policy: u8,
    pub casts: Vec<CastInst>,
    pub reqs: Vec<ReqInst>,
    /// The exp heads (row 4), if the slice has any.
    pub exp: Option<ExpLayer>,
    /// C2' (spec 10.7; GF(p^3), open profile): X1 commits every cast `Y`
    /// family as 1 commitment (oracle 2), X3 `Y_lo` and `Y_hi` as 1 (oracle
    /// 3), P2 has 1 main root; their `Y` openings become column claims.
    pub c2p: bool,
    /// `stmt_version` (spec 10.1 S-V): 2 or 3, held by the auditor's
    /// statement, never read from the proof wire.
    pub version: u8,
}

/// One instance in layer table order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Cast(usize),
    /// Exp head `h` (all its blocks).
    Exp(usize),
    Req(usize),
}

/// One tree of an FT batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tree {
    RangeWit {
        inst: usize,
        leg: usize,
        limb: usize,
        rep: usize,
    },
    ReqWit {
        head: usize,
        leg: usize,
        rep: usize,
    },
    CodeWit {
        inst: usize,
        rep: usize,
    },
    /// Form B1 limb tree of `l_limb` (`limb` 0..3, depth `n_b`).
    B1Limb {
        inst: usize,
        limb: usize,
        rep: usize,
    },
    YTab {
        ty: u8,
        rep: usize,
    },
    RangeTab {
        rep: usize,
    },
    /// The `lo` (`hi = false`) or `hi` tree of exp block `(head, block)`.
    ExpWit {
        head: usize,
        block: usize,
        hi: bool,
        rep: usize,
    },
    /// `TabExp` on `Y_lo` (`hi = false`) or `Z0` on `Y_hi`.
    ExpTab {
        hi: bool,
        rep: usize,
    },
}

impl Tree {
    /// A prologue range witness tree of repetition `r`?
    pub fn is_range_wit(&self, r: usize) -> bool {
        matches!(*self, Tree::RangeWit { rep, .. } | Tree::ReqWit { rep, .. } | Tree::B1Limb { rep, .. } if rep == r)
    }
}

/// The H-7 budget of one slot of a commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotBudget {
    pub id: CommitId,
    pub slot: usize,
    /// The slot's own element variables.
    pub n_s: usize,
    /// Distinct disclosed points, plus 2 per FT tree per repetition that
    /// reads the slot at its leaf layer.
    pub m_s: usize,
    /// DS instances with the slot as an atom.
    pub d_s: usize,
    /// The sum of their public degrees `d_i` (a round discloses `d_i`).
    pub deg: usize,
}

impl SlotBudget {
    /// `k (m_s + n_s sum_i d_i) < 2^(n_s)`, `k` the extension degree.
    pub fn ok(&self, k: usize) -> bool {
        let need = (k as u128) * (self.m_s as u128 + self.n_s as u128 * self.deg as u128);
        self.n_s >= 127 || need < 1u128 << self.n_s
    }
    pub fn need(&self, k: usize) -> usize {
        k * (self.m_s + self.n_s * self.deg)
    }
}

impl LayerStmt {
    /// Body order: casts of rows 1-3 (`n1_wide` .. `v`), the exp heads
    /// (row 4), the requant heads (row 7), then the other casts; instance
    /// order inside each part.
    pub fn units(&self) -> Vec<Unit> {
        let early = |i: usize| self.casts[i].p.kind <= cast_kind::V;
        let n = self.casts.len();
        let mut u: Vec<Unit> = (0..n).filter(|&i| early(i)).map(Unit::Cast).collect();
        let nh = self.exp.as_ref().map_or(0, |e| e.heads());
        u.extend((0..nh).map(Unit::Exp));
        u.extend((0..self.reqs.len()).map(Unit::Req));
        u.extend((0..n).filter(|&i| !early(i)).map(Unit::Cast));
        u
    }
    /// Requant leg widths of head `h`.
    pub fn req_widths(&self, h: usize) -> [u32; requant::N_LEGS] {
        self.reqs[h].leg_widths(self.rt)
    }
    /// `W'`: every leg width below `RT` used by the layer.
    pub fn widths(&self) -> Vec<u32> {
        let mut w: Vec<u32> = self
            .casts
            .iter()
            .flat_map(|c| c.legs(self.rt).into_iter().flatten())
            .chain((0..self.reqs.len()).flat_map(|h| self.req_widths(h)))
            .chain(self.casts.iter().filter(|c| c.b1.is_some()).flat_map(|_| b1::LIMB_W))
            .filter(|&b| b < self.rt)
            .collect();
        w.sort_unstable_by(|a, b| b.cmp(a));
        w.dedup();
        w
    }
    /// `Y` families ([`CastInst::fam`]) with at least one instance, fp8
    /// (depth 8) first.
    pub fn families(&self) -> Vec<u8> {
        [TYPE_FP8, TYPE_BF16]
            .into_iter()
            .filter(|t| self.casts.iter().any(|c| c.fam() == *t))
            .collect()
    }
    /// Instances of one family, in instance order.
    pub fn family(&self, ty: u8) -> Vec<usize> {
        (0..self.casts.len())
            .filter(|&i| self.casts[i].fam() == ty)
            .collect()
    }
    /// The auditor-held statement version.
    pub fn stmt_version(&self) -> u8 {
        self.version
    }
    /// Every code table the slice reads, for `global/code_tables`: option
    /// (c) contributes its sub-tables, keyed `(fp8, f, 0)` (spec 9.3).
    pub fn code_tables(&self) -> Vec<&CodeTable> {
        self.casts
            .iter()
            .flat_map(|c| match &c.mlph {
                Some(m) => m.subs.iter().collect::<Vec<_>>(),
                None => vec![&c.table],
            })
            .collect()
    }
    /// Instances of depth `n` (the slots of `C_n`), in body order.
    pub fn code_stack(&self, n: usize) -> Vec<usize> {
        self.units()
            .into_iter()
            .filter_map(|u| match u {
                Unit::Cast(i) if self.casts[i].n() == n => Some(i),
                _ => None,
            })
            .collect()
    }
    /// The columns of C2' `Y` commitment `oracle` in statement order: cast
    /// `Y` by family (fp8 first), instance, pushforward, coordinate; exp
    /// `Y_lo` coordinates, then `Y_hi` (`k` = degree of `E`).
    pub fn c2p_y_cols(&self, oracle: u8, k: usize) -> Vec<(CommitId, usize, u32)> {
        let mut v = Vec::new();
        match (oracle, &self.exp) {
            (C2P_CAST_Y, _) => {
                for ty in self.families() {
                    let n = code_bits_of(ty) as u32;
                    let slots = 2 * self.family(ty).len() * k;
                    v.extend((0..slots).map(|s| (CommitId::Y(ty), s, n)));
                }
            }
            (C2P_EXP_Y, Some(ex)) => {
                v.extend((0..k).map(|s| (CommitId::YLo, s, ex.lb)));
                v.extend((0..k).map(|s| (CommitId::YHi, s, ex.hb)));
            }
            _ => {}
        }
        v
    }
    /// The slots of C2' `Y` commitment `oracle` ([`c2p_pack`]).
    pub fn c2p_layout(&self, oracle: u8, k: usize) -> Vec<ColSlot> {
        c2p_pack(&self.c2p_y_cols(oracle, k))
    }
    /// Distinct cast depths, increasing.
    pub fn cast_depths(&self) -> Vec<usize> {
        let mut d: Vec<usize> = self.casts.iter().map(|c| c.n()).collect();
        d.sort_unstable();
        d.dedup();
        d
    }
    fn group(trees: Vec<(usize, Tree)>) -> Vec<(usize, Vec<Tree>)> {
        let mut depths: Vec<usize> = trees.iter().map(|t| t.0).collect();
        depths.sort_unstable();
        depths.dedup();
        depths
            .into_iter()
            .map(|d| (d, trees.iter().filter(|t| t.0 == d).map(|t| t.1).collect()))
            .collect()
    }
    /// Prologue range witness trees, by depth (B-1 order inside).
    pub fn prologue_trees(&self, reps: usize) -> Vec<(usize, Vec<Tree>)> {
        let mut v = Vec::new();
        for u in self.units() {
            match u {
                Unit::Cast(i) => {
                    let c = &self.casts[i];
                    for (leg, limbs) in c.legs(self.rt).iter().enumerate() {
                        for limb in 0..limbs.len() {
                            for rep in 0..reps {
                                let t = Tree::RangeWit {
                                    inst: i,
                                    leg,
                                    limb,
                                    rep,
                                };
                                v.push((c.n(), t));
                            }
                        }
                    }
                    if let Some(nb) = c.b1.and(c.n_b()) {
                        for limb in 0..b1::LIMB_W.len() {
                            for rep in 0..reps {
                                v.push((nb, Tree::B1Limb { inst: i, limb, rep }));
                            }
                        }
                    }
                }
                Unit::Req(h) => {
                    for leg in 0..requant::N_LEGS {
                        for rep in 0..reps {
                            v.push((self.reqs[h].n(), Tree::ReqWit { head: h, leg, rep }));
                        }
                    }
                }
                Unit::Exp(_) => {}
            }
        }
        Self::group(v)
    }
    /// Epilogue trees, by depth: witness trees in unit order (exp blocks:
    /// `lo` then `hi`), then fp8 Y, bf16 Y, `TabExp`, `Z0`, range.
    pub fn epilogue_trees(&self, reps: usize) -> Vec<(usize, Vec<Tree>)> {
        let mut v = Vec::new();
        for u in self.units() {
            match u {
                Unit::Cast(i) => {
                    for rep in 0..reps {
                        v.push((self.casts[i].n(), Tree::CodeWit { inst: i, rep }));
                    }
                }
                Unit::Exp(head) => {
                    let Some(ex) = self.exp.as_ref() else {
                        continue;
                    };
                    for block in 0..ex.blocks().len() {
                        for hi in [false, true] {
                            for rep in 0..reps {
                                let t = Tree::ExpWit {
                                    head,
                                    block,
                                    hi,
                                    rep,
                                };
                                v.push((ex.n_b(block), t));
                            }
                        }
                    }
                }
                Unit::Req(_) => {}
            }
        }
        for ty in self.families() {
            for rep in 0..reps {
                v.push((code_bits_of(ty), Tree::YTab { ty, rep }));
            }
        }
        if let Some(ex) = &self.exp {
            for (hi, d) in [(false, ex.lb), (true, ex.hb)] {
                for rep in 0..reps {
                    v.push((d as usize, Tree::ExpTab { hi, rep }));
                }
            }
        }
        for rep in 0..reps {
            v.push((self.rt as usize + 1, Tree::RangeTab { rep }));
        }
        Self::group(v)
    }

    /// H-7 budgets of every slot of every commitment, from this schedule
    /// (`k` = degree of `E`). Zero slots and extension cells are not listed.
    pub fn slot_budgets(&self, k: usize, reps: usize) -> Vec<SlotBudget> {
        let r2 = 2 * reps;
        let mut v = Vec::new();
        // `ds`: the degree of each DS instance with the slot as an atom.
        let mut put = |id, slot, n_s, m_s, ds: &[usize]| {
            v.push(SlotBudget {
                id,
                slot,
                n_s,
                m_s,
                d_s: ds.len(),
                deg: ds.iter().sum(),
            })
        };
        for (i, c) in self.casts.iter().enumerate() {
            let legs = c.legs(self.rt);
            // Form B1 raises the DS to degree 3 (spec 11.3 (e5)).
            let cd = [if c.sat() || c.b1.is_some() { 3 } else { 2 }];
            let mut s = 0;
            if c.committed_w() {
                // The final, and each leg's top-limb tree.
                put(CommitId::CastStack(i), s, c.n(), 1 + r2 * legs.len(), &cd);
                s += 1;
            }
            for l in &legs {
                for _ in 0..l.len() - 1 {
                    // The final, its own tree and the leg's top-limb tree.
                    put(CommitId::CastStack(i), s, c.n(), 1 + r2 * 2, &cd);
                    s += 1;
                }
            }
            if let Some(nb) = c.b1.and(c.n_b()) {
                // OH at rho_D; sig, v, t, P_hi, P_lo at rho_hi; l0, l1, l2 at
                // rho_hi and in their own tree (H-7 rows owed by INT, 11.9).
                put(CommitId::CastStack(i), s, c.n(), 1, &cd);
                for k in 0..5 {
                    put(CommitId::B1Blk(i), k, nb, 1, &cd);
                }
                for k in 0..3 {
                    put(CommitId::B1Lmb(i), k, nb, 1 + r2, &cd);
                }
            }
        }
        for n in self.cast_depths() {
            for (s, _) in self.code_stack(n).iter().enumerate() {
                // The `zeta` opening and the `c` tree.
                put(CommitId::Code(n), s, n, 1 + r2, &[]);
            }
        }
        for h in 0..self.reqs.len() {
            let n = self.reqs[h].n();
            // Trees: sigma in A'_hi, B'_hi; m_lo, m_hi in own, A'_hi, B'_hi;
            // A'_lo in own, A'_hi; B'_lo in own, B'_hi.
            for (s, trees) in [2usize, 3, 3, 2, 2].into_iter().enumerate() {
                put(CommitId::Req(h), s, n, 1 + r2 * trees, &[3]);
            }
        }
        for ty in self.families() {
            let slots = 2 * self.family(ty).len() * k;
            for s in 0..slots {
                // 2 slot_vals points and the table tree; 1 DS (X7).
                put(CommitId::Y(ty), s, code_bits_of(ty), 2 + r2, &[2]);
            }
        }
        if let Some(ex) = &self.exp {
            for h in 0..ex.heads() {
                for b in 0..ex.blocks().len() {
                    let (id, n) = (CommitId::ExpBlock(h, b), ex.n_b(b));
                    // lo, hi: the final, the zeta opening and the own tree.
                    put(id, 0, n, 2 + r2, &[exp::EXP_DEGREE]);
                    put(id, 1, n, 2 + r2, &[exp::EXP_DEGREE]);
                    // att: the final.
                    put(id, 2, n, 1, &[exp::EXP_DEGREE]);
                }
            }
            // Every smax_b final and the X0 final.
            put(CommitId::Smax, 0, ex.n_smax(), ex.nb() + 1, &[2]);
            for s in 0..k {
                // 2 slot_vals points and the table tree; Y_lo is a DS atom.
                put(CommitId::YLo, s, ex.lb as usize, 2 + r2, &[2]);
                put(CommitId::YHi, s, ex.hb as usize, 2 + r2, &[]);
            }
        }
        // The opening and the range table tree.
        put(CommitId::Mr, 0, self.rt as usize + 1, 1 + r2, &[]);
        v
    }
}

/// The incoming claim `(r_out, y)` of one instance (cast or requant).
#[derive(Clone, Debug)]
pub struct CastClaim<C> {
    pub r_out: Vec<C>,
    pub y: C,
}

/// The body DS of one instance (cast C3-C4, requant Q3-Q4).
#[derive(Clone, Debug)]
pub struct CastBodyProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

/// One inner-product DS of a type (X7) and its `Y` slot values.
#[derive(Clone, Debug)]
pub struct IpProof<C> {
    pub rounds: Vec<Vec<C>>,
    /// `Y1_i, Y2_i` per instance of the type.
    pub finals: Vec<C>,
    /// Every non-zero `Y` slot at the DS end, in slot order.
    pub slot_vals: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct LayerProof<C> {
    pub prologue: Vec<FtBatchProof<C>>,
    pub casts: Vec<CastBodyProof<C>>,
    pub reqs: Vec<CastBodyProof<C>>,
    /// Per type of [`LayerStmt::families`].
    pub y_roots: Vec<Root>,
    pub epilogue: Vec<FtBatchProof<C>>,
    /// Per type: the `Y` slot values at `zeta(m)`.
    pub y_vals_zeta: Vec<Vec<C>>,
    pub ip: Vec<IpProof<C>>,
    /// The exp heads and their epilogue part (if the slice has exp).
    pub exp: Option<ExpProof<C>>,
    /// Statement version 4 (spec 11.9b (a)): every FT batch as 1 stacked
    /// batch, prologue batches then epilogue batches; `prologue` and
    /// `epilogue` are then empty. Empty below version 4.
    pub stacks: Vec<StackProof<C>>,
}

/// The claims a layer emits: `w~(rho_D)` per cast (C6; the caller applies
/// the public scale), `num~(rho_D)` per requant head (Q5), and the score
/// claim `v5` per exp block (E5, `h` then `b`; the caller subtracts the
/// causal mask MLE and applies `c_inv`).
#[derive(Clone, Debug)]
pub struct LayerOut<C> {
    pub casts: Vec<EvalClaim<C>>,
    pub reqs: Vec<EvalClaim<C>>,
    pub scores: Vec<EvalClaim<C>>,
}

/// What C4 leaves for the epilogue.
#[derive(Clone)]
struct BodyOut<C> {
    rho: Vec<C>,
    w: C,
    l: C,
    h: C,
    sp: C,
    sn: C,
    /// Form B1: the DS final of `t`, the `POW` claim value (11.3 (e6)).
    pow: Option<C>,
}

/// `sum_j eq(s, j) v_j` over `2^s.len()` slots (missing slots are 0).
fn slot_combine<C: ChallengeField>(s: &[C], v: &[C]) -> C {
    let mut acc = C::zero();
    for (j, &vj) in v.iter().enumerate() {
        let mut e = C::one();
        for (b, &sb) in s.iter().enumerate() {
            e *= if (j >> b) & 1 == 1 { sb } else { C::one() - sb };
        }
        acc += e * vj;
    }
    acc
}

/// A `Y` opening at `rho` with slot values `vals`. Under `c2p` the slot
/// point is still drawn (the transcript moves only at X1 and X3) and each
/// column is 1 claim on its C2' commitment with its own value.
pub(crate) fn open_y<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    st: &LayerStmt,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    if !st.c2p {
        return open_stack(id, st.policy, rho, vals, ch, pcs, site);
    }
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(vals.len()));
    let o = c2p_oracle(id);
    let cols: Vec<ColSlot> = st
        .c2p_layout(o, C::DEGREE)
        .into_iter()
        .filter(|s| s.id == id)
        .collect();
    if cols.len() != vals.len() {
        return reject(Site::ProofShape);
    }
    let mut ok = true;
    for s in &cols {
        if s.log_size as usize != rho.len() {
            return reject(Site::ProofShape);
        }
        ok &= pcs.claim(o, s, rho, vals[s.slot]);
    }
    check(site, ok)
}

/// Squeeze the slot point and open a stack at `rho`.
fn open_stack<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    id: CommitId,
    policy: u8,
    rho: &[C],
    vals: &[C],
    ch: &mut F,
    pcs: &mut P,
    site: Site,
) -> Option<()> {
    let sigma = ceil_log2(vals.len());
    let s: Vec<C> = challenges(ch, SC_SLOT_POINT, sigma);
    let value = slot_combine(&s, vals);
    let mut pt = rho.to_vec();
    pt.extend_from_slice(&s);
    pt.extend(std::iter::repeat_n(C::zero(), zero_ext(rho.len() + sigma)));
    check(site, pcs.open(id, hides(id, policy), &pt, value))
}

/// `Y~ = sum_c X^c v_c` for each run of `k` slot values.
fn combine_coords<C: ChallengeField>(v: &[C]) -> Vec<C> {
    v.chunks_exact(C::DEGREE)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(C::zero(), |a, (i, &x)| a + C::basis(i) * x)
        })
        .collect()
}

/// `sum P_t / Q_t`.
fn frac_sum<C: ChallengeField>(pq: &[[C; 2]]) -> Option<C> {
    // N / D with one inverse: `N/D + p/q = (N q + p D) / (D q)`; D is 0 iff some Q_t is 0 (then `None`, as the
    // per-term inverse gave).
    let (mut n, mut d) = (C::zero(), C::one());
    for r in pq {
        n = n.mul_fast(r[1]) + r[0].mul_fast(d);
        d = d.mul_fast(r[1]);
    }
    Some(n.mul_fast(d.inverse()?))
}

#[cfg(test)]
mod frac_sum_tests {
    use super::*;
    use crate::goldilocks::{Goldilocks2, Goldilocks3};
    use ark_ff::UniformRand;
    use ark_std::rand::SeedableRng;

    fn frac_sum_ref<C: ChallengeField>(pq: &[[C; 2]]) -> Option<C> {
        let mut s = C::zero();
        for r in pq {
            s += r[0] * r[1].inverse()?;
        }
        Some(s)
    }

    fn run<C: ChallengeField + UniformRand>() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C81);
        for n in [0usize, 1, 2, 3, 8, 64, 257] {
            let mut pq: Vec<[C; 2]> = (0..n).map(|_| [C::rand(&mut rng), C::rand(&mut rng)]).collect();
            assert_eq!(frac_sum(&pq), frac_sum_ref(&pq), "n={n}");
            assert!(n == 0 || frac_sum(&pq).is_some());
            if n > 0 {
                pq[n / 2][1] = C::zero();
                assert_eq!(frac_sum(&pq), None);
                assert_eq!(frac_sum_ref(&pq), None);
                pq[n / 2][0] = C::zero(); // 0 / 0 is still refused
                assert_eq!(frac_sum(&pq), None);
            }
        }
    }

    #[test]
    fn frac_sum_equals_the_per_term_inverse_form() {
        run::<Goldilocks3>();
        run::<Goldilocks2>();
    }
}

/// Prologue outputs: the range challenges and every leaf claim.
struct Prologue<C> {
    mu: Vec<C>,
    gam: Vec<C>,
    leaf: Vec<(Tree, [C; 2], [C; 2])>,
    zeta: Vec<(usize, Vec<C>)>,
}

impl<C: ChallengeField> Prologue<C> {
    /// C2 / Q1: `lambda_t = gamma_R - mu_R b_t - q_t~` per tree `t` (widths
    /// `ws`), equal over repetitions, with `p_t~ = 1`.
    fn lambdas(&self, ws: &[u32], tree: impl Fn(usize, usize) -> Tree) -> Option<Vec<C>> {
        let mut out = Vec::with_capacity(ws.len());
        for (t, &b) in ws.iter().enumerate() {
            let mut lam: Option<C> = None;
            for rep in 0..self.mu.len() {
                let want = tree(t, rep);
                let Some((_, _, lf)) = self.leaf.iter().find(|x| x.0 == want) else {
                    return reject(Site::ProofShape);
                };
                check(Site::RangeLeafP, lf[0] == C::one())?;
                let l = self.gam[rep] - self.mu[rep] * embed::<C>(b as i128) - lf[1];
                if let Some(prev) = lam {
                    check(Site::RangeRepsEqual, prev == l)?;
                }
                lam.get_or_insert(l);
            }
            out.push(lam?);
        }
        Some(out)
    }
    fn zeta(&self, n: usize) -> Option<&Vec<C>> {
        match self.zeta.iter().find(|z| z.0 == n) {
            Some((_, z)) => Some(z),
            None => reject(Site::ProofShape),
        }
    }
}

/// Requant body Q0-Q5 of head `h`; returns the `num` claim.
fn verify_req_body<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    h: usize,
    cl: &CastClaim<C>,
    bp: &CastBodyProof<C>,
    pro: &Prologue<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<EvalClaim<C>> {
    let ri = &st.reqs[h];
    let n = ri.n();
    if !dropped(UnitKind::Req, h) {
        ch.absorb(REQ_PARAMS, &ri.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(REQ_CLAIM, &cb);
    }
    let ws = st.req_widths(h);
    let lambda = pro.lambdas(&ws, |leg, rep| Tree::ReqWit { head: h, leg, rep })?;
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, requant::N_LEGS + 2);
    let (delta, nu, eps) = (&bt[..requant::N_LEGS], bt[6], bt[7]);
    let two_out = pow2::<C>(ri.p.out_frac as i64);
    let claim = delta
        .iter()
        .zip(&lambda)
        .fold(C::zero(), |a, (d, l)| a + *d * *l)
        + eps * two_out * cl.y;
    let (rho, fin) = verify_rounds(claim, n, 3, &bp.rounds, ch)?;
    if bp.finals.len() != requant::N_ATOMS {
        return reject(Site::ProofShape);
    }
    absorb_ext(ch, SC_FINALS, &bp.finals);
    let a = &bp.finals;
    let (sg, mlo, mhi, alo, blo, z) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let (d, dh) = ri.d_at(&rho)?;
    let gs = req_legs(st.rt, sg, mlo, mhi, alo, blo, z, d, dh);
    let lin = delta
        .iter()
        .zip(&gs)
        .fold(C::zero(), |acc, (dt, g)| acc + *dt * *g);
    let m = mlo + pow2::<C>(st.rt as i64) * mhi;
    let f = eq_eval(pro.zeta(n)?, &rho)? * lin
        + nu * eq_eval(&tau, &rho)? * sg * (sg - C::one())
        + eps * eq_eval(&cl.r_out, &rho)? * (C::one() - sg - sg) * m;
    check(Site::ReqFinal, f == fin)?;
    let mut vals = a[..requant::N_SLOTS].to_vec();
    vals.resize(8, C::zero());
    open_stack(
        CommitId::Req(h),
        st.policy,
        &rho,
        &vals,
        ch,
        pcs,
        Site::ReqOpen,
    )?;
    let scale = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
    Some(EvalClaim {
        point: rho,
        value: z * scale,
    })
}

/// Option (c) at `mlp.h` (spec v1.3.5 10.18 (c0)-(c4), 1.3 rows 11 and 14),
/// before any challenge: rule L6' (a P1 ledger row), then, right after the
/// `hfracs`, `F` and each `f_b` in `[10, 53]` by name, then the instance.
pub fn screen_mlph(c: &CastInst) -> Option<()> {
    let Some(m) = &c.mlph else {
        return Some(());
    };
    check(Site::MlpHRow, c.p.wide_frac == m.h_an)?;
    if let Some(b) = &c.b1 {
        return screen_b1(c, m, b);
    }
    let n = c.p.n_vars;
    let blocks = n.checked_sub(m.n_c).filter(|&b| b < 32).map(|b| 1usize << b);
    if blocks != Some(m.hfracs.len()) {
        return reject(Site::Statement);
    }
    let dom = CAST_FRAC_MIN..=CAST_FRAC_MAX;
    check(Site::MlpHFracF, dom.contains(&m.f_max()))?;
    check(Site::MlpHBlockFrac, m.hfracs.iter().all(|&f| f >= CAST_FRAC_MIN))?;
    let rows_ok = c.table.rows.len() == 1 << MLPH_TABLE_BITS && m.fset.len() * 256 <= c.table.rows.len();
    if !m.in_domain() || c.p.q.f != m.f_max() || !c.p.site_ok_at(STMT_V3) || !rows_ok {
        return reject(Site::Statement);
    }
    Some(())
}

/// Form B1 (spec 11.3 (e1), (e2)), after P1 and before any challenge: the 3
/// ledger screens, each by name, then the instance: no block fracs, the
/// table of `[F_lo, F]`, at least 1 block variable.
fn screen_b1(c: &CastInst, m: &MlpH, b: &B1Form) -> Option<()> {
    super::b1::screen_hfrac_range(b.f_lo, b.f)?;
    let n_b = c.n_b().filter(|&nb| nb >= 1 && nb < 32);
    let fset_ok = b.f.checked_sub(b.f_lo).is_some_and(|d| m.fset.len() == d as usize + 1) && m.f_max() == b.f;
    let rows_ok = c.table.rows.len() == 1 << MLPH_TABLE_BITS;
    if n_b.is_none() || !m.hfracs.is_empty() || !m.jb.is_empty() || !fset_ok || !m.in_domain() || !rows_ok {
        return reject(Site::Statement);
    }
    if c.p.q.f != b.f || !c.p.site_ok_at(STMT_V3) {
        return reject(Site::Statement);
    }
    Some(())
}

/// The cast site rules of the auditor-held statement version, before any
/// challenge. Option (c) first (its named refusals). Version 3: exactly 1
/// option (c) `mlp.h` and every other instance on the version 3 registry
/// (`StmtVerForm`); version 2: no option (c) (`StmtVersion`).
pub(crate) fn screen_casts(st: &LayerStmt) -> Option<()> {
    let sv = st.stmt_version();
    check(Site::StmtVersion, sv == STMT_V2 || zkml_verifier::fasr_next::base_version(sv) == STMT_V3 || zkml_verifier::fasr_next::base_version(sv) == STMT_V4)?;
    // The SiLU arm (11.2): the table at the version-4 gate only; a port
    // lookup at version 4 (no table) or a table elsewhere is "SiLU arm
    // mismatch" (site `StmtVerForm`); the digest is the auditor's (`Statement`).
    if zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 {
        let arm_ok = |c: &CastInst| c.silu.is_some() == (zkml_verifier::fasr_next::base_version(sv) == STMT_V4 && c.p.kind == cast_kind::GATE);
        check(Site::StmtVerForm, st.casts.iter().all(arm_ok))?;
    }
    for c in &st.casts {
        if let Some(t) = &c.silu {
            check(
                Site::Statement,
                t.rank.len() == 256 && crate::stmt_v13::silu_digest(&t.rank) == t.digest,
            )?;
        }
    }
    // Option (c) is the version-3 form, B1 the version-4 form (spec 11.1).
    let (v4, opt_c) = (zkml_verifier::fasr_next::base_version(sv) == STMT_V4, |c: &CastInst| c.mlph.is_some() && c.b1.is_none());
    if zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 {
        check(Site::StmtVerForm, !st.casts.iter().any(|c| if v4 { opt_c(c) } else { c.b1.is_some() }))?;
    }
    for c in &st.casts {
        screen_mlph(c)?;
    }
    // The B1 limb trees are 24, 24 and 14 bits wide: they need RT = 24.
    if st.casts.iter().any(|c| c.b1.is_some()) && st.rt != range::RT {
        return reject(Site::Statement);
    }
    let nh = st.casts.iter().filter(|c| c.mlph.is_some()).count();
    if sv == STMT_V2 {
        check(Site::StmtVersion, nh == 0)?;
    }
    let plain_bad = |c: &CastInst| {
        c.mlph.is_none() && (!c.p.site_ok_at(sv) || (zkml_verifier::fasr_next::base_version(sv) >= STMT_V3 && c.p.kind == cast_kind::H))
    };
    if zkml_verifier::fasr_next::base_version(sv) == STMT_V3 || zkml_verifier::fasr_next::base_version(sv) == STMT_V4 {
        let v2_form = st.casts.iter().any(plain_bad);
        check(Site::StmtVerForm, nh >= 1 && !v2_form)?;
    }
    if nh > 1 || st.casts.iter().any(plain_bad) {
        return reject(Site::Statement);
    }
    Some(())
}

/// Statement screen, before any challenge.
fn screen<C: ChallengeField>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    reps: usize,
) -> Option<()> {
    let nc = st.casts.len();
    // An empty slice is refused; a requant-only slice (one plug point) is not.
    let empty = nc == 0 && st.exp.is_none() && st.reqs.is_empty();
    if !rt_ok(st.rt) || empty {
        return reject(Site::Statement);
    }
    screen_casts(st)?;
    if commit_ids(st).is_none() {
        return reject(Site::Statement);
    }
    // C2' only at GF(p^3), never under a hiding policy, and with a cast
    // family and an exp head: oracles 2 and 3 carry claims (spec 10.7).
    if st.c2p && (C::DEGREE != 3 || st.policy != 0 || st.families().is_empty() || st.exp.is_none()) {
        return reject(Site::Statement);
    }
    for (h, ri) in st.reqs.iter().enumerate() {
        if ri.p.head as usize != h {
            return reject(Site::Statement);
        }
        match ri.screen_at(st.rt, !TEST_BUILD, st.version) {
            Ok(()) => {}
            Err(ReqRefusal::Params) => return reject(Site::ReqParams),
            Err(ReqRefusal::Denom) => return reject(Site::ReqDenom),
            Err(ReqRefusal::FracOrder) => check(Site::ReqFracOrder, false)?,
        }
    }
    let bad = |cs: &[CastClaim<C>], ns: &mut dyn Iterator<Item = usize>| {
        cs.iter().any(|c| Some(c.r_out.len()) != ns.next())
    };
    if claims.len() != nc
        || req_claims.len() != st.reqs.len()
        || bad(claims, &mut st.casts.iter().map(|c| c.n()))
        || bad(req_claims, &mut st.reqs.iter().map(|r| r.n()))
    {
        return reject(Site::Statement);
    }
    match &st.exp {
        Some(ex) => {
            ex.screen()?;
            let wrong_d = |h: usize| st.reqs[h].d != ex.d_rows(h);
            if exp_claims.len() != ex.heads()
                || exp_claims.iter().any(|c| c.r_out.len() != 2 * ex.log_s)
                || (!st.reqs.is_empty()
                    && (st.reqs.len() != ex.heads() || (0..ex.heads()).any(wrong_d)))
            {
                return reject(Site::Statement);
            }
        }
        None if !exp_claims.is_empty() => return reject(Site::Statement),
        None => {}
    }
    for b in st.slot_budgets(C::DEGREE, reps) {
        if hides(b.id, st.policy) {
            check(Site::HidingBudget, b.ok(C::DEGREE))?;
        }
    }
    Some(())
}

/// [`screen`] without the incoming claims (the staged verifier checks each
/// claim's arity when its unit runs).
fn screen_stmt<C: ChallengeField>(st: &LayerStmt, reps: usize) -> Option<()> {
    let nc = st.casts.len();
    let empty = nc == 0 && st.exp.is_none() && st.reqs.is_empty();
    if !rt_ok(st.rt) || empty {
        return reject(Site::Statement);
    }
    screen_casts(st)?;
    if commit_ids(st).is_none() {
        return reject(Site::Statement);
    }
    // C2' only at GF(p^3), never under a hiding policy, and with a cast
    // family and an exp head: oracles 2 and 3 carry claims (spec 10.7).
    if st.c2p && (C::DEGREE != 3 || st.policy != 0 || st.families().is_empty() || st.exp.is_none()) {
        return reject(Site::Statement);
    }
    for (h, ri) in st.reqs.iter().enumerate() {
        if ri.p.head as usize != h {
            return reject(Site::Statement);
        }
        match ri.screen_at(st.rt, !TEST_BUILD, st.version) {
            Ok(()) => {}
            Err(ReqRefusal::Params) => return reject(Site::ReqParams),
            Err(ReqRefusal::Denom) => return reject(Site::ReqDenom),
            Err(ReqRefusal::FracOrder) => check(Site::ReqFracOrder, false)?,
        }
    }
    if let Some(ex) = &st.exp {
        ex.screen()?;
        let wrong_d = |h: usize| st.reqs[h].d != ex.d_rows(h);
        if !st.reqs.is_empty() && (st.reqs.len() != ex.heads() || (0..ex.heads()).any(wrong_d)) {
            return reject(Site::Statement);
        }
    }
    for b in st.slot_budgets(C::DEGREE, reps) {
        if hides(b.id, st.policy) {
            check(Site::HidingBudget, b.ok(C::DEGREE))?;
        }
    }
    Some(())
}

/// Phase-1 commitment ids of the slice (spec 1.3, 9.1): `l << 16 | pos`,
/// `pos` counting the commitments in table order from 0. From the statement
/// alone, so the verifier names every P2 root; `None` past 2^16 positions.
pub fn commit_ids(st: &LayerStmt) -> Option<Vec<(CommitId, u32)>> {
    let mut v: Vec<CommitId> = Vec::new();
    let nh = st.exp.as_ref().map_or(0, |e| e.heads());
    for u in st.units() {
        match u {
            Unit::Exp(h) => {
                let nbh = st.exp.as_ref()?.blocks().len();
                v.extend((0..nbh).map(|b| CommitId::ExpBlock(h, b)));
                if h + 1 == nh {
                    v.push(CommitId::Smax);
                }
            }
            Unit::Cast(i) if st.casts[i].b1.is_some() => {
                v.extend([CommitId::CastStack(i), CommitId::B1Blk(i), CommitId::B1Lmb(i)])
            }
            Unit::Cast(i) if st.casts[i].stack_slots(st.rt) > 0 => v.push(CommitId::CastStack(i)),
            Unit::Cast(_) => {}
            Unit::Req(h) => v.push(CommitId::Req(h)),
        }
    }
    v.extend(st.cast_depths().into_iter().map(CommitId::Code));
    v.push(CommitId::Mr);
    if v.len() > 1 << 16 {
        return None;
    }
    let l16 = (st.layer as u32) << 16;
    Some(v.into_iter().enumerate().map(|(pos, id)| (id, l16 | pos as u32)).collect())
}

/// The P2 root ids the O-14 guard waits for: every phase-1 id, or under
/// C2' the 1 main root.
fn p2_ids(st: &LayerStmt) -> Option<Vec<u32>> {
    if st.c2p {
        return Some(vec![c2p_main_frame_id(st.layer)?]);
    }
    Some(commit_ids(st)?.into_iter().map(|x| x.1).collect())
}

/// The O-14 rules of one layer slice.
pub fn order_rules(st: &LayerStmt) -> OrderRules {
    // Under C2' every family shares 1 root, and Y_lo, Y_hi share 1.
    let (cast_ls_roots, exp_roots) = match st.c2p {
        true => (st.families().len().min(1), 1),
        false => (st.families().len(), 2),
    };
    let ex = st.exp.as_ref();
    OrderRules {
        p2: None,
        needs_denom: ex.is_some() || !st.reqs.is_empty(),
        hfracs: st
            .casts
            .iter()
            .find_map(|c| c.mlph.as_ref().filter(|_| c.b1.is_none()))
            .map(|m| m.payload(st.layer)),
        cast_ls_roots,
        all_ls_roots: cast_ls_roots + exp_roots * ex.is_some() as usize,
        nb: ex.map_or(0, |e| e.nb()),
        nbh: ex.map_or(0, |e| e.blocks().len()),
        msc: false,
    }
}

/// Verify a slice without exp heads (see [`verify_layer`]).
pub fn verify_cast_layer<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<LayerOut<C>> {
    verify_layer(st, claims, req_claims, &[], pr, ch, pcs)
}

/// Verify one layer slice. `claims[i]` is cast `i`'s incoming claim,
/// `req_claims[h]` requant head `h`'s and `exp_claims[h]` exp head `h`'s
/// dense claim `(r_e, v)`. The caller has absorbed P1-P3 (every root,
/// `exp/denom`, `global/code_tables`). The chain runs under an O-14 guard.
pub fn verify_layer<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
) -> Option<LayerOut<C>> {
    let mut none = |_: BodyEvent<'_, C>, _: &mut dyn FsChain| Some(());
    verify_layer_hooked(st, claims, req_claims, exp_claims, pr, ch, pcs, &mut none)
}

/// A claim the body emits (C6, Q5, E5), handed to the caller's binder at
/// once, on the chain, before the next unit draws a challenge.
#[derive(Clone, Copy, Debug)]
pub enum BodyEvent<'a, C> {
    Cast(usize, &'a EvalClaim<C>),
    Req(usize, &'a EvalClaim<C>),
    ExpBlock(usize, usize, &'a EvalClaim<C>),
}

/// The caller's binders: run one on each emitted claim; `None` refuses.
pub type BodyHook<'a, C> = &'a mut dyn FnMut(BodyEvent<'_, C>, &mut dyn FsChain) -> Option<()>;

/// [`verify_layer`] with a binder for every emitted claim, run in place.
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_hooked<C: ChallengeField, F: FsChain, P: Pcs<C>>(
    st: &LayerStmt,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    pr: &LayerProof<C>,
    ch: &mut F,
    pcs: &mut P,
    hook: BodyHook<'_, C>,
) -> Option<LayerOut<C>> {
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    screen(st, claims, req_claims, exp_claims, reps)?;
    let mut v = LayerV::begin(st, pr, ch)?;
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                let c6 = v.cast(i, &claims[i], pcs)?;
                hook(BodyEvent::Cast(i, &c6), v.chain())?;
            }
            Unit::Req(h) => {
                let q5 = v.req(h, &req_claims[h], pcs)?;
                hook(BodyEvent::Req(h, &q5), v.chain())?;
            }
            Unit::Exp(h) => {
                let mut blk = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                    hook(BodyEvent::ExpBlock(h, b, c), ch)
                };
                v.exp_head(h, &exp_claims[h], pcs, &mut blk)?;
            }
        }
    }
    v.finish(pcs)
}

/// A statement or proof that a staged verifier borrows or shares.
pub enum Held<'a, T> {
    Ref(&'a T),
    Arc(std::sync::Arc<T>),
}

impl<T> std::ops::Deref for Held<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Held::Ref(r) => r,
            Held::Arc(a) => a,
        }
    }
}

/// A layer whose P2 ran at `v_p2` under the O-14 guard (see [`LayerV::p2`]);
/// the guard stays on the chain until [`LayerV::finish`].
pub struct LayerP2<'a, F: FsChain> {
    st: Held<'a, LayerStmt>,
    g: OrderGuard<'a, F>,
}

impl<'a, F: FsChain> LayerP2<'a, F> {
    /// The guarded chain between P2 and the first unit.
    pub fn chain(&mut self) -> &mut dyn FsChain {
        &mut self.g
    }

    /// Proof shape and the prologue, at the first unit.
    pub fn begin<C: ChallengeField>(self, pr: &'a LayerProof<C>) -> Option<LayerV<'a, C, F>> {
        LayerV::prologue(self.st, Held::Ref(pr), self.g)
    }

    /// [`LayerP2::begin`] on a shared proof (the layer then owns its data).
    pub fn begin_shared<C: ChallengeField>(self, pr: std::sync::Arc<LayerProof<C>>) -> Option<LayerV<'a, C, F>> {
        LayerV::prologue(self.st, Held::Arc(pr), self.g)
    }
}

/// One layer verified in stages (spec 1.2.1 LayerCtx and EpilogueSink): the
/// prologue at [`LayerV::begin`], each body unit when its incoming claim
/// arrives (in the order the caller fixes, each unit once), the epilogue at
/// [`LayerV::finish`], which reads every unit's record in table order.
pub struct LayerV<'a, C: ChallengeField, F: FsChain> {
    st: Held<'a, LayerStmt>,
    pr: Held<'a, LayerProof<C>>,
    g: OrderGuard<'a, F>,
    reps: usize,
    pro: Prologue<C>,
    cast_cl: Vec<Option<CastClaim<C>>>,
    body: Vec<Option<BodyOut<C>>>,
    req_out: Vec<Option<EvalClaim<C>>>,
    exp_out: Vec<Option<Vec<BlockOut<C>>>>,
    scores: Vec<Vec<EvalClaim<C>>>,
}

impl<'a, C: ChallengeField, F: FsChain> LayerV<'a, C, F> {
    /// Statement screen, proof shape and the prologue (1.5.5). The caller
    /// has absorbed P1-P3. The chain runs under an O-14 guard until finish.
    pub fn begin(st: &'a LayerStmt, pr: &'a LayerProof<C>, ch: &'a mut F) -> Option<Self> {
        Self::begin_with(st, pr, ch, None)
    }

    /// [`LayerV::begin`] with the caller's P2 (every root, `exp/denom`,
    /// `global/code_tables`) run through the O-14 guard, which then holds
    /// `rg/mu` until every id of [`commit_ids`] was absorbed (spec 2.4).
    pub fn begin_with_p2(
        st: &'a LayerStmt,
        pr: &'a LayerProof<C>,
        ch: &'a mut F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<Self> {
        Self::begin_with(st, pr, ch, Some(p2))
    }

    /// P2 at its own place (spec 2.5 `v_p2`), before any challenge that
    /// depends on it: the statement screen, then the caller's P2 through the
    /// O-14 guard. [`LayerP2::begin`] runs the prologue later, at the first
    /// unit; the guard refuses any squeeze on the chain before P2 is whole.
    pub fn p2(
        st: &'a LayerStmt,
        ch: &'a mut F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        let rules = Self::p2_rules(st)?;
        Self::p2_on(Held::Ref(st), OrderGuard::new(ch, rules), p2)
    }

    /// [`LayerV::p2`] on a shared statement and an owned chain handle, so
    /// the returned state borrows nothing.
    pub fn p2_shared(
        st: std::sync::Arc<LayerStmt>,
        ch: F,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        let rules = Self::p2_rules(&st)?;
        Self::p2_on(Held::Arc(st), OrderGuard::owned(ch, rules), p2)
    }

    fn p2_rules(st: &LayerStmt) -> Option<OrderRules> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        screen_stmt::<C>(st, reps)?;
        let mut rules = order_rules(st);
        rules.p2 = Some(p2_ids(st)?);
        Some(rules)
    }

    fn p2_on(
        st: Held<'a, LayerStmt>,
        mut g: OrderGuard<'a, F>,
        p2: &mut dyn FnMut(&mut dyn FsChain),
    ) -> Option<LayerP2<'a, F>> {
        p2(&mut g);
        Some(LayerP2 { st, g })
    }

    fn begin_with(
        st: &'a LayerStmt,
        pr: &'a LayerProof<C>,
        ch: &'a mut F,
        p2: Option<&mut dyn FnMut(&mut dyn FsChain)>,
    ) -> Option<Self> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        screen_stmt::<C>(st, reps)?;
        let mut rules = order_rules(st);
        if p2.is_some() {
            rules.p2 = Some(p2_ids(st)?);
        }
        let mut g = OrderGuard::new(ch, rules);
        if let Some(p2) = p2 {
            p2(&mut g);
        }
        Self::prologue(Held::Ref(st), Held::Ref(pr), g)
    }

    /// Proof shape and the prologue (1.5.5) on the guarded chain `g`.
    fn prologue(hst: Held<'a, LayerStmt>, hpr: Held<'a, LayerProof<C>>, mut g: OrderGuard<'a, F>) -> Option<Self> {
        let reps = if C::DEGREE == 2 { 2 } else { 1 };
        let ch = &mut g;
        let (st, pr) = (&*hst, &*hpr);
        let nc = st.casts.len();
        let fams = st.families();
        let pro_t = st.prologue_trees(reps);
        let epi = st.epilogue_trees(reps);
        let stacked = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        let shape_ft = if stacked {
            pr.prologue.is_empty() && pr.epilogue.is_empty() && pr.stacks.len() == pro_t.len() + epi.len()
        } else {
            pr.stacks.is_empty() && pr.prologue.len() == pro_t.len() && pr.epilogue.len() == epi.len()
        };
        if !shape_ft
            || pr.casts.len() != nc
            || pr.reqs.len() != st.reqs.len()
            || pr.y_roots.len() != fams.len()
            || pr.y_vals_zeta.len() != fams.len()
            || pr.ip.len() != fams.len()
            || pr.exp.is_some() != st.exp.is_some()
        {
            return reject(Site::ProofShape);
        }
        if let (Some(ex), Some(ep)) = (&st.exp, &pr.exp) {
            if ep.heads.len() != ex.heads() {
                return reject(Site::ProofShape);
            }
        }
        // C2': 1 X1 root and 1 X3 root, repeated in the proof; unequal
        // copies are refused before the first challenge.
        if st.c2p {
            let x1 = pr.y_roots.iter().all(|r| *r == pr.y_roots[0]);
            let x3 = pr.exp.as_ref().map_or(true, |ep| ep.epi.y_lo_root == ep.epi.y_hi_root);
            if !(x1 && x3) {
                return reject(Site::ProofShape);
            }
        }

        // ---- prologue (1.5.5): mu, gamma, then the range witness batches
        let mu: Vec<C> = challenges(ch, RG_MU, reps);
        let gam: Vec<C> = challenges(ch, RG_GAMMA, reps);
        let mut pro = Prologue {
            mu,
            gam,
            leaf: Vec::new(),
            zeta: Vec::new(),
        };
        for (bi, (d, trees)) in pro_t.iter().enumerate() {
            // Every prologue tree is a range witness: numerator 1 is public.
            let (out, roots) = if stacked {
                let b = &pr.stacks[bi];
                (verify_ft_stacked(trees.len(), *d, b, &|_, _| Public::Num(C::one()), ch)?, b.roots.clone())
            } else {
                let b = &pr.prologue[bi];
                (verify_ft_batch(trees.len(), *d, b, ch)?, b.roots.clone())
            };
            for (k, t) in trees.iter().enumerate() {
                pro.leaf.push((*t, roots[k], out.leaves[k]));
            }
            pro.zeta.push((*d, out.zeta));
        }

        let (nc, nr) = (st.casts.len(), st.reqs.len());
        let nh = st.exp.as_ref().map_or(0, |e| e.heads());
        Some(LayerV {
            st: hst,
            pr: hpr,
            g,
            reps,
            pro,
            cast_cl: vec![None; nc],
            body: vec![None; nc],
            req_out: vec![None; nr],
            exp_out: vec![None; nh],
            scores: vec![Vec::new(); nh],
        })
    }

    /// The guarded chain, for a binder that runs between units.
    pub fn chain(&mut self) -> &mut dyn FsChain {
        &mut self.g
    }

    /// Cast `i`, C0-C5 on its incoming claim; returns the C6 claim.
    pub fn cast<P: Pcs<C>>(
        &mut self,
        i: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
    ) -> Option<EvalClaim<C>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let ok = i < st.casts.len() && self.body[i].is_none();
        if !ok || cl.r_out.len() != st.casts[i].n() {
            return reject(Site::Statement);
        }
        if st.casts[i].b1.is_some() {
            return self.cast_b1(i, cl, pcs);
        }
        let (pro, ch) = (&self.pro, &mut self.g);
        let inst = &st.casts[i];
        let n = inst.n();
        if !dropped(UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        // C2: lambda_t per limb tree, equal over repetitions.
        let legs = inst.legs(st.rt);
        let ws: Vec<u32> = legs.iter().flatten().copied().collect();
        let flat: Vec<(usize, usize)> = legs
            .iter()
            .enumerate()
            .flat_map(|(leg, l)| (0..l.len()).map(move |limb| (leg, limb)))
            .collect();
        let lambda = pro.lambdas(&ws, |t, rep| {
            let (leg, limb) = flat[t];
            Tree::RangeWit {
                inst: i,
                leg,
                limb,
                rep,
            }
        })?;
        // C3: delta per limb tree, then the DS.
        let delta: Vec<C> = challenges(ch, CAST_BATCH, lambda.len());
        let claim = delta
            .iter()
            .zip(&lambda)
            .fold(C::zero(), |a, (d, l)| a + *d * *l);
        let degree = if inst.sat() { 3 } else { 2 };
        let bp = &pr.casts[i];
        let (rho, fin) = verify_rounds(claim, n, degree, &bp.rounds, ch)?;
        if bp.finals.len() != inst.n_atoms(st.rt) {
            return reject(Site::ProofShape);
        }
        absorb_ext(ch, SC_FINALS, &bp.finals);
        // C4: F(rho) from the atoms.
        let a = &bp.finals;
        let (w, l, h) = (a[0], a[1], a[2]);
        let (sp, sn, mut k) = if inst.sat() {
            (a[3], a[4], 5)
        } else {
            (C::zero(), C::zero(), 3)
        };
        let gs = legs_of(inst.sat(), w, l, h, sp, sn);
        let mut ells: Vec<C> = Vec::with_capacity(lambda.len());
        for (g, ws) in gs.iter().zip(&legs) {
            let c = ws.len() - 1;
            ells.extend(limbs_of(*g, &a[k..k + c], st.rt));
            k += c;
        }
        let f = eq_eval(pro.zeta(n)?, &rho)?
            * delta
                .iter()
                .zip(&ells)
                .fold(C::zero(), |acc, (d, e)| acc + *d * *e);
        check(Site::CastFinal, f == fin)?;
        // C5: the cast stack at rho_D, values from the finals.
        if inst.stack_slots(st.rt) > 0 {
            let mut vals = Vec::new();
            if inst.committed_w() {
                vals.push(w);
            }
            vals.extend_from_slice(&a[3 + 2 * inst.sat() as usize..]);
            let id = CommitId::CastStack(i);
            open_stack(id, st.policy, &rho, &vals, ch, pcs, Site::CastOpen)?;
        }
        let c6 = EvalClaim {
            point: rho.clone(),
            value: w,
        };
        self.cast_cl[i] = Some(cl.clone());
        self.body[i] = Some(BodyOut {
            rho,
            w,
            l,
            h,
            sp,
            sn,
            pow: None,
        });
        Some(c6)
    }

    /// `mlp.h` in form B1 (spec 11.3 (e)): the cast DS with the 11 B1 terms
    /// in round form (b), the B1 openings, the `POW` claim for the epilogue.
    fn cast_b1<P: Pcs<C>>(&mut self, i: usize, cl: &CastClaim<C>, pcs: &mut P) -> Option<EvalClaim<C>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let (pro, ch) = (&self.pro, &mut self.g);
        let inst = &st.casts[i];
        let (n, rt) = (inst.n(), st.rt);
        let (Some(bf), Some(mh), Some(n_b)) = (inst.b1, inst.mlph.as_ref(), inst.n_b()) else {
            return reject(Site::Statement);
        };
        if !dropped(UnitKind::Cast, i) {
            ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
            let mut cb = ext_bytes(&cl.r_out);
            cb.extend_from_slice(&ext_bytes(&[cl.y]));
            ch.absorb(CAST_CLAIM, &cb);
        }
        // C2: lambda_t per cast limb tree, then the 3 B1 limb trees.
        let legs = inst.legs(rt);
        let ws: Vec<u32> = legs.iter().flatten().copied().collect();
        let flat: Vec<(usize, usize)> = legs
            .iter()
            .enumerate()
            .flat_map(|(leg, l)| (0..l.len()).map(move |limb| (leg, limb)))
            .collect();
        let lambda = pro.lambdas(&ws, |t, rep| {
            let (leg, limb) = flat[t];
            Tree::RangeWit { inst: i, leg, limb, rep }
        })?;
        let lam_l = pro.lambdas(&b1::LIMB_W, |limb, rep| Tree::B1Limb { inst: i, limb, rep })?;
        // C3: delta per limb tree, the 11 B1 lambdas, then the DS.
        let delta: Vec<C> = challenges(ch, CAST_BATCH, lambda.len());
        let lam = b1::squeeze_lambdas::<C, _>(ch);
        let claim = delta.iter().zip(&lambda).fold(b1::claim_of(&lam, bf.f, bf.f_lo), |a, (d, l)| a + *d * *l);
        let bp = &pr.casts[i];
        let (rho, fin) = b1::verify_rounds_b(claim, n, &bp.rounds, ch)?;
        if bp.finals.len() != inst.n_atoms(rt) {
            return reject(Site::ProofShape);
        }
        absorb_ext(ch, SC_FINALS, &bp.finals);
        // C4: finals OH, w, L, H, limbs, then sig, v, t, l0, l1, l2, P_hi, P_lo.
        let a = &bp.finals;
        let (oh, w, l, h) = (a[0], a[1], a[2], a[3]);
        let nl = inst.committed_limbs(rt);
        let (limbs, blk) = (&a[4..4 + nl], &a[4 + nl..]);
        let gs = legs_of(false, w, l, h, C::zero(), C::zero());
        let mut ells: Vec<C> = Vec::with_capacity(lambda.len());
        let mut k = 0;
        for (g, ws) in gs.iter().zip(&legs) {
            let c = ws.len() - 1;
            ells.extend(limbs_of(*g, &limbs[k..k + c], rt));
            k += c;
        }
        let n_c = n - n_b;
        let zeta = pro.zeta(n)?;
        let (e1, e2) = (eq_eval(zeta, &rho)?, eq_eval(&zeta[n_c..], &rho[n_c..])?);
        let mut atoms = vec![oh, w];
        atoms.extend_from_slice(blk);
        let c = b1::c_of::<C>(n_c).or_else(|| reject(Site::Statement))?;
        let cast_terms = delta.iter().zip(&ells).fold(C::zero(), |acc, (d, e)| acc + *d * *e);
        check(Site::CastFinal, b1::summand(&lam, c, e1, e2, &atoms) + e1 * cast_terms == fin)?;
        // C5: OH at rho_D with the limbs; the block columns at rho_hi; the
        // limbs of `l` at rho_hi and at zeta_R(n_b) (derived leaf claims).
        let rho_hi = &rho[n_c..];
        let mut vals = limbs.to_vec();
        vals.push(oh);
        open_stack(CommitId::CastStack(i), st.policy, &rho, &vals, ch, pcs, Site::CastOpen)?;
        let (sig, v, t, l012, ph, pl) = (blk[0], blk[1], blk[2], &blk[3..6], blk[6], blk[7]);
        open_stack(CommitId::B1Blk(i), st.policy, rho_hi, &[sig, v, t, ph, pl], ch, pcs, Site::CastOpen)?;
        open_stack(CommitId::B1Lmb(i), st.policy, rho_hi, l012, ch, pcs, Site::CastOpen)?;
        open_stack(CommitId::B1Lmb(i), st.policy, pro.zeta(n_b)?, &lam_l, ch, pcs, Site::CastOpen)?;
        let _ = mh;
        self.cast_cl[i] = Some(cl.clone());
        self.body[i] = Some(BodyOut {
            rho: rho.clone(),
            w,
            l,
            h,
            sp: C::zero(),
            sn: C::zero(),
            pow: Some(t),
        });
        Some(EvalClaim { point: rho, value: w })
    }

    /// Requant head `h`, Q0-Q4 on its incoming claim; returns the Q5 claim.
    pub fn req<P: Pcs<C>>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
    ) -> Option<EvalClaim<C>> {
        let st = &*self.st;
        let ok = h < st.reqs.len() && self.req_out[h].is_none();
        if !ok || cl.r_out.len() != st.reqs[h].n() {
            return reject(Site::Statement);
        }
        let o = verify_req_body(st, h, cl, &self.pr.reqs[h], &self.pro, &mut self.g, pcs)?;
        self.req_out[h] = Some(o.clone());
        Some(o)
    }

    /// Exp head `h`, E1-E5 on its dense claim; `after` binds each block's E5
    /// claim on the chain. Returns the head's score claims.
    pub fn exp_head<P: Pcs<C>>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        pcs: &mut P,
        after: exp::BlockHook<'_, C>,
    ) -> Option<Vec<EvalClaim<C>>> {
        let (st, pr) = (&*self.st, &*self.pr);
        let (Some(ex), Some(ep)) = (st.exp.as_ref(), pr.exp.as_ref()) else {
            return reject(Site::Statement);
        };
        let ok = h < ex.heads() && self.exp_out[h].is_none();
        if !ok || cl.r_out.len() != 2 * ex.log_s {
            return reject(Site::Statement);
        }
        let hp = &ep.heads[h];
        let (o, s) =
            exp::verify_exp_head_hooked(ex, st.policy, h, cl, hp, &mut self.g, pcs, after)?;
        self.exp_out[h] = Some(o);
        self.scores[h] = s.clone();
        Some(s)
    }

    /// The epilogue (1.8.3), after every unit ran once; then the O-14 check.
    pub fn finish<P: Pcs<C>>(self, pcs: &mut P) -> Option<LayerOut<C>> {
        let LayerV {
            st,
            pr,
            mut g,
            reps,
            pro,
            cast_cl,
            body,
            req_out,
            exp_out,
            scores,
        } = self;
        let claims: Vec<CastClaim<C>> = match cast_cl.into_iter().collect::<Option<_>>() {
            Some(c) => c,
            None => return reject(Site::Statement),
        };
        if req_out.iter().any(|o| o.is_none()) || exp_out.iter().any(|o| o.is_none()) {
            return reject(Site::Statement);
        }
        let out = Self::epilogue(
            &st, &pr, &mut g, reps, &pro, &claims, body, req_out, exp_out, scores, pcs,
        );
        let fault = g.fault();
        let out = out?;
        check(Site::TranscriptOrder, fault.is_none())?;
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn epilogue<P: Pcs<C>>(
        st: &LayerStmt,
        pr: &LayerProof<C>,
        ch: &mut OrderGuard<'a, F>,
        reps: usize,
        pro: &Prologue<C>,
        claims: &[CastClaim<C>],
        body: Vec<Option<BodyOut<C>>>,
        req_out: Vec<Option<EvalClaim<C>>>,
        exp_out: Vec<Option<Vec<BlockOut<C>>>>,
        scores: Vec<Vec<EvalClaim<C>>>,
        pcs: &mut P,
    ) -> Option<LayerOut<C>> {
        let nc = st.casts.len();
        let fams = st.families();
        let epi = st.epilogue_trees(reps);
        let widths = st.widths();
        let body: Vec<BodyOut<C>> = body.into_iter().collect::<Option<_>>()?;
        let exp_out: Vec<Vec<BlockOut<C>>> = exp_out.into_iter().collect::<Option<_>>()?;
        // Flat block list in table order (`h`, then `b`).
        let blocks: Vec<&BlockOut<C>> = exp_out.iter().flatten().collect();
        let nbh = st.exp.as_ref().map_or(0, |e| e.blocks().len());

        // ---- epilogue (1.8.3). X0: the smax claims.
        let ex_ep = match (&st.exp, &pr.exp) {
            (Some(ex), Some(ep)) => {
                crate::profile::timed("sub.epi.smax", || {
                    exp::verify_smax(ex, st.policy, &exp_out, &ep.epi, ch, pcs)
                })?;
                Some((ex, &ep.epi))
            }
            _ => None,
        };
        // X1: the separate-form cast roots; X2: beta; X3: the pre-combined
        // roots. Under C2': 1 root at X1 (oracle 2), 1 at X3 (oracle 3); the
        // proof repeats it per family and in both exp fields.
        // The copies are equal (prologue).
        let x1: &[Root] = match st.c2p {
            true => &pr.y_roots[..pr.y_roots.len().min(1)],
            false => &pr.y_roots,
        };
        let late = late_x1();
        if !late {
            x1.iter().for_each(|r| ch.absorb(LS_ROOT, r));
        }
        eprintln!("[EPITRACE] smax ok");
        let beta: Vec<C> = challenges(ch, LS_BATCH, 2 * nc + 2 * blocks.len());
        if late {
            x1.iter().for_each(|r| ch.absorb(LS_ROOT, r));
        }
        let beta_exp =
            |h: usize, b: usize, hi: bool| beta[2 * nc + 2 * (h * nbh + b) + hi as usize];
        let x3 = |ch: &mut OrderGuard<'a, F>| {
            if let Some((_, ep)) = ex_ep {
                ch.absorb(LS_ROOT, &ep.y_lo_root);
                if !st.c2p {
                    ch.absorb(LS_ROOT, &ep.y_hi_root);
                }
            }
        };
        let late3 = st.c2p && late_x3();
        if !late3 {
            x3(&mut *ch);
        }
        // X4, X5.
        let gam_ls: Vec<C> = challenges(ch, LS_GAMMA, reps);
        if late3 {
            x3(&mut *ch);
        }
        let mut code_val: Vec<Option<C>> = vec![None; nc];
        let mut lohi: Vec<[Option<C>; 2]> = vec![[None, None]; blocks.len()];
        let mut ytab_e: [Option<C>; 2] = [None, None];
        let mut troot: Vec<(Tree, [C; 2])> = Vec::new();
        let stacked = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        for (bi, (d, trees)) in epi.iter().enumerate() {
            let (out, roots): (FtOut<C>, Vec<[C; 2]>) = if stacked {
                let b = &pr.stacks[st.prologue_trees(reps).len() + bi];
                // The half of each tree the verifier computes itself (11.9b (a) 4).
                let public = |t: usize, z: &[C]| -> Public<C> {
                    let zero = C::zero();
                    match trees[t] {
                        Tree::CodeWit { inst, .. } => Public::Num(
                            beta[2 * inst] * eq_eval(&body[inst].rho, z).unwrap_or(zero)
                                + beta[2 * inst + 1] * eq_eval(&claims[inst].r_out, z).unwrap_or(zero),
                        ),
                        Tree::ExpWit { head, block, hi, .. } => Public::Num(
                            beta_exp(head, block, hi)
                                * eq_eval(&blocks[head * nbh + block].rho, z).unwrap_or(zero),
                        ),
                        Tree::YTab { rep, .. } | Tree::ExpTab { rep, .. } => Public::Den(gam_ls[rep] - id_mle(z)),
                        Tree::RangeTab { rep } => Public::Den(
                            pro.gam[rep] - range::table_mle(st.rt, &widths, pro.mu[rep], z).unwrap_or(zero),
                        ),
                        _ => Public::Num(zero),
                    }
                };
                (verify_ft_stacked(trees.len(), *d, b, &public, ch)?, b.roots.clone())
            } else {
                let b = &pr.epilogue[bi];
                (verify_ft_batch(trees.len(), *d, b, ch)?, b.roots.clone())
            };
            eprintln!("[EPITRACE] ft ok bi {bi}");
            let z = &out.zeta;
            let mut ytab_p: Vec<(u8, C)> = Vec::new();
            let mut mr_p: Option<C> = None;
            for (k, t) in trees.iter().enumerate() {
                let [lp, lq] = out.leaves[k];
                troot.push((*t, roots[k]));
                match *t {
                    Tree::CodeWit { inst, rep } => {
                        let bo = &body[inst];
                        let want = beta[2 * inst] * eq_eval(&bo.rho, z)?
                            + beta[2 * inst + 1] * eq_eval(&claims[inst].r_out, z)?;
                        check(Site::CodeLeafP, lp == want)?;
                        let c = gam_ls[rep] - lq;
                        if let Some(prev) = code_val[inst] {
                            check(Site::CodeRepsEqual, prev == c)?;
                        }
                        code_val[inst] = Some(c);
                    }
                    Tree::ExpWit {
                        head,
                        block,
                        hi,
                        rep,
                    } => {
                        // O-11: the weight point is the block's own DS end point.
                        let j = head * nbh + block;
                        let want = beta_exp(head, block, hi) * eq_eval(&blocks[j].rho, z)?;
                        check(Site::ExpLeafP, lp == want)?;
                        let v = gam_ls[rep] - lq;
                        let slot = &mut lohi[j][hi as usize];
                        if let Some(prev) = *slot {
                            check(Site::ExpRepsEqual, prev == v)?;
                        }
                        *slot = Some(v);
                    }
                    Tree::YTab { ty, rep } => {
                        check(Site::YTabLeafQ, lq == gam_ls[rep] - id_mle(z))?;
                        if let Some(&(_, prev)) = ytab_p.iter().find(|x| x.0 == ty) {
                            check(Site::YTabRepsEqual, prev == lp)?;
                        } else {
                            ytab_p.push((ty, lp));
                        }
                    }
                    Tree::ExpTab { hi, rep } => {
                        check(Site::ExpTabLeafQ, lq == gam_ls[rep] - id_mle(z))?;
                        let slot = &mut ytab_e[hi as usize];
                        if let Some(prev) = *slot {
                            check(Site::ExpTabRepsEqual, prev == lp)?;
                        }
                        *slot = Some(lp);
                    }
                    Tree::RangeTab { rep } => {
                        let tv = crate::profile::timed("sub.epi.rangetab", || {
                            range::table_mle(st.rt, &widths, pro.mu[rep], z)
                        })?;
                        check(Site::RangeTabLeafQ, lq == pro.gam[rep] - tv)?;
                        if let Some(prev) = mr_p {
                            check(Site::RangeTabRepsEqual, prev == lp)?;
                        }
                        mr_p = Some(lp);
                    }
                    Tree::RangeWit { .. } | Tree::ReqWit { .. } | Tree::B1Limb { .. } => return reject(Site::ProofShape),
                }
            }
            // X6 order: C_n, exp stacks (h then b), M_R, fp8 Y, bf16 Y, Y_lo, Y_hi.
            if trees.iter().any(|t| matches!(t, Tree::CodeWit { .. })) {
                let vals: Vec<C> = st
                    .code_stack(*d)
                    .iter()
                    .map(|&i| code_val[i])
                    .collect::<Option<_>>()?;
                let id = CommitId::Code(*d);
                open_stack(id, st.policy, z, &vals, ch, pcs, Site::CodeOpen)?;
            }
            if let Some(ex) = &st.exp {
                for h in 0..ex.heads() {
                    for bl in 0..nbh {
                        if ex.n_b(bl) != *d {
                            continue;
                        }
                        let [lo, hi] = lohi[h * nbh + bl];
                        let id = CommitId::ExpBlock(h, bl);
                        exp::open_lo_hi(id, st.policy, z, lo?, hi?, ch, pcs)?;
                    }
                }
            }
            if let Some(v) = mr_p {
                let mut pt = z.clone();
                pt.extend(std::iter::repeat_n(C::zero(), zero_ext(z.len())));
                let hid = hides(CommitId::Mr, st.policy);
                check(Site::MrOpen, pcs.open(CommitId::Mr, hid, &pt, v))?;
            }
            for (ty, p_t) in ytab_p {
                let fi = fams.iter().position(|&t| t == ty)?;
                let fam = st.family(ty);
                let sv = &pr.y_vals_zeta[fi];
                if sv.len() != 2 * fam.len() * C::DEGREE {
                    return reject(Site::ProofShape);
                }
                absorb_ext(ch, SC_SLOT_VALS, sv);
                let ys = combine_coords(sv);
                let want = fam.iter().enumerate().fold(C::zero(), |a, (j, &i)| {
                    a + beta[2 * i] * ys[2 * j] + beta[2 * i + 1] * ys[2 * j + 1]
                });
                check(Site::YTabLeafP, p_t == want)?;
                open_y(CommitId::Y(ty), st, z, sv, ch, pcs, Site::YOpen)?;
            }
            if let Some((ex, ep)) = ex_ep {
                for (hi, dep, sv, id) in [
                    (false, ex.lb, &ep.y_lo_zeta, CommitId::YLo),
                    (true, ex.hb, &ep.y_hi_zeta, CommitId::YHi),
                ] {
                    if dep as usize != *d {
                        continue;
                    }
                    absorb_ext(ch, SC_SLOT_VALS, sv);
                    let p_t = ytab_e[hi as usize];
                    check(Site::ExpTabLeafP, p_t == Some(exp::combine_one(sv)?))?;
                    open_y(id, st, z, sv, ch, pcs, Site::ExpYOpen)?;
                }
            }
        }
        eprintln!("[EPITRACE] ft all ok");
        // The rational identities, per repetition.
        for rep in 0..reps {
            for &ty in &fams {
                let wit: Vec<[C; 2]> = troot
                    .iter()
                    .filter(|(t, _)| matches!(*t, Tree::CodeWit { inst, rep: r } if r == rep && st.casts[inst].fam() == ty))
                    .map(|x| x.1)
                    .collect();
                let tab: Vec<[C; 2]> = troot
                    .iter()
                    .filter(|(t, _)| *t == Tree::YTab { ty, rep })
                    .map(|x| x.1)
                    .collect();
                check(Site::LsIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
            }
            if st.exp.is_some() {
                for side in [false, true] {
                    let wit: Vec<[C; 2]> = troot
                        .iter()
                        .filter(|(t, _)| matches!(*t, Tree::ExpWit { hi, rep: r, .. } if r == rep && hi == side))
                        .map(|x| x.1)
                        .collect();
                    let tab: Vec<[C; 2]> = troot
                        .iter()
                        .filter(|(t, _)| *t == Tree::ExpTab { hi: side, rep })
                        .map(|x| x.1)
                        .collect();
                    check(Site::ExpLsIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
                }
            }
            let wit: Vec<[C; 2]> = pro
                .leaf
                .iter()
                .filter(|x| x.0.is_range_wit(rep))
                .map(|x| x.1)
                .collect();
            let tab: Vec<[C; 2]> = troot
                .iter()
                .filter(|(t, _)| *t == Tree::RangeTab { rep })
                .map(|x| x.1)
                .collect();
            check(Site::RangeIdentity, frac_sum(&wit)? == frac_sum(&tab)?)?;
        }

        // X7: the coefficients, then the TabExp DS, one DS per cast family,
        // and the Y_hi zero point. Cast weights: `L` 1, `eps'` H, `eps''` SP
        // (SEG under option (c)), `eps'''` SN, `eps''''` VAL.
        let eps: Vec<C> = challenges(ch, LS_IP_BATCH, nc + 4);
        if let Some((ex, ep)) = ex_ep {
            let mut claim = C::zero();
            for h in 0..ex.heads() {
                for bl in 0..nbh {
                    claim += beta_exp(h, bl, false) * blocks[h * nbh + bl].a;
                }
            }
            crate::profile::timed("sub.epi.tab_ip", || {
                exp::verify_tab_ip(ex, st, claim, ep, ch, pcs)
            })?;
        }
        eprintln!("[EPITRACE] tab_ip ok");
        let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
        for (fi, &ty) in fams.iter().enumerate() {
            eprintln!("[EPITRACE] family fi {fi} ty {ty} start");
            let fam = st.family(ty);
            let m = code_bits_of(ty);
            let ip = &pr.ip[fi];
            let mut claim = C::zero();
            for &i in &fam {
                let (bo, inst) = (&body[i], &st.casts[i]);
                let two_f = C::from_base(B::from(1u64 << inst.p.q.f));
                // The version-4 gate: `v_s` as is, no `2^f` (11.2 (b) X7).
                let drop_2f = inst.silu.is_some() && !silu_keep_2f();
                let yv = if drop_2f { claims[i].y } else { two_f * claims[i].y };
                let mut t = bo.l + e1 * bo.h + e4 * yv;
                if inst.sat() {
                    t += e2 * bo.sp + e3 * bo.sn;
                }
                if let (Some(bf), Some(pow)) = (&inst.b1, bo.pow) {
                    // The POW claim: the DS final of `t` (11.3 (e6)).
                    let _ = bf;
                    t += e2 * pow;
                } else if let (Some(mh), false) = (&inst.mlph, no_seg()) {
                    // The SEG claim: its value is the verifier's j~(rho_D).
                    t += e2 * mh.j_tilde(&bo.rho).or_else(|| reject(Site::Statement))?;
                }
                claim += eps[i] * t;
            }
            let (rho, fin) = verify_rounds(claim, m, 2, &ip.rounds, ch)?;
            if ip.finals.len() != 2 * fam.len() || ip.slot_vals.len() != 2 * fam.len() * C::DEGREE {
                return reject(Site::ProofShape);
            }
            absorb_ext(ch, SC_FINALS, &ip.finals);
            let mut want = C::zero();
            for (j, &i) in fam.iter().enumerate() {
                let tb = &st.casts[i].table;
                let (y1, y2) = (ip.finals[2 * j], ip.finals[2 * j + 1]);
                if let Some(mh) = &st.casts[i].mlph {
                    let ev = |c: Col| mh.mle(c, &rho).or_else(|| reject(Site::Statement));
                    let seg = if let Some(bf) = &st.casts[i].b1 {
                        e2 * b1::pow_mle(bf.f_lo, &rho).or_else(|| reject(Site::Statement))?
                    } else if no_seg() {
                        C::zero()
                    } else {
                        e2 * MlpH::seg_mle(&rho).or_else(|| reject(Site::Statement))?
                    };
                    let t = (ev(Col::Lo)? + e1 * ev(Col::Hi)? + seg) * y1 + e4 * ev(Col::Val)? * y2;
                    want += eps[i] * t;
                    continue;
                }
                let val_col = match &st.casts[i].silu {
                    Some(t) if !silu_keep_2f() => t.code_order().iter().map(|v| *v).collect::<Vec<B>>(),
                    _ => tb.col_val(),
                };
                let mut t = crate::profile::timed("sub.epi.ip_table", || -> Option<C> {
                    let mut t = table_mle::<C>(&tb.col_lo(), &rho)? * y1
                        + e1 * table_mle::<C>(&tb.col_hi(), &rho)? * y1
                        + e4 * table_mle::<C>(&val_col, &rho)? * y2;
                    if st.casts[i].sat() {
                        t += e2 * table_mle::<C>(&tb.col_sp(), &rho)? * y1
                            + e3 * table_mle::<C>(&tb.col_sn(), &rho)? * y1;
                    }
                    Some(t)
                })?;
                want += eps[i] * t;
            }
            check(Site::IpFinal, fin == want)?;
            absorb_ext(ch, SC_SLOT_VALS, &ip.slot_vals);
            check(
                Site::IpSlotCombine,
                combine_coords(&ip.slot_vals) == ip.finals,
            )?;
            open_y(
                CommitId::Y(ty),
                st,
                &rho,
                &ip.slot_vals,
                ch,
                pcs,
                Site::YOpen,
            )?;
        }
        if let Some((ex, ep)) = ex_ep {
            let mut want = C::zero();
            for h in 0..ex.heads() {
                for bl in 0..nbh {
                    want += beta_exp(h, bl, true) * blocks[h * nbh + bl].bz;
                }
            }
            exp::verify_hi_zero(ex, st, want, ep, ch, pcs)?;
        }

        Some(LayerOut {
            casts: body
                .into_iter()
                .map(|b| EvalClaim {
                    point: b.rho,
                    value: b.w,
                })
                .collect(),
            reqs: req_out.into_iter().collect::<Option<_>>()?,
            scores: scores.into_iter().flatten().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c2p_main_frame_ids_follow_spec_2_5() {
        assert_eq!(c2p_main_frame_id(0), Some(C2P_MAIN_ID), "layer 0: no byte change");
        assert_eq!(c2p_main_frame_id(7), Some(0xC200_0701));
        assert_eq!(c2p_main_frame_id(15), Some(0xC200_0F01));
        assert_eq!(c2p_main_frame_id(255), Some(0xC200_FF01));
        assert_eq!(c2p_main_frame_id(256), None, "8 layer bits");
        let ids: std::collections::HashSet<u32> = (0..256).filter_map(c2p_main_frame_id).collect();
        assert_eq!(ids.len(), 256, "distinct per layer");
        let st = |layer| LayerStmt {
            layer,
            rt: range::RT,
            policy: 0,
            casts: Vec::new(),
            reqs: Vec::new(),
            exp: None,
            c2p: true,
            version: crate::skel::stmt_version(),
        };
        for l in [0u16, 1, 7, 15, 255] {
            assert_eq!(p2_ids(&st(l)), Some(vec![c2p_main_frame_id(l).unwrap()]), "O-14 waits for C2P_MAIN({l})");
        }
        assert_eq!(p2_ids(&st(256)), None, "layer 256 is refused");
    }

    #[test]
    fn production_pins_rt_at_24_and_tests_may_go_lower() {
        assert!(rt_ok_in(range::RT, false));
        for rt in [0, 1, 10, 23, 25] {
            assert!(!rt_ok_in(rt, false), "production refuses RT = {rt}");
        }
        assert!(rt_ok_in(10, true) && rt_ok_in(24, true));
        assert!(!rt_ok_in(0, true) && !rt_ok_in(25, true));
        assert_eq!(rt_ok(10), TEST_BUILD, "a test build allows RT = 10");
    }

    #[test]
    fn hiding_classes_follow_the_policy_bits() {
        let ids = [
            CommitId::CastStack(0),
            CommitId::Code(18),
            CommitId::Mr,
            CommitId::Y(TYPE_FP8),
            CommitId::Req(0),
        ];
        for id in ids {
            assert!(!hides(id, 0), "{id:?} open on an open run");
            assert!(hides(id, 0b111), "{id:?} hides on a full private run");
        }
        // Weights-only: everything hides but the requant stack.
        for id in ids {
            assert_eq!(hides(id, 0b001), id != CommitId::Req(0), "{id:?}");
            assert_eq!(hides(id, 0b010), id != CommitId::Req(0), "{id:?}");
        }
        assert!(!hides(CommitId::Req(0), 0b100), "acts without private");
    }
}
