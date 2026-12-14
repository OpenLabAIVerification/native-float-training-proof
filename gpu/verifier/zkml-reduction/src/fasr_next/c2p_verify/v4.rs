//! Statement version 4 (spec v1.4.3 11.4, 11.5, 11.6 (b), 11.7 (d)): the
//! proof-end opening `O_end` over the model (oracle 5) and boundary (oracle
//! 6) commitments with its mask (oracle 7), the linear claim, and deferred
//! layer openings (a prefix per layer, 1 group end per `n_g` layers).
//!
//! Versions 2 and 3 do not reach this module: [`super::verify::verify`]
//! keeps their bytes and verdicts.

use super::gf::{self, E};
use super::verify::{
    base_domain, base_srcs, batch_of, canonical, canonical_lin, challenge, check_field_regime, check_header,
    check_settled, end_base_domain, end_tail_domain, is_hiding, live, mask_index, mask_log_m, prefix_events,
    records, refuse, rounds_t7_t11, row_count, rule, schedule, schedule_end, sizes, t2_sections, tags::*,
    tail_domain, with_mask_claims, BaseSrc, Claim, Commitment, Layout, LinClaim, LinTerm, Params, Reader,
    Refusal, Regime, Rule, Schedule, Shape, Site, Statement, END_LAYER_FIELD, FIELD_GF3, MODE_H1, MODE_H1K3E, MODE_OPEN,
    MODE_SALTED,
    ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_MASK, ORACLE_MODEL, SETTLED,
};
use crate::fasr_next::fs::FsChain;

/// Largest layer count: `C2P_MAIN(l)` has 8 layer bits (11.1).
pub const MAX_LAYERS: u32 = 256;

/// Sequence lengths of the registered 1B proof-end layouts `PE(1, S, L)` and
/// their layer counts (11.4 (l)): `S = 4096` is the settled shape (every `L`
/// in 1 to 16); `S = 128` holds the test shapes. Unchanged by the Nano rows.
const PE_SEQ_LAYERS: [(u32, &[u32]); 2] = [
    (4096, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
    (128, &[1, 2, 3, 4, 16]),
];

/// Registered Llama Nano 8M layouts (TV M1 sprint spec 1.2 B1, D-S2):
/// `S = 256` at `L` in {1, 2, 8}, and `S = 8192` at `L = 8`. The shape
/// `(1, S, L)` names the dims family: no `S` is in both tables.
const PE_SEQ_LAYERS_NANO: [(u32, &[u32]); 2] = [(256, &[1, 2, 8]), (8192, &[8])];

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

/// Which oracle-5 and oracle-6 slots a layout carries beyond the forward
/// ones (spec 2.3 c, 2.3 h, 2.5; Nano only). `bwd`: the oracle-6 slots
/// `g_*`, `tgt`, `drms_dot_i`. `gains`: the norm-gain slots (oracle 5
/// `{attn,mlp}_norm_l`, `final_norm`; with `bwd` also the oracle-6
/// `g_{attn,mlp}_norm_l`, `g_final_norm`). Rung C3 keeps `gains = false`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeOpts {
    pub bwd: bool,
    pub gains: bool,
}

impl PeOpts {
    /// The forward layouts of TRUNK25, unchanged.
    pub const FWD: PeOpts = PeOpts { bwd: false, gains: false };
    /// Forward with the gain slots (G-b).
    pub const FWD_GAINS: PeOpts = PeOpts { bwd: false, gains: true };
    /// M1 step: gradient slots and gains.
    pub const M1_BWD: PeOpts = PeOpts { bwd: true, gains: true };
    /// M1 step at rung C3: gradient slots, gains folded into the weights.
    pub const M1_BWD_C3: PeOpts = PeOpts { bwd: true, gains: false };
    /// The 4 option sets a Nano layout may take.
    pub const NANO_SETS: [PeOpts; 4] = [Self::FWD, Self::FWD_GAINS, Self::M1_BWD, Self::M1_BWD_C3];
    /// Stage B.2 M1 step: [`Self::M1_BWD`] plus the 11 chained oracle-6 slots.
    pub const M1_BWD_CHAIN: PeOptsEx = PeOptsEx { pe: Self::M1_BWD, chain: true };
    /// [`Self::M1_BWD_CHAIN`] at rung C3 (gains folded).
    pub const M1_BWD_CHAIN_C3: PeOptsEx = PeOptsEx { pe: Self::M1_BWD_C3, chain: true };
    /// These options without the chained slots.
    pub const fn ex(self) -> PeOptsEx {
        PeOptsEx { pe: self, chain: false }
    }
}

/// [`PeOpts`] plus `chain` (Stage B.2 spec 3.2): with `pe.bwd` at a Nano
/// layout, oracle 6 adds `grad_x_1..L`, `dlogits`, `normed_final` and
/// `ce_probs`, all private. `chain` without `pe.bwd` is not a layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeOptsEx {
    pub pe: PeOpts,
    pub chain: bool,
}

impl From<PeOpts> for PeOptsEx {
    fn from(pe: PeOpts) -> Self {
        pe.ex()
    }
}

impl PeOptsEx {
    /// The 2 chained option sets a Nano layout may take.
    pub const CHAIN_SETS: [PeOptsEx; 2] = [PeOpts::M1_BWD_CHAIN, PeOpts::M1_BWD_CHAIN_C3];
    /// The 6 option sets of a Nano layout: [`PeOpts::NANO_SETS`], then [`Self::CHAIN_SETS`].
    pub const ALL_NANO: [PeOptsEx; 6] = [
        PeOpts::FWD.ex(),
        PeOpts::FWD_GAINS.ex(),
        PeOpts::M1_BWD.ex(),
        PeOpts::M1_BWD_C3.ex(),
        PeOpts::M1_BWD_CHAIN,
        PeOpts::M1_BWD_CHAIN_C3,
    ];
    /// Is this the forward layout of TRUNK25 (no gains, no backward, no chain)?
    pub fn is_fwd(self) -> bool {
        self == PeOpts::FWD.ex()
    }
    /// Is this a layout at all (`chain` needs `bwd`)?
    pub fn is_layout(self) -> bool {
        !self.chain || self.pe.bwd
    }
}

/// The forward oracle-6 slots that hold public boundary data: every other
/// slot name (backward, chained, or unknown) is private.
pub fn fwd_public_slot(name: &str) -> bool {
    let num = |p: &str| name.strip_prefix(p).is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    matches!(name, "x0" | "rowscale_mult" | "msc" | "logit_limb_mult") || num("logit_col_") || num("rowscale_vec_")
}

/// The model dims a layout is derived from (all `log2`, power-of-2 dims).
/// `slot log` of every slot is a function of these (B2, B3, B5); the 1B
/// values reproduce the fixed constants of 11.4 (b), (c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeGeo {
    pub seq: u32,
    pub layers: u32,
    /// `log2` of the vocabulary width of the logit columns (1B: 17, Nano: 12).
    pub n_vocab: u32,
    /// `log2 d_model` (1B: 11, Nano: 8).
    pub n_model: u32,
    /// `log2` of the MLP width (1B: 13, Nano: 10).
    pub n_ff: u32,
    /// `log2` of the head dim (6 at both).
    pub n_head_dim: u32,
    /// `log2` of the query heads (1B: 5, Nano: 2).
    pub q_heads_log: u32,
    /// `log2` of the KV heads (1B: 3, Nano: 0).
    pub kv_heads_log: u32,
    /// Llama Nano 8M family (the only one with gradient or gain slots).
    pub nano: bool,
}

impl PeGeo {
    /// The 1B family at `(S, L)`; no registry check.
    pub const fn llama_1b(seq: u32, layers: u32) -> PeGeo {
        PeGeo { seq, layers, n_vocab: 17, n_model: 11, n_ff: 13, n_head_dim: 6, q_heads_log: 5, kv_heads_log: 3, nano: false }
    }
    /// The Llama Nano 8M family at `(S, L)`; no registry check.
    pub const fn nano_8m(seq: u32, layers: u32) -> PeGeo {
        PeGeo { seq, layers, n_vocab: 12, n_model: 8, n_ff: 10, n_head_dim: 6, q_heads_log: 2, kv_heads_log: 0, nano: true }
    }
    /// The dims of a registered `(B, S, L)`; `None` if not registered.
    pub fn of_shape((b, s, l): (u32, u32, u32)) -> Option<PeGeo> {
        let hit = |t: &[(u32, &[u32])]| t.iter().any(|&(q, ls)| q == s && ls.contains(&l));
        if b != 1 {
            None
        } else if hit(&PE_SEQ_LAYERS) {
            Some(Self::llama_1b(s, l))
        } else if hit(&PE_SEQ_LAYERS_NANO) {
            Some(Self::nano_8m(s, l))
        } else {
            None
        }
    }
    /// `ceil(log2 S)`.
    pub fn log_seq(&self) -> u32 {
        ceil_log2(self.seq as u64)
    }
    /// Vocab-slot log (embedding, unembedding, and `g_embedding`): `V d`.
    pub fn log_embed(&self) -> u32 {
        self.n_vocab + self.n_model
    }
    /// `gate`, `up`, `down` slot log: `d f`.
    pub fn log_mlp(&self) -> u32 {
        self.n_model + self.n_ff
    }
    /// `wq`, `wo` slot log: `H d d_h`.
    pub fn log_wqo(&self) -> u32 {
        self.q_heads_log + self.n_model + self.n_head_dim
    }
    /// `wk`, `wv` slot log: `KV d d_h`.
    pub fn log_wkv(&self) -> u32 {
        self.kv_heads_log + self.n_model + self.n_head_dim
    }
    /// Norm slots: `2 L + 1`.
    pub fn n_norms(&self) -> u64 {
        2 * self.layers as u64 + 1
    }
    /// Cells of the oracle-5 slots (the census of 11.4 (b), B2).
    pub fn model_cells(&self, o: impl Into<PeOptsEx>) -> u64 {
        let o = o.into();
        let l = self.layers as u64;
        2 * (1u64 << self.log_embed())
            + l * (3 * (1u64 << self.log_mlp()) + 2 * (1u64 << self.log_wqo()) + 2 * (1u64 << self.log_wkv()))
            + if o.pe.gains { self.n_norms() << self.n_model } else { 0 }
    }
    /// Cells of the oracle-6 slots (the census of 11.4 (c), B3).
    pub fn boundary_cells(&self, o: impl Into<PeOptsEx>) -> u64 {
        boundary_wants(self, o.into()).iter().map(|w| 1u64 << w.1).sum()
    }
}

/// The oracle-6 slots of a layout in LISTED order, `(name, log_size)`. The
/// slot table sorts them by decreasing size, ties in this order (11.4 (c)).
/// Forward slots first (as TRUNK25), then the Nano-only slots: `g_embedding`;
/// `g_{gate,up,down}_l` layer-major; `g_{wq,wo}_l`; `g_{wk,wv}_l`; with gains
/// `g_{attn,mlp}_norm_l` and `g_final_norm`; `tgt`; `drms_dot_i`,
/// `i = 0 ..= 2 L` (spec 2.5); `ce_denom` (the softmax denominators); with
/// `chain` (Stage B.2 spec 3.2) `grad_x_1..L`, `dlogits`, `normed_final`,
/// `ce_probs`.
fn boundary_wants(g: &PeGeo, o: PeOptsEx) -> Vec<(String, u32)> {
    let slog = g.log_seq();
    let mut want: Vec<(String, u32)> =
        vec![("x0".into(), slog + g.n_model), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
    want.extend((0..5).map(|j| (format!("logit_col_{j}"), g.n_vocab)));
    want.push(("logit_limb_mult".into(), 15));
    want.extend((0..=2 * g.layers).map(|i| (format!("rowscale_vec_{i}"), slog)));
    let (chain, o) = (o.chain, o.pe);
    if o.bwd && g.nano {
        want.push(("g_embedding".into(), g.log_embed()));
        for (names, log) in [(["gate", "up", "down"].as_slice(), g.log_mlp()), (["wq", "wo"].as_slice(), g.log_wqo()), (["wk", "wv"].as_slice(), g.log_wkv())] {
            for l in 0..g.layers {
                want.extend(names.iter().map(|n| (format!("g_{n}_{l}"), log)));
            }
        }
        if o.gains {
            for l in 0..g.layers {
                want.push((format!("g_attn_norm_{l}"), g.n_model));
                want.push((format!("g_mlp_norm_{l}"), g.n_model));
            }
            want.push(("g_final_norm".into(), g.n_model));
        }
        want.push(("tgt".into(), slog + g.n_vocab));
        want.extend((0..=2 * g.layers).map(|i| (format!("drms_dot_{i}"), slog)));
        want.push(("ce_denom".into(), slog));
        if chain {
            want.extend((1..=g.layers).map(|l| (format!("grad_x_{l}"), slog + g.n_model)));
            want.push(("dlogits".into(), slog + g.n_vocab));
            want.push(("normed_final".into(), slog + g.n_model));
            want.push(("ce_probs".into(), slog + g.n_vocab));
        }
    }
    want
}

/// The `(cells, pad cells per row)` -> `(log_n, log_m)` sizing of a Nano
/// oracle in mode 7: the pads of 11.4 (l) are `pad_coeffs_e(oracle)` per row
/// (`2^19` for the model, 2048 otherwise), not the 512 of the open profile.
fn nano_shape(cells: u64, pads_per_row: u64, log_m: u32) -> (u32, u32) {
    (ceil_log2(cells + (pads_per_row << log_m)), log_m)
}

/// Model and boundary `(log_n, log_m)` of `PE(B, S, L)` with the slot options
/// `o`, by the rule of 11.4 (l) from the cell census of 11.4 (b), (c).
/// `None` if not registered, or if `o` is not [`PeOpts::FWD`] at a 1B layout.
///
/// 1B: the rule of v1.4.4 (512 pads per row), unchanged. Nano: the mode-7
/// pads (`2^19` per model row, 2048 per boundary row), so the model is
/// `(26, 6)` at every registered `L` (the open-pad census of spec 1.1 gives
/// `(24, 6)`, whose rows `2^18` are below the `2^19` pad coefficients: mode 7
/// would refuse "row too short for the zk pads"); the boundary is `(20, 3)`
/// forward, `(24, 3)` with the M1 backward slots at `S = 256`, and `(25, 3)`
/// chained, where oracle 6 also holds the B3 region of [`pe_b3_region`].
pub fn pe_shapes_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>) -> Option<((u32, u32), (u32, u32))> {
    let o = o.into();
    let g = PeGeo::of_shape(shape)?;
    if !o.is_layout() {
        return None;
    }
    if !g.nano {
        if !o.is_fwd() {
            return None;
        }
        let (model, boundary) = (g.model_cells(o), g.boundary_cells(o));
        let (mut lm, mut ln) = (6u32, ceil_log2(model + (512 << 6)));
        if ln.saturating_sub(25) > lm {
            lm = ln - 25;
            ln = ceil_log2(model + (512 << lm));
        }
        return Some(((ln, lm), (ceil_log2(boundary + (512 << 3)), 3)));
    }
    let model = nano_shape(g.model_cells(o), super::verify::ZK_PAD_COEFFS_MODEL, 6);
    let cells = pe_b3_region(shape, o).map_or(g.boundary_cells(o), |(base, n)| base + n);
    let boundary = nano_shape(cells, super::verify::ZK_PAD_COEFFS_BOUNDARY, 3);
    Some((model, boundary))
}

/// The B3 gradient region of oracle 6 in a chained Nano layout, `(base,
/// cells)`: the image of the oracle-5 weight slots (no gains) at `base`, the
/// first power of 2 at or above the slot cells, so no slot moves. Cell
/// `base + o` holds the B3 integer gradient `N` of the weight at oracle-5
/// cell `o`; the unembedding image holds the tied embedding's scatter leg.
/// `(2^24, 9,699,328)` at `PE(1, 256, 8)`; `None` off the chained layouts.
pub fn pe_b3_region(shape: (u32, u32, u32), o: impl Into<PeOptsEx>) -> Option<(u64, u64)> {
    let o = o.into();
    let g = PeGeo::of_shape(shape)?;
    if !o.is_layout() || !o.chain || !o.pe.bwd || !g.nano {
        return None;
    }
    Some((1u64 << ceil_log2(g.boundary_cells(o)), g.model_cells(PeOpts::FWD)))
}

/// [`pe_shapes_opts`] at the forward layouts (the 1B and Nano registry).
pub fn pe_shapes(shape: (u32, u32, u32)) -> Option<((u32, u32), (u32, u32))> {
    pe_shapes_opts(shape, PeOpts::FWD)
}

/// The cell census `(model, boundary)` of `PE(B, S, L)` with options `o`
/// (spec 1.1: 9,699,328 and 909,568 at Nano `S = 256`, `L = 8`, forward).
pub fn pe_census(shape: (u32, u32, u32), o: impl Into<PeOptsEx>) -> Option<(u64, u64)> {
    let o = o.into();
    let g = PeGeo::of_shape(shape)?;
    if !o.is_layout() || (!g.nano && !o.is_fwd()) {
        return None;
    }
    Some((g.model_cells(o), g.boundary_cells(o)))
}

/// Refusal name of mode 7 at a layout H1-ZK-E does not cover.
pub const NAME_PE_MODE7: &str = "mode 7 at a proof-end layout without a hiding lemma";

/// May a mode-7 run use this layout? The 3 first layouts, and the Nano rows
/// `(1, 256, 8)`, `(1, 256, 2)`, `(1, 8192, 8)` (D-S2: the floor `ell_max >=
/// 19` and the ceiling 25 hold at each option set, see the tests).
pub fn pe_mode7_ok(shape: (u32, u32, u32)) -> bool {
    matches!(shape, (1, 128, 1) | (1, 128, 16) | (1, 4096, 16) | (1, 256, 8) | (1, 256, 2) | (1, 8192, 8))
}

/// The registered 1B proof-end layouts (11.4 (l)): `((B, S, L), model
/// (log_n, log_m), boundary (log_n, log_m))`. Unchanged: the 21 layouts of
/// v1.4.4. The Nano rows are in [`pe_registered_nano`].
pub fn pe_registered() -> Vec<((u32, u32, u32), (u32, u32), (u32, u32))> {
    let mut v = Vec::new();
    for (s, ls) in PE_SEQ_LAYERS {
        for &l in ls {
            let sh = (1, s, l);
            let (m, b) = pe_shapes(sh).expect("registered");
            v.push((sh, m, b));
        }
    }
    v
}

/// The registered Nano layouts at each option set of [`PeOpts::NANO_SETS`]:
/// `((B, S, L), options, model, boundary)`; 4 sets for each of 4 shapes.
pub fn pe_registered_nano() -> Vec<((u32, u32, u32), PeOpts, (u32, u32), (u32, u32))> {
    let mut v = Vec::new();
    for (s, ls) in PE_SEQ_LAYERS_NANO {
        for &l in ls {
            for o in PeOpts::NANO_SETS {
                let sh = (1, s, l);
                let (m, b) = pe_shapes_opts(sh, o).expect("registered");
                v.push((sh, o, m, b));
            }
        }
    }
    v
}

/// The registered Nano layouts at each option set of [`PeOptsEx::CHAIN_SETS`]
/// (Stage B.2): `((B, S, L), options, model, boundary)`; 2 sets for each of 4 shapes.
pub fn pe_registered_nano_chain() -> Vec<((u32, u32, u32), PeOptsEx, (u32, u32), (u32, u32))> {
    let mut v = Vec::new();
    for (s, ls) in PE_SEQ_LAYERS_NANO {
        for &l in ls {
            for o in PeOptsEx::CHAIN_SETS {
                let sh = (1, s, l);
                let (m, b) = pe_shapes_opts(sh, o).expect("registered");
                v.push((sh, o, m, b));
            }
        }
    }
    v
}

impl Statement {
    /// `O_end` at the registered layout `PE(1, 4096, 16)` (11.4 (a)): model
    /// `(31, 6)` oracle 5, boundary `(24, 3)` oracle 6, layer field
    /// `0x00010000`; mode 7 adds the mask `(ell_max + 1, 1)` = `(26, 1)`
    /// as oracle 7.
    pub fn proof_end(mode: u8) -> Statement {
        Statement::proof_end_at((31, 6), (24, 3), mode)
    }

    /// `O_end` with the model and boundary shapes of a layout of
    /// [`pe_registered`]; the mask is `(ell_max + 1, 1)` in mode 7.
    pub fn proof_end_at(model: (u32, u32), boundary: (u32, u32), mode: u8) -> Statement {
        let sh = |log_n, log_m, oracle| Shape { log_n, log_m, oracle };
        let mut shapes = vec![sh(model.0, model.1, ORACLE_MODEL), sh(boundary.0, boundary.1, ORACLE_BOUNDARY)];
        if is_hiding(mode) {
            let ell_max = shapes.iter().map(|s| s.log_n - s.log_m).max().expect("2 shapes");
            let lm = mask_log_m(mode);
            shapes.push(sh(ell_max + lm, lm, ORACLE_END_MASK));
        }
        Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer: END_LAYER_FIELD, mode, shapes }
    }
}

/// The auditor's side of `O_end`: the shapes, the 2 roots that `MR14` and
/// `BR14` absorbed on `t` (mode 0: the model root is the auditor's own), and
/// whether a single claim on a weight slot is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndStatement {
    pub st: Statement,
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    /// "weight claim in clear" (11.6 (b)): the statement's hiding policy has
    /// the WEIGHTS bit, so a single claim on oracle 5 is refused.
    pub weights_hidden: bool,
}

impl EndStatement {
    /// The open profile: mode 0, the auditor-held model root.
    pub fn open(model_root: [u8; 32], boundary_root: [u8; 32]) -> EndStatement {
        EndStatement { st: Statement::proof_end(MODE_OPEN), model_root, boundary_root, weights_hidden: false }
    }
    /// The private profile: mode 7, the prover's per-proof model root; the
    /// weight claims close as linear claims (D-1: MSC is in version 4).
    pub fn private(model_root: [u8; 32], boundary_root: [u8; 32]) -> EndStatement {
        EndStatement { st: Statement::proof_end(MODE_H1K3E), model_root, boundary_root, weights_hidden: true }
    }
}

/// Proof level: `O_end` runs at a registered layout in mode 0 or 7 only.
pub fn check_end(est: &EndStatement) -> Result<(), Refusal> {
    let m = est.st.mode;
    if m != MODE_OPEN && m != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {m} is not a proof-end mode (0 or 7)"));
    }
    let hit = |sh: (u32, u32, u32), mo, bo| (m != MODE_H1K3E || pe_mode7_ok(sh)) && est.st == Statement::proof_end_at(mo, bo, m);
    let nano = || {
        pe_registered_nano().iter().any(|&(sh, _, mo, bo)| hit(sh, mo, bo))
            || pe_registered_nano_chain().iter().any(|&(sh, _, mo, bo)| hit(sh, mo, bo))
    };
    if !pe_registered().iter().any(|&(_, mo, bo)| est.st == Statement::proof_end_at(mo, bo, m)) && !nano() {
        return refuse(Site::Statement, "statement is not a registered proof-end layout (v1.4.4 11.4 (l))");
    }
    Ok(())
}

/// [`check_end`] at the declared layout `shape`. The shapes alone do not
/// name the layout (`PE(1, 256, 1)` M1 has the shapes of `PE(1, 8192, 8)`
/// forward, `PE(1, 256, 2)` chained those of `PE(1, 256, 8)` M1), so the
/// caller that holds `shape` must call this: mode 7 needs
/// [`pe_mode7_ok`], and the statement must be the one of `shape` at an
/// option set of [`PeOptsEx::ALL_NANO`] (1B: forward only).
pub fn check_end_at(est: &EndStatement, shape: (u32, u32, u32)) -> Result<(), Refusal> {
    check_end(est)?;
    let m = est.st.mode;
    if m == MODE_H1K3E && !pe_mode7_ok(shape) {
        let (b, s, l) = shape;
        return refuse(Site::Statement, format!("{NAME_PE_MODE7}: PE({b}, {s}, {l})"));
    }
    let hit =
        PeOptsEx::ALL_NANO.iter().any(|&o| pe_shapes_opts(shape, o).is_some_and(|(mo, bo)| est.st == Statement::proof_end_at(mo, bo, m)));
    if !hit {
        let (b, s, l) = shape;
        return refuse(Site::Statement, format!("statement is not the proof-end layout of PE({b}, {s}, {l})"));
    }
    Ok(())
}

/// Refusal name of a mode-7 layer opening outside the H1-K3E floor.
pub const NAME_LAYER_ZK_E: &str = "mode-7 layer opening outside the H1-K3E floor";

/// The H1-K3E floor of a mode-7 layer opening (oracles 1 to 4), before any
/// transcript event: `19 <= ell_max <= 25` over the data oracles, every data
/// row longer than its 2048 pads, the mask `(ell_max + 1, 1)`, and room for
/// the layer mask slot in the main oracle (`log_n >= 21`, data below the
/// slot when `data_end` is given). Other modes pass.
pub fn check_layer_zk_e(st: &Statement, data_end: Option<u64>) -> Result<(), Refusal> {
    use super::verify::{pad_coeffs_of, ZK_E_MIN_ELL, ZK_MAX_ELL};
    if st.mode != MODE_H1K3E {
        return Ok(());
    }
    let no = |why: String| refuse(Site::Statement, format!("{NAME_LAYER_ZK_E}: {why}"));
    let data: Vec<&Shape> = st.shapes.iter().filter(|s| s.oracle != ORACLE_MASK).collect();
    let Some(main) = data.iter().find(|s| s.oracle == super::verify::ORACLES[0]) else {
        return no("no main oracle".into());
    };
    if data.iter().any(|s| s.log_n < s.log_m || !super::verify::ORACLES.contains(&s.oracle)) {
        return no("a data shape is off oracles 1 to 3 or has log_m above log_n".into());
    }
    let ell = data.iter().map(|s| s.log_n - s.log_m).max().unwrap_or(0);
    if !(ZK_E_MIN_ELL..=ZK_MAX_ELL).contains(&ell) {
        return no(format!("ell_max {ell} is outside {ZK_E_MIN_ELL} to {ZK_MAX_ELL}"));
    }
    if let Some(s) = data.iter().find(|s| (1u64 << (s.log_n - s.log_m)) <= pad_coeffs_of(MODE_H1K3E, s.oracle)) {
        let p = pad_coeffs_of(MODE_H1K3E, s.oracle);
        return no(format!("oracle {} row 2^{} does not hold the {p} pads", s.oracle, s.log_n - s.log_m));
    }
    let lm = mask_log_m(MODE_H1K3E);
    let masks: Vec<&Shape> = st.shapes.iter().filter(|s| s.oracle == ORACLE_MASK).collect();
    if masks.len() != 1 || (masks[0].log_n, masks[0].log_m) != (ell + lm, lm) {
        return no(format!("the mask is not the 1 shape ({}, {lm})", ell + lm));
    }
    if let Err(why) = crate::skel::mask_slot::layer_mask_slot(main.log_n, main.log_m, data_end.unwrap_or(0)) {
        return no(why);
    }
    Ok(())
}

/// The T1 roots of `O_end` against `MR14` and `BR14` (O-D1, O-D9).
fn check_end_roots(est: &EndStatement, cs: &[Commitment]) -> Result<(), Refusal> {
    for c in cs {
        if c.oracle == ORACLE_MODEL && c.root != est.model_root {
            return refuse(
                Site::Statement,
                if est.st.mode == MODE_OPEN {
                    "model root differs from the statement"
                } else {
                    "root mismatch: model root differs from MR14"
                },
            );
        }
        if c.oracle == ORACLE_BOUNDARY && c.root != est.boundary_root {
            return refuse(Site::Statement, "root mismatch: boundary root differs from BR14");
        }
    }
    Ok(())
}

/// Verify `O_end` (11.4 (f), 11.6 (b)) against the auditor's statement,
/// which must be [`check_end`]'s. `singles`: the single claims per
/// commitment (empty for the mask); `lin`: the linear claims. Both are the
/// verifier's own list `Lambda` (11.4 (g)). On a `Statement` or `Input`
/// refusal, or a `Shape` refusal in wire items 0-6, `ch` is untouched.
pub fn verify_end<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_end(est)?;
    run_end(ch, est, p, cs, singles, lin, proof, None)
}

/// [`verify_end`] for test shapes: the settled `Params`, GF(p^3) and
/// Unique stay required, the shapes may differ. Not in a build of record.
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn verify_end_test<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    if est.st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", est.st.params));
    }
    run_end(ch, est, p, cs, singles, lin, proof, None)
}

/// [`verify_end`] with no statement door (KAT `Params`), recording the wire.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_end_rec<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    run_end(ch, est, p, cs, singles, lin, proof, rec)
}

#[allow(clippy::too_many_arguments)]
fn run_end<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin_in: &[LinClaim],
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    let st = &est.st;
    check_field_regime(st)?;
    let s = schedule_end(p, cs, singles, lin_in)?;
    if est.weights_hidden
        && cs.iter().zip(singles).any(|(c, l)| c.oracle == ORACLE_MODEL && !l.is_empty())
    {
        return refuse(Site::Input, "weight claim in clear");
    }
    check_header(st, p, cs)?;
    check_end_roots(est, cs)?;
    let h1 = is_hiding(cs[0].mode);

    let mut rd = Reader { b: proof, at: 0 };
    let mut lay = Layout { len: proof.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    let tw = rd.tail_items(p, &s, &mut lay)?;

    let claims = canonical(&with_mask_claims(cs, singles, pw.zk_vals(), ORACLE_END_MASK));
    let lin = canonical_lin(lin_in);
    let t2 = t2_sections(cs, &claims, h1, ORACLE_END_MASK, Some(&lin));
    let terms: Vec<(Vec<(usize, &LinTerm)>, E)> = lin
        .iter()
        .map(|c| {
            let ts = c.terms.iter().map(|t| (oracle_x(cs, t.oracle), t)).collect();
            (ts, c.value)
        })
        .collect();
    let (slots, values) = batch_of(&claims, &terms, mask_index(cs, ORACLE_END_MASK));
    let pre = prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?;
    let srcs = base_srcs(cs, &s, pre.alpha, E::ONE, end_base_domain);
    rounds_t7_t11(ch, p, &s, &srcs, &tw, end_tail_domain, &pre.r, pre.v, cs[0].salted(), &mut rd, lay, rec)
}

/// The commitment index of `oracle` (the input check placed every term).
fn oracle_x(cs: &[Commitment], oracle: u32) -> usize {
    cs.iter().position(|c| c.oracle == oracle).expect("term oracle checked")
}

/// The auditor's C2' schedule (11.7 (d) item 1): `L` layers, `n_g` layers
/// per group (`SB14` row 13), the statement's mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct C2pSchedule {
    pub layers: u32,
    pub n_g: u32,
    pub mode: u8,
}

impl C2pSchedule {
    /// The 3 schedule refusals of 11.1, at `Statement`, before any event.
    pub fn check(&self) -> Result<(), Refusal> {
        let bad = |w: String| refuse::<()>(Site::Statement, w);
        if self.layers > MAX_LAYERS {
            return bad(format!("layer index above 255 in the C2' main frame: L = {}", self.layers));
        }
        let differ = "C2' schedule differs from the statement";
        if self.layers == 0 || self.n_g == 0 || self.layers % self.n_g != 0 {
            return bad(format!("{differ}: n_g = {} with L = {}", self.n_g, self.layers));
        }
        if self.n_g > 1 && self.mode != MODE_OPEN && self.mode != MODE_H1K3E {
            return bad(format!("C2' schedule not allowed in a hiding mode: n_g = {} in mode {}", self.n_g, self.mode));
        }
        Ok(())
    }

    /// `l_b` of the group of layer `l`: its smallest layer, the last in P4
    /// order; the group is `l_b .. l_b + n_g`.
    pub fn l_b(&self, l: u32) -> u32 {
        l - l % self.n_g
    }

    /// A group end runs on `C_l` right after the prefix of `l`.
    pub fn runs_group_end(&self, l: u32) -> bool {
        self.n_g >= 2 && l % self.n_g == 0
    }
}

/// The deferred record of 1 layer (11.7 (d) item 2, V-M5): the T1 records
/// its prefix absorbed on `C_l`, and the verifier's own `r_l`, `alpha_l`,
/// `v_l` (DF-8). Built only by [`verify_prefix`]: never from the proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferRecord {
    layer: u32,
    params: Params,
    cs: Vec<Commitment>,
    ell_max: u32,
    r: Vec<E>,
    alpha: E,
    v: E,
}

impl DeferRecord {
    pub fn layer(&self) -> u32 {
        self.layer
    }
    pub fn commitments(&self) -> &[Commitment] {
        &self.cs
    }
    pub fn r(&self) -> &[E] {
        &self.r
    }
    pub fn alpha(&self) -> E {
        self.alpha
    }
    pub fn v(&self) -> E {
        self.v
    }
    pub fn mode(&self) -> u8 {
        self.cs[0].mode
    }
    /// `u32 K ++` the T1 records: the `c2p/open` payload of the prefix after
    /// its 24 B of `Params` (the guard's `open_record()`, hook H1).
    pub fn open_record(&self) -> Vec<u8> {
        records(&self.cs)
    }
    /// The layer's block of `c2p/defer`: `open_record() ++ pt(ell_max) of
    /// r_l ++ alpha_l ++ v_l`.
    pub fn defer_block(&self) -> Vec<u8> {
        let mut b = self.open_record();
        for e in &self.r {
            b.extend_from_slice(&e.to_bytes());
        }
        b.extend_from_slice(&self.alpha.to_bytes());
        b.extend_from_slice(&self.v.to_bytes());
        b
    }
    /// A record from other hands (tests of the store wiring, F-ML14, F8).
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(layer: u32, params: Params, cs: Vec<Commitment>, r: Vec<E>, alpha: E, v: E) -> DeferRecord {
        let ell_max = cs.iter().map(|c| c.log_n - c.log_m).max().unwrap_or(0);
        DeferRecord { layer, params, cs, ell_max, r, alpha, v }
    }
}

/// E1: the `c2p/defer` payload, `u32 n_g ++` the blocks in ascending `l`.
pub fn defer_payload(n_g: u32, recs: &[DeferRecord]) -> Vec<u8> {
    let mut b = n_g.to_le_bytes().to_vec();
    for r in recs {
        b.extend_from_slice(&r.defer_block());
    }
    b
}

/// A version-4 layer statement: settled shapes in mode 0 or mode 7 (11.4:
/// mode 7 at every opening of the private profile). Modes 1 and 3 are
/// refused by name (v1.4.4 11.1), before any event.
pub fn check_layer_v4(st: &Statement) -> Result<(), Refusal> {
    match st.mode {
        MODE_H1 => return refuse(Site::Statement, "mode 3 at statement version 4"),
        MODE_SALTED => return refuse(Site::Statement, "mode 1 at statement version 4"),
        _ => {}
    }
    if [false, true].iter().any(|&a| *st == Statement::settled_mode(st.layer, MODE_H1K3E, a)) {
        return check_layer_zk_e(st, None);
    }
    check_settled(st)
}

/// Bytes of the prefix wire (10.7 wire items 0-2) of a layer of `st`.
pub fn prefix_len(st: &Statement) -> usize {
    let ell_max = st.shapes.iter().filter(|s| s.oracle != ORACLE_MASK).map(|s| s.log_n - s.log_m).max().unwrap_or(0);
    let rows: usize = st.shapes.iter().map(|s| 1usize << s.log_m).sum();
    let zk = if is_hiding(st.mode) { 72 } else { 0 };
    zk + 72 * ell_max as usize + 24 * rows
}

/// Statement version 4 at `n_g = 1`: the layer opening of 10.7, with the
/// version-4 statement door ([`check_layer_v4`]).
pub fn verify_layer_v4<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_layer_v4(st)?;
    super::verify::run_layer(ch, st, p, cs, claims, proof)
}

/// Statement version 4 at `n_g = 1` with linear claims (d0 D17-D20, MC-8):
/// `n_lin_sched` is the schedule's count of linear claims (d0 D21).
/// `wire` is the claim list the caller holds, `derived` the list the verifier
/// built from the public instance. At the Record n_g 1 arm (`skel::v4v`) no
/// list is on the proof bytes: wire = derived. `check_forms_in` (:465) stays
/// a live structural check on the derived list; `check_matches` (:471) and
/// the value check, except where it differs, are vacuous there. The opening
/// (`run_layer_lin`, :477) binds the derived list to the committed oracle (a
/// changed round message or final is refused there). `items` are the slot groups it derives. The
/// forms, the value equation of the layer-mask slot, the match and the read
/// counts run first; the opening then runs on the DERIVED list, so the
/// committed copy is checked against the verifier's own value. A refusal
/// of the tie names `copy tie` in `why` (site `Input`: production has no
/// finer site; tests read `site::last_reject() == CopyTie`).
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_v4_lin<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[super::verify::LinClaim],
    derived: &[super::verify::LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    n_lin_sched: usize,
    proof: &[u8],
) -> Result<(), Refusal> {
    check_layer_v4(st)?;
    lin_tie_open(ch, st, p, cs, claims, wire, derived, items, n_lin_sched, proof)
}

/// [`verify_layer_v4_lin`] without the statement door (test shapes).
#[allow(clippy::too_many_arguments)]
pub fn lin_tie_open<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[super::verify::LinClaim],
    derived: &[super::verify::LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    n_lin_sched: usize,
    proof: &[u8],
) -> Result<(), Refusal> {
    use crate::fasr_next::msc as m;
    use crate::goldilocks::Goldilocks3 as G3;
    let no = |w: &str| refuse::<()>(Site::Input, w.to_string());
    // Before any event: N_l = the claims, the 3 mask claims and the lin list.
    let n_all = claims.iter().map(|c| c.len() as u64).sum::<u64>() + 3 + wire.len() as u64;
    if m::check_layer_count(n_all, wire.len(), n_lin_sched).is_none() {
        return no(if n_all > m::N_BOUND_LAYER { "layer claim count above bound" } else { "layer n_lin differs from the schedule count" });
    }
    let Some(c1) = cs.iter().find(|c| c.oracle == 1) else {
        return no("copy tie: no oracle 1 commitment in the layer opening");
    };
    let Some(slot) = m::layer_slot(c1.log_n) else {
        return no("copy tie: oracle 1 too small for the layer mask slot");
    };
    let Some(groups) = m::groups_from_items(slot, items) else {
        return no("copy tie: empty or misplaced group list");
    };
    let conv = |l: &[super::verify::LinClaim]| l.iter().map(m::from_vf::<G3>).collect::<Option<Vec<_>>>();
    let (Some(w), Some(d)) = (conv(wire), conv(derived)) else {
        return no("copy tie: claim limbs");
    };
    if m::check_forms_in(m::OpeningKind::Layer, &w).is_none() {
        return no("lin form: the wire list breaks a form of the layer opening");
    }
    if m::check_copy_values(slot, &w, &d).is_none() {
        return no("copy tie: a slot claim value differs from the derived one");
    }
    if m::check_matches(&w, &d).is_none() {
        return no("lin match: the wire list differs from the derived list");
    }
    if m::check_copy_tie(slot, &groups, &d).is_none() {
        return no("copy tie: read counts of the slot groups");
    }
    super::verify::run_layer_lin(ch, st, p, cs, claims, derived, proof)
}

/// The prefix of a deferred layer (`n_g >= 2`, 11.7 (d) item 2, DF-2): 10.7
/// T1-T6 and the checks V2, V3 on `C_l`; `wire` is exactly the prefix wire
/// (bytes left over: `Shape`, before T1). Returns the deferred record.
pub fn verify_prefix<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    check_layer_v4(st)?;
    run_prefix(ch, st, p, cs, claims, wire)
}

/// [`verify_prefix`] with no statement door (KAT `Params`).
#[cfg(test)]
pub(crate) fn verify_prefix_rec<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    run_prefix(ch, st, p, cs, claims, wire)
}

/// [`verify_prefix`] for test shapes (settled `Params` kept).
#[cfg(any(test, feature = "test-support"))]
pub fn verify_prefix_test<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    if st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    run_prefix(ch, st, p, cs, claims, wire)
}

fn run_prefix<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    check_field_regime(st)?;
    let s = schedule(p, cs, claims_in)?;
    check_header(st, p, cs)?;
    let h1 = is_hiding(cs[0].mode);
    let mut rd = Reader { b: wire, at: 0 };
    let mut lay = Layout { len: wire.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    if rd.at != wire.len() {
        return refuse(Site::Shape, format!("{} bytes left over after the prefix", wire.len() - rd.at));
    }
    let claims = canonical(&with_mask_claims(cs, claims_in, pw.zk_vals(), ORACLE_MASK));
    let t2 = t2_sections(cs, &claims, h1, ORACLE_MASK, None);
    let (slots, values) = batch_of(&claims, &[], mask_index(cs, ORACLE_MASK));
    let pre = prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?;
    Ok(DeferRecord { layer: st.layer, params: *p, cs: cs.to_vec(), ell_max: s.ell_max, r: pre.r, alpha: pre.alpha, v: pre.v })
}

/// The group end of the group of `l_b` (11.7 (d) item 3) on `C_(l_b)`,
/// right after the prefix of `l_b`: E1 from `recs` (the store's own records
/// of the group, ascending `l`; never from the proof: DF-8, H4), E2-E5,
/// then 10.7 T7-T11 on `H = sum_s delta^s h_(l_s)`. `wire`: the group-end
/// wire (item 7).
pub fn verify_group_end<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
) -> Result<(), Refusal> {
    run_group_end(ch, sch, l_b, recs, wire, None, None)
}

/// [`verify_group_end`] recording the wire, or (a T-D2 mutant) taking each
/// `v_l` from `v_from_proof` in place of the record.
#[cfg(test)]
pub(crate) fn verify_group_end_with<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
    rec: Option<&mut Layout>,
    v_from_proof: Option<&[E]>,
) -> Result<(), Refusal> {
    run_group_end(ch, sch, l_b, recs, wire, rec, v_from_proof)
}

/// `eq(a, b) = prod_i (a_i b_i + (1 - a_i)(1 - b_i))`.
fn eq_pts(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::ONE, |acc, (&x, &y)| acc * gf::eq1(x, y))
}

/// Powers `c^s` for `s < n`; `s` counts in ascending `l` (descending in
/// a test with the rule off).
fn group_powers(c: E, n: usize) -> Vec<E> {
    let mut v = Vec::with_capacity(n);
    let mut a = E::ONE;
    for _ in 0..n {
        v.push(a);
        a = a * c;
    }
    if !rule(Rule::Ascending) {
        v.reverse();
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn run_group_end<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
    rec: Option<&mut Layout>,
    v_from_proof: Option<&[E]>,
) -> Result<(), Refusal> {
    // Statement and records, before any event.
    sch.check()?;
    let differ = "C2' schedule differs from the statement";
    let bad = |w: String| refuse::<()>(Site::Statement, w);
    if sch.n_g < 2 {
        return bad(format!("{differ}: no group end at n_g = {}", sch.n_g));
    }
    if l_b % sch.n_g != 0 || l_b + sch.n_g > sch.layers {
        return bad(format!("{differ}: layer {l_b} does not end a group"));
    }
    let n_g = sch.n_g as usize;
    if recs.len() != n_g || recs.iter().zip(l_b..).any(|(r, l)| r.layer != l) {
        return bad(format!("{differ}: the records are not the group of layer {l_b} in ascending l"));
    }
    let r0 = &recs[0];
    if recs.iter().any(|r| r.params != r0.params || r.ell_max != r0.ell_max) {
        return bad(format!("{differ}: layers of 1 group differ in Params or ell_max"));
    }
    if recs.iter().any(|r| r.mode() != sch.mode) {
        return bad(format!("{differ}: a record's mode is not the statement's"));
    }
    let p = r0.params;
    let ell_max = r0.ell_max as usize;
    let s: Schedule = sizes(&p, r0.ell_max)?;

    // Group-end wire: E3 rounds, E4 values, then 10.7 items 3-6; openings later.
    let mut rd = Reader { b: wire, at: 0 };
    let mut lay = Layout { len: wire.len(), ..Layout::default() };
    lay.sc_reduce = rd.at;
    let (dred_raw, dred) = rd.es(3 * ell_max, "dred_round")?;
    lay.row_vals = rd.at;
    let (dvals_raw, w) = rd.es(n_g, "dvals")?;
    let tw = rd.tail_items(&p, &s, &mut lay)?;

    // E1, E2.
    ch.absorb(DEFER, &defer_payload(sch.n_g, recs));
    let beta = challenge(ch, BETA);
    let bp = group_powers(beta, n_g);
    let v: Vec<E> = match v_from_proof {
        Some(v) => v.to_vec(),
        None => recs.iter().map(|r| r.v).collect(),
    };
    let mut claim = E::ZERO;
    for (b, vs) in bp.iter().zip(&v) {
        claim = claim + *b * *vs;
    }
    // E3: sum_x sum_s beta^s eq(r_s, x) h_s(x), degree 2, to r*.
    let mut rstar = Vec::with_capacity(ell_max);
    for i in 0..ell_max {
        let sr = [dred[3 * i], dred[3 * i + 1], dred[3 * i + 2]];
        if live(Site::DeferReduce) && sr[0] + sr[1] != claim {
            return refuse(Site::DeferReduce, format!("round {i}"));
        }
        ch.absorb(DRED_ROUND, &dred_raw[72 * i..72 * i + 72]);
        rstar.push(challenge(ch, DRED_CH));
        claim = gf::interp2(&sr, rstar[i]);
    }
    // E4, E5 (DF-6: the `w` values before `delta`).
    let delta = if rule(Rule::DeltaAfterDvals) {
        ch.absorb(DVALS, dvals_raw);
        challenge(ch, DELTA)
    } else {
        let d = challenge(ch, DELTA);
        ch.absorb(DVALS, dvals_raw);
        d
    };
    let mut fin = E::ZERO;
    for ((b, ws), r) in bp.iter().zip(&w).zip(recs) {
        fin = fin + *b * eq_pts(&r.r, &rstar) * *ws;
    }
    if live(Site::DeferFinal) && fin != claim {
        return refuse(Site::DeferFinal, "sum beta^s eq(r_s, r*) w_s != last round value");
    }
    let dp = group_powers(delta, n_g);
    let mut sigma = E::ZERO;
    for (d, ws) in dp.iter().zip(&w) {
        sigma = sigma + *d * *ws;
    }
    // T7-T11 on H: base openings of every layer in ascending l, each with
    // its own alpha powers times delta^s.
    let layer_s: Vec<Schedule> = recs
        .iter()
        .map(|r| {
            let mut sl = s.clone();
            sl.ell = r.cs.iter().map(|c| c.log_n - c.log_m).collect();
            sl
        })
        .collect();
    let mut srcs: Vec<BaseSrc> = Vec::new();
    for ((r, sl), d) in recs.iter().zip(&layer_s).zip(&dp) {
        srcs.extend(base_srcs(&r.cs, sl, r.alpha, *d, base_domain));
    }
    let salted = r0.cs[0].salted();
    rounds_t7_t11(ch, &p, &s, &srcs, &tw, tail_domain, &rstar, sigma, salted, &mut rd, lay, rec)
}

/// The openings of 1 proof (O-D5; 11.7 (d) item 6), kept by the caller:
/// [`OpenLedger::open`] before T1 of every layer opening, prefix and `O_end`
/// refuses a 2nd opening of a commitment; after `O_end`, a claim on oracle 5
/// or 6 is refused.
#[derive(Clone, Debug, Default)]
pub struct OpenLedger {
    opened: std::collections::BTreeSet<(u32, u32)>,
    end_done: bool,
}

impl OpenLedger {
    /// Notes the commitments `(layer field, oracle)` of 1 opening.
    pub fn open(&mut self, cs: &[Commitment]) -> Result<(), Refusal> {
        if cs.iter().any(|c| self.opened.contains(&(c.layer, c.oracle))) {
            return refuse(Site::Input, "2nd opening of a commitment");
        }
        self.opened.extend(cs.iter().map(|c| (c.layer, c.oracle)));
        if cs.iter().any(|c| c.layer == END_LAYER_FIELD) {
            self.end_done = true;
        }
        Ok(())
    }
    /// A new claim on `oracle`: refused on 5 or 6 once `O_end` ran.
    pub fn claim(&self, oracle: u32) -> Result<(), Refusal> {
        if self.end_done && (oracle == ORACLE_MODEL || oracle == ORACLE_BOUNDARY) {
            return refuse(Site::Input, "claim after the proof-end opening");
        }
        Ok(())
    }
}

impl OpenLedger {
    /// A linear claim of a producer (11.6 (b)): refused once `O_end` ran,
    /// like [`Self::claim`] (C2-4: the port batch that fixes `z*` and `y`
    /// is closed before `T2` of `O_end`).
    pub fn lin_claim(&self) -> Result<(), Refusal> {
        self.claim(ORACLE_BOUNDARY)
    }
}

// ---- (c2): the port's joined openings as linear claims (spec 11.4 (c2))

/// The joined point does not have the arity the statement gives.
pub const NAME_C2_ARITY: &str = "joined point arity differs from the statement";
/// The layout has no slot table, or a slot of the wrong size.
pub const NAME_C2_LAYOUT: &str = "boundary slot table does not fit the joined message";

/// A slot of oracle 6. `private`: not a forward public-boundary slot
/// ([`fwd_public_slot`]); a single claim on it is refused under private weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundarySlot {
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
    pub private: bool,
}

/// The boundary slots of `PE(1, seq, layers)` by the rule of 11.4 (c), (l):
/// `x0`, `rowscale_mult`, `msc`, 5 logit columns, `logit_limb_mult`, then
/// `2 L + 1` row-scale vectors; decreasing size, ties in this order, no
/// gap. `None` if the layout is not registered. The forward table; at the 1B
/// layouts the only table.
pub fn boundary_slot_table(seq: u32, layers: u32) -> Option<Vec<BoundarySlot>> {
    boundary_slot_table_opts(seq, layers, PeOpts::FWD)
}

/// [`boundary_slot_table`] with the slot options `o` (B5): at a Nano layout
/// with `o.bwd` the table adds `g_embedding`, `g_{gate,up,down}_l`,
/// `g_{wq,wo}_l`, `g_{wk,wv}_l`, (gains) `g_{attn,mlp}_norm_l`,
/// `g_final_norm`, `tgt` and `drms_dot_i` (listed order in [`boundary_wants`]),
/// sorted by decreasing size with the forward slots first on ties. `None` at
/// a layout that does not take `o`.
pub fn boundary_slot_table_opts(seq: u32, layers: u32, o: impl Into<PeOptsEx>) -> Option<Vec<BoundarySlot>> {
    let o = o.into();
    let shape = (1, seq, layers);
    pe_shapes_opts(shape, o)?;
    let want = boundary_wants(&PeGeo::of_shape(shape)?, o);
    let mut idx: Vec<usize> = (0..want.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(want[i].1), i));
    let mut at = 0u64;
    let mut out = Vec::with_capacity(want.len());
    for i in idx {
        let (name, log_size) = &want[i];
        out.push(BoundarySlot { name: name.clone(), offset: at, log_size: *log_size, private: !fwd_public_slot(name) });
        at += 1u64 << log_size;
    }
    Some(out)
}

/// `(offset, log_size)` of a named slot of `PE(1, seq, layers)` at options `o`.
fn slot_lookup_opts(seq: u32, layers: u32, o: PeOptsEx) -> Option<impl Fn(&str) -> Option<(u64, u32)>> {
    let t = boundary_slot_table_opts(seq, layers, o)?;
    Some(move |n: &str| t.iter().find(|s| s.name == n).map(|s| (s.offset, s.log_size)))
}

/// `prod (1 - z_j)` over the pad coordinates (rule 2).
fn pad_factor(z_pad: &[E]) -> E {
    z_pad.iter().fold(E::ONE, |a, &z| a * (E::ONE - z))
}

/// `eq(z, bin(p))`, bit `j` of `p` against `z[j]`.
fn eq_bin(z: &[E], p: u64) -> E {
    z.iter().enumerate().fold(E::ONE, |a, (j, &zj)| a * if (p >> j) & 1 == 1 { zj } else { E::ONE - zj })
}

/// The linear claim of the row-scale joined opening (11.4 (c2) row 1), from
/// the verifier's own joined point `z*` (row coordinates, slot coordinates,
/// then the pad coordinates, whose count is the layout's, never an input) and the opening's value `y` (the port
/// batch final). `y - c0` is never an input: `c0 = 1 - P S` is computed
/// here, `P = prod (1 - z_pad)` and `S = sum_{p < 2 L + 1} eq(z_hi, bin(p))`.
/// 1 term per vector `v = 0 .. 2 L`: the port slot is `v + 1` (`v = 2 l`
/// attention norm of layer `l`, `v = 2 l + 1` its MLP norm) and 0 for the
/// final norm `v = 2 L`.
pub fn rowscale_claim(shape: (u32, u32, u32), z: &[E], y: E) -> Result<LinClaim, Refusal> {
    rowscale_claim_opts(shape, PeOpts::FWD, z, y)
}

/// [`rowscale_claim`] at the slot table of the options `o` (the backward
/// layout moves every slot below the gradient slots, B5).
pub fn rowscale_claim_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let Some(n_pad) = n_pad_vars_rowscale(shape) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE{shape:?} is not a mode-7 layout"));
    };
    rowscale_claim_pad_opts(shape, o, n_pad, z, y)
}

/// [`rowscale_claim`] with the pad count given (KAT cases with a forced pad).
pub(crate) fn rowscale_claim_pad(shape: (u32, u32, u32), n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    rowscale_claim_pad_opts(shape, PeOpts::FWD, n_pad_vars, z, y)
}

pub(crate) fn rowscale_claim_pad_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>, n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let (b, seq, layers) = shape;
    let (Some(find), 1) = (slot_lookup_opts(seq, layers, o.into()), b) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    };
    rowscale_claim_in(&find, ceil_log2(seq as u64), layers, n_pad_vars, z, y)
}

/// Least arity of a hiding joined message at the shipped `T = 342`: the
/// first `n_vars` at which `hiding_is_a_promise_here` holds (13: read off the
/// 3 first layouts, whose pads are 4, 0, 0 for bases 9, 13, 18).
pub const JOINED_MIN_VARS: u32 = 13;

/// Pad coordinates of the row-scale joined message at a mode-7 layout (E-12):
/// public, from the shape: `13 - (ceil(log2 S) + ceil(log2 (2 L + 1)))`
/// down to 0, so 4 at `PE(1, 128, 1)`, 0 at the other 2 first layouts, 0 at
/// `PE(1, 256, 8)` and `PE(1, 8192, 8)`, 2 at `PE(1, 256, 2)`. `None` at a
/// layout that has no mode 7.
pub fn n_pad_vars_rowscale(shape: (u32, u32, u32)) -> Option<u32> {
    if !pe_mode7_ok(shape) {
        return None;
    }
    let base = ceil_log2(shape.1 as u64) + ceil_log2(2 * shape.2 as u64 + 1);
    Some(JOINED_MIN_VARS.saturating_sub(base))
}

/// Pad coordinates of the logit-row joined message (E-12): 0 at every
/// mode-7 layout (the message has `n_vocab + 1 + 3 >= 16` variables).
pub fn n_pad_vars_logit(shape: (u32, u32, u32)) -> Option<u32> {
    let g = PeGeo::of_shape(shape)?;
    pe_mode7_ok(shape).then_some(JOINED_MIN_VARS.saturating_sub(g.n_vocab + 1 + 3))
}

/// [`rowscale_claim`] on any slot table (test layouts).
pub(crate) fn rowscale_claim_in(
    find: &dyn Fn(&str) -> Option<(u64, u32)>,
    n_row: u32,
    layers: u32,
    n_pad_vars: u32,
    z: &[E],
    y: E,
) -> Result<LinClaim, Refusal> {
    let n_slots = 2 * layers as u64 + 1;
    let n_slot_vars = ceil_log2(n_slots) as usize;
    let (r, s) = (n_row as usize, n_slot_vars);
    if z.len() != r + s + n_pad_vars as usize {
        return refuse(Site::Input, format!("{NAME_C2_ARITY}: {} coordinates, {} expected", z.len(), r + s + n_pad_vars as usize));
    }
    let (z_lo, rest) = z.split_at(r);
    let (z_hi, z_pad) = rest.split_at(s);
    let p = pad_factor(z_pad);
    let live = (0..n_slots).fold(E::ZERO, |a, q| a + eq_bin(z_hi, q));
    let c0 = E::ONE - p * live;
    let mut terms = Vec::with_capacity(n_slots as usize);
    for v in 0..n_slots {
        let slot = if v == 2 * layers as u64 { 0 } else { v + 1 };
        let Some((offset, log_size)) = find(&format!("rowscale_vec_{v}")) else {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_vec_{v}"));
        };
        if log_size != n_row {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_vec_{v} has {log_size} variables"));
        }
        terms.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: z_lo.to_vec(), coef: p * eq_bin(z_hi, slot) });
    }
    Ok(LinClaim { terms, value: y - c0 })
}

/// The linear claim of the committed logit row's joined opening (11.4 (c2)
/// row 2): point `[v (n_v) | i (1) | slot (3) | pad]`, `R = 1`, filler zero,
/// so the value is `y`. 5 terms `(logit_k, z_v, P (1 - z_i) eq(z_s,
/// bin(p_k)))` with `p_0 = 0` and `p_k = 3 + k` for `k = 1 .. 4`.
pub fn logit_claim(shape: (u32, u32, u32), z: &[E], y: E) -> Result<LinClaim, Refusal> {
    logit_claim_opts(shape, PeOpts::FWD, z, y)
}

/// [`logit_claim`] at the slot table of the options `o`; the column width is
/// the layout's `n_vocab` (17 at 1B, 12 at Nano, B5).
pub fn logit_claim_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let Some(n_pad) = n_pad_vars_logit(shape) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE{shape:?} is not a mode-7 layout"));
    };
    logit_claim_pad_opts(shape, o, n_pad, z, y)
}

/// [`logit_claim`] with the pad count given (KAT cases with a forced pad).
pub(crate) fn logit_claim_pad(shape: (u32, u32, u32), n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    logit_claim_pad_opts(shape, PeOpts::FWD, n_pad_vars, z, y)
}

pub(crate) fn logit_claim_pad_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>, n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let (b, seq, layers) = shape;
    let (Some(find), Some(g), 1) = (slot_lookup_opts(seq, layers, o.into()), PeGeo::of_shape(shape), b) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    };
    logit_claim_in(&find, g.n_vocab, n_pad_vars, z, y)
}

/// [`logit_claim`] on any slot table and vocabulary width (test layouts).
pub(crate) fn logit_claim_in(
    find: &dyn Fn(&str) -> Option<(u64, u32)>,
    n_v: u32,
    n_pad_vars: u32,
    z: &[E],
    y: E,
) -> Result<LinClaim, Refusal> {
    let nv = n_v as usize;
    let want = nv + 1 + 3 + n_pad_vars as usize;
    if z.len() != want {
        return refuse(Site::Input, format!("{NAME_C2_ARITY}: {} coordinates, {want} expected", z.len()));
    }
    let (z_v, rest) = z.split_at(nv);
    let (z_i, rest) = (rest[0], &rest[1..]);
    let (z_s, z_pad) = rest.split_at(3);
    let p = pad_factor(z_pad);
    let mut terms = Vec::with_capacity(5);
    for k in 0..5u64 {
        let slot = if k == 0 { 0 } else { 3 + k };
        let Some((offset, log_size)) = find(&format!("logit_col_{k}")) else {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: logit_col_{k}"));
        };
        if log_size != n_v {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: logit_col_{k} has {log_size} variables"));
        }
        let coef = p * (E::ONE - z_i) * eq_bin(z_s, slot);
        terms.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: z_v.to_vec(), coef });
    }
    Ok(LinClaim { terms, value: y })
}

/// ZKKAT's t-view KAT v2 (read by the MSC and TView tests).
#[cfg(all(test, feature = "field_k3"))]
pub(crate) const KAT_TVIEW_V2: &str = include_str!("kat/c2p_kat_msc_tview_v2.txt");

#[cfg(test)]
#[path = "tests_c2lin.rs"]
mod tests_c2lin;

/// Llama Nano 8M layouts (TV M1 sprint spec 1.1, 1.2 B1 to B5; D-S2) and the
/// 1B regression rows. Written from the spec formulas, not from prover code.
#[cfg(test)]
mod tests_nano {
    use super::*;

    const NANO_SHAPES: [(u32, u32, u32); 4] = [(1, 256, 1), (1, 256, 2), (1, 256, 8), (1, 8192, 8)];

    fn find(t: &[BoundarySlot], n: &str) -> (u64, u32) {
        let s = t.iter().find(|s| s.name == n).unwrap_or_else(|| panic!("slot {n}"));
        (s.offset, s.log_size)
    }

    /// The 1B registry, shapes and table are the v1.4.4 values (no regression).
    #[test]
    fn the_1b_layouts_are_unchanged() {
        let reg = pe_registered();
        assert_eq!(reg.len(), 16 + 5);
        let at = |s, l| reg.iter().find(|r| r.0 == (1, s, l)).map(|r| (r.1, r.2)).unwrap();
        assert_eq!(at(4096, 16), ((31, 6), (24, 3)));
        assert_eq!(at(128, 1), ((30, 6), (21, 3)));
        assert_eq!(at(128, 16), ((31, 6), (21, 3)));
        assert_eq!(pe_census((1, 4096, 16), PeOpts::FWD), Some((1_509_949_440, 9_998_336)));
        let t = boundary_slot_table(4096, 16).unwrap();
        assert_eq!(find(&t, "x0"), (0, 23));
        assert_eq!(find(&t, "rowscale_mult"), (8_388_608, 19));
        assert_eq!(find(&t, "msc"), (8_912_896, 18));
        assert_eq!(find(&t, "logit_col_0"), (9_175_040, 17));
        assert_eq!(find(&t, "logit_limb_mult"), (9_830_400, 15));
        assert_eq!(find(&t, "rowscale_vec_0"), (9_863_168, 12));
        assert!(pe_mode7_ok((1, 4096, 16)) && pe_mode7_ok((1, 128, 1)) && pe_mode7_ok((1, 128, 16)));
        assert!(!pe_mode7_ok((1, 128, 2)) && !pe_mode7_ok((1, 4096, 8)));
        assert_eq!(pe_shapes_opts((1, 4096, 16), PeOpts::M1_BWD), None, "no 1B backward layout");
        assert!(boundary_slot_table_opts(4096, 16, PeOpts::M1_BWD).is_none());
        assert_eq!(
            [(1, 128, 1), (1, 128, 16), (1, 4096, 16)].map(|s| n_pad_vars_rowscale(s).unwrap()),
            [4, 0, 0]
        );
        assert_eq!(n_pad_vars_logit((1, 4096, 16)), Some(0));
    }

    /// B1, B2, B3: the registry keys on dims, the census follows the formulas.
    #[test]
    fn the_nano_census_is_the_spec_1_1_table() {
        let want_model = 2 * (1u64 << 20) + 8 * 950_272;
        assert_eq!(want_model, 9_699_328);
        assert_eq!(pe_census((1, 256, 8), PeOpts::FWD), Some((9_699_328, 909_568)));
        let params = (1u64 << 20) + 8 * 950_272 + 8 * 512 + 256;
        assert_eq!(params, 8_655_104);
        // forward + the gradient slots + tgt (2^20) + drms_dot (17 x 2^8) + ce_denom (2^8)
        let bwd = 909_568 + params + (1 << 20) + 17 * 256 + 256;
        assert_eq!(bwd, 10_617_856);
        assert_eq!(pe_census((1, 256, 8), PeOpts::M1_BWD), Some((9_699_328 + 17 * 256, bwd)));
        // C3: no gain slots anywhere
        let c3 = 909_568 + (params - 17 * 256) + (1 << 20) + 17 * 256 + 256;
        assert_eq!(pe_census((1, 256, 8), PeOpts::M1_BWD_C3), Some((9_699_328, c3)));
        // L = 2 and S = 8192
        assert_eq!(pe_census((1, 256, 2), PeOpts::FWD), Some((2 * (1 << 20) + 2 * 950_272, 2_u64.pow(16) + (1 << 19) + (1 << 18) + 5 * 4096 + (1 << 15) + 5 * 256)));
        assert_eq!(pe_census((1, 8192, 8), PeOpts::FWD).unwrap().1, (1 << 21) + (1 << 19) + (1 << 18) + 5 * 4096 + (1 << 15) + 17 * 8192);
        for s in [(1, 64, 8), (1, 256, 3), (1, 256, 16), (1, 8192, 1), (1, 4096, 8 + 9), (2, 256, 8)] {
            assert!(pe_shapes(s).is_none(), "{s:?}");
        }
    }

    /// B4 and D-S2: shapes with the mode-7 pads (2^19 per model row), the
    /// floor 19 and the ceiling 25 on `ell_max`, rows longer than the pads.
    #[test]
    fn the_nano_shapes_pass_the_mode7_floor_and_ceiling() {
        assert_eq!(pe_shapes((1, 256, 8)), Some(((26, 6), (20, 3))));
        assert_eq!(pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD), Some(((26, 6), (24, 3))));
        let mut n = 0;
        for (sh, o, (mn, mm), (bn, bm)) in pe_registered_nano() {
            let ell = (mn - mm).max(bn - bm);
            assert!(ell >= super::super::verify::ZK_E_MIN_ELL && ell <= super::super::verify::ZK_MAX_ELL, "{sh:?} {o:?}: ell_max {ell}");
            assert!((1u64 << (mn - mm)) > super::super::verify::ZK_PAD_COEFFS_MODEL, "{sh:?}: model rows hold the pads");
            assert!((1u64 << (bn - bm)) > super::super::verify::ZK_PAD_COEFFS_BOUNDARY, "{sh:?}: boundary rows hold the pads");
            let (mc, bc) = pe_census(sh, o).unwrap();
            assert!(mc + (super::super::verify::ZK_PAD_COEFFS_MODEL << mm) <= 1u64 << mn, "{sh:?} {o:?}: model pads");
            assert!(bc + (super::super::verify::ZK_PAD_COEFFS_BOUNDARY << bm) <= 1u64 << bn, "{sh:?} {o:?}: boundary pads");
            n += 1;
        }
        assert_eq!(n, 16, "4 shapes x 4 option sets");
        // mutant control: the open-profile pads (512) give the model row 2^18 < 2^19
        let open = ceil_log2(9_699_328 + (512 << 6));
        assert_eq!(open, 24);
        assert!((1u64 << (open - 6)) <= super::super::verify::ZK_PAD_COEFFS_MODEL, "the census shape is refused in mode 7");
        for s in NANO_SHAPES {
            assert_eq!(pe_mode7_ok(s), s != (1, 256, 1), "{s:?}");
        }
    }

    /// B5: slots aligned, disjoint, sorted by decreasing size, no gap.
    #[test]
    fn every_nano_table_is_aligned_disjoint_and_gapless() {
        for (sh, o, _, (bn, bm)) in pe_registered_nano() {
            let t = boundary_slot_table_opts(sh.1, sh.2, o).unwrap();
            let mut end = 0u64;
            let mut prev = u32::MAX;
            for s in &t {
                assert_eq!(s.offset, end, "{sh:?} {o:?}: gap before {}", s.name);
                assert_eq!(s.offset % (1u64 << s.log_size), 0, "aligned {}", s.name);
                assert!(s.log_size <= prev, "decreasing size at {}", s.name);
                prev = s.log_size;
                end += 1u64 << s.log_size;
            }
            assert_eq!(end, pe_census(sh, o).unwrap().1);
            assert!(end + (super::super::verify::ZK_PAD_COEFFS_BOUNDARY << bm) <= 1u64 << bn);
            let mut names: Vec<_> = t.iter().map(|s| s.name.as_str()).collect();
            names.sort();
            names.dedup();
            assert_eq!(names.len(), t.len(), "unique names");
        }
    }

    /// B5 values at `PE(1, 256, 8)`, forward and with the M1 backward slots.
    #[test]
    fn the_nano_slot_offsets_are_the_hand_derived_values() {
        let f = boundary_slot_table(256, 8).unwrap();
        assert_eq!(f.len(), 3 + 5 + 1 + 17);
        assert_eq!(find(&f, "rowscale_mult"), (0, 19));
        assert_eq!(find(&f, "msc"), (524_288, 18));
        assert_eq!(find(&f, "x0"), (786_432, 16));
        assert_eq!(find(&f, "logit_limb_mult"), (851_968, 15));
        assert_eq!(find(&f, "logit_col_0"), (884_736, 12));
        assert_eq!(find(&f, "logit_col_4"), (884_736 + 4 * 4096, 12));
        assert_eq!(find(&f, "rowscale_vec_0"), (905_216, 8));
        assert_eq!(find(&f, "rowscale_vec_16"), (905_216 + 16 * 256, 8));
        let b = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD).unwrap();
        assert_eq!(b.len(), 3 + 5 + 1 + 17 + (1 + 24 + 16 + 16 + 17 + 1 + 17 + 1));
        assert_eq!(find(&b, "g_embedding"), (0, 20));
        assert_eq!(find(&b, "tgt"), (1 << 20, 20));
        assert_eq!(find(&b, "rowscale_mult"), (1 << 21, 19));
        assert_eq!(find(&b, "msc"), ((1 << 21) + (1 << 19), 18));
        assert_eq!(find(&b, "g_gate_0"), ((1 << 21) + (1 << 19) + (1 << 18), 18));
        assert_eq!(find(&b, "g_up_0"), ((1 << 21) + (1 << 19) + 2 * (1 << 18), 18));
        assert_eq!(find(&b, "g_down_7"), ((1 << 21) + (1 << 19) + 24 * (1 << 18), 18));
        // 2^16: x0 first (forward slot), then g_wq_*, g_wo_*
        let w = (1u64 << 21) + (1 << 19) + 25 * (1 << 18);
        assert_eq!(find(&b, "x0"), (w, 16));
        assert_eq!(find(&b, "g_wq_0"), (w + (1 << 16), 16));
        assert_eq!(find(&b, "g_wo_7"), (w + (1 << 16) * 16, 16));
        assert_eq!(find(&b, "logit_limb_mult").1, 15);
        // 2^8 class: rowscale_vec first, then the gains, then drms_dot, then ce_denom
        let (rv0, _) = find(&b, "rowscale_vec_0");
        assert_eq!(find(&b, "g_attn_norm_0"), (rv0 + 17 * 256, 8));
        assert_eq!(find(&b, "g_final_norm"), (rv0 + (17 + 16) * 256, 8));
        assert_eq!(find(&b, "drms_dot_0"), (rv0 + (17 + 17) * 256, 8));
        assert_eq!(find(&b, "drms_dot_16"), (rv0 + (17 + 17 + 16) * 256, 8));
        assert_eq!(find(&b, "ce_denom"), (rv0 + 51 * 256, 8));
        assert_eq!(rv0 + 52 * 256, pe_census((1, 256, 8), PeOpts::M1_BWD).unwrap().1);
        assert!(f.iter().all(|s| s.name != "ce_denom"), "forward has no ce_denom");
        // S = 8192: x0 (2^21) leads, tgt is 2^25
        let t = boundary_slot_table_opts(8192, 8, PeOpts::M1_BWD).unwrap();
        assert_eq!(find(&t, "tgt").1, 25);
        assert_eq!(find(&t, "tgt").0, 0);
        assert_eq!(find(&t, "drms_dot_0").1, 13);
    }

    /// Statement door: Nano statements pass `check_end`; the spec 1.1 census
    /// shape (24, 6) and a 1B-dims statement on a Nano layout are refused.
    #[test]
    fn check_end_takes_the_nano_statements_only_at_their_shapes() {
        let est = |mo, bo, m| EndStatement { st: Statement::proof_end_at(mo, bo, m), model_root: [1; 32], boundary_root: [2; 32], weights_hidden: m == MODE_H1K3E };
        let mut n = 0;
        for (_, _, mo, bo) in pe_registered_nano() {
            for m in [MODE_OPEN, MODE_H1K3E] {
                assert!(check_end(&est(mo, bo, m)).is_ok(), "{mo:?} {bo:?} mode {m}");
                n += 1;
            }
        }
        assert_eq!(n, 32);
        // mutant controls: each must be refused
        assert!(check_end(&est((24, 6), (20, 3), MODE_H1K3E)).is_err(), "open-pad census shape");
        assert!(check_end(&est((26, 6), (24, 3), MODE_H1K3E)).is_ok(), "control: M1 shape");
        assert!(check_end(&est((26, 6), (21, 3), MODE_H1K3E)).is_err(), "1B boundary on a Nano model");
        assert!(check_end(&est((31, 6), (24, 3), MODE_H1K3E)).is_ok(), "control: the 1B layout still passes");
    }

    fn end_est(mo: (u32, u32), bo: (u32, u32), m: u8) -> EndStatement {
        EndStatement {
            st: Statement::proof_end_at(mo, bo, m),
            model_root: [1; 32],
            boundary_root: [2; 32],
            weights_hidden: m == MODE_H1K3E,
        }
    }

    /// `PE(1, 256, 1)` is not on the mode-7 list: refused in mode 7 at every
    /// option set by the declared shape; mode 0 and the mode-7 rows pass.
    #[test]
    fn pe_1_256_1_is_refused_in_mode_7() {
        let mut n = 0;
        for o in PeOpts::NANO_SETS {
            let (mo, bo) = pe_shapes_opts((1, 256, 1), o).unwrap();
            let r = check_end_at(&end_est(mo, bo, MODE_H1K3E), (1, 256, 1)).unwrap_err();
            assert_eq!(r.site, Site::Statement);
            assert!(r.why.starts_with(NAME_PE_MODE7), "{o:?}: {}", r.why);
            assert!(check_end_at(&end_est(mo, bo, MODE_OPEN), (1, 256, 1)).is_ok(), "mode 0 control {o:?}");
            n += 1;
        }
        assert_eq!(n, 4);
        let mut ok = 0;
        for (sh, _, mo, bo) in pe_registered_nano() {
            if pe_mode7_ok(sh) {
                assert!(check_end_at(&end_est(mo, bo, MODE_H1K3E), sh).is_ok(), "{sh:?}");
                ok += 1;
            }
        }
        assert_eq!(ok, 12, "3 mode-7 Nano shapes x 4 option sets");
        // the shapes alone do not name the layout: M1 at L = 1 is S = 8192 forward
        let (mo, bo) = pe_shapes_opts((1, 256, 1), PeOpts::M1_BWD).unwrap();
        assert_eq!(Some((mo, bo)), pe_shapes((1, 8192, 8)));
        assert!(check_end(&end_est(mo, bo, MODE_H1K3E)).is_ok());
        // nor M1 at L = 8: the chained L = 2 B3 region lifts oracle 6 to (24, 3)
        let (m8, b8) = pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD).unwrap();
        assert_eq!(Some((m8, b8)), pe_shapes_opts((1, 256, 2), PeOpts::M1_BWD_CHAIN));
        let (c8, cb8) = pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD_CHAIN).unwrap();
        assert!(check_end_at(&end_est(c8, cb8, MODE_H1K3E), (1, 256, 2)).is_err(), "not the shapes of PE(1, 256, 2)");
        let (m2, b2) = pe_shapes((1, 128, 2)).unwrap();
        assert!(check_end_at(&end_est(m2, b2, MODE_H1K3E), (1, 128, 2)).is_err(), "1B off the mode-7 list");
        assert!(check_end_at(&end_est(m2, b2, MODE_OPEN), (1, 128, 2)).is_ok());
        let (m1, b1) = pe_shapes((1, 128, 1)).unwrap();
        assert!(check_end_at(&end_est(m1, b1, MODE_H1K3E), (1, 128, 1)).is_ok(), "1B on the list");
    }

    fn layer7(main: (u32, u32), cast: (u32, u32), exp: (u32, u32), mask: Option<(u32, u32)>) -> Statement {
        let sh = |(log_n, log_m): (u32, u32), oracle| Shape { log_n, log_m, oracle };
        let mut shapes = vec![sh(main, 1), sh(cast, 2), sh(exp, 3)];
        let ell = shapes.iter().map(|s| s.log_n - s.log_m).max().unwrap();
        shapes.push(sh(mask.unwrap_or((ell + 1, 1)), ORACLE_MASK));
        Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer: 0, mode: MODE_H1K3E, shapes }
    }

    /// The mode-7 layer floor of oracles 1 to 4: `ell_max` in 19 to 25, rows
    /// above the 2048 pads, the mask `(ell_max + 1, 1)`, a main oracle with
    /// room for the layer mask slot (`log_n >= 21`).
    #[test]
    fn mode7_layer_openings_hold_the_h1k3e_floor_and_the_mask_slot() {
        for a in [false, true] {
            let st = Statement::settled_mode(0, MODE_H1K3E, a);
            assert!(check_layer_zk_e(&st, Some(0)).is_ok(), "settled option {a}");
            assert!(check_layer_v4(&st).is_ok(), "settled option {a} at the door");
        }
        let ok = layer7((31, 6), (21, 3), (27, 3), None);
        assert!(check_layer_zk_e(&ok, Some(1 << 30)).is_ok(), "control: the settled shapes");
        let open = Statement { mode: MODE_OPEN, ..layer7((20, 0), (14, 3), (14, 3), None) };
        assert!(check_layer_zk_e(&open, None).is_ok(), "mode 0 has no pads");
        let cases: [(Statement, Option<u64>, &str); 7] = [
            (layer7((24, 6), (21, 3), (20, 3), None), None, "ell_max 18 below 19"),
            (layer7((32, 6), (21, 3), (27, 3), None), None, "ell_max 26 above 25"),
            (layer7((20, 0), (21, 3), (20, 3), None), None, "main 2^20 has no layer slot"),
            (layer7((31, 6), (14, 3), (27, 3), None), None, "row 2^11 holds only the pads"),
            (layer7((31, 6), (21, 3), (27, 3), Some((27, 1))), None, "mask off (ell_max + 1, 1)"),
            (ok.clone(), Some((1u64 << 31) - (1 << 20) + 1), "data reaches the mask slot"),
            (layer7((31, 9), (21, 3), (27, 3), None), None, "pad sub-cube 2^20 meets the slot"),
        ];
        let mut n = 0;
        for (st, end, what) in &cases {
            let r = check_layer_zk_e(st, *end).unwrap_err();
            assert_eq!(r.site, Site::Statement, "{what}");
            assert!(r.why.starts_with(NAME_LAYER_ZK_E), "{what}: {}", r.why);
            n += 1;
        }
        assert_eq!(n, 7);
    }

    /// The joined-message pads follow the port's own derivation.
    #[test]
    fn the_nano_pad_counts_equal_the_ports_derivation() {
        use crate::committed_logit_row::LogitRowDims;
        use crate::committed_rowscale::{n_pad_vars, n_slot_vars};
        use crate::hash_pcs::HIDING_PCS_QUERIES;
        for shape in [(1u32, 256u32, 8u32), (1, 256, 2), (1, 8192, 8), (1, 128, 1), (1, 128, 16), (1, 4096, 16)] {
            let n_row = ceil_log2(shape.1 as u64) as usize;
            let port = n_pad_vars(n_row + n_slot_vars(shape.2 as usize), HIDING_PCS_QUERIES, true) as u32;
            assert_eq!(n_pad_vars_rowscale(shape), Some(port), "{shape:?} row scales");
            let g = PeGeo::of_shape(shape).unwrap();
            let lg = LogitRowDims::new(g.n_vocab as usize, 1, HIDING_PCS_QUERIES, true).n_pad_vars as u32;
            assert_eq!(n_pad_vars_logit(shape), Some(lg), "{shape:?} logit row");
        }
        assert_eq!(n_pad_vars_rowscale((1, 256, 2)), Some(2));
        assert_eq!(n_pad_vars_rowscale((1, 256, 8)), Some(0));
    }

    /// The joined claims read the slot table of the options.
    #[test]
    fn the_nano_joined_claims_follow_the_slot_table() {
        let sh = (1u32, 256u32, 8u32);
        let z = vec![E::ZERO; 8 + 5];
        for o in [PeOpts::FWD, PeOpts::M1_BWD] {
            let c = rowscale_claim_opts(sh, o, &z, E::ONE).unwrap();
            let t = boundary_slot_table_opts(256, 8, o).unwrap();
            assert_eq!(c.terms.len(), 17);
            for (v, term) in c.terms.iter().enumerate() {
                assert_eq!((term.offset, term.log_size), find(&t, &format!("rowscale_vec_{v}")), "{o:?} vec {v}");
            }
        }
        let f = rowscale_claim(sh, &z, E::ONE).unwrap();
        let b = rowscale_claim_opts(sh, PeOpts::M1_BWD, &z, E::ONE).unwrap();
        assert_ne!(f.terms[0].offset, b.terms[0].offset, "the backward slots move the vectors");
        assert!(rowscale_claim(sh, &z[1..], E::ONE).is_err(), "arity");
        let zl = vec![E::ZERO; 12 + 1 + 3];
        let l = logit_claim_opts(sh, PeOpts::M1_BWD, &zl, E::ONE).unwrap();
        let t = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD).unwrap();
        assert_eq!(l.terms.len(), 5);
        for (k, term) in l.terms.iter().enumerate() {
            assert_eq!((term.offset, term.log_size), find(&t, &format!("logit_col_{k}")));
            assert_eq!(term.point.len(), 12);
        }
        assert!(logit_claim(sh, &vec![E::ZERO; 21], E::ONE).is_err(), "a 1B-width point on a Nano layout");
    }

    /// Stage B.2 spec 3.2 (author: Deepak Buddha): the chained layout adds 11
    /// slots, 2,686,976 cells, and moves `msc` by 2 x 2^20; the shapes stay.
    #[test]
    fn the_chained_layout_is_the_spec_3_2_table() {
        let t = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD_CHAIN).unwrap();
        let a = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD).unwrap();
        assert_eq!((t.len(), a.len()), (130, 119));
        let cells = |t: &[BoundarySlot]| t.iter().map(|s| 1u64 << s.log_size).sum::<u64>();
        assert_eq!((cells(&t), cells(&a)), (13_304_832, 10_617_856));
        assert_eq!(pe_census((1, 256, 8), PeOpts::M1_BWD_CHAIN).unwrap().1, 13_304_832);
        assert_eq!(find(&t, "msc"), (4_718_592, 18));
        assert_eq!(find(&a, "msc"), (2_621_440, 18), "Stage A stays");
        assert_eq!(pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD_CHAIN), Some(((26, 6), (25, 3))));
        // the B3 region: above the 130 slots, below the pads, ell_max 22
        assert_eq!(pe_b3_region((1, 256, 8), PeOpts::M1_BWD_CHAIN), Some((1 << 24, 9_699_328)));
        assert_eq!((1u64 << 24) + 9_699_328, 26_476_544);
        assert_eq!((1u64 << 25) - (super::super::verify::ZK_PAD_COEFFS_BOUNDARY << 3), 33_521_664);
        assert!(pe_b3_region((1, 256, 8), PeOpts::M1_BWD).is_none() && pe_b3_region((1, 256, 8), PeOpts::FWD).is_none());
        for l in 1..=8 {
            assert_eq!(find(&t, &format!("grad_x_{l}")).1, 16);
        }
        assert_eq!((find(&t, "dlogits").1, find(&t, "ce_probs").1, find(&t, "normed_final").1), (20, 20, 16));
        assert!(t.iter().all(|s| s.name != "onehot"), "tgt is reused (P2-8)");
        let c3 = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD_CHAIN_C3).unwrap();
        assert_eq!(c3.len(), 130 - 17);
        // 13 L + 15 Stage A slots, plus L + 3
        assert_eq!(boundary_slot_table_opts(256, 2, PeOpts::M1_BWD_CHAIN).unwrap().len(), 13 * 2 + 15 + 2 + 3);
        assert!(boundary_slot_table_opts(4096, 16, PeOpts::M1_BWD_CHAIN).is_none(), "no 1B chained layout");
        let bad = PeOptsEx { pe: PeOpts::FWD, chain: true };
        assert!(pe_shapes_opts((1, 256, 8), bad).is_none() && boundary_slot_table_opts(256, 8, bad).is_none());
        let every = t.iter().all(|s| s.offset % (1u64 << s.log_size) == 0);
        assert!(every, "aligned");
        assert_eq!(pe_registered_nano().len(), 16, "the forward and Stage A rows stay");
        assert_eq!(pe_registered_nano_chain().len(), 8);
        let mut regions = 0;
        for (sh, o, (_, _), (bn, bm)) in pe_registered_nano_chain() {
            let bc = pe_census(sh, o).unwrap().1;
            let (base, n) = pe_b3_region(sh, o).expect("chained layouts hold the B3 region");
            assert!(bc <= base && base % (1u64 << 20) == 0, "{sh:?} {o:?}: the region is above every slot");
            assert!(base + n + (super::super::verify::ZK_PAD_COEFFS_BOUNDARY << bm) <= 1u64 << bn, "{sh:?} {o:?}: boundary pads");
            assert!(bn - bm <= 25, "{sh:?} {o:?}: ceiling");
            regions += 1;
        }
        assert_eq!(regions, 8);
    }

    /// P0-1 (author: Deepak Buddha): every slot not in the forward table is
    /// private, and the forward public slots are not.
    #[test]
    fn all_non_fwd_o6_slots_are_private() {
        let mut n = 0;
        for l in [8u32, 2] {
            let fwd: Vec<String> = boundary_slot_table_opts(256, l, PeOpts::FWD).unwrap().into_iter().map(|s| s.name).collect();
            for o in PeOptsEx::ALL_NANO {
                for s in boundary_slot_table_opts(256, l, o).unwrap() {
                    assert_eq!(s.private, !fwd.contains(&s.name), "L {l} {o:?} {}", s.name);
                    n += s.private as usize;
                }
            }
            let t = boundary_slot_table_opts(256, l, PeOpts::M1_BWD_CHAIN).unwrap();
            for name in ["grad_x_4", "ce_probs", "dlogits", "normed_final", "tgt", "g_wq_0", "drms_dot_0", "ce_denom"] {
                let hit = l == 8 || name != "grad_x_4";
                assert!(!hit || t.iter().any(|s| s.name == name && s.private), "{name} private at L {l}");
            }
            assert!(t.iter().filter(|s| !s.private).all(|s| fwd.contains(&s.name)));
        }
        assert!(n > 200, "nonzero tested count: {n}");
        // controls: a forward public slot is not private; an unknown name is
        for p in ["x0", "msc", "rowscale_mult", "logit_col_4", "logit_limb_mult", "rowscale_vec_16"] {
            assert!(fwd_public_slot(p), "{p}");
        }
        for q in ["grad_x_1", "logit_col_", "rowscale_vec_x", "x0_", "loss_mask", "onehot"] {
            assert!(!fwd_public_slot(q), "{q}");
        }
    }
}
