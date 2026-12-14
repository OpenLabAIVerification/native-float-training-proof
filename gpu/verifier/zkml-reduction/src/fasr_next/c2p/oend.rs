//! The proof-end opening `O_end` (spec v1.4.1 11.4, 11.5): the registered
//! layout `PE(1, 4096, 16)`, the slot tables, the statement and the
//! self-check verifier.
//!
//! * Oracle 5 (model, `(31, 6)`), oracle 6 (boundary, `(24, 3)`) and, in
//!   mode 7, oracle 7 (mask, 2 E rows, `(26, 1)`), in that T1 order, so the
//!   3 mask claims are the last 3 of T2 (R4). Label field `a` and the T1
//!   layer field are [`END_LAYER`] (opening index 1).
//! * T2 carries `u32 n_lin` and the linear claims after the data sections
//!   and before the mask section ([`super::pcs::LinClaim`]).
//! * Mode 0 (open profile): unsalted, no pads, `K = 2`. Mode 7 (private
//!   profile): salted, 512 pads per row, the mask.
//! * `PE(1, 4096, 16)` and the test layouts `PE(1, 128, 1)`, `PE(1, 128, 16)`
//!   (v1.4.4) are registered; other shapes exist in test builds only
//!   (spec 11.4 (l)).
//! * Llama Nano 8M layouts `PE(1, 256, {1, 2, 8})` and `PE(1, 8192, 8)` (TV
//!   M1 sprint spec 1.2 B2, B3, B5, B9): [`OendGeo`] derives every slot log
//!   from the dims, with the 1B constants as the regression; the Nano slot
//!   tables follow [`model_slots_geo`] and [`boundary_slots_geo`].

use super::params::Params;
use super::pcs::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::FsChain;

/// A named slot of an `O_end` oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotDef {
    pub name: String,
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
}

impl SlotDef {
    pub fn subcube(&self) -> Subcube {
        Subcube { offset: self.offset, log_size: self.log_size }
    }
    /// A claim on this slot (`point.len() == log_size`).
    pub fn claim<E: ChallengeField>(&self, point: Vec<E>, value: E) -> Claim<E> {
        Claim { slot: self.subcube(), point, value }
    }
}

fn slot(name: String, oracle: u32, offset: u64, log_size: u32) -> SlotDef {
    SlotDef { name, oracle, offset, log_size }
}

/// Model slots (11.4 (b)) of a `layers`-layer model: embedding
/// `[0, 2^28)`, unembedding `[2^28, 2^29)`, then `3 L` slots of `2^24`
/// (`gate_l, up_l, down_l`, slot `3 l + j`), `2 L` of `2^22` (`wq_l, wo_l`),
/// `2 L` of `2^20` (`wk_l, wv_l`). `L` is 1 or 16.
pub fn model_slots(layers: u32) -> Vec<SlotDef> {
    let mut v = vec![
        slot("embedding".into(), ORACLE_MODEL, 0, 28),
        slot("unembedding".into(), ORACLE_MODEL, 1 << 28, 28),
    ];
    let l = layers as u64;
    let mlp = 1u64 << 29;
    let att = mlp + 3 * l * (1 << 24);
    let kv = att + 2 * l * (1 << 22);
    for i in 0..layers {
        for (j, n) in ["gate", "up", "down"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, mlp + (3 * i as u64 + j as u64) * (1 << 24), 24));
        }
    }
    for i in 0..layers {
        for (j, n) in ["wq", "wo"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, att + (2 * i as u64 + j as u64) * (1 << 22), 22));
        }
    }
    for i in 0..layers {
        for (j, n) in ["wk", "wv"].iter().enumerate() {
            v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, kv + (2 * i as u64 + j as u64) * (1 << 20), 20));
        }
    }
    v
}

/// End of the model slots of a `layers`-layer model.
pub fn model_cells(layers: u32) -> u64 {
    let l = layers as u64;
    (1 << 29) + 3 * l * (1 << 24) + 2 * l * (1 << 22) + 2 * l * (1 << 20)
}

/// Boundary slots (11.4 (c)): `x0`; in the private profile also the
/// row-scale multiplicities, the MSC slot, 5 logit-row column slots, the
/// logit-limb multiplicities and `2 L + 1` row-scale vectors. The open
/// profile has the same layout with only `x0` holding data, so the table is
/// the same; `private` only says which slots hold data.
pub fn boundary_slots(layers: u32) -> Vec<SlotDef> {
    let b = ORACLE_BOUNDARY;
    let mut v = vec![
        slot("x0".into(), b, 0, 23),
        slot("rowscale_mult".into(), b, 8_388_608, 19),
        slot("msc".into(), b, 8_912_896, 18),
    ];
    for j in 0..5u64 {
        v.push(slot(format!("logit_col_{j}"), b, 9_175_040 + (j << 17), 17));
    }
    v.push(slot("logit_limb_mult".into(), b, 9_830_400, 15));
    for i in 0..(2 * layers as u64 + 1) {
        v.push(slot(format!("rowscale_vec_{i}"), b, 9_863_168 + (i << 12), 12));
    }
    v
}

/// End of the boundary slots (the sum of the census).
pub fn boundary_cells(layers: u32) -> u64 {
    9_863_168 + ((2 * layers as u64 + 1) << 12)
}

/// Boundary slots of `PE(1, seq, layers)` (11.4 (c), (l)): the same slots in
/// decreasing size, listed order on ties (`x0`, `rowscale_mult`, `msc`, 5
/// logit columns, `logit_limb_mult`, `2 L + 1` row-scale vectors of
/// `seq` cells). `seq` is a power of 2.
pub fn boundary_slots_pe(seq: u32, layers: u32) -> Vec<SlotDef> {
    assert!(seq.is_power_of_two(), "seq is a power of 2");
    let rs = seq as u64;
    let log = |n: u64| n.trailing_zeros();
    let mut want: Vec<(String, u64)> = vec![
        ("x0".into(), seq as u64 * 2048),
        ("rowscale_mult".into(), 1 << 19),
        ("msc".into(), 1 << 18),
    ];
    for j in 0..5u64 {
        want.push((format!("logit_col_{j}"), 1 << 17));
    }
    want.push(("logit_limb_mult".into(), 1 << 15));
    for i in 0..(2 * layers as u64 + 1) {
        want.push((format!("rowscale_vec_{i}"), rs));
    }
    let mut idx: Vec<usize> = (0..want.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(want[i].1), i));
    let mut off = 0u64;
    let mut v = Vec::new();
    for i in idx {
        let (name, size) = &want[i];
        assert_eq!(off % size, 0, "{name} aligned");
        v.push(slot(name.clone(), ORACLE_BOUNDARY, off, log(*size)));
        off += size;
    }
    v
}

/// The dims an `O_end` slot table derives from, all `log2` (own copy of the
/// rule of 11.4 (b), (c): the verifier's `PeGeo` is a second derivation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OendGeo {
    /// Vocabulary width of a logit column (1B: 17, Nano: 12).
    pub vocab_log: u32,
    /// `d_model` (1B: 11, Nano: 8).
    pub d_log: u32,
    /// MLP width (1B: 13, Nano: 10).
    pub ff_log: u32,
    /// Head dim (6 at both).
    pub dh_log: u32,
    /// Query heads (1B: 5, Nano: 2).
    pub qh_log: u32,
    /// KV heads (1B: 3, Nano: 0).
    pub kvh_log: u32,
}

impl OendGeo {
    pub const LLAMA_1B: OendGeo = OendGeo { vocab_log: 17, d_log: 11, ff_log: 13, dh_log: 6, qh_log: 5, kvh_log: 3 };
    pub const NANO_8M: OendGeo = OendGeo { vocab_log: 12, d_log: 8, ff_log: 10, dh_log: 6, qh_log: 2, kvh_log: 0 };
    /// The family of a registered sequence length: 256 and 8192 are Nano.
    pub fn of_seq(seq: u32) -> OendGeo {
        if seq == 256 || seq == 8192 { Self::NANO_8M } else { Self::LLAMA_1B }
    }
    fn embed(&self) -> u32 {
        self.vocab_log + self.d_log
    }
    fn mlp(&self) -> u32 {
        self.d_log + self.ff_log
    }
    fn wqo(&self) -> u32 {
        self.qh_log + self.d_log + self.dh_log
    }
    fn wkv(&self) -> u32 {
        self.kvh_log + self.d_log + self.dh_log
    }
}

/// Model slots of a `layers`-layer model of the dims `g` (11.4 (b), B2): the
/// embedding and unembedding of `2^(vocab + d)`, `3 L` MLP slots, `2 L`
/// `wq`/`wo` slots, `2 L` `wk`/`wv` slots, and with `gains` (spec 2.3 h) the
/// `2 L + 1` norm slots `attn_norm_l`, `mlp_norm_l` (slot `2 l + j`) and
/// `final_norm` of `2^d` each. At [`OendGeo::LLAMA_1B`] and no gains this is
/// [`model_slots`].
pub fn model_slots_geo(layers: u32, g: &OendGeo, gains: bool) -> Vec<SlotDef> {
    let mut v = vec![
        slot("embedding".into(), ORACLE_MODEL, 0, g.embed()),
        slot("unembedding".into(), ORACLE_MODEL, 1u64 << g.embed(), g.embed()),
    ];
    let mut at = 2u64 << g.embed();
    let groups: [(&[&str], u32); 3] = [(&["gate", "up", "down"], g.mlp()), (&["wq", "wo"], g.wqo()), (&["wk", "wv"], g.wkv())];
    for (names, log) in groups {
        for i in 0..layers {
            for n in names {
                v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, at, log));
                at += 1u64 << log;
            }
        }
    }
    if gains {
        for i in 0..layers {
            for n in ["attn_norm", "mlp_norm"] {
                v.push(slot(format!("{n}_{i}"), ORACLE_MODEL, at, g.d_log));
                at += 1u64 << g.d_log;
            }
        }
        v.push(slot("final_norm".into(), ORACLE_MODEL, at, g.d_log));
    }
    v
}

/// End of the model slots of [`model_slots_geo`].
pub fn model_cells_geo(layers: u32, g: &OendGeo, gains: bool) -> u64 {
    let l = layers as u64;
    2 * (1u64 << g.embed())
        + l * (3 * (1u64 << g.mlp()) + 2 * (1u64 << g.wqo()) + 2 * (1u64 << g.wkv()))
        + if gains { (2 * l + 1) << g.d_log } else { 0 }
}

/// What the Nano backward step adds to oracle 6 (spec 2.5): `Some(gains)`
/// adds `g_embedding`, `g_{gate,up,down}_l`, `g_{wq,wo}_l`, `g_{wk,wv}_l`,
/// with `gains` also `g_{attn,mlp}_norm_l` and `g_final_norm`, then `tgt`
/// (`S x V`) and `drms_dot_i` (`i` in `0 ..= 2 L`, `S` cells).
pub type BwdSlots = Option<bool>;

/// Boundary slots of `PE(1, seq, layers)` of the dims `g` and the backward
/// slots `bwd` (11.4 (c), (l), B3, B5): decreasing size, listed order on
/// ties; the listed order is the forward slots, then the backward slots in
/// the order above (the layer-major order of [`model_slots_geo`] for the
/// `g_*` weights). `seq` is a power of 2. At [`OendGeo::LLAMA_1B`] and no
/// backward slots this is [`boundary_slots_pe`].
pub fn boundary_slots_geo(seq: u32, layers: u32, g: &OendGeo, bwd: BwdSlots) -> Vec<SlotDef> {
    boundary_slots_geo_ex(seq, layers, g, bwd, false)
}

/// [`boundary_slots_geo`] with the Stage B.2 chained slots when `chain` and
/// `bwd` is `Some`: `grad_x_1..L` (`S x d`), `dlogits` (`S x V`),
/// `normed_final` (`S x d`), `ce_probs` (`S x V`), listed after `ce_denom`.
pub fn boundary_slots_geo_ex(seq: u32, layers: u32, g: &OendGeo, bwd: BwdSlots, chain: bool) -> Vec<SlotDef> {
    assert!(seq.is_power_of_two(), "seq is a power of 2");
    let slog = seq.trailing_zeros();
    let mut want: Vec<(String, u32)> =
        vec![("x0".into(), slog + g.d_log), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
    for j in 0..5u32 {
        want.push((format!("logit_col_{j}"), g.vocab_log));
    }
    want.push(("logit_limb_mult".into(), 15));
    for i in 0..(2 * layers + 1) {
        want.push((format!("rowscale_vec_{i}"), slog));
    }
    if let Some(gains) = bwd {
        want.push(("g_embedding".into(), g.embed()));
        let groups: [(&[&str], u32); 3] = [(&["gate", "up", "down"], g.mlp()), (&["wq", "wo"], g.wqo()), (&["wk", "wv"], g.wkv())];
        for (names, log) in groups {
            for i in 0..layers {
                for n in names {
                    want.push((format!("g_{n}_{i}"), log));
                }
            }
        }
        if gains {
            for i in 0..layers {
                want.push((format!("g_attn_norm_{i}"), g.d_log));
                want.push((format!("g_mlp_norm_{i}"), g.d_log));
            }
            want.push(("g_final_norm".into(), g.d_log));
        }
        want.push(("tgt".into(), slog + g.vocab_log));
        for i in 0..(2 * layers + 1) {
            want.push((format!("drms_dot_{i}"), slog));
        }
        want.push(("ce_denom".into(), slog));
        if chain {
            for l in 1..=layers {
                want.push((format!("grad_x_{l}"), slog + g.d_log));
            }
            want.push(("dlogits".into(), slog + g.vocab_log));
            want.push(("normed_final".into(), slog + g.d_log));
            want.push(("ce_probs".into(), slog + g.vocab_log));
        }
    }
    let mut idx: Vec<usize> = (0..want.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(want[i].1), i));
    let mut off = 0u64;
    let mut v = Vec::new();
    for i in idx {
        let (name, log) = &want[i];
        assert_eq!(off % (1u64 << log), 0, "{name} aligned");
        v.push(slot(name.clone(), ORACLE_BOUNDARY, off, *log));
        off += 1u64 << log;
    }
    v
}

/// End of the boundary slots of [`boundary_slots_geo`].
pub fn boundary_cells_geo(seq: u32, layers: u32, g: &OendGeo, bwd: BwdSlots) -> u64 {
    boundary_cells_geo_ex(seq, layers, g, bwd, false)
}

/// End of the boundary slots of [`boundary_slots_geo_ex`].
pub fn boundary_cells_geo_ex(seq: u32, layers: u32, g: &OendGeo, bwd: BwdSlots, chain: bool) -> u64 {
    boundary_slots_geo_ex(seq, layers, g, bwd, chain).iter().map(|s| 1u64 << s.log_size).sum()
}

fn ceil_log2_u64(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

/// `(model, boundary)` shapes of a Nano layout in mode 7 (and 0), with the
/// oracle-5 gain slots if `model_gains`: the cells
/// plus the pad slot `pad_coeffs_e(oracle)` per row, rounded up to a power of
/// 2, at `m = 64` for the model and `m = 8` for the boundary. The model is
/// `(26, 6)` at every registered `L`: the open-profile census `(24, 6)` has
/// rows of `2^18` cells, below the `2^19` pad coefficients of oracle 5.
pub fn nano_end_shapes(seq: u32, layers: u32, bwd: BwdSlots, model_gains: bool) -> (Shape, Shape) {
    nano_end_shapes_ex(seq, layers, bwd, model_gains, false)
}

/// [`nano_end_shapes`] with the Stage B.2 chained slots when `chain`.
pub fn nano_end_shapes_ex(seq: u32, layers: u32, bwd: BwdSlots, model_gains: bool, chain: bool) -> (Shape, Shape) {
    let g = OendGeo::NANO_8M;
    let sz = |oracle: u32, cells: u64, log_m: u32| Shape {
        log_n: ceil_log2_u64(cells + ((pad_coeffs_e(oracle) as u64) << log_m)),
        log_m,
    };
    let model = sz(ORACLE_MODEL, model_cells_geo(layers, &g, model_gains), 6);
    let cells = b3_region_geo(seq, layers, bwd, chain).map_or(boundary_cells_geo_ex(seq, layers, &g, bwd, chain), |(b, n)| b + n);
    let boundary = sz(ORACLE_BOUNDARY, cells, 3);
    (model, boundary)
}

/// The chained layout's B3 gradient region of oracle 6, `(base, cells)`:
/// the oracle-5 weight image (no gains) from the power of 2 at or above the
/// slot cells. `None` without `chain` and the backward slots.
pub fn b3_region_geo(seq: u32, layers: u32, bwd: BwdSlots, chain: bool) -> Option<(u64, u64)> {
    let g = OendGeo::NANO_8M;
    if !chain || bwd.is_none() {
        return None;
    }
    let slots = boundary_cells_geo_ex(seq, layers, &g, bwd, chain);
    Some((1u64 << ceil_log2_u64(slots), model_cells_geo(layers, &g, false)))
}

/// May `(seq, layers)` be a Nano layout? `S = 256` at `L` in {1, 2, 8} and
/// `S = 8192` at `L = 8` (spec 1.2 B1).
pub fn nano_registered(seq: u32, layers: u32) -> bool {
    matches!((seq, layers), (256, 1) | (256, 2) | (256, 8) | (8192, 8))
}

/// The layout of `O_end`: `PE(1, 4096, 16)` or (tests) toy shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndLayout {
    Pe1x4096x16,
    /// Test layouts registered from v1.4.4 (11.4 (l)).
    Pe1x128x1,
    Pe1x128x16,
    /// Llama Nano 8M (TV M1): `PE(1, seq, layers)` with `(seq, layers)` of
    /// [`nano_registered`]. `bwd`: the oracle-6 gradient slots, `gains`: the
    /// norm-gain slots (see [`BwdSlots`]). Mode 7 follows `pe_mode7_ok` of
    /// the verifier, which the caller checks.
    Nano { seq: u32, layers: u32, bwd: bool, gains: bool },
    #[cfg(test)]
    Test { model: Shape, boundary: Shape },
}

/// What the auditor's statement fixes for `O_end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndStatement {
    pub layout: EndLayout,
    /// Private profile: mode 7. Open profile: mode 0.
    pub hiding: bool,
}

impl EndStatement {
    pub fn params(&self) -> Params {
        Params::SETTLED
    }
    pub fn mode(&self) -> u8 {
        if self.hiding { MODE_H1K3E } else { MODE_OPEN }
    }
    pub fn cfg(&self, oracle: u32) -> CommitCfg {
        let m = self.mode();
        CommitCfg { layer: END_LAYER, oracle, salted: m & 1 != 0, zk: m & 2 != 0, zk_e: m == MODE_H1K3E }
    }
    /// `(oracle, shape)` of model, boundary and (mode 7) the mask, in T1
    /// order.
    pub fn shapes(&self) -> Vec<(u32, Shape)> {
        let (model, boundary) = match self.layout {
            EndLayout::Pe1x4096x16 => (Shape { log_n: 31, log_m: 6 }, Shape { log_n: 24, log_m: 3 }),
            EndLayout::Pe1x128x1 => (Shape { log_n: 30, log_m: 6 }, Shape { log_n: 21, log_m: 3 }),
            EndLayout::Pe1x128x16 => (Shape { log_n: 31, log_m: 6 }, Shape { log_n: 21, log_m: 3 }),
            EndLayout::Nano { seq, layers, bwd, gains } => {
                assert!(nano_registered(seq, layers), "Nano layout PE(1, {seq}, {layers}) is not registered");
                nano_end_shapes(seq, layers, bwd.then_some(gains), gains)
            }
            #[cfg(test)]
            EndLayout::Test { model, boundary } => (model, boundary),
        };
        let mut v = vec![(ORACLE_MODEL, model), (ORACLE_BOUNDARY, boundary)];
        if self.hiding {
            let ell = model.ell().max(boundary.ell());
            v.push((ORACLE_END_MASK, Shape { log_n: ell + ZK_MASK_E_LOG_M, log_m: ZK_MASK_E_LOG_M }));
        }
        v
    }
}

/// Refuse, before any transcript event, parameters or commitment data that
/// differ from the statement; oracle ids 1-4 refuse by name ("oracle id").
pub fn check_end_statement(st: &EndStatement, refs: &[CommitmentRef], p: &Params) -> Result<(), C2pError> {
    if refs.iter().any(|r| !is_end_oracle(r.cfg.oracle)) {
        return Err(C2pError::BadInput("oracle id"));
    }
    let want = st.params();
    if p.bytes() != want.bytes() || p.regime() != want.regime() {
        return Err(C2pError::BadInput("params differ from the statement"));
    }
    let sh = st.shapes();
    let same = |r: &CommitmentRef, &(oracle, shape): &(u32, Shape)| r.shape == shape && r.cfg == st.cfg(oracle);
    if refs.len() != sh.len() || !refs.iter().zip(&sh).all(|(r, s)| same(r, s)) {
        return Err(C2pError::BadInput("commitments differ from the statement"));
    }
    Ok(())
}

/// The self-check verifier of `O_end`: `claims` (singles per commitment,
/// mask claims not included) and `lin` are the verifier's own lists.
pub fn verify_end<E: ChallengeField, F: FsChain>(
    st: &EndStatement,
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    check_end_statement(st, refs, p)?;
    verify_end_lin(refs, claims, lin, &st.params(), pf, tr)
}

/// [`verify_end`] without the statement (any shapes): for the reference's
/// own tests.
pub(super) fn verify_end_lin<E: ChallengeField, F: FsChain>(
    refs: &[CommitmentRef],
    claims: &[Vec<Claim<E>>],
    lin: &[LinClaim<E>],
    p: &Params,
    pf: &Opening<E>,
    tr: &mut F,
) -> Result<(), C2pError> {
    verify_logged_lin(refs, claims, lin, p, pf, tr, &mut QueryLog::default())
}

/// The root-frame id of the C2' main commitment of layer `l` at statement
/// versions 3 and 4 (v1.4.3 row D25): `0xC2000001 | (l << 8)`; `l >= 256`
/// is refused by name (v1.4.3 11.1) (layer 0 keeps `0xC2000001`).
pub fn c2p_main_frame_id(layer: u32) -> Result<u32, C2pError> {
    if layer >= 256 {
        return Err(C2pError::BadInput("layer index above 255 in the C2' main frame"));
    }
    Ok(0xC200_0001 | (layer << 8))
}

/// Nano slot tables against the 1B regression and the verifier's second
/// derivation (`c2p_verify::v4`).
#[cfg(test)]
mod nano_tests {
    use super::*;
    use crate::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, pe_shapes_opts, PeOpts};

    #[test]
    fn the_geo_tables_equal_the_fixed_1b_tables() {
        let g = OendGeo::LLAMA_1B;
        for l in [1u32, 2, 3, 4, 16] {
            assert_eq!(model_slots_geo(l, &g, false), model_slots(l), "model L {l}");
            assert_eq!(model_cells_geo(l, &g, false), model_cells(l));
            for s in [128u32, 4096] {
                assert_eq!(boundary_slots_geo(s, l, &g, None), boundary_slots_pe(s, l), "boundary S {s} L {l}");
            }
        }
        assert_eq!(boundary_slots_geo(4096, 16, &g, None), boundary_slots(16));
        assert_eq!(OendGeo::of_seq(4096), g);
        assert_eq!(OendGeo::of_seq(128), g);
    }

    #[test]
    fn the_nano_census_and_shapes_are_the_spec_table() {
        let g = OendGeo::NANO_8M;
        assert_eq!(model_cells_geo(8, &g, false), 9_699_328);
        assert_eq!(boundary_cells_geo(256, 8, &g, None), 909_568);
        // the backward adds tgt, drms_dot_0..16 and ce_denom (2^8)
        assert_eq!(boundary_cells_geo(256, 8, &g, Some(true)), 909_568 + 8_655_104 + (1 << 20) + 17 * 256 + 256);
        assert_eq!(boundary_cells_geo(256, 8, &g, Some(true)), 10_617_856);
        assert_eq!(boundary_cells_geo(256, 8, &g, Some(false)), 909_568 + (8_655_104 - 17 * 256) + (1 << 20) + 18 * 256);
        let t = boundary_slots_geo(256, 8, &g, Some(true));
        let ce = t.iter().find(|s| s.name == "ce_denom").expect("ce_denom slot");
        assert_eq!((ce.offset + 256, ce.log_size), (10_617_856, 8), "ce_denom is the last 2^8 slot");
        assert!(boundary_slots_geo(256, 8, &g, None).iter().all(|s| s.name != "ce_denom"), "forward has no ce_denom");
        assert_eq!(nano_end_shapes(256, 8, None, false), (Shape { log_n: 26, log_m: 6 }, Shape { log_n: 20, log_m: 3 }));
        assert_eq!(nano_end_shapes(256, 8, Some(true), true), (Shape { log_n: 26, log_m: 6 }, Shape { log_n: 24, log_m: 3 }));
        let st = EndStatement { layout: EndLayout::Nano { seq: 256, layers: 8, bwd: true, gains: true }, hiding: true };
        let sh = st.shapes();
        assert_eq!(sh.len(), 3);
        assert_eq!(sh[2].1, Shape { log_n: 21 + 1, log_m: 1 }, "mask (ell_max + 1, 1), ell_max = 21 from the boundary (24, 3)");
        assert!(sh[0].1.ell() >= ZK_E_MIN_ELL && sh[0].1.ell() <= 25);
    }

    /// Reference and verifier derive the same Nano shapes and slot tables.
    #[test]
    fn reference_and_verifier_agree_on_every_nano_layout() {
        let mut n = 0;
        for (s, l) in [(256u32, 1u32), (256, 2), (256, 8), (8192, 8)] {
            assert!(nano_registered(s, l));
            for (bwd, gains) in [(false, false), (false, true), (true, true), (true, false)] {
                let o = PeOpts { bwd, gains };
                let g = OendGeo::of_seq(s);
                let (m, b) = nano_end_shapes(s, l, bwd.then_some(gains), gains);
                assert_eq!(pe_shapes_opts((1, s, l), o), Some(((m.log_n, m.log_m), (b.log_n, b.log_m))), "S {s} L {l} {o:?}");
                let ours = boundary_slots_geo(s, l, &g, bwd.then_some(gains));
                let theirs = boundary_slot_table_opts(s, l, o).unwrap();
                assert_eq!(ours.len(), theirs.len());
                for (a, t) in ours.iter().zip(&theirs) {
                    assert_eq!((a.name.as_str(), a.offset, a.log_size), (t.name.as_str(), t.offset, t.log_size), "S {s} L {l} {o:?}");
                }
                n += 1;
            }
        }
        assert_eq!(n, 16);
        for (s, l) in [(128u32, 1u32), (4096, 16), (256, 3), (8192, 1), (64, 8)] {
            assert!(!nano_registered(s, l), "({s}, {l}) is not a Nano layout");
        }
    }

    /// Stage B.2 (author: Deepak Buddha): the reference and the verifier agree
    /// on every chained Nano layout, slot by slot.
    #[test]
    fn reference_and_verifier_agree_on_every_chained_layout() {
        use crate::fasr_next::c2p_verify::v4::PeOptsEx;
        let mut n = 0;
        for (s, l) in [(256u32, 1u32), (256, 2), (256, 8), (8192, 8)] {
            for o in PeOptsEx::CHAIN_SETS {
                let g = OendGeo::of_seq(s);
                let gains = o.pe.gains;
                let (m, b) = nano_end_shapes_ex(s, l, Some(gains), gains, true);
                assert_eq!(pe_shapes_opts((1, s, l), o), Some(((m.log_n, m.log_m), (b.log_n, b.log_m))), "S {s} L {l} {o:?}");
                let ours = boundary_slots_geo_ex(s, l, &g, Some(gains), true);
                let theirs = boundary_slot_table_opts(s, l, o).unwrap();
                assert_eq!(ours.len(), theirs.len());
                for (a, t) in ours.iter().zip(&theirs) {
                    assert_eq!((a.name.as_str(), a.offset, a.log_size), (t.name.as_str(), t.offset, t.log_size), "S {s} L {l} {o:?}");
                    n += 1;
                }
            }
        }
        assert!(n > 400, "nonzero tested count: {n}");
        assert_eq!(boundary_cells_geo_ex(256, 8, &OendGeo::NANO_8M, Some(true), true), 13_304_832);
        assert_eq!(b3_region_geo(256, 8, Some(true), true), Some((1 << 24, 9_699_328)));
        assert_eq!(nano_end_shapes_ex(256, 8, Some(true), true, true).1, Shape { log_n: 25, log_m: 3 });
        assert_eq!(b3_region_geo(256, 8, Some(true), false), None, "Stage A keeps (24, 3)");
        for (s, l) in [(256u32, 1u32), (256, 2), (256, 8), (8192, 8)] {
            for o in PeOptsEx::CHAIN_SETS {
                let gains = Some(o.pe.gains);
                assert_eq!(b3_region_geo(s, l, gains, true), crate::fasr_next::c2p_verify::v4::pe_b3_region((1, s, l), o), "S {s} L {l} {o:?}");
            }
        }
        assert_eq!(boundary_slots_geo_ex(256, 8, &OendGeo::NANO_8M, None, true), boundary_slots_geo(256, 8, &OendGeo::NANO_8M, None), "chain needs bwd");
    }

    #[test]
    fn the_nano_model_gain_slots_follow_the_weights() {
        let g = OendGeo::NANO_8M;
        let t = model_slots_geo(8, &g, true);
        let end = t.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap();
        assert_eq!(end, model_cells_geo(8, &g, true));
        assert_eq!(model_cells_geo(8, &g, true), 9_699_328 + 17 * 256);
        let f = t.iter().find(|s| s.name == "final_norm").unwrap();
        assert_eq!((f.offset, f.log_size), (9_699_328 + 16 * 256, 8));
        let a = t.iter().find(|s| s.name == "attn_norm_0").unwrap();
        assert_eq!(a.offset, 9_699_328);
        let wv7 = t.iter().find(|s| s.name == "wv_7").unwrap();
        assert_eq!(wv7.offset + (1 << wv7.log_size), 9_699_328, "gains start where the weights end");
    }
}
