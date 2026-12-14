//! The `0xF8` unified step and `M2` handoff contract (spec
//! `TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6, section 6). Author: Deepak Buddha.
//!
//! * The disjoint oracle table and the 3 opening scopes (layer, `O_end`, the
//!   head-backward opening), checked by [`F8OraclePolicy`]: no cross-opening
//!   linear claim, the clear-claim ban on the secret and mask oracles, exact
//!   base and tail domains.
//! * The `MR14` EndLayout and the chunk-aligned `OR14` layout of the `19`
//!   optimizer chunks ([`Mr14Layout`]), the tied embedding claim, and the `97`
//!   `O_tail` mask homes of the `88` `COL_EG` pieces and the `9` FLOOR ties.
//! * The per-tensor scale table [`PubSt`] (`57` scales) and its `O_end` claim
//!   `T_ST~(rho_st) = PubST~(rho_st)`.
//! * The `0xF8` step statement codec ([`F8StepStatement`]) and the `M2`
//!   handoff of 2 steps ([`verify_m2_f8_handoff`]).
//!
//! Verifier side only: `std`, the separate-author C2' verifier types, the
//! BLAKE3 chain and `zkml-verifier`; no prover, engine or CUDA symbol. Each
//! refusal names its check ([`F8Refusal`]). Builds with and without
//! `field_k3`.

#![forbid(unsafe_code)]

use zkml_verifier::fasr_next::{is_m1_chain_design, is_m1_step_design, is_part_f, DEV_BUILD};
use zkml_verifier::sound_inference::LeafFracs;
use zkml_verifier::statement_v14::{DESIGN_M1_CHAIN, DESIGN_M1_STEP, DOMAIN_BOUNDARY, DOMAIN_MODEL, DOMAIN_OPT};

use crate::fasr_next::c2p_verify::gf::{mle, E, F};
use crate::fasr_next::c2p_verify::verify::{self as ver, Claim, Commitment, LinClaim, LinTerm, FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::field::canon;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};

// ---- Refusals

/// The forgery class of a refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F8Class {
    OracleScope,
    PubSt,
    Handoff,
    Mr14,
}

impl F8Class {
    pub fn name(self) -> &'static str {
        match self {
            F8Class::OracleScope => "F8OracleScope",
            F8Class::PubSt => "F8PubSt",
            F8Class::Handoff => "F8Handoff",
            F8Class::Mr14 => "F8Mr14",
        }
    }
}

/// A named refusal: class, check name, and the values that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8Refusal {
    pub class: F8Class,
    pub name: &'static str,
    pub why: String,
}

impl F8Refusal {
    fn new(class: F8Class, name: &'static str, why: impl Into<String>) -> Self {
        F8Refusal { class, name, why: why.into() }
    }
    pub fn line(&self) -> String {
        format!("REFUSED {} {} ({})", self.class.name(), self.name, self.why)
    }
}

pub type F8Res<T> = Result<T, F8Refusal>;

fn need(ok: bool, class: F8Class, name: &'static str, why: impl FnOnce() -> String) -> F8Res<()> {
    if ok { Ok(()) } else { Err(F8Refusal::new(class, name, why())) }
}

pub const NAME_END_SCOPE: &str = "EndScope";
pub const NAME_HEAD_OPEN: &str = "HeadBwdOpen";
pub const NAME_LAYER_SCOPE: &str = "LayerScope";
pub const NAME_CLEAR_BAN: &str = "ClearClaimBan";
pub const NAME_CROSS_OPENING: &str = "CrossOpeningClaim";
pub const NAME_DOMAIN: &str = "OpeningDomain";
pub const NAME_LEAF_ARITY: &str = "LeafFracsArity";
pub const NAME_SINGLE_SCALE: &str = "SingleScalePerTensor";
pub const NAME_ST_RANGE: &str = "StFracRange";
pub const NAME_ST_TIE: &str = "StLeafTie";
pub const NAME_LAYOUT: &str = "Mr14Layout";
pub const NAME_CHUNK_TIE: &str = "Mr14ChunkTie";
pub const NAME_EMB_TIE: &str = "EmbUnembTie";
pub const NAME_PIECES: &str = "ColEgPieces";
pub const NAME_MASK_HOMES: &str = "OtailMaskHomes";
pub const NAME_OR14_LINK: &str = "Or14Link";
pub const NAME_STEP_INDEX: &str = "StepIndex";
pub const NAME_RECIPE: &str = "RecipePins";
pub const NAME_GAIN_FROZEN: &str = "GainFrozen";
pub const NAME_BATCH: &str = "BatchDistinct";
pub const NAME_STEP_DIGEST: &str = "StepDigest";
pub const NAME_DESIGN: &str = "DesignByte";
pub const NAME_STMT_BYTE: &str = "StatementByte";
pub const NAME_CODEC: &str = "StatementCodec";

/// Every check of this module; production runs [`Knobs::SPEC`] (all on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Knobs {
    scope: bool,
    clear_ban: bool,
    lin_arity: bool,
    cross_opening: bool,
    domains: bool,
    head_equal: bool,
    st_tie: bool,
    emb_scale: bool,
    chunk_offset: bool,
    data_end: bool,
    emb_tie: bool,
    scat_cover: bool,
    piece_shape: bool,
    or14_link: bool,
    step_index: bool,
    design: bool,
    stmt_byte: bool,
    recipe: bool,
    batch: bool,
    digests: bool,
    start_pin: bool,
}

impl Knobs {
    const SPEC: Knobs = Knobs {
        scope: true,
        clear_ban: true,
        lin_arity: true,
        cross_opening: true,
        domains: true,
        head_equal: true,
        st_tie: true,
        emb_scale: true,
        chunk_offset: true,
        data_end: true,
        emb_tie: true,
        scat_cover: true,
        piece_shape: true,
        or14_link: true,
        step_index: true,
        design: true,
        stmt_byte: true,
        recipe: true,
        batch: true,
        digests: true,
        start_pin: true,
    };
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ---- 6.1 The disjoint oracle table

/// Layer opening (index 0): main, cast `Y`, exp `Y`, and the layer mask.
pub const ORACLE_LAYER_MAIN: u32 = 1;
pub const ORACLE_LAYER_CAST_Y: u32 = 2;
pub const ORACLE_LAYER_EXP_Y: u32 = 3;
pub const ORACLE_LAYER_MASK: u32 = 4;
/// `O_end` (index 1): `MR14`, `BR14` (Oracle-6), `OR14_in`, `OR14_out`, `O_tail`.
pub const ORACLE_MR14: u32 = 5;
pub const ORACLE_BR14: u32 = 6;
pub const ORACLE_END_MASK: u32 = 7;
pub const ORACLE_OR14_IN: u32 = 8;
pub const ORACLE_OR14_OUT: u32 = 9;
pub const ORACLE_TAIL: u32 = 10;
/// Head-backward opening (index 2): `O_head_bwd` and its mode-7 mask.
pub const ORACLE_HEAD_BWD: u32 = 11;
pub const ORACLE_HEAD_MASK: u32 = 12;
/// The extended `O_end` mask (any data oracle `>= 8`).
pub const ORACLE_END_MASK_EXT: u32 = 15;

pub const ALL_ORACLES: [u32; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15];
pub const LAYER_DATA: [u32; 3] = [ORACLE_LAYER_MAIN, ORACLE_LAYER_CAST_Y, ORACLE_LAYER_EXP_Y];
pub const END_DATA: [u32; 5] = [ORACLE_MR14, ORACLE_BR14, ORACLE_OR14_IN, ORACLE_OR14_OUT, ORACLE_TAIL];
pub const HEAD_DATA: [u32; 1] = [ORACLE_HEAD_BWD];
/// `O_end` after the join: `{5, 6, 8, 9, 10, 15}`.
pub const END_SCOPE: [u32; 6] = [5, 6, 8, 9, 10, 15];
pub const HEAD_SCOPE: [u32; 2] = [ORACLE_HEAD_BWD, ORACLE_HEAD_MASK];
/// Mask oracles: the verifier builds their claims; the prover never claims.
pub const MASK_ORACLES: [u32; 4] = [ORACLE_LAYER_MASK, ORACLE_END_MASK, ORACLE_HEAD_MASK, ORACLE_END_MASK_EXT];
/// Secret data oracles: no clear point claim under hiding.
pub const CLEAR_BANNED_DATA: [u32; 5] = [ORACLE_MR14, ORACLE_OR14_IN, ORACLE_OR14_OUT, ORACLE_TAIL, ORACLE_HEAD_BWD];

pub const LAYER_FIELD_END: u32 = 0x0001_0000;
pub const LAYER_FIELD_HEAD: u32 = 0x0002_0000;
pub const DOMAIN_TAIL_ORACLE: u32 = 0xC200_000A;
pub const DOMAIN_HEAD_BWD: u32 = 0xC200_000B;
pub const DOMAIN_HEAD_MASK: u32 = 0xC200_020C;
pub const DOMAIN_END_MASK_EXT: u32 = 0xC200_010F;
pub const TAIL_DOMAIN_END: u32 = 0xC201_0100;
pub const TAIL_DOMAIN_HEAD: u32 = 0xC201_0200;
/// Tail openings of `O_head_bwd` (`M = 3`).
pub const HEAD_TAILS: u32 = 3;
pub const SHAPE_END_DATA: (u32, u32) = (26, 6);
pub const SHAPE_BR14: (u32, u32) = (25, 3);
pub const SHAPE_END_MASK_EXT: (u32, u32) = (23, 1);
pub const SHAPE_HEAD_BWD: (u32, u32) = (26, 6);
pub const SHAPE_HEAD_MASK: (u32, u32) = (21, 1);
/// Disjoint PRF mask spaces: optimizer and `O_head_bwd` (inclusive).
pub const PRF_OPT: (u32, u32) = (4096, 5123);
pub const PRF_HEAD: (u32, u32) = (5200, 5299);

const fn all_distinct(xs: &[u32]) -> bool {
    let mut i = 0;
    while i < xs.len() {
        let mut j = i + 1;
        while j < xs.len() {
            if xs[i] == xs[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const _: () = {
    assert!(all_distinct(&ALL_ORACLES));
    assert!(ORACLE_TAIL != ORACLE_BR14);
    assert!(ver::ORACLE_MODEL == ORACLE_MR14 && ver::ORACLE_BOUNDARY == ORACLE_BR14);
    assert!(ver::ORACLE_END_MASK == ORACLE_END_MASK && ver::ORACLE_END_MASK_EXT == ORACLE_END_MASK_EXT);
    assert!(ver::ORACLE_OPT_IN == ORACLE_OR14_IN && ver::ORACLE_OPT_OUT == ORACLE_OR14_OUT);
    assert!(ver::ORACLE_TAIL == ORACLE_TAIL && ver::ORACLE_MASK == ORACLE_LAYER_MASK);
    assert!(ver::ORACLES[0] == 1 && ver::ORACLES[1] == 2 && ver::ORACLES[2] == 3);
    assert!(ver::END_LAYER_FIELD == LAYER_FIELD_END);
    assert!(DOMAIN_MODEL == 0xC200_0000 | ORACLE_MR14 && DOMAIN_BOUNDARY == 0xC200_0000 | ORACLE_BR14);
    assert!(DOMAIN_OPT == 0xC200_0000 | ORACLE_OR14_IN);
    assert!(PRF_OPT.0 <= PRF_OPT.1 && PRF_OPT.1 < PRF_HEAD.0 && PRF_HEAD.0 <= PRF_HEAD.1);
    assert!(DESIGN_M1_STEP == 0xF8 && DESIGN_M1_CHAIN == 0xB8);
};

/// The 3 opening kinds of a composed `0xF8` step proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F8Opening {
    /// Layer `l` (its `layer` field).
    Layer(u16),
    End,
    HeadBwd,
}

impl F8Opening {
    /// Opening index: bits 8-15 of the mask and tail domains.
    pub fn index(self) -> u32 {
        match self {
            F8Opening::Layer(_) => 0,
            F8Opening::End => 1,
            F8Opening::HeadBwd => 2,
        }
    }
    pub fn layer_field(self) -> u32 {
        match self {
            F8Opening::Layer(l) => u32::from(l),
            F8Opening::End => LAYER_FIELD_END,
            F8Opening::HeadBwd => LAYER_FIELD_HEAD,
        }
    }
    pub fn data_oracles(self) -> &'static [u32] {
        match self {
            F8Opening::Layer(_) => &LAYER_DATA,
            F8Opening::End => &END_DATA,
            F8Opening::HeadBwd => &HEAD_DATA,
        }
    }
    pub fn mask_oracle(self) -> u32 {
        match self {
            F8Opening::Layer(_) => ORACLE_LAYER_MASK,
            F8Opening::End => ORACLE_END_MASK_EXT,
            F8Opening::HeadBwd => ORACLE_HEAD_MASK,
        }
    }
    /// Data oracles then the mask.
    pub fn scope(self) -> Vec<u32> {
        let mut v = self.data_oracles().to_vec();
        v.push(self.mask_oracle());
        v
    }
    /// The pinned `(log_n, log_m)`; `None` where this contract pins none.
    pub fn shape(self, oracle: u32) -> Option<(u32, u32)> {
        match (self, oracle) {
            (F8Opening::End, ORACLE_MR14 | ORACLE_OR14_IN | ORACLE_OR14_OUT | ORACLE_TAIL) => Some(SHAPE_END_DATA),
            (F8Opening::End, ORACLE_BR14) => Some(SHAPE_BR14),
            (F8Opening::End, ORACLE_END_MASK_EXT) => Some(SHAPE_END_MASK_EXT),
            (F8Opening::HeadBwd, ORACLE_HEAD_BWD) => Some(SHAPE_HEAD_BWD),
            (F8Opening::HeadBwd, ORACLE_HEAD_MASK) => Some(SHAPE_HEAD_MASK),
            _ => None,
        }
    }
    /// Base tree domain: the mask carries the opening index, `9` maps to `8`.
    pub fn base_domain(self, oracle: u32) -> u32 {
        let co = if oracle == ORACLE_OR14_OUT { ORACLE_OR14_IN } else { oracle };
        if oracle == self.mask_oracle() { 0xC200_0000 | (self.index() << 8) | co } else { 0xC200_0000 | co }
    }
    /// Tail tree domain of `g_i` (1-based).
    pub fn tail_domain(self, i: u32) -> u32 {
        0xC201_0000 | (self.index() << 8) | i
    }
    /// No clear point claim: the masks always, the secret data under hiding.
    pub fn clear_banned(self, oracle: u32) -> bool {
        MASK_ORACLES.contains(&oracle) || (!matches!(self, F8Opening::Layer(_)) && CLEAR_BANNED_DATA.contains(&oracle))
    }
    fn scope_name(self) -> &'static str {
        match self {
            F8Opening::Layer(_) => NAME_LAYER_SCOPE,
            F8Opening::End => NAME_END_SCOPE,
            F8Opening::HeadBwd => NAME_HEAD_OPEN,
        }
    }
}

/// 1 commitment of an opening, with the base domain its code uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8CommitView {
    pub oracle: u32,
    pub log_n: u32,
    pub log_m: u32,
    pub layer_field: u32,
    pub mode: u8,
    pub base_domain: u32,
}

/// What 1 opening commits and claims, as oracle ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8OpeningView {
    pub opening: F8Opening,
    pub commits: Vec<F8CommitView>,
    /// Tail domains of `g_1, g_2, ...` in order.
    pub tail_domains: Vec<u32>,
    /// The oracle of each clear point claim.
    pub clear_claim_oracles: Vec<u32>,
    /// The term oracles of each linear claim.
    pub lin_claim_oracles: Vec<Vec<u32>>,
}

impl F8OpeningView {
    /// From the C2' verifier inputs; the domains come from the caller's code.
    pub fn from_verifier(
        opening: F8Opening,
        cs: &[Commitment],
        claims_in: &[Vec<Claim>],
        lin: &[LinClaim],
        base_domain: impl Fn(u32) -> u32,
        tail_domain: impl Fn(u32) -> u32,
        n_tails: u32,
    ) -> F8OpeningView {
        let commits = cs
            .iter()
            .map(|c| F8CommitView {
                oracle: c.oracle,
                log_n: c.log_n,
                log_m: c.log_m,
                layer_field: c.layer,
                mode: c.mode,
                base_domain: base_domain(c.oracle),
            })
            .collect();
        let clear_claim_oracles = claims_in
            .iter()
            .enumerate()
            .flat_map(|(i, cl)| std::iter::repeat_n(cs.get(i).map_or(u32::MAX, |c| c.oracle), cl.len()))
            .collect();
        F8OpeningView {
            opening,
            commits,
            tail_domains: (1..=n_tails).map(tail_domain).collect(),
            clear_claim_oracles,
            lin_claim_oracles: lin.iter().map(|c| c.terms.iter().map(|t| t.oracle).collect()).collect(),
        }
    }
}

/// Counts of what [`F8OraclePolicy::check_opening_claims`] checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8ScopeReport {
    pub opening: F8Opening,
    pub commits: usize,
    pub clear_claims: usize,
    pub lin_claims: usize,
    pub lin_terms: usize,
}

/// The oracle scope, clear-claim ban and domain rules of section 6.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F8OraclePolicy {
    knobs: Knobs,
}

impl F8OraclePolicy {
    pub const SPEC: F8OraclePolicy = F8OraclePolicy { knobs: Knobs::SPEC };

    pub fn check_opening_claims(&self, v: &F8OpeningView) -> F8Res<F8ScopeReport> {
        let (k, op, cls) = (&self.knobs, v.opening, F8Class::OracleScope);
        let scope = op.scope();
        if k.scope {
            let mut got: Vec<u32> = v.commits.iter().map(|c| c.oracle).collect();
            got.sort_unstable();
            let mut want = scope.clone();
            want.sort_unstable();
            need(got == want, cls, op.scope_name(), || format!("{op:?} commits oracles {got:?}, owed {want:?}"))?;
            for c in &v.commits {
                if let Some(s) = op.shape(c.oracle) {
                    need((c.log_n, c.log_m) == s, cls, op.scope_name(), || {
                        format!("oracle {} has shape ({}, {}), owed {s:?}", c.oracle, c.log_n, c.log_m)
                    })?;
                }
                need(c.layer_field == op.layer_field(), cls, op.scope_name(), || {
                    format!("oracle {} has layer field {:#x}, owed {:#x}", c.oracle, c.layer_field, op.layer_field())
                })?;
                if !matches!(op, F8Opening::Layer(_)) {
                    need(c.mode == MODE_H1K3E, cls, op.scope_name(), || format!("oracle {} in mode {}, owed 7", c.oracle, c.mode))?;
                }
            }
        }
        if k.domains {
            for c in &v.commits {
                let want = op.base_domain(c.oracle);
                need(c.base_domain == want, cls, NAME_DOMAIN, || {
                    format!("oracle {} base domain {:#010x}, owed {want:#010x}", c.oracle, c.base_domain)
                })?;
            }
            for (j, &d) in v.tail_domains.iter().enumerate() {
                let want = op.tail_domain(j as u32 + 1);
                need(d == want, cls, NAME_DOMAIN, || format!("tail {} domain {d:#010x}, owed {want:#010x}", j + 1))?;
            }
            if op == F8Opening::HeadBwd {
                need(v.tail_domains.len() == HEAD_TAILS as usize, cls, NAME_DOMAIN, || {
                    format!("{} head tails, owed {HEAD_TAILS}", v.tail_domains.len())
                })?;
            }
        }
        for &o in &v.clear_claim_oracles {
            if k.cross_opening {
                need(scope.contains(&o), cls, NAME_CROSS_OPENING, || format!("clear claim on oracle {o} outside {op:?}"))?;
            }
            if k.clear_ban {
                need(!op.clear_banned(o), cls, NAME_CLEAR_BAN, || format!("clear claim on oracle {o} in {op:?}"))?;
            }
        }
        let mut lin_terms = 0;
        for (i, terms) in v.lin_claim_oracles.iter().enumerate() {
            if k.lin_arity {
                need(terms.len() >= 2, cls, NAME_CLEAR_BAN, || {
                    format!("linear claim {i} has {} terms: a 1-term claim is a clear claim", terms.len())
                })?;
            }
            for &o in terms {
                if k.cross_opening {
                    need(op.data_oracles().contains(&o), cls, NAME_CROSS_OPENING, || {
                        format!("linear claim {i} reads oracle {o}, not a data oracle of {op:?}")
                    })?;
                }
                lin_terms += 1;
            }
        }
        Ok(F8ScopeReport {
            opening: op,
            commits: v.commits.len(),
            clear_claims: v.clear_claim_oracles.len(),
            lin_claims: v.lin_claim_oracles.len(),
            lin_terms,
        })
    }
}

// ---- 6.2 Llama Nano 8M tensors, the MR14 EndLayout and the OR14 layout

pub const N_LAYERS: usize = 8;
pub const N_Q_HEADS: usize = 4;
/// Fraction bits in the Stage B.3 rounded probabilities.
pub const B3_PROBABILITY_FRAC: u32 = 24;
/// Fraction bits of the Stage B.3 reciprocal RMS.
pub const B3_RECIPROCAL_RMS_FRAC: u32 = 14;
pub const N_KV_HEADS: usize = 1;
pub const N_TENSORS: usize = 74;
pub const N_TRAINABLE: usize = 57;
pub const N_GAINS: usize = 17;
pub const N_TRAINABLE_PARAMS: u64 = 8_650_752;
pub const N_PARAMS: u64 = 8_655_104;
/// FP32 `1.0`: the frozen gain word (`gamma = 1`).
pub const GAIN_WORD: u32 = 0x3F80_0000;
pub const EMB_LOG: u32 = 20;
pub const EMB_OFF: u64 = 0;
pub const UNEMB_OFF: u64 = 1 << 20;
/// The `+2^20` of chunks `4..18` in `MR14` (the unembedding copy).
pub const UNEMB_SHIFT: u64 = 1 << 20;
/// End of the last EndLayout slot.
pub const MR14_DATA_END: u64 = 9_703_680;
/// End of chunk `18`'s `MR14` tie slice: `19 << 19`.
pub const MR14_TIE_END: u64 = 19 << 19;
pub const MR14_FREE: (u64, u32) = (1 << 24, 24);
/// `OR14` regions `w`, `m`, `v`, each `17 * 2^19` cells.
pub const OR14_REGION: u64 = 17 << 19;
pub const OR14_W: u64 = 0;
pub const OR14_M: u64 = OR14_REGION;
pub const OR14_V: u64 = 2 * OR14_REGION;
pub const OR14_DATA_END: u64 = 3 * OR14_REGION;
pub const OR14_TAIL_OFF: u64 = 7 << 22;
pub const PAD_SLOT: u64 = 1 << 25;

pub const N_CHUNKS: usize = 19;
pub const N_EMB_CHUNKS: usize = 4;
pub const K_EMB: u32 = 18;
pub const K_STD: u32 = 19;
pub const GAIN_CHUNK: usize = 18;
pub const GAIN_CHUNK_ROWS: u64 = 266_496;

const _: () = {
    assert!(MR14_TIE_END == 9_961_472 && MR14_TIE_END > MR14_DATA_END);
    assert!(OR14_REGION == 8_912_896 && OR14_REGION % (1 << K_STD) == 0 && OR14_REGION >= N_PARAMS);
    assert!(OR14_DATA_END == 26_738_688 && OR14_DATA_END < OR14_TAIL_OFF && OR14_TAIL_OFF < PAD_SLOT);
    assert!(N_PARAMS == N_TRAINABLE_PARAMS + (N_GAINS as u64) * 256);
};

/// The kind of 1 parameter tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorKind {
    Embedding,
    Gate,
    Up,
    Down,
    Wq,
    Wo,
    Wk,
    Wv,
    AttnNorm,
    MlpNorm,
    FinalNorm,
}

impl TensorKind {
    pub fn trainable(self) -> bool {
        !matches!(self, TensorKind::AttnNorm | TensorKind::MlpNorm | TensorKind::FinalNorm)
    }
    pub fn log_len(self) -> u32 {
        match self {
            TensorKind::Embedding => 20,
            TensorKind::Gate | TensorKind::Up | TensorKind::Down => 18,
            TensorKind::Wq | TensorKind::Wo => 16,
            TensorKind::Wk | TensorKind::Wv => 14,
            TensorKind::AttnNorm | TensorKind::MlpNorm | TensorKind::FinalNorm => 8,
        }
    }
    fn code(self) -> u8 {
        self as u8
    }
}

/// 1 tensor: its flat (`nano_model_specs`) place, `MR14` cell, `OR14` slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSlot {
    pub kind: TensorKind,
    pub layer: u8,
    pub log_len: u32,
    pub flat_off: u64,
    pub mr14_off: u64,
    /// `w`, `m`, `v` cells; the same in `OR14_in` and `OR14_out`.
    pub or14: [u64; 3],
    /// First chunk and its row (the embedding spans chunks `0..3`).
    pub chunk: u8,
    pub chunk_row: u64,
    /// Index into the `57` scales; `None` for a frozen gain.
    pub st_index: Option<u8>,
}

impl TensorSlot {
    pub fn len(&self) -> u64 {
        1 << self.log_len
    }
    pub fn trainable(&self) -> bool {
        self.st_index.is_some()
    }
    pub fn name(&self) -> String {
        match self.kind {
            TensorKind::Embedding => "embedding".into(),
            TensorKind::FinalNorm => "final_norm".into(),
            k => format!("{k:?}{}", self.layer).to_lowercase(),
        }
    }
}

/// 1 optimizer chunk (`(28, 6)` oracle `C_k`) and its `s_T` tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F8ChunkGeo {
    pub idx: usize,
    pub log: u32,
    pub n_real: u64,
    /// Trainable rows (chunk `18`: the `wk`/`wv` rows, not the gains).
    pub n_train: u64,
    pub tile_shift: u32,
    pub top_bits: u32,
    pub flat_off: u64,
}

pub fn chunk_geo(k: usize) -> Option<F8ChunkGeo> {
    let dense = |idx: usize, n_real, n_train, tile_shift, top_bits, flat_off| F8ChunkGeo {
        idx,
        log: K_STD,
        n_real,
        n_train,
        tile_shift,
        top_bits,
        flat_off,
    };
    match k {
        0..=3 => Some(F8ChunkGeo {
            idx: k,
            log: K_EMB,
            n_real: 1 << K_EMB,
            n_train: 1 << K_EMB,
            tile_shift: 14,
            top_bits: 4,
            flat_off: (k as u64) << K_EMB,
        }),
        4..=17 => Some(dense(k, 1 << K_STD, 1 << K_STD, 14, 5, ((k - 2) as u64) << K_STD)),
        GAIN_CHUNK => Some(dense(k, GAIN_CHUNK_ROWS, 1 << 18, 13, 6, 16 << K_STD)),
        _ => None,
    }
}

/// The chunk and row of flat parameter `i`.
pub fn chunk_of_flat(i: u64) -> Option<(usize, u64)> {
    if i >= N_PARAMS {
        None
    } else if i < (N_EMB_CHUNKS as u64) << K_EMB {
        Some(((i >> K_EMB) as usize, i & ((1 << K_EMB) - 1)))
    } else {
        Some((2 + (i >> K_STD) as usize, i & ((1 << K_STD) - 1)))
    }
}

fn mr14_chunk_off_with(k: usize, kn: &Knobs) -> Option<u64> {
    let g = chunk_geo(k)?;
    Some(g.flat_off + if k >= N_EMB_CHUNKS && kn.chunk_offset { UNEMB_SHIFT } else { 0 })
}

/// `mr14_off(k, 0) = flat_off(k) + 2^20 [k >= 4]`.
pub fn mr14_chunk_off(k: usize) -> Option<u64> {
    mr14_chunk_off_with(k, &Knobs::SPEC)
}

/// The proof-end slices 1 chunk ties: `MR14`, then `OR14` `w`, `m`, `v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F8ChunkTie {
    pub chunk: usize,
    pub log: u32,
    pub mr14_off: u64,
    pub or14: [u64; 3],
}

pub fn chunk_tie(k: usize) -> Option<F8ChunkTie> {
    let g = chunk_geo(k)?;
    let f = g.flat_off;
    Some(F8ChunkTie { chunk: k, log: g.log, mr14_off: mr14_chunk_off(k)?, or14: [OR14_W + f, OR14_M + f, OR14_V + f] })
}

fn check_chunk_tie_offset_with(k: usize, off: u64, kn: &Knobs) -> F8Res<()> {
    let want = mr14_chunk_off_with(k, kn);
    need(want == Some(off), F8Class::Mr14, NAME_CHUNK_TIE, || format!("chunk {k} ties MR14 at {off}, owed {want:?}"))
}

/// The `MR14` cell a chunk tie reads must be its EndLayout cell.
pub fn check_chunk_tie_offset(k: usize, off: u64) -> F8Res<()> {
    check_chunk_tie_offset_with(k, off, &Knobs::SPEC)
}

fn check_mr14_data_end_with(end: u64, kn: &Knobs) -> F8Res<()> {
    if !kn.data_end {
        return Ok(());
    }
    need(end == MR14_TIE_END, F8Class::Mr14, NAME_CHUNK_TIE, || format!("MR14 chunk data ends at {end}, owed {MR14_TIE_END}"))
}

/// The `opt19` `MR14` data-end check: `19 << 19`.
pub fn check_mr14_data_end(end: u64) -> F8Res<()> {
    check_mr14_data_end_with(end, &Knobs::SPEC)
}

fn flat_specs() -> Vec<(TensorKind, u8)> {
    use TensorKind::*;
    let mut v = vec![(Embedding, 0)];
    for l in 0..N_LAYERS as u8 {
        v.extend([(Gate, l), (Up, l), (Down, l)]);
    }
    for l in 0..N_LAYERS as u8 {
        v.extend([(Wq, l), (Wo, l)]);
    }
    for l in 0..N_LAYERS as u8 {
        v.extend([(Wk, l), (Wv, l)]);
    }
    for l in 0..N_LAYERS as u8 {
        v.extend([(AttnNorm, l), (MlpNorm, l)]);
    }
    v.push((FinalNorm, 0));
    v
}

/// The flat offset, from the spec 6.2 table.
fn flat_table_off(kind: TensorKind, l: u64) -> u64 {
    use TensorKind::*;
    match kind {
        Embedding => 0,
        Gate => 1_048_576 + ((3 * l) << 18),
        Up => 1_048_576 + ((3 * l + 1) << 18),
        Down => 1_048_576 + ((3 * l + 2) << 18),
        Wq => 7_340_032 + ((2 * l) << 16),
        Wo => 7_340_032 + ((2 * l + 1) << 16),
        Wk => 8_388_608 + ((2 * l) << 14),
        Wv => 8_388_608 + ((2 * l + 1) << 14),
        AttnNorm => 8_650_752 + ((2 * l) << 8),
        MlpNorm => 8_650_752 + ((2 * l + 1) << 8),
        FinalNorm => 8_650_752 + (16 << 8),
    }
}

/// The `MR14` EndLayout cell, from the spec 6.2 table.
fn end_table_off(kind: TensorKind, l: u64) -> u64 {
    use TensorKind::*;
    match kind {
        Embedding => 0,
        Gate => 2_097_152 + ((3 * l) << 18),
        Up => 2_097_152 + ((3 * l + 1) << 18),
        Down => 2_097_152 + ((3 * l + 2) << 18),
        Wq => 8_388_608 + ((2 * l) << 16),
        Wo => 8_388_608 + ((2 * l + 1) << 16),
        Wk => 9_437_184 + ((2 * l) << 14),
        Wv => 9_437_184 + ((2 * l + 1) << 14),
        AttnNorm => 9_699_328 + ((2 * l) << 8),
        MlpNorm => 9_699_328 + ((2 * l + 1) << 8),
        FinalNorm => 9_699_328 + (16 << 8),
    }
}

fn exact_cover(mut iv: Vec<(u64, u64)>, end: u64, what: &str) -> F8Res<()> {
    iv.sort_unstable();
    let mut at = 0u64;
    for (lo, len) in iv {
        need(lo == at, F8Class::Mr14, NAME_LAYOUT, || format!("{what}: cell {at} followed by a slot at {lo}"))?;
        at = lo + len;
    }
    need(at == end, F8Class::Mr14, NAME_LAYOUT, || format!("{what} ends at {at}, owed {end}"))
}

/// The `MR14` EndLayout and the chunk-aligned `OR14` layout of 6.2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mr14Layout {
    /// The `74` tensors in the flat order.
    pub slots: Vec<TensorSlot>,
    pub digest: [u8; 32],
}

impl Mr14Layout {
    /// Built by the offset rule and checked against the 6.2 table.
    pub fn nano() -> F8Res<Mr14Layout> {
        let mut slots = Vec::with_capacity(N_TENSORS);
        let (mut flat, mut st) = (0u64, 0u8);
        for (kind, layer) in flat_specs() {
            let (chunk, row) =
                chunk_of_flat(flat).ok_or_else(|| F8Refusal::new(F8Class::Mr14, NAME_LAYOUT, format!("flat {flat} past the model")))?;
            let mr14 = mr14_chunk_off(chunk).unwrap_or(u64::MAX) + row;
            let st_index = kind.trainable().then(|| {
                st += 1;
                st - 1
            });
            let log_len = kind.log_len();
            slots.push(TensorSlot {
                kind,
                layer,
                log_len,
                flat_off: flat,
                mr14_off: mr14,
                or14: [OR14_W + flat, OR14_M + flat, OR14_V + flat],
                chunk: chunk as u8,
                chunk_row: row,
                st_index,
            });
            flat += 1 << log_len;
        }
        let mut lay = Mr14Layout { slots, digest: [0; 32] };
        lay.check()?;
        lay.digest = lay.compute_digest();
        Ok(lay)
    }

    pub fn trainable(&self) -> impl Iterator<Item = &TensorSlot> {
        self.slots.iter().filter(|s| s.trainable())
    }

    pub fn gains(&self) -> impl Iterator<Item = &TensorSlot> {
        self.slots.iter().filter(|s| !s.trainable())
    }

    /// The slot holding flat parameter `i`.
    pub fn slot_at_flat(&self, i: u64) -> Option<&TensorSlot> {
        let j = self.slots.partition_point(|s| s.flat_off <= i);
        self.slots.get(j.checked_sub(1)?).filter(|s| i < s.flat_off + s.len())
    }

    fn check(&self) -> F8Res<()> {
        let m = F8Class::Mr14;
        let n_train = self.trainable().count();
        let p_train: u64 = self.trainable().map(TensorSlot::len).sum();
        let p_all: u64 = self.slots.iter().map(TensorSlot::len).sum();
        need(
            (self.slots.len(), n_train, p_train, p_all) == (N_TENSORS, N_TRAINABLE, N_TRAINABLE_PARAMS, N_PARAMS),
            m,
            NAME_LAYOUT,
            || format!("{} tensors, {n_train} trainable, {p_train} trainable params, {p_all} params", self.slots.len()),
        )?;
        need(self.gains().all(|g| g.log_len == 8), m, NAME_LAYOUT, || "a gain is not 256 cells".into())?;
        for s in &self.slots {
            let l = u64::from(s.layer);
            let (ft, et) = (flat_table_off(s.kind, l), end_table_off(s.kind, l));
            need(s.flat_off == ft && s.mr14_off == et, m, NAME_LAYOUT, || {
                format!("{}: flat {} mr14 {}, table {ft} {et}", s.name(), s.flat_off, s.mr14_off)
            })?;
            let aligned = [s.flat_off, s.mr14_off, s.or14[0]].iter().all(|&o| o % s.len() == 0);
            need(aligned, m, NAME_LAYOUT, || format!("{} not aligned to its size", s.name()))?;
            let part = s.len().min(1 << K_STD);
            need(s.or14.iter().all(|&o| o % part == 0), m, NAME_LAYOUT, || format!("{} OR14 copy misaligned", s.name()))?;
            let last = chunk_of_flat(s.flat_off + s.len() - 1).map(|c| c.0);
            let want = if s.kind == TensorKind::Embedding { N_EMB_CHUNKS - 1 } else { usize::from(s.chunk) };
            need(last == Some(want), m, NAME_LAYOUT, || format!("{} leaves its chunk", s.name()))?;
        }
        let mut iv: Vec<(u64, u64)> = self.slots.iter().map(|s| (s.mr14_off, s.len())).collect();
        iv.push((UNEMB_OFF, 1 << EMB_LOG));
        exact_cover(iv, MR14_DATA_END, "MR14 EndLayout")?;
        exact_cover(self.slots.iter().map(|s| (s.flat_off, s.len())).collect(), N_PARAMS, "OR14 region")?;
        let mut ties = vec![(UNEMB_OFF, 1u64 << EMB_LOG)];
        let mut or14 = Vec::new();
        for k in 0..N_CHUNKS {
            let t = chunk_tie(k).ok_or_else(|| F8Refusal::new(m, NAME_LAYOUT, format!("no chunk {k}")))?;
            let aligned = std::iter::once(t.mr14_off).chain(t.or14).all(|o| o % (1 << t.log) == 0);
            need(aligned, m, NAME_CHUNK_TIE, || format!("chunk {k} MR14 or OR14 slice not aligned"))?;
            ties.push((t.mr14_off, 1 << t.log));
            or14.push((t.or14[0], 1u64 << t.log));
        }
        exact_cover(ties, MR14_TIE_END, "MR14 chunk ties")?;
        exact_cover(or14, OR14_REGION, "OR14 chunk slices")
    }

    fn compute_digest(&self) -> [u8; 32] {
        let mut b = Vec::with_capacity(64 * self.slots.len() + 256);
        for s in &self.slots {
            b.extend_from_slice(&[s.kind.code(), s.layer, s.chunk, s.st_index.unwrap_or(0xFF)]);
            b.extend_from_slice(&s.log_len.to_le_bytes());
            for x in [s.flat_off, s.mr14_off, s.or14[0], s.or14[1], s.or14[2], s.chunk_row] {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        for g in (0..N_CHUNKS).filter_map(chunk_geo) {
            for x in [g.log as u64, g.n_real, g.n_train, g.tile_shift as u64, g.top_bits as u64, g.flat_off] {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        for x in [UNEMB_OFF, UNEMB_SHIFT, MR14_DATA_END, MR14_TIE_END, OR14_REGION, OR14_TAIL_OFF, PAD_SLOT] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let mut ch = Blake3Chain::new(b"tv/f8/mr14_layout", MODE_H1K3E, FIELD_GF3, &[0u8; 32]);
        ch.absorb(Tag::new(b"tv/f8/mr14_slots"), &b);
        ch.digest()
    }
}

/// The digest every `0xF8` step statement carries.
pub fn nano_layout_digest() -> F8Res<[u8; 32]> {
    Ok(Mr14Layout::nano()?.digest)
}

fn emb_term(offset: u64, point: &[E], coef: E) -> LinTerm {
    LinTerm { oracle: ORACLE_MR14, offset, log_size: EMB_LOG, point: point.to_vec(), coef }
}

/// The zero-valued tie `c MR14[emb](pt) - c MR14[unemb](pt) = 0`.
pub fn emb_unemb_tie_claim(point: &[E], coef: E) -> F8Res<LinClaim> {
    need(point.len() == EMB_LOG as usize, F8Class::Mr14, NAME_EMB_TIE, || format!("tie point of {} coords, owed 20", point.len()))?;
    need(coef != E::ZERO, F8Class::Mr14, NAME_EMB_TIE, || "tie coefficient 0".into())?;
    Ok(LinClaim { terms: vec![emb_term(EMB_OFF, point, coef), emb_term(UNEMB_OFF, point, -coef)], value: E::ZERO })
}

/// A claim is the embedding tie: 2 terms on `MR14`, `(c, -c)`, 1 point, 0.
pub fn check_emb_tie_claim(c: &LinClaim) -> F8Res<()> {
    let bad = |why: String| F8Refusal::new(F8Class::Mr14, NAME_EMB_TIE, why);
    let [a, b] = c.terms.as_slice() else {
        return Err(bad(format!("{} terms, owed 2", c.terms.len())));
    };
    let (e, u) = if a.offset == EMB_OFF { (a, b) } else { (b, a) };
    let form = |t: &LinTerm, off: u64| t.oracle == ORACLE_MR14 && t.offset == off && t.log_size == EMB_LOG;
    if !form(e, EMB_OFF) || !form(u, UNEMB_OFF) {
        return Err(bad("terms are not (5, 0, 20) and (5, 2^20, 20)".into()));
    }
    if e.point.len() != EMB_LOG as usize || e.point != u.point {
        return Err(bad("the 2 terms do not share 1 point of 20 coords".into()));
    }
    if e.coef == E::ZERO || u.coef != -e.coef || c.value != E::ZERO {
        return Err(bad("coefficients are not (c, -c) with c != 0, or the value is not 0".into()));
    }
    Ok(())
}

// ---- The O_tail bridge: 88 COL_EG pieces, 9 FLOOR ties, 97 mask homes

pub const N_PIECES_F8: usize = 88;
pub const N_FLOOR_TIES: usize = 9;
pub const N_MASK_HOMES: usize = N_PIECES_F8 + N_FLOOR_TIES;
pub const MASK_HOME_CELLS: u64 = 4;
/// `O_tail` offsets of the `opt19` layout in force.
pub const OTAIL_T_SCAL: u64 = (1 << 25) + (1 << 17);
pub const OTAIL_EGTIE: u64 = OTAIL_T_SCAL + 256;
pub const OTAIL_FLTIE: u64 = OTAIL_T_SCAL + 776;
pub const OTAIL_T_ST: u64 = OTAIL_T_SCAL + 2048;

const _: () = assert!(N_MASK_HOMES == 97);

/// 1 `COL_EG` piece: rows `[row, row + 2^log)` of chunk `chunk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8Piece {
    pub chunk: usize,
    /// On `COL_EG_SCAT` (the embedding scatter leg), not `COL_EG`.
    pub scat: bool,
    pub row: u64,
    pub log: u32,
    pub name: String,
}

/// The `88` pieces under `GainFrozen` (the `17` gain pieces retired).
pub fn col_eg_pieces() -> Vec<F8Piece> {
    let p = |chunk: usize, scat: bool, row: u64, log: u32, name: String| F8Piece { chunk, scat, row, log, name };
    let mut out = Vec::with_capacity(N_PIECES_F8);
    for q in 0..N_EMB_CHUNKS {
        out.push(p(q, false, 0, 18, format!("emb{q}_du")));
        out.push(p(q, true, 0, 18, format!("emb{q}_scat")));
    }
    for t in 0..24usize {
        let nm = ["gate", "up", "down"][t % 3];
        out.push(p(4 + t / 2, false, ((t % 2) as u64) << 18, 18, format!("{nm}{}", t / 3)));
    }
    for t in 0..16usize {
        let (chunk, row, l) = (16 + t / 8, ((t % 8) as u64) << 16, t / 2);
        if t % 2 == 0 {
            for hd in 0..N_Q_HEADS as u64 {
                out.push(p(chunk, false, row + (hd << 14), 14, format!("wq{l}h{hd}")));
            }
        } else {
            out.push(p(chunk, false, row, 16, format!("wo{l}")));
        }
    }
    for t in 0..16usize {
        let nm = if t % 2 == 0 { "wk" } else { "wv" };
        out.push(p(GAIN_CHUNK, false, (t as u64) << 14, 14, format!("{nm}{}", t / 2)));
    }
    out
}

/// The piece size of each trainable kind: whole tensors, `wq` per head.
fn piece_log(kind: TensorKind) -> Option<u32> {
    use TensorKind::*;
    match kind {
        Embedding | Gate | Up | Down => Some(18),
        Wq | Wk | Wv => Some(14),
        Wo => Some(16),
        AttnNorm | MlpNorm | FinalNorm => None,
    }
}

fn check_col_eg_pieces_with(lay: &Mr14Layout, ps: &[F8Piece], k: &Knobs) -> F8Res<()> {
    let m = F8Class::Mr14;
    need(ps.len() == N_PIECES_F8, m, NAME_PIECES, || format!("{} pieces, owed {N_PIECES_F8}", ps.len()))?;
    let (mut iv, mut iv_scat, mut wq_heads) = (Vec::with_capacity(ps.len()), Vec::new(), 0usize);
    for pc in ps {
        let g = chunk_geo(pc.chunk).ok_or_else(|| F8Refusal::new(m, NAME_PIECES, format!("{}: no chunk {}", pc.name, pc.chunk)))?;
        need(pc.log <= g.log, m, NAME_PIECES, || format!("{}: log {} over chunk log {}", pc.name, pc.log, g.log))?;
        let len = 1u64 << pc.log;
        let inside = pc.row % len == 0 && pc.row.checked_add(len).is_some_and(|e| e <= g.n_train);
        need(inside, m, NAME_PIECES, || format!("{} outside its chunk rows", pc.name))?;
        need(!pc.scat || pc.chunk < N_EMB_CHUNKS, m, NAME_PIECES, || format!("{}: scatter leg off the embedding", pc.name))?;
        let f = g.flat_off + pc.row;
        let s = lay
            .slot_at_flat(f)
            .filter(|s| s.trainable() && f + len <= s.flat_off + s.len())
            .ok_or_else(|| F8Refusal::new(m, NAME_PIECES, format!("{} is not inside 1 trainable tensor", pc.name)))?;
        if k.piece_shape {
            let want = piece_log(s.kind);
            need(want == Some(pc.log), m, NAME_PIECES, || format!("{}: log {} on {}, owed {want:?}", pc.name, pc.log, s.name()))?;
        }
        wq_heads += usize::from(s.kind == TensorKind::Wq && pc.log == 14);
        if pc.scat {
            iv_scat.push((f, len));
        } else {
            iv.push((f, len));
        }
    }
    if k.piece_shape {
        let want = N_LAYERS * N_Q_HEADS;
        need(wq_heads == want, m, NAME_PIECES, || format!("{wq_heads} wq head pieces, owed {want}"))?;
    }
    exact_cover(iv, N_TRAINABLE_PARAMS, "COL_EG pieces").map_err(|r| F8Refusal::new(m, NAME_PIECES, r.why))?;
    if k.scat_cover {
        exact_cover(iv_scat, 1 << EMB_LOG, "COL_EG_SCAT pieces").map_err(|r| F8Refusal::new(m, NAME_PIECES, r.why))?;
    }
    Ok(())
}

/// `88` pieces, each inside 1 trainable tensor at its kind's size:
/// `COL_EG` covers the `57` exactly, `COL_EG_SCAT` the embedding exactly.
pub fn check_col_eg_pieces(lay: &Mr14Layout, ps: &[F8Piece]) -> F8Res<()> {
    check_col_eg_pieces_with(lay, ps, &Knobs::SPEC)
}

/// The `97` 4-cell `O_tail` mask homes: pieces at `eg_base`, floors at `fl_base`.
pub fn otail_mask_homes(eg_base: u64, fl_base: u64, end: u64) -> F8Res<Vec<u64>> {
    let m = F8Class::Mr14;
    let mut h: Vec<u64> = (0..N_PIECES_F8 as u64).map(|u| eg_base + MASK_HOME_CELLS * u).collect();
    h.extend((0..N_FLOOR_TIES as u64).map(|b| fl_base + MASK_HOME_CELLS * b));
    need(eg_base % MASK_HOME_CELLS == 0 && fl_base % MASK_HOME_CELLS == 0, m, NAME_MASK_HOMES, || {
        format!("bases {eg_base}, {fl_base} not 4-aligned")
    })?;
    let mut s = h.clone();
    s.sort_unstable();
    let apart = s.windows(2).all(|w| w[1] >= w[0] + MASK_HOME_CELLS);
    need(apart, m, NAME_MASK_HOMES, || "2 mask homes overlap".into())?;
    need(s.last().is_some_and(|&x| x + MASK_HOME_CELLS <= end), m, NAME_MASK_HOMES, || format!("a mask home passes {end}"))?;
    Ok(h)
}

// ---- 6.3 PubST: 1 s_T per weight matrix

pub const N_SCALES: usize = N_TRAINABLE;
/// The `T_ST` column: `2^11` cells, chunk `k` at `64 k`.
pub const ST_LOG: u32 = 11;
pub const ST_SLICE: u64 = 64;
pub const N_TILES_REAL: usize = 544;
pub const N_TILES_ALL: usize = 576;
pub const FRAC_BIAS: i64 = 9;
pub const ST_MIN: i64 = -9;
pub const ST_MAX: i64 = 126;
pub const ST_RHO: Tag = Tag::new(b"tv/f8/st_rho");

/// The scale index of each `T_ST` cell; `None` on gain and padding tiles.
pub fn st_tile_map(lay: &Mr14Layout) -> F8Res<Vec<Option<u8>>> {
    let p = F8Class::PubSt;
    let mut map = vec![None; 1 << ST_LOG];
    let (mut real, mut all) = (0usize, 0usize);
    for k in 0..N_CHUNKS {
        let g = chunk_geo(k).ok_or_else(|| F8Refusal::new(p, NAME_ST_TIE, format!("no chunk {k}")))?;
        need(g.top_bits + g.tile_shift == g.log && (1u64 << g.top_bits) <= ST_SLICE, p, NAME_ST_TIE, || {
            format!("chunk {k}: tiles do not fill its slice")
        })?;
        for j in 0..1u64 << g.top_bits {
            all += 1;
            let row0 = j << g.tile_shift;
            if row0 >= g.n_train {
                continue;
            }
            let f = g.flat_off + row0;
            let s = lay
                .slot_at_flat(f)
                .filter(|s| s.trainable() && f + (1 << g.tile_shift) <= s.flat_off + s.len())
                .ok_or_else(|| F8Refusal::new(p, NAME_ST_TIE, format!("chunk {k} tile {j} spans 2 tensors")))?;
            map[(ST_SLICE * k as u64 + j) as usize] = s.st_index;
            real += 1;
        }
    }
    need((real, all) == (N_TILES_REAL, N_TILES_ALL), p, NAME_ST_TIE, || {
        format!("{real} real of {all} tiles, owed {N_TILES_REAL} of {N_TILES_ALL}")
    })?;
    Ok(map)
}

/// The public scale table of 1 step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PubSt {
    /// `s_T = frac - 9` in the flat order of the `57` trainable tensors.
    pub scales: [i32; N_SCALES],
    /// The `2^11` `T_ST` cells the verifier owes (`0` off the real tiles).
    pub column: Vec<i64>,
}

fn fe_i64(v: i64) -> E {
    let m = F::reduce(v.unsigned_abs());
    E::from_base(if v < 0 { F::ZERO - m } else { m })
}

impl PubSt {
    /// `PubST~(rho)` (variable 0 = bit 0).
    pub fn eval(&self, rho: &[E]) -> F8Res<E> {
        let t: Vec<E> = self.column.iter().map(|&v| fe_i64(v)).collect();
        mle(&t, rho).ok_or_else(|| F8Refusal::new(F8Class::PubSt, NAME_ST_TIE, format!("rho_st of {} coords, owed {ST_LOG}", rho.len())))
    }
}

fn build_pub_st_with(layers: &[LeafFracs], w_unemb_frac: u32, k: &Knobs) -> F8Res<PubSt> {
    let p = F8Class::PubSt;
    need(layers.len() == N_LAYERS, p, NAME_LEAF_ARITY, || format!("{} layers of fracs, owed {N_LAYERS}", layers.len()))?;
    for (l, f) in layers.iter().enumerate() {
        let ar = (f.wq.len(), f.wo.len(), f.wk.len(), f.wv.len());
        need(ar == (N_Q_HEADS, N_Q_HEADS, N_KV_HEADS, N_KV_HEADS), p, NAME_LEAF_ARITY, || format!("layer {l} head arity {ar:?}"))?;
        if k.head_equal {
            for (nm, v) in [("wq", &f.wq), ("wo", &f.wo)] {
                let lo = v.iter().copied().min().unwrap_or(0);
                let hi = v.iter().copied().max().unwrap_or(0);
                need(hi.saturating_sub(lo) <= FRAC_BIAS as u32, p, NAME_SINGLE_SCALE, || {
                    format!("layer {l} {nm} per-head fracs {v:?} spread > {FRAC_BIAS}")
                })?;
            }
        }
    }
    let lay = Mr14Layout::nano()?;
    let mut scales = [0i32; N_SCALES];
    for s in lay.trainable() {
        let f = layers.get(usize::from(s.layer));
        let frac = match (s.kind, f) {
            (TensorKind::Embedding, _) => w_unemb_frac,
            (TensorKind::Gate, Some(f)) => f.gate,
            (TensorKind::Up, Some(f)) => f.up,
            (TensorKind::Down, Some(f)) => f.down,
            (TensorKind::Wq, Some(f)) => f.wq.iter().copied().max().unwrap_or(0),
            (TensorKind::Wo, Some(f)) => f.wo.iter().copied().max().unwrap_or(0),
            (TensorKind::Wk, Some(f)) => f.wk[0],
            (TensorKind::Wv, Some(f)) => f.wv[0],
            _ => return Err(F8Refusal::new(p, NAME_LEAF_ARITY, format!("no frac for {}", s.name()))),
        };
        let st = i64::from(frac) - FRAC_BIAS;
        need((ST_MIN..=ST_MAX).contains(&st), p, NAME_ST_RANGE, || {
            format!("{}: frac {frac} gives s_T {st} outside [{ST_MIN}, {ST_MAX}]", s.name())
        })?;
        let i = usize::from(s.st_index.unwrap_or(0));
        scales[i] = if s.kind == TensorKind::Embedding && !k.emb_scale { 0 } else { st as i32 };
    }
    let column = st_tile_map(&lay)?.iter().map(|m| m.map_or(0, |i| i64::from(scales[usize::from(i)]))).collect();
    Ok(PubSt { scales, column })
}

/// `57` scales from the step's fracs: `LayerLeafFracs - 9` for the `56`
/// per-layer matrices, `w_unemb_frac - 9` for the tied embedding.
pub fn build_pub_st(layers: &[LeafFracs], w_unemb_frac: u32) -> F8Res<PubSt> {
    build_pub_st_with(layers, w_unemb_frac, &Knobs::SPEC)
}

/// The unmasked `O_end` claim `T_ST~(rho_st) = PubST~(rho_st)` on oracle `10`,
/// as 2 halves split on `rho_st[10]` (C2' takes no 1-term linear claim).
pub fn pub_st_lin_claim(pub_st: &PubSt, rho_st: &[E], t_st_off: u64) -> F8Res<LinClaim> {
    let p = F8Class::PubSt;
    let top = ST_LOG as usize - 1;
    need(rho_st.len() == ST_LOG as usize, p, NAME_ST_TIE, || format!("rho_st of {} coords, owed {ST_LOG}", rho_st.len()))?;
    need(t_st_off % (1 << ST_LOG) == 0, p, NAME_ST_TIE, || format!("T_ST at {t_st_off} not 2^11-aligned"))?;
    let fits = t_st_off.checked_add(1 << ST_LOG).is_some_and(|e| e <= 1 << SHAPE_END_DATA.0);
    need(fits, p, NAME_ST_TIE, || format!("T_ST at {t_st_off} passes the O_tail row"))?;
    let r = rho_st[top];
    need(r != E::ZERO && r != E::ONE, p, NAME_ST_TIE, || "rho_st[10] is 0 or 1: 1 half drops out".into())?;
    let value = pub_st.eval(rho_st)?;
    let half = |offset, coef| LinTerm { oracle: ORACLE_TAIL, offset, log_size: ST_LOG - 1, point: rho_st[..top].to_vec(), coef };
    Ok(LinClaim { terms: vec![half(t_st_off, E::ONE - r), half(t_st_off + (1 << top), r)], value })
}

fn verify_st_tie_with(t_st_eval: E, pub_st: &PubSt, rho_st: &[E], k: &Knobs) -> F8Res<()> {
    if !k.st_tie {
        return Ok(());
    }
    let want = pub_st.eval(rho_st)?;
    need(t_st_eval == want, F8Class::PubSt, NAME_ST_TIE, || "T_ST~(rho_st) differs from PubST~(rho_st)".into())
}

/// An opened `T_ST~(rho_st)` must equal `PubST~(rho_st)`.
pub fn verify_st_tie(t_st_eval: E, pub_st: &PubSt, rho_st: &[E]) -> F8Res<()> {
    verify_st_tie_with(t_st_eval, pub_st, rho_st, &Knobs::SPEC)
}

/// `rho_st`: `11` GF(p^3) coordinates; draw it after every root.
pub fn draw_rho_st<C: FsChain>(ch: &mut C) -> Vec<E> {
    (0..ST_LOG)
        .map(|_| {
            let v = ch.squeeze_coords(ST_RHO, 3);
            E([F::reduce(canon(v[0])), F::reduce(canon(v[1])), F::reduce(canon(v[2]))])
        })
        .collect()
}

fn f8_end_public_claims_with(
    emb_point: &[E],
    emb_coef: E,
    pub_st: &PubSt,
    rho_st: &[E],
    t_st_off: u64,
    k: &Knobs,
) -> F8Res<Vec<LinClaim>> {
    let mut v = Vec::with_capacity(2);
    if k.emb_tie {
        v.push(emb_unemb_tie_claim(emb_point, emb_coef)?);
    }
    if k.st_tie {
        v.push(pub_st_lin_claim(pub_st, rho_st, t_st_off)?);
    }
    Ok(v)
}

/// The 2 public-value `O_end` claims of this contract: embedding tie, `T_ST`.
pub fn f8_end_public_claims(emb_point: &[E], emb_coef: E, pub_st: &PubSt, rho_st: &[E], t_st_off: u64) -> F8Res<Vec<LinClaim>> {
    f8_end_public_claims_with(emb_point, emb_coef, pub_st, rho_st, t_st_off, &Knobs::SPEC)
}

// ---- The 0xF8 step statement and the M2 handoff

/// Recipe version `v2.6`.
pub const RECIPE_VERSION: (u8, u8) = (2, 6);
/// lr (6e-4), wd, beta1, beta2, eps, max_norm, clip_eps (FP32 words).
pub const NANO_HYPER: [u32; 7] = [0x3A1D_4952, 0x3DCC_CCCD, 0x3F66_6666, 0x3F73_3333, 0x322B_CC77, 0x3F80_0000, 0x3586_37BD];

/// The Llama Nano 8M shape (Llama 3.2 conventions, tied 4,096 vocabulary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoShape {
    pub n_layers: u8,
    pub d_model: u16,
    pub n_q_heads: u8,
    pub n_kv_heads: u8,
    pub head_dim: u8,
    pub ffn: u16,
    pub vocab: u16,
    pub seq: u16,
    pub batch_seqs: u16,
    pub tied: bool,
}

/// The proved step shape `PE(1, 256, 8)`: 1 sequence of 256 tokens.
pub const NANO_SHAPE: NanoShape =
    NanoShape { n_layers: 8, d_model: 256, n_q_heads: 4, n_kv_heads: 1, head_dim: 64, ffn: 1024, vocab: 4096, seq: 256, batch_seqs: 1, tied: true };

/// Llama 3.2 RoPE: theta and the frequency remap, as `f64` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopePins {
    pub theta_bits: u64,
    pub factor_bits: u64,
    pub low_freq_bits: u64,
    pub high_freq_bits: u64,
    pub original_max_position: u32,
}

pub const NANO_ROPE: RopePins = RopePins {
    theta_bits: 500_000f64.to_bits(),
    factor_bits: 32f64.to_bits(),
    low_freq_bits: 1f64.to_bits(),
    high_freq_bits: 4f64.to_bits(),
    original_max_position: 8192,
};

pub const F8_STMT_MAGIC: &[u8; 8] = b"TVF8STM1";
pub const F8_STMT_LEN: usize = 329;
/// End of the pins block (recipe through layout digest) in the encoding.
const PINS_END: usize = 131;
const F8_STMT_LABEL: &[u8] = b"tv/f8/step_statement";
pub const F8_STMT_TAG: Tag = Tag::new(b"tv/f8/stmt");

/// The public statement of 1 `0xF8` step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8StepStatement {
    pub recipe: (u8, u8),
    pub shape: NanoShape,
    pub gamma_frozen: bool,
    pub gain_word: u32,
    pub n_trainable: u8,
    pub n_trainable_params: u32,
    pub rope: RopePins,
    pub hyper: [u32; 7],
    pub layout_digest: [u8; 32],
    pub design: u8,
    pub stmt_version: u8,
    pub step_index: u32,
    pub batch_digest: [u8; 32],
    pub or14_in_root: [u8; 32],
    pub or14_out_root: [u8; 32],
    pub mr14_in_root: [u8; 32],
    pub fwd_stmt_digest: [u8; 32],
    pub bwd_stmt_digest: [u8; 32],
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> F8Res<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or_else(|| F8Refusal::new(F8Class::Handoff, NAME_CODEC, "truncated"))?;
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> F8Res<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> F8Res<u16> {
        Ok(u16::from_le_bytes([self.u8()?, self.u8()?]))
    }
    fn u32(&mut self) -> F8Res<u32> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }
    fn u64(&mut self) -> F8Res<u64> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }
    fn b32(&mut self) -> F8Res<[u8; 32]> {
        let mut a = [0u8; 32];
        a.copy_from_slice(self.take(32)?);
        Ok(a)
    }
    fn flag(&mut self) -> F8Res<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            x => Err(F8Refusal::new(F8Class::Handoff, NAME_CODEC, format!("non-canonical flag byte {x}"))),
        }
    }
}

impl F8StepStatement {
    /// The pinned Nano statement at `step_index`, roots and digests zero.
    pub fn nano(step_index: u32, stmt_version: u8) -> F8Res<Self> {
        Ok(F8StepStatement {
            recipe: RECIPE_VERSION,
            shape: NANO_SHAPE,
            gamma_frozen: true,
            gain_word: GAIN_WORD,
            n_trainable: N_TRAINABLE as u8,
            n_trainable_params: N_TRAINABLE_PARAMS as u32,
            rope: NANO_ROPE,
            hyper: NANO_HYPER,
            layout_digest: nano_layout_digest()?,
            design: DESIGN_M1_STEP,
            stmt_version,
            step_index,
            batch_digest: [0; 32],
            or14_in_root: [0; 32],
            or14_out_root: [0; 32],
            mr14_in_root: [0; 32],
            fwd_stmt_digest: [0; 32],
            bwd_stmt_digest: [0; 32],
        })
    }

    /// The canonical `329`-byte wire form (little-endian).
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Vec::with_capacity(F8_STMT_LEN);
        let s = &self.shape;
        w.extend_from_slice(F8_STMT_MAGIC);
        w.extend_from_slice(&[self.recipe.0, self.recipe.1, s.n_layers]);
        w.extend_from_slice(&s.d_model.to_le_bytes());
        w.extend_from_slice(&[s.n_q_heads, s.n_kv_heads, s.head_dim]);
        for x in [s.ffn, s.vocab, s.seq, s.batch_seqs] {
            w.extend_from_slice(&x.to_le_bytes());
        }
        w.extend_from_slice(&[u8::from(s.tied), u8::from(self.gamma_frozen)]);
        w.extend_from_slice(&self.gain_word.to_le_bytes());
        w.push(self.n_trainable);
        w.extend_from_slice(&self.n_trainable_params.to_le_bytes());
        let r = &self.rope;
        for x in [r.theta_bits, r.factor_bits, r.low_freq_bits, r.high_freq_bits] {
            w.extend_from_slice(&x.to_le_bytes());
        }
        w.extend_from_slice(&r.original_max_position.to_le_bytes());
        for h in self.hyper {
            w.extend_from_slice(&h.to_le_bytes());
        }
        w.extend_from_slice(&self.layout_digest);
        w.extend_from_slice(&[self.design, self.stmt_version]);
        w.extend_from_slice(&self.step_index.to_le_bytes());
        for d in [&self.batch_digest, &self.or14_in_root, &self.or14_out_root, &self.mr14_in_root, &self.fwd_stmt_digest, &self.bwd_stmt_digest] {
            w.extend_from_slice(d);
        }
        w
    }

    /// Strict inverse of [`Self::encode`]: exact length, magic, canonical flags.
    pub fn decode(b: &[u8]) -> F8Res<Self> {
        let h = F8Class::Handoff;
        need(b.len() == F8_STMT_LEN, h, NAME_CODEC, || format!("{} bytes, owed {F8_STMT_LEN}", b.len()))?;
        let mut r = Rd { b, at: 0 };
        need(r.take(8)? == F8_STMT_MAGIC, h, NAME_CODEC, || "bad magic".into())?;
        let recipe = (r.u8()?, r.u8()?);
        let n_layers = r.u8()?;
        let d_model = r.u16()?;
        let (n_q_heads, n_kv_heads, head_dim) = (r.u8()?, r.u8()?, r.u8()?);
        let (ffn, vocab, seq, batch_seqs) = (r.u16()?, r.u16()?, r.u16()?, r.u16()?);
        let tied = r.flag()?;
        let shape = NanoShape { n_layers, d_model, n_q_heads, n_kv_heads, head_dim, ffn, vocab, seq, batch_seqs, tied };
        let gamma_frozen = r.flag()?;
        let gain_word = r.u32()?;
        let n_trainable = r.u8()?;
        let n_trainable_params = r.u32()?;
        let rope = RopePins {
            theta_bits: r.u64()?,
            factor_bits: r.u64()?,
            low_freq_bits: r.u64()?,
            high_freq_bits: r.u64()?,
            original_max_position: r.u32()?,
        };
        let mut hyper = [0u32; 7];
        for x in hyper.iter_mut() {
            *x = r.u32()?;
        }
        let layout_digest = r.b32()?;
        let (design, stmt_version, step_index) = (r.u8()?, r.u8()?, r.u32()?);
        let s = F8StepStatement {
            recipe,
            shape,
            gamma_frozen,
            gain_word,
            n_trainable,
            n_trainable_params,
            rope,
            hyper,
            layout_digest,
            design,
            stmt_version,
            step_index,
            batch_digest: r.b32()?,
            or14_in_root: r.b32()?,
            or14_out_root: r.b32()?,
            mr14_in_root: r.b32()?,
            fwd_stmt_digest: r.b32()?,
            bwd_stmt_digest: r.b32()?,
        };
        need(r.at == b.len() && s.encode() == b, h, NAME_CODEC, || "not the canonical encoding".into())?;
        Ok(s)
    }

    /// BLAKE3 chain digest of the encoding, domain-separated by label and magic.
    pub fn digest(&self) -> [u8; 32] {
        let mut pd = [0u8; 32];
        pd[..8].copy_from_slice(F8_STMT_MAGIC);
        pd[8] = self.design;
        pd[9..13].copy_from_slice(&self.step_index.to_le_bytes());
        let mut ch = Blake3Chain::new(F8_STMT_LABEL, MODE_H1K3E, FIELD_GF3, &pd);
        ch.absorb(F8_STMT_TAG, &self.encode());
        ch.digest()
    }

    /// Bind the statement into a step transcript before its first root.
    pub fn absorb_into<C: FsChain>(&self, ch: &mut C) {
        ch.absorb(F8_STMT_TAG, &self.encode());
    }

    fn pins_block(&self) -> Vec<u8> {
        self.encode()[8..PINS_END].to_vec()
    }
}

/// Record builds refuse DEV statement bytes; DEV builds admit `0xF4`, `0xF5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F8Mode {
    Record,
    Dev,
}

impl F8Mode {
    /// The mode of this build (feature `stmt_dev`).
    pub fn of_build() -> Self {
        if DEV_BUILD { F8Mode::Dev } else { F8Mode::Record }
    }
}

/// What [`verify_m2_f8_handoff`] bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F8HandoffReport {
    pub steps: (u32, u32),
    pub digests: ([u8; 32], [u8; 32]),
    pub link_root: [u8; 32],
    pub layout_digest: [u8; 32],
    pub obligations: usize,
}

impl F8HandoffReport {
    pub fn line(&self) -> String {
        format!(
            "TV_F8_HANDOFF OK steps={}->{} obligations={}/6 or14_link={} layout={} stmt1={} stmt2={}",
            self.steps.0,
            self.steps.1,
            self.obligations,
            hex(&self.link_root),
            hex(&self.layout_digest),
            hex(&self.digests.0),
            hex(&self.digests.1)
        )
    }
}

/// The DEV arm runs in `stmt_dev` builds and in tests, never in a record build.
const DEV_MODE_ALLOWED: bool = DEV_BUILD || cfg!(any(test, feature = "test-support"));

fn check_stmt_byte(ver: u8, mode: F8Mode, which: u32, dev_ok: bool) -> F8Res<()> {
    let h = F8Class::Handoff;
    match mode {
        F8Mode::Record => {
            need(!is_part_f(ver), h, NAME_STMT_BYTE, || format!("step {which}: statement byte {ver:#04x} is DEV, not of record"))?;
            Err(F8Refusal::new(h, NAME_STMT_BYTE, format!("step {which}: no record statement byte admits design 0xf8 (got {ver:#04x})")))
        }
        F8Mode::Dev => {
            need(dev_ok, h, NAME_STMT_BYTE, || format!("step {which}: DEV mode in a record build"))?;
            need(is_part_f(ver), h, NAME_STMT_BYTE, || format!("step {which}: statement byte {ver:#04x} is not 0xf4 or 0xf5"))
        }
    }
}

fn check_step(s: &F8StepStatement, mode: F8Mode, k: &Knobs, layout: &[u8; 32], which: u32, dev_ok: bool) -> F8Res<()> {
    let h = F8Class::Handoff;
    if k.design {
        need(!is_m1_chain_design(s.design), h, NAME_DESIGN, || {
            format!("step {which}: design {:#04x} is a B.2 chain design, not a step", s.design)
        })?;
        need(is_m1_step_design(s.design), h, NAME_DESIGN, || format!("step {which}: design {:#04x}, owed 0xf8 or 0xf9", s.design))?;
    }
    if k.stmt_byte {
        check_stmt_byte(s.stmt_version, mode, which, dev_ok)?;
    }
    if k.recipe {
        need(s.recipe == RECIPE_VERSION, h, NAME_RECIPE, || format!("step {which}: recipe {:?}, owed {RECIPE_VERSION:?}", s.recipe))?;
        need(s.shape == NANO_SHAPE, h, NAME_RECIPE, || format!("step {which}: shape {:?} is not Llama Nano 8M", s.shape))?;
        need(s.rope == NANO_ROPE, h, NAME_RECIPE, || format!("step {which}: RoPE pins {:?} are not Llama 3.2's", s.rope))?;
        need(s.hyper == NANO_HYPER, h, NAME_RECIPE, || format!("step {which}: hyper words {:08x?} differ from the recipe", s.hyper))?;
        let n = (s.n_trainable, s.n_trainable_params);
        need(n == (N_TRAINABLE as u8, N_TRAINABLE_PARAMS as u32), h, NAME_RECIPE, || format!("step {which}: {n:?} trainable, owed 57"))?;
        need(s.layout_digest == *layout, h, NAME_RECIPE, || format!("step {which}: MR14 layout digest is not the 6.2 layout"))?;
        need(s.gamma_frozen && s.gain_word == GAIN_WORD, h, NAME_GAIN_FROZEN, || {
            format!("step {which}: gamma frozen {} gain word {:#010x}", s.gamma_frozen, s.gain_word)
        })?;
    }
    if k.step_index {
        need(s.step_index >= 1, h, NAME_STEP_INDEX, || format!("step {which}: index 0; steps start at 1"))?;
    }
    if k.or14_link {
        let z = [0u8; 32];
        let ok = s.or14_in_root != z && s.or14_out_root != z && s.or14_in_root != s.or14_out_root;
        need(ok, h, NAME_OR14_LINK, || format!("step {which}: OR14 roots zero or OR14_in = OR14_out"))?;
    }
    if k.batch {
        need(s.batch_digest != [0u8; 32], h, NAME_BATCH, || format!("step {which}: zero batch digest"))?;
    }
    if k.digests {
        let z = [0u8; 32];
        let ok = s.mr14_in_root != z && s.fwd_stmt_digest != z && s.bwd_stmt_digest != z;
        need(ok, h, NAME_STEP_DIGEST, || format!("step {which}: zero MR14_in root, forward or backward digest"))?;
    }
    Ok(())
}

fn handoff_with(s1: &F8StepStatement, s2: &F8StepStatement, mode: F8Mode, k: &Knobs, dev_ok: bool) -> F8Res<F8HandoffReport> {
    let h = F8Class::Handoff;
    let layout = nano_layout_digest()?;
    check_step(s1, mode, k, &layout, 1, dev_ok)?;
    check_step(s2, mode, k, &layout, 2, dev_ok)?;
    if k.design {
        need(s1.design == s2.design, h, NAME_DESIGN, || format!("the 2 steps carry designs {:#04x} then {:#04x}", s1.design, s2.design))?;
    }
    if k.step_index {
        need(s1.step_index.checked_add(1) == Some(s2.step_index), h, NAME_STEP_INDEX, || {
            format!("step indices {} then {}", s1.step_index, s2.step_index)
        })?;
    }
    if k.recipe {
        need(s1.pins_block() == s2.pins_block(), h, NAME_RECIPE, || "the 2 steps differ in shape, recipe, RoPE, hyper or layout".into())?;
    }
    if k.stmt_byte {
        need(s1.stmt_version == s2.stmt_version, h, NAME_STMT_BYTE, || "the 2 steps carry different statement bytes".into())?;
    }
    if k.or14_link {
        need(s1.or14_out_root == s2.or14_in_root, h, NAME_OR14_LINK, || "OR14_out(1) != OR14_in(2)".into())?;
        need(s1.or14_in_root != s2.or14_out_root, h, NAME_OR14_LINK, || "OR14_in(1) = OR14_out(2): a cycle".into())?;
        need(s1.mr14_in_root != s2.mr14_in_root, h, NAME_OR14_LINK, || "MR14_in(1) = MR14_in(2)".into())?;
    }
    if k.batch {
        need(s1.batch_digest != s2.batch_digest, h, NAME_BATCH, || "the 2 steps use 1 batch".into())?;
    }
    if k.digests {
        need(s1.fwd_stmt_digest != s2.fwd_stmt_digest, h, NAME_STEP_DIGEST, || "the 2 steps share 1 forward statement".into())?;
    }
    let digests = (s1.digest(), s2.digest());
    need(digests.0 != digests.1, h, NAME_CODEC, || "the 2 statements have 1 digest".into())?;
    Ok(F8HandoffReport { steps: (s1.step_index, s2.step_index), digests, link_root: s2.or14_in_root, layout_digest: layout, obligations: 6 })
}

/// The 6 `V2` chain obligations, record mode.
pub fn verify_m2_f8_handoff(s1: &F8StepStatement, s2: &F8StepStatement) -> F8Res<F8HandoffReport> {
    handoff_with(s1, s2, F8Mode::Record, &Knobs::SPEC, DEV_MODE_ALLOWED)
}

/// As [`verify_m2_f8_handoff`] in `mode`; a record build refuses `Dev`.
pub fn verify_m2_f8_handoff_in(s1: &F8StepStatement, s2: &F8StepStatement, mode: F8Mode) -> F8Res<F8HandoffReport> {
    handoff_with(s1, s2, mode, &Knobs::SPEC, DEV_MODE_ALLOWED)
}

/// The handoff on the exact statement bytes, in this build's mode.
pub fn verify_m2_f8_handoff_bytes(b1: &[u8], b2: &[u8]) -> F8Res<F8HandoffReport> {
    let (s1, s2) = (F8StepStatement::decode(b1)?, F8StepStatement::decode(b2)?);
    handoff_with(&s1, &s2, F8Mode::of_build(), &Knobs::SPEC, DEV_MODE_ALLOWED)
}

fn check_start_pin_with(s1: &F8StepStatement, pin: &[u8; 32], k: &Knobs) -> F8Res<()> {
    let h = F8Class::Handoff;
    if k.start_pin {
        need(*pin != [0u8; 32], h, NAME_OR14_LINK, || "zero start pin".into())?;
        need(s1.step_index == 1, h, NAME_STEP_INDEX, || format!("start pin on step {}, owed step 1", s1.step_index))?;
    }
    need(s1.or14_in_root == *pin, h, NAME_OR14_LINK, || "OR14_in(1) differs from the committed start pin".into())
}

/// `OR14_in(1)` of step 1 is the committed private start (D23), not zero.
pub fn check_start_pin(s1: &F8StepStatement, pin: &[u8; 32]) -> F8Res<()> {
    check_start_pin_with(s1, pin, &Knobs::SPEC)
}

// ---- Mutants: 1 check off each (positive controls of the forgery suite)

#[cfg(any(test, feature = "test-support"))]
pub mod support {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum F8Mutant {
        NoScope,
        NoClearBan,
        NoLinArity,
        NoCrossOpening,
        NoDomains,
        NoHeadEquality,
        NoStTie,
        EmbScaleFromLayers,
        FlatChunkOffset,
        NoDataEnd,
        NoEmbTie,
        NoScatCover,
        NoPieceShape,
        NoOr14Link,
        NoStepIndex,
        NoDesign,
        NoStmtByte,
        NoRecipe,
        NoBatch,
        NoDigests,
        NoStartPin,
    }

    impl F8Mutant {
        pub const ALL: [F8Mutant; 21] = [
            F8Mutant::NoScope,
            F8Mutant::NoClearBan,
            F8Mutant::NoLinArity,
            F8Mutant::NoCrossOpening,
            F8Mutant::NoDomains,
            F8Mutant::NoHeadEquality,
            F8Mutant::NoStTie,
            F8Mutant::EmbScaleFromLayers,
            F8Mutant::FlatChunkOffset,
            F8Mutant::NoDataEnd,
            F8Mutant::NoEmbTie,
            F8Mutant::NoScatCover,
            F8Mutant::NoPieceShape,
            F8Mutant::NoOr14Link,
            F8Mutant::NoStepIndex,
            F8Mutant::NoDesign,
            F8Mutant::NoStmtByte,
            F8Mutant::NoRecipe,
            F8Mutant::NoBatch,
            F8Mutant::NoDigests,
            F8Mutant::NoStartPin,
        ];

        fn knobs(self) -> Knobs {
            let mut k = Knobs::SPEC;
            match self {
                F8Mutant::NoScope => k.scope = false,
                F8Mutant::NoClearBan => k.clear_ban = false,
                F8Mutant::NoLinArity => k.lin_arity = false,
                F8Mutant::NoCrossOpening => k.cross_opening = false,
                F8Mutant::NoDomains => k.domains = false,
                F8Mutant::NoHeadEquality => k.head_equal = false,
                F8Mutant::NoStTie => k.st_tie = false,
                F8Mutant::EmbScaleFromLayers => k.emb_scale = false,
                F8Mutant::FlatChunkOffset => k.chunk_offset = false,
                F8Mutant::NoDataEnd => k.data_end = false,
                F8Mutant::NoEmbTie => k.emb_tie = false,
                F8Mutant::NoScatCover => k.scat_cover = false,
                F8Mutant::NoPieceShape => k.piece_shape = false,
                F8Mutant::NoOr14Link => k.or14_link = false,
                F8Mutant::NoStepIndex => k.step_index = false,
                F8Mutant::NoDesign => k.design = false,
                F8Mutant::NoStmtByte => k.stmt_byte = false,
                F8Mutant::NoRecipe => k.recipe = false,
                F8Mutant::NoBatch => k.batch = false,
                F8Mutant::NoDigests => k.digests = false,
                F8Mutant::NoStartPin => k.start_pin = false,
            }
            k
        }
    }

    pub fn policy(m: F8Mutant) -> F8OraclePolicy {
        F8OraclePolicy { knobs: m.knobs() }
    }

    pub fn build_pub_st_mutant(layers: &[LeafFracs], w_unemb_frac: u32, m: F8Mutant) -> F8Res<PubSt> {
        build_pub_st_with(layers, w_unemb_frac, &m.knobs())
    }

    pub fn verify_st_tie_mutant(t_st_eval: E, pub_st: &PubSt, rho_st: &[E], m: F8Mutant) -> F8Res<()> {
        verify_st_tie_with(t_st_eval, pub_st, rho_st, &m.knobs())
    }

    pub fn f8_end_public_claims_mutant(
        emb_point: &[E],
        emb_coef: E,
        pub_st: &PubSt,
        rho_st: &[E],
        t_st_off: u64,
        m: F8Mutant,
    ) -> F8Res<Vec<LinClaim>> {
        f8_end_public_claims_with(emb_point, emb_coef, pub_st, rho_st, t_st_off, &m.knobs())
    }

    pub fn check_chunk_tie_offset_mutant(k: usize, off: u64, m: F8Mutant) -> F8Res<()> {
        check_chunk_tie_offset_with(k, off, &m.knobs())
    }

    pub fn check_mr14_data_end_mutant(end: u64, m: F8Mutant) -> F8Res<()> {
        check_mr14_data_end_with(end, &m.knobs())
    }

    pub fn check_col_eg_pieces_mutant(lay: &Mr14Layout, ps: &[F8Piece], m: F8Mutant) -> F8Res<()> {
        check_col_eg_pieces_with(lay, ps, &m.knobs())
    }

    pub fn verify_m2_f8_handoff_mutant(s1: &F8StepStatement, s2: &F8StepStatement, mode: F8Mode, m: F8Mutant) -> F8Res<F8HandoffReport> {
        handoff_with(s1, s2, mode, &m.knobs(), DEV_MODE_ALLOWED)
    }

    pub fn check_start_pin_mutant(s1: &F8StepStatement, pin: &[u8; 32], m: F8Mutant) -> F8Res<()> {
        check_start_pin_with(s1, pin, &m.knobs())
    }

    /// The handoff as a build without tests or `test-support` runs it.
    pub fn verify_m2_f8_handoff_as_shipped(s1: &F8StepStatement, s2: &F8StepStatement, mode: F8Mode) -> F8Res<F8HandoffReport> {
        handoff_with(s1, s2, mode, &Knobs::SPEC, DEV_BUILD)
    }
}

#[cfg(test)]
mod tests {
    use super::support::{self as sp, F8Mutant as M};
    use super::*;
    use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn e(&mut self) -> E {
            E([F::reduce(self.next()), F::reduce(self.next()), F::reduce(self.next())])
        }
        fn pt(&mut self, n: u32) -> Vec<E> {
            (0..n).map(|_| self.e()).collect()
        }
    }

    /// Distinct s_T per tensor, the embedding at s_T = -1.
    fn honest_layers() -> Vec<LeafFracs> {
        (0..N_LAYERS as u32)
            .map(|l| LeafFracs {
                wq: vec![40 + l; N_Q_HEADS],
                wo: vec![50 + l; N_Q_HEADS],
                wk: vec![60 + l],
                wv: vec![70 + l],
                gate: 10 + l,
                up: 20 + l,
                down: 30 + l,
            })
            .collect()
    }
    const W_UNEMB: u32 = 8;

    fn end_commits() -> Vec<Commitment> {
        [(5, 26, 6), (6, 25, 3), (8, 26, 6), (9, 26, 6), (10, 26, 6), (15, 23, 1)]
            .iter()
            .map(|&(oracle, log_n, log_m)| Commitment { root: [oracle as u8; 32], log_n, log_m, layer: ver::END_LAYER_FIELD, oracle, mode: MODE_H1K3E })
            .collect()
    }

    fn end_view(cs: &[Commitment], claims_in: &[Vec<Claim>], lin: &[LinClaim]) -> F8OpeningView {
        F8OpeningView::from_verifier(F8Opening::End, cs, claims_in, lin, ver::end_base_domain, ver::end_tail_domain, 3)
    }

    /// The head opening from the spec 6.1 numbers.
    fn head_view() -> F8OpeningView {
        let c = |oracle, (log_n, log_m), base_domain| F8CommitView { oracle, log_n, log_m, layer_field: 0x0002_0000, mode: 7, base_domain };
        F8OpeningView {
            opening: F8Opening::HeadBwd,
            commits: vec![c(11, (26, 6), 0xC200_000B), c(12, (21, 1), 0xC200_020C)],
            tail_domains: vec![0xC201_0201, 0xC201_0202, 0xC201_0203],
            clear_claim_oracles: vec![],
            lin_claim_oracles: vec![vec![11, 11], vec![11, 11, 11]],
        }
    }

    fn term(oracle: u32, offset: u64) -> LinTerm {
        LinTerm { oracle, offset, log_size: 0, point: vec![], coef: E::ONE }
    }

    fn clear(oracle_value: u32) -> Claim {
        Claim { offset: u64::from(oracle_value), log_size: 0, point: vec![], value: E::ZERO }
    }

    fn honest_public_claims(r: &mut Rng) -> (Vec<LinClaim>, PubSt, Vec<E>) {
        let ps = build_pub_st(&honest_layers(), W_UNEMB).unwrap();
        let rho = r.pt(ST_LOG);
        let (pt, c) = (r.pt(EMB_LOG), r.e());
        (f8_end_public_claims(&pt, c, &ps, &rho, OTAIL_T_ST).unwrap(), ps, rho)
    }

    #[test]
    fn oracle_table_is_disjoint_and_matches_the_verifier() {
        let mut n = 0;
        let mut seen = std::collections::BTreeSet::new();
        for o in ALL_ORACLES {
            assert!(seen.insert(o), "oracle {o} twice");
            n += 1;
        }
        assert_eq!(n, 13);
        let mut end = F8Opening::End.scope();
        end.sort_unstable();
        assert_eq!(end, END_SCOPE.to_vec());
        assert_eq!(F8Opening::HeadBwd.scope(), HEAD_SCOPE.to_vec());
        assert!(!END_SCOPE.contains(&ORACLE_HEAD_BWD) && !END_SCOPE.contains(&ORACLE_HEAD_MASK));
        for o in END_SCOPE {
            assert_eq!(F8Opening::End.base_domain(o), ver::end_base_domain(o), "O_end domain of {o}");
        }
        for i in 1..=8 {
            assert_eq!(F8Opening::End.tail_domain(i), ver::end_tail_domain(i));
            assert_eq!(F8Opening::Layer(3).tail_domain(i), ver::tail_domain(i));
            assert_eq!(F8Opening::HeadBwd.tail_domain(i), TAIL_DOMAIN_HEAD | i);
        }
        for o in [1, 2, 3, 4] {
            assert_eq!(F8Opening::Layer(0).base_domain(o), ver::base_domain(o));
        }
        let want = [(5, 0xC200_0005), (6, 0xC200_0006), (8, 0xC200_0008), (9, 0xC200_0008), (10, DOMAIN_TAIL_ORACLE), (15, DOMAIN_END_MASK_EXT)];
        for (o, d) in want {
            assert_eq!(F8Opening::End.base_domain(o), d);
        }
        assert_eq!(F8Opening::HeadBwd.base_domain(11), DOMAIN_HEAD_BWD);
        assert_eq!(F8Opening::HeadBwd.base_domain(12), DOMAIN_HEAD_MASK);
        assert_eq!((DOMAIN_HEAD_BWD, DOMAIN_HEAD_MASK, F8Opening::HeadBwd.tail_domain(1)), (0xC200_000B, 0xC200_020C, 0xC201_0201));
        for o in [5, 8, 9, 10, 4, 7, 15] {
            assert!(F8Opening::End.clear_banned(o), "O_end clear ban on {o}");
        }
        assert!(!F8Opening::End.clear_banned(6));
        assert!(F8Opening::HeadBwd.clear_banned(11) && F8Opening::HeadBwd.clear_banned(12));
        assert!(PRF_OPT.1 < PRF_HEAD.0);
    }

    #[cfg(feature = "field_k3")]
    #[test]
    fn head_constants_agree_with_the_head_oracle() {
        use crate::tv::head_bwd_oracle as hb;
        assert_eq!((hb::ORACLE_HEAD_BWD, hb::ORACLE_HEAD_MASK), (ORACLE_HEAD_BWD, ORACLE_HEAD_MASK));
        assert_eq!((hb::HEAD_DOMAIN, hb::HEAD_MASK_DOMAIN), (DOMAIN_HEAD_BWD, DOMAIN_HEAD_MASK));
        assert_eq!((hb::HEAD_TAIL_DOMAIN_BASE, hb::HEAD_OPEN_LAYER_FIELD), (TAIL_DOMAIN_HEAD, LAYER_FIELD_HEAD));
        assert_eq!((hb::HEAD_LOG_N, hb::HEAD_LOG_M), SHAPE_HEAD_BWD);
        assert_eq!((hb::HEAD_MASK_LOG_N, hb::HEAD_MASK_LOG_M), SHAPE_HEAD_MASK);
        assert_eq!((hb::HEAD_PRF_CORE, hb::HEAD_PRF_LAST), PRF_HEAD);
    }

    #[test]
    fn honest_openings_pass_the_policy() {
        let mut r = Rng(1);
        let (lin, _, _) = honest_public_claims(&mut r);
        let cs = end_commits();
        let rep = F8OraclePolicy::SPEC.check_opening_claims(&end_view(&cs, &vec![vec![]; 6], &lin)).unwrap();
        assert_eq!((rep.commits, rep.clear_claims, rep.lin_claims, rep.lin_terms), (6, 0, 2, 4));
        assert!(lin.iter().all(|c| c.terms.len() >= 2), "C2' takes no 1-term linear claim");
        let mut with_br14 = vec![vec![]; 6];
        with_br14[1] = vec![clear(1)];
        let rep = F8OraclePolicy::SPEC.check_opening_claims(&end_view(&cs, &with_br14, &lin)).unwrap();
        assert_eq!(rep.clear_claims, 1);
        let rep = F8OraclePolicy::SPEC.check_opening_claims(&head_view()).unwrap();
        assert_eq!((rep.commits, rep.lin_claims, rep.lin_terms), (2, 2, 5));
        let lc: Vec<Commitment> = [(1u32, 26, 6), (2, 21, 3), (3, 20, 2), (4, 21, 1)]
            .iter()
            .map(|&(oracle, log_n, log_m)| Commitment { root: [0; 32], log_n, log_m, layer: 3, oracle, mode: MODE_H1K3E })
            .collect();
        let lv = F8OpeningView::from_verifier(F8Opening::Layer(3), &lc, &[vec![clear(0)], vec![], vec![], vec![]], &[], ver::base_domain, ver::tail_domain, 3);
        assert_eq!(F8OraclePolicy::SPEC.check_opening_claims(&lv).unwrap().clear_claims, 1);
    }

    #[test]
    fn f_oracle_scope_forgeries_refused_and_mutants_accept() {
        let mut r = Rng(2);
        let (lin, _, _) = honest_public_claims(&mut r);
        let cs = end_commits();
        let none = vec![vec![]; 6];
        let mut on10 = none.clone();
        on10[4] = vec![clear(0)];
        let mut cross = lin.clone();
        cross.push(LinClaim { terms: vec![term(ORACLE_MR14, 0), term(ORACLE_HEAD_BWD, 0)], value: E::ZERO });
        let mut one_mr14 = lin.clone();
        one_mr14.push(LinClaim { terms: vec![term(ORACLE_MR14, 0)], value: E::ZERO });
        let mut one_head = head_view();
        one_head.lin_claim_oracles[0] = vec![ORACLE_HEAD_BWD];
        let mut swap = cs.clone();
        swap[1].oracle = ORACLE_TAIL;
        swap[4].oracle = ORACLE_BR14;
        let mut on12 = head_view();
        on12.clear_claim_oracles = vec![ORACLE_HEAD_MASK];
        let mut bad_dom = head_view();
        bad_dom.commits[1].base_domain = 0xC200_000C;
        let cases: Vec<(&str, F8OpeningView, &str, M)> = vec![
            ("clear claim on O_tail (10)", end_view(&cs, &on10, &lin), NAME_CLEAR_BAN, M::NoClearBan),
            ("clear claim on head_mask (12)", on12, NAME_CLEAR_BAN, M::NoClearBan),
            ("1-term linear claim on MR14 (5)", end_view(&cs, &none, &one_mr14), NAME_CLEAR_BAN, M::NoLinArity),
            ("1-term linear claim on O_head_bwd (11)", one_head, NAME_CLEAR_BAN, M::NoLinArity),
            ("O_end claim reads O_head_bwd (11)", end_view(&cs, &none, &cross), NAME_CROSS_OPENING, M::NoCrossOpening),
            ("head_mask domain without opening index", bad_dom, NAME_DOMAIN, M::NoDomains),
            ("O_tail and BR14 labels swapped", end_view(&swap, &none, &lin), NAME_END_SCOPE, M::NoScope),
        ];
        let mut n = 0;
        for (what, v, name, m) in cases {
            let e = F8OraclePolicy::SPEC.check_opening_claims(&v).expect_err(what);
            assert_eq!((e.class, e.name), (F8Class::OracleScope, name), "{what}: {}", e.line());
            assert!(sp::policy(m).check_opening_claims(&v).is_ok(), "{what}: mutant {m:?} must accept");
            n += 1;
        }
        assert_eq!(n, 7);
    }

    #[test]
    fn every_mutant_turns_off_1_distinct_check() {
        let mut seen = std::collections::BTreeSet::new();
        for m in M::ALL {
            let k = sp::policy(m).knobs;
            assert_ne!(k, Knobs::SPEC, "{m:?} turns nothing off");
            assert!(seen.insert(format!("{k:?}")), "{m:?} repeats another mutant");
        }
        assert_eq!(seen.len(), 21);
    }

    #[test]
    fn mr14_layout_matches_the_spec_table() {
        let lay = Mr14Layout::nano().unwrap();
        assert_eq!((lay.slots.len(), lay.trainable().count(), lay.gains().count()), (N_TENSORS, N_TRAINABLE, N_GAINS));
        assert_eq!(lay.trainable().map(TensorSlot::len).sum::<u64>(), N_TRAINABLE_PARAMS);
        assert_eq!(lay.gains().map(TensorSlot::len).sum::<u64>(), 4_352);
        let at = |kind, layer| lay.slots.iter().find(|s| s.kind == kind && s.layer == layer).unwrap().clone();
        let g0 = at(TensorKind::Gate, 0);
        assert_eq!((g0.flat_off, g0.mr14_off, g0.chunk), (1_048_576, 2_097_152, 4));
        let wv7 = at(TensorKind::Wv, 7);
        assert_eq!((wv7.mr14_off + wv7.len(), wv7.chunk, wv7.or14), (9_699_328, 18, [8_634_368, 8_634_368 + OR14_REGION, 8_634_368 + 2 * OR14_REGION]));
        let fnorm = at(TensorKind::FinalNorm, 0);
        assert_eq!((fnorm.mr14_off + 256, fnorm.st_index), (MR14_DATA_END, None));
        assert_eq!(at(TensorKind::Embedding, 0).st_index, Some(0));
        assert_eq!(lay.trainable().last().unwrap().st_index, Some(56));
        for s in &lay.slots {
            assert_eq!(s.mr14_off, s.flat_off + if s.kind == TensorKind::Embedding { 0 } else { UNEMB_SHIFT }, "{}", s.name());
        }
        let t18 = chunk_tie(18).unwrap();
        assert_eq!((t18.mr14_off, t18.mr14_off + (1 << t18.log)), (9_437_184, MR14_TIE_END));
        assert_eq!(chunk_tie(4).unwrap().mr14_off, 2 * UNEMB_OFF);
        assert_eq!(chunk_tie(19), None);
        assert_eq!(lay.digest, nano_layout_digest().unwrap());
        let mut moved = lay.clone();
        moved.slots[5].mr14_off -= UNEMB_SHIFT;
        assert_ne!(moved.compute_digest(), lay.digest);
        let e = moved.check().unwrap_err();
        assert_eq!((e.class, e.name), (F8Class::Mr14, NAME_LAYOUT));
    }

    #[test]
    fn col_eg_pieces_and_97_mask_homes() {
        let lay = Mr14Layout::nano().unwrap();
        let ps = col_eg_pieces();
        check_col_eg_pieces(&lay, &ps).unwrap();
        assert_eq!((ps.len(), ps.iter().filter(|p| p.scat).count(), ps.iter().filter(|p| p.name.starts_with("wq")).count()), (88, 4, 32));
        let mut short = ps.clone();
        short.pop();
        assert_eq!(check_col_eg_pieces(&lay, &short).unwrap_err().name, NAME_PIECES);
        let mut gain = ps.clone();
        gain[87].row = 1 << 18;
        assert_eq!(check_col_eg_pieces(&lay, &gain).unwrap_err().name, NAME_PIECES);
        for (log, row) in [(64, 0), (40, 0), (18, u64::MAX & !((1 << 18) - 1))] {
            let mut big = ps.clone();
            (big[0].log, big[0].row) = (log, row);
            assert_eq!(check_col_eg_pieces(&lay, &big).unwrap_err().name, NAME_PIECES, "log {log} row {row}");
        }

        assert_eq!(ps[1].name, "emb0_scat");
        let mut dup = ps.clone();
        for i in [3, 5, 7] {
            dup[i] = ps[1].clone();
        }
        let e = check_col_eg_pieces(&lay, &dup).unwrap_err();
        assert!(e.name == NAME_PIECES && e.why.contains("COL_EG_SCAT"), "{}", e.line());
        assert!(sp::check_col_eg_pieces_mutant(&lay, &dup, M::NoScatCover).is_ok());
        let find = |nm: &str| ps.iter().find(|p| p.name == nm).unwrap().clone();
        let (wq0, wo0) = (find("wq0h0"), find("wo0"));
        let mut merged: Vec<F8Piece> = ps.iter().filter(|p| !p.name.starts_with("wq0h") && p.name != "wo0").cloned().collect();
        merged.push(F8Piece { log: 16, name: "wq0".into(), ..wq0 });
        for hd in 0..N_Q_HEADS as u64 {
            merged.push(F8Piece { row: wo0.row + (hd << 14), log: 14, name: format!("wo0h{hd}"), ..wo0.clone() });
        }
        assert_eq!(merged.len(), N_PIECES_F8);
        assert_eq!(check_col_eg_pieces(&lay, &merged).unwrap_err().name, NAME_PIECES);
        assert!(sp::check_col_eg_pieces_mutant(&lay, &merged, M::NoPieceShape).is_ok());
        let homes = otail_mask_homes(OTAIL_EGTIE, OTAIL_FLTIE, OTAIL_T_ST).unwrap();
        assert_eq!(homes.len(), N_MASK_HOMES);
        let e = otail_mask_homes(OTAIL_EGTIE, OTAIL_EGTIE + 4 * 87, OTAIL_T_ST).unwrap_err();
        assert_eq!((e.class, e.name), (F8Class::Mr14, NAME_MASK_HOMES));
        assert!(otail_mask_homes(OTAIL_EGTIE, OTAIL_FLTIE + 1, OTAIL_T_ST).is_err());
    }

    #[test]
    fn pub_st_tiles_eval_and_claim() {
        let lay = Mr14Layout::nano().unwrap();
        let map = st_tile_map(&lay).unwrap();
        assert_eq!(map.iter().filter(|m| m.is_some()).count(), N_TILES_REAL);
        let ps = build_pub_st(&honest_layers(), W_UNEMB).unwrap();
        let distinct: std::collections::BTreeSet<i32> = ps.scales.iter().copied().collect();
        assert_eq!((distinct.len(), ps.scales[0], ps.column.len()), (57, -1, 2048));
        let per_tensor = |i: u8| map.iter().filter(|m| **m == Some(i)).count();
        assert_eq!((per_tensor(0), per_tensor(1), per_tensor(25), per_tensor(56)), (64, 16, 4, 2));
        assert!(ps.column[(ST_SLICE * 18 + 32) as usize..].iter().all(|&v| v == 0), "gain and padding tiles");
        let mut r = Rng(3);
        let rho = r.pt(ST_LOG);
        let table: Vec<E> = ps.column.iter().map(|&v| fe_i64(v)).collect();
        assert_eq!(ps.eval(&rho).unwrap(), mle(&table, &rho).unwrap());
        let c = pub_st_lin_claim(&ps, &rho, OTAIL_T_ST).unwrap();
        let geo: Vec<(u32, u64, u32, usize)> = c.terms.iter().map(|t| (t.oracle, t.offset, t.log_size, t.point.len())).collect();
        assert_eq!(geo, [(ORACLE_TAIL, OTAIL_T_ST, 10, 10), (ORACLE_TAIL, OTAIL_T_ST + 1024, 10, 10)]);
        assert_eq!((c.terms[0].coef, c.terms[1].coef), (E::ONE - rho[10], rho[10]));
        let halves = c.terms[0].coef * mle(&table[..1024], &rho[..10]).unwrap() + c.terms[1].coef * mle(&table[1024..], &rho[..10]).unwrap();
        assert_eq!(halves, c.value, "the 2 halves give PubST~(rho_st) exactly");
        verify_st_tie(c.value, &ps, &rho).unwrap();
        assert!(pub_st_lin_claim(&ps, &rho, OTAIL_T_ST + 64).is_err());
        pub_st_lin_claim(&ps, &rho, (1 << 26) - 2048).unwrap();
        assert!(pub_st_lin_claim(&ps, &rho, 1 << 26).is_err());
        assert!(pub_st_lin_claim(&ps, &rho[..10], OTAIL_T_ST).is_err());
        for edge in [E::ZERO, E::ONE] {
            let mut flat = rho.clone();
            flat[10] = edge;
            assert_eq!(pub_st_lin_claim(&ps, &flat, OTAIL_T_ST).unwrap_err().name, NAME_ST_TIE);
        }
        assert!(ps.eval(&rho[..10]).is_err());
        let mk = || Blake3Chain::new(b"tv/f8/test", MODE_H1K3E, FIELD_GF3, &[7u8; 32]);
        let (a, b) = (draw_rho_st(&mut mk()), draw_rho_st(&mut mk()));
        assert_eq!((a.len(), &a), (11, &b));
        let mut hi = honest_layers();
        hi[3].down = 9 + 127;
        assert_eq!(build_pub_st(&hi, W_UNEMB).unwrap_err().name, NAME_ST_RANGE);
        assert_eq!(build_pub_st(&honest_layers()[..7], W_UNEMB).unwrap_err().name, NAME_LEAF_ARITY);
    }

    #[test]
    fn f_pubst_forgeries_refused_and_mutants_accept() {
        let mut heads = honest_layers();
        heads[2].wq[2] += 10;
        let e = build_pub_st(&heads, W_UNEMB).unwrap_err();
        assert_eq!((e.class, e.name), (F8Class::PubSt, NAME_SINGLE_SCALE));
        assert!(sp::build_pub_st_mutant(&heads, W_UNEMB, M::NoHeadEquality).is_ok());
        let mut wo = honest_layers();
        wo[5].wo[3] = wo[5].wo[3].saturating_sub(10);
        assert_eq!(build_pub_st(&wo, W_UNEMB).unwrap_err().name, NAME_SINGLE_SCALE);
        // Honest per-head trailing-zero spread <= 9 uses max(head_frac) - 9.
        let mut sub = honest_layers();
        sub[0].wq = vec![20, 19, 22, 19];
        let ps_sub = build_pub_st(&sub, W_UNEMB).unwrap();
        let lay_sub = Mr14Layout::nano().unwrap();
        let wq0_idx = lay_sub.trainable().find(|s| s.layer == 0 && s.kind == TensorKind::Wq).unwrap().st_index.unwrap();
        assert_eq!(ps_sub.scales[usize::from(wq0_idx)], 13);

        let honest = build_pub_st(&honest_layers(), W_UNEMB).unwrap();
        let mut r = Rng(4);
        let rho = r.pt(ST_LOG);
        let opened = honest.eval(&rho).unwrap();
        let tampered = build_pub_st(&honest_layers(), W_UNEMB + 1).unwrap();
        let e = verify_st_tie(opened, &tampered, &rho).unwrap_err();
        assert_eq!((e.class, e.name), (F8Class::PubSt, NAME_ST_TIE));
        assert!(sp::verify_st_tie_mutant(opened, &tampered, &rho, M::NoStTie).is_ok());
        let mut drift = honest.clone();
        drift.column[ST_SLICE as usize * 5 + 7] += 20;
        assert_eq!(verify_st_tie(drift.eval(&rho).unwrap(), &honest, &rho).unwrap_err().name, NAME_ST_TIE);

        let no_emb = sp::build_pub_st_mutant(&honest_layers(), W_UNEMB, M::EmbScaleFromLayers).unwrap();
        assert!(verify_st_tie(opened, &no_emb, &rho).is_err(), "completeness control: no embedding entry refuses the honest T_ST");
    }

    /// The O_end opening on simulated cells: the name of the first false claim.
    fn sim_end(claims: &[LinClaim], emb: &[E], unemb: &[E], tst: &[E]) -> Result<(), &'static str> {
        const TST_HI: u64 = OTAIL_T_ST + 1024;
        const HALF: u32 = ST_LOG - 1;
        for c in claims {
            let mut acc = E::ZERO;
            for t in &c.terms {
                let cells = match (t.oracle, t.offset, t.log_size) {
                    (ORACLE_MR14, EMB_OFF, EMB_LOG) => emb,
                    (ORACLE_MR14, UNEMB_OFF, EMB_LOG) => unemb,
                    (ORACLE_TAIL, OTAIL_T_ST, HALF) => &tst[..1024],
                    (ORACLE_TAIL, TST_HI, HALF) => &tst[1024..],
                    other => panic!("no simulated cells at {other:?}"),
                };
                acc = acc + t.coef * mle(cells, &t.point).unwrap();
            }
            if acc != c.value {
                return Err(if c.terms[0].oracle == ORACLE_MR14 { NAME_EMB_TIE } else { NAME_ST_TIE });
            }
        }
        Ok(())
    }

    #[test]
    fn f_mr14_embed_forgeries_refused_and_mutants_accept() {
        let mut r = Rng(5);
        let emb: Vec<E> = (0..1u32 << EMB_LOG).map(|_| E::from_base(F::reduce(r.next()))).collect();
        let mut unemb = emb.clone();
        let ps = build_pub_st(&honest_layers(), W_UNEMB).unwrap();
        let tst: Vec<E> = ps.column.iter().map(|&v| fe_i64(v)).collect();
        let (pt, c, rho) = (r.pt(EMB_LOG), r.e(), r.pt(ST_LOG));
        let claims = f8_end_public_claims(&pt, c, &ps, &rho, OTAIL_T_ST).unwrap();
        assert_eq!(claims.len(), 2);
        check_emb_tie_claim(&claims[0]).unwrap();
        assert_eq!(sim_end(&claims, &emb, &unemb, &tst), Ok(()));
        unemb[123_457] = unemb[123_457] + E::ONE;
        assert_eq!(sim_end(&claims, &emb, &unemb, &tst), Err(NAME_EMB_TIE));
        let mutant = sp::f8_end_public_claims_mutant(&pt, c, &ps, &rho, OTAIL_T_ST, M::NoEmbTie).unwrap();
        assert_eq!(sim_end(&mutant, &emb, &unemb, &tst), Ok(()), "mutant without the tie accepts the untied copy");
        let tampered = build_pub_st(&honest_layers(), W_UNEMB + 1).unwrap();
        let unemb = emb.clone();
        let tc = f8_end_public_claims(&pt, c, &tampered, &rho, OTAIL_T_ST).unwrap();
        assert_eq!(sim_end(&tc, &emb, &unemb, &tst), Err(NAME_ST_TIE));
        let tm = sp::f8_end_public_claims_mutant(&pt, c, &tampered, &rho, OTAIL_T_ST, M::NoStTie).unwrap();
        assert_eq!(sim_end(&tm, &emb, &unemb, &tst), Ok(()));

        let mut same = claims[0].clone();
        same.terms[1].coef = c;
        assert_eq!(check_emb_tie_claim(&same).unwrap_err().name, NAME_EMB_TIE);
        let mut off = claims[0].clone();
        off.terms[1].offset = UNEMB_OFF + (1 << 19);
        assert!(check_emb_tie_claim(&off).is_err());
        assert!(emb_unemb_tie_claim(&pt[..19], c).is_err() && emb_unemb_tie_claim(&pt, E::ZERO).is_err());

        let mut n = 0;
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k).unwrap();
            check_chunk_tie_offset(k, mr14_chunk_off(k).unwrap()).unwrap();
            if k >= N_EMB_CHUNKS {
                let e = check_chunk_tie_offset(k, g.flat_off).unwrap_err();
                assert_eq!((e.class, e.name), (F8Class::Mr14, NAME_CHUNK_TIE));
                assert!(sp::check_chunk_tie_offset_mutant(k, g.flat_off, M::FlatChunkOffset).is_ok());
                n += 1;
            }
        }
        assert_eq!(n, 15);
        check_mr14_data_end(19 << 19).unwrap();
        for bad in [17 << 19, MR14_DATA_END, (19 << 19) + 1] {
            assert_eq!(check_mr14_data_end(bad).unwrap_err().name, NAME_CHUNK_TIE);
            assert!(sp::check_mr14_data_end_mutant(bad, M::NoDataEnd).is_ok());
        }
    }

    fn honest_pair() -> (F8StepStatement, F8StepStatement) {
        let mut s1 = F8StepStatement::nano(1, STMT_DEV).unwrap();
        s1.batch_digest = [0x11; 32];
        s1.or14_in_root = [0xA0; 32];
        s1.or14_out_root = [0xA1; 32];
        s1.mr14_in_root = [0xB0; 32];
        s1.fwd_stmt_digest = [0xC0; 32];
        s1.bwd_stmt_digest = [0xD0; 32];
        let mut s2 = s1.clone();
        s2.step_index = 2;
        s2.batch_digest = [0x22; 32];
        s2.or14_in_root = s1.or14_out_root;
        s2.or14_out_root = [0xA2; 32];
        s2.mr14_in_root = [0xB1; 32];
        s2.fwd_stmt_digest = [0xC1; 32];
        s2.bwd_stmt_digest = [0xD1; 32];
        (s1, s2)
    }

    #[test]
    fn honest_m2_handoff_verifies_in_dev_mode() {
        let (s1, s2) = honest_pair();
        let rep = verify_m2_f8_handoff_in(&s1, &s2, F8Mode::Dev).unwrap();
        assert_eq!((rep.steps, rep.obligations, rep.link_root), ((1, 2), 6, [0xA1; 32]));
        assert!(rep.line().starts_with("TV_F8_HANDOFF OK steps=1->2 obligations=6/6"));
        let by_bytes = verify_m2_f8_handoff_bytes(&s1.encode(), &s2.encode());
        assert_eq!(by_bytes, verify_m2_f8_handoff_in(&s1, &s2, F8Mode::of_build()), "bytes run in the build's mode");
        assert_eq!(by_bytes.is_ok(), DEV_BUILD);
        let shipped = sp::verify_m2_f8_handoff_as_shipped(&s1, &s2, F8Mode::Dev);
        assert_eq!(shipped.map_err(|e| e.name), if DEV_BUILD { Ok(rep.clone()) } else { Err(NAME_STMT_BYTE) });
        assert_eq!(check_stmt_byte(STMT_DEV, F8Mode::Dev, 1, false).unwrap_err().name, NAME_STMT_BYTE);
        check_stmt_byte(STMT_DEV, F8Mode::Dev, 1, true).unwrap();
        assert_eq!(NANO_SHAPE.batch_seqs, 1);
        let mut c1 = s1.clone();
        c1.stmt_version = STMT_DEV_C1B;
        let mut c2 = s2.clone();
        c2.stmt_version = STMT_DEV_C1B;
        verify_m2_f8_handoff_in(&c1, &c2, F8Mode::Dev).unwrap();
        check_start_pin(&s1, &[0xA0; 32]).unwrap();
        assert_eq!(check_start_pin(&s1, &[0xA1; 32]).unwrap_err().name, NAME_OR14_LINK);
        assert_eq!(F8Mode::of_build(), if DEV_BUILD { F8Mode::Dev } else { F8Mode::Record });
    }

    #[test]
    fn f_mr14_handoff_forgeries_refused_and_mutants_accept() {
        type Edit = fn(&mut F8StepStatement, &mut F8StepStatement);
        let cases: [(&str, Edit, F8Mode, &str, M); 14] = [
            ("1-bit flip in OR14_out(1)", |a, _| a.or14_out_root[7] ^= 1, F8Mode::Dev, NAME_OR14_LINK, M::NoOr14Link),
            ("step indices 1 then 3", |_, b| b.step_index = 3, F8Mode::Dev, NAME_STEP_INDEX, M::NoStepIndex),
            ("step 2 is a 0xb8 chain step", |_, b| b.design = DESIGN_M1_CHAIN, F8Mode::Dev, NAME_DESIGN, M::NoDesign),
            ("lr word tampered on both steps", |a, b| { a.hyper[0] ^= 1; b.hyper[0] ^= 1; }, F8Mode::Dev, NAME_RECIPE, M::NoRecipe),
            ("max_norm tampered on step 2", |_, b| b.hyper[5] = 0x4000_0000, F8Mode::Dev, NAME_RECIPE, M::NoRecipe),
            ("gain word drift on step 2", |_, b| b.gain_word = 0x3F80_0001, F8Mode::Dev, NAME_GAIN_FROZEN, M::NoRecipe),
            ("MR14 flat layout digest", |a, b| { a.layout_digest[0] ^= 1; b.layout_digest[0] ^= 1; }, F8Mode::Dev, NAME_RECIPE, M::NoRecipe),
            ("1 batch for both steps", |a, b| b.batch_digest = a.batch_digest, F8Mode::Dev, NAME_BATCH, M::NoBatch),
            ("DEV statement byte in a record build", |_, _| {}, F8Mode::Record, NAME_STMT_BYTE, M::NoStmtByte),
            ("batch of 32 sequences on both steps", |a, b| { a.shape.batch_seqs = 32; b.shape.batch_seqs = 32; }, F8Mode::Dev, NAME_RECIPE, M::NoRecipe),
            ("zero MR14_in root on step 1", |a, _| a.mr14_in_root = [0; 32], F8Mode::Dev, NAME_STEP_DIGEST, M::NoDigests),
            ("zero forward digest on step 2", |_, b| b.fwd_stmt_digest = [0; 32], F8Mode::Dev, NAME_STEP_DIGEST, M::NoDigests),
            ("zero backward digest on step 1", |a, _| a.bwd_stmt_digest = [0; 32], F8Mode::Dev, NAME_STEP_DIGEST, M::NoDigests),
            ("1 forward statement for both steps", |a, b| b.fwd_stmt_digest = a.fwd_stmt_digest, F8Mode::Dev, NAME_STEP_DIGEST, M::NoDigests),
        ];
        let mut n = 0;
        for (what, edit, mode, name, m) in cases {
            let (mut s1, mut s2) = honest_pair();
            edit(&mut s1, &mut s2);
            let e = verify_m2_f8_handoff_in(&s1, &s2, mode).expect_err(what);
            assert_eq!((e.class, e.name), (F8Class::Handoff, name), "{what}: {}", e.line());
            assert!(sp::verify_m2_f8_handoff_mutant(&s1, &s2, mode, m).is_ok(), "{what}: mutant {m:?} must accept");
            n += 1;
        }
        assert_eq!(n, 14);
        // Honest steps t >= 2 can share public backward shape/scale parameters.
        {
            let (s1, mut s2) = honest_pair();
            s2.bwd_stmt_digest = s1.bwd_stmt_digest;
            assert!(verify_m2_f8_handoff_in(&s1, &s2, F8Mode::Dev).is_ok());
        }
        let (s1, s2) = honest_pair();
        let mut z = s1.clone();
        z.or14_in_root = [0; 32];
        assert_eq!(check_start_pin(&z, &[0; 32]).unwrap_err().name, NAME_OR14_LINK);
        assert!(sp::check_start_pin_mutant(&z, &[0; 32], M::NoStartPin).is_ok());
        let mut late = s1.clone();
        late.step_index = 2;
        assert_eq!(check_start_pin(&late, &[0xA0; 32]).unwrap_err().name, NAME_STEP_INDEX);
        assert!(sp::check_start_pin_mutant(&late, &[0xA0; 32], M::NoStartPin).is_ok());
        assert_eq!(verify_m2_f8_handoff(&s1, &s2).unwrap_err().name, NAME_STMT_BYTE);
        let (mut r1, mut r2) = honest_pair();
        r1.stmt_version = 4;
        r2.stmt_version = 4;
        assert_eq!(verify_m2_f8_handoff(&r1, &r2).unwrap_err().name, NAME_STMT_BYTE, "0xf8 has no record byte yet");
        let (mut d1, d2) = honest_pair();
        d1.or14_in_root = d2.or14_out_root;
        assert_eq!(verify_m2_f8_handoff_in(&d1, &d2, F8Mode::Dev).unwrap_err().name, NAME_OR14_LINK, "cycle");
    }

    #[test]
    fn step_design_pair_admitted_and_mixed_or_chain_refused_by_name() {
        use zkml_verifier::fasr_next::{DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED};
        let (mut a, mut b) = honest_pair();
        a.design = DESIGN_M1_STEP_DECLARED;
        b.design = DESIGN_M1_STEP_DECLARED;
        verify_m2_f8_handoff_in(&a, &b, F8Mode::Dev).expect("an honest 0xf9 pair");
        type Edit = fn(&mut F8StepStatement, &mut F8StepStatement);
        let cases: [(&str, Edit); 4] = [
            ("0xf8 then 0xf9", |_, b| b.design = DESIGN_M1_STEP_DECLARED),
            ("0xf9 then 0xf8", |a, _| a.design = DESIGN_M1_STEP_DECLARED),
            ("step 1 is a 0xb9 chain step", |a, _| a.design = DESIGN_M1_CHAIN_DECLARED),
            ("both steps 0xb9", |a, b| { a.design = DESIGN_M1_CHAIN_DECLARED; b.design = DESIGN_M1_CHAIN_DECLARED; }),
        ];
        let mut n = 0;
        for (what, edit) in cases {
            let (mut s1, mut s2) = honest_pair();
            edit(&mut s1, &mut s2);
            let e = verify_m2_f8_handoff_in(&s1, &s2, F8Mode::Dev).expect_err(what);
            assert_eq!((e.class, e.name), (F8Class::Handoff, NAME_DESIGN), "{what}: {}", e.line());
            assert!(sp::verify_m2_f8_handoff_mutant(&s1, &s2, F8Mode::Dev, M::NoDesign).is_ok(), "{what}: mutant must accept");
            n += 1;
        }
        println!("F8_DESIGN_PAIR handoff refused={n} of 4");
        assert_eq!(n, 4);
    }

    #[test]
    fn f8_statement_codec_is_strict() {
        let (s1, _) = honest_pair();
        let b = s1.encode();
        assert_eq!((b.len(), F8StepStatement::decode(&b).unwrap()), (F8_STMT_LEN, s1.clone()));
        assert_eq!((&b[..8], b[PINS_END], b[PINS_END + 1]), (&F8_STMT_MAGIC[..], DESIGN_M1_STEP, STMT_DEV));
        let refuse = |x: &[u8]| F8StepStatement::decode(x).unwrap_err().name;
        assert_eq!(refuse(&b[..F8_STMT_LEN - 1]), NAME_CODEC);
        let mut long = b.clone();
        long.push(0);
        assert_eq!(refuse(&long), NAME_CODEC);
        let mut magic = b.clone();
        magic[0] ^= 1;
        assert_eq!(refuse(&magic), NAME_CODEC);
        for at in [24usize, 25] {
            let mut flag = b.clone();
            flag[at] = 2;
            assert_eq!(refuse(&flag), NAME_CODEC, "flag byte {at}");
        }
        let d = s1.digest();
        let mut moved = 0;
        for i in 0..b.len() {
            let mut x = b.clone();
            x[i] ^= 1;
            if let Ok(s) = F8StepStatement::decode(&x) {
                assert_ne!(s.digest(), d, "byte {i}");
                moved += 1;
            }
        }
        assert_eq!(moved, F8_STMT_LEN - 8, "every byte but the magic decodes and moves the digest");
        let mut ch = Blake3Chain::new(b"tv/f8/test", MODE_H1K3E, FIELD_GF3, &[0u8; 32]);
        let before = ch.digest();
        s1.absorb_into(&mut ch);
        assert_ne!(ch.digest(), before);
    }
}
