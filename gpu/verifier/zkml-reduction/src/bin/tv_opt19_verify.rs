//! Standalone verifier of the B.3 full-model optimizer proof (`TVOPT19v4/v5`):
//! the B.3 records (integer gradient cast-in, A10 leaf square and heap node,
//! A9, A11) over the 8,655,104 parameters of Llama Nano 8M (8,650,752
//! trainable, the 17 gains frozen at 1.0) in 19 canonical (28, 4) chunks (4
//! tied-embedding chunks of 2^18 rows, 15 dense chunks of 2^19). Links only
//! `zkml-reduction`. Author: Deepak Buddha.
//!
//! ```text
//! tv_opt19_verify <opt19_step.zkp> --expect-or14-in <64 hex>
//!     --expect-step-t <N> [--threads N]
//! ```
//!
//! The header carries the AdamW step `t >= 1`; the verifier recomputes the 8
//! hyper words of the recipe at `t` (exact FP32 RNE) and absorbs `t`.
//! Per chunk: the masked kc2 zero-check, the masked LogUp-GKR stack of its
//! lookup trees, 2 masked ties to the proof-end oracles (the heap root
//! included), the masked COL_EG piece ties on the CastIn exponent cells, the
//! 4 zero-valued A10 heap copy ties and 1 C2' opening of (chunk, companion,
//! mask). Chunk 18 adds the 9 13-round FLOOR mirror ties and `GainFrozen`:
//! `N = 0`, `w = w2 = 1.0`, `m = v = m1 = v1 = 0` on the 4,352 gain rows and
//! `N = w = m = v = 0` on the padding rows. Then the O_tail
//! checks (the domain of c, then the A10 top: the 19 heap roots summed, sqrt,
//! +clip_eps, max_norm / denom, min with 1, all exact FP32 RNE, onto the c
//! cells tied to every chunk), the table stack, sum_chunks + sum_otail == sum_table and the
//! multi-seed `O_end` opening of (MR14, BR14, OR14_in, OR14_out, O_tail, mask)
//! with the embedding tie, the PubST claim and the 0xF8 section 6 scope rules.
//! Version 5 also compares the nine O_tail FLOOR blocks to BR14 in that
//! opening. The composed verifier checks their backward producers.
//! Exit 0: VERIFIED; 1: REFUSED; 2: usage, or a build without `field_k3`.

#![forbid(unsafe_code)]

// Shared with tv_opt19_prove (by path): each binary uses a part of it.
#[cfg(feature = "field_k3")]
#[allow(dead_code)]
pub mod opt19 {
    use std::collections::BTreeMap;
    use std::time::Instant;

    use ark_ff::{One, Zero};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{pad_slot_start, CommitCfg, Shape, END_LAYER};
    use zkml_reduction::fasr_next::c2p_verify::gf::E as VerE;
    use zkml_reduction::fasr_next::c2p_verify::verify::{
        self as ver, query_count, Commitment as VerCommitment, LinClaim as VerLinClaim, LinTerm as VerLinTerm,
        Params as VerParams, Regime as VerRegime, Shape as VerShape, Statement as VerStatement, FIELD_GF3,
        MODE_H1K3E, ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_END_MASK_EXT, ORACLE_MODEL, ORACLE_OPT_IN,
        ORACLE_OPT_OUT, ORACLE_TAIL, SETTLED as VER_SETTLED,
    };
    use zkml_reduction::fasr_next::field::{canon, ChallengeField, B, P};
    use zkml_reduction::fasr_next::fs::{ext_bytes, Blake3Chain, FsChain, Tag};
    use zkml_reduction::fasr_next::ft::masked::{ftm_degs, FtmGeom, FtmLayer};
    use zkml_reduction::fasr_next::ft_stack::masked::{
        ftm_c_sum_terms, ftm_frames, ftm_k, verify_ft_stack_masked, FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof,
    };
    use zkml_reduction::fasr_next::ft_stack::Public;
    use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm};
    use zkml_reduction::fasr_next::tags::{RG_GAMMA, RG_MU};
    use zkml_reduction::goldilocks::{lift, Ext as E};
    use zkml_reduction::tv::a17_opt19_arm::{self as a17, A17Homes, A17OtailChecks};
    use zkml_reduction::tv::deg5_zc::{
        verify_deg5_zc, AtomSpec, Gate, MaskPlan, Selector, ZcOut, ZcPlan, ZcProof, ZcStatement,
    };
    use zkml_reduction::tv::b3_gemm_ver as b3v;
    use zkml_reduction::tv::b3_gradient_bridge as gradient_bridge;
    use zkml_reduction::tv::f8_contract as f8;
    use zkml_reduction::tv::f8_step_wire::OPT19_FLOOR_BR14_MAGIC as FLOOR_BR14_MAGIC;
    use zkml_reduction::tv::fp32_rne_ref;
    use zkml_reduction::tv::opt_lean_gates::{
        self as og, build_opt_b3_dense_circuit, build_opt_b3_embed_circuit, chunk16_sets, validate_pubs, AffineForm,
        AtomHome, CheckItem, DecayMode, GateFam, GateSel, GateSpec, LeanOp, MonoKey, OptForm, OptLeanCircuit,
        OptLeanPlacement, OtailChecks, QuadPoly, RgKind, RgLookupSpec, RowSet, TvOptLeanPubs, BR_G_SCAT, BR_M,
        BR_M_NEXT, BR_V, BR_V_NEXT, BR_W, BR_W8_FIELD, BR_W_NEXT, OT_CE, OT_CF, SC_C, SC_CE, SC_CF, SC_ST,
        ST_TOP_BITS, ST_TOP_BITS_C16,
    };
    use zkml_verifier::sound_inference::LeafFracs;

    pub type Res<T> = Result<T, String>;

    // ---- Public shape

    /// Rows of a full chunk (log) and of an embedding chunk.
    pub const K: usize = 19;
    pub const N: usize = 1 << K;
    pub const K_EMB: usize = 18;
    pub const N_EMB_CHUNKS: usize = 4;
    pub const N_CHUNKS: usize = 19;
    pub const GAIN_CHUNK: usize = 18;
    pub const N_PARAMS: u64 = 8_655_104;
    pub const N_TENSORS: usize = 74;
    pub const GAIN_REAL: usize = 266_496;
    pub const N_TILES_REAL: usize = 544;
    pub const N_TILES_ALL: usize = 576;
    pub const ST_TOP_BITS_EMB: u32 = 4;
    /// Chunk oracle C_k (28,4): the B.3 record cells, bridges (the scatter
    /// leg after the 10 on the tied embedding), scalars, ZC masks, FT slot.
    pub const LOG_N: u32 = 28;
    // 474 dense columns need m <= 16; the device leaf hash has no m = 32 build
    pub const LOG_M: u32 = 4;
    pub const ELL_MAX: u32 = LOG_N - LOG_M;
    pub const ST_SLICE: u64 = 64;
    /// Scalar column: c, c_e, c_f, the s_T slice at 64, the A17 amax at 128.
    pub const SCALAR_SPAN: usize = 192;
    /// The host-filled part of the scalar column (the amax slice is device).
    pub const SCALAR_HOST: usize = a17::A17_AMAX_SLICE as usize;
    pub const SLOT_RF: u64 = 16_384;
    pub const SLOT_SPAN: usize = 16_384 + 16 * (2 + K);
    /// Companion D_k (19,6): the chunk stack's R-C frame, the 2 tie masks,
    /// the COL_EG tie masks; chunk 18 adds the FLOOR tie masks and the 9
    /// FLOOR source blocks (the B3-2/B3-3 stand-in).
    // 4,096 pads x 64 at ORACLE_BOUNDARY leave (18,6) no data cells
    pub const D_LOG_N: u32 = 19;
    pub const D_LOG_M: u32 = 6;
    pub const D_RC_SPAN: usize = 4096;
    pub const D_TIE: u64 = 4096;
    pub const D_CTIE: u64 = 4100;
    pub const D_EG: u64 = 4104;
    pub const D_FLTIE: u64 = 4248;
    pub const D_SMALL: usize = 4288;
    pub const D_FLOOR: u64 = 8192;
    pub const D_SPAN_GAIN: usize = (D_FLOOR as usize) + N_FLOOR_BLK * FL_BLK as usize;
    /// FLOOR blocks: 8 FLOOR_L_l, then FLOOR_HEAD, 2^13 cells each.
    pub const N_FLOOR_BLK: usize = 9;
    pub const FL_LOG: u32 = 13;
    pub const FL_BLK: u64 = 1 << FL_LOG;
    pub const HEAD_BLK: usize = 8;
    /// Gain rows of chunk 18: 17 vectors of 256 from row 2^18, frozen.
    pub const GAIN_ROW0: u64 = 1 << 18;
    pub const N_GAIN_VEC: usize = 17;
    /// Pieces: 8 embedding legs, 24 MLP, 32 wq heads, 8 wo, 16 wk/wv.
    pub const N_PIECES: usize = f8::N_PIECES_F8;
    /// Proof-end oracles (26,6): MR14, OR14_in, OR14_out, O_tail; BR14 (25,3).
    pub const E_LOG_N: u32 = 26;
    pub const E_LOG_M: u32 = 6;
    pub const BR_LOG_N: u32 = 25;
    pub const BR_LOG_M: u32 = 3;
    pub const E_ELL: u32 = BR_LOG_N - BR_LOG_M;
    /// OR14 regions w, m, v, chunk k at `base + flat_off(k)`.
    pub const OR_W: u64 = f8::OR14_W;
    pub const OR_M: u64 = f8::OR14_M;
    pub const OR_V: u64 = f8::OR14_V;
    /// O_tail (oracle 10): multiplicities [0, 2^25), the table stack frames,
    /// scalars and helpers, tie masks, the 19 heap roots, the s_T column,
    /// the A10 top cells, then the O_tail-check masks.
    pub const T_TAIL: u64 = 1 << 25;
    pub const TAIL_SPAN: usize = 1 << 16;
    pub const TAB_RC: u64 = 4096;
    pub const TAB_RB: u64 = 8192;
    pub const TAB_RF: u64 = 32_768;
    pub const T_SCAL: u64 = (1 << 25) + (1 << 17);
    pub const T_HELP: u64 = T_SCAL + 3;
    pub const T_TIE: u64 = T_SCAL + 64;
    pub const T_CTIE: u64 = T_SCAL + 192;
    pub const T_EGTIE: u64 = T_SCAL + 256;
    pub const T_FLTIE: u64 = T_SCAL + 776;
    /// Heap root of chunk k: cells (e, f, h) at `T_ROOT + 4 k`.
    pub const T_ROOT: u64 = T_SCAL + 1024;
    pub const ROOT_SPAN: u64 = 4 * N_CHUNKS as u64;
    pub const T_ST: u64 = T_SCAL + 2048;
    /// The A10 top cells: 18 adds, then Sv, Den, U of the clip record, the min.
    pub const T_TOP: u64 = T_SCAL + 4096;
    pub const TOP_SPAN: u64 = 1024;
    pub const T_OZ: u64 = T_SCAL + 8192;
    pub const T_SMALL_END: u64 = T_SCAL + 16_384;
    pub const T_OFT: u64 = T_SCAL + (1 << 16);
    pub const T_END: u64 = T_OFT + TAIL_SPAN as u64;
    /// The O_tail FLOOR mirror: 9 blocks of 2^13 (73,728 cells).
    pub const T_FLOOR: u64 = T_END;
    pub const T_FLOOR_END: u64 = T_FLOOR + N_FLOOR_BLK as u64 * FL_BLK;
    /// The O_tail checks: 2^11 rows over the s_T column; the 5 domain leaves
    /// and 4 gates, then the A10 top (18 adds, sqrt, +clip_eps, div, min).
    pub const OT_K: usize = 11;
    pub const OT_N: usize = 1 << OT_K;
    /// Then the A17 rule on the 2^11 amax rows: 11 columns, 5 leaves, and
    /// its gates whose row set is not empty (13 at most).
    pub const OT_LOOK: usize = 277 + a17::A17_OT_LEAVES;
    pub const OT_GATES: usize = 507;
    pub const OT_NF: usize = 628 + a17::A17_OT_CELLS;
    pub const TOP_ADDS: usize = 18;
    /// The A10 clip words of the recipe: max_norm 1.0, clip_eps 1e-6.
    pub const CLIP_BITS: [u32; 2] = [0x3F80_0000, 0x3586_37BD];
    /// The FP32 word of 1.0 (the min's bound K1).
    pub const ONE_W: u32 = 0x3F80_0000;
    /// log2 of the A10 norm tree's padded leaf count.
    pub const NORM_TREE_LOG: u32 = 24;
    pub const T_TAB: usize = 4;
    pub const D_TAB: usize = 23;
    /// The 2^25 table: region 0 base, tuple block offset, entries.
    pub const RG_R0: u64 = 1 << 24;
    pub const RG_TOFF: u64 = 12_608_512;
    pub const RG_NTAB: usize = 1 << 25;
    /// Llama Nano 8M recipe words: lr (6e-4), wd, beta1, beta2, eps.
    pub const RECIPE_BITS: [u32; 5] = [0x3A1D_4952, 0x3DCC_CCCD, 0x3F66_6666, 0x3F73_3333, 0x322B_CC77];
    /// Largest AdamW step a header may claim (bounds the `beta^t` loop).
    pub const MAX_STEP_T: u32 = zkml_reduction::tv::f8_step_wire::MAX_STEP_T;

    /// Open conditions named by the proof (1 bit each).
    pub const COND_NAMES: [&str; 8] = [
        "BR_G and BR_G_SCAT tied to the BR14 B3 region only: the region is not tied to the 0xB8 backward's GEMM claims (B3-4b)",
        "OC6 GPU atomic multiplicities",
        "masks drawn on the host (OS entropy)",
        "synthetic SplitMix weights and integer gradients (N, e_G)",
        "19 per-chunk C2' openings (no deferred n_g group)",
        "A17 scale rule enforced by the prover alone (TV-C04)",
        "synthetic FLOOR sources in D_18 (B3-2 layer and B3-3 O_head_bwd oracles not joined)",
        "the 57 PubST scales come from the header, not from the 0xB8 forward statement",
    ];
    pub const COND_FLAGS: u64 = (1 << COND_NAMES.len()) - 1;
    /// The v5 end opening also authenticates the nine BR14 exponent blocks.
    pub const OPT_FLOOR_BR14: u64 = 1 << 63;
    pub const FLOOR_BR14_FLAGS: u64 = COND_FLAGS | OPT_FLOOR_BR14;

    fn binds_br14_floors(flags: u64) -> bool {
        flags == FLOOR_BR14_FLAGS
    }

    const STMT: Tag = Tag::new(b"tv/opt19/stmt");
    const ROOTS: Tag = Tag::new(b"tv/opt19/roots");
    const MASK_ROOT: Tag = Tag::new(b"tv/opt19/mask_root");
    const TIE_VALS: Tag = Tag::new(b"tv/opt19/tie_vals");
    const TIE_RHO: Tag = Tag::new(b"tv/opt19/tie_rho");
    const TIE_GAMMA: Tag = Tag::new(b"tv/opt19/tie_gamma");
    const TIE_LAM: Tag = Tag::new(b"tv/opt19/tie_lam");
    const TIE_LAMC: Tag = Tag::new(b"tv/opt19/tie_lamc");
    const CP_RHO: Tag = Tag::new(b"tv/opt19/copy_rho");
    const CP_GAMMA: Tag = Tag::new(b"tv/opt19/copy_gamma");
    const EG_RHO: Tag = Tag::new(b"tv/opt19/eg_rho");
    const EG_LAM: Tag = Tag::new(b"tv/opt19/eg_lam");
    const FL_RHO: Tag = Tag::new(b"tv/opt19/fl_rho");
    const FL_LAM: Tag = Tag::new(b"tv/opt19/fl_lam");
    const EMB_RHO: Tag = Tag::new(b"tv/opt19/emb_rho");
    const EMB_COEF: Tag = Tag::new(b"tv/opt19/emb_coef");
    const BRIDGE_VALS: Tag = Tag::new(b"tv/opt19/bridge_vals");
    const A17_RHO: Tag = Tag::new(b"tv/opt19/a17_sel_rho");
    const A17_OMEGA: Tag = Tag::new(b"tv/opt19/a17_omega");
    const RG_BETA: Tag = Tag::new(b"rg/beta");
    pub const MAGIC: &[u8; 9] = b"TVOPT19v4";

    fn proof_magic(flags: u64) -> &'static [u8; 9] {
        if binds_br14_floors(flags) { FLOOR_BR14_MAGIC } else { MAGIC }
    }

    /// Column `j` of a chunk of 2^19 rows.
    pub fn col(j: usize) -> u64 {
        (j as u64) << K
    }

    /// Column `j` of a chunk of 2^log rows.
    pub fn colk(log: u32, j: usize) -> u64 {
        (j as u64) << log
    }

    pub fn fe(x: u64) -> E {
        E::from_base(B::from(x))
    }

    /// The canonical word of a signed integer of magnitude below p.
    pub fn word_i(x: i64) -> u64 {
        if x < 0 { P - x.unsigned_abs() } else { x as u64 }
    }

    /// The field image of a signed integer.
    pub fn fe_i(x: i64) -> E {
        fe(word_i(x))
    }

    /// 1 chunk: its rows, tiles and place in the flat `nano_model_specs` order.
    /// Kind 0: 2^19 dense, kind 1: chunk 18 (mixed decay, gains), kind 2:
    /// embedding chunk of 2^18.
    #[derive(Clone, Copy, Debug)]
    pub struct ChunkGeo {
        pub idx: usize,
        pub kind: usize,
        pub log: u32,
        pub n_real: usize,
        pub tile_shift: u32,
        pub top_bits: u32,
        pub flat_off: u64,
    }

    impl ChunkGeo {
        pub fn rows(&self) -> usize {
            1 << self.log
        }
        pub fn col(&self, j: usize) -> u64 {
            colk(self.log, j)
        }
        pub fn cols(&self) -> Cols {
            cols_of(self.kind)
        }
        /// Trainable rows: chunk 18 stops before the gains.
        pub fn n_train(&self) -> usize {
            if self.kind == 1 { GAIN_ROW0 as usize } else { self.n_real }
        }
    }

    /// The record form of a chunk kind.
    pub const fn form_of(kind: usize) -> OptForm {
        if kind == 2 { OptForm::B3Embed } else { OptForm::B3Dense }
    }

    /// C_k columns after the record cells: bridges, scalars, ZC masks, slot,
    /// then the 3 A17 cells (sel, gap_lo, gap_hi).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Cols {
        pub bridge: usize,
        pub scalar: usize,
        pub zc: usize,
        pub slot: usize,
        pub a17: usize,
    }

    pub const fn cols_of(kind: usize) -> Cols {
        let f = form_of(kind);
        let scalar = f.n_cells() + f.n_bridge();
        Cols { bridge: f.n_cells(), scalar, zc: scalar + 1, slot: scalar + 2, a17: scalar + 3 }
    }

    /// The A17 homes of a chunk: the 3 cell columns and the amax slice.
    pub fn a17_homes(g: &ChunkGeo) -> A17Homes {
        let cl = g.cols();
        let home = |offset| AtomHome { oracle: ORACLE_MODEL, offset };
        A17Homes {
            cells: std::array::from_fn(|j| home(g.col(cl.a17 + j))),
            amax: home(g.col(cl.scalar) + a17::A17_AMAX_SLICE),
        }
    }

    /// The C_k offsets of the A17 sel, gap_lo, gap_hi columns and amax slice.
    pub fn a17_cols(g: &ChunkGeo) -> [u64; 4] {
        let h = a17_homes(g);
        [h.cells[0].offset, h.cells[1].offset, h.cells[2].offset, h.amax.offset]
    }

    /// A paired mutant: the kinds without 1 A17 check, for the control runs
    /// only. `Off` is the statement of record ([`verify`] builds no other).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum A17Mut {
        #[default]
        Off,
        /// Chunk: the sel Bool gate takes the Link polynomial.
        NoSelBool,
        /// Chunk: the sel * gap Split gate takes the Link polynomial.
        NoSelGap,
        /// Chunk: the gap_hi Range(24) leaf reads gap_lo.
        NoGapHi,
        /// Chunk: no per-tile sel-sum claim.
        NoSelSum,
        /// O_tail: the ub Range(8) leaf reads ex (ub leaves the leaf source).
        NoOtUpper,
        /// O_tail: the 2 tight gates take the decode polynomial.
        NoOtTight,
        /// O_tail: [`A17Mut::NoOtUpper`] and [`A17Mut::NoOtTight`].
        NoOtRule,
    }

    /// The chunk side of `m` on a kind's circuit (A17 gates and leaves last).
    fn mutate_chunk(circ: &mut OptLeanCircuit, m: A17Mut) {
        let (ng, nl) = (circ.gates.len(), circ.lookups.len());
        match m {
            A17Mut::NoSelBool => circ.gates[ng - 3].poly = circ.gates[ng - 1].poly.clone(),
            A17Mut::NoSelGap => circ.gates[ng - 2].poly = circ.gates[ng - 1].poly.clone(),
            A17Mut::NoGapHi => circ.lookups[nl - 1].key = circ.lookups[nl - 2].key.clone(),
            _ => {}
        }
    }

    /// The O_tail side of `m` on the A17 check set.
    fn mutate_ot(a: &mut A17OtailChecks, m: A17Mut) {
        if matches!(m, A17Mut::NoOtUpper | A17Mut::NoOtRule) {
            let ex = a.leaves[0].key.clone();
            a.leaves.iter_mut().filter(|l| l.name == a17::NAME_A17_OT_UPPER).for_each(|l| l.key = ex.clone());
        }
        if matches!(m, A17Mut::NoOtTight | A17Mut::NoOtRule) {
            let dec = a.gates[0].poly.clone();
            a.gates.iter_mut().filter(|g| g.name == a17::NAME_A17_OT_TIGHT).for_each(|g| g.poly = dec.clone());
        }
    }

    /// The A17 atom (gap_lo or gap_hi) each of the kind's last 2 lookups
    /// reads as its Range(24) key.
    pub fn a17_leaf_atoms(kd: &Kind) -> Res<[usize; 2]> {
        let (nf0, n0) = (kd.form.n_atoms(), kd.nlook - a17::A17_LEAVES);
        let mut out = [0usize; 2];
        for (j, o) in out.iter_mut().enumerate() {
            let l = kd.circ.lookups.get(n0 + j).ok_or("A17 lookup")?;
            let at = match l.key.terms.as_slice() {
                [(a, c)] if c.is_one() => (*a as usize).checked_sub(nf0),
                _ => None,
            };
            let plain = l.key.const_offset.is_zero() && l.key.dmask_coef.is_zero() && l.kind == RgKind::Range(a17::A17_GAP_BITS);
            match at {
                Some(a @ (a17::A17_GAP_LO | a17::A17_GAP_HI)) if plain => *o = a,
                _ => return Err(format!("kind {}: A17 lookup {} is not Range(24) of a gap limb", kd.id, n0 + j)),
            }
        }
        Ok(out)
    }

    /// The kind's lookups for the device range fold, with the 2 A17 gap keys
    /// (the last 2 lookups) folded as 0; the prover adds the gap limbs of
    /// [`a17_leaf_atoms`] to those 2 trees after the fold.
    pub fn fold_lookups(kd: &Kind) -> Res<Vec<RgLookupSpec>> {
        let (nf0, n0) = (kd.form.n_atoms(), kd.nlook - a17::A17_LEAVES);
        let mut ls = kd.circ.lookups.clone();
        if ls.len() != kd.nlook {
            return Err(format!("kind {}: {} lookups, owed {}", kd.id, ls.len(), kd.nlook));
        }
        a17_leaf_atoms(kd)?;
        for (j, l) in ls.iter_mut().enumerate() {
            let reads = |f: &AffineForm| f.terms.iter().any(|&(a, _)| a as usize >= nf0);
            let a17_leaf = l.op == a17::A17_OP && l.ref_index >= a17::A17_REF0;
            let a17_read = std::iter::once(&l.key).chain(l.vals.iter()).any(reads);
            if a17_leaf != (j >= n0) || a17_read != (j >= n0) {
                return Err(format!("kind {}: lookup {j} is off the A17 fold layout", kd.id));
            }
            if j < n0 {
                continue;
            }
            if l.vals.iter().any(|v| !v.terms.is_empty() || !v.const_offset.is_zero()) {
                return Err(format!("kind {}: A17 lookup {j} has a value", kd.id));
            }
            l.key = AffineForm { terms: Vec::new(), const_offset: B::zero(), dmask_coef: B::zero() };
        }
        Ok(ls)
    }

    pub fn chunk_geo(k: usize) -> ChunkGeo {
        if k < N_EMB_CHUNKS {
            let flat_off = (k as u64) << K_EMB;
            ChunkGeo { idx: k, kind: 2, log: K_EMB as u32, n_real: 1 << K_EMB, tile_shift: 14, top_bits: ST_TOP_BITS_EMB, flat_off }
        } else if k < GAIN_CHUNK {
            let flat_off = ((k - 2) as u64) << K;
            ChunkGeo { idx: k, kind: 0, log: K as u32, n_real: N, tile_shift: 14, top_bits: ST_TOP_BITS, flat_off }
        } else {
            ChunkGeo { idx: k, kind: 1, log: K as u32, n_real: GAIN_REAL, tile_shift: 13, top_bits: ST_TOP_BITS_C16, flat_off: 16 << K }
        }
    }

    pub fn chunk_name(k: usize) -> &'static str {
        match k {
            0..=3 => "embedding quarter",
            4..=15 => "2 MLP matrices",
            16 | 17 => "8 attention wq/wo",
            _ => "16 attention wk/wv + 17 RMSNorm gains",
        }
    }

    /// The chunk and row of flat parameter `i` (the `nano_model_specs` order).
    pub fn chunk_of_flat(i: u64) -> (usize, usize) {
        if i < (N_EMB_CHUNKS as u64) << K_EMB {
            ((i >> K_EMB) as usize, (i & ((1 << K_EMB) - 1)) as usize)
        } else {
            (2 + (i >> K) as usize, (i & (N as u64 - 1)) as usize)
        }
    }

    // ---- The statement

    /// The 2^25 table map: region-1 range blocks `(width, base)`, tuple entries.
    pub struct TabPub {
        pub blocks: Vec<(usize, u64)>,
        pub tuples: Vec<(u64, [u64; 4], u64)>,
    }

    fn tab_pub() -> Res<TabPub> {
        let (mut blocks, mut off, mut toff) = (Vec::new(), 0u64, None);
        for &b in &og::RG_RANGE_WIDTHS[1..] {
            if b == 8 {
                toff = Some(off);
                off += og::RG_TUPLE_BLOCK;
            }
            blocks.push((usize::from(b), RG_R0 + off));
            off += 1u64 << b;
        }
        if toff != Some(RG_TOFF) || off != og::RG_REGION1_ENTRIES {
            return Err(format!("table map: tuple block at {toff:?}, region 1 of {off}"));
        }
        let tuples: Vec<(u64, [u64; 4], u64)> = og::rg_tuple_table_entries_b3()
            .iter()
            .enumerate()
            .map(|(u, t)| (RG_R0 + RG_TOFF + u as u64, t.cols, t.table_tag))
            .collect();
        if tuples.len() != 755 {
            return Err(format!("B.3 table of {} tuple entries, owed 755", tuples.len()));
        }
        Ok(TabPub { blocks, tuples })
    }

    /// 1 circuit kind: 2^19 dense (uniform decay), chunk 18 (dense, decay on
    /// the wk/wv rows, the gains frozen) or a 2^18 tied-embedding chunk.
    pub struct Kind {
        pub id: usize,
        pub form: OptForm,
        pub cols: Cols,
        pub log: u32,
        pub circ: OptLeanCircuit,
        pub st: ZcStatement,
        pub plan: ZcPlan,
        pub nf: usize,
        pub nlook: usize,
        pub ngates: usize,
        pub dm: (u64, u64),
        pub top_bits: u32,
        pub geom_c: FtmGeom,
        /// First cells of the Tree and Sq gadgets.
        pub tree: usize,
        pub sq: usize,
        /// The e_G cell of CastIn and (tied embedding) of CastInS.
        pub eg: usize,
        pub egs: Option<usize>,
        /// The A17 cell columns and amax slice (rows of this kind).
        pub a17: A17Homes,
    }

    impl Kind {
        /// The e_G cell a piece ties: CastInS for the scatter leg.
        pub fn eg_cell(&self, scat: bool) -> Res<usize> {
            if scat { self.egs.ok_or_else(|| format!("kind {}: no scatter leg", self.id)) } else { Ok(self.eg) }
        }
    }

    pub fn placement(log: u32, top_bits: u32, cl: Cols) -> OptLeanPlacement {
        let c = |j| colk(log, j);
        OptLeanPlacement {
            mask_oracle: ORACLE_MODEL,
            mask_base: c(cl.zc),
            cells: AtomHome { oracle: ORACLE_MODEL, offset: 0 },
            bridges: std::array::from_fn(|b| AtomHome { oracle: ORACLE_MODEL, offset: c(cl.bridge + b) }),
            scalars: std::array::from_fn(|s| AtomHome {
                oracle: ORACLE_MODEL,
                offset: c(cl.scalar) + if s == SC_ST { ST_SLICE } else { s as u64 },
            }),
            st_top_bits: top_bits,
        }
    }

    fn interval(s: &RowSet) -> Res<(u64, u64)> {
        match s {
            RowSet::Interval { lo, hi } => Ok((*lo, *hi)),
            RowSet::Table(_) => Err("chunk 18 sets must be intervals".into()),
        }
    }

    /// The frozen gain rows `[2^18, GAIN_REAL)` and the padding rows
    /// `[GAIN_REAL, 2^19)` of chunk 18.
    pub fn c18_frozen_sets() -> Res<(RowSet, RowSet)> {
        let gset = chunk16_sets().1;
        if interval(&gset)? != (GAIN_ROW0, GAIN_REAL as u64) || GAIN_ROW0 + 256 * N_GAIN_VEC as u64 != GAIN_REAL as u64 {
            return Err(format!("chunk 18 gain set {gset:?}, owed [2^18, {GAIN_REAL})"));
        }
        Ok((gset, RowSet::Interval { lo: GAIN_REAL as u64, hi: N as u64 }))
    }

    fn build_kind(pubs: &TvOptLeanPubs, id: usize) -> Res<Kind> {
        build_kind_m(pubs, id, A17Mut::Off)
    }

    fn build_kind_m(pubs: &TvOptLeanPubs, id: usize, m: A17Mut) -> Res<Kind> {
        let (log, top_bits) = match id {
            0 => (K as u32, ST_TOP_BITS),
            1 => (K as u32, ST_TOP_BITS_C16),
            _ => (K_EMB as u32, ST_TOP_BITS_EMB),
        };
        let (form, cl) = (form_of(id), cols_of(id));
        let place = placement(log, top_bits, cl);
        let (mode, dm) = if id == 1 {
            let dset = chunk16_sets().0;
            let dm = interval(&dset)?;
            (DecayMode::MixedDecay(dset), dm)
        } else {
            (DecayMode::UniformDecay(true), (0, 1u64 << log))
        };
        let mut circ = if form == OptForm::B3Embed {
            let scat = AtomHome { oracle: ORACLE_MODEL, offset: colk(log, cl.bridge + BR_G_SCAT) };
            build_opt_b3_embed_circuit(pubs, &mode, log as usize, &place, scat)?
        } else {
            build_opt_b3_dense_circuit(pubs, &mode, log as usize, &place)?
        };
        if id == 1 {
            let (gset, pad_set) = c18_frozen_sets()?;
            circ.attach_gain_frozen(gset, pad_set)?;
        }
        let homes = A17Homes::opt19(&circ.place, log as usize)?;
        let geo = (0..N_CHUNKS).map(chunk_geo).find(|g| g.kind == id).ok_or("chunk kind")?;
        if homes != a17_homes(&geo) {
            return Err(format!("kind {id}: A17 homes off the 3 columns after the slot"));
        }
        a17::attach_a17_gates_at(&mut circ, homes)?;
        mutate_chunk(&mut circ, m);
        let st = circ.kc2_statement(MaskPlan::Last)?;
        let plan = st.resolve().map_err(|r| r.why)?;
        let (nf, nlook, ngates) = (circ.nf(), circ.lookups.len(), circ.gates.len());
        let want = a17::A17_KIND_WANT[id];
        let atoms_ok = nf == form.n_atoms() + a17::A17_ATOMS;
        if (nf, nlook, ngates) != want || !atoms_ok || cl.bridge + form.n_bridge() != cl.scalar {
            return Err(format!("kind {id}: {nf} atoms, {nlook} lookups, {ngates} gates, owed {want:?}"));
        }
        let span = |op: LeanOp, len: usize| -> Res<usize> {
            match circ.op_span(op) {
                Some((at, n)) if n == len => Ok(at),
                s => Err(format!("kind {id}: {op:?} span {s:?}, owed {len} cells")),
            }
        };
        let (tree, sq, eg) = (span(LeanOp::Tree, og::TREE_SHAPE.0)?, span(LeanOp::Sq, 19)?, span(LeanOp::CastIn, og::CI_SHAPE.0)?);
        let egs = if form == OptForm::B3Embed { Some(span(LeanOp::CastInS, og::CI_SHAPE.0)?) } else { None };
        if eg != 11 || (form == OptForm::B3Embed && egs != Some(41)) {
            return Err(format!("kind {id}: CastIn e_G cells {eg}, {egs:?}, owed 11 and 41"));
        }
        if form == OptForm::B3Embed {
            let a = form.bridge_atom(BR_G_SCAT);
            let s = circ.atoms[a];
            if a != 539 || s.offset != colk(log, 539) || s.oracle != ORACLE_MODEL {
                return Err(format!("kind {id}: BR_G_SCAT atom {a} at {}", s.offset));
            }
        }
        let geom_c = FtmGeom {
            oracle: ORACLE_MODEL,
            rb: colk(log, cl.slot),
            rf: colk(log, cl.slot) + SLOT_RF,
            rc_oracle: ORACLE_BOUNDARY,
            rc: 0,
        };
        let k = ftm_k(nlook);
        let depth = log as usize;
        geom_c
            .check(ftm_frames(k, depth), (0, 2 + depth as u64), Some(k))
            .map_err(|r| format!("{}: {}", r.name, r.why))?;
        if 6 * (1usize << k) + 8 > D_RC_SPAN {
            return Err(format!("R-C frame of 2^{k} units past the companion's {D_RC_SPAN} cells"));
        }
        let slot_end = colk(log, cl.slot) + SLOT_SPAN as u64;
        if geom_c.round_cell(ftm_frames(k, depth)) > geom_c.rf || geom_c.group_cell(2 + depth as u64, 0) > slot_end {
            return Err(format!("kind {id}: stack frames leave the FT slot"));
        }
        Ok(Kind { id, form, cols: cl, log, circ, st, plan, nf, nlook, ngates, dm, top_bits, geom_c, tree, sq, eg, egs, a17: homes })
    }

    // ---- The A10 top in the O_tail checks

    /// An input of a top add: a heap root slot or an earlier add.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TopIn {
        Root(usize),
        Add(usize),
    }

    /// The A10 top in the order of the 2^24 tree: the 4 embedding roots in
    /// pairs, the 15 dense roots, +0 pads to 32, 5 levels; `x + +0 = x` for
    /// `x >= +0`, so only 18 adds remain. The last add is `nu`.
    pub fn top_adds() -> Res<Vec<(TopIn, TopIn)>> {
        let mut adds = vec![(TopIn::Root(0), TopIn::Root(1)), (TopIn::Root(2), TopIn::Root(3))];
        let mut lvl = vec![Some(TopIn::Add(0)), Some(TopIn::Add(1))];
        lvl.extend((N_EMB_CHUNKS..N_CHUNKS).map(|k| Some(TopIn::Root(k))));
        lvl.resize(1 << (NORM_TREE_LOG as usize - K), None);
        while lvl.len() > 1 {
            let mut next = Vec::with_capacity(lvl.len() / 2);
            for p in lvl.chunks(2) {
                next.push(match (p[0], p[1]) {
                    (Some(x), Some(y)) => {
                        adds.push((x, y));
                        Some(TopIn::Add(adds.len() - 1))
                    }
                    (x, None) => x,
                    (None, y) => y,
                });
            }
            lvl = next;
        }
        if adds.len() != TOP_ADDS || lvl[0] != Some(TopIn::Add(TOP_ADDS - 1)) {
            return Err(format!("A10 top: {} adds, root {:?}", adds.len(), lvl[0]));
        }
        Ok(adds)
    }

    /// Where the prover reads a top cell: cell `j` of the B.3 dense record of
    /// add `i`, of the clip record, or the min cells `(b, t0, t1)`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum TopSrc {
        Add(usize, usize),
        Clip(usize),
        Min(usize),
    }

    /// The donor record spans `(first cell, count)` of Tree, Sv, Den and U.
    pub type TopSpans = [(usize, usize); 4];

    #[derive(Clone, Copy)]
    enum Sub {
        At(u16),
        K(B),
    }

    fn quad(a: u16, b: u16) -> MonoKey {
        MonoKey::Quad(a.min(b), a.max(b))
    }

    fn poly_of(terms: impl IntoIterator<Item = (MonoKey, B)>) -> QuadPoly {
        let mut acc: BTreeMap<MonoKey, B> = BTreeMap::new();
        for (k, c) in terms {
            let k = if let MonoKey::Quad(a, b) = k { quad(a, b) } else { k };
            *acc.entry(k).or_insert_with(B::zero) += c;
        }
        QuadPoly { terms: acc.into_iter().filter(|t| !t.1.is_zero()).collect() }
    }

    fn sub_poly(p: &QuadPoly, m: &dyn Fn(usize) -> Res<Sub>) -> Res<QuadPoly> {
        let mut out = Vec::with_capacity(p.terms.len());
        for &(k, c) in &p.terms {
            out.push(match k {
                MonoKey::One => (MonoKey::One, c),
                MonoKey::Lin(a) => match m(a as usize)? {
                    Sub::At(x) => (MonoKey::Lin(x), c),
                    Sub::K(v) => (MonoKey::One, c * v),
                },
                MonoKey::Quad(a, b) => match (m(a as usize)?, m(b as usize)?) {
                    (Sub::At(x), Sub::At(y)) => (quad(x, y), c),
                    (Sub::At(x), Sub::K(v)) | (Sub::K(v), Sub::At(x)) => (MonoKey::Lin(x), c * v),
                    (Sub::K(u), Sub::K(v)) => (MonoKey::One, c * u * v),
                },
            });
        }
        Ok(poly_of(out))
    }

    fn sub_form(f: &AffineForm, m: &dyn Fn(usize) -> Res<Sub>) -> Res<AffineForm> {
        if !f.dmask_coef.is_zero() {
            return Err("a grafted leaf reads the decay mask".into());
        }
        let (mut acc, mut k0) = (BTreeMap::<u16, B>::new(), f.const_offset);
        for &(a, c) in &f.terms {
            match m(a as usize)? {
                Sub::At(x) => *acc.entry(x).or_insert_with(B::zero) += c,
                Sub::K(v) => k0 += c * v,
            }
        }
        Ok(AffineForm { terms: acc.into_iter().filter(|t| !t.1.is_zero()).collect(), const_offset: k0, dmask_coef: B::zero() })
    }

    /// Builds the top onto the O_tail checks: new cells from `T_TOP`.
    struct Graft<'a> {
        ck: &'a mut OtailChecks,
        top: Vec<(u64, TopSrc)>,
    }

    impl Graft<'_> {
        fn atom(&mut self, s: AtomSpec) -> Res<u16> {
            let a = u16::try_from(self.ck.atoms.len()).map_err(|_| "O_tail atom count".to_string())?;
            self.ck.atoms.push(s);
            Ok(a)
        }

        fn cell(&mut self, src: TopSrc) -> Res<u16> {
            let at = T_TOP + self.top.len() as u64;
            if at >= T_TOP + TOP_SPAN {
                return Err(format!("A10 top cells past {TOP_SPAN}"));
            }
            self.top.push((at, src));
            self.atom(AtomSpec::scalar(ORACLE_TAIL, at))
        }

        fn cells(&mut self, n: usize, src: impl Fn(usize) -> TopSrc) -> Res<Vec<u16>> {
            (0..n).map(|j| self.cell(src(j))).collect()
        }

        /// The gates and leaves of `op` in the donor's check order, each atom
        /// mapped by `m` (an atom or a public constant).
        fn gadget(&mut self, donor: &OptLeanCircuit, op: LeanOp, m: &dyn Fn(usize) -> Res<Sub>) -> Res<()> {
            for item in &donor.order {
                match *item {
                    CheckItem::Gate(i) if donor.gates[i].op == op => {
                        let g = &donor.gates[i];
                        let poly = sub_poly(&g.poly, m)?;
                        if g.sel != GateSel::All || poly.degree() == 0 {
                            return Err(format!("{op:?} gate {}: selector {:?}, degree {}", g.ref_index, g.sel, poly.degree()));
                        }
                        self.ck.order.push(CheckItem::Gate(self.ck.gates.len()));
                        self.ck.gates.push(GateSpec { poly, ..g.clone() });
                    }
                    CheckItem::Lookup(j) if donor.lookups[j].op == op => {
                        let l = &donor.lookups[j];
                        let vals = [sub_form(&l.vals[0], m)?, sub_form(&l.vals[1], m)?, sub_form(&l.vals[2], m)?];
                        self.ck.order.push(CheckItem::Lookup(self.ck.lookups.len()));
                        self.ck.lookups.push(RgLookupSpec { key: sub_form(&l.key, m)?, vals, ..l.clone() });
                    }
                    _ => {}
                }
            }
            Ok(())
        }

        fn gate(&mut self, fam: GateFam, terms: Vec<(MonoKey, B)>) {
            let ref_index = self.ck.gates.len() as u16;
            self.ck.order.push(CheckItem::Gate(self.ck.gates.len()));
            self.ck.gates.push(GateSpec { op: LeanOp::OTail, fam, ref_index, sel: GateSel::All, poly: poly_of(terms) });
        }

        fn range(&mut self, bits: u8, a: u16) {
            let key = AffineForm { terms: vec![(a, B::one())], ..AffineForm::default() };
            let ref_index = self.ck.lookups.len() as u16;
            self.ck.order.push(CheckItem::Lookup(self.ck.lookups.len()));
            self.ck.lookups.push(RgLookupSpec { op: LeanOp::OTail, ref_index, kind: RgKind::Range(bits), key, vals: Default::default() });
        }
    }

    /// `(e, f, h)` of a finite FP32 word of sign 0 (the record cell form).
    pub fn efh(w: u32) -> [u64; 3] {
        let e = u64::from((w >> 23) & 0xFF);
        [e, u64::from(w & 0x7F_FFFF), u64::from(e != 0)]
    }

    /// The A10 top on the 19 root slots, from the B.3 dense gadgets: 18 Tree
    /// adds, Sv, Den (`+clip_eps`) and U (`max_norm /`) of the record, Dd
    /// dropped (no bc2s in A10), then `c = min(ratio, 1)` on the `c, c_e, c_f`
    /// cells that the T7 ties bind to every chunk.
    fn graft_top(ck: &mut OtailChecks, pubs: &TvOptLeanPubs) -> Res<(Vec<(u64, TopSrc)>, TopSpans)> {
        use LeanOp::*;
        let [max_norm, clip_eps] = CLIP_BITS;
        if max_norm >> 31 != 0 || !(1..=254).contains(&((max_norm >> 23) & 0xFF)) {
            return Err("max_norm must be a positive normal".into());
        }
        let dp = TvOptLeanPubs { eps: clip_eps, ..*pubs };
        let donor = build_opt_b3_dense_circuit(&dp, &DecayMode::UniformDecay(true), OT_K, &ot_place())?;
        let span = |op: LeanOp| donor.op_span(op).ok_or_else(|| format!("donor: no {op:?} span"));
        let (tree, sv, dd, den, u, v1, m1) = (span(Tree)?, span(Sv)?, span(Dd)?, span(Den)?, span(U)?, span(V1)?, span(M1)?);
        if tree.1 != og::TREE_SHAPE.0 || (sv.1, den.1, u.1) != (19, 27, 30) || m1.1 < 21 {
            return Err(format!("donor spans Tree {tree:?} Sv {sv:?} Den {den:?} U {u:?} M1 {m1:?}"));
        }
        let inside = |a: usize, s: (usize, usize)| (s.0..s.0 + s.1).contains(&a);
        let mut g = Graft { ck, top: Vec::new() };
        let mut roots: Vec<[u16; 3]> = Vec::with_capacity(N_CHUNKS);
        for k in 0..N_CHUNKS {
            let mut r = [0u16; 3];
            for (c, x) in r.iter_mut().enumerate() {
                *x = g.atom(AtomSpec::scalar(ORACLE_TAIL, root_slot(k, c)))?;
            }
            roots.push(r);
        }
        let mut outs: Vec<[u16; 3]> = Vec::with_capacity(TOP_ADDS);
        for (i, &(l, r)) in top_adds()?.iter().enumerate() {
            let pick = |n: TopIn| match n {
                TopIn::Root(k) => roots[k],
                TopIn::Add(j) => outs[j],
            };
            let (li, ri) = (pick(l), pick(r));
            let cl = g.cells(tree.1 - 6, |j| TopSrc::Add(i, tree.0 + 6 + j))?;
            g.gadget(&donor, Tree, &|a| match a.checked_sub(tree.0) {
                Some(c @ 0..=2) => Ok(Sub::At(li[c])),
                Some(c @ 3..=5) => Ok(Sub::At(ri[c - 3])),
                Some(c) if c < tree.1 => Ok(Sub::At(cl[c - 6])),
                _ => Err(format!("top add {i}: Tree reads donor atom {a}")),
            })?;
            outs.push([cl[TREE_OUT - 6], cl[TREE_OUT - 5], cl[TREE_OUT - 4]]);
        }
        let nu = outs[TOP_ADDS - 1];
        let v1_out = v1.0 + v1.1 - 3;
        let svc = g.cells(sv.1, |j| TopSrc::Clip(sv.0 + j))?;
        g.gadget(&donor, Sv, &|a| match a {
            _ if inside(a, sv) => Ok(Sub::At(svc[a - sv.0])),
            _ if inside(a, (v1_out, 3)) => Ok(Sub::At(nu[a - v1_out])),
            _ => Err(format!("Sv reads donor atom {a}")),
        })?;
        let (sv_zx, dd_ef) = (sv.0 + 3, dd.0 + dd.1 - 2);
        let denc = g.cells(den.1, |j| TopSrc::Clip(den.0 + j))?;
        g.gadget(&donor, Den, &|a| match a {
            _ if inside(a, den) => Ok(Sub::At(denc[a - den.0])),
            _ if a == sv_zx => Ok(Sub::At(svc[3])),
            _ if inside(a, (dd_ef, 2)) => Ok(Sub::At(svc[sv.1 - 2 + a - dd_ef])),
            _ => Err(format!("Den reads donor atom {a}")),
        })?;
        let (den_out, m1_s, m1_out) = (den.0 + den.1 - 3, m1.0 + 17, m1.0 + m1.1 - 3);
        let mw = efh(max_norm).map(B::from);
        let uc = g.cells(u.1, |j| TopSrc::Clip(u.0 + j))?;
        g.gadget(&donor, U, &|a| match a {
            _ if inside(a, u) => Ok(Sub::At(uc[a - u.0])),
            _ if inside(a, (den_out, 3)) => Ok(Sub::At(denc[a - den.0])),
            _ if a == m1_s => Ok(Sub::K(B::from(u64::from(max_norm >> 31)))),
            _ if inside(a, (m1_out, 3)) => Ok(Sub::K(mw[a - m1_out])),
            _ => Err(format!("U reads donor atom {a}")),
        })?;
        // b = [ratio >= 1]: t0 + 2^24 t1 = (2b - 1)(key - K1) - (1 - b) in [0, 2^31)
        let (re, rf) = (uc[u.1 - 3], uc[u.1 - 2]);
        let b = g.cell(TopSrc::Min(0))?;
        let t0 = g.cell(TopSrc::Min(1))?;
        let t1 = g.cell(TopSrc::Min(2))?;
        let c_home = TIE_SCALARS.iter().position(|&s| s == SC_C).ok_or("c home")? as u64;
        let c = g.atom(AtomSpec::scalar(ORACLE_TAIL, T_SCAL + c_home))?;
        let (ce, cf) = (OT_CE as u16, OT_CF as u16);
        let (o, k1) = (B::one(), u64::from(ONE_W));
        let p = |x: u64| B::from(x);
        g.gate(GateFam::Bool, vec![(MonoKey::Lin(b), o), (quad(b, b), -o)]);
        g.gate(
            GateFam::Front,
            vec![
                (MonoKey::Lin(t0), o),
                (MonoKey::Lin(t1), p(1 << 24)),
                (quad(b, re), -p(1 << 24)),
                (quad(b, rf), -p(2)),
                (MonoKey::Lin(b), p(2 * k1 - 1)),
                (MonoKey::Lin(re), p(1 << 23)),
                (MonoKey::Lin(rf), o),
                (MonoKey::One, -p(k1 - 1)),
            ],
        );
        g.gate(GateFam::Link, vec![(MonoKey::Lin(ce), o), (MonoKey::Lin(b), -p(127)), (MonoKey::Lin(re), -o), (quad(b, re), o)]);
        g.gate(GateFam::Link, vec![(MonoKey::Lin(cf), o), (MonoKey::Lin(rf), -o), (quad(b, rf), o)]);
        g.gate(GateFam::Link, vec![(MonoKey::Lin(c), o), (MonoKey::Lin(ce), -p(1 << 23)), (MonoKey::Lin(cf), -o)]);
        g.range(24, t0);
        g.range(7, t1);
        let top = g.top;
        if top.len() != TOP_ADDS * (tree.1 - 6) + sv.1 + den.1 + u.1 + 3 {
            return Err(format!("A10 top: {} cells", top.len()));
        }
        Ok((top, [tree, sv, den, u]))
    }

    /// Renumbers the atoms: the first `fixed`, then those a leaf reads, then
    /// the rest, so the leaves read the first source columns; returns that
    /// column count.
    fn leaves_first(ck: &mut OtailChecks, fixed: usize) -> Res<usize> {
        let nf = ck.atoms.len();
        let mut read = vec![false; nf];
        for l in &ck.lookups {
            for f in std::iter::once(&l.key).chain(l.vals.iter()) {
                for &(a, _) in &f.terms {
                    read[a as usize] = true;
                }
            }
        }
        let mut order: Vec<usize> = (0..fixed).collect();
        order.extend((fixed..nf).filter(|&a| read[a]));
        order.extend((fixed..nf).filter(|&a| !read[a]));
        let mut perm = vec![0u16; nf];
        for (new, &old) in order.iter().enumerate() {
            perm[old] = u16::try_from(new).map_err(|_| "atom index".to_string())?;
        }
        let m = |a: usize| -> Res<Sub> { Ok(Sub::At(perm[a])) };
        ck.atoms = order.iter().map(|&a| ck.atoms[a]).collect();
        for g in ck.gates.iter_mut() {
            g.poly = sub_poly(&g.poly, &m)?;
        }
        for l in ck.lookups.iter_mut() {
            l.key = sub_form(&l.key, &m)?;
            for v in l.vals.iter_mut() {
                *v = sub_form(v, &m)?;
            }
        }
        Ok(fixed + (fixed..nf).filter(|&a| read[a]).count())
    }

    /// The O_tail checks: the domain of c_e, c_f and s_T (the 2^11 column
    /// holding the 19 slices), helpers `[top, inv]` at `T_HELP`, then the
    /// A10 top that derives `c` from the 19 root slots.
    pub struct OtK {
        pub checks: OtailChecks,
        pub st: ZcStatement,
        pub plan: ZcPlan,
        pub nf: usize,
        pub ngates: usize,
        pub geom: FtmGeom,
        /// The top cells from `T_TOP` and where the prover reads each.
        pub top: Vec<(u64, TopSrc)>,
        pub spans: TopSpans,
        /// Source columns the leaves read (atoms `0 .. n_src`).
        pub n_src: usize,
        /// The selector of each gate (`Some` only on the A17 gates).
        pub sels: Vec<Option<Selector>>,
        /// The A17 checks at the PubST column, the T_ST tile map, and the
        /// renumbered atom of each A17 O_tail column.
        pub a17: A17OtailChecks,
        pub tile_map: Vec<Option<u8>>,
        pub a17_atoms: [usize; a17::A17_OT_CELLS],
    }

    impl OtK {
        pub fn zc_gates(&self) -> Vec<Gate> {
            let g = self.checks.gates.iter().zip(&self.sels);
            g.map(|(g, s)| Gate { terms: g.poly.monos(), sel: s.clone() }).collect()
        }

        pub fn csr(&self) -> Res<og::OptLeanCsr> {
            og::csr_with_sels(&self.checks.gates, self.nf, OT_K, &self.sels)
        }

        /// Gate `i` is in force on row `x` (its selector keeps the row).
        pub fn gate_live(&self, i: usize, x: usize) -> bool {
            match &self.sels[i] {
                Some(Selector::Table(t)) => t.get(x).is_some_and(|b| !b.is_zero()),
                Some(_) => false,
                None => true,
            }
        }

        /// Row `x` (atom values `v`): each gate on the rows its selector keeps.
        pub fn check_row(&self, x: usize, v: &[B]) -> Res<usize> {
            self.checks.check_live(v, &|i| self.gate_live(i, x)).map_err(|e| format!("O_tail row {x}: {e:?}"))
        }
    }

    /// Appends the A17 checks: atom 0 on the s_T atom, the 11 columns as new
    /// atoms; only the gates whose row set is not empty. Returns the selectors.
    fn graft_a17(ck: &mut OtailChecks, a: &A17OtailChecks) -> Res<Vec<Option<Selector>>> {
        let st = ck.atoms.iter().position(|s| *s == a.atoms[a17::OTA_ST]).ok_or("A17: no s_T atom in the O_tail checks")?;
        let base = ck.atoms.len();
        let at = |i: usize| if i == a17::OTA_ST { st } else { base + i - 1 };
        let m = |i: usize| -> Res<Sub> { Ok(Sub::At(u16::try_from(at(i)).map_err(|_| "atom index".to_string())?)) };
        let mut sels = vec![None; ck.gates.len()];
        ck.atoms.extend_from_slice(&a.atoms[1..]);
        let mut gmap = vec![None; a.gates.len()];
        for i in a.live_gates() {
            let g = &a.gates[i];
            gmap[i] = Some(ck.gates.len());
            let ref_index = a17::A17_REF0 + i as u16;
            let poly = sub_poly(&g.poly, &m)?;
            ck.gates.push(GateSpec { op: LeanOp::OTail, fam: GateFam::Link, ref_index, sel: GateSel::All, poly });
            sels.push(a.selector(g.rows));
        }
        let mut lmap = Vec::new();
        for l in a.rg_leaves() {
            lmap.push(ck.lookups.len());
            ck.lookups.push(RgLookupSpec { key: sub_form(&l.key, &m)?, ..l });
        }
        for &item in &a.order {
            match item {
                CheckItem::Gate(i) => ck.order.extend(gmap[i].map(CheckItem::Gate)),
                CheckItem::Lookup(j) => ck.order.push(CheckItem::Lookup(lmap[j])),
            }
        }
        Ok(sels)
    }

    pub fn ot_place() -> OptLeanPlacement {
        let home = |offset| AtomHome { oracle: ORACLE_TAIL, offset };
        OptLeanPlacement {
            mask_oracle: ORACLE_TAIL,
            mask_base: T_OZ,
            cells: home(0),
            bridges: std::array::from_fn(|_| home(0)),
            scalars: std::array::from_fn(|s| match TIE_SCALARS.iter().position(|&x| x == s) {
                Some(j) => home(T_SCAL + j as u64),
                None => home(if s == SC_ST { T_ST } else { 0 }),
            }),
            st_top_bits: OT_K as u32,
        }
    }

    fn build_ot(pubs: &TvOptLeanPubs, pst: &f8::PubSt, tile_map: Vec<Option<u8>>, m: A17Mut) -> Res<OtK> {
        let place = ot_place();
        let helpers = [AtomHome { oracle: ORACLE_TAIL, offset: T_HELP }, AtomHome { oracle: ORACLE_TAIL, offset: T_HELP + 1 }];
        let mut checks = OtailChecks::for_placement(&place, helpers);
        checks.tied_to(&place)?;
        let fixed = checks.atoms.len();
        let (top, spans) = graft_top(&mut checks, pubs)?;
        let mut a17c = a17::build_a17_otail_checks(&pst.column, &tile_map, a17::A17_GRAIN_D32)?;
        mutate_ot(&mut a17c, m);
        let a17_base = checks.atoms.len();
        let sels = graft_a17(&mut checks, &a17c)?;
        let a17_specs: Vec<AtomSpec> = checks.atoms[a17_base..].to_vec();
        let n_src = leaves_first(&mut checks, fixed)?;
        checks.tied_to(&place)?;
        if n_src > og::N_CELLS {
            return Err(format!("O_tail leaves read {n_src} atoms, the source has {} columns", og::N_CELLS));
        }
        let mut a17_atoms = [0usize; a17::A17_OT_CELLS];
        for (c, s) in a17_specs.iter().enumerate() {
            a17_atoms[c] = checks.atoms.iter().position(|x| x == s).ok_or("A17 O_tail column lost")?;
        }
        let nf = checks.atoms.len();
        let zc: Vec<Gate> = checks.gates.iter().zip(&sels).map(|(g, s)| Gate { terms: g.poly.monos(), sel: s.clone() }).collect();
        let st = ZcStatement::with_atoms(ORACLE_TAIL, T_OZ, OT_K, checks.atoms.clone(), zc, MaskPlan::Last)?.kc2();
        let plan = st.resolve().map_err(|r| r.why)?;
        let (nlook, ngates) = (checks.lookups.len(), checks.gates.len());
        let live = a17c.live_gates().len();
        if (nf, nlook, ngates) != (OT_NF, OT_LOOK, OT_GATES + live) || live == 0 {
            return Err(format!("O_tail checks: {nf} atoms, {nlook} lookups, {ngates} gates, owed ({OT_NF}, {OT_LOOK}, {OT_GATES} + {live})"));
        }
        if checks.lookups.iter().any(|l| std::iter::once(&l.key).chain(l.vals.iter()).any(|f| canon(f.dmask_coef) != 0)) {
            return Err("an O_tail leaf reads the decay mask".into());
        }
        let lay = &st.layout;
        let lo = lay.blocks.iter().chain(&lay.homes).min().copied().unwrap_or(0);
        let hi = lay.blocks.iter().chain(&lay.homes).max().copied().unwrap_or(0);
        if lo < T_OZ || hi + 64 > T_SMALL_END {
            return Err(format!("O_tail ZC masks [{lo}, {hi}] leave [{T_OZ}, {T_SMALL_END})"));
        }
        let geom = FtmGeom {
            oracle: ORACLE_TAIL,
            rb: T_OFT + TAB_RB,
            rf: T_OFT + TAB_RF,
            rc_oracle: ORACLE_TAIL,
            rc: T_OFT + TAB_RC,
        };
        let ko = ftm_k(OT_LOOK);
        geom.check(ftm_frames(ko, OT_K), (0, 2 + OT_K as u64), Some(ko)).map_err(|r| format!("{}: {}", r.name, r.why))?;
        if geom.round_cell(ftm_frames(ko, OT_K)) > geom.rf
            || geom.group_cell(2 + OT_K as u64, 0) > T_END
            || geom.rc_group_cell(ko, 2) > geom.rb
        {
            return Err("O_tail stack frames leave their slot".into());
        }
        Ok(OtK { checks, st, plan, nf, ngates, geom, top, spans, n_src, sels, a17: a17c, tile_map, a17_atoms })
    }

    pub struct Pub {
        pub hyper: [u32; 8],
        pub step_t: u32,
        pub kinds: [Kind; 3],
        pub ot: OtK,
        pub geom_t: FtmGeom,
        pub tab: TabPub,
        pub pieces: Vec<Piece>,
        pub pst: f8::PubSt,
        pub lay_digest: [u8; 32],
        pub a17_mut: A17Mut,
    }

    pub fn f8e(r: f8::F8Refusal) -> String {
        r.line()
    }

    /// The MR14 EndLayout cell of row 0 of chunk k (`+2^20` from chunk 4).
    pub fn mr14_off(k: usize) -> u64 {
        f8::mr14_chunk_off(k).unwrap_or(u64::MAX)
    }

    /// PubST from the 57 scales, through the per-layer fracs (`s_T + 9`).
    pub fn pub_st_of(scales: &[i32; f8::N_SCALES]) -> Res<f8::PubSt> {
        let lay = f8::Mr14Layout::nano().map_err(f8e)?;
        let mut fr = vec![LeafFracs { wq: vec![0; 4], wo: vec![0; 4], wk: vec![0], wv: vec![0], gate: 0, up: 0, down: 0 }; 8];
        let mut emb = 0u32;
        for s in lay.trainable() {
            let i = usize::from(s.st_index.unwrap_or(0));
            let f = u32::try_from(i64::from(scales[i]) + f8::FRAC_BIAS).map_err(|_| format!("scale {i} = {} below -9", scales[i]))?;
            let l = &mut fr[usize::from(s.layer)];
            match s.kind {
                f8::TensorKind::Embedding => emb = f,
                f8::TensorKind::Gate => l.gate = f,
                f8::TensorKind::Up => l.up = f,
                f8::TensorKind::Down => l.down = f,
                f8::TensorKind::Wq => l.wq = vec![f; 4],
                f8::TensorKind::Wo => l.wo = vec![f; 4],
                f8::TensorKind::Wk => l.wk = vec![f],
                f8::TensorKind::Wv => l.wv = vec![f],
                _ => return Err(format!("scale {i} on a gain")),
            }
        }
        let pst = f8::build_pub_st(&fr, emb).map_err(f8e)?;
        if pst.scales != *scales {
            return Err("PubST scales differ from the header".into());
        }
        Ok(pst)
    }

    pub fn cfg(oracle: u32) -> CommitCfg {
        CommitCfg { layer: END_LAYER, oracle, salted: true, zk: true, zk_e: true }
    }

    pub fn chunk_shapes() -> [(Shape, u32); 3] {
        [
            (Shape { log_n: LOG_N, log_m: LOG_M }, ORACLE_MODEL),
            (Shape { log_n: D_LOG_N, log_m: D_LOG_M }, ORACLE_BOUNDARY),
            (Shape { log_n: ELL_MAX + 1, log_m: 1 }, ORACLE_END_MASK),
        ]
    }

    /// O_end in the `[5, 6, 8, 9, 10, 15]` order.
    pub fn end_shapes() -> [(Shape, u32); 6] {
        let e = Shape { log_n: E_LOG_N, log_m: E_LOG_M };
        [
            (e, ORACLE_MODEL),
            (Shape { log_n: BR_LOG_N, log_m: BR_LOG_M }, ORACLE_BOUNDARY),
            (e, ORACLE_OPT_IN),
            (e, ORACLE_OPT_OUT),
            (e, ORACLE_TAIL),
            (Shape { log_n: E_ELL + 1, log_m: 1 }, ORACLE_END_MASK_EXT),
        ]
    }

    /// The BR14 B3 region: leg A of chunk k at `BR_B3 + mr14_off(k)`, the
    /// scatter leg of embedding chunk k at `BR_B3 + 2^20 + flat_off(k)`.
    pub const BR_B3: u64 = b3v::BR14_B3_BASE;
    pub const BR_B3_SCAT: u64 = BR_B3 + f8::UNEMB_OFF;

    /// The BR14 cell of row 0 of chunk k: leg A, or the scatter leg.
    pub fn br14_off(g: &ChunkGeo, scat: bool) -> u64 {
        if scat { BR_B3_SCAT + g.flat_off } else { BR_B3 + mr14_off(g.idx) }
    }

    /// The end of the BR14 cells the 19 chunk ties read.
    pub fn br14_tie_end() -> u64 {
        (0..N_CHUNKS)
            .map(chunk_geo)
            .flat_map(|g| {
                let n = 1u64 << g.log;
                let s = (g.kind == 2).then(|| br14_off(&g, true) + n);
                [Some(br14_off(&g, false) + n), s].into_iter().flatten()
            })
            .max()
            .unwrap_or(0)
    }

    /// Every region below its oracle's pad slot, and the frames apart.
    fn check_layout(pb_kinds: &[Kind; 3], pieces: &[Piece]) -> Res<()> {
        let [(s5, o5), (s6, o6), _] = chunk_shapes();
        let [(e5, _), (e6, _), (e8, _), (e9, _), (e10, _), _] = end_shapes();
        let pad5 = pad_slot_start(s5, cfg(o5));
        let mut pads = vec![
            ("D_k", D_SPAN_GAIN as u64, pad_slot_start(s6, cfg(o6))),
            ("MR14", f8::MR14_TIE_END, pad_slot_start(e5, cfg(ORACLE_MODEL))),
            ("BR14 gradient reads", br14_tie_end(), zkml_reduction::tv::b3_mlp_up::UP_BR14_BASE),
            ("BR14 gradient proof masks", b3v::BR14_WGRAD_MASK_LIMIT, gradient_bridge::FLOOR_BR14_BASE),
            ("BR14 floor/scatter bridge", gradient_bridge::GRADIENT_BR14_LIMIT, pad_slot_start(e6, cfg(ORACLE_BOUNDARY))),
            ("O_tail", T_FLOOR_END, pad_slot_start(e10, cfg(ORACLE_TAIL))),
            ("OR14_in", OR_V + f8::OR14_REGION, pad_slot_start(e8, cfg(ORACLE_OPT_IN))),
            ("OR14_out", OR_V + f8::OR14_REGION, pad_slot_start(e9, cfg(ORACLE_OPT_OUT))),
        ];
        for kd in pb_kinds {
            pads.push(("C_k slot", colk(kd.log, kd.cols.slot) + SLOT_SPAN as u64, pad5));
            pads.push(("C_k A17", colk(kd.log, kd.cols.a17 + a17::A17_CELLS), pad5));
            let amax_end = a17::A17_AMAX_SLICE + (1u64 << kd.top_bits);
            if kd.cols.a17 != kd.cols.slot + 1 || amax_end > SCALAR_SPAN as u64 || SCALAR_SPAN as u64 > colk(kd.log, 1) {
                return Err(format!("kind {}: A17 columns or amax slice misplaced", kd.id));
            }
        }
        let a17_end = a17::a17_ot_col(a17::A17_OT_CELLS);
        if a17::A17_OT_BASE < T_SMALL_END || a17_end > T_OFT || a17::A17_OT_BASE % OT_N as u64 != 0 {
            return Err("O_tail A17 columns misplaced".into());
        }
        for (what, end, pad) in pads {
            if end > pad {
                return Err(format!("{what} ends at {end}, past its pad slot {pad}"));
            }
        }
        let mr_end = (0..N_CHUNKS).map(|k| mr14_off(k) + chunk_geo(k).rows() as u64).max().unwrap_or(0);
        f8::check_mr14_data_end(mr_end).map_err(f8e)?;
        if T_TAIL + TAIL_SPAN as u64 > T_SCAL || (D_TIE as usize) < D_RC_SPAN {
            return Err("O_tail or companion regions overlap".into());
        }
        let max_eg = (0..N_CHUNKS).map(|k| pieces.iter().filter(|p| p.chunk == k).count()).max().unwrap_or(0);
        if D_CTIE + 4 > D_EG || D_EG + 4 * max_eg as u64 > D_FLTIE {
            return Err("companion tie masks overlap".into());
        }
        if D_FLTIE + 4 * N_FLOOR_BLK as u64 > D_SMALL as u64 || D_SMALL as u64 > D_FLOOR {
            return Err("companion FLOOR masks reach the FLOOR blocks".into());
        }
        let ties_end = T_TIE + 4 * N_CHUNKS as u64;
        let st_end = T_ST + ST_SLICE * N_CHUNKS as u64;
        if T_HELP + 2 > T_TIE || ties_end > T_CTIE || T_CTIE + 3 > T_ST || st_end > T_ST + OT_N as u64 {
            return Err("O_tail scalar, tie or s_T regions overlap".into());
        }
        let homes = f8::otail_mask_homes(T_EGTIE, T_FLTIE, T_ROOT).map_err(f8e)?;
        let want: Vec<u64> = (0..pieces.len() as u64).map(|u| T_EGTIE + 4 * u).chain((0..N_FLOOR_BLK as u64).map(|b| T_FLTIE + 4 * b)).collect();
        if homes != want || T_CTIE + 4 > T_EGTIE || T_ROOT + ROOT_SPAN > T_ST {
            return Err("O_tail bridge tie masks or heap roots misplaced".into());
        }
        if T_ST + OT_N as u64 > T_TOP || T_TOP + TOP_SPAN > T_OZ || T_SMALL_END > T_OFT || T_ST % OT_N as u64 != 0 {
            return Err("O_tail s_T column or check masks misplaced".into());
        }
        if T_FLOOR < T_END || T_FLOOR % FL_BLK != 0 {
            return Err("O_tail FLOOR mirror misplaced".into());
        }
        for kd in pb_kinds {
            let lay = &kd.st.layout;
            let end = lay.blocks.iter().chain(&lay.homes).max().copied().unwrap_or(0);
            if end < colk(kd.log, kd.cols.zc) || end + 64 > colk(kd.log, kd.cols.slot) {
                return Err(format!("ZC masks leave their column (kind {})", kd.id));
            }
        }
        Ok(())
    }

    /// The 8 public hyper words of `RECIPE_BITS` at AdamW step `step_t`
    /// (`1 ..= MAX_STEP_T`), recomputed in exact FP32 RNE.
    pub fn recipe_hyper(step_t: u32) -> Res<[u32; 8]> {
        if !(1..=MAX_STEP_T).contains(&step_t) {
            return Err(format!("step_t {step_t} off 1..={MAX_STEP_T}"));
        }
        let [lr, wd, b1, b2, eps] = RECIPE_BITS;
        let w = fp32_rne_ref::adam_hyper(step_t, lr, wd, b1, b2, eps).map_err(|e| format!("adam_hyper: {e:?}"))?.words();
        Ok(std::array::from_fn(|i| w[i]))
    }

    pub fn build_pub(step_t: u32, hyper: [u32; 8], scales: &[i32; f8::N_SCALES]) -> Res<Pub> {
        build_pub_m(step_t, hyper, scales, A17Mut::Off)
    }

    /// [`build_pub`] with the paired mutant `m` (controls only).
    pub fn build_pub_m(step_t: u32, hyper: [u32; 8], scales: &[i32; f8::N_SCALES], m: A17Mut) -> Res<Pub> {
        let want = recipe_hyper(step_t)?;
        if hyper != want {
            return Err(format!("hyper words {hyper:08x?} differ from the recipe at step_t {step_t}: {want:08x?}"));
        }
        let pubs = TvOptLeanPubs::from_device_words(&hyper).ok_or("hyper words")?;
        validate_pubs(&pubs).map_err(|e| format!("validate_pubs: {e}"))?;
        let kinds = [build_kind_m(&pubs, 0, m)?, build_kind_m(&pubs, 1, m)?, build_kind_m(&pubs, 2, m)?];
        let pieces = build_pieces()?;
        let lay = f8::Mr14Layout::nano().map_err(f8e)?;
        let fp: Vec<f8::F8Piece> = pieces
            .iter()
            .map(|p| f8::F8Piece { chunk: p.chunk, scat: p.scat, row: p.row, log: p.m, name: p.name.clone() })
            .collect();
        if fp != f8::col_eg_pieces() {
            return Err("pieces differ from the 0xF8 COL_EG pieces".into());
        }
        f8::check_col_eg_pieces(&lay, &fp).map_err(f8e)?;
        if pieces.iter().any(|p| p.scat && kinds[chunk_geo(p.chunk).kind].egs.is_none()) {
            return Err("a scatter piece on a chunk without CastInS".into());
        }
        let ours = (T_SCAL, T_EGTIE, T_FLTIE, T_ST, ORACLE_TAIL);
        if ours != (f8::OTAIL_T_SCAL, f8::OTAIL_EGTIE, f8::OTAIL_FLTIE, f8::OTAIL_T_ST, f8::ORACLE_TAIL) {
            return Err("O_tail offsets differ from the 0xF8 layout".into());
        }
        for k in 0..N_CHUNKS {
            f8::check_chunk_tie_offset(k, mr14_off(k)).map_err(f8e)?;
            let (g, f) = (chunk_geo(k), f8::chunk_geo(k).ok_or("f8 chunk")?);
            let same = (g.log, g.n_real as u64, g.n_train() as u64, g.tile_shift, g.top_bits, g.flat_off)
                == (f.log, f.n_real, f.n_train, f.tile_shift, f.top_bits, f.flat_off);
            if !same {
                return Err(format!("chunk {k} geometry differs from the 0xF8 chunk"));
            }
        }
        let pst = pub_st_of(scales)?;
        let geom_t = FtmGeom {
            oracle: ORACLE_TAIL,
            rb: T_TAIL + TAB_RB,
            rf: T_TAIL + TAB_RF,
            rc_oracle: ORACLE_TAIL,
            rc: T_TAIL + TAB_RC,
        };
        let kt = ftm_k(T_TAB);
        geom_t
            .check(ftm_frames(kt, D_TAB), (0, 2 + D_TAB as u64), Some(kt))
            .map_err(|r| format!("{}: {}", r.name, r.why))?;
        check_layout(&kinds, &pieces)?;
        let total: usize = (0..N_CHUNKS).map(|k| chunk_geo(k).n_real).sum();
        if total as u64 != N_PARAMS {
            return Err(format!("chunks hold {total} rows, owed {N_PARAMS}"));
        }
        for k in 1..N_CHUNKS {
            let (a, b) = (chunk_geo(k - 1), chunk_geo(k));
            if a.flat_off + a.rows() as u64 != b.flat_off || chunk_of_flat(b.flat_off) != (k, 0) {
                return Err(format!("chunk {k} not contiguous in the flat order"));
            }
        }
        let ot = build_ot(&pubs, &pst, f8::st_tile_map(&lay).map_err(f8e)?, m)?;
        Ok(Pub { hyper, step_t, kinds, ot, geom_t, tab: tab_pub()?, pieces, pst, lay_digest: lay.digest, a17_mut: m })
    }

    pub fn lookups(pb: &Pub) -> u64 {
        let chunks: u64 = (0..N_CHUNKS)
            .map(|k| {
                let g = chunk_geo(k);
                (pb.kinds[g.kind].nlook as u64) << g.log
            })
            .sum();
        chunks + ((OT_LOOK as u64) << OT_K)
    }

    fn stmt_bytes(pb: &Pub, flags: u64) -> Vec<u8> {
        let mut v = Vec::new();
        let mut put = |x: u64| v.extend_from_slice(&x.to_le_bytes());
        pb.hyper.iter().for_each(|&w| put(u64::from(w)));
        put(u64::from(pb.step_t));
        for x in [K, K_EMB, N_EMB_CHUNKS, N_CHUNKS, N_PARAMS as usize, N_TENSORS, N_TILES_ALL, T_TAB, D_TAB] {
            put(x as u64);
        }
        put(flags);
        for kd in &pb.kinds {
            for x in [kd.id, kd.log as usize, kd.nf, kd.nlook, kd.ngates, kd.top_bits as usize, kd.form.n_cells()] {
                put(x as u64);
            }
            let c = kd.cols;
            for x in [c.bridge, c.scalar, c.zc, c.slot, c.a17, kd.tree, kd.sq, kd.eg, kd.egs.unwrap_or(0)] {
                put(x as u64);
            }
            for h in kd.a17.cells.iter().chain([&kd.a17.amax]) {
                put(u64::from(h.oracle));
                put(h.offset);
            }
            for x in [kd.dm.0, kd.dm.1] {
                put(x);
            }
            let g = &kd.geom_c;
            for x in [u64::from(g.oracle), g.rb, g.rf, u64::from(g.rc_oracle), g.rc] {
                put(x);
            }
        }
        for g in [&pb.geom_t, &pb.ot.geom] {
            for x in [u64::from(g.oracle), g.rb, g.rf, u64::from(g.rc_oracle), g.rc] {
                put(x);
            }
        }
        for x in [pb.ot.nf, OT_LOOK, pb.ot.ngates, OT_K, pb.ot.n_src, TOP_ADDS, pb.ot.top.len()] {
            put(x as u64);
        }
        for x in [a17::A17_OT_BASE, a17::A17_AMAX_SLICE, SCALAR_SPAN as u64, pb.ot.a17.live_gates().len() as u64] {
            put(x);
        }
        for &a in &pb.ot.a17_atoms {
            put(a as u64);
        }
        for x in [u64::from(CLIP_BITS[0]), u64::from(CLIP_BITS[1]), T_TOP, TOP_SPAN] {
            put(x);
        }
        for k in 0..N_CHUNKS {
            let c = chunk_geo(k);
            for x in [c.kind as u64, u64::from(c.log), c.n_real as u64, c.flat_off, u64::from(c.tile_shift), u64::from(c.top_bits)] {
                put(x);
            }
        }
        for x in [LOG_N, LOG_M, D_LOG_N, D_LOG_M, E_LOG_N, E_LOG_M, BR_LOG_N, BR_LOG_M, E_ELL, FL_LOG] {
            put(u64::from(x));
        }
        for x in [OR_W, OR_M, OR_V, T_TAIL, T_SCAL, T_HELP, T_TIE, T_CTIE, T_EGTIE, T_FLTIE, T_ROOT, T_ST, T_OZ, T_OFT] {
            put(x);
        }
        for x in [T_END, T_FLOOR, D_TIE, D_CTIE, D_EG, D_FLTIE, D_FLOOR, GAIN_ROW0, N_GAIN_VEC as u64, GAIN_REAL as u64] {
            put(x);
        }
        for k in 0..N_CHUNKS {
            put(mr14_off(k));
        }
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k);
            put(br14_off(&g, false));
            put(if g.kind == 2 { br14_off(&g, true) } else { u64::MAX });
        }
        put(pb.pieces.len() as u64);
        for p in &pb.pieces {
            for x in [p.chunk as u64, u64::from(p.scat), p.row, u64::from(p.m), word_i(p.cst)] {
                put(x);
            }
            put(p.terms.len() as u64);
            for t in &p.terms {
                for x in [t.blk as u64, t.slot, u64::from(t.lo), u64::from(t.hi)] {
                    put(x);
                }
            }
        }
        for &s in &pb.pst.scales {
            put(word_i(i64::from(s)));
        }
        for &s in &pb.pst.column {
            put(word_i(s));
        }
        put(RG_R0);
        put(RG_TOFF);
        if binds_br14_floors(flags) {
            put(gradient_bridge::FLOOR_BR14_BASE);
            put(u64::from(gradient_bridge::FLOOR_BLOCK_LOG));
            put(gradient_bridge::FLOOR_BLOCKS as u64);
        }
        v.extend_from_slice(&pb.lay_digest);
        v
    }

    pub fn chain(pb: &Pub, flags: u64) -> Blake3Chain {
        let mut pd = [0u8; 32];
        pd[..9].copy_from_slice(proof_magic(flags));
        pd[9] = K as u8;
        pd[10] = N_CHUNKS as u8;
        pd[11] = LOG_N as u8;
        pd[12] = E_LOG_N as u8;
        pd[13] = K_EMB as u8;
        let mut ch = Blake3Chain::new(b"tv/opt19", MODE_H1K3E, FIELD_GF3, &pd);
        ch.absorb(STMT, &stmt_bytes(pb, flags));
        ch
    }

    // ---- Challenges after every root

    pub struct RgCh {
        pub gamma: E,
        pub beta: [E; 3],
        pub mu: E,
    }

    pub fn squeeze_rg(ch: &mut Blake3Chain) -> RgCh {
        let gamma = E::challenge(ch, RG_GAMMA);
        let beta = [E::challenge(ch, RG_BETA), E::challenge(ch, RG_BETA), E::challenge(ch, RG_BETA)];
        let mu = E::challenge(ch, RG_MU);
        RgCh { gamma, beta, mu }
    }

    /// The tie point and weights: 7 bridges, c, c_e, c_f, the s_T slice, the
    /// 3 heap root cells, the A17 amax slice, BR_G and BR_G_SCAT; then the
    /// heap copy point and its 3 cell weights; then per chunk the A17
    /// `sum sel = 1` claim.
    pub struct TieCh {
        pub rho: Vec<E>,
        pub gamma: [E; 17],
        pub lam: E,
        pub lamc: E,
        pub rho_cp: Vec<E>,
        pub gcp: [E; 3],
        pub sel: Vec<LinClaim<E>>,
    }

    /// The weight of the A17 amax term in both ties.
    pub const G_AMAX: usize = 14;
    /// The weights of the BR_G and BR_G_SCAT terms (BR14 B3 region) in both ties.
    pub const G_BR_G: usize = 15;
    pub const G_BR_G_SCAT: usize = 16;

    pub fn squeeze_tie(ch: &mut Blake3Chain) -> Res<TieCh> {
        let rho: Vec<E> = (0..K).map(|_| E::challenge(&mut *ch, TIE_RHO)).collect();
        let gamma: [E; 17] = std::array::from_fn(|_| E::challenge(&mut *ch, TIE_GAMMA));
        let lam = E::challenge(&mut *ch, TIE_LAM);
        let lamc = E::challenge(&mut *ch, TIE_LAMC);
        let rho_cp: Vec<E> = (0..K - 1).map(|_| E::challenge(&mut *ch, CP_RHO)).collect();
        let gcp: [E; 3] = std::array::from_fn(|_| E::challenge(&mut *ch, CP_GAMMA));
        if gamma.iter().chain([&lam, &lamc]).chain(&gcp).any(|x| x.is_zero()) {
            return Err("a tie weight is 0".into());
        }
        if [K - 1, K_EMB - 1].iter().any(|&n| eq_at(&rho_cp[..n], 0).is_zero()) {
            return Err("the heap copy point gives eq(rho, 0) = 0".into());
        }
        let mut sel = Vec::with_capacity(N_CHUNKS);
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k);
            let rho_t: Vec<E> = (0..g.top_bits).map(|_| E::challenge(&mut *ch, A17_RHO)).collect();
            sel.push(a17::a17_sel_sum_claim(&a17_homes(&g), g.log as usize, g.top_bits, &rho_t)?);
        }
        Ok(TieCh { rho, gamma, lam, lamc, rho_cp, gcp, sel })
    }

    /// The B.3 bridge points and mask weights: COL_EG pieces (19 coordinates,
    /// a piece of 2^m rows uses the first m) and FLOOR blocks (13).
    pub struct BridgeCh {
        pub rho_eg: Vec<E>,
        pub lam_eg: E,
        pub rho_fl: Vec<E>,
        pub lam_fl: E,
    }

    pub fn squeeze_bridge(ch: &mut Blake3Chain) -> Res<BridgeCh> {
        let rho_eg: Vec<E> = (0..K).map(|_| E::challenge(&mut *ch, EG_RHO)).collect();
        let lam_eg = E::challenge(&mut *ch, EG_LAM);
        let rho_fl: Vec<E> = (0..FL_LOG).map(|_| E::challenge(&mut *ch, FL_RHO)).collect();
        let lam_fl = E::challenge(&mut *ch, FL_LAM);
        if [lam_eg, lam_fl].iter().any(|x| x.is_zero()) {
            return Err("a bridge mask weight is 0".into());
        }
        Ok(BridgeCh { rho_eg, lam_eg, rho_fl, lam_fl })
    }

    /// The public O_end claims, drawn after the end mask root: the A17
    /// tensor sum, the embedding tie and the PubST claim.
    pub struct EndCh {
        pub a17: LinClaim<E>,
        pub emb: LinClaim<E>,
        pub st: LinClaim<E>,
    }

    /// The A17 tensor-sum claim at the 57 tensor weights `omega` (all > 0).
    pub fn a17_sum_claim(pb: &Pub, omega: &[E]) -> Res<LinClaim<E>> {
        a17::a17_tensor_sum_claim(&pb.ot.tile_map, omega)
    }

    pub fn squeeze_end(ch: &mut Blake3Chain, pb: &Pub) -> Res<EndCh> {
        let omega: Vec<E> = (0..f8::N_SCALES).map(|_| E::challenge(&mut *ch, A17_OMEGA)).collect();
        let a17 = a17_sum_claim(pb, &omega)?;
        let rho_st = f8::draw_rho_st(&mut *ch);
        let emb_pt: Vec<E> = (0..f8::EMB_LOG).map(|_| E::challenge(&mut *ch, EMB_RHO)).collect();
        let emb_coef = E::challenge(&mut *ch, EMB_COEF);
        let ve: Vec<VerE> = emb_pt.iter().map(|&x| ver_e(x)).collect();
        let emb = f8::emb_unemb_tie_claim(&ve, ver_e(emb_coef)).map_err(f8e)?;
        f8::check_emb_tie_claim(&emb).map_err(f8e)?;
        let st = f8::pub_st_lin_claim(&pb.pst, &rho_st, T_ST).map_err(f8e)?;
        Ok(EndCh { a17, emb: from_ver_claim(&emb)?, st: from_ver_claim(&st)? })
    }

    /// The 7 tied bridges in weight order.
    pub const TIE_BRIDGES: [usize; 7] = [BR_W, BR_M, BR_V, BR_W_NEXT, BR_M_NEXT, BR_V_NEXT, BR_W8_FIELD];
    pub const TIE_SCALARS: [usize; 3] = [SC_C, SC_CE, SC_CF];

    pub fn st_point(tc: &TieCh, g: &ChunkGeo) -> Vec<E> {
        tc.rho[(g.log - g.top_bits) as usize..g.log as usize].to_vec()
    }

    /// `lam (r0 + r1 X + r2 X^2)` on 3 cells from `at`.
    pub fn mask3(oracle: u32, at: u64, lam: E) -> Vec<LinTerm<E>> {
        let x = E::basis(1);
        [E::one(), x, x * x]
            .iter()
            .enumerate()
            .map(|(t, &xp)| LinTerm { oracle, offset: at + t as u64, log_size: 0, point: Vec::new(), coef: lam * xp })
            .collect()
    }

    fn term(oracle: u32, offset: u64, log_size: u32, point: Vec<E>, coef: E) -> LinTerm<E> {
        LinTerm { oracle, offset, log_size, point, coef }
    }

    /// Tree cells: left and right child, node (e, f, h); the Sq output.
    pub const TREE_L: usize = 0;
    pub const TREE_R: usize = 3;
    pub const TREE_OUT: usize = 30;
    pub const SQ_OUT: usize = 16;

    /// The heap root (node 1) cell `c` of a chunk.
    pub fn root_cell(kd: &Kind, g: &ChunkGeo, c: usize) -> u64 {
        g.col(kd.tree + TREE_OUT + c) + 1
    }

    /// O_tail cell `c` of the root of chunk k.
    pub fn root_slot(k: usize, c: usize) -> u64 {
        T_ROOT + 4 * k as u64 + c as u64
    }

    /// The O_tail amax slice of chunk k (the A17 amax column, s_T order).
    pub fn amax_slot(k: usize) -> u64 {
        a17::a17_ot_col(a17::OTC_AMAX) + ST_SLICE * k as u64
    }

    /// Chunk side: bridges, scalars, s_T and the heap root of C_k plus the
    /// mask R_k on D_k.
    pub fn tie_chunk(kd: &Kind, tc: &TieCh, g: &ChunkGeo, v: E) -> LinClaim<E> {
        let mut terms = Vec::with_capacity(17);
        let rho = &tc.rho[..g.log as usize];
        let cl = g.cols();
        for (j, &b) in TIE_BRIDGES.iter().enumerate() {
            terms.push(term(ORACLE_MODEL, g.col(cl.bridge + b), g.log, rho.to_vec(), tc.gamma[j]));
        }
        for (j, &s) in TIE_SCALARS.iter().enumerate() {
            terms.push(term(ORACLE_MODEL, g.col(cl.scalar) + s as u64, 0, Vec::new(), tc.gamma[7 + j]));
        }
        terms.push(term(ORACLE_MODEL, g.col(cl.scalar) + ST_SLICE, g.top_bits, st_point(tc, g), tc.gamma[10]));
        for c in 0..3 {
            terms.push(term(ORACLE_MODEL, root_cell(kd, g, c), 0, Vec::new(), tc.gamma[11 + c]));
        }
        terms.push(term(ORACLE_MODEL, kd.a17.amax.offset, g.top_bits, st_point(tc, g), tc.gamma[G_AMAX]));
        terms.push(term(ORACLE_MODEL, g.col(cl.bridge + og::BR_G), g.log, rho.to_vec(), tc.gamma[G_BR_G]));
        if g.kind == 2 {
            terms.push(term(ORACLE_MODEL, g.col(cl.bridge + BR_G_SCAT), g.log, rho.to_vec(), tc.gamma[G_BR_G_SCAT]));
        }
        terms.extend(mask3(ORACLE_BOUNDARY, D_TIE, tc.lam));
        LinClaim { terms, value: v }.canonical()
    }

    /// End side of chunk k: OR14_in, OR14_out, MR14 and BR14 slices and
    /// O_tail cells.
    pub fn tie_end(tc: &TieCh, g: &ChunkGeo, v: E) -> LinClaim<E> {
        let at = g.flat_off;
        let r = || tc.rho[..g.log as usize].to_vec();
        let kk = g.log;
        let mut terms = vec![
            term(ORACLE_OPT_IN, OR_W + at, kk, r(), tc.gamma[0]),
            term(ORACLE_OPT_IN, OR_M + at, kk, r(), tc.gamma[1]),
            term(ORACLE_OPT_IN, OR_V + at, kk, r(), tc.gamma[2]),
            term(ORACLE_OPT_OUT, OR_W + at, kk, r(), tc.gamma[3]),
            term(ORACLE_OPT_OUT, OR_M + at, kk, r(), tc.gamma[4]),
            term(ORACLE_OPT_OUT, OR_V + at, kk, r(), tc.gamma[5]),
            term(ORACLE_MODEL, mr14_off(g.idx), kk, r(), tc.gamma[6]),
        ];
        for j in 0..3 {
            terms.push(term(ORACLE_TAIL, T_SCAL + j as u64, 0, Vec::new(), tc.gamma[7 + j]));
        }
        let st_at = T_ST + ST_SLICE * g.idx as u64;
        terms.push(term(ORACLE_TAIL, st_at, g.top_bits, st_point(tc, g), tc.gamma[10]));
        for c in 0..3 {
            terms.push(term(ORACLE_TAIL, root_slot(g.idx, c), 0, Vec::new(), tc.gamma[11 + c]));
        }
        terms.push(term(ORACLE_TAIL, amax_slot(g.idx), g.top_bits, st_point(tc, g), tc.gamma[G_AMAX]));
        terms.push(term(ORACLE_BOUNDARY, br14_off(g, false), kk, r(), tc.gamma[G_BR_G]));
        if g.kind == 2 {
            terms.push(term(ORACLE_BOUNDARY, br14_off(g, true), kk, r(), tc.gamma[G_BR_G_SCAT]));
        }
        terms.extend(mask3(ORACLE_TAIL, T_TIE + 4 * g.idx as u64, tc.lam));
        LinClaim { terms, value: v }.canonical()
    }

    /// The 4 zero-valued A10 heap copy ties of 1 chunk: row x has kids 2x
    /// and 2x + 1, node n + i is the leaf square of row i, `Tree_r(0) = 0`.
    pub fn copy_claims(kd: &Kind, g: &ChunkGeo, tc: &TieCh) -> Vec<LinClaim<E>> {
        let r = &tc.rho_cp[..g.log as usize - 1];
        let (z, o) = (E::zero(), E::one());
        let hi = |b: E| r.iter().copied().chain([b]).collect::<Vec<E>>();
        let lo = |b: E| [b].into_iter().chain(r.iter().copied()).collect::<Vec<E>>();
        let side = |at: usize, p: &[E], s: E| -> Vec<LinTerm<E>> {
            (0..3).map(|c| term(ORACLE_MODEL, g.col(at + c), g.log, p.to_vec(), s * tc.gcp[c])).collect()
        };
        let (l, rr, nd, sq) = (kd.tree + TREE_L, kd.tree + TREE_R, kd.tree + TREE_OUT, kd.sq + SQ_OUT);
        let claim = |mut a: Vec<LinTerm<E>>, b: Vec<LinTerm<E>>| {
            a.extend(b);
            LinClaim { terms: a, value: E::zero() }.canonical()
        };
        let e0 = eq_at(r, 0);
        let root: Vec<LinTerm<E>> =
            (0..3).map(|c| term(ORACLE_MODEL, root_cell(kd, g, c), 0, Vec::new(), e0 * tc.gcp[c])).collect();
        let mut d = side(nd, &lo(o), -o);
        d.extend(root);
        vec![
            claim(side(l, &hi(o), o), side(sq, &lo(z), -o)),
            claim(side(rr, &hi(o), o), side(sq, &lo(o), -o)),
            claim(side(l, &hi(z), o), side(nd, &lo(z), -o)),
            claim(side(rr, &hi(z), o), d),
        ]
    }

    // ---- The B.3 cast-exponent bridge (spec 2.4, 2.5)

    /// FLOOR_L_l slots (offset in the block, log size); spec 2.5A layout.
    pub const LA_GA: u64 = 0;
    pub const LA_GB: u64 = 1024;
    pub const LB_HOP: u64 = 2048;
    pub const LA_GQP: u64 = 3072;
    pub const LA_GATTN: u64 = 3328;
    pub const LA_GOUT: u64 = 3584;
    pub const LA_GN1: u64 = 3840;
    pub const LA_GNMLP: u64 = 4096;
    pub const LB_N1: u64 = 4352;
    pub const LB_AVN: u64 = 4608;
    pub const LB_NORMED: u64 = 4864;
    pub const LB_N1PRE: u64 = 5120;
    pub const LB_NMPRE: u64 = 5376;
    pub const LG_SM_ATT: u64 = 5632;
    pub const LG_EC_ATT: u64 = 5888;
    pub const LG_SM_MLP: u64 = 6144;
    pub const LG_EC_MLP: u64 = 6400;
    pub const LA_GKP: u64 = 6656;
    pub const LA_GV: u64 = 6720;
    pub const L_USED: u64 = 6784;
    /// FLOOR_HEAD slots.
    pub const HA_DL: u64 = 0;
    pub const HB_NF: u64 = 4096;
    pub const HA_X0: u64 = 4352;
    pub const HA_GNF: u64 = 4608;
    pub const HB_NFPRE: u64 = 4864;
    pub const HG_SM: u64 = 5120;
    pub const HG_EC: u64 = 5376;
    pub const H_USED: u64 = 5632;

    /// The integer slots of a block (offset, log size): the floor slots that
    /// the prover fills with exponents, not the gain pair slots.
    pub fn floor_slots(blk: usize) -> Vec<(u64, u32)> {
        if blk == HEAD_BLK {
            vec![(HA_DL, 12), (HB_NF, 8), (HA_X0, 8), (HA_GNF, 8), (HB_NFPRE, 8)]
        } else {
            vec![
                (LA_GA, 10),
                (LA_GB, 10),
                (LB_HOP, 10),
                (LA_GQP, 8),
                (LA_GATTN, 8),
                (LA_GOUT, 8),
                (LA_GN1, 8),
                (LA_GNMLP, 8),
                (LB_N1, 8),
                (LB_AVN, 8),
                (LB_NORMED, 8),
                (LB_N1PRE, 8),
                (LB_NMPRE, 8),
                (LA_GKP, 6),
                (LA_GV, 6),
            ]
        }
    }

    /// 1 floor vector of a piece: block `blk`, cells from `slot`, indexed by
    /// bits `lo..hi` of the piece row.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Term {
        pub blk: usize,
        pub slot: u64,
        pub lo: u32,
        pub hi: u32,
    }

    /// 1 COL_EG piece: rows [row, row + 2^m) of chunk `chunk` hold in their
    /// CastIn e_G cell (CastInS on the scatter leg) `sum_t floor_t[bits
    /// lo_t..hi_t] + cst` (row-major [out, in]).
    #[derive(Clone, Debug)]
    pub struct Piece {
        pub chunk: usize,
        pub scat: bool,
        pub row: u64,
        pub m: u32,
        pub terms: Vec<Term>,
        pub cst: i64,
        pub name: String,
    }

    fn tm(blk: usize, slot: u64, lo: u32, hi: u32) -> Term {
        Term { blk, slot, lo, hi }
    }

    /// The e_G cell of a piece's leg (`build_pub` checks the scatter cell).
    pub fn eg_col(kd: &Kind, scat: bool) -> usize {
        match (scat, kd.egs) {
            (true, Some(c)) => c,
            _ => kd.eg,
        }
    }

    /// The 88 pieces in chunk order, in the ORACLE_MODEL word order: embedding
    /// (d x V); gate, up [d, ff]; down [ff, d]; wq [4, d, dh]; wo [4, dh, d];
    /// wk, wv [d, dh].
    pub fn build_pieces() -> Res<Vec<Piece>> {
        let mut out = Vec::with_capacity(N_PIECES);
        let h = HEAD_BLK;
        // Embedding (d x V): row x of chunk q is dim 64 q + (x >> 12), v = x & 4095.
        for q in 0..N_EMB_CHUNKS {
            let du = vec![tm(h, HA_DL, 0, 12), tm(h, HB_NF + 64 * q as u64, 12, 18)];
            out.push(Piece { chunk: q, scat: false, row: 0, m: 18, terms: du, cst: -18, name: format!("emb{q}_du") });
            let sc = vec![tm(h, HA_X0 + 64 * q as u64, 12, 18)];
            out.push(Piece { chunk: q, scat: true, row: 0, m: 18, terms: sc, cst: -9, name: format!("emb{q}_scat") });
        }
        for t in 0..24usize {
            let l = t / 3;
            let (terms, nm) = match t % 3 {
                0 => (vec![tm(l, LA_GA, 0, 10), tm(l, LB_NORMED, 10, 18)], "gate"),
                1 => (vec![tm(l, LA_GB, 0, 10), tm(l, LB_NORMED, 10, 18)], "up"),
                _ => (vec![tm(l, LA_GOUT, 0, 8), tm(l, LB_HOP, 8, 18)], "down"),
            };
            let (chunk, row) = (4 + t / 2, ((t % 2) as u64) << 18);
            out.push(Piece { chunk, scat: false, row, m: 18, terms, cst: -18, name: format!("{nm}{l}") });
        }
        for t in 0..16usize {
            let l = t / 2;
            let (chunk, row) = (16 + t / 8, ((t % 8) as u64) << 16);
            if t % 2 == 0 {
                // wq head hd: gqp floor index 64 hd + dh, not contiguous in the row bits.
                for hd in 0..4u64 {
                    let terms = vec![tm(l, LA_GQP + 64 * hd, 0, 6), tm(l, LB_N1, 6, 14)];
                    let row = row + (hd << 14);
                    out.push(Piece { chunk, scat: false, row, m: 14, terms, cst: -18, name: format!("wq{l}h{hd}") });
                }
            } else {
                let terms = vec![tm(l, LA_GATTN, 0, 8), tm(l, LB_AVN, 8, 16)];
                out.push(Piece { chunk, scat: false, row, m: 16, terms, cst: -18, name: format!("wo{l}") });
            }
        }
        for t in 0..16usize {
            let l = t / 2;
            let (terms, nm) = if t % 2 == 0 {
                (vec![tm(l, LA_GKP, 0, 6), tm(l, LB_N1, 6, 14)], "wk")
            } else {
                (vec![tm(l, LA_GV, 0, 6), tm(l, LB_N1, 6, 14)], "wv")
            };
            let row = (t as u64) << 14;
            out.push(Piece { chunk: GAIN_CHUNK, scat: false, row, m: 14, terms, cst: -18, name: format!("{nm}{l}") });
        }
        check_pieces(&out)?;
        Ok(out)
    }

    /// Pieces aligned, inside their chunk's trainable rows, apart, and each
    /// term inside 1 slot.
    fn check_pieces(ps: &[Piece]) -> Res<()> {
        if ps.len() != N_PIECES {
            return Err(format!("{} COL_EG pieces, owed {N_PIECES}", ps.len()));
        }
        for (i, p) in ps.iter().enumerate() {
            let g = chunk_geo(p.chunk);
            if (p.scat && p.chunk >= N_EMB_CHUNKS) || p.row % (1u64 << p.m) != 0 || p.row + (1u64 << p.m) > g.n_train() as u64 {
                return Err(format!("piece {i} ({}) outside its chunk", p.name));
            }
            if ps[..i].iter().any(|q| q.chunk == p.chunk && q.scat == p.scat && q.row < p.row + (1 << p.m) && p.row < q.row + (1 << q.m)) {
                return Err(format!("piece {i} ({}) overlaps", p.name));
            }
            for t in &p.terms {
                let w = t.hi.checked_sub(t.lo).filter(|_| t.hi <= p.m).ok_or(format!("piece {i}: bad bits"))?;
                let used = if t.blk == HEAD_BLK { H_USED } else { L_USED };
                if t.blk >= N_FLOOR_BLK || t.slot % (1u64 << w) != 0 || t.slot + (1u64 << w) > used {
                    return Err(format!("piece {i} ({}): term past its block", p.name));
                }
            }
        }
        Ok(())
    }

    pub fn floor_at(blk: usize, slot: u64) -> u64 {
        T_FLOOR + FL_BLK * blk as u64 + slot
    }

    /// The bridge values chunk `k` puts on the wire: its pieces, then on
    /// chunk 18 the 9 FLOOR ties.
    pub fn n_bridge_vals(pb: &Pub, k: usize) -> usize {
        let p = pb.pieces.iter().filter(|p| p.chunk == k).count();
        p + if k == GAIN_CHUNK { N_FLOOR_BLK } else { 0 }
    }

    /// Chunk-side bridge claims of chunk k, in wire order.
    pub fn bridge_chunk(pb: &Pub, bc: &BridgeCh, k: usize, bv: &[E]) -> Vec<LinClaim<E>> {
        let g = chunk_geo(k);
        let kd = &pb.kinds[g.kind];
        let mut out = Vec::with_capacity(bv.len());
        for (j, p) in pb.pieces.iter().filter(|p| p.chunk == k).enumerate() {
            let at = g.col(eg_col(kd, p.scat)) + p.row;
            let mut terms = vec![term(ORACLE_MODEL, at, p.m, bc.rho_eg[..p.m as usize].to_vec(), E::one())];
            terms.extend(mask3(ORACLE_BOUNDARY, D_EG + 4 * j as u64, bc.lam_eg));
            out.push(LinClaim { terms, value: bv[out.len()] }.canonical());
        }
        if k == GAIN_CHUNK {
            for b in 0..N_FLOOR_BLK {
                let mut fl = vec![term(ORACLE_BOUNDARY, D_FLOOR + FL_BLK * b as u64, FL_LOG, bc.rho_fl.clone(), E::one())];
                fl.extend(mask3(ORACLE_BOUNDARY, D_FLTIE + 4 * b as u64, bc.lam_fl));
                out.push(LinClaim { terms: fl, value: bv[out.len()] }.canonical());
            }
        }
        out
    }

    /// `eq(z, v)` over the bits of `v`.
    pub fn eq_at(z: &[E], v: usize) -> E {
        z.iter().enumerate().fold(E::one(), |a, (i, &zi)| a * if (v >> i) & 1 == 1 { zi } else { E::one() - zi })
    }

    /// O_tail-side bridge claims, in the order of `bridge_chunk` over chunks;
    /// the mask homes are `f8::otail_mask_homes(T_EGTIE, T_FLTIE, T_ROOT)`.
    pub fn bridge_end(pb: &Pub, bc: &BridgeCh, bvals: &[Vec<E>]) -> Vec<LinClaim<E>> {
        let mut out = Vec::with_capacity(N_PIECES + N_FLOOR_BLK);
        let mut u = 0u64;
        for (k, bv) in bvals.iter().enumerate() {
            for (j, p) in pb.pieces.iter().filter(|p| p.chunk == k).enumerate() {
                let mut terms: Vec<LinTerm<E>> = p
                    .terms
                    .iter()
                    .map(|t| {
                        let pt = bc.rho_eg[t.lo as usize..t.hi as usize].to_vec();
                        term(ORACLE_TAIL, floor_at(t.blk, t.slot), t.hi - t.lo, pt, E::one())
                    })
                    .collect();
                terms.extend(mask3(ORACLE_TAIL, T_EGTIE + 4 * u, bc.lam_eg));
                out.push(LinClaim { terms, value: bv[j] - fe_i(p.cst) }.canonical());
                u += 1;
            }
            if k == GAIN_CHUNK {
                let np = pb.pieces.iter().filter(|p| p.chunk == k).count();
                for b in 0..N_FLOOR_BLK {
                    let mut fl = vec![term(ORACLE_TAIL, floor_at(b, 0), FL_LOG, bc.rho_fl.clone(), E::one())];
                    fl.extend(mask3(ORACLE_TAIL, T_FLTIE + 4 * b as u64, bc.lam_fl));
                    out.push(LinClaim { terms: fl, value: bv[np + b] }.canonical());
                }
            }
        }
        out
    }

    /// `sum c` of the chunk stack (R-C on D_k) plus `lamc R^c_k`.
    pub fn ctie_chunk(kd: &Kind, tc: &TieCh, v: E) -> LinClaim<E> {
        let mut terms = ftm_c_sum_terms(&kd.geom_c, kd.nlook);
        terms.extend(mask3(ORACLE_BOUNDARY, D_CTIE, tc.lamc));
        LinClaim { terms, value: v }.canonical()
    }

    /// `sum c` of the table stack minus that of the O_tail-check stack (both
    /// R-C on O_tail) plus `lamc sum_k R^c_k`.
    pub fn ctie_end(pb: &Pub, tc: &TieCh, v: E) -> LinClaim<E> {
        let mut terms = ftm_c_sum_terms(&pb.geom_t, T_TAB);
        terms.extend(ftm_c_sum_terms(&pb.ot.geom, OT_LOOK).into_iter().map(|t| LinTerm { coef: -t.coef, ..t }));
        terms.extend(mask3(ORACLE_TAIL, T_CTIE, tc.lamc));
        LinClaim { terms, value: v }.canonical()
    }

    // ---- Leaves (verifier and prover)

    /// `sum_(x in [lo, hi)) eq(z, x)`, bit `i` of `x` against `z[i]`.
    pub fn interval_mle(lo: u64, hi: u64, z: &[E]) -> E {
        let n = z.len();
        let (mut acc, mut a) = (E::zero(), lo);
        while a < hi {
            let mut b = if a == 0 { n } else { (a.trailing_zeros() as usize).min(n) };
            while a + (1u64 << b) > hi {
                b -= 1;
            }
            acc += (b..n).fold(E::one(), |e, i| e * if (a >> i) & 1 == 1 { z[i] } else { E::one() - z[i] });
            a += 1u64 << b;
        }
        acc
    }

    /// Leaf `l` at `z`: `p = 1` public, `q = gamma - fold` private; `dm` is
    /// the decay mask's MLE at `z`.
    fn leaf_of(l: &RgLookupSpec, atoms: &[AtomSpec], rg: &RgCh, dm: E, z: &[E]) -> FtmLeaf {
        let w = [E::one(), rg.beta[0], rg.beta[1], rg.beta[2]];
        let mut cst = rg.gamma - rg.mu * fe(l.kind.table_tag());
        let mut terms = Vec::new();
        for (h, f) in std::iter::once(&l.key).chain(l.vals.iter()).enumerate() {
            cst -= w[h] * (lift(f.const_offset) + lift(f.dmask_coef) * dm);
            for &(a, c) in &f.terms {
                let s = atoms[a as usize];
                terms.push(LinTerm {
                    oracle: s.oracle,
                    offset: s.offset,
                    log_size: s.log_size,
                    point: s.point_of(z),
                    coef: -(w[h] * lift(c)),
                });
            }
        }
        FtmLeaf { public: Public::Num(E::one()), private_const: cst, private_terms: terms }
    }

    /// Chunk tree `t` at `z`.
    pub fn chunk_leaf(kd: &Kind, rg: &RgCh, t: usize, z: &[E]) -> FtmLeaf {
        leaf_of(&kd.circ.lookups[t], &kd.circ.atoms, rg, interval_mle(kd.dm.0, kd.dm.1, z), z)
    }

    /// O_tail-check tree `t` at `z` (no decay mask).
    pub fn otail_leaf(ot: &OtK, rg: &RgCh, t: usize, z: &[E]) -> FtmLeaf {
        leaf_of(&ot.checks.lookups[t], &ot.checks.atoms, rg, E::zero(), z)
    }

    /// The 25-variable MLE of the folded table entries at `zz`.
    fn table_fold_mle(tp: &TabPub, rg: &RgCh, zz: &[E]) -> E {
        let one = E::one();
        let mut s = vec![E::zero(); 26];
        for i in 0..25 {
            s[i + 1] = s[i] + fe(1u64 << i) * zz[i];
        }
        let bit = |e: u64, i: usize| if (e >> i) & 1 == 1 { zz[i] } else { one - zz[i] };
        let r0 = one - zz[24];
        let mut f = r0 * (s[24] + fe(24) * rg.mu);
        let mut inside = r0;
        for &(b, base) in &tp.blocks {
            let m = (b..25).fold(one, |a, i| a * bit(base, i));
            f += m * (s[b] + fe(b as u64) * rg.mu);
            inside += m;
        }
        for &(e, cols, tag) in &tp.tuples {
            let q = (0..25).fold(one, |a, i| a * bit(e, i));
            let v = fe(cols[0]) + rg.beta[0] * fe(cols[1]) + rg.beta[1] * fe(cols[2]) + rg.beta[2] * fe(cols[3])
                + fe(tag) * rg.mu;
            f += q * v;
            inside += q;
        }
        f + fe(24) * rg.mu * (one - inside)
    }

    /// Table tree `t` at `z`: `q = gamma - fold` public, `p = mult` on O_tail.
    pub fn table_leaf(tp: &TabPub, rg: &RgCh, t: usize, z: &[E]) -> FtmLeaf {
        let mut zz = z.to_vec();
        zz.extend((0..2).map(|i| if (t >> i) & 1 == 1 { E::one() } else { E::zero() }));
        let q = rg.gamma - table_fold_mle(tp, rg, &zz);
        let term = LinTerm {
            oracle: ORACLE_TAIL,
            offset: (t as u64) << D_TAB,
            log_size: D_TAB as u32,
            point: z.to_vec(),
            coef: E::one(),
        };
        FtmLeaf { public: Public::Den(q), private_const: E::zero(), private_terms: vec![term] }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn chunk_claims(
        pb: &Pub,
        g: &ChunkGeo,
        tc: &TieCh,
        bc: &BridgeCh,
        zo: &ZcOut,
        oc: &FtmStackOut,
        v: E,
        vc: E,
        bv: &[E],
    ) -> Vec<LinClaim<E>> {
        let kd = &pb.kinds[g.kind];
        let mut out = Vec::with_capacity(7 + zo.atom_claims.len() + oc.claims.len() + bv.len());
        out.push(zo.sigma_claim.clone());
        out.extend(zo.atom_claims.iter().cloned());
        out.extend(oc.claims.iter().cloned());
        out.push(tie_chunk(kd, tc, g, v));
        out.push(ctie_chunk(kd, tc, vc));
        out.extend(bridge_chunk(pb, bc, g.idx, bv));
        out.extend(copy_claims(kd, g, tc));
        if pb.a17_mut != A17Mut::NoSelSum {
            out.push(tc.sel[g.idx].clone());
        }
        out
    }

    /// The public O_end claims after the ties: A17 tensor sum, the
    /// embedding tie, PubST.
    pub const N_END_PUB: usize = 3;

    const _: () = assert!(N_FLOOR_BLK == gradient_bridge::FLOOR_BLOCKS && FL_LOG == gradient_bridge::FLOOR_BLOCK_LOG);

    /// BR14 and O_tail share the optimizer's end opening, so a single
    /// zero-valued linear claim per block compares their committed cells at
    /// the common point without revealing either floor evaluation.
    fn br14_floor_join_claims(bc: &BridgeCh) -> impl Iterator<Item = LinClaim<E>> + '_ {
        (0..N_FLOOR_BLK).map(|b| {
            let start = gradient_bridge::floor_br14_offset(b).expect("canonical floor block");
            LinClaim {
                terms: vec![
                    term(ORACLE_BOUNDARY, start, FL_LOG, bc.rho_fl.clone(), E::one()),
                    term(ORACLE_TAIL, floor_at(b, 0), FL_LOG, bc.rho_fl.clone(), -E::one()),
                ],
                value: E::zero(),
            }.canonical()
        })
    }

    /// The ties among the end claims: `1 + N_CHUNKS` T7 ties, the bridge,
    /// then the `N_END_PUB` public claims.
    pub fn n_end_ties(pb: &Pub) -> usize {
        n_end_ties_for_flags(pb, COND_FLAGS)
    }

    pub fn n_end_ties_for_flags(pb: &Pub, flags: u64) -> usize {
        1 + N_CHUNKS + pb.pieces.len() + N_FLOOR_BLK + N_END_PUB
            + if binds_br14_floors(flags) { N_FLOOR_BLK } else { 0 }
    }

    /// The table stack, the O_tail-check zero-check and stack, then the
    /// `n_end_ties` ties (the last claims).
    #[allow(clippy::too_many_arguments)]
    pub fn end_claims(
        pb: &Pub,
        tc: &TieCh,
        bc: &BridgeCh,
        ec: &EndCh,
        ot: &FtmStackOut,
        oz: &ZcOut,
        oo: &FtmStackOut,
        vals: &[(E, E)],
        bvals: &[Vec<E>],
    ) -> Vec<LinClaim<E>> {
        end_claims_for_flags(pb, tc, bc, ec, ot, oz, oo, vals, bvals, COND_FLAGS)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end_claims_for_flags(
        pb: &Pub,
        tc: &TieCh,
        bc: &BridgeCh,
        ec: &EndCh,
        ot: &FtmStackOut,
        oz: &ZcOut,
        oo: &FtmStackOut,
        vals: &[(E, E)],
        bvals: &[Vec<E>],
        flags: u64,
    ) -> Vec<LinClaim<E>> {
        let mut out = Vec::with_capacity(2 + ot.claims.len() + oz.atom_claims.len() + oo.claims.len() + n_end_ties_for_flags(pb, flags));
        out.extend(ot.claims.iter().cloned());
        out.push(oz.sigma_claim.clone());
        out.extend(oz.atom_claims.iter().cloned());
        out.extend(oo.claims.iter().cloned());
        let vc: E = vals.iter().fold(E::zero(), |a, x| a + x.1);
        out.push(ctie_end(pb, tc, vc));
        for (k, &(v, _)) in vals.iter().enumerate() {
            out.push(tie_end(tc, &chunk_geo(k), v));
        }
        out.extend(bridge_end(pb, bc, bvals));
        if binds_br14_floors(flags) {
            out.extend(br14_floor_join_claims(bc));
        }
        out.extend([ec.a17.clone(), ec.emb.clone(), ec.st.clone()]);
        out
    }

    // ---- C2' statements

    pub fn ver_e(x: E) -> VerE {
        let mut raw = [0u8; 24];
        raw.copy_from_slice(&ext_bytes(&[x]));
        VerE::from_bytes(&raw).expect("canonical E")
    }

    pub fn from_ver_e(x: VerE) -> Res<E> {
        let b = x.to_bytes();
        let w: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8"))).collect();
        e_of_words(&w)
    }

    pub fn from_ver_claim(c: &VerLinClaim) -> Res<LinClaim<E>> {
        let terms = c
            .terms
            .iter()
            .map(|t| {
                Ok(LinTerm {
                    oracle: t.oracle,
                    offset: t.offset,
                    log_size: t.log_size,
                    point: t.point.iter().map(|&p| from_ver_e(p)).collect::<Res<Vec<E>>>()?,
                    coef: from_ver_e(t.coef)?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        Ok(LinClaim { terms, value: from_ver_e(c.value)? })
    }

    pub fn ver_claim(c: &LinClaim<E>) -> VerLinClaim {
        VerLinClaim {
            terms: c
                .terms
                .iter()
                .map(|t| VerLinTerm {
                    oracle: t.oracle,
                    offset: t.offset,
                    log_size: t.log_size,
                    point: t.point.iter().map(|&p| ver_e(p)).collect(),
                    coef: ver_e(t.coef),
                })
                .collect(),
            value: ver_e(c.value),
        }
    }

    pub fn ver_params() -> VerParams {
        let p = Params::SETTLED;
        VerParams {
            rate0: p.rate0(),
            rate_tail: p.rate_tail(),
            fold: p.fold(),
            final_log: p.final_log(),
            sec_bits: p.sec_bits(),
            ood: p.ood(),
        }
    }

    pub fn ver_c2p(sh: &[(Shape, u32)], roots: &[[u8; 32]]) -> (VerStatement, Vec<VerCommitment>) {
        let cs = sh
            .iter()
            .zip(roots)
            .map(|((s, o), r)| VerCommitment {
                root: *r,
                log_n: s.log_n,
                log_m: s.log_m,
                layer: END_LAYER,
                oracle: *o,
                mode: cfg(*o).mode(),
            })
            .collect();
        let st = VerStatement {
            field_id: FIELD_GF3,
            regime: VerRegime::Unique,
            params: ver_params(),
            layer: END_LAYER,
            mode: MODE_H1K3E,
            shapes: sh.iter().map(|(s, o)| VerShape { log_n: s.log_n, log_m: s.log_m, oracle: *o }).collect(),
        };
        (st, cs)
    }

    /// C2' parameters of the verifier and the PCS agree, and are SETTLED.
    pub fn check_params() -> Res<()> {
        let p = Params::SETTLED;
        if query_count(p.sec_bits(), p.rate0()) != p.t0() || query_count(p.sec_bits(), p.rate_tail()) != p.t_tail() {
            return Err("C2' query counts of the verifier and the PCS differ".into());
        }
        if ver_params() != VER_SETTLED {
            return Err("C2' verifier params are not SETTLED".into());
        }
        Ok(())
    }

    // ---- The wire

    pub fn zc_len(degs: &[usize], nf: usize) -> usize {
        3 * (1 + degs.iter().sum::<usize>() + nf)
    }

    pub fn zc_words(pf: &ZcProof) -> Vec<u64> {
        std::iter::once(&pf.mu_t)
            .chain(pf.rounds.iter().flatten())
            .chain(&pf.finals)
            .flat_map(|e| e.coords().into_iter().map(canon))
            .collect()
    }

    fn e_of_words(w: &[u64]) -> Res<E> {
        if w.iter().any(|&x| x >= P) {
            return Err("non-canonical word".into());
        }
        E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).ok_or_else(|| "3 coordinates".into())
    }

    pub fn zc_parse(words: &[u64], degs: &[usize], nf: usize) -> Res<ZcProof> {
        if words.len() != zc_len(degs, nf) {
            return Err(format!("{} zc words, owed {}", words.len(), zc_len(degs, nf)));
        }
        let ext = |i: usize| e_of_words(&words[3 * i..3 * i + 3]).map_err(|e| format!("zc value {i}: {e}"));
        let mu_t = ext(0)?;
        let mut at = 1;
        let mut rounds = Vec::with_capacity(degs.len());
        for &d in degs {
            rounds.push((at..at + d).map(ext).collect::<Res<Vec<_>>>()?);
            at += d;
        }
        let finals = (at..at + nf).map(ext).collect::<Res<Vec<_>>>()?;
        Ok(ZcProof { mu_t, rounds, finals })
    }

    pub fn ft_len(t: usize, depth: usize) -> usize {
        let k = ftm_k(t);
        let lv = 1 + ftm_degs(k).iter().sum::<usize>() + 3;
        2 * t + 2 * lv + (0..depth).map(|j| 1 + ftm_degs(k + j).iter().sum::<usize>() + 4).sum::<usize>()
    }

    pub fn ft_elems(pr: &FtmStackProof) -> Vec<E> {
        let mut v: Vec<E> = pr.broots.iter().flat_map(|r| r.iter().copied()).collect();
        for l in [&pr.level_a, &pr.level_b] {
            v.push(l.mu_t);
            l.rounds.iter().for_each(|m| v.extend_from_slice(m));
            v.extend_from_slice(&l.children);
        }
        for l in &pr.layers {
            v.push(l.mu_t);
            l.rounds.iter().for_each(|m| v.extend_from_slice(m));
            v.extend_from_slice(&l.children);
        }
        v
    }

    pub fn ft_parse(es: &[E], t: usize, depth: usize) -> Res<FtmStackProof> {
        if es.len() != ft_len(t, depth) {
            return Err(format!("stack of {} values, owes {}", es.len(), ft_len(t, depth)));
        }
        let k = ftm_k(t);
        let mut at = 0usize;
        let mut take = |n: usize| {
            let v = es[at..at + n].to_vec();
            at += n;
            v
        };
        let broots = take(2 * t).chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let level = |take: &mut dyn FnMut(usize) -> Vec<E>| {
            let mu_t = take(1)[0];
            let rounds = ftm_degs(k).iter().map(|&d| take(d)).collect();
            let c = take(3);
            FtmLevel { mu_t, rounds, children: [c[0], c[1], c[2]] }
        };
        let level_a = level(&mut take);
        let level_b = level(&mut take);
        let layers = (0..depth)
            .map(|j| {
                let mu_t = take(1)[0];
                let rounds = ftm_degs(k + j).iter().map(|&d| take(d)).collect();
                let c = take(4);
                FtmLayer { mu_t, rounds, children: [c[0], c[1], c[2], c[3]] }
            })
            .collect();
        Ok(FtmStackProof { broots, level_a, level_b, layers })
    }

    pub struct ChunkWire {
        pub zc: Vec<u64>,
        pub ft: Vec<E>,
        pub v: E,
        pub vc: E,
        pub bv: Vec<E>,
        pub c2p: Vec<u8>,
    }

    pub struct Wire {
        pub hyper: [u32; 8],
        pub step_t: u32,
        pub flags: u64,
        pub scales: [i32; f8::N_SCALES],
        pub root_c: Vec<[u8; 32]>,
        pub root_d: Vec<[u8; 32]>,
        pub root_mask: Vec<[u8; 32]>,
        /// MR14, BR14, OR14_in, OR14_out, O_tail, O_end mask.
        pub root_end: [[u8; 32]; 6],
        pub chunks: Vec<ChunkWire>,
        pub ot_zc: Vec<u64>,
        pub ot_ft: Vec<E>,
        pub ftt: Vec<E>,
        pub c2p_end: Vec<u8>,
    }

    /// Byte counts by kind and the spans the wire-flip control aims at.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Split {
        pub header: usize,
        pub c2p: usize,
        pub zc: usize,
        pub ft_chunk: usize,
        pub ft_otail: usize,
        pub ft_table: usize,
        pub ties: usize,
        pub bridge: usize,
        pub at_zc0: (usize, usize),
        pub at_c2p0: (usize, usize),
        pub at_otzc: (usize, usize),
        pub at_ftt: (usize, usize),
        pub at_c2p_end: (usize, usize),
    }

    fn put_len(b: &mut Vec<u8>, n: usize) {
        b.extend_from_slice(&(n as u64).to_le_bytes());
    }

    /// The `HEADER_LEN` header bytes of `h`.
    pub fn header_bytes(h: &Header) -> Vec<u8> {
        let mut b = proof_magic(h.flags).to_vec();
        b.extend_from_slice(&N_PARAMS.to_le_bytes());
        b.extend_from_slice(&(N_CHUNKS as u64).to_le_bytes());
        h.hyper.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        b.extend_from_slice(&h.step_t.to_le_bytes());
        b.extend_from_slice(&h.flags.to_le_bytes());
        h.scales.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        b
    }

    pub fn wire_bytes(w: &Wire) -> (Vec<u8>, Split) {
        let mut s = Split::default();
        let mut b = header_bytes(&Header { hyper: w.hyper, step_t: w.step_t, flags: w.flags, scales: w.scales });
        s.header = b.len();
        let r0 = b.len();
        for r in w.root_c.iter().chain(&w.root_d).chain(&w.root_mask).chain(&w.root_end) {
            b.extend_from_slice(r);
        }
        s.c2p += b.len() - r0;
        for (k, c) in w.chunks.iter().enumerate() {
            put_len(&mut b, c.zc.len());
            let at = b.len();
            c.zc.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            s.zc += 8 + 8 * c.zc.len();
            if k == 0 {
                s.at_zc0 = (at, 8 * c.zc.len());
            }
            put_len(&mut b, c.ft.len());
            b.extend_from_slice(&ext_bytes(&c.ft));
            s.ft_chunk += 8 + 24 * c.ft.len();
            b.extend_from_slice(&ext_bytes(&[c.v, c.vc]));
            s.ties += 48;
            put_len(&mut b, c.bv.len());
            b.extend_from_slice(&ext_bytes(&c.bv));
            s.bridge += 8 + 24 * c.bv.len();
            put_len(&mut b, c.c2p.len());
            if k == 0 {
                s.at_c2p0 = (b.len(), c.c2p.len());
            }
            b.extend_from_slice(&c.c2p);
            s.c2p += 8 + c.c2p.len();
        }
        put_len(&mut b, w.ot_zc.len());
        s.at_otzc = (b.len(), 8 * w.ot_zc.len());
        w.ot_zc.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        s.zc += 8 + 8 * w.ot_zc.len();
        put_len(&mut b, w.ot_ft.len());
        b.extend_from_slice(&ext_bytes(&w.ot_ft));
        s.ft_otail += 8 + 24 * w.ot_ft.len();
        put_len(&mut b, w.ftt.len());
        s.at_ftt = (b.len(), 24 * w.ftt.len());
        b.extend_from_slice(&ext_bytes(&w.ftt));
        s.ft_table += 8 + 24 * w.ftt.len();
        put_len(&mut b, w.c2p_end.len());
        s.at_c2p_end = (b.len(), w.c2p_end.len());
        b.extend_from_slice(&w.c2p_end);
        s.c2p += 8 + w.c2p_end.len();
        (b, s)
    }

    struct Cur<'a> {
        b: &'a [u8],
        at: usize,
    }

    impl<'a> Cur<'a> {
        fn take(&mut self, n: usize) -> Res<&'a [u8]> {
            let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("wire too short")?;
            let s = &self.b[self.at..end];
            self.at = end;
            Ok(s)
        }
        fn u64(&mut self) -> Res<u64> {
            let mut w = [0u8; 8];
            w.copy_from_slice(self.take(8)?);
            Ok(u64::from_le_bytes(w))
        }
        fn u32(&mut self) -> Res<u32> {
            let mut w = [0u8; 4];
            w.copy_from_slice(self.take(4)?);
            Ok(u32::from_le_bytes(w))
        }
        fn root(&mut self) -> Res<[u8; 32]> {
            let mut r = [0u8; 32];
            r.copy_from_slice(self.take(32)?);
            Ok(r)
        }
        fn len(&mut self, want: Option<usize>, what: &str) -> Res<usize> {
            let n = usize::try_from(self.u64()?).map_err(|_| format!("{what}: length"))?;
            match want {
                Some(m) if m != n => Err(format!("{what}: {n} items, owes {m}")),
                _ if n > self.b.len() => Err(format!("{what}: {n} items past the wire")),
                _ => Ok(n),
            }
        }
        fn exts(&mut self, n: usize) -> Res<Vec<E>> {
            let raw = self.take(n.checked_mul(24).ok_or("ext count")?)?;
            raw.chunks_exact(24)
                .map(|c| {
                    let w: Vec<u64> = c.chunks_exact(8).map(|x| u64::from_le_bytes(x.try_into().expect("8"))).collect();
                    e_of_words(&w)
                })
                .collect()
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Header {
        pub hyper: [u32; 8],
        pub step_t: u32,
        pub flags: u64,
        pub scales: [i32; f8::N_SCALES],
    }

    pub const HEADER_LEN: usize = 9 + 16 + 32 + 4 + 8 + 4 * f8::N_SCALES;

    pub fn parse_header(b: &[u8]) -> Res<Header> {
        let mut cur = Cur { b, at: 0 };
        let magic = cur.take(MAGIC.len())?;
        if magic != MAGIC && magic != FLOOR_BR14_MAGIC {
            return Err("magic".into());
        }
        let (n, c) = (cur.u64()?, cur.u64()?);
        if n != N_PARAMS || c != N_CHUNKS as u64 {
            return Err(format!("header n_params {n}, chunks {c}"));
        }
        let mut hyper = [0u32; 8];
        for h in hyper.iter_mut() {
            *h = cur.u32()?;
        }
        let step_t = cur.u32()?;
        if !(1..=MAX_STEP_T).contains(&step_t) {
            return Err(format!("header step_t {step_t} off 1..={MAX_STEP_T}"));
        }
        let flags = cur.u64()?;
        if ![COND_FLAGS, FLOOR_BR14_FLAGS].contains(&flags) || proof_magic(flags) != magic {
            return Err("optimizer proof version and condition flags disagree".into());
        }
        let mut scales = [0i32; f8::N_SCALES];
        for s in scales.iter_mut() {
            *s = cur.u32()? as i32;
        }
        Ok(Header { hyper, step_t, flags, scales })
    }

    pub fn wire_parse(b: &[u8], pb: &Pub) -> Res<Wire> {
        let hdr = parse_header(b)?;
        let mut cur = Cur { b, at: HEADER_LEN };
        let mut roots = |n: usize| (0..n).map(|_| cur.root()).collect::<Res<Vec<_>>>();
        let root_c = roots(N_CHUNKS)?;
        let root_d = roots(N_CHUNKS)?;
        let root_mask = roots(N_CHUNKS)?;
        let re = roots(6)?;
        let root_end = [re[0], re[1], re[2], re[3], re[4], re[5]];
        let mut chunks = Vec::with_capacity(N_CHUNKS);
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k);
            let kd = &pb.kinds[g.kind];
            let n = cur.len(Some(zc_len(&kd.plan.degs, kd.nf)), "zc")?;
            let zc = cur.take(8 * n)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8"))).collect();
            let n = cur.len(Some(ft_len(kd.nlook, g.log as usize)), "ft chunk")?;
            let ft = cur.exts(n)?;
            let vv = cur.exts(2)?;
            let n = cur.len(Some(n_bridge_vals(pb, k)), "bridge vals")?;
            let bv = cur.exts(n)?;
            let n = cur.len(None, "c2p")?;
            let c2p = cur.take(n)?.to_vec();
            chunks.push(ChunkWire { zc, ft, v: vv[0], vc: vv[1], bv, c2p });
        }
        let n = cur.len(Some(zc_len(&pb.ot.plan.degs, pb.ot.nf)), "otail zc")?;
        let ot_zc = cur.take(8 * n)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8"))).collect();
        let n = cur.len(Some(ft_len(OT_LOOK, OT_K)), "ft otail")?;
        let ot_ft = cur.exts(n)?;
        let n = cur.len(Some(ft_len(T_TAB, D_TAB)), "ft table")?;
        let ftt = cur.exts(n)?;
        let n = cur.len(None, "c2p end")?;
        let c2p_end = cur.take(n)?.to_vec();
        if cur.at != b.len() {
            return Err(format!("{} trailing wire bytes", b.len() - cur.at));
        }
        if hdr.step_t != pb.step_t || hdr.hyper != pb.hyper {
            return Err(format!("header step_t {} or hyper words differ from the statement (t {})", hdr.step_t, pb.step_t));
        }
        let (hyper, step_t, flags, scales) = (hdr.hyper, hdr.step_t, hdr.flags, hdr.scales);
        Ok(Wire { hyper, step_t, flags, scales, root_c, root_d, root_mask, root_end, chunks, ot_zc, ot_ft, ftt, c2p_end })
    }

    /// The data roots absorbed before the first challenge (not the masks).
    pub fn all_roots(root_c: &[[u8; 32]], root_d: &[[u8; 32]], root_end: &[[u8; 32]; 6]) -> Vec<u8> {
        let mut v = Vec::with_capacity(32 * (2 * N_CHUNKS + 5));
        root_c.iter().chain(root_d).chain(&root_end[..5]).for_each(|r| v.extend_from_slice(r));
        v
    }

    pub fn absorb_roots(ch: &mut Blake3Chain, roots: &[u8]) {
        ch.absorb(ROOTS, roots);
    }

    pub fn absorb_mask_root(ch: &mut Blake3Chain, r: &[u8; 32]) {
        ch.absorb(MASK_ROOT, r);
    }

    pub fn absorb_tie_vals(ch: &mut Blake3Chain, v: E, vc: E) {
        ch.absorb(TIE_VALS, &ext_bytes(&[v, vc]));
    }

    pub fn absorb_bridge_vals(ch: &mut Blake3Chain, bv: &[E]) {
        ch.absorb(BRIDGE_VALS, &ext_bytes(bv));
    }

    // ---- The verifier

    pub struct Refusal {
        pub site: String,
        pub why: String,
    }

    fn rf(site: impl Into<String>, why: impl Into<String>) -> Refusal {
        Refusal { site: site.into(), why: why.into() }
    }

    pub struct VerOut {
        pub claims: usize,
        pub terms: usize,
        pub ft_checked: usize,
        pub ot_claims: usize,
        pub lookups: u64,
        pub digest: [u8; 32],
        pub or14_out: [u8; 32],
        pub mr14: [u8; 32],
        /// The optimizer-only BR14 floor copies authenticated by O_end (v5).
        pub floor_br14_blocks: usize,
        /// The AdamW step, its 8 recomputed hyper words and the A10 clip words.
        pub step_t: u32,
        pub hyper_bits: [u32; 8],
        pub clip_bits: [u32; 2],
        pub ms_chunks: f64,
        pub ms_otail: f64,
        pub ms_table: f64,
        pub ms_end: f64,
    }

    /// Verify 1 proof: OR14_in pinned to `expect_or_in` and the AdamW step to
    /// `expect_step_t` (refused at site `step_t` before any proof work).
    pub fn verify(bytes: &[u8], expect_or_in: &[u8; 32], expect_step_t: u32) -> Result<VerOut, Refusal> {
        verify_m(bytes, expect_or_in, expect_step_t, A17Mut::Off)
    }

    /// [`verify`] on the statement of the paired mutant `m` (controls only).
    pub fn verify_m(bytes: &[u8], expect_or_in: &[u8; 32], expect_step_t: u32, m: A17Mut) -> Result<VerOut, Refusal> {
        check_params().map_err(|e| rf("params", e))?;
        let hdr = parse_header(bytes).map_err(|e| rf("header", e))?;
        if hdr.step_t != expect_step_t {
            return Err(rf("step_t", format!("header step_t {}, owed {expect_step_t}", hdr.step_t)));
        }
        let pb = build_pub_m(hdr.step_t, hdr.hyper, &hdr.scales, m).map_err(|e| rf("statement", e))?;
        let w = wire_parse(bytes, &pb).map_err(|e| rf("wire", e))?;
        let [r_mr14, r_br14, r_in, r_out, r_tail, r_mask] = w.root_end;
        if r_in == r_out {
            return Err(rf("or14", "OR14_in == OR14_out"));
        }
        if &r_in != expect_or_in {
            return Err(rf("or14_pin", "OR14_in root differs from the expected start"));
        }
        let t0 = Instant::now();
        let mut ch = chain(&pb, w.flags);
        absorb_roots(&mut ch, &all_roots(&w.root_c, &w.root_d, &w.root_end));
        let rg = squeeze_rg(&mut ch);
        let tc = squeeze_tie(&mut ch).map_err(|e| rf("tie", e))?;
        let bc = squeeze_bridge(&mut ch).map_err(|e| rf("bridge", e))?;
        let vp = ver_params();
        let (mut claims_n, mut terms_n, mut checked) = (0usize, 0usize, 0usize);
        let mut blinded = E::zero();
        let mut vals = Vec::with_capacity(N_CHUNKS);
        let mut bvals = Vec::with_capacity(N_CHUNKS);
        for k in 0..N_CHUNKS {
            let g = chunk_geo(k);
            let kd = &pb.kinds[g.kind];
            let cw = &w.chunks[k];
            let depth = g.log as usize;
            let site = |s: &str| format!("chunk{k}/{s}");
            absorb_mask_root(&mut ch, &w.root_mask[k]);
            let pf = zc_parse(&cw.zc, &kd.plan.degs, kd.nf).map_err(|e| rf(site("zc_wire"), e))?;
            let zo = verify_deg5_zc(&mut ch, &kd.st, &pf).map_err(|r| rf(site("zc"), r.why))?;
            let pr = ft_parse(&cw.ft, kd.nlook, depth).map_err(|e| rf(site("ft_wire"), e))?;
            let oc = verify_ft_stack_masked(kd.nlook, depth, &kd.geom_c, &pr, &|t, z| chunk_leaf(kd, &rg, t, z), &mut ch)
                .map_err(|r| rf(site("ft"), format!("{}: {}", r.name, r.why)))?;
            absorb_tie_vals(&mut ch, cw.v, cw.vc);
            absorb_bridge_vals(&mut ch, &cw.bv);
            let claims = chunk_claims(&pb, &g, &tc, &bc, &zo, &oc, cw.v, cw.vc, &cw.bv);
            let vlin: Vec<VerLinClaim> = claims.iter().map(ver_claim).collect();
            let (vst, cs) = ver_c2p(&chunk_shapes(), &[w.root_c[k], w.root_d[k], w.root_mask[k]]);
            let vsing: Vec<Vec<ver::Claim>> = (0..3).map(|_| Vec::new()).collect();
            ver::verify_end_ext(&mut ch, &vst, &vp, &cs, &vsing, &vlin, &[(ORACLE_MODEL, w.root_c[k])], &cw.c2p)
                .map_err(|e| rf(site("c2p"), format!("{:?}", e.site)))?;
            claims_n += claims.len();
            terms_n += claims.iter().map(|c| c.terms.len()).sum::<usize>();
            checked += oc.checked;
            blinded += oc.blinded_sum;
            vals.push((cw.v, cw.vc));
            bvals.push(cw.bv.clone());
        }
        let ms_chunks = t0.elapsed().as_secs_f64() * 1e3;
        let to = Instant::now();
        let opf = zc_parse(&w.ot_zc, &pb.ot.plan.degs, pb.ot.nf).map_err(|e| rf("otail/zc_wire", e))?;
        let oz = verify_deg5_zc(&mut ch, &pb.ot.st, &opf).map_err(|r| rf("otail/zc", r.why))?;
        let pro = ft_parse(&w.ot_ft, OT_LOOK, OT_K).map_err(|e| rf("otail/ft_wire", e))?;
        let oo = verify_ft_stack_masked(OT_LOOK, OT_K, &pb.ot.geom, &pro, &|t, z| otail_leaf(&pb.ot, &rg, t, z), &mut ch)
            .map_err(|r| rf("otail/ft", format!("{}: {}", r.name, r.why)))?;
        checked += oo.checked;
        blinded += oo.blinded_sum;
        let ms_otail = to.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let prt = ft_parse(&w.ftt, T_TAB, D_TAB).map_err(|e| rf("ft_table_wire", e))?;
        let ot = verify_ft_stack_masked(T_TAB, D_TAB, &pb.geom_t, &prt, &|t, z| table_leaf(&pb.tab, &rg, t, z), &mut ch)
            .map_err(|r| rf("ft_table", format!("{}: {}", r.name, r.why)))?;
        if blinded != ot.blinded_sum {
            return Err(rf("logup_sum", "blinded sum over 19 chunks and the O_tail checks != blinded sum of the table"));
        }
        let ms_table = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        absorb_mask_root(&mut ch, &r_mask);
        let ec = squeeze_end(&mut ch, &pb).map_err(|e| rf("o_end/public", e))?;
        let claims = end_claims_for_flags(&pb, &tc, &bc, &ec, &ot, &oz, &oo, &vals, &bvals, w.flags);
        let ot_claims = 1 + oz.atom_claims.len() + oo.claims.len();
        let vlin: Vec<VerLinClaim> = claims.iter().map(ver_claim).collect();
        let (vst, cs) = ver_c2p(&end_shapes(), &[r_mr14, r_br14, r_in, r_out, r_tail, r_mask]);
        let vsing: Vec<Vec<ver::Claim>> = (0..6).map(|_| Vec::new()).collect();
        let view = f8::F8OpeningView::from_verifier(
            f8::F8Opening::End,
            &cs,
            &vsing,
            &vlin,
            ver::end_base_domain,
            ver::end_tail_domain,
            4,
        );
        let scope = f8::F8OraclePolicy::SPEC.check_opening_claims(&view).map_err(|r| rf("o_end/f8_scope", r.line()))?;
        let n = vlin.len();
        if scope.lin_claims != n || n < N_END_PUB {
            return Err(rf("o_end/f8_scope", format!("{} of {n} linear claims checked", scope.lin_claims)));
        }
        f8::check_emb_tie_claim(&vlin[n - 2]).map_err(|r| rf("o_end/emb_tie", r.line()))?;
        let pins = [(ORACLE_OPT_IN, *expect_or_in), (ORACLE_OPT_OUT, r_out)];
        ver::verify_end_ext(&mut ch, &vst, &vp, &cs, &vsing, &vlin, &pins, &w.c2p_end)
            .map_err(|e| rf("o_end/c2p", format!("{:?}", e.site)))?;
        claims_n += claims.len();
        terms_n += claims.iter().map(|c| c.terms.len()).sum::<usize>();
        checked += ot.checked;
        Ok(VerOut {
            claims: claims_n,
            terms: terms_n,
            ft_checked: checked,
            ot_claims,
            lookups: lookups(&pb),
            digest: ch.digest(),
            or14_out: r_out,
            mr14: r_mr14,
            floor_br14_blocks: if binds_br14_floors(w.flags) { N_FLOOR_BLK } else { 0 },
            step_t: pb.step_t,
            hyper_bits: pb.hyper,
            clip_bits: CLIP_BITS,
            ms_chunks,
            ms_otail,
            ms_table,
            ms_end: t2.elapsed().as_secs_f64() * 1e3,
        })
    }

    // ---- The command line

    pub fn group(n: u64) -> String {
        let s = n.to_string();
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        out
    }

    pub fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    pub fn hex32(s: &str) -> Option<[u8; 32]> {
        if s.len() != 64 || !s.is_ascii() {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(out)
    }

    pub fn verified_line(lookups: u64) -> String {
        format!(
            "TV_OPT19 VERIFIED chunks={N_CHUNKS}/{N_CHUNKS} params={} trainable={} lookups={} b3_records=CastIn+A10+A9+A11 \
             gains_frozen=proved (4,352 gain rows, padding guard) heap_copy_ties={} otail_checks=proved ({OT_GATES} + A17 gates, {OT_LOOK} range trees x 2^{OT_K}: domain, \
             A10 top {TOP_ADDS} adds, sqrt, +clip_eps, div, min, A17 rule) a17_checks=(sel, gap per row, {N_CHUNKS} sel sums, amax tie, \
             57-tensor sum) bridge_ties={N_PIECES}+{N_FLOOR_BLK} \
             (CastIn e_G pieces, FLOOR mirrors 73,728 cells) o_end=[5,6,8,9,10,15] emb_tie=1 pub_st={} \
             [closed weights, masked, conditions open ({}): standalone B.3 optimizer proof; c derived in the \
             circuit from the 19 tied heap roots; BR14 B3-region tied to BR_G and BR_G_SCAT; GEMM closings belong to the composed verifier]",
            group(N_PARAMS),
            group(f8::N_TRAINABLE_PARAMS),
            group(lookups),
            4 * N_CHUNKS,
            f8::N_SCALES,
            COND_NAMES.len()
        )
    }

    /// The header's 8 hyper words against `adam_hyper` of the recipe at the
    /// header's `step_t` (exact FP32 RNE, every build).
    pub fn recipe_check(bytes: &[u8]) -> Res<&'static str> {
        let hdr = parse_header(bytes)?;
        let want = recipe_hyper(hdr.step_t)?;
        if want != hdr.hyper {
            return Err(format!("hyper words {:08x?} differ from the recipe at t={}: {want:08x?}", hdr.hyper, hdr.step_t));
        }
        Ok("recipe_ref")
    }

    const USAGE: &str =
        "usage: tv_opt19_verify <opt19_step.zkp> --expect-or14-in <64 hex> --expect-step-t <N> [--threads N]";

    pub fn cli_main() -> i32 {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let (mut path, mut pin, mut step_t, mut threads) = (None, None, None, 1usize);
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--expect-or14-in" => {
                    i += 1;
                    pin = args.get(i).and_then(|s| hex32(s));
                    if pin.is_none() {
                        eprintln!("--expect-or14-in needs 64 hex digits\n{USAGE}");
                        return 2;
                    }
                }
                "--expect-step-t" => {
                    i += 1;
                    match args.get(i).and_then(|s| s.parse::<u32>().ok()) {
                        Some(t) if (1..=MAX_STEP_T).contains(&t) => step_t = Some(t),
                        _ => {
                            eprintln!("--expect-step-t needs a step in 1..={MAX_STEP_T}\n{USAGE}");
                            return 2;
                        }
                    }
                }
                "--threads" => {
                    i += 1;
                    match args.get(i).and_then(|s| s.parse().ok()) {
                        Some(n) if n > 0 => threads = n,
                        _ => {
                            eprintln!("--threads needs a positive count\n{USAGE}");
                            return 2;
                        }
                    }
                }
                s if path.is_none() && !s.starts_with("--") => path = Some(s.to_string()),
                s => {
                    eprintln!("unknown argument {s}\n{USAGE}");
                    return 2;
                }
            }
            i += 1;
        }
        let (Some(path), Some(pin), Some(step_t)) = (path, pin, step_t) else {
            eprintln!("{USAGE}");
            return 2;
        };
        if rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().is_err() {
            eprintln!("rayon pool already built");
        }
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("read {path}: {e}");
                return 2;
            }
        };
        let t = Instant::now();
        let recipe = recipe_check(&bytes);
        let out = recipe.as_ref().map_err(|e| rf("recipe", e.clone())).and_then(|_| verify(&bytes, &pin, step_t));
        let secs = t.elapsed().as_secs_f64();
        match out {
            Ok(o) => {
                println!(
                    "TV_OPT19_VERIFY_STATS verify_s={secs:.3} threads={threads} bytes={} claims={} terms={} \
                     ft_checked={} otail_claims={} ms_chunks={:.1} ms_otail={:.1} ms_table={:.1} ms_o_end={:.1} \
                     step_t={} hyper_check={} or14_out={} mr14={} digest={}",
                    bytes.len(),
                    o.claims,
                    o.terms,
                    o.ft_checked,
                    o.ot_claims,
                    o.ms_chunks,
                    o.ms_otail,
                    o.ms_table,
                    o.ms_end,
                    o.step_t,
                    recipe.unwrap_or("none"),
                    hex(&o.or14_out),
                    hex(&o.mr14),
                    hex(&o.digest)
                );
                for (b, name) in COND_NAMES.iter().enumerate() {
                    let name = if b == 6 && o.floor_br14_blocks == N_FLOOR_BLK {
                        "FLOOR tied to BR14; the composed verifier checks the backward producers"
                    } else {
                        name
                    };
                    println!("TV_OPT19_CONDITION c{} {name}", b + 1);
                }
                println!("{}", verified_line(o.lookups));
                0
            }
            Err(e) => {
                println!("TV_OPT19 REFUSED site={} why={:?} verify_s={secs:.3}", e.site, e.why);
                1
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use zkml_reduction::tv::deg5_zc::Selector;

        fn scales() -> [i32; f8::N_SCALES] {
            let l = LeafFracs { wq: vec![12; 4], wo: vec![12; 4], wk: vec![12], wv: vec![12], gate: 12, up: 12, down: 12 };
            f8::build_pub_st(&vec![l; 8], 12).expect("PubST").scales
        }

        fn header(step_t: u32) -> Header {
            Header { hyper: recipe_hyper(step_t).expect("hyper"), step_t, flags: COND_FLAGS, scales: scales() }
        }

        #[test]
        fn floor_br14_optimizer_version_binds_the_new_claims() {
            let legacy = header(1);
            let linked = Header { flags: FLOOR_BR14_FLAGS, ..legacy.clone() };
            let old = header_bytes(&legacy);
            let new = header_bytes(&linked);
            assert_eq!(&old[..9], b"TVOPT19v4");
            assert_eq!(&new[..9], b"TVOPT19v5");
            assert_eq!(parse_header(&old), Ok(legacy));
            assert_eq!(parse_header(&new), Ok(linked.clone()));
            let pb = build_pub(linked.step_t, linked.hyper, &linked.scales).unwrap();
            assert_ne!(stmt_bytes(&pb, linked.flags), stmt_bytes(&pb, COND_FLAGS));
            assert_eq!(n_end_ties_for_flags(&pb, linked.flags), n_end_ties(&pb) + N_FLOOR_BLK);
        }

        #[test]
        fn floor_br14_optimizer_claims_compare_all_nine_private_blocks() {
            use zkml_reduction::fasr_next::msc::eval_term;

            let h = header(1);
            let pb = build_pub(h.step_t, h.hyper, &h.scales).unwrap();
            let bc = squeeze_bridge(&mut chain(&pb, FLOOR_BR14_FLAGS)).unwrap();
            let claims: Vec<_> = br14_floor_join_claims(&bc).collect();
            assert_eq!(claims.len(), N_FLOOR_BLK);
            let (_, commits) = ver_c2p(&end_shapes(), &[[0u8; 32]; 6]);
            let values = claims.iter().map(ver_claim).collect::<Vec<_>>();
            let singles = vec![Vec::new(); commits.len()];
            let view = f8::F8OpeningView::from_verifier(
                f8::F8Opening::End,
                &commits,
                &singles,
                &values,
                ver::end_base_domain,
                ver::end_tail_domain,
                4,
            );
            let scope = f8::F8OraclePolicy::SPEC.check_opening_claims(&view).unwrap();
            assert_eq!(scope.lin_terms, 2 * N_FLOOR_BLK);
            for (i, claim) in claims.iter().enumerate() {
                let br_start = gradient_bridge::floor_br14_offset(i).unwrap();
                let tail_start = floor_at(i, 0);
                assert_eq!(claim.terms.len(), 2);
                assert!(claim.terms.contains(&term(ORACLE_BOUNDARY, br_start, FL_LOG, bc.rho_fl.clone(), E::one())));
                assert!(claim.terms.contains(&term(ORACLE_TAIL, tail_start, FL_LOG, bc.rho_fl.clone(), -E::one())));
                let floors = (0..1u64 << FL_LOG).map(|j| B::from((j * 17 + i as u64) % 131)).collect::<Vec<_>>();
                let cells = b3v::CellRegions(vec![(ORACLE_BOUNDARY, br_start, floors.clone()), (ORACLE_TAIL, tail_start, floors)]);
                let sum = claim.terms.iter().map(|t| eval_term(&cells, t).unwrap()).fold(E::zero(), |a, v| a + v);
                assert_eq!(sum, claim.value);
                assert_eq!(sum, E::zero());
            }
        }

        #[test]
        fn floor_br14_optimizer_pieces_read_exactly_the_producer_floor_cells() {
            use zkml_reduction::tv::b3_floor_bridge::{HEAD_FLOOR_PARTS, LAYER_FLOOR_PARTS};

            let mut producer = vec![vec![false; FL_BLK as usize]; N_FLOOR_BLK];
            for cells in &mut producer[..HEAD_BLK] {
                for (cast, start) in LAYER_FLOOR_PARTS {
                    let start = start as usize;
                    cells[start..start + (1 << cast.nano_shape().fl_bits)].fill(true);
                }
            }
            for (_, start, log_size) in HEAD_FLOOR_PARTS {
                let start = start as usize;
                producer[HEAD_BLK][start..start + (1 << log_size)].fill(true);
            }
            let mut optimizer = vec![vec![false; FL_BLK as usize]; N_FLOOR_BLK];
            for piece in build_pieces().unwrap() {
                for term in piece.terms {
                    let start = term.slot as usize;
                    optimizer[term.blk][start..start + (1 << (term.hi - term.lo))].fill(true);
                }
            }
            for (block, (expected, got)) in producer.iter().zip(&optimizer).enumerate() {
                assert!(expected == got, "FLOOR block {block}: optimizer and producer live cells differ");
            }
        }

        /// (author: Deepak Buddha) The 19 BR_G ties and 4 BR_G_SCAT ties read
        /// the BR14 B3 region of the chain layout, aligned, past every slot
        /// of the chain table and below the pad slots; leg A of chunk k sits
        /// at the B3 home of its MR14 cells; the shapes are the 0xB9 side's.
        #[test]
        fn br14_ties_read_the_b3_region_of_the_chain_layout() {
            use zkml_reduction::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, pe_b3_region, pe_shapes_opts, PeOpts};
            let t = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD_CHAIN).expect("chain table");
            let data_end = t.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap();
            let (base, cells) = pe_b3_region((1, 256, 8), PeOpts::M1_BWD_CHAIN).expect("region");
            assert_eq!((base, cells, BR_B3), (b3v::BR14_B3_BASE, b3v::BR14_B3_CELLS, base));
            let [_, (e6, _), ..] = end_shapes();
            let (_, bl) = pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD_CHAIN).expect("shapes");
            assert_eq!((e6.log_n, e6.log_m), bl);
            let pad = pad_slot_start(e6, cfg(ORACLE_BOUNDARY));
            assert_eq!(pad, b3v::BR14_PAD_START);
            let (mut lo, mut hi, mut a_cells) = (u64::MAX, 0u64, 0u64);
            for k in 0..N_CHUNKS {
                let g = chunk_geo(k);
                let n = 1u64 << g.log;
                let legs: &[bool] = if g.kind == 2 { &[false, true] } else { &[false] };
                for &s in legs {
                    let at = br14_off(&g, s);
                    assert_eq!(at % n, 0, "chunk {k} leg {s} at {at}");
                    (lo, hi) = (lo.min(at), hi.max(at + n));
                }
                assert_eq!(br14_off(&g, false) - BR_B3, mr14_off(k));
                a_cells += g.n_train() as u64;
            }
            assert_eq!(br14_off(&chunk_geo(0), true), BR_B3 + f8::UNEMB_OFF);
            assert_eq!(a_cells + (1 << f8::EMB_LOG), cells, "trainable rows and the scatter leg fill the region");
            assert_eq!((lo, hi), (base, br14_tie_end()));
            assert!(data_end <= base && hi <= pad, "slots end {data_end}, ties [{lo}, {hi}), pad {pad}");
            assert!(hi <= zkml_reduction::tv::b3_mlp_up::UP_BR14_BASE);
            assert!(b3v::BR14_WGRAD_MASK_LIMIT <= pad);
            println!("OPT19_BR14_TIE slots={} data_end={data_end} region=[{base},{}) ties=[{lo},{hi}) pad={pad}", t.len(), base + cells);
        }

        /// (author: Deepak Buddha) Under the D37 BR14 pads the companion D_k
        /// fits at (19,6) and not at (18,6), the positive control.
        #[test]
        fn companion_d_k_fits_below_the_d37_pads() {
            let [_, (s6, o6), _] = chunk_shapes();
            let pad = |log_n| pad_slot_start(Shape { log_n, log_m: D_LOG_M }, cfg(o6));
            let (old, new) = (pad(18), pad(s6.log_n));
            println!("OPT19_DK_FIT shape=({},{}) span={D_SPAN_GAIN} pad_18={old} pad_now={new}", s6.log_n, s6.log_m);
            assert!((D_SPAN_GAIN as u64) > old, "control: (18,6) must not fit");
            assert!((D_SPAN_GAIN as u64) <= new, "D_k span {D_SPAN_GAIN} past its pad slot {new}");
        }

        /// (author: Deepak Buddha) lr is 6e-4 and the recipe equals the 0xF8
        /// statement's; the 8 words equal `adam_hyper` at every `t`, only
        /// `bc2s` and `negstep` move with `t`; `t = 0` and `t` past the cap
        /// refuse.
        #[test]
        fn recipe_lr_is_6e_4_and_hyper_words_follow_step_t() {
            assert_eq!(RECIPE_BITS[0], 6e-4f32.to_bits());
            assert_eq!(RECIPE_BITS[..], f8::NANO_HYPER[..5]);
            assert_eq!(CLIP_BITS[..], f8::NANO_HYPER[5..]);
            let [lr, wd, b1, b2, eps] = RECIPE_BITS;
            let h1 = recipe_hyper(1).unwrap();
            for t in [1u32, 2, 3, 10, 488, 4096] {
                let h = recipe_hyper(t).unwrap();
                assert_eq!(h[..], fp32_rne_ref::adam_hyper(t, lr, wd, b1, b2, eps).unwrap().words()[..8], "t {t}");
                assert_eq!((&h[..5], h[6]), (&h1[..5], h1[6]), "t {t}: words free of t");
                if t > 1 {
                    assert!(h[5] != h1[5] && h[7] != h1[7], "t {t}: bc2s and negstep move");
                }
            }
            for t in [0u32, MAX_STEP_T + 1, u32::MAX] {
                assert!(recipe_hyper(t).unwrap_err().contains("step_t"), "t {t}");
            }
        }

        /// (author: Deepak Buddha) The statement holds only the recipe words
        /// of its own `step_t`: a wrong step or any flipped word refuses, and
        /// `step_t` moves the absorbed statement bytes.
        #[test]
        fn build_pub_refuses_a_wrong_step_t_or_hyper_word() {
            let sc = scales();
            let h2 = recipe_hyper(2).unwrap();
            let pb = build_pub(2, h2, &sc).expect("honest statement at t = 2");
            assert_eq!((pb.step_t, pb.hyper, pb.kinds[1].ngates), (2, h2, 454));
            let pb1 = build_pub(1, recipe_hyper(1).unwrap(), &sc).expect("honest statement at t = 1");
            assert_ne!(stmt_bytes(&pb, COND_FLAGS), stmt_bytes(&pb1, COND_FLAGS), "step_t is absorbed");
            for t in [0u32, 1, 3] {
                assert!(build_pub(t, h2, &sc).is_err(), "t {t} with the t = 2 words");
            }
            for i in 0..8 {
                let mut h = h2;
                h[i] ^= 1;
                let e = build_pub(2, h, &sc).err().expect("a flipped word refuses");
                assert!(e.contains("differ from the recipe"), "word {i}: {e}");
            }
        }

        /// (author: Deepak Buddha) The header round-trips `step_t` and refuses
        /// `t = 0`; `verify` refuses a wrong pinned step at site `step_t` before
        /// any proof work, a wrong hyper word at `statement`, and the right
        /// step reaches the wire (the positive control).
        #[test]
        fn header_binds_step_t_and_verify_refuses_by_site() {
            let h = header(2);
            let b = header_bytes(&h);
            assert_eq!(b.len(), HEADER_LEN);
            assert_eq!(parse_header(&b), Ok(h.clone()));
            for t in [0u32, MAX_STEP_T + 1] {
                let mut x = b.clone();
                x[57..61].copy_from_slice(&t.to_le_bytes());
                assert!(parse_header(&x).unwrap_err().contains("step_t"), "t {t}");
            }
            let mut v2 = b.clone();
            v2[8] = b'2';
            assert_eq!(parse_header(&v2).unwrap_err(), "magic");
            let pin = [7u8; 32];
            let site = |bytes: &[u8], t: u32| verify(bytes, &pin, t).err().map(|e| e.site);
            assert_eq!(site(&b, 3).as_deref(), Some("step_t"), "pinned t = 3");
            assert_eq!(site(&b, 1).as_deref(), Some("step_t"), "pinned t = 1");
            assert_eq!(site(&b, 2).as_deref(), Some("wire"), "the pinned step reaches the wire");
            let mut hw = h.clone();
            hw.hyper[5] ^= 1;
            assert_eq!(site(&header_bytes(&hw), 2).as_deref(), Some("statement"), "a flipped hyper word");
            let h1 = Header { step_t: 1, ..h.clone() };
            assert_eq!(site(&header_bytes(&h1), 1).as_deref(), Some("statement"), "t = 1 with the t = 2 words");
            assert!(recipe_check(&header_bytes(&h1)).is_err());
            assert_eq!(recipe_check(&b), Ok("recipe_ref"));
        }

        /// The O_tail A17 atom values of row `x` (every other atom 0).
        fn a17_row(pb: &Pub, cells: &[[u64; a17::A17_OT_CELLS]], x: usize) -> Vec<B> {
            let mut v = vec![B::zero(); pb.ot.nf];
            v[og::OT_ST] = fe_i(pb.pst.column[x]).coords()[0];
            for (c, &a) in pb.ot.a17_atoms.iter().enumerate() {
                v[a] = B::from(cells[x][c]);
            }
            v
        }

        /// A17 gates and leaves off on the rows: (gates, leaves).
        fn a17_off(pb: &Pub, cells: &[[u64; a17::A17_OT_CELLS]]) -> (usize, usize) {
            let (mut g, mut l) = (0, 0);
            for x in 0..OT_N {
                let v = a17_row(pb, cells, x);
                for i in OT_GATES..pb.ot.ngates {
                    let on = matches!(&pb.ot.sels[i], Some(Selector::Table(t)) if !t[x].is_zero());
                    g += usize::from(on && !pb.ot.checks.gates[i].poly.eval(&|a| v[a]).is_zero());
                }
                for lk in &pb.ot.checks.lookups[OT_LOOK - a17::A17_OT_LEAVES..] {
                    l += usize::from(!lk.check(&|a| v[a], false).0);
                }
            }
            (g, l)
        }

        /// (author: Deepak Buddha) The A17 arm in the opt19 statement: 3
        /// cells, 2 leaves and 3 gates per chunk kind, 11 O_tail columns, 5
        /// leaves and the live gates on table selectors; the amax tie terms
        /// and the sel-sum claims are the arm's. Honest O_tail cells hold
        /// every A17 check; `s_T + 1` on 1 tensor (cells repacked) breaks one.
        #[test]
        fn a17_arm_is_wired_and_a_shifted_scale_breaks_the_otail_rule() {
            let h2 = recipe_hyper(2).unwrap();
            let pb = build_pub(2, h2, &scales()).unwrap();
            for (kd, want) in pb.kinds.iter().zip(a17::A17_KIND_WANT) {
                assert_eq!((kd.nf, kd.nlook, kd.ngates), want, "kind {}", kd.id);
                kd.circ.csr().check_gpu_limits().unwrap();
            }
            let live = pb.ot.a17.live_gates().len();
            assert_eq!((pb.ot.nf, pb.ot.checks.lookups.len(), pb.ot.ngates, live), (OT_NF, OT_LOOK, OT_GATES + 12, 12));
            let csr = pb.ot.csr().unwrap();
            csr.check_gpu_limits().unwrap();
            assert!(csr.gate_sel[..OT_GATES].iter().all(|&q| q == og::KC2_NONE) && !csr.sels.is_empty());
            assert!(pb.ot.n_src <= og::N_CELLS && pb.ot.a17_atoms.iter().all(|&a| a >= og::N_OTAIL_ATOMS));

            let tc = squeeze_tie(&mut chain(&pb, COND_FLAGS)).unwrap();
            for k in [0, 4, GAIN_CHUNK] {
                let (g, kd) = (chunk_geo(k), &pb.kinds[chunk_geo(k).kind]);
                let [tch, ten] = a17::a17_amax_tie_terms(k, kd.a17.amax, &st_point(&tc, &g), tc.gamma[G_AMAX]).unwrap();
                assert!(tie_chunk(kd, &tc, &g, E::zero()).terms.contains(&tch), "chunk {k} tie");
                assert!(tie_end(&tc, &g, E::zero()).terms.contains(&ten), "chunk {k} end tie");
                let nb = tie_end(&tc, &g, E::zero()).terms.iter().filter(|t| t.oracle == ORACLE_BOUNDARY).count();
                assert_eq!(nb, 1 + usize::from(g.kind == 2), "chunk {k}: BR14 tie terms");
                let s = &tc.sel[k];
                assert!(s.terms.len() == 2 && s.terms.iter().all(|t| t.oracle == ORACLE_MODEL) && s.value == E::one());
                assert_eq!(s.terms[0].offset, kd.a17.cells[a17::A17_SEL].offset, "chunk {k} sel column");
            }

            let map = &pb.ot.tile_map;
            let tiles = a17::a17_tensor_tiles(map).unwrap();
            let mut keys = vec![0u32; OT_N];
            for v in &tiles {
                for (j, &t) in v.iter().enumerate() {
                    keys[t] = if j == v.len() / 2 { (132 << 23) | a17::A17_MAN_175 } else { (130 << 23) | 5 };
                }
            }
            let grain = a17::A17_GRAIN_D32;
            let cells = a17::pack_a17_otail(&keys, &pb.pst.column, map, grain).unwrap();
            assert_eq!(a17_off(&pb, &cells), (0, 0), "honest A17 O_tail rows");
            a17::verify_a17_tensor_sums(&cells, map).unwrap();

            let mut sc = scales();
            sc[0] += 1;
            let pf = build_pub(2, h2, &sc).unwrap();
            let forged = a17::pack_a17_otail(&keys, &pf.pst.column, map, grain).unwrap();
            let (g, l) = a17_off(&pf, &forged);
            assert!(g + l > 0, "s_T + 1 on tensor 0 holds every A17 check");
            let first = (0..OT_N).find_map(|t| {
                let v = a17_row(&pf, &forged, t);
                let a = |i: usize| if i == a17::OTA_ST { v[og::OT_ST] } else { v[pf.ot.a17_atoms[i - 1]] };
                pf.ot.a17.check_row(t, &a).err()
            });
            let name = first.map(|r| r.name).unwrap_or("none");
            assert!([a17::NAME_A17_OT_UPPER, a17::NAME_A17_OT_TIGHT].contains(&name), "site {name}");
            assert_ne!(stmt_bytes(&pb, COND_FLAGS), stmt_bytes(&pf, COND_FLAGS), "PubST moves the statement");
        }

        /// (author: Deepak Buddha) Each paired mutant changes only its own A17
        /// check; the statement shape stays but for the ub leaf source column.
        #[test]
        fn a17_paired_mutants_change_only_their_check() {
            let h2 = recipe_hyper(2).unwrap();
            let pb = build_pub(2, h2, &scales()).unwrap();
            assert_eq!(pb.a17_mut, A17Mut::Off);
            let polys = |p: &Pub, k: usize| p.kinds[k].circ.gates.iter().map(|g| g.poly.clone()).collect::<Vec<_>>();
            let keys = |p: &Pub, k: usize| p.kinds[k].circ.lookups.iter().map(|l| l.key.clone()).collect::<Vec<_>>();
            let ot_g = |p: &Pub| p.ot.a17.gates.iter().map(|g| g.poly.clone()).collect::<Vec<_>>();
            let ot_l = |p: &Pub| p.ot.a17.leaves.iter().map(|l| l.key.clone()).collect::<Vec<_>>();
            let diff = |a: &[QuadPoly], b: &[QuadPoly]| (0..a.len()).filter(|&i| a[i] != b[i]).collect::<Vec<_>>();
            let diffk = |a: &[AffineForm], b: &[AffineForm]| (0..a.len()).filter(|&i| a[i] != b[i]).collect::<Vec<_>>();
            let tight = pb.ot.a17.gates.iter().filter(|g| g.name == a17::NAME_A17_OT_TIGHT).count();
            assert_eq!(tight, 2, "the Mid and SatLo tight gates");
            let cases = [
                (A17Mut::NoSelBool, 1, 0, 0, 0),
                (A17Mut::NoSelGap, 1, 0, 0, 0),
                (A17Mut::NoGapHi, 0, 1, 0, 0),
                (A17Mut::NoSelSum, 0, 0, 0, 0),
                (A17Mut::NoOtUpper, 0, 0, 0, 1),
                (A17Mut::NoOtTight, 0, 0, tight, 0),
                (A17Mut::NoOtRule, 0, 0, tight, 1),
            ];
            for (m, ng, nl, nog, nol) in cases {
                let pm = build_pub_m(2, h2, &scales(), m).unwrap();
                let ub_gone = matches!(m, A17Mut::NoOtUpper | A17Mut::NoOtRule);
                assert_eq!(pm.ot.n_src + usize::from(ub_gone), pb.ot.n_src, "{m:?}: O_tail leaf source");
                let (sa, sb) = (stmt_bytes(&pb, COND_FLAGS), stmt_bytes(&pm, COND_FLAGS));
                assert_eq!(sa == sb, !ub_gone, "{m:?}: statement shape");
                for k in 0..3 {
                    let (dg, dl) = (diff(&polys(&pb, k), &polys(&pm, k)), diffk(&keys(&pb, k), &keys(&pm, k)));
                    assert_eq!((dg.len(), dl.len()), (ng, nl), "{m:?} kind {k}");
                    let n = pb.kinds[k].ngates;
                    assert!(dg.iter().all(|&i| i + 3 >= n), "{m:?} kind {k}: an A17 gate");
                    assert!(fold_lookups(&pm.kinds[k]).is_ok(), "{m:?} kind {k}: fold");
                }
                let want = if m == A17Mut::NoGapHi { [a17::A17_GAP_LO; 2] } else { [a17::A17_GAP_LO, a17::A17_GAP_HI] };
                assert_eq!(a17_leaf_atoms(&pm.kinds[0]).unwrap(), want, "{m:?} leaf atoms");
                assert_eq!(diff(&ot_g(&pb), &ot_g(&pm)).len(), nog, "{m:?} O_tail gates");
                assert_eq!(diffk(&ot_l(&pb), &ot_l(&pm)).len(), nol, "{m:?} O_tail leaves");
                assert_eq!(pm.a17_mut, m, "{m:?}: the sel-sum claim reads the knob");
            }
            println!("A17 paired mutants: 7 of 7 change only their own check");
        }

        /// (author: Deepak Buddha) Chunk 18 carries the 7 `GainFrozen` and 4
        /// padding gates on interval selectors inside the `kc2` limits; a gain
        /// row or a padding row with 1 tampered word breaks its gate, and the
        /// selectors keep exactly the gain and the padding rows.
        #[test]
        fn chunk18_kind_carries_gain_frozen_on_interval_selectors() {
            let pubs = TvOptLeanPubs::from_device_words(&recipe_hyper(2).unwrap()).unwrap();
            let kd = build_kind(&pubs, 1).unwrap();
            assert_eq!((kd.nf, kd.nlook, kd.ngates), (479, 222, 454));
            let csr = kd.circ.csr();
            csr.check_gpu_limits().unwrap();
            let kinds: Vec<GateSel> = csr.sels.iter().map(|s| s.kind).collect();
            assert_eq!(kinds, [GateSel::Dmask, GateSel::NotDmask, GateSel::Gain, GateSel::Pad]);
            assert!(csr.sels.iter().all(|s| matches!(s.sel, Selector::Interval { .. })));
            let (gset, pad) = c18_frozen_sets().unwrap();
            let (g0, g1) = (GAIN_ROW0 as usize, GAIN_REAL);
            assert_eq!(gset, RowSet::Interval { lo: g0 as u64, hi: g1 as u64 });
            assert_eq!(pad, RowSet::Interval { lo: g1 as u64, hi: N as u64 });
            let on = |s: GateSel, x: usize| kd.circ.sel_on(s, x);
            assert!(on(GateSel::Gain, g0) && on(GateSel::Gain, g1 - 1) && !on(GateSel::Gain, g0 - 1) && !on(GateSel::Gain, g1));
            assert!(on(GateSel::Pad, g1) && on(GateSel::Pad, N - 1) && !on(GateSel::Pad, g1 - 1) && !on(GateSel::Pad, 0));
            let form = kd.form;
            let gates = |s: GateSel| kd.circ.gates.iter().filter(|g| g.sel == s).collect::<Vec<_>>();
            let (gain_g, pad_g) = (gates(GateSel::Gain), gates(GateSel::Pad));
            assert_eq!((gain_g.len(), pad_g.len()), (7, 4));
            let row = |w: u64, w2: u64, edit: Option<(usize, u64)>| {
                move |a: usize| {
                    let b = (a >= form.n_cells()).then(|| a - form.n_cells());
                    let v = match b {
                        Some(x) if edit.is_some_and(|e| e.0 == x) => edit.unwrap().1,
                        Some(BR_W) => w,
                        Some(BR_W_NEXT) => w2,
                        _ => 0,
                    };
                    B::from(v)
                }
            };
            let one = u64::from(ONE_W);
            let broken = |gs: &[&GateSpec], at: &dyn Fn(usize) -> B| gs.iter().filter(|g| !g.poly.eval(at).is_zero()).count();
            assert_eq!(broken(&gain_g, &row(one, one, None)), 0, "honest gain row");
            assert_eq!(broken(&pad_g, &row(0, 0, None)), 0, "honest padding row");
            for (b, v) in [(og::BR_G, 1u64), (BR_W, 0x3F00_0000), (BR_M, 5), (BR_V, 9), (BR_W_NEXT, 0), (BR_M_NEXT, 2), (BR_V_NEXT, 3)] {
                assert_eq!(broken(&gain_g, &row(one, one, Some((b, v)))), 1, "gain row, bridge {b} = {v:#x}");
            }
            for (b, v) in [(og::BR_G, 1u64), (BR_W, one), (BR_M, 5), (BR_V, 9)] {
                assert_eq!(broken(&pad_g, &row(0, 0, Some((b, v)))), 1, "padding row, bridge {b} = {v:#x}");
            }
        }
    }
}

#[cfg(feature = "field_k3")]
/// The optimizer part through the `tv_opt19_verify` pipeline, its AdamW
/// step pinned to the statement's step index.
pub fn step_facts(bytes: &[u8], or_in: &[u8; 32], step_t: u32) -> Result<zkml_reduction::tv::f8_step_wire::Opt19Facts, String> {
    use self::opt19 as o19;
    use std::time::Instant;
    use zkml_reduction::tv::f8_step_wire::Opt19Facts;

    let t0 = Instant::now();
    let hdr = o19::parse_header(bytes).map_err(|e| format!("header: {e}"))?;
    let pub_st = o19::pub_st_of(&hdr.scales).map_err(|e| format!("PubST: {e}"))?;
    let out = o19::verify(bytes, or_in, step_t).map_err(|r| format!("TV_OPT19 REFUSED site={} why={:?}", r.site, r.why))?;
    // The BR14 root the verified O_end opened (root_end order: MR14, BR14, ...).
    let pb = o19::build_pub(hdr.step_t, hdr.hyper, &hdr.scales).map_err(|e| format!("statement: {e}"))?;
    let wire = o19::wire_parse(bytes, &pb).map_err(|e| format!("wire: {e}"))?;
    if wire.root_end[0] != out.mr14 {
        return Err("the parsed O_end MR14 root differs from the verified one".into());
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(Opt19Facts {
        or14_in: *or_in,
        or14_out: out.or14_out,
        mr14: out.mr14,
        br14: wire.root_end[1],
        floor_br14_blocks: out.floor_br14_blocks,
        pub_st,
        recipe_bits: o19::RECIPE_BITS,
        step_t: out.step_t,
        hyper_bits: out.hyper_bits,
        clip_bits: out.clip_bits,
        line: format!(
            "{} claims={} terms={} ft_checked={} step_t={}",
            o19::verified_line(out.lookups),
            out.claims,
            out.terms,
            out.ft_checked,
            out.step_t
        ),
        ms,
    })
}

#[cfg(feature = "field_k3")]
fn main() {
    if let Err(why) = zkml_reduction::runtime::require_strict_verifier() {
        eprintln!("REFUSED: {why}");
        std::process::exit(2);
    }
    std::process::exit(opt19::cli_main());
}

#[cfg(not(feature = "field_k3"))]
fn main() {
    eprintln!("tv_opt19_verify needs --features field_k3");
    std::process::exit(2);
}
