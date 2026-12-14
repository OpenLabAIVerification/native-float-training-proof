//! Stage B.3 device-first prover pieces of `O_head_bwd` and Layer `B3-L`:
//! the Rust bridge to `cuda/tv/b3_bzc_gpu.cu`. Author: Deepak Buddha.
//!
//! - Block zero-check: [`BzcHostStatement`] maps 1 arm (a [`BzcStatement`],
//!   or the bind-`Full` [`ZcStatement`] of the division) and the frames the
//!   arm absorbs before it to the C statement. [`BzcPlanDev`] holds its plan
//!   over secret device oracles. [`BzcPlanDev::prove_on`] proves on a device
//!   chain, so the arms of 1 oracle chain on 1 stream with no host state in
//!   between; [`prove_bzc_gpu`] proves from a host chain and replays the arm
//!   verifier on it, so the host chain moves as the CPU prover's would.
//! - Packers on the oracle cells: [`dlogits_gpu`], [`cast_expand_gpu`],
//!   [`lu_mults_gpu`], [`hn0_pack_gpu`], [`norm_qle_toh_gpu`]; all of the
//!   head in [`pack_head_bwd_gpu`].
//! - LogUp leaves: [`LeafPlanDev`] and [`eval_logup_leaves_gpu`] (lookup
//!   leaf `(1, d)`, table leaf `(-mult, d)`, `d = gamma - mu tag - sum_j
//!   beta^j part_j`), challenges in [`LuChalDev`].
//!
//! Invariants:
//! - Byte layout: the `#[repr(C)]` mirrors equal the C structs; the layout
//!   test reads `sizeof` and `offsetof` from the C side.
//! - Binding: the plan's round degrees and proof length must equal the Rust
//!   plan; the frames are the arm's own encodings in the CPU prover's order.
//! - Shape: every cell range a kernel reads or writes is checked against its
//!   buffer before the launch; no selector gate reaches the device.
//! - Secrecy (R-SC3): oracle, work, scratch, source and leaf buffers are
//!   secret; the C side zeroes work and scratch after every launch, this side
//!   again on error and on drop. Only proofs, chain states, challenges and
//!   refusal counts come back to the host.
//! - Device first: no host fallback; a refused plan or launch is an error.
#![cfg(feature = "field_k3")]

use std::ffi::c_void;
use std::marker::PhantomData;

use zkml_reduction::fasr_next::b1_k17::bzc::{verify_bzc, BzcStatement, Weight, BZC_STMT};
use zkml_reduction::fasr_next::field::{canon, ChallengeField, P};
use zkml_reduction::fasr_next::fs::{FsChain, Tag};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::tv::deg5_zc::{verify_deg5_zc, AtomSpec, ZcBind, ZcOut, ZcProof, ZcStatement, ZC_STMT};

use crate::tv::deg5_zc_gpu::{proof_words_len, ZcTxState, ZkmlTvZcTx};

#[cfg(feature = "cuda_kernels")]
use {
    crate::tv::deg5_zc_gpu::{proof_from_words, zc_squeezes, Kc2HostStatement, ZcDevOracle},
    crate::tv::scale_a17_gpu::A17DevBuf,
    ark_ff::{One, Zero},
    std::os::raw::c_int,
    std::ptr::{null, null_mut},
    std::sync::atomic::{AtomicU64, Ordering},
    zkml_reduction::fasr_next::b1_k17::{
        bracket_table, pow_table, shift_table, type_fp8_table, B1K17Layout, CastCol, Limbs, TAG_BRACKET_1L,
        TAG_BRACKET_2L, TAG_POW, TAG_SHIFT_1L, TAG_SHIFT_2L, TAG_TYPE_FP8,
    },
    zkml_reduction::fasr_next::block_rne_norm::{norm_shift_table, norm_shift_tag, BlockNormLayout, NormCol, NormMode},
    zkml_reduction::fasr_next::field::B,
    zkml_reduction::fasr_next::nonneg_div::leaf::{Affine, Lookup, LuChal, Table, TableSpec, Term, TAG_RANGE24},
    zkml_reduction::tv::head_bwd_oracle::{OHeadBwdLayout, ORACLE_HEAD_BWD},
};

pub const NAME_BZC_GPU: &str = "b3 block zero-check GPU bridge";
pub const NAME_HEAD_PACK_GPU: &str = "b3 head pack GPU bridge";
pub const NAME_LEAF_GPU: &str = "b3 LogUp leaf GPU bridge";

const _: () = assert!(<E as ChallengeField>::DEGREE == 3);

/// Return codes of `cuda/tv/b3_bzc_gpu.cu`.
pub const BZ_ERR_NULL: i32 = -1;
pub const BZ_ERR_FORM: i32 = -2;
pub const BZ_ERR_PLAN: i32 = -3;
pub const BZ_ERR_LAYOUT: i32 = -4;
pub const BZ_ERR_IO: i32 = -5;
pub const BZ_ERR_LONG: i32 = -6;
pub const BZ_ERR_LAUNCH: i32 = -7;
pub const BZ_ERR_ROUND: i32 = -8;

/// Limits of the C plan (`tv_bzc` in the `.cu`).
pub const BZ_KMAX: usize = 26;
pub const BZ_NF_MAX: usize = 128;
pub const BZ_G_MAX: usize = 1024;
pub const BZ_M_MAX: usize = 8192;
pub const BZ_F_MAX: usize = 32768;
pub const BZ_W_MAX: usize = 16;
pub const BZ_R_MAX: usize = 16;
pub const BZ_FR_MAX: usize = 8;
pub const BZ_FAC_PER_MONO: usize = 4;
pub const BZ_DEG_MIN: usize = 3;
pub const BZ_DEG_MAX: usize = 7;
pub const BZ_FRAME_BYTES: usize = 256 * 1024;
pub const BZ_TAG_MAX: usize = 64;
/// Lookup sources of 1 table: `log_rows <= 16`, `k <= 26`.
pub const LU_LOG_ROWS_MAX: usize = 16;
/// Kinds of `ZkmlTvB3LuSrc`.
pub const LU_KIND_BRACKET: u32 = 0;
pub const LU_KIND_TYPE_FP8: u32 = 1;
pub const LU_KIND_SHIFT: u32 = 2;
pub const LU_KIND_POW: u32 = 3;
pub const LU_KIND_NORM_SHIFT: u32 = 4;
/// Term kinds of `ZkmlTvB3LeafTerm`.
pub const LEAF_ATOM: u32 = 0;
pub const LEAF_PUBLIC: u32 = 1;
pub const LEAF_SCALED: u32 = 2;
/// Words of 1 leaf `(p, q)` in GF(p^3).
pub const LEAF_WORDS: usize = 6;
/// Words of [`LuChalDev`]: `gamma`, `mu`, `beta`.
pub const LU_CHAL_WORDS: usize = 9;
/// Words `zkml_tv_b3_abi_layout` reports.
pub const ABI_LAYOUT_WORDS: usize = 33;

/// The name of a `b3_bzc_gpu.cu` return code.
pub fn bzc_err_name(rc: i32) -> &'static str {
    match rc {
        0 => "ok",
        BZ_ERR_NULL => "null pointer",
        BZ_ERR_FORM => "statement or argument form",
        BZ_ERR_PLAN => "mask plan",
        BZ_ERR_LAYOUT => "layout",
        BZ_ERR_IO => "io or work size",
        BZ_ERR_LONG => "frame too long",
        BZ_ERR_LAUNCH => "kernel launch",
        BZ_ERR_ROUND => "round index",
        _ => "unknown",
    }
}

// ---- The C ABI of cuda/tv/b3_bzc_gpu.cu (section 1: bzc)

/// Atom `a`: `2^log_size` cells from cell `offset` of `base` (`ncells` cells).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvBzcAtom {
    pub base: *const u64,
    pub offset: u64,
    pub ncells: u64,
    pub oracle: u32,
    pub log_size: u8,
    pub pad: [u8; 3],
}

/// The read of a column atom: row `x` is `scale cell(x) + add(x)` (host arrays).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvBzcRead {
    pub atom: u32,
    pub rot: u32,
    pub nadd: u64,
    pub scale: u64,
    pub rows: *const u64,
    pub vals: *const u64,
}

/// 1 absorb frame (host arrays).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvBzcFrame {
    pub tag: *const u8,
    pub tag_len: u64,
    pub payload: *const u8,
    pub len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvBzcStatement {
    pub k: u32,
    pub nf: u32,
    pub ngates: u32,
    pub nmono: u32,
    pub nfac: u32,
    pub nweight: u32,
    pub nread: u32,
    pub nframe: u32,
    pub bind: u32,
    pub pad: u32,
    pub gate_mono: *const u32,
    pub gate_weight: *const u32,
    pub mono_fac: *const u32,
    pub mono_coef: *const u64,
    pub fac_atom: *const u32,
    pub fac_exp: *const u32,
    pub weights: *const u64,
    pub atoms: *const ZkmlTvBzcAtom,
    pub reads: *const ZkmlTvBzcRead,
    pub mask_round: *const u32,
    pub degs: *const u32,
    pub mask_cells: *const u64,
    pub nmask: u64,
    pub mask_oracle: u64,
    pub blocks: *const u64,
    pub homes: *const u64,
    pub frames: *const ZkmlTvBzcFrame,
}

/// Opaque plan (a C++ object owned by `b3_bzc_gpu.cu`).
#[repr(C)]
pub struct ZkmlTvBzcPlan {
    _opaque: [u8; 0],
    _pin: PhantomData<(*mut u8, std::marker::PhantomPinned)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvBzcDevIO {
    pub tx: *mut ZkmlTvZcTx,
    pub proof: *mut u64,
    pub work: *mut c_void,
    pub work_bytes: usize,
}

// ---- Section 2: the head packers and the LogUp leaves

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3DlArgs {
    pub ce_p: *const u64,
    pub out: *mut u64,
    pub target: *const i32,
    pub em: *const u8,
    pub n_bad: *mut u64,
    pub mant: u64,
    pub rows: u32,
    pub vbits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3CastSrc {
    pub ecols: *const u64,
    pub tcols: *const u64,
    pub gcols: *const u64,
    pub estride: u64,
    pub tstride: u64,
    pub gstride: u64,
    pub n_e: u64,
    pub n_t: u64,
    pub n_g: u64,
    pub tsh: u32,
    pub limbs: u32,
}

/// Oracle cell of each [`CastCol`] (by discriminant), `u64::MAX` if absent.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3CastDst {
    pub cells: *mut u64,
    pub off: [u64; 29],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZkmlTvB3LuSrc {
    pub kind: u32,
    pub k: u32,
    pub limbs: u32,
    pub res1: u32,
    pub sh_max: u32,
    pub w_q: u32,
    pub pad: [u32; 2],
    pub lg: [u32; 6],
    pub col: [u64; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LuTab {
    pub log_rows: u32,
    pub nsrc: u32,
    pub mult_cell: u64,
    pub src: *const ZkmlTvB3LuSrc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3Hn0Args {
    pub n: *const u64,
    pub q: *mut u64,
    pub q_lsb: *mut u64,
    pub r_lo: *mut u64,
    pub n_bad: *mut u64,
    pub qcap: u64,
    pub rbits: u32,
    pub cbits: u32,
    pub sh: u32,
    pub in_i64: u32,
    pub transpose: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3QleArgs {
    pub q_lsb: *const u64,
    pub is_sh0: *const u64,
    pub row_oh: *const u64,
    pub col_oh: *const u64,
    pub qle: *mut u64,
    pub toh: *mut u64,
    pub rows: u64,
    pub wbits: u32,
    pub bbits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LeafTerm {
    pub kind: u32,
    pub slot: u32,
    pub log_size: u32,
    pub top: u32,
    pub cell: u64,
    pub coef: [u64; 3],
    pub vals: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LeafPart {
    pub c: [u64; 3],
    pub t0: u32,
    pub t1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LeafLookup {
    pub k: u32,
    pub p0: u32,
    pub p1: u32,
    pub pad: u32,
    pub tag: u64,
    pub out: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LeafTable {
    pub log_rows: u32,
    pub width: u32,
    pub range: u32,
    pub slot: u32,
    pub tag: u64,
    pub rows: *const u64,
    pub mult_cell: u64,
    pub out: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZkmlTvB3LeafSpec {
    pub nlookup: u32,
    pub npart: u32,
    pub nterm: u32,
    pub ntable: u32,
    pub lookups: *const ZkmlTvB3LeafLookup,
    pub parts: *const ZkmlTvB3LeafPart,
    pub terms: *const ZkmlTvB3LeafTerm,
    pub tables: *const ZkmlTvB3LeafTable,
    pub nleaf: u64,
}

/// Opaque leaf plan (a C++ object owned by `b3_bzc_gpu.cu`).
#[repr(C)]
pub struct ZkmlTvB3LeafPlan {
    _opaque: [u8; 0],
    _pin: PhantomData<(*mut u8, std::marker::PhantomPinned)>,
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_b3_bzc_plan_create(st: *const ZkmlTvBzcStatement, out: *mut *mut ZkmlTvBzcPlan) -> c_int;
    fn zkml_tv_b3_bzc_plan_destroy(p: *mut ZkmlTvBzcPlan);
    fn zkml_tv_b3_bzc_work_bytes(p: *const ZkmlTvBzcPlan) -> usize;
    fn zkml_tv_b3_bzc_proof_words(p: *const ZkmlTvBzcPlan) -> c_int;
    fn zkml_tv_b3_bzc_round_degree(p: *const ZkmlTvBzcPlan, j: u32) -> c_int;
    fn zkml_tv_b3_bzc_prove_dev(p: *const ZkmlTvBzcPlan, io: *const ZkmlTvBzcDevIO, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_bzc_scrub_dev(work: *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_abi_layout(out: *mut u64, n: u32) -> c_int;
    fn zkml_tv_b3_dlogits_dev(a: *const ZkmlTvB3DlArgs, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_cast_expand_dev(s: *const ZkmlTvB3CastSrc, d: *const ZkmlTvB3CastDst, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_lu_mults_scratch(t: *const ZkmlTvB3LuTab, ntab: u32) -> usize;
    fn zkml_tv_b3_lu_mults_dev(
        cells: *mut u64,
        t: *const ZkmlTvB3LuTab,
        ntab: u32,
        scratch: *mut c_void,
        scratch_bytes: usize,
        n_bad: *mut u64,
        stream: *mut c_void,
    ) -> c_int;
    fn zkml_tv_b3_hn0_pack_dev(a: *const ZkmlTvB3Hn0Args, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_norm_qle_toh_dev(a: *const ZkmlTvB3QleArgs, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_lu_chal_dev(tx: *mut ZkmlTvZcTx, chal: *mut u64, stream: *mut c_void) -> c_int;
    fn zkml_tv_b3_leaf_plan_create(s: *const ZkmlTvB3LeafSpec, out: *mut *mut ZkmlTvB3LeafPlan) -> c_int;
    fn zkml_tv_b3_leaf_plan_destroy(p: *mut ZkmlTvB3LeafPlan);
    fn zkml_tv_b3_logup_leaves_dev(
        p: *const ZkmlTvB3LeafPlan,
        o0: *const u64,
        o1: *const u64,
        chal: *const u64,
        leaves: *mut u64,
        leaf_words: u64,
        stream: *mut c_void,
    ) -> c_int;
}

// ---- Field words (host side, public)

fn ewords(e: &E) -> [u64; 3] {
    let c = e.coords();
    [canon(c[0]), canon(c[1]), canon(c[2])]
}

fn word_of(v: i128) -> u64 {
    v.rem_euclid(i128::from(P)) as u64
}

#[cfg(feature = "cuda_kernels")]
fn e_of(w: &[u64]) -> Result<E, String> {
    if w.len() != 3 || w.iter().any(|&x| x >= P) {
        return Err(format!("{NAME_LEAF_GPU}: non-canonical value {w:?}"));
    }
    E::from_coords(&[B::from(w[0]), B::from(w[1]), B::from(w[2])]).ok_or_else(|| format!("{NAME_LEAF_GPU}: value {w:?}"))
}

fn u32_of(n: usize, what: &str) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{NAME_BZC_GPU}: {what} {n} past u32"))
}

// ---- The host statement

/// The statement 1 arm proves, kept for the host replay.
#[derive(Clone, Debug, PartialEq)]
pub enum ArmStatement {
    Bzc(BzcStatement),
    Deg5(ZcStatement),
}

impl ArmStatement {
    pub fn zc(&self) -> &ZcStatement {
        match self {
            ArmStatement::Bzc(s) => &s.zc,
            ArmStatement::Deg5(s) => s,
        }
    }

    /// The arm's own verifier on `ch` (the leading frames already absorbed).
    pub fn verify<F: FsChain>(&self, ch: &mut F, pf: &ZcProof) -> Result<ZcOut, String> {
        let r = match self {
            ArmStatement::Bzc(s) => verify_bzc(ch, s, pf),
            ArmStatement::Deg5(s) => verify_deg5_zc(ch, s, pf),
        };
        r.map_err(|e| format!("{NAME_BZC_GPU}: verifier: {}", e.why))
    }
}

/// 1 sparse addend read of a column atom (canonical words).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostRead {
    atom: u32,
    rot: u32,
    scale: u64,
    rows: Vec<u64>,
    vals: Vec<u64>,
}

/// The host arrays of 1 `ZkmlTvBzcStatement` in CSR order with the Rust
/// plan's round degrees and mask rounds. Built only by [`Self::from_bzc`]
/// and [`Self::from_deg5`].
#[derive(Clone, Debug, PartialEq)]
pub struct BzcHostStatement {
    k: usize,
    nf: usize,
    bind: u32,
    gate_mono: Vec<u32>,
    gate_weight: Vec<u32>,
    mono_fac: Vec<u32>,
    mono_coef: Vec<u64>,
    fac_atom: Vec<u32>,
    fac_exp: Vec<u32>,
    weights: Vec<u64>,
    atoms: Vec<AtomSpec>,
    reads: Vec<HostRead>,
    mask_round: Vec<u32>,
    degs: Vec<usize>,
    degs32: Vec<u32>,
    mask_oracle: u32,
    blocks: Vec<u64>,
    homes: Vec<u64>,
    frames: Vec<(Tag, Vec<u8>)>,
    arm: ArmStatement,
    proof_words: usize,
}

impl BzcHostStatement {
    /// A [`BzcStatement`] after the frames `pre` (for example the arm's
    /// `b3/cast_stmt` layout frame); `b3/bzc_stmt` follows them.
    pub fn from_bzc(st: &BzcStatement, pre: &[(Tag, Vec<u8>)]) -> Result<Self, String> {
        st.check()?;
        let mut reads = Vec::with_capacity(st.reads.len());
        for (a, r) in &st.reads {
            r.check(st.zc.k)?;
            reads.push(HostRead {
                atom: u32_of(*a, "read atom")?,
                rot: r.rot,
                scale: canon(r.coef().coords()[0]),
                rows: r.add.iter().map(|e| e.0).collect(),
                vals: r.add.iter().map(|e| word_of(e.1)).collect(),
            });
        }
        let last = (BZC_STMT, st.encode());
        Self::build(&st.zc, &st.weights, reads, pre, last, 0, ArmStatement::Bzc(st.clone()))
    }

    /// A bind-`Full` deg5 statement (every gate on `eq(tau, x)`) after `pre`;
    /// `tv/zc_stmt` follows them.
    pub fn from_deg5(st: &ZcStatement, pre: &[(Tag, Vec<u8>)]) -> Result<Self, String> {
        if st.bind != ZcBind::Full {
            return Err(format!("{NAME_BZC_GPU}: deg5 statement bound by {:?}, the GPU frame needs Full", st.bind));
        }
        let weights = vec![Weight::Eq; st.gates.len()];
        let last = (ZC_STMT, st.encode());
        Self::build(st, &weights, Vec::new(), pre, last, 1, ArmStatement::Deg5(st.clone()))
    }

    fn build(
        zc: &ZcStatement,
        weights: &[Weight],
        reads: Vec<HostRead>,
        pre: &[(Tag, Vec<u8>)],
        last: (Tag, Vec<u8>),
        bind: u32,
        arm: ArmStatement,
    ) -> Result<Self, String> {
        let plan = zc.resolve().map_err(|r| format!("{NAME_BZC_GPU}: {}", r.why))?;
        let (k, nf) = (zc.k, zc.nf);
        if k == 0 || k > BZ_KMAX || nf == 0 || nf > BZ_NF_MAX || zc.gates.is_empty() || zc.gates.len() > BZ_G_MAX {
            return Err(format!("{NAME_BZC_GPU}: k {k}, {nf} atoms, {} gates off the GPU limits", zc.gates.len()));
        }
        if weights.len() != zc.gates.len() {
            return Err(format!("{NAME_BZC_GPU}: {} weights for {} gates", weights.len(), zc.gates.len()));
        }
        if let Some(g) = zc.gates.iter().position(|g| g.sel.is_some()) {
            return Err(format!("{NAME_BZC_GPU}: gate {g} has a selector; the device path takes none"));
        }
        let (mut gate_mono, mut mono_fac) = (vec![0u32], vec![0u32]);
        let (mut mono_coef, mut fac_atom, mut fac_exp) = (Vec::new(), Vec::new(), Vec::new());
        for (g, gate) in zc.gates.iter().enumerate() {
            for m in &gate.terms {
                if m.pows.len() > BZ_FAC_PER_MONO {
                    return Err(format!("{NAME_BZC_GPU}: gate {g} monomial of {} factors", m.pows.len()));
                }
                mono_coef.extend(ewords(&m.coef));
                for &(a, e) in &m.pows {
                    if a >= nf || e == 0 {
                        return Err(format!("{NAME_BZC_GPU}: gate {g} factor ({a}, {e})"));
                    }
                    fac_atom.push(u32_of(a, "factor atom")?);
                    fac_exp.push(e);
                }
                mono_fac.push(u32_of(fac_atom.len(), "factors")?);
            }
            gate_mono.push(u32_of(mono_fac.len() - 1, "monomials")?);
        }
        if mono_fac.len() - 1 > BZ_M_MAX || fac_atom.len() > BZ_F_MAX {
            return Err(format!("{NAME_BZC_GPU}: {} monomials, {} factors off the GPU limits", mono_fac.len() - 1, fac_atom.len()));
        }
        let mut wts: Vec<u64> = Vec::new();
        let mut gate_weight = Vec::with_capacity(weights.len());
        for w in weights {
            let v = match w {
                Weight::Eq => 0,
                Weight::Low(m) => 1 + u64::from(*m),
            };
            let i = match wts.iter().position(|&u| u == v) {
                Some(i) => i,
                None => {
                    wts.push(v);
                    wts.len() - 1
                }
            };
            gate_weight.push(u32_of(i, "weight")?);
        }
        if wts.len() > BZ_W_MAX || reads.len() > BZ_R_MAX {
            return Err(format!("{NAME_BZC_GPU}: {} weights, {} reads off the GPU limits", wts.len(), reads.len()));
        }
        let mut frames: Vec<(Tag, Vec<u8>)> = pre.to_vec();
        frames.push(last);
        if frames.len() > BZ_FR_MAX {
            return Err(format!("{NAME_BZC_GPU}: {} frames, the plan takes {BZ_FR_MAX}", frames.len()));
        }
        for (t, b) in &frames {
            let tl = t.bytes().len();
            if tl == 0 || tl > BZ_TAG_MAX || 42 + tl + b.len() > BZ_FRAME_BYTES {
                return Err(format!("{NAME_BZC_GPU}: frame of a {tl}-byte tag and {} bytes off the GPU frame", b.len()));
            }
        }
        if plan.degs.len() != k || plan.degs.iter().any(|&d| !(BZ_DEG_MIN..=BZ_DEG_MAX).contains(&d)) {
            return Err(format!("{NAME_BZC_GPU}: round degrees {:?} off [{BZ_DEG_MIN}, {BZ_DEG_MAX}]", plan.degs));
        }
        let lay = &zc.layout;
        if lay.blocks.len() != k || lay.homes.len() != nf {
            return Err(format!("{NAME_BZC_GPU}: {} blocks, {} homes for k {k}, {nf} atoms", lay.blocks.len(), lay.homes.len()));
        }
        let proof_words = proof_words_len(&plan.degs, nf).ok_or_else(|| format!("{NAME_BZC_GPU}: proof length overflows"))?;
        Ok(BzcHostStatement {
            k,
            nf,
            bind,
            gate_mono,
            gate_weight,
            mono_fac,
            mono_coef,
            fac_atom,
            fac_exp,
            weights: wts,
            atoms: lay.atom_specs(k),
            reads,
            mask_round: (0..nf).map(|a| plan.t_of(a) as u32).collect(),
            degs32: plan.degs.iter().map(|&d| d as u32).collect(),
            degs: plan.degs.clone(),
            mask_oracle: lay.oracle,
            blocks: lay.blocks.clone(),
            homes: lay.homes.clone(),
            frames,
            arm,
            proof_words,
        })
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn nf(&self) -> usize {
        self.nf
    }

    pub fn degs(&self) -> &[usize] {
        &self.degs
    }

    pub fn proof_words(&self) -> usize {
        self.proof_words
    }

    pub fn atoms(&self) -> &[AtomSpec] {
        &self.atoms
    }

    pub fn arm(&self) -> &ArmStatement {
        &self.arm
    }

    /// The frames the arm absorbs before its statement frame.
    pub fn pre_frames(&self) -> &[(Tag, Vec<u8>)] {
        &self.frames[..self.frames.len() - 1]
    }

    /// Every frame the device absorbs, the statement frame last.
    pub fn frames(&self) -> &[(Tag, Vec<u8>)] {
        &self.frames
    }
}

/// The pre frames, the arm verifier on `ch`, then the host chain must equal
/// the device chain `dev`.
pub fn replay_on_host_chain<F: FsChain>(ch: &mut F, h: &BzcHostStatement, pf: &ZcProof, dev: &ZcTxState) -> Result<ZcOut, String> {
    for (t, b) in h.pre_frames() {
        ch.absorb(*t, b);
    }
    let out = h.arm.verify(ch, pf)?;
    match ch.tx_state() {
        Some((s, idx)) if s == dev.s && idx == dev.idx => Ok(out),
        _ => Err(format!("{NAME_BZC_GPU}: host chain after sc/finals differs from the device chain")),
    }
}

// ---- The device plan

/// Work and scratch scrubs that failed (sticky, process-wide).
#[cfg(feature = "cuda_kernels")]
static BZ_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "cuda_kernels")]
pub fn bzc_scrub_failures() -> u64 {
    BZ_SCRUB_FAILURES.load(Ordering::Relaxed)
}

#[cfg(feature = "cuda_kernels")]
fn sync0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes stream 0; no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{NAME_BZC_GPU}::{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

/// The launch code, then the stream sync; a pending error is cleared.
#[cfg(feature = "cuda_kernels")]
fn launched(site: &str, rc: c_int) -> Result<(), String> {
    let ran = sync0(site);
    if rc != 0 || ran.is_err() {
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        let mut why = vec![format!("{} (rc={rc})", bzc_err_name(rc))];
        why.extend(ran.err());
        return Err(format!("{site}: refused: {}", why.join("; ")));
    }
    Ok(())
}

/// R-SC3 zeroing of `bytes` at `ptr` on stream 0, then a drain.
#[cfg(feature = "cuda_kernels")]
fn scrub_dev(ptr: *mut c_void, bytes: usize, site: &str) -> Result<(), String> {
    let _ = crate::gpu1to1::k2_ffi::clear_error();
    // SAFETY: the caller owns `bytes` of live device memory at `ptr`.
    let rc = unsafe { zkml_tv_b3_bzc_scrub_dev(ptr, bytes, null_mut()) };
    let ran = sync0(site);
    if rc != 0 || ran.is_err() {
        BZ_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
        let _ = crate::gpu1to1::k2_ffi::clear_error();
        return Err(format!("{site}: scrub failed ({}, rc={rc})", bzc_err_name(rc)));
    }
    Ok(())
}

/// Owns the C++ plan; destroyed after stream 0 drains.
#[cfg(feature = "cuda_kernels")]
struct BzcPlanHandle(*mut ZkmlTvBzcPlan);

#[cfg(feature = "cuda_kernels")]
impl Drop for BzcPlanHandle {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        if sync0("plan drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        // SAFETY: `self.0` came from `zkml_tv_b3_bzc_plan_create` and is freed once.
        unsafe { zkml_tv_b3_bzc_plan_destroy(self.0) };
        self.0 = null_mut();
    }
}

/// A ready bzc plan with its secret work and public proof buffers. It
/// borrows the oracle buffers the plan reads for its whole life.
#[cfg(feature = "cuda_kernels")]
pub struct BzcPlanDev<'a> {
    plan: BzcPlanHandle,
    work: A17DevBuf<u64>,
    proof: A17DevBuf<u64>,
    work_bytes: usize,
    k: usize,
    nf: usize,
    degs: Vec<usize>,
    _oracles: PhantomData<&'a A17DevBuf<u64>>,
}

#[cfg(feature = "cuda_kernels")]
impl<'a> BzcPlanDev<'a> {
    /// The plan of `h` over `oracles`: 1 secret buffer per oracle id, the
    /// mask oracle included.
    pub fn new(h: &BzcHostStatement, oracles: &[ZcDevOracle<'a>]) -> Result<Self, String> {
        for (i, o) in oracles.iter().enumerate() {
            if oracles[..i].iter().any(|p| p.oracle == o.oracle) {
                return Err(format!("{NAME_BZC_GPU}: oracle {} supplied twice", o.oracle));
            }
            if !o.cells.is_secret() {
                return Err(format!("{NAME_BZC_GPU}: oracle {} buffer is not secret (R-SC3)", o.oracle));
            }
            if o.cells.is_empty() {
                return Err(format!("{NAME_BZC_GPU}: oracle {} buffer is empty", o.oracle));
            }
        }
        let find = |id: u32| {
            oracles.iter().find(|o| o.oracle == id).ok_or_else(|| format!("{NAME_BZC_GPU}: oracle {id} not supplied"))
        };
        let inside = |what: String, at: u64, n: u64, cells: usize| {
            if n == 0 || at % n != 0 || at.checked_add(n).is_none_or(|e| e > cells as u64) {
                return Err(format!("{NAME_BZC_GPU}: {what} [{at}, +{n}) off a {cells}-cell oracle or unaligned"));
            }
            Ok(())
        };
        let mask = find(h.mask_oracle)?;
        let mut atoms = Vec::with_capacity(h.nf);
        for (a, s) in h.atoms.iter().enumerate() {
            let o = find(s.oracle)?;
            let n = 1u64.checked_shl(s.log_size).unwrap_or(0);
            if s.log_size as usize > h.k {
                return Err(format!("{NAME_BZC_GPU}: atom {a} of 2^{} cells above 2^{}", s.log_size, h.k));
            }
            inside(format!("atom {a}"), s.offset, n, o.cells.len())?;
            atoms.push(ZkmlTvBzcAtom {
                base: o.cells.as_ptr(),
                offset: s.offset,
                ncells: o.cells.len() as u64,
                oracle: s.oracle,
                log_size: s.log_size as u8,
                pad: [0; 3],
            });
        }
        for (j, (&b, &d)) in h.blocks.iter().zip(&h.degs).enumerate() {
            inside(format!("round block {j}"), b, Kc2HostStatement::block_cells(d), mask.cells.len())?;
        }
        for (a, &at) in h.homes.iter().enumerate() {
            inside(format!("home group {a}"), at, 4, mask.cells.len())?;
        }
        let reads: Vec<ZkmlTvBzcRead> = h
            .reads
            .iter()
            .map(|r| ZkmlTvBzcRead {
                atom: r.atom,
                rot: r.rot,
                nadd: r.rows.len() as u64,
                scale: r.scale,
                rows: if r.rows.is_empty() { null() } else { r.rows.as_ptr() },
                vals: if r.vals.is_empty() { null() } else { r.vals.as_ptr() },
            })
            .collect();
        let frames: Vec<ZkmlTvBzcFrame> = h
            .frames
            .iter()
            .map(|(t, b)| ZkmlTvBzcFrame {
                tag: t.bytes().as_ptr(),
                tag_len: t.bytes().len() as u64,
                payload: if b.is_empty() { null() } else { b.as_ptr() },
                len: b.len() as u64,
            })
            .collect();
        let nfac = h.fac_atom.len();
        let stmt = ZkmlTvBzcStatement {
            k: u32_of(h.k, "k")?,
            nf: u32_of(h.nf, "nf")?,
            ngates: u32_of(h.gate_weight.len(), "ngates")?,
            nmono: u32_of(h.mono_fac.len() - 1, "nmono")?,
            nfac: u32_of(nfac, "nfac")?,
            nweight: u32_of(h.weights.len(), "nweight")?,
            nread: u32_of(reads.len(), "nread")?,
            nframe: u32_of(frames.len(), "nframe")?,
            bind: h.bind,
            pad: 0,
            gate_mono: h.gate_mono.as_ptr(),
            gate_weight: h.gate_weight.as_ptr(),
            mono_fac: h.mono_fac.as_ptr(),
            mono_coef: if h.mono_coef.is_empty() { null() } else { h.mono_coef.as_ptr() },
            fac_atom: if nfac == 0 { null() } else { h.fac_atom.as_ptr() },
            fac_exp: if nfac == 0 { null() } else { h.fac_exp.as_ptr() },
            weights: h.weights.as_ptr(),
            atoms: atoms.as_ptr(),
            reads: if reads.is_empty() { null() } else { reads.as_ptr() },
            mask_round: h.mask_round.as_ptr(),
            degs: h.degs32.as_ptr(),
            mask_cells: mask.cells.as_ptr(),
            nmask: mask.cells.len() as u64,
            mask_oracle: u64::from(h.mask_oracle),
            blocks: h.blocks.as_ptr(),
            homes: h.homes.as_ptr(),
            frames: frames.as_ptr(),
        };
        let mut raw: *mut ZkmlTvBzcPlan = null_mut();
        // SAFETY: every array in `stmt` has the length its count says (built
        // by `BzcHostStatement::build`), and each pointer is live for the call.
        let rc = unsafe { zkml_tv_b3_bzc_plan_create(&stmt, &mut raw) };
        if rc != 0 || raw.is_null() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_BZC_GPU}: plan_create refused: {} (rc={rc})", bzc_err_name(rc)));
        }
        let plan = BzcPlanHandle(raw);
        // SAFETY: `plan.0` is a live plan.
        let words = unsafe { zkml_tv_b3_bzc_proof_words(plan.0) };
        if usize::try_from(words).ok() != Some(h.proof_words) {
            return Err(format!("{NAME_BZC_GPU}: plan proof words {words}, Rust plan owes {}", h.proof_words));
        }
        for (j, &d) in h.degs.iter().enumerate() {
            // SAFETY: `plan.0` is a live plan; `j < k`.
            let got = unsafe { zkml_tv_b3_bzc_round_degree(plan.0, j as u32) };
            if usize::try_from(got).ok() != Some(d) {
                return Err(format!("{NAME_BZC_GPU}: plan round {j} degree {got}, Rust plan owes {d}"));
            }
        }
        // SAFETY: `plan.0` is a live plan.
        let need = unsafe { zkml_tv_b3_bzc_work_bytes(plan.0) };
        let words8 = need.div_ceil(8);
        let work_bytes = words8.checked_mul(8).filter(|&b| b > 0);
        let work_bytes = work_bytes.ok_or_else(|| format!("{NAME_BZC_GPU}: plan reports {need} work bytes"))?;
        let work = A17DevBuf::<u64>::alloc(words8, true)?;
        if work.as_ptr() as usize & 255 != 0 {
            return Err(format!("{NAME_BZC_GPU}: work buffer not 256-byte aligned"));
        }
        let proof = A17DevBuf::<u64>::alloc(h.proof_words, false)?;
        Ok(BzcPlanDev { plan, work, proof, work_bytes, k: h.k, nf: h.nf, degs: h.degs.clone(), _oracles: PhantomData })
    }

    pub fn proof_words(&self) -> usize {
        self.proof.len()
    }

    pub fn work_bytes(&self) -> usize {
        self.work_bytes
    }

    pub fn degs(&self) -> &[usize] {
        &self.degs
    }

    /// 1 proof on the device chain `tx` (1 public state, moved to the state
    /// after `sc/finals`). Only the public proof words come back.
    pub fn prove_on(&mut self, tx: &mut A17DevBuf<ZkmlTvZcTx>) -> Result<ZcProof, String> {
        if !self.work.is_secret() {
            return Err(format!("{NAME_BZC_GPU}: work buffer is not secret (R-SC3)"));
        }
        if tx.len() != 1 || tx.is_secret() {
            return Err(format!("{NAME_BZC_GPU}: the chain buffer must be 1 public state"));
        }
        let idx0 = tx.read_one(0)?.idx;
        let want = zc_squeezes(self.k)
            .and_then(|n| idx0.checked_add(n))
            .ok_or_else(|| format!("{NAME_BZC_GPU}: chain index {idx0} cannot take the proof's squeezes"))?;
        // 0xFF.. is above p: a word the prover does not write is refused
        self.proof.memset_prefix(self.proof.len(), 0xFF)?;
        let io = ZkmlTvBzcDevIO {
            tx: tx.as_mut_ptr(),
            proof: self.proof.as_mut_ptr(),
            work: self.work.as_mut_ptr() as *mut c_void,
            work_bytes: self.work_bytes,
        };
        // SAFETY: the plan, the oracles it reads and the 3 io buffers are live.
        let rc = unsafe { zkml_tv_b3_bzc_prove_dev(self.plan.0, &io, null_mut()) };
        if let Err(e) = launched("bzc prove", rc) {
            let scrub = self.scrub_work();
            return Err(format!("{NAME_BZC_GPU}: {e}; {}", scrub.err().unwrap_or_else(|| "work scrubbed".into())));
        }
        let mut words = vec![0u64; self.proof.len()];
        self.proof.download_prefix(&mut words)?;
        let idx1 = tx.read_one(0)?.idx;
        if idx1 != want {
            return Err(format!("{NAME_BZC_GPU}: device chain at squeeze {idx1}, owed {want}"));
        }
        proof_from_words(&words, &self.degs, self.nf)
    }

    /// 1 proof from the state of `ch` (which does not move): the proof and
    /// the device chain state after `sc/finals`.
    pub fn prove_to_rust_proof<F: FsChain + ?Sized>(&mut self, ch: &F) -> Result<(ZcProof, ZcTxState), String> {
        let mut tx = A17DevBuf::<ZkmlTvZcTx>::alloc(1, false)?;
        tx.upload_prefix(&[ZcTxState::of_chain(ch)?.to_ffi()])?;
        let pf = self.prove_on(&mut tx)?;
        Ok((pf, ZcTxState::from_ffi(&tx.read_one(0)?)))
    }

    /// R-SC3: zero the whole work buffer on stream 0, then drain the stream.
    fn scrub_work(&mut self) -> Result<(), String> {
        scrub_dev(self.work.as_mut_ptr() as *mut c_void, self.work_bytes, "bzc work")
    }

    /// Fill the work with `byte` (gate tests: the prover must zero it).
    #[cfg(any(test, feature = "test-support"))]
    pub fn poison_work_for_gate_test(&mut self, byte: u8) -> Result<(), String> {
        self.work.memset_prefix(self.work.len(), byte)
    }

    /// Whether every work byte is 0 (gate tests only; absent from record builds).
    #[cfg(any(test, feature = "test-support"))]
    pub fn work_is_zero_for_gate_test(&self) -> Result<bool, String> {
        let mut w = vec![1u64; self.work.len()];
        self.work.download_secret_for_gate_test(&mut w)?;
        Ok(w.iter().all(|&x| x == 0))
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for BzcPlanDev<'_> {
    fn drop(&mut self) {
        if sync0("drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        let _ = self.scrub_work();
    }
}

/// 1 GPU proof of `h` from the state of `ch`; `ch` then takes the arm's
/// frames and verifier, so it ends where the CPU prover's chain ends.
#[cfg(feature = "cuda_kernels")]
pub fn prove_bzc_gpu<F: FsChain>(ch: &mut F, h: &BzcHostStatement, oracles: &[ZcDevOracle<'_>]) -> Result<(ZcProof, ZcOut), String> {
    let mut dev = BzcPlanDev::new(h, oracles)?;
    let (pf, tx) = dev.prove_to_rust_proof(&*ch)?;
    drop(dev);
    let out = replay_on_host_chain(ch, h, &pf, &tx)?;
    Ok((pf, out))
}

// ---- Packers

/// A device range `[at, at + n)` of `len` cells, as a pointer.
#[cfg(feature = "cuda_kernels")]
fn range_ok(what: &str, at: usize, n: usize, len: usize) -> Result<(), String> {
    match at.checked_add(n) {
        Some(e) if e <= len => Ok(()),
        _ => Err(format!("{NAME_HEAD_PACK_GPU}: {what} [{at}, +{n}) off a {len}-cell buffer")),
    }
}

#[cfg(feature = "cuda_kernels")]
fn secret(what: &str, b: &A17DevBuf<u64>) -> Result<(), String> {
    if b.is_secret() { Ok(()) } else { Err(format!("{NAME_HEAD_PACK_GPU}: {what} buffer is not secret (R-SC3)")) }
}

/// A public refusal counter on device.
#[cfg(feature = "cuda_kernels")]
fn counter() -> Result<A17DevBuf<u64>, String> {
    let mut c = A17DevBuf::<u64>::alloc(1, false)?;
    c.memset_prefix(1, 0)?;
    Ok(c)
}

/// The `dlogits` inputs: `ce_p` cells `[ce_p_at, + rows 2^vbits)` (canonical,
/// in `[0, 2^24]`), 1 public target id per row (`< 0`: none), 1 loss mask
/// byte per row; `dlogits[s, v] = em[s] mant (ce_p[s, v] - [v = target[s]] 2^24)`.
#[cfg(feature = "cuda_kernels")]
pub struct DlogitsDev<'b> {
    pub ce_p: &'b A17DevBuf<u64>,
    pub ce_p_at: usize,
    pub targets: &'b A17DevBuf<i32>,
    pub em: &'b A17DevBuf<u8>,
    pub mant: u64,
    pub rows: u32,
    pub vbits: u32,
}

/// `dlogits` into `out` from cell `out_at`; returns the count of `ce_p`
/// cells above `2^24` (0 on an honest input).
#[cfg(feature = "cuda_kernels")]
pub fn dlogits_gpu(a: &DlogitsDev<'_>, out: &mut A17DevBuf<u64>, out_at: usize) -> Result<u64, String> {
    if a.vbits > 24 || a.rows == 0 || a.mant >= P {
        return Err(format!("{NAME_HEAD_PACK_GPU}: dlogits shape {} x 2^{} or mant {}", a.rows, a.vbits, a.mant));
    }
    let n = (a.rows as usize) << a.vbits;
    secret("ce_p", a.ce_p)?;
    secret("dlogits", out)?;
    range_ok("ce_p", a.ce_p_at, n, a.ce_p.len())?;
    range_ok("dlogits", out_at, n, out.len())?;
    range_ok("targets", 0, a.rows as usize, a.targets.len())?;
    range_ok("loss mask", 0, a.rows as usize, a.em.len())?;
    let mut bad = counter()?;
    let args = ZkmlTvB3DlArgs {
        ce_p: a.ce_p.as_ptr().wrapping_add(a.ce_p_at),
        out: out.as_mut_ptr().wrapping_add(out_at),
        target: a.targets.as_ptr(),
        em: a.em.as_ptr(),
        n_bad: bad.as_mut_ptr(),
        mant: a.mant,
        rows: a.rows,
        vbits: a.vbits,
    };
    // SAFETY: every range was checked against its live buffer above.
    let rc = unsafe { zkml_tv_b3_dlogits_dev(&args, null_mut()) };
    launched("dlogits", rc)?;
    bad.read_one(0)
}

/// 1 `bwd_cast_b3` SoA output on device (canonical words, secret): element
/// columns `(code, oh, l_top, h_top)` at 1 limb or `(code, oh, l_lo, l_top,
/// h_lo, h_top)` at 2 at `estride`, the tile columns in [`CastCol::TILE_1L`]
/// order (then `L1`, `Ineg` at 2 limbs) at `tstride`, the row columns
/// `(EFloor, RowNz)` at `gstride`.
#[cfg(feature = "cuda_kernels")]
pub struct CastSrcDev<'b> {
    pub elem: &'b A17DevBuf<u64>,
    pub tile: &'b A17DevBuf<u64>,
    pub row: &'b A17DevBuf<u64>,
    pub estride: usize,
    pub tstride: usize,
    pub gstride: usize,
}

/// Every committed column of 1 cast site into its oracle cells: the copies,
/// then `Lo`, `Hi`, `M0` from the code and `t_b`.
#[cfg(feature = "cuda_kernels")]
pub fn cast_expand_gpu(lay: &B1K17Layout, src: &CastSrcDev<'_>, cells: &mut A17DevBuf<u64>) -> Result<(), String> {
    lay.check()?;
    let s = lay.shape;
    let two = s.limbs == Limbs::Two;
    let (k, kb, rb) = (s.k(), s.kb(), s.rbits as usize);
    let (n_e, n_t, n_g) = (1usize << k, 1usize << kb, 1usize << rb);
    let (nel, ntc) = if two { (6, 18) } else { (4, 16) };
    secret("cells", cells)?;
    for (what, b) in [("element", src.elem), ("tile", src.tile), ("row", src.row)] {
        secret(what, b)?;
    }
    if src.estride < n_e || src.tstride < n_t || src.gstride < n_g {
        return Err(format!("{NAME_HEAD_PACK_GPU}: cast strides below 2^{k}, 2^{kb}, 2^{rb}"));
    }
    let span = |what: &str, stride: usize, ncol: usize, n: usize| {
        stride
            .checked_mul(ncol - 1)
            .and_then(|a| a.checked_add(n))
            .ok_or_else(|| format!("{NAME_HEAD_PACK_GPU}: {what} stride {stride} x {ncol} columns past usize"))
    };
    range_ok("element source", 0, span("element source", src.estride, nel, n_e)?, src.elem.len())?;
    range_ok("tile source", 0, span("tile source", src.tstride, ntc, n_t)?, src.tile.len())?;
    range_ok("row source", 0, span("row source", src.gstride, 2, n_g)?, src.row.len())?;
    let mut off = [u64::MAX; 29];
    for c in s.cols() {
        let at = lay.col_offset(c).ok_or_else(|| format!("{NAME_HEAD_PACK_GPU}: no column {c:?}"))?;
        range_ok(&format!("column {c:?}"), at as usize, 1usize << c.log_size(&s), cells.len())?;
        off[c as usize] = at;
    }
    let a = ZkmlTvB3CastSrc {
        ecols: src.elem.as_ptr(),
        tcols: src.tile.as_ptr(),
        gcols: src.row.as_ptr(),
        estride: src.estride as u64,
        tstride: src.tstride as u64,
        gstride: src.gstride as u64,
        n_e: n_e as u64,
        n_t: n_t as u64,
        n_g: n_g as u64,
        tsh: s.n_c,
        limbs: if two { 2 } else { 1 },
    };
    let d = ZkmlTvB3CastDst { cells: cells.as_mut_ptr(), off };
    // SAFETY: every source and destination range was checked above.
    let rc = unsafe { zkml_tv_b3_cast_expand_dev(&a, &d, null_mut()) };
    launched("cast expand", rc)
}

/// The device form of a tuple table, by its rows (not its name).
#[cfg(feature = "cuda_kernels")]
#[derive(Clone, Copy, Debug, PartialEq)]
enum LuKind {
    Bracket(Limbs),
    TypeFp8,
    Shift(Limbs),
    Pow,
    NormShift { mode: NormMode, w_q: u32 },
}

#[cfg(feature = "cuda_kernels")]
fn lu_kind(t: &TableSpec) -> Option<LuKind> {
    let m = t.mult;
    let cand = match t.tag {
        TAG_BRACKET_1L => Some((LuKind::Bracket(Limbs::One), bracket_table(Limbs::One, m))),
        TAG_BRACKET_2L => Some((LuKind::Bracket(Limbs::Two), bracket_table(Limbs::Two, m))),
        TAG_SHIFT_1L => Some((LuKind::Shift(Limbs::One), shift_table(Limbs::One, m))),
        TAG_SHIFT_2L => Some((LuKind::Shift(Limbs::Two), shift_table(Limbs::Two, m))),
        TAG_TYPE_FP8 => Some((LuKind::TypeFp8, type_fp8_table(m))),
        TAG_POW => Some((LuKind::Pow, pow_table(m))),
        _ => [NormMode::Res1, NormMode::L2, NormMode::L3].into_iter().find_map(|mode| {
            (0..64u32)
                .find(|&w_q| norm_shift_tag(mode, w_q) == t.tag)
                .map(|w_q| (LuKind::NormShift { mode, w_q }, norm_shift_table(mode, w_q, m)))
        }),
    };
    cand.filter(|(_, want)| want.tag == t.tag && want.table == t.table).map(|c| c.0)
}

#[cfg(feature = "cuda_kernels")]
fn single_atom(a: &Affine) -> Option<AtomSpec> {
    match a.terms.as_slice() {
        [Term::Atom(s, c)] if a.c.is_zero() && c.is_one() => Some(*s),
        _ => None,
    }
}

/// The device source of 1 lookup into a table of kind `kind`.
#[cfg(feature = "cuda_kernels")]
fn lu_src(l: &Lookup, kind: LuKind, oracle: u32, ncells: usize) -> Result<ZkmlTvB3LuSrc, String> {
    let bad = |why: &str| format!("{NAME_HEAD_PACK_GPU}: lookup {} into {kind:?}: {why}", l.name);
    let (dk, limbs, res1, sh_max, w_q, width) = match kind {
        LuKind::Bracket(Limbs::One) => (LU_KIND_BRACKET, 1, 0, 0, 0, 4),
        LuKind::Bracket(Limbs::Two) => (LU_KIND_BRACKET, 2, 0, 0, 0, 4),
        LuKind::TypeFp8 => (LU_KIND_TYPE_FP8, 0, 0, 0, 0, 2),
        LuKind::Shift(Limbs::One) => (LU_KIND_SHIFT, 1, 0, 0, 0, 4),
        LuKind::Shift(Limbs::Two) => (LU_KIND_SHIFT, 2, 0, 0, 0, 5),
        LuKind::Pow => (LU_KIND_POW, 0, 0, 0, 0, 3),
        LuKind::NormShift { mode, w_q } => {
            let sh = u32::try_from(mode.sh_max()).map_err(|_| bad("shift cap"))?;
            (LU_KIND_NORM_SHIFT, 0, u32::from(mode == NormMode::Res1), sh, w_q, 6)
        }
    };
    if l.parts.len() != width || l.k > BZ_KMAX {
        return Err(bad(&format!("{} parts on 2^{} rows", l.parts.len(), l.k)));
    }
    let mut cols: Vec<AtomSpec> = Vec::with_capacity(6);
    for (i, p) in l.parts.iter().enumerate() {
        if let Some(s) = single_atom(p) {
            cols.push(s);
        } else if kind == LuKind::Bracket(Limbs::One) && i == 3 {
            // the 1-limb hi part is lo + l_top + h_top
            let sum: Option<Vec<AtomSpec>> = p
                .terms
                .iter()
                .map(|t| match t {
                    Term::Atom(s, c) if c.is_one() => Some(*s),
                    _ => None,
                })
                .collect();
            match sum {
                Some(v) if p.c.is_zero() && v.len() == 3 && v[0] == cols[2] => cols.extend_from_slice(&v[1..]),
                _ => return Err(bad("hi part off lo + l_top + h_top")),
            }
        } else {
            return Err(bad(&format!("part {i} is not 1 atom")));
        }
    }
    let mut s = ZkmlTvB3LuSrc { kind: dk, k: l.k as u32, limbs, res1, sh_max, w_q, ..Default::default() };
    for (j, a) in cols.iter().enumerate() {
        if a.oracle != oracle || a.log_size as usize > l.k {
            return Err(bad(&format!("atom {a:?} off oracle {oracle} or above 2^{}", l.k)));
        }
        range_ok(&format!("lookup {} atom", l.name), a.offset as usize, 1usize << a.log_size, ncells)?;
        s.lg[j] = a.log_size;
        s.col[j] = a.offset;
    }
    Ok(s)
}

/// The tables [`lu_mults_gpu`] filled and the lookups it counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LuMultsReport {
    pub tables: usize,
    pub sources: usize,
    pub lookup_rows: u64,
    /// Range lookups and range tables left to the range-table pass.
    pub range_lookups: usize,
    pub range_tables: usize,
    /// Lookup rows whose tuple no table row holds (0 on an honest witness).
    pub n_bad: u64,
}

/// The multiplicities of every tuple table of `tables` into its cells on
/// `oracle` from the lookups of its tag: each lookup row counts on the lowest
/// table row holding its tuple. No address and no atomic depends on a cell.
#[cfg(feature = "cuda_kernels")]
pub fn lu_mults_gpu(cells: &mut A17DevBuf<u64>, oracle: u32, lookups: &[Lookup], tables: &[TableSpec]) -> Result<LuMultsReport, String> {
    secret("cells", cells)?;
    let mut rep = LuMultsReport::default();
    let mut groups: Vec<(u32, u64, Vec<ZkmlTvB3LuSrc>)> = Vec::new();
    for t in tables {
        t.check()?;
        if matches!(t.table, Table::Range24 { .. }) {
            rep.range_tables += 1;
            continue;
        }
        let kind = lu_kind(t).ok_or_else(|| format!("{NAME_HEAD_PACK_GPU}: table {} (tag {:#x}) has no device form", t.name, t.tag))?;
        let m = t.mult;
        if m.oracle != oracle || t.log_rows() > LU_LOG_ROWS_MAX {
            return Err(format!("{NAME_HEAD_PACK_GPU}: table {} multiplicities off oracle {oracle} or above 2^16 rows", t.name));
        }
        range_ok(&format!("table {} multiplicities", t.name), m.offset as usize, 1usize << t.log_rows(), cells.len())?;
        let srcs = lookups.iter().filter(|l| l.tag == t.tag).map(|l| lu_src(l, kind, oracle, cells.len())).collect::<Result<Vec<_>, _>>()?;
        if srcs.is_empty() {
            return Err(format!("{NAME_HEAD_PACK_GPU}: table {} has no lookup", t.name));
        }
        rep.sources += srcs.len();
        rep.lookup_rows += srcs.iter().map(|s| 1u64 << s.k).sum::<u64>();
        groups.push((t.log_rows() as u32, m.offset, srcs));
    }
    for l in lookups {
        l.check()?;
        if l.tag == TAG_RANGE24 {
            rep.range_lookups += 1;
        } else if !tables.iter().any(|t| t.tag == l.tag) {
            return Err(format!("{NAME_HEAD_PACK_GPU}: lookup {} into no table (tag {:#x})", l.name, l.tag));
        }
    }
    rep.tables = groups.len();
    if groups.is_empty() {
        return Ok(rep);
    }
    let tabs: Vec<ZkmlTvB3LuTab> = groups
        .iter()
        .map(|(lr, mc, s)| ZkmlTvB3LuTab { log_rows: *lr, nsrc: s.len() as u32, mult_cell: *mc, src: s.as_ptr() })
        .collect();
    let ntab = u32_of(tabs.len(), "tables")?;
    // SAFETY: `tabs` and every source array it points at are live.
    let need = unsafe { zkml_tv_b3_lu_mults_scratch(tabs.as_ptr(), ntab) };
    if need == 0 {
        return Err(format!("{NAME_HEAD_PACK_GPU}: lu_mults scratch refused the tables"));
    }
    let mut scratch = A17DevBuf::<u64>::alloc(need.div_ceil(8), true)?;
    let mut bad = counter()?;
    // SAFETY: the cells hold every multiplicity and source range (checked);
    // the scratch holds `need` bytes.
    let rc = unsafe {
        zkml_tv_b3_lu_mults_dev(
            cells.as_mut_ptr(),
            tabs.as_ptr(),
            ntab,
            scratch.as_mut_ptr() as *mut c_void,
            scratch.len() * 8,
            bad.as_mut_ptr(),
            null_mut(),
        )
    };
    if let Err(e) = launched("lu mults", rc) {
        let _ = scrub_dev(scratch.as_mut_ptr() as *mut c_void, scratch.len() * 8, "lu mults scratch");
        return Err(format!("{NAME_HEAD_PACK_GPU}: {e}"));
    }
    rep.n_bad = bad.read_one(0)?;
    Ok(rep)
}

/// The `HN0` input `normed_final` on device: `2^rbits x 2^cbits` values at
/// cell `at` (canonical words, or `int64` when `in_i64`), in the arm's
/// element order, or column-major when `transpose`.
#[cfg(feature = "cuda_kernels")]
pub struct Hn0Src<'b> {
    pub n: &'b A17DevBuf<u64>,
    pub at: usize,
    pub rbits: u32,
    pub in_i64: bool,
    pub transpose: bool,
}

/// The fixed-shift RNE of `HN0` into its `Q`, `QLsb`, `RLo` columns; returns
/// the count of inputs off `|n| <= 2^61` or with `|q|` above `Qcap`.
#[cfg(feature = "cuda_kernels")]
pub fn hn0_pack_gpu(lay: &BlockNormLayout, src: &Hn0Src<'_>, cells: &mut A17DevBuf<u64>) -> Result<u64, String> {
    lay.check()?;
    let s = lay.shape;
    let NormMode::FixedShift { sh, qcap } = s.mode else {
        return Err(format!("{NAME_HEAD_PACK_GPU}: HN0 pack on mode {:?}", s.mode));
    };
    let k = s.k();
    if src.rbits as usize > k || k > BZ_KMAX || qcap < 0 {
        return Err(format!("{NAME_HEAD_PACK_GPU}: HN0 of 2^{k} with {} row bits", src.rbits));
    }
    secret("cells", cells)?;
    secret("HN0 input", src.n)?;
    range_ok("HN0 input", src.at, 1usize << k, src.n.len())?;
    let col = |c: NormCol| -> Result<usize, String> {
        let at = lay.col_offset(c).ok_or_else(|| format!("{NAME_HEAD_PACK_GPU}: HN0 has no {c:?}"))? as usize;
        if c.log_size(&s) as usize != k {
            return Err(format!("{NAME_HEAD_PACK_GPU}: HN0 {c:?} not an element column"));
        }
        range_ok(&format!("HN0 {c:?}"), at, 1usize << k, cells.len())?;
        Ok(at)
    };
    let (q, lsb, rlo) = (col(NormCol::Q)?, col(NormCol::QLsb)?, col(NormCol::RLo)?);
    let mut bad = counter()?;
    let base = cells.as_mut_ptr();
    let a = ZkmlTvB3Hn0Args {
        n: src.n.as_ptr().wrapping_add(src.at),
        q: base.wrapping_add(q),
        q_lsb: base.wrapping_add(lsb),
        r_lo: base.wrapping_add(rlo),
        n_bad: bad.as_mut_ptr(),
        qcap: qcap as u64,
        rbits: src.rbits,
        cbits: k as u32 - src.rbits,
        sh,
        in_i64: u32::from(src.in_i64),
        transpose: u32::from(src.transpose),
        pad: 0,
    };
    // SAFETY: the input and the 3 output columns were checked above.
    let rc = unsafe { zkml_tv_b3_hn0_pack_dev(&a, null_mut()) };
    launched("HN0 pack", rc)?;
    bad.read_one(0)
}

/// The `bwd_norm_b3` one-hots of 1 norm site on device: `row_oh` 1 per row
/// at `row_at`, `col_oh` 1 per (block, element of a row) at `col_at`.
#[cfg(feature = "cuda_kernels")]
pub struct QleSrc<'b> {
    pub row_oh: &'b A17DevBuf<u64>,
    pub row_at: usize,
    pub col_oh: &'b A17DevBuf<u64>,
    pub col_at: usize,
}

/// `Qle = QLsb (1 - IsSh0)` and `TOh = row_oh col_oh` of 1 `L2` or `L3`
/// norm site into its cells (`QLsb`, `IsSh0` read from the cells).
#[cfg(feature = "cuda_kernels")]
pub fn norm_qle_toh_gpu(lay: &BlockNormLayout, src: &QleSrc<'_>, cells: &mut A17DevBuf<u64>) -> Result<(), String> {
    lay.check()?;
    let s = lay.shape;
    if !matches!(s.mode, NormMode::L2 | NormMode::L3) {
        return Err(format!("{NAME_HEAD_PACK_GPU}: Qle and TOh on mode {:?}", s.mode));
    }
    let (rb, nj, rib, nb) = ((s.nb + s.rib) as usize, s.nj as usize, s.rib, s.nb as usize);
    secret("cells", cells)?;
    secret("row one-hot", src.row_oh)?;
    secret("column one-hot", src.col_oh)?;
    range_ok("row one-hot", src.row_at, 1usize << rb, src.row_oh.len())?;
    range_ok("column one-hot", src.col_at, 1usize << (nb + nj), src.col_oh.len())?;
    let col = |c: NormCol| -> Result<(usize, u32), String> {
        let at = lay.col_offset(c).ok_or_else(|| format!("{NAME_HEAD_PACK_GPU}: norm has no {c:?}"))? as usize;
        let log = c.log_size(&s);
        range_ok(&format!("norm {c:?}"), at, 1usize << log, cells.len())?;
        Ok((at, log))
    };
    let (lsb, l1) = col(NormCol::QLsb)?;
    let (is0, l2) = col(NormCol::IsSh0)?;
    let (qle, l3) = col(NormCol::Qle)?;
    let (toh, l4) = col(NormCol::TOh)?;
    if [l1, l3, l4].iter().any(|&l| l as usize != rb + nj) || l2 as usize != rb {
        return Err(format!("{NAME_HEAD_PACK_GPU}: norm column sizes off 2^{} and 2^{rb}", rb + nj));
    }
    let base = cells.as_mut_ptr();
    let a = ZkmlTvB3QleArgs {
        q_lsb: base.wrapping_add(lsb),
        is_sh0: base.wrapping_add(is0),
        row_oh: src.row_oh.as_ptr().wrapping_add(src.row_at),
        col_oh: src.col_oh.as_ptr().wrapping_add(src.col_at),
        qle: base.wrapping_add(qle),
        toh: base.wrapping_add(toh),
        rows: 1u64 << rb,
        wbits: nj as u32,
        bbits: rib,
    };
    // SAFETY: every input and output range was checked above.
    let rc = unsafe { zkml_tv_b3_norm_qle_toh_dev(&a, null_mut()) };
    launched("norm Qle TOh", rc)
}

/// The engine outputs [`pack_head_bwd_gpu`] packs (`None`: already in the cells).
#[cfg(feature = "cuda_kernels")]
pub struct HeadPackSrc<'b> {
    /// `H2`, `H3`, `H4`, `H6`.
    pub casts: [Option<CastSrcDev<'b>>; 4],
    pub hn0: Option<Hn0Src<'b>>,
    /// `HN1`, `HN2`.
    pub qle: [Option<QleSrc<'b>>; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeadPackReport {
    pub casts: usize,
    pub hn0_bad: u64,
    pub norms: usize,
    pub mults: LuMultsReport,
}

/// The `O_head_bwd` pack on oracle 11: the cast columns, the `HN0` RNE, the
/// norm adapters, then every tuple-table multiplicity of the head.
#[cfg(feature = "cuda_kernels")]
pub fn pack_head_bwd_gpu(lay: &OHeadBwdLayout, src: &HeadPackSrc<'_>, cells: &mut A17DevBuf<u64>) -> Result<HeadPackReport, String> {
    let tables = lay.checked_tables()?;
    let mut rep = HeadPackReport::default();
    for (c, s) in lay.casts.iter().zip(&src.casts) {
        if let Some(s) = s {
            cast_expand_gpu(c, s, cells)?;
            rep.casts += 1;
        }
    }
    if let Some(h) = &src.hn0 {
        rep.hn0_bad = hn0_pack_gpu(&lay.norms[2], h, cells)?;
    }
    for (n, q) in lay.norms[..2].iter().zip(&src.qle) {
        if let Some(q) = q {
            norm_qle_toh_gpu(n, q, cells)?;
            rep.norms += 1;
        }
    }
    rep.mults = lu_mults_gpu(cells, ORACLE_HEAD_BWD, &lay.lookups()?, &tables)?;
    Ok(rep)
}

// ---- LogUp leaves

/// The LogUp challenges on device (public, 9 words).
#[cfg(feature = "cuda_kernels")]
pub struct LuChalDev {
    buf: A17DevBuf<u64>,
}

#[cfg(feature = "cuda_kernels")]
impl LuChalDev {
    pub fn from_host(lc: &LuChal) -> Result<Self, String> {
        let mut w = Vec::with_capacity(LU_CHAL_WORDS);
        for e in [lc.gamma, lc.mu, lc.beta] {
            w.extend(ewords(&e));
        }
        let mut buf = A17DevBuf::<u64>::alloc(LU_CHAL_WORDS, false)?;
        buf.upload_prefix(&w)?;
        Ok(LuChalDev { buf })
    }

    /// `b3/lu_gamma`, `b3/lu_mu`, `b3/lu_beta` squeezed on the device chain.
    pub fn squeeze_on(tx: &mut A17DevBuf<ZkmlTvZcTx>) -> Result<Self, String> {
        if tx.len() != 1 || tx.is_secret() {
            return Err(format!("{NAME_LEAF_GPU}: the chain buffer must be 1 public state"));
        }
        let mut buf = A17DevBuf::<u64>::alloc(LU_CHAL_WORDS, false)?;
        // SAFETY: `tx` holds 1 state and `buf` 9 words.
        let rc = unsafe { zkml_tv_b3_lu_chal_dev(tx.as_mut_ptr(), buf.as_mut_ptr(), null_mut()) };
        launched("LogUp challenges", rc)?;
        Ok(LuChalDev { buf })
    }

    pub fn to_host(&self) -> Result<LuChal, String> {
        let mut w = [0u64; LU_CHAL_WORDS];
        self.buf.download_prefix(&mut w)?;
        Ok(LuChal { gamma: e_of(&w[0..3])?, mu: e_of(&w[3..6])?, beta: e_of(&w[6..9])? })
    }
}

/// Owns the C++ leaf plan; destroyed after stream 0 drains.
#[cfg(feature = "cuda_kernels")]
struct LeafHandle(*mut ZkmlTvB3LeafPlan);

#[cfg(feature = "cuda_kernels")]
impl Drop for LeafHandle {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        if sync0("leaf plan drop").is_err() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
        }
        // SAFETY: `self.0` came from `zkml_tv_b3_leaf_plan_create` and is freed once.
        unsafe { zkml_tv_b3_leaf_plan_destroy(self.0) };
        self.0 = null_mut();
    }
}

/// `at + 2^log`, or an error where the shift or the sum leaves u64.
#[cfg(feature = "cuda_kernels")]
fn span_end(at: u64, log: u32, what: &str) -> Result<u64, String> {
    1u64.checked_shl(log)
        .and_then(|n| at.checked_add(n))
        .ok_or_else(|| format!("{NAME_LEAF_GPU}: {what} [{at}, +2^{log}) past u64"))
}

/// The leaves of a list of lookups and tables on up to 2 oracle slots:
/// the lookups' leaves first (row order), then the tables'.
#[cfg(feature = "cuda_kernels")]
pub struct LeafPlanDev {
    plan: LeafHandle,
    nleaf: u64,
    slots: Vec<u32>,
    need: Vec<u64>,
    lookup_at: Vec<u64>,
    table_at: Vec<u64>,
}

#[cfg(feature = "cuda_kernels")]
impl LeafPlanDev {
    /// `slots`: the 1 or 2 oracle ids the leaves read, in slot order.
    pub fn new(lookups: &[Lookup], tables: &[TableSpec], slots: &[u32]) -> Result<Self, String> {
        if slots.is_empty() || slots.len() > 2 || (slots.len() == 2 && slots[0] == slots[1]) {
            return Err(format!("{NAME_LEAF_GPU}: {} oracle slots, 1 or 2 distinct owed", slots.len()));
        }
        let slot_of = |o: u32| {
            slots.iter().position(|&s| s == o).map(|i| i as u32).ok_or_else(|| format!("{NAME_LEAF_GPU}: oracle {o} in no slot"))
        };
        let mut need = vec![0u64; slots.len()];
        let mut vals: Vec<Vec<u64>> = Vec::new();
        let mut rows: Vec<Vec<u64>> = Vec::new();
        let (mut terms, mut parts, mut lks, mut tbs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut lookup_at, mut table_at) = (Vec::new(), Vec::new());
        let mut at = 0u64;
        for l in lookups {
            l.check()?;
            if l.k > BZ_KMAX {
                return Err(format!("{NAME_LEAF_GPU}: lookup {} of 2^{} rows", l.name, l.k));
            }
            let p0 = u32_of(parts.len(), "parts")?;
            for a in &l.parts {
                let t0 = u32_of(terms.len(), "terms")?;
                for t in &a.terms {
                    let mut d = ZkmlTvB3LeafTerm { kind: 0, slot: 0, log_size: 0, top: 0, cell: 0, coef: [0; 3], vals: null() };
                    match t {
                        Term::Atom(s, c) => {
                            d.slot = slot_of(s.oracle)?;
                            let end = span_end(s.offset, s.log_size, "atom")?;
                            need[d.slot as usize] = need[d.slot as usize].max(end);
                            (d.kind, d.log_size, d.cell, d.coef) = (LEAF_ATOM, s.log_size, s.offset, ewords(c));
                        }
                        Term::Public { top, vals: v } => {
                            vals.push(v.iter().flat_map(ewords).collect());
                            (d.kind, d.top) = (LEAF_PUBLIC, *top);
                            d.vals = vals.last().expect("pushed").as_ptr();
                        }
                        Term::Scaled { col, top, coefs } => {
                            d.slot = slot_of(col.oracle)?;
                            let end = span_end(col.offset, col.log_size, "scaled column")?;
                            need[d.slot as usize] = need[d.slot as usize].max(end);
                            vals.push(coefs.iter().flat_map(ewords).collect());
                            (d.kind, d.top, d.cell) = (LEAF_SCALED, *top, col.offset);
                            d.vals = vals.last().expect("pushed").as_ptr();
                        }
                    }
                    terms.push(d);
                }
                parts.push(ZkmlTvB3LeafPart { c: ewords(&a.c), t0, t1: u32_of(terms.len(), "terms")? });
            }
            lks.push(ZkmlTvB3LeafLookup { k: l.k as u32, p0, p1: u32_of(parts.len(), "parts")?, pad: 0, tag: l.tag, out: at });
            lookup_at.push(at);
            at = span_end(at, l.k as u32, "lookup leaves")?;
        }
        for t in tables {
            t.check()?;
            let slot = slot_of(t.mult.oracle)?;
            let lr = t.log_rows();
            if lr > BZ_KMAX {
                return Err(format!("{NAME_LEAF_GPU}: table {} of 2^{lr} rows", t.name));
            }
            need[slot as usize] = need[slot as usize].max(span_end(t.mult.offset, lr as u32, "multiplicities")?);
            let (range, width, rp) = match &t.table {
                Table::Range24 { .. } => (1, 1, null()),
                Table::Tuple { width, .. } => {
                    rows.push((0..1usize << lr).flat_map(|i| t.row(i)).collect());
                    (0, *width as u32, rows.last().expect("pushed").as_ptr())
                }
            };
            tbs.push(ZkmlTvB3LeafTable { log_rows: lr as u32, width, range, slot, tag: t.tag, rows: rp, mult_cell: t.mult.offset, out: at });
            table_at.push(at);
            at = span_end(at, lr as u32, "table leaves")?;
        }
        let spec = ZkmlTvB3LeafSpec {
            nlookup: u32_of(lks.len(), "lookups")?,
            npart: u32_of(parts.len(), "parts")?,
            nterm: u32_of(terms.len(), "terms")?,
            ntable: u32_of(tbs.len(), "tables")?,
            lookups: if lks.is_empty() { null() } else { lks.as_ptr() },
            parts: if parts.is_empty() { null() } else { parts.as_ptr() },
            terms: if terms.is_empty() { null() } else { terms.as_ptr() },
            tables: if tbs.is_empty() { null() } else { tbs.as_ptr() },
            nleaf: at,
        };
        let mut raw: *mut ZkmlTvB3LeafPlan = null_mut();
        // SAFETY: every array of `spec` (and the value and row arrays its
        // entries point at) is live and holds the count it names.
        let rc = unsafe { zkml_tv_b3_leaf_plan_create(&spec, &mut raw) };
        if rc != 0 || raw.is_null() {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return Err(format!("{NAME_LEAF_GPU}: leaf plan refused: {} (rc={rc})", bzc_err_name(rc)));
        }
        Ok(LeafPlanDev { plan: LeafHandle(raw), nleaf: at, slots: slots.to_vec(), need, lookup_at, table_at })
    }

    /// The leaves of every lookup and table of `lay`, on oracle 11.
    pub fn of_head(lay: &OHeadBwdLayout) -> Result<Self, String> {
        Self::new(&lay.lookups()?, &lay.checked_tables()?, &lay.scope())
    }

    pub fn nleaf(&self) -> u64 {
        self.nleaf
    }

    /// Leaf index of lookup `i`'s row 0.
    pub fn lookup_at(&self) -> &[u64] {
        &self.lookup_at
    }

    /// Leaf index of table `i`'s row 0.
    pub fn table_at(&self) -> &[u64] {
        &self.table_at
    }
}

/// Every leaf of `plan` into `leaves` (secret, [`LEAF_WORDS`] per leaf);
/// `oracles[i]` holds the cells of slot `i`.
#[cfg(feature = "cuda_kernels")]
pub fn eval_logup_leaves_gpu(plan: &LeafPlanDev, oracles: &[&A17DevBuf<u64>], chal: &LuChalDev, leaves: &mut A17DevBuf<u64>) -> Result<(), String> {
    if oracles.len() != plan.slots.len() {
        return Err(format!("{NAME_LEAF_GPU}: {} oracle buffers for {} slots", oracles.len(), plan.slots.len()));
    }
    for (i, o) in oracles.iter().enumerate() {
        if !o.is_secret() || (o.len() as u64) < plan.need[i] {
            return Err(format!("{NAME_LEAF_GPU}: slot {i} buffer of {} cells (secret {}), the leaves read {}", o.len(), o.is_secret(), plan.need[i]));
        }
    }
    let words = plan.nleaf.checked_mul(LEAF_WORDS as u64).ok_or_else(|| format!("{NAME_LEAF_GPU}: leaf words overflow"))?;
    if !leaves.is_secret() || (leaves.len() as u64) < words {
        return Err(format!("{NAME_LEAF_GPU}: leaf buffer of {} words (secret {}), {words} owed", leaves.len(), leaves.is_secret()));
    }
    let o1 = oracles.get(1).map_or(null(), |b| b.as_ptr());
    // SAFETY: every cell the plan reads is inside its slot buffer (checked
    // against `need`), the leaves hold `words`, `chal` 9 words.
    let rc = unsafe {
        zkml_tv_b3_logup_leaves_dev(plan.plan.0, oracles[0].as_ptr(), o1, chal.buf.as_ptr(), leaves.as_mut_ptr(), leaves.len() as u64, null_mut())
    };
    launched("LogUp leaves", rc).map_err(|e| format!("{NAME_LEAF_GPU}: {e}"))
}

/// `sizeof` and `offsetof` words of the C structs (layout tests).
#[cfg(feature = "cuda_kernels")]
pub fn abi_layout_words() -> Vec<u64> {
    let mut w = vec![0u64; ABI_LAYOUT_WORDS];
    // SAFETY: host-only; writes at most `w.len()` words.
    let n = unsafe { zkml_tv_b3_abi_layout(w.as_mut_ptr(), w.len() as u32) };
    w.truncate(usize::try_from(n).unwrap_or(0).min(ABI_LAYOUT_WORDS));
    w
}

#[cfg(test)]
mod tests {
    #![cfg_attr(not(feature = "cuda_kernels"), allow(dead_code, unused_imports))]
    use super::*;
    use ark_ff::One;
    use std::mem::{offset_of, size_of};
    use std::sync::Arc;
    use zkml_reduction::fasr_next::b1_k17::bzc::AtomRead;
    use zkml_reduction::fasr_next::field::B;
    use zkml_reduction::fasr_next::fs::Blake3Chain;
    use zkml_reduction::goldilocks::lift;
    use zkml_reduction::tv::deg5_zc::prover::ZcMasks;
    use zkml_reduction::tv::deg5_zc::{Gate, MaskPlan, ZcLayout};
    use zkml_reduction::tv::SplitMix;

    const ROOT: Tag = Tag::new(b"b3/bzc_gpu_test_root");
    const DATA: u32 = 11;

    fn chain(label: &[u8]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"b3-bzc-gpu-test", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, label);
        ch
    }

    fn rnd(r: &mut SplitMix) -> B {
        B::from(r.below(P))
    }

    fn rnd_e(r: &mut SplitMix) -> E {
        E::from_coords(&[rnd(r), rnd(r), rnd(r)]).expect("3 coords")
    }

    fn put(dense: &mut Vec<u64>, at: u64, v: &[B]) {
        let at = at as usize;
        if dense.len() < at + v.len() {
            dense.resize(at + v.len(), 0);
        }
        for (i, x) in v.iter().enumerate() {
            dense[at + i] = canon(*x);
        }
    }

    fn put_masks(dense: &mut Vec<u64>, lay: &ZcLayout, m: &ZcMasks) {
        for (b, &at) in m.blocks.iter().zip(&lay.blocks) {
            put(dense, at, b);
        }
        for (h, &at) in m.homes.iter().zip(&lay.homes) {
            put(dense, at, &h[..]);
        }
    }

    /// Atoms: 0 a, 1 b, 2 c = a b, 3 s (bits), 4 u, 5 v (u with bit 0
    /// flipped: equal sums over the low bits), 6 the column a read rotates,
    /// 7 t = mant col[rot x] + add, 8 g (a top slice), 9 h = g a.
    struct Synth {
        st: BzcStatement,
        cols: Vec<Vec<B>>,
        masks: ZcMasks,
        nadd: usize,
        /// A full column `c = a b` the forged-cell control breaks.
        forge: usize,
    }

    fn synth(k: usize, seed: u64) -> Synth {
        let mut r = SplitMix(seed);
        let n = 1usize << k;
        let (m, rot, ltop) = (3u32.min(k as u32 - 1), 8u32.min(k as u32 - 1), 4usize.min(k - 1));
        let col = |r: &mut SplitMix| -> Vec<B> { (0..n).map(|_| rnd(r)).collect() };
        let (a, b) = (col(&mut r), col(&mut r));
        let c: Vec<B> = a.iter().zip(&b).map(|(x, y)| *x * *y).collect();
        let s: Vec<B> = (0..n).map(|_| B::from(r.below(2))).collect();
        let u = col(&mut r);
        let v: Vec<B> = (0..n).map(|x| u[x ^ 1]).collect();
        let w = col(&mut r);
        let mant: i128 = 8_421_505;
        let mut rows: Vec<u64> = (0..256).map(|_| r.below(n as u64)).collect();
        rows.sort_unstable();
        rows.dedup();
        let add: Vec<(u64, i128)> = rows.iter().enumerate().map(|(i, &x)| (x, if i % 3 == 0 { -(mant << 24) } else { i as i128 * 7 - 900 })).collect();
        let nadd = add.len();
        let read = AtomRead { rot, add: Arc::new(add), scale: mant };
        let sc = B::from(word_of(mant));
        let t: Vec<B> = (0..n).map(|x| sc * w[read.cell(k, x)] + B::from(word_of(read.add_at(x as u64)))).collect();
        let g: Vec<B> = (0..1usize << ltop).map(|_| rnd(&mut r)).collect();
        let h: Vec<B> = (0..n).map(|x| g[x >> (k - ltop)] * a[x]).collect();
        let cols = vec![a, b, c, s, u, v, w, t, g, h];
        let mut specs = Vec::new();
        let mut at = 0u64;
        for cl in &cols {
            let ln = cl.len() as u64;
            at = at.div_ceil(ln) * ln;
            specs.push(AtomSpec { oracle: DATA, offset: at, log_size: ln.trailing_zeros() });
            at += ln;
        }
        let one = E::one();
        let ce = rnd_e(&mut r);
        let three = lift(B::from(3u64));
        let gates = vec![
            Gate::new().term(one, &[(0, 1), (1, 1)]).term(-one, &[(2, 1)]),
            Gate::bit(3),
            Gate::new().term(ce, &[(0, 1), (1, 1), (3, 1)]).term(-ce, &[(2, 1), (3, 1)]),
            Gate::new().term(one, &[(4, 1)]).term(-one, &[(5, 1)]),
            Gate::new().term(one, &[(6, 1)]).term(-one, &[(7, 1)]),
            Gate::new().term(three, &[(8, 1), (0, 1)]).term(-three, &[(9, 1)]),
        ];
        let weights = vec![Weight::Eq, Weight::Eq, Weight::Eq, Weight::Low(m), Weight::Eq, Weight::Low((m + 2).min(k as u32))];
        let zc = ZcStatement::with_atoms(DATA, at, k, specs, gates, MaskPlan::Last).expect("statement");
        let st = BzcStatement::with_reads(zc, weights, vec![(6, read)]).expect("bzc statement");
        let plan = st.zc.resolve().expect("plan");
        let masks = ZcMasks::from_fn(&plan, st.zc.nf, || rnd(&mut r)).expect("masks");
        Synth { st, cols, masks, nadd, forge: 2 }
    }

    /// `3 tri + 8` atoms (77 at tri 23, the N12N14 arm's width; 128 at 40):
    /// tri triples a, b, c = a b under Eq, Low(m), Low(m + 2) in turn, then
    /// g (a top slice), h = g a_0, s (bits), q = a_1 b_1 s, u, v (u with bit
    /// 0 flipped), the column w a read rotates and t = mant w[rot x] + add.
    fn synth_wide(k: usize, tri: usize, seed: u64) -> Synth {
        let mut r = SplitMix(seed);
        let n = 1usize << k;
        let (m, rot, ltop) = (3u32.min(k as u32 - 1), 8u32.min(k as u32 - 1), 4usize.min(k - 1));
        let ws = [Weight::Eq, Weight::Low(m), Weight::Low((m + 2).min(k as u32))];
        let col = |r: &mut SplitMix| -> Vec<B> { (0..n).map(|_| rnd(r)).collect() };
        let one = E::one();
        let (mut cols, mut gates, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..tri {
            let (a, b) = (col(&mut r), col(&mut r));
            let c: Vec<B> = a.iter().zip(&b).map(|(x, y)| *x * *y).collect();
            cols.extend([a, b, c]);
            gates.push(Gate::new().term(one, &[(3 * i, 1), (3 * i + 1, 1)]).term(-one, &[(3 * i + 2, 1)]));
            weights.push(ws[i % 3]);
        }
        let o = 3 * tri;
        let g: Vec<B> = (0..1usize << ltop).map(|_| rnd(&mut r)).collect();
        let h: Vec<B> = (0..n).map(|x| g[x >> (k - ltop)] * cols[0][x]).collect();
        let s: Vec<B> = (0..n).map(|_| B::from(r.below(2))).collect();
        let q: Vec<B> = (0..n).map(|x| cols[3][x] * cols[4][x] * s[x]).collect();
        let u = col(&mut r);
        let v: Vec<B> = (0..n).map(|x| u[x ^ 1]).collect();
        let w = col(&mut r);
        let mant: i128 = 8_421_505;
        let mut rows: Vec<u64> = (0..256).map(|_| r.below(n as u64)).collect();
        rows.sort_unstable();
        rows.dedup();
        let add: Vec<(u64, i128)> = rows.iter().enumerate().map(|(i, &x)| (x, if i % 3 == 0 { -(mant << 24) } else { i as i128 * 7 - 900 })).collect();
        let nadd = add.len();
        let read = AtomRead { rot, add: Arc::new(add), scale: mant };
        let sc = B::from(word_of(mant));
        let t: Vec<B> = (0..n).map(|x| sc * w[read.cell(k, x)] + B::from(word_of(read.add_at(x as u64)))).collect();
        cols.extend([g, h, s, q, u, v, w, t]);
        let (three, ce) = (lift(B::from(3u64)), rnd_e(&mut r));
        gates.push(Gate::new().term(three, &[(o, 1), (0, 1)]).term(-three, &[(o + 1, 1)]));
        gates.push(Gate::bit(o + 2));
        gates.push(Gate::new().term(ce, &[(3, 1), (4, 1), (o + 2, 1)]).term(-ce, &[(o + 3, 1)]));
        gates.push(Gate::new().term(one, &[(o + 4, 1)]).term(-one, &[(o + 5, 1)]));
        gates.push(Gate::new().term(one, &[(o + 6, 1)]).term(-one, &[(o + 7, 1)]));
        weights.extend([ws[2], Weight::Eq, ws[1], ws[1], Weight::Eq]);
        let mut specs = Vec::new();
        let mut at = 0u64;
        for cl in &cols {
            let ln = cl.len() as u64;
            at = at.div_ceil(ln) * ln;
            specs.push(AtomSpec { oracle: DATA, offset: at, log_size: ln.trailing_zeros() });
            at += ln;
        }
        let zc = ZcStatement::with_atoms(DATA, at, k, specs, gates, MaskPlan::Last).expect("statement");
        let st = BzcStatement::with_reads(zc, weights, vec![(o + 6, read)]).expect("bzc statement");
        let plan = st.zc.resolve().expect("plan");
        let masks = ZcMasks::from_fn(&plan, st.zc.nf, || rnd(&mut r)).expect("masks");
        Synth { st, cols, masks, nadd, forge: o - 1 }
    }

    #[test]
    fn rust_struct_layouts_are_pinned() {
        assert_eq!(size_of::<ZkmlTvBzcAtom>(), 32);
        assert_eq!(offset_of!(ZkmlTvBzcAtom, oracle), 24);
        assert_eq!(size_of::<ZkmlTvBzcRead>(), 40);
        assert_eq!(offset_of!(ZkmlTvBzcRead, scale), 16);
        assert_eq!(size_of::<ZkmlTvBzcFrame>(), 32);
        assert_eq!(size_of::<ZkmlTvBzcStatement>(), 176);
        assert_eq!(offset_of!(ZkmlTvBzcStatement, frames), 168);
        assert_eq!(size_of::<ZkmlTvBzcDevIO>(), 32);
        assert_eq!(size_of::<ZkmlTvB3DlArgs>(), 56);
        assert_eq!(size_of::<ZkmlTvB3CastSrc>(), 80);
        assert_eq!(size_of::<ZkmlTvB3CastDst>(), 240);
        assert_eq!(size_of::<ZkmlTvB3LuSrc>(), 104);
        assert_eq!(size_of::<ZkmlTvB3LuTab>(), 24);
        assert_eq!(size_of::<ZkmlTvB3Hn0Args>(), 72);
        assert_eq!(size_of::<ZkmlTvB3QleArgs>(), 64);
        assert_eq!(size_of::<ZkmlTvB3LeafTerm>(), 56);
        assert_eq!(size_of::<ZkmlTvB3LeafPart>(), 32);
        assert_eq!(size_of::<ZkmlTvB3LeafLookup>(), 32);
        assert_eq!(size_of::<ZkmlTvB3LeafTable>(), 48);
        assert_eq!(size_of::<ZkmlTvB3LeafSpec>(), 56);
    }

    /// The Rust layout words in the order of `zkml_tv_b3_abi_layout`.
    fn rust_layout_words() -> Vec<u64> {
        let v = [
            size_of::<ZkmlTvZcTx>(),
            size_of::<ZkmlTvBzcAtom>(),
            offset_of!(ZkmlTvBzcAtom, oracle),
            size_of::<ZkmlTvBzcRead>(),
            offset_of!(ZkmlTvBzcRead, scale),
            offset_of!(ZkmlTvBzcRead, rows),
            size_of::<ZkmlTvBzcFrame>(),
            size_of::<ZkmlTvBzcStatement>(),
            offset_of!(ZkmlTvBzcStatement, gate_mono),
            offset_of!(ZkmlTvBzcStatement, mask_cells),
            offset_of!(ZkmlTvBzcStatement, nmask),
            offset_of!(ZkmlTvBzcStatement, frames),
            size_of::<ZkmlTvBzcDevIO>(),
            size_of::<ZkmlTvB3DlArgs>(),
            offset_of!(ZkmlTvB3DlArgs, mant),
            size_of::<ZkmlTvB3CastSrc>(),
            offset_of!(ZkmlTvB3CastSrc, tsh),
            size_of::<ZkmlTvB3CastDst>(),
            size_of::<ZkmlTvB3LuSrc>(),
            offset_of!(ZkmlTvB3LuSrc, lg),
            offset_of!(ZkmlTvB3LuSrc, col),
            size_of::<ZkmlTvB3LuTab>(),
            size_of::<ZkmlTvB3Hn0Args>(),
            offset_of!(ZkmlTvB3Hn0Args, rbits),
            size_of::<ZkmlTvB3QleArgs>(),
            size_of::<ZkmlTvB3LeafTerm>(),
            offset_of!(ZkmlTvB3LeafTerm, vals),
            size_of::<ZkmlTvB3LeafPart>(),
            size_of::<ZkmlTvB3LeafLookup>(),
            size_of::<ZkmlTvB3LeafTable>(),
            offset_of!(ZkmlTvB3LeafTable, rows),
            size_of::<ZkmlTvB3LeafSpec>(),
            offset_of!(ZkmlTvB3LeafSpec, nleaf),
        ];
        v.iter().map(|&x| x as u64).collect()
    }

    /// The host statement: CSR, first-use weights, reads at canonical
    /// words, frames in order; a selector gate and an unbound deg5 refused.
    #[test]
    fn host_statement_maps_the_bzc_statement() {
        let sy = synth(10, 7);
        let pre = vec![(Tag::new(b"b3/cast_stmt"), vec![5u8; 33])];
        let h = BzcHostStatement::from_bzc(&sy.st, &pre).expect("host statement");
        assert_eq!((h.k(), h.nf(), h.gate_weight.len(), h.weights.clone()), (10, 10, 6, vec![0, 4, 6]));
        assert_eq!(h.gate_weight, vec![0, 0, 0, 1, 0, 2]);
        assert_eq!(h.gate_mono, vec![0, 2, 4, 6, 8, 10, 12]);
        assert_eq!(h.frames.len(), 2);
        assert_eq!(h.frames[1], (BZC_STMT, sy.st.encode()));
        assert_eq!(h.reads.len(), 1);
        assert_eq!((h.reads[0].atom, h.reads[0].rot, h.reads[0].scale), (6, 8, 8_421_505));
        assert_eq!(h.reads[0].rows.len(), sy.nadd);
        assert!(h.reads[0].vals.iter().all(|&v| v < P));
        assert_eq!(h.proof_words, proof_words_len(&h.degs, 10).unwrap());
        assert_eq!(*h.degs.last().unwrap(), 7, "MaskPlan::Last round of degree 2 d + 1");
        let mut sel = sy.st.zc.clone();
        sel.gates[1].sel = Some(zkml_reduction::tv::deg5_zc::Selector::Prefix(5));
        assert!(BzcHostStatement::from_deg5(&sel, &[]).is_err(), "selector gate refused");
        let mut kc2 = sy.st.zc.clone();
        kc2.bind = ZcBind::Kc2;
        assert!(BzcHostStatement::from_deg5(&kc2, &[]).is_err(), "Kc2 bind refused");
        let long = vec![(Tag::new(b"b3/cast_stmt"), vec![0u8; BZ_FRAME_BYTES])];
        assert!(BzcHostStatement::from_bzc(&sy.st, &long).is_err(), "frame past 256 KiB refused");
    }

    #[cfg(feature = "cuda_kernels")]
    mod dev {
        use super::*;
        use std::collections::HashMap;
        use std::time::Instant;
        use zkml_reduction::fasr_next::b1_k17::bzc::prover::prove_bzc;
        use zkml_reduction::fasr_next::b1_k17::prover::CastWitness;
        use zkml_reduction::fasr_next::b1_k17::reference::plan as cast_plan;
        use zkml_reduction::fasr_next::b1_k17::{AtomKey, B1K17Proof, GridSrc, CAST_STMT};
        use zkml_reduction::fasr_next::block_rne_norm::reference::plan as norm_plan;
        use zkml_reduction::fasr_next::block_rne_norm::{BlockNormProof, NORM_STMT};
        use zkml_reduction::fasr_next::msc::CellSource;
        use zkml_reduction::fasr_next::nonneg_div::prover as div_pr;
        use zkml_reduction::fasr_next::nonneg_div::{NonnegDivProof, DIV_STMT};
        use zkml_reduction::tv::deg5_zc::prover::check_closings;
        use zkml_reduction::tv::head_bwd_oracle::prover as head_pr;
        use zkml_reduction::tv::head_bwd_oracle::{
            verify_head_bwd, HeadArm, HeadInput, HeadInputs, HeadMap, HeadShapes, HeadSlot, OHeadBwdProof, HEAD_STMT,
            NANO_DLOGITS_SCALE,
        };
        use crate::tv::deg5_zc_gpu::proof_to_words;

        fn gpu_present() -> bool {
            // SAFETY: no arguments; reports whether a CUDA device answers.
            let has = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
            if !has {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
                assert!(std::env::var_os("TV_REQUIRE_GPU").is_none(), "TV_REQUIRE_GPU set, no CUDA device");
                eprintln!("TV_B3_BZC_GPU SKIP no CUDA device");
            }
            has
        }

        fn ms(t: Instant) -> f64 {
            t.elapsed().as_secs_f64() * 1e3
        }

        fn median(mut v: Vec<f64>) -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            v[v.len() / 2]
        }

        fn upload(dense: &[u64]) -> A17DevBuf<u64> {
            let mut b = A17DevBuf::<u64>::alloc(dense.len(), true).expect("alloc");
            b.upload_prefix(dense).expect("upload");
            b
        }

        fn download(b: &A17DevBuf<u64>) -> Vec<u64> {
            let mut v = vec![0u64; b.len()];
            b.download_secret_for_gate_test(&mut v).expect("download");
            v
        }

        struct Dense<'a>(&'a [u64]);

        impl CellSource for Dense<'_> {
            fn cell(&self, _oracle: u32, idx: u64) -> B {
                B::from(self.0.get(idx as usize).copied().unwrap_or(0))
            }
        }

        #[test]
        fn c_struct_layouts_equal_the_rust_mirrors() {
            let c = abi_layout_words();
            assert_eq!(c.len(), ABI_LAYOUT_WORDS, "C reports every layout word");
            assert_eq!(c, rust_layout_words(), "sizeof and offsetof equal on both sides");
            println!("ABI_LAYOUT {} words equal", c.len());
        }

        /// GPU words equal `prove_bzc`, the chains equal, `verify_bzc`
        /// accepts, the work is 0 after; a tampered round and a tampered cell
        /// are refused; median GPU time over `reps`.
        fn bzc_parity(k: usize, reps: usize) {
            bzc_parity_on(k, synth(k, 0xB3B2_0000 + k as u64), reps);
        }

        fn bzc_parity_on(k: usize, sy: Synth, reps: usize) {
            if !gpu_present() {
                return;
            }
            let st = &sy.st;
            let mut dense = Vec::new();
            for (c, s) in sy.cols.iter().zip(st.zc.layout.atom_specs(k)) {
                put(&mut dense, s.offset, c);
            }
            put_masks(&mut dense, &st.zc.layout, &sy.masks);
            let pre = vec![(CAST_STMT, vec![0x5Au8; 333])];
            let h = BzcHostStatement::from_bzc(st, &pre).expect("host statement");
            let ch0 = chain(b"synth");
            let mut cpu = ch0.clone();
            for (t, b) in &pre {
                cpu.absorb(*t, b);
            }
            let t = Instant::now();
            let want = prove_bzc(&mut cpu, st, &sy.cols, &sy.masks).expect("CPU prove");
            let cpu_ms = ms(t);
            let mut buf = upload(&dense);
            let (got, dev, gpu_ms) = {
                let oracles = [ZcDevOracle { oracle: DATA, cells: &buf }];
                let mut plan = BzcPlanDev::new(&h, &oracles).expect("plan");
                plan.poison_work_for_gate_test(0xA5).expect("poison");
                let (got, dev) = plan.prove_to_rust_proof(&ch0).expect("GPU prove");
                assert!(plan.work_is_zero_for_gate_test().expect("work"), "R-SC3: work is 0 after the proof");
                let mut tms = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let t = Instant::now();
                    let (again, _) = plan.prove_to_rust_proof(&ch0).expect("GPU re-prove");
                    tms.push(ms(t));
                    assert_eq!(again, got, "relaunch is deterministic");
                }
                (got, dev, median(tms))
            };
            let words = proof_to_words(&got);
            assert_eq!(words, proof_to_words(&want), "k={k}: GPU proof words equal prove_bzc");
            assert_eq!(ZcTxState::of_chain(&cpu).expect("state"), dev, "device chain equals the CPU chain");
            let mut v = ch0.clone();
            let out = replay_on_host_chain(&mut v, &h, &got, &dev).expect("verify_bzc accepts the GPU proof");
            let closed = check_closings(&Dense(&dense), &out).expect("closings hold on the cells");
            // verify derives sigma from any rounds: both refusals come at the closings
            let mut bad = got.clone();
            bad.rounds[0][0] += E::one();
            let mut v = ch0.clone();
            for (t, b) in h.pre_frames() {
                v.absorb(*t, b);
            }
            let bout = h.arm().verify(&mut v, &bad).expect("verify takes any round bytes");
            assert!(check_closings(&Dense(&dense), &bout).is_err(), "tampered round 0 refused at the closings");
            // a forged cell: c = a b breaks at row 5 mod 2^k
            let at = st.zc.layout.atom_specs(k)[sy.forge].offset as usize + 5 % (1usize << k);
            let mut fdense = dense.clone();
            fdense[at] = (dense[at] + 1) % P;
            buf.write_one(at, fdense[at]).expect("tamper");
            let forged = {
                let oracles = [ZcDevOracle { oracle: DATA, cells: &buf }];
                let mut plan = BzcPlanDev::new(&h, &oracles).expect("plan");
                plan.prove_to_rust_proof(&ch0).expect("GPU prove of the forged cells")
            };
            let fout = replay_on_host_chain(&mut ch0.clone(), &h, &forged.0, &forged.1).expect("forged proof replays");
            assert!(check_closings(&Dense(&fdense), &fout).is_err(), "forged cell refused at the closings");
            let mut wd: Vec<Weight> = Vec::new();
            for w in &st.weights {
                if !wd.contains(w) {
                    wd.push(*w);
                }
            }
            println!(
                "PARITY bzc k={k} nf={} gates={} weights={wd:?} read atom {} rot={} scale=8421505 nadd={} degs={:?}: {} words equal, \
                 chain equal, verify_bzc accepts, {closed} closings hold, work 0 after; closings refuse a tampered round 0 and a forged \
                 cell of atom {}; GPU median {gpu_ms:.3} ms ({reps} reps), CPU prove_bzc {cpu_ms:.1} ms",
                st.zc.nf,
                st.zc.gates.len(),
                st.reads[0].0,
                st.reads[0].1.rot,
                sy.nadd,
                h.degs(),
                words.len(),
                sy.forge
            );
        }

        #[test]
        fn bzc_gpu_equals_prove_bzc_k10() {
            bzc_parity(10, 9);
        }

        /// 77 atoms (N12N14's width) and 128 (the plan's limit) at k = 10;
        /// 131 atoms are refused before any device work.
        #[test]
        fn bzc_gpu_equals_prove_bzc_wide_nf77_nf128() {
            let sy = synth_wide(10, 23, 0xB3B2_0077);
            assert_eq!(sy.st.zc.nf, 77);
            bzc_parity_on(10, sy, 9);
            let sy = synth_wide(10, 40, 0xB3B2_0128);
            assert_eq!(sy.st.zc.nf, BZ_NF_MAX);
            bzc_parity_on(10, sy, 9);
            let sy = synth_wide(10, 41, 0xB3B2_0131);
            let err = BzcHostStatement::from_bzc(&sy.st, &[]).expect_err("131 atoms refused");
            assert!(err.contains("131 atoms"), "{err}");
            println!("REFUSED bzc nf=131: {err}");
        }

        #[test]
        fn bzc_gpu_equals_prove_bzc_k2_k3() {
            bzc_parity(2, 3);
            bzc_parity(3, 3);
        }

        #[test]
        #[ignore = "k = 20 synthetic: about 1 min of CPU proving; run on the H100 box"]
        fn bzc_gpu_equals_prove_bzc_k20() {
            bzc_parity(20, 9);
        }

        #[test]
        fn prove_bzc_gpu_moves_the_host_chain_as_the_cpu() {
            if !gpu_present() {
                return;
            }
            let sy = synth(9, 3);
            let st = &sy.st;
            let mut dense = Vec::new();
            for (c, s) in sy.cols.iter().zip(st.zc.layout.atom_specs(9)) {
                put(&mut dense, s.offset, c);
            }
            put_masks(&mut dense, &st.zc.layout, &sy.masks);
            let h = BzcHostStatement::from_bzc(st, &[]).expect("host statement");
            let buf = upload(&dense);
            let mut cpu = chain(b"host chain");
            let mut gpu = cpu.clone();
            let want = prove_bzc(&mut cpu, st, &sy.cols, &sy.masks).expect("CPU prove");
            let (got, _) = prove_bzc_gpu(&mut gpu, &h, &[ZcDevOracle { oracle: DATA, cells: &buf }]).expect("GPU prove");
            assert_eq!(got, want);
            assert_eq!(gpu.tx_state(), cpu.tx_state(), "host chain after the GPU proof equals the CPU chain");
            let public = A17DevBuf::<u64>::alloc(dense.len(), false).expect("alloc");
            assert!(BzcPlanDev::new(&h, &[ZcDevOracle { oracle: DATA, cells: &public }]).is_err(), "public oracle refused");
            println!("PARITY prove_bzc_gpu host chain equal; public oracle buffer refused");
        }

        // ---- Llama Nano 8M O_head_bwd

        const NANO_MIRROR: [HeadInput; 11] = [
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
        const G_DL: i64 = -55;
        const G_H6: i64 = -12;

        fn nano_targets() -> Vec<u32> {
            (0..256u32).map(|s| if s == 255 { 0 } else { (37 * s + 5) % 4096 }).collect()
        }

        fn nano_layout(targets: &[u32]) -> OHeadBwdLayout {
            let map = HeadMap::with_mirror(HeadShapes::nano(20).expect("nano"), &NANO_MIRROR).expect("map");
            let m = |i: HeadInput| map.input_spec(i).unwrap_or_else(|| panic!("no mirror {i:?}"));
            let ce_p = m(HeadInput::CeP);
            let x_op = map.spec(HeadSlot::Norm(HeadArm::Hn0, NormCol::Q)).expect("x_op");
            let s = map.shapes;
            let inputs = HeadInputs {
                ce_e: map.input_spec(HeadInput::CeE).or_else(|| map.spec(HeadSlot::Patch2C(0))).expect("ce_e"),
                ce_p,
                ce_d: m(HeadInput::CeD),
                cast_w: [ce_p, ce_p, x_op, m(HeadInput::CastW(HeadArm::H6))],
                cast_grid: [GridSrc::Const(G_DL), GridSrc::Const(G_DL), GridSrc::Const(s.h4_grid()), GridSrc::Atom(m(HeadInput::CastGrid(HeadArm::H6)), 0)],
                norm_n: [m(HeadInput::NormN(HeadArm::Hn1)), m(HeadInput::NormN(HeadArm::Hn2)), m(HeadInput::NormN(HeadArm::Hn0))],
                norm_e_in: [Some((m(HeadInput::NormEIn(HeadArm::Hn1)), -3)), Some((m(HeadInput::NormEIn(HeadArm::Hn2)), -3)), None],
                norm_rnz: [Some(m(HeadInput::NormRnz(HeadArm::Hn1))), Some(m(HeadInput::NormRnz(HeadArm::Hn2))), None],
                targets: Arc::new(targets.to_vec()),
                dlogits_scale: NANO_DLOGITS_SCALE,
            };
            OHeadBwdLayout::new(map, inputs).expect("nano layout")
        }

        /// The honest Nano head: `ce_probs` rows of `e in [0, 4096]` (row 255
        /// loss-masked), `H2`, `H3` on `dlogits`, `HN0` on `2^8 q + d`, `H4`
        /// on `q`, `H6` on `|w| <= 2^17`, `HN1`, `HN2` on rows at `e_in = 0`.
        struct Nano {
            lay: OHeadBwdLayout,
            w: head_pr::HeadWitness,
            m: head_pr::HeadMasks,
            dense: Vec<u64>,
            n0: Vec<i128>,
            dl: Vec<u64>,
        }

        fn nano() -> Nano {
            let targets = nano_targets();
            let lay = nano_layout(&targets);
            let mut r = SplitMix(0x4E41_4E4F_B3B2);
            let (rows, vb) = (256usize, 12usize);
            let mut e: Vec<u64> = (0..rows << vb).map(|_| r.below(4097)).collect();
            e[255 << vb..].iter_mut().enumerate().for_each(|(v, x)| *x = u64::from(v == 0));
            let d: Vec<u64> = (0..rows).map(|s| e[s << vb..(s + 1) << vb].iter().sum::<u64>().max(1)).collect();
            let dw = div_pr::witness(&lay.div, &e, &d).expect("div witness");
            let p: Vec<i128> = dw.col(&lay.inputs.ce_p).expect("ce_p").iter().map(|&b| i128::from(canon(b))).collect();
            let mant = NANO_DLOGITS_SCALE;
            let dl2: Vec<i128> =
                (0..rows << vb).map(|x| mant * (p[x] - if targets[x >> vb] as usize == (x & 4095) { 1 << 24 } else { 0 })).collect();
            let dl3: Vec<i128> = (0..rows << vb).map(|y| dl2[((y & 255) << vb) | (y >> 8)]).collect();
            let s = lay.map.shapes;
            let c2 = cast_plan(s.casts[0], &dl2, &vec![G_DL; 1 << s.casts[0].kb()]).expect("H2 plan");
            let c3 = cast_plan(s.casts[1], &dl3, &vec![G_DL; 1 << s.casts[1].kb()]).expect("H3 plan");
            let n_e = 1usize << s.norms[2].k();
            let q: Vec<i128> = (0..n_e).map(|_| r.below((1 << 18) - 1) as i128 - ((1 << 17) - 1)).collect();
            let n0: Vec<i128> = q.iter().enumerate().map(|(x, &q)| (q << 8) + (x as i128 % 7) - 3).collect();
            let p0 = norm_plan(s.norms[2], &n0, &[], &[], &[]).expect("HN0 plan");
            assert_eq!(p0.elems.iter().map(|e| e.q).collect::<Vec<_>>(), q, "HN0 RNE gives q");
            let c4 = cast_plan(s.casts[2], &q, &vec![s.h4_grid(); 1 << s.casts[2].kb()]).expect("H4 plan");
            let w6: Vec<i128> = (0..1usize << s.casts[3].k()).map(|_| r.below(1 << 18) as i128 - (1 << 17)).collect();
            let c6 = cast_plan(s.casts[3], &w6, &vec![G_H6; 1 << s.casts[3].kb()]).expect("H6 plan");
            let norm_rows = |shape: zkml_reduction::fasr_next::block_rne_norm::NormShape, r: &mut SplitMix| {
                let n: Vec<i128> = (0..1usize << shape.k()).map(|_| r.below(1 << 36) as i128 - (1 << 35)).collect();
                let nr = 1usize << (shape.nb + shape.rib);
                norm_plan(shape, &n, &vec![0; nr], &vec![1; nr], &vec![None; 1 << shape.nb]).expect("norm plan")
            };
            let p1 = norm_rows(s.norms[0], &mut r);
            let p2 = norm_rows(s.norms[1], &mut r);
            let w = head_pr::witness(&lay, &e, &d, &[c2, c3, c4, c6], &[p1, p2, p0]).expect("head witness");
            let m = head_pr::masks(&lay).expect("head masks");
            let mut dense = vec![0u64; (lay.map.end() as usize).max(1)];
            for (a, v) in &w.div.cols {
                put(&mut dense, a.offset, v);
            }
            for cw in &w.casts {
                for (_, a, v) in &cw.cols {
                    put(&mut dense, a.offset, v);
                }
            }
            for nw in &w.norms {
                for (_, a, v) in &nw.cols {
                    put(&mut dense, a.offset, v);
                }
            }
            put_masks(&mut dense, &lay.div.statement().expect("div st").layout, &m.div);
            for (l, cm) in lay.casts.iter().zip(&m.casts) {
                put_masks(&mut dense, &l.statement().expect("cast st").zc.layout, cm);
            }
            for (l, nm) in lay.norms.iter().zip(&m.norms) {
                put_masks(&mut dense, &l.statement().expect("norm st").zc.layout, nm);
            }
            let dl = dl2.iter().enumerate().map(|(x, &v)| if x >> vb == 255 { 0 } else { word_of(v) }).collect();
            Nano { lay, w, m, dense, n0, dl }
        }

        /// The 8 arms in transcript order, each after its layout frame.
        fn nano_arms(lay: &OHeadBwdLayout) -> Vec<(HeadArm, BzcHostStatement)> {
            let mut v = vec![(HeadArm::Div, BzcHostStatement::from_deg5(&lay.div.statement().unwrap(), &[(DIV_STMT, lay.div.encode())]).unwrap())];
            for (l, a) in lay.casts.iter().zip(HeadArm::CASTS) {
                v.push((a, BzcHostStatement::from_bzc(&l.statement().unwrap(), &[(CAST_STMT, l.encode())]).unwrap()));
            }
            for (l, a) in lay.norms.iter().zip(HeadArm::NORMS) {
                v.push((a, BzcHostStatement::from_bzc(&l.statement().unwrap(), &[(NORM_STMT, l.encode())]).unwrap()));
            }
            v
        }

        fn base_word(e: &E) -> u64 {
            let c = e.coords();
            assert!(c[1].is_zero() && c[2].is_zero(), "a lookup part off the base field");
            canon(c[0])
        }

        /// Host multiplicities: every tuple table by row index, `Mr` by value.
        fn host_mults(src: &Dense, lus: &[Lookup], tabs: &[TableSpec]) -> (Vec<(u64, Vec<u64>)>, u64) {
            let mut out = Vec::new();
            let mut bad = 0u64;
            for t in tabs {
                let n = 1usize << t.log_rows();
                let mut cnt = vec![0u64; n];
                let mut idx: HashMap<Vec<u64>, usize> = HashMap::new();
                if matches!(t.table, Table::Tuple { .. }) {
                    for i in (0..n).rev() {
                        idx.insert(t.row(i), i);
                    }
                }
                for l in lus.iter().filter(|l| l.tag == t.tag) {
                    for x in 0..1usize << l.k {
                        let w: Vec<u64> = l.row_at(src, x).iter().map(base_word).collect();
                        let at = match t.table {
                            Table::Range24 { .. } => (w[0] < 1 << 24).then_some(w[0] as usize),
                            Table::Tuple { .. } => idx.get(&w).copied(),
                        };
                        match at {
                            Some(i) => cnt[i] += 1,
                            None => bad += 1,
                        }
                    }
                }
                out.push((t.mult.offset, cnt));
            }
            (out, bad)
        }

        /// `sum p / q` over the leaf words (batch inversion).
        fn balance(words: &[u64], n: usize) -> E {
            let leaf = |i: usize, o: usize| e_of(&words[LEAF_WORDS * i + o..LEAF_WORDS * i + o + 3]).expect("leaf");
            let mut pre = Vec::with_capacity(n);
            let mut acc = E::one();
            for i in 0..n {
                pre.push(acc);
                acc *= leaf(i, 3);
            }
            let mut inv = ark_ff::Field::inverse(&acc).expect("no zero denominator");
            let mut sum = E::zero();
            for i in (0..n).rev() {
                let q_inv = inv * pre[i];
                inv *= leaf(i, 3);
                sum += leaf(i, 0) * q_inv;
            }
            sum
        }

        /// The SoA source of 1 cast witness (element, tile, row columns).
        fn cast_soa(l: &B1K17Layout, cw: &CastWitness) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
            let col = |c: CastCol| -> Vec<u64> { cw.cols.iter().find(|e| e.0 == AtomKey::Col(c)).expect("column").2.iter().map(|&b| canon(b)).collect() };
            let two = l.shape.limbs == Limbs::Two;
            let el: &[CastCol] = if two {
                &[CastCol::Code, CastCol::Oh, CastCol::LLo, CastCol::LTop, CastCol::HLo, CastCol::HTop]
            } else {
                &[CastCol::Code, CastCol::Oh, CastCol::LTop, CastCol::HTop]
            };
            let mut tl: Vec<CastCol> = CastCol::TILE_1L.to_vec();
            if two {
                tl.extend(CastCol::TILE_2L_EXTRA);
            }
            let cat = |cs: &[CastCol]| cs.iter().flat_map(|&c| col(c)).collect::<Vec<u64>>();
            (cat(el), cat(&tl), cat(&CastCol::ROW))
        }

        /// Llama Nano 8M `O_head_bwd`: the 8 GPU arm proofs on 1 device
        /// chain equal the CPU head prover word for word, `verify_head_bwd`
        /// accepts them and every closing holds; LogUp challenges equal;
        /// GPU multiplicities and leaves equal the host ones and balance to
        /// 0; the pack rebuilds every packed cell; paired negative controls.
        #[test]
        #[ignore = "Llama Nano 8M head: minutes of CPU proving; run on the H100 box"]
        fn nano_head_bwd_gpu_equals_the_cpu_head() {
            if !gpu_present() {
                return;
            }
            let reps = 5;
            let t = Instant::now();
            let mut nn = nano();
            let lay = nn.lay.clone();
            println!("NANO fixture {:.1} s, {} oracle-11 cells", ms(t) / 1e3, nn.dense.len());
            let tabs = lay.checked_tables().expect("tables");
            let lus = lay.lookups().expect("lookups");
            let (mults, bad) = host_mults(&Dense(&nn.dense), &lus, &tabs);
            assert_eq!(bad, 0, "the honest head has every key in its table");
            for (at, cnt) in &mults {
                put(&mut nn.dense, *at, &cnt.iter().map(|&c| B::from(c)).collect::<Vec<_>>());
            }
            let mut dense = nn.dense.clone();
            // CPU head proof
            let ch0 = chain(b"nano head");
            let mut cpu = ch0.clone();
            let t = Instant::now();
            let want = head_pr::prove(&mut cpu, &lay, &nn.w, &nn.m).expect("CPU head prove");
            let cpu_ms = ms(t);
            let lu_cpu = LuChal::squeeze(&mut cpu);
            let mut cpu_states = Vec::new();
            {
                let mut c = ch0.clone();
                c.absorb(HEAD_STMT, &lay.encode());
                cpu_states.push(c.clone());
                let pfs: Vec<&ZcProof> =
                    std::iter::once(&want.div.zc).chain(want.casts.iter().map(|p| &p.zc)).chain(want.norms.iter().map(|p| &p.zc)).collect();
                for ((_, h), pf) in nano_arms(&lay).iter().zip(pfs) {
                    for (tg, b) in h.pre_frames() {
                        c.absorb(*tg, b);
                    }
                    h.arm().verify(&mut c, pf).expect("CPU arm verifies");
                    cpu_states.push(c.clone());
                }
            }
            // GPU head proof on 1 device chain
            let arms = nano_arms(&lay);
            let mut buf = upload(&dense);
            let mut gpu: Vec<ZcProof> = Vec::new();
            let (lu_dev_host, chain_ms, arm_ms, final_tx) = {
                let oracles = [ZcDevOracle { oracle: ORACLE_HEAD_BWD, cells: &buf }];
                let mut plans: Vec<BzcPlanDev> = arms.iter().map(|(_, h)| BzcPlanDev::new(h, &oracles).expect("arm plan")).collect();
                let start = ZcTxState::of_chain(&cpu_states[0]).expect("state").to_ffi();
                let mut tx = A17DevBuf::<ZkmlTvZcTx>::alloc(1, false).expect("tx");
                let mut tms = Vec::new();
                let mut per_arm = vec![Vec::new(); arms.len()];
                let mut lu_dev = None;
                for rep in 0..reps {
                    tx.upload_prefix(&[start]).expect("tx upload");
                    let t = Instant::now();
                    let mut pfs = Vec::new();
                    for (i, p) in plans.iter_mut().enumerate() {
                        let ta = Instant::now();
                        pfs.push(p.prove_on(&mut tx).expect("arm prove"));
                        per_arm[i].push(ms(ta));
                    }
                    let lc = LuChalDev::squeeze_on(&mut tx).expect("LogUp challenges");
                    tms.push(ms(t));
                    if rep == 0 {
                        gpu = pfs;
                        lu_dev = Some(lc);
                    } else {
                        assert_eq!(pfs, gpu, "relaunch is deterministic");
                    }
                }
                for p in &plans {
                    assert!(p.work_is_zero_for_gate_test().expect("work"), "R-SC3: arm work is 0");
                }
                let lu = lu_dev.expect("rep 0").to_host().expect("challenges");
                (lu, median(tms), per_arm.into_iter().map(median).collect::<Vec<_>>(), ZcTxState::from_ffi(&tx.read_one(0).expect("tx")))
            };
            let words: Vec<usize> = gpu.iter().map(|p| proof_to_words(p).len()).collect();
            let wantv: Vec<&ZcProof> =
                std::iter::once(&want.div.zc).chain(want.casts.iter().map(|p| &p.zc)).chain(want.norms.iter().map(|p| &p.zc)).collect();
            for (i, ((arm, _), w)) in arms.iter().zip(&wantv).enumerate() {
                assert_eq!(proof_to_words(&gpu[i]), proof_to_words(w), "{arm:?}: GPU words equal the CPU head prover");
            }
            assert_eq!(lu_dev_host, lu_cpu, "LogUp challenges equal");
            assert_eq!(Some((final_tx.s, final_tx.idx)), cpu.tx_state(), "device chain after b3/lu_beta equals the CPU chain");
            let pf = OHeadBwdProof {
                div: NonnegDivProof { zc: gpu[0].clone() },
                casts: gpu[1..5].iter().map(|z| B1K17Proof { zc: z.clone() }).collect(),
                norms: gpu[5..8].iter().map(|z| BlockNormProof { zc: z.clone() }).collect(),
            };
            let out = verify_head_bwd(&mut ch0.clone(), &lay, &pf).expect("verify_head_bwd accepts the GPU head");
            let mut closed = 0;
            for (arm, a) in &out.args {
                closed += check_closings(&Dense(&dense), &a.zc).unwrap_or_else(|e| panic!("{arm:?}: {e}"));
            }
            // negative controls on the composed head: verify_head_bwd derives
            // each arm's sigma, so the refusal comes at the H2 closings
            let h2_out = |p: &OHeadBwdProof| {
                let o = verify_head_bwd(&mut ch0.clone(), &lay, p).expect("the head verifier takes any round bytes");
                o.args.into_iter().find(|(a, _)| *a == HeadArm::H2).map(|(_, a)| a.zc).expect("H2 arm")
            };
            let mut bad_round = pf.clone();
            bad_round.casts[0].zc.rounds[3][1] += E::one();
            assert!(check_closings(&Dense(&dense), &h2_out(&bad_round)).is_err(), "tampered H2 round refused at its closings");
            let row255 = lay.inputs.ce_p.offset as usize + (255 << 12) + 5;
            buf.write_one(row255, (dense[row255] + 1) % P).expect("tamper ce_p");
            let forged = {
                let oracles = [ZcDevOracle { oracle: ORACLE_HEAD_BWD, cells: &buf }];
                let mut p = BzcPlanDev::new(&arms[1].1, &oracles).expect("H2 plan");
                p.prove_to_rust_proof(&cpu_states[1]).expect("H2 prove on the tampered row")
            };
            let mut fpf = pf.clone();
            fpf.casts[0].zc = forged.0.clone();
            let fout = replay_on_host_chain(&mut cpu_states[1].clone(), &arms[1].1, &forged.0, &forged.1).expect("forged H2 replays");
            let old = dense[row255];
            dense[row255] = (old + 1) % P;
            let arm_refused = check_closings(&Dense(&dense), &fout).is_err();
            let head_refused = check_closings(&Dense(&dense), &h2_out(&fpf)).is_err();
            dense[row255] = old;
            assert!(arm_refused && head_refused, "tampered ce_p row 255: H2 closings refused on the forged cells");
            buf.write_one(row255, old).expect("restore");
            println!(
                "PARITY nano O_head_bwd: 8/8 arms ({:?} words) equal the CPU head prover, LogUp challenges and chain equal, \
                 verify_head_bwd accepts, {closed} closings hold; H2 closings refuse a tampered round and a tampered \
                 ce_p row 255 (arm and composed head)",
                words
            );
            println!(
                "TIMING nano 8-arm chain median {chain_ms:.2} ms ({reps} reps; per arm {:?} ms), CPU head prover {:.1} s",
                arm_ms.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>(),
                cpu_ms / 1e3
            );
            // LogUp leaves of the whole head
            let lp = LeafPlanDev::of_head(&lay).expect("leaf plan");
            let nl = lp.nleaf() as usize;
            let mut leaves = A17DevBuf::<u64>::alloc(LEAF_WORDS * nl, true).expect("leaves");
            let chal = LuChalDev::from_host(&lu_cpu).expect("challenges");
            let mut tms = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                eval_logup_leaves_gpu(&lp, &[&buf], &chal, &mut leaves).expect("leaves");
                tms.push(ms(t));
            }
            let leaf_ms = median(tms);
            let lw = download(&leaves);
            let src = Dense(&dense);
            let mut checked = 0usize;
            for (l, &at) in lus.iter().zip(lp.lookup_at()) {
                for x in (0..1usize << l.k).step_by(61).chain([(1usize << l.k) - 1]) {
                    let i = at as usize + x;
                    let q = lu_cpu.den(l.tag, &l.row_at(&src, x));
                    assert_eq!(&lw[LEAF_WORDS * i..LEAF_WORDS * i + 6], [ewords(&E::one()), ewords(&q)].concat().as_slice(), "{} row {x}", l.name);
                    checked += 1;
                }
            }
            for (t, &at) in tabs.iter().zip(lp.table_at()) {
                for i in (0..1usize << t.log_rows()).step_by(7) {
                    let row: Vec<E> = t.row(i).iter().map(|&v| lift(B::from(v))).collect();
                    let p = -lift(B::from(dense[t.mult.offset as usize + i]));
                    let j = at as usize + i;
                    assert_eq!(&lw[LEAF_WORDS * j..LEAF_WORDS * j + 6], [ewords(&p), ewords(&lu_cpu.den(t.tag, &row))].concat().as_slice(), "{} row {i}", t.name);
                    checked += 1;
                }
            }
            assert_eq!(balance(&lw, nl), E::zero(), "the head's LogUp leaves balance to 0");
            let mc = tabs.iter().find(|t| t.tag == TAG_BRACKET_2L).expect("2-limb bracket").mult.offset as usize + 3;
            buf.write_one(mc, (dense[mc] + 1) % P).expect("tamper mult");
            eval_logup_leaves_gpu(&lp, &[&buf], &chal, &mut leaves).expect("leaves");
            assert_ne!(balance(&download(&leaves), nl), E::zero(), "tampered LuMults cell breaks the balance");
            buf.write_one(mc, dense[mc]).expect("restore");
            println!("PARITY nano LogUp leaves: {nl} leaves, {checked} sampled equal the host, balance 0; tampered LuMults refused; GPU median {leaf_ms:.3} ms");
            // pack: the packed cells zeroed, then rebuilt by the GPU
            let mut zeroed = dense.clone();
            let mut packed = 0usize;
            for l in &lay.casts {
                for c in l.shape.cols() {
                    let at = l.col_offset(c).unwrap() as usize;
                    zeroed[at..at + (1 << c.log_size(&l.shape))].iter_mut().for_each(|x| *x = 0);
                    packed += 1 << c.log_size(&l.shape);
                }
            }
            let n0l = &lay.norms[2];
            for c in [NormCol::Q, NormCol::QLsb, NormCol::RLo] {
                let at = n0l.col_offset(c).unwrap() as usize;
                zeroed[at..at + (1 << n0l.shape.k())].iter_mut().for_each(|x| *x = 0);
                packed += 1 << n0l.shape.k();
            }
            for (at, cnt) in &mults {
                if tabs.iter().any(|t| t.mult.offset == *at && matches!(t.table, Table::Tuple { .. })) {
                    zeroed[*at as usize..*at as usize + cnt.len()].iter_mut().for_each(|x| *x = 0);
                    packed += cnt.len();
                }
            }
            let soas: Vec<(A17DevBuf<u64>, A17DevBuf<u64>, A17DevBuf<u64>, usize, usize, usize)> = lay
                .casts
                .iter()
                .zip(&nn.w.casts)
                .map(|(l, cw)| {
                    let (e, t, g) = cast_soa(l, cw);
                    let s = l.shape;
                    (upload(&e), upload(&t), upload(&g), 1usize << s.k(), 1usize << s.kb(), 1usize << s.rbits)
                })
                .collect();
            let n0w: Vec<u64> = nn.n0.iter().map(|&v| word_of(v)).collect();
            let n0buf = upload(&n0w);
            let mut pbuf = upload(&zeroed);
            let mk = |i: usize| {
                let s = &soas[i];
                Some(CastSrcDev { elem: &s.0, tile: &s.1, row: &s.2, estride: s.3, tstride: s.4, gstride: s.5 })
            };
            let src = HeadPackSrc {
                casts: [mk(0), mk(1), mk(2), mk(3)],
                hn0: Some(Hn0Src { n: &n0buf, at: 0, rbits: 8, in_i64: false, transpose: false }),
                qle: [None, None],
            };
            let mut tms = Vec::new();
            let mut rep = HeadPackReport::default();
            for _ in 0..reps {
                let t = Instant::now();
                rep = pack_head_bwd_gpu(&lay, &src, &mut pbuf).expect("pack");
                tms.push(ms(t));
            }
            let pack_ms = median(tms);
            assert_eq!((rep.casts, rep.hn0_bad, rep.mults.n_bad), (4, 0, 0));
            let got = download(&pbuf);
            let diff = got.iter().zip(&dense).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "the GPU pack rebuilds every packed cell");
            let m0 = lay.casts[0].col_offset(CastCol::M0).unwrap() as usize + 12_345;
            pbuf.write_one(m0, (dense[m0] + 1) % P).expect("tamper M0");
            let r2 = lu_mults_gpu(&mut pbuf, ORACLE_HEAD_BWD, &lus, &tabs).expect("mults");
            assert_eq!(r2.n_bad, 1, "tampered M0 cell refused by the TYPE_FP8 check");
            println!(
                "PARITY nano pack: {packed} packed cells (4 casts, HN0 Q QLsb RLo, {} tuple tables of {} lookup rows) rebuilt equal from 0, \
                 n_bad 0; tampered M0 gives n_bad 1; GPU median {pack_ms:.3} ms",
                rep.mults.tables, rep.mults.lookup_rows
            );
            // dlogits from ce_p, loss mask 0 on row 255
            let tg: Vec<i32> = nano_targets().iter().map(|&t| t as i32).collect();
            let mut tbuf = A17DevBuf::<i32>::alloc(256, false).expect("targets");
            tbuf.upload_prefix(&tg).expect("targets");
            let em: Vec<u8> = (0..256).map(|s| u8::from(s != 255)).collect();
            let mut ebuf = A17DevBuf::<u8>::alloc(256, false).expect("em");
            ebuf.upload_prefix(&em).expect("em");
            let mut out = A17DevBuf::<u64>::alloc(1 << 20, true).expect("dlogits");
            let da = DlogitsDev { ce_p: &buf, ce_p_at: lay.inputs.ce_p.offset as usize, targets: &tbuf, em: &ebuf, mant: NANO_DLOGITS_SCALE as u64, rows: 256, vbits: 12 };
            let mut tms = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                assert_eq!(dlogits_gpu(&da, &mut out, 0).expect("dlogits"), 0);
                tms.push(ms(t));
            }
            assert_eq!(download(&out), nn.dl, "dlogits equal mant em (ce_p - 2^24 onehot)");
            println!("PARITY nano dlogits 1048576/1048576 equal (row 255 masked to 0); GPU median {:.3} ms", median(tms));
        }
    }
}
