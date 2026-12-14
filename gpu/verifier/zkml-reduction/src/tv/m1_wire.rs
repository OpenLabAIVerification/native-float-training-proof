//! TV M1 (DEV, not of record): the M1-bwd proof file and its standalone
//! verifier. Author: Deepak Buddha.
//!
//! The file holds the D-s units of the backward of 1 training step
//! ([`bwd::ds_schedule`]: 142 at Llama Nano 8M, `L = 8`, with gains) and the
//! proof-end opening `O_end` of their closing claims. The verifier composes
//! the audited parts in the order of `skel::v4v` and `skel::v4v::bwd`; it
//! adds no arithmetic.
//!
//! Transcript `t` (SHA-256, label `tv.m1.bwd.v1`), prover and verifier alike:
//! 1. [`absorb_m1_statement`]: the framed statement, the declared next model
//!    root, then `MR14` and `BR14` at the M1-bwd shapes.
//! 2. [`absorb_m1_root6`]: the `msc/root6` frame of the boundary root.
//! 3. The units in schedule order. A given point is the verifier's own draw
//!    ([`given_point`], tag `tv/m1_given`); the wire copy must equal it.
//! 4. `C_end` from the digest of `t` ([`m1_end_chain`]), the record
//!    `verify_end`, then `t` absorbs `SYNC` and the digest of `C_end`.
//!
//! `O_end` opens exactly the claims of [`replay_m1_bwd`]: the D-s closings in
//! unit order and the extra singles, nothing else.
//!
//! What a PASS leaves open (its line names each one):
//! * The file has no forward or head proof, so the D-s finals have no
//!   receiver. [`Receivers::Required`] (the default) refuses every honest
//!   file by `NAME_DS_UNBOUND`; [`Receivers::Waived`] takes them unbound.
//! * No D-s term is on oracle 5 and mode 7 refuses a weight single, so the
//!   record `verify_end` refuses the model commitment as unopened ("0
//!   claims"). Until the forward layers are in the file, no file passes.
//! * The statement (shape, loss mask, CE scale, D-s scales, `SB14` digest)
//!   is the file's own unless the auditor pins its digest.
//! * Mode 7 only. The carrier verifier is screened at design `0x18`, then
//!   set to the bwd design: its section has no backward tail (the composed
//!   step file of `tv::m1_bwd_section` is screened at `0x38`).

use crate::fasr_next::c2p_verify::v4::{
    boundary_slot_table_opts, check_end_at, pe_mode7_ok, pe_shapes_opts, PeGeo, PeOpts, NAME_PE_MODE7,
};
use crate::fasr_next::c2p_verify::verify::{MODE_H1K3E, ORACLE_BOUNDARY, ORACLE_MODEL, SETTLED};
use crate::fasr_next::c2p_verify::{gf, verify_end, Claim, Commitment, EndStatement, LinClaim, Statement};
use crate::fasr_next::fs::{challenges, header, Blake3Chain, FsChain, Tag, KIND_ABSORB};
use crate::fasr_next::tags::MSC_ROOT6;
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as E;
use crate::proof_wire::{get_e, get_es, put_e, put_es};
use crate::skel::v4v::bwd::{
    self, absorb_root6, check_pe_dims, DsKind, DsRun, DsScales, PointSource, NAME_DS_POINT, NAME_DS_SCHEDULE,
};
use crate::skel::v4v::bwd_head::{self, CeScale, LossMask, RowMask};
use crate::skel::v4v::masked_arm::MaskedUnit;
use crate::skel::v4v::{
    end_chain, Doors, Refused, TChain, V4Site, V4Stmt, V4Verifier, FORMAT_V4, NAME_COUNT_SCHED, NAME_MASK_ROOT, SYNC,
};
use crate::transcript::Transcript;
use zkml_verifier::fasr_next::STMT_DEV_C1B;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v13::{
    LayerDesign, StatementBlock13, StatementVersion, FIELD_GL3, GRID_OCP448, LD_C2P, LD_FULL, TIE_EVEN,
};
use zkml_verifier::statement_v14::{RootKind, RootRecord, NAME_MODEL_ROOT};
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAGIC: [u8; 8] = *b"TVM1BWD\x01";
pub const VERSION: u32 = 1;
/// Label of `t`.
pub const LABEL: &[u8] = b"tv.m1.bwd.v1";
pub const M1_STMT: Tag = Tag::new(b"tv/m1_stmt");
pub const M1_NEXT: Tag = Tag::new(b"tv/m1_next");
pub const M1_GIVEN: Tag = Tag::new(b"tv/m1_given");
/// Full, C2', bwd: `0x38`.
pub const BWD_DESIGN: u8 = LD_FULL | LD_C2P | crate::skel::LD_BWD;
pub const MODE7_HIDING: u8 = 0x07;
const SB14_STUB_MAGIC: &[u8; 8] = b"TVM1SB14";
const STMT_DIGEST_LABEL: &[u8] = b"tv.m1.stmt.v1";

pub const NAME_M1_OPTS: &str = "M1-bwd file needs the bwd and the gain slots";
pub const NAME_M1_MODE: &str = "M1-bwd route takes mode 7 (private weights) only";
pub const NAME_M1_HIDING: &str = "hiding byte differs from the mode";
pub const NAME_M1_O5_SINGLE: &str = "weight claim in clear under mode 7";
pub const NAME_M1_SINGLE_SLOT: &str = "single claim not on 1 whole slot of the layout";
pub const NAME_M1_MSC_SINGLE: &str = "single claim on the msc slot";
pub const NAME_M1_STMT_PIN: &str = "statement differs from the auditor's pin";
pub const NAME_M1_MUTANT: &str = "verifier mutants need a test-support build";
pub const NAME_M1_SCATTER: &str = "scatter leg present iff the unit is the scatter";

/// 1 D-s unit as sent. `given_point`: Given kinds only, a copy of the
/// verifier's draw; `a_scat`: the masked scatter leg, scatter only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireDsUnit {
    pub given_point: Option<Vec<E>>,
    pub a_scat: Option<E>,
    pub mu_t: E,
    pub round_polys: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

/// The M1-bwd proof file. [`LossMask::Private`] encodes but never decodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct M1BwdWireProof {
    /// `(B, S, L)`.
    pub shape: (u32, u32, u32),
    pub pd_dims: [u32; 7],
    pub bwd: bool,
    pub gains: bool,
    pub mode: u8,
    pub hiding_byte: u8,
    pub loss_mask: LossMask,
    pub ce_scale: CeScale,
    pub ds_scales: DsScales,
    pub sb14_digest: [u8; 32],
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    pub mask_root: Option<[u8; 32]>,
    pub units: Vec<WireDsUnit>,
    pub extra_o5_singles: Vec<Claim>,
    pub extra_o6_singles: Vec<Claim>,
    pub oend_wire: Vec<u8>,
    /// Bound on `t`, never verified here.
    pub adamw_mr_next: Option<[u8; 32]>,
}

// ---- the codec

fn put_ge(w: &mut Vec<u8>, x: &gf::E) {
    w.extend_from_slice(&x.to_bytes());
}

fn get_ge(r: &mut Reader<'_>) -> Result<gf::E, WireError> {
    gf::E::from_bytes(r.take(24)?).ok_or(WireError::NonCanonical)
}

fn put_claim(w: &mut Vec<u8>, c: &Claim) {
    wire::put_u64(w, c.offset);
    wire::put_u32(w, c.log_size);
    wire::put_vec(w, &c.point, put_ge);
    put_ge(w, &c.value);
}

fn get_claim(r: &mut Reader<'_>) -> Result<Claim, WireError> {
    Ok(Claim { offset: r.u64()?, log_size: r.u32()?, point: r.vec(get_ge)?, value: get_ge(r)? })
}

pub(crate) fn put_mask(w: &mut Vec<u8>, m: &LossMask) {
    match m {
        LossMask::Full => wire::put_u8(w, 0),
        LossMask::Public(rows) => {
            wire::put_u8(w, 1);
            wire::put_u32(w, rows.len() as u32);
            wire::put_bits(w, rows.rows());
        }
        LossMask::Private => wire::put_u8(w, 2),
    }
}

/// The rows of a public mask; the last row (no next token) must be 0.
pub(crate) fn get_mask(r: &mut Reader<'_>) -> Result<LossMask, WireError> {
    match r.u8()? {
        0 => Ok(LossMask::Full),
        1 => {
            let n = r.u32()? as usize;
            if n == 0 {
                return Err(WireError::NonCanonical);
            }
            let rows = r.bits(n)?;
            let mut tokens = vec![false; n];
            tokens[1..].copy_from_slice(&rows[..n - 1]);
            let m = RowMask::from_tokens(&tokens);
            if m.rows() != rows.as_slice() {
                return Err(WireError::NonCanonical);
            }
            Ok(LossMask::Public(m))
        }
        _ => Err(WireError::BadTag),
    }
}

pub(crate) fn put_unit(w: &mut Vec<u8>, u: &WireDsUnit) {
    wire::put_opt(w, &u.given_point, |w, p| put_es(w, p));
    wire::put_opt(w, &u.a_scat, |w, a| put_e(w, *a));
    put_e(w, u.mu_t);
    wire::put_vec(w, &u.round_polys, |w, m| put_es(w, m));
    put_es(w, &u.finals);
}

pub(crate) fn get_unit(r: &mut Reader<'_>) -> Result<WireDsUnit, WireError> {
    Ok(WireDsUnit {
        given_point: r.opt(get_es)?,
        a_scat: r.opt(get_e)?,
        mu_t: get_e(r)?,
        round_polys: r.vec(get_es)?,
        finals: get_es(r)?,
    })
}

impl M1BwdWireProof {
    fn put_statement(&self, w: &mut Vec<u8>) {
        let (b, s, l) = self.shape;
        for x in [b, s, l].iter().chain(&self.pd_dims) {
            wire::put_u32(w, *x);
        }
        wire::put_bool(w, self.bwd);
        wire::put_bool(w, self.gains);
        wire::put_u8(w, self.mode);
        wire::put_u8(w, self.hiding_byte);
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
        wire::put_arr32(w, &self.sb14_digest);
    }

    /// The statement part of the file: the payload of the `tv/m1_stmt` frame.
    pub fn statement_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        self.put_statement(&mut w);
        w
    }

    /// The digest an auditor pins (`--expect-statement`).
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
        wire::put_arr32(&mut w, &self.model_root);
        wire::put_arr32(&mut w, &self.boundary_root);
        wire::put_opt(&mut w, &self.mask_root, |w, m| wire::put_arr32(w, m));
        wire::put_vec(&mut w, &self.units, put_unit);
        wire::put_vec(&mut w, &self.extra_o5_singles, put_claim);
        wire::put_vec(&mut w, &self.extra_o6_singles, put_claim);
        wire::put_bytes(&mut w, &self.oend_wire);
        wire::put_opt(&mut w, &self.adamw_mr_next, |w, m| wire::put_arr32(w, m));
        w
    }

    /// Refuses a bad magic or version, truncation, an unknown tag, a field
    /// limb `>= p`, a non-canonical bool, bit padding or mask, and any byte
    /// left over.
    pub fn decode(b: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(b);
        if r.take(8)? != &MAGIC[..] || r.u32()? != VERSION {
            return Err(WireError::BadFraming);
        }
        let shape = (r.u32()?, r.u32()?, r.u32()?);
        let mut pd_dims = [0u32; 7];
        for d in pd_dims.iter_mut() {
            *d = r.u32()?;
        }
        let (bwd, gains) = (r.bool()?, r.bool()?);
        let mode = r.u8()?;
        let hiding_byte = r.u8()?;
        if !matches!(mode, 0 | MODE_H1K3E) || !matches!(hiding_byte, 0 | MODE7_HIDING) {
            return Err(WireError::BadTag);
        }
        let loss_mask = get_mask(&mut r)?;
        let ce_scale = CeScale { n: r.u64()?, bits: r.u32()?, mant: r.u32()?, shift: r.u32()? };
        let ds_scales = DsScales { s_a_n1: r.u32()? as i32, s_a_normed: r.u32()? as i32, s_a_h_op: r.u32()? as i32 };
        let p = M1BwdWireProof {
            shape,
            pd_dims,
            bwd,
            gains,
            mode,
            hiding_byte,
            loss_mask,
            ce_scale,
            ds_scales,
            sb14_digest: r.arr32()?,
            model_root: r.arr32()?,
            boundary_root: r.arr32()?,
            mask_root: r.opt(|r| r.arr32())?,
            units: r.vec(get_unit)?,
            extra_o5_singles: r.vec(get_claim)?,
            extra_o6_singles: r.vec(get_claim)?,
            oend_wire: r.bytes()?,
            adamw_mr_next: r.opt(|r| r.arr32())?,
        };
        r.finish()?;
        Ok(p)
    }
}

// ---- the transcript helpers (prover and verifier call the same ones)

/// The `global/statement` payload of `C_end`: magic, `0xF5`, mode, `0x38`,
/// the `SB14` digest (43 bytes).
pub fn sb14_stub(sb14_digest: &[u8; 32], mode: u8) -> Vec<u8> {
    let mut b = SB14_STUB_MAGIC.to_vec();
    b.extend_from_slice(&[STMT_DEV_C1B, mode, BWD_DESIGN]);
    b.extend_from_slice(sb14_digest);
    b
}

fn frame(tag: Tag, payload: &[u8]) -> Vec<u8> {
    let mut b = header(KIND_ABSORB, tag, payload.len());
    b.extend_from_slice(payload);
    b
}

/// The first events of `t`: the statement and next-root frames, then the
/// 53-byte `MR14` and `BR14` records.
pub fn absorb_m1_statement<T: TChain>(
    t: &mut T,
    stmt: &[u8],
    next_root: Option<&[u8; 32]>,
    mr14: &RootRecord,
    br14: &RootRecord,
) {
    t.absorb_bytes(&frame(M1_STMT, stmt));
    let next = match next_root {
        Some(root) => [&[1u8][..], &root[..]].concat(),
        None => vec![0u8],
    };
    t.absorb_bytes(&frame(M1_NEXT, &next));
    t.absorb_bytes(&mr14.bytes());
    t.absorb_bytes(&br14.bytes());
}

/// The `msc/root6` frame right after `BR14` (equal to [`absorb_root6`]).
pub fn absorb_m1_root6(t: &mut Transcript, boundary_root: &[u8; 32]) {
    TView::new(t).absorb(MSC_ROOT6, boundary_root);
}

/// The point of a Given unit: `n` squeezes under `tv/m1_given`.
pub fn given_point(t: &mut Transcript, n: usize) -> Vec<E> {
    challenges(&mut TView::new(t), M1_GIVEN, n)
}

/// `MR14` and `BR14` at the M1-bwd shapes of the file.
pub fn m1_root_records(p: &M1BwdWireProof) -> Result<(RootRecord, RootRecord), String> {
    let (model, boundary) = m1_shapes(p).map_err(at("statement"))?;
    Ok(root_records(p, model, boundary))
}

/// `C_end` of the file at the digest of `t` before `O_end`.
pub fn m1_end_chain(p: &M1BwdWireProof, t_digest: &[u8; 32]) -> Result<Blake3Chain, String> {
    let (model, boundary) = m1_shapes(p).map_err(at("statement"))?;
    let st = Statement::proof_end_at(model, boundary, p.mode);
    Ok(end_chain(t_digest, &st, &SETTLED, p.hiding_byte, &sb14_stub(&p.sb14_digest, p.mode)))
}

fn root_records(p: &M1BwdWireProof, model: (u32, u32), boundary: (u32, u32)) -> (RootRecord, RootRecord) {
    let rec = |kind, root, (log_n, log_m): (u32, u32)| RootRecord { kind, root, log_n, log_m, mode: p.mode };
    (rec(RootKind::Model, p.model_root, model), rec(RootKind::Boundary, p.boundary_root, boundary))
}

// ---- the verifier

/// Who takes the D-s finals. No receiver exists in this file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Receivers {
    /// Every final must be taken: refuses by `NAME_DS_UNBOUND`.
    #[default]
    Required,
    /// The finals are taken unbound; the PASS line counts them.
    Waived,
}

/// The verifier mutants (test-support builds only), each with its control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMutant {
    /// The finals of each unit are not absorbed on `t`.
    SkipFinals,
    /// The ledger lets unbound finals pass.
    SkipBind,
    /// The CE count and scale are read from the file.
    WrongCeScale,
}

impl VerifyMutant {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "skip_finals" => Some(Self::SkipFinals),
            "skip_bind" => Some(Self::SkipBind),
            "wrong_ce_scale" => Some(Self::WrongCeScale),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::SkipFinals => "skip_finals",
            Self::SkipBind => "skip_bind",
            Self::WrongCeScale => "wrong_ce_scale",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyOpts {
    pub expect_model_root: Option<[u8; 32]>,
    /// [`M1BwdWireProof::statement_digest`] as the auditor holds it.
    pub expect_statement: Option<[u8; 32]>,
    pub receivers: Receivers,
    pub mutant: Option<VerifyMutant>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifySummary {
    pub shape: (u32, u32, u32),
    pub mode: u8,
    pub n_units: usize,
    pub n_lin_claims: usize,
    pub n_o5_singles: usize,
    pub n_o6_singles: usize,
    pub oend_bytes: usize,
    pub finals_waived: usize,
    pub model_root_pinned: bool,
    pub statement_pinned: bool,
    pub mutant: Option<VerifyMutant>,
    pub statement_digest: [u8; 32],
    /// `t` after `SYNC` and the digest of `C_end`.
    pub transcript_digest: [u8; 32],
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl VerifySummary {
    /// The verdict line; `PARTIAL` names every part the PASS leaves open.
    pub fn pass_line(&self, elapsed_s: f64) -> String {
        let mut open = Vec::new();
        if let Some(m) = self.mutant {
            open.push(format!("MUTANT {}, not a verdict", m.name()));
        }
        if self.finals_waived > 0 {
            open.push(format!("receivers waived, {} D-s finals unbound", self.finals_waived));
        }
        if !self.statement_pinned {
            open.push("statement unpinned".to_string());
        }
        if !self.model_root_pinned {
            open.push("model root unpinned".to_string());
        }
        let q = if open.is_empty() { String::new() } else { format!(" (PARTIAL: {})", open.join("; ")) };
        let (b, s, l) = self.shape;
        format!(
            "TV_M1_VERIFY PASS{q} shape=({b},{s},{l}) mode={} units={} lin={} o5_singles={} o6_singles={} \
             oend_bytes={} elapsed_s={elapsed_s:.3} statement_digest={} transcript={}",
            self.mode,
            self.n_units,
            self.n_lin_claims,
            self.n_o5_singles,
            self.n_o6_singles,
            self.oend_bytes,
            hex(&self.statement_digest),
            hex(&self.transcript_digest),
        )
    }
}

/// Everything before `O_end`: the claims it opens, its statement, and `t`.
pub struct M1Replay {
    pub model: (u32, u32),
    pub boundary: (u32, u32),
    pub est: EndStatement,
    pub commitments: Vec<Commitment>,
    pub singles: Vec<Vec<Claim>>,
    pub lin: Vec<LinClaim>,
    pub finals_waived: usize,
    pub t: Transcript,
}

fn no<T>(site: V4Site, why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused { site, why: why.into() })
}

fn at(stage: &'static str) -> impl Fn(Refused) -> String {
    move |e| format!("{stage}: {}", e.line())
}

/// The file's slot options must be M1_BWD; the layout dims, the PD dims.
fn m1_shapes(p: &M1BwdWireProof) -> Result<((u32, u32), (u32, u32)), Refused> {
    if (PeOpts { bwd: p.bwd, gains: p.gains }) != PeOpts::M1_BWD {
        return no(V4Site::Statement, NAME_M1_OPTS);
    }
    check_pe_dims(p.shape, p.pd_dims)?;
    match pe_shapes_opts(p.shape, PeOpts::M1_BWD) {
        Some(s) => Ok(s),
        None => no(V4Site::Shape, format!("{}: PE{:?}", bwd::NAME_BWD_LAYOUT, p.shape)),
    }
}

fn end_statement(p: &M1BwdWireProof, model: (u32, u32), boundary: (u32, u32)) -> EndStatement {
    EndStatement {
        st: Statement::proof_end_at(model, boundary, p.mode),
        model_root: p.model_root,
        boundary_root: p.boundary_root,
        weights_hidden: p.mode == MODE_H1K3E,
    }
}

/// Every refusal before the first event on `t`.
fn screen(p: &M1BwdWireProof, o: &VerifyOpts) -> Result<((u32, u32), (u32, u32)), Refused> {
    let (model, boundary) = m1_shapes(p)?;
    if p.mode != MODE_H1K3E {
        return no(V4Site::Statement, NAME_M1_MODE);
    }
    if p.hiding_byte != MODE7_HIDING {
        return no(V4Site::Statement, NAME_M1_HIDING);
    }
    if !pe_mode7_ok(p.shape) {
        return no(V4Site::Statement, format!("{NAME_PE_MODE7}: PE{:?}", p.shape));
    }
    if p.mask_root.is_none() {
        return no(V4Site::Shape, NAME_MASK_ROOT);
    }
    if !p.extra_o5_singles.is_empty() {
        return no(V4Site::Input, NAME_M1_O5_SINGLE);
    }
    if o.expect_model_root.is_some_and(|r| r != p.model_root) {
        return no(V4Site::Statement, NAME_MODEL_ROOT);
    }
    if o.expect_statement.is_some_and(|d| d != p.statement_digest()) {
        return no(V4Site::Statement, NAME_M1_STMT_PIN);
    }
    let stmt = bwd_head::ce_scale(&p.loss_mask, p.shape.1)?;
    let got = bwd_head::check_ce_scale(stmt, Some((p.ce_scale.n, p.ce_scale.bits)))?;
    if got != p.ce_scale {
        return no(V4Site::Input, format!("{}: wire {:?}, statement {got:?}", bwd_head::NAME_CE_SCALE, p.ce_scale));
    }
    check_end_at(&end_statement(p, model, boundary), p.shape)?;
    Ok((model, boundary))
}

/// The carrier's `t`: its constant SB14 and forward-shape records go here.
struct Sink;

impl TChain for Sink {
    fn absorb_bytes(&mut self, _: &[u8]) {}
    fn digest(&self) -> [u8; 32] {
        [0; 32]
    }
}

/// A format-8 section of `L` empty layers, the file's roots, no `O_end`.
fn carrier_section(p: &M1BwdWireProof) -> Vec<u8> {
    use crate::fasr_next::cast_exact::LayerProof;
    let empty = LayerProof::<E> {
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
    let mode7 = p.mode == MODE_H1K3E;
    let mut w = Vec::new();
    wire::put_u32(&mut w, FORMAT_V4);
    wire::put_u64(&mut w, u64::from(p.shape.2));
    w.extend_from_slice(&1u16.to_le_bytes());
    for l in 0..p.shape.2 {
        wire::put_u32(&mut w, l);
        wire::put_u32(&mut w, crate::skel::full::FULL_VERSION_C2P);
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, 0);
        crate::skel::put_layer_v4(&mut w, &empty);
        wire::put_len(&mut w, 0);
        w.extend_from_slice(&[0u8; 32]);
        if mode7 {
            w.extend_from_slice(&[0u8; 32]);
        }
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, 0);
    }
    w.extend_from_slice(&p.model_root);
    w.extend_from_slice(&p.boundary_root);
    if let Some(m) = &p.mask_root {
        w.extend_from_slice(m);
    }
    wire::put_u64(&mut w, 0);
    w
}

/// The `V4Verifier` that holds `Lambda`, the layer phases and the screen.
fn carrier(p: &M1BwdWireProof) -> Result<V4Verifier, Refused> {
    let sb13 = StatementBlock13 {
        fp8_grid: GRID_OCP448,
        fp8_tie: TIE_EVEN,
        rope_theta: 500_000.0,
        llama3: None,
        weights_sha256: [0; 32],
        tokenizer_sha256: [0; 32],
        chat_template_sha256: [0; 32],
        date_string: Vec::new(),
        rope_table_digest: [0; 32],
        silu_table_digest: [0; 32],
    };
    let st = V4Stmt {
        sv: StatementVersion { stmt_version: STMT_DEV_C1B, field_id: FIELD_GL3, sb13: Some(sb13), n_g: Some(1) },
        design: Some(LayerDesign(LD_FULL | LD_C2P)),
        shape: p.shape,
        mode: p.mode,
        hiding: HidingPolicy(p.hiding_byte),
        token_ids: true,
        model_root: None,
        boundary_root: None,
        pins: None,
    };
    let mut v = V4Verifier::new(st, &carrier_section(p), Doors::Record)?;
    v.st.design = Some(LayerDesign(BWD_DESIGN));
    if bwd::bwd_opts(v.st.design) != PeOpts::M1_BWD {
        return no(V4Site::Statement, bwd::NAME_BWD_DESIGN);
    }
    Ok(v)
}

/// Each extra single on 1 whole slot, never `msc`; then C-6 (backward slots).
fn push_singles(v: &mut V4Verifier, p: &M1BwdWireProof) -> Result<(), Refused> {
    let (_, s, l) = p.shape;
    let Some(table) = boundary_slot_table_opts(s, l, PeOpts::M1_BWD) else {
        return no(V4Site::Shape, format!("{}: PE{:?}", bwd::NAME_BWD_LAYOUT, p.shape));
    };
    for c in &p.extra_o6_singles {
        let Some(slot) = table.iter().find(|x| x.offset == c.offset && x.log_size == c.log_size) else {
            return no(V4Site::Input, format!("{NAME_M1_SINGLE_SLOT}: cell {}, 2^{}", c.offset, c.log_size));
        };
        if slot.name == "msc" {
            return no(V4Site::Input, NAME_M1_MSC_SINGLE);
        }
        if c.point.len() != c.log_size as usize {
            return no(V4Site::Input, format!("{NAME_M1_SINGLE_SLOT}: {} has {} coordinates", slot.name, c.point.len()));
        }
        v.claim(ORACLE_BOUNDARY, c.clone())?;
    }
    v.check_no_clear_grad()
}

type Armed = Option<Box<dyn std::any::Any>>;

fn arm(m: Option<VerifyMutant>) -> Result<Armed, String> {
    let Some(m) = m else {
        return Ok(None);
    };
    #[cfg(any(test, feature = "test-support"))]
    {
        let g: Box<dyn std::any::Any> = match m {
            VerifyMutant::SkipFinals => Box::new(bwd::DsMutant::skip_finals()),
            VerifyMutant::SkipBind => Box::new(bwd::DsMutant::skip_bind()),
            VerifyMutant::WrongCeScale => Box::new(bwd_head::HeadMutant::scale_from_proof()),
        };
        Ok(Some(g))
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        Err(format!("mutant {}: REFUSED {NAME_M1_MUTANT}", m.name()))
    }
}

fn replay_inner(p: &M1BwdWireProof, o: &VerifyOpts) -> Result<M1Replay, String> {
    let (model, boundary) = screen(p, o).map_err(at("screen"))?;
    let mut v = carrier(p).map_err(at("carrier"))?;
    push_singles(&mut v, p).map_err(at("singles"))?;

    let tr = at("transcript");
    let mut t = Transcript::new(LABEL);
    let mut sink = Sink;
    v.absorb_sb14(&mut sink).map_err(&tr)?;
    v.absorb_mr14(&mut sink).map_err(&tr)?;
    v.absorb_br14(&mut sink).map_err(&tr)?;
    let (mr14, br14) = root_records(p, model, boundary);
    absorb_m1_statement(&mut t, &p.statement_bytes(), p.adamw_mr_next.as_ref(), &mr14, &br14);
    let tok = absorb_root6(&v, &mut TView::new(&mut t)).map_err(&tr)?;
    for l in 0..p.shape.2 {
        v.p2(l).map_err(&tr)?;
    }
    let mut run = DsRun::new(&v, tok, p.ds_scales, p.loss_mask.clone()).map_err(&tr)?;

    let n = run.schedule().len();
    if p.units.len() != n {
        let why = format!("{NAME_DS_SCHEDULE}: {} units on the wire, {n} scheduled", p.units.len());
        return Err(at("units")(Refused { site: V4Site::Statement, why }));
    }
    let Some(g) = PeGeo::of_shape(p.shape) else {
        return Err(at("units")(Refused { site: V4Site::Shape, why: bwd::NAME_BWD_LAYOUT.into() }));
    };
    for (i, u) in p.units.iter().enumerate() {
        let Some(spec) = run.next_spec().cloned() else {
            return Err(format!("unit {i}: REFUSED {NAME_DS_SCHEDULE}"));
        };
        let name = spec.name();
        let ue = |e: Refused| format!("unit {i} {name}: {}", e.line());
        let bad = |why: String| ue(Refused { site: V4Site::Input, why });
        let given = match (spec.kind.source(), spec.kind.point_log(&g)) {
            (PointSource::Given, Some(lg)) => {
                v.challenge_ok().map_err(ue)?;
                let drawn = given_point(&mut t, lg as usize);
                if u.given_point.as_deref() != Some(drawn.as_slice()) {
                    return Err(bad(format!("{NAME_DS_POINT}: {name}: the wire copy is not the verifier's draw")));
                }
                Some(drawn)
            }
            _ if u.given_point.is_some() => return Err(bad(format!("{NAME_DS_POINT}: {name} takes no given point"))),
            _ => None,
        };
        if (spec.kind == DsKind::Scatter) != u.a_scat.is_some() {
            return Err(bad(format!("{NAME_M1_SCATTER}: {name}")));
        }
        let unit = MaskedUnit { mu_t: Some(u.mu_t), rounds: &u.round_polys, finals: &u.finals };
        run.unit(&mut v, &mut TView::new(&mut t), &unit, given.as_deref(), u.a_scat).map_err(ue)?;
    }

    let mut finals_waived = 0usize;
    if o.receivers == Receivers::Waived {
        for spec in run.schedule().to_vec() {
            for atom in 0..spec.final_layers().len() {
                run.ledger().take(&spec.name(), atom).map_err(at("ledger"))?;
                finals_waived += 1;
            }
        }
    }
    run.finish(&v).map_err(at("finish"))?;

    let lam = v.lambda();
    let got = (lam.model.len(), lam.boundary.len(), lam.lin.len());
    let want = (0, p.extra_o6_singles.len(), n);
    if got != want {
        let why = format!("{NAME_COUNT_SCHED}: (model, boundary, linear) {got:?}, want {want:?}");
        return Err(at("count")(Refused { site: V4Site::Input, why }));
    }
    v.check_no_clear_grad().map_err(at("o_end"))?;
    let commitments = v.end_commitments(model, boundary);
    let singles = commitments
        .iter()
        .map(|c| match c.oracle {
            ORACLE_MODEL => lam.model.clone(),
            ORACLE_BOUNDARY => lam.boundary.clone(),
            _ => Vec::new(),
        })
        .collect();
    Ok(M1Replay {
        model,
        boundary,
        est: end_statement(p, model, boundary),
        commitments,
        singles,
        lin: lam.lin.clone(),
        finals_waived,
        t,
    })
}

/// Everything before `O_end`. The prover opens `O_end` on these claims and
/// on [`m1_end_chain`] at `t`'s digest.
pub fn replay_m1_bwd(p: &M1BwdWireProof, o: &VerifyOpts) -> Result<M1Replay, String> {
    let _armed = arm(o.mutant)?;
    replay_inner(p, o)
}

/// [`verify_m1_bwd_proof_with`] with receivers required, statement unpinned.
pub fn verify_m1_bwd_proof(
    proof: &M1BwdWireProof,
    expect_model_root: Option<[u8; 32]>,
    mutant: Option<VerifyMutant>,
) -> Result<VerifySummary, String> {
    verify_m1_bwd_proof_with(proof, &VerifyOpts { expect_model_root, mutant, ..VerifyOpts::default() })
}

pub fn verify_m1_bwd_proof_with(p: &M1BwdWireProof, o: &VerifyOpts) -> Result<VerifySummary, String> {
    let _armed = arm(o.mutant)?;
    let mut r = replay_inner(p, o)?;
    let mut ch = m1_end_chain(p, &r.t.digest())?;
    verify_end(&mut ch, &r.est, &SETTLED, &r.commitments, &r.singles, &r.lin, &p.oend_wire)
        .map_err(|e| at("o_end")(e.into()))?;
    r.t.absorb_bytes(SYNC);
    r.t.absorb_bytes(&ch.digest());
    Ok(VerifySummary {
        shape: p.shape,
        mode: p.mode,
        n_units: p.units.len(),
        n_lin_claims: r.lin.len(),
        n_o5_singles: p.extra_o5_singles.len(),
        n_o6_singles: p.extra_o6_singles.len(),
        oend_bytes: p.oend_wire.len(),
        finals_waived: r.finals_waived,
        model_root_pinned: o.expect_model_root.is_some(),
        statement_pinned: o.expect_statement.is_some(),
        mutant: o.mutant,
        statement_digest: p.statement_digest(),
        transcript_digest: r.t.digest(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::v4::BoundarySlot;
    use crate::fasr_next::field::ChallengeField;
    use crate::fasr_next::fs::absorb_ext;
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
    use crate::goldilocks::{ext_from_coords, Goldilocks};
    use crate::skel::v4v::bwd::{
        ds_degs, ds_schedule, ds_slot_log, DS_RHO, NAME_DS_UNBOUND, NAME_GRAD_CLEAR, NAME_PE_DIMS,
    };
    use ark_ff::{One, UniformRand};
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    const NANO: (u32, u32, u32) = (1, 256, 8);
    const NANO_PD: [u32; 7] = [8, 256, 256, 4, 1, 64, 1024];
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const SENT: u64 = 0x5E57_1E57_0000_0001;

    /// The events of `t` written again from the module doc; fills the given
    /// points and returns the digest of `t` before `O_end`.
    fn twin(p: &mut M1BwdWireProof) -> [u8; 32] {
        let mut t = Transcript::new(LABEL);
        let (mr14, br14) = m1_root_records(p).unwrap();
        absorb_m1_statement(&mut t, &p.statement_bytes(), p.adamw_mr_next.as_ref(), &mr14, &br14);
        TView::new(&mut t).absorb(MSC_ROOT6, &p.boundary_root);
        let g = PeGeo::of_shape(p.shape).unwrap();
        for (s, u) in ds_schedule(&g, p.gains).iter().zip(p.units.iter_mut()) {
            let mut ch = TView::new(&mut t);
            let sub = || ds_slot_log(&g, &s.slot).unwrap() - s.head.1.trailing_zeros();
            let lg = s.kind.point_log(&g).unwrap_or_else(sub) as usize;
            match s.kind.source() {
                PointSource::Fresh => {
                    let _: Vec<E> = challenges(&mut ch, DS_RHO, lg);
                }
                PointSource::Given => u.given_point = Some(challenges(&mut ch, M1_GIVEN, lg)),
                PointSource::Split => {}
            }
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
        t.digest()
    }

    /// A Nano mode-7 file with random units of the scheduled shapes and a
    /// junk `O_end` wire: every check up to `O_end` passes.
    fn fixture(seed: u64) -> M1BwdWireProof {
        let g = PeGeo::of_shape(NANO).unwrap();
        let mut r = StdRng::seed_from_u64(seed);
        let mut units = Vec::new();
        for s in ds_schedule(&g, true) {
            let (k, base, nf) = s.kind.rounds(&g);
            let mut round_polys = Vec::new();
            for d in ds_degs(k, base, nf).0 {
                round_polys.push((0..d).map(|_| E::rand(&mut r)).collect());
            }
            let a_scat = (s.kind == DsKind::Scatter).then(|| E::rand(&mut r));
            let mu_t = E::rand(&mut r);
            let finals = (0..nf).map(|_| E::rand(&mut r)).collect();
            units.push(WireDsUnit { given_point: None, a_scat, mu_t, round_polys, finals });
        }
        let mut p = M1BwdWireProof {
            shape: NANO,
            pd_dims: NANO_PD,
            bwd: true,
            gains: true,
            mode: MODE_H1K3E,
            hiding_byte: MODE7_HIDING,
            loss_mask: LossMask::Full,
            ce_scale: bwd_head::ce_scale(&LossMask::Full, NANO.1).unwrap(),
            ds_scales: DsScales::default(),
            sb14_digest: [3; 32],
            model_root: [5; 32],
            boundary_root: [6; 32],
            mask_root: Some([7; 32]),
            units,
            extra_o5_singles: Vec::new(),
            extra_o6_singles: Vec::new(),
            oend_wire: vec![0xA5; 64],
            adamw_mr_next: None,
        };
        twin(&mut p);
        p
    }

    fn waived() -> VerifyOpts {
        VerifyOpts { receivers: Receivers::Waived, ..VerifyOpts::default() }
    }

    fn slot(name: &str) -> BoundarySlot {
        let t = boundary_slot_table_opts(NANO.1, NANO.2, PeOpts::M1_BWD).unwrap();
        t.into_iter().find(|x| x.name == name).unwrap()
    }

    fn ge(x: u64) -> gf::E {
        let mut b = [0u8; 24];
        b[..8].copy_from_slice(&x.to_le_bytes());
        gf::E::from_bytes(&b).unwrap()
    }

    fn claim_on(s: &BoundarySlot) -> Claim {
        Claim { offset: s.offset, log_size: s.log_size, point: (0..s.log_size).map(|i| ge(u64::from(i) + 2)).collect(), value: ge(SENT) }
    }

    fn find(b: &[u8], x: u64) -> Vec<usize> {
        let n = x.to_le_bytes();
        b.windows(8).enumerate().filter(|(_, w)| *w == n).map(|(i, _)| i).collect()
    }

    /// Author: Deepak Buddha. The codec round-trips byte-exact, also with a
    /// public mask, singles on both oracles and the next model root.
    #[test]
    fn the_codec_round_trips_byte_exact() {
        let mut p = fixture(1);
        let b = p.encode();
        assert_eq!(M1BwdWireProof::decode(&b).as_ref(), Ok(&p));
        assert_eq!(M1BwdWireProof::decode(&b).unwrap().encode(), b);
        assert!(p.units.iter().any(|u| u.given_point.is_some()) && p.units.iter().any(|u| u.a_scat.is_some()));
        let tokens: Vec<bool> = (0..NANO.1).map(|i| i % 3 != 0).collect();
        p.loss_mask = LossMask::Public(RowMask::from_tokens(&tokens));
        p.extra_o5_singles = vec![claim_on(&slot("x0"))];
        p.extra_o6_singles = vec![claim_on(&slot("x0")), claim_on(&slot("g_wq_0"))];
        p.adamw_mr_next = Some([9; 32]);
        let b = p.encode();
        assert_eq!(M1BwdWireProof::decode(&b).as_ref(), Ok(&p));
        assert_eq!(M1BwdWireProof::decode(&b).unwrap().encode(), b);
    }

    /// Author: Deepak Buddha. A byte left over and every strict prefix are
    /// refused.
    #[test]
    fn the_codec_refuses_trailing_bytes_and_every_truncation() {
        let mut p = fixture(2);
        p.units.truncate(4);
        p.extra_o6_singles = vec![claim_on(&slot("x0"))];
        p.adamw_mr_next = Some([1; 32]);
        let b = p.encode();
        let mut extra = b.clone();
        extra.push(0);
        assert_eq!(M1BwdWireProof::decode(&extra), Err(WireError::TrailingBytes));
        let mut n = 0usize;
        for cut in 0..b.len() {
            assert!(M1BwdWireProof::decode(&b[..cut]).is_err(), "prefix of {cut} bytes");
            n += 1;
        }
        assert!(n == b.len() && n > 1000, "{n} prefixes");
    }

    /// Author: Deepak Buddha. A limb `>= p` (unit and claim fields), a bool
    /// byte 2, unknown tags, a bad frame and a non-canonical public mask.
    #[test]
    fn the_codec_refuses_non_canonical_values_and_unknown_tags() {
        let mut p = fixture(3);
        p.units.truncate(2);
        p.units[0].mu_t = ext_from_coords([Goldilocks::from(SENT), Goldilocks::from(2u64), Goldilocks::from(3u64)]);
        p.extra_o6_singles = vec![claim_on(&slot("x0"))];
        let b = p.encode();
        let dec = |c: &[u8]| M1BwdWireProof::decode(c).err();
        let hits = find(&b, SENT);
        assert_eq!(hits.len(), 2, "mu_t and the single's value");
        for &i in &hits {
            for bad in [P, u64::MAX] {
                let mut c = b.clone();
                c[i..i + 8].copy_from_slice(&bad.to_le_bytes());
                assert_eq!(dec(&c), Some(WireError::NonCanonical), "limb at {i}");
            }
        }
        let flags = 8 + 4 + 12 + 28;
        let set = |i: usize, v: u8| {
            let mut c = b.clone();
            c[i] = v;
            dec(&c)
        };
        let cases = [
            (0, b'X', WireError::BadFraming),
            (8, 2, WireError::BadFraming),
            (flags, 2, WireError::NonCanonical),
            (flags + 1, 2, WireError::NonCanonical),
            (flags + 2, 5, WireError::BadTag),
            (flags + 3, 3, WireError::BadTag),
            (flags + 4, 2, WireError::BadTag),
        ];
        for (i, v, want) in cases {
            assert_eq!(set(i, v), Some(want), "byte {i} = {v}");
        }
        let mut q = p.clone();
        q.loss_mask = LossMask::Public(RowMask::from_tokens(&[true; 10]));
        let b = q.encode();
        assert_eq!(M1BwdWireProof::decode(&b).as_ref(), Ok(&q));
        let (n_at, bits_at) = (flags + 5, flags + 9);
        assert_eq!(&b[n_at..bits_at], &10u32.to_le_bytes());
        let flip = |i: usize, m: u8| {
            let mut c = b.clone();
            c[i] ^= m;
            M1BwdWireProof::decode(&c).err()
        };
        assert_eq!(flip(bits_at + 1, 1 << 1), Some(WireError::NonCanonical), "last row set");
        assert_eq!(flip(bits_at + 1, 1 << 7), Some(WireError::NonCanonical), "padding bit");
        assert_eq!(flip(n_at, 10), Some(WireError::NonCanonical), "zero rows");
    }

    /// Author: Deepak Buddha. An honest-shaped file runs all 142 units on the
    /// twin's `t` and reaches `O_end` with receivers waived; the default
    /// refuses the unbound finals, and `skip_bind` lets them pass. No D-s
    /// term opens oracle 5, so `O_end` refuses the model commitment unopened.
    #[test]
    fn an_honest_shape_runs_every_unit_and_reaches_o_end() {
        let mut p = fixture(4);
        let want = twin(&mut p);
        let r = match replay_m1_bwd(&p, &waived()) {
            Ok(r) => r,
            Err(e) => panic!("{e}"),
        };
        assert_eq!(r.t.digest(), want, "the twin's t");
        assert_eq!((r.lin.len(), r.finals_waived, r.commitments.len()), (142, 282, 3));
        assert_eq!(r.singles.iter().map(Vec::len).sum::<usize>(), 0);
        assert_eq!((r.model, r.boundary), ((26, 6), (24, 3)));
        assert!(r.lin.iter().flat_map(|c| &c.terms).all(|t| t.oracle == ORACLE_BOUNDARY));
        let e = verify_m1_bwd_proof_with(&p, &waived()).unwrap_err();
        assert!(e.starts_with("o_end:") && e.contains("commitment with 0 claims"), "{e}");
        let e = verify_m1_bwd_proof(&p, None, None).unwrap_err();
        assert!(e.starts_with("finish:") && e.contains(NAME_DS_UNBOUND), "{e}");
        let e = verify_m1_bwd_proof(&p, None, Some(VerifyMutant::SkipBind)).unwrap_err();
        assert!(e.starts_with("o_end:"), "control: {e}");
    }

    /// Author: Deepak Buddha. With `TV_M1_FIXTURE_OUT` set, writes an honest
    /// shape (junk O_end) for the CLI smoke; it decodes back either way.
    #[test]
    fn the_cli_smoke_fixture_decodes_back() {
        let p = fixture(9);
        let b = p.encode();
        assert_eq!(M1BwdWireProof::decode(&b).as_ref(), Ok(&p));
        if let Some(path) = std::env::var_os("TV_M1_FIXTURE_OUT") {
            std::fs::write(path, &b).unwrap();
        }
    }

    /// Author: Deepak Buddha. With the finals not absorbed, `t` drifts and the
    /// next given point is refused.
    #[test]
    fn skip_finals_moves_the_next_given_point() {
        let p = fixture(5);
        assert!(verify_m1_bwd_proof_with(&p, &waived()).unwrap_err().starts_with("o_end:"), "control");
        let o = VerifyOpts { mutant: Some(VerifyMutant::SkipFinals), ..waived() };
        let e = verify_m1_bwd_proof_with(&p, &o).unwrap_err();
        assert!(e.starts_with("unit ") && e.contains(NAME_DS_POINT), "{e}");
        let i: usize = e["unit ".len()..].split(' ').next().unwrap().parse().unwrap();
        assert!(i >= 1, "{e}");
    }

    /// Author: Deepak Buddha. A CE count off the statement is refused; the
    /// mutant that reads the scale from the file lets it pass. A mantissa
    /// off the scale word is refused in both.
    #[test]
    fn a_ce_count_off_the_statement_is_refused_and_the_mutant_lets_it_pass() {
        let mut p = fixture(6);
        p.ce_scale.n -= 1;
        twin(&mut p);
        let e = verify_m1_bwd_proof_with(&p, &waived()).unwrap_err();
        assert!(e.starts_with("screen:") && e.contains(bwd_head::NAME_CE_SCALE), "{e}");
        let o = VerifyOpts { mutant: Some(VerifyMutant::WrongCeScale), ..waived() };
        let e = verify_m1_bwd_proof_with(&p, &o).unwrap_err();
        assert!(e.starts_with("o_end:"), "control: {e}");
        let mut q = fixture(6);
        q.ce_scale.mant ^= 1;
        twin(&mut q);
        for o in [waived(), o] {
            let e = verify_m1_bwd_proof_with(&q, &o).unwrap_err();
            assert!(e.starts_with("screen:") && e.contains(bwd_head::NAME_CE_SCALE), "{e}");
        }
    }

    /// Author: Deepak Buddha. A single on a gradient slot is refused by C-6,
    /// on `msc` or off a whole slot by name; a forward slot passes.
    #[test]
    fn a_clear_gradient_single_is_refused_and_a_forward_single_passes() {
        let base = fixture(7);
        let with = |c: Claim| {
            let mut p = base.clone();
            p.extra_o6_singles = vec![c];
            verify_m1_bwd_proof_with(&p, &waived()).unwrap_err()
        };
        let mut off = claim_on(&slot("x0"));
        off.offset += 1;
        let mut short = claim_on(&slot("x0"));
        short.point.pop();
        let cases = [
            (claim_on(&slot("g_wq_0")), NAME_GRAD_CLEAR),
            (claim_on(&slot("g_embedding")), NAME_GRAD_CLEAR),
            (claim_on(&slot("msc")), NAME_M1_MSC_SINGLE),
            (off, NAME_M1_SINGLE_SLOT),
            (short, NAME_M1_SINGLE_SLOT),
        ];
        let mut n = 0;
        for (c, name) in cases {
            let e = with(c);
            assert!(e.starts_with("singles:") && e.contains(name), "{e}");
            n += 1;
        }
        assert_eq!(n, 5);
        let e = with(claim_on(&slot("x0")));
        assert!(e.starts_with("o_end:"), "control: {e}");
    }

    /// Author: Deepak Buddha. Mode 7: a single on oracle 5 is refused before
    /// any event.
    #[test]
    fn mode7_refuses_a_weight_single_before_any_event() {
        let mut p = fixture(8);
        p.extra_o5_singles = vec![Claim { offset: 0, log_size: 1, point: vec![ge(1)], value: ge(2) }];
        let e = verify_m1_bwd_proof_with(&p, &waived()).unwrap_err();
        assert!(e.starts_with("screen:") && e.contains(NAME_M1_O5_SINGLE), "{e}");
    }

    /// Author: Deepak Buddha. A given point is the verifier's own draw: a
    /// changed or missing copy, a copy on a fresh unit, a missing scatter
    /// leg and a missing unit are refused at their unit.
    #[test]
    fn a_given_point_is_the_verifiers_draw_never_the_wire() {
        let p = fixture(9);
        let g = PeGeo::of_shape(NANO).unwrap();
        let sched = ds_schedule(&g, true);
        let first = |f: &dyn Fn(&bwd::DsSpec) -> bool| sched.iter().position(f).unwrap();
        let gi = first(&|s| s.kind.source() == PointSource::Given);
        let fi = first(&|s| s.kind.source() == PointSource::Fresh);
        let si = first(&|s| s.kind == DsKind::Scatter);
        let mut moved = p.clone();
        moved.units[gi].given_point.as_mut().unwrap()[0] += E::one();
        let mut dropped = p.clone();
        dropped.units[gi].given_point = None;
        let mut on_fresh = p.clone();
        on_fresh.units[fi].given_point = Some(vec![E::one()]);
        let mut no_leg = p.clone();
        no_leg.units[si].a_scat = None;
        let cases = [(moved, gi, NAME_DS_POINT), (dropped, gi, NAME_DS_POINT), (on_fresh, fi, NAME_DS_POINT), (no_leg, si, NAME_M1_SCATTER)];
        let mut n = 0;
        for (q, i, name) in cases {
            let e = verify_m1_bwd_proof_with(&q, &waived()).unwrap_err();
            assert!(e.starts_with(&format!("unit {i} ")) && e.contains(name), "{e}");
            n += 1;
        }
        assert_eq!(n, 4);
        let mut short = p.clone();
        short.units.pop();
        let e = verify_m1_bwd_proof_with(&short, &waived()).unwrap_err();
        assert!(e.starts_with("units:") && e.contains(NAME_DS_SCHEDULE), "{e}");
    }

    /// Author: Deepak Buddha. The screen refuses by name before any event;
    /// the model-root and statement pins bind.
    #[test]
    fn the_screen_refuses_by_name_and_the_pins_bind() {
        let p = fixture(10);
        let cases: [(fn(&mut M1BwdWireProof), &str); 6] = [
            (|q| (q.mode, q.hiding_byte) = (0, 0), NAME_M1_MODE),
            (|q| q.bwd = false, NAME_M1_OPTS),
            (|q| q.gains = false, NAME_M1_OPTS),
            (|q| q.pd_dims[6] = 512, NAME_PE_DIMS),
            (|q| q.hiding_byte = 0, NAME_M1_HIDING),
            (|q| q.mask_root = None, NAME_MASK_ROOT),
        ];
        for (f, name) in cases {
            let mut q = p.clone();
            f(&mut q);
            let e = verify_m1_bwd_proof_with(&q, &waived()).unwrap_err();
            assert!(e.starts_with("screen:") && e.contains(name), "{e}");
        }
        let pin = |m: Option<[u8; 32]>, s: Option<[u8; 32]>| VerifyOpts { expect_model_root: m, expect_statement: s, ..waived() };
        let run = |o: VerifyOpts| verify_m1_bwd_proof_with(&p, &o).unwrap_err();
        assert!(run(pin(Some([0; 32]), None)).contains(NAME_MODEL_ROOT));
        assert!(run(pin(None, Some([0; 32]))).contains(NAME_M1_STMT_PIN));
        assert!(run(pin(Some(p.model_root), Some(p.statement_digest()))).starts_with("o_end:"), "control");
        let mut q = p.clone();
        q.ds_scales.s_a_n1 = 1;
        assert_ne!(q.statement_digest(), p.statement_digest(), "the pin covers the D-s scales");
    }

    /// Author: Deepak Buddha. The prover's root6 helper frames the same bytes
    /// as the verifier's `absorb_root6`.
    #[test]
    fn the_root6_helper_frames_like_the_verifier() {
        let p = fixture(11);
        let mut v = carrier(&p).unwrap();
        v.absorb_sb14(&mut Sink).unwrap();
        v.absorb_mr14(&mut Sink).unwrap();
        v.absorb_br14(&mut Sink).unwrap();
        let mut a = Transcript::new(LABEL);
        assert!(absorb_root6(&v, &mut TView::new(&mut a)).unwrap().is_some());
        let mut b = Transcript::new(LABEL);
        absorb_m1_root6(&mut b, &p.boundary_root);
        assert_eq!(a.digest(), b.digest());
        let mut c = Transcript::new(LABEL);
        absorb_m1_root6(&mut c, &[0; 32]);
        assert_ne!(a.digest(), c.digest(), "another root");
    }

    /// Author: Deepak Buddha. The `SB14` stub and the statement events have
    /// their layout; the frames equal `TView`'s.
    #[test]
    fn the_sb14_stub_and_the_statement_events_have_their_layout() {
        let s = sb14_stub(&[0xAB; 32], MODE_H1K3E);
        assert_eq!(s.len(), 43);
        assert_eq!((&s[..8], &s[8..11], &s[11..]), (&b"TVM1SB14"[..], &[0xF5, 7, 0x38][..], &[0xAB; 32][..]));
        struct Rec(Vec<Vec<u8>>);
        impl TChain for Rec {
            fn absorb_bytes(&mut self, b: &[u8]) {
                self.0.push(b.to_vec());
            }
            fn digest(&self) -> [u8; 32] {
                [0; 32]
            }
        }
        let p = fixture(12);
        let (mr, br) = m1_root_records(&p).unwrap();
        assert_eq!((mr.log_n, mr.log_m, br.log_n, br.log_m, mr.mode), (26, 6, 24, 3, 7));
        let (mut a, mut b) = (Rec(Vec::new()), Rec(Vec::new()));
        absorb_m1_statement(&mut a, &p.statement_bytes(), None, &mr, &br);
        absorb_m1_statement(&mut b, &p.statement_bytes(), Some(&[1; 32]), &mr, &br);
        assert_eq!((a.0.len(), a.0[2].len(), a.0[3].len()), (4, 53, 53));
        assert_ne!(a.0[1], b.0[1], "the next root is bound");
        let mut t1 = Transcript::new(LABEL);
        absorb_m1_statement(&mut t1, b"stmt", None, &mr, &br);
        let mut t2 = Transcript::new(LABEL);
        TView::new(&mut t2).absorb(M1_STMT, b"stmt");
        TView::new(&mut t2).absorb(M1_NEXT, &[0]);
        t2.absorb_bytes(&mr.bytes());
        t2.absorb_bytes(&br.bytes());
        assert_eq!(t1.digest(), t2.digest());
    }

    /// Author: Deepak Buddha. The PASS line names each open part; a fully
    /// bound run has no qualifier. Mutant names round-trip.
    #[test]
    fn the_pass_line_names_what_it_leaves_open() {
        let s = VerifySummary {
            shape: NANO,
            mode: 7,
            n_units: 142,
            n_lin_claims: 142,
            n_o5_singles: 0,
            n_o6_singles: 0,
            oend_bytes: 10,
            finals_waived: 282,
            model_root_pinned: false,
            statement_pinned: false,
            mutant: Some(VerifyMutant::SkipBind),
            statement_digest: [0; 32],
            transcript_digest: [1; 32],
        };
        let l = s.pass_line(1.5);
        let wants = [
            "TV_M1_VERIFY PASS (PARTIAL: ",
            "MUTANT skip_bind",
            "282 D-s finals unbound",
            "statement unpinned",
            "model root unpinned",
            "shape=(1,256,8) mode=7 units=142 lin=142 o5_singles=0 o6_singles=0 oend_bytes=10 elapsed_s=1.500",
        ];
        for w in wants {
            assert!(l.contains(w), "{w}: {l}");
        }
        let full = VerifySummary { finals_waived: 0, model_root_pinned: true, statement_pinned: true, mutant: None, ..s };
        assert!(full.pass_line(0.0).starts_with("TV_M1_VERIFY PASS shape=(1,256,8) "));
        for m in [VerifyMutant::SkipFinals, VerifyMutant::SkipBind, VerifyMutant::WrongCeScale] {
            assert_eq!(VerifyMutant::parse(m.name()), Some(m));
        }
        assert_eq!(VerifyMutant::parse("skip"), None);
    }
}
