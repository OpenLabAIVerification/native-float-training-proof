//! Full-layer path (`ZKML_SKEL=full`): every attention cast site of the layer
//! except `x2`, every requant head and every exp head as ONE staged layer
//! (`LayerV`): 1 phase-1 commit (P2, before the head), 1 prologue (1 range
//! table), the units in the port's call order, 1 epilogue (1 LogUp* instance).
//!
//! Interim dual chain (lead D-a): the new arguments run on 1 BLAKE3 chain `C`
//! per proof next to the port's SHA-256 transcript `t`. Sync frames: `C`
//! absorbs `t`'s digest before every unit, before the prologue, before the
//! epilogue and after each block's port matmul; `t` absorbs `C`'s digest after
//! P2, after every unit, before each block's port matmul and after the
//! epilogue. Openings are deferred to the layer end and made on `t` with the
//! port's Ligero (each (id, point, value) framed before its queries).

use std::sync::{Arc, Mutex};

use ark_ff::{One, Zero};

use crate::fasr_next::cast_exact::{
    CastClaim, CastInst, ColSlot, CommitId, LayerP2, LayerProof, LayerStmt, LayerV, Pcs, Root, C2P_CAST_Y, C2P_EXP_Y,
};
use crate::fasr_next::exp::ExpLayer;
use crate::fasr_next::field::{ChallengeField, B};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use crate::fasr_next::range;
use crate::fasr_next::requant::{pow2, ReqInst};
use crate::goldilocks::Ext as E;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::proof_wire::ProofWire;
use crate::transcript::Transcript;
use zkml_verifier::fasr_next::{
    cast_kind, CastParams, ReqParams, REQ_DMB, REQ_FORM_H, REQ_QB, WMODE_COMMITTED, WMODE_VIRTUAL,
};
use zkml_verifier::wire::{self, Reader, WireError};

use super::stack_wire::get_layer_v4;
use super::{absorb_open_frame, absorb_p2, get_layer, p2_ids, put_layer, put_layer_v4, same_arity, POLICY};

/// Section version of the full-layer path (the per-site skeleton is 2).
pub const FULL_VERSION: u32 = 3;
/// Chain label of `C` (spec 2.2 init label).
pub const FULL_LABEL: &[u8] = b"fasr-skel/v1/full";
/// `C` absorbs the port transcript's digest under this tag.
pub const PORT_SYNC: Tag = Tag::new(b"skel/port_sync");

/// Public inputs of the layer statement (attention half, 1 layer).
#[derive(Clone, Debug)]
pub struct FullIn {
    /// The layer index (C2' T1 and salt labels carry it).
    pub layer: u16,
    pub ns: usize,
    pub nm: usize,
    pub nd: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub n1_frac: u32,
    pub rope_out_frac: u32,
    pub v_pre_frac: u32,
    /// Requant output frac: `avn` (head domain) or `attn` (`U` domain).
    pub out_frac: u32,
    pub order: u8,
    pub num_fracs: Vec<u32>,
    pub cfg: crate::wide_exp::WideExpConfig,
    pub max_d: u64,
    /// `D_b[r]` per head, per block of the causal cover, per row.
    pub denoms: Vec<Vec<Vec<u64>>>,
    /// Option (c) at `mlp.h` (statement version 3 only).
    pub mlph: Option<MlpHIn>,
    /// The 5 MLP-half sites besides `mlp.h` (statement version 4 only).
    pub mlp_half: Option<super::v4sites::MlpHalfIn>,
    /// Form B1 at `mlp.h` (statement version 4 only; 11.3 (e)).
    pub h_b1: Option<MlpHB1In>,
}

/// Public inputs of the form B1 `mlp.h` instance (P1 rows `mlp.h_lo`, `mlp.h_op`).
#[derive(Clone, Copy, Debug)]
pub struct MlpHB1In {
    pub h_an: u32,
    pub n_vars: usize,
    pub n_c: u32,
    pub f_lo: u32,
    pub f: u32,
}

/// The `mlp.h` instance of form B1 from its public inputs.
pub fn mlph_b1_inst(m: &MlpHB1In) -> Option<CastInst> {
    let mh = crate::fasr_next::mlph::MlpH::for_b1(m.h_an, m.n_c, m.f_lo, m.f)?;
    Some(CastInst::mlp_h_v4(0, u32::try_from(m.n_vars).ok()?, m.h_an, m.f_lo, m.f, mh))
}

/// Public inputs of the option (c) `mlp.h` instance (spec 10.18).
#[derive(Clone, Debug)]
pub struct MlpHIn {
    /// The analytic frac of `h` (rule L6'): the port's ledger row derives it
    /// from the leaves and the validated operand frac and holds `h_frac` to it.
    pub h_an: u32,
    /// `h` has `2^n_vars` cells in blocks of `2^n_c`.
    pub n_vars: usize,
    pub n_c: u32,
    /// The P2 `hfracs`, 1 per block in block order.
    pub hfracs: Vec<u32>,
}

/// The `mlp.h` instance (instance 0), from its public inputs.
pub fn mlph_inst(m: &MlpHIn) -> Option<CastInst> {
    // `MlpH` adds the operand frac 9 to its leaf inputs: hand it `h_an - 9`.
    let lf = m.h_an.checked_sub(zkml_verifier::fasr_next::OPERAND_F)?;
    let mh = crate::fasr_next::mlph::MlpH::new(lf, 0, m.n_c, m.hfracs.clone())?;
    Some(CastInst::mlp_h_v3(0, u32::try_from(m.n_vars).ok()?, m.h_an, mh))
}

fn cast_inst(kind: u8, instance: u16, n_vars: usize, f: u32) -> Option<CastInst> {
    let committed = kind == cast_kind::N1_WIDE || kind == cast_kind::NORMED;
    let p = CastParams {
        kind,
        instance,
        q: super::fp8_quantizer(f, super::fp8_saturable(kind, super::stmt_version())),
        wide_frac: f,
        w_mode: if committed { WMODE_COMMITTED } else { WMODE_VIRTUAL },
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(super::stmt_version()) {
        return None;
    }
    CastInst::new(p)
}

/// R2' gate: the V cast table is capped from statement version 4 on.
pub fn r2p_on(sv: u8) -> bool {
    zkml_verifier::fasr_next::base_version(sv) >= zkml_verifier::fasr_next::STMT_V4
}

/// R2' per KV group: the largest V code magnitude `k_cap(g)` whose cells
/// cannot alias at the group's largest denominator `D_max(g)`. Query head `h`
/// belongs to group `h / (n_q / n_kv)`. `None` if the heads do not split over
/// the groups or no code passes (the statement is refused).
pub fn v_group_caps(fi: &FullIn) -> Option<Vec<u32>> {
    if fi.n_kv == 0 || fi.n_q % fi.n_kv != 0 || fi.denoms.len() != fi.n_q {
        return None;
    }
    let per = fi.n_q / fi.n_kv;
    (0..fi.n_kv)
        .map(|g| {
            let d_max = fi.denoms[g * per..(g + 1) * per].iter().flatten().flatten().copied().max()?;
            crate::fasr_next::requant::v_cap_code(d_max, fi.out_frac, REQ_QB)
        })
        .collect()
}

fn v_cast_inst(g: u16, n_vars: usize, f: u32, kcap: Option<u32>) -> Option<CastInst> {
    let kind = cast_kind::V;
    let p = CastParams {
        kind,
        instance: g,
        q: super::fp8_quantizer(f, super::fp8_saturable(kind, super::stmt_version())),
        wide_frac: f,
        w_mode: WMODE_VIRTUAL,
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(super::stmt_version()) {
        return None;
    }
    match kcap {
        Some(k) => CastInst::new_capped(p, k),
        None => CastInst::new(p),
    }
}

/// The layer statement from public data: casts `n1_wide`, `q_roped[h]`,
/// `k[g]`, `v[g]` (in that instance order), 1 requant and 1 exp head per
/// query head.
pub fn full_stmt(fi: &FullIn) -> Option<LayerStmt> {
    let (ns, nm, nd) = (fi.ns, fi.nm, fi.nd);
    if fi.n_q == 0 || fi.n_kv == 0 || fi.num_fracs.len() != fi.n_q || fi.denoms.len() != fi.n_q {
        return None;
    }
    let mut casts = vec![cast_inst(cast_kind::N1_WIDE, 0, ns + nm, fi.n1_frac)?];
    for h in 0..fi.n_q {
        casts.push(cast_inst(cast_kind::Q_ROPED, u16::try_from(h).ok()?, ns + nd, fi.rope_out_frac)?);
    }
    for g in 0..fi.n_kv {
        casts.push(cast_inst(cast_kind::K, u16::try_from(g).ok()?, ns + nd, fi.rope_out_frac)?);
    }
    let sv = super::stmt_version();
    let vcaps = if r2p_on(sv) { Some(v_group_caps(fi)?) } else { None };
    for g in 0..fi.n_kv {
        let kcap = vcaps.as_ref().map(|c| c[g]);
        casts.push(v_cast_inst(u16::try_from(g).ok()?, ns + nd, fi.v_pre_frac, kcap)?);
    }
    if let Some(m) = &fi.mlph {
        if sv != zkml_verifier::fasr_next::STMT_V3 || fi.mlp_half.is_some() {
            return None;
        }
        casts.push(mlph_inst(m)?);
    }
    if let Some(m) = &fi.mlp_half {
        if zkml_verifier::fasr_next::base_version(sv) != zkml_verifier::fasr_next::STMT_V4 {
            return None;
        }
        let [x2, normed, gate, out, x3] = super::v4sites::mlp_half_insts(sv, ns, nm, m)?;
        casts.extend([x2, normed, gate]);
        if let Some(b) = &fi.h_b1 {
            casts.push(mlph_b1_inst(b)?);
        }
        casts.extend([out, x3]);
    } else if fi.h_b1.is_some() {
        return None;
    }
    let c = super::exp_cfg(&fi.cfg);
    let tab = super::tab_exp(c)?;
    let sh = crate::cast_exact_ref::exp::ExpShape::new(c, nd, tab.lb).ok()?;
    let blocks = crate::resident::attn::sound::causal_blocks(ns, nd);
    let ok_d = |d: &Vec<Vec<u64>>| {
        d.len() == blocks.len() && d.iter().zip(&blocks).all(|(r, &(nrv, _, _))| r.len() == 1usize << nrv)
    };
    if !fi.denoms.iter().all(ok_d) {
        return None;
    }
    let ex = ExpLayer {
        log_s: ns,
        depth: blocks.len().checked_sub(1)?,
        lb: sh.lb,
        hb: sh.hb,
        span: sh.span,
        frac: fi.cfg.frac_bits,
        max_d: fi.max_d,
        tab: super::tab_exp_b(c)?,
        d: fi.denoms.clone(),
    };
    if ex.blocks() != blocks {
        return None;
    }
    let nc = match fi.order {
        zkml_verifier::fasr_next::REQ_ORDER_AVN => nd,
        zkml_verifier::fasr_next::REQ_ORDER_NONE => nm,
        _ => return None,
    };
    let mut reqs = Vec::with_capacity(fi.n_q);
    for h in 0..fi.n_q {
        let p = ReqParams {
            head: u16::try_from(h).ok()?,
            out_frac: fi.out_frac,
            num_frac: fi.num_fracs[h],
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars: u32::try_from(ns + nc).ok()?,
            order: fi.order,
            form: REQ_FORM_H,
        };
        reqs.push(ReqInst { p, row_vars: u32::try_from(ns).ok()?, d: ex.d_rows(h) });
    }
    let c2p = super::stages().c2p;
    Some(LayerStmt { layer: fi.layer, rt: range::RT, policy: POLICY, casts, reqs, exp: Some(ex), c2p, version: super::stmt_version() })
}

/// The index of cast `(kind, instance)` in the statement.
pub fn cast_index(st: &LayerStmt, kind: u8, instance: u16) -> Option<usize> {
    st.casts.iter().position(|c| c.p.kind == kind && c.p.instance == instance)
}

/// Parameter digest of `C`: the port transcript state at P2 and every
/// instance's public parameters.
pub fn param_digest(seed: &[u8; 32], st: &LayerStmt) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"fasr-skel/v1/pd");
    h.update(seed);
    for c in &st.casts {
        h.update(&c.p.to_bytes());
    }
    for r in &st.reqs {
        h.update(&r.p.to_bytes());
    }
    if let Some(ex) = &st.exp {
        for v in [ex.log_s, ex.depth, ex.lb as usize, ex.hb as usize, ex.span as usize] {
            h.update(&(v as u64).to_le_bytes());
        }
        h.update(&ex.frac.to_le_bytes());
        h.update(&ex.max_d.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The proof's chain `C`, shared between the staged layer and the glue.
#[derive(Clone)]
pub struct SharedChain(pub Arc<Mutex<Blake3Chain>>);

impl SharedChain {
    pub fn new(c: Blake3Chain) -> Self {
        SharedChain(Arc::new(Mutex::new(c)))
    }
    pub fn snapshot(&self) -> Blake3Chain {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl FsChain for SharedChain {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        taglog('A', tag, payload.len() as u64);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        taglog('S', tag, k as u64);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        taglog('I', tag, n);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).tx_state()
    }
}

// ---- T-SC1 instrumentation: the tag sequence of `C` (`SKEL_TAGLOG=<dir>`)

static TAGLOG: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);
static TAGLOG_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// One line per event of `C` (kind, tag, payload length or count) into
/// `<dir>/taglog_<pid>.txt`; off unless `SKEL_TAGLOG` names a directory.
fn taglog(kind: char, tag: Tag, n: u64) {
    let on = *TAGLOG_ON.get_or_init(|| {
        let Ok(dir) = std::env::var("SKEL_TAGLOG") else { return false };
        let path = std::path::Path::new(&dir).join(format!("taglog_{}.txt", std::process::id()));
        match std::fs::File::create(&path) {
            Ok(f) => {
                *TAGLOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::io::BufWriter::new(f));
                true
            }
            Err(_) => false,
        }
    });
    if on {
        use std::io::Write;
        if let Some(w) = TAGLOG.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = writeln!(w, "{kind} {} {n}", String::from_utf8_lossy(tag.bytes()));
        }
    }
}

/// Flush the tag log (layer end).
pub fn taglog_flush() {
    use std::io::Write;
    if let Some(w) = TAGLOG.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = w.flush();
    }
}

/// A chain that logs its events (P2 runs on it before `C` is shared).
struct LogChain<'a>(&'a mut Blake3Chain);

impl FsChain for LogChain<'_> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        taglog('A', tag, payload.len() as u64);
        self.0.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        taglog('S', tag, k as u64);
        self.0.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        taglog('I', tag, n);
        self.0.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.0.tx_state()
    }
}

/// LEB128 length of `x`.
fn varint_len(mut x: u64) -> u64 {
    let mut n = 1;
    while x >= 0x80 {
        x >>= 7;
        n += 1;
    }
    n
}

/// Section bytes with the Ligero openings in full-path, fixed-width form
/// (T-SC1 length rule, lead D-b: the Merkle dedup table is counted out).
/// Returns (section bytes, dedup-variable bytes, canonical bytes).
pub fn section_census(sec: &FullSection) -> (u64, u64, u64) {
    let mut w = Vec::new();
    put_full(&mut w, sec);
    let total = w.len() as u64;
    let (mut var, mut fixed) = (0u64, 0u64);
    for o in &sec.opens {
        let (_, cols) = o.wire_parts();
        let (_, mask_cols) = o.mask_parts();
        let mut index: std::collections::HashMap<[u8; 32], u64> = std::collections::HashMap::new();
        let paths = cols.iter().map(|(_, _, p)| p).chain(mask_cols.iter().map(|(_, p)| p));
        let mut ent = 0u64;
        for p in paths.clone() {
            for n in p {
                let k = index.len() as u64;
                index.entry(*n).or_insert(k);
            }
        }
        var += varint_len(index.len() as u64) + 32 * index.len() as u64;
        for (idx, _, p) in cols {
            var += varint_len(*idx as u64) + varint_len(p.len() as u64);
            fixed += 16;
        }
        for (_, p) in mask_cols {
            var += varint_len(p.len() as u64);
            fixed += 8;
        }
        for p in paths {
            for n in p {
                var += varint_len(index[n]);
                ent += 1;
            }
        }
        fixed += 32 * ent;
    }
    (total, var, total - var + fixed)
}

/// `t` absorbs `C`'s digest.
pub fn sync_t(t: &mut Transcript, c: &[u8; 32]) {
    t.absorb_bytes(b"fasr-skel/v1/sync");
    t.absorb_bytes(c);
}

/// `C` absorbs `t`'s digest.
pub fn sync_c(c: &mut dyn FsChain, t: &Transcript) {
    c.absorb(PORT_SYNC, &t.digest());
}

/// A new chain `C` after P2 of `st` (roots in P2 order), seeded from `t`.
pub fn p2_chain(st: &LayerStmt, roots: &[(u32, Root)], t: &Transcript) -> Blake3Chain {
    let pd = param_digest(&t.digest(), st);
    let mut c = super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd);
    absorb_p2(st, roots, &mut LogChain(&mut c));
    c
}

/// 1 C2' column claim on a `Y` commitment: `(oracle, column, point, value)`.
pub type YClaim = (u8, ColSlot, Vec<E>, E);

/// Records each opening the layer verifier asks for; the Ligero openings run
/// at the layer end, in this order. Under C2' the `Y` openings arrive as
/// column claims on oracles 2 and 3 (D2X `Pcs::claim`).
#[derive(Default)]
pub struct RecPcs {
    pub opens: Vec<(CommitId, Vec<E>, E)>,
    pub claims: Vec<YClaim>,
    nv: Vec<(CommitId, usize)>,
}

impl Pcs<E> for RecPcs {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[E], value: E) -> bool {
        if hiding || !same_arity(&mut self.nv, id, point.len()) {
            return false;
        }
        self.opens.push((id, point.to_vec(), value));
        true
    }
    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[E], value: E) -> bool {
        if !matches!(oracle, C2P_CAST_Y | C2P_EXP_Y) || point.len() != col.log_size as usize {
            return false;
        }
        self.claims.push((oracle, *col, point.to_vec(), value));
        true
    }
}

/// Every root the layer opens: phase 1 by id, the cast `Y` stacks, `Y_lo`, `Y_hi`.
pub fn layer_roots(st: &LayerStmt, p1: &[(u32, Root)], pr: &LayerProof<E>) -> Option<Vec<(CommitId, Root)>> {
    super::bridge_roots(st, p1, pr)
}

// ---- the section (v3)

/// The C2' part of a section (S2 dev step: the main commitment only).
#[derive(Clone, Debug, PartialEq)]
pub struct C2pPart {
    pub main_root: Root,
    /// Mode 7 only (E-9): the layer's mask root (oracle 4), on the wire right after `main_root`.
    pub mask_root: Option<Root>,
    /// Per main-commitment opening, in the opening order: each column's value.
    pub vals: Vec<Vec<E>>,
    /// The C2' opening bytes (spec 10.7 wire).
    pub opening: Vec<u8>,
}

/// Section version of a full layer with a C2' part.
pub const FULL_VERSION_C2P: u32 = 4;
/// Section versions with the `hfracs` of an option (c) `mlp.h`.
pub const FULL_VERSION_H: u32 = 5;
pub const FULL_VERSION_C2P_H: u32 = 6;

/// What the `.zkp` carries for the full layer.
pub struct FullSection {
    pub roots: Vec<(u32, Root)>,
    pub denoms: Vec<Vec<Vec<u64>>>,
    /// The `mlp.h` block fracs (option (c)); empty without it.
    pub hfracs: Vec<u32>,
    pub proof: LayerProof<E>,
    /// Ligero openings in the deferred opening order.
    pub opens: Vec<LigeroProofExt>,
    /// With `c2p`: the main commitment's root, split values and opening.
    pub c2p: Option<C2pPart>,
}

/// The section head up to the layer proof: version, roots, denominators and
/// the option (c) block fracs. Returns the offset of the first block frac.
fn put_head(w: &mut Vec<u8>, s: &FullSection) -> usize {
    let ver = match (s.c2p.is_some(), s.hfracs.is_empty()) {
        (false, true) => FULL_VERSION,
        (true, true) => FULL_VERSION_C2P,
        (false, false) => FULL_VERSION_H,
        (true, false) => FULL_VERSION_C2P_H,
    };
    wire::put_u32(w, ver);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    wire::put_vec(w, &s.denoms, |w, h| {
        wire::put_vec(w, h, |w, b| wire::put_vec(w, b, |w, x| wire::put_u64(w, *x)))
    });
    let mut hf0 = w.len();
    if !s.hfracs.is_empty() {
        let mut n = Vec::new();
        wire::put_len(&mut n, s.hfracs.len());
        hf0 += n.len();
        wire::put_vec(w, &s.hfracs, |w, f| wire::put_u32(w, *f));
    }
    hf0
}

pub fn put_full(w: &mut Vec<u8>, s: &FullSection) {
    put_head(w, s);
    put_layer(w, &s.proof);
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    if let Some(c) = &s.c2p {
        wire::put_arr32(w, &c.main_root);
        wire::put_vec(w, &c.vals, |w, v| crate::proof_wire::put_es(w, v));
        wire::put_bytes(w, &c.opening);
    }
}

pub fn get_full(r: &mut Reader<'_>) -> Result<FullSection, WireError> {
    let ver = r.u32()?;
    if !matches!(ver, FULL_VERSION | FULL_VERSION_C2P | FULL_VERSION_H | FULL_VERSION_C2P_H) {
        return Err(WireError::BadFraming);
    }
    let roots = r.vec(|r| Ok((r.u32()?, r.arr32()?)))?;
    let denoms = r.vec(|r| r.vec(|r| r.vec(|r| r.u64())))?;
    let hfracs = if ver >= FULL_VERSION_H { r.vec(|r| r.u32())? } else { Vec::new() };
    if ver >= FULL_VERSION_H && hfracs.is_empty() {
        return Err(WireError::BadFraming);
    }
    let proof = get_layer(r)?;
    let opens = r.vec(LigeroProofExt::get)?;
    let c2p = if ver == FULL_VERSION_C2P || ver == FULL_VERSION_C2P_H {
        Some(C2pPart {
            main_root: r.arr32()?,
            mask_root: None,
            vals: r.vec(crate::proof_wire::get_es)?,
            opening: r.bytes()?,
        })
    } else {
        None
    };
    Ok(FullSection { roots, denoms, hfracs, proof, opens, c2p })
}

/// Statement version 4 (v1.4.4 11.7 (b) W1): the body of a format-4 section
/// after its `u32 4`, with each `D_b` on the wire as `u32` `D_b - 1`.
pub fn get_full_v4_body(r: &mut Reader<'_>) -> Result<FullSection, WireError> {
    get_full_v4_body_m(r, false)
}

/// [`get_full_v4_body`] at the auditor-held mode: in mode 7 the layer's mask
/// root follows `main_root` (E-9), in mode 0 it is absent.
pub fn get_full_v4_body_m(r: &mut Reader<'_>, mode7: bool) -> Result<FullSection, WireError> {
    let roots = r.vec(|r| Ok((r.u32()?, r.arr32()?)))?;
    let denoms = r.vec(|r| r.vec(|r| r.vec(|r| Ok(u64::from(r.u32()?) + 1))))?;
    let proof = get_layer_v4(r)?;
    let opens = r.vec(LigeroProofExt::get)?;
    let main_root = r.arr32()?;
    let mask_root = if mode7 { Some(r.arr32()?) } else { None };
    let c2p = Some(C2pPart {
        main_root,
        mask_root,
        vals: r.vec(crate::proof_wire::get_es)?,
        opening: r.bytes()?,
    });
    Ok(FullSection { roots, denoms, hfracs: Vec::new(), proof, opens, c2p })
}

/// Writer of [`get_full_v4_body`] with its `u32 4` (tests build sections).
#[cfg(any(test, feature = "test-support"))]
pub fn put_full_v4(w: &mut Vec<u8>, s: &FullSection) {
    let c = s.c2p.as_ref().expect("a version-4 section has a C2' part");
    wire::put_u32(w, FULL_VERSION_C2P);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    wire::put_vec(w, &s.denoms, |w, h| {
        wire::put_vec(w, h, |w, b| wire::put_vec(w, b, |w, x| wire::put_u32(w, (*x - 1) as u32)))
    });
    put_layer_v4(w, &s.proof);
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    wire::put_arr32(w, &c.main_root);
    if let Some(m) = &c.mask_root {
        wire::put_arr32(w, m);
    }
    wire::put_vec(w, &c.vals, |w, v| crate::proof_wire::put_es(w, v));
    wire::put_bytes(w, &c.opening);
}

// ---- C2' (S2 dev step): the phase-1 columns in 1 main commitment

/// P2 frame id of the C2' main commitment (the shared core owns the value).
pub use crate::fasr_next::cast_exact::C2P_MAIN_ID;

/// Is `id` a phase-1 stack (main commitment), not a `Y` commitment?
pub fn is_main(id: CommitId) -> bool {
    !matches!(id, CommitId::Y(_) | CommitId::YLo | CommitId::YHi)
}

/// The slot map and the main commitment's shape `(log_n, log_m)`, from the
/// statement only (test shapes until the whole layer is in main).
pub fn c2p_main(st: &LayerStmt) -> (super::c2p_map::LayerMap, u32, u32) {
    let map = super::c2p_map::layer_map(st, <E as ChallengeField>::DEGREE);
    let log_n = map.main.log_n.max(1);
    (map, log_n, log_n.min(6))
}

/// Cells used by C2' `Y` commitment `oracle` ([`LayerStmt::c2p_layout`]).
pub fn c2p_y_cells(st: &LayerStmt, oracle: u8) -> u64 {
    let lay = st.c2p_layout(oracle, <E as ChallengeField>::DEGREE);
    lay.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0)
}

/// The layer's C2' commitments `(oracle, log_n, log_m)` in commitment order,
/// from the statement only: main at [`c2p_main`], cast `Y` and exp `Y` at
/// the settled shapes (zero cells above the used ones); a `Y` commitment with
/// no column is absent. Refused if a `Y` commitment outgrows its shape.
pub fn c2p_shapes(st: &LayerStmt) -> Result<Vec<(u8, u32, u32)>, String> {
    use crate::fasr_next::c2p_verify::Statement;
    let (_, log_n, log_m) = c2p_main(st);
    let mut v = vec![(crate::fasr_next::cast_exact::C2P_MAIN, log_n, log_m)];
    for sh in Statement::settled(u32::from(st.layer), false, false).shapes.iter().skip(1) {
        let o = u8::try_from(sh.oracle).map_err(|_| "C2' oracle id".to_string())?;
        let used = c2p_y_cells(st, o);
        if used == 0 {
            continue;
        }
        if used > 1u64 << sh.log_n {
            return Err(format!("C2' oracle {o}: {used} cells do not fit 2^{}", sh.log_n));
        }
        v.push((o, sh.log_n, sh.log_m));
    }
    Ok(v)
}

/// Smallest `n = ell_max` of a hiding C2' opening under H1-K3 (RZK s4: the
/// lemma covers n >= 25 only).
pub const H1K3_MIN_ELL: u32 = 25;

/// Refuse a hiding C2' opening outside its lemma, before any transcript event.
pub fn c2p_hiding_floor(shapes: &[(u8, u32, u32)], mode: u8) -> Result<(), String> {
    c2p_hiding_floor_at(shapes, mode, super::stmt_version())
}

/// [`c2p_hiding_floor`] at statement version `sv`: at 4 only modes 0 and 7
/// (mode 7 for `19 <= n <= 25`, spec 10.21 and 11.1); before 4 modes 0 and 3.
pub fn c2p_hiding_floor_at(shapes: &[(u8, u32, u32)], mode: u8, sv: u8) -> Result<(), String> {
    use crate::fasr_next::c2p::pcs::{ZK_E_MIN_ELL, ZK_MAX_ELL};
    use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_H1K3E, MODE_OPEN, MODE_SALTED};
    let ell = shapes.iter().map(|s| s.1.saturating_sub(s.2)).max().unwrap_or(0);
    let v4 = zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::fasr_next::STMT_V4;
    match mode {
        MODE_OPEN => Ok(()),
        MODE_SALTED | MODE_H1 if v4 => Err(format!("mode {mode} at statement version 4")),
        MODE_H1 if ell >= H1K3_MIN_ELL => Ok(()),
        MODE_H1 => Err(format!("hiding opening below the H1-K3 floor: n = ell_max = {ell} < {H1K3_MIN_ELL}")),
        MODE_H1K3E if v4 && ell < ZK_E_MIN_ELL => {
            Err(format!("hiding opening below the H1-K3E floor: n = ell_max = {ell} < {ZK_E_MIN_ELL}"))
        }
        MODE_H1K3E if v4 && ell > ZK_MAX_ELL => {
            Err(format!("hiding opening above the H1-K3E ceiling: n = ell_max = {ell} > {ZK_MAX_ELL}"))
        }
        MODE_H1K3E if v4 => Ok(()),
        m => Err(format!("C2' mode {m} is not taken by the full layer at statement version {sv}")),
    }
}

/// The C2' verifier statement of the layer's commitments (auditor side).
pub fn c2p_statement(
    layer: u16,
    shapes: &[(u8, u32, u32)],
    mode: u8,
) -> Result<crate::fasr_next::c2p_verify::Statement, String> {
    use crate::fasr_next::c2p_verify::{verify::SETTLED, Regime, Shape, Statement};
    c2p_hiding_floor(shapes, mode)?;
    Ok(Statement {
        field_id: zkml_verifier::statement_v13::FIELD_GL3,
        regime: Regime::Unique,
        params: SETTLED,
        layer: u32::from(layer),
        mode,
        shapes: shapes.iter().map(|&(o, log_n, log_m)| Shape { log_n, log_m, oracle: u32::from(o) }).collect(),
    })
}

/// The roots of the layer's C2' commitments in `shapes` order: main from the
/// section, cast `Y` from X1 (1 root, the proof repeats it per family), exp
/// `Y` from X3 (`y_lo_root` = `y_hi_root`, checked by `LayerV` at X3).
pub fn c2p_roots<C: ChallengeField>(pr: &LayerProof<C>, shapes: &[(u8, u32, u32)], main: Root) -> Result<Vec<Root>, String> {
    shapes
        .iter()
        .map(|&(o, _, _)| match o {
            1 => Ok(main),
            C2P_CAST_Y => pr.y_roots.first().copied().ok_or_else(|| "C2' cast Y: no X1 root".to_string()),
            C2P_EXP_Y => pr.exp.as_ref().map(|e| e.epi.y_lo_root).ok_or_else(|| "C2' exp Y: no X3 root".to_string()),
            _ => Err(format!("C2' oracle {o}")),
        })
        .collect()
}

/// RPCS-V's commitments of the layer in `shapes` order, with the roots the
/// layer proof carries ([`c2p_roots`]), never the prover's committed ones.
pub fn c2p_commitments(
    layer: u16,
    shapes: &[(u8, u32, u32)],
    roots: &[Root],
    mode: u8,
) -> Vec<crate::fasr_next::c2p_verify::Commitment> {
    shapes
        .iter()
        .zip(roots)
        .map(|(&(o, log_n, log_m), r)| crate::fasr_next::c2p_verify::Commitment {
            root: *r,
            log_n,
            log_m,
            layer: u32::from(layer),
            oracle: u32::from(o),
            mode,
        })
        .collect()
}

/// E-9: a mode-7 layer opening holds its mask commitment (oracle 4, mask
/// shape of 10.21), the root from the section; the root is there iff mode 7.
pub fn layer_mask(
    st: &mut crate::fasr_next::c2p_verify::Statement,
    cs: &mut Vec<crate::fasr_next::c2p_verify::Commitment>,
    cl: &mut Vec<Vec<crate::fasr_next::c2p_verify::Claim>>,
    mask: Option<Root>,
    mode: u8,
) -> Result<(), String> {
    use crate::fasr_next::c2p_verify::verify::{is_hiding, mask_log_m, ORACLE_MASK};
    use crate::fasr_next::c2p_verify::{Commitment, Shape};
    let name = super::v4v::NAME_MASK_ROOT;
    match (is_hiding(mode), mask) {
        (false, None) => Ok(()),
        (false, Some(_)) => Err(format!("{name}: a mask root in a mode-{mode} layer")),
        (true, None) => Err(format!("{name}: no mask root in a mode-{mode} layer")),
        (true, Some(root)) => {
            let ell_max = st.shapes.iter().map(|s| s.log_n - s.log_m).max().ok_or("C2' layer without shapes")?;
            let lm = mask_log_m(mode);
            st.shapes.push(Shape { log_n: ell_max + lm, log_m: lm, oracle: ORACLE_MASK });
            cs.push(Commitment { root, log_n: ell_max + lm, log_m: lm, layer: st.layer, oracle: ORACLE_MASK, mode });
            cl.push(Vec::new());
            Ok(())
        }
    }
}

/// RPCS-V's verify at a settled statement; a test shape (lead decision 3)
/// only in a `test-support` build, refused by name in a build of record.
fn c2p_verify_any(
    ch: &mut SharedChain,
    st: &crate::fasr_next::c2p_verify::Statement,
    cs: &[crate::fasr_next::c2p_verify::Commitment],
    cl: &[Vec<crate::fasr_next::c2p_verify::Claim>],
    proof: &[u8],
) -> Result<(), String> {
    use crate::fasr_next::c2p_verify::verify as v;
    if v::check_settled(st).is_ok() {
        return v::verify(ch, st, &st.params, cs, cl, proof).map_err(|e| format!("{e:?}"));
    }
    #[cfg(feature = "test-support")]
    return v::verify_test(ch, st, &st.params, cs, cl, proof).map_err(|e| format!("{e:?} (test shape)"));
    #[cfg(not(feature = "test-support"))]
    Err("a C2' test shape (not the settled layout) verifies only in a test build (lead decision 3)".into())
}

/// `eq(r, c)` over the bits of `c` (bit `j` = variable `j`).
fn eq_bits(r: &[E], c: usize) -> E {
    r.iter().enumerate().fold(E::one(), |a, (j, &x)| if (c >> j) & 1 == 1 { a * x } else { a * (E::one() - x) })
}

/// 1 claim per column: `(offset, log_size, point, value)`.
pub type ColClaim = (u64, u32, Vec<E>, E);

/// The main-commitment claims of the recorded openings. A stack opening at
/// `(r_x, r_slot, 0..)` with value `v` and column values `vals[k]` becomes 1
/// claim per column at `r_x`; refused unless the zeros are 0 and the column
/// values sum to `v` under `eq(r_slot, .)`.
pub fn main_claims(
    map: &super::c2p_map::LayerMap,
    opens: &[(CommitId, Vec<E>, E)],
    vals: &[Vec<E>],
) -> Result<Vec<ColClaim>, String> {
    use crate::fasr_next::cast_exact::{ceil_log2, zero_ext};
    let mut out = Vec::new();
    let mut k = 0usize;
    for (i, (id, pt, v)) in opens.iter().enumerate() {
        if !is_main(*id) {
            continue;
        }
        let mut cols: Vec<&super::c2p_map::ColSlot> = map.main.slots.iter().filter(|s| s.id == *id).collect();
        cols.sort_by_key(|s| s.slot);
        let Some(first) = cols.first() else { return Err(format!("opening {i}: {id:?} has no slot")) };
        let n = first.log_size as usize;
        let sigma = ceil_log2(cols.len());
        if cols.iter().enumerate().any(|(c, s)| s.slot != c || s.log_size as usize != n)
            || pt.len() != n + sigma + zero_ext(n + sigma)
            || pt[n + sigma..].iter().any(|x| *x != E::zero())
        {
            return Err(format!("opening {i}: {id:?} point or slots do not match the map"));
        }
        let Some(vs) = vals.get(k) else { return Err(format!("opening {i}: no column values")) };
        k += 1;
        if vs.len() != cols.len() {
            return Err(format!("opening {i}: {} column values for {} columns", vs.len(), cols.len()));
        }
        let r_slot = &pt[n..n + sigma];
        let sum = vs.iter().enumerate().fold(E::zero(), |a, (c, &x)| a + eq_bits(r_slot, c) * x);
        if sum != *v {
            return Err(format!("c2p_stack_split: opening {i} of {id:?}: the column values do not sum to it"));
        }
        for (s, &x) in cols.iter().zip(vs) {
            out.push((s.offset, s.log_size, pt[..n].to_vec(), x));
        }
    }
    if k != vals.len() {
        return Err(format!("{} column-value lists for {k} main openings", vals.len()));
    }
    Ok(out)
}

/// A forward-point tie of a chained layer (Stage B.2): a backward column at
/// a forward claim's point and value, a committed wide column against its
/// backward copy (`CastStack(cast)[0] - 2^wide_frac col = 0`), or head
/// `h`'s backward `P` against the forward dense exp claim (`P D = exp`).
#[cfg(feature = "field_k3")]
#[derive(Clone, Debug, PartialEq)]
pub enum FwdTie {
    View { col: crate::skel::v4v::bwd_layer::BwdCol, point: Vec<E>, value: E },
    Copy { cast: usize, col: crate::skel::v4v::bwd_layer::BwdCol, point: Vec<E>, wide_frac: u32 },
    Exp { h: u32, point: Vec<E>, value: E },
}

#[cfg(feature = "field_k3")]
impl FwdTie {
    pub fn col(&self) -> crate::skel::v4v::bwd_layer::BwdCol {
        match self {
            FwdTie::View { col, .. } | FwdTie::Copy { col, .. } => *col,
            FwdTie::Exp { h, .. } => crate::skel::v4v::bwd_layer::BwdCol::View(crate::skel::v4v::bwd_graph::View::P(*h)),
        }
    }
}

/// The tie of head `h` at its dense exp claim `exp` (`[column || row]` bits).
#[cfg(feature = "field_k3")]
pub fn fwd_tie_of_exp(h: usize, exp: &EvalClaim<E>) -> Option<FwdTie> {
    Some(FwdTie::Exp { h: u32::try_from(h).ok()?, point: exp.point.clone(), value: exp.value })
}

/// `eq(z, x)` for every `x` (little-endian).
#[cfg(feature = "field_k3")]
fn eq_le(z: &[E]) -> Vec<E> {
    let mut e = vec![E::one(); 1usize << z.len()];
    for (i, &zi) in z.iter().enumerate() {
        let len = 1usize << i;
        for x in (0..len).rev() {
            let v = e[x];
            e[x + len] = v * zi;
            e[x] = v * (E::one() - zi);
        }
    }
    e
}

/// The tie of cast `i` of `st` at its output claim `out` (real values) and
/// its C6 claim `c6` on the wide column; `None`: no backward column holds it.
#[cfg(feature = "field_k3")]
pub fn fwd_tie_of_cast(st: &LayerStmt, i: usize, out: &EvalClaim<E>, c6: &EvalClaim<E>) -> Option<FwdTie> {
    use crate::skel::v4v::bwd_graph::View;
    use crate::skel::v4v::bwd_layer::BwdCol;
    let p = &st.casts.get(i)?.p;
    let inst = u32::from(p.instance);
    let col = match p.kind {
        cast_kind::Q_ROPED => BwdCol::View(View::Q(inst)),
        cast_kind::K => BwdCol::View(View::K(inst)),
        cast_kind::V => BwdCol::View(View::V(inst)),
        cast_kind::X2 => BwdCol::View(View::XMid),
        cast_kind::H => BwdCol::View(View::HOp),
        cast_kind::GATE => BwdCol::BwdSilu,
        cast_kind::N1_WIDE | cast_kind::NORMED if p.w_mode == WMODE_COMMITTED => {
            let col = if p.kind == cast_kind::N1_WIDE { BwdCol::BwdN1Pre } else { BwdCol::BwdNormedPre };
            return Some(FwdTie::Copy { cast: i, col, point: c6.point.clone(), wide_frac: p.wide_frac });
        }
        _ => return None,
    };
    Some(FwdTie::View { col, point: out.point.clone(), value: out.value })
}

/// The tie of requant head `h` at its output claim `out` (real values).
#[cfg(feature = "field_k3")]
pub fn fwd_tie_of_req(h: usize, out: &EvalClaim<E>) -> Option<FwdTie> {
    use crate::skel::v4v::bwd_graph::View;
    let col = crate::skel::v4v::bwd_layer::BwdCol::View(View::Oh(u32::try_from(h).ok()?));
    Some(FwdTie::View { col, point: out.point.clone(), value: out.value })
}

/// The columns 1 chained layer ties, each once: the views `X`, `Q`, `K`,
/// `V`, `XMid`, `HOp`, `Up`, `Oh` and `BwdSilu` at forward points, the copies
/// `BwdN1Pre` and `BwdNormedPre`, and `P` of every head to its exp claim.
#[cfg(feature = "field_k3")]
pub fn fwd_tie_want(g: &crate::fasr_next::c2p_verify::v4::PeGeo) -> Vec<crate::skel::v4v::bwd_layer::BwdCol> {
    use crate::skel::v4v::bwd_graph::View;
    use crate::skel::v4v::bwd_layer::BwdCol;
    let (nq, nkv) = (1u32 << g.q_heads_log, 1u32 << g.kv_heads_log);
    let mut v = vec![BwdCol::BwdN1Pre, BwdCol::BwdNormedPre, BwdCol::BwdSilu, BwdCol::View(View::XMid), BwdCol::View(View::HOp)];
    v.extend([BwdCol::View(View::X), BwdCol::View(View::Up)]);
    v.extend((0..nq).map(|h| BwdCol::View(View::Q(h))));
    v.extend((0..nq).map(|h| BwdCol::View(View::Oh(h))));
    v.extend((0..nkv).map(|j| BwdCol::View(View::K(j))));
    v.extend((0..nkv).map(|j| BwdCol::View(View::V(j))));
    v.extend((0..nq).map(|h| BwdCol::View(View::P(h))));
    v
}

/// Layer `st`'s forward-point tie claims from its ties (exactly
/// [`fwd_tie_want`], each once): the view singles on oracle 1 sorted by
/// offset, and the canonical copy claims of value 0.
#[cfg(feature = "field_k3")]
pub fn fwd_tie_claims(
    g: &crate::fasr_next::c2p_verify::v4::PeGeo,
    st: &LayerStmt,
    ties: &[FwdTie],
) -> Result<(Vec<ColClaim>, Vec<crate::fasr_next::msc::LinClaim<E>>), String> {
    let (map, _, _) = c2p_main(st);
    let wide = |i: usize| map.main.find(CommitId::CastStack(i), 0).map(|f| (f.offset, f.log_size));
    let ex = st.exp.as_ref();
    let d_rows = |h: u32| ex.filter(|e| (h as usize) < e.heads()).map(|e| e.d_rows(h as usize));
    fwd_tie_claims_at(g, u32::from(st.layer), ties, wide, d_rows)
}

/// [`fwd_tie_claims`] of layer `l` with `wide(i)` the `(offset, log)` of
/// `CastStack(i)` slot 0 and `d_rows(h)` the public `D` of head `h` by row.
#[cfg(feature = "field_k3")]
pub fn fwd_tie_claims_at(
    g: &crate::fasr_next::c2p_verify::v4::PeGeo,
    l: u32,
    ties: &[FwdTie],
    wide: impl Fn(usize) -> Option<(u64, u32)>,
    d_rows: impl Fn(u32) -> Option<Vec<u64>>,
) -> Result<(Vec<ColClaim>, Vec<crate::fasr_next::msc::LinClaim<E>>), String> {
    use crate::fasr_next::msc::{LinClaim, LinTerm};
    use crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN;
    use crate::skel::v4v::bwd_layer::bwd_col_slot;
    let want = fwd_tie_want(g);
    let once = |c| ties.iter().filter(|t| t.col() == c).count() == 1;
    if ties.len() != want.len() || !want.iter().all(|&c| once(c)) {
        let got: Vec<_> = ties.iter().map(FwdTie::col).collect();
        return Err(format!("layer {l}: forward-point ties {got:?}, want {want:?}"));
    }
    let mut singles = Vec::new();
    let mut copies = Vec::new();
    for t in ties {
        let b = bwd_col_slot(g, l, t.col())?;
        match t {
            FwdTie::View { point, value, .. } => {
                if point.len() != b.log_size as usize {
                    return Err(format!("layer {l}: {:?} tie point of {} coordinates, column 2^{}", t.col(), point.len(), b.log_size));
                }
                singles.push((b.offset, b.log_size, point.clone(), *value));
            }
            FwdTie::Copy { cast, point, wide_frac, .. } => {
                let Some((f_off, f_log)) = wide(*cast) else {
                    return Err(format!("layer {l}: no CastStack({cast}) slot 0"));
                };
                if f_log != b.log_size || point.len() != b.log_size as usize || f_off >= crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO {
                    return Err(format!("layer {l}: CastStack({cast}) [{f_off}, +2^{f_log}) against {:?} 2^{}", t.col(), b.log_size));
                }
                if *wide_frac > 62 {
                    return Err(format!("layer {l}: CastStack({cast}) wide frac {wide_frac} above 62"));
                }
                let term = |offset, coef| LinTerm { oracle: ORACLE_LAYER_MAIN, offset, log_size: b.log_size, point: point.clone(), coef };
                let lc = LinClaim { terms: vec![term(f_off, E::one()), term(b.offset, -pow2::<E>(i64::from(*wide_frac)))], value: E::zero() };
                copies.push(lc.canonical());
            }
            FwdTie::Exp { h, point, value } => {
                // P is row-major [k || q] like the dense exp: sum_q eq(r_q, q) D(q) P_q(r_k) = exp(r).
                let ls = b.log_size as usize / 2;
                let d = d_rows(*h).filter(|d| d.len() == 1usize << ls && b.log_size % 2 == 0 && point.len() == b.log_size as usize);
                let Some(d) = d else {
                    return Err(format!("layer {l}: head {h} exp tie of {} coordinates against P 2^{}", point.len(), b.log_size));
                };
                let (rk, rq) = point.split_at(ls);
                let terms: Vec<_> = eq_le(rq)
                    .into_iter()
                    .zip(&d)
                    .enumerate()
                    .map(|(q, (w, &dq))| LinTerm {
                        oracle: ORACLE_LAYER_MAIN,
                        offset: b.offset + ((q as u64) << ls),
                        log_size: ls as u32,
                        point: rk.to_vec(),
                        coef: w * E::from(dq),
                    })
                    .filter(|t| t.coef != E::zero())
                    .collect();
                if terms.len() < 2 {
                    return Err(format!("layer {l}: head {h} exp tie of {} nonzero terms", terms.len()));
                }
                copies.push(LinClaim { terms, value: *value }.canonical());
            }
        }
    }
    singles.sort_by_key(|c| c.0);
    Ok((singles, copies))
}

#[cfg(feature = "field_k3")]
thread_local! {
    /// The verifier's forward-point ties of the layer in P4, by layer.
    static FWD_TIES: std::cell::RefCell<Vec<(u16, FwdTie)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(feature = "field_k3")]
fn fwd_tie_push(layer: u16, t: Option<FwdTie>) {
    if let Some(t) = t {
        FWD_TIES.with(|f| f.borrow_mut().push((layer, t)));
    }
}

/// Drop every recorded forward-point tie (a new proof).
pub fn fwd_ties_clear() {
    #[cfg(feature = "field_k3")]
    FWD_TIES.with(|f| f.borrow_mut().clear());
}

/// The recorded ties of `layer`; refused if another layer left any.
#[cfg(feature = "field_k3")]
fn fwd_tie_take(layer: u16) -> Result<Vec<FwdTie>, String> {
    let all = FWD_TIES.with(|f| std::mem::take(&mut *f.borrow_mut()));
    if let Some((o, _)) = all.iter().find(|x| x.0 != layer) {
        return Err(format!("forward-point tie of layer {o} left at layer {layer}"));
    }
    Ok(all.into_iter().map(|x| x.1).collect())
}

/// A chained layer's ties for its C2' opening: built, converted, then set
/// on the driver (`None`: refused, the refusal kept).
#[cfg(feature = "field_k3")]
fn v_fwd_ties(st: &LayerStmt) -> Result<(), String> {
    let ties = fwd_tie_take(st.layer)?;
    let g = super::v4drv::chain_geo().ok_or("no Nano chained geometry")?;
    let (singles, copies) = fwd_tie_claims(&g, st, &ties)?;
    let s = singles.iter().map(rpcsv_claim).collect::<Option<Vec<_>>>().ok_or("tie claim conversion")?;
    let c = copies.iter().map(|c| super::v4v::bwd::layer_gf(c).map_err(|e| e.why)).collect::<Result<Vec<_>, _>>()?;
    super::v4drv::set_layer_fwd_ties(u32::from(st.layer), s, c).ok_or_else(|| "refused".to_string())
}

/// RPCS-V's claim of 1 column claim.
pub fn rpcsv_claim(c: &ColClaim) -> Option<crate::fasr_next::c2p_verify::Claim> {
    rpcsv_claim_of(c.0, c.1, &c.2, c.3)
}

/// [`rpcsv_claim`] over any challenge field (the composed-layer tests).
pub fn rpcsv_claim_of<C: ChallengeField>(
    offset: u64,
    log_size: u32,
    point: &[C],
    value: C,
) -> Option<crate::fasr_next::c2p_verify::Claim> {
    use crate::fasr_next::c2p_verify::gf;
    let e = |x: C| gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x]));
    Some(crate::fasr_next::c2p_verify::Claim {
        offset,
        log_size,
        point: point.iter().map(|&x| e(x)).collect::<Option<Vec<_>>>()?,
        value: e(value)?,
    })
}

/// Section offsets inside the C2' part, for out-of-process tampers: the main
/// root, the first column value, the first row value of each commitment
/// (`shapes` in commitment order; open mode: no mask values) and the middle
/// of the opening.
pub fn c2p_offsets(s: &FullSection, shapes: &[(u8, u32, u32)]) -> Option<Vec<(&'static str, usize)>> {
    let c = s.c2p.as_ref()?;
    let mut w = Vec::new();
    put_full(&mut w, &FullSection { roots: s.roots.clone(), denoms: s.denoms.clone(), hfracs: s.hfracs.clone(), proof: s.proof.clone(), opens: Vec::new(), c2p: None });
    let mut o = Vec::new();
    wire::put_vec(&mut o, &s.opens, |w, x| x.put(w));
    let mut t = Vec::new();
    wire::put_len(&mut t, 0);
    let base = w.len() - t.len() + o.len();
    let mut v = Vec::new();
    wire::put_len(&mut v, c.vals.len());
    wire::put_len(&mut v, c.vals.first()?.len());
    let mut vs = Vec::new();
    wire::put_vec(&mut vs, &c.vals, |w, x| crate::proof_wire::put_es(w, x));
    let mut ob = Vec::new();
    wire::put_bytes(&mut ob, &c.opening);
    let op0 = base + 32 + vs.len() + (ob.len() - c.opening.len());
    let mut out = vec![("c2p_main_root", base), ("c2p_vals0", base + 32 + v.len())];
    // RPCS-V wire: sc_reduce (3 ell_max E), then row values commitment-major.
    let ell_max = shapes.iter().map(|x| x.1 - x.2).max()? as usize;
    let mut row = op0 + 3 * 24 * ell_max;
    for &(o, _, log_m) in shapes {
        let name = match o {
            1 => "c2p_rowval_main",
            2 => "c2p_rowval_cast_y",
            3 => "c2p_rowval_exp_y",
            _ => return None,
        };
        out.push((name, row));
        row += 24 << log_m;
    }
    (row <= op0 + c.opening.len()).then_some(())?;
    out.push(("c2p_opening_mid", op0 + c.opening.len() / 2));
    Some(out)
}

/// The P2 frame id of layer `l`'s C2' main root (spec 2.5 v1.3.3):
/// `C2P_MAIN(l) = 0xC2000001 | (l << 8)`, `l < 256`.
pub fn c2p_main_id(layer: u16) -> Option<u32> {
    (layer < 256).then(|| C2P_MAIN_ID | (u32::from(layer) << 8))
}

/// A new chain `C` after the C2' P2 of `st` (1 main root), seeded from `t`.
pub fn p2_chain_c2p(st: &LayerStmt, root: &Root, log_n: u32, log_m: u32, t: &Transcript) -> Blake3Chain {
    let pd = param_digest(&t.digest(), st);
    let mut c = super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd);
    let id = c2p_main_id(st.layer).expect("C2' P2 id: layer < 256");
    super::absorb_p2_c2p(st, id, root, log_n, log_m, &mut LogChain(&mut c));
    c
}

/// The section plus its 16-byte trailer.
pub fn full_section_bytes(s: &FullSection) -> Vec<u8> {
    let mut w = Vec::new();
    put_full(&mut w, s);
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&super::MAGIC);
    w
}

/// Section offsets of new-argument messages, for out-of-process tampers:
/// the first prologue root, cast 0's first round, the first cast `Y` root,
/// the exp `Y_lo` root, and with option (c) the first `mlp.h` block frac.
/// `None` if a part is absent or the codec drifted.
pub fn section_map(s: &FullSection) -> Option<Vec<(&'static str, usize)>> {
    use crate::proof_wire::{put_e, put_es};
    let p = &s.proof;
    let mut w = Vec::new();
    let hf0 = put_head(&mut w, s);
    let lp = w.len();
    let mut t = Vec::new();
    wire::put_len(&mut t, p.prologue.len());
    wire::put_len(&mut t, p.prologue.first()?.roots.len());
    let root0 = lp + t.len();
    let mut t = Vec::new();
    wire::put_vec(&mut t, &p.prologue, |w, b| super::put_ft(w, b));
    wire::put_len(&mut t, p.casts.len());
    let c0 = p.casts.first()?;
    wire::put_len(&mut t, c0.rounds.len());
    wire::put_len(&mut t, c0.rounds.first()?.len());
    let round0 = lp + t.len();
    let mut t = Vec::new();
    wire::put_vec(&mut t, &p.prologue, |w, b| super::put_ft(w, b));
    wire::put_vec(&mut t, &p.casts, |w, b| super::put_body(w, b));
    wire::put_vec(&mut t, &p.reqs, |w, b| super::put_body(w, b));
    wire::put_len(&mut t, p.y_roots.len());
    let cast_y = lp + t.len();
    for r in &p.y_roots {
        wire::put_arr32(&mut t, r);
    }
    wire::put_vec(&mut t, &p.epilogue, |w, b| super::put_ft(w, b));
    wire::put_vec(&mut t, &p.y_vals_zeta, |w, v| put_es(w, v));
    wire::put_vec(&mut t, &p.ip, |w, ip| {
        super::put_rounds(w, &ip.rounds);
        put_es(w, &ip.finals);
        put_es(w, &ip.slot_vals);
    });
    let e = p.exp.as_ref()?;
    t.push(1);
    wire::put_len(&mut t, e.heads.len());
    for h in &e.heads {
        put_es(&mut t, &h.split);
        wire::put_len(&mut t, h.blocks.len());
        for b in &h.blocks {
            super::put_rounds(&mut t, &b.rounds);
            put_es(&mut t, &b.finals);
        }
    }
    super::put_rounds(&mut t, &e.epi.x0_rounds);
    put_e(&mut t, e.epi.x0_final);
    let y_lo = lp + t.len();
    let mut full = Vec::new();
    super::put_layer(&mut full, p);
    let ok = full.len() >= t.len() + 32 && full[..t.len()] == t[..] && full[t.len()..t.len() + 32] == e.epi.y_lo_root;
    let mut v = vec![("prologue0_root0", root0), ("cast0_round0", round0)];
    if !s.hfracs.is_empty() {
        v.push(("hfracs0", hf0));
    }
    if !p.y_roots.is_empty() {
        v.push(("cast_y_root", cast_y));
    }
    v.push(("exp_y_lo_root", y_lo));
    ok.then_some(v)
}

pub fn decode_full(b: &[u8]) -> Result<FullSection, WireError> {
    let mut r = Reader::new(b);
    let s = get_full(&mut r)?;
    r.finish()?;
    Ok(s)
}

// ---- multi-layer sections (V-M1)

/// First u32 of the version-3 multi-layer container (erratum 12: 7; 5 and 6 are option (c) sections).
pub const FULL_VERSION_MULTI: u32 = 7;
/// Most layers a section may carry (`C2P_MAIN(l)` has 8 layer bits).
pub const MAX_LAYERS: usize = 256;
/// Spec 2.5: `C2P_MAIN(l) = 0xC2000001 OR (l << 8)` has 8 layer bits.
pub const LAYER_BITS_REFUSAL: &str = "layer ids need 8 bits (C2P_MAIN(l) = 0xC2000001 OR (l << 8)): at most 256 layers";

/// Version 7: `u32 7`, `u64 L`, then per layer `u32 l` and its [`put_full`].
pub fn put_multi(w: &mut Vec<u8>, v: &[FullSection]) {
    wire::put_u32(w, FULL_VERSION_MULTI);
    wire::put_len(w, v.len());
    for (l, s) in v.iter().enumerate() {
        wire::put_u32(w, l as u32);
        put_full(w, s);
    }
}

/// The section of `v.len()` layers plus its trailer: 1 layer as version 3 to
/// 6 (today's bytes), more as version 7.
pub fn full_sections_bytes(v: &[FullSection]) -> Vec<u8> {
    let mut w = Vec::new();
    match v {
        [s] => put_full(&mut w, s),
        _ => put_multi(&mut w, v),
    }
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&super::MAGIC);
    w
}

/// Decode the full-layer section (V-M1), before any transcript event:
/// versions 3 to 6 are 1 layer; version 7 is `L` in `[2, MAX_LAYERS]` entries
/// with layer fields exactly `0 .. L-1` in order, all version 3 or all
/// version 4, and no byte left over.
pub fn decode_sections(b: &[u8]) -> Result<Vec<FullSection>, String> {
    let wire_err = |at: &str, e: WireError| format!("multi section: {at}: {e:?}");
    let ver = Reader::new(b).u32().map_err(|e| wire_err("version", e))?;
    if ver == super::v4v::FORMAT_V4 {
        return super::v4v::decode_f6_entries(b);
    }
    if ver != FULL_VERSION_MULTI {
        return decode_full(b).map(|s| vec![s]).map_err(|e| format!("full section: {e:?}"));
    }
    let mut r = Reader::new(b);
    r.u32().map_err(|e| wire_err("version", e))?;
    let n = r.read_len().map_err(|e| wire_err("count", e))?;
    if n > MAX_LAYERS {
        return Err(format!("multi section: {n} entries: {LAYER_BITS_REFUSAL}"));
    }
    if n < 2 {
        return Err(format!("multi section: {n} entries (version 7 carries 2 .. {MAX_LAYERS} layers)"));
    }
    let mut v: Vec<FullSection> = Vec::with_capacity(n);
    for i in 0..n {
        let l = r.u32().map_err(|e| wire_err(&format!("entry {i} layer"), e))?;
        if l as usize != i {
            return Err(format!("multi section: entry {i} carries layer {l} (layers 0 .. L-1 in order)"));
        }
        let s = get_full(&mut r).map_err(|e| wire_err(&format!("entry {i}"), e))?;
        if v.first().is_some_and(|f| f.c2p.is_some() != s.c2p.is_some()) {
            return Err(format!("multi section: entry {i} mixes section versions 3 and 4"));
        }
        if v.first().is_some_and(|f| f.hfracs.is_empty() != s.hfracs.is_empty()) {
            return Err(format!("multi section: entry {i} mixes layers with and without option (c)"));
        }
        v.push(s);
    }
    r.finish().map_err(|e| wire_err("end", e))?;
    Ok(v)
}

/// V-M1: 1 section entry per statement layer.
pub fn check_layer_count(entries: usize, layers: usize) -> Result<(), String> {
    if layers > MAX_LAYERS {
        return Err(format!("statement of {layers} layers: {LAYER_BITS_REFUSAL}"));
    }
    match entries == layers {
        true => Ok(()),
        false => Err(format!("multi section: {entries} layer entries for a statement of {layers} layers")),
    }
}

// ---- the verifier's layer state (V-M2 .. V-M5)

/// Phase of 1 layer on the verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Installed,
    /// P2_DONE (V-M3).
    P2,
    /// OPEN.
    Begun,
    /// Prefix ran, group end not yet (`n_g >= 2`, version 4 only).
    Deferred,
    /// CLOSED.
    Done,
}

/// Which layer may act: P2 in order `0 .. L-1`, then P4 in order
/// `L-1 .. 0`, 1 layer at a time, each begun and finished once; with
/// `n_g >= 2` a finished layer stays DEFERRED until its group end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sched {
    ph: Vec<Phase>,
    sel: Option<usize>,
    n_g: usize,
}

impl Sched {
    pub fn new(layers: usize) -> Self {
        Sched { ph: vec![Phase::Installed; layers], sel: None, n_g: 1 }
    }

    /// Version 4 with the statement's C2' schedule (`n_g` checked by
    /// [`super::defer::Schedule::new`]).
    pub fn with_groups(layers: usize, n_g: usize) -> Self {
        Sched { n_g: n_g.max(1), ..Sched::new(layers) }
    }

    pub fn layers(&self) -> usize {
        self.ph.len()
    }

    pub fn selected(&self) -> Option<usize> {
        self.sel
    }

    pub fn phase(&self, l: usize) -> Option<Phase> {
        self.ph.get(l).copied()
    }

    /// P2 of layer `l`: the next layer in order, before any layer is selected.
    pub fn p2(&mut self, l: usize) -> Result<(), String> {
        let n = self.ph.len();
        if l >= n {
            return Err(format!("P2 of layer {l}: the section has {n} layers"));
        }
        if self.sel.is_some() || self.ph[l] != Phase::Installed || self.ph[..l].iter().any(|p| *p != Phase::P2) {
            return Err(format!("P2 of layer {l} out of order (phases {:?})", self.ph));
        }
        self.ph[l] = Phase::P2;
        Ok(())
    }

    /// Select layer `l` for P4 (V-M3): every P2 ran, every layer above `l`
    /// finished, `l` neither begun nor finished, no layer selected.
    pub fn select(&mut self, l: usize) -> Result<(), String> {
        let n = self.ph.len();
        if l >= n {
            return Err(format!("select layer {l}: the section has {n} layers"));
        }
        if let Some(j) = self.sel {
            return Err(format!("select layer {l}: layer {j} is selected and did not finish"));
        }
        if let Some(j) = self.ph.iter().position(|p| *p == Phase::Installed) {
            return Err(format!("select layer {l}: P2 of layer {j} did not run"));
        }
        if matches!(self.ph[l], Phase::Deferred | Phase::Done) {
            return Err(format!("{}: select layer {l}: it is {:?}", super::defer::SECOND_OPENING, self.ph[l]));
        }
        if self.ph[l] != Phase::P2 {
            return Err(format!("select layer {l}: it is {:?}", self.ph[l]));
        }
        if let Some(j) = (l + 1..n).find(|&j| !matches!(self.ph[j], Phase::Done | Phase::Deferred)) {
            return Err(format!("select layer {l}: layer {j} above it did not finish (P4 runs L-1 .. 0)"));
        }
        self.sel = Some(l);
        Ok(())
    }

    /// The selected layer at its first unit (the prologue).
    pub fn begin(&mut self) -> Result<usize, String> {
        match self.sel {
            Some(l) if self.ph[l] == Phase::P2 => {
                self.ph[l] = Phase::Begun;
                Ok(l)
            }
            Some(l) => Err(format!("layer {l} cannot begin: it is {:?}", self.ph[l])),
            None => Err("no layer selected".into()),
        }
    }

    /// The selected layer, begun (a unit or the epilogue).
    pub fn current(&self) -> Result<usize, String> {
        match self.sel {
            Some(l) if self.ph[l] == Phase::Begun => Ok(l),
            Some(l) => Err(format!("layer {l} did not begin: it is {:?}", self.ph[l])),
            None => Err("no layer selected".into()),
        }
    }

    /// The selected layer finished (once): CLOSED at `n_g = 1`, else
    /// DEFERRED; nothing is selected after it.
    pub fn finish(&mut self) -> Result<usize, String> {
        let l = self.current()?;
        self.ph[l] = if self.n_g == 1 { Phase::Done } else { Phase::Deferred };
        self.sel = None;
        Ok(l)
    }

    /// The group end after `l_b`'s prefix: every layer of its group must be
    /// DEFERRED; then all are CLOSED. Returns the group, ascending.
    pub fn group_end(&mut self, l_b: usize) -> Result<Vec<usize>, String> {
        use super::defer::{Schedule, SCHEDULE_DIFFERS, SECOND_OPENING};
        let n = self.ph.len();
        let g = match Schedule::new(n, self.n_g, 0) {
            Ok(s) if self.n_g >= 2 && l_b < n && s.l_b(l_b) == l_b => s.group(l_b),
            _ => return Err(format!("{SCHEDULE_DIFFERS}: no group ends at layer {l_b}")),
        };
        if self.sel.is_some() {
            return Err(format!("{SCHEDULE_DIFFERS}: group end of layer {l_b} while a layer is open"));
        }
        if let Some(&j) = g.iter().find(|&&j| self.ph[j] != Phase::Deferred) {
            let why = if self.ph[j] == Phase::Done { SECOND_OPENING } else { SCHEDULE_DIFFERS };
            return Err(format!("{why}: group end of layer {l_b}: layer {j} is {:?}", self.ph[j]));
        }
        g.iter().for_each(|&j| self.ph[j] = Phase::Done);
        Ok(g)
    }

    /// V-M4: every layer `0 .. L-1` finished, and nothing is selected.
    pub fn done(&self) -> bool {
        !self.ph.is_empty() && self.sel.is_none() && self.ph.iter().all(|p| *p == Phase::Done)
    }
}

/// Set once the port's model head may draw challenges on `t`; P2 after it is
/// refused (the phase-1 roots must be fixed before those challenges).
static HEAD_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Set by every refusal of this module: `full_done` is then false.
static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The verifier calls this right before the port's model head runs on `t`.
pub fn mark_head() {
    HEAD_SEEN.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// 1 layer's verifier state from its P2 to its finish. `p2` and `lv` share
/// the statement and the layer proof and own a handle of `C_l`, so dropping
/// the state frees the layer (V-M5).
struct FullV {
    p2: Option<LayerP2<'static, SharedChain>>,
    lv: Option<LayerV<'static, E, SharedChain>>,
    chain: SharedChain,
    rec: RecPcs,
    st: Arc<LayerStmt>,
    /// The section; its layer proof is moved to `pr`.
    sec: FullSection,
    pr: Arc<LayerProof<E>>,
    /// [`section_census`] of the whole section, taken at P2.
    census: (u64, u64, u64),
}

/// A layer proof with no parts (the place of a proof moved out).
fn no_layer_proof() -> LayerProof<E> {
    LayerProof {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    }
}

/// The installed sections and the per-layer slots.
struct Multi {
    sched: Sched,
    /// Each layer's section until its P2 takes it.
    secs: Vec<Option<FullSection>>,
    /// Each layer's state from its P2 to its finish.
    slots: Vec<Option<FullV>>,
}

static ML: Mutex<Option<Multi>> = Mutex::new(None);

fn ml() -> std::sync::MutexGuard<'static, Option<Multi>> {
    ML.lock().unwrap_or_else(|e| e.into_inner())
}

/// Install the decoded sections (1 per layer) of a proof; drops any earlier
/// state.
pub fn install_sections(v: Vec<FullSection>) {
    #[cfg(feature = "test-support")]
    MUT7.lock().unwrap_or_else(|e| e.into_inner()).clear();
    HEAD_SEEN.store(false, std::sync::atomic::Ordering::SeqCst);
    REFUSED.store(false, std::sync::atomic::Ordering::SeqCst);
    let n = v.len();
    *ml() = Some(Multi {
        sched: Sched::new(n),
        secs: v.into_iter().map(Some).collect(),
        slots: (0..n).map(|_| None).collect(),
    });
}

/// Install the section of a 1-layer proof.
pub fn install_full(s: FullSection) {
    install_sections(vec![s]);
}

/// The layers of the installed section.
pub fn installed_layers() -> Option<usize> {
    ml().as_ref().map(|m| m.sched.layers())
}

/// V-M1 at P2: the installed section has 1 entry per statement layer.
pub fn check_installed(layers: usize) -> Option<()> {
    let got = installed_layers();
    match got.map(|n| check_layer_count(n, layers)) {
        Some(Ok(())) => Some(()),
        Some(Err(e)) => {
            why(None, &e);
            None
        }
        None => {
            why(None, "no full-layer section installed");
            None
        }
    }
}

/// The published `D_b` of the lowest layer whose P2 did not run yet.
pub fn section_denoms() -> Option<Vec<Vec<Vec<u64>>>> {
    ml().as_ref()?.secs.iter().flatten().next().map(|s| s.denoms.clone())
}

/// Look up the gate code slot after the registered layer P2.
#[cfg(feature = "field_k3")]
pub(crate) fn nano_gate_code_column(layer: u32) -> Result<crate::tv::deg5_zc::AtomSpec, String> {
    let installed = ml();
    let slot = installed.as_ref()
        .filter(|m| m.sched.layers() == crate::tv::f8_contract::N_LAYERS)
        .and_then(|m| m.slots.get(layer as usize))
        .and_then(Option::as_ref)
        .filter(|slot| u32::from(slot.st.layer) == layer)
        .ok_or_else(|| format!("layer {layer}: forward gate statement is missing"))?;
    crate::tv::b3_swiglu_products::forward_code(&slot.st).map_err(|r| r.why)
}

/// Join L12's public row sums to the exact forward statement installed by P2.
/// The composed verifier still has to finish the forward exp and requant
/// proofs before it can report this join as authenticated.
#[cfg(feature = "field_k3")]
pub fn verify_nano_attention_denominators(layer: u32, backward: &[u64]) -> Result<(), String> {
    use crate::tv::f8_contract::N_LAYERS;

    let installed = ml();
    let slot = installed.as_ref()
        .filter(|m| m.sched.layers() == N_LAYERS)
        .and_then(|m| m.slots.get(layer as usize))
        .and_then(Option::as_ref)
        .filter(|slot| u32::from(slot.st.layer) == layer)
        .ok_or_else(|| format!("layer {layer}: forward attention statement is missing"))?;
    let exp = slot.st.exp.as_ref()
        .ok_or_else(|| format!("layer {layer}: forward attention exp statement is missing"))?;
    compare_nano_attention_denominators(layer, exp, backward)
}

#[cfg(feature = "field_k3")]
fn compare_nano_attention_denominators(layer: u32, exp: &ExpLayer, backward: &[u64]) -> Result<(), String> {
    use crate::tv::f8_contract::N_Q_HEADS;

    const NANO_ROW_LOG: usize = 8;
    let rows = 1 << NANO_ROW_LOG;
    if exp.log_s != NANO_ROW_LOG || exp.heads() != N_Q_HEADS || backward.len() != N_Q_HEADS * rows {
        return Err(format!("layer {layer}: attention denominators need {N_Q_HEADS} heads with {rows} rows each"));
    }
    let blocks = exp.blocks();
    for (head, (block_rows, backward_rows)) in exp.d.iter().zip(backward.chunks_exact(rows)).enumerate() {
        if block_rows.len() != blocks.len()
            || block_rows.iter().zip(&blocks).any(|(rs, (row_log, _, _))| rs.len() != 1 << row_log)
        {
            return Err(format!("layer {layer}, query head {head}: invalid forward attention row blocks"));
        }
        // The cover orders disjoint, consecutive query rows within each head.
        for (row, (forward, backward)) in block_rows.iter().flatten().zip(backward_rows).enumerate() {
            if forward != backward {
                return Err(format!("layer {layer}, query head {head}, query row {row}: attention denominator differs"));
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "field_k3"))]
#[test]
fn nano_attention_denominators_follow_forward_head_and_query_row_order() {
    use crate::fasr_next::nonneg_div::DenomSrc;
    use crate::tv::f8_contract::N_Q_HEADS;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout;

    const ROWS: usize = 256;
    let cover = crate::resident::attn::sound::causal_blocks(ROWS.ilog2() as usize, 6);
    // Give every head and row a distinct integer denominator. Include 2^32,
    // which the wire represents directly as u64.
    let values: Vec<u64> = (0..N_Q_HEADS * ROWS)
        .map(|i| (1u64 << 32) - i as u64)
        .collect();
    let d = values
        .chunks_exact(ROWS)
        .map(|head| cover.iter().map(|&(n, _, at)| head[at..at + (1 << n)].to_vec()).collect())
        .collect();
    let exp = ExpLayer {
        log_s: ROWS.ilog2() as usize, depth: cover.len() - 1,
        lb: 1, hb: 1, span: 1, frac: 0, max_d: 1u64 << 32,
        tab: std::sync::Arc::from([B::from(1u64), B::from(2u64)]), d,
    };
    let layout = layers_b3_layout(7, &values).unwrap();
    let division = layout.div.as_ref().unwrap();
    let DenomSrc::Public(backward) = &division.d else { panic!("the Nano division uses public row sums") };
    compare_nano_attention_denominators(7, &exp, backward).unwrap();
}

/// The published `mlp.h` block fracs of the lowest layer whose P2 did not run
/// yet (option (c); empty without it).
pub fn section_hfracs() -> Option<Vec<u32>> {
    ml().as_ref()?.secs.iter().flatten().next().map(|s| s.hfracs.clone())
}

/// The block fracs of the selected layer's option (c) instance.
pub fn stmt_hfracs() -> Option<Vec<u32>> {
    let g = ml();
    let m = g.as_ref()?;
    let s = m.slots.get(m.sched.selected()?)?.as_ref()?;
    s.st.casts.iter().find_map(|c| c.mlph.as_ref()).map(|m| m.hfracs.clone())
}

/// True when every layer `0 .. L-1` finished once with every deferred
/// opening verified, and nothing was refused (V-M4).
pub fn full_done() -> bool {
    !REFUSED.load(std::sync::atomic::Ordering::SeqCst) && ml().as_ref().is_some_and(|m| m.sched.done())
}

#[cfg(test)]
thread_local! {
    /// Test builds: the last refusal text of `why` on this thread.
    static LAST_WHY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Test builds: take the last refusal text of `why` on this thread.
#[cfg(test)]
pub(crate) fn take_last_why() -> Option<String> {
    LAST_WHY.with(|c| c.borrow_mut().take())
}

fn why(layer: Option<usize>, m: &str) {
    #[cfg(test)]
    LAST_WHY.with(|c| *c.borrow_mut() = Some(m.to_string()));
    REFUSED.store(true, std::sync::atomic::Ordering::SeqCst);
    match layer {
        Some(l) => eprintln!("[SKEL] full layer refused (layer {l}): {m}"),
        None => eprintln!("[SKEL] full layer refused (no layer): {m}"),
    }
}

/// A port check on `t` refused with no earlier refusal of this module: name
/// the place (the port's checks carry no site).
pub fn port_refused(layer: Option<usize>, what: &str) {
    if !REFUSED.load(std::sync::atomic::Ordering::SeqCst) {
        why(layer, &format!("{what}: a port check on t refused (the port names no site)"));
    }
}

fn refused_at() -> String {
    #[cfg(feature = "test-support")]
    return format!(" at {:?}", crate::fasr_next::site::last_reject());
    #[cfg(not(feature = "test-support"))]
    String::new()
}

/// Mutations of one kill check; dropped last-in first-out.
#[cfg(feature = "test-support")]
struct KillSet(Vec<crate::fasr_next::site::Mutation>, Vec<crate::fasr_next::c2p_verify::verify::kill::Off>);

#[cfg(feature = "test-support")]
impl Drop for KillSet {
    fn drop(&mut self) {
        while self.1.pop().is_some() {}
        while self.0.pop().is_some() {}
    }
}

/// The C2' verifier checks a kill check may turn off (`C2p:<Site>`).
#[cfg(feature = "test-support")]
const C2P_KILL: [crate::fasr_next::c2p_verify::Site; 8] = {
    use crate::fasr_next::c2p_verify::Site as S;
    [S::ScReduce, S::RowVals, S::BaseOpen, S::FinalQuery, S::ScTail, S::TailOpen, S::FinalSc, S::FinalCheck]
};

/// Test builds only: `ZKML_SKEL_KILL=<Site>[,<Site>..]` turns those sites
/// off in every layer unit, for out-of-process kill checks.
#[cfg(feature = "test-support")]
fn kill_guard() -> Option<KillSet> {
    use crate::fasr_next::site;
    let v = std::env::var("ZKML_SKEL_KILL").ok()?;
    let (mut set, mut c2p) = (Vec::new(), Vec::new());
    for n in v.split(',').map(str::trim) {
        if let Some(c) = n.strip_prefix("C2p:") {
            let Some(s) = C2P_KILL.iter().find(|s| format!("{s:?}") == c) else {
                eprintln!("[SKEL] ZKML_SKEL_KILL names no C2' check {c:?}; nothing is turned off");
                return None;
            };
            c2p.push(crate::fasr_next::c2p_verify::verify::kill::off(*s));
            continue;
        }
        let Some(s) = site::ALL.iter().find(|s| format!("{s:?}") == n) else {
            eprintln!("[SKEL] ZKML_SKEL_KILL names no site {n:?}; nothing is turned off");
            return None;
        };
        set.push(site::mutate(*s));
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("[SKEL] test build: sites {v} are turned off in every layer unit"));
    Some(KillSet(set, c2p))
}

/// Test builds only: `ZKML_SKEL_MUT7=<l>:<j>` runs layer `l`'s P4 on the
/// P2-end state of `C_j`, the verifier twin of the F-ML7 prover mutant.
#[cfg(feature = "test-support")]
static MUT7: Mutex<Vec<(usize, Blake3Chain)>> = Mutex::new(Vec::new());

#[cfg(feature = "test-support")]
fn mut7() -> Option<(usize, usize)> {
    let v = std::env::var("ZKML_SKEL_MUT7").ok()?;
    let (l, j) = v.split_once(':')?;
    Some((l.trim().parse().ok()?, j.trim().parse().ok()?))
}

/// Keep `C_j`'s state at the end of its P2 (F-ML7 kill only).
#[cfg(feature = "test-support")]
fn mut7_record(l: usize, c: &SharedChain) {
    if mut7().is_some_and(|(_, j)| j == l) {
        MUT7.lock().unwrap_or_else(|e| e.into_inner()).push((l, c.snapshot()));
    }
}

/// At layer `l`'s P4 entry, replace `C_l`'s state by `C_j`'s P2-end state.
#[cfg(feature = "test-support")]
fn mut7_apply(l: usize, c: &SharedChain) {
    let Some((ml, j)) = mut7() else { return };
    let snap = MUT7.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|x| x.0 == j).map(|x| x.1.clone());
    if let (true, Some(sn)) = (ml == l, snap) {
        eprintln!("[SKEL] test build: layer {l} P4 runs on the P2 state of C_{j} (F-ML7 kill twin)");
        *c.0.lock().unwrap_or_else(|e| e.into_inner()) = sn;
    }
}

/// P2 of layer `fi.layer` (V-M2): the statement from public data and the
/// published `D_b`, its roots on a new chain `C_l` seeded from `t`, then `t`
/// absorbs `C_l`. Layers run in order `0 .. L-1`, all before the head.
pub fn v_p2(mut fi: FullIn, t: &mut Transcript) -> Option<()> {
    let _g = crate::profile::scope("vfy.full.p2");
    let l = usize::from(fi.layer);
    if HEAD_SEEN.load(std::sync::atomic::Ordering::SeqCst) {
        why(Some(l), "late P2: the port head already drew challenges on t");
        return None;
    }
    if let Err(e) = super::layer_profile_ok() {
        why(Some(l), &e);
        return None;
    }
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(Some(l), "no full-layer section installed");
        return None;
    };
    if let Err(e) = m.sched.p2(l) {
        why(Some(l), &e);
        return None;
    }
    if super::v4port::active() && super::v4drv::p2(u32::from(fi.layer)).is_none() {
        why(Some(l), "version 4: P2 refused by the version-4 verifier");
        return None;
    }
    let Some(sec) = m.secs.get_mut(l).and_then(Option::take) else {
        why(Some(l), "no section entry for this layer");
        return None;
    };
    fi.denoms = sec.denoms.clone();
    if let Some(m) = &mut fi.mlph {
        m.hfracs = sec.hfracs.clone();
    }
    let Some(st) = crate::profile::timed("sub.p2.stmt", || full_stmt(&fi)) else {
        why(Some(l), "no layer statement from the public data and the published D_b");
        return None;
    };
    let c2p = super::stages().c2p;
    if c2p != sec.c2p.is_some() {
        why(Some(l), "the statement's C2' choice and the section differ");
        return None;
    }
    let p2_frame = match &sec.c2p {
        Some(c) => {
            if !sec.roots.is_empty() {
                why(Some(l), "a C2' section carries no per-stack roots");
                return None;
            }
            // Statement checks of the opening before any event (RZK floor, fit).
            if let Err(e) = c2p_shapes(&st).and_then(|sh| c2p_statement(st.layer, &sh, super::c2p_mode())) {
                why(Some(l), &e);
                return None;
            }
            let Some(id) = crate::fasr_next::cast_exact::c2p_main_frame_id(st.layer) else {
                why(Some(l), LAYER_BITS_REFUSAL);
                return None;
            };
            // R-201: a zero main root in a proof is refused by name before P2 absorbs it.
            if let Err(e) = super::zero_c2p_main_root_refusal(&st, &c.main_root) {
                why(Some(l), &e);
                return None;
            }
            let (_, log_n, log_m) = c2p_main(&st);
            Some((id, c.main_root, log_n, log_m))
        }
        None => {
            let ids: Vec<u32> = p2_ids(&st).iter().map(|x| x.0).collect();
            let got: Vec<u32> = sec.roots.iter().map(|x| x.0).collect();
            if ids != got {
                crate::fasr_next::site::reject::<()>(crate::fasr_next::site::Site::Statement);
                why(Some(l), &format!("phase-1 ids differ from the statement's P2 ids{}", refused_at()));
                return None;
            }
            // R-201: a zero Smax root in a proof is refused by name before P2 absorbs it.
            if let Err(e) = super::zero_smax_root_refusal(&st, &sec.roots) {
                why(Some(l), &e);
                return None;
            }
            None
        }
    };
    let pd = param_digest(&t.digest(), &st);
    let chain = SharedChain::new(super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd));
    let census = section_census(&sec);
    let mut sec = sec;
    let pr = Arc::new(std::mem::replace(&mut sec.proof, no_layer_proof()));
    let st = Arc::new(st);
    let sr: &LayerStmt = &st;
    // P2 through D2's O-14 guard (rule p2 = {C2P_MAIN(l)} under st.c2p).
    let lp2 = match p2_frame {
        Some((id, root, log_n, log_m)) => LayerV::<E, SharedChain>::p2_shared(st.clone(), chain.clone(), &mut |mut g| {
            super::absorb_p2_c2p(sr, id, &root, log_n, log_m, &mut g)
        }),
        None => LayerV::<E, SharedChain>::p2_shared(st.clone(), chain.clone(), &mut |mut g| absorb_p2(sr, &sec.roots, &mut g)),
    };
    let Some(lp2) = lp2 else {
        why(Some(l), &format!("P2 refused by the statement screen or the order guard{}", refused_at()));
        return None;
    };
    sync_t(t, &chain.digest());
    #[cfg(feature = "test-support")]
    mut7_record(l, &chain);
    m.slots[l] = Some(FullV { p2: Some(lp2), lv: None, chain, rec: RecPcs::default(), st, sec, pr, census });
    Some(())
}

/// Select layer `l` for its P4 (V-M3); the reverse chain calls this right
/// before the layer's body.
pub fn v_layer(l: usize) -> Option<()> {
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(Some(l), "no full-layer section installed");
        return None;
    };
    if let Err(e) = m.sched.select(l) {
        why(Some(l), &e);
        return None;
    }
    Some(())
}

/// Run `f` on the selected layer, beginning it (prologue) first if needed.
fn with_layer<R>(
    t: &mut Transcript,
    f: impl FnOnce(&mut LayerV<'static, E, SharedChain>, &mut RecPcs, &LayerStmt, &mut Transcript) -> Option<R>,
) -> Option<R> {
    #[cfg(feature = "test-support")]
    let _kill = kill_guard();
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(None, "no layer state (P2 did not run)");
        return None;
    };
    let Some(l) = m.sched.selected() else {
        why(None, "a unit with no layer selected");
        return None;
    };
    let Some(s) = m.slots.get_mut(l).and_then(Option::as_mut) else {
        why(Some(l), "no layer state (P2 did not run)");
        return None;
    };
    if m.sched.phase(l) == Some(Phase::P2) {
        if let Err(e) = m.sched.begin() {
            why(Some(l), &e);
            return None;
        }
        if super::v4port::active() && super::v4drv::begin(l as u32).is_none() {
            why(Some(l), "version 4: P4 entry refused by the version-4 verifier");
            return None;
        }
        #[cfg(feature = "test-support")]
        crate::fasr_next::site::clear_reject();
        let Some(mut lp2) = s.p2.take() else {
            why(Some(l), "no P2 state");
            return None;
        };
        #[cfg(feature = "test-support")]
        mut7_apply(l, &s.chain);
        sync_c(lp2.chain(), t);
        let Some(lv) = crate::profile::timed("vfy.full.begin", || lp2.begin_shared(s.pr.clone())) else {
            why(Some(l), &format!("the layer prologue refused{}", refused_at()));
            return None;
        };
        s.lv = Some(lv);
        sync_t(t, &s.chain.digest());
    }
    if let Err(e) = m.sched.current() {
        why(Some(l), &e);
        return None;
    }
    let FullV { lv, rec, st, .. } = s;
    let Some(lv) = lv.as_mut() else {
        why(Some(l), "the layer already finished");
        return None;
    };
    f(lv, rec, &**st, t)
}

/// Cast unit `(kind, instance)` on the port's claim on its fp8 output (real
/// values); returns the claim on the wide input (real values).
pub fn v_cast(kind: u8, instance: u16, claim: &EvalClaim<E>, n_vars: usize, f: u32, t: &mut Transcript) -> Option<EvalClaim<E>> {
    with_layer(t, |lv, rec, st, t| {
        let l = Some(usize::from(st.layer));
        let Some(i) = cast_index(st, kind, instance) else {
            why(l, &format!("no cast {kind:#x}/{instance} in the statement"));
            return None;
        };
        let inst = &st.casts[i];
        if inst.n() != n_vars || inst.p.q.f != f || claim.point.len() != n_vars {
            why(l, &format!("cast {kind:#x}/{instance}: shape or frac"));
            return None;
        }
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let Some(c6) = crate::profile::timed("vfy.full.cast", || lv.cast(i, &cl, rec)) else {
            why(l, &format!("cast unit {kind:#x}/{instance}{}", refused_at()));
            return None;
        };
        sync_t(t, &lv.chain().digest());
        #[cfg(feature = "field_k3")]
        if super::v4drv::chain_on() {
            fwd_tie_push(st.layer, fwd_tie_of_cast(st, i, claim, &c6));
            if super::v4drv::require_extended_operands() {
                if let Some(operand) = crate::tv::b3_normed_operands::operand_for_cast(kind, instance) {
                    super::v4drv::with(|v| v.record_br14_forward_normed(
                        u32::from(st.layer), operand, &claim.point, claim.value,
                    ))?;
                }
            }
        }
        Some(EvalClaim { point: c6.point, value: c6.value * pow2::<E>(-(inst.p.wide_frac as i64)) })
    })
}

/// [`v_cast`] at a version-4 site whose `f` is the statement's own (a P1
/// ledger row, 11.3), so the caller passes no frac; the shape is checked.
pub fn v_cast_st(kind: u8, instance: u16, claim: &EvalClaim<E>, n_vars: usize, t: &mut Transcript) -> Option<EvalClaim<E>> {
    let f = with_layer(t, |_, _, st, _| {
        let i = cast_index(st, kind, instance)?;
        Some(st.casts[i].p.q.f)
    })?;
    v_cast(kind, instance, claim, n_vars, f, t)
}

/// Requant unit of head `h` on the claim on its output (real values);
/// returns the claim on the numerator (real values).
pub fn v_req(h: usize, claim: &EvalClaim<E>, t: &mut Transcript) -> Option<EvalClaim<E>> {
    with_layer(t, |lv, rec, st, t| {
        let l = Some(usize::from(st.layer));
        let Some(ri) = st.reqs.get(h) else {
            why(l, "requant head");
            return None;
        };
        let num_frac = ri.p.num_frac;
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let Some(q5) = crate::profile::timed("vfy.full.req", || lv.req(h, &cl, rec)) else {
            why(l, &format!("requant unit head {h}{}", refused_at()));
            return None;
        };
        sync_t(t, &lv.chain().digest());
        #[cfg(feature = "field_k3")]
        if super::v4drv::chain_on() {
            fwd_tie_push(st.layer, fwd_tie_of_req(h, claim));
        }
        Some(EvalClaim { point: q5.point, value: q5.value * pow2::<E>(-(num_frac as i64)) })
    })
}

/// Exp unit of head `h` on the dense exp claim; `blk` runs the port's binder
/// of each block's E5 claim on `t` (mask, `c_inv`, scores matmul).
pub fn v_exp(
    h: usize,
    exp_claim: &EvalClaim<E>,
    t: &mut Transcript,
    blk: &mut dyn FnMut(usize, &EvalClaim<E>, &mut Transcript) -> Option<()>,
) -> Option<()> {
    with_layer(t, |lv, rec, st, t| {
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: exp_claim.point.clone(), y: exp_claim.value };
        // Exclusive of the hook: the binder's own leaves are keyed already.
        let mut hook_s = 0.0f64;
        let mut hook = |b: usize, c: &EvalClaim<E>, ch: &mut dyn FsChain| -> Option<()> {
            sync_t(t, &ch.digest());
            let t0 = std::time::Instant::now();
            blk(b, c, t)?;
            hook_s += t0.elapsed().as_secs_f64();
            sync_c(ch, t);
            Some(())
        };
        let t0 = std::time::Instant::now();
        let ok = lv.exp_head(h, &cl, rec, &mut hook).is_some();
        if crate::profile::enabled() {
            let ex = (t0.elapsed().as_secs_f64() - hook_s).max(0.0);
            crate::profile::record("vfy.full.exp", std::time::Duration::from_secs_f64(ex));
        }
        if !ok {
            why(Some(usize::from(st.layer)), &format!("exp unit head {h}{}", refused_at()));
            return None;
        }
        sync_t(t, &lv.chain().digest());
        #[cfg(feature = "field_k3")]
        if super::v4drv::chain_on() {
            fwd_tie_push(st.layer, fwd_tie_of_exp(h, exp_claim));
            super::v4drv::with(|v| v.record_br14_forward_numerator(
                u32::from(st.layer), h, &exp_claim.point, exp_claim.value,
            ))?;
        }
        Some(())
    })
}

/// A forward claim on view column `view` of the selected layer (the layer
/// input `X`, the SwiGLU `Up`): its tie on a chained step. No transcript event.
pub fn v_fwd_view(view: crate::skel::v4v::bwd_graph::View, claim: &EvalClaim<E>) {
    #[cfg(feature = "field_k3")]
    if super::v4drv::chain_on() {
        let layer = ml().as_ref().and_then(|m| {
            let l = m.sched.selected()?;
            m.slots.get(l)?.as_ref().map(|s| s.st.layer)
        });
        let Some(layer) = layer else {
            why(None, &format!("forward view {view:?} with no layer selected"));
            return;
        };
        let col = crate::skel::v4v::bwd_layer::BwdCol::View(view);
        fwd_tie_push(layer, Some(FwdTie::View { col, point: claim.point.clone(), value: claim.value }));
        if view == crate::skel::v4v::bwd_graph::View::Up {
            let frac = super::v4drv::layer_up_weight_frac(usize::from(layer));
            // The driver latches refusals and fails its later opening hooks.
            let _ = super::v4drv::with(|v| v.record_br14_forward_up(u32::from(layer), frac, &claim.point, claim.value));
        }
    }
    #[cfg(not(feature = "field_k3"))]
    let _ = (view, claim);
}

/// The epilogue of the selected layer, its C2' opening on `C_l`, then every
/// deferred Ligero opening on `t`; then the layer's state is freed (V-M5).
pub fn v_finish(pcs: &LigeroPcs, t: &mut Transcript) -> Option<()> {
    #[cfg(feature = "test-support")]
    let _kill = kill_guard();
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(None, "no layer state at the epilogue");
        return None;
    };
    let l = match m.sched.current() {
        Ok(l) => l,
        Err(e) => {
            why(m.sched.selected(), &format!("epilogue: {e}"));
            return None;
        }
    };
    let lo = Some(l);
    let Some(s) = m.slots.get_mut(l).and_then(Option::as_mut) else {
        why(lo, "no layer state at the epilogue");
        return None;
    };
    let Some(mut lv) = s.lv.take() else {
        why(lo, "the layer did not begin");
        return None;
    };
    sync_c(lv.chain(), t);
    if crate::profile::timed("vfy.full.epilogue", || lv.finish(&mut s.rec)).is_none() {
        why(lo, &format!("the layer epilogue refused{}", refused_at()));
        return None;
    }
    let (st, sec, pr): (&LayerStmt, &FullSection, &LayerProof<E>) = (&s.st, &s.sec, &s.pr);
    // C2': 1 opening of the layer's commitments on `C_l`, after its last claim.
    if let Some(c) = &sec.c2p {
        let _g = crate::profile::scope("vfy.full.c2p");
        let (map, _, _) = c2p_main(st);
        let claims = match main_claims(&map, &s.rec.opens, &c.vals) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let mode = super::c2p_mode();
        let (shapes, cst) = match c2p_shapes(st).and_then(|sh| Ok((sh.clone(), c2p_statement(st.layer, &sh, mode)?))) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let roots = match c2p_roots(pr, &shapes, c.main_root) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let mut cl = vec![claims];
        for &(o, _, _) in &shapes[1..] {
            cl.push(s.rec.claims.iter().filter(|x| x.0 == o).map(|x| (x.1.offset, x.1.log_size, x.2.clone(), x.3)).collect());
        }
        let Some(rcl) = cl.iter().map(|v| v.iter().map(rpcsv_claim).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>()
        else {
            why(lo, "C2' claim conversion");
            return None;
        };
        let mut cms = c2p_commitments(st.layer, &shapes, &roots, mode);
        let (mut cst, mut rcl) = (cst, rcl);
        if super::v4port::active() {
            if let Err(e) = layer_mask(&mut cst, &mut cms, &mut rcl, c.mask_root, mode) {
                why(lo, &e);
                return None;
            }
        }
        #[cfg(feature = "field_k3")]
        if super::v4port::active() && super::v4drv::chain_on() {
            if let Err(e) = v_fwd_ties(st) {
                why(lo, &format!("forward-point ties: {e}"));
                return None;
            }
        }
        let res = if super::v4port::active() {
            // Version 4: RPCS-V's layer door (or prefix and group end) on a
            // copy of `C_l`, written back; the wire is the verifier's own.
            let mut bc = s.chain.snapshot();
            let r = super::v4drv::finish_layer(u32::from(st.layer), &mut bc, &cst, &cms, &rcl)
                .ok_or_else(|| super::v4drv::refusal().map_or_else(|| "refused".to_string(), |r| r.line()));
            *s.chain.0.lock().unwrap_or_else(|e| e.into_inner()) = bc;
            r
        } else {
            let mut ch = s.chain.clone();
            c2p_verify_any(&mut ch, &cst, &cms, &rcl, &c.opening)
        };
        if let Err(e) = res {
            why(lo, &format!("the C2' opening of the layer's {} commitments refused: {e}", cms.len()));
            return None;
        }
        let n: Vec<String> = shapes.iter().zip(&cl).map(|(x, v)| format!("oracle {} (2^{}, m 2^{}) {} claims", x.0, x.1, x.2, v.len())).collect();
        eprintln!("[SKEL] C2' opening verified (layer {l}): {}", n.join(", "));
    }
    sync_t(t, &s.chain.digest());
    let _tail = crate::profile::scope("vfy.full.tail");
    let Some(roots) = super::bridge_roots_with(st, &sec.roots, pr, sec.c2p.is_some()) else {
        why(lo, "layer roots");
        return None;
    };
    let lig: Vec<&(CommitId, Vec<E>, E)> = s.rec.opens.iter().filter(|o| sec.c2p.is_none() || !is_main(o.0)).collect();
    if lig.len() != sec.opens.len() {
        why(lo, &format!("{} openings asked, {} carried", lig.len(), sec.opens.len()));
        return None;
    }
    for (k, ((id, point, value), pf)) in lig.into_iter().zip(&sec.opens).enumerate() {
        let Some(root) = roots.iter().find(|r| r.0 == *id).map(|r| r.1) else {
            why(lo, &format!("opening {k}: no root for {id:?}"));
            return None;
        };
        absorb_open_frame(t, st.layer, *id, point, *value);
        let c = LigeroCommitment::open(root);
        if !pcs.verify_ext(&c, point, *value, pf, point.len(), t) {
            why(lo, &format!("opening {k} of {id:?} refused by the Ligero verifier"));
            return None;
        }
    }
    eprintln!(
        "[SKEL] full layer verified (layer {l}): {} casts, {} requant heads, {} exp heads, {} openings",
        st.casts.len(),
        st.reqs.len(),
        st.exp.as_ref().map_or(0, |e| e.heads()),
        s.rec.opens.len()
    );
    let (total, var, canon) = s.census;
    eprintln!(
        "[SKEL] full section census (layer {l}): {total} B, dedup-variable {var} B, full-path canonical {canon} B, \
         {} phase-1 roots, {} openings",
        sec.roots.len(),
        sec.opens.len()
    );
    taglog_flush();
    if let Err(e) = m.sched.finish() {
        why(lo, &e);
        return None;
    }
    m.slots[l] = None;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_proof() -> LayerProof<E> {
        LayerProof {
            prologue: Vec::new(),
            casts: Vec::new(),
            reqs: Vec::new(),
            y_roots: Vec::new(),
            epilogue: Vec::new(),
            y_vals_zeta: Vec::new(),
            ip: Vec::new(),
            exp: None,
            stacks: Vec::new(),
        }
    }

    /// A P2 after the port head's challenges on `t` is refused before any
    /// section or statement is read; with sections installed, a selection
    /// before P2, a unit with no layer selected and an epilogue with no
    /// layer are refused and leave `t` alone (the only test of the globals).
    #[test]
    fn a_late_p2_is_refused_on_the_port_transcript() {
        let fi = FullIn {
            layer: 0,
            ns: 1,
            nm: 1,
            nd: 1,
            n_q: 1,
            n_kv: 1,
            n1_frac: 22,
            rope_out_frac: 22,
            v_pre_frac: 22,
            out_frac: 22,
            order: 0,
            num_fracs: vec![22],
            cfg: crate::wide_exp::WideExpConfig { digit_bits: 8, num_digits: 2, frac_bits: 21, out_frac_bits: 21 },
            max_d: 1,
            denoms: Vec::new(),
            mlph: None,
            mlp_half: None,
            h_b1: None,
        };
        let mut t = Transcript::new(b"c3-late-p2");
        mark_head();
        let d0 = t.digest();
        assert!(v_p2(fi.clone(), &mut t).is_none(), "P2 after the head");
        assert!(
            take_last_why().is_some_and(|m| m.starts_with("late P2")),
            "why() runs on the test thread: the capture holds its text"
        );
        assert_eq!(t.digest(), d0, "a refused P2 touches no transcript");
        assert!(installed_layers().is_none() && !full_done());
        HEAD_SEEN.store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(v_p2(fi, &mut t).is_none(), "no section installed: refused for that reason");
        assert_eq!(t.digest(), d0);
        install_sections(vec![sec(0, false), sec(1, false)]);
        assert_eq!(installed_layers(), Some(2));
        assert!(check_installed(2).is_some());
        assert!(!full_done(), "installed, nothing ran");
        assert!(check_installed(3).is_none(), "2 entries for 3 layers");
        assert!(v_layer(1).is_none(), "select before P2");
        let c = EvalClaim { point: vec![E::zero()], value: E::zero() };
        assert!(v_cast(cast_kind::N1_WIDE, 0, &c, 1, 22, &mut t).is_none(), "a unit with no layer selected");
        assert!(v_req(0, &c, &mut t).is_none());
        assert!(v_finish(&LigeroPcs { queries: 1 }, &mut t).is_none(), "an epilogue with no layer");
        assert_eq!(t.digest(), d0, "refusals touch no transcript");
        assert!(!full_done());
        install_sections(Vec::new());
        assert!(!full_done(), "0 layers is never done");
        // F2 (R-201): the per-stack arm of v_p2 refuses a zero Smax root by name (the 2nd author's arms).
        crate::skel::zero_root_oracle_tests::t2_stack_arms();
        crate::skel::zero_root_sa_tests::t2();
    }

    /// F2 (R-201) at the C2' arm of `v_p2`, in its own process: `skel::adopt` is
    /// process-global (a OnceLock), so only the parent test below runs this one, alone in a
    /// child (`--exact --ignored`). The design is C2' at statement version 3: the arm has no
    /// version branch, and the version-4 port screen before it is off at version 3.
    #[cfg(feature = "field_k3")]
    #[test]
    #[ignore = "own process (skel::adopt is global): the_c2p_arm_refuses_a_zero_main_root_in_its_own_process runs it"]
    fn c2p_arm_zero_main_root_child() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let stages = crate::skel::Stages { full: true, c2p: true, ..Default::default() };
        crate::skel::adopt(stages, 3, Some(vec![0u8; 16])).expect("adopt the C2' design at version 3");
        assert!(crate::skel::stages().c2p && crate::skel::stmt_version() == 3, "precondition: C2' at version 3");
        let (ns, nm, nd) = (2usize, 2usize, 2usize);
        let d1: Vec<Vec<u64>> =
            crate::resident::attn::sound::causal_blocks(ns, nd).iter().map(|&(nr, _, _)| vec![1u64; 1usize << nr]).collect();
        let fi = FullIn {
            layer: 0,
            ns,
            nm,
            nd,
            n_q: 1,
            n_kv: 1,
            n1_frac: 22,
            rope_out_frac: 22,
            v_pre_frac: 22,
            out_frac: 22,
            order: zkml_verifier::fasr_next::REQ_ORDER_NONE,
            num_fracs: vec![22],
            cfg: crate::wide_exp::WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 },
            max_d: 1 << 20,
            denoms: vec![d1.clone()],
            // Version 3 needs the option (c) `mlp.h` cast (nh >= 1) to pass the statement screen.
            mlph: Some(MlpHIn { h_an: 37, n_vars: 8, n_c: 7, hfracs: vec![38, 14] }),
            mlp_half: None,
            h_b1: None,
        };
        let st = full_stmt(&fi).expect("the full-layer statement of the small shape");
        assert!(st.c2p, "the statement takes the adopted C2' design");
        assert!(p2_ids(&st).iter().any(|x| x.1 == CommitId::Smax), "the layer has an Smax column");
        let name = "zero Smax placeholder root in a proof";
        let run = |root: Root| {
            let sec = FullSection {
                roots: Vec::new(),
                denoms: vec![d1.clone()],
                hfracs: vec![38, 14],
                proof: empty_proof(),
                opens: Vec::new(),
                c2p: Some(C2pPart { main_root: root, mask_root: None, vals: vec![vec![E::one()]], opening: vec![1u8; 5] }),
            };
            install_sections(vec![sec]);
            let mut t = Transcript::new(b"c2p-zero-root-child");
            let d0 = t.digest();
            let _ = take_last_why();
            let r = catch_unwind(AssertUnwindSafe(|| v_p2(fi.clone(), &mut t).is_some()));
            (r.ok(), take_last_why(), t.digest() != d0)
        };
        let (acc, text, moved) = run([0u8; 32]);
        assert_eq!(acc, Some(false), "zero main root: the verifier must refuse and not panic");
        let text = text.expect("a refusal text");
        assert!(text.starts_with(name) && text.contains("C2' main root of layer 0"), "refused by another text: {text}");
        assert!(!moved, "the refusal comes before P2 absorbs a frame");
        let (acc, text, _) = run([7u8; 32]);
        assert!(!text.is_some_and(|t| t.starts_with(name)), "control: a nonzero main root is not refused by the name");
        assert_eq!(acc, Some(true), "control: a nonzero main root passes the arm and P2 runs");
        install_sections(Vec::new());
        println!("FORGERY c2p zero main root: REFUSED by name before P2, no panic (control: nonzero root passes the check)");
        println!("C2P_ZERO_ROOT_ARM_PASS layer=0 smax_column=true control_accepted={}", acc == Some(true));
    }

    /// Runs [`c2p_arm_zero_main_root_child`] alone in a child process and reads its result.
    #[cfg(feature = "field_k3")]
    #[test]
    fn the_c2p_arm_refuses_a_zero_main_root_in_its_own_process() {
        let exe = std::env::current_exe().expect("the test binary");
        let out = std::process::Command::new(exe)
            .args(["--exact", "skel::full::tests::c2p_arm_zero_main_root_child", "--ignored", "--nocapture", "--test-threads=1"])
            .output()
            .expect("run the child test");
        let so = String::from_utf8_lossy(&out.stdout);
        let se = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "child failed: {so}\n{se}");
        assert!(so.contains("test result: ok. 1 passed"), "the child ran 1 test: {so}");
        assert!(so.contains("C2P_ZERO_ROOT_ARM_PASS"), "the child reached its last line: {so}");
        assert!(!so.contains("panicked") && !se.contains("panicked"), "no panic in the child: {se}");
    }

    fn sec(tag: u8, c2p: bool) -> FullSection {
        FullSection {
            roots: if c2p { Vec::new() } else { vec![(0x10, [tag; 32])] },
            denoms: vec![vec![vec![u64::from(tag)]]],
            hfracs: Vec::new(),
            proof: empty_proof(),
            opens: Vec::new(),
            c2p: c2p.then(|| C2pPart { main_root: [tag; 32], mask_root: None, vals: vec![vec![E::one()]], opening: vec![tag; 5] }),
        }
    }

    fn body(b: &[u8]) -> &[u8] {
        &b[..b.len() - 16]
    }

    /// V-M1 (F-ML5 at the parser): version 7 round-trips; 1 layer keeps
    /// today's bytes; bad counts, layer order, duplicates, mixed versions,
    /// nesting and left-over bytes are refused by name.
    #[test]
    fn groups_of_2_defer_each_layer_until_its_group_end_v_m3() {
        use super::super::defer::{SCHEDULE_DIFFERS, SECOND_OPENING};
        let mut s = Sched::with_groups(4, 2);
        (0..4).for_each(|l| s.p2(l).unwrap());
        for l in [3, 2] {
            s.select(l).unwrap();
            s.begin().unwrap();
            assert_eq!(s.finish(), Ok(l));
            assert_eq!(s.phase(l), Some(Phase::Deferred));
        }
        assert!(s.select(3).unwrap_err().starts_with(SECOND_OPENING), "a DEFERRED layer begins again");
        assert!(s.group_end(0).unwrap_err().starts_with(SCHEDULE_DIFFERS), "layers 0, 1 not deferred");
        assert!(s.group_end(3).unwrap_err().starts_with(SCHEDULE_DIFFERS), "3 is not an l_b");
        assert_eq!(s.group_end(2), Ok(vec![2, 3]));
        assert!(s.group_end(2).unwrap_err().starts_with(SECOND_OPENING), "2nd group end");
        assert!(!s.done());
        for l in [1, 0] {
            s.select(l).unwrap();
            s.begin().unwrap();
            s.finish().unwrap();
        }
        assert!(!s.done(), "DEFERRED is not CLOSED (V-M4)");
        assert_eq!(s.group_end(0), Ok(vec![0, 1]));
        assert!(s.done());
        assert!(s.select(2).unwrap_err().starts_with(SECOND_OPENING), "a CLOSED layer begins again");
        let mut one = Sched::new(2);
        assert!(one.group_end(0).is_err(), "n_g = 1 has no group end");
    }

    #[test]
    fn a_proof_file_with_257_layer_entries_is_refused_by_name_at_decode() {
        let dir = std::env::temp_dir().join(format!("d2m_l257_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (n, ok) in [(256usize, true), (257, false)] {
            let v: Vec<FullSection> = (0..n).map(|i| sec(i as u8, false)).collect();
            let mut file = b"port proof bytes".to_vec();
            file.extend_from_slice(&full_sections_bytes(&v));
            let p = dir.join(format!("l{n}.zkp"));
            std::fs::write(&p, &file).unwrap();
            let (b, end) = super::super::read_section_file(p.to_str().unwrap()).unwrap();
            assert_eq!(end, 16, "the section starts after the port bytes");
            match decode_sections(&b) {
                Ok(d) => assert!(ok && d.len() == n, "{n} entries accepted"),
                Err(e) => assert!(!ok && e.contains(LAYER_BITS_REFUSAL), "{n}: {e}"),
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn multi_sections_round_trip_and_refuse_bad_framing() {
        let three: Vec<FullSection> = (0..3).map(|i| sec(i, false)).collect();
        let b = full_sections_bytes(&three);
        assert_eq!(&b[..4], &FULL_VERSION_MULTI.to_le_bytes());
        assert_eq!(&b[4..12], &3u64.to_le_bytes(), "u64 count");
        assert_eq!(&b[12..16], &0u32.to_le_bytes(), "entry 0 layer field");
        assert_eq!(&b[b.len() - 8..], &super::super::MAGIC);
        let d = decode_sections(body(&b)).unwrap();
        assert_eq!(d.len(), 3);
        for (x, y) in d.iter().zip(&three) {
            assert_eq!((&x.roots, &x.denoms), (&y.roots, &y.denoms));
        }
        assert_eq!(full_sections_bytes(&d), b, "byte-exact re-encode");
        let one = full_sections_bytes(&three[..1]);
        assert_eq!(one, full_section_bytes(&three[0]), "1 layer: today's version 3 bytes");
        assert_eq!(decode_sections(body(&one)).unwrap().len(), 1);
        let one4 = full_sections_bytes(&[sec(9, true)]);
        assert_eq!(&one4[..4], &FULL_VERSION_C2P.to_le_bytes(), "1 C2' layer: version 4");
        assert_eq!(decode_sections(body(&one4)).unwrap()[0].c2p, sec(9, true).c2p);
        let two4: Vec<FullSection> = (0..2).map(|i| sec(i, true)).collect();
        assert_eq!(decode_sections(body(&full_sections_bytes(&two4))).unwrap().len(), 2);
        let err = |v: &[u8]| match decode_sections(v) {
            Err(e) => e,
            Ok(d) => panic!("accepted {} entries", d.len()),
        };
        let entries = |v: &[(u32, &FullSection)]| {
            let mut w = Vec::new();
            wire::put_u32(&mut w, FULL_VERSION_MULTI);
            wire::put_len(&mut w, v.len());
            for (l, s) in v {
                wire::put_u32(&mut w, *l);
                put_full(&mut w, s);
            }
            w
        };
        let (t0, t1, t2) = (&three[0], &three[1], &three[2]);
        assert!(err(&entries(&[(0, t0)])).contains("1 entries"), "version 7 with 1 layer");
        assert!(err(&entries(&[])).contains("0 entries"));
        let e = err(&entries(&[(1, t1), (0, t0), (2, t2)]));
        assert!(e.contains("entry 0 carries layer 1"), "out of order: {e}");
        let e = err(&entries(&[(0, t0), (2, t2), (1, t1)]));
        assert!(e.contains("entry 1 carries layer 2"), "out of order: {e}");
        let e = err(&entries(&[(0, t0), (1, t1), (1, t1), (2, t2)]));
        assert!(e.contains("entry 2 carries layer 1"), "duplicate: {e}");
        let e = err(&entries(&[(0, t0), (1, t1), (2, t2), (2, t2)]));
        assert!(e.contains("entry 3 carries layer 2"), "duplicate last: {e}");
        let e = err(&entries(&[(0, t0), (1, &sec(1, true))]));
        assert!(e.contains("mixes section versions"), "{e}");
        let e = err(&entries(&[(0, &sec(0, true)), (1, t1)]));
        assert!(e.contains("mixes section versions"), "{e}");
        let mut long = body(&b).to_vec();
        long.push(0);
        assert!(err(&long).contains("TrailingBytes"));
        let bb = body(&b);
        assert!(err(&bb[..bb.len() - 3]).starts_with("multi section: entry 2"), "last entry cut, count kept");
        let mut nest = Vec::new();
        wire::put_u32(&mut nest, FULL_VERSION_MULTI);
        wire::put_len(&mut nest, 2);
        wire::put_u32(&mut nest, 0);
        put_multi(&mut nest, &three[..2]);
        assert!(err(&nest).contains("entry 0: BadFraming"), "a nested version 7");
        let mut big = Vec::new();
        wire::put_u32(&mut big, FULL_VERSION_MULTI);
        wire::put_len(&mut big, MAX_LAYERS + 1);
        big.resize(big.len() + 4 * MAX_LAYERS, 0);
        assert!(err(&big).contains("257 entries"));
        let two = decode_sections(body(&full_sections_bytes(&three[..2]))).unwrap();
        let e = check_layer_count(two.len(), 3).unwrap_err();
        assert!(e.contains("2 layer entries for a statement of 3 layers"), "last entry dropped: {e}");
        assert!(check_layer_count(1, 2).is_err(), "a 1-layer section for 2 layers");
        assert!(check_layer_count(2, 1).is_err(), "version 7 for 1 layer");
        assert!(check_layer_count(3, 3).is_ok());
        let e = check_layer_count(257, 257).unwrap_err();
        assert!(e.contains("257 layers") && e.contains("at most 256"), "{e}");
        assert!(check_layer_count(256, 256).is_ok(), "256 layers fit 8 bits");
        let e = check_layer_count(2, 257).unwrap_err();
        assert!(e.contains("at most 256"), "the layer limit is named before the entry count: {e}");
        assert!(crate::fasr_next::cast_exact::c2p_main_frame_id(256).is_none());
    }

    /// A version 7 container refuses entries with and without option (c)
    /// (section versions 3 or 4 beside 5 or 6), by name.
    #[test]
    fn a_container_refuses_entries_with_and_without_option_c() {
        let optc = |tag: u8, c2p: bool| FullSection { hfracs: vec![10, 11], ..sec(tag, c2p) };
        let entries = |v: &[FullSection]| {
            let mut w = Vec::new();
            wire::put_u32(&mut w, FULL_VERSION_MULTI);
            wire::put_len(&mut w, v.len());
            for (l, s) in v.iter().enumerate() {
                wire::put_u32(&mut w, l as u32);
                put_full(&mut w, s);
            }
            w
        };
        let Ok(ok) = decode_sections(&entries(&[optc(0, false), optc(1, false)])) else { panic!("refused") };
        assert!(ok.iter().all(|s| !s.hfracs.is_empty()));
        for (a, b) in [
            (optc(0, false), sec(1, false)),
            (sec(0, false), optc(1, false)),
            (optc(0, true), sec(1, true)),
            (sec(0, true), optc(1, true)),
        ] {
            let Err(e) = decode_sections(&entries(&[a, b])) else { panic!("accepted a mix") };
            assert!(e.contains("mixes layers with and without option (c)"), "{e}");
        }
    }

    /// V-M3, V-M4: P2 runs 0 .. L-1, P4 runs L-1 .. 0, 1 layer at a time,
    /// each begun and finished once; done only when all finished.
    #[test]
    fn the_layer_schedule_runs_p2_up_then_p4_down_once_each() {
        let mut s = Sched::new(3);
        assert!(s.select(2).is_err(), "select before P2");
        assert!(s.p2(1).is_err(), "P2 out of order");
        s.p2(0).unwrap();
        assert!(s.p2(0).is_err(), "P2 twice");
        s.p2(1).unwrap();
        assert!(s.select(1).unwrap_err().contains("P2 of layer 2 did not run"));
        s.p2(2).unwrap();
        assert!(s.p2(3).is_err());
        assert!(s.current().is_err() && s.begin().is_err() && s.finish().is_err(), "nothing selected");
        assert!(s.select(1).unwrap_err().contains("layer 2 above it"), "P4 starts at L-1");
        assert!(s.select(3).is_err());
        s.select(2).unwrap();
        assert!(s.select(2).is_err(), "selected twice");
        assert!(s.select(1).unwrap_err().contains("layer 2 is selected"));
        assert!(s.current().is_err() && s.finish().is_err(), "not begun");
        assert_eq!(s.begin(), Ok(2));
        assert!(s.begin().is_err(), "begun twice");
        assert!(s.p2(2).is_err(), "P2 after P4 began");
        assert_eq!(s.current(), Ok(2));
        assert!(s.select(1).is_err(), "another layer while 2 is begun");
        assert_eq!(s.finish(), Ok(2));
        assert!(s.finish().is_err(), "a second finish");
        assert!(s.select(2).is_err(), "a finished layer");
        assert!(!s.done());
        s.select(1).unwrap();
        s.begin().unwrap();
        s.finish().unwrap();
        assert!(!s.done(), "layer 0 left");
        s.select(0).unwrap();
        assert!(!s.done(), "selected, not finished");
        s.begin().unwrap();
        s.finish().unwrap();
        assert!(s.done());
        assert!(!Sched::new(0).done(), "0 layers is never done");
        let mut one = Sched::new(1);
        one.p2(0).unwrap();
        one.select(0).unwrap();
        one.begin().unwrap();
        one.finish().unwrap();
        assert!(one.done(), "L = 1");
    }

    #[test]
    fn varint_lengths_follow_leb128() {
        for (x, n) in [(0u64, 1u64), (127, 1), (128, 2), (16_383, 2), (16_384, 3), (u64::MAX, 10)] {
            assert_eq!(varint_len(x), n, "{x}");
        }
    }

    #[test]
    fn the_section_round_trips_and_refuses_a_trailing_byte_or_old_version() {
        let s = FullSection {
            roots: vec![(0x10, [7u8; 32]), (0x7F, [9u8; 32])],
            denoms: vec![vec![vec![1, 2], vec![3]]],
            hfracs: Vec::new(),
            proof: empty_proof(),
            opens: Vec::new(),
            c2p: None,
        };
        let b = full_section_bytes(&s);
        let n = b.len();
        assert_eq!(&b[n - 8..], &super::super::MAGIC);
        let body = &b[..n - 16];
        let d = decode_full(body).unwrap();
        assert_eq!(d.roots, s.roots);
        assert_eq!(d.denoms, s.denoms);
        let mut long = body.to_vec();
        long.push(0);
        assert!(decode_full(&long).is_err());
        let mut old = body.to_vec();
        old[0] = 2;
        assert!(decode_full(&old).is_err(), "a per-site (v2) section is refused");
        let (total, var, canon) = section_census(&s);
        assert_eq!((total, var, canon), (body.len() as u64, 0, body.len() as u64));
        let op: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let c = C2pPart { main_root: [5; 32], mask_root: None, vals: vec![vec![E::one(), E::zero()]], opening: op };
        let s4 = FullSection { c2p: Some(c.clone()), ..s };
        let b4 = full_section_bytes(&s4);
        let d4 = decode_full(&b4[..b4.len() - 16]).unwrap();
        assert_eq!(d4.c2p, Some(c), "the C2' part round-trips (version 4)");
        assert_eq!(&b4[..4], &FULL_VERSION_C2P.to_le_bytes());
        // 1 commitment (4, 2): sc_reduce 3 x 2 E = 144 B, then its 4 row values.
        let m = c2p_offsets(&s4, &[(1, 4, 2)]).unwrap();
        let names: Vec<&str> = m.iter().map(|x| x.0).collect();
        assert_eq!(names, ["c2p_main_root", "c2p_vals0", "c2p_rowval_main", "c2p_opening_mid"]);
        assert_eq!(&b4[m[0].1..m[0].1 + 32], &[5u8; 32], "main root offset");
        assert_eq!(b4[m[1].1], 1, "first column value (1) offset");
        assert_eq!(b4[m[2].1], 144, "first row value offset");
        assert_eq!(b4[m[3].1], 150, "middle opening byte offset");
        assert!(c2p_offsets(&s4, &[(1, 10, 2)]).is_none(), "row values past the opening");
    }

    /// RZK s4: a hiding C2' opening needs ell_max >= 25 under H1-K3; open
    /// openings take any shape; other modes are refused.
    #[test]
    fn hiding_c2p_openings_below_the_h1k3_floor_are_refused() {
        use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_OPEN, MODE_SALTED};
        let settled = [(1, 31, 6), (2, 21, 3), (3, 27, 3)];
        let gate128 = [(1, 26, 6), (2, 21, 3), (3, 27, 3)];
        assert!(c2p_hiding_floor(&settled, MODE_H1).is_ok(), "n = 25");
        let e = c2p_hiding_floor(&gate128, MODE_H1).unwrap_err();
        assert!(e.starts_with("hiding opening below the H1-K3 floor: n = ell_max = 24"), "{e}");
        assert!(c2p_hiding_floor(&[(3, 27, 3)], MODE_H1).is_err(), "exp Y alone, n = 24");
        assert!(c2p_hiding_floor(&[(2, 21, 3)], MODE_H1).is_err(), "cast Y alone, n = 18");
        assert!(c2p_hiding_floor(&gate128, MODE_OPEN).is_ok());
        assert!(c2p_hiding_floor(&settled, MODE_SALTED).is_err());
        assert!(c2p_statement(0, &gate128, MODE_H1).is_err(), "the statement refuses it too");
        let st = c2p_statement(7, &settled, MODE_OPEN).unwrap();
        assert_eq!(st, crate::fasr_next::c2p_verify::Statement::settled(7, false, false), "layer from the caller");
    }

    /// V14-G: at version 4 only modes 0 and 7 open; modes 1 and 3 are refused
    /// by name; mode 7 has the floor 19 and the ceiling 25.
    #[test]
    fn version_4_takes_modes_0_and_7_only() {
        use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_H1K3E, MODE_OPEN, MODE_SALTED};
        let settled = [(1, 31, 6), (2, 21, 3), (3, 27, 3)];
        let at19 = [(1, 25, 6)];
        let at18 = [(1, 24, 6)];
        let at26 = [(1, 32, 6)];
        for sv in [4u8] {
            assert!(c2p_hiding_floor_at(&settled, MODE_OPEN, sv).is_ok());
            assert!(c2p_hiding_floor_at(&settled, MODE_H1K3E, sv).is_ok());
            assert!(c2p_hiding_floor_at(&at19, MODE_H1K3E, sv).is_ok());
            assert!(c2p_hiding_floor_at(&at18, MODE_H1K3E, sv).unwrap_err().starts_with("hiding opening below the H1-K3E floor"));
            assert!(c2p_hiding_floor_at(&at26, MODE_H1K3E, sv).unwrap_err().starts_with("hiding opening above the H1-K3E ceiling"));
            assert_eq!(c2p_hiding_floor_at(&settled, MODE_H1, sv).unwrap_err(), "mode 3 at statement version 4");
            assert_eq!(c2p_hiding_floor_at(&settled, MODE_SALTED, sv).unwrap_err(), "mode 1 at statement version 4");
        }
        assert!(c2p_hiding_floor_at(&settled, MODE_H1K3E, 3).is_err(), "mode 7 is a version 4 mode");
        assert!(c2p_hiding_floor_at(&settled, MODE_H1, 3).is_ok());
    }

    /// `RecPcs::claim` records claims on oracles 2 and 3 only, at the column's arity.
    #[test]
    fn recpcs_records_y_claims_and_refuses_main_or_bad_arity() {
        let col = ColSlot { id: CommitId::YLo, slot: 1, log_size: 2, offset: 4 };
        let mut r = RecPcs::default();
        let pt = vec![E::one(), E::zero()];
        assert!(r.claim(C2P_EXP_Y, &col, &pt, E::one()));
        assert!(!r.claim(crate::fasr_next::cast_exact::C2P_MAIN, &col, &pt, E::one()), "main goes through open");
        assert!(!r.claim(C2P_CAST_Y, &col, &pt[..1], E::one()), "arity");
        assert_eq!(r.claims.len(), 1);
        assert_eq!((r.claims[0].0, r.claims[0].1.offset), (C2P_EXP_Y, 4));
    }

    /// A stack opening splits into per-column claims; a wrong column value or
    /// a non-zero extension variable is refused.
    #[test]
    fn main_claims_split_stacks_and_refuse_a_bad_split() {
        use super::super::c2p_map::{ColSlot, Commitment, LayerMap};
        let col = |id, slot, log_size, offset| ColSlot { id, slot, log_size, offset };
        let empty = Commitment { slots: Vec::new(), cells: 0, log_n: 0 };
        let map = LayerMap {
            main: Commitment {
                slots: vec![
                    col(CommitId::CastStack(0), 0, 2, 0),
                    col(CommitId::CastStack(0), 1, 2, 4),
                    col(CommitId::CastStack(0), 2, 2, 8),
                    col(CommitId::Mr, 0, 1, 12),
                ],
                cells: 14,
                log_n: 4,
            },
            cast_y: empty.clone(),
            exp_y: empty,
        };
        let e = |x: u64| E::from_base(B::from(x));
        let (a, b, c) = (e(3), e(5), e(11));
        let (rx, rs) = (vec![e(7), e(9)], vec![e(2), e(6)]);
        let v = eq_bits(&rs, 0) * a + eq_bits(&rs, 1) * b + eq_bits(&rs, 2) * c;
        let ze = crate::fasr_next::cast_exact::zero_ext(4);
        let mut pt = [rx.clone(), rs.clone()].concat();
        pt.extend(std::iter::repeat_n(E::zero(), ze));
        let opens = vec![(CommitId::CastStack(0), pt.clone(), v), (CommitId::Y(1), vec![e(1)], e(1))];
        let out = main_claims(&map, &opens, &[vec![a, b, c]]).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!((out[1].0, out[1].1, &out[1].2, out[1].3), (4, 2, &rx, b));
        let bad = main_claims(&map, &opens, &[vec![a, b, c + E::one()]]).unwrap_err();
        assert!(bad.starts_with("c2p_stack_split"), "{bad}");
        let mut pz = pt.clone();
        *pz.last_mut().unwrap() = E::one();
        let opz = vec![(CommitId::CastStack(0), pz, v)];
        assert!(main_claims(&map, &opz, &[vec![a, b, c]]).is_err(), "a non-zero extension variable");
        assert!(main_claims(&map, &opens, &[]).is_err(), "missing values");
        assert!(main_claims(&map, &opens, &[vec![a, b, c], vec![a]]).is_err(), "extra values");
        assert_eq!(rpcsv_claim(&out[0]).is_some(), <E as ChallengeField>::DEGREE == 3, "RPCS-V claims are GF(p^3)");
    }

    /// Box tool, not a gate: the multi-layer tamper files of 1 proof (F-ML1
    /// to F-ML6). `D2M_ZKP` the proof, `D2M_OUT` a directory, `D2M_LAYERS`
    /// (default `0,7,15`), `D2M_SHAPES` the C2' shapes `o:log_n:log_m,..`
    /// (default the 1x128 test shapes). 1 line per file.
    #[test]
    #[ignore]
    fn d2m_tamper_tool() {
        let path = std::env::var("D2M_ZKP").expect("D2M_ZKP");
        let out = std::path::PathBuf::from(std::env::var("D2M_OUT").expect("D2M_OUT"));
        let f = std::fs::read(&path).expect("read the proof");
        let n = f.len();
        assert_eq!(&f[n - 8..], &super::super::MAGIC, "no section magic");
        let slen = u64::from_le_bytes(f[n - 16..n - 8].try_into().unwrap()) as usize;
        let s0 = n - 16 - slen;
        let (port, sec_b) = (&f[..s0], &f[s0..n - 16]);
        let v = decode_sections(sec_b).expect("decode the section");
        let nl = v.len();
        assert!(nl >= 2, "a multi-layer proof");
        assert_eq!(&full_sections_bytes(&v)[..], &f[s0..], "byte-exact re-encode");
        let mut starts = Vec::with_capacity(nl);
        let mut o = 4 + 8;
        for s in &v {
            starts.push(o + 4);
            let mut w = Vec::new();
            put_full(&mut w, s);
            o += 4 + w.len();
        }
        assert_eq!(o, slen);
        let layers: Vec<usize> = std::env::var("D2M_LAYERS")
            .unwrap_or_else(|_| "0,7,15".into())
            .split(',')
            .map(|x| x.trim().parse().expect("layer"))
            .filter(|&l| l < nl)
            .collect();
        let shapes: Vec<(u8, u32, u32)> = std::env::var("D2M_SHAPES")
            .unwrap_or_else(|_| "1:26:6,2:21:3,3:27:3".into())
            .split(',')
            .map(|x| {
                let p: Vec<u32> = x.split(':').map(|y| y.parse().expect("shape")).collect();
                (p[0] as u8, p[1], p[2])
            })
            .collect();
        std::fs::create_dir_all(&out).unwrap();
        let write = |name: &str, sec: &[u8]| {
            let p = out.join(format!("{name}.zkp"));
            let mut b = port.to_vec();
            b.extend_from_slice(sec);
            std::fs::write(&p, b).unwrap();
            p
        };
        let flip = |name: &str, l: usize, at: &str, rel: usize| {
            let mut b = f[s0..].to_vec();
            let o = starts[l] + rel;
            b[o] ^= 1;
            let p = write(name, &b);
            println!("D2M_TAMPER {name} layer={l} site={at} section_offset={o} file_offset={} file={}", s0 + o, p.display());
        };
        for &l in &layers {
            let m = section_map(&v[l]).expect("section map");
            let get = |k: &str| m.iter().find(|x| x.0 == k).map(|x| x.1).expect("map key");
            flip(&format!("fml1_l{l}"), l, "prologue0_root0", get("prologue0_root0"));
            flip(&format!("fml2_l{l}"), l, "cast0_round0", get("cast0_round0"));
            if v[l].c2p.is_some() {
                let c = c2p_offsets(&v[l], &shapes).expect("c2p offsets");
                let r = c.iter().find(|x| x.0 == "c2p_rowval_main").expect("rowval").1;
                flip(&format!("fml3_l{l}"), l, "c2p_rowval_main", r);
            }
            if v[l].c2p.is_none() && v[l].opens.len() > 1 {
                let mut w = decode_sections(sec_b).unwrap();
                w[l].opens.swap(0, 1);
                let p = write(&format!("fml3_l{l}"), &full_sections_bytes(&w));
                println!("D2M_TAMPER fml3_l{l} layer={l} Ligero openings 0 and 1 swapped file={}", p.display());
            }
            let rel: Vec<String> = m.iter().map(|(k, o)| format!("{k}={}", starts[l] + o)).collect();
            println!("D2M_MAP layer={l} (offsets from the section start): {}", rel.join(" "));
        }
        let re = |name: &str, w: Vec<FullSection>, what: &str| {
            let p = write(name, &full_sections_bytes(&w));
            println!("D2M_TAMPER {name} {what} file={}", p.display());
        };
        let swap = 7.min(nl - 1);
        let mut w = decode_sections(sec_b).unwrap();
        w.swap(0, swap);
        re("fml4_swap", w, &format!("put_full payloads of entries 0 and {swap} swapped, layer fields in order"));
        let mut w = decode_sections(sec_b).unwrap();
        w.pop();
        re("fml5_drop_last", w, &format!("last entry dropped ({} entries)", nl - 1));
        let raw = |name: &str, order: &[usize], what: &str| {
            let mut b = Vec::new();
            wire::put_u32(&mut b, FULL_VERSION_MULTI);
            wire::put_len(&mut b, order.len());
            for &i in order {
                wire::put_u32(&mut b, i as u32);
                put_full(&mut b, &v[i]);
            }
            let k = b.len() as u64;
            b.extend_from_slice(&k.to_le_bytes());
            b.extend_from_slice(&super::super::MAGIC);
            let p = write(name, &b);
            println!("D2M_TAMPER {name} {what} file={}", p.display());
        };
        let mut dup: Vec<usize> = (0..nl).collect();
        dup.insert(2, 1);
        raw("fml5_dup", &dup, "entry 1 duplicated with its layer field (L + 1 entries)");
        let mut sw: Vec<usize> = (0..nl).collect();
        sw.swap(0, 1);
        raw("fml5_order", &sw, "entries 0 and 1 swapped with their layer fields");
        if v[0].c2p.is_some() && nl > 8 {
            let mut w = decode_sections(sec_b).unwrap();
            w[7].c2p.as_mut().unwrap().opening = v[8].c2p.as_ref().unwrap().opening.clone();
            re("fml6_open8_in7", w, "C2' opening of layer 7 replaced by layer 8's");
        }
        if v[0].c2p.is_none() && nl > 8 {
            let mut w = decode_sections(sec_b).unwrap();
            let e8 = get_full(&mut Reader::new(&sec_b[starts[8]..])).expect("entry 8");
            w[7].opens = e8.opens;
            re("fml6_open8_in7", w, "Ligero openings of layer 7 replaced by layer 8's");
        }
        println!("D2M_TAMPER_DONE layers={nl}");
    }
}

#[cfg(test)]
mod section_version_table {
    use super::*;

    // Ruling 13:32:32Z: 3, 4 plain; 5, 6 with option (c); 7 multi; 8 is v4.
    #[test]
    fn section_first_u32_constants_are_the_distinct_table() {
        let v = [FULL_VERSION, FULL_VERSION_C2P, FULL_VERSION_H, FULL_VERSION_C2P_H, FULL_VERSION_MULTI, super::super::v4v::FORMAT_V4];
        assert_eq!(v, [3, 4, 5, 6, 7, 8]);
        let mut s = v.to_vec();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), v.len(), "first-u32 constants collide");
    }
}

#[cfg(all(test, feature = "field_k3"))]
mod fwd_tie_tests {
    use super::*;
    use crate::fasr_next::c2p_verify::v4::PeGeo;
    use crate::fasr_next::msc::{check_forms_in, OpeningKind};
    use crate::skel::v4v::bwd_graph::View;
    use crate::skel::v4v::bwd_layer::{bwd_col_slot, BwdCol, LAYER_FWD_DATA_NANO};

    fn nano() -> PeGeo {
        PeGeo::of_shape((1, 256, 8)).filter(|g| g.nano).unwrap()
    }

    /// 1 tie per wanted column of layer `l`, the copies on casts 0 and 8.
    fn ties(g: &PeGeo, l: u32) -> Vec<FwdTie> {
        let pt = |n: usize, s: u64| (0..n).map(|i| E::from(s + i as u64)).collect::<Vec<E>>();
        fwd_tie_want(g)
            .into_iter()
            .enumerate()
            .map(|(i, col)| {
                let n = bwd_col_slot(g, l, col).unwrap().log_size as usize;
                match col {
                    BwdCol::BwdN1Pre => FwdTie::Copy { cast: 0, col, point: pt(n, 7), wide_frac: 20 },
                    BwdCol::BwdNormedPre => FwdTie::Copy { cast: 8, col, point: pt(n, 9), wide_frac: 21 },
                    BwdCol::View(View::P(h)) => FwdTie::Exp { h, point: pt(n, 300 + i as u64), value: E::from(i as u64 + 5) },
                    _ => FwdTie::View { col, point: pt(n, 100 + i as u64), value: E::from(i as u64 + 1) },
                }
            })
            .collect()
    }

    fn d_rows(h: u32) -> Option<Vec<u64>> {
        (h < 4).then(|| (0..256u64).map(|q| 3 * q + u64::from(h) + 1).collect())
    }

    fn mle(t: &[E], z: &[E]) -> E {
        eq_le(z).iter().zip(t).fold(E::zero(), |a, (w, x)| a + *w * *x)
    }

    /// Author: Deepak Buddha. At Nano a chained layer ties 21 columns (15
    /// views, 2 copies, 4 exp ties), each once: the singles sit on their
    /// backward columns sorted by offset, each copy is `CastStack(i)[0] -
    /// 2^f col = 0` and each exp tie `sum_q eq(r_q, q) D(q) P_q(r_k) = exp(r)`
    /// in the layer opening's form. A missing, doubled or extra tie, a point
    /// of another length, no wide slot or one of another size, a wide frac
    /// above 62, and no `D` or one of another length are refused.
    #[test]
    fn a_layer_ties_each_wanted_column_once_in_the_layer_form() {
        use crate::skel::v4v::bwd_layer::fwd_tie_counts;
        use crate::tv::m1_bwd_section::{FWD_COPY_TIES, FWD_EXP_TIES_NANO, FWD_VIEW_TIES_NANO};
        let g = nano();
        let want = fwd_tie_want(&g);
        assert_eq!(want.len(), FWD_VIEW_TIES_NANO + FWD_COPY_TIES + FWD_EXP_TIES_NANO);
        assert_eq!(fwd_tie_counts(&g), (FWD_VIEW_TIES_NANO, FWD_COPY_TIES, FWD_EXP_TIES_NANO));
        assert_eq!(want.len() * 8, 168, "21 ties per layer, 8 layers");
        assert!(want.contains(&BwdCol::View(View::HOp)) && want.contains(&BwdCol::View(View::Oh(3))) && want.contains(&BwdCol::View(View::V(0))));
        assert!(want.contains(&BwdCol::View(View::X)) && want.contains(&BwdCol::View(View::Up)) && want.contains(&BwdCol::View(View::P(3))));
        let views = View::ALL_NANO.iter().filter(|v| !matches!(v, View::P(_))).count();
        assert_eq!(views, want.iter().filter(|c| matches!(c, BwdCol::View(v) if !matches!(v, View::P(_)))).count(), "every view column tied");
        let l = 3;
        let log = bwd_col_slot(&g, l, BwdCol::BwdN1Pre).unwrap().log_size;
        let wide = move |i: usize| matches!(i, 0 | 8).then(|| ((i as u64 + 1) << 16, log));
        let ts = ties(&g, l);
        let (singles, copies) = fwd_tie_claims_at(&g, l, &ts, wide, d_rows).unwrap();
        assert_eq!((singles.len(), copies.len()), (FWD_VIEW_TIES_NANO, FWD_COPY_TIES + FWD_EXP_TIES_NANO));
        for (t, c) in ts.iter().filter(|t| matches!(t, FwdTie::Exp { .. })).zip(&copies[FWD_COPY_TIES..]) {
            let FwdTie::Exp { h, point, value } = t else { unreachable!() };
            let b = bwd_col_slot(&g, l, t.col()).unwrap();
            assert_eq!((c.terms.len(), c.value), (256, *value));
            assert!(c.terms.iter().all(|x| x.log_size == 8 && x.offset >= b.offset && x.offset < b.offset + (1 << 16)));
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(c)).is_some());
            assert!(crate::skel::v4v::bwd::layer_gf(c).is_ok());
            // On a P with P D = exp the claim's functional is exp at the point.
            let d = d_rows(*h).unwrap();
            let p: Vec<E> = (0..1u64 << 16).map(|x| E::from(x * 7 + 11)).collect();
            let exp: Vec<E> = p.iter().enumerate().map(|(x, &v)| v * E::from(d[x >> 8])).collect();
            let got = c.terms.iter().fold(E::zero(), |a, x| {
                let lo = (x.offset - b.offset) as usize;
                a + x.coef * mle(&p[lo..lo + 256], &x.point)
            });
            assert_eq!(got, mle(&exp, point), "head {h}");
        }
        assert!(singles.windows(2).all(|w| w[0].0 < w[1].0) && singles.iter().all(|c| c.0 >= LAYER_FWD_DATA_NANO));
        for t in &ts {
            let b = bwd_col_slot(&g, l, t.col()).unwrap();
            if let FwdTie::View { point, value, .. } = t {
                assert!(singles.contains(&(b.offset, b.log_size, point.clone(), *value)), "{:?}", t.col());
            }
        }
        for (c, (cast, f)) in copies.iter().zip([(0u64, 20i64), (8, 21)]) {
            assert_eq!(c.value, E::zero());
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(c)).is_some());
            assert!(c.terms.iter().any(|x| x.offset == (cast + 1) << 16 && x.coef == E::one()));
            assert!(c.terms.iter().any(|x| x.offset >= LAYER_FWD_DATA_NANO && x.coef == -pow2::<E>(f)));
            assert!(crate::skel::v4v::bwd::layer_gf(c).is_ok());
        }
        assert_eq!(fwd_tie_of_req(2, &EvalClaim { point: vec![E::one()], value: E::one() }).unwrap().col(), BwdCol::View(View::Oh(2)));

        let refuse = |ts: &[FwdTie], w: &dyn Fn(usize) -> Option<(u64, u32)>| fwd_tie_claims_at(&g, l, ts, w, d_rows).is_err();
        let mut short = ts.clone();
        short.pop();
        let mut twice = ts.clone();
        twice[0] = ts[1].clone();
        let mut extra = ts.clone();
        extra.push(FwdTie::View { col: BwdCol::BwdGradAttn, point: vec![E::one(); 16], value: E::one() });
        let mut wide63 = ts.clone();
        if let FwdTie::Copy { wide_frac, .. } = wide63.iter_mut().find(|t| matches!(t, FwdTie::Copy { .. })).unwrap() {
            *wide_frac = 63;
        }
        let mut off = ts.clone();
        if let FwdTie::View { point, .. } = off.iter_mut().find(|t| matches!(t, FwdTie::View { .. })).unwrap() {
            point.pop();
        }
        for (name, bad) in [("short", &short), ("twice", &twice), ("extra", &extra), ("point", &off), ("wide frac 63", &wide63)] {
            assert!(refuse(bad, &wide), "{name}");
        }
        assert!(refuse(&ts, &|_| None), "no wide slot");
        assert!(refuse(&ts, &|i| Some(((i as u64 + 1) << 16, log + 1))), "wide of another size");
        assert!(refuse(&ts, &|_| Some((LAYER_FWD_DATA_NANO, log))), "wide among the backward columns");
        assert!(fwd_tie_claims_at(&g, l, &ts, wide, |_| None).is_err(), "no D");
        assert!(fwd_tie_claims_at(&g, l, &ts, wide, |h| d_rows(h).map(|mut d| { d.pop(); d })).is_err(), "D of another length");
        assert!(!refuse(&ts, &wide), "control");
    }

    /// Author: Deepak Buddha. An exp tie drops every 0 coefficient: a `D`
    /// zero on odd rows keeps 128 terms, all nonzero; a query point on the
    /// hypercube keeps 1 term and is refused (fewer than 2 nonzero).
    #[test]
    fn an_exp_tie_keeps_only_nonzero_terms() {
        let g = nano();
        let l = 2;
        let log = bwd_col_slot(&g, l, BwdCol::BwdN1Pre).unwrap().log_size;
        let wide = move |i: usize| matches!(i, 0 | 8).then(|| ((i as u64 + 1) << 16, log));
        let ts = ties(&g, l);
        let even = |h: u32| d_rows(h).map(|d| d.into_iter().enumerate().map(|(q, x)| if q % 2 == 1 { 0 } else { x }).collect());
        let (_, copies) = fwd_tie_claims_at(&g, l, &ts, wide, even).unwrap();
        for c in &copies[2..] {
            assert_eq!(c.terms.len(), 128);
            assert!(c.terms.iter().all(|t| t.coef != E::zero()));
        }
        let mut cube = ts.clone();
        if let FwdTie::Exp { point, .. } = cube.iter_mut().find(|t| matches!(t, FwdTie::Exp { .. })).unwrap() {
            for x in point[8..].iter_mut() {
                *x = E::one();
            }
        }
        let e = fwd_tie_claims_at(&g, l, &cube, wide, d_rows).unwrap_err();
        assert!(e.contains("1 nonzero terms"), "{e}");
    }
}
