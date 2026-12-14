//! Walking skeleton: the new-design arguments of `fasr_next` at real plug
//! points of the port, behind `ZKML_SKEL`, on the port's Ligero at k = 2.
//!
//! Glue only. The argument logic is `fasr_next` (verifier) and its harness
//! (prover, in `zkml-proto` under the `skel` feature). This module derives the
//! slice statement from public site data, seeds the slice chain from the port
//! transcript, absorbs the slice's phase-1 roots, routes every opening to the
//! port's Ligero verifier on the port transcript, binds the slice chain back
//! into the port transcript, and carries the skeleton section of the `.zkp`.
//!
//! Flag off: nothing here runs and no port byte moves. Profile `open` only.

pub mod b1p;
pub mod c2p_map;
pub mod defer;
pub mod full;
pub mod mask_slot;
pub mod msc_prove;
pub mod stack_wire;
pub mod tabexp_asset;
pub mod v4sites;
pub mod v4drv;
pub mod v4port;
pub mod v4v;

use std::io::{self, Read, Seek, SeekFrom};
use std::sync::{Mutex, OnceLock};

use crate::fasr_next::cast_exact::{
    verify_layer, CastBodyProof, CastClaim, CastInst, CommitId, IpProof, LayerProof, LayerStmt,
    Pcs, Root,
};
use crate::fasr_next::cast_table::code_tables_payload;
use crate::fasr_next::exp::{ExpBlockProof, ExpEpiProof, ExpHeadProof, ExpProof};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::fasr_next::ft::{FtBatchProof, FtLayer};
use crate::fasr_next::ft_stack::{StackLayer, StackProof};
use crate::fasr_next::range;
use crate::fasr_next::requant::pow2;
use crate::fasr_next::exp::ExpLayer;
use crate::fasr_next::field::B;
use crate::fasr_next::tags::{EXP_DENOM, GLOBAL_CODE_TABLES, GLOBAL_HFRACS, GLOBAL_ROOT_TRACE};
use crate::goldilocks::Ext as E;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::proof_wire::{get_e, get_es, put_e, put_es, ProofWire};
use crate::transcript::Transcript;
use zkml_verifier::fasr_next::{
    cast_kind, CastParams, CastQuantizer, GRID_PIERRE480, TIE_AWAY, TYPE_FP8, WMODE_COMMITTED,
    WMODE_VIRTUAL, ZERO_Z1,
};
use zkml_verifier::sound_inference::SoundInferenceStatement;
use zkml_verifier::wire::{self, Reader, WireError};

/// Retired knob: the layer design is a statement item now (`DESIGN_VAR`).
pub const SKEL_VAR: &str = "ZKML_SKEL";
/// The prover's statement knob of the layer design. The auditor's producer
/// takes `AUDIT_DESIGN_VAR` instead; the verifier reads the expectation.
pub const DESIGN_VAR: &str = "ZKML_STMT_DESIGN";
/// The auditor's knob of the layer design (`zkml_expect_from_model` only).
pub const AUDIT_DESIGN_VAR: &str = "ZKML_AUDIT_DESIGN";
/// Last 8 bytes of a `.zkp` that carries a skeleton section.
pub const MAGIC: [u8; 8] = *b"FASRSKL0";
pub const SECTION_VERSION: u32 = 2;
/// Site kind of an exp plug point (instance = head); cast sites use `cast_kind`.
pub const EXP_KIND: u8 = 0x40;
/// v0 replaces the exp of this head only.
pub const EXP_HEAD: usize = 0;
/// Site kind of a requant plug point (instance = head).
pub const REQ_KIND: u8 = 0x60;
/// v0 replaces the requant of this head only.
pub const REQ_HEAD: usize = 0;
/// Slice chain label (spec 2.2 init label).
pub const CHAIN_LABEL: &[u8] = b"fasr-skel/v0";

/// Which arguments the skeleton puts in place of the port's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stages {
    pub cast: bool,
    pub requant: bool,
    pub exp: bool,
    /// The full-layer path (`skel::full`); excludes the per-site stages.
    pub full: bool,
    /// With `full`: the phase-1 columns on C2' (1 main root at P2).
    pub c2p: bool,
    /// With `full` and `c2p`: the M1 backward of 1 training step (TV M1,
    /// DEV statement bytes 0xF4 and 0xF5 only; ruling D-S3).
    pub bwd: bool,
    /// With `full`, `c2p` and `bwd`: the Stage B.2 chained backward section
    /// (`TVBWDCH2`, design 0xB8; DEV statement bytes 0xF4 and 0xF5 only).
    pub chain: bool,
    /// With `chain`: declared weight fracs `9 + s_T` (design 0xB9, exact byte;
    /// DEV statement bytes 0xF4 and 0xF5 only).
    pub declared: bool,
}

/// Layer-design bit of [`Stages::bwd`]: zkml-verifier's `LD_BWD`, legal only
/// as `full,c2p,bwd` (0x38) at the DEV statement bytes 0xF4 and 0xF5.
pub const LD_BWD: u8 = zkml_verifier::statement_v13::LD_BWD;
/// Layer-design bit of [`Stages::chain`]: zkml-verifier's `LD_CHAIN`, legal
/// only as `full,c2p,bwd,chain` (0xB8) at the DEV statement bytes 0xF4 and 0xF5.
pub const LD_CHAIN: u8 = zkml_verifier::statement_v13::LD_CHAIN;
const _: () = {
    use zkml_verifier::statement_v13::{LD_C2P, LD_CAST, LD_EXP, LD_FULL, LD_REQUANT};
    assert!(LD_BWD == 0x20 && LD_BWD & (LD_CAST | LD_REQUANT | LD_EXP | LD_FULL | LD_C2P) == 0);
    assert!(LD_CHAIN == 0x80 && LD_CHAIN & (LD_CAST | LD_REQUANT | LD_EXP | LD_FULL | LD_C2P | LD_BWD) == 0);
};

impl Stages {
    pub fn any(&self) -> bool {
        self.cast || self.requant || self.exp || self.full
    }
}

/// Parse a layer-design value: empty or `0` is off, else a comma list.
pub fn parse(v: &str) -> Result<Stages, String> {
    let v = v.trim();
    let mut s = Stages::default();
    if v.is_empty() || v == "0" {
        return Ok(s);
    }
    for part in v.split(',') {
        match part.trim() {
            "cast" => s.cast = true,
            "requant" => s.requant = true,
            "exp" => s.exp = true,
            "full" => s.full = true,
            "c2p" => s.c2p = true,
            "bwd" => s.bwd = true,
            "chain" => s.chain = true,
            other => {
                return Err(format!(
                    "{DESIGN_VAR}={v:?}: unknown stage {other:?} (expected cast, requant, exp, full, c2p, bwd, chain)"
                ))
            }
        }
    }
    if s.full && (s.cast || s.requant || s.exp) {
        return Err(format!("{DESIGN_VAR}={v:?}: `full` takes no other stage"));
    }
    if s.c2p && !s.full {
        return Err(format!("{DESIGN_VAR}={v:?}: `c2p` needs `full`"));
    }
    if s.bwd && !(s.full && s.c2p) {
        return Err(format!("{DESIGN_VAR}={v:?}: `bwd` needs `full,c2p`"));
    }
    if s.chain && !(s.full && s.c2p && s.bwd) {
        return Err(format!("{DESIGN_VAR}={v:?}: `chain` needs `full,c2p,bwd`"));
    }
    Ok(s)
}

/// The statement items the new-design layer reads: its stages, the statement
/// version and, at version 3, the `SB13` bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Selected {
    stages: Stages,
    stmt_version: u8,
    sb13: Option<Vec<u8>>,
}

static SEL: OnceLock<Selected> = OnceLock::new();

impl Stages {
    /// The auditor-held record of these stages.
    pub fn design(&self) -> zkml_verifier::statement_v13::LayerDesign {
        use zkml_verifier::statement_v13::{LD_C2P, LD_CAST, LD_EXP, LD_FULL, LD_REQUANT};
        let b = |on: bool, bit: u8| if on { bit } else { 0 };
        zkml_verifier::statement_v13::LayerDesign(
            b(self.cast, LD_CAST)
                | b(self.requant, LD_REQUANT)
                | b(self.exp, LD_EXP)
                | b(self.full, LD_FULL)
                | b(self.c2p, LD_C2P)
                | b(self.bwd, LD_BWD)
                | b(self.chain, LD_CHAIN)
                | b(self.declared, zkml_verifier::fasr_next::LD_DECLARED_WEIGHT_FRACS),
        )
    }

    /// Inverse of [`Self::design`].
    pub fn from_design(d: zkml_verifier::statement_v13::LayerDesign) -> Stages {
        use zkml_verifier::statement_v13::{LD_C2P, LD_CAST, LD_EXP, LD_FULL, LD_REQUANT};
        // Bit 0 is the cast stage except in the exact bytes 0xB9 and 0xF9.
        let declared = zkml_verifier::fasr_next::is_declared_weight_fracs_design(d.0);
        Stages {
            cast: d.0 & LD_CAST != 0 && !declared,
            requant: d.0 & LD_REQUANT != 0,
            exp: d.0 & LD_EXP != 0,
            full: d.0 & LD_FULL != 0,
            c2p: d.0 & LD_C2P != 0,
            bwd: d.0 & LD_BWD != 0,
            chain: d.0 & LD_CHAIN != 0,
            declared,
        }
    }
}

/// **FIX THE LAYER DESIGN FROM THE STATEMENT**, once, before any stage is
/// read: the verifier from the auditor's expectation, the prover from its
/// statement knobs. A new-design layer needs statement version 3.
pub fn adopt(stages: Stages, stmt_version: u8, sb13: Option<Vec<u8>>) -> Result<(), String> {
    if stages.chain && !(stages.full && stages.c2p && stages.bwd) {
        return Err("layer design `chain` needs `full`, `c2p` and `bwd`".into());
    }
    if stages.declared && !stages.chain {
        return Err("declared weight fracs (0xB9) need `full`, `c2p`, `bwd` and `chain`".into());
    }
    if stages.cast && (stages.full || stages.declared) {
        return Err("the cast stage takes no `full` and no declared fracs".into());
    }
    if stages.bwd {
        if !(stages.full && stages.c2p) {
            return Err("layer design `bwd` needs `full` and `c2p`".into());
        }
        if !zkml_verifier::fasr_next::is_part_f(stmt_version) {
            return Err(format!("layer design `bwd` needs statement byte 0xF4 or 0xF5, not {stmt_version:#04x}"));
        }
    }
    stages.design().allowed_at(stmt_version).map_err(|e| e.to_string())?;
    if stages.c2p && <E as ChallengeField>::FIELD_ID != zkml_verifier::statement_v13::FIELD_GL3 {
        return Err("C2' runs only at GF(p^3) (spec 10.7): a field_k3 build".into());
    }
    let want = Selected { stages, stmt_version, sb13 };
    match SEL.set(want.clone()) {
        Ok(()) => Ok(()),
        Err(_) if SEL.get() == Some(&want) => Ok(()),
        Err(_) => Err("the layer design was read before the statement fixed it".into()),
    }
}

/// The layer design the prover's statement knobs ask for. The retired
/// `ZKML_SKEL` is refused, so an old command line cannot pick a design.
pub fn design_from_env() -> Result<Stages, String> {
    Ok(design_env_set()?.unwrap_or_default())
}

/// The prover's design knob if it is set and not empty (`None` otherwise).
pub fn design_env_set() -> Result<Option<Stages>, String> {
    if !matches!(std::env::var(SKEL_VAR).unwrap_or_default().trim(), "" | "0") {
        return Err(format!(
            "{SKEL_VAR} is retired: the layer design is a statement item; set {DESIGN_VAR} \
             (prover) and {AUDIT_DESIGN_VAR} (expectation tool), with ZKML_STMT_VERSION=3"
        ));
    }
    knob(DESIGN_VAR)
}

/// The auditor's design knob if it is set and not empty.
pub fn audit_design_env_set() -> Result<Option<Stages>, String> {
    knob(AUDIT_DESIGN_VAR)
}

fn knob(name: &str) -> Result<Option<Stages>, String> {
    let v = std::env::var(name).unwrap_or_default();
    if v.trim().is_empty() {
        return Ok(None);
    }
    let mut s = parse(&v).map_err(|e| e.replacen(DESIGN_VAR, name, 1))?;
    if s.bwd && crate::runtime::flag("ZKML_M1_CHAIN") {
        s.chain = true;
    }
    Ok(Some(s))
}

/// The design the auditor's producer writes: its own knob only. The
/// prover's knob in that environment is a configuration error.
pub fn audit_design_from_env() -> Result<Stages, String> {
    if design_env_set()?.is_some() {
        return Err(format!(
            "{DESIGN_VAR} is the prover's knob; the expectation tool takes {AUDIT_DESIGN_VAR}"
        ));
    }
    Ok(audit_design_env_set()?.unwrap_or_default())
}

/// The stages this process adopted; the port if nothing was adopted (and then
/// a later [`adopt`] of a new design fails closed).
pub fn stages() -> Stages {
    SEL.get_or_init(|| Selected { stmt_version: 2, ..Selected::default() }).stages
}

/// The statement version adopted with the design (2 if none).
pub fn stmt_version() -> u8 {
    SEL.get().map_or(2, |s| s.stmt_version)
}

/// Is option (c) at `mlp.h` in force: the full-layer path at statement
/// version 3 (spec 10.18; the statement derives it, never the proof)?
pub fn option_c_on() -> bool {
    stages().full && stmt_version() == zkml_verifier::fasr_next::STMT_V3
}

/// Is rule L6' at `mlp.h` in force: option (c) at version 3, form B1 at
/// version 4 (the declared `h` frac is the analytic one, spec 10.18 (c0)).
pub fn h_analytic_on() -> bool {
    option_c_on() || silu_swap_on()
}

/// Is the SiLU swap in force (spec 11.2): the full-layer path at statement
/// version 4. The gate cast takes the Hadamard's `silu` claim; the port runs
/// no SiLU lookup.
pub fn silu_swap_on() -> bool {
    stages().full && zkml_verifier::fasr_next::base_version(stmt_version()) == zkml_verifier::fasr_next::STMT_V4
}

/// The statement block bytes adopted with the design: `SB13` at version 3,
/// `SB14` at version 4.
pub fn sb13() -> Option<&'static [u8]> {
    SEL.get().and_then(|s| s.sb13.as_deref())
}

/// The `saturable` flag of a site (spec 1.6.5, v1.4.4 11.3 (a)): fp8 and
/// not an exhibit site below version 4; no site is saturable at version 4.
pub fn fp8_saturable(kind: u8, stmt_version: u8) -> bool {
    use zkml_verifier::fasr_next::cast_kind;
    let exhibit = kind == cast_kind::NORMED || kind == cast_kind::H;
    !exhibit && zkml_verifier::fasr_next::base_version(stmt_version) < zkml_verifier::statement_v14::STMT_V14
}

/// The fp8 cast quantizer of a new-design site at the adopted version:
/// OCP E4M3 with ties to even at 3 (spec 10.15), PIERRE480 away at 2.
pub fn fp8_quantizer(f: u32, saturable: bool) -> CastQuantizer {
    let v3 = zkml_verifier::fasr_next::base_version(stmt_version()) >= zkml_verifier::statement_v13::STMT_V13;
    CastQuantizer {
        ty: TYPE_FP8,
        grid: if v3 { zkml_verifier::fasr_next::GRID_OCP448 } else { GRID_PIERRE480 },
        tie: if v3 { zkml_verifier::fasr_next::TIE_EVEN } else { TIE_AWAY },
        zero: ZERO_Z1,
        f,
        saturable: saturable as u8,
    }
}

/// A new chain of the new-design side: spec 2.2 init at the adopted version,
/// then at version 3 the 1 `global/statement` frame (`SB13`, spec 10.1 S-V.3).
pub fn new_chain(label: &[u8], field_id: u32, pd: &[u8; 32]) -> Blake3Chain {
    use crate::fasr_next::params::spec_minor;
    let v = stmt_version();
    if zkml_verifier::fasr_next::base_version(v) < zkml_verifier::statement_v13::STMT_V13 {
        return Blake3Chain::new(label, POLICY, field_id, pd);
    }
    let mut c = Blake3Chain::new_versioned(spec_minor(v), label, POLICY, field_id, pd);
    let sb = sb13().expect("statement version 3 or 4 was adopted with its statement block");
    c.absorb(crate::fasr_next::tags::GLOBAL_STATEMENT, sb);
    c
}

/// Does the file at `path` end in a new-design section (its magic)?
pub fn has_section(path: &str) -> io::Result<bool> {
    let mut f = std::fs::File::open(path)?;
    let flen = f.metadata()?.len();
    if flen < 16 {
        return Ok(false);
    }
    let mut tail = [0u8; 8];
    f.seek(SeekFrom::Start(flen - 8))?;
    f.read_exact(&mut tail)?;
    Ok(tail == MAGIC)
}

pub fn any_on() -> bool {
    stages().any()
}

/// Version-3 committed-arm flags of the private bundle: at statement version 4 the new-design
/// sites (exact casts, form B1, TabExp, requant form H) replace them, so the private bundle
/// leaves them at 0 and the prover refuses them by name if set (spec 11.3, lead ruling 10 Nov).
/// Only `ZKML_HIDE` and the 11.4 (c2) arms (row scales, logit row) stay at version 4.
pub const V3_REVEAL_FLAGS: [&str; 11] = [
    "ZKML_COMMITTED_CAST",
    "ZKML_COMMITTED_MLP_H",
    "ZKML_COMMITTED_MLP_LOOKUP",
    "ZKML_COMMITTED_WIDE_EXP",
    "ZKML_COMMITTED_REQUANT",
    "ZKML_COMMITTED_BF16",
    "ZKML_CAST_FTREE",
    "ZKML_REQUANT_FTREE",
    "ZKML_WEXP_FTREE",
    "ZKML_WEXP_SHARED_ALPHA",
    "ZKML_WEXP_FUSED",
];

/// The statement version: the adopted one, else `ZKML_STMT_VERSION` (2 if unset).
pub fn version_hint() -> u8 {
    SEL.get().map_or_else(
        || std::env::var("ZKML_STMT_VERSION")
            .ok()
            .and_then(|v| match v.trim() {
                "dev" if zkml_verifier::fasr_next::DEV_BUILD => Some(zkml_verifier::fasr_next::STMT_DEV),
                "dev_c1b" if zkml_verifier::fasr_next::DEV_BUILD => Some(zkml_verifier::fasr_next::STMT_DEV_C1B),
                t => t.parse().ok(),
            })
            .unwrap_or(2),
        |s| s.stmt_version,
    )
}

/// The new-design layer runs under `open`, and under `private-weights` at
/// statement version 4 only (mode 7, spec 10.21); `version` is the statement's.
pub fn profile_ok_at(version: u8) -> Result<(), String> {
    use zkml_verifier::profile::{normalised, Profile};
    let p = crate::privacy_profile::active();
    if p == Profile::PrivateWeights && zkml_verifier::fasr_next::base_version(version) == zkml_verifier::fasr_next::STMT_V4 {
        for n in V3_REVEAL_FLAGS {
            if let Ok(v) = std::env::var(n) {
                if !normalised(&v).is_empty() {
                    return Err(format!(
                        "REFUSED: {n}={v} is a version-3 mechanism; statement version 4 uses form B1 and the exact casts (unset it)"
                    ));
                }
            }
        }
        if let Some(why) = guarded_override_refusal(&crate::privacy_profile::overrides()) {
            return Err(why);
        }
        return Ok(());
    }
    if p != Profile::Open {
        return Err(format!(
            "the new-design layer runs only under the `open` privacy profile (and `private-weights` \
             at statement version 4); this run is `{}` at version {version}",
            p.name()
        ));
    }
    match crate::privacy_profile::var("ZKML_HIDE") {
        Ok(v) if !v.trim().is_empty() => {
            Err(format!("the new-design layer refuses ZKML_HIDE={v:?}: v0 has no hiding pads"))
        }
        _ => Ok(()),
    }
}

/// Bundle flags whose explicit override would switch a hiding arm off under policy 0x07 at v4.
pub const PRIVATE_V4_GUARDED: [&str; 3] = ["ZKML_HIDE", "ZKML_COMMITTED_ROWSCALE", "ZKML_COMMITTED_LOGIT_ROW"];

/// The first line of [`crate::privacy_profile::overrides`] that names a guarded flag, refused by name.
fn guarded_override_refusal(lines: &[String]) -> Option<String> {
    let l = lines.iter().find(|l| PRIVATE_V4_GUARDED.contains(&l.split('=').next().unwrap_or("")))?;
    Some(format!("REFUSED: {l} at statement version 4 under private weights (unset it)"))
}

/// The new-design layer gate: [`profile_ok_at`] at the adopted statement version.
pub fn layer_profile_ok() -> Result<(), String> {
    profile_ok_at(stmt_version())
}

/// Open profile only, at every version: a path with no private-safe form refuses here.
pub fn open_profile_ok() -> Result<(), String> {
    let p = crate::privacy_profile::active();
    if p != zkml_verifier::profile::Profile::Open {
        return Err(format!(
            "the new-design layer runs only under the `open` privacy profile; this run is `{}`",
            p.name()
        ));
    }
    profile_ok_at(stmt_version())
}

/// Refuse a legacy (version-3 Ligero) seed path at version 4 under private weights.
pub fn refuse_legacy_seed(site: &str) {
    if private_v4() {
        panic!("REFUSED: persistent hide seed at statement version 4: {site} is a legacy seed path (ZKML_HIDE_SEEDS or Ligero os_rng pads); every pad comes from the per-attempt seed");
    }
}

/// Is this a private-weights run at statement version 4 (C2' mode 7)?
pub fn private_v4() -> bool {
    zkml_verifier::fasr_next::base_version(version_hint()) == zkml_verifier::fasr_next::STMT_V4
        && crate::privacy_profile::active() == zkml_verifier::profile::Profile::PrivateWeights
}

/// Hiding policy byte of the slice (spec 9.1): 0, open.
pub const POLICY: u8 = 0x00;

/// T1 `mode` of the layer's C2' commitments: open (unsalted) under [`POLICY`]
/// 0; a hiding opening (H1-K3, mode 3) only behind the RZK floor.
pub fn c2p_mode() -> u8 {
    use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_H1K3E, MODE_OPEN};
    if private_v4() {
        return MODE_H1K3E;
    }
    match POLICY {
        0 => MODE_OPEN,
        _ => MODE_H1,
    }
}

/// The slice statement of one cast site (spec 1.6.5 site rules). v0 takes
/// only sites with `w` committed, so the slice commits every lookup input
/// before its first challenge.
pub fn cast_stmt(kind: u8, instance: u16, n_vars: usize, f: u32) -> Option<LayerStmt> {
    let committed = kind == cast_kind::N1_WIDE || kind == cast_kind::NORMED;
    if !committed {
        return None;
    }
    let p = CastParams {
        kind,
        instance,
        q: fp8_quantizer(f, fp8_saturable(kind, stmt_version())),
        wide_frac: f,
        w_mode: if committed { WMODE_COMMITTED } else { WMODE_VIRTUAL },
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(stmt_version()) {
        return None;
    }
    Some(LayerStmt {
        layer: 0,
        rt: range::RT,
        policy: POLICY,
        casts: vec![CastInst::new(p)?],
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: stmt_version(),
    })
}

/// The slice chain of one site, seeded from the port transcript state.
pub fn site_chain(seed: &[u8; 32], kind: u8, instance: u16) -> Blake3Chain {
    let mut h = blake3::Hasher::new();
    h.update(b"fasr-skel/v0/site");
    h.update(seed);
    h.update(&[kind]);
    h.update(&instance.to_le_bytes());
    new_chain(CHAIN_LABEL, <E as ChallengeField>::FIELD_ID, h.finalize().as_bytes())
}

/// Phase-1 commitments in absorb order (the layer table of spec 1.3, layer
/// `st.layer`) and the place of the `exp/denom` frame: exp block stacks and
/// `smax`, requant stacks, cast stacks, code stacks by depth, `M_R`.
pub fn p2_layout(st: &LayerStmt) -> (Vec<(u32, CommitId)>, Option<usize>) {
    let (v, d, _) = p2_layout_x(st);
    (v, d)
}

/// [`p2_layout`] and the place of the `global/hfracs` frame.
fn p2_layout_x(st: &LayerStmt) -> (Vec<(u32, CommitId)>, Option<usize>, Option<usize>) {
    use crate::fasr_next::cast_exact::{commit_ids, Unit};
    // Spec 1.3 ids `l << 16 | pos`; u32::MAX (refused later) past 2^16.
    let ids: std::collections::HashMap<CommitId, u32> =
        commit_ids(st).unwrap_or_default().into_iter().collect();
    let id = |c: CommitId| ids.get(&c).copied().unwrap_or(u32::MAX);
    let mut v = Vec::new();
    let mut denom_at = None;
    let mut hf_at = None;
    let nh = st.exp.as_ref().map_or(0, |e| e.heads());
    for u in st.units() {
        if matches!(u, Unit::Cast(i) if st.casts[i].mlph.is_some()) {
            hf_at = Some(v.len());
        }
        match u {
            Unit::Exp(h) => {
                let nb = st.exp.as_ref().map_or(0, |e| e.blocks().len());
                for b in 0..nb {
                    v.push((id(CommitId::ExpBlock(h, b)), CommitId::ExpBlock(h, b)));
                }
                if h + 1 == nh {
                    v.push((id(CommitId::Smax), CommitId::Smax));
                    denom_at = Some(v.len());
                }
            }
            Unit::Cast(i) => {
                if st.casts[i].stack_slots(st.rt) > 0 {
                    v.push((id(CommitId::CastStack(i)), CommitId::CastStack(i)));
                }
                // Form B1: the 5 block columns, then the 3 limb columns (phase1).
                if st.casts[i].b1.is_some() {
                    v.push((id(CommitId::B1Blk(i)), CommitId::B1Blk(i)));
                    v.push((id(CommitId::B1Lmb(i)), CommitId::B1Lmb(i)));
                }
            }
            Unit::Req(h) => {
                denom_at.get_or_insert(v.len());
                v.push((id(CommitId::Req(h)), CommitId::Req(h)));
            }
        }
    }
    for d in st.cast_depths() {
        v.push((id(CommitId::Code(d)), CommitId::Code(d)));
    }
    v.push((id(CommitId::Mr), CommitId::Mr));
    (v, denom_at, hf_at)
}

pub fn p2_ids(st: &LayerStmt) -> Vec<(u32, CommitId)> {
    p2_layout(st).0
}

/// The `exp/denom` payload: `u16 layer`, then every `D_b[r]` (exp heads) or
/// every requant `D` (no exp), u64 LE.
pub fn denom_payload(st: &LayerStmt) -> Vec<u8> {
    let mut b = st.layer.to_le_bytes().to_vec();
    match &st.exp {
        Some(ex) => ex.d.iter().flatten().flatten().for_each(|d| b.extend_from_slice(&d.to_le_bytes())),
        None => st
            .reqs
            .iter()
            .flat_map(|r| r.d.iter())
            .for_each(|d| b.extend_from_slice(&d.to_le_bytes())),
    }
    b
}

/// The `global/hfracs` frame of the layer's option (c) instance, if any.
pub fn hfracs_payload(st: &LayerStmt) -> Option<Vec<u8>> {
    st.casts.iter().find_map(|c| c.mlph.as_ref()).map(|m| m.payload(st.layer))
}

/// The place of the `global/hfracs` frame in the phase-1 root order: right
/// before the root of the option (c) cast stack (spec 1.3 row 11), or at the
/// end of the stacks of its unit if that stack is empty.
pub fn hfracs_at(st: &LayerStmt) -> Option<usize> {
    p2_layout_x(st).2
}

/// R-201, verifier side: the refusal name of a zero Smax placeholder root in a
/// proof (a C2' main root, or the Smax root of the per-stack design).
pub const NAME_ZERO_SMAX_ROOT: &str = "zero Smax placeholder root in a proof";

/// R-201 as a refusal with no panic: `Err` by [`NAME_ZERO_SMAX_ROOT`] when `st`
/// has an Smax column and its per-stack root in `roots` is 32 zero bytes.
pub fn zero_smax_root_refusal(st: &LayerStmt, roots: &[(u32, Root)]) -> Result<(), String> {
    let Some(sid) = p2_ids(st).into_iter().find(|x| x.1 == CommitId::Smax).map(|x| x.0) else { return Ok(()) };
    if roots.iter().any(|(id, r)| *id == sid && *r == [0u8; 32]) {
        return Err(format!("{NAME_ZERO_SMAX_ROOT}: per-stack root id {sid:#x}"));
    }
    Ok(())
}

/// [`zero_smax_root_refusal`] under C2': the Smax column sits inside the main
/// commitment, so a zero main root of a layer with Smax is the placeholder.
pub fn zero_c2p_main_root_refusal(st: &LayerStmt, root: &Root) -> Result<(), String> {
    if *root == [0u8; 32] && p2_ids(st).iter().any(|x| x.1 == CommitId::Smax) {
        return Err(format!("{NAME_ZERO_SMAX_ROOT}: C2' main root of layer {}", st.layer));
    }
    Ok(())
}

/// R-201, prover side: the zero Smax root of a device-held column is a
/// placeholder and must not be absorbed. A verifier refuses by name first
/// ([`zero_smax_root_refusal`]), so this assert is not reached from proof bytes.
pub fn refuse_zero_smax_root(st: &LayerStmt, roots: &[(u32, Root)]) {
    assert!(
        zero_smax_root_refusal(st, roots).is_ok(),
        "Smax: a zero placeholder root must never reach the transcript or the proof"
    );
}

/// R-201, prover side, under C2' ([`zero_c2p_main_root_refusal`]).
pub fn refuse_zero_c2p_main_root(st: &LayerStmt, root: &Root) {
    assert!(
        zero_c2p_main_root_refusal(st, root).is_ok(),
        "Smax: a zero placeholder root must never reach the transcript or the proof"
    );
}

/// P2 of the slice: every phase-1 root with `exp/denom` and `global/hfracs`
/// at their places, then `global/code_tables`.
pub fn absorb_p2<F: FsChain>(st: &LayerStmt, roots: &[(u32, Root)], ch: &mut F) {
    refuse_zero_smax_root(st, roots);
    let (_, denom_at) = p2_layout(st);
    let (hf, hf_at) = (hfracs_payload(st), hfracs_at(st));
    for (k, (id, r)) in roots.iter().enumerate() {
        if denom_at == Some(k) {
            ch.absorb(EXP_DENOM, &denom_payload(st));
        }
        if let (Some(b), true) = (&hf, hf_at == Some(k)) {
            ch.absorb(GLOBAL_HFRACS, b);
        }
        let mut b = id.to_le_bytes().to_vec();
        b.extend_from_slice(r);
        ch.absorb(GLOBAL_ROOT_TRACE, &b);
    }
    if denom_at == Some(roots.len()) {
        ch.absorb(EXP_DENOM, &denom_payload(st));
    }
    if let (Some(b), true) = (&hf, hf_at == Some(roots.len())) {
        ch.absorb(GLOBAL_HFRACS, b);
    }
    ch.absorb(GLOBAL_CODE_TABLES, &code_tables_payload(&st.code_tables()));
}

/// C2' P2 of the full layer (layer 0 at the adopted version): 1 frame `(id, root, log_n, log_m)` of the main
/// commitment, `exp/denom` where the layout has it, `global/hfracs` with an
/// option (c) instance, `global/code_tables`.
pub fn absorb_p2_c2p<F: FsChain>(st: &LayerStmt, id: u32, root: &Root, log_n: u32, log_m: u32, ch: &mut F) {
    absorb_p2_c2p_at(stmt_version(), 0, st, id, root, log_n, log_m, ch);
}

/// [`absorb_p2_c2p`] for layer `layer` of a multi-layer proof: the id is
/// `id | (layer << 8)` (spec 2.5), the same at versions 3 and 4; `layer >= 256`
/// panics (refused by name before the first challenge by the version-4 screen).
#[allow(clippy::too_many_arguments)]
pub fn absorb_p2_c2p_at<F: FsChain>(
    _version: u8,
    layer: u32,
    st: &LayerStmt,
    id: u32,
    root: &Root,
    log_n: u32,
    log_m: u32,
    ch: &mut F,
) {
    // R-201: a zero main root is the Smax placeholder; refuse before hashing.
    refuse_zero_c2p_main_root(st, root);
    let b = zkml_verifier::statement_v14::c2p_main_frame(id, layer, root, log_n, log_m)
        .unwrap_or_else(|r| panic!("{}", r.line()));
    ch.absorb(GLOBAL_ROOT_TRACE, &b);
    if p2_layout(st).1.is_some() {
        ch.absorb(EXP_DENOM, &denom_payload(st));
    }
    if let Some(b) = hfracs_payload(st) {
        ch.absorb(GLOBAL_HFRACS, &b);
    }
    ch.absorb(GLOBAL_CODE_TABLES, &code_tables_payload(&st.code_tables()));
}

// ---- exp (spec 1.8): the slice statement from public data

/// The port's exp config in D1's spelling (the same 4 fields, 9.2 row 9).
pub fn exp_cfg(c: &crate::wide_exp::WideExpConfig) -> crate::cast_exact_ref::exp::ExpCfg {
    crate::cast_exact_ref::exp::ExpCfg {
        digit_bits: c.digit_bits,
        num_digits: c.num_digits,
        frac_bits: c.frac_bits,
        out_frac_bits: c.out_frac_bits,
    }
}

/// `TabExp` of a config (public; built once per process and config).
pub fn tab_exp(
    c: crate::cast_exact_ref::exp::ExpCfg,
) -> Option<std::sync::Arc<crate::cast_exact_ref::exp::TabExp>> {
    use crate::cast_exact_ref::exp::{ExpTables, TabExp};
    type Cache = Mutex<Vec<std::sync::Arc<TabExp>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.iter().find(|t| t.cfg == c) {
        return Some(t.clone());
    }
    let t = match tabexp_asset::load(c) {
        Some(tabexp_asset::Load::Ok(t)) => t,
        Some(tabexp_asset::Load::Refused(_)) => return None,
        other => {
            if let Some(tabexp_asset::Load::Absent(why)) = other {
                eprintln!("[ASSET] not read ({why}): TabExp is built in process");
            }
            TabExp::build(&ExpTables::build(c).ok()?).ok()?
        }
    };
    let t = std::sync::Arc::new(t);
    g.push(t.clone());
    Some(t)
}

/// The base-element mirror of a table of canonical words, and its small canonical words (`min(word, 2^32 - 1)`:
/// a word at or above `2^Y_BITS` is refused later by the small-word check). Entry `i` of each is a function of
/// `src[i]` only, so the pooled form (`current_num_threads() > 1`) gives the same bytes as the plain one.
fn tab_exp_mirror(src: &[u64]) -> (std::sync::Arc<[B]>, std::sync::Arc<[u32]>) {
    use crate::goldilocks::from_canon;
    // `canon(from_canon(v))` is `v` for `v < p` (1 Montgomery product in, none out).
    let word = |v: u64| -> u32 {
        let w = if v < crate::fasr_next::field::P { v } else { crate::fasr_next::field::canon(from_canon(v)) };
        w.min(u64::from(u32::MAX)) as u32
    };
    // A word below 2^32 (every table word seen so far) skips the Montgomery product: `from_canon_u32` is equal.
    let mont = |v: u64| -> B {
        match u32::try_from(v) {
            Ok(u) => crate::goldilocks::from_canon_u32(u),
            Err(_) => from_canon(v),
        }
    };
    if rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let b: Vec<B> = src.par_iter().map(|&v| mont(v)).collect();
        let w: Vec<u32> = src.par_iter().map(|&v| word(v)).collect();
        (b.into(), w.into())
    } else {
        (src.iter().map(|&v| mont(v)).collect(), src.iter().map(|&v| word(v)).collect())
    }
}

/// `TabExp` as base elements: 1 shared copy per config (layers hold a clone).
pub fn tab_exp_b(c: crate::cast_exact_ref::exp::ExpCfg) -> Option<std::sync::Arc<[B]>> {
    type Cache = Mutex<Vec<(crate::cast_exact_ref::exp::ExpCfg, std::sync::Arc<[B]>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let tab = tab_exp(c)?;
    let mut g = CACHE.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, t)) = g.iter().find(|(k, _)| *k == c) {
        return Some(t.clone());
    }
    let (t, words) = tab_exp_mirror(&tab.t);
    crate::fasr_next::field::register_small_words(&t, words);
    g.push((c, t.clone()));
    Some(t)
}

/// The 1-head exp slice of head `h`; `d` is `D_b[r]` per block of the port's
/// causal cover, `max_d` the port's `denominator_ceiling`.
pub fn exp_stmt(
    ns: usize,
    nd: usize,
    cfg: &crate::wide_exp::WideExpConfig,
    max_d: u64,
    d: Vec<Vec<u64>>,
) -> Option<LayerStmt> {
    let c = exp_cfg(cfg);
    let tab = tab_exp(c)?;
    let sh = crate::cast_exact_ref::exp::ExpShape::new(c, nd, tab.lb).ok()?;
    let blocks = crate::resident::attn::sound::causal_blocks(ns, nd);
    let ex = ExpLayer {
        log_s: ns,
        depth: blocks.len().checked_sub(1)?,
        lb: sh.lb,
        hb: sh.hb,
        span: sh.span,
        frac: cfg.frac_bits,
        max_d,
        tab: tab_exp_b(c)?,
        d: vec![d],
    };
    if ex.blocks() != blocks {
        return None;
    }
    Some(LayerStmt {
        layer: 0,
        rt: range::RT,
        policy: POLICY,
        casts: Vec::new(),
        reqs: Vec::new(),
        exp: Some(ex),
        c2p: false,
        version: stmt_version(),
    })
}

// ---- requant (spec 1.7): the slice statement from public data

/// The 1-head requant slice: `n = ns + nc` (row bits high), `D` per row,
/// `order` `REQ_ORDER_AVN` or `REQ_ORDER_NONE`. The slice's head index is 0;
/// the port head goes into the chain seed.
pub fn req_stmt(
    out_frac: u32,
    num_frac: u32,
    ns: usize,
    nc: usize,
    order: u8,
    d: Vec<u64>,
) -> Option<LayerStmt> {
    use zkml_verifier::fasr_next::{ReqParams, REQ_DMB, REQ_FORM_H, REQ_QB};
    let p = ReqParams {
        head: 0,
        out_frac,
        num_frac,
        dmb: REQ_DMB,
        qb: REQ_QB,
        n_vars: u32::try_from(ns + nc).ok()?,
        order,
        form: REQ_FORM_H,
    };
    let ri = crate::fasr_next::requant::ReqInst { p, row_vars: u32::try_from(ns).ok()?, d };
    Some(LayerStmt {
        layer: 0,
        rt: range::RT,
        policy: POLICY,
        casts: Vec::new(),
        reqs: vec![ri],
        exp: None,
        c2p: false,
        version: stmt_version(),
    })
}

/// Bind the published `D_b` of an exp site in the port transcript before the
/// port's requant uses them.
pub fn absorb_exp_denoms(t: &mut Transcript, h: usize, d: &[Vec<u64>]) {
    t.absorb_bytes(b"fasr-skel/v0/denom");
    t.absorb_bytes(&(h as u64).to_le_bytes());
    for blk in d {
        t.absorb_bytes(&(blk.len() as u64).to_le_bytes());
        t.absorb_u64s(blk);
    }
}

/// The open-frame tag of `(layer, id)`, injective over the production range.
pub fn commit_tag(layer: u16, id: CommitId) -> u64 {
    // `layer << 48 | kind << 40 | payload`; injective while each field fits.
    let small = |x: usize| -> u64 {
        assert!(x < 1 << 20, "skel open tag: field {x} out of range");
        x as u64
    };
    let (kind, payload) = match id {
        CommitId::CastStack(i) => (1u64, small(i)),
        CommitId::Code(d) => (2, small(d)),
        CommitId::Req(h) => (3, small(h)),
        CommitId::Smax => (4, 0),
        CommitId::Mr => (5, 0),
        CommitId::Y(ty) => (6, ty as u64),
        CommitId::YLo => (7, 0),
        CommitId::YHi => (8, 0),
        CommitId::ExpBlock(h, b) => (9, small(h) << 20 | small(b)),
        CommitId::B1Blk(i) => (10, small(i)),
        CommitId::B1Lmb(i) => (11, small(i)),
        CommitId::BwdGradAttn
        | CommitId::BwdSilu
        | CommitId::BwdDsiluPrime
        | CommitId::BwdDsiluIdx
        | CommitId::BwdDsiluMult
        | CommitId::BwdNormedPre
        | CommitId::BwdN1Pre
        | CommitId::BwdGradX0
        | CommitId::BwdGradOut
        | CommitId::BwdView(_)
        | CommitId::BwdDsm(_) => (12, small(id.bwd_index().unwrap_or(1 << 20))),
    };
    (layer as u64) << 48 | kind << 40 | payload
}

/// Bind one opening's layer, id, point and value in the port transcript
/// before the Ligero opening draws its queries.
pub fn absorb_open_frame(t: &mut Transcript, layer: u16, id: CommitId, point: &[E], value: E) {
    t.absorb_bytes(b"fasr-skel/v1/open");
    t.absorb_bytes(&commit_tag(layer, id).to_le_bytes());
    t.absorb_bytes(&(point.len() as u64).to_le_bytes());
    t.absorb_ext_slice(point);
    t.absorb_ext_slice(&[value]);
}

/// Bind the slice chain's end state in the port transcript.
pub fn absorb_chain_end(t: &mut Transcript, ch: &Blake3Chain) {
    t.absorb_bytes(b"fasr-skel/v0/chain");
    t.absorb_bytes(&ch.digest());
}

/// Every root a slice opens: phase 1 by id, then the `Y` stacks.
pub fn bridge_roots(
    st: &LayerStmt,
    p1: &[(u32, Root)],
    pr: &LayerProof<E>,
) -> Option<Vec<(CommitId, Root)>> {
    bridge_roots_with(st, p1, pr, false)
}

/// [`bridge_roots`]; with `c2p` the phase-1 stacks are in the C2' main
/// commitment, so only the `Y` roots are listed (and `p1` must be empty).
pub fn bridge_roots_with(
    st: &LayerStmt,
    p1: &[(u32, Root)],
    pr: &LayerProof<E>,
    c2p: bool,
) -> Option<Vec<(CommitId, Root)>> {
    let mut v: Vec<(CommitId, Root)> = Vec::new();
    if c2p {
        if !p1.is_empty() {
            return None;
        }
    } else {
        let ids = p2_ids(st);
        if ids.len() != p1.len() || ids.iter().zip(p1).any(|(a, b)| a.0 != b.0) {
            return None;
        }
        v = ids.iter().zip(p1).map(|(a, b)| (a.1, b.1)).collect();
    }
    for (ty, r) in st.families().into_iter().zip(&pr.y_roots) {
        v.push((CommitId::Y(ty), *r));
    }
    if let Some(ex) = &pr.exp {
        v.push((CommitId::YLo, ex.epi.y_lo_root));
        v.push((CommitId::YHi, ex.epi.y_hi_root));
    }
    Some(v)
}

/// D2 openings, checked by the port's Ligero verifier on the port transcript.
pub struct VerifyBridge<'a> {
    pub pcs: &'a LigeroPcs,
    pub t: &'a mut Transcript,
    pub roots: Vec<(CommitId, Root)>,
    pub opens: std::slice::Iter<'a, LigeroProofExt>,
    nv: Vec<(CommitId, usize)>,
}

impl<'a> VerifyBridge<'a> {
    pub fn new(
        pcs: &'a LigeroPcs,
        t: &'a mut Transcript,
        roots: Vec<(CommitId, Root)>,
        opens: &'a [LigeroProofExt],
    ) -> Self {
        VerifyBridge { pcs, t, roots, opens: opens.iter(), nv: Vec::new() }
    }
}

/// One commitment keeps one arity over all its openings.
pub fn same_arity(seen: &mut Vec<(CommitId, usize)>, id: CommitId, n: usize) -> bool {
    match seen.iter().find(|x| x.0 == id) {
        Some(&(_, m)) => m == n,
        None => {
            seen.push((id, n));
            true
        }
    }
}

impl Pcs<E> for VerifyBridge<'_> {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[E], value: E) -> bool {
        if hiding || !same_arity(&mut self.nv, id, point.len()) {
            return false;
        }
        let Some(root) = self.roots.iter().find(|r| r.0 == id).map(|r| r.1) else {
            return false;
        };
        let Some(pf) = self.opens.next() else {
            return false;
        };
        absorb_open_frame(self.t, 0, id, point, value);
        let c = LigeroCommitment::open(root);
        self.pcs.verify_ext(&c, point, value, pf, point.len(), self.t)
    }
}

/// One plug point's skeleton proof.
pub struct SiteProof {
    pub kind: u8,
    pub instance: u16,
    /// Phase-1 roots in P2 order.
    pub roots: Vec<(u32, Root)>,
    pub proof: LayerProof<E>,
    /// Ligero openings in the verifier's opening order.
    pub opens: Vec<LigeroProofExt>,
    /// Exp sites: the published `D_b[r]` per block (empty for a cast site).
    pub denoms: Vec<Vec<u64>>,
}

#[cfg(test)]
thread_local! {
    /// Test builds: the last refusal text of a site verifier on this thread.
    static SITE_LAST: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn site_note(m: &str) {
    SITE_LAST.with(|c| *c.borrow_mut() = Some(m.to_string()));
}

/// Test builds: take the last site refusal text of this thread.
#[cfg(test)]
pub(crate) fn take_last_site_refusal() -> Option<String> {
    SITE_LAST.with(|c| c.borrow_mut().take())
}

/// Verify a cast plug point; returns the port's wide claim. The port's field
/// vectors hold real values (`x = X 2^-f` for the integer `X` at frac `f`), so
/// the fp8 claim is `y` as is and the slice's `w~` (integers) is scaled by
/// `2^-f` on the way out.
pub fn verify_cast_site(
    pcs: &LigeroPcs,
    kind: u8,
    instance: u16,
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    f: u32,
    t: &mut Transcript,
) -> Option<EvalClaim<E>> {
    let why = |m: &str| {
        #[cfg(test)]
        site_note(m);
        eprintln!("[SKEL] cast site {kind:#x}/{instance} refused: {m}");
    };
    if let Err(e) = layer_profile_ok() {
        why(&e);
        return None;
    }
    let Some(site) = take_site(kind, instance) else {
        why("no site proof queued for this plug point");
        return None;
    };
    let Some(st) = cast_stmt(kind, instance, n_vars, f) else {
        why(&format!("no slice statement at n {n_vars}, f {f}"));
        return None;
    };
    if out_claim.point.len() != n_vars {
        why("claim arity");
        return None;
    }
    let Some(roots) = bridge_roots(&st, &site.roots, &site.proof) else {
        why("phase-1 ids");
        return None;
    };
    // R-201: a zero Smax root in a proof is refused by name before P2 absorbs it.
    if let Err(e) = zero_smax_root_refusal(&st, &site.roots) {
        why(&e);
        return None;
    }
    let mut ch = site_chain(&t.digest(), kind, instance);
    absorb_p2(&st, &site.roots, &mut ch);
    let claim = CastClaim { r_out: out_claim.point.clone(), y: out_claim.value };
    let mut br = VerifyBridge::new(pcs, t, roots, &site.opens);
    clear_refusal();
    let Some(out) = verify_layer(&st, &[claim], &[], &[], &site.proof, &mut ch, &mut br) else {
        why(&format!("the slice verifier refused{}", refused_at()));
        return None;
    };
    if br.opens.next().is_some() {
        why("unused openings");
        return None;
    }
    absorb_chain_end(t, &ch);
    let c = out.casts.into_iter().next()?;
    Some(EvalClaim { point: c.point, value: c.value * pow2::<E>(-(f as i64)) })
}

/// The slice check that refused (builds with test-support only, e.g. the
/// prover's in-process check); empty in the production verifier.
fn refused_at() -> String {
    #[cfg(feature = "test-support")]
    return format!(" at {:?}", crate::fasr_next::site::last_reject());
    #[cfg(not(feature = "test-support"))]
    String::new()
}

fn clear_refusal() {
    #[cfg(feature = "test-support")]
    crate::fasr_next::site::clear_reject();
}

/// The published `D_b` of the next queued exp site, which must be head `h`
/// (not consumed). The head's requant site may sit before it in the queue.
pub fn peek_exp_denoms(h: usize) -> Option<Vec<Vec<u64>>> {
    let g = SITES.lock().unwrap_or_else(|e| e.into_inner());
    match g.iter().find(|s| s.kind == EXP_KIND) {
        Some(s) if s.instance as usize == h => Some(s.denoms.clone()),
        _ => None,
    }
}

/// Verify the exp plug point of head `h`: the dense claim `exp_claim` on the
/// head's exp matrix (integers, `(col bits, row bits)`) in, the per-block
/// score claims out, in the port's block-claim convention (the caller lifts
/// with `block_point`, subtracts the causal mask and scales by `c_inv`).
#[allow(clippy::too_many_arguments)]
pub fn verify_exp_site(
    pcs: &LigeroPcs,
    h: usize,
    ns: usize,
    nd: usize,
    cfg: &crate::wide_exp::WideExpConfig,
    max_d: u64,
    exp_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Option<Vec<EvalClaim<E>>> {
    let why = |m: &str| {
        #[cfg(test)]
        site_note(m);
        eprintln!("[SKEL] exp site head {h} refused: {m}");
    };
    if let Err(e) = layer_profile_ok() {
        why(&e);
        return None;
    }
    let Some(site) = take_site(EXP_KIND, u16::try_from(h).ok()?) else {
        why("no site proof queued for this plug point");
        return None;
    };
    let Some(st) = exp_stmt(ns, nd, cfg, max_d, site.denoms.clone()) else {
        why("no slice statement");
        return None;
    };
    if exp_claim.point.len() != 2 * ns {
        why("claim arity");
        return None;
    }
    let Some(roots) = bridge_roots(&st, &site.roots, &site.proof) else {
        why("phase-1 ids");
        return None;
    };
    // R-201: a zero Smax root in a proof is refused by name before P2 absorbs it.
    if let Err(e) = zero_smax_root_refusal(&st, &site.roots) {
        why(&e);
        return None;
    }
    let mut ch = site_chain(&t.digest(), EXP_KIND, h as u16);
    absorb_p2(&st, &site.roots, &mut ch);
    let claim = CastClaim { r_out: exp_claim.point.clone(), y: exp_claim.value };
    let mut br = VerifyBridge::new(pcs, t, roots, &site.opens);
    clear_refusal();
    let Some(out) = verify_layer(&st, &[], &[], &[claim], &site.proof, &mut ch, &mut br) else {
        why(&format!("the slice verifier refused{}", refused_at()));
        return None;
    };
    if br.opens.next().is_some() {
        why("unused openings");
        return None;
    }
    absorb_chain_end(t, &ch);
    Some(out.scores)
}

/// Verify the requant plug point of head `h`: the claim on the output `q`
/// (real values) in, the claim on the numerator (real values at `num_frac`)
/// out. Needs a slice verifier that admits a requant-only slice.
#[allow(clippy::too_many_arguments)]
pub fn verify_req_site(
    pcs: &LigeroPcs,
    h: usize,
    out_frac: u32,
    num_frac: u32,
    ns: usize,
    nc: usize,
    order: u8,
    d_int: &[u128],
    claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Option<EvalClaim<E>> {
    let why = |m: &str| {
        #[cfg(test)]
        site_note(m);
        eprintln!("[SKEL] requant site head {h} refused: {m}");
    };
    if let Err(e) = layer_profile_ok() {
        why(&e);
        return None;
    }
    let Some(site) = take_site(REQ_KIND, u16::try_from(h).ok()?) else {
        why("no site proof queued for this plug point");
        return None;
    };
    let d: Vec<u64> = d_int.iter().map(|&x| u64::try_from(x).ok()).collect::<Option<_>>()?;
    let Some(st) = req_stmt(out_frac, num_frac, ns, nc, order, d) else {
        why("no slice statement");
        return None;
    };
    if claim.point.len() != ns + nc {
        why("claim arity");
        return None;
    }
    let Some(roots) = bridge_roots(&st, &site.roots, &site.proof) else {
        why("phase-1 ids");
        return None;
    };
    // R-201: a zero Smax root in a proof is refused by name before P2 absorbs it.
    if let Err(e) = zero_smax_root_refusal(&st, &site.roots) {
        why(&e);
        return None;
    }
    let mut ch = site_chain(&t.digest(), REQ_KIND, h as u16);
    absorb_p2(&st, &site.roots, &mut ch);
    let rc = CastClaim { r_out: claim.point.clone(), y: claim.value };
    let mut br = VerifyBridge::new(pcs, t, roots, &site.opens);
    clear_refusal();
    let Some(out) = verify_layer(&st, &[], &[rc], &[], &site.proof, &mut ch, &mut br) else {
        why(&format!("the slice verifier refused{}", refused_at()));
        return None;
    };
    if br.opens.next().is_some() {
        why("unused openings");
        return None;
    }
    absorb_chain_end(t, &ch);
    let c = out.reqs.into_iter().next()?;
    Some(EvalClaim { point: c.point, value: c.value * pow2::<E>(-(num_frac as i64)) })
}

// ---- the verifier's site queue (filled from the file, drained by sites)

static SITES: Mutex<Vec<SiteProof>> = Mutex::new(Vec::new());

pub fn install_sites(v: Vec<SiteProof>) {
    *SITES.lock().unwrap_or_else(|e| e.into_inner()) = v;
}

/// The next site proof, if it is for `(kind, instance)`.
pub fn take_site(kind: u8, instance: u16) -> Option<SiteProof> {
    let mut g = SITES.lock().unwrap_or_else(|e| e.into_inner());
    match g.first() {
        Some(s) if s.kind == kind && s.instance == instance => Some(g.remove(0)),
        _ => None,
    }
}

/// True when every installed site proof was consumed (and, under `full`,
/// the layer finished with every deferred opening verified).
pub fn sites_drained() -> bool {
    SITES.lock().unwrap_or_else(|e| e.into_inner()).is_empty() && (!stages().full || full::full_done())
}

// ---- codec (strict: canonical elements, exact lengths, no trailing byte)

fn put_rounds(w: &mut Vec<u8>, r: &[Vec<E>]) {
    wire::put_len(w, r.len());
    for v in r {
        put_es(w, v);
    }
}

fn get_rounds(r: &mut Reader<'_>) -> Result<Vec<Vec<E>>, WireError> {
    r.vec(get_es)
}

fn put_ft(w: &mut Vec<u8>, b: &FtBatchProof<E>) {
    wire::put_len(w, b.roots.len());
    for x in &b.roots {
        put_e(w, x[0]);
        put_e(w, x[1]);
    }
    wire::put_len(w, b.layers.len());
    for l in &b.layers {
        put_rounds(w, &l.rounds);
        wire::put_len(w, l.children.len());
        for c in &l.children {
            for &x in c {
                put_e(w, x);
            }
        }
    }
}

fn get_ft(r: &mut Reader<'_>) -> Result<FtBatchProof<E>, WireError> {
    let roots = r.vec(|r| Ok([get_e(r)?, get_e(r)?]))?;
    let layers = r.vec(|r| {
        let rounds = get_rounds(r)?;
        let children = r.vec(|r| Ok([get_e(r)?, get_e(r)?, get_e(r)?, get_e(r)?]))?;
        Ok(FtLayer { rounds, children })
    })?;
    Ok(FtBatchProof { roots, layers })
}

fn put_body(w: &mut Vec<u8>, b: &CastBodyProof<E>) {
    put_rounds(w, &b.rounds);
    put_es(w, &b.finals);
}

fn get_body(r: &mut Reader<'_>) -> Result<CastBodyProof<E>, WireError> {
    Ok(CastBodyProof { rounds: get_rounds(r)?, finals: get_es(r)? })
}

fn put_exp(w: &mut Vec<u8>, e: &ExpProof<E>) {
    wire::put_len(w, e.heads.len());
    for h in &e.heads {
        put_es(w, &h.split);
        wire::put_len(w, h.blocks.len());
        for b in &h.blocks {
            put_rounds(w, &b.rounds);
            put_es(w, &b.finals);
        }
    }
    let p = &e.epi;
    put_rounds(w, &p.x0_rounds);
    put_e(w, p.x0_final);
    wire::put_arr32(w, &p.y_lo_root);
    wire::put_arr32(w, &p.y_hi_root);
    put_es(w, &p.y_lo_zeta);
    put_es(w, &p.y_hi_zeta);
    put_rounds(w, &p.tab_rounds);
    put_e(w, p.tab_final);
    put_es(w, &p.y_lo_rho);
    put_es(w, &p.y_hi_zero);
}

fn get_exp(r: &mut Reader<'_>) -> Result<ExpProof<E>, WireError> {
    let heads = r.vec(|r| {
        let split = get_es(r)?;
        let blocks = r.vec(|r| Ok(ExpBlockProof { rounds: get_rounds(r)?, finals: get_es(r)? }))?;
        Ok(ExpHeadProof { split, blocks })
    })?;
    let epi = ExpEpiProof {
        x0_rounds: get_rounds(r)?,
        x0_final: get_e(r)?,
        y_lo_root: r.arr32()?,
        y_hi_root: r.arr32()?,
        y_lo_zeta: get_es(r)?,
        y_hi_zeta: get_es(r)?,
        tab_rounds: get_rounds(r)?,
        tab_final: get_e(r)?,
        y_lo_rho: get_es(r)?,
        y_hi_zero: get_es(r)?,
    };
    Ok(ExpProof { heads, epi })
}

pub fn put_layer(w: &mut Vec<u8>, p: &LayerProof<E>) {
    wire::put_vec(w, &p.prologue, |w, b| put_ft(w, b));
    wire::put_vec(w, &p.casts, |w, b| put_body(w, b));
    wire::put_vec(w, &p.reqs, |w, b| put_body(w, b));
    wire::put_vec(w, &p.y_roots, |w, r| wire::put_arr32(w, r));
    wire::put_vec(w, &p.epilogue, |w, b| put_ft(w, b));
    wire::put_vec(w, &p.y_vals_zeta, |w, v| put_es(w, v));
    wire::put_vec(w, &p.ip, |w, ip| {
        put_rounds(w, &ip.rounds);
        put_es(w, &ip.finals);
        put_es(w, &ip.slot_vals);
    });
    wire::put_opt(w, &p.exp, |w, e| put_exp(w, e));
}

pub fn get_layer(r: &mut Reader<'_>) -> Result<LayerProof<E>, WireError> {
    Ok(LayerProof {
        prologue: r.vec(get_ft)?,
        casts: r.vec(get_body)?,
        reqs: r.vec(get_body)?,
        y_roots: r.vec(|r| r.arr32())?,
        epilogue: r.vec(get_ft)?,
        y_vals_zeta: r.vec(get_es)?,
        ip: r.vec(|r| {
            Ok(IpProof { rounds: get_rounds(r)?, finals: get_es(r)?, slot_vals: get_es(r)? })
        })?,
        exp: r.opt(get_exp)?,
        stacks: Vec::new(),
    })
}

/// 1 stacked FT batch (statement version 4, 11.9b (a)): roots, layers
/// (rounds and 4 children each), then the unstack values. Length-prefixed.
pub fn put_stack(w: &mut Vec<u8>, s: &StackProof<E>) {
    wire::put_len(w, s.roots.len());
    for x in &s.roots {
        put_e(w, x[0]);
        put_e(w, x[1]);
    }
    wire::put_len(w, s.layers.len());
    for l in &s.layers {
        put_rounds(w, &l.rounds);
        for &c in &l.children {
            put_e(w, c);
        }
    }
    put_es(w, &s.unstack);
}

pub fn get_stack(r: &mut Reader<'_>) -> Result<StackProof<E>, WireError> {
    let roots = r.vec(|r| Ok([get_e(r)?, get_e(r)?]))?;
    let layers = r.vec(|r| {
        let rounds = get_rounds(r)?;
        Ok(StackLayer { rounds, children: [get_e(r)?, get_e(r)?, get_e(r)?, get_e(r)?] })
    })?;
    Ok(StackProof { roots, layers, unstack: get_es(r)? })
}

/// [`put_layer`] of a version-4 section: the layer, then its stacked FT
/// batches (`prologue` and `epilogue` are empty there).
pub fn put_layer_v4(w: &mut Vec<u8>, p: &LayerProof<E>) {
    put_layer(w, p);
    wire::put_vec(w, &p.stacks, |w, s| put_stack(w, s));
}

pub fn get_layer_v4(r: &mut Reader<'_>) -> Result<LayerProof<E>, WireError> {
    let mut p = get_layer(r)?;
    p.stacks = r.vec(get_stack)?;
    Ok(p)
}

pub fn put_site(w: &mut Vec<u8>, s: &SiteProof) {
    wire::put_u8(w, s.kind);
    wire::put_u32(w, s.instance as u32);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    put_layer(w, &s.proof);
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    wire::put_vec(w, &s.denoms, |w, d| wire::put_vec(w, d, |w, x| wire::put_u64(w, *x)));
}

pub fn get_site(r: &mut Reader<'_>) -> Result<SiteProof, WireError> {
    let kind = r.u8()?;
    let instance = u16::try_from(r.u32()?).map_err(|_| WireError::BadLength)?;
    let roots = r.vec(|r| Ok((r.u32()?, r.arr32()?)))?;
    let proof = get_layer(r)?;
    let opens = r.vec(LigeroProofExt::get)?;
    let denoms = r.vec(|r| r.vec(|r| r.u64()))?;
    Ok(SiteProof { kind, instance, roots, proof, opens, denoms })
}

/// The section plus its 16-byte trailer (`u64 len`, [`MAGIC`]).
pub fn section_bytes(sites: &[SiteProof]) -> Vec<u8> {
    let mut w = Vec::new();
    wire::put_u32(&mut w, SECTION_VERSION);
    wire::put_vec(&mut w, sites, |w, s| put_site(w, s));
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&MAGIC);
    w
}

pub fn decode_section(b: &[u8]) -> Result<Vec<SiteProof>, WireError> {
    let mut r = Reader::new(b);
    if r.u32()? != SECTION_VERSION {
        return Err(WireError::BadFraming);
    }
    let v = r.vec(get_site)?;
    r.finish()?;
    Ok(v)
}

/// Open a `.zkp` with a skeleton section: install the sites, then open the
/// port part over its own bytes only.
pub fn open_proof_file_skel(
    path: &str,
) -> io::Result<(SoundInferenceStatement, crate::proof_wire::StreamedProof)> {
    let bad = |e: WireError| io::Error::new(io::ErrorKind::InvalidData, e);
    let (sec, end) = read_section_file(path)?;
    if stages().full {
        // V-M1: parse, then 1 entry per statement layer, before any event.
        let named = |e: String| io::Error::new(io::ErrorKind::InvalidData, e);
        let v = full::decode_sections(&sec).map_err(named)?;
        let (stmt, sp) = crate::proof_wire::open_proof_file_bounded(path, Some(end))?;
        full::check_layer_count(v.len(), stmt.layers.len()).map_err(named)?;
        full::install_sections(v);
        return Ok((stmt, sp));
    }
    install_sites(decode_section(&sec).map_err(bad)?);
    crate::proof_wire::open_proof_file_bounded(path, Some(end))
}

/// The new-design section of a proof file (before its 16-byte trailer) and
/// the offset where it starts.
pub fn read_section_file(path: &str) -> io::Result<(Vec<u8>, u64)> {
    let bad = |e: WireError| io::Error::new(io::ErrorKind::InvalidData, e);
    let mut f = std::fs::File::open(path)?;
    let flen = f.metadata()?.len();
    if flen < 16 {
        return Err(bad(WireError::Truncated));
    }
    let mut tail = [0u8; 16];
    f.seek(SeekFrom::Start(flen - 16))?;
    f.read_exact(&mut tail)?;
    if tail[8..] != MAGIC {
        return Err(bad(WireError::BadFraming));
    }
    let slen = u64::from_le_bytes(tail[..8].try_into().expect("8 bytes"));
    let end = flen
        .checked_sub(16)
        .and_then(|x| x.checked_sub(slen))
        .ok_or_else(|| bad(WireError::BadLength))?;
    let mut sec = vec![0u8; usize::try_from(slen).map_err(|_| bad(WireError::BadLength))?];
    f.seek(SeekFrom::Start(end))?;
    f.read_exact(&mut sec)?;
    Ok((sec, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_exp_mirror_equals_the_plain_maps_on_every_edge_word() {
        use crate::fasr_next::field::{canon, P};
        let mut src: Vec<u64> = vec![0, 1, 2, P - 1, P, P + 1, P + 5, u64::MAX, u64::MAX - 1];
        for sh in [24u32, 25, 26, 31, 32, 33, 40, 63] {
            src.extend([(1u64 << sh) - 1, 1u64 << sh, (1u64 << sh) + 1]);
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..5000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            src.push(x >> (x & 31));
        }
        let want_b: Vec<B> = src.iter().map(|&v| crate::goldilocks::from_canon(v)).collect();
        let want_w: Vec<u32> = src.iter().map(|&v| canon(B::from(v)).min(u64::from(u32::MAX)) as u32).collect();
        for (i, &v) in src.iter().enumerate() {
            assert_eq!(canon(want_b[i]), if v < P { v } else { v - P }, "word {v}");
        }
        for threads in [1usize, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (b, w) = pool.install(|| tab_exp_mirror(&src));
            assert_eq!(&b[..], &want_b[..], "mirror, {threads} threads");
            assert_eq!(&w[..], &want_w[..], "words, {threads} threads");
        }
    }

    #[test]
    fn open_profile_ok_stays_open_only_while_the_layer_gate_admits_private_v4() {
        use crate::privacy_profile::ProfileOverride;
        use zkml_verifier::profile::Profile;
        {
            let _p = ProfileOverride::on(Profile::PrivateWeights);
            let e = open_profile_ok().expect_err("open-only paths refuse private weights");
            assert!(e.starts_with("the new-design layer runs only under the `open` privacy profile; this run is"), "{e}");
            assert!(profile_ok_at(zkml_verifier::fasr_next::STMT_V4).is_ok(), "the layer runs private at version 4");
            assert!(profile_ok_at(3).is_err(), "and only at version 4");
        }
        let _o = ProfileOverride::on(Profile::Open);
        assert!(open_profile_ok().is_ok() && profile_ok_at(zkml_verifier::fasr_next::STMT_V4).is_ok());
    }

    #[test]
    fn at_version_4_the_private_bundle_keeps_only_the_hide_and_c2_arms() {
        use zkml_verifier::profile::Profile;
        let kept: Vec<&str> = Profile::PrivateWeights
            .defaults()
            .iter()
            .map(|(k, _)| *k)
            .filter(|k| !V3_REVEAL_FLAGS.contains(k))
            .collect();
        let mut want = PRIVATE_V4_GUARDED.to_vec();
        want.sort_unstable();
        let mut got = kept.clone();
        got.sort_unstable();
        assert_eq!(got, want, "every other private-bundle flag is a version-3 arm left at 0 at version 4");
    }

    #[test]
    fn an_override_of_a_guarded_bundle_flag_is_refused_under_private_weights() {
        use zkml_verifier::profile::Profile;
        let p = Profile::PrivateWeights;
        for n in PRIVATE_V4_GUARDED {
            assert!(!p.default_for(n).is_empty(), "{n}: the private bundle sets it");
            let l = format!("{n}=0 (`private-weights` wants {})", p.default_for(n));
            let e = guarded_override_refusal(&[l.clone()]).expect("refused");
            assert!(e.starts_with("REFUSED: ") && e.contains(&l), "{e}");
        }
        assert_eq!(guarded_override_refusal(&[]), None, "no override");
        let other = vec!["ZKML_CAST_FTREE=0 (`private-weights` wants 1)".to_string()];
        assert_eq!(guarded_override_refusal(&other), None, "an unguarded flag is not this refusal");
        assert_eq!(guarded_override_refusal(&["ZKML_HIDE_SEEDS=/x (`private-weights` wants <unset>)".to_string()]), None, "prefix only");
    }

    #[test]
    fn layers_share_one_exp_table() {
        let c = crate::cast_exact_ref::exp::ExpCfg::attention(6).unwrap();
        let (a, b) = (tab_exp_b(c).unwrap(), tab_exp_b(c).unwrap());
        assert!(std::sync::Arc::ptr_eq(&a, &b));
        let t = tab_exp(c).unwrap();
        assert!(a.len() == t.t.len() && a.iter().zip(t.t.iter()).all(|(x, &y)| *x == B::from(y)));
    }

    #[test]
    fn the_flag_parses_stage_lists_and_refuses_unknown_names() {
        assert_eq!(parse("").unwrap(), Stages::default());
        assert_eq!(parse("0").unwrap(), Stages::default());
        let s = parse("cast").unwrap();
        assert!(s.cast && !s.requant && !s.exp);
        let s = parse("cast, requant,exp").unwrap();
        assert!(s.cast && s.requant && s.exp);
        assert!(parse("full").unwrap().full);
        assert!(parse("full,cast").is_err());
        assert!(parse("1").is_err());
        assert!(parse("cast,cats").is_err());
        let bwd = parse("full,c2p,bwd").unwrap();
        assert!(bwd.full && bwd.c2p && bwd.bwd && !bwd.chain);
        assert_eq!(bwd.design().0, zkml_verifier::statement_v14::DESIGN_M1);
        assert_eq!(Stages::from_design(bwd.design()), bwd);
        let ch = parse("full,c2p,bwd,chain").unwrap();
        assert!(ch.full && ch.c2p && ch.bwd && ch.chain);
        assert_eq!(ch.design().0, zkml_verifier::statement_v14::DESIGN_M1_CHAIN);
        assert_eq!(Stages::from_design(ch.design()), ch);
        let dc = Stages { declared: true, ..ch };
        assert_eq!(dc.design().0, zkml_verifier::fasr_next::DESIGN_M1_CHAIN_DECLARED);
        assert_eq!(Stages::from_design(dc.design()), dc);
        assert!(!Stages::from_design(dc.design()).cast, "0xB9 is not the cast stage");
        let cast_full = zkml_verifier::statement_v13::LayerDesign(0x39);
        assert!(!Stages::from_design(cast_full).declared, "only 0xB9 and 0xF9 are declared");
        let dev = zkml_verifier::fasr_next::STMT_DEV;
        let cast_chain = Stages { cast: true, ..ch };
        assert!(adopt(cast_chain, dev, None).unwrap_err().contains("cast stage"), "cast with full");
        let cast_decl = Stages { cast: true, ..dc };
        assert!(adopt(cast_decl, dev, None).unwrap_err().contains("cast stage"), "cast with declared");
        let decl_no_chain = Stages { declared: true, chain: false, ..bwd };
        assert!(adopt(decl_no_chain, dev, None).unwrap_err().contains("declared"), "declared needs chain");
        assert!(parse("chain").is_err());
        assert!(parse("full,c2p,chain").is_err());
    }

    /// Every open-frame tag over 16 layers, 64 casts / code depths / heads
    /// and 64 x 64 exp blocks (the production range with margin) is distinct.
    #[test]
    fn open_frame_tags_are_injective_over_the_production_range() {
        let mut ids = vec![CommitId::Smax, CommitId::Mr, CommitId::YLo, CommitId::YHi];
        for ty in [zkml_verifier::fasr_next::TYPE_FP8, zkml_verifier::fasr_next::TYPE_BF16] {
            ids.push(CommitId::Y(ty));
        }
        for i in 0..64 {
            ids.extend([CommitId::CastStack(i), CommitId::Code(i), CommitId::Req(i)]);
            ids.extend((0..64).map(|b| CommitId::ExpBlock(i, b)));
        }
        let mut seen = std::collections::HashSet::new();
        for layer in 0..16u16 {
            for &id in &ids {
                assert!(seen.insert(commit_tag(layer, id)), "tag collision at layer {layer} {id:?}");
            }
        }
        assert_eq!(seen.len(), 16 * ids.len());
        // The old 0x60 + h and 0x7E / 0x7F tags collided here.
        assert_ne!(commit_tag(0, CommitId::Req(30)), commit_tag(0, CommitId::Smax));
        assert_ne!(commit_tag(0, CommitId::Req(31)), commit_tag(0, CommitId::Mr));
        assert_ne!(commit_tag(0, CommitId::CastStack(48)), commit_tag(0, CommitId::Code(0)));
    }

    #[test]
    fn the_cast_slice_takes_only_committed_w_sites() {
        assert!(cast_stmt(cast_kind::N1_WIDE, 0, 18, 22).is_some());
        assert!(cast_stmt(cast_kind::NORMED, 0, 18, 22).is_some());
        assert!(cast_stmt(cast_kind::Q_ROPED, 0, 18, 22).is_none());
        assert!(cast_stmt(cast_kind::N1_WIDE, 0, 18, 9).is_none(), "f below the domain");
        let st = cast_stmt(cast_kind::N1_WIDE, 0, 18, 22).unwrap();
        let ids: Vec<u32> = p2_ids(&st).iter().map(|x| x.0).collect();
        let want: Vec<u32> = crate::fasr_next::cast_exact::commit_ids(&st).unwrap().iter().map(|x| x.1).collect();
        assert_eq!(ids, want, "spec 1.3 phase-1 ids (l << 16 | pos)");
        assert_eq!(ids.len(), 3);
        assert_eq!(ids, vec![0, 1, 2]);
    }

    #[test]
    fn the_exp_denoms_are_found_behind_the_heads_requant_site() {
        let site = |kind, d: Vec<Vec<u64>>| SiteProof {
            kind,
            instance: 0,
            roots: Vec::new(),
            proof: LayerProof {
                prologue: Vec::new(),
                casts: Vec::new(),
                reqs: Vec::new(),
                y_roots: Vec::new(),
                epilogue: Vec::new(),
                y_vals_zeta: Vec::new(),
                ip: Vec::new(),
                exp: None,
                stacks: Vec::new(),
            },
            opens: Vec::new(),
            denoms: d,
        };
        install_sites(vec![site(REQ_KIND, Vec::new()), site(EXP_KIND, vec![vec![7, 9]])]);
        assert_eq!(peek_exp_denoms(0), Some(vec![vec![7, 9]]));
        assert_eq!(peek_exp_denoms(1), None);
        assert!(take_site(EXP_KIND, 0).is_none(), "FIFO: the requant site is next");
        assert!(take_site(REQ_KIND, 0).is_some());
        assert!(take_site(EXP_KIND, 0).is_some());
        assert!(sites_drained());
        // F2 (R-201): the exp site entry refuses a zero Smax root by name (the 2nd author's arms).
        zero_root_oracle_tests::t1_site_arms();
        super::zero_root_sa_tests::t1();
    }

    #[test]
    fn an_empty_section_round_trips_and_a_trailing_byte_is_refused() {
        let b = section_bytes(&[]);
        let n = b.len();
        assert_eq!(&b[n - 8..], &MAGIC);
        let body = &b[..n - 16];
        assert!(decode_section(body).unwrap().is_empty());
        let mut long = body.to_vec();
        long.push(0);
        assert!(decode_section(&long).is_err());
    }
}

#[cfg(test)] mod zero_root_sa_tests;

#[cfg(test)]
mod zero_root_oracle_tests;
#[cfg(test)]
mod slot_shape_oracle;
