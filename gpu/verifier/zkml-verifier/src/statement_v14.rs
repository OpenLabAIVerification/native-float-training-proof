//! **STATEMENT VERSION 4** (spec v1.4.1 11.1): `SB14`, the root records
//! `MR14` and `BR14`, and the refusals that come with the version.
//!
//! Versions 2 and 3 are not touched: nothing here runs below version 4. The
//! layouts follow 11.1 and are proposals until the KAT files confirm them
//! (`experiments/wp/S2/ST/kat/`). Every integer is little-endian.
//!
//! `SB14` = `SB13` with row 1 = `FASRSB14`, row 2 = `0x04`, a row 12, the
//! layer design byte (`0x18`), after row 11, and a row 13, `n_g` (u16, layers
//! per deferred group, `1 <= n_g <= L`, `n_g | L`), after row 12 (spec
//! v1.4.3 11.1). `219 + len(date)` bytes.
//! Root record (53 B): `magic (8) || u32 tree_domain || root (32) || u32
//! log_n || u32 log_m || u8 mode`.

use crate::sound_inference::HidingPolicy;
use crate::statement_v13::{
    LayerDesign, StatementBlock13, GRID_OCP448, LD_BWD, LD_C2P, LD_CHAIN, LD_FULL, LD_OPT, STMT_V13,
};
use crate::wire::{Reader, WireError};

/// Statement version 4.
pub const STMT_V14: u8 = 4;
pub const SB14_MAGIC: &[u8; 8] = b"FASRSB14";
pub const MR14_MAGIC: &[u8; 8] = b"FASRMR14";
pub const BR14_MAGIC: &[u8; 8] = b"FASRBR14";
/// Magic of an optimizer-state root record (`OR14_in` and `OR14_out`).
pub const OR14_MAGIC: &[u8; 8] = b"FASROR14";
/// `tree_domain` bases of oracles 5, 6 and 8/9 (11.4 (d), Stage C).
pub const DOMAIN_MODEL: u32 = 0xC200_0005;
pub const DOMAIN_BOUNDARY: u32 = 0xC200_0006;
/// Shared `tree_domain` of `OR14_in` (8) and `OR14_out` (9) for step handoff.
pub const DOMAIN_OPT: u32 = 0xC200_0008;
/// Row 12 of `SB14`: the only layer design legal at version 4 (full + C2').
pub const DESIGN_V14: u8 = LD_FULL | LD_C2P;
/// The M1 step design (full + C2' + bwd), legal at 0xF4 and 0xF5 only.
pub const DESIGN_M1: u8 = DESIGN_V14 | LD_BWD;
/// The Stage B.2 chained M1 step design (full + C2' + bwd + chain, 0xB8),
/// legal at 0xF4 and 0xF5 only.
pub const DESIGN_M1_CHAIN: u8 = DESIGN_M1 | LD_CHAIN;
/// The Stage C full M1 step design (full + C2' + bwd + chain + opt, 0xF8),
/// legal at 0xF4 and 0xF5 only.
pub const DESIGN_M1_STEP: u8 = DESIGN_M1_CHAIN | LD_OPT;
/// Root record length.
pub const ROOT_RECORD_LEN: usize = 53;
/// T1 mode bytes legal in a root record: open (0) and mode 7.
pub const MODE_OPEN: u8 = 0;
pub const MODE_7: u8 = 7;
/// Largest `log_m` of a C2' commitment.
const MAX_LOG_M: u32 = 8;

/// The `SB14` bytes of a statement block (row 12 = [`DESIGN_V14`], row 13 = `n_g`).
pub fn sb14_bytes(b: &StatementBlock13, n_g: u16) -> Vec<u8> {
    sb14_bytes_v(b, n_g, STMT_V14)
}

/// [`sb14_bytes`] with byte 8 = `ver` (4, or a DEV byte 0xF4 or 0xF5).
pub fn sb14_bytes_v(b: &StatementBlock13, n_g: u16, ver: u8) -> Vec<u8> {
    sb14_bytes_vd(b, n_g, ver, DESIGN_V14)
}

/// [`sb14_bytes_v`] with row 12 = `design`, the design in force: `0x18`,
/// [`DESIGN_M1`] (`0x38`), [`DESIGN_M1_CHAIN`] (`0xB8`), or [`DESIGN_M1_STEP`]
/// (`0xF8`) at 0xF4 or 0xF5.
pub fn sb14_bytes_vd(b: &StatementBlock13, n_g: u16, ver: u8, design: u8) -> Vec<u8> {
    let mut v = b.bytes();
    v[..8].copy_from_slice(SB14_MAGIC);
    v[8] = ver;
    v.push(design);
    v.extend_from_slice(&n_g.to_le_bytes());
    v
}

/// Inverse of [`sb14_bytes`]; total, and refuses any non-canonical block.
/// `n_g = 0` is refused here (a schedule needs 1 or more layers per group).
pub fn sb14_from_bytes(buf: &[u8]) -> Result<(StatementBlock13, u16), WireError> {
    sb14_from_bytes_for(buf, STMT_V14)
}

/// [`sb14_from_bytes`] for byte 8 = `ver` (4, 0xF4 or 0xF5); any other byte is refused.
/// Admits [`DESIGN_M1_CHAIN`] (`0xB8`), [`DESIGN_M1_STEP`] (`0xF8`) and their declared-frac
/// bytes `0xB9`/`0xF9` at DEV bytes `0xF4`/`0xF5` only.
pub fn sb14_from_bytes_for(buf: &[u8], ver: u8) -> Result<(StatementBlock13, u16), WireError> {
    if buf.len() < 3 {
        return Err(WireError::BadFraming);
    }
    let (body, ng) = buf.split_at(buf.len() - 2);
    let n_g = u16::from_le_bytes([ng[0], ng[1]]);
    let Some((&design, body)) = body.split_last() else {
        return Err(WireError::BadFraming);
    };
    let design_ok = design == DESIGN_V14
        || ((crate::fasr_next::is_m1_chain_design(design) || crate::fasr_next::is_m1_step_design(design))
            && crate::fasr_next::is_part_f(ver));
    if body.len() < 9
        || &body[..8] != SB14_MAGIC
        || body[8] != ver
        || crate::fasr_next::base_version(ver) != STMT_V14
        || !design_ok
        || n_g == 0
    {
        return Err(WireError::BadFraming);
    }
    let mut v3 = body.to_vec();
    v3[..8].copy_from_slice(crate::statement_v13::SB13_MAGIC);
    v3[8] = STMT_V13;
    let b = StatementBlock13::from_bytes(&v3)?;
    if b.fp8_grid != GRID_OCP448 {
        return Err(WireError::BadFraming);
    }
    Ok((b, n_g))
}

/// Which root a record carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootKind {
    Model,
    Boundary,
    OptState,
}

impl RootKind {
    pub fn magic(self) -> &'static [u8; 8] {
        match self {
            RootKind::Model => MR14_MAGIC,
            RootKind::Boundary => BR14_MAGIC,
            RootKind::OptState => OR14_MAGIC,
        }
    }
    pub fn domain(self) -> u32 {
        match self {
            RootKind::Model => DOMAIN_MODEL,
            RootKind::Boundary => DOMAIN_BOUNDARY,
            RootKind::OptState => DOMAIN_OPT,
        }
    }
}

/// `MR14`, `BR14` or `OR14`: 1 `absorb_bytes` call on `t`, the magic is the separator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootRecord {
    pub kind: RootKind,
    pub root: [u8; 32],
    pub log_n: u32,
    pub log_m: u32,
    pub mode: u8,
}

impl RootRecord {
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(ROOT_RECORD_LEN);
        b.extend_from_slice(self.kind.magic());
        b.extend_from_slice(&self.kind.domain().to_le_bytes());
        b.extend_from_slice(&self.root);
        b.extend_from_slice(&self.log_n.to_le_bytes());
        b.extend_from_slice(&self.log_m.to_le_bytes());
        b.push(self.mode);
        b
    }

    /// Total; the magic fixes the kind, and its `tree_domain` must match.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        let kind = match r.take(8)? {
            m if m == &MR14_MAGIC[..] => RootKind::Model,
            m if m == &BR14_MAGIC[..] => RootKind::Boundary,
            m if m == &OR14_MAGIC[..] => RootKind::OptState,
            _ => return Err(WireError::BadFraming),
        };
        if r.u32()? != kind.domain() {
            return Err(WireError::BadFraming);
        }
        let root = r.arr32()?;
        let (log_n, log_m, mode) = (r.u32()?, r.u32()?, r.u8()?);
        r.finish()?;
        let out = RootRecord { kind, root, log_n, log_m, mode };
        if !out.shape_ok() {
            return Err(WireError::BadFraming);
        }
        Ok(out)
    }

    /// Mode 0 or 7, `log_m <= 8`, `log_m <= log_n <= 32` (every oracle is at most 2^32).
    pub fn shape_ok(&self) -> bool {
        (self.mode == MODE_OPEN || self.mode == MODE_7)
            && self.log_m <= MAX_LOG_M
            && self.log_m <= self.log_n
            && self.log_n <= 32
    }
}

/// `C2P_MAIN(l)` (spec 2.5): `0xC2000001 | (l << 8)`, layer 0 = the constant;
/// the same at versions 3 and 4 (lead ruling 9 Nov). `l >= 256` is refused.
pub fn c2p_main_id(base: u32, layer: u32) -> Result<u32, Refusal14> {
    if layer >= 256 {
        return Err(Refusal14::LayerIndex);
    }
    Ok(base | (layer << 8))
}

/// The `global/root_trace` frame of the C2' main root of layer `layer`:
/// `u32 C2P_MAIN(l) || root || u32 log_n || u32 log_m` (44 B).
pub fn c2p_main_frame(base: u32, layer: u32, root: &[u8; 32], log_n: u32, log_m: u32) -> Result<Vec<u8>, Refusal14> {
    let mut b = c2p_main_id(base, layer)?.to_le_bytes().to_vec();
    b.extend_from_slice(root);
    b.extend_from_slice(&log_n.to_le_bytes());
    b.extend_from_slice(&log_m.to_le_bytes());
    Ok(b)
}

/// [`Refusal14::LayerIndex`] at version 3 or 4: a statement with `L > 256`
/// (the frame id has 8 layer bits; v1.4.3 11.1).
pub fn layer_index_refusal(version: u8, layers: u32) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) >= STMT_V13 && crate::fasr_next::base_version(version) <= STMT_V14 && layers > 256).then_some(Refusal14::LayerIndex)
}

/// The named refusals at statement version 4 (11.1, and 11.1 of the v1.4.2 draft).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal14 {
    SiluArm,
    PortLigero,
    LayerDesign,
    ModelRoot,
    /// An optimizer-state (`FASROR14`) root record whose root differs from the pin.
    OptStateRoot,
    /// A root record whose `log_n`, `log_m` or `mode` differs from the statement.
    RootFields,
    PrivatePrompt,
    /// `n_g` 0, not dividing `L`, above `L`, or a header that differs.
    Schedule,
    /// `n_g > 1` with a C2' mode other than 0 or 7.
    ScheduleHiding,
    /// C2' mode 3 (H1-K3), for every `n_g`.
    Mode3,
    /// C2' mode 1 (salted), for every `n_g`.
    Mode1,
    /// A layer index of 256 or more (the `C2P_MAIN(l)` id has 8 bits for `l`).
    LayerIndex,
    /// Hiding-policy byte other than 0x00 and 0x07 (erratum 9).
    PolicyByte,
    /// `SB14` row 6 not 32 zero bytes under private weights (erratum 8).
    WeightHash,
}

/// Retired for new proofs (Deepak, 9 Nov); v1.4.4 draft S-V, 11.1.
pub const NAME_V2_RETIRED: &str = "statement version 2 retired for new proofs";
pub const NAME_SILU_ARM: &str = "SiLU arm mismatch";
pub const NAME_PORT_LIGERO: &str = "port Ligero at statement version 4";
pub const NAME_LAYER_DESIGN: &str = "layer design not allowed at statement version 4";
pub const NAME_MODEL_ROOT: &str = "model root differs from the statement";
pub const NAME_OPT_STATE_ROOT: &str = "optimizer state root differs from the statement";
pub const NAME_ROOT_FIELDS: &str = "root record fields differ from the statement";
pub const NAME_PRIVATE_PROMPT: &str = "private-prompt arm at statement version 4";
pub const NAME_LAYER_INDEX: &str = "layer index above 255 in the C2' main frame";
pub const NAME_SCHEDULE: &str = "C2' schedule differs from the statement";
pub const NAME_SCHEDULE_HIDING: &str = "C2' schedule not allowed in a hiding mode";
pub const NAME_MODE_3: &str = "mode 3 at statement version 4";
pub const NAME_MODE_1: &str = "mode 1 at statement version 4";
/// INT proposal (erratum 9 gives no name).
pub const NAME_POLICY_BYTE: &str = "hiding policy not allowed at statement version 4";
pub const NAME_WEIGHT_HASH: &str = "weight-file hash in a private-weights statement";

impl Refusal14 {
    pub fn name(self) -> &'static str {
        match self {
            Refusal14::SiluArm => NAME_SILU_ARM,
            Refusal14::PortLigero => NAME_PORT_LIGERO,
            Refusal14::LayerDesign => NAME_LAYER_DESIGN,
            Refusal14::ModelRoot => NAME_MODEL_ROOT,
            Refusal14::OptStateRoot => NAME_OPT_STATE_ROOT,
            Refusal14::RootFields => NAME_ROOT_FIELDS,
            Refusal14::PrivatePrompt => NAME_PRIVATE_PROMPT,
            Refusal14::Schedule => NAME_SCHEDULE,
            Refusal14::ScheduleHiding => NAME_SCHEDULE_HIDING,
            Refusal14::Mode3 => NAME_MODE_3,
            Refusal14::Mode1 => NAME_MODE_1,
            Refusal14::PolicyByte => NAME_POLICY_BYTE,
            Refusal14::WeightHash => NAME_WEIGHT_HASH,
            Refusal14::LayerIndex => NAME_LAYER_INDEX,
        }
    }

    /// The verifier site (`fasr_next::site::Site`) of every refusal here: the
    /// statement check, before the first event on `t`.
    pub fn site(self) -> &'static str {
        "Statement"
    }

    /// The prover's stderr line (exit 2) and the verifier's refusal text.
    pub fn line(self) -> String {
        format!("REFUSED {} (site {})", self.name(), self.site())
    }
}

/// What a proof shows of the SiLU arm (11.1, "SiLU arm mismatch").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SiluArmFacts {
    /// A port SiLU lookup: perm or lookup proof.
    pub port_lookup: bool,
    /// A gate LogUp v2 (helpers `h0`, `h1`, `h2`).
    pub gate_logup_v2: bool,
    pub public_gate_table: bool,
    /// A SiLU anchor root or opening.
    pub anchor: bool,
    /// A `VAL` claim at `mlp.gate`.
    pub val_claim_gate: bool,
    /// A gate cast with an `r_h` claim.
    pub rh_claim: bool,
}

/// [`Refusal14::SiluArm`] at version 4 for any port SiLU argument; at version
/// 3 for a gate cast with an `r_h` claim and no port lookup.
pub fn silu_arm_refusal(version: u8, f: &SiluArmFacts) -> Option<Refusal14> {
    let bad = match crate::fasr_next::base_version(version) {
        STMT_V14 => {
            f.port_lookup || f.gate_logup_v2 || f.public_gate_table || f.anchor || f.val_claim_gate
        }
        STMT_V13 => f.rh_claim && !f.port_lookup,
        _ => false,
    };
    bad.then_some(Refusal14::SiluArm)
}

/// [`Refusal14::LayerDesign`]: at version 4 any design record other than
/// `0x18` (or `0x38` at 0xF4 and 0xF5); the port (no record) is refused too.
pub fn layer_design_refusal(version: u8, design: Option<LayerDesign>) -> Option<Refusal14> {
    let legal = design.is_some_and(|d| d.allowed_at(version).is_ok());
    (crate::fasr_next::base_version(version) == STMT_V14 && !legal).then_some(Refusal14::LayerDesign)
}

/// [`Refusal14::PortLigero`]: any port Ligero root, opening or `ligero/*` event.
pub fn port_ligero_refusal(version: u8, ligero: bool) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && ligero).then_some(Refusal14::PortLigero)
}

/// [`Refusal14::PrivatePrompt`] (spec v1.4.5 11.1, rev 2): a version-4
/// statement with no token ids, whatever the policy. With policy 0x00 and ids
/// absent the membership arm has no slot, claim or lemma either (Y5).
pub fn private_prompt_refusal(version: u8, _hiding: HidingPolicy, token_ids: bool) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && !token_ids).then_some(Refusal14::PrivatePrompt)
}

/// [`Refusal14::PolicyByte`] (erratum 9): at version 4 the hiding-policy byte
/// is 0x00 (open) or 0x07 (weights, `x0`, activations).
pub fn policy_byte_refusal(version: u8, hiding: HidingPolicy) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && hiding.0 != 0x00 && hiding.0 != 0x07).then_some(Refusal14::PolicyByte)
}

/// [`Refusal14::WeightHash`] (erratum 8): with private weights, row 6 of
/// `SB14` (the weight-file sha256) is 32 zero bytes; the open profile keeps its hash.
pub fn weight_hash_refusal(version: u8, hiding: HidingPolicy, row6: &[u8; 32]) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && hiding.weights() && row6.iter().any(|&b| b != 0)).then_some(Refusal14::WeightHash)
}

/// [`Refusal14::Schedule`] (v1.4.3, DF-1): `n_g` is 0, above `L`, or
/// does not divide `L` (`layers` = `L`).
pub fn schedule_refusal(version: u8, n_g: u16, layers: u32) -> Option<Refusal14> {
    let n = n_g as u32;
    (crate::fasr_next::base_version(version) == STMT_V14 && (n == 0 || n > layers || layers % n != 0)).then_some(Refusal14::Schedule)
}

/// [`Refusal14::Schedule`]: the format-6 header `n_g` differs from the statement's.
pub fn header_schedule_refusal(version: u8, stmt_n_g: u16, header_n_g: u16) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && stmt_n_g != header_n_g).then_some(Refusal14::Schedule)
}

/// [`Refusal14::Mode3`] and [`Refusal14::Mode1`] (v1.4.4 draft 11.1, lead
/// ruling 9 Nov): at version 4 every C2' opening is mode 0 or 7, for every `n_g`.
pub fn mode_refusal(version: u8, c2p_mode: u8) -> Option<Refusal14> {
    if crate::fasr_next::base_version(version) != STMT_V14 {
        return None;
    }
    match c2p_mode {
        3 => Some(Refusal14::Mode3),
        1 => Some(Refusal14::Mode1),
        _ => None,
    }
}

/// [`Refusal14::ScheduleHiding`] (v1.4.3 11.7 (d) item 8): `n_g > 1` with a
/// C2' mode other than 0 or 7 (modes 1 and 3 have no group-end rule).
pub fn schedule_hiding_refusal(version: u8, n_g: u16, c2p_mode: u8) -> Option<Refusal14> {
    (crate::fasr_next::base_version(version) == STMT_V14 && n_g > 1 && c2p_mode != MODE_OPEN && c2p_mode != MODE_7)
        .then_some(Refusal14::ScheduleHiding)
}

/// [`Refusal14::ModelRoot`] (mode 0) or [`Refusal14::OptStateRoot`] (modes 0
/// and 7): the auditor holds the pinned root; a record whose root differs is
/// refused. [`Refusal14::RootFields`] if kind, `log_n`, `log_m` or `mode`
/// differ. In mode 7 a `Model` root is the prover's own and only the fields
/// are compared; an `OptState` (`FASROR14`) pin binds the handoff root in both
/// open and hiding modes.
pub fn root_record_refusal(pin: &RootRecord, got: &RootRecord) -> Option<Refusal14> {
    if (pin.kind, pin.log_n, pin.log_m, pin.mode) != (got.kind, got.log_n, got.log_m, got.mode) {
        return Some(Refusal14::RootFields);
    }
    if pin.kind == RootKind::OptState && pin.root != got.root {
        return Some(Refusal14::OptStateRoot);
    }
    (pin.mode == MODE_OPEN && pin.kind == RootKind::Model && pin.root != got.root)
        .then_some(Refusal14::ModelRoot)
}

/// Everything the statement screen at version 4 looks at, before the first
/// challenge. `design` is `None` for the port.
#[derive(Clone, Copy, Debug)]
pub struct Facts14 {
    pub version: u8,
    pub design: Option<LayerDesign>,
    pub hiding: HidingPolicy,
    pub token_ids: bool,
    /// Statement `n_g` (SB14 row 13), the layer count `L` and the C2' mode.
    pub n_g: u16,
    pub layers: u32,
    pub c2p_mode: u8,
    pub silu: SiluArmFacts,
    pub port_ligero: bool,
}

/// The first refusal, in the order: design, private-prompt, policy byte, layer index,
/// schedule, mode 3 or 1, schedule in a hiding mode, SiLU, port Ligero. The statement items
/// come before the proof content; the spec order of its 4 rows (v1.4.3) holds.
/// At versions 2 and 3 only the version-3 SiLU clause can fire.
pub fn screen(f: &Facts14) -> Result<(), Refusal14> {
    let r = layer_design_refusal(f.version, f.design)
        .or_else(|| private_prompt_refusal(f.version, f.hiding, f.token_ids))
        .or_else(|| policy_byte_refusal(f.version, f.hiding))
        .or_else(|| layer_index_refusal(f.version, f.layers))
        .or_else(|| schedule_refusal(f.version, f.n_g, f.layers))
        .or_else(|| mode_refusal(f.version, f.c2p_mode))
        .or_else(|| schedule_hiding_refusal(f.version, f.n_g, f.c2p_mode))
        .or_else(|| silu_arm_refusal(f.version, &f.silu))
        .or_else(|| port_ligero_refusal(f.version, f.port_ligero));
    r.map_or(Ok(()), Err)
}

/// [`screen`] with `SB14` row 6 (errata 8): the weight-file hash is refused
/// right after the policy byte and before the layer index and the schedule.
/// Callers that hold the statement block use this one; [`screen`] alone has no
/// row 6 to read.
pub fn screen_with_block(f: &Facts14, row6: &[u8; 32]) -> Result<(), Refusal14> {
    let early = layer_design_refusal(f.version, f.design)
        .or_else(|| private_prompt_refusal(f.version, f.hiding, f.token_ids))
        .or_else(|| policy_byte_refusal(f.version, f.hiding))
        .or_else(|| weight_hash_refusal(f.version, f.hiding, row6));
    early.map_or_else(|| screen(f), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::statement_v13::{
        field_allowed, first_absorb, tests::sample, StatementVersion, FIELD_BUILD, FIELD_GL2,
        FIELD_GL3, GRID_PIERRE480, LD_CAST, STMT_V125, TIE_AWAY,
    };

    fn block() -> StatementBlock13 {
        sample()
    }

    fn rec(kind: RootKind, root: u8, mode: u8) -> RootRecord {
        RootRecord { kind, root: [root; 32], log_n: 31, log_m: 6, mode }
    }

    #[test]
    fn sb14_layout_length_and_round_trip() {
        let b = sb14_bytes(&block(), 8);
        assert_eq!(b.len(), 219 + 11, "v1.4.3: 230 B at an 11-byte date");
        assert_eq!(&b[..8], b"FASRSB14");
        assert_eq!(&b[8..11], &[4, 0x02, 0x02], "row 2 = 4, OCP448, ties to even");
        assert_eq!(b[b.len() - 3], 0x18, "row 12: the layer design byte");
        assert_eq!(&b[b.len() - 2..], &8u16.to_le_bytes(), "row 13: n_g, u16 LE");
        let v3 = block().bytes();
        assert_eq!(&b[9..b.len() - 3], &v3[9..], "rows 3 to 11 are SB13's");
        assert_eq!(sb14_from_bytes(&b).unwrap(), (block(), 8));
        let plain = StatementBlock13 { llama3: None, ..block() };
        assert_eq!(sb14_from_bytes(&sb14_bytes(&plain, 1)).unwrap(), (plain, 1));
        assert_ne!(sb14_bytes(&block(), 1), sb14_bytes(&block(), 8), "n_g is bound");
    }

    #[test]
    fn sb14_decoder_refuses_non_canonical_blocks() {
        let b = sb14_bytes(&block(), 8);
        let bad = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut v = b.clone();
            f(&mut v);
            assert!(sb14_from_bytes(&v).is_err());
        };
        bad(&|v| v[7] = b'3'); // magic FASRSB13
        bad(&|v| v[8] = 3); // version byte
        bad(&|v| { let n = v.len(); v[n - 3] = 0x08; }); // design 0x08
        bad(&|v| { let n = v.len(); v[n - 3] = 0x00; }); // design absent
        bad(&|v| { let n = v.len(); v[n - 2] = 0; v[n - 1] = 0; }); // n_g = 0
        bad(&|v| v.push(0x00)); // trailing byte
        bad(&|v| {
            v.pop();
        }); // truncated
        bad(&|v| v[9] = 0x01); // grid PIERRE480 with tie even
        assert!(sb14_from_bytes(&block().bytes()).is_err(), "an SB13 block is not an SB14 block");
        let p480 = StatementBlock13 { fp8_grid: GRID_PIERRE480, fp8_tie: TIE_AWAY, ..block() };
        assert!(sb14_from_bytes(&sb14_bytes(&p480, 1)).is_err(), "PIERRE480 at version 4");
    }

    /// F-14 (author: Deepak Buddha): the M1 design `0x38` (`DESIGN_V14` plus
    /// the backward bit `0x20`) is a byte of its own, and every gate of the
    /// version of record refuses it: `allowed_at`, the statement screen and
    /// the `SB14` decoder at 4. `0x18` passes each gate (control). Versions 2
    /// and 3 refuse it too. The `SB14` decoder stays strict at every byte:
    /// the auditor's record always writes row 12 = `0x18`.
    #[test]
    fn the_m1_design_0x38_is_not_design_v14_and_is_refused_at_version_4() {
        let m1 = DESIGN_M1;
        assert_eq!((DESIGN_V14, m1, LD_BWD), (0x18, 0x38, 0x20));
        let known = LD_CAST | crate::statement_v13::LD_REQUANT | crate::statement_v13::LD_EXP | LD_FULL | LD_C2P;
        assert_eq!(LD_BWD & known, 0, "the backward bit is no forward design bit");
        assert_eq!(LayerDesign(DESIGN_V14).screen(), Ok(()));
        assert_eq!(LayerDesign(m1).screen(), Ok(()), "the screen is version-free; allowed_at gates 0x38");
        for bad in [LD_BWD, LD_FULL | LD_BWD, LD_C2P | LD_BWD, m1 | LD_CAST] {
            assert!(LayerDesign(bad).screen().is_err(), "bwd needs exactly full,c2p: {bad:#x}");
        }
        let ver = STMT_V14;
        assert!(LayerDesign(DESIGN_V14).allowed_at(ver).is_ok(), "control at {ver:#x}");
        assert_eq!(LayerDesign(m1).allowed_at(ver), Err(NAME_LAYER_DESIGN), "0x38 at {ver:#x}");
        assert_eq!(layer_design_refusal(ver, Some(LayerDesign(DESIGN_V14))), None);
        assert_eq!(layer_design_refusal(ver, Some(LayerDesign(m1))), Some(Refusal14::LayerDesign));
        assert!(screen(&Facts14 { design: Some(LayerDesign(m1)), ..honest() }).is_err());
        assert!(screen(&honest()).is_ok(), "control");
        for v in [STMT_V13, crate::statement_v13::STMT_V125] {
            assert!(LayerDesign(m1).allowed_at(v).is_err(), "0x38 at {v}");
        }
        let mut n = 0;
        for ver in [STMT_V14, crate::fasr_next::STMT_DEV, crate::fasr_next::STMT_DEV_C1B] {
            let honest = sb14_bytes_v(&block(), 1, ver);
            let at = honest.len() - 3;
            assert_eq!(honest[at], DESIGN_V14, "row 12");
            let mut b38 = honest.clone();
            b38[at] = m1;
            assert_ne!(b38, honest);
            assert_eq!(b38, sb14_bytes_vd(&block(), 1, ver, m1), "the design-aware builder writes row 12 only");
            assert!(sb14_from_bytes_for(&honest, ver).is_ok(), "control at {ver:#x}");
            assert!(sb14_from_bytes_for(&b38, ver).is_err(), "SB14 row 12 = 0x38 at {ver:#x}");
            n += 1;
        }
        assert_eq!(n, 3);
    }

    /// U1 (author: Deepak Buddha): the M1 design `0x38` is admitted at the
    /// DEV bytes 0xF4 and 0xF5: `allowed_at`, the version-4 refusal and the
    /// statement screen pass, and the design-aware `SB14` binds row 12 =
    /// `0x38`, so its digest differs from the `0x18` statement (only row 12
    /// moves). Version 4 at the same bytes refuses it (control).
    #[test]
    fn the_m1_design_0x38_is_admitted_at_0xf4_and_0xf5() {
        use crate::statement_v13::{first_absorb_any, first_absorb_any_design};
        let m1 = LayerDesign(DESIGN_M1);
        let mut n = 0;
        for ver in [crate::fasr_next::STMT_DEV, crate::fasr_next::STMT_DEV_C1B] {
            assert_eq!(m1.allowed_at(ver), Ok(()), "0x38 at {ver:#x}");
            assert_eq!(layer_design_refusal(ver, Some(m1)), None, "{ver:#x}");
            assert!(screen(&Facts14 { version: ver, design: Some(m1), ..honest() }).is_ok(), "{ver:#x}");
            let fwd = first_absorb_any(ver, Some(&block()), Some(1)).unwrap().unwrap();
            let bwd = first_absorb_any_design(ver, Some(&block()), Some(1), m1).unwrap().unwrap();
            let same = first_absorb_any_design(ver, Some(&block()), Some(1), LayerDesign(DESIGN_V14)).unwrap().unwrap();
            assert_eq!(same, fwd, "0x18 keeps its bytes");
            let diff: Vec<usize> = (0..fwd.len()).filter(|&i| fwd[i] != bwd[i]).collect();
            assert_eq!((fwd.len(), diff), (bwd.len(), vec![fwd.len() - 3]), "only row 12 moves");
            assert_eq!(bwd[bwd.len() - 3], DESIGN_M1);
            assert!(first_absorb_any_design(ver, None, Some(1), m1).is_err(), "no block");
            n += 1;
        }
        assert_eq!(n, 2);
        assert_eq!(m1.allowed_at(STMT_V14), Err(NAME_LAYER_DESIGN), "control: version 4");
        assert!(crate::statement_v13::first_absorb_any_design(STMT_V14, Some(&block()), Some(1), m1).is_err());
    }

    /// Author: Deepak Buddha. `DESIGN_M1_CHAIN = 0xB8` (`DESIGN_M1 | LD_CHAIN`)
    /// is refused at `STMT_V14` (0x04) and versions 2/3, admitted at DEV bytes
    /// 0xF4 and 0xF5 (including `sb14_from_bytes_for`), and writes SB14 row 12
    /// = 0xB8 distinct from both 0x38 and 0x18.
    #[test]
    fn the_m1_chain_design_0xb8_is_refused_at_v4_and_admitted_at_dev_bytes() {
        use crate::statement_v13::{first_absorb_any, first_absorb_any_design, STMT_V125};
        let chain = DESIGN_M1_CHAIN;
        let ld = LayerDesign(chain);
        assert_eq!((DESIGN_V14, DESIGN_M1, chain, LD_CHAIN), (0x18, 0x38, 0xB8, 0x80));
        let known = LD_CAST | crate::statement_v13::LD_REQUANT | crate::statement_v13::LD_EXP | LD_FULL | LD_C2P | LD_BWD;
        assert_eq!(LD_CHAIN & known, 0, "LD_CHAIN is disjoint from all lower design bits");
        assert_eq!(ld.screen(), Ok(()));
        assert_eq!(LayerDesign::from_bytes(&ld.bytes()).unwrap(), ld);
        for bad in [
            LD_CHAIN,
            LD_FULL | LD_CHAIN,
            LD_C2P | LD_CHAIN,
            DESIGN_V14 | LD_CHAIN,
            LD_BWD | LD_CHAIN,
            chain | crate::statement_v13::LD_REQUANT,
            chain | crate::statement_v13::LD_EXP,
        ] {
            assert!(LayerDesign(bad).screen().is_err(), "chain needs exactly full,c2p,bwd: {bad:#x}");
            assert!(LayerDesign::from_bytes(&LayerDesign(bad).bytes()).is_err(), "wire screen: {bad:#x}");
        }

        // Refused at STMT_V14 (0x04) and below.
        assert_eq!(ld.allowed_at(STMT_V14), Err(NAME_LAYER_DESIGN), "0xB8 at version 4");
        assert_eq!(layer_design_refusal(STMT_V14, Some(ld)), Some(Refusal14::LayerDesign));
        assert!(screen(&Facts14 { design: Some(ld), ..honest() }).is_err());
        assert!(first_absorb_any_design(STMT_V14, Some(&block()), Some(1), ld).is_err());
        let b_v4 = sb14_bytes_vd(&block(), 1, STMT_V14, chain);
        assert!(sb14_from_bytes_for(&b_v4, STMT_V14).is_err(), "SB14 0xB8 refused at 0x04");
        assert!(sb14_from_bytes(&b_v4).is_err(), "sb14_from_bytes refuses 0xB8 at 0x04");
        for v in [STMT_V13, STMT_V125] {
            assert_eq!(ld.allowed_at(v), Err(NAME_LAYER_DESIGN), "0xB8 at version {v}");
        }
        // Control: 0x18 still admitted at STMT_V14.
        assert_eq!(LayerDesign(DESIGN_V14).allowed_at(STMT_V14), Ok(()));
        assert!(sb14_from_bytes_for(&sb14_bytes_v(&block(), 1, STMT_V14), STMT_V14).is_ok());

        // Admitted at DEV bytes 0xF4 and 0xF5, with SB14 row 12 = 0xB8 distinct from 0x38 and 0x18.
        let mut admitted = 0usize;
        for ver in [crate::fasr_next::STMT_DEV, crate::fasr_next::STMT_DEV_C1B] {
            assert_eq!(ld.allowed_at(ver), Ok(()), "0xB8 at {ver:#x}");
            assert_eq!(layer_design_refusal(ver, Some(ld)), None, "{ver:#x}");
            assert!(screen(&Facts14 { version: ver, design: Some(ld), ..honest() }).is_ok(), "{ver:#x}");
            let b18 = first_absorb_any(ver, Some(&block()), Some(1)).unwrap().unwrap();
            let b38 = first_absorb_any_design(ver, Some(&block()), Some(1), LayerDesign(DESIGN_M1)).unwrap().unwrap();
            let bb8 = first_absorb_any_design(ver, Some(&block()), Some(1), ld).unwrap().unwrap();
            assert_eq!(bb8, sb14_bytes_vd(&block(), 1, ver, DESIGN_M1_CHAIN));
            let row12 = bb8.len() - 3;
            assert_eq!((b18[row12], b38[row12], bb8[row12]), (0x18, 0x38, 0xB8));
            assert_ne!(bb8, b38, "0xB8 SB14 differs from 0x38");
            assert_ne!(bb8, b18, "0xB8 SB14 differs from 0x18");
            let diff_18: Vec<usize> = (0..b18.len()).filter(|&i| b18[i] != bb8[i]).collect();
            let diff_38: Vec<usize> = (0..b38.len()).filter(|&i| b38[i] != bb8[i]).collect();
            assert_eq!(diff_18, vec![row12], "only row 12 moves vs 0x18");
            assert_eq!(diff_38, vec![row12], "only row 12 moves vs 0x38");
            assert_eq!(sb14_from_bytes_for(&bb8, ver).unwrap(), (block(), 1), "sb14_from_bytes_for admits 0xB8 at {ver:#x}");
            assert!(first_absorb_any_design(ver, None, Some(1), ld).is_err(), "no block");
            admitted += 1;
        }
        assert_eq!(admitted, 2);
    }

    /// Author: Deepak Buddha. The declared-frac bytes `0xB9` and `0xF9` reuse
    /// bit 0 (`LD_CAST`) and are admitted only as exact bytes at DEV bytes 0xF4
    /// and 0xF5; `0x39` and every other stray low bit stay refused.
    #[test]
    fn the_declared_frac_designs_0xb9_0xf9_are_exact_bytes_at_dev_only() {
        use crate::fasr_next::{DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED, STMT_DEV, STMT_DEV_C1B};
        use crate::statement_v13::{first_absorb_any_design, LD_REQUANT, STMT_V125};
        let mut admitted = 0usize;
        for (d, base) in [(DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_CHAIN), (DESIGN_M1_STEP_DECLARED, DESIGN_M1_STEP)] {
            let ld = LayerDesign(d);
            assert_eq!(d, base | LD_CAST);
            assert_eq!(ld.screen(), Ok(()));
            assert_eq!(LayerDesign::from_bytes(&ld.bytes()).unwrap(), ld);
            assert_eq!(ld.allowed_at(STMT_V14), Err(NAME_LAYER_DESIGN), "{d:#x} at version 4");
            assert_eq!(layer_design_refusal(STMT_V14, Some(ld)), Some(Refusal14::LayerDesign));
            for v in [STMT_V13, STMT_V125] {
                assert_eq!(ld.allowed_at(v), Err(NAME_LAYER_DESIGN), "{d:#x} at version {v}");
            }
            let b_v4 = sb14_bytes_vd(&block(), 1, STMT_V14, d);
            assert!(sb14_from_bytes_for(&b_v4, STMT_V14).is_err(), "SB14 {d:#x} refused at 0x04");
            for ver in [STMT_DEV, STMT_DEV_C1B] {
                assert_eq!(ld.allowed_at(ver), Ok(()), "{d:#x} at {ver:#x}");
                assert_eq!(layer_design_refusal(ver, Some(ld)), None, "{d:#x} at {ver:#x}");
                let b = first_absorb_any_design(ver, Some(&block()), Some(1), ld).unwrap().unwrap();
                let bb = first_absorb_any_design(ver, Some(&block()), Some(1), LayerDesign(base)).unwrap().unwrap();
                let row12 = b.len() - 3;
                assert_eq!((b[row12], bb[row12]), (d, base));
                let diff: Vec<usize> = (0..b.len()).filter(|&i| b[i] != bb[i]).collect();
                assert_eq!(diff, vec![row12], "only row 12 moves vs {base:#x}");
                assert_eq!(sb14_from_bytes_for(&b, ver).unwrap(), (block(), 1), "{d:#x} at {ver:#x}");
                admitted += 1;
            }
        }
        assert_eq!(admitted, 4);
        let stray = [DESIGN_M1 | LD_CAST, LD_FULL | LD_CAST, DESIGN_V14 | LD_CAST, DESIGN_M1_CHAIN_DECLARED | LD_REQUANT, DESIGN_M1_STEP_DECLARED | LD_REQUANT];
        for bad in stray {
            assert!(LayerDesign(bad).screen().is_err(), "stray low bit {bad:#x}");
            for ver in [STMT_DEV, STMT_DEV_C1B] {
                assert!(LayerDesign(bad).allowed_at(ver).is_err(), "{bad:#x} at {ver:#x}");
            }
        }
    }

    /// Author: Deepak Buddha. All 65,536 (design, version) pairs: at version 4
    /// exactly 0x18 and, at DEV bytes only, the 5 training designs pass; no
    /// training design passes at any other version; SB14 decode agrees.
    #[test]
    fn design_by_version_sweep_admits_only_the_listed_pairs() {
        use crate::fasr_next::{
            base_version, is_m1_chain_design, is_m1_step_design, is_part_f, DESIGN_M1_CHAIN_DECLARED,
            DESIGN_M1_STEP_DECLARED, STMT_DEV, STMT_DEV_C1B,
        };
        let train = [DESIGN_M1, DESIGN_M1_CHAIN, DESIGN_M1_STEP, DESIGN_M1_CHAIN_DECLARED, DESIGN_M1_STEP_DECLARED];
        let (mut checked, mut admitted) = (0usize, 0usize);
        for v in 0..=255u8 {
            for d in 0..=255u8 {
                let ok = LayerDesign(d).allowed_at(v).is_ok();
                if base_version(v) == STMT_V14 {
                    let want = d == DESIGN_V14 || (train.contains(&d) && is_part_f(v));
                    assert_eq!(ok, want, "allowed_at {d:#x} at {v:#x}");
                    admitted += usize::from(ok);
                } else if train.contains(&d) {
                    assert!(!ok, "training design {d:#x} at {v:#x}");
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 65_536);
        assert_eq!(admitted, 1 + 2 * 6, "0x18 at 0x04, 0xF4, 0xF5 plus 5 designs at 2 DEV bytes");
        for v in [STMT_V14, STMT_DEV, STMT_DEV_C1B] {
            for d in 0..=255u8 {
                let ok = sb14_from_bytes_for(&sb14_bytes_vd(&block(), 1, v, d), v).is_ok();
                let want = d == DESIGN_V14 || ((is_m1_chain_design(d) || is_m1_step_design(d)) && is_part_f(v));
                assert_eq!(ok, want, "sb14 {d:#x} at {v:#x}");
            }
        }
    }

    /// Author: Deepak Buddha. `DESIGN_M1_STEP = 0xF8` (`DESIGN_M1_CHAIN | LD_OPT`)
    /// is refused at `STMT_V14` (0x04) and versions 2/3, refuses invalid `LD_OPT`
    /// bit combinations, is admitted at DEV bytes 0xF4 and 0xF5 (including
    /// `sb14_from_bytes_for`), and writes SB14 row 12 = 0xF8 distinct from
    /// 0x18, 0x38 and 0xB8.
    #[test]
    fn the_m1_step_design_0xf8_is_refused_at_v4_and_admitted_at_dev_bytes() {
        use crate::statement_v13::{first_absorb_any, first_absorb_any_design, STMT_V125};
        let step = DESIGN_M1_STEP;
        let ld = LayerDesign(step);
        assert_eq!((DESIGN_V14, DESIGN_M1, DESIGN_M1_CHAIN, step, LD_OPT), (0x18, 0x38, 0xB8, 0xF8, 0x40));
        let lower = LD_CAST
            | crate::statement_v13::LD_REQUANT
            | crate::statement_v13::LD_EXP
            | LD_FULL
            | LD_C2P
            | LD_BWD
            | LD_CHAIN;
        assert_eq!(LD_OPT & lower, 0, "LD_OPT is disjoint from all other design bits");
        assert_eq!(ld.screen(), Ok(()));
        assert_eq!(LayerDesign::from_bytes(&ld.bytes()).unwrap(), ld);

        // Invalid LD_OPT bit combinations (without DESIGN_M1_CHAIN or with stray low bits).
        let mut bad_count = 0usize;
        for bad in [
            LD_OPT,
            LD_FULL | LD_OPT,
            LD_C2P | LD_OPT,
            DESIGN_V14 | LD_OPT,
            DESIGN_M1 | LD_OPT,
            LD_BWD | LD_OPT,
            LD_CHAIN | LD_OPT,
            LD_FULL | LD_CHAIN | LD_OPT,
            step | crate::statement_v13::LD_REQUANT,
            step | crate::statement_v13::LD_EXP,
        ] {
            assert!(LayerDesign(bad).screen().is_err(), "opt needs exactly DESIGN_M1_CHAIN: {bad:#x}");
            assert!(LayerDesign::from_bytes(&LayerDesign(bad).bytes()).is_err(), "wire screen: {bad:#x}");
            bad_count += 1;
        }
        assert_eq!(bad_count, 10);

        // Refused at STMT_V14 (0x04) and versions 2/3.
        assert_eq!(ld.allowed_at(STMT_V14), Err(NAME_LAYER_DESIGN), "0xF8 at version 4");
        assert_eq!(layer_design_refusal(STMT_V14, Some(ld)), Some(Refusal14::LayerDesign));
        assert!(screen(&Facts14 { design: Some(ld), ..honest() }).is_err());
        assert!(first_absorb_any_design(STMT_V14, Some(&block()), Some(1), ld).is_err());
        let b_v4 = sb14_bytes_vd(&block(), 1, STMT_V14, step);
        assert!(sb14_from_bytes_for(&b_v4, STMT_V14).is_err(), "SB14 0xF8 refused at 0x04");
        assert!(sb14_from_bytes(&b_v4).is_err(), "sb14_from_bytes refuses 0xF8 at 0x04");
        for v in [STMT_V13, STMT_V125] {
            assert_eq!(ld.allowed_at(v), Err(NAME_LAYER_DESIGN), "0xF8 at version {v}");
        }

        // Admitted at DEV bytes 0xF4 and 0xF5 with SB14 row 12 distinct across 0x18/0x38/0xB8/0xF8.
        let mut admitted = 0usize;
        for ver in [crate::fasr_next::STMT_DEV, crate::fasr_next::STMT_DEV_C1B] {
            assert_eq!(ld.allowed_at(ver), Ok(()), "0xF8 at {ver:#x}");
            assert_eq!(layer_design_refusal(ver, Some(ld)), None, "{ver:#x}");
            assert!(screen(&Facts14 { version: ver, design: Some(ld), ..honest() }).is_ok(), "{ver:#x}");
            let b18 = first_absorb_any(ver, Some(&block()), Some(1)).unwrap().unwrap();
            let b38 = first_absorb_any_design(ver, Some(&block()), Some(1), LayerDesign(DESIGN_M1)).unwrap().unwrap();
            let bb8 = first_absorb_any_design(ver, Some(&block()), Some(1), LayerDesign(DESIGN_M1_CHAIN)).unwrap().unwrap();
            let bf8 = first_absorb_any_design(ver, Some(&block()), Some(1), ld).unwrap().unwrap();
            assert_eq!(bf8, sb14_bytes_vd(&block(), 1, ver, DESIGN_M1_STEP));
            let row12 = bf8.len() - 3;
            assert_eq!((b18[row12], b38[row12], bb8[row12], bf8[row12]), (0x18, 0x38, 0xB8, 0xF8));
            for (other, label) in [(&b18, "0x18"), (&b38, "0x38"), (&bb8, "0xB8")] {
                assert_ne!(&bf8, other, "0xF8 SB14 differs from {label}");
                let diff: Vec<usize> = (0..other.len()).filter(|&i| other[i] != bf8[i]).collect();
                assert_eq!(diff, vec![row12], "only row 12 moves vs {label}");
            }
            assert_eq!(sb14_from_bytes_for(&bf8, ver).unwrap(), (block(), 1), "sb14_from_bytes_for admits 0xF8 at {ver:#x}");
            assert!(first_absorb_any_design(ver, None, Some(1), ld).is_err(), "no block");
            admitted += 1;
        }
        assert_eq!(admitted, 2);
    }

    /// Author: Deepak Buddha. `FASROR14` (`RootKind::OptState`, `DOMAIN_OPT = 0xC200_0008`)
    /// encodes, decodes, shares one record representation for `OR14_in` and `OR14_out`,
    /// and refuses tampered magic, domain, shape, mode, or framing bytes.
    #[test]
    fn fasror14_root_record_encodes_decodes_and_refuses_tampers() {
        assert_eq!(OR14_MAGIC, b"FASROR14");
        assert_eq!(DOMAIN_OPT, 0xC200_0008);
        let or7 = RootRecord { kind: RootKind::OptState, root: [0x5E; 32], log_n: 26, log_m: 6, mode: MODE_7 };
        let b = or7.bytes();
        assert_eq!(b.len(), ROOT_RECORD_LEN);
        assert_eq!(&b[..8], b"FASROR14");
        assert_eq!(&b[8..12], &[0x08, 0x00, 0x00, 0xC2], "tree_domain 0xC2000008 LE");
        assert_eq!(&b[12..44], &[0x5E; 32]);
        assert_eq!(&b[44..48], &26u32.to_le_bytes());
        assert_eq!(&b[48..52], &6u32.to_le_bytes());
        assert_eq!(b[52], MODE_7);
        assert_eq!(RootRecord::from_bytes(&b).unwrap(), or7);

        let or0 = RootRecord { mode: MODE_OPEN, ..or7 };
        assert_eq!(RootRecord::from_bytes(&or0.bytes()).unwrap(), or0);

        let mut refused = 0usize;
        let tampers: [&dyn Fn(&mut Vec<u8>); 10] = [
            &|v| v[5] = b'M', // wrong magic byte
            &|v| v[8] = 0x09, // oracle-9 domain rejected (OR14_out must share 0xC2000008)
            &|v| v[8] = 0x05, // model domain under FASROR14
            &|v| v[11] = 0xC3, // domain high byte tamper
            &|v| v[52] = 3, // mode 3 refused
            &|v| v[52] = 1, // mode 1 refused
            &|v| v[48] = 9, // log_m > 8
            &|v| { v[44] = 5; v[48] = 6; }, // log_n < log_m
            &|v| v.push(0), // trailing byte
            &|v| { v.pop(); }, // truncated
        ];
        for f in tampers {
            let mut v = b.clone();
            f(&mut v);
            assert!(RootRecord::from_bytes(&v).is_err());
            refused += 1;
        }
        assert_eq!(refused, 10);
        // Cross-kind and OptState root mismatch refusal checks in both open and hiding modes.
        let mr = RootRecord { kind: RootKind::Model, ..or7 };
        let br = RootRecord { kind: RootKind::Boundary, ..or7 };
        assert_eq!(root_record_refusal(&or7, &or7), None);
        assert_eq!(root_record_refusal(&or0, &or0), None);
        assert_eq!(root_record_refusal(&or7, &mr), Some(Refusal14::RootFields));
        assert_eq!(root_record_refusal(&or7, &br), Some(Refusal14::RootFields));
        let mut flipped7 = or7.root;
        flipped7[0] ^= 1;
        assert_eq!(root_record_refusal(&or7, &RootRecord { root: flipped7, ..or7 }), Some(Refusal14::OptStateRoot));
        let mut flipped0 = or0.root;
        flipped0[31] ^= 0x80;
        assert_eq!(root_record_refusal(&or0, &RootRecord { root: flipped0, ..or0 }), Some(Refusal14::OptStateRoot));
        assert_eq!(Refusal14::OptStateRoot.name(), NAME_OPT_STATE_ROOT);
        assert_eq!(Refusal14::OptStateRoot.site(), "Statement");
    }

    #[test]
    fn version_4_first_absorb_field_and_record() {
        use crate::statement_v13::first_absorb_v14;
        assert_eq!(first_absorb_v14(Some(&block()), Some(8)), Ok(Some(sb14_bytes(&block(), 8))));
        assert_ne!(first_absorb_v14(Some(&block()), Some(8)).unwrap(), first_absorb(STMT_V13, Some(&block())).unwrap());
        assert!(first_absorb_v14(None, Some(8)).is_err() && first_absorb_v14(Some(&block()), None).is_err());
        assert!(first_absorb_v14(Some(&block()), Some(0)).is_err());
        assert!(first_absorb(STMT_V14, Some(&block())).is_err(), "version 4 does not take the SB13 path");
        let p480 = StatementBlock13 { fp8_grid: GRID_PIERRE480, fp8_tie: TIE_AWAY, ..block() };
        assert!(first_absorb_v14(Some(&p480), Some(8)).is_err());
        assert!(field_allowed(STMT_V14, FIELD_GL3) && !field_allowed(STMT_V14, FIELD_GL2));
        let v4 = StatementVersion { stmt_version: STMT_V14, field_id: FIELD_GL3, sb13: Some(block()), n_g: Some(8) };
        assert_eq!(StatementVersion::from_bytes(&v4.bytes()).unwrap(), v4);
        let gl2 = StatementVersion { field_id: FIELD_GL2, ..v4.clone() };
        assert!(StatementVersion::from_bytes(&gl2.bytes()).is_err(), "GF(p^2) at version 4");
        // A version-3 block under a version-4 record, and the reverse, do not decode.
        let mut mix = v4.bytes();
        mix.splice(14.., block().bytes());
        assert!(StatementVersion::from_bytes(&mix).is_err(), "SB13 under version 4");
        let v3 = StatementVersion { stmt_version: STMT_V13, field_id: FIELD_GL3, sb13: Some(block()), n_g: None };
        let mut mix = v3.bytes();
        mix.splice(14.., sb14_bytes(&block(), 1));
        assert!(StatementVersion::from_bytes(&mix).is_err(), "SB14 under version 3");
        assert_eq!(StatementVersion::from_bytes(&v3.bytes()).unwrap(), v3, "version 3 bytes stay");
        let v2 = StatementVersion { stmt_version: STMT_V125, ..StatementVersion::v125() };
        assert_eq!(StatementVersion::from_bytes(&v2.bytes()).unwrap(), v2);
    }

    #[test]
    fn the_port_verifier_admits_version_4_in_the_build_field() {
        let v4 = StatementVersion { stmt_version: STMT_V14, field_id: FIELD_GL3, sb13: Some(block()), n_g: Some(8) };
        assert!(v4.screen().is_ok());
        assert_eq!(v4.port_ok().is_ok(), FIELD_BUILD == FIELD_GL3, "version 4 is GF(p^3) only");
        let v3 = StatementVersion { stmt_version: STMT_V13, field_id: FIELD_BUILD, sb13: Some(block()), n_g: None };
        assert!(v3.port_ok().is_ok(), "the honest twin: version 3 on the port");
    }

    #[test]
    fn root_records_layout_round_trip_and_refusals() {
        let m = rec(RootKind::Model, 0xAB, MODE_OPEN);
        let b = m.bytes();
        assert_eq!(b.len(), ROOT_RECORD_LEN);
        assert_eq!(&b[..8], b"FASRMR14");
        assert_eq!(&b[8..12], &[0x05, 0x00, 0x00, 0xC2], "tree_domain 0xC2000005 LE");
        assert_eq!(&b[12..44], &[0xAB; 32]);
        assert_eq!(&b[44..48], &31u32.to_le_bytes());
        assert_eq!(&b[48..52], &6u32.to_le_bytes());
        assert_eq!(b[52], 0);
        assert_eq!(RootRecord::from_bytes(&b).unwrap(), m);
        let br = rec(RootKind::Boundary, 0xCD, MODE_7);
        let bb = br.bytes();
        assert_eq!((&bb[..8], &bb[8..12]), (&b"FASRBR14"[..], &[0x06, 0, 0, 0xC2][..]));
        assert_eq!(RootRecord::from_bytes(&bb).unwrap(), br);
        let bad = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut v = b.clone();
            f(&mut v);
            assert!(RootRecord::from_bytes(&v).is_err());
        };
        bad(&|v| v[11] = 0xC3); // domain
        bad(&|v| v[8] = 0x06); // boundary domain under the model magic
        bad(&|v| v[52] = 3); // mode 3 is not legal at version 4
        bad(&|v| v[48] = 9); // log_m 9
        bad(&|v| v.push(0));
        bad(&|v| {
            v.pop();
        });
        assert!(RootRecord::from_bytes(&b[..52]).is_err());
    }

    #[test]
    fn model_root_refusal_by_name_with_honest_twin() {
        let pin = rec(RootKind::Model, 1, MODE_OPEN);
        assert_eq!(root_record_refusal(&pin, &pin), None, "the honest twin");
        let other = rec(RootKind::Model, 2, MODE_OPEN);
        assert_eq!(root_record_refusal(&pin, &other), Some(Refusal14::ModelRoot));
        let mut one = pin.root;
        one[31] ^= 1;
        assert_eq!(root_record_refusal(&pin, &RootRecord { root: one, ..pin }), Some(Refusal14::ModelRoot));
        let shape = RootRecord { log_m: 5, ..pin };
        assert_eq!(root_record_refusal(&pin, &shape), Some(Refusal14::RootFields));
        let mode7 = RootRecord { mode: MODE_7, ..pin };
        assert_eq!(root_record_refusal(&pin, &mode7), Some(Refusal14::RootFields));
        // Mode 7: the prover's own root, only the fields are pinned.
        let p7 = rec(RootKind::Model, 1, MODE_7);
        assert_eq!(root_record_refusal(&p7, &rec(RootKind::Model, 9, MODE_7)), None);
        assert_eq!(Refusal14::ModelRoot.name(), "model root differs from the statement");
        assert_eq!(Refusal14::ModelRoot.site(), "Statement");
        assert_eq!(Refusal14::RootFields.name(), "root record fields differ from the statement");
        assert_eq!(Refusal14::RootFields.site(), "Statement");
        assert_eq!(Refusal14::RootFields.line(), "REFUSED root record fields differ from the statement (site Statement)");
    }

    fn honest() -> Facts14 {
        Facts14 {
            version: STMT_V14,
            design: Some(LayerDesign(DESIGN_V14)),
            hiding: HidingPolicy::OPEN,
            token_ids: true,
            n_g: 1,
            layers: 16,
            c2p_mode: MODE_OPEN,
            silu: SiluArmFacts::default(),
            port_ligero: false,
        }
    }

    #[test]
    fn schedule_refusals_by_name_with_honest_twins() {
        let h = honest();
        for (n, l) in [(1u16, 16u32), (2, 16), (8, 16), (16, 16), (1, 1)] {
            assert_eq!(screen(&Facts14 { n_g: n, layers: l, ..h }), Ok(()), "n_g {n} of {l} layers");
        }
        for (what, n, l) in [("zero", 0u16, 16u32), ("not a divisor", 3, 16), ("above L", 32, 16), ("5 of 16", 5, 16)] {
            let f = Facts14 { n_g: n, layers: l, ..h };
            assert_eq!(screen(&f), Err(Refusal14::Schedule), "{what}");
        }
        assert_eq!(Refusal14::Schedule.name(), "C2' schedule differs from the statement");
        assert_eq!(header_schedule_refusal(STMT_V14, 8, 8), None);
        assert_eq!(header_schedule_refusal(STMT_V14, 8, 1), Some(Refusal14::Schedule));
        assert_eq!(header_schedule_refusal(STMT_V13, 8, 1), None, "not at version 3");
        // n_g > 1 in a hiding mode.
        let hid = |n, m| Facts14 { n_g: n, c2p_mode: m, ..h };
        assert_eq!(screen(&hid(1, MODE_7)), Ok(()), "hiding rows keep n_g = 1");
        assert_eq!(screen(&hid(8, MODE_OPEN)), Ok(()), "n_g > 1 in mode 0");
        assert_eq!(screen(&hid(8, MODE_7)), Ok(()), "n_g > 1 in mode 7 is allowed (H1-ZK-D)");
        for m in [2u8, 4, 5, 6] {
            assert_eq!(screen(&hid(2, m)), Err(Refusal14::ScheduleHiding), "mode {m}, n_g 2");
            assert_eq!(screen(&hid(1, m)), Ok(()), "mode {m} with n_g 1 is the T1 byte check's");
        }
        // Modes 3 and 1 are refused by name for every n_g, before the schedule-hiding row.
        for n in [1u16, 2, 4, 8, 16] {
            assert_eq!(screen(&hid(n, 3)), Err(Refusal14::Mode3), "mode 3, n_g {n}");
            assert_eq!(screen(&hid(n, 1)), Err(Refusal14::Mode1), "mode 1, n_g {n}");
            assert_eq!(screen(&hid(n, MODE_7)), Ok(()), "honest twin: mode 7, n_g {n}");
            assert_eq!(screen(&hid(n, MODE_OPEN)), Ok(()), "honest twin: mode 0, n_g {n}");
        }
        assert_eq!(mode_refusal(STMT_V13, 3), None, "mode 3 stays in force at version 3");
        assert_eq!(Refusal14::Mode3.line(), "REFUSED mode 3 at statement version 4 (site Statement)");
        assert_eq!(Refusal14::Mode1.line(), "REFUSED mode 1 at statement version 4 (site Statement)");
        assert_eq!(Refusal14::ScheduleHiding.name(), "C2' schedule not allowed in a hiding mode");
        assert_eq!(Refusal14::Schedule.site(), "Statement");
    }

    #[test]
    fn each_version_4_refusal_names_itself_and_its_honest_twin_accepts() {
        assert_eq!(screen(&honest()), Ok(()), "the honest twin of every row");
        let cases: [(&str, Facts14, Refusal14); 15] = [
            ("silu port lookup", Facts14 { silu: SiluArmFacts { port_lookup: true, ..Default::default() }, ..honest() }, Refusal14::SiluArm),
            ("silu gate logup v2", Facts14 { silu: SiluArmFacts { gate_logup_v2: true, ..Default::default() }, ..honest() }, Refusal14::SiluArm),
            ("silu public gate table", Facts14 { silu: SiluArmFacts { public_gate_table: true, ..Default::default() }, ..honest() }, Refusal14::SiluArm),
            ("silu anchor", Facts14 { silu: SiluArmFacts { anchor: true, ..Default::default() }, ..honest() }, Refusal14::SiluArm),
            ("silu VAL claim at mlp.gate", Facts14 { silu: SiluArmFacts { val_claim_gate: true, ..Default::default() }, ..honest() }, Refusal14::SiluArm),
            ("port ligero", Facts14 { port_ligero: true, ..honest() }, Refusal14::PortLigero),
            ("design 0x08", Facts14 { design: Some(LayerDesign(LD_FULL)), ..honest() }, Refusal14::LayerDesign),
            ("design port", Facts14 { design: None, ..honest() }, Refusal14::LayerDesign),
            ("design 0x01", Facts14 { design: Some(LayerDesign(LD_CAST)), ..honest() }, Refusal14::LayerDesign),
            ("private prompt, policy 0x00 (v1.4.5 rev 2, Y5)", Facts14 { token_ids: false, ..honest() }, Refusal14::PrivatePrompt),
            ("private prompt, weights bit", Facts14 { hiding: HidingPolicy(0x01), token_ids: false, ..honest() }, Refusal14::PrivatePrompt),
            ("private prompt, weights + x0", Facts14 { hiding: HidingPolicy(0x03), token_ids: false, ..honest() }, Refusal14::PrivatePrompt),
            ("private prompt, weights + acts", Facts14 { hiding: HidingPolicy(0x05), token_ids: false, ..honest() }, Refusal14::PrivatePrompt),
            ("design wins over ligero", Facts14 { design: None, port_ligero: true, ..honest() }, Refusal14::LayerDesign),
            ("prompt wins over silu", Facts14 { hiding: HidingPolicy(1), token_ids: false, silu: SiluArmFacts { anchor: true, ..Default::default() }, ..honest() }, Refusal14::PrivatePrompt),
        ];
        for (what, f, want) in cases {
            let got = screen(&f);
            assert_eq!(got, Err(want), "{what}");
            let line = want.line();
            assert!(line.starts_with("REFUSED ") && line.ends_with("(site Statement)"), "{line}");
        }
        assert_eq!(Refusal14::PrivatePrompt.name(), "private-prompt arm at statement version 4");
        assert_eq!(Refusal14::PortLigero.name(), "port Ligero at statement version 4");
        assert_eq!(Refusal14::LayerDesign.name(), "layer design not allowed at statement version 4");
        assert_eq!(Refusal14::SiluArm.name(), "SiLU arm mismatch");
    }

    #[test]
    fn private_prompt_companions_are_not_refused_by_that_row() {
        let open = Facts14 { hiding: HidingPolicy::OPEN, token_ids: false, ..honest() };
        assert_eq!(screen(&open), Err(Refusal14::PrivatePrompt), "policy 0x00, no token ids: refused since v1.4.5 rev 2");
        assert_eq!(screen(&Facts14 { token_ids: true, ..open }), Ok(()), "the honest twin: ids present");
        let private = Facts14 { hiding: HidingPolicy(0x07), token_ids: true, ..honest() };
        assert_eq!(screen_with_block(&private, &[0; 32]), Ok(()), "private weights with token ids, row 6 zero");
        // Erratum 9: the other policy bytes were companions of v1 of the KAT; now they have their own name.
        for b in [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06] {
            let f = Facts14 { hiding: HidingPolicy(b), token_ids: true, ..honest() };
            assert_eq!(screen(&f), Err(Refusal14::PolicyByte), "policy byte {b:#04x}");
        }
        assert_eq!(policy_byte_refusal(STMT_V13, HidingPolicy(0x01)), None, "version 3 keeps its policies");
    }

    #[test]
    fn erratum_8_and_9_refusals_by_name_with_honest_twins() {
        let ok = |hiding: u8, row6: [u8; 32]| screen_with_block(&Facts14 { hiding: HidingPolicy(hiding), ..honest() }, &row6);
        // Erratum 8: row 6 is 32 zero bytes under private weights, at every byte position.
        assert_eq!(ok(0x07, [0; 32]), Ok(()), "honest twin");
        for i in [0usize, 1, 15, 31] {
            let mut r = [0u8; 32];
            r[i] = 1;
            assert_eq!(ok(0x07, r), Err(Refusal14::WeightHash), "byte {i}");
        }
        assert_eq!(ok(0x00, [0x5A; 32]), Ok(()), "the open profile keeps its hash");
        assert_eq!(ok(0x00, [0; 32]), Ok(()), "and may hold zeros");
        assert_eq!(Refusal14::WeightHash.name(), "weight-file hash in a private-weights statement");
        assert_eq!(weight_hash_refusal(STMT_V13, HidingPolicy(0x07), &[1; 32]), None, "version 3 unchanged");
        // Erratum 9: only 0x00 and 0x07.
        for b in 0u16..=255 {
            let want = if b == 0 || b == 7 { None } else { Some(Refusal14::PolicyByte) };
            assert_eq!(policy_byte_refusal(STMT_V14, HidingPolicy(b as u8)), want, "byte {b:#04x}");
        }
        assert_eq!(Refusal14::PolicyByte.line(), "REFUSED hiding policy not allowed at statement version 4 (site Statement)");
        // Order: private-prompt first, then policy byte, then weight hash, then the rest.
        let both = Facts14 { hiding: HidingPolicy(0x03), ..honest() };
        assert_eq!(screen_with_block(&both, &[1; 32]), Err(Refusal14::PolicyByte));
        let wh = Facts14 { hiding: HidingPolicy(0x07), n_g: 3, ..honest() };
        assert_eq!(screen_with_block(&wh, &[1; 32]), Err(Refusal14::WeightHash), "before the schedule row");
        assert_eq!(screen_with_block(&wh, &[0; 32]), Err(Refusal14::Schedule), "then the schedule row");
        // screen alone has the policy byte too (no row 6 to read).
        assert_eq!(screen(&both), Err(Refusal14::PolicyByte));
    }

    #[test]
    fn version_2_and_3_rows_do_not_fire_and_the_v3_silu_clause_does() {
        let loud = Facts14 {
            design: None,
            hiding: HidingPolicy(1),
            token_ids: false,
            n_g: 0,
            silu: SiluArmFacts { port_lookup: true, anchor: true, ..Default::default() },
            port_ligero: true,
            ..honest()
        };
        for v in [STMT_V125, STMT_V13] {
            assert_eq!(screen(&Facts14 { version: v, ..loud }), Ok(()), "version {v}");
        }
        let rh = SiluArmFacts { rh_claim: true, ..Default::default() };
        let v3 = |s| Facts14 { version: STMT_V13, silu: s, ..honest() };
        assert_eq!(screen(&v3(rh)), Err(Refusal14::SiluArm), "r_h claim, no port lookup");
        let with_lookup = SiluArmFacts { rh_claim: true, port_lookup: true, ..Default::default() };
        assert_eq!(screen(&v3(with_lookup)), Ok(()), "the honest twin: a port lookup is present");
        assert_eq!(screen(&v3(SiluArmFacts::default())), Ok(()));
    }

    #[test]
    fn c2p_main_frame_is_the_id_form_and_refuses_layer_256() {
        let root = [7u8; 32];
        let base = 0xC200_0001;
        let f = |l| c2p_main_frame(base, l, &root, 31, 6).unwrap();
        assert_eq!(f(0).len(), 44);
        assert_eq!(&f(0)[..4], &base.to_le_bytes(), "layer 0 is the constant");
        assert_eq!(&f(1)[..4], &0xC200_0101u32.to_le_bytes());
        assert_eq!(&f(15)[..4], &0xC200_0F01u32.to_le_bytes());
        assert_eq!(&f(255)[..4], &0xC200_FF01u32.to_le_bytes());
        let ids: Vec<_> = (0..256).map(|l| c2p_main_id(base, l).unwrap()).collect();
        let mut u = ids.clone();
        u.sort();
        u.dedup();
        assert_eq!(u.len(), 256, "injective over l");
        assert_eq!(c2p_main_frame(base, 256, &root, 31, 6), Err(Refusal14::LayerIndex));
        assert_eq!(c2p_main_id(base, 1 << 24), Err(Refusal14::LayerIndex));
        assert_eq!(layer_index_refusal(STMT_V14, 256), None);
        assert_eq!(layer_index_refusal(STMT_V14, 257), Some(Refusal14::LayerIndex));
        assert_eq!(layer_index_refusal(STMT_V13, 257), Some(Refusal14::LayerIndex), "versions 3 and 4");
        assert_eq!(layer_index_refusal(STMT_V13, 256), None);
        assert_eq!(layer_index_refusal(STMT_V125, 257), None);
        assert_eq!(Refusal14::LayerIndex.name(), "layer index above 255 in the C2' main frame");
        assert_eq!(Refusal14::LayerIndex.site(), "Statement");
    }

    #[test]
    fn layer_design_record_at_version_4() {
        let full = LayerDesign(LD_FULL);
        let c2p = LayerDesign(LD_FULL | LD_C2P);
        assert_eq!(c2p.allowed_at(STMT_V14), Ok(()));
        for d in [full, LayerDesign::PORT, LayerDesign(LD_CAST), LayerDesign(0x1F)] {
            assert_eq!(d.allowed_at(STMT_V14), Err(NAME_LAYER_DESIGN), "{d:?}");
        }
        assert!(full.allowed_at(STMT_V13).is_ok(), "version 3 keeps 0x08");
    }

    // ---- STDEV: the DEV statement byte 0xF4 (errata E-25 (1)(c)) ----

    use crate::fasr_next::{
        base_version, dev_refusal, is_c1a, is_c1b, is_part_f, DEV_BUILD, NAME_DEV_C1B_NOT_OF_RECORD, NAME_DEV_NOT_OF_RECORD, STMT_DEV,
        STMT_DEV_C1B,
    };
    use crate::statement_v13::first_absorb_v14_for;

    /// The refusal table of the version-4 tests, run at both version bytes.
    fn dev_cases() -> Vec<(&'static str, Facts14)> {
        let h = honest();
        let silu = |f: fn(&mut SiluArmFacts)| {
            let mut a = SiluArmFacts::default();
            f(&mut a);
            a
        };
        vec![
            ("honest", h),
            ("silu port lookup", Facts14 { silu: silu(|a| a.port_lookup = true), ..h }),
            ("silu anchor", Facts14 { silu: silu(|a| a.anchor = true), ..h }),
            ("port ligero", Facts14 { port_ligero: true, ..h }),
            ("design 0x08", Facts14 { design: Some(LayerDesign(LD_FULL)), ..h }),
            ("private prompt", Facts14 { token_ids: false, ..h }),
            ("policy byte", Facts14 { hiding: HidingPolicy(0x02), ..h }),
            ("layer index 257", Facts14 { layers: 257, ..h }),
            ("schedule 0", Facts14 { n_g: 0, ..h }),
            ("schedule 5 of 16", Facts14 { n_g: 5, ..h }),
            ("mode 3", Facts14 { c2p_mode: 3, ..h }),
            ("mode 1", Facts14 { c2p_mode: 1, ..h }),
            ("sched hiding", Facts14 { n_g: 2, c2p_mode: 2, ..h }),
            ("mode 7 honest", Facts14 { c2p_mode: MODE_7, ..h }),
        ]
    }

    #[test]
    fn tdev5_every_version_4_refusal_holds_at_0xf4() {
        let mut refused = 0;
        let mut checked = 0;
        for (what, f) in dev_cases() {
            let at4 = screen(&Facts14 { version: STMT_V14, ..f });
            let atf = screen(&Facts14 { version: STMT_DEV, ..f });
            // Z2-A1: 0xF5 gives the version-4 answer too.
            let at5 = screen(&Facts14 { version: STMT_DEV_C1B, ..f });
            assert_eq!(atf, at4, "{what}: 0xF4 must give the version-4 answer");
            assert_eq!(at5, at4, "{what}: 0xF5 must give the version-4 answer");
            checked += 1;
            refused += at4.is_err() as usize;
        }
        assert_eq!((checked, refused), (14, 12), "counts of cases run and refusals seen");
        for d in [STMT_DEV_C1B] {
            let w6 = |v| screen_with_block(&Facts14 { version: v, hiding: HidingPolicy(0x07), ..honest() }, &[1u8; 32]);
            assert_eq!(w6(d), w6(STMT_V14));
            assert_eq!(w6(d), Err(Refusal14::WeightHash));
        }
        let with_row6 = |v| screen_with_block(&Facts14 { version: v, hiding: HidingPolicy(0x07), ..honest() }, &[1u8; 32]);
        assert_eq!(with_row6(STMT_DEV), Err(Refusal14::WeightHash));
        let pol1 = |v| screen(&Facts14 { version: v, hiding: HidingPolicy(0x01), ..honest() });
        assert_eq!(pol1(STMT_DEV), Err(Refusal14::PolicyByte), "policy byte is checked before the weight hash");
        assert_eq!(pol1(STMT_DEV), pol1(STMT_V14));
        assert_eq!(with_row6(STMT_DEV), with_row6(STMT_V14));
    }

    #[test]
    fn tdev4_257_layers_at_0xf4_is_the_layer_index_refusal() {
        for v in [STMT_V14, STMT_DEV, STMT_DEV_C1B] {
            assert_eq!(layer_index_refusal(v, 257), Some(Refusal14::LayerIndex), "v {v:#x}");
            assert_eq!(layer_index_refusal(v, 256), None, "v {v:#x}: 256 layers are allowed");
        }
        let f = Facts14 { version: STMT_DEV, layers: 257, ..honest() };
        assert_eq!(screen(&f), Err(Refusal14::LayerIndex));
        assert_eq!(Refusal14::LayerIndex.line(), format!("REFUSED {NAME_LAYER_INDEX} (site Statement)"));
    }

    #[test]
    fn tdev_helpers_map_only_0xf4_and_0xf5() {
        assert!(is_part_f(0xF4) && is_part_f(0xF5));
        assert!(is_c1a(0xF4) && !is_c1b(0xF4) && is_c1b(0xF5) && !is_c1a(0xF5));
        // Z2-A1: 0xF5 is DEV now; 0xF3 and 0xF6 stay non-DEV.
        for v in [0u8, 2, 3, 4, 5, 0xF0, 0xF3, 0xF6, 0xFF, 0x74] {
            assert!(!is_part_f(v), "{v:#x}");
            assert_eq!(base_version(v), v, "{v:#x} maps to itself");
        }
        assert_eq!(base_version(STMT_DEV), STMT_V14);
        assert_eq!(base_version(STMT_DEV_C1B), STMT_V14);
        // iii: the field of 0xF4 and 0xF5 is GF(p^3) only.
        for d in [STMT_DEV, STMT_DEV_C1B] {
            assert!(field_allowed(d, FIELD_GL3), "{d:#x}");
            assert!(!field_allowed(d, FIELD_GL2), "{d:#x}");
        }
        assert!(!field_allowed(0xF3, FIELD_GL3), "an unknown high-nibble byte stays refused");
        assert!(!field_allowed(0xF6, FIELD_GL3), "an unknown high-nibble byte stays refused");
    }

    fn dev_statement(ver: u8) -> StatementVersion {
        StatementVersion { stmt_version: ver, field_id: FIELD_GL3, sb13: Some(block()), n_g: Some(1) }
    }

    #[test]
    fn tdev1_tdev2_record_door_refuses_0xf4_by_name_and_version_4_is_the_control() {
        let (dev, v4) = (dev_statement(STMT_DEV), dev_statement(STMT_V14));
        // Wire form: the 0xF4 block round-trips and its byte 8 is 0xF4.
        let wire = dev.bytes();
        assert_eq!(StatementVersion::from_bytes(&wire).unwrap(), dev, "parse accepts so the refusal is reachable");
        let sb = sb14_bytes_v(&block(), 1, STMT_DEV);
        assert_eq!(sb[8], 0xF4);
        assert_ne!(sb, sb14_bytes(&block(), 1), "0xF4 differs from version 4 at byte 8 only");
        assert_eq!(sb.iter().zip(sb14_bytes(&block(), 1)).filter(|(a, b)| **a != *b).count(), 1);
        assert_eq!(first_absorb_v14_for(dev.sb13.as_ref(), dev.n_g, STMT_DEV).is_ok(), true);
        // Control: version 4 passes the door's version check.
        assert_eq!(dev_refusal(STMT_V14), None);
        assert_eq!(v4.screen(), Ok(()));
        // Record build: the named refusal. DEV build: no refusal.
        if DEV_BUILD {
            assert_eq!(dev_refusal(STMT_DEV), None);
            assert_ne!(dev.port_ok(), Err(NAME_DEV_NOT_OF_RECORD));
        } else {
            assert_eq!(dev_refusal(STMT_DEV), Some(NAME_DEV_NOT_OF_RECORD));
            assert_eq!(dev.port_ok(), Err("statement version 0xF4 is DEV, not of record"));
            assert_ne!(v4.port_ok(), Err(NAME_DEV_NOT_OF_RECORD), "control: version 4 is not refused by that name");
        }
    }
    /// Z2-A1: the 0xF5 block round-trips, differs from 0xF4 at byte 8 only, and a record build
    /// refuses it by its own name (a DEV build does not).
    #[test]
    fn tc1b_record_door_refuses_0xf5_by_its_own_name_and_0xf4_stays_as_it_was() {
        let (c1a, c1b, v4) = (dev_statement(STMT_DEV), dev_statement(STMT_DEV_C1B), dev_statement(STMT_V14));
        let wire = c1b.bytes();
        assert_eq!(StatementVersion::from_bytes(&wire).unwrap(), c1b, "parse accepts so the refusal is reachable");
        let (sb5, sb4) = (sb14_bytes_v(&block(), 1, STMT_DEV_C1B), sb14_bytes_v(&block(), 1, STMT_DEV));
        assert_eq!((sb5[8], sb4[8]), (0xF5, 0xF4));
        assert_eq!(sb5.iter().zip(&sb4).filter(|(a, b)| a != b).count(), 1, "0xF5 differs from 0xF4 at byte 8 only");
        assert_eq!(first_absorb_v14_for(c1b.sb13.as_ref(), c1b.n_g, STMT_DEV_C1B).unwrap().unwrap(), sb5);
        assert_eq!(sb14_from_bytes_for(&sb5, STMT_DEV_C1B).unwrap().1, 1);
        assert!(sb14_from_bytes_for(&sb5, STMT_DEV).is_err(), "a 0xF5 block is not a 0xF4 block");
        assert!(sb14_from_bytes_for(&sb4, STMT_DEV_C1B).is_err(), "a 0xF4 block is not a 0xF5 block");
        assert_eq!(v4.screen(), Ok(()));
        if DEV_BUILD {
            assert_eq!(dev_refusal(STMT_DEV_C1B), None);
            assert_ne!(c1b.port_ok(), Err(NAME_DEV_C1B_NOT_OF_RECORD));
        } else {
            assert_eq!(dev_refusal(STMT_DEV_C1B), Some(NAME_DEV_C1B_NOT_OF_RECORD));
            assert_eq!(c1b.port_ok(), Err("statement version 0xF5 is DEV, not of record"));
            assert_eq!(c1a.port_ok(), Err("statement version 0xF4 is DEV, not of record"), "0xF4 keeps its own name");
            assert_ne!(v4.port_ok(), Err(NAME_DEV_C1B_NOT_OF_RECORD), "control: version 4 is not refused by that name");
        }
    }
}
