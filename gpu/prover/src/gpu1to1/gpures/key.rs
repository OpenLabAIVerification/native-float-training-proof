//! Auditor tuple, limb profile, variant and plan key (design 6.2.2).

use super::PlanErr;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Arch {
    Sm90,
    Sm120,
}

/// Where a value came from. Only `Statement` may build an `Auditor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Statement,
    Proof,
    EnvVar,
    LayerContent,
}

impl Origin {
    fn text(self) -> &'static str {
        match self {
            Origin::Statement => "statement",
            Origin::Proof => "proof",
            Origin::EnvVar => "env var",
            Origin::LayerContent => "layer content",
        }
    }
}

/// The auditor-held statement values. The origin is fixed by the constructor
/// that built the value, never passed by the caller.
#[derive(Clone, Copy, Debug)]
pub struct HeldStatement {
    b: u32,
    s: u32,
    l: u16,
    version: u32,
    policy: u8,
    mode: u8,
    n_g: u16,
    origin: Origin,
}

impl HeldStatement {
    fn make(origin: Origin, b: u32, s: u32, l: u16, version: u32, policy: u8, mode: u8, n_g: u16) -> Self {
        Self { b, s, l, version, policy, mode, n_g, origin }
    }
    /// The only door for production: values read from the auditor's statement.
    /// A test limits its callers to the statement loader.
    pub fn from_statement(b: u32, s: u32, l: u16, version: u32, policy: u8, mode: u8, n_g: u16) -> Self {
        Self::make(Origin::Statement, b, s, l, version, policy, mode, n_g)
    }
    /// Values read from a proof: `Auditor::from_statement` refuses them.
    pub fn from_proof(b: u32, s: u32, l: u16, version: u32, policy: u8, mode: u8, n_g: u16) -> Self {
        Self::make(Origin::Proof, b, s, l, version, policy, mode, n_g)
    }
    /// Values read from an env var: refused.
    pub fn from_env(b: u32, s: u32, l: u16, version: u32, policy: u8, mode: u8, n_g: u16) -> Self {
        Self::make(Origin::EnvVar, b, s, l, version, policy, mode, n_g)
    }
    /// Values read from layer content: refused.
    pub fn from_layer_content(b: u32, s: u32, l: u16, version: u32, policy: u8, mode: u8, n_g: u16) -> Self {
        Self::make(Origin::LayerContent, b, s, l, version, policy, mode, n_g)
    }
}

/// Built at setup from the auditor-held statement; never from the proof, an
/// env var or layer content (fasr-iop 1, row 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Auditor {
    b: u32,
    s: u32,
    l: u16,
    version: u32,
    policy: u8,
    mode: u8,
    n_g: u16,
    arch: Arch,
}

impl Auditor {
    pub fn from_statement(st: &HeldStatement, arch: Arch) -> Result<Self, PlanErr> {
        if st.origin != Origin::Statement {
            return Err(PlanErr(format!("gpures: auditor value not from the statement ({})", st.origin.text())));
        }
        let ver8 = u8::try_from(st.version)
            .map_err(|_| PlanErr(format!("gpures: statement version {} above 255", st.version)))?;
        if zkml_verifier::fasr_next::base_version(ver8) != 4 {
            return Err(PlanErr("gpures: statement version is not 4".into()));
        }
        if st.policy != 0x00 && st.policy != 0x07 {
            return Err(PlanErr("gpures: policy byte not 0x00 or 0x07".into()));
        }
        if st.mode != 0 && st.mode != 7 {
            return Err(PlanErr("gpures: mode not 0 or 7 at statement version 4".into()));
        }
        // Legal pairs: open (0x00, 0) and private weights (0x07, 7).
        if (st.policy == 0x07) != (st.mode == 7) {
            return Err(PlanErr(format!(
                "gpures: policy 0x{:02x} with mode {} is not a legal pair",
                st.policy, st.mode
            )));
        }
        if st.l == 0 || st.l > 256 {
            return Err(PlanErr("gpures: layer count outside 1..=256 (layer index above 255 in the C2' main frame)".into()));
        }
        if st.n_g == 0 || st.n_g > st.l {
            return Err(PlanErr("gpures: n_g outside 1..=L".into()));
        }
        Ok(Self { b: st.b, s: st.s, l: st.l, version: st.version, policy: st.policy, mode: st.mode, n_g: st.n_g, arch })
    }
    pub fn b(&self) -> u32 {
        self.b
    }
    pub fn s(&self) -> u32 {
        self.s
    }
    pub fn l(&self) -> u16 {
        self.l
    }
    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn policy(&self) -> u8 {
        self.policy
    }
    pub fn mode(&self) -> u8 {
        self.mode
    }
    pub fn n_g(&self) -> u16 {
        self.n_g
    }
    pub fn arch(&self) -> Arch {
        self.arch
    }
    /// Private-weights policy.
    pub fn is_private(&self) -> bool {
        self.policy == 0x07
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SiteKey(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LegId(pub u16);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CommitId(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegKind {
    /// Tight fp8 leg with the public frac f (spec 1.6.3): R = f + 6.
    Tight { f: u8 },
    /// Wide leg (Wb 62): 2 limbs.
    Wide,
    /// bf16 leg (R 55): 2 limbs.
    Bf16,
    /// Requant leg: the limb count of its statement width.
    Requant { limbs: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerLeg {
    pub site: SiteKey,
    pub leg: LegId,
    pub kind: LegKind,
}

/// The public P1 ledger, reduced to what changes a launch list.
#[derive(Clone, Debug, Default)]
pub struct P1Ledger {
    pub layers: Vec<Vec<LedgerLeg>>,
    /// Range legs of the non-layer variants (empty today, R2-3).
    pub setup: Vec<LedgerLeg>,
    pub head: Vec<LedgerLeg>,
    pub end: Vec<LedgerLeg>,
}

/// The committed limb count of every range leg of 1 layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LimbProfile {
    pub legs: Vec<(SiteKey, LegId, u8)>,
}

fn leg_limbs(kind: LegKind) -> Result<u8, PlanErr> {
    match kind {
        LegKind::Tight { f } => {
            if !(10..=53).contains(&f) {
                return Err(PlanErr("gpures: tight leg frac outside 10..=53".into()));
            }
            Ok(((f as u32 + 6).div_ceil(24) - 1) as u8)
        }
        LegKind::Wide | LegKind::Bf16 => Ok(2),
        LegKind::Requant { limbs } => {
            if limbs > 3 {
                return Err(PlanErr("gpures: requant leg limb count above 3".into()));
            }
            Ok(limbs)
        }
    }
}

impl LimbProfile {
    /// The ONLY function of the ledger that may change a count, a grid or a
    /// size (N8). Every other ledger value is a kernel argument.
    pub fn from_ledger(ledger: &P1Ledger, variant: Variant, layer: u16) -> Result<Self, PlanErr> {
        let legs = match variant {
            Variant::Setup => &ledger.setup,
            Variant::Head => &ledger.head,
            Variant::End => &ledger.end,
            Variant::P2 | Variant::P4 { .. } | Variant::GroupEnd => ledger
                .layers
                .get(layer as usize)
                .ok_or_else(|| PlanErr(format!("gpures: ledger has no layer {layer}")))?,
        };
        let mut out = Vec::with_capacity(legs.len());
        let mut prev: Option<(SiteKey, LegId)> = None;
        for l in legs {
            if let Some(p) = prev {
                if p >= (l.site, l.leg) {
                    return Err(PlanErr("gpures: ledger legs out of order".into()));
                }
            }
            prev = Some((l.site, l.leg));
            out.push((l.site, l.leg, leg_limbs(l.kind)?));
        }
        Ok(Self { legs: out })
    }
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"gpures.limbs.v1");
        for (s, l, n) in &self.legs {
            h.update(s.0.to_le_bytes());
            h.update(l.0.to_le_bytes());
            h.update([*n]);
        }
        h.finalize().into()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Variant {
    Setup,
    P2,
    Head,
    P4 { last: bool },
    GroupEnd,
    End,
}

/// Plans and graphs are keyed by this, never by layer (Y7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanKey {
    pub aud: Auditor,
    pub variant: Variant,
    /// Digest of the variant's limb profile; all zero when it is empty.
    pub limbs: [u8; 32],
    /// Public build bits: bit 0 = device P2 build layer (the cast, site, HOLD and B1-skip
    /// path applies); bits 1 to 7 are reserved and must be 0 until assigned.
    pub bits: u8,
}

impl PlanKey {
    pub fn new(aud: Auditor, variant: Variant, profile: &LimbProfile) -> Self {
        Self::with_bits(aud, variant, profile, 0)
    }
    pub fn with_bits(aud: Auditor, variant: Variant, profile: &LimbProfile, bits: u8) -> Self {
        // Every variant is keyed by its own profile; empty is all zero (R2-3).
        let limbs = if profile.legs.is_empty() { [0; 32] } else { profile.digest() };
        Self { aud, variant, limbs, bits }
    }
}
