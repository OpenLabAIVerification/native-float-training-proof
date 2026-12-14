//! Parts, plan input and the plan builder (design 1.3.2, 6.2.2).
//!
//! A plan depends on no device value. It runs on a `GSizer` once per distinct
//! `PlanKey`; the device pass reuses the same code. Plans and graphs are keyed
//! by `PlanKey`, never by layer (Y7).

use super::alloc::{arena_bytes, ArenaErr, Declared, GAlloc, GSizer, Region};
use super::exec::GuardPoint;
use super::region::MaskKind;
use super::chain::TxExport;
use super::key::{Auditor, LimbProfile, PlanKey, Variant};
use super::op::{check_clamps, check_cleared, Declass, Op, OpKind, TaintRegistry};
use super::region::Prov;
use super::PlanErr;
use std::collections::BTreeMap;

/// The input of a part: the key fields and the layer (descriptor use only).
#[derive(Clone, Debug)]
pub struct PlanIn {
    pub aud: Auditor,
    pub variant: Variant,
    pub layer: u16,
    pub limbs: LimbProfile,
    /// Public build bits of the key (see `PlanKey::bits`); a part reads them, never the layer.
    pub bits: u8,
}

impl PlanIn {
    pub fn key(&self) -> PlanKey {
        PlanKey::with_bits(self.aud, self.variant, &self.limbs, self.bits)
    }
}

#[derive(Clone, Debug)]
pub struct PlanIo {
    pub input: PlanIn,
}

pub trait Part {
    fn name(&self) -> &'static str;
    fn plan(&self, a: &mut dyn GAlloc, io: &mut PlanIo) -> Result<Vec<Box<dyn Op>>, ArenaErr>;
}

pub struct Plan {
    pub key: PlanKey,
    pub ops: Vec<Box<dyn Op>>,
    pub sizer: GSizer,
}

/// G-4 and R2-1: every transcript and log source ends at a Public region, the
/// ProofLog or a non-Clear MaskOp (Clear only in the open profile), and at
/// 0x07 provenance is followed through every op: one that reads a Secret
/// region and writes a Public or ProofLog one needs a `Declass` whose
/// condition holds:
/// * `MaskOp`: the op is a `MaskOp` of a non-Clear kind;
/// * `Masked`: a Kernel that reads a region written by an earlier non-Clear
///   `MaskOp` (the mask is on the provenance path);
/// * `HidingCommit`: every Public write is a declared commitment output;
/// * `DeclaredLeak(row)`: the row is allowed and every Public write is the
///   region declared for that row;
/// * `Refusal`: every Public write is the word region of one of its sites.
pub fn plan_privacy_boundary(aud: &Auditor, ops: &[Box<dyn Op>], decl: &Declared) -> Result<(), PlanErr> {
    let mut masked: Vec<Region> = vec![];
    for op in ops {
        if aud.is_private() && op.mask_kind() == Some(MaskKind::Clear) {
            return Err(PlanErr(format!(
                "gpures: clear export of a secret region under private weights: {}",
                op.name()
            )));
        }
        let pub_writes: Vec<Region> = op.writes().iter().filter(|r| !r.secret).copied().collect();
        if aud.is_private() && op.reads().iter().any(|r| r.secret) && !pub_writes.is_empty() {
            let ok = match op.declass() {
                Declass::None => false,
                Declass::MaskOp => {
                    op.kind() == OpKind::MaskOp && matches!(op.mask_kind(), Some(k) if k != MaskKind::Clear)
                }
                Declass::Masked => op.kind() == OpKind::Kernel && op.reads().iter().any(|r| masked.contains(r)),
                // Only a kernel may declassify by commitment or declared leak: a Copy
                // cannot (the declaration is plan-supplied, so the op kind is the check).
                Declass::HidingCommit => {
                    op.kind() == OpKind::Kernel && pub_writes.iter().all(|w| decl.commit_outputs.contains(w))
                }
                Declass::DeclaredLeak(row) => {
                    op.kind() == OpKind::Kernel
                        && row.allowed()
                        && pub_writes.iter().all(|w| decl.leaks.iter().any(|(r, g)| *r == row && g == w))
                }
                Declass::Refusal => {
                    !op.sites().is_empty()
                        && pub_writes.iter().all(|w| op.sites().iter().any(|s| s.word_region() == *w))
                }
            };
            if !ok {
                return Err(PlanErr(format!("gpures: secret to public without a declass kind: {}", op.name())));
            }
        }
        if let Some(k) = op.mask_kind() {
            if k != MaskKind::Clear {
                masked.extend(pub_writes.iter().copied());
            }
        }
        for s in op.pub_sources() {
            match s.prov() {
                Prov::Public | Prov::ProofLog => {}
                Prov::Mask { clear: false } => {}
                Prov::Mask { clear: true } => {
                    if aud.is_private() {
                        return Err(PlanErr(format!(
                            "gpures: clear export of a secret region under private weights: {}",
                            op.name()
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Every site of every op and clamp was issued by this plan's sizer, so each
/// has its guard point and its word region.
pub fn check_sites(sizer: &GSizer, ops: &[Box<dyn Op>]) -> Result<(), PlanErr> {
    for op in ops {
        let clamp_sites = op.clamps().iter().map(|c| &c.site);
        for s in op.sites().iter().chain(clamp_sites) {
            if !sizer.owns(s) {
                return Err(PlanErr(format!("gpures: op uses a site the plan did not register: {}", op.name())));
            }
        }
    }
    Ok(())
}

/// GP-P2(l) and GP-F2(l) exist for every layer. Plans are shared by layers
/// with equal keys, so the point cannot carry the layer; the check walks the
/// layer to key maps: layer l's P2 plan has a GpP2 site, its P4 plan a GpF2.
pub fn check_guard_coverage(
    aud: &Auditor,
    set: &PlanSet,
    p2_keys: &[PlanKey],
    p4_keys: &[PlanKey],
) -> Result<(), PlanErr> {
    check_p2_coverage(aud, set, p2_keys)?;
    check_p4_coverage(aud, set, p4_keys)
}

/// The P2 half: one P2 key per layer, each plan holds a GP-P2 site (K0 builds only this half).
pub fn check_p2_coverage(aud: &Auditor, set: &PlanSet, p2_keys: &[PlanKey]) -> Result<(), PlanErr> {
    let l = aud.l() as usize;
    if p2_keys.len() != l {
        return Err(PlanErr("gpures: guard coverage needs one P2 key per layer".into()));
    }
    for (i, k) in p2_keys.iter().enumerate() {
        if k.variant != Variant::P2 {
            return Err(PlanErr(format!("gpures: layer {i} P2 key is not variant P2")));
        }
        let p2 = set.plans.get(k).ok_or_else(|| PlanErr(format!("gpures: no P2 plan for layer {i}")))?;
        if !p2.sizer.has_guard(GuardPoint::GpP2) {
            return Err(PlanErr(format!("gpures: layer {i} has no GP-P2 guard")));
        }
    }
    Ok(())
}

/// The P4 half: one P4 key per layer, the last layer's with `last`, each plan holds a GP-F2 site.
pub fn check_p4_coverage(aud: &Auditor, set: &PlanSet, p4_keys: &[PlanKey]) -> Result<(), PlanErr> {
    let l = aud.l() as usize;
    if p4_keys.len() != l {
        return Err(PlanErr("gpures: guard coverage needs one P4 key per layer".into()));
    }
    for (i, k) in p4_keys.iter().enumerate() {
        if k.variant != (Variant::P4 { last: i + 1 == l }) {
            return Err(PlanErr(format!("gpures: layer {i} P4 key is not variant P4 with last = {}", i + 1 == l)));
        }
        let p4 = set.plans.get(k).ok_or_else(|| PlanErr(format!("gpures: no P4 plan for layer {i}")))?;
        if !p4.sizer.has_guard(GuardPoint::GpF2) {
            return Err(PlanErr(format!("gpures: layer {i} has no GP-F2 guard")));
        }
    }
    Ok(())
}

/// ZKML_GPURES=1 leaves no host-device chain move in any plan.
pub fn check_no_handoff(all: bool, ops: &[Box<dyn Op>]) -> Result<(), PlanErr> {
    if !all {
        return Ok(());
    }
    if let Some(o) = ops.iter().find(|o| matches!(o.kind(), OpKind::TxExport | OpKind::TxImport)) {
        return Err(PlanErr(format!("gpures: hand-off op in an all-device plan: {}", o.name())));
    }
    Ok(())
}

/// Builds one plan: sizer pass, then the plan tests that need no device.
pub fn build_plan(
    parts: &[&dyn Part],
    input: PlanIn,
    taint: &TaintRegistry,
    all_device: bool,
) -> Result<Plan, PlanErr> {
    if input.bits & 0xFE != 0 {
        return Err(PlanErr("gpures: plan key bits 1 to 7 are reserved".into()));
    }
    let key = input.key();
    let mut sizer = GSizer::new();
    let mut io = PlanIo { input };
    let mut ops: Vec<Box<dyn Op>> = Vec::new();
    for p in parts {
        ops.extend(p.plan(&mut sizer, &mut io)?);
    }
    check_clamps(&ops)?;
    check_sites(&sizer, &ops)?;
    plan_privacy_boundary(&key.aud, &ops, sizer.declared())?;
    check_cleared(&key.aud, &ops, taint)?;
    check_no_handoff(all_device, &ops)?;
    Ok(Plan { key, ops, sizer })
}

/// All plans of a proof, by key. The arena takes the maximum over keys.
#[derive(Default)]
pub struct PlanSet {
    pub plans: BTreeMap<PlanKey, Plan>,
}

impl PlanSet {
    pub fn insert(&mut self, p: Plan) {
        self.plans.entry(p.key).or_insert(p);
    }
    pub fn arena_bytes(&self) -> usize {
        arena_bytes(&self.plans.values().map(|p| &p.sizer).collect::<Vec<_>>())
    }
}

#[allow(dead_code)]
fn _txexport_used(_: &TxExport) {}
