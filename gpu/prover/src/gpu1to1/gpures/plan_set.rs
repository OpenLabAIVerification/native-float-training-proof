//! The plan-set builder (design 6.1 GR-11a, 6.3 I3): one plan per distinct
//! `PlanKey` for the variants a step enables, then the guard coverage check.
//! Plans are keyed by the variant and the limb profile of the statement's
//! ledger, never by layer (Y7), so layers with equal profiles share a plan.

use super::key::{Auditor, LimbProfile, P1Ledger, PlanKey, Variant};
use super::op::TaintRegistry;
use super::plan::{
    build_plan, check_guard_coverage, check_p2_coverage, Part, Plan, PlanIn, PlanSet,
};
use super::PlanErr;

/// The parts of a variant of a layer: GR-9 (build) and GR-10 (forward module)
/// supply the real ones as op lists against the frozen 6.2 types.
pub trait PartSource {
    /// The parts of a variant. They depend on the variant and the key bits only, never on the
    /// layer: `build_plan_set` builds every layer's plan and refuses a difference between
    /// layers with equal keys.
    fn parts(&self, variant: Variant, bits: u8) -> Vec<&dyn Part>;
    /// Public build bits of a (variant, layer) from public values only (layer position, the
    /// PLAN k, flag state), never from a secret or device value. Default 0.
    fn bits(&self, _variant: Variant, _layer: u16) -> u8 {
        0
    }
}

/// Which variants a step builds: K0 builds the P2 variant alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    P2Only,
    P2AndP4,
}

/// The plans and the per-layer keys that the coverage check walks.
pub struct BuiltSet {
    pub set: PlanSet,
    pub p2_keys: Vec<PlanKey>,
    pub p4_keys: Vec<PlanKey>,
}

fn variant_key(aud: &Auditor, ledger: &P1Ledger, v: Variant, layer: u16, bits: u8) -> Result<PlanIn, PlanErr> {
    let limbs = LimbProfile::from_ledger(ledger, v, layer)?;
    Ok(PlanIn { aud: *aud, variant: v, layer, limbs, bits })
}

/// 2 plans of 1 key are the same plan: same ops (name, kind, launches, layer_varying) and arena size.
fn plan_differs(a: &Plan, b: &Plan) -> bool {
    a.ops.len() != b.ops.len()
        || a.sizer.total_bytes() != b.sizer.total_bytes()
        || a.ops.iter().zip(&b.ops).any(|(x, y)| {
            x.name() != y.name() || x.kind() != y.kind() || x.launches() != y.launches() || x.layer_varying() != y.layer_varying()
        })
}

/// Builds the plan of each (variant, key) once, in layer order, and checks
/// the guard coverage of the built variants. A refusal of any plan, or a
/// missing guard, is the refusal of the set.
pub fn build_plan_set(
    aud: &Auditor,
    ledger: &P1Ledger,
    src: &dyn PartSource,
    taint: &TaintRegistry,
    all_device: bool,
    scope: Scope,
) -> Result<BuiltSet, PlanErr> {
    let l = aud.l();
    let mut set = PlanSet::default();
    let (mut p2_keys, mut p4_keys) = (Vec::with_capacity(l as usize), Vec::new());
    for layer in 0..l {
        let mut vs = vec![Variant::P2];
        if scope == Scope::P2AndP4 {
            vs.push(Variant::P4 { last: layer + 1 == l });
        }
        for v in vs {
            let bits = src.bits(v, layer);
            let input = variant_key(aud, ledger, v, layer, bits)?;
            let key = input.key();
            let parts = src.parts(v, bits);
            let plan = build_plan(&parts, input, taint, all_device)?;
            match set.plans.get(&key) {
                Some(first) => {
                    if plan_differs(first, &plan) {
                        return Err(PlanErr(format!(
                            "gpures: plan of layer {layer} differs from an earlier layer with an equal key ({v:?})"
                        )));
                    }
                }
                None => set.insert(plan),
            }
            match v {
                Variant::P2 => p2_keys.push(key),
                _ => p4_keys.push(key),
            }
        }
    }
    match scope {
        Scope::P2Only => check_p2_coverage(aud, &set, &p2_keys)?,
        Scope::P2AndP4 => check_guard_coverage(aud, &set, &p2_keys, &p4_keys)?,
    }
    Ok(BuiltSet { set, p2_keys, p4_keys })
}
