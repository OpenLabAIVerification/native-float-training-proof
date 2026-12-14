//! ClaimLog (design 6.2.7, Y2).
//!
//! Under 0x07 a claim value is `Class::Secret` and has no host export path.
//! The compare with LayerV runs on the device: `ClaimCheck` computes
//! mask(raw) and compares it with the public list H1 uploaded; only a
//! refusal word leaves. Raw values leave only in a test-seed gate build.

use super::alloc::{ClaimSlot, Site};
use super::key::Auditor;
use super::op::{impl_op_via_meta, Declass, OpKind, OpMeta};
use super::region::{Class, MaskKind, PubSlice, SecSlice};
use super::words::{RefusalIndex, RefusalWord};
use super::PlanErr;
use std::ops::Range;

/// Pub under 0x00, Sec under 0x07.
#[derive(Clone, Copy, Debug)]
pub enum ValueRef {
    Pub(PubSlice),
    Sec(SecSlice),
}

#[derive(Clone, Debug)]
pub struct ClaimPush {
    pub slot: ClaimSlot,
    pub point: PubSlice,
    pub value: ValueRef,
    pub meta: OpMeta,
}
impl_op_via_meta!(ClaimPush);

impl ClaimPush {
    pub fn new(aud: &Auditor, slot: ClaimSlot, point: PubSlice, value: ValueRef) -> Result<Self, PlanErr> {
        match (&value, aud.is_private()) {
            (ValueRef::Pub(_), true) => {
                return Err(PlanErr("gpures: claim value must be a SecSlice under private weights".into()));
            }
            (ValueRef::Sec(_), false) => {
                return Err(PlanErr("gpures: claim value must be a PubSlice in the open profile".into()));
            }
            _ => {}
        }
        let mut meta = OpMeta::new("claim_push", OpKind::ClaimPush);
        if let ValueRef::Sec(v) = &value {
            meta.reads.push(v.r);
        }
        meta.pub_sources.push(point);
        meta.layer_varying = true;
        Ok(Self { slot, point, value, meta })
    }
}

/// Runs on S4. Site "claim log differs from LayerV" gets first failing slot + 1.
#[derive(Clone, Debug)]
pub struct ClaimCheck {
    pub slots: Range<ClaimSlot>,
    pub claim_log: SecSlice,
    pub public: PubSlice,
    pub masks: Vec<MaskKind>,
    pub site: Site,
    pub meta: OpMeta,
}
impl_op_via_meta!(ClaimCheck);

pub const CLAIM_DIFFERS_SITE: &str = "claim log differs from LayerV";

impl ClaimCheck {
    pub fn new(
        aud: &Auditor,
        slots: Range<ClaimSlot>,
        claim_log: SecSlice,
        public: PubSlice,
        masks: Vec<MaskKind>,
        site: Site,
    ) -> Result<Self, PlanErr> {
        if aud.is_private() && masks.contains(&MaskKind::Clear) {
            return Err(PlanErr("gpures: clear mask in a claim check under private weights".into()));
        }
        if slots.start >= slots.end {
            return Err(PlanErr("gpures: empty claim check range".into()));
        }
        let n = (slots.end.0 - slots.start.0) as usize;
        if masks.len() != n {
            return Err(PlanErr("gpures: claim check mask list length differs from its slot range".into()));
        }
        let mut meta = OpMeta::new("claim_check", OpKind::ClaimCheck);
        meta.sites.push(site);
        meta.reads.push(claim_log.r);
        meta.reads.push(public.r);
        meta.writes.push(site.word_region());
        meta.writes.push(site.index_region());
        meta.declass = Declass::Refusal;
        Ok(Self { slots, claim_log, public, masks, site, meta })
    }
}

/// The class of the ClaimLog region for an auditor.
pub fn claim_log_class(aud: &Auditor) -> Class {
    if aud.is_private() { Class::Secret } else { Class::Public }
}

/// Result of the device compare: the word is 0 or 1; the first failing
/// slot + 1 is the site's `refusal_index` (DevOnly under 0x07).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClaimCompare {
    pub word: RefusalWord,
    pub index: RefusalIndex,
}

/// Host model of the device compare. `masked` is mask(raw). An empty or
/// unequal-length input reads as a failure at slot 0, never as equal.
pub fn claim_compare(masked: &[u64], public: &[u64]) -> ClaimCompare {
    let fail = |i: u32| ClaimCompare { word: RefusalWord(1), index: RefusalIndex::from_device(i + 1) };
    if masked.len() != public.len() || masked.is_empty() {
        return fail(0);
    }
    match masked.iter().zip(public).position(|(a, b)| a != b) {
        Some(i) => fail(i as u32),
        None => ClaimCompare { word: RefusalWord(0), index: RefusalIndex::from_device(0) },
    }
}

/// Raw download: gate builds with the test seed only.
#[cfg(any(test, feature = "c2p_test_seed"))]
pub fn download_raw_for_test(raw: &[u64]) -> Vec<u64> {
    raw.to_vec()
}

/// Production text for a raw export attempt.
pub const RAW_EXPORT_REFUSED: &str = "gpures: raw claim export refused in production builds";
