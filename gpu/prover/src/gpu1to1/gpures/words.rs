//! Words: what leaves the device (design 6.2.9, Y2, Y9).
//!
//! Refusal-word semantics (Y8, r3.1). A refusal word is 0 (fine) or 1 (fired);
//! under 0x07 the host reads nothing else. The failing index + 1 goes to the
//! site's `refusal_index`, DevOnly under 0x07. No kernel branches on a word;
//! it only drives an abort. The host
//! reads words at the guard points of `exec::GuardPoint` (r2.1 definition:
//! before the first op that absorbs the guarded data into any chain).

use super::alloc::{Region, Site};
use super::key::Auditor;
use super::op::{impl_op_via_meta, Declass, OpKind, OpMeta};
use super::region::{PubSlice, SecSlice};
use super::PlanErr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordClass {
    /// A public value: lengths, digests of public transcripts, counts.
    Public,
    /// A refusal word: 1 bit of abort information (R-SC1).
    Refusal,
    /// Secret-derived: stays on the device under 0x07 (no host export path).
    DevOnly,
}

impl WordClass {
    /// The host-readable set under 0x07.
    pub fn host_readable(self) -> bool {
        matches!(self, WordClass::Public | WordClass::Refusal)
    }
}

/// A refusal word as read back: 0 = fine, 1 = fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusalWord(pub u32);

impl RefusalWord {
    /// A host read. Under 0x07 only 0 or 1 is legal (leak-list row 38: 1 bit
    /// per request); anything else is refused by name.
    pub fn host_read(aud: &Auditor, raw: u32) -> Result<Self, PlanErr> {
        if aud.is_private() && raw > 1 {
            return Err(PlanErr("gpures: refusal word above 1 under private weights".into()));
        }
        Ok(Self(raw))
    }
    pub fn fired(self) -> bool {
        self.0 != 0
    }
}

/// The failing index + 1 of a fired site (0 = fine): a position derived from
/// secret data. DevOnly under 0x07; readable under 0x00 and in a test-seed
/// build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusalIndex(u32);

impl RefusalIndex {
    /// Device side only (the kernel writes it); no host constructor.
    pub(super) fn from_device(raw: u32) -> Self {
        Self(raw)
    }
    /// A host read: refused under 0x07 unless the build carries the test seed.
    pub fn host_read(self, aud: &Auditor, test_seed_build: bool) -> Result<Option<u32>, PlanErr> {
        if aud.is_private() && !test_seed_build {
            return Err(PlanErr("gpures: refusal index is DevOnly under private weights".into()));
        }
        Ok(self.0.checked_sub(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordField {
    pub name: &'static str,
    pub class: WordClass,
}

/// The fixed word set of one layer, every field classified.
#[derive(Clone, Debug)]
pub struct LayerWords {
    pub fields: Vec<WordField>,
}

/// fwdmod ScalarWords ranges [scalars.rs at aeeb178a]: DevOnly under 0x07.
pub struct DevScalars;
impl DevScalars {
    pub const A: std::ops::Range<u8> = 0..28;
    pub const M: std::ops::Range<u8> = 28..60;
    pub const H: std::ops::Range<u8> = 60..64;
}

impl LayerWords {
    /// The table of design 6.2.9.
    pub fn standard() -> Self {
        use WordClass::*;
        let f = |name, class| WordField { name, class };
        Self {
            fields: vec![
                f("refusal", Refusal),
                f("refusal_index", DevOnly),
                f("lens", Public),
                f("digest_t", Public),
                f("digest_c", Public),
                f("ev_count", Public),
                f("claim_count", Public),
                f("launch_count", Public),
                f("seed_word", Refusal),
                f("fwdmod_scalars", DevOnly),
                f("bit_counts_budgets", DevOnly),
                f("witdev_mismatch", Refusal),
            ],
        }
    }

    /// The names the host may read for this auditor. Under 0x07 only Public
    /// and Refusal fields; under 0x00 (diagnostics) DevOnly too.
    pub fn export_table(&self, aud: &Auditor) -> ExportTable {
        let names = self
            .fields
            .iter()
            .filter(|f| !aud.is_private() || f.class.host_readable())
            .map(|f| f.name)
            .collect();
        ExportTable { names }
    }

    /// A host read of one word by name: DevOnly words are refused under 0x07
    /// (the refusal index), a Refusal word above 1 is refused under 0x07.
    pub fn check_host_word(&self, aud: &Auditor, name: &str, raw: u32) -> Result<u32, PlanErr> {
        let f = self
            .fields
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| PlanErr(format!("gpures: unknown word: {name}")))?;
        match f.class {
            WordClass::DevOnly if aud.is_private() => Err(PlanErr(format!(
                "gpures: DevOnly word in the host export set under private weights: {name}"
            ))),
            WordClass::Refusal => RefusalWord::host_read(aud, raw).map(|w| w.0),
            _ => Ok(raw),
        }
    }

    /// Checks a (possibly hand-written) export table against the classes.
    pub fn validate_export(&self, t: &ExportTable, aud: &Auditor) -> Result<(), PlanErr> {
        if t.names.is_empty() {
            return Err(PlanErr("gpures: empty export table".into()));
        }
        for n in &t.names {
            let f = self
                .fields
                .iter()
                .find(|f| f.name == *n)
                .ok_or_else(|| PlanErr(format!("gpures: unknown word in the export table: {n}")))?;
            if aud.is_private() && !f.class.host_readable() {
                return Err(PlanErr(format!(
                    "gpures: DevOnly word in the host export set under private weights: {n}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportTable {
    pub names: Vec<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclRule {
    Equal,
    AtMost,
    BitsAtMost,
}

/// Device form of a host guard: compares a secret-derived device value with a
/// declared public one. Only the refusal word leaves.
#[derive(Clone, Debug)]
pub struct DeclCheck {
    pub site: Site,
    pub dev: SecSlice,
    pub declared: PubSlice,
    pub rule: DeclRule,
    pub meta: OpMeta,
}
impl_op_via_meta!(DeclCheck);

impl DeclCheck {
    pub fn new(site: Site, dev: SecSlice, declared: PubSlice, rule: DeclRule) -> Self {
        let mut meta = OpMeta::new("decl_check", OpKind::DeclCheck);
        meta.reads.push(dev.r);
        meta.reads.push(declared.r);
        meta.sites.push(site);
        meta.writes.push(site.word_region());
        meta.writes.push(site.index_region());
        meta.declass = Declass::Refusal;
        Self { site, dev, declared, rule, meta }
    }
}

/// The forward stage whose scalars `finish_read` returns (fwdmod).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FwdStage {
    F0,
    F1,
    F2,
}

/// Leak-list rows of the F0 ledger export (RZK/leak_list_v144.txt).
pub const F0_LEAK_ROWS: [u8; 4] = [5, 7, 9, 13];

/// F0 export allow list at 0x07 (R2-2): the ledger rows the host needs for
/// the P1 ledger and `LimbProfile::from_ledger` (all Public), and refusal
/// words. Bit counts, budgets, out_bound and x3 words stay DevOnly.
pub const F0_EXPORT_0X07: [&str; 7] = [
    "ledger.layer_fracs",
    "ledger.f_flo_normed_op",
    "ledger.weight_leaf_fracs",
    "ledger.embedding_frac",
    "ledger.rowscale_leaf_fracs",
    "ledger.cast_req_params",
    "refusal_words",
];

/// What `finish_read` may return for a stage. At 0x07: F0 the allow list,
/// F1 and F2 refusal words only. At 0x00 (diagnostics) every scalar too.
pub fn f0_export_list(aud: &Auditor, stage: FwdStage) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = match (aud.is_private(), stage) {
        (true, FwdStage::F0) => F0_EXPORT_0X07.to_vec(),
        (true, _) => vec!["refusal_words"],
        (false, FwdStage::F0) => F0_EXPORT_0X07.to_vec(),
        (false, _) => vec!["refusal_words"],
    };
    if !aud.is_private() {
        v.extend(["fwdmod_scalars", "bit_counts_budgets"]);
    }
    v
}

/// Checks a proposed export list against `f0_export_list`.
pub fn validate_f0_export(aud: &Auditor, stage: FwdStage, names: &[&str]) -> Result<(), PlanErr> {
    let allow = f0_export_list(aud, stage);
    if names.is_empty() {
        return Err(PlanErr("gpures: empty F0 export list".into()));
    }
    for n in names {
        if !allow.contains(n) {
            return Err(PlanErr(format!("gpures: word outside the F0 export allow list: {n}")));
        }
    }
    Ok(())
}

/// The first refusal word that fired, as `(site index, word)`.
pub fn first_fired(words: &[RefusalWord]) -> Option<(usize, RefusalWord)> {
    words.iter().copied().enumerate().find(|(_, w)| w.fired())
}

#[allow(dead_code)]
fn _region_used(_: Region) {}
