//! The 2-pass allocator (design 6.2.4). `Alloc`, `Region`, `Site`, `Elem`
//! and `ArenaErr` are local stand-ins with the names and shapes of
//! `fwdmod::arena` at aeeb178a; they become a re-export when fwdmod merges
//! (it then needs an `ArenaErr::Refused(String)` variant).
//!
//! `GAlloc` adds `guarded_site`, `public_slice` and `secret_slice`; they do
//! not share a name with the `Alloc` methods `site`, `alloc_public` and
//! `alloc_secret`.

use super::exec::GuardPoint;
use super::key::{CommitId, SiteKey};
use super::region::{mint_pub, mint_sec, PubSlice, Prov, SecSlice};
use super::op::LeakRow;
use super::words::WordClass;
use std::sync::atomic::{AtomicU32, Ordering};

static SIZER_IDS: AtomicU32 = AtomicU32::new(1);

pub const ALIGN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    Gl64,
    U8,
    U32,
    I128,
}

impl Elem {
    pub fn bytes(self) -> usize {
        match self {
            Elem::Gl64 => 8,
            Elem::U8 => 1,
            Elem::U32 => 4,
            Elem::I128 => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub ptr: usize,
    pub off: usize,
    pub len: usize,
    pub elem: Elem,
    pub secret: bool,
}

impl Region {
    pub fn bytes(&self) -> usize {
        self.len * self.elem.bytes()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ArenaErr {
    Exhausted { name: &'static str, need: usize, free: usize },
    Dup(&'static str),
    Device(String),
    /// Local: a builder refusal with its text.
    Refused(String),
}

/// A refusal site. Issued by a sizer only (private fields); it carries the
/// region of its refusal word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    idx: u16,
    sizer: u32,
    word: Region,
    index: Region,
}

impl Site {
    pub fn index(&self) -> u16 {
        self.idx
    }
    pub fn sizer_id(&self) -> u32 {
        self.sizer
    }
    /// The Public region of this site's refusal word (0 or 1).
    pub fn word_region(&self) -> Region {
        self.word
    }
    /// The Secret region of this site's `refusal_index` (DevOnly under 0x07).
    pub fn index_region(&self) -> Region {
        self.index
    }
}

/// A device word. Issued by `GAlloc::word` only; it keeps its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordId {
    idx: u16,
    class: WordClass,
}

impl WordId {
    pub fn index(&self) -> u16 {
        self.idx
    }
    pub fn class(&self) -> WordClass {
        self.class
    }
}

/// Regions a plan declares as allowed Secret-to-Public outputs.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    pub commit_outputs: Vec<Region>,
    pub leaks: Vec<(LeakRow, Region)>,
}

/// A slot of the device claim log, fixed at plan time (sink order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClaimSlot(pub u32);

pub trait Alloc {
    fn alloc(&mut self, name: &'static str, len: usize, elem: Elem, secret: bool) -> Result<Region, ArenaErr>;
    fn site(&mut self, name: &'static str) -> Result<Site, ArenaErr>;
    fn alloc_secret(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<Region, ArenaErr> {
        self.alloc(name, len, elem, true)
    }
    fn alloc_public(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<Region, ArenaErr> {
        self.alloc(name, len, elem, false)
    }
}

pub trait GAlloc: Alloc {
    fn public_slice(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<PubSlice, ArenaErr> {
        let r = Alloc::alloc(self, name, len, elem, false)?;
        Ok(mint_pub(r, 0, len, Prov::Public))
    }
    fn secret_slice(&mut self, name: &'static str, len: usize, elem: Elem) -> Result<SecSlice, ArenaErr> {
        let r = Alloc::alloc(self, name, len, elem, true)?;
        Ok(mint_sec(r, 0, len))
    }
    fn alloc_prooflog(&mut self, name: &'static str, max_bytes: usize) -> Result<PubSlice, ArenaErr>;
    /// A named refusal site with its guard point (6.2.10). The name is the
    /// refusal text.
    fn guarded_site(&mut self, name: &'static str, guard: GuardPoint) -> Result<Site, ArenaErr>;
    /// Slots follow sink order (layer, site key, commit id, j), never arrival.
    fn claim_slot(&mut self, layer: u16, site: SiteKey, id: CommitId, j: u32) -> Result<ClaimSlot, ArenaErr>;
    fn word(&mut self, name: &'static str, class: WordClass) -> Result<WordId, ArenaErr>;
    /// Declares `d` a commitment-output region (the only target of a
    /// `HidingCommit` op).
    fn declare_commit_output(&mut self, d: &PubSlice) -> Result<(), ArenaErr>;
    /// Declares `d` the region of a leak-list row (the only target of a
    /// `DeclaredLeak(row)` op). The row must be in `LEAK_ROWS_ALLOWED`.
    fn declare_leak(&mut self, row: LeakRow, d: &PubSlice) -> Result<(), ArenaErr>;
}

fn round_up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// Host-only pass 1. Names are unique per plan.
#[derive(Debug)]
pub struct GSizer {
    id: u32,
    declared: Declared,
    site_words: Vec<(Region, Region)>,
    cursor: usize,
    names: Vec<&'static str>,
    sites: Vec<(&'static str, GuardPoint)>,
    words: Vec<(&'static str, WordClass)>,
    secret_bytes: usize,
    prooflog_bytes: usize,
    claims: u32,
    last_claim: Option<(u16, SiteKey, CommitId, u32)>,
}

impl Default for GSizer {
    fn default() -> Self {
        Self::new()
    }
}

impl GSizer {
    pub fn new() -> Self {
        Self {
            id: SIZER_IDS.fetch_add(1, Ordering::Relaxed),
            declared: Declared::default(),
            site_words: vec![],
            cursor: 0,
            names: vec![],
            sites: vec![],
            words: vec![],
            secret_bytes: 0,
            prooflog_bytes: 0,
            claims: 0,
            last_claim: None,
        }
    }
    pub fn id(&self) -> u32 {
        self.id
    }
    /// An unnamed region (the refusal index of a site).
    fn carve(&mut self, len: usize, elem: Elem, secret: bool) -> Region {
        let off = self.cursor;
        let bytes = round_up(len * elem.bytes());
        self.cursor += bytes;
        if secret {
            self.secret_bytes += bytes;
        }
        Region { ptr: 0, off, len, elem, secret }
    }
    pub fn declared(&self) -> &Declared {
        &self.declared
    }
    /// True when `s` was issued by this sizer.
    pub fn owns(&self, s: &Site) -> bool {
        s.sizer == self.id && self.site_words.get(s.idx as usize) == Some(&(s.word, s.index))
    }
    /// True when a registered site has this guard point.
    pub fn has_guard(&self, g: GuardPoint) -> bool {
        self.sites.iter().any(|(_, x)| *x == g)
    }
    pub fn total_bytes(&self) -> usize {
        self.cursor
    }
    pub fn secret_bytes(&self) -> usize {
        self.secret_bytes
    }
    pub fn prooflog_bytes(&self) -> usize {
        self.prooflog_bytes
    }
    pub fn sites(&self) -> &[(&'static str, GuardPoint)] {
        &self.sites
    }
    pub fn words(&self) -> &[(&'static str, WordClass)] {
        &self.words
    }
    pub fn claim_count(&self) -> u32 {
        self.claims
    }
}

impl Alloc for GSizer {
    fn alloc(&mut self, name: &'static str, len: usize, elem: Elem, secret: bool) -> Result<Region, ArenaErr> {
        if self.names.contains(&name) {
            return Err(ArenaErr::Dup(name));
        }
        self.names.push(name);
        let off = self.cursor;
        let bytes = round_up(len * elem.bytes());
        self.cursor += bytes;
        if secret {
            self.secret_bytes += bytes;
        }
        Ok(Region { ptr: 0, off, len, elem, secret })
    }
    fn site(&mut self, name: &'static str) -> Result<Site, ArenaErr> {
        // An unguarded site is a plan error: use GAlloc::guarded_site.
        Err(ArenaErr::Refused(format!("gpures: site without a guard point: {name}")))
    }
}

impl GAlloc for GSizer {
    fn alloc_prooflog(&mut self, name: &'static str, max_bytes: usize) -> Result<PubSlice, ArenaErr> {
        let r = Alloc::alloc(self, name, max_bytes, Elem::U8, false)?;
        self.prooflog_bytes += max_bytes;
        Ok(mint_pub(r, 0, max_bytes, Prov::ProofLog))
    }
    fn guarded_site(&mut self, name: &'static str, guard: GuardPoint) -> Result<Site, ArenaErr> {
        if self.sites.iter().any(|(n, _)| *n == name) {
            return Err(ArenaErr::Dup(name));
        }
        let word = Alloc::alloc(self, name, 1, Elem::U32, false)?;
        let index = self.carve(1, Elem::U32, true);
        self.sites.push((name, guard));
        self.site_words.push((word, index));
        Ok(Site { idx: self.sites.len() as u16 - 1, sizer: self.id, word, index })
    }
    fn claim_slot(&mut self, layer: u16, site: SiteKey, id: CommitId, j: u32) -> Result<ClaimSlot, ArenaErr> {
        let key = (layer, site, id, j);
        if let Some(prev) = self.last_claim {
            if prev >= key {
                return Err(ArenaErr::Refused("gpures: claim slot out of sink order".into()));
            }
        }
        self.last_claim = Some(key);
        self.claims += 1;
        Ok(ClaimSlot(self.claims - 1))
    }
    fn word(&mut self, name: &'static str, class: WordClass) -> Result<WordId, ArenaErr> {
        if self.words.iter().any(|(n, _)| *n == name) {
            return Err(ArenaErr::Dup(name));
        }
        self.words.push((name, class));
        Ok(WordId { idx: self.words.len() as u16 - 1, class })
    }
    fn declare_commit_output(&mut self, d: &PubSlice) -> Result<(), ArenaErr> {
        if d.prov() != Prov::Public && d.prov() != Prov::ProofLog {
            return Err(ArenaErr::Refused("gpures: commitment output must be a Public region".into()));
        }
        self.declared.commit_outputs.push(d.r);
        Ok(())
    }
    fn declare_leak(&mut self, row: LeakRow, d: &PubSlice) -> Result<(), ArenaErr> {
        if !row.allowed() {
            return Err(ArenaErr::Refused(format!("gpures: leak-list row not allowed: {}", row.0)));
        }
        if d.prov() != Prov::Public && d.prov() != Prov::ProofLog {
            return Err(ArenaErr::Refused("gpures: leak region must be a Public region".into()));
        }
        self.declared.leaks.push((row, d.r));
        Ok(())
    }
}

/// Arena size: the maximum over the sizers of every distinct `PlanKey`.
pub fn arena_bytes(sizers: &[&GSizer]) -> usize {
    sizers.iter().map(|s| s.total_bytes()).max().unwrap_or(0)
}

/// Runtime assert at each layer start (replaces the A10 equality assert).
pub fn assert_fits(layer: u16, plan_bytes: usize, arena_cap: usize) -> Result<(), super::PlanErr> {
    if plan_bytes > arena_cap {
        return Err(super::PlanErr(format!("gpures: layer {layer} plan exceeds the arena")));
    }
    Ok(())
}
