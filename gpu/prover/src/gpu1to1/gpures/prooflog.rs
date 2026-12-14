//! ProofLog (design 6.2.8). Appends take a `PubSlice` only (Y3): a secret
//! value reaches the log through a named `MaskOp`, never directly.

use super::alloc::{GAlloc, ArenaErr};
use super::key::Auditor;
use super::chain::Len;
use super::op::{impl_op_via_meta, OpKind, OpMeta};
use super::region::{mint_pub, PubSlice, Prov, SecSlice};
use super::PlanErr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Section {
    Statement,
    P2,
    Head,
    P4,
    GroupEnd,
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ItemKind {
    Roots,
    RoundMsgs,
    Finals,
    Claims,
    OpeningLeaves,
    OpeningPaths,
    Nonce,
    Other,
}

#[derive(Clone, Copy, Debug)]
pub struct LogItem {
    pub id: u32,
    pub section: Section,
    pub kind: ItemKind,
    pub max_len: u64,
    pub dst: PubSlice,
}

/// Sizer-pass registry of items; 1 async D2H per layer section on S2.
#[derive(Debug, Default)]
pub struct ProofLog {
    items: Vec<(Section, ItemKind, u64)>,
}

impl ProofLog {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn item(
        &mut self,
        a: &mut dyn GAlloc,
        name: &'static str,
        section: Section,
        kind: ItemKind,
        max_len: u64,
    ) -> Result<LogItem, ArenaErr> {
        let dst = a.alloc_prooflog(name, max_len as usize)?;
        let id = self.items.len() as u32;
        self.items.push((section, kind, max_len));
        // The log item's slice stays ProofLog provenance.
        let dst = mint_pub(dst.r, dst.off, dst.len, Prov::ProofLog);
        Ok(LogItem { id, section, kind, max_len, dst })
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn section_max_bytes(&self, s: Section) -> u64 {
        self.items.iter().filter(|(x, _, _)| *x == s).map(|(_, _, n)| *n).sum()
    }
}

/// An untyped source, for plan loaders. Only `Pub` is accepted.
#[derive(Clone, Copy, Debug)]
pub enum LogSrc {
    Pub(PubSlice),
    Sec(SecSlice),
}

#[derive(Clone, Debug)]
pub struct LogAppend {
    pub item: LogItem,
    pub src: PubSlice,
    pub len: Len,
    pub meta: OpMeta,
}
impl_op_via_meta!(LogAppend);

impl LogAppend {
    pub fn new(aud: &Auditor, item: LogItem, src: PubSlice, len: Len) -> Result<Self, PlanErr> {
        if let Prov::Mask { clear: true } = src.prov() {
            if aud.is_private() {
                return Err(PlanErr(
                    "gpures: clear export of a secret region under private weights: log_append".into(),
                ));
            }
        }
        let cap = match len {
            Len::Fixed(n) => n,
            Len::Word { cap, .. } => cap,
        };
        if cap > item.max_len {
            return Err(PlanErr("gpures: log append longer than its item".into()));
        }
        let mut meta = OpMeta::new("log_append", OpKind::LogAppend);
        meta.reads.push(src.r);
        meta.writes.push(item.dst.r);
        meta.pub_sources.push(src);
        meta.layer_varying = true;
        Ok(Self { item, src, len, meta })
    }
    /// The loader door: a SecSlice source is refused by name.
    pub fn try_new(aud: &Auditor, item: LogItem, src: LogSrc, len: Len) -> Result<Self, PlanErr> {
        match src {
            LogSrc::Pub(p) => Self::new(aud, item, p, len),
            LogSrc::Sec(_) => Err(PlanErr("gpures: LogAppend source is a SecSlice (mask it first)".into())),
        }
    }
}
