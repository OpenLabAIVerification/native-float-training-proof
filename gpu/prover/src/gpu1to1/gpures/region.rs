//! Region classes, slices and the privacy boundary (design 6.2.3).
//!
//! `PubSlice` and `SecSlice` have no `From`, `Into` or public constructor.
//! The minting functions are `pub(super)`; a test limits their callers.

use super::alloc::{ArenaErr, Elem, GAlloc, Region};
use super::key::Auditor;
use super::op::{impl_op_via_meta, Declass, OpKind, OpMeta};
use super::PlanErr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Public,
    ProofLog,
    Secret,
}

/// How a `PubSlice` came to exist. Provenance must end at one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prov {
    Public,
    ProofLog,
    /// The dst of a `MaskOp`; `clear` is the open-profile export.
    Mask { clear: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PubSlice {
    pub r: Region,
    pub off: usize,
    pub len: usize,
    pub(super) prov: Prov,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecSlice {
    pub r: Region,
    pub off: usize,
    pub len: usize,
}

impl PubSlice {
    pub fn prov(&self) -> Prov {
        self.prov
    }
    pub fn class(&self) -> Class {
        match self.prov {
            Prov::ProofLog => Class::ProofLog,
            _ => Class::Public,
        }
    }
}

pub(super) fn mint_pub(r: Region, off: usize, len: usize, prov: Prov) -> PubSlice {
    PubSlice { r, off, len, prov }
}

pub(super) fn mint_sec(r: Region, off: usize, len: usize) -> SecSlice {
    SecSlice { r, off, len }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskKind {
    Msc { instance: u32 },
    LinClaim { slot: u32 },
    PadRow { oracle: u8, row: u32 },
    Salt { oracle: u8, leaf: u64 },
    Clear,
}

/// Injective seed label (layer, oracle, slot; spec 10.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeedLabel {
    pub layer: u16,
    pub oracle: u8,
    pub slot: u32,
}

/// The ONLY `SecSlice` to `PubSlice` conversion. Kernels are constant flow
/// (SASS taint row). `Clear` is refused under 0x07.
#[derive(Clone, Debug)]
pub struct MaskOp {
    name: &'static str,
    kind: MaskKind,
    src: SecSlice,
    label: SeedLabel,
    dst: PubSlice,
    meta: OpMeta,
}
impl_op_via_meta!(MaskOp);

impl MaskOp {
    pub fn name(&self) -> &'static str {
        self.name
    }
    pub fn kind(&self) -> MaskKind {
        self.kind
    }
    pub fn src(&self) -> SecSlice {
        self.src
    }
    pub fn label(&self) -> SeedLabel {
        self.label
    }
    pub fn dst(&self) -> PubSlice {
        self.dst
    }
    /// Allocates `dst` (a Public region) and ties its provenance to this op.
    pub fn new(
        aud: &Auditor,
        a: &mut dyn GAlloc,
        name: &'static str,
        kind: MaskKind,
        src: SecSlice,
        label: SeedLabel,
        dst_len: usize,
        dst_elem: Elem,
    ) -> Result<Self, PlanErr> {
        let clear = kind == MaskKind::Clear;
        if clear && aud.is_private() {
            return Err(PlanErr(format!(
                "gpures: clear export of a secret region under private weights: {name}"
            )));
        }
        let r: Result<Region, ArenaErr> = super::alloc::Alloc::alloc(a, name, dst_len, dst_elem, false);
        let r = r?;
        let dst = mint_pub(r, 0, dst_len, Prov::Mask { clear });
        let mut meta = OpMeta::new(name, OpKind::MaskOp);
        meta.reads.push(src.r);
        meta.writes.push(dst.r);
        meta.declass = Declass::MaskOp;
        meta.mask_kind = Some(kind);
        meta.layer_varying = true;
        Ok(Self { name, kind, src, label, dst, meta })
    }
}
