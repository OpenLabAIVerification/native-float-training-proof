//! Op trait and its records (design 6.2.5).

use super::alloc::{Region, Site};
use super::exec::{ExecCx, ExecErr};
use super::key::{Arch, Auditor};
use super::region::{MaskKind, PubSlice};
use super::PlanErr;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpKind {
    Kernel,
    Copy,
    TxAbsorb,
    TxSqueeze,
    TxIndex,
    TxSync,
    TxSeed,
    TxGrind,
    TxExport,
    TxImport,
    ClaimPush,
    ClaimCheck,
    LogAppend,
    MaskOp,
    DeclCheck,
    Event,
}

impl OpKind {
    pub const ALL: [OpKind; 16] = [
        OpKind::Kernel,
        OpKind::Copy,
        OpKind::TxAbsorb,
        OpKind::TxSqueeze,
        OpKind::TxIndex,
        OpKind::TxSync,
        OpKind::TxSeed,
        OpKind::TxGrind,
        OpKind::TxExport,
        OpKind::TxImport,
        OpKind::ClaimPush,
        OpKind::ClaimCheck,
        OpKind::LogAppend,
        OpKind::MaskOp,
        OpKind::DeclCheck,
        OpKind::Event,
    ];
    pub fn stub_name(self) -> &'static str {
        match self {
            OpKind::Kernel => "kernel",
            OpKind::Copy => "copy",
            OpKind::TxAbsorb => "tx_absorb",
            OpKind::TxSqueeze => "tx_squeeze",
            OpKind::TxIndex => "tx_index",
            OpKind::TxSync => "tx_sync",
            OpKind::TxSeed => "tx_seed",
            OpKind::TxGrind => "tx_grind",
            OpKind::TxExport => "tx_export",
            OpKind::TxImport => "tx_import",
            OpKind::ClaimPush => "claim_push",
            OpKind::ClaimCheck => "claim_check",
            OpKind::LogAppend => "log_append",
            OpKind::MaskOp => "mask_op",
            OpKind::DeclCheck => "decl_check",
            OpKind::Event => "event",
        }
    }
}

/// A function of the `PlanKey` only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchRec {
    pub kernel: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub smem: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClampKind {
    Index { bound: u64 },
    Len { cap: u64 },
    Value { lo: u64, hi: u64 },
}

/// A data-derived index, length or value range clamped inside the kernel; a
/// clamp that changes a value sets this site's word (Y8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clamp {
    pub site: Site,
    pub what: ClampKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterKind {
    /// A row of the side-channel register (RZK rulings_b5 1.5).
    Listed,
    /// A library kernel (cuBLAS Ozaki digit GEMM): dense, constant flow,
    /// algorithm chosen from the public shape (N6).
    LibraryConstFlow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterId {
    pub name: &'static str,
    pub kind: RegisterKind,
}

/// A row of RZK/leak_list_v144.txt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeakRow(pub u8);

/// Rows an op may declare (ledger 5, 7, 9, 13; D_b 11; limb multiplicities
/// 27; the refusal bit 38).
pub const LEAK_ROWS_ALLOWED: [u8; 7] = [5, 7, 9, 11, 13, 27, 38];

impl LeakRow {
    pub fn allowed(self) -> bool {
        LEAK_ROWS_ALLOWED.contains(&self.0)
    }
}

/// Why an op may read a Secret region and write a Public or ProofLog one
/// (R2-1). Checked at 0x07 by `plan_privacy_boundary`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declass {
    None,
    /// Writes only roots or opening answers of a hiding commitment (mode 7).
    HidingCommit,
    /// Writes only masked messages (MSC rounds, H1-K3E rows, linear claims).
    Masked,
    /// Writes only values of the named leak-list row (D_b: row 11).
    DeclaredLeak(LeakRow),
    /// Public writes are refusal words only (the refusal bit is row 38).
    Refusal,
    /// The op is a `MaskOp`.
    MaskOp,
}

pub trait Op {
    fn name(&self) -> &'static str;
    fn kind(&self) -> OpKind;
    /// Enqueues only: on `cx.s0`, `cx.s2` for word and log copies, `cx.s4` for
    /// ClaimCheck. No D2H read, no sync, no allocation, no host branch on
    /// device data.
    fn run(&self, cx: &ExecCx) -> Result<(), ExecErr>;
    fn launches(&self) -> &[LaunchRec];
    fn reads(&self) -> &[Region];
    fn writes(&self) -> &[Region];
    fn secret_index(&self) -> Option<RegisterId>;
    fn sites(&self) -> &[Site];
    fn clamps(&self) -> &[Clamp];
    fn declass(&self) -> Declass;
    /// Set only by `MaskOp`.
    fn mask_kind(&self) -> Option<MaskKind>;
    fn layer_varying(&self) -> bool;
    /// Slices the op feeds to the transcript or the proof log (G-4 test).
    fn pub_sources(&self) -> &[PubSlice] {
        &[]
    }
}

/// The records of one op; ops delegate to it.
#[derive(Clone, Debug)]
pub struct OpMeta {
    pub name: &'static str,
    pub kind: OpKind,
    pub launches: Vec<LaunchRec>,
    pub reads: Vec<Region>,
    pub writes: Vec<Region>,
    pub secret_index: Option<RegisterId>,
    pub sites: Vec<Site>,
    pub clamps: Vec<Clamp>,
    pub declass: Declass,
    pub mask_kind: Option<MaskKind>,
    pub layer_varying: bool,
    pub pub_sources: Vec<PubSlice>,
}

impl OpMeta {
    pub fn new(name: &'static str, kind: OpKind) -> Self {
        Self {
            name,
            kind,
            launches: vec![],
            reads: vec![],
            writes: vec![],
            secret_index: None,
            sites: vec![],
            clamps: vec![],
            declass: Declass::None,
            mask_kind: None,
            layer_varying: false,
            pub_sources: vec![],
        }
    }
}

/// `impl Op` for a type with a `meta: OpMeta` field; `run` refuses by name.
macro_rules! impl_op_via_meta {
    ($t:ty) => {
        impl $crate::gpu1to1::gpures::op::Op for $t {
            fn name(&self) -> &'static str {
                self.meta.name
            }
            fn kind(&self) -> $crate::gpu1to1::gpures::op::OpKind {
                self.meta.kind
            }
            fn run(
                &self,
                _cx: &$crate::gpu1to1::gpures::exec::ExecCx,
            ) -> Result<(), $crate::gpu1to1::gpures::exec::ExecErr> {
                Err($crate::gpu1to1::gpures::exec::ExecErr::NotBuilt(self.meta.name))
            }
            fn launches(&self) -> &[$crate::gpu1to1::gpures::op::LaunchRec] {
                &self.meta.launches
            }
            fn reads(&self) -> &[$crate::gpu1to1::gpures::alloc::Region] {
                &self.meta.reads
            }
            fn writes(&self) -> &[$crate::gpu1to1::gpures::alloc::Region] {
                &self.meta.writes
            }
            fn secret_index(&self) -> Option<$crate::gpu1to1::gpures::op::RegisterId> {
                self.meta.secret_index
            }
            fn sites(&self) -> &[$crate::gpu1to1::gpures::alloc::Site] {
                &self.meta.sites
            }
            fn clamps(&self) -> &[$crate::gpu1to1::gpures::op::Clamp] {
                &self.meta.clamps
            }
            fn declass(&self) -> $crate::gpu1to1::gpures::op::Declass {
                self.meta.declass
            }
            fn mask_kind(&self) -> Option<$crate::gpu1to1::gpures::region::MaskKind> {
                self.meta.mask_kind
            }
            fn layer_varying(&self) -> bool {
                self.meta.layer_varying
            }
            fn pub_sources(&self) -> &[$crate::gpu1to1::gpures::region::PubSlice] {
                &self.meta.pub_sources
            }
        }
    };
}
pub(crate) use impl_op_via_meta;

/// A stub of any kind: refuses with `gpures: <name> not built`.
#[derive(Clone, Debug)]
pub struct StubOp {
    pub meta: OpMeta,
}

impl StubOp {
    pub fn new(kind: OpKind) -> Self {
        Self { meta: OpMeta::new(kind.stub_name(), kind) }
    }
    pub fn named(name: &'static str, kind: OpKind) -> Self {
        Self { meta: OpMeta::new(name, kind) }
    }
}
impl_op_via_meta!(StubOp);

/// Kernel clearance for private weights: a register row or a recorded SASS
/// taint pass per arch (file hash per kernel per arch). Empty by default.
#[derive(Clone, Debug, Default)]
pub struct TaintRegistry {
    pub passes: BTreeMap<(&'static str, Arch), [u8; 32]>,
}

/// Under 0x07 refuses an op whose kernel has neither a register row nor a
/// taint pass for the arch. The open profile has no such rule.
pub fn check_cleared(aud: &Auditor, ops: &[Box<dyn Op>], reg: &TaintRegistry) -> Result<(), PlanErr> {
    if !aud.is_private() {
        return Ok(());
    }
    for op in ops {
        if op.secret_index().is_some() {
            continue;
        }
        for l in op.launches() {
            if !reg.passes.contains_key(&(l.kernel, aud.arch())) {
                return Err(PlanErr(format!(
                    "gpures: kernel not cleared for private weights: {}",
                    l.kernel
                )));
            }
        }
    }
    Ok(())
}

/// Every op that declares a data-derived index declares a Clamp.
pub fn check_clamps(ops: &[Box<dyn Op>]) -> Result<(), PlanErr> {
    for op in ops {
        if op.secret_index().is_some() && op.clamps().is_empty() {
            return Err(PlanErr(format!("gpures: op with a data-derived index has no clamp: {}", op.name())));
        }
    }
    Ok(())
}

/// The ordered launch list of a plan: a function of the `PlanKey` only.
pub fn launch_list(ops: &[Box<dyn Op>]) -> Vec<LaunchRec> {
    ops.iter().flat_map(|o| o.launches().iter().cloned()).collect()
}
