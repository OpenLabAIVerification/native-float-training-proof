//! Exec skeleton, guard points, abort (design 6.2.10, 6.2.11).

use super::alloc::Region;
use super::key::PlanKey;
use super::not_built_text;

/// A guard point is the first op that absorbs the guarded data, or a root or
/// value derived from it, into any chain, so a refusal comes before any
/// challenge drawn from that data (r2.1). H0 does not enqueue that op before
/// it has read the site's word from an async D2H recorded right after the
/// site's last kernel. Y8: these are the only places the host reads words
/// mid-proof. Variants of l are per layer. In proof order:
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GuardPoint {
    /// F0 end, before MR14 (the first commitment): cast bounds, fiber, requant
    /// preconditions, forward guards. 1 drain per proof, outside PROVE.
    Gp0,
    /// End of the P2(l) build, before the C2P_MAIN(l) root absorb on C_l:
    /// WITDEV port-vs-D1, build refusals, F1 DeclCheck.
    GpP2,
    /// End of P2(L-1), before the Head's first squeeze: P2 order-guard words
    /// and the Ozaki guard of every layer.
    Gp1,
    /// End of the F2 forward of P4(l), every layer incl. L-1, before the
    /// first port absorb of layer l on t: F2 DeclCheck, F2 forward guards.
    GpF2,
    /// End of the P4(l) rebuild (none at L-1), before the first root absorb
    /// of layer l's prologue: "P4 rebuild differs from P2".
    Gp2,
    /// End of the layer body, before the T1 roots of the C2' prefix. The one
    /// named EXCEPTION to the definition: an in-unit refusal guards data that
    /// the unit absorbs round by round, so a literal read needs a sync in each
    /// of about 119 units per layer (0.1 to 1.1 s per proof), not taken. The
    /// challenges stay on the device, no byte leaves before Gp4.
    Gp3,
    /// Proof end, before the file (the seal): every word not yet read, the
    /// ClaimCheck words from S4, the seed word, H1's verdict.
    Gp4,
}

impl GuardPoint {
    pub const ALL: [GuardPoint; 7] = [
        GuardPoint::Gp0,
        GuardPoint::GpP2,
        GuardPoint::Gp1,
        GuardPoint::GpF2,
        GuardPoint::Gp2,
        GuardPoint::Gp3,
        GuardPoint::Gp4,
    ];
    /// What the host reads here, for the type docs and the plan printout.
    pub fn reads(self) -> &'static str {
        match self {
            GuardPoint::Gp0 => "F0 words of every layer, before MR14",
            GuardPoint::GpP2 => "build words of layer l, before its main root absorb",
            GuardPoint::Gp1 => "P2 order and Ozaki words of every layer, before the first challenge",
            GuardPoint::GpF2 => "F2 words of layer l, before its first port absorb",
            GuardPoint::Gp2 => "rebuild words of layer l, before its first prologue root",
            GuardPoint::Gp3 => "body words of layer l, before its T1 roots (the exception)",
            GuardPoint::Gp4 => "all remaining words and the seal verdict, before the file",
        }
    }
    /// Only Gp3 is read after the data it guards is absorbed.
    pub fn is_named_exception(self) -> bool {
        self == GuardPoint::Gp3
    }
}

/// H1 runs at most this many layers behind H0; the ring holds 2 layers.
pub const H1_LAG_LAYERS: u16 = 1;
/// Host-blocking waits per layer (G-2).
pub const MAX_HOST_WAITS_PER_LAYER: u32 = 4;

/// Host-side stream handle (no device in GR-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    pub layers: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct ExecCx {
    pub s0: Stream,
    pub s2: Stream,
    pub s3: Stream,
    pub s4: Stream,
    pub desc: Region,
    pub ring: Ring,
}

impl ExecCx {
    /// A context with no device behind it, for stubs and host tests.
    pub fn stub() -> Self {
        Self {
            s0: Stream(0),
            s2: Stream(2),
            s3: Stream(3),
            s4: Stream(4),
            desc: Region { ptr: 0, off: 0, len: 0, elem: super::alloc::Elem::U32, secret: false },
            ring: Ring { layers: 2 },
        }
    }
}

/// Flag of the per-op compare (2.4).
pub const FLAG_GPURES_COMPARE: &str = "ZKML_GPURES_COMPARE";

/// The per-op compare downloads declared outputs, Secret regions included:
/// refused under 0x07 unless the build carries the test seed (R2-4). The
/// lock-step flag compares chain digests only and stays allowed.
pub fn check_compare_flag(aud: &super::key::Auditor, test_seed_build: bool) -> Result<(), super::PlanErr> {
    if aud.is_private() && !test_seed_build {
        return Err(super::PlanErr(
            "gpures: per-op compare under private weights needs the test-seed build".into(),
        ));
    }
    Ok(())
}

/// Device layer descriptor (Public): layer-long data offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerDesc {
    pub layer: u16,
    pub weight_codes: u64,
    pub checkpoint_x: u64,
    pub kept_tree: u64,
    pub deferred_h: u64,
    pub chain_slot: u32,
    pub claim_off: u32,
    pub log_off: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecErr {
    /// A refusal word fired: stop enqueueing, drain S0, S2, S3, S4, scrub-all,
    /// join H1, wipe the host copies (`abort`), write no file. The word is 0
    /// or 1 under 0x07.
    Refused { site: &'static str, word: u32 },
    NotBuilt(&'static str),
}

impl ExecErr {
    /// The refusal of a fired site. Under 0x07 the word is clamped to 1: the
    /// raw value may carry the index and never leaves.
    pub fn refused(aud: &super::key::Auditor, site: &'static str, raw: u32) -> Self {
        let word = if aud.is_private() { raw.min(1) } else { raw };
        ExecErr::Refused { site, word }
    }
}

impl std::fmt::Display for ExecErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecErr::Refused { site, word } => write!(f, "{site} (word {word})"),
            ExecErr::NotBuilt(n) => f.write_str(&not_built_text(n)),
        }
    }
}
impl std::error::Error for ExecErr {}

pub struct Exec {
    pub cx: ExecCx,
}

impl Exec {
    pub fn new(cx: ExecCx) -> Self {
        Self { cx }
    }
    pub fn run(&mut self, _key: &PlanKey, _layer: u16) -> Result<(), ExecErr> {
        Err(ExecErr::NotBuilt("exec"))
    }
}

/// The host copies of one attempt that hold proof-side data (R3-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HostCopy {
    /// Pinned ring slots: ProofLog and LayerWords.
    Ring,
    /// H2's decoded LayerProof structures.
    H2Structs,
    /// H2's serialised buffer.
    H2Buf,
    /// H1's replay copies.
    H1Copies,
}

impl HostCopy {
    pub const ALL: [HostCopy; 4] = [HostCopy::Ring, HostCopy::H2Structs, HostCopy::H2Buf, HostCopy::H1Copies];
    fn slot(self) -> usize {
        self as usize
    }
}

/// Written words of every host copy, with a high-water mark that survives the
/// wipe so a gate can tell an empty run from a clean one.
#[derive(Debug, Default)]
pub struct AttemptCopies {
    bufs: [Vec<u8>; 4],
    written: [usize; 4],
    high_water: [usize; 4],
}

impl AttemptCopies {
    pub fn new() -> Self {
        Self::default()
    }
    /// Appends `bytes` to a copy (the producer side).
    pub fn write(&mut self, c: HostCopy, bytes: &[u8]) {
        let i = c.slot();
        self.bufs[i].extend_from_slice(bytes);
        self.written[i] = self.bufs[i].len();
        self.high_water[i] = self.high_water[i].max(self.written[i]);
    }
    /// Volatile zero stores over the copy (shared `wipe::scrub_vec`, no new
    /// unsafe here); the capacity is zeroed, which covers the written words.
    fn wipe_one(&mut self, c: HostCopy) {
        let i = c.slot();
        zkml_reduction::wipe::scrub_vec(&mut self.bufs[i]);
        self.written[i] = 0;
    }
    /// The abort wipe: the ring, H2's structures and buffer, H1's copies.
    pub fn abort_wipe(&mut self) {
        for c in HostCopy::ALL {
            self.wipe_one(c);
        }
    }
    /// Under 0x07 the ring slots are also wiped after the file write.
    pub fn wipe_ring_after_file(&mut self, aud: &super::key::Auditor) {
        if aud.is_private() {
            self.wipe_one(HostCopy::Ring);
        }
    }
    /// Test hook: nonzero bytes left in a copy.
    #[cfg(any(test, feature = "c2p_test_seed"))]
    pub fn nonzero_bytes(&self, c: HostCopy) -> usize {
        self.bufs[c.slot()].iter().filter(|b| **b != 0).count()
    }
    /// Test hook: the abort wipe with 1 copy skipped (a planted fault).
    #[cfg(any(test, feature = "c2p_test_seed"))]
    pub fn abort_wipe_skipping(&mut self, skip: HostCopy) {
        for c in HostCopy::ALL {
            if c != skip {
                self.wipe_one(c);
            }
        }
    }
    /// Test hook: bytes ever written to a copy.
    #[cfg(any(test, feature = "c2p_test_seed"))]
    pub fn high_water(&self, c: HostCopy) -> usize {
        self.high_water[c.slot()]
    }
}

/// Abort: wipes the host copies, then returns the refusal (the device scrub
/// and the stream drains come first in the executor).
pub fn abort(
    aud: &super::key::Auditor,
    copies: &mut AttemptCopies,
    site: &'static str,
    raw: u32,
) -> ExecErr {
    copies.abort_wipe();
    ExecErr::refused(aud, site, raw)
}
