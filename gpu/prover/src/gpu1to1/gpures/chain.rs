//! Chains, transcript ops and hand-off ops (design 6.2.6).
//!
//! Every Tx op takes a `PubSlice` only (G-4): no secret value enters t or a
//! C_l. Builders refuse by name; `run` refuses `gpures: <op> not built`.

use super::alloc::{Region, Site, WordId};
use super::op::{impl_op_via_meta, Clamp, ClampKind, LaunchRec, OpKind, OpMeta};
use super::region::PubSlice;
use super::words::WordClass;
use super::PlanErr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Chain {
    /// The port transcript (SHA-256).
    T,
    /// Typed BLAKE3 chain of layer l.
    C(u16),
    /// Group-end chain of layer l_b.
    Group(u16),
    /// Proof-end chain.
    End,
}

/// The byte image of each `transcript.rs` method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Bytes,
    Base,
    Ext3,
    Records { width: u32 },
    Indices,
    IndicesPacked { width: u8 },
    U64,
    I64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    Legacy(Method),
    Typed(&'static str),
    TView(&'static str),
}

/// A length: fixed, or a device word with a cap (the cap is a Clamp).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Len {
    Fixed(u64),
    Word { id: WordId, cap: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncFrame {
    /// fasr-skel/v1/sync
    SkelSync,
    /// skel/port_sync
    PortSync,
}

/// Device chains. t holds a `ShaState` (112 B); the others a `B3State`.
#[derive(Clone, Copy, Debug)]
pub struct DevChains {
    pub t: Region,
    pub c: Region,
    pub counters: Region,
    pub event_log: Region,
}

/// BLAKE3 chain state, as the existing tx_state forms (GPU-TX2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B3State {
    pub s: [u8; 32],
    pub idx: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSlot(pub u32);

pub fn base_field_refusal(tag: &str) -> String {
    format!("REFUSED: base-field challenge at statement version 4 ({tag})")
}

macro_rules! tx_op {
    ($(#[$m:meta])* $name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Debug)]
        pub struct $name {
            $(pub $f: $t,)*
            pub meta: OpMeta,
        }
        impl_op_via_meta!($name);
    };
}

tx_op!(TxAbsorb { chain: Chain, frame: Frame, src: PubSlice, len: Len });
tx_op!(TxSqueeze { chain: Chain, tag: &'static str, k: u32, dst: PubSlice });
tx_op!(TxIndex { chain: Chain, tag: &'static str, n: u64, dst: PubSlice });
tx_op!(TxSync { from: Chain, to: Chain, frame: SyncFrame });
tx_op!(
    /// C_l = new_chain(FULL_LABEL, field_id, pd_l), pd_l = param_digest(t
    /// digest, st_l) (spec 11.7 (a) 2).
    TxSeed { chain: Chain, st: PubSlice }
);
tx_op!(
    /// One kernel loops over nonce batches until one passes and keeps the
    /// least passing nonce (atomicMin): no host loop, graph capture holds.
    TxGrind { chain: Chain, w: u32, nonce_dst: PubSlice }
);
tx_op!(TxExport { chain: Chain, dst: PinnedSlot });
tx_op!(TxImport { chain: Chain, src: PinnedSlot });

impl TxAbsorb {
    /// A `Len::Word` needs a clamp site: the cap is enforced in the kernel.
    pub fn new(chain: Chain, frame: Frame, src: PubSlice, len: Len, clamp_site: Option<Site>) -> Result<Self, PlanErr> {
        let mut meta = OpMeta::new("tx_absorb", OpKind::TxAbsorb);
        meta.reads.push(src.r);
        meta.pub_sources.push(src);
        meta.layer_varying = true;
        if let Len::Word { id, cap } = len {
            if id.class() != WordClass::Public {
                return Err(PlanErr("gpures: a word that is not Public sets an absorbed length: tx_absorb".into()));
            }
            let site = clamp_site
                .ok_or_else(|| PlanErr("gpures: variable length without a clamp site: tx_absorb".into()))?;
            meta.sites.push(site);
            meta.clamps.push(Clamp { site, what: ClampKind::Len { cap } });
        }
        Ok(Self { chain, frame, src, len, meta })
    }
}

impl TxSqueeze {
    /// k must be 3 (GF(p^3)); any other k is refused by name.
    pub fn new(chain: Chain, tag: &'static str, k: u32, dst: PubSlice) -> Result<Self, PlanErr> {
        if k != 3 {
            return Err(PlanErr(base_field_refusal(tag)));
        }
        let mut meta = OpMeta::new("tx_squeeze", OpKind::TxSqueeze);
        meta.writes.push(dst.r);
        meta.launches.push(LaunchRec { kernel: "k_txs_squeeze", grid: [1, 1, 1], block: [1, 1, 1], smem: 0 });
        Ok(Self { chain, tag, k, dst, meta })
    }
}

impl TxIndex {
    pub fn new(chain: Chain, tag: &'static str, n: u64, dst: PubSlice) -> Result<Self, PlanErr> {
        if n == 0 {
            return Err(PlanErr(format!("gpures: index range 0: {tag}")));
        }
        let mut meta = OpMeta::new("tx_index", OpKind::TxIndex);
        meta.writes.push(dst.r);
        Ok(Self { chain, tag, n, dst, meta })
    }
}

impl TxSync {
    pub fn new(from: Chain, to: Chain, frame: SyncFrame) -> Result<Self, PlanErr> {
        if from == to {
            return Err(PlanErr("gpures: sync of a chain with itself".into()));
        }
        Ok(Self { from, to, frame, meta: OpMeta::new("tx_sync", OpKind::TxSync) })
    }
}

impl TxSeed {
    pub fn new(chain: Chain, st: PubSlice) -> Result<Self, PlanErr> {
        if chain == Chain::T {
            return Err(PlanErr("gpures: TxSeed on t (only C_l, group and end chains are seeded)".into()));
        }
        let mut meta = OpMeta::new("tx_seed", OpKind::TxSeed);
        meta.reads.push(st.r);
        meta.pub_sources.push(st);
        meta.layer_varying = true;
        Ok(Self { chain, st, meta })
    }
}

impl TxGrind {
    pub fn new(chain: Chain, w: u32, nonce_dst: PubSlice) -> Result<Self, PlanErr> {
        if w == 0 || w > 64 {
            return Err(PlanErr("gpures: grind width outside 1..=64".into()));
        }
        let mut meta = OpMeta::new("tx_grind", OpKind::TxGrind);
        meta.writes.push(nonce_dst.r);
        Ok(Self { chain, w, nonce_dst, meta })
    }
}

impl TxExport {
    /// Integration trees only: each is a counted sync point of its step.
    pub fn new(chain: Chain, dst: PinnedSlot) -> Self {
        Self { chain, dst, meta: OpMeta::new("tx_export", OpKind::TxExport) }
    }
}

impl TxImport {
    pub fn new(chain: Chain, src: PinnedSlot) -> Self {
        Self { chain, src, meta: OpMeta::new("tx_import", OpKind::TxImport) }
    }
}
