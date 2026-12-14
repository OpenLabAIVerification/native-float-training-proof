//! `DevCapture`: the layer's captured witness as device regions.
//!
//! The field list is the FD-0 contract (`FWD3/data/fd0_capture_census.txt`): every
//! name below is a `HeadCapture`, `KvCapture`, `AttnCapture`, `MlpHalfWitness` or
//! `LayerCapture` field, and `needed_in` says which recompute phase reads it.
//! A producer asks `Field::needed_in(phase)` and does not compute a dropped field.
//! A consumer that asks for a dropped field gets a `Refused` that names it.

use super::arena::Region;
use super::Phase;
use std::sync::atomic::{AtomicU64, Ordering};

/// Per-q-head fields carry `idx = head`, per-kv fields `idx = kv group`, the rest 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    // Layer input and output.
    X,
    X3Wide,
    OutC,
    // Attention half, layer level.
    N1Wide,
    N1Op,
    X2Wide,
    X2,
    /// bf16 codes of x2 (the MLP input cast words), `Elem::U16`.
    X2Q,
    Attn,
    // Per kv group.
    KPre,
    KRoped,
    K,
    Kt,
    VPre,
    V,
    // Per q head.
    QPre,
    QRoped,
    Q,
    Scores,
    Scaled,
    Exp,
    Av,
    Num,
    AttnH,
    AvNorm,
    /// Reveal rows (host-visible by design, small): denominators and requant cells.
    Denom,
    DenomField,
    NumInt,
    Cells,
    // MLP half.
    Xc,
    Normed,
    NormedOp,
    /// E4M3 codes of the normed operand and of the h operand (bytes).
    NormedQ,
    HQ,
    Gate,
    Up,
    Silu,
    H,
    HOp,
    Out,
    /// U16 bf16 codes of `out_c` and of the layer output x3 (`out_c_q`, `x3_q`).
    OutCQ,
    X3Q,
}

impl Field {
    pub fn name(self) -> &'static str {
        match self {
            Field::X => "x",
            Field::X3Wide => "x3_wide",
            Field::OutC => "out_c",
            Field::N1Wide => "attn.n1_wide",
            Field::N1Op => "attn.n1_op",
            Field::X2Wide => "attn.x2_wide",
            Field::X2 => "attn.x2",
            Field::X2Q => "attn.x2_q",
            Field::Attn => "attn.attn",
            Field::KPre => "kv.k_pre",
            Field::KRoped => "kv.k_roped",
            Field::K => "kv.k",
            Field::Kt => "kv.kt",
            Field::VPre => "kv.v_pre",
            Field::V => "kv.v",
            Field::QPre => "head.q_pre",
            Field::QRoped => "head.q_roped",
            Field::Q => "head.q",
            Field::Scores => "head.scores",
            Field::Scaled => "head.scaled",
            Field::Exp => "head.exp",
            Field::Av => "head.av",
            Field::Num => "head.num",
            Field::AttnH => "head.attn_h",
            Field::AvNorm => "head.av_norm",
            Field::Denom => "head.denom",
            Field::DenomField => "head.denom_field",
            Field::NumInt => "head.num_int",
            Field::Cells => "head.cells",
            Field::Xc => "mlp.xc",
            Field::Normed => "mlp.normed",
            Field::NormedOp => "mlp.normed_op",
            Field::NormedQ => "mlp.normed_q",
            Field::HQ => "mlp.h_q",
            Field::Gate => "mlp.gate",
            Field::Up => "mlp.up",
            Field::Silu => "mlp.silu",
            Field::H => "mlp.h",
            Field::HOp => "mlp.h_op",
            Field::Out => "mlp.out",
            Field::OutCQ => "mlp.out_c_q",
            Field::X3Q => "x3_q",
        }
    }

    /// Does a reader exist in `phase` (open profile, v4, K-ATTN P2 exp path)?
    /// F0 keeps no capture. `scores` and `scaled` have no reader in F1 or F2;
    /// `exp` and `attn_h` are read only by the P4 port body (F2).
    pub fn needed_in(self, phase: Phase) -> bool {
        match phase {
            Phase::F0 => false,
            Phase::F1 => !matches!(self, Field::Scores | Field::Scaled | Field::Exp | Field::AttnH),
            Phase::F2 => !matches!(self, Field::Scores | Field::Scaled),
        }
    }
}

/// A refusal that names the field and the phase. The text is the contract:
/// a gate greps for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub field: Field,
    pub idx: usize,
    pub phase: Phase,
    pub why: &'static str,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fwdmod: capture field `{}[{}]` {} in {:?}", self.field.name(), self.idx, self.why, self.phase)
    }
}

/// Public exponents the verifier recomputes (the exponent ledger rows).
/// F1 and F2 take them from the F0 ledger (`known = true`): a half CHECKS its
/// device-derived value against the field and sets a refusal word on a
/// difference. In F0 (`known = false`) the MLP-side data-derived fields
/// (`h`, `h_op`, `out`, `out_c`, `x3`) are 0 and unread: M computes them on the
/// device and publishes them as scalar words, read once at finish.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fracs {
    pub known: bool,
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,
    pub avn: Option<u32>,
    pub xc: u32,
    pub gate: u32,
    pub h: u32,
    pub h_op: u32,
    /// `out` wide exponent as the host reports it (`LayerCapture::out_frac`).
    pub out: u32,
    /// `out_cast_fracs(out, (h - h_op) + sigma)`: the lifted wide exponent and the
    /// bf16 target exponent of the `out` cast. `out_target == out_c`.
    pub out_wide: u32,
    pub out_target: u32,
    pub out_c: u32,
    pub x3: u32,
    /// The normed edge: the wide `normed` exponent, its fp8 operand exponent, and
    /// the operand scale shift sigma (`out_shift = (h - h_op) + sigma`).
    pub normed: u32,
    pub normed_op: u32,
    pub sigma: i64,
    /// A's output frac (`x2 = bf16(x + attn)`), the down weight's leaf frac and
    /// its mantissa bits: public leaf reads of the F0 pass, memoized by the
    /// weight registry (no scan in F1 and F2).
    pub x2: u32,
    pub s_down: u32,
    pub down_bits: u32,
}

#[derive(Debug)]
pub struct DevCapture {
    pub phase: Phase,
    pub layer: usize,
    pub fracs: Fracs,
    slots: Vec<(Field, usize, Region)>,
}

static DL_CALLS: AtomicU64 = AtomicU64::new(0);
static DL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Counted downloads since process start: `(calls, bytes)`.
pub fn download_census() -> (u64, u64) {
    (DL_CALLS.load(Ordering::Relaxed), DL_BYTES.load(Ordering::Relaxed))
}

impl DevCapture {
    pub fn new(phase: Phase, layer: usize) -> Self {
        DevCapture { phase, layer, fracs: Fracs::default(), slots: Vec::new() }
    }

    /// Move a region in. A field no reader needs in this phase is refused:
    /// the producer must have skipped it.
    pub fn put(&mut self, field: Field, idx: usize, r: Region) -> Result<(), Refused> {
        if !field.needed_in(self.phase) {
            return Err(Refused { field, idx, phase: self.phase, why: "has no reader and is not produced" });
        }
        if self.slots.iter().any(|s| s.0 == field && s.1 == idx) {
            return Err(Refused { field, idx, phase: self.phase, why: "was put twice" });
        }
        self.slots.push((field, idx, r));
        Ok(())
    }

    pub fn get(&self, field: Field, idx: usize) -> Result<Region, Refused> {
        if !field.needed_in(self.phase) {
            return Err(Refused { field, idx, phase: self.phase, why: "was dropped" });
        }
        self.slots
            .iter()
            .find(|s| s.0 == field && s.1 == idx)
            .map(|s| s.2)
            .ok_or(Refused { field, idx, phase: self.phase, why: "was not produced" })
    }

    /// Record a host read of `bytes`: a counted download. The reader (the P2
    /// build, the P4 port body) calls this beside its D2H, and the census line
    /// prints the total per phase.
    pub fn note_download(bytes: usize) {
        DL_CALLS.fetch_add(1, Ordering::Relaxed);
        DL_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Secret regions held by this capture, for the layer-end scrub check.
    pub fn secret_bytes(&self) -> usize {
        self.slots.iter().filter(|s| s.2.secret).map(|s| s.2.bytes()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu1to1::fwdmod::arena::{Alloc, Elem, Sizer};

    #[test]
    fn dropped_field_refuses_by_name() {
        let mut z = Sizer::new();
        let r = z.alloc_secret("s", 8, Elem::Gl64).unwrap();
        let mut c = DevCapture::new(Phase::F1, 3);
        let e = c.put(Field::Scores, 2, r).unwrap_err();
        assert!(e.to_string().contains("`head.scores[2]`") && e.to_string().contains("F1"), "{e}");
        assert!(c.get(Field::Exp, 0).unwrap_err().to_string().contains("was dropped"));
        c.put(Field::Q, 0, r).unwrap();
        assert_eq!(c.get(Field::Q, 0).unwrap(), r);
        assert!(c.put(Field::Q, 0, r).is_err());
        let mut c2 = DevCapture::new(Phase::F2, 0);
        c2.put(Field::Exp, 1, r).unwrap();
        assert!(c2.put(Field::Scaled, 0, r).is_err());
        assert!(c2.get(Field::AttnH, 0).unwrap_err().to_string().contains("was not produced"));
    }
}
