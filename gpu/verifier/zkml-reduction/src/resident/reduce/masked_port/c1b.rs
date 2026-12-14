//! Z2-A1 (D-27F, Opus G1): the C1b DEV byte 0xF5 and its per-part clear list.
//!
//! The 13 clear parts of Part F (`clear11_counts.txt`) are each a named [`ClearPart`]. At 0xF5 a
//! clear form of a part is accepted only while the part is on [`CLEAR_AT_C1B`]; a part removed
//! from the list is refused by its own name ([`ClearPart::name`]). The list started as a copy of
//! all 13 parts: each slice removes the parts it masks. The C1b exit length is the lead's call
//! (blueprint target 10), not an empty list.
//!
//! 0xF4 is frozen: the C1a lists (`CLEAR_AT_C1A`, `VF_AT_C1A`, `VF_C_AT_C1A`,
//! `RS_LINK_OFF_BYTE`) are not touched, and every gate here is inert at any byte but 0xF5.
//! The structural site sets (what a reader decodes in clear) stay the C1a sets at both Part F
//! bytes, except the head sites of parts 1 and 2, which `clear_decode` re-keys at 0xF5
//! (`head_masked_at`): the list decides acceptance, not the wire form.
use super::{statement_byte, VF_AT_C1A, VF_C_AT_C1A};
use std::cell::Cell;
#[cfg(any(test, feature = "test-support"))]
use std::cell::RefCell;

/// The 13 clear parts of Part F, numbered as in `clear11_counts.txt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClearPart {
    /// 1: the logit-row batch (`logit_row_batch`).
    LogitRowBatch = 1,
    /// 2: the row-scale batch (`rowscale_batch`).
    RowscaleBatch,
    /// 3: the head tie sum-check (`tie`, `logits_final`).
    HeadTie,
    /// 4: the head norm sum-check (`norm`, `u_final`, `x_final_final`).
    HeadNorm,
    /// 5: the row scales in clear, committed-scale link off (CC-47).
    RowscaleLinkOff,
    /// 6: the `av_mm` class A final.
    AvFinal,
    /// 7: the other 8 class A finals.
    VfinalA,
    /// 8: the class C finals.
    ClassC,
    /// 9: the range tie clear value (`w_at`).
    RangeTie,
    /// 10: the exp split (`hp.split`).
    ExpSplit,
    /// 11: the range multiplicity (`m_at`).
    RangeMult,
    /// 12: the head `rowscale_out`.
    RowscaleOutHead,
    /// 13: the weight DS activation final `c`.
    WdsActFinal,
}

impl ClearPart {
    /// All 13 parts, in part order.
    pub const ALL: [ClearPart; 13] = [
        ClearPart::LogitRowBatch,
        ClearPart::RowscaleBatch,
        ClearPart::HeadTie,
        ClearPart::HeadNorm,
        ClearPart::RowscaleLinkOff,
        ClearPart::AvFinal,
        ClearPart::VfinalA,
        ClearPart::ClassC,
        ClearPart::RangeTie,
        ClearPart::ExpSplit,
        ClearPart::RangeMult,
        ClearPart::RowscaleOutHead,
        ClearPart::WdsActFinal,
    ];

    /// The part number, 1 to 13.
    pub fn number(self) -> usize {
        self as usize
    }

    /// The refusal name of the part at 0xF5 when it is off [`CLEAR_AT_C1B`].
    pub fn name(self) -> &'static str {
        NAME_C1B_PART[self.number() - 1]
    }
}

/// The refusal name of each part, in part order (unique, each carries its part number).
pub const NAME_C1B_PART: [&str; 13] = [
    "C1b clear part 1 logit_row_batch not on CLEAR_AT_C1B",
    "C1b clear part 2 rowscale_batch not on CLEAR_AT_C1B",
    "C1b clear part 3 head tie not on CLEAR_AT_C1B",
    "C1b clear part 4 head norm not on CLEAR_AT_C1B",
    "C1b clear part 5 row scales in clear (link off) not on CLEAR_AT_C1B",
    "C1b clear part 6 av_mm final not on CLEAR_AT_C1B",
    "C1b clear part 7 class A finals not on CLEAR_AT_C1B",
    "C1b clear part 8 class C finals not on CLEAR_AT_C1B",
    "C1b clear part 9 range tie not on CLEAR_AT_C1B",
    "C1b clear part 10 exp split not on CLEAR_AT_C1B",
    "C1b clear part 11 range multiplicity not on CLEAR_AT_C1B",
    "C1b clear part 12 head rowscale_out not on CLEAR_AT_C1B",
    "C1b clear part 13 weight DS activation final not on CLEAR_AT_C1B",
];

/// The C1b clear list. Z2-A1 started it as all 13 parts. Z2-B (head form A, E-32) removes
/// parts 1 and 2: the logit-row batch and the row-scale batch are masked head port units at
/// 0xF5. Part 12 (`rowscale_out`) stays: the head tie, the norm and the tie factors read the
/// clear `rowscale_out` (parts 3, 4), so removing it needs Z-L12, not form A (READY_Z2_B_HEAD_A
/// section 3). Each later slice removes the parts it masks; the exit length is the lead's call.
/// Read only at 0xF5.
pub const CLEAR_AT_C1B: [ClearPart; 11] = [
    ClearPart::HeadTie,
    ClearPart::HeadNorm,
    ClearPart::RowscaleLinkOff,
    ClearPart::AvFinal,
    ClearPart::VfinalA,
    ClearPart::ClassC,
    ClearPart::RangeTie,
    ClearPart::ExpSplit,
    ClearPart::RangeMult,
    ClearPart::RowscaleOutHead,
    ClearPart::WdsActFinal,
];

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static LIST_TEST: RefCell<Option<Vec<ClearPart>>> = const { RefCell::new(None) };
    static IGNORE_LIST_TEST: Cell<bool> = const { Cell::new(false) };
}
thread_local! {
    static LAST: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// The list in force: [`CLEAR_AT_C1B`], or a test's shorter list.
pub fn c1b_list() -> Vec<ClearPart> {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = LIST_TEST.with(|c| c.borrow().clone()) {
        return v;
    }
    CLEAR_AT_C1B.to_vec()
}

/// Is `part` on the list in force? (A test mutant may ignore the list.)
pub fn c1b_listed(part: ClearPart) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if IGNORE_LIST_TEST.with(|c| c.get()) {
        return true;
    }
    c1b_list().contains(&part)
}

/// Gate of a clear form of `part` at statement byte `stmt`: inert at every byte but 0xF5; at
/// 0xF5 the part must be on the list, else its name is the refusal (and the last one kept).
pub fn c1b_gate_byte(stmt: u8, part: ClearPart) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::is_c1b(stmt) || c1b_listed(part) {
        return Ok(());
    }
    let n = part.name();
    LAST.with(|c| c.set(Some(n)));
    Err(n)
}

/// [`c1b_gate_byte`] at the thread's statement byte (the byte `set_statement_byte` adopted).
pub fn c1b_gate(part: ClearPart) -> Result<(), &'static str> {
    c1b_gate_byte(statement_byte(), part)
}

/// [`c1b_gate`] for a verifier body that returns `Option`: `false` after the refusal line.
pub fn c1b_check(part: ClearPart, at: &str) -> bool {
    match c1b_gate(part) {
        Ok(()) => true,
        Err(name) => {
            eprintln!("[V4] REFUSED {name} ({at})");
            // keep the name in the version-4 driver when one runs (no-op otherwise)
            let _ = crate::skel::v4port::named::<()>(name);
            false
        }
    }
}

/// [`c1b_gate`] as the refusal of a verifier that returns `Refused`.
pub fn c1b_refused(part: ClearPart) -> Result<(), crate::skel::v4v::Refused> {
    c1b_refused_byte(statement_byte(), part)
}

/// [`c1b_refused`] at an explicit statement byte (a caller that holds SB14).
pub fn c1b_refused_byte(stmt: u8, part: ClearPart) -> Result<(), crate::skel::v4v::Refused> {
    c1b_gate_byte(stmt, part).map_err(|n| crate::skel::v4v::Refused { site: crate::skel::v4v::V4Site::Statement, why: n.to_string() })
}

/// The name of the last C1b refusal on this thread, cleared by the read.
pub fn take_c1b_refusal() -> Option<&'static str> {
    LAST.with(|c| c.take())
}

/// The part of a clear batch site (`CLEAR_AT_C1A` sites): parts 1 and 2.
pub fn part_of_clear_site(site: &str) -> Option<ClearPart> {
    match site {
        "logit_row_batch" => Some(ClearPart::LogitRowBatch),
        "rowscale_batch" => Some(ClearPart::RowscaleBatch),
        _ => None,
    }
}

/// The part of a clear final (call `site`, `kind`, `atom`): class C (8) when on `VF_C_AT_C1A`,
/// else `av_mm` (6) or another class A kind (7) when on `VF_AT_C1A`.
pub fn vf_part(site: &str, kind: &str, atom: usize) -> Option<ClearPart> {
    let on = |l: &[(&str, &str, usize, usize)]| l.iter().any(|&(s, k, a, _)| s == site && k == kind && a == atom);
    if on(&VF_C_AT_C1A) {
        Some(ClearPart::ClassC)
    } else if on(&VF_AT_C1A) {
        Some(if site == "av_mm" { ClearPart::AvFinal } else { ClearPart::VfinalA })
    } else {
        None
    }
}

/// Test hook: while alive, the list in force is [`CLEAR_AT_C1B`] without `parts`.
#[cfg(any(test, feature = "test-support"))]
pub struct C1bListGuard(Option<Vec<ClearPart>>);

#[cfg(any(test, feature = "test-support"))]
impl C1bListGuard {
    /// The full 13-part list without `parts` (the Z2-A1 baseline: every part still listed).
    pub fn without(parts: &[ClearPart]) -> Self {
        Self::exactly(&ClearPart::ALL.iter().copied().filter(|p| !parts.contains(p)).collect::<Vec<_>>())
    }

    /// Exactly `parts` as the list in force (a test of the list of record uses
    /// [`CLEAR_AT_C1B`] itself, or no guard).
    pub fn exactly(parts: &[ClearPart]) -> Self {
        let prev = LIST_TEST.with(|c| c.borrow_mut().replace(parts.to_vec()));
        let _ = take_c1b_refusal();
        C1bListGuard(prev)
    }

    /// The list-ignoring mutant: every part reads as listed, whatever the list holds.
    pub fn ignoring_list(parts: &[ClearPart]) -> (Self, IgnoreGuard) {
        let g = Self::without(parts);
        IGNORE_LIST_TEST.with(|c| c.set(true));
        (g, IgnoreGuard(()))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for C1bListGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        LIST_TEST.with(|c| *c.borrow_mut() = prev);
    }
}

/// Ends the list-ignoring mutant.
#[cfg(any(test, feature = "test-support"))]
pub struct IgnoreGuard(());

#[cfg(any(test, feature = "test-support"))]
impl Drop for IgnoreGuard {
    fn drop(&mut self) {
        IGNORE_LIST_TEST.with(|c| c.set(false));
    }
}
