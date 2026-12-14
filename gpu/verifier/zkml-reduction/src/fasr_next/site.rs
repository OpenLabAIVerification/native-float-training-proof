//! Names for every verifier check, for the mutation gate and the harness.
//!
//! [`check`] refuses at a named site unless a test disabled it ([`mutate`]);
//! [`reject`] records which check refused, so a forgery test asserts the RIGHT
//! check refused. Outside `test-support` builds nothing is recorded or off.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Site {
    /// Lengths and counts (never disabled: indexing depends on it).
    ProofShape = 0,
    Statement,
    ScRoundSum,
    FtRootZero,
    FtLayerRelation,
    RangeLeafP,
    RangeRepsEqual,
    CastFinal,
    CastOpen,
    CodeLeafP,
    CodeRepsEqual,
    CodeOpen,
    YTabLeafQ,
    YTabRepsEqual,
    YTabLeafP,
    YOpen,
    RangeTabLeafQ,
    RangeTabRepsEqual,
    MrOpen,
    LsIdentity,
    RangeIdentity,
    IpFinal,
    IpSlotCombine,
    ReqParams,
    ReqDenom,
    ReqFinal,
    ReqOpen,
    HidingBudget,
    ExpSplit,
    ExpFinal,
    ExpOpen,
    ExpZetaOpen,
    SmaxFinal,
    SmaxOpen,
    ExpLeafP,
    ExpRepsEqual,
    ExpTabLeafQ,
    ExpTabRepsEqual,
    ExpTabLeafP,
    ExpLsIdentity,
    ExpIpFinal,
    ExpIpSlotCombine,
    ExpHiZero,
    ExpYOpen,
    TranscriptOrder,
    /// Rule L6' at `mlp.h` (statement version 3): `h_frac = h_an`.
    MlpHRow,
    /// "mlp.h frac F outside [10, 53]" (spec 10.18 (c2)).
    MlpHFracF,
    /// "mlp.h block frac below 10" (spec 10.18 (c2)).
    MlpHBlockFrac,
    /// Refused: `LayerStmt::version` (the auditor-held `stmt_version`) is not
    /// 2 or 3, or version 2 with an option (c) `mlp.h` instance (S-V.1).
    StmtVersion,
    /// Refused: version 3 and the option (c) `mlp.h` instance is missing, or
    /// a version-2-only form (PIERRE480, AWAY fp8, plain kind-H) is present.
    StmtVerForm,
    /// MSC block placement: the instance's blocks leave the `2^18` cell slot.
    MscSlot,
    /// O_end base opening of oracle 6 does not match the absorbed root.
    MscBaseOpen,
    /// "linear claim with fewer than 2 terms" (spec 11.6 (b)).
    LinFewTerms,
    /// "linear claim with a repeated term".
    LinRepeat,
    /// "linear claim term on the mask".
    LinOnMask,
    /// "weight claim in clear" (single claim on a weight slot, private weights).
    LinInClear,
    /// Terms or claims not in the canonical encoded-byte order.
    LinOrder,
    /// The claim list differs from the claims the verifier derives.
    LinMatch,
    /// Row value: the terms evaluated on the opened cells differ from `value`.
    LinValue,
    /// v1.4.4, statement version 4, form B1: "mlp.h frac range
    /// inverted" (`F_lo > F`), a screen after P1 (RSND s13).
    MlpHFracOrder,
    /// P-CLAIM-26, M-FS3: "mlp.out sum may wrap": `448 * 2^(9 + F - F_lo) *
    /// A_cap >= p - (2^62 - 1)`, a screen after P1.
    MlpHSpread,
    /// v1.4.4, 11.9b (a) 4: the un-stack equation of a stacked FT
    /// batch (RSND s13).
    FtUnstack,
    /// "claim on the pad slot": a claim slot meets the top aligned pad
    /// sub-cube of a data commitment (spec 10.21, pads).
    PadSlot,
    /// MC-8 (d0 D8, D20, D24): a mask group of the layer slot is read by
    /// other than its declared number of claims (scalar 1, split pad 2).
    CopyTie,
    /// P-MC7 (f'): "layer claim count above bound": N_l > 2^15 (d0 :265).
    LayerBound,
    /// E-25 (5): the layer T2 `n_lin` differs from the schedule's count.
    LayerNLin,
    /// P-CLAIM-95 (2): a masked layer (Part F) finishes with no lin list.
    LayerLinMissing,
    /// Q22: "requant out_frac below num_frac" at statement version 4 and
    /// later, a screen before any challenge.
    ReqFracOrder,
    /// TV M1 D-s: the gradient point `rho` squeezed before `BR14`.
    DsRhoOrder,
    /// TV M1 D-s: the weight `w` of the slot term in a D-s closing is 0.
    DsWeight,
    /// TV M1 D-s: a closing term off its gradient slot or off the msc frame.
    DsSlot,
    /// TV M1 D-s: a masked D-s final not bound into its receiver (F-val b).
    DsUnbound,
    /// TV M1: the `O_end` claim count differs from the backward schedule.
    BwdCount,
    /// TV M1: a single claim on a backward slot under private weights.
    GradInClear,
    /// TV M1: the target-shift statement (loss mask at `S - 1`, its length).
    TgtShift,
    /// TV M1: a cross-entropy count on the wire differs from the statement's.
    CeScale,
    /// TV M1: the layout dims differ from the PD dims.
    PeDims,
}

/// Every site, for sweeps. A new variant must be added here too.
pub const ALL: &[Site] = &[
    Site::ProofShape,
    Site::Statement,
    Site::ScRoundSum,
    Site::FtRootZero,
    Site::FtLayerRelation,
    Site::RangeLeafP,
    Site::RangeRepsEqual,
    Site::CastFinal,
    Site::CastOpen,
    Site::CodeLeafP,
    Site::CodeRepsEqual,
    Site::CodeOpen,
    Site::YTabLeafQ,
    Site::YTabRepsEqual,
    Site::YTabLeafP,
    Site::YOpen,
    Site::RangeTabLeafQ,
    Site::RangeTabRepsEqual,
    Site::MrOpen,
    Site::LsIdentity,
    Site::RangeIdentity,
    Site::IpFinal,
    Site::IpSlotCombine,
    Site::ReqParams,
    Site::ReqDenom,
    Site::ReqFinal,
    Site::ReqOpen,
    Site::HidingBudget,
    Site::ExpSplit,
    Site::ExpFinal,
    Site::ExpOpen,
    Site::ExpZetaOpen,
    Site::SmaxFinal,
    Site::SmaxOpen,
    Site::ExpLeafP,
    Site::ExpRepsEqual,
    Site::ExpTabLeafQ,
    Site::ExpTabRepsEqual,
    Site::ExpTabLeafP,
    Site::ExpLsIdentity,
    Site::ExpIpFinal,
    Site::ExpIpSlotCombine,
    Site::ExpHiZero,
    Site::ExpYOpen,
    Site::TranscriptOrder,
    Site::MlpHRow,
    Site::MlpHFracF,
    Site::MlpHBlockFrac,
    Site::StmtVersion,
    Site::StmtVerForm,
    Site::MscSlot,
    Site::MscBaseOpen,
    Site::LinFewTerms,
    Site::LinRepeat,
    Site::LinOnMask,
    Site::LinInClear,
    Site::LinOrder,
    Site::LinMatch,
    Site::LinValue,
    Site::MlpHFracOrder,
    Site::MlpHSpread,
    Site::FtUnstack,
    Site::PadSlot,
    Site::CopyTie,
    Site::LayerBound,
    Site::LayerNLin,
    Site::LayerLinMissing,
    Site::ReqFracOrder,
    Site::DsRhoOrder,
    Site::DsWeight,
    Site::DsSlot,
    Site::DsUnbound,
    Site::BwdCount,
    Site::GradInClear,
    Site::TgtShift,
    Site::CeScale,
    Site::PeDims,
];

#[cfg(any(test, feature = "test-support"))]
mod hooks {
    use super::Site;
    use std::cell::Cell;

    thread_local! {
        pub static ACTIVE: Cell<u128> = const { Cell::new(0) };
        pub static LAST: Cell<Option<Site>> = const { Cell::new(None) };
        pub static DROP: Cell<Option<(super::UnitKind, usize)>> = const { Cell::new(None) };
        pub static LATE_X1: Cell<bool> = const { Cell::new(false) };
        pub static LATE_X3: Cell<bool> = const { Cell::new(false) };
        pub static NO_SEG: Cell<bool> = const { Cell::new(false) };
        pub static LATE_MU_T: Cell<bool> = const { Cell::new(false) };
        pub static LATE_ROOT6: Cell<bool> = const { Cell::new(false) };
        pub static V141_POINT: Cell<bool> = const { Cell::new(false) };
        pub static B1_TERM_OFF: Cell<u8> = const { Cell::new(0) };
        pub static A_CAP: Cell<u64> = const { Cell::new(0) };
        #[cfg(test)]
        pub static ON_ASKED: Cell<u128> = const { Cell::new(0) };
        pub static SILU_KEEP_2F: Cell<bool> = const { Cell::new(false) };
        pub static SILU_RANK_ORDER: Cell<bool> = const { Cell::new(false) };
    }
}

/// A body unit kind (for the test-only absorb-drop hook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitKind {
    Cast,
    Req,
    Exp,
}

/// Are the 2 opening frames of unit `(kind, idx)` (params and claim, or
/// claim and split) dropped on this thread? Tests only; else always false.
#[inline]
pub fn dropped(kind: UnitKind, idx: usize) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::DROP.with(|d| d.get() == Some((kind, idx)))
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = (kind, idx);
        false
    }
}

/// Drop the 2 opening frames of one unit on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_drop(v: Option<(UnitKind, usize)>) {
    hooks::DROP.with(|d| d.set(v));
}

/// Under C2', is the X1 root absorbed after `ls/batch` on this thread (an
/// order mutant of the verifier)? Tests only; else always false.
#[inline]
pub fn late_x1() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::LATE_X1.with(|d| d.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Set the [`late_x1`] mutant on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_late_x1(on: bool) {
    hooks::LATE_X1.with(|d| d.set(on));
}

/// Under C2', is the X3 root absorbed after `ls/gamma` on this thread (an
/// order mutant of the verifier)? Tests only; else always false.
#[inline]
pub fn late_x3() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::LATE_X3.with(|d| d.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Set the [`late_x3`] mutant on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_late_x3(on: bool) {
    hooks::LATE_X3.with(|d| d.set(on));
}

/// Is the option (c) `SEG` term left out of X7 on this thread (a mutant of
/// the verifier and of the harness prover)? Tests only; else always false.
#[inline]
pub fn no_seg() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::NO_SEG.with(|d| d.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Set the [`no_seg`] mutant on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_no_seg(on: bool) {
    hooks::NO_SEG.with(|d| d.set(on));
}

macro_rules! test_flag {
    ($get:ident, $set:ident, $slot:ident, $doc:literal) => {
        #[doc = $doc]
        #[inline]
        pub fn $get() -> bool {
            #[cfg(any(test, feature = "test-support"))]
            {
                hooks::$slot.with(|d| d.get())
            }
            #[cfg(not(any(test, feature = "test-support")))]
            {
                false
            }
        }
        /// Set the flag on this thread (tests only).
        #[cfg(any(test, feature = "test-support"))]
        pub fn $set(on: bool) {
            hooks::$slot.with(|d| d.set(on));
        }
    };
}

test_flag!(late_mu_t, set_late_mu_t, LATE_MU_T, "MSC verifier mutant: `mu_t` absorbed after `eps` (F-MSC1). Tests only.");
test_flag!(late_root6, set_late_root6, LATE_ROOT6, "MSC verifier mutant: the oracle-6 root absorbed after `eps` (F-MSC2). Tests only.");
test_flag!(silu_keep_2f, set_silu_keep_2f, SILU_KEEP_2F, "SiLU verifier mutant (SI14): the version-4 gate X7 term keeps `2^f` and the integer `col_val`. Tests only.");
test_flag!(silu_rank_order, set_silu_rank_order, SILU_RANK_ORDER, "SiLU verifier mutant (SI8): the digest (rank) order read at the code index. Tests only.");
test_flag!(v141_point, set_v141_point, V141_POINT, "MSC verifier mutant: the v1.4.1 block point on index bit 1 (F-MSC3 ii). Tests only.");

/// The B1 term (1 to 11) whose `lambda` the verifier takes as 0 on this
/// thread, or 0 (a term-level mutant, v1.4.4). Tests only.
#[inline]
pub fn b1_term_off() -> u8 {
    #[cfg(any(test, feature = "test-support"))]
    {
        hooks::B1_TERM_OFF.with(|d| d.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        0
    }
}

/// Set the [`b1_term_off`] mutant on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_b1_term_off(t: u8) {
    hooks::B1_TERM_OFF.with(|d| d.set(t));
}

/// The registered `A_cap` of form B1: [`super::b1::A_CAP_B1`], or on a test
/// thread the nonzero override set by [`set_a_cap`] (a hostile registration).
#[inline]
pub fn a_cap_b1() -> u64 {
    #[cfg(any(test, feature = "test-support"))]
    {
        let o = hooks::A_CAP.with(|d| d.get());
        if o != 0 {
            return o;
        }
    }
    super::b1::A_CAP_B1
}

/// Override `A_cap` on this thread, 0 clears it (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn set_a_cap(v: u64) {
    hooks::A_CAP.with(|d| d.set(v));
}

/// Is this site disabled (mutated) on the current thread?
#[inline]
pub fn on(s: Site) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        #[cfg(test)]
        hooks::ON_ASKED.with(|c| c.set(c.get() | (1u128 << (s as u8))));
        s != Site::ProofShape && hooks::ACTIVE.with(|a| (a.get() >> (s as u8)) & 1 == 1)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = s;
        false
    }
}

/// The sites [`on`] was asked about on this thread so far, 1 bit per site
/// (tests only). `on` is the only reader of the site mutation mask, so a
/// stretch of code ran the same under every mask that agrees on these bits.
#[cfg(test)]
pub fn on_asked() -> u128 {
    hooks::ON_ASKED.with(|c| c.get())
}

/// Forget the sites asked so far (tests only).
#[cfg(test)]
pub fn reset_on_asked() {
    hooks::ON_ASKED.with(|c| c.set(0));
}

/// The test mutation state of this thread: the site mask, the B1 term off
/// and the `A_cap` override (tests only).
#[cfg(test)]
pub fn mutation_state() -> (u128, u8, u64) {
    (hooks::ACTIVE.with(|a| a.get()), hooks::B1_TERM_OFF.with(|d| d.get()), hooks::A_CAP.with(|d| d.get()))
}

/// Refuse at check `s`.
#[inline]
pub fn reject<T>(s: Site) -> Option<T> {
    #[cfg(any(test, feature = "test-support"))]
    hooks::LAST.with(|c| c.set(Some(s)));
    #[cfg(not(any(test, feature = "test-support")))]
    let _ = s;
    None
}

/// `Some(())` if `ok` (or the site is disabled), else refuse at `s`.
#[inline]
pub fn check(s: Site, ok: bool) -> Option<()> {
    if ok || on(s) { Some(()) } else { reject(s) }
}

/// The check that refused last on this thread (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn last_reject() -> Option<Site> {
    hooks::LAST.with(|c| c.get())
}

/// Clear the last-refusal record (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn clear_reject() {
    hooks::LAST.with(|c| c.set(None));
}

/// Disables one site until dropped (tests only).
#[cfg(any(test, feature = "test-support"))]
pub struct Mutation(u128);

/// Disable site `s` on this thread until the guard drops (tests only).
#[cfg(any(test, feature = "test-support"))]
pub fn mutate(s: Site) -> Mutation {
    let prev = hooks::ACTIVE.with(|a| {
        let p = a.get();
        a.set(p | (1u128 << (s as u8)));
        p
    });
    Mutation(prev)
}

/// Turn every mutation off until the guard drops (tests only): a binder run
/// inside a mutated slice keeps all its own checks.
#[cfg(any(test, feature = "test-support"))]
pub fn suspend() -> Mutation {
    let prev = hooks::ACTIVE.with(|a| a.replace(0));
    Mutation(prev)
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for Mutation {
    fn drop(&mut self) {
        hooks::ACTIVE.with(|a| a.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_site_is_listed_once_and_fits_the_mask() {
        assert!(ALL.len() <= 128);
        for (i, s) in ALL.iter().enumerate() {
            assert_eq!(*s as usize, i, "ALL must list sites in declaration order");
        }
    }

    #[test]
    fn a_mutation_guard_restores_the_previous_mask() {
        assert!(!on(Site::ScRoundSum));
        {
            let _g = mutate(Site::ScRoundSum);
            assert!(on(Site::ScRoundSum));
            assert!(!on(Site::FtRootZero));
            let _h = mutate(Site::ProofShape);
            assert!(!on(Site::ProofShape), "the shape screen is never off");
        }
        assert!(!on(Site::ScRoundSum));
    }
}
