//! The `[MASK-AUDIT]` line: counters of the real mask code paths of one proof.
//! No secret value is counted or printed, only call and round counts.
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

static DERIVATIONS: AtomicU64 = AtomicU64::new(0);
static SC_ROUNDS: AtomicU64 = AtomicU64::new(0);
static OPENINGS: AtomicU64 = AtomicU64::new(0);
static SCAL_EXPECTED: AtomicU64 = AtomicU64::new(0);
static SCAL_WRITTEN: AtomicU64 = AtomicU64::new(0);
static BWD_EXPECTED: AtomicU64 = AtomicU64::new(0);
static BWD_WRITTEN: AtomicU64 = AtomicU64::new(0);
static BWD_KEYS: AtomicU64 = AtomicU64::new(0);

/// Tests: exact-count tests hold the write side; counter writes the read side.
#[cfg(test)]
pub(crate) mod audit_iso {
    use std::cell::Cell;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
    static RW: RwLock<()> = RwLock::new(());
    thread_local! { static HOLDER: Cell<bool> = const { Cell::new(false) }; static BYPASS: Cell<bool> = const { Cell::new(false) }; }
    pub(crate) struct Entry(#[allow(dead_code)] Option<RwLockReadGuard<'static, ()>>);
    pub(crate) fn entry() -> Entry {
        if HOLDER.with(|h| h.get()) || BYPASS.with(|b| b.get()) {
            return Entry(None);
        }
        Entry(Some(RW.read().unwrap_or_else(|e| e.into_inner())))
    }
    pub(crate) struct Hold(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
    pub(crate) fn hold() -> Hold {
        let g = RW.write().unwrap_or_else(|e| e.into_inner());
        HOLDER.with(|h| h.set(true));
        Hold(g)
    }
    impl Drop for Hold {
        fn drop(&mut self) {
            HOLDER.with(|h| h.set(false));
        }
    }
    pub(crate) fn bypass(on: bool) {
        BYPASS.with(|b| b.set(on));
    }
}

/// One mask class of the audit; `ZKML_MASK_CLASS_OFF` names one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Derivations,
    Rounds,
    Openings,
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Derivations => "derivations",
            Class::Rounds => "rounds",
            Class::Openings => "openings",
        }
    }
}

/// The class named by `ZKML_MASK_CLASS_OFF`: refused by name unless `DEV_ROW=1` and the
/// proof is private (mode 7); an unknown class is refused. `None` when unset.
pub fn class_off() -> Result<Option<Class>, String> {
    let v = std::env::var("ZKML_MASK_CLASS_OFF").ok();
    let dev = std::env::var("DEV_ROW").as_deref() == Ok("1");
    let private = zkml_reduction::skel::c2p_mode() == zkml_reduction::fasr_next::c2p_verify::verify::MODE_H1K3E;
    class_off_of(v.as_deref(), dev, private)
}

/// [`class_off`] with its 3 inputs as parameters.
pub fn class_off_of(v: Option<&str>, dev_row: bool, private: bool) -> Result<Option<Class>, String> {
    let Some(v) = v else { return Ok(None) };
    if v.is_empty() {
        return Ok(None);
    }
    if !dev_row {
        return Err("MASK_CLASS_OFF_NEEDS_DEV_ROW: ZKML_MASK_CLASS_OFF is a control, set DEV_ROW=1".into());
    }
    if !private {
        return Err("MASK_CLASS_OFF_NOT_PRIVATE: ZKML_MASK_CLASS_OFF needs a private (mode 7) proof".into());
    }
    match v {
        "derivations" => Ok(Some(Class::Derivations)),
        "rounds" => Ok(Some(Class::Rounds)),
        "openings" => Ok(Some(Class::Openings)),
        o => Err(format!("MASK_CLASS_OFF_UNKNOWN_CLASS: '{o}' is not derivations, rounds or openings")),
    }
}

fn add(c: Class, a: &AtomicU64, n: u64) {
    // A refused knob is reported at the line; the counter then counts as normal.
    if class_off().ok().flatten() == Some(c) {
        return;
    }
    #[cfg(test)]
    let _iso = audit_iso::entry();
    a.fetch_add(n, SeqCst);
}

/// One device mask derivation call (msc_masks, msc_masks_in, msc_scatter, ftbl_scatter).
pub fn derivation() {
    add(Class::Derivations, &DERIVATIONS, 1);
}

/// `n` mask sumcheck rounds derived or scattered.
pub fn sc_rounds(n: u64) {
    add(Class::Rounds, &SC_ROUNDS, n);
}

/// One mode-7 mask commitment (commit_zk_mask_e): the mask of 1 padded opening.
pub fn padded_opening() {
    add(Class::Openings, &OPENINGS, 1);
}

/// Scalar groups the schedule expects in R-S at 1 scatter, and groups the scatter wrote.
pub fn scalar_groups_expected(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    SCAL_EXPECTED.fetch_add(n, SeqCst);
}
pub fn scalar_groups_written(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    SCAL_WRITTEN.fetch_add(n, SeqCst);
}

/// Test-only reader of the groups written (stop 12 cycle 4 ii).
#[cfg(test)]
pub fn scalar_groups_written_total() -> u64 {
    SCAL_WRITTEN.load(SeqCst)
}

/// A slot of the chained backward's scalar groups in [`bwd_groups_written`].
#[derive(Clone, Copy, Debug)]
pub enum BwdKey {
    O6,
    Layer(u32),
}

/// The chained backward's scalar groups of 1 attempt, from its plan (O6 plus every
/// layer R-S); a 2nd registration in the attempt counts nothing.
pub fn bwd_groups_expected(n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    if BWD_EXPECTED.compare_exchange(0, n, SeqCst, SeqCst).is_ok() {
        SCAL_EXPECTED.fetch_add(n, SeqCst);
    }
}

/// `n` groups of `key` written; a key counts once per attempt however often its slot
/// is rescattered (commit, restore, redo). A layer above 62 is not counted.
pub fn bwd_groups_written(key: BwdKey, n: u64) {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    let bit = match key {
        BwdKey::O6 => 1u64 << 63,
        BwdKey::Layer(l) if l < 63 => 1u64 << l,
        BwdKey::Layer(_) => return,
    };
    if BWD_KEYS.fetch_or(bit, SeqCst) & bit == 0 {
        BWD_WRITTEN.fetch_add(n, SeqCst);
        SCAL_WRITTEN.fetch_add(n, SeqCst);
    }
}

/// Test-only reader: chained backward groups `(written, expected)`.
#[cfg(test)]
pub fn bwd_groups_total() -> (u64, u64) {
    (BWD_WRITTEN.load(SeqCst), BWD_EXPECTED.load(SeqCst))
}

/// FAIL when scalar groups were expected and fewer or other were written (0 written reads FAIL).
pub fn scalar_groups_check(expected: u64, written: u64) -> Result<(), String> {
    if expected == 0 {
        return Err("MASK_AUDIT_SCALAR_GROUPS: nothing expected, the counter checked nothing".into());
    }
    if written != expected {
        return Err(format!("MASK_AUDIT_SCALAR_GROUPS: scatter wrote {written} of {expected} groups"));
    }
    Ok(())
}

/// Pads per data row of a mode-7 commitment (pcs.rs ZK_PAD_COEFFS_E, c2p_driver.cuh:80).
pub fn pads_per_row() -> u64 {
    zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(4) as u64
}

/// The 1 audit line (printed at the O_end wipe). 0 counters on a mode 0 row.
/// A class not built on the real path reads 0 here and is named by the run_row audit.
pub fn print() {
    let mode = zkml_reduction::skel::c2p_mode();
    if let Err(e) = class_off() {
        panic!("[MASK-AUDIT] refused {e}");
    }
    let pads = if mode == 0 { 0 } else { pads_per_row() };
    eprintln!(
        "[MASK-AUDIT] hiding_mode=0x{mode:02x} pads_per_row={pads} mask_derivations={} mask_sc_rounds={} mask_padded_openings={} mask_scalar_groups={}/{} scalar_groups_{}",
        DERIVATIONS.load(SeqCst),
        SC_ROUNDS.load(SeqCst),
        OPENINGS.load(SeqCst),
        SCAL_WRITTEN.load(SeqCst),
        SCAL_EXPECTED.load(SeqCst),
        match scalar_groups_check(SCAL_EXPECTED.load(SeqCst), SCAL_WRITTEN.load(SeqCst)) {
            Ok(()) => "PASS".to_string(),
            Err(e) if mode == 0 => format!("na ({e})"),
            Err(e) => format!("FAIL ({e})"),
        }
    );
    let (bw, be) = (BWD_WRITTEN.load(SeqCst), BWD_EXPECTED.load(SeqCst));
    if bw > 0 || be > 0 {
        eprintln!(
            "[MASK-AUDIT-BWD] chain_scalar_groups={bw}/{be} chain_scalar_groups_{}",
            match scalar_groups_check(be, bw) {
                Ok(()) => "PASS".to_string(),
                Err(e) => format!("FAIL ({e})"),
            }
        );
    }
}

/// Zero the counters (a new proof attempt).
pub fn reset() {
    #[cfg(test)]
    let _iso = audit_iso::entry();
    for a in [&DERIVATIONS, &SC_ROUNDS, &OPENINGS, &SCAL_EXPECTED, &SCAL_WRITTEN, &BWD_EXPECTED, &BWD_WRITTEN, &BWD_KEYS] {
        a.store(0, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_count_and_reset() {
        let _g = audit_iso::hold();
        reset();
        derivation();
        sc_rounds(5);
        padded_opening();
        assert_eq!((DERIVATIONS.load(SeqCst), SC_ROUNDS.load(SeqCst), OPENINGS.load(SeqCst)), (1, 5, 1));
        reset();
        assert_eq!(DERIVATIONS.load(SeqCst), 0);
        assert_eq!(Class::Rounds.name(), "rounds");
    }

    /// Other threads wait out a hold; control: a bypassing write lands inside it.
    #[test]
    fn audit_hold_excludes_other_threads() {
        let g = audit_iso::hold();
        reset();
        std::thread::spawn(|| {
            audit_iso::bypass(true);
            derivation();
        })
        .join()
        .expect("control thread");
        assert_eq!(DERIVATIONS.load(SeqCst), 1, "control: a write without the lock lands inside the hold");
        let (tx, rx) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            derivation();
            let _ = tx.send(());
        });
        let early = rx.recv_timeout(std::time::Duration::from_millis(1500));
        assert!(early.is_err(), "a counter write of another thread ran inside the hold");
        assert_eq!(DERIVATIONS.load(SeqCst), 1, "the held count is unchanged");
        drop(g);
        other.join().expect("other thread");
        assert!(rx.try_recv().is_ok(), "after the hold the write runs");
        eprintln!("MASK_AUDIT_HOLD control_landed=1 waited=1 after_ok=1");
    }

    /// Author: Deepak Buddha. The chained backward's groups count once per key per
    /// attempt (a rescatter adds 0); control: a skipped layer reads FAIL.
    #[test]
    fn chain_groups_count_once_and_fail_on_a_skipped_layer() {
        let _g = audit_iso::hold();
        reset();
        let (o6, per_layer, layers) = (244u64, 148u64, 8u32);
        bwd_groups_expected(o6 + per_layer * u64::from(layers));
        bwd_groups_expected(o6 + per_layer * u64::from(layers));
        bwd_groups_written(BwdKey::O6, o6);
        bwd_groups_written(BwdKey::O6, o6);
        for l in 0..layers - 1 {
            bwd_groups_written(BwdKey::Layer(l), per_layer);
            bwd_groups_written(BwdKey::Layer(l), per_layer);
        }
        let (w, e) = bwd_groups_total();
        assert_eq!(e, 1_428);
        assert!(scalar_groups_check(e, w).unwrap_err().contains("wrote 1280 of 1428"), "control: layer 7 not scattered");
        bwd_groups_written(BwdKey::Layer(layers - 1), per_layer);
        assert_eq!(bwd_groups_total(), (1_428, 1_428));
        assert!(scalar_groups_check(1_428, bwd_groups_total().0).is_ok());
        bwd_groups_written(BwdKey::Layer(63), per_layer);
        assert_eq!(bwd_groups_total().0, 1_428, "a layer above 62 is not counted");
        assert_eq!((SCAL_WRITTEN.load(SeqCst), SCAL_EXPECTED.load(SeqCst)), (1_428, 1_428), "the main line sums them too");
        reset();
        assert_eq!(bwd_groups_total(), (0, 0));
        bwd_groups_written(BwdKey::Layer(0), per_layer);
        assert_eq!(bwd_groups_total().0, per_layer, "a reset clears the keys");
        reset();
    }

    #[test]
    fn scalar_group_check_fails_on_skipped_scatter() {
        assert!(scalar_groups_check(417, 417).is_ok());
        assert!(scalar_groups_check(417, 0).unwrap_err().contains("wrote 0 of 417"), "control: scatter skipped reads FAIL");
        assert!(scalar_groups_check(0, 0).is_err(), "nothing expected is not a pass");
    }

    #[test]
    fn class_off_refusals_and_names() {
        assert!(class_off_of(Some("rounds"), false, true).unwrap_err().starts_with("MASK_CLASS_OFF_NEEDS_DEV_ROW"));
        assert!(class_off_of(Some("rounds"), true, false).unwrap_err().starts_with("MASK_CLASS_OFF_NOT_PRIVATE"));
        assert!(class_off_of(Some("x"), true, true).unwrap_err().starts_with("MASK_CLASS_OFF_UNKNOWN_CLASS"));
        assert_eq!(class_off_of(Some("openings"), true, true), Ok(Some(Class::Openings)));
        assert_eq!(class_off_of(None, false, false), Ok(None));
    }
}
