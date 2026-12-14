//! Separate-author oracle for the masked port slot-shape refusal (D-23J (2)).
//!
//! Written from the spec, not from the item's check: d0 D17 puts the layer
//! mask slot of oracle 1 at `[2^log_n - 2^20, 2^log_n - 2^19)`, with zero
//! cells and the pad sub-cube above it, so the top `2^20` cells are reserved
//! and the slot base is `B = 2^log_n - 2^20`. Spec 10.7 admits main shapes up
//! to `log_n = 33` (option A `(33, 8)`; `log_m = max(6, log_n - 25) <= 8`).
//!
//! Bands: `log_n < 20` has no slot and must be refused by the slot-shape
//! name; `20..=33` must give `B`; above 33 the spec is silent for this name,
//! so the oracle asserts only no panic and an exact `B` on any `Ok`.

use crate::resident::reduce::masked_port::layer_slot_base;
use crate::skel::mask_slot::slot_base_checked;

/// The refusal text of D-23J (2)(ii), as the brief gives it.
const SHAPE_TEXT: &str = "masked port main oracle has no layer slot";
/// The old name's text (NAME_CLOSING_UNBOUND); the new refusal must not carry it.
const OLD_TEXT: &str = "masked port closings not bound to the layer slot";
/// d0 D17: log2 of the reserved top of oracle 1 (slot, zero cells, pads).
const TOP_LOG: u32 = 20;
/// Spec 10.7: the largest main `log_n` that a spec line admits.
const SPEC_MAX_LOG_N: u32 = 33;

/// The oracle's edges; [`HONEST`] is the spec reading, the rest are mutants.
#[derive(Clone, Copy, Debug)]
struct Oracle {
    /// The smallest `log_n` with a slot.
    edge: u32,
    /// log2 of the reserved top, so `B = 2^log_n - 2^span`.
    span: u32,
}

const HONEST: Oracle = Oracle { edge: TOP_LOG, span: TOP_LOG };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want {
    /// No layer slot: refused by the slot-shape name.
    Refuse,
    /// The slot exists; `Some(B)` is its base (`None` only in a mutant).
    Slot(Option<u64>),
    /// Spec-silent: no panic, and any `Ok` equals the exact base.
    Silent,
}

/// `2^log_n - 2^span` exactly, or `None` if it is negative or has no u64 form.
fn exact_base(log_n: u32, span: u32) -> Option<u64> {
    if log_n > 127 || span > 127 {
        return None;
    }
    (1u128 << log_n).checked_sub(1u128 << span).and_then(|b| u64::try_from(b).ok())
}

impl Oracle {
    fn want(self, log_n: u32) -> Want {
        if log_n < self.edge {
            Want::Refuse
        } else if log_n <= SPEC_MAX_LOG_N {
            Want::Slot(exact_base(log_n, self.span))
        } else {
            Want::Silent
        }
    }
}

/// Every swept `log_n`: 0 to 70, then far values up to `u32::MAX`.
fn sweep() -> Vec<u32> {
    let mut v: Vec<u32> = (0..=70).collect();
    v.extend([96, 127, 128, 255, 256, 1_000, 1 << 16, 1 << 31, u32::MAX - 1, u32::MAX]);
    v
}

#[derive(Debug, Default)]
struct Tally {
    refuse: usize,
    slot: usize,
    silent: usize,
    /// `(log_n, why)` for each disagreement with the oracle.
    bad: Vec<(u32, String)>,
    /// What the item does in the silent band, 1 line per `log_n`.
    silent_seen: Vec<String>,
}

fn call<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> Result<T, ()> {
    std::panic::catch_unwind(f).map_err(|_| ())
}

fn run(o: Oracle) -> Tally {
    let mut t = Tally::default();
    for log_n in sweep() {
        let a = call(move || layer_slot_base(log_n));
        let b = call(move || slot_base_checked(log_n));
        let (Ok(a), Ok(b)) = (a, b) else {
            t.bad.push((log_n, "panic in layer_slot_base or slot_base_checked".into()));
            continue;
        };
        let mut bad: Vec<String> = Vec::new();
        // The 2 entry points of 1 slot agree [I: same slot, 2 forms].
        if a.as_ref().ok().copied() != b {
            bad.push(format!("layer_slot_base {a:?} and slot_base_checked {b:?} differ"));
        }
        match o.want(log_n) {
            Want::Refuse => {
                t.refuse += 1;
                match &a {
                    Err(e) if e.starts_with(SHAPE_TEXT) && !e.contains(OLD_TEXT) => {}
                    other => bad.push(format!("want a refusal by '{SHAPE_TEXT}', got {other:?}")),
                }
            }
            Want::Slot(base) => {
                t.slot += 1;
                match (&a, base) {
                    (Ok(v), Some(e)) if *v == e => {}
                    (Ok(_), None) => {}
                    other => bad.push(format!("want the slot base, got {other:?}")),
                }
            }
            Want::Silent => {
                t.silent += 1;
                if let Ok(v) = &a {
                    if Some(*v) != exact_base(log_n, o.span) {
                        bad.push(format!("Ok({v}) is not 2^{log_n} - 2^{}", o.span));
                    }
                }
                let seen = match &a {
                    Ok(v) => format!("Ok({v})"),
                    Err(e) if e.starts_with(SHAPE_TEXT) => "Err(slot-shape name)".to_string(),
                    Err(e) => format!("Err(other: {e})"),
                };
                t.silent_seen.push(format!("log_n={log_n} {seen}"));
            }
        }
        t.bad.extend(bad.into_iter().map(|w| (log_n, w)));
    }
    t
}

fn bad_set(t: &Tally) -> Vec<u32> {
    let mut v: Vec<u32> = t.bad.iter().map(|x| x.0).collect();
    v.dedup();
    v
}

#[test]
fn d17_kats_hold_in_the_oracle_and_the_item() {
    // d0 D17 :262-263: (31, 6) slot [2,146,435,072, 2,146,959,360); (26, 6) [66,060,288, 66,584,576).
    for (log_n, lo, hi) in [(31u32, 2_146_435_072u64, 2_146_959_360u64), (26, 66_060_288, 66_584_576)] {
        assert_eq!(exact_base(log_n, TOP_LOG), Some(lo), "oracle base at {log_n}");
        assert_eq!(lo + (1u64 << 19), hi, "slot is 2^19 cells at {log_n}");
        assert_eq!(layer_slot_base(log_n), Ok(lo), "item base at {log_n}");
        assert_eq!(slot_base_checked(log_n), Some(lo), "item checked base at {log_n}");
    }
}

#[test]
fn slot_shape_refusal_agrees_with_the_spec_oracle_at_every_swept_log_n() {
    let t = run(HONEST);
    println!("ORACLE refuse={} slot={} silent={} bad={}", t.refuse, t.slot, t.silent, t.bad.len());
    for s in &t.silent_seen {
        println!("SILENT {s}");
    }
    assert_eq!((t.refuse, t.slot), (20, 14), "both sides of the edge are swept");
    assert!(t.bad.is_empty(), "disagreements with the spec oracle: {:?}", t.bad);
}

#[test]
fn an_off_by_one_in_the_oracle_is_seen() {
    // Mutant controls: each must disagree with the item, at the moved edge only.
    let lo = run(Oracle { edge: TOP_LOG - 1, ..HONEST });
    assert_eq!(bad_set(&lo), vec![19], "edge 19: {:?}", lo.bad);
    let hi = run(Oracle { edge: TOP_LOG + 1, ..HONEST });
    assert_eq!(bad_set(&hi), vec![20], "edge 21: {:?}", hi.bad);
    let span = run(Oracle { span: TOP_LOG - 1, ..HONEST });
    let got = bad_set(&span);
    assert!((TOP_LOG..=SPEC_MAX_LOG_N).all(|n| got.contains(&n)), "span 19: {got:?}");
    println!("MUTANTS edge19={:?} edge21={:?} span19_count={}", bad_set(&lo), bad_set(&hi), got.len());
}
