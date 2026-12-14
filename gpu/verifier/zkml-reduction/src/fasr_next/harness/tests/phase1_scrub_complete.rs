//! Completeness test of `Phase1::scrub` and of its drop (SCRUB2, second author; credit: Deepak Buddha).
//! Written from the type definition of `Phase1` and `Oracle` at trunk eb8cba17c4d5, not from the item lists.
//!
//! The root crate can name only 5 of the 13 fields of `Phase1` (8 are private to this crate). This module sees
//! all 13: the struct literal and the pattern below have no `..`, so a new field breaks this file until its
//! author decides "secret (scrubbed)" or "public (not scrubbed)". Every vector of every secret field is planted
//! nonzero, the scrub runs, and every word of every vector must read 0.
//!
//! No `unsafe` here: the `tcb_scan` test of this crate pins the `unsafe` surface of the auditor's crates (every
//! line, test files included), so this file reads words only through `crate::wipe::is_zero` (a pinned site) and
//! reads the length of each vector, not the spare capacity. The spare capacity of `scrub_vec` is read by the unit
//! test in `wipe.rs` and, for the root crate's own wipe, by the test of `skel/scrub_complete_tests.rs`.
//! The planted vectors have length equal to capacity so that a scrub that misses the last word is seen.

use super::super::*;
use crate::fasr_next::cast_exact::CommitId;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// `crate::wipe` cuts a vector into chunks of 4 MiB (2^19 words); its parallel path starts at 2 chunks.
const CHUNK_WORDS: usize = 1 << 19;
/// On the parallel path with a partial tail chunk.
const BIG_LEN: usize = 4 * CHUNK_WORDS + 12_345;

/// 1 vector as the destructure reached it: its name, its length, and whether every word reads 0.
struct Seen {
    name: String,
    len: usize,
    zero: bool,
}

fn seen<T: Copy>(name: impl Into<String>, v: &Vec<T>) -> Seen {
    Seen { name: name.into(), len: v.len(), zero: crate::wipe::is_zero(&v[..]) }
}

/// Inputs of varied length; each call plants a new nonzero value. Length equals capacity.
struct Gen(u64);

impl Gen {
    fn small<T: Copy>(&mut self, mk: impl Fn(u64) -> T) -> Vec<T> {
        self.0 += 1;
        vec![mk(self.0); 1 + (self.0 as usize * 37) % 211]
    }
    fn big<T: Copy>(&mut self, mk: impl Fn(u64) -> T) -> Vec<T> {
        self.0 += 1;
        let v = vec![mk(self.0); BIG_LEN];
        assert!(v.capacity() >= 2 * CHUNK_WORDS && v.capacity() % CHUNK_WORDS != 0 && v.capacity() == v.len());
        v
    }
}

fn b(x: u64) -> B {
    B::from(x)
}

fn id(x: u64) -> u64 {
    x
}

/// The device holder: counts its `scrub` calls (the last step of `Phase1::scrub`).
struct Spy {
    calls: Arc<AtomicUsize>,
}

impl Phase1Cols for Spy {
    fn limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn range_limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn atoms(&self) -> Vec<[Vec<B>; 5]> {
        Vec::new()
    }
    fn req_legs(&self) -> Vec<[Vec<B>; requant::N_LEGS]> {
        Vec::new()
    }
    fn scrub(&mut self) {
        self.calls.fetch_add(1, Ordering::SeqCst);
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn build() -> (Phase1, Arc<AtomicUsize>) {
    let mut g = Gen(7000);
    let mut oracle = Oracle::default();
    oracle.msgs.insert(CommitId::CastStack(0), (g.big(b), 21));
    oracle.msgs.insert(CommitId::Mr, (g.small(b), 4));
    oracle.multi.insert(2, g.small(b));
    oracle.multi.insert(3, g.small(b));
    oracle.log.push((CommitId::Mr, true, 4));
    let limbs: Vec<Vec<Vec<Vec<B>>>> = vec![
        vec![vec![g.big(b), g.small(b)], vec![g.small(b), g.small(b)]],
        vec![vec![g.small(b), g.small(b)], vec![g.small(b), g.small(b)]],
    ];
    let range_limbs: Vec<Vec<Vec<Vec<B>>>> = vec![vec![vec![g.small(b), g.small(b)]]];
    let atoms: Vec<[Vec<B>; 5]> = vec![
        [g.small(b), g.small(b), g.small(b), g.small(b), g.small(b)],
        [g.small(b), g.small(b), g.small(b), g.small(b), g.small(b)],
    ];
    let req_legs: Vec<[Vec<B>; requant::N_LEGS]> = vec![[g.small(b), g.small(b), g.small(b), g.small(b), g.small(b), g.small(b)]];
    let mr: Vec<u64> = g.small(id);
    let b1_limbs: Vec<[Vec<B>; 3]> = vec![[g.small(b), g.small(b), g.small(b)], [g.small(b), g.small(b), g.small(b)]];
    let calls = Arc::new(AtomicUsize::new(0));
    let dev: Option<Box<dyn Phase1Cols>> = Some(Box::new(Spy { calls: calls.clone() }));
    let ph = Phase1 {
        oracle,
        roots: Vec::new(),
        denom_at: Some(0),
        hfracs_at: None,
        limbs,
        range_limbs,
        atoms,
        req_legs,
        mr,
        b1_limbs,
        exp_ids: vec![1, 2],
        dev,
        dev_groups: 0,
    };
    (ph, calls)
}

/// Every vector the scrub must reach, from the exhaustive pattern of `Phase1` and of `Oracle`.
fn reach(ph: &Phase1) -> Vec<Seen> {
    let Phase1 { oracle, roots, denom_at, hfracs_at, limbs, range_limbs, atoms, req_legs, mr, b1_limbs, exp_ids, dev, dev_groups } = ph;
    // roots, denom_at, hfracs_at, exp_ids: Merkle roots and the ids and indices of the public root list (public).
    // dev_groups: which column groups the holder still keeps (a flag, public).
    let _ = (roots, denom_at, hfracs_at, exp_ids, dev_groups);
    // dev: the holder of device-held columns: its own `scrub` zeroes them (no host vector here).
    let _ = dev;
    // msgs: committed stack messages (secret). log: opening log, public. multi: C2' cells (secret).
    // claims: (oracle, column) pairs asked (public). forge: a test hook (public).
    let Oracle { msgs, log, multi, claims, forge } = oracle;
    let _ = (log, claims, forge);
    let mut out = Vec::new();
    let mut ids: Vec<_> = msgs.keys().copied().collect();
    ids.sort_by_key(|k| format!("{k:?}"));
    for id in ids {
        out.push(seen(format!("oracle.msgs[{id:?}]"), &msgs[&id].0));
    }
    let mut os: Vec<_> = multi.keys().copied().collect();
    os.sort();
    for o in os {
        out.push(seen(format!("oracle.multi[{o}]"), &multi[&o]));
    }
    // limbs: per instance, per leg, per limb: the limb columns (secret).
    for (i, a) in limbs.iter().enumerate() {
        for (j, b) in a.iter().enumerate() {
            for (k, c) in b.iter().enumerate() {
                out.push(seen(format!("limbs[{i}][{j}][{k}]"), c));
            }
        }
    }
    // range_limbs: the columns the range trees hold (stand-ins for a forger; secret like the limbs).
    for (i, a) in range_limbs.iter().enumerate() {
        for (j, b) in a.iter().enumerate() {
            for (k, c) in b.iter().enumerate() {
                out.push(seen(format!("range_limbs[{i}][{j}][{k}]"), c));
            }
        }
    }
    // atoms: per instance w, L, H, SP, SN (secret).
    for (i, a) in atoms.iter().enumerate() {
        for (j, c) in a.iter().enumerate() {
            out.push(seen(format!("atoms[{i}][{j}]"), c));
        }
    }
    // req_legs: per head the 6 leg columns (secret).
    for (i, a) in req_legs.iter().enumerate() {
        for (j, c) in a.iter().enumerate() {
            out.push(seen(format!("req_legs[{i}][{j}]"), c));
        }
    }
    // mr: the M_R multiplicities of the limb columns (a function of the secret limbs: secret).
    out.push(seen("mr", mr));
    // b1_limbs: form B1 l0, l1, l2 per instance (secret).
    for (i, a) in b1_limbs.iter().enumerate() {
        for (j, c) in a.iter().enumerate() {
            out.push(seen(format!("b1_limbs[{i}][{j}]"), c));
        }
    }
    out
}

/// 2 msgs + 2 multi + 8 limbs + 2 range_limbs + 10 atoms + 6 req_legs + 1 mr + 6 b1_limbs.
const VECTORS: usize = 2 + 2 + 8 + 2 + 10 + 6 + 1 + 6;

fn planted_check(ph: &Phase1) -> (usize, usize) {
    let before = reach(ph);
    assert_eq!(before.len(), VECTORS, "SCRUB2 FAIL phase1: the destructure reached {} vectors, the fixture holds {VECTORS}", before.len());
    let words: usize = before.iter().map(|p| p.len).sum();
    assert!(before.iter().any(|p| p.len >= 2 * CHUNK_WORDS), "SCRUB2 harness phase1: no vector on the parallel path");
    for p in &before {
        assert!(p.len > 0 && !p.zero, "SCRUB2 harness phase1: {} was not planted nonzero", p.name);
    }
    (before.len(), words)
}

#[test]
fn phase1_scrub_reaches_every_word_of_every_vector() {
    for threads in [1usize, 3, 16] {
        let (mut ph, calls) = build();
        let (vectors, words) = planted_check(&ph);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("SCRUB2 harness: rayon pool");
        pool.install(|| ph.scrub());
        let bad: Vec<String> = reach(&ph).iter().filter(|p| !p.zero).map(|p| format!("{} (len {}) has a nonzero word", p.name, p.len)).collect();
        assert!(bad.is_empty(), "SCRUB2 FAIL phase1 scrub threads={threads}: {}", bad.join("; "));
        assert_eq!(calls.load(Ordering::SeqCst), 1, "SCRUB2 FAIL phase1 scrub: the device holder was scrubbed {} times, want 1", calls.load(Ordering::SeqCst));
        println!("SCRUB2_OWNER phase1_all threads={threads} vectors={vectors} words={words} nonzero_before={words} nonzero_after=0");
    }
}

#[test]
fn phase1_drop_runs_the_scrub_of_every_column() {
    let (ph, calls) = build();
    let (vectors, words) = planted_check(&ph);
    drop(ph);
    // `Phase1::drop` calls `scrub` (its last step is the device holder's scrub) before any field is freed.
    assert!(calls.load(Ordering::SeqCst) >= 1, "SCRUB2 FAIL phase1 drop: Phase1::drop did not scrub (device holder calls {})", calls.load(Ordering::SeqCst));
    println!("SCRUB2_OWNER phase1_drop vectors={vectors} words={words} nonzero_before={words} holder_calls={}", calls.load(Ordering::SeqCst));
}

/// Device holder whose `scrub` panics (models N-7 fail-closed device scrub).
struct PanicSpy {
    calls: Arc<AtomicUsize>,
}

impl Phase1Cols for PanicSpy {
    fn limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn range_limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn atoms(&self) -> Vec<[Vec<B>; 5]> {
        Vec::new()
    }
    fn req_legs(&self) -> Vec<[Vec<B>; requant::N_LEGS]> {
        Vec::new()
    }
    fn scrub(&mut self) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        panic!("[P2GPU-SCRUB-REFUSED] injected device scrub panic");
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn build_panicking_dev() -> (Phase1, Arc<AtomicUsize>) {
    let (mut ph, _) = build();
    let calls = Arc::new(AtomicUsize::new(0));
    ph.dev = Some(Box::new(PanicSpy { calls: calls.clone() }));
    (ph, calls)
}

/// C2 (N7-3): under `ZKML_SCRUBW=1`, host Secret columns MUST be handed to the
/// scrub worker BEFORE `dev.scrub()` runs so a panicking device scrub never
/// drops host Secret vectors unzeroed. Control shows old order skips scrub.
#[test]
fn phase1_drop_worker_scrubs_host_before_panicking_dev_scrub_with_control() {
    // 1. Worker drop path: host columns move to scrub worker before dev panic.
    let (mut ph_w, calls_w) = build_panicking_dev();
    let (vectors_w, _) = planted_check(&ph_w);
    let jobs_before = crate::wipe::jobs();
    let res_w = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ph_w.drop_worker();
    }));
    assert!(res_w.is_err(), "C2: panicking device scrub must propagate");
    assert_eq!(calls_w.load(Ordering::SeqCst), 1, "C2: dev.scrub ran once");
    assert!(
        crate::wipe::jobs() >= jobs_before + 1,
        "C2: host Secret columns must be handed to scrub worker before dev.scrub panics"
    );
    let rem_words: usize = reach(&ph_w).iter().map(|s| s.len).sum();
    assert_eq!(rem_words, 0, "C2: zero unzeroed host Secret words remain on Phase1");
    // Defuse dev so Drop of ph_w at test exit does not panic again.
    ph_w.dev = None;

    // 2. Default scrub path: host columns zeroed before dev.scrub panics.
    let (mut ph_d, calls_d) = build_panicking_dev();
    planted_check(&ph_d);
    let res_d = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ph_d.scrub();
    }));
    assert!(res_d.is_err(), "C2 default path: dev panic must propagate");
    assert_eq!(calls_d.load(Ordering::SeqCst), 1);
    assert!(
        reach(&ph_d).iter().all(|s| s.zero),
        "C2 default path: every host Secret vector must read zero before dev.scrub"
    );
    ph_d.dev = None;

    // 3. Control (old N7-3 buggy order: dev.scrub before host take/defer).
    let (mut ph_ctl, calls_ctl) = build_panicking_dev();
    planted_check(&ph_ctl);
    let jobs_ctl0 = crate::wipe::jobs();
    let res_ctl = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(d) = ph_ctl.dev.as_mut() {
            d.scrub();
        }
        ph_ctl.drop_worker();
    }));
    assert!(res_ctl.is_err());
    assert_eq!(calls_ctl.load(Ordering::SeqCst), 1);
    assert_eq!(
        crate::wipe::jobs(),
        jobs_ctl0,
        "CONTROL: old order panics before defer, queuing 0 host scrub jobs"
    );
    let unzeroed_ctl = reach(&ph_ctl).iter().filter(|s| !s.zero).count();
    assert_eq!(
        unzeroed_ctl, vectors_w,
        "CONTROL: old order leaves all {vectors_w} host Secret vectors unzeroed"
    );
    // Clean up control fixture cleanly before dropping.
    ph_ctl.dev = None;
    ph_ctl.scrub();
    println!(
        "C2_PHASE1_DROP_WORKER_PASS vectors={vectors_w} rem_words=0 control_unzeroed={unzeroed_ctl}"
    );
}
