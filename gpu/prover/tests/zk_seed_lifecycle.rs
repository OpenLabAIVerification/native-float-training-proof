//! ZKSEED: separate-author tests of the per-attempt seed lifecycle
//! (RZK M3 rules L1, L2, L5, L6; tests T-SEED-1, T-SEED-3 in process).
//! Needs `--features cuda_kernels,field_k3,skel,seed_probe` and a GPU.
//! Counters are process-wide: every test takes LOCK and reads deltas.
#![cfg(all(feature = "seed_probe", feature = "skel", feature = "cuda_kernels"))]

use std::sync::Mutex;
use zkml_proto::c2p_gpu::{live_commitments, seed_counters, GpuCommitment};
use zkml_proto::skel::attempt;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape};

static LOCK: Mutex<()> = Mutex::new(());

const SHAPE: Shape = Shape { log_n: 12, log_m: 3 };
const CFG: CommitCfg = CommitCfg { layer: 1, oracle: 1, salted: true, zk: false, zk_e: false };

fn cells() -> Vec<u64> {
    (0..1u64 << SHAPE.log_n).map(|i| i.wrapping_mul(0x9e37_79b9) % 0xffff_ffff).collect()
}

/// Start of a test: no live seed, and a new attempt may draw (ZK7 688ad26b).
fn fresh() {
    attempt::wipe().expect("clean start");
    attempt::new_attempt();
}

fn delta(a: (usize, usize, usize), b: (usize, usize, usize)) -> (usize, usize, usize) {
    (b.0 - a.0, b.1 - a.1, b.2 - a.2)
}

fn salted_root() -> [u8; 32] {
    let seed = attempt::seed().expect("seed");
    let c = GpuCommitment::commit(seed, &cells(), SHAPE, CFG, &Params::SETTLED).expect("commit");
    c.root()
}

/// T-SEED-1, in 1 process: 2 attempts draw 2 seeds, each is wiped with a zero
/// read-back, no commitment of attempt 1 is alive in attempt 2, and the same
/// cells give a different salted root (the 2 seeds differ).
#[test]
fn two_attempts_in_one_process_draw_two_seeds_and_wipe_both() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let r1 = salted_root();
    let r1b = salted_root();
    assert_eq!(r1, r1b, "same attempt, same cells: same root (control)");
    assert!(attempt::live(), "attempt 1 holds its seed");
    attempt::wipe().expect("wipe 1");
    assert!(!attempt::live(), "no seed alive after the wipe of attempt 1");
    attempt::new_attempt();
    assert_eq!(live_commitments(), 0, "no commitment of attempt 1 alive in attempt 2");
    let r2 = salted_root();
    assert_ne!(r1, r2, "attempt 2 drew a new seed: the salted root changes");
    attempt::wipe().expect("wipe 2");
    assert!(!attempt::live());
    // 1 seed per attempt: made 2, both wiped with a zero read-back, 0 bad.
    assert_eq!(delta(c0, seed_counters()), (2, 2, 0));
}

/// A third attempt after a wipe differs from both earlier ones.
#[test]
fn three_attempts_have_three_distinct_roots() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let mut roots = Vec::new();
    for _ in 0..3 {
        roots.push(salted_root());
        attempt::wipe().expect("wipe");
        attempt::new_attempt();
    }
    assert!(roots[0] != roots[1] && roots[1] != roots[2] && roots[0] != roots[2]);
    assert_eq!(delta(c0, seed_counters()), (3, 3, 0));
}

/// L6, panic path: the guard wipes the seed on an unwind.
#[test]
fn guard_wipes_on_panic_unwind() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let r = std::panic::catch_unwind(|| {
        let _guard = attempt::Guard;
        let _ = salted_root();
        panic!("[ZKSEED] abort inside a commitment scope");
    });
    assert!(r.is_err());
    assert!(!attempt::live(), "the seed is gone after the unwind");
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0));
}

/// L6, an error returned from a commit call (a wrong cell count is refused):
/// the seed is still wiped on the way out.
#[test]
fn refused_commit_then_wipe_is_zero() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let seed = attempt::seed().expect("seed");
    let short = vec![1u64; 7];
    assert!(GpuCommitment::commit(seed, &short, SHAPE, CFG, &Params::SETTLED).is_err());
    attempt::wipe().expect("wipe");
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0));
    assert_eq!(live_commitments(), 0);
}

/// L6, a non-sticky device-side refusal: restore_rows on a commitment whose
/// rows were never dropped is refused by the library; the wipe still reads zero.
#[test]
fn device_refusal_then_wipe_is_zero() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let seed = attempt::seed().expect("seed");
    let cl = cells();
    let mut c = GpuCommitment::commit(seed, &cl, SHAPE, CFG, &Params::SETTLED).expect("commit");
    let r = c.restore_rows(&cl[..1 << 11], &Params::SETTLED);
    assert!(r.is_err(), "a restore with the wrong cell count must be refused");
    drop(c);
    attempt::wipe().expect("wipe");
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0));
}

mod cu {
    use std::ffi::c_void;
    unsafe extern "C" {
        pub fn cudaMalloc(p: *mut *mut c_void, n: usize) -> i32;
        pub fn cudaFree(p: *mut c_void) -> i32;
        pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        pub fn cudaGetLastError() -> i32;
    }
}

/// L6, allocation error: the device is filled until a commit cannot allocate;
/// the commit fails by return value and the wipe of the seed still reads zero.
#[test]
fn allocation_failure_then_wipe_is_zero() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let seed = attempt::seed().expect("seed");
    // log_n 24 needs far more than the 16 MiB left free below.
    let big = Shape { log_n: 24, log_m: 12 };
    let cl = vec![1u64; 1 << 24];
    let mut hog: Vec<*mut std::ffi::c_void> = Vec::new();
    unsafe {
        let (mut f, mut t) = (0usize, 0usize);
        assert_eq!(cu::cudaMemGetInfo(&mut f, &mut t), 0);
        let chunk = 256usize << 20;
        let keep = 16usize << 20;
        let mut left = f.saturating_sub(keep);
        while left >= chunk {
            let mut p = std::ptr::null_mut();
            if cu::cudaMalloc(&mut p, chunk) != 0 {
                break;
            }
            hog.push(p);
            left -= chunk;
        }
    }
    let r = GpuCommitment::commit(seed, &cl, big, CFG, &Params::SETTLED);
    let failed = r.is_err();
    drop(r);
    unsafe {
        for p in hog {
            cu::cudaFree(p);
        }
        let _ = cu::cudaGetLastError();
    }
    assert!(failed, "the commit must fail with the device full");
    attempt::wipe().expect("the wipe works after an allocation failure");
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0));
    assert_eq!(live_commitments(), 0);
}

fn run_child(name: &str) -> (Option<i32>, String) {
    let exe = std::env::current_exe().expect("test exe");
    let o = std::process::Command::new(exe)
        .args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"])
        .env_remove("ZKML_TEST_ABORT_AT")
        .output()
        .expect("child");
    (o.status.code(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

#[test]
#[ignore = "CHILD: re-exec'd by the K-S2 exit test, never run alone"]
fn child_exit_after_draw() {
    let _ = salted_root();
    attempt::exit(3);
}

/// L6, the explicit exit path of the binary (exit_wiped -> attempt::exit): the
/// process leaves with the refusal's code and the line proves the wipe ran first.
#[test]
fn exit_after_the_draw_wipes_first() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rc, t) = run_child("child_exit_after_draw");
    assert_eq!(rc, Some(3), "exit code of the refusal: {t}");
    assert!(t.contains("[SEED] exit: made 1 wiped_zero 1 wiped_nonzero 0 live 0"), "wipe before exit: {t}");
}

/// L1: after the L5 wipe, a second seed in the same attempt is refused by name;
/// new_attempt starts the next one.
#[test]
fn second_seed_in_one_attempt_is_refused() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let c0 = seed_counters();
    let _ = attempt::seed().expect("seed");
    attempt::wipe().expect("wipe");
    let e = attempt::seed().err().expect("a seed after the wipe must be refused");
    assert!(e.contains("a second seed in 1 attempt"), "named refusal: {e}");
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0), "the refused call drew nothing");
    attempt::new_attempt();
    let _ = attempt::seed().expect("a new attempt draws");
    attempt::wipe().expect("wipe 2");
    assert_eq!(delta(c0, seed_counters()), (2, 2, 0));
}

/// L2 (T-SEED-9): wipe_strict refuses by name when a commitment is alive at
/// the wipe, and passes when it is gone.
#[test]
fn strict_wipe_refuses_a_live_commitment() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fresh();
    let seed = attempt::seed().expect("seed");
    let kept = GpuCommitment::commit(seed, &cells(), SHAPE, CFG, &Params::SETTLED).expect("commit");
    let e = attempt::wipe_strict().err().expect("must refuse with a live commitment");
    assert!(e.contains("commitment(s) alive at the seed wipe"), "named: {e}");
    drop(kept);
    attempt::new_attempt();
    let seed = attempt::seed().expect("seed 2");
    let c = GpuCommitment::commit(seed, &cells(), SHAPE, CFG, &Params::SETTLED).expect("commit 2");
    drop(c);
    attempt::wipe_strict().expect("nothing alive: strict wipe passes");
}

/// G-14: L4 keeps `kept_model` and `kept_boundary` in `v4::end::END`. An abort at
/// `in_layer_opening` (with `attempt::Guard` + `ProofGuard`) and `v4::end::clear()` must drop
/// `END` before `attempt::wipe()` so `dangling_at_last_wipe() == 0`; raw `wipe_strict()` without
/// dropping `END` is the positive control that catches the dangling kept commitments.
#[test]
fn v4_end_kept_commitments_drop_before_seed_wipe_on_in_layer_opening_abort() {
    use zkml_reduction::goldilocks::Goldilocks as B;
    use zkml_proto::skel::full::ProofGuard;
    use zkml_proto::skel::v4::{end, EndLayout, EndMode, EndSlot, ORACLE_BOUNDARY, ORACLE_MODEL};
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mk_lay = || EndLayout {
        layers: 1,
        seq: 128,
        slots: vec![
            EndSlot { oracle: ORACLE_MODEL, name: "m".into(), offset: 0, log_size: 12 },
            EndSlot { oracle: ORACLE_BOUNDARY, name: "b".into(), offset: 0, log_size: 12 },
        ],
        model: (12, 3),
        boundary: (12, 3),
    };
    let mk_data = || vec![(0u64, (0..1u64 << 12).map(|i| B::from(i + 1)).collect::<Vec<B>>())];

    // Positive control: raw wipe_strict while END holds kept commitments must refuse with dangling == 2.
    fresh();
    end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin ctrl");
    assert_eq!(live_commitments(), 2, "control: L4 keeps model + boundary host Merkle handles");
    let err = attempt::wipe_strict().expect_err("control: raw wipe_strict must refuse dangling END");
    assert!(err.contains("commitment(s) alive"), "{err}");
    assert_eq!(attempt::dangling_at_last_wipe(), 2);
    end::drop_state();
    assert_eq!(live_commitments(), 0);

    // Honest unwind simulating abort_point("in_layer_opening") inside attempt::Guard + ProofGuard.
    fresh();
    let c0 = seed_counters();
    let res = std::panic::catch_unwind(|| {
        let _attempt_guard = attempt::Guard;
        let _proof_guard = ProofGuard::new();
        end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin");
        assert_eq!(live_commitments(), 2);
        panic!("[T-SEED] abort at in_layer_opening");
    });
    assert!(res.is_err());
    assert_eq!(attempt::dangling_at_last_wipe(), 0, "G-14: unwind must drop END before seed wipe");
    assert_eq!(live_commitments(), 0, "no kept O_end commitment may survive unwind");
    assert!(!attempt::live());
    assert!(!end::on());
    assert_eq!(delta(c0, seed_counters()), (1, 1, 0));

    // v4::end::clear() must also drop END before wiping the seed.
    fresh();
    let c1 = seed_counters();
    end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin clear");
    assert_eq!(live_commitments(), 2);
    end::clear();
    assert_eq!(attempt::dangling_at_last_wipe(), 0, "G-14: v4::end::clear must drop END before wipe");
    assert_eq!(live_commitments(), 0);
    assert!(!attempt::live());
    assert_eq!(delta(c1, seed_counters()), (1, 1, 0));
}

/// G-3 & G-10: zero-state counters `(dcache_bytes, pin_ring_live, front_cache_bytes)`
/// read >0 while `PinRing` is live (positive control), preserve `PinRing` across `p_begin`
/// wipe, and drop strictly to `(0, 0, 0)` on `ProofGuard` panic unwind, `v4::end::clear()`,
/// and `p_abort()`.
#[test]
fn zero_state_counters_and_pin_ring_cleared_on_proof_guard_unwind_and_end_clear() {
    use zkml_proto::c2p_gpu::pin_ring_live;
    use zkml_proto::skel::full;
    use zkml_proto::skel::v4::{end, EndLayout, EndMode, EndSlot, ORACLE_BOUNDARY, ORACLE_MODEL};
    use zkml_reduction::goldilocks::Goldilocks as B;

    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mk_lay = || EndLayout {
        layers: 1,
        seq: 128,
        model: (12, 3),
        boundary: (12, 3),
        slots: vec![
            EndSlot { oracle: ORACLE_MODEL, offset: 0, log_size: 12, name: "m0".into() },
            EndSlot { oracle: ORACLE_BOUNDARY, offset: 0, log_size: 12, name: "b0".into() },
        ],
    };
    let mk_data = || vec![(0u64, (0..1u64 << 12).map(|i| B::from(i + 1)).collect::<Vec<B>>())];

    // Positive control: `end::begin` commits host slots through `PinRing`, so `pin_ring_live() > 0`.
    fresh();
    let res = std::panic::catch_unwind(|| {
        let _ag = attempt::Guard;
        let _pg = full::ProofGuard::new();
        end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin");
        let live_after_begin = pin_ring_live();
        assert!(live_after_begin > 0, "positive control: PinRing must be live after host-slot commit");
        // G-10: wipe_staging wipes PinRing contents without unpinning (used at p_begin).
        GpuCommitment::wipe_staging();
        assert_eq!(pin_ring_live(), live_after_begin, "wipe_staging must keep PinRing pinned");
        panic!("[T-SEED] abort at in_layer_opening");
    });
    assert!(res.is_err());
    assert_eq!(
        full::zero_state_counters(),
        (0, 0, 0),
        "G-3/G-10: ProofGuard + attempt::Guard unwind must leave zero dcache/PinRing/front-cache state"
    );

    // `v4::end::clear()` must also drop PinRing, dcache, and front-cache to (0, 0, 0).
    fresh();
    end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin 2");
    assert!(pin_ring_live() > 0, "positive control 2: PinRing live before end::clear");
    end::clear();
    assert_eq!(
        full::zero_state_counters(),
        (0, 0, 0),
        "G-3/G-10: v4::end::clear() must leave zero dcache/PinRing/front-cache state"
    );

    // `p_abort()` must also leave (0, 0, 0).
    fresh();
    end::begin(mk_lay(), EndMode::Open, vec![0u8; 32], 0, mk_data(), mk_data()).expect("begin 3");
    assert!(pin_ring_live() > 0, "positive control 3: PinRing live before p_abort");
    end::drop_state();
    full::p_abort();
    assert_eq!(
        full::zero_state_counters(),
        (0, 0, 0),
        "G-3/G-10: p_abort() must leave zero dcache/PinRing/front-cache state"
    );
    attempt::wipe().expect("final wipe");
}
