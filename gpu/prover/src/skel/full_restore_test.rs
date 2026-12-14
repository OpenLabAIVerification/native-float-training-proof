//! Device test of the restore path of a dropped main commitment of a masked layer (P-SPEED-146):
//! `main_commit` and `restore_main_rows` of full.rs, with registered port slot units.

use super::*;
use crate::skel::msc_route as mr;
use zkml_reduction::fasr_next::c2p::pcs;
use zkml_reduction::skel::c2p_map::{ColSlot, Commitment, LayerMap};
use zkml_reduction::skel::mask_slot::{layer_space, R_B_START, R_S_START, ROUND_FRAME};
use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter, mask_value_in};

const LAYER: u32 = 5;
const LOG_N: u32 = 21;
const LOG_M: u32 = 6; // c2p_main: log_n.min(6)
const COL_LOG: u32 = 10;
const UNITS: usize = 256;
// Small public dims: the schedule of all 256 units fits R-B at LOG_N 21.
const DIMS: mr::LayerDims = mr::LayerDims { ns: 2, nm: 2, nd: 2, nf: 2 };

struct Fx {
    key: [u8; 32],
    map: LayerMap,
    stacks: Stacks,
    be: Backend,
}

fn cfg() -> pcs::CommitCfg {
    pcs::CommitCfg { layer: LAYER, oracle: 1, salted: false, zk: false, zk_e: false }
}

fn fixture() -> Fx {
    let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    crate::skel::attempt::set_test_seed(key);
    let slot = ColSlot { id: CommitId::Mr, slot: 0, log_size: COL_LOG, offset: 0 };
    let empty = Commitment { slots: Vec::new(), cells: 0, log_n: 0 };
    let map = LayerMap {
        main: Commitment { slots: vec![slot], cells: 1 << COL_LOG, log_n: LOG_N },
        cast_y: empty.clone(),
        exp_y: empty,
    };
    let col: Vec<B> = (0..1u64 << COL_LOG).map(|i| B::from(i * 977 + 13)).collect();
    let mut st = HashMap::new();
    st.insert(CommitId::Mr, (col, COL_LOG as usize));
    NL.with(|n| n.set(2));
    mr::drop_all();
    Fx { key, map, stacks: Rc::new(RefCell::new(st)), be: Backend::new() }
}

/// The prover's order (P-CLAIM-227): the schedule of the layer before its first main commit.
fn register() {
    assert_eq!(mr::register_layer_schedule(LAYER, DIMS).unwrap(), UNITS);
    assert_eq!(mr::layer_units(LAYER), UNITS);
}

/// The arms after the commit: each checks its unit, inserts nothing. Returns the count.
fn arms_check() -> usize {
    let mut n = 0;
    for sh in mr::layer_shapes(DIMS).unwrap() {
        let place = mr::PortPlace { inst: sh.inst, first_round: sh.first_round, first_q: 0 };
        let it = mr::PortInst { effs: Default::default(), layer: LAYER, k: sh.degs.len(), place, atoms: 1, degs: sh.degs.clone() };
        mr::register_port_unit(&it, &sh.degs).unwrap_or_else(|e| panic!("arm check: {e}"));
        n += 1;
    }
    n
}

/// A small held exp witness workspace: the device branch of main_commit needs one.
fn install_held() {
    let w = zkml_reduction::wide_exp::WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 };
    let d = crate::gpu1to1::wit_dev::ExpDev::with_cfg(2, 2, zkml_reduction::skel::exp_cfg(&w), &vec![B::from(0u64); 16])
        .expect("held workspace")
        .held();
    crate::gpu1to1::wit_dev::held_install(d);
    assert!(crate::gpu1to1::wit_dev::held_on());
}

/// The cells the host reference gives: the data columns and the slot window words.
fn want_cells(fx: &Fx) -> Vec<u64> {
    let mut want = c2p_cells(&fx.map, &fx.stacks, LOG_N);
    let start = (1usize << LOG_N) - (1 << 20);
    assert!(want[start..start + mr::SLOT_WINDOW as usize].iter().all(|&w| w == 0), "slot window starts zero");
    for sh in mr::layer_shapes(DIMS).unwrap() {
        let degs = &sh.degs;
        for (j, &d) in degs.iter().enumerate() {
            let base = start + (R_B_START + ROUND_FRAME * (sh.first_round + j as u64)) as usize;
            for e in 0..=d {
                for t in 0..3 {
                    let c = mask_counter(degs, j, e, t).unwrap();
                    want[base + cell_in_block(d, e, t).unwrap()] = mask_value_in(&fx.key, layer_space(LAYER), sh.inst, c);
                }
            }
        }
    }
    // The scatter of a scheduled layer also writes the home scalar groups into R-S (stop 12).
    let nq = mr::layer_home_scalars(LAYER).expect("a scheduled layer has home scalar groups");
    let words = crate::skel::attempt::seed().expect("seed").scal_words(layer_space(LAYER), 0, nq).expect("scal words");
    assert!(words.iter().any(|&w| w != 0), "control: the home scalar words are not all zero");
    for (i, &w) in words.iter().enumerate() {
        let at = start + R_S_START as usize + i;
        assert_eq!(want[at], 0, "R-S cell {i} starts zero");
        want[at] = w;
    }
    want
}

fn msg(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// The cells that the commit and the restore both build, read back: equal to the reference word
/// for word over the whole layer and over the slot window.
fn cells_equal_reference(fx: &Fx) {
    let eng = crate::gpu1to1::ak3::Eng::new().expect("engine");
    let mut cells = c2p_cells_dev(LAYER as u16, &eng, &fx.map, &fx.stacks, LOG_N, None);
    let n = unsafe { mr::scatter_layer_guarded(LAYER, cells.ptr_mut(), LOG_N, main_data_end(&fx.map)) }.expect("scatter");
    assert_eq!(n, UNITS);
    eng.stream().sync("restore test: cells").expect("sync");
    let got = cells.download_on(eng.stream()).expect("download");
    let want = want_cells(fx);
    let start = (1usize << LOG_N) - (1 << 20);
    let win = start..start + mr::SLOT_WINDOW as usize;
    assert!(got[win.clone()] == want[win.clone()], "slot window differs from the reference");
    assert!(got[win.clone()].iter().any(|&w| w != 0), "control: the window holds mask words");
    assert!(got == want, "cells differ from the reference");
    mr::drop_all();
    register();
}

/// Mutant 0 is the honest path; `held`: a held exp witness, else option A (host stacks only).
/// Returns the panic text of the restore, if it panicked.
fn drive(m: u8, held: bool) -> Option<String> {
    TEST_MUTANT.with(|c| c.set(m));
    let fx = fixture();
    if held {
        install_held();
    }
    register();
    if m == 0 {
        cells_equal_reference(&fx);
    }
    let d0 = crate::c2p_gpu::d2h_count_for_test();
    let mut com = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    let root = com.root();
    if m == 0 {
        assert_eq!(mr::layer_units(LAYER), UNITS, "the first commit drops the units before the restore");
        assert_eq!(arms_check(), UNITS);
    }
    assert!(com.drop_rows(), "rows dropped");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        restore_main_rows(LAYER as u16, fx.be, &fx.map, &fx.stacks, LOG_N, &mut com, None);
    }));
    let d1 = crate::c2p_gpu::d2h_count_for_test();
    TEST_MUTANT.with(|c| c.set(0));
    let out = match r {
        Err(e) => Some(msg(&e)),
        Ok(()) => {
            assert_eq!(com.root(), root, "restore changed the root");
            assert_eq!(d1 - d0, 0, "commit and restore made a D2H copy");
            assert_eq!(mr::layer_units(LAYER), 0, "drop_layer after restore_dev left units");
            assert!(!crate::gpu1to1::wit_dev::held_on(), "the restore keeps the held witness");
            None
        }
    };
    mr::drop_all();
    let _ = crate::gpu1to1::wit_dev::held_release();
    out
}

// The attempt seed and the D2H counter are process wide: 1 test at a time.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    crate::skel::attempt::test_serial()
}

#[test]
fn restore_of_a_dropped_masked_main_equals_the_commit() {
    let _s = serial();
    assert!(drive(0, true).is_none(), "the honest restore panicked");
}

/// Option A: no held witness, the cells from the host stacks on the device.
#[test]
fn restore_from_host_stacks_equals_the_commit() {
    let _s = serial();
    assert!(drive(0, false).is_none(), "the honest restore panicked");
}

/// R-284: the host staging of the slot upload holds stack words and reads back 0 after.
#[test]
fn host_staging_wiped_after_the_upload() {
    let _s = serial();
    let run = |m: u8| {
        TEST_MUTANT.with(|c| c.set(m));
        let fx = fixture();
        let s0 = STAGING.with(|c| c.get());
        let eng = crate::gpu1to1::ak3::Eng::new().expect("engine");
        drop(c2p_cells_dev(LAYER as u16, &eng, &fx.map, &fx.stacks, LOG_N, None));
        TEST_MUTANT.with(|c| c.set(0));
        mr::drop_all();
        let s1 = STAGING.with(|c| c.get());
        (s1.0 - s0.0, s1.1 - s0.1, s1.2 - s0.2)
    };
    assert_eq!(run(0), (1, 0, 1), "honest: 1 staging, it held words, read back 0");
    assert_eq!(run(MUT_NO_STAGING_WIPE), (1, 1, 1), "control: no wipe reads back nonzero");
}

#[test]
fn mutant_without_the_rescatter_dies() {
    let _s = serial();
    for held in [true, false] {
        let e = drive(MUT_NO_RESCATTER, held).expect("the mutant restore must be refused");
        assert!(e.contains("restoring the main rows"), "{e}");
    }
}

#[test]
fn mutant_that_drops_the_units_after_the_first_commit_dies() {
    let _s = serial();
    for held in [true, false] {
        let e = drive(MUT_DROP_UNITS, held).expect("the mutant restore must be refused");
        assert!(e.contains("restoring the main rows"), "{e}");
    }
}

/// The first root is the root of the cells plus the scatter of the scheduled units (O6).
/// Control: the old order (units after the commit) gives a different root.
#[test]
fn first_root_holds_the_scheduled_units() {
    let _s = serial();
    let fx = fixture();
    register();
    let want = want_cells(&fx);
    let refc = fx.be.commit(&want, LOG_N, LOG_M, cfg());
    let first = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    assert_eq!(first.root(), refc.root(), "first root differs from cells + scatter");
    assert_eq!(arms_check(), UNITS);
    mr::drop_all();
    let plain = fx.be.commit(&c2p_cells(&fx.map, &fx.stacks, LOG_N), LOG_N, LOG_M, cfg());
    let late = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    register();
    assert_eq!(late.root(), plain.root(), "control: no unit before the commit");
    assert_ne!(late.root(), first.root(), "control: units registered after the commit change nothing");
    mr::drop_all();
}

/// The redo with a masked slot: same cells, same root; the units go with it. A host main commit
/// refuses a registered unit by name.
/// R7 (CPU run of prover code): step Y1 runs with gpu None on purpose, because the guard at
/// full.rs:608-612 is on the host path only (dev_cells_on, full.rs:633-635, is false there).
/// The arm that runs is the device one: the test asserts dev_cells_on on the GPU backend.
#[test]
fn redo_with_a_slot_and_the_host_main_commit_refusal() {
    let _s = serial();
    let fx = fixture();
    install_held();
    register();
    let first = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    assert_eq!(mr::layer_units(LAYER), UNITS);
    let _ = crate::gpu1to1::wit_dev::held_release();
    mr::drop_all();
    install_held();
    register();
    let d0 = crate::c2p_gpu::d2h_count_for_test();
    let redo = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), true, None);
    assert_eq!(crate::c2p_gpu::d2h_count_for_test() - d0, 0, "redo made a D2H copy");
    assert_eq!(redo.root(), first.root(), "the redo root differs");
    assert_eq!(mr::layer_units(LAYER), 0, "the redo keeps the units");
    assert!(!crate::gpu1to1::wit_dev::held_on());
    // Option A: no held witness, a registered unit: the device commit from host stacks.
    mr::drop_all();
    register();
    assert!(dev_cells_on(fx.be, LAYER), "a GPU backend with a registered unit takes the device arm");
    let a = main_commit(fx.be, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    assert_eq!(a.root(), first.root(), "the host-stack device root differs");
    // Y1: a pure host backend with a registered unit: the host main commit refuses by name.
    mr::drop_all();
    register();
    let host = Backend { gpu: None };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // gpu None: dev_cells_on is false, so the host path and its units assert run.
        main_commit(host, &fx.map, &fx.stacks, LOG_N, LOG_M, cfg(), false, None);
    }));
    let e = msg(&r.err().expect("host main commit must refuse"));
    assert!(e.contains("host main commit refused"), "{e}");
    mr::drop_all();
}

/// G-13: pipe-path `ExpBlock` openings run via `mle_cols_batch_fast` BEFORE `release_held()` and
/// match the `cells`-buffer dot values bit-for-bit; remaining non-`ExpBlock` openings evaluate via
/// `eval_main_opens_from_cells_missing`; failing control proves `with_held_keyed` after
/// `release_held()` returns `Err` (catching the W7F post-release ordering regression).
#[test]
fn pipe_exp_block_opens_run_before_release_held_and_post_release_refuses() {
    use ark_ff::Zero;
    use zkml_reduction::cast_exact_ref::exp as d1;
    let _s = serial();
    let _ = crate::gpu1to1::wit_dev::held_release();
    let (ns, nd, heads, kv, chunk) = (6usize, 6usize, 1usize, 1usize, 1usize);
    let c = d1::ExpCfg::attention(nd).expect("exp cfg");
    let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
    let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
    let (s, kd) = (1usize << ns, 64usize);
    let q: Vec<u8> = (0..heads * s * kd).map(|i| if i % 5 == 0 { 0x38 } else { 0x00 }).collect();
    let k: Vec<u8> = (0..kv * s * kd).map(|i| if i % 7 == 0 { 0x38 } else { 0x00 }).collect();
    let v512 = |code: u8| -> i64 {
        let f = zkml_reduction::fp8::Fp8 { sign: code & 0x80 != 0, exp: (code >> 3) & 15, mantissa: code & 7 };
        let (neg, m, exp) = f.dyadic();
        let v = (m as i64) << (exp + 9);
        if neg { -v } else { v }
    };
    let qv: Vec<i64> = q.iter().map(|&x| v512(x)).collect();
    let kv_i: Vec<i64> = k.iter().map(|&x| v512(x)).collect();
    let sc: Vec<i64> = (0..s * s)
        .map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kv_i[(z % s) * kd + d]).sum())
        .collect();
    let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1 head");
    let denom: Vec<u128> = hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect();
    let mut d = crate::gpu1to1::wit_dev::ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk)))
        .expect("kattn ws")
        .held()
        .with_smax_dev(false);
    let _ = d.kattn_all(&q, &k, &[denom.as_slice()]).expect("kattn witness");
    crate::gpu1to1::wit_dev::held_install_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(LAYER, 0), d)
        .expect("install keyed");

    // Map with 1 non-ExpBlock slot (Mr) + ExpBlock(0, 0) (3 active slots + 1 padding slot).
    let b0 = &hw.blocks[0].blk;
    let exp_log = (b0.nr + b0.nc) as u32;
    let exp_n = 1u64 << exp_log;
    let mr_off = 0u64;
    let mr_n = 1u64 << COL_LOG;
    let exp_base = ((mr_off + mr_n + exp_n - 1) / exp_n) * exp_n;
    let mut slots = vec![ColSlot { id: CommitId::Mr, slot: 0, log_size: COL_LOG, offset: mr_off }];
    for sl in 0..4usize {
        slots.push(ColSlot {
            id: CommitId::ExpBlock(0, 0),
            slot: sl,
            log_size: exp_log,
            offset: exp_base + (sl as u64) * exp_n,
        });
    }
    let used = exp_base + 4 * exp_n;
    let log_n = used.next_power_of_two().trailing_zeros().max(LOG_N);
    let empty = Commitment { slots: Vec::new(), cells: 0, log_n: 0 };
    let map = LayerMap { main: Commitment { slots, cells: used, log_n }, cast_y: empty.clone(), exp_y: empty };
    let mr_col: Vec<B> = (0..1u64 << COL_LOG).map(|i| B::from(i * 313 + 7)).collect();
    let mut st = HashMap::new();
    st.insert(CommitId::Mr, (mr_col.clone(), COL_LOG as usize));
    let stacks: Stacks = Rc::new(RefCell::new(st));

    let eng = crate::gpu1to1::ak3::Eng::new().expect("engine");
    let cells = c2p_cells_dev(LAYER as u16, &eng, &map, &stacks, log_n, None);

    let pt_mr: Vec<E> = (0..COL_LOG as usize).map(|i| E::from((i as u64) * 17 + 3)).collect();
    let pt_exp: Vec<E> = (0..exp_log as usize).map(|i| E::from((i as u64) * 29 + 5)).collect();
    let o_mr = (CommitId::Mr, pt_mr.clone(), E::zero());
    let o_exp = (CommitId::ExpBlock(0, 0), pt_exp.clone(), E::zero());
    let main_opens = vec![&o_mr, &o_exp];

    // Pipe order: ExpBlock opens via mle_cols_batch_fast BEFORE release_held(), then remaining via cells.
    let mut vals_opt: Vec<Option<Vec<E>>> = vec![None; main_opens.len()];
    let _ = eval_exp_block_opens_batch(LAYER as u16, &map, &main_opens, &mut vals_opt);
    assert!(vals_opt[1].is_some(), "ExpBlock must be filled by mle_cols_batch_fast before release_held");
    assert!(vals_opt[0].is_none(), "non-ExpBlock left for eval_main_opens_from_cells_missing");
    eval_main_opens_from_cells_missing(&eng, &cells, &map, &main_opens, &mut vals_opt, true);
    let got_mr = vals_opt[0].as_ref().expect("mr val");
    let got_exp = vals_opt[1].as_ref().expect("exp val");

    // Reference: cells-only evaluation matches mle_cols_batch_fast bit-for-bit, and Mr matches host col_evals.
    let mut ref_opt: Vec<Option<Vec<E>>> = vec![None; main_opens.len()];
    eval_main_opens_from_cells_missing(&eng, &cells, &map, &main_opens, &mut ref_opt, true);
    assert_eq!(got_exp, ref_opt[1].as_ref().unwrap(), "ExpBlock batch value must match cells dot");
    assert_eq!(got_mr, &col_evals(&mr_col, COL_LOG as usize, &[0], &pt_mr), "Mr value must match host");

    // Failing control (G-13): calling mle_cols_batch_fast AFTER release_held() must return Err.
    release_held();
    let post = crate::gpu1to1::wit_dev::with_held_keyed(
        crate::gpu1to1::wit_dev::HeldKey::exp(LAYER, 0),
        |e| e.mle_cols_batch_fast::<E>(&[(0, 0, &pt_exp)]),
    );
    let err = post.expect_err("control: mle_cols_batch_fast after release_held must refuse");
    assert!(err.contains("no held exp witness"), "unexpected post-release error: {err}");

    // Source ordering check inside finish_layer's pipe_ready path (G-13).
    fn check_pipe_order(body: &str) -> bool {
        let code: String = body.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        let Some(pos_join) = code.find("rep_h.join()") else { return false };
        let Some(pos_eval) = code.find("eval_exp_block_opens_batch(") else { return false };
        let Some(pos_rel) = code.find("release_held();") else { return false };
        let Some(pos_rest) = code.find("restore_dev_ref(") else { return false };
        pos_join < pos_eval && pos_eval < pos_rel && pos_rel < pos_rest
    }
    let full_src = include_str!("full.rs");
    let pipe_at = full_src.find("let (rec, pre_pipe)").expect("pipe block");
    let pipe_end = full_src[pipe_at..].find("let c2p_part").expect("pipe end");
    let pipe_body = &full_src[pipe_at..pipe_at + pipe_end];
    assert!(check_pipe_order(pipe_body), "G-13 order violated");
    // Mutant control (P2-3): moving release_held() above rep_h.join() must fail the order check.
    let bad_pipe = pipe_body
        .replacen("release_held();", "", 1)
        .replacen("let rec = rep_h.join()", "release_held();\nlet rec = rep_h.join()", 1);
    assert!(!check_pipe_order(&bad_pipe), "G-13 control: early release_held() must be rejected");
    drop(cells);
}

/// P2-1 control: `ProofGuard::drop` clears planted `PinRing` bytes to `(0, 0, 0)` on the honest
/// path, and under `cfg(test)` increments `ZERO_STATE_NONZERO` (without aborting a multi-threaded
/// `pl4` test binary) when `MUT_SKIP_PG_FREE_STAGING` leaves `PinRing` live.
#[test]
fn proof_guard_drop_counts_nonzero_zero_state_on_planted_pin_ring() {
    use std::sync::atomic::Ordering::Relaxed;
    let _s = serial();
    let _pool = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MUTANT.with(|c| c.set(0));
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::c2p_gpu::drain_dcache();
        }
    }
    let _rst = Reset;

    // Honest arm: ProofGuard drop frees planted PinRing and records 0 violations.
    crate::c2p_gpu::test_pin_ring_alloc(1 << 20).expect("plant pin_ring honest");
    assert!(crate::c2p_gpu::pin_ring_live() >= (2 << 20), "control: PinRing must be live before drop");
    let z0 = ZERO_STATE_NONZERO.load(Relaxed);
    {
        let _pg = ProofGuard::new();
    }
    assert_eq!(zero_state_counters(), (0, 0, 0), "honest ProofGuard drop must zero all caches");
    assert_eq!(ZERO_STATE_NONZERO.load(Relaxed), z0, "honest drop must not increment ZERO_STATE_NONZERO");

    // Planted failing control: skipped free_staging leaves PinRing live and fires the counter.
    crate::c2p_gpu::test_pin_ring_alloc(1 << 20).expect("plant pin_ring mutant");
    assert!(crate::c2p_gpu::pin_ring_live() >= (2 << 20), "control: PinRing live before mutant drop");
    TEST_MUTANT.with(|c| c.set(MUT_SKIP_PG_FREE_STAGING));
    {
        let _pg = ProofGuard::new();
    }
    TEST_MUTANT.with(|c| c.set(0));
    assert_eq!(
        ZERO_STATE_NONZERO.load(Relaxed),
        z0 + 1,
        "P2-1 control: planted PinRing leak must fire ProofGuard zero-state counter"
    );
    crate::c2p_gpu::GpuCommitment::free_staging();
    crate::c2p_gpu::drain_dcache();
    assert_eq!(zero_state_counters(), (0, 0, 0), "cleanup must restore zero state");
}

/// P2-5 control (G-2): `p4_pre_open_trim()` drains retained `dcache` to 0 bytes before the P4
/// opening peak; skipping the drain via `MUT_SKIP_P4_DCACHE_DRAIN` leaves `dcache_bytes() > 0`.
#[test]
fn p4_pre_open_trim_drains_dcache_and_skipped_drain_mutant_leaves_bytes() {
    let _s = serial();
    let _pool = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MUTANT.with(|c| c.set(0));
            crate::c2p_gpu::drain_dcache();
        }
    }
    let _rst = Reset;

    // Honest arm: planted 1 MiB dcache block is drained to 0 at P4 pre-open.
    crate::c2p_gpu::test_dcache_plant(1 << 20).expect("plant dcache honest");
    assert!(crate::c2p_gpu::dcache_bytes() >= (1 << 20), "control: dcache must be > 0 before P4 trim");
    p4_pre_open_trim();
    assert_eq!(crate::c2p_gpu::dcache_bytes(), 0, "G-2 honest: p4_pre_open_trim must drain dcache to 0");

    // Mutant arm: skipped drain leaves > 0 retained bytes at the P4 mark.
    crate::c2p_gpu::test_dcache_plant(1 << 20).expect("plant dcache mutant");
    assert!(crate::c2p_gpu::dcache_bytes() >= (1 << 20), "control: dcache must be > 0 before mutant trim");
    TEST_MUTANT.with(|c| c.set(MUT_SKIP_P4_DCACHE_DRAIN));
    p4_pre_open_trim();
    TEST_MUTANT.with(|c| c.set(0));
    assert!(
        crate::c2p_gpu::dcache_bytes() >= (1 << 20),
        "G-2 control: skipped P4 drain mutant must leave dcache_bytes() > 0"
    );
    crate::c2p_gpu::drain_dcache();
    assert_eq!(crate::c2p_gpu::dcache_bytes(), 0, "cleanup must drain dcache");
}
