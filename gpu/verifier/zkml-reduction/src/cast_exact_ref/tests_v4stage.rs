//! The rayon staging of form B1 (`b1::build_fast`, `mlph::cast_cols_par`,
//! `B1Layer::build_lean`) gives the serial reference's witness and columns.

use super::b1::*;
use super::mlph::*;
use super::tests_b1::*;
use super::*;
use crate::skel::b1p::B1Layer;

fn same_wit(a: &B1Wit, b: &B1Wit, with_wi: bool) {
    assert_eq!(a.cols, b.cols);
    assert_eq!((&a.fb, &a.xstar, &a.codes, &a.idx), (&b.fb, &b.xstar, &b.codes, &b.idx));
    if with_wi {
        assert_eq!(a.wi, b.wi);
    }
}

fn cases() -> Vec<Inst> {
    let mut v = all_honest();
    v.push(toy(7, 5));
    v
}

#[test]
fn build_fast_equals_build_and_cast_cols_par_equals_cast_cols() {
    for i in cases() {
        let a = build(OCP, i.n_c, &i.w).unwrap();
        let b = build_fast(OCP, i.n_c, &i.w, true).unwrap();
        same_wit(&a, &b, true);
        assert_eq!(cast_cols(OCP, &a), cast_cols_par(OCP, &b), "{}", i.name);
        let c = build_fast(OCP, i.n_c, &i.w, false).unwrap();
        same_wit(&a, &c, false);
        assert!(c.wi.is_empty());
    }
}

#[test]
fn build_fast_refuses_as_build_does() {
    let low = blocks(2, &[vec![300 << 20], vec![0, 0, 0, 0]]);
    let at9 = blocks(2, &[vec![300 << 20], vec![448 << 9]]);
    let hi = blocks(2, &[vec![300 << 20], vec![(448 << 53) + 1]]);
    for w in [low, at9, hi] {
        assert_eq!(build(OCP, 2, &w).unwrap_err(), build_fast(OCP, 2, &w, true).unwrap_err());
    }
}

#[test]
fn lean_layer_keeps_the_committed_columns_and_the_shapes() {
    for i in cases() {
        let full = B1Layer::build(OCP, i.n_c, &i.w).unwrap();
        let lean = B1Layer::build_lean(OCP, i.n_c, &i.w).unwrap();
        assert_eq!((full.f(), full.f_lo(), full.k(), full.n_h(), full.n_b()), (lean.f(), lean.f_lo(), lean.k(), lean.n_h(), lean.n_b()));
        assert_eq!(full.index_column(), lean.index_column());
        assert_eq!(full.main_columns(), lean.main_columns());
        assert_eq!((full.cc.r, full.cc.n_h), (lean.cc.r, lean.cc.n_h));
        let sim = lean.into_sim_lean();
        let mut want = full.wit.cols.clone();
        want.w = Vec::new();
        assert_eq!(sim.cols, want);
    }
}

// ---------------------------------------------------------------------------
// R-SC3: every host buffer derived from `mlp.h` reads back as 0 after its drop.

use crate::fasr_next::harness::{b1_sim_is_set, clear_b1_sim, set_b1_sim};
use crate::wipe::readback;

/// Scrub read-backs made by `f` and its drops on this thread: (checked, dirty).
fn scrubs<R>(f: impl FnOnce() -> R) -> (u64, u64) {
    let (c0, d0) = readback();
    drop(f());
    let (c1, d1) = readback();
    (c1 - c0, d1 - d0)
}

/// The vectors a layer owns: 10 in `B1Cols`, 5 in `B1Wit`, `lo hi g1 g2` and
/// the `2k` limb columns of `CastCols`.
fn vecs_of(l: &B1Layer) -> u64 {
    (10 + 5 + 4 + l.cc.ell.len()) as u64
}

#[test]
fn the_baseline_layer_reads_back_zero_after_its_drop() {
    for i in cases() {
        let l = B1Layer::build(OCP, i.n_c, &i.w).unwrap();
        assert!(l.wit.cols.w.iter().any(|&x| x != 0) && l.wit.wi.iter().any(|&x| x != 0), "{}: planted", i.name);
        assert!(l.cc.ell.iter().flatten().any(|&x| x != 0) && l.wit.idx.iter().any(|&x| x != 0), "{}: planted", i.name);
        let n = vecs_of(&l);
        let (checked, dirty) = scrubs(move || l);
        assert!(checked >= n, "{}: {checked} read-backs for {n} vectors", i.name);
        assert_eq!(dirty, 0, "{}: a buffer of the layer read back nonzero", i.name);
    }
}

#[test]
fn the_lean_layer_and_its_sim_read_back_zero_after_their_drop() {
    for i in cases() {
        let lean = B1Layer::build_lean(OCP, i.n_c, &i.w).unwrap();
        let n = (10 + 5) as u64;
        assert!(lean.wit.cols.w.iter().any(|&x| x != 0), "{}: planted", i.name);
        let (checked, dirty) = scrubs(move || lean);
        assert!(checked >= n && dirty == 0, "{}: lean layer {checked} read-backs, {dirty} dirty", i.name);
        let lean = B1Layer::build_lean(OCP, i.n_c, &i.w).unwrap();
        // The sim keeps the committed columns. `into_sim_lean` itself scrubs
        // the dropped `w` (1), the 5 vectors of the rest of the witness and the
        // 10 of the emptied column set: 16 read-backs before the sim exists.
        let (c0, d0) = readback();
        let sim = lean.into_sim_lean();
        let (c1, d1) = readback();
        assert!(c1 - c0 >= 16 && d1 == d0, "{}: into_sim_lean {} read-backs, {} dirty", i.name, c1 - c0, d1 - d0);
        let (checked, dirty) = scrubs(move || sim);
        assert!(checked >= 14 && dirty == 0, "{}: sim drop {checked} read-backs, {dirty} dirty", i.name);
    }
}

#[test]
fn the_thread_witness_is_scrubbed_when_cleared_or_replaced() {
    let i = toy(7, 5);
    set_b1_sim(Some(B1Layer::build(OCP, i.n_c, &i.w).unwrap().sim()));
    assert!(b1_sim_is_set());
    let (checked, dirty) = scrubs(|| set_b1_sim(Some(B1Layer::build(OCP, i.n_c, &i.w).unwrap().sim())));
    assert!(checked > 0 && dirty == 0, "replace: {checked} read-backs, {dirty} dirty");
    let (checked, dirty) = scrubs(clear_b1_sim);
    assert!(checked > 0 && dirty == 0, "clear: {checked} read-backs, {dirty} dirty");
    assert!(!b1_sim_is_set());
}

#[test]
fn a_refused_cast_column_build_scrubs_the_columns_it_filled() {
    let i = toy(7, 5);
    let mut wit = build(OCP, i.n_c, &i.w).unwrap();
    // A `w` outside its fiber: the build refuses after it has filled the
    // columns of the earlier cells.
    let last = wit.wi.len() - 1;
    wit.wi[last] = 1i128 << 100;
    let (c0, d0) = readback();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cast_cols(OCP, &wit)));
    assert!(r.is_err(), "the planted cell must be refused");
    let (c1, d1) = readback();
    assert!(c1 > c0 && d1 == d0, "unwind: {} read-backs, {} dirty", c1 - c0, d1 - d0);
}

#[test]
#[should_panic(expected = "build_lean layer holds no cast columns")]
fn the_host_ds_refuses_a_lean_layer_by_name() {
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::field::ChallengeField;
    use crate::goldilocks::Goldilocks3 as Gl3;
    let i = toy(7, 5);
    let lean = B1Layer::build_lean(OCP, i.n_c, &i.w).unwrap();
    let mut ch = Blake3Chain::new(b"lean", 0, <Gl3 as ChallengeField>::FIELD_ID, &[0u8; 32]);
    let zeta = vec![<Gl3 as ark_ff::Zero>::zero(); lean.n_h()];
    let _ = lean.ds(&zeta, &mut ch);
}

#[test]
#[should_panic(expected = "build_lean layer holds no cast columns")]
fn the_host_sim_refuses_a_lean_layer_by_name() {
    let i = toy(7, 5);
    let _ = B1Layer::build_lean(OCP, i.n_c, &i.w).unwrap().sim();
}

/// 2^n_h cells, block `b` at frac `10 + b % 20` with its maximum at cell `b % 2^n_c`.
fn big_w(n_c: usize, n_b: usize) -> Vec<i128> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut w = Vec::with_capacity(1usize << (n_c + n_b));
    for b in 0..1usize << n_b {
        let f = 11 + (b % 20) as u32;
        for i in 0..1usize << n_c {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = ((s >> 33) % 897) as i128 - 448;
            w.push(if i == b % (1 << n_c) { 448i128 << f } else { m << f });
        }
    }
    w
}

/// Production size (`n_h = 25`, `n_c = 7`): seconds of the serial reference and of the
/// rayon staging, and their equality. `cargo test --release ... -- --ignored --nocapture`.
#[test]
#[ignore = "production size: about 12 GB and a minute; run by hand on a box"]
fn staging_seconds_at_n_h_25() {
    use std::time::Instant;
    let (n_c, n_b) = (7, 18);
    let w = big_w(n_c, n_b);
    let t = Instant::now();
    let a = build(OCP, n_c, &w).unwrap();
    let t_build = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let acc = cast_cols(OCP, &a);
    let t_cc = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let b = build_fast(OCP, n_c, &w, true).unwrap();
    let t_fast = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let bcc = cast_cols_par(OCP, &b);
    let t_ccp = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let lean = B1Layer::build_lean(OCP, n_c, &w).unwrap();
    let t_lean = t.elapsed().as_secs_f64();
    eprintln!(
        "[V4STAGE-UNIT] n_h 25 serial: build {t_build:.3} cast_cols {t_cc:.3} | rayon ({} threads): build_fast {t_fast:.3} cast_cols_par {t_ccp:.3} build_lean {t_lean:.3}",
        rayon::current_num_threads()
    );
    same_wit(&a, &b, true);
    assert!(acc == bcc, "cast columns differ at n_h = 25");
    assert_eq!(a.idx, lean.wit.idx);
    assert_eq!(a.cols.oh, lean.wit.cols.oh);
    let layer = B1Layer { wit: a, cc: acc };
    let t = Instant::now();
    let sim = layer.sim();
    eprintln!("[V4STAGE-UNIT] B1Sim clone (cols + cast cols) {:.3}", t.elapsed().as_secs_f64());
    // The scrubbing drops (R-SC3) at production size: the baseline layer, its
    // clone, the rayon witness with its cast columns, and the lean layer.
    let drop_s = |what: &str, f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        eprintln!("[V4STAGE-UNIT] scrubbing drop of {what} {:.3}", t.elapsed().as_secs_f64());
    };
    let mut sim = Some(sim);
    let mut layer = Some(layer);
    let (mut b, mut bcc, mut lean) = (Some(b), Some(bcc), Some(lean));
    drop_s("the B1Sim clone (cols + cast cols)", &mut || drop(sim.take()));
    drop_s("the baseline B1Layer (wit + cast cols)", &mut || drop(layer.take()));
    drop_s("the build_fast witness and cast_cols_par", &mut || {
        drop(b.take());
        drop(bcc.take());
    });
    drop_s("the lean B1Layer", &mut || drop(lean.take()));
    // The scrub alone: 1 GiB of resident words freed plainly and through the wipe.
    let mk = || (0..4).map(|k| vec![k as u64 + 1; 1 << 25]).collect::<Vec<_>>();
    let mut plain = Some(mk());
    let mut wiped: Option<Vec<crate::wipe::SecretVec<u64>>> =
        Some(mk().into_iter().map(crate::wipe::SecretVec::new).collect());
    drop_s("1 GiB, plain free", &mut || drop(plain.take()));
    drop_s("1 GiB, scrubbed free", &mut || drop(wiped.take()));
}
