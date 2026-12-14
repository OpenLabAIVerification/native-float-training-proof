//! S-6: the in-place fold with no copy-back (`ak3::fold_inplace`), both loops,
//! against the generic CPU sum-check prover of `zkml_reduction::fasr_next::
//! harness` (another author). A thread-local threshold (`ak3::fold_test::MIN`)
//! makes small tables fold in place; a thread-local count shows the branch ran.
//! Built in both feature sets: the build of record is `field_k3`, where an
//! uninit block is not zero-filled, so a read of an unwritten word shows.

use crate::gpu1to1::ak3::{DevErr, E3, Eng, Sc, ScrubBuf, fold_inplace, fold_test, scrub_test, tx};
use crate::gpu1to1::ak3_layer::{Poly, dev_rounds, of_c};
use zkml_reduction::fasr_next::field::gl3::Gl3;
use zkml_reduction::fasr_next::field::{B, ChallengeField, P};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, absorb_ext};
use zkml_reduction::fasr_next::harness as hz;
use zkml_reduction::fasr_next::tags::*;

type C3 = Gl3;

/// Restores the thread-local hooks, also when a case panics.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        fold_test::MIN.with(|c| c.set(None));
        fold_test::COUNT.with(|c| c.set((0, 0)));
        tx::hooks::MODE.with(|c| c.set(None));
        tx::hooks::FLIP.with(|c| c.set(None));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Rand,
    Zero,
    Max,
}

fn pt(seed: u64, i: u64) -> C3 {
    let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i.wrapping_mul(0xD1B5_4A32_D192_ED03));
    let c: Vec<B> = (0..3u32).map(|k| B::from(a.rotate_left(17 * k) % P)).collect();
    C3::from_coords(&c).unwrap()
}

fn table(kind: Kind, seed: u64, len: usize) -> Vec<C3> {
    (0..len as u64)
        .map(|i| match kind {
            Kind::Rand => pt(seed, i),
            Kind::Zero => C3::from_coords(&[B::from(0u64), B::from(0u64), B::from(0u64)]).unwrap(),
            Kind::Max => C3::from_coords(&[B::from(P - 1), B::from(P - 1), B::from(P - 1)]).unwrap(),
        })
        .collect()
}

/// `sum_k c_k v_k v_{k+1} .. v_{k+d-1}` (indices mod `ntab`): every table is read.
fn prog(d: usize, ntab: usize) -> Poly<C3> {
    let v = |i: usize| Poly::<C3>::v(i % ntab);
    let mut acc: Option<Poly<C3>> = None;
    for k in 0..ntab {
        let mut m = v(k);
        for j in 1..d {
            m = m.mul(&v(k + j));
        }
        let t = m.mul(&Poly::<C3>::k(pt(7, k as u64 + 1)));
        acc = Some(match acc {
            None => t,
            Some(a) => a.add(&t),
        });
    }
    acc.expect("ntab >= 1")
}

fn eval<C: ChallengeField>(p: &Poly<C>, v: &[C]) -> C {
    p.0.iter().fold(C::zero(), |a, (m, c)| a + m.iter().fold(*c, |x, &i| x * v[i as usize]))
}

/// A chain after some events, so `idx != 0` and the digest is not an init.
fn chain() -> Blake3Chain {
    let mut c = Blake3Chain::new(b"ak3-fold-test", 0, C3::FIELD_ID, &[5u8; 32]);
    c.absorb(GLOBAL_STATEMENT, b"statement bytes of the fold test");
    let _ = c.squeeze_coords(SC_CH, 3);
    absorb_ext(&mut c, SC_ROUND, &[pt(1, 1), pt(1, 2)]);
    let _ = c.squeeze_coords(SC_CH, 3);
    c
}

fn make_sc(eng: &Eng, tabs: &[Vec<C3>]) -> Sc {
    let mut sc = Sc::new(eng, tabs.len(), tabs[0].len()).unwrap();
    for (k, t) in tabs.iter().enumerate() {
        let v: Vec<E3> = t.iter().map(|&c| of_c(c)).collect();
        let tb = eng.upload_tab(&v).unwrap();
        sc.set(eng, k, &tb).unwrap();
    }
    sc
}

/// The threshold in bytes that makes exactly the first `m` of `log` folds
/// in place (`24 ntab h >= min`, h = 2^(log - 1 - round)), and the counts
/// (first, later) that follow.
fn plan(ntab: usize, log: usize, m: usize) -> (Option<usize>, (u64, u64)) {
    let min = if m == 0 { None } else { Some(24 * ntab * (1usize << (log - m))) };
    (min, (u64::from(m > 0), m.saturating_sub(1) as u64))
}

/// One case on one loop: the device result equals the CPU prover (rounds,
/// point, finals, chain digest) and the fold counts equal the plan.
fn run_case(eng: &Eng, mode: u8, kind: Kind, ntab: usize, log: usize, d: usize, m: usize) -> (u64, u64) {
    let _g = Reset;
    let tabs: Vec<Vec<C3>> = (0..ntab).map(|k| table(kind, 90 + k as u64 + 7 * log as u64, 1 << log)).collect();
    let p = prog(d, ntab);
    let mut cr = chain();
    let want = hz::prove_rounds(tabs.clone(), d, &|v: &[C3]| eval(&p, v), &mut cr);
    let (min, cnt) = plan(ntab, log, m);
    let sc = make_sc(eng, &tabs);
    tx::hooks::MODE.with(|c| c.set(Some(mode)));
    fold_test::MIN.with(|c| c.set(min));
    fold_test::COUNT.with(|c| c.set((0, 0)));
    let mut cd = chain();
    let got = dev_rounds(eng, sc, &p, d, &mut cd);
    let seen = fold_test::COUNT.with(|c| c.get());
    let what = format!("mode {mode} ntab {ntab} log {log} d {d} m {m}");
    let got = got.unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(seen, cnt, "{what}: in-place fold counts (first, later)");
    assert!(got.0 == want.0, "{what}: round polynomials differ");
    assert!(got.1 == want.1, "{what}: point differs");
    assert!(got.2 == want.2, "{what}: finals differ");
    assert_eq!(cr.digest(), cd.digest(), "{what}: chain digest");
    seen
}

/// Both loops against the CPU prover: tables 1 to 17, 3 to 9 variables, degrees
/// 2 to 4, and 0, 1, 2, 3, 4 and all folds in place (a later fold goes to the
/// other half of the buffer, so the table base alternates; the odd and even
/// counts leave the in-place range, or the sum-check, at either half).
#[test]
fn ak3_fold_in_place_equals_the_cpu_prover() {
    let eng = Eng::new().expect("engine");
    let (mut cases, mut firsts, mut laters) = (0u64, 0u64, 0u64);
    let mut odd = [0u64; 2];
    let mut ends_at_half = [0u64; 2];
    for mode in [0u8, 1] {
        for (ntab, log) in [(1usize, 3usize), (2, 4), (3, 5), (4, 6), (5, 5), (10, 4), (17, 3), (3, 9), (10, 7)] {
            for d in [2usize, 3, 4] {
                if ntab >= 10 && d == 4 && log > 4 {
                    continue;
                }
                for m in [0, 1, 2, 3, 4, log] {
                    if m > log {
                        continue;
                    }
                    let (f, l) = run_case(&eng, mode, Kind::Rand, ntab, log, d, m);
                    cases += 1;
                    firsts += f;
                    laters += l;
                    if l % 2 == 1 {
                        odd[mode as usize] += 1;
                        if m == log {
                            ends_at_half[mode as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(firsts > 0 && laters > 0, "the in-place branches ran: first {firsts} later {laters}");
    assert!(odd[0] > 0 && odd[1] > 0, "a case on each loop leaves the in-place range at the other half: {odd:?}");
    assert!(ends_at_half[0] > 0 && ends_at_half[1] > 0, "a case on each loop reads its finals at the other half: {ends_at_half:?}");
    println!("AK3_FOLD_PASS cases={cases} first={firsts} later={laters} odd_later={odd:?} finals_at_half={ends_at_half:?}");
}

/// Tables of all 0 and all p - 1, on both loops, with 2 and more in-place folds.
#[test]
fn ak3_fold_in_place_edge_tables() {
    let eng = Eng::new().expect("engine");
    let mut cases = 0u64;
    for mode in [0u8, 1] {
        for kind in [Kind::Zero, Kind::Max] {
            for (ntab, log) in [(3usize, 6usize), (5, 5)] {
                for m in [2, 3, log] {
                    let _ = run_case(&eng, mode, kind, ntab, log, 3, m);
                    cases += 1;
                }
            }
        }
    }
    println!("AK3_FOLD_EDGE_PASS cases={cases}");
}

/// With the default threshold a small sum-check folds nowhere in place
/// (the control that the hook, not the shape, moves the branch).
#[test]
fn ak3_fold_default_threshold_folds_nowhere_in_place() {
    let eng = Eng::new().expect("engine");
    for mode in [0u8, 1] {
        let seen = run_case(&eng, mode, Kind::Rand, 3, 8, 3, 0);
        assert_eq!(seen, (0, 0), "mode {mode}: no in-place fold under the default threshold");
    }
}

/// Every block of an in-place run is zero when it is freed (the stale half of
/// the table buffer and the scratch included), the scrub-off control shows
/// nonzero blocks, and an abort inside the in-place loop frees nothing nonzero.
#[test]
fn ak3_fold_in_place_scrubs_every_block() {
    for (what, flip) in [("clean", None), ("abort", Some(3usize))] {
        for skip in [false, true] {
            // A fresh engine each time: a skipped scrub must not reach a later pool.
            let eng = Eng::new().expect("engine");
            let _g = Reset;
            let (ntab, log, d) = (3usize, 8usize, 3usize);
            let tabs: Vec<Vec<C3>> = (0..ntab).map(|k| table(Kind::Rand, 11 + k as u64, 1 << log)).collect();
            let p = prog(d, ntab);
            let sc = make_sc(&eng, &tabs);
            tx::hooks::MODE.with(|c| c.set(Some(1)));
            tx::hooks::FLIP.with(|c| c.set(flip));
            fold_test::MIN.with(|c| c.set(plan(ntab, log, log).0));
            fold_test::COUNT.with(|c| c.set((0, 0)));
            scrub_test::start(skip);
            let mut ch = chain();
            let r = dev_rounds(&eng, sc, &p, d, &mut ch);
            eng.flush_scrubs();
            let (blocks, _bytes, nz) = scrub_test::stop();
            let seen = fold_test::COUNT.with(|c| c.get());
            assert!(seen.0 == 1 && seen.1 > 0, "{what}: the in-place loop ran: {seen:?}");
            match flip {
                None => assert!(r.is_ok(), "{what}: clean run: {:?}", r.err()),
                Some(_) => {
                    let e = r.expect_err("a flipped challenge is refused");
                    assert!(e.contains(tx::FS_DEVICE_MISMATCH), "{what}: named refusal: {e}");
                }
            }
            assert!(blocks > 0, "{what}: the probe saw the freed blocks");
            if skip {
                assert!(nz > 0, "{what}: canary: with the scrub off the probe must see data");
            } else {
                assert_eq!(nz, 0, "{what}: a block was freed non-zero");
            }
            println!("AK3_FOLD_SCRUB {what} skip {skip}: blocks {blocks} nonzero {nz} folds {seen:?}");
        }
    }
}

/// The refusals of `fold_inplace` are by name and run before any launch; the
/// same calls with consistent arguments run (the controls).
#[test]
fn ak3_fold_in_place_refuses_a_bad_buffer_by_name() {
    let eng = Eng::new().expect("engine");
    let mut sc = Sc::new(&eng, 4, 16).unwrap();
    let cap = sc.buf.len() / 3;
    assert_eq!(cap, 64, "the buffer holds exactly ntab x len entries");
    let base = sc.buf.ptr_mut();
    let calls = std::cell::Cell::new(0u32);
    // A fold that writes its target (zeros), so no later launch reads an unwritten word.
    let h = std::cell::Cell::new(8usize);
    let mut f = |_: *const u64, n: usize, dst: *mut u64| {
        calls.set(calls.get() + 1);
        eng.lincomb_into(&[], n * h.get(), dst)
    };
    let refused = |r: Result<usize, DevErr>, what: &str, want: &str| match r {
        Err(DevErr::Shape(t)) => assert!(t.contains(want), "{what}: refusal text {t:?}"),
        other => panic!("{what}: expected a Shape refusal, got {other:?}"),
    };
    let mut tmp: Option<ScrubBuf> = None;
    // A first fold of a buffer that is not full, or not at entry 0.
    let mut mid = 0usize;
    refused(fold_inplace(&eng, base, 2 * cap, 4, 16, 0, &mut mid, &mut tmp, &mut f), "oversized buffer", "not full");
    refused(fold_inplace(&eng, base, cap, 4, 16, 5, &mut mid, &mut tmp, &mut f), "first fold off entry 0", "not full");
    refused(fold_inplace(&eng, base, cap, 4, 8, 0, &mut mid, &mut tmp, &mut f), "tables shorter than the buffer", "not full");
    // A later fold whose tables are not inside one half.
    let mut mid = 32usize;
    refused(fold_inplace(&eng, base, cap, 4, 8, 3, &mut mid, &mut tmp, &mut f), "offset that is no half", "outside a half");
    refused(fold_inplace(&eng, base, cap, 4, 16, 0, &mut mid, &mut tmp, &mut f), "tables longer than a half", "outside a half");
    refused(fold_inplace(&eng, base, 40, 4, 8, 0, &mut mid, &mut tmp, &mut f), "buffer under 2 halves", "outside a half");
    // Shapes with nothing to fold.
    let mut mid = 0usize;
    refused(fold_inplace(&eng, base, cap, 4, 1, 0, &mut mid, &mut tmp, &mut f), "1 entry per table", "in-place shape");
    refused(fold_inplace(&eng, base, cap, 0, 16, 0, &mut mid, &mut tmp, &mut f), "no table", "in-place shape");
    refused(fold_inplace(&eng, std::ptr::null_mut(), cap, 4, 16, 0, &mut mid, &mut tmp, &mut f), "null base", "in-place shape");
    assert_eq!(calls.get(), 0, "a refusal launches nothing");
    assert_eq!(mid, 0, "a refusal leaves the state");
    // Controls: the first fold of the full buffer (table 0, then the groups), then a later fold.
    let off = fold_inplace(&eng, base, cap, 4, 16, 0, &mut mid, &mut tmp, &mut f).unwrap();
    let groups = crate::gpu1to1::model::fold_plan::fold_waves(4).len() as u32;
    assert_eq!((off, mid, calls.get()), (0, 32, 1 + groups), "first fold: table 0 and {groups} groups");
    h.set(4);
    let off = fold_inplace(&eng, base, cap, 4, 8, off, &mut mid, &mut tmp, &mut f).unwrap();
    assert_eq!((off, mid, calls.get()), (32, 32, 2 + groups), "later fold: 1 launch into the other half");
    h.set(2);
    let off = fold_inplace(&eng, base, cap, 4, 4, off, &mut mid, &mut tmp, &mut f).unwrap();
    assert_eq!((off, mid, calls.get()), (0, 32, 3 + groups), "next fold back to the first half");
    println!("AK3_FOLD_REFUSALS_PASS refusals=9 launches={}", calls.get());
}

/// T-SC1 of the in-place loops: the engine launch list (ids, grids, blocks) is
/// the same for 3 data sets of 1 public shape (2 random sets and all zero), on
/// the host loop and on the device loop (which launches no k_fold: its fold is
/// k_fold_dev, outside this log). Control: a longer table gives another list.
/// The log is process-wide: run the suite with 1 test thread (the lane form).
#[test]
fn ak3_fold_launch_list_does_not_depend_on_the_data() {
    // The engine launch log is process-wide: hold the write side of the test lock (A1 row 18).
    let _hooks = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    let list = |mode: u8, kind: Kind, seed: u64, log: usize| -> Vec<[u32; 4]> {
        let eng = Eng::new().expect("engine");
        let _g = Reset;
        let (ntab, d) = (5usize, 3usize);
        let tabs: Vec<Vec<C3>> = (0..ntab).map(|k| table(kind, seed + k as u64, 1 << log)).collect();
        let p = prog(d, ntab);
        let sc = make_sc(&eng, &tabs);
        tx::hooks::MODE.with(|c| c.set(Some(mode)));
        fold_test::MIN.with(|c| c.set(plan(ntab, log, log).0));
        let mut ch = chain();
        crate::gpu1to1::ak3::launch_log_start();
        let r = dev_rounds(&eng, sc, &p, d, &mut ch);
        let l = crate::gpu1to1::ak3::launch_log_take();
        r.expect("rounds");
        l
    };
    let name = |id: u32| crate::gpu1to1::ak3::LOG_NAMES.iter().find(|x| x.0 == id).map_or("?", |x| x.1);
    let mut checked = 0usize;
    for mode in [0u8, 1] {
        let a = list(mode, Kind::Rand, 31, 6);
        let b = list(mode, Kind::Rand, 77, 6);
        let z = list(mode, Kind::Zero, 0, 6);
        assert!(!a.is_empty(), "mode {mode}: the log saw launches");
        let copies = a.iter().filter(|e| name(e[0]) == "k_lincomb").count();
        assert!(copies > 0, "mode {mode}: the first in-place fold copies table 0 (k_lincomb)");
        if mode == 0 {
            assert!(a.iter().any(|e| name(e[0]) == "k_fold"), "mode 0: k_fold launches are logged");
        }
        assert_eq!(a, b, "mode {mode}: launch list differs between 2 random data sets");
        assert_eq!(a, z, "mode {mode}: launch list differs for all-zero tables");
        assert_ne!(a, list(mode, Kind::Rand, 31, 7), "mode {mode}: control: a longer table must change the list");
        checked += 1;
        println!("AK3_FOLD_TSC1 mode {mode}: {} launches, {copies} copies, equal over 3 data sets", a.len());
    }
    assert_eq!(checked, 2);
}

/// Fused k_fold_sc_round + factored ScPlan matches the generic CPU prover on
/// the exact exp degree-4 polynomial (with and without unused tables), mixed
/// degrees 0..4, unit coefficients, edge tables (0 and P - 1), and both
/// out-of-place and in-place fold schedules; logs k_fold_sc_round under T-SC1.
#[test]
fn ak3_fold_sc_round_plan_matches_cpu_and_refuses_bad_shapes() {
    let _hooks = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    let eng = Eng::new().expect("engine");
    let _g = Reset;

    let v = |i: usize| Poly::<C3>::v(i);
    let c = |k: u64| Poly::<C3>::k(pt(501, k));
    let one = Poly::<C3>::k(C3::from_coords(&[B::from(1u64), B::from(0u64), B::from(0u64)]).unwrap());

    // Exact exp degree-4 monomial topology (10 active tables + 2 unused tables when ntab=12).
    let p_exp = v(0).mul(&v(2)).mul(&v(3)).mul(&v(4)).mul(&c(1))
        .add(&v(1).mul(&v(2)).mul(&v(3)).mul(&v(4)).mul(&c(2)))
        .add(&v(1).mul(&v(5)).mul(&c(3)))
        .add(&v(5).mul(&v(5)).mul(&v(6)).mul(&c(4)))
        .add(&v(5).mul(&v(6)).mul(&c(5)))
        .add(&v(5).mul(&v(6)).mul(&v(7)).mul(&c(6)))
        .add(&v(5).mul(&v(6)).mul(&v(8)).mul(&c(7)))
        .add(&v(5).mul(&v(6)).mul(&v(9)).mul(&c(8)));

    // Mixed degrees 0, 1, 2, 3 with unit and non-unit coefficients.
    let p_mix = c(10)
        .add(&v(0).mul(&one))
        .add(&v(1).mul(&c(11)))
        .add(&v(0).mul(&v(2)).mul(&one))
        .add(&v(0).mul(&v(3)).mul(&c(12)))
        .add(&v(2).mul(&v(3)).mul(&v(4)).mul(&one))
        .add(&v(2).mul(&v(3)).mul(&v(5)).mul(&c(13)));

    // Degrees 2, 1, 0 to cover every k_sc_plan<0..4, false/true> template instance.
    let p_d2 = v(0).mul(&v(1)).mul(&c(14)).add(&v(2).mul(&one)).add(&c(15));
    let p_d1 = v(0).mul(&c(16)).add(&v(1).mul(&one));
    let p_d0 = c(17);

    let mut cases = 0u64;
    let mut fused_seen = 0usize;
    for (label, p, ntab, log, d) in [
        ("exp10_l6", &p_exp, 10usize, 6usize, 4usize),
        ("exp12_unused_l5", &p_exp, 12, 5, 4),
        ("mix_d4_l6", &p_mix, 8, 6, 4),
        ("mix_d3_l5", &p_mix, 6, 5, 3),
        ("mix_d2_l5", &p_d2, 4, 5, 2),
        ("mix_d1_l5", &p_d1, 2, 5, 1),
        ("mix_d0_l5", &p_d0, 2, 5, 0),
    ] {
        for kind in [Kind::Rand, Kind::Zero, Kind::Max] {
            for m in [0usize, 2, log] {
                let tabs: Vec<Vec<C3>> = (0..ntab).map(|k| table(kind, 300 + k as u64 + 13 * log as u64, 1 << log)).collect();
                let mut cr = chain();
                let want = hz::prove_rounds(tabs.clone(), d, &|vv: &[C3]| eval(p, vv), &mut cr);
                let (min, cnt) = plan(ntab, log, m);
                let sc = make_sc(&eng, &tabs);
                tx::hooks::MODE.with(|x| x.set(Some(0)));
                fold_test::MIN.with(|x| x.set(min));
                fold_test::COUNT.with(|x| x.set((0, 0)));
                let mut cd = chain();
                crate::gpu1to1::ak3::launch_log_start();
                let got = dev_rounds(&eng, sc, p, d, &mut cd).unwrap_or_else(|e| panic!("{label} m={m}: {e}"));
                let log_ev = crate::gpu1to1::ak3::launch_log_take();
                let seen = fold_test::COUNT.with(|x| x.get());
                assert_eq!(seen, cnt, "{label} m={m}: fold count");
                assert!(got.0 == want.0, "{label} m={m}: round polys");
                assert!(got.1 == want.1, "{label} m={m}: point");
                assert!(got.2 == want.2, "{label} m={m}: finals (including unused tables)");
                assert_eq!(cr.digest(), cd.digest(), "{label} m={m}: chain digest");
                let nf = log_ev.iter().filter(|e| e[0] == 17).count();
                assert!(nf > 0, "{label} m={m}: expected fused k_fold_sc_round launches");
                fused_seen += nf;
                cases += 1;
            }
        }
    }

    // Named shape refusals on round_host and fold_and_round.
    let mut sc2 = Sc::new(&eng, 2, 2).unwrap();
    let ph = p_mix.encode().unwrap();
    let pd = eng.upload(&ph).unwrap();
    let r = of_c(pt(9, 1));
    assert!(matches!(sc2.fold_and_round(&eng, r, &pd, &ph, p_mix.0.len(), 3), Err(DevErr::Shape(_))));
    assert!(matches!(sc2.round_host(&eng, &pd, &ph[..1], p_mix.0.len(), 3), Err(DevErr::Shape(_))));
    assert!(matches!(sc2.round_host(&eng, &pd, &ph, p_mix.0.len(), 5), Err(DevErr::Shape(_))));
    println!("AK3_FUSE_PLAN_PASS cases={cases} fused_launches={fused_seen}");
}

/// Fused Ozaki resident decompose/recombine on unpadded & padded vec4 (n % 4 == 0)
/// and scalar (n % 4 != 0) shapes, on-grid & off-grid, fixed & variable modes,
/// compact planes, and -77 fixed refusal on BOTH operand A and operand B.
/// Under ZKML_OZAKI_CHUNK=1, exercises accumulate=1 on both vec4 and scalar paths.
#[test]
fn ak3_ozaki_resident_chunked_vec4_scalar_padded_and_fixed_refusal() {
    use crate::gpu_ntt::{GpuMatrix, ozaki_gemm_recombine_resident_dev, ozaki_operand_planes_dev};
    use crate::ozaki_grad::{FixedLimbsOverride, resident_dev_gemm_model};

    let same = |got: &[u64], want: &[B]| {
        got.len() == want.len() && got.iter().zip(want).all(|(&g, w)| B::from(g) == *w)
    };
    let mut checked = 0usize;
    for &(label, m, k, n, sa, sb) in &[
        ("unpad_vec4_on", 32usize, 32usize, 32usize, Some(9u32), Some(9u32)),
        ("pad_vec4_on", 19, 21, 20, Some(9), Some(9)),
        ("pad_scalar_on", 19, 21, 19, Some(9), Some(9)),
        ("unpad_vec4_off", 16, 16, 16, None, None),
        ("pad_scalar_off", 19, 17, 19, None, None),
    ] {
        let a: Vec<u64> = (0..m * k)
            .map(|i| if sa.is_some() { (i * 13 + 7) as u64 % 300 } else { ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) + 1) % P })
            .collect();
        let b: Vec<u64> = (0..k * n)
            .map(|i| if sb.is_some() { (i * 17 + 11) as u64 % 250 } else { ((i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) + 3) % P })
            .collect();
        let want = resident_dev_gemm_model::<B>(&a, sa, &b, sb, m, k, n);
        let ga = GpuMatrix::register(&a).expect("upload a");
        let gb = GpuMatrix::register(&b).expect("upload b");
        for fixed in [true, false] {
            let _o = FixedLimbsOverride::set(fixed);
            let got = ozaki_gemm_recombine_resident_dev(&ga, &gb, sa, sb, m, k, n)
                .unwrap_or_else(|| panic!("{label} fixed={fixed}: device returned None"))
                .download_u64()
                .expect("download");
            assert!(same(&got, &want), "{label} fixed={fixed}: mismatch vs resident_dev_gemm_model");
            checked += 1;
        }
    }

    // Compact planes path (exercises residue_kernel + limb_split_compact_kernel).
    {
        let _prof = zkml_reduction::privacy_profile::ProfileOverride::on(zkml_verifier::profile::Profile::Open);
        let v: Vec<u64> = (0..128u64).map(|i| (i * 29 + 5) % 400).collect();
        let g = GpuMatrix::register(&v).expect("upload compact");
        let pl = ozaki_operand_planes_dev(&g, Some(9)).expect("compact planes");
        assert!(pl.limbs() >= 2, "compact planes limbs");
    }

    // Fixed-mode -77 refusal on BOTH operand A and operand B (unpadded and padded).
    for &(label, m, k, n) in &[("unpad", 16usize, 16usize, 16usize), ("pad", 19, 21, 19)] {
        let small_a: Vec<u64> = (0..m * k).map(|i| (i % 200) as u64).collect();
        let small_b: Vec<u64> = (0..k * n).map(|i| (i % 200) as u64).collect();
        let mut big_a = small_a.clone();
        big_a[5] = 1u64 << 40;
        let mut big_b = small_b.clone();
        big_b[7] = 1u64 << 40;
        let ga_s = GpuMatrix::register(&small_a).expect("ga_s");
        let gb_s = GpuMatrix::register(&small_b).expect("gb_s");
        let ga_b = GpuMatrix::register(&big_a).expect("ga_b");
        let gb_b = GpuMatrix::register(&big_b).expect("gb_b");
        for (which, ga, gb) in [("opA", &ga_b, &gb_s), ("opB", &ga_s, &gb_b)] {
            let _o = FixedLimbsOverride::set(true);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ozaki_gemm_recombine_resident_dev(ga, gb, Some(9), Some(9), m, k, n)
            }));
            let err = match res {
                Err(e) => e,
                Ok(_) => panic!("{label}/{which}: over-range fixed operand must refuse"),
            };
            let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
            assert!(msg.contains("[OZAKI-FIXED] refused"), "{label}/{which}: expected named refusal, got {msg:?}");
        }
    }
    println!("AK3_OZAKI_FUSED_PASS cases={checked} refusals=4");
}
