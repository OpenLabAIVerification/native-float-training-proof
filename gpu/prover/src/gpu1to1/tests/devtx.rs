//! GPU-TX2: the device transcript round loop against the host loop. The host
//! chain is the reference: results, digest and `(s, idx)` must be equal with
//! the flag on and off, on every chain type, and a planted device fault must
//! end in the named refusal with every buffer scrubbed.

use ark_ff::One;
use crate::gpu1to1::ak3::{E3, Eng, Sc, scrub_test, tx};
use crate::gpu1to1::ak3_layer::*;
use zkml_reduction::fasr_next::field::gl3::Gl3;
use zkml_reduction::fasr_next::field::{B, ChallengeField, P};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, RecordingChain, Tag, absorb_ext};
use zkml_reduction::fasr_next::field::B as Bf;
use zkml_reduction::fasr_next::order::{OrderGuard, OrderRules};
use zkml_reduction::fasr_next::tags::*;
use zkml_reduction::skel::full::SharedChain;

type C3 = Gl3;

// The fallback counter is process-wide: 1 counting test at a time.
static COUNT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn count_lock() -> std::sync::MutexGuard<'static, ()> {
    COUNT_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn pt(seed: u64, i: u64) -> C3 {
    let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i.wrapping_mul(0xD1B5_4A32_D192_ED03));
    let c: Vec<B> = (0..3u32).map(|k| B::from(a.rotate_left(17 * k) % P)).collect();
    C3::from_coords(&c).unwrap()
}

/// `ntab` tables of `2^log` entries from `seed`.
fn make_sc(eng: &Eng, ntab: usize, log: usize, seed: u64) -> Sc {
    let mut sc = Sc::new(eng, ntab, 1 << log).unwrap();
    for k in 0..ntab {
        let v: Vec<E3> = (0..1u64 << log).map(|i| of_c(pt(seed + k as u64, i))).collect();
        let t = eng.upload_tab(&v).unwrap();
        sc.set(eng, k, &t).unwrap();
    }
    sc
}

/// A program of degree `d` in the first variable.
fn prog(d: usize) -> Poly<C3> {
    let v = |i: usize| Poly::<C3>::v(i);
    match d {
        2 => v(0).mul(&v(1)).add(&v(2)),
        3 => v(0).mul(&v(1)).mul(&v(2)).add(&v(1).mul(&v(1))).add(&v(2)),
        _ => v(0).mul(&v(1)).mul(&v(2)).mul(&v(0)).add(&v(1)),
    }
}

/// A chain after some events, so `idx != 0` and the digest is not an init.
fn chain() -> Blake3Chain {
    let mut c = Blake3Chain::new(b"gputx2-test", 0, C3::FIELD_ID, &[3u8; 32]);
    c.absorb(GLOBAL_STATEMENT, b"statement bytes of the test");
    let _ = c.squeeze_coords(SC_CH, 3);
    absorb_ext(&mut c, SC_ROUND, &[pt(1, 1), pt(1, 2)]);
    let _ = c.squeeze_coords(SC_CH, 3);
    c
}

type Out = (Vec<Vec<C3>>, Vec<C3>, Vec<C3>);

fn run<F: FsChain>(eng: &Eng, mode: u8, ntab: usize, log: usize, d: usize, ch: &mut F) -> Result<Out, String> {
    tx::hooks::MODE.with(|c| c.set(Some(mode)));
    let sc = make_sc(eng, ntab, log, 40 + log as u64);
    let r = dev_rounds(eng, sc, &prog(d), d, ch);
    tx::hooks::MODE.with(|c| c.set(None));
    r
}

fn eq_out(a: &Out, b: &Out, what: &str) {
    assert!(a.0 == b.0 && a.1 == b.1 && a.2 == b.2, "{what}: rounds, point or finals differ");
}

/// The device loop equals the host loop: results, digest and `(s, idx)`, for
/// d = 2, 3, 4, loops of 1, 2, 10, 20 and 25 rounds (the last two take the
/// in-place fold), a chain with `idx != 0`, and 2 loops back to back (M3, M5).
#[test]
fn devtx_loop_equals_the_host_loop() {
    let _c = count_lock();
    let eng = Eng::new().expect("engine");
    let c_start = tx::counts();
    let cases = [(2, 3, 1), (3, 3, 2), (4, 4, 10), (3, 3, 20), (2, 3, 25)];
    let small = std::env::var_os("GPUTX2_DEVTX_SMALL").is_some(); // sanitizer runs
    for (d, ntab, log) in cases {
        if small && log > 10 {
            continue;
        }
        let mut c0 = chain();
        let want = run(&eng, 0, ntab, log, d, &mut c0).unwrap();
        for mode in [1u8, 2] {
            if mode == 2 && log > 10 {
                continue;
            }
            let mut c1 = chain();
            let got = run(&eng, mode, ntab, log, d, &mut c1).unwrap();
            eq_out(&want, &got, &format!("d {d} ntab {ntab} log {log} mode {mode}"));
            assert_eq!(c0.digest(), c1.digest(), "chain digest after the loop");
            assert_eq!(c0.tx_state(), c1.tx_state(), "chain (s, idx) after the loop");
            // The next squeeze on both chains agrees (the state is really the same).
            assert_eq!(c0.clone().squeeze_coords(SC_CH, 3), c1.clone().squeeze_coords(SC_CH, 3));
        }
        println!("DEVTX_EQUAL d {d} ntab {ntab} log {log}");
    }
    // 2 loops back to back on one chain.
    let (mut a, mut b) = (chain(), chain());
    for (d, ntab, log) in [(3, 3, 6), (4, 4, 7)] {
        let w = run(&eng, 0, ntab, log, d, &mut a).unwrap();
        let g = run(&eng, 1, ntab, log, d, &mut b).unwrap();
        eq_out(&w, &g, "back to back");
    }
    assert_eq!(a.tx_state(), b.tx_state());
    let (l, r, f, _) = tx::counts();
    let (dl, dr, df) = (l - c_start.0, r - c_start.1, f - c_start.2);
    assert!(dl > 0 && dr > 0 && df == 0, "path taken: loops {dl} rounds {dr} fallback {df}");
}

/// The production chain types give the device state: SharedChain, and an
/// OrderGuard over it (M1); a chain with none is refused by name (F1).
#[test]
fn devtx_chain_types() {
    let _c = count_lock();
    let eng = Eng::new().expect("engine");
    let mut c0 = chain();
    let want = run(&eng, 0, 3, 8, 3, &mut c0).unwrap();
    let mut sh = SharedChain::new(chain());
    let g = run(&eng, 1, 3, 8, 3, &mut sh).unwrap();
    eq_out(&want, &g, "SharedChain");
    assert_eq!(sh.digest(), c0.digest());
    let mut sh = SharedChain::new(chain());
    {
        let mut guard = OrderGuard::new(&mut sh, OrderRules::default());
        let g = run(&eng, 1, 3, 8, 3, &mut guard).unwrap();
        eq_out(&want, &g, "OrderGuard<SharedChain>");
    }
    assert_eq!(sh.digest(), c0.digest());
    // A RecordingChain over a Blake3Chain gives the state and logs the replayed events.
    let mut rec = RecordingChain::new(chain());
    let mut c1 = chain();
    let g = run(&eng, 1, 3, 8, 3, &mut rec).unwrap();
    eq_out(&want, &g, "RecordingChain");
    assert_eq!(rec.digest(), c0.digest());
    assert_eq!(rec.events.len(), 16, "8 rounds: one absorb and one squeeze each");
    let _ = run(&eng, 0, 3, 8, 3, &mut c1).unwrap();
    // A chain with no device state is refused by name and counted, and absorbs nothing.
    struct NoState(Blake3Chain, usize);
    impl FsChain for NoState {
        fn absorb(&mut self, t: Tag, p: &[u8]) {
            self.1 += 1;
            self.0.absorb(t, p)
        }
        fn squeeze_coords(&mut self, t: Tag, k: u32) -> Vec<Bf> {
            self.1 += 1;
            self.0.squeeze_coords(t, k)
        }
        fn index(&mut self, t: Tag, n: u64) -> u64 {
            self.0.index(t, n)
        }
        fn digest(&self) -> [u8; 32] {
            self.0.digest()
        }
    }
    let before = tx::counts().2;
    let mut ns = NoState(chain(), 0);
    let e = run(&eng, 1, 3, 8, 3, &mut ns).unwrap_err();
    assert!(e.contains(tx::NO_STATE), "named refusal: {e}");
    assert_eq!(tx::counts().2, before + 1, "the refusal is counted");
    assert_eq!(ns.1, 0, "a refused loop absorbed nothing");
}

/// A device challenge that differs, and a non-canonical word, end in the named
/// refusal at the right round; the abort leaves every buffer zero, and the
/// control with the scrub off shows the probe bites (M6, M9, F5).
#[test]
fn devtx_planted_faults_and_abort_scrub() {
    for (what, flip, plant) in [("flip", Some(3usize), None), ("plant", None, Some(2usize))] {
        for skip in [false, true] {
            // A fresh engine each time: a skipped scrub must not reach a later pool.
            let eng = Eng::new().expect("engine");
            tx::hooks::FLIP.with(|c| c.set(flip));
            tx::hooks::PLANT.with(|c| c.set(plant));
            scrub_test::start(skip);
            let mut ch = chain();
            let before = ch.tx_state();
            let e = run(&eng, 1, 3, 8, 3, &mut ch).unwrap_err();
            eng.flush_scrubs();
            let (blocks, _bytes, nz) = scrub_test::stop();
            tx::hooks::FLIP.with(|c| c.set(None));
            tx::hooks::PLANT.with(|c| c.set(None));
            assert!(e.contains(tx::FS_DEVICE_MISMATCH), "{what}: named refusal: {e}");
            if what == "flip" {
                assert!(e.contains("round 3 of 8"), "{what}: round named: {e}");
            }
            if what == "flip" {
                assert_ne!(ch.tx_state(), before, "the replay advanced the chain up to the fault only");
            } else {
                assert_eq!(ch.tx_state(), before, "a non-canonical word is refused before any replay");
            }
            assert!(blocks > 0, "{what}: the probe saw the freed blocks");
            if skip {
                assert!(nz > 0, "{what}: canary: with the scrub off the probe must see data");
            } else {
                assert_eq!(nz, 0, "{what}: a block was freed non-zero after the abort");
            }
            println!("DEVTX_ABORT {what} skip {skip}: {e} blocks {blocks} nonzero {nz}");
        }
    }
}

/// The flag is refused by name under a private profile (R-SC6: T-SC1 does not log the new
/// launches yet) and for a form (b) sum-check; flag off, a private profile is untouched.
#[test]
fn devtx_refusals() {
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::profile::Profile;
    let eng = Eng::new().expect("engine");
    {
        let _p = ProfileOverride::on(Profile::PrivateWeights);
        let e = run(&eng, 1, 3, 4, 3, &mut chain()).unwrap_err();
        assert!(e.contains(tx::PROFILE_REFUSED) && e.contains("private-weights"), "profile refusal: {e}");
        let want = run(&eng, 0, 3, 4, 3, &mut chain());
        assert!(want.is_ok(), "flag off under a private profile is the old loop: {want:?}");
    }
    tx::hooks::MODE.with(|c| c.set(Some(1)));
    let r = dev_rounds_form(&eng, make_sc(&eng, 3, 4, 7), &prog(3), 3, &mut chain(), RoundForm::B);
    tx::hooks::MODE.with(|c| c.set(None));
    assert!(r.unwrap_err().contains(tx::FORM_B_REFUSED), "form (b) refused by name under the flag");
    let r0 = dev_rounds_form(&eng, make_sc(&eng, 3, 4, 7), &prog(3), 3, &mut chain(), RoundForm::B);
    assert!(r0.is_err(), "form (b) has no loop with the flag off either");
    let ok = dev_rounds_form(&eng, make_sc(&eng, 3, 4, 7), &prog(3), 3, &mut chain(), RoundForm::A);
    assert!(ok.is_ok(), "form (a) is dev_rounds");
}

/// W5K-3: verifies adaptive k_eq (nb = 0..=21, skip = 0 and 2) and fused
/// k_final_tx_round + 1-block k_ak3_tail_loop across L = 2..=2048, plus a
/// planted-error positive control on each.
#[test]
fn devtx_w5k3_eq_fused_tail_and_controls() {
    let _c = count_lock();
    let eng = Eng::new().expect("engine");
    // 1. Adaptive k_eq across every split regime: nb <= 8, 9..=16 (km=0), 17..=21 (km=1..5).
    let mut eq_checked = 0usize;
    for &(n, skip) in &[
        (0usize, 0usize),
        (1, 0),
        (8, 0),
        (9, 0),
        (14, 0),
        (16, 0),
        (17, 0),
        (18, 0),
        (19, 2),
        (15, 2),
    ] {
        let z: Vec<C3> = (0..n).map(|i| pt(900 + n as u64, i as u64)).collect();
        let zd: Vec<E3> = z.iter().map(|&x| of_c(x)).collect();
        let nb = n + skip;
        let mut tab = eng.tab_uninit(1usize << nb).expect("tab");
        eng.eq_skip_into(&zd, skip, tab.buf.ptr_mut()).expect("eq");
        let got = eng.download(&tab).expect("download eq");
        assert_eq!(got.len(), 1usize << nb);
        let one = C3::one();
        // Spot-check all indices for nb <= 14, and strided + boundary indices for nb > 14.
        let step = if nb <= 14 { 1usize } else { (1usize << (nb - 10)) + 7 };
        let mut idx = 0usize;
        while idx < got.len() {
            let mut want = one;
            for b in 0..n {
                let zi = z[b];
                let bit = (idx >> (skip + b)) & 1;
                want = if bit == 1 { want * zi } else { want * (one - zi) };
            }
            assert_eq!(got[idx], of_c(want), "k_eq mismatch n={n} skip={skip} idx={idx}");
            eq_checked += 1;
            idx += step;
        }
        // Positive control: perturbing one device input coordinate changes k_eq output.
        if n > 0 {
            let mut zd_bad = zd.clone();
            zd_bad[0][0] = (zd_bad[0][0] + 1) % P;
            eng.eq_skip_into(&zd_bad, skip, tab.buf.ptr_mut()).expect("eq bad");
            let got_bad = eng.download(&tab).expect("download eq bad");
            assert_ne!(got_bad[got.len() - 1], got[got.len() - 1], "k_eq positive control must detect perturbed z[0]");
        }
    }
    assert!(eq_checked > 10_000, "k_eq checked count {eq_checked}");

    // 2. Fused k_final_tx_round + k_ak3_tail_loop across L = 2..=2048 and d = 2, 3, 4.
    let mut sc_checked = 0usize;
    for &(d, ntab, log) in &[(2usize, 3usize, 1usize), (3, 3, 5), (4, 4, 9), (3, 4, 10), (4, 3, 11)] {
        let mut c0 = chain();
        let want = run(&eng, 0, ntab, log, d, &mut c0).unwrap();
        let mut c1 = chain();
        let got = run(&eng, 1, ntab, log, d, &mut c1).unwrap();
        eq_out(&want, &got, &format!("w5k3 d={d} ntab={ntab} log={log}"));
        assert_eq!(c0.digest(), c1.digest(), "w5k3 digest log={log}");
        assert_eq!(c0.tx_state(), c1.tx_state(), "w5k3 tx_state log={log}");
        sc_checked += 1;
    }
    assert_eq!(sc_checked, 5);

    // Positive control on fused path: flipped tag at round 0 of log=10 (k_final_tx_round) is caught.
    tx::hooks::FLIP.with(|c| c.set(Some(0)));
    let err = run(&eng, 1, 3, 10, 3, &mut chain()).unwrap_err();
    tx::hooks::FLIP.with(|c| c.set(None));
    assert!(err.contains(tx::FS_DEVICE_MISMATCH), "fused control must fail: {err}");
    println!("W5K3_UNIT_PASS eq_checked={eq_checked} sc_checked={sc_checked}");
}
