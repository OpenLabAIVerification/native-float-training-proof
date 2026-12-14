#![cfg(test)]
//! P2GPU, field_k3 build (the GF(p^2) `tests` module does not compile here): `Eng::copy_dev` takes an
//! unwritten block in this build, so every word must come from the copy.

/// `Eng::copy_dev` leaves no word of the new block unwritten: after same-size blocks held poison, the copy
/// reads back equal to its source.
#[test]
fn p2dev_copy_dev_overwrites_every_word() {
    use crate::gpu1to1::ak3::Eng;
    let eng = Eng::new().expect("engine");
    for n in [1usize, 5, 4096, 70_001] {
        let pat: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5151).collect();
        let src = eng.upload(&pat).expect("src");
        for _ in 0..3 {
            let junk = eng.upload(&vec![0xDEAD_BEEF_DEAD_BEEFu64; n]).expect("junk");
            drop(junk);
        }
        let d = eng.copy_dev(src.ptr() as *const u64, n).expect("copy_dev");
        let got = d.download_on(eng.stream()).expect("download");
        assert_eq!(&got[..n], &pat[..], "copy_dev n={n}");
    }
    eprintln!("P2DEV_COPY_PASS");
}

// ---------------------------------------------------------------------------------------------------------------------
// P2A (design LIFTP2): the private-safe form of the twin refusal. No lift: `ZKML_P2GPU` stays refused under a private
// profile; these tests drive `build_casts` and the pure refusal helpers under `ProfileOverride`.
// ---------------------------------------------------------------------------------------------------------------------
/// 1 build at a time in the tests of this file that read a process-wide ledger (the D2H sites, the counted copies).
static BUILD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod p2a {
    use crate::gpu1to1::p2dev::{self, build_casts, fallback_ok_at, on_refusal, open_note, stashed_refusal_at, MrCol, P2_REFUSED};
    use crate::gpu1to1::p2dev_test_hooks as hooks;
    use zkml_reduction::fasr_next::cast_exact::*;
    use zkml_reduction::fasr_next::field::embed_i128;
    use zkml_reduction::fasr_next::harness::CastWitness;
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::fasr_next::*;
    use zkml_verifier::profile::Profile;

    const RT: u32 = 24;
    const PRIVATE: [Profile; 3] = [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen];

    fn q(ty: u8, grid: u8, tie: u8, f: u32, sat: u8) -> CastQuantizer {
        CastQuantizer { ty, grid, tie, zero: ZERO_Z1, f, saturable: sat }
    }

    fn inst(kind: u8, qz: CastQuantizer, w_mode: u8, n: u32) -> CastInst {
        CastInst::new(CastParams { kind, instance: 0, q: qz, wide_frac: qz.f + 2, w_mode, n_vars: n }).expect("statement")
    }

    /// 2 casts of 2^10 cells: cast 0 (non-saturable, virtual w) honest; cast 1 (saturable, committed w) honest except
    /// `bad` cells, which lie in no fiber (a value past the 2^62 fiber width of the saturating code).
    pub(super) fn layer(bad: &[usize]) -> (LayerStmt, Vec<CastWitness>) {
        let casts = vec![
            inst(cast_kind::X2, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 0), WMODE_VIRTUAL, 10),
            inst(cast_kind::N1_WIDE, q(TYPE_FP8, GRID_OCP448, TIE_EVEN, 22, 1), WMODE_COMMITTED, 10),
        ];
        let n = 1usize << 10;
        let honest = |k: usize| -> Vec<i128> { (0..n).map(|x| ((x * 7919 + k * 31) % (1 << 19)) as i128 - (1 << 18)).collect() };
        let mut w1 = honest(1);
        for &b in bad {
            w1[b] = 8_000_000_000_000_000_000i128;
        }
        let wit = |ws: Vec<i128>| CastWitness { w: ws.into_iter().map(embed_i128).collect(), codes: vec![0usize; n], leg_codes: None };
        let wits = vec![wit(honest(0)), wit(w1)];
        let st = LayerStmt { layer: 3, rt: RT, policy: 0, casts, reqs: Vec::new(), exp: None, c2p: true, version: 4 };
        (st, wits)
    }

    /// `Ok(held)` when the build returned a holder; `Err(text)` when it aborted.
    pub(super) fn run(st: &LayerStmt, wits: &[CastWitness]) -> Result<Vec<bool>, String> {
        let _l = super::BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(st);
        build_casts(st, wits, &map, log_n, 4, false).map(|o| o.map_or_else(Vec::new, |d| d.held.clone()))
    }

    /// The property of the private form: the build aborted with the fixed text of that profile and nothing else.
    fn aborted_by_name(r: &Result<Vec<bool>, String>, p: Profile) -> Result<(), String> {
        match r {
            Ok(h) => Err(format!("no abort: the build went on (held {h:?})")),
            Err(t) if *t == fallback_ok_at(p).expect_err("a private profile refuses") && t.starts_with(P2_REFUSED) => Ok(()),
            Err(t) => Err(format!("abort with another text: {t}")),
        }
    }

    /// The pure gate at the 4 profiles (no device): open falls back, every other profile refuses by the fixed text with its name.
    #[test]
    fn p2a_fallback_ok_at_the_4_profiles() {
        assert_eq!(fallback_ok_at(Profile::Open), Ok(()));
        for p in PRIVATE {
            let e = fallback_ok_at(p).expect_err("a private profile refuses");
            assert_eq!(e, format!("{P2_REFUSED} (profile `{}`)", p.name()));
        }
        let t: Vec<String> = PRIVATE.iter().map(|&p| fallback_ok_at(p).unwrap_err()).collect();
        assert!(t[0] != t[1] && t[1] != t[2], "each text names its profile: {t:?}");
    }

    /// T1: a twin refusal under each private profile aborts by name with no host columns; the open profile falls back
    /// (the control); the planted private fallback is seen by the same predicate.
    #[test]
    fn p2a_private_twin_refusal_aborts_by_name_and_open_falls_back() {
        let (st, wits) = layer(&[5, 700]);
        {
            let _o = ProfileOverride::on(Profile::Open);
            let h = run(&st, &wits).expect("open: the refusal falls back to the host columns");
            assert_eq!(h, vec![true, false], "open control: cast 0 held, the refused cast 1 on the host columns");
        }
        for p in PRIVATE {
            let _g = ProfileOverride::on(p);
            let r = run(&st, &wits);
            aborted_by_name(&r, p).unwrap_or_else(|e| panic!("P2A_T1_FAIL {}: {e}", p.name()));
            // mutant: a private profile may fall back: the predicate must read it
            let _m = hooks::set(hooks::PRIVATE_FALLBACK);
            let r = run(&st, &wits);
            assert!(aborted_by_name(&r, p).is_err(), "P2A_T1_FAIL {}: the mutant 'private fallback' is not seen", p.name());
        }
        // an honest layer is held entirely under a private profile (no refusal, no abort)
        let (st, wits) = layer(&[]);
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        assert_eq!(run(&st, &wits).expect("honest"), vec![true, true], "P2A_T1_FAIL: an honest layer is held");
        eprintln!("P2A_T1_PASS profiles=3 open_control=1 mutant_seen=3");
    }

    /// The private refusal text is built with no access to the word: equal for every word. The open note carries it.
    fn private_texts(words: &[u32]) -> Vec<String> {
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        words.iter().map(|&e| on_refusal(e).err().unwrap_or_default()).collect()
    }

    /// T1b: `build_cast` (the AK3 caller) under the open profile: a planted witness returns `None` (the host columns), an honest
    /// one returns the device columns. Its private arm sits behind the first-line `open_only()` guard: it refuses by name.
    #[test]
    fn p2a_build_cast_falls_back_under_open_and_refuses_under_private() {
        use crate::gpu1to1::ak3::Eng;
        let eng = Eng::new().expect("engine");
        let (st, bad) = layer(&[5]);
        let (_, good) = layer(&[]);
        {
            let _o = ProfileOverride::on(Profile::Open);
            assert!(p2dev::build_cast(&eng, &st.casts[1], &bad[1], 4).is_none(), "P2A_T1B_FAIL open: a refused cast has no device columns");
            assert!(matches!(p2dev::build_cast(&eng, &st.casts[1], &good[1], 4), Some(Ok(_))), "P2A_T1B_FAIL open control: an honest cast is built");
        }
        for p in PRIVATE {
            let _g = ProfileOverride::on(p);
            let _t = hooks::set(hooks::LIFT_EMPTY);
            let r = p2dev::build_cast(&eng, &st.casts[1], &bad[1], 4);
            assert!(matches!(&r, Some(Err(t)) if t.starts_with("ZKML_P2GPU refused")), "P2A_T1B_FAIL {}: the guard of build_cast", p.name());
        }
        eprintln!("P2A_T1B_PASS");
    }

    /// T2: no bit of the refusal word in a private text (equal texts for e = 0x8, 0x10, 0x18, 0x1f); the open notes differ
    /// (the control: where bits may show they do); a leaking form of the text fails the same predicate.
    #[test]
    fn p2a_private_refusal_text_holds_no_bit_of_the_word() {
        let words = [0x8u32, 0x10, 0x18, 0x1f];
        let t = private_texts(&words);
        assert!(t.windows(2).all(|w| w[0] == w[1]), "P2A_T2_FAIL: the private texts differ by word: {t:?}");
        assert!(t[0].starts_with(P2_REFUSED), "P2A_T2_FAIL: {}", t[0]);
        let open: Vec<String> = words.iter().map(|&e| open_note(e)).collect();
        assert!(open.windows(2).all(|w| w[0] != w[1]), "P2A_T2_FAIL control: the open notes do not carry the bits: {open:?}");
        // Control: a leaking form of the same text (the word in it) must fail the same predicate.
        let leak: Vec<String> = words.iter().map(|&e| format!("{} (bits {e:#x})", fallback_ok_at(Profile::PrivateWeights).unwrap_err())).collect();
        assert!(!leak.windows(2).all(|w| w[0] == w[1]), "P2A_T2_FAIL: the predicate does not see a text with the bits");
        // the fail-closed text of the stashed twin: equal under a private profile, the bits and the site only under open
        let s = |p: Profile, e: u32| stashed_refusal_at(p, 3, 1, e);
        for p in PRIVATE {
            assert_eq!(s(p, 0x8), s(p, 0x18), "P2A_T2_FAIL: the stashed text of {} depends on the word", p.name());
            assert!(!s(p, 0x10).contains("layer") && !s(p, 0x10).contains("bits"), "P2A_T2_FAIL: {}", s(p, 0x10));
        }
        assert_ne!(s(Profile::Open, 0x8), s(Profile::Open, 0x18), "P2A_T2_FAIL control: the open text has no bits");
        eprintln!("P2A_T2_PASS words={} control_seen=1", words.len());
    }

    /// T3: the device M_R histogram of known limb columns equals a host count; 1 flipped word fails the equality
    /// (the control); a value outside the width adds nothing.
    #[test]
    fn p2a_mr_hist_equals_a_host_count_and_a_flipped_word_fails() {
        use crate::gpu1to1::ak3::Eng;
        let _l = super::BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (rt, b) = (12u32, 12u32);
        let eng = Eng::new().expect("engine");
        let n = 5000usize;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let col: Vec<u64> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (s >> 33) % (3 * (1u64 << b) / 2); // 1/3 of the words lie outside the width
                if v % 7 == 0 { v % 64 } else { v } // repeats inside a warp, so the merge by match is exercised
            })
            .collect();
        let up = eng.upload(&col).expect("upload");
        let mut want = vec![0u64; 1usize << (rt + 1)];
        for &v in &col {
            if v >> b == 0 {
                want[v as usize] += 1;
            }
        }
        let got = p2dev::mr_hist(&eng, &[MrCol { ptr: up.ptr(), n, b }], rt, &[b]).expect("mr_hist");
        assert_eq!(got, want, "P2A_T3_FAIL: the device M_R differs from the host count");
        // Control: 1 word of the DEVICE column changes (an in-range value moves to another bin), the kernel runs again, and its
        // result must differ from the host count of the original column.
        let mut col2 = col.clone();
        let k = (0..n).find(|&i| col2[i] >> b == 0).expect("an in-range word");
        col2[k] = (col2[k] + 1) & ((1u64 << b) - 1);
        let up2 = eng.upload(&col2).expect("upload 2");
        let got2 = p2dev::mr_hist(&eng, &[MrCol { ptr: up2.ptr(), n, b }], rt, &[b]).expect("mr_hist 2");
        assert_ne!(got2, want, "P2A_T3_FAIL control: a changed device word is not seen in the counts");
        eprintln!("P2A_T3_PASS words={} counted={}", want.len(), want.iter().sum::<u64>());
    }

    /// T7: the abort path frees the engine's Secret blocks scrubbed (arena, M_R, sink), with the skip mode as the control.
    /// Not covered here: the twin witness `dw` (k2 `DevBuf`, zeroed in `free_now`; no probe at this tree).
    #[test]
    fn p2a_the_abort_path_scrubs_the_engine_blocks() {
        use crate::gpu1to1::ak3::scrub_test;
        let (st, wits) = layer(&[5]);
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        for skip in [false, true] {
            scrub_test::start(skip);
            let r = run(&st, &wits);
            let (freed, _bytes, nonzero) = scrub_test::stop();
            assert!(r.is_err(), "P2A_T7_FAIL: the planted refusal did not abort");
            assert!(freed >= 3, "P2A_T7_FAIL: the engine freed {freed} blocks (arena, M_R and sink at least)");
            if skip {
                assert!(nonzero >= 1, "P2A_T7_FAIL control: the skip mode left no nonzero block, so the probe cannot see a missed scrub");
            } else {
                assert_eq!(nonzero, 0, "P2A_T7_FAIL: {nonzero} engine blocks held a nonzero word at the free");
            }
        }
        eprintln!("P2A_T7_PASS");
    }

    /// The DEV byte 0xF4 holds the same casts as version 4 (STACK3S smoke s1).
    #[test]
    fn p2b_dev_byte_holds_as_version_4() {
        let _l = super::BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (st, wits) = layer(&[]);
        let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
        let at = |v: u8| {
            build_casts(&st, &wits, &map, log_n, v, false).map(|o| o.map_or_else(Vec::new, |d| d.held.clone()))
        };
        let _g = ProfileOverride::on(Profile::Open);
        let v4 = at(4).expect("version 4 builds");
        assert_eq!(v4, vec![true, true], "P2B_KEY_FAIL: the control at version 4");
        let dev = at(0xF4).expect("0xF4 builds");
        assert_eq!(dev, v4, "P2B_KEY_FAIL: 0xF4 must hold what version 4 holds");
        // control: a byte the key refuses holds nothing (the build returns None)
        for v in [0u8, 1, 5, 6] {
            assert_eq!(at(v).expect("a refused key is not an abort"), Vec::<bool>::new(), "P2B_KEY_FAIL: byte {v}");
        }
        eprintln!("P2B_KEY_DEV_PASS held={v4:?} refused_bytes=4");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// P2K (design LIFTP2 section 11): the constant-flow `k_witness` against the one before it. The batch mixes honest values with
// refused ones (out of every fiber, non canonical), so the refused cells' outputs are read, not only the refusal word. The test
// prints one digest line per key; the same test built on the old kernel and on the new kernel must print equal lines.
// ---------------------------------------------------------------------------------------------------------------------
mod p2k {
    use crate::gpu1to1::s2a1::{CastType, DevCodeTable, DevWitness, Params, TwinStream};

    const P: u64 = 0xFFFF_FFFF_0000_0001;

    fn fe(x: i128) -> u64 {
        if x >= 0 { x as u64 } else { P - (-x) as u64 }
    }

    /// 2 independent 64-bit mixes of a word stream (equality evidence, not a security hash).
    struct Mix(u64, u64);
    impl Mix {
        fn new() -> Self {
            Mix(0xcbf2_9ce4_8422_2325, 0x9E37_79B9_7F4A_7C15)
        }
        fn put(&mut self, w: u64) {
            self.0 = (self.0 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
            let mut z = self.1.wrapping_add(w).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            self.1 = z ^ (z >> 31);
        }
    }

    use zkml_reduction::cast_exact_ref::{self as r, CodeTable};

    /// Even cells honest (512 of 1024, a power of two for the host builder), odd cells refused in 4 ways.
    fn mixed_batch(n: usize) -> (Vec<u64>, Vec<i128>) {
        let big = 8_000_000_000_000_000_000i128;
        let mut w = Vec::with_capacity(n);
        let mut honest = Vec::with_capacity(n / 2);
        for i in 0..n {
            if i % 2 == 0 {
                let v = ((i * 7919) % (1 << 19)) as i128 - (1 << 18);
                honest.push(v);
                w.push(fe(v));
            } else {
                w.push(match (i / 2) % 4 {
                    0 => fe(big),
                    1 => fe(-big),
                    2 => P + (i as u64 % 5),
                    _ => u64::MAX - i as u64,
                });
            }
        }
        (w, honest)
    }

    /// The refused cells' outputs are read: honest cells equal the host reference built on the honest values alone, every
    /// refused cell is zero in every column, `mult` counts the honest cells only, and the refusal word is exactly both bits.
    #[test]
    fn p2k_honest_cells_equal_the_host_and_refused_cells_are_zero() {
        let n = 1024usize;
        let mut cells = 0usize;
        for (ty, f, sat) in [(CastType::Fp8, 22u32, false), (CastType::Fp8, 22, true), (CastType::Bf16, 26, false)] {
            let p = Params::at_version(ty, f, sat, 4).expect("key");
            let h = crate::gpu1to1::s2a1::host_table(p).expect("host table");
            let (w, honest) = mixed_batch(n);
            let cw = r::witness::CastWitness::build(h.as_ref() as &dyn CodeTable, &honest, false).expect("host builds the honest cells");
            let s = TwinStream::compute().expect("stream");
            let mut t = DevCodeTable::alloc(p).expect("table alloc");
            t.build(s).expect("table build");
            let mut dw = DevWitness::alloc(p, n).expect("alloc");
            dw.begin_batch(s).expect("begin");
            dw.load(&w, s).expect("load");
            dw.build(&t, s).expect("build");
            let e = dw.err_word(s).expect("err");
            assert_eq!(e, 0x18, "P2K_HOST_FAIL {ty:?} f={f} sat={sat}: refusal word");
            let d = dw.download(s).expect("download");
            let spec = p.trees();
            assert_eq!(cw.trees.len(), spec.len(), "P2K_HOST_FAIL trees");
            for i in 0..n {
                if i % 2 == 0 {
                    let k = i / 2;
                    assert_eq!(d.codes[i], cw.codes[k], "P2K_HOST_FAIL {ty:?} f={f} sat={sat}: code of honest cell {i}");
                    for j in 0..4 {
                        assert_eq!(d.ls[j][i], cw.ls[j][k], "P2K_HOST_FAIL ls[{j}] honest cell {i}");
                    }
                    assert_eq!(d.legs[i], cw.legs[k], "P2K_HOST_FAIL legs honest cell {i}");
                    for (ti, ht) in cw.trees.iter().enumerate() {
                        assert_eq!(d.trees[ti][i], ht.values[k], "P2K_HOST_FAIL tree {ti} honest cell {i}");
                    }
                } else {
                    assert_eq!(d.codes[i], 0, "P2K_HOST_FAIL refused cell {i}: code");
                    assert!((0..4).all(|j| d.ls[j][i] == 0), "P2K_HOST_FAIL refused cell {i}: ls");
                    assert_eq!(d.legs[i], [0, 0, 0], "P2K_HOST_FAIL refused cell {i}: legs");
                    assert!(d.trees.iter().all(|c| c[i] == 0), "P2K_HOST_FAIL refused cell {i}: limbs");
                }
                cells += 1;
            }
            assert_eq!(d.mult, cw.mult, "P2K_HOST_FAIL {ty:?} f={f} sat={sat}: mult counts the honest cells only");
        }
        eprintln!("P2K_HOST_PASS cells={cells}");
    }

    /// A/B probe of the witness kernel (no assertion on speed): the same test on the old and on the new kernel, run back to
    /// back on 1 slot; prints microseconds per `build` over 30 calls after 5 warm-ups, for an honest batch and a mixed one.
    #[test]
    fn p2k_kernel_time_probe() {
        let n = 1usize << 20;
        let p = Params::at_version(CastType::Fp8, 22, true, 4).expect("key");
        let s = TwinStream::compute().expect("stream");
        let mut t = DevCodeTable::alloc(p).expect("table alloc");
        t.build(s).expect("table build");
        let honest: Vec<u64> = (0..n).map(|i| fe(((i * 7919) % (1 << 19)) as i128 - (1 << 18))).collect();
        let (mixed, _) = mixed_batch(n);
        for (name, w) in [("honest", &honest), ("mixed", &mixed)] {
            let mut dw = DevWitness::alloc(p, n).expect("alloc");
            dw.begin_batch(s).expect("begin");
            dw.load(w, s).expect("load");
            for _ in 0..5 {
                dw.build(&t, s).expect("warm");
            }
            dw.err_word(s).expect("sync");
            let t0 = std::time::Instant::now();
            for _ in 0..30 {
                dw.build(&t, s).expect("build");
            }
            let e = dw.err_word(s).expect("sync");
            let us = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
            assert!(us > 0.0);
            eprintln!("P2K_TIME {name} n={n} err={e:#x} us_per_build={us:.1}");
        }
    }

    #[test]
    fn p2k_mixed_batch_digest_of_the_twin_witness() {
        let n = 1024usize;
        let big = 8_000_000_000_000_000_000i128; // past the 2^62 fiber width of a saturating code, above every non saturating code
        let mut keys = 0;
        for (ty, f, sat) in [(CastType::Fp8, 22u32, false), (CastType::Fp8, 22, true), (CastType::Bf16, 26, false)] {
            let p = Params::at_version(ty, f, sat, 4).expect("key");
            let w: Vec<u64> = (0..n)
                .map(|i| match i % 11 {
                    0 | 1 | 2 | 3 | 4 => fe(((i * 7919) % (1 << 19)) as i128 - (1 << 18)), // honest, both signs
                    5 => fe(big),                                                         // out of every fiber, positive
                    6 => fe(-big),                                                        // out of every fiber, negative
                    7 => P + (i as u64 % 5),                                              // not canonical
                    8 => u64::MAX - i as u64,                                             // not canonical
                    9 => fe(((i * 31) % 1024) as i128),                                   // honest, small
                    _ => 0,
                })
                .collect();
            let s = TwinStream::compute().expect("stream");
            let mut t = DevCodeTable::alloc(p).expect("table alloc");
            t.build(s).expect("table build");
            let mut dw = DevWitness::alloc(p, n).expect("alloc");
            dw.begin_batch(s).expect("begin");
            dw.load(&w, s).expect("load");
            dw.build(&t, s).expect("build");
            let e = dw.err_word(s).expect("err");
            let h = dw.download(s).expect("download");
            let mut m = Mix::new();
            m.put(e as u64);
            h.codes.iter().for_each(|&c| m.put(c as u64));
            h.ls.iter().for_each(|c| c.iter().for_each(|&x| m.put(x)));
            h.legs.iter().for_each(|g| g.iter().for_each(|&x| m.put(x)));
            h.trees.iter().for_each(|c| c.iter().for_each(|&x| m.put(x)));
            h.mult.iter().for_each(|&x| m.put(x));
            let live = h.codes.iter().filter(|&&c| c != 0).count();
            let counted: u64 = h.mult.iter().sum();
            assert_eq!(e, 0x18, "P2K_MIX_FAIL {ty:?} f={f} sat={sat}: the planted batch must set both refusal bits");
            eprintln!("P2K_MIX {ty:?} f={f} sat={sat} err={e:#x} counted={counted} live_codes={live} mix={:016x}{:016x}", m.0, m.1);
            keys += 1;
        }
        eprintln!("P2K_MIX_PASS keys={keys}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// P2B (design LIFTP2 sections 12, 14, 15): the checks the lift owes beside the code. Each has its planted control.
//  - the twin witness columns (k2 Secret blocks, not engine blocks) are zero at free on the abort path and on the success path;
//    the canary run skips the zeroing and the probe must read nonzero words (the probe owed by SCRUB2, R-SC3);
//  - the M_R counts come to the host as exactly 1 counted copy per layer, and the ledger of device-to-host copies shows no
//    other copy of this layer's build (the arena is never downloaded); a planted download is seen.
// ---------------------------------------------------------------------------------------------------------------------
mod p2b2 {
    use super::p2a::{layer, run};
    use super::BUILD_LOCK;
    use crate::gpu1to1::k2_test_hooks as probe;
    use zkml_reduction::fasr_next::field::embed_i128;
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_reduction::fasr_next::cast_exact::LayerStmt;
    use zkml_verifier::fasr_next::TYPE_FP8;
    use zkml_verifier::profile::Profile;

    /// Blocks of 1 twin witness: w, codes, ls, legs, limbs, mult, err (`DevWitness::alloc`).
    const DW_BLOCKS: u64 = 7;

    /// Bytes of the twin witness of cast `i` as `DevWitness::alloc` sizes it (`witness_workspace_bytes`).
    fn dw_bytes(st: &LayerStmt, i: usize) -> u64 {
        use crate::gpu1to1::s2a1::{witness_workspace_bytes, CastType, Params};
        let inst = &st.casts[i];
        let ty = if inst.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
        let p = Params::at_version(ty, inst.p.q.f, inst.sat(), 4).expect("params");
        witness_workspace_bytes(p, 1usize << inst.n()) as u64
    }

    #[test]
    fn p2b_twin_columns_are_zero_at_free_on_both_paths_and_the_canary_fails() {
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        // abort path, refusal at cast 1 and at cast 0; success path (2 honest casts). A refused cast's witness is freed too.
        let (st, w_late) = layer(&[5]);
        let (_, mut w_first) = layer(&[]);
        w_first[0].w[5] = embed_i128(8_000_000_000_000_000_000i128);
        let (_, w_ok) = layer(&[]);
        let (b0, b1) = (dw_bytes(&st, 0), dw_bytes(&st, 1));
        // name, witnesses, aborts, twin witnesses that reach their free
        for (name, wits, aborts, ndw) in [("refusal at cast 1", &w_late, true, 2u64), ("refusal at cast 0", &w_first, true, 1), ("success", &w_ok, false, 2)] {
            let floor = if ndw == 1 { b0 } else { b0 + b1 };
            probe::start(false);
            let r = run(&st, wits);
            let (freed, bytes, nonzero) = probe::stop();
            assert_eq!(r.is_err(), aborts, "P2B_DW_FAIL {name}: abort or success as planned");
            assert!(freed >= ndw * DW_BLOCKS, "P2B_DW_FAIL {name}: the probe saw {freed} Secret blocks, at least {} expected", ndw * DW_BLOCKS);
            assert!(bytes >= floor, "P2B_DW_FAIL {name}: the probe read {bytes} bytes, the twin witnesses hold {floor}");
            assert_eq!(nonzero, 0, "P2B_DW_FAIL {name}: {nonzero} Secret blocks held a nonzero word after the zeroing");
            // canary: the same build with the zeroing skipped must read nonzero words in most of the witness blocks
            probe::start(true);
            let _ = run(&st, wits);
            let (cf, cb, cz) = probe::stop();
            eprintln!("P2B_DW {name}: freed {freed} bytes {bytes} nonzero {nonzero}; canary freed {cf} bytes {cb} nonzero {cz}");
            assert!(cf >= ndw * DW_BLOCKS && cb >= floor, "P2B_DW_FAIL canary {name}: the probe saw {cf} blocks and {cb} bytes");
            assert!(cz >= 3 * ndw, "P2B_DW_FAIL canary {name}: {cz} nonzero blocks, at least {} expected: the probe cannot see a missed zeroing", 3 * ndw);
        }
        eprintln!("P2B_DW_PASS paths=3 canary_seen=3");
    }

    #[test]
    fn p2b_m_r_comes_to_the_host_as_1_counted_copy_per_layer() {
        use crate::gpu1to1::{ak3_mem::d2h_sites, witdev::secret_host_copies, witdev::secret_host_copy};
        let _l = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _h = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        let m_r_bytes = 8u64 << 25; // 2^(rt + 1) words at rt = 24
        let p2dev_sites = |m: &std::collections::BTreeMap<(&'static str, u32, u64), u64>| -> u64 {
            m.iter().filter(|((f, _, b), _)| f.ends_with("p2dev.rs") && *b == m_r_bytes).map(|(_, n)| *n).sum()
        };
        let (st, wits) = layer(&[]);
        let (c0, s0) = (secret_host_copies("mr_finish"), p2dev_sites(&d2h_sites()));
        let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
        let mut dc = crate::gpu1to1::p2dev::build_casts(&st, &wits, &map, log_n, 4, false).expect("build").expect("held");
        let (c1, s1) = (secret_host_copies("mr_finish"), p2dev_sites(&d2h_sites()));
        assert_eq!(c1 - c0, 1, "P2B_MR_FAIL: the counted M_R copies of 1 layer");
        assert_eq!(s1 - s0, 1, "P2B_MR_FAIL: the ledger shows {} M_R-sized copies at p2dev.rs for 1 layer", s1 - s0);
        // controls: a planted counted copy reads +1; a planted download of the arena is a new site in the ledger
        secret_host_copy("mr_finish");
        assert_eq!(secret_host_copies("mr_finish") - c1, 1, "P2B_MR_FAIL control: the counter does not see a call");
        let n_before: u64 = d2h_sites().values().sum();
        let arena = dc.take_arena().expect("arena");
        let _ = arena.download_on(dc.eng().stream()).expect("planted download");
        let n_after: u64 = d2h_sites().values().sum();
        assert_eq!(n_after - n_before, 1, "P2B_MR_FAIL control: a planted download of the arena is not in the ledger");
        eprintln!("P2B_MR_PASS copies=1 ledger_sites=1 controls_seen=2");
    }

    /// DEC-53 G-2: the host `SecretVec` of the M_R counts is scrubbed when it drops, after the hand-over of `skel::full`
    /// (`mem::replace` out of the holder) and when a panic unwinds with it live. The scrub is read through `wipe::readback`,
    /// which counts in the debug form only; the control is a plain `Vec`, which no scrub touches.
    #[test]
    fn p2b_m_r_host_secretvec_is_scrubbed_on_drop_and_on_unwind() {
        use crate::gpu1to1::p2dev::{build_casts, DevCasts};
        use zkml_reduction::wipe::{readback, SecretVec};
        let _l = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        let (st, wits) = layer(&[]);
        let (map, log_n, _) = zkml_reduction::skel::full::c2p_main(&st);
        let mk = || build_casts(&st, &wits, &map, log_n, 4, false).expect("build").expect("held");
        // The move of src/skel/full.rs (dev_spec): the part leaves the holder, an empty one stays.
        let take = |dc: &mut DevCasts| std::mem::replace(&mut dc.mr_part, SecretVec::new(Vec::new()));
        let mut dc = mk();
        let part = take(&mut dc);
        assert_eq!(part.len(), 1usize << (st.rt + 1), "P2B_MRSCRUB_FAIL: the part has the length of M_R");
        assert!(part.iter().any(|&x| x != 0), "P2B_MRSCRUB_FAIL control: the part holds no count, so a scrub cannot be seen");
        if !cfg!(debug_assertions) {
            eprintln!("P2B_MRSCRUB_NOTE the scrub count is read in the debug form only: no PASS line");
            return;
        }
        let b0 = readback();
        drop(vec![7u64; 64]);
        assert_eq!(readback(), b0, "P2B_MRSCRUB_FAIL control: a plain Vec drop moved the scrub counter");
        drop(part);
        let b1 = readback();
        assert_eq!(b1, (b0.0 + 1, b0.1), "P2B_MRSCRUB_FAIL: the dropped part was not scrubbed once, or read back dirty");
        // Unwind with the part live between the hand-over and its use (the length assert of `phase1_dev` is such a panic).
        let mut dc2 = mk();
        let b2 = readback();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _part = take(&mut dc2);
            panic!("planted abort after the hand-over of the M_R part");
        }));
        assert!(r.is_err(), "P2B_MRSCRUB_FAIL: the planted abort did not unwind");
        assert_eq!(readback(), (b2.0 + 1, b2.1), "P2B_MRSCRUB_FAIL: the unwound part was not scrubbed once, or read back dirty");
        drop((dc, dc2));
        eprintln!("P2B_MRSCRUB_PASS drop=1 unwind=1 control_seen=1 dirty=0");
    }
}

// P2B key: the DEV statement byte 0xF4 takes the version-4 cast key at the 4 `Params::at_version` sites of p2dev.rs.
mod p2b_key {
    use crate::gpu1to1::p2dev::{can_hold, key_version};
    use zkml_reduction::cast_exact_ref::CastSpec;
    use zkml_reduction::fasr_next::cast_exact::CastInst;
    use zkml_reduction::fasr_next::mlph::MlpH;
    use zkml_reduction::skel::b1p::B1Layer;
    use zkml_reduction::skel::v4sites::site_inst;
    use zkml_verifier::fasr_next::{base_version, cast_kind, STMT_DEV, STMT_V4};

    const NV: usize = 5;
    const NC: usize = 3;
    const H_AN: u32 = 37;
    const SITES: usize = 55;
    /// The mlp.h site (form B1) is never held by the twin, at any key.
    const HELD: usize = 54;
    /// 1 n1_wide, 32 q_roped, 8 k, 8 v, x2, normed, gate, then mlp.h.
    const MLPH: usize = 52;

    /// 4 blocks of 8 cells, as the 55-site layer of harness/tests/v4layer.rs.
    fn h_ints() -> Vec<i128> {
        let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
        let mut v = vec![0i128; 4 << NC];
        for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
            let m = 400i128 << f;
            let s = if n { -1 } else { 1 };
            let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
            for (i, c) in cells.iter().enumerate() {
                v[(b << NC) + i] = if i < 2 { s * c } else { *c };
            }
        }
        v
    }

    /// The 55 sites of 1 layer at statement byte `sv` (order of v4layer.rs).
    fn layer55(sv: u8) -> Vec<CastInst> {
        let s = |kind: u8, inst: u16, f: u32, wf: u32| {
            site_inst(sv, kind, inst, NV, f, wf).unwrap_or_else(|| panic!("site {kind} {inst} refused at byte {sv:#x}"))
        };
        let mut v = vec![s(cast_kind::N1_WIDE, 0, 20, 22)];
        v.extend((0..32).map(|h| s(cast_kind::Q_ROPED, h, 20, 22)));
        v.extend((0..8).map(|g| s(cast_kind::K, g, 20, 22)));
        v.extend((0..8).map(|g| s(cast_kind::V, g, 20, 24)));
        v.push(s(cast_kind::X2, 0, 21, 21));
        v.push(s(cast_kind::NORMED, 0, 22, 22));
        v.push(s(cast_kind::GATE, 0, 33, 30));
        let b1 = B1Layer::build(CastSpec::OCP448, NC, &h_ints()).expect("honest B1");
        let (f_lo, f) = (b1.f_lo(), b1.f());
        let m = MlpH::for_b1(H_AN, NC as u32, f_lo, f).expect("mlp.h form B1");
        v.push(CastInst::mlp_h_v4(0, NV as u32, H_AN, f_lo, f, m));
        v.push(s(cast_kind::MLP_OUT, 0, 21, 40));
        v.push(s(cast_kind::X3, 0, 21, 21));
        assert_eq!(v.len(), SITES);
        v
    }

    /// T0: the helper moves the DEV bytes 0xF4 and 0xF5 only; every other byte is left as it is.
    #[test]
    fn p2b_key_version_moves_the_dev_byte_only() {
        use zkml_verifier::fasr_next::STMT_DEV_C1B;
        assert_eq!((STMT_DEV, STMT_DEV_C1B), (0xF4, 0xF5));
        assert_eq!(key_version(STMT_DEV), STMT_V4);
        assert_eq!(key_version(STMT_DEV_C1B), STMT_V4);
        for b in 0..=255u8 {
            assert_eq!(key_version(b), base_version(b), "byte {b:#x}");
            if b != STMT_DEV && b != STMT_DEV_C1B {
                assert_eq!(key_version(b), b, "P2B_KEY_FAIL: byte {b:#x} must pass through");
            }
        }
    }

    /// T1: `can_hold(inst, 0xF4) == can_hold(inst, 4)` for all 55 sites, with
    /// a positive control (54 held, so "all false" cannot pass) and bytes the
    /// key refuses (0, 1, 5, 6) that must stay refused.
    #[test]
    fn p2b_can_hold_at_the_dev_byte_equals_version_4_for_the_55_sites() {
        for sv in [STMT_V4, STMT_DEV] {
            let sites = layer55(sv);
            let at4: Vec<bool> = sites.iter().map(|i| can_hold(i, STMT_V4)).collect();
            let dev: Vec<bool> = sites.iter().map(|i| can_hold(i, STMT_DEV)).collect();
            let bad: Vec<usize> = (0..SITES).filter(|&i| at4[i] != dev[i]).collect();
            assert!(bad.is_empty(), "P2B_KEY_FAIL: instances at byte {sv:#x}: sites {bad:?} differ");
            let held = at4.iter().filter(|&&h| h).count();
            assert_eq!(held, HELD, "P2B_KEY_FAIL: the control at version 4 holds {held} of {SITES}");
            assert!(!at4[MLPH], "mlp.h (index {MLPH}) is never held");
            for b in [0u8, 1, 5, 6] {
                let n = sites.iter().filter(|i| can_hold(i, b)).count();
                assert_eq!(n, 0, "P2B_KEY_FAIL: byte {b} must hold 0 casts, holds {n}");
            }
        }
        eprintln!("P2B_KEY_CAN_HOLD_PASS sites={SITES} held={HELD} refused_bytes=4 builds=2");
    }

    /// T3: every `Params::at_version(` of p2dev.rs goes through `params_of` with
    /// `key_version(version)` (4 sites: build_cast, twin, can_hold, twin_stashed).
    /// Covers twin_stashed, which no host-free device test reaches. The scan runs
    /// on the compiled-in text; a mutated copy is the failing control.
    #[test]
    fn p2b_every_at_version_call_in_p2dev_takes_the_key_version() {
        const CALL: &str = "Params::at_version(";
        const KEYED: &str = "inst.sat(), key_version(version))?.with_kcap(inst.table.kcap)";
        const VIA: &str = "params_of(inst, ty, version)";
        fn counts(src: &str) -> (usize, usize, usize) {
            (src.matches(CALL).count(), src.matches(KEYED).count(), src.matches(VIA).count())
        }
        let src = include_str!("../p2dev.rs");
        let (calls, keyed, via) = counts(src);
        assert_eq!(calls, 1, "P2B_KEY_FAIL: p2dev.rs has {calls} at_version calls, 1 expected (in params_of)");
        assert_eq!(keyed, calls, "P2B_KEY_FAIL: {keyed} of {calls} calls take key_version(version) + kcap");
        assert_eq!(via, 4, "P2B_KEY_FAIL: p2dev.rs has {via} params_of sites, 4 expected");
        let cut = src.replacen(KEYED, "inst.sat(), version)?.with_kcap(inst.table.kcap)", 1);
        let (c2, k2, _) = counts(&cut);
        assert!(c2 == calls && k2 + 1 == keyed && k2 != c2, "control: the scan must read 1 reverted call");
        eprintln!("P2B_KEY_SCAN_PASS calls={calls} keyed={keyed} via={via} control_reads_revert=1");
    }

    /// Fail-closed scrub: clean `Ok(())` returns on every profile, any scrub
    /// error panics with fixed witness-free text, private text holds no error
    /// code or witness bytes, and the silent-ignore mutant fails the gate.
    #[test]
    fn p2b_scrub_failure_fails_closed_across_profiles_with_fixed_private_text() {
        use crate::gpu1to1::ak3::DevErr;
        use crate::gpu1to1::p2dev::{finish_scrub_at, on_scrub_result, P2_SCRUB_REFUSED};
        use crate::gpu1to1::p2dev_test_hooks as hooks;
        use zkml_verifier::profile::Profile;

        let profiles = [
            Profile::Open,
            Profile::PrivateWeights,
            Profile::PrivatePrompt,
            Profile::PrivatePromptOpen,
        ];
        let errs = [
            DevErr::Cuda { rc: 700, at: "ak3::scrub_failed" },
            DevErr::Cuda { rc: 0x1A2B, at: "ak3::scrub_sync" },
            DevErr::Shape("secret_witness_999"),
        ];

        // 1. Clean scrub returns cleanly on normal drop under all 4 profiles.
        for p in profiles {
            assert_eq!(finish_scrub_at::<DevErr>(p, Ok(())), Ok(()), "clean scrub failed under {}", p.name());
            let r = std::panic::catch_unwind(|| on_scrub_result::<DevErr>(p, Ok(())));
            assert!(r.is_ok(), "clean scrub panicked under {}", p.name());
        }

        // 2. Private profiles return identical fixed text across DevErrs.
        for p in &profiles[1..] {
            let texts: Vec<String> = errs.iter().map(|e| {
                let err = match e {
                    DevErr::Cuda { rc, at } => DevErr::Cuda { rc: *rc, at },
                    DevErr::Shape(s) => DevErr::Shape(s),
                    DevErr::Alloc { bytes, rc } => DevErr::Alloc { bytes: *bytes, rc: *rc },
                };
                finish_scrub_at(*p, Err(err)).expect_err("failed scrub must return Err")
            }).collect();
            for t in &texts {
                assert_eq!(t, &texts[0], "private scrub text varied across error causes under {}", p.name());
                assert!(t.contains(p.name()), "private scrub text missing profile name: {t}");
                assert!(!t.contains("700") && !t.contains("1A2B") && !t.contains("secret_witness"), "leaked err detail: {t}");
                let digits: Vec<char> = t.replace(p.name(), "").chars().filter(|c| c.is_ascii_digit()).collect();
                assert!(digits.iter().all(|&c| c == '2'), "unexpected digit in private scrub text: {t}");
            }
        }

        // 3. Injected scrub failure panics fail closed with exact fixed text.
        let mut caught = 0usize;
        for p in profiles {
            let res = std::panic::catch_unwind(|| {
                on_scrub_result(p, Err(DevErr::Cuda { rc: 700, at: "ak3::scrub_failed" }));
            });
            let payload = res.expect_err("injected scrub failure must panic fail closed");
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert_eq!(msg, P2_SCRUB_REFUSED, "panic text under {} must be exact fixed refusal", p.name());
            assert!(!msg.contains("700") && !msg.contains("ak3"), "panic text must hold no detail: {msg}");
            caught += 1;
        }
        assert_eq!(caught, 4);

        // 4. Positive control: silent-ignore mutant returns Ok (no panic).
        let mut control_caught = 0usize;
        for p in profiles {
            let _g = hooks::set(hooks::SILENT_SCRUB_FAIL);
            let res = std::panic::catch_unwind(|| {
                on_scrub_result(p, Err(DevErr::Cuda { rc: 700, at: "ak3::scrub_failed" }));
            });
            assert!(res.is_ok(), "CONTROL: silent-ignore mutant must return Ok (would violate fail-closed gate)");
            control_caught += 1;
        }
        assert_eq!(control_caught, 4);
        eprintln!("P2B_SCRUB_FAIL_CLOSED_PASS profiles=4 caught={caught} controls={control_caught}");
    }

    /// Wiring check: `DevCasts::scrub` calls `on_scrub_result` without
    /// swallowing `check_scrubs()` via `eprintln!`; reverted copy fails.
    #[test]
    fn p2b_dev_casts_scrub_wires_fail_closed_and_has_no_silent_eprintln() {
        fn check_wiring(src: &str) -> bool {
            let Some(start) = src.find("fn scrub(&mut self)") else { return false };
            let Some(end) = src[start..].find("fn as_any_mut") else { return false };
            let body = &src[start..start + end];
            body.contains("on_scrub_result(zkml_reduction::privacy_profile::active(), i.eng.check_scrubs())")
                && !body.contains("eprintln!")
        }
        let src = include_str!("../p2dev.rs");
        assert!(check_wiring(src), "DevCasts::scrub must call on_scrub_result without swallowing errors");
        let reverted = src.replacen(
            "on_scrub_result(zkml_reduction::privacy_profile::active(), i.eng.check_scrubs());",
            "if let Err(e) = i.eng.check_scrubs() { eprintln!(\"[P2GPU] scrub failed: {e:?}\"); }",
            1,
        );
        assert!(!check_wiring(&reverted), "CONTROL: reverted eprintln scrub must fail the wiring check");
        eprintln!("P2B_SCRUB_WIRING_PASS wired=1 control_caught_revert=1");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// W7E Opus hardening (R3(a), P2-2, P2-3): device M_R arena equality + C2' verifier refusal on flipped word,
// `phase1_dev` guards under `mr_on_dev`, `lie_range_root` with device `M_R`, and epilogue `up_mr` length guard.
// ---------------------------------------------------------------------------------------------------------------------
mod p2_mr_dev {
    use super::BUILD_LOCK;
    use crate::c2p_gpu::{self, GpuCommitment, GpuSeed};
    use crate::gpu1to1::ak3::Eng;
    use crate::gpu1to1::ak3_k3_tests::{exp_claims, honest};
    use crate::gpu1to1::ak3_layer::{check_mr_len, prove_layer_dev, set_epilogue_drop_dev_mr_for_test};
    use crate::gpu1to1::p2dev::build_casts_with_req_mr;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use zkml_reduction::fasr_next::c2p::params::Params as C2pParams;
    use zkml_reduction::fasr_next::c2p::pcs::{Claim as PcsClaim, CommitCfg, Shape as PcsShape, Subcube as PcsSlot};
    use zkml_reduction::fasr_next::c2p_verify::{gf, verify as cv};
    use zkml_reduction::fasr_next::cast_exact::{CastClaim, CastInst, CommitId, LayerStmt, verify_layer};
    use zkml_reduction::fasr_next::exp::ExpLayer;
    use zkml_reduction::fasr_next::field::gl3::Gl3 as C3;
    use zkml_reduction::fasr_next::field::{B, ChallengeField, P, canon, embed_i128};
    use zkml_reduction::fasr_next::fs::Blake3Chain;
    use zkml_reduction::fasr_next::harness::{
        self as hz, CastWitness, Cheat, ExpWitness, P1DevSpec, absorb_p2, phase1, phase1_dev, phase1_x,
    };
    use zkml_reduction::fasr_next::site::{Site, clear_reject, last_reject, mutate};
    use zkml_reduction::skel::c2p_map::layer_map;
    use zkml_reduction::wipe::SecretVec;
    use zkml_verifier::fasr_next::{
        CastParams, CastQuantizer, GRID_OCP448, STMT_V4, TIE_EVEN, TYPE_FP8, WMODE_COMMITTED, WMODE_VIRTUAL, ZERO_Z1,
        cast_kind,
    };

    fn chain_for(field_id: u32, policy: u8) -> Blake3Chain {
        Blake3Chain::new(b"fasr-p2dev-mr-test", policy, field_id, &[7u8; 32])
    }

    fn claims_for<C: ChallengeField>(st: &LayerStmt, wits: &[CastWitness]) -> Vec<CastClaim<C>> {
        st.casts
            .iter()
            .zip(wits)
            .enumerate()
            .map(|(i, (c, w))| {
                let r_out: Vec<C> = (0..c.n() as u64)
                    .map(|j| {
                        let a = (100 + i as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(j.wrapping_mul(0xD1B5_4A32_D192_ED03));
                        let cs: Vec<B> = (0..C::DEGREE as u32).map(|k| B::from(a.rotate_left(17 * k) % P)).collect();
                        C::from_coords(&cs).unwrap()
                    })
                    .collect();
                let val: Vec<C> =
                    w.codes.iter().map(|&k| C::from_base(embed_i128(c.table.rows[k].val as i128))).collect();
                let inv = C::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap();
                CastClaim { y: inv * hz::mle(&val, &r_out), r_out }
            })
            .collect()
    }

    /// Honest 2-cast layer whose casts satisfy `site_ok_at(ver)` (`sat=0` at v4, `sat=1` at v3).
    fn honest_layer(ver: u8) -> (LayerStmt, Vec<CastWitness>) {
        let sat = u8::from(ver != STMT_V4);
        let qz = CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f: 22, saturable: sat };
        let mk = |kind: u8, w_mode: u8| {
            CastInst::new(CastParams { kind, instance: 0, q: qz, wide_frac: qz.f + 2, w_mode, n_vars: 10 })
                .expect("statement")
        };
        let casts = vec![mk(cast_kind::K, WMODE_VIRTUAL), mk(cast_kind::N1_WIDE, WMODE_COMMITTED)];
        assert!(casts.iter().all(|c| c.p.site_ok_at(ver)), "casts must pass site_ok_at({ver})");
        let n = 1usize << 10;
        let wits: Vec<CastWitness> = casts
            .iter()
            .enumerate()
            .map(|(k, inst)| {
                let ws: Vec<i128> =
                    (0..n).map(|x| ((x * 7919 + k * 31) % (1 << 19)) as i128 - (1 << 18)).collect();
                let codes = ws
                    .iter()
                    .map(|&v| inst.table.codes_of(v).first().copied().expect("honest code in table"))
                    .collect();
                CastWitness { w: ws.into_iter().map(embed_i128).collect(), codes, leg_codes: None }
            })
            .collect();
        let st = LayerStmt { layer: 3, rt: 24, policy: 0, casts, reqs: Vec::new(), exp: None, c2p: true, version: ver };
        let _ = canon;
        (st, wits)
    }

    /// Honest 2-cast + 2-head exp layer (`st.c2p == true` requires `st.exp.is_some()`, spec 10.7;
    /// stacked FT at v4 requires tree depth >= LS + 2 = 6, matching `e1_b3::ex6`).
    fn honest_layer_with_exp(ver: u8) -> (LayerStmt, Vec<CastWitness>, ExpWitness) {
        let (mut st, wits) = honest_layer(ver);
        let mut ex = ExpLayer {
            log_s: 7,
            depth: 1,
            lb: 6,
            hb: 6,
            span: 11,
            frac: 3,
            max_d: 1 << 20,
            tab: (0..64u64).map(|j| B::from(1500 - 7 * j)).collect(),
            d: vec![Vec::new(); 2],
        };
        let ew = honest(&mut ex, 11);
        st.exp = Some(ex);
        (st, wits, ew)
    }

    fn to_gf(x: C3) -> gf::E {
        let mut b = [0u8; 24];
        x.write_le(&mut b);
        gf::E::from_bytes(&b).expect("canonical GF(p^3)")
    }

    /// R3(a): arena `M_R` equals host `phase1` count bit-for-bit; C2' opening on
    /// honest device arena verifies, and flipping 1 `M_R` word in the arena moves
    /// the C2' main root and is refused by `c2p_verify::verify_test`.
    #[test]
    fn p2dev_mr_arena_equals_host_and_flipped_word_is_refused_by_c2p_verifier() {
        let _g = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let (st, wits) = honest_layer(STMT_V4);
        let map = layer_map(&st, 3);
        let mr_slot = map.main.find(CommitId::Mr, 0).expect("Mr slot");

        let mut ph_host = phase1(&st, &wits, &[]);
        let host_mr = ph_host.host_cols().mr;
        assert_eq!(host_mr.len(), 1usize << (st.rt + 1));
        assert!(host_mr.iter().copied().sum::<u64>() > 0, "control: host M_R must be nonzero");

        let mut dc = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
            .expect("build_casts_with_req_mr")
            .expect("Some(DevCasts)");
        assert!(dc.mr_part.is_empty(), "mr_on_dev must leave host mr_part empty");
        assert!(dc.dev_ids.contains(&CommitId::Mr), "dev_ids must include CommitId::Mr");
        let (mr_ptr, mr_len) = dc.mr_ptr().expect("mr_ptr");
        assert_eq!(mr_len, host_mr.len());

        // Compare device arena M_R slice bit-for-bit against host M_R.
        let dev_mr = dc
            .eng()
            .copy_dev(mr_ptr, mr_len)
            .expect("copy mr")
            .download_on(dc.eng().stream())
            .expect("download mr");
        assert_eq!(&dev_mr[..mr_len], host_mr, "device arena M_R differs from host M_R");

        // Evaluate CommitId::Mr at a GF(p^3) point `z` while arena is held by `dc`.
        let z: Vec<C3> = (0..mr_slot.log_size as usize)
            .map(|k| C3::from_coords(&[
                zkml_reduction::fasr_next::field::B::from((k as u64) * 3 + 7),
                zkml_reduction::fasr_next::field::B::from((k as u64) * 5 + 11),
                zkml_reduction::fasr_next::field::B::from((k as u64) * 7 + 13),
            ]).expect("coords"))
            .collect();
        let val = dc
            .col_evals(&map, CommitId::Mr, &[0], &z)
            .expect("Mr in dev_ids")
            .expect("col_evals")[0];

        // Commit the honest device arena via C2', open `Mr` at `z`, and verify via `c2p_verify::verify_test`.
        let arena = dc.take_arena().expect("take_arena");
        let shape = PcsShape { log_n: map.main.log_n, log_m: 6 };
        let cfg = CommitCfg { layer: st.layer as u32, oracle: 1, salted: false, zk: false, zk_e: false };
        let seed = GpuSeed::fresh().expect("seed");
        // SAFETY: `arena` holds `1 << map.main.log_n` synced canonical u64 words.
        let com_honest = unsafe { GpuCommitment::commit_device(&seed, arena.ptr(), shape, cfg, &C2pParams::SETTLED) }
            .expect("commit_device honest");
        let root_honest = com_honest.root();

        let pcs_claim = PcsClaim {
            slot: PcsSlot { offset: mr_slot.offset, log_size: mr_slot.log_size },
            point: z.clone(),
            value: val,
        };
        let mut p_tr = chain_for(C3::FIELD_ID, st.policy);
        let proof = c2p_gpu::open(&[&com_honest], &[vec![pcs_claim]], &C2pParams::SETTLED, &mut p_tr).expect("c2p open");

        let v_shape = cv::Shape { log_n: shape.log_n, log_m: shape.log_m, oracle: 1 };
        let v_st = cv::Statement {
            field_id: cv::FIELD_GF3,
            regime: cv::Regime::Unique,
            params: cv::SETTLED,
            layer: st.layer as u32,
            mode: 0,
            shapes: vec![v_shape],
        };
        let v_claim = cv::Claim {
            offset: mr_slot.offset,
            log_size: mr_slot.log_size,
            point: z.iter().copied().map(to_gf).collect(),
            value: to_gf(val),
        };
        let v_com = |root| vec![cv::Commitment { root, log_n: shape.log_n, log_m: shape.log_m, layer: st.layer as u32, oracle: 1, mode: 0 }];

        let mut v_tr = chain_for(C3::FIELD_ID, st.policy);
        cv::verify_test(&mut v_tr, &v_st, &v_st.params, &v_com(root_honest), &[vec![v_claim.clone()]], &proof)
            .expect("honest C2' opening on device M_R arena must verify");

        // Flip 1 word inside the `M_R` slot of the arena, re-commit, and verify root moves + verifier refuses.
        let flipped_word = dev_mr[0] ^ 1;
        let eng = Eng::new().expect("eng");
        let mut arena_bad = eng.copy_dev(arena.ptr(), arena.len()).expect("copy arena");
        let word_buf = eng.upload(&[flipped_word]).expect("upload 1 word");
        // SAFETY: `mr_slot.offset` lies inside `arena_bad`; writing 1 word updates `M_R[0]`.
        let rc = unsafe {
            crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(
                arena_bad.ptr_mut().add(mr_slot.offset as usize),
                word_buf.ptr(),
                1,
                eng.stream().raw(),
            )
        };
        assert_eq!(rc, 0, "flip 1 M_R word rc {rc}");
        eng.stream().sync("flip M_R sync").expect("sync");
        // SAFETY: `arena_bad` holds `1 << map.main.log_n` synced canonical u64 words.
        let com_bad = unsafe { GpuCommitment::commit_device(&seed, arena_bad.ptr(), shape, cfg, &C2pParams::SETTLED) }
            .expect("commit_device flipped");
        let root_bad = com_bad.root();
        assert_ne!(root_bad, root_honest, "flipping 1 M_R word must change the C2' main root");

        // Verifier refuses the honest proof against the flipped commitment root.
        let mut v_tr_bad = chain_for(C3::FIELD_ID, st.policy);
        assert!(
            cv::verify_test(&mut v_tr_bad, &v_st, &v_st.params, &v_com(root_bad), &[vec![v_claim.clone()]], &proof).is_err(),
            "verifier must refuse honest opening against flipped M_R root"
        );
        // Opening the flipped commitment against the honest M_R claim is also refused by the verifier.
        let mut p_tr_bad = chain_for(C3::FIELD_ID, st.policy);
        let pcs_claim_honest = PcsClaim {
            slot: PcsSlot { offset: mr_slot.offset, log_size: mr_slot.log_size },
            point: z,
            value: val,
        };
        let bad_proof = c2p_gpu::open(&[&com_bad], &[vec![pcs_claim_honest]], &C2pParams::SETTLED, &mut p_tr_bad).expect("bad open");
        let mut v_tr_bad2 = chain_for(C3::FIELD_ID, st.policy);
        assert!(
            cv::verify_test(&mut v_tr_bad2, &v_st, &v_st.params, &v_com(root_bad), &[vec![v_claim]], &bad_proof).is_err(),
            "verifier must refuse flipped M_R opening against honest claim"
        );
        eprintln!("P2DEV_MR_ARENA_C2P_PASS mr_len={mr_len}");
    }

    /// R3(a): `phase1_dev` panics by name when `mr_on_dev == true` and either
    /// `mr_part` is non-empty or a cast limb stays on the host; honest `mr_on_dev`
    /// succeeds with empty `hc.mr`.
    #[test]
    fn p2dev_phase1_dev_refuses_host_limb_or_nonempty_mr_part_under_mr_on_dev() {
        let _g = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (st, wits) = honest_layer(STMT_V4);
        let map = layer_map(&st, 3);

        // 1. Non-empty `mr_part` with `mr_on_dev == true` must panic by name.
        let dc1 = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
            .expect("build")
            .expect("Some");
        let spec1 = P1DevSpec {
            skip_cast: dc1.held.clone(),
            mr_part: SecretVec::new(vec![1u64]),
            holder: Box::new(dc1),
        };
        let r1 = catch_unwind(AssertUnwindSafe(|| {
            let _ = phase1_dev(&st, &wits, &[], None, spec1);
        }));
        let m1 = r1.err().expect("non-empty mr_part under mr_on_dev must panic");
        let s1 = m1.downcast_ref::<&str>().copied().or_else(|| m1.downcast_ref::<String>().map(String::as_str)).unwrap_or("");
        assert!(s1.contains("mr_on_dev requires C2' and an empty host mr_part"), "unexpected panic: {s1}");

        // 2. Host cast limb (`skip_cast[1] = false`) with `mr_on_dev == true` must panic by name.
        let dc2 = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
            .expect("build")
            .expect("Some");
        let spec2 = P1DevSpec {
            skip_cast: vec![true, false],
            mr_part: SecretVec::new(Vec::new()),
            holder: Box::new(dc2),
        };
        let r2 = catch_unwind(AssertUnwindSafe(|| {
            let _ = phase1_dev(&st, &wits, &[], None, spec2);
        }));
        let m2 = r2.err().expect("host limb under mr_on_dev must panic");
        let s2 = m2.downcast_ref::<&str>().copied().or_else(|| m2.downcast_ref::<String>().map(String::as_str)).unwrap_or("");
        assert!(s2.contains("mr_on_dev requires every cast and requant limb on device"), "unexpected panic: {s2}");

        // 3. Positive control: all casts held + empty `mr_part` succeeds cleanly.
        let dc3 = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
            .expect("build")
            .expect("Some");
        let spec3 = P1DevSpec {
            skip_cast: dc3.held.clone(),
            mr_part: SecretVec::new(Vec::new()),
            holder: Box::new(dc3),
        };
        let mut ph = phase1_dev(&st, &wits, &[], None, spec3);
        assert!(ph.host_cols().mr.is_empty(), "control: mr_on_dev leaves host mr empty");
        eprintln!("P2DEV_MR_PHASE1_GUARD_PASS");
    }

    /// P2-2: `lie_range_root` with device-resident `M_R` (empty host `hc.mr` and
    /// empty host `hc.limbs`) returns `E1B3_V4_NO_FT_FORGER` at v4 without panicking,
    /// and reaches `verify_layer` refusal cleanly at v3 (with honest control accepted).
    #[test]
    fn p2dev_lie_range_root_with_dev_mr_refuses_v4_and_reaches_verifier_at_v3() {
        let _g = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let build_ph_dev = |ver: u8| {
            let (st, wits, ew) = honest_layer_with_exp(ver);
            let map = layer_map(&st, 3);
            let ph_host = phase1_x(&st, &wits, &[], Some(&ew));
            let dc = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
                .expect("build")
                .expect("Some");
            let spec = P1DevSpec {
                skip_cast: dc.held.clone(),
                mr_part: SecretVec::new(Vec::new()),
                holder: Box::new(dc),
            };
            let mut ph_dev = phase1_dev(&st, &wits, &[], Some(&ew), spec);
            assert!(ph_dev.host_cols().mr.is_empty());
            // Share host Phase-1 oracle commitments so `verify_layer` can verify openings cleanly.
            ph_dev.oracle = ph_host.oracle.clone();
            (st, wits, ew, ph_host, ph_dev)
        };

        // 1. At v4: `lie_range_root` returns `E1B3_V4_NO_FT_FORGER` (never panics on empty `hc.mr`).
        {
            let (st, wits, ew, ph_host, mut ph_dev) = build_ph_dev(STMT_V4);
            let claims = claims_for::<C3>(&st, &wits);
            let rclaims: Vec<CastClaim<C3>> = Vec::new();
            let eclaims = exp_claims::<C3>(st.exp.as_ref().unwrap(), &ew);
            let mut ch = chain_for(C3::FIELD_ID, st.policy);
            absorb_p2(&st, &ph_host, &mut ch);
            let mut eng = Eng::new().expect("eng");
            let err = prove_layer_dev(
                &mut eng,
                &st,
                &mut ph_dev,
                &wits,
                &[],
                Some(&ew),
                &claims,
                &rclaims,
                &eclaims,
                Cheat { lie_range_root: true, ..Cheat::default() },
                &mut ch,
            )
            .err()
            .expect("v4 lie_range_root must return Err");
            assert!(err.contains("E1B3_V4_NO_FT_FORGER"), "unexpected v4 err: {err}");
        }

        // 2. At v3 (unstacked FT): honest proof verifies; `lie_range_root` reaches verifier and is refused.
        {
            let (st, wits, ew, ph_host, mut ph_dev_ok) = build_ph_dev(3);
            let claims = claims_for::<C3>(&st, &wits);
            let rclaims: Vec<CastClaim<C3>> = Vec::new();
            let eclaims = exp_claims::<C3>(st.exp.as_ref().unwrap(), &ew);
            let mut pch = chain_for(C3::FIELD_ID, st.policy);
            absorb_p2(&st, &ph_host, &mut pch);
            let mut eng = Eng::new().expect("eng");
            let proof_ok = prove_layer_dev(
                &mut eng,
                &st,
                &mut ph_dev_ok,
                &wits,
                &[],
                Some(&ew),
                &claims,
                &rclaims,
                &eclaims,
                Cheat::default(),
                &mut pch,
            )
            .expect("honest v3 dev_mr prove");
            let mut vch = chain_for(C3::FIELD_ID, st.policy);
            absorb_p2(&st, &ph_host, &mut vch);
            clear_reject();
            let _off = mutate(Site::StmtVerForm);
            assert!(
                verify_layer(&st, &claims, &rclaims, &eclaims, &proof_ok, &mut vch, &mut ph_dev_ok.oracle.clone()).is_some(),
                "control: honest v3 dev_mr proof must verify (reject={:?})",
                last_reject()
            );
            drop(_off);

            let (st2, wits2, ew2, ph_host2, mut ph_dev_lie) = build_ph_dev(3);
            let claims2 = claims_for::<C3>(&st2, &wits2);
            let rclaims2: Vec<CastClaim<C3>> = Vec::new();
            let eclaims2 = exp_claims::<C3>(st2.exp.as_ref().unwrap(), &ew2);
            let mut pch2 = chain_for(C3::FIELD_ID, st2.policy);
            absorb_p2(&st2, &ph_host2, &mut pch2);
            let mut eng2 = Eng::new().expect("eng2");
            let proof_lie = prove_layer_dev(
                &mut eng2,
                &st2,
                &mut ph_dev_lie,
                &wits2,
                &[],
                Some(&ew2),
                &claims2,
                &rclaims2,
                &eclaims2,
                Cheat { lie_range_root: true, ..Cheat::default() },
                &mut pch2,
            )
            .expect("forged v3 dev_mr prove must reach verifier without panicking");
            let mut vch2 = chain_for(C3::FIELD_ID, st2.policy);
            absorb_p2(&st2, &ph_host2, &mut vch2);
            clear_reject();
            let _off2 = mutate(Site::StmtVerForm);
            assert!(
                verify_layer(&st2, &claims2, &rclaims2, &eclaims2, &proof_lie, &mut vch2, &mut ph_dev_lie.oracle.clone()).is_none(),
                "verifier must refuse lie_range_root forged with device M_R"
            );
            let rej = last_reject();
            assert!(rej.is_some() && rej != Some(Site::StmtVerForm), "expected non-StmtVerForm refusal, got {rej:?}");
        }
        eprintln!("P2DEV_LIE_RANGE_ROOT_DEV_MR_PASS");
    }

    struct ResetDropDevMr(bool);
    impl Drop for ResetDropDevMr {
        fn drop(&mut self) {
            set_epilogue_drop_dev_mr_for_test(self.0);
        }
    }

    /// P2-3: epilogue `up_mr` length guard refuses mismatched host `M_R` lengths
    /// cleanly (unit + real runtime epilogue refusal on both v4/E1 and v3/fill
    /// arms when `dev_mr` is dropped under `mr_on_dev`, plus source-wiring revert
    /// controls), while honest v4 `prove_layer_dev` with `mr_on_dev == true` verifies.
    #[test]
    fn p2dev_epilogue_up_mr_length_guard_refuses_mismatch() {
        let _g = BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::hooks();
        let want = 1usize << 25;
        assert!(check_mr_len(want, want).is_ok());
        let e0 = check_mr_len(0, want).err().expect("empty M_R must refuse");
        assert!(e0.contains("epilogue M_R length 0 !="), "unexpected err: {e0}");
        let es = check_mr_len(want - 1, want).err().expect("short M_R must refuse");
        assert!(es.contains("epilogue M_R length"), "unexpected err: {es}");

        // 1. Source-wiring control (form of TP2:760-776): both epilogue RangeTab
        //    arms call `up_mr(mr, n)?` (zero `up(mr)`), and `up_mr` calls `check_mr_len`.
        fn check_up_mr_wiring(body: &str) -> bool {
            body.contains("check_mr_len(v.len(), want)?;")
                && body.matches("up_mr(mr, n)?").count() == 2
                && !body.contains("up(mr)")
        }
        let src = include_str!("../ak3_layer.rs");
        let prod = src.split("#[cfg(test)]\nmod range_tab_tests").next().expect("prod body");
        let start = prod.find("let up_mr =").expect("up_mr def");
        let epi = &prod[start..];
        assert!(check_up_mr_wiring(epi), "both epilogue RangeTab arms must wire up_mr -> check_mr_len");
        // Reverted-call controls: reverting either arm to `up(mr)` or removing `check_mr_len` fails.
        let rev_arm1 = epi.replacen("up_mr(mr, n)?", "up(mr)?", 1);
        assert!(!check_up_mr_wiring(&rev_arm1), "control: reverting arm 1 to up(mr) must fail wiring check");
        let second_pos = epi.rfind("up_mr(mr, n)?").expect("second up_mr");
        let mut rev_arm2 = String::with_capacity(epi.len());
        rev_arm2.push_str(&epi[..second_pos]);
        rev_arm2.push_str("up(mr)?");
        rev_arm2.push_str(&epi[second_pos + "up_mr(mr, n)?".len()..]);
        assert!(!check_up_mr_wiring(&rev_arm2), "control: reverting arm 2 to up(mr) must fail wiring check");
        let rev_chk = epi.replacen("check_mr_len(v.len(), want)?;", "", 1);
        assert!(!check_up_mr_wiring(&rev_chk), "control: removing check_mr_len must fail wiring check");

        // 2. Runtime wiring failing controls: drop `dev_mr` at epilogue under `mr_on_dev`
        //    (empty host `hc.mr`) on BOTH v4 (E1 arm) and v3 (non-E1 fill arm).
        for ver in [STMT_V4, 3u8] {
            let (st, wits, ew) = honest_layer_with_exp(ver);
            let map = layer_map(&st, 3);
            let ph_host = phase1_x(&st, &wits, &[], Some(&ew));
            let dc = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
                .expect("build")
                .expect("Some");
            let spec = P1DevSpec {
                skip_cast: dc.held.clone(),
                mr_part: SecretVec::new(Vec::new()),
                holder: Box::new(dc),
            };
            let mut ph_dev = phase1_dev(&st, &wits, &[], Some(&ew), spec);
            assert!(ph_dev.host_cols().mr.is_empty());
            ph_dev.oracle = ph_host.oracle.clone();
            let claims = claims_for::<C3>(&st, &wits);
            let rclaims: Vec<CastClaim<C3>> = Vec::new();
            let eclaims = exp_claims::<C3>(st.exp.as_ref().unwrap(), &ew);
            let mut pch = chain_for(C3::FIELD_ID, st.policy);
            absorb_p2(&st, &ph_host, &mut pch);
            let mut eng = Eng::new().expect("eng");
            let err = {
                let _reset = ResetDropDevMr(set_epilogue_drop_dev_mr_for_test(true));
                prove_layer_dev(
                    &mut eng,
                    &st,
                    &mut ph_dev,
                    &wits,
                    &[],
                    Some(&ew),
                    &claims,
                    &rclaims,
                    &eclaims,
                    Cheat::default(),
                    &mut pch,
                )
            }
            .err()
            .expect("dropping dev_mr at epilogue with empty host M_R must refuse");
            assert!(
                err.contains(&format!("epilogue M_R length 0 != {want}")),
                "ver {ver}: expected epilogue M_R length refusal, got: {err}"
            );
        }

        // 3. Positive control: end-to-end honest v4 proof with `mr_on_dev == true` verifies.
        let (st, wits, ew) = honest_layer_with_exp(STMT_V4);
        let map = layer_map(&st, 3);
        let ph_host = phase1_x(&st, &wits, &[], Some(&ew));
        let dc = build_casts_with_req_mr(&st, &wits, &map, map.main.log_n, st.stmt_version(), true, &[], true)
            .expect("build")
            .expect("Some");
        let spec = P1DevSpec {
            skip_cast: dc.held.clone(),
            mr_part: SecretVec::new(Vec::new()),
            holder: Box::new(dc),
        };
        let mut ph_dev = phase1_dev(&st, &wits, &[], Some(&ew), spec);
        ph_dev.oracle = ph_host.oracle.clone();
        let claims = claims_for::<C3>(&st, &wits);
        let rclaims: Vec<CastClaim<C3>> = Vec::new();
        let eclaims = exp_claims::<C3>(st.exp.as_ref().unwrap(), &ew);
        let mut pch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(&st, &ph_host, &mut pch);
        let mut eng = Eng::new().expect("eng");
        let proof = prove_layer_dev(&mut eng, &st, &mut ph_dev, &wits, &[], Some(&ew), &claims, &rclaims, &eclaims, Cheat::default(), &mut pch)
            .expect("honest v4 dev_mr prove");
        let mut vch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(&st, &ph_host, &mut vch);
        clear_reject();
        let _off = mutate(Site::StmtVerForm);
        assert!(
            verify_layer(&st, &claims, &rclaims, &eclaims, &proof, &mut vch, &mut ph_dev.oracle.clone()).is_some(),
            "honest v4 dev_mr proof must verify (reject={:?})",
            last_reject()
        );
        eprintln!("P2DEV_EPILOGUE_MR_GUARD_PASS");
    }
}
