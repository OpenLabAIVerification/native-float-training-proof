#![cfg(test)]
//! A5: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case: twin (device) == model == pin (flag off), proof, claim, `extra`
//! and transcript digest. The case tables are `model::a5::cases`.

/// The case families run by every test; `a5_gk_edges` also runs `edges::a5`.
const CASES: &[&str] = &["slots", "claims", "collapsed", "l15_edges"];

#[cfg(feature = "cuda_kernels")]
mod run {
    use crate::gpu1to1::a5;
    use crate::gpu1to1::core::{B, E};
    use crate::gpu1to1::flags::{self, Wp};
    use crate::gpu1to1::model::a5::{self as model, cases::*};
    use crate::gpu_pipeline::GpuPipeline;
    use crate::matmul::EvalClaim;
    use crate::stark::attn::ext::BatchTwoProofExt;
    use crate::transcript::Transcript;

    fn pin<T>(f: impl FnOnce() -> T) -> T {
        let mut out = None;
        flags::with(Wp::A5, false, || out = Some(f()));
        out.expect("pin ran")
    }

    fn same2(a: &BatchTwoProofExt, b: &BatchTwoProofExt) -> bool {
        a.sumcheck.round_polys == b.sumcheck.round_polys && a.f_final == b.f_final
    }

    fn arm(fail_at: u32) {
        a5::fault::reset_steps();
        a5::fault::FAIL_AT.with(|c| c.set(fail_at));
    }

    /// `true` when the twin answered (`false`: it gave up before the commit).
    fn check_claim(name: &str, got: Option<(EvalClaim<E>, Vec<u8>)>, want: (EvalClaim<E>, Vec<u8>), d0: [u8; 32], dt: [u8; 32], dp: [u8; 32]) -> bool {
        match got {
            None => {
                assert_eq!(dt, d0, "{name}: twin gave up after a transcript write");
                false
            }
            Some((c, _)) => {
                assert_eq!((c.point, c.value), (want.0.point, want.0.value), "{name}: claim");
                assert_eq!(dt, dp, "{name}: digest");
                true
            }
        }
    }

    pub fn slots(big: bool, fail_at: u32) -> usize {
        let mut n = 0;
        for (i, cs) in slot_cases(big).iter().enumerate() {
            let r = &mut rng(0xA5_0000 + i as u64);
            let f = vec_b(1 << cs.n_vars, r);
            let claims = slot_claims(&f, cs.n_vars, cs.nsv, &cs.lay, r);
            let mut tp = Transcript::new(b"a5-slot");
            let (cp, pp) = pin(|| crate::stark::attn::ext::prove_batch_slots_ext(&f, cs.n_vars, cs.nsv, &claims, &mut tp));
            let mut tm = Transcript::new(b"a5-slot");
            let (_cm, pm) = model::batch_slots(&f, cs.n_vars, cs.nsv, &claims, &mut tm).expect("model");
            assert!(same2(&pp, &pm), "{}: model proof", cs.name);
            let mut td = Transcript::new(b"a5-slot");
            let d0 = td.digest();
            arm(fail_at);
            let got = a5::hook_batch_slots(&f, cs.n_vars, cs.nsv, &claims, &mut td);
            arm(0);
            if let Some((_, pd)) = &got {
                assert!(same2(&pp, pd), "{} fail_at={fail_at}: device proof", cs.name);
            }
            let got = got.map(|(c, _)| (c, Vec::new()));
            if check_claim(cs.name, got, (cp, Vec::new()), d0, td.digest(), tp.digest()) {
                n += 1;
            }
        }
        n
    }

    /// How the `buf` of H28 is held.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Buf {
        Dev,
        Host,
        LazyDev,
        LazyAbsent,
    }
    pub const BUFS: [Buf; 4] = [Buf::Dev, Buf::Host, Buf::LazyDev, Buf::LazyAbsent];

    /// Builds `buf` in the asked form; `transpose_resident(.., 1, n)` copies.
    fn make_buf(p: &mut GpuPipeline, kind: Buf, buf: &[B]) -> crate::gpu_pipeline::DeviceResident<B> {
        let n = buf.len();
        let dev = p.upload_base(buf);
        let d = match kind {
            Buf::Dev => dev,
            Buf::Host => p.transpose_resident(&dev, 1, n),
            Buf::LazyDev => {
                p.set_lazy_mirror(true);
                p.transpose_resident(&dev, 1, n)
            }
            Buf::LazyAbsent => {
                let h = p.transpose_resident(&dev, 1, n);
                p.set_lazy_mirror(true);
                p.transpose_resident(&h, 1, n)
            }
        };
        let want = match kind {
            Buf::Dev => (true, false),
            Buf::Host => (false, false),
            Buf::LazyDev => (true, true),
            Buf::LazyAbsent => (false, true),
        };
        assert_eq!((d.on_device(), d.is_absent()), want, "{kind:?}: buffer form");
        d
    }

    pub fn claims(big: bool, fail_at: u32) -> usize {
        BUFS.iter().map(|&k| claims_buf(big, fail_at, k)).sum()
    }

    pub fn claims_buf(big: bool, fail_at: u32, kind: Buf) -> usize {
        let mut n = 0;
        for (i, cs) in claims_cases(big).iter().enumerate() {
            let r = &mut rng(0xA5_1000 + i as u64);
            let buf = vec_b(1 << cs.n_vars, r);
            let claims = claims_points(&buf, cs, r);
            let mut p = GpuPipeline::new();
            let dev = make_buf(&mut p, kind, &buf);
            let mut tp = Transcript::new(b"a5-claims");
            let (cp, pp) = pin(|| crate::resident::reduce::batch_claims(&mut p, &dev, cs.n_vars, &claims, &mut tp));
            let mut tm = Transcript::new(b"a5-claims");
            let (_cm, pm) = model::batch_claims(&buf, cs.n_vars, &claims, &mut tm).expect("model");
            assert_eq!(pp.sumcheck.round_polys, pm.sumcheck.round_polys, "{}: model proof", cs.name);
            let mut td = Transcript::new(b"a5-claims");
            let d0 = td.digest();
            arm(fail_at);
            let got = a5::hook_batch_claims(&mut p, &dev, cs.n_vars, &claims, &mut td);
            arm(0);
            if let Some((_, pd)) = &got {
                assert_eq!(pp.sumcheck.round_polys, pd.sumcheck.round_polys, "{} fail_at={fail_at}: device proof", cs.name);
                assert_eq!(pp.f_final, pd.f_final, "{}: final", cs.name);
            }
            let got = got.map(|(c, _)| (c, Vec::new()));
            if check_claim(cs.name, got, (cp, Vec::new()), d0, td.digest(), tp.digest()) {
                n += 1;
            }
        }
        n
    }

    pub fn collapsed(big: bool, fail_at: u32) -> usize {
        let mut n = 0;
        for (i, cc) in coll_cases(big).iter().enumerate() {
            let r = &mut rng(0xA5_2000 + i as u64);
            let (cols, claims, nv) = coll_fixture(cc, r);
            let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
            let mut tp = Transcript::new(b"a5-coll");
            let (cp, pp, ep) =
                pin(|| crate::stark::attn::ext::prove_batch_slots_collapsed_ext(&refs, cc.n, cc.nsv, nv, &claims, &mut tp));
            let mut tm = Transcript::new(b"a5-coll");
            let (_cm, pm, em) = model::batch_slots_collapsed(&refs, cc.n, cc.nsv, nv, &claims, &mut tm).expect("model");
            assert!(same2(&pp, &pm) && ep == em, "{}: model", cc.name);
            let mut td = Transcript::new(b"a5-coll");
            let d0 = td.digest();
            arm(fail_at);
            let got = a5::hook_batch_slots_collapsed(&refs, cc.n, cc.nsv, nv, &claims, &mut td);
            arm(0);
            if let Some((_, pd, ed)) = &got {
                assert!(same2(&pp, pd), "{} fail_at={fail_at}: device proof", cc.name);
                assert_eq!(&ep, ed, "{} fail_at={fail_at}: extra", cc.name);
            }
            let got = got.map(|(c, _, _)| (c, Vec::new()));
            if check_claim(cc.name, got, (cp, Vec::new()), d0, td.digest(), tp.digest()) {
                n += 1;
            }
        }
        n
    }

    /// Refusals (and the refused layout): `None`, digest unchanged.
    pub fn refusals() -> usize {
        let r = &mut rng(7);
        let f = vec_b(1 << 5, r);
        let good = slot_claims(&f, 5, 2, &[(0, 1)], r);
        let mut bad = Vec::new();
        let mut two = good.clone();
        two[0].point[4] = E::from(2u64);
        bad.push(two);
        let mut c1 = good.clone();
        c1[0].point[3] = E::new(B::from(1u64), B::from(1u64));
        bad.push(c1);
        let mut ar = good.clone();
        ar[0].point.pop();
        bad.push(ar);
        for cl in &bad {
            let mut t = Transcript::new(b"a5-ref");
            let d0 = t.digest();
            assert!(a5::hook_batch_slots(&f, 5, 2, cl, &mut t).is_none(), "refusal answered");
            assert_eq!(d0, t.digest(), "refusal moved the digest");
        }
        let cc = &coll_cases(false)[1];
        let (cols, mut claims, nv) = coll_fixture(cc, r);
        claims[0].point[cc.n] = E::from(3u64);
        let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut t = Transcript::new(b"a5-ref");
        let d0 = t.digest();
        assert!(a5::hook_batch_slots_collapsed(&refs, cc.n, cc.nsv, nv, &claims, &mut t).is_none());
        assert_eq!(d0, t.digest());
        bad.len() + 1
    }

    use crate::gpu1to1::edges::{a5 as l15, prior_transcript};

    fn silent<R>(f: impl FnOnce() -> R) -> Option<R> {
        let h = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok();
        std::panic::set_hook(h);
        r
    }

    /// The pin with A5 off; `None` when it panics (a refused input).
    fn pin_or_panic<T>(f: impl FnOnce() -> T) -> Option<T> {
        let mut out = None;
        flags::with(Wp::A5, false, || out = silent(f));
        out
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Out {
        Answered,
        Refused,
        GaveUp,
    }

    /// One edge case: twin == model == pin; a refusal is None, Err and a panic.
    fn l15_case(cs: &l15::Case) -> Out {
        let name = cs.name.as_str();
        match &cs.kind {
            l15::Kind::Slots(s) => {
                let (f, claims, nv, nsv) = (s.f_b(), s.claims(), s.n_vars, s.n_slot_vars);
                let mut tp = s.transcript();
                let want =
                    pin_or_panic(|| crate::stark::attn::ext::prove_batch_slots_ext(&f, nv, nsv, &claims, &mut tp));
                assert_eq!(want.is_none(), s.expect_refusal(), "{name}: pin vs the edge class");
                let model = model::batch_slots(&f, nv, nsv, &claims, &mut s.transcript());
                let mut td = s.transcript();
                let d0 = td.digest();
                let got = a5::hook_batch_slots(&f, nv, nsv, &claims, &mut td);
                match (got, want, model) {
                    (None, None, Err(_)) => {
                        assert_eq!(td.digest(), d0, "{name}: refusal moved the digest");
                        Out::Refused
                    }
                    (Some((cd, pd)), Some((cp, pp)), Ok((cm, pm))) => {
                        assert!(same2(&pp, &pm) && same2(&pp, &pd), "{name}: proof");
                        assert_eq!((&cd.point, cd.value), (&cp.point, cp.value), "{name}: claim");
                        assert_eq!((&cm.point, cm.value), (&cp.point, cp.value), "{name}: model claim");
                        assert_eq!(td.digest(), tp.digest(), "{name}: digest");
                        Out::Answered
                    }
                    (g, w, m) => panic!("{name}: twin {} pin {} model {}", g.is_some(), w.is_some(), m.is_ok()),
                }
            }
            l15::Kind::Collapsed(c) => {
                let (cols, claims, nv) = (c.cols_b(), c.claims(), c.nv());
                let refs: Vec<&[B]> = cols.iter().map(|x| x.as_slice()).collect();
                let tr = || prior_transcript(c.seed, 2);
                let (n, nsv) = (c.n, c.n_slot_vars);
                let mut tp = tr();
                let want = pin_or_panic(|| {
                    crate::stark::attn::ext::prove_batch_slots_collapsed_ext(&refs, n, nsv, nv, &claims, &mut tp)
                });
                assert_eq!(want.is_none(), !c.layout_is_some(), "{name}: pin vs slot_layout");
                let model = model::batch_slots_collapsed(&refs, n, nsv, nv, &claims, &mut tr());
                let mut td = tr();
                let d0 = td.digest();
                let got = a5::hook_batch_slots_collapsed(&refs, n, nsv, nv, &claims, &mut td);
                match (got, want, model) {
                    (None, None, Err(_)) => {
                        assert_eq!(td.digest(), d0, "{name}: refusal moved the digest");
                        Out::Refused
                    }
                    (Some((cd, pd, ed)), Some((cp, pp, ep)), Ok((cm, pm, em))) => {
                        assert!(same2(&pp, &pm) && same2(&pp, &pd), "{name}: proof");
                        assert!(ep == em && ep == ed, "{name}: extra");
                        assert_eq!((&cd.point, cd.value), (&cp.point, cp.value), "{name}: claim");
                        assert_eq!((&cm.point, cm.value), (&cp.point, cp.value), "{name}: model claim");
                        assert_eq!(td.digest(), tp.digest(), "{name}: digest");
                        Out::Answered
                    }
                    (g, w, m) => panic!("{name}: twin {} pin {} model {}", g.is_some(), w.is_some(), m.is_ok()),
                }
            }
            l15::Kind::Batch(b) => {
                let (buf, claims, nv) = (b.f_b(), b.claims_e(), b.n_vars);
                let kind = match b.buf {
                    l15::BufKind::Device => Buf::Dev,
                    l15::BufKind::Host => Buf::Host,
                    l15::BufKind::LazyAbsent => Buf::LazyAbsent,
                };
                let tr = || prior_transcript(b.seed, 2);
                let mut p = GpuPipeline::new();
                let dev = make_buf(&mut p, kind, &buf);
                let mut tp = tr();
                let (cp, pp) = pin(|| crate::resident::reduce::batch_claims(&mut p, &dev, nv, &claims, &mut tp));
                let (cm, pm) = model::batch_claims(&buf, nv, &claims, &mut tr()).expect("model");
                assert_eq!(pp.sumcheck.round_polys, pm.sumcheck.round_polys, "{name}: model proof");
                assert_eq!((&cm.point, cm.value), (&cp.point, cp.value), "{name}: model claim");
                let mut td = tr();
                let d0 = td.digest();
                match a5::hook_batch_claims(&mut p, &dev, nv, &claims, &mut td) {
                    None => {
                        assert_eq!(kind, Buf::LazyAbsent, "{name}: the twin gave up");
                        assert_eq!(td.digest(), d0, "{name}: give-up moved the digest");
                        Out::GaveUp
                    }
                    Some((cd, pd)) => {
                        assert_ne!(kind, Buf::LazyAbsent, "{name}: answered with no handle");
                        assert_eq!(pp.sumcheck.round_polys, pd.sumcheck.round_polys, "{name}: device proof");
                        assert_eq!(pp.f_final, pd.f_final, "{name}: final");
                        assert_eq!((&cd.point, cd.value), (&cp.point, cp.value), "{name}: claim");
                        assert_eq!(td.digest(), tp.digest(), "{name}: digest");
                        Out::Answered
                    }
                }
            }
        }
    }

    /// `edges::a5` (`big` adds box cases): (answered, refused, gave_up).
    pub fn l15_edges(big: bool) -> (usize, usize, usize) {
        let mut cases = l15::cases();
        if big {
            cases.extend(l15::big_cases());
        }
        cases.iter().map(l15_case).fold((0, 0, 0), |(a, r, g), o| match o {
            Out::Answered => (a + 1, r, g),
            Out::Refused => (a, r + 1, g),
            Out::GaveUp => (a, r, g + 1),
        })
    }

    pub fn case_counts(big: bool) -> (usize, usize, usize) {
        (slot_cases(big).len(), claims_cases(big).len(), coll_cases(big).len())
    }

    pub fn device_of(key: &str) -> (u64, u64) {
        crate::gpu_dispatch::snapshot()
            .into_iter()
            .find(|(k, _)| *k == key)
            .map_or((0, 0), |(_, c)| (c.device, c.launch_failed))
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a5_gk_edges() {
    assert!(!CASES.is_empty(), "a5: no G-K edge cases yet (day-0 stub)");
    let (s, c, d) = (run::slots(true, 0), run::claims(true, 0), run::collapsed(true, 0));
    let r = run::refusals();
    let per: Vec<usize> = run::BUFS.iter().map(|&k| run::claims_buf(true, 0, k)).collect();
    eprintln!("[A5-GK] edges slots={s} claims={c} collapsed={d} refusals={r} claims_by_buf={per:?}");
    let (ns, nc, nd) = run::case_counts(true);
    assert_eq!((s, per[0], d), (ns, nc, nd), "a twin gave up on an edge case");
    assert_eq!(c, 3 * nc, "claims answered over the 4 buf forms");
    assert!(per[0] > 0 && per[0] == per[1] && per[1] == per[2], "dev, host, lazy-dev buf");
    assert_eq!(per[3], 0, "a lazy buffer with no handle must give up before the commit");
    let keys = ["sub.1to1.a5.slots", "sub.1to1.a5.dispatch", "sub.1to1.a5.batch", "sub.1to1.k3.sc2"];
    let before = keys.map(run::device_of);
    let (la, lr, lg) = run::l15_edges(true);
    let after = keys.map(run::device_of);
    eprintln!("[A5-GK] l15 answered={la} refused={lr} gave_up={lg}");
    assert!(la > 0 && lr > 0 && lg > 0, "L15 edge classes missing");
    for (i, k) in keys.iter().enumerate() {
        assert!(after[i].0 > before[i].0, "{k}: L15 edges left the device count unchanged");
    }
    // Only lazy no-handle buffers fall back (a5.batch, before the commit).
    let lf: Vec<u64> = (0..4).map(|i| after[i].1 - before[i].1).collect();
    assert_eq!(lf, vec![0, 0, lg as u64, 0], "launch_failed on {keys:?}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a5_gk_fallback() {
    assert!(!CASES.is_empty(), "a5: no G-K fallback cases yet (day-0 stub)");
    let before = ["sub.1to1.a5.slots", "sub.1to1.a5.batch", "sub.1to1.a5.dispatch"].map(run::device_of);
    let mut answered = 0;
    for k in 1..=32u32 {
        answered += run::slots(false, k) + run::claims(false, k) + run::collapsed(false, k);
    }
    let after = ["sub.1to1.a5.slots", "sub.1to1.a5.batch", "sub.1to1.a5.dispatch"].map(run::device_of);
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        assert!(a.1 > b.1, "key {i}: a forced DevErr left no launch_failed");
    }
    // K3 faults before and after its first fs: the twin must still answer.
    use crate::gpu1to1::k3::{set_fault, Fault};
    let mut k3_answered = 0;
    let mut resumed = Vec::new();
    for f in [Fault::Upload, Fault::Launch(1), Fault::Launch(3), Fault::Timeout(2), Fault::Launch(9)] {
        crate::gpu1to1::a5::fault::RESUMED.with(|c| c.set(0));
        set_fault(Some(f));
        k3_answered += run::slots(false, 0) + run::claims(false, 0) + run::collapsed(false, 0);
        set_fault(None);
        resumed.push(crate::gpu1to1::a5::fault::RESUMED.with(|c| c.get()));
    }
    // Upload fails before any fs; Launch(1), Launch(3), Timeout(2) after it.
    assert_eq!(resumed[0], 0, "an upload fault took the resume path");
    assert!(resumed[1] > 0 && resumed[2] > 0 && resumed[3] > 0, "no host resume ran: {resumed:?}");
    let full = 5 * (run::slots(false, 0) + run::claims(false, 0) + run::collapsed(false, 0));
    assert_eq!(k3_answered, full, "a K3 fault made a twin give up");
    eprintln!("[A5-GK] fallback sweeps=32 answered={answered} k3_faults=5 answered={k3_answered} resumed={resumed:?}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a5_census_fires() {
    assert!(!CASES.is_empty(), "a5: no census case yet (day-0 stub)");
    let keys = ["sub.1to1.a5.slots", "sub.1to1.a5.batch", "sub.1to1.a5.dispatch"];
    let before = keys.map(run::device_of);
    // A lazy no-handle buf is a real fallback, so the clean run leaves it out.
    let _ = (run::slots(false, 0), run::claims_buf(false, 0, run::Buf::Dev), run::collapsed(false, 0));
    let after = keys.map(run::device_of);
    for (k, (b, a)) in keys.iter().zip(before.iter().zip(&after)) {
        assert!(a.0 > b.0, "{k}: device count did not grow");
        assert_eq!(a.1, b.1, "{k}: a clean run recorded launch_failed");
    }
}
