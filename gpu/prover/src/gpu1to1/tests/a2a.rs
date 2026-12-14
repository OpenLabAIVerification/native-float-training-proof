#![cfg(test)]
//! A2A: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case: device == model == pin, element by element, on the witness
//! columns and the exception list; refusals equal.

use crate::committed_cast_lean as ccl;
use crate::fp8::Fp8;
use crate::gpu1to1::a2a;
use crate::gpu1to1::core::{DevErr, B};
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::model::a2a as m;
use crate::gpu1to1::model::a2a::fixture::*;
use crate::gpu_ref_models::to_u64;
use zkml_reduction::dyadic::Dyadic;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// An honest buffer of `n` elements (every code first, then random).
    Honest,
    /// 300 honest elements, then each `fixture::edits` edge at index 17.
    Edits,
    /// Exceptions: none, at 0, at n - 1, across chunk borders, all.
    Exceptions,
    /// One non-canonical target struct (exp 16, then mantissa 8).
    NonCanonical,
    /// A layout with another slot count: the twin refuses, the pin runs.
    OutOfLane,
    /// Round-0 kernels: message and the 3 folds == pin
    /// `stacked_round0` on a fresh transcript, with planted exceptions.
    Zc0,
    /// The H23 twin: tuple and transcript == pin `prove3_ext_stacked`.
    Zc,
    /// An honest buffer on OCP448 (`t = 448 2^f`), then the NaN code edits.
    Ocp448,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    frac: u32,
    range_bits: u32,
    bound_w: bool,
    n: usize,
    kind: Kind,
}

const fn c(name: &'static str, frac: u32, range_bits: u32, bound_w: bool, n: usize, kind: Kind) -> Case {
    Case { name, frac, range_bits, bound_w, n, kind }
}

/// The cases (`edges::a2a` adds its own).
const CASES: &[Case] = &[
    c("f10 direct n1", 10, 16, true, 1, Kind::Honest),
    c("f10 direct n3", 10, 16, true, 3, Kind::Honest),
    c("f10 direct 1 chunk + 5", 10, 16, true, (1 << 14) + 5, Kind::Honest),
    c("f11 limbed 4 chunks", 11, 16, true, 1 << 16, Kind::Honest),
    c("f22 limbed 2^20", 22, 16, true, 1 << 20, Kind::Honest),
    c("f26 limbed 1 chunk + 5", 26, 16, true, (1 << 14) + 5, Kind::Honest),
    c("f15 r20", 15, 20, true, 4099, Kind::Honest),
    c("f34 r20", 34, 20, true, 4099, Kind::Honest),
    c("f12 r16 no w bound", 12, 16, false, 4099, Kind::Honest),
    c("f36 r20 no w bound (3 limbs)", 36, 20, false, 4099, Kind::Honest),
    c("f39 r20 no w bound (w 50)", 39, 20, false, 4099, Kind::Honest),
    c("edits f10", 10, 16, true, 300, Kind::Edits),
    c("edits f11", 11, 16, true, 300, Kind::Edits),
    c("edits f22", 22, 16, true, 300, Kind::Edits),
    c("edits f26", 26, 16, true, 300, Kind::Edits),
    c("edits f12 r20", 12, 20, true, 300, Kind::Edits),
    c("edits f40 r20 no w bound", 40, 20, false, 300, Kind::Edits),
    c("exceptions f10", 10, 16, true, 4 * (1 << 14) + 5, Kind::Exceptions),
    c("exceptions f22", 22, 16, true, 4 * (1 << 14) + 5, Kind::Exceptions),
    c("non-canonical f22", 22, 16, true, 300, Kind::NonCanonical),
    c("out f27", 27, 16, true, 300, Kind::OutOfLane),
    c("out f38", 38, 16, true, 300, Kind::OutOfLane),
    c("out f40", 40, 16, true, 300, Kind::OutOfLane),
    c("out f43", 43, 16, true, 300, Kind::OutOfLane),
    c("out f53", 53, 16, true, 300, Kind::OutOfLane),
    c("out f10 r10", 10, 10, true, 300, Kind::OutOfLane),
    c("out f10 no w bound (4 slots)", 10, 16, false, 300, Kind::OutOfLane),
    c("out f45 r20 no w bound (row regime)", 45, 20, false, 300, Kind::OutOfLane),
    c("zc0 f10 n2", 10, 16, true, 2, Kind::Zc0),
    c("zc0 f10 n4", 10, 16, true, 4, Kind::Zc0),
    c("zc0 f11 n2^13", 11, 16, true, 1 << 13, Kind::Zc0),
    c("zc0 f22 n2^13", 22, 16, true, 1 << 13, Kind::Zc0),
    c("zc0 f26 n2^20", 26, 16, true, 1 << 20, Kind::Zc0),
    c("zc0 f36 r20 3 limbs", 36, 20, false, 1 << 10, Kind::Zc0),
    c("zc f10 n1", 10, 16, true, 1, Kind::Zc),
    c("zc f10 n2", 10, 16, true, 2, Kind::Zc),
    c("zc f10 n4", 10, 16, true, 4, Kind::Zc),
    c("zc f11 n2^13", 11, 16, true, 1 << 13, Kind::Zc),
    c("zc f22 n2^13", 22, 16, true, 1 << 13, Kind::Zc),
    c("zc f26 n2^20", 26, 16, true, 1 << 20, Kind::Zc),
    c("zc f36 r20 3 limbs", 36, 20, false, 1 << 10, Kind::Zc),
    c("ocp448 f10 direct", 10, 16, true, 1 << 12, Kind::Ocp448),
    c("ocp448 f22 limbed 2^16", 22, 16, true, 1 << 16, Kind::Ocp448),
];

fn site(k: &Case) -> m::Site {
    m::Site { frac: k.frac, range_bits: k.range_bits, bound_w: k.bound_w }
}

fn params(s: m::Site) -> ccl::LeanParams {
    ccl::LeanParams { frac_bits: s.frac, range_bits: s.range_bits, bound_w: s.bound_w, alphabet: ccl::Alphabet::Fp8 }
}

fn fp8s(codes: &[u8]) -> Vec<Fp8> {
    codes.iter().map(|&c| <Fp8 as Dyadic>::from_bits(c as u32)).collect()
}

fn field(wide: &[u64]) -> Vec<B> {
    wide.iter().map(|&x| B::from(x)).collect()
}

type Wit = (Vec<Vec<u64>>, Vec<usize>);

fn host(w: &ccl::LeanWitness) -> Wit {
    (w.cols.iter().map(|c| c.iter().map(|&x| to_u64(x)).collect()).collect(), w.exceptions.clone())
}

/// The pin body, with every twin off.
fn pin(wide: &[B], out: &[Fp8], p: &ccl::LeanParams) -> Option<Wit> {
    let mut r = None;
    flags::with(Wp::A2a, false, || r = ccl::build_witness(wide, out, p).map(|w| host(&w)));
    r
}

/// Device, model and pin on one input. Panics with the case name on a mismatch.
fn check(name: &str, s: m::Site, wide: &[u64], out: &[Fp8], codes: Option<&[u8]>) {
    let p = params(s);
    let w = field(wide);
    let pin_r = pin(&w, out, &p);
    let dev = a2a::device_witness(&w, out, &p);
    let model = codes.map(|cs| m::witness_on(s, crate::fp8::grid(), wide, cs));
    match model {
        Some(Ok(mw)) => {
            assert_eq!(pin_r.as_ref(), Some(&mw), "{name}: model != pin");
            match dev {
                Ok((dw, _)) => assert!(host(&dw) == mw, "{name}: device != model"),
                Err(e) => panic!("{name}: device refused an honest input: {e:?}"),
            }
        }
        Some(Err(m::Refusal::Host)) | None => {
            assert!(pin_r.is_none(), "{name}: the pin must refuse too");
            assert!(dev.is_err(), "{name}: the device must refuse");
        }
        Some(Err(m::Refusal::Lane(why))) => match dev {
            Err(DevErr::Shape(d)) => assert!(d.ends_with(why), "{name}: {d} vs {why}"),
            Err(e) => panic!("{name}: out of lane must be a Shape refusal, got {e:?}"),
            Ok(_) => panic!("{name}: the twin took an out-of-lane layout"),
        },
    }
}

fn run_case(k: &Case) {
    let s = site(k);
    let seed = k.frac as u64 * 1009 + k.n as u64;
    match k.kind {
        Kind::Ocp448 => {
            use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
            let _g = Fp8GridOverride::set(Ocp448);
            let (wide, codes) = honest_buf_ocp448(seed, k.n, k.frac);
            check(k.name, s, &wide, &fp8s(&codes), Some(&codes));
            let t = 448i128 << k.frac;
            for (name, w, c) in [("t 0x7E", t, 0x7Eu8), ("470 0x7F", 470i128 << k.frac, 0x7F), ("-t 0xFF", -t, 0xFF)] {
                let (mut wd, mut cs) = (wide.clone(), codes.clone());
                wd[k.n - 1] = wide_of(w, k.frac);
                cs[k.n - 1] = c;
                check(&format!("{} {name}", k.name), s, &wd, &fp8s(&cs), Some(&cs));
            }
        }
        Kind::Honest | Kind::OutOfLane => {
            let (wide, codes) = honest_buf(seed, k.n, k.frac);
            check(k.name, s, &wide, &fp8s(&codes), Some(&codes));
        }
        Kind::Edits => {
            let d = m::desc(s).expect("edits need an in-lane site");
            let (wide, codes) = honest_buf(seed, k.n, k.frac);
            for (name, w, cd) in edits(&d) {
                for at in [0, 17, k.n - 1] {
                    let (mut wd, mut cs) = (wide.clone(), codes.clone());
                    wd[at] = w;
                    cs[at] = cd;
                    check(&format!("{} {name} at {at}", k.name), s, &wd, &fp8s(&cs), Some(&cs));
                }
            }
        }
        Kind::Exceptions => {
            let (mut wide, mut codes) = honest_buf(seed, k.n, k.frac);
            for i in 0..k.n {
                if codes[i] & 0x7F == 0x7F {
                    codes[i] = 0;
                    wide[i] = 0;
                }
            }
            let t = 15i128 << (k.frac + 5);
            let chunk = 1usize << 14;
            let n = k.n;
            let sets: [(&str, Vec<usize>); 5] = [
                ("none", vec![]),
                ("first", vec![0]),
                ("last", vec![n - 1]),
                ("chunk borders", vec![chunk - 1, chunk, 2 * chunk + 1, 3 * chunk - 1, 3 * chunk + 9]),
                ("all", (0..n).collect()),
            ];
            for (label, at) in sets {
                let (mut wd, mut cs) = (wide.clone(), codes.clone());
                for (j, &i) in at.iter().enumerate() {
                    let neg = j % 2 == 1;
                    let x = t + (j % 1000) as i128;
                    wd[i] = wide_of(if neg { -x } else { x }, k.frac);
                    cs[i] = top(neg);
                }
                let mw = m::witness(s, &wd, &cs).expect("planted saturations are honest");
                assert_eq!(mw.1, at, "{} {label}: model exception list", k.name);
                check(&format!("{} {label}", k.name), s, &wd, &fp8s(&cs), Some(&cs));
            }
        }
        Kind::Zc0 => zc0_case(k),
        Kind::Zc => zc_case(k),
        Kind::NonCanonical => {
            let (wide, codes) = honest_buf(seed, k.n, k.frac);
            for bad in [Fp8 { sign: false, exp: 16, mantissa: 0 }, Fp8 { sign: true, exp: 1, mantissa: 8 }] {
                let mut out = fp8s(&codes);
                out[17] = bad;
                check(&format!("{} {bad:?}", k.name), s, &wide, &out, None);
            }
        }
    }
}

/// An honest zero-check input with exceptions planted at 0, n / 2 and n - 1.
fn zc_input(k: &Case) -> (Vec<B>, Vec<Fp8>, ccl::LeanParams) {
    let n = k.n;
    zc_input_at(site(k), n, &[0, n / 2, n - 1])
}

fn zc_input_at(s: m::Site, n: usize, at: &[usize]) -> (Vec<B>, Vec<Fp8>, ccl::LeanParams) {
    let (mut wide, mut codes) = honest_buf(s.frac as u64 + n as u64, n, s.frac);
    let t = 15i128 << (s.frac + 5);
    for &i in at {
        wide[i] = wide_of(t + 3, s.frac);
        codes[i] = top(false);
    }
    (field(&wide), fp8s(&codes), params(s))
}

/// Check the round-0 kernels against the pin `stacked_round0`.
fn zc0_case(k: &Case) {
    use crate::gpu1to1::core::E;
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    let (w, o, p) = zc_input(k);
    let n = k.n;
    let mut wit = None;
    flags::with(Wp::A2a, false, || wit = ccl::build_witness(&w, &o, &p));
    let wit = wit.expect("honest");
    assert!(!wit.exceptions.is_empty(), "{}: exceptions planted", k.name);
    let lay = ccl::layout(&p);
    let n_vars = n.trailing_zeros() as usize;
    let mut r = Rng(1234 + n as u64);
    let tau: Vec<E> = (0..n_vars).map(|_| E::new(B::from(r.next()), B::from(r.next()))).collect();
    let mut keep = vec![B::from(1u64); n];
    for &i in &wit.exceptions {
        keep[i] = B::from(0u64);
    }
    let eq = ccl::eq_weights_ext(&tau);
    let d_eq = DevBuf::<E>::upload(&eq, Class::Work).expect("upload eq").view();
    let d_keep = DevBuf::<B>::upload(&keep, Class::Work).expect("upload keep").view();
    let d_keep2 = a2a::keep_dev(n, &wit.exceptions).expect("keep_dev");
    assert_eq!(d_keep2.len(), n);
    let d_cols: Vec<_> =
        wit.cols.iter().map(|c| DevBuf::<B>::upload(c, Class::Work).expect("upload col").view()).collect();
    let (ctx, _held) = a2a::zc_ctx(&lay, &p, &d_eq, &d_keep, |c| Ok(d_cols[c].clone())).expect("ctx");
    let (ctx2, _held2) = a2a::zc_ctx(&lay, &p, &d_eq, &d_keep2, |c| Ok(d_cols[c].clone())).expect("ctx");
    // The pin, on a fresh transcript.
    let rows = ccl::zc_rows(&wit, &lay, &p, n, &tau);
    let mut tr = crate::transcript::Transcript::new(b"a2a-gk-zc0");
    let (rp, rr, folds) = crate::sumcheck_ext::stacked_round0(n, [true; 2], &rows, &mut tr);
    for (label, ctx) in [("host keep", ctx), ("device keep", ctx2)] {
    // Device message.
    let mut d_msg = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg buf");
    // SAFETY: ctx points at live columns of n elements; d_msg holds 8.
    let rc = unsafe {
        crate::gpu1to1::a2a_ffi::zkml_1to1_a2a_zc0_msg(
            &ctx as *const _ as *const std::ffi::c_void,
            n,
            3,
            std::ptr::null_mut(),
            d_msg.ptr_mut(),
            Stream::main().raw(),
        )
    };
    assert_eq!(rc, 0, "{}: msg rc", k.name);
    let m8 = d_msg.download().expect("msg");
    for x in 0..4 {
        assert_eq!(E::new(B::from(m8[2 * x]), B::from(m8[2 * x + 1])), rp[x], "{} {label}: message X = {x}", k.name);
    }
    // Device folds at the pin's challenge.
    let half = n / 2;
    let mut d_out = DevBuf::<E>::zeroed(3 * 2 * half, Class::Work).expect("fold buf");
    let (r0, r1) = (to_u64(rr.c0), to_u64(rr.c1));
    // SAFETY: as above; d_out holds 3 x 2 x n/2 elements of E.
    let rc = unsafe {
        crate::gpu1to1::a2a_ffi::zkml_1to1_a2a_zc0_fold(
            &ctx as *const _ as *const std::ffi::c_void,
            n,
            3,
            [r0, r1].as_ptr(),
            d_out.ptr_mut(),
            Stream::main().raw(),
        )
    };
    assert_eq!(rc, 0, "{}: fold rc", k.name);
    let out = d_out.download().expect("folds");
    for x in 0..3 {
        assert_eq!(&out[x * 2 * half..(x + 1) * 2 * half], &folds[x][..], "{} {label}: fold column {x}", k.name);
    }
    }
}

type ZcOut = (crate::gpu1to1::core::E, crate::sumcheck_ext::Sumcheck3ExtProof, Vec<crate::gpu1to1::core::E>, crate::gpu1to1::core::E, crate::gpu1to1::core::E, crate::gpu1to1::core::E);

/// True when K3 returns `Unimplemented`, and only when the run allows it
/// (`A2A_GK_K3_STUB_OK=1`); the log then says SKIP, never ok.
fn k3_stub(name: &str, e: &DevErr) -> bool {
    match e {
        DevErr::Unimplemented(w) if std::env::var("A2A_GK_K3_STUB_OK").as_deref() == Ok("1") => {
            eprintln!("[A2A-GK] SKIP {name}: K3 stub ({w})");
            true
        }
        _ => false,
    }
}

/// A fresh transcript and the `tau` it gives, as the pin draws it at `:426`.
fn zc_transcript(n: usize) -> (crate::transcript::Transcript, Vec<crate::gpu1to1::core::E>) {
    let mut t = crate::transcript::Transcript::new(b"a2a-gk-zc");
    t.absorb_bytes(&(n as u64).to_le_bytes());
    let tau = (0..n.trailing_zeros()).map(|_| crate::goldilocks::challenge_goldilocks2(&mut t)).collect();
    (t, tau)
}

fn with_host_eq<R>(on: bool, f: impl FnOnce() -> R) -> R {
    a2a::test_eq::HOST_EQ.with(|c| c.set(on));
    let r = f();
    a2a::test_eq::HOST_EQ.with(|c| c.set(false));
    r
}

fn zc_eq(name: &str, got: &ZcOut, want: &ZcOut) {
    assert_eq!(got.0, want.0, "{name}: claimed sum");
    assert_eq!(got.1.round_polys, want.1.round_polys, "{name}: round polys");
    assert_eq!(got.2, want.2, "{name}: point");
    assert_eq!((got.3, got.4, got.5), (want.3, want.4, want.5), "{name}: finals");
}

/// The pin tuple and its transcript digest after the call.
fn zc_pin(wit: &ccl::LeanWitness, p: &ccl::LeanParams, n: usize) -> (ZcOut, [u8; 32]) {
    let (mut t, tau) = zc_transcript(n);
    let lay = ccl::layout(p);
    let rows = ccl::zc_rows(wit, &lay, p, n, &tau);
    let r = crate::sumcheck_ext::prove3_ext_stacked(n, [true; 2], &rows, &mut t);
    (r, t.digest())
}

/// Check the H23 twin: == pin `prove3_ext_stacked` on equal
/// transcripts, with the columns absent (pin witness) and present (twin).
fn zc_case(k: &Case) {
    let (w, o, p) = zc_input(k);
    zc_run(k.name, &w, &o, &p, k.n);
}

fn zc_run(kname: &str, w: &[B], o: &[Fp8], p: &ccl::LeanParams, n: usize) {
    let (w, o, p) = (w.to_vec(), o.to_vec(), *p);
    for present in [false, true] {
        let name = format!("{} {}", kname, if present { "cols present" } else { "cols absent" });
        let mut wit = None;
        flags::with(Wp::A2a, present, || wit = ccl::build_witness(&w, &o, &p));
        let wit = wit.expect("honest");
        let (want, d_want) = zc_pin(&wit, &p, n);
        let before = counts("sub.1to1.a2a.zc0");
        let (mut t, tau) = zc_transcript(n);
        let d0 = t.digest();
        let got = with_host_eq(true, || a2a::hook_zerocheck(&wit, &p, n, &tau, &mut t));
        let after = counts("sub.1to1.a2a.zc0");
        if n < 2 {
            assert!(got.is_none(), "{name}: n < 2 runs the pin body");
            assert_eq!(t.digest(), d0, "{name}: no transcript write");
            assert_eq!(after.not_resident, before.not_resident + 1, "{name}: census not_resident");
            continue;
        }
        let Some(got) = got else {
            let (mut t2, tau2) = zc_transcript(n);
            let e = with_host_eq(true, || a2a::device_zerocheck(&wit, &p, n, &tau2, &mut t2)).err();
            match e {
                Some(e) if k3_stub(&name, &e) => {
                    assert_eq!(t.digest(), d0, "{name}: no transcript write");
                    continue;
                }
                e => panic!("{name}: the twin refused an honest input: {e:?}"),
            }
        };
        zc_eq(&name, &got, &want);
        assert_eq!(t.digest(), d_want, "{name}: transcript after");
        assert_eq!(after.device, before.device + 1, "{name}: census device");
        assert_eq!(after.launch_failed, before.launch_failed, "{name}: no fallback");
        // The same with K3 `eq` in place of the host upload.
        let (mut t3, tau3) = zc_transcript(n);
        match with_host_eq(false, || a2a::device_zerocheck(&wit, &p, n, &tau3, &mut t3)) {
            Ok(g) => {
                zc_eq(&format!("{name} k3 eq"), &g, &want);
                assert_eq!(t3.digest(), d_want, "{name} k3 eq: transcript after");
            }
            Err(e) if k3_stub(&format!("{name} k3 eq"), &e) => {}
            Err(e) => panic!("{name} k3 eq: {e:?}"),
        }
    }
    // mutf(2): the twin stands aside before any device call.
    let mut wit = None;
    flags::with(Wp::A2a, false, || wit = ccl::build_witness(&w, &o, &p));
    let wit = wit.expect("honest");
    let (mut t, tau) = zc_transcript(n);
    let d0 = t.digest();
    zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(true));
    let got = with_host_eq(true, || a2a::hook_zerocheck(&wit, &p, n, &tau, &mut t));
    zkml_reduction::committed_cast_lean::MUT_DROP_Z1.with(|c| c.set(false));
    assert!(got.is_none(), "{}: mutf(2) must give None", kname);
    assert_eq!(t.digest(), d0, "{}: mutf(2) wrote the transcript", kname);
}

/// Faults. Before K3 (upload, round 0): `None`, transcript untouched, census
/// `launch_failed`. Round-0 fold after the first `fs`: K3 resumes on the host
/// from the `zc_rows` source, so the tuple still equals the pin.
fn zc_faults() {
    let k = CASES.iter().find(|k| k.name == "zc f22 n2^13").expect("case");
    let (w, o, p) = zc_input(k);
    let n = k.n;
    let mut wit = None;
    flags::with(Wp::A2a, false, || wit = ccl::build_witness(&w, &o, &p));
    let wit = wit.expect("honest");
    let (want, d_want) = zc_pin(&wit, &p, n);
    for f in [a2a::fault::ZC_UPLOAD, a2a::fault::ZC_ROUND0] {
        let before = counts("sub.1to1.a2a.zc0");
        let (mut t, tau) = zc_transcript(n);
        let d0 = t.digest();
        a2a::fault::set(f);
        let got = with_host_eq(true, || a2a::hook_zerocheck(&wit, &p, n, &tau, &mut t));
        a2a::fault::set(a2a::fault::NONE);
        let after = counts("sub.1to1.a2a.zc0");
        assert!(got.is_none(), "fault {f}: None before K3");
        assert_eq!(t.digest(), d0, "fault {f}: no transcript write");
        assert_eq!(after.launch_failed, before.launch_failed + 1, "fault {f}: census launch_failed");
        assert_eq!(after.device, before.device, "fault {f}: no device hit");
        eprintln!("[A2A-GK] fallback ok: zc fault {f}");
    }
    let f = a2a::fault::ZC_TAIL;
    let sc3 = counts("sub.1to1.k3.sc3");
    let (mut t, tau) = zc_transcript(n);
    a2a::fault::set(f);
    let got = with_host_eq(true, || a2a::device_zerocheck(&wit, &p, n, &tau, &mut t));
    a2a::fault::set(a2a::fault::NONE);
    match got {
        Ok(g) => {
            zc_eq(&format!("zc fault {f}"), &g, &want);
            assert_eq!(t.digest(), d_want, "zc fault {f}: transcript after");
            let sc3b = counts("sub.1to1.k3.sc3");
            assert_eq!(sc3b.launch_failed, sc3.launch_failed + 1, "zc fault {f}: K3 records the resume");
            eprintln!("[A2A-GK] fallback ok: zc fault {f} (K3 host resume)");
        }
        Err(e) if k3_stub(&format!("zc fault {f}"), &e) => {}
        Err(e) => panic!("zc fault {f}: {e:?}"),
    }
}

fn e_site(p: &crate::gpu1to1::edges::CastParam) -> m::Site {
    m::Site { frac: p.f, range_bits: p.range_bits, bound_w: p.bound_w }
}

fn bits(x: &Fp8) -> u8 {
    ((x.sign as u8) << 7) | (x.exp << 3) | x.mantissa
}

/// An 8-slot row-regime layout: it stays on the host (no row branch).
fn row_out(p: &crate::gpu1to1::edges::CastParam) -> bool {
    crate::gpu1to1::edges::lean_params(p).row_halfulp()
}

/// A bf16 layout: the twin refuses (Shape) and the zero-check hook gives `None`.
fn bf16_host(name: &str, p: &crate::gpu1to1::edges::CastParam, n: usize, zc: bool) {
    let lp = crate::gpu1to1::edges::lean_params(p);
    let w = field(&vec![0u64; n]);
    let o = vec![zkml_reduction::bf16::Bf16 { sign: false, exp: 0, mantissa: 0 }; n];
    assert!(matches!(a2a::device_witness(&w, &o, &lp), Err(DevErr::Shape(_))), "{name}: bf16 refusal");
    if !zc {
        return;
    }
    let mut wit = None;
    flags::with(Wp::A2a, false, || wit = ccl::build_witness(&w, &o, &lp));
    if let Some(wit) = wit {
        let (mut t, tau) = zc_transcript(n);
        let d0 = t.digest();
        assert!(a2a::hook_zerocheck(&wit, &lp, n, &tau, &mut t).is_none(), "{name}: host body");
        assert_eq!(t.digest(), d0, "{name}: no transcript write");
    }
}

/// The `edges::a2a` sets (cases, big cases, value cases), each against the
/// model, the device and the pin. Returns the number of cases run.
fn l15_edges() -> usize {
    use crate::gpu1to1::edges::{self as ed, a2a as ea, cast_common as cc};
    let mut n_run = 0;
    let lp_of = |p: &ed::CastParam| params(e_site(p));
    for x in ea::cases().into_iter().chain(ea::big_cases()) {
        match &x.kind {
            ea::Kind::Param { p, in_lane, .. } => {
                assert_eq!(ed::route(p) == ed::Route::A2a, *in_lane, "{}: route", x.name);
                if p.alphabet == ed::Alphabet::Bf16 {
                    if *in_lane {
                        eprintln!("[A2A-GK] bf16, 8 slots, host body: {}", x.name);
                    }
                    bf16_host(&x.name, p, 4, false);
                } else {
                    let s = e_site(p);
                    let want = *in_lane && !row_out(p);
                    assert_eq!(m::desc(s).is_ok(), want, "{}: model lane split", x.name);
                    if *in_lane && !want {
                        eprintln!("[A2A-GK] row regime, 8 slots, host body: {}", x.name);
                    }
                    let (wide, codes) = honest_buf(p.f as u64 * 31 + p.range_bits as u64, 300, p.f);
                    check(&x.name, s, &wide, &fp8s(&codes), Some(&codes));
                }
            }
            ea::Kind::Witness { p, n, .. } | ea::Kind::ZeroCheck { p, n, .. } if p.alphabet == ed::Alphabet::Bf16 => {
                bf16_host(&x.name, p, *n, matches!(x.kind, ea::Kind::ZeroCheck { .. }));
            }
            ea::Kind::Witness { p, n, .. } if row_out(p) => {
                let (wide, codes) = honest_buf(p.f as u64 * 977 + *n as u64, *n, p.f);
                check(&x.name, e_site(p), &wide, &fp8s(&codes), Some(&codes));
            }
            ea::Kind::ZeroCheck { p, n, .. } if row_out(p) => {
                let (w, o, lp) = zc_input_at(e_site(p), *n, &[]);
                let mut wit = None;
                flags::with(Wp::A2a, false, || wit = ccl::build_witness(&w, &o, &lp));
                if let Some(wit) = wit {
                    let (mut t, tau) = zc_transcript(*n);
                    let d0 = t.digest();
                    assert!(a2a::hook_zerocheck(&wit, &lp, *n, &tau, &mut t).is_none(), "{}: host body", x.name);
                    assert_eq!(t.digest(), d0, "{}: no transcript write", x.name);
                }
            }
            ea::Kind::Witness { p, n, exc } => {
                let s = e_site(p);
                let n = *n;
                let at = exc.positions(n);
                let (mut wide, mut codes) = honest_buf(p.f as u64 * 977 + n as u64, n, p.f);
                for i in 0..n {
                    if codes[i] & 0x7F == 0x7F {
                        codes[i] = 0;
                        wide[i] = 0;
                    }
                }
                let t = lp_of(p).t();
                for (j, &i) in at.iter().enumerate() {
                    let neg = j % 2 == 1;
                    let v = t + (j % 1000) as i128;
                    wide[i] = wide_of(if neg { -v } else { v }, p.f);
                    codes[i] = top(neg);
                }
                let mw = m::witness(s, &wide, &codes).expect("planted saturations are honest");
                assert_eq!(mw.1, at, "{}: model exception list", x.name);
                check(&x.name, s, &wide, &fp8s(&codes), Some(&codes));
            }
            ea::Kind::ZeroCheck { p, n, exc, expect_none } => {
                assert_eq!(*expect_none, *n < 2, "{}: expect_none", x.name);
                let (w, o, lp) = zc_input_at(e_site(p), *n, &exc.positions(*n));
                zc_run(&x.name, &w, &o, &lp, *n);
            }
            ea::Kind::Fp8Codes { codes } => {
                let mut r = Rng(77);
                for p in cc::in_lane(ed::Route::A2a).iter().filter(|p| p.range_bits == 16 && !row_out(p)).take(4) {
                    let s = e_site(p);
                    let canon: Vec<u8> = codes.iter().filter(|c| cc::fp8_canonical(c)).map(bits).collect();
                    let (wide, cs): (Vec<u64>, Vec<u8>) = canon.iter().map(|&c| honest(&mut r, c, p.f)).unzip();
                    check(&format!("{} f{}", x.name, p.f), s, &wide, &fp8s(&cs), Some(&cs));
                    for bad in codes.iter().filter(|c| !cc::fp8_canonical(c)) {
                        let mut out = fp8s(&cs);
                        out[17] = *bad;
                        check(&format!("{} f{} {bad:?}", x.name, p.f), s, &wide, &out, None);
                    }
                }
            }
            ea::Kind::Bf16Codes { codes } => {
                let p = cc::in_lane(ed::Route::A2a).into_iter().find(|p| !row_out(p)).expect("an fp8 site");
                let w = field(&vec![0u64; codes.len()]);
                let r = a2a::device_witness(&w, codes, &lp_of(&p));
                assert!(matches!(r, Err(DevErr::Shape(_))), "{}: bf16 targets refused", x.name);
            }
        }
        n_run += 1;
        eprintln!("[A2A-GK] edge ok: {}", x.name);
    }
    for v in ea::value_cases() {
        assert_eq!(v.p.alphabet, ed::Alphabet::Fp8, "{}: value case alphabet", v.name);
        let cc::Targets::Fp8(out) = &v.out else { panic!("{}: fp8 targets", v.name) };
        let s = e_site(&v.p);
        let cs: Vec<u8> = out.iter().map(bits).collect();
        let pin_r = pin(&field(&v.wide), out, &params(s));
        assert_eq!(pin_r.is_some(), v.expect == cc::Expect::Some, "{}: pin answer", v.name);
        check(&v.name, s, &v.wide, out, Some(&cs));
        n_run += 1;
        eprintln!("[A2A-GK] edge ok: {}", v.name);
    }
    // i128::MIN: the pin negates it (overflow), so it is not a defined input.
    for v in ea::embed_cases().into_iter().filter(|&v| v != i128::MIN) {
        assert_eq!(m::embed(v), to_u64(crate::committed_cast_lean::embed_i128(v)), "embed {v}");
        n_run += 1;
    }
    n_run
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// The blocked operand cast (H38). Device == model == pin body.
// ---------------------------------------------------------------------------

use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

/// How the cast input is held: a device copy with mirror, device only
/// (absent), or host only (the pin's non-lazy cast output).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CbIn {
    Mirror,
    Absent,
    Host,
}

/// The cast input in form `how`, and its values. `Host` is the pin's own
/// non-lazy blocked cast of `wide` (fracs 0, residual 0): a host-only buffer.
fn cb_input(p: &mut GpuPipeline, wide: &[u64], wf: u32, how: CbIn) -> (DeviceResident<B>, Vec<u64>) {
    match how {
        CbIn::Mirror => (p.adopt_resident_base(field(wide)), wide.to_vec()),
        CbIn::Absent => {
            let gm = crate::gpu_ntt::GpuMatrix::register(wide).expect("register the test input");
            (p.adopt_device(gm, Vec::new(), true), wide.to_vec())
        }
        CbIn::Host => {
            let lazy = p.lazy_mirror;
            p.set_lazy_mirror(false);
            let fr0 = vec![0u32; wide.len().div_ceil(128)];
            let mut out = None;
            flags::with(Wp::A2a, false, || {
                let c = p.adopt_resident_base(field(wide));
                out = Some(p.cast_resident_blocked::<Fp8>(&c, wf, &fr0, 128, 0).0);
            });
            p.set_lazy_mirror(lazy);
            let d = out.expect("host-backed input");
            assert!(d.device_handle().is_none(), "the Host input must have no device copy");
            let v = d.host_view().iter().map(|&x| to_u64(x)).collect();
            (d, v)
        }
    }
}

/// Host values of a resident output, and its device copy when it has one.
fn cb_out(p: &mut GpuPipeline, d: &DeviceResident<B>) -> (Vec<u64>, Option<Vec<u64>>) {
    let h = if d.is_absent() { p.materialize(d) } else { d.host_view().to_vec() };
    let dev = d.device_handle().map(|g| g.download_u64().expect("download the operand"));
    (h.iter().map(|&x| to_u64(x)).collect(), dev)
}

/// (operand host values, its device copy, codes, absent, input values).
type CbRun = (Vec<u64>, Option<Vec<u64>>, Vec<u8>, bool, Vec<u64>);

/// One `cast_resident_blocked` call at the hook site, flag `on` or off.
#[allow(clippy::too_many_arguments)]
fn cb_site(on: bool, lazy: bool, how: CbIn, wide: &[u64], wf: u32, fr: &[u32], block: usize, tf: u32) -> CbRun {
    let mut out = None;
    flags::with(Wp::A2a, on, || {
        let mut p = GpuPipeline::new();
        p.set_lazy_mirror(lazy);
        let (c, input) = cb_input(&mut p, wide, wf, how);
        let (op, q) = p.cast_resident_blocked::<Fp8>(&c, wf, fr, block, tf);
        let (h, dev) = cb_out(&mut p, &op);
        out = Some((h, dev, q.iter().map(bits).collect(), op.is_absent(), input));
    });
    out.expect("cast ran")
}

/// Every class of `fixture::cb_classes`, 2 mirror modes x 3 input forms.
fn cb_edges() -> usize {
    let mut n_run = 0;
    for (name, wide, wf, fr, block, tf) in cb_classes() {
        let model = m::cast_blocked(&wide, wf, &fr, block, tf);
        let Ok(_) = model else {
            // The pin asserts or panics here; the twin must give `None`.
            let mut p = GpuPipeline::new();
            p.set_lazy_mirror(true);
            let (c, _) = cb_input(&mut p, &wide, wf, CbIn::Mirror);
            let mut got = Some(());
            flags::with(Wp::A2a, true, || {
                got = a2a::hook_cast_blocked::<Fp8>(&mut p, &c, wf, &fr, block, tf, false).map(|_| ());
            });
            assert!(got.is_none(), "cb {name}: the twin must refuse ({model:?})");
            let e = a2a::cb_twin::<Fp8>(&mut p, &c, wf, &fr, block, tf, false).map(|_| ());
            assert!(matches!(e, Err(DevErr::Shape(_))), "cb {name}: {e:?}");
            eprintln!("[A2A-GK] cb refuse ok: {name}");
            n_run += 1;
            continue;
        };
        for lazy in [false, true] {
            for how in [CbIn::Mirror, CbIn::Absent, CbIn::Host] {
                let pin = cb_site(false, lazy, how, &wide, wf, &fr, block, tf);
                let before = counts(a2a::KEYS[2]);
                let dev = cb_site(true, lazy, how, &wide, wf, &fr, block, tf);
                let after = counts(a2a::KEYS[2]);
                let tag = format!("cb {name} lazy={lazy} in={how:?}");
                assert_eq!(dev.4, pin.4, "{tag}: same input");
                let (mcodes, mop) = m::cast_blocked(&dev.4, wf, &fr, block, tf).expect("model on the input");
                assert_eq!(dev.2, mcodes, "{tag}: device codes != model");
                assert_eq!(pin.2, mcodes, "{tag}: pin codes != model");
                assert_eq!(dev.0, mop, "{tag}: device operand != model");
                assert_eq!(pin.0, mop, "{tag}: pin operand != model");
                assert_eq!(dev.3, pin.3, "{tag}: absent flag");
                if let Some(d) = &pin.1 {
                    assert_eq!(d, &mop, "{tag}: pin device buffer");
                }
                if lazy {
                    assert_eq!(dev.1.as_ref(), Some(&mop), "{tag}: device buffer != model");
                    assert_eq!(after.device, before.device + 1, "{tag}: census device");
                } else {
                    // Lazy off is the pin's host operand; the twin does not
                    // run.
                    assert_eq!(dev.1, None, "{tag}: the pin residency (host operand)");
                    assert_eq!(pin.1, None, "{tag}: the pin operand is host only");
                    assert_eq!(after.device, before.device, "{tag}: no twin call");
                }
                assert_eq!(after.launch_failed, before.launch_failed, "{tag}: no fallback");
                n_run += 1;
            }
        }
        eprintln!("[A2A-GK] cb ok: {name}");
    }
    // Not the twin's: a bf16 target and a timing-only pipeline run the pin.
    let wide: Vec<u64> = (0..300u64).map(|i| wide_of(i as i128 * 3, 20)).collect();
    let fr = vec![4u32; 3];
    let mut p = GpuPipeline::new();
    p.set_lazy_mirror(true);
    let (c, _) = cb_input(&mut p, &wide, 20, CbIn::Mirror);
    flags::with(Wp::A2a, true, || {
        let r = a2a::hook_cast_blocked::<zkml_reduction::bf16::Bf16>(&mut p, &c, 20, &fr, 128, 4, true);
        assert!(r.is_none(), "cb bf16: the twin must not answer");
        assert!(a2a::hook_cast_blocked::<Fp8>(&mut p, &c, 20, &fr, 128, 4, true).is_some(), "cb lazy: Fp8 runs");
    });
    let mut pl = GpuPipeline::new();
    pl.set_lazy_mirror(false);
    let (cl, _) = cb_input(&mut pl, &wide, 20, CbIn::Mirror);
    flags::with(Wp::A2a, true, || {
        let r = a2a::hook_cast_blocked::<Fp8>(&mut pl, &cl, 20, &fr, 128, 4, false);
        assert!(r.is_none(), "cb lazy off: the twin must not answer (Z9)");
    });
    let mut pt = GpuPipeline::new();
    pt.set_lazy_mirror(true);
    pt.set_timing_only(true);
    let (ct, _) = cb_input(&mut pt, &wide, 20, CbIn::Mirror);
    flags::with(Wp::A2a, true, || {
        let r = a2a::hook_cast_blocked::<Fp8>(&mut pt, &ct, 20, &fr, 128, 4, true);
        assert!(r.is_none(), "cb timing-only: the twin must not answer");
    });
    n_run + 3
}

/// OCP448: the blocked-cast twin == `cast_blocked_on` on every class; no
/// 0x7F/0xFF code; host and device operand equal.
fn cb_ocp448() -> usize {
    use crate::fp8::{Fp8Grid::Ocp448, Fp8GridOverride};
    let _g = Fp8GridOverride::set(Ocp448);
    let mut n_run = 0;
    for (name, wide, wf, fr, block, tf) in cb_classes() {
        let Ok((mcodes, mop)) = m::cast_blocked_on(Ocp448, &wide, wf, &fr, block, tf) else { continue };
        let mut p = GpuPipeline::new();
        p.set_lazy_mirror(true);
        let (c, _) = cb_input(&mut p, &wide, wf, CbIn::Mirror);
        let r = a2a::cb_twin::<Fp8>(&mut p, &c, wf, &fr, block, tf, false);
        let (op, q) = r.unwrap_or_else(|e| panic!("cb ocp448 {name}: {e:?}"));
        let codes: Vec<u8> = q.iter().map(bits).collect();
        assert_eq!(codes, mcodes, "cb ocp448 {name}: device codes != model");
        assert!(codes.iter().all(|&x| x & 0x7F != 0x7F), "cb ocp448 {name}: NaN code");
        let (h, dev) = cb_out(&mut p, &op);
        assert_eq!(h, mop, "cb ocp448 {name}: host operand != model");
        assert_eq!(dev.as_ref(), Some(&mop), "cb ocp448 {name}: device operand != model");
        n_run += 1;
    }
    n_run
}

/// A forced `DevErr` at each blocked-cast step: the site gives the pin result
/// and the census shows one `launch_failed` (lazy on; lazy off: no twin call).
fn cb_faults() {
    let (_, wide, wf, fr, block, tf) = cb_classes().into_iter().find(|c| c.0 == "n1000 b128 d5").expect("class");
    let want = cb_site(false, false, CbIn::Mirror, &wide, wf, &fr, block, tf);
    let before = counts(a2a::KEYS[2]);
    a2a::fault::set(a2a::fault::CB_UPLOAD);
    let got = cb_site(true, false, CbIn::Mirror, &wide, wf, &fr, block, tf);
    a2a::fault::set(a2a::fault::NONE);
    let after = counts(a2a::KEYS[2]);
    assert_eq!((&got.0, &got.1, &got.2, got.3), (&want.0, &want.1, &want.2, want.3), "cb lazy off: pin result");
    assert_eq!((after.device, after.launch_failed), (before.device, before.launch_failed), "cb lazy off: no twin");
    eprintln!("[A2A-GK] fallback ok: cb lazy off, no twin call");
    let lazy = true;
    let want = cb_site(false, lazy, CbIn::Mirror, &wide, wf, &fr, block, tf);
    for f in [a2a::fault::CB_UPLOAD, a2a::fault::CB_LAUNCH, a2a::fault::CB_FLAG, a2a::fault::CB_DOWNLOAD, a2a::fault::CB_WRAP] {
        let before = counts(a2a::KEYS[2]);
        a2a::fault::set(f);
        let got = cb_site(true, lazy, CbIn::Mirror, &wide, wf, &fr, block, tf);
        a2a::fault::set(a2a::fault::NONE);
        let after = counts(a2a::KEYS[2]);
        assert_eq!((&got.0, &got.2, got.3), (&want.0, &want.2, want.3), "cb fault {f} lazy={lazy}: pin result");
        assert!(!got.2.is_empty(), "cb fault {f}: codes");
        assert_eq!(after.launch_failed, before.launch_failed + 1, "cb fault {f}: census launch_failed");
        assert_eq!(after.device, before.device, "cb fault {f}: no device hit");
        eprintln!("[A2A-GK] fallback ok: cb fault {f} lazy={lazy}");
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2a_gk_edges() {
    assert!(!CASES.is_empty(), "a2a: no G-K edge cases yet (day-0 stub)");
    for k in CASES {
        run_case(k);
        eprintln!("[A2A-GK] case ok: {}", k.name);
    }
    let n = l15_edges();
    assert!(n > 0, "a2a: edges::a2a is empty");
    let ncb = cb_edges();
    assert!(ncb > 500, "a2a: {ncb} blocked cast cases");
    let nocp = cb_ocp448();
    assert!(nocp > 100, "a2a: {nocp} OCP448 blocked cast cases");
    println!("GK_CASES {}", CASES.len() + n);
    println!("GK_CB_CASES {ncb}");
    println!("GK_CB_OCP448_CASES {nocp}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2a_gk_fallback() {
    assert!(!CASES.is_empty(), "a2a: no G-K fallback cases yet (day-0 stub)");
    let k = CASES.iter().find(|k| k.name == "f22 limbed 2^20").expect("case");
    let s = site(k);
    let p = params(s);
    let (wide, codes) = honest_buf(3, 1 << 12, k.frac);
    let (w, o) = (field(&wide), fp8s(&codes));
    let want = pin(&w, &o, &p).expect("honest");
    for f in [a2a::fault::UPLOAD, a2a::fault::LAUNCH, a2a::fault::DERR, a2a::fault::DOWNLOAD, a2a::fault::PUBLISH] {
        let before = counts("sub.1to1.a2a.witness");
        a2a::fault::set(f);
        let mut got = None;
        flags::with(Wp::A2a, true, || got = ccl::build_witness(&w, &o, &p).map(|x| host(&x)));
        a2a::fault::set(a2a::fault::NONE);
        let after = counts("sub.1to1.a2a.witness");
        assert_eq!(got.as_ref(), Some(&want), "fault {f}: the hook site must give the pin witness");
        assert_eq!(after.launch_failed, before.launch_failed + 1, "fault {f}: census launch_failed");
        assert_eq!(after.device, before.device, "fault {f}: no device hit");
        eprintln!("[A2A-GK] fallback ok: fault {f}");
    }
    zc_faults();
    cb_faults();
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2a_census_fires() {
    assert!(!CASES.is_empty(), "a2a: no census case yet (day-0 stub)");
    for k in CASES.iter().filter(|k| k.kind == Kind::Honest && k.n <= 1 << 16) {
        let s = site(k);
        let p = params(s);
        let (wide, codes) = honest_buf(11, k.n, k.frac);
        let (w, o) = (field(&wide), fp8s(&codes));
        let want = pin(&w, &o, &p).expect("honest");
        let before = counts("sub.1to1.a2a.witness");
        let mut got = None;
        flags::with(Wp::A2a, true, || got = ccl::build_witness(&w, &o, &p).map(|x| host(&x)));
        let after = counts("sub.1to1.a2a.witness");
        assert_eq!(got.as_ref(), Some(&want), "{}: hook result != pin", k.name);
        assert_eq!(after.device, before.device + 1, "{}: census device", k.name);
        assert_eq!(after.launch_failed, before.launch_failed, "{}: no fallback", k.name);
        eprintln!("[A2A-GK] census ok: {}", k.name);
    }
    let (_, wide, wf, fr, block, tf) = cb_classes().into_iter().find(|c| c.0 == "n300 b128 d1").expect("class");
    let before = counts(a2a::KEYS[2]);
    let got = cb_site(true, true, CbIn::Absent, &wide, wf, &fr, block, tf);
    let after = counts(a2a::KEYS[2]);
    let want = cb_site(false, true, CbIn::Absent, &wide, wf, &fr, block, tf);
    assert_eq!((&got.0, &got.2), (&want.0, &want.2), "cb census: hook result != pin");
    assert_eq!(after.device, before.device + 1, "cb census: device");
    assert_eq!(after.launch_failed, before.launch_failed, "cb census: no fallback");
    eprintln!("[A2A-GK] census ok: cb n300");
}
