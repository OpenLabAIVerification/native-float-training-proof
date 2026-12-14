#![cfg(test)]
//! K3: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Every case compares device == model == pin oracle (proof, point, finals and
//! the transcript digest after the call), on a non-empty prior transcript.

use crate::gpu1to1::core::{B, E};
use crate::gpu1to1::k3::{self, Fault, Src};
use crate::gpu1to1::k2::{Class, DevBuf};
use crate::gpu1to1::model::k3 as model;
use crate::gpu1to1::model::k3::vals::{self, Vals};
use crate::sumcheck_ext as sc;
use crate::transcript::Transcript;

type Case = (&'static str, fn() -> usize);

/// The edge cases (`edges::k3` adds its own).
const CASES: &[Case] = &[
    ("prove2_host", edges_prove2_host),
    ("prove2_dev_view", edges_prove2_view),
    ("prove2_n0", edges_prove2_n0),
    ("prove2_base", edges_prove2_base),
    ("hook_prove_ext", edges_hook),
    ("prove2_n24", edges_prove2_n24),
    ("prove3_host", edges_prove3_host),
    ("prove3_n0", edges_prove3_n0),
    ("prove3_tail", edges_prove3_tail),
    ("hook_zc_tail", edges_hook_zc_tail),
    ("prove3_stacked", edges_stacked),
    ("stacked_templates_vs_naive", edges_templates),
    ("eq", edges_eq),
    ("fold_and_fold_base", edges_fold),
    ("mle_base_and_mle_ext", edges_mle),
    ("restrict", edges_restrict),
    ("rlc", edges_rlc),
    ("tail_off_and_hybrid", edges_tail_modes),
    ("l15_edges", edges_l15),
    ("prove2_batched", edges_batched),
    ("hook_batch_site", edges_batch_site),
    ("resident_hooks", edges_resident),
];

/// Forced faults at each step.
const FALLBACK: &[Case] = &[
    ("prove2_faults", fallback_prove2),
    ("prove2_base_faults", fallback_prove2_base),
    ("dev_view_faults", fallback_views),
    ("hook_clears_cuda_error", fallback_hook_clear),
    ("prove3_faults", fallback_prove3),
    ("stacked_faults", fallback_stacked),
    ("tail_modes_faults", fallback_tail_modes),
    ("tail_abort_is_prompt", fallback_tail_abort),
    ("batched_faults", fallback_batched),
    ("r4_hooks_faults", fallback_r4_hooks),
    ("stream0_lease", fallback_stream0_lease),
];

const CENSUS: &[Case] = &[
    ("sc2_fires", census_sc2),
    ("sc3_zc_tail_fires", census_sc3),
    ("latency_n10", latency_n10),
    ("r4_keys_fire", census_r4),
];

const NS: [usize; 9] = [1, 2, 3, 10, 11, 12, 13, 16, 20];

fn fs2_of(t: &mut Transcript) -> impl FnMut(&[E; 3]) -> E + '_ {
    k3::fs2(t)
}

fn counts(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

/// Device prove2 vs prove_ext vs model on one input.
fn check2(tag: &str, f: &[E], g: &[E], seed: u64, view: bool) {
    check2_t(tag, f, g, &|| vals::transcript(seed), view)
}

fn check2_t(tag: &str, f: &[E], g: &[E], mk: &dyn Fn() -> Transcript, view: bool) {
    let mut t0 = mk();
    let o = sc::prove_ext(f, g, &mut t0);
    let mut t1 = mk();
    let d = if view {
        let vf = DevBuf::upload(f, Class::Work).expect("upload f").view();
        let vg = DevBuf::upload(g, Class::Work).expect("upload g").view();
        k3::prove2(Src::Dev { dev: vf, host: Some(f) }, Src::Dev { dev: vg, host: Some(g) }, &mut fs2_of(&mut t1))
    } else {
        k3::prove2(Src::Host(f), Src::Host(g), &mut fs2_of(&mut t1))
    }
    .unwrap_or_else(|e| panic!("{tag}: device prove2 failed: {e:?}"));
    let mut t2 = mk();
    let m = model::prove2(f, g, &mut fs2_of(&mut t2)).expect("model shape");
    assert_eq!(o.0, d.claimed_sum, "{tag}: sum");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "{tag}: proof");
    assert_eq!(o.2, d.point, "{tag}: point");
    assert_eq!((o.3, o.4), (d.f_final, d.g_final), "{tag}: finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
    assert_eq!((m.0, &m.1, &m.2, m.3, m.4), (d.claimed_sum, &d.proof.round_polys, &d.point, d.f_final, d.g_final), "{tag}: model");
    assert_eq!(t2.digest(), t1.digest(), "{tag}: model digest");
}

fn check2_base(tag: &str, f: &[B], g: &[B], seed: u64) {
    check2_base_t(tag, f, g, &|| vals::transcript(seed))
}

fn check2_base_t(tag: &str, f: &[B], g: &[B], mk: &dyn Fn() -> Transcript) {
    let mut t0 = mk();
    let o = sc::prove(f, g, &mut t0);
    let mut t1 = mk();
    let (bs, d) = k3::prove2_base(Src::Host(f), Src::Host(g), &mut fs2_of(&mut t1))
        .unwrap_or_else(|e| panic!("{tag}: device prove2_base failed: {e:?}"));
    let mut t2 = mk();
    let (mbs, m) = model::prove2_base(f, g, &mut fs2_of(&mut t2)).expect("model shape");
    assert_eq!(o.0, bs, "{tag}: base sum");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "{tag}: proof");
    assert_eq!(o.2, d.point, "{tag}: point");
    assert_eq!((o.3, o.4), (d.f_final, d.g_final), "{tag}: finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
    assert_eq!((mbs, &m.1, &m.2, m.3, m.4), (bs, &d.proof.round_polys, &d.point, d.f_final, d.g_final), "{tag}: model");
    assert_eq!(t2.digest(), t1.digest(), "{tag}: model digest");
}

fn edges_prove2_host() -> usize {
    let mut c = 0;
    for &n in &NS {
        for (vi, &v) in vals::ALL.iter().enumerate() {
            let f = vals::ext(v, 1 << n, 31 + vi as u64);
            let g = vals::ext(vals::ALL[(vi + 3) % 8], 1 << n, 7 + n as u64);
            check2(&format!("prove2 n={n} {v:?}"), &f, &g, 1000 + (n * 8 + vi) as u64, false);
            c += 1;
        }
        // Both operands equal.
        let f = vals::ext(Vals::Random, 1 << n, 5);
        check2(&format!("prove2 n={n} f=g"), &f, &f, 77, false);
        c += 1;
    }
    c
}

fn edges_prove2_view() -> usize {
    let mut c = 0;
    for &n in &[1usize, 2, 3, 10, 13, 16] {
        let f = vals::ext(Vals::Random, 1 << n, 3);
        let g = vals::ext(Vals::C0Zero, 1 << n, 4);
        check2(&format!("prove2 view n={n}"), &f, &g, 2000 + n as u64, true);
        c += 1;
    }
    c
}

fn edges_prove2_n0() -> usize {
    let f = vals::ext(Vals::Random, 1, 9);
    let g = vals::ext(Vals::Random, 1, 10);
    check2("prove2 n=0 host", &f, &g, 3000, false);
    // A device-only operand at n = 0: Err before any fs.
    let vf = DevBuf::upload(&f, Class::Work).expect("upload").view();
    let vg = DevBuf::upload(&g, Class::Work).expect("upload").view();
    let mut calls = 0;
    let r = k3::prove2(Src::Dev { dev: vf, host: None }, Src::Dev { dev: vg, host: None }, &mut |_| {
        calls += 1;
        <E as ark_ff::Zero>::zero()
    });
    assert!(r.is_err() && calls == 0, "n=0 device-only: Err, no fs");
    // Bad shapes: Err before any fs.
    let a = vals::ext(Vals::Random, 3, 1);
    let r = k3::prove2(Src::Host(&a), Src::Host(&a), &mut |_| {
        calls += 1;
        <E as ark_ff::Zero>::zero()
    });
    assert!(r.is_err() && calls == 0, "len 3: Err, no fs");
    3
}

fn edges_prove2_base() -> usize {
    let mut c = 0;
    for &n in &NS {
        for (vi, &v) in vals::ALL.iter().enumerate() {
            let f = vals::base(v, 1 << n, 51 + vi as u64);
            let g = vals::base(vals::ALL[(vi + 5) % 8], 1 << n, 17 + n as u64);
            check2_base(&format!("prove2_base n={n} {v:?}"), &f, &g, 4000 + (n * 8 + vi) as u64);
            c += 1;
        }
    }
    // n = 0: Shape before any fs (the pin panics there).
    let z = [B::from(5u64)];
    let mut calls = 0;
    let r = k3::prove2_base(Src::Host(&z), Src::Host(&z), &mut |_| {
        calls += 1;
        <E as ark_ff::Zero>::zero()
    });
    assert!(matches!(r, Err(crate::gpu1to1::core::DevErr::Shape(_))) && calls == 0, "base n=0");
    c + 1
}

/// H2 through `prove_ext_accel` with K3 on, against `prove_ext`.
fn edges_hook() -> usize {
    let mut c = 0;
    for &n in &[0usize, 1, 2, 5, 12, 13, 14] {
        let f = vals::ext(Vals::Random, 1 << n, 61 + n as u64);
        let g = vals::ext(Vals::OneAtLast, 1 << n, 62 + n as u64);
        let mut t0 = vals::transcript(5000 + n as u64);
        let o = sc::prove_ext(&f, &g, &mut t0);
        let before = counts("sub.1to1.k3.sc2");
        let mut t1 = vals::transcript(5000 + n as u64);
        let mut d = None;
        crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || {
            d = Some(sc::prove_ext_accel(&f, &g, &mut t1));
        });
        let d = d.expect("ran");
        assert_eq!(o.0, d.0, "hook n={n}: sum");
        assert_eq!(o.1.round_polys, d.1.round_polys, "hook n={n}: proof");
        assert_eq!((o.2, o.3, o.4), (d.2, d.3, d.4), "hook n={n}: point, finals");
        assert_eq!(t0.digest(), t1.digest(), "hook n={n}: digest");
        let after = counts("sub.1to1.k3.sc2");
        if n == 0 {
            assert_eq!(after.visits(), before.visits(), "hook n=0: no probe");
        } else {
            assert_eq!(after.device, before.device + 1, "hook n={n}: device");
        }
        c += 1;
    }
    c
}

fn edges_prove2_n24() -> usize {
    let f = vals::ext(Vals::Random, 1 << 24, 81);
    let g = vals::ext(Vals::Random, 1 << 24, 82);
    check2("prove2 n=24", &f, &g, 6000, false);
    1
}

fn fs3_of(t: &mut Transcript) -> impl FnMut(&[E; 4]) -> E + '_ {
    k3::fs3(t)
}

fn check3(tag: &str, f: &[E], g: &[E], h: &[E], seed: u64) {
    check3_t(tag, f, g, h, &|| vals::transcript(seed))
}

fn check3_t(tag: &str, f: &[E], g: &[E], h: &[E], mk: &dyn Fn() -> Transcript) {
    let mut t0 = mk();
    let o = sc::prove3_ext(f, g, h, &mut t0);
    let mut t1 = mk();
    let d = k3::prove3(Src::Host(f), Src::Host(g), Src::Host(h), &mut fs3_of(&mut t1))
        .unwrap_or_else(|e| panic!("{tag}: device prove3 failed: {e:?}"));
    let mut t2 = mk();
    let m = model::prove3(f, g, h, &mut fs3_of(&mut t2)).expect("model shape");
    assert_eq!(o.0, d.claimed_sum, "{tag}: sum");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "{tag}: proof");
    assert_eq!(o.2, d.point, "{tag}: point");
    assert_eq!([o.3, o.4, o.5], d.finals, "{tag}: finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
    assert_eq!((m.0, &m.1, &m.2, m.3), (d.claimed_sum, &d.proof.round_polys, &d.point, d.finals), "{tag}: model");
    assert_eq!(t2.digest(), t1.digest(), "{tag}: model digest");
}

fn edges_prove3_host() -> usize {
    let mut c = 0;
    for &n in &NS {
        for (vi, &v) in vals::ALL.iter().enumerate() {
            let f = vals::ext(v, 1 << n, 131 + vi as u64);
            let g = vals::ext(vals::ALL[(vi + 1) % 8], 1 << n, 17 + n as u64);
            let h = match vi % 3 {
                0 => vals::ext(Vals::AllOne, 1 << n, 0),
                1 => f.clone(),
                _ => vals::ext(Vals::Random, 1 << n, 300 + n as u64),
            };
            check3(&format!("prove3 n={n} {v:?} h{}", vi % 3), &f, &g, &h, 10_000 + (n * 8 + vi) as u64);
            c += 1;
        }
        let f = vals::ext(Vals::Random, 1 << n, 9);
        check3(&format!("prove3 n={n} f=g=h"), &f, &f, &f, 10_500 + n as u64);
        c += 1;
    }
    c
}

fn edges_prove3_n0() -> usize {
    let f = vals::ext(Vals::Random, 1, 1);
    check3("prove3 n=0", &f, &vals::ext(Vals::Random, 1, 2), &vals::ext(Vals::Random, 1, 3), 11_000);
    1
}

fn rows_of<const S: usize>(n: usize, seed: u64) -> Vec<model::Row<S>> {
    let mut r = vals::Rng(seed);
    (0..n.max(1)).map(|_| (r.e(), std::array::from_fn(|_| [r.e(), r.e()]))).collect()
}

/// prove3_tail on the folds of `stacked_round0` == prove3_ext_stacked.
fn tail_case<const S: usize>(n: usize, live: [bool; S], seed: u64) {
    let rows = rows_of::<S>(n, seed);
    let at = |i: usize| rows[i];
    let mut t0 = vals::transcript(seed);
    let o = sc::prove3_ext_stacked(n, live, &at, &mut t0);
    let mut t1 = vals::transcript(seed);
    let (rp, r, folds) = sc::stacked_round0(n, live, &at, &mut t1);
    let [a, b, c] = &folds;
    let d = k3::prove3_tail(rp, r, [Src::Host(a), Src::Host(b), Src::Host(c)], &mut fs3_of(&mut t1))
        .unwrap_or_else(|e| panic!("tail S={S} n={n}: {e:?}"));
    assert_eq!(o.0, d.claimed_sum, "tail S={S} n={n}: sum");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "tail S={S} n={n}: proof");
    assert_eq!(o.2, d.point, "tail S={S} n={n}: point");
    assert_eq!([o.3, o.4, o.5], d.finals, "tail S={S} n={n}: finals");
    assert_eq!(t0.digest(), t1.digest(), "tail S={S} n={n}: digest");
}

fn edges_prove3_tail() -> usize {
    let mut c = 0;
    for n in [2usize, 4, 1 << 10, 1 << 16] {
        tail_case::<1>(n, [true], 1 + n as u64);
        tail_case::<2>(n, [true, false], 2 + n as u64);
        tail_case::<4>(n, [false, true, false, true], 4 + n as u64);
        tail_case::<8>(n, [true; 8], 8 + n as u64);
        c += 4;
    }
    c
}

/// H3 through `prove3_ext_stacked` with K3 on, against K3 off.
fn edges_hook_zc_tail() -> usize {
    let mut c = 0;
    for n in [2usize, 4, 1 << 10, 1 << 14] {
        for s in [1usize, 2, 4] {
            let seed = 12_000 + (n * 4 + s) as u64;
            let (o, d, hit) = match s {
                1 => zc_case::<1>(n, [true], seed),
                2 => zc_case::<2>(n, [true, true], seed),
                _ => zc_case::<4>(n, [true, false, true, true], seed),
            };
            assert_eq!(o.0, d.0, "zc S={s} n={n}: digest");
            assert_eq!(o.1, d.1, "zc S={s} n={n}: output");
            // Folded length S n / 2 < 2 gives None before the probe.
            assert_eq!(hit, s * n / 2 >= 2, "zc S={s} n={n}: device count");
            c += 1;
        }
    }
    c
}

#[allow(clippy::type_complexity)]
fn zc_case<const S: usize>(
    n: usize,
    live: [bool; S],
    seed: u64,
) -> (([u8; 32], (E, Vec<[E; 4]>, Vec<E>, [E; 3])), ([u8; 32], (E, Vec<[E; 4]>, Vec<E>, [E; 3])), bool) {
    let rows = rows_of::<S>(n, seed);
    let at = |i: usize| rows[i];
    let mut t0 = vals::transcript(seed);
    let o = sc::prove3_ext_stacked(n, live, &at, &mut t0);
    let before = counts("sub.1to1.k3.zc_tail");
    let mut t1 = vals::transcript(seed);
    let mut d = None;
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || {
        d = Some(sc::prove3_ext_stacked(n, live, &at, &mut t1));
    });
    let d = d.expect("ran");
    let after = counts("sub.1to1.k3.zc_tail");
    assert_eq!(after.launch_failed, before.launch_failed, "zc: no fallback");
    (
        (t0.digest(), (o.0, o.1.round_polys, o.2, [o.3, o.4, o.5])),
        (t1.digest(), (d.0, d.1.round_polys, d.2, [d.3, d.4, d.5])),
        after.device == before.device + 1,
    )
}

fn fallback_prove3() -> usize {
    let mut c = 0;
    for &n in &[1usize, 2, 3, 7, 12] {
        for fl in faults_for(n) {
            let f = vals::ext(Vals::Random, 1 << n, 400 + c as u64);
            let g = vals::ext(Vals::PMinus1, 1 << n, 401 + c as u64);
            let h = vals::ext(Vals::C1Zero, 1 << n, 402 + c as u64);
            let seed = 13_000 + c as u64;
            let mut t0 = vals::transcript(seed);
            let o = sc::prove3_ext(&f, &g, &h, &mut t0);
            let before = counts("sub.1to1.k3.sc3");
            let mut t1 = vals::transcript(seed);
            let d0 = t1.digest();
            k3::set_fault(Some(fl));
            let r = k3::prove3(Src::Host(&f), Src::Host(&g), Src::Host(&h), &mut fs3_of(&mut t1));
            k3::set_fault(None);
            let after = counts("sub.1to1.k3.sc3");
            assert_eq!(after.launch_failed, before.launch_failed + 1, "sc3 n={n} {fl:?}: launch_failed");
            let early = matches!(fl, Fault::Upload | Fault::Launch(0) | Fault::NoPost(0) | Fault::Timeout(0));
            match r {
                Err(e) => {
                    assert!(early, "sc3 n={n} {fl:?}: Err after fs: {e:?}");
                    assert_eq!(d0, t1.digest(), "sc3 n={n} {fl:?}: transcript moved");
                }
                Ok(d) => {
                    assert!(!early, "sc3 n={n} {fl:?}: Ok on early fault");
                    assert_eq!(o.0, d.claimed_sum, "sc3 n={n} {fl:?}: sum");
                    assert_eq!(o.1.round_polys, d.proof.round_polys, "sc3 n={n} {fl:?}: proof");
                    assert_eq!((o.2, [o.3, o.4, o.5]), (d.point, d.finals), "sc3 n={n} {fl:?}");
                    assert_eq!(t0.digest(), t1.digest(), "sc3 n={n} {fl:?}: digest");
                }
            }
            c += 1;
        }
    }
    c
}

fn census_sc3() -> usize {
    let (b3, bz) = (counts("sub.1to1.k3.sc3"), counts("sub.1to1.k3.zc_tail"));
    let f = vals::ext(Vals::Random, 1 << 8, 1);
    let mut t = vals::transcript(2);
    k3::prove3(Src::Host(&f), Src::Host(&f), Src::Host(&f), &mut fs3_of(&mut t)).expect("prove3");
    let rp = [f[0], f[1], f[2], f[3]];
    k3::prove3_tail(rp, f[4], [Src::Host(&f), Src::Host(&f), Src::Host(&f)], &mut fs3_of(&mut t)).expect("tail");
    let folds = [f.clone(), f.clone(), f.clone()];
    k3::hook_zc_tail(&folds, &mut t).expect("hook");
    let (a3, az) = (counts("sub.1to1.k3.sc3"), counts("sub.1to1.k3.zc_tail"));
    assert_eq!(a3.device, b3.device + 2, "sc3 device count");
    assert_eq!(az.device, bz.device + 1, "zc_tail device count");
    assert_eq!((a3.launch_failed, az.launch_failed), (b3.launch_failed, bz.launch_failed), "no fallback");
    eprintln!("[K3-CENSUS] sub.1to1.k3.sc3 device={} sub.1to1.k3.zc_tail device={}", a3.device, az.device);
    1
}

// ---- stacked round 0 over the test-only hash rows (k3_test_round0.cu) -------

#[cfg(feature = "gk_test")]
mod hashrows {
    use super::*;
    use crate::gpu1to1::k3_ffi as ffi;
    use std::ffi::c_void;

    const P: u64 = 0xFFFF_FFFF_0000_0001;

    fn mix(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn val(seed: u64, i: u64, tag: u64) -> B {
        B::from(mix(seed ^ mix(i.wrapping_mul(0x100).wrapping_add(tag))) % P)
    }
    fn e(seed: u64, i: u64, tag: u64) -> E {
        E::new(val(seed, i, tag), val(seed, i, tag + 1))
    }
    /// The host twin of `HashAt<S>`.
    pub fn row<const S: usize>(seed: u64, i: usize) -> model::Row<S> {
        let i = i as u64;
        (e(seed, i, 0), std::array::from_fn(|j| [e(seed, i, 2 + 4 * j as u64), e(seed, i, 4 + 4 * j as u64)]))
    }

    #[repr(C)]
    pub struct Ctx {
        pub seed: u64,
    }

    type MsgFn = unsafe extern "C" fn(*const c_void, usize, u32, *mut u64, *mut u64, *mut c_void) -> i32;
    type FoldFn = unsafe extern "C" fn(*const c_void, usize, u32, *const u64, *mut u64, *mut c_void) -> i32;

    pub fn entries<const S: usize>() -> (MsgFn, FoldFn) {
        match S {
            1 => (ffi::zkml_1to1_k3_test_hash_msg_s1, ffi::zkml_1to1_k3_test_hash_fold_s1),
            2 => (ffi::zkml_1to1_k3_test_hash_msg_s2, ffi::zkml_1to1_k3_test_hash_fold_s2),
            4 => (ffi::zkml_1to1_k3_test_hash_msg_s4, ffi::zkml_1to1_k3_test_hash_fold_s4),
            _ => (ffi::zkml_1to1_k3_test_hash_msg_s8, ffi::zkml_1to1_k3_test_hash_fold_s8),
        }
    }

    /// Device prove3_stacked == prove3_ext_stacked == model, one shape; with
    /// `fl`, a forced fault (Err only before the first fs).
    pub fn case<const S: usize>(n: usize, live: [bool; S], seed: u64, fl: Option<Fault>) {
        let at = |i: usize| row::<S>(seed, i);
        let mut t0 = vals::transcript(seed);
        let o = sc::prove3_ext_stacked(n, live, &at, &mut t0);
        let ctx = Ctx { seed };
        let (msg, fold) = entries::<S>();
        let r0 = k3::Round0::<S> { msg, fold, ctx: &ctx as *const Ctx as *const c_void, host: &at };
        let before = counts("sub.1to1.k3.sc3");
        let mut t1 = vals::transcript(seed);
        let d0 = t1.digest();
        k3::set_fault(fl);
        let r = k3::prove3_stacked(n, live, &r0, &mut fs3_of(&mut t1));
        k3::set_fault(None);
        let after = counts("sub.1to1.k3.sc3");
        let tag = format!("stacked S={S} n={n} live={live:?} {fl:?}");
        let early = matches!(fl, Some(Fault::Upload | Fault::StackedMsg | Fault::StackedNoPost));
        match r {
            Err(e) => {
                assert!(early, "{tag}: Err: {e:?}");
                assert_eq!(d0, t1.digest(), "{tag}: transcript moved before Err");
            }
            Ok(d) => {
                assert!(!early, "{tag}: Ok on an early fault");
                assert_eq!(o.0, d.0, "{tag}: sum");
                assert_eq!(o.1.round_polys, d.1.round_polys, "{tag}: proof");
                assert_eq!(o.2, d.2, "{tag}: point");
                assert_eq!((o.3, o.4, o.5), (d.3, d.4, d.5), "{tag}: finals");
                assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
                let mut t2 = vals::transcript(seed);
                let m = model::prove3_stacked(n, live, &at, &mut fs3_of(&mut t2)).expect("model");
                assert_eq!((m.0, &m.1, &m.2), (d.0, &d.1.round_polys, &d.2), "{tag}: model");
            }
        }
        if fl.is_some() && n >= 2 {
            assert!(after.launch_failed > before.launch_failed, "{tag}: launch_failed");
        } else if fl.is_none() {
            assert_eq!(after.launch_failed, before.launch_failed, "{tag}: no fallback");
            if S * n >= 2 {
                assert!(after.device > before.device, "{tag}: device");
            }
        }
    }

    type RefFns = (MsgFn, FoldFn);

    pub fn refs<const S: usize>() -> RefFns {
        match S {
            2 => (ffi::zkml_1to1_k3_test_hash_msg_ref_s2, ffi::zkml_1to1_k3_test_hash_fold_ref_s2),
            _ => (ffi::zkml_1to1_k3_test_hash_msg_ref_s8, ffi::zkml_1to1_k3_test_hash_fold_ref_s8),
        }
    }

    /// The fast template bodies == the naive bodies, words and folds.
    pub fn template_case<const S: usize>(n: usize, live: [bool; S], seed: u64) {
        let ctx = Ctx { seed };
        let c = &ctx as *const Ctx as *const c_void;
        let mask = live.iter().enumerate().fold(0u32, |m, (j, &l)| if l { m | (1 << j) } else { m });
        let (fm, ff) = entries::<S>();
        let (rm, rf) = refs::<S>();
        let st = crate::gpu1to1::k2::Stream::main();
        // SAFETY: a pure size query.
        let words = unsafe { ffi::zkml_1to1_k3_stacked_scratch_bytes(n) }.div_ceil(8);
        let mut scr = DevBuf::<u64>::alloc(words.max(1), Class::Work).expect("scratch");
        let mut m1 = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg");
        let mut m2 = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg");
        let tl = 3 * S * (n / 2);
        let mut o1 = DevBuf::<E>::zeroed(tl, Class::Work).expect("out");
        let mut o2 = DevBuf::<E>::zeroed(tl, Class::Work).expect("out");
        let r = vals::Rng(seed).e();
        let rl = [crate::spec_gl::to_u64(r.c0), crate::spec_gl::to_u64(r.c1)];
        // SAFETY: test entries on live device buffers of the sizes above.
        unsafe {
            for _ in 0..2 {
                assert_eq!(fm(c, n, mask, scr.ptr_mut(), m1.ptr_mut(), st.raw()), 0, "fast msg");
            }
            assert_eq!(rm(c, n, mask, std::ptr::null_mut(), m2.ptr_mut(), st.raw()), 0, "ref msg");
            assert_eq!(ff(c, n, mask, rl.as_ptr(), o1.ptr_mut() as *mut u64, st.raw()), 0, "fast fold");
            assert_eq!(rf(c, n, mask, rl.as_ptr(), o2.ptr_mut() as *mut u64, st.raw()), 0, "ref fold");
        }
        st.sync().expect("sync");
        let tag = format!("templates S={S} n={n} live={live:?}");
        assert_eq!(m1.download().expect("dl"), m2.download().expect("dl"), "{tag}: msg");
        assert_eq!(o1.download().expect("dl"), o2.download().expect("dl"), "{tag}: folds");
        // nullptr scratch takes the one-block body; same words.
        let mut m3 = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg");
        // SAFETY: as above.
        assert_eq!(unsafe { fm(c, n, mask, std::ptr::null_mut(), m3.ptr_mut(), st.raw()) }, 0, "null scratch");
        assert_eq!(m1.download().expect("dl"), m3.download().expect("dl"), "{tag}: null-scratch msg");
    }

    pub fn masks<const S: usize>() -> Vec<[bool; S]> {
        vec![[true; S], [false; S], std::array::from_fn(|j| j % 2 == 0), std::array::from_fn(|j| j + 1 == S)]
    }
}

fn edges_stacked() -> usize {
    #[cfg(feature = "gk_test")]
    {
        let mut c = 0;
        for n in [1usize, 2, 4, 1 << 10, 1 << 16] {
            for m in hashrows::masks::<1>() {
                hashrows::case::<1>(n, m, 20_000 + n as u64, None);
                c += 1;
            }
            for m in hashrows::masks::<2>() {
                hashrows::case::<2>(n, m, 21_000 + n as u64, None);
                c += 1;
            }
            for m in hashrows::masks::<4>() {
                hashrows::case::<4>(n, m, 22_000 + n as u64, None);
                c += 1;
            }
            for m in hashrows::masks::<8>() {
                hashrows::case::<8>(n, m, 23_000 + n as u64, None);
                c += 1;
            }
        }
        c
    }
    #[cfg(not(feature = "gk_test"))]
    {
        eprintln!("[K3-GK] skip prove3_stacked: needs --features gk_test");
        1
    }
}

fn edges_templates() -> usize {
    #[cfg(feature = "gk_test")]
    {
        let mut c = 0;
        for n in [2usize, 4, 1 << 10, 1 << 16, 1 << 20] {
            for m in hashrows::masks::<2>() {
                hashrows::template_case::<2>(n, m, 30_000 + n as u64);
                c += 1;
            }
            for m in hashrows::masks::<8>() {
                hashrows::template_case::<8>(n, m, 31_000 + n as u64);
                c += 1;
            }
        }
        c
    }
    #[cfg(not(feature = "gk_test"))]
    {
        eprintln!("[K3-GK] skip stacked_templates_vs_naive: needs --features gk_test");
        1
    }
}

fn fallback_stacked() -> usize {
    #[cfg(feature = "gk_test")]
    {
        let mut c = 0;
        for n in [2usize, 4, 1 << 6] {
            let tail_n = (4 * n / 2).trailing_zeros() as usize;
            let mut fl = vec![Fault::Upload, Fault::StackedMsg, Fault::StackedNoPost, Fault::StackedFold];
            if tail_n >= 1 {
                fl.extend([Fault::Launch(0), Fault::Launch(tail_n), Fault::NoPost(tail_n / 2)]);
            }
            for f in fl {
                hashrows::case::<4>(n, [true, false, true, true], 24_000 + c as u64, Some(f));
                c += 1;
            }
        }
        c
    }
    #[cfg(not(feature = "gk_test"))]
    {
        eprintln!("[K3-GK] skip stacked_faults: needs --features gk_test");
        1
    }
}

/// 8a: `eq` == `eq_weights` == `eq_weights_serial`, both sides of PAR_MIN.
fn edges_eq() -> usize {
    let mut c = 0;
    for n in [0usize, 1, 2, 3, 10, 11, 12, 13, 16, 17, 20, 24] {
        for (vi, v) in [Vals::Random, Vals::C1Zero, Vals::Zero, Vals::PMinus1].into_iter().enumerate() {
            if n == 24 && vi > 0 {
                continue;
            }
            let pt = vals::ext(v, n, 700 + (n * 4 + vi) as u64);
            let o = zkml_reduction::goldilocks::eq_weights(&pt);
            let d = k3::eq(&pt, crate::gpu1to1::k2::Stream::main()).expect("eq").download().expect("download");
            assert_eq!(o, d, "eq n={n} {v:?}");
            if n <= 20 {
                assert_eq!(zkml_reduction::goldilocks::eq_weights_serial(&pt), d, "eq serial n={n} {v:?}");
            }
            c += 1;
        }
    }
    c
}

/// 8a: `fold` == `fold_ext`, `fold_base` == `fold_base_by_ext`, odd lengths too.
fn edges_fold() -> usize {
    let mut c = 0;
    let s = crate::gpu1to1::k2::Stream::main();
    for len in [0usize, 1, 2, 3, 4, 7, 1 << 10, (1 << 13) + 1, 1 << 16, 1 << 20] {
        for (vi, v) in [Vals::Random, Vals::PMinus1, Vals::OneAtLast].into_iter().enumerate() {
            let r = vals::Rng(800 + (len + vi) as u64).e();
            let x = vals::ext(v, len, 801 + vi as u64);
            let xv = DevBuf::upload(&x, Class::Work).expect("upload").view();
            let d = k3::fold(&xv, r, s).expect("fold").download().expect("download");
            assert_eq!(sc::fold_ext(&x, r), d, "fold len={len} {v:?}");
            let xb = vals::base(v, len, 802 + vi as u64);
            let xbv = DevBuf::upload(&xb, Class::Work).expect("upload").view();
            let db = k3::fold_base(&xbv, r, s).expect("fold_base").download().expect("download");
            assert_eq!(sc::fold_base_by_ext(&xb, r), db, "fold_base len={len} {v:?}");
            assert_eq!(model::fold(&x, r), d, "fold model len={len}");
            c += 2;
        }
    }
    c
}

/// 8b: `mle_base` == `eval_base_at_ext_multi`, `mle_ext` == `eval_ext_mle`.
fn edges_mle() -> usize {
    let mut c = 0;
    let s = crate::gpu1to1::k2::Stream::main();
    for n in [1usize, 2, 3, 10, 13, 16, 20] {
        let xb = vals::base(Vals::Random, 1 << n, 900 + n as u64);
        let x = vals::ext(Vals::Random, 1 << n, 901 + n as u64);
        let pts: Vec<Vec<E>> = (0..3).map(|k| vals::ext(Vals::Random, n, 902 + (n * 3 + k) as u64)).collect();
        let xbv = DevBuf::upload(&xb, Class::Work).expect("upload").view();
        let xv = DevBuf::upload(&x, Class::Work).expect("upload").view();
        let d = k3::mle_base(&xbv, &pts, s).expect("mle_base");
        assert_eq!(zkml_reduction::sumcheck_ext::eval_base_at_ext_multi(&xb, &pts), d, "mle_base n={n}");
        assert_eq!(sc::eval_base_at_ext_multi(&xb, &pts), d, "mle_base dispatcher n={n}");
        let de = k3::mle_ext(&xv, &pts[0], s).expect("mle_ext");
        assert_eq!(zkml_reduction::sumcheck_ext::eval_ext_mle(&x, &pts[0]), de, "mle_ext n={n}");
        c += 2;
    }
    let four = vals::ext(Vals::Random, 4, 1);
    let one = DevBuf::upload(&four, Class::Work).expect("upload").view();
    assert_eq!(k3::mle_ext(&one, &[], s).expect("mle_ext empty point"), four[0], "mle_ext empty point: x[0]");
    c + 1
}

/// 8b: `restrict` == `restrict_base_by_ext`, both axes, odd shapes.
fn edges_restrict() -> usize {
    let mut c = 0;
    let s = crate::gpu1to1::k2::Stream::main();
    for (rows, cols) in [(1usize, 1usize), (1, 7), (7, 1), (3, 5), (64, 33), (1024, 17), (17, 1024), (2048, 2048)] {
        for (vi, v) in [Vals::Random, Vals::PMinus1].into_iter().enumerate() {
            let m = vals::base(v, rows * cols, 950 + (rows + cols + vi) as u64);
            let mv = DevBuf::upload(&m, Class::Work).expect("upload").view();
            for collapse in [true, false] {
                let e = vals::ext(Vals::Random, if collapse { rows } else { cols }, 951 + rows as u64);
                let ev = DevBuf::upload(&e, Class::Work).expect("upload").view();
                let d = k3::restrict(&mv, &ev, rows, cols, collapse, s).expect("restrict").download().expect("download");
                assert_eq!(sc::restrict_base_by_ext(&m, &e, rows, cols, collapse), d, "restrict {rows}x{cols} rows={collapse} {v:?}");
                c += 1;
            }
        }
    }
    c
}

/// 8b: `rlc` == `rlc_ext_gpu` and the host sum.
fn edges_rlc() -> usize {
    let mut c = 0;
    let s = crate::gpu1to1::k2::Stream::main();
    for (m, n) in [(1usize, 1usize), (2, 7), (5, 1 << 10), (32, 1 << 13)] {
        let bufs: Vec<Vec<E>> = (0..m).map(|t| vals::ext(Vals::Random, n, 980 + t as u64)).collect();
        let coefs: Vec<E> = (0..m).map(|t| vals::Rng(990 + t as u64).e()).collect();
        let views: Vec<_> = bufs.iter().map(|b| DevBuf::upload(b, Class::Work).expect("upload").view()).collect();
        let terms: Vec<(E, &crate::gpu1to1::mirror::DevView<E>)> = coefs.iter().copied().zip(views.iter()).collect();
        let d = k3::rlc(&terms, s).expect("rlc").download().expect("download");
        let host: Vec<E> = (0..n).map(|i| (0..m).fold(<E as ark_ff::Zero>::zero(), |a, t| a + coefs[t] * bufs[t][i])).collect();
        assert_eq!(host, d, "rlc m={m} n={n}");
        c += 1;
    }
    assert!(k3::rlc(&[], s).is_err(), "rlc no terms: Err");
    c + 1
}

// ---- edge sets (`edges::k3`) -------------------------------------

/// Every `edges::k3` case (and `big_cases`, box only) against its pin oracle.
fn edges_l15() -> usize {
    use crate::gpu1to1::edges::k3 as l15;
    let mut all = l15::cases();
    all.extend(l15::cases_helpers());
    all.extend(l15::big_cases());
    all.extend(l15::cases_batched());
    let (mut ran, mut skipped) = (0, 0);
    for c in &all {
        if l15_case(c) {
            ran += 1;
        } else {
            skipped += 1;
        }
    }
    eprintln!("[K3-GK] l15 edges: {ran} ran, {skipped} skip (stacked: needs gk_test)");
    assert!(ran > 0 && ran + skipped == all.len(), "l15 edges: none ran");
    ran
}

/// One edge case; false only for a kind with no engine.
fn l15_case(c: &crate::gpu1to1::edges::k3::Case) -> bool {
    use crate::gpu1to1::edges::k3::Kind;
    let tag = c.name.as_str();
    let s = crate::gpu1to1::k2::Stream::main();
    match &c.kind {
        Kind::Prove2(x) => check2_t(tag, &x.f_e(), &x.g_e(), &|| x.transcript(), false),
        Kind::Prove2Base(x) if x.log_n == 0 => {
            let (f, g) = (x.f_b(), x.g_b());
            let mut calls = 0;
            let r = k3::prove2_base(Src::Host(&f), Src::Host(&g), &mut |_| {
                calls += 1;
                <E as ark_ff::Zero>::zero()
            });
            assert!(matches!(r, Err(crate::gpu1to1::core::DevErr::Shape(_))) && calls == 0, "{tag}: Shape, no fs");
        }
        Kind::Prove2Base(x) => check2_base_t(tag, &x.f_b(), &x.g_b(), &|| x.transcript()),
        Kind::Prove3(x) => {
            let [f, g, h] = x.operands();
            check3_t(tag, &f, &g, &h, &|| x.transcript());
        }
        Kind::Prove3Tail(x) => l15_tail(tag, x),
        Kind::Stacked(x) => match x.s {
            1 => return l15_stacked::<1>(tag, x),
            2 => return l15_stacked::<2>(tag, x),
            4 => return l15_stacked::<4>(tag, x),
            _ => return l15_stacked::<8>(tag, x),
        },
        Kind::Round0(x) => match x.s {
            1 => return l15_round0::<1>(tag, x),
            2 => return l15_round0::<2>(tag, x),
            4 => return l15_round0::<4>(tag, x),
            _ => return l15_round0::<8>(tag, x),
        },
        Kind::Batched(x) => l15_batched(tag, x),
        Kind::Eq(x) => {
            let pt = x.point();
            let d = k3::eq(&pt, s).expect("eq").download().expect("download");
            assert_eq!(zkml_reduction::goldilocks::eq_weights(&pt), d, "{tag}");
            if pt.len() <= 20 {
                assert_eq!(zkml_reduction::goldilocks::eq_weights_serial(&pt), d, "{tag}: serial");
            }
        }
        Kind::Fold(x) => {
            let r = x.r_e();
            if x.base {
                let xb = x.x_b();
                let v = DevBuf::upload(&xb, Class::Work).expect("upload").view();
                assert_eq!(sc::fold_base_by_ext(&xb, r), k3::fold_base(&v, r, s).expect("fold_base").download().expect("dl"), "{tag}");
            } else {
                let xe = x.x_e();
                let v = DevBuf::upload(&xe, Class::Work).expect("upload").view();
                assert_eq!(sc::fold_ext(&xe, r), k3::fold(&v, r, s).expect("fold").download().expect("dl"), "{tag}");
            }
        }
        Kind::Mle(x) => {
            let pts = x.points();
            if x.base && x.log_n == 0 {
                // The pin panics in eval_base_at_ext at an empty point.
                let v = DevBuf::upload(&x.x_b(), Class::Work).expect("upload").view();
                assert!(matches!(k3::mle_base(&v, &pts, s), Err(crate::gpu1to1::core::DevErr::Shape(_))), "{tag}: Shape");
            } else if x.base {
                let xb = x.x_b();
                let v = DevBuf::upload(&xb, Class::Work).expect("upload").view();
                let d = k3::mle_base(&v, &pts, s).expect("mle_base");
                assert_eq!(zkml_reduction::sumcheck_ext::eval_base_at_ext_multi(&xb, &pts), d, "{tag}");
                assert_eq!(sc::eval_base_at_ext_multi(&xb, &pts), d, "{tag}: dispatcher");
            } else {
                let xe = x.x_e();
                let v = DevBuf::upload(&xe, Class::Work).expect("upload").view();
                let d = k3::mle_ext(&v, &pts[0], s).expect("mle_ext");
                assert_eq!(zkml_reduction::sumcheck_ext::eval_ext_mle(&xe, &pts[0]), d, "{tag}");
            }
        }
        Kind::Restrict(x) => {
            let (m, e) = (x.m(), x.eq_e());
            let (mv, ev) = (DevBuf::upload(&m, Class::Work).expect("up").view(), DevBuf::upload(&e, Class::Work).expect("up").view());
            let d = k3::restrict(&mv, &ev, x.rows, x.cols, x.collapse_rows, s).expect("restrict").download().expect("dl");
            assert_eq!(sc::restrict_base_by_ext(&m, &e, x.rows, x.cols, x.collapse_rows), d, "{tag}");
        }
        Kind::Rlc(x) => {
            let (bufs, coefs) = (x.buffers(), x.coefs_e());
            let views: Vec<_> = bufs.iter().map(|b| DevBuf::upload(b, Class::Work).expect("upload").view()).collect();
            let terms: Vec<(E, &crate::gpu1to1::mirror::DevView<E>)> = coefs.iter().copied().zip(views.iter()).collect();
            let d = k3::rlc(&terms, s).expect("rlc").download().expect("dl");
            let host: Vec<E> =
                (0..x.len).map(|i| (0..x.terms).fold(<E as ark_ff::Zero>::zero(), |a, t| a + coefs[t] * bufs[t][i])).collect();
            assert_eq!(host, d, "{tag}");
        }
    }
    true
}

/// `prove3_tail` on the pin's round-0 message and folds == `prove3_ext`.
fn l15_tail(tag: &str, x: &crate::gpu1to1::edges::k3::Sc3Spec) {
    let [f, g, h] = x.operands();
    let mut t0 = x.transcript();
    let o = sc::prove3_ext(&f, &g, &h, &mut t0);
    let mut t1 = x.transcript();
    let rp0 = sc::round_poly3_ext(&f, &g, &h);
    let r0 = fs3_of(&mut t1)(&rp0);
    let (a, b, c) = (sc::fold_ext(&f, r0), sc::fold_ext(&g, r0), sc::fold_ext(&h, r0));
    let d = k3::prove3_tail(rp0, r0, [Src::Host(&a), Src::Host(&b), Src::Host(&c)], &mut fs3_of(&mut t1))
        .unwrap_or_else(|e| panic!("{tag}: {e:?}"));
    assert_eq!(o.0, d.claimed_sum, "{tag}: sum");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "{tag}: proof");
    assert_eq!(o.2, d.point, "{tag}: point");
    assert_eq!([o.3, o.4, o.5], d.finals, "{tag}: finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
}

#[cfg(feature = "gk_test")]
mod cols {
    use super::*;
    use crate::gpu1to1::k3_ffi as ffi;
    use std::ffi::c_void;

    /// The `ColsCtx` of `k3_test_round0.cu`.
    #[repr(C)]
    pub struct Ctx {
        pub w: *const u64,
        pub fg: *const u64,
        pub n: usize,
    }

    type MsgFn = unsafe extern "C" fn(*const c_void, usize, u32, *mut u64, *mut u64, *mut c_void) -> i32;
    type FoldFn = unsafe extern "C" fn(*const c_void, usize, u32, *const u64, *mut u64, *mut c_void) -> i32;

    pub fn entries<const S: usize>() -> (MsgFn, FoldFn) {
        match S {
            1 => (ffi::zkml_1to1_k3_test_cols_msg_s1, ffi::zkml_1to1_k3_test_cols_fold_s1),
            2 => (ffi::zkml_1to1_k3_test_cols_msg_s2, ffi::zkml_1to1_k3_test_cols_fold_s2),
            4 => (ffi::zkml_1to1_k3_test_cols_msg_s4, ffi::zkml_1to1_k3_test_cols_fold_s4),
            _ => (ffi::zkml_1to1_k3_test_cols_msg_s8, ffi::zkml_1to1_k3_test_cols_fold_s8),
        }
    }

    /// The edge rows as fixed-size rows, and their device columns.
    pub fn rows<const S: usize>(x: &crate::gpu1to1::edges::k3::StackedSpec) -> (Vec<model::Row<S>>, DevBuf<E>, DevBuf<E>) {
        let rows: Vec<model::Row<S>> = x.rows().into_iter().map(|(w, v)| (w, std::array::from_fn(|j| v[j]))).collect();
        let n = rows.len();
        let w: Vec<E> = rows.iter().map(|r| r.0).collect();
        let mut fg = vec![<E as ark_ff::Zero>::zero(); 2 * S * n];
        for (i, r) in rows.iter().enumerate() {
            for j in 0..S {
                for c in 0..2 {
                    fg[(j * 2 + c) * n + i] = r.1[j][c];
                }
            }
        }
        (rows, DevBuf::upload(&w, Class::Work).expect("upload w"), DevBuf::upload(&fg, Class::Work).expect("upload fg"))
    }
}

#[allow(dead_code)]
fn live_of<const S: usize>(x: &crate::gpu1to1::edges::k3::StackedSpec) -> [bool; S] {
    let m = x.live_mask();
    std::array::from_fn(|j| m[j])
}

/// Device `prove3_stacked` over the uploaded rows == `prove3_ext_stacked`.
fn l15_stacked<const S: usize>(tag: &str, x: &crate::gpu1to1::edges::k3::StackedSpec) -> bool {
    #[cfg(feature = "gk_test")]
    {
        let (rows, w, fg) = cols::rows::<S>(x);
        let at = |i: usize| rows[i];
        let live = live_of::<S>(x);
        let mut t0 = x.transcript();
        let o = sc::prove3_ext_stacked(x.n, live, &at, &mut t0);
        let ctx = cols::Ctx { w: w.ptr(), fg: fg.ptr(), n: x.n };
        let (msg, fold) = cols::entries::<S>();
        let r0 = k3::Round0::<S> { msg, fold, ctx: &ctx as *const cols::Ctx as *const std::ffi::c_void, host: &at };
        let before = counts("sub.1to1.k3.sc3");
        let mut t1 = x.transcript();
        let d = k3::prove3_stacked(x.n, live, &r0, &mut fs3_of(&mut t1)).unwrap_or_else(|e| panic!("{tag}: {e:?}"));
        let after = counts("sub.1to1.k3.sc3");
        assert_eq!(after.launch_failed, before.launch_failed, "{tag}: no fallback");
        assert_eq!(o.0, d.0, "{tag}: sum");
        assert_eq!(o.1.round_polys, d.1.round_polys, "{tag}: proof");
        assert_eq!(o.2, d.2, "{tag}: point");
        assert_eq!((o.3, o.4, o.5), (d.3, d.4, d.5), "{tag}: finals");
        assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
        true
    }
    #[cfg(not(feature = "gk_test"))]
    {
        let _ = (tag, x);
        false
    }
}

/// The fast round-0 `msg` and `fold` over the uploaded rows == `stacked_round0`.
fn l15_round0<const S: usize>(tag: &str, x: &crate::gpu1to1::edges::k3::StackedSpec) -> bool {
    #[cfg(feature = "gk_test")]
    {
        let (rows, w, fg) = cols::rows::<S>(x);
        let at = |i: usize| rows[i];
        let live = live_of::<S>(x);
        let mask = live.iter().enumerate().fold(0u32, |m, (j, &l)| if l { m | (1 << j) } else { m });
        let mut t0 = x.transcript();
        let (rp, r, folds) = sc::stacked_round0(x.n, live, &at, &mut t0);
        let ctx = cols::Ctx { w: w.ptr(), fg: fg.ptr(), n: x.n };
        let c = &ctx as *const cols::Ctx as *const std::ffi::c_void;
        let (fm, ff) = cols::entries::<S>();
        let st = crate::gpu1to1::k2::Stream::main();
        // SAFETY: a pure size query.
        let words = unsafe { crate::gpu1to1::k3_ffi::zkml_1to1_k3_stacked_scratch_bytes(x.n) }.div_ceil(8);
        let mut scr = DevBuf::<u64>::alloc(words.max(1), Class::Work).expect("scratch");
        let mut m = DevBuf::<u64>::zeroed(8, Class::Work).expect("msg");
        let mut out = DevBuf::<E>::zeroed(3 * S * (x.n / 2), Class::Work).expect("out");
        let rl = [crate::spec_gl::to_u64(r.c0), crate::spec_gl::to_u64(r.c1)];
        // SAFETY: test entries on live device buffers of the sizes above.
        unsafe {
            assert_eq!(fm(c, x.n, mask, scr.ptr_mut(), m.ptr_mut(), st.raw()), 0, "{tag}: msg");
            assert_eq!(ff(c, x.n, mask, rl.as_ptr(), out.ptr_mut() as *mut u64, st.raw()), 0, "{tag}: fold");
        }
        st.sync().expect("sync");
        let want: Vec<u64> = rp.iter().flat_map(|e| [crate::spec_gl::to_u64(e.c0), crate::spec_gl::to_u64(e.c1)]).collect();
        assert_eq!(want, m.download().expect("dl"), "{tag}: message");
        let flat: Vec<E> = folds.iter().flat_map(|v| v.iter().copied()).collect();
        assert_eq!(flat, out.download().expect("dl"), "{tag}: folds");
        true
    }
    #[cfg(not(feature = "gk_test"))]
    {
        let _ = (tag, x);
        false
    }
}

/// One faulted run of prove2 on host operands: Ok == oracle after the first fs,
/// Err with an unchanged transcript before it. Census shows `launch_failed`.
fn faulted2(n: usize, fl: Fault, seed: u64) {
    let f = vals::ext(Vals::Random, 1 << n, seed);
    let g = vals::ext(Vals::PMinus1, 1 << n, seed + 1);
    let mut t0 = vals::transcript(seed);
    let o = sc::prove_ext(&f, &g, &mut t0);
    let before = counts("sub.1to1.k3.sc2");
    let mut t1 = vals::transcript(seed);
    let d0 = t1.digest();
    k3::set_fault(Some(fl));
    let r = k3::prove2(Src::Host(&f), Src::Host(&g), &mut fs2_of(&mut t1));
    k3::set_fault(None);
    let after = counts("sub.1to1.k3.sc2");
    assert_eq!(after.launch_failed, before.launch_failed + 1, "n={n} {fl:?}: launch_failed");
    let early = matches!(fl, Fault::Upload | Fault::Launch(0) | Fault::NoPost(0) | Fault::Timeout(0));
    match r {
        Err(e) => {
            assert!(early, "n={n} {fl:?}: Err after fs: {e:?}");
            assert_eq!(d0, t1.digest(), "n={n} {fl:?}: transcript moved before Err");
        }
        Ok(d) => {
            assert!(!early, "n={n} {fl:?}: Ok on an early fault");
            assert_eq!(o.0, d.claimed_sum, "n={n} {fl:?}: sum");
            assert_eq!(o.1.round_polys, d.proof.round_polys, "n={n} {fl:?}: proof");
            assert_eq!(o.2, d.point, "n={n} {fl:?}: point");
            assert_eq!((o.3, o.4), (d.f_final, d.g_final), "n={n} {fl:?}: finals");
            assert_eq!(t0.digest(), t1.digest(), "n={n} {fl:?}: digest");
        }
    }
}

/// Tail limits: 1 = no tail (per-round kernels only), 8 = tail from
/// a level of 8 elements (hybrid at small n).
const TAIL_LIMS: [usize; 2] = [1, 8];

fn edges_tail_modes() -> usize {
    let mut c = 0;
    let (b2, b3) = (counts("sub.1to1.k3.sc2"), counts("sub.1to1.k3.sc3"));
    for lim in TAIL_LIMS {
        k3::set_tail_lim(Some(lim));
        for &n in &[1usize, 2, 3, 4, 5, 10, 13] {
            let f = vals::ext(Vals::Random, 1 << n, 600 + n as u64);
            let g = vals::ext(Vals::PMinus1, 1 << n, 601 + n as u64);
            let h = vals::ext(Vals::C1Zero, 1 << n, 602 + n as u64);
            check2(&format!("tail lim={lim} prove2 n={n}"), &f, &g, 20_000 + n as u64, false);
            check2(&format!("tail lim={lim} prove2 view n={n}"), &f, &g, 20_100 + n as u64, true);
            check3(&format!("tail lim={lim} prove3 n={n}"), &f, &g, &h, 20_200 + n as u64);
            let fb = vals::base(Vals::Random, 1 << n, 603 + n as u64);
            let gb = vals::base(Vals::OneAt0, 1 << n, 604 + n as u64);
            check2_base(&format!("tail lim={lim} prove2_base n={n}"), &fb, &gb, 20_300 + n as u64);
            c += 4;
        }
        k3::set_tail_lim(None);
    }
    let (a2, a3) = (counts("sub.1to1.k3.sc2"), counts("sub.1to1.k3.sc3"));
    assert_eq!((a2.launch_failed, a3.launch_failed), (b2.launch_failed, b3.launch_failed), "tail: no fallback");
    c
}

fn fallback_tail_modes() -> usize {
    let mut c = 0;
    for lim in TAIL_LIMS {
        k3::set_tail_lim(Some(lim));
        for &n in &[3usize, 5, 10] {
            for fl in faults_for(n) {
                faulted2(n, fl, 21_000 + (n as u64) * 64 + c as u64);
                c += 1;
            }
        }
        k3::set_tail_lim(None);
    }
    c
}

/// A fault inside the tail aborts the waiting kernel at once, not after the
/// device wait limit (10 s).
fn fallback_tail_abort() -> usize {
    let mut c = 0;
    for fl in [Fault::Launch(1), Fault::Launch(5), Fault::NoPost(5), Fault::Timeout(5), Fault::Launch(10)] {
        let t0 = std::time::Instant::now();
        faulted2(10, fl, 22_000 + c as u64);
        let dt = t0.elapsed();
        assert!(dt < std::time::Duration::from_secs(2), "tail abort {fl:?}: {dt:?}");
        c += 1;
    }
    c
}

fn faults_for(n: usize) -> Vec<Fault> {
    let mut v = vec![Fault::Upload, Fault::Launch(0), Fault::NoPost(0), Fault::Timeout(0)];
    let mid = n / 2;
    for s in [1, mid, n.saturating_sub(1), n] {
        if s >= 1 && s <= n {
            v.push(Fault::Launch(s));
        }
    }
    if mid >= 1 {
        v.push(Fault::NoPost(mid));
        v.push(Fault::Timeout(mid));
    }
    v.push(Fault::NoPost(n));
    v
}

fn fallback_prove2() -> usize {
    let mut c = 0;
    for &n in &[1usize, 2, 3, 6, 10, 13] {
        for fl in faults_for(n) {
            faulted2(n, fl, 7000 + (n as u64) * 64 + c as u64);
            c += 1;
        }
    }
    c
}

fn fallback_prove2_base() -> usize {
    let mut c = 0;
    for &n in &[1usize, 2, 4, 11] {
        for fl in faults_for(n) {
            let f = vals::base(Vals::Random, 1 << n, 90 + c as u64);
            let g = vals::base(Vals::OneAt0, 1 << n, 91 + c as u64);
            let seed = 8000 + c as u64;
            let mut t0 = vals::transcript(seed);
            let o = sc::prove(&f, &g, &mut t0);
            let mut t1 = vals::transcript(seed);
            let d0 = t1.digest();
            k3::set_fault(Some(fl));
            let r = k3::prove2_base(Src::Host(&f), Src::Host(&g), &mut fs2_of(&mut t1));
            k3::set_fault(None);
            let early = matches!(fl, Fault::Upload | Fault::Launch(0) | Fault::NoPost(0) | Fault::Timeout(0));
            match r {
                Err(e) => {
                    assert!(early, "base n={n} {fl:?}: Err after fs: {e:?}");
                    assert_eq!(d0, t1.digest(), "base n={n} {fl:?}: transcript moved");
                }
                Ok((bs, d)) => {
                    assert!(!early, "base n={n} {fl:?}: Ok on early fault");
                    assert_eq!(o.0, bs, "base n={n} {fl:?}: sum");
                    assert_eq!(o.1.round_polys, d.proof.round_polys, "base n={n} {fl:?}: proof");
                    assert_eq!((o.2, o.3, o.4), (d.point, d.f_final, d.g_final), "base n={n} {fl:?}");
                    assert_eq!(t0.digest(), t1.digest(), "base n={n} {fl:?}: digest");
                }
            }
            c += 1;
        }
    }
    c
}

/// Views: with a host copy a late fault resumes; without one it is
/// `unrecoverable`.
fn fallback_views() -> usize {
    let n = 6;
    let f = vals::ext(Vals::Random, 1 << n, 11);
    let g = vals::ext(Vals::Random, 1 << n, 12);
    let mut t0 = vals::transcript(9000);
    let o = sc::prove_ext(&f, &g, &mut t0);
    let mut t1 = vals::transcript(9000);
    let vf = DevBuf::upload(&f, Class::Work).expect("upload").view();
    let vg = DevBuf::upload(&g, Class::Work).expect("upload").view();
    k3::set_fault(Some(Fault::Launch(2)));
    let r = k3::prove2(Src::Dev { dev: vf.clone(), host: Some(&f) }, Src::Dev { dev: vg.clone(), host: Some(&g) }, &mut fs2_of(&mut t1));
    k3::set_fault(None);
    let d = r.expect("view with host: resumes");
    assert_eq!(o.1.round_polys, d.proof.round_polys, "view resume: proof");
    assert_eq!((o.2, o.3, o.4), (d.point, d.f_final, d.g_final), "view resume");
    assert_eq!(t0.digest(), t1.digest(), "view resume: digest");
    let mut t2 = vals::transcript(9000);
    k3::set_fault(Some(Fault::Launch(1)));
    let r = k3::prove2(Src::Dev { dev: vf, host: None }, Src::Dev { dev: vg, host: None }, &mut fs2_of(&mut t2));
    k3::set_fault(None);
    assert!(
        matches!(r, Err(crate::gpu1to1::core::DevErr::Cuda { at: "unrecoverable", .. })),
        "device-only after fs: unrecoverable, got {:?}",
        r.as_ref().err()
    );
    2
}

/// A pending CUDA error before the first fs gives `None` and a clean CUDA
/// state, so the pin device arm (`prove_ext_gpu` at n >= 13) does not panic.
fn fallback_hook_clear() -> usize {
    #[cfg(feature = "gk_test")]
    {
        let mut c = 0;
        for &n in &[3usize, 13] {
            let f = vals::ext(Vals::Random, 1 << n, 21);
            let g = vals::ext(Vals::Random, 1 << n, 22);
            let mut t0 = vals::transcript(9100);
            let o = sc::prove_ext(&f, &g, &mut t0);
            let mut t1 = vals::transcript(9100);
            let d0 = t1.digest();
            k3::set_fault(Some(Fault::CudaErr));
            let h = k3::hook_prove_ext(&f, &g, &mut t1);
            k3::set_fault(None);
            assert!(h.is_none(), "n={n}: hook gives None");
            assert_eq!(d0, t1.digest(), "n={n}: transcript untouched");
            // SAFETY: no arguments.
            let pending = unsafe { crate::gpu1to1::k3_ffi::zkml_1to1_k3_clear_error() };
            assert_eq!(pending, 0, "n={n}: CUDA error cleared");
            let mut t2 = vals::transcript(9100);
            let mut d = None;
            k3::set_fault(Some(Fault::CudaErr));
            crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || {
                d = Some(sc::prove_ext_accel(&f, &g, &mut t2));
            });
            k3::set_fault(None);
            let d = d.expect("ran");
            assert_eq!(o.1.round_polys, d.1.round_polys, "n={n}: pin path after None");
            assert_eq!(t0.digest(), t2.digest(), "n={n}: digest after None");
            c += 2;
        }
        // H3: the same for hook_zc_tail.
        let f = vals::ext(Vals::Random, 1 << 6, 23);
        let folds = [f.clone(), f.clone(), f];
        let mut t1 = vals::transcript(9200);
        let d0 = t1.digest();
        k3::set_fault(Some(Fault::CudaErr));
        let h = k3::hook_zc_tail(&folds, &mut t1);
        k3::set_fault(None);
        assert!(h.is_none(), "zc_tail: hook gives None");
        assert_eq!(d0, t1.digest(), "zc_tail: transcript untouched");
        // SAFETY: no arguments.
        let pending = unsafe { crate::gpu1to1::k3_ffi::zkml_1to1_k3_clear_error() };
        assert_eq!(pending, 0, "zc_tail: CUDA error cleared");
        c + 1
    }
    #[cfg(not(feature = "gk_test"))]
    {
        eprintln!("[K3-GK] skip hook_clears_cuda_error: needs --features gk_test");
        1
    }
}

fn census_sc2() -> usize {
    let before = counts("sub.1to1.k3.sc2");
    let f = vals::ext(Vals::Random, 1 << 8, 1);
    let g = vals::ext(Vals::Random, 1 << 8, 2);
    let mut t = vals::transcript(1);
    k3::prove2(Src::Host(&f), Src::Host(&g), &mut fs2_of(&mut t)).expect("prove2");
    let fb = vals::base(Vals::Random, 1 << 8, 3);
    k3::prove2_base(Src::Host(&fb), Src::Host(&fb), &mut fs2_of(&mut t)).expect("prove2_base");
    k3::hook_prove_ext(&f, &g, &mut t).expect("hook");
    let after = counts("sub.1to1.k3.sc2");
    assert_eq!(after.device, before.device + 3, "sc2 device count");
    assert_eq!(after.launch_failed, before.launch_failed, "sc2 no fallback");
    eprintln!("[K3-CENSUS] sub.1to1.k3.sc2 device={} launch_failed={}", after.device, after.launch_failed);
    1
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() as f64 - 1.0) * p) as usize]
}

/// The round trip at 2^10 is the time between two `fs` calls
/// (launch, kernel, mailbox, host absorb and squeeze), over 1,000 calls.
fn latency_n10() -> usize {
    let n = 10;
    let f = vals::ext(Vals::Random, 1 << n, 1);
    let g = vals::ext(Vals::Random, 1 << n, 2);
    let h = vals::ext(Vals::Random, 1 << n, 3);
    let (mut rt2, mut rt3, mut c2, mut c3, mut cp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..1100u64 {
        let keep = i >= 100;
        let mut t = vals::transcript(i);
        let mut last: Option<std::time::Instant> = None;
        let mut gaps = Vec::with_capacity(n);
        let t0 = std::time::Instant::now();
        {
            let mut inner = k3::fs2(&mut t);
            let mut fs = |m: &[E; 3]| {
                let now = std::time::Instant::now();
                if let Some(l) = last {
                    gaps.push((now - l).as_secs_f64() * 1e6);
                }
                let r = inner(m);
                last = Some(std::time::Instant::now());
                r
            };
            k3::prove2(Src::Host(&f), Src::Host(&g), &mut fs).expect("prove2");
        }
        if keep {
            c2.push(t0.elapsed().as_secs_f64() * 1e6);
            rt2.extend(gaps);
        }
        let mut t = vals::transcript(i);
        let mut last: Option<std::time::Instant> = None;
        let mut gaps = Vec::with_capacity(n);
        let t0 = std::time::Instant::now();
        {
            let mut inner = k3::fs3(&mut t);
            let mut fs = |m: &[E; 4]| {
                let now = std::time::Instant::now();
                if let Some(l) = last {
                    gaps.push((now - l).as_secs_f64() * 1e6);
                }
                let r = inner(m);
                last = Some(std::time::Instant::now());
                r
            };
            k3::prove3(Src::Host(&f), Src::Host(&g), Src::Host(&h), &mut fs).expect("prove3");
        }
        if keep {
            c3.push(t0.elapsed().as_secs_f64() * 1e6);
            rt3.extend(gaps);
        }
        let mut t = vals::transcript(i);
        let t0 = std::time::Instant::now();
        pin_lat::prove2_pin(&f, &g, &mut t);
        if keep {
            cp.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    let pin_call = pct(&mut cp, 0.5);
    for (deg, rt, c) in [(2, &mut rt2, &mut c2), (3, &mut rt3, &mut c3)] {
        let line = format!(
            "[K3-LAT] deg={deg} n=10 p50_us={:.2} p99_us={:.2} call_p50_us={:.1} pin_call_p50_us={}",
            pct(rt, 0.5),
            pct(rt, 0.99),
            pct(c, 0.5),
            if deg == 2 { format!("{pin_call:.1}") } else { "skip".into() }
        );
        eprintln!("{line}");
    }
    1
}

#[cfg(test)]
mod pin_lat {
    use super::*;
    /// The pin's flagless device sum-check at the same shape.
    pub fn prove2_pin(f: &[E], g: &[E], t: &mut Transcript) {
        let _ = crate::gpu_ntt::prove_ext_gpu(f, g, t);
    }
}

fn run(table: &[Case], what: &str) {
    assert!(!table.is_empty(), "k3: no {what} cases");
    let mut total = 0;
    for (name, f) in table {
        let c = f();
        eprintln!("[K3-GK] {what} {name} cases={c} ok");
        total += c;
    }
    eprintln!("[K3-GK] {what} total cases={total}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k3_gk_edges() {
    run(CASES, "edges");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k3_gk_fallback() {
    run(FALLBACK, "fallback");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k3_census_fires() {
    run(CENSUS, "census");
}

// ---- eq, batched and resident hooks ----

fn with_k3<T>(f: impl FnOnce() -> T) -> T {
    let mut out = None;
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || out = Some(f()));
    out.expect("ran")
}

fn no_k3<T>(f: impl FnOnce() -> T) -> T {
    let mut out = None;
    crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, false, || out = Some(f()));
    out.expect("ran")
}

fn batch_ops(m: usize, n: usize, seed: u64) -> (Vec<Vec<E>>, Vec<Vec<E>>) {
    let fs = (0..m).map(|h| vals::ext(vals::ALL[(h + seed as usize) % 8], 1 << n, seed * 31 + h as u64)).collect();
    let gs = (0..m).map(|h| vals::ext(vals::ALL[(h + 3) % 8], 1 << n, seed * 37 + h as u64)).collect();
    (fs, gs)
}

/// The pin caller part (sums absorb, alpha), then the engine.
#[allow(clippy::type_complexity)]
fn batched_direct(fs: &[Vec<E>], gs: &[Vec<E>], t: &mut Transcript) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>) {
    use ark_ff::{One, Zero};
    let sums: Vec<E> = fs.iter().zip(gs).map(|(f, g)| f.iter().zip(g).fold(E::zero(), |a, (&x, &y)| a + x * y)).collect();
    t.absorb_ext_slice(&sums);
    let alpha = crate::goldilocks::challenge_goldilocks2(t);
    let mut powers = Vec::with_capacity(fs.len());
    let mut p = E::one();
    for _ in 0..fs.len() {
        powers.push(p);
        p *= alpha;
    }
    let fa: Vec<Src<'_, E>> = fs.iter().map(|v| Src::Host(v.as_slice())).collect();
    let ga: Vec<Src<'_, E>> = gs.iter().map(|v| Src::Host(v.as_slice())).collect();
    k3::prove2_batched(&fa, &ga, &powers, &mut fs2_of(t)).expect("prove2_batched")
}

fn check_batched(tag: &str, fs: &[Vec<E>], gs: &[Vec<E>], seed: u64) {
    let mut t0 = vals::transcript(seed);
    let (op, oproof) = no_k3(|| sc::prove_batch_instances_ext(fs, gs, &mut t0));
    let mut t1 = vals::transcript(seed);
    let (rps, pt, ff, gf) = batched_direct(fs, gs, &mut t1);
    assert_eq!(oproof.round_polys, rps, "{tag}: proof");
    assert_eq!(op, pt, "{tag}: point");
    assert_eq!((&oproof.f_finals, &oproof.g_finals), (&ff, &gf), "{tag}: finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
}

/// `prove2_batched` == the pin round loop, m in {1, 2, 3, 5, 32}.
fn edges_batched() -> usize {
    let mut c = 0;
    for &m in &[1usize, 2, 3, 5, 32] {
        for &n in &[1usize, 2, 3, 10, 13] {
            let (fs, gs) = batch_ops(m, n, (m * 16 + n) as u64);
            check_batched(&format!("batched m={m} n={n}"), &fs, &gs, 3000 + (m * 16 + n) as u64);
            c += 1;
        }
    }
    // The fused_head_open shape, 32 x 2^17, and a wide m with tiny n.
    let (fs, gs) = batch_ops(32, 17, 99);
    check_batched("batched m=32 n=17", &fs, &gs, 3999);
    let (fs, gs) = batch_ops(300, 2, 98);
    check_batched("batched m=300 n=2", &fs, &gs, 3998);
    c + 2
}

/// The hook site in `prove_batch_instances_ext` with K3 on; n = 0 stays host.
fn edges_batch_site() -> usize {
    let mut c = 0;
    for &(m, n) in &[(1usize, 0usize), (4, 0), (1, 1), (2, 5), (7, 9), (32, 12)] {
        let (fs, gs) = batch_ops(m, n, (m * 64 + n) as u64);
        let seed = 3100 + (m * 64 + n) as u64;
        let mut t0 = vals::transcript(seed);
        let (op, oproof) = no_k3(|| sc::prove_batch_instances_ext(&fs, &gs, &mut t0));
        let before = counts("sub.1to1.k3.batch");
        let mut t1 = vals::transcript(seed);
        let (dp, dproof) = with_k3(|| sc::prove_batch_instances_ext(&fs, &gs, &mut t1));
        let after = counts("sub.1to1.k3.batch");
        assert_eq!(oproof.round_polys, dproof.round_polys, "site m={m} n={n}: proof");
        assert_eq!(op, dp, "site m={m} n={n}: point");
        assert_eq!((&oproof.f_finals, &oproof.g_finals), (&dproof.f_finals, &dproof.g_finals), "site m={m} n={n}: finals");
        assert_eq!(t0.digest(), t1.digest(), "site m={m} n={n}: digest");
        if n == 0 {
            assert_eq!(after.visits(), before.visits(), "site n=0: no probe");
        } else {
            assert_eq!(after.device, before.device + 1, "site m={m} n={n}: device");
            assert_eq!(after.launch_failed, before.launch_failed, "site m={m} n={n}: no fallback");
        }
        c += 1;
    }
    c
}

/// `GpuPipeline::sumcheck_resident` / `sumcheck3_resident` with K3 on, on
/// device-resident operands (`upload_ext`), == `prove_ext` / `prove3_ext`.
fn edges_resident() -> usize {
    let mut c = 0;
    for &n in &[0usize, 1, 2, 3, 10, 12, 13, 16] {
        let f = vals::ext(Vals::Random, 1 << n, 400 + n as u64);
        let g = vals::ext(Vals::PMinus1, 1 << n, 401 + n as u64);
        let h = vals::ext(Vals::OneAtLast, 1 << n, 402 + n as u64);
        let mut p = crate::gpu_pipeline::GpuPipeline::new();
        let (rf, rg, rh) = (p.upload_ext(&f), p.upload_ext(&g), p.upload_ext(&h));
        let seed = 4400 + n as u64;
        let mut t0 = vals::transcript(seed);
        let o = sc::prove_ext(&f, &g, &mut t0);
        let before = counts("sub.1to1.k3.res2");
        let mut t1 = vals::transcript(seed);
        let d = with_k3(|| p.sumcheck_resident(&rf, &rg, &mut t1));
        let after = counts("sub.1to1.k3.res2");
        assert_eq!((o.0, &o.1.round_polys, &o.2, o.3, o.4), (d.claimed_sum, &d.proof.round_polys, &d.point, d.f_final, d.g_final), "res2 n={n}");
        assert_eq!(t0.digest(), t1.digest(), "res2 n={n}: digest");
        let mut t2 = vals::transcript(seed);
        let o3 = sc::prove3_ext(&f, &g, &h, &mut t2);
        let b3 = counts("sub.1to1.k3.res3");
        let mut t3 = vals::transcript(seed);
        let d3 = with_k3(|| p.sumcheck3_resident(&rf, &rg, &rh, &mut t3));
        let a3 = counts("sub.1to1.k3.res3");
        assert_eq!(
            (o3.0, &o3.1.round_polys, &o3.2, o3.3, o3.4, o3.5),
            (d3.claimed_sum, &d3.proof.round_polys, &d3.point, d3.f_final, d3.g_final, d3.h_final),
            "res3 n={n}"
        );
        assert_eq!(t2.digest(), t3.digest(), "res3 n={n}: digest");
        if n == 0 {
            assert_eq!((after.visits(), a3.visits()), (before.visits(), b3.visits()), "res n=0: no probe");
        } else {
            let on_dev = rf.device_handle().is_some();
            assert!(on_dev, "res n={n}: upload_ext gives a device handle");
            assert_eq!((after.device, a3.device), (before.device + 1, b3.device + 1), "res n={n}: device");
            assert_eq!((after.launch_failed, a3.launch_failed), (before.launch_failed, b3.launch_failed), "res n={n}: no fallback");
        }
        c += 2;
    }
    c
}

/// Forced faults in `prove2_batched`: the result is the host result and the
/// census shows `launch_failed`.
fn fallback_batched() -> usize {
    let mut c = 0;
    for &(m, n) in &[(1usize, 1usize), (3, 2), (5, 6), (32, 10)] {
        let (fs, gs) = batch_ops(m, n, (m * 8 + n) as u64);
        let seed = 3500 + (m * 8 + n) as u64;
        let mut t0 = vals::transcript(seed);
        let (op, oproof) = no_k3(|| sc::prove_batch_instances_ext(&fs, &gs, &mut t0));
        for fl in faults_for(n) {
            let before = counts("sub.1to1.k3.sc2");
            let mut t1 = vals::transcript(seed);
            k3::set_fault(Some(fl));
            let pre = matches!(fl, Fault::Upload | Fault::Launch(0) | Fault::NoPost(0) | Fault::Timeout(0));
            let r = if pre {
                // Before the first fs: Err, then the caller's host loop.
                let fa: Vec<Src<'_, E>> = fs.iter().map(|v| Src::Host(v.as_slice())).collect();
                let ga: Vec<Src<'_, E>> = gs.iter().map(|v| Src::Host(v.as_slice())).collect();
                let w = vec![<E as ark_ff::One>::one(); m];
                let mut calls = 0;
                let e = k3::prove2_batched(&fa, &ga, &w, &mut |_| {
                    calls += 1;
                    <E as ark_ff::Zero>::zero()
                });
                k3::set_fault(None);
                assert!(e.is_err() && calls == 0, "m={m} n={n} {fl:?}: Err before fs");
                None
            } else {
                let o = batched_direct(&fs, &gs, &mut t1);
                k3::set_fault(None);
                Some(o)
            };
            let after = counts("sub.1to1.k3.sc2");
            assert_eq!(after.launch_failed, before.launch_failed + 1, "m={m} n={n} {fl:?}: launch_failed");
            if let Some((rps, pt, ff, gf)) = r {
                assert_eq!(oproof.round_polys, rps, "m={m} n={n} {fl:?}: proof");
                assert_eq!(op, pt, "m={m} n={n} {fl:?}: point");
                assert_eq!((&oproof.f_finals, &oproof.g_finals), (&ff, &gf), "m={m} n={n} {fl:?}: finals");
                assert_eq!(t0.digest(), t1.digest(), "m={m} n={n} {fl:?}: digest");
            }
            c += 1;
        }
    }
    c
}

/// The batched and resident hooks under faults: they fall back in mid-run to
/// the host bytes; every pending CUDA error is cleared.
fn fallback_r4_hooks() -> usize {
    let mut c = 0;
    // Batch site: a fault before fs is None, later ones resume.
    let (fs, gs) = batch_ops(6, 7, 77);
    let mut t0 = vals::transcript(3600);
    let (op, oproof) = no_k3(|| sc::prove_batch_instances_ext(&fs, &gs, &mut t0));
    let mut bf = vec![Fault::Upload, Fault::Launch(0), Fault::Launch(3), Fault::Timeout(5), Fault::Launch(7)];
    if cfg!(feature = "gk_test") {
        bf.push(Fault::CudaErr);
    }
    for fl in bf {
        let before = counts("sub.1to1.k3.batch");
        let mut t1 = vals::transcript(3600);
        k3::set_fault(Some(fl));
        let (dp, dproof) = with_k3(|| sc::prove_batch_instances_ext(&fs, &gs, &mut t1));
        k3::set_fault(None);
        assert_eq!((&oproof.round_polys, &op), (&dproof.round_polys, &dp), "batch site {fl:?}");
        assert_eq!((&oproof.f_finals, &oproof.g_finals), (&dproof.f_finals, &dproof.g_finals), "batch site {fl:?}: finals");
        assert_eq!(t0.digest(), t1.digest(), "batch site {fl:?}: digest");
        assert_eq!(counts("sub.1to1.k3.batch").launch_failed, before.launch_failed + 1, "batch site {fl:?}: launch_failed");
        // SAFETY: no arguments.
        assert_eq!(unsafe { crate::gpu1to1::k3_ffi::zkml_1to1_k3_clear_error() }, 0, "batch site {fl:?}: clear");
        c += 1;
    }
    // Resident hooks: faults before and after the first fs.
    let n = 11;
    let (f, g, h) = (vals::ext(Vals::Random, 1 << n, 41), vals::ext(Vals::Random, 1 << n, 42), vals::ext(Vals::Random, 1 << n, 43));
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    let (rf, rg, rh) = (p.upload_ext(&f), p.upload_ext(&g), p.upload_ext(&h));
    let mut t0 = vals::transcript(3700);
    let o = sc::prove_ext(&f, &g, &mut t0);
    let mut t2 = vals::transcript(3700);
    let o3 = sc::prove3_ext(&f, &g, &h, &mut t2);
    let mut rfaults = faults_for(n);
    if cfg!(feature = "gk_test") {
        rfaults.push(Fault::CudaErr);
    }
    for fl in rfaults {
        let (b2, b3) = (counts("sub.1to1.k3.res2"), counts("sub.1to1.k3.res3"));
        let mut t1 = vals::transcript(3700);
        k3::set_fault(Some(fl));
        let d = with_k3(|| p.sumcheck_resident(&rf, &rg, &mut t1));
        k3::set_fault(None);
        assert_eq!((&o.1.round_polys, &o.2, o.3, o.4), (&d.proof.round_polys, &d.point, d.f_final, d.g_final), "res2 {fl:?}");
        assert_eq!(t0.digest(), t1.digest(), "res2 {fl:?}: digest");
        let mut t3 = vals::transcript(3700);
        k3::set_fault(Some(fl));
        let d3 = with_k3(|| p.sumcheck3_resident(&rf, &rg, &rh, &mut t3));
        k3::set_fault(None);
        assert_eq!((&o3.1.round_polys, &o3.2), (&d3.proof.round_polys, &d3.point), "res3 {fl:?}");
        assert_eq!((o3.3, o3.4, o3.5), (d3.f_final, d3.g_final, d3.h_final), "res3 {fl:?}: finals");
        assert_eq!(t2.digest(), t3.digest(), "res3 {fl:?}: digest");
        let (a2, a3) = (counts("sub.1to1.k3.res2"), counts("sub.1to1.k3.res3"));
        assert_eq!((a2.launch_failed, a3.launch_failed), (b2.launch_failed + 1, b3.launch_failed + 1), "res {fl:?}: launch_failed");
        // SAFETY: no arguments.
        assert_eq!(unsafe { crate::gpu1to1::k3_ffi::zkml_1to1_k3_clear_error() }, 0, "res {fl:?}: clear");
        c += 2;
    }
    c
}

/// Each batched and resident key shows `device > 0` after a call.
fn census_r4() -> usize {
    let (fs, gs) = batch_ops(3, 4, 5);
    let bb = counts("sub.1to1.k3.batch");
    let mut t = vals::transcript(2);
    let w = vec![<E as ark_ff::One>::one(); 3];
    k3::hook_batch(&fs, &gs, &w, &mut t).expect("hook_batch");
    let mut p = crate::gpu_pipeline::GpuPipeline::new();
    let f = vals::ext(Vals::Random, 1 << 8, 6);
    let (rf, rg) = (p.upload_ext(&f), p.upload_ext(&f));
    let (b2, b3) = (counts("sub.1to1.k3.res2"), counts("sub.1to1.k3.res3"));
    k3::hook_sumcheck_resident(&rf, &rg, &mut t).expect("res2");
    k3::hook_sumcheck3_resident(&rf, &rg, &rf, &mut t).expect("res3");
    for (key, before) in [("sub.1to1.k3.batch", bb), ("sub.1to1.k3.res2", b2), ("sub.1to1.k3.res3", b3)] {
        let a = counts(key);
        assert_eq!(a.device, before.device + 1, "{key}: device");
        assert_eq!(a.launch_failed, before.launch_failed, "{key}: no fallback");
        eprintln!("[K3-CENSUS] {key} device={} launch_failed={}", a.device, a.launch_failed);
    }
    3
}

/// While thread A's run (with a live tail) holds stream 0, a K3 call
/// from thread B gets `Err` at once and A still gives the pin bytes.
fn fallback_stream0_lease() -> usize {
    let n = 14;
    let f = vals::ext(Vals::Random, 1 << n, 51);
    let g = vals::ext(Vals::Random, 1 << n, 52);
    let mut t0 = vals::transcript(3800);
    let o = sc::prove_ext(&f, &g, &mut t0);
    let mut t1 = vals::transcript(3800);
    let (mut round, mut other) = (0usize, None);
    let t_start = std::time::Instant::now();
    let d = {
        let mut inner = k3::fs2(&mut t1);
        let mut fs = |m: &[E; 3]| {
            round += 1;
            if round == 6 {
                other = Some(std::thread::spawn(|| {
                    let a = vals::ext(Vals::Random, 16, 53);
                    let t = std::time::Instant::now();
                    let mut tb = vals::transcript(1);
                    let r = k3::prove2(Src::Host(&a), Src::Host(&a), &mut fs2_of(&mut tb));
                    (r.is_err(), t.elapsed())
                })
                .join()
                .expect("thread B"));
            }
            inner(m)
        };
        k3::prove2(Src::Host(&f), Src::Host(&g), &mut fs).expect("thread A prove2")
    };
    let (b_err, b_dt) = other.expect("thread B ran");
    assert!(b_err, "thread B: Err while A holds stream 0");
    assert!(b_dt < std::time::Duration::from_secs(1), "thread B returned at once: {b_dt:?}");
    assert!(t_start.elapsed() < std::time::Duration::from_secs(3), "no 10 s stall");
    assert_eq!((&o.1.round_polys, &o.2, o.3, o.4), (&d.proof.round_polys, &d.point, d.f_final, d.g_final), "thread A bytes");
    assert_eq!(t0.digest(), t1.digest(), "thread A digest");
    // After A ends, B's call runs on the device.
    let a = vals::ext(Vals::Random, 16, 54);
    let mut tb = vals::transcript(2);
    assert!(k3::prove2(Src::Host(&a), Src::Host(&a), &mut fs2_of(&mut tb)).is_ok(), "lease released");
    3
}

/// The pin round loop of `prove_batch_instances_ext` (`src/sumcheck_ext.rs`,
/// the lines after the powers), for given powers.
#[allow(clippy::type_complexity)]
fn pin_batched_rounds(fs: &[Vec<E>], gs: &[Vec<E>], powers: &[E], t: &mut Transcript) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, Vec<E>) {
    use ark_ff::Zero;
    let (m, n) = (fs.len(), fs[0].len().trailing_zeros() as usize);
    let (mut fes, mut ges) = (fs.to_vec(), gs.to_vec());
    let (mut rps, mut point) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let mut c = [E::zero(); 3];
        for h in 0..m {
            let rp = sc::round_poly_ext(&fes[h], &ges[h]);
            for x in 0..3 {
                c[x] += powers[h] * rp[x];
            }
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(t, &c);
        let r = crate::goldilocks::challenge_goldilocks2(t);
        rps.push(c);
        point.push(r);
        fes = fes.iter().map(|v| sc::fold_ext(v, r)).collect();
        ges = ges.iter().map(|v| sc::fold_ext(v, r)).collect();
    }
    (rps, point, fes.iter().map(|v| v[0]).collect(), ges.iter().map(|v| v[0]).collect())
}

/// One batched edge case: device == the pin round loop with the spec's powers;
/// n = 0 is `Shape` with no `fs` call (the hook then leaves it to the pin).
fn l15_batched(tag: &str, x: &crate::gpu1to1::edges::k3::BatchedSpec) {
    let (fs, gs, w) = (x.fs(), x.gs(), x.powers());
    let fa: Vec<Src<'_, E>> = fs.iter().map(|v| Src::Host(v.as_slice())).collect();
    let ga: Vec<Src<'_, E>> = gs.iter().map(|v| Src::Host(v.as_slice())).collect();
    if x.log_n == 0 {
        let mut calls = 0;
        let r = k3::prove2_batched(&fa, &ga, &w, &mut |_| {
            calls += 1;
            <E as ark_ff::Zero>::zero()
        });
        assert!(matches!(r, Err(crate::gpu1to1::core::DevErr::Shape(_))) && calls == 0, "{tag}: Shape, no fs");
        return;
    }
    let seed = x.seed ^ x.prior as u64;
    let mut t0 = vals::transcript(seed);
    let o = pin_batched_rounds(&fs, &gs, &w, &mut t0);
    let mut t1 = vals::transcript(seed);
    let d = k3::prove2_batched(&fa, &ga, &w, &mut fs2_of(&mut t1)).unwrap_or_else(|e| panic!("{tag}: {e:?}"));
    assert_eq!(o, d, "{tag}: rounds, point, finals");
    assert_eq!(t0.digest(), t1.digest(), "{tag}: digest");
}

