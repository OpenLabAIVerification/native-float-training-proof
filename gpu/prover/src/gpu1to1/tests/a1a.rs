#![cfg(test)]
//! A1A: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Run with `--features gk_test` the raw-byte and planted-error checks
//! need the test-only entries; without them each test fails closed.

use crate::committed_wide_exp::{build_witness, N_COLS};
use crate::gpu1to1::a1a::{self, Fault, FAULT};
use crate::gpu1to1::model::a1a as model;
use crate::gpu1to1::model::a1a::fixtures::{self, assert_same_witness, Case};

/// The case sources (`edges::a1a` and these).
const CASES: &[&str] = &[
    "fixtures::cases: shapes (1,1) (2,3) (4,4) (4,5) (5,6) (6,7) (10,10); masks None, Some(0), Some(2^nrv); SMALL and attn_exp_cfg(6)",
    "fixtures::cases: u at 0, 2^live-1, 2^live, 2^(live+hib)-1; refusals; att edges; wide table",
    "a1a_inv_exhaustive: hib 9 and 19 against arkworks inverse",
];

const KEY: &str = "sub.1to1.a1a.witness";

fn counts() -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == KEY).map(|(_, c)| c).unwrap_or_default()
}

#[cfg(feature = "gk_test")]
fn raw(ptr: *const u64, n: usize) -> Vec<u64> {
    let mut v = vec![0u64; n];
    // SAFETY: `ptr` is a live device buffer of `n` u64.
    let rc = unsafe { crate::gpu1to1::a1a_ffi::zkml_1to1_a1a_test_d2h(v.as_mut_ptr(), ptr, n) };
    assert_eq!(rc, 0, "test d2h");
    v
}

#[cfg(not(feature = "gk_test"))]
fn raw(_ptr: *const u64, _n: usize) -> Vec<u64> {
    panic!("a1a G-K needs --features gk_test (raw device bytes)");
}

fn inv_exhaustive(hib: u32) {
    use ark_ff::Field;
    let v = a1a::inv_table(hib).expect("inverse table");
    assert_eq!(v.len(), (1usize << hib) + 1);
    let got = raw(v.ptr(), v.len());
    let want = model::inv_table(hib);
    for (k, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let ark = if k == 0 {
            0
        } else {
            crate::spec_gl::to_u64(crate::gpu1to1::core::B::from(k as u64).inverse().expect("k > 0"))
        };
        assert!(g == w && g == ark, "inv[{k}] hib {hib}: dev {g} model {w} ark {ark}");
    }
    eprintln!("a1a_inv_exhaustive hib={hib}: {} entries equal", got.len());
}

/// Device == model == pin, element by element on the raw device bytes.
fn check_case(c: &Case) -> bool {
    let pin = build_witness(&c.p, c.tab, &c.s_max, &c.rho);
    let mdl = model::model_build_witness(&c.p, c.tab, &c.s_max, &c.rho);
    let dev = a1a::device_witness(&c.p, c.tab, &c.s_max, &c.rho);
    match (&pin, &mdl, &dev) {
        (Some(w), Ok(m), Ok(d)) => {
            assert_same_witness(m, w, &format!("{}: model", c.name));
            assert_same_witness(&d.wit, w, &format!("{}: device", c.name));
            let sh = model::shape(&c.p, c.tab, c.s_max.len(), c.rho.len()).expect("shape");
            let (o, denom) = model::model_u64(&sh, &c.rho, &c.tab.t).expect("model u64");
            assert_eq!(denom, d.wit.denom, "{}: denom", c.name);
            assert_eq!(d.bufs.len(), N_COLS + 1, "{}", c.name);
            for (k, b) in d.bufs.iter().enumerate() {
                let want = if k < N_COLS { &o.cols[k] } else { &o.mm };
                let got = raw(b.ptr(), b.len());
                assert!(got == *want, "{}: raw device column {k} differs from the model", c.name);
                assert!(got.iter().all(|&x| x < model::P), "{}: column {k} not canonical", c.name);
            }
            true
        }
        (None, Err(_), Err(crate::gpu1to1::core::DevErr::Shape(_))) => false,
        _ => panic!(
            "{}: pin {} model {:?} device {:?}",
            c.name,
            pin.is_some(),
            mdl.as_ref().err(),
            dev.as_ref().err()
        ),
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1a_gk_edges() {
    assert!(!CASES.is_empty(), "a1a: no G-K edge cases yet (day-0 stub)");
    inv_exhaustive(9);
    inv_exhaustive(19);
    let cases = fixtures::cases(true, true);
    assert!(!cases.is_empty());
    let (mut ok, mut refused) = (0usize, 0usize);
    for c in &cases {
        if check_case(c) { ok += 1 } else { refused += 1 }
        // The hook agrees: Some(pin witness), or None on a refusal.
        let pin = build_witness(&c.p, c.tab, &c.s_max, &c.rho);
        let hook = a1a::hook_build_witness(&c.p, c.tab, &c.s_max, &c.rho);
        match (&pin, &hook) {
            (Some(w), Some(h)) => assert_same_witness(h, w, &format!("{}: hook", c.name)),
            (None, None) => {}
            _ => panic!("{}: hook {} pin {}", c.name, hook.is_some(), pin.is_some()),
        }
        assert_eq!(crate::gpu1to1::a1a_ffi::clear_error(), 0, "{}: CUDA error left pending", c.name);
    }
    eprintln!("a1a_gk_edges: dev_cases={} ok={ok} refused={refused}", cases.len());
    assert!(ok >= 90 && refused >= 19, "case mix moved: ok={ok} refused={refused}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1a_gk_fallback() {
    assert!(!CASES.is_empty(), "a1a: no G-K fallback cases yet (day-0 stub)");
    #[cfg(not(feature = "gk_test"))]
    panic!("a1a_gk_fallback needs --features gk_test (planted CUDA error)");
    #[cfg(feature = "gk_test")]
    {
        // The plant works: a pending error is visible until cleared.
        // SAFETY: no arguments.
        unsafe { crate::gpu1to1::a1a_ffi::zkml_1to1_a1a_plant_error() };
        assert_ne!(crate::gpu1to1::a1a_ffi::clear_error(), 0, "the planted error is not visible");
        assert_eq!(crate::gpu1to1::a1a_ffi::clear_error(), 0);
        let all = fixtures::cases(false, false);
        let picks: Vec<&Case> = all.iter().filter(|c| !c.name.starts_with("refuse")).step_by(9).collect();
        assert!(picks.len() >= 4);
        let faults =
            [Fault::Upload, Fault::Inv, Fault::Launch, Fault::DErr, Fault::SegSum, Fault::Download, Fault::Publish];
        for &f in &faults {
            for c in &picks {
                let pin = build_witness(&c.p, c.tab, &c.s_max, &c.rho).expect("honest");
                let before = counts();
                FAULT.with(|x| x.set(Some(f)));
                let hook = a1a::hook_build_witness(&c.p, c.tab, &c.s_max, &c.rho);
                FAULT.with(|x| x.set(None));
                assert!(hook.is_none(), "{f:?} {}: a fault must fall back", c.name);
                assert_eq!(crate::gpu1to1::a1a_ffi::clear_error(), 0, "{f:?} {}: CUDA error left pending", c.name);
                let after = counts();
                assert_eq!(after.launch_failed, before.launch_failed + 1, "{f:?} {}: census", c.name);
                assert_eq!(after.device, before.device, "{f:?} {}: census device", c.name);
                // The pin body then runs, as at the hook site; the next call fires.
                let w = a1a::hook_build_witness(&c.p, c.tab, &c.s_max, &c.rho).expect("device after a fault");
                assert_same_witness(&w, &pin, &format!("{f:?} {}: after", c.name));
            }
        }
        eprintln!("a1a_gk_fallback: {} faults x {} cases", faults.len(), picks.len());
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1a_census_fires() {
    assert!(!CASES.is_empty(), "a1a: no census case yet (day-0 stub)");
    let all = fixtures::cases(false, false);
    let honest: Vec<&Case> = all.iter().filter(|c| c.name.starts_with("honest")).collect();
    let before = counts();
    for c in &honest {
        let pin = build_witness(&c.p, c.tab, &c.s_max, &c.rho).expect("honest");
        let w = a1a::hook_build_witness(&c.p, c.tab, &c.s_max, &c.rho).expect("device");
        assert_same_witness(&w, &pin, &c.name);
    }
    let after = counts();
    assert_eq!(after.device - before.device, honest.len() as u64, "census device count");
    assert_eq!(after.launch_failed, before.launch_failed, "census launch_failed");
    eprintln!("a1a_census_fires: device +{}", after.device - before.device);
}
