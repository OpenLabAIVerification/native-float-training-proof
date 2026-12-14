#![cfg(test)]
//! K6: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case compares device, model (`model::k6`) and the arkworks or pin
//! oracle, element by element, and checks raw output limbs `< p` before any
//! conversion.
//! The device entry is test-only (`gk_test`); without it every case fails.
#![allow(dead_code)]

use crate::gpu1to1::core::{B, E};
use crate::gpu1to1::model::k6 as m;
use crate::spec_gl::S;
use ark_ff::{Field, PrimeField};
use zkml_reduction::committed_cast_lean as ccl;
use zkml_reduction::committed_requant_skeleton as skel;
use zkml_reduction::committed_wide_exp as cwe;
use zkml_reduction::stark::requant_ext as rx;

type CaseFn = fn() -> Result<usize, String>;

/// The cases (`edges::k6` adds its own): name, body (elements checked).
const CASES: &[(&str, CaseFn)] = &[
    ("gl_neg", case_neg),
    ("gl_pow", case_pow),
    ("gl_inv", case_inv),
    ("gl2_neg", case_gl2_neg),
    ("gl2_pow", case_gl2_pow),
    ("gl2_inv", case_gl2_inv),
    ("gl_from_i64", case_from_i64),
    ("gl_from_i128", case_from_i128),
    ("gl_centred_i128", case_centred),
    ("i128_round_div", case_round_div),
    ("embed_i128", case_embed),
];

/// Fallback cases: err flags and a stale CUDA error.
const FALLBACK: &[(&str, CaseFn)] = &[("err_flags", case_err_flags), ("stale_error", case_stale_error)];

/// Census case: no `Probe` site moves for a K6 call.
const CENSUS: &[(&str, CaseFn)] = &[("no_probe", case_no_probe)];

fn run(table: &[(&str, CaseFn)], what: &str) {
    assert!(!table.is_empty(), "k6: no {what} cases");
    let mut bad = Vec::new();
    for (name, f) in table {
        match f() {
            Ok(n) => eprintln!("[k6 G-K] {what} {name}: pass, {n} elements"),
            Err(e) => {
                eprintln!("[k6 G-K] {what} {name}: FAIL {e}");
                bad.push(*name);
            }
        }
    }
    assert!(bad.is_empty(), "k6 {what}: failed cases {bad:?}");
}

#[cfg(feature = "gk_test")]
fn apply(op: u32, input: &[u64], n: usize) -> Result<(Vec<u64>, Vec<u32>), String> {
    use crate::gpu1to1::k2::{Class, DevBuf, Stream};
    use crate::gpu1to1::k6_ffi as ffi;
    let wo = [1usize, 1, 1, 2, 2, 2, 1, 1, 2, 2, 1][op as usize];
    let d_in = DevBuf::<u64>::upload(input, Class::Work).map_err(|e| format!("{e:?}"))?;
    let mut d_out = DevBuf::<u64>::zeroed((n * wo).max(1), Class::Work).map_err(|e| format!("{e:?}"))?;
    let mut d_err = DevBuf::<u32>::zeroed(n.max(1), Class::Work).map_err(|e| format!("{e:?}"))?;
    let s = Stream::main();
    // SAFETY: buffers hold n * in_w, n * out_w and n words.
    let rc = unsafe { ffi::zkml_1to1_k6_apply(op, d_in.ptr(), d_out.ptr_mut(), n, d_err.ptr_mut() as *mut i32, s.raw()) };
    if rc != 0 {
        return Err(format!("apply op {op} rc {rc}"));
    }
    s.sync().map_err(|e| format!("{e:?}"))?;
    let mut out = d_out.download().map_err(|e| format!("{e:?}"))?;
    out.truncate(n * wo);
    let mut err = d_err.download().map_err(|e| format!("{e:?}"))?;
    err.truncate(n);
    Ok((out, err))
}

#[cfg(not(feature = "gk_test"))]
fn apply(_op: u32, _input: &[u64], _n: usize) -> Result<(Vec<u64>, Vec<u32>), String> {
    Err("the K6 device entry needs --features gk_test".into())
}

fn b(x: u64) -> B {
    B::from(x)
}
fn u(x: B) -> u64 {
    x.into_bigint().0[0]
}
fn e(s: S) -> E {
    E::new(b(s[0]), b(s[1]))
}
fn su(x: E) -> S {
    [u(x.c0), u(x.c1)]
}
fn split(x: i128) -> [u64; 2] {
    [x as u64, ((x as u128) >> 64) as u64]
}
fn join(lo: u64, hi: u64) -> i128 {
    (((hi as u128) << 64) | lo as u128) as i128
}

fn canon(name: &str, i: usize, v: &[u64]) -> Result<(), String> {
    match v.iter().find(|&&x| x >= m::P) {
        Some(x) => Err(format!("{name}[{i}]: non-canonical limb {x:#x}")),
        None => Ok(()),
    }
}

fn eq3<T: PartialEq + std::fmt::Debug>(name: &str, i: usize, dev: T, model: T, oracle: T) -> Result<(), String> {
    if dev != model || model != oracle {
        return Err(format!("{name}[{i}]: dev {dev:?} model {model:?} oracle {oracle:?}"));
    }
    Ok(())
}

fn no_err(name: &str, err: &[u32], expect: impl Fn(usize) -> bool) -> Result<(), String> {
    for (i, &f) in err.iter().enumerate() {
        if (f != 0) != expect(i) {
            return Err(format!("{name}[{i}]: err flag {f}, expected {}", expect(i)));
        }
    }
    Ok(())
}

fn case_neg() -> Result<usize, String> {
    let xs = m::base_edges();
    let (out, err) = apply(0, &xs, xs.len())?;
    no_err("neg", &err, |_| false)?;
    for (i, &a) in xs.iter().enumerate() {
        canon("neg", i, &out[i..i + 1])?;
        eq3("neg", i, out[i], m::neg(a), u(-b(a)))?;
    }
    Ok(xs.len())
}

fn case_pow() -> Result<usize, String> {
    let mut input = Vec::new();
    let mut pairs = Vec::new();
    for &a in &m::base_edges() {
        for &x in &m::exp_edges() {
            input.extend([a, x]);
            pairs.push((a, x));
        }
    }
    let (out, err) = apply(1, &input, pairs.len())?;
    no_err("pow", &err, |_| false)?;
    for (i, &(a, x)) in pairs.iter().enumerate() {
        canon("pow", i, &out[i..i + 1])?;
        eq3("pow", i, out[i], m::pow(a, x), u(b(a).pow([x])))?;
    }
    Ok(pairs.len())
}

fn case_inv() -> Result<usize, String> {
    let xs = m::base_edges();
    let (out, err) = apply(2, &xs, xs.len())?;
    no_err("inv", &err, |i| xs[i] == 0)?;
    for (i, &a) in xs.iter().enumerate() {
        canon("inv", i, &out[i..i + 1])?;
        let oracle = b(a).inverse().map(u).unwrap_or(0);
        eq3("inv", i, out[i], m::inv(a).unwrap_or(0), oracle)?;
        if a != 0 {
            eq3("finv", i, out[i] as u128, skel::finv(a as u128), skel::finv(a as u128))?;
        }
    }
    Ok(xs.len())
}

fn ext_input() -> (Vec<S>, Vec<u64>) {
    let xs = m::ext_edges();
    let flat = xs.iter().flat_map(|s| [s[0], s[1]]).collect();
    (xs, flat)
}

fn case_gl2_neg() -> Result<usize, String> {
    let (xs, flat) = ext_input();
    let (out, err) = apply(3, &flat, xs.len())?;
    no_err("gl2_neg", &err, |_| false)?;
    for (i, &a) in xs.iter().enumerate() {
        canon("gl2_neg", i, &out[2 * i..2 * i + 2])?;
        eq3("gl2_neg", i, [out[2 * i], out[2 * i + 1]], m::s_neg(a), su(-e(a)))?;
    }
    Ok(xs.len())
}

fn case_gl2_pow() -> Result<usize, String> {
    let mut input = Vec::new();
    let mut pairs = Vec::new();
    for &a in &m::ext_edges() {
        for &x in &m::exp_edges() {
            input.extend([a[0], a[1], x]);
            pairs.push((a, x));
        }
    }
    let (out, err) = apply(4, &input, pairs.len())?;
    no_err("gl2_pow", &err, |_| false)?;
    for (i, &(a, x)) in pairs.iter().enumerate() {
        canon("gl2_pow", i, &out[2 * i..2 * i + 2])?;
        eq3("gl2_pow", i, [out[2 * i], out[2 * i + 1]], m::s_pow(a, x), su(e(a).pow([x])))?;
    }
    Ok(pairs.len())
}

fn case_gl2_inv() -> Result<usize, String> {
    let (xs, flat) = ext_input();
    let (out, err) = apply(5, &flat, xs.len())?;
    no_err("gl2_inv", &err, |i| xs[i] == [0, 0])?;
    for (i, &a) in xs.iter().enumerate() {
        let d = [out[2 * i], out[2 * i + 1]];
        canon("gl2_inv", i, &d)?;
        let oracle = e(a).inverse().map(su).unwrap_or([0, 0]);
        eq3("gl2_inv", i, d, m::s_inv(a).unwrap_or([0, 0]), oracle)?;
        if a != [0, 0] && crate::spec_gl::s_mul(a, d) != crate::spec_gl::ONE {
            return Err(format!("gl2_inv[{i}]: a * inv(a) != 1"));
        }
    }
    Ok(xs.len())
}

fn case_from_i64() -> Result<usize, String> {
    let xs = m::i64_edges();
    let flat: Vec<u64> = xs.iter().map(|&x| x as u64).collect();
    let (out, err) = apply(6, &flat, xs.len())?;
    no_err("from_i64", &err, |_| false)?;
    for (i, &x) in xs.iter().enumerate() {
        canon("from_i64", i, &out[i..i + 1])?;
        eq3("from_i64", i, out[i], m::from_i64(x), u(B::from(x)))?;
    }
    Ok(xs.len())
}

fn i128_input() -> (Vec<i128>, Vec<u64>) {
    // `-v` of i128::MIN in the pin overflows with debug checks; run release.
    let xs: Vec<i128> = m::i128_edges().into_iter().filter(|&x| x != i128::MIN || !cfg!(debug_assertions)).collect();
    let flat = xs.iter().flat_map(|&x| split(x)).collect();
    (xs, flat)
}

fn case_from_i128() -> Result<usize, String> {
    let (xs, flat) = i128_input();
    let (out, err) = apply(7, &flat, xs.len())?;
    no_err("from_i128", &err, |_| false)?;
    for (i, &x) in xs.iter().enumerate() {
        canon("from_i128", i, &out[i..i + 1])?;
        eq3("from_i128", i, out[i] as u128, m::from_i128(x) as u128, skel::fp(x))?;
    }
    Ok(xs.len())
}

fn case_centred() -> Result<usize, String> {
    let xs = m::base_edges();
    let (out, err) = apply(8, &xs, xs.len())?;
    no_err("centred", &err, |_| false)?;
    for (i, &v) in xs.iter().enumerate() {
        let d = join(out[2 * i], out[2 * i + 1]);
        let oracle = rx::centred_i128(b(v)).ok_or(format!("centred[{i}]: pin None"))?;
        eq3("centred", i, d, m::centred_i128(v), oracle)?;
    }
    Ok(xs.len())
}

fn case_round_div() -> Result<usize, String> {
    let cases = m::round_div_edges();
    let flat: Vec<u64> = cases.iter().flat_map(|&(n, d)| [split(n), split(d)].concat()).collect();
    let (out, err) = apply(9, &flat, cases.len())?;
    no_err("round_div", &err, |_| false)?;
    let mut ties = 0;
    for (i, &(n, d)) in cases.iter().enumerate() {
        let dev = join(out[2 * i], out[2 * i + 1]);
        eq3("round_div", i, dev, m::round_div(n, d).unwrap_or(i128::MIN), rx::round_div_i128(n, d))?;
        eq3("skel round_div", i, dev, dev, skel::round_div(n, d))?;
        if 2 * (n % d) == d || 2 * (n % d) == -d {
            ties += 1;
        }
    }
    if ties < 20 {
        return Err(format!("round_div: only {ties} tie cases"));
    }
    Ok(cases.len())
}

fn case_embed() -> Result<usize, String> {
    let (xs, flat) = i128_input();
    let (out, err) = apply(10, &flat, xs.len())?;
    no_err("embed", &err, |_| false)?;
    let mut swapped = 0;
    for (i, &x) in xs.iter().enumerate() {
        canon("embed", i, &out[i..i + 1])?;
        let model = m::embed_i128(x);
        eq3("embed requant_ext", i, out[i], model, u(rx::embed_i128(x)))?;
        eq3("embed cast_lean", i, out[i], model, u(ccl::embed_i128(x)))?;
        eq3("embed wide_exp", i, out[i], model, u(cwe::embed_i128(x)))?;
        if out[i] != m::from_i128(x) {
            swapped += 1;
        }
    }
    if swapped < 8 {
        return Err(format!("embed: only {swapped} edges tell embed from from_i128"));
    }
    Ok(xs.len())
}

fn case_err_flags() -> Result<usize, String> {
    let (out, err) = apply(2, &[0, 5], 2)?;
    if err != [1, 0] || out[0] != 0 {
        return Err(format!("inv(0): out {out:?} err {err:?}"));
    }
    let (out, err) = apply(5, &[0, 0, 1, 0], 2)?;
    if err != [1, 0] || out[..2] != [0, 0] || out[2..] != [1, 0] {
        return Err(format!("gl2_inv(0): out {out:?} err {err:?}"));
    }
    let mut flat = Vec::new();
    for (n, d) in [(5i128, 0i128), (5, -3), (7, 2)] {
        flat.extend(split(n));
        flat.extend(split(d));
    }
    let (out, err) = apply(9, &flat, 3)?;
    if err != [1, 1, 0] || out[..4] != [0, 0, 0, 0] || join(out[4], out[5]) != 3 {
        return Err(format!("round_div d <= 0: out {out:?} err {err:?}"));
    }
    after_clean("err_flags")?;
    Ok(7)
}

#[cfg(feature = "gk_test")]
fn case_stale_error() -> Result<usize, String> {
    // SAFETY: no arguments.
    let rc = unsafe { crate::gpu1to1::k6_ffi::zkml_1to1_k6_test_fault() };
    if rc == 0 {
        return Err("the fault entry left no pending error".into());
    }
    // The entry clears the stale error first, then runs.
    let (out, err) = apply(0, &[1, 0], 2)?;
    if out != [m::P - 1, 0] || err != [0, 0] {
        return Err(format!("after a stale error: out {out:?} err {err:?}"));
    }
    after_clean("stale_error")?;
    Ok(2)
}

#[cfg(not(feature = "gk_test"))]
fn case_stale_error() -> Result<usize, String> {
    Err("needs --features gk_test".into())
}

fn after_clean(name: &str) -> Result<(), String> {
    let rc = crate::gpu1to1::k6_ffi::clear_error();
    if rc != 0 { Err(format!("{name}: CUDA error {rc} pending after the call")) } else { Ok(()) }
}

fn case_no_probe() -> Result<usize, String> {
    let before = crate::gpu_dispatch::snapshot();
    let xs = m::base_edges();
    apply(2, &xs, xs.len())?;
    let after = crate::gpu_dispatch::snapshot();
    if before != after {
        return Err("a K6 call moved the census".into());
    }
    for (f, src) in [("k6.rs", include_str!("../k6.rs")), ("k6_ffi.rs", include_str!("../k6_ffi.rs"))] {
        if src.contains("Probe::new(") || src.contains("1TO1-FALLBACK") {
            return Err(format!("{f} has a probe or a fallback line"));
        }
    }
    Ok(xs.len())
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k6_gk_edges() {
    run(CASES, "edges");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k6_gk_fallback() {
    run(FALLBACK, "fallback");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k6_census_fires() {
    run(CENSUS, "census");
}
