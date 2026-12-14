#![cfg(test)]
//! K1: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case runs a host op of `k1.rs` and compares the device output with the
//! model (`model::k1`) and, where one exists, the pin oracle, element by
//! element. Output limbs are read raw and checked `< p` before any conversion.
//! Run with `ZKML_1TO1_GATE=1` so the scatter duplicate case runs.
#![allow(dead_code)]

use crate::gpu1to1::core::{B, DevElem, DevErr, E};
use crate::gpu1to1::k1::{self, MapOp, ScanKind, ZeroPolicy, ZipOp};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::DevView;
use crate::gpu1to1::model::k1 as m;
use crate::gpu1to1::model::k6 as k6m;
use crate::spec_gl::{self, S};
use ark_ff::PrimeField;
use zkml_reduction::committed_cast_logup as logup;
use zkml_reduction::committed_wide_exp as cwe;

type R = Result<usize, String>;
type CaseFn = fn() -> R;

/// The cases (`edges::k1` adds its own): name, body (elements checked).
const CASES: &[(&str, CaseFn)] = &[
    ("map", case_map),
    ("zip", case_zip),
    ("lift_counts", case_lift_counts),
    ("lookup_wvals", case_lookup_wvals),
    ("scan", case_scan),
    ("scan_big", case_scan_big),
    ("scan_frozen", case_scan_frozen),
    ("sum", case_sum),
    ("seg_sum", case_seg_sum),
    ("seg_sum_wide", case_seg_wide),
    ("gather_scatter", case_gather_scatter),
    ("histogram", case_histogram),
    ("histogram_limits", case_histogram_limits),
    ("batch_inverse", case_batch_inverse),
    ("batch_inverse_c_hinv", case_c_hinv),
    ("batch_inverse_mask", case_mask),
];

/// Fallback cases: a forced CUDA failure in each op.
const FALLBACK: &[(&str, CaseFn)] = &[("forced_fault_each_op", case_fault)];

/// Census case: no `Probe` site moves for a K1 call.
const CENSUS: &[(&str, CaseFn)] = &[("no_probe", case_no_probe)];

fn run(table: &[(&str, CaseFn)], what: &str) {
    assert!(!table.is_empty(), "k1: no {what} cases");
    let mut bad = Vec::new();
    for (name, f) in table {
        let t = std::time::Instant::now();
        match f() {
            Ok(n) => eprintln!("[k1 G-K] {what} {name}: pass, {n} elements, {:.2}s", t.elapsed().as_secs_f64()),
            Err(e) => {
                eprintln!("[k1 G-K] {what} {name}: FAIL {e}");
                bad.push(*name);
            }
        }
        let rc = crate::gpu1to1::k1_ffi::clear_error();
        if rc != 0 {
            eprintln!("[k1 G-K] {what} {name}: FAIL CUDA error {rc} pending after the case");
            bad.push(*name);
        }
    }
    assert!(bad.is_empty(), "k1 {what}: failed cases {bad:?}");
}

// ---- device helpers -------------------------------------------------------

fn st() -> Stream {
    Stream::main()
}
fn er<T>(r: Result<T, DevErr>) -> Result<T, String> {
    r.map_err(|e| format!("{e:?}"))
}
fn bs(x: &[u64]) -> Vec<B> {
    x.iter().map(|&v| B::from(v)).collect()
}
fn es(x: &[S]) -> Vec<E> {
    x.iter().map(|s| E::new(B::from(s[0]), B::from(s[1]))).collect()
}
fn view<T: DevElem>(x: &[T]) -> Result<DevView<T>, String> {
    Ok(er(DevBuf::upload(x, Class::Work))?.view())
}
fn vb(x: &[u64]) -> Result<DevView<B>, String> {
    view(&bs(x))
}
fn ve(x: &[S]) -> Result<DevView<E>, String> {
    view(&es(x))
}
fn out<T: DevElem>(n: usize) -> Result<DevBuf<T>, String> {
    er(DevBuf::<T>::zeroed(n, Class::Work))
}

/// The raw device words of a buffer (no `B::from` reduction on the way).
fn raw<T: DevElem>(b: &DevBuf<T>) -> Result<Vec<u64>, String> {
    let words = b.len() * T::BYTES / 8;
    let mut v = vec![0u64; words];
    if words == 0 {
        return Ok(v);
    }
    // SAFETY: the buffer holds `words` u64 words.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(
            v.as_mut_ptr() as *mut std::ffi::c_void,
            b.ptr() as *const std::ffi::c_void,
            words * 8,
            st().raw(),
        )
    };
    if rc != 0 { Err(format!("d2h rc {rc}")) } else { Ok(v) }
}

fn canon(name: &str, v: &[u64]) -> Result<(), String> {
    match v.iter().position(|&x| x >= k6m::P) {
        Some(i) => Err(format!("{name}: non-canonical limb {:#x} at word {i}", v[i])),
        None => Ok(()),
    }
}
fn raw_b(name: &str, b: &DevBuf<B>) -> Result<Vec<u64>, String> {
    let v = raw(b)?;
    canon(name, &v)?;
    Ok(v)
}
fn raw_e(name: &str, b: &DevBuf<E>) -> Result<Vec<S>, String> {
    let v = raw(b)?;
    canon(name, &v)?;
    Ok(v.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
}
fn cmp<T: PartialEq + std::fmt::Debug>(name: &str, dev: &[T], model: &[T]) -> Result<(), String> {
    if dev.len() != model.len() {
        return Err(format!("{name}: length dev {} model {}", dev.len(), model.len()));
    }
    match dev.iter().zip(model).position(|(a, b)| a != b) {
        Some(i) => Err(format!("{name}[{i}]: dev {:?} model {:?}", dev[i], model[i])),
        None => Ok(()),
    }
}
fn u(x: B) -> u64 {
    x.into_bigint().0[0]
}
fn su(x: E) -> S {
    [u(x.c0), u(x.c1)]
}
fn shape(r: Result<(), DevErr>, name: &str) -> Result<(), String> {
    match r {
        Err(DevErr::Shape(_)) => Ok(()),
        other => Err(format!("{name}: expected Err(Shape), got {other:?}")),
    }
}

const MAP_OPS: [MapOp; 6] = [MapOp::Neg, MapOp::Square, MapOp::AddC, MapOp::SubC, MapOp::MulC, MapOp::CSub];
const ZIP_OPS: [ZipOp; 5] = [ZipOp::Add, ZipOp::Sub, ZipOp::Mul, ZipOp::MulAddC, ZipOp::AxpyC];

fn lens() -> Vec<usize> {
    m::LENS.to_vec()
}

// ---- cases ----------------------------------------------------------------

fn case_map() -> R {
    let mut n_el = 0;
    for &n in &lens() {
        let x = m::vals(n, 11);
        let xe = m::ext_vals(n, 12);
        let (dx, dxe) = (vb(&x)?, ve(&xe)?);
        for op in MAP_OPS {
            let c = 0xDEAD_BEEF_1234u64;
            let mut o = out::<B>(n)?;
            er(k1::map(op, &dx, B::from(c), &mut o, st()))?;
            cmp(&format!("map_b {op:?} n {n}"), &raw_b("map_b", &o)?, &m::map_b(op as u32, &x, c))?;
            let ce = [7, k6m::P - 1];
            let mut oe = out::<E>(n)?;
            er(k1::map(op, &dxe, es(&[ce])[0], &mut oe, st()))?;
            cmp(&format!("map_e {op:?} n {n}"), &raw_e("map_e", &oe)?, &m::map_e(op as u32, &xe, ce))?;
            n_el += 2 * n;
        }
        let mut o = out::<B>(n)?;
        shape(k1::map(MapOp::LiftBase, &dx, B::from(0u64), &mut o, st()), "map LiftBase")?;
    }
    // Neg of 0 must stay 0 (canonical), not p.
    let mut o = out::<B>(3)?;
    er(k1::map(MapOp::Neg, &vb(&[0, 1, 0])?, B::from(0u64), &mut o, st()))?;
    cmp("neg 0", &raw_b("neg", &o)?, &[0, k6m::P - 1, 0])?;
    let mut o = out::<B>(2)?;
    shape(k1::map(MapOp::Neg, &vb(&[1, 2, 3])?, B::from(0u64), &mut o, st()), "map length")?;
    Ok(n_el)
}

fn case_zip() -> R {
    let mut n_el = 0;
    for &n in &lens() {
        let (a, b) = (m::vals(n, 21), m::vals(n, 22));
        let (ae, be) = (m::ext_vals(n, 23), m::ext_vals(n, 24));
        let (da, db, dae, dbe) = (vb(&a)?, vb(&b)?, ve(&ae)?, ve(&be)?);
        let c = 0x0123_4567_89ab_cdefu64 % k6m::P;
        let ce = [3, 0xFFFF_FFFF];
        for op in ZIP_OPS {
            let mut o = out::<B>(n)?;
            er(k1::zip(op, &da, &db, B::from(c), &mut o, st()))?;
            cmp(&format!("zip_b {op:?} n {n}"), &raw_b("zip_b", &o)?, &m::zip_b(op as u32, &a, &b, c))?;
            let mut oe = out::<E>(n)?;
            er(k1::zip(op, &dae, &dbe, es(&[ce])[0], &mut oe, st()))?;
            cmp(&format!("zip_e {op:?} n {n}"), &raw_e("zip_e", &oe)?, &m::zip_e(op as u32, &ae, &be, ce))?;
            let mut ob = out::<E>(n)?;
            er(k1::zip_base_ext(op, &da, &dbe, es(&[ce])[0], &mut ob, st()))?;
            cmp(&format!("zip_be {op:?} n {n}"), &raw_e("zip_be", &ob)?, &m::zip_be(op as u32, &a, &be, ce))?;
            n_el += 3 * n;
        }
    }
    let mut o = out::<B>(4)?;
    shape(k1::zip(ZipOp::Add, &vb(&[1, 2, 3, 4])?, &vb(&[1])?, B::from(0u64), &mut o, st()), "zip length")?;
    Ok(n_el)
}

fn case_lift_counts() -> R {
    let mut n_el = 0;
    for &n in &lens() {
        let x = m::vals(n, 31);
        let mut o = out::<E>(n)?;
        er(k1::lift(&vb(&x)?, &mut o, st()))?;
        let pin: Vec<S> = x.iter().map(|&v| su(zkml_reduction::goldilocks::lift(B::from(v)))).collect();
        cmp(&format!("lift n {n}"), &raw_e("lift", &o)?, &m::lift(&x))?;
        cmp(&format!("lift pin n {n}"), &m::lift(&x), &pin)?;
        let c: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | (i & 1) << 63).collect();
        let mut ob = out::<B>(n)?;
        er(k1::counts_to_field(&view(&c)?, &mut ob, st()))?;
        let pin: Vec<u64> = c.iter().map(|&v| u(B::from(v))).collect();
        cmp(&format!("counts_to_field n {n}"), &raw_b("counts", &ob)?, &m::counts_to_field(&c))?;
        cmp(&format!("counts_to_field pin n {n}"), &m::counts_to_field(&c), &pin)?;
        n_el += 2 * n;
    }
    Ok(n_el)
}

/// The A2c composition `lookup_wvals` (src/committed_cast_lean.rs:529-558):
/// `a + lambda * q` (AxpyC), `col + tag` (AddC), `tag` (MapOp::AddC on 0).
fn case_lookup_wvals() -> R {
    let n = 1000;
    let (a, q, col) = (m::vals(n, 41), m::vals(n, 42), m::vals(n, 43));
    let (lambda, tag) = (m::vals(1, 44)[0] ^ 0x5555, 0x1234_5678u64);
    let (lambda, tag) = (lambda % k6m::P, tag);
    let pin_fold: Vec<u64> = (0..n).map(|i| u(B::from(a[i]) + B::from(lambda) * B::from(q[i]))).collect();
    let pin_range: Vec<u64> = (0..n).map(|i| u(B::from(col[i]) + B::from(tag))).collect();
    let mut o = out::<B>(n)?;
    er(k1::zip(ZipOp::AxpyC, &vb(&a)?, &vb(&q)?, B::from(lambda), &mut o, st()))?;
    cmp("wvals fold", &raw_b("fold", &o)?, &pin_fold)?;
    let mut o = out::<B>(n)?;
    er(k1::map(MapOp::AddC, &vb(&col)?, B::from(tag), &mut o, st()))?;
    cmp("wvals range", &raw_b("range", &o)?, &pin_range)?;
    let mut o = out::<B>(n)?;
    er(k1::map(MapOp::AddC, &vb(&vec![0; n])?, B::from(tag), &mut o, st()))?;
    cmp("wvals pad", &raw_b("pad", &o)?, &vec![tag; n])?;
    Ok(3 * n)
}

const KINDS: [ScanKind; 4] = [ScanKind::SumIncl, ScanKind::SumExcl, ScanKind::ProdIncl, ScanKind::ProdExcl];

fn scan_check(n: usize, seed: u64) -> R {
    let x = m::vals(n, seed);
    let xe = m::ext_vals(n, seed + 1);
    let (dx, dxe) = (vb(&x)?, ve(&xe)?);
    for (ki, k) in KINDS.into_iter().enumerate() {
        let mut o = out::<B>(n)?;
        er(k1::scan(k, &dx, &mut o, st()))?;
        cmp(&format!("scan_b {k:?} n {n}"), &raw_b("scan_b", &o)?, &m::scan_b(ki as u32, &x))?;
        let mut oe = out::<E>(n)?;
        er(k1::scan(k, &dxe, &mut oe, st()))?;
        cmp(&format!("scan_e {k:?} n {n}"), &raw_e("scan_e", &oe)?, &m::scan_e(ki as u32, &xe))?;
    }
    let xu: Vec<u64> = k6m::lcg(seed + 2, n).collect();
    let du = view(&xu)?;
    for ex in [false, true] {
        let mut o = out::<u64>(n)?;
        er(k1::scan_u64(ex, &du, &mut o, st()))?;
        cmp(&format!("scan_u64 excl {ex} n {n}"), &raw(&o)?, &m::scan_u64(ex, &xu))?;
    }
    // Prefix products against a serial arkworks loop.
    let mut o = out::<B>(n)?;
    er(k1::scan(ScanKind::ProdIncl, &dx, &mut o, st()))?;
    let mut acc = B::from(1u64);
    let pin: Vec<u64> = x
        .iter()
        .map(|&v| {
            acc *= B::from(v);
            u(acc)
        })
        .collect();
    cmp(&format!("prefix products n {n}"), &raw_b("prod", &o)?, &pin)?;
    Ok(11 * n)
}

fn case_scan() -> R {
    let mut n_el = 0;
    for &n in &[0usize, 1, 2, 3, 1023, 1024, 1025, 2047, 2048, 2049, 4097, 8193, 100_000] {
        n_el += scan_check(n, n as u64)?;
    }
    Ok(n_el)
}

/// 2^20 + 7 and 2048^2 + 1: two and three tile levels.
fn case_scan_big() -> R {
    Ok(scan_check((1 << 20) + 7, 77)? + scan_check(2048 * 2048 + 1, 78)?)
}

#[cfg(feature = "gk_test")]
fn case_scan_frozen() -> R {
    use crate::gpu1to1::k1_ffi as ffi;
    let mut n_el = 0;
    for &n in &[1usize, 2048, 2049, 300_000] {
        let x: Vec<u64> = k6m::lcg(n as u64, n).collect();
        let dx = view(&x)?;
        for which in 0..3u32 {
            let mut o = out::<u64>(n.max(1))?;
            // SAFETY: x and o hold n words.
            let rc = unsafe { ffi::zkml_1to1_k1_test_frozen(which, dx.ptr(), o.ptr_mut(), n, std::ptr::null(), 0, st().raw()) };
            if rc != 0 {
                return Err(format!("frozen {which} rc {rc}"));
            }
            er(st().sync())?;
            let got = raw(&o)?;
            let want = match which {
                0 => m::scan_u64(true, &x),
                1 => m::scan_u64(false, &x),
                _ => vec![x.iter().fold(0u64, |a, &v| a.wrapping_add(v))],
            };
            cmp(&format!("frozen {which} n {n}"), &got[..want.len()], &want)?;
        }
        let xb: Vec<u64> = x.iter().map(|v| v % k6m::P).collect();
        let off: Vec<u64> = vec![0, 0, (n / 3) as u64, n as u64, n as u64];
        let (dxb, doff) = (view(&xb)?, view(&off)?);
        let mut o = out::<u64>(4)?;
        // SAFETY: off holds 5 words, o 4.
        let rc = unsafe { ffi::zkml_1to1_k1_test_frozen(3, dxb.ptr(), o.ptr_mut(), n, doff.ptr(), 4, st().raw()) };
        if rc != 0 {
            return Err(format!("frozen seg rc {rc}"));
        }
        er(st().sync())?;
        cmp(&format!("frozen seg n {n}"), &raw(&o)?, &m::seg_sum_b(&xb, &off).ok_or("model")?)?;
        n_el += 4 * n;
    }
    Ok(n_el)
}

#[cfg(not(feature = "gk_test"))]
fn case_scan_frozen() -> R {
    Err("needs --features gk_test".into())
}

fn case_sum() -> R {
    let mut n_el = 0;
    for &n in &[0usize, 1, 2, 2047, 2048, 2049, 100_000, (1 << 20) + 7] {
        let x = m::vals(n, 51);
        let xe = m::ext_vals(n, 52);
        let d = er(k1::sum(&vb(&x)?, st()))?;
        let pin = x.iter().fold(B::from(0u64), |a, &v| a + B::from(v));
        if u(d) != m::sum_b(&x) || d != pin {
            return Err(format!("sum_b n {n}: dev {} model {}", u(d), m::sum_b(&x)));
        }
        let de = er(k1::sum(&ve(&xe)?, st()))?;
        if su(de) != m::sum_e(&xe) {
            return Err(format!("sum_e n {n}"));
        }
        n_el += 2 * n;
    }
    Ok(n_el)
}

fn seg_offsets() -> Vec<Vec<u64>> {
    vec![
        vec![0, 0],                         // one empty segment
        vec![0, 0, 5, 5],                   // empty first and last
        vec![0, 1000],                      // one segment
        (0..=1000).collect(),               // all length 1
        vec![0, 31, 32, 33, 64, 999, 1000], // warp-size edges
        vec![0, 0, 0, 1000, 1000, 1000],
    ]
}

fn case_seg_sum() -> R {
    let x = m::vals(1000, 61);
    let xe = m::ext_vals(1000, 62);
    let (dx, dxe) = (vb(&x)?, ve(&xe)?);
    let mut n_el = 0;
    for off in seg_offsets() {
        let k = off.len() - 1;
        let doff = view(&off)?;
        let mut o = out::<B>(k)?;
        er(k1::seg_sum(&dx, &doff, &mut o, st()))?;
        cmp(&format!("seg_sum_b {off:?}"), &raw_b("seg_b", &o)?, &m::seg_sum_b(&x, &off).ok_or("model")?)?;
        let mut oe = out::<E>(k)?;
        er(k1::seg_sum(&dxe, &doff, &mut oe, st()))?;
        cmp(&format!("seg_sum_e {k}"), &raw_e("seg_e", &oe)?, &m::seg_sum_e(&xe, &off).ok_or("model")?)?;
        n_el += 2000;
    }
    // A long row: 2^20 + 7 terms in one segment.
    let n = (1 << 20) + 7;
    let xl = m::vals(n, 63);
    let off = vec![0, 3, n as u64];
    let mut o = out::<B>(2)?;
    er(k1::seg_sum(&vb(&xl)?, &view(&off)?, &mut o, st()))?;
    cmp("seg_sum long", &raw_b("seg_long", &o)?, &m::seg_sum_b(&xl, &off).ok_or("model")?)?;
    // Bad offsets: decreasing, and past x.
    let mut o = out::<B>(2)?;
    shape(k1::seg_sum(&dx, &view(&[0u64, 9, 3])?, &mut o, st()), "seg_sum decreasing")?;
    let mut o = out::<B>(1)?;
    shape(k1::seg_sum(&dx, &view(&[0u64, 1001])?, &mut o, st()), "seg_sum past x")?;
    shape(k1::seg_sum(&dx, &view(&[0u64, 1])?, &mut out::<B>(2)?, st()), "seg_sum offsets length")?;
    Ok(n_el + n)
}

fn case_seg_wide() -> R {
    let tab = cwe::TabExp::new(m::wexp::CFG).ok_or("TabExp")?;
    let mut n_el = 0;
    for (seed, big, mask) in [(1u64, false, Some(8usize)), (2, true, Some(8)), (3, false, None), (4, true, None)] {
        let p = m::wexp::params(3, 4, mask);
        let (s_max, rho) = m::wexp::witness(&p, seed, big);
        let wit = cwe::build_witness(&p, &tab, &s_max, &rho).ok_or("build_witness")?;
        let ev: Vec<u64> = wit.cols[cwe::C_E].iter().map(|&x| u(x)).collect();
        let off: Vec<u64> = (0..=p.rows()).map(|r| (r * p.cols()) as u64).collect();
        let mut o = out::<u64>(p.rows())?;
        er(k1::seg_sum_u64_wide(&view(&ev)?, &view(&off)?, &mut o, st()))?;
        cmp(&format!("denom seed {seed}"), &raw(&o)?, &wit.denom)?;
        cmp(&format!("denom model {seed}"), &m::seg_sum_u64_wide(&ev, &off).ok_or("model")?, &wit.denom)?;
        n_el += ev.len();
    }
    // Large terms: row 1 passes u64::MAX, so the op refuses as :2681 does.
    let big = vec![1u64, u64::MAX - 5, u64::MAX / 2, u64::MAX / 2 + 2, 7];
    let mut o = out::<u64>(2)?;
    match k1::seg_sum_u64_wide(&view(&big)?, &view(&[0u64, 2, 5])?, &mut o, st()) {
        Err(DevErr::Shape("row sum over u64::MAX")) => {}
        other => return Err(format!("wide overflow: {other:?}")),
    }
    // Exactly u64::MAX fits.
    let edge = vec![u64::MAX - 10, 10];
    let mut o = out::<u64>(1)?;
    er(k1::seg_sum_u64_wide(&view(&edge)?, &view(&[0u64, 2])?, &mut o, st()))?;
    cmp("wide at u64::MAX", &raw(&o)?, &[u64::MAX])?;
    // A long row of wide terms.
    let xl: Vec<u64> = k6m::lcg(5, 100_000).map(|v| v >> 20).collect();
    let off = vec![0u64, 50_000, 100_000];
    let mut o = out::<u64>(2)?;
    er(k1::seg_sum_u64_wide(&view(&xl)?, &view(&off)?, &mut o, st()))?;
    cmp("wide long", &raw(&o)?, &m::seg_sum_u64_wide(&xl, &off).ok_or("model")?)?;
    let mut o = out::<u64>(1)?;
    shape(k1::seg_sum_u64_wide(&view(&xl)?, &view(&[5u64, 2])?, &mut o, st()), "wide bad offsets")?;
    Ok(n_el + 100_000)
}

fn case_gather_scatter() -> R {
    let mut n_el = 0;
    for &n in &[1usize, 33, 1025, 100_000] {
        let src = m::vals(n, 71);
        let perm: Vec<u32> = {
            let mut p: Vec<u32> = (0..n as u32).collect();
            let mut r = k6m::lcg(n as u64, n);
            for i in (1..n).rev() {
                let j = (r.next().unwrap_or(0) % (i as u64 + 1)) as usize;
                p.swap(i, j);
            }
            p
        };
        let (ds, dp) = (vb(&src)?, view(&perm)?);
        let mut o = out::<B>(n)?;
        er(k1::gather(&ds, &dp, &mut o, st()))?;
        cmp(&format!("gather n {n}"), &raw_b("gather", &o)?, &m::gather(&src, &perm).ok_or("model")?)?;
        let mut o = out::<B>(n)?;
        er(k1::scatter(&ds, &dp, &mut o, st()))?;
        let mut want = vec![0u64; n];
        m::scatter(&src, &perm, &mut want).ok_or("model")?;
        cmp(&format!("scatter n {n}"), &raw_b("scatter", &o)?, &want)?;
        // E, u32 and u8 element sizes.
        let se = m::ext_vals(n, 72);
        let mut oe = out::<E>(n)?;
        er(k1::gather(&ve(&se)?, &dp, &mut oe, st()))?;
        cmp(&format!("gather E n {n}"), &raw_e("gather_e", &oe)?, &m::gather(&se, &perm).ok_or("model")?)?;
        let s8: Vec<u8> = (0..n).map(|i| (i * 37 % 251) as u8).collect();
        let mut o8 = out::<u8>(n)?;
        er(k1::gather(&view(&s8)?, &dp, &mut o8, st()))?;
        cmp(&format!("gather u8 n {n}"), &er(o8.download())?, &m::gather(&s8, &perm).ok_or("model")?)?;
        n_el += 4 * n;
    }
    // Out of range: never a silent read of element 0.
    let mut o = out::<B>(2)?;
    shape(k1::gather(&vb(&[1, 2, 3])?, &view(&[0u32, 3])?, &mut o, st()), "gather out of range")?;
    let mut o = out::<B>(3)?;
    shape(k1::scatter(&vb(&[1, 2])?, &view(&[0u32, 3])?, &mut o, st()), "scatter out of range")?;
    if crate::gpu1to1::flags::gate_mode() {
        let mut o = out::<B>(3)?;
        shape(k1::scatter(&vb(&[1, 2])?, &view(&[1u32, 1])?, &mut o, st()), "scatter duplicate")?;
    } else {
        return Err("run with ZKML_1TO1_GATE=1: the duplicate case did not run".into());
    }
    // Stable compaction: exclusive scan of flags, then scatter (cast exceptions).
    let flags: Vec<u64> = (0..5000u64).map(|i| u64::from(i % 7 == 3 || i % 11 == 0)).collect();
    let mut pos = out::<u64>(5000)?;
    er(k1::scan_u64(true, &view(&flags)?, &mut pos, st()))?;
    let pos = raw(&pos)?;
    let (src_i, idx): (Vec<u32>, Vec<u32>) =
        (0..5000).filter(|&i| flags[i] == 1).map(|i| (i as u32, pos[i] as u32)).unzip();
    let mut o = out::<u32>(idx.len())?;
    er(k1::scatter(&view(&src_i)?, &view(&idx)?, &mut o, st()))?;
    let got = er(o.download())?;
    let want: Vec<u32> = (0..5000u32).filter(|&i| flags[i as usize] == 1).collect();
    cmp("compaction ascending", &got, &want)?;
    Ok(n_el + 5000)
}

fn hist(keys: &[u32], n_bins: usize) -> Result<Vec<u64>, String> {
    let mut c = out::<u64>(n_bins)?;
    er(k1::histogram(&view(keys)?, n_bins, &mut c, st()))?;
    raw(&c)
}

fn case_histogram() -> R {
    let mut n_el = 0;
    // The pin oracle: keys from the last-wins map, counts == multiplicities.
    for (tn, wn) in [(300usize, 5000usize), (20_000, 100_000), (3, 10)] {
        let table: Vec<u64> = (0..tn as u64).map(|i| (i * 7919) % (tn as u64 * 6 / 7 + 1)).collect();
        let w: Vec<u64> = m::vals(wn, 81).into_iter().map(|x| table[(x % tn as u64) as usize]).collect();
        let keys = m::last_wins_keys(&w, &table).ok_or("keys")?;
        let pin = logup::multiplicities(&bs(&w), &bs(&table)).ok_or("pin None")?;
        let dev = hist(&keys, tn)?;
        cmp(&format!("histogram vs multiplicities t {tn}"), &dev, &pin)?;
        cmp(&format!("histogram model t {tn}"), &m::histogram(&keys, tn).ok_or("model")?, &pin)?;
        n_el += wn;
    }
    // n_bins = 1; bins at a block-size boundary and at the shared-memory limit.
    for nb in [1usize, 255, 256, 257, 12_288, 12_289, 1 << 20] {
        let keys: Vec<u32> = k6m::lcg(nb as u64, 50_000).map(|v| (v % nb as u64) as u32).collect();
        cmp(&format!("histogram n_bins {nb}"), &hist(&keys, nb)?, &m::histogram(&keys, nb).ok_or("model")?)?;
        n_el += 50_000;
    }
    // Key = n_bins - 1 counts; key = n_bins is refused.
    cmp("key n_bins-1", &hist(&[4, 4, 0], 5)?, &[1, 0, 0, 0, 2])?;
    let mut c = out::<u64>(5)?;
    shape(k1::histogram(&view(&[1u32, 5])?, 5, &mut c, st()), "key = n_bins")?;
    let mut c = out::<u64>(1 << 14)?;
    shape(k1::histogram(&view(&[1u32 << 14])?, 1 << 14, &mut c, st()), "key = n_bins, global path")?;
    let mut c = out::<u64>(4)?;
    shape(k1::histogram(&view(&[1u32])?, 5, &mut c, st()), "counts length")?;
    // Adds into counts (the caller zeroes): a second call doubles.
    let mut c = out::<u64>(3)?;
    let dk = view(&[0u32, 2, 2])?;
    er(k1::histogram(&dk, 3, &mut c, st()))?;
    er(k1::histogram(&dk, 3, &mut c, st()))?;
    cmp("histogram adds", &raw(&c)?, &[2, 0, 4])?;
    Ok(n_el)
}

/// Count limits on the K1 cases: all keys equal at 1,024, 2^24 + 3 and
/// 2^30 (keys built on the device), and every bucket hit exactly once.
#[cfg(feature = "gk_test")]
fn case_histogram_limits() -> R {
    use crate::gpu1to1::k1_ffi as ffi;
    let mut n_el = 0;
    let dev_keys = |n: usize, mode: u32, c: u32, md: u64| -> Result<DevView<u32>, String> {
        let mut k = out::<u32>(n)?;
        // SAFETY: k holds n u32.
        let rc = unsafe { ffi::zkml_1to1_k1_test_keys(k.ptr_mut() as *mut u32, n, mode, c, md, st().raw()) };
        if rc != 0 {
            return Err(format!("keys rc {rc}"));
        }
        er(st().sync())?;
        Ok(k.view())
    };
    for (n, nb) in [(1024usize, 7usize), ((1 << 24) + 3, 12_288), ((1 << 24) + 3, 1 << 16), (1 << 30, 3), (1 << 30, 1 << 20)] {
        let k = dev_keys(n, 0, (nb - 1) as u32, 0)?;
        let mut c = out::<u64>(nb)?;
        er(k1::histogram(&k, nb, &mut c, st()))?;
        let got = raw(&c)?;
        let mut want = vec![0u64; nb];
        want[nb - 1] = n as u64;
        cmp(&format!("all equal n {n} bins {nb}"), &got, &want)?;
        n_el += n;
    }
    for nb in [1usize << 16, (1 << 24) + 3] {
        let k = dev_keys(nb, 2, 0, nb as u64)?;
        let mut c = out::<u64>(nb)?;
        er(k1::histogram(&k, nb, &mut c, st()))?;
        let got = raw(&c)?;
        // i * 2654435761 mod nb is a bijection when gcd(2654435761, nb) = 1.
        if let Some(i) = got.iter().position(|&v| v != 1) {
            return Err(format!("every bucket once, bins {nb}: bucket {i} = {}", got[i]));
        }
        n_el += nb;
    }
    Ok(n_el)
}

#[cfg(not(feature = "gk_test"))]
fn case_histogram_limits() -> R {
    Err("needs --features gk_test".into())
}

fn binv_b(x: &[u64], mask: Option<&[u8]>, z: ZeroPolicy) -> Result<Result<Vec<u64>, DevErr>, String> {
    let dm = match mask {
        Some(mk) => Some(view(mk)?),
        None => None,
    };
    let mut o = out::<B>(x.len())?;
    match k1::batch_inverse(&vb(x)?, dm.as_ref(), z, &mut o, st()) {
        Ok(()) => Ok(Ok(raw_b("binv_b", &o)?)),
        Err(e) => Ok(Err(e)),
    }
}

fn binv_e(x: &[S], z: ZeroPolicy) -> Result<Result<Vec<S>, DevErr>, String> {
    let mut o = out::<E>(x.len())?;
    match k1::batch_inverse(&ve(x)?, None, z, &mut o, st()) {
        Ok(()) => Ok(Ok(raw_e("binv_e", &o)?)),
        Err(e) => Ok(Err(e)),
    }
}

fn case_batch_inverse() -> R {
    let mut n_el = 0;
    for &n in &[1usize, 2, 3, 4095, 4096, 4097, 8191, 8192, 8193, 100_000] {
        let x: Vec<S> = m::ext_vals(n, 91).into_iter().map(|s| if s == spec_gl::ZERO { spec_gl::ONE } else { s }).collect();
        let pin = logup::batch_inverse(&es(&x)).ok_or("pin None")?;
        let pin: Vec<S> = pin.into_iter().map(su).collect();
        let dev = binv_e(&x, ZeroPolicy::Error)?.map_err(|e| format!("binv_e n {n}: {e:?}"))?;
        cmp(&format!("batch_inverse E n {n}"), &dev, &pin)?;
        cmp(&format!("batch_inverse E model n {n}"), &m::batch_inverse_e(&x, None, false).ok_or("model")?, &pin)?;
        let xb: Vec<u64> = m::vals(n, 92).into_iter().map(|v| v.max(1)).collect();
        let dev = binv_b(&xb, None, ZeroPolicy::Error)?.map_err(|e| format!("binv_b n {n}: {e:?}"))?;
        cmp(&format!("batch_inverse B n {n}"), &dev, &m::batch_inverse_b(&xb, None, false).ok_or("model")?)?;
        // One zero at 0, 8191, 8192 and n-1: the pin returns None, the op Err.
        for z in [0usize, 8191, 8192, n - 1] {
            if z >= n {
                continue;
            }
            let mut y = x.clone();
            y[z] = spec_gl::ZERO;
            if logup::batch_inverse(&es(&y)).is_some() {
                return Err("pin accepted a zero".into());
            }
            match binv_e(&y, ZeroPolicy::Error)? {
                Err(DevErr::Shape("inverse of zero")) => {}
                other => return Err(format!("zero at {z} n {n}: {:?}", other.map(|v| v.len()))),
            }
            let mut yb = xb.clone();
            yb[z] = 0;
            if binv_b(&yb, None, ZeroPolicy::Error)?.is_ok() {
                return Err(format!("B zero at {z} n {n} accepted"));
            }
        }
        n_el += 2 * n;
    }
    // All zero: Error refuses, ZeroToZero gives all 0.
    let zeros = vec![0u64; 5000];
    if binv_b(&zeros, None, ZeroPolicy::Error)?.is_ok() {
        return Err("all-zero accepted under Error".into());
    }
    cmp("all zero z2z", &binv_b(&zeros, None, ZeroPolicy::ZeroToZero)?.map_err(|e| format!("{e:?}"))?, &zeros)?;
    let ze = vec![spec_gl::ZERO; 3000];
    cmp("all zero E z2z", &binv_e(&ze, ZeroPolicy::ZeroToZero)?.map_err(|e| format!("{e:?}"))?, &ze)?;
    Ok(n_el + 8000)
}

/// ZeroToZero on `hm = hi + m` equals the pin's C_HINV column from real
/// `build_witness` cases (zkml-reduction/src/committed_wide_exp.rs:2675-2676).
fn case_c_hinv() -> R {
    let tab = cwe::TabExp::new(m::wexp::CFG).ok_or("TabExp")?;
    let (mut n_el, mut zeros, mut hi_only) = (0, 0, 0);
    for (seed, big, mask) in [(1u64, false, Some(8usize)), (2, true, Some(8)), (3, false, None), (4, true, None)] {
        let p = m::wexp::params(3, 4, mask);
        let (s_max, rho) = m::wexp::witness(&p, seed, big);
        let wit = cwe::build_witness(&p, &tab, &s_max, &rho).ok_or("build_witness")?;
        let hm: Vec<u64> = wit.cols[cwe::C_HI].iter().zip(&wit.mm).map(|(&h, &mm)| u(h + mm)).collect();
        let pin: Vec<u64> = wit.cols[cwe::C_HINV].iter().map(|&x| u(x)).collect();
        let dev = binv_b(&hm, None, ZeroPolicy::ZeroToZero)?.map_err(|e| format!("{e:?}"))?;
        cmp(&format!("C_HINV seed {seed}"), &dev, &pin)?;
        zeros += hm.iter().filter(|&&v| v == 0).count();
        hi_only += wit.cols[cwe::C_HI].iter().zip(&wit.mm).filter(|(h, mm)| u(**h) != 0 && u(**mm) == 0).count();
        n_el += hm.len();
    }
    if zeros == 0 || hi_only == 0 {
        return Err(format!("fixture: hm = 0 seen {zeros}, (hi != 0, m = 0) seen {hi_only}"));
    }
    Ok(n_el)
}

/// mask = 0 slots hold x = 0 under the Error policy: the op must not read them.
fn case_mask() -> R {
    let mut n_el = 0;
    for &n in &[1usize, 4096, 4097, 100_000] {
        let x = m::vals(n, 95);
        let rnd: Vec<u8> = k6m::lcg(n as u64, n).map(|v| (v & 1) as u8).collect();
        for (name, mk) in [("all 0", vec![0u8; n]), ("all 1", vec![1u8; n]), ("random", rnd)] {
            let xm: Vec<u64> = x.iter().zip(&mk).map(|(&v, &k)| if k == 0 { 0 } else { v.max(1) }).collect();
            let dev = binv_b(&xm, Some(&mk), ZeroPolicy::Error)?.map_err(|e| format!("mask {name} n {n}: {e:?}"))?;
            cmp(&format!("mask {name} n {n}"), &dev, &m::batch_inverse_b(&xm, Some(&mk), false).ok_or("model")?)?;
            n_el += n;
        }
    }
    let mut o = out::<B>(3)?;
    shape(k1::batch_inverse(&vb(&[1, 2, 3])?, Some(&view(&[1u8, 1])?), ZeroPolicy::Error, &mut o, st()), "mask length")?;
    Ok(n_el)
}

/// Each op, with a forced CUDA failure on its device call: `Err(Cuda)`, no
/// panic, no pending CUDA error after it, and the next call works.
fn case_fault() -> R {
    use crate::gpu1to1::k1_ffi::fault::set_fault;
    let x = m::vals(5000, 99).into_iter().map(|v| v.max(1)).collect::<Vec<_>>();
    let dx = vb(&x)?;
    let dk = view(&(0..5000u32).map(|i| i % 10).collect::<Vec<_>>())?;
    let doff = view(&[0u64, 100, 5000])?;
    let du = view(&vec![3u64; 5000])?;
    let dp = view(&(0..5000u32).rev().collect::<Vec<_>>())?;
    let de = ve(&m::ext_vals(5000, 98))?;
    type Op<'a> = Box<dyn Fn() -> Result<(), DevErr> + 'a>;
    let ops: Vec<(&str, Op)> = vec![
        ("map", Box::new(|| k1::map(MapOp::Neg, &dx, B::from(0u64), &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("lift", Box::new(|| k1::lift(&dx, &mut out::<E>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("zip", Box::new(|| k1::zip(ZipOp::Mul, &dx, &dx, B::from(0u64), &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("scan", Box::new(|| k1::scan(ScanKind::SumIncl, &dx, &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("scan_u64", Box::new(|| k1::scan_u64(true, &du, &mut out::<u64>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("seg_sum", Box::new(|| k1::seg_sum(&dx, &doff, &mut out::<B>(2).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("seg_wide", Box::new(|| k1::seg_sum_u64_wide(&du, &doff, &mut out::<u64>(2).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("sum", Box::new(|| k1::sum(&dx, st()).map(|_| ()))),
        ("gather", Box::new(|| k1::gather(&dx, &dk, &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("scatter", Box::new(|| k1::scatter(&dx, &dp, &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("zip_be", Box::new(|| k1::zip_base_ext(ZipOp::Mul, &dx, &de, es(&[[3, 5]])[0], &mut out::<E>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("binv", Box::new(|| k1::batch_inverse(&dx, None, ZeroPolicy::Error, &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("hist", Box::new(|| k1::histogram(&dk, 10, &mut out::<u64>(10).map_err(|_| DevErr::Shape("o"))?, st()))),
        ("counts", Box::new(|| k1::counts_to_field(&du, &mut out::<B>(5000).map_err(|_| DevErr::Shape("o"))?, st()))),
    ];
    for (name, op) in &ops {
        set_fault(1);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op()));
        set_fault(0);
        match r {
            Ok(Err(DevErr::Cuda { rc, .. })) if rc != 0 => {}
            Ok(other) => return Err(format!("{name}: forced fault gave {other:?}")),
            Err(_) => return Err(format!("{name}: panicked")),
        }
        let pending = crate::gpu1to1::k1_ffi::clear_error();
        if pending != 0 {
            return Err(format!("{name}: CUDA error {pending} left pending (C3)"));
        }
        op().map_err(|e| format!("{name}: the call after the fault failed: {e:?}"))?;
    }
    Ok(ops.len())
}

fn case_no_probe() -> R {
    let before = crate::gpu_dispatch::snapshot();
    let x = m::vals(3000, 7);
    let dx = vb(&x)?;
    let mut o = out::<B>(3000)?;
    er(k1::scan(ScanKind::SumExcl, &dx, &mut o, st()))?;
    er(k1::batch_inverse(&vb(&x.iter().map(|v| v.max(&1)).copied().collect::<Vec<_>>())?, None, ZeroPolicy::Error, &mut o, st()))?;
    let mut c = out::<u64>(16)?;
    er(k1::histogram(&view(&(0..3000u32).map(|i| i % 16).collect::<Vec<_>>())?, 16, &mut c, st()))?;
    let _ = er(k1::sum(&dx, st()))?;
    if crate::gpu_dispatch::snapshot() != before {
        return Err("a K1 call moved the census".into());
    }
    for (f, src) in [("k1.rs", include_str!("../k1.rs")), ("k1_ffi.rs", include_str!("../k1_ffi.rs"))] {
        if src.contains("Probe::new(") || src.contains("1TO1-FALLBACK") || src.contains("gpu_ntt::") {
            return Err(format!("{f} has a probe, a fallback line or a gpu_ntt call"));
        }
    }
    Ok(3000)
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k1_gk_edges() {
    run(CASES, "edges");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k1_gk_fallback() {
    run(FALLBACK, "fallback");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn k1_census_fires() {
    run(CENSUS, "census");
}
