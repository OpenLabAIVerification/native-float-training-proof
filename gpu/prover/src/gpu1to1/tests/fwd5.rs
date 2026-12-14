#![cfg(test)]
//! FWD5: device requant tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! The kernel must equal `requant_round_div_bounded` (the host model) cell by
//! cell, and the field quotient must equal `+-q_mag * inv2` built from the
//! model's cells. The tie rule is checked against an independent statement of
//! it written here: nearest integer, ties toward zero, on i128.

use crate::gpu1to1::core::B;
use crate::gpu1to1::fwd5::{self, HeadDev, ReqErr};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::resident::attn::ops::{requant_round_div_bounded, REQUANT_AV_LOG2};
use std::sync::Arc;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

/// Nearest integer to n / d, ties toward zero (d > 0), by floor division.
fn nearest_ties_to_zero(n: i128, d: i128) -> i128 {
    let fl = n.div_euclid(d);
    let r = n.rem_euclid(d); // 0 <= r < d, n = fl d + r
    if 2 * r < d {
        fl
    } else if 2 * r > d {
        fl + 1
    } else if n >= 0 {
        fl
    } else {
        fl + 1
    }
}

fn head(av: &[i64], den: &[u64]) -> HeadDev {
    let s = Stream::main();
    HeadDev {
        av: Arc::new(DevBuf::<i64>::upload_on(av, Class::Work, s).expect("upload av")),
        av_off: 0,
        den: Arc::new(DevBuf::<u64>::upload_on(den, Class::Work, s).expect("upload den")),
        den_off: 0,
    }
}

fn inv2_of(frac: u32) -> u64 {
    crate::backend::conv_to_u64(&[crate::wide::pow2::<B>(-(frac as i32))])[0]
}

fn run(av: &[i64], den: &[u64], up: u32, cols: usize, frac: u32) -> Result<usize, String> {
    let rows = den.len();
    assert_eq!(av.len(), rows * cols);
    let h = head(av, den);
    let mut err = ReqErr::new().map_err(|e| format!("{e:?}"))?;
    let out = fwd5::req_dev(&h, up, rows, cols, inv2_of(frac), true, &mut err).map_err(|e| format!("{e:?}"))?;
    err.check().map_err(|e| format!("{e:?}"))?.map_err(|m| m.to_string())?;
    let nums: Vec<i128> = av.iter().map(|&v| v as i128).collect();
    let dens: Vec<u128> = den.iter().map(|&d| d as u128).collect();
    let want = requant_round_div_bounded(&nums, &dens, up, rows, cols, Some(REQUANT_AV_LOG2));
    let got = out.cells.clone().ok_or("no cells")?;
    // the tie rule, from the independent statement
    for i in 0..rows * cols {
        let (n, d) = ((nums[i] << up), dens[i / cols] as i128);
        let q = nearest_ties_to_zero(n, d);
        let c = &got[i];
        let gq = if c.q_sign { -(c.q_mag as i128) } else { c.q_mag as i128 };
        let gr = if c.rem_sign { -(c.rem_mag as i128) } else { c.rem_mag as i128 };
        if gq != q || gr != n - q * d {
            return Err(format!("cell {i}: dev q={gq} rem={gr}, tie rule q={q} rem={}", n - q * d));
        }
    }
    if got != want {
        let i = (0..got.len()).find(|&i| got[i] != want[i]).unwrap();
        return Err(format!("cell {i}: dev {:?} != model {:?}", got[i], want[i]));
    }
    let q = out.quot.download_u64().map_err(|rc| format!("download rc {rc}"))?;
    let inv2 = crate::wide::pow2::<B>(-(frac as i32));
    for (i, c) in want.iter().enumerate() {
        let v = if c.q_sign { -B::from(c.q_mag) * inv2 } else { B::from(c.q_mag) * inv2 };
        if q[i] != crate::backend::conv_to_u64(&[v])[0] {
            return Err(format!("quotient word {i} differs for {c:?}"));
        }
    }
    Ok(rows * cols)
}

fn case_edges() -> Result<usize, String> {
    let mut k = 0;
    // both ties, both signs, D even; zero; D = 1 and 2; D = 2^62 - 1.
    for d in [1u64, 2, 3, 4, 7, 8, 1000, (1 << 62) - 1] {
        let half = (d / 2) as i64;
        let av: Vec<i64> = vec![0, 1, -1, half, -half, half + 1, -(half + 1), 3 * half, -3 * half, 5, -5, 1 << 20, -(1 << 20)];
        // keep the numerators inside the bound; larger ties come from `up`
        let av: Vec<i64> = av.into_iter().filter(|v| v.unsigned_abs() < (1u64 << REQUANT_AV_LOG2)).collect();
        let n = av.len();
        k += run(&av, &[d], 0, n, 10)?;
        k += run(&av, &[d], 1, n, 10)?;
        k += run(&av, &[d], 5, n, 11)?;
    }
    // |av| at the top of the bound and shift 63 with D large enough for |q| < 2^64
    let top = (1i64 << REQUANT_AV_LOG2) - 1;
    k += run(&[top, -top, top - 1, 1 - top], &[(1u64 << 62) - 1], 63, 4, 21)?;
    k += run(&[top, -top], &[1u64 << 40], 24, 2, 21)?;
    // ties exactly: n 2^up = +-D / 2 mod D
    k += run(&[1, -1, 3, -3], &[2], 0, 4, 10)?;
    k += run(&[1, -1, 3, -3], &[4], 1, 4, 10)?;
    // canonical-edge quotient: q_mag near and above p
    k += run(&[(1i64 << 49) + 12345, -(1i64 << 49) - 777], &[3], 14, 2, 30)?;
    Ok(k)
}

fn case_random() -> Result<usize, String> {
    let mut r = Lcg(41);
    let mut k = 0;
    for (rows, cols, up) in [(8usize, 64usize, 0u32), (33, 64, 5), (64, 64, 12), (17, 5, 40), (4, 128, 63), (257, 64, 22)] {
        let av: Vec<i64> = (0..rows * cols)
            .map(|_| {
                let bits = 1 + (r.next() % 50) as u32;
                let m = (r.next() >> (64 - bits)) as i64;
                if r.next() & 1 == 1 { -m } else { m }
            })
            .collect();
        // D keeps |q| under 2^64: D >= 2^(50 + up - 63) at least, and < 2^62
        let dmin = if 50 + up > 62 { 1u64 << (50 + up - 62) } else { 1 };
        let den: Vec<u64> = (0..rows).map(|_| (dmin + (r.next() >> 3) % (1u64 << 61)).min((1 << 62) - 1)).collect();
        k += run(&av, &den, up, cols, 21)?;
    }
    Ok(k)
}

/// The refusal word names each bound; the host model panics on the same input.
fn case_refusals() -> Result<usize, String> {
    let bits = |av: &[i64], den: &[u64], up: u32| -> Result<u32, String> {
        let h = head(av, den);
        let mut err = ReqErr::new().map_err(|e| format!("{e:?}"))?;
        let _ = fwd5::req_dev(&h, up, den.len(), av.len() / den.len(), inv2_of(10), false, &mut err)
            .map_err(|e| format!("{e:?}"))?;
        Ok(match err.check().map_err(|e| format!("{e:?}"))? {
            Ok(()) => 0,
            Err(m) if m.contains("|av|") => fwd5::ERR_AV,
            Err(m) if m.contains("row sum") => fwd5::ERR_DEN,
            Err(m) if m.contains("|q|") => fwd5::ERR_QWIDE,
            Err(m) => return Err(m.to_string()),
        })
    };
    let host_panics = |av: &[i64], den: &[u64], up: u32| -> Option<String> {
        let nums: Vec<i128> = av.iter().map(|&v| v as i128).collect();
        let dens: Vec<u128> = den.iter().map(|&d| d as u128).collect();
        let (rows, cols) = (den.len(), av.len() / den.len());
        std::panic::catch_unwind(|| requant_round_div_bounded(&nums, &dens, up, rows, cols, Some(REQUANT_AV_LOG2)))
            .err()
            .map(|e| e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())
    };
    let b50 = 1i64 << REQUANT_AV_LOG2;
    for (name, av, den, up, want, text) in [
        ("av_pos", vec![b50, 1], vec![5u64], 3u32, fwd5::ERR_AV, "|av|"),
        ("av_neg", vec![-b50, 1], vec![5], 3, fwd5::ERR_AV, "|av|"),
        ("den_zero", vec![1, 1], vec![0], 3, fwd5::ERR_DEN, "row sum"),
        ("den_2_62", vec![1, 1], vec![1u64 << 62], 3, fwd5::ERR_DEN, "row sum"),
        ("q_wide", vec![b50 - 1, 1], vec![1], 63, fwd5::ERR_QWIDE, "|q|"),
    ] {
        let got = bits(&av, &den, up)?;
        if got != want {
            return Err(format!("{name}: refusal word {got}, want {want}"));
        }
        match host_panics(&av, &den, up) {
            Some(m) if m.contains(text) => {}
            other => return Err(format!("{name}: host model answered {other:?}, want a refusal naming {text}")),
        }
    }
    // shift 64 is refused before the launch on both sides
    let h = head(&[1, 2], &[5]);
    let mut err = ReqErr::new().map_err(|e| format!("{e:?}"))?;
    if fwd5::req_dev(&h, 64, 1, 2, inv2_of(10), false, &mut err).is_ok() {
        return Err("shift 64 launched".into());
    }
    match host_panics(&[1, 2], &[5], 64) {
        Some(m) if m.contains("shift") => {}
        other => return Err(format!("shift 64: host model answered {other:?}")),
    }
    // honest edge: |av| = 2^50 - 1 passes both
    if bits(&[b50 - 1, -(b50 - 1)], &[7], 5)? != 0 {
        return Err("2^50 - 1 refused".into());
    }
    Ok(8)
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn fwd5_req_kat() {
    let mut fails = vec![];
    let cases: &[(&str, fn() -> Result<usize, String>)] =
        &[("edges", case_edges), ("random", case_random), ("refusals", case_refusals)];
    for (name, f) in cases {
        match f() {
            Ok(k) => eprintln!("[FWD5-KAT] {name} ok cells={k}"),
            Err(e) => {
                eprintln!("[FWD5-KAT] {name} FAIL {e}");
                fails.push(format!("{name}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "fwd5: {} failed: {fails:?}", fails.len());
}

/// T-SC1: the requant kernel on secret-valued inputs of one public shape. The
/// seed (`FWD5_TSC1_SEED`) changes every value and every row sum. Run under nsys
/// with 2 seeds: launch lists and output sizes must match, digests must differ.
#[cfg(feature = "cuda_kernels")]
#[test]
fn fwd5_req_tsc1() {
    let seed: u64 = std::env::var("FWD5_TSC1_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let (rows, cols, up) = (64usize, 64usize, 12u32);
    let av: Vec<i64> = (0..rows * cols)
        .map(|_| {
            let bits = 1 + (r.next() % 49) as u32;
            let m = (r.next() >> (64 - bits)) as i64;
            if r.next() & 1 == 1 { -m } else { m }
        })
        .collect();
    let den: Vec<u64> = (0..rows).map(|_| 1 + (r.next() >> 3) % ((1u64 << 40) - 1)).collect();
    let h = head(&av, &den);
    let mut err = ReqErr::new().expect("err word");
    let out = fwd5::req_dev(&h, up, rows, cols, inv2_of(21), true, &mut err).expect("requant");
    assert!(err.check().expect("err read").is_ok(), "honest inputs refused");
    let q = out.quot.download_u64().expect("quotient download");
    let c = out.cells.expect("cells");
    let dig = q.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v).wrapping_mul(0x100000001b3));
    let dc = c.iter().fold(dig, |h, x| (h ^ x.q_mag ^ (x.rem_mag << 1)).wrapping_mul(0x100000001b3));
    eprintln!("[FWD5-TSC1] seed={seed} sizes quot={} cells={} digest quot={dig:016x} cells={dc:016x}", q.len(), c.len());
}
/// The lean decision: refusals are named, the private profile never goes lean.
#[cfg(feature = "cuda_kernels")]
#[test]
fn lean_decision_table() {
    use crate::gpu1to1::flags::Phase::{F1, F2};
    use crate::gpu1to1::fwd5::{lean_decide, Lean};
    // flag off, or no phase: the full capture, silently
    assert_eq!(lean_decide(false, Some(F1), false, true, true, true, true), Ok(Lean::Off));
    assert_eq!(lean_decide(true, None, false, true, true, true, true), Ok(Lean::Off));
    // the 2 phases at the open profile
    assert_eq!(lean_decide(true, Some(F1), false, true, true, true, true), Ok(Lean::F1));
    assert_eq!(lean_decide(true, Some(F2), false, true, true, true, true), Ok(Lean::F2));
    // private profile: refused by name, both phases
    for ph in [F1, F2] {
        let e = lean_decide(true, Some(ph), true, true, true, true, true).unwrap_err();
        assert!(e.contains("[FWD5-LEAN-REFUSED]") && e.contains("private profile"), "{e}");
    }
    // every other precondition is named
    let e = lean_decide(true, Some(F1), false, false, true, true, true).unwrap_err();
    assert!(e.contains("version 4"), "{e}");
    let e = lean_decide(true, Some(F2), false, true, false, true, true).unwrap_err();
    assert!(e.contains("ZKML_WIT_DEV=2"), "{e}");
    let e = lean_decide(true, Some(F1), false, true, true, false, true).unwrap_err();
    assert!(e.contains("head-domain"), "{e}");
    let e = lean_decide(true, Some(F1), false, true, true, true, false).unwrap_err();
    assert!(e.contains("K-ATTN"), "{e}");
    // F2 does not need K-ATTN
    assert_eq!(lean_decide(true, Some(F2), false, true, true, true, false), Ok(Lean::F2));
}

/// Module A step 1: the K-ATTN op and the requant op, run on arena regions, equal
/// the host references: `wf::hook_attn` for `av` and the row sums, and
/// `requant_round_div_bounded` plus the field formula for cells and quotient.
#[cfg(feature = "cuda_kernels")]
#[test]
fn fwdmod_attn_step1_equals_references() {
    use crate::fp8::Fp8;
    use crate::gpu1to1::ak3_mem::Stream;
    use crate::gpu1to1::fwdmod::arena::{Alloc, Arena, Elem, Region, Sizer};
    use crate::gpu1to1::fwdmod::attn::{plan_ops, AttnShape};
    use crate::gpu1to1::fwdmod::refusal::RefusalWords;
    use crate::gpu1to1::fwdmod::step::StepCx;
    use crate::gpu1to1::{fwdmod::ffi, wf};
    let (ns, heads, kv, dh) = (7usize, 8usize, 2usize, 64usize);
    let s = 1usize << ns;
    let mut r = Lcg(5);
    let mut mk = |n: usize| -> Vec<Fp8> {
        (0..n)
            .map(|_| loop {
                let x = r.next();
                let f = Fp8 { sign: x & 1 == 1, exp: (3 + (x >> 8) % 7) as u8, mantissa: ((x >> 1) & 7) as u8 };
                if !(f.exp == 15 && f.mantissa == 7) {
                    break f;
                }
            })
            .collect()
    };
    let q: Vec<Vec<Fp8>> = (0..heads).map(|_| mk(s * dh)).collect();
    let k: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let v: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let code = |f: &Fp8| ((f.sign as u8) << 7) | (f.exp << 3) | f.mantissa;
    let cat = |x: &Vec<Vec<Fp8>>| x.iter().flatten().map(code).collect::<Vec<u8>>();
    let (qb, kb, vb) = (cat(&q), cat(&k), cat(&v));
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let (vf, up) = (9u32, 8u32);
    let inv2 = inv2_of(vf + up);
    let sh = AttnShape { ns, heads, kv, vf, up, inv2, exp_cfg: cfg.clone() };

    // The references.
    let inp = wf::AttnIn {
        ns,
        nd: 6,
        cfg: &cfg,
        q: q.iter().map(|x| x.as_slice()).collect(),
        k: k.iter().map(|x| x.as_slice()).collect(),
        v: v.iter().map(|x| x.as_slice()).collect(),
        vf: vec![vf; kv],
    };
    let refo = wf::hook_attn(&inp).expect("twin");

    // The plan on a sizer, then on the arena.
    let plan = |a: &mut dyn Alloc| {
        let qr = a.alloc_secret("t.q", qb.len(), Elem::U8).unwrap();
        let kr = a.alloc_secret("t.k", kb.len(), Elem::U8).unwrap();
        let vr = a.alloc_secret("t.v", vb.len(), Elem::U8).unwrap();
        let rf = a.alloc_public("t.refusal", 8, Elem::U32).unwrap();
        let rw = RefusalWords { base: rf, n_sites: 8 };
        let (ops, out) = plan_ops(a, &sh, true, qr, kr, vr, &rw).unwrap();
        (ops, out, qr, kr, vr, rf)
    };
    let mut z = Sizer::new();
    let _ = plan(&mut z);
    let st = Stream::compute();
    let mut arena = Arena::new(&z, st).expect("arena");
    let (ops, out, qr, kr, vr, rf): (_, _, Region, Region, Region, Region) = plan(&mut arena);
    let put = |dst: Region, b: &[u8]| {
        // SAFETY: the region holds b.len() bytes; the host buffer lives past the sync below.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(dst.dev_ptr() as *mut _, b.as_ptr() as *const _, b.len(), st.raw(), 0)
        };
        assert_eq!(rc, 0, "upload");
    };
    put(qr, &qb);
    put(kr, &kb);
    put(vr, &vb);
    let cx = StepCx { stream: st };
    for op in &ops {
        op.run(&cx).unwrap_or_else(|e| panic!("op {}: {e:?}", op.name()));
    }
    let rd = |reg: Region| -> Vec<u8> {
        let mut h = vec![0u8; reg.bytes()];
        // SAFETY: the region lies in the live arena; h holds its bytes.
        let rc = unsafe { ffi::zkml_1to1_fwdm_read(h.as_mut_ptr(), reg.dev_ptr(), reg.bytes(), st.raw()) };
        assert_eq!(rc, 0, "read");
        h
    };
    let words = |b: Vec<u8>| -> Vec<u64> { b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() };
    assert!(words(rd(Region { elem: Elem::U8, len: 32, ..rf })).iter().all(|&w| w == 0), "refusal word set");
    let den = words(rd(out.den));
    let av = words(rd(out.av));
    let quot = words(rd(out.quot));
    let c = out.cells.expect("cells");
    let (qm, rm, fg) = (words(rd(c[0])), words(rd(c[1])), words(rd(c[2])));
    let inv2f = crate::wide::pow2::<B>(-((vf + up) as i32));
    let mut checked = 0usize;
    for h in 0..heads {
        let (hav, hden) = &refo[h];
        for i in 0..s {
            assert_eq!(den[h * s + i] as u128, hden[i], "den head {h} row {i}");
        }
        let nums: Vec<i128> = hav.clone();
        let want = crate::resident::attn::ops::requant_round_div_bounded(&nums, hden, up, s, dh, Some(50));
        for i in 0..s * dh {
            let o = h * s * dh + i;
            assert_eq!(av[o] as i64 as i128, hav[i], "av head {h} cell {i}");
            let w = &want[i];
            let got = (qm[o], rm[o], fg[o]);
            let wf_ = (w.q_mag, w.rem_mag, (w.q_sign as u64) | ((w.rem_sign as u64) << 1));
            assert_eq!(got, wf_, "cell head {h} i {i}");
            let qv = if w.q_sign { -B::from(w.q_mag) * inv2f } else { B::from(w.q_mag) * inv2f };
            assert_eq!(quot[o], crate::backend::conv_to_u64(&[qv])[0], "quotient head {h} i {i}");
            checked += 1;
        }
    }
    eprintln!("[FWD5-MOD] attn step 1 ok: {checked} cells, {heads} heads, ops {:?}", ops.iter().map(|o| o.name()).collect::<Vec<_>>());
}

/// Module A, A2 `(b)`: the rmsnorm op on arena regions equals `x * rf[row]` in the
/// field (host reference), and the compare map would name it `attn.n1.rmsnorm(b)`.
#[cfg(feature = "cuda_kernels")]
#[test]
fn fwdmod_attn_rmsnorm_b_equals_host() {
    use crate::gpu1to1::ak3_mem::Stream;
    use crate::gpu1to1::fwdmod::arena::{Alloc, Arena, Elem, Region, Sizer};
    use crate::gpu1to1::fwdmod::attn::RmsnormOp;
    use crate::gpu1to1::fwdmod::step::{Op, StepCx};
    use crate::gpu1to1::fwdmod::ffi;
    let (rows, cols) = (64usize, 128usize);
    let mut r = Lcg(9);
    let p = crate::spec_gl::P;
    let xs: Vec<u64> = (0..rows * cols).map(|_| r.next() % p).collect();
    let rf: Vec<B> = (0..rows).map(|_| B::from(r.next() % p)).collect();
    let plan = |a: &mut dyn Alloc| -> (Region, Region) {
        (a.alloc_secret("t.x", rows * cols, Elem::Gl64).unwrap(), a.alloc_secret("t.out", rows * cols, Elem::Gl64).unwrap())
    };
    let mut z = Sizer::new();
    let _ = plan(&mut z);
    let st = Stream::compute();
    let mut arena = Arena::new(&z, st).expect("arena");
    let (xr, outr) = plan(&mut arena);
    let bytes: Vec<u8> = xs.iter().flat_map(|w| w.to_le_bytes()).collect();
    // SAFETY: xr holds bytes.len() bytes; the host buffer lives past the sync in the op.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(xr.dev_ptr() as *mut _, bytes.as_ptr() as *const _, bytes.len(), st.raw(), 0) };
    assert_eq!(rc, 0);
    let op = RmsnormOp { x: xr, out: outr, rf: rf.clone(), rows, cols };
    op.run(&StepCx { stream: st }).unwrap_or_else(|e| panic!("{e:?}"));
    let mut h = vec![0u8; outr.bytes()];
    // SAFETY: outr lies in the live arena; h holds its bytes.
    assert_eq!(unsafe { ffi::zkml_1to1_fwdm_read(h.as_mut_ptr(), outr.dev_ptr(), outr.bytes(), st.raw()) }, 0);
    let got: Vec<u64> = h.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    for i in 0..rows {
        for c in 0..cols {
            let want = crate::backend::conv_to_u64(&[B::from(xs[i * cols + c]) * rf[i]])[0];
            assert_eq!(got[i * cols + c], want, "row {i} col {c}");
        }
    }
    assert_eq!(op.name(), "attn.n1.rmsnorm(b)");
    eprintln!("[FWD5-MOD] rmsnorm(b) ok: {} cells", rows * cols);
}

/// Module A, A4 `(b)`: the GEMM op on arena regions equals the exact integer
/// matrix product mapped into the field (operands are small signed integers).
#[cfg(feature = "cuda_kernels")]
#[test]
fn fwdmod_attn_gemm_b_equals_integer_product() {
    use crate::gpu1to1::ak3_mem::Stream;
    use crate::gpu1to1::fwdmod::arena::{Alloc, Arena, Elem, Region, Sizer};
    use crate::gpu1to1::fwdmod::attn::GemmOp;
    use crate::gpu1to1::fwdmod::ffi;
    use crate::gpu1to1::fwdmod::step::{Op, StepCx};
    let (m, k, n) = (64usize, 128usize, 64usize);
    let p = crate::spec_gl::P;
    let mut r = Lcg(21);
    let to_f = |v: i64| -> u64 { if v >= 0 { v as u64 } else { p - (-v) as u64 } };
    let av: Vec<i64> = (0..m * k).map(|_| (r.next() % 255) as i64 - 127).collect();
    let bv: Vec<i64> = (0..k * n).map(|_| (r.next() % 255) as i64 - 127).collect();
    let plan = |a: &mut dyn Alloc| -> (Region, Region, Region) {
        (
            a.alloc_secret("t.a", m * k, Elem::Gl64).unwrap(),
            a.alloc_secret("t.b", k * n, Elem::Gl64).unwrap(),
            a.alloc_secret("t.o", m * n, Elem::Gl64).unwrap(),
        )
    };
    let mut z = Sizer::new();
    let _ = plan(&mut z);
    let st = Stream::compute();
    let mut arena = Arena::new(&z, st).expect("arena");
    let (ar, br, or) = plan(&mut arena);
    let put = |dst: Region, w: &[i64]| {
        let bytes: Vec<u8> = w.iter().flat_map(|&v| to_f(v).to_le_bytes()).collect();
        // SAFETY: dst holds bytes.len() bytes; the buffer outlives the sync inside the op.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(dst.dev_ptr() as *mut _, bytes.as_ptr() as *const _, bytes.len(), st.raw(), 0) };
        assert_eq!(rc, 0);
        st.sync("t.put").unwrap();
    };
    put(ar, &av);
    put(br, &bv);
    let op = GemmOp { name: "attn.t.gemm(b)", a: ar, b: br, out: or, s_a: None, s_b: None, m, k, n, field: None };
    op.run(&StepCx { stream: st }).unwrap_or_else(|e| panic!("{e:?}"));
    let mut h = vec![0u8; or.bytes()];
    // SAFETY: `or` lies in the live arena; h holds its bytes.
    assert_eq!(unsafe { ffi::zkml_1to1_fwdm_read(h.as_mut_ptr(), or.dev_ptr(), or.bytes(), st.raw()) }, 0);
    let got: Vec<u64> = h.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    for i in 0..m {
        for j in 0..n {
            let s: i64 = (0..k).map(|t| av[i * k + t] * bv[t * n + j]).sum();
            assert_eq!(got[i * n + j], to_f(s), "cell {i},{j}");
        }
    }
    eprintln!("[FWD5-MOD] gemm(b) ok: {} cells", m * n);
}
