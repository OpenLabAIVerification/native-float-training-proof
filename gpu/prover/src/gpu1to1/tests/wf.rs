#![cfg(test)]
//! WF: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! The hedge scan twin must equal the pin's own host scan (`guard_budget`,
//! `decompose_exact_dyadic`, `block_operand_fracs`; written by another author)
//! on every case, element by element.

use crate::gpu1to1::core::B;
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::wf;
use crate::scale::Frac;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 ^ (self.0 >> 29)
    }
}

/// `m * 2^-frac` in the field, `m` signed.
fn dy(m: i64, frac: u32) -> B {
    let mag = B::from(m.unsigned_abs());
    let v = mag * crate::wide::pow2::<B>(-(frac as i32));
    if m < 0 { -v } else { v }
}

fn dev_scan(hv: &[B], analytic: u32, block: usize) -> Result<wf::HedgeScan, String> {
    dev_scan_mode(hv, analytic, block, false)
}

fn dev_scan_mode(hv: &[B], analytic: u32, block: usize, declared: bool) -> Result<wf::HedgeScan, String> {
    let x = DevBuf::<B>::upload_on(hv, Class::Work, Stream::main()).map_err(|e| format!("upload {e:?}"))?.view();
    let r = wf::dev_hedge_read(&x, analytic, block).map_err(|e| format!("{e:?}"))?;
    wf::scan_of_mode(&r, analytic, declared).map_err(|e| format!("{e:?}"))
}

/// Both frac modes: tight (rule L6' off) and declared at the analytic frac (on).
fn check(name: &str, hv: &[B], analytic: u32, block: usize) -> Result<usize, String> {
    for declared in [false, true] {
        let pin = wf::host_scan_mode(hv, Frac(analytic), block, declared).map_err(|e| format!("{name}: pin {e:?}"))?;
        let dev = dev_scan_mode(hv, analytic, block, declared).map_err(|e| format!("{name}: dev {e}"))?;
        if dev != pin {
            return Err(format!(
                "{name} declared={declared}: dev {:?} != pin {:?}",
                (dev.h_frac, dev.h_op_frac),
                (pin.h_frac, pin.h_op_frac)
            ));
        }
    }
    Ok(hv.len())
}

fn case_hedge_random() -> Result<usize, String> {
    let mut r = Lcg(7);
    let mut k = 0;
    // (n, block, analytic frac, mantissa bits, trailing zero bits)
    for (n, block, a, bits, tz) in [
        (1usize, 1usize, 10u32, 20u32, 0u32),
        (128, 128, 12, 30, 3),
        (1000, 128, 20, 40, 5),
        (4096, 128, 35, 50, 0),
        (5000, 128, 40, 45, 12),
        (1 << 16, 128, 30, 31, 9),
        (777, 64, 8, 18, 7),
    ] {
        let hv: Vec<B> = (0..n)
            .map(|_| {
                let m = ((r.next() >> (64 - bits)) as i64 >> tz) << tz;
                dy(if r.next() & 1 == 1 { -m } else { m }, a)
            })
            .collect();
        k += check(&format!("random n={n} b={block}"), &hv, a, block)?;
    }
    Ok(k)
}

fn case_hedge_edges() -> Result<usize, String> {
    let mut k = 0;
    // all zero
    k += check("zeros", &vec![B::from(0u64); 300], 9, 128)?;
    // one outlier in the last, partial block; the rest tiny
    let mut v: Vec<B> = (0..300).map(|i| dy((i % 7) as i64 - 3, 20)).collect();
    v[299] = dy(1 << 40, 20);
    k += check("outlier_tail", &v, 20, 128)?;
    // drop larger than the analytic frac: every value is a multiple of 2^20 at frac 4
    let v: Vec<B> = (0..256).map(|i| dy(((i as i64) - 100) << 20, 4)).collect();
    k += check("drop_gt_frac", &v, 4, 128)?;
    // widest magnitude that fits the budget: 62 bits at a nonzero drop
    let v: Vec<B> = (0..128).map(|i| dy(if i == 5 { (1i64 << 61) - 1 } else { 1 }, 30)).collect();
    k += check("wide62", &v, 30, 128)?;
    // sign mix at the centred edge: -1 and +1 only
    let v: Vec<B> = (0..128).map(|i| dy(if i % 2 == 0 { 1 } else { -1 }, 0)).collect();
    k += check("pm1", &v, 0, 128)?;
    Ok(k)
}

fn case_hedge_over_budget() -> Result<usize, String> {
    // 63 magnitude bits with no common factor: the pin guard panics, the twin refuses.
    let v: Vec<B> = (0..128).map(|i| dy(if i == 3 { (1i64 << 62) + 1 } else { 1 }, 10)).collect();
    match dev_scan(&v, 10, 128) {
        Err(_) => Ok(v.len()),
        Ok(s) => Err(format!("over budget answered {:?}", (s.h_frac, s.h_op_frac))),
    }
}

type Case = (&'static str, fn() -> Result<usize, String>);
const CASES: &[Case] =
    &[("hedge_random", case_hedge_random), ("hedge_edges", case_hedge_edges), ("hedge_over_budget", case_hedge_over_budget)];

#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_gk_edges() {
    let mut fails = vec![];
    for (name, f) in CASES {
        match f() {
            Ok(k) => eprintln!("[WF-GK] {name} ok elements={k}"),
            Err(e) => {
                eprintln!("[WF-GK] {name} FAIL {e}");
                fails.push(format!("{name}: {e}"));
            }
        }
    }
    assert!(fails.is_empty(), "wf: {} failed: {fails:?}", fails.len());
}

/// T-SC1: the WF kernels on secret-valued inputs of one public shape. The
/// seed (`WF_TSC1_SEED`) changes every value, the magnitude spread and the
/// position of the maximum. Run under nsys with 2 seeds: launch lists and
/// output sizes must match, outputs must differ.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_tsc1() {
    use crate::gpu1to1::a8;
    let seed: u64 = std::env::var("WF_TSC1_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let (n, block, analytic) = (5000usize, 128usize, 24u32);
    let bits = 20 + (seed % 21) as u32;
    let tz = (seed % 5) as u32;
    let mut hv: Vec<B> = (0..n)
        .map(|_| {
            let m = ((r.next() >> (64 - bits)) as i64 >> tz) << tz;
            dy(if r.next() & 1 == 1 { -m } else { m }, analytic)
        })
        .collect();
    hv[(r.next() % n as u64) as usize] = dy(1i64 << (bits + 2), analytic);
    let x = DevBuf::<B>::upload_on(&hv, Class::Work, Stream::main()).expect("upload h").view();
    let rd = wf::dev_hedge_read(&x, analytic, block).expect("hedge");
    let sc = wf::scan_of(&rd, analytic).expect("scan");
    let a: Vec<u64> = (0..n).map(|_| r.next() % crate::spec_gl::P).collect();
    let b: Vec<u64> = (0..n).map(|_| r.next() % crate::spec_gl::P).collect();
    let up = |v: &[u64]| {
        let t: Vec<B> = v.iter().map(|&u| B::from(u)).collect();
        DevBuf::<B>::upload_on(&t, Class::Work, Stream::main()).expect("upload").view()
    };
    let (da, db) = (up(&a), up(&b));
    let gm = a8::dev_add(&da, &db).expect("acc");
    let out = gm.download_u64().expect("acc download");
    let dig = out.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v).wrapping_mul(0x100000001b3));
    let hg = rd.block_max.iter().fold(rd.max_all ^ rd.or_all, |h, &v| (h ^ v).wrapping_mul(0x100000001b3));
    eprintln!(
        "[WF-TSC1] seed={seed} sizes block_max={} glob=2 acc={} h_frac={} digest hedge={hg:016x} acc={dig:016x}",
        rd.block_max.len(),
        out.len(),
        sc.h_frac
    );
}

/// T-SC1 for the wired path (`wf.attn`): K-ATTN through `wf::hook_attn` on
/// secret-valued fp8 codes of one public shape. Run under nsys with 2 seeds.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_attn_tsc1() {
    use crate::fp8::Fp8;
    let seed: u64 = std::env::var("WF_TSC1_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let (ns, heads, kv, dh) = (7usize, 8usize, 2usize, 64usize);
    let s = 1usize << ns;
    let (e0, e1) = (3 + (seed % 4), 9 + (seed % 5));
    let mut mk = |n: usize| -> Vec<Fp8> {
        (0..n)
            .map(|_| loop {
                let x = r.next();
                let e = e0 + (x >> 8) % (e1 - e0 + 1);
                let f = Fp8 { sign: x & 1 == 1, exp: e as u8, mantissa: ((x >> 1) & 7) as u8 };
                if !(f.exp == 15 && f.mantissa == 7) {
                    break f;
                }
            })
            .collect()
    };
    let q: Vec<Vec<Fp8>> = (0..heads).map(|_| mk(s * dh)).collect();
    let k: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let v: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let inp = wf::AttnIn {
        ns,
        nd: 6,
        cfg: &cfg,
        q: q.iter().map(|x| x.as_slice()).collect(),
        k: k.iter().map(|x| x.as_slice()).collect(),
        v: v.iter().map(|x| x.as_slice()).collect(),
        vf: vec![9; kv],
    };
    let out = wf::hook_attn(&inp).expect("wf.attn device path");
    let dig = out.iter().fold(0xcbf29ce484222325u64, |h, (a, d)| {
        let h = a.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
        d.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
    });
    eprintln!(
        "[WF-TSC1] attn seed={seed} heads={} av_len={} denom_len={} digest={dig:016x}",
        out.len(),
        out[0].0.len(),
        out[0].1.len()
    );
}

/// Wall time of `wf::hook_attn` at the 1x4096 layer shape (H 32, KV 8), for
/// the design note. Not a timed row: a device test on whatever box runs it.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_attn_time() {
    use crate::fp8::Fp8;
    let mut r = Lcg(77);
    let (ns, heads, kv, dh) = (12usize, 32usize, 8usize, 64usize);
    let s = 1usize << ns;
    let mut mk = |n: usize| -> Vec<Fp8> {
        (0..n)
            .map(|_| loop {
                let x = r.next();
                let f = Fp8 { sign: x & 1 == 1, exp: (4 + (x >> 8) % 4) as u8, mantissa: ((x >> 1) & 7) as u8 };
                if !(f.exp == 15 && f.mantissa == 7) {
                    break f;
                }
            })
            .collect()
    };
    let q: Vec<Vec<Fp8>> = (0..heads).map(|_| mk(s * dh)).collect();
    let k: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let v: Vec<Vec<Fp8>> = (0..kv).map(|_| mk(s * dh)).collect();
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let inp = wf::AttnIn {
        ns,
        nd: 6,
        cfg: &cfg,
        q: q.iter().map(|x| x.as_slice()).collect(),
        k: k.iter().map(|x| x.as_slice()).collect(),
        v: v.iter().map(|x| x.as_slice()).collect(),
        vf: vec![9; kv],
    };
    for i in 0..4 {
        let t = std::time::Instant::now();
        let out = wf::hook_attn(&inp).expect("wf.attn device path");
        eprintln!("[WF-ATTN-TIME] call {i} wall {:.3} s heads {}", t.elapsed().as_secs_f64(), out.len());
    }
}

/// R-SC3 for `wf.acc`: the secret head sum is zero when it is freed, on a
/// normal drop and on unwinding. The scratch hook reads the block back after
/// the scrub and before the free.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_acc_scrub() {
    use crate::gpu1to1::a8;
    use crate::gpu_ntt::SCRUB_READBACK;
    let n = 4096usize;
    let mut r = Lcg(99);
    let mk = |r: &mut Lcg| {
        let t: Vec<B> = (0..n).map(|_| B::from(r.next() % crate::spec_gl::P)).collect();
        DevBuf::<B>::upload_on(&t, Class::Work, Stream::main()).expect("upload").view()
    };
    let (da, db) = (mk(&mut r), mk(&mut r));
    // A plain output is not scrubbed: the hook stays empty.
    SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
    drop(a8::dev_add_class(&da, &db, false).expect("add"));
    assert!(SCRUB_READBACK.with(|c| c.borrow().is_none()), "plain output must not run the scrub");
    // Secret output: holds data while alive, zero at the free.
    let gm = a8::dev_add_class(&da, &db, true).expect("add secret");
    let live = gm.download_u64().expect("download");
    assert!(live.iter().any(|&v| v != 0), "the sum must hold data before the drop");
    drop(gm);
    let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).expect("scrub hook ran");
    assert_eq!(back.len(), n);
    assert!(back.iter().all(|&v| v == 0), "freed block not zero");
    // Unwinding.
    let gm = a8::dev_add_class(&da, &db, true).expect("add secret");
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _held = gm;
        panic!("wf.acc unwind test");
    }));
    assert!(res.is_err());
    let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).expect("scrub hook ran on unwind");
    assert!(back.len() == n && back.iter().all(|&v| v == 0), "unwound block not zero");
    // Through the hook path: the output of acc_twin is secret (error paths drop it the same way).
    eprintln!("[WF-ACC-SCRUB] PASS n={n}");
}

/// The fp8 codes of 3 casts land in 1 `Class::Secret` buffer, byte-equal to the
/// host codes of each cast; a part not written by the twin gives no handle.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_codes_dev() {
    use crate::fp8::Fp8;
    use crate::gpu1to1::a8;
    use crate::gpu1to1::k2_ffi;
    use crate::gpu1to1::model::a8 as m;
    use crate::gpu1to1::wf_codes::CodeSet;
    let (parts, per, tf) = (3usize, 512usize, 30u32);
    let mut r = Lcg(5);
    let mut all: Vec<u8> = Vec::new();
    let cs = CodeSet::new(parts, per, true);
    for i in 0..parts {
        let vals: Vec<B> = (0..per)
            .map(|_| {
                let m = ((r.next() >> 50) as i64 - (1 << 13)) as i64;
                dy(m, tf)
            })
            .collect();
        let x = DevBuf::<B>::upload_on(&vals, Class::Work, Stream::main()).expect("upload").view();
        let bytes = cs
            .cast(i, || a8::with_cast_table::<Fp8, _>(m::QFmt::Fp8, |t| a8::dev_cast(&x, m::QFmt::Fp8, &t.dev, tf, tf)))
            .expect("cast")
            .1;
        assert_eq!(bytes.len(), per);
        all.extend_from_slice(&bytes);
    }
    let h = cs.finish().expect("handle when every part was written");
    assert_eq!(h.len(), parts * per);
    let mut back = vec![0u8; h.len()];
    // SAFETY: h holds len bytes; the copy syncs the main stream.
    let rc = unsafe {
        k2_ffi::zkml_1to1_k2_d2h(back.as_mut_ptr() as *mut _, h.ptr() as *const _, h.len(), Stream::main().raw())
    };
    assert_eq!(rc, 0);
    assert_eq!(back, all, "device codes differ from the host codes");
    assert!(all.iter().any(|&b| b != 0));
    // A part the twin did not write: no handle.
    let cs = CodeSet::new(2, per, true);
    let vals: Vec<B> = (0..per).map(|_| dy(3, tf)).collect();
    let x = DevBuf::<B>::upload_on(&vals, Class::Work, Stream::main()).expect("upload").view();
    let _ = cs.cast(0, || a8::with_cast_table::<Fp8, _>(m::QFmt::Fp8, |t| a8::dev_cast(&x, m::QFmt::Fp8, &t.dev, tf, tf)));
    assert!(cs.finish().is_none(), "1 of 2 parts written must give no handle");
    eprintln!("[WF-CODES] PASS parts={parts} per={per}");
}

/// R-SC3 for a secret `DeviceResident` (attn_h per head, the first head's wo
/// output): device block and host mirror read back as zero after the drop, with
/// a clone sharing the handle, on a normal drop and on unwinding.
#[cfg(feature = "cuda_kernels")]
#[test]
fn wf_resident_secret_scrub() {
    use crate::gpu_ntt::SCRUB_READBACK;
    use crate::gpu_pipeline::{GpuPipeline, MIRROR_SCRUB_READBACK};
    let n = 4096usize;
    let host: Vec<B> = (0..n as u64).map(|i| B::from(i * 7 + 1)).collect();
    let take = || {
        (
            SCRUB_READBACK.with(|c| c.borrow_mut().take()),
            MIRROR_SCRUB_READBACK.with(|c| c.borrow_mut().take()),
        )
    };
    let mut p = GpuPipeline::default();
    // Plain buffer: no scrub runs.
    let d = p.upload_base(&host);
    assert!(d.on_device());
    drop(d);
    let (g, m) = take();
    assert!(g.is_none() && m.is_none(), "plain buffer must not scrub");
    // Secret, with a clone: the scrub runs at the last drop only.
    let mut d = p.upload_base(&host);
    assert!(d.mark_secret(), "sole owner marks");
    let c = d.clone();
    drop(d);
    let (g, m) = take();
    assert!(g.is_none(), "device block must survive while a clone lives");
    assert!(m.map_or(false, |b| b.len() == n * 8 && b.iter().all(|&x| x == 0)), "mirror of the first drop");
    assert!(c.host_view().iter().any(|&w| w != B::from(0u64)), "clone mirror still holds data");
    drop(c);
    let (g, m) = take();
    let g = g.expect("device scrub ran");
    assert!(g.len() == n && g.iter().all(|&v| v == 0), "device block not zero");
    assert!(m.expect("mirror scrub ran").iter().all(|&x| x == 0), "clone mirror not zero");
    // A shared handle cannot be marked.
    let mut d = p.upload_base(&host);
    let c = d.clone();
    assert!(!d.mark_secret());
    drop((d, c));
    // Unwinding.
    let mut d = p.upload_base(&host);
    assert!(d.mark_secret());
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _held = d;
        panic!("resident unwind test");
    }));
    assert!(r.is_err());
    let (g, m) = take();
    assert!(g.map_or(false, |b| b.len() == n && b.iter().all(|&v| v == 0)), "unwound device block");
    assert!(m.map_or(false, |b| b.iter().all(|&x| x == 0)), "unwound mirror");
    eprintln!("[WF-RESIDENT-SCRUB] PASS n={n}");
}
