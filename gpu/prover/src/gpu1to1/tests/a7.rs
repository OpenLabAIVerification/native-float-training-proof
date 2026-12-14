#![cfg(test)]
//! A7: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Each case prints `[A7-GK] pass <name>` or `[A7-GK] FAIL <name>: <why>`.
//! Forced-error cases need `--features gk_test`; without it they fail.

use crate::gpu1to1::a7;
use crate::gpu1to1::core::{B, E};
use crate::gpu1to1::k2::{Class, DevBuf};
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::model::a7 as ma;
use crate::gpu1to1::model::k2 as m;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Edge,
    Fallback,
    Census,
}

struct Case {
    kind: Kind,
    name: &'static str,
    run: fn() -> Result<(), String>,
}

/// The cases: the `edges::a7` set first, then these.
const CASES: &[Case] = &[
    Case { kind: Kind::Edge, name: "l15_edges_a7_device_equals_pin", run: l15_edges },
    Case { kind: Kind::Edge, name: "causal_device_equals_pin_and_dense_model", run: causal_edges },
    Case { kind: Kind::Edge, name: "causal_bad_arity_is_none_before_the_probe", run: causal_arity },
    Case { kind: Kind::Edge, name: "interleave_equals_model", run: interleave_edges },
    Case { kind: Kind::Edge, name: "padcomb_mask_trivial_shapes_skip_the_probe", run: trivial_shapes },
    Case { kind: Kind::Edge, name: "mask_twin_equals_pin_and_model", run: mask_edges },
    Case { kind: Kind::Edge, name: "padcomb_twin_equals_pin_and_model", run: padcomb_edges },
    Case { kind: Kind::Fallback, name: "causal_forced_errors_clean_state", run: causal_forced },
    Case { kind: Kind::Fallback, name: "padcomb_mask_forced_alloc_clean_state", run: padcomb_mask_forced },
    Case { kind: Kind::Census, name: "causal_census_fires", run: causal_census },
    Case { kind: Kind::Census, name: "bench_step10_mask_split_if_l5_bench", run: bench_step10 },
];

fn run(kind: Kind, label: &str) {
    let sel: Vec<&Case> = CASES.iter().filter(|c| c.kind == kind).collect();
    assert!(!sel.is_empty(), "a7: no {label} cases");
    let mut fails = Vec::new();
    for c in sel {
        match (c.run)() {
            Ok(()) => println!("[A7-GK] pass {}", c.name),
            Err(e) => {
                println!("[A7-GK] FAIL {}: {e}", c.name);
                fails.push(c.name);
            }
        }
    }
    assert!(fails.is_empty(), "a7 {label}: failed cases {fails:?}");
}

fn ensure(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(what()) }
}

const CAUSAL: &str = "sub.1to1.a7.causal";

fn counts(site: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
}

/// A pin device call after an A7 error must still pass.
fn pin_call_passes() -> Result<(), String> {
    let rc = crate::gpu1to1::a7_ffi::clear_error();
    ensure(rc == 0, || format!("a CUDA error was left pending: rc={rc}"))?;
    let v: Vec<u64> = (0..4099u64).map(|i| i.wrapping_mul(0x9e37_79b9) % m::P).collect();
    let g = crate::gpu_ntt::GpuMatrix::register(&v).ok_or("pin register failed")?;
    let back = g.download_u64().map_err(|rc| format!("pin download rc={rc}"))?;
    ensure(back == v, || "pin round trip differs".into())
}

fn pin_causal(ns: usize, p: &[E]) -> E {
    zkml_reduction::resident::attn::sound::causal_mask_mle(ns, p)
}

/// Device == pin `causal_mask_mle` on every edge point, and == the dense model
/// for ns <= 7; with K2 off and on.
fn causal_edges() -> Result<(), String> {
    for k2 in [false, true] {
        let mut out: Result<(), String> = Ok(());
        flags::with(Wp::K2, k2, || {
            out = (|| {
                for &ns in ma::CAUSAL_NS {
                    for (t, p) in ma::causal_points(ns, 0xa7c + ns as u64).iter().enumerate() {
                        let tag = format!("k2={k2} ns={ns} point {t}");
                        let d = a7::hook_causal_mask(ns, p).ok_or_else(|| format!("{tag}: device None"))?;
                        ensure(d == pin_causal(ns, p), || format!("{tag}: device != pin"))?;
                        if let Some(w) = ma::causal_dense(ns, p) {
                            ensure(d == w, || format!("{tag}: device != dense model"))?;
                        }
                    }
                }
                Ok(())
            })();
        });
        out?;
    }
    ensure(a7::causal_magnitude() == 1 << 26, || "magnitude is not 2^26".into())
}

/// The pin's host encode and tree of one mask row (`hash_pcs.rs:769-777`).
fn pin_mask(r: &[E], m: usize) -> (Vec<E>, Vec<Vec<crate::gpu1to1::core::Digest>>) {
    use crate::hash_pcs::{RsEncoder, build_tree};
    let (c0, c1): (Vec<B>, Vec<B>) = r.iter().map(|x| (x.c0, x.c1)).unzip();
    let enc_ref = RsEncoder::<B>::new(m);
    let mut scratch = vec![B::from(0u64); enc_ref.scratch_len()];
    let (mut e0, mut e1) = (vec![B::from(0u64); 2 * m], vec![B::from(0u64); 2 * m]);
    enc_ref.encode_into_padded(&c0[..m], &c0[m..], &mut e0, &mut scratch);
    enc_ref.encode_into_padded(&c1[..m], &c1[m..], &mut e1, &mut scratch);
    let enc: Vec<E> = e0.into_iter().zip(e1).map(|(a, b)| E::new(a, b)).collect();
    let levels = build_tree(enc.iter().map(zkml_reduction::hash_pcs::hash_mask_leaf).collect());
    (enc, levels)
}

/// Gate-mode counter moves of one upload of `v` (`note_upload` rule).
fn predict(v: &[B], origin: crate::gpu1to1::k2::Origin, acc: &mut (u64, u64)) {
    use crate::gpu1to1::core::DevElem;
    use crate::gpu1to1::k2::Origin;
    if !crate::gpu1to1::flags::gate_mode() || v.is_empty() {
        return;
    }
    let mut bytes = vec![0u8; v.len() * 8];
    B::pack(v, &mut bytes);
    acc.0 += bytes.iter().all(|&b| b == 0) as u64;
    let uses = crate::gpu1to1::k2::seen_uses(&bytes, origin) + 1;
    acc.1 += match origin {
        Origin::Fresh => uses >= 2,
        Origin::Stored => uses > 6,
        _ => false,
    } as u64;
}

/// One edge case: device == pin, census +1 or no visit, counters == model.
fn l15_case(c: &crate::gpu1to1::edges::a7::Case) -> Result<(), String> {
    use crate::gpu1to1::edges::a7::Kind as K;
    use crate::gpu1to1::k2::Origin;
    let mut want = (0u64, 0u64);
    let (z0, r0, m0) = crate::gpu1to1::k2::priv_counts();
    let (site, expect_none) = match &c.kind {
        K::Combine(s) => ("sub.1to1.a7.padcomb", s.expect_none()),
        K::Mask(_) => ("sub.1to1.a7.mask", false),
        K::Causal(s) => (CAUSAL, s.expect_none()),
    };
    let c0 = counts(site);
    match &c.kind {
        K::Combine(s) => {
            let (pad, eq) = (s.pad_b(), s.eq_row_e());
            if !expect_none {
                predict(&pad, Origin::Stored, &mut want);
            }
            let d = a7::hook_pad_combine(&pad, s.m_rows, s.pad_cols, &eq);
            if expect_none {
                ensure(d.is_none(), || "pad_cols = 0 gave a value".into())?;
            } else {
                let d = d.ok_or("device None")?;
                let pin = crate::sumcheck_ext::restrict_base_by_ext(&pad, &eq, s.m_rows, s.pad_cols, true);
                ensure(d == pin, || "device != pin restrict_base_by_ext".into())?;
                ensure(d == s.serial(), || "device != serial fold".into())?;
            }
        }
        K::Mask(s) => {
            let r = s.r();
            predict(&r[..s.m].iter().map(|x| x.c0).chain(r[..s.m].iter().map(|x| x.c1)).collect::<Vec<_>>(), Origin::Fresh, &mut want);
            predict(&r[s.m..].iter().map(|x| x.c0).chain(r[s.m..].iter().map(|x| x.c1)).collect::<Vec<_>>(), Origin::Fresh, &mut want);
            let (enc, levels) = a7::hook_mask_encode(&r, s.m, s.n_enc()).ok_or("device None")?;
            let (pe, pl) = pin_mask(&r, s.m);
            ensure(enc == pe, || "codeword != pin encoder".into())?;
            ensure(levels == pl, || "levels != pin build_tree".into())?;
        }
        K::Causal(s) => {
            let p = s.point();
            let d = a7::hook_causal_mask(s.ns, &p);
            if expect_none {
                ensure(d.is_none(), || "bad arity gave a value".into())?;
            } else {
                let d = d.ok_or("device None")?;
                ensure(d == pin_causal(s.ns, &p), || "device != pin causal_mask_mle".into())?;
                if let Some(w) = ma::causal_dense(s.ns, &p) {
                    ensure(d == w, || "device != dense model".into())?;
                }
            }
        }
    }
    let c1 = counts(site);
    if expect_none {
        ensure(c1.visits() == c0.visits(), || "a None case visited the probe".into())?;
    } else {
        ensure(c1.device == c0.device + 1 && c1.launch_failed == c0.launch_failed, || format!("census {c0:?} -> {c1:?}"))?;
    }
    let (z1, r1, m1) = crate::gpu1to1::k2::priv_counts();
    let got = (z1 - z0, r1 - r0, m1 - m0);
    ensure(got == (want.0, want.1, 0), || format!("priv counters {got:?} != input model {want:?}"))
}

/// The `edges::a7` set (and its box-only big cases), with K2 off, then on.
fn l15_edges() -> Result<(), String> {
    use crate::gpu1to1::edges::a7 as ea;
    let mut all = ea::cases();
    let n_small = all.len();
    all.extend(ea::big_cases());
    ensure(n_small > 200, || format!("edges::a7 has {n_small} cases"))?;
    let (z0, r0, _) = crate::gpu1to1::k2::priv_counts();
    let mut n = 0usize;
    for k2 in [false, true] {
        let mut out: Result<(), String> = Ok(());
        flags::with(Wp::K2, k2, || {
            out = (|| {
                for c in all.iter().take(if k2 { n_small } else { all.len() }) {
                    l15_case(c).map_err(|e| format!("k2={k2} {}: {e}", c.name))?;
                    n += 1;
                }
                Ok(())
            })();
        });
        out?;
    }
    let (z1, r1, _) = crate::gpu1to1::k2::priv_counts();
    println!("[A7-GK] l15 edges: {n} runs ({n_small} cases + {} big); gate-mode input counters zero={} reused={}", all.len() - n_small, z1 - z0, r1 - r0);
    Ok(())
}

fn causal_arity() -> Result<(), String> {
    let c0 = counts(CAUSAL);
    for (ns, len) in [(2usize, 3usize), (0, 1), (3, 0), (usize::MAX, 2)] {
        let p = vec![E::from(1u64); len];
        ensure(a7::hook_causal_mask(ns, &p).is_none(), || format!("ns={ns} len={len}: not None"))?;
    }
    ensure(counts(CAUSAL).visits() == c0.visits(), || "a bad arity visited the probe".into())
}

#[cfg(feature = "gk_test")]
fn causal_forced() -> Result<(), String> {
    let p = ma::causal_points(5, 0xa7f).pop().ok_or("no point")?;
    for (what, step) in [("a7 launch", 1i32), ("k2 malloc", -1), ("k2 h2d", -2)] {
        let c0 = counts(CAUSAL);
        // SAFETY: test setters of statics in a7_causal.cu and k2_arena.cu.
        unsafe {
            if step > 0 {
                crate::gpu1to1::a7_ffi::zkml_1to1_a7_force_fail(step);
            } else {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(-step);
            }
        }
        let r = a7::hook_causal_mask(5, &p);
        unsafe {
            crate::gpu1to1::a7_ffi::zkml_1to1_a7_force_fail(0);
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(0);
        }
        ensure(r.is_none(), || format!("{what}: forced error gave a value"))?;
        let c1 = counts(CAUSAL);
        ensure(c1.launch_failed == c0.launch_failed + 1 && c1.device == c0.device, || format!("{what}: census {c1:?}"))?;
        pin_call_passes().map_err(|e| format!("{what}: {e}"))?;
        ensure(a7::hook_causal_mask(5, &p) == Some(pin_causal(5, &p)), || format!("{what}: no recovery"))?;
    }
    Ok(())
}

#[cfg(not(feature = "gk_test"))]
fn causal_forced() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

/// The H14 interleave kernel: rows (c0, c1) into gl2, == the model's pairing.
fn interleave_edges() -> Result<(), String> {
    for &n in &[0usize, 1, 4, 1 << 10, 1 << 18] {
        let rows = m::sample_b(2 * n, 0x1e + n as u64);
        let d = DevBuf::upload(&rows, Class::Secret).map_err(|e| format!("n={n}: upload {e:?}"))?;
        let out = a7::interleave_dev(&d, n).map_err(|e| format!("n={n}: {e:?}"))?;
        ensure(out.class() == Class::Secret, || format!("n={n}: output not Secret"))?;
        let got = out.download().map_err(|e| format!("n={n}: download {e:?}"))?;
        let want: Vec<E> = (0..n).map(|j| E::new(rows[j], rows[n + j])).collect();
        ensure(got == want, || format!("n={n}: device != model"))?;
    }
    let d = DevBuf::upload(&m::sample_b(5, 1), Class::Secret).map_err(|e| format!("{e:?}"))?;
    ensure(a7::interleave_dev(&d, 2).is_err(), || "odd row count accepted".into())
}

/// H14 end to end: device codeword and levels == the pin encoder and tree, ==
/// the naive model for m <= 2^10; every checked path verifies; census +1 a call.
fn mask_edges() -> Result<(), String> {
    use crate::hash_pcs::{RsEncoder, build_tree, merkle_path};
    use zkml_reduction::hash_pcs::{hash_mask_leaf, verify_path};
    for &m in &[2usize, 4, 1 << 10, 1 << 17] {
        for pad_cols in if m > 2 { vec![0usize, 1, m / 2] } else { vec![0, 1] } {
            let tag = format!("m={m} pad_cols={pad_cols}");
            let mut r = ma::mask_row(m, pad_cols, 0x3a7 ^ (m * 7 + pad_cols) as u64);
            if m == 2 && pad_cols == 0 {
                // rows 0, 1 are fixed: a 2nd equal Fresh upload is a real `reused`
                r.swap(0, 1);
            }
            let n_enc = 2 * m;
            let c0 = counts("sub.1to1.a7.mask");
            let (enc, levels) = a7::hook_mask_encode(&r, m, n_enc).ok_or_else(|| format!("{tag}: device None"))?;
            ensure(counts("sub.1to1.a7.mask").device == c0.device + 1, || format!("{tag}: census"))?;
            let (c0v, c1v): (Vec<B>, Vec<B>) = r.iter().map(|x| (x.c0, x.c1)).unzip();
            let enc_ref = RsEncoder::<B>::new(m);
            let mut scratch = vec![B::from(0u64); enc_ref.scratch_len()];
            let (mut e0, mut e1) = (vec![B::from(0u64); n_enc], vec![B::from(0u64); n_enc]);
            enc_ref.encode_into_padded(&c0v[..m], &c0v[m..], &mut e0, &mut scratch);
            enc_ref.encode_into_padded(&c1v[..m], &c1v[m..], &mut e1, &mut scratch);
            let pin: Vec<E> = e0.into_iter().zip(e1).map(|(a, b)| E::new(a, b)).collect();
            ensure(enc == pin, || format!("{tag}: codeword != pin encoder"))?;
            let pin_levels = build_tree(pin.iter().map(hash_mask_leaf).collect());
            ensure(levels == pin_levels, || format!("{tag}: levels != build_tree"))?;
            if m <= 1 << 10 {
                ensure(ma::mask_encode_model(&r, m, n_enc).as_ref() == Some(&enc), || format!("{tag}: != model"))?;
                ensure(ma::mask_levels_model(&enc) == levels, || format!("{tag}: levels != model"))?;
            }
            let root = levels.last().and_then(|l| l.first()).copied().ok_or_else(|| format!("{tag}: no root"))?;
            for i in [0, 1, n_enc / 2, n_enc - 1] {
                let ok = verify_path(hash_mask_leaf(&enc[i]), i, &merkle_path(&levels, i), &root);
                ensure(ok, || format!("{tag}: path {i} does not verify"))?;
            }
        }
    }
    Ok(())
}
/// H13 end to end: device == `restrict_base_by_ext` == the serial-fold model.
fn padcomb_edges() -> Result<(), String> {
    for (m_rows, pad_cols) in [(1usize, 1usize), (1, 2052), (2, 1), (2, 2052), (1 << 11, 1), (1 << 11, 2052)] {
        let tag = format!("m_rows={m_rows} pad_cols={pad_cols}");
        let mut pad = m::sample_b(m_rows * pad_cols, 0x9c0 + m_rows as u64);
        pad[0] = B::from(m::P - 1);
        let mut eq = m::sample_e(m_rows, 0x9d0 + pad_cols as u64);
        eq[0] = E::from(0u64);
        if m_rows > 1 {
            eq[m_rows - 1] = E::from(0u64);
        }
        let c0 = counts("sub.1to1.a7.padcomb");
        let d = a7::hook_pad_combine(&pad, m_rows, pad_cols, &eq).ok_or_else(|| format!("{tag}: device None"))?;
        ensure(counts("sub.1to1.a7.padcomb").device == c0.device + 1, || format!("{tag}: census"))?;
        let pin = crate::sumcheck_ext::restrict_base_by_ext(&pad, &eq, m_rows, pad_cols, true);
        ensure(d == pin, || format!("{tag}: device != pin"))?;
        ensure(d == ma::padcomb_model(&pad, m_rows, pad_cols, &eq), || format!("{tag}: device != model"))?;
    }
    Ok(())
}

/// `pad_cols == 0` (an open commitment) and bad shapes return `None` before the
/// probe, so no census record (else `not_resident` aborts the census check).
fn trivial_shapes() -> Result<(), String> {
    let (pc0, mk0) = (counts("sub.1to1.a7.padcomb"), counts("sub.1to1.a7.mask"));
    let eq = m::sample_e(4, 2);
    let pad = m::sample_b(8, 3);
    ensure(a7::hook_pad_combine(&[], 4, 0, &eq).is_none(), || "pad_cols = 0".into())?;
    ensure(a7::hook_pad_combine(&pad, 4, 3, &eq).is_none(), || "pad len != m_rows x pad_cols".into())?;
    ensure(a7::hook_pad_combine(&pad, 4, 2, &eq[..3]).is_none(), || "eq_row shorter than m_rows".into())?;
    let r = ma::mask_row(4, 2, 4);
    ensure(a7::hook_mask_encode(&r, 4, 9).is_none(), || "n_enc != 2m".into())?;
    ensure(a7::hook_mask_encode(&r[..3], 4, 8).is_none(), || "r shorter than m".into())?;
    ensure(a7::hook_mask_encode(&ma::mask_row(4, 5, 4), 4, 8).is_none(), || "pad longer than m".into())?;
    ensure(a7::hook_mask_encode(&[], 0, 0).is_none(), || "m = 0".into())?;
    let (pc1, mk1) = (counts("sub.1to1.a7.padcomb"), counts("sub.1to1.a7.mask"));
    ensure(pc1.visits() == pc0.visits() && mk1.visits() == mk0.visits(), || "a trivial shape visited a probe".into())
}

/// A failed device step (a forced K2 malloc) gives `None`, a `launch_failed`
/// record and a clean CUDA state; the secret uploads scrub on the error path.
#[cfg(feature = "gk_test")]
fn padcomb_mask_forced() -> Result<(), String> {
    let pad = m::sample_b(2 * 7, 5);
    let eq = m::sample_e(2, 6);
    let r = ma::mask_row(16, 8, 7);
    for (site, what) in [("sub.1to1.a7.padcomb", "padcomb"), ("sub.1to1.a7.mask", "mask")] {
        let c0 = counts(site);
        // Gate mode: earlier cases leave Secret blocks in quarantine.
        crate::gpu1to1::k2::drain_quarantine();
        let in0 = crate::gpu1to1::k2::in_use_bytes();
        // SAFETY: a test setter of a static in k2_arena.cu.
        unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(1) };
        let none = if what == "mask" {
            a7::hook_mask_encode(&r, 16, 32).is_none()
        } else {
            a7::hook_pad_combine(&pad, 2, 7, &eq).is_none()
        };
        unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_force_fail(0) };
        ensure(none, || format!("{what}: forced alloc error gave a value"))?;
        let c1 = counts(site);
        ensure(c1.launch_failed == c0.launch_failed + 1 && c1.device == c0.device, || format!("{what}: census {c1:?}"))?;
        crate::gpu1to1::k2::drain_quarantine();
        ensure(crate::gpu1to1::k2::in_use_bytes() == in0, || format!("{what}: device bytes leaked"))?;
        pin_call_passes().map_err(|e| format!("{what}: {e}"))?;
    }
    Ok(())
}

#[cfg(not(feature = "gk_test"))]
fn padcomb_mask_forced() -> Result<(), String> {
    Err("needs --features gk_test".into())
}

fn causal_census() -> Result<(), String> {
    let c0 = counts(CAUSAL);
    let pts = ma::causal_points(7, 0xa7d);
    for p in &pts {
        ensure(a7::hook_causal_mask(7, p).is_some(), || "device None".into())?;
    }
    let c1 = counts(CAUSAL);
    let n = pts.len() as u64;
    ensure(c1.device == c0.device + n && c1.host() == c0.host(), || format!("census {c0:?} -> {c1:?}, {n} calls"))
}

/// Bench (A0, timing only with `L5_BENCH=1`, on a quiet box): the pin's
/// 2 encodes and its leaves + tree of one mask row, at len = m + m/2, n_enc =
/// 2m. The draw and fix (`hash_pcs.rs:737-750`) are not timed here (no RNG
/// in this folder).
fn bench_step10() -> Result<(), String> {
    use crate::hash_pcs::{RsEncoder, build_tree, hash_leaves};
    if std::env::var("L5_BENCH").ok().as_deref() != Some("1") {
        println!("[A7-BENCH] not run (L5_BENCH unset)");
        return Ok(());
    }
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    for lg in [10usize, 13, 15, 16, 17] {
        let m = 1usize << lg;
        let n_enc = 2 * m;
        let r = ma::mask_row(m, m / 2, 0xa0 + lg as u64);
        let (mut te, mut tt, mut td) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..5 {
            let (c0, c1): (Vec<B>, Vec<B>) = r.iter().map(|x| (x.c0, x.c1)).unzip();
            let t0 = std::time::Instant::now();
            let enc_ref = RsEncoder::<B>::new(m);
            let mut scratch = vec![B::from(0u64); enc_ref.scratch_len()];
            let (mut e0, mut e1) = (vec![B::from(0u64); n_enc], vec![B::from(0u64); n_enc]);
            enc_ref.encode_into_padded(&c0[..m], &c0[m..], &mut e0, &mut scratch);
            enc_ref.encode_into_padded(&c1[..m], &c1[m..], &mut e1, &mut scratch);
            let enc: Vec<E> = e0.into_iter().zip(e1).map(|(a, b)| E::new(a, b)).collect();
            te.push(ms(t0));
            let t0 = std::time::Instant::now();
            let levels = build_tree(hash_leaves(n_enc, |j| zkml_reduction::hash_pcs::hash_mask_leaf(&enc[j])));
            tt.push(ms(t0));
            ensure(levels.last().map(|l| l.len()) == Some(1), || "no root".into())?;
            let mut d = None;
            flags::with(Wp::K2, true, || {
                let t0 = std::time::Instant::now();
                d = a7::hook_mask_encode(&r, m, n_enc);
                td.push(ms(t0));
            });
            ensure(d == Some((enc, levels)), || format!("m=2^{lg}: twin != host"))?;
        }
        for v in [&mut te, &mut tt, &mut td] {
            v.sort_by(|a, b| a.total_cmp(b));
        }
        println!(
            "[A7-BENCH] m=2^{lg} len={} n_enc={n_enc} encodes_ms={:.3} leaves_tree_ms={:.3} twin_k2_ms={:.3}",
            m + m / 2,
            te[2],
            tt[2],
            td[2]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a7_gk_edges() {
    run(Kind::Edge, "edge");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a7_gk_fallback() {
    run(Kind::Fallback, "fallback");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a7_census_fires() {
    run(Kind::Census, "census");
}
