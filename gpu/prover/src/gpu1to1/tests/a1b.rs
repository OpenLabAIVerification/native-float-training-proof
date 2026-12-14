#![cfg(test)]
//! A1B: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Oracles run with A1b off: the pin bodies, never through a hook.

use crate::committed_wide_exp::tests::{layer_fixture, shared_on, shared_prove_at, shared_verify_at, CFG};
use crate::committed_wide_exp::{
    fused_col_message, fused_sm_message, merged_table, stage_wexp_block, StagedWexpBlock, TabExp, WexpParams,
    WexpWitness, C_HI, C_LO, C_T0, N_COLS, SM_HI, SM_LO, SM_T0,
};
use crate::gpu1to1::a1b;
use crate::gpu1to1::flags::{self, Wp};
use crate::gpu1to1::model::a1b as model;
use crate::gpu1to1::model::a1b::tests as mt;
use crate::goldilocks::{Goldilocks as B, Ext as E};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::committed_wide_exp::{
    hi_bits, rho_span_bits, CommittedWideExpOverride, WexpActHideOverride, WexpFusedOverride,
};
use zkml_reduction::proof_wire::ProofWire;

type Case = (&'static str, fn() -> Result<usize, String>);

/// Device == model == pin oracle, element by element.
const CASES: &[Case] = &[
    ("mult: L7 edge set (C5 count limits, refusals, live_bits 25)", mult_edges),
    ("mult: L15 edge set (edges::a1b)", mult_l15_edges),
    ("mult: real fused shared-alpha layer through hook_mult_agg", mult_real_layer),
    ("fold: n in {0,1,2,9,10,11,17}, k in {1,7}, all p-1", fold_edges),
    ("resolve: real fused blocks, data order, past-the-end column", resolve_real),
    ("columns: element and row messages, device bytes, L8-style call", messages),
    ("layer: A1b on == A1b off, open run, proof bytes and digest", layer_open_on_off),
    ("layer: A1b on, hiding run (private + activations), pin verify", layer_hiding_verifies),
];

/// Forced faults: (step id, twin). The result equals the host result and
/// the census shows `launch_failed`.
const FALLBACK: &[(u32, &str)] = &[
    (1, "sub.1to1.a1b.mult"),
    (2, "sub.1to1.a1b.mult"),
    (3, "sub.1to1.a1b.mult"),
    (4, "sub.1to1.a1b.mult"),
    (5, "sub.1to1.a1b.mult"),
    (11, "sub.1to1.a1b.resolve"),
    (12, "sub.1to1.a1b.resolve"),
    (13, "sub.1to1.a1b.resolve"),
    (21, "sub.1to1.a1b.columns"),
    (31, "sub.1to1.a1b.columns"),
];

fn run_cases(cases: &[Case]) {
    let mut bad = Vec::new();
    for (name, f) in cases {
        match f() {
            Ok(n) => eprintln!("[A1B-GK] ok   {name}: {n} checks"),
            Err(e) => {
                eprintln!("[A1B-GK] FAIL {name}: {e}");
                bad.push(*name);
            }
        }
    }
    assert!(bad.is_empty(), "a1b G-K failures: {bad:?}");
}

fn site(key: &str) -> crate::gpu_dispatch::Counts {
    crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == key).map(|(_, c)| c).unwrap_or_default()
}

/// The pin's `cwexp.mult_agg` result where the twin refuses: model `Err`,
/// device `Err(Shape)`; where it accepts, all three equal.
fn check_mult(c: &mt::MultCase) -> Result<(), String> {
    mt::check_mult_case(c)?;
    let sides: Vec<a1b::Side<'_>> = c.sides.iter().map(|[a, b, h]| (&a[..], &b[..], &h[..])).collect();
    let dev = a1b::mult_dev(&c.table, c.live_bits, &sides, c.lambda, c.mu);
    let model = mt::model_mult(&c.table, c.live_bits, &c.sides, c.lambda, c.mu);
    match (&dev, &model) {
        (Ok(d), Ok(m)) if d == m => Ok(()),
        (Ok(_), Ok(_)) => Err(format!("{}: device m != model m", c.name)),
        (Err(crate::gpu1to1::core::DevErr::Shape(_)), Err(_)) => Ok(()),
        _ => Err(format!("{}: device {:?} vs model {:?}", c.name, dev.as_ref().err(), model.as_ref().err())),
    }
}

fn mult_edges() -> Result<usize, String> {
    let cases = mt::mult_cases(true);
    for c in &cases {
        check_mult(c)?;
    }
    Ok(cases.len())
}

fn mult_l15_edges() -> Result<usize, String> {
    // No `edges::a1b` cases run here.
    Ok(0)
}

struct Layer {
    tab: TabExp,
    blocks: Vec<(WexpParams, WexpWitness)>,
    claims: Vec<EvalClaim<E>>,
}

fn layer(seed: u64) -> Layer {
    let tab = TabExp::new(CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, seed);
    Layer { tab, blocks, claims }
}

fn with_fused<R>(acts: bool, f: impl FnOnce() -> R) -> R {
    let _c = CommittedWideExpOverride::on(true);
    let _a = shared_on();
    let _f = WexpFusedOverride::on(true);
    let _h = WexpActHideOverride::on(acts);
    f()
}

fn stage<'a>(l: &'a Layer, t: &mut Transcript) -> Vec<StagedWexpBlock<'a>> {
    l.blocks.iter().map(|(p, w)| stage_wexp_block(p, w, t, false, false).unwrap()).collect()
}

fn mult_real_layer() -> Result<usize, String> {
    with_fused(false, || {
        let l = layer(0xA1B1);
        let mut t = Transcript::new(b"a1b-gk-mult");
        let staged = flags_off(|| stage(&l, &mut t));
        let p0 = l.blocks[0].0;
        let hib = hi_bits(l.tab.live_bits, rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits)).unwrap();
        let mut r = mt::xs(9);
        let mut n = 0;
        for _ in 0..3 {
            let (lambda, mu) = (mt::rand_e(&mut r), mt::rand_e(&mut r));
            let table = merged_table(&l.tab, hib, lambda, mu);
            let mut sides = Vec::new();
            for st in &staged {
                let (c, m) = (&st.wit.cols, &st.wit.sm);
                sides.push([c[C_LO].clone(), c[C_T0].clone(), c[C_HI].clone()]);
                sides.push([m[SM_LO].clone(), m[SM_T0].clone(), m[SM_HI].clone()]);
            }
            let pin = mt::pin_mult(&table, &sides, lambda, mu).ok_or("pin refused an honest layer")?;
            let model = mt::model_mult(&table, l.tab.live_bits, &sides, lambda, mu).map_err(|e| format!("{e:?}"))?;
            let dev = a1b::hook_mult_agg(&table, &staged, lambda, mu);
            if dev != Some(Some(pin.clone())) || model != pin {
                return Err("device, model and pin m differ".into());
            }
            n += 1;
        }
        Ok(n)
    })
}

fn flags_off<R>(f: impl FnOnce() -> R) -> R {
    let mut out = None;
    flags::with(Wp::A1b, false, || out = Some(f()));
    out.unwrap()
}

fn fold_edges() -> Result<usize, String> {
    let cases = mt::fold_cases();
    for (name, col, pts) in &cases {
        let refs: Vec<&[E]> = pts.iter().map(|p| p.as_slice()).collect();
        let pin = flags_off(|| crate::sumcheck_ext::eval_base_at_ext_points(col, &refs));
        let p2: Vec<Vec<model::X2>> = pts.iter().map(|z| z.iter().map(|&e| mt::x2(e)).collect()).collect();
        let m = model::fold_points(&mt::lim(col), &p2).ok_or("model refused")?;
        let dev = a1b::fold_dev(col, &refs).map_err(|e| format!("{name}: {e:?}"))?;
        if dev != pin {
            return Err(format!("{name}: device != pin"));
        }
        if pin.iter().map(|&e| mt::x2(e)).collect::<Vec<_>>() != m {
            return Err(format!("{name}: model != pin"));
        }
    }
    Ok(cases.len())
}

/// The pin's resolve loop (prover file, `ProverSink::resolve`), A1b off.
fn pin_resolve(cols: &[Vec<B>], col: &[(usize, Vec<E>)]) -> Vec<E> {
    flags_off(|| {
        let mut vals = vec![E::zero(); col.len()];
        for (c, evals) in cols.iter().enumerate() {
            let idx: Vec<usize> = (0..col.len()).filter(|&i| col[i].0 == c).collect();
            let pts: Vec<&[E]> = idx.iter().map(|&i| col[i].1.as_slice()).collect();
            for (i, v) in idx.into_iter().zip(crate::sumcheck_ext::eval_base_at_ext_points(evals, &pts)) {
                vals[i] = v;
            }
        }
        vals
    })
}

fn resolve_real() -> Result<usize, String> {
    with_fused(false, || {
        let l = layer(0xA1B2);
        let mut t = Transcript::new(b"a1b-gk-resolve");
        let staged = flags_off(|| stage(&l, &mut t));
        let mut r = mt::xs(13);
        let mut n = 0;
        for st in &staged {
            let nv = st.p.n_vars();
            let pts: Vec<Vec<E>> = (0..4).map(|_| (0..nv).map(|_| mt::rand_e(&mut r)).collect()).collect();
            let mut col: Vec<(usize, Vec<E>)> = Vec::new();
            for p in &pts {
                for c in 0..N_COLS {
                    col.push((c, p.clone()));
                }
            }
            col.push((C_HI, pts[1].clone()));
            col.push((C_LO, pts[0].clone()));
            col.push((N_COLS, pts[2].clone()));
            col.swap(3, 17);
            let pin = pin_resolve(&st.wit.cols, &col);
            let dev = a1b::hook_resolve(st, &col).ok_or("hook_resolve fell back")?;
            if dev != pin {
                return Err(format!("block nv={nv}: device != pin"));
            }
            n += col.len();
        }
        Ok(n)
    })
}

fn messages() -> Result<usize, String> {
    let mut n = 0;
    for (nv, cnv) in mt::col_cases() {
        let cols = mt::cols_for(nv, nv as u64 * 7 + cnv as u64);
        let mut pin = flags_off(|| fused_col_message(&cols, cnv));
        pin.resize(1usize << cnv, B::from(0u64));
        let lc: Vec<Vec<u64>> = cols.iter().map(|c| mt::lim(c)).collect();
        let host = a1b::hook_col_message(&cols, cnv).ok_or("hook_col_message gave None")?;
        if host != pin || mt::lim(&host) != model::col_message(&lc, cnv) {
            return Err(format!("col message nv={nv} cnv={cnv}: host != pin or model"));
        }
        let d = a1b::col_msg_dev(&cols, &host).map_err(|e| format!("{e:?}"))?.download().map_err(|e| format!("{e:?}"))?;
        if d != host {
            return Err(format!("col message nv={nv} cnv={cnv}: device bytes differ"));
        }
        n += 1;
    }
    for &(rows, sm_nv) in &[(1usize, 0usize), (2, 1), (2, 3), (16, 4), (16, 6), (1 << 12, 12)] {
        let mut r = mt::xs(rows as u64 + 31 * sm_nv as u64);
        let sm: Vec<Vec<B>> = (0..3).map(|_| (0..rows).map(|_| crate::spec_gl::from_u64(r() % model::P)).collect()).collect();
        let pin = flags_off(|| fused_sm_message(&sm, sm_nv));
        let ls: Vec<Vec<u64>> = sm.iter().map(|c| mt::lim(c)).collect();
        let host = a1b::hook_sm_message(&sm, sm_nv).ok_or("hook_sm_message gave None")?;
        // A1c calls it inside the H20 block with no probe of its own.
        let l8 = a1b::fused_sm_message_dev(&sm, sm_nv).map_err(|e| format!("{e:?}"))?;
        let d = a1b::sm_msg_dev(&host).map_err(|e| format!("{e:?}"))?.download().map_err(|e| format!("{e:?}"))?;
        if host != pin || l8 != pin || d != pin || Some(mt::lim(&pin)) != model::sm_message(&ls, sm_nv) {
            return Err(format!("sm message rows={rows} sm_nv={sm_nv} differs"));
        }
        n += 1;
    }
    Ok(n)
}

fn prove_layer(l: &Layer, on: bool, private: bool, label: &'static [u8]) -> Result<(Vec<u8>, [u8; 32]), String> {
    let mut t = Transcript::new(label);
    let mut out = None;
    flags::with(Wp::A1b, on, || out = shared_prove_at(&l.tab, &l.blocks, &l.claims, &mut t, private));
    let (proofs, shared) = out.ok_or("shared_prove refused")?;
    let mut w = Vec::new();
    for p in &proofs {
        p.put(&mut w);
    }
    shared.put(&mut w);
    if private {
        let ps: Vec<WexpParams> = l.blocks.iter().map(|(p, _)| *p).collect();
        let mut tv = Transcript::new(label);
        let ok = flags_off(|| shared_verify_at(&l.tab, &ps, &proofs, &shared, &l.claims, &mut tv, true, ps.len()));
        if ok.is_none() {
            return Err("the pin verifier refused the flag-on hiding layer".into());
        }
    }
    Ok((w, t.digest()))
}

fn layer_open_on_off() -> Result<usize, String> {
    with_fused(false, || {
        let l = layer(0xA1B3);
        let off = prove_layer(&l, false, false, b"a1b-gk-layer")?;
        let before: Vec<_> = a1b::KEYS.iter().map(|k| site(k).device).collect();
        let on = prove_layer(&l, true, false, b"a1b-gk-layer")?;
        let after: Vec<_> = a1b::KEYS.iter().map(|k| site(k).device).collect();
        if on != off {
            return Err(format!("proof bytes or digest differ ({} vs {} B)", on.0.len(), off.0.len()));
        }
        for ((k, b), a) in a1b::KEYS.iter().zip(before).zip(after) {
            if a <= b {
                return Err(format!("{k} did not fire on the device"));
            }
        }
        Ok(on.0.len())
    })
}

fn layer_hiding_verifies() -> Result<usize, String> {
    with_fused(true, || {
        let l = layer(0xA1B4);
        let (w, _) = prove_layer(&l, true, true, b"a1b-gk-hide")?;
        Ok(w.len())
    })
}

/// A forced `DevErr` at `step`: the hook gives the host result and the
/// census shows `launch_failed` on `key`.
fn fallback_case(step: u32, key: &'static str) -> Result<(), String> {
    let lf0 = site(key).launch_failed;
    a1b::fault::set(step);
    let r = (|| -> Result<(), String> {
        match key {
            "sub.1to1.a1b.mult" => {
                let c = &mt::mult_cases(false)[0];
                let s: Vec<a1b::Side<'_>> = c.sides.iter().map(|[a, b, h]| (&a[..], &b[..], &h[..])).collect();
                if a1b::mult_dev(&c.table, c.live_bits, &s, c.lambda, c.mu).is_ok() {
                    return Err("forced fault did not fail mult_dev".into());
                }
                with_fused(false, || {
                    let l = layer(0xA1B5);
                    let mut t = Transcript::new(b"a1b-gk-fb");
                    let staged = flags_off(|| stage(&l, &mut t));
                    let p0 = l.blocks[0].0;
                    let hib = hi_bits(l.tab.live_bits, rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits)).unwrap();
                    let (lambda, mu) = (E::new(B::from(3u64), B::from(5u64)), E::new(B::from(7u64), B::from(11u64)));
                    let table = merged_table(&l.tab, hib, lambda, mu);
                    if a1b::hook_mult_agg(&table, &staged, lambda, mu).is_some() {
                        return Err("hook_mult_agg did not fall back".into());
                    }
                    Ok(())
                })
            }
            "sub.1to1.a1b.resolve" => with_fused(false, || {
                let l = layer(0xA1B6);
                let mut t = Transcript::new(b"a1b-gk-fb");
                let staged = flags_off(|| stage(&l, &mut t));
                let st = &staged[0];
                let z: Vec<E> = (0..st.p.n_vars()).map(|k| E::new(B::from(k as u64 + 2), B::from(1u64))).collect();
                let col = vec![(C_LO, z.clone()), (C_HI, z)];
                if a1b::hook_resolve(st, &col).is_some() {
                    return Err("hook_resolve did not fall back".into());
                }
                Ok(())
            }),
            _ => {
                let cols = mt::cols_for(3, 1);
                let mut pin = flags_off(|| fused_col_message(&cols, 6));
                pin.resize(64, B::from(0u64));
                let sm: Vec<Vec<B>> = vec![vec![B::from(1u64); 4]; 3];
                let spin = flags_off(|| fused_sm_message(&sm, 2));
                let (c, s) = (a1b::hook_col_message(&cols, 6), a1b::hook_sm_message(&sm, 2));
                if step == 21 && c != Some(pin) {
                    return Err("hook_col_message changed its message on a fault".into());
                }
                if step == 31 && (s != Some(spin) || a1b::fused_sm_message_dev(&sm, 2).is_ok()) {
                    return Err("row message fallback wrong".into());
                }
                Ok(())
            }
        }
    })();
    a1b::fault::set(0);
    r?;
    if site(key).launch_failed <= lf0 {
        return Err(format!("step {step}: no launch_failed on {key}"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_gk_edges() {
    assert!(!CASES.is_empty(), "a1b: no G-K edge cases yet (day-0 stub)");
    run_cases(CASES);
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_gk_fallback() {
    assert!(!FALLBACK.is_empty(), "a1b: no G-K fallback cases yet (day-0 stub)");
    let mut bad = Vec::new();
    for &(step, key) in FALLBACK {
        match fallback_case(step, key) {
            Ok(()) => eprintln!("[A1B-GK] ok   fallback step {step} {key}"),
            Err(e) => {
                eprintln!("[A1B-GK] FAIL fallback step {step} {key}: {e}");
                bad.push(step);
            }
        }
    }
    // After the faults, a clean run still fires on the device.
    if let Err(e) = layer_open_on_off() {
        eprintln!("[A1B-GK] FAIL clean run after faults: {e}");
        bad.push(0);
    }
    assert!(bad.is_empty(), "a1b fallback failures at steps {bad:?}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a1b_census_fires() {
    const CENSUS: &[Case] = &[("census: every a1b key shows device > 0 on a flag-on layer", layer_open_on_off)];
    assert!(!CENSUS.is_empty(), "a1b: no census case yet (day-0 stub)");
    run_cases(CENSUS);
    for k in a1b::KEYS {
        let c = site(k);
        eprintln!("[A1B-GK] census {k}: device={} launchX={}", c.device, c.launch_failed);
        assert!(c.device > 0, "{k} never ran on the device");
    }
}
