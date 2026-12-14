#![cfg(test)]
//! A2C: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Oracles: the pin `multiplicities_ext`; a transcription of the private
//! `lookup_wvals`; and in place, `prove_lean_cast` with A2c off (the pin body)
//! against A2c on, compared by the claims and the transcript digest.

/// The cases (`edges::a2c` adds its own).
const CASES: &[&str] = &[
    "wvals.random",
    "wvals.honest",
    "mult.edges",
    "mult.shapes",
    "mult.count_limits",
    "mult.wide_exp_table",
    "insitu.prove_lean_cast",
    "logup.kernels",
    "logup.hook",
    "l15.edges",
    "l15.big",
    "anchor.commit",
    "anchor.open",
];

#[cfg(feature = "cuda_kernels")]
mod run {
    use crate::committed_cast_lean::{
        active_slots, merged_table_active, prove_lean_cast, slots, CastFtreeOverride, LeanParams, Slot,
    };
    use crate::gpu1to1::a2c::{self, fault};
    use crate::gpu1to1::flags::{self, Wp};
    use crate::gpu1to1::model::a2c::testkit::*;
    use crate::gpu1to1::model::a2c::{mult_model, wvals_model, Ext, P};
    use crate::goldilocks::{Goldilocks as B, Ext as E};
    use crate::matmul::EvalClaim;
    use crate::transcript::Transcript;
    use zkml_reduction::committed_cast_logup::{multiplicities_ext, LogupInstVirtual};

    pub(super) fn counts(site: &str) -> crate::gpu_dispatch::Counts {
        crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
    }

    fn cu(cols: &[Vec<B>]) -> Vec<Vec<u64>> {
        cols.iter().map(|v| v.iter().map(|&x| c(x)).collect()).collect()
    }

    /// device == model == pin, element by element.
    pub(super) fn wvals3(tag: &str, cols: &[Vec<B>], lambda: B, mu: B, sl: &[Slot], widths: &[u32], n: usize) {
        // published copies die with this case's vectors, as at the hook sites
        let _ms = crate::gpu1to1::mirror::scope("gk.wvals3");
        let pin: Vec<u64> = pin_lookup_wvals(cols, lambda, mu, sl, widths, n).into_iter().map(c).collect();
        let model = wvals_model(&cu(cols), c(lambda), c(mu), sl, widths, n).expect("model refused");
        let dev: Vec<u64> = a2c::hook_wvals(cols, lambda, mu, sl, widths, n)
            .unwrap_or_else(|| panic!("{tag}: device fell back"))
            .into_iter()
            .map(c)
            .collect();
        assert_eq!(model.len(), pin.len(), "{tag}: model length");
        assert_eq!(dev.len(), pin.len(), "{tag}: device length");
        for k in 0..pin.len() {
            assert_eq!(model[k], pin[k], "{tag}: model element {k}");
            assert_eq!(dev[k], pin[k], "{tag}: device element {k}");
        }
        // H24b: the pin's `ccl.ftree_lift` of the pin wvals and of a table.
        let pin_b = pin_lookup_wvals(cols, lambda, mu, sl, widths, n);
        let mut table: Vec<B> = pin_b.iter().take(9).copied().collect();
        table.extend([b(0), b(1), b(P - 1)]);
        let lift = zkml_reduction::committed_cast_lean::lift;
        let k0 = counts("sub.1to1.a2c.wvals");
        let (we, te) = a2c::hook_wvals_ext(cols, lambda, mu, sl, widths, n, &table)
            .unwrap_or_else(|| panic!("{tag}: H24b fell back"));
        let k1 = counts("sub.1to1.a2c.wvals");
        assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: H24b device run");
        assert_eq!(we.len(), pin_b.len(), "{tag}: H24b length");
        for (k, (&x, &y)) in we.iter().zip(&pin_b).enumerate() {
            assert_eq!(ce(x), ce(lift(y)), "{tag}: H24b element {k}");
        }
        let te_pin: Vec<Ext> = table.iter().map(|&x| ce(lift(x))).collect();
        assert_eq!(te.iter().map(|&x| ce(x)).collect::<Vec<_>>(), te_pin, "{tag}: H24b table");
    }

    pub(super) fn wvals_random() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0001);
        let mut n_cases = 0;
        let mut lists: Vec<(String, Vec<Slot>, Vec<u32>)> = vec![(
            "hand".into(),
            vec![Slot::Fold, Slot::Range(0, 16), Slot::Pad(16), Slot::Range(1, 8), Slot::Pad(8), Slot::Range(2, 16)],
            vec![16u32, 8],
        )];
        for (name, p) in params() {
            if p.supported() {
                let (s, w) = slots(&p);
                lists.push((name.into(), s, w));
            }
        }
        for (name, sl, widths) in &lists {
            let n_cols = sl.iter().map(|s| if let Slot::Range(c, _) = s { *c + 1 } else { 3 }).max().unwrap_or(3).max(3);
            for n in [2usize, 32, 4096] {
                for (li, (lambda, mu)) in
                    [(0, 0), (1, 1), (P - 1, P - 1), (r.field(), r.field())].into_iter().enumerate()
                {
                    let cols: Vec<Vec<B>> =
                        (0..n_cols).map(|_| (0..n).map(|i| b(special(i, &mut r))).collect()).collect();
                    wvals3(&format!("{name} n={n} ls={li}"), &cols, b(lambda), b(mu), sl, widths, n);
                    n_cases += 1;
                }
            }
        }
        n_cases
    }

    pub(super) fn wvals_honest() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0002);
        let mut n_cases = 0;
        for (name, p) in params() {
            if !p.supported() {
                continue;
            }
            for n in [2usize, 32, 4096, 1 << 16] {
                let Some(cols) = honest_cols(&p, n, &mut r) else { continue };
                let (sl, widths) = active_slots(&p);
                wvals3(&format!("honest {name} n={n}"), &cols, b(r.field()), b(r.field()), &sl, &widths, n);
                n_cases += 1;
            }
        }
        assert!(n_cases >= 30, "too few honest witnesses: {n_cases}");
        n_cases
    }

    /// device == model == pin (`multiplicities_ext`), refusals included.
    pub(super) fn mult3(tag: &str, w: &[E], t: &[E]) {
        let pin = multiplicities_ext(w, t);
        let wc: Vec<Ext> = w.iter().map(|&x| ce(x)).collect();
        let tc: Vec<Ext> = t.iter().map(|&x| ce(x)).collect();
        let model = mult_model(&wc, &tc);
        let dev = a2c::mult_dev(w, t);
        assert_eq!(model, pin, "{tag}: model");
        match (&pin, dev) {
            (Some(pm), Ok(dm)) => assert_eq!(&dm, pm, "{tag}: device"),
            (None, Err(crate::gpu1to1::core::DevErr::Shape(_))) => {}
            (p, d) => panic!("{tag}: pin {:?} device {:?}", p.is_some(), d.map(|v| v.len())),
        }
        // The hook: same answer, and a refusal is the host's (outer None).
        let h = a2c::hook_multiplicities_ext(w, t);
        match (&pin, h) {
            (Some(pm), Some(Some(hm))) => assert_eq!(&hm, pm, "{tag}: hook"),
            (None, None) => {}
            (p, h) => panic!("{tag}: pin {:?} hook {:?}", p.is_some(), h.map(|x| x.is_some())),
        }
    }

    pub(super) fn mult_edges() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0003);
        let t = vec![ext(5, 0), ext(7, 0), ext(5, 0), ext(9, 1), ext(7, 0), ext(7, 0)];
        mult3("dup last wins", &[ext(5, 0), ext(7, 0), ext(7, 0), ext(9, 1), ext(5, 0)], &t);
        mult3("table len 1", &[ext(3, 4); 8], &[ext(3, 4)]);
        let t5: Vec<E> = (0..5).map(|i| ext(i, 0)).collect();
        mult3("table len 5", &(0..16).map(|i| ext(i % 5, 0)).collect::<Vec<_>>(), &t5);
        let tt: Vec<E> = (0..16).map(|i| ext(i, 0)).collect();
        let mut w0: Vec<E> = tt.clone();
        w0[0] = ext(99, 0);
        mult3("off-table first", &w0, &tt);
        let mut wl: Vec<E> = tt.clone();
        wl[15] = ext(99, 0);
        mult3("off-table last", &wl, &tt);
        let tc1 = vec![ext(1, 0), ext(1, 1), ext(1, P - 1)];
        mult3("c1 only", &[ext(1, 1), ext(1, 1), ext(1, P - 1), ext(1, 0)], &tc1);
        mult3("c1 off", &[ext(1, 2), ext(1, 0)], &tc1);
        let tz = vec![ext(0, 0), ext(P - 1, 0), ext(0, P - 1), ext(P - 1, P - 1)];
        mult3("0 and p-1", &[ext(P - 1, P - 1), ext(0, 0), ext(0, P - 1), ext(P - 1, 0), ext(0, 0)], &tz);
        let tdup: Vec<E> = (0..64).map(|i| ext(i % 3, i % 2)).collect();
        mult3("dense dups", &(0..256).map(|i| ext(i % 3, (i / 3) % 2)).collect::<Vec<_>>(), &tdup);
        let t1k: Vec<E> = (0..1024).map(|_| rand_ext(&mut r, true)).collect();
        mult3("each once", &t1k, &t1k);
        10
    }

    pub(super) fn mult_shapes() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0004);
        let mut n_cases = 0;
        for (tag, t_len, w_len, wide) in [
            ("hist 2^10", 1usize << 10, 1usize << 12, false),
            ("probe 2^19 w>t", 1 << 19, 1 << 20, false),
            ("witness 2^19 w<t", 1 << 19, 1 << 12, true),
            ("cast 2^17, w 2^22", 1 << 17, 1 << 22, false),
        ] {
            let mut t: Vec<E> = (0..t_len).map(|_| rand_ext(&mut r, wide)).collect();
            for _ in 0..64 {
                let a = (r.next() as usize) % t_len;
                let bb = (r.next() as usize) % t_len;
                t[bb] = t[a];
            }
            let w: Vec<E> = (0..w_len).map(|_| t[(r.next() as usize) % t_len]).collect();
            mult3(tag, &w, &t);
            let mut wbad = w.clone();
            wbad[w_len - 1] = ext(P - 2, P - 3);
            mult3(&format!("{tag} off-table"), &wbad, &t);
            n_cases += 2;
        }
        n_cases
    }

    /// All keys equal (one bucket gets every count), every bucket hit
    /// once, and the device time of the hot key.
    pub(super) fn mult_count_limits() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0005);
        let t: Vec<E> = (0..1usize << 17).map(|_| rand_ext(&mut r, false)).collect();
        for lg in [20usize, 22] {
            let w = vec![t[12345]; 1 << lg];
            let t0 = std::time::Instant::now();
            let d = a2c::mult_dev(&w, &t).expect("hot key on the device");
            let s = t0.elapsed().as_secs_f64();
            eprintln!("[A2C-GK-DEV] hot key |w|=2^{lg} |t|=2^17 device_s={s:.4}");
            assert_eq!(d[12345], 1u64 << lg);
            mult3(&format!("hot key 2^{lg}"), &w, &t);
        }
        let once: Vec<E> = (0..1usize << 20).map(|i| ext(i as u64, 1)).collect();
        mult3("every bucket once 2^20", &once, &once);
        3
    }

    /// The wide-exp per-block table, `|table| = 2^25 + 2^19` (memory check).
    pub(super) fn mult_wide_exp_table() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0006);
        let t_len = (1usize << 25) + (1 << 19);
        let t: Vec<E> = (0..t_len).map(|i| ext(i as u64, r.field())).collect();
        let w: Vec<E> = (0..1usize << 18).map(|_| t[(r.next() as usize) % t_len]).collect();
        mult3("wide-exp table", &w, &t);
        1
    }

    fn honest_shape(p: &LeanParams, n_vars: usize, r: &mut Rng) -> Option<(Vec<B>, Vec<u64>, Vec<bool>)> {
        let n = 1usize << n_vars;
        let f = p.frac_bits;
        let max_mag: u64 = 1u64 << (f + 6).min(60);
        let sgn: Vec<bool> = (0..n).map(|_| r.next() & 1 == 1).collect();
        let mag: Vec<u64> = (0..n).map(|i| if i % 7 == 0 { 0 } else { r.next() % max_mag }).collect();
        let wide: Vec<B> = (0..n).map(|i| crate::wide::fixed_point_to_field::<B>(sgn[i], mag[i], f)).collect();
        Some((wide, mag, sgn))
    }

    fn prove_once(p: &LeanParams, n_vars: usize, wide: &[B], mag: &[u64], sgn: &[bool], on: bool) -> Option<([u8; 32], Vec<String>)> {
        use crate::dyadic::Dyadic;
        let f = p.frac_bits as i32;
        let point: Vec<E> = (0..n_vars).map(|i| ext(7 + i as u64, 3)).collect();
        let _ft = CastFtreeOverride::on(true);
        let mut out = None;
        flags::with(Wp::A2c, on, || {
            let mut t = Transcript::new(b"a2c-insitu");
            let res = match p.alphabet {
                crate::committed_cast_lean::Alphabet::Fp8 => {
                    let o: Vec<crate::fp8::Fp8> =
                        (0..wide.len()).map(|i| <crate::fp8::Fp8 as Dyadic>::quantize_dyadic(sgn[i], mag[i], -f)).collect();
                    let of: Vec<B> = o.iter().map(|x| x.to_field::<B>()).collect();
                    let claim = EvalClaim { point: point.clone(), value: crate::sumcheck_ext::eval_base_at_ext(&of, &point) };
                    prove_lean_cast(wide, &o, n_vars, p, std::slice::from_ref(&claim), &mut t)
                }
                crate::committed_cast_lean::Alphabet::Bf16 => {
                    let o: Vec<crate::bf16::Bf16> =
                        (0..wide.len()).map(|i| <crate::bf16::Bf16 as Dyadic>::quantize_dyadic(sgn[i], mag[i], -f)).collect();
                    let of: Vec<B> = o.iter().map(|x| x.to_field::<B>()).collect();
                    let claim = EvalClaim { point: point.clone(), value: crate::sumcheck_ext::eval_base_at_ext(&of, &point) };
                    prove_lean_cast(wide, &o, n_vars, p, std::slice::from_ref(&claim), &mut t)
                }
            };
            out = res.map(|(ic, _proof)| {
                (t.digest(), ic.iter().map(|c| format!("{:?}|{:?}", c.point, c.value)).collect())
            });
        });
        out
    }

    /// The pin body (A2c off) against both twins (A2c on), in place.
    pub(super) fn insitu() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0007);
        let mut n_cases = 0;
        for (name, p) in params() {
            if !p.supported() {
                continue;
            }
            for n_vars in [1usize, 5, 10] {
                let Some((wide, mag, sgn)) = honest_shape(&p, n_vars, &mut r) else { continue };
                let off = prove_once(&p, n_vars, &wide, &mag, &sgn, false);
                let w0 = counts("sub.1to1.a2c.wvals").device;
                let m0 = counts("sub.1to1.a2c.mult").device;
                let on = prove_once(&p, n_vars, &wide, &mag, &sgn, true);
                assert_eq!(on, off, "{name} n_vars={n_vars}: A2c on differs from the pin body");
                if off.is_some() {
                    assert!(counts("sub.1to1.a2c.wvals").device > w0, "{name}: H24 did not fire");
                    assert!(counts("sub.1to1.a2c.mult").device > m0, "{name}: H7 did not fire");
                    n_cases += 1;
                }
            }
        }
        assert!(n_cases >= 15, "too few in-situ proofs: {n_cases}");
        n_cases
    }

    pub(super) fn fallback() -> usize {
        let _ms = crate::gpu1to1::mirror::scope("gk.fallback");
        let mut r = Rng(0x0BAD_5EED_1234_0008);
        let p = crate::committed_cast_lean::site_params(20);
        let cols = honest_cols(&p, 64, &mut r).expect("honest columns");
        let (sl, widths) = active_slots(&p);
        let (lambda, mu) = (b(r.field()), b(r.field()));
        let table: Vec<E> = merged_table_active(&p, lambda, mu, &sl, &widths).into_iter().map(|x| E::new(x, B::from(0u64))).collect();
        let w: Vec<E> = pin_lookup_wvals(&cols, lambda, mu, &sl, &widths, 64).into_iter().map(|x| E::new(x, B::from(0u64))).collect();
        let mut n_cases = 0;
        for at in ["wvals.launch", "wvals.download"] {
            let f0 = counts("sub.1to1.a2c.wvals").launch_failed;
            fault::set(Some(at));
            let h = a2c::hook_wvals(&cols, lambda, mu, &sl, &widths, 64);
            fault::set(None);
            assert!(h.is_none(), "{at}: forced fault did not fall back");
            assert_eq!(counts("sub.1to1.a2c.wvals").launch_failed, f0 + 1, "{at}: no launch_failed");
            n_cases += 1;
        }
        for at in ["wvals.launch", "wvalsx.lift", "wvalsx.download"] {
            let f0 = counts("sub.1to1.a2c.wvals").launch_failed;
            let tb: Vec<B> = (0..5u64).map(b).collect();
            fault::set(Some(at));
            let h = a2c::hook_wvals_ext(&cols, lambda, mu, &sl, &widths, 64, &tb);
            fault::set(None);
            assert!(h.is_none(), "H24b {at}: forced fault did not fall back");
            assert_eq!(counts("sub.1to1.a2c.wvals").launch_failed, f0 + 1, "H24b {at}: no launch_failed");
            n_cases += 1;
        }
        for at in ["mult.launch", "mult.download"] {
            let f0 = counts("sub.1to1.a2c.mult").launch_failed;
            fault::set(Some(at));
            let h = a2c::hook_multiplicities_ext(&w, &table);
            fault::set(None);
            assert!(h.is_none(), "{at}: forced fault did not fall back");
            assert_eq!(counts("sub.1to1.a2c.mult").launch_failed, f0 + 1, "{at}: no launch_failed");
            n_cases += 1;
        }
        // In place: a forced fault at each step gives the pin's proof.
        let (wide, mag, sgn) = honest_shape(&p, 6, &mut r).expect("shape");
        let off = prove_once(&p, 6, &wide, &mag, &sgn, false);
        assert!(off.is_some());
        for at in ["wvals.launch", "wvals.download", "mult.launch", "mult.download"] {
            fault::set(Some(at));
            let on = prove_once(&p, 6, &wide, &mag, &sgn, true);
            fault::set(None);
            assert_eq!(on, off, "{at}: fallback proof differs");
            n_cases += 1;
        }
        // H24b runs in the tree arm: its fault falls back to H24 (on the device).
        for at in ["wvalsx.lift", "wvalsx.download"] {
            let k0 = counts("sub.1to1.a2c.wvals");
            fault::set(Some(at));
            let on = prove_once(&p, 6, &wide, &mag, &sgn, true);
            fault::set(None);
            let k1 = counts("sub.1to1.a2c.wvals");
            assert_eq!(on, off, "{at}: fallback proof differs");
            assert_eq!(k1.launch_failed, k0.launch_failed + 1, "{at}: H24b did not run in the tree arm");
            assert_eq!(k1.device, k0.device + 1, "{at}: H24 did not take over on the device");
            n_cases += 1;
        }
        // H37b: a K5 fault commits on the host with the drawn pad, no second draw.
        for hide in [false, true] {
            let _ms = crate::gpu1to1::mirror::scope("gk.anchor_fb");
            let pcs = pcs_for(hide);
            let nv = 9 + zkml_reduction::committed_cast_logup::helper_pad_vars(9, pcs.queries, hide);
            let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
            let col: Vec<B> = (0..1usize << nv).map(|_| b(r.field())).collect();
            let os = || crate::gpu1to1::trace::draw_counts()[0].1;
            let d0 = os();
            let (_, pin) = crate::hash_pcs::MultilinearPcs::<B>::commit_owned_with_pad(&pcs, col.clone(), nv, Some(pad));
            let d_pin = os() - d0;
            let f0 = counts("sub.1to1.a2c.anchor").launch_failed;
            let mut m = col.clone();
            let d1 = os();
            fault::set(Some("anchor.commit"));
            let h = a2c::hook_anchor_commit(&pcs, &mut m, nv, pad);
            fault::set(None);
            let d_twin = os() - d1;
            let (st, cm) = h.unwrap_or_else(|| panic!("anchor hide={hide}: no state after the draw"));
            assert_eq!(counts("sub.1to1.a2c.anchor").launch_failed, f0 + 1, "anchor hide={hide}: no launch_failed");
            assert_eq!(d_twin, d_pin, "anchor hide={hide}: the fallback drew again");
            assert_eq!(cm.hide, pin.hide, "anchor hide={hide}: hide flag");
            if !hide {
                assert_eq!(cm.root, pin.root, "anchor: fallback root");
            }
            anchor_open_verifies(&format!("anchor fallback hide={hide}"), &pcs, &st, &cm, nv, 990);
            n_cases += 1;
        }
        // logup: a fault before the commit is the outer None, digest unchanged
        let lt = lrows(&mut r, 64, true);
        let lw = ldraw(&mut r, &lt, 6);
        for at in ["mult.launch", "logup.ones"] {
            let f0 = counts("sub.1to1.a2c.logup").launch_failed;
            let mut tt = ltr(900);
            fault::set(Some(at));
            let h = a2c::hook_logup_ext(&lw, &lt, &PCS, &mut tt, false);
            fault::set(None);
            assert!(h.is_none(), "{at}: no outer None");
            assert_eq!(tt.digest(), ltr(900).digest(), "{at}: the transcript moved");
            assert_eq!(counts("sub.1to1.a2c.logup").launch_failed, f0 + 1, "{at}: no launch_failed");
            n_cases += 1;
        }
        // after the commit: the host step from host data, the pin's bytes
        let (off, d_off) = logup_run(901, &lw, &lt, false, false);
        let (off, _) = off.expect("pin proves");
        for at in ["logup.gh", "logup.gh.download", "logup.limb", "logup.limb.download", "logup.commit", "logup.sc_a", "logup.sc_b"] {
            let f0 = counts("sub.1to1.a2c.logup").launch_failed;
            fault::set(Some(at));
            let (on, d_on) = logup_run(901, &lw, &lt, false, true);
            fault::set(None);
            let (on, pt) = on.unwrap_or_else(|| panic!("{at}: the twin refused"));
            same_logup(at, &off, &on, false);
            assert_eq!(d_on, d_off, "{at}: digest after");
            verifies(at, 901, &lw, &lt, false, &on, &pt);
            assert_eq!(counts("sub.1to1.a2c.logup").launch_failed, f0 + 1, "{at}: no launch_failed");
            n_cases += 1;
        }
        // A fault after the pad draw commits with that pad, no second draw
        let os = || crate::gpu1to1::trace::draw_counts()[0].1;
        let d0 = os();
        let (pin_h, _) = logup_run(902, &lw, &lt, true, false);
        let d_pin = os() - d0;
        let d1 = os();
        fault::set(Some("logup.commit"));
        let (twin_h, _) = logup_run(902, &lw, &lt, true, true);
        fault::set(None);
        let d_twin = os() - d1;
        assert!(pin_h.is_some() && d_pin > 0, "hide: no OS draws in the pin run");
        assert_eq!(d_twin, d_pin, "hide: the fallback drew again");
        let (ti, tp) = twin_h.unwrap();
        verifies("hide fallback", 902, &lw, &lt, true, &ti, &tp);
        eprintln!("[A2C-GK-DEV] logup draws pin={d_pin} twin_fallback={d_twin}");
        n_cases += 1;
        n_cases
    }

    /// Each logup kernel == the model, element by element.
    pub(super) fn logup_kernels() -> usize {
        use crate::gpu1to1::k2::{Class, DevBuf};
        use crate::gpu1to1::model::a2c::{batch_inverse_model, split_extend_model};
        use crate::gpu1to1::model::a6::esub;
        let mut r = Rng(0x0BAD_5EED_1234_0019);
        let mut n_cases = 0;
        for (n_vars, e) in [(0usize, 0usize), (1, 0), (1, 3), (2, 1), (5, 0), (5, 4), (12, 0), (12, 2), (20, 0)] {
            let n = 1usize << n_vars;
            let w: Vec<E> = (0..n)
                .map(|i| match i % 5 {
                    0 => ext(0, 0),
                    1 => ext(P - 1, P - 1),
                    2 => ext(r.field(), 0),
                    _ => rand_ext(&mut r, true),
                })
                .collect();
            let alpha = rand_ext(&mut r, true);
            let g_m: Vec<Ext> = w.iter().map(|&x| esub(ce(alpha), ce(x))).collect();
            let h_m = batch_inverse_model(&g_m).expect("model: zero in g");
            let wv = DevBuf::<E>::upload(&w, Class::Work).unwrap().view();
            let (mut g_d, mut h_d) = (DevBuf::<E>::alloc(n, Class::Work).unwrap(), DevBuf::<E>::alloc(n, Class::Work).unwrap());
            let tag = format!("n_vars={n_vars} e={e}");
            a2c::logup_gh_into(&wv, alpha, &mut g_d, &mut h_d).unwrap_or_else(|x| panic!("{tag}: gh {x:?}"));
            assert_eq!(g_d.download().unwrap().into_iter().map(ce).collect::<Vec<_>>(), g_m, "{tag}: g");
            assert_eq!(h_d.download().unwrap().into_iter().map(ce).collect::<Vec<_>>(), h_m, "{tag}: h");
            let hv = h_d.view();
            let (m0, m1) = split_extend_model(&h_m, n_vars + e);
            for (limb, want) in [(0usize, m0), (1, m1)] {
                let mut o = DevBuf::<B>::alloc(1usize << (n_vars + e), Class::Work).unwrap();
                a2c::logup_limb_into(&hv, n, limb, &mut o).unwrap();
                assert_eq!(o.download().unwrap().into_iter().map(c).collect::<Vec<_>>(), want, "{tag}: h{limb}");
            }
            let ones = a2c::logup_ones_dev(n).unwrap().download().unwrap();
            assert!(ones.iter().all(|&x| ce(x) == [1, 0]), "{tag}: ones");
            // A zero in g at the first and at the last index: Shape, not a panic.
            for at in [0, n - 1] {
                let mut wz = w.clone();
                wz[at] = alpha;
                let v = DevBuf::<E>::upload(&wz, Class::Work).unwrap().view();
                let (mut gz, mut hz) = (DevBuf::<E>::alloc(n, Class::Work).unwrap(), DevBuf::<E>::alloc(n, Class::Work).unwrap());
                match a2c::logup_gh_into(&v, alpha, &mut gz, &mut hz) {
                    Err(crate::gpu1to1::core::DevErr::Shape(_)) => {}
                    other => panic!("{tag}: zero at {at} gave {other:?}"),
                }
            }
            n_cases += 1;
        }
        let _ = crate::gpu1to1::a2c_ffi::clear_error();
        n_cases
    }

    const PCS: crate::hash_pcs::LigeroPcs = crate::hash_pcs::LigeroPcs { queries: 40 };
    /// `hide` needs the shipped `T`: below it `pad_len` is 0 and nothing hides.
    fn pcs_for(hide: bool) -> crate::hash_pcs::LigeroPcs {
        if hide { crate::hash_pcs::LigeroPcs::shipped() } else { PCS }
    }
    type LogupOut = Option<(LogupInstVirtual, Vec<E>)>;

    fn ltr(seed: u64) -> Transcript {
        let mut t = Transcript::new(b"a2c-logup-dev");
        t.absorb_u64s(&[seed]);
        t
    }

    /// `prove_logup_virtual_ext_hiding` with A2c `on` (the twin) or off (the
    /// pin body), from `ltr(seed)`; the digest after.
    fn logup_run(seed: u64, w: &[E], table: &[E], hide: bool, on: bool) -> (LogupOut, [u8; 32]) {
        logup_run_with(&|| ltr(seed), &pcs_for(hide), w, table, hide, on)
    }

    fn logup_run_with(
        mk: &dyn Fn() -> Transcript,
        pcs: &crate::hash_pcs::LigeroPcs,
        w: &[E],
        table: &[E],
        hide: bool,
        on: bool,
    ) -> (LogupOut, [u8; 32]) {
        let mut out = None;
        flags::with(Wp::A2c, on, || {
            let mut t = mk();
            let r = crate::committed_cast::prove_logup_virtual_ext_hiding(w, table, pcs, &mut t, hide);
            out = Some((r, t.digest()));
        });
        out.unwrap()
    }

    fn mle(w: &[E], pt: &[E]) -> E {
        let eq = crate::gpu1to1::model::a6::eq_model(&pt.iter().map(|&x| ce(x)).collect::<Vec<_>>());
        w.iter().zip(&eq).fold(ext(0, 0), |s, (&x, &q)| s + x * ext(q[0], q[1]))
    }

    /// The pin verifier accepts the instance and ties it to `w` at `pt_b`.
    fn verifies(tag: &str, seed: u64, w: &[E], table: &[E], hide: bool, inst: &LogupInstVirtual, pt_b: &[E]) {
        verifies_with(tag, &|| ltr(seed), &pcs_for(hide), w, table, hide, inst, pt_b)
    }

    #[allow(clippy::too_many_arguments)]
    fn verifies_with(
        tag: &str,
        mk: &dyn Fn() -> Transcript,
        pcs: &crate::hash_pcs::LigeroPcs,
        w: &[E],
        table: &[E],
        hide: bool,
        inst: &LogupInstVirtual,
        pt_b: &[E],
    ) {
        let n = w.len().trailing_zeros() as usize;
        let v = zkml_reduction::committed_cast_logup::verify_logup_virtual_ext_hiding(table, n, pcs, &mut mk(), inst, hide);
        let (pt, wv) = v.unwrap_or_else(|| panic!("{tag}: the pin verifier refused the twin's instance"));
        assert_eq!(pt, pt_b, "{tag}: verifier point");
        assert_eq!(wv, mle(w, &pt), "{tag}: w(pt_b)");
    }

    fn same_logup(tag: &str, a: &LogupInstVirtual, b: &LogupInstVirtual, hide: bool) {
        assert_eq!(a.multiplicities, b.multiplicities, "{tag}: m");
        assert_eq!((a.h0_comm.hide, a.h1_comm.hide), (b.h0_comm.hide, b.h1_comm.hide), "{tag}: hide");
        assert_eq!(a.sc_a.round_polys.len(), b.sc_a.round_polys.len(), "{tag}: sc_a rounds");
        assert_eq!(a.sc_b.round_polys.len(), b.sc_b.round_polys.len(), "{tag}: sc_b rounds");
        if hide {
            // fresh pads: roots and everything after them differ; both verify
            return;
        }
        assert_eq!((a.h0_comm.root, a.h1_comm.root), (b.h0_comm.root, b.h1_comm.root), "{tag}: roots");
        assert_eq!(a.sc_a.round_polys, b.sc_a.round_polys, "{tag}: sc_a");
        assert_eq!(a.sc_b.round_polys, b.sc_b.round_polys, "{tag}: sc_b");
        assert_eq!([a.h0_a, a.h1_a, a.h0_b, a.h1_b], [b.h0_a, b.h1_a, b.h0_b, b.h1_b], "{tag}: opened values");
        let pa = [&a.h0_a_proof, &a.h1_a_proof, &a.h0_b_proof, &a.h1_b_proof];
        let pb = [&b.h0_a_proof, &b.h1_a_proof, &b.h0_b_proof, &b.h1_b_proof];
        for (k, (x, y)) in pa.iter().zip(pb).enumerate() {
            let masked = x.mask_parts().0.is_some();
            assert_eq!(masked, y.mask_parts().0.is_some(), "{tag}: proof {k} mask presence");
            assert!(hide || !masked, "{tag}: proof {k} masked with hide off");
            if !masked {
                assert_eq!((x.v(), x.cols()), (y.v(), y.cols()), "{tag}: proof {k}");
            }
        }
    }

    /// Twin == pin body. `hide` true needs the seeded scope for equal roots.
    /// Returns false for a refusal (`None` on both, digest unchanged).
    fn logup2(tag: &str, seed: u64, w: &[E], table: &[E], hide: bool) -> bool {
        logup2_with(tag, &|| ltr(seed), &pcs_for(hide), w, table, hide)
    }

    fn logup2_with(
        tag: &str,
        mk: &dyn Fn() -> Transcript,
        pcs: &crate::hash_pcs::LigeroPcs,
        w: &[E],
        table: &[E],
        hide: bool,
    ) -> bool {
        let d_fresh = mk().digest();
        let k0 = counts("sub.1to1.a2c.logup");
        let (off, d_off) = logup_run_with(mk, pcs, w, table, hide, false);
        let (on, d_on) = logup_run_with(mk, pcs, w, table, hide, true);
        let k1 = counts("sub.1to1.a2c.logup");
        assert_eq!(k1.launch_failed, k0.launch_failed, "{tag}: the twin fell back");
        assert_eq!(off.is_some(), on.is_some(), "{tag}: refusal differs");
        let (Some((a, pa)), Some((b, pb))) = (off, on) else {
            assert_eq!((d_off, d_on), (d_fresh, d_fresh), "{tag}: a refusal moved the transcript");
            return false;
        };
        assert!(k1.device > k0.device, "{tag}: the twin did not run on the device");
        same_logup(tag, &a, &b, hide);
        if !hide {
            assert_eq!(pa, pb, "{tag}: pt_b");
            assert_eq!(d_off, d_on, "{tag}: digest after");
        }
        verifies_with(tag, mk, pcs, w, table, hide, &a, &pa);
        verifies_with(tag, mk, pcs, w, table, hide, &b, &pb);
        true
    }

    /// The `edges::a2c` set: device == model == pin on every class.
    pub(super) fn l15_edges() -> usize {
        l15_run("edges", crate::gpu1to1::edges::a2c::cases(), true)
    }

    /// The box-only sizes (`big_cases`, over 2^20 elements).
    pub(super) fn l15_big() -> usize {
        l15_run("big", crate::gpu1to1::edges::a2c::big_cases(), false)
    }

    fn l15_run(set: &str, all: Vec<crate::gpu1to1::edges::a2c::Case>, every_class: bool) -> usize {
        use crate::gpu1to1::edges::a2c::{self as ed, Kind};
        use crate::gpu1to1::model::a2c::{batch_inverse_model, rhs_sum_model};
        use crate::hash_pcs::LigeroPcs;
        let mut n_by: std::collections::BTreeMap<&str, usize> = Default::default();
        for case in all {
            let _ms = crate::gpu1to1::mirror::scope("gk.l15");
            let tag = case.name.as_str();
            match &case.kind {
                Kind::Wvals(c) => ed::with_mutf(c.mutf, || {
                    let (sl, widths) = c.slots();
                    let cols = c.cols();
                    let want: Vec<u64> = c.wvals_formula().into_iter().map(crate::gpu1to1::model::a2c::testkit::c).collect();
                    let tr: Vec<u64> =
                        pin_lookup_wvals(&cols, c.lambda_b(), c.mu_b(), &sl, &widths, c.n).into_iter().map(crate::gpu1to1::model::a2c::testkit::c).collect();
                    assert_eq!(tr, want, "{tag}: transcription vs L15 formula");
                    wvals3(tag, &cols, c.lambda_b(), c.mu_b(), &sl, &widths, c.n);
                }),
                Kind::Mult(c) => {
                    let (w, t) = c.build();
                    assert_eq!(multiplicities_ext(&w, &t), c.pin(), "{tag}: pin");
                    mult3(tag, &w, &t);
                }
                Kind::Logup(c) => {
                    let pcs = LigeroPcs::shipped();
                    let (w, t) = (c.w(), c.table());
                    let proves = logup2_with(tag, &|| c.prior_transcript(), &pcs, &w, &t, c.hide);
                    assert_eq!(proves, !c.pin_refuses_early(), "{tag}: outcome class");
                    let (pin, d_pin) = c.run_pin();
                    let (off, d_off) = logup_run_with(&|| c.prior_transcript(), &pcs, &w, &t, c.hide, false);
                    assert_eq!(pin.is_some(), off.is_some(), "{tag}: L15 pin run");
                    if !c.hide {
                        assert_eq!(d_pin, d_off, "{tag}: L15 pin digest");
                    }
                }
                Kind::Helper(c) => {
                    let pcs = c.pcs();
                    let (nv, pad) = (c.nv(), c.pad());
                    let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
                    let (m_cols, m_rows) = (1usize << lc, 1usize << (nv - lc));
                    let n_enc = 2 * m_cols;
                    for which in [0u64, 1] {
                        let _ms = crate::gpu1to1::mirror::scope("gk.helper");
                        let msg = c.msg(which);
                        let (pv, reg) = crate::hash_pcs::draw_pad::<B>(m_rows, pad, &msg);
                        assert_eq!(pv.is_empty(), !c.hide || pad == 0, "{tag}: pad presence");
                        let (_, pin) = crate::hash_pcs::commit_owned_given_pad(&pcs, msg.clone(), nv, pv.clone(), pad, reg);
                        let parts = crate::gpu1to1::k5::commit(&msg, &pv, pad, m_rows, m_cols, n_enc, false)
                            .unwrap_or_else(|x| panic!("{tag}: k5 commit {x:?}"));
                        let (_, dev) = crate::hash_pcs::state_from_parts(msg, pv, pad, reg, parts, m_rows, m_cols, n_enc);
                        assert_eq!((dev.root, dev.hide), (pin.root, pin.hide), "{tag}: h{which} commitment");
                    }
                }
                Kind::Rhs(c) => {
                    let (a, t, m) = c.parts();
                    let tc: Vec<Ext> = t.iter().map(|&x| ce(x)).collect();
                    assert_eq!(rhs_sum_model(ce(a), &tc, &m), c.pin().map(ce), "{tag}: model");
                }
                Kind::BatchInv(c) => {
                    use crate::gpu1to1::k2::{Class, DevBuf};
                    let g = c.g();
                    let pin = c.pin();
                    let gm: Vec<Ext> = g.iter().map(|&x| ce(x)).collect();
                    assert_eq!(batch_inverse_model(&gm), pin.as_ref().map(|v| v.iter().map(|&x| ce(x)).collect()), "{tag}: model");
                    let alpha = ext(7, 3);
                    let w: Vec<E> = g.iter().map(|&x| alpha - x).collect();
                    let wv = DevBuf::<E>::upload(&w, Class::Work).unwrap().view();
                    let n = w.len();
                    let (mut gd, mut hd) = (DevBuf::<E>::alloc(n, Class::Work).unwrap(), DevBuf::<E>::alloc(n, Class::Work).unwrap());
                    match (a2c::logup_gh_into(&wv, alpha, &mut gd, &mut hd), pin) {
                        (Ok(()), Some(h)) => {
                            assert_eq!(gd.download().unwrap(), g, "{tag}: device g");
                            assert_eq!(hd.download().unwrap(), h, "{tag}: device h");
                        }
                        (Err(crate::gpu1to1::core::DevErr::Shape(_)), None) => {}
                        (d, p) => panic!("{tag}: device {d:?} pin {:?}", p.is_some()),
                    }
                }
            }
            *n_by.entry(case.class).or_default() += 1;
        }
        let _ = crate::gpu1to1::a2c_ffi::clear_error();
        eprintln!("[A2C-GK-DEV] l15 {set} by class {n_by:?}");
        for k in ["wvals", "mult", "logup", "helper", "rhs", "inv"] {
            assert!(!every_class || n_by.get(k).copied().unwrap_or(0) > 0, "l15: no {k} case");
        }
        n_by.values().sum()
    }

    fn lrows(r: &mut Rng, k: usize, wide: bool) -> Vec<E> {
        (0..k).map(|_| rand_ext(r, wide)).collect()
    }
    fn ldraw(r: &mut Rng, t: &[E], n: usize) -> Vec<E> {
        (0..1usize << n).map(|_| t[(r.next() as usize) % t.len()]).collect()
    }
    fn alpha_for(seed: u64, w: &[E], table: &[E]) -> E {
        let mut t = ltr(seed);
        let m = multiplicities_ext(w, table).unwrap();
        zkml_reduction::committed_cast_logup::absorb_logup_public_ext(&mut t, table, &m);
        crate::goldilocks::challenge_goldilocks2(&mut t)
    }

    /// The hook against the pin body on the logup edges.
    pub(super) fn logup_hook() -> usize {
        let mut r = Rng(0x0BAD_5EED_1234_0020);
        let mut n_cases = 0;
        let mut ok = |tag: &str, seed: u64, w: &[E], t: &[E], hide: bool, proves: bool| {
            assert_eq!(logup2(tag, seed, w, t, hide), proves, "{tag}: outcome");
            n_cases += 1;
        };
        for (k, n) in [1usize, 2, 5, 12].into_iter().enumerate() {
            let s = 10 * k as u64;
            let one = vec![rand_ext(&mut r, true)];
            ok(&format!("1 row n={n}"), s + 1, &vec![one[0]; 1 << n], &one, false, true);
            let t = lrows(&mut r, 255, true);
            ok(&format!("255 rows n={n}"), s + 2, &ldraw(&mut r, &t, n), &t, false, true);
            let tb = lrows(&mut r, 255, false);
            ok(&format!("255 base rows n={n}"), s + 3, &ldraw(&mut r, &tb, n), &tb, false, true);
        }
        for n in [8usize, 12] {
            let t = lrows(&mut r, 255, true);
            let w: Vec<E> = (0..1usize << n).map(|i| t[i % 255]).collect();
            ok(&format!("every row n={n}"), 100 + n as u64, &w, &t, false, true);
            ok(&format!("all equal n={n}"), 120 + n as u64, &vec![t[254]; 1 << n], &t, false, true);
        }
        let mut t = lrows(&mut r, 32, true);
        t[20] = t[3];
        t[31] = t[3];
        ok("dup rows", 200, &ldraw(&mut r, &t, 6), &t, false, true);
        let tz = vec![ext(0, 0), ext(P - 1, 0), ext(0, P - 1), ext(P - 1, P - 1), ext(1, 0)];
        ok("0 and p-1", 201, &ldraw(&mut r, &tz, 5), &tz, false, true);
        // refusals before the commit: Some(None), digest unchanged
        let t16 = lrows(&mut r, 16, true);
        let mut w0 = ldraw(&mut r, &t16, 5);
        w0[0] = ext(P - 2, 5);
        ok("off-table first", 300, &w0, &t16, false, false);
        let mut wl = ldraw(&mut r, &t16, 5);
        wl[31] = ext(3, P - 3);
        ok("off-table last", 301, &wl, &t16, false, false);
        let w6: Vec<E> = t16[..6].to_vec();
        ok("non-pow2 w", 302, &w6, &t16, false, false);
        // alpha equal to a row with m = 0
        let w = ldraw(&mut r, &t16[..8], 5);
        let mut ta = t16.clone();
        ta[12] = alpha_for(303, &w, &t16);
        ok("alpha = zero-m row", 303, &w, &ta, false, true);
        // a zero in g: the pin panics, so does the twin (no new panic class)
        let mut w = ldraw(&mut r, &t16[..8], 5);
        w[7] = t16[10];
        w[19] = t16[10];
        let a = alpha_for(304, &w, &t16);
        let mut tg = t16.clone();
        tg[10] = a;
        w[7] = a;
        w[19] = a;
        for on in [false, true] {
            flags::with(Wp::A2c, on, || {
                let res = std::panic::catch_unwind(|| {
                    crate::committed_cast::prove_logup_virtual_ext_hiding(&w, &tg, &PCS, &mut ltr(304), false).is_some()
                });
                assert!(res.is_err(), "zero in g, A2c {on}: no panic");
            });
        }
        let _ = crate::gpu1to1::a2c_ffi::clear_error();
        n_cases += 1;
        // hide true: fresh pads, so both sides only verify and agree on shape
        let mut e_pos = 0;
        for n in [1usize, 2, 5, 12] {
            let t = lrows(&mut r, 255, true);
            let w = ldraw(&mut r, &t, n);
            if zkml_reduction::committed_cast_logup::helper_pad_vars(n, crate::hash_pcs::LigeroPcs::shipped().queries, true) > 0 {
                e_pos += 1;
            }
            assert!(logup2(&format!("hide n={n}"), 400 + n as u64, &w, &t, true));
            n_cases += 1;
        }
        assert!(e_pos >= 1, "no hide case with e > 0");
        n_cases
    }

    pub(super) fn census() -> usize {
        let _ms = crate::gpu1to1::mirror::scope("gk.census");
        let mut r = Rng(0x0BAD_5EED_1234_0009);
        let p = crate::committed_cast_lean::site_params(10);
        let cols = honest_cols(&p, 128, &mut r).expect("honest columns");
        let (sl, widths) = active_slots(&p);
        let (lambda, mu) = (b(r.field()), b(r.field()));
        let w0 = counts("sub.1to1.a2c.wvals");
        let wv = a2c::hook_wvals(&cols, lambda, mu, &sl, &widths, 128).expect("wvals on the device");
        let w1 = counts("sub.1to1.a2c.wvals");
        assert_eq!(w1.device, w0.device + 1, "wvals device count");
        assert_eq!(w1.launch_failed, w0.launch_failed, "wvals fell back");
        let table: Vec<E> = merged_table_active(&p, lambda, mu, &sl, &widths).into_iter().map(|x| E::new(x, B::from(0u64))).collect();
        let w: Vec<E> = wv.into_iter().map(|x| E::new(x, B::from(0u64))).collect();
        let m0 = counts("sub.1to1.a2c.mult");
        let m = a2c::hook_multiplicities_ext(&w, &table).expect("mult on the device");
        assert!(m.is_some());
        let m1 = counts("sub.1to1.a2c.mult");
        assert_eq!(m1.device, m0.device + 1, "mult device count");
        assert_eq!(m1.launch_failed, m0.launch_failed, "mult fell back");
        let lt = lrows(&mut r, 16, true);
        let lw = ldraw(&mut r, &lt, 7);
        let l0 = counts("sub.1to1.a2c.logup");
        let out = a2c::hook_logup_ext(&lw, &lt, &PCS, &mut ltr(950), false).expect("logup on the device");
        assert!(out.is_some());
        let l1 = counts("sub.1to1.a2c.logup");
        assert_eq!(l1.device, l0.device + 1, "logup device count");
        assert_eq!(l1.launch_failed, l0.launch_failed, "logup fell back");
        let a0 = counts("sub.1to1.a2c.anchor");
        let mut m: Vec<B> = (0..1usize << 8).map(|_| b(r.field())).collect();
        let st = a2c::hook_anchor_commit(&PCS, &mut m, 8, 0);
        assert!(st.is_some(), "anchor: no state");
        let a1 = counts("sub.1to1.a2c.anchor");
        assert_eq!(a1.device, a0.device + 1, "anchor device count");
        assert_eq!(a1.launch_failed, a0.launch_failed, "anchor fell back");
        4
    }

    /// `open_ext` of an anchor state at a point, and the pin verifier on it.
    fn anchor_open_verifies(
        tag: &str,
        pcs: &crate::hash_pcs::LigeroPcs,
        st: &crate::hash_pcs::LigeroProverState<B>,
        cm: &crate::hash_pcs::LigeroCommitment,
        nv: usize,
        seed: u64,
    ) {
        use crate::hash_pcs::MultilinearPcsProve;
        use zkml_reduction::hash_pcs::MultilinearPcsExt;
        let pt: Vec<E> = (0..nv).map(|i| ext(seed + i as u64, 5 + i as u64)).collect();
        let (v, pf) = pcs.open_ext(st, &pt, &mut ltr(seed));
        assert!(pcs.verify_ext(cm, &pt, v, &pf, nv, &mut ltr(seed)), "{tag}: the pin verifier refused the opening");
    }

    /// H37b against the pin: on one drawn pad the K5 state equals the host
    /// state (roots, then the opens); through the hook (own draw) the state
    /// verifies, with hide on and off, and a bad shape leaves `m` as it was.
    pub(super) fn anchor_commit() -> usize {
        use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve};
        let mut r = Rng(0x0BAD_5EED_1234_0030);
        let mut n_cases = 0;
        for hide in [false, true] {
            let pcs = pcs_for(hide);
            for n in [0usize, 1, 3, 6, 9, 12, 15] {
                let _ms = crate::gpu1to1::mirror::scope("gk.anchor");
                // the gate's own zero-extension (`prove_gate_logup`)
                let nv = n + zkml_reduction::committed_cast_logup::helper_pad_vars(n, pcs.queries, hide);
                let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
                let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
                let col: Vec<B> = (0..1usize << nv).map(|i| b(special(i, &mut r))).collect();
                let tag = format!("anchor n={n} nv={nv} hide={hide} pad={pad}");
                // one pad: the K5 state against `commit_owned_given_pad`
                let (pv, reg) = crate::hash_pcs::draw_pad::<B>(1usize << (nv - lc), pad, &col);
                let (pst, pin) = crate::hash_pcs::commit_owned_given_pad(&pcs, col.clone(), nv, pv.clone(), pad, reg);
                let k0 = counts("sub.1to1.a2c.anchor");
                let mut tp = crate::gpu1to1::core::TwinProbe::new("sub.1to1.a2c.anchor");
                let (dst, dev) = a2c::commit_given_pad_dev(&mut tp, &pcs, col.clone(), nv, pv, pad, reg);
                drop(tp);
                let k1 = counts("sub.1to1.a2c.anchor");
                assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: K5 run");
                assert_eq!((dev.root, dev.hide), (pin.root, pin.hide), "{tag}: commitment on one pad");
                if !hide {
                    let pt: Vec<E> = (0..nv).map(|i| ext(3 + i as u64, i as u64)).collect();
                    let (mut ta, mut tb) = (ltr(970), ltr(970));
                    let (va, pa) = pcs.open_ext(&pst, &pt, &mut ta);
                    let (vb, pb) = pcs.open_ext(&dst, &pt, &mut tb);
                    assert_eq!(va, vb, "{tag}: opened value");
                    assert_eq!((pa.v(), pa.cols()), (pb.v(), pb.cols()), "{tag}: open proof");
                    assert_eq!(ta.digest(), tb.digest(), "{tag}: open digest");
                }
                // the hook, own draw: hide off is the pin's bytes; hide on verifies
                let mut m = col.clone();
                let (hst, hc) = a2c::hook_anchor_commit(&pcs, &mut m, nv, pad).unwrap_or_else(|| panic!("{tag}: hook refused"));
                assert!(m.is_empty(), "{tag}: the hook kept m");
                let (_, pc) = MultilinearPcs::<B>::commit_owned_with_pad(&pcs, col.clone(), nv, Some(pad));
                assert_eq!(hc.hide, pc.hide, "{tag}: hook hide");
                if !hide || pad == 0 {
                    assert_eq!(hc.root, pc.root, "{tag}: hook root");
                }
                anchor_open_verifies(&tag, &pcs, &hst, &hc, nv, 980 + nv as u64);
                n_cases += 1;
            }
        }
        // a bad shape: None, `m` untouched (the pin asserts there)
        let mut m: Vec<B> = (0..5u64).map(b).collect();
        assert!(a2c::hook_anchor_commit(&PCS, &mut m, 3, 0).is_none(), "anchor: bad shape accepted");
        assert_eq!(m.len(), 5, "anchor: bad shape took m");
        n_cases + 1
    }

    /// The anchor opens: `open_ext` of a host-message state (`gpu_msg` None, as
    /// the pin CPU commit and H37b leave it) runs its row-combine through H11b
    /// with K5 on, and equals the pin open with K5 off.
    pub(super) fn anchor_open() -> usize {
        use crate::hash_pcs::MultilinearPcsProve;
        let mut r = Rng(0x0BAD_5EED_1234_0031);
        let mut n_cases = 0;
        // H11b declines below k5::OPEN_HOST_MIN; these small shapes must reach the twin
        #[cfg(feature = "gk_test")]
        crate::gpu1to1::k5::fault::no_cutoff(true);
        for nv in [2usize, 7, 11, 14] {
            let _ms = crate::gpu1to1::mirror::scope("gk.anchor_open");
            let mut m: Vec<B> = (0..1usize << nv).map(|i| b(special(i, &mut r))).collect();
            let (st, cm) = a2c::hook_anchor_commit(&PCS, &mut m, nv, 0).expect("anchor state");
            for k in 0..2u64 {
                let pt: Vec<E> = (0..nv).map(|i| if k == 0 { ext(r.field(), 0) } else { ext(r.field(), r.field()) } + ext(i as u64, 0)).collect();
                let run = |on: bool| {
                    let mut out = None;
                    flags::with(Wp::K5, on, || {
                        let mut t = ltr(960 + k);
                        let (v, pf) = PCS.open_ext(&st, &pt, &mut t);
                        out = Some((ce(v), format!("{:?}|{:?}", pf.v(), pf.cols()), t.digest()));
                    });
                    out.unwrap()
                };
                let h0 = counts("sub.1to1.k5.open_v_host");
                let on = run(true);
                let h1 = counts("sub.1to1.k5.open_v_host");
                // without gk_test (no no_cutoff) H11b declines these sizes, no record
                let ran = u64::from(cfg!(feature = "gk_test"));
                assert_eq!((h1.device, h1.launch_failed), (h0.device + ran, h0.launch_failed), "anchor open nv={nv}: H11b count");
                assert_eq!(on, run(false), "anchor open nv={nv} k={k}: K5 on differs from the pin open");
                use zkml_reduction::hash_pcs::MultilinearPcsExt;
                let (v, pf) = PCS.open_ext(&st, &pt, &mut ltr(960 + k));
                assert!(PCS.verify_ext(&cm, &pt, v, &pf, nv, &mut ltr(960 + k)), "anchor open nv={nv}: verify");
                n_cases += 1;
            }
        }
        #[cfg(feature = "gk_test")]
        crate::gpu1to1::k5::fault::no_cutoff(false);
        n_cases
    }
}

#[cfg(feature = "cuda_kernels")]
fn run_case(name: &str) -> usize {
    match name {
        "wvals.random" => run::wvals_random(),
        "wvals.honest" => run::wvals_honest(),
        "mult.edges" => run::mult_edges(),
        "mult.shapes" => run::mult_shapes(),
        "mult.count_limits" => run::mult_count_limits(),
        "mult.wide_exp_table" => run::mult_wide_exp_table(),
        "insitu.prove_lean_cast" => run::insitu(),
        "logup.kernels" => run::logup_kernels(),
        "logup.hook" => run::logup_hook(),
        "l15.edges" => run::l15_edges(),
        "l15.big" => run::l15_big(),
        "anchor.commit" => run::anchor_commit(),
        "anchor.open" => run::anchor_open(),
        other => panic!("a2c: unknown case {other}"),
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2c_gk_edges() {
    assert!(!CASES.is_empty(), "a2c: no G-K edge cases yet (day-0 stub)");
    assert!(crate::gpu_dispatch::kernels_in_binary(), "a2c: no device kernels in this binary");
    let mut total = 0;
    for &c in CASES {
        let n = run_case(c);
        eprintln!("[A2C-GK-DEV] case={c} sub_cases={n} pass");
        total += n;
    }
    eprintln!("[A2C-GK-DEV] edges total_sub_cases={total}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2c_gk_fallback() {
    assert!(!CASES.is_empty(), "a2c: no G-K fallback cases yet (day-0 stub)");
    let n = run::fallback();
    eprintln!("[A2C-GK-DEV] fallback sub_cases={n} pass");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a2c_census_fires() {
    assert!(!CASES.is_empty(), "a2c: no census case yet (day-0 stub)");
    let n = run::census();
    eprintln!("[A2C-GK-DEV] census sub_cases={n} pass");
}
