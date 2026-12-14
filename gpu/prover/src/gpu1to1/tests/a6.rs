#![cfg(test)]
//! A6: device tests, `cfg(all(test, feature = "cuda_kernels"))`.
//!
//! `test_census` pins the 3 `#[test]` functions: add cases to `CASES`, not
//! `#[test]` lines. An empty table fails. The per-test `cfg(feature)` line is
//! what `test_census` counts.
//!
//! Built: H32 (rope), H30 (matmul top and bt), H31' (rowscale, link None and
//! Some). Every hook is checked in place: A6 off (the pin body) == A6 on, and
//! against the host model. `host.operand` covers the host path of
//! `restrict_opnd` (an operand with no device copy).

/// The cases (`edges::a6` adds its own).
const CASES: &[&str] =
    &["rope.operands", "rope.insitu", "matmul.insitu", "matmul_bt.insitu", "norm.insitu", "norm.link", "l15.edges", "l15.big", "host.operand"];

#[cfg(feature = "cuda_kernels")]
mod run {
    use crate::gpu1to1::a6::{self, fault};
    use crate::gpu1to1::flags::{self, Wp};
    use crate::gpu1to1::model::a2c::testkit::Rng;
    use crate::gpu1to1::model::a2c::P;
    use crate::gpu1to1::model::a6::{matmul_bt_model, matmul_top_model, rope_w_model, rowscale_model, Ext};
    use crate::gpu_pipeline::GpuPipeline;
    use crate::resident::reduce;
    use crate::goldilocks::{Goldilocks as B, Ext as E};
    use crate::matmul::{EvalClaim, Matrix};
    use crate::transcript::Transcript;

    pub(super) fn counts(site: &str) -> crate::gpu_dispatch::Counts {
        crate::gpu_dispatch::snapshot().into_iter().find(|(k, _)| *k == site).map(|(_, c)| c).unwrap_or_default()
    }
    fn b(x: u64) -> B {
        crate::spec_gl::from_u64(x)
    }
    fn ce(x: E) -> Ext {
        [crate::spec_gl::to_u64(x.c0), crate::spec_gl::to_u64(x.c1)]
    }
    fn special(r: &mut Rng, i: usize) -> u64 {
        match i % 6 {
            0 => 0,
            1 => 1,
            2 => P - 1,
            3 => 1 << 32,
            _ => r.field(),
        }
    }

    pub(super) struct Case {
        pub x: Matrix<B>,
        pub c: Vec<B>,
        pub s: Vec<B>,
        pub y: EvalClaim<E>,
        pub raw: (Vec<u64>, Vec<u64>, Vec<u64>, Vec<Ext>),
    }

    pub(super) fn case(rv: usize, cv: usize, r: &mut Rng) -> Case {
        let n = 1usize << (rv + cv);
        let x: Vec<u64> = (0..n).map(|i| special(r, i)).collect();
        let c: Vec<u64> = (0..n).map(|i| special(r, i + 1)).collect();
        let s: Vec<u64> = (0..n).map(|i| special(r, i + 2)).collect();
        let point: Vec<Ext> = (0..rv + cv).map(|k| if k % 3 == 0 { [r.field(), 0] } else { [r.field(), r.field()] }).collect();
        let pe: Vec<E> = point.iter().map(|&v| E::new(b(v[0]), b(v[1]))).collect();
        let (xb, cb, sb) = (bs(&x), bs(&c), bs(&s));
        let xl: Vec<E> = xb.iter().map(|&v| crate::goldilocks::lift(v)).collect();
        let value = dot(&zkml_reduction::stark::attn::ext::gen_rope_weights(&pe, &cb, &sb), &xl);
        Case {
            x: Matrix { evals: xb, n_row_vars: rv, n_col_vars: cv },
            c: cb,
            s: sb,
            y: EvalClaim { point: pe, value },
            raw: (x, c, s, point),
        }
    }

    const SHAPES: [(usize, usize); 4] = [(0, 1), (3, 4), (7, 7), (0, 14)];

    /// device `w` and lifted `x` == model == pin (`gen_rope_weights`, `lift`).
    pub(super) fn operands() -> usize {
        let mut r = Rng(0xA6_0001);
        for (rv, cv) in SHAPES {
            let k = case(rv, cv, &mut r);
            let (x, c, s, point) = &k.raw;
            let pin: Vec<Ext> = zkml_reduction::stark::attn::ext::gen_rope_weights(&k.y.point, &k.c, &k.s)
                .into_iter()
                .map(ce)
                .collect();
            let model = rope_w_model(point, c, s);
            let dev: Vec<Ext> = a6::rope_w_dev(&k.y.point, &k.c, &k.s).and_then(|d| d.download()).expect("rope w").into_iter().map(ce).collect();
            assert_eq!(model, pin, "{rv}x{cv}: model w");
            assert_eq!(dev, pin, "{rv}x{cv}: device w");
            let lift: Vec<Ext> = a6::lift_dev(&k.x.evals).and_then(|d| d.download()).expect("lift").into_iter().map(ce).collect();
            assert_eq!(lift, x.iter().map(|&v| [v, 0]).collect::<Vec<_>>(), "{rv}x{cv}: device lift");
        }
        SHAPES.len()
    }

    pub(super) fn prove(k: &Case, on: bool) -> (Vec<String>, [u8; 32]) {
        let mut out = (Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut t = Transcript::new(b"a6-rope-insitu");
            let (xc, pf) = crate::stark::attn::ext::prove_gen_rope_chained_ext(&k.x, &k.c, &k.s, &k.y, &mut t);
            let mut v = vec![format!("{:?}|{:?}|{:?}", xc.point, xc.value, pf.x_final)];
            v.extend(pf.sumcheck.round_polys.iter().map(|p| format!("{p:?}")));
            out = (v, t.digest());
        });
        out
    }

    /// A6 off (the pin body) against A6 on, in place.
    pub(super) fn insitu() -> usize {
        let mut r = Rng(0xA6_0002);
        for (rv, cv) in SHAPES {
            let k = case(rv, cv, &mut r);
            assert_eq!(prove(&k, true), prove(&k, false), "{rv}x{cv}: A6 on differs from the pin body");
        }
        SHAPES.len()
    }

    fn rows(r: &mut Rng, n: usize, off: usize) -> Vec<u64> {
        (0..n).map(|i| special(r, i + off)).collect()
    }
    fn pt(r: &mut Rng, n: usize) -> Vec<Ext> {
        (0..n).map(|k| if k % 3 == 0 { [r.field(), 0] } else { [r.field(), r.field()] }).collect()
    }
    fn to_e(v: &[Ext]) -> Vec<E> {
        v.iter().map(|&x| E::new(b(x[0]), b(x[1]))).collect()
    }
    fn bs(v: &[u64]) -> Vec<B> {
        v.iter().map(|&x| b(x)).collect()
    }
    fn dot(f: &[E], g: &[E]) -> E {
        f.iter().zip(g).fold(E::from(0u64), |acc, (&x, &y)| acc + x * y)
    }
    /// The honest grad_in claim of `matmul_reduce_bt` at `[r_k || r_i]`.
    fn bt_claim(go: &[u64], w: &[u64], d: (usize, usize, usize), point: &[Ext]) -> EvalClaim<E> {
        let pe = to_e(point);
        let (r_k, r_i) = pe.split_at(d.2);
        let restrict = |m: &[u64], r: &[E], rows: usize| {
            crate::sumcheck_ext::restrict_base_by_ext(&bs(m), &crate::goldilocks::eq_weights(r), rows, 1 << d.1, true)
        };
        let value = dot(&restrict(go, r_i, 1 << d.0), &restrict(w, r_k, 1 << d.2));
        EvalClaim { point: pe, value }
    }
    /// The honest N claim of `rowscale_reduce_arm` at `[r_c || r_r]`.
    fn rs_claim(x: &[u64], scale: &[u64], d: (usize, usize), point: &[Ext]) -> EvalClaim<E> {
        let pe = to_e(point);
        let (r_c, r_r) = pe.split_at(d.1);
        let eq_r = crate::goldilocks::eq_weights(r_r);
        let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * crate::goldilocks::lift(b(s))).collect();
        let eq_c = crate::goldilocks::eq_weights(r_c);
        let xr = crate::sumcheck_ext::restrict_base_by_ext(&bs(x), &eq_c, 1 << d.0, 1 << d.1, false);
        let value = dot(&u, &xr);
        EvalClaim { point: pe, value }
    }
    fn sc_str(rps: &[[E; 3]]) -> Vec<[Ext; 3]> {
        rps.iter().map(|p| [ce(p[0]), ce(p[1]), ce(p[2])]).collect()
    }

    pub(super) const MM: [(usize, usize, usize); 9] =
        [(0, 0, 0), (1, 0, 1), (0, 1, 0), (1, 1, 1), (2, 3, 1), (3, 2, 4), (4, 4, 0), (0, 5, 3), (6, 7, 5)];

    /// `matmul_reduce_top` with A6 `on`: (value, claims, finals, rounds, digest).
    pub(super) fn mm_prove(a: &[u64], bm: &[u64], d: (usize, usize, usize), point: &[Ext], on: bool) -> (String, Vec<[Ext; 3]>, [u8; 32]) {
        let mut out = (String::new(), Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut p = GpuPipeline::new();
            let (ad, bd) = (p.upload_base(&bs(a)), p.upload_base(&bs(bm)));
            let mut t = Transcript::new(b"a6-mm-insitu");
            let (v, ac, bc, pf) = reduce::matmul_reduce_top(&mut p, &ad, &bd, d.0, d.1, d.2, &to_e(point), &mut t);
            out = (format!("{v:?}|{ac:?}|{bc:?}|{:?}|{:?}", pf.a_final, pf.b_final), sc_str(&pf.sumcheck.round_polys), t.digest());
        });
        out
    }

    pub(super) fn matmul_insitu() -> usize {
        let mut r = Rng(0xA6_0010);
        for d in MM {
            let (a, bm) = (rows(&mut r, 1 << (d.0 + d.1), 0), rows(&mut r, 1 << (d.1 + d.2), 3));
            let point = pt(&mut r, d.2 + d.0);
            let c0 = counts("sub.1to1.a6.matmul").device;
            let on = mm_prove(&a, &bm, d, &point, true);
            assert_eq!(counts("sub.1to1.a6.matmul").device, c0 + 1, "{d:?}: hook did not run on the device");
            assert_eq!(on, mm_prove(&a, &bm, d, &point, false), "{d:?}: A6 on differs from the pin body");
            let mut tm = Transcript::new(b"a6-mm-insitu");
            let (m, _, _) = matmul_top_model(&a, &bm, d.0, d.1, d.2, &point, &mut tm).expect("model");
            assert_eq!(on.1, m.round_polys, "{d:?}: rounds != model");
            assert_eq!(on.2, tm.digest(), "{d:?}: digest != model");
        }
        MM.len()
    }

    pub(super) fn bt_prove(go: &[u64], w: &[u64], d: (usize, usize, usize), point: &[Ext], on: bool) -> (String, Vec<[Ext; 3]>, [u8; 32]) {
        let mut out = (String::new(), Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut p = GpuPipeline::new();
            let (gd, wd) = (p.upload_base(&bs(go)), p.upload_base(&bs(w)));
            let mut t = Transcript::new(b"a6-bt-insitu");
            let claim = bt_claim(go, w, d, point);
            let (gc, wc, pf) = reduce::matmul_reduce_bt(&mut p, &gd, &wd, d.0, d.1, d.2, &claim, &mut t);
            out = (format!("{gc:?}|{wc:?}|{:?}|{:?}", pf.grad_out_final, pf.w_final), sc_str(&pf.sumcheck.round_polys), t.digest());
        });
        out
    }

    pub(super) fn bt_insitu() -> usize {
        let mut r = Rng(0xA6_0011);
        let shapes = [(0usize, 0usize, 0usize), (1, 0, 2), (0, 3, 0), (2, 2, 3), (3, 4, 1), (5, 6, 4)];
        for d in shapes {
            let (go, w) = (rows(&mut r, 1 << (d.0 + d.1), 0), rows(&mut r, 1 << (d.2 + d.1), 2));
            let point = pt(&mut r, d.2 + d.0);
            let on = bt_prove(&go, &w, d, &point, true);
            assert_eq!(on, bt_prove(&go, &w, d, &point, false), "bt {d:?}: A6 on differs from the pin body");
            let mut tm = Transcript::new(b"a6-bt-insitu");
            let (m, _, _) = matmul_bt_model(&go, &w, d.0, d.1, d.2, &point, &mut tm).expect("model");
            assert_eq!(on.1, m.round_polys, "bt {d:?}: rounds != model");
            assert_eq!(on.2, tm.digest(), "bt {d:?}: digest != model");
        }
        shapes.len()
    }

    pub(super) const RS: [(usize, usize); 6] = [(0, 0), (0, 6), (7, 0), (7, 6), (3, 2), (10, 4)];

    pub(super) fn rs_prove(x: &[u64], scale: &[u64], d: (usize, usize), point: &[Ext], on: bool) -> (String, Vec<[Ext; 3]>, [u8; 32]) {
        let mut out = (String::new(), Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut p = GpuPipeline::new();
            let xd = p.upload_base(&bs(x));
            let mut t = Transcript::new(b"a6-rs-insitu");
            let claim = rs_claim(x, scale, d, point);
            let (xc, pf) = reduce::rowscale_reduce_arm(&mut p, &xd, &bs(scale), None, d.0, d.1, &claim, &mut t);
            out = (format!("{xc:?}|{:?}|{:?}", pf.u_final, pf.x_final), sc_str(&pf.sumcheck.round_polys), t.digest());
        });
        out
    }

    pub(super) fn norm_insitu() -> usize {
        let mut r = Rng(0xA6_0012);
        for d in RS {
            let (x, scale) = (rows(&mut r, 1 << (d.0 + d.1), 0), rows(&mut r, 1 << d.0, 4));
            let point = pt(&mut r, d.0 + d.1);
            let c0 = counts("sub.1to1.a6.norm").device;
            let on = rs_prove(&x, &scale, d, &point, true);
            assert_eq!(counts("sub.1to1.a6.norm").device, c0 + 1, "{d:?}: norm hook did not run on the device");
            assert_eq!(on, rs_prove(&x, &scale, d, &point, false), "{d:?}: A6 on differs from the pin body");
            let mut tm = Transcript::new(b"a6-rs-insitu");
            zkml_reduction::resident::reduce::absorb_row_scales(&mut tm, &bs(&scale));
            let (m, _) = rowscale_model(&x, &scale, d.0, d.1, &point, &mut tm).expect("model");
            assert_eq!(on.1, m.round_polys, "{d:?}: rounds != model");
            assert_eq!(on.2, tm.digest(), "{d:?}: digest != model");
        }
        RS.len()
    }

    /// The committed arm (`link` Some): root absorb and the `push_u_final` claim.
    pub(super) fn norm_link() -> usize {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        use zkml_reduction::committed_rowscale as crs;
        let mut r = Rng(0xA6_0013);
        let shapes = [(6usize, 0usize), (6, 3), (7, 5)];
        for (rv, cv) in shapes {
            let x = rows(&mut r, 1 << (rv + cv), 0);
            let scale = rows(&mut r, 1 << rv, 4);
            let point = pt(&mut r, rv + cv);
            let nv = rv + crs::n_slot_vars(1);
            let col: Vec<B> = (0..1usize << nv).map(|i| B::from(2 * (i as u64 % 3072) + 1)).collect();
            let pcs = LigeroPcs::shipped();
            let (_st, c) = MultilinearPcs::<B>::commit(&pcs, &col, nv);
            let fracs = vec![0u32; crs::n_slots(1)];
            let run = |on: bool| {
                let sink: std::cell::RefCell<Vec<EvalClaim<E>>> = std::cell::RefCell::new(Vec::new());
                let mut out = String::new();
                flags::with(Wp::A6, on, || {
                    let link = crs::RowScaleRef {
                        c: &c, fracs: &fracs, n_row_vars: rv, n_slot_vars: crs::n_slot_vars(1), n_pad_vars: 0,
                        slot: crs::SLOT_FINAL, sink: &sink,
                    };
                    let mut p = GpuPipeline::new();
                    let xd = p.upload_base(&bs(&x));
                    let mut t = Transcript::new(b"a6-rsl-insitu");
                    let claim = rs_claim(&x, &scale, (rv, cv), &point);
                    let (xc, pf) = reduce::rowscale_reduce_arm(&mut p, &xd, &bs(&scale), Some(link), rv, cv, &claim, &mut t);
                    let rp = sc_str(&pf.sumcheck.round_polys);
                    out = format!("{xc:?}|{:?}|{:?}|{rp:?}|{:?}|{:?}", pf.u_final, pf.x_final, sink.borrow(), t.digest());
                });
                out
            };
            let c0 = counts("sub.1to1.a6.norm").device;
            let on = run(true);
            assert_eq!(counts("sub.1to1.a6.norm").device, c0 + 1, "link {rv}x{cv}: norm hook did not run on the device");
            assert_eq!(on, run(false), "link {rv}x{cv}: A6 on differs from the pin body");
        }
        shapes.len()
    }

    fn wr<R>(wp: Wp, on: bool, f: impl FnOnce() -> R) -> R {
        let mut o = None;
        flags::with(wp, on, || o = Some(f()));
        o.unwrap()
    }

    /// The `edges::a6` set: A6 on == the pin run (A6 off), the device ran,
    /// and the plain models agree where one exists.
    pub(super) fn l15_edges() -> usize {
        l15_run("edges", crate::gpu1to1::edges::a6::cases(), true)
    }

    /// The box-only sizes (`big_cases`, over 2^20 elements).
    pub(super) fn l15_big() -> usize {
        l15_run("big", crate::gpu1to1::edges::a6::big_cases(), false)
    }

    fn l15_run(set: &str, all: Vec<crate::gpu1to1::edges::a6::Case>, every_class: bool) -> usize {
        use crate::gpu1to1::edges::{a6 as ed, prior_transcript};
        let u = |v: &[B]| -> Vec<u64> { v.iter().map(|&x| crate::spec_gl::to_u64(x)).collect() };
        let pe = |v: &[E]| -> Vec<Ext> { v.iter().map(|&x| ce(x)).collect() };
        let mut n_by: std::collections::BTreeMap<&str, usize> = Default::default();
        for case in all {
            let tag = case.name.as_str();
            match &case.kind {
                ed::Kind::Matmul(c) => {
                    let site = "sub.1to1.a6.matmul";
                    let k0 = counts(site);
                    let on = wr(Wp::A6, true, || c.run_pin());
                    let k1 = counts(site);
                    let off = wr(Wp::A6, false, || c.run_pin());
                    assert_eq!(on, off, "{tag}: A6 on differs from the pin");
                    assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: device run");
                    if !c.bt {
                        assert_eq!(off.0, c.value(), "{tag}: pin value vs operands");
                    }
                    let mut tm = prior_transcript(c.seed, 3);
                    let d = (c.n_a_row, c.n_k, c.n_b_col);
                    let m = if c.bt {
                        matmul_bt_model(&u(&c.a()), &u(&c.b()), d.0, d.1, d.2, &pe(&c.point()), &mut tm)
                    } else {
                        matmul_top_model(&u(&c.a()), &u(&c.b()), d.0, d.1, d.2, &pe(&c.point()), &mut tm)
                    };
                    m.unwrap_or_else(|| panic!("{tag}: model refused"));
                    assert_eq!(tm.digest(), off.3, "{tag}: model digest");
                }
                ed::Kind::Rope(c) => {
                    let site = "sub.1to1.a6.rope";
                    let k0 = counts(site);
                    let on = wr(Wp::A6, true, || c.run_pin());
                    let k1 = counts(site);
                    let off = wr(Wp::A6, false, || c.run_pin());
                    assert_eq!(on, off, "{tag}: A6 on differs from the pin");
                    assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: device run");
                    let pin_w: Vec<Ext> =
                        pe(&zkml_reduction::stark::attn::ext::gen_rope_weights(&c.point(), &c.c_vec(), &c.s_vec()));
                    assert_eq!(rope_w_model(&pe(&c.point()), &u(&c.c_vec()), &u(&c.s_vec())), pin_w, "{tag}: model w");
                }
                ed::Kind::Rowscale(c) => {
                    let site = "sub.1to1.a6.norm";
                    let k0 = counts(site);
                    let on = wr(Wp::A6, true, || c.run_pin());
                    let k1 = counts(site);
                    let off = wr(Wp::A6, false, || c.run_pin());
                    assert_eq!(on, off, "{tag}: A6 on differs from the pin");
                    assert_eq!((k1.device, k1.launch_failed), (k0.device + 1, k0.launch_failed), "{tag}: device run");
                    assert_eq!(off.1, c.link.is_some() as usize, "{tag}: link claims");
                    if c.link.is_none() {
                        let mut tm = prior_transcript(c.seed, 3);
                        zkml_reduction::resident::reduce::absorb_row_scales(&mut tm, &c.scale());
                        rowscale_model(&u(&c.x()), &u(&c.scale()), c.n_row_vars, c.n_col_vars, &pe(&c.point()), &mut tm)
                            .unwrap_or_else(|| panic!("{tag}: model refused"));
                        assert_eq!(tm.digest(), off.2, "{tag}: model digest");
                    }
                }
            }
            *n_by.entry(case.class).or_default() += 1;
        }
        eprintln!("[A6-GK-DEV] l15 {set} by class {n_by:?}");
        for k in ["matmul", "rope", "rowscale"] {
            assert!(!every_class || n_by.get(k).copied().unwrap_or(0) > 0, "l15: no {k} case");
        }
        n_by.values().sum()
    }

    /// A host-backed resident (`Backing::Host`, so `from_resident` gives
    /// `None`): the pin's own `transpose_resident` of an uploaded transpose.
    fn host_backed(p: &mut GpuPipeline, m: &[u64], rows: usize, cols: usize) -> crate::gpu_pipeline::DeviceResident<B> {
        let mt: Vec<u64> = (0..rows * cols).map(|k| m[(k % rows) * cols + k / rows]).collect();
        let up = p.upload_base(&bs(&mt));
        let hb = p.transpose_resident(&up, cols, rows);
        assert!(crate::gpu1to1::mirror::from_resident(&hb).is_none(), "host_backed: has a device copy");
        assert_eq!(p.materialize(&hb), bs(m), "host_backed: values");
        hb
    }

    /// `matmul_reduce_top` on host-backed operands, A6 `on`.
    fn mm_prove_hb(a: &[u64], bm: &[u64], d: (usize, usize, usize), point: &[Ext], on: bool) -> (String, Vec<[Ext; 3]>, [u8; 32]) {
        let mut out = (String::new(), Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut p = GpuPipeline::new();
            let ad = host_backed(&mut p, a, 1 << d.0, 1 << d.1);
            let bd = host_backed(&mut p, bm, 1 << d.1, 1 << d.2);
            let mut t = Transcript::new(b"a6-mm-insitu");
            let (v, ac, bc, pf) = reduce::matmul_reduce_top(&mut p, &ad, &bd, d.0, d.1, d.2, &to_e(point), &mut t);
            out = (format!("{v:?}|{ac:?}|{bc:?}|{:?}|{:?}", pf.a_final, pf.b_final), sc_str(&pf.sumcheck.round_polys), t.digest());
        });
        out
    }

    /// `rowscale_reduce_arm` on a host-backed `x`, A6 `on`.
    fn rs_prove_hb(x: &[u64], scale: &[u64], d: (usize, usize), point: &[Ext], on: bool) -> (String, Vec<[Ext; 3]>, [u8; 32]) {
        let mut out = (String::new(), Vec::new(), [0u8; 32]);
        flags::with(Wp::A6, on, || {
            let mut p = GpuPipeline::new();
            let xd = host_backed(&mut p, x, 1 << d.0, 1 << d.1);
            let mut t = Transcript::new(b"a6-rs-insitu");
            let claim = rs_claim(x, scale, d, point);
            let (xc, pf) = reduce::rowscale_reduce_arm(&mut p, &xd, &bs(scale), None, d.0, d.1, &claim, &mut t);
            out = (format!("{xc:?}|{:?}|{:?}", pf.u_final, pf.x_final), sc_str(&pf.sumcheck.round_polys), t.digest());
        });
        out
    }

    /// The host operand path of `restrict_opnd`: equal to the device path and
    /// to the pin restrict on both axes; the hooks on host-backed operands run
    /// on the device and give the pin's proof; a fault there gives the pin body.
    pub(super) fn host_operand() -> usize {
        use zkml_reduction::resident::reduce::eq_weights_ext;
        let mut r = Rng(0xA6_0014);
        let mut n = 0;
        for (rv, cv) in [(0usize, 0usize), (0, 3), (2, 0), (3, 2), (5, 4), (1, 7)] {
            let (rows_n, cols_n) = (1usize << rv, 1usize << cv);
            let m = rows(&mut r, rows_n * cols_n, 1);
            for collapse in [true, false] {
                let rp = to_e(&pt(&mut r, if collapse { rv } else { cv }));
                let mut p = GpuPipeline::new();
                let hb = host_backed(&mut p, &m, rows_n, cols_n);
                let db = p.upload_base(&bs(&m));
                assert!(crate::gpu1to1::mirror::from_resident(&db).is_some(), "device-backed: no device copy");
                let ho = a6::restrict_opnd(&mut p, &hb, &rp, rows_n, cols_n, collapse, "matmul.restrict_a").expect("host path");
                let dop = a6::restrict_opnd(&mut p, &db, &rp, rows_n, cols_n, collapse, "matmul.restrict_a").expect("device path");
                let pin = { let o = p.restrict(&db, &eq_weights_ext(&rp), rows_n, cols_n, collapse); p.materialize_ext(&o) };
                assert!(ho.dev.is_none(), "{rv}x{cv} c={collapse}: host path made a device copy");
                assert!(dop.dev.is_some(), "{rv}x{cv} c={collapse}: device path has no device copy");
                assert_eq!(ho.host, pin, "{rv}x{cv} c={collapse}: host path != pin restrict");
                assert_eq!(dop.host, pin, "{rv}x{cv} c={collapse}: device path != pin restrict");
                n += 1;
            }
        }
        for d in [(0usize, 0usize, 0usize), (1, 2, 1), (2, 3, 1), (3, 2, 4), (0, 5, 3)] {
            let (a, bm) = (rows(&mut r, 1 << (d.0 + d.1), 0), rows(&mut r, 1 << (d.1 + d.2), 3));
            let point = pt(&mut r, d.2 + d.0);
            let c0 = counts("sub.1to1.a6.matmul");
            let on = mm_prove_hb(&a, &bm, d, &point, true);
            let c1 = counts("sub.1to1.a6.matmul");
            assert_eq!((c1.device, c1.launch_failed), (c0.device + 1, c0.launch_failed), "hb {d:?}: device run");
            assert_eq!(on, mm_prove_hb(&a, &bm, d, &point, false), "hb {d:?}: A6 on differs from the pin body");
            assert_eq!(on, mm_prove(&a, &bm, d, &point, true), "hb {d:?}: differs from the device-backed run");
            n += 1;
        }
        for d in [(0usize, 0usize), (3, 2), (7, 6), (2, 9)] {
            let (x, scale) = (rows(&mut r, 1 << (d.0 + d.1), 0), rows(&mut r, 1 << d.0, 4));
            let point = pt(&mut r, d.0 + d.1);
            let c0 = counts("sub.1to1.a6.norm");
            let on = rs_prove_hb(&x, &scale, d, &point, true);
            let c1 = counts("sub.1to1.a6.norm");
            assert_eq!((c1.device, c1.launch_failed), (c0.device + 1, c0.launch_failed), "hb rs {d:?}: device run");
            assert_eq!(on, rs_prove_hb(&x, &scale, d, &point, false), "hb rs {d:?}: A6 on differs from the pin body");
            assert_eq!(on, rs_prove(&x, &scale, d, &point, true), "hb rs {d:?}: differs from the device-backed run");
            n += 1;
        }
        // a fault in the host path: the pin body (before the first write)
        let (d, point) = ((2usize, 3usize, 1usize), pt(&mut r, 3));
        let (a, bm) = (rows(&mut r, 1 << 5, 0), rows(&mut r, 1 << 4, 3));
        let off = mm_prove_hb(&a, &bm, d, &point, false);
        let f0 = counts("sub.1to1.a6.matmul").launch_failed;
        fault::set(Some("restrict.host"));
        let on = mm_prove_hb(&a, &bm, d, &point, true);
        fault::set(None);
        assert_eq!(counts("sub.1to1.a6.matmul").launch_failed, f0 + 1, "restrict.host: no launch_failed");
        assert_eq!(on, off, "restrict.host: fallback proof differs");
        n + 1
    }

    pub(super) fn fallback() -> usize {
        let mut r = Rng(0xA6_0003);
        let k = case(3, 4, &mut r);
        let k_case = &k;
        let off = prove(&k, false);
        let mut n = 0;
        for at in ["rope.w", "rope.lift", "rope.prove2"] {
            let f0 = counts("sub.1to1.a6.rope").launch_failed;
            fault::set(Some(at));
            let mut t = Transcript::new(b"a6-fb");
            let d0 = t.digest();
            let h = a6::hook_gen_rope(&k.x, &k.c, &k.s, &k.y, &mut t);
            let on = prove(&k, true);
            fault::set(None);
            assert!(h.is_none(), "{at}: forced fault did not fall back");
            assert_eq!(t.digest(), d0, "{at}: the transcript moved before the fallback");
            assert!(counts("sub.1to1.a6.rope").launch_failed >= f0 + 1, "{at}: no launch_failed");
            assert_eq!(on, off, "{at}: fallback proof differs");
            n += 1;
        }
        // Rope, a launch fault at the k-th guarded call: before the first
        // transcript write the hook falls back with the transcript unmoved; after
        // it the proof aborts by name (no host resume copy, no fallback).
        let (mut fell_back, mut aborted) = (0, 0);
        for (kind, k) in (1..=60usize).flat_map(|k| [(0, k), (1, k)]) {
            let mut t = Transcript::new(b"a6-fb");
            let d0 = t.digest();
            crate::gpu1to1::k3::set_fault(Some(if kind == 0 {
                crate::gpu1to1::k3::Fault::Launch(k)
            } else {
                crate::gpu1to1::k3::Fault::NoPost(k)
            }));
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a6::hook_gen_rope(&k_case.x, &k_case.c, &k_case.s, &k_case.y, &mut t)));
            crate::gpu1to1::k3::set_fault(None);
            let _ = crate::gpu1to1::a6_ffi::clear_error();
            match res {
                Err(e) => {
                    let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    assert!(m.contains("device failure after the first sum-check round"), "k={k}: unexpected panic {m}");
                    aborted += 1;
                }
                Ok(None) => {
                    assert_eq!(t.digest(), d0, "k={k}: fell back on a moved transcript");
                    fell_back += 1;
                }
                Ok(Some(_)) => {}
            }
        }
        assert!(aborted >= 1, "no launch fault landed inside the rope sum-check (fell back {fell_back})");
        n += 1;
        // The lifted activation of the hook is a Secret block (scrubbed by its drop on
        // every exit, unwind included; the free path's read-back is k2 secret_drop_zeroes).
        {
            let xf = a6::rope_xf(&k_case.x.evals).expect("lift");
            assert_eq!(xf.class(), crate::gpu1to1::k2::Class::Secret, "rope xf must be a Secret block");
            n += 1;
        }
        // Matmul: every fault is before the first write, so the pin body runs.
        let (d, point) = ((2usize, 3usize, 1usize), pt(&mut r, 3));
        let (a, bm) = (rows(&mut r, 1 << 5, 0), rows(&mut r, 1 << 4, 3));
        let off = mm_prove(&a, &bm, d, &point, false);
        for at in ["matmul.restrict_a", "matmul.restrict_b", "matmul.prove2"] {
            let f0 = counts("sub.1to1.a6.matmul").launch_failed;
            fault::set(Some(at));
            let on = mm_prove(&a, &bm, d, &point, true);
            fault::set(None);
            assert!(counts("sub.1to1.a6.matmul").launch_failed >= f0 + 1, "{at}: no launch_failed");
            assert_eq!(on, off, "{at}: fallback proof differs");
            n += 1;
        }
        // Rowscale: u and restrict fail before the absorb (None); prove2 after it
        // runs the host body on the same transcript.
        let (d, point) = ((3usize, 2usize), pt(&mut r, 5));
        let (x, scale) = (rows(&mut r, 1 << 5, 0), rows(&mut r, 1 << 3, 4));
        let off = rs_prove(&x, &scale, d, &point, false);
        for at in ["norm.u", "norm.restrict", "norm.prove2"] {
            let f0 = counts("sub.1to1.a6.norm").launch_failed;
            fault::set(Some(at));
            let on = rs_prove(&x, &scale, d, &point, true);
            fault::set(None);
            assert!(counts("sub.1to1.a6.norm").launch_failed >= f0 + 1, "{at}: no launch_failed");
            assert_eq!(on, off, "{at}: fallback proof differs");
            n += 1;
        }
        n
    }

    pub(super) fn census() -> usize {
        let mut r = Rng(0xA6_0004);
        let k = case(3, 4, &mut r);
        let d0 = counts("sub.1to1.a6.rope");
        let mut t = Transcript::new(b"a6-census");
        let h = a6::hook_gen_rope(&k.x, &k.c, &k.s, &k.y, &mut t);
        let d1 = counts("sub.1to1.a6.rope");
        assert!(h.is_some(), "a6.rope fell back (K3 prove2 not merged yet?)");
        assert_eq!(d1.device, d0.device + 1, "a6.rope device count");
        let mut n = 1;
        for (site, go) in [("sub.1to1.a6.matmul", 0usize), ("sub.1to1.a6.norm", 1)] {
            let (c0, s0) = (counts(site), counts("sub.1to1.k3.sc2"));
            if go == 0 {
                let point = pt(&mut r, 3);
                mm_prove(&rows(&mut r, 1 << 5, 0), &rows(&mut r, 1 << 4, 3), (2, 3, 1), &point, true);
            } else {
                let point = pt(&mut r, 5);
                rs_prove(&rows(&mut r, 1 << 5, 0), &rows(&mut r, 1 << 3, 4), (3, 2), &point, true);
            }
            let (c1, s1) = (counts(site), counts("sub.1to1.k3.sc2"));
            assert_eq!(c1.device, c0.device + 1, "{site} device count");
            assert_eq!(c1.launch_failed, c0.launch_failed, "{site} launchX");
            assert_eq!(s1.device, s0.device + 1, "{site}: k3.sc2 device count");
            n += 1;
        }
        n
    }
}

#[cfg(feature = "cuda_kernels")]
fn run_case(name: &str) -> usize {
    match name {
        "rope.operands" => run::operands(),
        "rope.insitu" => run::insitu(),
        "matmul.insitu" => run::matmul_insitu(),
        "matmul_bt.insitu" => run::bt_insitu(),
        "norm.insitu" => run::norm_insitu(),
        "norm.link" => run::norm_link(),
        "l15.edges" => run::l15_edges(),
        "l15.big" => run::l15_big(),
        "host.operand" => run::host_operand(),
        other => panic!("a6: unknown case {other}"),
    }
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a6_gk_edges() {
    assert!(!CASES.is_empty(), "a6: no G-K edge cases yet (day-0 stub)");
    let mut total = 0;
    for &c in CASES {
        let n = run_case(c);
        eprintln!("[A6-GK-DEV] case={c} sub_cases={n} pass");
        total += n;
    }
    eprintln!("[A6-GK-DEV] edges total_sub_cases={total}");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a6_gk_fallback() {
    assert!(!CASES.is_empty(), "a6: no G-K fallback cases yet (day-0 stub)");
    let n = run::fallback();
    eprintln!("[A6-GK-DEV] fallback sub_cases={n} pass");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn a6_census_fires() {
    assert!(!CASES.is_empty(), "a6: no census case yet (day-0 stub)");
    let n = run::census();
    eprintln!("[A6-GK-DEV] census sub_cases={n} pass");
}
