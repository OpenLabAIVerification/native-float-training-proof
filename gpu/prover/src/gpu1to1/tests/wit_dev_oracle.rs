#![cfg(test)]
//! Separate-author oracles O-1 to O-6 of item Z-11 A1 (2nd author, not the coder).
//! Expected texts, tables and counts come from experiments/wp/S2/PLAN100/
//! a1_design_2026-11-24.md section 3 (P-1 to P-5) and the rulings, not from the
//! code. Each row prints `ORACLE_ROW <test> <tag> <name> PASS|FAIL`; tag
//! `design` is a row the design states; `derived` is stricter (D or I).
//! Run with `--test-threads=1`. O-1, O-4 and O-6 need a GPU.

#[allow(dead_code, unused_imports)]
mod oracle {
    use crate::gpu1to1::ak3::{Class, DevBuf, Stream};
    use crate::gpu1to1::wit_dev::*;
    use ark_ff::Field;
    use zkml_reduction::cast_exact_ref::exp as d1;
    use zkml_reduction::cast_exact_ref::P;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::goldilocks::Goldilocks as B;
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::profile::Profile;

    /// Row record: every check is printed; the test fails on any FAIL.
    struct Rows {
        test: &'static str,
        n: usize,
        fails: Vec<String>,
    }

    impl Rows {
        fn new(test: &'static str) -> Rows {
            Rows { test, n: 0, fails: Vec::new() }
        }
        fn check(&mut self, tag: &str, name: &str, ok: bool, detail: &str) {
            self.n += 1;
            eprintln!("ORACLE_ROW {} {tag} {name} {} {detail}", self.test, if ok { "PASS" } else { "FAIL" });
            if !ok {
                self.fails.push(format!("{tag} {name}: {detail}"));
            }
        }
        fn finish(self, want_rows: usize) {
            eprintln!("ORACLE_SUM {} rows={} fails={}", self.test, self.n, self.fails.len());
            assert_eq!(self.n, want_rows, "{}: row count", self.test);
            assert!(self.fails.is_empty(), "{} failed rows:\n{}", self.test, self.fails.join("\n"));
        }
    }

    // Input helpers: copies of the WITPRIV lane harness at d6469008
    // (tests/wit_dev.rs:21-53, :189-204), not the coder's text.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn scores(rs: &d1::ExpShape, ns: usize, g: &mut Lcg) -> Vec<i64> {
        let s = 1usize << ns;
        let lim = (1i64 << (rs.span - 1)) - 1;
        let near = 1u64 << (rs.lb + 1);
        let mut v = vec![0i64; s * s];
        for i in 0..s {
            let m = g.below(lim as u64) as i64 - lim / 2;
            for j in 0..s {
                v[i * s + j] = match g.below(8) {
                    0 | 1 => m,
                    2..=5 => m - g.below(near) as i64,
                    _ => g.below(2 * lim as u64) as i64 - lim,
                }
                .clamp(-lim, lim);
            }
        }
        v
    }

    fn fe(v: i64) -> B {
        if v >= 0 { B::from(v as u64) } else { -B::from(v.unsigned_abs()) }
    }

    fn v512(c: u8) -> i64 {
        let f = zkml_reduction::fp8::Fp8 { sign: c & 0x80 != 0, exp: (c >> 3) & 15, mantissa: c & 7 };
        let (neg, m, k) = f.dyadic();
        let v = (m as i64) << (k + 9);
        if neg { -v } else { v }
    }

    fn code(g: &mut Lcg, e0: u64, e1: u64) -> u8 {
        loop {
            let r = g.next();
            let c = (((r & 1) << 7) | ((e0 + (r >> 8) % (e1 - e0 + 1)) << 3) | ((r >> 1) & 7)) as u8;
            if c & 0x7F != 0x7F {
                return c;
            }
        }
    }

    // ---------------------------------------------------------------- O-1 (P-1)

    /// Mode-1 inputs of 1 head: (cfg, mask, scores x, port exp e, port D per row).
    fn o1_inputs(ns: usize, nd: usize, seed: u64) -> (d1::ExpCfg, Vec<B>, Vec<u64>, Vec<u64>, Vec<u128>) {
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let mut g = Lcg(seed);
        let s = 1usize << ns;
        let sc = scores(&sh, ns, &mut g);
        let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
        let inv = B::from(1u64 << c.frac_bits).inverse().expect("2^f");
        let mask: Vec<B> = (0..s * s).map(|_| B::from(g.below(P))).collect();
        let x: Vec<u64> = sc.iter().zip(&mask).map(|(&v, &m)| canon(fe(v) * inv + m)).collect();
        let mut e = vec![0u64; s * s];
        for w in &hw.blocks {
            for r in 0..1usize << w.blk.nr {
                for col in 0..1usize << w.blk.nc {
                    e[(w.blk.row_lo + r) * s + col] = w.e[w.blk.x(r, col)];
                }
            }
        }
        let denom: Vec<u128> = hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect();
        (c, mask, x, e, denom)
    }

    #[derive(Clone, Copy, PartialEq)]
    enum DenPath {
        Ptrs,
        Held0,
        Held1,
    }

    /// The P-1 rows of 1 error text `t`; `vals` are the device and planted D.
    fn den_rows(rows: &mut Rows, at: &str, path: DenPath, t: &str, vals: &[u128]) {
        let d = "a1_design:37";
        rows.check(&format!("design {d}"), &format!("{at}.is_fatal"), is_fatal(t), t);
        rows.check(&format!("design {d}"), &format!("{at}.holds_DEN_MISMATCH"), t.contains(DEN_MISMATCH), t);
        rows.check(&format!("design {d}"), &format!("{at}.no_row_index"), !t.contains("row "), t);
        for (i, v) in vals.iter().enumerate() {
            rows.check(&format!("design {d}"), &format!("{at}.no_decimal_{i}"), !t.contains(&v.to_string()), t);
        }
        match path {
            DenPath::Ptrs => rows.check("derived [I] 1 fixed const", &format!("{at}.equals_const"), t == DEN_MISMATCH, t),
            DenPath::Held0 => {
                rows.check("derived [I] 1 fixed const", &format!("{at}.equals_const"), t == DEN_MISMATCH, t);
                rows.check("design A1W/STATE:56", &format!("{at}.plain_not_held_abort"), !t.starts_with(HELD_ABORT), t);
            }
            DenPath::Held1 => rows.check("design A1W/STATE:57", &format!("{at}.starts_HELD_ABORT"), t.starts_with(HELD_ABORT), t),
        }
    }

    /// The 2 rows of largest D (the decimal search needs 4 or more digits).
    fn two_big_rows(denom: &[u128]) -> (usize, usize) {
        let mut ix: Vec<usize> = (0..denom.len()).collect();
        ix.sort_by_key(|&i| std::cmp::Reverse(denom[i]));
        assert!(denom[ix[1]] >= 1000, "precondition: 2 rows with D of 4 or more digits: {:?}", &denom[..4]);
        (ix[0], ix[1])
    }

    fn planted(denom: &[u128], row: usize, delta: u128) -> Vec<u128> {
        let mut b = denom.to_vec();
        b[row] += delta;
        b
    }

    #[test]
    fn oracle_o1_den_mismatch_fatal_names_no_value() {
        let mut rows = Rows::new("o1");
        let _p = ProfileOverride::on(Profile::Open);
        let st = Stream::compute();
        // Shape 1 (ns 3, nd 4, seed 2): 2 plants, 3 paths.
        let (ns, nd) = (3usize, 4usize);
        let (c, mask, x, e, denom) = o1_inputs(ns, nd, 2);
        let (ra, rb) = two_big_rows(&denom);
        let (bad_a, bad_b) = (planted(&denom, ra, 1_000_003), planted(&denom, rb, 77));
        let (va, vb) = ([denom[ra], bad_a[ra]], [denom[rb], bad_b[rb]]);
        let (dx, de) = (DevBuf::<u64>::upload_on(&x, Class::Work, st).unwrap(), DevBuf::<u64>::upload_on(&e, Class::Work, st).unwrap());
        let mut d = ExpDev::with_cfg(ns, nd, c, &mask).expect("workspace");
        d.head_ptrs(dx.ptr(), de.ptr(), &denom).expect("precondition: the honest D passes");
        let pa = d.head_ptrs(dx.ptr(), de.ptr(), &bad_a).err().unwrap_or_default();
        let pb = d.head_ptrs(dx.ptr(), de.ptr(), &bad_b).err().unwrap_or_default();
        den_rows(&mut rows, "ptrs.a", DenPath::Ptrs, &pa, &va);
        den_rows(&mut rows, "ptrs.b", DenPath::Ptrs, &pb, &vb);
        rows.check("derived [D] no value", "ptrs.a_eq_b", pa == pb, &format!("{pa} | {pb}"));
        d.finish().expect("scrub");
        let mut h = ExpDev::with_cfg(ns, nd, c, &mask).expect("workspace").held().with_smax_dev(false);
        assert!(h.fallback_ok(), "precondition: chunk 0");
        let ha = h.head_raw(dx.ptr(), de.ptr(), &bad_a, None).err().unwrap_or_default();
        let hb = h.head_raw(dx.ptr(), de.ptr(), &bad_b, None).err().unwrap_or_default();
        den_rows(&mut rows, "held0.a", DenPath::Held0, &ha, &va);
        den_rows(&mut rows, "held0.b", DenPath::Held0, &hb, &vb);
        rows.check("derived [D] no value", "held0.a_eq_b", ha == hb, &format!("{ha} | {hb}"));
        rows.check("derived [D] 1 const in both", "held0.a_eq_ptrs.a", ha == pa, &format!("{ha} | {pa}"));
        h.head_raw(dx.ptr(), de.ptr(), &denom, None).expect("precondition: a good head after the refusal");
        h.chunk_end();
        assert!(!h.fallback_ok(), "precondition: a held chunk is done");
        let ka = h.head_raw(dx.ptr(), de.ptr(), &bad_a, None).err().unwrap_or_default();
        let kb = h.head_raw(dx.ptr(), de.ptr(), &bad_b, None).err().unwrap_or_default();
        den_rows(&mut rows, "held1.a", DenPath::Held1, &ka, &va);
        den_rows(&mut rows, "held1.b", DenPath::Held1, &kb, &vb);
        rows.check("derived [D] no value", "held1.a_eq_b", ka == kb, &format!("{ka} | {kb}"));
        h.finish().expect("scrub");
        // Shape 2 (ns 5, nd 6, seed 3): another secret, the same text.
        let (ns2, nd2) = (5usize, 6usize);
        let (c2, mask2, x2, e2, denom2) = o1_inputs(ns2, nd2, 3);
        let (rc, _) = two_big_rows(&denom2);
        let bad_c = planted(&denom2, rc, 31_337);
        let (dx2, de2) = (DevBuf::<u64>::upload_on(&x2, Class::Work, st).unwrap(), DevBuf::<u64>::upload_on(&e2, Class::Work, st).unwrap());
        let mut d2 = ExpDev::with_cfg(ns2, nd2, c2, &mask2).expect("workspace");
        d2.head_ptrs(dx2.ptr(), de2.ptr(), &denom2).expect("precondition: the honest D passes");
        let pc = d2.head_ptrs(dx2.ptr(), de2.ptr(), &bad_c).err().unwrap_or_default();
        den_rows(&mut rows, "ptrs.c", DenPath::Ptrs, &pc, &[denom2[rc], bad_c[rc]]);
        rows.check("derived [D] no value", "ptrs.c_eq_a_other_seed", pc == pa, &format!("{pc} | {pa}"));
        d2.finish().expect("scrub");
        // Checker-level control: the old text (d6469008 wit_dev.rs:489) fails 5 of 5 rows.
        let old = format!("row {ra}: device D {} vs the port's {}", denom[ra], bad_a[ra]);
        let mut ctl = Rows::new("o1.control");
        den_rows(&mut ctl, "old", DenPath::Held1, &old, &va);
        let ctl_fails = ctl.fails.iter().filter(|f| f.starts_with("design a1_design")).count();
        rows.check("control checker-level", "old_text_fails_5_rows", ctl_fails == 5, &format!("{ctl_fails} of 5"));
        rows.finish(50);
    }

    // ---------------------------------------------------------------- O-2 (P-2)

    type Table = &'static [(&'static str, &'static str, &'static str)];
    const TABLES: [(&str, Table); 4] = [
        ("empty", &[]),
        ("row", &[("ZKML_WIT_DEV", "sha", "sigs")]),
        ("other_flag", &[("ZKML_WITDEV", "sha", "sigs")]),
        ("no_sha", &[("ZKML_WIT_DEV", "", "sigs")]),
    ];

    #[derive(Clone, Copy, Debug)]
    enum Want {
        Ok,
        Tsc1,
        Mode1,
        Lift,
    }

    /// The expected row (a1_design:38): step 1 unrecorded, step 2 mode 1
    /// non-open, step 3 the lift table. Open passes every step.
    fn tsc1_want(mode: u8, rec: bool, p: Profile, t: &str) -> (Want, &'static str) {
        if p != Profile::Open {
            return (
                if !rec {
                    Want::Tsc1
                } else if mode == 1 {
                    Want::Mode1
                } else if t == "row" {
                    Want::Ok
                } else {
                    Want::Lift
                },
                "design a1_design:38",
            );
        }
        let named = mode == 1 && ((!rec && t == "empty") || (rec && t == "row"));
        (Want::Ok, if named { "design a1_design:38" } else { "derived [D] open passes each step" })
    }

    fn tsc1_ok(w: Want, mode: u8, p: Profile, r: &Result<(), String>) -> bool {
        match (w, r) {
            (Want::Ok, Ok(())) => true,
            (Want::Tsc1, Err(e)) => e.starts_with(&format!("ZKML_WIT_DEV={mode} {T_SC1_REFUSAL}: ")) && e.contains(p.name()) && is_fatal(e),
            (Want::Mode1, Err(e)) => e.contains(MODE1_OPEN_ONLY) && e.contains(p.name()) && is_fatal(e),
            (Want::Lift, Err(e)) => e.starts_with(&format!("ZKML_WIT_DEV={mode} refused: ")) && e.contains(p.name()),
            _ => false,
        }
    }

    /// Runs the 64-row table on `gate`: (failed rows, failed rows that read Ok).
    fn tsc1_table(rows: &mut Rows, gate: &dyn Fn(u8, bool, Profile, Table) -> Result<(), String>) -> (usize, usize) {
        let (mut failed, mut failed_ok) = (0, 0);
        for p in Profile::ALL {
            for mode in [1u8, 2] {
                for rec in [false, true] {
                    for (tn, t) in TABLES {
                        let (w, tag) = tsc1_want(mode, rec, p, tn);
                        let r = gate(mode, rec, p, t);
                        let ok = tsc1_ok(w, mode, p, &r);
                        let name = format!("{}.m{mode}.rec_{rec}.{tn}.want_{w:?}", p.name());
                        rows.check(tag, &name, ok, &format!("{r:?}"));
                        if !ok {
                            failed += 1;
                            failed_ok += usize::from(r.is_ok());
                        }
                    }
                }
            }
        }
        (failed, failed_ok)
    }

    #[test]
    fn oracle_o2_tsc1_gate_table() {
        let mut rows = Rows::new("o2");
        let _ = tsc1_table(&mut rows, &|m, r, p, t| tsc1_gate_at(m, r, p, t));
        assert_eq!(rows.n, 64, "64 table rows");
        // Composed (checklist :72): a non-fatal mode-2 refusal meets the fallback refusal.
        for p in Profile::ALL.into_iter().filter(|p| *p != Profile::Open) {
            let e = tsc1_gate_at(2, true, p, &[]).err().unwrap_or_default();
            let ok = !e.is_empty() && (is_fatal(&e) || fallback_ok_at(p, &e).is_err());
            rows.check("derived [I] checklist:72", &format!("{}.m2_no_row_never_falls_back", p.name()), ok, &e);
        }
        // Checker-level control: the old order (d6469008 wit_dev.rs:84-89), no step 2.
        let old = |mode: u8, rec: bool, p: Profile, t: Table| -> Result<(), String> {
            if !rec {
                return crate::v4_route::open_only_at(p).map_err(|why| format!("ZKML_WIT_DEV={mode} {T_SC1_REFUSAL}: {why}"));
            }
            crate::v4_route::private_lift_ok_at("ZKML_WIT_DEV", p, t).map_err(|why| format!("ZKML_WIT_DEV={mode} refused: {why}"))
        };
        let mut ctl = Rows::new("o2.control");
        let (cf, cok) = tsc1_table(&mut ctl, &old);
        rows.check("control checker-level", "old_order_fails_12_rows_3_read_ok", cf == 12 && cok == 3, &format!("failed {cf}, of them Ok {cok}"));
        rows.finish(68);
    }

    // ---------------------------------------------------------------- O-3 (P-3)

    const NF_A: &str = "kattn ws: alloc failed 8675309 B (oracle-nf-a)";
    const NF_B: &str = "shape outside the device limits 4242 (oracle-nf-b)";
    const SENTINELS: [&str; 8] = ["8675309", "oracle-nf-a", "4242", "oracle-nf-b", "5550123", "oracle-f-a", "9990001", "oracle-f-b"];

    fn fatal_pair() -> (String, String) {
        (format!("{HELD_ABORT}: oracle-f-a 5550123"), format!("{}: oracle-f-b 9990001", werr(1)))
    }

    /// The rows of 1 (profile, class) cell on `gate`; false if any row failed.
    fn fallback_cell(rows: &mut Rows, p: Profile, fatal: bool, gate: &dyn Fn(Profile, &str) -> Result<(), String>) -> bool {
        let (fa, fb) = fatal_pair();
        let (ea, eb): (&str, &str) = if fatal { (fa.as_str(), fb.as_str()) } else { (NF_A, NF_B) };
        let class = if fatal { "fatal" } else { "nonfatal" };
        let at = format!("{}.{class}", p.name());
        let d = "design a1_design:39";
        let (ra, rb) = (gate(p, ea), gate(p, eb));
        let before = rows.fails.len();
        if p == Profile::Open && !fatal {
            rows.check(d, &format!("{at}.ok"), ra.is_ok() && rb.is_ok(), &format!("{ra:?} {rb:?}"));
            return rows.fails.len() == before;
        }
        rows.check(d, &format!("{at}.refused"), ra.is_err() && rb.is_err(), &format!("{ra:?} {rb:?}"));
        let (ta, tb) = (ra.err().unwrap_or_default(), rb.err().unwrap_or_default());
        for (k, t, e) in [("a", &ta, ea), ("b", &tb, eb)] {
            rows.check(d, &format!("{at}.{k}.holds_FALLBACK_REFUSED"), t.contains(FALLBACK_REFUSED), t);
            rows.check(d, &format!("{at}.{k}.names_profile"), t.contains(p.name()), t);
            let leak = t.contains(e) || SENTINELS.iter().any(|s| t.contains(s));
            rows.check(d, &format!("{at}.{k}.no_text_of_e"), !leak, t);
        }
        rows.check("derived [D] never e", &format!("{at}.a_eq_b"), ta == tb, &format!("{ta} | {tb}"));
        rows.fails.len() == before
    }

    #[test]
    fn oracle_o3_fallback_ok_at_table() {
        let mut rows = Rows::new("o3");
        let (fa, fb) = fatal_pair();
        assert!(is_fatal(&fa) && is_fatal(&fb) && !is_fatal(NF_A) && !is_fatal(NF_B), "precondition: the e classes");
        let mut ok_cells = 0;
        for p in Profile::ALL {
            for fatal in [true, false] {
                fallback_cell(&mut rows, p, fatal, &|p, e| fallback_ok_at(p, e));
                ok_cells += usize::from(p == Profile::Open && !fatal);
            }
        }
        assert_eq!(ok_cells, 1, "1 Ok cell of 8");
        // The sites call fallback_gate: it must equal fallback_ok_at at the active profile.
        for p in Profile::ALL {
            let _o = ProfileOverride::on(p);
            for e in [fa.as_str(), fb.as_str(), NF_A, NF_B] {
                let (g, a) = (fallback_gate(e), fallback_ok_at(p, e));
                rows.check("derived [I] sites call fallback_gate", &format!("{}.gate_eq_at", p.name()), g == a, &format!("{g:?} | {a:?}"));
            }
        }
        // Checker-level control: a stub that returns Ok fails 7 of 8 cells.
        let mut ctl = Rows::new("o3.control");
        let mut bad = 0;
        for p in Profile::ALL {
            for fatal in [true, false] {
                bad += usize::from(!fallback_cell(&mut ctl, p, fatal, &|_, _| Ok(())));
            }
        }
        rows.check("control checker-level a1_design:39", "stub_ok_fails_7_cells", bad == 7, &format!("{bad} of 8"));
        rows.finish(74);
    }

    /// (sites, lines of sites with no gate call and no panic before the eprintln).
    fn fallback_sites(src: &str) -> (usize, Vec<usize>) {
        let lines: Vec<&str> = src.lines().collect();
        let (mut sites, mut bad) = (0, Vec::new());
        for (i, l) in lines.iter().enumerate() {
            let t = l.trim_start();
            if t.starts_with("//") || !t.contains("[WIT-FALLBACK]") {
                continue;
            }
            sites += 1;
            let floor = i.saturating_sub(12);
            let lo = (floor..=i).rev().find(|&j| lines[j].contains("Err(")).unwrap_or(floor);
            let mut w = lines[lo..i].join("\n");
            w.push('\n');
            w.push_str(&l[..l.find("[WIT-FALLBACK]").unwrap_or(0)]);
            let gate = w.contains("fallback_ok_at(") || w.contains("fallback_gate(");
            let stop = w.contains("panic!(") || w.contains(".expect(") || w.contains(".unwrap()");
            if !(gate && stop) {
                bad.push(i + 1);
            }
        }
        (sites, bad)
    }

    #[test]
    fn oracle_o3_fallback_sites_call_the_gate() {
        let mut rows = Rows::new("o3s");
        let (n, bad) = fallback_sites(include_str!("../../skel/full.rs"));
        rows.check("design a1_design:39", "full.rs_3_sites", n == 3, &format!("{n} sites"));
        rows.check("design a1_design:39", "full.rs_each_site_gated_then_panics", bad.is_empty(), &format!("ungated lines {bad:?}"));
        let bare = "match r {\n    Ok(o) => Some(o),\n    Err(e) => eprintln!(\"[WIT-FALLBACK] exp witness: {e}\"),\n}\n";
        let no_stop = "Err(e) => {\n    let _ = fallback_gate(&e);\n    eprintln!(\"[WIT-FALLBACK] x {e}\");\n}\n";
        let good = "Err(e) => {\n    fallback_gate(&e).unwrap_or_else(|r| panic!(\"{r}\"));\n    eprintln!(\"[WIT-FALLBACK] x {e}\");\n}\n";
        rows.check("control planted", "bare_site_found", fallback_sites(bare) == (1, vec![3]), "");
        rows.check("control planted", "gate_without_panic_found", fallback_sites(no_stop) == (1, vec![3]), "");
        rows.check("control planted", "gated_site_passes", fallback_sites(good) == (1, vec![]), "");
        rows.finish(5);
    }

    // ---------------------------------------------------------------- O-4 (P-4 a)

    struct KatIn {
        ns: usize,
        heads: usize,
        kv: usize,
        chunk: usize,
        nd: usize,
        c: d1::ExpCfg,
        q: Vec<u8>,
        k: Vec<u8>,
        denoms: Vec<Vec<u128>>,
        smax: Vec<Vec<B>>,
    }

    /// K-ATTN inputs as the lane's tsc1_run_with (d6469008 tests/wit_dev.rs:396-415).
    fn kat_inputs(ns: usize, heads: usize, kv: usize, chunk: usize, seed: u64) -> KatIn {
        let nd = 6;
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(seed);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let (mut denoms, mut smax) = (Vec::new(), Vec::new());
        for h in 0..heads {
            let gq = h / (heads / kv);
            let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
            let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
            denoms.push(hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect());
            smax.push(hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect());
        }
        KatIn { ns, heads, kv, chunk, nd, c, q, k, denoms, smax }
    }

    fn kat_dev(ki: &KatIn) -> ExpDev {
        ExpDev::build(ki.ns, ki.nd, ki.c, None, Some((ki.heads, ki.kv, ki.chunk))).expect("kattn workspace").held().with_smax_dev(false)
    }

    struct OutGuardRearm;
    impl Drop for OutGuardRearm {
        fn drop(&mut self) {
            crate::gpu1to1::wit_dev::out_guard_test::set_off(false);
        }
    }

    #[test]
    fn oracle_o4_kattn_out_scrubbed_on_error() {
        use crate::gpu1to1::wit_dev::out_guard_test as og;
        let mut rows = Rows::new("o4");
        let _p = ProfileOverride::on(Profile::PrivateWeights);
        let _re = OutGuardRearm;
        let ki = kat_inputs(3, 4, 2, 2, 11);
        let s = 1usize << ki.ns;
        let dr: Vec<&[u128]> = ki.denoms.iter().map(|d| d.as_slice()).collect();
        let d = "design a1_design:40";
        // Success path: the take hands the heads on, nothing counts.
        og::set_off(false);
        let _ = og::take_counts();
        let mut ws = kat_dev(&ki);
        let out = ws.kattn_all(&ki.q, &ki.k, &dr).expect("precondition: honest K-ATTN run");
        let c = og::take_counts();
        rows.check(d, "success_counts_0", c == (0, 0), &format!("{c:?}"));
        let intact = out.len() == ki.heads && out.iter().zip(&ki.smax).all(|((w, _), r)| &w.heads[0].smax == r);
        rows.check("derived [I] take keeps the data", "success_smax_equals_d1", intact, "");
        let dirty = out[..ki.chunk].iter().all(|(w, _)| w.heads[0].smax.iter().any(|x| *x != B::from(0u64)));
        assert!(dirty, "precondition: the chunk-0 heads hold a nonzero smax cell (the wipe has data)");
        drop(out);
        ws.finish().expect("scrub");
        // Error path: right D in chunk 0, 1 wrong D in chunk 1 (head 2).
        let mut bad = ki.denoms.clone();
        bad[ki.chunk][s - 1] += 1;
        let db: Vec<&[u128]> = bad.iter().map(|d| d.as_slice()).collect();
        let mut ws = kat_dev(&ki);
        let _ = og::take_counts();
        let e = ws.kattn_all(&ki.q, &ki.k, &db).err();
        let c = og::take_counts();
        rows.check(d, "chunk1_refused", e.is_some(), "");
        let e = e.unwrap_or_default();
        rows.check(d, "chunk1_refusal_fatal", is_fatal(&e), &e);
        rows.check(d, "armed_heads_wiped_2", c.0 == 2, &format!("{c:?}"));
        rows.check(d, "armed_heads_nonzero_after_0", c.1 == 0, &format!("{c:?}"));
        ws.finish().expect("scrub");
        // Code-level control: the knob disarms the guard, 0 heads wiped.
        og::set_off(true);
        let mut ws = kat_dev(&ki);
        let _ = og::take_counts();
        let e2 = ws.kattn_all(&ki.q, &ki.k, &db).err();
        let c = og::take_counts();
        og::set_off(false);
        rows.check("control code-level a1_design:40", "disarmed_wiped_0", e2.is_some() && c.0 == 0, &format!("{c:?}"));
        ws.finish().expect("scrub");
        rows.finish(7);
    }

    // ---------------------------------------------------------------- O-5 (P-4 b)

    #[cfg(feature = "skel")]
    #[test]
    fn oracle_o5_heads_guard_scrubs_on_unwind() {
        use crate::skel::full::{heads_guard_test as hg, HeadsGuard};
        use zkml_reduction::fasr_next::harness::{ExpBlockWit, ExpHeadWit};
        struct Rearm;
        impl Drop for Rearm {
            fn drop(&mut self) {
                crate::skel::full::heads_guard_test::set_off(false);
            }
        }
        let _re = Rearm;
        let mut rows = Rows::new("o5");
        let d = "design a1_design:40";
        let planted = || -> Vec<ExpHeadWit> {
            (0..2u64)
                .map(|h| ExpHeadWit {
                    smax: vec![B::from(0x5A5A_0000u64 + h); 16],
                    blocks: vec![ExpBlockWit {
                        lo: vec![7 + h; 16],
                        hi: vec![3; 16],
                        att: vec![9; 16],
                        a: vec![B::from(11u64); 16],
                        bz: vec![B::from(1u64); 16],
                    }],
                })
                .collect()
        };
        let unwind = || -> std::thread::Result<()> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let g = HeadsGuard(planted());
                std::hint::black_box(&g);
                panic!("oracle O-5: planted panic with the guard alive");
            }))
        };
        hg::set_off(false);
        let _ = hg::take_counts();
        let r = unwind();
        let c = hg::take_counts();
        rows.check(d, "unwind_panicked", r.is_err(), "");
        rows.check(d, "unwind_guards_scrubbed_1", c.0 == 1, &format!("{c:?}"));
        rows.check(d, "unwind_nonzero_after_0", c.1 == 0, &format!("{c:?}"));
        drop(HeadsGuard(planted()));
        let c = hg::take_counts();
        rows.check("derived [I] scrubs on drop", "plain_drop_scrubbed_1_nonzero_0", c == (1, 0), &format!("{c:?}"));
        let v = HeadsGuard(planted()).into_inner();
        let c = hg::take_counts();
        rows.check(d, "into_inner_counts_0", c == (0, 0), &format!("{c:?}"));
        let intact = v.len() == 2 && v[1].smax[0] == B::from(0x5A5A_0001u64) && v[0].blocks[0].att == vec![9u64; 16];
        rows.check("derived [I] into_inner hands the data on", "into_inner_data_intact", intact, "");
        drop(v);
        // Code-level control: the knob disarms the guard, 0 scrubbed.
        hg::set_off(true);
        let _ = hg::take_counts();
        let r = unwind();
        let c = hg::take_counts();
        hg::set_off(false);
        rows.check("control code-level a1_design:40", "disarmed_scrubbed_0", r.is_err() && c.0 == 0, &format!("{c:?}"));
        rows.finish(7);
    }

    // ---------------------------------------------------------------- O-6 (P-5)

    struct HeldClean;
    impl Drop for HeldClean {
        fn drop(&mut self) {
            guard_control_set(0);
            let _ = held_release();
        }
    }

    fn kat_dev_uploaded(ki: &KatIn) -> ExpDev {
        let dr: Vec<&[u128]> = ki.denoms.iter().map(|d| d.as_slice()).collect();
        let mut d = kat_dev(ki);
        d.kattn_all(&ki.q, &ki.k, &dr).expect("precondition: honest K-ATTN run");
        d
    }

    #[test]
    fn oracle_o6_class_audit_names_smax_all_and_codes() {
        let mut rows = Rows::new("o6");
        let _c = HeldClean;
        guard_control_set(0);
        held_release().expect("precondition: no workspace left over");
        let d = "design a1_design:41";
        let dq = "design a1_design:41 (kat.q, kat.k: past the brief, droppable)";
        let src = include_str!("../wit_dev.rs");
        let body = src.split("fn class_audit(").nth(1).and_then(|r| r.split("\n    }\n").next()).unwrap_or("");
        rows.check(d, "src_lists_kat.smax_all", body.contains("\"kat.smax_all\""), "");
        rows.check(dq, "src_lists_kat.q", body.contains("\"kat.q\""), "");
        rows.check(dq, "src_lists_kat.k", body.contains("\"kat.k\""), "");
        let c2 = d1::ExpCfg::attention(2).expect("cfg");
        let plain = ExpDev::with_cfg(2, 2, c2, &vec![B::from(0u64); 16]).expect("workspace");
        let n = plain.class_audit();
        rows.check("derived [D] base 6 names, d6469008 wit_dev.rs:1203-1210", "count_mode1_6", n == Ok(6), &format!("{n:?}"));
        plain.finish().expect("scrub");
        let ki = kat_inputs(3, 4, 2, 2, 11);
        let dr: Vec<&[u128]> = ki.denoms.iter().map(|d| d.as_slice()).collect();
        let mut ws = kat_dev(&ki);
        let n = ws.class_audit();
        rows.check("derived [D] 6 + 6 kat + smax_all", "count_kattn_before_upload_13", n == Ok(13), &format!("{n:?}"));
        ws.kattn_all(&ki.q, &ki.k, &dr).expect("precondition: honest K-ATTN run");
        let n = ws.class_audit();
        rows.check("derived [D] 13 + q + k (droppable)", "count_kattn_after_upload_15", n == Ok(15), &format!("{n:?}"));
        let key = HeldKey::exp(5, 0);
        let r = held_install_keyed(key, ws);
        rows.check(d, "install_all_secret_ok", r.is_ok(), &format!("{r:?}"));
        held_release().expect("release");
        // Knob 1 plants a Class::Work slot: refused by name (the real slots are all Secret).
        guard_control_set(1);
        let t = held_install_keyed(key, kat_dev_uploaded(&ki)).err().unwrap_or_default();
        rows.check(d, "knob1_planted_work_slot_refused_by_name", t.contains("not Class::Secret") && t.contains("planted"), &t);
        rows.check(d, "knob1_nothing_held", !held_on(), "");
        // Code-level control: knob 2 turns the guard off, the slot gets in.
        guard_control_set(2);
        let r = held_install_keyed(key, kat_dev_uploaded(&ki));
        rows.check("control code-level a1_design:41", "knob2_guard_off_lets_it_in", r.is_ok() && held_on(), &format!("{r:?}"));
        guard_control_set(0);
        held_release().expect("release");
        rows.finish(10);
    }
}
