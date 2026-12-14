#![cfg(test)]
//! WX device exp witness tests (`gk_test`): the device witness against D1's
//! `build_head` and the port's `Fp8::dyadic` (other authors), the guard and the
//! named aborts. The 6 `#[test]` functions are pinned (`test_census`). gk_test is GF(p^2) only and
//! field_k3 excludes it: the D2H probe runs in the field_k3 build, the rest in gk_test.

#[cfg(all(feature = "cuda_kernels", any(feature = "gk_test", feature = "field_k3")))]
#[allow(dead_code, unused_imports)]
mod dev {
    use crate::gpu1to1::ak3::{Class, DevBuf, Stream};
    use crate::gpu1to1::wit_dev::*;
    use ark_ff::{Field, PrimeField};
    use zkml_reduction::cast_exact_ref::exp as d1;
    use zkml_reduction::cast_exact_ref::P;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::goldilocks::Goldilocks as B;

    /// The launch logs and D2H counters are process-wide: a test that switches a log or
    /// reads a counter delta holds the write side of `pool_iso` (every writer holds the read side).
    use crate::gpu1to1::ak3_mem::pool_iso;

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

    /// 1 head at `ns`: the device witness equals D1's `build_head`, and the
    /// port-value check refuses a changed exp cell (the check bites).
    fn one(ns: usize, nd: usize, seed: u64) {
        let c = if nd == 2 {
            d1::ExpCfg { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }
        } else {
            d1::ExpCfg::attention(nd).expect("cfg")
        };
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
        let st = Stream::compute();
        let (dx, de) = (DevBuf::<u64>::upload_on(&x, Class::Work, st).unwrap(), DevBuf::<u64>::upload_on(&e, Class::Work, st).unwrap());
        let mut d = ExpDev::with_cfg(ns, nd, c, &mask).expect("device workspace");
        let (ew, dn) = d.head_ptrs(dx.ptr(), de.ptr(), &denom).expect("device witness");
        let hd = &ew.heads[0];
        assert_eq!(hd.blocks.len(), hw.blocks.len());
        let smax: Vec<B> = hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect();
        assert_eq!(hd.smax, smax, "smax");
        for (b, (dw, rw)) in hd.blocks.iter().zip(&hw.blocks).enumerate() {
            assert_eq!(dw.lo, rw.lo, "block {b} lo");
            assert_eq!(dw.hi, rw.hi, "block {b} hi");
            assert_eq!(dw.att, rw.att, "block {b} att");
            let a: Vec<B> = rw.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect();
            let bz: Vec<B> = rw.hi.iter().map(|&i| B::from((i == 0) as u64)).collect();
            assert_eq!(dw.a, a, "block {b} a");
            assert_eq!(dw.bz, bz, "block {b} bz");
            assert_eq!(dn[b], rw.denom, "block {b} D");
        }
        // The handoff ops read the same stack (head 0 live): slots, e, copy, MLE.
        d.live = Some(0);
        for (b, rw) in hw.blocks.iter().enumerate() {
            let n = rw.lo.len();
            let blk = rw.blk;
            let mm: Vec<u64> = (0..n).map(|x| ((x & ((1 << blk.nc) - 1)) > blk.row_lo + (x >> blk.nc)) as u64).collect();
            let mut tabs: Vec<_> = (0..7).map(|_| d.eng.tab(n).expect("tab")).collect();
            let o: [*mut u64; 7] = std::array::from_fn(|i| tabs[i].buf.ptr_mut());
            d.fill_slots(0, b, o).expect("fill slots");
            let want: [Vec<u64>; 7] = [
                mm.iter().map(|&m| 1 - m).collect(),
                rw.lo.iter().map(|&i| tab.t[i as usize]).collect(),
                rw.hi.iter().map(|&i| (i == 0) as u64).collect(),
                rw.att.clone(),
                rw.lo.clone(),
                rw.hi.clone(),
                mm.clone(),
            ];
            for (k, t) in tabs.iter().enumerate() {
                let got = d.eng.download(t).expect("download");
                assert!(got.iter().zip(&want[k]).all(|(g, &w)| *g == [w, 0, 0]), "block {b} slot {k}");
            }
            let e = d.e_buf(0, b).expect("e").download_on(d.s).expect("e down");
            let ew: Vec<u64> = (0..n).map(|x| if mm[x] == 0 && rw.hi[x] == 0 { tab.t[rw.lo[x] as usize] } else { 0 }).collect();
            assert_eq!(e, ew, "block {b} e");
            let cp = d.col_copy(0, b, 1).expect("copy").download_on(d.s).expect("copy down");
            assert_eq!(cp, rw.hi, "block {b} copy");
            if b == 0 {
                // Control: sticky err survives col_copy and next boundary check refuses.
                d.test_force_err(0x10).expect("force err");
                let _ = d.col_copy(0, 0, 1).expect("col_copy skips per-copy check");
                let e_chk = d.check_err().err().expect("boundary check must refuse forced err");
                assert!(e_chk.contains("0x10"), "boundary check lost err: {e_chk}");
                let e_buf = d.e_buf(0, 0).err().expect("e_buf check must refuse forced err");
                assert!(e_buf.contains("0x10"), "e_buf lost err: {e_buf}");
                d.test_force_err(0).expect("clear forced err");
            }
            #[cfg(feature = "field_k3")]
            {
                use zkml_reduction::fasr_next::field::ChallengeField;
                type E = zkml_reduction::goldilocks::Ext;
                let z: Vec<E> = (0..blk.nr + blk.nc)
                    .map(|_| E::from_coords(&[B::from(g.below(P)), B::from(g.below(P)), B::from(g.below(P))][..E::DEGREE]).unwrap())
                    .collect();
                let got = d.mle::<E>(0, b, 2, &z).expect("mle");
                let want = crate::gpu1to1::ak3_layer::dev_mle_base::<E>(&d.eng, &rw.att, &z).expect("mle ref");
                assert_eq!(got, want, "block {b} mle of att");
            }
        }
        // The check bites: one changed port value, one changed D.
        let mut e2 = e.clone();
        let k = (s * s / 2) | 1;
        e2[k] ^= 1;
        let de2 = DevBuf::<u64>::upload_on(&e2, Class::Work, st).unwrap();
        let err = d.head_ptrs(dx.ptr(), de2.ptr(), &denom).err().expect("a changed port value is refused");
        assert!(err.contains("0x80"), "{err}");
        let mut bad = denom.clone();
        bad[1] += 1;
        assert!(d.head_ptrs(dx.ptr(), de.ptr(), &bad).is_err(), "a changed D is refused");
        d.finish().expect("scrub");
        held_abort_case(ns, nd, c, &mask, dx.ptr(), de.ptr(), &denom);
        a3_bit_abort_case(ns, nd, c, &mask, &x, de.ptr(), &denom);
        eprintln!("WX_EXP_TWIN ns={ns} nd={nd} equal_to_d1_reference=1");
    }

    /// Mode 1: an A3 bit (a non-canonical score word) is a named abort, not
    /// an `Err` the caller could answer with the host path.
    fn a3_bit_abort_case(ns: usize, nd: usize, c: d1::ExpCfg, mask: &[B], x: &[u64], pe: *const u64, denom: &[u128]) {
        let mut x2 = x.to_vec();
        x2[x.len() / 2] = P;
        let dx2 = DevBuf::<u64>::upload_on(&x2, Class::Work, Stream::compute()).unwrap();
        let mut d = ExpDev::with_cfg(ns, nd, c, mask).expect("workspace");
        let t = d.head_raw(dx2.ptr(), pe, denom, None).err().expect("an A3 bit is an error");
        // Bit 128 (the port's exp differs) may come with bit 1, by shape.
        assert!(is_fatal(&t) && t.contains("device error word 0x"), "{t}");
        let t = werr(1);
        assert!(is_fatal(&t) && t.starts_with("device refusal") && t.contains("A3 bits"), "{t}");
        d.finish().expect("scrub");
        eprintln!("WX_A3_ABORT ns={ns} named_abort=1");
    }

    /// Held mode: a changed D is fatal by the fixed name in chunk 0 too (P-1; 2nd
    /// author to confirm); after a held chunk it is the named abort, never a fallback.
    fn held_abort_case(ns: usize, nd: usize, c: d1::ExpCfg, mask: &[B], px: *const u64, pe: *const u64, denom: &[u128]) {
        let mut bad = denom.to_vec();
        bad[0] += 1;
        let mut d = ExpDev::with_cfg(ns, nd, c, mask).expect("workspace").held();
        assert!(d.fallback_ok());
        let e = d.head_raw(px, pe, &bad, None).err().expect("a changed D is an error in chunk 0");
        assert!(is_fatal(&e) && e.contains(DEN_MISMATCH), "{e}");
        d.head_raw(px, pe, denom, None).expect("a good head after the refusal");
        d.chunk_end();
        assert!(!d.fallback_ok(), "no host fallback after a held chunk");
        let t = d.head_raw(px, pe, &bad, None).err().expect("a device error after a held chunk");
        assert!(is_fatal(&t) && t.starts_with(HELD_ABORT) && t.contains(DEN_MISMATCH), "{t}");
        d.finish().expect("scrub");
        eprintln!("WX_HELD_ABORT ns={ns} named_abort=1");
    }

    /// The v value of an E4M3 code x 2^9 (the port's `Fp8::dyadic`).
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

    /// K-ATTN mode: 1 call for `heads` heads; smax, D and every stack column
    /// equal D1's `build_head` (which the s2a3 path equals, see `one`); the
    /// handoff ops read per-head offsets; a refusal and a wrong D are errors.
    fn kat_one(ns: usize, heads: usize, kv: usize, chunk: usize, seed: u64) {
        let chunk = if chunk == 0 { KAT_CHUNK_HEADS } else { chunk };
        let nd = 6;
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(seed);
        let regime = |m: usize| [(6u64, 8u64), (4, 10), (0, 15), (0, 3), (12, 15)][m % 5];
        let mut q = vec![0u8; heads * s * kd];
        let mut k = vec![0u8; kv * s * kd];
        for (i, x) in q.iter_mut().enumerate() {
            let (a, b) = regime(i / (s * kd));
            *x = code(&mut g, a, b);
        }
        for (i, x) in k.iter_mut().enumerate() {
            let (a, b) = regime(i / (s * kd) + 2);
            *x = code(&mut g, a, b);
        }
        let mut refs = Vec::new();
        for h in 0..heads {
            let gq = h / (heads / kv);
            let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
            let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
            refs.push(d1::build_head(&sh, &tab, ns, &sc).expect("D1"));
        }
        let denoms: Vec<Vec<u128>> =
            refs.iter().map(|hw| hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()).collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace").held();
        assert!(d.is_kattn());
        let out = d.kattn_all(&q, &k, &dr).expect("kattn witness");
        assert!(!d.fallback_ok(), "a held chunk is done");
        for (h, (hw, (ew, dn))) in refs.iter().zip(&out).enumerate() {
            let smax: Vec<B> = hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect();
            assert_eq!(ew.heads[0].smax, smax, "head {h} smax");
            for (b, rw) in hw.blocks.iter().enumerate() {
                assert_eq!(dn[b], rw.denom, "head {h} block {b} D");
                for (kk, want) in [(0usize, &rw.lo), (1, &rw.hi), (2, &rw.att)] {
                    let got = d.col_copy(h, b, kk).expect("copy").download_on(d.s).expect("down");
                    assert_eq!(&got, want, "head {h} block {b} column {kk}");
                }
                let n = rw.lo.len();
                let blk = rw.blk;
                let e = d.e_buf(h, b).expect("e").download_on(d.s).expect("e down");
                let ew: Vec<u64> = (0..n)
                    .map(|x| {
                        let m = (x & ((1 << blk.nc) - 1)) > blk.row_lo + (x >> blk.nc);
                        if !m && rw.hi[x] == 0 { tab.t[rw.lo[x] as usize] } else { 0 }
                    })
                    .collect();
                assert_eq!(e, ew, "head {h} block {b} e");
            }
        }
        // Not held (no C2'): the host columns equal D1's, with A and Bz.
        let mut d2 = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace");
        assert!(!d2.is_held() && d2.fallback_ok());
        let host = d2.kattn_all(&q, &k, &dr).expect("kattn host columns");
        assert!(d2.fallback_ok(), "no held chunk");
        for (h, (hw, (ew, _))) in refs.iter().zip(&host).enumerate() {
            for (b, (dw, rw)) in ew.heads[0].blocks.iter().zip(&hw.blocks).enumerate() {
                assert_eq!((&dw.lo, &dw.hi, &dw.att), (&rw.lo, &rw.hi, &rw.att), "host head {h} block {b}");
                let a: Vec<B> = rw.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect();
                let bz: Vec<B> = rw.hi.iter().map(|&i| B::from((i == 0) as u64)).collect();
                assert_eq!((&dw.a, &dw.bz), (&a, &bz), "host head {h} block {b} a, bz");
            }
        }
        d2.finish().expect("scrub");
        let mut bad = denoms.clone();
        bad[heads - 1][0] += 1;
        let dbad: Vec<&[u128]> = bad.iter().map(|d| d.as_slice()).collect();
        let t = d.kattn_all(&q, &k, &dbad).err().expect("a changed D is a named refusal");
        assert!(is_fatal(&t) && t.starts_with("device refusal") && t.contains("error word 0x100"), "{t}");
        assert!(!t.contains("device D"), "the refusal prints no device value: {t}");
        let mut bad = denoms.clone();
        bad[0][0] += 1u128 << 64;
        let dbad: Vec<&[u128]> = bad.iter().map(|d| d.as_slice()).collect();
        let t = d.kattn_all(&q, &k, &dbad).err().expect("a high word is a named refusal");
        assert!(is_fatal(&t) && t.contains("error word 0x100"), "{t}");
        let mut q2 = q.clone();
        q2[s * kd / 2] = 0x7F;
        let t = d.kattn_all(&q2, &k, &dr).err().expect("a NaN code is a named refusal");
        assert!(is_fatal(&t) && t.starts_with("device refusal") && t.contains("refusal word 0x1"), "{t}");
        d.finish().expect("scrub");
        eprintln!("WX_KATTN_TWIN ns={ns} heads={heads} kv={kv} chunk={chunk} equal_to_d1_reference=1");
    }

    /// 1 score-tensor run for T-SC1 (the path that launches `k_score`): launch
    /// lists of `head_ptrs` for 1 shape and 1 secret seed.
    fn tsc1_score_run(ns: usize, nd: usize, seed: u64) -> Tsc1Rec {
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
        let st = Stream::compute();
        let (dx, de) = (DevBuf::<u64>::upload_on(&x, Class::Work, st).unwrap(), DevBuf::<u64>::upload_on(&e, Class::Work, st).unwrap());
        let mut d = ExpDev::with_cfg(ns, nd, c, &mask).expect("device workspace");
        tsc1_start().expect("log start");
        d.head_ptrs(dx.ptr(), de.ptr(), &denom).expect("device witness");
        let mut rec = tsc1_take().expect("take");
        if std::env::var_os("WX_MUT_SKIP_SCORE").is_some() {
            rec.wx = rec.wx.chunks(4).filter(|c| c[0] != 1).flatten().copied().collect();
        }
        rec
    }

    /// 1 K-ATTN proof-stage run for T-SC1: the launch lists of the witness, the
    /// WX-3 and WX-4 consumers of every block, and the scrub. `plant` adds a
    /// WX-4 launch when a secret code sum is odd (a secret-dependent launch).
    static SMAX_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn tsc1_run(ns: usize, heads: usize, kv: usize, chunk: usize, seed: u64, plant: bool) -> (Tsc1Rec, u64) {
        tsc1_run_with(ns, heads, kv, chunk, seed, plant, |d| d.held().with_smax_dev(false))
    }

    const UNNAMED_SECRET_COPY: &str = "unnamed Secret host copy";

    /// Named sites: (`// D2H-SITE <tag>` marker in wit_dev.rs, role, Secret, bytes per copy, calls).
    const NAMED_SITES: &[(&str, &str, bool, u64, u64)] = &[
        // kat_run: `self.err.download_on(self.s)`, refusal word (DevBuf<u32>, Class::Work; abort flag, host branch is abort-only); 2 from kattn_all + 2 from ensure
        ("kat_run_err", "kat_run refusal word (R-SC1; row CC-20, Class::Work)", false, 4, 4),
        // kattn_all: `t.smax.download_on(self.s)`, smax column (ScrubBuf, Class::Secret), heads/chunk copies
        ("kattn_smax", "kattn_all smax column", true, 128, 2),
        // dcmp_chunk: `self.err.download_on(self.s)`, err word, 1 per chunk
        ("dcmp_err", "dcmp_chunk refusal word (R-SC1; row CC-20, Class::Work)", false, 4, 2),
        // check: `self.err.download_on(self.s)`, err word, 1 per WX launch
        ("check_err", "check refusal word (R-SC1; row CC-20, Class::Work)", false, 4, 24),
    ];

    /// The wit_dev.rs line that ends with `// D2H-SITE <tag>`; exactly 1 line, or a panic by name.
    fn site_line(tag: &str) -> u32 {
        let want = format!("// D2H-SITE {tag}");
        let hits: Vec<usize> = include_str!("../wit_dev.rs").lines().enumerate().filter(|(_, l)| l.trim_end().ends_with(&want)).map(|(i, _)| i + 1).collect();
        assert_eq!(hits.len(), 1, "D2H-SITE marker {tag}: {} lines hold it", hits.len());
        hits[0] as u32
    }

    /// A D2H ledger by call site: (file, line, bytes per copy) -> calls, and the Secret-class
    /// copies by (file, line) -> calls.
    type SiteKey = (String, u32, u64);
    #[derive(Clone, PartialEq, Debug)]
    struct D2hLedger {
        all: std::collections::BTreeMap<SiteKey, u64>,
        secret: std::collections::BTreeMap<(String, u32), u64>,
    }

    fn ledger_now() -> D2hLedger {
        D2hLedger {
            all: crate::gpu1to1::ak3_mem::d2h_sites().into_iter().map(|((f, l, b), n)| ((f.to_string(), l, b), n)).collect(),
            secret: crate::gpu1to1::ak3_mem::secret_sites().into_iter().map(|((f, l), n)| ((f.to_string(), l), n)).collect(),
        }
    }

    fn ledger_delta(a: &D2hLedger, b: &D2hLedger) -> D2hLedger {
        D2hLedger {
            all: b.all.iter().filter_map(|(k, v)| { let d = v - a.all.get(k).copied().unwrap_or(0); (d > 0).then(|| (k.clone(), d)) }).collect(),
            secret: b.secret.iter().filter_map(|(k, v)| { let d = v - a.secret.get(k).copied().unwrap_or(0); (d > 0).then(|| (k.clone(), d)) }).collect(),
        }
    }

    const UNNAMED_PUBLIC_COPY: &str = "unnamed public host copy";
    const UNNAMED_D2H_SITE: &str = "unnamed D2H site";

    /// The R-284 ledger of a private held run, exact by call site: the Secret copies equal the
    /// named Secret sites, every site of the whole device-to-host ledger is a named one, and
    /// each named site holds its named count.
    fn named_d2h_ledger(got: &D2hLedger, named: &D2hLedger) -> Result<(), String> {
        if got.secret != named.secret {
            return Err(format!("{UNNAMED_SECRET_COPY}: secret sites {:?} != named {:?}", got.secret, named.secret));
        }
        if let Some(k) = got.all.keys().find(|k| !named.all.contains_key(*k)) {
            return Err(format!("{UNNAMED_D2H_SITE}: {}:{} {} B", k.0, k.1, k.2));
        }
        if got.all != named.all {
            return Err(format!("{UNNAMED_PUBLIC_COPY}: ledger {:?} != named {:?}", got.all, named.all));
        }
        Ok(())
    }

    fn tsc1_run_with(ns: usize, heads: usize, kv: usize, chunk: usize, seed: u64, plant: bool, hold: impl FnOnce(ExpDev) -> ExpDev) -> (Tsc1Rec, u64) {
        let nd = 6;
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(seed);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let denoms: Vec<Vec<u128>> = (0..heads)
            .map(|h| {
                let gq = h / (heads / kv);
                let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
                let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
                hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()
            })
            .collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        let odd = q.iter().map(|&x| x as u64).sum::<u64>() & 1;
        let d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace");
        let mut d = hold(d);
        tsc1_start().expect("log start");
        let out = d.kattn_all(&q, &k, &dr).expect("kattn witness");
        if SMAX_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
            let col = d.smax_all_probe().expect("smax column probe");
            assert_eq!(col.len(), heads * s, "smax column length");
            let mut nonzero = 0usize;
            for (h, o) in out.iter().enumerate() {
                let sm = &o.0.heads[0].smax;
                assert_eq!(sm.len(), s);
                for (i, b) in sm.iter().enumerate() {
                    assert_eq!(col[h * s + i], u64::from(zkml_reduction::fasr_next::field::canon(*b)), "smax column head {h} row {i}");
                    nonzero += usize::from(col[h * s + i] != 0);
                }
            }
            assert!(nonzero > 0, "smax column all zero: the probe checks nothing");
            // Smax slot cells: device copy equals the host column; a wrong size refuses.
            let cells = d.smax_cells_probe(heads * s).expect("smax cells probe");
            assert_eq!(cells, col, "smax slot cells differ from the host column");
            assert!(d.smax_cells_probe(heads * s * 2).is_err(), "smax slot of a wrong size must refuse");
            eprintln!("WX_SMAX_CELLS checked={} equal=1 refuse_wrong_size=1", cells.len());
            eprintln!("WX_SMAX_COL checked={} nonzero={nonzero}", col.len());
        }
        let blocks = d1::cover(ns, nd).expect("cover");
        for h in 0..out.len() {
            for (b, blk) in blocks.iter().enumerate() {
                let n = 1usize << (blk.nr + blk.nc);
                let mut tabs: Vec<_> = (0..7).map(|_| d.eng.tab(n).expect("tab")).collect();
                let o: [*mut u64; 7] = std::array::from_fn(|i| tabs[i].buf.ptr_mut());
                d.fill_slots(h, b, o).expect("WX-3 slots");
                d.e_buf(h, b).expect("WX-4 e");
                if plant && odd == 1 {
                    d.e_buf(h, b).expect("planted WX-4 launch");
                }
            }
        }
        d.finish().expect("scrub");
        let mut rec = tsc1_take().expect("take");
        // Control knob (test harness only): drop the k_score records, as a skipped launch would.
        if std::env::var_os("WX_MUT_SKIP_SCORE").is_some() {
            rec.wx = rec.wx.chunks(4).filter(|c| c[0] != 1).flatten().copied().collect();
        }
        (rec, odd)
    }

    /// T-SC1 on the K-ATTN path: 2 secret sets of 1 shape give equal launch
    /// lists (WX-3, WX-4 and K-ATTN counts > 0), and a planted secret-dependent
    /// launch changes the hash (PG-4: equal lengths first).
    fn exp_tsc1_body() {
        let _g = pool_iso::hooks();
        let (ns, heads, kv, chunk) = (5usize, 4usize, 2usize, 4usize);
        let (mut odd_seed, mut even_seed) = (None, None);
        for seed in 21u64..60 {
            let mut g = Lcg(seed);
            let n = heads * (1usize << ns) * 64;
            let sum = (0..n).map(|_| code(&mut g, 0, 15) as u64).sum::<u64>() & 1;
            if sum == 1 { odd_seed.get_or_insert(seed); } else { even_seed.get_or_insert(seed); }
        }
        let (so, se) = (odd_seed.expect("an odd secret"), even_seed.expect("an even secret"));
        let (a, oa) = tsc1_run(ns, heads, kv, chunk, so, false);
        let (b, ob) = tsc1_run(ns, heads, kv, chunk, se, false);
        assert_ne!(oa, ob, "the 2 secret sets differ in the planted bit");
        assert!(!a.ak3.is_empty() && a.wx_count(3) > 0 && a.wx_count(4) > 0 && !a.kattn.is_empty(), "the logs are empty");
        assert!(a.kattn_count(5) > 0, "no k_pass2 launch in the log");
        // k_score runs on the score-tensor path (ExpDev::run via head_ptrs), not in the K-ATTN stage.
        let sc = |r: &Tsc1Rec| r.wx.chunks(4).filter(|c| c[0] == 1).map(|c| c.to_vec()).collect::<Vec<_>>();
        let (ra, rb) = (tsc1_score_run(5, 6, 3), tsc1_score_run(5, 6, 4));
        assert!(ra.wx_count(1) > 0 && rb.wx_count(1) > 0, "no k_score launch in the log: a {} b {}", ra.wx_count(1), rb.wx_count(1));
        assert_eq!(ra.wx.len(), rb.wx.len(), "PG-4: score-path WX list lengths");
        assert_eq!(ra, rb, "T-SC1: score-path launch lists differ between 2 secret sets");
        assert_eq!(sc(&ra), sc(&rb), "T-SC1: k_score launch lines (grid) differ between 2 secret sets");
        let rc = tsc1_score_run(4, 6, 3);
        assert_ne!(sc(&ra), sc(&rc), "control: another shape changes the k_score grid line");
        assert_eq!((a.ak3.len(), a.wx.len(), a.kattn.len()), (b.ak3.len(), b.wx.len(), b.kattn.len()), "PG-4 list lengths");
        assert_eq!(a, b, "T-SC1: launch lists differ between 2 secret sets");
        // Control: the planted launch (odd set only) changes count and hash.
        let (pa, _) = tsc1_run(ns, heads, kv, chunk, so, true);
        let (pb, _) = tsc1_run(ns, heads, kv, chunk, se, true);
        assert_ne!(pa.hash(), pb.hash(), "a planted secret-dependent launch must change the hash");
        assert_ne!(pa.wx_count(4), pb.wx_count(4), "the planted WX-4 launch is counted");
        eprintln!("WX_TSC1_SECRETS_PASS {}", a.line());
    }

    #[cfg(feature = "gk_test")]
    #[test]
    fn wx_exp_tsc1_secrets_equal_launches() {
        exp_tsc1_body()
    }

    /// The same claim in the build of record (field_k3, no gk_test): the body uses the
    /// production `ExpDev`, D1 and the launch logs only, no GF(p^2) twin.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_exp_tsc1_secrets_equal_launches_k3() {
        exp_tsc1_body();
        eprintln!("WX_TSC1_K3 test=exp field_k3=1");
    }

    /// T-SC1 for `k_av` (id 6), `k_pass2` (id 5) and their decode and pass-1
    /// neighbours on the wf attention path: 2 secret sets of fp8 codes of 1
    /// shape give equal K-ATTN launch lists and output sizes, different outputs.
    /// Controls: another shape and a planted extra launch change the list.
    fn attn_tsc1_body() {
        use crate::fp8::Fp8;
        use crate::gpu1to1::{kattn_ffi, wf};
        let _g = pool_iso::hooks();
        let run = |ns: usize, seed: u64| -> (Vec<u32>, (usize, usize, usize), u64) {
            let mut g = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let (heads, kv, dh) = (8usize, 2usize, 64usize);
            let s = 1usize << ns;
            let (e0, e1) = (3 + (seed % 4), 9 + (seed % 5));
            let mut mk = |n: usize| -> Vec<Fp8> {
                (0..n)
                    .map(|_| loop {
                        let x = g.next();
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
            // SAFETY: no pointers.
            assert_eq!(unsafe { kattn_ffi::kattn_launch_log(1) }, 0, "log start");
            let out = wf::hook_attn(&inp).expect("wf.attn device path");
            // SAFETY: a null `out` only counts; then `out` holds `n` words.
            let words = unsafe {
                kattn_ffi::kattn_launch_log(0);
                let n = kattn_ffi::kattn_launch_read(std::ptr::null_mut(), 0);
                assert!(n > 0, "empty K-ATTN launch log");
                let mut w = vec![0u32; n as usize];
                assert_eq!(kattn_ffi::kattn_launch_read(w.as_mut_ptr(), n as u32), n, "log read");
                w
            };
            let dig = out.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, (a, d)| {
                let h = a.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
                d.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
            });
            (words, (out.len(), out[0].0.len(), out[0].1.len()), dig)
        };
        // wf::tj_ptr caches the public tj table per shape in a process static (wf.rs:272-292):
        // the first call at a shape logs 1 k_tj build, later calls do not. Warm it first so
        // both secret sets run in the same cache state.
        let _warm = run(7, 0);
        let (a, b) = (run(7, 1), run(7, 2));
        let cnt = |w: &[u32], id: u32| w.chunks(5).filter(|c| c[0] == id).count();
        // The wf hook runs Outputs { stacks: false, av: true }: pass 2 needs stacks or packed
        // (kattn_api.cu p.p2), so k_pass2 is covered by the stacks-path pair below.
        assert!(cnt(&a.0, 6) > 0, "k_av {} not launched", cnt(&a.0, 6));
        assert_eq!(cnt(&a.0, 5), 0, "the wf path (no stacks) must not launch k_pass2");
        assert_eq!(a.1, b.1, "PG-4: output sizes differ between the 2 secret sets");
        assert_ne!(a.2, b.2, "the 2 secret sets must give different outputs");
        assert_eq!(a.0, b.0, "T-SC1: K-ATTN launch lists differ between 2 secret sets");
        // Controls.
        let c = run(6, 1);
        assert_ne!(a.0, c.0, "another shape must change the launch list");
        let mut planted = b.0.clone();
        planted.extend_from_slice(&[6, 1, 1, 128, 0]);
        assert_ne!(a.0, planted, "a planted extra k_av launch must change the list");
        // The stacks path (k_pass2 with k_av): 2 secret sets of 1 shape.
        let stk_run = |ns: u32, seed: u64| -> (Vec<u32>, usize, u64) {
            use crate::gpu1to1::k2::{Class, DevBuf, Stream};
            use crate::gpu1to1::kattn::{Lens, Outputs, Ptrs, Shape, run, tj_from_tab, ws_bytes};
            use crate::gpu1to1::{kattn_ffi, kattn_ffi as ffi};
            let c = d1::ExpCfg::attention(6).expect("cfg");
            let tab = zkml_reduction::skel::tab_exp(c).expect("TabExp");
            let rs = d1::ExpShape::new(c, 6, tab.lb).expect("shape");
            let (heads, kv) = (8u32, 2u32);
            let sh = Shape::new(ns, heads, kv, &rs, 9).expect("kattn shape");
            let (s, kd) = (1usize << ns, ffi::DHEAD);
            let mut g = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut codes = |n: usize| -> Vec<u8> {
                (0..n).map(|_| loop { let x = (g.next() >> 7) as u8; if x & 0x7F != 0x7F { break x; } }).collect()
            };
            let (q, k, v) = (codes(heads as usize * s * kd), codes(kv as usize * s * kd), codes(kv as usize * s * kd));
            let st = Stream::compute();
            let up = |h: &[u8]| DevBuf::<u8>::upload_on(h, Class::Work, st).expect("upload");
            let (dq, dk, dv) = (up(&q), up(&k), up(&v));
            let dtab = DevBuf::<u64>::upload_on(&tab.t, Class::Work, st).expect("tab");
            let mut dtj = DevBuf::<u32>::zeroed_on(sh.tj_words(), Class::Work, st).expect("tj");
            let (nstk, nel) = sh.sizes().expect("sizes");
            let hs = heads as usize * s;
            let o = Outputs { stacks: true, av: true, smax_argf: true };
            let wsb = ws_bytes(&sh, o).expect("ws bytes");
            let mut ws = DevBuf::<u8>::zeroed_on(wsb as usize, Class::Work, st).expect("ws");
            let z64 = |n: usize| DevBuf::<u64>::zeroed_on(n, Class::Work, st).expect("buf");
            let (mut stk, mut ac, mut sm, mut den, mut avf) =
                (z64(heads as usize * nstk as usize), z64(heads as usize * nel as usize), z64(hs), z64(hs), z64(hs * kd));
            let mut pk = z64(heads as usize * nel as usize);
            let mut avi = DevBuf::<i64>::zeroed_on(hs * kd, Class::Work, st).expect("av_int");
            let mut af = DevBuf::<u32>::zeroed_on(hs, Class::Work, st).expect("argf");
            let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, st).expect("err");
            // SAFETY: every buffer has the length kattn.h names for `sh`.
            let words = unsafe {
                assert_eq!(kattn_ffi::kattn_launch_log(1), 0, "log start");
                tj_from_tab(&sh, dtab.ptr(), dtj.ptr_mut() as *mut u32, st.raw()).expect("tj");
                let p = Ptrs {
                    q_codes: dq.ptr() as *const u8,
                    k_codes: dk.ptr() as *const u8,
                    v_codes: dv.ptr() as *const u8,
                    tj: dtj.ptr() as *const u32,
                    ws: ws.ptr_mut() as *mut std::ffi::c_void,
                    ws_bytes: wsb,
                    stacks: stk.ptr_mut(),
                    acol: ac.ptr_mut(),
                    packed: pk.ptr_mut(),
                    smax_col: sm.ptr_mut(),
                    argf: af.ptr_mut() as *mut u32,
                    denoms: den.ptr_mut(),
                    av_int: avi.ptr_mut() as *mut i64,
                    av_field: avf.ptr_mut(),
                    err: err.ptr_mut() as *mut u32,
                    lens: Lens::least(&sh).expect("lens"),
                };
                run(&sh, ffi::ZERO_SLOT3, &p, st.raw()).expect("kattn run");
                st.sync().expect("sync");
                kattn_ffi::kattn_launch_log(0);
                let n = kattn_ffi::kattn_launch_read(std::ptr::null_mut(), 0);
                assert!(n > 0, "empty K-ATTN launch log");
                let mut w = vec![0u32; n as usize];
                assert_eq!(kattn_ffi::kattn_launch_read(w.as_mut_ptr(), n as u32), n, "log read");
                w
            };
            assert_eq!(err.download_on(st).unwrap(), vec![0u32], "refusal word");
            let stk = stk.download_on(st).unwrap();
            let dig = stk.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x).wrapping_mul(0x100000001b3));
            (words, stk.len(), dig)
        };
        let (sa, sb) = (stk_run(6, 1), stk_run(6, 2));
        assert!(cnt(&sa.0, 5) > 0 && cnt(&sa.0, 6) > 0, "stacks path: k_pass2 {} or k_av {} not launched", cnt(&sa.0, 5), cnt(&sa.0, 6));
        assert_eq!(sa.1, sb.1, "PG-4: stack sizes differ between the 2 secret sets");
        assert_ne!(sa.2, sb.2, "the 2 secret sets must give different stacks");
        assert_eq!(sa.0, sb.0, "T-SC1: stacks-path launch lists differ between 2 secret sets");
        let sc = stk_run(5, 1);
        assert_ne!(sa.0, sc.0, "another shape must change the stacks-path launch list");
        let mut sp = sb.0.clone();
        sp.extend_from_slice(&[5, 1, 1, 128, 0]);
        assert_ne!(sa.0, sp, "a planted extra k_pass2 launch must change the list");
        eprintln!(
            "WX_ATTN_TSC1_PASS launches={} kp2={} kav={} sizes={:?} stacks_launches={} stacks_kp2={} digests_differ=1",
            a.0.len() / 5,
            cnt(&sa.0, 5),
            cnt(&a.0, 6),
            a.1,
            sa.0.len() / 5,
            cnt(&sa.0, 5)
        );
    }

    #[cfg(feature = "gk_test")]
    #[test]
    fn wx_attn_tsc1_secrets_equal_launches() {
        attn_tsc1_body()
    }

    /// The same claim in the build of record (field_k3, no gk_test).
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_attn_tsc1_secrets_equal_launches_k3() {
        attn_tsc1_body();
        eprintln!("WX_TSC1_K3 test=attn field_k3=1");
    }

    #[cfg(feature = "gk_test")]
    #[test]
    fn wx_exp_kattn_equals_d1() {
        // chunk 0 is the production size (8 heads, clamped to the shape).
        for (ns, heads, kv, chunk, seed) in
            [(2usize, 2usize, 1usize, 0usize, 11u64), (3, 4, 2, 2, 12), (5, 4, 2, 4, 13), (7, 8, 2, 4, 14), (9, 2, 1, 2, 15), (6, 8, 2, 8, 16)]
        {
            kat_one(ns, heads, kv, chunk, seed);
        }
        eprintln!("WX_KATTN_TWIN_PASS");
    }

    /// The K-ATTN equality and its named refusals in the build of record
    /// (field_k3, no gk_test): a changed D and a D with a high word are both
    /// refused by name (k_dcmp E_DEN), so a compare that drops the high word fails.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_exp_kattn_equals_d1_k3() {
        for (ns, heads, kv, chunk, seed) in [(2usize, 2usize, 1usize, 0usize, 11u64), (3, 4, 2, 2, 12)] {
            kat_one(ns, heads, kv, chunk, seed);
        }
        eprintln!("WX_KATTN_TWIN_PASS_K3 field_k3=1");
    }

    /// L1: the non-held host path (Secret stacks and smax to the host) is refused
    /// by name under every private profile and runs under open. R-201: the guard
    /// is `host_path_gate` in the 3 leaves; the runtime test fails without it.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn wx_nonheld_host_path_gate_by_name() {
        let mut refused = 0;
        for p in PRIV3 {
            let e = host_path_gate_at(p).expect_err("private: refused");
            assert!(e.starts_with(HOST_COLS_REFUSAL) && e.contains(p.name()), "{e}");
            refused += 1;
        }
        assert_eq!(refused, 3);
        assert!(host_path_gate_at(zkml_verifier::profile::Profile::Open).is_ok(), "control: open runs it");
        let src = include_str!("../wit_dev.rs");
        for leaf in ["fn head_ptrs(", "fn host_cols(", "fn kattn_all_raw("] {
            let body = src.split(leaf).nth(1).and_then(|r| r.split("\n    }\n").next()).expect("leaf body");
            assert!(body.contains("host_path_gate()?"), "{leaf} lost its gate");
        }
    }

    /// L1 at runtime: a non-held K-ATTN call under a private profile refuses by
    /// name before any Secret copy; the same call under open does not refuse.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_nonheld_host_path_refused_under_private_runtime() {
        use crate::gpu1to1::ak3_mem::secret_d2h_count;
        let _g = pool_iso::hooks();
        let (ns, heads, kv, chunk, nd) = (2usize, 2usize, 1usize, 2usize, 6usize);
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let s = 1usize << ns;
        let q = vec![0u8; heads * s * 64];
        let k = vec![0u8; kv * s * 64];
        let den = vec![0u128; s];
        let dr: Vec<&[u128]> = (0..heads).map(|_| den.as_slice()).collect();
        let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace");
        assert!(!d.is_held());
        let mut tried = 0;
        for p in PRIV3 {
            let _o = zkml_reduction::privacy_profile::ProfileOverride::on(p);
            let b0 = secret_d2h_count();
            let e = d.kattn_all(&q, &k, &dr).err().expect("private non-held: refused");
            assert!(e.starts_with(HOST_COLS_REFUSAL) && e.contains(p.name()), "{e}");
            assert_eq!(secret_d2h_count(), b0, "no Secret copy before the refusal");
            tried += 1;
        }
        assert_eq!(tried, 3);
        let e = d.kattn_all(&q, &k, &dr).err().unwrap_or_default();
        assert!(!e.contains(HOST_COLS_REFUSAL), "control: open is not refused by the gate: {e}");
        let _ = d.finish();
        eprintln!("WX_NONHELD_REFUSED_PASS profiles={tried}");
    }

    struct ControlOff;
    impl Drop for ControlOff {
        fn drop(&mut self) {
            guard_control_set(0);
            let _ = held_release();
        }
    }

    fn small_dev() -> ExpDev {
        let c = d1::ExpCfg::attention(2).expect("cfg");
        let mask = vec![B::from(0u64); 16];
        ExpDev::with_cfg(2, 2, c, &mask).expect("workspace").held().with_smax_dev(false)
    }

    /// R-295 control: no held workspace (or another layer's) refuses by name, no
    /// host fallback; the same call passes on an installed workspace.
    #[cfg(any(feature = "gk_test", feature = "field_k3"))]
    #[test]
    fn wx_held_missing_workspace_refuses_by_name() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        assert!(!held_on(), "a clean start");
        let e = with_held_keyed(HeldKey::exp(7, 0), |_| Ok(())).err().expect("no workspace: refused");
        assert!(e.contains(HELD_ABORT) && e.contains("no held exp witness"), "{e}");
        held_install_keyed(HeldKey::exp(7, 0), small_dev()).expect("install");
        let e = with_held_keyed(HeldKey::exp(8, 0), |_| Ok(())).err().expect("other layer refused");
        assert!(e.contains(HELD_ABORT), "{e}");
        assert_eq!(with_held_keyed(HeldKey::exp(7, 0), |_| Ok(5u32)), Ok(5), "control: the holder passes");
        assert!(held_release_layer(7).expect("release"));
        let e = with_held_keyed(HeldKey::exp(7, 0), |_| Ok(())).err().expect("released: refused");
        assert!(e.contains("no held exp witness"), "{e}");
        eprintln!("WX_HELD_MISSING_REFUSED_PASS");
    }

    /// The layer end scrubs before it frees: `finish` returns the scrub
    /// read-back, so `Ok(true)` is a passed scrub and the workspace is gone.
    #[cfg(any(feature = "gk_test", feature = "field_k3"))]
    #[test]
    fn wx_held_release_layer_scrubs_then_frees() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        held_install_keyed(HeldKey::exp(3, 0), small_dev()).expect("install");
        assert!(held_on());
        assert!(!held_release_layer(4).expect("other layer"), "another layer leaves it held");
        assert!(held_on(), "control: still held");
        assert_eq!(held_release_layer(3), Ok(true), "scrubbed and freed");
        assert!(!held_on(), "freed");
        assert_eq!(held_release_layer(3), Ok(false), "second release holds nothing");
        eprintln!("WX_HELD_RELEASE_SCRUB_PASS");
    }

    /// R-201 guard of the held exp workspace: slot buffers are `Class::Secret`,
    /// keyed by (layer, kind, instance), cleared at layer end. Removing the
    /// guard (control 2) lets the planted `Class::Work` slot in, so this fails.
    #[cfg(any(feature = "gk_test", feature = "field_k3"))]
    #[test]
    fn wx_held_guard_secret_keyed() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        assert!(!held_on(), "no workspace left over");
        let k1 = HeldKey::exp(1, 0);
        let n = held_install_keyed(k1, small_dev()).expect("Secret slots install");
        assert!(n >= 6, "slot buffers checked: {n}");
        let t = held_install_keyed(HeldKey::exp(2, 0), small_dev()).err().expect("layer 1 not cleared");
        assert!(t.contains("not cleared at layer end"), "{t}");
        let t = with_held_keyed(HeldKey::exp(1, 1), |_| Ok(())).err().expect("other instance refused");
        assert!(t.contains("is not"), "{t}");
        with_held_keyed(k1, |d| d.class_audit().map(|_| ())).expect("own key");
        assert!(!held_release_layer(2).expect("other layer"), "layer 2 holds nothing");
        assert!(held_on());
        assert!(held_release_layer(1).expect("layer end"), "layer 1 cleared");
        assert!(!held_on());
        // Planted Class::Work slot: the guard refuses it by name.
        guard_control_set(1);
        let t = held_install_keyed(k1, small_dev()).err().expect("Work slot refused");
        assert!(t.contains("not Class::Secret") && t.contains("planted"), "{t}");
        assert!(!held_on());
        // Control: with the guard off the same slot gets in (the test fails then).
        guard_control_set(2);
        held_install_keyed(k1, small_dev()).expect("guard off lets it in");
        assert!(held_on());
        eprintln!("WX_HELD_GUARD_PASS");
    }

    /// x2 order: layer 1's P2 installs while layer 0's workspace is dead. The P2 end of
    /// a non-kept layer scrubs it (no "not cleared at layer end"); the last and a kept
    /// layer keep theirs for P4.
    #[cfg(all(feature = "field_k3", feature = "skel"))]
    #[test]
    fn wx_held_p2_end_clears_nonkept_layer() {
        use crate::skel::full::p2_end_held;
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        assert!(!held_on(), "no workspace left over");
        held_install_keyed(HeldKey::exp(0, 0), small_dev()).expect("layer 0 install");
        assert!(p2_end_held(0, false, false), "layer 0 not kept: released");
        assert!(!held_on());
        held_install_keyed(HeldKey::exp(1, 0), small_dev()).expect("layer 1 installs after layer 0 end");
        assert!(!p2_end_held(1, true, false), "last layer keeps its workspace for P4");
        assert!(!p2_end_held(1, false, true), "kept layer keeps its workspace");
        assert!(held_on());
        let t = held_install_keyed(HeldKey::exp(2, 0), small_dev()).err().expect("guard stays");
        assert!(t.contains("not cleared at layer end"), "{t}");
        assert!(held_release_layer(1).expect("end"));
        eprintln!("WX_HELD_P2END_PASS");
    }

    const PRIV3: [zkml_verifier::profile::Profile; 3] = [
        zkml_verifier::profile::Profile::PrivateWeights,
        zkml_verifier::profile::Profile::PrivatePrompt,
        zkml_verifier::profile::Profile::PrivatePromptOpen,
    ];

    /// Gap g1: the T-SC1 refusal of `ExpDev::new` and `new_kattn` holds by name
    /// while T_SC1_RECORDED is false, and after the flip only a LIFTED row of
    /// ZKML_WIT_DEV opens a private profile (R-201 guard of the lift).
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn wx_tsc1_refusal_holds_by_name_until_recorded_and_lifted() {
        use zkml_verifier::profile::Profile;
        let row = [("ZKML_WIT_DEV", "sha", "sigs")];
        let mut checked = 0;
        for p in PRIV3 {
            for mode in [1u8, 2] {
                let e = tsc1_gate_at(mode, false, p, &row).expect_err("unrecorded refuses even with a row");
                assert!(e.starts_with(&format!("ZKML_WIT_DEV={mode} {T_SC1_REFUSAL}: ")) && e.contains(p.name()), "{e}");
                let e = tsc1_gate_at(mode, true, p, &[]).expect_err("recorded, no row");
                assert!(e.starts_with(&format!("ZKML_WIT_DEV={mode} refused: ")), "{e}");
                tsc1_gate_at(mode, true, p, &[("ZKML_WITDEV", "sha", "sigs")]).expect_err("a row of another flag lifts nothing");
                tsc1_gate_at(mode, true, p, &[("ZKML_WIT_DEV", "", "sigs")]).expect_err("no test sha");
                // P-2 (2nd author to confirm): mode 1 stays open-only after the lift.
                match mode {
                    1 => assert!(tsc1_gate_at(mode, true, p, &row).expect_err("mode 1 open-only").contains(MODE1_OPEN_ONLY)),
                    _ => assert!(tsc1_gate_at(mode, true, p, &row).is_ok()),
                }
                checked += 5;
            }
        }
        assert_eq!(checked, 30);
        assert!(tsc1_gate_at(1, false, Profile::Open, &[]).is_ok() && tsc1_gate_at(2, true, Profile::Open, &[]).is_ok());
        // The real entries, under each private profile.
        let cfg = zkml_reduction::wide_exp::WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 };
        let mut entries = 0;
        for p in PRIV3 {
            let _o = zkml_reduction::privacy_profile::ProfileOverride::on(p);
            let a = ExpDev::new(2, 2, &cfg, &vec![B::from(0u64); 16]).err();
            let b = ExpDev::new_kattn(2, 2, &cfg, 2, 2).err();
            for (mode, r) in [(1u8, a), (2u8, b)] {
                if !T_SC1_RECORDED {
                    let e = r.expect("unrecorded: the entry refuses");
                    assert!(e.starts_with(&format!("ZKML_WIT_DEV={mode} {T_SC1_REFUSAL}: ")) && e.contains(p.name()), "{e}");
                } else if mode == 1 {
                    let e = r.expect("mode 1 under a private profile: refused");
                    assert!(e.contains(MODE1_OPEN_ONLY) && e.contains(p.name()), "{e}");
                } else if let Some(e) = r {
                    assert!(!e.contains(T_SC1_REFUSAL) && !e.contains(&format!("ZKML_WIT_DEV={mode} refused:")), "{e}");
                }
                entries += 1;
            }
        }
        assert_eq!(entries, 6);
        eprintln!("WX_TSC1_GATE_PASS checked={checked} entries={entries} recorded={T_SC1_RECORDED}");
    }

    /// The flip and the `ZKML_WIT_DEV` row in `LIFTED` move together, and every
    /// `LIFTED` row names a unique flag, test sha, and SIGS row.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn wx_t_sc1_flip_and_lifted_row_move_together() {
        let l = crate::v4_route::LIFTED;
        let wit = l.iter().filter(|r| r.0 == "ZKML_WIT_DEV").count();
        assert_eq!(T_SC1_RECORDED, wit == 1, "T_SC1_RECORDED={T_SC1_RECORDED} but {wit} ZKML_WIT_DEV rows");
        let mut names: Vec<&str> = l.iter().map(|r| r.0).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), l.len(), "duplicate LIFTED flag: {l:?}");
        assert!(l.iter().all(|r| !r.0.is_empty() && !r.1.is_empty() && !r.2.is_empty()), "incomplete LIFTED row: {l:?}");
        eprintln!("WX_FLIP_ROW_PASS recorded={T_SC1_RECORDED} rows={}", l.len());
    }

    /// Gap g2: under a private profile the production hold makes heads/chunk named
    /// `Class::Secret` smax copies (smax stays host-side there) and the ledger equals
    /// the named list; each planted extra copy fails by name; the control reads 1.
    /// Unlifted it checks the refusal instead of passing silently.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_zero_secret_d2h_private() {
        use crate::gpu1to1::ak3_mem::secret_d2h_count;
        use zkml_verifier::profile::Profile;
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
        assert_eq!(zkml_reduction::privacy_profile::active(), Profile::PrivateWeights, "the probe runs under the private profile");
        if !T_SC1_RECORDED {
            let cfg = zkml_reduction::wide_exp::WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 };
            let e = ExpDev::new_kattn(2, 2, &cfg, 2, 2).err().expect("unlifted: refused");
            assert!(e.contains(T_SC1_REFUSAL), "{e}");
            eprintln!("WX_HELD_D2H_PRIVATE_NOT_LIFTED refusal={e}");
        }
        // Production hold (skel full exp_dev_hold): under private, ZKML_P2GPU is refused, so
        // smax stays on the host side (wit_dev.rs smax download, 1 copy per chunk).
        let (ns, heads, chunk) = (3usize, 4usize, 2usize);
        let (b0, (c0, y0)) = (secret_d2h_count(), crate::gpu1to1::ak3_mem::all_d2h_count());
        let s0 = ledger_now();
        let (rec, _) = tsc1_run_with(ns, heads, 2, chunk, 11, false, |d| crate::skel::full::exp_dev_hold(d, 0));
        let honest = secret_d2h_count() - b0;
        let got = ledger_delta(&s0, &ledger_now());
        assert!(!rec.wx.is_empty(), "no WX launches: the probe checks nothing");
        for (k, v) in &got.all { eprintln!("WX_SITE {}:{} bytes={} calls={v} secret={}", k.0, k.1, k.2, got.secret.get(&(k.0.clone(), k.1)).copied().unwrap_or(0)); }
        eprintln!("WX_NAMED_D2H_LEDGER secret_copies={honest} ledger={got:?}");
        // The named list at (ns, heads, chunk) = (3, 4, 2): one row per distinct site, with its role.
        let named_n = (heads / chunk) as u64;
        let secret_bytes = (8 * chunk * (1usize << ns)) as u64;
        let f = "src/gpu1to1/wit_dev.rs".to_string();
        let mut named = D2hLedger { all: Default::default(), secret: Default::default() };
        for (tag, role, secret, bytes, calls) in NAMED_SITES {
            let line = &site_line(tag);
            named.all.insert((f.clone(), *line, *bytes), *calls);
            if *secret { named.secret.insert((f.clone(), *line), *calls); }
            eprintln!("WX_NAMED_SITE wit_dev.rs:{line} {role} {} {bytes} B x{calls}", if *secret { "Secret" } else { "public" });
        }
        assert!(named_n > 0 && honest > 0 && !got.all.is_empty(), "count lines: named={named_n} secret_copies={honest}");
        assert_eq!(honest, named_n, "the Secret copies are heads/chunk smax copies of {secret_bytes} B");
        let sec_b: Vec<u64> = got.all.keys().filter(|k| got.secret.contains_key(&(k.0.clone(), k.1))).map(|k| k.2).collect();
        assert!(!sec_b.is_empty() && sec_b.iter().all(|&b| b == secret_bytes), "Secret copy bytes {sec_b:?} != {secret_bytes}");
        named_d2h_ledger(&got, &named).expect("honest run equals the named ledger");
        // (a) extra Secret copy at a new site (live): fails by name.
        let t = ledger_now();
        small_dev().plant_secret_d2h().expect("planted copy");
        let e = named_d2h_ledger(&ledger_delta(&s0, &ledger_now()), &named).expect_err("extra Secret copy must fail");
        assert!(e.contains(UNNAMED_SECRET_COPY), "{e}");
        let _ = t;
        // (b) extra public copy at a named site (synthetic count + 1): fails by name.
        let mut g = got.clone();
        let k = g.all.keys().find(|k| !got.secret.contains_key(&(k.0.clone(), k.1))).cloned().expect("a public site");
        *g.all.get_mut(&k).unwrap() += 1;
        let e = named_d2h_ledger(&g, &named).expect_err("extra public copy must fail");
        assert!(e.contains(UNNAMED_PUBLIC_COPY), "{e}");
        // (c) a 4 B copy at a new site (live, same size as the err word): fails as an unnamed site.
        let t = ledger_now();
        crate::gpu1to1::ak3_mem::note_d2h(4);
        let mut g3 = got.clone();
        for (k, v) in ledger_delta(&t, &ledger_now()).all { *g3.all.entry(k).or_insert(0) += v; }
        assert!(g3.all.len() == got.all.len() + 1, "the live raw copy is one new site");
        let e = named_d2h_ledger(&g3, &named).expect_err("new 4 B site must fail");
        assert!(e.contains(UNNAMED_D2H_SITE), "{e}");
        let mut g2 = got.clone();
        let pk = (f.clone(), u32::MAX, 4u64);
        assert!(!g2.all.contains_key(&pk), "planted site collides with a real site");
        g2.all.insert(pk, 1);
        let e = named_d2h_ledger(&g2, &named).expect_err("new 4 B site must fail");
        assert!(e.contains(UNNAMED_D2H_SITE), "{e}");
        let b1 = secret_d2h_count();
        assert_eq!(small_dev().plant_secret_d2h().expect("planted copy"), 4);
        assert_eq!(secret_d2h_count() - b1, 1, "private control: the planted copy reads 1");
        eprintln!("WX_HELD_D2H_PRIVATE_PASS honest={honest} wx_records={}", rec.wx.len() / 4);
    }

    /// D2H probe: the lifted held path makes 0 host copies of `Class::Secret`
    /// blocks (smax stays on the device, ZKML_SMAXDEV=1 only; the knob off keeps
    /// the 1 named download).
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_zero_secret_d2h() {
        use crate::gpu1to1::ak3_mem::secret_d2h_count;
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let b0 = secret_d2h_count();
        let _ = tsc1_run_with(3, 4, 2, 2, 11, false, |d| d.held().with_smax_dev(true));
        let honest = secret_d2h_count() - b0;
        assert_eq!(honest, 0, "{honest} Secret-class host copies on the held path");
        eprintln!("WX_HELD_D2H_PASS honest={honest}");
    }

    /// Positive control of the D2H probe: one planted copy alone reads 1.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_planted_d2h_counts_one() {
        use crate::gpu1to1::ak3_mem::secret_d2h_count;
        let _g = pool_iso::hooks();
        let d = small_dev();
        let b1 = secret_d2h_count();
        assert_eq!(d.plant_secret_d2h().expect("planted copy"), 4, "smax words");
        let planted = secret_d2h_count() - b1;
        assert_eq!(planted, 1, "the probe counts the planted copy");
        // R-284 ledger counter: 1 download_on copy and 1 k2 byte-path copy, both seen
        // with their bytes; it reads 0 if a site stops calling note_d2h.
        let (c0, y0) = crate::gpu1to1::ak3_mem::all_d2h_count();
        let n1 = d.plant_secret_d2h().expect("planted copy");
        let n2 = d.plant_k2_d2h().expect("planted k2 copy");
        let (c1, y1) = crate::gpu1to1::ak3_mem::all_d2h_count();
        assert_eq!(c1 - c0, 2, "all-D2H counter: calls of 2 planted copies");
        assert_eq!(y1 - y0, (8 * n1 + n2) as u64, "all-D2H counter: bytes of 2 planted copies");
        d.finish().expect("scrub");
        eprintln!("WX_HELD_PLANTED_PASS planted={planted}");
    }

    /// R-201 guard of the den D2H drop (A1 1b): the K-ATTN path makes 0 den
    /// downloads (2 per run, 1 per chunk, before the drop). Control: 1 planted
    /// den download reads 1, so the counter is live.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_smax_column_equals_host() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        SMAX_PROBE.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = std::panic::catch_unwind(|| tsc1_run(3, 4, 2, 2, 11, false));
        SMAX_PROBE.store(false, std::sync::atomic::Ordering::Relaxed);
        r.expect("tsc1 run with the smax column probe");
        eprintln!("WX_SMAX_COL_PASS");
    }

    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_den_copy_gone() {
        use crate::gpu1to1::wit_dev::DEN_D2H;
        use std::sync::atomic::Ordering::Relaxed;
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let c0 = DEN_D2H.load(Relaxed);
        let _ = tsc1_run(3, 4, 2, 2, 11, false);
        let honest = DEN_D2H.load(Relaxed) - c0;
        eprintln!("WX_DEN_D2H honest={honest}");
        assert_eq!(honest, 0, "{honest} den downloads on the K-ATTN path");
        let d = small_dev();
        let c1 = DEN_D2H.load(Relaxed);
        d.plant_den_d2h().expect("planted den copy");
        assert_eq!(DEN_D2H.load(Relaxed) - c1, 1, "den counter not live");
        d.finish().expect("scrub");
        eprintln!("WX_DEN_D2H_PASS");
    }

    #[cfg(feature = "gk_test")]
    #[test]
    fn wx_exp_device_witness_equals_d1() {
        for (ns, nd, seed) in [(2usize, 2usize, 1u64), (3, 4, 2), (5, 6, 3), (7, 6, 4), (9, 6, 5)] {
            one(ns, nd, seed);
        }
        eprintln!("WX_EXP_TWIN_PASS");
    }

    /// A1 F-4: the mode 1 twin in the field_k3 build of record (the same 5 shapes, its
    /// port-value and D refusals, the held abort and the A3-bit abort).
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_exp_device_witness_equals_d1_k3() {
        for (ns, nd, seed) in [(2usize, 2usize, 1u64), (3, 4, 2), (5, 6, 3), (7, 6, 4), (9, 6, 5)] {
            one(ns, nd, seed);
        }
        eprintln!("WX_EXP_TWIN_K3_PASS");
    }

    /// X0 on the held column (A1 smax step 3): the device sum-check reads the
    /// held `smax_all` (no host column) and equals the host `prove_smax` on the
    /// same column: rounds, final and chain state. Control: 1 perturbed host
    /// cell moves the host result off the device one.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_x0_equals_host_prove_smax() {
        use crate::gpu1to1::ak3::Eng;
        use crate::gpu1to1::ak3_layer::dev_smax;
        use zkml_reduction::fasr_next::exp::ExpLayer;
        use zkml_reduction::fasr_next::field::gl3::Gl3;
        use zkml_reduction::fasr_next::fs::{challenges, Blake3Chain, FsChain};
        use zkml_reduction::fasr_next::harness::exp_prove::{self, ExpWitness};
        use zkml_reduction::fasr_next::tags::SC_CLAIM_BATCH;
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let (ns, nd, heads, kv, chunk) = (3usize, 6usize, 4usize, 2usize, 2usize);
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(5);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let denoms: Vec<Vec<u128>> = (0..heads)
            .map(|h| {
                let gq = h / (heads / kv);
                let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
                let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
                hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()
            })
            .collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace").held().with_smax_dev(false);
        tsc1_start().expect("log start");
        let out = d.kattn_all(&q, &k, &dr).expect("kattn witness");
        let host = ExpWitness { heads: out.iter().map(|o| o.0.heads[0].clone()).collect() };
        let mut held = host.clone();
        for h in held.heads.iter_mut() {
            h.smax = Vec::new();
        }
        held_install_keyed(HeldKey::exp(0, 0), d).expect("install held");
        let ex = ExpLayer {
            log_s: ns,
            depth: nd,
            lb: 4,
            hb: 2,
            span: 5,
            frac: 3,
            max_d: 1 << 20,
            tab: (0..1u64 << 4).map(|j| B::from(64 - 3 * j)).collect(),
            d: vec![Vec::new(); heads],
        };
        let mk = || Blake3Chain::new(b"wx-x0", 0, 0x474C0307, &[7u8; 32]);
        let mut cr = mk();
        let rhos: Vec<Vec<Vec<Gl3>>> = (0..heads)
            .map(|_| ex.blocks().iter().map(|&(nr, nc, _)| challenges::<Gl3, _>(&mut cr, SC_CLAIM_BATCH, nr + nc)).collect())
            .collect();
        let col = exp_prove::smax_column(&ex, &host);
        assert!(col.iter().any(|x| canon(*x) != 0), "smax column all zero: the test checks nothing");
        let (hr, hf, hd) = {
            let mut ch = mk();
            let (r, f) = exp_prove::prove_smax(&ex, &col, &rhos, None, &mut ch);
            (r, f, ch.digest())
        };
        let eng = Eng::new().expect("engine");
        let (dr_, df, dd) = {
            let mut ch = mk();
            let (r, f) = dev_smax(&eng, &ex, &held, 0, &rhos, &mut ch).expect("device X0 on the held column");
            (r, f, ch.digest())
        };
        assert_eq!(dr_, hr, "X0 rounds differ");
        assert_eq!(df, hf, "X0 final differs");
        assert_eq!(dd, hd, "X0 chain state differs");
        // Control: 1 perturbed host cell must move the host result.
        let mut bad = col.clone();
        let j = bad.iter().position(|x| canon(*x) != 0).unwrap();
        bad[j] += B::from(1u64);
        let mut ch = mk();
        let (r2, f2) = exp_prove::prove_smax(&ex, &bad, &rhos, None, &mut ch);
        assert!(r2 != dr_ || f2 != df || ch.digest() != dd, "perturbed cell not seen: the equality checks nothing");
        let _ = tsc1_take();
        eprintln!("WX_X0_HELD_PASS rounds={} cells={}", dr_.len(), col.len());
    }

    /// F-2 (A1 row 16): the device-held arm of the exp prover (`dev_exp_head`,
    /// `dev_smax`, `commit_ys` on the K-ATTN stack) sends the messages of the
    /// host arm on D1's witness, on 2 equal seeded chains: honest, then 7 forger
    /// classes. The forgery tests on the composed verifier run the host arm; this
    /// equality carries their verdicts to the held arm. `Y_lo` from `lo + 1` is
    /// refused by name on the held arm. Control: 1 changed host cell moves the
    /// host messages off the held ones.
    #[cfg(feature = "field_k3")]
    #[test]
    fn ak3_exp_held_arm_equals_host() {
        use crate::gpu1to1::ak3::Eng;
        use crate::gpu1to1::ak3_layer::{commit_ys_roots_for_test, dev_exp_head, dev_smax};
        use zkml_reduction::fasr_next::cast_exact::CastClaim;
        use zkml_reduction::fasr_next::exp::ExpLayer;
        use zkml_reduction::fasr_next::field::gl3::Gl3;
        use zkml_reduction::fasr_next::fs::{challenges, Blake3Chain, FsChain};
        use zkml_reduction::fasr_next::harness::exp_prove::{ExpBlockWit, ExpWitness};
        use zkml_reduction::fasr_next::harness::{Cheat, ExpHeadWit, ExpOrder};
        use zkml_reduction::fasr_next::tags::{LS_BATCH, LS_ROOT, SC_CLAIM_BATCH};
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let (ns, nd, heads, kv, chunk) = (3usize, 6usize, 4usize, 2usize, 2usize);
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(11);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        // Host arm: D1's witness of the same scores (the separate reference).
        let refs: Vec<_> = (0..heads)
            .map(|h| {
                let gq = h / (heads / kv);
                let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
                d1::build_head(&sh, &tab, ns, &sc).expect("D1")
            })
            .collect();
        let host = ExpWitness {
            heads: refs
                .iter()
                .map(|hw| ExpHeadWit {
                    smax: hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect(),
                    blocks: hw
                        .blocks
                        .iter()
                        .map(|w| ExpBlockWit {
                            lo: w.lo.clone(),
                            hi: w.hi.clone(),
                            att: w.att.clone(),
                            a: w.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                            bz: w.hi.iter().map(|&i| B::from((i == 0) as u64)).collect(),
                        })
                        .collect(),
                })
                .collect(),
        };
        let blocks: Vec<(usize, usize, usize)> = refs[0].blocks.iter().map(|w| (w.blk.nr, w.blk.nc, w.blk.row_lo)).collect();
        let nb = blocks.len();
        assert!(nb >= 2, "the balanced split class needs 2 blocks, got {nb}");
        let ex = ExpLayer {
            log_s: ns,
            depth: nb - 1,
            lb: sh.lb,
            hb: sh.hb,
            span: sh.span,
            frac: c.frac_bits,
            max_d: 1 << 20,
            tab: zkml_reduction::skel::tab_exp_b(c).expect("table"),
            d: refs.iter().map(|hw| hw.blocks.iter().map(|w| w.denom.clone()).collect()).collect(),
        };
        assert_eq!(ex.blocks(), blocks, "the statement's blocks are D1's blocks");
        let denoms: Vec<Vec<u128>> =
            refs.iter().map(|hw| hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()).collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        // Held arm: a new K-ATTN workspace per run, installed under the layer key.
        let install = || -> ExpWitness {
            let _ = held_release();
            let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace").held().with_smax_dev(false);
            let out = d.kattn_all(&q, &k, &dr).expect("kattn witness");
            let mut w = ExpWitness { heads: out.iter().map(|o| o.0.heads[0].clone()).collect() };
            for h in w.heads.iter_mut() {
                h.smax = Vec::new();
            }
            held_install_keyed(HeldKey::exp(0, 0), d).expect("install held");
            w
        };
        let eng = Eng::new().expect("engine");
        let mk = || Blake3Chain::new(b"ak3-exp-held", 0, 0x474C0307, &[7u8; 32]);
        let mut cr = mk();
        let cl = CastClaim { r_out: challenges::<Gl3, _>(&mut cr, SC_CLAIM_BATCH, 2 * ns), y: Gl3::from(5u64) };
        let run = |ew: &ExpWitness, cheat: Cheat| -> Result<_, String> {
            let mut ch = mk();
            let (mut hs, mut rhos) = (Vec::new(), Vec::new());
            for h in 0..heads {
                let (hp, rh) = dev_exp_head(&eng, &ex, 0, h, &ew.heads[h], &cl, cheat, &mut ch, &mut |_, _, _| {})?;
                hs.push((hp.split, hp.blocks.into_iter().map(|b| (b.rounds, b.finals)).collect::<Vec<_>>()));
                rhos.push(rh);
            }
            let (x0r, x0f) = dev_smax(&eng, &ex, ew, 0, &rhos, &mut ch)?;
            let beta: Vec<Gl3> = challenges(&mut ch, LS_BATCH, 2 * heads * nb);
            let (ylo, yhi) = commit_ys_roots_for_test(&eng, &ex, ew, 0, &rhos, &beta, cheat, true)?;
            ch.absorb(LS_ROOT, &ylo);
            Ok((hs, x0r, x0f, ylo, yhi, ch.digest()))
        };
        let d0 = Cheat::default();
        let classes: Vec<(&str, Cheat)> = vec![
            ("honest", d0),
            ("Y_lo[3] + 1", Cheat { exp_y_add: Some((3, 1, false)), ..d0 }),
            ("Y_hi[0] + 1", Cheat { exp_y_add: Some((0, 1, true)), ..d0 }),
            ("Y_hi[1] + 1", Cheat { exp_y_add: Some((1, 1, true)), ..d0 }),
            ("split v_0 + 1", Cheat { exp_split_add: Some((1, 0, 1)), ..d0 }),
            ("split v_1 + 5 balanced", Cheat { exp_split_add: Some((1, 1, 5)), exp_split_balance: true, ..d0 }),
            ("row point before split", Cheat { exp_order: ExpOrder::RowPointBeforeSplit, ..d0 }),
            ("weight point = zero point", Cheat { exp_weight_zero: true, ..d0 }),
        ];
        let mut honest_host = None;
        for (name, cheat) in &classes {
            let held = install();
            assert!(held.heads.iter().all(|h| h.smax.is_empty() && h.blocks.iter().all(|b| b.lo.is_empty())), "{name}: the witness is not device-held");
            let dv = run(&held, *cheat).unwrap_or_else(|e| panic!("{name}: held arm: {e}"));
            let hv = run(&host, *cheat).unwrap_or_else(|e| panic!("{name}: host arm: {e}"));
            assert!(dv == hv, "{name}: the held arm and the host arm send different messages");
            match &honest_host {
                None => honest_host = Some(hv),
                Some(h0) => assert!(*h0 != hv, "{name}: the class changes no message: the arm checks nothing"),
            }
        }
        // The held arm has no index-shift forger path: refused by name.
        let held = install();
        let e = match run(&held, Cheat { exp_y_shift: true, ..d0 }) {
            Err(e) => e,
            Ok(_) => panic!("held arm with Y_lo from lo + 1: not refused"),
        };
        assert!(e.contains("a device-held witness has no forger paths"), "{e}");
        // Control: 1 changed host cell must move the host messages off the held ones.
        let held = install();
        let dv = run(&held, d0).expect("held arm");
        let mut bad = host.clone();
        bad.heads[0].blocks[0].att[0] ^= 1;
        let bv = run(&bad, d0).expect("host arm, 1 changed cell");
        assert!(bv != dv, "a changed att cell is not seen: the equality checks nothing");
        eprintln!("AK3_EXP_HELD_ARM_PASS classes={} refused_by_name=1 control_moved=1 heads={heads} blocks={nb}", classes.len());
    }

    /// Specialized constant-flow exp sumcheck (`dev_exp_head_fast`) and factored
    /// 3-column MLE (`mle_cols_fast`) match the generic path bit-for-bit on both
    /// held and host arms across all 5 block shapes (`nr == nc` and `nc == nr + 1`),
    /// with a 1-bit flip positive control.
    #[cfg(feature = "field_k3")]
    #[test]
    fn expf_fast_matches_generic_and_mle_cols_fast() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        use crate::gpu1to1::ak3::Eng;
        use crate::gpu1to1::ak3_layer::dev_exp_head;
        use zkml_reduction::fasr_next::cast_exact::CastClaim;
        use zkml_reduction::fasr_next::exp::ExpLayer;
        use zkml_reduction::fasr_next::field::gl3::Gl3;
        use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, challenges};
        use zkml_reduction::fasr_next::harness::exp_prove::{ExpBlockWit, ExpWitness};
        use zkml_reduction::fasr_next::harness::{Cheat, ExpHeadWit};
        use zkml_reduction::fasr_next::tags::SC_CLAIM_BATCH;
        let (ns, nd, heads, kv, chunk) = (6usize, 6usize, 4usize, 2usize, 2usize);
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(31);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let refs: Vec<_> = (0..heads)
            .map(|h| {
                let gq = h / (heads / kv);
                let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
                d1::build_head(&sh, &tab, ns, &sc).expect("D1")
            })
            .collect();
        let host = ExpWitness {
            heads: refs
                .iter()
                .map(|hw| ExpHeadWit {
                    smax: hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect(),
                    blocks: hw
                        .blocks
                        .iter()
                        .map(|w| ExpBlockWit {
                            lo: w.lo.clone(),
                            hi: w.hi.clone(),
                            att: w.att.clone(),
                            a: w.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                            bz: w.hi.iter().map(|&i| B::from((i == 0) as u64)).collect(),
                        })
                        .collect(),
                })
                .collect(),
        };
        let blocks: Vec<(usize, usize, usize)> = refs[0].blocks.iter().map(|w| (w.blk.nr, w.blk.nc, w.blk.row_lo)).collect();
        let nb = blocks.len();
        assert!(blocks.iter().all(|&(nr, nc, _)| nr >= 2 && nc >= 2), "all blocks must exercise expf fast path: {blocks:?}");
        let ex = ExpLayer {
            log_s: ns,
            depth: nb - 1,
            lb: sh.lb,
            hb: sh.hb,
            span: sh.span,
            frac: c.frac_bits,
            max_d: 1 << 20,
            tab: zkml_reduction::skel::tab_exp_b(c).expect("table"),
            d: refs.iter().map(|hw| hw.blocks.iter().map(|w| w.denom.clone()).collect()).collect(),
        };
        assert_eq!(ex.blocks(), blocks, "the statement's blocks are D1's blocks");
        let denoms: Vec<Vec<u128>> =
            refs.iter().map(|hw| hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()).collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        let _ = held_release();
        let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn ws").held().with_smax_dev(true);
        let out = d.kattn_all(&q, &k, &dr).expect("kattn witness");
        let mut held = ExpWitness { heads: out.iter().map(|o| o.0.heads[0].clone()).collect() };
        for h in held.heads.iter_mut() {
            h.smax = Vec::new();
        }
        // Check mle_cols_fast and mle_cols_batch_fast == mle_cols across all heads and blocks.
        let mut cm = Blake3Chain::new(b"expf-mle", 0, 0x474C0307, &[11u8; 32]);
        let mut batch_pts: Vec<(usize, usize, Vec<Gl3>)> = Vec::with_capacity(heads * nb);
        let mut batch_refs: Vec<Vec<Gl3>> = Vec::with_capacity(heads * nb);
        for h in 0..heads {
            for (b, &(nr, nc, _)) in blocks.iter().enumerate() {
                let pt: Vec<Gl3> = challenges(&mut cm, SC_CLAIM_BATCH, nr + nc);
                let ref_v = d.mle_cols::<Gl3>(h, b, &[0, 1, 2], &pt).expect("mle_cols ref");
                let fast_v = d.mle_cols_fast::<Gl3>(h, b, &[0, 1, 2], &pt).expect("mle_cols_fast");
                assert_eq!(fast_v, ref_v, "mle_cols_fast mismatch at head {h} block {b}");
                // Positive control: shifting the point must change the output.
                let mut bad_pt = pt.clone();
                bad_pt[0] += Gl3::from(1u64);
                let bad_v = d.mle_cols_fast::<Gl3>(h, b, &[0, 1, 2], &bad_pt).expect("mle_cols_fast bad");
                assert_ne!(bad_v, ref_v, "mle_cols_fast ignored point change at head {h} block {b}");
                batch_pts.push((h, b, pt));
                batch_refs.push(ref_v);
            }
        }
        let batch_items: Vec<(usize, usize, &[Gl3])> = batch_pts.iter().map(|(h, b, p)| (*h, *b, p.as_slice())).collect();
        let batch_got = d.mle_cols_batch_fast::<Gl3>(&batch_items).expect("mle_cols_batch_fast");
        assert_eq!(batch_got, batch_refs, "mle_cols_batch_fast mismatch");
        held_install_keyed(HeldKey::exp(0, 0), d).expect("install held");
        let eng = Eng::new().expect("engine");
        let mk = || Blake3Chain::new(b"expf-bit-eq", 0, 0x474C0307, &[13u8; 32]);
        let mut cr = mk();
        let cl = CastClaim { r_out: challenges::<Gl3, _>(&mut cr, SC_CLAIM_BATCH, 2 * ns), y: Gl3::from(7u64) };
        struct ExpfOffGuard(bool);
        impl Drop for ExpfOffGuard {
            fn drop(&mut self) {
                crate::gpu1to1::ak3_layer::set_expf_force_off_for_test(self.0);
            }
        }
        let run_all = |ew: &ExpWitness, ex_cur: &ExpLayer, cl_cur: &CastClaim<Gl3>, n_heads: usize, off: bool| -> Result<_, String> {
            let _reset = ExpfOffGuard(crate::gpu1to1::ak3_layer::set_expf_force_off_for_test(off));
            let mut ch = mk();
            let mut hs = Vec::new();
            let mut rhos = Vec::new();
            for h in 0..n_heads {
                let (hp, rh) = dev_exp_head(&eng, ex_cur, 0, h, &ew.heads[h], cl_cur, Cheat::default(), &mut ch, &mut |_, _, _| {})?;
                hs.push((hp.split, hp.blocks.into_iter().map(|b| (b.rounds, b.finals)).collect::<Vec<_>>()));
                rhos.push(rh);
            }
            Ok((hs, rhos, ch.digest()))
        };
        let fast_held = run_all(&held, &ex, &cl, heads, false).expect("fast held");
        let gen_held = run_all(&held, &ex, &cl, heads, true).expect("generic held");
        let fast_host = run_all(&host, &ex, &cl, heads, false).expect("fast host");
        let gen_host = run_all(&host, &ex, &cl, heads, true).expect("generic host");
        assert_eq!(fast_held, gen_held, "expf fast vs generic held mismatch");
        assert_eq!(fast_host, gen_host, "expf fast vs generic host mismatch");
        assert_eq!(fast_held, fast_host, "expf fast held vs host mismatch");
        // Positive control: flip 1 host cell, fast path must diverge.
        let mut bad = host.clone();
        bad.heads[0].blocks[1].att[0] ^= 1;
        let bad_fast = run_all(&bad, &ex, &cl, heads, false).expect("bad fast host");
        assert_ne!(bad_fast, fast_host, "expf fast ignored 1-bit witness flip");

        // Large-column case (ns=10, nc up to 10 => Ch >= 128 at j=1,2) exercises
        // k_exp_col_row_fold_eval<true,true/false> and <false,false> alongside small-fold.
        let (ns_l, nd_l, h_l) = (10usize, 6usize, 1usize);
        let s_l = 1usize << ns_l;
        let q_l: Vec<u8> = (0..s_l * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k_l: Vec<u8> = (0..s_l * kd).map(|_| code(&mut g, 0, 15)).collect();
        let qv_l: Vec<i64> = q_l.iter().map(|&x| v512(x)).collect();
        let kv_l: Vec<i64> = k_l.iter().map(|&x| v512(x)).collect();
        let sc_l: Vec<i64> = (0..s_l * s_l).map(|z| (0..kd).map(|di| qv_l[(z / s_l) * kd + di] * kv_l[(z % s_l) * kd + di]).sum()).collect();
        let ref_l = d1::build_head(&sh, &tab, ns_l, &sc_l).expect("D1 large");
        let host_l = ExpWitness {
            heads: vec![ExpHeadWit {
                smax: ref_l.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect(),
                blocks: ref_l
                    .blocks
                    .iter()
                    .map(|w| ExpBlockWit {
                        lo: w.lo.clone(),
                        hi: w.hi.clone(),
                        att: w.att.clone(),
                        a: w.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                        bz: w.hi.iter().map(|&i| B::from((i == 0) as u64)).collect(),
                    })
                    .collect(),
            }],
        };
        let blocks_l: Vec<(usize, usize, usize)> = ref_l.blocks.iter().map(|w| (w.blk.nr, w.blk.nc, w.blk.row_lo)).collect();
        assert!(blocks_l.iter().any(|&(_, nc, _)| nc >= 10), "large case must reach nc>=10: {blocks_l:?}");
        let ex_l = ExpLayer {
            log_s: ns_l,
            depth: blocks_l.len() - 1,
            lb: sh.lb,
            hb: sh.hb,
            span: sh.span,
            frac: c.frac_bits,
            max_d: 1 << 20,
            tab: zkml_reduction::skel::tab_exp_b(c).expect("table"),
            d: vec![ref_l.blocks.iter().map(|w| w.denom.clone()).collect()],
        };
        let den_l: Vec<u128> = ref_l.blocks.iter().flat_map(|w| w.denom.iter().map(|&dv| dv as u128)).collect();
        let _ = held_release();
        let mut dl = ExpDev::build(ns_l, nd_l, c, None, Some((h_l, 1, 1))).expect("kattn large").held().with_smax_dev(true);
        let out_l = dl.kattn_all(&q_l, &k_l, &[den_l.as_slice()]).expect("kattn large witness");
        let mut held_l = ExpWitness { heads: vec![out_l[0].0.heads[0].clone()] };
        held_l.heads[0].smax = Vec::new();
        held_install_keyed(HeldKey::exp(0, 0), dl).expect("install held large");
        let mut cr_l = mk();
        let cl_l = CastClaim { r_out: challenges::<Gl3, _>(&mut cr_l, SC_CLAIM_BATCH, 2 * ns_l), y: Gl3::from(11u64) };
        let fast_held_l = run_all(&held_l, &ex_l, &cl_l, h_l, false).expect("fast held large");
        let gen_held_l = run_all(&held_l, &ex_l, &cl_l, h_l, true).expect("generic held large");
        let fast_host_l = run_all(&host_l, &ex_l, &cl_l, h_l, false).expect("fast host large");
        let gen_host_l = run_all(&host_l, &ex_l, &cl_l, h_l, true).expect("generic host large");
        assert_eq!(fast_held_l, gen_held_l, "expf large fast vs generic held mismatch");
        assert_eq!(fast_host_l, gen_host_l, "expf large fast vs generic host mismatch");
        assert_eq!(fast_held_l, fast_host_l, "expf large fast held vs host mismatch");
        eprintln!("EXPF_FAST_PASS heads={heads} blocks={nb} large_blocks={} mle_cols_fast=EQUAL mle_batch=EQUAL control_moved=1", blocks_l.len());
    }

    /// T-SC1 launch-list equality for all 16 `ak3expf` kernels (ids 50..=65, incl.
    /// `k_exp_mle3_dot`): 2 distinct secret inputs produce identical launch lists
    /// with nonzero counts across all 16 ids (held + host arms at ns=10), while
    /// changing public shape, forcing the generic path, or planting 1 extra launch
    /// diverges as failing controls.
    #[cfg(feature = "field_k3")]
    #[test]
    fn expf_tsc1_two_secret_launch_log_equal_and_controls_k3() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        use crate::gpu1to1::ak3::{self, Eng, LOG_NAMES};
        use crate::gpu1to1::ak3_layer::dev_exp_head;
        use zkml_reduction::fasr_next::cast_exact::CastClaim;
        use zkml_reduction::fasr_next::exp::ExpLayer;
        use zkml_reduction::fasr_next::field::gl3::Gl3;
        use zkml_reduction::fasr_next::fs::{Blake3Chain, challenges};
        use zkml_reduction::fasr_next::harness::exp_prove::{ExpBlockWit, ExpWitness};
        use zkml_reduction::fasr_next::harness::{Cheat, ExpHeadWit};
        use zkml_reduction::fasr_next::tags::SC_CLAIM_BATCH;

        struct ExpfOffGuard(bool);
        impl Drop for ExpfOffGuard {
            fn drop(&mut self) {
                crate::gpu1to1::ak3_layer::set_expf_force_off_for_test(self.0);
            }
        }

        let nd = 6usize;
        let kd = 64usize;
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let eng = Eng::new().expect("engine");
        let mk = || Blake3Chain::new(b"expf-tsc1", 0, 0x474C0307, &[19u8; 32]);

        let run_case = |ns: usize, seed: u64, force_off: bool| -> (Vec<[u32; 4]>, Vec<[u32; 4]>, Vec<u128>, Vec<u64>) {
            let s = 1usize << ns;
            let mut g = Lcg(seed);
            let q: Vec<u8> = (0..s * kd).map(|_| code(&mut g, 0, 15)).collect();
            let k: Vec<u8> = (0..s * kd).map(|_| code(&mut g, 0, 15)).collect();
            let qv: Vec<i64> = q.iter().map(|&x| v512(x)).collect();
            let kv: Vec<i64> = k.iter().map(|&x| v512(x)).collect();
            let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|di| qv[(z / s) * kd + di] * kv[(z % s) * kd + di]).sum()).collect();
            let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
            let flat_lo: Vec<u64> = hw.blocks.iter().flat_map(|w| w.lo.iter().copied()).collect();
            let den: Vec<u128> = hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&dv| dv as u128)).collect();
            let host = ExpWitness {
                heads: vec![ExpHeadWit {
                    smax: hw.smax.iter().map(|&m| B::from(zkml_reduction::cast_exact_ref::to_field(m as i128))).collect(),
                    blocks: hw
                        .blocks
                        .iter()
                        .map(|w| ExpBlockWit {
                            lo: w.lo.clone(),
                            hi: w.hi.clone(),
                            att: w.att.clone(),
                            a: w.lo.iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                            bz: w.hi.iter().map(|&i| B::from((i == 0) as u64)).collect(),
                        })
                        .collect(),
                }],
            };
            let blocks: Vec<(usize, usize, usize)> = hw.blocks.iter().map(|w| (w.blk.nr, w.blk.nc, w.blk.row_lo)).collect();
            let ex = ExpLayer {
                log_s: ns,
                depth: blocks.len() - 1,
                lb: sh.lb,
                hb: sh.hb,
                span: sh.span,
                frac: c.frac_bits,
                max_d: 1 << 20,
                tab: zkml_reduction::skel::tab_exp_b(c).expect("table"),
                d: vec![hw.blocks.iter().map(|w| w.denom.clone()).collect()],
            };
            let _ = held_release();
            let mut d = ExpDev::build(ns, nd, c, None, Some((1, 1, 1))).expect("kattn ws").held().with_smax_dev(true);
            let out = d.kattn_all(&q, &k, &[den.as_slice()]).expect("kattn witness");
            let mut held = ExpWitness { heads: vec![out[0].0.heads[0].clone()] };
            held.heads[0].smax = Vec::new();
            let mut cm = mk();
            let pts: Vec<(usize, usize, Vec<Gl3>)> = blocks
                .iter()
                .enumerate()
                .map(|(b, &(nr, nc, _))| (0usize, b, challenges(&mut cm, SC_CLAIM_BATCH, nr + nc)))
                .collect();
            let batch_items: Vec<(usize, usize, &[Gl3])> = pts.iter().map(|(h, b, p)| (*h, *b, p.as_slice())).collect();
            let mut cr = mk();
            let cl = CastClaim { r_out: challenges::<Gl3, _>(&mut cr, SC_CLAIM_BATCH, 2 * ns), y: Gl3::from(7u64) };
            let _reset = ExpfOffGuard(crate::gpu1to1::ak3_layer::set_expf_force_off_for_test(force_off));

            ak3::launch_log_start();
            if force_off {
                let _ = d.mle_cols::<Gl3>(0, 0, &[0, 1, 2], &pts[0].2).expect("mle_cols generic");
            } else {
                let _ = d.mle_cols_fast::<Gl3>(0, 0, &[0, 1, 2], &pts[0].2).expect("mle_cols_fast");
                let _ = d.mle_cols_batch_fast::<Gl3>(&batch_items).expect("mle_cols_batch_fast");
            }
            held_install_keyed(HeldKey::exp(0, 0), d).expect("install held");
            let mut ch_h = mk();
            let _ = dev_exp_head(&eng, &ex, 0, 0, &held.heads[0], &cl, Cheat::default(), &mut ch_h, &mut |_, _, _| {})
                .expect("held exp_head");
            let held_log = ak3::launch_log_take();

            ak3::launch_log_start();
            let mut ch_o = mk();
            let _ = dev_exp_head(&eng, &ex, 0, 0, &host.heads[0], &cl, Cheat::default(), &mut ch_o, &mut |_, _, _| {})
                .expect("host exp_head");
            let host_log = ak3::launch_log_take();

            let _ = held_release();
            (held_log, host_log, den, flat_lo)
        };

        let (held_a, host_a, den_a, lo_a) = run_case(10, 41, false);
        let (held_b, host_b, den_b, lo_b) = run_case(10, 73, false);
        assert_ne!(lo_a, lo_b, "secret witness lo must differ between inputs");
        assert_ne!(den_a, den_b, "secret witness denoms must differ between inputs");
        assert_eq!(held_a, held_b, "T-SC1 held+mle3 launch log must match across 2 secret inputs");
        assert_eq!(host_a, host_b, "T-SC1 host expf launch log must match across 2 secret inputs");

        let count_id = |log: &[[u32; 4]], id: u32| log.iter().filter(|e| e[0] == id).count();
        for id in [50u32, 51, 52, 53, 54, 56, 57, 59, 60, 62, 63, 64, 65] {
            assert!(count_id(&held_a, id) > 0, "held arm missing ak3expf id {id}");
        }
        for id in [53u32, 54, 55, 57, 58, 60, 61, 63, 64, 65] {
            assert!(count_id(&host_a, id) > 0, "host arm missing ak3expf id {id}");
        }
        for id in 50u32..=65 {
            assert!(count_id(&held_a, id) + count_id(&host_a, id) > 0, "combined missing ak3expf id {id}");
            assert!(LOG_NAMES.iter().any(|&(k, _)| k == id), "LOG_NAMES missing ak3expf id {id}");
        }

        // Control 1: different public shape (ns=6 vs ns=10) diverges.
        let (held_sh, host_sh, _, _) = run_case(6, 41, false);
        assert_ne!(held_a, held_sh, "control: different public shape must diverge on held arm");
        assert_ne!(host_a, host_sh, "control: different public shape must diverge on host arm");

        // Control 2: forcing generic path (public flag) diverges and logs 0 expf ids.
        let (held_fl, host_fl, _, _) = run_case(10, 41, true);
        assert_ne!(held_a, held_fl, "control: force_off flag must diverge on held arm");
        assert_ne!(host_a, host_fl, "control: force_off flag must diverge on host arm");
        let fl_expf: usize = (50u32..=65).map(|id| count_id(&held_fl, id) + count_id(&host_fl, id)).sum();
        assert_eq!(fl_expf, 0, "control: generic path must emit 0 ak3expf ids");

        // Control 3: 1 planted extra mle3_dot launch breaks equality.
        let mut planted = held_b.clone();
        planted.push([52, 1, 256, 0]);
        assert_ne!(held_a, planted, "control: planted extra launch must fail equality");

        eprintln!(
            "EXPF_TSC1_PASS held_launches={} host_launches={} distinct_ids=16/16 controls=3/3",
            held_a.len(),
            host_a.len()
        );
    }

    /// The error texts of the held K-ATTN path carry no witness value: a smax
    /// range past the column, a changed D (the DEN refusal) and a NaN code each
    /// give an error whose text holds no decimal of a `D_b` or of an smax cell.
    /// Control: the old D text form with 1 such value is caught by the same check.
    #[cfg(feature = "field_k3")]
    #[test]
    fn wx_held_error_texts_hold_no_witness_value() {
        let _g = pool_iso::hooks();
        let _off = ControlOff;
        let (ns, nd, heads, kv, chunk) = (3usize, 6usize, 4usize, 2usize, 2usize);
        let c = d1::ExpCfg::attention(nd).expect("cfg");
        let tab = zkml_reduction::skel::tab_exp(c).expect("tab");
        let sh = d1::ExpShape::new(c, nd, tab.lb).expect("shape");
        let (s, kd) = (1usize << ns, 64usize);
        let mut g = Lcg(23);
        let q: Vec<u8> = (0..heads * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let k: Vec<u8> = (0..kv * s * kd).map(|_| code(&mut g, 0, 15)).collect();
        let denoms: Vec<Vec<u128>> = (0..heads)
            .map(|h| {
                let gq = h / (heads / kv);
                let qv: Vec<i64> = q[h * s * kd..(h + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let kk: Vec<i64> = k[gq * s * kd..(gq + 1) * s * kd].iter().map(|&c| v512(c)).collect();
                let sc: Vec<i64> = (0..s * s).map(|z| (0..kd).map(|d| qv[(z / s) * kd + d] * kk[(z % s) * kd + d]).sum()).collect();
                let hw = d1::build_head(&sh, &tab, ns, &sc).expect("D1");
                hw.blocks.iter().flat_map(|w| w.denom.iter().map(|&d| d as u128)).collect()
            })
            .collect();
        let dr: Vec<&[u128]> = denoms.iter().map(|d| d.as_slice()).collect();
        let mut d = ExpDev::build(ns, nd, c, None, Some((heads, kv, chunk))).expect("kattn workspace").held().with_smax_dev(false);
        let out = d.kattn_all(&q, &k, &dr).expect("honest kattn witness");
        // The values that must not print: every D_b and every smax cell, as decimals of 5 or more digits.
        let mut secrets: Vec<String> = denoms
            .iter()
            .flatten()
            .map(|x| x.to_string())
            .chain(out.iter().flat_map(|o| o.0.heads[0].smax.iter().map(|x| canon(*x).to_string())))
            .filter(|t| t.len() >= 5)
            .collect();
        secrets.sort();
        secrets.dedup();
        assert!(secrets.len() >= heads, "too few witness values of 5 digits ({}): the test checks nothing", secrets.len());
        let clean = |t: &str| secrets.iter().all(|v| !t.contains(v.as_str()));
        let mut texts: Vec<(&str, String)> = Vec::new();
        texts.push(("smax range past the column", d.smax_ptr_at(999_983, 1).err().expect("a range past the column is refused")));
        let mut bad = denoms.clone();
        bad[heads - 1][0] += 1;
        let dbad: Vec<&[u128]> = bad.iter().map(|x| x.as_slice()).collect();
        texts.push(("changed D", d.kattn_all(&q, &k, &dbad).err().expect("a changed D is refused")));
        let mut q2 = q.clone();
        q2[s * kd / 2] = 0x7F;
        texts.push(("NaN code", d.kattn_all(&q2, &k, &dr).err().expect("a NaN code is refused")));
        for (site, t) in &texts {
            assert!(!t.is_empty(), "{site}: an empty error text");
            assert!(clean(t), "{site}: the error text holds a witness value: {t}");
        }
        let old_form = format!("row 3: device D {} vs the port's {}", secrets[0], secrets[0]);
        assert!(!clean(&old_form), "control: the old D text form is not caught");
        let _ = d.finish();
        eprintln!("WX_ERROR_TEXTS_PASS sites={} values_checked={} control_caught=1", texts.len(), secrets.len());
    }
}

/// Source scan (no CUDA): the wit and held files read the device only through
/// `download_on` and `note_d2h`; any raw D2H symbol outside a `plant_` probe fails.
/// `RAW_LIVE` (wit_dev.rs only) names the live copy symbols: they pass only in the
/// (file, fn) pairs of `LIVE_OK`, the 2 gated host leaves. A `plant_` fn is exempt
/// only inside a `#[cfg(test)]` item at column 0.
/// Scope: RAW_LIVE applies to wit_dev.rs only. Production ak3_layer.rs `eng.download(` sites
/// carry public data (the 2 test-only `lie_range_root` sites land in `SecretVec` via counted
/// `download_on`) and the named D2H ledger counts them, so a name scan adds nothing there.
const RAW_BASE: [&str; 5] = ["cudaMemcpy", "DtoH", "d2h_bytes", "memcpy_dtoh", "copy_to_host"];
const RAW_LIVE: [&str; 7] = [
    "d2h_dest",
    "zkml_1to1_k2_d2h",
    "download(",
    "download_into",
    "download_bytes",
    "download_secret_bytes",
    "zkml_1to1_a5_d2h",
];
const LIVE_OK: [(&str, &str); 2] = [("wit_dev.rs", "head_ptrs"), ("wit_dev.rs", "host_cols")];

fn raw_d2h_hits_in(file: &str, live: bool, src: &str) -> Vec<(usize, String)> {
    let mut cur = String::new();
    let (mut test_item, mut pending) = (false, false);
    let mut out = Vec::new();
    for (i, l) in src.lines().enumerate() {
        let t = l.trim_start();
        if t.starts_with("#[cfg(test)]") && l.len() == t.len() {
            pending = true;
            continue;
        }
        if pending && !t.is_empty() && !t.starts_with("#[") {
            test_item = true;
            pending = false;
        }
        if test_item && l == "}" {
            test_item = false;
        }
        if let Some(r) = t.split("fn ").nth(1).filter(|_| !t.starts_with("//")) {
            cur = r.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("").to_string();
        }
        if t.starts_with("//") || (cur.starts_with("plant_") && test_item) {
            continue;
        }
        let base = RAW_BASE.iter().find(|s| t.contains(**s));
        let lv = if live && !LIVE_OK.contains(&(file, cur.as_str())) { RAW_LIVE.iter().find(|s| t.contains(**s)) } else { None };
        if let Some(s) = base.or(lv) {
            out.push((i + 1, s.to_string()));
        }
    }
    out
}

fn raw_d2h_hits(src: &str) -> Vec<(usize, String)> {
    raw_d2h_hits_in("x.rs", false, src)
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn wit_files_make_no_raw_d2h_outside_the_counted_sites() {
    let files = [("wit_dev.rs", include_str!("../wit_dev.rs")), ("ak3_layer.rs", include_str!("../ak3_layer.rs"))];
    let counted: usize = files.iter().map(|(_, s)| s.matches("download_on(").count() + s.matches("note_d2h(").count()).sum();
    assert!(counted > 0, "the scan read no counted site: it checks nothing");
    for (n, s) in files {
        let h = raw_d2h_hits_in(n, n == "wit_dev.rs", s);
        assert!(h.is_empty(), "raw D2H in {n}: {h:?}");
    }
    let live_seen = RAW_LIVE.iter().any(|w| include_str!("../wit_dev.rs").contains(w));
    assert!(live_seen, "the live names are absent from wit_dev.rs: the allow-list checks nothing");
    // Controls: a planted raw call fails; a `plant_` probe and a comment do not.
    assert_eq!(raw_d2h_hits("fn leak() {\n    cudaMemcpy(a, b);\n}\n").len(), 1, "planted raw call must be found");
    assert_eq!(raw_d2h_hits("fn leak() {\n    let _ = d2h_bytes_on(a);\n}\n").len(), 1, "planted byte path must be found");
    let probe = "#[cfg(test)]\nimpl X {\n    fn plant_x() {\n        d2h_bytes_on(a);\n    }\n}\n// cudaMemcpy\n";
    assert!(raw_d2h_hits(probe).is_empty(), "a test-module probe and a comment are exempt");
    assert_eq!(raw_d2h_hits("impl X {\n    fn plant_x() {\n        d2h_bytes_on(a);\n    }\n}\n").len(), 1, "a plant_ fn outside a test item is found");
    // Live-symbol controls: a copy of each live symbol in an unlisted fn is found; the listed leaf passes.
    for w in RAW_LIVE {
        let leak = format!("fn leak() {{\n    let _ = {w}(a);\n}}\n");
        assert_eq!(raw_d2h_hits_in("wit_dev.rs", true, &leak).len(), 1, "live symbol {w} must be found");
        let ok = format!("fn host_cols() {{\n    let _ = {w}(a);\n}}\n");
        assert!(raw_d2h_hits_in("wit_dev.rs", true, &ok).is_empty(), "listed leaf passes {w}");
        let plant = format!("fn plant_y() {{\n    let _ = {w}(a);\n}}\n");
        assert_eq!(raw_d2h_hits_in("wit_dev.rs", true, &plant).len(), 1, "plant_ outside the test module: {w}");
    }
}

/// R9 failing control: `TabCacheGuard` enables `TAB_CACHE` reuse while held,
/// refuses caching when inactive, and clears the cached `ScrubBuf` on normal drop
/// and on panic unwind.
#[cfg(feature = "cuda_kernels")]
#[test]
fn tab_cache_guard_clears_on_drop_and_unwind() {
    use crate::gpu1to1::ak3::Eng;
    use crate::gpu1to1::wit_dev::{
        TabCacheGuard, park_cached_tab_for_test, tab_cache_state_for_test, take_cached_tab_for_test,
    };
    use zkml_reduction::cast_exact_ref::exp as d1;
    let c = d1::ExpCfg::attention(6).expect("cfg");
    let tab = zkml_reduction::skel::tab_exp(c).expect("TabExp");
    let eng = Eng::new().expect("engine");

    // Control: outside a guard, parking returns the buffer uncached.
    assert_eq!(tab_cache_state_for_test(), (false, false));
    let b0 = eng.zeroed(64).expect("zeroed");
    assert!(park_cached_tab_for_test(tab.clone(), b0).is_some(), "control: inactive cache must not park");
    assert_eq!(tab_cache_state_for_test(), (false, false));

    // Normal drop clears populated cache.
    {
        let _g = TabCacheGuard::new();
        assert_eq!(tab_cache_state_for_test(), (true, false));
        let b1 = eng.zeroed(64).expect("zeroed");
        assert!(park_cached_tab_for_test(tab.clone(), b1).is_none(), "active guard must park buffer");
        assert_eq!(tab_cache_state_for_test(), (true, true), "control: cache must read populated while held");
        let hit = take_cached_tab_for_test(&tab).expect("same Arc must hit cache");
        assert_eq!(tab_cache_state_for_test(), (true, false));
        assert!(park_cached_tab_for_test(tab.clone(), hit).is_none());
        assert_eq!(tab_cache_state_for_test(), (true, true));
    }
    assert_eq!(tab_cache_state_for_test(), (false, false), "normal drop must clear TAB_CACHE");

    // Panic unwind also clears populated cache.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = TabCacheGuard::new();
        let b2 = eng.zeroed(64).expect("zeroed");
        assert!(park_cached_tab_for_test(tab.clone(), b2).is_none());
        assert_eq!(tab_cache_state_for_test(), (true, true));
        panic!("planted TabCacheGuard unwind");
    }));
    assert!(res.is_err(), "planted unwind must panic");
    assert_eq!(tab_cache_state_for_test(), (false, false), "unwind drop must clear TAB_CACHE");
    eprintln!("TAB_CACHE_GUARD_PASS");
}
