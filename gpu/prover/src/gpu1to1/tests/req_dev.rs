#![cfg(test)]
//! REQDEV device requant witness tests (`gk_test` or `field_k3`): the device columns, the
//! `M_R` counts and the consumers' views against the host `req_witness_honest`
//! and the D1 reference `cast_exact_ref::req_legs` (other authors), and the
//! named refusals. The 6 `#[test]` functions are pinned (`test_census`).

#[cfg(all(feature = "cuda_kernels", any(feature = "gk_test", feature = "field_k3")))]
mod dev {
    use crate::gpu1to1::req_dev::*;
    use rayon::prelude::*;
    use zkml_reduction::cast_exact_ref as d1;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::fasr_next::harness::req_witness_honest;
    use zkml_reduction::fasr_next::requant::ReqInst;
    use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};

    const P: u128 = 0xFFFF_FFFF_0000_0001;
    const HALF: i128 = ((P - 1) / 2) as i128;
    const RT: u32 = 24;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }
        fn below(&mut self, k: u64) -> u64 {
            ((self.next() as u128 * k as u128) >> 64) as u64
        }
    }

    fn inst(n_vars: u32, row_vars: u32, d: Vec<u64>, up: u32) -> ReqInst {
        ReqInst {
            p: ReqParams {
                head: 0,
                out_frac: 20 + up,
                num_frac: 20,
                dmb: REQ_DMB,
                qb: REQ_QB,
                n_vars,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars,
            d,
        }
    }

    /// `D` per row: the edges first, then random in `[1, 2^dmb]`.
    fn rows(g: &mut Lcg, rv: u32) -> Vec<u64> {
        let edges = [1u64, 2, 3, 1 << REQ_DMB, (1 << REQ_DMB) - 1, 1 << 24, (1 << 24) + 1, 7];
        (0..1usize << rv)
            .map(|r| if r < edges.len() { edges[r] } else { g.below(1u64 << REQ_DMB) + 1 })
            .collect()
    }

    /// Numerators (before the `2^up` scaling) whose scaled value has `m < 2^qb`
    /// at its row's `D`: edges (0, +-1, ties, +-D) then random.
    fn nums(g: &mut Lcg, n: usize, cv: u32, d: &[u64], up: u32) -> Vec<i128> {
        (0..n)
            .map(|i| {
                let dv = d[i >> cv] as i128;
                let lim = ((((1i128 << REQ_QB) - 2) * dv).min(HALF - 1)) >> up;
                let v = match g.below(8) {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 if up == 0 => (g.below(1 << 20) as i128) * dv + dv / 2,
                    4 if up == 0 => -((g.below(1 << 20) as i128) * dv + dv / 2),
                    5 => lim,
                    6 => -lim,
                    _ => (g.next() as i128 % (2 * lim + 1)) - lim,
                };
                v.clamp(-lim, lim)
            })
            .collect()
    }

    fn scaled(num: &[i128], up: u32) -> Vec<i128> {
        num.par_iter().map(|&n| n.checked_shl(up).expect("shift")).collect()
    }

    fn build(layer: u16, ri: &ReqInst, num: &[i128], up: u32) -> Result<(), u32> {
        let mut set = ReqSet::new().expect("engine");
        let hd = set.build_head(ri, RT, num, up).expect("launch")?;
        set.push(Some(hd));
        install(layer, set);
        Ok(())
    }

    fn check_shape(g: &mut Lcg, nv: u32, rv: u32, up: u32) {
        let d = rows(g, rv);
        let ri = inst(nv, rv, d, up);
        let n = 1usize << nv;
        let num = nums(g, n, nv - rv, &ri.d, up);
        let z = scaled(&num, up);
        let want = req_witness_honest(&ri, RT, &z, &ri.d);
        let layer = 7;
        build(layer, &ri, &num, up).unwrap_or_else(|e| panic!("2^{nv} up {up}: refused {}", ReqSet::why(e)));
        let got = download(layer, 0).expect("download");
        for k in 0..6 {
            let bad = want.cols[k].par_iter().zip(got[k].par_iter()).position_any(|(a, b)| canon(*a) != *b);
            assert!(bad.is_none(), "2^{nv} up {up}: column {k} differs at {bad:?}");
        }
        // The high legs from D1's field values (another author).
        let cv = nv - rv;
        let bad = (0..n).into_par_iter().position_any(|i| {
            let (sg, mlo, mhi) = (canon(want.cols[0][i]), canon(want.cols[1][i]), canon(want.cols[2][i]));
            let m = mlo + (mhi << RT);
            let (a, b) = d1::req_legs(canon(want.cols[5][i]), ri.d[i >> cv], sg, m);
            got[6][i] != a >> RT || got[7][i] != b >> RT
        });
        assert!(bad.is_none(), "2^{nv} up {up}: A'_hi or B'_hi differs at {bad:?}");
        release(layer).expect("scrub");
        eprintln!("[REQDEV-KAT] 2^{nv} rows 2^{rv} up {up}: 8 columns equal");
    }

    #[test]
    fn req_dev_equals_host_columns() {
        let mut g = Lcg(0xD1CE_5EED);
        for (nv, rv, up) in [(4u32, 2u32, 0u32), (10, 4, 0), (10, 10, 3), (16, 6, 3), (20, 8, 22), (20, 20, 0)] {
            check_shape(&mut g, nv, rv, up);
        }
        // The real size: 2^25 cells.
        check_shape(&mut g, 25, 12, 2);
        check_shape(&mut g, 25, 12, 0);
    }

    /// The 6 legs per element from the host witness and D1's field values.
    fn host_legs(ri: &ReqInst, want: &zkml_reduction::fasr_next::harness::ReqWitness) -> Vec<Vec<u64>> {
        let n = 1usize << ri.p.n_vars;
        let cv = ri.p.n_vars - ri.row_vars;
        let mut legs: Vec<Vec<u64>> = vec![Vec::with_capacity(n); 6];
        for i in 0..n {
            let (sg, mlo, mhi) = (canon(want.cols[0][i]), canon(want.cols[1][i]), canon(want.cols[2][i]));
            let (a, b) = d1::req_legs(canon(want.cols[5][i]), ri.d[i >> cv], sg, mlo + (mhi << RT));
            let v = [mlo, mhi, canon(want.cols[3][i]), a >> RT, canon(want.cols[4][i]), b >> RT];
            for t in 0..6 {
                legs[t].push(v[t]);
            }
        }
        legs
    }

    #[test]
    fn req_dev_mr_counts_and_consumers_equal_host() {
        let mut g = Lcg(0xBEEF_0001);
        let (nv, rv, up) = (18u32, 8u32, 2u32);
        let n = 1usize << nv;
        let cv = nv - rv;
        // 2 heads (layer heads of 2^18 cells), a hole between them: head 1 is a host head.
        let mut ris = Vec::new();
        let mut wants = Vec::new();
        let mut nums_v = Vec::new();
        let layer = 3;
        let mut set = ReqSet::new().expect("engine");
        for k in 0..3 {
            let ri = inst(nv, rv, rows(&mut g, rv), up);
            let num = nums(&mut g, n, cv, &ri.d, up);
            let want = req_witness_honest(&ri, RT, &scaled(&num, up), &ri.d);
            if k == 1 {
                set.push(None);
            } else {
                let hd = set.build_head(&ri, RT, &num, up).expect("launch").unwrap_or_else(|e| panic!("refused {}", ReqSet::why(e)));
                set.push(Some(hd));
            }
            ris.push(ri);
            wants.push(want);
            nums_v.push(num);
        }
        install(layer, set);
        assert!(is_dev(layer, 0) && !is_dev(layer, 1) && is_dev(layer, 2) && !is_dev(layer, 3));
        // M_R: the 6 legs at 24, 7, 24, 8, 24, 8 bits, tables as phase 1 places them.
        use zkml_reduction::fasr_next::cast_exact::LayerStmt;
        use zkml_reduction::fasr_next::range;
        let st = LayerStmt { layer, rt: RT, policy: 0, casts: Vec::new(), reqs: ris.clone(), exp: None, c2p: true, version: zkml_reduction::skel::stmt_version() };
        let ws = st.req_widths(0);
        assert_eq!(ws, [24u32, 7, 24, 8, 24, 8]);
        let blocks = range::region1_blocks(RT, &st.widths());
        let base_of = |b: u32| if b == RT { 0usize } else { (1usize << RT) + blocks.iter().find(|x| x.0 == b).expect("block").1 as usize };
        let legs: Vec<Vec<Vec<u64>>> = [0usize, 2].iter().map(|&h| host_legs(&ris[h], &wants[h])).collect();
        let mut got = vec![0u64; 1 << (RT + 1)];
        mr_add(layer, &[0, 2], &st, &mut got).expect("counts");
        let mut host = vec![0u64; 1 << (RT + 1)];
        for hl in &legs {
            for t in 0..6 {
                for &v in &hl[t] {
                    if v >> ws[t] == 0 {
                        host[base_of(ws[t]) + v as usize] += 1;
                    }
                }
            }
        }
        assert!(got == host, "M_R counts");
        // The fold into the caller's accumulator (the P2GPU `req_heads` path) counts the same words,
        // skips the host head, and a missing head is seen (control).
        {
            use crate::gpu1to1::p2dev::MrAcc;
            let eng_f = crate::gpu1to1::ak3::Eng::new().expect("engine");
            // SAFETY: plain C entry, no arguments; orders the head streams before the fold's stream.
            assert_eq!(unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() }, 0);
            let mut acc = MrAcc::new(&eng_f, RT, &st.widths()).expect("acc");
            assert_eq!(mr_add_into(layer, &[0, 1, 2], &st, &mut acc).expect("fold"), vec![0, 2], "only device heads fold");
            assert!(acc.finish().expect("finish")[..] == host[..], "folded M_R equals the host counts");
            let mut acc1 = MrAcc::new(&eng_f, RT, &st.widths()).expect("acc");
            assert_eq!(mr_add_into(layer, &[0], &st, &mut acc1).expect("fold"), vec![0]);
            assert!(acc1.finish().expect("finish")[..] != host[..], "control: a missing head changes M_R");
        }
        assert!(mr_add(layer, &[1], &st, &mut got).is_err(), "a host head has no device counts");
        // Consumers of head 2: legs, D columns, slots and values equal the host columns.
        let (ri, want, hl) = (&ris[2], &wants[2], &legs[1]);
        let eng = crate::gpu1to1::ak3::Eng::new().expect("engine");
        let lg = legs_to(&eng, layer, 2).expect("legs");
        for t in 0..6 {
            assert_eq!(lg[t].download_on(eng.stream()).expect("dl"), hl[t], "leg {t}");
        }
        let (dd, dh) = dcols(&eng, layer, 2).expect("dcols");
        let (dd, dh) = (dd.download_on(eng.stream()).expect("dl"), dh.download_on(eng.stream()).expect("dl"));
        assert!((0..n).all(|i| dd[i] == ri.d[i >> cv] && dh[i] == ri.d[i >> cv] / 2), "D columns");
        let mut slot = eng.zeroed(n).expect("slot");
        for k in 0..5 {
            // SAFETY: the slot holds `n` words.
            unsafe { copy_slot(layer, 2, k, slot.ptr_mut()) }.expect("copy");
            let c = slot.download_on(eng.stream()).expect("dl");
            assert!(c.iter().zip(&want.cols[k]).all(|(a, b)| *a == canon(*b)), "slot {k}");
        }
        // SAFETY: as above; slot 5 is not committed.
        assert!(unsafe { copy_slot(layer, 2, 5, slot.ptr_mut()) }.is_err(), "slot 5 refused");
        assert!(unsafe { copy_slot(layer, 1, 0, slot.ptr_mut()) }.is_err(), "a host head is refused");
        #[cfg(feature = "field_k3")]
        {
            use zkml_reduction::fasr_next::field::{ChallengeField, table_mle};
            type C = zkml_reduction::goldilocks::Ext;
            // 3 coordinates per point: a base point skips the extension limbs.
            type Bf = zkml_reduction::goldilocks::Goldilocks;
            let b = |g: &mut Lcg| Bf::from(g.next() >> 2);
            let pt: Vec<C> = (0..nv).map(|_| C::from_coords(&[b(&mut g), b(&mut g), b(&mut g)]).expect("3 coordinates")).collect();
            assert!(pt.iter().all(|x| x.coords()[1..].iter().all(|c| *c != Bf::from(0u64))), "c1 and c2 are nonzero");
            let vals = mle_cols::<C>(layer, 2, &[0, 2, 4], &pt).expect("mle");
            for (v, k) in vals.iter().zip([0usize, 2, 4]) {
                assert_eq!(Some(*v), table_mle(&want.cols[k], &pt), "MLE of slot {k}");
            }
        }
        drop(eng);
        release(layer).expect("scrub");
        assert!(!is_dev(layer, 0));
    }

    #[cfg_attr(feature = "field_k3", allow(dead_code))]
    fn run(set: &mut ReqSet, ri: &ReqInst, num: &[i128], up: u32) -> Option<u32> {
        set.build_head(ri, RT, num, up).expect("launch").err()
    }

    // At field_k3 this test is run as req_dev_refusals_are_named_k3.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn req_dev_refusals_are_named() {
        let mut g = Lcg(0x0BAD_F00D);
        let (nv, rv) = (10u32, 3u32);
        let n = 1usize << nv;
        let cv = nv - rv;
        let ok_d = rows(&mut g, rv);
        let good = |up| nums(&mut Lcg(5), n, cv, &ok_d, up);
        let mut set = ReqSet::new().expect("engine");
        let ri = inst(nv, rv, ok_d.clone(), 0);
        assert_eq!(run(&mut set, &ri, &good(0), 0), None, "honest input");
        // A numerator wider than (p-1)/2 after the scaling.
        let mut num = good(0);
        num[5] = HALF + 1;
        assert_eq!(run(&mut set, &ri, &num, 0), Some(E_ZWIDE), "|z| > (p-1)/2");
        let mut num = good(0);
        num[9] = 1i128 << 62;
        assert_eq!(run(&mut set, &ri, &num, 1).map(|e| e & E_ZWIDE), Some(E_ZWIDE), "wide after the scaling");
        // D outside [1, 2^dmb].
        for bad in [0u64, (1 << REQ_DMB) + 1] {
            let mut d = ok_d.clone();
            d[2] = bad;
            let r = run(&mut set, &inst(nv, rv, d, 0), &good(0), 0);
            assert_eq!(r.map(|e| e & E_DENOM), Some(E_DENOM), "D = {bad}");
        }
        // m >= 2^qb at D = 1.
        let mut num = good(0);
        let i = (0..n).find(|&i| ok_d[i >> cv] == 1).expect("a D = 1 row");
        num[i] = 1i128 << REQ_QB;
        assert_eq!(run(&mut set, &ri, &num, 0), Some(E_QWIDE), "m = 2^qb");
        // Shape and length refusals are errors, not device bits.
        assert!(set.build_head(&ri, RT, &good(0)[..n - 1], 0).is_err(), "short input");
        assert!(set.build_head(&ri, RT, &good(0), 128).is_err(), "a shift of 128");
        set.finish().expect("scrub");
    }

    /// Lifted in `v4_route::LIFTED`; removing its row restores the by-name private refusal.
    // At field_k3 this test is run as req_dev_allowed_refuses_hiding_k3.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn req_dev_allowed_refuses_hiding() {
        use zkml_reduction::privacy_profile::ProfileOverride;
        use zkml_verifier::profile::Profile;
        {
            let _p = ProfileOverride::on(Profile::Open);
            allowed().expect("the open profile runs");
        }
        let without_reqdev: Vec<_> =
            crate::v4_route::LIFTED.iter().copied().filter(|r| r.0 != "ZKML_REQDEV").collect();
        for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            let _p = ProfileOverride::on(pr);
            allowed().expect("lifted ZKML_REQDEV passes code gate under private");
            let t = allowed_at(pr, &without_reqdev).err().expect("removal control must refuse");
            assert!(t.starts_with("ZKML_REQDEV refused: ") && t.contains("runs only under the `open` privacy profile"), "{t}");
        }
    }

    /// A stale hold of a rebuilt layer releases nothing; the current hold does.
    #[test]
    fn req_dev_hold_is_keyed_by_instance() {
        let mut g = Lcg(0x1234_5678);
        let (nv, rv) = (10u32, 3u32);
        let n = 1usize << nv;
        let d = rows(&mut g, rv);
        let ri = inst(nv, rv, d.clone(), 0);
        let num = nums(&mut Lcg(7), n, nv - rv, &d, 0);
        let mk = || {
            let mut set = ReqSet::new().expect("engine");
            let hd = set.build_head(&ri, RT, &num, 0).expect("launch").expect("accepted");
            set.push(Some(hd));
            set
        };
        let layer = 77u16;
        let old = install(layer, mk());
        let new = install(layer, mk());
        assert_ne!(old, new);
        release_gen(layer, old).expect("stale release");
        assert!(is_dev(layer, 0), "the stale hold must not remove the new set");
        release_gen(layer, new).expect("release");
        assert!(!is_dev(layer, 0), "the current hold frees its set");
    }
}

/// Under each private profile the layer build is refused by the existing
/// open-profile guard before any REQDEV code runs; the open profile is the control.
// At field_k3 this test is run as req_dev_refused_under_hiding_k3.
#[cfg(not(feature = "field_k3"))]
#[test]
fn req_dev_refused_under_hiding() {
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::profile::Profile;
    {
        let _p = ProfileOverride::on(Profile::Open);
        zkml_reduction::skel::open_profile_ok().expect("the open profile runs");
    }
    for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
        let _p = ProfileOverride::on(pr);
        let t = zkml_reduction::skel::open_profile_ok().err().expect("refused");
        assert!(t.starts_with("the new-design layer runs only under the `open` privacy profile"), "{t}");
    }
    // build() admits private-weights at version 4 (layer gate); REQDEV's own open-only
    // guard then panics before the first device REQDEV object exists.
    let src = include_str!("../../skel/full.rs");
    let body = &src[src.find("\nfn build(").expect("build()")..];
    let guard = body.find("sk::layer_profile_ok().unwrap_or_else(|e| panic!(\"{e}\"))").expect("guard in build()");
    let first = body.find("req_dev::").expect("REQDEV use in build()");
    assert!(guard < first, "the profile guard must precede every REQDEV use in build()");
    let refuse = body.find("req_dev::allowed().unwrap_or_else(|e| panic!(\"{e}\"))").expect("REQDEV guard in build()");
    let set = body.find("req_dev::ReqSet").expect("REQDEV set in build()");
    assert!(refuse < set, "REQDEV's open-only guard must precede its device set");
}
