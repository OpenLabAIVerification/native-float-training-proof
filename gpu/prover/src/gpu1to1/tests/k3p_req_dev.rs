#![cfg(test)]
//! field_k3 port of the REQDEV refusal tests (`tests/req_dev.rs`, G2 of the K3
//! port): the named device refusals, the hiding refusal and the build() guard
//! order, reached in the build of record (`cuda_kernels`, `field_k3`, `skel`).
//! The refusal logic has no GF(p^2) part, so the claims are the old ones. The 3
//! `#[test]` functions are pinned (`test_census`).

mod dev {
    use crate::gpu1to1::req_dev::*;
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

    fn run(set: &mut ReqSet, ri: &ReqInst, num: &[i128], up: u32) -> Option<u32> {
        set.build_head(ri, RT, num, up).expect("launch").err()
    }


    /// The named device refusals of the requant witness, at k = 3.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    #[test]
    fn req_dev_refusals_are_named_k3() {
        assert!(cfg!(feature = "field_k3"), "this port must run in the field_k3 build");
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
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    #[test]
    fn req_dev_allowed_refuses_hiding_k3() {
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

    /// A private profile never turns a refused head into host columns: the abort text is
    /// fixed, names the profile and carries no refusal bit. The open profile is the control.
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    #[test]
    fn req_dev_private_refusal_aborts_by_name_k3() {
        use zkml_verifier::profile::Profile;
        let before = fallbacks();
        fallback_at(Profile::Open, 3, 1, "numerator too wide").expect("open: the host rebuilds");
        assert_eq!(fallbacks(), before + 1, "the open control counts its fallback");
        for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
            let t = fallback_at(pr, 3, 1, "numerator too wide").expect_err("a private profile aborts");
            assert!(t.starts_with(REFUSED) && t.contains(pr.name()), "{t}");
            assert!(!t.contains("numerator") && !t.contains("0x"), "no refusal bit in the text: {t}");
            assert_eq!(fallback_ok_at(pr), Err(t), "the gate and the logging call give 1 text");
        }
        assert_eq!(fallbacks(), before + 1, "no private abort counts a host rebuild");
    }
}

/// Every host rebuild of a REQDEV head in `build()` goes through the profile gate.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_host_rebuild_goes_through_the_profile_gate_k3() {
    let src = include_str!("../../skel/full.rs");
    let body = &src[src.find("\nfn build(").expect("build()")..];
    assert_eq!(body.matches("rd::fallback(").count(), 2, "the refusal arm and the error arm both use the gate");
    assert_eq!(body.matches("note_fallback(").count(), 0, "no arm logs a fallback without the gate");
    let mutant = body.replace("rd::fallback(", "rd::note_fallback(");
    assert!(mutant.matches("note_fallback(").count() > 0, "control: a bypass is detected");
}

/// The layer build is refused under each private profile before any REQDEV code runs.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_refused_under_hiding_k3() {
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

/// `allowed_at` wires through `v4_route::private_lift_ok_at`: refuses unlifted or incomplete rows
/// under every private profile with fixed text, and admits `ZKML_REQDEV` only when recorded.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_allowed_at_private_lift_table_k3() {
    use crate::gpu1to1::req_dev::allowed_at;
    use zkml_verifier::profile::Profile;

    let empty: [(&str, &str, &str); 0] = [];
    let incomplete = [("ZKML_REQDEV", "sha_only", ""), ("ZKML_REQDEV", "", "sigs_only")];
    let other = [("ZKML_WIT_DEV", "sha", "sigs")];
    let lifted = [("ZKML_REQDEV", "sha_test", "sigs_row")];

    allowed_at(Profile::Open, &empty).expect("open passes on empty table");
    for pr in [Profile::PrivateWeights, Profile::PrivatePrompt, Profile::PrivatePromptOpen] {
        for tbl in [&empty[..], &incomplete[..], &other[..]] {
            let err = allowed_at(pr, tbl).expect_err("unlifted must refuse");
            assert!(
                err.starts_with("ZKML_REQDEV refused: ")
                    && err.contains("runs only under the `open` privacy profile")
                    && err.contains(pr.name()),
                "{err}"
            );
        }
        allowed_at(pr, &lifted).expect("lifted table row admits ZKML_REQDEV");
    }
}

/// T-SC1 launch-list equality of `s2rd` (`k_rows`, `k_witness`, `k_dcols`) across 2 secret inputs,
/// with a different-shape planted divergence control.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_tsc1_two_secret_launch_log_equal_k3() {
    let _h = crate::gpu1to1::ak3_mem::pool_iso::hooks();
    use crate::gpu1to1::ak3::{self, Eng};
    use crate::gpu1to1::req_dev::*;
    use zkml_reduction::fasr_next::requant::ReqInst;
    use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};

    let make = |nv: u32, rv: u32, d: Vec<u64>, num: Vec<i128>| {
        let ri = ReqInst {
            p: ReqParams { head: 0, out_frac: 22, num_frac: 20, dmb: REQ_DMB, qb: REQ_QB, n_vars: nv, order: REQ_ORDER_AVN, form: REQ_FORM_H },
            row_vars: rv,
            d,
        };
        ak3::launch_log_start();
        let mut set = ReqSet::new().expect("engine");
        let hd = set.build_head(&ri, 24, &num, 2).expect("launch").expect("honest");
        set.push(Some(hd));
        let layer = 88u16;
        let inst_id = install(layer, set);
        let eng = Eng::new().expect("eng");
        let (dd, dh) = dcols(&eng, layer, 0).expect("dcols");
        drop((dd, dh));
        drop(eng);
        release_gen(layer, inst_id).expect("scrub");
        ak3::launch_log_take()
    };

    let (nv, rv) = (10u32, 3u32);
    let n = 1usize << nv;
    let d_a = vec![1, 2, 3, 7, 1 << 24, (1 << 24) + 1, (1 << REQ_DMB) - 1, 1 << REQ_DMB];
    let d_b = vec![17, 31, 129, 1023, 65537, 1_000_003, 9_999_991, 1 << 30];
    let num_a: Vec<i128> = (0..n).map(|i| if i & 1 == 0 { (i as i128) * 13 } else { -(i as i128) * 17 }).collect();
    let num_b: Vec<i128> = (0..n).map(|i| ((i as i128) * 97 - 50000) * if i % 3 == 0 { -1 } else { 1 }).collect();

    let log_a = make(nv, rv, d_a, num_a);
    let log_b = make(nv, rv, d_b, num_b);
    let ids: Vec<u32> = log_a.iter().map(|e| e[0]).collect();
    assert!(ids.contains(&40) && ids.contains(&41) && ids.contains(&42), "missing s2rd ids: {ids:?}");
    assert_eq!(log_a, log_b, "T-SC1 launch logs must match across 2 secret inputs");

    // Control: a different public shape changes the launch log.
    let log_ctl = make(nv + 1, rv, vec![5; 1 << rv], vec![1; 1 << (nv + 1)]);
    assert_ne!(log_a, log_ctl, "control: different shape must diverge");
}

/// D2H copy probe of `req_dev::build_head` + `dcols` + `release_gen`: 0 Secret D2H, exactly 1
/// 4-byte `err` D2H (`// D2H-SITE reqdev_err`), with a planted column-download leak control.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_d2h_copy_probe_and_leak_control_k3() {
    use crate::gpu1to1::ak3::Eng;
    use crate::gpu1to1::ak3_mem;
    use crate::gpu1to1::req_dev::*;
    use zkml_reduction::fasr_next::requant::ReqInst;
    use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};

    let (nv, rv) = (10u32, 3u32);
    let n = 1usize << nv;
    let ri = ReqInst {
        p: ReqParams { head: 0, out_frac: 20, num_frac: 20, dmb: REQ_DMB, qb: REQ_QB, n_vars: nv, order: REQ_ORDER_AVN, form: REQ_FORM_H },
        row_vars: rv,
        d: vec![1, 2, 3, 7, 19, 1 << 24, (1 << REQ_DMB) - 1, 1 << REQ_DMB],
    };
    let num: Vec<i128> = (0..n).map(|i| (i as i128) - 512).collect();
    let layer = 89u16;

    let _hooks = ak3_mem::pool_iso::hooks();
    let sec0 = ak3_mem::secret_d2h_count();
    let (c0, b0) = ak3_mem::all_d2h_count();
    let mut set = ReqSet::new().expect("engine");
    let hd = set.build_head(&ri, 24, &num, 0).expect("launch").expect("honest");
    set.push(Some(hd));
    let inst_id = install(layer, set);
    let eng = Eng::new().expect("eng");
    let (dd, dh) = dcols(&eng, layer, 0).expect("dcols");
    drop((dd, dh));
    drop(eng);
    let sec1 = ak3_mem::secret_d2h_count();
    let (c1, b1) = ak3_mem::all_d2h_count();
    assert_eq!(sec1 - sec0, 0, "0 Secret D2H in req_dev");
    assert_eq!((c1 - c0, b1 - b0), (1, 4), "only the 4-byte err word may cross D2H");

    // Control: downloading secret columns (`download`) is caught by the probe.
    let _leaked = download(layer, 0).expect("control download");
    let (c2, b2) = ak3_mem::all_d2h_count();
    assert!(c2 - c1 >= 8 && b2 - b1 >= (8 * 8 * n) as u64, "control: leaked columns must trip D2H probe");
    release_gen(layer, inst_id).expect("scrub");
}

/// Constant-flow `rcp64_cf` matches `req_witness_honest` bit-for-bit across edge denominators up to
/// `2^32`, and `src/skel/full.rs` calls explicit `ReqHold::finish()` on normal layer exits.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn req_dev_rcp64_cf_edges_and_full_finish_source_k3() {
    use crate::gpu1to1::req_dev::*;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::fasr_next::harness::req_witness_honest;
    use zkml_reduction::fasr_next::requant::ReqInst;
    use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};

    let edges = [
        1u64,
        2,
        3,
        5,
        7,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) + 1,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        (1 << REQ_DMB) - 2,
        (1 << REQ_DMB) - 1,
        1 << REQ_DMB,
        0x5555_5555,
        0xAAAA_AAAB,
    ];
    let (nv, rv) = (8u32, 4u32);
    let n = 1usize << nv;
    let cv = nv - rv;
    let ri = ReqInst {
        p: ReqParams { head: 0, out_frac: 20, num_frac: 20, dmb: REQ_DMB, qb: REQ_QB, n_vars: nv, order: REQ_ORDER_AVN, form: REQ_FORM_H },
        row_vars: rv,
        d: edges.to_vec(),
    };
    const P: u128 = 0xFFFF_FFFF_0000_0001;
    const HALF: i128 = ((P - 1) / 2) as i128;
    let num: Vec<i128> = (0..n)
        .map(|i| {
            let dv = edges[i >> cv] as i128;
            let lim = (((1i128 << REQ_QB) - 2) * dv).min(HALF - 1);
            match i & 15 {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => dv / 2,
                4 => -(dv / 2),
                5 => (dv - 1) / 2,
                6 => -((dv - 1) / 2),
                7 => dv,
                8 => -dv,
                9 => dv + dv / 2,
                10 => -(dv + dv / 2),
                11 => lim,
                12 => -lim,
                13 => (lim / dv) * dv - 1,
                14 => -((lim / dv) * dv - 1),
                _ => (lim / 3) - (i as i128),
            }
            .clamp(-lim, lim)
        })
        .collect();
    let want = req_witness_honest(&ri, 24, &num, &ri.d);
    let mut set = ReqSet::new().expect("engine");
    let hd = set.build_head(&ri, 24, &num, 0).expect("launch").expect("honest");
    set.push(Some(hd));
    let layer = 90u16;
    let inst_id = install(layer, set);
    let got = download(layer, 0).expect("download");
    for k in 0..6 {
        for i in 0..n {
            assert_eq!(got[k][i], canon(want.cols[k][i]), "col {k} idx {i} D={}", edges[i >> cv]);
        }
    }
    release_gen(layer, inst_id).expect("scrub");

    // Source gate: ReqHold::finish() exists, runs on p_commit and before cp.be.open in finish_layer.
    let src = include_str!("../../skel/full.rs");
    assert!(src.contains("fn finish(self) -> Result<(), String>"), "ReqHold::finish missing");
    assert!(src.matches(".lent.req_hold.take()").count() >= 3, "p_commit, pre-open, and finish_layer must call finish()");
    let fin_at = src.find("fn finish_layer(").expect("finish_layer");
    let fin_body = &src[fin_at..];
    let pre_open_take = fin_body.find("s.lent.req_hold.take()").expect("pre-open req_hold.take()");
    let c2p_open = fin_body.find("cp.be.open(").expect("cp.be.open");
    assert!(pre_open_take < c2p_open, "ReqHold must release + scrub before cp.be.open (C4-MEM headroom)");
    assert!(src.contains("if !std::thread::panicking()"), "Drop must panic on scrub failure outside unwind");
    let mut_src = src.replace(".lent.req_hold.take()", ".lent.req_hold_removed");
    assert_eq!(mut_src.matches(".lent.req_hold.take()").count(), 0, "control: missing finish() caught");
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn build_heads_av_matches_honest_and_refuses() {
    use ark_ff::Field;
    use crate::gpu1to1::ak3::{Class, DevBuf, Stream};
    use crate::gpu1to1::ak3_mem;
    use crate::gpu1to1::core::B;
    use crate::gpu1to1::req_dev::*;
    use zkml_reduction::fasr_next::field::canon;
    use zkml_reduction::fasr_next::harness::req_witness_honest;
    use zkml_reduction::fasr_next::requant::ReqInst;
    use zkml_verifier::fasr_next::{REQ_DMB, REQ_FORM_H, REQ_ORDER_AVN, REQ_QB, ReqParams};
    let (nv, rv) = (8u32, 4u32);
    let n = 1usize << nv;
    let cv = nv - rv;
    let d: Vec<u64> = (0..(1usize << rv)).map(|r| 7 + (r as u64) * 19 + ((r == 3) as u64) * 1000).collect();
    let cfg = [(9u32, 0u32), (12u32, 2u32), (16u32, 10u32)];
    let mut ris = Vec::new();
    let mut nums = Vec::new();
    let mut av_bufs = Vec::new();
    for (hi, &(vf, up)) in cfg.iter().enumerate() {
        let ri = ReqInst {
            p: ReqParams {
                head: hi as u16,
                out_frac: vf + up,
                num_frac: vf,
                dmb: REQ_DMB,
                qb: REQ_QB,
                n_vars: nv,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars: rv,
            d: d.clone(),
        };
        let inv_vf = B::from(2u64).pow([u64::from(vf)]).inverse().expect("inv");
        let num: Vec<i128> = (0..n)
            .map(|i| {
                let s = ((i as i128 * 31 + hi as i128 * 7) % 97) - 48;
                if i == 0 { 0 } else { s * ((d[i >> cv] as i128) / 3 + 1) }
            })
            .collect();
        let av_u64: Vec<u64> = num
            .iter()
            .map(|&v| {
                let fv = if v < 0 { -B::from((-v) as u64) } else { B::from(v as u64) };
                crate::spec_gl::to_u64(fv * inv_vf)
            })
            .collect();
        let db = DevBuf::<u64>::upload_on(&av_u64, Class::Secret, Stream::compute()).expect("av upload");
        ris.push(ri);
        nums.push(num);
        av_bufs.push(db);
    }
    let mut set = ReqSet::new().expect("engine");
    set.reserve(&ris).expect("reserve");
    let items: Vec<_> = ris
        .iter()
        .zip(av_bufs.iter())
        .zip(cfg.iter())
        .map(|((ri, b), &(vf, up))| (ri, b.ptr(), b.len(), vf, up))
        .collect();
    let res = {
        let _h = ak3_mem::pool_iso::hooks();
        let d2h_before: u64 = ak3_mem::d2h_sites().values().copied().sum();
        let out = set.build_heads_av(&items, 24).expect("launch");
        let d2h_after: u64 = ak3_mem::d2h_sites().values().copied().sum();
        // Only the 3-head public u32 error batch (12 B) may cross D2H.
        assert!(d2h_after - d2h_before <= 64, "unexpected D2H bytes: {}", d2h_after - d2h_before);
        out
    };
    assert_eq!(res.len(), 3);
    for (hi, r) in res.into_iter().enumerate() {
        let hd = r.unwrap_or_else(|e| panic!("head {hi} refused: {e:#x}"));
        set.push(Some(hd));
    }
    let layer = 91u16;
    let inst_id = install(layer, set);
    for (hi, (ri, &(_, up))) in ris.iter().zip(cfg.iter()).enumerate() {
        let z: Vec<i128> = nums[hi].iter().map(|&v| v << up).collect();
        let want = req_witness_honest(ri, 24, &z, &ri.d);
        let got = download(layer, hi).expect("download");
        for k in 0..6 {
            for i in 0..n {
                assert_eq!(got[k][i], canon(want.cols[k][i]), "head {hi} col {k} idx {i}");
            }
        }
    }
    release_gen(layer, inst_id).expect("scrub");

    // Refusal controls: non-canonical av >= P, |num| >= 2^62, |num << up| > HALF, D = 0, m >= 2^qb.
    const P_U64: u64 = 0xFFFF_FFFF_0000_0001;
    let mut bad_nc = vec![0u64; n];
    bad_nc[13] = P_U64;
    let b_nc = DevBuf::<u64>::upload_on(&bad_nc, Class::Secret, Stream::compute()).expect("nc");
    let mut bad_62 = vec![0u64; n];
    let inv9 = B::from(2u64).pow([9u64]).inverse().expect("inv9");
    bad_62[5] = crate::spec_gl::to_u64(B::from(1u64 << 62) * inv9);
    let b_62 = DevBuf::<u64>::upload_on(&bad_62, Class::Secret, Stream::compute()).expect("b62");
    let mut bad_ovf = vec![0u64; n];
    bad_ovf[7] = crate::spec_gl::to_u64(B::from(1u64 << 55) * inv9);
    let b_ovf = DevBuf::<u64>::upload_on(&bad_ovf, Class::Secret, Stream::compute()).expect("ovf");
    let mut ri_bad_d = ris[0].clone();
    ri_bad_d.d[2] = 0;
    let mut ri_q = ris[0].clone();
    ri_q.p.qb = 12;
    let mut bad_q = vec![0u64; n];
    bad_q[0] = crate::spec_gl::to_u64(B::from((1u64 << 14) * d[0]) * inv9);
    let b_q = DevBuf::<u64>::upload_on(&bad_q, Class::Secret, Stream::compute()).expect("q");

    let mut set2 = ReqSet::new().expect("engine2");
    let bad_items = [
        (&ris[0], b_nc.ptr(), n, 9u32, 0u32),
        (&ris[0], b_62.ptr(), n, 9u32, 0u32),
        (&ris[0], b_ovf.ptr(), n, 9u32, 10u32),
        (&ri_bad_d, av_bufs[0].ptr(), n, 9u32, 0u32),
        (&ri_q, b_q.ptr(), n, 9u32, 0u32),
    ];
    let r2 = set2.build_heads_av(&bad_items, 8).expect("launch bad");
    assert_eq!(r2[0].as_ref().err().copied(), Some(E_ZWIDE), "noncanon must set E_ZWIDE");
    assert_eq!(r2[1].as_ref().err().copied(), Some(E_ZWIDE), "|num|>=2^62 must set E_ZWIDE");
    assert_eq!(r2[2].as_ref().err().copied(), Some(E_ZWIDE), "|num<<up|>HALF must set E_ZWIDE");
    assert_eq!(r2[3].as_ref().err().copied(), Some(E_DENOM), "D=0 must set E_DENOM");
    assert_eq!(r2[4].as_ref().err().copied(), Some(E_QWIDE), "m>=2^qb must set E_QWIDE");
    set2.finish().expect("scrub2");
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[test]
fn ak3_dot_batch_matches_dot() {
    use crate::gpu1to1::ak3::Eng;
    let eng = Eng::new().expect("eng");
    let nv = 8usize;
    let n = 1usize << nv;
    let z: Vec<[u64; 3]> = (0..nv).map(|i| [11 + i as u64 * 3, 29 + i as u64 * 5, 47 + i as u64 * 7]).collect();
    let e = eng.eq(&z).expect("eq");
    // 70 columns crosses DOT_BATCH_MAX (64) to exercise multi-chunk batching.
    let cols: Vec<_> = (0..70usize)
        .map(|c| {
            let v: Vec<u64> = (0..n).map(|i| ((i as u64).wrapping_mul(131 + c as u64) ^ (c as u64 * 997)) % 1_000_003).collect();
            eng.upload(&v).expect("up")
        })
        .collect();
    let ptrs: Vec<*const u64> = cols.iter().map(|b| b.ptr()).collect();
    let got = eng.dot_batch(&e, &ptrs, 1).expect("dot_batch");
    assert_eq!(got.len(), cols.len());
    for (i, &p) in ptrs.iter().enumerate() {
        let want = eng.dot(&e, p, 1).expect("dot");
        assert_eq!(got[i], want, "col {i}");
    }
    assert!(eng.dot_batch(&e, &[], 1).expect("empty").is_empty());
}
