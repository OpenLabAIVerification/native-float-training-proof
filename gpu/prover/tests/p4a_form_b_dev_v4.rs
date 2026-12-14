//! P4A: the device sum-check loops write and absorb round form (b) at version 4
//! (spec 11.9b (b)). Needs a GPU; this process adopts version 4.
#![cfg(all(feature = "cuda_kernels", feature = "field_k3"))]

mod p4a_form_b_common;
use ark_ff::Zero;
use p4a_form_b_common::*;
use std::sync::Once;
use zkml_proto::gpu_ntt as g;
use zkml_proto::gpu_ref_models as m;
use zkml_proto::sumcheck_ext as sc;
use zkml_reduction::goldilocks::challenge_goldilocks2;
use zkml_reduction::skel::{adopt, stmt_version, Stages};
use zkml_reduction::transcript::Transcript;

fn v4() {
    static O: Once = Once::new();
    O.call_once(|| {
        let st = Stages { full: true, c2p: true, ..Stages::default() };
        adopt(st, 4, None).expect("adopt version 4");
    });
    assert_eq!(stmt_version(), 4);
}

fn wr(rps: &[[E; 4]]) -> Vec<Vec<E>> {
    rps.iter().map(|r| written(r, true)).collect()
}

/// A transcript that absorbed every value (form (a)) must differ.
fn form_a_digest(rps: &[[E; 4]], label: &'static [u8]) -> E {
    let mut t = Transcript::new(label);
    for rp in rps {
        t.absorb_ext_slice(rp);
        let _ = challenge_goldilocks2(&mut t);
    }
    challenge_goldilocks2(&mut t)
}

#[test]
fn sc3_resident_dev_is_form_b() {
    v4();
    let mut r = rng(21);
    for n in [1usize, 2, 9, 12] {
        let len = 1usize << n;
        let (f, gg, h) = (rand_vec(len, &mut r), rand_vec(len, &mut r), rand_vec(len, &mut r));
        let (fr, gr, hr) = (
            g::register_ext(&f).expect("f"),
            g::register_ext(&gg).expect("g"),
            g::register_ext(&h).expect("h"),
        );
        let lb = b"p4a-dev-sc3";
        let mut td = Transcript::new(lb);
        let (cs, proof, point, ff, gf, hf) =
            g::sumcheck3_resident_dev(&fr, &gr, &hr, len, &mut td).expect("device path");
        let mut tm = Transcript::new(lb);
        let (cs_m, rps_m, pt_m, ff_m, gf_m, hf_m) = m::sumcheck3_resident_model(&f, &gg, &h, &mut tm);
        let mut tc = Transcript::new(lb);
        let (cs_c, pc, pt_c, ..) = sc::prove3_ext(&f, &gg, &h, &mut tc);
        assert_eq!((cs, &proof.round_polys, &point), (cs_m, &rps_m, &pt_m), "model n={n}");
        assert_eq!((cs, &proof.round_polys, &point), (cs_c, &pc.round_polys, &pt_c), "cpu n={n}");
        assert_eq!((ff, gf, hf), (ff_m, gf_m, hf_m));
        let w = wr(&proof.round_polys);
        assert!(w.iter().all(|x| x.len() == 3));
        let mut tv = Transcript::new(lb);
        let (vp, fin) = verify_rounds(cs, &w, 3, true, &mut tv).expect("verify form (b)");
        assert_eq!((vp, fin), (point.clone(), ff * gf * hf));
        assert_eq!((ff, gf, hf), (mle(&f, &point), mle(&gg, &point), mle(&h, &point)));
        let (dd, dm, dc, dv) = (
            challenge_goldilocks2(&mut td),
            challenge_goldilocks2(&mut tm),
            challenge_goldilocks2(&mut tc),
            challenge_goldilocks2(&mut tv),
        );
        assert!(dd == dm && dd == dc && dd == dv, "transcript digests n={n}");
        assert_ne!(dd, form_a_digest(&proof.round_polys, lb), "vacuous n={n}");
    }
}

#[test]
fn ftree_layer_dev_is_form_b() {
    v4();
    let mut r = rng(22);
    let lam = rand_vec(1, &mut r)[0];
    for n in [1usize, 3, 10] {
        let len = 1usize << n;
        let eq = rand_vec(len, &mut r);
        let (a0, b0, a1, b1) = (
            rand_vec(len, &mut r),
            rand_vec(len, &mut r),
            rand_vec(len, &mut r),
            rand_vec(len, &mut r),
        );
        let lb = b"p4a-dev-ftree";
        let mut td = Transcript::new(lb);
        let (rps, point, a0y, b0y, a1y, b1y) =
            g::ftree_layer_sumcheck_gpu(&eq, &a0, &b0, &a1, &b1, lam, &mut td).expect("device path");
        let mut tm = Transcript::new(lb);
        let (rps_m, pt_m, a0m, b0m, a1m, b1m) = m::ftree_layer_model(&eq, &a0, &b0, &a1, &b1, lam, &mut tm);
        assert_eq!((&rps, &point), (&rps_m, &pt_m), "model n={n}");
        assert_eq!((a0y, b0y, a1y, b1y), (a0m, b0m, a1m, b1m));
        let mut claim = E::zero();
        for i in 0..len {
            claim += eq[i] * (a0[i] * b1[i] + a1[i] * b0[i] + lam * b0[i] * b1[i]);
        }
        let w = wr(&rps);
        assert!(w.iter().all(|x| x.len() == 3));
        let mut tv = Transcript::new(lb);
        let (vp, fin) = verify_rounds(claim, &w, 3, true, &mut tv).expect("verify form (b)");
        assert_eq!(vp, point);
        let want = mle(&eq, &point) * (a0y * b1y + a1y * b0y + lam * b0y * b1y);
        assert_eq!(fin, want, "final claim n={n}");
        assert_eq!(mle(&b0, &point), b0y);
        let (dd, dm, dv) = (
            challenge_goldilocks2(&mut td),
            challenge_goldilocks2(&mut tm),
            challenge_goldilocks2(&mut tv),
        );
        assert!(dd == dm && dd == dv, "transcript digests n={n}");
        assert_ne!(dd, form_a_digest(&rps, lb), "vacuous n={n}");
    }
}

#[test]
fn sc2_resident_dev_is_form_b() {
    v4();
    let mut r = rng(23);
    for n in [1usize, 5, 11] {
        let len = 1usize << n;
        let (f, gg) = (rand_vec(len, &mut r), rand_vec(len, &mut r));
        let lb = b"p4a-dev-sc2";
        let mut td = Transcript::new(lb);
        let (cs, proof, point, ff, gf) = g::prove_ext_gpu(&f, &gg, &mut td);
        let mut tc = Transcript::new(lb);
        let (cs_c, pc, pt_c, ..) = sc::prove_ext(&f, &gg, &mut tc);
        assert_eq!((cs, &proof.round_polys, &point), (cs_c, &pc.round_polys, &pt_c), "n={n}");
        let w: Vec<Vec<E>> = proof.round_polys.iter().map(|r| written(r, true)).collect();
        assert!(w.iter().all(|x| x.len() == 2));
        let mut tv = Transcript::new(lb);
        let (vp, fin) = verify_rounds(cs, &w, 2, true, &mut tv).expect("verify form (b)");
        assert_eq!((vp, fin), (point, ff * gf));
        let (dd, dc, dv) = (
            challenge_goldilocks2(&mut td),
            challenge_goldilocks2(&mut tc),
            challenge_goldilocks2(&mut tv),
        );
        assert!(dd == dc && dd == dv, "transcript digests n={n}");
    }
}
