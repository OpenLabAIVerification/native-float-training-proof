//! P4A: the port prover writes round form (b) at statement version 4
//! (spec 11.9b (b)). This process adopts version 4, so it holds only these tests.
#![cfg(feature = "field_k3")]

mod p4a_form_b_common;
use ark_ff::{One, Zero};
use ark_std::UniformRand;
use p4a_form_b_common::*;
use std::sync::Once;
use zkml_proto::sumcheck_ext as sc;
use zkml_reduction::goldilocks::{challenge_goldilocks2, Goldilocks};
use zkml_reduction::proof_wire::{put_e, ProofWire};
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

fn rounds2(p: &sc::SumcheckExtProof) -> Vec<Vec<E>> {
    p.round_polys.iter().map(|r| written(r, true)).collect()
}
fn rounds3(p: &sc::Sumcheck3ExtProof) -> Vec<Vec<E>> {
    p.round_polys.iter().map(|r| written(r, true)).collect()
}

#[test]
fn degree_2_ext_round_trip() {
    v4();
    let mut r = rng(1);
    for n in [1usize, 2, 5, 8] {
        let (f, g) = (rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r));
        let mut tp = Transcript::new(b"p4a-fb");
        let (sum, proof, point, ff, gf) = sc::prove_ext(&f, &g, &mut tp);
        let w = rounds2(&proof);
        assert!(w.iter().all(|x| x.len() == 2), "2 values per round");
        let mut tv = Transcript::new(b"p4a-fb");
        let (vp, fin) = verify_rounds(sum, &w, 2, true, &mut tv).expect("verify");
        assert_eq!(vp, point, "n={n} point");
        assert_eq!(fin, ff * gf, "n={n} final");
        assert_eq!(ff, mle(&f, &point));
        assert_eq!(gf, mle(&g, &point));
        // The 2 transcripts end in the same state.
        assert_eq!(challenge_goldilocks2(&mut tp), challenge_goldilocks2(&mut tv));
    }
}

#[test]
fn degree_2_base_round_trip() {
    v4();
    let mut r = rng(2);
    for n in [1usize, 4, 7] {
        let f: Vec<Goldilocks> = (0..1 << n).map(|_| Goldilocks::rand(&mut r)).collect();
        let g: Vec<Goldilocks> = (0..1 << n).map(|_| Goldilocks::rand(&mut r)).collect();
        let mut tp = Transcript::new(b"p4a-fb-b");
        let (sum, proof, point, ff, gf) = sc::prove(&f, &g, &mut tp);
        let mut tv = Transcript::new(b"p4a-fb-b");
        let (vp, fin) = verify_rounds(zkml_reduction::goldilocks::lift(sum), &rounds2(&proof), 2, true, &mut tv)
            .expect("verify");
        assert_eq!(vp, point);
        assert_eq!(fin, ff * gf);
        assert_eq!(ff, mle_base(&f, &point));
        assert_eq!(gf, mle_base(&g, &point));
    }
}

#[test]
fn degree_2_batched_instances_round_trip() {
    v4();
    let mut r = rng(3);
    let (m, n) = (3usize, 4usize);
    let fs: Vec<Vec<E>> = (0..m).map(|_| rand_vec(1 << n, &mut r)).collect();
    let gs: Vec<Vec<E>> = (0..m).map(|_| rand_vec(1 << n, &mut r)).collect();
    let mut tp = Transcript::new(b"p4a-fb-bat");
    let (point, proof) = sc::prove_batch_instances_ext(&fs, &gs, &mut tp);
    let sums: Vec<E> = (0..m)
        .map(|h| fs[h].iter().zip(&gs[h]).fold(E::zero(), |a, (&x, &y)| a + x * y))
        .collect();
    let mut tv = Transcript::new(b"p4a-fb-bat");
    tv.absorb_ext_slice(&sums);
    let alpha = challenge_goldilocks2(&mut tv);
    let mut pw = E::one();
    let mut claim = E::zero();
    let mut powers = vec![];
    for s in &sums {
        powers.push(pw);
        claim += pw * *s;
        pw *= alpha;
    }
    let w: Vec<Vec<E>> = proof.round_polys.iter().map(|r| written(r, true)).collect();
    let (vp, fin) = verify_rounds(claim, &w, 2, true, &mut tv).expect("verify");
    assert_eq!(vp, point);
    let got: E = (0..m).map(|h| powers[h] * proof.f_finals[h] * proof.g_finals[h]).sum();
    assert_eq!(fin, got);
    for h in 0..m {
        assert_eq!(proof.f_finals[h], mle(&fs[h], &point));
        assert_eq!(proof.g_finals[h], mle(&gs[h], &point));
    }
}

#[test]
fn degree_3_round_trip() {
    v4();
    let mut r = rng(4);
    for n in [1usize, 3, 6] {
        let (f, g, h) = (rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r));
        let mut tp = Transcript::new(b"p4a-fb-3");
        let (sum, proof, point, ff, gf, hf) = sc::prove3_ext(&f, &g, &h, &mut tp);
        let w = rounds3(&proof);
        assert!(w.iter().all(|x| x.len() == 3), "3 values per round");
        let mut tv = Transcript::new(b"p4a-fb-3");
        let (vp, fin) = verify_rounds(sum, &w, 3, true, &mut tv).expect("verify");
        assert_eq!(vp, point);
        assert_eq!(fin, ff * gf * hf);
        assert_eq!(ff, mle(&f, &point));
        assert_eq!(gf, mle(&g, &point));
        assert_eq!(hf, mle(&h, &point));
        assert_eq!(challenge_goldilocks2(&mut tp), challenge_goldilocks2(&mut tv));
    }
}

/// Each tamper must fail: the omitted point is derived, so a changed value
/// moves the claim chain and the final check or a later round refuses.
#[test]
fn tampered_written_values_are_refused() {
    v4();
    let mut r = rng(5);
    let n = 5usize;
    let (f, g, h) = (rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r));
    let one = E::one();
    // degree 2
    let mut tp = Transcript::new(b"p4a-fb-t2");
    let (sum, proof, _, ff, gf) = sc::prove_ext(&f, &g, &mut tp);
    for round in [0usize, 2, n - 1] {
        for slot in 0..2 {
            let mut w = rounds2(&proof);
            w[round][slot] += one;
            let mut tv = Transcript::new(b"p4a-fb-t2");
            let ok = verify_rounds(sum, &w, 2, true, &mut tv).map(|(_, fin)| fin == ff * gf).unwrap_or(false);
            assert!(!ok, "degree 2 round {round} slot {slot} accepted");
        }
    }
    // degree 3
    let mut tp = Transcript::new(b"p4a-fb-t3");
    let (sum, proof, _, ff, gf, hf) = sc::prove3_ext(&f, &g, &h, &mut tp);
    for round in [0usize, 2, n - 1] {
        for slot in 0..3 {
            let mut w = rounds3(&proof);
            w[round][slot] += one;
            let mut tv = Transcript::new(b"p4a-fb-t3");
            let ok = verify_rounds(sum, &w, 3, true, &mut tv).map(|(_, fin)| fin == ff * gf * hf).unwrap_or(false);
            assert!(!ok, "degree 3 round {round} slot {slot} accepted");
        }
    }
}

/// Form (a) and form (b) refuse each other at the message length, and a
/// form (a) read of the written values fails.
#[test]
fn form_a_and_form_b_refuse_each_other() {
    v4();
    let mut r = rng(6);
    let (f, g) = (rand_vec(32, &mut r), rand_vec(32, &mut r));
    let mut tp = Transcript::new(b"p4a-fb-x");
    let (sum, proof, _, _, _) = sc::prove_ext(&f, &g, &mut tp);
    let mut tv = Transcript::new(b"p4a-fb-x");
    assert!(verify_rounds(sum, &rounds2(&proof), 2, false, &mut tv).is_none(), "form (a) reads form (b)");
    let full: Vec<Vec<E>> = proof.round_polys.iter().map(|r| written(r, false)).collect();
    let mut tv = Transcript::new(b"p4a-fb-x");
    assert!(verify_rounds(sum, &full, 2, true, &mut tv).is_none(), "form (b) reads form (a)");
    // A form (a) verifier on all 3 values: the transcript differs, so the chain fails.
    let mut tv = Transcript::new(b"p4a-fb-x");
    let ok = verify_rounds(sum, &full, 2, false, &mut tv).is_some();
    assert!(!ok, "the version-4 prover absorbed s(1): the form (a) transcript matched");
}

/// The wire carries exactly the written values: 2 (or 3) per round, in order.
#[test]
fn wire_writes_the_written_values() {
    v4();
    let mut r = rng(7);
    let (f, g, h) = (rand_vec(16, &mut r), rand_vec(16, &mut r), rand_vec(16, &mut r));
    let (_, p2, ..) = sc::prove_ext(&f, &g, &mut Transcript::new(b"p4a-fb-w"));
    let (_, p3, ..) = sc::prove3_ext(&f, &g, &h, &mut Transcript::new(b"p4a-fb-w"));
    let mut got = Vec::new();
    p2.put(&mut got);
    let mut want = Vec::new();
    zkml_verifier::wire::put_len(&mut want, p2.round_polys.len());
    for w in rounds2(&p2) {
        for e in w {
            put_e(&mut want, e);
        }
    }
    assert_eq!(got, want, "degree 2 wire");
    let mut got = Vec::new();
    p3.put(&mut got);
    let mut want = Vec::new();
    zkml_verifier::wire::put_len(&mut want, p3.round_polys.len());
    for w in rounds3(&p3) {
        for e in w {
            put_e(&mut want, e);
        }
    }
    assert_eq!(got, want, "degree 3 wire");
}
