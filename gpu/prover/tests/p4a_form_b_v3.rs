//! P4A: at statement version 3 the port prover writes and absorbs every value
//! `s(0..=d)`, as before round form (b). This process adopts version 3.
#![cfg(feature = "field_k3")]

mod p4a_form_b_common;
use p4a_form_b_common::*;
use zkml_proto::sumcheck_ext as sc;
use zkml_reduction::proof_wire::{put_e, ProofWire};
use zkml_reduction::skel::{adopt, stmt_version, Stages};
use zkml_reduction::transcript::Transcript;

#[test]
fn version_3_writes_every_value() {
    let st = Stages { full: true, ..Stages::default() };
    adopt(st, 3, None).expect("adopt version 3");
    assert_eq!(stmt_version(), 3);
    assert!(!zkml_reduction::sumcheck_form_b::on());
    let mut r = rng(11);
    let n = 5usize;
    let (f, g, h) = (rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r), rand_vec(1 << n, &mut r));
    let mut tp = Transcript::new(b"p4a-v3");
    let (sum, p2, point, ff, gf) = sc::prove_ext(&f, &g, &mut tp);
    let w: Vec<Vec<E>> = p2.round_polys.iter().map(|r| written(r, false)).collect();
    assert!(w.iter().all(|x| x.len() == 3));
    let mut tv = Transcript::new(b"p4a-v3");
    let (vp, fin) = verify_rounds(sum, &w, 2, false, &mut tv).expect("form (a) verify");
    assert_eq!((vp, fin), (point, ff * gf));
    let mut tp = Transcript::new(b"p4a-v3-3");
    let (sum, p3, point, ff, gf, hf) = sc::prove3_ext(&f, &g, &h, &mut tp);
    let w: Vec<Vec<E>> = p3.round_polys.iter().map(|r| written(r, false)).collect();
    let mut tv = Transcript::new(b"p4a-v3-3");
    let (vp, fin) = verify_rounds(sum, &w, 3, false, &mut tv).expect("form (a) verify");
    assert_eq!((vp, fin), (point, ff * gf * hf));
    // wire: 3 and 4 values per round
    let mut got = Vec::new();
    p3.put(&mut got);
    let mut want = Vec::new();
    zkml_verifier::wire::put_len(&mut want, p3.round_polys.len());
    for rp in &p3.round_polys {
        for e in rp {
            put_e(&mut want, *e);
        }
    }
    assert_eq!(got, want);
}
