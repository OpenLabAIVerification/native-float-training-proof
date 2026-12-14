//! C1a clear-batch guard (CC-40, M-X73 B, P-CLAIM-191): byte 0xF4 AND a site of
//! CLEAR_AT_C1A AND no layer in scope. Composed on `verify_batch_claims_at`.
use super::*;
use crate::goldilocks::Goldilocks;
use crate::resident::reduce::{verify_batch_claims_at, BatchClaimsProof};
use crate::sumcheck_ext::SumcheckExtProof;

const K: usize = 3;
const DEV: u8 = zkml_verifier::fasr_next::STMT_DEV;

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}
fn t0() -> Transcript {
    Transcript::new(b"c1a-clear-test")
}
fn mle(tab: &[E], p: &[E]) -> E {
    let w = eq_weights_ext(p);
    // eq_weights_ext index bit i <-> p[i] is the order the verifier's eq_eval_ext uses
    tab.iter().zip(&w).fold(E::zero(), |a, (f, w)| a + *f * *w)
}

/// Honest CLEAR batch prover (written from the verifier's FS order).
fn honest() -> (Vec<EvalClaim<E>>, BatchClaimsProof) {
    let f: Vec<E> = (0..1usize << K).map(|i| b(7 + 11 * (i * i) as u64 + i as u64)).collect();
    let claims: Vec<EvalClaim<E>> = [5u64, 9, 21]
        .iter()
        .map(|&sd| {
            let point: Vec<E> = (0..K).map(|i| b(sd + 3 * i as u64)).collect();
            EvalClaim { value: mle(&f, &point), point }
        })
        .collect();
    let mut t = t0();
    crate::stark::attn::ext::absorb_eval_claims(&mut t, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(&mut t);
    let mut w = vec![E::zero(); 1 << K];
    let mut pw = E::one();
    for c in &claims {
        for (i, wi) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *wi;
        }
        pw *= alpha;
    }
    let (mut w, mut f) = (w, f);
    let mut rounds = vec![];
    for _ in 0..K {
        let h = w.len() / 2;
        let mut s = [E::zero(); 3];
        for j in 0..h {
            for (c, sc) in s.iter_mut().enumerate() {
                let cc = b(c as u64);
                let wv = w[2 * j] + cc * (w[2 * j + 1] - w[2 * j]);
                let fv = f[2 * j] + cc * (f[2 * j + 1] - f[2 * j]);
                *sc += wv * fv;
            }
        }
        if crate::skel::v4port::round_form_b() {
            t.absorb_ext_slice(&[s[0], s[2]]);
        } else {
            t.absorb_ext_slice(&s);
        }
        rounds.push(s);
        let r = crate::goldilocks::challenge_goldilocks2(&mut t);
        w = (0..h).map(|j| w[2 * j] + r * (w[2 * j + 1] - w[2 * j])).collect();
        f = (0..h).map(|j| f[2 * j] + r * (f[2 * j + 1] - f[2 * j])).collect();
    }
    let proof = BatchClaimsProof { sumcheck: SumcheckExtProof { round_polys: rounds }, f_final: f[0], masked: None };
    (claims, proof)
}

pub(super) fn run(site: &str) -> bool {
    let (claims, proof) = honest();
    verify_batch_claims_at(site, K, &claims, &mut t0(), &proof).is_some()
}

#[test]
fn list_is_exactly_the_two_c1a_sites() {
    assert_eq!(CLEAR_AT_C1A, &["logit_row_batch", "rowscale_batch"]);
}

#[test]
fn check_names_each_refusal() {
    for s in CLEAR_AT_C1A {
        assert_eq!(clear_site_check(DEV, s, None), Ok(()));
        assert_eq!(clear_site_check(DEV, s, Some(0)), Err(NAME_CLEAR_LAYER));
        for byte in [4u8, 5, 6, 0] {
            assert_eq!(clear_site_check(byte, s, None), Err(NAME_CLEAR_BYTE), "byte {byte}");
        }
    }
    // head x_final (head/sound.rs:432), the unsited "batch", a layer site
    for s in ["x_final_batch", "batch", "normed_batch", "k_batch"] {
        assert_eq!(clear_site_check(DEV, s, None), Err(NAME_CLEAR_SITE), "{s}");
    }
}

#[test]
fn composed_verifier_guard() {
    // control: the planted batch is a genuine clear sum-check (accepted outside Part F)
    set_statement_byte(4);
    assert!(run("batch"), "control: honest clear batch verifies at byte 4");
    set_statement_byte(DEV);
    crate::skel::v4port::begin();
    let mut n = 0;
    for s in CLEAR_AT_C1A {
        assert!(run(s), "honest clear batch at {s}");
        n += 1;
    }
    assert_eq!(n, 2);
    // not on the list: refused (head x_final, unsited, layer sites)
    for s in ["x_final_batch", "batch", "normed_batch"] {
        assert!(!run(s), "clear batch at {s} must be refused");
    }
    // listed site inside a layer scope: refused
    crate::skel::v4port::set_layer(0);
    for s in CLEAR_AT_C1A {
        assert!(!run(s), "clear batch at {s} inside layer 0 must be refused");
    }
    crate::skel::v4port::begin();
    // bytes 5 and 6: the clear form is refused at the listed sites
    for byte in [5u8, 6] {
        set_statement_byte(byte);
        for s in CLEAR_AT_C1A {
            assert!(!run(s), "byte {byte} site {s}");
        }
    }
    set_statement_byte(DEV);
    // flip: a masked batch at a listed site is not the clear form and stays on the masked arm
    let (claims, mut proof) = honest();
    proof.sumcheck.round_polys[0][0] += b(1);
    assert!(verify_batch_claims_at("logit_row_batch", K, &claims, &mut t0(), &proof).is_none(), "tampered clear refused");
    // flip: the same site with masked Some is refused by NAME (control: clear form passes above)
    let (claims, mut flip) = honest();
    flip.masked = Some(MaskedPort { mu_t: b(1), rounds: vec![], finals: vec![] });
    for s in CLEAR_AT_C1A {
        assert!(verify_batch_claims_at(s, K, &claims, &mut t0(), &flip).is_none(), "flip at {s}");
    }
    set_statement(false);
}

/// Verifier twin of take_cur_layer: the post-loop head batches run with the
/// layer taken out; with the layer left in scope the same batch is refused.
#[test]
fn post_loop_batch_takes_the_layer_out() {
    set_statement(true);
    set_statement_byte(DEV);
    crate::skel::v4port::begin();
    crate::skel::v4port::set_layer(7); // left over from the layer loop
    for s in CLEAR_AT_C1A {
        assert!(!run(s), "control: {s} with a layer in scope is refused");
        assert_eq!(crate::skel::v4port::current_layer(), Some(7));
        let saved = crate::skel::v4port::take_layer();
        assert_eq!(saved, Some(7));
        assert!(run(s), "honest post-loop clear batch at {s}");
        crate::skel::v4port::restore_layer(saved);
        assert_eq!(crate::skel::v4port::current_layer(), Some(7), "layer restored");
    }
    assert_eq!(clear_site_ok("rowscale_batch"), Err(NAME_CLEAR_LAYER));
    set_statement(false);
}
