//! CC-46: masked finals are absorbed into the verifier transcript (SC_FINALS).
//! Test 1 compares the next challenge with a replay; test 2 is a model only.
use super::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::resident::reduce::{verify_hadamard_reduce, HadamardReduceProof};
use crate::sumcheck_ext::Sumcheck3ExtProof;

fn wrap(u: &MaskedPort) -> HadamardReduceProof {
    HadamardReduceProof {
        sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
        a_final: E::zero(),
        b_final: E::zero(),
        masked: Some(u.clone()),
    }
}

// 1 honest toy unit; the finals frame matters only after the unit
fn unit_1() -> (EvalClaim<E>, MaskedPort) {
    let h = had();
    let w = eq_weights_ext(&h.claim.point);
    let s = prove_with(&mut t0(), &w, &[h.a.clone(), h.bb.clone()], K, 2, true);
    (h.claim, s.unit)
}

// Closing and next challenge after the unit (off = old run())
fn arm_then_challenge(u: &MaskedPort, claim: &EvalClaim<E>, off: bool, public: bool) -> (Closing, E) {
    set_statement(true);
    take_closings();
    ABSORB_OFF.with(|c| c.set(off));
    let mut tv = t0();
    let p = wrap(u);
    if public {
        verify_hadamard_reduce(K, claim, &mut tv, &p).expect("unit accepted by the public entry");
    } else {
        hadamard(K, claim, &mut tv, &p).expect("unit accepted by the arm");
    }
    ABSORB_OFF.with(|c| c.set(false));
    set_statement(false);
    let mut cl = take_closings();
    assert_eq!(cl.len(), 1, "1 closing recorded");
    (cl.remove(0), E::challenge(&mut TView::new(&mut tv), SC_CH))
}

// Prover order replay: mu_t, eps, rounds, then (with the frame) the finals
fn replayed_next_challenge(u: &MaskedPort, with_frame: bool) -> E {
    let mut t = t0();
    let mut v = TView::new(&mut t);
    absorb_ext(&mut v, MSC_MU_T, &[u.mu_t]);
    let _eps = E::challenge(&mut v, MSC_EPS);
    for msg in &u.rounds {
        absorb_ext(&mut v, SC_ROUND, msg);
        let _g = E::challenge(&mut v, SC_CH);
    }
    if with_frame {
        absorb_ext(&mut v, SC_FINALS, &u.finals);
    }
    E::challenge(&mut v, SC_CH)
}

fn same_product(u: &MaskedPort) -> MaskedPort {
    let mut q = u.clone();
    let t = b(7);
    q.finals[0] = q.finals[0] * t;
    q.finals[1] = q.finals[1] * t.inverse().expect("7 is invertible");
    assert_eq!(q.finals[0] * q.finals[1], u.finals[0] * u.finals[1], "the forged pair keeps the product");
    assert!(q.finals != u.finals, "the forged pair differs");
    q
}

fn one_final(u: &MaskedPort) -> MaskedPort {
    let mut q = u.clone();
    q.finals[0] = q.finals[0] + E::one();
    assert!(q.finals != u.finals, "the forged pair differs");
    q
}

#[test]
fn cc46_next_challenge_after_unit_1_equals_the_prover_order_replay_and_moves_with_the_finals() {
    let (claim, u) = unit_1();
    let mut cells = 0usize;
    for public in [false, true] {
        // fix on: verifier state equals the replay
        let (_, c_on) = arm_then_challenge(&u, &claim, false, public);
        assert_eq!(c_on, replayed_next_challenge(&u, true), "fix on: verifier and prover-order replay agree after 1 unit");
        // control: the old verifier lands on the replay without the frame
        let (_, c_off) = arm_then_challenge(&u, &claim, true, public);
        assert!(c_on != c_off, "control: the frame changes the next challenge");
        assert_eq!(c_off, replayed_next_challenge(&u, false), "fix off: the old verifier skips the frame");
        assert!(c_on != replayed_next_challenge(&u, false), "control: the replay without the frame differs from the fixed verifier");
        // determinism control
        assert_eq!(c_on, arm_then_challenge(&u, &claim, false, public).1, "control: deterministic");
        cells += 4;
        // a changed final moves the challenge with the frame only
        for (name, forged) in [("same-product pair", same_product(&u)), ("one changed final", one_final(&u))] {
            let (_, f_on) = arm_then_challenge(&forged, &claim, false, public);
            assert!(f_on != c_on, "{name}: the next challenge moves with the frame");
            assert_eq!(f_on, replayed_next_challenge(&forged, true), "{name}: and equals the replay of the forged finals");
            let (_, f_off) = arm_then_challenge(&forged, &claim, true, public);
            assert_eq!(f_off, c_off, "{name}: with the old verifier the next challenge does not move (the gap)");
            cells += 3;
        }
    }
    assert_eq!(cells, 20, "2 entries x 10 cells");
    eprintln!("ZKCLOSE_CC46 next-challenge cells={cells} entries=2 (arm, verify_hadamard_reduce)");
}

#[test]
fn cc46_model_of_an_adaptive_same_product_splice_passes_the_old_run_and_fails_with_the_frame() {
    let (claim, u) = unit_1();
    let batched = |c: E, fin: &[E]| fin[0] + c * fin[1]; // model of the batched opening of the 2 scalar claims
    let mut cells = 0usize;
    for public in [false, true] {
        for off in [true, false] {
            let (hon, c) = arm_then_challenge(&u, &claim, off, public);
            // splice: the prover saw c and sends the other root pair
            let (f0, f1) = (u.finals[0], u.finals[1]);
            let mut forged = u.clone();
            forged.finals[0] = c * f1;
            forged.finals[1] = f0 * c.inverse().expect("c invertible");
            assert!(forged.finals != u.finals, "the spliced pair differs from the honest pair");
            assert_eq!(forged.finals[0] * forged.finals[1], f0 * f1, "same product");
            assert_eq!(batched(c, &forged.finals), batched(c, &u.finals), "same sum at the challenge the prover saw");
            let (cl, c2) = arm_then_challenge(&forged, &claim, off, public);
            // same product: the arm and sigma see nothing
            assert_eq!(cl.sigma, hon.sigma, "sigma is the same: the arm cannot see the splice");
            let accepted = batched(c2, &forged.finals) == batched(c2, &u.finals);
            if off {
                assert_eq!(c2, c, "old run(): the challenge does not depend on the finals");
                assert!(accepted, "old run(): the spliced finals PASS the batched check (the gap)");
            } else {
                assert!(c2 != c, "fix on: the challenge moved with the finals");
                assert!(!accepted, "fix on: the spliced finals FAIL the batched check");
            }
            cells += 3;
        }
    }
    assert_eq!(cells, 12, "2 entries x 2 worlds x 3 cells");
    eprintln!("ZKCLOSE_CC46 splice cells={cells} entries=2 worlds=2 (batched opening modelled, not run)");
}
