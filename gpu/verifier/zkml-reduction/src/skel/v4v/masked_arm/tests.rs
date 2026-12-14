//! ZB-06 DEV: honest ACCEPT of a masked unit through the statement chain,
//! 1 named refusal with its kill, and positive controls.
use super::*;
use ark_ff::Field;
use crate::fasr_next::fs::Blake3Chain;
use crate::goldilocks::{lift, Goldilocks};
use crate::resident::reduce::masked_port::tests::{masked_mle, toy_m};
use ark_ff::{One, Zero};

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}

fn chain() -> Blake3Chain {
    Blake3Chain::new(b"zb06-dev", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32])
}

fn mle(tab: &[E], p: &[E]) -> E {
    tab.iter().enumerate().fold(E::zero(), |acc, (x, v)| {
        acc + *v * p.iter().enumerate().fold(E::one(), |w, (i, pi)| w * if (x >> i) & 1 == 1 { *pi } else { E::one() - *pi })
    })
}

fn poly(c: &[E], x: E) -> E {
    c.iter().rev().fold(E::zero(), |a, ci| a * x + *ci)
}

/// The refusal of a result whose Ok type has no Debug (mask-carrying).
fn refused<T, X>(r: Result<T, X>, what: &str) -> X {
    match r {
        Ok(_) => panic!("accepted, want a refusal: {what}"),
        Err(e) => e,
    }
}

const K: usize = 3;
/// Round K-1 is raised: the masked atom a sits at t = K-1.
const DEGS: [usize; K] = [2, 2, 3];

struct Prover {
    a: Vec<E>,
    bb: Vec<E>,
    masks: Vec<Vec<E>>,
}

struct Sent {
    claim: E,
    mu_t: E,
    rounds: Vec<Vec<E>>,
    finals: Vec<E>,
    true_sigma: E,
    clear: Vec<E>,
}

impl Prover {
    fn new() -> Self {
        let n = 1usize << K;
        Self {
            a: (0..n).map(|i| b(3 + 5 * (i * i) as u64)).collect(),
            bb: (0..n).map(|i| b(11 + 7 * i as u64)).collect(),
            masks: DEGS.iter().enumerate().map(|(j, &d)| (0..=d).map(|e| b(1000 + 31 * (j * 8 + e) as u64)).collect()).collect(),
        }
    }
    fn s_at(&self, p: &[E]) -> E {
        p.iter().zip(&self.masks).fold(E::zero(), |a, (x, m)| a + poly(m, *x))
    }
    fn prove(&self, ch: &mut Blake3Chain) -> Sent {
        let bits = |x: usize, m: usize| (0..m).map(|i| b(((x >> i) & 1) as u64)).collect::<Vec<_>>();
        let claim = (0..1usize << K).fold(E::zero(), |a, x| a + self.a[x] * self.bb[x]);
        // the real masked form: A = V + m kappa(r_t) for atom a, t = K-1
        let f_at = |p: &[E]| masked_mle(&self.a, toy_m(0), p, K - 1) * mle(&self.bb, p);
        let truth = (0..1usize << K).fold(E::zero(), |a, x| a + f_at(&bits(x, K)));
        let o = claim - truth;
        let mu_t = (0..1usize << K).fold(E::zero(), |a, x| a + self.s_at(&bits(x, K)));
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = E::challenge(ch, MSC_EPS);
        let (mut r, mut rounds) = (vec![], vec![]);
        for j in 0..K {
            let shift = eps * o * b(1u64 << (j + 1)).inverse().expect("2^j");
            let h = |y: u64| {
                let mut acc = shift;
                for x in 0..1usize << (K - j - 1) {
                    let mut p = r.clone();
                    p.push(b(y));
                    p.extend(bits(x, K - j - 1));
                    acc += eps * f_at(&p) + self.s_at(&p);
                }
                acc
            };
            let mut msg = vec![h(0), h(2)];
            if j == K - 1 {
                msg.push(h(3));
            }
            absorb_ext(ch, SC_ROUND, &msg);
            r.push(E::challenge(ch, SC_CH));
            rounds.push(msg);
        }
        Sent { claim, mu_t, rounds, finals: vec![masked_mle(&self.a, toy_m(0), &r, K - 1), mle(&self.bb, &r)], true_sigma: self.s_at(&r), clear: vec![mle(&self.a, &r), mle(&self.bb, &r)] }
    }
}

fn run(masked_statement: bool, s: &Sent, mu_t: Option<E>) -> Result<MaskedOut, Refused> {
    let unit = MaskedUnit { mu_t, rounds: &s.rounds, finals: &s.finals };
    verify_unit(&mut chain(), masked_statement, s.claim, &DEGS, &[2], &unit, |_, f| f[0] * f[1])
}

fn honest() -> Sent {
    Prover::new().prove(&mut chain())
}

#[test]
fn honest_masked_unit_is_accepted_and_sigma_is_the_mask_residual() {
    let s = honest();
    let o = run(true, &s, Some(s.mu_t)).expect("honest ACCEPT");
    assert_eq!(o.sigma, s.true_sigma, "sigma = s(point)");
    assert_eq!(o.checked, K + 1, "round and relation checks counted");
    assert_eq!(o.kappas.len(), 1);
}

#[test]
fn positive_control_a_tampered_round_moves_sigma() {
    let mut s = honest();
    s.rounds[1][0] += b(1);
    let o = run(true, &s, Some(s.mu_t)).expect("shape ok");
    assert_ne!(o.sigma, s.true_sigma, "the sigma claim carries the binding");
}

#[test]
fn masked_statement_refuses_an_unmasked_unit_by_name() {
    let s = honest();
    let e = refused(run(true, &s, None), "no mu_t");
    assert_eq!(e.why, core::NAME_NO_MU_T);
    assert_eq!(e.site, V4Site::Statement);
    let e = refused(run(false, &s, Some(s.mu_t)), "mu_t in an open statement");
    assert_eq!(e.why, core::NAME_UNMASKED);
    assert_eq!(e.site, V4Site::Statement);
}

/// Kill: with the site gate off the unmasked-statement refusal is gone.
#[test]
fn kill_gate_off_accepts_the_unit_the_gate_refuses() {
    let s = honest();
    assert!(run(false, &s, Some(s.mu_t)).is_err(), "gate live refuses");
    kill::ARM_GATE_OFF.with(|c| c.set(true));
    let r = run(false, &s, Some(s.mu_t));
    kill::ARM_GATE_OFF.with(|c| c.set(false));
    assert!(r.is_ok(), "mutant: gate off accepts, so the refusal test above kills it");
}

#[test]
fn block_terms_are_checked_by_name() {
    let g = b(5);
    let (ne, nc) = block::block_shape(2).unwrap();
    let t = block::block_terms(g, ne);
    assert_eq!(check_block(g, 2, &t).expect("honest"), nc);
    let mut bad = t.clone();
    bad[0].1 += E::one();
    assert_eq!(check_block(g, 2, &bad).expect_err("tampered").why, block::NAME_BLOCK_EXPANSION);
}

/// Clear-final control: the old toy finals (clear V, no m kappa) are not the
/// honest masked unit: sigma leaves S(g).
#[test]
fn clear_finals_control_moves_sigma() {
    let mut s = honest();
    assert_ne!(s.finals[0], s.clear[0], "masked final differs from clear");
    s.finals = s.clear.clone();
    let o = run(true, &s, Some(s.mu_t)).expect("shape ok");
    assert_ne!(o.sigma, s.true_sigma);
}
