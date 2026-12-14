//! MPORTV composed 1-unit tests of the masked rope arm. The honest masked
//! prover is a toy written from the PORTROPE draft form (not its prover code).
use super::*;
use ark_ff::Field;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Goldilocks;
use crate::resident::reduce::masked_port::{
    set_statement, take_closings, MaskedPort, NAME_FINALS_LEN,
};
use crate::resident::reduce::masked_arm::MaskRefusal;
use crate::resident::reduce::lift;
use crate::stark::attn::ext::{gen_rope_weights, GenRopeProofExt};
use crate::sumcheck_ext::SumcheckExtProof;
use crate::resident::reduce::masked_port::tests::{masked_mle, toy_m};
use ark_ff::Zero;

const N: usize = 4;

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}
fn mle(tab: &[E], p: &[E]) -> E {
    crate::sumcheck_ext::eval_ext_mle(tab, p)
}
fn poly(c: &[E], x: E) -> E {
    c.iter().rev().fold(E::zero(), |a, ci| a * x + *ci)
}
fn bits(x: usize, m: usize) -> Vec<E> {
    (0..m).map(|i| b(((x >> i) & 1) as u64)).collect()
}
fn t0() -> Transcript {
    Transcript::new(b"mportv-rope")
}
fn base_tab(seed: u64) -> Vec<B> {
    (0..1usize << N).map(|i| Goldilocks::from(seed + 17 * (i * i) as u64 + 3 * i as u64)).collect()
}

struct Fix {
    c: Vec<B>,
    s: Vec<B>,
    x: Vec<E>,
    w: Vec<E>,
    claim: EvalClaim<E>,
}
fn fix() -> Fix {
    let (c, s) = (base_tab(5), base_tab(91));
    let x: Vec<E> = base_tab(222).iter().map(|&v| lift(v)).collect();
    let point: Vec<E> = (0..N).map(|i| b(40 + 9 * i as u64)).collect();
    let w = gen_rope_weights(&point, &c, &s);
    let value = w.iter().zip(&x).fold(E::zero(), |a, (wi, xi)| a + *wi * *xi);
    Fix { c, s, x, w, claim: EvalClaim { point, value } }
}

struct Sent {
    unit: MaskedPort,
    true_sigma: E,
    g: Vec<E>,
}
/// Masked prover: d = 2, atom 1 on round N-1 raised to 3; form (b) rounds.
fn prove_masked(t: &mut Transcript, w: &[E], x: &[E]) -> Sent {
    let mut degs = vec![2usize; N];
    degs[N - 1] = 3;
    let masks: Vec<Vec<E>> = degs
        .iter()
        .enumerate()
        .map(|(j, &dj)| (0..=dj).map(|e| b(700 + 29 * (j * 8 + e) as u64)).collect())
        .collect();
    let s_at = |p: &[E]| p.iter().zip(&masks).fold(E::zero(), |a, (v, m)| a + poly(m, *v));
    let mu_t = (0..1usize << N).map(|v| s_at(&bits(v, N))).fold(E::zero(), |a, v| a + v);
    let mut view = TView::new(t);
    absorb_ext(&mut view, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(&mut view, MSC_EPS);
    // the real masked form: A = V + m kappa(r_t), t = N-1
    let f_at = |p: &[E]| mle(w, p) * masked_mle(x, toy_m(0), p, N - 1);
    let clear = (0..1usize << N).fold(E::zero(), |a, i| a + mle(w, &bits(i, N)) * mle(x, &bits(i, N)));
    let truth = (0..1usize << N).fold(E::zero(), |a, i| a + f_at(&bits(i, N)));
    let o = clear - truth;
    let (mut g, mut rounds) = (vec![], vec![]);
    for j in 0..N {
        let shift = eps * o * b(1u64 << (j + 1)).inverse().expect("2^j");
        let h = |xv: E| {
            (0..1usize << (N - j - 1))
                .map(|y| {
                    let mut p = g.clone();
                    p.push(xv);
                    p.extend(bits(y, N - j - 1));
                    eps * f_at(&p) + s_at(&p)
                })
                .fold(shift, |a, v| a + v)
        };
        let mut msg = vec![h(b(0))];
        msg.extend((2..=degs[j]).map(|n| h(b(n as u64))));
        absorb_ext(&mut view, SC_ROUND, &msg);
        g.push(E::challenge(&mut view, SC_CH));
        rounds.push(msg);
    }
    let finals = vec![masked_mle(x, toy_m(0), &g, N - 1)];
    let true_sigma = s_at(&g);
    Sent { unit: MaskedPort { mu_t, rounds, finals }, true_sigma, g }
}

fn mk(m: Option<MaskedPort>) -> GenRopeProofExt {
    GenRopeProofExt { sumcheck: SumcheckExtProof { round_polys: vec![] }, x_final: E::zero(), masked: m }
}
fn name(r: MaskRefusal) -> String {
    r.name().to_string()
}

#[test]
fn rope_masked_accepts_closes_and_kills() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.w, &f.x);
    let p = mk(Some(s.unit.clone()));
    let out = rope(N, &f.c, &f.s, &f.claim, &mut t0(), &p).unwrap();
    assert_eq!(out.value, masked_mle(&f.x, toy_m(0), &s.g, N - 1));
    assert_eq!(out.point, s.g);
    let cl = take_closings();
    assert_eq!(cl.len(), 1);
    assert_eq!(cl[0].site, "rope");
    assert_eq!(cl[0].sigma, s.true_sigma);
    assert!(verify(N, &f.c, &f.s, &f.claim, &mut t0(), &p).is_some());
    take_closings();
    let why = |p: &GenRopeProofExt| rope(N, &f.c, &f.s, &f.claim, &mut t0(), p).err().map(|e| e.why);
    // missing masked tail under Part F (clear form)
    assert_eq!(why(&mk(None)), Some(name(MaskRefusal::NoMuT)));
    assert!(verify(N, &f.c, &f.s, &f.claim, &mut t0(), &mk(None)).is_none());
    // clear final in a masked unit
    let mut q = mk(Some(s.unit.clone()));
    q.x_final = b(1);
    assert_eq!(why(&q), Some(name(MaskRefusal::ClearFinal)));
    let mut q = mk(Some(s.unit.clone()));
    q.sumcheck.round_polys.push([E::zero(); 3]);
    assert_eq!(why(&q), Some(name(MaskRefusal::ClearFinal)));
    // wrong round count
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds.pop();
    assert_eq!(why(&q), Some(name(MaskRefusal::RoundCount)));
    // wrong round length
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds[0].push(b(1));
    assert_eq!(why(&q), Some(name(MaskRefusal::LenOffTable)));
    // wrong finals count
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().finals.push(b(1));
    assert_eq!(why(&q), Some(NAME_FINALS_LEN.to_string()));
    // wrong final: accepted here, sigma moves (the closing kills it)
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().finals[0] += b(1);
    assert!(why(&q).is_none());
    assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma);
    // wrong round poly: refused, or the closing moves
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds[N - 1][0] += b(1);
    take_closings();
    assert!(why(&q).is_none(), "wrong round poly accepted by the arm");
    assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma, "wrong round poly");
    // wrong claim value moves sigma
    let mut c2 = f.claim.clone();
    c2.value += b(1);
    take_closings();
    assert!(rope(N, &f.c, &f.s, &c2, &mut t0(), &p).is_ok(), "wrong claim value");
    assert_ne!(take_closings()[0].sigma, s.true_sigma, "wrong claim value");
    // arity and table shape
    let mut c3 = f.claim.clone();
    c3.point.pop();
    assert_eq!(rope(N, &f.c, &f.s, &c3, &mut t0(), &p).err().map(|e| e.why), Some(NAME_ARITY.to_string()));
    assert_eq!(
        rope(N, &f.c[1..], &f.s, &f.claim, &mut t0(), &p).err().map(|e| e.why),
        Some(NAME_ROPE_TABLE.to_string())
    );
    // block under a switch that is off
    set_statement(false);
    assert_eq!(why(&p), Some(name(MaskRefusal::Unmasked)));
}

/// Mutant: phi off by a factor must move sigma (the test above would FAIL).
#[test]
fn rope_phi_mutant_dies() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.w, &f.x);
    let p = mk(Some(s.unit.clone()));
    rope(N, &f.c, &f.s, &f.claim, &mut t0(), &p).unwrap();
    assert_eq!(take_closings()[0].sigma, s.true_sigma, "control");
    super::MUTANT_PHI_X2.with(|m| m.set(true));
    rope(N, &f.c, &f.s, &f.claim, &mut t0(), &p).unwrap();
    let got = take_closings()[0].sigma;
    super::MUTANT_PHI_X2.with(|m| m.set(false));
    assert_ne!(got, s.true_sigma, "mutant survived");
}

/// Clear control: statement off, no tail, the clear verifier runs and accepts.
#[test]
fn rope_clear_path_verifies_with_part_f_off() {
    set_statement(false);
    let f = fix();
    // clear prover, form (a) (s(1) kept): degree-2 rounds, LSB first
    let mut t = t0();
    let (mut w, mut x) = (f.w.clone(), f.x.clone());
    let mut rounds = vec![];
    let mut claim = f.claim.value;
    let mut pt = vec![];
    for _ in 0..N {
        let half = w.len() / 2;
        let ev = |xv: E| {
            (0..half).fold(E::zero(), |a, k| {
                let wv = w[2 * k] + xv * (w[2 * k + 1] - w[2 * k]);
                let xx = x[2 * k] + xv * (x[2 * k + 1] - x[2 * k]);
                a + wv * xx
            })
        };
        let rp = [ev(b(0)), ev(b(1)), ev(b(2))];
        assert_eq!(rp[0] + rp[1], claim);
        crate::sumcheck_ext::round_msg3(&rp, claim, &mut t).unwrap();
        let r = crate::goldilocks::challenge_goldilocks2(&mut t);
        claim = crate::sumcheck_ext::interp3(&rp, r);
        w = crate::sumcheck_ext::fold_ext(&w, r);
        x = crate::sumcheck_ext::fold_ext(&x, r);
        pt.push(r);
        rounds.push(rp);
    }
    let p = GenRopeProofExt { sumcheck: SumcheckExtProof { round_polys: rounds }, x_final: x[0], masked: None };
    let out = verify(N, &f.c, &f.s, &f.claim, &mut t0(), &p).expect("clear honest");
    assert_eq!(out.value, x[0]);
    let mut bad = p.clone();
    bad.x_final += b(1);
    assert!(verify(N, &f.c, &f.s, &f.claim, &mut t0(), &bad).is_none());
}

/// Wire: flag-off layout is a prefix; the masked tail round-trips; census pin.
#[test]
fn rope_wire_round_trip_and_census_pin() {
    use crate::proof_wire::{masked_tail_len, ProofWire};
    use zkml_verifier::wire::Reader;
    let f = fix();
    let s = prove_masked(&mut t0(), &f.w, &f.x);
    let on = mk(Some(s.unit.clone()));
    let off = mk(None);
    let (mut w_off, mut w_on) = (vec![], vec![]);
    off.put(&mut w_off);
    on.put(&mut w_on);
    assert!(w_on.len() > w_off.len());
    assert_eq!(&w_on[..w_off.len()], &w_off[..]);
    assert_eq!(masked_tail_len(&on.masked), w_on.len() - w_off.len());
    assert_eq!(masked_tail_len(&None), 0);
    set_statement(false);
    let mut r = Reader::new(&w_off);
    assert!(GenRopeProofExt::get(&mut r).unwrap().masked.is_none());
    r.finish().unwrap();
    set_statement(true);
    let mut r = Reader::new(&w_on);
    let d = GenRopeProofExt::get(&mut r).unwrap();
    r.finish().unwrap();
    assert_eq!(d.masked, on.masked);
    set_statement(false);
    let mut r = Reader::new(&w_on);
    let _ = GenRopeProofExt::get(&mut r).unwrap();
    assert!(r.finish().is_err());
}

/// Bytes per unit at the 1x128x1 size (18 rounds, one raised to 3: 37 E, 1 final).
#[test]
fn rope_unit_bytes_at_dev_shape() {
    use crate::proof_wire::ProofWire;
    let rounds: Vec<Vec<E>> = (0..18).map(|j| vec![b(1); if j == 17 { 3 } else { 2 }]).collect();
    let unit = MaskedPort { mu_t: b(1), rounds, finals: vec![b(1)] };
    let mut w = vec![];
    mk(Some(unit)).put(&mut w);
    println!("rope unit n=18: {} B", w.len());
    assert_eq!(w.len(), 1128);
}

/// Clear-final control: clear mle finals are not the honest masked unit.
#[test]
fn clear_finals_control_moves_sigma_rope() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.w, &f.x);
    assert_ne!(s.unit.finals[0], mle(&f.x, &s.g), "masked final differs from clear");
    let mut u = s.unit.clone();
    u.finals = vec![mle(&f.x, &s.g)];
    let r = rope(N, &f.c, &f.s, &f.claim, &mut t0(), &mk(Some(u)));
    assert!(r.is_err() || take_closings()[0].sigma != s.true_sigma);
}
