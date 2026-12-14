//! MPORTV composed 1-unit tests of the masked matmul arm. The honest masked
//! prover is a toy written from the PORTMM form (not its prover code).
use super::*;
use ark_ff::Field;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Goldilocks;
use crate::resident::reduce::masked_arm::MaskRefusal;
use crate::resident::reduce::lift;
use crate::resident::reduce::masked_port::{set_statement, take_closings, MaskedPort, NAME_FINALS_LEN};
use crate::sumcheck_ext::SumcheckExtProof;
use crate::resident::reduce::masked_port::tests::{masked_mle, toy_m};

const N: usize = 4;
const NA: usize = 1;
const NB: usize = 2;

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
    Transcript::new(b"mportv-mm")
}
fn tab(seed: u64) -> Vec<E> {
    (0..1usize << N).map(|i| b(seed + 17 * (i * i) as u64 + 3 * i as u64)).collect()
}

struct Fix {
    f: Vec<E>,
    g: Vec<E>,
    claim: EvalClaim<E>,
}
fn fix() -> Fix {
    let (f, g) = (tab(5), tab(91));
    let value = f.iter().zip(&g).fold(E::zero(), |a, (x, y)| a + *x * *y);
    let point: Vec<E> = (0..NA + NB).map(|i| b(40 + 9 * i as u64)).collect();
    Fix { f, g, claim: EvalClaim { point, value } }
}

struct Sent {
    unit: MaskedPort,
    true_sigma: E,
    pt: Vec<E>,
}
/// Masked prover: d = 2, rounds N-2 and N-1 raised to 3; form (b) rounds.
fn prove_masked(t: &mut Transcript, f: &[E], g: &[E]) -> Sent {
    let mut degs = vec![2usize; N];
    degs[N - 1] = 3;
    degs[N - 2] = 3;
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
    // the real masked form: A = V + m kappa(r_t), t = N-1 (f) and N-2 (g)
    let f_at = |p: &[E]| masked_mle(f, toy_m(0), p, N - 1) * masked_mle(g, toy_m(1), p, N - 2);
    let clear = (0..1usize << N).fold(E::zero(), |a, x| a + mle(f, &bits(x, N)) * mle(g, &bits(x, N)));
    let truth = (0..1usize << N).fold(E::zero(), |a, x| a + f_at(&bits(x, N)));
    let o = clear - truth;
    let (mut pt, mut rounds) = (vec![], vec![]);
    for j in 0..N {
        let shift = eps * o * b(1u64 << (j + 1)).inverse().expect("2^j");
        let h = |xv: E| {
            (0..1usize << (N - j - 1))
                .map(|y| {
                    let mut p = pt.clone();
                    p.push(xv);
                    p.extend(bits(y, N - j - 1));
                    eps * f_at(&p) + s_at(&p)
                })
                .fold(shift, |a, v| a + v)
        };
        let mut msg = vec![h(b(0))];
        msg.extend((2..=degs[j]).map(|n| h(b(n as u64))));
        absorb_ext(&mut view, SC_ROUND, &msg);
        pt.push(E::challenge(&mut view, SC_CH));
        rounds.push(msg);
    }
    let finals = vec![masked_mle(f, toy_m(0), &pt, N - 1), masked_mle(g, toy_m(1), &pt, N - 2)];
    let true_sigma = s_at(&pt);
    Sent { unit: MaskedPort { mu_t, rounds, finals }, true_sigma, pt }
}

fn mk(m: Option<MaskedPort>) -> MatmulReduceProof {
    MatmulReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        a_final: E::zero(),
        b_final: E::zero(),
        mu_t: None,
        masked: m,
    }
}
fn name(r: MaskRefusal) -> String {
    r.name().to_string()
}
fn run_mm(c: &EvalClaim<E>, p: &MatmulReduceProof) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    mm(NA, N, NB, c, &mut t0(), p)
}

#[test]
fn mm_masked_accepts_closes_and_kills() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.f, &f.g);
    let p = mk(Some(s.unit.clone()));
    let (ca, cb) = run_mm(&f.claim, &p).unwrap();
    assert_eq!(ca.value, masked_mle(&f.f, toy_m(0), &s.pt, N - 1));
    assert_eq!(cb.value, masked_mle(&f.g, toy_m(1), &s.pt, N - 2));
    let (r_j, r_i) = f.claim.point.split_at(NB);
    let a_pt: Vec<E> = s.pt.iter().chain(r_i).copied().collect();
    let b_pt: Vec<E> = r_j.iter().chain(&s.pt).copied().collect();
    assert_eq!(ca.point, a_pt);
    assert_eq!(cb.point, b_pt);
    let cl = take_closings();
    assert_eq!(cl.len(), 1);
    assert_eq!(cl[0].site, "mm");
    assert_eq!(cl[0].sigma, s.true_sigma);
    assert_eq!(cl[0].finals.len(), 2);
    assert!(verify(NA, N, NB, &f.claim, &mut t0(), &p).is_some());
    take_closings();
    let why = |c: &EvalClaim<E>, p: &MatmulReduceProof| run_mm(c, p).err().map(|e| e.why);
    // statement on, no masked block: refuses by name, never the clear path
    assert_eq!(why(&f.claim, &mk(None)), Some(name(MaskRefusal::NoMuT)));
    assert!(verify(NA, N, NB, &f.claim, &mut t0(), &mk(None)).is_none());
    // clear finals or rounds in a masked unit
    for k in 0..3 {
        let mut q = mk(Some(s.unit.clone()));
        match k {
            0 => q.a_final = b(1),
            1 => q.b_final = b(1),
            _ => q.sumcheck.round_polys.push([E::zero(); 3]),
        }
        assert_eq!(why(&f.claim, &q), Some(name(MaskRefusal::ClearFinal)), "clear field {k}");
    }
    let mut q = mk(Some(s.unit.clone()));
    q.mu_t = Some(b(1));
    assert_eq!(why(&f.claim, &q), Some(NAME_MM_SHELL_MU_T.to_string()));
    // wrong round count, round length, finals count
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds.pop();
    assert_eq!(why(&f.claim, &q), Some(name(MaskRefusal::RoundCount)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds[0].push(b(1));
    assert_eq!(why(&f.claim, &q), Some(name(MaskRefusal::LenOffTable)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().finals.pop();
    assert_eq!(why(&f.claim, &q), Some(NAME_FINALS_LEN.to_string()));
    // sigma must move (the closing kills it; composed-verifier case owed at INTG)
    for fin in 0..2 {
        take_closings();
        let mut q = mk(Some(s.unit.clone()));
        q.masked.as_mut().unwrap().finals[fin] += b(1);
        assert!(why(&f.claim, &q).is_none(), "wrong final {fin} accepted by the arm");
        assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma, "wrong final {fin}");
    }
    for rd in [0, N - 2, N - 1] {
        take_closings();
        let mut q = mk(Some(s.unit.clone()));
        q.masked.as_mut().unwrap().rounds[rd][0] += b(1);
        assert!(why(&f.claim, &q).is_none(), "wrong round {rd}");
        assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma, "wrong round poly {rd}");
    }
    take_closings();
    let mut c2 = f.claim.clone();
    c2.value += b(1);
    assert!(why(&c2, &p).is_none(), "wrong claim value");
    assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma, "wrong claim value");
    // arity and k-variable count
    let mut c3 = f.claim.clone();
    c3.point.pop();
    assert_eq!(why(&c3, &p), Some(NAME_ARITY.to_string()));
    assert_eq!(
        mm(NA, 1, NB, &f.claim, &mut t0(), &p).err().map(|e| e.why),
        Some(NAME_MM_KVARS.to_string())
    );
    // block under a switch that is off
    set_statement(false);
    assert_eq!(why(&f.claim, &p), Some(name(MaskRefusal::Unmasked)));
}

#[test]
fn mm_phi_mutant_dies() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.f, &f.g);
    let p = mk(Some(s.unit.clone()));
    run_mm(&f.claim, &p).unwrap();
    assert_eq!(take_closings()[0].sigma, s.true_sigma, "control");
    super::MUTANT_PHI_X2.with(|m| m.set(true));
    run_mm(&f.claim, &p).unwrap();
    let got = take_closings()[0].sigma;
    super::MUTANT_PHI_X2.with(|m| m.set(false));
    assert_ne!(got, s.true_sigma, "mutant survived");
}

/// Clear control: statement off, no tail, the clear verifier runs and accepts.
#[test]
fn mm_clear_path_verifies_with_part_f_off() {
    set_statement(false);
    let f = fix();
    let mut t = t0();
    let (mut x, mut y) = (f.f.clone(), f.g.clone());
    let mut rounds = vec![];
    let mut claim = f.claim.value;
    for _ in 0..N {
        let half = x.len() / 2;
        let ev = |v: E| {
            (0..half).fold(E::zero(), |a, k| {
                let xv = x[2 * k] + v * (x[2 * k + 1] - x[2 * k]);
                let yv = y[2 * k] + v * (y[2 * k + 1] - y[2 * k]);
                a + xv * yv
            })
        };
        let rp = [ev(b(0)), ev(b(1)), ev(b(2))];
        assert_eq!(rp[0] + rp[1], claim);
        crate::sumcheck_ext::round_msg3(&rp, claim, &mut t).unwrap();
        let r = crate::goldilocks::challenge_goldilocks2(&mut t);
        claim = crate::sumcheck_ext::interp3(&rp, r);
        x = crate::sumcheck_ext::fold_ext(&x, r);
        y = crate::sumcheck_ext::fold_ext(&y, r);
        rounds.push(rp);
    }
    let mut p = mk(None);
    p.sumcheck = SumcheckExtProof { round_polys: rounds };
    p.a_final = x[0];
    p.b_final = y[0];
    let (ca, cb) = verify(NA, N, NB, &f.claim, &mut t0(), &p).expect("clear honest");
    assert_eq!((ca.value, cb.value), (x[0], y[0]));
    let mut bad = p;
    bad.a_final += b(1);
    assert!(verify(NA, N, NB, &f.claim, &mut t0(), &bad).is_none());
}

/// Wire: flag-off layout is a prefix; the masked tail round-trips; census pin.
#[test]
fn mm_wire_round_trip_and_census_pin() {
    use crate::proof_wire::{masked_tail_len, ProofWire};
    use zkml_verifier::wire::Reader;
    let f = fix();
    let s = prove_masked(&mut t0(), &f.f, &f.g);
    let on = mk(Some(s.unit.clone()));
    let off = mk(None);
    let (mut w_off, mut w_on) = (vec![], vec![]);
    off.put(&mut w_off);
    on.put(&mut w_on);
    assert!(w_on.len() > w_off.len());
    assert_eq!(&w_on[..w_off.len()], &w_off[..]);
    assert_eq!(masked_tail_len(&on.masked), w_on.len() - w_off.len());
    set_statement(false);
    let mut r = Reader::new(&w_off);
    assert!(MatmulReduceProof::get(&mut r).unwrap().masked.is_none());
    r.finish().unwrap();
    set_statement(true);
    let mut r = Reader::new(&w_on);
    let d = MatmulReduceProof::get(&mut r).unwrap();
    r.finish().unwrap();
    assert_eq!(d.masked, on.masked);
    // the weight-side reader never reads the tail
    let mut r = Reader::new(&w_off);
    assert!(MatmulReduceProof::get_w(&mut r).unwrap().masked.is_none());
    r.finish().unwrap();
    set_statement(false);
    let mut r = Reader::new(&w_on);
    let _ = MatmulReduceProof::get(&mut r).unwrap();
    assert!(r.finish().is_err());
}

/// T-DEV-1: the shell of a masked mm unit is the None arm: every shell byte
/// is zero except the 8 B round count (0); a nonzero shell byte or a mu_t is
/// refused by name; the None-arm shell passes (control).
#[test]
fn mm_shell_is_none_arm() {
    use crate::proof_wire::ProofWire;
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.f, &f.g);
    let p = mk(Some(s.unit.clone()));
    let mut w = vec![];
    p.put(&mut w);
    // shell = bytes before the masked tail
    let mut shell = vec![];
    mk(None).put(&mut shell);
    assert!(!shell.is_empty());
    assert_eq!(&w[..shell.len()], &shell[..]);
    let nz: Vec<usize> = shell.iter().enumerate().filter(|(_, b)| **b != 0).map(|(i, _)| i).collect();
    assert!(nz.is_empty(), "nonzero shell bytes at {nz:?}");
    println!("mm shell bytes {} (all zero), total unit bytes {}", shell.len(), w.len());
    assert!(run_mm(&f.claim, &p).is_ok(), "control: None-arm shell passes");
    take_closings();
    let why = |q: &MatmulReduceProof| run_mm(&f.claim, q).err().map(|e| e.why);
    for k in 0..4 {
        let mut q = mk(Some(s.unit.clone()));
        match k {
            0 => q.a_final = b(1),
            1 => q.b_final = b(1),
            2 => q.sumcheck.round_polys.push([E::zero(); 3]),
            _ => q.mu_t = Some(E::zero()),
        }
        let want = if k == 3 { NAME_MM_SHELL_MU_T.to_string() } else { name(MaskRefusal::ClearFinal) };
        assert_eq!(why(&q), Some(want), "shell mutation {k}");
    }
}

/// Bytes per unit at the 1x128x1 sizes (n = 6 scores, 12 av; text E-31 sizes):
/// wire lengths only, so the round contents are placeholders.
#[test]
fn mm_unit_bytes_at_dev_shape() {
    use crate::proof_wire::ProofWire;
    for (n, want) in [(6usize, 528usize), (12, 864)] {
        let rounds: Vec<Vec<E>> = (0..n)
            .map(|j| vec![b(1); if j + 2 >= n { 3 } else { 2 }])
            .collect();
        let unit = MaskedPort { mu_t: b(1), rounds, finals: vec![b(1), b(1)] };
        let mut w = vec![];
        mk(Some(unit)).put(&mut w);
        println!("mm unit n={n}: {} B", w.len());
        assert_eq!(w.len(), want);
    }
}

/// Clear-final control: the old toy finals (clear mle values) are not the
/// honest masked unit; the arm refuses or sigma leaves S(g).
#[test]
fn clear_finals_control_moves_sigma_mm() {
    set_statement(true);
    take_closings();
    let f = fix();
    let s = prove_masked(&mut t0(), &f.f, &f.g);
    assert_ne!(s.unit.finals[0], mle(&f.f, &s.pt), "masked final differs from clear");
    let mut u = s.unit.clone();
    u.finals = vec![mle(&f.f, &s.pt), mle(&f.g, &s.pt)];
    let r = run_mm(&f.claim, &mk(Some(u)));
    assert!(r.is_err() || take_closings()[0].sigma != s.true_sigma);
}
