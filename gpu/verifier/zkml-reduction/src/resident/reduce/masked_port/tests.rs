//! Composed 1-unit tests: a toy honest masked prover written from the text
//! (D10 degrees, D23 order: mu_t, eps, form (b) rounds, finals), one per site.
use super::*;
use ark_ff::Field;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::absorb_ext;
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Goldilocks;
use crate::resident::reduce::{BatchClaimsProof, HadamardReduceProof, RowscaleReduceProof};
use crate::sumcheck_ext::{Sumcheck3ExtProof, SumcheckExtProof};

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}

/// The one masked-final builder of the C1a test sweep (as production
/// `masked_final`): A(r) = V(r) + m kappa(r_t), kappa(Y) = Y (1 - Y).
pub(crate) fn masked_mle(tab: &[E], m: E, p: &[E], t: usize) -> E {
    crate::skel::msc_prove::masked_final(mle(tab, p), m, p[t])
}

thread_local! {
    /// Z2-B test seam: the toy home masks are zero (a degenerate unit for a mutant control).
    static TOY_M_ZERO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Z2-B test seam: zero toy home masks on this thread until switched off.
pub(crate) fn set_toy_m_zero(on: bool) {
    TOY_M_ZERO.with(|c| c.set(on));
}

/// The home mask of factor `a` of a toy unit (nonzero unless the Z2-B seam is on).
pub(crate) fn toy_m(a: usize) -> E {
    if TOY_M_ZERO.with(|c| c.get()) {
        return E::zero();
    }
    b(900 + 17 * a as u64)
}

/// Coefficient `e` of the toy mask polynomial of round `j` (as `prove_with` builds it).
pub(crate) fn toy_mask_coeff(j: usize, e: usize) -> u64 {
    1000 + 31 * (j * 8 + e) as u64
}

/// Z2-B: 1 honest toy masked batch unit of `k` rounds, proved on `tp` (claims absorbed there).
pub(crate) struct ToyBatch {
    pub k: usize,
    pub f: Vec<E>,
    pub claims: Vec<EvalClaim<E>>,
    pub proof: BatchClaimsProof,
    pub g: Vec<E>,
    pub sigma: E,
    /// The masked final A(r) as sent.
    pub a: E,
}

pub(crate) fn toy_batch(tp: &mut Transcript, k: usize, seed: u64) -> ToyBatch {
    let f = table(k, seed);
    let claims: Vec<EvalClaim<E>> = [30u64, 60, 90]
        .iter()
        .map(|&sd| {
            let point: Vec<E> = (0..k).map(|i| b(sd + seed + 7 * i as u64)).collect();
            EvalClaim { value: mle(&f, &point), point }
        })
        .collect();
    crate::stark::attn::ext::absorb_eval_claims(tp, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(tp);
    let mut w = vec![E::zero(); 1 << k];
    let mut pw = E::one();
    for c in &claims {
        for (i, wi) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *wi;
        }
        pw *= alpha;
    }
    let s = prove(tp, &w, &[f.clone()], k, 1);
    let a = s.unit.finals[0];
    let proof = BatchClaimsProof { sumcheck: SumcheckExtProof { round_polys: vec![] }, f_final: E::zero(), masked: Some(s.unit.clone()) };
    ToyBatch { k, f, claims, proof, g: s.g, sigma: s.true_sigma, a }
}

pub(crate) fn mle(tab: &[E], p: &[E]) -> E {
    let mut acc = E::zero();
    for (x, v) in tab.iter().enumerate() {
        let mut w = E::one();
        for (i, pi) in p.iter().enumerate() {
            w *= if (x >> i) & 1 == 1 { *pi } else { E::one() - *pi };
        }
        acc += *v * w;
    }
    acc
}

fn poly(c: &[E], x: E) -> E {
    c.iter().rev().fold(E::zero(), |a, ci| a * x + *ci)
}

fn bits(x: usize, m: usize) -> Vec<E> {
    (0..m).map(|i| b(((x >> i) & 1) as u64)).collect()
}

fn table(k: usize, seed: u64) -> Vec<E> {
    (0..1usize << k).map(|i| b(seed + 13 * i as u64 * i as u64 + 5 * i as u64)).collect()
}

struct Sent {
    unit: MaskedPort,
    true_sigma: E,
    g: Vec<E>,
}

/// Prove sum_x W(x) prod f(x) masked, on `t`. Degree d = 1 + fs.len().
fn prove(t: &mut Transcript, claim_w: &[E], fs: &[Vec<E>], k: usize, groups: usize) -> Sent {
    prove_with(t, claim_w, fs, k, groups, true)
}

/// `absorb_finals` false is the control: a prover that skips SC_FINALS.
fn prove_with(t: &mut Transcript, claim_w: &[E], fs: &[Vec<E>], k: usize, groups: usize, absorb_finals: bool) -> Sent {
    let d = 1 + fs.len();
    let mut degs = vec![d; k];
    for g in 0..groups {
        degs[k - 1 - g] = d + 1;
    }
    let masks: Vec<Vec<E>> = degs
        .iter()
        .enumerate()
        .map(|(j, &dj)| (0..=dj).map(|e| b(1000 + 31 * (j * 8 + e) as u64)).collect())
        .collect();
    let s_at = |p: &[E]| p.iter().zip(&masks).fold(E::zero(), |a, (x, m)| a + poly(m, *x));
    let mu_t = (0..1usize << k).map(|x| s_at(&bits(x, k))).fold(E::zero(), |a, v| a + v);
    // the real masked form: the first `groups` factors carry A = V + m kappa(r_t)
    let fac = |a: usize, tb: &[E], p: &[E]| if a < groups { masked_mle(tb, toy_m(a), p, k - 1 - a) } else { mle(tb, p) };
    let f_at = |p: &[E]| fs.iter().enumerate().fold(mle(claim_w, p), |acc, (a, tb)| acc * fac(a, tb, p));
    let clear = (0..1usize << k).fold(E::zero(), |acc, x| {
        let p = bits(x, k);
        acc + fs.iter().fold(mle(claim_w, &p), |a, tb| a * mle(tb, &p))
    });
    let truth = (0..1usize << k).fold(E::zero(), |acc, x| acc + f_at(&bits(x, k)));
    let o = clear - truth;
    let mut view = TView::new(t);
    absorb_ext(&mut view, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(&mut view, MSC_EPS);
    let mut g: Vec<E> = vec![];
    let mut rounds = vec![];
    for j in 0..k {
        let shift = eps * o * b(1u64 << (j + 1)).inverse().expect("2^j");
        let h = |xv: E| {
            (0..1usize << (k - j - 1))
                .map(|y| {
                    let mut p = g.clone();
                    p.push(xv);
                    p.extend(bits(y, k - j - 1));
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
    let finals: Vec<E> = fs.iter().enumerate().map(|(a, tb)| fac(a, tb, &g)).collect();
    if absorb_finals {
        absorb_ext(&mut view, SC_FINALS, &finals);
    }
    let true_sigma = s_at(&g);
    Sent { unit: MaskedPort { mu_t, rounds, finals }, true_sigma, g }
}

fn t0() -> Transcript {
    Transcript::new(b"mv2a-test")
}

const K: usize = 3;

fn pt(seed: u64) -> Vec<E> {
    (0..K).map(|i| b(seed + 7 * i as u64)).collect()
}

struct Had {
    claim: EvalClaim<E>,
    a: Vec<E>,
    bb: Vec<E>,
}
fn had() -> Had {
    let (a, bb) = (table(K, 3), table(K, 11));
    let point = pt(20);
    let w = eq_weights_ext(&point);
    let value = (0..a.len()).map(|i| w[i] * a[i] * bb[i]).fold(E::zero(), |s, v| s + v);
    Had { claim: EvalClaim { point, value }, a, bb }
}
fn had_proof(h: &Had) -> (HadamardReduceProof, Sent) {
    let w = eq_weights_ext(&h.claim.point);
    let s = prove(&mut t0(), &w, &[h.a.clone(), h.bb.clone()], K, 2);
    let p = HadamardReduceProof {
        sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
        a_final: E::zero(),
        b_final: E::zero(),
        masked: Some(s.unit.clone()),
    };
    (p, s)
}

/// One honest hadamard unit for a test outside this module: (n, claim, proof, sigma).
pub(crate) fn honest_hadamard() -> (usize, EvalClaim<E>, HadamardReduceProof, E) {
    let h = had();
    let (p, s) = had_proof(&h);
    (K, h.claim, p, s.true_sigma)
}

/// The transcript the toy prover used.
pub(crate) fn fresh_t() -> Transcript {
    t0()
}

fn name(r: MaskRefusal) -> String {
    r.name().to_string()
}

#[test]
fn hadamard_accepts_and_closes() {
    set_statement(true);
    take_closings();
    let h = had();
    let (p, s) = had_proof(&h);
    let (ca, cb) = hadamard(K, &h.claim, &mut t0(), &p).unwrap();
    assert_eq!(ca.point, s.g);
    assert_eq!(ca.value, masked_mle(&h.a, toy_m(0), &s.g, K - 1));
    assert_eq!(cb.value, masked_mle(&h.bb, toy_m(1), &s.g, K - 2));
    let cl = take_closings();
    assert_eq!(cl.len(), 1);
    assert_eq!(cl[0].site, "hadamard");
    assert_eq!(cl[0].sigma, s.true_sigma);
    assert_eq!(cl[0].kappas.len(), 2);
    assert!(cl[0].kappas.iter().all(|k| !k.is_zero()));
    // through the public verifier too
    assert!(crate::resident::reduce::verify_hadamard_reduce(K, &h.claim, &mut t0(), &p).is_some());
}

#[test]
fn hadamard_kills() {
    set_statement(true);
    let h = had();
    let (p, s) = had_proof(&h);
    let why = |p: &HadamardReduceProof| hadamard(K, &h.claim, &mut t0(), p).err().map(|e| e.why);
    let mut q = p.clone_for_test();
    q.masked = None;
    assert_eq!(why(&q), Some(name(MaskRefusal::NoMuT)));
    let mut q = p.clone_for_test();
    q.a_final = b(1);
    assert_eq!(why(&q), Some(name(MaskRefusal::ClearFinal)));
    let mut q = p.clone_for_test();
    q.sumcheck.round_polys.push([E::zero(); 4]);
    assert_eq!(why(&q), Some(name(MaskRefusal::ClearFinal)));
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().rounds.pop();
    assert_eq!(why(&q), Some(name(MaskRefusal::RoundCount)));
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().rounds[0].push(b(1));
    assert_eq!(why(&q), Some(name(MaskRefusal::LenOffTable)));
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().finals.pop();
    assert_eq!(why(&q), Some(NAME_FINALS_LEN.to_string()));
    // tampered final and wrong mu_t are accepted here and move sigma (T2 kills)
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().finals[0] += b(1);
    take_closings();
    assert!(why(&q).is_none());
    assert_ne!(take_closings()[0].sigma, s.true_sigma);
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().mu_t += b(1);
    assert!(why(&q).is_none());
    assert_ne!(take_closings()[0].sigma, s.true_sigma);
    // wrong claim point arity
    let mut c = h.claim.clone();
    c.point.pop();
    assert_eq!(hadamard(K, &c, &mut t0(), &p).err().map(|e| e.why), Some(NAME_ARITY.to_string()));
    // block under a switch that is off
    set_statement(false);
    assert_eq!(why(&p), Some(name(MaskRefusal::Unmasked)));
    assert!(crate::resident::reduce::verify_hadamard_reduce(K, &h.claim, &mut t0(), &p).is_none());
}

#[test]
fn rowscale_accepts_and_kills() {
    set_statement(true);
    take_closings();
    let (nr, nc) = (K, 2usize);
    let scale: Vec<B> = (0..1usize << nr).map(|i| Goldilocks::from(2 + 3 * i as u64)).collect();
    let x = table(nr, 17);
    let r_c: Vec<E> = (0..nc).map(|i| b(40 + i as u64)).collect();
    let r_r = pt(50);
    let eq_r = eq_weights_ext(&r_r);
    let u: Vec<E> = eq_r.iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let value = (0..u.len()).map(|i| u[i] * x[i]).fold(E::zero(), |a, v| a + v);
    let point: Vec<E> = r_c.iter().chain(&r_r).copied().collect();
    let claim = EvalClaim { point, value };
    let mut tp = t0();
    absorb_row_scales(&mut tp, &scale);
    let s = prove(&mut tp, &u, &[x.clone()], nr, 1);
    let mk = |m: Option<MaskedPort>| RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: m,
    };
    let p = mk(Some(s.unit.clone()));
    let c = rowscale(&scale, None, nr, nc, &claim, &mut t0(), &p).unwrap();
    assert_eq!(c.value, masked_mle(&x, toy_m(0), &s.g, nr - 1));
    assert_eq!(c.point.len(), nc + nr);
    assert_eq!(take_closings()[0].sigma, s.true_sigma);
    let why = |p: &RowscaleReduceProof, linked: bool| rowscale(&scale, linked.then(|| test_link(nr)), nr, nc, &claim, &mut t0(), p).err().map(|e| e.why);
    assert_eq!(why(&mk(None), false), Some(name(MaskRefusal::NoMuT)));
    assert_eq!(why(&p, true), Some(NAME_RS_LINK.to_string()));
    let mut q = mk(Some(s.unit.clone()));
    q.u_final = b(1);
    assert_eq!(why(&q, false), Some(name(MaskRefusal::ClearFinal)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds.pop();
    assert_eq!(why(&q, false), Some(name(MaskRefusal::RoundCount)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().finals[0] += b(1);
    assert!(why(&q, false).is_none());
    assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma);
    // wrong scales: the clear scale vector binds the weight, so sigma moves
    let mut bad = scale.clone();
    bad[1] += Goldilocks::from(1u64);
    take_closings();
    let r = rowscale(&bad, None, nr, nc, &claim, &mut t0(), &p);
    assert!(r.is_err() || take_closings()[0].sigma != s.true_sigma);
    set_statement(false);
    assert_eq!(why(&p, false), Some(name(MaskRefusal::Unmasked)));
}

#[test]
fn batch_accepts_and_kills() {
    set_statement(true);
    take_closings();
    let f = table(K, 9);
    let claims: Vec<EvalClaim<E>> = [30u64, 60, 90]
        .iter()
        .map(|&sd| {
            let point = pt(sd);
            EvalClaim { value: mle(&f, &point), point }
        })
        .collect();
    let mut tp = t0();
    crate::stark::attn::ext::absorb_eval_claims(&mut tp, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(&mut tp);
    let mut w = vec![E::zero(); 1 << K];
    let mut pw = E::one();
    for c in &claims {
        for (i, wi) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *wi;
        }
        pw *= alpha;
    }
    let s = prove(&mut tp, &w, &[f.clone()], K, 1);
    let mk = |m: Option<MaskedPort>| BatchClaimsProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        f_final: E::zero(),
        masked: m,
    };
    let p = mk(Some(s.unit.clone()));
    let c = batch(K, &claims, &mut t0(), &p).unwrap();
    assert_eq!(c.value, masked_mle(&f, toy_m(0), &s.g, K - 1));
    assert_eq!(take_closings()[0].sigma, s.true_sigma);
    assert!(crate::resident::reduce::verify_batch_claims(K, &claims, &mut t0(), &p).is_some());
    let why = |p: &BatchClaimsProof| batch(K, &claims, &mut t0(), p).err().map(|e| e.why);
    assert_eq!(why(&mk(None)), Some(name(MaskRefusal::NoMuT)));
    let mut q = mk(Some(s.unit.clone()));
    q.f_final = b(1);
    assert_eq!(why(&q), Some(name(MaskRefusal::ClearFinal)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().rounds.pop();
    assert_eq!(why(&q), Some(name(MaskRefusal::RoundCount)));
    let mut q = mk(Some(s.unit.clone()));
    q.masked.as_mut().unwrap().finals[0] += b(1);
    assert!(why(&q).is_none());
    assert_ne!(take_closings().last().unwrap().sigma, s.true_sigma);
    // a claim value changed after the fact: the target moves, sigma moves
    let mut cl2 = claims.clone();
    cl2[1].value += b(1);
    take_closings();
    let r = batch(K, &cl2, &mut t0(), &p);
    assert!(r.is_err() || take_closings()[0].sigma != s.true_sigma);
    assert_eq!(batch(K, &[], &mut t0(), &p).err().map(|e| e.why), Some(NAME_ARITY.to_string()));
    set_statement(false);
    assert_eq!(why(&p), Some(name(MaskRefusal::Unmasked)));
}

#[test]
fn off_by_default_and_arm_gate() {
    assert!(!statement());
    assert!(!arm_runs(&None));
    let m = MaskedPort { mu_t: b(1), rounds: vec![], finals: vec![] };
    assert!(arm_runs(&Some(m)));
    set_statement(true);
    assert!(arm_runs(&None));
}

#[test]
fn wire_flag_off_layout_is_a_prefix_and_round_trips_on() {
    use crate::proof_wire::ProofWire;
    use zkml_verifier::wire::Reader;
    let h = had();
    let (p, _) = had_proof(&h);
    let mut off = p.clone_for_test();
    off.masked = None;
    let (mut w_off, mut w_on) = (vec![], vec![]);
    off.put(&mut w_off);
    p.put(&mut w_on);
    assert!(w_on.len() > w_off.len());
    assert_eq!(&w_on[..w_off.len()], &w_off[..]);
    // switch off: the old layout decodes and carries no block
    set_statement(false);
    let mut r = Reader::new(&w_off);
    let d = HadamardReduceProof::get(&mut r).unwrap();
    r.finish().unwrap();
    assert!(d.masked.is_none());
    // switch on: the block round trips
    set_statement(true);
    let mut r = Reader::new(&w_on);
    let d = HadamardReduceProof::get(&mut r).unwrap();
    r.finish().unwrap();
    assert_eq!(d.masked, p.masked);
    // switch off on bytes with a block: the trailing bytes are refused
    set_statement(false);
    let mut r = Reader::new(&w_on);
    let _ = HadamardReduceProof::get(&mut r).unwrap();
    assert!(r.finish().is_err());
}

trait CloneForTest {
    fn clone_for_test(&self) -> Self;
}
impl CloneForTest for HadamardReduceProof {
    fn clone_for_test(&self) -> Self {
        HadamardReduceProof {
            sumcheck: Sumcheck3ExtProof { round_polys: self.sumcheck.round_polys.clone() },
            a_final: self.a_final,
            b_final: self.b_final,
            masked: self.masked.clone(),
        }
    }
}

#[test]
fn hadamard_two_groups_raise_n1_and_n2_d0_d10() {
    // [D] d0 D10 :88-90: 2 atoms, t_0 = r_(n-1), t_1 = r_(n-2), each +1.
    assert_eq!(degs_ts(3, 3, 2), Some((vec![3, 4, 4], vec![2, 1])));
    assert_eq!(degs_ts(1, 3, 2), None);
    set_statement(true);
    take_closings();
    let h = had();
    let (p, _) = had_proof(&h);
    let lens: Vec<usize> = p.masked.as_ref().unwrap().rounds.iter().map(|r| r.len()).collect();
    assert_eq!(lens, vec![3, 4, 4]);
    // kill: the 1-group form (round n-2 not raised) is refused by name
    let w = eq_weights_ext(&h.claim.point);
    let s = prove(&mut t0(), &w, &[h.a.clone(), h.bb.clone()], K, 1);
    let (mut old, _) = had_proof(&h);
    old.masked = Some(s.unit);
    let e = hadamard(K, &h.claim, &mut t0(), &old).err().map(|e| e.why);
    assert_eq!(e, Some(MaskRefusal::LenOffTable.name().to_string()));
}

#[test]
fn switch_follows_the_statement_byte() {
    set_statement_byte(4);
    assert!(!statement());
    set_statement_byte(zkml_verifier::fasr_next::STMT_DEV);
    assert!(statement());
    set_statement_byte(4);
    assert!(!statement());
}

#[test]
fn unbound_closings_are_refused_by_name_with_a_control() {
    assert!(unbound_closings(0).is_ok());
    let e = unbound_closings(3).unwrap_err();
    assert!(e.starts_with(NAME_CLOSING_UNBOUND) && !e.contains(NAME_SLOT_SHAPE), "{e}");
    // the verifier path leaves a closing per masked unit, so the refusal is live
    set_statement(true);
    take_closings();
    let h = had();
    let (p, _) = had_proof(&h);
    assert!(hadamard(K, &h.claim, &mut t0(), &p).is_ok());
    let cl = take_closings();
    assert_eq!(cl.len(), 1);
    assert_eq!(cl[0].finals.len(), 2);
    assert!(unbound_closings(cl.len()).is_err());
}

fn closing_of(layer: Option<u32>) -> Closing {
    set_statement(true);
    take_closings();
    let h = had();
    let (p, _) = had_proof(&h);
    assert!(hadamard(K, &h.claim, &mut t0(), &p).is_ok());
    let mut cl = take_closings();
    assert_eq!(cl.len(), 1);
    let mut c = cl.remove(0);
    c.layer = layer;
    c
}

#[test]
fn closing_claims_place_rounds_and_scalars_per_layer_d20() {
    use crate::skel::mask_slot::{round_frame_cell, scal_group_cell};
    let ln = 22;
    let (a, b2, c) = (closing_of(Some(3)), closing_of(Some(3)), closing_of(Some(4)));
    let out = closing_claims(ln, &[a.clone(), b2.clone(), c.clone()]).unwrap();
    assert_eq!(out.lin.len(), 3);
    assert_eq!(out.finals.len(), 6);
    // sigma at weight 1 on oracle 1, value = the arm's sigma
    for ((l, lc), cl) in out.lin.iter().zip([&a, &b2, &c]) {
        assert_eq!(Some(*l), cl.layer);
        assert_eq!(lc.value, cl.sigma);
        assert!(!lc.terms.is_empty() && lc.terms.iter().all(|t| t.oracle == ORACLE_LAYER_MAIN));
    }
    let first_off = |i: usize| out.lin[i].1.terms.iter().map(|t| t.offset).min().unwrap();
    assert_eq!(first_off(0), round_frame_cell(ln, 0, 0));
    assert_eq!(first_off(1), round_frame_cell(ln, K as u64, 0), "2nd unit of layer 3 starts at round K");
    assert_eq!(first_off(2), round_frame_cell(ln, 0, 0), "layer 4 counts from 0");
    let q: Vec<(u32, u64, u64)> = out.finals.iter().map(|f| (f.layer, f.q, f.cell)).collect();
    assert_eq!(q[0], (3, 0, scal_group_cell(ln, 0)));
    assert_eq!(q[2], (3, 2, scal_group_cell(ln, 2)));
    assert_eq!(q[4], (4, 0, scal_group_cell(ln, 0)));
    assert_eq!(out.finals[0].value, a.finals[0]);
    assert_eq!(out.finals[0].kappa, a.kappas[0]);
    // control: dropping a unit moves the next unit's rounds (the check can fail)
    let dropped = closing_claims(ln, &[b2.clone()]).unwrap();
    assert_ne!(dropped.lin[0].1.terms.iter().map(|t| t.offset).min(), Some(first_off(1)));
    // refusals by name
    assert_eq!(closing_claims(ln, &[]).err().unwrap(), NAME_CLOSING_NONE);
    assert_eq!(closing_claims(ln, &[closing_of(None)]).err().unwrap(), NAME_CLOSING_LAYER);
    let mut bad = a.clone();
    bad.finals.pop();
    assert!(closing_claims(ln, &[bad]).err().unwrap().starts_with(NAME_CLOSING_SHAPE));
    for small in [19, 64] {
        let e = closing_claims(small, &[a.clone()]).err().unwrap();
        assert!(e.starts_with(NAME_SLOT_SHAPE) && !e.contains(NAME_CLOSING_UNBOUND), "log_n {small}: {e}");
    }
}

#[test]
fn final_scalars_check_value_eq_v_plus_kappa_m() {
    let ln = 22;
    let (a, c) = (closing_of(Some(3)), closing_of(Some(4)));
    let cc = closing_claims(ln, &[a, c]).unwrap();
    let m = |l: u32, cell: u64| b(1000 * l as u64 + cell % 977 + 1);
    let mut vt = std::collections::BTreeMap::new();
    for f in &cc.finals {
        vt.insert((f.layer, f.q), f.value - f.kappa * m(f.layer, f.cell));
    }
    let cons = |f: &FinalScalar| vt.get(&(f.layer, f.q)).copied();
    let open = |l: u32, c: u64| Some(m(l, c));
    let n = check_final_scalars(&cc, ln, cons, open).unwrap();
    assert!(n > 0 && n == cc.finals.len());
    // wrong value
    let mut bad = ClosingClaims { lin: vec![], finals: cc.finals.clone(), bound: vec![], folded: vec![] };
    bad.finals[1].value += E::one();
    let e = check_final_scalars(&bad, ln, cons, open).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH), "{e}");
    // wrong opened cell value
    let e = check_final_scalars(&cc, ln, cons, |l, c| Some(m(l, c) + E::one())).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH), "{e}");
    // consumer claim missing
    let e = check_final_scalars(&cc, ln, |f| if f.q == 1 { None } else { cons(f) }, open).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_NO_CONSUMER), "{e}");
    // scalar cell not opened
    let e = check_final_scalars(&cc, ln, cons, |_, _| None).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_NO_CELL), "{e}");
    // swapped q (cell no longer group q)
    let mut sw = ClosingClaims { lin: vec![], finals: cc.finals.clone(), bound: vec![], folded: vec![] };
    sw.finals[0].q = 1;
    let e = check_final_scalars(&sw, ln, cons, open).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_CELL), "{e}");
    // swapped (q, cell) together reads another group's V~: mismatch
    let mut sw2 = ClosingClaims { lin: vec![], finals: cc.finals.clone(), bound: vec![], folded: vec![] };
    sw2.finals.swap(0, 1);
    let e = check_final_scalars(&sw2, ln, cons, open);
    assert!(e.is_ok(), "pure order swap keeps each final with its own record");
    // right cell, wrong layer: refused by name
    let e = check_final_scalars(&cc, ln, cons, |l, c| Some(m(if l == 3 { 4 } else { 3 }, c))).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH), "{e}");
    // a main oracle with no layer slot is refused by name
    let e = check_final_scalars(&cc, 19, cons, open).unwrap_err();
    assert!(e.starts_with(NAME_SLOT_SHAPE) && !e.contains(NAME_CLOSING_UNBOUND), "{e}");
    // empty is refused, not passed
    let none = ClosingClaims { lin: vec![], finals: vec![], bound: vec![], folded: vec![] };
    assert_eq!(check_final_scalars(&none, ln, cons, open).unwrap_err(), NAME_FINAL_NONE);
}

fn layer_have(ln: u32, cl: &[Closing]) -> (Vec<(Vec<u8>, bool)>, Vec<u64>) {
    use crate::skel::mask_slot::{round_frame_cell, slot_base};
    let have = closing_claims(ln, cl).unwrap().lin.iter().map(|(_, c)| (c.canonical().encode(), true)).collect();
    let mut blocks = Vec::new();
    let mut r_i = 0u64;
    for c in cl {
        for j in 0..c.point.len() as u64 {
            blocks.push(round_frame_cell(ln, r_i, j) - slot_base(ln));
        }
        r_i += c.point.len() as u64;
    }
    (have, blocks)
}

#[test]
fn bind_layer_lin_honest_dropped_extra_and_item() {
    let ln = 22;
    let (a, b2) = (closing_of(Some(3)), closing_of(Some(3)));
    let cl = [a.clone(), b2.clone()];
    let (have, blocks) = layer_have(ln, &cl);
    assert_eq!(have.len(), 2);
    assert!(!blocks.is_empty());
    // honest: bound
    assert!(bind_layer_lin(ln, &cl, &have, &blocks).is_ok());
    // dropped: a closing with no claim in the layer list
    let e = bind_layer_lin(ln, &cl, &have[..1], &blocks).unwrap_err();
    assert!(e.starts_with(NAME_CLOSING_DROPPED), "{e}");
    // a claim of other value (sigma + 1) is also a dropped closing
    let mut cl_bad = cl.clone();
    cl_bad[1].sigma = cl_bad[1].sigma + E::one();
    let e = bind_layer_lin(ln, &cl_bad, &have, &blocks).unwrap_err();
    assert!(e.starts_with(NAME_CLOSING_DROPPED), "{e}");
    // extra: a round-block claim of the list with no closing
    let (more, _) = layer_have(ln, &[a.clone(), b2.clone(), closing_of(Some(3))]);
    let e = bind_layer_lin(ln, &cl, &more, &blocks).unwrap_err();
    assert_eq!(e, NAME_CLOSING_EXTRA);
    // an extra claim outside the round blocks is not a closing claim: kept
    let mut other = have.clone();
    other.push((vec![1, 2, 3], false));
    assert!(bind_layer_lin(ln, &cl, &other, &blocks).is_ok());
    // a missing round-block group
    let e = bind_layer_lin(ln, &cl, &have, &blocks[1..]).unwrap_err();
    assert!(e.starts_with(NAME_CLOSING_ITEM), "{e}");
    // no closings: refused by name (RED-MC1)
    assert_eq!(bind_layer_lin(ln, &[], &have, &blocks).unwrap_err(), NAME_CLOSING_NONE);
}

/// `bind_layer_lin_with` (the claims made by the caller) has the verdict of
/// `bind_layer_lin`, and `closing_claims_memo` reads a memo only when its
/// `log_n` and closings equal the call's.
#[test]
fn bind_layer_lin_with_and_the_closing_memo_keep_the_verdicts() {
    let ln = 22;
    let (a, b2) = (closing_of(Some(3)), closing_of(Some(3)));
    let cl = [a.clone(), b2.clone()];
    let (have, blocks) = layer_have(ln, &cl);
    let cc = closing_claims(ln, &cl).unwrap();
    let mut cl_bad = cl.clone();
    cl_bad[1].sigma = cl_bad[1].sigma + E::one();
    let cc_bad = closing_claims(ln, &cl_bad).unwrap();
    let (more, _) = layer_have(ln, &[a.clone(), b2.clone(), closing_of(Some(3))]);
    let mut other = have.clone();
    other.push((vec![1, 2, 3], false));
    let mut ran = (0, 0);
    for (what, c, cc, h, b) in [
        ("honest", &cl, &cc, &have, &blocks[..]),
        ("dropped", &cl, &cc, &have[..1].to_vec(), &blocks[..]),
        ("changed", &cl_bad, &cc_bad, &have, &blocks[..]),
        ("extra", &cl, &cc, &more, &blocks[..]),
        ("other claim kept", &cl, &cc, &other, &blocks[..]),
        ("missing group", &cl, &cc, &have, &blocks[1..]),
    ] {
        let want = bind_layer_lin(ln, c, h, b);
        assert_eq!(bind_layer_lin_with(ln, c, cc, h, b), want, "{what}");
        if want.is_ok() { ran.0 += 1 } else { ran.1 += 1 }
    }
    assert_eq!(ran, (2, 4));
    // the memo: equal log_n and closings give the kept claims, nothing else does
    let enc = |c: &ClosingClaims| c.lin.iter().map(|(l, x)| (*l, x.canonical().encode())).collect::<Vec<_>>();
    let kept = closing_claims_memo(Some((ln, cl.to_vec(), closing_claims(ln, &cl).unwrap())), ln, &cl).unwrap();
    assert_eq!(enc(&kept), enc(&cc));
    assert_eq!(kept.finals, cc.finals);
    // a memo made from other closings is not read: the claims are those of the call
    let stale = closing_claims_memo(Some((ln, cl_bad.to_vec(), cc_bad)), ln, &cl).unwrap();
    assert_eq!(enc(&stale), enc(&cc));
    assert_ne!(enc(&stale), enc(&closing_claims(ln, &cl_bad).unwrap()));
    // another log_n is not read either
    let other_n = closing_claims_memo(Some((ln + 1, cl.to_vec(), closing_claims(ln + 1, &cl).unwrap())), ln, &cl).unwrap();
    assert_eq!(enc(&other_n), enc(&cc));
    // and no memo is a plain call; the empty list refuses as before
    assert_eq!(enc(&closing_claims_memo(None, ln, &cl).unwrap()), enc(&cc));
    assert_eq!(closing_claims_memo(None, ln, &[]).err(), Some(NAME_CLOSING_NONE.to_string()));
    // control: Closing equality sees a changed field
    assert!(a == a.clone() && a != cl_bad[1]);
}

/// `closing_claims` and `bind_layer_lin` against their first forms (7035e063, `first_forms`) on the
/// closings of real masked units and on 14 planted tampers of them (shape, degree, clear and bound,
/// edges, layer, empty list): the same claims, or the same refusal text, in every family.
#[test]
fn closing_claims_and_bind_layer_lin_equal_their_first_forms_on_planted_tampers() {
    use super::first_forms as old;
    type Enc = Result<(Vec<(u32, Vec<u8>)>, Vec<FinalScalar>, Vec<(u32, u64)>, Vec<(u32, u64)>), String>;
    let enc = |r: &Result<ClosingClaims, String>| -> Enc {
        r.as_ref()
            .map(|c| (c.lin.iter().map(|(l, x)| (*l, x.canonical().encode())).collect(), c.finals.clone(), c.bound.clone(), c.folded.clone()))
            .map_err(|e| e.clone())
    };
    let ln = 22;
    let honest = vec![closing_of(Some(3)), closing_of(Some(3))];
    let (have, blocks) = layer_have(ln, &honest);
    let one = E::one();
    let fam = |f: &dyn Fn(&mut Vec<Closing>)| -> Vec<Closing> {
        let mut c = honest.clone();
        f(&mut c);
        c
    };
    let fams: Vec<(&str, Vec<Closing>)> = vec![
        ("honest", honest.clone()),
        ("one closing", honest[..1].to_vec()),
        ("empty list", vec![]),
        ("kappas pop", fam(&|c| { c[0].kappas.pop(); })),
        ("finals pop", fam(&|c| { c[0].finals.pop(); })),
        ("degree off the table", fam(&|c| c[0].degs.iter_mut().for_each(|d| *d = 9))),
        ("degrees fewer than rounds", fam(&|c| { c[0].degs.pop(); })),
        ("point empty", fam(&|c| { c[0].point.clear(); c[0].degs.clear(); })),
        ("degree 3", fam(&|c| c[0].degs.iter_mut().for_each(|d| *d = 3))),
        ("degree 4", fam(&|c| c[1].degs.iter_mut().for_each(|d| *d = 4))),
        ("degree 7", fam(&|c| c[0].degs.iter_mut().for_each(|d| *d = 7))),
        ("clear and bound", fam(&|c| { c[0].clear[0] = Some(one); c[0].bound[0] = true; })),
        ("sigma + 1", fam(&|c| c[0].sigma += one)),
        ("layer none", fam(&|c| c[1].layer = None)),
        ("edge source out of range", fam(&|c| c[0].edges.push((9, 0, one)))),
        ("edge final out of range", fam(&|c| c[0].edges.push((0, 9, one)))),
    ];
    let (mut oks, mut errs) = (0, std::collections::BTreeSet::new());
    for (what, cl) in &fams {
        let (n, o) = (closing_claims(ln, cl), old::closing_claims(ln, cl));
        assert_eq!(enc(&n), enc(&o), "closing_claims: {what}");
        match &n {
            Ok(_) => oks += 1,
            Err(e) => { errs.insert(e.split(':').next().unwrap_or("").to_string()); }
        }
        // bind against the claims of the honest closings and against the family's own
        let mut haves = vec![(have.clone(), blocks.clone())];
        if n.is_ok() {
            haves.push(layer_have(ln, cl));
        }
        for (h, b) in &haves {
            let (rn, ro) = (bind_layer_lin(ln, cl, h, b), old::bind_layer_lin(ln, cl, h, b));
            assert_eq!(rn, ro, "bind_layer_lin: {what}");
            if let Err(e) = &rn {
                errs.insert(e.split(':').next().unwrap_or("").to_string());
            }
        }
    }
    assert!(oks >= 5, "families that bind: {oks}");
    for name in [NAME_CLOSING_NONE, NAME_CLOSING_DROPPED] {
        assert!(errs.iter().any(|e| e.starts_with(name)), "refusal {name} not seen in {errs:?}");
    }
    for name in [NAME_CLOSING_SHAPE, NAME_MASK_DEGREE, NAME_CLOSING_LAYER] {
        assert!(errs.iter().any(|e| e.starts_with(name)), "refusal {name} not seen in {errs:?}");
    }
    assert!(errs.len() >= 6, "distinct refusals {errs:?}");
}

#[test]
fn take_layer_closings_splits_by_layer_and_leaves_the_rest() {
    set_statement(true);
    take_closings();
    let h = had();
    let (p, _) = had_proof(&h);
    for _ in 0..3 {
        assert!(hadamard(K, &h.claim, &mut t0(), &p).is_ok());
    }
    CLOSINGS.with(|c| {
        let mut v = c.borrow_mut();
        v[0].layer = Some(1);
        v[1].layer = Some(2);
        v[2].layer = Some(1);
    });
    assert_eq!(leftover_closings(), 3);
    assert_eq!(take_layer_closings(1).len(), 2);
    assert_eq!(leftover_closings(), 1);
    assert_eq!(take_layer_closings(1).len(), 0);
    assert_eq!(take_closings().len(), 1);
}

/// The layer list `d` of the Z-L7 scalar claims of `cc`: 1 column term and the
/// group term (point, coefficient of d0 v8 D14) per final, value = the final.
#[cfg(feature = "field_k3")]
fn gf_of(v: E) -> crate::fasr_next::c2p_verify::gf::E {
    crate::fasr_next::c2p_verify::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[v])).unwrap()
}

#[cfg(feature = "field_k3")]
fn scalar_claims(cc: &ClosingClaims) -> Vec<crate::fasr_next::c2p_verify::verify::LinClaim> {
    use crate::fasr_next::c2p_verify::verify::{LinClaim, LinTerm};
    use crate::fasr_next::field::ChallengeField;
    use ark_ff::Field;
    let (one, x) = (E::one(), E::basis(1));
    let x2 = x * x;
    let (z1, z2) = (x * (one + x).inverse().unwrap(), x2 * (one + x2).inverse().unwrap());
    let tail = (one + x) * (one + x2);
    let g = |v: E| gf_of(v);
    let (z1, z2, one) = (g(z1), g(z2), g(one));
    cc.finals
        .iter()
        .map(|f| LinClaim {
            terms: vec![
                LinTerm { oracle: 1, offset: 7, log_size: 4, point: vec![z1; 4], coef: one },
                LinTerm { oracle: 1, offset: f.cell, log_size: 2, point: vec![z1, z2], coef: g(f.kappa * tail) },
            ],
            value: g(f.value),
        })
        .collect()
}

#[cfg(feature = "field_k3")]
#[test]
fn final_scalar_claims_bind_honest_wrong_value_cell_and_missing() {
    use crate::skel::v4v::bind_final_scalar_claims as bind;
    let ln = 22;
    // 1 layer per call (q restarts per layer): 2 closings of layer 3, q 0..3
    let cc = closing_claims(ln, &[closing_of(Some(3)), closing_of(Some(3))]).unwrap();
    let d = scalar_claims(&cc);
    assert_eq!(bind(&cc, ln, &d).unwrap(), cc.finals.len());
    assert!(!cc.finals.is_empty());
    // wrong final: the claim value differs from the sent final
    let mut bad = d.clone();
    bad[0].value = bad[0].value + crate::fasr_next::c2p_verify::gf::E::ONE;
    assert!(bind(&cc, ln, &bad).unwrap_err().starts_with(NAME_FINAL_MISMATCH));
    // wrong coefficient
    let mut bad = d.clone();
    bad[1].terms[1].coef = bad[1].terms[1].coef + crate::fasr_next::c2p_verify::gf::E::ONE;
    assert!(bind(&cc, ln, &bad).unwrap_err().starts_with(NAME_FINAL_MISMATCH));
    // no column term
    let mut bad = d.clone();
    bad[0].terms.remove(0);
    assert!(bind(&cc, ln, &bad).unwrap_err().starts_with(NAME_FINAL_MISMATCH));
    // wrong cell: a final whose cell is not group q
    let mut cell = ClosingClaims { lin: vec![], finals: cc.finals.clone(), bound: vec![], folded: vec![] };
    cell.finals[0].cell += 4;
    assert!(bind(&cell, ln, &d).unwrap_err().starts_with(NAME_FINAL_CELL));
    // another log_n moves the slot base: the final cell is not group q
    assert!(bind(&cc, ln + 1, &d).unwrap_err().starts_with(NAME_FINAL_CELL));
    // missing claim
    let mut miss = d.clone();
    miss.remove(1);
    assert!(bind(&cc, ln, &miss).unwrap_err().starts_with(NAME_FINAL_NO_CONSUMER));
    // 2 claims on 1 cell
    let mut two = d.clone();
    two.push(d[0].clone());
    assert!(bind(&cc, ln, &two).unwrap_err().starts_with(NAME_FINAL_NO_CONSUMER));
    // no finals
    let none = ClosingClaims { lin: vec![], finals: vec![], bound: vec![], folded: vec![] };
    assert_eq!(bind(&none, ln, &d).unwrap_err(), NAME_FINAL_NONE);
}

#[cfg(feature = "field_k3")]
#[test]
fn final_scalar_claims_forged_second_hadamard_final_is_refused() {
    use crate::skel::v4v::bind_final_scalar_claims as bind;
    let ln = 22;
    let cc = closing_claims(ln, &[closing_of(Some(3))]).unwrap();
    assert_eq!(cc.finals.len(), 2, "hadamard: 2 masked finals");
    let d = scalar_claims(&cc);
    assert_eq!(bind(&cc, ln, &d).unwrap(), 2);
    let mut bad = d.clone();
    bad[1].value = bad[1].value + crate::fasr_next::c2p_verify::gf::E::ONE;
    let e = bind(&cc, ln, &bad).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH) && e.contains("q 1"), "{e}");
}

/// 1 honest hadamard unit proven on `tp` (absorbing or not), verified on a fresh transcript.
fn had_both(absorb_finals: bool, tamper: bool) -> (Transcript, Transcript, Result<(), String>) {
    set_statement(true);
    take_closings();
    let h = had();
    let w = eq_weights_ext(&h.claim.point);
    let mut tp = t0();
    let s = prove_with(&mut tp, &w, &[h.a.clone(), h.bb.clone()], K, 2, absorb_finals);
    let mut unit = s.unit.clone();
    if tamper {
        unit.finals[0] += E::one();
    }
    let p = HadamardReduceProof {
        sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
        a_final: E::zero(),
        b_final: E::zero(),
        masked: Some(unit),
    };
    let mut tv = t0();
    let r = hadamard(K, &h.claim, &mut tv, &p).map(|_| ()).map_err(|e| e.why);
    (tp, tv, r)
}

fn next_ch(t: &mut Transcript) -> E {
    E::challenge(&mut TView::new(t), SC_CH)
}

#[test]
fn verifier_absorbs_the_masked_finals_like_the_prover() {
    let (mut tp, mut tv, r) = had_both(true, false);
    r.expect("honest unit accepted");
    assert_eq!(next_ch(&mut tp), next_ch(&mut tv), "prover and verifier squeeze the same challenge");
    // Control: a prover that skips the finals frame ends on a different challenge.
    let (mut tn, mut tv2, r2) = had_both(false, false);
    r2.expect("accepted");
    assert!(next_ch(&mut tn) != next_ch(&mut tv2), "control: no prover absorb, challenges differ");
    set_statement(false);
}

#[test]
fn a_changed_final_moves_the_next_verifier_challenge_and_is_refused_when_composed() {
    let (_tp, mut tv_ok, r) = had_both(true, false);
    r.expect("honest");
    let ok = next_ch(&mut tv_ok);
    let (_tp2, mut tv_bad, _r2) = had_both(true, true);
    assert!(next_ch(&mut tv_bad) != ok, "a changed final changes the next challenge");
    #[cfg(feature = "field_k3")]
    {
        let ln = 22;
        let cc = closing_claims(ln, &[closing_of(Some(3))]).expect("closing claims");
        let lin = scalar_claims(&cc);
        let mut bad = closing_of(Some(3));
        bad.finals[0] += E::one();
        let ccb = closing_claims(ln, &[bad]).expect("closing claims");
        let w = crate::skel::v4v::bind_final_scalar_claims(&ccb, ln, &lin).err().unwrap_or_default();
        assert!(w.contains(NAME_FINAL_MISMATCH), "composed verify refuses the changed final: {w}");
    }
    set_statement(false);
}

thread_local! {
    /// Test switch: the verifier skips the SC_FINALS absorb (control of the forgery test).
    pub(super) static ABSORB_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// (prover transcript, verifier transcript, finals) after 1 honest unit of each arm.
fn arm_hadamard(prover_absorbs: bool) -> (Transcript, Transcript, Vec<E>) {
    set_statement(true);
    take_closings();
    let h = had();
    let w = eq_weights_ext(&h.claim.point);
    let mut tp = t0();
    let s = prove_with(&mut tp, &w, &[h.a.clone(), h.bb.clone()], K, 2, prover_absorbs);
    let p = HadamardReduceProof {
        sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
        a_final: E::zero(),
        b_final: E::zero(),
        masked: Some(s.unit.clone()),
    };
    let mut tv = t0();
    hadamard(K, &h.claim, &mut tv, &p).expect("hadamard accepts");
    (tp, tv, s.unit.finals)
}

fn arm_rowscale(prover_absorbs: bool) -> (Transcript, Transcript, Vec<E>) {
    set_statement(true);
    take_closings();
    let (nr, nc) = (K, 2usize);
    let scale: Vec<B> = (0..1usize << nr).map(|i| Goldilocks::from(2 + 3 * i as u64)).collect();
    let x = table(nr, 17);
    let r_c: Vec<E> = (0..nc).map(|i| b(40 + i as u64)).collect();
    let r_r = pt(50);
    let u: Vec<E> = eq_weights_ext(&r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let value = (0..u.len()).map(|i| u[i] * x[i]).fold(E::zero(), |a, v| a + v);
    let claim = EvalClaim { point: r_c.iter().chain(&r_r).copied().collect(), value };
    let mut tp = t0();
    absorb_row_scales(&mut tp, &scale);
    let s = prove_with(&mut tp, &u, &[x], nr, 1, prover_absorbs);
    let p = RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: Some(s.unit.clone()),
    };
    let mut tv = t0();
    rowscale(&scale, None, nr, nc, &claim, &mut tv, &p).expect("rowscale accepts");
    (tp, tv, s.unit.finals)
}

fn arm_batch(prover_absorbs: bool) -> (Transcript, Transcript, Vec<E>) {
    set_statement(true);
    take_closings();
    let f = table(K, 9);
    let claims: Vec<EvalClaim<E>> = [30u64, 60, 90]
        .iter()
        .map(|&sd| {
            let point = pt(sd);
            EvalClaim { value: mle(&f, &point), point }
        })
        .collect();
    let mut tp = t0();
    crate::stark::attn::ext::absorb_eval_claims(&mut tp, &claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(&mut tp);
    let mut w = vec![E::zero(); 1 << K];
    let mut pw = E::one();
    for c in &claims {
        for (i, wi) in eq_weights_ext(&c.point).iter().enumerate() {
            w[i] += pw * *wi;
        }
        pw *= alpha;
    }
    let s = prove_with(&mut tp, &w, &[f], K, 1, prover_absorbs);
    let p = BatchClaimsProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        f_final: E::zero(),
        masked: Some(s.unit.clone()),
    };
    let mut tv = t0();
    batch(K, &claims, &mut tv, &p).expect("batch accepts");
    (tp, tv, s.unit.finals)
}

/// KAT of the order for 1 unit of each arm: the verifier transcript digest equals the
/// prover's (the finals frame: tag SC_FINALS, ext bytes of the finals in sent order,
/// right after the last round) and a swapped or missing frame moves it.
#[test]
fn finals_frame_order_kat_all_arms() {
    ABSORB_OFF.with(|c| c.set(false));
    let mut checked = 0;
    for (name, arm) in [
        ("hadamard", arm_hadamard as fn(bool) -> (Transcript, Transcript, Vec<E>)),
        ("rowscale", arm_rowscale),
        ("batch", arm_batch),
    ] {
        let (tp, tv, finals) = arm(true);
        assert_eq!(tp.digest(), tv.digest(), "{name}: digest equal after the unit");
        let (tn, tv2, _) = arm(false);
        assert!(tn.digest() != tv2.digest(), "{name} control: prover without the frame differs");
        if finals.len() == 2 {
            // reference by hand with the finals swapped: must differ from the verifier
            let (mut tr, _, _) = arm(false);
            let sw = [finals[1], finals[0]];
            absorb_ext(&mut TView::new(&mut tr), SC_FINALS, &sw);
            assert!(tr.digest() != tv.digest(), "{name}: swapped finals order differs");
            let (mut tr, _, _) = arm(false);
            absorb_ext(&mut TView::new(&mut tr), SC_FINALS, &finals);
            assert_eq!(tr.digest(), tv.digest(), "{name}: by-hand frame equals the verifier's");
        }
        checked += 1;
    }
    assert_eq!(checked, 3);
    set_statement(false);
}

/// Hadamard with 2 finals changed so that fa * fb (hence phi, sigma and the batched layer
/// claim of the closing) is unchanged: the unit still closes, so only the transcript
/// separates it. With the absorb the verifier challenge moves; with it off (control) it
/// does not, and the forgery is invisible.
#[test]
fn forged_final_pair_with_same_product_moves_the_challenge() {
    let run = |forge: bool, off: bool| -> (E, E, E) {
        ABSORB_OFF.with(|c| c.set(off));
        set_statement(true);
        take_closings();
        let h = had();
        let w = eq_weights_ext(&h.claim.point);
        let mut s = prove(&mut t0(), &w, &[h.a.clone(), h.bb.clone()], K, 2);
        if forge {
            let c = b(3);
            s.unit.finals[0] = s.unit.finals[0] * c;
            s.unit.finals[1] = s.unit.finals[1] * c.inverse().unwrap();
        }
        let p = HadamardReduceProof {
            sumcheck: Sumcheck3ExtProof { round_polys: vec![] },
            a_final: E::zero(),
            b_final: E::zero(),
            masked: Some(s.unit.clone()),
        };
        let mut tv = t0();
        hadamard(K, &h.claim, &mut tv, &p).expect("the unit closes");
        let sigma = take_closings()[0].sigma;
        ABSORB_OFF.with(|c| c.set(false));
        (sigma, s.true_sigma, next_ch(&mut tv))
    };
    use ark_ff::Field;
    let (sig_h, true_h, ch_h) = run(false, false);
    let (sig_f, _, ch_f) = run(true, false);
    assert_eq!(sig_h, true_h);
    assert_eq!(sig_f, sig_h, "same product: the closing sigma does not see the forgery");
    assert!(ch_f != ch_h, "absorb on: the forged pair moves the next challenge");
    let (_, _, ch_h0) = run(false, true);
    let (sig_f0, _, ch_f0) = run(true, true);
    assert_eq!(sig_f0, sig_h);
    assert_eq!(ch_f0, ch_h0, "control, absorb off: the forgery is invisible");
    set_statement(false);
}

/// Y2: the group term of each Z-L7 scalar claim sits at (z1, z2).
#[cfg(feature = "field_k3")]
#[test]
fn final_scalar_claim_point_is_checked() {
    use crate::skel::v4v::bind_final_scalar_claims as bind;
    let ln = 22;
    let cc = closing_claims(ln, &[closing_of(Some(3))]).unwrap();
    let d = scalar_claims(&cc);
    assert_eq!(bind(&cc, ln, &d).unwrap(), cc.finals.len());
    let mut bad = d.clone();
    let (p0, p1) = (bad[0].terms[1].point[0], bad[0].terms[1].point[1]);
    bad[0].terms[1].point = vec![p1, p0];
    let e = bind(&cc, ln, &bad).unwrap_err();
    assert!(e.contains(NAME_FINAL_MISMATCH), "swapped point: {e}");
    let mut bad = d.clone();
    let p0 = bad[0].terms[1].point[0];
    bad[0].terms[1].point = vec![p0; 2];
    assert!(bind(&cc, ln, &bad).unwrap_err().contains(NAME_FINAL_MISMATCH), "z2 replaced");
}

#[cfg(test)]
mod rsoff_tests;
mod zkclose_cc46_chain_tests;
mod zkclose_cc19_degree_tests;


/// A dummy committed-scale link (slot 0) for the masked rowscale tests.
pub(super) fn test_link(nr: usize) -> crate::committed_rowscale::RowScaleRef<'static> {
    // SAFETY-free: leak 3 tiny values per call; test-only.
    let c: &'static crate::hash_pcs::LigeroCommitment = Box::leak(Box::new(crate::hash_pcs::LigeroCommitment::open([7u8; 32])));
    let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
    let sink: &'static RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(RefCell::new(Vec::new())));
    crate::committed_rowscale::RowScaleRef { c, fracs, n_row_vars: nr, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
}

// MSCDEG layout, written from mscdeg_layout.txt (not from cell_in_block).
fn deg_cell(d: usize, e: usize, t: usize) -> u64 {
    (match d {
        2 => [0, 1, 3][e] + 4 * t,
        3 => e + 4 * t,
        _ => e + 8 * t,
    }) as u64
}

struct DegCells(std::collections::BTreeMap<u64, Goldilocks>);

impl crate::fasr_next::msc::CellSource for DegCells {
    fn cell(&self, oracle: u32, idx: u64) -> Goldilocks {
        assert_eq!(oracle, ORACLE_LAYER_MAIN);
        self.0.get(&idx).copied().unwrap_or(Goldilocks::from(0u64))
    }
}

/// Cells of mask rounds `degs` (all d+1 coefficients drawn) and their sigma.
fn deg_unit(ln: u32, degs: &[usize], pts: &[E], seed: u64) -> (DegCells, E) {
    use crate::skel::mask_slot::round_frame_cell;
    use ark_ff::Field;
    let x = <E as ChallengeField>::basis(1);
    let mut m = std::collections::BTreeMap::new();
    let mut sigma = E::zero();
    let mut s = seed;
    for (j, (&d, &g)) in degs.iter().zip(pts).enumerate() {
        let f = round_frame_cell(ln, 0, j as u64);
        for e in 0..=d {
            let mut ce = E::zero();
            for t in 0..3 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = Goldilocks::from(s >> 8);
                assert!(m.insert(f + deg_cell(d, e, t), v).is_none(), "cell clash d {d} e {e} t {t}");
                ce += lift(v) * x.pow([t as u64]);
            }
            sigma += ce * g.pow([e as u64]);
        }
    }
    (DegCells(m), sigma)
}

fn deg_closing(degs: &[usize], pts: &[E], sigma: E) -> Closing {
    let mut c = closing_of(Some(3));
    c.edges.clear();
    c.clear.iter_mut().for_each(|v| *v = None);
    c.point = pts.to_vec();
    c.degs = degs.to_vec();
    c.sigma = sigma;
    c
}

fn deg_pts(n: usize) -> Vec<E> {
    let x = <E as ChallengeField>::basis(1);
    (0..n).map(|j| b(11 + 7 * j as u64) + x * b(5 + j as u64) + x * x * b(3 * j as u64 + 2)).collect()
}

#[test]
fn mscdeg_raised_rounds_verify_with_the_degree_aware_block() {
    use crate::fasr_next::msc::check_rows;
    let ln = 22;
    let mut checked = 0usize;
    for degs in [vec![2usize, 3], vec![3, 4], vec![2, 3, 4, 5, 6, 7], vec![4, 3, 3, 3]] {
        let pts = deg_pts(degs.len());
        let (cells, sigma) = deg_unit(ln, &degs, &pts, 0x5eed + degs.len() as u64);
        let cc = closing_claims(ln, &[deg_closing(&degs, &pts, sigma)]).unwrap();
        assert_eq!(cc.lin.len(), 1);
        let lc = &cc.lin[0].1;
        assert_eq!(lc.value, sigma);
        assert_eq!(check_rows(&cells, std::slice::from_ref(lc)), Some(()), "honest degs {degs:?}");
        // raised rounds read 16 cells at 3 and 32 at 4..=7 (log_size ne+2)
        for (j, &d) in degs.iter().enumerate() {
            let f = crate::skel::mask_slot::round_frame_cell(ln, 0, j as u64);
            let want = if d <= 3 { 4 } else { 5 };
            assert!(lc.terms.iter().filter(|t| t.offset == f).all(|t| t.log_size == want), "round {j} d {d}");
            assert!(lc.terms.iter().any(|t| t.offset == f));
        }
        checked += degs.iter().filter(|d| **d >= 3).count();
    }
    assert_eq!(checked, 12);
}

#[test]
fn mscdeg_top_coefficient_left_unmasked_is_refused() {
    use crate::fasr_next::msc::check_rows;
    let ln = 22;
    let mut refused = 0usize;
    for degs in [vec![3usize], vec![2, 3], vec![3, 4], vec![2, 7]] {
        let pts = deg_pts(degs.len());
        // old prover form: every round masked in form D, top coefficients clear
        let old = vec![2usize; degs.len()];
        let (cells, sigma) = deg_unit(ln, &old, &pts, 0xd0 + degs.len() as u64);
        // positive control: the old form at the old degrees is accepted
        let ok = closing_claims(ln, &[deg_closing(&old, &pts, sigma)]).unwrap();
        assert_eq!(check_rows(&cells, std::slice::from_ref(&ok.lin[0].1)), Some(()));
        let cc = closing_claims(ln, &[deg_closing(&degs, &pts, sigma)]).unwrap();
        if check_rows(&cells, std::slice::from_ref(&cc.lin[0].1)).is_none() {
            refused += 1;
        }
    }
    assert_eq!(refused, 4);
}

#[test]
fn mscdeg_degree_with_no_form_is_refused_by_name() {
    let ln = 22;
    let mut refused = 0usize;
    for d in [0usize, 1, 8, 9, 64] {
        let pts = deg_pts(2);
        let e = closing_claims(ln, &[deg_closing(&[3, d], &pts, E::zero())]).err().unwrap();
        assert!(e.starts_with(NAME_MASK_DEGREE), "{e}");
        assert!(round_block(pts[0], d, 0).err().unwrap().starts_with(NAME_MASK_DEGREE));
        assert!(check_mask_degrees(&[2, d]).is_err());
        refused += 1;
    }
    assert_eq!(refused, 5);
    for d in 2..=MASK_DEGREE_TOP {
        assert!(round_block(deg_pts(1)[0], d, 0).is_ok(), "d {d} has a form");
    }
    // a degree count unlike the round count is a shape refusal
    let pts = deg_pts(2);
    let e = closing_claims(ln, &[deg_closing(&[3], &pts, E::zero())]).err().unwrap();
    assert!(e.starts_with(NAME_CLOSING_SHAPE), "{e}");
}

#[test]
fn mscdeg_run_records_the_round_degrees() {
    let c = closing_of(Some(3));
    assert_eq!(c.degs.len(), c.point.len());
    assert!(c.degs.iter().all(|d| (3..=4).contains(d)), "hadamard degs {:?}", c.degs);
    let cc = closing_claims(22, &[c.clone()]).unwrap();
    assert!(cc.lin[0].1.terms.iter().any(|t| t.log_size >= 4));
}

/// P-COND-89 (5): eps and the round challenges r come from the verifier's
/// own chain after the absorb of mu_t and of each round message; the proof
/// type has no field for either. A changed mu_t moves eps; a changed round
/// message moves its own r and every later one, and leaves earlier ones.
#[test]
fn verifier_draws_eps_and_r_from_its_own_chain_after_the_absorbs() {
    set_statement(true);
    let h = had();
    let (p, _) = had_proof(&h);
    let run = |q: &HadamardReduceProof| {
        take_closings();
        hadamard(K, &h.claim, &mut t0(), q).expect("unit accepted here (T2 kills the tamper)");
        let mut c = take_closings();
        assert_eq!(c.len(), 1, "1 closing recorded");
        c.remove(0)
    };
    let hon = run(&p);
    assert!(!hon.point.is_empty());
    let again = run(&p);
    assert_eq!((again.eps, &again.point), (hon.eps, &hon.point), "control: same bytes, same eps and r");
    let mut q = p.clone_for_test();
    q.masked.as_mut().unwrap().mu_t += b(1);
    assert_ne!(run(&q).eps, hon.eps, "mu_t is absorbed before eps");
    let mut moved = 0usize;
    for j in 0..hon.point.len() {
        let mut q = p.clone_for_test();
        q.masked.as_mut().unwrap().rounds[j][0] += b(1);
        let c = run(&q);
        assert_eq!(c.eps, hon.eps, "round {j}: eps is drawn before the rounds");
        assert_eq!(&c.point[..j], &hon.point[..j], "round {j}: earlier r unchanged");
        assert_ne!(c.point[j], hon.point[j], "round {j}: its own r moves");
        moved += 1;
    }
    assert_eq!(moved, hon.point.len());
    set_statement(false);
}

/// Control of the clear-final sites: a unit whose finals are the CLEAR mle
/// values (the old toy form) is not the honest masked unit: sigma moves off
/// S(g), so the closing final check cannot pass. Fails if the masked builder
/// and the clear form were the same.
#[test]
fn clear_finals_control_moves_sigma_hadamard() {
    set_statement(true);
    take_closings();
    let h = had();
    let (mut p, s) = had_proof(&h);
    let fin = &mut p.masked.as_mut().unwrap().finals;
    assert_ne!(fin[0], mle(&h.a, &s.g), "masked final differs from clear");
    fin[0] = mle(&h.a, &s.g);
    fin[1] = mle(&h.bb, &s.g);
    // the toy transcript absorbed the masked finals: the verifier either
    // refuses or its sigma differs from S(g)
    let r = hadamard(K, &h.claim, &mut t0(), &p);
    assert!(r.is_err() || take_closings()[0].sigma != s.true_sigma);
}
