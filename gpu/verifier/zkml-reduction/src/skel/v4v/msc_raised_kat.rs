//! Stage B.2 P1-3 (author: Deepak Buddha): 1 raised backward weight DS. The CPU reference is
//! `MaskedSc::new_d` at degrees `[2; k - 1] ++ [3]` with the home-scalar atom on the last
//! round and a masked incoming claim; the verifier arm is `msc::verify_instance_raised` on a
//! fresh chain. The closing claim must hold on the committed cells; a dropped raise, a clear
//! final, a moved final and a lost input shift must not.

use crate::fasr_next::field::{interp_at, ChallengeField};
use crate::fasr_next::fs::{absorb_ext, Blake3Chain, FsChain};
use crate::fasr_next::msc::{
    self, check_rows, eval_term, CellSource, LinClaim, LinTerm, MscCtx, MscLayout, MscRaisedProof, MscSpec, NAME_BOOLEAN_T,
    NAME_DROP_RAISE, NAME_RAISED_SHAPE, ORACLE_BOUNDARY, ORACLE_MODEL,
};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, MSC_ROOT6, SC_CH, SC_FINALS, SC_ROUND};
use crate::goldilocks::{Ext as C, Goldilocks as Bf};
use crate::skel::msc_prove::{block_cells, cell_in_block, eff_from_block_d, MaskedSc};
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

const K: usize = 4;
const FIRST: u64 = 5;
const MSC_BASE: u64 = 1024;
const IN_OFF: u64 = 4096;

#[derive(Default)]
struct Store(HashMap<(u32, u64), Bf>);

impl CellSource for Store {
    fn cell(&self, oracle: u32, idx: u64) -> Bf {
        self.0.get(&(oracle, idx)).copied().unwrap_or(Bf::from(0u64))
    }
}

fn rnd(s: u64, i: u64) -> u64 {
    let h = blake3::hash(&[s.to_le_bytes(), i.to_le_bytes()].concat());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap()) % 0xFFFF_FFFF_0000_0001
}

fn base(x: u64) -> C {
    C::from_base(Bf::from(x))
}

fn ext(s: u64) -> C {
    C::from_coords(&[Bf::from(rnd(s, 0)), Bf::from(rnd(s, 1)), Bf::from(rnd(s, 2))]).unwrap()
}

fn fold(v: &[C], r: C) -> Vec<C> {
    (0..v.len() / 2).map(|p| v[2 * p] + r * (v[2 * p + 1] - v[2 * p])).collect()
}

fn lay() -> MscLayout {
    MscLayout::test_slot(MSC_BASE, 512)
}

struct Honest {
    store: Store,
    pf: MscRaisedProof<C>,
    mu: C,
    input: Vec<LinTerm<C>>,
    clear_c: C,
    prover_closing: LinClaim<C>,
}

/// The honest prover: `mu = <F, G> + delta`, `delta = <input, cells>`, the summand
/// `F' G + delta 2^-k` with `F' = F + m kappa(x_{k-1})`.
fn honest() -> Honest {
    let n = 1usize << K;
    let degs: Vec<usize> = (0..K).map(|j| if j + 1 == K { 3 } else { 2 }).collect();
    let mut store = Store::default();
    let f: Vec<C> = (0..n as u64).map(|i| base(rnd(1, i))).collect();
    for i in 0..n as u64 {
        store.0.insert((ORACLE_MODEL, i), Bf::from(rnd(2, i)));
    }
    let g0: Vec<C> = (0..n as u64).map(|i| C::from_base(store.cell(ORACLE_MODEL, i))).collect();
    let mut effs = Vec::new();
    for (j, &d) in degs.iter().enumerate() {
        let off = MSC_BASE + 16 * (FIRST + j as u64);
        let mut cells = vec![Bf::from(0u64); block_cells(d).unwrap()];
        for e in 0..=d {
            for t in 0..3 {
                cells[cell_in_block(d, e, t).unwrap()] = Bf::from(rnd(3 + j as u64, (3 * e + t) as u64));
            }
        }
        for (c, &v) in cells.iter().enumerate() {
            store.0.insert((ORACLE_BOUNDARY, off + c as u64), v);
        }
        effs.push(eff_from_block_d::<C>(d, &cells).unwrap());
    }
    for (c, w) in [rnd(9, 0), rnd(9, 1), rnd(9, 2), 0].into_iter().enumerate() {
        store.0.insert((ORACLE_BOUNDARY, IN_OFF + c as u64), Bf::from(w));
    }
    let kappa_in = ext(10);
    let in_term = LinTerm { oracle: ORACLE_BOUNDARY, offset: IN_OFF, log_size: 2, point: vec![ext(11), ext(12)], coef: kappa_in };
    let delta = eval_term(&store, &in_term).unwrap();
    let truth = f.iter().zip(&g0).fold(C::zero(), |s, (a, b)| s + *a * *b);
    let mu = truth + delta;
    let m = ext(13);
    let shift = delta * base(1 << K).inverse().unwrap();

    let mut ch = Blake3Chain::new(b"msc-raised-kat", 0, C::FIELD_ID, &[0u8; 32]);
    ch.absorb(MSC_ROOT6, &[7u8; 32]);
    let mu_t = MaskedSc::<C>::mu_t_d(&effs);
    absorb_ext(&mut ch, MSC_MU_T, &[mu_t]);
    let eps = C::challenge(&mut ch, MSC_EPS);
    let mut sc = MaskedSc::new_d(&degs, effs, eps).unwrap();
    let (mut ff, mut gg) = (f.clone(), g0.clone());
    let (mut rounds, mut pt, mut v) = (Vec::new(), Vec::new(), C::zero());
    for (j, &d) in degs.iter().enumerate() {
        let half = ff.len() / 2;
        let rest = base(1 << (K - j - 1));
        let gv: Vec<C> = (0..=d as u64)
            .map(|t| {
                let tt = base(t);
                let mut s = C::zero();
                for p in 0..half {
                    let mut a = ff[2 * p] + tt * (ff[2 * p + 1] - ff[2 * p]);
                    if j + 1 == K {
                        a += m * tt * (C::one() - tt);
                    }
                    s += a * (gg[2 * p] + tt * (gg[2 * p + 1] - gg[2 * p]));
                }
                s + shift * rest
            })
            .collect();
        let h = sc.round_d(&gv).unwrap();
        let wire = MaskedSc::<C>::form_b(&h).unwrap();
        absorb_ext(&mut ch, SC_ROUND, &wire);
        let r = C::challenge(&mut ch, SC_CH);
        v = interp_at(&h, r).unwrap();
        sc.fold(r);
        ff = fold(&ff, r);
        gg = fold(&gg, r);
        rounds.push(wire);
        pt.push(r);
    }
    let kappa = pt[K - 1] * (C::one() - pt[K - 1]);
    let a = ff[0] + m * kappa;
    absorb_ext(&mut ch, SC_FINALS, &[a]);
    let offs: Vec<u64> = (0..K as u64).map(|j| MSC_BASE + 16 * (FIRST + j)).collect();
    let mut pc = MaskedSc::<C>::closing_d(eps, &pt, a, v, &degs, &offs, 0, K as u32, &|g: &[C]| g.to_vec()).unwrap();
    let inv = base(1 << K).inverse().unwrap();
    pc.terms.push(LinTerm { coef: eps * inv * in_term.coef, ..in_term.clone() });
    let prover_closing = pc.canonical();
    Honest { store, pf: MscRaisedProof { mu_t, rounds, a }, mu, input: vec![in_term], clear_c: ff[0], prover_closing }
}

fn verify(mu: C, input: &[LinTerm<C>], pf: &MscRaisedProof<C>) -> Result<msc::MscRaisedOut<C>, String> {
    let mut ch = Blake3Chain::new(b"msc-raised-kat", 0, C::FIELD_ID, &[0u8; 32]);
    let mut ctx = MscCtx::begin(&mut ch, [7u8; 32], lay());
    let sp = MscSpec { first_round: FIRST, k: K, mu, w_offset: 0, w_log: K as u32, w_point: &|g: &[C]| g.to_vec() };
    msc::verify_instance_raised(&mut ctx, &sp, input, pf)
}

fn holds(h: &Honest, out: &msc::MscRaisedOut<C>) -> bool {
    check_rows(&h.store, std::slice::from_ref(&out.claim)).is_some()
}

#[test]
fn raised_instance_kat_closes_on_the_committed_cells() {
    let h = honest();
    let out = verify(h.mu, &h.input, &h.pf).expect("the verifier accepts the honest instance");
    assert_eq!(out.claim, h.prover_closing, "the verifier's closing is the prover's");
    assert!(holds(&h, &out), "the closing claim holds on the cells");
    assert!(!out.kappa.is_zero());
    assert_eq!(out.g.len(), K);
    let raised: Vec<_> = out.claim.terms.iter().filter(|t| t.oracle == ORACLE_BOUNDARY && t.offset == MSC_BASE + 16 * (FIRST + K as u64 - 1)).collect();
    assert!(!raised.is_empty() && raised.iter().all(|t| t.log_size == 4), "the last block is the degree-3 one");
    assert_ne!(h.pf.a, h.clear_c, "the final on the wire is masked");
    // the clear final in place of A: the closing does not hold
    let clear = MscRaisedProof { a: h.clear_c, ..h.pf.clone() };
    assert!(!holds(&h, &verify(h.mu, &h.input, &clear).unwrap()), "a clear c does not close");
    // a moved A, a moved mu, a lost input shift, a changed raised value
    let moved = MscRaisedProof { a: h.pf.a + C::one(), ..h.pf.clone() };
    assert!(!holds(&h, &verify(h.mu, &h.input, &moved).unwrap()));
    assert!(!holds(&h, &verify(h.mu + C::one(), &h.input, &h.pf).unwrap()));
    assert!(!holds(&h, &verify(h.mu, &[], &h.pf).unwrap()), "the input shift is load-bearing");
    let mut r3 = h.pf.clone();
    r3.rounds[K - 1][2] += C::one();
    assert!(!holds(&h, &verify(h.mu, &h.input, &r3).unwrap()));
}

#[test]
fn a_dropped_raise_is_refused_by_name() {
    let h = honest();
    let mut drop = h.pf.clone();
    drop.rounds[K - 1].truncate(2);
    let e = verify(h.mu, &h.input, &drop).unwrap_err();
    assert!(e.starts_with(NAME_DROP_RAISE), "{e}");
    let mut long = h.pf.clone();
    long.rounds[0].push(C::one());
    assert!(verify(h.mu, &h.input, &long).unwrap_err().starts_with(NAME_RAISED_SHAPE));
    let mut short = h.pf.clone();
    short.rounds.pop();
    assert!(verify(h.mu, &h.input, &short).unwrap_err().starts_with(NAME_RAISED_SHAPE));
    let mut far = h.pf.clone();
    far.rounds = vec![vec![C::one(); 2]; 40];
    far.rounds[39].push(C::one());
    let mut ch = Blake3Chain::new(b"msc-raised-kat", 0, C::FIELD_ID, &[0u8; 32]);
    let mut ctx = MscCtx::begin(&mut ch, [7u8; 32], lay());
    let sp = MscSpec { first_round: 0, k: 40, mu: h.mu, w_offset: 0, w_log: 40, w_point: &|g: &[C]| g.to_vec() };
    assert!(msc::verify_instance_raised(&mut ctx, &sp, &[], &far).unwrap_err().contains("slot of 512"));
    // control: the honest instance passes the same gate
    assert!(verify(h.mu, &h.input, &h.pf).is_ok());
    assert!(NAME_BOOLEAN_T.contains("kappa = 0"));
}
