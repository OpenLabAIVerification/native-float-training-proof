//! Toy honest prover written from the text (spec 11.6 (d) M1..M5, D23).
use super::*;
use ark_ff::Field;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use crate::resident::reduce::masked_port::tests::{masked_mle, toy_m};

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}

#[derive(Clone)]
struct ToyFs {
    st: u64,
    force_t: Option<(usize, E)>,
    n_round: usize,
}

impl ToyFs {
    fn new() -> Self {
        Self { st: 7, force_t: None, n_round: 0 }
    }
    fn mix(&mut self, tag: &str, vals: &[E]) {
        let mut h = DefaultHasher::new();
        self.st.hash(&mut h);
        tag.hash(&mut h);
        format!("{:?}", vals).hash(&mut h);
        self.st = h.finish();
    }
    fn draw(&mut self, tag: &str) -> E {
        self.mix(tag, &[]);
        b((self.st % 1_000_003) + 2)
    }
}

impl MaskFs for ToyFs {
    fn absorb_mu_t(&mut self, mu_t: E) {
        self.mix("msc/mu_t", &[mu_t]);
    }
    fn squeeze_eps(&mut self) -> E {
        self.draw("msc/eps")
    }
    fn absorb_round(&mut self, vals: &[E]) {
        self.mix("sc/round", vals);
    }
    fn squeeze_round(&mut self) -> E {
        let r = self.draw("sc/ch");
        let j = self.n_round;
        self.n_round += 1;
        match self.force_t {
            Some((t, v)) if t == j => v,
            _ => r,
        }
    }
}

fn mle(tab: &[E], p: &[E]) -> E {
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

struct Toy {
    a: Vec<E>,
    b: Vec<E>,
    masks: Vec<Vec<E>>, // s_j coefficients, degree d'_j
    k: usize,
}

struct Sent {
    mu_t: E,
    rounds: Vec<Vec<E>>,
    finals: Vec<E>,
    claim: E,
    true_sigma: E,
    /// clear V(g) of each final and the atom (final index, t) list of the masked ones
    vs: Vec<E>,
    atoms: Vec<(usize, usize)>,
}

impl Toy {
    fn new(k: usize, degs: &[usize]) -> Self {
        let n = 1usize << k;
        let a = (0..n).map(|i| b(3 + 5 * i as u64 * i as u64)).collect();
        let bb = (0..n).map(|i| b(11 + 7 * i as u64)).collect();
        let masks = degs
            .iter()
            .enumerate()
            .map(|(j, &d)| (0..=d).map(|e| b(1000 + 31 * (j * 8 + e) as u64)).collect())
            .collect();
        Self { a, b: bb, masks, k }
    }
    fn s_at(&self, p: &[E]) -> E {
        p.iter().zip(&self.masks).fold(E::zero(), |a, (x, m)| a + poly(m, *x))
    }
    fn prove(&self, fs: &mut ToyFs, degs: &[usize], swap_order: bool) -> Sent {
        let k = self.k;
        let cube = |m: usize| (0..1usize << m);
        let bits = |x: usize, m: usize| (0..m).map(|i| b(((x >> i) & 1) as u64)).collect::<Vec<_>>();
        let claim: E = cube(k).map(|x| {
            let p = bits(x, k);
            mle(&self.a, &p) * mle(&self.b, &p)
        }).fold(E::zero(), |a, v| a + v);
        // the real masked form: a round raised by r masks the next r factors there
        let mut atoms: Vec<(usize, usize)> = vec![];
        for (j, &d) in degs.iter().enumerate() {
            for _ in 0..d.saturating_sub(2) {
                if atoms.len() < 2 {
                    atoms.push((atoms.len(), j));
                }
            }
        }
        let tabs = [&self.a, &self.b];
        let fac = |i: usize, p: &[E]| match atoms.iter().find(|(f, _)| *f == i) {
            Some(&(_, t)) => masked_mle(tabs[i], toy_m(i), p, t),
            None => mle(tabs[i], p),
        };
        let f_at = |p: &[E]| fac(0, p) * fac(1, p);
        let truth: E = cube(k).map(|x| f_at(&bits(x, k))).fold(E::zero(), |a, v| a + v);
        let o = claim - truth;
        let mu_t: E = cube(k).map(|x| self.s_at(&bits(x, k))).fold(E::zero(), |a, v| a + v);
        let eps = if swap_order {
            let e = fs.squeeze_eps();
            fs.absorb_mu_t(mu_t);
            e
        } else {
            fs.absorb_mu_t(mu_t);
            fs.squeeze_eps()
        };
        let mut g: Vec<E> = vec![];
        let mut rounds = vec![];
        for j in 0..k {
            let shift = eps * o * b(1u64 << (j + 1)).inverse().expect("2^j");
            let h = |xv: E| {
                cube(k - j - 1).map(|y| {
                    let mut p = g.clone();
                    p.push(xv);
                    p.extend(bits(y, k - j - 1));
                    eps * f_at(&p) + self.s_at(&p)
                }).fold(shift, |a, v| a + v)
            };
            let mut msg = vec![h(b(0))];
            msg.extend((2..=degs[j]).map(|n| h(b(n as u64))));
            fs.absorb_round(&msg);
            g.push(fs.squeeze_round());
            rounds.push(msg);
        }
        let finals = vec![fac(0, &g), fac(1, &g)];
        let vs = vec![mle(&self.a, &g), mle(&self.b, &g)];
        let true_sigma = self.s_at(&g);
        Sent { mu_t, rounds, finals, claim, true_sigma, vs, atoms }
    }
}

const DEGS: [usize; 3] = [2, 3, 2];
const T: [usize; 1] = [1];

fn run(sent: &Sent, degs: &[usize], t: &[usize], mu: Option<E>, fs: &mut ToyFs) -> Result<MaskedOut, MaskRefusal> {
    let u = MaskedUnit { mu_t: mu, rounds: &sent.rounds, finals: &sent.finals };
    verify_masked_unit(fs, sent.claim, degs, t, &u, |_, f| f[0] * f[1])
}

fn honest() -> (Toy, Sent) {
    let toy = Toy::new(3, &DEGS);
    let sent = toy.prove(&mut ToyFs::new(), &DEGS, false);
    (toy, sent)
}

#[test]
fn interp_matches_polynomial() {
    let c = [b(5), b(2), b(9), b(4)];
    let vals: Vec<E> = (0..4).map(|n| poly(&c, b(n))).collect();
    assert_eq!(interp_nodes(&vals, b(17)), poly(&c, b(17)));
}

#[test]
fn honest_accepts_and_sigma_is_the_mask_claim() {
    let (_, s) = honest();
    let out = run(&s, &DEGS, &T, s.mu_t.into(), &mut ToyFs::new()).unwrap();
    assert_eq!(out.sigma, s.true_sigma);
    assert_eq!(out.checked, 4);
    assert!(!out.kappas[0].is_zero());
}

#[test]
fn kill_mu_t_after_eps() {
    let toy = Toy::new(3, &DEGS);
    let s = toy.prove(&mut ToyFs::new(), &DEGS, true);
    let out = run(&s, &DEGS, &T, Some(s.mu_t), &mut ToyFs::new()).unwrap();
    assert_ne!(out.sigma, s.true_sigma);
}

#[test]
fn kill_wrong_mu_t() {
    let (_, s) = honest();
    let out = run(&s, &DEGS, &T, Some(s.mu_t + b(1)), &mut ToyFs::new()).unwrap();
    assert_ne!(out.sigma, s.true_sigma);
}

#[test]
fn kill_no_raise_at_t() {
    let (_, s) = honest();
    let off = [2usize, 2, 2];
    let r = run(&s, &off, &T, Some(s.mu_t), &mut ToyFs::new());
    assert_eq!(r.err(), Some(MaskRefusal::LenOffTable));
}

#[test]
fn kill_boolean_coordinate() {
    let (_, s) = honest();
    for v in [b(0), b(1)] {
        let mut fs = ToyFs::new();
        fs.force_t = Some((T[0], v));
        let r = run(&s, &DEGS, &T, Some(s.mu_t), &mut fs);
        assert_eq!(r.err(), Some(MaskRefusal::BooleanT));
    }
}

#[test]
fn kill_missing_mu_t_and_unmasked_statement() {
    let (_, s) = honest();
    assert_eq!(run(&s, &DEGS, &T, None, &mut ToyFs::new()).err(), Some(MaskRefusal::NoMuT));
    assert_eq!(require_masked(true, None).err(), Some(MaskRefusal::NoMuT));
    assert_eq!(require_masked(false, None).err(), Some(MaskRefusal::Unmasked));
    assert_eq!(require_masked(false, Some(b(1))).err(), Some(MaskRefusal::Unmasked));
    assert!(require_masked(true, Some(b(1))).is_ok());
}

#[test]
fn kill_round_count() {
    let (_, s) = honest();
    let r = run(&s, &DEGS[..2], &T, Some(s.mu_t), &mut ToyFs::new());
    assert_eq!(r.err(), Some(MaskRefusal::RoundCount));
}

/// The verifier's final check (Z-L7) of the masked atoms: value == V + kappa m.
fn final_check(s: &Sent, finals: &[E], kappas: &[E]) -> Result<usize, String> {
    use crate::resident::reduce::masked_port::{check_final_scalars, ClosingClaims, FinalScalar};
    use crate::skel::mask_slot::scal_group_cell;
    let ln = 22;
    let fs: Vec<FinalScalar> = s
        .atoms
        .iter()
        .enumerate()
        .map(|(q, &(i, _))| FinalScalar { layer: 0, q: q as u64, cell: scal_group_cell(ln, q as u64), kappa: kappas[q], value: finals[i] })
        .collect();
    let cc = ClosingClaims { lin: vec![], finals: fs, bound: vec![], folded: vec![] };
    check_final_scalars(
        &cc,
        ln,
        |f| Some(s.vs[s.atoms[f.q as usize].0]),
        |_, cell| s.atoms.iter().enumerate().find(|(q, _)| scal_group_cell(ln, *q as u64) == cell).map(|(_, &(i, _))| toy_m(i)),
    )
}

#[test]
fn kill_tampered_final_moves_sigma() {
    use crate::resident::reduce::masked_port::NAME_FINAL_MISMATCH;
    let (_, mut s) = honest();
    // control: the honest masked final passes the final check
    let ok = run(&s, &DEGS, &T, Some(s.mu_t), &mut ToyFs::new()).unwrap();
    assert_eq!(ok.sigma, s.true_sigma);
    assert_eq!(final_check(&s, &s.finals, &ok.kappas), Ok(1));
    s.finals[0] += b(1);
    let out = run(&s, &DEGS, &T, Some(s.mu_t), &mut ToyFs::new()).unwrap();
    assert_ne!(out.sigma, s.true_sigma);
    let e = final_check(&s, &s.finals, &out.kappas).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH), "{e}");
    // clear-final control: the old toy value (V, no m kappa) is refused by name
    let clear = vec![s.vs[0], s.vs[1]];
    let e = final_check(&s, &clear, &ok.kappas).unwrap_err();
    assert!(e.starts_with(NAME_FINAL_MISMATCH), "{e}");
}

#[test]
fn two_atoms_distinct_t_accept_and_shared_t_refused() {
    let degs = [2usize, 3, 3];
    let toy = Toy::new(3, &degs);
    let s = toy.prove(&mut ToyFs::new(), &degs, false);
    let out = run(&s, &degs, &[1, 2], Some(s.mu_t), &mut ToyFs::new()).unwrap();
    assert_eq!(out.sigma, s.true_sigma);
    assert_eq!(out.kappas.len(), 2);
    let r = run(&s, &degs, &[1, 1], Some(s.mu_t), &mut ToyFs::new());
    assert_eq!(r.err(), Some(MaskRefusal::SharedT));
    // two atoms, one raise only (plant two_atoms_one_raise): round 2 length off
    let r = run(&s, &[2, 3, 2], &[1, 2], Some(s.mu_t), &mut ToyFs::new());
    assert_eq!(r.err(), Some(MaskRefusal::LenOffTable));
}

// d0 v4 D10/D11: an FT level raises d'_t to 4 (p, q are 1 group on 1 t);
// the "+1" form (d'_t = 3) is the plant ft_plus_one and is refused by length.
const DEGS_FT: [usize; 3] = [2, 4, 2];

#[test]
fn ft_level_degree_four_accepts_and_plus_one_is_refused() {
    let toy = Toy::new(3, &DEGS_FT);
    let s = toy.prove(&mut ToyFs::new(), &DEGS_FT, false);
    let out = run(&s, &DEGS_FT, &T, Some(s.mu_t), &mut ToyFs::new()).unwrap();
    assert_eq!(out.sigma, s.true_sigma);
    assert_eq!(out.checked, 4);
    let toy3 = Toy::new(3, &DEGS);
    let s3 = toy3.prove(&mut ToyFs::new(), &DEGS, false);
    let r = run(&s3, &DEGS_FT, &T, Some(s3.mu_t), &mut ToyFs::new());
    assert_eq!(r.err(), Some(MaskRefusal::LenOffTable));
}
