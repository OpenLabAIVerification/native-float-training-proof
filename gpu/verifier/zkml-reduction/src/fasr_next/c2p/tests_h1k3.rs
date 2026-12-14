//! H1-K3 against the 2-claim H1, on the reference itself (lemma H1-ZK,
//! `RZK/h1_zk.txt` 2 and 5.1). With honest-verifier coins the view is
//! F_p-linear in (witness, pads, mask): `V = L_w w + L_r r`. A leak is a
//! direction `L_w delta`, `delta` with all claims 0, outside `Im L_r`. Toy
//! sizes as in `RZK/h1_rank_gate.log` A1-A9: 2 mask claims leak 3 F_p-dims
//! (and distinguisher D finds them); 3 mask claims leak none.

use super::gl;
use super::pcs::*;
use super::tests::{Case, cells, small, splitmix};
use super::tests_h1::{build_mode, seed_of};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{B, ChallengeField, canon};
use crate::fasr_next::fs::{FsChain, Tag};

type E = Gl3;
type Shapes = Vec<(u32, u32, Vec<(u64, u32)>)>;

/// Public coins from a splitmix stream; absorbs do not move it, so every
/// proof that starts from 1 state sees the same coins.
pub(super) struct Coins(pub(super) u64);

impl FsChain for Coins {
    fn absorb(&mut self, _: Tag, _: &[u8]) {}
    fn squeeze_coords(&mut self, _: Tag, k: u32) -> Vec<B> {
        (0..k).map(|_| B::from(gl::canon(splitmix(&mut self.0)))).collect()
    }
    fn index(&mut self, _: Tag, n: u64) -> u64 {
        splitmix(&mut self.0) % n
    }
    fn digest(&self) -> [u8; 32] {
        let mut d = [0u8; 32];
        d[..8].copy_from_slice(&self.0.to_le_bytes());
        d
    }
}

pub(super) const COINS: u64 = 0x4B33_C014;
const EPS: u64 = 0xFFFF_FFFF;

/// Goldilocks product (2^64 = 2^32 - 1, 2^96 = -1 mod p).
fn mulf(a: u64, b: u64) -> u64 {
    let x = a as u128 * b as u128;
    let (lo, hi) = (x as u64, (x >> 64) as u64);
    let (mut t, borrow) = lo.overflowing_sub(hi >> 32);
    if borrow {
        t = t.wrapping_sub(EPS);
    }
    let (r, carry) = t.overflowing_add((hi & EPS) * EPS);
    gl::canon(if carry { r + EPS } else { r })
}

fn addf(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    gl::canon(if c { s + EPS } else { s })
}

fn negf(a: u64) -> u64 {
    if a == 0 { 0 } else { gl::P - a }
}

/// `v += c w` over F_p.
fn axpy(v: &mut [u64], c: u64, w: &[u64]) {
    for (x, y) in v.iter_mut().zip(w) {
        if *y != 0 {
            *x = addf(*x, mulf(c, *y));
        }
    }
}

fn dot(a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).fold(0, |acc, (x, y)| addf(acc, mulf(*x, *y)))
}

/// A row-reduced (RREF) basis over F_p.
#[derive(Clone, Default)]
struct Basis {
    rows: Vec<(usize, Vec<u64>)>,
}

impl Basis {
    fn reduce(&self, mut v: Vec<u64>) -> Vec<u64> {
        for (pc, row) in &self.rows {
            let c = v[*pc];
            if c != 0 {
                axpy(&mut v, negf(c), row);
            }
        }
        v
    }

    /// Adds `v`; false if `v` is already in the span.
    fn insert(&mut self, v: Vec<u64>) -> bool {
        let mut v = self.reduce(v);
        let Some(pc) = v.iter().position(|&x| x != 0) else { return false };
        let inv = gl::inv(v[pc]);
        v.iter_mut().for_each(|x| *x = mulf(*x, inv));
        for (_, row) in self.rows.iter_mut() {
            let c = row[pc];
            if c != 0 {
                axpy(row, negf(c), &v);
            }
        }
        self.rows.push((pc, v));
        true
    }

    /// `lam` with `<lam, row> = 0` for every row and `<lam, d> != 0`.
    fn separator(&self, d: &[u64]) -> Option<Vec<u64>> {
        let mut pivot = vec![false; d.len()];
        self.rows.iter().for_each(|(pc, _)| pivot[*pc] = true);
        let f = (0..d.len()).filter(|&f| !pivot[f]).find(|&f| {
            let s = self.rows.iter().fold(d[f], |acc, (pc, row)| addf(acc, negf(mulf(row[f], d[*pc]))));
            s != 0
        })?;
        let mut lam = vec![0u64; d.len()];
        lam[f] = 1;
        for (pc, row) in &self.rows {
            lam[*pc] = negf(row[f]);
        }
        Some(lam)
    }
}

/// The verifier's view without Merkle data: every field value of the proof.
fn view(pf: &Opening<E>) -> Vec<u64> {
    let mut v = Vec::new();
    let mut e = |xs: &mut dyn Iterator<Item = &E>| {
        for x in xs {
            v.extend(x.coords().iter().map(|c| canon(*c)));
        }
    };
    e(&mut pf.zk_vals.iter());
    e(&mut pf.sc_reduce.iter().flatten());
    e(&mut pf.row_vals.iter());
    e(&mut pf.ood_ans.iter().flatten());
    e(&mut pf.final_msg.iter());
    e(&mut pf.sc_tail.iter().flatten());
    e(&mut pf.tail_open.iter().flatten().flat_map(|l| l.body.iter()));
    for l in pf.base_open.iter().flatten() {
        v.extend_from_slice(&l.body);
    }
    v
}

fn prove(c: &Case) -> Opening<E> {
    let refs: Vec<&Committed> = c.coms.iter().collect();
    open(&refs, &c.claims, &c.p, &mut Coins(COINS)).unwrap()
}

/// A random cell vector per shape with every claim functional 0 and the
/// pad slot 0: random cells, then fixed on the pivots of the claim rows.
fn kernel_delta(shapes: &Shapes, seed: u64, mode: u8) -> Vec<Vec<u64>> {
    let zero = |_: usize, n: u32| vec![0u64; 1usize << n];
    let probe = build_mode(shapes, &zero, &seed_of(0), mode, small());
    let mut out = Vec::new();
    for (x, (log_n, _, _)) in shapes.iter().enumerate() {
        let n = 1usize << log_n;
        let start = pad_slot_start(probe.coms[x].shape, probe.coms[x].cfg) as usize;
        let mut rref = Basis::default();
        for c in &probe.claims[x] {
            let eq = crate::goldilocks::eq_weights_serial(&c.point);
            for t in 0..3 {
                let mut row = vec![0u64; n];
                for (i, e) in eq.iter().enumerate() {
                    row[c.slot.offset as usize + i] = canon(e.coords()[t]);
                }
                rref.insert(row);
            }
        }
        let mut d = cells(*log_n, seed + x as u64);
        d[start..].iter_mut().for_each(|v| *v = 0);
        let fix: Vec<(usize, u64)> = rref.rows.iter().map(|(pc, row)| (*pc, dot(row, &d))).collect();
        for (pc, v) in fix {
            d[pc] = gl::sub(d[pc], v);
        }
        out.push(d);
    }
    out
}

pub(super) struct Leak {
    pub(super) view_dim: usize,
    pub(super) rank_r: usize,
    pub(super) draws: usize,
    pub(super) leak: usize,
    /// Distinguisher D: `lam . view` over 3 fresh seeds, witness A then B.
    pub(super) d: Option<([u64; 3], [u64; 3])>,
}

/// The leak of the H1 view with `k` mask claims, at honest-verifier coins.
fn measure(shapes: &Shapes, k: usize) -> Leak {
    measure_in(shapes, k, MODE_H1K3)
}

/// [`measure`] in T1 mode `mode` (3 or [`MODE_H1K3E`]).
pub(super) fn measure_in(shapes: &Shapes, k: usize, mode: u8) -> Leak {
    let build = |s: &Shapes, w: &dyn Fn(usize, u32) -> Vec<u64>, seed: &[u8; 32], _: bool, p| build_mode(s, w, seed, mode, p);
    ZK_K.with(|z| z.set(k));
    let p = small().with_sec_bits(4);
    let zero = |_: usize, n: u32| vec![0u64; 1usize << n];
    // Im L_r: proofs of the 0 witness under fresh seeds are uniform in it;
    // stop after 2 draws in a row that add nothing (each misses w.p. 1/p).
    let (mut basis, mut misses, mut draws) = (Basis::default(), 0, 0u64);
    let mut view_dim = 0;
    while misses < 2 {
        let c = build(shapes, &zero, &seed_of(0x5000 + draws), true, p);
        let v = view(&prove(&c));
        view_dim = v.len();
        misses = if basis.insert(v) { 0 } else { misses + 1 };
        draws += 1;
    }
    // L_w delta for 4 deltas with every claim 0, at 1 seed.
    let wit_a: Vec<Vec<u64>> = shapes.iter().enumerate().map(|(x, s)| cells(s.0, 0xA000 + x as u64)).collect();
    let deltas: Vec<Vec<Vec<u64>>> = (0..4).map(|i| kernel_delta(shapes, 0xD000 + 16 * i, mode)).collect();
    let wit_b = |d: &Vec<Vec<u64>>| -> Vec<Vec<u64>> {
        wit_a.iter().zip(d).map(|(a, d)| a.iter().zip(d).map(|(u, v)| gl::add(*u, *v)).collect()).collect()
    };
    let case = |w: &Vec<Vec<u64>>, s: u64| build(shapes, &|x, _| w[x].clone(), &seed_of(s), true, p);
    let a = case(&wit_a, 0x6000);
    let pa = prove(&a);
    let pubs: Vec<CommitmentRef> = a.coms.iter().map(|c| c.public()).collect();
    assert_eq!(verify(&pubs, &a.claims, &p, &pa, &mut Coins(COINS)), Ok(()), "honest proof at fixed coins");
    let va = view(&pa);
    let mut dirs = Vec::new();
    for d in &deltas {
        let b = case(&wit_b(d), 0x6000);
        assert_eq!(a.claims, b.claims, "delta keeps every claim");
        let vb = view(&prove(&b));
        dirs.push(vb.iter().zip(&va).map(|(x, y)| gl::sub(*x, *y)).collect::<Vec<u64>>());
    }
    let mut all = basis.clone();
    let leak = dirs.iter().filter(|d| all.insert(d.to_vec())).count();
    let found = dirs.iter().enumerate().find_map(|(i, dv)| basis.separator(dv).map(|lam| (i, lam)));
    let d = found.map(|(i, lam)| {
        let b = wit_b(&deltas[i]);
        let mut out = ([0u64; 3], [0u64; 3]);
        for i in 0..3u64 {
            out.0[i as usize] = dot(&lam, &view(&prove(&case(&wit_a, 0x7000 + i))));
            out.1[i as usize] = dot(&lam, &view(&prove(&case(&b, 0x7100 + i))));
        }
        out
    });
    ZK_K.with(|z| z.set(ZK_MASK_CLAIMS));
    Leak { view_dim, rank_r: basis.rows.len(), draws: draws as usize, leak, d }
}

fn check(name: &str, shapes: &Shapes) {
    let (two, three) = (measure(shapes, 2), measure(shapes, 3));
    for (k, l) in [(2, &two), (3, &three)] {
        println!(
            "H1K3_LEAK {name} K={k}: view {} F, rank(pads+mask) {} ({} draws), LEAK {} F-dims",
            l.view_dim, l.rank_r, l.draws, l.leak
        );
    }
    assert_eq!(two.leak, 3, "{name}: 2 mask claims leak 1 GF(p^3) value");
    assert_eq!(three.leak, 0, "{name}: 3 mask claims leak nothing");
    let (va, vb) = two.d.expect("K = 2: distinguisher D exists");
    println!("H1K3_D {name} K=2: lam . view over 3 fresh seeds: witness A {va:x?}; witness B (equal claims) {vb:x?}");
    assert!(va.iter().all(|v| *v == va[0]) && vb.iter().all(|v| *v == vb[0]), "{name}: pads and mask never move it");
    assert_ne!(va[0], vb[0], "{name}: 2 witnesses with equal claims differ");
    assert!(three.d.is_none(), "{name}: K = 3 has no distinguisher");
}

#[test]
fn the_fast_goldilocks_product_matches_gl() {
    let mut s = 3u64;
    for _ in 0..10_000 {
        let (a, b) = (gl::canon(splitmix(&mut s)), gl::canon(splitmix(&mut s)));
        assert_eq!(mulf(a, b), gl::mul(a, b));
        assert_eq!(addf(a, b), gl::add(a, b));
    }
    assert_eq!(mulf(gl::P - 1, gl::P - 1), 1);
}

/// Like A2 / A5: main only (ell 9, m 2), the mask (11, 2).
#[test]
fn h1_two_mask_claims_leak_and_three_do_not_main_only() {
    check("main (10, 1)", &vec![(10, 1, vec![(0, 8), (256, 7)])]);
}

/// Like A1 / A4: 3 data commitments, stretch 0 / 1 / 1, the mask (12, 2).
#[test]
fn h1_two_mask_claims_leak_and_three_do_not_with_a_stretch() {
    let shapes = vec![(11, 1, vec![(0, 9), (512, 8)]), (10, 1, vec![(0, 8)]), (10, 1, vec![(0, 7), (128, 6)])];
    check("main (11, 1), cast Y (10, 1), exp Y (10, 1)", &shapes);
}

/// Like A8 / A9: stretch 0 / 2 / 1, the mask (13, 2); release box only.
#[test]
#[ignore = "n = 11 toy, minutes in debug; run in release"]
fn h1_two_mask_claims_leak_and_three_do_not_with_stretch_2() {
    let shapes = vec![(12, 1, vec![(0, 10), (1024, 9)]), (10, 1, vec![(0, 8)]), (11, 1, vec![(0, 9), (768, 7)])];
    check("main (12, 1), cast Y (10, 1), exp Y (11, 1)", &shapes);
}

/// At 1 set of coins the 3rd mask claim costs exactly 1 GF(p^3) value.
#[test]
fn the_third_mask_claim_adds_24_bytes() {
    let p = small().with_sec_bits(4);
    let w = |x: usize, n: u32| cells(n, 0xB000 + x as u64);
    let shapes = super::tests_h1::zk_shapes();
    let len = |k: usize| {
        ZK_K.with(|z| z.set(k));
        let pf = prove(&build_mode(&shapes, &w, &seed_of(9), MODE_H1K3, p));
        ZK_K.with(|z| z.set(ZK_MASK_CLAIMS));
        (pf.to_bytes().len(), pf.pruned_bytes())
    };
    let ((w2, p2), (w3, p3)) = (len(2), len(3));
    println!("H1K3_BYTES zk_shapes, fixed coins: K=2 wire {w2} pruned {p2}; K=3 wire {w3} pruned {p3}");
    assert_eq!((w3 - w2, p3 - p2), (24, 24));
}
