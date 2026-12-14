//! v1.4.4 tests of the stacked FT batch (RSND/p_b2_ftstack.txt rev
//! 2 section 7, S-T9). Slice only: 1 batch of 2 tree kinds (public numerator,
//! public denominator), no family identity, no caller binder. The toy prover
//! is the same author as the verifier: a separate-author twin is owed.

use super::*;
use crate::fasr_next::field::{embed, gl3::Gl3, id_mle};
use crate::fasr_next::fs::{Blake3Chain, Tag};
use crate::fasr_next::site::{clear_reject, last_reject, mutate};

type C = Gl3;
const N: usize = 3;

fn rnd(tag: u64, i: u64) -> C {
    let m = (tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xD1B5_4A32_D192_ED03)).rotate_left(19);
    embed::<C>((m % 1_000_003) as i128 + 2)
}

fn gamma() -> C {
    embed::<C>(5_000_011)
}

fn chain() -> Blake3Chain {
    Blake3Chain::new(b"ftstack-test", 0, C::FIELD_ID, &[0u8; 32])
}

/// Forces the first `ft/stack` squeeze to the zero element (both sides).
struct ZeroFirst {
    inner: Blake3Chain,
    done: bool,
}

impl FsChain for ZeroFirst {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.inner.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<super::super::field::B> {
        let c = self.inner.squeeze_coords(tag, k);
        if tag == FT_STACK && !self.done {
            self.done = true;
            return c.iter().map(|_| super::super::field::B::from(0u64)).collect();
        }
        c
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

#[derive(Clone)]
struct Toy {
    p: Vec<Vec<C>>,
    q: Vec<Vec<C>>,
    /// Numerator of every pad leaf of pad tree `T` (honest 0).
    pad_p: C,
}

fn toy(t: usize) -> Toy {
    let (mut p, mut q) = (vec![], vec![]);
    for i in 0..t {
        if i % 2 == 0 {
            p.push(vec![C::one(); 1 << N]);
            q.push((0..1u64 << N).map(|x| rnd(i as u64 + 1, x)).collect());
        } else {
            p.push((0..1u64 << N).map(|x| rnd(i as u64 + 50, x)).collect());
            q.push((0..1u64 << N).map(|x| gamma() - embed::<C>(x as i128)).collect());
        }
    }
    Toy { p, q, pad_p: C::zero() }
}

fn public(t: usize, leaf: &[C]) -> Public<C> {
    if t % 2 == 0 { Public::Num(C::one()) } else { Public::Den(gamma() - id_mle(leaf)) }
}

fn eq_table(z: &[C]) -> Vec<C> {
    let mut t = vec![C::one()];
    for &zk in z {
        let mut n = Vec::with_capacity(t.len() * 2);
        n.extend(t.iter().map(|&x| x * (C::one() - zk)));
        n.extend(t.iter().map(|&x| x * zk));
        t = n;
    }
    t
}

fn mle(table: &[C], z: &[C]) -> C {
    let mut cur = table.to_vec();
    for &r in z {
        cur = cur.chunks_exact(2).map(|c| c[0] + r * (c[1] - c[0])).collect();
    }
    cur[0]
}

/// Tamper: add 1 to `t(2)` of round `.1` of layer index `.0`.
type Tam = Option<(usize, usize)>;

fn prove<F: FsChain>(d: &Toy, ch: &mut F, tam: Tam) -> StackProof<C> {
    let t_n = d.p.len();
    let k = stack_k(t_n);
    let nn = N + k;
    let mut lv: Vec<Vec<(C, C)>> = vec![vec![]; nn + 1];
    lv[nn] = (0..1usize << nn)
        .map(|i| {
            let (x, t) = (i & ((1 << N) - 1), i >> N);
            if t < t_n { (d.p[t][x], d.q[t][x]) } else { (d.pad_p, C::one()) }
        })
        .collect();
    for j in (k..nn).rev() {
        lv[j] = (0..1usize << j)
            .map(|y| {
                let (a, b) = (lv[j + 1][2 * y], lv[j + 1][2 * y + 1]);
                (a.0 * b.1 + b.0 * a.1, a.1 * b.1)
            })
            .collect();
    }
    let roots: Vec<[C; 2]> = (0..t_n).map(|t| [lv[k][t].0, lv[k][t].1]).collect();
    let flat: Vec<C> = roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    let mut z: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let mut layers = vec![];
    for (li, j) in (k..nn).enumerate() {
        let lam = C::challenge(ch, FT_STACK_LAM);
        let mut tb: [Vec<C>; 4] = std::array::from_fn(|s| {
            (0..1usize << j)
                .map(|y| {
                    let node = lv[j + 1][2 * y + (s >> 1)];
                    if s & 1 == 0 { node.0 } else { node.1 }
                })
                .collect()
        }); // a0, b0, a1, b1
        let mut rounds = vec![];
        let mut ys = vec![];
        for i in 0..j {
            let er = eq_table(&z[i + 1..]);
            let mut msg = vec![];
            for x in [0i128, 2] {
                let xe = embed::<C>(x);
                let mut s = C::zero();
                for (m, e) in er.iter().enumerate() {
                    let v: Vec<C> = tb.iter().map(|t| t[2 * m] + xe * (t[2 * m + 1] - t[2 * m])).collect();
                    s += *e * (v[0] * v[3] + v[2] * v[1] + lam * v[1] * v[3]);
                }
                msg.push(s);
            }
            if tam == Some((li, i)) {
                msg[1] += C::one();
            }
            absorb_ext(ch, SC_ROUND, &msg);
            let r = C::challenge(ch, SC_CH);
            for t in tb.iter_mut() {
                *t = t.chunks_exact(2).map(|c| c[0] + r * (c[1] - c[0])).collect();
            }
            ys.push(r);
            rounds.push(msg);
        }
        let children = [tb[0][0], tb[1][0], tb[2][0], tb[3][0]];
        absorb_ext(ch, FT_CHILDREN, &children);
        let xi = C::challenge(ch, FT_LAYER);
        z = std::iter::once(xi).chain(ys).collect();
        layers.push(StackLayer { rounds, children });
    }
    let leaf = &z[..N];
    let unstack: Vec<C> = (0..t_n)
        .map(|t| if t % 2 == 0 { mle(&d.q[t], leaf) } else { mle(&d.p[t], leaf) })
        .collect();
    absorb_ext(ch, FT_UNSTACK, &unstack);
    StackProof { roots, layers, unstack }
}

fn verdict_with(pr: &StackProof<C>, t_n: usize, ch: &mut impl FsChain) -> Result<FtOut<C>, Option<Site>> {
    clear_reject();
    verify_ft_stacked(t_n, N, pr, &public, ch).ok_or_else(last_reject)
}

fn run(d: &Toy, tam: Tam) -> Result<FtOut<C>, Option<Site>> {
    let pr = prove(d, &mut chain(), tam);
    verdict_with(&pr, d.p.len(), &mut chain())
}

fn tag(r: &Result<FtOut<C>, Option<Site>>) -> String {
    match r {
        Err(Some(s)) => format!("REJECTED at Some({s:?})"),
        Ok(_) => "accepted".into(),
        Err(None) => "refused with no site".into(),
    }
}

fn forgery(name: &str, r: &Result<FtOut<C>, Option<Site>>, expected: Site) {
    println!("FORGERY ft stack {name} v1.4.4 (k = 3): {} (expected: {expected:?})", tag(r));
}

fn kill(name: &str, off: &str, r: &Result<FtOut<C>, Option<Site>>) {
    let how = if r.is_ok() { "ACCEPT" } else { "UNEXPECTED refusal" };
    println!("KILL ft stack {name} v1.4.4 (k = 3), {off}: {how}");
}

#[test]
fn honest_twin_stacked_batches_accept_and_leaves_match_v144() {
    for t_n in [1usize, 2, 6, 8] {
        let d = toy(t_n);
        let out = run(&d, None).unwrap_or_else(|e| panic!("T = {t_n}: {e:?}"));
        assert_eq!(out.leaves.len(), t_n);
        for t in 0..t_n {
            assert_eq!(out.leaves[t][0], mle(&d.p[t], &out.zeta), "T = {t_n} tree {t} p");
            assert_eq!(out.leaves[t][1], mle(&d.q[t], &out.zeta), "T = {t_n} tree {t} q");
        }
    }
    assert_eq!(stack_k(1), 0);
    assert_eq!((stack_k(2), stack_k(6), stack_k(8), stack_k(65)), (1, 3, 3, 7));
}

#[test]
fn a_false_leaf_off_its_public_half_is_refused_at_ft_unstack_and_the_kill_accepts_v144() {
    // tree 1 (public denominator): 1 leaf denominator moved off gamma - x
    let mut d = toy(6);
    d.q[1][3] = gamma() - embed::<C>(5);
    // tree 2 (public numerator 1): 1 leaf numerator 2
    let mut e = toy(6);
    e.p[2][2] = embed::<C>(2);
    for (name, bad) in [("false denominator off the table", d), ("numerator 2 in a range witness", e)] {
        let r = run(&bad, None);
        forgery(name, &r, Site::FtUnstack);
        assert_eq!(r.as_ref().err(), Some(&Some(Site::FtUnstack)), "{name}");
        let _k = mutate(Site::FtUnstack);
        let k = run(&bad, None);
        kill(name, "FtUnstack off", &k);
        assert!(k.is_ok(), "{name}: kill");
    }
}

#[test]
fn a_pad_with_a_nonzero_numerator_is_refused_at_ft_layer_relation_v144() {
    let mut d = toy(6);
    d.pad_p = C::one();
    let r = run(&d, None);
    forgery("pad numerator 1", &r, Site::FtLayerRelation);
    assert_eq!(r.as_ref().err(), Some(&Some(Site::FtLayerRelation)));
    {
        let _a = mutate(Site::FtLayerRelation);
        let k = run(&d, None);
        println!("KILL ft stack pad numerator 1 v1.4.4 (k = 3), FtLayerRelation off, 2nd defence FtUnstack: {}", tag(&k));
        assert_eq!(k.as_ref().err(), Some(&Some(Site::FtUnstack)));
        let _b = mutate(Site::FtUnstack);
        let k2 = run(&d, None);
        kill("pad numerator 1", "FtLayerRelation off and FtUnstack off", &k2);
        assert!(k2.is_ok());
    }
}

#[test]
fn a_forged_t2_is_refused_at_the_layer_final_and_the_kill_accepts_v144() {
    let d = toy(6);
    for (name, at) in [("t(2) of round 0 at the first layer", (0usize, 0usize)), ("t(2) of round 2 at the last layer", (N - 1, 4))] {
        let r = run(&d, Some(at));
        forgery(name, &r, Site::FtLayerRelation);
        assert_eq!(r.as_ref().err(), Some(&Some(Site::FtLayerRelation)), "{name}");
        let _k = mutate(Site::FtLayerRelation);
        let k = run(&d, Some(at));
        kill(name, "FtLayerRelation off", &k);
        assert!(k.is_ok(), "{name}: the layer final is the only defence");
    }
}

#[test]
fn a_dropped_unstack_value_and_a_zero_root_denominator_are_named_v144() {
    let d = toy(6);
    let mut pr = prove(&d, &mut chain(), None);
    pr.unstack.pop();
    let r = verdict_with(&pr, 6, &mut chain());
    forgery("dropped un-stack value", &r, Site::ProofShape);
    assert_eq!(r.err(), Some(Some(Site::ProofShape)));
    let mut pr = prove(&d, &mut chain(), None);
    pr.roots[2][1] = C::zero();
    let r = verdict_with(&pr, 6, &mut chain());
    forgery("root with Q = 0", &r, Site::FtRootZero);
    assert_eq!(r.err(), Some(Some(Site::FtRootZero)));
}

#[test]
fn a_zero_eq_coordinate_is_refused_by_name_v144() {
    let d = toy(6);
    let mut pc = ZeroFirst { inner: chain(), done: false };
    let pr = prove(&d, &mut pc, None);
    let mut vc = ZeroFirst { inner: chain(), done: false };
    let r = verdict_with(&pr, 6, &mut vc);
    forgery("eq coordinate zero", &r, Site::ScRoundSum);
    assert_eq!(r.err(), Some(Some(Site::ScRoundSum)));
}
