//! H1 (hiding-on) self-checks: honest openings pass, pads and the ZK mask
//! move every opened value from proof to proof, opened values look uniform
//! (statistics only, not a proof), tampers and bad inputs refuse.

use super::gl;
use super::merkle;
use super::params::Params;
use super::pcs::*;
use super::tests::{Case, cells, chain, claims_for, e3, expected_events, small, splitmix};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{ChallengeField, canon};
use crate::fasr_next::fs::RecordingChain;
use ark_ff::{Field, One};

type E = Gl3;

pub(super) fn seed_of(i: u64) -> [u8; 32] {
    *blake3::hash(&i.to_le_bytes()).as_bytes()
}

/// Data shapes `(log_n, log_m, slots)` with every slot below the pad slot.
pub(super) fn zk_shapes() -> Vec<(u32, u32, Vec<(u64, u32)>)> {
    vec![
        (16, 6, vec![(0, 15), (32768, 12), (40960, 9), (49151, 0)]),
        (12, 3, vec![(0, 11), (1024, 5)]),
        (13, 3, vec![(0, 12), (4096, 10), (6143, 0)]),
    ]
}

/// Commit `wit(x)` per data shape (pad slot zeroed) and, under H1, the ZK
/// mask; claims from a fixed generator, so they depend on the witness only.
pub(super) fn build(
    shapes: &[(u32, u32, Vec<(u64, u32)>)],
    wit: &dyn Fn(usize, u32) -> Vec<u64>,
    seed: &[u8; 32],
    zk: bool,
    p: Params,
) -> Case {
    build_mode(shapes, wit, seed, if zk { MODE_H1K3 } else { MODE_SALTED }, p)
}

/// [`build`] in T1 mode `mode` (1, 3 or [`MODE_H1K3E`]); mode 1 and 3 zero
/// the 256 m slot, H1-K3E the 512 m slot.
pub(super) fn build_mode(
    shapes: &[(u32, u32, Vec<(u64, u32)>)],
    wit: &dyn Fn(usize, u32) -> Vec<u64>,
    seed: &[u8; 32],
    mode: u8,
    p: Params,
) -> Case {
    let (zk, zk_e) = (mode & 2 != 0, mode == MODE_H1K3E);
    let mut rng = 0x4831_0001u64;
    let (mut coms, mut claims) = (Vec::new(), Vec::new());
    let mut ell_max = 0;
    for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
        let shape = Shape { log_n: *log_n, log_m: *log_m };
        let cfg = CommitCfg { layer: 3, oracle: x as u32 + 1, salted: true, zk, zk_e };
        let start = if zk_e { pad_slot_start(shape, cfg) } else { pad_start(shape) };
        let mut c = wit(x, *log_n);
        for v in c.iter_mut().skip(start as usize) {
            *v = 0;
        }
        claims.push(claims_for(&c, *log_n, slots, &mut rng, e3));
        coms.push(commit(&c, shape, cfg, seed, &p).unwrap());
        ell_max = ell_max.max(shape.ell());
    }
    if zk_e {
        coms.push(commit_zk_mask_e(ell_max, 3, seed, &p).unwrap());
        claims.push(vec![]);
    } else if zk {
        coms.push(commit_zk_mask(ell_max, 3, seed, &p).unwrap());
        claims.push(vec![]);
    }
    Case { coms, claims, p }
}

fn random_wit(x: usize, log_n: u32) -> Vec<u64> {
    cells(log_n, 0x4831_1000 + x as u64)
}

pub(super) fn zk_three(seed: &[u8; 32]) -> Case {
    build(&zk_shapes(), &random_wit, seed, true, small())
}

#[test]
fn h1_honest_openings_pass_and_run_t1_to_t11() {
    let c = zk_three(&seed_of(1));
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
    assert_eq!(pf.zk_vals.len(), ZK_MASK_CLAIMS);
    let item0: Vec<u8> = pf.zk_vals.iter().flat_map(|v| {
        let mut b = [0u8; 24];
        v.write_le(&mut b);
        b
    }).collect();
    assert_eq!(pf.to_bytes()[..72], item0[..], "wire item 0: 3 x 24 B");
    assert_eq!(pf.row_vals.len(), 64 + 8 + 8 + 4, "the 4 ZK mask rows join the batch");
    assert_eq!(pf.base_open.len(), 4);
    // T1-T11 with K = 4: no new tag, no new event.
    let want = expected_events(&c.p, &[6, 3, 3, ZK_MASK_LOG_M], 10);
    for who in ["prover", "verifier"] {
        let mut rec = RecordingChain::new(chain());
        if who == "prover" {
            let refs: Vec<&Committed> = c.coms.iter().collect();
            open(&refs, &c.claims, &c.p, &mut rec).unwrap();
        } else {
            let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
            verify(&pubs, &c.claims, &c.p, &pf, &mut rec).unwrap();
        }
        let got: Vec<(u8, &str, usize)> =
            rec.events.iter().map(|e| (e.kind, std::str::from_utf8(e.tag).unwrap(), e.bytes.len())).collect();
        assert_eq!(got.len(), want.len(), "{who}: event count");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!((g.0, g.1), (w.0, w.1), "{who}: event {i}");
            if let Some(len) = w.2 {
                assert_eq!(g.2, len, "{who}: event {i} length");
            }
        }
        // T1 carries mode byte 3 (salted | H1) for each of the 4 commitments.
        let t1 = &rec.events[0].bytes;
        assert_eq!((0..4).map(|k| t1[28 + 49 * k + 48]).collect::<Vec<_>>(), vec![3; 4], "{who}");
    }
    // At the settled point ell_max 10 is below the H1-K3 floor (10.21 rule 5).
    let s = build(&zk_shapes(), &random_wit, &seed_of(2), true, Params::SETTLED);
    let refs: Vec<&Committed> = s.coms.iter().collect();
    let mut ro = RecordingChain::new(chain());
    let floor = C2pError::BadInput("hiding opening below the H1-K3 floor");
    assert_eq!(open(&refs, &s.claims, &s.p, &mut ro).err(), Some(floor), "settled, ell_max 10");
    assert!(ro.events.is_empty());
}

/// 2 proofs of 1 witness with 2 seeds: the claims are equal, every pad cell
/// and mask cell differs, and every opened value differs, also against the
/// other proof's codeword at the same row and leaf (spec 10.5 test (i)).
#[test]
fn h1_pads_and_the_mask_change_every_proof() {
    let (a, b) = (zk_three(&seed_of(10)), zk_three(&seed_of(11)));
    assert_eq!(a.claims, b.claims, "1 witness, 1 claim set");
    for x in 0..3 {
        let st = pad_start(a.coms[x].shape) as usize;
        let (pa, pb) = (&a.coms[x].cells()[st..], &b.coms[x].cells()[st..]);
        assert_eq!(pa.len(), ZK_PAD_COEFFS * a.coms[x].shape.m());
        assert!(pa.iter().zip(pb).all(|(u, v)| u != v), "pad cells of commitment {x}");
        assert_eq!(&a.coms[x].cells()[..st], &b.coms[x].cells()[..st], "data cells equal");
        assert_ne!(a.coms[x].root(), b.coms[x].root());
    }
    assert!(a.coms[3].cells().iter().zip(b.coms[3].cells()).all(|(u, v)| u != v), "mask cells");
    let (pa, _) = a.prove();
    let (pb, _) = b.prove();
    for (x, leaves) in pa.base_open.iter().enumerate() {
        for l in leaves {
            for (j, v) in l.body.iter().enumerate() {
                assert_ne!(*v, b.coms[x].codeword()[j][l.index as usize], "x {x} row {j} leaf {}", l.index);
            }
        }
    }
    let all_ne = |u: &[E], v: &[E]| u.len() == v.len() && u.iter().zip(v).all(|(s, t)| s != t);
    assert!(all_ne(&pa.row_vals, &pb.row_vals), "row values");
    assert!(all_ne(&pa.zk_vals, &pb.zk_vals), "mask claim values");
    assert!(all_ne(&pa.final_msg, &pb.final_msg), "final message");
    let flat = |s: &[[E; 3]]| s.iter().flatten().copied().collect::<Vec<E>>();
    assert!(all_ne(&flat(&pa.sc_reduce), &flat(&pb.sc_reduce)), "reduction rounds");
    assert!(all_ne(&flat(&pa.sc_tail), &flat(&pb.sc_tail)), "tail rounds");
    // The same seed derives every pad and mask cell again, bit-equal.
    let a2 = zk_three(&seed_of(10));
    assert!(a.coms.iter().zip(&a2.coms).all(|(u, v)| u.root() == v.root() && u.cells() == v.cells()));
}

/// A tester that holds a candidate witness recomputes opened base values.
/// Salted only: it accepts the true witness at every value and catches the
/// changed row of the other. H1: no value matches, even for the true one.
#[test]
fn h1_defeats_the_candidate_witness_test_that_works_without_it() {
    let changed = 37_007usize;
    let wit_b = |x: usize, n: u32| {
        let mut c = random_wit(x, n);
        if x == 0 {
            c[changed] = gl::add(c[changed], 1);
        }
        c
    };
    let shapes = zk_shapes();
    for zk in [false, true] {
        let a = build(&shapes, &random_wit, &seed_of(20), zk, small());
        let b = build(&shapes, &wit_b, &seed_of(20), zk, small());
        assert_eq!(a.claims, b.claims, "cell {changed} is in no claim slot");
        // Candidate A: the data rows with an all-zero pad slot.
        let rows = |x: usize| -> Vec<Vec<u64>> {
            let com = &a.coms[x];
            let m = com.shape.m();
            let mut cl = random_wit(x, com.shape.log_n);
            for v in cl.iter_mut().skip(pad_start(com.shape) as usize) {
                *v = 0;
            }
            (0..m).map(|j| cl.iter().skip(j).step_by(m).copied().collect()).collect()
        };
        for (name, case) in [("A", &a), ("B", &b)] {
            let (pf, _) = case.prove();
            let (mut hit, mut tot, mut row0_hit) = (0usize, 0usize, 0usize);
            for x in 0..3 {
                let r = rows(x);
                let d = case.coms[x].shape.ell() + case.p.rate0();
                for l in &pf.base_open[x] {
                    let y = gl::point(d, l.index);
                    for (j, v) in l.body.iter().enumerate() {
                        let ok = *v == gl::horner(&r[j], y);
                        hit += ok as usize;
                        tot += 1;
                        row0_hit += (ok && x == 0 && j == changed % 64) as usize;
                    }
                }
            }
            let n0 = pf.base_open[0].len();
            match (zk, name) {
                (false, "A") => assert_eq!(hit, tot, "salted only: the true witness explains every value"),
                (false, _) => assert_eq!((hit, row0_hit), (tot - n0, 0), "salted only: B's changed row shows"),
                (true, _) => assert_eq!(hit, 0, "H1 {name}: no opened value matches a candidate"),
            }
        }
    }
}

/// Coordinate 0 of an `E` value, as a canonical `u64`.
fn c0(e: &E) -> u64 {
    canon(e.coords()[0])
}

/// Fixed-position values of a proof (positions that exist in every proof).
fn stats(pf: &Opening<E>, zk: bool) -> Vec<(&'static str, u64)> {
    let mut v = vec![
        ("sc_reduce[0][0]", c0(&pf.sc_reduce[0][0])),
        ("sc_reduce[0][2]", c0(&pf.sc_reduce[0][2])),
        ("sc_reduce[5][1]", c0(&pf.sc_reduce[5][1])),
        ("row_vals[0]", c0(&pf.row_vals[0])),
        ("row_vals[3]", c0(&pf.row_vals[3])),
        ("base[0][0].body[0]", pf.base_open[0][0].body[0]),
        ("base[0][0].body[3]", pf.base_open[0][0].body[3]),
        ("final_msg[0]", c0(&pf.final_msg[0])),
        ("sc_tail[0][1]", c0(&pf.sc_tail[0][1])),
        ("tail[0][0].body[0]", c0(&pf.tail_open[0][0].body[0])),
    ];
    if zk {
        v.push(("zk_vals[0]", c0(&pf.zk_vals[0])));
        v.push(("zk_vals[2]", c0(&pf.zk_vals[2])));
        v.push(("row_vals[4] (mask)", c0(&pf.row_vals[4])));
        v.push(("base[1][0].body[0] (mask)", pf.base_open[1][0].body[0]));
    }
    v
}

fn bucket(v: u64) -> usize {
    ((v as u128 * 16) / gl::P as u128) as usize
}

fn chi2_uniform(h: &[usize; 16], n: usize) -> f64 {
    let e = n as f64 / 16.0;
    h.iter().map(|&o| (o as f64 - e).powi(2) / e).sum()
}

fn chi2_two(a: &[usize; 16], b: &[usize; 16]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| **x + **y > 0).map(|(&x, &y)| (x as f64 - y as f64).powi(2) / (x + y) as f64).sum()
}

/// Statistical sanity, not a proof: over `C2P_H1_N` seeds (default 48), the
/// top 4 bits of 13 fixed-position values are uniform (chi^2, 15 df, limit
/// 60, about p = 1e-7) for an all-zero witness A and for a witness B with
/// the same claims, and A and B agree (2-sample chi^2). Control: salted
/// only, the same values of witness A are far from uniform.
#[test]
fn h1_opened_values_look_uniform_and_do_not_depend_on_the_witness() {
    let n: usize = std::env::var("C2P_H1_N").ok().and_then(|s| s.parse().ok()).unwrap_or(48);
    let shapes = vec![(12u32, 2u32, vec![(0u64, 11u32), (2048, 9)])];
    let zero = |_: usize, n: u32| vec![0u64; 1usize << n];
    let wit_b = |_: usize, n: u32| {
        let mut c = vec![0u64; 1usize << n];
        let mut s = 77u64;
        for v in c.iter_mut().take(3072).skip(2560) {
            *v = gl::canon(splitmix(&mut s));
        }
        c
    };
    let hist = |wit: &dyn Fn(usize, u32) -> Vec<u64>, zk: bool| -> Vec<(&'static str, [usize; 16])> {
        let mut out: Vec<(&'static str, [usize; 16])> = Vec::new();
        for i in 0..n as u64 {
            let c = build(&shapes, wit, &seed_of(1000 + i), zk, small());
            let (pf, d) = c.prove();
            assert_eq!(c.check(&pf), Ok(d));
            for (k, (name, v)) in stats(&pf, zk).into_iter().enumerate() {
                if out.len() <= k {
                    out.push((name, [0; 16]));
                }
                out[k].1[bucket(v)] += 1;
            }
        }
        out
    };
    let (ha, hb) = (hist(&zero, true), hist(&wit_b, true));
    let mut worst = 0f64;
    for ((name, a), (_, b)) in ha.iter().zip(&hb) {
        let (ua, ub, ab) = (chi2_uniform(a, n), chi2_uniform(b, n), chi2_two(a, b));
        println!("H1_STAT n={n} {name}: chi2 uniform A {ua:.1} B {ub:.1}, A vs B {ab:.1}");
        assert!(ua < 60.0 && ub < 60.0 && ab < 60.0, "{name}");
        worst = worst.max(ua).max(ub).max(ab);
    }
    println!("H1_STAT n={n} worst chi2 {worst:.1} (limit 60, 15 df)");
    for (name, h) in hist(&zero, false) {
        let u = chi2_uniform(&h, n);
        println!("H1_STAT_CONTROL n={n} salted only {name}: chi2 uniform {u:.1}");
        assert!(u > 60.0, "control {name}: a zero witness must show without H1");
    }
}

#[test]
fn h1_tampers_refuse_at_the_named_site() {
    let c = zk_three(&seed_of(30));
    let (pf, _) = c.prove();
    let site = |f: &dyn Fn(&mut Opening<E>)| {
        let mut t = pf.clone();
        f(&mut t);
        c.check(&t).err()
    };
    let r = |s| Some(C2pError::Refused(s));
    assert_eq!(site(&|t| t.zk_vals[0] += E::one()), r("sc_reduce"), "mask claim value");
    assert_eq!(site(&|t| t.zk_vals[1] += E::one()), r("sc_reduce"), "mask claim value 2");
    assert_eq!(site(&|t| t.zk_vals[2] += E::one()), r("sc_reduce"), "mask claim value 3");
    assert_eq!(site(&|t| { t.zk_vals.pop(); }), r("shape"), "2 mask values (the leaking H1)");
    assert_eq!(site(&|t| t.zk_vals.push(E::one())), r("shape"), "4 mask values");
    assert_eq!(site(&|t| t.zk_vals.clear()), r("shape"), "no mask value");
    assert_eq!(site(&|t| t.sc_reduce[2][0] += E::one()), r("sc_reduce"));
    assert_eq!(site(&|t| t.row_vals[81] += E::one()), r("row_vals"), "a ZK mask row value");
    assert_eq!(site(&|t| t.row_vals[3] += E::one()), r("row_vals"));
    assert_eq!(site(&|t| t.base_open[3][0].body[1] ^= 1), r("base_open"), "a ZK mask leaf");
    assert_eq!(site(&|t| t.base_open[3][2].salt.as_mut().unwrap()[0] ^= 1), r("base_open"));
    assert_eq!(site(&|t| t.base_open[1][0].body[0] ^= 1), r("base_open"), "a padded data leaf");
    assert_eq!(site(&|t| { t.base_open[3].pop(); }), r("base_open"));
    assert_eq!(site(&|t| t.tail_open[0][4].body[3] += E::one()), r("tail_open"));
    assert_eq!(site(&|t| t.tail_roots[1][7] ^= 1), r("tail_open"));
    assert_eq!(site(&|t| t.sc_tail[1][1] += E::one()), r("sc_tail"));
    assert!(site(&|t| t.final_msg[0] += E::one()).is_some());
    let last = pf.sc_tail.len() - 1;
    assert_eq!(site(&|t| t.sc_tail[last][2] += E::one()), r("final_check"));
    // A wrong data claim value is refused.
    let mut bad = zk_three(&seed_of(30));
    bad.claims[0][1].value += E::one();
    assert!(bad.check(&pf).is_err());
    // A salted-only proof of the same data is not an H1 proof: wrong T1 mode.
    let plain = build(&zk_shapes(), &random_wit, &seed_of(30), false, small());
    let (pp, _) = plain.prove();
    assert!(c.check(&pp).is_err());
}

/// Every H1 input rule refuses by name before any transcript event.
#[test]
fn h1_input_rules_refuse_before_any_transcript_event() {
    let c = zk_three(&seed_of(40));
    let (pf, _) = c.prove();
    let p = c.p;
    let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
    let check = |refs: &[CommitmentRef], claims: &[Vec<Claim<E>>], want: C2pError, what: &str| {
        let mut rv = RecordingChain::new(chain());
        assert_eq!(verify(refs, claims, &p, &pf, &mut rv).err(), Some(want), "{what}");
        assert!(rv.events.is_empty(), "{what}: no event");
    };
    let bad = |s| C2pError::BadInput(s);
    let mut r = pubs.clone();
    r.iter_mut().for_each(|x| x.cfg.salted = false);
    check(&r, &c.claims, bad("zk needs salted leaves"), "H1 without salts");
    check(&pubs[..3], &c.claims[..3], bad("zk mask missing"), "no ZK mask");
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 13, log_m: 3 };
    check(&r, &c.claims, bad("zk mask shape"), "mask m 8");
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 11, log_m: 2 };
    check(&r, &c.claims, bad("zk mask shape"), "mask ell 9 < ell_max");
    // 1.4: ell_max is over the data, so a longer mask does not set it.
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 13, log_m: 2 };
    check(&r, &c.claims, bad("zk mask shape"), "mask ell 11 > data ell_max 10");
    let long = commit_zk_mask(11, 3, &seed_of(40), &p).unwrap();
    let mut coms: Vec<&Committed> = c.coms[..3].iter().collect();
    coms.push(&long);
    let mut ro = RecordingChain::new(chain());
    assert_eq!(open(&coms, &c.claims, &p, &mut ro).err(), Some(bad("zk mask shape")), "open, mask (13, 2)");
    assert!(ro.events.is_empty(), "open, mask (13, 2): no event");
    let mut cl = c.claims.clone();
    cl[3] = vec![c.claims[0][0].clone()];
    check(&pubs, &cl, bad("zk mask claims are built, not given"), "caller claims on the mask");
    let mut cl = c.claims.clone();
    cl[1][1].slot = Subcube { offset: 2048, log_size: 5 };
    check(&pubs, &cl, bad("claim on the pad slot"), "claim in the pad slot");
    let mut cl = c.claims.clone();
    cl[0].push(Claim { slot: Subcube { offset: 0, log_size: 16 }, point: vec![E::one(); 16], value: E::one() });
    check(&pubs, &cl, bad("claim on the pad slot"), "whole-commitment claim");
    let mut cl = c.claims.clone();
    cl[2].clear();
    check(&pubs, &cl, bad("commitment with 0 claims"), "0 claims (v1.3.2 D13 a)");
    let mut r = pubs.clone();
    r[1].cfg.zk = false;
    check(&r, &c.claims, bad("batch config"), "mixed modes");
    // Without H1 the mask oracle id is refused, and so are mask values.
    let mut r = pubs.clone();
    r.iter_mut().for_each(|x| x.cfg.zk = false);
    check(&r, &c.claims, C2pError::Refused("shape"), "values without H1");
    let mut no_vals = pf.clone();
    no_vals.zk_vals.clear();
    let mut rv = RecordingChain::new(chain());
    assert_eq!(verify(&r, &c.claims, &p, &no_vals, &mut rv).err(), Some(bad("oracle id")));
    assert!(rv.events.is_empty());
    // Commit-side rules.
    let s = Shape { log_n: 12, log_m: 3 };
    let cfg = CommitCfg { layer: 3, oracle: 2, salted: true, zk: true, zk_e: false };
    let mut cl = cells(12, 5);
    assert_eq!(commit(&cl, s, cfg, &seed_of(1), &p).err(), Some(bad("pad slot not zero")));
    cl.iter_mut().skip(pad_start(s) as usize).for_each(|v| *v = 0);
    assert!(commit(&cl, s, cfg, &seed_of(1), &p).is_ok());
    assert_eq!(commit(&cl, s, CommitCfg { salted: false, ..cfg }, &seed_of(1), &p).err(), Some(bad("zk needs salted leaves")));
    assert_eq!(commit(&cl, s, CommitCfg { oracle: ORACLE_ZK_MASK, ..cfg }, &seed_of(1), &p).err(), Some(bad("zk mask: use commit_zk_mask")));
    let short = Shape { log_n: 11, log_m: 3 };
    assert_eq!(commit(&vec![0; 1 << 11], short, cfg, &seed_of(1), &p).err(), Some(bad("row too short for the zk pads")));
    // The mask claim points (h1_zk.txt R2b, R2d): any 2 of the 3 fresh
    // directions per round are independent, and rank [e_k(j)] = 3.
    let pt = |k: usize| zk_point::<E>(k, 1)[0];
    let f = |k: usize| {
        let (c, two) = (pt(k), E::one() + E::one());
        (two * c - E::one()) * (c * (E::one() - c)).inverse().unwrap()
    };
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        assert_ne!(f(a), f(b), "(2c - 1) / (c (1 - c)) differs for points {a}, {b}");
    }
    let row = |k: usize| {
        let c = pt(k);
        [(E::one() - c) * (E::one() - c), c * (E::one() - c), c * c]
    };
    let (r0, r1, r2) = (row(0), row(1), row(2));
    let det = r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]);
    assert_ne!(det, E::from_base(0u64.into()), "eq((c_k, c_k), j) has rank 3 over E");
    let mut bytes: Vec<(Vec<u8>, usize)> = (0..ZK_MASK_CLAIMS)
        .map(|k| {
            let c = pt(k).coords();
            assert!(c[1] != 0u64.into() || c[2] != 0u64.into(), "point {k} is not in F_p");
            let mut b = vec![0u8; 24];
            pt(k).write_le(&mut b);
            (b, k)
        })
        .collect();
    assert_eq!(bytes[2].0, [vec![0u8; 8], vec![1, 0, 0, 0, 0, 0, 0, 0], vec![1, 0, 0, 0, 0, 0, 0, 0]].concat(), "X + X^2");
    bytes.sort();
    assert_eq!(bytes.iter().map(|b| b.1).collect::<Vec<_>>(), vec![1, 0, 2], "T2 order: X^2, X, X + X^2");
}

/// Production sizes of the H1 pad slots and the ZK mask (spec 10.7 shapes).
#[test]
fn h1_pad_slots_fit_the_production_shapes() {
    for (shape, used) in [
        (Shape { log_n: 31, log_m: 6 }, 1_732_395_008u64 - (1 << 14)),
        (Shape { log_n: 21, log_m: 3 }, 1_259_520),
        (Shape { log_n: 27, log_m: 3 }, 102_236_160),
        (Shape { log_n: 33, log_m: 8 }, 6_828_867_584 - (1 << 14)),
    ] {
        let pad = (ZK_PAD_COEFFS * shape.m()) as u64;
        assert_eq!(pad_start(shape) + pad, 1 << shape.log_n);
        assert!(used <= pad_start(shape), "{shape:?}: {used} cells fit below the pad slot");
        assert!(pad.is_power_of_two() && pad_start(shape) % pad == 0, "1 aligned sub-cube");
    }
    let st = C2pStatement { layout: Layout::Base, layer: 0, hiding: true };
    assert_eq!(st.shapes()[3], (ORACLE_ZK_MASK, Shape { log_n: 27, log_m: 2 }), "mode 3 in force");
    assert_eq!(check_shape(st.shapes()[3].1, &Params::SETTLED), Ok(()));
}

/// Each pad, mask cell and base salt of a layer comes from its own label.
#[test]
fn h1_pad_and_mask_labels_of_a_layer_are_injective_and_used_at_each_call_site() {
    use std::collections::HashSet;
    let seed = seed_of(60);
    let c = zk_three(&seed);
    let (mut labels, mut values) = (HashSet::new(), HashSet::new());
    let mut per_oracle = Vec::new();
    for com in &c.coms {
        let (layer, oracle, n) = (com.cfg.layer, com.cfg.oracle, 1u64 << com.shape.log_n);
        let start = if oracle == ORACLE_ZK_MASK { 0 } else { pad_start(com.shape) };
        for i in start..n {
            let v = com.cells()[i as usize];
            assert_eq!(v, merkle::pad_cell(&seed, layer, oracle, i), "oracle {oracle} cell {i}: drawn from its own label");
            assert!(labels.insert(merkle::pad_label(layer, oracle, i)), "oracle {oracle} cell {i}: label repeats");
            assert!(values.insert(v), "oracle {oracle} cell {i}: value repeats in the layer");
        }
        per_oracle.push((oracle, n - start));
        let leaves = com.tree().levels[0].len() as u64;
        for q in 0..leaves {
            let salt = merkle::leaf_salt(&seed, layer, oracle, q);
            let body: Vec<u8> = com.leaf_body(q).iter().flat_map(|x| x.to_le_bytes()).collect();
            let d = merkle::leaf_digest(base_tree_domain(oracle), Some(&salt), &body);
            assert_eq!(com.tree().levels[0][q as usize], d, "oracle {oracle} leaf {q}: salt from its own label");
            assert!(labels.insert(merkle::salt_label(layer, oracle, q)), "oracle {oracle} leaf {q}: salt label repeats");
        }
    }
    assert_eq!(per_oracle, vec![(1, 256 * 64), (2, 256 * 8), (3, 256 * 8), (ORACLE_ZK_MASK, 4 << 10)]);
    let next = commit_zk_mask(10, 4, &seed, &c.p).unwrap();
    assert!(next.cells().iter().all(|v| !values.contains(v)), "layer 4 mask repeats a layer-3 value");
}
