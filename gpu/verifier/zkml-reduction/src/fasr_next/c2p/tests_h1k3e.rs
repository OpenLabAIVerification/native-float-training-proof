//! H1-K3E self-checks (`RZK/h1_zk.txt` 12, row "RZK s4 H1-K3E"): honest
//! openings, the 512 m pad slot, the GF(p^3) mask cells and their labels,
//! the floor and fallback refusals, tampers, bytes against H1-K3 at fixed
//! coins, and the leak toy with E mask cells.

use super::gl;
use super::merkle;
use super::params::Params;
use super::pcs::*;
use super::tests::{Case, cells, chain, dummy_for, expected_events, one_claim_each, small};
use super::tests_h1::{build_mode, seed_of};
use super::tests_h1k3::{COINS, Coins, measure_in};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::fs::RecordingChain;
use ark_ff::One;

type E = Gl3;
type Shapes = Vec<(u32, u32, Vec<(u64, u32)>)>;

/// Data shapes with every row 2^ell >= 4,096 (mode 7: 2,048 pads) and every slot below the
/// 2,048 m pad slot: main ell 13, cast Y ell 12, exp Y ell 13.
pub(super) fn zk_e_shapes() -> Shapes {
    vec![
        (19, 6, vec![(0, 18), (262144, 16), (327680, 14), (393215, 0)]),
        (15, 3, vec![(0, 13), (8192, 11), (16383, 0)]),
        (16, 3, vec![(0, 15), (32768, 13), (49151, 0)]),
    ]
}

pub(super) fn wit_e(x: usize, log_n: u32) -> Vec<u64> {
    cells(log_n, 0x4B33_E000 + x as u64)
}

pub(super) fn zk_three_e(seed: &[u8; 32]) -> Case {
    build_mode(&zk_e_shapes(), &wit_e, seed, MODE_H1K3E, small())
}

fn pubs(c: &Case) -> Vec<CommitmentRef> {
    c.coms.iter().map(|x| x.public()).collect()
}

/// `mu_j(y)` of mask row `j` by Horner over E (independent of the NTT).
fn mask_row_at(com: &Committed, j: usize, y: u64) -> E {
    let (m, n) = (com.shape.m(), 1usize << com.shape.ell());
    let c = com.cells();
    let coef = |i: usize| -> E {
        let k = 3 * (j + m * i);
        E::from_coords(&[B::from(c[k]), B::from(c[k + 1]), B::from(c[k + 2])]).unwrap()
    };
    let yy = E::from_base(B::from(y));
    (0..n).rev().fold(E::from_base(B::from(0u64)), |acc, i| acc * yy + coef(i))
}

#[test]
fn h1k3e_honest_openings_pass_and_run_t1_to_t11() {
    let c = zk_three_e(&seed_of(101));
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
    assert_eq!(pf.zk_vals.len(), ZK_MASK_CLAIMS);
    assert_eq!(pf.row_vals.len(), 64 + 8 + 8 + 2, "the 2 E rows of the mask join the batch");
    let mask = &c.coms[3];
    assert_eq!((mask.shape, mask.cfg.mode()), (Shape { log_n: 14, log_m: 1 }, MODE_H1K3E));
    assert_eq!(MODE_H1K3E, 7, "row RZK s4 H1-K3E (1)");
    assert!(pf.base_open[3].iter().all(|l| l.body.len() == 6 && l.salt.is_some()), "48 B mask bodies, salted");
    let u0: Vec<u64> = pf.base_open[0].iter().map(|l| l.index).collect();
    let u3: Vec<u64> = pf.base_open[3].iter().map(|l| l.index).collect();
    assert_eq!(u0, u3, "main and mask have ell = ell_max: 1 leaf set");
    // The opened mask leaves hold mu_0(y_q), mu_1(y_q), a_0 first.
    let d3 = mask.shape.ell() + c.p.rate0();
    for l in pf.base_open[3].iter().take(4) {
        for j in 0..2 {
            let v = mask_row_at(mask, j, gl::point(d3, l.index));
            let want: Vec<u64> = v.coords().iter().map(|x| crate::fasr_next::field::canon(*x)).collect();
            assert_eq!(&l.body[3 * j..3 * j + 3], &want[..], "leaf {} row {j}", l.index);
        }
    }
    let want = expected_events(&c.p, &[6, 3, 3, ZK_MASK_E_LOG_M], 13);
    for who in ["prover", "verifier"] {
        let mut rec = RecordingChain::new(chain());
        if who == "prover" {
            let refs: Vec<&Committed> = c.coms.iter().collect();
            open(&refs, &c.claims, &c.p, &mut rec).unwrap();
        } else {
            verify(&pubs(&c), &c.claims, &c.p, &pf, &mut rec).unwrap();
        }
        let got: Vec<(u8, &str, usize)> =
            rec.events.iter().map(|e| (e.kind, std::str::from_utf8(e.tag).unwrap(), e.bytes.len())).collect();
        assert_eq!(got.len(), want.len(), "{who}: event count (no new event)");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!((g.0, g.1), (w.0, w.1), "{who}: event {i}");
            if let Some(len) = w.2 {
                assert_eq!(g.2, len, "{who}: event {i} length");
            }
        }
        // T1: mode byte 7 for all 4; the mask entry is (ell_max + 1, 1).
        let t1 = &rec.events[0].bytes;
        assert_eq!((0..4).map(|k| t1[28 + 49 * k + 48]).collect::<Vec<_>>(), vec![MODE_H1K3E; 4], "{who}");
        let u32_at = |o: usize| u32::from_le_bytes(t1[o..o + 4].try_into().unwrap());
        assert_eq!((u32_at(28 + 49 * 3 + 32), u32_at(28 + 49 * 3 + 36)), (14, 1), "{who}: T1 mask shape");
        // T5: 82 row values.
        assert_eq!(rec.events.iter().find(|e| e.tag == b"c2p/row_vals").unwrap().bytes.len(), 24 * 82);
    }
}

/// Each pad of the 512 m slot, each coordinate of each E mask cell and each
/// base salt of a layer comes from its own label; the labels are distinct.
#[test]
fn h1k3e_pads_fill_the_top_512m_subcube_and_e_mask_cells_use_their_own_labels() {
    use std::collections::HashSet;
    let seed = seed_of(102);
    let c = zk_three_e(&seed);
    let (mut labels, mut values) = (HashSet::new(), HashSet::new());
    let mut per_oracle = Vec::new();
    for (x, com) in c.coms.iter().enumerate() {
        let (layer, oracle, n) = (com.cfg.layer, com.cfg.oracle, 1u64 << com.shape.log_n);
        if oracle == ORACLE_ZK_MASK {
            assert_eq!(com.cells().len() as u64, 3 * n, "3 coordinates per E cell");
            for i in 0..3 * n {
                let v = com.cells()[i as usize];
                assert_eq!(v, merkle::pad_cell(&seed, layer, oracle, i), "mask coordinate {i} = 3 c + t");
                assert!(labels.insert(merkle::pad_label(layer, oracle, i)), "mask label {i} repeats");
                assert!(values.insert(v), "mask value {i} repeats in the layer");
            }
            let in_f = (0..n as usize).filter(|&k| com.cells()[3 * k + 1] == 0 && com.cells()[3 * k + 2] == 0).count();
            assert_eq!(in_f, 0, "every mask cell is a GF(p^3) value outside F_p");
            per_oracle.push((oracle, 3 * n));
        } else {
            let (m, ell) = (com.shape.m() as u64, com.shape.ell());
            let start = pad_slot_start(com.shape, com.cfg);
            assert_eq!((n - start, start % (2048 * m)), (2048 * m, 0), "x {x}: top aligned 2048 m sub-cube");
            // Coefficient k = i / m: bits 11 .. ell - 1 all 1, bits 8..10 pick 1 of 8 blocks.
            let top = (1u64 << (ell - 11)) - 1;
            for b in 0..8u64 {
                for i in [start + 256 * m * b, start + 256 * m * (b + 1) - 1] {
                    assert_eq!(((i / m) >> 11, ((i / m) >> 8) & 7), (top, b), "x {x} cell {i}");
                }
            }
            let mut input = wit_e(x, com.shape.log_n);
            input[start as usize..].iter_mut().for_each(|v| *v = 0);
            assert_eq!(&com.cells()[..start as usize], &input[..start as usize], "x {x}: data cells unchanged");
            for i in start..n {
                let v = com.cells()[i as usize];
                assert_eq!(v, merkle::pad_cell(&seed, layer, oracle, i), "x {x} pad {i}: its own label");
                assert!(labels.insert(merkle::pad_label(layer, oracle, i)), "x {x} pad label {i} repeats");
                assert!(values.insert(v), "x {x} pad value {i} repeats");
            }
            per_oracle.push((oracle, n - start));
        }
        let leaves = com.tree().levels[0].len() as u64;
        for q in 0..leaves {
            let salt = merkle::leaf_salt(&seed, layer, oracle, q);
            let body: Vec<u8> = com.leaf_body(q).iter().flat_map(|x| x.to_le_bytes()).collect();
            let d = merkle::leaf_digest(base_tree_domain(oracle), Some(&salt), &body);
            assert_eq!(com.tree().levels[0][q as usize], d, "oracle {oracle} leaf {q}: salt from its own label");
            assert!(labels.insert(merkle::salt_label(layer, oracle, q)), "oracle {oracle} salt label {q} repeats");
        }
    }
    assert_eq!(per_oracle, vec![(1, 2048 * 64), (2, 2048 * 8), (3, 2048 * 8), (ORACLE_ZK_MASK, 3 << 14)]);
    // Mask leaf: u32 domain || u64 len 48 || salt || 2 x 24 B = 92 B.
    let lb = c.coms[3].leaf_bytes(5);
    assert_eq!((lb.len(), u64::from_le_bytes(lb[4..12].try_into().unwrap())), (92, 48));
    assert_eq!(&lb[..4], &0xC200_0004u32.to_le_bytes(), "tree_domain of oracle 4");
    let next = commit_zk_mask_e(13, 4, &seed, &c.p).unwrap();
    assert!(next.cells().iter().all(|v| !values.contains(v)), "layer 4 mask repeats a layer-3 value");
}

/// Every H1-K3E input rule refuses by name before any transcript event.
#[test]
fn h1k3e_input_rules_refuse_before_any_transcript_event() {
    let c = zk_three_e(&seed_of(103));
    let (pf, _) = c.prove();
    let p = c.p;
    let pubs = pubs(&c);
    let bad = |s| C2pError::BadInput(s);
    let check = |refs: &[CommitmentRef], claims: &[Vec<Claim<E>>], p: &Params, want: C2pError, what: &str| {
        let mut rv = RecordingChain::new(chain());
        assert_eq!(verify(refs, claims, p, &pf, &mut rv).err(), Some(want), "{what}");
        assert!(rv.events.is_empty(), "{what}: no event");
    };
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 13, log_m: 2 };
    check(&r, &c.claims, &p, bad("zk mask shape"), "the H1-K3 mask shape (4 rows)");
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 11, log_m: 0 };
    check(&r, &c.claims, &p, bad("zk mask shape"), "1 E row");
    let mut r = pubs.clone();
    r[3].shape = Shape { log_n: 15, log_m: 1 };
    check(&r, &c.claims, &p, bad("zk mask shape"), "mask ell 14 > data ell_max 13");
    let mut r = pubs.clone();
    r[3].cfg.zk_e = false;
    check(&r, &c.claims, &p, bad("batch config"), "an F mask in an H1-K3E batch");
    let mut r = pubs.clone();
    r.iter_mut().for_each(|x| x.cfg.zk = false);
    check(&r, &c.claims, &p, bad("mode"), "E mask bit without the hiding bit");
    let mut r = pubs.clone();
    r[1].shape = Shape { log_n: 14, log_m: 3 };
    check(&r, &c.claims, &p, bad("row too short for the zk pads"), "cast Y ell 11: 2^11 <= 2,048");
    // A slot inside the 2048 m slot but below the 256 m slot of H1-K3.
    let mut cl = c.claims.clone();
    cl[0].push(Claim { slot: Subcube { offset: 393216, log_size: 13 }, point: vec![E::one(); 13], value: E::one() });
    check(&pubs, &cl, &p, bad("claim on the pad slot"), "claim in the lower pad block");
    // Commit side: the 2048 m slot must come in as 0.
    let s = Shape { log_n: 15, log_m: 3 };
    let cfg = CommitCfg { layer: 3, oracle: 2, salted: true, zk: true, zk_e: true };
    let mut cl = cells(15, 5);
    cl[pad_start(s) as usize..].iter_mut().for_each(|v| *v = 0);
    assert_eq!(commit(&cl, s, cfg, &seed_of(1), &p).err(), Some(bad("pad slot not zero")), "lower block not 0");
    assert!(commit(&cl, s, CommitCfg { zk_e: false, ..cfg }, &seed_of(1), &p).is_ok(), "H1-K3 takes it");
    cl[pad_slot_start(s, cfg) as usize..].iter_mut().for_each(|v| *v = 0);
    assert!(commit(&cl, s, cfg, &seed_of(1), &p).is_ok());
    assert_eq!(commit(&cl, s, CommitCfg { zk: false, ..cfg }, &seed_of(1), &p).err(), Some(bad("mode")));
    let short = Shape { log_n: 14, log_m: 3 };
    assert_eq!(commit(&vec![0; 1 << 14], short, cfg, &seed_of(1), &p).err(), Some(bad("row too short for the zk pads")));
}

/// D30 (2): the model oracle 5 holds P_R = 2^19 pads per row, every other
/// oracle 2,048. A model row that cannot hold P_R is refused by name.
#[test]
fn model_oracle_takes_2_pow_19_pads_and_a_short_model_row_is_refused() {
    let p = small();
    let bad = |s| C2pError::BadInput(s);
    let model = CommitCfg { layer: END_LAYER, oracle: ORACLE_MODEL, salted: true, zk: true, zk_e: true };
    assert_eq!(model.pad_coeffs(), 1 << 19);
    assert_eq!(CommitCfg { oracle: ORACLE_BOUNDARY, ..model }.pad_coeffs(), 4096);
    assert_eq!(pad_slot_start(Shape { log_n: 31, log_m: 6 }, model), 2_113_929_216);
    let short = Shape { log_n: 16, log_m: 3 };
    assert_eq!(commit(&vec![0; 1 << 16], short, model, &seed_of(1), &p).err(), Some(bad("row too short for the zk pads")));
    let ok = Shape { log_n: 21, log_m: 1 };
    let mut c = cells(21, 7);
    c[pad_slot_start(ok, model) as usize..].iter_mut().for_each(|v| *v = 0);
    assert!(commit(&c, ok, model, &seed_of(1), &p).is_ok());
}

/// Proof-level scope (spec v1.3.3 10.21 rules 5, 6): at the settled point
/// an H1-K3E opening with `ell_max < 19`, an H1-K3 opening with `ell_max <
/// 25` and a hiding opening under the K = 1 fallback (either mode, any n)
/// refuse by name, before any event, in open and in verify.
#[test]
fn hiding_openings_below_the_floor_or_in_the_k1_fallback_are_refused() {
    let set = Params::SETTLED;
    let floor = C2pError::BadInput("hiding opening below the H1-K3E floor");
    let fallback = C2pError::BadInput("hiding opening under the K = 1 fallback");
    let floor3 = C2pError::BadInput("hiding opening below the H1-K3 floor");
    // Real commitments at ell_max 13, settled Params: open and verify refuse.
    let s = build_mode(&zk_e_shapes(), &wit_e, &seed_of(104), MODE_H1K3E, set);
    let refs: Vec<&Committed> = s.coms.iter().collect();
    let mut ro = RecordingChain::new(chain());
    assert_eq!(open(&refs, &s.claims, &set, &mut ro).err(), Some(floor.clone()), "open, ell_max 13");
    assert!(ro.events.is_empty());
    let (pf, _) = zk_three_e(&seed_of(104)).prove();
    let mut rv = RecordingChain::new(chain());
    assert_eq!(verify(&pubs(&s), &s.claims, &set, &pf, &mut rv).err(), Some(floor.clone()), "verify, ell_max 13");
    assert!(rv.events.is_empty());
    // K = 1 fallback (main and its mask) with real commitments: open refuses.
    let k1: Vec<&Committed> = vec![&s.coms[0], &s.coms[3]];
    let cl1 = vec![s.claims[0].clone(), vec![]];
    let mut ro = RecordingChain::new(chain());
    assert_eq!(open(&k1, &cl1, &set, &mut ro).err(), Some(fallback.clone()), "open, K = 1");
    assert!(ro.events.is_empty());
    // At test Params the same K = 1 opening runs (toy scope only).
    let t = build_mode(&zk_e_shapes()[..1], &wit_e, &seed_of(104), MODE_H1K3E, small());
    let (tp, td) = t.prove();
    assert_eq!(t.check(&tp), Ok(td), "test Params: K = 1 toy opening");
    // Shapes only (roots dummy): the floor at 18 / 19, the fallback at n = 25.
    let r = |shape, oracle, mode: u8| CommitmentRef {
        root: [7u8; 32],
        shape,
        cfg: CommitCfg { layer: 5, oracle, salted: true, zk: true, zk_e: mode == MODE_H1K3E },
    };
    let sh = |n, m| Shape { log_n: n, log_m: m };
    let run = |refs: &[CommitmentRef]| -> (Option<C2pError>, usize) {
        let mut rec = RecordingChain::new(chain());
        let e = verify(refs, &one_claim_each(refs), &set, &dummy_for(refs), &mut rec).err();
        (e, rec.events.len())
    };
    let e7 = MODE_H1K3E;
    let at = |ell: u32| vec![r(sh(ell + 6, 6), 1, e7), r(sh(21, 3), 2, e7), r(sh(ell + 3, 3), 3, e7), r(sh(ell + 1, 1), 4, e7)];
    assert_eq!(run(&at(18)), (Some(floor.clone()), 0), "ell_max 18");
    assert_eq!(run(&at(19)), (Some(C2pError::Refused("shape")), 3), "ell_max 19 passes the input checks");
    let main = r(sh(31, 6), 1, e7);
    let (cast, expy) = (r(sh(21, 3), 2, e7), r(sh(27, 3), 3, e7));
    let mask = r(sh(26, 1), 4, e7);
    assert_eq!(run(&[main, cast, expy, mask]), (Some(C2pError::Refused("shape")), 3), "shared opening, n = 25");
    assert_eq!(run(&[main, mask]), (Some(fallback.clone()), 0), "K = 1 main, n = 25");
    assert_eq!(run(&[r(sh(27, 3), 3, e7), r(sh(25, 1), 4, e7)]), (Some(fallback.clone()), 0), "K = 1 exp Y");
    assert_eq!(run(&[r(sh(21, 2), 2, e7), r(sh(20, 1), 4, e7)]), (Some(fallback.clone()), 0), "K = 1 cast Y (21, 2)");
    assert_eq!(run(&[main, cast, mask]), (Some(fallback.clone()), 0), "2 data commitments");
    // H1-K3 (mode 3) falls under the fallback rule too, at any n.
    let k3 = |shape, oracle| r(shape, oracle, MODE_H1K3);
    assert_eq!(run(&[k3(sh(31, 6), 1), k3(sh(27, 2), 4)]), (Some(fallback.clone()), 0), "H1-K3, K = 1, n = 25");
    assert_eq!(run(&[k3(sh(27, 3), 3), k3(sh(26, 2), 4)]), (Some(fallback), 0), "H1-K3, K = 1, n = 24");
    // The H1-K3 floor: n = 24 refused (the 1x128x16 shape), n = 25 passes.
    let at3 = |ell: u32| vec![k3(sh(ell + 6, 6), 1), k3(sh(21, 3), 2), k3(sh(27, 3), 3), k3(sh(ell + 2, 2), 4)];
    assert_eq!(run(&at3(24)), (Some(floor3), 0), "H1-K3, ell_max 24");
    assert_eq!(run(&at3(25)), (Some(C2pError::Refused("shape")), 3), "H1-K3, ell_max 25");
}

/// Shapes-only hiding refs at the settled point with data `ell_max` = `ell`.
fn hiding_refs_at(ell: u32, mode: u8) -> Vec<CommitmentRef> {
    let r = |log_n, log_m, oracle| CommitmentRef {
        root: [7u8; 32],
        shape: Shape { log_n, log_m },
        cfg: CommitCfg { layer: 5, oracle, salted: true, zk: true, zk_e: mode == MODE_H1K3E },
    };
    let mask = if mode == MODE_H1K3E { r(ell + 1, 1, 4) } else { r(ell + 2, 2, 4) };
    vec![r(ell + 6, 6, 1), r(21, 3, 2), r(ell + 3, 3, 3), mask]
}

/// Verify on dummy claims and proof: the error and the transcript events.
fn run_settled(refs: &[CommitmentRef]) -> (Option<C2pError>, usize) {
    let mut rec = RecordingChain::new(chain());
    let e = verify(refs, &one_claim_each(refs), &Params::SETTLED, &dummy_for(refs), &mut rec).err();
    (e, rec.events.len())
}

/// N1: lemma H1-ZK-E covers `19 <= n <= 25` (`h1_zk.txt` 12.2). At the
/// settled point an H1-K3E opening with `n = ell_max` 26 to 30 (all pass
/// `check_shape`) refuses by name before any event; `n = 25` passes, also
/// with the option A main `(33, 8)`.
#[test]
fn h1k3e_openings_above_n_25_are_refused() {
    let ceil = Some(C2pError::BadInput("hiding opening above the H1-K3E ceiling"));
    assert_eq!(run_settled(&hiding_refs_at(25, MODE_H1K3E)), (Some(C2pError::Refused("shape")), 3), "n = 25");
    let mut opt_a = hiding_refs_at(25, MODE_H1K3E);
    opt_a[0].shape = Shape { log_n: 33, log_m: 8 };
    assert_eq!(run_settled(&opt_a), (Some(C2pError::Refused("shape")), 3), "option A main (33, 8): n = 25");
    for n in 26..=30 {
        let refs = hiding_refs_at(n, MODE_H1K3E);
        assert!(refs.iter().all(|r| check_shape(r.shape, &Params::SETTLED).is_ok()), "n = {n}: shapes pass");
        assert_eq!(run_settled(&refs), (ceil.clone(), 0), "n = {n}");
    }
}

/// N1: lemma H1-ZK covers `n = 25` only (`h1_zk.txt` 3; R3a-y is signed for
/// `n >= 25`, but the lemma's scope and its error count are at `n = 25`).
/// So an H1-K3 opening with `n` 26 to 30 refuses by name before any event.
#[test]
fn h1k3_openings_above_n_25_are_refused() {
    let ceil = Some(C2pError::BadInput("hiding opening above the H1-K3 ceiling"));
    assert_eq!(run_settled(&hiding_refs_at(25, MODE_H1K3)), (Some(C2pError::Refused("shape")), 3), "n = 25");
    let mut opt_a = hiding_refs_at(25, MODE_H1K3);
    opt_a[0].shape = Shape { log_n: 33, log_m: 8 };
    assert_eq!(run_settled(&opt_a), (Some(C2pError::Refused("shape")), 3), "option A main (33, 8): n = 25");
    for n in 26..=30 {
        let refs = hiding_refs_at(n, MODE_H1K3);
        assert!(refs.iter().all(|r| check_shape(r.shape, &Params::SETTLED).is_ok()), "n = {n}: shapes pass");
        assert_eq!(run_settled(&refs), (ceil.clone(), 0), "n = {n}");
    }
}

/// Parse T2 (`c2p/claims`): per commitment, its claims as (point, value).
fn t2_claims(b: &[u8]) -> Vec<Vec<(Vec<E>, E)>> {
    fn take<'a>(b: &'a [u8], o: &mut usize, n: usize) -> &'a [u8] {
        *o += n;
        &b[*o - n..*o]
    }
    let u32_at = |x: &[u8]| u32::from_le_bytes(x.try_into().unwrap()) as usize;
    let mut o = 0usize;
    let mut out = Vec::new();
    while o < b.len() {
        let cnt = u32_at(take(b, &mut o, 4));
        let mut cs = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            take(b, &mut o, 8);
            let ls = u32_at(take(b, &mut o, 4));
            let point = take(b, &mut o, 24 * ls).chunks(24).map(e_le).collect();
            cs.push((point, e_le(take(b, &mut o, 24))));
        }
        out.push(cs);
    }
    out
}

/// An E element from its canonical LE coordinates (`a_0` first).
fn e_le(x: &[u8]) -> E {
    let c: Vec<B> = x.chunks(8).map(|w| B::from(u64::from_le_bytes(w.try_into().unwrap()))).collect();
    E::from_coords(&c).unwrap()
}

/// N2 (R4, spec 10.21) from the transcript alone, in modes 3 and 7: the 3
/// mask claims are the last 3 of T2, in T2 order `X^2`, `X`, `X + X^2`, and
/// the reduction starts at `sum_i gamma^i v_i` over T2, so they take
/// `gamma^N_d`, `gamma^(N_d + 1)`, `gamma^(N_d + 2)`. The verifier's own
/// R4 check refuses a gap, a swap and a mask that is not last.
#[test]
fn hiding_mask_claims_take_consecutive_gamma_powers_after_the_data_claims() {
    let e = |c: [u64; 3]| E::from_coords(&c.map(B::from)).unwrap();
    for (name, c) in [("H1-K3E", zk_three_e(&seed_of(106))), ("H1-K3", super::tests_h1::zk_three(&seed_of(106)))] {
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let mut tr = RecordingChain::new(chain());
        let pf = open(&refs, &c.claims, &c.p, &mut tr).unwrap();
        let ev = &tr.events;
        assert_eq!((ev[1].tag, ev[2].tag), (&b"c2p/claims"[..], &b"c2p/gamma"[..]), "{name}: T2, T3");
        let t2 = t2_claims(&ev[1].bytes);
        assert_eq!(t2.len(), 4, "{name}: 3 data commitments and the mask");
        let mask = &t2[3];
        let pts: Vec<E> = mask.iter().map(|(pt, _)| pt[0]).collect();
        assert_eq!(pts, vec![e([0, 0, 1]), e([0, 1, 0]), e([0, 1, 1])], "{name}: T2 order X^2, X, X + X^2");
        let v = &pf.zk_vals;
        assert_eq!(mask.iter().map(|x| x.1).collect::<Vec<_>>(), vec![v[1], v[0], v[2]], "{name}: wire item 0 in T2");
        let gamma = e_le(&ev[2].bytes);
        let vals: Vec<E> = t2.iter().flatten().map(|x| x.1).collect();
        let n_d = vals.len() - 3;
        let batch = |gap: usize| -> E {
            let mut acc = E::from_base(B::from(0u64));
            for (i, &x) in vals.iter().enumerate() {
                let ex = if i + 1 == vals.len() { i + gap } else { i };
                acc += (0..ex).fold(E::one(), |a, _| a * gamma) * x;
            }
            acc
        };
        let s = pf.sc_reduce[0];
        assert_eq!(s[0] + s[1], batch(0), "{name}: N_d = {n_d}, mask at gamma^N_d .. gamma^(N_d + 2)");
        assert_ne!(s[0] + s[1], batch(1), "{name}: a gamma gap is seen");
        // The verifier's R4 check on build-order coefficients.
        let pubs = pubs(&c);
        let mut full = c.claims.clone();
        let n = pubs[3].shape.log_n;
        full[3] = (0..3).map(|k| Claim { slot: Subcube { offset: 0, log_size: n }, point: zk_point(k, n), value: v[k] }).collect();
        let pw = |i: usize| (0..i).fold(E::one(), |a, _| a * gamma);
        let mut coefs: Vec<Vec<E>> = full.iter().map(|cs| vec![E::one(); cs.len()]).collect();
        let r4 = |m: [usize; 3], coefs: &mut Vec<Vec<E>>| {
            coefs[3] = m.iter().map(|&i| pw(i)).collect();
            check_r4(&pubs, &full, &coefs[..], gamma)
        };
        let bad = Err(C2pError::Refused("zk mask gamma powers"));
        assert_eq!(r4([n_d + 1, n_d, n_d + 2], &mut coefs), Ok(()), "{name}: R4");
        assert_eq!(r4([n_d + 1, n_d, n_d + 3], &mut coefs), bad, "{name}: gap before X + X^2");
        assert_eq!(r4([n_d + 2, n_d, n_d + 3], &mut coefs), bad, "{name}: gap before X");
        assert_eq!(r4([n_d, n_d + 1, n_d + 2], &mut coefs), bad, "{name}: build order, not T2 order");
        assert_eq!(r4([n_d, n_d - 1, n_d + 1], &mut coefs), bad, "{name}: mask not last");
    }
}

#[test]
fn h1k3e_tampers_refuse_at_the_named_site() {
    let c = zk_three_e(&seed_of(105));
    let (pf, _) = c.prove();
    let site = |f: &dyn Fn(&mut Opening<E>)| {
        let mut t = pf.clone();
        f(&mut t);
        c.check(&t).err()
    };
    let r = |s| Some(C2pError::Refused(s));
    for k in 0..ZK_MASK_CLAIMS {
        assert_eq!(site(&|t| t.zk_vals[k] += E::one()), r("sc_reduce"), "mask claim value {k}");
    }
    assert_eq!(site(&|t| { t.zk_vals.pop(); }), r("shape"), "2 mask values");
    assert_eq!(site(&|t| t.row_vals[80] += E::one()), r("row_vals"), "mask row 0 value");
    assert_eq!(site(&|t| t.row_vals[81] += E::one()), r("row_vals"), "mask row 1 value");
    assert_eq!(site(&|t| t.row_vals.push(E::one())), r("shape"), "4 mask row values (H1-K3 count)");
    for limb in 0..6 {
        assert_eq!(site(&|t| t.base_open[3][0].body[limb] ^= 1), r("base_open"), "mask leaf limb {limb}");
    }
    assert_eq!(site(&|t| t.base_open[3][0].body[4] = gl::P), r("base_open"), "a mask limb >= p");
    assert_eq!(site(&|t| t.base_open[3][1].body.truncate(4)), r("base_open"), "4 F limbs (H1-K3 body)");
    assert_eq!(site(&|t| t.base_open[3][2].salt.as_mut().unwrap()[0] ^= 1), r("base_open"));
    assert_eq!(site(&|t| t.base_open[0][0].body[0] ^= 1), r("base_open"), "a padded data leaf");
    let last = pf.sc_tail.len() - 1;
    assert_eq!(site(&|t| t.sc_tail[last][2] += E::one()), r("final_check"));
    // An H1-K3 proof of the same data is not an H1-K3E proof, and back.
    let k3 = build_mode(&zk_e_shapes(), &wit_e, &seed_of(105), MODE_H1K3, small());
    assert_eq!(k3.claims, c.claims, "every claim slot is below both pad slots");
    let (p3, d3) = k3.prove();
    assert_eq!(k3.check(&p3), Ok(d3));
    assert!(c.check(&p3).is_err(), "H1-K3 proof, H1-K3E statement");
    assert!(k3.check(&pf).is_err(), "H1-K3E proof, H1-K3 statement");
}

/// Proof bytes vs H1-K3 at 1 set of coins (absorbs ignored), `t0 = 189`:
/// each mask leaf body grows 32 -> 48 B and the mask sends 2 row values, not
/// 4, so the wire and the pruned proof grow by `16 |U_4| - 48`.
#[test]
fn h1k3e_bytes_against_h1k3_at_fixed_coins() {
    let p = small();
    let shapes: Shapes = vec![(17, 1, vec![(0, 15)]), (15, 3, vec![(0, 11)]), (16, 3, vec![(0, 12)])];
    let w = |x: usize, n: u32| cells(n, 0xB0E0 + x as u64);
    let run = |mode: u8| {
        let c = build_mode(&shapes, &w, &seed_of(9), mode, p);
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let pf = open(&refs, &c.claims, &p, &mut Coins(COINS)).unwrap();
        assert_eq!(verify(&pubs(&c), &c.claims, &p, &pf, &mut Coins(COINS)), Ok(()), "mode {mode}");
        let u: Vec<usize> = pf.base_open.iter().map(|l| l.len()).collect();
        (pf.to_bytes().len() as i64, pf.pruned_bytes() as i64, u)
    };
    let ((w3, p3, u3), (w7, p7, u7)) = (run(MODE_H1K3), run(MODE_H1K3E));
    assert_eq!(u3, u7, "same coins, same leaf sets");
    let want = 16 * u7[3] as i64 - 48;
    println!(
        "H1K3E_BYTES ell_max 16, t0 {}, fixed coins: |U_4| {}; H1-K3 wire {w3} pruned {p3}; H1-K3E wire {w7} \
         pruned {p7}; delta wire {} pruned {} (16 |U_4| - 48 = {want})",
        p.t0(),
        u7[3],
        w7 - w3,
        p7 - p3
    );
    assert_eq!((w7 - w3, p7 - p3), (want, want));
}

/// The same at the settled Params and the production mask: `ell_max 25`,
/// mask `(26, 1)` (2^27 leaves), 189 + 4 x 155 queries. Release box only.
#[test]
#[ignore = "n = 25 mask (2^27 leaves) at the settled Params: release box, about 40 GiB"]
fn h1k3e_bytes_against_h1k3_at_the_settled_point() {
    let p = Params::SETTLED;
    let shapes: Shapes = vec![(26, 1, vec![(0, 20)]), (12, 2, vec![(0, 10)]), (12, 2, vec![(0, 10)])];
    let w = |x: usize, n: u32| cells(n, 0xB0E5 + x as u64);
    let run = |mode: u8| {
        let t = std::time::Instant::now();
        let c = build_mode(&shapes, &w, &seed_of(25), mode, p);
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let pf = open(&refs, &c.claims, &p, &mut Coins(COINS)).unwrap();
        assert_eq!(verify(&pubs(&c), &c.claims, &p, &pf, &mut Coins(COINS)), Ok(()), "mode {mode}");
        let u: Vec<usize> = pf.base_open.iter().map(|l| l.len()).collect();
        let mask = c.coms[3].shape;
        println!("H1K3E_SETTLED mode {mode}: mask {mask:?}, |U_x| {u:?}, {:.1} s", t.elapsed().as_secs_f64());
        (pf.to_bytes().len() as i64, pf.pruned_bytes() as i64, u)
    };
    let ((w3, p3, u3), (w7, p7, u7)) = (run(MODE_H1K3), run(MODE_H1K3E));
    assert_eq!(u3, u7, "same coins, same leaf sets");
    let want = 16 * u7[3] as i64 - 48;
    println!(
        "H1K3E_SETTLED ell_max 25, t0 {}, fixed coins: |U_4| {}; H1-K3 wire {w3} pruned {p3}; H1-K3E wire {w7} \
         pruned {p7}; delta wire {} pruned {} (16 |U_4| - 48 = {want})",
        p.t0(),
        u7[3],
        w7 - w3,
        p7 - p3
    );
    assert_eq!((w7 - w3, p7 - p3), (want, want));
}

fn leak_e(name: &str, shapes: &Shapes) {
    let three = measure_in(shapes, 3, MODE_H1K3E);
    let two = measure_in(shapes, 2, MODE_H1K3E);
    ZK_E_LOG_M.with(|z| z.set(0));
    let one_row = measure_in(shapes, 3, MODE_H1K3E);
    ZK_E_LOG_M.with(|z| z.set(ZK_MASK_E_LOG_M));
    for (what, l) in [("K=3, 2 E rows", &three), ("K=2, 2 E rows", &two), ("K=3, 1 E row", &one_row)] {
        println!(
            "H1K3E_LEAK {name} {what}: view {} F, rank(pads+mask) {} ({} draws), LEAK {} F-dims",
            l.view_dim, l.rank_r, l.draws, l.leak
        );
    }
    assert_eq!(three.leak, 0, "{name}: H1-K3E leaks nothing");
    assert!(three.d.is_none(), "{name}: no distinguisher at K = 3");
    assert_eq!(two.leak, 3, "{name}: 2 mask claims leak 1 GF(p^3) value");
    assert!(one_row.leak > 0, "{name}: 1 E mask row leaks");
    for (what, l) in [("K=2", &two), ("1 E row", &one_row)] {
        let (va, vb) = l.d.expect("a distinguisher exists");
        println!("H1K3E_D {name} {what}: lam . view, 3 fresh seeds: witness A {va:x?}; witness B {vb:x?}");
        assert!(va.iter().all(|v| *v == va[0]) && vb.iter().all(|v| *v == vb[0]), "{name} {what}: seeds never move it");
        assert_ne!(va[0], vb[0], "{name} {what}: 2 witnesses with equal claims differ");
    }
}

/// Lemma H1-ZK-E at toy size (honest-verifier coins, `sec_bits` 4): no leak
/// with 3 claims and 2 E rows; a leak with 2 claims or with 1 E row.
#[test]
fn h1k3e_leak_toy_main_only() {
    leak_e("main (13, 1), mask (13, 1) E", &vec![(13, 1, vec![(0, 11), (2048, 10)])]);
}

#[test]
fn h1k3e_leak_toy_with_a_stretch() {
    let shapes = vec![(14, 1, vec![(0, 12), (4096, 11)]), (13, 1, vec![(0, 11)]), (13, 1, vec![(0, 10), (1024, 9)])];
    leak_e("main (14, 1), cast Y (13, 1), exp Y (13, 1), mask (14, 1) E", &shapes);
}
