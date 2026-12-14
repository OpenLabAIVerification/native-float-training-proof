//! The head-backward opening (opening index 2: oracle 11, mask 12) and
//! `O_end` with the tail oracle 10: honest round trips, refusals by name
//! before any event, and domain forgeries, each with its kill-check mutant.

use super::gf::{E, F};
use super::prover::{self, Cheat, ClaimIn, CommitIn, Domains, LinTermIn, Order, ProvedEnd};
use super::tests::{statement_of, Rec};
use super::verify::*;
use crate::fasr_next::fs::{Blake3Chain, FsChain};

const SEED: [u8; 32] = [0x5C; 32];
/// Test `Params`: not [`SETTLED`], so the scope rules of 10.21 stay off.
const P: Params = Params { rate0: 2, rate_tail: 3, fold: 4, final_log: 8, sec_bits: 128, ood: 0 };
/// Test head shape `(14, 1)`: `ell = 13`, mode-7 pads from `2^14 - 2 * 2048`.
const HEAD: (u32, u32) = (14, 1);
const PAD_HEAD: u64 = (1 << 14) - (2048 << 1);

fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"c2p-head-test", 1, FIELD_GF3, &[0x11; 32])
}

fn pts(seed: u64, n: u32) -> Vec<E> {
    prover::splitmix(seed, 3 * n as usize).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
}

fn ci(offset: u64, log_size: u32, seed: u64) -> ClaimIn {
    ClaimIn { offset, log_size, point: pts(seed, log_size) }
}

fn cells(seed: u64, log_n: u32, log_m: u32, mode: u8, oracle: u32) -> Vec<F> {
    let mut c = prover::splitmix(seed, 1 << log_n);
    if is_hiding(mode) {
        let pad = (1usize << log_n) - ((pad_coeffs_of(mode, oracle) as usize) << log_m);
        c[pad..].fill(F::ZERO);
    }
    c
}

fn term(x: usize, offset: u64, log_size: u32, s: u64) -> LinTermIn {
    LinTermIn { x, slot: ci(offset, log_size, s), coef: pts(s + 100, 1)[0] }
}

fn clone_pr(p: &ProvedEnd) -> ProvedEnd {
    ProvedEnd { cs: p.cs.clone(), claims: p.claims.clone(), lin: p.lin.clone(), proof: p.proof.clone() }
}

fn head_ins() -> Vec<CommitIn> {
    vec![CommitIn {
        log_n: HEAD.0,
        log_m: HEAD.1,
        layer: HEAD_LAYER_FIELD,
        oracle: ORACLE_HEAD_BWD,
        mode: MODE_H1K3E,
        cells: cells(0x11B, HEAD.0, HEAD.1, MODE_H1K3E, ORACLE_HEAD_BWD),
    }]
}

/// 2 linear claims on oracle 11 (2 and 3 terms); the last ends at the pad.
fn head_lin() -> Vec<Vec<LinTermIn>> {
    vec![vec![term(0, 0, 10, 1), term(0, 4096, 11, 2)], vec![term(0, 1024, 10, 3), term(0, 8192, 12, 4), term(0, 2048, 9, 5)]]
}

fn prove_head(clear: Vec<ClaimIn>) -> (ProvedEnd, [u8; 32]) {
    let mut ch = chain();
    let pr = prover::prove_end(&mut ch, &P, &head_ins(), &[clear], &head_lin(), &SEED, Order::Whir, Cheat::None);
    (pr, ch.digest())
}

type Run = (Result<[u8; 32], Refusal>, usize);

fn run_head_at(st: &Statement, pr: &ProvedEnd, roots: &[(u32, [u8; 32])]) -> Run {
    let mut rc = Rec::new(chain());
    let r = verify_head_bwd_opening_kat(&mut rc, st, &P, &pr.cs, &pr.claims, &pr.lin, roots, &pr.proof);
    let n = rc.ev.len();
    (r.map(|_| rc.digest()), n)
}

fn run_head(pr: &ProvedEnd) -> Run {
    run_head_at(&statement_of(&P, &pr.cs), pr, &[])
}

fn verdict(r: &Result<[u8; 32], Refusal>) -> String {
    match r {
        Ok(_) => "ACCEPT".into(),
        Err(e) => format!("REFUSE {:?} ({})", e.site, e.why),
    }
}

#[test]
fn head_domains_and_ids() {
    assert_eq!((head_base_domain(ORACLE_HEAD_BWD), head_base_domain(ORACLE_HEAD_MASK)), (0xC200_000B, 0xC200_020C));
    for i in 1..=3 {
        assert_eq!(head_tail_domain(i), 0xC201_0200 | i);
        assert_eq!((tail_domain(i), end_tail_domain(i)), (0xC201_0000 | i, 0xC201_0100 | i), "layer and O_end tails unchanged");
    }
    assert_eq!((base_domain(ORACLE_MASK), end_base_domain(7), end_base_domain(15)), (0xC200_0004, 0xC200_0107, 0xC200_010F));
    assert_eq!((end_base_domain(ORACLE_TAIL), end_base_domain(9)), (0xC200_000A, 0xC200_0008));
    assert_eq!((cell_coords(MODE_H1K3E, ORACLE_HEAD_MASK), cell_coords(MODE_H1K3E, ORACLE_HEAD_BWD)), (3, 1));
    assert_eq!((pad_coeffs_of(MODE_H1K3E, ORACLE_HEAD_BWD), pad_coeffs_of(MODE_H1K3E, ORACLE_TAIL)), (2048, 2048));
    assert!(is_end_data_oracle(ORACLE_TAIL) && !is_end_data_oracle(ORACLE_HEAD_BWD) && !is_end_data_oracle(ORACLE_HEAD_MASK));
    assert_eq!(HEAD_LAYER_FIELD >> 16, 2);
    assert_eq!((HEAD_BWD_SHAPE.log_n, HEAD_BWD_SHAPE.log_m, HEAD_MASK_SHAPE.log_n, HEAD_MASK_SHAPE.log_m), (26, 6, 21, 1));
}

/// Honest head opening at a test shape: accepted with equal transcripts,
/// linear claims in any order; the settled door refuses the test shape.
#[test]
fn head_honest_round_trip_accepts() {
    let (pr, dg) = prove_head(Vec::new());
    assert_eq!(pr.cs.iter().map(|c| (c.oracle, c.layer, c.mode)).collect::<Vec<_>>(), [(11, HEAD_LAYER_FIELD, 7), (12, HEAD_LAYER_FIELD, 7)]);
    assert_eq!((pr.cs[1].log_n, pr.cs[1].log_m), (HEAD.0 - HEAD.1 + 1, 1), "mask (ell_max + 1, 1)");
    let (r, n) = run_head(&pr);
    assert_eq!(r, Ok(dg), "honest head opening");
    assert!(n > 0);
    let mut rev = clone_pr(&pr);
    rev.lin = pr.lin.iter().rev().map(|c| LinClaim { terms: c.terms.iter().rev().cloned().collect(), value: c.value }).collect();
    assert_eq!(run_head(&rev).0, Ok(dg), "verifier re-sorts reversed linear claims");
    assert_eq!(run_head_at(&statement_of(&P, &pr.cs), &pr, &[(ORACLE_HEAD_BWD, pr.cs[0].root)]).0, Ok(dg), "root pin");
    let mut rc = Rec::new(chain());
    let st = statement_of(&P, &pr.cs);
    let e = verify_head_bwd_opening(&mut rc, &st, &P, &pr.cs, &pr.claims, &pr.lin, &[], &pr.proof).expect_err("door");
    assert_eq!((e.site, rc.ev.len()), (Site::Statement, 0));
    let st = statement_of(&SETTLED, &pr.cs);
    let e = verify_head_bwd_opening(&mut rc, &st, &SETTLED, &pr.cs, &pr.claims, &pr.lin, &[], &pr.proof).expect_err("shapes");
    assert_eq!((e.site, rc.ev.len()), (Site::Statement, 0));
    assert!(e.why.starts_with("head-backward shapes"), "{}", e.why);
    println!("HEAD honest: K 2, lin {} claims, proof {} B, {n} events: ACCEPT", pr.lin.len(), pr.proof.len());
}

/// Head opening refusals by name, each before any transcript event.
#[test]
fn head_refusals_by_name_before_any_event() {
    let (pr0, _) = prove_head(Vec::new());
    let lt = |oracle, offset, log_size: u32| LinTerm { oracle, offset, log_size, point: pts(77, log_size), coef: E::ONE };
    let clear = |log_size: u32| Claim { offset: 0, log_size, point: pts(78, log_size), value: E::ONE };
    type Edit = Box<dyn Fn(&mut ProvedEnd, &mut Statement, &mut Vec<(u32, [u8; 32])>)>;
    let all_cs = |f: fn(&mut Commitment)| -> Edit {
        Box::new(move |pr, st, _| {
            pr.cs.iter_mut().for_each(f);
            *st = statement_of(&P, &pr.cs);
        })
    };
    let cs_at = |x: usize, oracle: u32| -> Edit {
        Box::new(move |pr, st, _| {
            pr.cs[x].oracle = oracle;
            *st = statement_of(&P, &pr.cs);
        })
    };
    let not_head = "oracle id: not in {11} (12 the mask) in the head-backward opening";
    let cases: Vec<(&str, Edit, Site, &str)> = vec![
        ("clear claim on 11", Box::new(move |pr, _, _| pr.claims[0].push(clear(10))), Site::Input, "secret claim in clear"),
        ("clear claim on the mask 12", Box::new(move |pr, _, _| pr.claims[1].push(clear(13))), Site::Input, "zk mask claims are built, not given"),
        ("cross-opening term on 6 ({6, 11})", Box::new(move |pr, _, _| pr.lin[0].terms.push(lt(ORACLE_BOUNDARY, 0, 3))), Site::Input, "oracle id: linear claim term outside the opening"),
        ("cross-opening term on 10", Box::new(move |pr, _, _| pr.lin[1].terms.push(lt(ORACLE_TAIL, 0, 3))), Site::Input, "oracle id: linear claim term outside the opening"),
        ("linear claim term on the mask 12", Box::new(move |pr, _, _| pr.lin[0].terms.push(lt(ORACLE_HEAD_MASK, 0, 3))), Site::Input, "linear claim term on the mask"),
        ("linear claim with 1 term", Box::new(|pr, _, _| pr.lin[0].terms.truncate(1)), Site::Input, "linear claim with fewer than 2 terms"),
        ("linear claim term with zero coefficient", Box::new(|pr, _, _| pr.lin[1].terms[0].coef = E::ZERO), Site::Input, "linear claim term with zero coefficient"),
        ("linear claim term on the pad slot", Box::new(move |pr, _, _| pr.lin[0].terms.push(lt(ORACLE_HEAD_BWD, PAD_HEAD, 3))), Site::Input, "claim on the pad slot"),
        ("data oracle 10 in the head opening", cs_at(0, ORACLE_TAIL), Site::Input, not_head),
        ("data oracle 6 in the head opening", cs_at(0, ORACLE_BOUNDARY), Site::Input, not_head),
        ("mask 15 in the head opening", cs_at(1, ORACLE_END_MASK_EXT), Site::Input, not_head),
        ("mask 7 in the head opening", cs_at(1, ORACLE_END_MASK), Site::Input, not_head),
        ("mask 4 in the head opening", cs_at(1, ORACLE_MASK), Site::Input, not_head),
        ("layer field 0x00010000", all_cs(|c| c.layer = END_LAYER_FIELD), Site::Statement, "layer field 0x00010000 is not 0x00020000"),
        ("layer field 0", all_cs(|c| c.layer = 0), Site::Statement, "layer field 0x00000000 is not 0x00020000"),
        ("commitments on 0x00010000, statement on 0x00020000", Box::new(|pr, _, _| pr.cs.iter_mut().for_each(|c| c.layer = END_LAYER_FIELD)), Site::Statement, "commitments differ from the statement: X0 layer or mode"),
        ("mode 3", all_cs(|c| c.mode = MODE_H1), Site::Statement, "mode 3 is not the head-backward mode (7)"),
        ("mode 0", all_cs(|c| c.mode = MODE_OPEN), Site::Statement, "mode 0 is not the head-backward mode (7)"),
        ("root of 11 differs from its pin", Box::new(|pr, _, roots| roots.push((ORACLE_HEAD_BWD, { let mut r = pr.cs[0].root; r[0] ^= 1; r }))), Site::Statement, "root mismatch for oracle 11"),
        ("pin on an oracle outside the opening", Box::new(|pr, _, roots| roots.push((ORACLE_TAIL, pr.cs[0].root))), Site::Statement, "missing expected root for oracle 10"),
    ];
    let mut n_cases = 0;
    for (name, edit, site, why) in cases {
        let mut pr = clone_pr(&pr0);
        let mut st = statement_of(&P, &pr.cs);
        let mut roots = Vec::new();
        edit(&mut pr, &mut st, &mut roots);
        let (r, n) = run_head_at(&st, &pr, &roots);
        println!("HEAD REFUSAL {name:<52} {} events {n}", verdict(&r));
        let e = r.expect_err(name);
        assert_eq!((e.site, e.why.as_str(), n), (site, why, 0), "{name}");
        n_cases += 1;
    }
    assert_eq!(n_cases, 20);
    // The schedule alone refuses the layer field and the mode at Input.
    let mut cs = pr0.cs.clone();
    cs.iter_mut().for_each(|c| c.layer = END_LAYER_FIELD);
    let e = schedule_head(&P, &cs, &pr0.claims, &pr0.lin).expect_err("layer");
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "layer field of the head-backward opening is not 0x00020000"));
    let mut cs = pr0.cs.clone();
    cs.iter_mut().for_each(|c| c.mode = MODE_H1);
    let e = schedule_head(&P, &cs, &pr0.claims, &pr0.lin).expect_err("mode");
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "head-backward opening not in mode 7"));
}

/// A clear claim on 11 is refused by the ban alone: with the ban off the
/// same honest proof is accepted (paired mutant).
#[test]
fn head_clear_claim_ban_and_its_mutant() {
    let (pr, dg) = prove_head(vec![ci(0, 10, 9)]);
    assert_eq!(pr.claims[0].len(), 1);
    let (r, n) = run_head(&pr);
    assert_eq!(r.map_err(|e| (e.site, e.why)), Err((Site::Input, "secret claim in clear".into())));
    assert_eq!(n, 0);
    let _off = kill::off_rule(Rule::SecretClear);
    assert_eq!(run_head(&pr).0, Ok(dg), "mutant: ban off accepts the clear claim");
}

/// A proof built under a wrong tail or mask domain is refused at the
/// Merkle check; with that check off it is accepted (paired mutant).
#[test]
fn head_wrong_domains_refused_and_mutants_accept() {
    let tails: [(&str, fn(u32) -> u32); 3] =
        [("O_end tails 0xC2010100", end_tail_domain), ("layer tails 0xC2010000", tail_domain), ("index 3", |i| tail_domain(i) | 3 << 8)];
    let mut n = 0;
    for (name, tail) in tails {
        let (pr, dg) = {
            let _g = prover::domains_cheat(Domains { base: head_base_domain, tail });
            prove_head(Vec::new())
        };
        let r = run_head(&pr).0;
        println!("HEAD TAIL DOMAIN {name:<28} {}", verdict(&r));
        assert_eq!(r.map_err(|e| e.site), Err(Site::TailOpen), "{name}");
        let _off = kill::off(Site::TailOpen);
        assert_eq!(run_head(&pr).0, Ok(dg), "{name}: mutant accepts");
        n += 1;
    }
    let bases: [(&str, fn(u32) -> u32); 3] = [
        ("mask 0xC200000C", base_domain),
        ("mask 0xC200010C", |o| if o == ORACLE_HEAD_MASK { 0xC200_010C } else { base_domain(o) }),
        ("data 0xC200020B", |o| base_domain(o) | 2 << 8),
    ];
    for (name, base) in bases {
        let (pr, dg) = {
            let _g = prover::domains_cheat(Domains { base, tail: head_tail_domain });
            prove_head(Vec::new())
        };
        let r = run_head(&pr).0;
        println!("HEAD BASE DOMAIN {name:<28} {}", verdict(&r));
        assert_eq!(r.map_err(|e| e.site), Err(Site::BaseOpen), "{name}");
        let _off = kill::off(Site::BaseOpen);
        assert_eq!(run_head(&pr).0, Ok(dg), "{name}: mutant accepts");
        n += 1;
    }
    assert_eq!(n, 6);
    // Positive control: the honest domains through the same hook.
    let (pr, dg) = {
        let _g = prover::domains_cheat(Domains { base: head_base_domain, tail: head_tail_domain });
        prove_head(Vec::new())
    };
    assert_eq!(run_head(&pr).0, Ok(dg));
}

// ---- O_end with the tail oracle 10: {6, 10, 15} at a test shape.

const BOUND: (u32, u32) = (13, 0);
const TAIL: (u32, u32) = (14, 1);

fn end_ins(mode: u8) -> Vec<CommitIn> {
    vec![
        CommitIn { log_n: BOUND.0, log_m: BOUND.1, layer: END_LAYER_FIELD, oracle: ORACLE_BOUNDARY, mode, cells: cells(0xE6, BOUND.0, BOUND.1, mode, 6) },
        CommitIn { log_n: TAIL.0, log_m: TAIL.1, layer: END_LAYER_FIELD, oracle: ORACLE_TAIL, mode, cells: cells(0xEA, TAIL.0, TAIL.1, mode, 10) },
    ]
}

fn prove_tail_end(mode: u8, tail_clear: Vec<ClaimIn>) -> (ProvedEnd, [u8; 32]) {
    let lin = vec![vec![term(0, 0, 10, 21), term(1, 0, 10, 22)], vec![term(1, 4096, 11, 23), term(1, 1024, 9, 24)]];
    let cl = vec![vec![ci(2048, 9, 25)], tail_clear];
    let mut ch = chain();
    let pr = prover::prove_end(&mut ch, &P, &end_ins(mode), &cl, &lin, &SEED, Order::Whir, Cheat::None);
    (pr, ch.digest())
}

fn run_end(pr: &ProvedEnd) -> Run {
    let mut rc = Rec::new(chain());
    let r = verify_end_ext_kat(&mut rc, &statement_of(&P, &pr.cs), &P, &pr.cs, &pr.claims, &pr.lin, &[], &pr.proof);
    let n = rc.ev.len();
    (r.map(|_| rc.digest()), n)
}

/// `O_end` admits 10 (mask 15), refuses a clear claim on 10 in mode 7 (the
/// ban alone: its mutant accepts), allows it in mode 0, and refuses 11.
#[test]
fn end_tail_oracle_10_round_trip_and_refusals() {
    let (pr, dg) = prove_tail_end(MODE_H1K3E, Vec::new());
    assert_eq!(pr.cs.iter().map(|c| c.oracle).collect::<Vec<_>>(), [6, 10, 15]);
    let (r, n) = run_end(&pr);
    assert_eq!(r, Ok(dg), "honest O_end {{6, 10, 15}}");
    println!("END+10 honest mode 7: proof {} B, {n} events: ACCEPT", pr.proof.len());
    let (p0, d0) = prove_tail_end(MODE_OPEN, vec![ci(0, 10, 26)]);
    assert_eq!(run_end(&p0).0, Ok(d0), "mode 0 (public debug rows): clear claim on 10 allowed");
    let (pc, dc) = prove_tail_end(MODE_H1K3E, vec![ci(0, 10, 26)]);
    let (r, n) = run_end(&pc);
    assert_eq!((r.map_err(|e| (e.site, e.why)), n), (Err((Site::Input, "secret claim in clear".into())), 0));
    {
        let _off = kill::off_rule(Rule::SecretClear);
        assert_eq!(run_end(&pc).0, Ok(dc), "mutant: ban off accepts the clear claim on 10");
    }
    let lt = |oracle, log_size: u32| LinTerm { oracle, offset: 0, log_size, point: pts(79, log_size), coef: E::ONE };
    type Edit = Box<dyn Fn(&mut ProvedEnd)>;
    let not_end = "oracle id: not in {5, 6} (7 only in a hiding mode) in the proof-end opening";
    let cases: Vec<(&str, Edit, &str)> = vec![
        ("cross-opening term on 11 ({6, 11})", Box::new(move |pr| pr.lin[0].terms.push(lt(ORACLE_HEAD_BWD, 3))), "oracle id: linear claim term outside the opening"),
        ("linear claim term on the mask 15", Box::new(move |pr| pr.lin[0].terms.push(lt(ORACLE_END_MASK_EXT, 3))), "linear claim term on the mask"),
        ("mask 7 with data oracle 10", Box::new(|pr| pr.cs[2].oracle = ORACLE_END_MASK), not_end),
        ("mask 12 in O_end", Box::new(|pr| pr.cs[2].oracle = ORACLE_HEAD_MASK), not_end),
        ("data oracle 11 in O_end", Box::new(|pr| pr.cs[1].oracle = ORACLE_HEAD_BWD), not_end),
        ("data oracle 10 on the head layer field", Box::new(|pr| pr.cs.iter_mut().for_each(|c| c.layer = HEAD_LAYER_FIELD)), "layer field of the proof-end opening is not 0x00010000"),
    ];
    for (name, edit, why) in cases {
        let mut p = clone_pr(&pr);
        edit(&mut p);
        let (r, n) = run_end(&p);
        println!("END+10 REFUSAL {name:<44} {} events {n}", verdict(&r));
        let e = r.expect_err(name);
        assert_eq!((e.site, e.why.as_str(), n), (Site::Input, why, 0), "{name}");
    }
}

/// Scope at the settled `Params`, input checks only: the head opening is
/// `[11, 12]` at `ell` 19 to 25; `O_end` admits 10 only in the full join.
#[test]
fn scope_at_settled_params() {
    let c = |log_n, log_m, layer, oracle| Commitment { root: [0; 32], log_n, log_m, layer, oracle, mode: MODE_H1K3E };
    let lin = |oracles: &[u32]| -> Vec<LinClaim> {
        vec![LinClaim {
            terms: oracles.iter().enumerate().map(|(i, &o)| LinTerm { oracle: o, offset: 0, log_size: 4 + i as u32, point: pts(80 + i as u64, 4 + i as u32), coef: E::ONE }).collect(),
            value: E::ZERO,
        }]
    };
    let two = |o: u32| {
        let mut l = lin(&[o]);
        l[0].terms.push(LinTerm { oracle: o, offset: 1 << 10, log_size: 10, point: pts(90, 10), coef: E::ONE });
        l
    };
    let h = HEAD_LAYER_FIELD;
    let head = [c(26, 6, h, 11), c(21, 1, h, 12)];
    assert!(schedule_head(&SETTLED, &head, &[vec![], vec![]], &two(11)).is_ok(), "settled head (26, 6), (21, 1)");
    let why = |r: Result<Schedule, Refusal>| r.map(|_| ()).map_err(|e| e.why);
    let low = [c(20, 6, h, 11), c(15, 1, h, 12)];
    assert_eq!(why(schedule_head(&SETTLED, &low, &[vec![], vec![]], &two(11))), Err("hiding opening below the H1-K3E floor".into()));
    let high = [c(32, 6, h, 11), c(27, 1, h, 12)];
    assert_eq!(why(schedule_head(&SETTLED, &high, &[vec![], vec![]], &two(11))), Err("hiding opening above the H1-K3E ceiling".into()));
    assert_eq!(why(schedule_head(&SETTLED, &head[..1], &[vec![]], &two(11))), Err("zk mask missing".into()));
    let e = END_LAYER_FIELD;
    let join = [c(26, 6, e, 5), c(26, 6, e, 6), c(26, 6, e, 8), c(26, 6, e, 9), c(26, 6, e, 10), c(21, 1, e, 15)];
    let cl = |n: usize| vec![vec![]; n];
    assert!(schedule_end(&SETTLED, &join, &cl(6), &lin(&[5, 6, 8, 9, 10])).is_ok(), "O_end join {{5, 6, 8, 9, 10, 15}}");
    let part = [c(26, 6, e, 5), c(26, 6, e, 6), c(26, 6, e, 10), c(21, 1, e, 15)];
    assert_eq!(why(schedule_end(&SETTLED, &part, &cl(4), &lin(&[5, 6, 10]))), Err("hiding opening under the K = 1 fallback".into()));
    let old = [c(26, 6, e, 5), c(26, 6, e, 6), c(26, 6, e, 8), c(26, 6, e, 9), c(21, 1, e, 15)];
    assert!(schedule_end(&SETTLED, &old, &cl(5), &lin(&[5, 6, 8, 9])).is_ok(), "Stage C join {{5, 6, 8, 9, 15}} unchanged");
    // The settled door: wrong shapes refused at Statement before any event.
    let mut st = statement_of(&SETTLED, &head);
    st.shapes[0].log_n = 25;
    let mut rc = Rec::new(chain());
    let e = verify_head_bwd_opening(&mut rc, &st, &SETTLED, &head, &[vec![], vec![]], &two(11), &[], &[]).expect_err("shape");
    assert_eq!((e.site, rc.ev.len()), (Site::Statement, 0));
}
