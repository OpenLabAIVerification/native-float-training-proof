//! Statement version 4: `O_end`, the linear claim, deferred layer openings
//! (spec v1.4.3 11.4-11.7). Sites asserted; kill checks where a site is the
//! only check that stops the forgery.

use super::gf::{self, E, F};
use super::prover::{self, Cheat, ClaimIn, CommitIn, E3m, GCheat, LinTermIn, Order, Pre, ProvedEnd, Wm};
use super::tests::{hex, lb_kat, statement_of, unhex, Rec};
use super::v4::*;
use super::verify::*;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};

const SEED: [u8; 32] = {
    let mut s = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        s[i] = i as u8;
        i += 1;
    }
    s
};

const KAT_END_M0: &str = include_str!("kat/c2p_kat_end_open_m0_v1.txt");
const KAT_LIN: &str = include_str!("kat/c2p_kat_lin_v1.txt");
const KAT_DEFER_M0: &str = include_str!("kat/c2p_kat_defer_n2_m0_v1.txt");

/// c2p/defer block per layer (spec v1.4.3 s11.7 (d) E1, spec line 2963):
/// u32 K, K records of 49 B, ell_max E values, alpha, v.
fn defer_block_len(k: usize, ell_max: usize) -> usize {
    4 + 49 * k + 24 * ell_max + 48
}
/// The spec states 799 B per layer at K = 3 and production ell_max 25.
#[test]
fn defer_block_formula_matches_the_spec_799() {
    assert_eq!(defer_block_len(3, 25), 799);
    assert_eq!(4 + 8 * 799, 6396);
}
/// Model oracle 5 at (21, 1): start = 2^21 - (2^19 << 1) (PADSLOT formula of
/// the lb layout KATs, d0 D16).
const PAD_START_MODEL_21_1: u64 = (1 << 21) - ((super::verify::ZK_PAD_COEFFS_MODEL) << 1);

// Lever-B (2,048 pads per row, model oracle 2^19) RPCS KATs, accepted by
// P-PROOF-138; read at run time with their file sha256 pinned.
fn lb(name: &str, sha: &str) -> &'static str {
    Box::leak(lb_kat(name, sha).into_boxed_str())
}
fn kat_end_m7() -> &'static str {
    lb("c2p_kat_end_open_m7_lb_v1.txt", "75fdc799e3204a15f5f2d463c40e65fb04f952b0320f73f27be4609bd1ab8ed3")
}
fn kat_defer_m7() -> &'static str {
    lb("c2p_kat_defer_n2_m7_lb_v1.txt", "fb0a745824b844dc70366a85fcb049fc6141997bbb7cde0a3a2416b636cf5571")
}

fn chain(tag: u8) -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[tag; 32])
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
        let pad = (1usize << log_n).checked_sub((pad_coeffs_of(mode, oracle) as usize) << log_m).expect("row too short for the zk pads");
        c[pad..].fill(F::ZERO);
    }
    c
}

fn kv(line: &str) -> std::collections::HashMap<&str, &str> {
    line.split_whitespace().filter_map(|w| w.split_once('=')).collect()
}

fn e_of(s: &str) -> E {
    let s = s.trim_matches(|c| c == '(' || c == ')');
    let v: Vec<F> = s.split(',').map(|h| F::from_canonical(u64::from_str_radix(h, 16).unwrap()).unwrap()).collect();
    E([v[0], v[1], v[2]])
}

fn es_of(s: &str) -> Vec<E> {
    let s = s.trim_start_matches('[').trim_end_matches(']');
    if s.is_empty() {
        return Vec::new();
    }
    s.split("),(").map(e_of).collect()
}

fn sha(b: &[u8]) -> String {
    use sha2::Digest;
    hex(&sha2::Sha256::digest(b))
}

// ---- Statement, ids, layout (11.4 (a), (d); 10.7 ids; KAT cross-checks).

/// `PE(1, 4096, 16)` as 11.4 (a); the doors of `O_end`; pad slots and the
/// prefix lengths against the RPCS KAT lines.
#[test]
fn proof_end_statement_and_ids_match_spec() {
    let s0 = Statement::proof_end(MODE_OPEN);
    let s7 = Statement::proof_end(MODE_H1K3E);
    let sh = |v: &Statement| v.shapes.iter().map(|s| (s.log_n, s.log_m, s.oracle)).collect::<Vec<_>>();
    assert_eq!(sh(&s0), vec![(31, 6, 5), (24, 3, 6)]);
    assert_eq!(sh(&s7), vec![(31, 6, 5), (24, 3, 6), (26, 1, 7)]);
    assert_eq!((s0.layer, s0.params, s0.field_id), (0x0001_0000, SETTLED, 0x474C_0307));
    let est = |st: Statement| EndStatement { st, model_root: [0; 32], boundary_root: [0; 32], weights_hidden: false };
    assert!(check_end(&est(s0.clone())).is_ok() && check_end(&est(s7.clone())).is_ok());
    for (m, want) in [(MODE_H1, "mode 3 is not a proof-end mode (0 or 7)"), (MODE_SALTED, "mode 1 is not a proof-end mode (0 or 7)")] {
        let e = check_end(&est(Statement::proof_end(m))).unwrap_err();
        assert_eq!((e.site, e.why.as_str()), (Site::Statement, want));
    }
    let mut bad = s0.clone();
    bad.shapes[1].log_n = 23;
    assert_eq!(check_end(&est(bad)).unwrap_err().site, Site::Statement);
    let mut bad = s0.clone();
    bad.layer = 0;
    assert_eq!(check_end(&est(bad)).unwrap_err().site, Site::Statement);
    // Domains (11.4 (d), 10.7 ids).
    assert_eq!((end_base_domain(5), end_base_domain(6), end_base_domain(7)), (0xC200_0005, 0xC200_0006, 0xC200_0107));
    assert_eq!((end_tail_domain(1), end_tail_domain(4), tail_domain(1)), (0xC201_0101, 0xC201_0104, 0xC201_0001));
    assert_eq!((cell_coords(7, 7), cell_coords(0, 7), cell_coords(7, 5)), (3, 1, 1));
    // Pad slots: the 3 RPCS lb end_layout KATs, PADSLOT lines (model oracle 5
    // holds 2^19 pads per row, boundary oracle 6 holds 2,048).
    let mut n = 0;
    for (file, sha) in [
        ("c2p_kat_end_layout_m7_lb_v1.txt", "a50da82f32f0ed9876d768ab158549539bd9abdbcb2a5127074f932570ee7530"),
        ("c2p_kat_end_layout_pe128x1_m7_lb_v1.txt", "a97d28953c8ba57c8f6e0ab85b38b9b608a76bf92ad39777ef74d497519506e1"),
        ("c2p_kat_end_layout_pe128x16_m7_lb_v1.txt", "aa75871d1a69d251e888ad662f13577fa0e6345d254b66b3450b05d79b1c8de4"),
    ] {
        for l in lb(file, sha).lines().filter(|l| l.starts_with("PADSLOT ")) {
            let m = kv(l);
            let (log_n, log_m): (u32, u32) = (m["log_n"].parse().unwrap(), m["log_m"].parse().unwrap());
            let oracle = if l.starts_with("PADSLOT model ") { ORACLE_MODEL } else { ORACLE_BOUNDARY };
            let pc = pad_coeffs_of(MODE_H1K3E, oracle);
            assert_eq!(pc.to_string(), m["pad_coeffs"], "{file}: {l}");
            let start = (1u64 << log_n) - (pc << log_m);
            assert_eq!(start.to_string(), m["start"], "{file}: {l}");
            assert_eq!((1u64 << log_n).to_string(), m["end"], "{file}: {l}");
            if file.contains("end_layout_m7") {
                assert!(s7.shapes.iter().any(|s| (s.log_n, s.log_m) == (log_n, log_m)), "{l}");
            }
            n += 1;
        }
    }
    assert_eq!(n, 6);
    // Prefix wire lengths: RPCS defer KAT PREFIX lines (toy layers).
    for (text, mode, want, dims, mask_n) in [(KAT_DEFER_M0, MODE_OPEN, 1272usize, [(14u32, 3u32), (12, 2), (13, 3)], 12u32), (kat_defer_m7(), MODE_H1K3E, 1536, [(16, 3), (14, 2), (15, 3)], 14)] {
        let mut st = Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer: 0, mode, shapes: vec![] };
        st.shapes = dims.iter().zip(1u32..).map(|(&(log_n, log_m), oracle)| Shape { log_n, log_m, oracle }).collect();
        if is_hiding(mode) {
            st.shapes.push(Shape { log_n: mask_n, log_m: 1, oracle: ORACLE_MASK });
        }
        assert_eq!(prefix_len(&st), want);
        for l in text.lines().filter(|l| l.starts_with("PREFIX ")) {
            assert_eq!(kv(l)["len"], want.to_string(), "{l}");
        }
    }
    println!("V4 PE statement, ids, {n} PADSLOT lines and PREFIX lengths match");
}

/// RPCS lin and end_open KATs: the linear-claim bytes (terms sorted by
/// bytes, claims sorted by bytes) and the T1 record of `O_end`.
#[test]
fn linear_claim_bytes_and_end_t1_match_rpcs_kats() {
    let mut checked = 0;
    for (name, text) in [("lin", KAT_LIN), ("end_m0", KAT_END_M0), ("end_m7", kat_end_m7())] {
        // Blocks: each "LIN count=" line starts 1 case.
        let mut cases: Vec<Vec<&str>> = Vec::new();
        for l in text.lines() {
            if l.starts_with("LIN ") {
                cases.push(Vec::new());
            }
            if let Some(c) = cases.last_mut() {
                c.push(l);
            }
        }
        for case in cases {
            let mut by_rank: Vec<(usize, usize, E, Vec<LinTerm>, String)> = Vec::new();
            for l in &case {
                let m = kv(l);
                if l.starts_with("LINCLAIM ") {
                    by_rank.push((m["rank"].parse().unwrap(), m["input_index"].parse().unwrap(), e_of(m["value"]), Vec::new(), String::new()));
                } else if l.starts_with("LINBYTES ") {
                    let r: usize = m["rank"].parse().unwrap();
                    by_rank.iter_mut().find(|c| c.0 == r).unwrap().4 = m["hex"].to_string();
                } else if l.starts_with("LINTERM ") {
                    let r: usize = m["rank"].parse().unwrap();
                    let pt = l.split("point=").nth(1).unwrap();
                    let t = LinTerm {
                        oracle: m["oracle"].parse().unwrap(),
                        offset: m["offset"].parse().unwrap(),
                        log_size: m["log_size"].parse().unwrap(),
                        point: es_of(pt),
                        coef: e_of(m["coef"]),
                    };
                    by_rank.iter_mut().find(|c| c.0 == r).unwrap().3.push(t);
                }
            }
            if by_rank.is_empty() {
                continue;
            }
            let mut input: Vec<(usize, LinClaim)> =
                by_rank.iter().map(|c| (c.1, LinClaim { terms: c.3.clone(), value: c.2 })).collect();
            input.sort_by_key(|c| c.0);
            let input: Vec<LinClaim> = input.into_iter().map(|c| c.1).collect();
            let canon = canonical_lin(&input);
            by_rank.sort_by_key(|c| c.0);
            for (c, want) in canon.iter().zip(&by_rank) {
                assert_eq!(hex(&c.bytes()), want.4, "{name}: rank {} bytes", want.0);
                checked += 1;
            }
        }
        // T1 of O_end from the COMMIT lines (Params: settled, final_log 3).
        let p = Params { final_log: 3, ..SETTLED };
        let cs: Vec<Commitment> = text
            .lines()
            .filter(|l| l.starts_with("COMMIT "))
            .map(|l| {
                let m = kv(l);
                Commitment {
                    root: unhex(m["root"]).try_into().unwrap(),
                    log_n: m["log_n"].parse().unwrap(),
                    log_m: m["log_m"].parse().unwrap(),
                    layer: u32::from_str_radix(m["layer_field"].trim_start_matches("0x"), 16).unwrap(),
                    oracle: m["oracle"].parse().unwrap(),
                    mode: m["mode"].parse().unwrap(),
                }
            })
            .collect();
        if let Some(t1) = text.lines().find(|l| l.starts_with("T1 ")) {
            let m = kv(t1);
            let mut rc = Rec::new(chain(0));
            rc.absorb(tags::OPEN, &open_payload_for_test(&p, &cs));
            let got = &rc.ev[0].2;
            assert_eq!((got.len().to_string(), sha(got)), (m["len"].to_string(), m["sha256"].to_string()), "{name} T1");
            let one = |o: u32| vec![Claim { offset: 0, log_size: 0, point: vec![], value: E::ZERO }; usize::from(o != 7)];
            let cl: Vec<Vec<Claim>> = cs.iter().map(|c| one(c.oracle)).collect();
            let _a = kill::off_rule(Rule::Scope);
            assert!(schedule_end(&p, &cs, &cl, &[]).is_ok(), "{name}: KAT commitments pass the O_end input check");
            checked += 1;
        }
    }
    println!("V4 KAT cross-check: {checked} linear-claim byte strings and T1 records equal RPCS's");
    assert!(checked >= 10);
}

fn open_payload_for_test(p: &Params, cs: &[Commitment]) -> Vec<u8> {
    let mut b = Vec::new();
    for v in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&(cs.len() as u32).to_le_bytes());
    for c in cs {
        b.extend_from_slice(&c.root);
        for v in [c.log_n, c.log_m, c.layer, c.oracle] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(c.mode);
    }
    b
}

// ---- O_end at a test shape: model (18, 6), boundary (15, 3) (stretch 1).

const MODEL: (u32, u32) = (21, 1);
const BOUND: (u32, u32) = (15, 3);

fn end_inputs(mode: u8) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>, Vec<Vec<LinTermIn>>) {
    let ins = vec![
        CommitIn { log_n: MODEL.0, log_m: MODEL.1, layer: END_LAYER_FIELD, oracle: 5, mode, cells: cells(0xE5, MODEL.0, MODEL.1, mode, 5) },
        CommitIn { log_n: BOUND.0, log_m: BOUND.1, layer: END_LAYER_FIELD, oracle: 6, mode, cells: cells(0xE6, BOUND.0, BOUND.1, mode, 6) },
    ];
    let cl = vec![vec![ci(0, 16, 1), ci(65536, 14, 2)], vec![ci(0, 11, 3), ci(2048, 10, 4)]];
    let t = |x, offset, log_size, s| LinTermIn { x, slot: ci(offset, log_size, s), coef: pts(s + 100, 1)[0] };
    let lin = vec![vec![t(0, 0, 13, 11), t(1, 0, 10, 12)], vec![t(0, 8192, 13, 13), t(0, 16384, 12, 14), t(1, 1024, 10, 15)]];
    (ins, cl, lin)
}

fn end_est(pr: &ProvedEnd, hidden: bool) -> EndStatement {
    EndStatement { st: statement_of(&SETTLED, &pr.cs), model_root: pr.cs[0].root, boundary_root: pr.cs[1].root, weights_hidden: hidden }
}

fn prove_end(mode: u8, lin: bool, order: Order, cheat: Cheat) -> (ProvedEnd, [u8; 32]) {
    let (ins, cl, l) = end_inputs(mode);
    let l = if lin { l } else { Vec::new() };
    let mut ch = chain(0);
    let pr = prover::prove_end(&mut ch, &SETTLED, &ins, &cl, &l, &SEED, order, cheat);
    (pr, ch.digest())
}

fn run_end(pr: &ProvedEnd, est: &EndStatement) -> (Result<[u8; 32], Refusal>, usize) {
    let mut rc = Rec::new(chain(0));
    // The verifier sorts: hand it the linear claims and terms reversed.
    let lin: Vec<LinClaim> =
        pr.lin.iter().rev().map(|c| LinClaim { terms: c.terms.iter().rev().cloned().collect(), value: c.value }).collect();
    let r = verify_end_test(&mut rc, est, &SETTLED, &pr.cs, &pr.claims, &lin, &pr.proof);
    let n = rc.ev.len();
    (r.map(|_| rc.digest()), n)
}

fn verdict(r: &Result<[u8; 32], Refusal>) -> String {
    match r {
        Ok(_) => "ACCEPT".into(),
        Err(e) => format!("REFUSE {:?} ({})", e.site, e.why),
    }
}

/// Honest `O_end` in modes 0 and 7, with and without linear claims; T2
/// layout: data sections, `u32 n_lin`, linear claims, mask section last.
#[test]
fn end_honest_accepts_and_t2_layout() {
    let _scope = kill::off_rule(Rule::Scope);
    for mode in [MODE_OPEN, MODE_H1K3E] {
        for lin in [true, false] {
            let (pr, dg) = prove_end(mode, lin, Order::Whir, Cheat::None);
            let est = end_est(&pr, false);
            let mut rc = Rec::new(chain(0));
            let r = verify_end_test(&mut rc, &est, &SETTLED, &pr.cs, &pr.claims, &pr.lin, &pr.proof);
            assert_eq!(r, Ok(()), "mode {mode} lin {lin}");
            assert_eq!(rc.digest(), dg, "transcripts end equal");
            assert_eq!(run_end(&pr, &est).0, Ok(dg), "verifier re-sorts reversed linear claims");
            // T2 bytes: sections of 5 and 6, n_lin, the linear claims, then the mask.
            let t2 = &rc.ev.iter().find(|e| e.1 == b"c2p/claims").unwrap().2;
            let mut want = Vec::new();
            for l in &pr.claims[..2] {
                want.extend_from_slice(&(l.len() as u32).to_le_bytes());
                for c in &canonical(&[l.clone()])[0] {
                    want.extend_from_slice(&c.offset.to_le_bytes());
                    want.extend_from_slice(&c.log_size.to_le_bytes());
                    c.point.iter().for_each(|e| want.extend_from_slice(&e.to_bytes()));
                    want.extend_from_slice(&c.value.to_bytes());
                }
            }
            want.extend_from_slice(&(pr.lin.len() as u32).to_le_bytes());
            pr.lin.iter().for_each(|c| want.extend_from_slice(&c.bytes()));
            assert_eq!(&t2[..want.len()], &want[..], "mode {mode} lin {lin}: T2 head");
            let rest = t2.len() - want.len();
            if is_hiding(mode) {
                // KAT end_open_m7_lb COMMIT x=2: ell_max 20 gives mask (21, 1).
                assert_eq!((pr.cs[2].log_n, pr.cs[2].log_m), (21, 1));
                assert_eq!(rest, 4 + 3 * (4 + 8 + 24 * 21 + 24), "mask section: u32 3 ++ 3 claims at log_size 21");
                assert_eq!(&t2[want.len()..want.len() + 4], &3u32.to_le_bytes());
            } else {
                assert_eq!(rest, 0);
            }
            let k = pr.cs.len();
            println!("V4 END mode {mode} lin {} K {k} proof {} B: honest ACCEPT, T2 {} B", pr.lin.len(), pr.proof.len(), t2.len());
        }
    }
    // The proof-level door refuses a test shape before any event.
    let (pr, _) = prove_end(MODE_OPEN, true, Order::Whir, Cheat::None);
    let mut rc = Rec::new(chain(0));
    let r = verify_end(&mut rc, &end_est(&pr, false), &SETTLED, &pr.cs, &pr.claims, &pr.lin, &pr.proof);
    assert_eq!(r.map_err(|e| e.site), Err(Site::Statement));
    assert!(rc.ev.is_empty());
}

/// Refusals by name before any event (11.4 (d), (e); 11.6 (b); T-O6).
#[test]
fn end_refusals_by_name_before_any_event() {
    let _scope = kill::off_rule(Rule::Scope);
    let (p0, _) = prove_end(MODE_OPEN, true, Order::Whir, Cheat::None);
    let (p7, _) = prove_end(MODE_H1K3E, true, Order::Whir, Cheat::None);
    type Edit = Box<dyn Fn(&mut ProvedEnd, &mut EndStatement)>;
    let term = |oracle, offset, log_size: u32| LinTerm { oracle, offset, log_size, point: pts(77, log_size), coef: E::ONE };
    let cases: Vec<(&str, u8, Edit, Site, &str)> = vec![
        ("oracle 2 in O_end", 0, Box::new(|pr, _| pr.cs[1].oracle = 2), Site::Input, "oracle id: not in {5, 6} (7 only in a hiding mode) in the proof-end opening"),
        ("oracle 4 as the O_end mask", 7, Box::new(|pr, _| pr.cs[2].oracle = 4), Site::Input, "oracle id: not in {5, 6} (7 only in a hiding mode) in the proof-end opening"),
        ("layer field 0 in O_end", 0, Box::new(|pr, _| pr.cs.iter_mut().for_each(|c| c.layer = 0)), Site::Input, "layer field of the proof-end opening is not 0x00010000"),
        ("linear claim with 1 term", 0, Box::new(|pr, _| { pr.lin[0].terms.truncate(1); }), Site::Input, "linear claim with fewer than 2 terms"),
        ("linear claim with a repeated term (coef differs)", 0, Box::new(|pr, _| { let mut t = pr.lin[0].terms[0].clone(); t.coef = t.coef + E::ONE; pr.lin[0].terms.push(t); }), Site::Input, "linear claim with a repeated term"),
        ("linear claim term on the mask", 7, Box::new(move |pr, _| pr.lin[0].terms.push(term(7, 0, 3))), Site::Input, "linear claim term on the mask"),
        ("linear claim term on oracle 3", 0, Box::new(move |pr, _| pr.lin[0].terms.push(term(3, 0, 3))), Site::Input, "oracle id: linear claim term outside the opening"),
        ("linear claim term on the model pad slot", 7, Box::new(move |pr, _| pr.lin[0].terms.push(term(5, PAD_START_MODEL_21_1, 3))), Site::Input, "claim on the pad slot"),
        ("linear claim term off its slot", 0, Box::new(move |pr, _| pr.lin[0].terms.push(term(6, 3, 2))), Site::Input, "claim slot"),
        ("weight claim in clear (private weights)", 7, Box::new(|_, est| est.weights_hidden = true), Site::Input, "weight claim in clear"),
        ("model root differs (mode 0)", 0, Box::new(|_, est| est.model_root[0] ^= 1), Site::Statement, "model root differs from the statement"),
        ("model root differs from MR14 (mode 7)", 7, Box::new(|_, est| est.model_root[0] ^= 1), Site::Statement, "root mismatch: model root differs from MR14"),
        ("boundary root differs from BR14", 0, Box::new(|_, est| est.boundary_root[0] ^= 1), Site::Statement, "root mismatch: boundary root differs from BR14"),
        ("boundary with 0 claims and 0 terms", 0, Box::new(|pr, _| { pr.claims[1].clear(); pr.lin.iter_mut().for_each(|c| c.terms.retain(|t| t.oracle != 6)); pr.lin.retain(|c| c.terms.len() >= 2); }), Site::Input, "commitment with 0 claims"),
    ];
    for (name, mode, edit, site, why) in cases {
        let mut pr = if mode == 7 { clone_end(&p7) } else { clone_end(&p0) };
        let mut est = end_est(&pr, false);
        edit(&mut pr, &mut est);
        let (r, n) = run_end(&pr, &est);
        println!("V4 END REFUSAL {name:<52} {} events {n}", verdict(&r));
        let e = r.expect_err(name);
        assert_eq!((e.site, e.why.as_str(), n), (site, why, 0), "{name}");
    }
    // Weights hidden: single claims on the boundary only, model through linear claims: accepted.
    let (ins, mut cl, lin) = end_inputs(MODE_H1K3E);
    cl[0].clear();
    let mut ch = chain(0);
    let pr = prover::prove_end(&mut ch, &SETTLED, &ins, &cl, &lin, &SEED, Order::Whir, Cheat::None);
    assert_eq!(run_end(&pr, &end_est(&pr, true)).0, Ok(ch.digest()), "weights hidden, model claims linear only");
    // Oracle 5 in a layer opening (T-O6): refused at Input before any event.
    let mut rc = Rec::new(chain(0));
    let mut cs = p0.cs.clone();
    cs.iter_mut().for_each(|c| c.layer = 3);
    let r = verify_test(&mut rc, &statement_of(&SETTLED, &cs), &SETTLED, &cs, &p0.claims, &p0.proof);
    let e = r.unwrap_err();
    assert_eq!((e.site, e.why.as_str(), rc.ev.len()), (Site::Input, "oracle id: not in {1, 2, 3} (4 only in a hiding mode)", 0));
}

#[derive(Clone, Copy, Debug)]
enum Kill {
    S(Site),
    R(Rule),
}
use Kill::{R, S};

impl Kill {
    fn off(self) -> kill::Off {
        match self {
            S(s) => kill::off(s),
            R(r) => kill::off_rule(r),
        }
    }
}

fn clone_end(p: &ProvedEnd) -> ProvedEnd {
    ProvedEnd { cs: p.cs.clone(), claims: p.claims.clone(), lin: p.lin.clone(), proof: p.proof.clone() }
}

/// Forgeries on `O_end` at their sites, both modes; kill checks for the 2
/// sites a linear claim reaches (V2, V3) and for the per-site table.
#[test]
fn end_forgeries_and_kills() {
    let _scope = kill::off_rule(Rule::Scope);
    for mode in [MODE_OPEN, MODE_H1K3E] {
        let cases: Vec<(&str, Order, Cheat, Site, bool)> = vec![
            ("false linear claim #1, honest rounds", Order::Whir, Cheat::FalseLin { idx: 1, loose: true, honest_rows: true }, Site::ScReduce, true),
            ("false linear claim #0, fitted rounds, honest rows", Order::Whir, Cheat::FalseLin { idx: 0, loose: false, honest_rows: true }, Site::RowVals, true),
            ("false linear claim #0, fitted rounds and rows", Order::Whir, Cheat::FalseLin { idx: 0, loose: false, honest_rows: false }, Site::ScTail, false),
            ("false single X0#0, honest rounds", Order::Whir, Cheat::LooseRounds { x: 0, idx: 0 }, Site::ScReduce, true),
            ("F-C2P-1 X1#1 listed order", Order::Listed, Cheat::FalseClaim { x: 1, idx: 1, adaptive: false }, Site::BaseOpen, false),
            ("F-C2P-1 X0#1 WHIR, adaptive", Order::Whir, Cheat::FalseClaim { x: 0, idx: 1, adaptive: true }, Site::FinalCheck, true),
            ("X1 root of its cells, all else from other cells", Order::Whir, Cheat::OtherData { x: 1, idx: 0 }, Site::BaseOpen, true),
            ("false single X1#0, g1 opened as h + delta after q0", Order::Whir, Cheat::LateG1 { x: 1, idx: 0 }, Site::TailOpen, true),
            ("false single X0#1, tail fitted, final msg fitted", Order::Whir, Cheat::FitFinal { x: 0, idx: 1 }, Site::FinalQuery, true),
            ("false single X1#1, tail fitted, honest final", Order::Whir, Cheat::ShiftTail { x: 1, idx: 1 }, Site::FinalSc, true),
        ];
        let mut fails = Vec::new();
        for (name, order, cheat, site, kill_it) in cases {
            let (pr, dg) = prove_end(mode, true, order, cheat);
            let est = end_est(&pr, false);
            let (shipped, _) = run_end(&pr, &est);
            let off = kill_it.then(|| {
                let _g = kill::off(site);
                run_end(&pr, &est).0
            });
            println!(
                "V4 END FORGERY mode {mode} {name:<52} shipped {}; {}",
                verdict(&shipped),
                off.as_ref().map_or("no kill".into(), |o| format!("{site:?} off: {}", verdict(o)))
            );
            if shipped.as_ref().map_err(|e| e.site) != Err(site) || off.is_some_and(|o| o != Ok(dg)) {
                fails.push(format!("mode {mode} {name}"));
            }
        }
        assert!(fails.is_empty(), "{fails:?}");
    }
}

/// The `O_end` domains differ from the layer domains (11.4 (d)), and an
/// honest mode-7 `O_end` opens its tails under `0xC2010100 OR i`.
#[test]
fn end_domains_differ_from_layer_domains() {
    let _scope = kill::off_rule(Rule::Scope);
    let body = vec![0u8; 48];
    let d = |dom| super::merkle::leaf_digest(dom, Some(&[0u8; 32]), &body);
    assert_ne!(d(end_base_domain(7)), d(base_domain(4)));
    assert_ne!(d(end_tail_domain(1)), d(tail_domain(1)));
    let (pr, _) = prove_end(MODE_H1K3E, true, Order::Whir, Cheat::None);
    let mut lay = Layout::default();
    let mut ch = chain(0);
    verify_end_rec(&mut ch, &end_est(&pr, false), &SETTLED, &pr.cs, &pr.claims, &pr.lin, &pr.proof, Some(&mut lay)).unwrap();
    assert!(!lay.tail.is_empty());
}

// ---- Deferred layer openings (11.7 (d)): toy layers (18, 6), (15, 3), (15, 3).

fn layer_inputs(l: u32, mode: u8) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    let dims = [(18u32, 6u32), (15, 3), (15, 3)];
    let ins = dims
        .iter()
        .enumerate()
        .map(|(x, &(n, m))| CommitIn { log_n: n, log_m: m, layer: l, oracle: x as u32 + 1, mode, cells: cells(0x6000 + 16 * l as u64 + x as u64, n, m, mode, x as u32 + 1) })
        .collect();
    let s = 0x7000 + 16 * l as u64;
    let cl = vec![
        vec![ci(0, 16, s), ci(65536, 14, s + 1), ci(16, 4, s + 2)],
        vec![ci(0, 11, s + 3), ci(2048, 10, s + 4)],
        vec![ci(0, 13, s + 5), ci(8192, 11, s + 6)],
    ];
    (ins, cl)
}

/// 1 group of `n_g` layers `0 .. n_g` (`L = n_g`, `l_b = 0`): per layer its
/// prefix on its own chain (descending `l`, P4 order), then the group end on
/// the chain of layer 0.
struct Group {
    pres: Vec<Pre>,
    end: Vec<u8>,
    digest: [u8; 32],
}

fn prove_group(n_g: u32, mode: u8, false_layer: Option<usize>, g: GCheat, order: Order, tail: Cheat) -> Group {
    let mut pres: Vec<Option<Pre>> = (0..n_g).map(|_| None).collect();
    let mut ch0 = None;
    for l in (0..n_g).rev() {
        let (ins, cl) = layer_inputs(l, mode);
        let cheat = if false_layer == Some(l as usize) { Cheat::FalseClaim { x: 0, idx: 0, adaptive: false } } else { Cheat::None };
        let mut ch = chain(l as u8);
        let pre = prover::prove_prefix(&mut ch, &SETTLED, &ins, &cl, &[], &SEED, &cheat);
        if l == 0 {
            ch0 = Some(ch);
        }
        pres[l as usize] = Some(pre);
    }
    let mut ch0 = ch0.unwrap();
    let pres: Vec<Pre> = pres.into_iter().map(|p| p.unwrap()).collect();
    let end = prover::prove_group_end(&mut ch0, &SETTLED, &pres, &SEED, order, tail, g);
    Group { pres, end, digest: ch0.digest() }
}

/// Verify the prefixes (descending `l`), then the group end on layer 0's
/// chain. `v`: a T-D2 mutant's `v_l` from the proof.
fn verify_group(gr: &Group, mode: u8, v: Option<&[E]>) -> Result<[u8; 32], Refusal> {
    let n_g = gr.pres.len() as u32;
    let mut recs: Vec<Option<DeferRecord>> = (0..n_g).map(|_| None).collect();
    let mut ch0 = None;
    for l in (0..n_g).rev() {
        let pre = &gr.pres[l as usize];
        let mut ch = chain(l as u8);
        recs[l as usize] = Some(verify_prefix_test(&mut ch, &statement_of(&SETTLED, &pre.cs), &SETTLED, &pre.cs, &pre.caller, &pre.wire)?);
        if l == 0 {
            ch0 = Some(ch);
        }
    }
    let mut ch0 = ch0.unwrap();
    let recs: Vec<DeferRecord> = recs.into_iter().map(|r| r.unwrap()).collect();
    let sch = C2pSchedule { layers: n_g, n_g, mode };
    verify_group_end_with(&mut ch0, &sch, 0, &recs, &gr.end, None, v)?;
    Ok(ch0.digest())
}

/// Honest groups accept (n_g 2 and 4, modes 0 and 7); the record's T1 bytes
/// equal what its prefix absorbed (hook H1); `n_g = 1` is the 10.7 opening.
#[test]
fn group_end_honest_accepts() {
    let _scope = kill::off_rule(Rule::Scope);
    for (n_g, mode) in [(2u32, MODE_OPEN), (4, MODE_OPEN), (2, MODE_H1K3E)] {
        let gr = prove_group(n_g, mode, None, GCheat::default(), Order::Whir, Cheat::None);
        let r = verify_group(&gr, mode, None);
        assert_eq!(r, Ok(gr.digest), "n_g {n_g} mode {mode}");
        println!("V4 GROUP n_g {n_g} mode {mode}: prefixes {} B each, group end {} B: honest ACCEPT", gr.pres[0].wire.len(), gr.end.len());
    }
    // H1: open_record() = the c2p/open payload after its 24 B of Params.
    let gr = prove_group(2, MODE_OPEN, None, GCheat::default(), Order::Whir, Cheat::None);
    let pre = &gr.pres[1];
    let mut rc = Rec::new(chain(1));
    let rec = verify_prefix_test(&mut rc, &statement_of(&SETTLED, &pre.cs), &SETTLED, &pre.cs, &pre.caller, &pre.wire).unwrap();
    let open = &rc.ev.iter().find(|e| e.1 == b"c2p/open").unwrap().2;
    assert_eq!(&open[24..], &rec.open_record()[..]);
    assert_eq!(rc.ev.last().unwrap().1, b"c2p/alpha", "the prefix ends at T6");
    let ell = layer_inputs(0, MODE_OPEN).0.iter().map(|c| c.log_n - c.log_m).max().unwrap();
    assert_eq!(ell, 12);
    assert_eq!(rec.defer_block().len(), defer_block_len(3, ell as usize));
    assert_eq!(defer_payload(2, &[rec.clone(), rec.clone()]).len(), 4 + 2 * rec.defer_block().len());
    // n_g = 1: verify_layer_v4 is the 10.7 opening (test door: verify_test).
    let (ins, cl) = layer_inputs(5, MODE_OPEN);
    let mut ch = chain(5);
    let pr = prover::prove(&mut ch, &SETTLED, &ins, &cl, &SEED, Order::Whir, Cheat::None);
    let mut cv = chain(5);
    verify_test(&mut cv, &statement_of(&SETTLED, &pr.cs), &SETTLED, &pr.cs, &pr.claims, &pr.proof).unwrap();
    assert_eq!(cv.digest(), ch.digest());
    let mut rc = Rec::new(chain(5));
    let r = verify_layer_v4(&mut rc, &statement_of(&SETTLED, &pr.cs), &SETTLED, &pr.cs, &pr.claims, &pr.proof);
    assert_eq!((r.map_err(|e| e.site), rc.ev.len()), (Err(Site::Statement), 0), "test shape at the version-4 door");
}

/// Group-end forgeries (F-ML11..13, T-D1, T-D2, T-D4, F-ML6a) at their
/// sites; every case has a kill that reaches ACCEPT with its site(s) off.
#[test]
fn group_end_forgeries_sites_and_kills() {
    let _scope = kill::off_rule(Rule::Scope);
    let g = |e3, w| GCheat { e3, w, ..GCheat::default() };
    let adaptive_tail = Cheat::FalseClaim { x: 0, idx: 0, adaptive: true };
    let mut fails = Vec::new();
    for mode in [MODE_OPEN, MODE_H1K3E] {
        type Case = (&'static str, Option<usize>, GCheat, Order, Cheat, Option<Site>, Vec<Kill>);
        let cases: Vec<Case> = vec![
            // (name, false layer, group cheat, order, tail cheat, shipped site, kill toggles)
            ("false prefix of layer 1, honest E3", Some(1), g(E3m::Honest, Wm::Honest), Order::Whir, Cheat::None, Some(Site::DeferReduce), vec![S(Site::DeferReduce)]),
            ("false prefix of layer 1, adaptive E3, true w", Some(1), g(E3m::Adaptive, Wm::Honest), Order::Whir, Cheat::None, Some(Site::DeferFinal), vec![S(Site::DeferFinal)]),
            ("F-ML11 w_1 + 1", None, g(E3m::Honest, Wm::Plus1(1)), Order::Whir, Cheat::None, Some(Site::DeferFinal), vec![S(Site::DeferFinal), S(Site::ScTail)]),
            ("F-ML11 w_0, w_1 moved, honest tail", None, g(E3m::Honest, Wm::Move(0, 1)), Order::Whir, Cheat::None, Some(Site::ScTail), vec![S(Site::ScTail)]),
            ("F-ML11 w_0, w_1 moved, adaptive tail", None, g(E3m::Honest, Wm::Move(0, 1)), Order::Whir, adaptive_tail.clone(), Some(Site::FinalCheck), vec![S(Site::FinalCheck)]),
            ("F-ML12 s1 + 1 in round 0", None, g(E3m::S1Plus1, Wm::Honest), Order::Whir, Cheat::None, Some(Site::DeferReduce), vec![S(Site::DeferReduce)]),
            ("F-ML12 s2 + 1 in round 0, s0 + s1 kept", None, g(E3m::S2Plus1, Wm::Honest), Order::Whir, Cheat::None, Some(Site::DeferReduce), vec![S(Site::DeferReduce)]),
            ("F-ML13 H folded in descending l", None, GCheat { delta_desc: true, ..GCheat::default() }, Order::Whir, Cheat::None, Some(Site::ScTail), vec![S(Site::ScTail)]),
            ("F-ML13 w listed in descending l", None, g(E3m::Honest, Wm::Desc), Order::Whir, Cheat::None, Some(Site::DeferFinal), vec![S(Site::DeferFinal), S(Site::ScTail)]),
            ("T-D1 false layer 1, adaptive E3, w fitted, honest tail", Some(1), g(E3m::Adaptive, Wm::Fit), Order::Whir, Cheat::None, Some(Site::ScTail), vec![S(Site::ScTail)]),
            ("T-D4 F-C2P-1 at a group end, listed order", Some(1), g(E3m::Adaptive, Wm::Fit), Order::Listed, Cheat::FalseClaim { x: 0, idx: 0, adaptive: false }, Some(Site::BaseOpen), vec![R(Rule::RootBeforeQueries)]),
            ("T-D4 F-C2P-1 at a group end, WHIR adaptive", Some(1), g(E3m::Adaptive, Wm::Fit), Order::Whir, adaptive_tail.clone(), Some(Site::FinalCheck), vec![S(Site::FinalCheck)]),
            ("F-ML6a layer 1 opens bytes not under its root", None, GCheat { bad_open: Some(1), ..GCheat::default() }, Order::Whir, Cheat::None, Some(Site::BaseOpen), vec![S(Site::BaseOpen), S(Site::ScTail)]),
            ("honest control", None, GCheat::default(), Order::Whir, Cheat::None, None, vec![]),
        ];
        for (name, fl, gc, order, tail, want, kill) in cases {
            let gr = prove_group(2, mode, fl, gc, order, tail);
            let shipped = verify_group(&gr, mode, None);
            let off = (!kill.is_empty()).then(|| {
                let mut gs: Vec<kill::Off> = kill.iter().map(|k| k.off()).collect();
                let r = verify_group(&gr, mode, None);
                while let Some(g) = gs.pop() {
                    drop(g);
                }
                r
            });
            println!(
                "V4 GROUP FORGERY mode {mode} {name:<56} shipped {}; {}",
                verdict(&shipped),
                off.as_ref().map_or("no kill".into(), |o| format!("{kill:?} off: {}", verdict(o)))
            );
            let ok_site = match want {
                Some(s) => shipped.as_ref().map_err(|e| e.site) == Err(s),
                None => shipped == Ok(gr.digest),
            };
            if !ok_site || (name != "honest control") == off.as_ref().is_none() || off.is_some_and(|o| o != Ok(gr.digest)) {
                fails.push(format!("mode {mode} {name}"));
            }
            if name.starts_with("F-ML12 s2") {
                let why = shipped.as_ref().err().map(|e| e.why.clone()).unwrap_or_default();
                if why != "round 1" {
                    fails.push(format!("mode {mode} {name}: {why}"));
                }
            }
        }
        // T-D1 kill: the delta-first mutant order accepts the solving prover.
        let gr = prove_group(2, mode, Some(1), GCheat { e3: E3m::Adaptive, w: Wm::Solve, delta_first: true, ..GCheat::default() }, Order::Whir, Cheat::None);
        let shipped = verify_group(&gr, mode, None);
        let mutant = {
            let _k = kill::off_rule(Rule::DeltaAfterDvals);
            verify_group(&gr, mode, None)
        };
        println!("V4 GROUP T-D1 mode {mode} solving prover (delta first): shipped {}; delta-first mutant {}", verdict(&shipped), verdict(&mutant));
        if shipped.is_ok() || mutant != Ok(gr.digest) {
            fails.push(format!("mode {mode} T-D1"));
        }
        // T-D2: v_l from the proof (mutant) accepts a false prefix; shipped DeferReduce.
        let gr = prove_group(2, mode, Some(1), GCheat::default(), Order::Whir, Cheat::None);
        let v_true: Vec<E> = gr.pres.iter().map(|p| gf::mle(&p.h, &p.r).unwrap()).collect();
        let shipped = verify_group(&gr, mode, None);
        let mutant = verify_group(&gr, mode, Some(&v_true));
        println!("V4 GROUP T-D2 mode {mode} v_l from the proof: shipped {}; mutant {}", verdict(&shipped), verdict(&mutant));
        if shipped.as_ref().map_err(|e| (e.site, e.why.as_str())) != Err((Site::DeferReduce, "round 0")) || mutant != Ok(gr.digest) {
            fails.push(format!("mode {mode} T-D2"));
        }
        // F-ML13 kill: beta and delta both descending; the descending mutant accepts.
        let gr = prove_group(2, mode, None, GCheat { beta_desc: true, delta_desc: true, ..GCheat::default() }, Order::Whir, Cheat::None);
        let shipped = verify_group(&gr, mode, None);
        let mutant = {
            let _k = kill::off_rule(Rule::Ascending);
            verify_group(&gr, mode, None)
        };
        println!("V4 GROUP F-ML13 mode {mode} all descending: shipped {}; descending mutant {}", verdict(&shipped), verdict(&mutant));
        if shipped.as_ref().map_err(|e| e.site) != Err(Site::DeferReduce) || mutant != Ok(gr.digest) {
            fails.push(format!("mode {mode} F-ML13 kill"));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// Schedule and record refusals before any event (11.1, 11.7 (c), (d)).
#[test]
fn group_end_refusals_before_any_event() {
    let gr = prove_group(2, MODE_OPEN, None, GCheat::default(), Order::Whir, Cheat::None);
    let recs: Vec<DeferRecord> = gr
        .pres
        .iter()
        .map(|p| DeferRecord::for_test(p.cs[0].layer, SETTLED, p.cs.clone(), p.r.clone(), p.alpha, p.v))
        .collect();
    let sch = |layers, n_g, mode| C2pSchedule { layers, n_g, mode };
    let rev: Vec<DeferRecord> = recs.iter().rev().cloned().collect();
    let cases: Vec<(&str, C2pSchedule, u32, Vec<DeferRecord>, &str)> = vec![
        ("n_g 1: no group end", sch(2, 1, 0), 0, recs.clone(), "C2' schedule differs from the statement: no group end at n_g = 1"),
        ("n_g 0", sch(2, 0, 0), 0, recs.clone(), "C2' schedule differs from the statement: n_g = 0 with L = 2"),
        ("n_g 3 with L 4", sch(4, 3, 0), 0, recs.clone(), "C2' schedule differs from the statement: n_g = 3 with L = 4"),
        ("n_g 2 in mode 3", sch(2, 2, MODE_H1), 0, recs.clone(), "C2' schedule not allowed in a hiding mode: n_g = 2 in mode 3"),
        ("n_g 2 in mode 1", sch(2, 2, MODE_SALTED), 0, recs.clone(), "C2' schedule not allowed in a hiding mode: n_g = 2 in mode 1"),
        ("L 257", sch(257, 1, 0), 0, recs.clone(), "layer index above 255 in the C2' main frame: L = 257"),
        ("l_b 1 is not a group start", sch(4, 2, 0), 1, recs.clone(), "C2' schedule differs from the statement: layer 1 does not end a group"),
        ("records in descending l", sch(2, 2, 0), 0, rev, "C2' schedule differs from the statement: the records are not the group of layer 0 in ascending l"),
        ("a layer left out", sch(2, 2, 0), 0, recs[..1].to_vec(), "C2' schedule differs from the statement: the records are not the group of layer 0 in ascending l"),
        ("mode of the statement differs", sch(2, 2, 7), 0, recs.clone(), "C2' schedule differs from the statement: a record's mode is not the statement's"),
    ];
    for (name, s, l_b, rs, want) in cases {
        let mut rc = Rec::new(chain(0));
        let r = verify_group_end(&mut rc, &s, l_b, &rs, &gr.end);
        let e = r.expect_err(name);
        println!("V4 GROUP REFUSAL {name:<36} {:?} ({}) events {}", e.site, e.why, rc.ev.len());
        assert_eq!((e.site, e.why.as_str(), rc.ev.len()), (Site::Statement, want, 0), "{name}");
    }
    // F-ML6b: the group-end wire in the section of a layer that is not l_b.
    let pre = &gr.pres[1];
    let mut wire = pre.wire.clone();
    wire.extend_from_slice(&gr.end);
    let mut rc = Rec::new(chain(1));
    let r = verify_prefix_test(&mut rc, &statement_of(&SETTLED, &pre.cs), &SETTLED, &pre.cs, &pre.caller, &wire);
    let e = r.unwrap_err();
    assert_eq!((e.site, rc.ev.len()), (Site::Shape, 0), "{}", e.why);
    // Store record with a substituted root (F-ML14, DF-8): the shipped path
    // takes records from verify_prefix; a record from elsewhere moves E1.
    let mut bad = recs.clone();
    let mut cs = bad[1].commitments().to_vec();
    cs[0].root[0] ^= 1;
    bad[1] = DeferRecord::for_test(1, SETTLED, cs, recs[1].r().to_vec(), recs[1].alpha(), recs[1].v());
    let mut c0 = chain(0);
    let pre0 = &gr.pres[0];
    verify_prefix_test(&mut c0, &statement_of(&SETTLED, &pre0.cs), &SETTLED, &pre0.cs, &pre0.caller, &pre0.wire).unwrap();
    let r = verify_group_end(&mut c0, &sch(2, 2, 0), 0, &bad, &gr.end);
    println!("V4 GROUP F-ML14 record with a substituted root of layer 1: {}", verdict(&r.map(|_| [0; 32])));
    assert!(verify_group_end(&mut chain(0), &sch(2, 2, 0), 0, &bad, &gr.end).is_err());
}

// ---- Y-S7-1: modes 1 and 3 refused by name at version-4 layer openings.

/// Version 4 admits modes 0 and 7 at a layer opening; modes 1 and 3 are
/// refused by name at the statement door, at a prefix and at `n_g = 1`,
/// before any event (v1.4.4 11.1, lead ruling 9 Nov).
#[test]
fn v4_refuses_modes_1_and_3_by_name() {
    for (mode, want) in [(MODE_H1, "mode 3 at statement version 4"), (MODE_SALTED, "mode 1 at statement version 4")] {
        for option_a in [false, true] {
            let st = Statement::settled_mode(5, mode, option_a);
            let e = check_layer_v4(&st).unwrap_err();
            assert_eq!((e.site, e.why.as_str()), (Site::Statement, want), "door, mode {mode}");
            let (ins, cl) = layer_inputs(5, mode);
            let mut ch = chain(5);
            let pr = prover::prove(&mut ch, &SETTLED, &ins, &cl, &SEED, Order::Whir, Cheat::None);
            let mut rc = Rec::new(chain(5));
            let r = verify_layer_v4(&mut rc, &st, &SETTLED, &pr.cs, &pr.claims, &pr.proof);
            assert_eq!((r.map_err(|e| (e.site, e.why)), rc.ev.len()), (Err((Site::Statement, want.to_string())), 0), "n_g = 1, mode {mode}");
            let mut rc = Rec::new(chain(5));
            let r = verify_prefix(&mut rc, &st, &SETTLED, &pr.cs, &pr.claims, &pr.proof);
            assert_eq!((r.map_err(|e| (e.site, e.why)), rc.ev.len()), (Err((Site::Statement, want.to_string())), 0), "prefix, mode {mode}");
        }
    }
    for mode in [MODE_OPEN, MODE_H1K3E] {
        for option_a in [false, true] {
            assert!(check_layer_v4(&Statement::settled_mode(5, mode, option_a)).is_ok(), "mode {mode} passes the door");
        }
    }
    // A mode-3 T1 byte under a mode-7 (or mode-0) statement: refused before any event.
    let (ins, cl) = layer_inputs(5, MODE_H1K3E);
    let mut ch = chain(5);
    let pr = prover::prove(&mut ch, &SETTLED, &ins, &cl, &SEED, Order::Whir, Cheat::None);
    let mut cs = pr.cs.clone();
    cs.iter_mut().for_each(|c| c.mode = MODE_H1);
    let mut rc = Rec::new(chain(5));
    let r = verify_prefix_test(&mut rc, &statement_of(&SETTLED, &pr.cs), &SETTLED, &cs, &pr.claims, &pr.proof);
    let e = r.unwrap_err();
    println!("V4 mode 3 T1 byte under a mode-7 statement: refused {:?} ({}), {} events", e.site, e.why, rc.ev.len());
    assert_eq!(rc.ev.len(), 0);
}

/// RPCS end_open KATs: the cells of oracles 5 and 6 come from splitmix64
/// states `0xE4D01000 + x` (recovered by inverting splitmix64 on the
/// `first4` line, checked by `cells_sha256`); rebuilt here, every root of
/// the KAT (oracles 5, 6 and the mode-7 mask 7, labels `0x00010000`, base
/// domains `0xC2000005`, `0xC2000006`, `0xC2000107`) equals the commit of
/// this test prover, and an `O_end` at the KAT shapes verifies.
#[test]
fn end_commit_roots_match_rpcs_kats() {
    let p = Params { final_log: 3, ..SETTLED };
    for (text, mode) in [(KAT_END_M0, MODE_OPEN), (kat_end_m7(), MODE_H1K3E)] {
        let lines: Vec<std::collections::HashMap<&str, &str>> = text.lines().filter(|l| l.starts_with("COMMIT ")).map(kv).collect();
        let data: Vec<&std::collections::HashMap<&str, &str>> = lines.iter().filter(|m| m["oracle"] != "7").collect();
        let ins: Vec<CommitIn> = data
            .iter()
            .enumerate()
            .map(|(x, m)| {
                let (log_n, log_m) = (m["log_n"].parse().unwrap(), m["log_m"].parse().unwrap());
                CommitIn { log_n, log_m, layer: END_LAYER_FIELD, oracle: m["oracle"].parse().unwrap(), mode, cells: cells(0xE4D0_1000 + x as u64, log_n, log_m, mode, m["oracle"].parse().unwrap()) }
            })
            .collect();
        let cl: Vec<Vec<ClaimIn>> = ins.iter().map(|c| vec![ci(0, c.log_n - c.log_m - 1, 0x99 + c.oracle as u64)]).collect();
        // Committed cells (pads filled in mode 7) against cells_sha256.
        let (filled, _) = if is_hiding(mode) { prover::hiding_inputs_id(&ins, &cl, &SEED, 1, ORACLE_END_MASK) } else { (ins.clone(), cl.clone()) };
        for (c, m) in filled.iter().zip(&lines) {
            let b: Vec<u8> = c.cells.iter().flat_map(|f| f.to_u64().to_le_bytes()).collect();
            assert_eq!(sha(&b), m["cells_sha256"], "mode {mode} oracle {}: cells", c.oracle);
        }
        let mut ch = chain(0);
        let pr = prover::prove_end(&mut ch, &p, &ins, &cl, &[], &SEED, Order::Whir, Cheat::None);
        assert_eq!(pr.cs.len(), lines.len());
        for (c, m) in pr.cs.iter().zip(&lines) {
            assert_eq!((c.oracle.to_string(), hex(&c.root)), (m["oracle"].to_string(), m["root"].to_string()), "mode {mode} root");
        }
        let mut est = end_est(&pr, false);
        est.st.params = p;
        let mut cv = chain(0);
        let _scope = kill::off_rule(Rule::Scope);
        verify_end_rec(&mut cv, &est, &p, &pr.cs, &pr.claims, &pr.lin, &pr.proof, None).unwrap();
        assert_eq!(cv.digest(), ch.digest());
        println!("V4 KAT end_open mode {mode}: {} roots equal RPCS's; O_end at the KAT shapes ACCEPT", pr.cs.len());
    }
}

/// RED-1 kill (T-D4, F-C2P-1): with the round-0 queries drawn before the
/// root of `g_1` (the v1.3 order, a test rule), the listed-order forger is
/// ACCEPTED at a group end and at `O_end`; the shipped order refuses it.
#[test]
fn red1_order_kill_at_group_end_and_o_end() {
    let _scope = kill::off_rule(Rule::Scope);
    let fc = Cheat::FalseClaim { x: 0, idx: 0, adaptive: false };
    for mode in [MODE_OPEN, MODE_H1K3E] {
        let gc = GCheat { e3: E3m::Adaptive, w: Wm::Fit, ..GCheat::default() };
        let gr = prove_group(2, mode, Some(1), gc, Order::Listed, fc.clone());
        let shipped = verify_group(&gr, mode, None);
        let mutant = {
            let _k = kill::off_rule(Rule::RootBeforeQueries);
            verify_group(&gr, mode, None)
        };
        println!("V4 RED-1 group end mode {mode}: shipped {}; v1.3-order mutant {}", verdict(&shipped), verdict(&mutant));
        assert_eq!(shipped.map_err(|e| e.site), Err(Site::BaseOpen));
        assert_eq!(mutant, Ok(gr.digest));
        let (pr, dg) = prove_end(mode, true, Order::Listed, fc.clone());
        let est = end_est(&pr, false);
        let shipped = run_end(&pr, &est).0;
        let mutant = {
            let _k = kill::off_rule(Rule::RootBeforeQueries);
            run_end(&pr, &est).0
        };
        println!("V4 RED-1 O_end mode {mode}: shipped {}; v1.3-order mutant {}", verdict(&shipped), verdict(&mutant));
        assert_eq!(shipped.map_err(|e| e.site), Err(Site::BaseOpen));
        assert_eq!(mutant, Ok(dg));
    }
}

/// T2 length of the RPCS end_open KATs from their SINGLE, LINCLAIM and
/// COMMIT lines: data sections, `u32 n_lin`, the linear claims, then (mode
/// 7) the mask section `u32 3 ++` 3 claims on all mask variables.
#[test]
fn end_t2_length_matches_rpcs_kats() {
    for (text, mode) in [(KAT_END_M0, MODE_OPEN), (kat_end_m7(), MODE_H1K3E)] {
        let commits: Vec<_> = text.lines().filter(|l| l.starts_with("COMMIT ")).map(kv).collect();
        let claim_len = |log_size: usize| 8 + 4 + 24 * log_size + 24;
        let mut want = 0usize;
        for (x, c) in commits.iter().enumerate().filter(|(_, c)| c["oracle"] != "7") {
            want += 4;
            for l in text.lines().filter(|l| l.starts_with("SINGLE ")).map(kv).filter(|m| m["x"] == x.to_string()) {
                want += claim_len(l["log_size"].parse().unwrap());
            }
            let _ = c;
        }
        want += 4;
        for l in text.lines().filter(|l| l.starts_with("LINCLAIM ")).map(kv) {
            want += l["bytes_len"].parse::<usize>().unwrap();
        }
        if is_hiding(mode) {
            let mask = commits.iter().find(|c| c["oracle"] == "7").unwrap();
            want += 4 + 3 * claim_len(mask["log_n"].parse().unwrap());
        }
        let t2 = text.lines().find(|l| l.starts_with("T2 ")).map(kv).unwrap();
        assert_eq!(want.to_string(), t2["len"], "mode {mode}");
        println!("V4 KAT end_open mode {mode}: T2 length {want} B from the layout rule equals the KAT");
    }
}

/// O-D5 names (T-O4, T-O5 at the C2' level): a 2nd T1 of the model
/// commitment and a claim on oracle 5 or 6 after `O_end` are refused by
/// name; a layer prefix and its group end are 1 opening (1 `open`).
#[test]
fn open_ledger_names() {
    let _scope = kill::off_rule(Rule::Scope);
    let (pr, _) = prove_end(MODE_OPEN, true, Order::Whir, Cheat::None);
    let gr = prove_group(2, MODE_OPEN, None, GCheat::default(), Order::Whir, Cheat::None);
    let mut led = OpenLedger::default();
    for p in gr.pres.iter().rev() {
        led.open(&p.cs).unwrap();
    }
    assert!(led.claim(ORACLE_MODEL).is_ok());
    led.open(&pr.cs).unwrap();
    let e = led.open(&pr.cs[..1]).unwrap_err();
    assert_eq!((e.site, e.why.as_str()), (Site::Input, "2nd opening of a commitment"));
    let e = led.open(&gr.pres[1].cs).unwrap_err();
    assert_eq!(e.why, "2nd opening of a commitment", "layer 1 in a 2nd T1");
    for o in [ORACLE_MODEL, ORACLE_BOUNDARY] {
        let e = led.claim(o).unwrap_err();
        assert_eq!((e.site, e.why.as_str()), (Site::Input, "claim after the proof-end opening"));
    }
    assert!(led.claim(1).is_ok());
    let r = EndStatement::private([0; 32], [0; 32]);
    assert!(r.weights_hidden && r.st.mode == MODE_H1K3E && check_end(&r).is_ok());
    println!("V4 LEDGER: 2nd opening of a commitment, claim after the proof-end opening: refused by name");
}

// ---- B-Y3: honest ACCEPT and 1 flipped byte per frame from the RPCS KAT
// sidecar bytes. Input: the .txt (roots, claims, points, digest) and the
// .bin wire; the cells and the prover are never used. Run with
// `-- --ignored` (the files are not in the tree; RPCS_KAT_DIR overrides).

fn kat_text_bin(name: &str) -> (String, Vec<u8>) {
    let dir = std::env::var("RPCS_KAT_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../../experiments/wp/S2/RPCS/kat").into());
    let txt = std::fs::read_to_string(format!("{dir}/{name}.txt")).unwrap_or_else(|e| panic!("{dir}/{name}.txt: {e}"));
    let bin = std::fs::read(format!("{dir}/{name}.bin")).unwrap_or_else(|e| panic!("{dir}/{name}.bin: {e}"));
    let want = txt.lines().find(|l| l.starts_with("BINFILE ")).and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("sha256="))).unwrap();
    assert_eq!(sha(&bin), want, "{name}: sidecar sha256 against its BINFILE line");
    println!("V4 KAT bytes {name}: .bin {} B sha256 {}", bin.len(), want);
    (txt, bin)
}

fn kat_chain3(tag: u8) -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-test", 1, FIELD_GF3, &[tag; 32])
}

fn hex32(s: &str) -> [u8; 32] {
    unhex(s).try_into().unwrap()
}

fn num(s: &str) -> u32 {
    s.strip_prefix("0x").map_or_else(|| s.parse().unwrap(), |h| u32::from_str_radix(h, 16).unwrap())
}

fn claim_of(m: &std::collections::HashMap<&str, &str>) -> Claim {
    Claim { offset: m["offset"].parse().unwrap(), log_size: m["log_size"].parse().unwrap(), point: es_of(m["point"]), value: e_of(m["value"]) }
}

fn flip(w: &[u8], at: usize) -> Vec<u8> {
    let mut b = w.to_vec();
    b[at] ^= 1;
    b
}

/// `O_end` from `c2p_kat_end_open_m{0,7}_v1`: honest ACCEPT with the KAT
/// transcript digest, then 1 flipped byte in each wire frame.
#[test]
#[ignore = "needs the RPCS KAT sidecars (RPCS_KAT_DIR)"]
fn kat_bytes_end_open_accept_and_frame_flips() {
    let _scope = kill::off_rule(Rule::Scope);
    let p = Params { final_log: 3, ..SETTLED };
    let mut fails = Vec::new();
    for (name, mode) in [("c2p_kat_end_open_m0_v1", MODE_OPEN), ("c2p_kat_end_open_m7_v1", MODE_H1K3E)] {
        let (txt, wire) = kat_text_bin(name);
        let rows = |tag: &str| -> Vec<std::collections::HashMap<&str, &str>> { txt.lines().filter(|l| l.starts_with(tag)).map(kv).collect() };
        let cs: Vec<Commitment> = rows("COMMIT ")
            .iter()
            .map(|m| Commitment {
                root: hex32(m["root"]),
                log_n: num(m["log_n"]),
                log_m: num(m["log_m"]),
                layer: num(m["layer_field"]),
                oracle: num(m["oracle"]),
                mode: num(m["mode"]) as u8,
            })
            .collect();
        let singles: Vec<Vec<Claim>> = (0..cs.len()).map(|x| rows("SINGLE ").iter().filter(|m| m["x"] == x.to_string()).map(claim_of).collect()).collect();
        let mut lin = Vec::new();
        for lb in rows("LINBYTES ") {
            let terms: Vec<LinTerm> = rows("LINTERM ")
                .iter()
                .filter(|m| m["rank"] == lb["rank"])
                .map(|m| LinTerm { oracle: num(m["oracle"]), offset: m["offset"].parse().unwrap(), log_size: num(m["log_size"]), point: es_of(m["point"]), coef: e_of(m["coef"]) })
                .collect();
            let raw = unhex(lb["hex"]);
            let value = E::from_bytes(&raw[raw.len() - 24..]).unwrap();
            let lc = LinClaim { terms, value };
            assert_eq!(lc.bytes(), raw, "{name}: LINBYTES rank {}", lb["rank"]);
            lin.push(lc);
        }
        let est = EndStatement { st: statement_of(&p, &cs), model_root: cs[0].root, boundary_root: cs[1].root, weights_hidden: false };
        let want_digest = rows("TRANSCRIPT ")[0]["final_digest"].to_string();
        let run = |w: &[u8], lay: Option<&mut Layout>| {
            let mut ch = kat_chain3(0);
            let r = verify_end_rec(&mut ch, &est, &p, &cs, &singles, &lin, w, lay);
            r.map(|_| hex(&ch.digest()))
        };
        let mut lay = Layout::default();
        let got = run(&wire, Some(&mut lay)).unwrap_or_else(|e| panic!("{name}: honest KAT bytes refused: {e:?}"));
        assert_eq!(got, want_digest, "{name}: transcript digest");
        println!("V4 KAT bytes {name}: honest ACCEPT, digest {got} equals the KAT");
        let fin_sc = lay.sc_tail + 72 * (p.fold as usize * lay.tail.len());
        let mut frames: Vec<(&str, usize, Site)> = vec![
            ("sc_reduce", lay.sc_reduce, Site::ScReduce),
            ("row_vals", lay.row_vals, Site::RowVals),
            ("tail_roots", lay.tail_roots, Site::BaseOpen),
            ("final_msg", lay.final_msg, Site::TailOpen),
            ("sc_tail", lay.sc_tail, Site::ScTail),
            ("final_sc", fin_sc, Site::FinalSc),
            ("base_leaf", lay.base[0][0].1, Site::BaseOpen),
            ("tail_leaf", lay.tail[0][0].1, Site::TailOpen),
        ];
        if is_hiding(mode) {
            frames.insert(0, ("zk_vals", lay.zk_vals, Site::ScReduce));
        }
        for (f, at, site) in frames {
            let r = run(&flip(&wire, at), None);
            println!("V4 KAT bytes {name}: flip {f} byte {at}: {}", r.as_ref().map_or_else(|e| format!("REFUSE {:?} ({})", e.site, e.why), |_| "ACCEPT".into()));
            if r.map_err(|e| e.site) != Err(site) {
                fails.push(format!("{name}: {f}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// The group ends of `c2p_kat_defer_n{2,16}_m{0,7}_v1`: per group the
/// prefixes (descending `l`, each on its own chain), the sync absorb, then
/// the group end; honest ACCEPT against the KAT `DIGEST`, then 1 flipped
/// byte per frame of group 0 (prefix frames of each layer, group-end frames).
#[test]
#[ignore = "needs the RPCS KAT sidecars (RPCS_KAT_DIR)"]
fn kat_bytes_defer_accept_and_frame_flips() {
    let _scope = kill::off_rule(Rule::Scope);
    let p = Params { final_log: 3, ..SETTLED };
    let mut fails = Vec::new();
    for name in ["c2p_kat_defer_n2_m0_v1", "c2p_kat_defer_n2_m7_v1", "c2p_kat_defer_n16_m0_v1", "c2p_kat_defer_n16_m7_v1"] {
        let (txt, bin) = kat_text_bin(name);
        let head = txt.lines().next().unwrap();
        let nums: Vec<u32> = head.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
        let (n_layers, n_g, mode) = (nums[1], nums[2], nums[3] as u8);
        let rows = |tag: &str| -> Vec<std::collections::HashMap<&str, &str>> { txt.lines().filter(|l| l.starts_with(tag)).map(kv).collect() };
        let shapes: Vec<(u32, u32, u32)> = if is_hiding(mode) { vec![(14, 3, 1), (12, 2, 2), (13, 3, 3), (12, 1, 4)] } else { vec![(14, 3, 1), (12, 2, 2), (13, 3, 3)] };
        let cs_of = |l: u32| -> Vec<Commitment> {
            let line = txt.lines().find(|x| x.starts_with(&format!("LAYER l={l} "))).unwrap();
            let roots: Vec<&str> = line.split("roots=").nth(1).unwrap().split_whitespace().collect();
            assert_eq!(roots.len(), shapes.len());
            roots.iter().zip(&shapes).map(|(r, &(log_n, log_m, oracle))| Commitment { root: hex32(r), log_n, log_m, layer: l, oracle, mode }).collect()
        };
        let claims_of = |l: u32, cs: &[Commitment]| -> Vec<Vec<Claim>> {
            (0..cs.len()).map(|x| rows("CLAIM ").iter().filter(|m| m["l"] == l.to_string() && m["x"] == x.to_string()).map(claim_of).collect()).collect()
        };
        let prefixes: Vec<(usize, usize)> = rows("PREFIX ").iter().map(|m| (m["bin_offset"].parse().unwrap(), m["len"].parse().unwrap())).collect();
        let sync = Tag::new(b"test/sync");
        let zk = if is_hiding(mode) { 72 } else { 0 };
        let ell = 11usize;
        for (g, end) in rows("END ").iter().enumerate() {
            let (end_at, end_len) = (end["bin_offset"].parse::<usize>().unwrap(), end["len"].parse::<usize>().unwrap());
            let l_b = (n_layers - (g as u32 + 1) * n_g) as usize;
            let want = rows("DIGEST ").iter().find(|m| m["g"] == g.to_string()).unwrap()["final_digest"].to_string();
            let wire_of = |l: usize| &bin[prefixes[l].0..prefixes[l].0 + prefixes[l].1];
            let run = |pre_flip: Option<(usize, usize)>, end_flip: Option<usize>, lay: Option<&mut Layout>| -> Result<String, Refusal> {
                let mut chains: Vec<Blake3Chain> = (0..n_g).map(|i| kat_chain3((l_b as u32 + i) as u8)).collect();
                let mut recs: Vec<Option<DeferRecord>> = (0..n_g).map(|_| None).collect();
                for i in (0..n_g as usize).rev() {
                    let l = l_b + i;
                    let cs = cs_of(l as u32);
                    let mut w = wire_of(l).to_vec();
                    if let Some((fl, at)) = pre_flip {
                        if fl == l {
                            w[at] ^= 1;
                        }
                    }
                    let st = statement_of(&p, &cs);
                    recs[i] = Some(verify_prefix_rec(&mut chains[i], &st, &p, &cs, &claims_of(l as u32, &cs), &w)?);
                }
                for i in 1..n_g as usize {
                    let d = chains[i].digest();
                    chains[0].absorb(sync, &d);
                }
                let recs: Vec<DeferRecord> = recs.into_iter().map(Option::unwrap).collect();
                let mut ew = bin[end_at..end_at + end_len].to_vec();
                if let Some(at) = end_flip {
                    ew[at] ^= 1;
                }
                let sch = C2pSchedule { layers: n_layers, n_g, mode };
                verify_group_end_with(&mut chains[0], &sch, l_b as u32, &recs, &ew, lay, None)?;
                Ok(hex(&chains[0].digest()))
            };
            let mut lay = Layout::default();
            let got = run(None, None, Some(&mut lay)).unwrap_or_else(|e| panic!("{name} g {g}: honest KAT bytes refused: {e:?}"));
            assert_eq!(got, want, "{name} g {g}: transcript digest of the group end chain");
            println!("V4 KAT bytes {name} g {g} (layers {l_b}..{}): honest ACCEPT, digest {got} equals the KAT", l_b + n_g as usize - 1);
            if g != 0 {
                continue;
            }
            let fin_sc = lay.sc_tail + 72 * (p.fold as usize * lay.tail.len());
            let mut cases: Vec<(String, Option<(usize, usize)>, Option<usize>, Site)> = Vec::new();
            for l in [l_b, l_b + n_g as usize - 1] {
                cases.push((format!("prefix l{l} sc_reduce"), Some((l, zk)), None, Site::ScReduce));
                cases.push((format!("prefix l{l} row_vals"), Some((l, zk + 72 * ell)), None, Site::RowVals));
                if is_hiding(mode) {
                    cases.push((format!("prefix l{l} zk_vals"), Some((l, 0)), None, Site::ScReduce));
                }
            }
            for (f, at, site) in [
                ("dred", lay.sc_reduce, Site::DeferReduce),
                ("dvals", lay.row_vals, Site::DeferFinal),
                ("tail_roots", lay.tail_roots, Site::BaseOpen),
                ("final_msg", lay.final_msg, Site::TailOpen),
                ("sc_tail", lay.sc_tail, Site::ScTail),
                ("final_sc", fin_sc, Site::FinalSc),
                ("base_leaf", lay.base[0][0].1, Site::BaseOpen),
                ("tail_leaf", lay.tail[0][0].1, Site::TailOpen),
            ] {
                cases.push((format!("end {f}"), None, Some(at), site));
            }
            for (f, pf, ef, site) in cases {
                let r = run(pf, ef, None);
                println!("V4 KAT bytes {name} g 0: flip {f}: {}", r.as_ref().map_or_else(|e| format!("REFUSE {:?} ({})", e.site, e.why), |_| "ACCEPT".into()));
                if r.map_err(|e| e.site) != Err(site) {
                    fails.push(format!("{name}: {f}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
