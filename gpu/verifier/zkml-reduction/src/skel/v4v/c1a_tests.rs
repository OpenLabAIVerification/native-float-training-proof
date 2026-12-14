//! C1a composed tests of the layer binding of the masked port closings
//! (P-CLAIM-169, CHK_MV2A Y1): the closings come from the real masked arm
//! (`masked_port::hadamard`, registered under a layer), the layer list `d` is
//! built from them, and `bind_port_closings` (the caller the 1-layer verifier
//! uses at `Doors::Record`) is run on both. Every kill has an honest control
//! and a nonzero count. Y3 (the `scalar_claims` build here is a self-reference)
//! is C1b: the cross-test against `port_scalar_terms` runs in the prover crate.

use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::msc::{TieItem, TieKind};
use crate::goldilocks::Ext as PE;
use crate::resident::reduce::masked_port as mp;
use crate::resident::reduce::masked_port::tests::{fresh_t, honest_hadamard};
use crate::skel::mask_slot::{round_frame_cell, scal_group_cell, slot_base};
use ark_ff::{Field, One};

fn one3() -> gf::E {
    gf::E::ONE
}

const LN: u32 = 22;
const LAYER: u32 = 3;

fn gf_of(v: PE) -> gf::E {
    gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[v])).expect("GF(p^3) bytes")
}

/// Register `units` honest hadamard units (2 masked finals each) under `LAYER`.
fn register(units: usize) {
    mp::set_statement(true);
    mp::take_closings();
    // hadamard units only: no class B final in this toy layer
    mp::B_PER_LAYER_TEST.with(|c| c.set(Some(0)));
    mp::EDGES_TEST.with(|c| *c.borrow_mut() = Some((vec!["hadamard"; units], vec![])));
    crate::skel::v4port::set_layer(LAYER as usize);
    for _ in 0..units {
        let (n, claim, proof, _) = honest_hadamard();
        mp::hadamard(n, &claim, &mut fresh_t(), &proof).expect("honest unit accepted by the arm");
    }
}

struct Layer {
    cs: Vec<Commitment>,
    items: Vec<TieItem>,
    /// sigma claims (round blocks) then 1 scalar claim per final.
    d: Vec<LinClaim>,
    n_sigma: usize,
    n_finals: usize,
    finals: Vec<mp::FinalScalar>,
}

/// The layer list of what the arm registered: the verifier's own D20 sigma
/// claims (`closing_claims`) and 1 Z-L7 scalar claim per final with 1 column term.
fn layer_of(units: usize) -> Layer {
    register(units);
    let cl = mp::take_layer_closings(LAYER);
    assert_eq!(cl.len(), units, "one closing per unit");
    let cc = mp::closing_claims(LN, &cl).expect("closing claims");
    let term = |t: &crate::fasr_next::msc::LinTerm<PE>| cv::verify::LinTerm {
        oracle: t.oracle,
        offset: t.offset,
        log_size: t.log_size,
        point: t.point.iter().map(|x| gf_of(*x)).collect(),
        coef: gf_of(t.coef),
    };
    let mut d: Vec<LinClaim> = cc
        .lin
        .iter()
        .map(|(_, c)| LinClaim { terms: c.terms.iter().map(term).collect(), value: gf_of(c.value) })
        .collect();
    let n_sigma = d.len();
    let (one, x) = (PE::one(), PE::basis(1));
    let x2 = x * x;
    let (z1, z2) = (x * (one + x).inverse().unwrap(), x2 * (one + x2).inverse().unwrap());
    let tail = (one + x) * (one + x2);
    for f in &cc.finals {
        d.push(LinClaim {
            terms: vec![
                cv::verify::LinTerm { oracle: 1, offset: 7, log_size: 4, point: vec![gf_of(z1); 4], coef: gf_of(one) },
                cv::verify::LinTerm { oracle: 1, offset: f.cell, log_size: 2, point: vec![gf_of(z1), gf_of(z2)], coef: gf_of(f.kappa * tail) },
            ],
            value: gf_of(f.value),
        });
    }
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for c in &cl {
        for j in 0..c.point.len() as u64 {
            items.push(TieItem { kind: TieKind::Block, cell: round_frame_cell(LN, r_i, j) - slot_base(LN) });
        }
        r_i += c.point.len() as u64;
    }
    let cs = vec![Commitment { root: [1; 32], log_n: LN, log_m: 0, layer: LAYER, oracle: mp::ORACLE_LAYER_MAIN, mode: MODE_H1K3E }];
    Layer { cs, items, d, n_sigma, n_finals: cc.finals.len(), finals: cc.finals.clone() }
}

/// Run `bind_port_closings` on a fresh registration of `units` units.
fn bind(units: usize, edit: impl FnOnce(&mut Layer)) -> Result<(), String> {
    let mut l = layer_of(units);
    edit(&mut l);
    register(units);
    let r = bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why);
    mp::take_closings();
    mp::set_statement(false);
    let _ = crate::skel::v4port::end();
    r
}

fn scalar_idx(l: &Layer, q: usize) -> usize {
    l.n_sigma + q
}

/// Control: the honest layer is bound, over a nonzero count of closings and finals.
#[test]
fn y1_honest_layer_is_bound_with_a_nonzero_count() {
    let l = layer_of(1);
    assert_eq!((l.n_sigma, l.n_finals), (1, 2), "1 hadamard unit: 1 sigma claim, 2 masked finals");
    assert!(!l.items.is_empty(), "round blocks counted");
    mp::take_closings();
    assert_eq!(bind(1, |_| {}), Ok(()));
    assert_eq!(bind(2, |_| {}), Ok(()), "2 units: rounds and q count on over the layer");
}

/// Y1: omit, move or re-value 1 scalar claim; each is refused by its NAME_FINAL_* text.
#[test]
fn y1_omit_move_or_revalue_one_scalar_claim_is_refused_by_name() {
    // omit the claim of final 1, and of final 0
    for q in 0..2 {
        let e = bind(1, |l| {
            let i = scalar_idx(l, q);
            l.d.remove(i);
        })
        .expect_err("omitted scalar claim refused");
        assert!(e.starts_with(mp::NAME_FINAL_NO_CONSUMER) && e.contains(&format!("q {q}")), "omit q {q}: {e}");
    }
    // move the claim of final 1 to the cell of final 0 (2 claims on 1 cell, none on its own)
    let e = bind(1, |l| {
        let (i0, i1) = (scalar_idx(l, 0), scalar_idx(l, 1));
        let cell0 = l.d[i0].terms[1].offset;
        l.d[i1].terms[1].offset = cell0;
    })
    .expect_err("moved scalar claim refused");
    assert!(e.starts_with(mp::NAME_FINAL_NO_CONSUMER), "move: {e}");
    // move the claim of final 0 to a cell that is no group of the layer's finals
    let e = bind(1, |l| {
        let i0 = scalar_idx(l, 0);
        l.d[i0].terms[1].offset += 4 * 1024;
    })
    .expect_err("claim on another cell refused");
    assert!(e.starts_with(mp::NAME_FINAL_NO_CONSUMER), "move away: {e}");
    // re-value each final's claim
    for q in 0..2 {
        let e = bind(1, |l| {
            let i = scalar_idx(l, q);
            l.d[i].value = l.d[i].value + one3();
        })
        .expect_err("re-valued scalar claim refused");
        assert!(e.starts_with(mp::NAME_FINAL_MISMATCH) && e.contains(&format!("q {q}")), "revalue q {q}: {e}");
    }
    // re-point and re-weight the group term
    let e = bind(1, |l| {
        let i = scalar_idx(l, 1);
        l.d[i].terms[1].coef = l.d[i].terms[1].coef + one3();
    })
    .expect_err("coefficient refused");
    assert!(e.starts_with(mp::NAME_FINAL_MISMATCH), "coef: {e}");
    // control: the same edits as no-ops are accepted (the kills are the only difference)
    assert_eq!(
        bind(1, |l| {
            let i = scalar_idx(l, 1);
            let v = l.d[i].value;
            l.d[i].value = v;
        }),
        Ok(())
    );
}

/// Part A through the same caller: a dropped or extra sigma claim and a missing round block.
#[test]
fn y1_sigma_claims_and_round_blocks_are_bound_by_name() {
    let e = bind(1, |l| {
        l.d.remove(0);
    })
    .expect_err("dropped sigma claim");
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "{e}");
    let e = bind(1, |l| {
        let extra = l.d[0].clone();
        l.d.push(extra);
    })
    .expect_err("extra round-block claim");
    assert_eq!(e, mp::NAME_CLOSING_EXTRA);
    let e = bind(1, |l| {
        l.items.pop();
    })
    .expect_err("round block missing from the groups");
    assert!(e.starts_with(mp::NAME_CLOSING_ITEM), "{e}");
    let e = bind(1, |l| l.cs[0].oracle = 2).expect_err("no oracle 1");
    assert!(e.starts_with(mp::NAME_CLOSING_UNBOUND) && !e.contains(mp::NAME_SLOT_SHAPE), "{e}");
    for ln in [19, 64] {
        let e = bind(1, |l| l.cs[0].log_n = ln).expect_err("main oracle with no layer slot");
        assert!(e.starts_with(mp::NAME_SLOT_SHAPE) && !e.contains(mp::NAME_CLOSING_UNBOUND), "log_n {ln}: {e}");
    }
}

/// P-CLAIM-169: the 2 finals of the hadamard arm. A forged 2nd final, in the
/// layer list or in the proof the arm accepted, is refused on the composed
/// caller; the honest pair is accepted; the 1st final is not the only one read.
#[test]
fn p_claim_169_forged_second_hadamard_final_is_refused_composed() {
    // list-side forgery: the claim of the 2nd final carries another value
    let e = bind(1, |l| {
        let i = scalar_idx(l, 1);
        l.d[i].value = l.d[i].value + one3();
    })
    .expect_err("forged 2nd final in the list");
    assert!(e.starts_with(mp::NAME_FINAL_MISMATCH) && e.contains("q 1"), "{e}");
    // proof-side forgery: the prover sends a 2nd final that is not the honest one. The arm
    // accepts the unit (the closing binds it later); the list built from the honest
    // closings no longer holds the registered finals.
    let l = layer_of(1);
    mp::take_closings();
    mp::set_statement(true);
    crate::skel::v4port::set_layer(LAYER as usize);
    let (n, claim, mut proof, _) = honest_hadamard();
    proof.masked.as_mut().unwrap().finals[1] = proof.masked.as_ref().unwrap().finals[1] + PE::one();
    let arm = mp::hadamard(n, &claim, &mut fresh_t(), &proof);
    let r = match arm {
        Err(e) => Err(e.why),
        Ok(_) => bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why),
    };
    mp::take_closings();
    mp::set_statement(false);
    let _ = crate::skel::v4port::end();
    let e = r.expect_err("forged 2nd final refused (by the arm or by the layer binding)");
    assert!(!e.is_empty(), "named refusal");
    // control: the honest pair on the same list
    assert_eq!(bind(1, |_| {}), Ok(()));
    assert!(scal_group_cell(LN, 1) > scal_group_cell(LN, 0), "the 2 finals sit in 2 groups");
}

// Forged finals, honest layer list; Err "ARM ..": the arm refused
fn proof_side(forge: impl FnOnce(&mut Vec<PE>)) -> Result<(), String> {
    let l = layer_of(1);
    mp::take_closings();
    mp::set_statement(true);
    crate::skel::v4port::set_layer(LAYER as usize);
    let (n, claim, mut proof, _) = honest_hadamard();
    forge(&mut proof.masked.as_mut().unwrap().finals);
    let arm = mp::hadamard(n, &claim, &mut fresh_t(), &proof);
    let r = match arm {
        Err(e) => Err(format!("ARM {}", e.why)),
        Ok(_) => bind_port_closings(LAYER, &l.cs, &l.d, &l.items).map_err(|e| e.why),
    };
    mp::take_closings();
    mp::set_statement(false);
    let _ = crate::skel::v4port::end();
    r
}

// The arm only moves sigma: each refusal here comes from bind_port_closings
#[test]
fn zkclose_cc41_forged_finals_are_refused_by_name_on_the_proof_side() {
    let mut cells = 0usize;
    // control: the honest pair on this path
    assert_eq!(proof_side(|_| {}), Ok(()), "control: honest finals accepted");
    cells += 1;
    // 2nd final +1: sigma moves too
    let e = proof_side(|f| f[1] = f[1] + PE::one()).expect_err("2nd final forged");
    assert!(!e.starts_with("ARM "), "the arm accepts the unit, the binder refuses: {e}");
    eprintln!("ZKCLOSE_CC41 proof-side 2nd final +1: {e}");
    // the list no longer holds the derived sigma claim
    assert!(e.starts_with(mp::NAME_CLOSING_DROPPED), "named: {e}");
    cells += 1;
    // same product keeps sigma; q 0 is read first
    let t = PE::basis(1) + PE::one();
    let e = proof_side(|f| {
        f[0] = f[0] * t;
        f[1] = f[1] * t.inverse().expect("t invertible");
    })
    .expect_err("same-product pair forged");
    eprintln!("ZKCLOSE_CC41 proof-side same-product pair: {e}");
    assert!(e.starts_with(mp::NAME_FINAL_MISMATCH), "named: {e}");
    cells += 1;
    assert_eq!(cells, 3);
    eprintln!("ZKCLOSE_CC41 cells={cells}");
}

/// CHK_STDEV YELLOW-2: SB14 byte 8 of an honest 0xF4 unit flipped to 0x04, to 0xF5 (C1b DEV) and to 0xF6.
/// Control: honest 0xF4, the unit is accepted through `V4Verifier` with its closing counted.
/// 0x04: the same unit is refused by name and the SB14 bytes differ at byte 8 only. 0xF5
/// screens (DEV, byte 8 only); 0xF6: the statement screen refuses by name. The proof-file flip is the row tamper step.
#[cfg(feature = "stmt_dev")]
#[test]
fn sb14_byte_8_flip_is_refused_by_name() {
    use super::tests::{f6_of, stmt};
    let drive = |ver: u8| -> Result<V4Verifier, String> {
        let mut st = stmt((1, 128, 1), 1, MODE_OPEN, None);
        st.sv.stmt_version = ver;
        let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
        let mut v = V4Verifier::new(st, &sec, Doors::Record).map_err(|e| e.why)?;
        let mut t = crate::transcript::Transcript::new(b"v4v-0xf4");
        v.absorb_sb14(&mut t).map_err(|e| e.why)?;
        Ok(v)
    };
    let (n, claim, proof, sigma) = honest_hadamard();
    // control: honest 0xF4
    let v = drive(zkml_verifier::fasr_next::STMT_DEV).expect("honest 0xF4 screens");
    let sb_f4 = v.st.sb14();
    assert_eq!(sb_f4[8], zkml_verifier::fasr_next::STMT_DEV);
    assert!(mp::statement(), "switch on at 0xF4");
    mp::take_closings();
    assert!(mp::hadamard(n, &claim, &mut fresh_t(), &proof).is_ok(), "honest unit accepted at 0xF4");
    let cl = mp::take_closings();
    assert_eq!(cl.len(), 1, "1 closing counted");
    assert_eq!(cl[0].sigma, sigma);
    // 0xF4 -> 0x04
    let v = drive(STMT_V14).expect("0x04 screens as a version-4 row");
    let sb_04 = v.st.sb14();
    assert_eq!(sb_04[8], STMT_V14);
    assert_eq!(sb_f4.len(), sb_04.len());
    let diff: Vec<usize> = (0..sb_f4.len()).filter(|&i| sb_f4[i] != sb_04[i]).collect();
    assert_eq!(diff, vec![8], "byte 8 is the only SB14 difference");
    assert!(!mp::statement(), "switch off at 0x04");
    let why = mp::hadamard(n, &claim, &mut fresh_t(), &proof).map_err(|e| e.why).expect_err("0x04 refuses the masked unit");
    assert_eq!(why, crate::resident::reduce::masked_arm::NAME_UNMASKED);
    assert!(mp::take_closings().is_empty());
    // 0xF4 -> 0xF5 (C1b, Z2-A1): a DEV byte too; the screen takes it and byte 8 is the only change
    let v = drive(zkml_verifier::fasr_next::STMT_DEV_C1B).expect("0xF5 screens as the C1b DEV byte");
    let sb_f5 = v.st.sb14();
    let diff: Vec<usize> = (0..sb_f4.len()).filter(|&i| sb_f4[i] != sb_f5[i]).collect();
    assert_eq!(diff, vec![8], "0xF5 differs from 0xF4 at byte 8 only");
    assert_eq!(sb_f5[8], zkml_verifier::fasr_next::STMT_DEV_C1B);
    assert!(mp::statement() && mp::statement_byte() == 0xF5, "switch on at 0xF5");
    // 0xF4 -> 0xF6: not a DEV byte, refused at the statement screen
    let e = drive(0xF6).err().expect("0xF6 refused at the statement screen");
    assert!(e.contains("does not take the version-4 entry"), "{e}");
    mp::set_statement(false);
}

/// N3 (M-CLAIM-106): `bind_final_scalar_claims` must refuse an EXTRA scalar claim, one
/// that reads a scalar-group cell no registered final owns. The loop in `v4v.rs` walks the
/// finals and finds each consumer, but never walks `d` for scalar-region claims left over,
/// so an extra claim (a free opening of the mask scalar cells) is expected to be accepted:
/// this test FAILS on that gap. Honest control: the same list without the extra claim is bound.
/// PRODUCTION FRAME (set against src/resident/model/sound.rs:2478 absorb_br14 head, :2532 set_layer):
/// setup calls: c1a_tests.rs:31 register -> masked_port.rs:372 set_statement, :710 take_closings,
/// :231 B_PER_LAYER_TEST and :233 EDGES_TEST (test override of the edge schedule read at
/// masked_port.rs:187 and :290), v4port::set_layer (as sound.rs:2532); closings via
/// c1a_tests.rs:56 layer_of -> masked_port.rs:561 closing_claims; bind via c1a_tests.rs:100 bind
/// -> v4v.rs:197 bind_port_closings. Differs from production: 1 hadamard unit, no class B, edges forced.
#[test]
fn n3_extra_scalar_claim_is_refused_by_bind_final_scalar_claims() {
    // control: the honest 1-unit layer is bound with 2 finals (nonzero count)
    assert_eq!(bind(1, |_| {}), Ok(()), "control: honest layer bound");
    let l = layer_of(1);
    assert_eq!(l.n_finals, 2, "control has 2 finals");
    mp::take_closings();
    // extra claim 1: a copy of the claim of final 0 moved to the group of a never-registered q
    for extra_q in [2u64, 7] {
        let e = bind(1, |l| {
            let mut x = l.d[scalar_idx(l, 0)].clone();
            x.terms[1].offset = scal_group_cell(LN, extra_q);
            l.d.push(x);
        });
        assert!(e.is_err(), "extra scalar claim at group q {extra_q} reached the composed accept (N3 gap)");
        let why = e.unwrap_err();
        assert!(why.to_lowercase().contains("extra"), "refusal must name the extra claim, got: {why}");
    }
    // extra claim 2: a duplicate of the honest claim of final 1 (2 consumers of 1 cell)
    let e = bind(1, |l| {
        let x = l.d[scalar_idx(l, 1)].clone();
        l.d.push(x);
    });
    // refused today (2 consumers of 1 cell); kept so that only the extra-cell case can fail
    assert!(e.is_err(), "duplicate scalar claim reached the composed accept");
}

/// E-34 N3 follow-up, R-201 guard of `v4v.rs` NAME_FINAL_CELL: the production path
/// derives `f.cell` from `scal_group_cell` itself, so the compare is reached only by a
/// caller that hands `bind_final_scalar_claims` a final whose cell is not group q (or a
/// log_n other than the one the claims were built with). Control: the honest finals bind.
/// PRODUCTION FRAME (set against src/resident/model/sound.rs:2478 absorb_br14 head, :2532 set_layer):
/// setup calls: c1a_tests.rs:31 register -> masked_port.rs:372 set_statement, :710 take_closings,
/// :231 B_PER_LAYER_TEST and :233 EDGES_TEST (test override of the edge schedule read at
/// masked_port.rs:187 and :290), v4port::set_layer (as sound.rs:2532); closings via
/// c1a_tests.rs:56 layer_of -> masked_port.rs:561 closing_claims; bind via c1a_tests.rs:100 bind
/// -> v4v.rs:240 bind_final_scalar_claims (called direct with a hand-built ClosingClaims). Differs from production: 1 hadamard unit, no class B, edges forced.
#[test]
fn n3_final_cell_not_group_q_is_refused_by_name_in_bind_final_scalar_claims() {
    let l = layer_of(1);
    mp::take_closings();
    assert_eq!(l.finals.len(), 2, "control has 2 finals");
    let cc = |finals: Vec<mp::FinalScalar>| mp::ClosingClaims { lin: vec![], finals, bound: vec![], folded: vec![] };
    let want = l.finals.len();
    assert_eq!(bind_final_scalar_claims(&cc(l.finals.clone()), LN, &l.d), Ok(want), "control: honest finals bind");
    let mut bad = l.finals.clone();
    bad[0].cell += 4;
    let e = bind_final_scalar_claims(&cc(bad), LN, &l.d).expect_err("cell moved off group q");
    assert!(e.starts_with(mp::NAME_FINAL_CELL), "{e}");
    let e = bind_final_scalar_claims(&cc(l.finals.clone()), LN + 1, &l.d).expect_err("other log_n");
    assert!(e.starts_with(mp::NAME_FINAL_CELL), "{e}");
    mp::set_statement(false);
    let _ = crate::skel::v4port::end();
}
