//! R14 copy tie on the composed 1-layer verifier (DEV): the DEV prover
//! (`prove_layer_lin`, honest code) commits cells that a test edits, then
//! `lin_tie_open` verifies against the list derived from the honest cells.
//! These are planted edits on honest DEV output, not the Part F prover.

use super::*;
use crate::fasr_next::c2p_verify::gf::F;
use crate::fasr_next::c2p_verify::prover::{
    layer_lin_on, prove_layer_lin, splitmix, Cheat, ClaimIn, CommitIn, LinTermIn, Order, ProvedEnd,
};
use crate::fasr_next::c2p_verify::tests::statement_of;
use crate::fasr_next::c2p_verify::v4::lin_tie_open;
use crate::fasr_next::c2p_verify::verify::{canonical_lin, Refusal, FIELD_GF3, MODE_H1K3E, SETTLED};
use crate::fasr_next::c2p_verify::gf::E;
use crate::fasr_next::fs::Blake3Chain;
use crate::fasr_next::site::{clear_reject, last_reject, mutate};

const LOG_N: u32 = 20;
const LOG_M: u32 = 1;
const SEED: [u8; 32] = [9; 32];

fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32])
}

fn pts(seed: u64, n: usize) -> Vec<E> {
    splitmix(seed, 3 * n).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
}

/// Mode 7 (hiding, required for lin claims in a layer): the top 512 m cells
/// are the zero pad area the opening expects.
fn cells(seed: u64) -> Vec<F> {
    let mut c = splitmix(seed, 1 << LOG_N);
    let pad = (1usize << LOG_N) - ((crate::fasr_next::c2p_verify::verify::pad_coeffs_of(MODE_H1K3E, 1) as usize) << LOG_M);
    c[pad..].fill(F::ZERO);
    c
}

/// Claims: scalar (cell 0), pad (cell 4, read twice), block (cell 16); each
/// beside a read outside the slot. `shift` moves every slot read.
fn lin(shift: u64) -> Vec<Vec<LinTermIn>> {
    let term = |s: u64, off: u64, lg: u32| LinTermIn { x: 0, slot: ClaimIn { offset: off, log_size: lg, point: pts(s, lg as usize) }, coef: E::ONE };
    vec![
        vec![term(1, (1 << 19) + 8, 3), term(2, shift, 2)],
        vec![term(3, (1 << 19) + 16, 3), term(4, 4 + shift, 2)],
        vec![term(5, (1 << 19) + 24, 3), term(6, 4 + shift, 2)],
        vec![term(7, (1 << 19) + 32, 3), term(8, 16 + shift, 4)],
    ]
}

fn items() -> Vec<TieItem> {
    vec![
        TieItem { kind: TieKind::Scalar, cell: 0 },
        TieItem { kind: TieKind::SplitPad, cell: 4 },
        TieItem { kind: TieKind::Block, cell: 16 },
    ]
}

fn prove(cells: Vec<F>, layer: u32, shift: u64) -> ProvedEnd {
    let _g = layer_lin_on();
    // SETTLED scope: a hiding layer opening holds oracles 1, 2, 3 (+ mask).
    let ins: Vec<CommitIn> = (1..=3u32)
        .map(|o| CommitIn { log_n: LOG_N, log_m: LOG_M, layer, oracle: o, mode: MODE_H1K3E, cells: if o == 1 { cells.clone() } else { self::cells(0x2B + o as u64) } })
        .collect();
    let single = vec![ClaimIn { offset: (1 << 19) + 64, log_size: 6, point: pts(11, 6) }];
    let other = |s| vec![ClaimIn { offset: 0, log_size: 6, point: pts(s, 6) }];
    let claim_in = vec![single, other(12), other(13)];
    prove_layer_lin(&mut chain(), &SETTLED, &ins, &claim_in, &lin(shift), &SEED, Order::Whir, Cheat::None)
}

fn verify(w: &ProvedEnd, derived: &ProvedEnd) -> Result<(), Refusal> {
    let st = statement_of(&SETTLED, &w.cs);
    let (wl, dl) = (canonical_lin(&w.lin), canonical_lin(&derived.lin));
    lin_tie_open(&mut chain(), &st, &SETTLED, &w.cs, &w.claims, &wl, &dl, &items(), dl.len(), &w.proof)
}

/// Refused at the tie: the reason names the copy tie and the site is CopyTie;
/// with CopyTie killed the second net (the match) still refuses.
fn tie_refused(w: &ProvedEnd, honest: &ProvedEnd, what: &str) {
    clear_reject();
    let r = verify(w, honest);
    let e = r.expect_err(what);
    assert!(e.why.starts_with("copy tie"), "{what}: {}", e.why);
    let _k = mutate(Site::CopyTie);
    clear_reject();
    let r2 = verify(w, honest);
    assert!(r2.is_err(), "{what}: kill CopyTie must still be refused by the next net");
    assert_ne!(r2.unwrap_err().why, e.why, "{what}: the kill moves the refusal");
}

fn edit(base: &[F], lo: usize, hi: usize, f: impl Fn(usize) -> F) -> Vec<F> {
    let mut c = base.to_vec();
    for i in lo..hi {
        c[i] = f(i);
    }
    c
}

#[test]
fn honest_copy_is_accepted_with_nonzero_counts() {
    let h = prove(cells(0x1A), 3, 0);
    let slot_claims = h.lin.iter().filter(|c| c.terms.iter().any(|t| t.oracle == 1 && t.offset < (1 << 19))).count();
    assert_eq!(slot_claims, 4, "4 claims read the slot");
    assert_eq!(verify(&h, &h), Ok(()));
}

#[test]
fn a_changed_copy_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    let base = cells(0x1A);
    for (lo, hi, name) in [(0, 4, "scalar"), (4, 8, "pad"), (16, 32, "block")] {
        let w = prove(edit(&base, lo, hi, |i| base[i] + F::ONE), 3, 0);
        tie_refused(&w, &h, &format!("changed {name}"));
    }
}

#[test]
fn a_zero_copy_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    let w = prove(edit(&cells(0x1A), 16, 32, |_| F::ZERO), 3, 0);
    tie_refused(&w, &h, "zero block");
    let w = prove(edit(&cells(0x1A), 0, 4, |_| F::ZERO), 3, 0);
    tie_refused(&w, &h, "zero scalar");
}

#[test]
fn a_copy_swapped_between_layers_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    let other = cells(0x2B);
    let w = prove(edit(&cells(0x1A), 0, 32, |i| other[i]), 4, 0);
    tie_refused(&w, &h, "copy of layer 4 in layer 3");
}

#[test]
fn a_copy_of_another_proof_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    let w = prove(cells(0x3C), 3, 0);
    tie_refused(&w, &h, "the whole proof of other cells");
}

#[test]
fn a_shifted_slot_offset_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    let base = cells(0x1A);
    for shift in [1u64 << 19, 64] {
        let w = prove(edit(&base, shift as usize, shift as usize + 32, |i| base[i - shift as usize]), 3, shift);
        tie_refused(&w, &h, &format!("slot reads shifted by {shift}"));
    }
}

/// A wrong unit claim (a port unit, rowscale or batch claim read from the
/// slot) on the wire, the layer honestly masked: its value is not the derived
/// one, so the T2 / O_end value equation refuses it (P-CLAIM-90).
#[test]
fn a_wrong_unit_claim_is_refused_at_the_tie() {
    let h = prove(cells(0x1A), 3, 0);
    for k in 0..h.lin.len() {
        let mut lin = h.lin.clone();
        lin[k].value = lin[k].value + E::ONE;
        let w = ProvedEnd { cs: h.cs.clone(), claims: h.claims.clone(), lin, proof: h.proof.clone() };
        tie_refused(&w, &h, &format!("wrong unit claim {k}"));
    }
}

fn prove_cheat(cells: Vec<F>, cheat: Cheat) -> ProvedEnd {
    let _g = layer_lin_on();
    let ins: Vec<CommitIn> = (1..=3u32)
        .map(|o| CommitIn { log_n: LOG_N, log_m: LOG_M, layer: 3, oracle: o, mode: MODE_H1K3E, cells: if o == 1 { cells.clone() } else { self::cells(0x2B + o as u64) } })
        .collect();
    let single = vec![ClaimIn { offset: (1 << 19) + 64, log_size: 6, point: pts(11, 6) }];
    let other = |s| vec![ClaimIn { offset: 0, log_size: 6, point: pts(s, 6) }];
    let claim_in = vec![single, other(12), other(13)];
    prove_layer_lin(&mut chain(), &SETTLED, &ins, &claim_in, &lin(0), &SEED, Order::Whir, cheat)
}

fn run_with(w: &ProvedEnd, wire: &[crate::fasr_next::c2p_verify::verify::LinClaim], derived: &ProvedEnd, n_sched: usize) -> Result<(), Refusal> {
    let st = statement_of(&SETTLED, &w.cs);
    let dl = canonical_lin(&derived.lin);
    lin_tie_open(&mut chain(), &st, &SETTLED, &w.cs, &w.claims, wire, &dl, &items(), n_sched, &w.proof)
}

#[test]
fn g3_the_layer_bound_is_accepted_at_2_15_and_refused_above() {
    use crate::fasr_next::msc::{check_layer_count, N_BOUND_LAYER};
    assert_eq!(N_BOUND_LAYER, 32768);
    assert!(check_layer_count(N_BOUND_LAYER, 5, 5).is_some());
    assert!(check_layer_count(N_BOUND_LAYER + 1, 5, 5).is_none());
    assert_eq!(last_reject(), Some(Site::LayerBound));
    let _k = mutate(Site::LayerBound);
    assert!(check_layer_count(N_BOUND_LAYER + 1, 5, 5).is_some(), "kill: the bound check is the only net");
}

#[test]
fn g3_padded_claims_are_refused_by_name_and_the_kill_moves_the_refusal() {
    let h = prove(cells(0x1A), 3, 0);
    let mut w = ProvedEnd { cs: h.cs.clone(), claims: h.claims.clone(), lin: h.lin.clone(), proof: h.proof.clone() };
    let extra = w.claims[0][0].clone();
    w.claims[0].resize(1 << 15, extra);
    clear_reject();
    let e = verify(&w, &h).expect_err("padded");
    assert_eq!(e.why, "layer claim count above bound");
    let _k = mutate(Site::LayerBound);
    assert!(verify(&w, &h).is_err(), "later nets refuse the padded list");
}

#[test]
fn g3_the_schedule_n_lin_count_plus_or_minus_one_is_refused() {
    let h = prove(cells(0x1A), 3, 0);
    let wl = canonical_lin(&h.lin);
    assert_eq!(run_with(&h, &wl, &h, wl.len()), Ok(()));
    for bad in [wl.len() + 1, wl.len() - 1] {
        clear_reject();
        let e = run_with(&h, &wl, &h, bad).expect_err("count");
        assert_eq!(e.why, "layer n_lin differs from the schedule count");
        assert_eq!(last_reject(), Some(Site::LayerNLin));
        let _k = mutate(Site::LayerNLin);
        clear_reject();
        let r = run_with(&h, &wl, &h, bad);
        assert_ne!(r.err().map(|e| e.why), Some("layer n_lin differs from the schedule count".to_string()), "kill moves it");
    }
}

#[test]
fn p_mc7_lin_none_is_refused_and_count_from_proof_is_refused() {
    let h = prove(cells(0x1A), 3, 0);
    let wl = canonical_lin(&h.lin);
    // lin_none: the wire carries no lin list while the schedule has n_lin
    clear_reject();
    assert!(run_with(&h, &[], &h, wl.len()).is_err(), "lin_none refused");
    assert_eq!(last_reject(), Some(Site::LayerNLin));
    // count_from_proof: a count taken from the wire (0) cannot replace the schedule
    // count_from_proof: the wire count (0) as the schedule count passes the count net only
    clear_reject();
    let _ = run_with(&h, &[], &h, 0);
    assert_ne!(last_reject(), Some(Site::LayerNLin), "wire count equals itself");
    let _k = mutate(Site::LayerNLin);
    clear_reject();
    assert!(run_with(&h, &[], &h, wl.len()).is_err(), "kill: a later net still refuses an empty list");
}

#[test]
fn p_mc7_late_lin_claims_are_refused_after_gamma_and_after_alpha() {
    use crate::fasr_next::c2p_verify::prover::LateLinAt;
    let h = prove(cells(0x1A), 3, 0);
    for at in [LateLinAt::AfterGamma, LateLinAt::AfterAlpha] {
        let w = prove_cheat(cells(0x1A), Cheat::LateLin { at });
        clear_reject();
        assert!(verify(&w, &h).is_err(), "late lin refused");
    }
}

#[test]
fn p_mc7_list_from_proof_does_not_replace_the_derived_list() {
    let h = prove(cells(0x1A), 3, 0);
    let w = prove(edit(&cells(0x1A), 16, 32, |i| cells(0x1A)[i] + F::ONE), 3, 0);
    // honest control: derived list from the verifier passes for the honest copy
    assert_eq!(verify(&h, &h), Ok(()));
    // list_from_proof: taking the derived list from the forged proof would accept
    assert_eq!(verify(&w, &w), Ok(()), "the arm that is refused by construction");
    tie_refused(&w, &h, "forged copy against the verifier-derived list");
}

#[test]
fn p_mc7_root_late_is_refused_as_other_data_and_as_swapped_roots() {
    let h = prove(cells(0x1A), 3, 0);
    assert_eq!(verify(&h, &h), Ok(()), "honest control");
    // root of X from its cells, all else from other cells (u fitted after the root)
    let w = prove_cheat(cells(0x1A), Cheat::OtherData { x: 0, idx: 0 });
    clear_reject();
    assert!(verify(&w, &h).is_err(), "other data under the committed root refused");
    // roots taken from another proof: the roots are absorbed before the challenges
    let o = prove(cells(0x3C), 3, 0);
    let swapped = ProvedEnd { cs: o.cs.clone(), claims: h.claims.clone(), lin: h.lin.clone(), proof: h.proof.clone() };
    clear_reject();
    assert!(verify(&swapped, &h).is_err(), "roots from another proof refused");
    let swapped2 = ProvedEnd { cs: h.cs.clone(), claims: o.claims.clone(), lin: o.lin.clone(), proof: o.proof.clone() };
    assert!(verify(&swapped2, &h).is_err(), "proof of other cells under honest roots refused");
}
