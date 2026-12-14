//! P-COND-89 (3): composed tamper test at the Record n_g 1 shape, where the
//! wire list is the derived list. Each flipped byte of the proof (round
//! message, final value, closing roots) is refused at the opening, not at
//! the two vacuous list checks.

use super::*;
use crate::fasr_next::c2p_verify::gf::{E, F};
use crate::fasr_next::c2p_verify::prover::{
    layer_lin_on, prove_layer_lin, splitmix, Cheat, ClaimIn, CommitIn, LinTermIn, Order, ProvedEnd,
};
use crate::fasr_next::c2p_verify::tests::statement_of;
use crate::fasr_next::c2p_verify::v4::lin_tie_open;
use crate::fasr_next::c2p_verify::verify::{
    canonical_lin, is_hiding, run_layer_lin_rec, Layout, Refusal, FIELD_GF3, MODE_H1K3E, SETTLED,
};
use crate::fasr_next::c2p_verify::Site;
use crate::fasr_next::fs::Blake3Chain;

const LOG_N: u32 = 20;
const LOG_M: u32 = 1;

fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"c2p-v4-test", 1, FIELD_GF3, &[0u8; 32])
}

fn pts(seed: u64, n: usize) -> Vec<E> {
    splitmix(seed, 3 * n).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
}

fn cells(seed: u64) -> Vec<F> {
    let mut c = splitmix(seed, 1 << LOG_N);
    let pad = (1usize << LOG_N) - ((crate::fasr_next::c2p_verify::verify::pad_coeffs_of(MODE_H1K3E, 1) as usize) << LOG_M);
    c[pad..].fill(F::ZERO);
    c
}

fn items() -> Vec<TieItem> {
    vec![TieItem { kind: TieKind::Scalar, cell: 0 }, TieItem { kind: TieKind::SplitPad, cell: 4 }, TieItem { kind: TieKind::Block, cell: 16 }]
}

fn prove() -> ProvedEnd {
    let _g = layer_lin_on();
    let term = |s: u64, off: u64, lg: u32| LinTermIn { x: 0, slot: ClaimIn { offset: off, log_size: lg, point: pts(s, lg as usize) }, coef: E::ONE };
    let lin = vec![
        vec![term(1, (1 << 19) + 8, 3), term(2, 0, 2)],
        vec![term(3, (1 << 19) + 16, 3), term(4, 4, 2)],
        vec![term(5, (1 << 19) + 24, 3), term(6, 4, 2)],
        vec![term(7, (1 << 19) + 32, 3), term(8, 16, 4)],
    ];
    let ins: Vec<CommitIn> = (1..=3u32)
        .map(|o| CommitIn { log_n: LOG_N, log_m: LOG_M, layer: 3, oracle: o, mode: MODE_H1K3E, cells: if o == 1 { cells(0x1A) } else { cells(0x2B + o as u64) } })
        .collect();
    let single = vec![ClaimIn { offset: (1 << 19) + 64, log_size: 6, point: pts(11, 6) }];
    let other = |s| vec![ClaimIn { offset: 0, log_size: 6, point: pts(s, 6) }];
    let claim_in = vec![single, other(12), other(13)];
    prove_layer_lin(&mut chain(), &SETTLED, &ins, &claim_in, &lin, &[9; 32], Order::Whir, Cheat::None)
}

/// The Record shape: wire = derived (the list is not on the proof bytes).
fn verify(h: &ProvedEnd, proof: &[u8]) -> Result<(), Refusal> {
    let st = statement_of(&SETTLED, &h.cs);
    let d = canonical_lin(&h.lin);
    lin_tie_open(&mut chain(), &st, &SETTLED, &h.cs, &h.claims, &d, &d, &items(), d.len(), proof)
}

#[test]
fn record_shape_proof_byte_tampers_are_refused_at_the_opening() {
    let h = prove();
    assert_eq!(verify(&h, &h.proof), Ok(()), "honest proof verifies");
    // Layout of the honest proof (sections start at these offsets).
    let st = statement_of(&SETTLED, &h.cs);
    let d = canonical_lin(&h.lin);
    let mut lay = Layout::default();
    run_layer_lin_rec(&mut chain(), &st, &SETTLED, &h.cs, &h.claims, &d, &h.proof, Some(&mut lay)).expect("honest with layout");
    assert_eq!(lay.len, h.proof.len(), "layout covers the proof");
    assert!(is_hiding(MODE_H1K3E));
    assert_eq!(lay.zk_vals, 0, "the zk mask values are the first section of the proof");
    let cases = [
        ("round message (sc_reduce)", lay.sc_reduce, Site::ScReduce),
        ("row values", lay.row_vals, Site::RowVals),
        ("closing roots", lay.tail_roots, Site::BaseOpen),
        ("final message", lay.final_msg, Site::TailOpen),
        ("tail sum-check (final value)", lay.sc_tail, Site::ScTail),
        ("zk mask values", lay.zk_vals, Site::ScReduce),
    ];
    // Control (P-COND-3): G5_CONTROL=tail skips the ScTail compare in
    // verify.rs at run time; the sc_tail tamper then lands at another site
    // or is accepted, so this test must FAIL under the switch.
    let mut refused = 0usize;
    for (name, at, site) in cases {
        assert!(at < h.proof.len(), "{name}: offset {at} in the proof");
        let mut w = h.proof.clone();
        w[at] ^= 1;
        let e = verify(&h, &w).expect_err(name);
        assert_eq!(e.site, site, "{name}: refused at {:?} ({}), want {site:?}", e.site, e.why);
        println!("record-shape tamper {name} at {at}: REFUSE {:?} ({})", e.site, e.why);
        assert!(!e.why.starts_with("copy tie") && !e.why.starts_with("lin match") && !e.why.starts_with("lin form"), "{name}: refused by a vacuous list check: {}", e.why);
        refused += 1;
    }
    assert_eq!(refused, 6, "every tamper counted");
}

#[test]
#[ignore = "T-E25-IN-1 verifier half: no prover with a masked input offset o != 0 at the base (E-34 N1; the closing offset term is absent at 8ab307213); owner CLAIM mask lanes with D2 and C3"]
fn t_e25_in_1_mu_is_the_sent_masked_final_not_a_minus_o_or_v_of_r() {
    unimplemented!("owed: honest proof with o != 0 accepted; mu = a - o and mu = V(r) refused");
}

#[test]
#[ignore = "T-S11 verifier half: no masked-atom port prover with nonzero inner masks (ma, mb) at the base (HADC F2, F3); owner CLAIM mask lanes with D2"]
fn t_s11_masked_port_closing_is_one_sigma_claim_plus_one_scalar_per_masked_final() {
    unimplemented!("owed: rowscale, batch, hadamard close as sigma = S(g) at weight 1 plus 1 scalar per masked final; per-atom weight plant refused");
}
