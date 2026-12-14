//! C1a no-link masked rowscale (M-X81 a, CC-47): the form holds at statement byte 0xF4 only.
//! Each test counts what it checked and has a control that fails when the guard is gone.
use super::*;

const F4: u8 = zkml_verifier::fasr_next::STMT_DEV;

#[test]
fn link_off_only_at_the_adopted_f4_byte() {
    let hits: Vec<u8> = (0..=255u8).filter(|&b| rs_link_off(b)).collect();
    assert_eq!(hits, vec![F4], "exactly 1 of 256 bytes, and it is 0xF4");
    assert_eq!(RS_LINK_OFF_BYTE, 0xF4);
}

struct Unit {
    scale: Vec<B>,
    claim: EvalClaim<E>,
    proof: RowscaleReduceProof,
    nr: usize,
    nc: usize,
}

fn unit() -> Unit {
    let (nr, nc) = (K, 2usize);
    let scale: Vec<B> = (0..1usize << nr).map(|i| Goldilocks::from(2 + 3 * i as u64)).collect();
    let x = table(nr, 17);
    let r_c: Vec<E> = (0..nc).map(|i| b(40 + i as u64)).collect();
    let r_r = pt(50);
    let u: Vec<E> = eq_weights_ext(&r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let value = (0..u.len()).map(|i| u[i] * x[i]).fold(E::zero(), |a, v| a + v);
    let point: Vec<E> = r_c.iter().chain(&r_r).copied().collect();
    let mut tp = t0();
    absorb_row_scales(&mut tp, &scale);
    let s = prove(&mut tp, &u, &[x], nr, 1);
    let proof = RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: Some(s.unit),
    };
    Unit { scale, claim: EvalClaim { point, value }, proof, nr, nc }
}

fn why(u: &Unit, linked: bool) -> Option<String> {
    rowscale(&u.scale, linked.then(|| test_link(u.nr)), u.nr, u.nc, &u.claim, &mut t0(), &u.proof).err().map(|e| e.why)
}

#[test]
fn no_link_masked_rowscale_accepted_at_f4_refused_elsewhere() {
    let u = unit();
    // accepted at 0xF4 with the link, on the composed verifier entry; the derived claim lands
    set_statement_byte(F4);
    take_closings();
    let link = test_link(u.nr);
    let got = crate::resident::reduce::verify_rowscale_reduce_arm(&u.scale, Some(link), u.nr, u.nc, &u.claim, &mut t0(), &u.proof);
    assert!(got.is_some(), "linked masked rowscale with clear scales accepted at 0xF4");
    assert_eq!(take_closings().len(), 1, "exactly 1 closing recorded");
    assert_eq!(link.sink.borrow().len(), 1, "exactly 1 derived claim pushed");
    // the derived claim is scale~(z) at the fused point: tamper 1 clear scale and it moves
    let honest = link.sink.borrow()[0].clone();
    let mut bad = u.scale.clone();
    bad[1] += Goldilocks::from(1u64);
    let link2 = test_link(u.nr);
    let r = crate::resident::reduce::verify_rowscale_reduce_arm(&bad, Some(link2), u.nr, u.nc, &u.claim, &mut t0(), &u.proof);
    let moved = r.is_none() || link2.sink.borrow()[0].value != honest.value || link2.sink.borrow()[0].point != honest.point;
    assert!(moved, "a changed clear scale changes the derived claim (batch opening refuses it)");
    // unlinked at 0xF4 (flag off form) still accepted: control
    assert!(why(&u, false).is_none());
    // the same proof is refused by name at 0x07 and at version 4 private 0x00
    let mut refused = 0;
    for byte in [0x07u8, 0x00] {
        set_statement_byte(byte);
        assert_eq!(why(&u, false), Some(MaskRefusal::Unmasked.name().to_string()), "byte {byte:#04x}");
        assert!(crate::resident::reduce::verify_rowscale_reduce_arm(&u.scale, None, u.nr, u.nc, &u.claim, &mut t0(), &u.proof).is_none());
        assert_eq!(why_linked(&u), Some(MaskRefusal::Unmasked.name().to_string()), "linked refused by name at {byte:#04x}");
        refused += 1;
    }
    assert_eq!(refused, 2);
    // control: back at 0xF4 the same proof is accepted again (the refusals came from the byte)
    set_statement_byte(F4);
    assert!(why(&u, false).is_none());
    set_statement_byte(0);
}

fn why_linked(u: &Unit) -> Option<String> {
    why(u, true)
}

fn unit_with_scale(scale: Vec<B>) -> Unit {
    let (nr, nc) = (K, 2usize);
    let x = table(nr, 17);
    let r_c: Vec<E> = (0..nc).map(|i| b(40 + i as u64)).collect();
    let r_r = pt(50);
    let u: Vec<E> = eq_weights_ext(&r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let value = (0..u.len()).map(|i| u[i] * x[i]).fold(E::zero(), |a, v| a + v);
    let point: Vec<E> = r_c.iter().chain(&r_r).copied().collect();
    let mut tp = t0();
    absorb_row_scales(&mut tp, &scale);
    let s = prove(&mut tp, &u, &[x], nr, 1);
    let proof = RowscaleReduceProof {
        sumcheck: SumcheckExtProof { round_polys: vec![] },
        u_final: E::zero(),
        x_final: E::zero(),
        masked: Some(s.unit),
    };
    Unit { scale, claim: EvalClaim { point, value }, proof, nr, nc }
}

/// T-RSL-GAP-C1A (M-X318): named interim clear part ROWSCALE-LINK-OFF-C1A (masked_port.rs
/// `rowscale`, guard `link.is_some() && !rs_link_off(..)`; the prover drops the link at 0xF4,
/// src/resident/reduce.rs RS_LINK_OFF_LINE). PRODUCTION FORM: link None, as the 0xF4 prover
/// emits it. A tampered row-scale vector (a self-consistent proof over other scales) is
/// ACCEPTED by the arm at 0xF4 when no link is given, as is the honest one. The link-Some
/// arm only shows the arm pushes a derived claim into an undischarged sink (arm level).
/// At 0x07 the byte gate (MaskRefusal::Unmasked) refuses honest and tampered alike: it is
/// a control, not a tamper catch. FLIP: C1b-5 (RSLINKV C4) refuses in the claim list at
/// O_end, not in this arm; the flip assert moves to the O_end claim-list test there.
#[test]
fn rsl_gap_c1a_tampered_scale_accepted_at_f4_byte_gate_at_07() {
    let honest = unit();
    let mut tam: Vec<B> = honest.scale.clone();
    tam[1] += Goldilocks::from(1u64);
    let bad = unit_with_scale(tam.clone());
    assert_ne!(honest.scale, bad.scale);
    let mut checked = 0usize;
    set_statement_byte(F4);
    let arm = |u: &Unit, sc: &[B]| crate::resident::reduce::verify_rowscale_reduce_arm(sc, None, u.nr, u.nc, &u.claim, &mut t0(), &u.proof);
    assert!(arm(&honest, &honest.scale).is_some(), "control: honest scales, link None, accepted at 0xF4");
    // FLIP: when the link refuses in the claim list at O_end this tamper is refused there
    assert!(arm(&bad, &tam).is_some(), "GAP: tampered row-scale vector, link None, accepted at 0xF4");
    checked += 2;
    // arm level, link Some: a derived claim is pushed that moved with the tamper
    take_closings();
    let lh = test_link(honest.nr);
    let rh = crate::resident::reduce::verify_rowscale_reduce_arm(&honest.scale, Some(lh), honest.nr, honest.nc, &honest.claim, &mut t0(), &honest.proof);
    assert!(rh.is_some(), "control: honest scales, link Some, accepted at 0xF4");
    take_closings();
    let lb = test_link(bad.nr);
    let rb = crate::resident::reduce::verify_rowscale_reduce_arm(&tam, Some(lb), bad.nr, bad.nc, &bad.claim, &mut t0(), &bad.proof);
    assert!(rb.is_some(), "arm level: tampered vector, link Some, accepted at 0xF4");
    take_closings();
    assert_eq!(lb.sink.borrow().len(), 1, "derived claim pushed for the tampered vector");
    assert_ne!(lb.sink.borrow()[0].value, lh.sink.borrow()[0].value, "the derived claim moved with the tamper");
    checked += 2;
    // byte-gate control at 0x07: honest and tampered units both refused by the byte gate
    set_statement_byte(0x07);
    for (u, l) in [(&honest, None), (&bad, None), (&bad, Some(test_link(bad.nr)))] {
        assert_eq!(why(u, l.is_some()), Some(MaskRefusal::Unmasked.name().to_string()), "byte 0x07");
        checked += 1;
    }
    assert_eq!(checked, 7, "7 verifier calls checked");
    set_statement_byte(0);
}

/// Z2-A1 (C1b, part 5): the same masked rowscale with committed scales is accepted at 0xF5
/// while part 5 is on CLEAR_AT_C1B, and refused by the name of part 5 once it is removed.
/// 0xF4 does not read the list.
#[test]
fn c1b_no_link_masked_rowscale_is_part_5_on_the_list_at_0xf5() {
    use zkml_verifier::fasr_next::STMT_DEV_C1B as F5;
    let u = unit();
    let _reset = scopeguard_byte();
    // control: the full list accepts it at 0xF5 (the same unit that 0xF4 accepts)
    set_statement_byte(F5);
    assert_eq!(why(&u, true), None, "linked masked rowscale accepted at 0xF5 on the full list");
    assert_eq!(why(&u, false), None, "and without the link");
    let _ = take_c1b_refusal();
    {
        let _g = C1bListGuard::without(&[ClearPart::RowscaleLinkOff]);
        assert_eq!(why(&u, true).as_deref(), Some(ClearPart::RowscaleLinkOff.name()), "removed: refused by the name of part 5");
        assert_eq!(why(&u, false).as_deref(), Some(ClearPart::RowscaleLinkOff.name()));
        assert_eq!(take_c1b_refusal(), Some(ClearPart::RowscaleLinkOff.name()));
        // 0xF4 ignores the list
        set_statement_byte(F4);
        assert_eq!(why(&u, true), None, "0xF4 accepts with part 5 off the C1b list");
        // other bytes: the masked unit is refused by the byte gate (not by part 5), as at 0xF4
        for byte in [0x07u8, 0x00] {
            set_statement_byte(byte);
            assert_eq!(why(&u, true), Some(MaskRefusal::Unmasked.name().to_string()), "byte {byte:#x}");
            assert_eq!(take_c1b_refusal(), None, "part 5 is not read at byte {byte:#x}");
        }
    }
    // the composed verifier entry (the model-level arm) refuses by name too
    set_statement_byte(F5);
    take_closings();
    let link = test_link(u.nr);
    assert!(crate::resident::reduce::verify_rowscale_reduce_arm(&u.scale, Some(link), u.nr, u.nc, &u.claim, &mut t0(), &u.proof).is_some());
    take_closings();
    let _g = C1bListGuard::without(&[ClearPart::RowscaleLinkOff]);
    let link = test_link(u.nr);
    assert!(crate::resident::reduce::verify_rowscale_reduce_arm(&u.scale, Some(link), u.nr, u.nc, &u.claim, &mut t0(), &u.proof).is_none());
    take_closings();
}

struct ByteReset;
impl Drop for ByteReset {
    fn drop(&mut self) {
        set_statement_byte(0);
        set_statement(false);
        let _ = take_c1b_refusal();
    }
}
fn scopeguard_byte() -> ByteReset {
    ByteReset
}
