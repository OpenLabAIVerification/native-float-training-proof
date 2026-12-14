//! CC-19, arm level: table entry above 7 is refused by name before any event.
//! Not T-E25-12 (needs the version-6 schedule build).
use super::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::tags::SC_CH;
use crate::fasr_next::tview::TView;

fn next_ch(t: &mut Transcript) -> E {
    E::challenge(&mut TView::new(t), SC_CH)
}

// Honest masked unit with nf factors: base degree nf + 1, raised rounds nf + 2.
fn honest_nf(nf: usize) -> (usize, Vec<E>, E, Option<MaskedPort>) {
    let k = nf;
    let fs: Vec<Vec<E>> = (0..nf).map(|i| table(k, 3 + 8 * i as u64)).collect();
    let point: Vec<E> = (0..k).map(|i| b(20 + 7 * i as u64)).collect();
    let w = eq_weights_ext(&point);
    let value = (0..1usize << k).map(|x| fs.iter().fold(w[x], |a, f| a * f[x])).fold(E::zero(), |s, v| s + v);
    let sent = prove_with(&mut t0(), &w, &fs, k, nf, true);
    (k, point, value, Some(sent.unit))
}

#[test]
fn cc19_table_entry_8_and_up_is_refused_by_name_before_any_event_and_entry_7_is_accepted() {
    set_statement(true);
    let fresh_next = next_ch(&mut t0());
    // control: an honest unit at entry 7 (5 factors, raised round 7) is accepted and moves the transcript
    let (k, point, value, masked) = honest_nf(5);
    let phi = |pt: &[E], f: &[E]| eq_at(&point, pt) * f.iter().fold(E::one(), |a, v| a * *v);
    take_closings();
    let mut t = t0();
    run(&mut t, "hadamard", &masked, true, value, k, 6, 5, phi).expect("honest unit at entry 7 is accepted");
    assert!(next_ch(&mut t) != fresh_next, "control: the accepted unit moves the transcript");
    assert_eq!(take_closings().len(), 1, "control: 1 closing recorded");
    // plant: an honest unit at entry 8 (6 factors, raised round 8) is refused by the degree name only
    let (k, point, value, masked) = honest_nf(6);
    let phi = |pt: &[E], f: &[E]| eq_at(&point, pt) * f.iter().fold(E::one(), |a, v| a * *v);
    let mut t = t0();
    let e = run(&mut t, "hadamard", &masked, true, value, k, 7, 6, phi).err().expect("honest unit at entry 8 refused");
    assert!(e.why.starts_with(NAME_MASK_DEGREE), "entry 8: {}", e.why);
    assert_eq!(next_ch(&mut t), fresh_next, "entry 8: refused before the first event, the transcript is untouched");
    assert_eq!(take_closings().len(), 0, "entry 8: no closing recorded");
    let mut refused = 1usize;
    // entries 9, 10, 65 on the toy unit: d = 8, 9, 64, raised round d + 1; the refusal comes before the shape checks
    let h = had();
    let (p, _) = had_proof(&h);
    let toy = p.masked.clone();
    let phi = |pt: &[E], f: &[E]| eq_at(&h.claim.point, pt) * f[0] * f[1];
    for d in [8usize, 9, 64] {
        let mut t = t0();
        let e = run(&mut t, "hadamard", &toy, true, h.claim.value, K, d, 2, phi).err().expect("refused");
        assert!(e.why.starts_with(NAME_MASK_DEGREE), "d {d}: {}", e.why);
        assert_eq!(next_ch(&mut t), fresh_next, "d {d}: the transcript is untouched");
        refused += 1;
    }
    set_statement(false);
    take_closings();
    assert_eq!(refused, 4);
    eprintln!("ZKCLOSE_CC19 plants={refused} control=honest unit at entry 7 accepted (arm level; T-E25-12 not run: version-6 schedule not built)");
}
