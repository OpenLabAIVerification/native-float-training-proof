//! R14 copy tie of the layer mask slot (MC-8): honest derived list accepted
//! with nonzero counts; each broken tie refused at CopyTie, composed with
//! the layer forms and the match; the kill accepts.

use super::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::{clear_reject, last_reject, mutate};
use ark_ff::One;

type C = Gl3;

const SLOT: (u64, u64) = (1 << 20, (1 << 20) + (1 << 19));
const S0: u64 = 1 << 20;

fn e(seed: u64, i: u64) -> C {
    C::from_base(B::from(seed * 1009 + i * 7 + 3))
}

fn t(oracle: u32, offset: u64, log: u32, seed: u64) -> LinTerm<C> {
    LinTerm { oracle, offset, log_size: log, point: (0..log as u64).map(|i| e(seed, i)).collect(), coef: C::one() }
}

fn cl(terms: Vec<LinTerm<C>>) -> LinClaim<C> {
    LinClaim { terms, value: C::one() }.canonical()
}

fn sorted(mut v: Vec<LinClaim<C>>) -> Vec<LinClaim<C>> {
    v.sort_by_key(|c| c.encode());
    v
}

/// scalar at S0 (1 read), split pad at S0+4 (2 reads), block at S0+16 (1).
fn groups() -> Vec<TieGroup> {
    vec![
        TieGroup { offset: S0, len: 4, reads: 1 },
        TieGroup { offset: S0 + 4, len: 4, reads: 2 },
        TieGroup { offset: S0 + 16, len: 16, reads: 1 },
    ]
}

fn honest() -> Vec<LinClaim<C>> {
    sorted(vec![
        cl(vec![t(1, 7, 3, 1), t(1, S0, 2, 2), t(1, S0 + 4, 2, 3)]),
        cl(vec![t(2, 8, 3, 4), t(1, S0 + 4, 2, 5)]),
        cl(vec![t(3, 8, 3, 6), t(1, S0 + 16, 4, 7)]),
    ])
}

fn tied(l: &[LinClaim<C>]) -> Option<()> {
    check_layer_lin(l, l, SLOT, &groups())
}

/// Refused at CopyTie (forms and match pass: wire = derived); kill accepts.
fn refused(bad: Vec<LinClaim<C>>, g: &[TieGroup]) {
    let bad = sorted(bad);
    assert_eq!(check_forms_in(OpeningKind::Layer, &bad), Some(()), "forms pass");
    assert_eq!(check_matches(&bad, &bad), Some(()), "match passes");
    clear_reject();
    assert_eq!(check_layer_lin(&bad, &bad, SLOT, g), None);
    assert_eq!(last_reject(), Some(Site::CopyTie));
    let _k = mutate(Site::CopyTie);
    assert_eq!(check_layer_lin(&bad, &bad, SLOT, g), Some(()), "kill CopyTie accepts");
}

#[test]
fn honest_derived_list_ties_and_counts_are_nonzero() {
    let h = honest();
    assert_eq!(h.len(), 3);
    let reads: usize = h.iter().flat_map(|c| &c.terms).filter(|x| x.oracle == 1 && x.offset >= SLOT.0).count();
    assert_eq!(reads, 4, "slot reads: 1 scalar + 2 pad + 1 block");
    assert_eq!(groups().iter().map(|g| g.reads).sum::<u32>(), 4);
    assert_eq!(tied(&h), Some(()));
}

#[test]
fn a_pad_read_by_1_claim_is_refused() {
    let mut h = honest();
    h[1] = cl(vec![t(2, 8, 3, 4), t(3, 9, 3, 8)]);
    refused(h, &groups());
}

#[test]
fn a_pad_read_by_3_claims_is_refused() {
    let mut h = honest();
    h.push(cl(vec![t(2, 9, 3, 9), t(1, S0 + 4, 2, 10)]));
    refused(h, &groups());
}

#[test]
fn a_scalar_read_by_2_claims_is_refused() {
    let mut h = honest();
    h.push(cl(vec![t(2, 10, 3, 11), t(1, S0, 2, 12)]));
    refused(h, &groups());
}

#[test]
fn a_group_nobody_reads_is_refused() {
    let mut g = groups();
    g.push(TieGroup { offset: S0 + 64, len: 4, reads: 1 });
    refused(honest(), &g);
}

#[test]
fn a_slot_read_outside_every_group_is_refused() {
    let mut h = honest();
    h[0] = cl(vec![t(1, 7, 3, 1), t(1, S0, 2, 2), t(1, S0 + 4, 2, 3), t(1, S0 + 100, 2, 13)]);
    refused(h, &groups());
}

#[test]
fn a_term_straddling_2_groups_is_refused() {
    let mut h = honest();
    h[0] = cl(vec![t(1, 7, 3, 1), t(1, S0, 3, 2)]);
    refused(h, &groups());
}

#[test]
fn overlapping_groups_are_refused() {
    let mut g = groups();
    g[1].offset = S0 + 2;
    refused(honest(), &g);
}

#[test]
fn a_data_read_outside_the_slot_is_no_tie_target() {
    let mut h = honest();
    h.push(cl(vec![t(1, 7, 3, 20), t(2, 7, 3, 21)]));
    assert_eq!(tied(&sorted(h)), Some(()));
}

#[test]
fn the_forms_and_match_still_refuse_first() {
    // a claim off the slot is missing on the wire: the match refuses
    let mut d = honest();
    d.push(cl(vec![t(1, 7, 3, 20), t(2, 7, 3, 21)]));
    let d = sorted(d);
    let w: Vec<_> = d.iter().filter(|c| c.terms.iter().all(|x| x.offset < SLOT.0)).cloned().collect();
    let w: Vec<_> = d.iter().filter(|c| !w.contains(c)).cloned().collect();
    assert_eq!(w.len(), 3);
    clear_reject();
    assert_eq!(check_layer_lin(&w, &d, SLOT, &groups()), None);
    assert_eq!(last_reject(), Some(Site::LinMatch));
}

fn with_value(l: &[LinClaim<C>], i: usize, v: C) -> Vec<LinClaim<C>> {
    let mut o = l.to_vec();
    o[i].value = v;
    o
}

/// Wire claim `i` carries another value: refused at CopyTie before the
/// match; the kill of CopyTie moves the refusal to the match.
fn value_refused(wire: Vec<LinClaim<C>>) {
    let d = honest();
    clear_reject();
    assert_eq!(check_layer_lin(&wire, &d, SLOT, &groups()), None);
    assert_eq!(last_reject(), Some(Site::CopyTie));
    let _k = mutate(Site::CopyTie);
    clear_reject();
    assert_eq!(check_layer_lin(&wire, &d, SLOT, &groups()), None);
    assert_eq!(last_reject(), Some(Site::LinMatch), "the match is the 2nd net");
}

#[test]
fn a_changed_copy_value_is_refused_at_the_tie() {
    let d = honest();
    assert_eq!(check_layer_lin(&d, &d, SLOT, &groups()), Some(()), "control");
    for i in 0..3 {
        value_refused(with_value(&d, i, e(99, i as u64)));
    }
}

#[test]
fn a_zero_copy_value_is_refused_at_the_tie() {
    value_refused(with_value(&honest(), 0, C::zero()));
}

#[test]
fn a_foreign_claim_value_is_refused_at_the_tie() {
    // the value of the same claim in another proof (other seeds)
    value_refused(with_value(&honest(), 2, e(7777, 5)));
}

#[test]
fn a_wire_slot_claim_the_verifier_did_not_derive_is_refused() {
    let mut w = honest();
    w.push(cl(vec![t(2, 12, 3, 30), t(1, S0, 2, 31)]));
    let w = sorted(w);
    clear_reject();
    assert_eq!(check_layer_lin(&w, &honest(), SLOT, &groups()), None);
    assert_eq!(last_reject(), Some(Site::CopyTie));
}

#[test]
fn an_empty_group_list_is_refused_with_a_control() {
    let h = honest();
    assert_eq!(check_copy_tie(SLOT, &groups(), &h), Some(()), "control");
    clear_reject();
    assert_eq!(check_copy_tie(SLOT, &[], &h), None);
    assert_eq!(last_reject(), Some(Site::CopyTie));
    let _k = mutate(Site::CopyTie);
    assert_eq!(check_copy_tie(SLOT, &[], &h), Some(()), "kill");
}

#[test]
fn layer_slot_is_top_relative_and_the_d17_values_hold() {
    assert_eq!(layer_slot(31), Some((2_146_435_072, 2_146_959_360)));
    assert_eq!(layer_slot(26), Some((66_060_288, 66_584_576)));
    assert_eq!(layer_slot(19), None);
    assert_eq!(layer_slot(64), None);
}

#[test]
fn groups_derive_from_the_instance_items() {
    let items = [
        TieItem { kind: TieKind::Scalar, cell: 0 },
        TieItem { kind: TieKind::SplitPad, cell: 4 },
        TieItem { kind: TieKind::Block, cell: 16 },
    ];
    let slot = (S0, S0 + (1 << 19));
    assert_eq!(groups_from_items(slot, &items), Some(groups()));
    let ok = honest();
    assert_eq!(check_copy_tie(slot, &groups_from_items(slot, &items).unwrap(), &ok), Some(()));
    for bad in [
        vec![],
        vec![TieItem { kind: TieKind::Scalar, cell: 2 }],
        vec![TieItem { kind: TieKind::Block, cell: 1 << 19 }],
    ] {
        clear_reject();
        assert_eq!(groups_from_items(slot, &bad), None);
        assert_eq!(last_reject(), Some(Site::CopyTie));
    }
}

#[test]
fn empty_groups_and_empty_list_are_refused_with_a_control() {
    assert_eq!(check_tie_reads(SLOT, &groups(), &[]), None, "groups nobody reads");
    clear_reject();
    assert_eq!(check_tie_reads(SLOT, &[], &[]), None);
    assert_eq!(last_reject(), Some(Site::CopyTie));
    let _k = mutate(Site::CopyTie);
    assert_eq!(check_tie_reads(SLOT, &[], &[]), Some(()), "kill");
}

#[test]
fn only_oracle_1_terms_make_a_slot_claim_for_the_value_tie() {
    let h = honest();
    assert_eq!(check_copy_values(SLOT, &h, &h), Some(()), "control");
    let mut w = h.clone();
    w.push(cl(vec![t(2, SLOT.0 + 4, 2, 9)]));
    let w = sorted(w);
    clear_reject();
    assert_eq!(check_copy_values(SLOT, &w, &h), Some(()));
}

#[test]
fn no_derived_slot_claim_is_refused_by_the_value_tie_with_a_kill() {
    let h = honest();
    assert_eq!(check_copy_values(SLOT, &h, &h), Some(()), "control");
    // lists with no claim on the slot (oracle 2 only): wire and derived agree
    let none = vec![cl(vec![t(2, SLOT.0 + 4, 2, 9)])];
    clear_reject();
    assert_eq!(check_copy_values(SLOT, &none, &none), None, "derived has no slot claim");
    assert_eq!(last_reject(), Some(Site::CopyTie));
    let _k = mutate(Site::CopyTie);
    assert_eq!(check_copy_values(SLOT, &none, &none), Some(()), "kill");
}

/// A slot read outside every group, honest counts: the group check refuses it.
#[test]
fn a_stray_slot_term_with_honest_counts_is_refused() {
    let h = vec![
        cl(vec![t(1, 7, 3, 1), t(1, S0, 2, 2), t(1, S0 + 4, 2, 3), t(1, S0 + 100, 2, 13)]),
        cl(vec![t(2, 8, 3, 4), t(1, S0 + 4, 2, 5)]),
        cl(vec![t(3, 8, 3, 6), t(1, S0 + 16, 4, 7)]),
    ];
    refused(h, &groups());
}
