//! Linear claims at a layer opening (oracles 1-3, mask 4): one forgery per
//! refusal site with the site asserted, a kill that accepts it, an honest
//! twin and a control that the oracle sets of the 2 openings differ.

use super::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::{clear_reject, last_reject, mutate};
use ark_ff::One;
use std::collections::HashMap;

type C = Gl3;

fn e(seed: u64, i: u64) -> C {
    C::from_base(B::from(seed * 1009 + i * 7 + 3))
}

fn t(oracle: u32, offset: u64, log: u32, seed: u64, coef: u64) -> LinTerm<C> {
    LinTerm {
        oracle,
        offset,
        log_size: log,
        point: (0..log as u64).map(|i| e(seed, i)).collect(),
        coef: C::from_base(B::from(coef)),
    }
}

/// A canonical claim (terms sorted) of `terms`.
fn cl(terms: Vec<LinTerm<C>>) -> LinClaim<C> {
    LinClaim { terms, value: C::one() }.canonical()
}

struct Cells(HashMap<(u32, u64), B>);
impl CellSource for Cells {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        self.0[&(oracle, idx)]
    }
}

fn cells() -> Cells {
    let mut m = HashMap::new();
    for o in 1..=4u32 {
        for i in 0..64u64 {
            m.insert((o, i), B::from(o as u64 * 100 + i * 3 + 1));
        }
    }
    Cells(m)
}

fn honest() -> Vec<LinClaim<C>> {
    vec![cl(vec![t(1, 16, 4, 1, 1), t(2, 0, 3, 2, 5)]), cl(vec![t(1, 32, 4, 3, 2), t(3, 8, 3, 4, 9)])]
}

fn sorted(mut v: Vec<LinClaim<C>>) -> Vec<LinClaim<C>> {
    v.sort_by_key(|c| c.encode());
    v
}

/// Refused at `site`; the kill accepts; the honest list accepts.
fn paired(kind: OpeningKind, bad: Vec<LinClaim<C>>, site: Site) {
    assert_eq!(check_forms_in(kind, &sorted(honest())), Some(()), "honest twin");
    clear_reject();
    assert_eq!(check_forms_in(kind, &bad), None, "{site:?} refuses");
    assert_eq!(last_reject(), Some(site));
    let _k = mutate(site);
    assert_eq!(check_forms_in(kind, &bad), Some(()), "kill {site:?}");
}

#[test]
fn layer_honest_list_is_accepted_and_nonempty() {
    let h = sorted(honest());
    assert_eq!(h.len(), 2);
    assert!(h.iter().all(|c| c.terms.len() == 2));
    assert_eq!(check_forms_in(OpeningKind::Layer, &h), Some(()));
}

#[test]
fn layer_claim_with_1_term_is_refused() {
    paired(OpeningKind::Layer, vec![cl(vec![t(1, 16, 4, 1, 1)])], Site::LinFewTerms);
}

#[test]
fn layer_claim_with_a_repeated_term_is_refused() {
    paired(OpeningKind::Layer, vec![cl(vec![t(1, 16, 4, 1, 1), t(1, 16, 4, 1, 2)])], Site::LinRepeat);
}

#[test]
fn layer_claim_term_on_the_mask_4_is_refused() {
    paired(OpeningKind::Layer, vec![cl(vec![t(1, 16, 4, 1, 1), t(4, 40, 3, 2, 1)])], Site::LinOnMask);
}

#[test]
fn layer_terms_out_of_order_are_refused() {
    let mut c = cl(vec![t(1, 16, 4, 1, 1), t(2, 0, 3, 2, 5)]);
    c.terms.reverse();
    paired(OpeningKind::Layer, vec![c], Site::LinOrder);
}

#[test]
fn layer_claims_out_of_order_are_refused() {
    let mut h = sorted(honest());
    h.reverse();
    paired(OpeningKind::Layer, h, Site::LinOrder);
}

#[test]
fn oracle_sets_of_the_2_openings_differ() {
    // End oracles in a layer list: shape refusal, not a site kill target.
    for o in [5u32, 6, 7, 0, 8] {
        clear_reject();
        let c = vec![cl(vec![t(1, 16, 4, 1, 1), t(o, 0, 3, 2, 5)])];
        assert_eq!(check_forms_in(OpeningKind::Layer, &c), None, "layer oracle {o}");
        assert_eq!(last_reject(), Some(Site::ProofShape), "layer oracle {o}");
    }
    // Layer oracles in an End list: 4 is no mask there, so a shape refusal.
    for o in [1u32, 2, 3, 4] {
        clear_reject();
        let c = vec![cl(vec![t(5, 16, 4, 1, 1), t(o, 0, 3, 2, 5)])];
        assert_eq!(check_forms_in(OpeningKind::End, &c), None, "end oracle {o}");
        assert_eq!(last_reject(), Some(Site::ProofShape), "end oracle {o}");
    }
    // The mask is the mask of its own opening.
    clear_reject();
    let c = vec![cl(vec![t(5, 16, 4, 1, 1), t(7, 0, 3, 2, 5)])];
    assert_eq!(check_forms_in(OpeningKind::End, &c), None);
    assert_eq!(last_reject(), Some(Site::LinOnMask));
    // check_forms keeps the End set.
    let c = vec![cl(vec![t(5, 16, 4, 1, 1), t(6, 0, 3, 2, 5)])];
    assert_eq!(check_forms(&c), Some(()));
    assert_eq!(check_forms_in(OpeningKind::End, &c), Some(()));
}

#[test]
fn layer_list_not_equal_to_the_derived_one_is_refused_at_the_match() {
    let d = sorted(honest());
    assert_eq!(check_matches(&d, &d), Some(()));
    for bad in [d[..1].to_vec(), {
        let mut v = d.clone();
        v[0].value += C::one();
        v
    }] {
        clear_reject();
        assert_eq!(check_matches(&bad, &d), None);
        assert_eq!(last_reject(), Some(Site::LinMatch));
        let _k = mutate(Site::LinMatch);
        assert_eq!(check_matches(&bad, &d), Some(()));
    }
}

#[test]
fn layer_claim_value_off_the_cells_is_refused_at_the_row() {
    let src = cells();
    let mut h = honest();
    for c in &mut h {
        let mut s = C::zero();
        for x in &c.terms {
            s += eval_term(&src, x).unwrap();
        }
        c.value = s;
    }
    assert_eq!(check_rows(&src, &h), Some(()));
    let mut bad = h.clone();
    bad[1].value += C::one();
    clear_reject();
    assert_eq!(check_rows(&src, &bad), None);
    assert_eq!(last_reject(), Some(Site::LinValue));
    let _k = mutate(Site::LinValue);
    assert_eq!(check_rows(&src, &bad), Some(()));
}

mod kat_lin;

mod open_gate {
    use crate::fasr_next::c2p_verify::gf::E;
    use crate::fasr_next::c2p_verify::verify::{
        Claim, Commitment, Kind, LinClaim, LinTerm, MODE_H1, MODE_OPEN, Params, Rule, Site, kill, schedule_in,
    };

    // Not the settled point: the scope rules of 10.21 stay out of this test.
    const P: Params = Params { rate0: 2, rate_tail: 3, fold: 4, final_log: 9, sec_bits: 128, ood: 1 };

    fn cm(oracle: u32, log_n: u32, log_m: u32, mode: u8) -> Commitment {
        Commitment { root: [oracle as u8; 32], log_n, log_m, layer: 0, oracle, mode }
    }

    fn pt(n: u32) -> Vec<E> {
        vec![E::ONE; n as usize]
    }

    fn lin() -> Vec<LinClaim> {
        let t = |o| LinTerm { oracle: o, offset: 16, log_size: 4, point: pt(4), coef: E::ONE };
        vec![LinClaim { terms: vec![t(1), t(2)], value: E::ONE }]
    }

    fn data_claims(n: usize) -> Vec<Vec<Claim>> {
        vec![Vec::new(); n]
    }

    #[test]
    fn linear_claim_in_a_non_hiding_layer_is_refused_by_name_and_the_kill_accepts() {
        let cs = vec![cm(1, 10, 0, MODE_OPEN), cm(2, 10, 0, MODE_OPEN)];
        let cl = data_claims(2);
        // control: no linear claim, the 2 data commitments need claims
        let mut with = data_claims(2);
        for c in &mut with {
            c.push(Claim { offset: 0, log_size: 4, point: pt(4), value: E::ONE });
        }
        assert!(schedule_in(Kind::Layer, &P, &cs, &with, &[]).is_ok(), "open control, no lin");
        let r = schedule_in(Kind::Layer, &P, &cs, &cl, &lin()).unwrap_err();
        assert_eq!(r.site, Site::Input);
        assert_eq!(r.why, "linear claim in a non-hiding layer opening");
        let _k = kill::off_rule(Rule::LinLayerNeedsHiding);
        assert!(schedule_in(Kind::Layer, &P, &cs, &cl, &lin()).is_ok(), "kill accepts");
    }

    #[test]
    fn the_same_linear_claim_in_a_hiding_layer_is_accepted() {
        let cs = vec![cm(1, 10, 0, MODE_H1), cm(2, 10, 0, MODE_H1), cm(4, 12, 2, MODE_H1)];
        let cl = data_claims(3);
        let s = schedule_in(Kind::Layer, &P, &cs, &cl, &lin());
        assert!(s.is_ok(), "{:?}", s.err());
    }
}
