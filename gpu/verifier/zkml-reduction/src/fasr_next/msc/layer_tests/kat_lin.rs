//! Reads the MREF2 lin KAT (DEV, not of record) against the verifier of
//! record: byte-equal claims, T2 bytes and hash, order, gamma classes, and
//! each refusal site on a KAT claim with its kill, at both openings.

use super::*;
use crate::fasr_next::c2p_verify::gf::{E, F};
use crate::fasr_next::c2p_verify::verify as vf;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::{clear_reject, last_reject, mutate};
use sha2::{Digest, Sha256};

type C = Gl3;

const RAW: &str = include_str!("kat_mref2_lin_v1.txt");
const FILE_SHA: &str = "b760d0288706817518d315cf456fc53d40090995cee8e2fcc7ffee144fd170f1";
const BODY_SHA: &str = "dbeeaf9107413e1d928787002fe823a33ebafbb6e72cbace51defc9fd87ee0fe";

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0);
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn rows(tag: &str) -> Vec<Vec<&'static str>> {
    RAW.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(' ').collect::<Vec<_>>()).filter(|t| t[0] == tag).collect()
}

struct Rd<'a>(&'a [u8], usize);
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.0.get(self.1..self.1 + n)?;
        self.1 += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn c(&mut self) -> Option<C> {
        let l: Vec<B> = self.take(24)?.chunks_exact(8).map(|x| B::from(u64::from_le_bytes(x.try_into().unwrap()))).collect();
        C::from_coords(&l)
    }
    fn e(&mut self) -> Option<E> {
        E::from_bytes(self.take(24)?)
    }
}

fn dec(b: &[u8]) -> Option<LinClaim<C>> {
    let mut r = Rd(b, 0);
    let n = r.u32()?;
    let mut terms = Vec::new();
    for _ in 0..n {
        let (oracle, offset, log_size) = (r.u32()?, r.u64()?, r.u32()?);
        let point = (0..log_size).map(|_| r.c()).collect::<Option<Vec<_>>>()?;
        terms.push(LinTerm { oracle, offset, log_size, point, coef: r.c()? });
    }
    let value = r.c()?;
    (r.1 == b.len()).then_some(LinClaim { terms, value })
}

fn dec_vf(b: &[u8]) -> Option<vf::LinClaim> {
    let mut r = Rd(b, 0);
    let n = r.u32()?;
    let mut terms = Vec::new();
    for _ in 0..n {
        let (oracle, offset, log_size) = (r.u32()?, r.u64()?, r.u32()?);
        let point = (0..log_size).map(|_| r.e()).collect::<Option<Vec<_>>>()?;
        terms.push(vf::LinTerm { oracle, offset, log_size, point, coef: r.e()? });
    }
    let value = r.e()?;
    (r.1 == b.len()).then_some(vf::LinClaim { terms, value })
}

/// (name, bytes, sha256 hex) of each CLAIM row, in file order.
fn claims() -> Vec<(&'static str, Vec<u8>, &'static str)> {
    rows("CLAIM").iter().map(|t| (t[1], unhex(t[2]), t[3])).collect()
}

fn file_order() -> Vec<LinClaim<C>> {
    claims().iter().map(|c| dec(&c.1).unwrap()).collect()
}

fn sorted_list() -> Vec<LinClaim<C>> {
    let mut v = file_order();
    v.sort_by_key(|c| c.encode());
    v
}

#[test]
fn kat_file_and_body_are_the_pinned_ones_and_hold_18_vectors() {
    assert_eq!(sha(RAW.as_bytes()), FILE_SHA);
    let body: String = RAW.lines().filter(|l| !l.starts_with('#')).map(|l| format!("{l}\n")).collect();
    assert_eq!(sha(body.as_bytes()), BODY_SHA);
    assert_eq!(body.lines().count(), 18);
    assert!(RAW.lines().any(|l| l == "# COUNT 18"));
}

#[test]
fn kat_claims_reencode_byte_equal_in_both_encoders() {
    let cs = claims();
    assert_eq!(cs.len(), 3, "nonzero count");
    for (name, bytes, h) in &cs {
        assert_eq!(&sha(bytes), h, "{name} sha");
        let m = dec(bytes).unwrap_or_else(|| panic!("{name} decodes"));
        assert_eq!(&m.encode(), bytes, "{name} msc encode (terms as stored)");
        assert_eq!(&m.canonical().encode(), bytes, "{name} stored terms are sorted");
        assert_eq!(&dec_vf(bytes).unwrap().bytes(), bytes, "{name} wire encode");
    }
    // control: 1 flipped byte decodes but differs
    let mut bad = cs[0].1.clone();
    bad[40] ^= 1;
    assert_ne!(dec(&bad).map(|m| m.encode()), Some(cs[0].1.clone()));
}

#[test]
fn kat_sorted_order_is_the_verifiers_and_file_order_is_refused() {
    let cs = claims();
    let wire: Vec<vf::LinClaim> = cs.iter().map(|c| dec_vf(&c.1).unwrap()).collect();
    let canon = vf::canonical_lin(&wire);
    let want: Vec<&str> = rows("SORTED_CLAIMS")[0][1].split(',').collect();
    assert_eq!(want.len(), 3);
    let got: Vec<String> = canon.iter().map(|c| sha(&c.bytes())[..12].to_string()).collect();
    assert_eq!(got, want);
    assert_eq!(check_forms_in(OpeningKind::End, &sorted_list()), Some(()), "honest ACCEPT");
    clear_reject();
    assert_eq!(check_forms_in(OpeningKind::End, &file_order()), None, "file order is not sorted");
    assert_eq!(last_reject(), Some(Site::LinOrder));
    let _k = mutate(Site::LinOrder);
    assert_eq!(check_forms_in(OpeningKind::End, &file_order()), Some(()), "kill");
}

#[test]
fn kat_t2_empty_is_u32_0() {
    let want_empty = unhex(rows("T2_EMPTY")[0][1]);
    assert_eq!(want_empty, vec![0, 0, 0, 0]);
    assert_eq!(vf::t2_sections(&[], &[], false, 0, Some(&[])), want_empty);
}

/// OPEN FINDING (MREF2 KAT): T2_THREE = sha256(u32 3 ++ claims) holds when the
/// claims run off1, two_terms, off256 (descending bytes). Spec 11.6 (b) and the
/// KAT's own SORTED_CLAIMS say ascending: off256, two_terms, off1. The test
/// pins both facts, so a corrected KAT fails here and the test is then edited.
#[test]
fn kat_t2_three_matches_only_the_descending_order_open_finding() {
    let want = rows("T2_THREE")[0][1];
    let wire: Vec<vf::LinClaim> = claims().iter().map(|c| dec_vf(&c.1).unwrap()).collect();
    let mut asc = vf::canonical_lin(&wire);
    assert_eq!(asc.len(), 3);
    let t2 = |l: &[vf::LinClaim]| sha(&vf::t2_sections(&[], &[], false, 0, Some(l)));
    assert_ne!(t2(&asc), want, "spec order is not the KAT hash");
    asc.reverse();
    assert_eq!(t2(&asc), want, "descending order is the KAT hash");
}

#[test]
fn kat_refuse_names_3_of_6_equal_site_names() {
    let names: Vec<&str> = rows("REFUSE").iter().map(|t| t[1]).collect();
    assert_eq!(names, ["LinFewTerms", "LinRepeat", "LinOnMask", "LinOracle", "LinPoint", "PadSlot"]);
    let mine = [Site::LinFewTerms, Site::LinRepeat, Site::LinOnMask].map(|s| format!("{s:?}"));
    assert_eq!(mine, names[..3]);
}

/// The KAT claim `two_terms` with oracles mapped by `f`, canonical.
fn two_terms(f: impl Fn(u32) -> u32) -> LinClaim<C> {
    let mut c = dec(&claims()[0].1).unwrap();
    for t in &mut c.terms {
        t.oracle = f(t.oracle);
    }
    c.canonical()
}

fn lay(o: u32) -> u32 {
    match o {
        5 => 1,
        6 => 2,
        x => x,
    }
}

fn paired(kind: OpeningKind, honest: LinClaim<C>, bad: LinClaim<C>, site: Site, killable: bool) {
    assert_eq!(check_forms_in(kind, &[honest]), Some(()), "honest twin");
    clear_reject();
    assert_eq!(check_forms_in(kind, &[bad.clone()]), None, "{site:?} refuses");
    assert_eq!(last_reject(), Some(site));
    if killable {
        let _k = mutate(site);
        assert_eq!(check_forms_in(kind, &[bad]), Some(()), "kill {site:?}");
    }
}

fn forged(base: &LinClaim<C>, mask: u32) -> Vec<(Site, LinClaim<C>, bool)> {
    let mut few = base.clone();
    few.terms.pop();
    let mut rep = base.clone();
    rep.terms[1] = rep.terms[0].clone();
    let mut onm = base.clone();
    onm.terms[1].oracle = mask;
    let mut out_of_set = base.clone();
    out_of_set.terms[1].oracle = 99;
    vec![
        (Site::LinFewTerms, few, true),
        (Site::LinRepeat, rep, true),
        (Site::LinOnMask, onm.canonical(), true),
        (Site::ProofShape, out_of_set.canonical(), false),
    ]
}

#[test]
fn kat_claim_forgeries_are_refused_at_the_end_opening_with_kills() {
    let base = two_terms(|o| o);
    let f = forged(&base, ORACLE_MASK);
    assert_eq!(f.len(), 4);
    for (site, bad, k) in f {
        paired(OpeningKind::End, base.clone(), bad, site, k);
    }
}

#[test]
fn kat_claim_forgeries_are_refused_at_the_layer_opening_with_kills() {
    let base = two_terms(lay);
    assert!(base.terms.iter().all(|t| (1..=3).contains(&t.oracle)));
    for (site, bad, k) in forged(&base, LAYER_ORACLE_MASK) {
        paired(OpeningKind::Layer, base.clone(), bad, site, k);
    }
    // control: the End form of the same claim is out of the layer's oracle set
    clear_reject();
    assert_eq!(check_forms_in(OpeningKind::Layer, &[two_terms(|o| o)]), None);
    assert_eq!(last_reject(), Some(Site::ProofShape));
}

#[test]
fn kat_gamma_classes_data_then_lin_then_mask() {
    let wire: Vec<vf::LinClaim> = claims().iter().map(|c| dec_vf(&c.1).unwrap()).collect();
    let canon = vf::canonical_lin(&wire);
    let v = |k: u64| E::from_base(F::from_canonical(100 + k).unwrap());
    let cl = |k: u64| vf::Claim { offset: 0, log_size: 0, point: vec![], value: v(k) };
    // 3 commitments, data claims 2 + 2 + 1, then the mask commitment at 3 with 3 claims
    let claims_v = vec![vec![cl(0), cl(1)], vec![cl(2), cl(3)], vec![cl(4)], vec![cl(7), cl(8), cl(9)]];
    let lin: Vec<(Vec<(usize, &vf::LinTerm)>, E)> =
        canon[..2].iter().enumerate().map(|(i, c)| (c.terms.iter().map(|t| (0, t)).collect(), v(5 + i as u64))).collect();
    let (slots, values) = vf::batch_of(&claims_v, &lin, Some(3));
    assert_eq!(values, (0..10).map(v).collect::<Vec<_>>(), "T2 order is the gamma power order");
    assert_eq!(slots.len(), 5 + 4 + 3);
    let classes: Vec<String> = [(0, 5), (5, 7), (7, 10)]
        .iter()
        .map(|&(a, b)| (a..b).map(|i| i.to_string()).collect::<Vec<_>>().join(","))
        .collect();
    assert_eq!(classes.join(";"), rows("GAMMA")[0][1]);
}
