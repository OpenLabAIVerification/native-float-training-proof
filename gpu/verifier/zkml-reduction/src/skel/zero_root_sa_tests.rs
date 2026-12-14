//! Second-author tests T1 and T2 of the R-201 verifier refusal (item A1GO-F2):
//! the verifier refuses by the name "zero Smax placeholder root in a proof" a
//! proof whose layer carries a Smax column and a root of 32 zero bytes.
//!
//! Written from the spec text of the brief (sections 1 and 3 of the design
//! note, the interface signatures, the accepted refusal texts). The lines of
//! the check that the author saw before the commit are listed in the file
//! experiments/wp/S2/A1SA/STATE.txt (L-117). Credit: Deepak Buddha.
//!
//! Both entries are called as arms from the 1 existing test of each
//! process-wide global, so no `#[test]` lives here:
//! - [`t1`] from `skel::tests::the_exp_denoms_are_found_behind_the_heads_requant_site`
//!   (the site queue);
//! - [`t2`] from `skel::full::tests::a_late_p2_is_refused_on_the_port_transcript`
//!   (the installed sections).
//! Field: the arms need GF(p^3) only through the build (field_k3, CPU).

use super::*;
use crate::privacy_profile::ProfileOverride;
use crate::wide_exp::WideExpConfig;
use ark_ff::Zero;

/// The refusal name of the spec text (own literal, not the crate constant).
const NAME: &str = "zero Smax placeholder root in a proof";
const ZERO: Root = [0u8; 32];
const NS: usize = 2;
const ND: usize = 2;
const MAX_D: u64 = 1 << 20;
/// Arm counts of the 2 entries as a function of `o`, the number of P2 ids that
/// are not Smax: a loop that runs 0 times or a skipped branch changes the
/// count, and the entry then fails (L-102).
fn t1_arms(o: usize) -> u32 {
    69 + 3 * o as u32
}
fn t2_arms(o: usize) -> u32 {
    19 + 2 * o as u32
}

fn cfg() -> WideExpConfig {
    WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }
}

/// `D_b[r] = 1` per row of every block of the causal cover (1 head).
fn one_head_denoms() -> Vec<Vec<u64>> {
    crate::resident::attn::sound::causal_blocks(NS, ND).iter().map(|&(nrv, _, _)| vec![1u64; 1usize << nrv]).collect()
}

fn empty_layer_proof() -> LayerProof<E> {
    LayerProof {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    }
}

/// Distinct nonzero roots, 1 per P2 id.
fn honest_roots(ids: &[(u32, CommitId)]) -> Vec<(u32, Root)> {
    ids.iter().enumerate().map(|(i, x)| (x.0, [0x40 + i as u8; 32])).collect()
}

/// `rs` with the root of id `at` set to 32 zero bytes.
fn zero_at(at: u32, rs: &[(u32, Root)]) -> Vec<(u32, Root)> {
    rs.iter().map(|&(i, r)| (i, if i == at { ZERO } else { r })).collect()
}

fn smax_id(ids: &[(u32, CommitId)]) -> u32 {
    let hits: Vec<u32> = ids.iter().filter(|x| x.1 == CommitId::Smax).map(|x| x.0).collect();
    assert_eq!(hits.len(), 1, "ZERO_ROOT_SA setup: exactly 1 Smax column in the P2 layout");
    assert_ne!(hits[0], u32::MAX, "ZERO_ROOT_SA setup: the statement screen gave real ids (u32::MAX is the filler)");
    hits[0]
}

/// The ids of a statement are distinct and there are enough of them for the
/// "other id" controls to run.
fn check_ids(ids: &[(u32, CommitId)], min: usize) {
    assert!(ids.len() >= min, "ZERO_ROOT_SA setup: {} ids, want at least {min}", ids.len());
    let mut s: Vec<u32> = ids.iter().map(|x| x.0).collect();
    s.sort_unstable();
    s.dedup();
    assert_eq!(s.len(), ids.len(), "ZERO_ROOT_SA setup: ids are distinct");
}

#[derive(Default)]
struct Arms(u32);

impl Arms {
    fn hit(&mut self) {
        self.0 += 1;
    }
}

/// A byte pattern that is not 32 zero bytes: 1 byte set, the rest 0.
fn near_zero(at: usize) -> Root {
    let mut r = ZERO;
    r[at] = 1;
    r
}

// ---------------------------------------------------------------- T1

/// T1: the 2 checked functions as tables, then the same refusal at the entry
/// of `verify_exp_site` (queued site, zero Smax root).
pub(super) fn t1() {
    let mut n = Arms::default();
    let st = exp_stmt(NS, ND, &cfg(), MAX_D, one_head_denoms()).expect("ZERO_ROOT_SA_T1 setup: exp slice statement");
    let ids = p2_ids(&st);
    check_ids(&ids, 3);
    let sid = smax_id(&ids);
    let honest = honest_roots(&ids);
    assert!(honest.iter().all(|x| x.1 != ZERO));

    // The crate constant is the name of the spec text.
    assert_eq!(NAME_ZERO_SMAX_ROOT, NAME, "ZERO_ROOT_SA_T1: refusal name");
    n.hit();

    // ---- per-stack function: zero_smax_root_refusal(st, roots)
    assert_eq!(zero_smax_root_refusal(&st, &honest), Ok(()), "ZERO_ROOT_SA_T1: honest roots are accepted");
    n.hit();
    let e = zero_smax_root_refusal(&st, &zero_at(sid, &honest)).expect_err("ZERO_ROOT_SA_T1: zero Smax root is refused");
    assert!(e.starts_with(NAME), "ZERO_ROOT_SA_T1: refusal starts with the name: {e}");
    n.hit();
    let sfx = format!("{NAME}: per-stack root id ");
    assert!(e.starts_with(&sfx), "ZERO_ROOT_SA_T1: per-stack suffix: {e}");
    n.hit();
    assert!(e.contains(&sid.to_string()) || e.contains(&format!("{sid:#x}")), "ZERO_ROOT_SA_T1: the text names the id {sid}: {e}");
    n.hit();
    // every other id: a zero root there is not this refusal
    let others: Vec<u32> = ids.iter().map(|x| x.0).filter(|&i| i != sid).collect();
    assert!(others.len() >= 2, "ZERO_ROOT_SA_T1 setup: other ids exist");
    for &o in &others {
        assert_eq!(zero_smax_root_refusal(&st, &zero_at(o, &honest)), Ok(()), "ZERO_ROOT_SA_T1: zero at id {o} is not Smax");
        n.hit();
    }
    // every root zero: Smax is among them
    let all_zero: Vec<(u32, Root)> = ids.iter().map(|x| (x.0, ZERO)).collect();
    let e = zero_smax_root_refusal(&st, &all_zero).expect_err("ZERO_ROOT_SA_T1: all roots zero");
    assert!(e.starts_with(NAME), "ZERO_ROOT_SA_T1: {e}");
    n.hit();
    // the refusal reads the id, not the position
    let mut rev = zero_at(sid, &honest);
    rev.reverse();
    let pos = |v: &[(u32, Root)]| v.iter().position(|x| x.0 == sid);
    assert_ne!(pos(&rev), pos(&honest), "ZERO_ROOT_SA_T1 setup: the reversal moves the Smax entry");
    let e = zero_smax_root_refusal(&st, &rev).expect_err("ZERO_ROOT_SA_T1: zero Smax root in reverse order");
    assert!(e.starts_with(NAME), "ZERO_ROOT_SA_T1: {e}");
    n.hit();
    // only 32 zero bytes are refused: 1 set byte at any position is an honest-looking root
    for b in 0..32 {
        let mut rs = honest.clone();
        rs.iter_mut().filter(|x| x.0 == sid).for_each(|x| x.1 = near_zero(b));
        assert_eq!(zero_smax_root_refusal(&st, &rs), Ok(()), "ZERO_ROOT_SA_T1: Smax root with byte {b} set is not zero");
        n.hit();
    }
    // a zero root at an id outside the layout is no Smax root
    let mut off = honest.clone();
    off.push((0x00DE_AD00, ZERO));
    assert_eq!(zero_smax_root_refusal(&st, &off), Ok(()), "ZERO_ROOT_SA_T1: zero at an id of no commitment");
    n.hit();
    // a statement with no Smax column (no exp unit): a zero root is not refused
    let cs = cast_stmt(cast_kind::N1_WIDE, 0, 18, 22).expect("ZERO_ROOT_SA_T1 setup: cast slice statement");
    let cids = p2_ids(&cs);
    check_ids(&cids, 2);
    assert!(cs.exp.is_none() && cids.iter().all(|x| x.1 != CommitId::Smax), "ZERO_ROOT_SA_T1 setup: no Smax column");
    let chonest = honest_roots(&cids);
    for rs in [chonest.clone(), cids.iter().map(|x| (x.0, ZERO)).collect::<Vec<_>>(), zero_at(cids[0].0, &chonest)] {
        assert_eq!(zero_smax_root_refusal(&cs, &rs), Ok(()), "ZERO_ROOT_SA_T1: no exp unit, no refusal");
        n.hit();
    }

    // ---- C2' function: zero_c2p_main_root_refusal(st, main_root)
    let mut c2 = st.clone();
    c2.c2p = true;
    for layer in [0u16, 1, 7, 15] {
        c2.layer = layer;
        assert_eq!(zero_c2p_main_root_refusal(&c2, &[0x5a; 32]), Ok(()), "ZERO_ROOT_SA_T1: honest main root, layer {layer}");
        n.hit();
        let e = zero_c2p_main_root_refusal(&c2, &ZERO).expect_err("ZERO_ROOT_SA_T1: zero main root is refused");
        assert!(e.starts_with(NAME), "ZERO_ROOT_SA_T1: C2' refusal starts with the name: {e}");
        n.hit();
        assert!(e.starts_with(&format!("{NAME}: C2' main root of layer {layer}")), "ZERO_ROOT_SA_T1: C2' suffix, layer {layer}: {e}");
        n.hit();
    }
    for b in [0usize, 7, 31] {
        assert_eq!(zero_c2p_main_root_refusal(&c2, &near_zero(b)), Ok(()), "ZERO_ROOT_SA_T1: main root with byte {b} set is not zero");
        n.hit();
    }
    let mut cc = cs.clone();
    cc.c2p = true;
    cc.layer = 3;
    for r in [ZERO, [0x5a; 32]] {
        assert_eq!(zero_c2p_main_root_refusal(&cc, &r), Ok(()), "ZERO_ROOT_SA_T1: C2' statement with no Smax column");
        n.hit();
    }

    // ---- verify_exp_site: the refusal at the entry of the site verifier
    site_arms(&mut n, &st, &ids, sid, &honest);

    assert_eq!(n.0, t1_arms(others.len()), "ZERO_ROOT_SA_T1: arm count (a skipped arm or an empty loop)");
    println!("ZERO_ROOT_SA_T1_PASS arms={}", n.0);
}

/// The text of an earlier refusal of `verify_exp_site` (before the check).
fn early_site_refusal(m: &str) -> bool {
    m.starts_with("no site proof queued") || m.starts_with("no slice statement") || m.starts_with("claim arity") || m.starts_with("phase-1 ids")
}

fn site_arms(n: &mut Arms, st: &LayerStmt, ids: &[(u32, CommitId)], sid: u32, honest: &[(u32, Root)]) {
    let _p = ProfileOverride::on(zkml_verifier::profile::Profile::Open);
    let pcs = LigeroPcs { queries: 1 };
    let claim = EvalClaim { point: vec![E::zero(); 2 * NS], value: E::zero() };
    let wcfg = cfg();
    assert!(st.exp.is_some());
    // 1 queued exp site; returns (outcome, digest before, digest after, captured text)
    let run = |roots: Vec<(u32, Root)>| {
        install_sites(vec![SiteProof {
            kind: EXP_KIND,
            instance: 0,
            roots,
            proof: empty_layer_proof(),
            opens: Vec::new(),
            denoms: one_head_denoms(),
        }]);
        let _ = take_last_site_refusal();
        let mut t = Transcript::new(b"zero-root-sa/exp-site");
        let d0 = t.digest();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| verify_exp_site(&pcs, 0, NS, ND, &wcfg, MAX_D, &claim, &mut t)));
        (r, d0, t.digest(), take_last_site_refusal())
    };
    // zero Smax root: None, transcript untouched, refused by name
    let (r, d0, d1, why) = run(zero_at(sid, honest));
    let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T1: verify_exp_site panicked on a zero Smax root (a proof must give a refusal)"));
    assert!(r.is_none(), "ZERO_ROOT_SA_T1: verify_exp_site refuses a zero Smax root");
    n.hit();
    assert_eq!(d0, d1, "ZERO_ROOT_SA_T1: the refusal comes before the P2 frames are absorbed");
    n.hit();
    let why = why.expect("ZERO_ROOT_SA_T1: a refusal text is captured");
    assert!(why.starts_with(NAME), "ZERO_ROOT_SA_T1: site refusal starts with the name: {why}");
    n.hit();
    assert!(why.starts_with(&format!("{NAME}: per-stack root id ")), "ZERO_ROOT_SA_T1: site suffix: {why}");
    n.hit();
    // controls: honest roots and a zero root at another id are not refused by the name; each
    // ends in a later refusal of the empty proof (a text is captured, none of the early ones). The
    // site verifier does not move `t` before that refusal, so no digest check is made here.
    let mut cases = vec![("honest roots".to_string(), honest.to_vec())];
    cases.extend(ids.iter().filter(|x| x.0 != sid).map(|x| (format!("zero at id {}", x.0), zero_at(x.0, honest))));
    assert!(cases.len() >= 3, "ZERO_ROOT_SA_T1 setup: controls exist");
    for (label, roots) in cases {
        // a later panic on the empty proof is not this check: only the refusal text and the digest are read
        let (_r, _d0, _d1, why) = run(roots);
        assert!(why.as_deref().map_or(true, |m| !m.starts_with(NAME)), "ZERO_ROOT_SA_T1: {label} is not refused by the name: {why:?}");
        n.hit();
        assert!(why.as_deref().map_or(true, |m| !early_site_refusal(m)), "ZERO_ROOT_SA_T1: {label} went past the early screens: {why:?}");
        n.hit();
    }
    // a zero Smax root under ids that differ from the statement's: the earlier ids refusal stays
    let mut bad = zero_at(sid, honest);
    bad[0].0 += 1000;
    let (r, d0, d1, why) = run(bad);
    let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T1: verify_exp_site panicked on wrong ids"));
    assert!(r.is_none() && d0 == d1, "ZERO_ROOT_SA_T1: wrong ids are refused, transcript untouched");
    n.hit();
    let why = why.expect("ZERO_ROOT_SA_T1: text of the ids refusal");
    assert!(why.starts_with("phase-1 ids") && !why.starts_with(NAME), "ZERO_ROOT_SA_T1: the ids refusal keeps its place: {why}");
    n.hit();
    install_sites(Vec::new());
    assert!(sites_drained(), "ZERO_ROOT_SA_T1: the site queue is left empty");
    n.hit();
}

// ---------------------------------------------------------------- T2

/// T2: `v_p2` on an installed per-stack section.
pub(super) fn t2() {
    use super::full::{full_done, full_stmt, install_sections, take_last_why, v_p2, FullIn, FullSection};
    let mut n = Arms::default();
    let _p = ProfileOverride::on(zkml_verifier::profile::Profile::Open);
    let fi = FullIn {
        layer: 0,
        ns: NS,
        nm: 2,
        nd: ND,
        n_q: 1,
        n_kv: 1,
        n1_frac: 22,
        rope_out_frac: 22,
        v_pre_frac: 22,
        out_frac: 22,
        order: zkml_verifier::fasr_next::REQ_ORDER_NONE,
        num_fracs: vec![22],
        cfg: cfg(),
        max_d: MAX_D,
        denoms: vec![one_head_denoms()],
        mlph: None,
        mlp_half: None,
        h_b1: None,
    };
    let st = full_stmt(&fi).expect("ZERO_ROOT_SA_T2 setup: layer statement passes the screen");
    assert!(!st.c2p, "ZERO_ROOT_SA_T2 setup: the per-stack design (no adopted C2')");
    let ids = p2_ids(&st);
    check_ids(&ids, 4);
    let sid = smax_id(&ids);
    let honest = honest_roots(&ids);
    let section = |roots: Vec<(u32, Root)>| FullSection {
        roots,
        denoms: fi.denoms.clone(),
        hfracs: Vec::new(),
        proof: empty_layer_proof(),
        opens: Vec::new(),
        c2p: None,
    };
    // 1 call on a fresh installed section: (outcome, digest before, digest after, captured text)
    let call = |roots: Vec<(u32, Root)>| {
        install_sections(vec![section(roots)]);
        let _ = take_last_why();
        let mut t = Transcript::new(b"zero-root-sa/v_p2");
        let d0 = t.digest();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| v_p2(fi.clone(), &mut t)));
        (r, d0, t.digest(), take_last_why())
    };
    let name_pfx = format!("{NAME}: per-stack root id ");

    // zero Smax root: None, no panic, transcript untouched, refused by name
    let (r, d0, d1, why) = call(zero_at(sid, &honest));
    let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T2: v_p2 panicked on a zero Smax root (a proof must give a refusal)"));
    assert!(r.is_none(), "ZERO_ROOT_SA_T2: v_p2 refuses a zero Smax root");
    n.hit();
    assert_eq!(d0, d1, "ZERO_ROOT_SA_T2: the refusal comes before the P2 frames are absorbed");
    n.hit();
    let why = why.expect("ZERO_ROOT_SA_T2: a refusal text is captured");
    assert!(why.starts_with(NAME), "ZERO_ROOT_SA_T2: refusal starts with the name: {why}");
    n.hit();
    assert!(why.starts_with(&name_pfx), "ZERO_ROOT_SA_T2: per-stack suffix: {why}");
    n.hit();
    assert!(why.contains(&sid.to_string()) || why.contains(&format!("{sid:#x}")), "ZERO_ROOT_SA_T2: the text names the id {sid}: {why}");
    n.hit();
    assert!(!full_done(), "ZERO_ROOT_SA_T2: a refused layer is never done");
    n.hit();

    // control: honest roots are accepted; the P2 frames move the transcript
    let (r, d0, d1, why) = call(honest.clone());
    let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T2: v_p2 panicked on honest roots"));
    assert_eq!(r, Some(()), "ZERO_ROOT_SA_T2: honest roots are accepted (refusal text {why:?})");
    n.hit();
    assert_ne!(d0, d1, "ZERO_ROOT_SA_T2: the accepted P2 absorbed its frames");
    n.hit();
    assert!(why.as_deref().map_or(true, |m| !m.starts_with(NAME)), "ZERO_ROOT_SA_T2: honest roots are not refused by the name: {why:?}");
    n.hit();

    // control: a zero root at any other id is not refused by the name
    let others: Vec<u32> = ids.iter().map(|x| x.0).filter(|&i| i != sid).collect();
    assert!(others.len() >= 3, "ZERO_ROOT_SA_T2 setup: other ids exist");
    for &o in &others {
        let (r, d0, d1, why) = call(zero_at(o, &honest));
        let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T2: v_p2 panicked on a zero root at id {o}"));
        assert!(why.as_deref().map_or(true, |m| !m.starts_with(NAME)), "ZERO_ROOT_SA_T2: zero at id {o} is not refused by the name: {why:?}");
        n.hit();
        assert!(r == Some(()) && d0 != d1, "ZERO_ROOT_SA_T2: zero at id {o} goes through the same P2 as honest roots: {why:?}");
        n.hit();
    }

    // control: ids that differ from the statement's keep their earlier refusal, also with a zero Smax root
    let wrong_ids = |mut rs: Vec<(u32, Root)>, at: usize| {
        rs[at].0 += 1000;
        rs
    };
    let at_smax = ids.iter().position(|x| x.0 == sid).expect("Smax in the layout");
    let at_other = ids.iter().position(|x| x.0 != sid).expect("another id");
    for (label, roots) in [
        ("zero Smax, Smax id altered", wrong_ids(zero_at(sid, &honest), at_smax)),
        ("zero Smax, another id altered", wrong_ids(zero_at(sid, &honest), at_other)),
        ("honest, another id altered", wrong_ids(honest.clone(), at_other)),
    ] {
        let (r, d0, d1, why) = call(roots);
        let r = r.unwrap_or_else(|_| panic!("ZERO_ROOT_SA_T2: v_p2 panicked ({label})"));
        assert!(r.is_none() && d0 == d1, "ZERO_ROOT_SA_T2: {label}: refused, transcript untouched");
        n.hit();
        let why = why.expect("ZERO_ROOT_SA_T2: text of the ids refusal");
        assert!(why.starts_with("phase-1 ids differ"), "ZERO_ROOT_SA_T2: {label}: the ids refusal keeps its place: {why}");
        n.hit();
        assert!(!why.starts_with(NAME), "ZERO_ROOT_SA_T2: {label}: not the zero-root refusal: {why}");
        n.hit();
    }

    // leave the globals empty for the next arm of the test
    install_sections(Vec::new());
    assert!(!full_done(), "ZERO_ROOT_SA_T2: 0 layers is never done");
    n.hit();
    let _ = take_last_why();

    assert_eq!(n.0, t2_arms(others.len()), "ZERO_ROOT_SA_T2: arm count (a skipped arm or an empty loop)");
    println!("ZERO_ROOT_SA_T2_PASS arms={}", n.0);
}
