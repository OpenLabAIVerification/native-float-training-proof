//! Separate-author oracle for the verifier refusal of a zero Smax placeholder root (R-201, F2).
//! Credit: Deepak Buddha.
//!
//! Written from sections 1 and 3 of the design note (A1GO/design_f2_refusal.txt) only: the name
//! text of section 3, the verifier call sites of section 1 (the `v_p2` per-stack arm and the exp
//! site entry) and the rule of section 3 that the refusal comes before P2 absorbs a frame. It
//! calls no checked function of the item and imports no name constant: the name is its own
//! literal. It drives the verifier entries only. Its arms run inside the 1 test of each global
//! (`full.rs` globals test, the site-queue test of `skel.rs`), so no 2nd test races on them.

use std::panic::{catch_unwind, AssertUnwindSafe};

use ark_ff::Zero;

use super::full::{full_stmt, install_sections, take_last_why, v_p2, FullIn, FullSection};
use super::{exp_stmt, install_sites, p2_ids, take_last_site_refusal, verify_exp_site, SiteProof, EXP_KIND};
use crate::fasr_next::cast_exact::{CommitId, LayerProof, LayerStmt, Root};
use crate::goldilocks::Ext as E;
use crate::hash_pcs::LigeroPcs;
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use crate::wide_exp::WideExpConfig;

/// Section 3: the refusal name.
const NAME: &str = "zero Smax placeholder root in a proof";
const ZERO: Root = [0u8; 32];
/// The id of the other tail of the note's table: any id that is not the Smax id.
const ELSE_ID: &str = "an id that is not Smax";

fn small_cfg() -> WideExpConfig {
    WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }
}

fn empty_proof() -> LayerProof<E> {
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

/// One root per P2 id of `st`, each nonzero (so an honest section), except the id `zero_at`.
fn roots_with(st: &LayerStmt, zero_at: Option<CommitId>) -> Vec<(u32, Root)> {
    p2_ids(st)
        .into_iter()
        .enumerate()
        .map(|(k, (id, c))| (id, if Some(c) == zero_at { ZERO } else { [u8::try_from(k + 1).expect("few ids"); 32] }))
        .collect()
}

fn smax_and_else(st: &LayerStmt) -> (CommitId, CommitId) {
    let ids = p2_ids(st);
    assert!(ids.iter().any(|x| x.1 == CommitId::Smax), "the exp statement has an Smax column");
    let other = ids.iter().map(|x| x.1).find(|c| *c != CommitId::Smax).expect(ELSE_ID);
    (CommitId::Smax, other)
}

fn blocks_d(ns: usize, nd: usize) -> Vec<Vec<u64>> {
    crate::resident::attn::sound::causal_blocks(ns, nd).iter().map(|&(nr, _, _)| vec![1u64; 1usize << nr]).collect()
}

/// What a run of a verifier entry left behind.
struct Run {
    /// `None`: the entry panicked (the payload text is in `panic`).
    accepted: Option<bool>,
    panic: String,
    text: Option<String>,
    transcript_moved: bool,
}

fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

fn named(r: &Run) -> bool {
    r.accepted == Some(false) && r.text.as_deref().is_some_and(|t| t.starts_with(NAME))
}

/// The refusal by name that section 3 asks for: no panic, no acceptance, no transcript touch.
fn assert_named(r: &Run, what: &str) {
    assert!(r.accepted.is_some(), "{what}: the verifier panicked instead of refusing: {}", r.panic);
    assert_eq!(r.accepted, Some(false), "{what}: accepted");
    assert!(named(r), "{what}: refused with another text: {:?}", r.text);
    assert!(!r.transcript_moved, "{what}: the refusal comes before P2 absorbs a frame");
}

/// Control: the entry gives no refusal by the name (it may refuse later by another text).
fn assert_not_named(r: &Run, what: &str) {
    assert!(!named(r), "{what}: refused by the zero-root name: {:?}", r.text);
    assert!(!r.panic.contains("placeholder root"), "{what}: the zero-root assert fired: {}", r.panic);
}

/// T1 (exp site entry, section 1 row 3): a queued exp site proof with a zero Smax root is refused
/// by the name; a zero root at another id and honest roots are not refused by it.
pub(super) fn t1_site_arms() {
    let (ns, nd, max_d) = (2usize, 2usize, 1u64 << 20);
    let cfg = small_cfg();
    let d = blocks_d(ns, nd);
    let st = exp_stmt(ns, nd, &cfg, max_d, d.clone()).expect("the exp slice statement of the small config");
    let (smax, other) = smax_and_else(&st);
    let pcs = LigeroPcs { queries: 1 };
    let claim = EvalClaim { point: vec![E::zero(); 2 * ns], value: E::zero() };
    let run = |zero_at: Option<CommitId>| -> Run {
        let site = SiteProof {
            kind: EXP_KIND,
            instance: 0,
            roots: roots_with(&st, zero_at),
            proof: empty_proof(),
            opens: Vec::new(),
            denoms: d.clone(),
        };
        install_sites(vec![site]);
        let mut t = Transcript::new(b"zero-root-oracle-site");
        let d0 = t.digest();
        let _ = take_last_site_refusal();
        let r = catch_unwind(AssertUnwindSafe(|| verify_exp_site(&pcs, 0, ns, nd, &cfg, max_d, &claim, &mut t).is_some()));
        let moved = t.digest() != d0;
        let text = take_last_site_refusal();
        match r {
            Ok(a) => Run { accepted: Some(a), panic: String::new(), text, transcript_moved: moved },
            Err(e) => Run { accepted: None, panic: panic_text(e), text, transcript_moved: moved },
        }
    };
    let z = run(Some(smax));
    assert_named(&z, "exp site, zero Smax root");
    assert!(z.text.as_deref().is_some_and(|t| t.contains("per-stack root id")), "the per-stack text: {:?}", z.text);
    assert_not_named(&run(Some(other)), "exp site, zero root at another id");
    assert_not_named(&run(None), "exp site, honest roots");
    install_sites(Vec::new());
    println!("ZERO_ROOT_ORACLE_T1_PASS entry=verify_exp_site arms=3 named=1 not_named=2");
}

/// T2 (`v_p2`, per-stack arm, section 1 row 2): an installed section whose roots carry the
/// statement's own P2 ids, with the Smax root zero, is refused by the name; the transcript is not
/// touched; a section with differing ids keeps its own refusal; controls as in T1.
pub(super) fn t2_stack_arms() {
    let (ns, nm, nd) = (2usize, 2usize, 2usize);
    let d1 = blocks_d(ns, nd);
    let fi = FullIn {
        layer: 0,
        ns,
        nm,
        nd,
        n_q: 1,
        n_kv: 1,
        n1_frac: 22,
        rope_out_frac: 22,
        v_pre_frac: 22,
        out_frac: 22,
        order: zkml_verifier::fasr_next::REQ_ORDER_NONE,
        num_fracs: vec![22],
        cfg: small_cfg(),
        max_d: 1 << 20,
        denoms: vec![d1.clone()],
        mlph: None,
        mlp_half: None,
        h_b1: None,
    };
    let st = full_stmt(&fi).expect("the full-layer statement of the small shape");
    let (smax, other) = smax_and_else(&st);
    let section = |roots: Vec<(u32, Root)>| FullSection {
        roots,
        denoms: vec![d1.clone()],
        hfracs: Vec::new(),
        proof: empty_proof(),
        opens: Vec::new(),
        c2p: None,
    };
    let run = |roots: Vec<(u32, Root)>| -> Run {
        install_sections(vec![section(roots)]);
        let mut t = Transcript::new(b"zero-root-oracle-stack");
        let d0 = t.digest();
        let _ = take_last_why();
        let r = catch_unwind(AssertUnwindSafe(|| v_p2(fi.clone(), &mut t).is_some()));
        let moved = t.digest() != d0;
        let text = take_last_why();
        match r {
            Ok(a) => Run { accepted: Some(a), panic: String::new(), text, transcript_moved: moved },
            Err(e) => Run { accepted: None, panic: panic_text(e), text, transcript_moved: moved },
        }
    };
    let z = run(roots_with(&st, Some(smax)));
    assert_named(&z, "v_p2 per-stack arm, zero Smax root");
    assert!(z.text.as_deref().is_some_and(|t| t.contains("per-stack root id")), "the per-stack text: {:?}", z.text);
    assert_not_named(&run(roots_with(&st, Some(other))), "v_p2 per-stack arm, zero root at another id");
    let honest = run(roots_with(&st, None));
    assert_not_named(&honest, "v_p2 per-stack arm, honest roots");
    assert_eq!(honest.accepted, Some(true), "v_p2 per-stack arm, honest roots: P2 runs ({:?})", honest.text);
    // The ids check of the arm comes first: a zero Smax root with 1 id dropped keeps the ids refusal.
    let mut short = roots_with(&st, Some(smax));
    let at = short.iter().position(|x| p2_ids(&st).iter().any(|y| y.0 == x.0 && y.1 == other)).expect("the other id is listed");
    short.remove(at);
    let s = run(short);
    assert_eq!(s.accepted, Some(false), "ids differ: refused");
    assert!(s.text.as_deref().is_some_and(|t| t.starts_with("phase-1 ids differ")), "ids differ keeps its name: {:?}", s.text);
    install_sections(Vec::new());
    println!("ZERO_ROOT_ORACLE_T2_PASS entry=v_p2_per_stack arms=4 named=1 not_named=2 ids_differ=1");
}
