//! **SYNTHETIC** end-to-end of the version-4 body at `PE(1, 128, 1)`, mode 0,
//! `n_g = 1`: container 8 (V-M1), `SB14`, `MR14`, `BR14`, P2, the layer
//! opening, the port claims, `O_end` and V-M4, all through the hooks of
//! [`crate::skel::v4drv`] that the port body calls, on a real `Transcript`.
//!
//! What is real: the registered layout and its roots (RPCS's KAT at the real
//! shapes, `O_end` wire 970,080 B), the 5 claims of the KAT as port claims in
//! the sink at their slots, the `V4Pins` of the auditor, the order rules and
//! every refusal. What is synthetic: the layer opening (RPCS-V's test prover,
//! small shapes, random cells, chain seeded from `t`), and there is no port
//! body (no model, no LayerV statement of 55 sites): the claim values are the
//! KAT's, not the port's. The `C_end` chain is the KAT's, so `O_end` is not
//! bound to `t`; the layer chain is, so a change of `t` is refused there.

use super::tests::{e_of, es_of, f6_of, h32, kat, kv, layer_inputs, num, stmt, SEED};
use super::*;
use crate::fasr_next::c2p_verify::gf;
use crate::fasr_next::c2p_verify::prover::{self, Cheat, Order};
use crate::fasr_next::c2p_verify::tests::{hex, statement_of, unhex};
use crate::fasr_next::c2p_verify::verify::SETTLED;
use crate::fasr_next::c2p_verify::LinTerm;
use crate::goldilocks::{ext_from_coords, Ext as PE, Goldilocks};
use crate::hash_pcs::{LigeroPcs, LigeroProofExt};
use crate::skel::v4drv::{self, EndDoor};
use crate::skel::v4port::{self, Site};
use zkml_verifier::expectation::V4Pins;

const LABEL: &[u8] = b"v4v-e2e-t";
const KAT_NAME: &str = "c2p_kat_end_open_pe128x1_m0_v1";

fn pe_of(x: gf::E) -> PE {
    let b = x.to_bytes();
    let c = |i: usize| Goldilocks::from(u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()));
    ext_from_coords([c(0), c(1), c(2)])
}

/// The producer of a slot: the port's site and layer.
fn site_of_slot(name: &str) -> (Site, Option<u32>) {
    let (base, l) = match name.rsplit_once('_') {
        Some((b, n)) if n.chars().all(|c| c.is_ascii_digit()) => (b, n.parse().ok()),
        _ => (name, None),
    };
    let site = match base {
        "unembedding" => Site::Unembed,
        "embedding" => Site::Embed,
        "x0" => Site::X0,
        "wq" => Site::Wq,
        "wo" => Site::Wo,
        "wk" => Site::Wk,
        "wv" => Site::Wv,
        "gate" => Site::Gate,
        "up" => Site::Up,
        "down" => Site::Down,
        other => panic!("no producer for slot {other}"),
    };
    (site, l)
}

type Row = std::collections::HashMap<String, String>;

struct Synth {
    st: V4Stmt,
    pins: V4Pins,
    ecs: Vec<Commitment>,
    singles: Vec<(u32, Claim)>,
    lins: Vec<LinClaim>,
    end_wire: Vec<u8>,
    want_digest: String,
    layer: (Statement, Vec<Commitment>, Vec<Vec<Claim>>, Vec<u8>),
}

fn rows(txt: &str, tag: &str) -> Vec<Row> {
    txt.lines().filter(|l| l.starts_with(tag)).map(|l| kv(l).into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()).collect()
}

fn claim_of(m: &Row) -> Claim {
    Claim { offset: m["offset"].parse().unwrap(), log_size: m["log_size"].parse().unwrap(), point: es_of(&m["point"]), value: e_of(&m["value"]) }
}

fn layer_chain(t: &[u8; 32], st: &V4Stmt) -> Blake3Chain {
    let mut h = blake3::Hasher::new();
    h.update(b"v4v-e2e/pd");
    h.update(t);
    Blake3Chain::new_versioned(4, crate::skel::full::FULL_LABEL, st.hiding.0, FIELD_GF3, h.finalize().as_bytes())
}

/// The file's content: what the prover side would write, with the layer
/// chain seeded from the same 3 `t` events the driver makes.
fn synth() -> Synth {
    let (et, eb) = kat(KAT_NAME);
    let ecs: Vec<Commitment> = rows(&et, "COMMIT ")
        .iter()
        .map(|m| Commitment { root: h32(&m["root"]), log_n: num(&m["log_n"]), log_m: num(&m["log_m"]), layer: num(&m["layer_field"]), oracle: num(&m["oracle"]), mode: num(&m["mode"]) as u8 })
        .collect();
    let mut st = stmt((1, 128, 1), 1, MODE_OPEN, Some(ecs[0].root));
    st.boundary_root = Some(ecs[1].root);
    let (mo, bo) = pe_layout(st.shape).expect("registered");
    assert_eq!(((ecs[0].log_n, ecs[0].log_m), (ecs[1].log_n, ecs[1].log_m)), (mo, bo), "KAT shapes = the registered layout");
    let rec = |kind, c: &Commitment| RootRecord { kind, root: c.root, log_n: c.log_n, log_m: c.log_m, mode: MODE_OPEN };
    let pins = V4Pins { mode: MODE_OPEN, shape: st.shape, model: rec(RootKind::Model, &ecs[0]), boundary: rec(RootKind::Boundary, &ecs[1]) };
    st.pins = Some(pins.clone());
    let singles: Vec<(u32, Claim)> = rows(&et, "SINGLE ").iter().map(|m| (ecs[m["x"].parse::<usize>().unwrap()].oracle, claim_of(m))).collect();
    let lterms = rows(&et, "LINTERM ");
    let lins: Vec<LinClaim> = rows(&et, "LINBYTES ")
        .iter()
        .map(|lb| {
            let terms: Vec<LinTerm> = lterms
                .iter()
                .filter(|m| m["rank"] == lb["rank"])
                .map(|m| LinTerm { oracle: num(&m["oracle"]), offset: m["offset"].parse().unwrap(), log_size: num(&m["log_size"]), point: es_of(&m["point"]), coef: e_of(&m["coef"]) })
                .collect();
            let raw = unhex(&lb["hex"]);
            LinClaim { terms, value: gf::E::from_bytes(&raw[raw.len() - 24..]).unwrap() }
        })
        .collect();
    let want_digest = rows(&et, "TRANSCRIPT ")[0]["final_digest"].clone();
    let mut tp = Transcript::new(LABEL);
    tp.absorb_bytes(&st.sb14());
    tp.absorb_bytes(&pins.model.bytes());
    tp.absorb_bytes(&pins.boundary.bytes());
    {
        let (f, a, m) = super::tests::rs_vecs(128, 1);
        tp.absorb_bytes(&crate::skel::v4port::rs14_record(1, 128, &f, &a, &m).expect("valid"));
    }
    let (ins, cl) = layer_inputs(0, MODE_OPEN);
    let mut ch = layer_chain(&tp.digest(), &st);
    let pr = prover::prove(&mut ch, &SETTLED, &ins, &cl, &SEED, Order::Whir, Cheat::None);
    let layer = (statement_of(&SETTLED, &pr.cs), pr.cs.clone(), pr.claims.clone(), pr.proof.clone());
    Synth { st, pins, ecs, singles, lins, end_wire: eb, want_digest, layer }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Tamper {
    None,
    /// 1 byte of the auditor's `SB14` (the weight-file hash row) differs.
    Sb14Byte,
    /// 1 byte of the `MR14` root in the proof's container.
    Mr14RootInFile,
    /// The auditor pins another model root and the container agrees.
    Mr14RootPinned,
    /// 1 byte of the `O_end` wire.
    EndWireByte,
    /// `MR14` comes with no `SB14` before it.
    NoSb14,
    /// The layer is begun and never finished.
    NoFinish,
}

/// 1 run of the body: the container is parsed, then the hooks run in the
/// order of the port body. `Ok` is the `O_end` digest.
fn run(s: &Synth, tamper: Tamper) -> Result<[u8; 32], Refused> {
    let mut st = s.st.clone();
    let mut pins = s.pins.clone();
    let (mut model, boundary) = (s.ecs[0].root, s.ecs[1].root);
    let mut wire = s.end_wire.clone();
    match tamper {
        Tamper::Sb14Byte => st.sv.sb13.as_mut().unwrap().weights_sha256[0] ^= 1,
        Tamper::Mr14RootInFile => model[5] ^= 1,
        Tamper::Mr14RootPinned => {
            model[5] ^= 1;
            pins.model.root = model;
            st.model_root = Some(model);
            st.pins = Some(pins.clone());
        }
        Tamper::EndWireByte => {
            let at = wire.len() / 2;
            wire[at] ^= 1;
        }
        _ => {}
    }
    let sec = put_f6(&f6_of(&st, vec![s.layer.3.clone()], model, boundary, None, wire));
    let mut v = V4Verifier::new(st.clone(), &sec, Doors::Kat)?;
    let entries = v.take_entries();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].c2p.as_ref().unwrap().opening.is_empty(), "the C2' wire stays with the verifier");
    v4port::force(Some(true));
    v4drv::install(v);
    let r = body(s, &st, tamper);
    v4port::force(None);
    v4drv::take();
    r
}

/// RS14 through the driver at the synthetic statement (open profile, 1x128x1).
fn rs_drv(t: &mut Transcript) -> Option<()> {
    let (f, a, m) = super::tests::rs_vecs(128, 1);
    v4drv::absorb_rs14(t, &f, &a, &m)
}

fn body(s: &Synth, st: &V4Stmt, tamper: Tamper) -> Result<[u8; 32], Refused> {
    let fail = |what: &str| v4drv::refusal().unwrap_or_else(|| Refused { site: V4Site::Input, why: format!("{what}: no refusal kept") });
    let mut t = Transcript::new(LABEL);
    if tamper != Tamper::NoSb14 {
        v4drv::absorb_sb14_with(&mut t, Some(&st.sb14())).ok_or_else(|| fail("sb14"))?;
    }
    v4drv::absorb_mr14(&mut t).ok_or_else(|| fail("mr14"))?;
    v4drv::absorb_br14(&mut t).ok_or_else(|| fail("br14"))?;
    rs_drv(&mut t).ok_or_else(|| fail("rs14"))?;
    v4drv::p2(0).ok_or_else(|| fail("p2"))?;
    v4drv::begin(0).ok_or_else(|| fail("begin"))?;
    let mut ch = layer_chain(&t.digest(), st);
    let (lst, lcs, lcl, _) = s.layer.clone();
    if tamper != Tamper::NoFinish {
        v4drv::finish_layer(0, &mut ch, &lst, &lcs, &lcl).ok_or_else(|| fail("layer"))?;
        crate::skel::full::sync_t(&mut t, &ch.digest());
    }
    // the port's claims through the sink, at their slots (P4A's map)
    let (slots_m, slots_b) = (model_slots(1), boundary_slots(128, 1).unwrap());
    let pcs = LigeroPcs { queries: 8 };
    for (oracle, c) in &s.singles {
        let slots = if *oracle == ORACLE_MODEL { &slots_m } else { &slots_b };
        let name = slots.iter().find(|x| x.offset == c.offset && x.log_size == c.log_size).map(|x| x.name.clone()).expect("a slot");
        let (site, l) = site_of_slot(&name);
        if let Some(l) = l {
            v4port::set_layer(l as usize);
        }
        let point: Vec<PE> = c.point.iter().map(|&x| pe_of(x)).collect();
        let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
        assert!(v4port::open(&pcs, site, &v4port::placeholder(), &point, pe_of(c.value), &empty, point.len(), &mut t));
    }
    for lc in &s.lins {
        v4drv::lin_claim(lc.clone()).ok_or_else(|| fail("lin"))?;
    }
    let chain = Blake3Chain::new_versioned(3, b"c2p-test", 1, FIELD_GF3, &[0; 32]);
    let door = EndDoor { p: SETTLED, shapes: pe_layout(st.shape).unwrap(), chain, want: None };
    v4drv::end_test(&mut t, door).ok_or_else(|| fail("end"))
}

fn show(r: &Result<[u8; 32], Refused>) -> String {
    match r {
        Ok(d) => format!("ACCEPT {}", &hex(d)[..16]),
        Err(e) => e.line(),
    }
}

/// The driver fails closed: no hook runs without a verifier or after the
/// first refusal, which is the one kept; the order and count rules by name.
#[test]
fn driver_hooks_fail_closed_and_keep_the_first_refusal() {
    let honest = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&honest, vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let sb = honest.sb14();
    let mut t = Transcript::new(LABEL);
    // no verifier installed
    v4drv::take();
    assert!(v4drv::absorb_mr14(&mut t).is_none());
    assert!(v4drv::refusal().unwrap().why.contains("no version-4 verifier"));
    // the 2 SB14 builders must agree; the first refusal stays
    v4drv::install(V4Verifier::new(honest.clone(), &sec, Doors::Record).unwrap());
    let mut bad = sb.clone();
    bad[3] ^= 1;
    assert!(v4drv::absorb_sb14_with(&mut t, Some(&bad)).is_none());
    assert!(v4drv::absorb_sb14_with(&mut t, None).is_none());
    assert!(v4drv::absorb_sb14_with(&mut t, Some(&sb)).is_none(), "sticky");
    let r = v4drv::refusal().unwrap();
    assert_eq!((r.site, r.why.as_str()), (V4Site::Statement, "the 2 SB14 builders differ"));
    // MR14 before SB14, P2 before BR14
    v4drv::install(V4Verifier::new(honest.clone(), &sec, Doors::Record).unwrap());
    assert!(v4drv::absorb_mr14(&mut t).is_none());
    let r = v4drv::refusal().unwrap();
    assert!(r.site == V4Site::TranscriptOrder && r.why.contains(NAME_ROOT_ORDER), "{}", r.line());
    v4drv::install(V4Verifier::new(honest.clone(), &sec, Doors::Record).unwrap());
    v4drv::absorb_sb14_with(&mut t, Some(&sb)).unwrap();
    v4drv::absorb_mr14(&mut t).unwrap();
    assert!(v4drv::p2(0).is_none(), "a challenge-bearing P2 before BR14");
    assert!(v4drv::refusal().unwrap().why.contains(NAME_ROOTS_FIRST));
    // O_end before the layer is closed
    v4drv::install(V4Verifier::new(honest.clone(), &sec, Doors::Record).unwrap());
    v4drv::absorb_sb14_with(&mut t, Some(&sb)).unwrap();
    v4drv::absorb_mr14(&mut t).unwrap();
    v4drv::absorb_br14(&mut t).unwrap();
    rs_drv(&mut t).unwrap();
    v4drv::p2(0).unwrap();
    assert!(v4drv::p2(1).is_none(), "the section has 1 layer");
    v4drv::install(V4Verifier::new(honest.clone(), &sec, Doors::Record).unwrap());
    v4drv::absorb_sb14_with(&mut t, Some(&sb)).unwrap();
    v4drv::absorb_mr14(&mut t).unwrap();
    v4drv::absorb_br14(&mut t).unwrap();
    rs_drv(&mut t).unwrap();
    v4drv::p2(0).unwrap();
    assert!(v4drv::end(&mut t).is_none());
    let r = v4drv::refusal().unwrap();
    assert!(r.site == V4Site::TranscriptOrder && r.why == NAME_NOT_CLOSED, "{}", r.line());
    v4drv::take();
    // the open-profile claim count: 7 L + 3 (P4A map), 115 at L = 16
    assert_eq!((v4drv::open_claim_count(1), v4drv::open_claim_count(16)), (10, 115));
}

/// SYNTHETIC version-4 body at `PE(1, 128, 1)` (see the module text): the
/// honest run reaches `O_end` and V-M4 and ends in the KAT's digest; 3 named
/// tampers (an `SB14` byte, an `MR14` root, an `O_end` wire byte) and the
/// head order are refused at their sites.
#[test]
#[ignore = "needs the RPCS KAT sidecars (RPCS_KAT_DIR) incl. the PE(1, 128, 1) files"]
fn synthetic_v4_1x128x1_reaches_the_end_and_refuses_3_tampers() {
    let s = synth();
    let honest = run(&s, Tamper::None);
    println!("V4V SYNTHETIC 1x128x1 mode 0 n_g 1: honest {}", show(&honest));
    let d = honest.expect("the honest synthetic run reaches O_end and V-M4");
    assert_eq!(hex(&d), s.want_digest, "the O_end digest is the KAT's");
    assert_eq!(s.singles.len(), 5);
    let mut bad = Vec::new();
    let mut check = |what: &str, r: Result<[u8; 32], Refused>, ok: &dyn Fn(&Refused) -> bool| {
        println!("V4V SYNTHETIC 1x128x1 {what}: {}", show(&r));
        if !r.as_ref().err().is_some_and(ok) {
            bad.push(what.to_string());
        }
    };
    let c2p = |e: &Refused| matches!(e.site, V4Site::C2p(_));
    check("SB14 byte (weight-file hash, byte 0)", run(&s, Tamper::Sb14Byte), &c2p);
    check("MR14 root, 1 byte in the container", run(&s, Tamper::Mr14RootInFile), &|e| e.site == V4Site::Statement && e.why == NAME_MODEL_ROOT);
    check("MR14 root, pinned and in the container", run(&s, Tamper::Mr14RootPinned), &c2p);
    check("O_end wire byte", run(&s, Tamper::EndWireByte), &c2p);
    check("MR14 before SB14", run(&s, Tamper::NoSb14), &|e| e.site == V4Site::TranscriptOrder && e.why.contains(NAME_ROOT_ORDER));
    check("layer never finished, then O_end", run(&s, Tamper::NoFinish), &|e| e.site == V4Site::TranscriptOrder && e.why == NAME_NOT_CLOSED);
    assert!(bad.is_empty(), "{bad:?}");
}

/// The port body's calls into the driver, pinned by text (a weaker check than
/// the run above, which cannot reach the port body: no honest version-4 port
/// proof exists). A call removed from the body fails here.
#[test]
fn the_port_body_calls_the_version_4_driver_in_the_spec_order() {
    let src = |p: &str| std::fs::read_to_string(format!("{}/src/{p}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (model, full, boundary) = (src("resident/model/sound.rs"), src("skel/full.rs"), src("verifier_boundary.rs"));
    let (model, full, boundary) = (model.as_str(), full.as_str(), boundary.as_str());
    // each call with its whole guard, so that a call turned off by a
    // condition (`false &&`) is not found either
    let at = |src: &str, needle: &str| src.find(needle).unwrap_or_else(|| panic!("the body no longer has: {needle}"));
    let sb14 = "if crate::skel::v4port::active() {\n        if crate::skel::v4drv::absorb_sb14(&mut t).is_none() {";
    assert!(at(boundary, sb14) > at(boundary, "Transcript::new(st::SOUND_INFERENCE_LABEL)"));
    // MR14 before P1 (the ledger absorb), BR14 first in P2, O_end last
    let mr14 = "if crate::skel::v4port::active() && crate::skel::v4drv::absorb_mr14(t).is_none() {";
    let br14 = "if crate::skel::v4port::active() && crate::skel::v4drv::absorb_br14(t).is_none() {";
    let end = "gathered && (!crate::skel::v4port::active() || crate::skel::v4drv::end(t).is_some())";
    assert!(at(model, mr14) < at(model, "let stmt_v3 = crate::stmt_v13::port_stmt_v3();"));
    assert!(at(model, br14) < at(model, "crate::skel::full::v_p2(fi, t)"));
    // E-14: RS14 right after BR14, before any layer chain is seeded
    let rs14 = "crate::skel::v4drv::absorb_rs14(t, final_rf, attn_r, mlp_rf)";
    assert!(at(model, br14) < at(model, rs14) && at(model, rs14) < at(model, "crate::skel::full::v_p2(fi, t)"));
    assert!(at(model, "crate::skel::full::mark_head();") < at(model, "let gathered = "));
    assert!(at(model, "let gathered = ") < at(model, end));
    // layer: P2, begin, finish through the driver; no version-3 opening beside it
    for needle in [
        "if super::v4port::active() && super::v4drv::p2(u32::from(fi.layer)).is_none() {",
        "if super::v4port::active() && super::v4drv::begin(l as u32).is_none() {",
        "let r = super::v4drv::finish_layer(u32::from(st.layer), &mut bc, &cst, &cms, &rcl)",
    ] {
        at(full, needle);
    }
    let fin = at(full, "let res = if super::v4port::active() {");
    assert!(at(full, "c2p_verify_any(&mut ch, &cst, &cms, &rcl, &c.opening)") > fin, "the version-3 door sits in the else arm");
}
