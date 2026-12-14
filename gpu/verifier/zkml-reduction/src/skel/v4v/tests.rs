//! The version-4 entry: statement screen, container 8 (V-M1), the head order on
//! `t`, the composed layer openings with group ends, `Lambda` and `O_end`.
//! Proofs come from RPCS-V's test prover (a separate author from this
//! composition) or from RPCS's KAT bytes (ignored tests, files outside the
//! tree). Every forgery asserts its site; a kill shows the check is needed.

use super::*;
use crate::fasr_next::c2p_verify::gf::{E, F};
use crate::fasr_next::c2p_verify::prover::{self, Cheat, ClaimIn, CommitIn, GCheat, LinTermIn, Order, Pre};
use crate::fasr_next::c2p_verify::tests::{hex, statement_of, unhex};
use crate::fasr_next::c2p_verify::verify::{kill as ckill, pad_coeffs, pad_coeffs_of, Rule, SETTLED};
use crate::fasr_next::c2p_verify::{pe_mode7_ok, pe_registered, LinTerm, NAME_PE_MODE7};
use crate::fasr_next::fs::Tag;
use crate::skel::full::C2pPart;
use zkml_verifier::statement_v13::{StatementBlock13, GRID_OCP448, LD_C2P, LD_FULL, TIE_EVEN};

pub(super) const SEED: [u8; 32] = [7u8; 32];
pub(super) const MODEL_T: (u32, u32) = (21, 1);
pub(super) const BOUND_T: (u32, u32) = (15, 3);

fn block() -> StatementBlock13 {
    StatementBlock13 {
        fp8_grid: GRID_OCP448,
        fp8_tie: TIE_EVEN,
        rope_theta: 500_000.0,
        llama3: Some((32.0, 1.0, 4.0, 8192)),
        weights_sha256: [1; 32],
        tokenizer_sha256: [2; 32],
        chat_template_sha256: [3; 32],
        date_string: b"26 Jul 2024".to_vec(),
        rope_table_digest: [4; 32],
        silu_table_digest: [5; 32],
    }
}

pub(super) fn stmt(shape: (u32, u32, u32), n_g: u16, mode: u8, pin: Option<[u8; 32]>) -> V4Stmt {
    let hidden = mode == MODE_H1K3E;
    let mut b = block();
    if hidden {
        b.weights_sha256 = [0; 32];
    }
    V4Stmt {
        sv: StatementVersion { stmt_version: STMT_V14, field_id: FIELD_GL3, sb13: Some(b), n_g: Some(n_g) },
        design: Some(LayerDesign(LD_FULL | LD_C2P)),
        shape,
        mode,
        hiding: HidingPolicy(if hidden { 0x07 } else { 0 }),
        token_ids: true,
        model_root: if hidden { None } else { pin.or(Some([9; 32])) },
        boundary_root: if hidden { None } else { Some([8; 32]) },
        pins: None,
    }
}

pub(super) fn empty_layer() -> crate::fasr_next::cast_exact::LayerProof<crate::goldilocks::Ext> {
    crate::fasr_next::cast_exact::LayerProof {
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

/// A layer section; a mode-7 one carries its mask root (E-9).
fn section(opening: Vec<u8>, mode7: bool) -> FullSection {
    FullSection {
        roots: Vec::new(),
        denoms: vec![vec![vec![1, 2, 3]]],
        hfracs: Vec::new(),
        proof: empty_layer(),
        opens: Vec::new(),
        c2p: Some(C2pPart { main_root: [0; 32], mask_root: mode7.then_some([4; 32]), vals: Vec::new(), opening }),
    }
}

pub(super) fn f6_of(st: &V4Stmt, wires: Vec<Vec<u8>>, model: [u8; 32], boundary: [u8; 32], mask: Option<[u8; 32]>, end: Vec<u8>) -> F6 {
    let m7 = st.mode == MODE_H1K3E;
    F6 { n_g: st.n_g(), entries: wires.into_iter().map(|w| section(w, m7)).collect(), model_root: model, boundary_root: boundary, mask_root: mask, end_wire: end }
}

/// `t` for the tests: 1 BLAKE3 chain, every absorb under 1 tag.
struct TT(Blake3Chain, Vec<Vec<u8>>);

impl TT {
    fn new() -> Self {
        TT(Blake3Chain::new_versioned(4, b"v4v-test-t", 0, FIELD_GF3, &[0; 32]), Vec::new())
    }
}

impl TChain for TT {
    fn absorb_bytes(&mut self, b: &[u8]) {
        self.0.absorb(Tag::new(b"test/t"), b);
        self.1.push(b.to_vec());
    }
    fn digest(&self) -> [u8; 32] {
        self.0.digest()
    }
}

fn site_of(r: &Result<impl Sized, Refused>) -> Option<V4Site> {
    r.as_ref().err().map(|e| e.site.clone())
}

fn why_of(r: &Result<impl Sized, Refused>) -> String {
    r.as_ref().err().map_or_else(|| "ACCEPT".into(), |e| e.why.clone())
}

// ---- (1) the statement screen: every v1.4.4 refusal by name, before any event

#[test]
fn statement_refusals_by_name_before_any_event() {
    let sec = put_f6(&f6_of(&stmt((1, 128, 1), 1, MODE_OPEN, None), vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let honest = stmt((1, 128, 1), 1, MODE_OPEN, None);
    assert!(V4Verifier::new(honest.clone(), &sec, Doors::Record).is_ok(), "honest twin");
    let mut cases: Vec<(&str, V4Stmt, &str)> = Vec::new();
    let mut v2 = honest.clone();
    v2.sv = StatementVersion::v125();
    cases.push(("version 2", v2, NAME_V2_RETIRED));
    let mut v3 = honest.clone();
    v3.sv = StatementVersion { stmt_version: 3, field_id: FIELD_GL3, sb13: Some(block()), n_g: None };
    cases.push(("version 3", v3, "does not take the version-4 entry"));
    let mut d8 = honest.clone();
    d8.design = Some(LayerDesign(LD_FULL));
    cases.push(("design 0x08", d8, s14::NAME_LAYER_DESIGN));
    let mut port = honest.clone();
    port.design = None;
    cases.push(("port design", port, s14::NAME_LAYER_DESIGN));
    let mut pp = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    pp.token_ids = false;
    cases.push(("private prompt", pp, s14::NAME_PRIVATE_PROMPT));
    cases.push(("L = 257", stmt((1, 128, 257), 1, MODE_OPEN, None), s14::NAME_LAYER_INDEX));
    cases.push(("n_g 3 of 16", stmt((1, 128, 16), 3, MODE_OPEN, None), s14::NAME_SCHEDULE));
    for n_g in [1u16, 2, 4, 8, 16] {
        cases.push(("mode 3", stmt((1, 128, 16), n_g, 3, None), s14::NAME_MODE_3));
        cases.push(("mode 1", stmt((1, 128, 16), n_g, 1, None), s14::NAME_MODE_1));
    }
    let mut wh = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    wh.sv.sb13.as_mut().unwrap().weights_sha256[31] = 1;
    cases.push(("weight hash, private weights", wh, NAME_WEIGHT_HASH));
    let mut m7open = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    m7open.hiding = HidingPolicy(0);
    cases.push(("mode 7, weights clear", m7open, NAME_PROFILE_MODE));
    let mut nopin = honest.clone();
    nopin.model_root = None;
    cases.push(("mode 0, no pin", nopin, NAME_NO_PIN));
    // L = 0 can have no schedule (1 <= n_g <= L): the schedule screen names it first.
    cases.push(("PE(1, 4096, 0)", stmt((1, 4096, 0), 1, MODE_OPEN, None), s14::NAME_SCHEDULE));
    for (what, shape) in [
        ("PE(1, 4096, 17)", (1, 4096, 17)),
        ("PE(1, 64, 1)", (1, 64, 1)),
        ("PE(2, 4096, 1)", (2, 4096, 1)),
        ("PE(1, 128, 5)", (1, 128, 5)),
    ] {
        cases.push((what, stmt(shape, 1, MODE_OPEN, None), NAME_LAYOUT));
    }
    let mut gl2 = honest.clone();
    gl2.sv.field_id = zkml_verifier::statement_v13::FIELD_GL2;
    cases.push(("GF(p^2)", gl2, "legal pair"));
    let mut fails = Vec::new();
    for (what, st, name) in cases {
        let r = V4Verifier::new(st, &sec, Doors::Record).map(|_| ());
        println!("V4V screen {what}: {}", why_of(&r));
        if site_of(&r) != Some(V4Site::Statement) || !why_of(&r).contains(name) {
            fails.push(what);
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// Spec 11.1 (v1.4.5): at version 4 the policy byte is 0x00 (open) or 0x07
/// (private weights, prompt and activations); every other byte is refused by
/// name before any event, in either mode.
#[test]
fn policy_byte_other_than_00_and_07_is_refused_by_name() {
    let sec0 = put_f6(&f6_of(&stmt((1, 128, 1), 1, MODE_OPEN, None), vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let sec7 = put_f6(&f6_of(&stmt((1, 128, 1), 1, MODE_H1K3E, None), vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    for (mode, sec) in [(MODE_OPEN, &sec0), (MODE_H1K3E, &sec7)] {
        let honest = stmt((1, 128, 1), 1, mode, None);
        assert_eq!(honest.hiding.0, if mode == MODE_OPEN { 0x00 } else { 0x07 });
        assert!(V4Verifier::new(honest.clone(), sec, Doors::Record).is_ok(), "honest twin, mode {mode}");
        let mut bad = Vec::new();
        for b in 0..=255u8 {
            if b == honest.hiding.0 {
                continue;
            }
            let mut st = honest.clone();
            st.hiding = HidingPolicy(b);
            let r = V4Verifier::new(st, sec, Doors::Record).map(|_| ());
            let named = site_of(&r) == Some(V4Site::Statement) && why_of(&r).contains(s14::NAME_POLICY_BYTE);
            // 0x00 / 0x07 against the other mode is a profile mismatch, not a byte refusal
            if (b == 0x00 || b == 0x07) == named {
                bad.push(b);
            }
        }
        assert!(bad.is_empty(), "mode {mode}: bytes with a wrong verdict {bad:?}");
    }
    let mut v3 = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    v3.hiding = HidingPolicy(0x01);
    println!("V4V policy 0x01 at version 4: {}", why_of(&v3.screen().map(|_| ())));
    assert_eq!(why_of(&v3.screen().map(|_| ())), s14::NAME_POLICY_BYTE);
}

/// The auditor's `V4Pins` (11.4 (e)): the roots of both records and their
/// fields are compared before any event, by name.
#[test]
fn pins_and_boundary_root_are_refused_by_name_before_any_event() {
    use zkml_verifier::expectation::V4Pins;
    let (mo, bo) = pe_layout((1, 128, 1)).unwrap();
    let rec = |kind, root: [u8; 32], (log_n, log_m): (u32, u32), mode| RootRecord { kind, root, log_n, log_m, mode };
    let pins = V4Pins {
        mode: MODE_OPEN,
        shape: (1, 128, 1),
        model: rec(RootKind::Model, [9; 32], mo, MODE_OPEN),
        boundary: rec(RootKind::Boundary, [8; 32], bo, MODE_OPEN),
    };
    let mut honest = stmt((1, 128, 1), 1, MODE_OPEN, None);
    honest.pins = Some(pins.clone());
    let sec = |model: [u8; 32], boundary: [u8; 32]| put_f6(&f6_of(&honest, vec![vec![]], model, boundary, None, vec![]));
    assert!(V4Verifier::new(honest.clone(), &sec([9; 32], [8; 32]), Doors::Record).is_ok(), "honest twin");
    let mut cases: Vec<(&str, V4Stmt, Vec<u8>, V4Site, &str)> = Vec::new();
    cases.push(("boundary root in the container", honest.clone(), sec([9; 32], [7; 32]), V4Site::Statement, NAME_BOUNDARY_ROOT));
    cases.push(("model root in the container", honest.clone(), sec([6; 32], [8; 32]), V4Site::Statement, NAME_MODEL_ROOT));
    let mut nb = honest.clone();
    nb.boundary_root = None;
    cases.push(("no boundary pin, mode 0", nb, sec([9; 32], [8; 32]), V4Site::Statement, NAME_NO_PIN));
    let with = |f: &dyn Fn(&mut V4Pins)| {
        let mut st = honest.clone();
        let mut p = pins.clone();
        f(&mut p);
        st.pins = Some(p);
        st
    };
    cases.push(("pinned shape", with(&|p| p.shape = (1, 128, 16)), sec([9; 32], [8; 32]), V4Site::Statement, NAME_PIN_SHAPE));
    cases.push(("pinned mode", with(&|p| p.mode = MODE_H1K3E), sec([9; 32], [8; 32]), V4Site::Statement, NAME_PROFILE_MODE));
    cases.push(("MR14 log_n", with(&|p| p.model.log_n += 1), sec([9; 32], [8; 32]), V4Site::Statement, s14::NAME_ROOT_FIELDS));
    cases.push(("BR14 log_m", with(&|p| p.boundary.log_m += 1), sec([9; 32], [8; 32]), V4Site::Statement, s14::NAME_ROOT_FIELDS));
    cases.push(("BR14 mode", with(&|p| p.boundary.mode = MODE_H1K3E), sec([9; 32], [8; 32]), V4Site::Statement, s14::NAME_ROOT_FIELDS));
    let mut fails = Vec::new();
    for (what, st, sec, site, name) in cases {
        let r = V4Verifier::new(st, &sec, Doors::Record).map(|_| ());
        println!("V4V pins {what}: {}", why_of(&r));
        if site_of(&r) != Some(site) || !why_of(&r).contains(name) {
            fails.push(what);
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// Erratum 8: with private weights `SB14` row 6 is 32 zero bytes, and the
/// refusal comes before the first event on `t`; the open profile keeps row 6.
#[test]
fn erratum8_weight_hash_in_a_private_weights_statement() {
    let sec = put_f6(&f6_of(&stmt((1, 128, 1), 1, MODE_H1K3E, None), vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    let honest = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    assert_eq!(honest.sv.sb13.as_ref().unwrap().weights_sha256, [0; 32]);
    assert!(V4Verifier::new(honest.clone(), &sec, Doors::Record).is_ok(), "honest twin: 32 zero bytes");
    for byte in [0usize, 15, 31] {
        let mut bad = honest.clone();
        bad.sv.sb13.as_mut().unwrap().weights_sha256[byte] = 0x80;
        let r = V4Verifier::new(bad.clone(), &sec, Doors::Record).map(|_| ());
        assert_eq!(site_of(&r), Some(V4Site::Statement), "byte {byte}");
        assert_eq!(why_of(&r), NAME_WEIGHT_HASH, "byte {byte}");
        assert_eq!(bad.screen().err().map(|e| e.why), Some(NAME_WEIGHT_HASH.to_string()));
    }
    let open = stmt((1, 128, 1), 1, MODE_OPEN, None);
    assert_ne!(open.sv.sb13.as_ref().unwrap().weights_sha256, [0; 32]);
    assert!(open.screen().is_ok(), "the open profile keeps its weight-file hash");
}

// ---- (2) container 8: V-M1, before any event

#[test]
fn format6_round_trips_and_refuses_by_name() {
    let st0 = stmt((1, 128, 16), 2, MODE_OPEN, None);
    let wires: Vec<Vec<u8>> = (0..16u8).map(|l| vec![l; 3]).collect();
    let f = f6_of(&st0, wires.clone(), [9; 32], [8; 32], None, vec![1, 2, 3, 4]);
    let b = put_f6(&f);
    let g = parse_f6(&b, &st0).expect("honest container 8");
    assert_eq!((g.n_g, g.entries.len(), g.end_wire.clone()), (2, 16, vec![1, 2, 3, 4]));
    assert_eq!(g.entries[0].denoms, vec![vec![vec![1, 2, 3]]], "W1: D_b - 1 as u32, rebuilt");
    assert_eq!(put_f6(&g), b, "round trip");
    let st7 = stmt((1, 128, 16), 2, MODE_H1K3E, None);
    let b7 = put_f6(&f6_of(&st7, wires.clone(), [9; 32], [8; 32], Some([6; 32]), vec![5]));
    assert_eq!(parse_f6(&b7, &st7).unwrap().mask_root, Some([6; 32]));

    let refuse = |what: &str, bytes: &[u8], st: &V4Stmt, site: V4Site, name: &str| -> Option<String> {
        let r = parse_f6(bytes, st).map(|_| ());
        println!("V4V container 8 {what}: {}", why_of(&r));
        (site_of(&r) != Some(site) || !why_of(&r).contains(name)).then(|| what.to_string())
    };
    let mut fails: Vec<Option<String>> = Vec::new();
    assert_eq!(FORMAT_V4, 8, "erratum 12: the version-4 container is 8");
    assert_eq!(&b[..4], &8u32.to_le_bytes());
    for other in [0u32, 3, 4, 5, 6, 7, 9, u32::MAX] {
        let mut x = b.clone();
        x[0..4].copy_from_slice(&other.to_le_bytes());
        fails.push(refuse(&format!("first u32 {other}"), &x, &st0, V4Site::Shape, NAME_FORMAT));
    }
    for (what, n) in [("count 15", 15u64), ("count 0", 0), ("count 257", 257)] {
        let mut x = b.clone();
        x[4..12].copy_from_slice(&n.to_le_bytes());
        fails.push(refuse(what, &x, &st0, V4Site::Shape, NAME_COUNT));
    }
    let mut ng = b.clone();
    ng[12..14].copy_from_slice(&4u16.to_le_bytes());
    fails.push(refuse("header n_g 4 under n_g 2", &ng, &st0, V4Site::Shape, NAME_SCHEDULE));
    let mut swap = f6_of(&st0, wires.clone(), [9; 32], [8; 32], None, vec![]);
    swap.entries.swap(0, 1);
    let mut sb = put_f6(&swap);
    // the layer fields stay in order; rewrite entry 0's field to 1
    sb[14..18].copy_from_slice(&1u32.to_le_bytes());
    fails.push(refuse("entry 0 carries layer 1", &sb, &st0, V4Site::Shape, NAME_ORDER));
    let mut f3 = b.clone();
    f3[18..22].copy_from_slice(&3u32.to_le_bytes());
    fails.push(refuse("entry format 3", &f3, &st0, V4Site::Shape, NAME_FORMAT));
    let mut lig = f6_of(&st0, wires.clone(), [9; 32], [8; 32], None, vec![]);
    lig.entries[3].roots.push((1, [1; 32]));
    fails.push(refuse("port Ligero root", &put_f6(&lig), &st0, V4Site::Shape, NAME_PORT_LIGERO));
    let mut m0mask = f6_of(&st0, wires.clone(), [9; 32], [8; 32], Some([6; 32]), vec![1, 2, 3, 4]);
    m0mask.n_g = 2;
    fails.push(refuse("mask root at mode 0", &put_f6(&m0mask), &st0, V4Site::Shape, NAME_MASK_ROOT));
    let m7none = put_f6(&f6_of(&st7, wires.clone(), [9; 32], [8; 32], None, vec![]));
    fails.push(refuse("no mask root at mode 7", &m7none, &st7, V4Site::Shape, NAME_MASK_ROOT));
    let mut trail = b.clone();
    trail.push(0);
    fails.push(refuse("trailing byte", &trail, &st0, V4Site::Shape, NAME_LEFT));
    let mut long = b.clone();
    let n = long.len();
    long[n - 12..n - 4].copy_from_slice(&5u64.to_le_bytes());
    fails.push(refuse("wire_len past the end", &long, &st0, V4Site::Shape, NAME_LEFT));
    for cut in [1usize, 8, 39, 40, 72, 100] {
        let short = &b[..b.len().saturating_sub(cut + 4)];
        let r = parse_f6(short, &st0).map(|_| ());
        assert_eq!(site_of(&r), Some(V4Site::Shape), "a cut file is refused, never a panic ({cut})");
    }
    let pinned = stmt((1, 128, 16), 2, MODE_OPEN, Some([7; 32]));
    fails.push(refuse("model root differs (mode 0)", &b, &pinned, V4Site::Statement, NAME_MODEL_ROOT));
    let fails: Vec<String> = fails.into_iter().flatten().collect();
    assert!(fails.is_empty(), "{fails:?}");
}

// ---- (3) the head on `t`: SB14, MR14, (P1), BR14; no early challenge

#[test]
fn head_order_and_no_challenge_before_the_roots() {
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let v = || V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
    // honest
    let mut a = v();
    let mut t = TT::new();
    assert_eq!(site_of(&a.challenge_ok()), Some(V4Site::TranscriptOrder), "challenge at init");
    a.absorb_sb14(&mut t).unwrap();
    assert!(why_of(&a.challenge_ok()).contains(NAME_ROOTS_FIRST), "challenge after SB14 only");
    a.absorb_mr14(&mut t).unwrap();
    assert!(why_of(&a.challenge_ok()).contains(NAME_ROOTS_FIRST), "challenge after MR14, before BR14");
    assert!(why_of(&a.p2(0)).contains(NAME_ROOTS_FIRST), "P2 before BR14");
    a.absorb_br14(&mut t).unwrap();
    assert!(why_of(&a.challenge_ok()).contains(NAME_RS_UNBOUND), "open profile: challenge after BR14, before RS14");
    assert!(why_of(&a.p2(0)).contains(NAME_RS_UNBOUND), "P2 before RS14");
    rs_head(&mut a, &mut t).unwrap();
    a.challenge_ok().unwrap();
    a.p2(0).unwrap();
    assert_eq!(t.1[0], s14::sb14_bytes(&block(), 1), "event 1: SB14");
    assert_eq!(t.1[0].len(), 219 + 11);
    let mr = RootRecord { kind: RootKind::Model, root: [9; 32], log_n: 30, log_m: 6, mode: 0 };
    let br = RootRecord { kind: RootKind::Boundary, root: [8; 32], log_n: 21, log_m: 3, mode: 0 };
    assert_eq!((t.1[1].clone(), t.1[2].clone()), (mr.bytes(), br.bytes()), "events 2, 3: MR14 (the auditor's root), BR14");
    assert_eq!(t.1[1].len(), 53);
    // out of order: each absorb before its predecessor
    let mut b = v();
    assert!(why_of(&b.absorb_mr14(&mut TT::new())).contains(NAME_ROOT_ORDER), "MR14 before SB14");
    let mut c = v();
    let mut tc = TT::new();
    c.absorb_sb14(&mut tc).unwrap();
    assert!(why_of(&c.absorb_br14(&mut tc)).contains(NAME_ROOT_ORDER), "BR14 before MR14");
    assert_eq!(tc.1.len(), 1, "the refused absorb absorbed nothing");
    let mut d = v();
    let mut td = TT::new();
    d.absorb_sb14(&mut td).unwrap();
    assert!(why_of(&d.absorb_sb14(&mut td)).contains(NAME_ROOT_ORDER), "SB14 twice");
    // mode 7: MR14 carries the prover's root from container 8
    let s7 = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    let sec7 = put_f6(&f6_of(&s7, vec![vec![]], [3; 32], [8; 32], Some([6; 32]), vec![]));
    let e = V4Verifier::new(s7, &sec7, Doors::Record).unwrap();
    assert_eq!(e.model_record().root, [3; 32]);
    assert_eq!(e.model_record().mode, 7);
    println!("V4V head: SB14 230 B, MR14 53 B, BR14 53 B in order; every challenge before BR14 refused");
}

// ---- (4) a composed version-4 proof from RPCS-V's test prover

pub(super) fn pts(seed: u64, n: u32) -> Vec<E> {
    prover::splitmix(seed, 3 * n as usize).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
}

pub(super) fn ci(offset: u64, log_size: u32, seed: u64) -> ClaimIn {
    ClaimIn { offset, log_size, point: pts(seed, log_size) }
}

pub(super) fn cells(seed: u64, log_n: u32, log_m: u32, mode: u8, oracle: u32) -> Vec<F> {
    let mut c = prover::splitmix(seed, 1 << log_n);
    if is_hiding(mode) {
        let pad = (1usize << log_n).checked_sub((pad_coeffs_of(mode, oracle) as usize) << log_m).expect("row too short for the zk pads");
        c[pad..].fill(F::ZERO);
    }
    c
}

fn cl_chain(l: u32) -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"v4v-test-c", 0, FIELD_GF3, &[l as u8; 32])
}

pub(super) fn layer_inputs(l: u32, mode: u8) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    let dims = [(18u32, 6u32), (15, 3), (16, 3)];
    let ins = dims
        .iter()
        .enumerate()
        .map(|(x, &(n, m))| CommitIn { log_n: n, log_m: m, layer: l, oracle: x as u32 + 1, mode, cells: cells(0x9000 + 16 * l as u64 + x as u64, n, m, mode, x as u32 + 1) })
        .collect();
    let s = 0xA000 + 16 * l as u64;
    (ins, vec![vec![ci(0, 16, s), ci(65536, 14, s + 1)], vec![ci(0, 11, s + 2)], vec![ci(0, 13, s + 3)]])
}

fn end_inputs(mode: u8) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>, Vec<Vec<LinTermIn>>) {
    let ins = vec![
        CommitIn { log_n: MODEL_T.0, log_m: MODEL_T.1, layer: END_LAYER_FIELD, oracle: 5, mode, cells: cells(0xE5, MODEL_T.0, MODEL_T.1, mode, 5) },
        CommitIn { log_n: BOUND_T.0, log_m: BOUND_T.1, layer: END_LAYER_FIELD, oracle: 6, mode, cells: cells(0xE6, BOUND_T.0, BOUND_T.1, mode, 6) },
    ];
    let cl = vec![vec![ci(0, 16, 1), ci(65536, 14, 2)], vec![ci(0, 11, 3), ci(2048, 10, 4)]];
    let t = |x, offset, log_size, s| LinTermIn { x, slot: ci(offset, log_size, s), coef: pts(s + 100, 1)[0] };
    // a weight claim in mode 7 closes as a linear claim (11.6 (b))
    let lin = vec![vec![t(0, 0, 13, 11), t(1, 0, 10, 12)], vec![t(0, 8192, 13, 13), t(1, 1024, 10, 15)]];
    if is_hiding(mode) {
        (ins, vec![vec![], cl[1].clone()], lin)
    } else {
        (ins, cl, lin)
    }
}

/// 1 layer: its C2' statement, commitments and claims (the verifier's).
type LayerIn = (Statement, Vec<Commitment>, Vec<Vec<Claim>>);

struct Built {
    st: V4Stmt,
    layers: Vec<LayerIn>,
    wires: Vec<Vec<u8>>,
    end: prover::ProvedEnd,
    c_digests: Vec<[u8; 32]>,
}

type Gl = crate::goldilocks::Goldilocks;

/// Valid row-scale vectors of the test statement: `2 L + 1` vectors of `S`
/// positive dyadics (`m 2^-6`, `m` in 1 to 97), different per slot.
pub(super) fn rs_vecs(s: u32, l: u32) -> (Vec<Gl>, Vec<Vec<Gl>>, Vec<Vec<Gl>>) {
    let one = |slot: u32| -> Vec<Gl> {
        (0..s).map(|i| Gl::from(u64::from(1 + (i * 7 + slot * 13) % 97)) * crate::wide::pow2::<Gl>(-6)).collect()
    };
    (one(0), (0..l).map(|j| one(1 + 2 * j)).collect(), (0..l).map(|j| one(2 + 2 * j)).collect())
}

/// RS14 right after BR14 at the open profile (the test prover's and the
/// verifier's side); at the private profile the vectors are absent.
fn rs_head<T: TChain>(v: &mut V4Verifier, t: &mut T) -> Result<(), Refused> {
    let (_, s, l) = v.st.shape;
    if v.rs_open() {
        let (f, a, m) = rs_vecs(s, l);
        v.absorb_rs14(t, &f, &a, &m)
    } else {
        v.absorb_rs14(t, &[], &vec![Vec::new(); l as usize], &vec![Vec::new(); l as usize])
    }
}

/// `t`'s events of the test: the head, then each chain digest when its
/// layer closes (the port's syncs, simplified), in P4 order.
fn t_events(v_head: &V4Verifier, c_digests: &[[u8; 32]], n_g: u32) -> TT {
    t_events_with(v_head, c_digests, n_g, true)
}

/// [`t_events`]; `rs14: false` is the OLD prover (no RS14 on `t`).
fn t_events_with(v_head: &V4Verifier, c_digests: &[[u8; 32]], n_g: u32, rs14: bool) -> TT {
    let mut t = TT::new();
    t.absorb_bytes(&v_head.st.sb14());
    t.absorb_bytes(&v_head.model_record().bytes());
    t.absorb_bytes(&v_head.boundary_record().bytes());
    if rs14 && v_head.rs_open() {
        let (_, s, l) = v_head.st.shape;
        let (f, a, m) = rs_vecs(s, l);
        t.absorb_bytes(&crate::skel::v4port::rs14_record(l as usize, s as usize, &f, &a, &m).expect("test vectors are valid"));
    }
    let l = c_digests.len() as u32;
    for lb in (0..l).rev().filter(|x| x % n_g == 0) {
        for j in lb..lb + n_g {
            t.absorb_bytes(SYNC);
            t.absorb_bytes(&c_digests[j as usize]);
        }
    }
    t
}

fn build(shape: (u32, u32, u32), n_g: u32, mode: u8, false_end: Option<(usize, usize)>) -> Built {
    build_with(shape, n_g, mode, false_end, true)
}

fn build_with(shape: (u32, u32, u32), n_g: u32, mode: u8, false_end: Option<(usize, usize)>, rs14: bool) -> Built {
    let l_count = shape.2;
    let mut pres: Vec<Option<Pre>> = (0..l_count).map(|_| None).collect();
    let mut chains: Vec<Blake3Chain> = (0..l_count).map(cl_chain).collect();
    let mut wires: Vec<Vec<u8>> = vec![Vec::new(); l_count as usize];
    let mut layers: Vec<Option<LayerIn>> = (0..l_count).map(|_| None).collect();
    for l in (0..l_count).rev() {
        let (ins, cl) = layer_inputs(l, mode);
        if n_g == 1 {
            let pr = prover::prove(&mut chains[l as usize], &SETTLED, &ins, &cl, &SEED, Order::Whir, Cheat::None);
            layers[l as usize] = Some((statement_of(&SETTLED, &pr.cs), pr.cs.clone(), pr.claims.clone()));
            wires[l as usize] = pr.proof;
            continue;
        }
        let pre = prover::prove_prefix(&mut chains[l as usize], &SETTLED, &ins, &cl, &[], &SEED, &Cheat::None);
        layers[l as usize] = Some((statement_of(&SETTLED, &pre.cs), pre.cs.clone(), pre.caller.clone()));
        wires[l as usize] = pre.wire.clone();
        pres[l as usize] = Some(pre);
        if l % n_g == 0 {
            let grp: Vec<Pre> = (l..l + n_g).map(|j| pres[j as usize].take().unwrap()).collect();
            let end = prover::prove_group_end(&mut chains[l as usize], &SETTLED, &grp, &SEED, Order::Whir, Cheat::None, GCheat::default());
            wires[l as usize].extend_from_slice(&end);
        }
    }
    let c_digests: Vec<[u8; 32]> = chains.iter().map(|c| c.digest()).collect();
    let (ins, cl, lin) = end_inputs(mode);
    let cheat = false_end.map_or(Cheat::None, |(x, idx)| Cheat::FalseClaim { x, idx, adaptive: true });
    // roots first (commitments do not read the transcript), then C_end from t
    let dry = prover::prove_end(&mut cl_chain(200), &SETTLED, &ins, &cl, &lin, &SEED, Order::Whir, Cheat::None);
    let pin = (!is_hiding(mode)).then_some(dry.cs[0].root);
    let mut st = stmt(shape, n_g as u16, mode, pin);
    st.boundary_root = (!is_hiding(mode)).then_some(dry.cs[1].root);
    let mask = is_hiding(mode).then(|| dry.cs[2].root);
    let head = f6_of(&st, vec![Vec::new(); l_count as usize], dry.cs[0].root, dry.cs[1].root, mask, Vec::new());
    let vh = V4Verifier::new(st.clone(), &put_f6(&head), Doors::TestShapes).unwrap();
    let t = t_events_with(&vh, &c_digests, n_g, rs14);
    let est = Statement { params: SETTLED, ..st.end_statement(MODEL_T, BOUND_T) };
    let mut ce = end_chain(&t.digest(), &est, &SETTLED, st.hiding.0, &st.sb14());
    let end = prover::prove_end(&mut ce, &SETTLED, &ins, &cl, &lin, &SEED, Order::Whir, cheat);
    assert_eq!(end.cs.iter().map(|c| c.root).collect::<Vec<_>>(), dry.cs.iter().map(|c| c.root).collect::<Vec<_>>());
    Built { st, layers: layers.into_iter().map(Option::unwrap).collect(), wires, end, c_digests }
}

fn section_of(b: &Built, wires: &[Vec<u8>]) -> Vec<u8> {
    let mask = is_hiding(b.st.mode).then(|| b.end.cs[2].root);
    put_f6(&f6_of(&b.st, wires.to_vec(), b.end.cs[0].root, b.end.cs[1].root, mask, b.end.proof.clone()))
}

/// What a test run changes (each is 1 forgery or 1 order fault).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Fault {
    #[default]
    None,
    /// Skip the group end of `l_b` and go on.
    SkipGroupEnd(u32),
    /// Never begin layer `l`.
    SkipLayer(u32),
    /// Begin layer `l` again after its group end.
    Reopen(u32),
    /// Oracle 5 in layer `l`'s opening.
    Oracle5(u32),
    /// Drop claim `i` of Lambda (a producer missing).
    Drop(usize),
    /// Claim `i` of Lambda + 1 (a producer's false value).
    Plus1(usize),
    /// A claim after `O_end`, or a 2nd `O_end`.
    LateClaim,
    SecondEnd,
    /// A linear claim after `O_end`.
    LateLin,
}

fn lambda_of(b: &Built) -> Vec<(u32, Claim)> {
    let mut v: Vec<(u32, Claim)> = Vec::new();
    for (x, oracle) in [(0usize, ORACLE_MODEL), (1, ORACLE_BOUNDARY)] {
        v.extend(b.end.claims[x].iter().map(|c| (oracle, c.clone())));
    }
    v
}

fn lin_back(b: &Built) -> Vec<LinClaim> {
    b.end.lin.iter().map(|c| LinClaim { terms: c.terms.iter().rev().cloned().collect::<Vec<LinTerm>>(), value: c.value }).collect()
}

fn run(b: &Built, sec: &[u8], fault: Fault, want: Option<usize>) -> Result<[u8; 32], Refused> {
    let n_g = u32::from(b.st.n_g());
    let l_count = b.st.layers();
    let mut v = V4Verifier::new(b.st.clone(), sec, Doors::TestShapes)?;
    let mut t = TT::new();
    v.absorb_sb14(&mut t)?;
    v.absorb_mr14(&mut t)?;
    v.absorb_br14(&mut t)?;
    rs_head(&mut v, &mut t)?;
    for l in 0..l_count {
        v.p2(l)?;
    }
    let mut chains: Vec<Blake3Chain> = (0..l_count).map(cl_chain).collect();
    for l in (0..l_count).rev() {
        if fault == Fault::SkipLayer(l) {
            continue;
        }
        v.begin(l)?;
        let (st, mut cs, cl) = b.layers[l as usize].clone();
        if fault == Fault::Oracle5(l) {
            cs[1].oracle = ORACLE_MODEL;
        }
        let g = v.finish(l, &mut chains[l as usize], &st, &SETTLED, &cs, &cl)?;
        if let Some(g) = g {
            if fault == Fault::SkipGroupEnd(l) {
                drop(g);
                continue;
            }
            v.group_end(l, g)?;
        }
        if fault == Fault::Reopen(l) {
            v.begin(l)?;
        }
        if l % n_g == 0 {
            for j in l..l + n_g {
                t.absorb_bytes(SYNC);
                t.absorb_bytes(&chains[j as usize].digest());
            }
        }
    }
    for (i, (oracle, mut c)) in lambda_of(b).into_iter().enumerate() {
        if fault == Fault::Drop(i) {
            continue;
        }
        if fault == Fault::Plus1(i) {
            c.value = c.value + E::ONE;
        }
        v.claim(oracle, c)?;
    }
    for c in lin_back(b) {
        v.lin_claim(c)?;
    }
    let d = v.o_end_with(&mut t, &SETTLED, want, Some((MODEL_T, BOUND_T)), None)?;
    match fault {
        Fault::LateClaim => v.claim(ORACLE_BOUNDARY, lambda_of(b)[0].1.clone())?,
        Fault::LateLin => v.lin_claim(lin_back(b)[0].clone())?,
        Fault::SecondEnd => {
            v.o_end_with(&mut t, &SETTLED, None, Some((MODEL_T, BOUND_T)), None)?;
        }
        _ => {}
    }
    v.done()?;
    assert_eq!(b.c_digests, chains.iter().map(|c| c.digest()).collect::<Vec<_>>(), "chains end where the prover's did");
    Ok(d)
}

fn verdict(r: &Result<[u8; 32], Refused>) -> String {
    match r {
        Ok(d) => format!("ACCEPT {}", &hex(d)[..16]),
        Err(e) => e.line(),
    }
}

/// Mode 0, `L = 16`, `n_g = 2` at `PE(1, 128, 16)` (8 group ends), then
/// `O_end`: honest ACCEPT; each composition fault refused at its site.
#[test]
fn composed_v4_proof_mode0_groups_of_2() {
    let b = build((1, 128, 16), 2, MODE_OPEN, None);
    let sec = section_of(&b, &b.wires);
    let n = lambda_of(&b).len() + b.end.lin.len();
    let honest = run(&b, &sec, Fault::None, Some(n));
    println!("V4V composed mode 0 n_g 2 L 16: honest {}", verdict(&honest));
    let d = honest.expect("honest composed proof");
    let ce = b.end.proof.len();
    println!("V4V composed: 16 prefixes, 8 group ends, O_end ({ce} B); section {} B", sec.len());
    assert_eq!(d.len(), 32);

    let mut fails = Vec::new();
    let mut check = |what: &str, r: Result<[u8; 32], Refused>, site: V4Site, name: &str| {
        println!("V4V composed mode 0 {what}: {}", verdict(&r));
        if site_of(&r) != Some(site) || !why_of(&r).contains(name) {
            fails.push(what.to_string());
        }
    };
    // F-ML6b: the group-end wire of layer 0 moved into layer 1's section
    let mut w = b.wires.clone();
    let pl = cv::prefix_len(&b.layers[0].0);
    let end: Vec<u8> = w[0].split_off(pl);
    w[1].extend_from_slice(&end);
    check("F-ML6b group-end wire in layer 1", run(&b, &section_of(&b, &w), Fault::None, Some(n)), V4Site::C2p(cv::Site::Shape), NAME_LEFT);
    check("group end skipped", run(&b, &sec, Fault::SkipGroupEnd(14), Some(n)), V4Site::TranscriptOrder, NAME_GROUP_DUE);
    check("layer 3 never begun", run(&b, &sec, Fault::SkipLayer(3), Some(n)), V4Site::TranscriptOrder, "above it did not finish");
    check("layer 0 (l_b) never begun", run(&b, &sec, Fault::SkipLayer(0), Some(n)), V4Site::TranscriptOrder, NAME_NOT_CLOSED);
    check("layer 0 begun again", run(&b, &sec, Fault::Reopen(0), Some(n)), V4Site::TranscriptOrder, NAME_2ND_OPEN);
    check("oracle 5 in layer 9", run(&b, &sec, Fault::Oracle5(9), Some(n)), V4Site::Input, NAME_ORACLE);
    check("claim after O_end", run(&b, &sec, Fault::LateClaim, Some(n)), V4Site::C2p(cv::Site::Input), NAME_CLAIM_AFTER);
    check("linear claim after O_end", run(&b, &sec, Fault::LateLin, Some(n)), V4Site::C2p(cv::Site::Input), NAME_CLAIM_AFTER);
    check("2nd O_end", run(&b, &sec, Fault::SecondEnd, Some(n)), V4Site::Input, NAME_2ND_OPEN);
    // O-D4: count = regression guard; the C2' opening is the defence
    check("producer dropped (count)", run(&b, &sec, Fault::Drop(1), Some(n)), V4Site::Input, NAME_COUNT_SCHED);
    let r = run(&b, &sec, Fault::Drop(1), None);
    println!("V4V composed mode 0 producer dropped, count guard off: {}", verdict(&r));
    assert!(matches!(site_of(&r), Some(V4Site::C2p(_))), "the C2' opening refuses a dropped claim");
    let r = run(&b, &sec, Fault::Plus1(2), Some(n));
    println!("V4V composed mode 0 boundary claim + 1: {}", verdict(&r));
    assert!(matches!(site_of(&r), Some(V4Site::C2p(_))), "a false claim value is refused by the C2' opening");
    assert!(fails.is_empty(), "{fails:?}");
}

/// T-O3 kill (11.5): a prover proves a false claim at 1 producer and
/// leaves it out of its `O_end`; a verifier mutant whose `Lambda` drops
/// that producer ACCEPTS; the shipped sink keeps it and refuses.
#[test]
fn t_o3_dropped_producer_kill() {
    let b = build((1, 128, 1), 1, MODE_OPEN, None);
    let sec = section_of(&b, &b.wires);
    let n = lambda_of(&b).len() + b.end.lin.len();
    assert!(run(&b, &sec, Fault::None, Some(n)).is_ok(), "honest twin, n_g = 1 path");
    // the mutant proof: O_end over Lambda minus claim 1
    let mut bm = build((1, 128, 1), 1, MODE_OPEN, None);
    let (ins, mut cl, lin) = end_inputs(MODE_OPEN);
    cl[0].remove(1);
    let vh = V4Verifier::new(bm.st.clone(), &section_of(&bm, &bm.wires), Doors::TestShapes).unwrap();
    let t = t_events(&vh, &bm.c_digests, 1);
    let est = Statement { params: SETTLED, ..bm.st.end_statement(MODEL_T, BOUND_T) };
    let mut ce = end_chain(&t.digest(), &est, &SETTLED, 0, &bm.st.sb14());
    bm.end = prover::prove_end(&mut ce, &SETTLED, &ins, &cl, &lin, &SEED, Order::Whir, Cheat::None);
    let full = bm.end.claims.clone();
    let secm = section_of(&bm, &bm.wires);
    // the shipped sink: the dropped producer's claim is still pushed
    bm.end.claims[0].insert(1, b.end.claims[0][1].clone());
    let r = run(&bm, &secm, Fault::None, Some(n));
    println!("V4V T-O3 shipped sink: {}", verdict(&r));
    assert!(matches!(site_of(&r), Some(V4Site::C2p(_))), "the shipped sink refuses");
    // the mutant sink: the producer never pushes
    bm.end.claims = full;
    let r = run(&bm, &secm, Fault::None, Some(n - 1));
    println!("V4V T-O3 mutant sink (producer dropped): {}", verdict(&r));
    assert!(r.is_ok(), "kill: the mutant accepts");
}

/// Mode 7 at `n_g = 1` (`PE(1, 128, 1)`) and at `n_g = 16` (1 group):
/// honest ACCEPT with the mask commitment last; mode-3 layer refused.
#[test]
fn composed_v4_proof_mode7() {
    let _scope = ckill::off_rule(Rule::Scope);
    for (shape, n_g) in [((1, 128, 1), 1u32), ((1, 128, 16), 16)] {
        let b = build(shape, n_g, MODE_H1K3E, None);
        let sec = section_of(&b, &b.wires);
        let n = lambda_of(&b).len() + b.end.lin.len();
        let r = run(&b, &sec, Fault::None, Some(n));
        println!("V4V composed mode 7 {shape:?} n_g {n_g}: {}", verdict(&r));
        r.expect("honest mode 7");
        // the boundary root of container 8 replaced: refused in O_end
        let mut f = parse_f6(&sec, &b.st).unwrap();
        f.boundary_root = f.model_root;
        let r = run(&b, &put_f6(&f), Fault::None, Some(n));
        println!("V4V composed mode 7 {shape:?} boundary root swapped: {}", verdict(&r));
        assert!(matches!(site_of(&r), Some(V4Site::C2p(_))));
    }
    // a mode-3 layer statement under a version-4 proof: by name, 0 events
    let b = build((1, 128, 1), 1, MODE_OPEN, None);
    let sec = section_of(&b, &b.wires);
    let mut v = V4Verifier::new(b.st.clone(), &sec, Doors::TestShapes).unwrap();
    let mut t = TT::new();
    v.absorb_sb14(&mut t).unwrap();
    v.absorb_mr14(&mut t).unwrap();
    v.absorb_br14(&mut t).unwrap();
    rs_head(&mut v, &mut t).unwrap();
    v.p2(0).unwrap();
    v.begin(0).unwrap();
    let (mut st, mut cs, cl) = b.layers[0].clone();
    st.mode = 3;
    cs.iter_mut().for_each(|c| c.mode = 3);
    let mut ch = cl_chain(0);
    let d0 = ch.digest();
    let r = v.finish(0, &mut ch, &st, &SETTLED, &cs, &cl).map(|_| ());
    println!("V4V mode-3 layer at version 4: {}", why_of(&r));
    assert!(why_of(&r).contains(s14::NAME_MODE_3));
    assert_eq!(ch.digest(), d0, "no event on C_l");
}

/// The cross-author E1 check runs on every honest group end (D2M's
/// `e1_payload` and RPCS-V's `defer_payload` agree); with it off the
/// honest proof still accepts (it is a consistency guard, not a site).
#[test]
fn e1_builders_agree_on_honest_groups() {
    let b = build((1, 128, 16), 4, MODE_OPEN, None);
    let sec = section_of(&b, &b.wires);
    let n = lambda_of(&b).len() + b.end.lin.len();
    assert!(run(&b, &sec, Fault::None, Some(n)).is_ok());
    kill::E1_OFF.with(|c| c.set(true));
    let r = run(&b, &sec, Fault::None, Some(n));
    kill::E1_OFF.with(|c| c.set(false));
    assert!(r.is_ok());
}

// ---- (5) RPCS's KAT bytes through the entry (files outside the tree)

pub(super) fn kat(name: &str) -> (String, Vec<u8>) {
    let dir = std::env::var("RPCS_KAT_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../../experiments/wp/S2/RPCS/kat").into());
    let txt = std::fs::read_to_string(format!("{dir}/{name}.txt")).unwrap_or_else(|e| panic!("{dir}/{name}.txt: {e}"));
    let bin = std::fs::read(format!("{dir}/{name}.bin")).unwrap_or_else(|e| panic!("{dir}/{name}.bin: {e}"));
    (txt, bin)
}

pub(super) fn kv(line: &str) -> std::collections::HashMap<&str, &str> {
    line.split_whitespace().filter_map(|w| w.split_once('=')).collect()
}

pub(super) fn e_of(s: &str) -> E {
    let s = s.trim_matches(|c| c == '(' || c == ')');
    let v: Vec<F> = s.split(',').map(|h| F::from_canonical(u64::from_str_radix(h, 16).unwrap()).unwrap()).collect();
    E([v[0], v[1], v[2]])
}

pub(super) fn es_of(s: &str) -> Vec<E> {
    let s = s.trim_start_matches('[').trim_end_matches(']');
    if s.is_empty() {
        return Vec::new();
    }
    s.split("),(").map(e_of).collect()
}

pub(super) fn num(s: &str) -> u32 {
    s.strip_prefix("0x").map_or_else(|| s.parse().unwrap(), |h| u32::from_str_radix(h, 16).unwrap())
}

pub(super) fn h32(s: &str) -> [u8; 32] {
    unhex(s).try_into().unwrap()
}

/// `c2p_kat_defer_n2_m{0,7}` (16 layers, 8 groups) then
/// `c2p_kat_end_open_m{0,7}` through 1 [`V4Verifier`] (KAT `Params`, KAT
/// chains): every group digest and the `O_end` digest equal the KAT.
#[test]
#[ignore = "needs the RPCS KAT sidecars (RPCS_KAT_DIR)"]
fn kat_bytes_through_the_v4_entry() {
    let _scope = ckill::off_rule(Rule::Scope);
    let p = Params { final_log: 3, ..SETTLED };
    let kc = |tag: u8| Blake3Chain::new_versioned(3, b"c2p-test", 1, FIELD_GF3, &[tag; 32]);
    for (dname, ename, mode) in [("c2p_kat_defer_n2_m0_v1", "c2p_kat_end_open_m0_v1", MODE_OPEN), ("c2p_kat_defer_n2_m7_v1", "c2p_kat_end_open_m7_v1", MODE_H1K3E)] {
        let (dt, db) = kat(dname);
        let (et, eb) = kat(ename);
        let rows = |txt: &str, tag: &str| -> Vec<std::collections::HashMap<String, String>> {
            txt.lines().filter(|l| l.starts_with(tag)).map(|l| kv(l).into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()).collect()
        };
        let head = dt.lines().next().unwrap();
        let nums: Vec<u32> = head.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
        let (n_layers, n_g) = (nums[1], nums[2]);
        assert_eq!((n_layers, n_g), (16, 2));
        let shapes: Vec<(u32, u32, u32)> = if is_hiding(mode) { vec![(14, 3, 1), (12, 2, 2), (13, 3, 3), (12, 1, 4)] } else { vec![(14, 3, 1), (12, 2, 2), (13, 3, 3)] };
        let cs_of = |l: u32| -> Vec<Commitment> {
            let line = dt.lines().find(|x| x.starts_with(&format!("LAYER l={l} "))).unwrap();
            let roots: Vec<&str> = line.split("roots=").nth(1).unwrap().split_whitespace().collect();
            roots.iter().zip(&shapes).map(|(r, &(log_n, log_m, oracle))| Commitment { root: h32(r), log_n, log_m, layer: l, oracle, mode }).collect()
        };
        let claim_of = |m: &std::collections::HashMap<String, String>| Claim {
            offset: m["offset"].parse().unwrap(),
            log_size: m["log_size"].parse().unwrap(),
            point: es_of(&m["point"]),
            value: e_of(&m["value"]),
        };
        let crow = rows(&dt, "CLAIM ");
        let claims_of = |l: u32, k: usize| -> Vec<Vec<Claim>> {
            (0..k).map(|x| crow.iter().filter(|m| m["l"] == l.to_string() && m["x"] == x.to_string()).map(claim_of).collect()).collect()
        };
        let prefixes: Vec<(usize, usize)> = rows(&dt, "PREFIX ").iter().map(|m| (m["bin_offset"].parse().unwrap(), m["len"].parse().unwrap())).collect();
        let ends = rows(&dt, "END ");
        let mut wires: Vec<Vec<u8>> = prefixes.iter().map(|&(o, n)| db[o..o + n].to_vec()).collect();
        for (g, e) in ends.iter().enumerate() {
            let l_b = (n_layers - (g as u32 + 1) * n_g) as usize;
            let (o, n): (usize, usize) = (e["bin_offset"].parse().unwrap(), e["len"].parse().unwrap());
            wires[l_b].extend_from_slice(&db[o..o + n]);
        }
        let ecs: Vec<Commitment> = rows(&et, "COMMIT ")
            .iter()
            .map(|m| Commitment { root: h32(&m["root"]), log_n: num(&m["log_n"]), log_m: num(&m["log_m"]), layer: num(&m["layer_field"]), oracle: num(&m["oracle"]), mode: num(&m["mode"]) as u8 })
            .collect();
        let pin = (!is_hiding(mode)).then_some(ecs[0].root);
        let mut st = stmt((1, 128, 16), n_g as u16, mode, pin);
        st.boundary_root = (!is_hiding(mode)).then_some(ecs[1].root);
        let mask = is_hiding(mode).then(|| ecs[2].root);
        let sec = put_f6(&f6_of(&st, wires, ecs[0].root, ecs[1].root, mask, eb.clone()));
        let mut v = V4Verifier::new(st.clone(), &sec, Doors::Kat).expect("screen and V-M1");
        let mut t = TT::new();
        v.absorb_sb14(&mut t).unwrap();
        v.absorb_mr14(&mut t).unwrap();
        v.absorb_br14(&mut t).unwrap();
        rs_head(&mut v, &mut t).unwrap();
        (0..n_layers).for_each(|l| v.p2(l).unwrap());
        let mut chains: Vec<Blake3Chain> = (0..n_layers).map(|l| kc(l as u8)).collect();
        let sync = Tag::new(b"test/sync");
        for g in 0..(n_layers / n_g) {
            let l_b = n_layers - (g + 1) * n_g;
            for l in (l_b..l_b + n_g).rev() {
                v.begin(l).unwrap();
                let cs = cs_of(l);
                let k = cs.len();
                let others: Vec<[u8; 32]> = (l_b + 1..l_b + n_g).map(|j| chains[j as usize].digest()).collect();
                let gd = v
                    .finish(l, &mut chains[l as usize], &statement_of(&p, &cs), &p, &cs, &claims_of(l, k))
                    .unwrap_or_else(|e| panic!("{dname} layer {l}: {}", e.line()));
                if let Some(mut gd) = gd {
                    // the KAT's stand-in for t's sync before the group end
                    for d in &others {
                        gd.absorb(sync, d);
                    }
                    v.group_end(l, gd).unwrap_or_else(|e| panic!("{dname} group {g}: {}", e.line()));
                }
            }
            let want = rows(&dt, "DIGEST ").into_iter().find(|m| m["g"] == g.to_string()).unwrap()["final_digest"].clone();
            assert_eq!(hex(&chains[l_b as usize].digest()), want, "{dname} group {g}: digest");
        }
        let singles: Vec<std::collections::HashMap<String, String>> = rows(&et, "SINGLE ");
        for m in &singles {
            let oracle = ecs[m["x"].parse::<usize>().unwrap()].oracle;
            v.claim(oracle, claim_of(m)).unwrap();
        }
        for lb in rows(&et, "LINBYTES ") {
            let terms: Vec<LinTerm> = rows(&et, "LINTERM ")
                .iter()
                .filter(|m| m["rank"] == lb["rank"])
                .map(|m| LinTerm { oracle: num(&m["oracle"]), offset: m["offset"].parse().unwrap(), log_size: num(&m["log_size"]), point: es_of(&m["point"]), coef: e_of(&m["coef"]) })
                .collect();
            let raw = unhex(&lb["hex"]);
            let value = E::from_bytes(&raw[raw.len() - 24..]).unwrap();
            v.lin_claim(LinClaim { terms, value }).unwrap();
        }
        let shapes_end = ((ecs[0].log_n, ecs[0].log_m), (ecs[1].log_n, ecs[1].log_m));
        let d = v.o_end_with(&mut t, &p, None, Some(shapes_end), Some(kc(0))).unwrap_or_else(|e| panic!("{ename}: {}", e.line()));
        let want = rows(&et, "TRANSCRIPT ")[0]["final_digest"].clone();
        assert_eq!(hex(&d), want, "{ename}: O_end digest");
        v.done().unwrap();
        println!("V4V KAT {dname} + {ename}: 8 group digests and the O_end digest equal the KAT; {} B section", sec.len());
    }
}

// ---- (6) B1 at mlp.h (11.3 (e)): D1's KAT bytes through D2's verifier

/// A chain that answers each squeeze from a script and absorbs as given:
/// used only when the KAT's chain init is not this crate's.
struct Scripted {
    inner: Blake3Chain,
    next: std::collections::VecDeque<Vec<crate::fasr_next::field::B>>,
}

impl FsChain for Scripted {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.inner.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<crate::fasr_next::field::B> {
        let _ = self.inner.squeeze_coords(tag, k);
        self.next.pop_front().expect("scripted squeeze")
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

/// `kat_b1_v1.txt` (D1 s16, sha256 e09563f5): every transcript of this
/// build's degree through `b1::verify_b1_ds`: ACCEPT where the KAT says
/// ACCEPT with its digest, `CastFinal` at each BAD case; the screens refuse
/// the REFUSE cases by name. The chain is this crate's (spec 2.2 init with
/// the KAT label); if its squeezes differ from the KAT's, the test fails.
#[test]
#[ignore = "needs D1's KAT (D1_B1_KAT or R/experiments/wp/S2/D1/kat_b1_v1.txt)"]
fn b1_kat_bytes_through_the_d2_verifier() {
    use crate::fasr_next::b1::{screen_hfrac_range, verify_b1_ds, B1DsProof, B1Stmt};
    use crate::fasr_next::field::{ChallengeField, B};
    use crate::fasr_next::site;
    type C = crate::goldilocks::Ext;
    let path = std::env::var("D1_B1_KAT")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../../experiments/wp/S2/D1/kat_b1_v1.txt").into());
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let k = C::DEGREE;
    let ce = |s: &str| -> C {
        let c: Vec<B> = s.split(':').map(|h| B::from(u64::from_str_radix(h.trim_start_matches("0x"), 16).unwrap())).collect();
        C::from_coords(&c).expect("K coordinates")
    };
    let lines: Vec<&str> = txt.lines().collect();
    let mut cases: std::collections::HashMap<String, (usize, usize, u32, u32)> = std::collections::HashMap::new();
    for l in lines.iter().filter(|l| l.starts_with("CASE ")) {
        let m = kv(l);
        let name = l.split_whitespace().nth(1).unwrap().to_string();
        cases.insert(name, (m["n_c"].parse().unwrap(), m["n_b"].parse().unwrap(), m["F_lo"].parse().unwrap(), m["F"].parse().unwrap()));
    }
    let (mut ran, mut fails) = (0, Vec::new());
    for (i, l) in lines.iter().enumerate().filter(|(_, l)| l.starts_with("TRANSCRIPT ")) {
        let m = kv(l);
        let id = l.split_whitespace().nth(1).unwrap();
        if m["k"].parse::<usize>().unwrap() != k {
            continue;
        }
        let body: Vec<&str> = lines[i + 1..].iter().take_while(|x| !x.starts_with("TRANSCRIPT ") && !x.starts_with("CASE ") && !x.starts_with("BAD ")).copied().collect();
        let of = |tag: &str| -> Vec<&str> { body.iter().filter(|x| x.starts_with(tag)).copied().collect() };
        let base = id.trim_end_matches("_K2");
        let base = if base.starts_with("BAD") { "TIES" } else { base };
        let (n_c, _n_b, mut f_lo, mut f) = cases[base];
        for d in lines.iter().filter(|x| x.starts_with("BAD_DELTA ") && x.contains(" PUBLIC ")) {
            let n = d.split_whitespace().nth(1).unwrap();
            if id == format!("BAD{n}") {
                let pm = kv(d);
                f = pm["F"].parse().unwrap();
                f_lo = pm["F_lo"].parse().unwrap();
            }
        }
        let zeta: Vec<C> = of("ZETA ").iter().map(|x| ce(x.split_whitespace().nth(3).unwrap())).collect();
        let lam: Vec<C> = of("LAMBDA ").iter().map(|x| ce(x.split_whitespace().nth(3).unwrap())).collect();
        let rounds: Vec<Vec<C>> = of("ROUND ").iter().map(|x| { let r = kv(x); vec![ce(r["s0"]), ce(r["s2"]), ce(r["s3"])] }).collect();
        let rho: Vec<C> = of("ROUND ").iter().map(|x| ce(kv(x)["rho"])).collect();
        let finals: Vec<C> = of("FINAL ").iter().map(|x| ce(x.split_whitespace().nth(3).unwrap())).collect();
        let want_d = of("DIGEST ")[0].split_whitespace().nth(2).unwrap().trim_start_matches("0x").to_string();
        let want_v = of("VERDICT ")[0].split_whitespace().skip(2).collect::<Vec<_>>().join(" ");
        let fid = u32::from_str_radix(m["field_id"].trim_start_matches("0x"), 16).unwrap();
        assert_eq!(fid, C::FIELD_ID);
        // this crate's chain: 2.2 init, KAT label, policy 0, zero pd
        let mut ch = Blake3Chain::new(m["label"].as_bytes(), 0, fid, &[0u8; 32]);
        let z: Vec<C> = (0..zeta.len()).map(|_| C::challenge(&mut ch, Tag::new(b"d1/zeta"))).collect();
        let same_chain = z == zeta;
        let st = B1Stmt { n_c, zeta: zeta.clone(), f, f_lo };
        let pr = B1DsProof { rounds, finals };
        site::clear_reject();
        let (verdict, digest) = if same_chain {
            let r = verify_b1_ds::<C, _>(&st, &pr, &mut ch);
            (r, ch.digest())
        } else {
            let mut script: std::collections::VecDeque<Vec<B>> = lam.iter().chain(rho.iter()).map(|e| e.coords()).collect();
            let mut sc = Scripted { inner: Blake3Chain::new(m["label"].as_bytes(), 0, fid, &[0u8; 32]), next: std::mem::take(&mut script) };
            let r = verify_b1_ds::<C, _>(&st, &pr, &mut sc);
            (r, sc.digest())
        };
        let got = match verdict {
            Some(()) => "ACCEPT".to_string(),
            None => format!("REJECT {:?}", site::last_reject().expect("a refusal names its site")),
        };
        let dig_ok = !same_chain || hex(&digest) == want_d;
        println!("V4V B1 KAT {id} (k {k}, chain {}): {got}; want {want_v}; digest {}", if same_chain { "same" } else { "scripted" }, if dig_ok { "equal" } else { "DIFFERS" });
        if got != want_v || !dig_ok {
            fails.push(id.to_string());
        }
        ran += 1;
    }
    for l in lines.iter().filter(|l| l.starts_with("REFUSE SCREEN_")) {
        let num_after = |key: &str| -> u32 {
            let at = l.find(key).unwrap() + key.len();
            l[at..].chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
        };
        let (f_lo, f) = (num_after("F_lo ="), num_after(", F ="));
        let want = l.split('"').nth(1).unwrap();
        site::clear_reject();
        let r = screen_hfrac_range(f_lo, f);
        let s = site::last_reject();
        let name = match s {
            Some(site::Site::MlpHBlockFrac) => "mlp.h block frac below 10",
            Some(site::Site::MlpHFracF) => "mlp.h frac F outside [10, 53]",
            Some(site::Site::MlpHFracOrder) => "mlp.h frac range inverted",
            _ => "none",
        };
        println!("V4V B1 KAT screen F_lo {f_lo} F {f}: {name}");
        if r.is_some() || name != want {
            fails.push(format!("screen {f_lo} {f}"));
        }
    }
    assert!(ran >= 8, "transcripts of degree {k}: {ran}");
    assert!(fails.is_empty(), "{fails:?}");
}

// ---- (7) the 5 non-saturable fp8 kinds at version 4 (11.3 (a))

/// The layer-statement builders take `saturable` from 1 rule; at version 4
/// every site passes `site_ok_at(4)` and none is saturable; at version 3
/// the 4 attention fp8 kinds stay saturable (version-3 bytes unchanged).
#[test]
fn version_4_sites_are_non_saturable_and_version_3_keeps_its_rule() {
    use crate::skel::{fp8_quantizer, fp8_saturable};
    use zkml_verifier::fasr_next::{cast_kind as k, CastParams, CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, TYPE_BF16, WMODE_COMMITTED, WMODE_VIRTUAL, ZERO_Z1};
    let fp8 = [k::N1_WIDE, k::Q_ROPED, k::K, k::V, k::NORMED, k::GATE];
    let bf16 = [k::X2, k::MLP_OUT, k::X3];
    for sv in [3u8, 4] {
        for kind in fp8 {
            let committed = kind == k::N1_WIDE || kind == k::NORMED;
            let mut q = fp8_quantizer(21, fp8_saturable(kind, sv));
            q.grid = zkml_verifier::fasr_next::GRID_OCP448;
            q.tie = zkml_verifier::fasr_next::TIE_EVEN;
            let p = CastParams { kind, instance: 0, q, wide_frac: 21, w_mode: if committed { WMODE_COMMITTED } else { WMODE_VIRTUAL }, n_vars: 12 };
            assert!(p.site_ok_at(sv), "kind {kind:#x} at version {sv}");
            let want_sat = sv == 3 && kind != k::NORMED;
            assert_eq!(q.saturable == 1, want_sat, "kind {kind:#x} at version {sv}");
            let flipped = CastParams { q: CastQuantizer { saturable: 1 - q.saturable, ..q }, ..p };
            assert!(!flipped.site_ok_at(sv), "the other saturable flag is refused: kind {kind:#x} at {sv}");
        }
        for kind in bf16 {
            assert!(!fp8_saturable(kind, 4));
            let q = CastQuantizer { ty: TYPE_BF16, grid: GRID_PIERRE_BF16, tie: TIE_AWAY, zero: ZERO_Z1, f: 21, saturable: 0 };
            let p = CastParams { kind, instance: 0, q, wide_frac: 21, w_mode: WMODE_VIRTUAL, n_vars: 12 };
            assert!(p.site_ok_at(sv), "bf16 kind {kind:#x} at version {sv}");
        }
    }
}

// ---- (8) MSC closing claims (D2) through the sink into O_end (RPCS-V)

/// D2's `msc::block_terms` builds the mask terms of 2 closing claims (each
/// with a weight term on oracle 5); RPCS-V's prover opens them at `O_end`
/// (mode 7); the sink takes D2's `LinClaim`s: honest ACCEPT; D2's form
/// checks refuse a 1-term claim and a mask term by name; a closing value
/// + 1 is refused at the C2' opening.
#[cfg(feature = "field_k3")]
#[test]
fn msc_closing_claims_through_the_sink_into_o_end() {
    use crate::fasr_next::msc;
    type C = crate::goldilocks::Ext;
    let _scope = ckill::off_rule(Rule::Scope);
    let to_c = |x: E| -> C { crate::fasr_next::field::ChallengeField::read_le(&x.to_bytes()).unwrap() };
    let b = build((1, 128, 1), 1, MODE_H1K3E, None);
    // 2 closing claims: 1 weight term (oracle 5) + D2's block terms (6)
    let gs = [to_c(pts(0x51, 1)[0]), -<C as ark_ff::One>::one()];
    let mut lin_in: Vec<Vec<LinTermIn>> = Vec::new();
    let mut mscs: Vec<msc::LinClaim<C>> = Vec::new();
    for (i, g) in gs.iter().enumerate() {
        let w_pt = pts(0x61 + i as u64, 13);
        let w_coef = pts(0x71 + i as u64, 1)[0];
        let mut terms = vec![msc::LinTerm { oracle: 5, offset: 8192 * i as u64, log_size: 13, point: w_pt.iter().map(|x| to_c(*x)).collect(), coef: to_c(w_coef) }];
        terms.extend(msc::block_terms(*g, 64 + 16 * i as u64).unwrap());
        let mut li = Vec::new();
        for t in &terms {
            let point: Vec<E> = t.point.iter().map(|x| { let mut bb = [0u8; 24]; crate::fasr_next::field::ChallengeField::write_le(x, &mut bb); E::from_bytes(&bb).unwrap() }).collect();
            let mut cb = [0u8; 24];
            crate::fasr_next::field::ChallengeField::write_le(&t.coef, &mut cb);
            li.push(LinTermIn { x: (t.oracle - 5) as usize, slot: ClaimIn { offset: t.offset, log_size: t.log_size, point }, coef: E::from_bytes(&cb).unwrap() });
        }
        lin_in.push(li);
        mscs.push(msc::LinClaim { terms, value: <C as ark_ff::Zero>::zero() });
    }
    // O_end: boundary singles + 2 linear claims (weights hidden)
    let (ins, cl, _) = end_inputs(MODE_H1K3E);
    let vh = V4Verifier::new(b.st.clone(), &section_of(&b, &b.wires), Doors::TestShapes).unwrap();
    let t = t_events(&vh, &b.c_digests, 1);
    let est = Statement { params: SETTLED, ..b.st.end_statement(MODEL_T, BOUND_T) };
    let mut ce = end_chain(&t.digest(), &est, &SETTLED, b.st.hiding.0, &b.st.sb14());
    let end = prover::prove_end(&mut ce, &SETTLED, &ins, &cl, &lin_in, &SEED, Order::Whir, Cheat::None);
    let mut bm = Built { end, ..b };
    // the prover's values are the closing values the MSC verifier derives
    let vals: Vec<C> = bm.end.lin.iter().map(|c| to_c(c.value)).collect();
    let sorted_val = |m: &msc::LinClaim<C>| -> C {
        let enc = m.canonical().encode();
        let k = bm.end.lin.iter().position(|c| c.bytes()[..c.bytes().len() - 24] == enc[..enc.len() - 24]).expect("same terms");
        vals[k]
    };
    for m in mscs.iter_mut() {
        m.value = sorted_val(m);
    }
    let run_msc = |bm: &Built, mscs: &[msc::LinClaim<C>]| -> Result<[u8; 32], Refused> {
        let sec = section_of(bm, &bm.wires);
        let mut v = V4Verifier::new(bm.st.clone(), &sec, Doors::TestShapes)?;
        let mut t = TT::new();
        v.absorb_sb14(&mut t)?;
        v.absorb_mr14(&mut t)?;
        v.absorb_br14(&mut t)?;
        v.p2(0)?;
        v.begin(0)?;
        let mut ch = cl_chain(0);
        let (st, cs, c) = bm.layers[0].clone();
        assert!(v.finish(0, &mut ch, &st, &SETTLED, &cs, &c)?.is_none());
        t.absorb_bytes(SYNC);
        t.absorb_bytes(&ch.digest());
        for c in &bm.end.claims[1] {
            v.claim(ORACLE_BOUNDARY, c.clone())?;
        }
        for m in mscs {
            v.msc_claim(m)?;
        }
        let d = v.o_end_with(&mut t, &SETTLED, None, Some((MODEL_T, BOUND_T)), None)?;
        v.done()?;
        Ok(d)
    };
    let r = run_msc(&bm, &mscs);
    println!("V4V MSC closing claims (D2 block terms) through the sink, O_end mode 7: {}", verdict(&r));
    r.expect("honest MSC closing claims");
    let mut fails = Vec::new();
    let mut few = mscs.clone();
    few[0].terms.truncate(1);
    let r = run_msc(&bm, &few);
    println!("V4V MSC 1-term claim: {}", verdict(&r));
    if !why_of(&r).contains("LinFewTerms") {
        fails.push("few");
    }
    let mut mask = mscs.clone();
    mask[1].terms[1].oracle = 7;
    let r = run_msc(&bm, &mask);
    println!("V4V MSC term on the mask: {}", verdict(&r));
    if !why_of(&r).contains("LinOnMask") {
        fails.push("mask");
    }
    let mut plus = mscs.clone();
    plus[0].value += <C as ark_ff::One>::one();
    let r = run_msc(&bm, &plus);
    println!("V4V MSC closing value + 1: {}", verdict(&r));
    if !matches!(site_of(&r), Some(V4Site::C2p(_))) {
        fails.push("value");
    }
    bm.end.claims[1].clear();
    assert!(fails.is_empty(), "{fails:?}");
}

// ---- (9) the slot map (11.4 (b), (c), (l))

/// Cell totals and pad slots of the 3 registered layouts equal the spec's
/// [D] figures; every slot ends below its pad slot; a slot claim takes the
/// slot's own variables only.
#[test]
fn slot_map_matches_the_spec_figures() {
    for ((b, s, l), model, bound) in pe_registered() {
        assert_eq!(b, 1);
        let ms = model_slots(l);
        let bs = boundary_slots(s, l).unwrap();
        let end = |v: &[Slot]| v.last().map(|x| x.offset + (1u64 << x.log_size)).unwrap();
        let (mc, bc) = (end(&ms), end(&bs));
        // The 3 first layouts by their literals, the others by the census of
        // 11.4 (b), (c): `x0`, 3 big slots, the logit columns, `2 L + 1` vectors.
        let want = match (s, l) {
            (128, 1) => (597_688_320u64, 1_737_088u64),
            (128, 16) => (1_509_949_440, 1_740_928),
            (4096, 16) => (1_509_949_440, 9_998_336),
            _ => (
                (1u64 << 29) + l as u64 * 60_817_408,
                (1u64 << (u32::BITS - (s - 1).leading_zeros() + 11)) + 524_288 + 262_144 + 655_360 + 32_768 + (2 * l as u64 + 1) * s as u64,
            ),
        };
        assert_eq!((mc, bc), want, "PE(1, {s}, {l}) cells");
        assert_eq!((ms.len(), bs.len()), (2 + 7 * l as usize, 10 + 2 * l as usize), "slot counts");
        assert!(mc <= pad_slot(5, model.0, model.1).unwrap().0 && bc <= pad_slot(6, bound.0, bound.1).unwrap().0, "below the pad slots");
        assert!(ms.iter().chain(&bs).all(|x| x.offset % (1u64 << x.log_size) == 0), "aligned");
        println!("V4V slots PE(1, {s}, {l}): model {mc} cells in {} slots, boundary {bc} in {}", ms.len(), bs.len());
    }
    let x0 = boundary_slots(4096, 16).unwrap().into_iter().find(|x| x.name == "msc").unwrap();
    assert_eq!(x0.offset, crate::fasr_next::msc::MSC_SLOT_BASE, "D2's MSC slot base is the layout's");
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let mut v = V4Verifier::new(st, &sec, Doors::Record).unwrap();
    assert!(why_of(&v.slot_claim("wq_0", pts(1, 21), E::ONE)).contains("22 variables"));
    assert!(why_of(&v.slot_claim("wq_1", pts(1, 22), E::ONE)).contains("no slot"));
    v.slot_claim("wq_0", pts(1, 22), E::ONE).unwrap();
    assert_eq!(v.lambda().model[0].offset, 587_202_560);
}

/// The slot map against RPCS's layout KATs (`SLOT` lines; separate author).
#[test]
#[ignore = "needs the RPCS layout KATs (RPCS_KAT_DIR)"]
fn slot_map_matches_the_rpcs_layout_kats() {
    let dir = std::env::var("RPCS_KAT_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../../experiments/wp/S2/RPCS/kat").into());
    for (file, s, l) in [("c2p_kat_end_layout_v1.txt", 4096, 16), ("c2p_kat_end_layout_pe128x1_v1.txt", 128, 1), ("c2p_kat_end_layout_pe128x16_v1.txt", 128, 16)] {
        let txt = std::fs::read_to_string(format!("{dir}/{file}")).unwrap();
        let kat: Vec<Slot> = txt
            .lines()
            .filter(|x| x.starts_with("SLOT "))
            .map(|x| {
                let m = kv(x);
                Slot { oracle: m["oracle"].parse().unwrap(), name: m["name"].to_string(), offset: m["offset"].parse().unwrap(), log_size: m["log_size"].parse().unwrap() }
            })
            .collect();
        let mine: Vec<Slot> = model_slots(l).into_iter().chain(boundary_slots(s, l).unwrap()).collect();
        assert_eq!(mine, kat, "{file}");
        println!("V4V slots {file}: {} slots equal the KAT", kat.len());
    }
}

// ---- (10) the full version-4 mlp.h cast DS: D1's KAT bytes

/// `kat_mlph_v4_v1.txt` (D1 s17): every transcript of this build's degree
/// through [`mlph::verify_mlph_v4_ds`] on this crate's chain (spec 2.2 init
/// with the KAT label): ACCEPT with the KAT digest for LOWF (k = 1), TIES
/// (k = 2), EDGE (k = 3); `CastFinal` for the 4 cast-term and 11 B1
/// forgeries; the final atom names equal [`mlph::HEAD_ATOMS`], the limbs,
/// [`mlph::BLOCK_ATOMS`].
#[test]
#[ignore = "needs D1's KAT (D1_MLPH_KAT or R/experiments/wp/S2/D1/kat_mlph_v4_v1.txt)"]
fn mlph_v4_ds_kat_bytes() {
    use crate::fasr_next::field::{ChallengeField, B};
    use crate::fasr_next::site;
    use mlph::{limbs_per_leg, verify_mlph_v4_ds, MlphV4Proof, MlphV4Stmt, BLOCK_ATOMS, HEAD_ATOMS};
    type C = crate::goldilocks::Ext;
    let path = std::env::var("D1_MLPH_KAT")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../../experiments/wp/S2/D1/kat_mlph_v4_v1.txt").into());
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let ce = |s: &str| -> C {
        let c: Vec<B> = s.split(':').map(|h| B::from(u64::from_str_radix(h.trim_start_matches("0x"), 16).unwrap())).collect();
        C::from_coords(&c).expect("K coordinates")
    };
    let lines: Vec<&str> = txt.lines().collect();
    let mut cases: std::collections::HashMap<String, (usize, u32, u32)> = std::collections::HashMap::new();
    for l in lines.iter().filter(|l| l.starts_with("CASE ")) {
        let m = kv(l);
        cases.insert(l.split_whitespace().nth(1).unwrap().to_string(), (m["n_c"].parse().unwrap(), m["F_lo"].parse().unwrap(), m["F"].parse().unwrap()));
    }
    for l in lines.iter().filter(|l| l.starts_with("CAST ")) {
        let name = l.split_whitespace().nth(1).unwrap();
        let k: usize = kv(l)["limbs_per_leg"].parse().unwrap();
        assert_eq!(limbs_per_leg(cases[name].2), k, "{name}: limbs per leg from R = F + 6");
    }
    let (mut ran, mut fails) = (0, Vec::new());
    for (i, l) in lines.iter().enumerate().filter(|(_, l)| l.starts_with("TRANSCRIPT ")) {
        let m = kv(l);
        if m["k"].parse::<usize>().unwrap() != C::DEGREE {
            continue;
        }
        let id = l.split_whitespace().nth(1).unwrap();
        let base = m.get("base").copied().unwrap_or(id);
        let (n_c, f_lo, f) = cases[base];
        let body: Vec<&str> = lines[i + 1..].iter().take_while(|x| !x.starts_with("TRANSCRIPT ") && !x.starts_with("CASE ")).copied().collect();
        let of = |tag: &str| -> Vec<&str> { body.iter().filter(|x| x.starts_with(tag)).copied().collect() };
        let nth = |x: &str, n: usize| x.split_whitespace().nth(n).unwrap().to_string();
        let zeta: Vec<C> = of("ZETA ").iter().map(|x| ce(&nth(x, 3))).collect();
        let lambda_t: Vec<C> = of("LAMBDA_T ").iter().map(|x| ce(&nth(x, 3))).collect();
        let rounds: Vec<Vec<C>> = of("ROUND ").iter().map(|x| { let r = kv(x); vec![ce(r["s0"]), ce(r["s2"]), ce(r["s3"])] }).collect();
        let finals: Vec<C> = of("FINAL ").iter().map(|x| ce(&nth(x, 4))).collect();
        let names: Vec<String> = of("FINAL ").iter().map(|x| nth(x, 3)).collect();
        let k = limbs_per_leg(f);
        let mut want_names: Vec<String> = HEAD_ATOMS.iter().map(|s| s.to_string()).collect();
        for g in ["g1", "g2"] {
            want_names.extend((0..k - 1).map(|j| format!("{g}_l{j}")));
        }
        want_names.extend(BLOCK_ATOMS.iter().map(|s| s.to_string()));
        assert_eq!(names, want_names, "{id}: final atom order");
        let fid = u32::from_str_radix(m["field_id"].trim_start_matches("0x"), 16).unwrap();
        let mut ch = Blake3Chain::new(m["label"].as_bytes(), 0, fid, &[0u8; 32]);
        let z: Vec<C> = (0..zeta.len()).map(|_| C::challenge(&mut ch, Tag::new(b"d1/zeta"))).collect();
        assert_eq!(z, zeta, "{id}: zeta from this crate's chain");
        site::clear_reject();
        let r = verify_mlph_v4_ds::<C, _>(&MlphV4Stmt { n_c, zeta, f, f_lo, lambda_t }, &MlphV4Proof { rounds, finals }, &mut ch);
        let got = match r {
            Some(_) => "ACCEPT".to_string(),
            None => format!("REJECT {:?}", site::last_reject().expect("a refusal names its site")),
        };
        let want_v = nth(of("VERDICT ")[0], 2) + &of("VERDICT ")[0].split_whitespace().skip(3).map(|s| format!(" {s}")).collect::<String>();
        let want_d = nth(of("DIGEST ")[0], 2).trim_start_matches("0x").to_string();
        let dig = hex(&ch.digest()) == want_d;
        println!("V4V mlp.h v4 DS KAT {id} (k {k} limbs/leg): {got}; want {want_v}; digest {}", if dig { "equal" } else { "DIFFERS" });
        if got != want_v || !dig {
            fails.push(id.to_string());
        }
        ran += 1;
    }
    assert_eq!(ran, 18, "3 honest + 4 cast-term + 11 B1 transcripts at k = 3");
    assert!(fails.is_empty(), "{fails:?}");
}

/// The record door: every registered layout passes the statement screen with
/// the shapes of the rule, at `n_g = 1`, both modes; the 4 shapes of the
/// task refuse by name (`PE(1, 4096, L)` for every `L` in 1 to 16 is settled).
#[test]
fn the_screen_accepts_every_registered_layout() {
    assert_eq!(pe_registered().len(), 21);
    for ((b, s, l), model, bound) in pe_registered() {
        assert_eq!(b, 1);
        for mode in [MODE_OPEN, MODE_H1K3E] {
            if mode == MODE_H1K3E && !pe_mode7_ok((b, s, l)) {
                continue;
            }
            let st = stmt((b, s, l), 1, mode, None);
            let r = st.screen();
            assert_eq!(r.ok(), Some((model, bound)), "PE(1, {s}, {l}) mode {mode}");
        }
        assert_eq!(pe_layout((b, s, l)), Some((model, bound)));
    }
    let settled: Vec<u32> = pe_registered().iter().filter(|r| (r.0).1 == 4096).map(|r| (r.0).2).collect();
    assert_eq!(settled, (1..=16).collect::<Vec<u32>>());
    let s128: Vec<u32> = pe_registered().iter().filter(|r| (r.0).1 == 128).map(|r| (r.0).2).collect();
    assert_eq!(s128, vec![1, 2, 3, 4, 16]);
    for shape in [(1, 4096, 0), (1, 4096, 17), (1, 64, 1), (2, 4096, 1)] {
        assert!(pe_layout(shape).is_none(), "{shape:?}");
    }
}

/// `O_end`'s door of record: a statement with the shapes of a registered
/// layout passes `check_end`; the same statement with the boundary moved
/// refuses (the model and boundary shapes pair as in the list).
#[test]
fn the_end_door_accepts_the_registered_shapes_only() {
    use crate::fasr_next::c2p_verify::{check_end, EndStatement};
    for ((_, s, l), model, bound) in pe_registered() {
        for mode in [MODE_OPEN, MODE_H1K3E] {
            let est = EndStatement {
                st: Statement::proof_end_at(model, bound, mode),
                model_root: [0; 32],
                boundary_root: [0; 32],
                weights_hidden: mode == MODE_H1K3E,
            };
            assert!(check_end(&est).is_ok(), "PE(1, {s}, {l}) mode {mode}");
            let moved = EndStatement { st: Statement::proof_end_at(model, (bound.0 + 1, bound.1), mode), ..est };
            assert!(check_end(&moved).is_err(), "moved boundary PE(1, {s}, {l})");
        }
    }
}

/// Mode 7 is refused by name at the 18 new layouts, before any event, and
/// passes at the 3 first layouts (H1-ZK-E is signed there only).
#[test]
fn mode_7_is_refused_by_name_at_the_new_layouts_only() {
    let old = [(1, 128, 1), (1, 128, 16), (1, 4096, 16)];
    let mut refused = 0;
    for (shape, _, _) in pe_registered() {
        let st = stmt(shape, 1, MODE_H1K3E, None);
        let r = st.screen();
        if old.contains(&shape) {
            assert!(r.is_ok(), "{shape:?}");
        } else {
            let e = r.unwrap_err();
            assert_eq!(e.site, V4Site::Statement);
            assert!(e.why.contains(NAME_PE_MODE7), "{shape:?}: {}", e.why);
            refused += 1;
        }
        assert!(stmt(shape, 1, MODE_OPEN, None).screen().is_ok(), "mode 0 at {shape:?}");
    }
    assert_eq!(refused, 18);
}

// ---- E-14: RS14, the row scales bound before the first challenge

fn open_head(shape: (u32, u32, u32)) -> (V4Verifier, TT) {
    let st = stmt(shape, 1, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&st, vec![Vec::new(); shape.2 as usize], [9; 32], [8; 32], None, vec![]));
    let mut v = V4Verifier::new(st, &sec, Doors::Record).unwrap();
    let mut t = TT::new();
    v.absorb_sb14(&mut t).unwrap();
    v.absorb_mr14(&mut t).unwrap();
    v.absorb_br14(&mut t).unwrap();
    (v, t)
}

#[test]
fn t_rs1_rs14_is_one_absorb_of_the_fixed_length_record_right_after_br14() {
    for (shape, len) in [((1u32, 128u32, 1u32), 3_088usize), ((1, 128, 16), 33_808)] {
        let (mut v, mut t) = open_head(shape);
        let n = t.1.len();
        rs_head(&mut v, &mut t).unwrap();
        assert_eq!(t.1.len(), n + 1, "1 absorb_bytes call");
        let rec = &t.1[n];
        assert_eq!((rec.len(), &rec[..8]), (len, &b"FASRRS14"[..]), "{shape:?}");
        assert_eq!(u32::from_le_bytes(rec[8..12].try_into().unwrap()), 2 * shape.2 + 1);
        assert_eq!(u32::from_le_bytes(rec[12..16].try_into().unwrap()), shape.1);
        v.challenge_ok().unwrap();
        // the record is the verifier's: the copy is what it built
        let (f, a, m) = rs_vecs(shape.1, shape.2);
        assert_eq!(v.rs14_copy().unwrap().final_rf, f);
        assert_eq!((&v.rs14_copy().unwrap().attn_r, &v.rs14_copy().unwrap().mlp_rf), (&a, &m));
        // a 2nd RS14 is out of order
        assert!(why_of(&rs_head(&mut v, &mut t)).contains(NAME_ROOT_ORDER));
    }
}

#[test]
fn t_rs4_the_operand_guard_names_and_the_unbound_challenge() {
    let (mut v, mut t) = open_head((1, 128, 1));
    let (f, a, m) = rs_vecs(128, 1);
    // before RS14 there is no copy to check against
    assert!(why_of(&v.check_rs14_operand(0, &f)).contains(NAME_RS_UNBOUND));
    rs_head(&mut v, &mut t).unwrap();
    v.check_rs14_operand(0, &f).unwrap();
    v.check_rs14_operand(1, &a[0]).unwrap();
    v.check_rs14_operand(2, &m[0]).unwrap();
    // the attention and MLP operands swapped, or 1 entry moved
    assert!(why_of(&v.check_rs14_operand(1, &m[0])).contains(NAME_RS_DIFFER));
    let mut bad = a[0].clone();
    bad[5] = bad[5] + Gl::from(1u64);
    assert!(why_of(&v.check_rs14_operand(1, &bad)).contains(NAME_RS_DIFFER));
    assert_eq!(site_of(&v.check_rs14_operand(1, &m[0])), Some(V4Site::Input));
}

#[test]
fn t_rs5_a_vector_set_not_of_the_statements_shape_is_refused_with_no_event() {
    let (f, a, m) = rs_vecs(128, 1);
    type Edit = Box<dyn Fn(&mut Vec<Gl>, &mut Vec<Vec<Gl>>, &mut Vec<Vec<Gl>>)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("2 L vectors (no MLP vector)", Box::new(|_, _, m| m.clear())),
        ("a vector of S - 1 entries", Box::new(|_, a, _| { a[0].pop(); })),
        ("a final vector of S + 1 entries", Box::new(|f, _, _| f.push(f[0]))),
        ("a zero entry", Box::new(|_, a, _| a[0][3] = Gl::from(0u64))),
        ("no vectors at the open profile", Box::new(|f, a, m| { f.clear(); a.clear(); m.clear(); })),
    ];
    for (name, edit) in cases {
        let (mut v, mut t) = open_head((1, 128, 1));
        let n = t.1.len();
        let (mut f2, mut a2, mut m2) = (f.clone(), a.clone(), m.clone());
        edit(&mut f2, &mut a2, &mut m2);
        let e = v.absorb_rs14(&mut t, &f2, &a2, &m2).unwrap_err();
        assert!(e.why.starts_with(NAME_RS_SHAPE), "{name}: {}", e.why);
        assert_eq!(e.site, V4Site::Input, "{name}");
        assert_eq!(t.1.len(), n, "{name}: no event");
        assert!(why_of(&v.challenge_ok()).contains(NAME_RS_UNBOUND), "{name}: still unbound");
    }
    // honest twin
    let (mut v, mut t) = open_head((1, 128, 1));
    v.absorb_rs14(&mut t, &f, &a, &m).unwrap();
}

#[test]
fn t_rs6_plaintext_row_scales_in_a_private_weights_statement_are_refused_with_no_event() {
    let st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    let mk = || {
        let mut v = V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
        let mut t = TT::new();
        v.absorb_sb14(&mut t).unwrap();
        v.absorb_mr14(&mut t).unwrap();
        v.absorb_br14(&mut t).unwrap();
        (v, t)
    };
    let (f, a, m) = rs_vecs(128, 1);
    for (name, fr, ar, mr) in [
        ("all vectors", f.clone(), a.clone(), m.clone()),
        ("final only", f.clone(), vec![Vec::new()], vec![Vec::new()]),
        ("1 attention vector", Vec::new(), a.clone(), vec![Vec::new()]),
    ] {
        let (mut v, mut t) = mk();
        let n = t.1.len();
        let e = v.absorb_rs14(&mut t, &fr, &ar, &mr).unwrap_err();
        assert_eq!((e.site, e.why.as_str()), (V4Site::Input, NAME_RS_PRIVATE), "{name}");
        assert_eq!(t.1.len(), n, "{name}: no event");
    }
    // honest twin: no plaintext, no RS14 event, challenges open after BR14
    let (mut v, mut t) = mk();
    let n = t.1.len();
    v.absorb_rs14(&mut t, &[], &[Vec::new()], &[Vec::new()]).unwrap();
    assert_eq!(t.1.len(), n, "RS14 is absent at policy 0x07");
    v.challenge_ok().unwrap();
}

#[test]
fn t_rs7_a_proof_from_a_prover_without_rs14_is_refused() {
    for (shape, n_g) in [((1u32, 128u32, 1u32), 1u32), ((1, 128, 16), 2)] {
        let good = build(shape, n_g, MODE_OPEN, None);
        let old = build_with(shape, n_g, MODE_OPEN, None, false);
        for (name, b) in [("with RS14", &good), ("old prover (no RS14)", &old)] {
            let sec = section_of(b, &b.wires);
            let n = lambda_of(b).len() + b.end.lin.len();
            let r = run(b, &sec, Fault::None, Some(n));
            println!("V4V RS14 {shape:?} {name}: {}", verdict(&r));
            if b.c_digests == good.c_digests && std::ptr::eq(b, &good) {
                r.expect("honest twin");
            } else {
                // the verifier built and absorbed RS14 itself: C_end from `t`
                // differs, and the first check that reads a challenge refuses
                assert!(matches!(site_of(&r), Some(V4Site::C2p(_))), "{shape:?}: {}", verdict(&r));
            }
        }
    }
}

/// ZKV glue: the joined openings of the port batch become the verifier's own
/// linear claims at the statement layout (11.4 (c2), C2-2).
#[test]
fn joined_openings_become_the_verifiers_own_linear_claims() {
    use crate::fasr_next::c2p_verify::gf::{E as GE, F as GF};
    let pts = |seed: u64, n: usize| -> Vec<GE> {
        (0..n as u64).map(|i| GE([GF::reduce(seed * 977 + 3 * i + 1), GF::reduce(seed + i * i + 5), GF::reduce(seed ^ (i + 11))])).collect()
    };
    let st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    let mut v = V4Verifier::new(st, &sec, Doors::TestShapes).unwrap();
    let (z_rs, y) = (pts(1, 7 + 2 + 4), GE::ONE);
    v.rowscale_joined(&z_rs, y).unwrap();
    let z_lg = pts(2, 17 + 1 + 3);
    v.logit_joined(&z_lg, y).unwrap();
    let lin = &v.lambda().lin;
    assert_eq!(lin.len(), 2);
    assert_eq!((lin[0].terms.len(), lin[1].terms.len()), (3, 5), "2 L + 1 = 3 row-scale terms, 5 logit terms");
    assert_eq!(lin[0], cv::v4::rowscale_claim((1, 128, 1), &z_rs, y).unwrap());
    assert_eq!(lin[1], cv::v4::logit_claim((1, 128, 1), &z_lg, y).unwrap());
    // a joined point of the wrong arity (pad count from the proof) is refused by name
    let e = v.rowscale_joined(&pts(1, 7 + 2), y).unwrap_err();
    assert!(e.why.starts_with(cv::v4::NAME_C2_ARITY), "{}", e.why);
    let e = v.logit_joined(&pts(2, 17 + 1 + 3 + 1), y).unwrap_err();
    assert!(e.why.starts_with(cv::v4::NAME_C2_ARITY), "{}", e.why);
    assert_eq!(v.lambda().lin.len(), 2, "a refused claim leaves Lambda alone");
}

/// FRESH_U Y3: the MSC slot is the statement's, not the caller's.
#[cfg(feature = "field_k3")]
#[test]
fn msc_terms_must_lie_in_the_statements_msc_slot() {
    use crate::fasr_next::msc;
    type C = crate::goldilocks::Ext;
    let g = <C as ark_ff::One>::one() + <C as ark_ff::One>::one();
    for (shape, other) in [((1u32, 128u32, 1u32), (4096u32, 16u32)), ((1, 4096, 16), (128, 1))] {
        let st = stmt(shape, 1, MODE_H1K3E, None);
        let sec = put_f6(&f6_of(&st, vec![vec![]; shape.2 as usize], [0; 32], [8; 32], Some([6; 32]), vec![]));
        let mk = |lay: msc::MscLayout| {
            let mut terms = vec![msc::LinTerm { oracle: 5, offset: 0, log_size: 4, point: vec![g; 4], coef: g }];
            terms.extend(msc::block_terms(g, lay.base()).unwrap());
            msc::LinClaim { terms, value: g }
        };
        let own = msc::MscLayout::pe(shape.1, shape.2).unwrap();
        let theirs = msc::MscLayout::pe(other.0, other.1).unwrap();
        assert_ne!(own.base(), theirs.base());
        let mut v = V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
        assert_eq!(v.msc_layout().unwrap(), own, "the layout comes from the statement");
        v.msc_claim(&mk(own)).expect("honest twin: terms in the statement's msc slot");
        let e = v.msc_claim(&mk(theirs)).unwrap_err();
        assert_eq!((e.site, e.why.as_str()), (V4Site::Input, NAME_MSC_LAYOUT), "{shape:?}");
    }
}

/// FRESH_U Y1: the legacy (unframed) absorbs on `t` in a version-4 proof and
/// their lengths, all fixed by the statement and the schedule.
#[test]
fn v4_legacy_absorbs_on_t_have_schedule_fixed_lengths() {
    let mut lens = std::collections::BTreeSet::new();
    for (shape, n_g) in [((1u32, 128u32, 1u32), 1u16), ((1, 128, 16), 2), ((1, 4096, 16), 1)] {
        for root in [[0u8; 32], [0xAB; 32]] {
            let st = stmt(shape, n_g, MODE_H1K3E, None);
            let sec = put_f6(&f6_of(&st, vec![vec![]; shape.2 as usize], root, root, Some([6; 32]), vec![]));
            let v = V4Verifier::new(st.clone(), &sec, Doors::TestShapes).unwrap();
            // MR14 and BR14: the 53 B record, whatever root and shape
            lens.insert(("MR14", v.model_record().bytes().len()));
            lens.insert(("BR14", v.boundary_record().bytes().len()));
            // SB14: the statement block, fixed by the statement
            lens.insert(("SB14", v.st.sb14().len()));
        }
    }
    lens.insert(("SYNC", SYNC.len()));
    lens.insert(("chain digest", 32));
    let by_name = |n: &str| lens.iter().filter(|(k, _)| *k == n).count();
    for n in ["MR14", "BR14", "SB14", "SYNC", "chain digest"] {
        assert_eq!(by_name(n), 1, "{n}: one length across shapes and roots: {lens:?}");
    }
    assert!(lens.contains(&("MR14", 53)) && lens.contains(&("BR14", 53)));
}

#[test]
fn pad_slot_refuses_a_row_shorter_than_the_pads() {
    assert!(pad_slot(6, 13, 3).is_none(), "2048 << 3 > 2^13");
    assert!(pad_slot(6, 13, 63).is_none(), "shift overflow");
    let (lo, hi) = pad_slot(6, 14, 3).unwrap();
    assert_eq!((lo, hi), (0, 1 << 14));
    assert!(pad_slot(5, 21, 3).is_none(), "model: 2^19 << 3 = 2^22 > 2^21");
    assert!(pad_slot(5, 16, 3).is_none(), "model: the 2,048 form must not fit it");
    assert_eq!(pad_slot(5, 31, 6), Some((2_113_929_216, 1 << 31)), "D16 model slot [2^31 - 2^25, 2^31)");
    assert_eq!(pad_slot(6, 24, 3), Some(((1 << 24) - (2048 << 3), 1 << 24)), "boundary keeps 2,048");
}

/// RSOFF (CC-47, C1a): at 0xF4 the private-weights statement takes `attn_r` and `mlp_rf` in
/// clear and refuses a clear `final_rf` by name; at 0x07 the same bytes are NAME_RS_PRIVATE.
/// Controls: the honest 0xF4 vectors are accepted with no RS14 event; counts are nonzero.
/// The batch opening of the derived claims (value flips) is the composed-proof test (owed at
/// the fix-set tip: it needs a 1-layer 0xF4 whole proof).
#[cfg(all(feature = "field_k3", feature = "stmt_dev"))]
#[test]
fn t_rsoff_clear_row_scales_at_0xf4_only() {
    let mk = |ver: u8| {
        let mut st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
        st.sv.stmt_version = ver;
        let sec = put_f6(&f6_of(&st, vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
        let mut v = V4Verifier::new(st, &sec, Doors::Record).unwrap();
        let mut t = TT::new();
        v.absorb_sb14(&mut t).unwrap();
        v.absorb_mr14(&mut t).unwrap();
        v.absorb_br14(&mut t).unwrap();
        (v, t)
    };
    let f4 = zkml_verifier::fasr_next::STMT_DEV;
    let (_, a, m) = rs_vecs(128, 1);
    let mut checked = 0;
    // honest 0xF4: accepted, no RS14 event, challenges open
    let (mut v, mut t) = mk(f4);
    assert!(v.rs_clear());
    let n = t.1.len();
    v.absorb_rs14(&mut t, &[], &a, &m).expect("honest 0xF4 clear scales accepted");
    assert_eq!(t.1.len(), n, "no RS14 event at 0xF4");
    v.challenge_ok().unwrap();
    checked += 1;
    // refusals at 0xF4, each with its name and no event
    let mut bad_a = a.clone();
    bad_a[0][3] = crate::goldilocks::Goldilocks::from(0u64);
    let mut short_m = m.clone();
    short_m[0].pop();
    let (f, _, _) = rs_vecs(128, 1);
    let cases: Vec<(&str, Vec<_>, Vec<Vec<_>>, Vec<Vec<_>>, &str)> = vec![
        ("final_rf in clear", f.clone(), a.clone(), m.clone(), NAME_RS_FINAL_CLEAR),
        ("attn_r emptied", Vec::new(), vec![Vec::new()], m.clone(), NAME_RS_SHAPE),
        ("mlp_rf emptied", Vec::new(), a.clone(), vec![Vec::new()], NAME_RS_SHAPE),
        ("a zero scale", Vec::new(), bad_a, m.clone(), NAME_RS_SHAPE),
        ("a short vector", Vec::new(), a.clone(), short_m, NAME_RS_SHAPE),
    ];
    for (name, fr, ar, mr, want) in cases {
        let (mut v, mut t) = mk(f4);
        let n = t.1.len();
        let e = v.absorb_rs14(&mut t, &fr, &ar, &mr).unwrap_err();
        assert!(e.why.starts_with(want), "{name}: {}", e.why);
        assert_eq!(t.1.len(), n, "{name}: no event");
        checked += 1;
    }
    // the same bytes at 0x07 (version 4 private): refused by NAME_RS_PRIVATE
    let (mut v, mut t) = mk(STMT_V14);
    assert!(!v.rs_clear());
    let e = v.absorb_rs14(&mut t, &[], &a, &m).unwrap_err();
    assert_eq!((e.site, e.why.as_str()), (V4Site::Input, NAME_RS_PRIVATE));
    checked += 1;
    assert_eq!(checked, 7);
}
