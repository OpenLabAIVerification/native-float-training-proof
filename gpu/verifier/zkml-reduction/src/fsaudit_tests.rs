//! FSAUDIT task 3: every field of the version-4 statement moves the first
//! challenge of `t` (SHA-256 port transcript) and of the layer chain `C_l`,
//! on the verifier path (`V4Verifier` heads on a real `Transcript`) and on the
//! prover path (the byte builders the prover calls: `sb14_bytes`,
//! `RootRecord::bytes`). A flip is either refused by name before the first
//! event (screen) or moves both first challenges; "same challenge" fails.

use crate::fasr_next::cast_exact::LayerStmt;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E, MODE_OPEN};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::goldilocks::Goldilocks;
use crate::skel::full::FullSection;
use crate::skel::v4v::{put_f6, Doors, V4Stmt, V4Verifier, F6};
use crate::transcript::Transcript;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v13::{LayerDesign, StatementBlock13, StatementVersion, GRID_OCP448, LD_C2P, LD_FULL, TIE_EVEN};
use zkml_verifier::statement_v14::{sb14_bytes, RootKind, RootRecord, STMT_V14};

const LABEL: &[u8] = b"zkml/sound-inference/v1";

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

fn stmt(shape: (u32, u32, u32), n_g: u16, mode: u8) -> V4Stmt {
    let hidden = mode == MODE_H1K3E;
    let mut b = block();
    if hidden {
        b.weights_sha256 = [0; 32];
    }
    V4Stmt {
        sv: StatementVersion { stmt_version: STMT_V14, field_id: FIELD_GF3, sb13: Some(b), n_g: Some(n_g) },
        design: Some(LayerDesign(LD_FULL | LD_C2P)),
        shape,
        mode,
        hiding: HidingPolicy(if hidden { 0x07 } else { 0 }),
        token_ids: true,
        model_root: if hidden { None } else { Some([9; 32]) },
        boundary_root: if hidden { None } else { Some([8; 32]) },
        pins: None,
    }
}

fn section(st: &V4Stmt) -> Vec<u8> {
    let layer = crate::fasr_next::cast_exact::LayerProof {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    };
    let entry = || FullSection {
        roots: Vec::new(),
        denoms: vec![vec![vec![1, 2, 3]]],
        hfracs: Vec::new(),
        proof: layer.clone(),
        opens: Vec::new(),
        c2p: Some(crate::skel::full::C2pPart { main_root: [0; 32], mask_root: (st.mode == MODE_H1K3E).then_some([6; 32]), vals: Vec::new(), opening: Vec::new() }),
    };
    put_f6(&F6 {
        n_g: st.n_g(),
        entries: (0..st.layers()).map(|_| entry()).collect(),
        model_root: st.model_root.unwrap_or([9; 32]),
        boundary_root: st.boundary_root.unwrap_or([8; 32]),
        mask_root: if st.mode == MODE_H1K3E { Some([6; 32]) } else { None },
        end_wire: Vec::new(),
    })
}

/// First squeeze (3 coordinates) of `t` after the statement prefix, and the
/// first squeeze of the layer chain seeded from `t` and the statement.
type First = ([u8; 24], [u8; 24]);

fn coords3(v: Vec<Goldilocks>) -> [u8; 24] {
    use ark_ff::{BigInteger, PrimeField};
    let mut o = [0u8; 24];
    for (i, c) in v.iter().enumerate() {
        o[8 * i..8 * i + 8].copy_from_slice(&c.into_bigint().to_bytes_le()[..8]);
    }
    o
}

fn layer_chain_first(t: &Transcript, st: &V4Stmt, sb14: &[u8]) -> [u8; 24] {
    let lst = LayerStmt {
        layer: 0,
        rt: 24,
        policy: 0,
        casts: Vec::new(),
        reqs: Vec::new(),
        exp: None,
        c2p: true,
        version: STMT_V14,
    };
    // `skel::new_chain` with its process-held inputs given explicitly
    let pd = crate::skel::full::param_digest(&t.digest(), &lst);
    // `skel::new_chain` inits with the process constant POLICY, not the statement byte
    let mut c = Blake3Chain::new_versioned(4, crate::skel::full::FULL_LABEL, crate::skel::POLICY, st.sv.field_id, &pd);
    c.absorb(crate::fasr_next::tags::GLOBAL_STATEMENT, sb14);
    let tag = crate::fasr_next::fs::Tag::new(b"fsaudit/first");
    let v = c.squeeze_coords(tag, 3);
    let mut o = [0u8; 24];
    for (i, x) in v.iter().enumerate() {
        o[8 * i..8 * i + 8].copy_from_slice(&crate::fasr_next::field::canon(*x).to_le_bytes());
    }
    o
}

/// The RS14 vectors both paths absorb right after BR14 (positive dyadics).
fn rs_vecs(s: u32, l: u32) -> (Vec<Goldilocks>, Vec<Vec<Goldilocks>>, Vec<Vec<Goldilocks>>) {
    let one = |slot: u32| -> Vec<Goldilocks> {
        (0..s).map(|i| Goldilocks::from(u64::from(1 + (i * 7 + slot * 13) % 97)) * crate::wide::pow2::<Goldilocks>(-6)).collect()
    };
    (one(0), (0..l).map(|j| one(1 + 2 * j)).collect(), (0..l).map(|j| one(2 + 2 * j)).collect())
}

/// Verifier path: `V4Verifier` absorbs `SB14`, `MR14`, `BR14` on a real `t`.
fn verifier_first(st: &V4Stmt) -> Result<First, String> {
    let sec = section(st);
    let mut v = V4Verifier::new(st.clone(), &sec, Doors::Record).map_err(|e| e.line())?;
    let mut t = Transcript::new(LABEL);
    v.absorb_sb14(&mut t).map_err(|e| e.line())?;
    v.absorb_mr14(&mut t).map_err(|e| e.line())?;
    v.absorb_br14(&mut t).map_err(|e| e.line())?;
    let (_, rows, layers) = st.shape;
    let (f, a, m) = if v.rs_open() { rs_vecs(rows, layers) } else { (Vec::new(), vec![Vec::new(); layers as usize], vec![Vec::new(); layers as usize]) };
    v.absorb_rs14(&mut t, &f, &a, &m).map_err(|e| e.line())?;
    v.challenge_ok().map_err(|e| e.line())?;
    let c = layer_chain_first(&t, st, &st.sb14());
    Ok((coords3(t.squeeze_coords::<Goldilocks>(3)), c))
}

/// Prover path: the byte builders the prover calls, on its own `t`.
fn prover_first(st: &V4Stmt) -> Result<First, String> {
    let (model, boundary) = st.screen().map_err(|e| e.line())?;
    let sb14 = sb14_bytes(st.sv.sb13.as_ref().expect("screened"), st.n_g());
    let rec = |kind, root: [u8; 32], (log_n, log_m)| RootRecord { kind, root, log_n, log_m, mode: st.mode }.bytes();
    let mut t = Transcript::new(LABEL);
    t.absorb_bytes(&sb14);
    t.absorb_bytes(&rec(RootKind::Model, st.model_root.unwrap_or([9; 32]), model));
    t.absorb_bytes(&rec(RootKind::Boundary, st.boundary_root.unwrap_or([8; 32]), boundary));
    if !st.hiding.weights() {
        let (_, rows, layers) = st.shape;
        let (f, a, m) = rs_vecs(rows, layers);
        t.absorb_bytes(&crate::skel::v4port::rs14_record(layers as usize, rows as usize, &f, &a, &m)?);
    }
    let c = layer_chain_first(&t, st, &sb14);
    Ok((coords3(t.squeeze_coords::<Goldilocks>(3)), c))
}

fn flip<'a>(name: &'a str, f: impl Fn(&mut V4Stmt) + 'a) -> (&'a str, Box<dyn Fn(&mut V4Stmt) + 'a>) {
    (name, Box::new(f))
}

#[test]
fn every_statement_field_moves_the_first_challenge_of_t_and_c_l() {
    // L = 16 so that n_g can change; the same base for every flip
    let base = stmt((1, 128, 16), 8, MODE_OPEN);
    let v0 = verifier_first(&base).expect("honest verifier path");
    let p0 = prover_first(&base).expect("honest prover path");
    assert_eq!(v0, p0, "prover and verifier agree on the honest first challenges");
    let sb = |f: fn(&mut StatementBlock13)| move |s: &mut V4Stmt| f(s.sv.sb13.as_mut().unwrap());
    let flips = vec![
        flip("SB14 row 3 fp8_tie", sb(|b| b.fp8_tie ^= 1)),
        flip("SB14 rope_theta", sb(|b| b.rope_theta += 1.0)),
        flip("SB14 llama3 absent", sb(|b| b.llama3 = None)),
        flip("SB14 llama3 factor", sb(|b| b.llama3.as_mut().unwrap().0 += 1.0)),
        flip("SB14 llama3 low_freq", sb(|b| b.llama3.as_mut().unwrap().1 += 1.0)),
        flip("SB14 llama3 high_freq", sb(|b| b.llama3.as_mut().unwrap().2 += 1.0)),
        flip("SB14 llama3 original_max_position", sb(|b| b.llama3.as_mut().unwrap().3 += 1)),
        flip("SB14 row 6 weights_sha256 byte 0", sb(|b| b.weights_sha256[0] ^= 1)),
        flip("SB14 row 6 weights_sha256 byte 31", sb(|b| b.weights_sha256[31] ^= 1)),
        flip("SB14 tokenizer_sha256", sb(|b| b.tokenizer_sha256[7] ^= 1)),
        flip("SB14 chat_template_sha256", sb(|b| b.chat_template_sha256[7] ^= 1)),
        flip("SB14 date_string byte", sb(|b| b.date_string[0] ^= 1)),
        flip("SB14 date_string longer", sb(|b| b.date_string.push(b'x'))),
        flip("SB14 rope_table_digest", sb(|b| b.rope_table_digest[7] ^= 1)),
        flip("SB14 silu_table_digest", sb(|b| b.silu_table_digest[7] ^= 1)),
        flip("SB14 row 13 n_g 8 -> 4", |s| s.sv.n_g = Some(4)),
        flip("SB14 row 13 n_g 8 -> 16", |s| s.sv.n_g = Some(16)),
        flip("design byte (full only)", |s| s.design = Some(LayerDesign(LD_FULL))),
        flip("field_id GF(p^2)", |s| s.sv.field_id = zkml_verifier::statement_v13::FIELD_GL2),
        flip("stmt_version 3", |s| s.sv.stmt_version = 3),
        flip("policy byte 0x07 with mode 0", |s| s.hiding = HidingPolicy(0x07)),
        flip("policy byte 0x01", |s| s.hiding = HidingPolicy(0x01)),
        flip("mode 7 with policy 0x07", |s| {
            s.mode = MODE_H1K3E;
            s.hiding = HidingPolicy(0x07);
            s.model_root = None;
            s.boundary_root = None;
            s.sv.sb13.as_mut().unwrap().weights_sha256 = [0; 32];
        }),
        flip("token ids absent (private prompt)", |s| s.token_ids = false),
        flip("shape S 128 -> 4096", |s| s.shape.1 = 4096),
        flip("shape B 1 -> 2", |s| s.shape.0 = 2),
        flip("shape L 16 -> 1", |s| s.shape.2 = 1),
        flip("MR14 model root byte", |s| s.model_root.as_mut().unwrap()[0] ^= 1),
        flip("BR14 boundary root byte", |s| s.boundary_root.as_mut().unwrap()[0] ^= 1),
    ];
    let honest = |s: &V4Stmt| (verifier_first(s), prover_first(s));
    let t = classify(&base, &flips, &honest);
    t.print("honest");
    assert_eq!(t.tried, flips.len(), "every listed flip was tried");
    assert!(t.tried > 0, "no flips tried");
    assert_eq!(t.tried, t.moved + t.refused.len() + t.other.len() + t.bad.len(), "every flip is in 1 class");
    assert!(t.other.is_empty(), "errors that are not a named refusal: {:#?}", t.other);
    assert!(t.bad.is_empty(), "{:#?}", t.bad);
    assert!(t.moved > 0 && !t.refused.is_empty(), "both classes are exercised");
    for (n, why) in &t.refused {
        assert!(!why.trim().is_empty(), "{n}: refusal with no name");
    }

    // control: the absorb drops rope_theta (the flip is undone before both
    // paths run); the classifier must report exactly that field as unmoved
    let rope0 = base.sv.sb13.as_ref().unwrap().rope_theta;
    let dropped = |s: &V4Stmt| {
        let mut m = s.clone();
        m.sv.sb13.as_mut().unwrap().rope_theta = rope0;
        (verifier_first(&m), prover_first(&m))
    };
    let c = classify(&base, &flips, &dropped);
    c.print("control (rope_theta dropped)");
    assert_eq!(c.tried, t.tried);
    assert_eq!(c.moved + 1, t.moved, "control: moved count is short by 1");
    assert_eq!(c.bad.len(), 1, "control: exactly 1 field reported unmoved: {:#?}", c.bad);
    assert!(c.bad[0].starts_with("SB14 rope_theta:"), "control names the dropped field: {:?}", c.bad);
    assert_eq!(c.refused.len(), t.refused.len(), "control leaves refusals alone");
}

type Pair = (Result<First, String>, Result<First, String>);

#[derive(Default)]
struct Tally {
    tried: usize,
    moved: usize,
    refused: Vec<(String, String)>,
    other: Vec<String>,
    bad: Vec<String>,
}

impl Tally {
    fn print(&self, tag: &str) {
        println!(
            "FSAUDIT BIND COUNTS {tag}: fields tried {}, moved the first challenge {}, refused by name {}, other errors {}, unmoved or differing {}",
            self.tried,
            self.moved,
            self.refused.len(),
            self.other.len(),
            self.bad.len()
        );
        for (n, w) in &self.refused {
            println!("FSAUDIT BIND COUNTS {tag}: refused {n}: {w}");
        }
        for o in &self.other {
            println!("FSAUDIT BIND COUNTS {tag}: OTHER {o}");
        }
    }
}

fn classify(base: &V4Stmt, flips: &[(&str, Box<dyn Fn(&mut V4Stmt) + '_>)], first: &dyn Fn(&V4Stmt) -> Pair) -> Tally {
    let (v0, _) = first(base);
    let v0 = v0.expect("honest verifier path");
    let mut t = Tally::default();
    for (name, f) in flips {
        t.tried += 1;
        let mut s = base.clone();
        f(&mut s);
        let (v, p) = first(&s);
        let line = match (&v, &p) {
            (Ok(a), Ok(b)) if a != b => format!("{name}: prover and verifier first challenges DIFFER"),
            (Ok(a), Ok(_)) if a.0 == v0.0 && a.1 == v0.1 => format!("{name}: first challenge of t and C_l UNCHANGED"),
            (Ok(a), Ok(_)) if a.0 == v0.0 => format!("{name}: first challenge of t UNCHANGED"),
            (Ok(a), Ok(_)) if a.1 == v0.1 => format!("{name}: first challenge of C_l UNCHANGED"),
            (Ok(_), Ok(_)) => {
                t.moved += 1;
                continue;
            }
            (Err(e), Err(e2)) if e.starts_with("REFUSED ") && e2.starts_with("REFUSED ") => {
                t.refused.push((name.to_string(), e.clone()));
                continue;
            }
            (v, p) => {
                t.other.push(format!("{name}: verifier {v:?} prover {p:?}"));
                continue;
            }
        };
        t.bad.push(line);
    }
    t
}

/// RS14 (E-14, INT/errata_v147_open.txt), written from the E-14 text: the
/// record bytes and `t` after it, against `fsaudit_rs14_kat_v1.txt` (made by
/// a python script that shares no code with this test or with the prover).
#[cfg(feature = "field_k3")]
#[test]
fn rs14_kat_bytes_and_t_state_at_1x128x1_and_1x128x16() {
    use ark_ff::Field;
    use sha2::{Digest, Sha256};
    fn rs14(l: u32, s: u32) -> Vec<u8> {
        let n_vec = 2 * l + 1;
        let mut b = b"FASRRS14".to_vec();
        b.extend_from_slice(&n_vec.to_le_bytes());
        b.extend_from_slice(&s.to_le_bytes());
        let inv = Goldilocks::from(1u64 << 20).inverse().unwrap();
        for p in 0..u64::from(n_vec) {
            for r in 0..u64::from(s) {
                let m = 4096 + ((p * 7919 + r * 104729 + 17) % 60000);
                b.extend_from_slice(&crate::fasr_next::field::canon(Goldilocks::from(m) * inv).to_le_bytes());
            }
        }
        b
    }
    let hex = |d: &[u8]| d.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let kat = include_str!("fsaudit_rs14_kat_v1.txt");
    let get = |shape: &str, key: &str| -> String {
        let body = kat.split("SHAPE ").find(|s| s.starts_with(shape)).expect("shape in the KAT");
        body.lines().find_map(|l| l.strip_prefix(key).map(|v| v.trim().split_whitespace().next().unwrap().to_string())).expect(key)
    };
    for (l, n_g, shape) in [(1u32, 1u16, "1x128x1"), (16, 8, "1x128x16")] {
        let st = stmt((1, 128, l), n_g, MODE_OPEN);
        let sec = section(&st);
        let mut v = V4Verifier::new(st.clone(), &sec, Doors::Record).expect("honest");
        let mut t = Transcript::new(LABEL);
        v.absorb_sb14(&mut t).unwrap();
        v.absorb_mr14(&mut t).unwrap();
        v.absorb_br14(&mut t).unwrap();
        assert_eq!(hex(&t.digest()), get(shape, "T_AFTER_BR14 "), "{shape}: t after BR14 (SB14, MR14, BR14 bytes)");
        let r = rs14(l, 128);
        assert_eq!(r.len(), get(shape, "RS14_LEN ").parse::<usize>().unwrap(), "{shape}: length 16 + 8 (2L + 1) S");
        assert_eq!(hex(&Sha256::digest(&r)), get(shape, "RS14_SHA256 "), "{shape}: RS14 bytes");
        t.absorb_bytes(&r);
        assert_eq!(hex(&t.digest()), get(shape, "T_AFTER_RS14 "), "{shape}: t after RS14");
        println!("FSAUDIT RS14 KAT {shape}: RS14 {} B, sha {}, t after RS14 {} OK", r.len(), &get(shape, "RS14_SHA256 ")[..16], &get(shape, "T_AFTER_RS14 ")[..16]);
    }
}

/// H6: every proof-chosen base word is canonical before it can reach `t`
/// (`get_b` refuses p, p + 1, u64::MAX); F7: a proof-chosen count never
/// exceeds the bytes left, so a parse loop is bounded by the file.
#[test]
fn h6_canonical_words_and_f7_counts_are_bounded_by_the_file() {
    use zkml_verifier::wire::{Reader, WireError};
    let p: u64 = 0xFFFF_FFFF_0000_0001;
    for bad in [p, p + 1, u64::MAX] {
        let b = bad.to_le_bytes();
        assert!(matches!(crate::proof_wire::get_b(&mut Reader::new(&b)), Err(WireError::NonCanonical)), "{bad}");
    }
    assert!(crate::proof_wire::get_b(&mut Reader::new(&(p - 1).to_le_bytes())).is_ok());
    for n in [1u64 << 40, u64::MAX, 9] {
        let mut buf = n.to_le_bytes().to_vec();
        buf.extend_from_slice(&[0u8; 8]);
        let r = Reader::new(&buf).vec(crate::proof_wire::get_b);
        assert!(matches!(r, Err(WireError::BadLength)), "count {n} with 8 bytes left");
    }
}

/// H7: the version is in the first absorbed bytes and in the init of `C_l`:
/// `SB13` and `SB14` of one block differ in magic and version byte, and `t`
/// after each differs.
#[test]
fn h7_version_prefix_separates_sb13_and_sb14() {
    let b = block();
    let (s13, s14) = (b.bytes(), sb14_bytes(&b, 1));
    assert_eq!((&s13[..8], s13[8]), (&b"FASRSB13"[..], 3));
    assert_eq!((&s14[..8], s14[8]), (&b"FASRSB14"[..], 4));
    let (mut t3, mut t4) = (Transcript::new(LABEL), Transcript::new(LABEL));
    t3.absorb_bytes(&s13);
    t4.absorb_bytes(&s14);
    assert_ne!(t3.digest(), t4.digest());
}
