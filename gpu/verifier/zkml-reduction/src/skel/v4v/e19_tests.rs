//! E-19 (ZKV2R2/errata r3, section (3)): the 4 port-only SiLU fields of the
//! in-file statement are fixed at statement version 4, refused by name. Vectors
//! T-E19-1 at function level, the order of T-E19-8, the kill switch, the
//! version gate T-E19-3b and the source-text test T-E19-10.

use super::*;
use zkml_verifier::sound_inference::{LayerStatement, SiluIndex, SoundInferenceStatement, SILU_FORMAT_BF16};

fn stmt_of(layers: usize) -> SoundInferenceStatement {
    SoundInferenceStatement { layers: vec![LayerStatement::default(); layers], ..Default::default() }
}

fn why(s: &SoundInferenceStatement) -> String {
    refuse_v4_silu_fields(s).expect_err("refused").why
}

fn named(l: usize, f: &str) -> String {
    format!("{NAME_SILU_V4}: layers[{l}].{f}")
}

/// Vectors V1 to V7b at layers 0, 1 and L - 1 (L = 16), each 1 edit of the
/// honest statement; the honest twin passes first.
#[test]
fn silu_fields_at_version_4_are_refused_by_name() {
    assert!(refuse_v4_silu_fields(&stmt_of(16)).is_ok(), "honest twin");
    let mut n = 0;
    for l in [0usize, 1, 15] {
        let edit = |f: &dyn Fn(&mut LayerStatement)| {
            let mut s = stmt_of(16);
            f(&mut s.layers[l]);
            s
        };
        let cases: Vec<(&str, SoundInferenceStatement)> = vec![
            ("V1 inputs and outputs", edit(&|x| {
                x.mlp_table_inputs = vec![1, 2];
                x.mlp_table_outputs = vec![3, 4];
            })),
            ("V3 inputs only", edit(&|x| x.mlp_table_inputs = vec![1])),
            ("V4 outputs only", edit(&|x| x.mlp_table_outputs = vec![1])),
            ("V5 silu_format 1", edit(&|x| x.silu_format = SILU_FORMAT_BF16)),
            ("V5b silu_format 2", edit(&|x| x.silu_format = 2)),
            ("V5c silu_format 255", edit(&|x| x.silu_format = 255)),
            ("V6 gate_frac 1", edit(&|x| x.silu_index.gate_frac = 1)),
            ("V6b gate_frac MAX", edit(&|x| x.silu_index.gate_frac = u32::MAX)),
            ("V7 gate_shift -1", edit(&|x| x.silu_index.gate_shift = -1)),
            ("V7b gate_shift +1", edit(&|x| x.silu_index.gate_shift = 1)),
            ("V7c gate_shift MIN", edit(&|x| x.silu_index.gate_shift = i64::MIN)),
        ];
        for (what, s) in cases {
            let w = why(&s);
            let field = if what.starts_with("V1") || what.starts_with("V3") {
                "mlp_table_inputs"
            } else if what.starts_with("V4") {
                "mlp_table_outputs"
            } else if what.starts_with("V5") {
                "silu_format"
            } else {
                "silu_index"
            };
            assert_eq!(w, named(l, field), "{what} at layer {l}");
            n += 1;
        }
    }
    println!("ZKV2 E-19 vectors: {n}");
    assert_eq!(n, 33);
}

/// The site is Statement and the printed line is the whole string (T-E19-8).
#[test]
fn silu_refusal_line_and_order() {
    let mut s = stmt_of(4);
    s.layers[3].mlp_table_inputs = vec![1];
    s.layers[0].silu_index = SiluIndex { gate_frac: 1, gate_shift: 0 };
    let r = refuse_v4_silu_fields(&s).unwrap_err();
    assert_eq!(r.site, V4Site::Statement);
    assert_eq!(r.line(), format!("REFUSED {NAME_SILU_V4}: layers[0].silu_index (site Statement)"), "layer-major: layer 0 first");
    let mut s = stmt_of(4);
    s.layers[2].mlp_table_inputs = vec![1];
    s.layers[2].silu_index.gate_frac = 1;
    assert_eq!(why(&s), named(2, "mlp_table_inputs"), "same layer: the first field of the list");
}

/// The kill switch turns the refusal off (the census pairing, T-E19-7); the
/// vectors then pass the function: the fields are unread.
#[test]
fn silu_refusal_has_a_kill_switch() {
    let mut s = stmt_of(2);
    s.layers[1].mlp_table_outputs = vec![9];
    assert!(refuse_v4_silu_fields(&s).is_err());
    kill::E19_OFF.with(|c| c.set(true));
    let off = refuse_v4_silu_fields(&s);
    kill::E19_OFF.with(|c| c.set(false));
    assert!(off.is_ok(), "kill on: accepted");
    assert!(refuse_v4_silu_fields(&s).is_err(), "kill off again: refused");
}

/// Box harness (ignored): from a version-4 file made before E-19 (its SiLU
/// tables are non-empty) write the file vectors of T-E19-1 into ZKV2_E19_OUT:
/// `honest_fixed.zkp` (the 4 fields at their fixed values, the rest of the file
/// untouched) and 1 file per vector at layers 0, 1 and L - 1, each built by
/// re-encoding the statement with the codec and splicing the frame (magic,
/// version, the statement blob, then the original tail), never in place.
/// `e19_files.sh` runs the real binary on each file.
#[test]
#[ignore = "box harness: ZKV2_E19_FILE and ZKV2_E19_OUT"]
fn e19_write_file_vectors() {
    let (src, out) = (std::env::var("ZKV2_E19_FILE").expect("ZKV2_E19_FILE"), std::env::var("ZKV2_E19_OUT").expect("ZKV2_E19_OUT"));
    let bytes = std::fs::read(&src).unwrap();
    // the decoder reads the adopted statement version: adopt it from the auditor's file, as the binary does
    let exp = zkml_verifier::expectation::ModelExpectation::from_bytes(&std::fs::read(std::env::var("ZKV2_E19_EXP").expect("ZKV2_E19_EXP")).unwrap()).unwrap();
    crate::privacy_profile::adopt(exp.profile).unwrap();
    let (svr, design) = (exp.statement_version(), exp.layer_design());
    if svr.sb13.as_ref().is_some_and(|b| b.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448) {
        let _ = crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448);
    }
    let sb = zkml_verifier::statement_v13::first_absorb_v14(svr.sb13.as_ref(), svr.n_g).unwrap();
    crate::skel::adopt(crate::skel::Stages::from_design(design), svr.stmt_version, sb).unwrap();
    let (_sec, end) = crate::skel::read_section_file(&src).unwrap();
    let slen = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    let plen = u64::from_le_bytes(bytes[20 + slen..28 + slen].try_into().unwrap());
    println!("ZKV2 E19 frame: file {} end {end} statement {slen} proof {plen} (28 + slen + plen = {})", bytes.len(), 28 + slen as u64 + plen);
    let (base, _sp) = crate::proof_wire::open_proof_file_bounded(&src, Some(end)).unwrap();
    assert_eq!(&bytes[..12].len(), &12);
    let splice = |s: &SoundInferenceStatement| -> Vec<u8> {
        let nb = s.to_bytes();
        let mut f = bytes[..12].to_vec();
        f.extend_from_slice(&(nb.len() as u64).to_le_bytes());
        f.extend_from_slice(&nb);
        f.extend_from_slice(&bytes[20 + slen..]);
        f
    };
    assert_eq!(splice(&base), bytes, "the splice of the unchanged statement is the file");
    let mut fixed = base.clone();
    for l in &mut fixed.layers {
        l.mlp_table_inputs.clear();
        l.mlp_table_outputs.clear();
        l.silu_format = 0;
        l.silu_index = SiluIndex::default();
    }
    std::fs::create_dir_all(&out).unwrap();
    let w = |name: &str, s: &SoundInferenceStatement| std::fs::write(format!("{out}/{name}.zkp"), splice(s)).unwrap();
    w("honest_fixed", &fixed);
    let n_layers = fixed.layers.len();
    let mut layers = vec![0usize, 1, n_layers - 1];
    layers.sort_unstable();
    layers.dedup();
    layers.retain(|&l| l < n_layers);
    let mut count = 0;
    for &l in &layers {
        let (ti, to) = (base.layers[l].mlp_table_inputs.clone(), base.layers[l].mlp_table_outputs.clone());
        assert!(!ti.is_empty() && ti.len() == to.len(), "the old file carries equal non-empty tables");
        let mut put = |name: &str, f: &dyn Fn(&mut LayerStatement)| {
            let mut s = fixed.clone();
            f(&mut s.layers[l]);
            w(&format!("{name}_l{l}"), &s);
            count += 1;
        };
        put("V1", &|x| {
            x.mlp_table_inputs = ti.clone();
            x.mlp_table_outputs = to.clone();
        });
        put("V2", &|x| {
            x.mlp_table_inputs = ti.clone();
            x.mlp_table_outputs = to.iter().map(|v| v ^ 1).collect();
        });
        put("V3", &|x| x.mlp_table_inputs = ti.clone());
        put("V4", &|x| x.mlp_table_outputs = to.clone());
        put("V5", &|x| x.silu_format = 1);
        put("V5b", &|x| x.silu_format = 2);
        put("V5c", &|x| x.silu_format = 255);
        put("V6", &|x| x.silu_index.gate_frac = 1);
        put("V6b", &|x| x.silu_index.gate_frac = u32::MAX);
        put("V7", &|x| x.silu_index.gate_shift = -1);
        put("V7b", &|x| x.silu_index.gate_shift = 1);
        put("V7c", &|x| x.silu_index.gate_shift = i64::MIN);
    }
    println!("ZKV2 E19 file vectors written: {count} in {out}, layers {layers:?}");
    assert!(count > 0);
}

/// B1a (lead item): open_v4 derives the mode from the file's hiding bit, so the
/// screen's hiding-versus-mode check compares the file with itself; V4Pins.mode
/// is the pin. Both directions are refused by name, the honest twin passes.
#[test]
fn the_pinned_mode_binds_the_profile_of_the_file() {
    use crate::fasr_next::c2p_verify::verify::{MODE_H1K3E, MODE_OPEN};
    use zkml_verifier::expectation::V4Pins;
    use zkml_verifier::statement_v14::{RootKind, RootRecord};
    let shape = (1u32, 128u32, 1u32);
    let (mo, bo) = pe_layout(shape).unwrap();
    let rec = |kind, (log_n, log_m): (u32, u32), mode| RootRecord { kind, root: [9; 32], log_n, log_m, mode };
    let pins = |mode| V4Pins { mode, shape, model: rec(RootKind::Model, mo, mode), boundary: rec(RootKind::Boundary, bo, mode) };
    let mut n = 0;
    for file_mode in [MODE_OPEN, MODE_H1K3E] {
        let mut st = super::tests::stmt(shape, 1, file_mode, Some([9; 32]));
        st.pins = Some(pins(file_mode));
        assert!(st.screen().is_ok(), "honest twin, mode {file_mode}");
        st.pins = Some(pins(if file_mode == MODE_OPEN { MODE_H1K3E } else { MODE_OPEN }));
        let e = st.screen().expect_err("pinned mode differs");
        assert_eq!((e.site, e.why.as_str()), (V4Site::Statement, NAME_PROFILE_MODE), "file mode {file_mode}");
        n += 1;
    }
    assert_eq!(n, 2);
}

/// The domain predicate of the declared row-scale exponents (the panic fix of
/// the statement sweep, wide.rs:30): the edge is FRAC_DOMAIN_MAX and the wire
/// value of the sweep finding (2^30 + 6) is outside.
#[test]
fn rowscale_fracs_domain_predicate() {
    use crate::committed_rowscale::rowscale_fracs_in_domain as ok;
    let max = crate::resident::reduce::FRAC_DOMAIN_MAX;
    assert!(ok(&[]) && ok(&[0, 6, max]), "inside");
    for bad in [max + 1, 1024, (1u32 << 30) + 6, u32::MAX] {
        assert!(!ok(&[0, bad, 0]), "{bad} refused");
        assert!(!ok(&[bad]), "{bad} refused alone");
    }
}

/// N4 and N5 of ARMS60 (class B, port Ligero): at version 4 every port opening
/// site refuses a non-empty opening and a non-zero root by name, and the honest
/// twin (empty opening, zero root) of each site is accepted, so a vacuous
/// refusal cannot pass.
#[test]
fn every_port_ligero_site_refuses_a_root_or_an_opening_by_name_and_accepts_its_honest_twin() {
    use crate::goldilocks::Ext as PE;
    use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt};
    use crate::skel::v4port::{self, Site};
    use ark_ff::{One, Zero};
    use zkml_verifier::statement_v14::NAME_PORT_LIGERO;
    let pcs = LigeroPcs { queries: 8 };
    let empty = || LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let full = || LigeroProofExt::from_wire_parts(vec![PE::one()], Vec::new());
    let mut t = crate::transcript::Transcript::new(b"zkv2-n4");
    let sites = [
        Site::Wq,
        Site::Wo,
        Site::Wk,
        Site::Wv,
        Site::Gate,
        Site::Up,
        Site::Down,
        Site::Unembed,
        Site::Embed,
        Site::X0,
        Site::RowscaleMult,
        Site::LimbMult,
    ];
    let n_vars = 3;
    let z: Vec<PE> = (0..n_vars as u64).map(|i| (0..=i + 1).fold(PE::zero(), |a, _| a + PE::one())).collect();
    let run = |site: Site, c: &LigeroCommitment, proof: &LigeroProofExt, t: &mut crate::transcript::Transcript| {
        v4port::force(Some(true));
        v4port::begin();
        v4port::set_layer(0);
        let ok = v4port::open(&pcs, site, c, &z, PE::one(), proof, n_vars, t);
        let end = v4port::end();
        v4port::force(None);
        (ok, end)
    };
    let mut n = 0;
    for site in sites {
        let (ok, end) = run(site, &v4port::placeholder(), &empty(), &mut t);
        assert!(ok && end.is_ok(), "honest twin accepted at {site:?}: {end:?}");
        let (ok, end) = run(site, &v4port::placeholder(), &full(), &mut t);
        assert!(!ok, "{site:?}: opening");
        assert_eq!(end.unwrap_err(), format!("{NAME_PORT_LIGERO}: opening at {site:?}"));
        let (ok, end) = run(site, &LigeroCommitment::open([1; 32]), &empty(), &mut t);
        assert!(!ok, "{site:?}: root");
        assert_eq!(end.unwrap_err(), format!("{NAME_PORT_LIGERO}: root at {site:?}"));
        n += 1;
    }
    assert_eq!(n, 12);
}

// ---- r6 harness (E-19 text of record, T-E19-1): entry (i) in process after adopt,
// preflight_v4 in a process that never adopted, entry (ii) in a child process whose
// stderr carries the E-19 line. Box harness: each test is ignored and runs alone
// in its own process (one_test.sh style: --exact --ignored), never by test order.

fn e19_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name}"))
}

/// The auditor's inputs of the file route from the expectation, without adopting.
fn e19_inputs() -> (zkml_verifier::expectation::ModelExpectation, zkml_verifier::statement_v13::StatementVersion) {
    let exp = zkml_verifier::expectation::ModelExpectation::from_bytes(&std::fs::read(e19_env("ZKV2_E19_EXP")).unwrap()).unwrap();
    let svr = exp.statement_version();
    if svr.sb13.as_ref().is_some_and(|b| b.fp8_grid == zkml_verifier::statement_v13::GRID_OCP448) {
        let _ = crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448);
    }
    crate::privacy_profile::adopt(exp.profile).unwrap();
    (exp, svr)
}

fn e19_adopt(exp: &zkml_verifier::expectation::ModelExpectation, svr: &zkml_verifier::statement_v13::StatementVersion) {
    let sb = zkml_verifier::statement_v13::first_absorb_v14(svr.sb13.as_ref(), svr.n_g).unwrap();
    crate::skel::adopt(crate::skel::Stages::from_design(exp.layer_design()), svr.stmt_version, sb).unwrap();
}

fn e19_vector_files(dir: &str) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "zkp"))
        .map(|p| (p.file_stem().unwrap().to_string_lossy().into_owned(), p.to_string_lossy().into_owned()))
        .collect();
    v.sort();
    v
}

/// The refusal name a vector file must get (the field of its first fault).
fn e19_want(name: &str) -> String {
    let (v, l) = name.split_once("_l").expect("V<n>_l<layer>");
    let field = match v {
        "V1" | "V2" | "V3" => "mlp_table_inputs",
        "V4" => "mlp_table_outputs",
        "V5" | "V5b" | "V5c" => "silu_format",
        _ => "silu_index",
    };
    format!("{NAME_SILU_V4}: layers[{l}].{field}")
}

/// Entry (i), in process, after skel::adopt: open_v4 refuses each vector by the
/// exact name and accepts the honest-fixed file; with E19_OFF on the vectors open.
#[test]
#[ignore = "box harness: ZKV2_E19_DIR, ZKV2_E19_EXP; run alone with --exact --ignored"]
fn e19_r6_entry_i_open_v4_in_process() {
    let (exp, svr) = e19_inputs();
    e19_adopt(&exp, &svr);
    let (design, pins) = (Some(exp.layer_design()), exp.v4_pins());
    let files = e19_vector_files(&e19_env("ZKV2_E19_DIR"));
    let open = |path: &str| {
        let r = open_v4(path, &svr, design, pins, Doors::TestShapes).map(|_| ());
        crate::skel::v4drv::take();
        r
    };
    let (mut refused, mut honest, mut killed) = (0, 0, 0);
    for (name, path) in &files {
        if name == "honest_fixed" {
            open(path).expect("the honest-fixed file passes open_v4");
            honest += 1;
            continue;
        }
        let e = open(path).expect_err(name);
        assert_eq!((e.site, e.why), (V4Site::Statement, e19_want(name)), "{name}");
        refused += 1;
    }
    kill::E19_OFF.with(|c| c.set(true));
    for (name, path) in files.iter().filter(|(n, _)| n != "honest_fixed") {
        open(path).unwrap_or_else(|e| panic!("kill row {name}: {}", e.line()));
        killed += 1;
    }
    kill::E19_OFF.with(|c| c.set(false));
    println!("ZKV2 E19 r6 entry (i): refused {refused}, honest {honest}, kill rows open {killed}");
    assert!(refused > 0 && honest == 1 && killed == refused);
}

/// preflight_v4 in a process in which skel::adopt was never called: the honest-fixed
/// file passes E-19 there (the next refusal is NAME_NO_V4_PINS with pins None), and
/// every vector is refused by the E-19 name (a Shape refusal reads as a failure).
#[test]
#[ignore = "box harness: ZKV2_E19_DIR, ZKV2_E19_EXP; run alone with --exact --ignored"]
fn e19_r6_preflight_without_adopt() {
    assert_eq!(crate::skel::stmt_version(), 2, "this process never adopted");
    let (exp, svr) = e19_inputs();
    let design = Some(exp.layer_design());
    // In a process that never adopted, a statement with NON-EMPTY SiLU tables cannot be
    // decoded (the table entries are read at the adopted field): V1 to V4 come back as
    // 'undecodable' at site Shape, before E-19 can see them. That is measured here, not
    // assumed; the vectors that decode (V5 to V7, and the honest-fixed file) show the
    // preflight order: E-19 first, then NAME_NO_V4_PINS.
    let mut out: Vec<(String, V4Site, String)> = Vec::new();
    for (name, path) in e19_vector_files(&e19_env("ZKV2_E19_DIR")) {
        let e = preflight_v4(&path, &svr, design, None).expect_err(&name);
        println!("ZKV2 E19 r6 preflight {name}: site {:?}: {}", e.site, e.why);
        out.push((name, e.site, e.why));
    }
    let named = out.iter().filter(|(_, s, w)| *s == V4Site::Statement && w.starts_with(NAME_SILU_V4)).count();
    let honest = out.iter().find(|(n, _, _)| n == "honest_fixed").expect("honest-fixed file");
    let undecodable = out.iter().filter(|(_, s, w)| *s == V4Site::Shape && w.starts_with("undecodable")).count();
    println!("ZKV2 E19 r6 preflight (never adopted): {} files, {named} E-19 names, {undecodable} undecodable at site Shape, honest-fixed: {:?}", out.len(), honest.2);
    if honest.2 == NAME_NO_V4_PINS {
        // the vector can be run: every vector is refused by its E-19 name, never by the decoder
        assert!(out.iter().filter(|(n, _, _)| n != "honest_fixed").all(|(n, s, w)| *s == V4Site::Statement && *w == e19_want(n)));
    } else {
        // MEASURED: the proof scan of open_v4 reads the adopted version (proof_wire round_form_b,
        // stmt_version() >= 4), so no v4 file decodes in a process that never adopted, the honest-fixed
        // file included. The text's positive control cannot hold; the gate on the version parameter
        // is carried by open_v4_calls_the_silu_refusal_first (no global read in open_v4).
        assert_eq!(undecodable, out.len(), "every file is undecodable without adoption");
        println!("ZKV2 E19 r6 preflight: NOT REALIZABLE without adoption (all {} files undecodable at site Shape)", out.len());
    }
    assert_eq!(crate::skel::stmt_version(), 2, "still never adopted");
}

/// Entry (ii), child side: adopt, open_v4 on the HONEST-fixed file, edit the returned
/// statement in memory (ZKV2_E19_VEC names the vector), call the streamed entry: false.
#[test]
#[ignore = "child of e19_r6_entry_ii_parent"]
fn e19_r6_entry_ii_child() {
    use crate::resident::model::sound::LayerSource;
    let (exp, svr) = e19_inputs();
    e19_adopt(&exp, &svr);
    let (stmt0, streamed) = open_v4(&e19_env("ZKV2_E19_FILE"), &svr, Some(exp.layer_design()), exp.v4_pins(), Doors::TestShapes)
        .unwrap_or_else(|e| panic!("{}", e.line()));
    let mut stmt = stmt0;
    let l = e19_env("ZKV2_E19_LAYER").parse::<usize>().unwrap();
    let ls = &mut stmt.layers[l];
    match e19_env("ZKV2_E19_VEC").as_str() {
        "V1" => {
            ls.mlp_table_inputs = vec![1, 2];
            ls.mlp_table_outputs = vec![3, 4];
        }
        "V3" => ls.mlp_table_inputs = vec![1],
        "V4" => ls.mlp_table_outputs = vec![1],
        "V5" => ls.silu_format = 1,
        "V6" => ls.silu_index.gate_frac = 1,
        "V7" => ls.silu_index.gate_shift = -1,
        "HONEST" => {}
        other => panic!("vector {other}"),
    }
    let fetch = |i: usize| streamed.layer(i);
    let ok = crate::verifier_boundary::verify_sound_inference_streamed_sv(
        &stmt,
        svr.sb13.as_ref(),
        &streamed.proof,
        &LayerSource::Streamed { n: streamed.len(), fetch: &fetch, probes: streamed.probes() },
    );
    println!("ZKV2 E19 child returned {ok}");
    // the honest child only has to print no E-19 line (the parent checks stderr); the
    // vectors must read false
    assert!(e19_env("ZKV2_E19_VEC") == "HONEST" || !ok, "the streamed entry verdict");
}

/// Entry (ii), parent side: 1 child process per vector; the E-19 line is read from the
/// child's stderr and the vector fails when the line is absent. The HONEST child prints none.
#[test]
#[ignore = "box harness: ZKV2_E19_FILE (honest-fixed), ZKV2_E19_EXP; run alone with --exact --ignored"]
fn e19_r6_entry_ii_parent() {
    let exe = std::env::current_exe().unwrap();
    let layer = std::env::var("ZKV2_E19_LAYER").unwrap_or_else(|_| "0".into());
    let run = |vec: &str| {
        std::process::Command::new(&exe)
            .args(["--exact", "skel::v4v::e19_tests::e19_r6_entry_ii_child", "--ignored", "--nocapture", "--test-threads=1"])
            .env("ZKV2_E19_VEC", vec)
            .env("ZKV2_E19_LAYER", &layer)
            .output()
            .unwrap()
    };
    let mut n = 0;
    for (vec, field) in [
        ("V1", "mlp_table_inputs"),
        ("V3", "mlp_table_inputs"),
        ("V4", "mlp_table_outputs"),
        ("V5", "silu_format"),
        ("V6", "silu_index"),
        ("V7", "silu_index"),
    ] {
        let out = run(vec);
        let err = String::from_utf8_lossy(&out.stderr);
        let line = format!("REFUSED {NAME_SILU_V4}: layers[{layer}].{field} (site Statement)");
        assert!(out.status.success(), "{vec}: child failed: {err}");
        assert!(err.lines().any(|l| l == line), "{vec}: the E-19 line is absent from the child's stderr: {err}");
        n += 1;
    }
    let honest = run("HONEST");
    let err = String::from_utf8_lossy(&honest.stderr);
    assert!(honest.status.success() && !err.contains(NAME_SILU_V4), "honest child: no E-19 line: {err}");
    println!("ZKV2 E19 r6 entry (ii): {n} vectors, E-19 line read from the child's stderr");
    assert_eq!(n, 6);
}

/// N1 to N3 of ARMS60 (class B), box harness: from the honest 1-layer golden, decode the
/// whole proof in memory, edit ONE field of the port layer that an honest version-4 file
/// leaves skipped or empty, re-encode (to_file_bytes) and re-attach the skel section tail.
/// The control is the unchanged re-encode, which must equal the frame byte for byte.
/// `arms_files.sh` runs the real binary on each file: REFUSED (rc 1), never 101, never VERIFIED.
#[test]
#[ignore = "box harness: ZKV2_E19_FILE, ZKV2_E19_EXP, ZKV2_E19_OUT"]
fn arms_write_mutant_files() {
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use crate::resident::mlp::sound::GateCastProof;
    use crate::resident::model::sound::ModelSoundProof;
    let (src, out) = (e19_env("ZKV2_E19_FILE"), e19_env("ZKV2_E19_OUT"));
    let bytes = std::fs::read(&src).unwrap();
    let (exp, svr) = e19_inputs();
    e19_adopt(&exp, &svr);
    let (_sec, end) = crate::skel::read_section_file(&src).unwrap();
    let (end, tail) = (end as usize, bytes[end as usize..].to_vec());
    let (stmt, proof) = crate::proof_wire::from_file_bytes(&bytes[..end]).expect("decode the whole proof");
    assert_eq!(crate::proof_wire::to_file_bytes(&stmt, &proof), bytes[..end].to_vec(), "the unchanged re-encode equals the frame");
    assert_eq!(proof.layers.len(), 1, "a 1-layer golden");
    std::fs::create_dir_all(&out).unwrap();
    let write = |name: &str, f: &dyn Fn(&mut ModelSoundProof)| {
        let (_s, mut p) = crate::proof_wire::from_file_bytes(&bytes[..end]).unwrap();
        f(&mut p);
        let mut b = crate::proof_wire::to_file_bytes(&stmt, &p);
        b.extend_from_slice(&tail);
        std::fs::write(format!("{out}/{name}.zkp"), b).unwrap();
    };
    write("control_unchanged", &|_| {});
    let f8 = || vec![(false, 1u64, Fp8::ZERO)];
    let b16 = || vec![(false, 1u64, Bf16::ZERO)];
    let mut n = 0;
    let mut go = |name: &str, f: &dyn Fn(&mut ModelSoundProof)| {
        write(name, f);
        n += 1;
    };
    // N1: a revealed entry at each cast site of the port layer (version 4 has none)
    go("N1_x3_cast_revealed", &|p| p.layers[0].mlp.x3_cast.cast.revealed = b16());
    go("N1_out_cast_revealed", &|p| p.layers[0].mlp.out_cast.cast.revealed = b16());
    go("N1_h_cast_revealed", &|p| p.layers[0].mlp.mlp.h_cast.cast.revealed = f8());
    go("N1_xc_cast_revealed", &|p| p.layers[0].mlp.mlp.cast.cast.revealed = b16());
    go("N1_normed_cast_revealed", &|p| {
        let mut c = crate::resident::reduce::CastReduceProof::<Fp8>::skipped();
        c.cast.revealed = f8();
        p.layers[0].mlp.mlp.normed_cast = Some(c);
    });
    go("N1_x2_cast_revealed", &|p| p.layers[0].attn.x2_cast.cast.revealed = b16());
    go("N1_n1_cast_revealed", &|p| p.layers[0].attn.n1_cast.cast.revealed = f8());
    go("N1_k_cast_revealed", &|p| p.layers[0].attn.kv[0].k_cast.cast.revealed = f8());
    go("N1_v_cast_revealed", &|p| p.layers[0].attn.kv[0].v_cast.cast.revealed = f8());
    go("N1_q_cast_revealed", &|p| p.layers[0].attn.heads[0].q_cast.cast.revealed = f8());
    go("N1_gate_cast_site_revealed", &|p| {
        let mut c = crate::resident::reduce::CastReduceProof::<Fp8>::skipped();
        c.cast.revealed = f8();
        p.layers[0].mlp.mlp.gate_cast = Some(GateCastProof { frac: 0, cast: c });
    });
    // N3: the MLP lookup arms
    go("N3_gate_cast_some", &|p| {
        p.layers[0].mlp.mlp.gate_cast = Some(GateCastProof { frac: 0, cast: crate::resident::reduce::CastReduceProof::<Fp8>::skipped() })
    });
    go("N3_lookup_perm_nonempty", &|p| p.layers[0].mlp.mlp.lookup.lookup.perm = vec![0]);
    println!("ZKV2 ARMS mutant files written: {n} (+ the control) in {out}");
}

// ---- B1 names, box harness (M-CLAIM-32): the real verifier entry on a decoded honest
// 1-layer version-4 file with ONE field edited in memory; the first refusal is read
// from the driver. Honest control first; kill = the check removed in a scratch copy.

/// Verify the honest file (`edit` None) or an edited copy through
/// `verify_sound_inference_streamed_sv`; (verdict, first refusal).
fn b1t_run(
    exp: &zkml_verifier::expectation::ModelExpectation,
    svr: &zkml_verifier::statement_v13::StatementVersion,
    edit: Option<&dyn Fn(&mut crate::resident::model::sound::ModelSoundProof)>,
) -> (bool, Option<Refused>) {
    use crate::resident::model::sound::LayerSource;
    let src = e19_env("ZKV2_E19_FILE");
    let bytes = std::fs::read(&src).unwrap();
    let (stmt, _streamed) = open_v4(&src, svr, Some(exp.layer_design()), exp.v4_pins(), Doors::TestShapes)
        .unwrap_or_else(|e| panic!("open_v4: {}", e.line()));
    let (_sec, end) = crate::skel::read_section_file(&src).unwrap();
    let (_s, mut p) = crate::proof_wire::from_file_bytes(&bytes[..end as usize]).expect("decode the whole proof");
    assert_eq!(p.layers.len(), 1, "a 1-layer file");
    if let Some(f) = edit {
        f(&mut p);
    }
    let ok = crate::verifier_boundary::verify_sound_inference_streamed_sv(
        &stmt,
        svr.sb13.as_ref(),
        &p,
        &LayerSource::Resident(&p.layers),
    );
    let first = crate::skel::v4drv::refusal();
    crate::skel::v4drv::take();
    (ok, first)
}

fn b1t_name_test(edit: &dyn Fn(&mut crate::resident::model::sound::ModelSoundProof), name: &str, what: &str) {
    let (exp, svr) = e19_inputs();
    e19_adopt(&exp, &svr);
    let (ok, first) = b1t_run(&exp, &svr, None);
    assert!(ok && first.is_none(), "honest control must accept: {first:?}");
    let (ok, first) = b1t_run(&exp, &svr, Some(edit));
    let why = first.map(|r| r.why);
    println!("ZKV2 B1T {what}: honest accepted, edited verdict {ok}, first refusal {why:?}");
    assert!(!ok, "{what}: the edited proof must be refused");
    assert_eq!(why.as_deref(), Some(name), "{what}: refused by its own name");
}

/// NAME_B1_STUB (resident/mlp/sound.rs, the `(None, _)` arm): h_committed missing.
#[test]
#[ignore = "box harness: ZKV2_E19_FILE (honest open 1x128x1 v4), ZKV2_E19_EXP; run alone with --exact --ignored"]
fn b1t_missing_h_committed_is_refused_by_name_at_its_site() {
    b1t_name_test(
        &|p| p.layers[0].mlp.mlp.h_committed = None,
        crate::resident::mlp::sound::NAME_B1_STUB,
        "h_committed None",
    );
}

/// NAME_ROWSCALE_FRAC (resident/model/sound.rs): a row-scale exponent out of domain.
#[test]
#[ignore = "box harness: ZKV2_E19_FILE (honest private 1x128x1 v4 with row scales), ZKV2_E19_EXP; run alone"]
fn b1t_rowscale_frac_outside_the_domain_is_refused_by_name() {
    b1t_name_test(
        &|p| {
            assert!(!p.rowscale_fracs.is_empty(), "this file carries committed row scales");
            p.rowscale_fracs[0] = crate::resident::reduce::FRAC_DOMAIN_MAX + 1;
        },
        crate::skel::v4port::NAME_ROWSCALE_FRAC,
        "rowscale frac out of domain",
    );
}

/// [`b1t_run`] with an edit on the opened STATEMENT (door 1 reads `declared.avn` there).
fn b1t_run_stmt(
    exp: &zkml_verifier::expectation::ModelExpectation,
    svr: &zkml_verifier::statement_v13::StatementVersion,
    edit: Option<&dyn Fn(&mut zkml_verifier::sound_inference::SoundInferenceStatement)>,
) -> bool {
    use crate::resident::model::sound::LayerSource;
    let src = e19_env("ZKV2_E19_FILE");
    let bytes = std::fs::read(&src).unwrap();
    let (mut stmt, _streamed) = open_v4(&src, svr, Some(exp.layer_design()), exp.v4_pins(), Doors::TestShapes)
        .unwrap_or_else(|e| panic!("open_v4: {}", e.line()));
    let (_sec, end) = crate::skel::read_section_file(&src).unwrap();
    let (_s, p) = crate::proof_wire::from_file_bytes(&bytes[..end as usize]).expect("decode the whole proof");
    assert_eq!(p.layers.len(), 1, "a 1-layer file");
    if let Some(f) = edit {
        f(&mut stmt);
    }
    let ok = crate::verifier_boundary::verify_sound_inference_streamed_sv(
        &stmt,
        svr.sb13.as_ref(),
        &p,
        &LayerSource::Resident(&p.layers),
    );
    crate::skel::v4drv::take();
    ok
}

/// Port-transcript squeeze events so far (fs_trace file of this process).
#[cfg(feature = "fs_trace")]
fn t_squeezes() -> usize {
    crate::fs_trace::flush();
    let base = std::env::var("ZKML_FS_TRACE").expect("ZKML_FS_TRACE=<path>");
    let f = format!("{base}.{}", std::process::id());
    std::fs::read_to_string(f).map_or(0, |t| {
        t.lines()
            .filter(|l| matches!(l.split('\t').nth(1), Some("squeeze_coords" | "challenge_field_element")))
            .count()
    })
}
#[cfg(not(feature = "fs_trace"))]
fn t_squeezes() -> usize {
    panic!("build with --features fs_trace (the squeeze counter of T-E26-13 (c))")
}

/// Door 1 (E-26 R1, resident/model/sound.rs after `validate_exponent_rows`): avn None at
/// version >= 4 is refused with `last_reject == Site::Statement` and 0 squeezes on `t`;
/// the honest proof squeezes > 0 (positive control, R-295). T-E26-13 (a) and (c).
#[test]
#[ignore = "box harness: ZKV2_E19_FILE (honest 1-layer v4 head-domain file), ZKV2_E19_EXP, ZKML_FS_TRACE=<path>, --features field_k3,fs_trace; run alone"]
fn b1t_door1_u_domain_statement_is_refused_at_site_statement_with_0_squeezes() {
    use crate::fasr_next::site::{clear_reject, last_reject};
    // U-domain head num (frac V + frac Wo_h) and attn = max(x, num) of the F2 file: both rows precede door 1
    const NUM_U: u32 = 27;
    let (exp, svr) = e19_inputs();
    e19_adopt(&exp, &svr);
    assert!(crate::skel::stmt_version() >= zkml_verifier::fasr_next::STMT_V4, "version >= 4 adopted");
    clear_reject();
    let s0 = t_squeezes();
    assert!(b1t_run_stmt(&exp, &svr, None), "honest control must accept");
    let honest_sq = t_squeezes() - s0;
    assert_eq!(last_reject(), None, "the honest run records no refusal");
    assert!(honest_sq > 0, "positive control: the honest proof squeezes on t ({honest_sq})");
    let s1 = t_squeezes();
    let ok = b1t_run_stmt(&exp, &svr, Some(&|s| {
        assert!(s.layers[0].declared.avn.is_some(), "the honest file is head domain");
        s.layers[0].declared.avn = None;
        let n = s.layers[0].declared.num.len();
        s.layers[0].declared.num = vec![NUM_U; n];
        s.layers[0].declared.attn = NUM_U;
    }));
    let refused_sq = t_squeezes() - s1;
    let site = last_reject();
    println!(
        "ZKV2 B2 door 1: verdict {ok}, last_reject {site:?}, squeezes at refusal {refused_sq} (honest {honest_sq})"
    );
    assert!(!ok, "avn None at version 4 must be refused");
    assert_eq!(site, Some(crate::fasr_next::site::Site::Statement), "door 1 is Site::Statement");
    assert_eq!(refused_sq, 0, "door 1 refuses before the first squeeze on t");
}
