//! RSOFF F2: composed 1-layer whole-proof gates for the 0xF4 clear row scales (CC-47).
//! Own process only: `skel::adopt` is process-global, so run by name with --ignored.
use super::*;
use zkml_reduction::committed_rowscale::CommittedRowscaleOverride;
use zkml_reduction::resident::reduce::masked_port as mp;

const F4: u8 = zkml_verifier::fasr_next::STMT_DEV;

fn adopt_f4() {
    let mut sb = vec![0u8; 16];
    sb[8] = F4;
    zkml_reduction::skel::adopt(zkml_reduction::skel::Stages::default(), F4, Some(sb)).expect("adopt 0xF4");
    mp::set_statement_byte(F4);
}

fn prove_f4(label: &'static [u8]) -> RealisticRun {
    adopt_f4();
    let _o = CommittedRowscaleOverride::on(true);
    prove_realistic_cfg(label, 1, RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() })
}

fn verify_at(run: &RealisticRun, byte: u8, label: &'static str) -> bool {
    mp::set_statement_byte(byte);
    let ok = cert_verify(run, label);
    mp::set_statement_byte(F4);
    ok
}

/// Honest 0xF4 proof: scales in clear, final_rf committed, verifier accepts (its sink
/// arity check n_slots + R + 1 passes inside verify); one tamper per clear vector, the
/// root swap, the final_rf fill and the other bytes are refused; the honest run is the control.
#[test]
#[ignore = "own process (skel::adopt is global): --ignored --test-threads=1 rsoff_f2"]
fn rsoff_f2_composed_one_layer_0xf4_clear_scales() {
    let mut run = prove_f4(b"rsoff-f2");
    let p = &run.out.proof;
    let s = 1usize << run.out.adims.n_s_vars;
    assert!(p.final_rf.is_empty(), "final_rf stays committed (not in clear)");
    assert_eq!((p.attn_r.len(), p.mlp_rf.len()), (1, 1), "one layer of clear scales");
    assert!(p.attn_r[0].len() == s && p.mlp_rf[0].len() == s && s > 0, "S entries per site, nonzero");
    assert!(p.rowscale_root.is_some(), "the committed batch is still present");
    let mut checked = 0usize;
    assert!(verify_at(&run, F4, "rsoff-f2"), "CONTROL: honest 0xF4 accepted");
    checked += 1;

    for site in 0..2usize {
        let (saved, v) = {
            let v = if site == 0 { &mut run.out.proof.attn_r[0] } else { &mut run.out.proof.mlp_rf[0] };
            let saved = v[0];
            v[0] *= B::from(2u64);
            (saved, ())
        };
        let _ = v;
        let ok = verify_at(&run, F4, "rsoff-f2");
        let v = if site == 0 { &mut run.out.proof.attn_r[0] } else { &mut run.out.proof.mlp_rf[0] };
        v[0] = saved;
        assert!(!ok, "a flipped clear scale at site {site} must be refused");
        checked += 1;
    }

    let saved = run.out.proof.rowscale_root.expect("root");
    let mut evil = saved;
    evil[0] ^= 1;
    run.out.proof.rowscale_root = Some(evil);
    let ok = verify_at(&run, F4, "rsoff-f2");
    run.out.proof.rowscale_root = Some(saved);
    assert!(!ok, "a swapped rowscale_root must be refused");
    checked += 1;

    let saved = std::mem::replace(&mut run.out.proof.final_rf, vec![B::from(1u64); s]);
    let ok = verify_at(&run, F4, "rsoff-f2");
    run.out.proof.final_rf = saved;
    assert!(!ok, "final_rf in clear must be refused");
    checked += 1;

    for byte in [0x07u8, 0x00] {
        assert!(!verify_at(&run, byte, "rsoff-f2"), "the same bytes at {byte:#04x} must be refused");
        checked += 1;
    }
    assert!(verify_at(&run, F4, "rsoff-f2"), "CONTROL (after): every mutation was undone");
    assert_eq!(checked, 7, "7 refusal/accept checks ran");
}

/// Child of `rsoff_f2_link_off_line_count_and_refusal_names` (own process: the prover prints
/// RS_LINK_OFF_LINE and the verifier prints `[V4] REFUSED <why> (site)` to stderr). Env:
/// RSOFFT_L = layers, RSOFFT_LINK = 1 (committed-scale link carried) or 0 (control: no link).
/// Marks go to stderr; the parent splits on them.
#[test]
#[ignore = "child of rsoff_f2_link_off_line_count_and_refusal_names: run by it, stderr is parsed"]
fn rsoff_link_child_proof() {
    use std::sync::atomic::Ordering::SeqCst;
    let l: usize = std::env::var("RSOFFT_L").ok().and_then(|v| v.parse().ok()).expect("RSOFFT_L");
    let link = std::env::var("RSOFFT_LINK").is_ok_and(|v| v == "1");
    adopt_f4();
    let _o = CommittedRowscaleOverride::on(link);
    let c0 = crate::resident::reduce::ROWSCALE_PORT_CALLS.load(SeqCst);
    eprintln!("RSOFFT-MARK prove");
    let run = prove_realistic_cfg(b"rsoff-link", l, RealisticCfg { r_frac: 12, derive_scales: true, ..RealisticCfg::default() });
    let calls = crate::resident::reduce::ROWSCALE_PORT_CALLS.load(SeqCst) - c0;
    eprintln!("RSOFFT-MARK proved calls={calls}");
    let mut oks = Vec::new();
    for byte in [F4, 0x07u8, 0x00] {
        eprintln!("RSOFFT-MARK verify {byte}");
        let ok = verify_at(&run, byte, "rsoff-link");
        eprintln!("RSOFFT-MARK verified {byte} ok={ok}");
        oks.push(ok);
    }
    eprintln!("RSOFFT-MARK end");
    assert!(oks[0], "the 0xF4 proof verifies at 0xF4");
}

/// Run the child test in its own process and return its stderr.
fn run_child(layers: usize, link: bool) -> String {
    let name = format!("{}::rsoff_link_child_proof", module_path!().split_once("::").expect("crate prefix").1);
    let out = std::process::Command::new(std::env::current_exe().expect("exe"))
        .args(["--ignored", "--exact", &name, "--nocapture", "--test-threads=1"])
        .env("RSOFFT_L", layers.to_string())
        .env("RSOFFT_LINK", if link { "1" } else { "0" })
        .output()
        .expect("child spawn");
    let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(so.contains("1 passed") && out.status.success(), "child (L {layers}, link {link}) must run 1 test and pass:\n{so}\n{se}");
    se.into_owned()
}

/// The stderr lines of the child between the mark `from` and the next mark.
fn window<'a>(se: &'a str, from: &str) -> Vec<&'a str> {
    let mut on = false;
    let mut v = Vec::new();
    for l in se.lines() {
        if let Some(m) = l.strip_prefix("RSOFFT-MARK ") {
            on = m == from;
        } else if on {
            v.push(l);
        }
    }
    v
}

/// RSOFFT (M-X106 (i), (ii)): a whole 0xF4 proof at L layers prints RS_LINK_OFF_LINE exactly
/// 2L times (1 per port-arm call that carries a link: n1_norm and mlp_norm per layer) and
/// verifies at 0xF4; the same bytes at 0x07 and 0x00 are refused with the FIRST refusal line
/// exactly NAME_RS_LINK at the rowscale site (reduce.rs verify_rowscale_reduce_arm). Controls:
/// the child with no link prints the line 0 times for the same 2L calls; the 0xF4 verify has 0
/// refusal lines. Runs 3 child processes: (L 1, link), (L 2, link), (L 1, no link).
#[test]
#[ignore = "own processes (skel::adopt is global): --ignored --test-threads=1 rsoff_f2"]
fn rsoff_f2_link_off_line_count_and_refusal_names() {
    let line = mp::RS_LINK_OFF_LINE;
    let refused = format!("[V4] REFUSED {} (rowscale)", mp::NAME_RS_LINK);
    let mut checked = 0usize;
    for l in [1usize, 2] {
        let se = run_child(l, true);
        let n = window(&se, "prove").iter().filter(|x| x.trim_end() == line).count();
        assert_eq!(n, 2 * l, "L {l}: RS_LINK_OFF_LINE printed 2L times:\n{se}");
        let pm = se.lines().find(|x| x.starts_with("RSOFFT-MARK proved calls=")).expect("proved mark");
        assert_eq!(pm, format!("RSOFFT-MARK proved calls={}", 2 * l), "L {l}: 2L port-arm calls");
        assert!(se.lines().any(|x| x == "RSOFFT-MARK verified 244 ok=true"), "L {l}: 0xF4 verifies:\n{se}");
        let f4_refusals = window(&se, "verify 244").iter().filter(|x| x.starts_with("[V4] REFUSED")).count();
        assert_eq!(f4_refusals, 0, "L {l}: CONTROL: the accepted 0xF4 verify has 0 refusal lines");
        checked += 3;
        for (byte, tag) in [(7u8, "verify 7"), (0u8, "verify 0")] {
            assert!(se.lines().any(|x| x == format!("RSOFFT-MARK verified {byte} ok=false")), "L {l} byte {byte:#04x}: refused:\n{se}");
            let first = window(&se, tag).into_iter().find(|x| x.starts_with("[V4] REFUSED")).unwrap_or_else(|| panic!("L {l} byte {byte:#04x}: a refusal line:\n{se}"));
            assert_eq!(first, refused, "L {l} byte {byte:#04x}: first refusal is exactly NAME_RS_LINK");
            checked += 1;
        }
    }
    let se = run_child(1, false);
    let n = window(&se, "prove").iter().filter(|x| x.trim_end() == line).count();
    assert_eq!(n, 0, "CONTROL: no link, no line:\n{se}");
    assert!(se.lines().any(|x| x == "RSOFFT-MARK proved calls=2"), "CONTROL: the 2 calls still ran:\n{se}");
    checked += 2;
    assert_eq!(checked, 12, "12 whole-proof checks ran");
}

/// P-CLAIM-285: the prover process never sets the masked-port switch, so its own census over
/// a spill of 0xF4 layers must key the decode on the adopted statement byte. Control: the same
/// spill read without the call does not decode; with it the layer decodes and the census equals
/// the resident one; the switch is restored.
#[test]
#[ignore = "own process (skel::adopt is global): --ignored --test-threads=1 rsoff_f2"]
fn rsoff_f2_prover_spill_roundtrip_0xf4() {
    use zkml_reduction::proof_wire::{census, LayerSpill};
    let run = prove_f4(b"rsoff-spill");
    mp::set_statement_byte(0);
    assert!(!mp::statement(), "the prover process holds the switch off");
    let p = &run.out.proof;
    assert!(!p.layers.is_empty(), "the proof holds layers");
    let dir = std::env::temp_dir().join(format!("zkml-rsoff-spill-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let mut sp = LayerSpill::create(dir.join("layers.spill")).expect("the spill opens");
    for l in &p.layers {
        sp.push(l).expect("the spill writes");
    }
    assert!(sp.layer(0).is_none(), "CONTROL: without the call the 0xF4 layer does not decode");
    let got = crate::proof_wire::census_spilled_at_statement(p, Some(&sp));
    mp::set_statement_byte(F4);
    let want = census(p);
    assert!(sp.layer(0).is_some(), "with the switch keyed on the statement the layer decodes");
    mp::set_statement_byte(0);
    assert!(got.total > 0 && got.total == want.total, "spill census {} equals resident census {}", got.total, want.total);
    assert!(!mp::statement() && mp::statement_byte() == 0, "the switch is restored");
}
