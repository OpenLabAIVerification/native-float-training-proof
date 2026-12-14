//! Statement version 4, prover side: each named refusal exits 2 with the
//! refusal line (name and site) on stderr, before the model is read.
//! Spec v1.4.1 11.1 and the v1.4.2 DRAFT private-prompt row.

use std::process::Command;

fn run(envs: &[(&str, &str)]) -> (i32, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_zkml_prove_to_file"));
    c.arg(std::env::temp_dir().join("st_v14_never_written.zkp"))
        .env_remove("ZKML_PRIVACY_PROFILE")
        .env_remove("ZKML_HIDE")
        .env_remove("ZKML_PRIVATE_PROMPT")
        .env_remove("ZKML_STMT_DESIGN")
        .env("ZKML_STMT_VERSION", "4");
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().expect("run the prover binary");
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn refused(envs: &[(&str, &str)], name: &str) {
    let (rc, err) = run(envs);
    let line = format!("REFUSED {name} (site Statement)");
    assert_eq!(rc, 2, "exit 2 for {name}: {err}");
    assert!(err.lines().any(|l| l == line), "stderr names {name} at the site: {err}");
}

#[test]
fn version_4_without_a_design_is_refused_by_name() {
    refused(&[], "layer design not allowed at statement version 4");
}

#[test]
fn version_4_with_design_0x08_is_refused_by_name() {
    refused(&[("ZKML_STMT_DESIGN", "full")], "layer design not allowed at statement version 4");
}

#[test]
fn version_4_private_prompt_arm_is_refused_before_the_silu_row() {
    // Design 0x18 passes; the private-prompt profile sets WEIGHTS and no token ids.
    refused(
        &[("ZKML_STMT_DESIGN", "full,c2p"), ("ZKML_PRIVACY_PROFILE", "private-prompt")],
        "private-prompt arm at statement version 4",
    );
}

#[test]
fn version_4_with_the_port_ligero_in_the_build_is_refused_by_name() {
    // The SiLU row passes since the swap (11.2); the port Ligero row fires.
    refused(&[("ZKML_STMT_DESIGN", "full,c2p")], "port Ligero at statement version 4");
}

#[test]
fn the_private_prompt_companion_is_not_refused_by_that_row() {
    // Open profile, design 0x18: the next row (port Ligero, build fact) fires instead.
    let (rc, err) = run(&[("ZKML_STMT_DESIGN", "full,c2p")]);
    assert_eq!(rc, 2, "{err}");
    assert!(!err.contains("private-prompt arm"), "{err}");
    // private-weights keeps the public prompt: also not the private-prompt row.
    let (_, err) = run(&[("ZKML_STMT_DESIGN", "full,c2p"), ("ZKML_PRIVACY_PROFILE", "private-weights")]);
    assert!(!err.contains("private-prompt arm"), "{err}");
}

#[test]
fn version_4_schedule_zero_is_refused_by_name() {
    refused(&[("ZKML_STMT_DESIGN", "full,c2p"), ("ZKML_STMT_NG", "0")], "C2' schedule differs from the statement");
}

#[test]
fn version_4_schedule_above_1_in_mode_7_is_not_the_hiding_row() {
    // v1.4.3: n_g > 1 is allowed in mode 7; the port Ligero row (build fact) fires instead.
    let (rc, err) = run(&[("ZKML_STMT_DESIGN", "full,c2p"), ("ZKML_PRIVACY_PROFILE", "private-weights"), ("ZKML_STMT_NG", "8")]);
    assert_eq!(rc, 2, "{err}");
    assert!(!err.contains("C2' schedule"), "{err}");
    assert!(err.contains("port Ligero at statement version 4"), "{err}");
}

#[test]
fn version_2_is_refused_by_name_before_the_model() {
    for v in ["2", " 2 "] {
        let (rc, err) = run(&[("ZKML_STMT_VERSION", v)]);
        assert_eq!(rc, 2, "{err}");
        assert!(
            err.lines().any(|l| l == "REFUSED statement version 2 retired for new proofs"),
            "stderr names the retirement: {err}"
        );
    }
    // The honest twin: version 3 is not that refusal.
    let (_, err) = run(&[("ZKML_STMT_VERSION", "3")]);
    assert!(!err.contains("retired for new proofs"), "{err}");
}
