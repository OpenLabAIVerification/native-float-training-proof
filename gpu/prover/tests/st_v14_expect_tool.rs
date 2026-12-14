//! Statement version 4, the auditor's expectation tool (`zkml_expect_from_model`):
//! the version-4 design is allowed, the named refusals fire before the pin file
//! is read, and the pins come out in the file. Out of process, as an auditor runs it.
//! The positive path on a real checkpoint (mode 0 roots) runs on a box, not here.

use std::process::Command;

fn run(envs: &[(&str, &str)]) -> (i32, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_zkml_expect_from_model"));
    c.arg(std::env::temp_dir().join("st_v14_expect_never_written.zkexp"))
        .arg("--out-token")
        .arg("0")
        .env_remove("ZKML_PRIVACY_PROFILE")
        .env_remove("ZKML_HIDE")
        .env_remove("ZKML_AUDIT_DESIGN")
        .env_remove("ZKML_STMT_DESIGN")
        .env_remove("ZKML_STMT_MANIFEST")
        .env_remove("ZKML_LLAMA_ZKLL")
        .env("ZKML_STMT_VERSION", "4");
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().expect("run the expectation tool");
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stderr).into_owned())
}

const DESIGN: &str = "layer design not allowed at statement version 4";

#[test]
fn the_version_4_design_is_the_default_and_no_longer_refused() {
    // The statement holds the design: unset is 0x18. The first refusal is now
    // the missing pin file, which is the next read after the design.
    let (rc, err) = run(&[]);
    assert_eq!(rc, 2, "{err}");
    assert!(!err.contains(DESIGN), "the design must not be refused: {err}");
    assert!(err.contains("ZKML_STMT_MANIFEST"), "the pin file is the next read: {err}");
    // Spelled out, it is the same design.
    let (rc, err) = run(&[("ZKML_AUDIT_DESIGN", "full,c2p")]);
    assert_eq!(rc, 2, "{err}");
    assert!(!err.contains(DESIGN) && err.contains("ZKML_STMT_MANIFEST"), "{err}");
}

#[test]
fn another_design_is_refused_by_name_with_the_honest_twin_above() {
    for d in ["full"] {
        let (rc, err) = run(&[("ZKML_AUDIT_DESIGN", d)]);
        assert_eq!(rc, 2, "{d}: {err}");
        assert!(err.lines().any(|l| l.contains(DESIGN)), "{d}: {err}");
    }
}

#[test]
fn a_hiding_policy_other_than_0x00_and_0x07_is_refused_by_name_before_the_pin_file() {
    let want = "REFUSED hiding policy not allowed at statement version 4 (site Statement)";
    for h in ["weights", "x0", "weights,x0"] {
        let (rc, err) = run(&[("ZKML_HIDE", h)]);
        assert_eq!(rc, 2, "{h}: {err}");
        assert!(err.lines().any(|l| l == want), "{h}: {err}");
    }
    // The honest twin: the private-weights preset is the policy 0x07 and goes on to the pin file.
    let (rc, err) = run(&[("ZKML_PRIVACY_PROFILE", "private-weights")]);
    assert_eq!(rc, 2, "{err}");
    assert!(!err.contains("hiding policy not allowed") && err.contains("ZKML_STMT_MANIFEST"), "{err}");
}

#[test]
fn version_2_is_refused_by_name_and_version_3_is_not_touched() {
    let (rc, err) = run(&[("ZKML_STMT_VERSION", "2")]);
    assert_eq!(rc, 2, "{err}");
    assert!(err.contains("statement version 2 retired for new proofs"), "{err}");
    // Version 3 never reaches the version-4 rows.
    let (_, err) = run(&[("ZKML_STMT_VERSION", "3"), ("ZKML_HIDE", "weights")]);
    assert!(!err.contains("hiding policy not allowed"), "{err}");
}
