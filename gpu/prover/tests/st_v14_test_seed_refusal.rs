//! CC-42: a `c2p_test_seed` build (public masks) refuses hiding on, by name.

use std::process::Command;

fn run(hide: Option<&str>, profile: Option<&str>) -> (i32, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_zkml_prove_to_file"));
    c.arg(std::env::temp_dir().join("cc42_never_written.zkp"))
        .env_remove("ZKML_PRIVACY_PROFILE")
        .env_remove("ZKML_HIDE")
        .env("ZKML_STMT_VERSION", "4");
    if let Some(h) = hide {
        c.env("ZKML_HIDE", h);
    }
    if let Some(p) = profile {
        c.env("ZKML_PRIVACY_PROFILE", p);
    }
    let o = c.output().expect("run the prover binary");
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stderr).into_owned())
}

const NAME: &str = "REFUSED test-seed build with hiding on (site Prover)";

fn check(hide: Option<&str>, profile: Option<&str>) {
    let (rc, err) = run(hide, profile);
    let named = err.lines().any(|l| l == NAME);
    if cfg!(feature = "c2p_test_seed") {
        assert_eq!(rc, 2, "exit 2: {err}");
        assert!(named, "stderr names the refusal: {err}");
    } else {
        assert!(!named, "a build without the test seed never prints it: {err}");
    }
}

#[test]
fn hide_weights_is_refused() {
    check(Some("weights"), None);
}

#[test]
fn private_weights_profile_alone_is_refused() {
    check(None, Some("private-weights"));
}

#[test]
fn private_weights_profile_with_hide_0_is_refused() {
    check(Some("0"), Some("private-weights"));
}

#[test]
fn hiding_off_open_profile_is_not_refused_by_this_guard() {
    let (_rc, err) = run(None, None);
    assert!(!err.lines().any(|l| l == NAME), "hiding off passes the guard: {err}");
}
