//! ZKSEED T-SEED-10 (RZK M3 rule L8): at statement version 4 under private
//! weights, the persistent hide seed (ZKML_HIDE_SEEDS) is refused by name.
//! The child test reads the master seed under an environment the parent sets,
//! so the process-wide profile cache sees it.

use std::process::Command;

fn child(envs: &[(&str, &str)]) -> (bool, String) {
    let exe = std::env::current_exe().expect("test exe");
    let mut c = Command::new(exe);
    c.args(["--exact", "child_master_seed", "--ignored", "--nocapture", "--test-threads=1"])
        .env_remove("ZKML_PRIVACY_PROFILE")
        .env_remove("ZKML_STMT_VERSION")
        .env_remove("ZKML_HIDE_SEEDS");
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().expect("run child");
    let txt = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.success(), txt)
}

#[test]
#[ignore = "CHILD: re-exec'd by the legacy seed refusal test, never run alone"]
fn child_master_seed() {
    let _ = zkml_proto::hide_seed::master_seed();
}

#[test]
fn v4_private_refuses_the_persistent_hide_seed_by_name() {
    let (ok, t) = child(&[
        ("ZKML_HIDE_SEEDS", "/nonexistent/zkseed_owner.seed"),
        ("ZKML_STMT_VERSION", "4"),
        ("ZKML_PRIVACY_PROFILE", "private-weights"),
    ]);
    assert!(!ok, "must fail: {t}");
    assert!(t.contains("REFUSED") && t.contains("ZKML_HIDE_SEEDS") && t.contains("legacy seed path"), "named refusal: {t}");
    assert!(!t.contains("cannot read the seed file"), "refused before the file read: {t}");
}

/// Controls: the refusal is specific to version 4 under private weights.
#[test]
fn controls_v3_and_open_reach_the_file_read() {
    for envs in [
        vec![("ZKML_HIDE_SEEDS", "/nonexistent/zkseed_owner.seed"), ("ZKML_STMT_VERSION", "3"), ("ZKML_PRIVACY_PROFILE", "private-weights")],
        vec![("ZKML_HIDE_SEEDS", "/nonexistent/zkseed_owner.seed"), ("ZKML_STMT_VERSION", "4")],
    ] {
        let (ok, t) = child(&envs);
        assert!(!ok && t.contains("cannot read the seed file"), "control reaches the read: {t}");
    }
}

/// The flag off ("0" or unset) is not a refusal at version 4 private.
#[test]
fn flag_off_is_not_refused() {
    for v in ["0", ""] {
        let (ok, t) = child(&[("ZKML_HIDE_SEEDS", v), ("ZKML_STMT_VERSION", "4"), ("ZKML_PRIVACY_PROFILE", "private-weights")]);
        assert!(ok, "flag {v:?} off must not panic: {t}");
    }
}
