//! `ZKML_VERIFY_THREADS`: the opt-in pool size of `zkml_verify_file` (side metric of the verify time).
//!
//! The knob changes cost only. These tests drive the real executable with no proof argument: the pool is built, and
//! printed, before the arguments are read, so the usage exit (2) is reached after the pool line. A bad value must
//! stop with exit 2 and name the variable (never fall back to a default); a good value must give that pool size;
//! unset must give 1 thread (the 1-core form of record) whatever `RAYON_NUM_THREADS` says.

use std::process::{Command, Output};

const VERIFIER: &str = env!("CARGO_BIN_EXE_zkml_verify_file");

fn run(threads: Option<&str>, rayon: Option<&str>) -> Output {
    let mut c = Command::new(VERIFIER);
    c.env_remove("ZKML_VERIFY_THREADS").env_remove("RAYON_NUM_THREADS");
    if let Some(v) = threads {
        c.env("ZKML_VERIFY_THREADS", v);
    }
    if let Some(v) = rayon {
        c.env("RAYON_NUM_THREADS", v);
    }
    c.output().expect("spawn zkml_verify_file")
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn a_bad_value_is_a_configuration_error_naming_the_variable() {
    for bad in ["0", "abc", "", "-3", "1025", "1e3", "4 5", "99999999999999999999"] {
        let o = run(Some(bad), None);
        assert_eq!(o.status.code(), Some(2), "value {bad:?}: exit code");
        assert!(err(&o).contains("ZKML_VERIFY_THREADS"), "value {bad:?}: stderr must name the variable: {}", err(&o));
        assert!(!out(&o).contains("rayon pool ="), "value {bad:?}: no pool may be built after a bad value");
    }
}

#[test]
fn a_good_value_sets_the_pool_and_says_so() {
    for n in ["1", "4", "16", " 8 ", "64"] {
        let o = run(Some(n), None);
        let n: usize = n.trim().parse().unwrap();
        let s = out(&o);
        assert_eq!(o.status.code(), Some(2), "no proof argument is the usage exit: {}", err(&o));
        assert!(s.contains(&format!("rayon pool = {n} ")), "pool size {n} missing in:\n{s}");
        assert!(s.contains(&format!("verify threads = {n} (ZKML_VERIFY_THREADS")), "banner for {n} missing in:\n{s}");
        assert!(!err(&o).contains("is not a whole number"), "a good value is not an error: {}", err(&o));
        assert!(!err(&o).contains("global pool already exists"), "the knob must build the pool first: {}", err(&o));
    }
}

#[test]
fn unset_means_one_thread_whatever_the_environment_says() {
    // No knob: the 1-core form of record. RAYON_NUM_THREADS does not size this pool.
    for rayon in [None, Some("3"), Some("16")] {
        let o = run(None, rayon);
        let s = out(&o);
        assert!(s.contains("rayon pool = 1 "), "unset knob with RAYON_NUM_THREADS={rayon:?} must give 1 thread:\n{s}");
        assert!(!s.contains("verify threads ="), "unset knob must print no banner:\n{s}");
        assert_eq!(o.status.code(), Some(2), "no proof argument is the usage exit: {}", err(&o));
    }
    // the knob alone sizes the pool, and outranks RAYON_NUM_THREADS when both are set
    let o = run(Some("5"), Some("3"));
    assert!(out(&o).contains("rayon pool = 5 "), "ZKML_VERIFY_THREADS=5 must win over RAYON_NUM_THREADS=3:\n{}", out(&o));
    let o = run(Some("16"), None);
    assert!(out(&o).contains("rayon pool = 16 "), "ZKML_VERIFY_THREADS=16 must give 16 threads:\n{}", out(&o));
}
