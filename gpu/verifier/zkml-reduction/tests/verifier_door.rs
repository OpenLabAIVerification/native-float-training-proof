//! The Record door of the verify entry, run as the program (R-201, R-295).
//!
//! `base_version(0xF4)` is 4, so a refusal keyed on the version byte alone
//! passes 0xF4. The helper tests call `dev_statement_refusal_line` only; this
//! test runs `zkml_verify_file` out of process on an expectation whose
//! statement byte is 0xF4 and reads the refusal line and the exit code.
//! Build it WITHOUT feature `stmt_dev` (the verifier of record).

use std::process::Command;
use zkml_verifier::expectation::{LayerExpectation, ModelExpectation, V4Pins};
use zkml_verifier::fasr_next::{dev_statement_refusal_line, DEV_BUILD, STMT_DEV, STMT_DEV_C1B};
use zkml_verifier::sound_inference::{Dims, RopeStatement};
use zkml_verifier::statement_v13::{
    LayerDesign, StatementBlock13, StatementVersion, FIELD_GL3, GRID_OCP448,
};
use zkml_verifier::statement_v14::{RootKind, RootRecord, DESIGN_V14, MODE_7};

const VERIFIER: &str = env!("CARGO_BIN_EXE_zkml_verify_file");

fn expectation(ver: u8) -> Vec<u8> {
    let sb = StatementBlock13 {
        fp8_grid: GRID_OCP448,
        fp8_tie: 0x02,
        rope_theta: 500_000.0,
        llama3: Some((32.0, 1.0, 4.0, 8192)),
        weights_sha256: [1; 32],
        tokenizer_sha256: [2; 32],
        chat_template_sha256: [3; 32],
        date_string: b"26 Jul 2024".to_vec(),
        rope_table_digest: [4; 32],
        silu_table_digest: [5; 32],
    };
    let root = |kind| RootRecord { kind, root: [0; 32], log_n: 10, log_m: 3, mode: MODE_7 };
    let e = ModelExpectation {
        dims: Dims { n_s_vars: 2, n_model_vars: 3, n_ff_vars: 4, n_dim_vars: 2, n_q_heads: 2, n_kv_heads: 1, n_vocab_vars: 5 },
        rope: RopeStatement { n_seq_vars: 2, n_dim_vars: 2, q_base: 0, theta_base: 500000.0, llama3_scaling: Some((8.0, 1.0, 4.0, 8192)), table_format: 1 },
        token_ids: Some(vec![1, 2, 30, 0]),
        prompt_len: 3,
        response: vec![30],
        eos_ids: vec![17],
        min_pcs_queries: 40,
        layers: vec![LayerExpectation::default()],
        stmt: Some(StatementVersion { stmt_version: ver, field_id: FIELD_GL3, sb13: Some(sb), n_g: Some(1) }),
        design: Some(LayerDesign(DESIGN_V14)),
        v4: Some(V4Pins { mode: MODE_7, shape: (1, 4, 1), model: root(RootKind::Model), boundary: root(RootKind::Boundary) }),
        ..Default::default()
    };
    let b = e.to_bytes();
    let back = ModelExpectation::from_bytes(&b).expect("the expectation decodes at its own version");
    assert_eq!(back.stmt_version(), ver);
    b
}

/// (stdout, exit code) of the real program on `ver` with a dummy proof path.
fn run(ver: u8) -> (String, i32) {
    // 1 folder per call: 2 tests of this file run the control `run(4)` at the same time
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("verifier_door_{}_{ver}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exp = dir.join("expect.bin");
    std::fs::write(&exp, expectation(ver)).unwrap();
    let out = Command::new(VERIFIER)
        .arg("--expect")
        .arg(&exp)
        .arg(dir.join("absent.zkp"))
        .output()
        .expect("run zkml_verify_file");
    let _ = std::fs::remove_dir_all(&dir);
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.code().unwrap_or(-1))
}

#[test]
fn record_verify_entry_refuses_0xf4_by_name_and_exit_2_and_passes_version_4_the_door() {
    let (c_out, c_rc) = run(4);
    assert!(c_out.contains("statement version: (4,"), "control read version 4:\n{c_out}");
    assert!(c_out.contains("[VERIFIER-BUILD]"), "control reached the door:\n{c_out}");
    assert!(!c_out.contains("not of record"), "version 4 is not refused as DEV:\n{c_out}");
    println!("CONTROL version 4 passed the door: rc={c_rc}");

    let (out, rc) = run(STMT_DEV);
    println!("DOOR 0xF4 rc={rc} stdout=\n{out}");
    assert!(out.contains("statement version: (244,"), "read byte 0xF4:\n{out}");
    if DEV_BUILD {
        assert!(dev_statement_refusal_line(STMT_DEV).is_none());
        assert!(!out.contains("not of record"), "a stmt_dev build takes 0xF4:\n{out}");
        return;
    }
    let line = dev_statement_refusal_line(STMT_DEV).expect("the record build names the refusal");
    assert!(out.lines().any(|l| l == line), "refusal line {line:?} missing:\n{out}");
    assert_eq!(rc, 2, "the Record door exits 2:\n{out}");
    assert!(!out.contains("REFUSED (statement version"), "refused at the door, not at port_ok:\n{out}");
}

/// The same door at the C1b DEV byte 0xF5 (Z2-A1 T-1, Z2-B): the record build refuses it by its own
/// name and exits 2, and the refusal is not the 0xF4 line. A `stmt_dev` build takes 0xF5.
#[test]
fn record_verify_entry_refuses_0xf5_by_its_own_name_and_exit_2() {
    let (c_out, _) = run(4);
    assert!(c_out.contains("[VERIFIER-BUILD]"), "control reached the door:\n{c_out}");
    assert!(!c_out.contains("not of record"), "version 4 is not refused as DEV:\n{c_out}");

    let (out, rc) = run(STMT_DEV_C1B);
    println!("DOOR 0xF5 rc={rc} stdout=\n{out}");
    assert!(out.contains("statement version: (245,"), "read byte 0xF5:\n{out}");
    if DEV_BUILD {
        assert!(dev_statement_refusal_line(STMT_DEV_C1B).is_none());
        assert!(!out.contains("not of record"), "a stmt_dev build takes 0xF5:\n{out}");
        return;
    }
    let line = dev_statement_refusal_line(STMT_DEV_C1B).expect("the record build names the refusal");
    let line4 = dev_statement_refusal_line(STMT_DEV).expect("0xF4 has its own line");
    assert_ne!(line, line4, "0xF5 has its own refusal name");
    assert!(out.lines().any(|l| l == line), "refusal line {line:?} missing:\n{out}");
    assert!(!out.lines().any(|l| l == line4), "not the 0xF4 line:\n{out}");
    assert_eq!(rc, 2, "the Record door exits 2:\n{out}");
    assert!(!out.contains("REFUSED (statement version"), "refused at the door, not at port_ok:\n{out}");
}

#[cfg(all(feature = "field_k3", not(any(feature = "test-support", feature = "fs_trace"))))]
#[test]
fn standalone_verifiers_apply_startup_environment_policy() {
    for binary in [
        VERIFIER,
        env!("CARGO_BIN_EXE_tv_m1_verify"),
        env!("CARGO_BIN_EXE_tv_m2_verify"),
        env!("CARGO_BIN_EXE_tv_opt19_verify"),
    ] {
        for key in ["ZKML_TEST_STARTUP_POLICY_CHECK", "ZKML_SKEL", "ZKML_SKEL_KILL"] {
            let output = Command::new(binary)
                .env_clear()
                .env(key, "1")
                .output()
                .expect("start standalone verifier");
            assert_eq!(output.status.code(), Some(2), "{binary} {key}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains("test environment overrides"), "{binary} {key}: {stderr}");
            assert!(output.stdout.is_empty());
        }
    }
}
