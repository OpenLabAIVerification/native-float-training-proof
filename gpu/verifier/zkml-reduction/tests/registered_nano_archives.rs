//! Standalone CLI regression using the current and historical H100 Nano M2 archives.
//!
//! Set `TV_M2_NANO_CURRENT_FIXTURE` to the TVF8STPC run directory and
//! `TV_M2_NANO_LEGACY_FIXTURE` to a TVF8STPB or TVF8STP8 run directory. Each run
//! directory contains `m2/` and its separate `m2.registration`.
//! Run the ignored tests with a `stmt_dev` verifier. To reuse a compiled
//! verifier without a Cargo rebuild, compile this file with `rustc --test`
//! and set `TV_M2_NANO_VERIFIER` to the binary's absolute path.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const CURRENT_FIXTURE: &str = "TV_M2_NANO_CURRENT_FIXTURE";
const LEGACY_FIXTURE: &str = "TV_M2_NANO_LEGACY_FIXTURE";
const EPOCH_SUMMARY: &[&str] = &[
    "statements=2/2",
    "proofs_opened=2/2",
    "or14_links=1/1",
    "obligations=6/6",
    "opened_steps=[1,2]",
    "dataset=slots_distinct=2/2",
];
const CURRENT_COVERAGE: &[&str] = &[
    "archive=TVF8STPC",
    "design=0xf9",
    "b3_wgrad_claims=342/342",
    "floor_br14_blocks=9/9",
    "optimizer_floor_br14_blocks=9/9",
    "scatter_bridge=1/1",
    "h6_handoff=2/2",
    "head_norms=2/2",
    "dlogits_a17_domain=1/1",
    "head_tail=2/2",
    "interlayer=7/7",
    "ce_denom_rows=255/255",
    "attention_denom_layers=8/8",
    "vjp_frac_layers=8/8",
    "attention_numerator_heads=32/32",
    "dlogits_a17_scale_slices=4/4",
    "layer_row_scales=16/16",
    "mlp_up_layers=8/8",
    "attention_prob_transposes=8/8",
    "loss_numerator_rows=255/255",
    "b3_forward_operands=112/112",
    "b3_dgrad_gemms=88/88",
    "b3_dgrad_model_claims=56/56",
    "b2_silu_prime_layers=8/8",
    "gnf_a17_openings=2/2",
    "x0_frac_openings=1/1",
    "masked_loss_row=1/1",
    "operand_grids=5/5",
];

fn fixture(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .unwrap_or_else(|| panic!("set {variable} to the saved Nano M2 fixture directory"))
        .into()
}

fn verifier() -> Command {
    let exe = std::env::var_os("TV_M2_NANO_VERIFIER")
        .or_else(|| option_env!("CARGO_BIN_EXE_tv_m2_verify").map(Into::into))
        .expect("set TV_M2_NANO_VERIFIER to the compiled standalone verifier");
    Command::new(exe)
}

fn verify(command: &mut Command, expected_exit: i32) -> String {
    let output = command.output().expect("run standalone Nano verifier");
    assert_eq!(output.status.code(), Some(expected_exit));
    let receipt = String::from_utf8(output.stdout).expect("verifier receipt is UTF-8");
    assert!(
        receipt
            .lines()
            .any(|line| line == "[VERIFIER-BUILD] stmt_dev=true test_support=false")
    );
    receipt
}

fn registered(run: &Path, expected_exit: i32) -> String {
    verify(
        verifier()
            .arg("--f8-epoch")
            .arg(run.join("m2"))
            .arg("--registration")
            .arg(run.join("m2.registration")),
        expected_exit,
    )
}

fn assert_fields(line: &str, fields: &[&str]) {
    for expected in fields {
        assert_eq!(
            line.split_whitespace()
                .filter(|word| word == expected)
                .count(),
            1,
            "expected one {expected} field",
        );
    }
}

fn assert_epoch(receipt: &str, banner: &str, step_fields: &[&str]) {
    let summary = receipt
        .lines()
        .find(|line| line.starts_with("TV_F8_EPOCH_VERIFY OK "))
        .expect("successful epoch summary");
    assert_fields(summary, EPOCH_SUMMARY);
    assert!(receipt.lines().any(|line| line.starts_with(banner)));

    let steps: Vec<_> = receipt
        .lines()
        .filter_map(|line| {
            line.split_once("TV_F8_STEP VERIFIED ")
                .map(|(_, rest)| rest)
        })
        .collect();
    assert_eq!(steps.len(), 2);
    for (index, line) in steps.iter().enumerate() {
        assert_fields(line, &[&format!("step={}", index + 1)]);
        assert_fields(line, step_fields);
    }
}

// Retained M2 fixtures have a separate registration, but need not include
// the optional hex sidecars. Never take expected roots from the proof folder.
fn replay_pins(run: &Path) -> (String, String) {
    let registration = fs::read_to_string(run.join("m2.registration")).expect("read saved registration");
    let mut lines = registration.lines();
    assert_eq!(lines.next(), Some("NANO_F9_REGISTRATION_V1"));
    let mut pin = || {
        let value = lines.next().expect("missing registration pin");
        assert!(value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()));
        value.to_owned()
    };
    let _dataset_sha = pin();
    let pair = (pin(), pin());
    assert_eq!(lines.next(), Some("2"));
    pair
}

#[test]
#[ignore = "uses the saved H100 M2 archive in TV_M2_NANO_CURRENT_FIXTURE"]
fn current_nano_archive_is_accepted_as_registered() {
    let receipt = registered(&fixture(CURRENT_FIXTURE), 0);
    assert_epoch(&receipt, "TV_F8_EPOCH VERIFIED", CURRENT_COVERAGE);
}

#[test]
#[ignore = "uses the saved H100 M2 archive in TV_M2_NANO_LEGACY_FIXTURE"]
fn legacy_nano_archive_is_refused_as_registered() {
    let receipt = registered(&fixture(LEGACY_FIXTURE), 1);
    assert!(receipt.lines().any(|line| {
        line.starts_with("REFUSED F8Epoch RegisteredCoverage (")
            && line.contains("registered verification requires TVF8STPC and TVOPT19v5")
    }));
    assert!(
        !receipt
            .lines()
            .any(|line| line.starts_with("TV_F8_EPOCH_VERIFY OK "))
    );
}

#[test]
#[ignore = "uses the saved H100 M2 archive in TV_M2_NANO_LEGACY_FIXTURE"]
fn legacy_nano_archive_is_accepted_as_retrospective_replay() {
    let run = fixture(LEGACY_FIXTURE);
    let proofs = run.join("m2");
    let (start, dataset) = replay_pins(&run);
    let receipt = verify(
        verifier()
            .arg("--f8-replay-epoch")
            .arg(&proofs)
            .args(["--steps", "2", "--expect-start-or14"])
            .arg(start)
            .arg("--expect-dataset-root")
            .arg(dataset),
        0,
    );
    let version = if receipt.contains("archive=TVF8STPB") { "archive=TVF8STPB" } else { "archive=TVF8STP8" };
    assert_epoch(&receipt, "TV_F8_EPOCH RETROSPECTIVE REPLAY", &[version]);
    assert!(!receipt.contains("masked_loss_row=") && !receipt.contains("operand_grids="));
    assert!(
        !receipt
            .lines()
            .any(|line| line.starts_with("TV_F8_EPOCH VERIFIED"))
    );
}
