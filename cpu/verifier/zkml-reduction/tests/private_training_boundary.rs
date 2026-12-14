//! Public metadata captured from the accepted ordinary/repeated CPU chains.
//! These fixtures contain statement metadata and commitment roots, not private
//! tensors or proofs. Round trips establish wire/transcript compatibility, not
//! new cryptographic proof acceptance.
#[cfg(feature = "legacy-training-verifiers")]
use std::io::Write;
#[cfg(feature = "legacy-training-verifiers")]
use std::process::{Command, Stdio};
use zkml_reduction::private_training::full_handoff as reduction;
use zkml_verifier::private_training as boundary;

const FIXTURES: [(&[u8], &[u8]); 2] = [
    (
        include_bytes!("fixtures/private_training/ordinary.scope"),
        include_bytes!("fixtures/private_training/ordinary.statement"),
    ),
    (
        include_bytes!("fixtures/private_training/repeated.scope"),
        include_bytes!("fixtures/private_training/repeated.statement"),
    ),
];

#[test]
fn historical_statements_preserve_every_byte_across_the_auditor_boundary() {
    for (scope_bytes, statement_bytes) in FIXTURES {
        let public_scope = boundary::Scope::from_bytes(scope_bytes).unwrap();
        let public = boundary::Statement::from_bytes(statement_bytes).unwrap();
        assert_eq!(public.scope, public_scope);
        assert_eq!(public_scope.to_bytes(), scope_bytes);
        assert_eq!(public.to_bytes(), statement_bytes);

        let native = reduction::Statement::from_public(&public).unwrap();
        assert_eq!(reduction::statement_to_bytes(&native), statement_bytes);
        assert_eq!(native.public_statement().unwrap(), public);
        assert_eq!(reduction::scope_to_bytes(&native.scope), scope_bytes);
        let decoded = reduction::statement_from_bytes(statement_bytes).unwrap();
        assert_eq!(reduction::statement_to_bytes(&decoded), statement_bytes);
        assert_eq!(reduction::argument_manifest(&decoded).unwrap().len(), 65);
        assert_eq!(reduction::join_manifest(&decoded).unwrap().len(), 12);
    }
}

#[test]
fn altered_approvals_profiles_and_private_root_policy_are_rejected() {
    let (_, bytes) = FIXTURES[0];
    let public = boundary::Statement::from_bytes(bytes).unwrap();

    let mut changed = public.clone();
    changed.scope.run[0] ^= 1;
    assert!(reduction::Statement::from_public(&changed).is_err());

    let mut changed = public.clone();
    changed.scope.recipe_commitment[0] ^= 1;
    assert!(reduction::Statement::from_public(&changed).is_err());

    let mut changed = public.clone();
    changed.first_step.anchors.hide = false;
    assert!(changed.validate().is_err());
    assert!(reduction::Statement::from_public(&changed).is_err());

    let mut changed = public.clone();
    changed.first_backward.gradients.pop();
    assert!(changed.validate().is_err());

    // Matching structurally valid profiles are not sufficient: the arithmetic
    // adapter must still recompute the approved numerical-profile digest.
    let mut native = reduction::Statement::from_public(&public).unwrap();
    native.scope.profile[0] ^= 1;
    native.optimizer.policy.profile = native.scope.profile;
    assert!(native.validate().is_err());
}

#[test]
fn native_checker_uses_the_same_versioned_security_policy() {
    use zkml_reduction::adamw_native_private_pcs as pcs;
    assert_eq!(pcs::QUERIES, boundary::PCS_QUERIES);
    assert_eq!(pcs::MIN_VARIABLES, boundary::MIN_VARIABLES);
    assert_eq!(pcs::MAX_VARIABLES, boundary::MAX_VARIABLES);
    assert_eq!(pcs::MAX_NATIVE_OPENINGS, boundary::MAX_NATIVE_OPENINGS);
    assert_eq!(
        pcs::NATIVE_MIN_SOUNDNESS_BITS,
        boundary::NATIVE_MIN_SOUNDNESS_BITS
    );
    assert_eq!(boundary::PCS_QUERIES, 896);
    assert_eq!(boundary::MAX_NATIVE_OPENINGS, 5);
}

#[test]
#[cfg(feature = "legacy-training-verifiers")]
fn stream_binary_accepts_old_metadata_but_refuses_a_chain_without_proofs() {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/private_training");
    for fixture in ["ordinary", "repeated"] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_full_training_stream_verify"))
            .arg(directory.join(format!("{fixture}.scope")))
            .arg(directory.join(format!("{fixture}.statement")))
            .arg(&directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"{\"op\":\"finish\"}\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(!output.status.success(), "missing proofs must never verify");
        let stdout = String::from_utf8(output.stdout).unwrap();
        let ready: serde_json::Value =
            serde_json::from_str(stdout.lines().next().unwrap()).unwrap();
        assert_eq!(ready["event"], "ready", "{stdout}");
        assert_eq!(ready["argument_count"], 65);
        assert_eq!(ready["join_count"], 12);
        let last: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
        assert_eq!(last["ok"], false, "{stdout}");
    }
}
